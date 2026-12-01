//! Shared event-driven WASAPI activation, event handles, and 16 kHz mono PCM16 capture.

use crate::audio_stream::{LiveMetrics, LiveReceiver, LiveSender, PcmSegmenter, live_channel};
use std::{
    io,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, TryRecvError},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};
use windows::{
    Win32::{
        Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0},
        Media::Audio::{
            AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_E_DEVICE_INVALIDATED, AUDCLNT_SHAREMODE_SHARED,
            AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM, AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
            AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY, ActivateAudioInterfaceAsync,
            IActivateAudioInterfaceCompletionHandler, IAudioCaptureClient, IAudioClient,
            WAVEFORMATEX,
        },
        System::Threading::{
            CreateEventW, GetCurrentThread, SetEvent, SetThreadPriority,
            THREAD_PRIORITY_ABOVE_NORMAL, WaitForMultipleObjects, WaitForSingleObject,
        },
    },
    core::{HRESULT, Interface, PCWSTR, w},
};

pub(super) const DEVINTERFACE_AUDIO_RENDER_PATH: PCWSTR =
    w!("{e6327cad-dcec-4949-ae8a-991e976a79d2}");
pub(super) const DEVINTERFACE_AUDIO_CAPTURE_PATH: PCWSTR =
    w!("{2eef81be-33fa-4800-9670-1cd474972c3f}");

const START_LIMIT: Duration = Duration::from_secs(15);
const ACTIVATE_SLICE: Duration = Duration::from_millis(25);
const CAPTURE_WAIT_MS: u32 = 20;
const WASAPI_CAPTURE_BUFFER_HNS: i64 = 10_000_000;
const WAVE_FORMAT_PCM: u16 = 1;
const CAPTURE_STREAM_FLAGS: u32 = AUDCLNT_STREAMFLAGS_EVENTCALLBACK
    | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
    | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;

#[allow(
    clippy::ref_as_ptr,
    clippy::inline_always,
    reason = "windows::core::implement macro generates COM reference-to-pointer conversions and inline methods."
)]
mod activation {
    use std::sync::{Arc, Condvar, Mutex};
    use windows::{
        Win32::Media::Audio::{
            IActivateAudioInterfaceAsyncOperation, IActivateAudioInterfaceCompletionHandler,
            IActivateAudioInterfaceCompletionHandler_Impl,
        },
        core::{Ref, Result as WinResult, implement},
    };

    #[implement(IActivateAudioInterfaceCompletionHandler)]
    pub(super) struct Handler(Arc<(Mutex<bool>, Condvar)>);

    impl Handler {
        pub(super) fn new(state: Arc<(Mutex<bool>, Condvar)>) -> Self {
            Self(state)
        }
    }

    impl IActivateAudioInterfaceCompletionHandler_Impl for Handler_Impl {
        fn ActivateCompleted(
            &self,
            _activateoperation: Ref<'_, IActivateAudioInterfaceAsyncOperation>,
        ) -> WinResult<()> {
            let (lock, cvar) = &*self.0;
            if let Ok(mut done) = lock.lock() {
                *done = true;
            }
            cvar.notify_all();
            Ok(())
        }
    }
}

pub(super) struct EventHandle(pub(super) HANDLE);

// SAFETY: Kernel event handles created by `CreateEventW` are process-wide and thread-safe for
// `SetEvent`, `WaitForSingleObject`, and `WaitForMultipleObjects`.
unsafe impl Send for EventHandle {}
// SAFETY: Shared references only pass `self.0` to thread-safe Win32 event APIs.
unsafe impl Sync for EventHandle {}

impl EventHandle {
    pub(super) fn new_auto_reset() -> io::Result<Self> {
        // SAFETY: Null security attributes and null name create a local auto-reset event.
        unsafe { CreateEventW(None, false, false, PCWSTR::null()) }
            .map(Self)
            .map_err(|_| io::Error::other("Could not create Windows audio event handle."))
    }

    pub(super) fn signal(&self) {
        // SAFETY: `self.0` stays a valid kernel event handle until `EventHandle::drop`.
        let _set = unsafe { SetEvent(self.0) };
    }

    pub(super) fn wait(&self, timeout_ms: u32) -> bool {
        // SAFETY: `self.0` stays a valid kernel event handle until `EventHandle::drop`.
        unsafe { WaitForSingleObject(self.0, timeout_ms) == WAIT_OBJECT_0 }
    }

    pub(super) fn wait_either(&self, other: &Self, timeout_ms: u32) -> bool {
        let handles = [self.0, other.0];
        // SAFETY: Both handles remain valid kernel event handles for the duration of the wait.
        let result = unsafe { WaitForMultipleObjects(&handles, false, timeout_ms) };
        result == WAIT_OBJECT_0 || result.0 == WAIT_OBJECT_0.0 + 1
    }
}

impl Drop for EventHandle {
    fn drop(&mut self) {
        // SAFETY: `self.0` is an exclusively owned handle created by `CreateEventW`.
        let _closed = unsafe { CloseHandle(self.0) };
    }
}

pub(super) enum ActivateError {
    Cancelled,
    TimedOut,
    Failed,
}

pub(super) fn activate_audio_client(
    device_path: PCWSTR,
    timeout: Duration,
    is_cancelled: impl Fn() -> bool,
) -> Result<IAudioClient, ActivateError> {
    if is_cancelled() {
        return Err(ActivateError::Cancelled);
    }
    let state = Arc::new((Mutex::new(false), Condvar::new()));
    let handler: IActivateAudioInterfaceCompletionHandler =
        activation::Handler::new(Arc::clone(&state)).into();
    // SAFETY: `device_path` and `IAudioClient::IID` are valid constants, and `handler` is an
    // agile COM callback object kept alive through the call.
    let operation =
        unsafe { ActivateAudioInterfaceAsync(device_path, &IAudioClient::IID, None, &handler) }
            .map_err(|_| ActivateError::Failed)?;
    let deadline = Instant::now() + timeout;
    let (lock, cvar) = &*state;
    let mut guard = lock.lock().map_err(|_| ActivateError::Failed)?;
    while !*guard {
        if is_cancelled() {
            return Err(ActivateError::Cancelled);
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(ActivateError::TimedOut);
        }
        let (next_guard, _) = cvar
            .wait_timeout_while(guard, remaining.min(ACTIVATE_SLICE), |done| !*done)
            .map_err(|_| ActivateError::Failed)?;
        guard = next_guard;
    }
    drop(guard);
    if is_cancelled() {
        return Err(ActivateError::Cancelled);
    }
    let mut activate_result = HRESULT(0);
    let mut unknown = None;
    // SAFETY: Activation completed; both out-parameters are initialized writable slots.
    unsafe { operation.GetActivateResult(&raw mut activate_result, &raw mut unknown) }
        .map_err(|_| ActivateError::Failed)?;
    activate_result.ok().map_err(|_| ActivateError::Failed)?;
    unknown
        .ok_or(ActivateError::Failed)?
        .cast()
        .map_err(|_| ActivateError::Failed)
}

const fn pcm16_16khz_mono_format() -> WAVEFORMATEX {
    WAVEFORMATEX {
        wFormatTag: WAVE_FORMAT_PCM,
        nChannels: 1,
        nSamplesPerSec: 16_000,
        nAvgBytesPerSec: 32_000,
        nBlockAlign: 2,
        wBitsPerSample: 16,
        cbSize: 0,
    }
}

// Drop `capture` and `client` before closing `event` so WASAPI never observes a closed handle.
struct WasapiCapture {
    capture: IAudioCaptureClient,
    client: IAudioClient,
    event: EventHandle,
}

impl WasapiCapture {
    fn open(cancelled: &AtomicBool) -> Result<Self, &'static str> {
        let event = EventHandle::new_auto_reset()
            .map_err(|_| "Windows could not initialize audio capture events.")?;
        let client = activate_audio_client(DEVINTERFACE_AUDIO_CAPTURE_PATH, START_LIMIT, || {
            cancelled.load(Ordering::Acquire)
        })
        .map_err(|error| match error {
            ActivateError::Cancelled => "Audio capture cancelled.",
            ActivateError::TimedOut => {
                "Windows could not start the microphone within its startup deadline."
            }
            ActivateError::Failed => {
                "Windows could not open the microphone. Check privacy settings and the audio device."
            }
        })?;
        let format = pcm16_16khz_mono_format();
        // SAFETY: `format` is a valid complete `WAVEFORMATEX` descriptor for shared-mode init.
        unsafe {
            client.Initialize(
                AUDCLNT_SHAREMODE_SHARED,
                CAPTURE_STREAM_FLAGS,
                WASAPI_CAPTURE_BUFFER_HNS,
                0,
                &raw const format,
                None,
            )
        }
        .map_err(|_| "Windows could not initialize 16 kHz PCM microphone capture.")?;
        // SAFETY: `event.0` remains owned until after `client` and `capture` drop.
        unsafe { client.SetEventHandle(event.0) }
            .map_err(|_| "Windows could not attach the microphone capture event.")?;
        // SAFETY: `client` is initialized in capture mode.
        let capture: IAudioCaptureClient = unsafe { client.GetService() }
            .map_err(|_| "Windows could not open the microphone capture stream.")?;
        // SAFETY: `client` is configured with event callback and ready to capture.
        unsafe { client.Start() }.map_err(|_| "Windows could not start microphone recording.")?;
        Ok(Self {
            capture,
            client,
            event,
        })
    }
}

impl Drop for WasapiCapture {
    fn drop(&mut self) {
        // SAFETY: Best-effort stop before releasing COM interfaces and closing the event handle.
        let _stopped = unsafe { self.client.Stop() };
        // SAFETY: Best-effort reset clears any unread captured frames on teardown.
        let _reset = unsafe { self.client.Reset() };
    }
}

fn map_capture_error(error: windows::core::Error) -> &'static str {
    if error.code() == AUDCLNT_E_DEVICE_INVALIDATED {
        "The microphone disconnected. Any completed transcript is available to view or copy."
    } else {
        "Windows microphone capture failed. Any completed transcript is available to view or copy."
    }
}

fn peak_level_x1000(pcm: &[u8]) -> u16 {
    let mut max_abs = 0_u32;
    for pair in pcm.chunks_exact(2) {
        let sample = i16::from_le_bytes([pair[0], pair[1]]);
        max_abs = max_abs.max(u32::from(sample.unsigned_abs()));
    }
    let scaled = (max_abs * 1000) / 32_768;
    u16::try_from(scaled.min(1000)).unwrap_or(1000)
}

fn drain_packets(
    wasapi: &WasapiCapture,
    segmenter: &mut PcmSegmenter,
    sender: &LiveSender,
    cancelled: &AtomicBool,
    packet_scratch: &mut Vec<u8>,
) -> Result<(), &'static str> {
    loop {
        if cancelled.load(Ordering::Acquire) || sender.is_cancelled() {
            return Err("Audio capture cancelled.");
        }
        // SAFETY: `wasapi.capture` is a live initialized `IAudioCaptureClient`.
        let packet_frames =
            unsafe { wasapi.capture.GetNextPacketSize() }.map_err(map_capture_error)?;
        if packet_frames == 0 {
            return Ok(());
        }
        let mut data = std::ptr::null_mut();
        let mut frames = 0_u32;
        let mut flags = 0_u32;
        // SAFETY: Valid stack out-pointers receive the locked capture packet until `ReleaseBuffer`.
        unsafe {
            wasapi
                .capture
                .GetBuffer(&raw mut data, &raw mut frames, &raw mut flags, None, None)
        }
        .map_err(map_capture_error)?;
        let silent = (flags & AUDCLNT_BUFFERFLAGS_SILENT.0.cast_unsigned()) != 0;
        let mut byte_len = 0_usize;
        let mut copy_error = None;
        if frames > 0 {
            match usize::try_from(frames)
                .ok()
                .and_then(|count| count.checked_mul(2))
            {
                None => copy_error = Some("Microphone capture packet length overflowed."),
                Some(len) => {
                    byte_len = len;
                    if !silent {
                        if data.is_null() {
                            copy_error = Some("Windows returned an empty microphone audio buffer.");
                        } else {
                            packet_scratch.clear();
                            if packet_scratch.try_reserve(len).is_err() {
                                copy_error = Some(
                                    "There is not enough available memory to capture more microphone audio. Close other apps and try again. Any completed transcript is available to view or copy.",
                                );
                            } else {
                                // SAFETY: `GetBuffer` yielded `frames` 16-bit mono samples (`len` bytes)
                                // without `AUDCLNT_BUFFERFLAGS_SILENT`, and `ReleaseBuffer` follows below.
                                let pcm = unsafe { std::slice::from_raw_parts(data, len) };
                                packet_scratch.extend_from_slice(pcm);
                            }
                        }
                    }
                }
            }
        }
        // SAFETY: Always release the WASAPI buffer lock before segmentation, memory checks, or returning.
        let release_result =
            unsafe { wasapi.capture.ReleaseBuffer(frames) }.map_err(map_capture_error);
        if let Some(err) = copy_error {
            return Err(err);
        }
        release_result?;
        if frames == 0 {
            return Ok(());
        }
        if silent {
            sender.record_capture(u64::from(frames), 0);
            segmenter.push_silence(byte_len, |chunk| sender.send_chunk(chunk))?;
        } else {
            let peak = peak_level_x1000(packet_scratch);
            sender.record_capture(u64::from(frames), peak);
            segmenter.push(packet_scratch, |chunk| sender.send_chunk(chunk))?;
        }
    }
}

fn run_capture(
    finish_requested: &AtomicBool,
    cancelled: &AtomicBool,
    wake: &EventHandle,
    started: &mpsc::SyncSender<Result<(), &'static str>>,
    sender: &LiveSender,
) {
    // SAFETY: `GetCurrentThread()` returns a pseudo-handle valid for this thread.
    let current_thread = unsafe { GetCurrentThread() };
    // SAFETY: `current_thread` is the live capture thread handle; priority adjustment is valid.
    let _priority = unsafe { SetThreadPriority(current_thread, THREAD_PRIORITY_ABOVE_NORMAL) };
    // Declare COM apartment first so `CoUninitialize` runs after `WasapiCapture` drops.
    let Ok(_apartment) = crate::com_dialog::Apartment::mta() else {
        let message = "Windows could not initialize audio capture on the worker thread.";
        let _sent = started.send(Err(message));
        sender.fail(message);
        return;
    };
    let wasapi = match WasapiCapture::open(cancelled) {
        Ok(wasapi) => wasapi,
        Err(message) => {
            if !cancelled.load(Ordering::Acquire) {
                let _sent = started.send(Err(message));
                sender.fail(message);
            }
            return;
        }
    };
    if cancelled.load(Ordering::Acquire) {
        return;
    }
    let _sent = started.send(Ok(()));
    let mut segmenter = PcmSegmenter::new();
    let mut packet_scratch = Vec::new();
    loop {
        if cancelled.load(Ordering::Acquire) || sender.is_cancelled() {
            return;
        }
        if finish_requested.load(Ordering::Acquire) {
            // SAFETY: Best-effort stop before draining final buffered packets.
            let _stopped = unsafe { wasapi.client.Stop() };
            let drain = drain_packets(
                &wasapi,
                &mut segmenter,
                sender,
                cancelled,
                &mut packet_scratch,
            );
            // Drop WASAPI interfaces now so the microphone device closes immediately.
            drop(wasapi);
            if let Err(message) = drain {
                if !cancelled.load(Ordering::Acquire) {
                    sender.fail(message);
                }
                return;
            }
            if let Err(message) = segmenter.finish(|chunk| sender.send_chunk(chunk)) {
                if !cancelled.load(Ordering::Acquire) {
                    sender.fail(message);
                }
                return;
            }
            sender.finish_with_total(segmenter.emitted_samples());
            return;
        }
        wasapi.event.wait_either(wake, CAPTURE_WAIT_MS);
        if cancelled.load(Ordering::Acquire) || sender.is_cancelled() {
            return;
        }
        if let Err(message) = drain_packets(
            &wasapi,
            &mut segmenter,
            sender,
            cancelled,
            &mut packet_scratch,
        ) {
            if !cancelled.load(Ordering::Acquire) {
                sender.fail(message);
            }
            return;
        }
    }
}

pub(crate) struct CaptureSession {
    finish_requested: Arc<AtomicBool>,
    cancelled: Arc<AtomicBool>,
    wake: Arc<EventHandle>,
    metrics: LiveMetrics,
    started: Option<Receiver<Result<(), &'static str>>>,
    worker: Option<JoinHandle<()>>,
}

impl CaptureSession {
    pub(crate) fn metrics(&self) -> LiveMetrics {
        self.metrics.clone()
    }

    pub(crate) fn poll_started(&mut self) -> Option<Result<(), &'static str>> {
        let rx = self.started.as_ref()?;
        match rx.try_recv() {
            Ok(result) => {
                self.started = None;
                Some(result)
            }
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => {
                self.started = None;
                Some(Err("Windows microphone capture stopped before starting."))
            }
        }
    }

    pub(crate) fn request_finish(&self) {
        self.finish_requested.store(true, Ordering::Release);
        self.wake.signal();
    }

    pub(crate) fn is_finished(&mut self) -> bool {
        if self.worker.as_ref().is_some_and(JoinHandle::is_finished)
            && let Some(worker) = self.worker.take()
        {
            let _joined = worker.join();
        }
        self.worker.is_none()
    }

    pub(crate) fn stop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
        self.wake.signal();
        if let Some(worker) = self.worker.take() {
            let _joined = worker.join();
        }
    }
}

impl Drop for CaptureSession {
    fn drop(&mut self) {
        self.stop();
    }
}

pub(crate) fn start_capture() -> io::Result<(CaptureSession, LiveReceiver)> {
    let (sender, receiver) = live_channel();
    let metrics = sender.metrics();
    let wake = Arc::new(EventHandle::new_auto_reset()?);
    let (started_tx, started_rx) = mpsc::sync_channel(1);
    let finish_requested = Arc::new(AtomicBool::new(false));
    let cancelled = Arc::new(AtomicBool::new(false));
    let worker_finish = Arc::clone(&finish_requested);
    let worker_cancel = Arc::clone(&cancelled);
    let worker_wake = Arc::clone(&wake);
    let worker = thread::Builder::new()
        .name("bonsai-mic-capture".to_owned())
        .spawn(move || {
            run_capture(
                &worker_finish,
                &worker_cancel,
                &worker_wake,
                &started_tx,
                &sender,
            );
        })?;
    Ok((
        CaptureSession {
            finish_requested,
            cancelled,
            wake,
            metrics,
            started: Some(started_rx),
            worker: Some(worker),
        },
        receiver,
    ))
}

#[cfg(test)]
mod tests {
    use super::{EventHandle, peak_level_x1000};
    use std::{
        io,
        sync::Arc,
        thread,
        time::{Duration, Instant},
    };

    #[test]
    fn peak_level_x1000_handles_silence_full_scale_and_i16_min() {
        assert_eq!(peak_level_x1000(&[]), 0);
        assert_eq!(peak_level_x1000(&[0, 0, 0, 0]), 0);
        assert_eq!(peak_level_x1000(&[0]), 0);
        assert_eq!(peak_level_x1000(&16_384_i16.to_le_bytes()), 500);
        assert_eq!(peak_level_x1000(&i16::MAX.to_le_bytes()), 999);
        assert_eq!(peak_level_x1000(&i16::MIN.to_le_bytes()), 1000);
        let mut mixed = Vec::new();
        mixed.extend_from_slice(&100_i16.to_le_bytes());
        mixed.extend_from_slice(&i16::MIN.to_le_bytes());
        mixed.push(0xAA);
        assert_eq!(peak_level_x1000(&mixed), 1000);
    }

    #[test]
    fn event_handle_wait_either_wakes_immediately_when_wake_event_is_signaled() -> io::Result<()> {
        let wasapi_event = EventHandle::new_auto_reset()?;
        let wake_event = Arc::new(EventHandle::new_auto_reset()?);
        let signal_target = Arc::clone(&wake_event);
        let thread = thread::spawn(move || {
            thread::sleep(Duration::from_millis(15));
            signal_target.signal();
        });
        let started = Instant::now();
        let woke = wasapi_event.wait_either(&wake_event, 5_000);
        let elapsed = started.elapsed();
        thread
            .join()
            .map_err(|_| io::Error::other("Signal helper thread panicked"))?;
        assert!(woke);
        assert!(elapsed < Duration::from_secs(1));
        Ok(())
    }
}
