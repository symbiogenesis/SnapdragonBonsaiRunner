//! UI-thread microphone permission and capture lifecycle.
//!
//! No microphone API is activated until an explicit start. WinRT capability
//! permission runs on the UI thread, while event-driven 16 kHz mono PCM16
//! WASAPI capture streams pause-segmented WAV chunks off-thread. Finishing and
//! cancelling a recording are separate actions.

use crate::{
    audio_stream::{LiveMetrics, LiveReceiver},
    speech::wasapi::{CaptureSession, start_capture},
};
use std::{
    io,
    time::{Duration, Instant},
};
use windows::{
    Security::Authorization::AppCapabilityAccess::{AppCapability, AppCapabilityAccessStatus},
    core::h,
};
use windows_future::{AsyncStatus, IAsyncOperation};

const START_LIMIT: Duration = Duration::from_secs(15);
const PERMISSION_LIMIT: Duration = Duration::from_mins(2);

const fn microphone_access_allowed(status: AppCapabilityAccessStatus) -> bool {
    status.0 == AppCapabilityAccessStatus::Allowed.0
}

pub(super) enum Event {
    Status(&'static str),
    Recording {
        generation: u64,
        stream: LiveReceiver,
        metrics: LiveMetrics,
    },
    Failed(&'static str),
}

#[derive(Default)]
struct Lifecycle {
    generation: u64,
    requested: bool,
    waiting: bool,
}

impl Lifecycle {
    fn begin(&mut self) -> io::Result<u64> {
        self.generation = self.generation.checked_add(1).ok_or_else(|| {
            io::Error::other("Microphone session limit reached. Restart the app.")
        })?;
        self.requested = true;
        self.waiting = false;
        Ok(self.generation)
    }

    const fn stop(&mut self) {
        self.requested = false;
        self.waiting = false;
    }

    const fn accept_clip(&mut self) {
        self.waiting = true;
    }
}

enum Pending {
    Permission(IAsyncOperation<AppCapabilityAccessStatus>),
}

impl Pending {
    fn cancel(&self) {
        let _result = match self {
            Self::Permission(operation) => operation.Cancel(),
        };
    }
}

trait AudioResource {
    fn close(self);
}

impl AudioResource for CaptureSession {
    fn close(mut self) {
        self.stop();
    }
}

/// Capture resources belong to one explicitly enabled generation.
struct CaptureResources<C> {
    capture: Option<(u64, C)>,
}

impl<C> CaptureResources<C> {
    const fn new() -> Self {
        Self { capture: None }
    }

    fn capture_for(&self, generation: u64) -> Option<&C> {
        self.capture
            .as_ref()
            .and_then(|(owner, capture)| (*owner == generation).then_some(capture))
    }

    fn capture_for_mut(&mut self, generation: u64) -> Option<&mut C> {
        self.capture
            .as_mut()
            .and_then(|(owner, capture)| (*owner == generation).then_some(capture))
    }
}

impl<C: AudioResource> CaptureResources<C> {
    fn close(&mut self) {
        if let Some((_, capture)) = self.capture.take() {
            capture.close();
        }
    }
}

pub(super) struct Microphone {
    lifecycle: Lifecycle,
    capability: Option<AppCapability>,
    resources: CaptureResources<CaptureSession>,
    pending: Option<Pending>,
    pending_stream: Option<LiveReceiver>,
    pending_since: Instant,
    recording: bool,
    checked_access: Instant,
    _apartment: crate::com_dialog::Apartment,
}

impl Microphone {
    pub(super) fn new() -> io::Result<Self> {
        let apartment = crate::com_dialog::Apartment::sta().map_err(|_| {
            io::Error::other("The UI thread cannot initialize Windows microphone access.")
        })?;
        Ok(Self {
            lifecycle: Lifecycle::default(),
            capability: None,
            resources: CaptureResources::new(),
            pending: None,
            pending_stream: None,
            pending_since: Instant::now(),
            recording: false,
            checked_access: Instant::now(),
            _apartment: apartment,
        })
    }

    pub(super) fn start(&mut self) -> io::Result<u64> {
        self.stop();
        let generation = self.lifecycle.begin()?;
        let result = self.request_access();
        if result.is_err() {
            self.stop();
            return Err(io::Error::other(
                "Windows microphone permission could not be requested. Check microphone privacy settings and app capabilities.",
            ));
        }
        Ok(generation)
    }

    fn request_access(&mut self) -> windows::core::Result<()> {
        let capability = AppCapability::Create(h!("microphone"))?;
        let request = capability.RequestAccessAsync()?;
        self.capability = Some(capability);
        self.pending = Some(Pending::Permission(request));
        self.pending_since = Instant::now();
        Ok(())
    }

    pub(super) fn stop(&mut self) {
        self.lifecycle.stop();
        self.close_capture();
        self.capability = None;
    }

    fn close_capture(&mut self) {
        if let Some(pending) = self.pending.take() {
            pending.cancel();
        }
        self.pending_stream.take();
        self.recording = false;
        self.resources.close();
    }

    /// Finish captured audio; a second click during permission/setup cancels.
    pub(super) fn finish(&mut self) -> io::Result<bool> {
        if self.recording {
            self.check_access()
                .map_err(|_| io::Error::other("Microphone permission is unavailable."))?;
            let capture = self
                .resources
                .capture_for(self.lifecycle.generation)
                .ok_or_else(|| io::Error::other("The microphone session ended."))?;
            capture.request_finish();
            self.recording = false;
            self.lifecycle.accept_clip();
            return Ok(true);
        }
        if self.lifecycle.waiting {
            return Ok(true);
        }
        self.stop();
        Ok(false)
    }

    fn check_access(&self) -> windows::core::Result<()> {
        let capability = self
            .capability
            .as_ref()
            .ok_or_else(windows::core::Error::from_thread)?;
        if !microphone_access_allowed(capability.CheckAccess()?) {
            return Err(windows::core::Error::from_thread());
        }
        Ok(())
    }

    fn begin_capture(&mut self) -> Result<(), &'static str> {
        self.check_access()
            .map_err(|_| "Microphone permission is unavailable.")?;
        let (capture, stream) =
            start_capture().map_err(|_| "Windows could not start PCM microphone recording.")?;
        self.resources.capture = Some((self.lifecycle.generation, capture));
        self.pending_stream = Some(stream);
        self.pending_since = Instant::now();
        self.recording = false;
        self.checked_access = Instant::now();
        Ok(())
    }

    pub(super) fn poll(&mut self) -> Option<Event> {
        if !self.lifecycle.requested {
            return None;
        }
        match self.advance() {
            Ok(event) => event,
            Err(message) => {
                self.stop();
                Some(Event::Failed(message))
            }
        }
    }

    fn advance(&mut self) -> Result<Option<Event>, &'static str> {
        if let Some(Pending::Permission(operation)) = &self.pending {
            if self.pending_since.elapsed() >= PERMISSION_LIMIT {
                let _cancelled = operation.Cancel();
                self.pending = None;
                return Err(
                    "Windows microphone access timed out. Enable the microphone again to retry.",
                );
            }
            let status = match operation.Status() {
                Ok(status) => status,
                Err(_) => {
                    self.pending = None;
                    return Err("Windows microphone operation failed.");
                }
            };
            if status == AsyncStatus::Started {
                return Ok(None);
            }
            let result = operation.GetResults();
            self.pending = None;
            let status = result
                .map_err(|_| "Windows microphone permission was cancelled or unavailable.")?;
            if !microphone_access_allowed(status) {
                return Err(
                    "Windows microphone permission was denied. Check microphone privacy settings and app capabilities.",
                );
            }
            self.begin_capture()?;
            return Ok(Some(Event::Status("Starting microphone recording...")));
        }
        if !self.lifecycle.waiting && self.checked_access.elapsed() >= Duration::from_secs(1) {
            self.check_access().map_err(
                |_| "Microphone permission was revoked. Check Windows privacy settings.",
            )?;
            self.checked_access = Instant::now();
        }
        if !self.recording
            && !self.lifecycle.waiting
            && let Some(capture) = self.resources.capture_for_mut(self.lifecycle.generation)
        {
            match capture.poll_started() {
                Some(Ok(())) => {
                    self.recording = true;
                    let metrics = capture.metrics();
                    let stream = self
                        .pending_stream
                        .take()
                        .ok_or("Windows microphone stream was unavailable.")?;
                    return Ok(Some(Event::Recording {
                        generation: self.lifecycle.generation,
                        stream,
                        metrics,
                    }));
                }
                Some(Err(message)) => return Err(message),
                None => {
                    if self.pending_since.elapsed() >= START_LIMIT {
                        return Err(
                            "Windows could not start the microphone within its startup deadline.",
                        );
                    }
                    return Ok(None);
                }
            }
        }
        if self
            .resources
            .capture_for_mut(self.lifecycle.generation)
            .is_some_and(CaptureSession::is_finished)
        {
            self.resources.close();
            if self.recording {
                self.recording = false;
                self.lifecycle.accept_clip();
            }
        }
        Ok(None)
    }
}

impl Drop for Microphone {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AppCapabilityAccessStatus, AudioResource, CaptureResources, Lifecycle,
        microphone_access_allowed,
    };
    use std::{cell::Cell, io, rc::Rc};

    struct Resource(Rc<Cell<usize>>);
    impl AudioResource for Resource {
        fn close(self) {
            self.0.set(self.0.get() + 1);
        }
    }

    #[test]
    fn microphone_consent_rejects_every_denied_prompt_and_unknown_status() {
        assert!(microphone_access_allowed(
            AppCapabilityAccessStatus::Allowed
        ));
        for denied in [
            AppCapabilityAccessStatus::DeniedBySystem,
            AppCapabilityAccessStatus::NotDeclaredByApp,
            AppCapabilityAccessStatus::DeniedByUser,
            AppCapabilityAccessStatus::UserPromptRequired,
            AppCapabilityAccessStatus(-1),
            AppCapabilityAccessStatus(i32::MAX),
        ] {
            // A prior grant must not survive the next observed access status.
            assert!(microphone_access_allowed(
                AppCapabilityAccessStatus::Allowed
            ));
            assert!(!microphone_access_allowed(denied));
        }
    }

    #[test]
    fn microphone_cleanup_closes_each_resource_once_and_rejects_stale_owners() -> io::Result<()> {
        let capture_closes = Rc::new(Cell::new(0));
        let mut lifecycle = Lifecycle::default();
        let first = lifecycle.begin()?;
        let mut resources = CaptureResources::new();
        resources.capture = Some((first, Resource(Rc::clone(&capture_closes))));
        assert!(resources.capture_for(first).is_some());
        assert!(resources.capture_for_mut(first).is_some());
        assert!(resources.capture_for(first + 1).is_none());

        lifecycle.stop();
        resources.close();
        resources.close();
        assert_eq!(capture_closes.get(), 1);
        assert!(!lifecycle.requested && !lifecycle.waiting);
        let second = lifecycle.begin()?;
        assert_ne!(first, second);
        assert!(resources.capture_for(first).is_none());
        assert!(resources.capture_for(second).is_none());
        Ok(())
    }

    #[test]
    fn completed_utterance_releases_capture_and_waits_without_restarting() -> io::Result<()> {
        let capture_closes = Rc::new(Cell::new(0));
        let mut lifecycle = Lifecycle::default();
        let generation = lifecycle.begin()?;
        let mut resources = CaptureResources::new();
        resources.capture = Some((generation, Resource(Rc::clone(&capture_closes))));
        resources.close();
        lifecycle.accept_clip();
        assert_eq!(capture_closes.get(), 1);
        assert!(resources.capture_for(generation).is_none());
        assert!(lifecycle.requested && lifecycle.waiting);

        // Revocation and explicit disabling both take this full-close path.
        lifecycle.accept_clip();
        lifecycle.stop();
        resources.close();
        assert_eq!(capture_closes.get(), 1);
        assert!(resources.capture_for(generation).is_none());
        assert!(!lifecycle.requested && !lifecycle.waiting);
        let next = lifecycle.begin()?;
        assert!(resources.capture_for(next).is_none());
        assert_ne!(next, generation);
        Ok(())
    }

    #[test]
    fn cancellation_invalidates_the_utterance_before_a_new_generation() -> io::Result<()> {
        let mut lifecycle = Lifecycle::default();
        let old = lifecycle.begin()?;
        lifecycle.accept_clip();
        lifecycle.stop();
        assert!(!lifecycle.requested && !lifecycle.waiting);
        let current = lifecycle.begin()?;
        assert_ne!(current, old);
        lifecycle.accept_clip();
        assert_eq!(lifecycle.generation, current);
        assert!(lifecycle.requested && lifecycle.waiting);
        Ok(())
    }

    #[test]
    fn exhausted_generations_cannot_reuse_an_old_session() {
        let mut lifecycle = Lifecycle {
            generation: u64::MAX,
            requested: false,
            waiting: false,
        };
        assert!(lifecycle.begin().is_err());
        assert!(!lifecycle.requested);
    }
}
