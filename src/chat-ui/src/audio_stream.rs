//! Shared pause-aware PCM16 segmentation and unified chunk streams for files and live capture.
#![forbid(unsafe_code)]
#![expect(
    clippy::redundant_pub_crate,
    reason = "Only the audio importer, speech worker, and window share this crate-private stream boundary."
)]
#![expect(
    dead_code,
    reason = "Live capture and unified source methods are wired in the immediately following commits."
)]

use std::{
    collections::VecDeque,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

pub(crate) const MAX_SAMPLES: usize = 16_000 * 30;
pub(crate) const MAX_PCM_BYTES: usize = MAX_SAMPLES * 2;
pub(crate) const MIN_PAUSE_SAMPLES: usize = 16_000 * 25;
pub(crate) const TICKS_PER_SECOND: i64 = 10_000_000;
const MAX_QUEUED_LIVE_CHUNKS: usize = 32;
const LIVE_CHUNK_WORKING_BYTES: u64 = 6 * (16_000 * 2 * 30 + 65_536);

pub(crate) const CODEC_FAILURE: &str =
    "Could not read this audio file with the installed Windows codecs. Try a WAV or MP3 file.";
pub(crate) const CHUNK_TOO_LONG: &str = "The Windows decoder returned an invalid audio segment. Transcription stopped. Your draft was kept.";
pub(crate) const MEMORY_FAILURE: &str = "There is not enough available memory to decode the next audio segment. Close other apps and try again. Your draft was kept.";
const LIVE_MEMORY_FAILURE: &str = "There is not enough available memory to capture more microphone audio. Close other apps and try again. Any completed transcript is available to view or copy.";
const LIVE_BACKLOG_FAILURE: &str = "Microphone transcription fell behind live speech and reached its buffer limit. Any completed transcript is available to view or copy.";
const LIVE_CAPTURE_DROPPED: &str = "Microphone capture stopped unexpectedly. Any completed transcript is available to view or copy.";
const FILE_ENDED_UNEXPECTEDLY: &str =
    "The audio file ended unexpectedly. Any completed transcript is available to view or copy.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InputKind {
    Microphone,
    File,
}

pub(crate) struct AudioChunk {
    pub(crate) wav: Vec<u8>,
    pub(crate) start: Duration,
    pub(crate) end: Duration,
    pub(crate) total: Duration,
    pub(crate) last: bool,
}

pub(crate) fn sample_duration(samples: u64) -> Result<Duration, &'static str> {
    let seconds = samples / 16_000;
    let nanos = u32::try_from((samples % 16_000) * 62_500).map_err(|_| CHUNK_TOO_LONG)?;
    Ok(Duration::new(seconds, nanos))
}

fn cut_pending_wav(
    pending: &mut Vec<u8>,
    last: bool,
    memory_failure: &'static str,
) -> Result<(Vec<u8>, usize), &'static str> {
    let length = pending.len();
    if length == 0 || !length.is_multiple_of(2) || length / 2 > MAX_SAMPLES {
        return Err(CHUNK_TOO_LONG);
    }
    let samples = length / 2;
    let boundary = if last {
        samples
    } else {
        bonsai_audio::pcm16_pause_boundary_adaptive(pending, 16_000, MIN_PAUSE_SAMPLES.min(samples))
            .ok_or(CODEC_FAILURE)?
    };
    let bytes = boundary * 2;
    let header = bonsai_audio::mono_pcm16_header(16_000, boundary).ok_or(CODEC_FAILURE)?;
    let mut wav = Vec::new();
    wav.try_reserve_exact(bytes + 44)
        .map_err(|_| memory_failure)?;
    wav.extend_from_slice(&header);
    wav.extend_from_slice(&pending[..bytes]);
    pending.copy_within(bytes.., 0);
    pending.truncate(length - bytes);
    Ok((wav, boundary))
}

pub(crate) fn pause_segment(
    pending: &mut Vec<u8>,
    data: &[u8],
    last: bool,
) -> Result<Vec<u8>, &'static str> {
    if data.is_empty() || !data.len().is_multiple_of(2) {
        return Err(CODEC_FAILURE);
    }
    let length = pending
        .len()
        .checked_add(data.len())
        .ok_or(CHUNK_TOO_LONG)?;
    if !pending.len().is_multiple_of(2) || length / 2 > MAX_SAMPLES {
        return Err(CHUNK_TOO_LONG);
    }
    pending
        .try_reserve_exact(data.len())
        .map_err(|_| MEMORY_FAILURE)?;
    pending.extend_from_slice(data);
    cut_pending_wav(pending, last, MEMORY_FAILURE).map(|(wav, _)| wav)
}

/// Push-based pause-aware segmenter for live 16 kHz mono PCM16 capture.
pub(crate) struct PcmSegmenter {
    pending: Vec<u8>,
    emitted_samples: u64,
}

impl PcmSegmenter {
    pub(crate) fn new() -> Self {
        Self {
            pending: Vec::new(),
            emitted_samples: 0,
        }
    }

    pub(crate) fn push(
        &mut self,
        mut pcm: &[u8],
        mut emit: impl FnMut(AudioChunk) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        if !pcm.len().is_multiple_of(2) {
            return Err(CODEC_FAILURE);
        }
        while !pcm.is_empty() {
            let room = MAX_PCM_BYTES.saturating_sub(self.pending.len());
            let take = pcm.len().min(room);
            self.pending
                .try_reserve(take)
                .map_err(|_| LIVE_MEMORY_FAILURE)?;
            self.pending.extend_from_slice(&pcm[..take]);
            pcm = &pcm[take..];
            if self.pending.len() == MAX_PCM_BYTES {
                self.emit_pending(false, &mut emit)?;
            }
        }
        Ok(())
    }

    pub(crate) fn push_silence(
        &mut self,
        mut byte_len: usize,
        mut emit: impl FnMut(AudioChunk) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        if !byte_len.is_multiple_of(2) {
            return Err(CODEC_FAILURE);
        }
        while byte_len > 0 {
            let room = MAX_PCM_BYTES.saturating_sub(self.pending.len());
            let take = byte_len.min(room);
            self.pending
                .try_reserve(take)
                .map_err(|_| LIVE_MEMORY_FAILURE)?;
            self.pending.resize(self.pending.len() + take, 0);
            byte_len -= take;
            if self.pending.len() == MAX_PCM_BYTES {
                self.emit_pending(false, &mut emit)?;
            }
        }
        Ok(())
    }

    pub(crate) fn finish(
        &mut self,
        mut emit: impl FnMut(AudioChunk) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        if !self.pending.is_empty() {
            self.emit_pending(true, &mut emit)?;
        }
        Ok(())
    }

    fn emit_pending(
        &mut self,
        last: bool,
        emit: &mut impl FnMut(AudioChunk) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        let (wav, boundary) = cut_pending_wav(&mut self.pending, last, LIVE_MEMORY_FAILURE)?;
        let samples = u64::try_from(boundary).map_err(|_| CHUNK_TOO_LONG)?;
        let next_sample = self
            .emitted_samples
            .checked_add(samples)
            .ok_or(CHUNK_TOO_LONG)?;
        let start = sample_duration(self.emitted_samples)?;
        let end = sample_duration(next_sample)?;
        self.emitted_samples = next_sample;
        emit(AudioChunk {
            wav,
            start,
            end,
            total: if last { end } else { Duration::ZERO },
            last,
        })
    }
}

#[derive(Default)]
struct LiveQueue {
    chunks: VecDeque<AudioChunk>,
    finished: bool,
    error: Option<&'static str>,
    closed: bool,
}

struct LiveShared {
    queue: Mutex<LiveQueue>,
    wake: Condvar,
    cancelled: AtomicBool,
}

pub(crate) struct LiveSender {
    shared: Arc<LiveShared>,
}

pub(crate) struct LiveReceiver {
    shared: Arc<LiveShared>,
}

pub(crate) fn live_channel() -> (LiveSender, LiveReceiver) {
    let shared = Arc::new(LiveShared {
        queue: Mutex::new(LiveQueue::default()),
        wake: Condvar::new(),
        cancelled: AtomicBool::new(false),
    });
    (
        LiveSender {
            shared: Arc::clone(&shared),
        },
        LiveReceiver { shared },
    )
}

fn check_live_memory() -> Result<(), &'static str> {
    let available = bonsai_windows_process::memory_status().map_err(|_| LIVE_MEMORY_FAILURE)?;
    if available.available_physical_bytes < LIVE_CHUNK_WORKING_BYTES
        || available.available_commit_bytes < LIVE_CHUNK_WORKING_BYTES
    {
        Err(LIVE_MEMORY_FAILURE)
    } else {
        Ok(())
    }
}

impl LiveSender {
    pub(crate) fn send_chunk(&self, chunk: AudioChunk) -> Result<(), &'static str> {
        self.send_chunk_with_memory_check(chunk, check_live_memory)
    }

    pub(crate) fn send_chunk_with_memory_check(
        &self,
        chunk: AudioChunk,
        check_memory: impl FnOnce() -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        if self.is_cancelled() {
            return Err("Audio capture cancelled.");
        }
        if let Err(message) = check_memory() {
            self.fail(message);
            return Err(message);
        }
        let Ok(mut queue) = self.shared.queue.lock() else {
            return Err(LIVE_CAPTURE_DROPPED);
        };
        if self.is_cancelled() {
            return Err("Audio capture cancelled.");
        }
        if queue.chunks.len() >= MAX_QUEUED_LIVE_CHUNKS {
            let _ = queue.error.get_or_insert(LIVE_BACKLOG_FAILURE);
            self.shared.wake.notify_all();
            return Err(LIVE_BACKLOG_FAILURE);
        }
        queue.chunks.push_back(chunk);
        self.shared.wake.notify_all();
        Ok(())
    }

    pub(crate) fn finish(&self) {
        if let Ok(mut queue) = self.shared.queue.lock() {
            queue.finished = true;
            self.shared.wake.notify_all();
        }
    }

    pub(crate) fn fail(&self, message: &'static str) {
        if let Ok(mut queue) = self.shared.queue.lock() {
            let _ = queue.error.get_or_insert(message);
            self.shared.wake.notify_all();
        }
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        self.shared.cancelled.load(Ordering::Acquire)
    }

    pub(crate) fn cancel(&self) {
        self.shared.cancelled.store(true, Ordering::Release);
        if let Ok(mut queue) = self.shared.queue.lock() {
            queue.chunks.clear();
            self.shared.wake.notify_all();
        }
    }
}

impl Drop for LiveSender {
    fn drop(&mut self) {
        if let Ok(mut queue) = self.shared.queue.lock() {
            queue.closed = true;
            self.shared.wake.notify_all();
        }
    }
}

pub(crate) enum PollChunk {
    Ready(AudioChunk),
    Pending,
    Finished,
    Error(&'static str),
}

impl LiveReceiver {
    pub(crate) fn poll(&self) -> PollChunk {
        if self.shared.cancelled.load(Ordering::Acquire) {
            return PollChunk::Error("Audio capture cancelled.");
        }
        let Ok(mut queue) = self.shared.queue.lock() else {
            return PollChunk::Error(LIVE_CAPTURE_DROPPED);
        };
        if let Some(chunk) = queue.chunks.pop_front() {
            return PollChunk::Ready(chunk);
        }
        if let Some(message) = queue.error {
            return PollChunk::Error(message);
        }
        if queue.finished {
            return PollChunk::Finished;
        }
        if queue.closed {
            return PollChunk::Error(LIVE_CAPTURE_DROPPED);
        }
        PollChunk::Pending
    }

    pub(crate) fn cancel(&self) {
        self.shared.cancelled.store(true, Ordering::Release);
        if let Ok(mut queue) = self.shared.queue.lock() {
            queue.chunks.clear();
            self.shared.wake.notify_all();
        }
    }
}

impl Drop for LiveReceiver {
    fn drop(&mut self) {
        self.cancel();
    }
}

pub(crate) enum AudioSource {
    File {
        first: Option<AudioChunk>,
        session: crate::audio_import::Session,
    },
    Microphone(LiveReceiver),
}

impl AudioSource {
    pub(crate) const fn kind(&self) -> InputKind {
        match self {
            Self::File { .. } => InputKind::File,
            Self::Microphone(_) => InputKind::Microphone,
        }
    }

    pub(crate) fn initial_bytes(&self) -> usize {
        match self {
            Self::File {
                first: Some(first), ..
            } => first.wav.len(),
            Self::File { first: None, .. } | Self::Microphone(_) => 0,
        }
    }

    pub(crate) fn poll_chunk(&mut self) -> PollChunk {
        match self {
            Self::File { first, session } => {
                if let Some(chunk) = first.take() {
                    return PollChunk::Ready(chunk);
                }
                match session.poll() {
                    Some(Ok(Some(chunk))) => PollChunk::Ready(chunk),
                    Some(Ok(None)) => PollChunk::Error(FILE_ENDED_UNEXPECTEDLY),
                    Some(Err(message)) => PollChunk::Error(message),
                    None => PollChunk::Pending,
                }
            }
            Self::Microphone(receiver) => receiver.poll(),
        }
    }

    pub(crate) fn advance(&mut self) {
        if let Self::File { session, .. } = self {
            session.advance();
        }
    }

    pub(crate) fn cancel(&self) {
        match self {
            Self::File { session, .. } => session.cancel(),
            Self::Microphone(receiver) => receiver.cancel(),
        }
    }
}

#[cfg(test)]
impl AudioSource {
    pub(crate) fn file_fixture(
        chunks: Vec<Result<Option<AudioChunk>, &'static str>>,
    ) -> std::io::Result<Self> {
        let mut session = crate::audio_import::Session::fixture(chunks)?;
        let until = std::time::Instant::now() + Duration::from_secs(2);
        let first = loop {
            if let Some(result) = session.poll() {
                break result
                    .map_err(std::io::Error::other)?
                    .ok_or_else(|| std::io::Error::other("Missing first file segment"))?;
            }
            if std::time::Instant::now() >= until {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    "First file segment was not delivered",
                ));
            }
            std::thread::sleep(Duration::from_millis(1));
        };
        Ok(Self::File {
            first: Some(first),
            session,
        })
    }

    pub(crate) fn single_wav_fixture(wav: Vec<u8>) -> std::io::Result<Self> {
        let end = Duration::from_secs(1);
        Self::file_fixture(vec![Ok(Some(AudioChunk {
            wav,
            start: Duration::ZERO,
            end,
            total: end,
            last: true,
        }))])
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CHUNK_TOO_LONG, LIVE_BACKLOG_FAILURE, LIVE_CAPTURE_DROPPED, MAX_PCM_BYTES,
        MAX_QUEUED_LIVE_CHUNKS, MAX_SAMPLES, PcmSegmenter, PollChunk, live_channel, pause_segment,
        sample_duration,
    };
    use std::{io, time::Duration};

    #[test]
    fn segment_sample_clock_retains_subsecond_precision() {
        assert_eq!(sample_duration(16_001), Ok(Duration::new(1, 62_500)));
    }

    #[test]
    fn pause_segments_preserve_samples_across_cuts_and_the_final_tail() -> io::Result<()> {
        let count = MAX_SAMPLES * 3 + 17;
        let mut original = Vec::with_capacity(count * 2);
        for index in 0..count {
            let sample = if (16_000 * 27..16_000 * 28).contains(&index)
                || (16_000 * 54..16_000 * 55).contains(&index)
            {
                0
            } else {
                1_000_i16 + i16::try_from(index % 20_000).unwrap_or_default()
            };
            original.extend_from_slice(&sample.to_le_bytes());
        }
        let mut pending = Vec::new();
        let mut emitted = Vec::new();
        let mut decoded = 0;
        let mut lengths = Vec::new();
        while decoded < original.len() {
            let capacity = MAX_SAMPLES * 2 - pending.len();
            let end = (decoded + capacity).min(original.len());
            let segment =
                pause_segment(&mut pending, &original[decoded..end], end == original.len())
                    .map_err(io::Error::other)?;
            let data = bonsai_audio::mono_pcm16_data(&segment, 16_000, 480_000)
                .ok_or_else(|| io::Error::other("Invalid segment"))?;
            lengths.push(data.len() / 2);
            emitted.extend_from_slice(data);
            decoded = end;
        }
        assert!((16_000 * 27..16_000 * 28).contains(&lengths[0]));
        assert!(lengths.iter().all(|length| *length <= MAX_SAMPLES));
        assert_eq!(pending, Vec::<u8>::new());
        assert_eq!(emitted, original);
        Ok(())
    }

    #[test]
    fn pause_segments_keep_continuous_speech_and_short_final_audio() -> io::Result<()> {
        let mut pending = Vec::new();
        let original = i16::MIN.to_le_bytes().repeat(MAX_SAMPLES);
        let segment = pause_segment(&mut pending, &original, false).map_err(io::Error::other)?;
        assert_eq!(
            bonsai_audio::mono_pcm16_data(&segment, 16_000, 480_000),
            Some(original.as_slice())
        );
        assert_eq!(pending, Vec::<u8>::new());
        pending.extend_from_slice(&[1, 2, 3, 4]);
        let segment = pause_segment(&mut pending, &[5, 6], true).map_err(io::Error::other)?;
        assert_eq!(
            bonsai_audio::mono_pcm16_data(&segment, 16_000, 480_000),
            Some(&[1, 2, 3, 4, 5, 6][..])
        );
        assert_eq!(pending, Vec::<u8>::new());
        Ok(())
    }

    #[test]
    fn pause_segments_reject_corrupt_or_overlength_pcm_without_dropping_tail() {
        let mut pending = vec![1, 2];
        assert_eq!(
            pause_segment(&mut pending, &[], false),
            Err(super::CODEC_FAILURE)
        );
        let data = vec![0; MAX_SAMPLES * 2];
        assert_eq!(
            pause_segment(&mut pending, &data, false),
            Err(CHUNK_TOO_LONG)
        );
        assert_eq!(pending, vec![1, 2]);
        pending.push(3);
        assert_eq!(
            pause_segment(&mut pending, &[4, 5], true),
            Err(CHUNK_TOO_LONG)
        );
        assert_eq!(pending, vec![1, 2, 3]);
        assert_eq!(
            pause_segment(&mut pending, &[1], true),
            Err(super::CODEC_FAILURE)
        );
    }

    #[test]
    fn live_pcm_segmenter_streams_over_one_minute_preserving_all_samples_and_timestamps()
    -> io::Result<()> {
        // 95 seconds of 16 kHz mono PCM16 with pauses around 27 s, 55 s, and 82 s.
        let total_samples = 16_000 * 95;
        let mut original = Vec::with_capacity(total_samples * 2);
        for index in 0..total_samples {
            let pause = (16_000 * 27..16_000 * 28).contains(&index)
                || (16_000 * 55..16_000 * 56).contains(&index)
                || (16_000 * 82..16_000 * 83).contains(&index);
            let sample = if pause {
                0
            } else {
                1_200_i16 + i16::try_from(index % 15_000).unwrap_or_default()
            };
            original.extend_from_slice(&sample.to_le_bytes());
        }
        let mut segmenter = PcmSegmenter::new();
        let mut chunks = Vec::new();
        // Feed small 10 ms packets (320 bytes) just like shared-mode WASAPI capture.
        for packet in original.chunks(320) {
            segmenter
                .push(packet, |chunk| {
                    chunks.push(chunk);
                    Ok(())
                })
                .map_err(io::Error::other)?;
        }
        segmenter
            .finish(|chunk| {
                chunks.push(chunk);
                Ok(())
            })
            .map_err(io::Error::other)?;

        assert!(chunks.len() >= 4);
        let mut expected_start = Duration::ZERO;
        let mut reassembled = Vec::new();
        for (index, chunk) in chunks.iter().enumerate() {
            assert_eq!(chunk.start, expected_start);
            assert!(chunk.end > chunk.start);
            assert_eq!(chunk.last, index + 1 == chunks.len());
            if chunk.last {
                assert_eq!(chunk.total, chunk.end);
            } else {
                assert_eq!(chunk.total, Duration::ZERO);
            }
            let data = bonsai_audio::mono_pcm16_data(&chunk.wav, 16_000, 480_000)
                .ok_or_else(|| io::Error::other("Invalid segmented WAV"))?;
            reassembled.extend_from_slice(data);
            expected_start = chunk.end;
        }
        assert_eq!(expected_start, Duration::from_secs(95));
        assert_eq!(reassembled, original);
        Ok(())
    }

    #[test]
    fn live_pcm_segmenter_handles_silence_zero_tail_and_exact_boundary() -> io::Result<()> {
        let mut empty = PcmSegmenter::new();
        let mut chunks = Vec::new();
        empty
            .finish(|chunk| {
                chunks.push(chunk);
                Ok(())
            })
            .map_err(io::Error::other)?;
        assert!(chunks.is_empty());

        let mut segmenter = PcmSegmenter::new();
        // Continuous non-zero audio for exactly 30 s + silent push exceeding 30 s.
        let loud = 4_000_i16.to_le_bytes().repeat(MAX_SAMPLES);
        segmenter
            .push(&loud, |chunk| {
                chunks.push(chunk);
                Ok(())
            })
            .map_err(io::Error::other)?;
        assert_eq!(chunks.len(), 1);
        assert!(!chunks[0].last);
        assert_eq!(chunks[0].end, Duration::from_secs(30));

        segmenter
            .push_silence(MAX_PCM_BYTES + 320, |chunk| {
                chunks.push(chunk);
                Ok(())
            })
            .map_err(io::Error::other)?;
        assert_eq!(chunks.len(), 2);
        assert!(!chunks[1].last);
        assert_eq!(chunks[1].end, Duration::from_secs(60));

        segmenter
            .finish(|chunk| {
                chunks.push(chunk);
                Ok(())
            })
            .map_err(io::Error::other)?;
        assert_eq!(chunks.len(), 3);
        assert!(chunks[2].last);
        assert_eq!(chunks[2].start, Duration::from_secs(60));
        assert_eq!(chunks[2].end, Duration::new(60, 10_000_000));
        Ok(())
    }

    #[test]
    fn live_channel_enforces_backlog_memory_cancellation_and_unexpected_drop() -> io::Result<()> {
        let chunk = || super::AudioChunk {
            wav: vec![1, 2, 3, 4],
            start: Duration::ZERO,
            end: Duration::from_secs(1),
            total: Duration::ZERO,
            last: false,
        };

        let (sender, receiver) = live_channel();
        for _ in 0..MAX_QUEUED_LIVE_CHUNKS {
            sender
                .send_chunk_with_memory_check(chunk(), || Ok(()))
                .map_err(io::Error::other)?;
        }
        assert_eq!(
            sender.send_chunk_with_memory_check(chunk(), || Ok(())),
            Err(LIVE_BACKLOG_FAILURE)
        );
        for _ in 0..MAX_QUEUED_LIVE_CHUNKS {
            assert!(matches!(receiver.poll(), PollChunk::Ready(_)));
        }
        assert!(matches!(
            receiver.poll(),
            PollChunk::Error(LIVE_BACKLOG_FAILURE)
        ));

        let (sender, receiver) = live_channel();
        assert_eq!(
            sender.send_chunk_with_memory_check(chunk(), || Err("low memory")),
            Err("low memory")
        );
        assert!(matches!(receiver.poll(), PollChunk::Error("low memory")));

        let (sender, receiver) = live_channel();
        sender
            .send_chunk_with_memory_check(chunk(), || Ok(()))
            .map_err(io::Error::other)?;
        receiver.cancel();
        assert!(sender.is_cancelled());
        assert!(matches!(receiver.poll(), PollChunk::Error(_)));

        let (sender, receiver) = live_channel();
        drop(sender);
        assert!(matches!(
            receiver.poll(),
            PollChunk::Error(LIVE_CAPTURE_DROPPED)
        ));

        let (sender, receiver) = live_channel();
        sender
            .send_chunk_with_memory_check(chunk(), || Ok(()))
            .map_err(io::Error::other)?;
        sender.finish();
        assert!(matches!(receiver.poll(), PollChunk::Ready(_)));
        assert!(matches!(receiver.poll(), PollChunk::Finished));
        Ok(())
    }

    #[test]
    fn audio_source_adapts_file_and_microphone_streams_uniformly() -> io::Result<()> {
        let mut mic = {
            let (sender, receiver) = live_channel();
            sender
                .send_chunk_with_memory_check(
                    super::AudioChunk {
                        wav: vec![1, 2],
                        start: Duration::ZERO,
                        end: Duration::from_secs(1),
                        total: Duration::ZERO,
                        last: true,
                    },
                    || Ok(()),
                )
                .map_err(io::Error::other)?;
            sender.finish();
            super::AudioSource::Microphone(receiver)
        };
        assert_eq!(mic.kind(), super::InputKind::Microphone);
        assert_eq!(mic.initial_bytes(), 0);
        assert!(matches!(mic.poll_chunk(), PollChunk::Ready(chunk) if chunk.wav == [1, 2]));
        assert!(matches!(mic.poll_chunk(), PollChunk::Finished));

        let mut file = super::AudioSource::single_wav_fixture(vec![3, 4])?;
        assert_eq!(file.kind(), super::InputKind::File);
        assert_eq!(file.initial_bytes(), 2);
        assert!(matches!(file.poll_chunk(), PollChunk::Ready(chunk) if chunk.wav == [3, 4] && chunk.last));
        Ok(())
    }
}
