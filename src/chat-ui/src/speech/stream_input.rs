//! Unified sequential ASR driver for live microphone streams and imported audio files.

use super::{AtomicU64, Event, Input, Ordering, POLL, Sender, Service, canary};
use crate::audio_stream::{AudioSource, InputKind, PollChunk};

pub(super) fn transcribe(
    mut input: Option<&mut Input>,
    generation: u64,
    mut source: AudioSource,
    current: &AtomicU64,
    events: &Sender<Event>,
) {
    let mut transcribed_chunks = 0_usize;
    let result = match input.as_deref_mut() {
        None => Err(canary::Failure::Message(match source.kind() {
            InputKind::File => {
                "Qwen3-ASR 1.7B is unavailable. Restart the app to prepare speech, then try the audio file again."
            }
            InputKind::Microphone => {
                "Speech input is unavailable. Open Settings > Voice to review speech setup and try again."
            }
        })),
        Some(input) => {
            let mut driver = InputDriver {
                input,
                generation,
                current,
            };
            run(
                generation,
                &mut source,
                current,
                events,
                &mut driver,
                &mut transcribed_chunks,
            )
        }
    };
    if result.is_err() {
        source.cancel();
    }
    if result.is_ok() && transcribed_chunks == 0 {
        if let Some(input) = input {
            input.clear();
        }
        if current.load(Ordering::Acquire) == generation {
            let _sent = events.send(Event::TranscriptFinished { generation });
        }
        return;
    }
    super::finish_input_transcription(input, generation, current, events, result, |()| {
        Event::TranscriptFinished { generation }
    });
}

trait Driver {
    fn prepare(&mut self) -> Result<(), canary::Failure>;
    fn check_service(&self) -> Result<(), canary::Failure>;
    fn transcribe(&mut self, wav: &[u8]) -> Result<String, canary::Failure>;
    fn admit(&mut self, length: usize) -> Result<(), canary::Failure>;
}

struct InputDriver<'a> {
    input: &'a mut Input,
    generation: u64,
    current: &'a AtomicU64,
}

impl Driver for InputDriver<'_> {
    fn prepare(&mut self) -> Result<(), canary::Failure> {
        self.input.prepare(self.generation, self.current)
    }

    fn check_service(&self) -> Result<(), canary::Failure> {
        self.input.service.as_ref().map_or(Ok(()), Service::check)
    }

    fn transcribe(&mut self, wav: &[u8]) -> Result<String, canary::Failure> {
        self.input.transcribe(self.generation, wav, self.current)
    }

    fn admit(&mut self, length: usize) -> Result<(), canary::Failure> {
        admit_text(length)
    }
}

fn run(
    generation: u64,
    source: &mut AudioSource,
    current: &AtomicU64,
    events: &Sender<Event>,
    driver: &mut (impl Driver + ?Sized),
    transcribed_chunks: &mut usize,
) -> Result<(), canary::Failure> {
    if source.kind() == InputKind::Microphone {
        driver.prepare()?;
    }
    let mut retained_bytes = 0_usize;
    loop {
        check(generation, current)?;
        let chunk = match source.wait_chunk(POLL) {
            PollChunk::Ready(chunk) => chunk,
            PollChunk::Pending => {
                driver.check_service()?;
                continue;
            }
            PollChunk::Finished => return Ok(()),
            PollChunk::Error(message) => return Err(canary::Failure::Message(message)),
        };
        let _sent = events.send(Event::TranscriptProgress {
            generation,
            progress: Some(super::TranscriptProgress {
                start: chunk.start,
                end: chunk.end,
                total: chunk.total,
            }),
        });
        // Let the file importer decode one segment ahead while ASR handles this request.
        if !chunk.last {
            source.advance();
        }
        if crate::audio_stream::is_digital_silence_wav(&chunk.wav) {
            if chunk.last {
                return Ok(());
            }
            drop(chunk);
            let _sent = events.send(Event::TranscriptProgress {
                generation,
                progress: None,
            });
            continue;
        }
        let text = driver.transcribe(&chunk.wav)?;
        *transcribed_chunks += 1;
        check(generation, current)?;
        // The response is request-bounded, while the complete transcript has no
        // fixed length cap. Check actual RAM/commit before retaining each part.
        retained_bytes = retained_bytes.saturating_add(text.len()).saturating_add(1);
        // Growing a String may allocate a new complete buffer before releasing
        // its previous allocation. Admit that peak, not just this small part.
        driver.admit(retained_bytes)?;
        if events
            .send(Event::TranscriptPart { generation, text })
            .is_err()
        {
            return Err(canary::Failure::Cancelled);
        }
        if chunk.last {
            return Ok(());
        }
        drop(chunk);
        let _sent = events.send(Event::TranscriptProgress {
            generation,
            progress: None,
        });
    }
}

fn admit_text(length: usize) -> Result<(), canary::Failure> {
    let memory = bonsai_windows_process::memory_status().map_err(|_| {
        canary::Failure::Message(
            "Transcription stopped because available memory could not be checked. Any completed transcript is available to view or copy.",
        )
    })?;
    // Allow a new complete String allocation and its handoff copies while the
    // previous retained allocation is still live.
    let growth = u64::try_from(length).unwrap_or(u64::MAX).saturating_mul(3);
    if memory
        .available_physical_bytes
        .min(memory.available_commit_bytes)
        < growth
    {
        return Err(canary::Failure::Message(
            "Not enough available memory to retain more transcript. Close other apps and try again. Any completed transcript is available to view or copy.",
        ));
    }
    Ok(())
}

fn check(generation: u64, current: &AtomicU64) -> Result<(), canary::Failure> {
    if current.load(Ordering::Acquire) == generation {
        Ok(())
    } else {
        Err(canary::Failure::Cancelled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_import::Session;
    use crate::audio_stream::{AudioChunk, live_channel};
    use std::{
        io,
        sync::mpsc,
        time::{Duration, Instant},
    };

    struct StubDriver<P, C, T, A> {
        prepare_fn: P,
        check_fn: C,
        transcribe_fn: T,
        admit_fn: A,
    }

    impl<P, C, T, A> Driver for StubDriver<P, C, T, A>
    where
        P: FnMut() -> Result<(), canary::Failure>,
        C: Fn() -> Result<(), canary::Failure>,
        T: FnMut(&[u8]) -> Result<String, canary::Failure>,
        A: FnMut(usize) -> Result<(), canary::Failure>,
    {
        fn prepare(&mut self) -> Result<(), canary::Failure> {
            (self.prepare_fn)()
        }

        fn check_service(&self) -> Result<(), canary::Failure> {
            (self.check_fn)()
        }

        fn transcribe(&mut self, wav: &[u8]) -> Result<String, canary::Failure> {
            (self.transcribe_fn)(wav)
        }

        fn admit(&mut self, length: usize) -> Result<(), canary::Failure> {
            (self.admit_fn)(length)
        }
    }

    fn stub<P, C, T, A>(
        prepare_fn: P,
        check_fn: C,
        transcribe_fn: T,
        admit_fn: A,
    ) -> StubDriver<P, C, T, A>
    where
        P: FnMut() -> Result<(), canary::Failure>,
        C: Fn() -> Result<(), canary::Failure>,
        T: FnMut(&[u8]) -> Result<String, canary::Failure>,
        A: FnMut(usize) -> Result<(), canary::Failure>,
    {
        StubDriver {
            prepare_fn,
            check_fn,
            transcribe_fn,
            admit_fn,
        }
    }

    fn chunk(index: u8, last: bool) -> AudioChunk {
        AudioChunk {
            wav: vec![index],
            start: Duration::from_secs(u64::from(index) * 30),
            end: Duration::from_secs(u64::from(index + 1) * 30),
            total: Duration::from_secs(90),
            last,
        }
    }

    fn first_chunk(import: &mut Session) -> io::Result<AudioChunk> {
        let until = Instant::now() + Duration::from_secs(2);
        loop {
            if let Some(result) = import.poll() {
                return result
                    .map_err(io::Error::other)?
                    .ok_or_else(|| io::Error::other("Missing first file segment"));
            }
            if Instant::now() >= until {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "First file segment was not delivered",
                ));
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn audio_file_stream_transcribes_segments_in_order_including_the_tail() -> io::Result<()> {
        let mut source = AudioSource::file_fixture(vec![
            Ok(Some(chunk(0, false))),
            Ok(Some(chunk(1, false))),
            Ok(Some(chunk(2, true))),
        ])?;
        let current = AtomicU64::new(7);
        let (events, incoming) = mpsc::channel();
        let mut seen = Vec::new();
        let mut count = 0;
        let mut driver = stub(
            || Ok(()),
            || Ok(()),
            |wav| {
                seen.push(wav[0]);
                Ok(format!("Part {}", wav[0]))
            },
            |_| Ok(()),
        );
        let result = run(7, &mut source, &current, &events, &mut driver, &mut count);
        assert_eq!(result, Ok(()));
        assert_eq!(count, 3);
        assert_eq!(seen, vec![0, 1, 2]);
        let parts: Vec<_> = incoming
            .try_iter()
            .filter_map(|event| match event {
                Event::TranscriptPart { text, .. } => Some(text),
                _ => None,
            })
            .collect();
        assert_eq!(parts, vec!["Part 0", "Part 1", "Part 2"]);
        Ok(())
    }

    #[test]
    fn audio_file_stream_decodes_one_segment_ahead_during_recognition() -> io::Result<()> {
        let (mut import, decoded) = Session::fixture_observed(vec![
            Ok(Some(chunk(0, false))),
            Ok(Some(chunk(1, false))),
            Ok(Some(chunk(2, true))),
        ])?;
        let first = first_chunk(&mut import)?;
        decoded
            .recv_timeout(Duration::from_secs(2))
            .map_err(io::Error::other)?;
        let mut source = AudioSource::File {
            first: Some(first),
            session: import,
        };
        let current = AtomicU64::new(7);
        let (events, _incoming) = mpsc::channel();
        let mut bounded = true;
        let mut seen = Vec::new();
        let mut count = 0;
        let mut driver = stub(
            || Ok(()),
            || Ok(()),
            |wav| {
                seen.push(wav[0]);
                if wav[0] < 2 {
                    decoded.recv_timeout(Duration::from_secs(2)).map_err(|_| {
                        canary::Failure::Message("Next segment was not decoded during recognition.")
                    })?;
                    bounded &= decoded.try_recv().is_err();
                }
                Ok(format!("Part {}", wav[0]))
            },
            |_| Ok(()),
        );
        let result = run(7, &mut source, &current, &events, &mut driver, &mut count);
        drop(source);
        assert_eq!(result, Ok(()));
        assert_eq!(seen, vec![0, 1, 2]);
        assert!(bounded);
        Ok(())
    }

    #[test]
    fn audio_file_stream_cancellation_discards_prefetch_and_late_recognition() -> io::Result<()> {
        let (mut import, decoded) = Session::fixture_observed(vec![
            Ok(Some(chunk(0, false))),
            Ok(Some(chunk(1, false))),
            Ok(Some(chunk(2, true))),
        ])?;
        let first = first_chunk(&mut import)?;
        decoded
            .recv_timeout(Duration::from_secs(2))
            .map_err(io::Error::other)?;
        let mut source = AudioSource::File {
            first: Some(first),
            session: import,
        };
        let current = AtomicU64::new(7);
        let (events, incoming) = mpsc::channel();
        let mut count = 0;
        let mut driver = stub(
            || Ok(()),
            || Ok(()),
            |_| {
                decoded.recv_timeout(Duration::from_secs(2)).map_err(|_| {
                    canary::Failure::Message("Cancellation fixture did not prefetch a segment.")
                })?;
                current.store(8, Ordering::Release);
                Ok("Late text".to_owned())
            },
            |_| Ok(()),
        );
        let result = run(7, &mut source, &current, &events, &mut driver, &mut count);
        drop(source);
        assert_eq!(result, Err(canary::Failure::Cancelled));
        assert!(decoded.try_recv().is_err());
        assert!(!incoming.try_iter().any(|event| matches!(
            event,
            Event::TranscriptPart { .. } | Event::TranscriptFinished { .. }
        )));
        Ok(())
    }

    #[test]
    fn audio_file_stream_failure_keeps_completed_parts_without_finishing() -> io::Result<()> {
        let error = "The audio file could not be decoded.";
        let mut source = AudioSource::file_fixture(vec![Ok(Some(chunk(0, false))), Err(error)])?;
        let current = AtomicU64::new(7);
        let (events, incoming) = mpsc::channel();
        let mut count = 0;
        let mut driver = stub(
            || Ok(()),
            || Ok(()),
            |_| Ok("Completed text".to_owned()),
            |_| Ok(()),
        );
        let result = run(7, &mut source, &current, &events, &mut driver, &mut count);
        assert_eq!(result, Err(canary::Failure::Message(error)));
        assert!(incoming.try_iter().any(
            |event| matches!(event, Event::TranscriptPart { text, .. } if text == "Completed text")
        ));
        Ok(())
    }

    #[test]
    fn audio_file_stream_recognition_and_memory_failures_discard_queued_lookahead() -> io::Result<()>
    {
        for recognition_fails in [true, false] {
            let (mut import, decoded) = Session::fixture_observed(vec![
                Ok(Some(chunk(0, false))),
                Ok(Some(chunk(1, false))),
                Ok(Some(chunk(2, false))),
                Ok(Some(chunk(3, true))),
            ])?;
            let first = first_chunk(&mut import)?;
            decoded
                .recv_timeout(Duration::from_secs(2))
                .map_err(io::Error::other)?;
            let mut source = AudioSource::File {
                first: Some(first),
                session: import,
            };
            let current = AtomicU64::new(7);
            let (events, incoming) = mpsc::channel();
            let texts = ["Completed text", "Unretained text"];
            let error = canary::Failure::Message(if recognition_fails {
                "Recognition failed."
            } else {
                "Not enough memory for more transcript."
            });
            let mut seen = Vec::new();
            let mut admitted = Vec::new();
            let mut count = 0;
            let mut driver = stub(
                || Ok(()),
                || Ok(()),
                |wav| {
                    seen.push(wav[0]);
                    decoded.recv_timeout(Duration::from_secs(2)).map_err(|_| {
                        canary::Failure::Message("Failure fixture did not prefetch a segment.")
                    })?;
                    if recognition_fails && wav[0] == 1 {
                        Err(error)
                    } else {
                        Ok(texts[usize::from(wav[0])].to_owned())
                    }
                },
                |length| {
                    admitted.push(length);
                    if admitted.len() == 2 {
                        Err(error)
                    } else {
                        Ok(())
                    }
                },
            );
            let result = run(7, &mut source, &current, &events, &mut driver, &mut count);
            drop(source);
            assert_eq!(result, Err(error));
            assert_eq!(seen, [0, 1]);
            let first_length = texts[0].len() + 1;
            let expected = if recognition_fails {
                vec![first_length]
            } else {
                vec![first_length, first_length + texts[1].len() + 1]
            };
            assert_eq!(admitted, expected);
            assert_eq!(decoded.try_recv(), Err(mpsc::TryRecvError::Disconnected));
            let mut parts = Vec::new();
            for event in incoming.try_iter() {
                match event {
                    Event::TranscriptPart { generation, text } => parts.push((generation, text)),
                    Event::TranscriptProgress { .. } => {}
                    _ => return Err(io::Error::other("Failure published an unexpected event")),
                }
            }
            assert_eq!(parts, [(7, texts[0].to_owned())]);
        }
        Ok(())
    }

    #[test]
    fn microphone_stream_prepares_first_and_transcribes_multi_segment_live_audio() -> io::Result<()>
    {
        let (sender, receiver) = live_channel();
        let mut source = AudioSource::Microphone(receiver);
        let current = AtomicU64::new(7);
        let (events, incoming) = mpsc::channel();
        let mut prepared = false;
        let mut count = 0;
        let producer = std::thread::spawn(move || {
            for index in 0..3_u8 {
                let _sent = sender.send_chunk_with_memory_check(chunk(index, false), || Ok(()));
                std::thread::sleep(Duration::from_millis(10));
            }
            sender.finish();
        });
        let result = {
            let mut driver = stub(
                || {
                    prepared = true;
                    Ok(())
                },
                || Ok(()),
                |wav| Ok(format!("Mic {}", wav[0])),
                |_| Ok(()),
            );
            run(7, &mut source, &current, &events, &mut driver, &mut count)
        };
        producer
            .join()
            .map_err(|_| io::Error::other("Mic producer panicked"))?;
        assert!(prepared);
        assert_eq!(result, Ok(()));
        assert_eq!(count, 3);
        let parts: Vec<_> = incoming
            .try_iter()
            .filter_map(|event| match event {
                Event::TranscriptPart { text, .. } => Some(text),
                _ => None,
            })
            .collect();
        assert_eq!(parts, vec!["Mic 0", "Mic 1", "Mic 2"]);
        Ok(())
    }

    #[test]
    fn microphone_empty_finish_and_service_failure_during_wait_behave_cleanly() -> io::Result<()> {
        let (sender, receiver) = live_channel();
        sender.finish();
        let current = AtomicU64::new(7);
        let (events, incoming) = mpsc::channel();
        transcribe(
            None,
            7,
            AudioSource::Microphone(receiver),
            &current,
            &events,
        );
        assert!(matches!(
            incoming.try_recv().map_err(io::Error::other)?,
            Event::InputFailed { generation: 7, .. }
        ));

        // Healthy empty live finish (0 audio chunks) emits TranscriptFinished.
        let (sender, receiver) = live_channel();
        sender.finish();
        let mut source = AudioSource::Microphone(receiver);
        let mut count = 0;
        let mut driver = stub(
            || Ok(()),
            || Ok(()),
            |_| Ok("unused".to_owned()),
            |_| Ok(()),
        );
        let result = run(7, &mut source, &current, &events, &mut driver, &mut count);
        assert_eq!(result, Ok(()));
        assert_eq!(count, 0);

        // Service check failure while waiting for live chunks stops and cancels stream.
        let (_sender, receiver) = live_channel();
        let mut source = AudioSource::Microphone(receiver);
        let mut count = 0;
        let mut driver = stub(
            || Ok(()),
            || Err(canary::Failure::Message("Speech stopped unexpectedly.")),
            |_| Ok("unused".to_owned()),
            |_| Ok(()),
        );
        let result = run(7, &mut source, &current, &events, &mut driver, &mut count);
        assert_eq!(
            result,
            Err(canary::Failure::Message("Speech stopped unexpectedly."))
        );
        Ok(())
    }

    fn wav_chunk(index: u8, sample: i16, last: bool) -> io::Result<AudioChunk> {
        let samples = 160_usize;
        let header = bonsai_audio::mono_pcm16_header(16_000, samples)
            .ok_or_else(|| io::Error::other("Could not frame test WAV"))?;
        let mut wav = header.to_vec();
        for _ in 0..samples {
            wav.extend_from_slice(&sample.to_le_bytes());
        }
        Ok(AudioChunk {
            wav,
            start: Duration::from_secs(u64::from(index) * 30),
            end: Duration::from_secs(u64::from(index + 1) * 30),
            total: Duration::ZERO,
            last,
        })
    }

    #[test]
    fn microphone_stream_skips_digital_silence_across_over_90_seconds() -> io::Result<()> {
        let (sender, receiver) = live_channel();
        sender
            .send_chunk_with_memory_check(wav_chunk(0, 1_000, false)?, || Ok(()))
            .map_err(io::Error::other)?;
        sender
            .send_chunk_with_memory_check(wav_chunk(1, 0, false)?, || Ok(()))
            .map_err(io::Error::other)?;
        sender
            .send_chunk_with_memory_check(wav_chunk(2, 2_000, false)?, || Ok(()))
            .map_err(io::Error::other)?;
        sender
            .send_chunk_with_memory_check(wav_chunk(3, 3_000, true)?, || Ok(()))
            .map_err(io::Error::other)?;
        sender.finish();

        let mut source = AudioSource::Microphone(receiver);
        let current = AtomicU64::new(7);
        let (events, incoming) = mpsc::channel();
        let mut count = 0;
        let mut calls = 0_usize;
        let mut driver = stub(
            || Ok(()),
            || Ok(()),
            |wav| {
                calls += 1;
                let sample = i16::from_le_bytes([wav[44], wav[45]]);
                Ok(format!("Spoken {sample}"))
            },
            |_| Ok(()),
        );
        let result = run(7, &mut source, &current, &events, &mut driver, &mut count);
        assert_eq!(result, Ok(()));
        assert_eq!(calls, 3);
        assert_eq!(count, 3);
        let parts: Vec<_> = incoming
            .try_iter()
            .filter_map(|event| match event {
                Event::TranscriptPart { text, .. } => Some(text),
                _ => None,
            })
            .collect();
        assert_eq!(parts, vec!["Spoken 1000", "Spoken 2000", "Spoken 3000"]);
        Ok(())
    }

    #[test]
    fn all_digital_silence_microphone_stream_finishes_without_transcribing() -> io::Result<()> {
        let (sender, receiver) = live_channel();
        sender
            .send_chunk_with_memory_check(wav_chunk(0, 0, false)?, || Ok(()))
            .map_err(io::Error::other)?;
        sender
            .send_chunk_with_memory_check(wav_chunk(1, 0, true)?, || Ok(()))
            .map_err(io::Error::other)?;
        sender.finish();

        let current = AtomicU64::new(7);
        let (events, incoming) = mpsc::channel();
        let mut source = AudioSource::Microphone(receiver);
        let mut count = 0;
        let mut calls = 0_usize;
        let mut driver = stub(
            || Ok(()),
            || Ok(()),
            |_| {
                calls += 1;
                Ok("unexpected".to_owned())
            },
            |_| Ok(()),
        );
        let result = run(7, &mut source, &current, &events, &mut driver, &mut count);
        assert_eq!(result, Ok(()));
        assert_eq!(calls, 0);
        assert_eq!(count, 0);
        assert!(!incoming.try_iter().any(|event| matches!(
            event,
            Event::TranscriptPart { .. } | Event::InputFailed { .. }
        )));
        Ok(())
    }
}
