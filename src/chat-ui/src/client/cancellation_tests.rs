//! Cancellation regressions use only inert loopback peers, never a model.
use super::*;
use std::{net::TcpListener, sync::mpsc};

#[test]
fn chat_framing_timeouts_are_absolute_and_stop_takes_precedence() {
    let (commands, incoming) = mpsc::channel();
    let control = ExchangeControl::new(&incoming);
    let expired = Instant::now();
    control
        .deadline
        .set(Some((expired, REQUEST_UPLOAD_TIMEOUT_MESSAGE)));
    assert_eq!(
        control.check(),
        Err(Failure::Message(REQUEST_UPLOAD_TIMEOUT_MESSAGE))
    );

    control.clear_upload_deadline();
    assert_eq!(control.check(), Ok(()));
    control.begin_response_finish();
    assert!(matches!(
        control.deadline.get(),
        Some((_, RESPONSE_FINISH_TIMEOUT_MESSAGE))
    ));
    control
        .deadline
        .set(Some((expired, RESPONSE_FINISH_TIMEOUT_MESSAGE)));
    control.begin_response_finish();
    assert_eq!(
        control.check(),
        Err(Failure::Message(RESPONSE_FINISH_TIMEOUT_MESSAGE))
    );
    assert!(commands.send(Command::Stop).is_ok());
    assert_eq!(control.check(), Err(Failure::Stopped));
}

struct PhasedReply<'a> {
    control: &'a ExchangeControl<'a>,
    reads: std::slice::Iter<'a, (&'a [u8], Option<&'static str>)>,
}

impl Read for PhasedReply<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let Some(&(bytes, phase)) = self.reads.next() else {
            return Err(io::Error::other("Unexpected additional response read"));
        };
        assert_eq!(
            self.control.deadline.get().map(|(_, message)| message),
            phase
        );
        buffer[..bytes.len()].copy_from_slice(bytes);
        Ok(bytes.len())
    }
}

impl Write for PhasedReply<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        assert!(matches!(
            self.control.deadline.get(),
            Some((_, REQUEST_UPLOAD_TIMEOUT_MESSAGE))
        ));
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn chat_exchange_applies_framing_deadline_after_terminal_reason_or_rejection() -> Result<()> {
    let (_commands, incoming) = mpsc::channel();
    let control = ExchangeControl::new(&incoming);
    let content = b"data: {\"choices\":[{\"delta\":{\"content\":\"Already received\"}}]}\n\n";
    let finish = b"data: {\"choices\":[{\"finish_reason\":\"stop\"}]}\n\n";
    let done = b"data: [DONE]\n\n";
    let header = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n",
        content.len() + finish.len() + done.len()
    );
    let reads = [
        (header.as_bytes(), None),
        (content.as_slice(), None),
        (finish.as_slice(), None),
        (done.as_slice(), Some(RESPONSE_FINISH_TIMEOUT_MESSAGE)),
    ];
    let mut reply = PhasedReply {
        control: &control,
        reads: reads.iter(),
    };
    struct NoopSink;
    impl super::DeltaSink for NoopSink {
        fn on_text(&mut self, _delta: std::borrow::Cow<'_, str>) -> super::Result<()> {
            Ok(())
        }
        fn on_reasoning(&mut self, _delta: std::borrow::Cow<'_, str>) -> super::Result<()> {
            Ok(())
        }
    }

    let (answer, completion, _) = exchange_with_hooks(
        &mut reply,
        1,
        "inert-test-key",
        b"{}",
        false,
        &control,
        &mut NoopSink,
    )?;
    assert_eq!(answer.content.as_ref(), "Already received");
    assert_eq!(completion, Completion::Finished);

    let control = ExchangeControl::new(&incoming);
    let body = br#"{"error":{"code":"context_length_exceeded"}}"#;
    let header = format!(
        "HTTP/1.1 413 Content Too Large\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    let reads = [
        (header.as_bytes(), None),
        (body.as_slice(), Some(RESPONSE_FINISH_TIMEOUT_MESSAGE)),
    ];
    let mut reply = PhasedReply {
        control: &control,
        reads: reads.iter(),
    };
    assert_eq!(
        exchange_with_hooks(
            &mut reply,
            1,
            "inert-test-key",
            b"{}",
            false,
            &control,
            &mut NoopSink,
        )
        .err(),
        Some(Failure::Rejected(CONTEXT_LIMIT_MESSAGE))
    );
    Ok(())
}

#[test]
fn stop_cancels_stalled_headers_and_body_and_closes_the_connection() -> io::Result<()> {
    for response in [
        &b""[..],
        &b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: 4096\r\n\r\ndata: "[..],
    ] {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
        let port = listener.local_addr()?.port();
        let (accepted, ready) = mpsc::channel();
        let (closed, observed_close) = mpsc::channel();
        let server = thread::spawn(move || -> io::Result<()> {
            let (mut stream, _) = listener.accept()?;
            stream.set_read_timeout(Some(Duration::from_secs(3)))?;
            let mut head = Vec::new();
            while !head.ends_with(b"\r\n\r\n") {
                let mut byte = [0];
                stream.read_exact(&mut byte)?;
                head.push(byte[0]);
            }
            stream.write_all(response)?;
            let _sent = accepted.send(());
            // Consume any request body still queued, then require closure.
            // Windows may reset an abandoned response instead of sending FIN.
            let mut remaining = Vec::new();
            match stream.read_to_end(&mut remaining) {
                Ok(_) => {}
                Err(error) if matches!(error.kind(), io::ErrorKind::ConnectionReset | io::ErrorKind::ConnectionAborted) => {}
                Err(error) => return Err(error),
            }
            let _sent = closed.send(());
            Ok(())
        });
        let (commands, incoming) = mpsc::channel();
        let (events, _notifications) = event_channel();
        let (finished, result) = mpsc::channel();
        let worker = thread::spawn(move || {
            let outcome = generate(port, "inert-test-key", b"{}".to_vec(), &incoming, &events);
            let _sent = finished.send(outcome.err());
        });
        assert!(ready.recv_timeout(Duration::from_secs(3)).is_ok());
        assert!(commands.send(Command::Stop).is_ok());
        assert_eq!(result.recv_timeout(Duration::from_secs(3)), Ok(Some(Failure::Stopped)));
        assert!(observed_close.recv_timeout(Duration::from_secs(3)).is_ok());
        assert!(worker.join().is_ok());
        server.join().map_err(|_| io::Error::other("Loopback fixture panicked"))??;
    }
    Ok(())
}

#[test]
fn stop_wins_over_buffered_completion_and_connection_failure() {
    let answer = Message {
        role: "assistant",
        content: "Completed in a buffer".into(),
        reasoning_content: None,
        images: Arc::default(),
    };
    for outcome in [
        Ok((answer, Completion::Finished)),
        Err(Failure::Message(LOCAL_CONNECTION_CLOSED)),
    ] {
        let (commands, incoming) = mpsc::channel();
        let (events, notifications) = event_channel();
        assert!(commands.send(Command::Stop).is_ok());
        let mut history = Vec::new();
        assert_eq!(
            finish_turn(
                &mut history,
                Vec::new(),
                "Original prompt",
                outcome,
                &events,
                &incoming,
            ),
            Ok(())
        );
        assert!(history.is_empty());
        assert!(
            matches!(notifications.try_recv(), Ok(Event::Stopping(text)) if text == "Original prompt")
        );
        assert!(matches!(notifications.try_recv(), Ok(Event::Stopped)));
        assert!(notifications.try_recv().is_err());
    }
}

#[test]
fn model_stopped_notice_waits_for_explicit_retry_without_failure_events() {
    let (commands, incoming) = mpsc::channel();
    let (events, notifications) = event_channel();
    assert!(commands.send(Command::Stop).is_ok());
    assert!(commands.send(Command::StopModel).is_ok());
    assert!(commands.send(Command::Retry).is_ok());
    assert!(wait_for_retry(
        &incoming,
        &events,
        &mut Vec::new(),
        &Event::ModelStopped
    ));
    assert!(matches!(notifications.try_recv(), Ok(Event::ModelStopped)));
    assert!(notifications.try_recv().is_err());
}

#[test]
fn owned_broker_teardown_requires_success_before_preserving_attempt_outcome() {
    for outcome in [
        Ok(()),
        Err(Failure::Shutdown),
        Err(Failure::Stopped),
        Err(Failure::ModelStopped),
        Err(Failure::Memory),
        Err(Failure::NativeRuntime),
        Err(Failure::Message("Readiness or transport failed")),
    ] {
        let mut stopped = false;
        assert_eq!(
            finish_owned_attempt(outcome, || {
                stopped = true;
                Ok(())
            }),
            outcome
        );
        assert!(stopped);
        for kind in [io::ErrorKind::TimedOut, io::ErrorKind::PermissionDenied] {
            let mut stopped = false;
            assert_eq!(
                finish_owned_attempt(outcome, || {
                    stopped = true;
                    Err(io::Error::from(kind))
                }),
                Err(Failure::Teardown)
            );
            assert!(stopped);
        }
    }
}

#[test]
fn connect_interruptible_honors_prequeued_stop_and_shutdown() -> io::Result<()> {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
    let address = SocketAddr::V4(SocketAddrV4::new(
        Ipv4Addr::LOCALHOST,
        listener.local_addr()?.port(),
    ));
    for (command, expected) in [
        (Command::Stop, Failure::Stopped),
        (Command::StopModel, Failure::ModelStopped),
        (Command::Shutdown, Failure::Shutdown),
    ] {
        let (commands, incoming) = mpsc::channel();
        assert!(commands.send(command).is_ok());
        assert_eq!(
            connect_interruptible(address, Duration::from_secs(1), &incoming).err(),
            Some(expected)
        );
    }
    Ok(())
}

#[test]
fn blocking_read_timeout_streams_tokens_and_still_cancels_when_stalled() -> io::Result<()> {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
    let port = listener.local_addr()?.port();
    let server = thread::spawn(move || -> io::Result<()> {
        let (mut stream, _) = listener.accept()?;
        stream.set_read_timeout(Some(Duration::from_secs(3)))?;
        let mut head = Vec::new();
        while !head.ends_with(b"\r\n\r\n") {
            let mut byte = [0];
            stream.read_exact(&mut byte)?;
            head.push(byte[0]);
        }
        let body = b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        stream.write_all(response.as_bytes())?;
        // Pause longer than SOCKET_POLL (25 ms) so PollStream exercises read timeouts before bytes arrive.
        thread::sleep(Duration::from_millis(75));
        stream.write_all(body)?;
        Ok(())
    });
    let (_commands, incoming) = mpsc::channel();
    let (events, notifications) = event_channel();
    let (answer, completion) = generate(port, "inert-test-key", b"{}".to_vec(), &incoming, &events)
        .map_err(|failure| io::Error::other(format!("{failure:?}")))?;
    assert_eq!(answer.content.as_ref(), "hi");
    assert_eq!(completion, Completion::Finished);
    assert!(matches!(notifications.try_recv(), Ok(Event::Text(text)) if text == "hi"));
    server
        .join()
        .map_err(|_| io::Error::other("Loopback fixture panicked"))??;
    Ok(())
}
