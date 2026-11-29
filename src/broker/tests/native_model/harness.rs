use super::*;
use std::{cell::Cell, rc::Rc, sync::LazyLock};

static RUNTIME_LOCK: LazyLock<Value> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../../../config/prism-inference.lock.json")).unwrap()
});

pub(super) fn runtime_lock() -> &'static Value {
    &RUNTIME_LOCK
}

pub(super) struct DropFlag(Rc<Cell<bool>>);

impl Drop for DropFlag {
    fn drop(&mut self) {
        self.0.set(true);
    }
}

pub(super) fn drop_flag() -> (DropFlag, Rc<Cell<bool>>) {
    let flag = Rc::new(Cell::new(false));
    (DropFlag(flag.clone()), flag)
}

pub(super) fn run_local_set(test: impl Future<Output = ()>) {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(LocalSet::new().run_until(test));
}

pub(super) fn run_timed(limit: Duration, test: impl Future<Output = ()>) {
    run_local_set(async {
        timeout(limit, test).await.unwrap();
    });
}

pub(super) fn run_paused(test: impl Future<Output = ()>) {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .start_paused(true)
        .build()
        .unwrap()
        .block_on(LocalSet::new().run_until(test));
}

pub(super) fn chunked_sse(payload: &str) -> Vec<u8> {
    format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n{:X}\r\n{payload}\r\n0\r\n\r\n",
        payload.len()
    )
    .into_bytes()
}

pub(super) fn parse_stream_response(bytes: &[u8]) -> StreamSummary {
    let payload = stream_payload(bytes);
    let payload = std::str::from_utf8(&payload).unwrap();
    let mut terminal = false;
    let mut done = false;
    let mut finish_reason = String::new();
    let mut content_bytes = 0;
    let mut completion_tokens = None;
    let mut prompt_tokens = None;
    for line in payload
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
    {
        assert!(!done, "No event may follow DONE.");
        if line == "[DONE]" {
            assert!(terminal);
            done = true;
            continue;
        }
        let event: Value = serde_json::from_str(line).unwrap();
        assert!(event.get("error").is_none());
        if let Some(tokens) = event["usage"]["prompt_tokens"].as_u64() {
            assert!(prompt_tokens.replace(tokens).is_none());
        }
        if let Some(tokens) = event["usage"]["completion_tokens"].as_u64() {
            assert!(completion_tokens.replace(tokens).is_none());
        }
        let choices = event["choices"].as_array().unwrap();
        for choice in choices {
            assert!(
                !terminal,
                "No generation event may follow a terminal reason."
            );
            if let Some(text) = choice["delta"]["content"].as_str() {
                content_bytes += text.len();
            }
            if let Some(reason) = choice["finish_reason"].as_str() {
                assert!(!terminal);
                assert!(["length", "stop"].contains(&reason));
                terminal = true;
                reason.clone_into(&mut finish_reason);
            }
        }
    }
    assert!(terminal && done);
    StreamSummary {
        finish_reason,
        content_bytes,
        completion_tokens,
    }
}
