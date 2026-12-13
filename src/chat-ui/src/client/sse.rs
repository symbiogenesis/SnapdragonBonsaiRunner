//! Borrowed SSE framing and JSON deltas, separate from completed reply storage.

use super::{Completion, Failure, JsonObject, MAX_EVENT, Result, Text};
use serde::{
    Deserialize, Deserializer,
    de::{IgnoredAny, MapAccess, SeqAccess, Visitor},
};
use std::{borrow::Cow, collections::VecDeque, fmt, marker::PhantomData};

const DEEPCONF_WINDOW: usize = 32;
const DEEPCONF_MIN_TOKENS: usize = 64;
const DEEPCONF_COLLAPSE_MEAN_LOGPROB: f64 = -3.2;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct ConfidenceSummary {
    pub(super) tokens: usize,
    pub(super) mean_logprob: f64,
    pub(super) min_window_logprob: Option<f64>,
    pub(super) collapsed: bool,
}

#[derive(Default)]
pub(super) struct DeepConfMonitor {
    window: VecDeque<f32>,
    total_sum: f64,
    tokens: usize,
    min_window_logprob: Option<f64>,
    collapsed: bool,
}

impl DeepConfMonitor {
    fn observe(&mut self, logprob: f32) {
        if !logprob.is_finite() {
            return;
        }
        let clamped = logprob.min(0.0);
        if self.window.len() == DEEPCONF_WINDOW {
            let _old = self.window.pop_front();
        }
        self.window.push_back(clamped);
        self.tokens = self.tokens.saturating_add(1);
        self.total_sum += f64::from(clamped);
        if self.window.len() == DEEPCONF_WINDOW {
            let sum: f64 = self.window.iter().map(|&value| f64::from(value)).sum();
            let mean = sum / 32.0;
            self.min_window_logprob = Some(
                self.min_window_logprob
                    .map_or(mean, |previous| previous.min(mean)),
            );
            if self.tokens >= DEEPCONF_MIN_TOKENS && mean < DEEPCONF_COLLAPSE_MEAN_LOGPROB {
                self.collapsed = true;
            }
        }
    }

    fn summary(&self) -> Option<ConfidenceSummary> {
        if self.tokens == 0 {
            return None;
        }
        let count = u32::try_from(self.tokens).ok()?;
        Some(ConfidenceSummary {
            tokens: self.tokens,
            mean_logprob: self.total_sum / f64::from(count),
            min_window_logprob: self.min_window_logprob,
            collapsed: self.collapsed,
        })
    }
}

#[derive(Default)]
pub(super) struct Sse {
    framer: Framer,
    reply: Reply,
}

#[derive(Default)]
struct Reply {
    text: String,
    reasoning: String,
    completion: Option<Completion>,
    confidence: DeepConfMonitor,
    done: bool,
}

const LINE_DATA_HIGH_WATER_BYTES: usize = 16 * 1024;
const LINE_DATA_RETAINED_BYTES: usize = 4 * 1024;
const EVENT_HIGH_WATER_BYTES: usize = 1024;
const EVENT_RETAINED_BYTES: usize = 128;

fn clear_and_shrink(buffer: &mut Vec<u8>, high_water: usize, retained: usize) {
    buffer.clear();
    if buffer.capacity() > high_water {
        buffer.shrink_to(retained);
    }
}

#[derive(Default)]
struct Framer {
    bom_bytes: usize,
    after_cr: bool,
    line: Vec<u8>,
    data: Vec<u8>,
    event: Vec<u8>,
    dispatched: bool,
}

#[derive(Clone, Copy)]
struct Frame<'a> {
    data: &'a [u8],
    event: &'a [u8],
}

trait LendingFrames {
    type Frame<'a>
    where
        Self: 'a;

    fn next_frame<'frame, 'input: 'frame>(
        &'frame mut self,
        bytes: &mut &'input [u8],
    ) -> Result<Option<Self::Frame<'frame>>>;
}

// Next-gen trait solver: normalize S::Frame<'a> under the visitor's for<'a>
// binder so each invocation can borrow the current input or framing buffers.
fn drain_frames<S: LendingFrames + ?Sized>(
    source: &mut S,
    mut bytes: &[u8],
    mut visit: impl for<'a> FnMut(S::Frame<'a>) -> Result<()>,
) -> Result<()> {
    while let Some(frame) = source.next_frame(&mut bytes)? {
        visit(frame)?;
    }
    Ok(())
}

#[derive(Deserialize)]
struct Chunk<'a> {
    #[serde(default, borrow)]
    choices: Choices<'a>,
    error: Option<IgnoredAny>,
}

#[derive(Default)]
enum Choices<'a> {
    #[default]
    Empty,
    One(Choice<'a>),
    Many,
}

impl<'de: 'a, 'a> Deserialize<'de> for Choices<'a> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct ChoicesVisitor<'a>(PhantomData<&'a ()>);

        impl<'de: 'a, 'a> Visitor<'de> for ChoicesVisitor<'a> {
            type Value = Choices<'a>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a sequence of completion choices")
            }

            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let Some(JsonObject(first)) = seq.next_element()? else {
                    return Ok(Choices::Empty);
                };
                if seq.next_element::<IgnoredAny>()?.is_some() {
                    while seq.next_element::<IgnoredAny>()?.is_some() {}
                    return Ok(Choices::Many);
                }
                Ok(Choices::One(first))
            }
        }

        deserializer.deserialize_seq(ChoicesVisitor(PhantomData))
    }
}

#[derive(Deserialize)]
struct Choice<'a> {
    #[serde(default, borrow)]
    delta: JsonObject<Delta<'a>>,
    index: Option<u32>,
    #[serde(borrow)]
    finish_reason: Option<Text<'a>>,
    #[serde(default)]
    logprobs: Option<FirstTokenLogprob>,
}

/// Zero-allocation extractor for `choice.logprobs.content[0].logprob`.
#[derive(Clone, Copy)]
struct FirstTokenLogprob(Option<f32>);

impl<'de> Deserialize<'de> for FirstTokenLogprob {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct LogprobEntry {
            #[serde(default)]
            logprob: Option<f32>,
        }

        struct ContentSeqVisitor;

        impl<'de> Visitor<'de> for ContentSeqVisitor {
            type Value = Option<f32>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a logprob content sequence")
            }

            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let first = seq
                    .next_element::<JsonObject<LogprobEntry>>()?
                    .and_then(|JsonObject(entry)| entry.logprob);
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(first)
            }
        }

        struct ContentField(Option<f32>);

        impl<'de> Deserialize<'de> for ContentField {
            fn deserialize<D: Deserializer<'de>>(
                deserializer: D,
            ) -> std::result::Result<Self, D::Error> {
                deserializer.deserialize_seq(ContentSeqVisitor).map(Self)
            }
        }

        struct LogprobsMapVisitor;

        impl<'de> Visitor<'de> for LogprobsMapVisitor {
            type Value = FirstTokenLogprob;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a choice logprobs map")
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut found = None;
                while let Some(key) = map.next_key::<Cow<'de, str>>()? {
                    if key == "content" {
                        found = map.next_value::<Option<ContentField>>()?.and_then(|c| c.0);
                    } else {
                        map.next_value::<IgnoredAny>()?;
                    }
                }
                Ok(FirstTokenLogprob(found))
            }
        }

        deserializer.deserialize_map(LogprobsMapVisitor)
    }
}

#[derive(Default, Deserialize)]
struct Delta<'a> {
    #[serde(borrow)]
    content: Option<Text<'a>>,
    #[serde(borrow)]
    reasoning_content: Option<Text<'a>>,
    #[serde(borrow)]
    reasoning: Option<Text<'a>>,
}

impl Sse {
    pub(super) fn push(
        &mut self,
        bytes: &[u8],
        delta: &mut (impl FnMut(Cow<'_, str>, Cow<'_, str>) -> Result<()> + ?Sized),
    ) -> Result<()> {
        drain_frames(&mut self.framer, bytes, |frame| {
            self.reply.dispatch(frame, delta)
        })
    }

    pub(super) fn confidence_collapsed(&self) -> bool {
        self.reply.confidence.collapsed
    }

    pub(super) fn confidence_summary(&self) -> Option<ConfidenceSummary> {
        self.reply.confidence.summary()
    }

    pub(super) const fn has_terminal_reason(&self) -> bool {
        self.reply.completion.is_some()
    }

    pub(super) fn finish(&self) -> Result<Completion> {
        if !self.reply.done {
            return Err(Failure::Message(
                "The local model ended its reply without confirming that generation finished.",
            ));
        }
        if self.reply.text.is_empty() && self.reply.reasoning.is_empty() {
            return Err(Failure::Message("The local model returned no text."));
        }
        // SSE discards any final event lacking a blank-line terminator. The
        // explicit terminal event and [DONE] must both have dispatched.
        self.reply.completion.ok_or(Failure::Message(
            "The response omitted its terminal completion reason.",
        ))
    }

    pub(super) fn into_answer(self) -> (String, String) {
        (self.reply.text, self.reply.reasoning)
    }
}

impl LendingFrames for Framer {
    type Frame<'a> = Frame<'a>;

    // A frame can borrow either the input or framing storage until the
    // consumer validates and delivers it.
    fn next_frame<'frame, 'input: 'frame>(
        &'frame mut self,
        bytes: &mut &'input [u8],
    ) -> Result<Option<Self::Frame<'frame>>> {
        const BOM: &[u8] = b"\xef\xbb\xbf";
        if self.dispatched {
            clear_and_shrink(
                &mut self.data,
                LINE_DATA_HIGH_WATER_BYTES,
                LINE_DATA_RETAINED_BYTES,
            );
            clear_and_shrink(
                &mut self.event,
                EVENT_HIGH_WATER_BYTES,
                EVENT_RETAINED_BYTES,
            );
            self.dispatched = false;
        }
        // Consume only an actual BOM. Leave the first ordinary byte in the
        // input so even the first complete data line can be lent directly.
        while let Some(&expected) = BOM.get(self.bom_bytes) {
            let Some((&byte, rest)) = bytes.split_first() else {
                return Ok(None);
            };
            if byte != expected {
                // A partial BOM belongs to the first line on mismatch.
                self.line.extend_from_slice(&BOM[..self.bom_bytes]);
                self.bom_bytes = BOM.len();
                break;
            }
            self.bom_bytes += 1;
            *bytes = rest;
        }
        while !bytes.is_empty() {
            if self.after_cr {
                self.after_cr = false;
                if let Some(rest) = bytes.strip_prefix(b"\n") {
                    *bytes = rest;
                    continue;
                }
            }
            let plain_len = memchr::memchr2(b'\r', b'\n', bytes).unwrap_or(bytes.len());
            if self.line.len() + plain_len > MAX_EVENT {
                return Err(Failure::Message("A streaming line exceeded its limit."));
            }
            let (line, ending) = (*bytes).split_at(plain_len);
            let Some((&separator, rest)) = ending.split_first() else {
                self.line.extend_from_slice(line);
                *bytes = ending;
                break;
            };
            self.after_cr = separator == b'\r';
            *bytes = rest;
            if self.line.is_empty() && !line.is_empty() {
                // The line bound also covers its shorter data value.
                if self.data.is_empty()
                    && let Some(value) = line.strip_prefix(b"data:")
                    && let [blank @ (b'\r' | b'\n'), tail @ ..] =
                        ending.strip_prefix(b"\r\n").unwrap_or(rest)
                {
                    self.after_cr = *blank == b'\r';
                    *bytes = tail;
                    self.dispatched = true;
                    return Ok(Some(Frame {
                        data: value.strip_prefix(b" ").unwrap_or(value),
                        event: &self.event,
                    }));
                }
                Self::process_line(line, &mut self.data, &mut self.event)?;
                continue;
            }
            self.line.extend_from_slice(line);
            // Polonius lets a completed event lend the buffers and releases
            // them on None for the next iteration.
            if let Some(frame) = self.finish_line()? {
                return Ok(Some(frame));
            }
        }
        Ok(None)
    }
}

impl Framer {
    fn finish_line(&mut self) -> Result<Option<Frame<'_>>> {
        if !self.line.is_empty() {
            Self::process_line(&self.line, &mut self.data, &mut self.event)?;
            clear_and_shrink(
                &mut self.line,
                LINE_DATA_HIGH_WATER_BYTES,
                LINE_DATA_RETAINED_BYTES,
            );
        } else if self.data.is_empty() {
            clear_and_shrink(
                &mut self.event,
                EVENT_HIGH_WATER_BYTES,
                EVENT_RETAINED_BYTES,
            );
        } else {
            self.data.pop();
            self.dispatched = true;
            return Ok(Some(Frame {
                data: &self.data,
                event: &self.event,
            }));
        }
        Ok(None)
    }

    fn process_line(line: &[u8], data: &mut Vec<u8>, event: &mut Vec<u8>) -> Result<()> {
        if line.first() == Some(&b':') {
            return Ok(());
        }
        let (field, value) = memchr::memchr(b':', line).map_or((line, b"".as_slice()), |colon| {
            let value = &line[colon + 1..];
            (&line[..colon], value.strip_prefix(b" ").unwrap_or(value))
        });
        match field {
            b"data" => {
                if data.len() + value.len() + 1 > MAX_EVENT {
                    return Err(Failure::Message("A streaming event exceeded its limit."));
                }
                data.extend_from_slice(value);
                data.push(b'\n');
            }
            b"event" => {
                clear_and_shrink(event, EVENT_HIGH_WATER_BYTES, EVENT_RETAINED_BYTES);
                event.extend_from_slice(value);
            }
            // id/retry affect reconnection only. Requests are never replayed:
            // interruption cancels the owned broker generation.
            _ => {}
        }
        Ok(())
    }
}

impl Reply {
    fn dispatch(
        &mut self,
        frame: Frame<'_>,
        delta: &mut (impl FnMut(Cow<'_, str>, Cow<'_, str>) -> Result<()> + ?Sized),
    ) -> Result<()> {
        if frame.event == b"error" {
            return Err(Failure::Message("The model reported a streaming error."));
        }
        if !frame.event.is_empty() && frame.event != b"message" {
            return Err(Failure::Message(
                "The model returned an unsupported event type.",
            ));
        }
        if frame.data == b"[DONE]" {
            if self.done || self.completion.is_none() {
                return Err(Failure::Message(
                    "The response had an invalid terminal completion marker.",
                ));
            }
            self.done = true;
            return Ok(());
        }
        if self.done {
            return Err(Failure::Message(
                "The response continued after its completion marker.",
            ));
        }
        // Ignored JSON fields need not materialize strings, so from_slice alone
        // can accept invalid UTF-8 there. Validate the complete event once;
        // from_str retains borrowing and skips redundant string UTF-8 checks.
        let data = std::str::from_utf8(frame.data)
            .map_err(|_| Failure::Message("The model returned an invalid streaming event."))?;
        let JsonObject(chunk): JsonObject<Chunk<'_>> = serde_json::from_str(data)
            .map_err(|_| Failure::Message("The model returned an invalid streaming event."))?;
        if chunk.error.is_some() || matches!(chunk.choices, Choices::Many) {
            return Err(Failure::Message(
                "The model could not complete this response.",
            ));
        }
        if let Choices::One(choice) = chunk.choices {
            if self.completion.is_some() || choice.index.is_some_and(|index| index != 0) {
                return Err(Failure::Message(
                    "The model returned an unexpected completion choice.",
                ));
            }
            // Validate the complete event before publishing any of its text.
            // In particular, a filtered or unsupported terminal event must not
            // become a visible partial answer or recovered conversation context.
            let completion = match choice.finish_reason {
                None => None,
                Some(reason) => Some(match reason.0.as_ref() {
                    "stop" => Completion::Finished,
                    "length" => Completion::TokenLimit,
                    "content_filter" => {
                        return Err(Failure::Message("The model filtered this response."));
                    }
                    _ => {
                        return Err(Failure::Message(
                            "The model ended with an unsupported completion reason.",
                        ));
                    }
                }),
            };
            let JsonObject(fields) = choice.delta;
            let text = fields.content.map_or(Cow::Borrowed(""), |text| text.0);
            let reasoning = fields
                .reasoning_content
                .or(fields.reasoning)
                .map_or(Cow::Borrowed(""), |text| text.0);
            if let Some(FirstTokenLogprob(Some(logprob))) = choice.logprobs {
                self.confidence.observe(logprob);
            }
            self.text.push_str(&text);
            self.reasoning.push_str(&reasoning);
            delta(text, reasoning)?;
            self.completion = completion;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_unpublished(wire: &[u8]) {
        for fragment in [1, 2, 7, wire.len()] {
            let mut sse = Sse::default();
            let mut published = 0;
            let result = wire.chunks(fragment).try_for_each(|bytes| {
                sse.push(bytes, &mut |_, _| {
                    published += 1;
                    Ok(())
                })
            });
            assert!(result.is_err(), "accepted invalid event {wire:?}");
            assert_eq!(published, 0);
            assert!(!sse.has_terminal_reason());
            assert!(sse.finish().is_err());
            assert_eq!(sse.into_answer(), (String::new(), String::new()));
        }
    }

    #[test]
    fn positional_arrays_cannot_publish_text_or_finish_a_reply() {
        for data in [
            r#"[[{"delta":{"content":"visible"},"finish_reason":"stop"}],null]"#,
            r#"{"choices":[[{"content":"visible"},0,"stop",null]]}"#,
            r#"{"choices":[{"delta":["visible",null,null],"finish_reason":"stop"}]}"#,
            r#"{"choices":[{"delta":{"content":"visible"},"logprobs":{"content":[[-1.0]]},"finish_reason":"stop"}]}"#,
        ] {
            let wire = format!("data: {data}\n\ndata: [DONE]\n\n");
            assert_unpublished(wire.as_bytes());
        }
    }

    #[test]
    fn invalid_utf8_in_ignored_fields_cannot_publish_an_event() -> Result<()> {
        for template in [
            r#"{"ignored":"INVALID","choices":[{"delta":{"content":"visible"},"finish_reason":"stop"}]}"#,
            r#"{"choices":[{"ignored":{"nested":["INVALID"]},"delta":{"content":"visible"},"finish_reason":"stop"}]}"#,
            r#"{"choices":[{"delta":{"ignored":"INVALID","content":"visible"},"finish_reason":"stop"}]}"#,
        ] {
            let (prefix, suffix) = template
                .split_once("INVALID")
                .ok_or(Failure::Message("Missing invalid UTF-8 fixture marker"))?;
            for invalid in [b"\xff".as_slice(), b"\xc0\xaf", b"\xf0\x9f"] {
                let wire = [
                    b": ignored\ndata: ",
                    prefix.as_bytes(),
                    invalid,
                    suffix.as_bytes(),
                    b"\n\n",
                ]
                .concat();
                assert_unpublished(&wire);
            }
        }
        Ok(())
    }

    #[test]
    fn fragmented_unicode_events_preserve_exact_source_and_borrowing() -> Result<()> {
        let expected = "雨🌱e\u{301}👩\u{200d}🔬עברית\u{2028}";
        let wire = format!(
            "data: {{\"ignored\":\"非ASCII🌱\",\"choices\":[{{\"delta\":{{\"content\":\"{expected}\"}},\"finish_reason\":\"stop\"}}]}}\r\n\r\ndata: [DONE]\r\n\r\n"
        );
        for fragment in [1, 2, 3, 7, wire.len()] {
            let mut sse = Sse::default();
            let mut published = String::new();
            for bytes in wire.as_bytes().chunks(fragment) {
                sse.push(bytes, &mut |text, _| {
                    assert!(matches!(text, Cow::Borrowed(_)));
                    published.push_str(&text);
                    Ok(())
                })?;
            }
            assert_eq!(sse.finish()?, Completion::Finished);
            assert_eq!(published, expected);
            assert_eq!(sse.into_answer(), (expected.into(), String::new()));
        }
        Ok(())
    }

    #[test]
    fn terminal_payloads_are_validated_before_delivery() -> Result<()> {
        for (reason, expected) in [
            ("content_filter", None),
            ("tool_calls", None),
            ("unknown", None),
            ("stop", Some(Completion::Finished)),
            ("length", Some(Completion::TokenLimit)),
        ] {
            let mut sse = Sse::default();
            let mut delivered = Vec::new();
            sse.push(
                b"data: {\"choices\":[{\"delta\":{\"content\":\"Prior answer\",\"reasoning_content\":\"Prior reasoning\"}}]}\n\n",
                &mut |text, reasoning| {
                    delivered.push((text.into_owned(), reasoning.into_owned()));
                    Ok(())
                },
            )?;
            let terminal = format!(
                "data: {{\"choices\":[{{\"delta\":{{\"content\":\" terminal answer\",\"reasoning_content\":\" terminal reasoning\"}},\"finish_reason\":\"{reason}\"}}]}}\n\n"
            );
            let result = sse.push(terminal.as_bytes(), &mut |text, reasoning| {
                delivered.push((text.into_owned(), reasoning.into_owned()));
                Ok(())
            });
            if let Some(completion) = expected {
                result?;
                sse.push(b"data: [DONE]\n\n", &mut |_, _| Ok(()))?;
                assert_eq!(sse.finish()?, completion);
                assert_eq!(delivered.len(), 2);
                assert_eq!(
                    sse.into_answer(),
                    (
                        "Prior answer terminal answer".into(),
                        "Prior reasoning terminal reasoning".into(),
                    )
                );
            } else {
                assert!(result.is_err(), "accepted unsupported reason {reason}");
                assert_eq!(
                    delivered,
                    [("Prior answer".into(), "Prior reasoning".into())]
                );
                assert!(sse.finish().is_err());
                assert!(sse.reply.completion.is_none());
                assert_eq!(
                    sse.into_answer(),
                    ("Prior answer".into(), "Prior reasoning".into())
                );
            }
        }

        let mut sse = Sse::default();
        assert!(
            sse.push(
                b"data: {\"choices\":[{\"delta\":{\"content\":\"answer\"},\"finish_reason\":\"stop\"}]}\n\n",
                &mut |_, _| Err(Failure::Message("Synthetic cancelled delivery")),
            )
            .is_err()
        );
        assert!(sse.reply.completion.is_none());
        assert!(sse.finish().is_err());
        Ok(())
    }

    #[test]
    fn delta_callbacks_borrow_unescaped_text_and_own_escaped_text() -> Result<()> {
        let mut sse = Sse::default();
        let mut received = Vec::new();
        sse.push(
            concat!(
                "data: {\"choices\":[{\"delta\":{\"content\":\"Rain 雨\",\"reasoning\":\"Consider\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"\\n\\u96ea\",\"reasoning_content\":\"\\tthought\"},\"finish_reason\":\"stop\"}]}\n\n",
                "data: [DONE]\n\n",
            ).as_bytes(),
            &mut |text, reasoning| {
                if received.is_empty() {
                    assert!(matches!(text, Cow::Borrowed(_)));
                    assert!(matches!(reasoning, Cow::Borrowed(_)));
                } else {
                    assert!(matches!(text, Cow::Owned(_)));
                    assert!(matches!(reasoning, Cow::Owned(_)));
                }
                received.push((text.into_owned(), reasoning.into_owned()));
                Ok(())
            },
        )?;
        assert_eq!(sse.finish()?, Completion::Finished);
        assert_eq!(
            received,
            [
                ("Rain 雨".to_owned(), "Consider".to_owned()),
                ("\n雪".to_owned(), "\tthought".to_owned()),
            ]
        );
        assert_eq!(
            sse.into_answer(),
            ("Rain 雨\n雪".into(), "Consider\tthought".into())
        );
        Ok(())
    }

    #[test]
    fn framer_lends_one_event_and_retains_the_unconsumed_input() -> Result<()> {
        let mut framer = Framer::default();
        let mut bytes = b"event: message\r\ndata: first\r\n\r\ndata: second\n\n".as_slice();
        let frame = framer
            .next_frame(&mut bytes)?
            .ok_or(Failure::Message("Missing first frame"))?;
        assert_eq!(frame.data, b"first");
        assert_eq!(frame.event, b"message");
        assert_eq!(bytes, b"\ndata: second\n\n");
        let frame = framer
            .next_frame(&mut bytes)?
            .ok_or(Failure::Message("Missing second frame"))?;
        assert_eq!(frame.data, b"second");
        assert_eq!(frame.event, b"");
        assert!(framer.next_frame(&mut bytes)?.is_none());
        Ok(())
    }

    #[test]
    fn first_frame_lends_input_across_line_endings_and_split_bom() -> Result<()> {
        for separator in [b"\n".as_slice(), b"\r\n", b"\r"] {
            for prefix in [b"".as_slice(), b"\xef\xbb\xbf"] {
                let mut framer = Framer::default();
                for byte in prefix.chunks(1) {
                    let mut bytes = byte;
                    assert!(framer.next_frame(&mut bytes)?.is_none());
                    assert!(bytes.is_empty());
                }
                let wire = [
                    b"data: one".as_slice(),
                    separator,
                    separator,
                    b"data: two\n\n",
                ]
                .concat();
                let mut bytes = wire.as_slice();
                let frame = framer
                    .next_frame(&mut bytes)?
                    .ok_or(Failure::Message("Missing first frame"))?;
                assert!(std::ptr::eq(frame.data, &wire[6..9]));
                assert_eq!(framer.line.capacity(), 0);
                assert_eq!(framer.data.capacity(), 0);
                let frame = framer
                    .next_frame(&mut bytes)?
                    .ok_or(Failure::Message("Missing second frame"))?;
                assert_eq!(frame.data, b"two");
                assert!(bytes.is_empty());
            }
        }
        Ok(())
    }

    #[test]
    fn framer_borrows_complete_single_line_payloads() -> Result<()> {
        let mut framer = Framer::default();
        let payload = b"first";
        let prefix = b"event: message\ndata: ";
        let wire = [prefix.as_slice(), payload, b"\n\ndata:second\n\n"].concat();
        let mut bytes = wire.as_slice();
        let frame = framer
            .next_frame(&mut bytes)?
            .ok_or(Failure::Message("Missing event frame"))?;
        assert_eq!(frame.data, payload);
        assert!(std::ptr::eq(
            frame.data,
            &wire[prefix.len()..][..payload.len()]
        ));
        assert_eq!(frame.event, b"message");

        let event = bytes;
        let frame = framer
            .next_frame(&mut bytes)?
            .ok_or(Failure::Message("Missing next event frame"))?;
        let payload = b"second";
        assert_eq!(frame.data, payload);
        assert!(std::ptr::eq(
            frame.data,
            &event[b"data:".len()..][..payload.len()]
        ));
        assert!(frame.event.is_empty());
        assert!(bytes.is_empty());
        assert_eq!(framer.data.capacity(), 0);
        Ok(())
    }

    #[test]
    fn framer_skips_line_storage_for_complete_lines() -> Result<()> {
        let mut framer = Framer::default();
        let mut bytes =
            b"\xef\xbb\xbf: ignored\nevent: message\rdata: first\r\ndata: second\n\n".as_slice();
        let frame = framer
            .next_frame(&mut bytes)?
            .ok_or(Failure::Message("Missing coalesced frame"))?;
        assert_eq!(frame.data, b"first\nsecond");
        assert_eq!(frame.event, b"message");
        assert!(bytes.is_empty());
        assert_eq!(framer.line.capacity(), 0);

        let mut bytes = b"data: par".as_slice();
        assert!(framer.next_frame(&mut bytes)?.is_none());
        assert_eq!(framer.line, b"data: par");
        let mut bytes = b"tial\r\n\r\n".as_slice();
        let frame = framer
            .next_frame(&mut bytes)?
            .ok_or(Failure::Message("Missing fragmented frame"))?;
        assert_eq!(frame.data, b"partial");
        assert!(frame.event.is_empty());
        assert_eq!(bytes, b"\n");
        assert!(framer.next_frame(&mut bytes)?.is_none());
        Ok(())
    }

    #[test]
    fn failed_bom_prefix_stays_in_its_original_line() -> Result<()> {
        for prefix in [b"\xef".as_slice(), b"\xef\xbb"] {
            let mut framer = Framer::default();
            let wire = [prefix, b"data: ignored\n\ndata: accepted\n\n"].concat();
            let mut bytes = wire.as_slice();
            let frame = framer
                .next_frame(&mut bytes)?
                .ok_or(Failure::Message("Missing post-prefix frame"))?;
            assert_eq!(frame.data, b"accepted");
            assert!(framer.next_frame(&mut bytes)?.is_none());
        }
        Ok(())
    }

    #[test]
    fn framer_shrinks_oversized_line_data_and_event_buffers_after_burst() -> Result<()> {
        let mut framer = Framer::default();
        let big_event = vec![b'e'; 4 * 1024];
        let big_payload = vec![b'x'; 64 * 1024];
        let mut wire = Vec::new();
        wire.extend_from_slice(b"event: ");
        wire.extend_from_slice(&big_event);
        wire.extend_from_slice(b"\ndata: ");
        wire.extend_from_slice(&big_payload);
        wire.extend_from_slice(b"\n\n");
        let mut slice = wire.as_slice();
        let frame = framer
            .next_frame(&mut slice)?
            .ok_or(Failure::Message("Missing oversized frame"))?;
        assert_eq!(frame.data.len(), 64 * 1024);
        assert_eq!(frame.event.len(), 4 * 1024);
        assert!(framer.line.capacity() <= LINE_DATA_HIGH_WATER_BYTES);

        let mut follow_up = b"event: message\ndata: ok\n\n".as_slice();
        let frame = framer
            .next_frame(&mut follow_up)?
            .ok_or(Failure::Message("Missing follow-up frame"))?;
        assert_eq!(frame.event, b"message");
        assert_eq!(frame.data, b"ok");
        assert!(framer.line.capacity() <= LINE_DATA_HIGH_WATER_BYTES);
        assert!(framer.data.capacity() <= LINE_DATA_HIGH_WATER_BYTES);
        assert!(framer.event.capacity() <= EVENT_HIGH_WATER_BYTES);
        Ok(())
    }

    #[test]
    fn deepconf_monitor_ignores_absent_and_high_confidence_then_flags_sustained_collapse()
    -> Result<()> {
        let mut plain = Sse::default();
        plain.push(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
            &mut |_, _| Ok(()),
        )?;
        assert_eq!(plain.finish()?, Completion::Finished);
        assert!(!plain.confidence_collapsed());
        assert!(plain.confidence_summary().is_none());

        let mut healthy = Sse::default();
        for _ in 0..70 {
            healthy.push(
                b"data: {\"choices\":[{\"delta\":{\"content\":\"a\"},\"logprobs\":{\"content\":[{\"token\":\"a\",\"logprob\":-0.15,\"top_logprobs\":[{\"token\":\"a\",\"logprob\":-0.15}]}]}}]}\n\n",
                &mut |_, _| Ok(()),
            )?;
        }
        assert!(!healthy.confidence_collapsed());
        let summary = healthy
            .confidence_summary()
            .ok_or(Failure::Message("missing healthy summary"))?;
        assert_eq!(summary.tokens, 70);
        assert!((summary.mean_logprob + 0.15).abs() < 1e-4);

        let mut collapsing = Sse::default();
        for index in 0..64 {
            let lp = if index < 32 { -0.2 } else { -4.0 };
            let frame = format!(
                "data: {{\"choices\":[{{\"delta\":{{\"content\":\"x\"}},\"logprobs\":{{\"content\":[{{\"token\":\"x\",\"logprob\":{lp},\"top_logprobs\":[]}}]}}}}]}}\n\n"
            );
            collapsing.push(frame.as_bytes(), &mut |_, _| Ok(()))?;
            if index < 63 {
                assert!(!collapsing.confidence_collapsed());
            }
        }
        assert!(collapsing.confidence_collapsed());
        let collapsed_summary = collapsing
            .confidence_summary()
            .ok_or(Failure::Message("missing collapsed summary"))?;
        assert!(collapsed_summary.collapsed);
        assert!(
            collapsed_summary
                .min_window_logprob
                .is_some_and(|w| w < -3.2)
        );
        Ok(())
    }
}
