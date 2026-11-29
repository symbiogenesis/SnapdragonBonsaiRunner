//! Bounded request-window recovery. Committed history remains owned by the caller.

use super::{
    CONTEXT_LIMIT_MESSAGE, Command, Failure, IMAGE_LIMIT_MESSAGE, MAX_REQUEST_IMAGES,
    MAX_WIRE_HISTORY_MESSAGES, MESSAGE_LIMIT_MESSAGE, Message, REQUEST_LIMIT_MESSAGE, Result,
    check_commands, multimodal_request_byte_limit, request_byte_limit,
};
use std::sync::mpsc::Receiver;

pub(super) fn is_capacity_rejection(error: Failure) -> bool {
    matches!(
        error,
        Failure::Rejected(
            CONTEXT_LIMIT_MESSAGE
                | REQUEST_LIMIT_MESSAGE
                | MESSAGE_LIMIT_MESSAGE
                | IMAGE_LIMIT_MESSAGE
        )
    ) || error == request_byte_limit()
        || error == multimodal_request_byte_limit()
}

fn wire_start(pending: &[Message], minimum_start: usize) -> usize {
    let Some((current, history)) = pending.split_last() else {
        return 0;
    };
    let limit_start = pending
        .len()
        .saturating_sub(MAX_WIRE_HISTORY_MESSAGES)
        .next_multiple_of(2);
    let minimum_start = minimum_start.max(limit_start);
    let mut remaining_images = MAX_REQUEST_IMAGES.saturating_sub(current.images.len());
    let mut start = history.len();
    for pair in history[minimum_start..].rchunks_exact(2) {
        let images = pair[0].images.len().saturating_add(pair[1].images.len());
        let Some(remaining) = remaining_images.checked_sub(images) else {
            break;
        };
        remaining_images = remaining;
        start -= pair.len();
    }
    start
}

/// Attempt the full admissible suffix first, then successively smaller whole-turn
/// suffixes. A final current-message-only attempt bounds work even for old,
/// unusually large turns. Only closed, pre-generation capacity errors get a retry.
pub(super) fn fit<T>(
    pending: &[Message],
    minimum_start: usize,
    commands: &Receiver<Command>,
    mut attempt: impl FnMut(&[Message]) -> Result<T>,
) -> Result<(usize, T)> {
    let end = pending.len().saturating_sub(1);
    let mut start = wire_start(pending, minimum_start);
    // Four candidates bound exact token counts and leave room in the broker's
    // burst for a search probe and later reply stages.
    for keep_half in [true, true, false] {
        check_commands(commands)?;
        match attempt(&pending[start..]) {
            Ok(reply) => return Ok((start, reply)),
            Err(error) if start < end && is_capacity_rejection(error) => {
                let pairs = (end - start) / 2;
                let keep = if keep_half { pairs / 2 } else { 0 };
                start = end - keep * 2;
            }
            Err(error) => return Err(error),
        }
    }
    check_commands(commands)?;
    attempt(&pending[start..]).map(|reply| (start, reply))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::{
        MAX_STORED_HISTORY_MESSAGES, ResponseOptions, serialize_request_with_options,
        trim_stored_history,
    };
    use std::sync::{Arc, mpsc};

    fn message(role: &'static str, content: &str) -> Message {
        Message {
            role,
            content: content.into(),
            reasoning_content: None,
            images: Arc::default(),
        }
    }

    fn pending_turns(pairs: usize) -> Vec<Message> {
        let mut pending = Vec::new();
        for i in 0..pairs {
            pending.push(message("user", &format!("Prompt {i}")));
            pending.push(message("assistant", &format!("Answer {i}")));
        }
        pending.push(message("user", "Current 🌱"));
        pending
    }

    #[test]
    fn long_history_caps_wire_count_and_images_at_whole_turn_boundaries() -> Result<()> {
        let mut pending = pending_turns(200);
        let (_sender, commands) = mpsc::channel();
        let (start, ()) = fit(&pending, 0, &commands, |window| {
            assert_eq!(window.len(), MAX_WIRE_HISTORY_MESSAGES);
            assert_eq!(window[0].content.as_ref(), "Prompt 137");
            assert_eq!(
                window.last().map(|message| message.content.as_ref()),
                Some("Current 🌱")
            );
            Ok(())
        })?;
        assert_eq!(start, 274);
        let image = Arc::<str>::from("data:image/png;base64,AAAA");
        pending[394].images = vec![Arc::clone(&image); 12].into();
        pending[396].images = vec![Arc::clone(&image); 12].into();
        pending[400].images = vec![image; 2].into();
        let (start, ()) = fit(&pending, 0, &commands, |window| {
            assert_eq!(window[0].content.as_ref(), "Prompt 198");
            assert_eq!(window[0].images.len(), 12);
            assert_eq!(window.last().map(|message| message.images.len()), Some(2));
            Ok(())
        })?;
        assert_eq!(start, 396);
        assert_eq!(pending[394].images.len(), 12);
        Ok(())
    }

    #[test]
    fn long_history_recovers_from_escaped_bytes_and_exact_context_pressure() -> Result<()> {
        let mut pending = pending_turns(8);
        pending[0].content = "\\".repeat(600 * 1024).into();
        let (_sender, commands) = mpsc::channel();
        let options = ResponseOptions {
            max_completion_tokens: 2048,
            system_appendix: Some("Persistent instructions".into()),
            turn_appendix: Some("Current-turn evidence".into()),
            ..ResponseOptions::default()
        };
        let mut attempts = Vec::new();
        let (start, body) = fit(&pending, 0, &commands, |window| {
            attempts.push(window.len());
            let body = serialize_request_with_options(window, &options)?;
            if window.len() > 5 {
                return Err(Failure::Rejected(CONTEXT_LIMIT_MESSAGE));
            }
            Ok(body)
        })?;
        assert_eq!(attempts, [17, 9, 5]);
        assert_eq!(start, 12);
        let body = String::from_utf8(body).map_err(|_| Failure::Message("invalid test request"))?;
        for expected in [
            "Persistent instructions",
            "Current-turn evidence",
            "Current 🌱",
            "Answer 6",
        ] {
            assert!(body.contains(expected));
        }
        assert!(!body.contains("Prompt 5"));
        assert_eq!(pending[0].content.len(), 600 * 1024);
        Ok(())
    }

    #[test]
    fn long_history_attempts_are_bounded_and_stop_or_opaque_failure_win() {
        let pending = pending_turns(60);
        let (sender, commands) = mpsc::channel();
        let mut attempts = Vec::new();
        let limit = Failure::Rejected(CONTEXT_LIMIT_MESSAGE);
        assert_eq!(
            fit(&pending, 0, &commands, |window| {
                attempts.push(window.len());
                Err::<(), _>(limit)
            }),
            Err(limit)
        );
        assert_eq!(attempts, [121, 61, 31, 1]);
        let unknown = Failure::Message("The response disconnected.");
        assert_eq!(
            fit(&pending, 0, &commands, |window| {
                assert_eq!(window.len(), pending.len());
                Err::<(), _>(unknown)
            }),
            Err(unknown)
        );
        assert_eq!(
            fit(&pending, 0, &commands, |window| {
                assert_eq!(window.len(), pending.len());
                assert!(sender.send(Command::Stop).is_ok());
                Err::<(), _>(limit)
            }),
            Err(Failure::Stopped)
        );
    }

    #[test]
    fn long_history_storage_keeps_complete_recent_pairs_under_count_and_byte_limits() {
        let mut stored = pending_turns(MAX_STORED_HISTORY_MESSAGES / 2 + 1);
        drop(stored.pop());
        assert_eq!(trim_stored_history(&mut stored), 2);
        assert_eq!(stored.len(), MAX_STORED_HISTORY_MESSAGES);
        assert_eq!(stored[0].content.as_ref(), "Prompt 1");

        let large = Arc::<str>::from("A".repeat(12 * 1024 * 1024));
        for index in [0, 2, 4] {
            stored[index].images = Arc::from([Arc::clone(&large)]);
        }
        assert_eq!(trim_stored_history(&mut stored), 2);
        assert_eq!(stored[0].content.as_ref(), "Prompt 2");
        assert_eq!(
            stored.last().map(|message| message.content.as_ref()),
            Some("Answer 256")
        );
    }
}
