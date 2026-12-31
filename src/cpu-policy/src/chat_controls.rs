//! Control tokens reserved by the chat template, shared by prompt preparation and broker admission.

const PIPE_SPELLINGS: &[&str] = &[
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|object_ref_start|>",
    "<|object_ref_end|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|quad_start|>",
    "<|quad_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
    "<|repo_name|>",
    "<|file_sep|>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<|audio_pad|>",
];
const SLASH_SPELLINGS: &[&str] = &["</tool_call>", "</tool_response>", "</think>"];
const T_SPELLINGS: &[&str] = &[
    "<tool_call>",
    "<tool_response>",
    "<think>",
    "<tts_pad>",
    "<tts_text_bos>",
    "<tts_text_eod>",
    "<tts_text_bos_single>",
];

/// Iterate over the complete inventory in matcher order for policy checks.
pub fn spellings() -> impl Iterator<Item = &'static str> {
    PIPE_SPELLINGS
        .iter()
        .chain(SLASH_SPELLINGS)
        .chain(T_SPELLINGS)
        .copied()
}

/// Detect exact model control tokens without allocation or normalization.
/// Removing tokens could expose another marker or alter the prompt's token count.
pub fn contains(text: &str) -> bool {
    let bytes = text.as_bytes();
    memchr::memchr_iter(b'<', bytes).any(|offset| {
        let remainder = &bytes[offset..];
        let candidates = match remainder.get(1) {
            Some(b'|') => PIPE_SPELLINGS,
            Some(b'/') => SLASH_SPELLINGS,
            Some(b't') => T_SPELLINGS,
            _ => return false,
        };
        candidates
            .iter()
            .any(|spelling| remainder.starts_with(spelling.as_bytes()))
    })
}
