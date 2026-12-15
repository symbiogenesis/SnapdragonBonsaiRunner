//! Conversation-only messages with cached layout and viewport culling.
//! Application diagnostics never enter this model.
use crate::window::image_cache::PrehashedSvg;
use eframe::egui::{self, Color32, FontId, RichText, Vec2};
use std::{ops::Range, sync::Arc};

#[cfg(test)]
mod cache_tests;
pub(crate) mod formatting;
mod iteration;
mod layout;
mod message_controls;
mod search;

#[derive(Clone, Copy)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "Message actions, speech and image export have independent availability gates."
)]
pub(super) struct MessageControls<'a> {
    pub(super) history: &'a [super::client::Message],
    pub(super) can_send: bool,
    pub(super) can_reload: bool,
    pub(super) can_branch: bool,
    pub(super) speech_loading: Option<u64>,
    pub(super) speech_preparing: bool,
    pub(super) export_busy: bool,
}

pub(super) enum TranscriptAction {
    ReadAloud(u64),
    Message(super::iteration::MessageAction),
    OpenLightbox {
        svg: PrehashedSvg,
        intrinsic_size: Vec2,
        suggested_stem: String,
    },
    InspectAttachment {
        message_id: u64,
        index: usize,
    },
    SaveImage {
        svg: PrehashedSvg,
        suggested_stem: String,
    },
}

const MAX_BYTES: usize = 4 * 1024 * 1024;
const MAX_TRAILING_BYTES: usize = MAX_BYTES + crate::client::MAX_BODY;
pub(super) const MAX_MESSAGES: usize = 512;
pub(super) const MESSAGE_INSET: Vec2 = Vec2::new(16.0, 12.0);
const MESSAGE_ACTION_SIZE: f32 = 32.0;
const MESSAGE_CONTENT_GAP: f32 = 6.0;
pub(super) const MESSAGE_GAP: f32 = 12.0;
const GENERATING_IMAGE_HEIGHT: f32 = 120.0;
const ATTACHMENT_CARD_HEIGHT: f32 = 56.0;
const ATTACHMENT_CARD_GAP: f32 = 8.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(super) enum Role {
    User,
    Assistant,
}

pub(super) struct TextSegmentCache {
    pub(super) body: Arc<egui::Galley>,
    equations: Arc<[formatting::math::Placed]>,
    pub(super) code_panels: Arc<[egui::Rect]>,
    pub(in crate::window::transcript) source_map: Arc<formatting::SourceMap>,
    pub(super) underline: Vec<[egui::Pos2; 2]>,
    pub(in crate::window::transcript) chunk_digest: Option<u64>,
}

impl TextSegmentCache {
    pub(in crate::window::transcript) fn clone_settled(&self) -> Self {
        Self {
            body: Arc::clone(&self.body),
            equations: Arc::clone(&self.equations),
            code_panels: Arc::clone(&self.code_panels),
            source_map: Arc::clone(&self.source_map),
            underline: Vec::new(),
            chunk_digest: self.chunk_digest,
        }
    }
}

pub(super) enum CachedSegment {
    Text(TextSegmentCache),
    CodeBlock {
        language: Arc<str>,
        text: TextSegmentCache,
        index: usize,
    },
    BlockQuote {
        text: TextSegmentCache,
        index: usize,
    },
    Image {
        svg: PrehashedSvg,
        intrinsic_size: Vec2,
        preview_size: Vec2,
        card_size: Vec2,
        index: usize,
    },
    GeneratingImage {
        card_size: Vec2,
    },
}

impl CachedSegment {
    pub(super) const fn text_cache(&self) -> Option<&TextSegmentCache> {
        match self {
            Self::Text(text) | Self::CodeBlock { text, .. } | Self::BlockQuote { text, .. } => {
                Some(text)
            }
            Self::Image { .. } | Self::GeneratingImage { .. } => None,
        }
    }

    const fn text_cache_mut(&mut self) -> Option<&mut TextSegmentCache> {
        match self {
            Self::Text(text) | Self::CodeBlock { text, .. } | Self::BlockQuote { text, .. } => {
                Some(text)
            }
            Self::Image { .. } | Self::GeneratingImage { .. } => None,
        }
    }

    const fn text_top_inset(&self) -> f32 {
        match self {
            Self::CodeBlock { .. } => {
                formatting::CODE_BLOCK_HEADER_HEIGHT + formatting::CODE_BLOCK_PAD_Y
            }
            Self::BlockQuote { .. } => formatting::BLOCK_QUOTE_PAD_Y,
            Self::Text(_) | Self::Image { .. } | Self::GeneratingImage { .. } => 0.0,
        }
    }

    fn height(&self) -> f32 {
        match self {
            Self::Text(text) => text.body.size().y,
            Self::CodeBlock { text, .. } => {
                formatting::CODE_BLOCK_HEADER_HEIGHT
                    + 2.0 * formatting::CODE_BLOCK_PAD_Y
                    + text.body.size().y.max(18.0)
            }
            Self::BlockQuote { text, .. } => (text.body.size().y
                + 2.0 * formatting::BLOCK_QUOTE_PAD_Y)
                .max(formatting::BLOCK_QUOTE_MIN_HEIGHT),
            Self::Image { card_size, .. } | Self::GeneratingImage { card_size } => card_size.y,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct LayoutStyleKey {
    pub(super) width: f32,
    pub(super) pixels_per_point: f32,
    pub(super) text_size: f32,
    pub(super) color: Color32,
    pub(super) code_background: Color32,
    pub(super) strong_color: Color32,
    pub(super) reasoning_color: Color32,
    pub(super) highlight_fill: Color32,
    pub(super) highlight_color: Color32,
    pub(super) dark_mode: bool,
    pub(super) high_contrast: bool,
    pub(super) override_text_color: Option<Color32>,
}

impl LayoutStyleKey {
    pub(super) fn from_ui(ui: &egui::Ui, width: f32) -> Self {
        let visuals = ui.visuals();
        Self {
            width,
            pixels_per_point: ui.ctx().pixels_per_point(),
            text_size: super::appearance::text_size(ui.ctx()),
            color: visuals.text_color(),
            code_background: visuals.code.bg_color,
            strong_color: visuals.strong_text_color(),
            reasoning_color: visuals.weak_text_color(),
            highlight_fill: visuals.selection.bg_fill,
            highlight_color: visuals.selection.stroke.color,
            dark_mode: visuals.dark_mode,
            high_contrast: super::appearance::is_high_contrast(visuals),
            override_text_color: visuals.override_text_color,
        }
    }
}

struct LayoutCache {
    width: f32,
    pixels_per_point: f32,
    text_size: f32,
    color: Color32,
    code_background: Option<Color32>,
    strong_color: Option<Color32>,
    assistant_syntax_theme: Option<(bool, bool, Option<Color32>)>,
    reasoning_color: Color32,
    body_revision: u64,
    pending: bool,
    streaming_chunks: bool,
    // Search owns the ranges. For an unchanged body and effective query, the
    // visible ranges are always the same prefix; eviction may change its count.
    highlights: HighlightKey,
    selected: Option<Range<usize>>,
    // Only the active result owns underline geometry. Navigation reuses the
    // highlighted galley instead of rebuilding every match's layout section.
    highlight_fill: Color32,
    highlight_color: Color32,
    reasoning_bytes: usize,
    reasoning_settled_bytes: usize,
    segments: Vec<CachedSegment>,
    // Cumulative body heights at block ends, excluding the following gap.
    // A retained prefix keeps both its galleys and its existing geometry.
    segment_ends: Vec<f32>,
    prefix_anchor: Option<RetainedPrefix>,
    reasoning: Vec<Arc<egui::Galley>>,
}

enum RetainedPrefix {
    Markdown(formatting::PrefixAnchor),
    Source(formatting::SourcePrefix),
}

impl LayoutCache {
    #[cfg(test)]
    pub(super) fn first_text(&self) -> Option<&TextSegmentCache> {
        self.segments.iter().find_map(CachedSegment::text_cache)
    }

    pub(super) fn text_offset_y(&self, source_offset: usize) -> Option<f32> {
        let first_segment = first_offset_segment(&self.segments, source_offset);
        let (index, segment, text) = self
            .segments
            .iter()
            .enumerate()
            .skip(first_segment)
            .find_map(|(index, segment)| segment.text_cache().map(|text| (index, segment, text)))?;
        let y = index.checked_sub(1).map_or(0.0, |previous| {
            self.segment_ends[previous] + MESSAGE_CONTENT_GAP
        }) + segment.text_top_inset();
        let display = text.source_map.offset(source_offset);
        let characters = text.body.job.text.get(..display)?.chars().count();
        Some(
            y + text
                .body
                .pos_from_cursor(egui::text::CCursor::new(characters))
                .center()
                .y,
        )
    }

    fn body_height(&self) -> f32 {
        match self.segments.as_slice() {
            [] => 20.0,
            [segment] => segment.height().max(20.0),
            _ => self.segment_ends.last().copied().unwrap_or_default(),
        }
    }
}

fn update_segment_ends(ends: &mut Vec<f32>, segments: &[CachedSegment], retained: usize) {
    if segments.len() < 2 {
        ends.clear();
        return;
    }
    debug_assert!(retained <= segments.len());
    ends.truncate(retained);
    ends.reserve(segments.len() - ends.len());
    let mut y = ends.last().copied().unwrap_or_default();
    for (index, segment) in segments.iter().enumerate().skip(ends.len()) {
        if index > 0 {
            y += MESSAGE_CONTENT_GAP;
        }
        y += segment.height();
        ends.push(y);
    }
}

fn reasoning_paragraph_ranges(text: &str, start: usize) -> (Vec<(usize, usize)>, usize) {
    if start >= text.len() {
        return (Vec::new(), start);
    }
    let bytes = text.as_bytes();
    let mut ranges = Vec::new();
    let mut chunk_start = start;
    let mut settled_bytes = start;
    let mut pos = start;
    while pos + 1 < bytes.len() {
        if bytes[pos] == b'\n' && bytes[pos + 1] == b'\n' {
            let mut gap_end = pos + 2;
            while bytes.get(gap_end) == Some(&b'\n') {
                gap_end += 1;
            }
            if pos > chunk_start && gap_end < bytes.len() {
                ranges.push((chunk_start, pos));
                chunk_start = gap_end;
                settled_bytes = gap_end;
            }
            pos = gap_end;
        } else {
            pos += 1;
        }
    }
    if chunk_start < text.len() || ranges.is_empty() {
        ranges.push((chunk_start, text.len()));
    }
    (ranges, settled_bytes)
}

fn sections_match(a: &[egui::text::LayoutSection], b: &[egui::text::LayoutSection]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.byte_range == y.byte_range
                && x.leading_space.to_bits() == y.leading_space.to_bits()
                && x.format == y.format
        })
}

fn first_offset_segment(segments: &[CachedSegment], source_offset: usize) -> usize {
    // Every text segment from this position onward has no later text segment
    // whose mapping starts at or before the offset. Unmapped segments do not
    // set a boundary, but can still receive the existing clamped cursor.
    segments
        .iter()
        .rposition(|segment| {
            segment.text_cache().is_some_and(|text| {
                text.source_map
                    .first_source_start()
                    .is_some_and(|start| start <= source_offset)
            })
        })
        .unwrap_or(0)
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct HighlightKey {
    query_revision: u64,
    count: usize,
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "Message state tracks orthogonal completion, streaming, and reasoning flags."
)]
pub(super) struct Message {
    #[serde(skip)]
    pub(super) id: u64,
    pub(super) role: Role,
    // Recovery jobs share existing text. Appending detaches only the field
    // being changed when a snapshot still owns its previous value.
    pub(super) body: Arc<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) attachments: Vec<crate::attachment_import::Attachment>,
    #[serde(default)]
    history_index: Option<usize>,
    // Identifies a live turn across recovery without guessing from duplicate text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    turn_prefix: Option<usize>,
    // A failed prompt can be retried only against its original history prefix.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    retry_prefix: Option<usize>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub(super) interrupted: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub(super) token_limit: bool,
    #[serde(skip)]
    body_revision: u64,
    #[serde(skip)]
    content_epoch: u64,
    reasoning: Arc<String>,
    #[serde(skip)]
    pending: bool,
    #[serde(skip)]
    show_reasoning: bool,
    #[serde(skip)]
    cache: Option<LayoutCache>,
    #[serde(skip)]
    markdown: formatting::Pending,
    #[serde(skip)]
    svg_cursor: super::svg_fence::StreamingSvgCursor,
    #[serde(skip)]
    measured_height: Option<f32>,
    #[serde(skip)]
    can_speak_cache: std::cell::Cell<Option<(u64, bool)>>,
    #[cfg(test)]
    #[serde(skip)]
    body_layouts: usize,
    #[cfg(test)]
    #[serde(skip)]
    shaped_galleys: usize,
    #[cfg(test)]
    #[serde(skip)]
    reasoning_galleys_shaped: usize,
    #[cfg(test)]
    #[serde(skip)]
    cache_updates: usize,
    #[cfg(test)]
    #[serde(skip)]
    underline_layouts: usize,
    #[cfg(test)]
    #[serde(skip)]
    highlight_range_visits: std::cell::Cell<usize>,
    #[cfg(test)]
    #[serde(skip)]
    history_checks: std::cell::Cell<usize>,
}

impl Message {
    #[cfg(test)]
    pub(super) fn reasoning(&self) -> &str {
        &self.reasoning
    }

    #[cfg(test)]
    pub(super) fn find_highlight_counts(&self, needle: &str) -> (usize, usize) {
        let Some(cache) = self.cache.as_ref() else {
            return (0, 0);
        };
        let mut highlighted_sections = 0_usize;
        let mut underline_segments = 0_usize;
        for segment in &cache.segments {
            if let Some(text) = segment.text_cache() {
                underline_segments += text.underline.len();
                for section in &text.body.job.sections {
                    if section.format.background == cache.highlight_fill
                        && section.format.color == cache.highlight_color
                        && text
                            .body
                            .job
                            .text
                            .get(section.byte_range.start.0..section.byte_range.end.0)
                            .is_some_and(|slice| slice.contains(needle))
                    {
                        highlighted_sections += 1;
                    }
                }
            }
        }
        (highlighted_sections, underline_segments)
    }

    pub(super) fn searchable_body(&self) -> (&'static str, &str) {
        match self.role {
            Role::User => ("user", &self.body),
            Role::Assistant => (
                "assistant",
                if self.history_index.is_some() {
                    &self.body
                } else {
                    ""
                },
            ),
        }
    }
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "Serde skip_serializing_if predicates receive a reference to the field."
)]
const fn is_false(value: &bool) -> bool {
    !*value
}

#[derive(serde::Serialize)]
pub(super) struct SerializedMessage {
    role: Role,
    body: Arc<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    attachments: Vec<crate::attachment_import::Attachment>,
    history_index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    turn_prefix: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    retry_prefix: Option<usize>,
    #[serde(skip_serializing_if = "is_false")]
    interrupted: bool,
    #[serde(skip_serializing_if = "is_false")]
    token_limit: bool,
    reasoning: Arc<String>,
}

#[derive(serde::Serialize)]
pub(super) struct SerializedTranscript {
    messages: Vec<SerializedMessage>,
}

#[derive(Default, serde::Serialize)]
pub(super) struct Transcript {
    pub(super) messages: Vec<Message>,
    #[serde(skip)]
    pub(super) history_limited: bool,
    // All production text mutations go through this type. Keep the running
    // total out of recovery data and rebuild it when messages are restored.
    #[serde(skip)]
    text_bytes: usize,
    #[serde(skip)]
    next_id: u64,
    #[serde(skip)]
    history_revision: u64,
    #[serde(skip)]
    structural_revision: u64,
    #[serde(skip)]
    search: search::Search,
    #[serde(skip)]
    viewport: layout::Viewport,
    // Startup waits for a completed presentation frame of the visible rows,
    // without draining formatting work for the rest of the saved conversation.
    #[serde(skip)]
    presentation: Option<(u64, bool)>,
    #[cfg(test)]
    #[serde(skip)]
    trim_message_visits: usize,
    #[cfg(test)]
    #[serde(skip)]
    trim_batches: usize,
}

impl<'de> serde::Deserialize<'de> for Transcript {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct StoredTranscript {
            #[serde(deserialize_with = "super::persistence::deserialize_transcript_messages")]
            messages: Vec<Message>,
        }
        let stored = StoredTranscript::deserialize(deserializer)?;
        let mut transcript = Self::default();
        for mut message in stored.messages {
            transcript.next_id = transcript.next_id.wrapping_add(1);
            message.id = transcript.next_id;
            transcript.text_bytes = transcript.text_bytes.saturating_add(message.text_bytes());
            transcript.messages.push(message);
        }
        if !transcript.valid_saved() {
            return Err(serde::de::Error::custom(
                "Saved transcript exceeds its text or message limit.",
            ));
        }
        Ok(transcript)
    }
}

impl Transcript {
    pub(super) fn serialized_snapshot(&self) -> SerializedTranscript {
        SerializedTranscript {
            messages: self
                .messages
                .iter()
                .map(|message| SerializedMessage {
                    role: message.role,
                    body: Arc::clone(&message.body),
                    attachments: message.attachments.clone(),
                    history_index: message.history_index,
                    turn_prefix: message.turn_prefix,
                    retry_prefix: message.retry_prefix,
                    interrupted: message.interrupted,
                    token_limit: message.token_limit,
                    reasoning: Arc::clone(&message.reasoning),
                })
                .collect(),
        }
    }

    pub(super) fn salvage_from_json(value: &serde_json::Value) -> Self {
        #[derive(serde::Deserialize)]
        struct SalvageMessage {
            role: Role,
            body: String,
            #[serde(default)]
            attachments: Vec<serde_json::Value>,
            #[serde(default)]
            history_index: Option<usize>,
            #[serde(default)]
            turn_prefix: Option<usize>,
            #[serde(default)]
            retry_prefix: Option<usize>,
            #[serde(default)]
            interrupted: bool,
            #[serde(default)]
            token_limit: bool,
            #[serde(default)]
            reasoning: String,
        }

        let Some(items) = value.get("messages").and_then(serde_json::Value::as_array) else {
            return Self::default();
        };
        let mut transcript = Self::default();
        for item in items.iter().take(MAX_MESSAGES) {
            let mut message = if let Ok(strict) = serde_json::from_value::<Message>(item.clone()) {
                strict
            } else if let Ok(loose) = serde_json::from_value::<SalvageMessage>(item.clone()) {
                let attachments = if loose.role == Role::User {
                    let candidate: Vec<crate::attachment_import::Attachment> = loose
                        .attachments
                        .into_iter()
                        .filter_map(|raw| serde_json::from_value(raw).ok())
                        .take(crate::attachment_import::MAX_ATTACHMENTS_PER_MESSAGE)
                        .collect();
                    if valid_attachments(&candidate) {
                        candidate
                    } else {
                        Vec::new()
                    }
                } else {
                    Vec::new()
                };
                Message {
                    id: 0,
                    role: loose.role,
                    body: Arc::new(loose.body),
                    attachments,
                    history_index: loose.history_index,
                    turn_prefix: loose.turn_prefix,
                    retry_prefix: loose.retry_prefix,
                    interrupted: loose.interrupted,
                    token_limit: loose.token_limit,
                    body_revision: 0,
                    content_epoch: 0,
                    reasoning: Arc::new(loose.reasoning),
                    pending: false,
                    show_reasoning: false,
                    cache: None,
                    markdown: formatting::Pending::default(),
                    svg_cursor: super::svg_fence::StreamingSvgCursor::default(),
                    measured_height: None,
                    can_speak_cache: std::cell::Cell::new(None),
                    #[cfg(test)]
                    body_layouts: 0,
                    #[cfg(test)]
                    shaped_galleys: 0,
                    #[cfg(test)]
                    reasoning_galleys_shaped: 0,
                    #[cfg(test)]
                    cache_updates: 0,
                    #[cfg(test)]
                    underline_layouts: 0,
                    #[cfg(test)]
                    highlight_range_visits: std::cell::Cell::new(0),
                    #[cfg(test)]
                    history_checks: std::cell::Cell::new(0),
                }
            } else {
                continue;
            };
            if (message.role != Role::User && !message.attachments.is_empty())
                || !valid_attachments(&message.attachments)
            {
                message.attachments.clear();
            }
            let addition = message.text_bytes();
            if !saved_text_fits(
                transcript.text_bytes.saturating_add(addition),
                transcript.messages.len() + 1,
            ) {
                break;
            }
            transcript.next_id = transcript.next_id.wrapping_add(1);
            message.id = transcript.next_id;
            transcript.text_bytes = transcript.text_bytes.saturating_add(addition);
            transcript.messages.push(message);
        }
        transcript
    }

    pub(super) fn invalidate_presentation(&mut self) {
        self.presentation = None;
    }

    pub(super) fn presentation_pending(&self, ctx: &egui::Context) -> bool {
        !self.messages.is_empty()
            && self
                .presentation
                .is_none_or(|(frame, pending)| pending || frame >= ctx.cumulative_frame_nr())
    }

    pub(super) const fn history_revision(&self) -> u64 {
        self.history_revision
    }

    pub(super) const fn structural_revision(&self) -> u64 {
        self.structural_revision
    }

    pub(super) fn valid_saved(&self) -> bool {
        let text_bytes = self.messages.iter().fold(0_usize, |total, message| {
            total.saturating_add(message.text_bytes())
        });
        self.messages.len() <= MAX_MESSAGES
            && saved_text_fits(text_bytes, self.messages.len())
            && self.messages.iter().all(|message| {
                (message.role == Role::User || message.attachments.is_empty())
                    && valid_attachments(&message.attachments)
            })
    }

    pub(super) fn clear(&mut self) {
        self.history_revision = self.history_revision.wrapping_add(1);
        self.structural_revision = self.structural_revision.wrapping_add(1);
        self.messages.clear();
        self.history_limited = false;
        self.text_bytes = 0;
        self.search = search::Search::default();
        self.viewport = layout::Viewport::default();
        self.presentation = None;
    }

    pub(super) fn remove_empty_response(&mut self) {
        let removed = self.messages.pop_if(|message| {
            message.pending = false;
            message.role == Role::Assistant
                && message.body.is_empty()
                && message.reasoning.is_empty()
        });
        if removed.is_some() {
            self.history_revision = self.history_revision.wrapping_add(1);
            self.structural_revision = self.structural_revision.wrapping_add(1);
            self.search.invalidate();
        }
    }

    pub(super) fn push(&mut self, role: Role, body: String) {
        self.push_with_attachments(role, body, Vec::new());
    }

    pub(super) fn push_with_attachments(
        &mut self,
        role: Role,
        body: String,
        attachments: Vec<crate::attachment_import::Attachment>,
    ) {
        self.presentation = None;
        self.history_revision = self.history_revision.wrapping_add(1);
        self.structural_revision = self.structural_revision.wrapping_add(1);
        self.search.invalidate();
        self.next_id = self.next_id.wrapping_add(1);
        self.text_bytes = self.text_bytes.saturating_add(body.len());
        self.messages.push(Message {
            id: self.next_id,
            role,
            body: Arc::new(body),
            attachments,
            history_index: None,
            turn_prefix: None,
            retry_prefix: None,
            interrupted: false,
            token_limit: false,
            body_revision: 0,
            content_epoch: 0,
            reasoning: Arc::default(),
            pending: role == Role::Assistant,
            show_reasoning: false,
            cache: None,
            markdown: formatting::Pending::default(),
            svg_cursor: super::svg_fence::StreamingSvgCursor::default(),
            measured_height: None,
            can_speak_cache: std::cell::Cell::new(None),
            #[cfg(test)]
            body_layouts: 0,
            #[cfg(test)]
            shaped_galleys: 0,
            #[cfg(test)]
            reasoning_galleys_shaped: 0,
            #[cfg(test)]
            cache_updates: 0,
            #[cfg(test)]
            underline_layouts: 0,
            #[cfg(test)]
            highlight_range_visits: std::cell::Cell::new(0),
            #[cfg(test)]
            history_checks: std::cell::Cell::new(0),
        });
        self.trim();
    }

    pub(super) fn replace_response(&mut self, text: &str, reasoning: Option<&str>) {
        if self
            .messages
            .last()
            .is_none_or(|message| message.role != Role::Assistant)
        {
            self.push(Role::Assistant, String::new());
        }
        if let Some(message) = self.messages.last_mut() {
            message.measured_height = Some(message.height());
            self.history_revision = self.history_revision.wrapping_add(1);
            self.structural_revision = self.structural_revision.wrapping_add(1);
            self.search.replaced(message.id);
            self.text_bytes = self.text_bytes.saturating_sub(message.text_bytes());
            replace_shared_text(&mut message.body, text);
            message.body_revision = message.body_revision.wrapping_add(1);
            message.content_epoch = message.content_epoch.wrapping_add(1);
            message.svg_cursor.reset();
            replace_shared_text(&mut message.reasoning, reasoning.unwrap_or_default());
            self.text_bytes = self.text_bytes.saturating_add(message.text_bytes());
            message.cache = None;
        }
        self.trim();
        self.remove_empty_response();
    }

    pub(super) fn append(&mut self, text: &str, reasoning: bool) {
        if !reasoning {
            self.search.appended();
        }
        if !text.is_empty()
            && let Some(message) = self.messages.last_mut()
            && message.role == Role::Assistant
        {
            if reasoning {
                append_shared_text(&mut message.reasoning, text);
            } else {
                append_shared_text(&mut message.body, text);
                self.history_revision = self.history_revision.wrapping_add(1);
                message.body_revision = message.body_revision.wrapping_add(1);
            }
            self.text_bytes = self.text_bytes.saturating_add(text.len());
            // Layout keys track answer revisions and reasoning lengths independently.
        }
        self.trim();
    }

    pub(super) fn begin_response_stage(&mut self, is_answer: bool) {
        let Some(previous) = self
            .messages
            .last_mut()
            .filter(|m| m.role == Role::Assistant)
        else {
            return;
        };
        // Only the current answer may be adopted after Stop or recovery. Keep
        // the prompt binding across planning, drafts and empty stage changes.
        previous.turn_prefix = None;
        previous.pending = false;
        if !previous.body.is_empty() || !previous.reasoning.is_empty() {
            self.push(Role::Assistant, String::new());
        }
        if is_answer {
            let prefix = self
                .messages
                .iter()
                .rfind(|m| m.role == Role::User)
                .and_then(|prompt| prompt.turn_prefix);
            if let Some(message) = self.messages.last_mut() {
                message.turn_prefix = prefix;
            }
        }
    }

    fn trim(&mut self) {
        if self.text_bytes <= MAX_BYTES && self.messages.len() <= MAX_MESSAGES {
            return;
        }
        let mut removed = 0;
        // Bound message ownership and per-frame traversal even when messages
        // contain little or no text. Preserve the final two messages under the
        // byte policy; inspect only the evicted prefix and move the suffix once.
        for message in self
            .messages
            .iter()
            .take(self.messages.len().saturating_sub(2))
        {
            if self.text_bytes <= MAX_BYTES && self.messages.len() - removed <= MAX_MESSAGES {
                break;
            }
            #[cfg(test)]
            {
                self.trim_message_visits += 1;
            }
            self.text_bytes = self.text_bytes.saturating_sub(message.text_bytes());
            removed += 1;
        }
        if removed > 0 {
            self.history_revision = self.history_revision.wrapping_add(1);
            self.structural_revision = self.structural_revision.wrapping_add(1);
            self.search.invalidate();
            drop(self.messages.drain(..removed));
            #[cfg(test)]
            {
                self.trim_batches += 1;
            }
        }
    }

    pub(super) fn plain_text(&self) -> String {
        let messages = self
            .messages
            .iter()
            .filter(|message| !message.body.is_empty())
            .map(|message| {
                (
                    if message.role == Role::User {
                        "You"
                    } else {
                        "Bonsai"
                    },
                    message.body.as_str(),
                )
            });
        let capacity = messages
            .clone()
            .map(|(label, body)| label.len() + body.len() + 3)
            .sum::<usize>()
            .saturating_sub(2);
        let mut text = String::with_capacity(capacity);
        for (label, body) in messages {
            if !text.is_empty() {
                text.push_str("\n\n");
            }
            text.push_str(label);
            text.push('\n');
            text.push_str(body);
        }
        text
    }

    pub(super) const fn find_open(&self) -> bool {
        self.search.is_open()
    }

    pub(super) const fn focus_find(&mut self) {
        self.search.focus();
    }

    pub(super) fn open_find_with_query(&mut self, query: &str) {
        query.clone_into(&mut self.search.query);
        self.search.focus();
        self.search.query_changed(&self.messages);
    }

    pub(super) fn sync_find_query(&mut self, query: &str) {
        self.search.sync_query(query, &self.messages);
    }

    pub(super) fn close_find(&mut self) {
        self.search.sync_query("", &self.messages);
    }

    pub(super) fn search_bar(&mut self, ui: &mut egui::Ui) -> bool {
        self.search.bar(ui, &self.messages)
    }

    pub(super) fn latest_button(&mut self, ui: &mut egui::Ui, viewport: egui::Rect) {
        let size = Vec2::splat(36.0);
        let rect = egui::Rect::from_center_size(
            egui::pos2(viewport.center().x, viewport.bottom() - 30.0),
            size,
        );
        ui.painter()
            .add(ui.visuals().popup_shadow.as_shape(rect, 18.0));
        let fill = if ui.visuals().dark_mode || super::appearance::is_high_contrast(ui.visuals()) {
            ui.visuals().faint_bg_color
        } else {
            ui.visuals().extreme_bg_color
        };
        let response = ui
            .place(
                rect,
                egui::Button::new(())
                    .min_size(size)
                    .fill(fill)
                    .stroke(ui.visuals().widgets.inactive.bg_stroke)
                    .corner_radius(18),
            )
            .accessible_name("Latest")
            .on_hover_text("Jump to the latest message");
        let icon_color = ui.style().interact(&response).fg_stroke.color;
        super::icons::paint_arrow_down(ui, response.rect, icon_color);
        if response.clicked() {
            self.search.latest = true;
            self.search.target = None;
            ui.ctx().request_repaint();
        }
    }

    pub(super) fn close_find_on_escape(&mut self, ctx: &egui::Context) -> bool {
        self.search.close_on_escape(ctx)
    }

    pub(super) fn speech_text(&self, id: u64) -> Option<String> {
        self.messages
            .iter()
            .find(|message| message.id == id)
            .and_then(Message::speech_body)
    }

    #[cfg(test)]
    pub(super) fn show(
        &mut self,
        ui: &mut egui::Ui,
        width: f32,
        viewport: egui::Rect,
        speaking_message: Option<u64>,
        speech_enabled: bool,
    ) -> Option<u64> {
        match self.show_with_actions(
            ui,
            width,
            viewport,
            speaking_message,
            speech_enabled,
            None,
            None,
        ) {
            Some(TranscriptAction::ReadAloud(id)) => Some(id),
            _ => None,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Transcript presentation borrows speech state, controls and shared image texture cache explicitly."
    )]
    pub(super) fn show_with_actions(
        &mut self,
        ui: &mut egui::Ui,
        width: f32,
        viewport: egui::Rect,
        speaking_message: Option<u64>,
        speech_enabled: bool,
        controls: Option<MessageControls<'_>>,
        mut image_cache: Option<&mut super::image_cache::ImageCache>,
    ) -> Option<TranscriptAction> {
        let mut action = None;
        self.search.refresh(&self.messages);
        let width = width.max(120.0);
        let mut rows = std::mem::take(&mut self.viewport.rows);
        let correction = self.prepare_layout(ui, width, viewport, controls.as_ref(), &mut rows);
        let mut card_style = (**ui.style()).clone();
        card_style.spacing.item_spacing = Vec2::splat(MESSAGE_CONTENT_GAP);
        card_style.spacing.button_padding = egui::vec2(8.0, 4.0);
        card_style.spacing.interact_size.y = MESSAGE_ACTION_SIZE;
        let card_style = Arc::new(card_style);
        let mut presentation_pending = false;
        for (message, row) in self.messages.iter_mut().zip(rows.iter()) {
            let (_, rect) = ui.allocate_space(Vec2::new(width, row.height));
            // Compensate painting and hit testing in this pass too; the scroll
            // adjustment below makes the same correction persistent next frame.
            let rect = rect.translate(egui::vec2(0.0, -correction));
            let target = self
                .search
                .target
                .as_ref()
                .filter(|found| found.message == message.id);
            // egui clears native label selection when its widget disappears.
            // Keep a source-current galley visible during deferred geometry-only
            // reflow; exact Find scrolling still waits for current geometry.
            let retained = message
                .cache
                .as_ref()
                .is_some_and(|cache| cache.body_revision == message.body_revision);
            let visible = ui.is_rect_visible(rect) || target.is_some();
            if visible {
                presentation_pending |=
                    !row.ready || (message.role == Role::Assistant && message.markdown.changed());
            }
            if (row.ready || retained) && visible {
                let (found_rect, message_action) = message.show(
                    ui,
                    rect,
                    &card_style,
                    target.filter(|_| row.ready).map(|found| found.range.start),
                    controls.as_ref(),
                    speaking_message,
                    speech_enabled,
                    image_cache.as_deref_mut(),
                );
                if let Some(message_action) = message_action {
                    action = Some(message_action);
                }
                if let Some(found_rect) = found_rect {
                    ui.scroll_to_rect(found_rect, Some(egui::Align::Center));
                    self.search.target = None;
                }
            }
            ui.add_space((MESSAGE_GAP - ui.spacing().item_spacing.y).max(0.0));
        }
        rows.clear();
        self.viewport.rows = rows;
        self.presentation = Some((ui.ctx().cumulative_frame_nr(), presentation_pending));
        if correction != 0.0 {
            ui.scroll_with_delta_animation(
                egui::vec2(0.0, -correction),
                egui::style::ScrollAnimation::none(),
            );
        }
        if self.search.latest {
            ui.scroll_to_cursor(Some(egui::Align::Max));
            self.search.latest = false;
        }
        action
    }
}

fn append_shared_text(destination: &mut Arc<String>, suffix: &str) {
    if let Some(text) = Arc::get_mut(destination) {
        text.push_str(suffix);
    } else {
        // Allocate space for the suffix up front so detaching a live snapshot
        // copies the existing text once even when the buffer was full.
        let mut text =
            String::with_capacity(destination.capacity().max(destination.len() + suffix.len()));
        text.push_str(destination);
        text.push_str(suffix);
        *destination = Arc::new(text);
    }
}

fn replace_shared_text(destination: &mut Arc<String>, replacement: &str) {
    if let Some(text) = Arc::get_mut(destination) {
        replacement.clone_into(text);
    } else {
        *destination = Arc::new(replacement.to_owned());
    }
}

// Live trimming preserves the trailing two cards. A full-size draft plus a
// response bounded by the client body limit can exceed the ordinary text cap.
const fn saved_text_fits(bytes: usize, messages: usize) -> bool {
    bytes <= MAX_BYTES || (messages <= 2 && bytes <= MAX_TRAILING_BYTES)
}

pub(super) fn valid_attachments(attachments: &[crate::attachment_import::Attachment]) -> bool {
    if attachments.len() > crate::attachment_import::MAX_ATTACHMENTS_PER_MESSAGE {
        return false;
    }
    let mut total_text_bytes = 0_usize;
    let mut total_images = 0_usize;
    for attachment in attachments {
        total_text_bytes = total_text_bytes.saturating_add(attachment.text_bytes());
        total_images = total_images.saturating_add(attachment.image_count());
        if total_text_bytes > crate::attachment_import::MAX_TOTAL_TEXT_ATTACHMENT_BYTES
            || total_images > crate::client::MAX_REQUEST_IMAGES
        {
            return false;
        }
        if let crate::attachment_import::Attachment::Video { frames, .. } = attachment
            && frames.len() > crate::attachment_import::MAX_VIDEO_KEYFRAMES
        {
            return false;
        }
        if let crate::attachment_import::Attachment::CommittedImages { images } = attachment
            && images.is_empty()
        {
            return false;
        }
    }
    true
}

impl Message {
    fn text_bytes(&self) -> usize {
        self.body.len().saturating_add(self.reasoning.len())
    }

    fn speech_body(&self) -> Option<String> {
        if self.role != Role::Assistant || self.pending {
            return None;
        }
        let spoken = super::svg_fence::strip_svg_fences(&self.body);
        let trimmed = spoken.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_owned())
    }

    fn can_speak(&self) -> bool {
        if self.role != Role::Assistant || self.pending {
            return false;
        }
        if let Some((revision, cached)) = self.can_speak_cache.get()
            && revision == self.body_revision
        {
            return cached;
        }
        let result = super::svg_fence::has_spoken_text(&self.body);
        self.can_speak_cache.set(Some((self.body_revision, result)));
        result
    }

    fn speaker(
        &self,
        ui: &mut egui::Ui,
        speaking_message: Option<u64>,
        speech_enabled: bool,
        loading: bool,
        row_hovered: bool,
    ) -> bool {
        let playing = speaking_message == Some(self.id);
        let label = if playing {
            "Stop reading this response"
        } else {
            "Read this response aloud"
        };
        let response = ui
            .add_enabled(
                playing || (speech_enabled && self.can_speak()),
                super::controls::quiet_button(())
                    .min_size(Vec2::splat(MESSAGE_ACTION_SIZE))
                    .selected(playing),
            )
            .accessible_name(label)
            .on_hover_text(if loading && playing {
                "Preparing speech. Select to cancel."
            } else if loading {
                "Preparing speech automatically."
            } else if self.pending && !playing {
                "Available when this response finishes"
            } else {
                label
            })
            .on_hover_cursor(egui::CursorIcon::PointingHand);
        let color = message_controls::action_icon_color(ui, &response, row_hovered, playing);
        let center = response.rect.center();
        if loading {
            super::controls::ThrottledSpinner::new()
                .color(color)
                .paint_at(ui, egui::Rect::from_center_size(center, Vec2::splat(16.0)));
        } else if playing {
            super::icons::paint_stop_square(ui, response.rect, color);
        } else {
            super::icons::paint_speaker(ui, response.rect, color);
        }
        response.clicked()
    }

    #[cfg(test)]
    fn layout(
        &mut self,
        ui: &egui::Ui,
        width: f32,
        matches: &[search::Match],
        highlights: HighlightKey,
        selected: Option<&Range<usize>>,
    ) -> &LayoutCache {
        self.layout_with_style(
            ui,
            LayoutStyleKey::from_ui(ui, width),
            matches,
            highlights,
            selected,
        )
    }

    fn layout_with_style(
        &mut self,
        ui: &egui::Ui,
        style: LayoutStyleKey,
        matches: &[search::Match],
        highlights: HighlightKey,
        selected: Option<&Range<usize>>,
    ) -> &LayoutCache {
        let streaming_visible_prefix = (self.role == Role::Assistant && self.pending)
            .then(|| self.svg_cursor.split(&self.body, self.body_revision))
            .and_then(|(prefix, open)| open.then_some(prefix.len()));
        let parse_source =
            streaming_visible_prefix.map_or(self.body.as_str(), |end| &self.body[..end]);
        let parse_revision =
            (self.body_revision << 1) | u64::from(streaming_visible_prefix.is_some());
        let markdown_changed = self.role == Role::Assistant
            && self.markdown.refresh(
                ui,
                parse_revision,
                self.content_epoch,
                parse_source,
                self.pending,
            );
        let width = style.width;
        let color = style.color;
        let code_background = (self.role == Role::Assistant).then_some(style.code_background);
        let strong_color = (self.role == Role::Assistant).then_some(style.strong_color);
        let assistant_syntax_theme = (self.role == Role::Assistant).then_some((
            style.dark_mode,
            style.high_contrast,
            style.override_text_color,
        ));
        let reasoning_color = style.reasoning_color;
        let pixels_per_point = style.pixels_per_point;
        let text_size = style.text_size;
        let highlight_fill = style.highlight_fill;
        let highlight_color = style.highlight_color;
        let reasoning_visible = self.show_reasoning && !self.reasoning.is_empty();
        // Polonius lets a complete cache hit lend self.cache directly while a
        // partial miss ends the borrow and reclaims reusable galley owners below.
        let (
            body_unchanged,
            reasoning_unchanged,
            underline_unchanged,
            can_reuse_galleys,
            can_reuse_reasoning,
            can_extend_source,
        ) = if let Some(cache) = self.cache.as_ref() {
            let same_geometry = cache.width.to_bits() == width.to_bits()
                && cache.pixels_per_point.to_bits() == pixels_per_point.to_bits()
                && cache.text_size.to_bits() == text_size.to_bits();
            let same_body_style = same_geometry
                && cache.color == color
                && cache.code_background == code_background
                && cache.strong_color == strong_color
                && cache.assistant_syntax_theme == assistant_syntax_theme
                && (matches.is_empty()
                    || (cache.highlight_fill == highlight_fill
                        && cache.highlight_color == highlight_color));
            let can_reuse_galleys = same_body_style && cache.highlights == highlights;
            let body_unchanged = can_reuse_galleys
                && !markdown_changed
                && cache.body_revision == self.body_revision
                && cache.pending == self.pending;
            // Hidden reasoning has no galley. Its streamed bytes and weak
            // color cannot invalidate the visible body or Find geometry;
            // opening it still checks the complete current text below.
            let reasoning_unchanged = !reasoning_visible
                || (same_geometry
                    && cache.reasoning_bytes == self.reasoning.len()
                    && cache.reasoning_color == reasoning_color);
            let can_reuse_reasoning = reasoning_visible
                && same_geometry
                && cache.reasoning_color == reasoning_color
                && !cache.reasoning.is_empty()
                && self.reasoning.len() >= cache.reasoning_bytes
                && cache.reasoning_settled_bytes <= self.reasoning.len()
                && self
                    .reasoning
                    .is_char_boundary(cache.reasoning_settled_bytes);
            let underline_unchanged = body_unchanged && cache.selected.as_ref() == selected;
            if body_unchanged
                && reasoning_unchanged
                && underline_unchanged
                && !cache.reasoning.is_empty() == reasoning_visible
            {
                return cache;
            }
            let can_extend_source = same_body_style
                && matches!(cache.prefix_anchor, Some(RetainedPrefix::Source(prefix))
                    if prefix.matches_highlights(matches, highlights.query_revision));
            (
                body_unchanged,
                reasoning_unchanged,
                underline_unchanged,
                can_reuse_galleys,
                can_reuse_reasoning,
                can_extend_source,
            )
        } else {
            (false, false, false, false, false, false)
        };
        #[cfg(test)]
        {
            self.cache_updates += 1;
        }
        // Move reusable owners on a partial update. A complete cache hit above
        // does not reconstruct the cache or adjust any galley's Arc count.
        let (
            had_selection,
            previous_segments,
            mut segment_ends,
            previous_reasoning,
            prev_reasoning_settled_bytes,
            previous_anchor,
            prev_streaming_chunks,
        ) = self.cache.take().map_or(
            (false, None, Vec::new(), Vec::new(), 0, None, false),
            |cache| {
                (
                    cache.selected.is_some(),
                    Some(cache.segments),
                    cache.segment_ends,
                    cache.reasoning,
                    cache.reasoning_settled_bytes,
                    cache.prefix_anchor,
                    cache.streaming_chunks,
                )
            },
        );
        let streaming_chunks = self.pending && self.body_revision > 0;
        let underline_was_same = previous_anchor.is_some() && underline_unchanged;
        let (mut segments, prefix_anchor, prefix_reused) =
            if body_unchanged && let Some(segments) = previous_segments {
                (segments, previous_anchor, 0_usize)
            } else {
                #[cfg(test)]
                {
                    self.body_layouts += 1;
                }
                self.layout_body(
                    ui,
                    width,
                    text_size,
                    matches,
                    highlights.query_revision,
                    streaming_visible_prefix,
                    streaming_chunks,
                    can_reuse_galleys,
                    previous_segments,
                    previous_anchor.filter(|anchor| {
                        prev_streaming_chunks
                            && match anchor {
                                RetainedPrefix::Markdown(_) => can_reuse_galleys,
                                RetainedPrefix::Source(_) => can_extend_source,
                            }
                    }),
                )
            };
        if !body_unchanged {
            update_segment_ends(&mut segment_ends, &segments, prefix_reused);
        }
        if !underline_unchanged || !body_unchanged {
            if let Some(selected) = selected {
                #[cfg(test)]
                {
                    self.underline_layouts += 1;
                }
                let start_index = if underline_was_same { prefix_reused } else { 0 };
                let first_active_segment = first_offset_segment(&segments, selected.start);
                for (index, segment) in segments.iter_mut().enumerate().skip(start_index) {
                    let active_here = index >= first_active_segment;
                    if let Some(text) = segment.text_cache_mut() {
                        let mapped = text.source_map.range(selected.clone());
                        text.underline = if active_here || !mapped.is_empty() {
                            active_underline(
                                &text.body.job.text,
                                &text.body,
                                &mapped,
                                pixels_per_point,
                            )
                        } else {
                            Vec::new()
                        };
                    }
                }
            } else if had_selection {
                for segment in &mut segments {
                    if let Some(text) = segment.text_cache_mut() {
                        text.underline.clear();
                    }
                }
            }
        }
        let (reasoning, reasoning_settled_bytes) = if !reasoning_visible {
            (Vec::new(), 0)
        } else if reasoning_unchanged && !previous_reasoning.is_empty() {
            (previous_reasoning, prev_reasoning_settled_bytes)
        } else {
            let reuse_settled =
                can_reuse_reasoning.then_some((previous_reasoning, prev_reasoning_settled_bytes));
            self.layout_reasoning(ui, width, text_size, reasoning_color, reuse_settled)
        };
        self.cache.insert(LayoutCache {
            width,
            pixels_per_point,
            text_size,
            color,
            code_background,
            strong_color,
            assistant_syntax_theme,
            reasoning_color,
            body_revision: self.body_revision,
            pending: self.pending,
            streaming_chunks,
            highlights,
            selected: selected.cloned(),
            highlight_fill,
            highlight_color,
            reasoning_bytes: self.reasoning.len(),
            reasoning_settled_bytes,
            segments,
            segment_ends,
            prefix_anchor,
            reasoning,
        })
    }

    fn layout_reasoning(
        &mut self,
        ui: &egui::Ui,
        width: f32,
        text_size: f32,
        reasoning_color: Color32,
        reuse_settled: Option<(Vec<Arc<egui::Galley>>, usize)>,
    ) -> (Vec<Arc<egui::Galley>>, usize) {
        let (mut galleys, start) = match reuse_settled {
            Some((mut settled, settled_bytes)) => {
                settled.pop();
                (settled, settled_bytes)
            }
            None => (Vec::new(), 0),
        };
        let (ranges, settled_bytes) = reasoning_paragraph_ranges(&self.reasoning, start);
        let font_id = FontId::proportional(text_size * 0.875);
        let reasoning = &self.reasoning;
        #[cfg(test)]
        let shaped_count = ranges.len();
        ui.fonts_mut(|fonts| {
            for (chunk_start, chunk_end) in ranges {
                galleys.push(fonts.layout(
                    reasoning[chunk_start..chunk_end].to_owned(),
                    font_id.clone(),
                    reasoning_color,
                    width,
                ));
            }
        });
        #[cfg(test)]
        {
            self.reasoning_galleys_shaped += shaped_count;
        }
        (galleys, settled_bytes)
    }

    fn layout_current(
        &self,
        style: LayoutStyleKey,
        highlights: HighlightKey,
        selected: Option<&Range<usize>>,
    ) -> bool {
        let visible_reasoning = self.show_reasoning && !self.reasoning.is_empty();
        self.cache.as_ref().is_some_and(|cache| {
            cache.width.to_bits() == style.width.to_bits()
                && cache.pixels_per_point.to_bits() == style.pixels_per_point.to_bits()
                && cache.text_size.to_bits() == style.text_size.to_bits()
                && cache.body_revision == self.body_revision
                && cache.pending == self.pending
                && (self.role != Role::Assistant || !self.markdown.changed())
                && cache.color == style.color
                && cache.code_background
                    == (self.role == Role::Assistant).then_some(style.code_background)
                && cache.strong_color
                    == (self.role == Role::Assistant).then_some(style.strong_color)
                && cache.assistant_syntax_theme
                    == (self.role == Role::Assistant).then_some((
                        style.dark_mode,
                        style.high_contrast,
                        style.override_text_color,
                    ))
                && cache.highlights == highlights
                && (highlights.count == 0
                    || (cache.highlight_fill == style.highlight_fill
                        && cache.highlight_color == style.highlight_color))
                && cache.selected.as_ref() == selected
                && !cache.reasoning.is_empty() == visible_reasoning
                && (!visible_reasoning
                    || (cache.reasoning_bytes == self.reasoning.len()
                        && cache.reasoning_color == style.reasoning_color))
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Body layout threads streaming prefix anchor, reusable segments and Find matches."
    )]
    fn layout_body(
        &mut self,
        ui: &egui::Ui,
        width: f32,
        text_size: f32,
        matches: &[search::Match],
        query_revision: u64,
        streaming_visible_prefix: Option<usize>,
        streaming_chunks: bool,
        can_reuse_galleys: bool,
        mut previous_segments: Option<Vec<CachedSegment>>,
        previous_anchor: Option<RetainedPrefix>,
    ) -> (Vec<CachedSegment>, Option<RetainedPrefix>, usize) {
        #[cfg(test)]
        self.highlight_range_visits
            .set(self.highlight_range_visits.get() + matches.len());
        let parse_slice =
            streaming_visible_prefix.map_or(self.body.as_str(), |end| &self.body[..end]);
        let parsed = self.markdown.parsed_for(self.content_epoch, parse_slice);

        if streaming_chunks && parsed.is_none() && streaming_visible_prefix.is_none() {
            // A replacement clears the cache. With the same layout style, the
            // earlier blocks of this append-only source still own their galleys.
            let prefix = match previous_anchor {
                Some(RetainedPrefix::Source(prefix)) => prefix,
                _ => formatting::SourcePrefix::default(),
            };
            let (tail_segments, next_prefix) = formatting::layout_source_tail(
                &self.body,
                prefix,
                width,
                text_size,
                ui.visuals(),
                matches,
                query_revision,
            );
            let mut cached = previous_segments
                .filter(|_| prefix.segments > 0 || can_reuse_galleys)
                .unwrap_or_default();
            let old_tail = if prefix.segments == 0 {
                std::mem::take(&mut cached)
            } else {
                cached.split_off(prefix.segments)
            };
            self.append_cached_segments(
                ui,
                width,
                tail_segments,
                false,
                formatting::LayoutPrefix::default(),
                Some(&old_tail),
                &mut cached,
            );
            return (
                cached,
                Some(RetainedPrefix::Source(next_prefix)),
                prefix.segments,
            );
        }

        let previous_markdown = match previous_anchor {
            Some(RetainedPrefix::Markdown(anchor)) => Some(anchor),
            _ => None,
        };
        if streaming_chunks
            && can_reuse_galleys
            && let Some(anchor) = previous_markdown.as_ref()
            && let Some((doc, _)) = parsed
            && Arc::ptr_eq(&anchor.doc, doc)
            && previous_segments
                .as_ref()
                .is_some_and(|prevs| prevs.len() >= anchor.prefix_segments)
            && let Some((tail_segments, show_generating)) = formatting::layout_document_tail(
                &self.body,
                width,
                text_size,
                ui.visuals(),
                matches,
                anchor,
                streaming_visible_prefix,
            )
            && let Some(mut cached) = previous_segments.take()
        {
            let old_tail = cached.split_off(anchor.prefix_segments);
            let prefix_reused = cached.len();
            self.append_cached_segments(
                ui,
                width,
                tail_segments,
                show_generating,
                formatting::LayoutPrefix {
                    segments: anchor.prefix_segments,
                    images: anchor.prefix_images,
                    code_blocks: anchor.prefix_code_blocks,
                    block_quotes: anchor.prefix_block_quotes,
                },
                Some(&old_tail),
                &mut cached,
            );
            return (
                cached,
                previous_markdown.map(RetainedPrefix::Markdown),
                prefix_reused,
            );
        }

        let prevs = previous_segments.as_deref().filter(|_| can_reuse_galleys);
        let layout = formatting::layout_document(
            &self.body,
            self.role == Role::Assistant,
            width,
            text_size,
            ui.visuals(),
            matches,
            parsed,
            streaming_visible_prefix,
            streaming_chunks,
            prevs,
            previous_markdown,
        );
        let retained = layout.retained;
        let (mut cached, previous_tail) = match previous_segments.filter(|_| can_reuse_galleys) {
            Some(mut cached) if retained.segments > 0 => {
                let tail = cached.split_off(retained.segments);
                (cached, Some(tail))
            }
            previous_tail => (
                Vec::with_capacity(layout.tail.len() + usize::from(layout.generating)),
                previous_tail,
            ),
        };
        self.append_cached_segments(
            ui,
            width,
            layout.tail,
            layout.generating,
            retained,
            previous_tail.as_deref(),
            &mut cached,
        );
        (
            cached,
            layout.anchor.map(RetainedPrefix::Markdown),
            retained.segments,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Appending laid-out segments matches reusable tail galleys and card indices."
    )]
    fn append_cached_segments(
        &mut self,
        ui: &egui::Ui,
        width: f32,
        body_segments: Vec<formatting::BodySegment>,
        show_generating: bool,
        prefix_counts: formatting::LayoutPrefix,
        previous_segments: Option<&[CachedSegment]>,
        cached: &mut Vec<CachedSegment>,
    ) {
        let mut image_index = prefix_counts.images;
        let mut code_block_index = prefix_counts.code_blocks;
        let mut block_quote_index = prefix_counts.block_quotes;
        let mut prev_cursor = 0_usize;
        for segment in body_segments {
            match segment {
                formatting::BodySegment::ReusedText(reused) => {
                    if let Some(prevs) = previous_segments {
                        while let Some(prev) = prevs.get(prev_cursor) {
                            prev_cursor += 1;
                            if let CachedSegment::Text(candidate) = prev
                                && Arc::ptr_eq(&candidate.body, &reused.body)
                            {
                                break;
                            }
                        }
                    }
                    cached.push(CachedSegment::Text(reused));
                }
                formatting::BodySegment::Text(layout) => {
                    let reused = previous_segments.and_then(|prevs| {
                        prevs[prev_cursor..]
                            .iter()
                            .enumerate()
                            .find_map(|(offset, seg)| {
                                let CachedSegment::Text(prev) = seg else {
                                    return None;
                                };
                                (prev.body.job.text == layout.job.text
                                    && sections_match(
                                        &prev.body.job.sections,
                                        &layout.job.sections,
                                    ))
                                .then_some((prev_cursor + offset + 1, prev))
                            })
                    });
                    let (body, code_panels) = if let Some((next_cursor, prev)) = reused {
                        prev_cursor = next_cursor;
                        (Arc::clone(&prev.body), Arc::clone(&prev.code_panels))
                    } else {
                        #[cfg(test)]
                        {
                            self.shaped_galleys += 1;
                        }
                        let body = ui.fonts_mut(|fonts| fonts.layout_job(layout.job));
                        let code_panels = formatting::code_panels(&body);
                        (body, code_panels)
                    };
                    cached.push(CachedSegment::Text(TextSegmentCache {
                        equations: formatting::math::place(&body, &layout.source_map),
                        body,
                        code_panels,
                        source_map: layout.source_map,
                        underline: Vec::new(),
                        chunk_digest: layout.chunk_digest,
                    }));
                }
                formatting::BodySegment::ReusedCodeBlock { language, text } => {
                    if let Some(prevs) = previous_segments {
                        while let Some(prev) = prevs.get(prev_cursor) {
                            prev_cursor += 1;
                            if let CachedSegment::CodeBlock {
                                text: candidate, ..
                            } = prev
                                && Arc::ptr_eq(&candidate.body, &text.body)
                            {
                                break;
                            }
                        }
                    }
                    cached.push(CachedSegment::CodeBlock {
                        language,
                        text,
                        index: code_block_index,
                    });
                    code_block_index += 1;
                }
                formatting::BodySegment::CodeBlock { language, layout } => {
                    let reused = previous_segments.and_then(|prevs| {
                        prevs[prev_cursor..]
                            .iter()
                            .enumerate()
                            .find_map(|(offset, seg)| {
                                let CachedSegment::CodeBlock {
                                    language: prev_lang,
                                    text: prev,
                                    ..
                                } = seg
                                else {
                                    return None;
                                };
                                (prev_lang == &language
                                    && prev.body.job.text == layout.job.text
                                    && sections_match(
                                        &prev.body.job.sections,
                                        &layout.job.sections,
                                    ))
                                .then_some((prev_cursor + offset + 1, prev))
                            })
                    });
                    let body = if let Some((next_cursor, prev)) = reused {
                        prev_cursor = next_cursor;
                        Arc::clone(&prev.body)
                    } else {
                        #[cfg(test)]
                        {
                            self.shaped_galleys += 1;
                        }
                        ui.fonts_mut(|fonts| fonts.layout_job(layout.job))
                    };
                    cached.push(CachedSegment::CodeBlock {
                        language,
                        text: TextSegmentCache {
                            body,
                            equations: Arc::default(),
                            code_panels: Arc::default(),
                            source_map: layout.source_map,
                            underline: Vec::new(),
                            chunk_digest: layout.chunk_digest,
                        },
                        index: code_block_index,
                    });
                    code_block_index += 1;
                }
                formatting::BodySegment::ReusedBlockQuote(text) => {
                    if let Some(prevs) = previous_segments {
                        while let Some(prev) = prevs.get(prev_cursor) {
                            prev_cursor += 1;
                            if let CachedSegment::BlockQuote {
                                text: candidate, ..
                            } = prev
                                && Arc::ptr_eq(&candidate.body, &text.body)
                            {
                                break;
                            }
                        }
                    }
                    cached.push(CachedSegment::BlockQuote {
                        text,
                        index: block_quote_index,
                    });
                    block_quote_index += 1;
                }
                formatting::BodySegment::BlockQuote(layout) => {
                    let reused = previous_segments.and_then(|prevs| {
                        prevs[prev_cursor..]
                            .iter()
                            .enumerate()
                            .find_map(|(offset, seg)| {
                                let CachedSegment::BlockQuote { text: prev, .. } = seg else {
                                    return None;
                                };
                                (prev.body.job.text == layout.job.text
                                    && sections_match(
                                        &prev.body.job.sections,
                                        &layout.job.sections,
                                    ))
                                .then_some((prev_cursor + offset + 1, prev))
                            })
                    });
                    let (body, code_panels) = if let Some((next_cursor, prev)) = reused {
                        prev_cursor = next_cursor;
                        (Arc::clone(&prev.body), Arc::clone(&prev.code_panels))
                    } else {
                        #[cfg(test)]
                        {
                            self.shaped_galleys += 1;
                        }
                        let body = ui.fonts_mut(|fonts| fonts.layout_job(layout.job));
                        let code_panels = formatting::code_panels(&body);
                        (body, code_panels)
                    };
                    cached.push(CachedSegment::BlockQuote {
                        text: TextSegmentCache {
                            equations: formatting::math::place(&body, &layout.source_map),
                            body,
                            code_panels,
                            source_map: layout.source_map,
                            underline: Vec::new(),
                            chunk_digest: layout.chunk_digest,
                        },
                        index: block_quote_index,
                    });
                    block_quote_index += 1;
                }
                formatting::BodySegment::Image {
                    svg,
                    intrinsic_size,
                } => {
                    if let Some(prevs) = previous_segments
                        && matches!(prevs.get(prev_cursor), Some(CachedSegment::Image { .. }))
                    {
                        prev_cursor += 1;
                    }
                    let (preview_size, card_size) = image_card_layout(width, intrinsic_size);
                    cached.push(CachedSegment::Image {
                        svg,
                        intrinsic_size,
                        preview_size,
                        card_size,
                        index: image_index,
                    });
                    image_index += 1;
                }
            }
        }
        if show_generating {
            cached.push(CachedSegment::GeneratingImage {
                card_size: generating_card_size(width),
            });
        }
    }

    fn estimated_unmeasured_height(&self) -> f32 {
        let base = 2.0_f32.mul_add(MESSAGE_INSET.y, MESSAGE_ACTION_SIZE) + MESSAGE_CONTENT_GAP;
        let body_lines = if self.body.is_empty() {
            1_u16
        } else {
            u16::try_from(self.body.len().div_ceil(72))
                .unwrap_or(u16::MAX)
                .min(400)
        };
        let body_h = (f32::from(body_lines) * 22.0).max(20.0);
        let attachments_h = if self.attachments.is_empty() {
            0.0
        } else {
            MESSAGE_CONTENT_GAP + attachments_height(640.0, &self.attachments)
        };
        let reasoning_h = if self.reasoning.is_empty() {
            0.0
        } else {
            MESSAGE_CONTENT_GAP + MESSAGE_ACTION_SIZE
        };
        base + body_h + attachments_h + reasoning_h
    }

    pub(super) fn height(&self) -> f32 {
        let Some(cache) = &self.cache else {
            return self
                .measured_height
                .unwrap_or_else(|| self.estimated_unmeasured_height());
        };
        let has_body_or_pending = !self.body.is_empty() || self.pending;
        let body_height = if !has_body_or_pending && !self.attachments.is_empty() {
            0.0
        } else {
            cache.body_height()
        };
        let attachments_h = attachments_height(cache.width, &self.attachments);
        let content_height = if attachments_h > 0.0 && body_height > 0.0 {
            body_height + MESSAGE_CONTENT_GAP + attachments_h
        } else if attachments_h > 0.0 {
            attachments_h
        } else {
            body_height
        };
        // One shared header holds identity and actions for either role. Speech
        // never reserves a separate row, including while it is unavailable.
        let mut height = 2.0_f32.mul_add(MESSAGE_INSET.y, MESSAGE_ACTION_SIZE)
            + MESSAGE_CONTENT_GAP
            + content_height;
        if !self.body.is_empty() && self.markdown.failed() {
            height += MESSAGE_CONTENT_GAP + 60.0;
        }
        if !self.reasoning.is_empty() {
            height += MESSAGE_CONTENT_GAP + MESSAGE_ACTION_SIZE;
            if self.show_reasoning {
                for reasoning in &cache.reasoning {
                    height += reasoning.size().y + MESSAGE_CONTENT_GAP;
                }
            }
        }
        height
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Message presentation needs row rect, shared card style, Find target, action controls, speech state and optional image cache."
    )]
    fn show(
        &mut self,
        ui: &mut egui::Ui,
        rect: egui::Rect,
        card_style: &Arc<egui::Style>,
        target: Option<usize>,
        controls: Option<&MessageControls<'_>>,
        speaking_message: Option<u64>,
        speech_enabled: bool,
        mut image_cache: Option<&mut super::image_cache::ImageCache>,
    ) -> (Option<egui::Rect>, Option<TranscriptAction>) {
        let mut found_rect = None;
        let row_hovered = ui.rect_contains_pointer(rect);
        let high_contrast = super::appearance::is_high_contrast(ui.visuals());
        if self.role == Role::User {
            let stroke = if high_contrast {
                ui.visuals().widgets.noninteractive.bg_stroke
            } else {
                egui::Stroke::NONE
            };
            ui.painter().rect(
                rect,
                18.0,
                ui.visuals().faint_bg_color,
                stroke,
                egui::StrokeKind::Inside,
            );
        } else if high_contrast {
            ui.painter().rect(
                rect,
                14.0,
                ui.visuals().extreme_bg_color,
                ui.visuals().widgets.noninteractive.bg_stroke,
                egui::StrokeKind::Inside,
            );
        }
        let mut child = ui.new_child(
            egui::UiBuilder::new()
                .id_salt(("message", self.id))
                .max_rect(rect.shrink2(MESSAGE_INSET))
                .layout(egui::Layout::top_down(egui::Align::Min))
                .style(Arc::clone(card_style)),
        );
        child.set_clip_rect(rect.intersect(ui.clip_rect()));
        let mut action = self.header(
            &mut child,
            controls,
            speaking_message,
            speech_enabled,
            row_hovered,
        );
        let export_busy = controls.is_some_and(|c| c.export_busy);
        if let Some(cache) = &self.cache {
            if self.body.is_empty() && self.pending {
                child.label(RichText::new("Responding…").weak().italics());
            } else if !self.body.is_empty() {
                let target_segment =
                    target.map(|offset| (first_offset_segment(&cache.segments, offset), offset));
                for (seg_index, segment) in cache.segments.iter().enumerate() {
                    let target_here = target_segment
                        .filter(|(first, _)| seg_index >= *first)
                        .map(|(_, offset)| offset);
                    match segment {
                        CachedSegment::Text(text) => {
                            if let Some(rect) = render_text_segment(
                                &mut child,
                                text,
                                cache.highlight_color,
                                target_here,
                            ) {
                                found_rect = Some(rect);
                            }
                        }
                        CachedSegment::CodeBlock {
                            language,
                            text,
                            index,
                        } => {
                            if let Some(rect) = render_code_block_segment(
                                &mut child,
                                self.id,
                                self.body_revision,
                                *index,
                                cache.width,
                                segment.height(),
                                language,
                                text,
                                cache.highlight_color,
                                target_here,
                            ) {
                                found_rect = Some(rect);
                            }
                        }
                        CachedSegment::BlockQuote { text, index } => {
                            if let Some(rect) = render_block_quote_segment(
                                &mut child,
                                self.id,
                                self.body_revision,
                                *index,
                                cache.width,
                                segment.height(),
                                text,
                                cache.highlight_color,
                                target_here,
                            ) {
                                found_rect = Some(rect);
                            }
                        }
                        CachedSegment::Image { .. } => {
                            if let Some(card_action) = render_image_card(
                                &mut child,
                                self.id,
                                segment,
                                image_cache.as_deref_mut(),
                                export_busy,
                            ) {
                                action = Some(card_action);
                            }
                        }
                        CachedSegment::GeneratingImage { card_size } => {
                            render_generating_card(&mut child, *card_size);
                        }
                    }
                }
                if self.markdown.failed() {
                    let message = if self.markdown.cleanup_failed() {
                        "Formatting stopped; showing source. Restart the app."
                    } else {
                        "Formatting unavailable; showing source."
                    };
                    child.label(RichText::new(message).small().weak());
                }
            }
            if !self.attachments.is_empty()
                && let Some(inspect) = render_attachments_grid(
                    &mut child,
                    self.id,
                    cache.width,
                    &self.attachments,
                    image_cache.as_deref_mut(),
                )
            {
                action = Some(inspect);
            }
            if !self.reasoning.is_empty() {
                let label = if self.show_reasoning {
                    "Hide thinking"
                } else {
                    "Show thinking"
                };
                let expanded = self.show_reasoning;
                let chevron = egui::Atom::paint(Vec2::splat(10.0), move |ui, args| {
                    super::controls::paint_chevron(
                        ui,
                        args.rect,
                        args.fallback_text_color,
                        expanded,
                    );
                });
                let toggle_response = child
                    .horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        let toggle = ui
                            .scope(|ui| {
                                ui.spacing_mut().button_padding = egui::vec2(6.0, 4.0);
                                ui.add(
                                    super::controls::quiet_button((chevron, label))
                                        .gap(6.0)
                                        .min_size(egui::vec2(0.0, MESSAGE_ACTION_SIZE)),
                                )
                            })
                            .inner;
                        let copy_id = ui.make_persistent_id(("reasoning-copy", self.id));
                        super::controls::CopyButton::new("Copy thinking", copy_id)
                            .source(egui::Id::unique((
                                "reasoning-copy-src",
                                self.id,
                                self.reasoning.len(),
                            )))
                            .quiet(true)
                            .icon_only(true)
                            .min_size(egui::Vec2::splat(MESSAGE_ACTION_SIZE))
                            .corner_radius(8)
                            .tooltip("Copy thinking")
                            .show(ui, || self.reasoning.as_str().to_owned());
                        toggle
                    })
                    .inner;
                if toggle_response
                    .accessible_name(label)
                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                    .clicked()
                {
                    self.show_reasoning = !self.show_reasoning;
                    child.ctx().request_repaint();
                }
                if self.show_reasoning && !cache.reasoning.is_empty() {
                    let top = child.next_widget_position().y;
                    for reasoning in &cache.reasoning {
                        child.add(egui::Label::new(Arc::clone(reasoning)).selectable(true));
                    }
                    let bottom = child.min_rect().bottom();
                    if bottom > top + 2.0 {
                        let rail = egui::Rect::from_min_max(
                            egui::pos2(rect.left() + 8.0, top + 2.0),
                            egui::pos2(rect.left() + 10.0, bottom - 2.0),
                        );
                        child.painter().rect_filled(
                            rail,
                            1.0,
                            ui.visuals().widgets.noninteractive.bg_stroke.color,
                        );
                    }
                }
            }
        }
        if let Some(controls) = controls
            && let Some(retry) = self.retry_controls(&mut child, controls)
        {
            action = Some(TranscriptAction::Message(retry));
        }
        (found_rect, action)
    }
}

fn image_card_layout(width: f32, intrinsic: Vec2) -> (Vec2, Vec2) {
    let card_max_w = width.clamp(120.0, 560.0);
    let max_preview_w = (card_max_w - 16.0).max(96.0);
    let max_preview_h = 380.0_f32;
    let iw = intrinsic.x.max(1.0);
    let ih = intrinsic.y.max(1.0);
    let scale = (max_preview_w / iw).min(max_preview_h / ih);
    let preview_w = (iw * scale).clamp(96.0, max_preview_w).round();
    let preview_h = (ih * scale).clamp(72.0, max_preview_h).round();
    let card_w = (preview_w + 16.0).min(card_max_w);
    let card_h = 8.0 + preview_h + MESSAGE_CONTENT_GAP + MESSAGE_ACTION_SIZE + 8.0;
    (egui::vec2(preview_w, preview_h), egui::vec2(card_w, card_h))
}

fn generating_card_size(width: f32) -> Vec2 {
    egui::vec2(width.clamp(160.0, 560.0), GENERATING_IMAGE_HEIGHT)
}

fn attachment_grid_dims(width: f32, count: usize) -> (usize, usize) {
    if count == 0 {
        return (1, 0);
    }
    let cols = if width >= 420.0 { count.min(2) } else { 1 }.max(1);
    let rows = count.div_ceil(cols);
    (cols, rows)
}

fn attachments_height(width: f32, attachments: &[crate::attachment_import::Attachment]) -> f32 {
    if attachments.is_empty() {
        return 0.0;
    }
    let (_, rows) = attachment_grid_dims(width, attachments.len());
    let rows_f = f32::from(u16::try_from(rows).unwrap_or(u16::MAX));
    let gaps_f = f32::from(u16::try_from(rows.saturating_sub(1)).unwrap_or(u16::MAX));
    rows_f * ATTACHMENT_CARD_HEIGHT + gaps_f * ATTACHMENT_CARD_GAP
}

fn render_attachments_grid(
    ui: &mut egui::Ui,
    message_id: u64,
    width: f32,
    attachments: &[crate::attachment_import::Attachment],
    mut image_cache: Option<&mut super::image_cache::ImageCache>,
) -> Option<TranscriptAction> {
    let height = attachments_height(width, attachments);
    let (_, grid_rect) = ui.allocate_space(egui::vec2(width.max(1.0), height));
    let (cols, _) = attachment_grid_dims(width, attachments.len());
    let cols_f = f32::from(u16::try_from(cols).unwrap_or(1));
    let gaps_f = f32::from(u16::try_from(cols.saturating_sub(1)).unwrap_or(0));
    let card_width = ((grid_rect.width() - gaps_f * ATTACHMENT_CARD_GAP) / cols_f).max(64.0);
    let (extreme_bg, bg_stroke, faint_bg, weak_text) = {
        let visuals = ui.visuals();
        (
            visuals.extreme_bg_color,
            visuals.widgets.noninteractive.bg_stroke,
            visuals.faint_bg_color,
            visuals.weak_text_color(),
        )
    };
    let mut action = None;

    for (index, attachment) in attachments.iter().enumerate() {
        let col = index % cols;
        let row = index / cols;
        let col_f = f32::from(u16::try_from(col).unwrap_or(0));
        let row_f = f32::from(u16::try_from(row).unwrap_or(0));
        let card_min = grid_rect.min
            + egui::vec2(
                col_f * (card_width + ATTACHMENT_CARD_GAP),
                row_f * (ATTACHMENT_CARD_HEIGHT + ATTACHMENT_CARD_GAP),
            );
        let card_rect =
            egui::Rect::from_min_size(card_min, egui::vec2(card_width, ATTACHMENT_CARD_HEIGHT));
        ui.painter().rect(
            card_rect,
            8.0,
            extreme_bg,
            bg_stroke,
            egui::StrokeKind::Inside,
        );

        let thumb_rect =
            egui::Rect::from_min_size(card_rect.min + egui::vec2(8.0, 8.0), egui::vec2(40.0, 40.0));
        ui.painter().rect(
            thumb_rect,
            6.0,
            faint_bg,
            bg_stroke,
            egui::StrokeKind::Inside,
        );
        if let Some(png) = attachment.thumbnail_png()
            && let Some(cache) = image_cache.as_deref_mut()
            && let Some(tex) = cache.png_texture(ui.ctx(), png)
        {
            paint_fitted_texture(ui, thumb_rect, &tex);
        } else {
            let icon_rect = thumb_rect.shrink(10.0);
            if attachment.is_media() {
                super::icons::paint_media_frame(ui, icon_rect, weak_text);
            } else {
                super::icons::paint_file_doc(ui, icon_rect, weak_text);
            }
        }

        let text_rect = egui::Rect::from_min_max(
            egui::pos2(thumb_rect.max.x + 8.0, card_rect.min.y + 8.0),
            egui::pos2(
                (card_rect.max.x - 8.0).max(thumb_rect.max.x + 12.0),
                card_rect.max.y - 6.0,
            ),
        );
        let mut text_ui = ui.new_child(
            egui::UiBuilder::new()
                .id_salt(("transcript-attachment-meta", message_id, index))
                .max_rect(text_rect)
                .layout(egui::Layout::top_down(egui::Align::Min)),
        );
        text_ui.set_clip_rect(text_rect.intersect(ui.clip_rect()));
        text_ui.label(super::controls::strong_text(
            &text_ui,
            super::attachments::truncate_name(attachment.name(), 28),
            12.0,
        ));
        text_ui.label(
            RichText::new(super::attachments::attachment_summary(attachment))
                .small()
                .weak(),
        );

        if attachment.is_media() {
            let card_id = ui.make_persistent_id(("transcript-attachment-open", message_id, index));
            let response = ui.interact(card_rect, card_id, egui::Sense::click());
            response.widget_info(|| {
                egui::WidgetInfo::labeled(
                    egui::Role::Button,
                    true,
                    format!("Inspect {}", attachment.name()),
                )
            });
            let response = response
                .on_hover_cursor(egui::CursorIcon::ZoomIn)
                .on_hover_text("Click to inspect attachment");
            if response.clicked() {
                action = Some(TranscriptAction::InspectAttachment { message_id, index });
            }
        }
    }
    action
}

fn render_text_segment(
    ui: &mut egui::Ui,
    text: &TextSegmentCache,
    highlight_color: Color32,
    target: Option<usize>,
) -> Option<egui::Rect> {
    let clip_rect = ui.clip_rect();
    let response = if text.code_panels.is_empty() {
        ui.add(egui::Label::new(Arc::clone(&text.body)).selectable(true))
    } else {
        // Reserve the paint slot before selectable text, so code surfaces
        // remain behind glyphs, selection and Find highlights.
        let code_surface = ui.painter().add(egui::Shape::Noop);
        let response = ui.add(egui::Label::new(Arc::clone(&text.body)).selectable(true));
        let offset = response.rect.min.to_vec2();
        let code_bg = ui.visuals().code.bg_color;
        let code_stroke = if super::appearance::is_high_contrast(ui.visuals()) {
            ui.visuals().widgets.noninteractive.bg_stroke
        } else {
            egui::Stroke::new(
                1.0,
                ui.visuals()
                    .widgets
                    .noninteractive
                    .bg_stroke
                    .color
                    .gamma_multiply(0.5),
            )
        };
        ui.painter().set(
            code_surface,
            egui::Shape::Vec(
                text.code_panels
                    .iter()
                    .filter_map(|panel| {
                        let rect = panel.translate(offset).expand2(egui::vec2(6.0, 3.0));
                        clip_rect.intersects(rect).then(|| {
                            egui::Shape::Rect(egui::epaint::RectShape::new(
                                rect,
                                10.0,
                                code_bg,
                                code_stroke,
                                egui::StrokeKind::Inside,
                            ))
                        })
                    })
                    .collect(),
            ),
        );
        response
    };
    let offset = response.rect.min.to_vec2();
    formatting::math::paint(ui, &response, &text.equations);
    for line in &text.underline {
        let p0 = line[0] + offset;
        let p1 = line[1] + offset;
        let min_y = p0.y.min(p1.y) - 2.0;
        let max_y = p0.y.max(p1.y) + 2.0;
        if max_y >= clip_rect.min.y && min_y <= clip_rect.max.y {
            ui.painter()
                .line_segment([p0, p1], egui::Stroke::new(2.0, highlight_color));
        }
    }
    target.map(|offset| {
        let display = text.source_map.offset(offset);
        let characters = text.body.job.text.get(..display).map_or_else(
            || text.body.job.text.chars().count(),
            |prefix| prefix.chars().count(),
        );
        text.body
            .pos_from_cursor(egui::text::CCursor::new(characters))
            .translate(response.rect.min.to_vec2())
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "Code block card rendering owns message/segment identity, measured height, language label, and Find target."
)]
fn render_code_block_segment(
    ui: &mut egui::Ui,
    message_id: u64,
    body_revision: u64,
    index: usize,
    width: f32,
    card_height: f32,
    language: &str,
    text: &TextSegmentCache,
    highlight_color: Color32,
    target: Option<usize>,
) -> Option<egui::Rect> {
    let (_, card_rect) = ui.allocate_space(Vec2::new(width.max(1.0), card_height));
    let visuals = ui.visuals();
    let high_contrast = super::appearance::is_high_contrast(visuals);
    let code_bg = visuals.code.bg_color;
    let border_color = visuals.widgets.noninteractive.bg_stroke.color;
    let code_stroke = if high_contrast {
        visuals.widgets.noninteractive.bg_stroke
    } else {
        egui::Stroke::new(1.0, border_color.gamma_multiply(0.65))
    };
    let dark_mode = visuals.dark_mode;
    let weak_color = visuals.weak_text_color();

    ui.painter().rect(
        card_rect,
        10.0,
        code_bg,
        code_stroke,
        egui::StrokeKind::Inside,
    );

    let header_rect = egui::Rect::from_min_max(
        card_rect.min,
        egui::pos2(
            card_rect.max.x,
            (card_rect.min.y + formatting::CODE_BLOCK_HEADER_HEIGHT).min(card_rect.max.y),
        ),
    );
    if !high_contrast {
        let header_tint = if dark_mode {
            Color32::from_white_alpha(8)
        } else {
            Color32::from_black_alpha(7)
        };
        ui.painter().rect_filled(
            header_rect.shrink(1.0),
            egui::CornerRadius {
                nw: 9,
                ne: 9,
                sw: 0,
                se: 0,
            },
            header_tint,
        );
    }
    ui.painter().line_segment(
        [
            egui::pos2(card_rect.min.x + 1.0, header_rect.max.y),
            egui::pos2(card_rect.max.x - 1.0, header_rect.max.y),
        ],
        egui::Stroke::new(
            1.0,
            if high_contrast {
                border_color
            } else {
                border_color.gamma_multiply(0.5)
            },
        ),
    );

    let header_inner = header_rect.shrink2(egui::vec2(12.0, 2.0));
    let mut header_ui = ui.new_child(
        egui::UiBuilder::new()
            .id_salt(("code-block-header", message_id, index))
            .max_rect(header_inner)
            .layout(egui::Layout::left_to_right(egui::Align::Center)),
    );
    header_ui.set_clip_rect(header_inner.intersect(ui.clip_rect()));
    let display_lang = if language.is_empty() {
        "code"
    } else {
        language
    };
    header_ui.label(
        RichText::new(display_lang)
            .font(FontId::monospace(12.0))
            .color(weak_color),
    );
    header_ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
        ui.spacing_mut().button_padding = egui::vec2(7.0, 2.0);
        let copy_id = ui.make_persistent_id(("code-block-copy", message_id, index));
        super::controls::CopyButton::new("Copy", copy_id)
            .accessible_name("Copy code")
            .source(egui::Id::unique((
                "code-block-copy-src",
                message_id,
                index,
                body_revision,
            )))
            .quiet(true)
            .min_size(egui::vec2(0.0, 24.0))
            .corner_radius(6)
            .tooltip("Copy code")
            .show(ui, || text.body.job.text.clone());
    });

    let body_rect = egui::Rect::from_min_max(
        egui::pos2(
            card_rect.min.x + formatting::CODE_BLOCK_PAD_X,
            header_rect.max.y + formatting::CODE_BLOCK_PAD_Y,
        ),
        egui::pos2(
            (card_rect.max.x - formatting::CODE_BLOCK_PAD_X)
                .max(card_rect.min.x + formatting::CODE_BLOCK_PAD_X + 1.0),
            (card_rect.max.y - formatting::CODE_BLOCK_PAD_Y)
                .max(header_rect.max.y + formatting::CODE_BLOCK_PAD_Y + 1.0),
        ),
    );
    let mut body_ui = ui.new_child(
        egui::UiBuilder::new()
            .id_salt(("code-block-body", message_id, index))
            .max_rect(body_rect)
            .layout(egui::Layout::top_down(egui::Align::Min)),
    );
    body_ui.set_clip_rect(body_rect.intersect(ui.clip_rect()));
    render_text_segment(&mut body_ui, text, highlight_color, target)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Blockquote card rendering owns message/segment identity, measured height, and Find target."
)]
fn render_block_quote_segment(
    ui: &mut egui::Ui,
    message_id: u64,
    body_revision: u64,
    index: usize,
    width: f32,
    card_height: f32,
    text: &TextSegmentCache,
    highlight_color: Color32,
    target: Option<usize>,
) -> Option<egui::Rect> {
    let (_, card_rect) = ui.allocate_space(Vec2::new(width.max(1.0), card_height));
    let quote_hovered = ui.rect_contains_pointer(card_rect);
    let visuals = ui.visuals();
    let high_contrast = super::appearance::is_high_contrast(visuals);
    let bg = if high_contrast {
        visuals.extreme_bg_color
    } else {
        visuals.faint_bg_color.gamma_multiply(0.55)
    };
    let stroke = if high_contrast {
        visuals.widgets.noninteractive.bg_stroke
    } else {
        egui::Stroke::NONE
    };
    let rail_color = if high_contrast {
        visuals.widgets.noninteractive.bg_stroke.color
    } else {
        super::appearance::accent_color(visuals).gamma_multiply(0.75)
    };
    let weak_color = visuals.weak_text_color();

    ui.painter()
        .rect(card_rect, 8.0, bg, stroke, egui::StrokeKind::Inside);

    let rail_rect = egui::Rect::from_min_max(
        egui::pos2(card_rect.min.x + 3.0, card_rect.min.y + 5.0),
        egui::pos2(
            card_rect.min.x + 3.0 + formatting::BLOCK_QUOTE_BAR_WIDTH,
            (card_rect.max.y - 5.0).max(card_rect.min.y + 6.0),
        ),
    );
    ui.painter().rect_filled(rail_rect, 2.0, rail_color);

    let body_rect = egui::Rect::from_min_max(
        egui::pos2(
            card_rect.min.x + formatting::BLOCK_QUOTE_PAD_LEFT,
            card_rect.min.y + formatting::BLOCK_QUOTE_PAD_Y,
        ),
        egui::pos2(
            (card_rect.max.x - formatting::BLOCK_QUOTE_PAD_RIGHT)
                .max(card_rect.min.x + formatting::BLOCK_QUOTE_PAD_LEFT + 1.0),
            (card_rect.max.y - formatting::BLOCK_QUOTE_PAD_Y)
                .max(card_rect.min.y + formatting::BLOCK_QUOTE_PAD_Y + 1.0),
        ),
    );
    let mut body_ui = ui.new_child(
        egui::UiBuilder::new()
            .id_salt(("block-quote-body", message_id, index))
            .max_rect(body_rect)
            .layout(egui::Layout::top_down(egui::Align::Min)),
    );
    body_ui.set_clip_rect(body_rect.intersect(ui.clip_rect()));
    let found_rect = render_text_segment(&mut body_ui, text, highlight_color, target);

    let copy_rect = egui::Rect::from_min_size(
        egui::pos2(
            (card_rect.max.x - 6.0 - 28.0).max(card_rect.min.x + 2.0),
            card_rect.min.y + 6.0,
        ),
        Vec2::splat(28.0),
    );
    let mut copy_ui = ui.new_child(
        egui::UiBuilder::new()
            .id_salt(("block-quote-copy-wrap", message_id, index))
            .max_rect(copy_rect)
            .layout(egui::Layout::centered_and_justified(
                egui::Direction::LeftToRight,
            )),
    );
    copy_ui.set_clip_rect(copy_rect.intersect(ui.clip_rect()));
    let copy_id = copy_ui.make_persistent_id(("block-quote-copy", message_id, index));
    super::controls::CopyButton::new("Copy quote", copy_id)
        .source(egui::Id::unique((
            "block-quote-copy-src",
            message_id,
            index,
            body_revision,
        )))
        .icon_only(true)
        .quiet(true)
        .min_size(Vec2::splat(28.0))
        .corner_radius(6)
        .muted_color(if quote_hovered {
            weak_color
        } else {
            weak_color.gamma_multiply(0.6)
        })
        .tooltip("Copy quote")
        .show(&mut copy_ui, || {
            formatting::math::copy_text(&text.body.job.text, &text.source_map)
        });

    found_rect
}

pub(super) fn aspect_fit_rect(bounds: egui::Rect, texture_size: Vec2) -> egui::Rect {
    let tw = texture_size.x.max(1.0);
    let th = texture_size.y.max(1.0);
    let scale = (bounds.width() / tw).min(bounds.height() / th);
    let size = egui::vec2(
        (tw * scale).min(bounds.width()),
        (th * scale).min(bounds.height()),
    );
    egui::Rect::from_center_size(bounds.center(), size)
}

fn suggested_image_stem(index: usize) -> String {
    format!("bonsai-image-{}", index + 1)
}

fn render_image_card(
    ui: &mut egui::Ui,
    message_id: u64,
    segment: &CachedSegment,
    image_cache: Option<&mut super::image_cache::ImageCache>,
    export_busy: bool,
) -> Option<TranscriptAction> {
    let CachedSegment::Image {
        svg,
        intrinsic_size,
        preview_size,
        card_size,
        index,
    } = segment
    else {
        return None;
    };
    let (_, card_rect) = ui.allocate_space(*card_size);
    let (faint_bg, bg_stroke, extreme_bg, weak_text) = {
        let visuals = ui.visuals();
        (
            visuals.faint_bg_color,
            visuals.widgets.noninteractive.bg_stroke,
            visuals.extreme_bg_color,
            visuals.weak_text_color(),
        )
    };
    ui.painter().rect(
        card_rect,
        10.0,
        faint_bg,
        bg_stroke,
        egui::StrokeKind::Inside,
    );
    let preview_rect =
        egui::Rect::from_min_size(card_rect.min + egui::vec2(8.0, 8.0), *preview_size);
    ui.painter().rect_filled(preview_rect, 6.0, extreme_bg);

    let slot = image_cache.map(|cache| cache.get_or_request(ui.ctx(), svg, *preview_size));
    let is_fallback = matches!(slot, Some(super::image_cache::RasterSlot::FallbackSource));
    match slot {
        Some(
            super::image_cache::RasterSlot::Ready(tex)
            | super::image_cache::RasterSlot::Loading {
                fallback: Some(tex),
            },
        ) => paint_fitted_texture(ui, preview_rect, &tex),
        Some(super::image_cache::RasterSlot::Loading { fallback: None }) | None => {
            super::controls::ThrottledSpinner::new().paint_at(
                ui,
                egui::Rect::from_center_size(preview_rect.center(), Vec2::splat(24.0)),
            );
        }
        Some(super::image_cache::RasterSlot::FallbackSource) => {
            let text_rect = preview_rect.shrink(8.0);
            let mut preview_ui = ui.new_child(
                egui::UiBuilder::new()
                    .id_salt(("svg-fallback", message_id, *index))
                    .max_rect(text_rect)
                    .layout(egui::Layout::top_down(egui::Align::Min)),
            );
            preview_ui.set_clip_rect(text_rect.intersect(ui.clip_rect()));
            preview_ui.label(
                RichText::new("SVG preview unavailable — source:")
                    .small()
                    .weak(),
            );
            preview_ui.label(RichText::new(&**svg).monospace().small().color(weak_text));
        }
    }

    let mut action = None;
    let preview_id = ui.make_persistent_id(("svg-preview", message_id, *index));
    let preview_response = ui.interact(preview_rect, preview_id, egui::Sense::click());
    preview_response.widget_info(|| {
        egui::WidgetInfo::labeled(
            egui::Role::Image,
            true,
            "Generated image. Double-click to expand.",
        )
    });
    let preview_response = preview_response
        .on_hover_cursor(egui::CursorIcon::ZoomIn)
        .on_hover_text("Double-click to view larger");
    if preview_response.double_clicked() {
        action = Some(TranscriptAction::OpenLightbox {
            svg: svg.clone(),
            intrinsic_size: *intrinsic_size,
            suggested_stem: suggested_image_stem(*index),
        });
    }

    let footer_rect = egui::Rect::from_min_max(
        egui::pos2(
            card_rect.min.x + 8.0,
            preview_rect.max.y + MESSAGE_CONTENT_GAP,
        ),
        egui::pos2(card_rect.max.x - 8.0, card_rect.max.y - 8.0),
    );
    let mut footer = ui.new_child(
        egui::UiBuilder::new()
            .id_salt(("svg-footer", message_id, *index))
            .max_rect(footer_rect)
            .layout(egui::Layout::right_to_left(egui::Align::Center)),
    );
    let save_enabled = !export_busy && !is_fallback;
    let save_button = footer
        .add_enabled(
            save_enabled,
            super::controls::quiet_button("Save…").min_size(egui::vec2(0.0, MESSAGE_ACTION_SIZE)),
        )
        .accessible_name("Save generated image")
        .on_hover_text("Save image as PNG or SVG")
        .on_disabled_hover_text(if export_busy {
            "Image export is currently in progress."
        } else {
            "SVG preview is unavailable for export."
        })
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    if save_button.clicked() {
        action = Some(TranscriptAction::SaveImage {
            svg: svg.clone(),
            suggested_stem: suggested_image_stem(*index),
        });
    }

    let expand_button = footer
        .add(super::controls::quiet_button("Expand").min_size(egui::vec2(0.0, MESSAGE_ACTION_SIZE)))
        .accessible_name("Expand generated image")
        .on_hover_text("Open image in full-window view")
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    if expand_button.clicked() {
        action = Some(TranscriptAction::OpenLightbox {
            svg: svg.clone(),
            intrinsic_size: *intrinsic_size,
            suggested_stem: suggested_image_stem(*index),
        });
    }

    action
}

pub(super) fn paint_fitted_texture(
    ui: &egui::Ui,
    bounds: egui::Rect,
    texture: &egui::TextureHandle,
) {
    let fitted = aspect_fit_rect(bounds, texture.resolution_vec2());
    ui.painter().image(
        texture.id(),
        fitted,
        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
        Color32::WHITE,
    );
}

fn render_generating_card(ui: &mut egui::Ui, card_size: Vec2) {
    let (_, card_rect) = ui.allocate_space(card_size);
    let (faint_bg, bg_stroke) = {
        let visuals = ui.visuals();
        (
            visuals.faint_bg_color,
            visuals.widgets.noninteractive.bg_stroke,
        )
    };
    ui.painter().rect(
        card_rect,
        10.0,
        faint_bg,
        bg_stroke,
        egui::StrokeKind::Inside,
    );
    let mut inner = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(card_rect.shrink(12.0))
            .layout(egui::Layout::left_to_right(egui::Align::Center)),
    );
    inner.add(super::controls::ThrottledSpinner::new());
    inner.add_space(6.0);
    inner.label(RichText::new("Generating image…").weak());
}

// Display byte offsets map to Unicode scalar indices in the galley. Retain only
// the selected glyph runs, splitting wrapped rows and font fallback baselines
// in the same way as epaint's TextFormat underline. Newlines own no glyph.
fn active_underline(
    body: &str,
    galley: &egui::Galley,
    selected: &Range<usize>,
    pixels_per_point: f32,
) -> Vec<[egui::Pos2; 2]> {
    let start = body[..selected.start].chars().count();
    let end = start + body[selected.clone()].chars().count();
    let mut offset = 0;
    let mut lines: Vec<[egui::Pos2; 2]> = Vec::new();
    let stroke = egui::Stroke::new(2.0, Color32::PLACEHOLDER);
    for row in &galley.rows {
        if offset >= end {
            break;
        }
        let first = start.saturating_sub(offset).min(row.glyphs.len());
        let last = end.saturating_sub(offset).min(row.glyphs.len());
        let mut run: Option<[egui::Pos2; 2]> = None;
        for glyph in &row.glyphs[first..last] {
            let mut y = glyph.logical_rect().bottom();
            stroke.round_center_to_pixel(pixels_per_point, &mut y);
            let right = egui::pos2(glyph.max_x(), y) + row.pos.to_vec2();
            if let Some(line) = &mut run
                && line[0].y.to_bits() == right.y.to_bits()
            {
                line[1] = right;
            } else {
                if let Some(line) = run.take() {
                    lines.push(line);
                }
                run = Some([egui::pos2(glyph.pos.x, y) + row.pos.to_vec2(), right]);
            }
        }
        if let Some(line) = run {
            lines.push(line);
        }
        offset += row.char_count_including_newline().0;
    }
    lines
}

#[cfg(test)]
mod persistence_tests {
    use super::*;

    #[test]
    fn recovery_snapshot_shares_text_and_keeps_queued_revision() -> Result<(), serde_json::Error> {
        let mut transcript = Transcript::default();
        transcript.push(Role::User, "Prompt 界".to_owned());
        transcript.push(Role::Assistant, "Answer 🌱".to_owned());
        transcript.append("Thinking", true);

        let queued = transcript.serialized_snapshot();
        for (message, saved) in transcript.messages.iter().zip(&queued.messages) {
            assert!(Arc::ptr_eq(&message.body, &saved.body));
            assert!(Arc::ptr_eq(&message.reasoning, &saved.reasoning));
        }
        let before = serde_json::to_vec(&transcript)?;
        transcript.append(" more", false);
        transcript.append(" more", true);
        let extended = transcript.serialized_snapshot();
        assert!(Arc::ptr_eq(
            &queued.messages[0].body,
            &extended.messages[0].body
        ));
        assert_eq!(extended.messages[1].body.as_str(), "Answer 🌱 more");
        assert_eq!(extended.messages[1].reasoning.as_str(), "Thinking more");

        transcript.replace_response("Revised answer", Some("Revised thinking"));
        assert_eq!(extended.messages[1].body.as_str(), "Answer 🌱 more");
        assert_eq!(extended.messages[1].reasoning.as_str(), "Thinking more");
        assert_eq!(serde_json::to_vec(&queued)?, before);
        let restored: Transcript = serde_json::from_slice(&before)?;
        assert_eq!(restored.messages[1].body.as_str(), "Answer 🌱");
        assert_eq!(restored.messages[1].reasoning(), "Thinking");
        Ok(())
    }

    #[test]
    fn restored_transcript_retains_text_without_layout_or_pending_generation()
    -> Result<(), serde_json::Error> {
        let mut transcript = Transcript::default();
        transcript.push(Role::User, "界 🌱".to_owned());
        transcript.push(Role::Assistant, "Interrupted draft".to_owned());
        transcript.append("Retained reasoning", true);
        let bytes = serde_json::to_vec(&transcript)?;
        let mut restored: Transcript = serde_json::from_slice(&bytes)?;
        assert_eq!(restored.plain_text(), transcript.plain_text());
        assert_eq!(restored.messages[1].reasoning(), "Retained reasoning");
        assert!(!restored.messages[1].pending);
        assert!(
            restored
                .messages
                .iter()
                .all(|message| message.cache.is_none())
        );
        assert_ne!(restored.messages[0].id, restored.messages[1].id);
        restored.push(Role::User, "New turn".to_owned());
        assert_ne!(restored.messages[1].id, restored.messages[2].id);
        let text = String::from_utf8_lossy(&bytes);
        assert!(!text.contains("cache"));
        assert!(!text.contains("pending"));
        assert!(!text.contains("next_id"));
        Ok(())
    }

    #[test]
    fn append_preserves_content_epoch_while_replace_response_increments_it() {
        let mut transcript = Transcript::default();
        transcript.push(Role::Assistant, String::new());
        assert_eq!(transcript.messages[0].content_epoch, 0);

        transcript.append("First ", false);
        transcript.append("second", false);
        transcript.append("thinking", true);
        assert_eq!(transcript.messages[0].content_epoch, 0);

        transcript.replace_response("First second replaced", None);
        assert_eq!(transcript.messages[0].content_epoch, 1);

        transcript.append(" tail", false);
        assert_eq!(transcript.messages[0].content_epoch, 1);
    }

    #[test]
    fn streaming_completion_reconciles_cross_document_links_and_find_matches()
    -> Result<(), &'static str> {
        use egui_kittest::Harness;

        let mut transcript = Transcript::default();
        transcript.push(Role::User, "Prompt".to_owned());
        transcript.push(Role::Assistant, String::new());
        transcript.append("See [ref] here.\n\nActive needle", false);

        let mut chat = Harness::builder()
            .with_size([640.0, 480.0])
            .with_theme(egui::Theme::Dark)
            .with_context_setup(|context| {
                crate::window::appearance::configure_fonts(context);
                context.add_font_provider(crate::window::test_font_provider());
            })
            .build_ui_state(
                |ui, transcript: &mut Transcript| {
                    egui::ScrollArea::vertical().show_viewport(ui, |ui, viewport| {
                        transcript.show(ui, 600.0, viewport, None, false);
                    });
                },
                transcript,
            );
        chat.run();

        chat.state_mut()
            .append("\n\n[ref]: https://example.com", false);
        chat.run();
        if let Some(message) = chat.state_mut().messages.last_mut() {
            message.pending = false;
        }
        chat.state_mut().open_find_with_query("needle");
        chat.run();

        let message = chat.state().messages.last().ok_or("missing assistant")?;
        let cache = message.cache.as_ref().ok_or("missing cache")?;
        let rendered: String = cache
            .segments
            .iter()
            .filter_map(|seg| match seg {
                CachedSegment::Text(text) => Some(text.body.job.text.as_str()),
                _ => None,
            })
            .collect();
        assert!(rendered.contains("See ref here."));
        assert!(rendered.contains("Active needle"));
        assert!(!rendered.contains("[ref]"));
        assert_eq!(rendered, "See ref here.\n\nActive needle\n\n");
        let found = message.body.find("needle").ok_or("missing needle")?;
        assert!(cache.text_offset_y(found).is_some());
        Ok(())
    }
}
