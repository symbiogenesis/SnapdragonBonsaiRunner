//! Atomic native editor transactions and byte-bounded inverse-operation undo history.
use super::egui;
use egui::{
    TextBuffer,
    text::{CCursorRange, CharIndex},
    text_edit::{TextEditOutput, TextEditState},
};
use std::{
    any::TypeId,
    collections::VecDeque,
    ops::Range,
    sync::{Arc, Mutex},
};
use unicode_segmentation::UnicodeSegmentation;

type TextEditUndoer = egui::util::undoer::Undoer<(CCursorRange, String)>;

/// Maximum combined heap payload retained across committed undo and redo groups (1 MiB).
const MAX_RETAINED_UNDO_BYTES: usize = 1_048_576;
/// Maximum number of retained inverse-operation undo groups.
const MAX_UNDO_GROUPS: usize = 64;
/// Independent per-frame transaction scratch cap protecting rollback memory.
const MAX_TX_SCRATCH_BYTES: usize = super::INPUT_LIMIT * 4 + 4_096;
/// Contiguous single-step edits within this window coalesce into one undo group.
const COALESCE_WINDOW_SECS: f64 = 1.0;
/// Maximum delta size permitted to coalesce into a prior typing group.
const COALESCE_MAX_GROUP_BYTES: usize = 4_096;

pub(super) const LIMIT_MESSAGE: &str = "This edit exceeds the 1,048,576-character draft limit. Your draft was kept. Paste a smaller passage.";

fn apply_insert(target: &mut String, byte_idx: usize, text: &str) -> bool {
    if byte_idx <= target.len() && target.is_char_boundary(byte_idx) {
        target.insert_str(byte_idx, text);
        true
    } else {
        false
    }
}

fn apply_delete(target: &mut String, byte_idx: usize, byte_len: usize) -> bool {
    let end = byte_idx.saturating_add(byte_len);
    if end <= target.len() && target.is_char_boundary(byte_idx) && target.is_char_boundary(end) {
        target.drain(byte_idx..end);
        true
    } else {
        false
    }
}

fn prev_grapheme_boundary(text: &str, byte_idx: usize) -> usize {
    if byte_idx == 0 {
        return 0;
    }
    if byte_idx >= text.len() {
        return text.len();
    }
    let mut last = 0_usize;
    for (idx, _) in text.grapheme_indices(true) {
        if idx > byte_idx {
            break;
        }
        last = idx;
    }
    last
}

fn next_grapheme_boundary(text: &str, byte_idx: usize) -> usize {
    if byte_idx == 0 {
        return 0;
    }
    if byte_idx >= text.len() {
        return text.len();
    }
    for (idx, _) in text.grapheme_indices(true) {
        if idx >= byte_idx {
            return idx;
        }
    }
    text.len()
}

fn snap_diff_bounds_to_graphemes(
    old: &str,
    new: &str,
    mut prefix: usize,
    old_mid_end: usize,
    new_mid_end: usize,
) -> (usize, usize, usize) {
    loop {
        let old_prev = prev_grapheme_boundary(old, prefix);
        let new_prev = prev_grapheme_boundary(new, prefix);
        let next_prefix = old_prev.min(new_prev);
        if next_prefix == prefix {
            break;
        }
        prefix = next_prefix;
    }

    let mut suffix = old
        .len()
        .saturating_sub(old_mid_end)
        .min(new.len().saturating_sub(new_mid_end));
    loop {
        let old_end = old.len().saturating_sub(suffix);
        let new_end = new.len().saturating_sub(suffix);
        let snapped_old_end = next_grapheme_boundary(old, old_end);
        let snapped_new_end = next_grapheme_boundary(new, new_end);
        let next_suffix = old
            .len()
            .saturating_sub(snapped_old_end)
            .min(new.len().saturating_sub(snapped_new_end));
        if next_suffix == suffix {
            break;
        }
        suffix = next_suffix;
    }

    (
        prefix,
        old.len().saturating_sub(suffix),
        new.len().saturating_sub(suffix),
    )
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum EditOp {
    Insert { byte_idx: usize, text: String },
    Delete { byte_idx: usize, text: String },
}

impl EditOp {
    fn apply_forward(&self, target: &mut String) -> bool {
        match self {
            Self::Insert { byte_idx, text } => apply_insert(target, *byte_idx, text),
            Self::Delete { byte_idx, text } => apply_delete(target, *byte_idx, text.len()),
        }
    }

    fn apply_inverse(&self, target: &mut String) -> bool {
        match self {
            Self::Insert { byte_idx, text } => apply_delete(target, *byte_idx, text.len()),
            Self::Delete { byte_idx, text } => apply_insert(target, *byte_idx, text),
        }
    }

    const fn byte_cost(&self) -> usize {
        match self {
            Self::Insert { text, .. } | Self::Delete { text, .. } => text.len(),
        }
    }

    fn net_char_delta(&self) -> isize {
        match self {
            Self::Insert { text, .. } => {
                isize::try_from(text.chars().count()).unwrap_or(isize::MAX)
            }
            Self::Delete { text, .. } => {
                let count = isize::try_from(text.chars().count()).unwrap_or(isize::MAX);
                count.saturating_neg()
            }
        }
    }

    fn net_byte_delta(&self) -> isize {
        match self {
            Self::Insert { text, .. } => isize::try_from(text.len()).unwrap_or(isize::MAX),
            Self::Delete { text, .. } => {
                let count = isize::try_from(text.len()).unwrap_or(isize::MAX);
                count.saturating_neg()
            }
        }
    }
}

#[derive(Clone, Debug)]
struct UndoGroup {
    ops: Vec<EditOp>,
    before_cursor: Option<CCursorRange>,
    after_cursor: Option<CCursorRange>,
    timestamp: f64,
    byte_cost: usize,
    coalesceable: bool,
}

impl UndoGroup {
    fn preview_dims(
        &self,
        undo: bool,
        cur_chars: usize,
        cur_bytes: usize,
    ) -> Option<(usize, usize)> {
        let mut chars = isize::try_from(cur_chars).ok()?;
        let mut bytes = isize::try_from(cur_bytes).ok()?;
        for op in &self.ops {
            let dc = op.net_char_delta();
            let db = op.net_byte_delta();
            if undo {
                chars = chars.checked_sub(dc)?;
                bytes = bytes.checked_sub(db)?;
            } else {
                chars = chars.checked_add(dc)?;
                bytes = bytes.checked_add(db)?;
            }
        }
        Some((usize::try_from(chars).ok()?, usize::try_from(bytes).ok()?))
    }

    fn try_coalesce(&mut self, next: &Self) -> bool {
        if !self.coalesceable
            || !next.coalesceable
            || self.ops.len() != 1
            || next.ops.len() != 1
            || (next.timestamp - self.timestamp).abs() > COALESCE_WINDOW_SECS
            || self.byte_cost.saturating_add(next.byte_cost) > COALESCE_MAX_GROUP_BYTES
        {
            return false;
        }
        match (&mut self.ops[0], &next.ops[0]) {
            (
                EditOp::Insert {
                    byte_idx: prev_idx,
                    text: prev_text,
                },
                EditOp::Insert {
                    byte_idx: next_idx,
                    text: next_text,
                },
            ) if !next_text.contains('\n')
                && !prev_text.contains('\n')
                && prev_idx.saturating_add(prev_text.len()) == *next_idx =>
            {
                prev_text.push_str(next_text);
                self.after_cursor = next.after_cursor;
                self.timestamp = next.timestamp;
                self.byte_cost = self.byte_cost.saturating_add(next.byte_cost);
                true
            }
            (
                EditOp::Delete {
                    byte_idx: prev_idx,
                    text: prev_text,
                },
                EditOp::Delete {
                    byte_idx: next_idx,
                    text: next_text,
                },
            ) if !next_text.contains('\n')
                && !prev_text.contains('\n')
                && next_idx.saturating_add(next_text.len()) == *prev_idx =>
            {
                let mut combined =
                    String::with_capacity(next_text.len().saturating_add(prev_text.len()));
                combined.push_str(next_text);
                combined.push_str(prev_text);
                *prev_idx = *next_idx;
                *prev_text = combined;
                self.after_cursor = next.after_cursor;
                self.timestamp = next.timestamp;
                self.byte_cost = self.byte_cost.saturating_add(next.byte_cost);
                true
            }
            _ => false,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct TextFingerprint {
    byte_len: usize,
    prefix: [u8; 32],
    prefix_len: usize,
    mid: [u8; 32],
    mid_len: usize,
    suffix: [u8; 32],
    suffix_len: usize,
    char_count: usize,
}

impl TextFingerprint {
    fn from_text(text: &str, char_count: usize) -> Self {
        let bytes = text.as_bytes();
        let len = bytes.len();
        let mut prefix = [0_u8; 32];
        let prefix_len = len.min(32);
        prefix[..prefix_len].copy_from_slice(&bytes[..prefix_len]);

        let mut mid = [0_u8; 32];
        let mid_start = (len / 2).saturating_sub(16);
        let mid_len = len.saturating_sub(mid_start).min(32);
        mid[..mid_len].copy_from_slice(&bytes[mid_start..mid_start + mid_len]);

        let mut suffix = [0_u8; 32];
        let suffix_start = len.saturating_sub(32);
        let suffix_len = len.saturating_sub(suffix_start);
        suffix[..suffix_len].copy_from_slice(&bytes[suffix_start..]);

        Self {
            byte_len: len,
            prefix,
            prefix_len,
            mid,
            mid_len,
            suffix,
            suffix_len,
            char_count,
        }
    }

    fn matches_text(&self, text: &str) -> bool {
        let bytes = text.as_bytes();
        let len = bytes.len();
        if self.byte_len != len {
            return false;
        }
        let prefix_len = len.min(32);
        let mid_start = (len / 2).saturating_sub(16);
        let mid_len = len.saturating_sub(mid_start).min(32);
        let suffix_start = len.saturating_sub(32);
        self.prefix_len == prefix_len
            && self.prefix[..prefix_len] == bytes[..prefix_len]
            && self.mid_len == mid_len
            && self.mid[..mid_len] == bytes[mid_start..mid_start + mid_len]
            && self.suffix_len == len.saturating_sub(suffix_start)
            && self.suffix[..self.suffix_len] == bytes[suffix_start..]
    }
}

#[derive(Default)]
struct DraftHistory {
    undo_stack: VecDeque<UndoGroup>,
    redo_stack: Vec<UndoGroup>,
    retained_bytes: usize,
    #[cfg(test)]
    max_retained_bytes: Option<usize>,
    ime_active: bool,
    ime_pending: Option<UndoGroup>,
    fingerprint: Option<TextFingerprint>,
}

impl DraftHistory {
    #[cfg(test)]
    fn with_budget(max_retained_bytes: usize) -> Self {
        Self {
            max_retained_bytes: Some(max_retained_bytes),
            ..Self::default()
        }
    }

    fn max_retained_bytes(&self) -> usize {
        #[cfg(test)]
        {
            self.max_retained_bytes.unwrap_or(MAX_RETAINED_UNDO_BYTES)
        }
        #[cfg(not(test))]
        {
            MAX_RETAINED_UNDO_BYTES
        }
    }

    fn clear_history(&mut self) {
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.retained_bytes = 0;
        self.ime_active = false;
        self.ime_pending = None;
    }

    fn push_undo_group(&mut self, group: UndoGroup) {
        let budget = self.max_retained_bytes();
        for dropped in self.redo_stack.drain(..) {
            self.retained_bytes = self.retained_bytes.saturating_sub(dropped.byte_cost);
        }
        if group.byte_cost > budget {
            self.clear_history();
            return;
        }
        if let Some(last) = self.undo_stack.back_mut() {
            let prev_cost = last.byte_cost;
            if last.try_coalesce(&group) {
                let added = last.byte_cost.saturating_sub(prev_cost);
                self.retained_bytes = self.retained_bytes.saturating_add(added);
                self.enforce_budget();
                return;
            }
        }
        self.retained_bytes = self.retained_bytes.saturating_add(group.byte_cost);
        self.undo_stack.push_back(group);
        self.enforce_budget();
    }

    fn enforce_budget(&mut self) {
        let budget = self.max_retained_bytes();
        while self.undo_stack.len() > MAX_UNDO_GROUPS || self.retained_bytes > budget {
            if !self.redo_stack.is_empty() && self.retained_bytes > budget {
                let dropped = self.redo_stack.remove(0);
                self.retained_bytes = self.retained_bytes.saturating_sub(dropped.byte_cost);
                continue;
            }
            let Some(oldest) = self.undo_stack.pop_front() else {
                break;
            };
            self.retained_bytes = self.retained_bytes.saturating_sub(oldest.byte_cost);
        }
    }
}

enum TxOp {
    Insert {
        byte_idx: usize,
        byte_len: usize,
        copied: Option<String>,
    },
    Delete {
        byte_idx: usize,
        removed: String,
    },
}

impl TxOp {
    fn rollback(&self, target: &mut String) {
        match self {
            Self::Insert {
                byte_idx, byte_len, ..
            } => {
                apply_delete(target, *byte_idx, *byte_len);
            }
            Self::Delete { byte_idx, removed } => {
                apply_insert(target, *byte_idx, removed);
            }
        }
    }

    fn into_edit_op(self) -> Option<EditOp> {
        match self {
            Self::Insert {
                byte_idx,
                copied: Some(text),
                ..
            } => Some(EditOp::Insert { byte_idx, text }),
            Self::Insert { copied: None, .. } => None,
            Self::Delete { byte_idx, removed } => Some(EditOp::Delete {
                byte_idx,
                text: removed,
            }),
        }
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum FrameInputMode {
    Idle,
    ImePreedit,
    ImeCommit,
    ImeCancel,
    NonCoalescingEdit,
    TypingOrDelete,
}

/// A `TextEdit` may delete the selection before inserting pasted or IME text.
/// Retain only per-frame inverse deltas so rejected oversized edits roll back
/// atomically without cloning the entire draft, while keeping committed undo
/// history within a strict 1 MiB byte budget across up to 64 groups.
pub(super) struct Buffer<'a> {
    text: &'a mut String,
    limit: usize,
    char_count: usize,
    previous: TextEditState,
    history: Arc<Mutex<DraftHistory>>,
    tx_ops: Vec<TxOp>,
    tx_bytes: usize,
    frame_time: f64,
    input_mode: FrameInputMode,
    history_applied: bool,
    rejected: bool,
}

impl<'a> Buffer<'a> {
    pub(super) fn new(
        text: &'a mut String,
        ctx: &egui::Context,
        id: egui::Id,
        limit: usize,
    ) -> Self {
        let previous = TextEditState::load(ctx, id).unwrap_or_else(|| {
            let mut state = TextEditState::default();
            state.set_undoer(TextEditUndoer::with_settings(
                egui::util::undoer::Settings {
                    max_undos: 0,
                    ..Default::default()
                },
            ));
            state.clone().store(ctx, id);
            state
        });
        let history_id = id.with("draft_history");
        let history = ctx
            .data(|data| data.get_temp::<Arc<Mutex<DraftHistory>>>(history_id))
            .unwrap_or_else(|| {
                ctx.data_mut(|data| {
                    Arc::clone(data.get_temp_mut_or_insert_with(history_id, || {
                        Arc::new(Mutex::new(DraftHistory::default()))
                    }))
                })
            });

        let char_count = if let Ok(mut guard) = history.lock() {
            match &guard.fingerprint {
                Some(fp) if fp.matches_text(text) => fp.char_count,
                _ => {
                    guard.clear_history();
                    let counted = text.chars().count();
                    guard.fingerprint = Some(TextFingerprint::from_text(text, counted));
                    counted
                }
            }
        } else {
            text.chars().count()
        };

        let (frame_time, input_mode, history_action) = inspect_frame_events(ctx);
        let mut buffer = Self {
            text,
            limit,
            char_count,
            previous,
            history,
            tx_ops: Vec::new(),
            tx_bytes: 0,
            frame_time,
            input_mode,
            history_applied: false,
            rejected: false,
        };

        if let Some(is_redo) = history_action
            && ctx.memory(|mem| mem.has_focus(id))
        {
            buffer.try_apply_history(ctx, id, is_redo);
        }

        buffer
    }

    pub(super) const fn was_mutated(&self) -> bool {
        self.history_applied || (!self.rejected && !self.tx_ops.is_empty())
    }

    pub(super) fn finish(mut self, output: &mut TextEditOutput) -> bool {
        if self.history_applied {
            output.response.response.mark_changed();
        }

        if self.rejected {
            self.rollback_tx();
            output.cursor_range = self.previous.cursor.char_range();
            output.state = self.previous;
            output
                .state
                .clone()
                .store(&output.response.response.ctx, output.response.response.id);
            output.response.response.ctx.request_repaint();
            return true;
        }

        if !self.was_mutated()
            && !matches!(
                self.input_mode,
                FrameInputMode::ImeCommit | FrameInputMode::ImeCancel
            )
        {
            return false;
        }

        let history = Arc::clone(&self.history);
        if let Ok(mut guard) = history.lock() {
            if !self.tx_ops.is_empty() {
                self.commit_to_history(
                    &mut guard,
                    self.previous.cursor.char_range(),
                    output.cursor_range,
                );
            } else if self.input_mode == FrameInputMode::ImeCommit
                || self.input_mode == FrameInputMode::ImeCancel
            {
                guard.ime_active = false;
                if let Some(pending) = guard.ime_pending.take() {
                    guard.push_undo_group(pending);
                }
            }
            guard.fingerprint = Some(TextFingerprint::from_text(self.text, self.char_count));
        }
        false
    }

    #[cfg(test)]
    fn has_tx_changes(&self) -> bool {
        !self.tx_ops.is_empty()
    }

    fn rollback_tx(&mut self) {
        while let Some(op) = self.tx_ops.pop() {
            op.rollback(self.text);
        }
        self.tx_bytes = 0;
        self.char_count = self.text.chars().count();
    }

    fn reserve_tx_bytes(&mut self, added: usize) -> bool {
        if self.tx_bytes.saturating_add(added) > MAX_TX_SCRATCH_BYTES {
            self.rejected = true;
            return false;
        }
        self.tx_bytes = self.tx_bytes.saturating_add(added);
        true
    }

    fn commit_to_history(
        &mut self,
        guard: &mut DraftHistory,
        before_cursor: Option<CCursorRange>,
        after_cursor: Option<CCursorRange>,
    ) {
        let max_retained_bytes = guard.max_retained_bytes();
        let mut ops = Vec::with_capacity(self.tx_ops.len());
        let mut byte_cost = 0_usize;
        for tx in std::mem::take(&mut self.tx_ops) {
            let Some(edit) = tx.into_edit_op() else {
                guard.clear_history();
                return;
            };
            byte_cost = byte_cost.saturating_add(edit.byte_cost());
            if byte_cost > max_retained_bytes {
                guard.clear_history();
                return;
            }
            ops.push(edit);
        }
        if ops.is_empty() {
            return;
        }

        let coalesceable = self.input_mode == FrameInputMode::TypingOrDelete;
        let group = UndoGroup {
            ops,
            before_cursor,
            after_cursor,
            timestamp: self.frame_time,
            byte_cost,
            coalesceable,
        };

        match self.input_mode {
            FrameInputMode::ImePreedit => {
                guard.ime_active = true;
                if let Some(pending) = &mut guard.ime_pending {
                    let next_cost = pending.byte_cost.saturating_add(group.byte_cost);
                    if next_cost > max_retained_bytes {
                        guard.clear_history();
                    } else {
                        pending.ops.extend(group.ops);
                        pending.after_cursor = group.after_cursor;
                        pending.byte_cost = next_cost;
                        pending.timestamp = group.timestamp;
                    }
                } else {
                    guard.ime_pending = Some(UndoGroup {
                        coalesceable: false,
                        ..group
                    });
                }
            }
            FrameInputMode::ImeCommit | FrameInputMode::ImeCancel => {
                guard.ime_active = false;
                if let Some(mut pending) = guard.ime_pending.take() {
                    let next_cost = pending.byte_cost.saturating_add(group.byte_cost);
                    if next_cost > max_retained_bytes {
                        guard.clear_history();
                    } else {
                        pending.ops.extend(group.ops);
                        pending.after_cursor = group.after_cursor;
                        pending.byte_cost = next_cost;
                        pending.timestamp = group.timestamp;
                        guard.push_undo_group(pending);
                    }
                } else {
                    guard.push_undo_group(UndoGroup {
                        coalesceable: false,
                        ..group
                    });
                }
            }
            _ => {
                if guard.ime_active {
                    guard.ime_active = false;
                    if let Some(pending) = guard.ime_pending.take() {
                        guard.push_undo_group(pending);
                    }
                }
                guard.push_undo_group(group);
            }
        }
    }

    fn try_apply_history(&mut self, ctx: &egui::Context, id: egui::Id, is_redo: bool) {
        let Ok(mut guard) = self.history.lock() else {
            return;
        };
        if guard.ime_active
            && let Some(pending) = guard.ime_pending.take()
        {
            guard.ime_active = false;
            guard.push_undo_group(pending);
        }

        let Some(candidate) = (if is_redo {
            guard.redo_stack.last()
        } else {
            guard.undo_stack.back()
        }) else {
            return;
        };

        let Some((new_chars, new_bytes)) =
            candidate.preview_dims(!is_redo, self.char_count, self.text.len())
        else {
            return;
        };
        if new_bytes > self.limit.saturating_mul(4) || new_chars > self.limit {
            self.rejected = true;
            return;
        }

        let Some(group) = (if is_redo {
            guard.redo_stack.pop()
        } else {
            guard.undo_stack.pop_back()
        }) else {
            return;
        };

        let applied = if is_redo {
            group.ops.iter().all(|op| op.apply_forward(self.text))
        } else {
            group.ops.iter().rev().all(|op| op.apply_inverse(self.text))
        };
        if !applied {
            guard.clear_history();
            return;
        }

        let restored_cursor = if is_redo {
            group.after_cursor
        } else {
            group.before_cursor
        };
        if is_redo {
            guard.undo_stack.push_back(group);
        } else {
            guard.redo_stack.push(group);
        }

        self.char_count = new_chars;
        self.history_applied = true;
        guard.fingerprint = Some(TextFingerprint::from_text(self.text, self.char_count));
        if let Some(cursor) = restored_cursor {
            self.previous.cursor.set_char_range(Some(cursor));
            self.previous.clone().store(ctx, id);
        }
        ctx.input_mut(|input| {
            if is_redo {
                input.consume_key(egui::Modifiers::COMMAND, egui::Key::Y);
                input.consume_key(
                    egui::Modifiers::SHIFT | egui::Modifiers::COMMAND,
                    egui::Key::Z,
                );
            } else {
                input.consume_key(egui::Modifiers::COMMAND, egui::Key::Z);
            }
        });
    }

    fn byte_index(&self, char_idx: usize) -> usize {
        if char_idx == 0 {
            return 0;
        }
        if char_idx >= self.char_count {
            return self.text.len();
        }
        if self.text.len() == self.char_count {
            return char_idx;
        }
        let mid = self.char_count / 2;
        if char_idx <= mid {
            self.text
                .char_indices()
                .nth(char_idx)
                .map_or(self.text.len(), |(byte_idx, _)| byte_idx)
        } else {
            let from_end = self.char_count.saturating_sub(char_idx);
            self.text
                .char_indices()
                .rev()
                .nth(from_end.saturating_sub(1))
                .map_or(self.text.len(), |(byte_idx, _)| byte_idx)
        }
    }
}

fn inspect_frame_events(ctx: &egui::Context) -> (f64, FrameInputMode, Option<bool>) {
    ctx.input(|input| {
        let mut mode = FrameInputMode::Idle;
        let mut history_action = None;

        for event in &input.events {
            match event {
                egui::Event::Paste(_)
                | egui::Event::Cut
                | egui::Event::AccessKitActionRequest(_) => {
                    mode = FrameInputMode::NonCoalescingEdit;
                }
                egui::Event::Text(_) => {
                    if mode == FrameInputMode::Idle {
                        mode = FrameInputMode::TypingOrDelete;
                    }
                }
                egui::Event::Ime(ime_event) => match ime_event {
                    egui::ImeEvent::Preedit { text, .. } => {
                        if text.is_empty() {
                            mode = FrameInputMode::ImeCancel;
                        } else {
                            mode = FrameInputMode::ImePreedit;
                        }
                    }
                    egui::ImeEvent::Commit(_) => {
                        mode = FrameInputMode::ImeCommit;
                    }
                    egui::ImeEvent::DeleteSurrounding { .. } => {
                        mode = FrameInputMode::NonCoalescingEdit;
                    }
                    #[expect(deprecated, reason = "egui 0.37 deprecated ImeEvent::Enabled.")]
                    egui::ImeEvent::Enabled => {}
                    #[expect(deprecated, reason = "egui 0.37 deprecated ImeEvent::Disabled.")]
                    egui::ImeEvent::Disabled => {
                        if mode == FrameInputMode::Idle {
                            mode = FrameInputMode::ImeCancel;
                        }
                    }
                },
                egui::Event::Key {
                    key,
                    pressed: true,
                    modifiers,
                    ..
                } => {
                    let is_nav = matches!(
                        key,
                        egui::Key::ArrowLeft
                            | egui::Key::ArrowRight
                            | egui::Key::ArrowUp
                            | egui::Key::ArrowDown
                            | egui::Key::Home
                            | egui::Key::End
                            | egui::Key::PageUp
                            | egui::Key::PageDown
                            | egui::Key::Escape
                    );
                    if !is_nav {
                        if (modifiers.matches_logically(egui::Modifiers::COMMAND)
                            && *key == egui::Key::Y)
                            || (modifiers.matches_logically(
                                egui::Modifiers::SHIFT | egui::Modifiers::COMMAND,
                            ) && *key == egui::Key::Z)
                        {
                            history_action = Some(true);
                            mode = FrameInputMode::NonCoalescingEdit;
                        } else if modifiers.matches_logically(egui::Modifiers::COMMAND)
                            && *key == egui::Key::Z
                        {
                            history_action = Some(false);
                            mode = FrameInputMode::NonCoalescingEdit;
                        } else if mode == FrameInputMode::Idle {
                            if *key == egui::Key::Enter {
                                mode = FrameInputMode::NonCoalescingEdit;
                            } else {
                                mode = FrameInputMode::TypingOrDelete;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        (input.time, mode, history_action)
    })
}

pub(super) fn evict_state(ctx: &egui::Context, id: egui::Id) {
    ctx.data_mut(|data| {
        data.remove::<TextEditState>(id);
        data.remove::<Arc<Mutex<DraftHistory>>>(id.with("draft_history"));
    });
}

pub(super) fn fits(text: &str) -> bool {
    if text.is_ascii() {
        text.len() <= super::INPUT_LIMIT
    } else {
        text.len() <= super::INPUT_LIMIT * 4
            && text.chars().take(super::INPUT_LIMIT + 1).count() <= super::INPUT_LIMIT
    }
}

impl TextBuffer for Buffer<'_> {
    fn is_mutable(&self) -> bool {
        true
    }

    fn as_str(&self) -> &str {
        self.text
    }

    fn insert_text(&mut self, text: &str, index: CharIndex) -> usize {
        if self.rejected || text.is_empty() {
            return 0;
        }
        let remaining = self.limit.saturating_sub(self.char_count);
        // The byte guard avoids scanning an arbitrarily large clipboard payload.
        let count = if text.len() > remaining.saturating_mul(4) {
            remaining.saturating_add(1)
        } else {
            text.chars().take(remaining.saturating_add(1)).count()
        };
        if count > remaining {
            self.rejected = true;
            return 0;
        }
        if count != 0 {
            let retained = (text.len() <= MAX_RETAINED_UNDO_BYTES).then_some(text);
            if !self.reserve_tx_bytes(retained.map_or(0, str::len)) {
                return 0;
            }
            let byte_idx = self.byte_index(index.0);
            self.tx_ops.push(TxOp::Insert {
                byte_idx,
                byte_len: text.len(),
                copied: retained.map(str::to_owned),
            });
            self.text.insert_str(byte_idx, text);
            self.char_count = self.char_count.saturating_add(count);
        }
        count
    }

    fn delete_char_range(&mut self, range: Range<CharIndex>) {
        if self.rejected || range.is_empty() {
            return;
        }
        let start = range.start.0.min(self.char_count);
        let end = range.end.0.min(self.char_count);
        if start >= end {
            return;
        }
        let byte_start = self.byte_index(start);
        let byte_end = self.byte_index(end);
        if byte_start >= byte_end {
            return;
        }
        if !self.reserve_tx_bytes(byte_end - byte_start) {
            return;
        }
        self.tx_ops.push(TxOp::Delete {
            byte_idx: byte_start,
            removed: self.text[byte_start..byte_end].to_owned(),
        });
        self.text.drain(byte_start..byte_end);
        self.char_count = self.char_count.saturating_sub(end - start);
    }

    fn clear(&mut self) {
        if self.rejected || self.text.is_empty() {
            return;
        }
        if !self.reserve_tx_bytes(self.text.len()) {
            return;
        }
        self.tx_ops.push(TxOp::Delete {
            byte_idx: 0,
            removed: self.text.clone(),
        });
        self.text.clear();
        self.char_count = 0;
    }

    fn replace_with(&mut self, text: &str) {
        if self.rejected || self.text.as_str() == text {
            return;
        }
        // Validate the whole replacement before computing its UTF-8 delta.
        if text.len() > self.limit.saturating_mul(4) {
            self.rejected = true;
            return;
        }
        let new_chars = text.chars().take(self.limit.saturating_add(1)).count();
        if new_chars > self.limit {
            self.rejected = true;
            return;
        }

        let (prefix, old_mid_end, new_mid_end) = crate::context::utf8_diff_bounds(self.text, text);
        let (prefix, old_mid_end, new_mid_end) =
            snap_diff_bounds_to_graphemes(self.text, text, prefix, old_mid_end, new_mid_end);
        let inserted = &text[prefix..new_mid_end];
        let retained = (inserted.len() <= MAX_RETAINED_UNDO_BYTES).then_some(inserted);
        // Rollback may replay only operations that reached the draft. Admit both
        // inverse records before copying either side of this replacement.
        if !self.reserve_tx_bytes(old_mid_end - prefix + retained.map_or(0, str::len)) {
            return;
        }
        if prefix < old_mid_end {
            self.tx_ops.push(TxOp::Delete {
                byte_idx: prefix,
                removed: self.text[prefix..old_mid_end].to_owned(),
            });
        }
        if !inserted.is_empty() {
            self.tx_ops.push(TxOp::Insert {
                byte_idx: prefix,
                byte_len: inserted.len(),
                copied: retained.map(str::to_owned),
            });
        }
        self.text.replace_range(prefix..old_mid_end, inserted);
        self.char_count = new_chars;
    }

    fn type_id(&self) -> TypeId {
        TypeId::of::<Buffer<'static>>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn edit_history(
        ctx: &egui::Context,
        id: egui::Id,
        text: &mut String,
        limit: usize,
        modifiers: egui::Modifiers,
    ) -> (bool, Option<CCursorRange>) {
        edit_key_with_time(ctx, id, text, limit, egui::Key::Z, modifiers, None)
    }

    fn edit_key_with_time(
        ctx: &egui::Context,
        id: egui::Id,
        text: &mut String,
        limit: usize,
        key: egui::Key,
        modifiers: egui::Modifiers,
        time: Option<f64>,
    ) -> (bool, Option<CCursorRange>) {
        let mut rejected = false;
        let mut cursor = None;
        let mut full_output = ctx.run_ui(
            egui::RawInput {
                time,
                events: [true, false]
                    .map(|pressed| egui::Event::Key {
                        key,
                        physical_key: None,
                        pressed,
                        repeat: false,
                        modifiers,
                    })
                    .into(),
                ..Default::default()
            },
            |ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    let mut buffer = Buffer::new(text, ui.ctx(), id, limit);
                    let mut output = egui::TextEdit::multiline(&mut buffer).id(id).show(ui);
                    rejected = buffer.finish(&mut output);
                    cursor = output.cursor_range;
                });
            },
        );
        full_output.textures_delta.clear();
        (rejected, cursor)
    }

    fn drive_text_edit_events(
        ctx: &egui::Context,
        id: egui::Id,
        text: &mut String,
        limit: usize,
        time: f64,
        events: Vec<egui::Event>,
    ) -> (bool, Option<CCursorRange>) {
        let mut rejected = false;
        let mut cursor = None;
        let mut full_output = ctx.run_ui(
            egui::RawInput {
                time: Some(time),
                events,
                ..Default::default()
            },
            |ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    let mut buffer = Buffer::new(text, ui.ctx(), id, limit);
                    let mut output = egui::TextEdit::multiline(&mut buffer).id(id).show(ui);
                    rejected = buffer.finish(&mut output);
                    cursor = output.cursor_range;
                });
            },
        );
        full_output.textures_delta.clear();
        (rejected, cursor)
    }

    #[test]
    fn rejected_whole_value_undo_and_redo_restore_selection_and_history() -> std::io::Result<()> {
        for redo in [false, true] {
            let ctx = egui::Context::default();
            let id = egui::Id::unique("whole-value-history");
            let selection =
                CCursorRange::two(egui::text::CCursor::new(0), egui::text::CCursor::new(3));
            let current = (selection, "e\u{301} 🌱".to_owned());
            let target = (
                CCursorRange::one(egui::text::CCursor::new(6)),
                "日本語🌱e\u{301}".to_owned(),
            );
            // A historical value fits the original limit of six characters.
            // Exercise both directions after the fixture reduces that limit.
            let (before, after) = if redo {
                (&current, &target)
            } else {
                (&target, &current)
            };
            let group = UndoGroup {
                ops: vec![
                    EditOp::Delete {
                        byte_idx: 0,
                        text: before.1.clone(),
                    },
                    EditOp::Insert {
                        byte_idx: 0,
                        text: after.1.clone(),
                    },
                ],
                before_cursor: Some(before.0),
                after_cursor: Some(after.0),
                timestamp: 0.0,
                byte_cost: before.1.len() + after.1.len(),
                coalesceable: false,
            };
            let mut text = current.1.clone();
            let mut state = {
                let buffer = Buffer::new(&mut text, &ctx, id, 6);
                let mut history = buffer
                    .history
                    .lock()
                    .map_err(|_| std::io::Error::other("Draft undo state poisoned"))?;
                if redo {
                    history.retained_bytes = group.byte_cost;
                    history.redo_stack.push(group);
                } else {
                    history.push_undo_group(group);
                }
                buffer.previous
            };
            state.cursor.set_char_range(Some(selection));
            state.store(&ctx, id);
            ctx.memory_mut(|memory| memory.request_focus(id));

            let forward = if redo {
                egui::Modifiers::COMMAND | egui::Modifiers::SHIFT
            } else {
                egui::Modifiers::COMMAND
            };
            let backward = if redo {
                egui::Modifiers::COMMAND
            } else {
                egui::Modifiers::COMMAND | egui::Modifiers::SHIFT
            };
            assert_eq!(
                edit_history(&ctx, id, &mut text, 5, forward),
                (true, Some(selection))
            );
            assert_eq!(text, current.1);
            let restored = TextEditState::load(&ctx, id)
                .ok_or_else(|| std::io::Error::other("Restored editor state missing"))?;
            assert_eq!(restored.cursor.char_range(), Some(selection));

            // Relax only the fixture's limit. The rejected action must remain
            // available, and its reverse must still restore the exact selection.
            assert_eq!(
                edit_history(&ctx, id, &mut text, 6, forward),
                (false, Some(target.0))
            );
            assert_eq!(text, target.1);
            assert_eq!(
                edit_history(&ctx, id, &mut text, 6, backward),
                (false, Some(selection))
            );
            assert_eq!(text, current.1);
        }
        Ok(())
    }

    #[test]
    fn draft_whole_replacements_keep_unicode_limits_and_atomic_rollback_bytes() {
        let ctx = egui::Context::default();
        let original = "e\u{301} 🌱";
        let mut text = original.to_owned();
        let mut buffer = Buffer::new(&mut text, &ctx, egui::Id::unique("replacement"), 5);

        buffer.replace_with(original);
        assert_eq!(buffer.insert_text("", CharIndex(0)), 0);
        assert!(!buffer.has_tx_changes(), "Unchanged input needs no delta");

        buffer.replace_with("日本語🌱e");
        assert_eq!(buffer.text.as_str(), "日本語🌱e");
        assert!(buffer.has_tx_changes());
        assert!(!buffer.rejected);

        buffer.replace_with("日本語🌱e\u{301}");
        buffer.clear();
        assert!(buffer.rejected);
        assert_eq!(buffer.text.as_str(), "日本語🌱e");
        buffer.rollback_tx();
        assert_eq!(buffer.text.as_str(), original);

        let mut text = original.to_owned();
        let mut buffer = Buffer::new(&mut text, &ctx, egui::Id::unique("clear"), 5);
        buffer.clear();
        buffer.clear();
        assert_eq!(buffer.text, "");
        assert!(buffer.has_tx_changes());
        buffer.replace_with("🌱e\u{301}");
        assert_eq!(buffer.text.as_str(), "🌱e\u{301}");
        buffer.rollback_tx();
        assert_eq!(buffer.text.as_str(), original);

        let mut text = original.to_owned();
        let mut buffer = Buffer::new(&mut text, &ctx, egui::Id::unique("rejected"), 5);
        buffer.replace_with("日本語🌱e\u{301}");
        assert!(buffer.rejected);
        assert_eq!(buffer.text.as_str(), original);
        assert!(
            !buffer.has_tx_changes(),
            "Rejected replacement changed no bytes"
        );
    }

    #[test]
    fn draft_replacement_admits_both_inverse_records_before_mutating() {
        let ctx = egui::Context::default();
        let limit = super::super::INPUT_LIMIT;
        let original = "🌱".repeat(limit);
        let remaining = MAX_TX_SCRATCH_BYTES - original.len();
        for extra in [0, 1] {
            let mut text = original.clone();
            let id = egui::Id::unique(("replace-at-scratch-limit", extra));
            let mut buffer = Buffer::new(&mut text, &ctx, id, limit);
            buffer.delete_char_range(CharIndex(limit - 1)..CharIndex(limit));
            let replacement = "x".repeat(remaining + extra);
            buffer.replace_with(&replacement);
            if extra == 0 {
                assert!(!buffer.rejected);
                assert_eq!(buffer.tx_bytes, MAX_TX_SCRATCH_BYTES);
                assert_eq!(buffer.text.as_str(), replacement);
            } else {
                assert!(buffer.rejected);
                assert_eq!(buffer.tx_ops.len(), 1);
                assert_eq!(buffer.tx_bytes, "🌱".len());
                assert_eq!(buffer.text.as_str(), &original[.."🌱".len() * (limit - 1)]);
            }
            buffer.rollback_tx();
            assert_eq!(buffer.text.as_str(), original);
            assert_eq!(buffer.char_count, limit);
        }
    }

    #[test]
    fn draft_navigation_preserves_inverse_edit_history() {
        let ctx = egui::Context::default();
        let id = egui::Id::unique("draft-navigation");
        let older = "Earlier café 🌱 draft";
        let current = "Earlier café 🌱 draft 界";
        let mut text = older.to_owned();
        ctx.memory_mut(|memory| memory.request_focus(id));
        let _ = drive_text_edit_events(
            &ctx,
            id,
            &mut text,
            100,
            0.0,
            vec![egui::Event::Paste(" 界".to_owned())],
        );
        assert_eq!(text, current);

        for key in [
            egui::Key::ArrowLeft,
            egui::Key::ArrowRight,
            egui::Key::ArrowUp,
            egui::Key::ArrowDown,
            egui::Key::Home,
            egui::Key::End,
            egui::Key::PageUp,
            egui::Key::PageDown,
            egui::Key::Escape,
        ] {
            let (rejected, _) = edit_key_with_time(
                &ctx,
                id,
                &mut text,
                100,
                key,
                egui::Modifiers::SHIFT | egui::Modifiers::CTRL,
                None,
            );
            assert!(!rejected);
            assert_eq!(text, current);
        }
        ctx.memory_mut(|memory| memory.request_focus(id));
        assert!(!edit_history(&ctx, id, &mut text, 100, egui::Modifiers::COMMAND).0);
        assert_eq!(text, older);
        assert!(
            !edit_history(
                &ctx,
                id,
                &mut text,
                100,
                egui::Modifiers::COMMAND | egui::Modifiers::SHIFT,
            )
            .0
        );
        assert_eq!(text, current);
    }

    #[test]
    fn draft_buffer_keeps_complete_unicode_at_limit_and_rejects_next_character() {
        let ctx = egui::Context::default();
        let mut text = "🌱".repeat(super::super::INPUT_LIMIT - 1);
        let mut buffer = Buffer::new(
            &mut text,
            &ctx,
            egui::Id::unique("draft"),
            super::super::INPUT_LIMIT,
        );
        assert_eq!(
            buffer.insert_text("界", CharIndex(super::super::INPUT_LIMIT - 1)),
            1
        );
        assert_eq!(
            buffer.insert_text("x", CharIndex(super::super::INPUT_LIMIT)),
            0
        );
        assert!(buffer.rejected);
        assert_eq!(buffer.text.chars().count(), super::super::INPUT_LIMIT);
    }

    #[test]
    fn draft_buffer_selection_overflow_retains_original_and_blocks_later_mutations() {
        let ctx = egui::Context::default();
        let mut text = "café 🌱 end".to_owned();
        let original = text.clone();
        let mut buffer = Buffer::new(&mut text, &ctx, egui::Id::unique("draft"), 12);
        buffer.delete_char_range(CharIndex(5)..CharIndex(6));
        assert_eq!(buffer.insert_text("oversized replacement", CharIndex(5)), 0);
        buffer.delete_char_range(CharIndex(0)..CharIndex(4));
        assert!(buffer.has_tx_changes());
        assert_eq!(buffer.text.as_str(), "café  end");
        buffer.rollback_tx();
        assert_eq!(buffer.text.as_str(), original);
    }

    #[test]
    fn inverse_op_history_undoes_redoes_and_rejects_oversized_restore() {
        let ctx = egui::Context::default();
        let id = egui::Id::unique("inverse-ops");
        let mut text = String::new();
        ctx.memory_mut(|mem| mem.request_focus(id));

        let _ = drive_text_edit_events(
            &ctx,
            id,
            &mut text,
            50,
            0.0,
            vec![egui::Event::Paste("Alpha".to_owned())],
        );
        let _ = drive_text_edit_events(
            &ctx,
            id,
            &mut text,
            50,
            2.0,
            vec![egui::Event::Paste(" café 🌱".to_owned())],
        );
        assert_eq!(text, "Alpha café 🌱");

        // Tight limit rejects redo if target exceeds limit, while preserving history.
        let (rejected, _) = edit_key_with_time(
            &ctx,
            id,
            &mut text,
            15,
            egui::Key::Z,
            egui::Modifiers::COMMAND,
            Some(3.0),
        );
        assert!(!rejected);
        assert_eq!(text, "Alpha");

        // Reject redo when limit is tightened below target length ("Alpha café 🌱" = 13 chars).
        let (rejected, _) = edit_key_with_time(
            &ctx,
            id,
            &mut text,
            6,
            egui::Key::Y,
            egui::Modifiers::COMMAND,
            Some(4.0),
        );
        assert!(rejected);
        assert_eq!(text, "Alpha");

        // Relaxing limit completes the redo cleanly.
        let (rejected, _) = edit_key_with_time(
            &ctx,
            id,
            &mut text,
            20,
            egui::Key::Z,
            egui::Modifiers::COMMAND | egui::Modifiers::SHIFT,
            Some(5.0),
        );
        assert!(!rejected);
        assert_eq!(text, "Alpha café 🌱");
    }

    #[test]
    fn inverse_op_history_evicts_oldest_at_one_mib_and_handles_ime_and_external_switch() {
        assert_eq!(MAX_RETAINED_UNDO_BYTES, 1_048_576);
        let mut direct_history = DraftHistory::default();
        for step in 0..4 {
            direct_history.push_undo_group(UndoGroup {
                ops: vec![EditOp::Insert {
                    byte_idx: step * 300 * 1024,
                    text: "a".repeat(300 * 1024),
                }],
                before_cursor: None,
                after_cursor: None,
                timestamp: f64::from(u32::try_from(step).unwrap_or(0)),
                byte_cost: 300 * 1024,
                coalesceable: false,
            });
        }
        assert!(direct_history.retained_bytes <= MAX_RETAINED_UNDO_BYTES);
        assert_eq!(direct_history.undo_stack.len(), 3);

        let ctx = egui::Context::default();
        let id = egui::Id::unique("budget-ime-switch");
        let test_budget = 4 * 1024;
        ctx.data_mut(|data| {
            data.insert_temp(
                id.with("draft_history"),
                Arc::new(Mutex::new(DraftHistory::with_budget(test_budget))),
            );
        });
        let mut text = String::new();
        ctx.memory_mut(|mem| mem.request_focus(id));

        // 4 x 1.2 KiB pastes = 4.8 KiB > 4 KiB test budget -> oldest group evicted
        // without paying multi-megabyte egui TextEdit layout cost.
        let chunk_1200 = "a".repeat(1200);
        for step in 0..4 {
            let _ = drive_text_edit_events(
                &ctx,
                id,
                &mut text,
                super::super::INPUT_LIMIT,
                f64::from(step * 2),
                vec![egui::Event::Paste(chunk_1200.clone())],
            );
        }
        let history_arc =
            ctx.data(|data| data.get_temp::<Arc<Mutex<DraftHistory>>>(id.with("draft_history")));
        if let Some(arc) = history_arc
            && let Ok(guard) = arc.lock()
        {
            assert!(guard.retained_bytes <= test_budget);
            assert!(guard.undo_stack.len() <= 3);
        }

        // External draft switch invalidates retained undo history cleanly.
        text = "Switched draft ".to_owned();
        let _ = drive_text_edit_events(&ctx, id, &mut text, 100, 10.0, Vec::new());

        // Multi-frame IME composition commits as a single atomic undo group.
        let _ = drive_text_edit_events(
            &ctx,
            id,
            &mut text,
            100,
            11.0,
            vec![egui::Event::Ime(egui::ImeEvent::Preedit {
                text: "ni".to_owned(),
                active_range_chars: None,
            })],
        );
        let _ = drive_text_edit_events(
            &ctx,
            id,
            &mut text,
            100,
            11.1,
            vec![egui::Event::Ime(egui::ImeEvent::Preedit {
                text: "你".to_owned(),
                active_range_chars: None,
            })],
        );
        let _ = drive_text_edit_events(
            &ctx,
            id,
            &mut text,
            100,
            11.2,
            vec![egui::Event::Ime(egui::ImeEvent::Commit("你好".to_owned()))],
        );
        assert_eq!(text, "Switched draft 你好");

        // One Ctrl+Z removes the entire committed IME phrase in a single group.
        let _ = edit_key_with_time(
            &ctx,
            id,
            &mut text,
            100,
            egui::Key::Z,
            egui::Modifiers::COMMAND,
            Some(12.0),
        );
        assert_eq!(text, "Switched draft ");

        // Earlier pre-switch paste history must not replay onto the switched draft.
        let _ = edit_key_with_time(
            &ctx,
            id,
            &mut text,
            100,
            egui::Key::Z,
            egui::Modifiers::COMMAND,
            Some(13.0),
        );
        assert_eq!(text, "Switched draft ");
    }

    #[test]
    fn draft_undo_followed_by_paste_in_one_frame_replaces_the_redo_branch() {
        let ctx = egui::Context::default();
        let id = egui::Id::unique("undo-then-paste");
        ctx.memory_mut(|memory| memory.request_focus(id));
        let mut text = String::new();
        let (rejected, _) = drive_text_edit_events(
            &ctx,
            id,
            &mut text,
            100,
            0.0,
            vec![egui::Event::Paste("first".into())],
        );
        assert!(!rejected);
        assert_eq!(text, "first");
        let (rejected, _) = drive_text_edit_events(
            &ctx,
            id,
            &mut text,
            100,
            1.0,
            vec![
                egui::Event::Key {
                    key: egui::Key::Z,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: egui::Modifiers::COMMAND,
                },
                egui::Event::Paste("second 🌱".into()),
            ],
        );
        assert!(!rejected);
        assert_eq!(text, "second 🌱");
        let redo = egui::Modifiers::COMMAND | egui::Modifiers::SHIFT;
        assert!(!edit_history(&ctx, id, &mut text, 100, redo).0);
        assert_eq!(text, "second 🌱");
        assert!(!edit_history(&ctx, id, &mut text, 100, egui::Modifiers::COMMAND).0);
        assert!(text.is_empty());
        assert!(!edit_history(&ctx, id, &mut text, 100, redo).0);
        assert_eq!(text, "second 🌱");
    }

    #[test]
    fn undo_marks_response_changed_and_evict_clears_retained_state() {
        use egui_kittest::Harness;

        struct Fixture {
            text: String,
            changed: bool,
            mutated: bool,
            rejected: bool,
        }

        let id = egui::Id::unique("undo-marks-changed");
        let mut harness = Harness::builder().with_size([320.0, 120.0]).build_ui_state(
            move |ui, fixture: &mut Fixture| {
                let mut buffer = Buffer::new(&mut fixture.text, ui.ctx(), id, 256);
                let mut output = egui::TextEdit::multiline(&mut buffer)
                    .id(id)
                    .desired_width(f32::INFINITY)
                    .show(ui);
                output.response.response.clone().accessible_name("Draft");
                fixture.mutated = buffer.was_mutated();
                fixture.rejected = buffer.finish(&mut output);
                fixture.changed |= output.response.response.changed();
            },
            Fixture {
                text: String::new(),
                changed: false,
                mutated: false,
                rejected: false,
            },
        );
        harness.ctx.memory_mut(|mem| mem.request_focus(id));
        harness
            .input_mut()
            .events
            .push(egui::Event::Paste("Hello".to_owned()));
        harness.step();
        assert_eq!(harness.state().text, "Hello");
        assert!(harness.state().changed);

        harness.state_mut().changed = false;
        harness.input_mut().time = Some(2.0);
        harness.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::Z);
        harness.step();
        assert_eq!(harness.state().text, "");
        assert!(
            harness.state().changed,
            "undo via DraftHistory must mark TextEdit response changed"
        );

        // Redo survives a later rejected paste even though both arrive in one frame.
        harness.state_mut().changed = false;
        harness.input_mut().time = Some(3.0);
        harness.input_mut().events.extend([
            egui::Event::Key {
                key: egui::Key::Z,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::COMMAND | egui::Modifiers::SHIFT,
            },
            egui::Event::Paste("x".repeat(257)),
        ]);
        harness.step();
        assert_eq!(harness.state().text, "Hello");
        assert!(harness.state().rejected);
        assert!(harness.state().mutated);
        assert!(harness.state().changed);

        evict_state(&harness.ctx, id);
        assert!(TextEditState::load(&harness.ctx, id).is_none());
        assert!(
            harness
                .ctx
                .data(|d| d.get_temp::<Arc<Mutex<DraftHistory>>>(id.with("draft_history")))
                .is_none()
        );
    }

    #[test]
    fn replace_with_snaps_undo_ops_to_grapheme_boundaries_for_undo_and_redo() -> std::io::Result<()>
    {
        let cases = [
            ("e\u{0301}", "e\u{0302}", "e\u{0301}", "e\u{0302}"),
            ("hi e\u{0301}!", "hi e\u{0302}!", "e\u{0301}", "e\u{0302}"),
            ("a\u{0301}!", "b\u{0301}!", "a\u{0301}", "b\u{0301}"),
            ("👨‍👩‍👧", "👨‍👩‍👦", "👨‍👩‍👧", "👨‍👩‍👦"),
            ("hi 👨‍👩‍👧!", "hi 👨‍👩‍👦!", "👨‍👩‍👧", "👨‍👩‍👦"),
        ];
        for (idx, (before, after, expected_deleted, expected_inserted)) in
            cases.into_iter().enumerate()
        {
            let ctx = egui::Context::default();
            let id = egui::Id::unique(("grapheme-replace-with", idx));
            ctx.memory_mut(|memory| memory.request_focus(id));

            let mut text = before.to_owned();
            {
                let mut buffer = Buffer::new(&mut text, &ctx, id, 100);
                buffer.replace_with(after);
                assert!(!buffer.rejected);
                assert_eq!(buffer.text.as_str(), after);

                let history = Arc::clone(&buffer.history);
                let mut guard = history
                    .lock()
                    .map_err(|_| std::io::Error::other("Draft undo state poisoned"))?;
                buffer.commit_to_history(&mut guard, None, None);
                guard.fingerprint =
                    Some(TextFingerprint::from_text(buffer.text, buffer.char_count));
                let last = guard
                    .undo_stack
                    .back()
                    .ok_or_else(|| std::io::Error::other("Missing committed undo group"))?;
                assert_eq!(
                    last.ops,
                    vec![
                        EditOp::Delete {
                            byte_idx: before
                                .find(expected_deleted)
                                .ok_or_else(|| std::io::Error::other("Missing deleted span"))?,
                            text: expected_deleted.to_owned(),
                        },
                        EditOp::Insert {
                            byte_idx: after
                                .find(expected_inserted)
                                .ok_or_else(|| std::io::Error::other("Missing inserted span"))?,
                            text: expected_inserted.to_owned(),
                        },
                    ]
                );
            }

            assert!(!edit_history(&ctx, id, &mut text, 100, egui::Modifiers::COMMAND).0);
            assert_eq!(text, before);

            let redo = egui::Modifiers::COMMAND | egui::Modifiers::SHIFT;
            assert!(!edit_history(&ctx, id, &mut text, 100, redo).0);
            assert_eq!(text, after);
        }
        Ok(())
    }
}
