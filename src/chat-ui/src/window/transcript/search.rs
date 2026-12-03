//! Plain-text find state. Only visible message bodies participate, never reasoning.
use super::{Message, egui};
use std::{
    borrow::Cow,
    collections::{BTreeMap, btree_map::Entry},
    ops::Range,
};
#[cfg(test)]
mod performance_tests;
mod shortcuts;

const MAX_MATCHES: usize = 10_000;

#[derive(Clone, PartialEq, Eq)]
pub(super) struct Match {
    pub(super) message: u64,
    pub(super) range: Range<usize>,
}

#[derive(Default, PartialEq, Eq)]
enum Visibility {
    #[default]
    Closed,
    Open,
    Focus,
}

#[derive(Default, PartialEq, Eq)]
enum Refresh {
    #[default]
    Clean,
    Tail,
    Full,
}

struct CachedMatches {
    // A full refresh flips the epoch, marks visited entries and drops the rest.
    // Only one epoch survives retain(), so a boolean needs no wraparound case.
    epoch: bool,
    // Streaming appends preserve an entry; replacement explicitly removes it.
    // Restored transcripts start with a fresh Search.
    body_bytes: usize,
    ranges: Vec<Range<usize>>,
    // Only the changing tail retains query-sized continuation scratch.
    continuation: Option<FoldedMatcher>,
}

impl CachedMatches {
    fn scan(body: &str, query: &str, tail: bool) -> (Self, usize) {
        let mut matcher = FoldedMatcher::new(query.as_bytes());
        let mut ranges = Vec::new();
        let scanned = matcher.extend(body, 0, &mut ranges);
        (
            Self {
                epoch: false,
                body_bytes: body.len(),
                ranges,
                continuation: tail.then_some(matcher),
            },
            scanned,
        )
    }
}

#[derive(Default)]
pub(super) struct Search {
    visibility: Visibility,
    pub(super) query: String,
    pub(super) matches: Vec<Match>,
    pub(super) active: usize,
    pub(super) revision: u64,
    pub(super) target: Option<Match>,
    pub(super) latest: bool,
    pending_refresh: Refresh,
    limited: bool,
    cached_query: String,
    // Independent of navigation/result revisions: completed highlights remain
    // valid when only selection or the streaming tail changes.
    pub(super) query_revision: u64,
    cached_messages: BTreeMap<u64, CachedMatches>,
    cache_epoch: bool,
    ime_composing: bool,
    #[cfg(test)]
    scanned_messages: usize,
    #[cfg(test)]
    scanned_bytes: usize,
    #[cfg(test)]
    rebuilt_cache_entries: usize,
    #[cfg(test)]
    copied_matches: usize,
}

impl Search {
    pub(super) const fn is_open(&self) -> bool {
        !matches!(self.visibility, Visibility::Closed)
    }

    pub(super) const fn focus(&mut self) {
        self.visibility = Visibility::Focus;
    }

    pub(super) fn sync_query(&mut self, query: &str, messages: &[Message]) {
        if query.is_empty() {
            if self.visibility == Visibility::Closed && self.query.is_empty() {
                return;
            }
            self.visibility = Visibility::Closed;
            self.query.clear();
            self.query_changed(messages);
            return;
        }
        self.visibility = Visibility::Open;
        if self.query != query {
            query.clone_into(&mut self.query);
            self.query_changed(messages);
        }
    }

    pub(super) fn query_changed(&mut self, messages: &[Message]) {
        self.active = 0;
        self.matches.clear();
        self.latest = false;
        self.invalidate();
        self.revision = self.revision.wrapping_add(1);
        self.refresh(messages);
        self.target = self.matches.first().cloned();
    }

    pub(super) const fn invalidate(&mut self) {
        self.pending_refresh = Refresh::Full;
    }

    // Appending answer bytes preserves every existing match and cache entry.
    // Structural changes, replacement and query changes still invalidate fully.
    pub(super) const fn appended(&mut self) {
        if matches!(self.pending_refresh, Refresh::Clean) {
            self.pending_refresh = Refresh::Tail;
        }
    }

    pub(super) fn replaced(&mut self, message: u64) {
        self.cached_messages.remove(&message);
        self.invalidate();
    }

    pub(super) fn refresh(&mut self, messages: &[Message]) {
        if self.pending_refresh == Refresh::Clean {
            return;
        }
        let tail = self.pending_refresh == Refresh::Tail;
        self.pending_refresh = Refresh::Clean;
        if tail && self.extend_tail(messages) {
            return;
        }
        let old_matches = std::mem::take(&mut self.matches);
        let previous = old_matches.get(self.active).cloned();
        self.limited = false;
        if self.query.is_empty() {
            if !self.cached_query.is_empty() {
                self.query_revision = self.query_revision.wrapping_add(1);
            }
            self.cached_query.clear();
            self.cached_messages.clear();
        } else {
            // Streaming bodies fold each scalar independently; contextual
            // string lowercasing (for example final sigma) must not change the
            // query's matching convention.
            self.sync_cached_query();
            self.cache_epoch = !self.cache_epoch;
            let epoch = self.cache_epoch;
            for message in messages {
                let tail = messages.last().is_some_and(|last| last.id == message.id);
                let cached = match self.cached_messages.entry(message.id) {
                    Entry::Occupied(entry) => entry.into_mut(),
                    Entry::Vacant(entry) => {
                        let (cached, scanned) =
                            CachedMatches::scan(&message.body, &self.cached_query, tail);
                        #[cfg(test)]
                        {
                            self.rebuilt_cache_entries += 1;
                            self.scanned_messages += 1;
                            self.scanned_bytes += scanned;
                        }
                        let _ = scanned;
                        entry.insert(cached)
                    }
                };
                if cached.body_bytes != message.body.len() {
                    let scanned = if tail
                        && cached.body_bytes < message.body.len()
                        && let Some(matcher) = &mut cached.continuation
                    {
                        matcher.extend(
                            &message.body[cached.body_bytes..],
                            cached.body_bytes,
                            &mut cached.ranges,
                        )
                    } else {
                        let (fresh, scanned) =
                            CachedMatches::scan(&message.body, &self.cached_query, tail);
                        *cached = fresh;
                        #[cfg(test)]
                        {
                            self.rebuilt_cache_entries += 1;
                        }
                        scanned
                    };
                    cached.body_bytes = message.body.len();
                    #[cfg(test)]
                    {
                        self.scanned_messages += 1;
                        self.scanned_bytes += scanned;
                    }
                    let _ = scanned;
                }
                if !tail {
                    cached.continuation = None;
                }
                cached.epoch = epoch;
                for range in &cached.ranges {
                    if self.matches.len() == MAX_MATCHES {
                        self.limited = true;
                        break;
                    }
                    self.matches.push(Match {
                        message: message.id,
                        range: range.clone(),
                    });
                    #[cfg(test)]
                    {
                        self.copied_matches += 1;
                    }
                }
                if self.limited {
                    break;
                }
            }
            // Also discard entries after a saturated prefix. They were not
            // visited and cannot own a valid continuation for the next append.
            self.cached_messages
                .retain(|_, cached| cached.epoch == epoch);
        }
        self.reconcile_selection(previous.as_ref());
        if old_matches != self.matches {
            self.revision = self.revision.wrapping_add(1);
        }
    }

    fn sync_cached_query(&mut self) {
        if !self
            .cached_query
            .chars()
            .eq(self.query.chars().flat_map(char::to_lowercase))
        {
            self.query_revision = self.query_revision.wrapping_add(1);
            self.cached_messages.clear();
            self.cached_query.clear();
            self.cached_query
                .extend(self.query.chars().flat_map(char::to_lowercase));
        }
    }

    fn reconcile_selection(&mut self, previous: Option<&Match>) {
        self.active = previous
            .and_then(|previous| self.matches.iter().position(|found| found == previous))
            .unwrap_or_else(|| self.active.min(self.matches.len().saturating_sub(1)));
        // A queued scroll can outlive replacement or prefix eviction. Only
        // current results own valid UTF-8 offsets into the current bodies.
        if self
            .target
            .as_ref()
            .is_some_and(|target| !self.matches.contains(target))
        {
            self.target = None;
        }
    }

    // No completed-message walk, map reconstruction or result-prefix copy is
    // needed for ordinary streamed appends. The matcher's continuation can
    // finish a match that started before this append, but never changes an
    // already emitted nonoverlapping range.
    fn extend_tail(&mut self, messages: &[Message]) -> bool {
        if self.query.is_empty() || self.limited {
            return true;
        }
        let Some(message) = messages.last() else {
            return false;
        };
        let Some(cached) = self.cached_messages.get_mut(&message.id) else {
            return false;
        };
        let Some(matcher) = &mut cached.continuation else {
            return false;
        };
        if cached.body_bytes > message.body.len() {
            return false;
        }
        if cached.body_bytes == message.body.len() {
            return true;
        }
        let previous_ranges = cached.ranges.len();
        let scanned = matcher.extend(
            &message.body[cached.body_bytes..],
            cached.body_bytes,
            &mut cached.ranges,
        );
        cached.body_bytes = message.body.len();
        #[cfg(test)]
        {
            self.scanned_messages += 1;
            self.scanned_bytes += scanned;
        }
        let _ = scanned;
        let previous_matches = self.matches.len();
        for range in &cached.ranges[previous_ranges..] {
            if self.matches.len() == MAX_MATCHES {
                self.limited = true;
                break;
            }
            self.matches.push(Match {
                message: message.id,
                range: range.clone(),
            });
            #[cfg(test)]
            {
                self.copied_matches += 1;
            }
        }
        if self.matches.len() != previous_matches {
            self.revision = self.revision.wrapping_add(1);
        }
        true
    }

    fn navigate(&mut self, backwards: bool) {
        if self.matches.is_empty() {
            return;
        }
        self.active = if backwards {
            self.active.checked_sub(1).unwrap_or(self.matches.len() - 1)
        } else {
            (self.active + 1) % self.matches.len()
        };
        self.target = self.matches.get(self.active).cloned();
        self.revision = self.revision.wrapping_add(1);
    }

    pub(super) fn bar(&mut self, ui: &mut egui::Ui, messages: &[Message]) -> bool {
        if self.visibility == Visibility::Closed {
            return false;
        }
        let accepts_input =
            ui.is_enabled() && ui.memory(|memory| memory.allows_interaction(ui.layer_id()));
        let close = ui
            .scope(|ui| {
                ui.spacing_mut().button_padding = egui::vec2(10.0, 4.0);
                ui.spacing_mut().interact_size.y = 32.0;
                ui.horizontal_wrapped(|ui| {
                    let field_id = ui.make_persistent_id("find-query");
                    let enter_navigation = if accepts_input {
                        self.take_enter_navigation(ui.ctx(), field_id)
                    } else {
                        None
                    };
                    let input = ui
                        .add(
                            egui::TextEdit::singleline(&mut self.query)
                                .id(field_id)
                                .return_key(None)
                                .hint_text("Find in conversation")
                                .desired_width(190.0)
                                .char_limit(256),
                        )
                        .accessible_name("Find in conversation");
                    if accepts_input && self.visibility == Visibility::Focus {
                        input.request_focus();
                        self.visibility = Visibility::Open;
                    }
                    if input.changed() {
                        self.query_changed(messages);
                    }
                    self.refresh(messages);
                    if let Some(backwards) = enter_navigation {
                        self.navigate(backwards);
                    }
                    let count = self.matches.len();
                    let (label, label_color): (Cow<'static, str>, egui::Color32) = if count == 0 {
                        if self.query.is_empty() {
                            (
                                Cow::Borrowed("Message text only"),
                                ui.visuals().weak_text_color(),
                            )
                        } else {
                            (Cow::Borrowed("No matches"), ui.visuals().warn_fg_color)
                        }
                    } else {
                        (
                            Cow::Owned(format!(
                                "{} of {count}{}",
                                self.active + 1,
                                if self.limited { "+" } else { "" }
                            )),
                            ui.visuals().text_color(),
                        )
                    };
                    ui.label(
                        egui::RichText::new(label.as_ref())
                            .small()
                            .color(label_color),
                    );
                    let (previous, next, close_response) = ui
                        .scope(|ui| {
                            ui.spacing_mut().interact_size = egui::Vec2::splat(30.0);
                            ui.spacing_mut().button_padding = egui::Vec2::ZERO;
                            let previous = ui
                                .add_enabled(
                                    count > 0,
                                    crate::window::controls::quiet_button(())
                                        .min_size(egui::Vec2::splat(30.0))
                                        .corner_radius(8),
                                )
                                .accessible_name("Previous match")
                                .on_hover_text("Previous match · Shift+F3")
                                .on_hover_cursor(egui::CursorIcon::PointingHand);
                            let prev_color = ui.style().interact(&previous).fg_stroke.color;
                            crate::window::icons::paint_chevron(
                                ui,
                                previous.rect,
                                prev_color,
                                crate::window::icons::ChevronDir::Up,
                            );
                            let next = ui
                                .add_enabled(
                                    count > 0,
                                    crate::window::controls::quiet_button(())
                                        .min_size(egui::Vec2::splat(30.0))
                                        .corner_radius(8),
                                )
                                .accessible_name("Next match")
                                .on_hover_text("Next match · F3")
                                .on_hover_cursor(egui::CursorIcon::PointingHand);
                            let next_color = ui.style().interact(&next).fg_stroke.color;
                            crate::window::icons::paint_chevron(
                                ui,
                                next.rect,
                                next_color,
                                crate::window::icons::ChevronDir::Down,
                            );
                            let close_response = ui
                                .add(
                                    crate::window::controls::quiet_button("")
                                        .min_size(egui::Vec2::splat(30.0)),
                                )
                                .accessible_name("Close find")
                                .on_hover_text("Close find · Escape")
                                .on_hover_cursor(egui::CursorIcon::PointingHand);
                            let close_color = ui.style().interact(&close_response).fg_stroke.color;
                            crate::window::controls::paint_close_icon(
                                ui,
                                close_response.rect,
                                close_color,
                            );
                            (previous, next, close_response)
                        })
                        .inner;
                    let nav = if previous.clicked() {
                        Some(true)
                    } else if next.clicked() {
                        Some(false)
                    } else if accepts_input {
                        ui.input_mut(|input| {
                            if input.consume_key(egui::Modifiers::SHIFT, egui::Key::F3) {
                                Some(true)
                            } else if input.consume_key(egui::Modifiers::NONE, egui::Key::F3) {
                                Some(false)
                            } else {
                                None
                            }
                        })
                    } else {
                        None
                    };
                    if let Some(backwards) = nav {
                        self.navigate(backwards);
                    }
                    let close = close_response.clicked();
                    if close {
                        self.close();
                    }
                    close
                })
                .inner
            })
            .inner;
        ui.add_space(4.0);
        ui.separator();
        close
    }
}

#[cfg(test)]
fn find_ranges(body: &str, query: &str) -> Vec<Range<usize>> {
    if query.is_empty() {
        return Vec::new();
    }
    let mut matcher = FoldedMatcher::new(query.as_bytes());
    let mut ranges = Vec::new();
    matcher.extend(body, 0, &mut ranges);
    ranges
}

// KMP keeps matching work linear even for repeated prefixes. Both scratch
// vectors depend on the query length, never the retained message length.
struct FoldedMatcher {
    query: Vec<u8>,
    fallback: Vec<usize>,
    starts: Vec<usize>,
    next: usize,
    matched: usize,
}

impl FoldedMatcher {
    fn new(query: &[u8]) -> Self {
        let mut fallback = vec![0; query.len()];
        let mut matched = 0;
        for index in 1..query.len() {
            while matched > 0 && query[index] != query[matched] {
                matched = fallback[matched - 1];
            }
            if query[index] == query[matched] {
                matched += 1;
            }
            fallback[index] = matched;
        }
        Self {
            query: query.to_vec(),
            fallback,
            starts: vec![0; query.len()],
            next: 0,
            matched: 0,
        }
    }

    fn extend(&mut self, body: &str, offset: usize, ranges: &mut Vec<Range<usize>>) -> usize {
        if ranges.len() > MAX_MATCHES {
            return 0;
        }
        if body.is_ascii() {
            let bytes = body.as_bytes();
            let first_lower = self.query[0];
            if first_lower.is_ascii() {
                let first_upper = if first_lower.is_ascii_alphabetic() {
                    first_lower.to_ascii_uppercase()
                } else {
                    first_lower
                };
                let mut index = 0;
                while index < bytes.len() {
                    if self.matched == 0 {
                        let Some(found) =
                            memchr::memchr2(first_lower, first_upper, &bytes[index..])
                        else {
                            break;
                        };
                        index += found;
                    }
                    let byte = bytes[index];
                    if self.push(
                        byte.to_ascii_lowercase(),
                        offset + index,
                        offset + index + 1,
                        ranges,
                    ) {
                        return index + 1;
                    }
                    index += 1;
                }
            } else {
                for (start, byte) in bytes.iter().copied().enumerate() {
                    if self.matched == 0 {
                        break;
                    }
                    if self.push(
                        byte.to_ascii_lowercase(),
                        offset + start,
                        offset + start + 1,
                        ranges,
                    ) {
                        return start + 1;
                    }
                }
            }
        } else {
            // Preserve scalar lowercasing and original UTF-8 highlight bounds,
            // including matches that cross successive streamed append calls.
            for (start, character) in body.char_indices() {
                let end = start + character.len_utf8();
                for lower in character.to_lowercase() {
                    let mut encoded = [0; 4];
                    for &byte in lower.encode_utf8(&mut encoded).as_bytes() {
                        if self.push(byte, offset + start, offset + end, ranges) {
                            return end;
                        }
                    }
                }
            }
        }
        body.len()
    }

    // True means the global result limit's one-match lookahead is complete.
    fn push(&mut self, byte: u8, start: usize, end: usize, ranges: &mut Vec<Range<usize>>) -> bool {
        self.starts[self.next] = start;
        self.next += 1;
        if self.next == self.query.len() {
            self.next = 0;
        }
        while self.matched > 0 && byte != self.query[self.matched] {
            self.matched = self.fallback[self.matched - 1];
        }
        if byte == self.query[self.matched] {
            self.matched += 1;
        }
        if self.matched == self.query.len() {
            let range = self.starts[self.next]..end;
            if ranges
                .last()
                .is_none_or(|previous| previous.end <= range.start)
            {
                ranges.push(range);
            }
            // match_indices consumes each folded match before searching again,
            // even when two matches map to the same expanded source scalar.
            self.matched = 0;
        }
        ranges.len() > MAX_MATCHES
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::window::transcript::{Role, Transcript};

    #[test]
    fn unicode_find_preserves_original_boundaries_and_excludes_reasoning() {
        let mut transcript = Transcript::default();
        transcript.push(Role::User, "Élan İ 界 🌱 éLAN".to_owned());
        transcript.push(Role::Assistant, "Visible answer".to_owned());
        transcript.append("secret Élan", true);
        let mut search = Search {
            query: "ÉLAN".to_owned(),
            ..Search::default()
        };
        search.invalidate();
        search.refresh(&transcript.messages);
        assert_eq!(search.matches.len(), 2);
        assert_eq!(
            &transcript.messages[0].body[search.matches[0].range.clone()],
            "Élan"
        );
        assert_eq!(
            &transcript.messages[0].body[search.matches[1].range.clone()],
            "éLAN"
        );
        assert_eq!(find_ranges("İ", "i"), vec![0..2]);
        assert_eq!(find_ranges("界🌱界", "界"), vec![0..3, 7..10]);
        search.navigate(true);
        assert_eq!(search.active, 1);
        search.navigate(false);
        assert_eq!(search.active, 0);
        transcript.append(" ÉLAN", false);
        search.invalidate();
        search.refresh(&transcript.messages);
        assert_eq!(search.matches.len(), 3);
        assert_eq!(search.active, 0);
    }
}
