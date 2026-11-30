//! Lazy variable-height measurement with one shared budget per egui frame.
//!
//! Galleys remain indivisible so native selection and source offsets survive.
//! The byte allowance admits one oversized message alone; it is an amortization
//! target, not a hard glyph-work bound for a single existing bounded message.
use super::{
    HighlightKey, MESSAGE_ACTION_SIZE, MESSAGE_CONTENT_GAP, MESSAGE_GAP, MESSAGE_INSET,
    MessageControls, Transcript, egui,
};
use std::ops::Range;

const MAX_LAYOUTS_PER_FRAME: usize = 8;
const LAYOUT_BYTES_PER_FRAME: usize = 256 * 1024;
const ACTIVE_SCROLL_MAX_SPARE_LAYOUTS: usize = 2;
const ACTIVE_SCROLL_MAX_SPARE_BYTES: usize = 32 * 1024;
const OFFSET_SETTLE_EPSILON: f32 = 0.01;

#[derive(Default)]
struct Budget {
    frame: Option<u64>,
    layouts: usize,
    bytes: usize,
}

impl Budget {
    fn begin(&mut self, frame: u64) {
        if self.frame != Some(frame) {
            self.frame = Some(frame);
            self.layouts = 0;
            self.bytes = 0;
        }
    }

    const fn full(&self) -> bool {
        self.layouts >= MAX_LAYOUTS_PER_FRAME
    }

    const fn admit(&mut self, bytes: usize) -> bool {
        if self.full()
            || (self.layouts != 0 && self.bytes.saturating_add(bytes) > LAYOUT_BYTES_PER_FRAME)
        {
            return false;
        }
        self.layouts += 1;
        self.bytes = self.bytes.saturating_add(bytes);
        true
    }
}

#[derive(Clone)]
struct Anchor {
    message: u64,
    // A retained active Find result anchors its exact source position. Ordinary
    // reading anchors the first visible message top, including a partial row.
    // Keep its content position so unchanged geometry yields an exact zero delta.
    matched: Option<Range<usize>>,
    position: f32,
}

struct Observation {
    offset: f32,
    height: f32,
    total: f32,
    anchor: Anchor,
    bottom: bool,
}

#[derive(Default)]
pub(super) struct Viewport {
    observation: Option<Observation>,
    budget: Budget,
    last_scroll_dir: f32,
    pub(super) rows: Vec<Row>,
}

struct ViewportSlice {
    offset: f32,
    height: f32,
    gap: f32,
    anchor: usize,
}

pub(super) struct Row {
    matches: Range<usize>,
    highlights: HighlightKey,
    selected: Option<Range<usize>>,
    extra_height: f32,
    pub(super) height: f32,
    pub(super) ready: bool,
}

fn position(rows: &[Row], index: usize, gap: f32) -> f32 {
    rows[..index].iter().map(|row| row.height + gap).sum()
}

fn first_visible(rows: &[Row], offset: f32, gap: f32) -> usize {
    let mut top = 0.0;
    rows.iter()
        .position(|row| {
            let visible = top + row.height > offset;
            top += row.height + gap;
            visible
        })
        .unwrap_or_else(|| rows.len().saturating_sub(1))
}

impl Transcript {
    pub(super) fn prepare_layout(
        &mut self,
        ui: &egui::Ui,
        width: f32,
        viewport: egui::Rect,
        controls: Option<&MessageControls<'_>>,
        rows: &mut Vec<Row>,
    ) -> f32 {
        let body_width = 2.0_f32.mul_add(-MESSAGE_INSET.x, width);
        self.layout_rows(controls, rows);
        if rows.is_empty() {
            self.viewport.observation = None;
            return 0.0;
        }
        let style = super::LayoutStyleKey::from_ui(ui, body_width);
        self.viewport.budget.begin(ui.ctx().cumulative_frame_nr());
        let gap = MESSAGE_GAP.max(ui.spacing().item_spacing.y);
        // ScrollArea rounds the painted content origin to physical pixels.
        // Its supplied viewport retains the exact logical scroll offset.
        let offset = viewport.top().max(0.0);
        let viewport_height = (viewport.bottom() - offset).max(0.0);
        let scroll_delta = self
            .viewport
            .observation
            .as_ref()
            .map_or(0.0, |previous| offset - previous.offset);
        let (input_scrolling, smooth_y) = ui.input(|input| {
            (
                input.is_scrolling() || input.smooth_scroll_delta().y != 0.0,
                input.smooth_scroll_delta().y,
            )
        });
        if scroll_delta.abs() >= OFFSET_SETTLE_EPSILON {
            self.viewport.last_scroll_dir = scroll_delta.signum();
        } else if smooth_y != 0.0 {
            self.viewport.last_scroll_dir = (-smooth_y).signum();
        }
        let scrolling_up = scroll_delta < -OFFSET_SETTLE_EPSILON || smooth_y > 0.0;
        let active_scroll = input_scrolling || scroll_delta.abs() >= OFFSET_SETTLE_EPSILON;
        let old_total = position(rows, rows.len(), gap);
        let anchor = self.layout_anchor(rows, offset, viewport_height, gap);
        let follow_bottom = offset > 0.0
            && !scrolling_up
            && scroll_delta >= -OFFSET_SETTLE_EPSILON
            && self
                .viewport
                .observation
                .as_ref()
                .filter(|previous| (previous.offset - offset).abs() < OFFSET_SETTLE_EPSILON)
                .map_or(old_total - offset <= viewport_height + 2.0, |previous| {
                    previous.bottom
                });
        let navigating = self.search.target.is_some() || self.search.latest;
        self.measure_rows(
            ui,
            style,
            rows,
            ViewportSlice {
                offset,
                height: viewport_height,
                gap,
                anchor: anchor.0,
            },
            active_scroll,
        );
        let total = position(rows, rows.len(), gap);
        let anchor_position = position(rows, anchor.0, gap)
            + self
                .find_anchor_offset(anchor.0, anchor.1.matched.as_ref())
                .unwrap_or(0.0);
        let movement = if follow_bottom {
            self.viewport
                .observation
                .as_ref()
                .filter(|previous| (previous.offset - offset).abs() < OFFSET_SETTLE_EPSILON)
                .map_or(total - old_total, |previous| {
                    total - previous.total + previous.height - viewport_height
                })
        } else {
            anchor_position - anchor.1.position
        };
        let correction = if navigating || movement == 0.0 {
            0.0
        } else {
            (offset + movement).clamp(0.0, (total - viewport_height).max(0.0)) - offset
        };
        let corrected_offset = offset + correction;
        // Earlier measurements can shrink and expose rows that were offscreen
        // when priorities were chosen. Refine those estimates on the next frame
        // even when none of the old visible rows exhausted the job budget.
        if visible_pending(rows, corrected_offset, viewport_height, gap) {
            ui.ctx().request_repaint();
        }
        self.viewport.observation = (!navigating).then_some(Observation {
            offset: corrected_offset,
            height: viewport_height,
            total,
            anchor: Anchor {
                position: anchor_position,
                ..anchor.1
            },
            bottom: !scrolling_up
                && scroll_delta >= -OFFSET_SETTLE_EPSILON
                && total - corrected_offset <= viewport_height + 2.0
                && (scroll_delta >= OFFSET_SETTLE_EPSILON
                    || self
                        .viewport
                        .observation
                        .as_ref()
                        .is_none_or(|previous| previous.bottom)),
        });
        correction
    }

    fn layout_anchor(
        &self,
        rows: &[Row],
        offset: f32,
        viewport_height: f32,
        gap: f32,
    ) -> (usize, Anchor) {
        let previous = self.viewport.observation.as_ref().filter(|previous| {
            // Actual wheel/drag/navigation movement chooses a new anchor.
            (previous.offset - offset).abs() < OFFSET_SETTLE_EPSILON
        });
        previous
            .and_then(|previous| {
                self.messages
                    .iter()
                    .position(|message| message.id == previous.anchor.message)
                    .filter(|&index| {
                        previous.anchor.matched.is_none()
                            || previous.anchor.matched == rows[index].selected
                    })
                    .map(|index| (index, previous.anchor.clone()))
            })
            .unwrap_or_else(|| {
                let active = rows
                    .iter()
                    .position(|row| row.selected.is_some())
                    .filter(|&index| {
                        let row = &rows[index];
                        let top = position(rows, index, gap);
                        self.find_anchor_offset(index, row.selected.as_ref())
                            .is_some_and(|local| {
                                let point = top + local;
                                point >= offset && point <= offset + viewport_height
                            })
                    });
                let index = active.unwrap_or_else(|| first_visible(rows, offset, gap));
                let matched = active.and_then(|index| rows[index].selected.clone());
                let local = self
                    .find_anchor_offset(index, matched.as_ref())
                    .unwrap_or(0.0);
                (
                    index,
                    Anchor {
                        message: self.messages[index].id,
                        matched,
                        position: position(rows, index, gap) + local,
                    },
                )
            })
    }

    fn measure_row(
        &mut self,
        ui: &egui::Ui,
        style: super::LayoutStyleKey,
        rows: &mut [Row],
        index: usize,
        spare_cap: Option<&mut (usize, usize)>,
    ) -> bool {
        let row = &mut rows[index];
        if row.ready {
            return true;
        }
        let message = &mut self.messages[index];
        row.ready = message.layout_current(style, row.highlights, row.selected.as_ref());
        if row.ready {
            return true;
        }
        let bytes = message
            .body
            .len()
            .saturating_add(if message.show_reasoning {
                message.reasoning.len()
            } else {
                0
            });
        if let Some(&(spare_layouts, spare_bytes)) = spare_cap.as_deref()
            && (spare_layouts >= ACTIVE_SCROLL_MAX_SPARE_LAYOUTS
                || bytes > ACTIVE_SCROLL_MAX_SPARE_BYTES
                || (spare_layouts > 0
                    && spare_bytes.saturating_add(bytes) > ACTIVE_SCROLL_MAX_SPARE_BYTES))
        {
            return false;
        }
        if !self.viewport.budget.admit(bytes) {
            return false;
        }
        if let Some((spare_layouts, spare_bytes)) = spare_cap {
            *spare_layouts += 1;
            *spare_bytes = spare_bytes.saturating_add(bytes);
        }
        message.layout_with_style(
            ui,
            style,
            &self.search.matches[row.matches.clone()],
            row.highlights,
            row.selected.as_ref(),
        );
        let height = message.height();
        message.measured_height = Some(height);
        row.height = height + row.extra_height;
        row.ready = true;
        true
    }

    fn measure_rows(
        &mut self,
        ui: &egui::Ui,
        style: super::LayoutStyleKey,
        rows: &mut [Row],
        slice: ViewportSlice,
        active_scroll: bool,
    ) {
        let mut pending = false;
        // Find has one exact target. It shares the budget and cannot trigger
        // eager remeasurement of the entire estimated prefix before scrolling.
        if let Some(target) = &self.search.target
            && let Some(index) = self
                .messages
                .iter()
                .position(|message| message.id == target.message)
        {
            pending |= !self.measure_row(ui, style, rows, index, None);
        }
        if self.search.latest {
            pending |= !self.measure_row(ui, style, rows, rows.len() - 1, None);
        }
        pending |= !self.measure_row(ui, style, rows, slice.anchor, None);

        let mut top = 0.0;
        let mut first_vis: Option<usize> = None;
        let mut last_vis: Option<usize> = None;
        for index in 0..rows.len() {
            let row_height = rows[index].height;
            if top + row_height >= slice.offset && top <= slice.offset + slice.height {
                pending |= !self.measure_row(ui, style, rows, index, None);
                first_vis.get_or_insert(index);
                last_vis = Some(index);
            }
            top += row_height + slice.gap;
        }

        // Pre-warm upcoming rows nearest the viewport without keeping an idle
        // window awake or disturbing rows behind the active scroll direction.
        let vis_start = first_vis.unwrap_or(slice.anchor);
        let vis_end = last_vis.unwrap_or(slice.anchor);
        let scroll_down = self.viewport.last_scroll_dir >= 0.0;
        if active_scroll {
            let mut spare = (0_usize, 0_usize);
            if scroll_down {
                for index in (vis_end + 1)..rows.len() {
                    let _ = self.measure_row(ui, style, rows, index, Some(&mut spare));
                    if spare.0 >= ACTIVE_SCROLL_MAX_SPARE_LAYOUTS || self.viewport.budget.full() {
                        break;
                    }
                }
            } else {
                for index in (0..vis_start).rev() {
                    let _ = self.measure_row(ui, style, rows, index, Some(&mut spare));
                    if spare.0 >= ACTIVE_SCROLL_MAX_SPARE_LAYOUTS || self.viewport.budget.full() {
                        break;
                    }
                }
            }
        } else {
            let mut above = vis_start;
            let mut below = vis_end + 1;
            while (above > 0 || below < rows.len()) && !self.viewport.budget.full() {
                if scroll_down {
                    for _ in 0..2 {
                        if below < rows.len() {
                            let _ = self.measure_row(ui, style, rows, below, None);
                            below += 1;
                        }
                    }
                    if above > 0 {
                        above -= 1;
                        let _ = self.measure_row(ui, style, rows, above, None);
                    }
                } else {
                    for _ in 0..2 {
                        if above > 0 {
                            above -= 1;
                            let _ = self.measure_row(ui, style, rows, above, None);
                        }
                    }
                    if below < rows.len() {
                        let _ = self.measure_row(ui, style, rows, below, None);
                        below += 1;
                    }
                }
            }
        }

        if pending {
            ui.ctx().request_repaint();
        }
    }

    fn find_anchor_offset(&self, index: usize, matched: Option<&Range<usize>>) -> Option<f32> {
        let matched = matched?;
        let message = &self.messages[index];
        let cache = message.cache.as_ref()?;
        if cache.body_revision != message.body_revision {
            return None;
        }
        Some(
            MESSAGE_INSET.y
                + MESSAGE_ACTION_SIZE
                + MESSAGE_CONTENT_GAP
                + cache.text_offset_y(matched.start)?,
        )
    }

    fn layout_rows(&self, controls: Option<&MessageControls<'_>>, rows: &mut Vec<Row>) {
        rows.clear();
        rows.reserve(self.messages.len());
        let mut consumed = 0;
        for message in &self.messages {
            let count = self.search.matches[consumed..]
                .partition_point(|found| found.message == message.id);
            let matches = consumed..consumed + count;
            consumed += count;
            let selected = self
                .search
                .matches
                .get(self.search.active)
                .filter(|found| found.message == message.id)
                .map(|found| found.range.clone());
            let extra_height = if controls.is_some_and(|controls| {
                message.retry_prefix(controls.history).is_some()
                    || message.can_continue(controls.history)
            }) {
                MESSAGE_CONTENT_GAP + MESSAGE_ACTION_SIZE
            } else {
                0.0
            };
            rows.push(Row {
                matches,
                highlights: HighlightKey {
                    query_revision: if count == 0 {
                        0
                    } else {
                        self.search.query_revision
                    },
                    count,
                },
                selected,
                extra_height,
                height: message.height() + extra_height,
                ready: false,
            });
        }
    }
}

fn visible_pending(rows: &[Row], offset: f32, height: f32, gap: f32) -> bool {
    let mut top = 0.0;
    rows.iter().any(|row| {
        let pending = !row.ready && top + row.height >= offset && top <= offset + height;
        top += row.height + gap;
        pending
    })
}

#[cfg(test)]
mod tests {
    use super::super::Role;
    use super::*;
    use egui_kittest::{Harness, kittest::Queryable as _};

    struct Scene {
        transcript: Transcript,
        requested_offset: Option<f32>,
        offset: f32,
    }

    fn harness() -> Harness<'static, Scene> {
        let mut transcript = Transcript::default();
        for index in 0..24 {
            transcript.push(
                Role::User,
                format!("Message {index}: {}", "wrapping words 界 🌱 ".repeat(6)),
            );
        }
        Harness::builder()
            .with_size([640.0, 320.0])
            .with_theme(egui::Theme::Dark)
            .with_context_setup(|context| {
                crate::window::appearance::configure_fonts(context);
                context.add_font_provider(crate::window::test_font_provider());
                context.style_mut_of(egui::Theme::Dark, |style| {
                    style.scroll_animation = egui::style::ScrollAnimation::none();
                });
            })
            .build_ui_state(
                |ui, scene: &mut Scene| {
                    let mut scroll = egui::ScrollArea::vertical()
                        .animated(false)
                        .auto_shrink([false, false]);
                    if let Some(offset) = scene.requested_offset.take() {
                        scroll = scroll.vertical_scroll_offset(offset);
                    }
                    let output = scroll.show_viewport(ui, |ui, viewport| {
                        scene.transcript.show(
                            ui,
                            ui.available_width().min(600.0),
                            viewport,
                            None,
                            false,
                        );
                    });
                    scene.offset = output.state.clamped_offset().y;
                },
                Scene {
                    transcript,
                    requested_offset: None,
                    offset: 0.0,
                },
            )
    }

    fn count(scene: &Scene) -> usize {
        scene
            .transcript
            .messages
            .iter()
            .map(|message| message.body_layouts)
            .sum()
    }

    fn top(scene: &Scene, index: usize) -> f32 {
        scene.transcript.messages[..index]
            .iter()
            .map(|message| message.height() + MESSAGE_GAP)
            .sum::<f32>()
            - scene.offset
    }

    fn settle(chat: &mut Harness<'static, Scene>, frames: usize) {
        for _ in 0..frames {
            let previous = count(chat.state());
            chat.step();
            assert!(count(chat.state()) - previous <= MAX_LAYOUTS_PER_FRAME);
        }
    }

    #[test]
    fn layout_budget_caps_jobs_and_keeps_oversized_find_within_the_same_frame_budget() {
        let mut budget = Budget::default();
        budget.begin(10);
        for _ in 0..MAX_LAYOUTS_PER_FRAME {
            assert!(budget.admit(1));
        }
        assert!(!budget.admit(1));
        budget.begin(10);
        assert!(
            !budget.admit(1),
            "Another egui pass must not renew the budget"
        );
        budget.begin(11);
        assert!(budget.admit(LAYOUT_BYTES_PER_FRAME + 1));
        assert!(!budget.admit(1));
        assert!(!budget.admit(LAYOUT_BYTES_PER_FRAME + 1));
        budget.begin(12);
        assert!(budget.admit(LAYOUT_BYTES_PER_FRAME / 2));
        assert!(budget.admit(LAYOUT_BYTES_PER_FRAME / 2));
        assert!(!budget.admit(1));
    }

    #[test]
    fn lazy_transcript_reflow_caps_each_frame_and_prioritizes_exact_unicode_find()
    -> Result<(), &'static str> {
        let mut chat = harness();
        settle(&mut chat, 5);
        assert!(
            chat.state()
                .transcript
                .messages
                .iter()
                .all(|message| message.cache.is_some())
        );
        let previous = count(chat.state());
        chat.set_size(egui::vec2(360.0, 320.0));
        chat.step();
        assert!(count(chat.state()) - previous <= MAX_LAYOUTS_PER_FRAME);
        assert!(
            chat.state()
                .transcript
                .messages
                .iter()
                .any(|message| message.body_layouts == 1)
        );
        chat.state_mut()
            .transcript
            .replace_response("A Unicode 界 needle 🌱 target", None);
        chat.state_mut().transcript.open_find_with_query("needle");
        let target = chat.state().transcript.search.target.clone();
        settle(&mut chat, 1);
        let transcript = &chat.state().transcript;
        assert!(transcript.search.target.is_none());
        let target = target.ok_or("Expected exact Find target")?;
        let message = transcript
            .messages
            .last()
            .ok_or("Expected target message")?;
        assert_eq!(message.id, target.message);
        assert_eq!(message.body.get(target.range.clone()), Some("needle"));
        assert!(message.cache.as_ref().is_some_and(|cache| {
            cache.selected.as_ref() == Some(&target.range)
                && cache.first_text().is_some_and(|text| {
                    text.body.job.text.as_str() == message.body.as_str()
                        && !text.underline.is_empty()
                })
        }));
        let bytes = serde_json::to_value(transcript);
        assert!(bytes.is_ok_and(|value| value.as_object().is_some_and(|object| object.len() == 1)));
        Ok(())
    }

    #[test]
    fn viewport_anchor_survives_reflow_prefix_eviction_and_preserves_user_scrolling() {
        let mut chat = harness();
        settle(&mut chat, 5);
        let requested = top(chat.state(), 10) + 20.0;
        chat.state_mut().requested_offset = Some(requested);
        settle(&mut chat, 2);
        let reading_id = chat.state().transcript.messages[10].id;
        let reading_top = top(chat.state(), 10);
        assert!((reading_top + 20.0).abs() < 0.5);
        chat.set_size(egui::vec2(360.0, 320.0));
        chat.ctx.set_pixels_per_point(1.5);
        chat.ctx
            .data_mut(|data| data.insert_temp(egui::Id::unique("reading-text-size"), 24.0_f32));
        settle(&mut chat, 6);
        assert_eq!(chat.state().transcript.messages[10].id, reading_id);
        assert!((top(chat.state(), 10) - reading_top).abs() < 0.5);
        drop(chat.state_mut().transcript.messages.drain(..5));
        chat.state_mut().transcript.search.invalidate();
        settle(&mut chat, 2);
        assert_eq!(chat.state().transcript.messages[5].id, reading_id);
        assert!((top(chat.state(), 5) - reading_top).abs() < 0.5);
        let requested = chat.state().offset + 100.0;
        chat.state_mut().requested_offset = Some(requested);
        settle(&mut chat, 2);
        assert!((chat.state().offset - requested).abs() < 0.5);
    }

    #[test]
    fn fractional_viewport_offsets_settle_without_moving_the_reading_anchor() {
        for scale in [1.0, 1.5, 2.0] {
            let mut chat = harness();
            chat.ctx.set_pixels_per_point(scale);
            settle(&mut chat, 5);
            let requested = top(chat.state(), 10) + 20.375;
            chat.state_mut().requested_offset = Some(requested);
            settle(&mut chat, 2);
            assert!(
                chat.state()
                    .transcript
                    .viewport
                    .observation
                    .as_ref()
                    .is_some_and(|observation| {
                        observation.offset.to_bits() == requested.to_bits()
                    }),
                "The logical viewport must retain the fractional offset at scale {scale}"
            );
            let before = top(chat.state(), 10);
            chat.run();
            assert_eq!(chat.state().offset.to_bits(), requested.to_bits());
            assert_eq!(top(chat.state(), 10).to_bits(), before.to_bits());
        }
    }

    #[test]
    fn active_find_keeps_its_source_position_during_lazy_prefix_reflow() -> Result<(), &'static str>
    {
        let mut chat = harness();
        settle(&mut chat, 5);
        let message = &mut chat.state_mut().transcript.messages[10];
        std::sync::Arc::make_mut(&mut message.body).push_str(" Unicode 界 needle 🌱");
        message.body_revision += 1;
        chat.state_mut().transcript.search.invalidate();
        chat.state_mut().transcript.open_find_with_query("needle");
        settle(&mut chat, 3);
        let target = chat
            .state()
            .transcript
            .search
            .matches
            .first()
            .ok_or("Expected Find match")?
            .clone();
        let cursor_y = |scene: &Scene| -> Result<f32, &'static str> {
            let message = &scene.transcript.messages[10];
            let cache = message.cache.as_ref().ok_or("Expected Find galley")?;
            let offset_y = cache
                .text_offset_y(target.range.start)
                .ok_or("Expected Find cursor offset")?;
            Ok(top(scene, 10)
                + MESSAGE_INSET.y
                + MESSAGE_ACTION_SIZE
                + MESSAGE_CONTENT_GAP
                + offset_y)
        };
        let before = cursor_y(chat.state())?;
        assert!((0.0..320.0).contains(&before));
        chat.set_size(egui::vec2(360.0, 320.0));
        settle(&mut chat, 6);
        assert!((cursor_y(chat.state())? - before).abs() < 0.5);
        assert!(chat.state().transcript.search.matches.first() == Some(&target));
        Ok(())
    }

    #[test]
    fn deferred_geometry_reflow_keeps_real_native_text_selection() {
        let mut chat = harness();
        chat.set_size(egui::vec2(640.0, 8000.0));
        settle(&mut chat, 5);
        let body = chat.state().transcript.messages[10]
            .body
            .as_str()
            .to_owned();
        let label = chat.get_by_label(&body).rect();
        let start = label.left_top() + egui::vec2(3.0, 8.0);
        let end = label.left_top() + egui::vec2(130.0, 8.0);
        chat.hover_at(start);
        chat.drag_at(start);
        chat.run_steps(1);
        chat.hover_at(end);
        chat.run_steps(1);
        chat.drop_at(end);
        chat.run();
        assert!(
            chat.ctx
                .plugin::<egui::text_selection::LabelSelectionState>()
                .lock()
                .has_selection()
        );
        let previous = chat.state().transcript.messages[10].body_layouts;
        chat.set_size(egui::vec2(360.0, 8000.0));
        settle(&mut chat, 1);
        assert_eq!(chat.state().transcript.messages[10].body_layouts, previous);
        assert!(
            chat.ctx
                .plugin::<egui::text_selection::LabelSelectionState>()
                .lock()
                .has_selection()
        );
        settle(&mut chat, 3);
        assert!(chat.state().transcript.messages[10].body_layouts > previous);
        assert!(
            chat.ctx
                .plugin::<egui::text_selection::LabelSelectionState>()
                .lock()
                .has_selection()
        );
    }

    #[test]
    fn shrunk_rows_schedule_measurement_for_newly_exposed_viewport_rows() {
        let mut rows = (0..12)
            .map(|_| Row {
                matches: 0..0,
                highlights: HighlightKey {
                    query_revision: 0,
                    count: 0,
                },
                selected: None,
                extra_height: 0.0,
                height: 200.0,
                ready: false,
            })
            .collect::<Vec<_>>();
        // Two old visible cards plus six spare background jobs consume the
        // frame budget. Their shorter measurements expose four untouched cards.
        for row in rows.iter_mut().take(MAX_LAYOUTS_PER_FRAME) {
            row.height = 20.0;
            row.ready = true;
        }
        assert!(visible_pending(&rows, 0.0, 400.0, MESSAGE_GAP));
        rows[8].ready = true;
        assert!(!visible_pending(&rows, 0.0, 400.0, MESSAGE_GAP));
        assert!(!visible_pending(&rows, 2000.0, 100.0, MESSAGE_GAP));
    }

    #[test]
    fn offscreen_find_match_does_not_replace_the_visible_message_anchor() {
        let mut chat = harness();
        settle(&mut chat, 5);
        let message = &mut chat.state_mut().transcript.messages[10];
        message.body = std::sync::Arc::new(format!(
            "{}needle",
            "Long Unicode 界 paragraph with wrapping words.\n".repeat(80)
        ));
        message.body_revision += 1;
        chat.state_mut().transcript.search.invalidate();
        chat.state_mut().transcript.open_find_with_query("needle");
        settle(&mut chat, 3);
        let prefix = top(chat.state(), 10) + chat.state().offset;
        chat.state_mut().requested_offset = Some(prefix + 20.0);
        settle(&mut chat, 2);
        assert!(
            chat.state()
                .transcript
                .viewport
                .observation
                .as_ref()
                .is_some_and(|observation| {
                    observation.anchor.message == chat.state().transcript.messages[10].id
                        && observation.anchor.matched.is_none()
                })
        );
        let before = top(chat.state(), 10);
        chat.set_size(egui::vec2(360.0, 320.0));
        settle(&mut chat, 6);
        assert!((top(chat.state(), 10) - before).abs() < 0.5);
    }

    #[test]
    fn spare_prewarming_prefers_upcoming_rows_in_scroll_direction() {
        for scroll_down in [true, false] {
            let mut chat = harness();
            settle(&mut chat, 5);
            let target_offset = top(chat.state(), 10) + 10.0;
            chat.state_mut().requested_offset = Some(target_offset);
            settle(&mut chat, 2);

            chat.set_size(egui::vec2(360.0, 320.0));
            chat.state_mut().transcript.viewport.last_scroll_dir =
                if scroll_down { 1.0 } else { -1.0 };
            chat.hover_at(egui::pos2(200.0, 160.0));
            let before: Vec<usize> = chat
                .state()
                .transcript
                .messages
                .iter()
                .map(|message| message.body_layouts)
                .collect();
            chat.input_mut().events.push(egui::Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: egui::vec2(0.0, if scroll_down { -2.0 } else { 2.0 }),
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Trackpad,
                modifiers: egui::Modifiers::NONE,
            });
            chat.step();

            let deltas: Vec<usize> = chat
                .state()
                .transcript
                .messages
                .iter()
                .zip(before.iter())
                .map(|(message, prev)| message.body_layouts - prev)
                .collect();
            if scroll_down {
                assert_eq!(deltas[9], 0, "scrolling down must skip rows above viewport");
                assert!(deltas[11..].iter().any(|&d| d > 0));
            } else {
                assert_eq!(
                    deltas[9], 1,
                    "scrolling up must pre-warm row above viewport"
                );
                assert_eq!(deltas[23], 0);
            }
        }
    }

    #[test]
    fn active_scrolling_throttles_distant_spare_layouts_without_skipping_visible_rows() {
        let mut chat = harness();
        settle(&mut chat, 5);
        // Resize so all 24 rows are invalidated; scroll immediately to row 10 so
        // visible rows measure while spare offscreen work is throttled to <= 2.
        let target_offset = top(chat.state(), 10) + 10.0;
        chat.set_size(egui::vec2(360.0, 320.0));
        chat.state_mut().requested_offset = Some(target_offset);
        let before: Vec<usize> = chat
            .state()
            .transcript
            .messages
            .iter()
            .map(|message| message.body_layouts)
            .collect();
        chat.step();
        let deltas: Vec<usize> = chat
            .state()
            .transcript
            .messages
            .iter()
            .zip(before.iter())
            .map(|(message, prev)| message.body_layouts - prev)
            .collect();
        let total_new: usize = deltas.iter().sum();
        assert!(total_new <= MAX_LAYOUTS_PER_FRAME);
        // Row 10 (the active visible anchor) must be measured on this frame,
        // while distant row 0 must remain unmeasured under active scroll throttling.
        assert_eq!(deltas[10], 1);
        assert_eq!(deltas[0], 0);
    }

    #[test]
    fn upward_wheel_scroll_breaks_bottom_stickiness_immediately_during_streaming() {
        let mut transcript = Transcript::default();
        for index in 0..23 {
            transcript.push(
                Role::User,
                format!("Message {index}: {}", "wrapping words 界 🌱 ".repeat(6)),
            );
        }
        transcript.push(Role::Assistant, "Streaming start.".to_owned());

        let mut chat = Harness::builder()
            .with_size([640.0, 320.0])
            .with_theme(egui::Theme::Dark)
            .with_context_setup(|context| {
                crate::window::appearance::configure_fonts(context);
                context.add_font_provider(crate::window::test_font_provider());
                context.style_mut_of(egui::Theme::Dark, |style| {
                    style.scroll_animation = egui::style::ScrollAnimation::none();
                });
            })
            .build_ui_state(
                |ui, scene: &mut Scene| {
                    egui::CentralPanel::default().show(ui, |ui| {
                        let mut scroll = egui::ScrollArea::vertical()
                            .animated(false)
                            .stick_to_bottom(true)
                            .auto_shrink([false, false]);
                        if let Some(offset) = scene.requested_offset.take() {
                            scroll = scroll.vertical_scroll_offset(offset);
                        }
                        let output = scroll.show_viewport(ui, |ui, viewport| {
                            scene.transcript.show(
                                ui,
                                ui.available_width().min(600.0),
                                viewport,
                                None,
                                false,
                            );
                        });
                        scene.offset = output.state.clamped_offset().y;
                    });
                },
                Scene {
                    transcript,
                    requested_offset: None,
                    offset: 0.0,
                },
            );

        settle(&mut chat, 5);
        // Scroll to the bottom so `observation.bottom == true`.
        let max_top = top(chat.state(), 23) + 1000.0;
        chat.state_mut().requested_offset = Some(max_top);
        settle(&mut chat, 3);
        let bottom_offset = chat.state().offset;
        assert!(bottom_offset > 0.0);
        assert!(
            chat.state()
                .transcript
                .viewport
                .observation
                .as_ref()
                .is_some_and(|obs| obs.bottom)
        );

        // Position pointer inside CentralPanel ScrollArea before delivering the wheel event.
        chat.hover_at(egui::pos2(200.0, 160.0));
        chat.step();

        // Deliver an upward wheel scroll event and append streaming text in the same frame.
        chat.state_mut()
            .transcript
            .append(&"\nMore streamed output line".repeat(8), false);
        chat.input_mut().events.push(egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: egui::vec2(0.0, 30.0),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Trackpad,
            modifiers: egui::Modifiers::NONE,
        });
        chat.step();

        assert!(
            chat.state()
                .transcript
                .messages
                .last()
                .is_some_and(|msg| msg.body.contains("More streamed output line"))
        );
        assert!(chat.state().offset < bottom_offset);
        assert!(
            chat.state()
                .transcript
                .viewport
                .observation
                .as_ref()
                .is_some_and(|obs| !obs.bottom)
        );
    }

    #[test]
    fn slow_upward_scroll_below_half_point_breaks_bottom_stickiness_and_updates_anchor() {
        let mut transcript = Transcript::default();
        for index in 0..23 {
            transcript.push(
                Role::User,
                format!("Message {index}: {}", "wrapping words 界 🌱 ".repeat(6)),
            );
        }
        transcript.push(Role::Assistant, "Streaming start.".to_owned());

        let mut chat = Harness::builder()
            .with_size([640.0, 320.0])
            .with_theme(egui::Theme::Dark)
            .with_context_setup(|context| {
                crate::window::appearance::configure_fonts(context);
                context.add_font_provider(crate::window::test_font_provider());
                context.style_mut_of(egui::Theme::Dark, |style| {
                    style.scroll_animation = egui::style::ScrollAnimation::none();
                });
            })
            .build_ui_state(
                |ui, scene: &mut Scene| {
                    egui::CentralPanel::default().show(ui, |ui| {
                        let mut scroll = egui::ScrollArea::vertical()
                            .animated(false)
                            .stick_to_bottom(true)
                            .auto_shrink([false, false]);
                        if let Some(offset) = scene.requested_offset.take() {
                            scroll = scroll.vertical_scroll_offset(offset);
                        }
                        let output = scroll.show_viewport(ui, |ui, viewport| {
                            scene.transcript.show(
                                ui,
                                ui.available_width().min(600.0),
                                viewport,
                                None,
                                false,
                            );
                        });
                        scene.offset = output.state.clamped_offset().y;
                    });
                },
                Scene {
                    transcript,
                    requested_offset: None,
                    offset: 0.0,
                },
            );

        settle(&mut chat, 5);
        let max_top = top(chat.state(), 23) + 1000.0;
        chat.state_mut().requested_offset = Some(max_top);
        settle(&mut chat, 3);
        let bottom_offset = chat.state().offset;
        assert!(bottom_offset > 0.0);

        // Position pointer inside CentralPanel ScrollArea before delivering the wheel event.
        chat.hover_at(egui::pos2(200.0, 160.0));
        chat.step();

        // Scroll upward by only 0.2 pt (< 0.5 pt): must still break bottom stickiness.
        chat.input_mut().events.push(egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: egui::vec2(0.0, 0.2),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Wheel,
            modifiers: egui::Modifiers::NONE,
        });
        chat.step();
        let anchored_offset = chat.state().offset;
        assert!(anchored_offset < bottom_offset);
        assert!(
            chat.state()
                .transcript
                .viewport
                .observation
                .as_ref()
                .is_some_and(|obs| !obs.bottom)
        );

        // Idle frame must remain unstuck even though offset is within 2.0 pt of bottom.
        chat.step();
        assert!(
            chat.state()
                .transcript
                .viewport
                .observation
                .as_ref()
                .is_some_and(|obs| !obs.bottom)
        );

        // Subsequent append must keep the reading anchor instead of snapping back to bottom.
        chat.state_mut()
            .transcript
            .append(&"\nMore streamed output line".repeat(4), false);
        chat.step();
        assert!(
            (chat.state().offset - anchored_offset).abs() < 0.05,
            "offset jumped from {anchored_offset} to {}",
            chat.state().offset
        );
    }

    #[test]
    fn active_downward_scroll_skips_offscreen_spare_layouts_above_anchor() {
        let mut chat = harness();
        settle(&mut chat, 5);

        // Scroll near the bottom after invalidating all rows so rows above anchor are unmeasured.
        let bottom_target = top(chat.state(), 22);
        chat.set_size(egui::vec2(360.0, 320.0));
        chat.state_mut().requested_offset = Some(bottom_target);
        let before: Vec<usize> = chat
            .state()
            .transcript
            .messages
            .iter()
            .map(|message| message.body_layouts)
            .collect();
        chat.step();
        let deltas: Vec<usize> = chat
            .state()
            .transcript
            .messages
            .iter()
            .zip(before.iter())
            .map(|(message, prev)| message.body_layouts - prev)
            .collect();
        let anchor = chat
            .state()
            .transcript
            .viewport
            .observation
            .as_ref()
            .and_then(|obs| {
                chat.state()
                    .transcript
                    .messages
                    .iter()
                    .position(|msg| msg.id == obs.anchor.message)
            })
            .unwrap_or(0);
        assert!(anchor > 0);
        for (index, delta) in deltas.iter().enumerate().take(anchor) {
            assert_eq!(
                *delta, 0,
                "row {index} above anchor {anchor} must not be measured during downward scroll"
            );
        }
    }
}
