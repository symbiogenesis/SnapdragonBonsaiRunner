//! Quiet composer guidance; estimates never participate in request admission.
use super::{ModelLifecycle, OUTPUT_TOKENS, RichText, State, controls, egui};
use crate::context::{self, Estimate, Pressure};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct InputSignature {
    revision: u64,
    len: usize,
    digest: u64,
}

impl InputSignature {
    fn compute(revision: u64, text: &str) -> Self {
        let bytes = text.as_bytes();
        let digest = if bytes.len() <= 1024 {
            hash_value(bytes)
        } else {
            // O(1) length/sample guard for large drafts so idle frames do not hash
            // the entire buffer, while <= 1 KiB direct test mutations still rehash.
            let len = bytes.len();
            let mid = (len / 2).saturating_sub(16);
            let mut hasher = DefaultHasher::new();
            len.hash(&mut hasher);
            bytes[..32].hash(&mut hasher);
            bytes[mid..mid + 32].hash(&mut hasher);
            bytes[len - 32..].hash(&mut hasher);
            hasher.finish()
        };
        Self {
            revision,
            len: bytes.len(),
            digest,
        }
    }
}

#[derive(Default)]
struct MemoryCache {
    valid: bool,
    committed_len: usize,
    committed_tail_hash: u64,
    memory_revision: u64,
    input: InputSignature,
    estimated_tokens: usize,
}

#[derive(Default)]
pub(super) struct DraftCache {
    units: context::IncrementalDraftUnits,
    input_sig: InputSignature,
    has_attachments: bool,
    attachments_revision: u64,
    attachment_prefix_units: usize,
    attachment_has_prefix: bool,
    attachment_images: usize,
    estimate: Option<Estimate>,
    extra_effort: bool,
    memory: MemoryCache,
}

fn hash_value<T: Hash + ?Sized>(value: &T) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

fn committed_tail_hash(committed: &[crate::client::Message]) -> u64 {
    let mut hasher = DefaultHasher::new();
    let start = committed
        .len()
        .saturating_sub(crate::context_cards::SCAN_HISTORY_MESSAGES);
    for message in &committed[start..] {
        message.content.as_ptr().hash(&mut hasher);
        message.content.len().hash(&mut hasher);
    }
    hasher.finish()
}

impl State {
    fn cached_memory_tokens(&mut self, input_sig: InputSignature) -> usize {
        if self.memory.is_default_empty() {
            return 0;
        }
        let committed_len = self.committed.len();
        let tail_hash = committed_tail_hash(&self.committed);
        let memory_revision = self.memory_revision;
        let cache = &self.context_draft.memory;
        if cache.valid
            && cache.committed_len == committed_len
            && cache.committed_tail_hash == tail_hash
            && cache.memory_revision == memory_revision
            && cache.input == input_sig
        {
            return cache.estimated_tokens;
        }
        let estimated_tokens = self
            .memory
            .resolve(&self.committed, &self.input)
            .estimated_tokens;
        self.context_draft.memory = MemoryCache {
            valid: true,
            committed_len,
            committed_tail_hash: tail_hash,
            memory_revision,
            input: input_sig,
            estimated_tokens,
        };
        estimated_tokens
    }

    pub(super) fn context_estimate(&mut self) -> Estimate {
        let input_sig = InputSignature::compute(self.input_revision, &self.input);
        let memory = self.cached_memory_tokens(input_sig);
        let history = *self.context_history.get_or_insert_with(|| {
            let start = self
                .committed
                .len()
                .saturating_sub(crate::client::MAX_WIRE_HISTORY_MESSAGES - 1);
            context::history_tokens(&self.committed[start..])
        });
        let output = self.selected_output_cap();
        let attachments_empty = self.draft_attachments.is_empty();
        let draft_matches = if attachments_empty {
            !self.context_draft.has_attachments && self.context_draft.input_sig == input_sig
        } else {
            self.context_draft.has_attachments
                && self.context_draft.attachments_revision == self.draft_attachments_revision
                && self.context_draft.input_sig == input_sig
        };
        if let Some(estimate) = self.context_draft.estimate
            && estimate.history == history
            && estimate.memory == memory
            && estimate.output == usize::try_from(output).unwrap_or(usize::MAX)
            && self.context_draft.extra_effort == self.extra_effort
            && estimate.capacity == self.context_tokens
            && draft_matches
        {
            return estimate;
        }
        let estimate = if attachments_empty {
            self.context_draft.has_attachments = false;
            let draft_tokens = self.context_draft.units.tokens(&self.input);
            Estimate::from_draft_tokens(
                history,
                draft_tokens,
                0,
                output,
                self.extra_effort,
                self.context_tokens,
            )
        } else {
            if !self.context_draft.has_attachments
                || self.context_draft.attachments_revision != self.draft_attachments_revision
            {
                let (prefix, images) =
                    crate::attachment_import::format_user_turn("", &self.draft_attachments);
                self.context_draft.attachment_prefix_units = context::text_units(&prefix);
                self.context_draft.attachment_has_prefix = !prefix.is_empty();
                self.context_draft.attachment_images = images.len();
                self.context_draft.has_attachments = true;
            }
            let draft_tokens = if !self.context_draft.attachment_has_prefix {
                self.context_draft.units.tokens(&self.input)
            } else if self.input.trim().is_empty() {
                context::units_to_tokens(self.context_draft.attachment_prefix_units)
            } else {
                let leading_ws_bytes = self.input.len() - self.input.trim_start().len();
                let leading_ws_units = self.input[..leading_ws_bytes].chars().count();
                let caption_units = self
                    .context_draft
                    .units
                    .units(&self.input)
                    .saturating_add(leading_ws_units);
                // `format_user_turn` joins the attachment prefix and non-empty caption with "\n\n".
                context::units_to_tokens(
                    self.context_draft
                        .attachment_prefix_units
                        .saturating_add(2)
                        .saturating_add(caption_units),
                )
            };
            Estimate::from_draft_tokens(
                history,
                draft_tokens,
                self.context_draft.attachment_images,
                output,
                self.extra_effort,
                self.context_tokens,
            )
        }
        .with_memory(memory);
        self.context_draft.input_sig = input_sig;
        self.context_draft.attachments_revision = self.draft_attachments_revision;
        self.context_draft.extra_effort = self.extra_effort;
        self.context_draft.estimate = Some(estimate);
        estimate
    }

    fn selected_output_cap(&self) -> u32 {
        OUTPUT_TOKENS
            .get(self.output_budget)
            .copied()
            .unwrap_or(4096)
    }

    fn context_pending(&self) -> bool {
        self.context_tokens.is_none()
            || (self.request_conversation == Some(self.active_conversation)
                && matches!(
                    self.model,
                    ModelLifecycle::Generating
                        | ModelLifecycle::StoppingGeneration
                        | ModelLifecycle::StoppingModel
                        | ModelLifecycle::AwaitingTeardown
                ))
    }

    pub(super) fn context_ring_button(&mut self, ui: &mut egui::Ui) {
        let estimate = self.context_estimate();
        let pending = self.context_pending();
        let fraction = estimate
            .capacity
            .map_or(0.0, |capacity| fraction(estimate.total, capacity));
        ui.push_id(("context-capacity", self.active_conversation), |ui| {
            let response = ui
                .scope(|ui| {
                    ui.spacing_mut().interact_size = egui::Vec2::splat(32.0);
                    ui.spacing_mut().button_padding = egui::Vec2::ZERO;
                    ui.add(
                        controls::quiet_button(())
                            .min_size(egui::Vec2::splat(32.0))
                            .corner_radius(16),
                    )
                })
                .inner
                .accessible_name("Context");
            let description = if estimate.capacity.is_none() {
                "Context capacity is available after the model starts. Open for details.".to_owned()
            } else if pending {
                "Context updates when this response finishes. Open for details.".to_owned()
            } else {
                let percent = estimate.total.saturating_mul(100) / estimate.capacity.unwrap_or(1);
                format!(
                    "About {percent}% of context reserved, including the next reply. Open for details."
                )
            };
            let response = response
                .on_hover_text(description)
                .on_hover_cursor(egui::CursorIcon::PointingHand);
            context_ring(
                ui,
                response.rect.center(),
                fraction,
                estimate.pressure(),
                pending,
            );
            let frame = egui::Frame::popup(ui.style())
                .corner_radius(14)
                .inner_margin(14);
            // Keep details above both toolbar actions. An unconstrained
            // tall popup can be moved down by viewport containment and
            // intercept the neighboring Thinking button's pointer input.
            let detail_height = (response.rect.top()
                - ui.ctx().content_rect().top()
                - frame.total_margin().sum().y
                - 6.0)
                .max(0.0);
            let popup_id = egui::Popup::default_response_id(&response);
            let previous_height = ui
                .ctx()
                .memory(|memory| memory.area_rect(popup_id))
                .map(|rect| rect.height());
            let popup_response = egui::Popup::menu(&response)
                .accessible_name("Context details")
                .align(egui::RectAlign::TOP_START)
                .align_alternatives(&[egui::RectAlign::TOP_END])
                .width(320.0)
                .gap(6.0)
                .frame(frame)
                .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                .show(|ui| {
                    // Allow the popup Area to grow past `default_area_size.y` (and
                    // expand smoothly when content arrives while open) up to the
                    // toolbar-safe `detail_height` cap.
                    ui.set_max_height(detail_height);
                    let scroll = egui::ScrollArea::vertical()
                        .id_salt("context-details")
                        .max_height(detail_height)
                        .min_scrolled_height(0.0)
                        .auto_shrink([false, true])
                        .show(ui, |ui| self.context_details(ui, estimate, pending));
                    #[cfg(test)]
                    ui.ctx().data_mut(|data| {
                        data.insert_temp(
                            egui::Id::unique("context-details-scroll-metrics"),
                            (scroll.content_size, scroll.inner_rect.size()),
                        );
                    });
                    let _ = scroll;
                });
            if let (Some(prev_height), Some(popup_response)) = (previous_height, popup_response)
                && (popup_response.response.rect.height() - prev_height).abs() > 0.5
            {
                ui.ctx().request_repaint();
            }
        });
    }

    pub(super) fn context_guidance_if_needed(&mut self, ui: &mut egui::Ui) {
        let estimate = self.context_estimate();
        let pending = self.context_pending();
        if !pending && estimate.pressure() != Pressure::Comfortable {
            self.context_guidance(ui, estimate);
        }
    }

    fn context_details(&mut self, ui: &mut egui::Ui, estimate: Estimate, pending: bool) {
        let colors = segment_colors(ui.visuals());
        ui.scope(|ui| {
            ui.spacing_mut().item_spacing.y = 4.0;
            ui.scope(|ui| {
                ui.spacing_mut().interact_size.y = 22.0;
                ui.horizontal(|ui| {
                    ui.label(controls::strong_text(ui, "Context window", 16.0));
                    if !pending && let Some(capacity) = estimate.capacity {
                        let percent = estimate.total.saturating_mul(100) / capacity.max(1);
                        let color = if estimate.pressure() == Pressure::Comfortable {
                            ui.visuals().weak_text_color()
                        } else {
                            ui.visuals().warn_fg_color
                        };
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(
                                controls::strong_text(ui, format!("{percent}%"), 14.0).color(color),
                            );
                        });
                    }
                });
            });
            ui.label(
                RichText::new("Estimate · the model checks the exact input on Send")
                    .small()
                    .weak(),
            );
            ui.add_space(6.0);
            if estimate.capacity.is_none() {
                ui.label(RichText::new("Available after the model starts.").small());
            } else if pending {
                ui.label(
                    RichText::new(
                        "Updates when this response finishes (in-progress turn excluded).",
                    )
                    .small(),
                );
            } else if let Some(capacity) = estimate.capacity {
                ui.scope(|ui| {
                    ui.spacing_mut().interact_size.y = 18.0;
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "~{} / {} tokens",
                                tokens(estimate.total),
                                tokens(capacity)
                            ))
                            .small(),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if estimate.overflow() > 0 {
                                ui.label(
                                    RichText::new(format!("~{} over", tokens(estimate.overflow())))
                                        .small()
                                        .color(ui.visuals().warn_fg_color),
                                );
                            } else {
                                let color = if estimate.pressure() == Pressure::Near {
                                    ui.visuals().warn_fg_color
                                } else {
                                    ui.visuals().weak_text_color()
                                };
                                ui.label(
                                    RichText::new(format!(
                                        "~{} left",
                                        tokens(estimate.remaining())
                                    ))
                                    .small()
                                    .color(color),
                                );
                            }
                        });
                    });
                });
            }
            ui.add_space(2.0);
            capacity_meter(ui, estimate);
            ui.add_space(6.0);
            ui.scope(|ui| {
                ui.spacing_mut().interact_size.y = 20.0;
                for (label, amount, approximate, color) in [
                    (
                        "History & reasoning",
                        estimate.history,
                        true,
                        colors.history,
                    ),
                    ("Draft & framing", estimate.draft, true, colors.prompt),
                    ("Active memory", estimate.memory, true, colors.prompt),
                    (
                        "Extra effort (pass 1)",
                        estimate.workflow,
                        true,
                        colors.prompt,
                    ),
                    (
                        "Reply limit (with thinking)",
                        estimate.output,
                        false,
                        colors.output,
                    ),
                    (
                        "Safety reserve",
                        context::RESERVE_TOKENS,
                        false,
                        colors.reserve,
                    ),
                ] {
                    if amount == 0 && matches!(label, "Active memory" | "Extra effort (pass 1)") {
                        continue;
                    }
                    breakdown_row(ui, label, amount, approximate, color);
                }
            });
            if self.extra_effort {
                ui.add_space(4.0);
                ui.label(
                    RichText::new("First pass only; later Extra effort passes need extra room.")
                        .small(),
                );
            }
            if !pending && estimate.pressure() != Pressure::Comfortable {
                ui.add_space(6.0);
                if let Some(suggested) = estimate.suggested_cap() {
                    let suggested_usize = usize::try_from(suggested).unwrap_or(0);
                    let freed = estimate.output.saturating_sub(suggested_usize);
                    ui.label(
                        RichText::new(format!(
                            "A {}-token reply limit in Settings frees {} tokens.",
                            tokens(suggested_usize),
                            tokens(freed)
                        ))
                        .small()
                        .color(ui.visuals().warn_fg_color),
                    );
                    ui.add_space(4.0);
                }
                self.context_actions(ui);
            }
            ui.add_space(6.0);
            ui.separator();
            ui.add_space(4.0);
            ui.label(
                RichText::new("Reply limit: Settings → Response (keeps chat & draft).")
                    .small()
                    .weak(),
            );
            ui.label(
                RichText::new(
                    "Window size is set on startup; close heavy apps before restarting for more.",
                )
                .small()
                .weak(),
            );
            let mut daisyrose_adapter_bytes = if self.daisyrose_available {
                self.daisyrose_max_rank
                    .and_then(npu_friendly_daisyrose_adapter_bytes)
                    .unwrap_or(0)
            } else {
                0
            };
            for extra in &self.extra_adapters {
                if let Some(bytes) = npu_friendly_daisyrose_adapter_bytes(extra.max_rank) {
                    daisyrose_adapter_bytes = daisyrose_adapter_bytes.saturating_add(bytes);
                }
            }
            if self.compacted_ffn_active {
                ui.add_space(4.0);
                ui.label(
                    RichText::new("Compacted FFN pruning: active")
                        .small()
                        .weak(),
                );
            }
            if let Some(capacity) = estimate.capacity
                && let Some(footprint) = estimate_runtime_footprint(
                    capacity,
                    self.weight_packing,
                    daisyrose_adapter_bytes,
                )
            {
                ui.add_space(4.0);
                ui.scope(|ui| {
                    ui.spacing_mut().interact_size.y = 24.0;
                    egui::CollapsingHeader::new(
                        RichText::new(format!(
                            "Runtime memory · ~{}",
                            format_gib_bytes(footprint.steady_state_physical_bytes)
                        ))
                        .small()
                        .weak(),
                    )
                    .id_salt("context-runtime-memory")
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(format_footprint_diagnostic(&footprint))
                                .small()
                                .weak(),
                        );
                    });
                });
            }
        });
    }

    fn context_guidance(&mut self, ui: &mut egui::Ui, estimate: Estimate) {
        let guidance = if estimate.pressure() == Pressure::Near {
            "This conversation is nearing the model’s context limit."
        } else if estimate.overflow() > estimate.history {
            "This message and reply limit may exceed the model’s context."
        } else {
            "Older turns may be omitted to fit this reply."
        };
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new(guidance)
                    .small()
                    .color(ui.visuals().warn_fg_color),
            );
            self.context_actions(ui);
        });
    }

    fn context_actions(&mut self, ui: &mut egui::Ui) {
        if ui
            .add_enabled(
                self.model.workspace_available(),
                egui::Button::new(RichText::new("Start fresh").small())
                    .min_size(egui::vec2(0.0, 26.0))
                    .corner_radius(7),
            )
            .on_hover_text("Open a new conversation. This conversation and its draft are kept.")
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .clicked()
        {
            self.new_chat();
            egui::Popup::close_all(ui.ctx());
        }
    }
}

fn context_ring(
    ui: &egui::Ui,
    center: egui::Pos2,
    fraction: f32,
    pressure: Pressure,
    pending: bool,
) {
    const RADIUS: f32 = 6.5;
    ui.painter().circle_stroke(
        center,
        RADIUS,
        egui::Stroke::new(1.0, ui.visuals().weak_text_color()),
    );
    if pending {
        // An unfilled ring with a subtle center dot means the unfinished turn is
        // not yet counted. Do not display a stale fraction or animate an idle widget.
        ui.painter()
            .circle_filled(center, 1.5, ui.visuals().weak_text_color());
        return;
    }
    let color = if pressure == Pressure::Comfortable {
        super::appearance::accent_color(ui.visuals())
    } else {
        ui.visuals().warn_fg_color
    };
    if fraction > 0.0 {
        let steps = (1_u16..=36)
            .find(|&step| f32::from(step) >= fraction * 36.0)
            .unwrap_or(36)
            .max(4);
        let denom = f32::from(steps);
        let points = (0..=steps)
            .map(|step| {
                let angle = std::f32::consts::TAU.mul_add(
                    fraction * f32::from(step) / denom,
                    -std::f32::consts::FRAC_PI_2,
                );
                let (sin, cos) = angle.sin_cos();
                center + egui::vec2(cos, sin) * RADIUS
            })
            .collect();
        ui.painter()
            .add(egui::Shape::line(points, egui::Stroke::new(2.5, color)));
    }
}

struct SegmentColors {
    history: egui::Color32,
    prompt: egui::Color32,
    output: egui::Color32,
    reserve: egui::Color32,
}

fn segment_colors(visuals: &egui::Visuals) -> SegmentColors {
    let accent = visuals.selection.bg_fill;
    SegmentColors {
        history: visuals.weak_text_color(),
        prompt: accent,
        output: accent.gamma_multiply(0.55),
        reserve: visuals.text_color(),
    }
}

fn breakdown_row(
    ui: &mut egui::Ui,
    label: &str,
    amount: usize,
    approximate: bool,
    color: egui::Color32,
) {
    ui.horizontal(|ui| {
        let (dot_rect, _) = ui.allocate_exact_size(egui::vec2(6.0, 6.0), egui::Sense::empty());
        if ui.is_rect_visible(dot_rect) {
            ui.painter().circle_filled(dot_rect.center(), 3.0, color);
        }
        ui.label(RichText::new(label).small());
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                RichText::new(format!(
                    "{}{}",
                    if approximate { "~" } else { "" },
                    tokens(amount)
                ))
                .small(),
            );
        });
    });
}

fn capacity_meter(ui: &mut egui::Ui, estimate: Estimate) {
    let (rect, _) =
        ui.allocate_exact_size(egui::vec2(ui.available_width(), 6.0), egui::Sense::empty());
    if !ui.is_rect_visible(rect) {
        return;
    }
    ui.painter().rect(
        rect,
        3.0,
        ui.visuals().faint_bg_color,
        ui.visuals().widgets.noninteractive.bg_stroke,
        egui::StrokeKind::Inside,
    );
    let Some(capacity) = estimate.capacity else {
        return;
    };
    let colors = segment_colors(ui.visuals());
    let prompt_tokens = estimate
        .draft
        .saturating_add(estimate.memory)
        .saturating_add(estimate.workflow);
    let mut used = 0_usize;
    for (amount, color) in [
        (estimate.history, colors.history),
        (prompt_tokens, colors.prompt),
        (estimate.output, colors.output),
        (context::RESERVE_TOKENS, colors.reserve),
    ] {
        let start = used.min(capacity);
        used = used.saturating_add(amount);
        let end = used.min(capacity);
        let left = rect.width().mul_add(fraction(start, capacity), rect.left());
        let right = rect.width().mul_add(fraction(end, capacity), rect.left());
        if right > left {
            ui.painter().rect_filled(
                egui::Rect::from_min_max(
                    egui::pos2(left, rect.top()),
                    egui::pos2(right, rect.bottom()),
                ),
                1.0,
                color,
            );
        }
    }
}

// Normalize before narrowing, so larger model windows cannot truncate the
// token count. The ring needs only a bounded screen-space fraction.
fn fraction(tokens: usize, capacity: usize) -> f32 {
    if capacity == 0 {
        return 0.0;
    }
    let units = tokens.min(capacity).saturating_mul(usize::from(u16::MAX)) / capacity;
    f32::from(u16::try_from(units).unwrap_or(u16::MAX)) / f32::from(u16::MAX)
}

fn tokens(amount: usize) -> String {
    let raw = amount.to_string();
    let mut formatted = String::with_capacity(raw.len() + raw.len() / 3);
    for (index, character) in raw.chars().enumerate() {
        if index != 0 && (raw.len() - index).is_multiple_of(3) {
            formatted.push(',');
        }
        formatted.push(character);
    }
    formatted
}

const FIXED_RUNTIME_BYTES: u64 = 11 * 1024 * 1024 * 1024;
const PQ2_WEIGHT_BYTES: u64 = 7_206_168_928;
const BONSAI25_PQ2_WEIGHT_BYTES: u64 = 7_253_354_848;
const BONSAI25_PTQ1_WEIGHT_BYTES: u64 = 5_993_834_848;
const RECURRENT_BYTES: u64 = 156_893_184;
// Active, rollback and one branch checkpoint.
const RECURRENT_COPIES: u64 = 3;
const KV_COW_PAGE_TOKENS: usize = 64;
const KV_PAYLOAD_BYTES_PER_TOKEN: u64 = 16_896;
const SEQUENTIAL_KV_BOOKKEEPING_BYTES_PER_TOKEN: u64 = 24 * 4 + 128;

/// Weight packing option surfaced by context capacity footprint diagnostics.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum WeightPacking {
    Pq2_0,
    Bonsai25Pq2,
    Bonsai25Ptq1,
}

impl WeightPacking {
    const fn label(self) -> &'static str {
        match self {
            Self::Pq2_0 => "PQ2_0",
            Self::Bonsai25Pq2 => "Bonsai 2.5 PQ2_0",
            Self::Bonsai25Ptq1 => "Bonsai 2.5 PTQ1_0",
        }
    }

    const fn weight_bytes(self) -> u64 {
        match self {
            Self::Pq2_0 => PQ2_WEIGHT_BYTES,
            Self::Bonsai25Pq2 => BONSAI25_PQ2_WEIGHT_BYTES,
            Self::Bonsai25Ptq1 => BONSAI25_PTQ1_WEIGHT_BYTES,
        }
    }
}

const DAISYROSE_NPU_FRIENDLY_BYTES_PER_RANK_F16: u64 = 4_194_304;
const DAISYROSE_SCRATCH_HEADROOM_BYTES: u64 = 16 * 1024 * 1024;

/// Conservative `NpuFriendly` `F16` adapter payload and scratch reserve for `max_rank` (`1..=64`).
///
/// Mirrors `bonsai_cpu_policy::context::MultiRankAdapterBudget::for_npu_friendly_rank(max_rank, false).total_bytes()`.
fn npu_friendly_daisyrose_adapter_bytes(max_rank: u16) -> Option<u64> {
    (1..=64).contains(&max_rank).then(|| {
        u64::from(max_rank) * DAISYROSE_NPU_FRIENDLY_BYTES_PER_RANK_F16
            + DAISYROSE_SCRATCH_HEADROOM_BYTES
    })
}

/// Computed steady-state physical RAM and private Windows Job commit estimates.
struct PlannerFootprintEstimate {
    weight_packing: WeightPacking,
    steady_state_physical_bytes: u64,
    private_job_commit_bytes: u64,
    daisyrose_adapter_bytes: u64,
}

/// Estimate the popover's K4/V4 copy-on-write footprint with mapped model weights.
fn estimate_runtime_footprint(
    context_tokens: usize,
    weight_packing: WeightPacking,
    daisyrose_adapter_bytes: u64,
) -> Option<PlannerFootprintEstimate> {
    let ctx = u64::try_from(context_tokens).ok()?;
    let mutable_tail = u64::try_from(context_tokens.min(KV_COW_PAGE_TOKENS)).ok()?;
    let kv_payload = ctx
        .checked_add(mutable_tail)?
        .checked_mul(KV_PAYLOAD_BYTES_PER_TOKEN)?;
    let bookkeeping = ctx.checked_mul(SEQUENTIAL_KV_BOOKKEEPING_BYTES_PER_TOKEN)?;
    let private_job_commit_bytes = (FIXED_RUNTIME_BYTES - PQ2_WEIGHT_BYTES
        + RECURRENT_COPIES * RECURRENT_BYTES)
        .checked_add(kv_payload)?
        .checked_add(bookkeeping)?
        .checked_add(daisyrose_adapter_bytes)?;
    let steady_state_physical_bytes =
        private_job_commit_bytes.checked_add(weight_packing.weight_bytes())?;
    Some(PlannerFootprintEstimate {
        weight_packing,
        steady_state_physical_bytes,
        private_job_commit_bytes,
        daisyrose_adapter_bytes,
    })
}

/// Format an integer byte count in binary `GiB` rounded to two decimal places.
fn format_gib_bytes(bytes: u64) -> String {
    const GIB: u64 = 1024 * 1024 * 1024;
    let hundredths = (u128::from(bytes) * 100 + u128::from(GIB / 2)) / u128::from(GIB);
    let whole = hundredths / 100;
    let frac = hundredths % 100;
    format!("{whole}.{frac:02} GiB")
}

/// Format a compact diagnostic summary contrasting steady-state physical RAM vs private Job commit.
fn format_footprint_diagnostic(estimate: &PlannerFootprintEstimate) -> String {
    let mut formatted = format!(
        "{} · K4/V4 CoW KV · Est. physical {} · Job commit {} ({} mapped) · 1 branch checkpoint",
        estimate.weight_packing.label(),
        format_gib_bytes(estimate.steady_state_physical_bytes),
        format_gib_bytes(estimate.private_job_commit_bytes),
        format_gib_bytes(estimate.weight_packing.weight_bytes()),
    );
    if estimate.daisyrose_adapter_bytes > 0 {
        use std::fmt::Write as _;
        const MIB: u64 = 1024 * 1024;
        let mib =
            (u128::from(estimate.daisyrose_adapter_bytes) + u128::from(MIB / 2)) / u128::from(MIB);
        let _written = write!(formatted, " + {mib} MiB DaisyRose");
    }
    formatted
}

#[cfg(test)]
mod tests;
