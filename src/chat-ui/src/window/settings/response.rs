//! Conversation response controls shared by Settings and the composer popup.
use super::super::OUTPUT_TOKENS;
use super::{RichText, State, controls, egui, settings_card};

impl State {
    pub(in crate::window) fn thinking_button(&mut self, ui: &mut egui::Ui, compact: bool) {
        let help = match (self.enable_thinking, self.extra_effort) {
            (true, true) => {
                "Thinking and extra effort are on. Change how Bonsai thinks before replying."
            }
            (true, false) => "Thinking is on. Change how Bonsai thinks before replying.",
            (false, true) => "Extra effort is on. Change how Bonsai thinks before replying.",
            (false, false) => {
                "Choose whether Bonsai thinks before replying or takes extra time to review."
            }
        };
        let active = self.enable_thinking || self.extra_effort;
        let response = if compact {
            controls::toolbar_icon_button(ui, super::super::icons::paint_brain, active)
                .accessible_name("Thinking")
        } else {
            controls::toolbar_button(ui, "Thinking", active)
        }
        .on_hover_text(help);
        let opening = response.clicked()
            && !egui::Popup::is_id_open(ui.ctx(), egui::Popup::default_response_id(&response));
        if opening {
            // Keyboard activation belongs to the choices after opening. If
            // generation disables both, Enter must not toggle the still-focused
            // opener closed and expose Stop to the following Escape.
            response.surrender_focus();
        }
        egui::Popup::menu(&response)
            .accessible_name("Thinking options")
            .align(egui::RectAlign::TOP_START)
            .width(280.0)
            .gap(6.0)
            .frame(
                egui::Frame::popup(ui.style())
                    .corner_radius(14)
                    .inner_margin(14),
            )
            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
            .show(|ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    let (icon_rect, _) =
                        ui.allocate_exact_size(egui::Vec2::splat(18.0), egui::Sense::empty());
                    super::super::icons::paint_brain(
                        ui,
                        icon_rect,
                        ui.visuals().strong_text_color(),
                    );
                    ui.label(controls::strong_text(ui, "Thinking", 16.0));
                });
                ui.label(RichText::new("For this conversation").small().weak());
                ui.add_space(10.0);
                ui.separator();
                ui.add_space(10.0);
                self.thinking_preferences(ui, opening);
                if self.model.is_generating() {
                    ui.add_space(12.0);
                    ui.label(
                        RichText::new("Available when this response finishes.")
                            .small()
                            .weak(),
                    );
                }
            });
    }

    fn thinking_preferences(&mut self, ui: &mut egui::Ui, focus: bool) {
        self.recovery_dirty |= ThinkingPreferences {
            thinking: &mut self.enable_thinking,
            extra_effort: &mut self.extra_effort,
        }
        .show(ui, !self.model.is_generating(), focus);
    }

    pub(super) fn response_preferences(&mut self, ui: &mut egui::Ui) {
        ui.label(
            RichText::new("Changes affect the next response and every Extra effort pass.")
                .small()
                .weak(),
        );
        if self.model.is_generating() {
            ui.add_space(8.0);
            ui.label("Response controls unlock when the current response finishes.");
        }
        ui.add_space(8.0);
        settings_card(ui, |ui| {
            self.thinking_preferences(ui, false);
        });
        ui.add_space(8.0);
        settings_card(ui, |ui| {
            egui::CollapsingHeader::new("Advanced response controls")
                .id_salt("settings-advanced-response")
                .show(ui, |ui| {
                    ui.add_space(8.0);
                    self.recovery_dirty |= reply_preferences(
                        ui,
                        &mut self.output_budget,
                        &mut self.auto_continue,
                        !self.model.is_generating(),
                    );
                    self.weight_edit_actions(ui);
                    let daisyrose_changed = daisyrose_preferences(
                        ui,
                        self.daisyrose_available,
                        self.daisyrose_default_scale_tenths,
                        self.daisyrose_max_rank,
                        self.daisyrose_fingerprint.as_deref(),
                        &mut self.daisyrose_enabled,
                        &mut self.daisyrose_scale,
                        !self.model.is_generating(),
                    );
                    self.daisyrose_customized |= daisyrose_changed;
                    self.recovery_dirty |= daisyrose_changed;
                    self.recovery_dirty |= extra_lora_preferences(
                        ui,
                        &self.extra_adapters,
                        &mut self.extra_lora_states,
                        !self.model.is_generating(),
                    );
                    let residual_changed = residual_projection_preferences(
                        ui,
                        &mut self.residual_projection,
                        !self.model.is_generating(),
                    );
                    self.residual_projection.customized |= residual_changed;
                    self.recovery_dirty |= residual_changed;
                    ui.add_space(12.0);
                    ui.separator();
                    self.recovery_dirty |= cognitive_preferences(
                        ui,
                        &mut self.cognitive,
                        self.cognitive_controls_available,
                        self.enable_thinking,
                        !self.model.is_generating(),
                    );
                });
        });
        ui.add_space(12.0);
        if ui
            .add_enabled(
                !self.model.is_generating(),
                egui::Button::new("Reset response settings"),
            )
            .on_disabled_hover_text("Wait for the current response to finish.")
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .clicked()
        {
            self.reset_response_settings();
        }
    }

    fn weight_edit_actions(&mut self, ui: &mut egui::Ui) {
        let available = self.daisyrose_available
            || !self.extra_adapters.is_empty()
            || self.residual_projection.readiness.available;
        if !available && !self.compacted_ffn_active {
            return;
        }
        ui.add_space(12.0);
        ui.separator();
        ui.add_space(8.0);
        ui.label(controls::strong_text(ui, "Weight edits", 15.0));
        if available {
            ui.add_enabled_ui(self.model == super::super::ModelLifecycle::Ready, |ui| {
                ui.horizontal_wrapped(|ui| {
                    if ui.button("Disable adapters and steering").clicked() {
                        self.bypass_weight_edits();
                        self.recovery_dirty = true;
                    }
                    if ui.button("Use loaded defaults").clicked() {
                        self.restore_weight_edit_defaults();
                        self.recovery_dirty = true;
                    }
                });
            });
            ui.label(
                RichText::new("These controls affect this conversation only.")
                    .small()
                    .weak(),
            );
        }
        if self.compacted_ffn_active {
            ui.label(
                RichText::new(
                    "FFN compaction stays active until you relaunch without the compacted plan.",
                )
                .small(),
            );
        }
    }
}

/// Borrow only the values edited by the shared Thinking control.
struct ThinkingPreferences<'a> {
    thinking: &'a mut bool,
    extra_effort: &'a mut bool,
}

impl ThinkingPreferences<'_> {
    fn show(self, ui: &mut egui::Ui, editable: bool, focus: bool) -> bool {
        ui.add_enabled_ui(editable, |ui| {
            ui.spacing_mut().interact_size.y = 28.0;
            let thinking = ui.checkbox(self.thinking, "Thinking");
            if focus && editable {
                thinking.request_focus();
            }
            let mut changed = thinking.changed();
            egui::Frame::new()
                .inner_margin(egui::Margin {
                    left: 22,
                    ..Default::default()
                })
                .show(ui, |ui| {
                    ui.label(
                        RichText::new("Reason before answering. Uses part of the reply limit.")
                            .small()
                            .weak(),
                    );
                });
            ui.add_space(12.0);
            changed |= ui.checkbox(self.extra_effort, "Extra effort").changed();
            egui::Frame::new()
                .inner_margin(egui::Margin {
                    left: 22,
                    ..Default::default()
                })
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(
                            "Plan, draft and review. Experimental; takes longer and may not improve answers.",
                        )
                        .small()
                        .weak(),
                    );
                });
            changed
        })
        .inner
    }
}

fn reply_preferences(
    ui: &mut egui::Ui,
    output_budget: &mut usize,
    auto_continue: &mut bool,
    editable: bool,
) -> bool {
    ui.label(controls::strong_text(ui, "Reply length", 15.0));
    ui.add_space(8.0);
    let before_budget = *output_budget;
    let before_continue = *auto_continue;
    ui.add_enabled_ui(editable, |ui| {
        egui::Grid::new("reply-preferences-grid")
            .num_columns(2)
            .spacing([16.0, 6.0])
            .min_row_height(32.0)
            .show(ui, |ui| {
                let label =
                    ui.add(egui::Label::new("Output cap").wrap_mode(egui::TextWrapMode::Extend));
                egui::ComboBox::from_id_salt("output-cap")
                    .selected_text(format!(
                        "{} tokens",
                        OUTPUT_TOKENS.get(*output_budget).copied().unwrap_or(4096)
                    ))
                    .show_ui(ui, |ui| {
                        for (index, tokens) in OUTPUT_TOKENS.iter().enumerate() {
                            ui.selectable_value(output_budget, index, format!("{tokens} tokens"));
                        }
                    })
                    .response
                    .labelled_by(label.id);
                ui.end_row();
            });
        ui.add_space(8.0);
        ui.checkbox(auto_continue, "Auto-continue long responses");
    });
    ui.add_space(4.0);
    ui.label(
        RichText::new(
            "Automatically continues responses that reach the output cap as one seamless message \
             while context remains.",
        )
        .small()
        .weak(),
    );
    ui.add_space(8.0);
    ui.label(RichText::new("The output cap includes thinking. A smaller cap leaves more room for your conversation. Open Context for the capacity selected for this model.").small().weak());
    before_budget != *output_budget || before_continue != *auto_continue
}

fn loaded_daisyrose_summary(max_rank: Option<u16>, fingerprint: Option<&str>) -> Option<String> {
    match (max_rank, fingerprint.and_then(|sha| sha.get(..12))) {
        (Some(rank), Some(prefix)) => Some(format!("Loaded: rank \u{2264}{rank} · {prefix}")),
        (Some(rank), None) => Some(format!("Loaded: rank \u{2264}{rank}")),
        (None, Some(prefix)) => Some(format!("Loaded: {prefix}")),
        (None, None) => None,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Borrowed UI settings arguments avoid coupling presentation to State."
)]
fn daisyrose_preferences(
    ui: &mut egui::Ui,
    available: bool,
    default_scale_tenths: u8,
    max_rank: Option<u16>,
    fingerprint: Option<&str>,
    enabled: &mut bool,
    scale: &mut f32,
    editable: bool,
) -> bool {
    ui.add_space(12.0);
    ui.separator();
    ui.add_space(8.0);
    ui.label(controls::strong_text(ui, "DaisyRose multi-rank LoRA", 15.0));
    ui.label(
        RichText::new("The primary adapter changes the model’s responses. Set its strength below.")
            .small()
            .weak(),
    );
    ui.add_space(8.0);
    let mut changed = ui
        .add_enabled_ui(editable && available, |ui| {
            ui.checkbox(enabled, "Enable DaisyRose adapter").changed()
        })
        .inner;
    changed |= ui
        .add_enabled_ui(editable && available && *enabled, |ui| {
            ui.add(
                egui::Slider::new(scale, 0.0..=2.0)
                    .step_by(0.1)
                    .fixed_decimals(1)
                    .text("DaisyRose scale"),
            )
            .changed()
        })
        .inner;
    let help: std::borrow::Cow<'static, str> = if !available {
        std::borrow::Cow::Borrowed(
            "Unavailable for this launch (not configured, opted out with --no-daisyrose-lora, or omitted under memory limits).",
        )
    } else if *enabled {
        std::borrow::Cow::Owned(format!(
            "0 disables contribution. Default: {}.{}. Applies to your next response.",
            default_scale_tenths / 10,
            default_scale_tenths % 10
        ))
    } else if default_scale_tenths > 0 {
        std::borrow::Cow::Owned(format!(
            "Disabled for this conversation. New conversations default to {}.{}. Enable DaisyRose above to adjust its scale.",
            default_scale_tenths / 10,
            default_scale_tenths % 10
        ))
    } else {
        std::borrow::Cow::Borrowed("Enable DaisyRose above to adjust its scale.")
    };
    ui.label(RichText::new(help.as_ref()).small().weak());
    if available && let Some(summary) = loaded_daisyrose_summary(max_rank, fingerprint) {
        ui.label(RichText::new(summary).small().weak());
    }
    changed
}

fn extra_lora_preferences(
    ui: &mut egui::Ui,
    adapters: &[crate::client::ExtraAdapterReadiness],
    states: &mut Vec<crate::client::ExtraLoraSlotState>,
    editable: bool,
) -> bool {
    if adapters.is_empty() {
        return false;
    }
    let mut changed = false;
    ui.add_space(12.0);
    ui.separator();
    ui.add_space(8.0);
    ui.label(controls::strong_text(ui, "Stacked extra LoRAs", 15.0));
    for adapter in adapters {
        let slot_state = if let Some(index) = states
            .iter()
            .position(|entry| entry.slot_id == adapter.slot_id)
        {
            &mut states[index]
        } else {
            states.push(adapter.initial_state());
            let index = states.len() - 1;
            &mut states[index]
        };
        let mut header = format!("Slot {} (rank {})", adapter.slot_id, adapter.max_rank);
        if let Some(prefix) = adapter.fingerprint.get(..12) {
            header.push_str(" · ");
            header.push_str(prefix);
        }
        ui.add_space(6.0);
        ui.label(RichText::new(header).small().weak());
        changed |= ui
            .add_enabled_ui(editable, |ui| {
                ui.checkbox(
                    &mut slot_state.enabled,
                    format!("Enable extra LoRA slot {}", adapter.slot_id),
                )
                .changed()
            })
            .inner;
        changed |= ui
            .add_enabled_ui(editable && slot_state.enabled, |ui| {
                ui.add(
                    egui::Slider::new(&mut slot_state.scale, 0.0..=2.0)
                        .step_by(0.1)
                        .fixed_decimals(1)
                        .text(format!("Slot {} scale", adapter.slot_id)),
                )
                .changed()
            })
            .inner;
    }
    changed
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum LayerBandPreset {
    All,
    Surgical,
    LatePeak,
    Custom,
}

impl LayerBandPreset {
    const fn from_bounds(layer_min: Option<u8>, layer_max: Option<u8>) -> Self {
        use bonsai_cpu_policy::residual_projection::{
            LATE_PEAK_LAYER_MAX, LATE_PEAK_LAYER_MIN, SURGICAL_LAYER_MAX, SURGICAL_LAYER_MIN,
        };
        match (layer_min, layer_max) {
            (None, None) => Self::All,
            (Some(SURGICAL_LAYER_MIN), Some(SURGICAL_LAYER_MAX)) => Self::Surgical,
            (Some(LATE_PEAK_LAYER_MIN), Some(LATE_PEAK_LAYER_MAX)) => Self::LatePeak,
            _ => Self::Custom,
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::All => "All layers (0\u{2013}63)",
            Self::Surgical => "Mid-late surgical (24\u{2013}47)",
            Self::LatePeak => "Late peak (40\u{2013}63)",
            Self::Custom => "Custom",
        }
    }
}

fn residual_projection_preferences(
    ui: &mut egui::Ui,
    state: &mut crate::window::ResidualProjectionState,
    editable: bool,
) -> bool {
    use bonsai_cpu_policy::residual_projection::{
        LATE_PEAK_LAYER_MAX, LATE_PEAK_LAYER_MIN, MAX_RESIDUAL_THRESHOLD, RESIDUAL_LAYER_COUNT,
        SURGICAL_LAYER_MAX, SURGICAL_LAYER_MIN,
    };

    ui.add_space(12.0);
    ui.separator();
    ui.add_space(8.0);
    ui.label(controls::strong_text(
        ui,
        "Residual steering (abliteration)",
        15.0,
    ));
    ui.label(
        RichText::new(
            "Optional runtime output-space projection layered atop base weights and DaisyRose without modifying stored weights.",
        )
        .small()
        .weak(),
    );
    ui.add_space(8.0);
    let available = state.readiness.available;
    let is_v2 = state.readiness.is_v2;
    if available {
        let format_badge = if is_v2 {
            "Artifact format: v2 (SB2STR02)"
        } else {
            "Artifact format: v1 (single vector)"
        };
        ui.label(RichText::new(format_badge).small().weak());
        ui.add_space(4.0);
    }
    let controls_enabled = editable && available && state.enabled;
    let mut changed = ui
        .add_enabled_ui(editable && available, |ui| {
            ui.checkbox(&mut state.enabled, "Enable residual steering")
                .changed()
        })
        .inner;
    changed |= ui
        .add_enabled_ui(controls_enabled, |ui| {
            let mut inner_changed = ui
                .add(
                    egui::Slider::new(&mut state.scale, 0.0..=2.0)
                        .step_by(0.1)
                        .fixed_decimals(1)
                        .text("Scale"),
                )
                .changed();
            inner_changed |= ui
                .checkbox(&mut state.norm_preserving, "Preserve residual norm")
                .changed();

            let max_layer = RESIDUAL_LAYER_COUNT - 1;
            let custom_band_id = ui.make_persistent_id("residual-layer-band-custom");
            let custom_active = ui
                .data(|d| d.get_temp::<Option<(Option<u8>, Option<u8>)>>(custom_band_id))
                .flatten()
                == Some((state.layer_min, state.layer_max));
            let mut preset = if custom_active {
                LayerBandPreset::Custom
            } else {
                LayerBandPreset::from_bounds(state.layer_min, state.layer_max)
            };
            let before_preset = preset;
            ui.add_space(4.0);
            egui::Grid::new("residual-steering-band-grid")
                .num_columns(2)
                .spacing([16.0, 6.0])
                .min_row_height(32.0)
                .show(ui, |ui| {
                    let label = ui
                        .add(egui::Label::new("Layer band").wrap_mode(egui::TextWrapMode::Extend));
                    egui::ComboBox::from_id_salt("residual-layer-band")
                        .selected_text(preset.label())
                        .show_ui(ui, |ui| {
                            for option in [
                                LayerBandPreset::All,
                                LayerBandPreset::Surgical,
                                LayerBandPreset::LatePeak,
                                LayerBandPreset::Custom,
                            ] {
                                ui.selectable_value(&mut preset, option, option.label());
                            }
                        })
                        .response
                        .labelled_by(label.id);
                    ui.end_row();
                });
            if preset != before_preset {
                match preset {
                    LayerBandPreset::All => {
                        state.layer_min = None;
                        state.layer_max = None;
                        ui.data_mut(|d| {
                            d.insert_temp::<Option<(Option<u8>, Option<u8>)>>(custom_band_id, None);
                        });
                    }
                    LayerBandPreset::Surgical => {
                        state.layer_min = Some(SURGICAL_LAYER_MIN);
                        state.layer_max = Some(SURGICAL_LAYER_MAX);
                        ui.data_mut(|d| {
                            d.insert_temp::<Option<(Option<u8>, Option<u8>)>>(custom_band_id, None);
                        });
                    }
                    LayerBandPreset::LatePeak => {
                        state.layer_min = Some(LATE_PEAK_LAYER_MIN);
                        state.layer_max = Some(LATE_PEAK_LAYER_MAX);
                        ui.data_mut(|d| {
                            d.insert_temp::<Option<(Option<u8>, Option<u8>)>>(custom_band_id, None);
                        });
                    }
                    LayerBandPreset::Custom => {
                        let lo = state.layer_min.unwrap_or(0).min(max_layer);
                        let hi = state.layer_max.unwrap_or(max_layer).min(max_layer).max(lo);
                        state.layer_min = Some(lo);
                        state.layer_max = Some(hi);
                        ui.data_mut(|d| {
                            d.insert_temp::<Option<(Option<u8>, Option<u8>)>>(
                                custom_band_id,
                                Some((state.layer_min, state.layer_max)),
                            );
                        });
                    }
                }
                inner_changed = true;
            }
            if preset == LayerBandPreset::Custom {
                let mut lo = state.layer_min.unwrap_or(0).min(max_layer);
                let mut hi = state.layer_max.unwrap_or(max_layer).min(max_layer).max(lo);
                let lo_changed = ui
                    .add(egui::Slider::new(&mut lo, 0..=max_layer).text("Min layer"))
                    .changed();
                let hi_changed = ui
                    .add(egui::Slider::new(&mut hi, 0..=max_layer).text("Max layer"))
                    .changed();
                if lo_changed {
                    if lo > hi {
                        hi = lo;
                    }
                    state.layer_min = Some(lo);
                    state.layer_max = Some(hi);
                    ui.data_mut(|d| {
                        d.insert_temp::<Option<(Option<u8>, Option<u8>)>>(
                            custom_band_id,
                            Some((state.layer_min, state.layer_max)),
                        );
                    });
                    inner_changed = true;
                } else if hi_changed {
                    if hi < lo {
                        lo = hi;
                    }
                    state.layer_min = Some(lo);
                    state.layer_max = Some(hi);
                    ui.data_mut(|d| {
                        d.insert_temp::<Option<(Option<u8>, Option<u8>)>>(
                            custom_band_id,
                            Some((state.layer_min, state.layer_max)),
                        );
                    });
                    inner_changed = true;
                }
            }
            inner_changed
        })
        .inner;

    let threshold_supported = state.readiness.threshold_supported;
    let threshold_controls_enabled = controls_enabled && threshold_supported && !is_v2;
    let mut rectified = state.threshold.is_some();
    let rectified_changed = ui
        .add_enabled_ui(threshold_controls_enabled, |ui| {
            ui.checkbox(&mut rectified, "Half-space rectification")
                .changed()
        })
        .inner;
    if rectified_changed {
        if rectified {
            if state.threshold.is_none() {
                state.threshold = Some(0.0);
            }
        } else {
            state.threshold = None;
        }
        changed = true;
    }

    let mut threshold_value = state.threshold.unwrap_or(0.0);
    let threshold_changed = ui
        .add_enabled_ui(threshold_controls_enabled && rectified, |ui| {
            ui.horizontal(|ui| {
                let label = ui.label("Activation threshold");
                let resp = ui
                    .add(
                        egui::DragValue::new(&mut threshold_value)
                            .range(0.0..=MAX_RESIDUAL_THRESHOLD)
                            .speed(0.05)
                            .fixed_decimals(2),
                    )
                    .labelled_by(label.id);
                ui.label(
                    RichText::new("0.0 = positive half-space / >0 = margin")
                        .small()
                        .weak(),
                );
                resp.changed()
            })
            .inner
        })
        .inner;
    if threshold_changed {
        let normalized = if threshold_value == 0.0 {
            0.0
        } else {
            threshold_value
        };
        state.threshold = Some(normalized);
        changed = true;
    }
    if available {
        if is_v2 {
            ui.label(
                RichText::new(
                    "Global threshold disabled for v2 SB2STR02 bundles (uses per-layer embedded thresholds).",
                )
                .small()
                .weak(),
            );
        } else if !threshold_supported {
            ui.label(
                RichText::new(
                    "Half-space threshold requires Prism v0.1.49+ on non-Vulkan placement.",
                )
                .small()
                .weak(),
            );
        }
    }

    let tenths = state.readiness.default_scale_tenths;
    let help: std::borrow::Cow<'static, str> = if !available {
        std::borrow::Cow::Borrowed(
            "Unavailable for this launch (requires Prism v0.1.42+, configured direction, and not opted out with --no-residual-direction).",
        )
    } else if state.enabled {
        std::borrow::Cow::Owned(format!(
            "0 disables projection. Default scale: {}.{}. Norm preservation {}. Applies to your next response.",
            tenths / 10,
            tenths % 10,
            if state.readiness.default_norm_preserving {
                "on"
            } else {
                "off"
            },
        ))
    } else {
        std::borrow::Cow::Owned(format!(
            "Disabled for this conversation (opt-in default: {} at scale {}.{}). Enable residual steering above to adjust its scale.",
            if state.readiness.default_enabled {
                "on"
            } else {
                "off"
            },
            tenths / 10,
            tenths % 10,
        ))
    };
    ui.label(RichText::new(help.as_ref()).small().weak());
    if available
        && let Some(prefix) = state
            .readiness
            .fingerprint
            .as_deref()
            .and_then(|sha| sha.get(..12))
    {
        ui.label(
            RichText::new(format!("Verified direction: {prefix}"))
                .small()
                .weak(),
        );
    }
    changed
}

fn cognitive_preferences(
    ui: &mut egui::Ui,
    cognitive: &mut crate::client::CognitiveOptions,
    runtime_supported: bool,
    thinking_enabled: bool,
    editable: bool,
) -> bool {
    use crate::client::{ExtraEffortStrategy, ReasoningEffort, SamplingPreset, ThinkingBudgetMode};

    ui.add_space(8.0);
    ui.label(controls::strong_text(
        ui,
        "Cognitive & sampling controls",
        15.0,
    ));
    ui.add_space(6.0);
    let before = *cognitive;
    let runtime_editable = editable && runtime_supported;
    egui::Grid::new("cognitive-preferences-grid")
        .num_columns(2)
        .spacing([16.0, 6.0])
        .min_row_height(32.0)
        .show(ui, |ui| {
            let label = ui
                .add_enabled_ui(editable, |ui| {
                    ui.add(
                        egui::Label::new("Extra effort strategy")
                            .wrap_mode(egui::TextWrapMode::Extend),
                    )
                })
                .inner;
            ui.add_enabled_ui(editable, |ui| {
                egui::ComboBox::from_id_salt("extra-effort-strategy")
                    .selected_text(cognitive.extra_effort_strategy.label())
                    .show_ui(ui, |ui| {
                        for option in [
                            ExtraEffortStrategy::PlanDraftReview,
                            ExtraEffortStrategy::MultiDraftSynthesis,
                            ExtraEffortStrategy::SequentialThinking,
                        ] {
                            ui.selectable_value(
                                &mut cognitive.extra_effort_strategy,
                                option,
                                option.label(),
                            );
                        }
                    })
                    .response
                    .labelled_by(label.id);
            });
            ui.end_row();

            let label = ui
                .add_enabled_ui(runtime_editable, |ui| {
                    ui.add(
                        egui::Label::new("Reasoning effort").wrap_mode(egui::TextWrapMode::Extend),
                    )
                })
                .inner;
            ui.add_enabled_ui(runtime_editable, |ui| {
                egui::ComboBox::from_id_salt("reasoning-effort")
                    .selected_text(cognitive.reasoning_effort.label())
                    .show_ui(ui, |ui| {
                        for option in [
                            ReasoningEffort::Low,
                            ReasoningEffort::Medium,
                            ReasoningEffort::XHigh,
                        ] {
                            ui.selectable_value(
                                &mut cognitive.reasoning_effort,
                                option,
                                option.label(),
                            );
                        }
                    })
                    .response
                    .labelled_by(label.id);
            });
            ui.end_row();

            let budget_enabled = runtime_editable && thinking_enabled;
            let label = ui
                .add_enabled_ui(budget_enabled, |ui| {
                    ui.add(
                        egui::Label::new("Thinking budget").wrap_mode(egui::TextWrapMode::Extend),
                    )
                })
                .inner;
            ui.add_enabled_ui(budget_enabled, |ui| {
                egui::ComboBox::from_id_salt("thinking-budget")
                    .selected_text(cognitive.thinking_budget.label())
                    .show_ui(ui, |ui| {
                        for option in [
                            ThinkingBudgetMode::Unbounded,
                            ThinkingBudgetMode::Concise,
                            ThinkingBudgetMode::Balanced,
                            ThinkingBudgetMode::Deep,
                        ] {
                            ui.selectable_value(
                                &mut cognitive.thinking_budget,
                                option,
                                option.label(),
                            );
                        }
                    })
                    .response
                    .labelled_by(label.id);
            });
            ui.end_row();

            let label = ui
                .add_enabled_ui(runtime_editable, |ui| {
                    ui.add(
                        egui::Label::new("Sampling preset").wrap_mode(egui::TextWrapMode::Extend),
                    )
                })
                .inner;
            ui.add_enabled_ui(runtime_editable, |ui| {
                egui::ComboBox::from_id_salt("sampling-preset")
                    .selected_text(cognitive.sampling_preset.label())
                    .show_ui(ui, |ui| {
                        for option in [
                            SamplingPreset::Canonical,
                            SamplingPreset::Precise,
                            SamplingPreset::BalancedDry,
                            SamplingPreset::TempQuantDry,
                            SamplingPreset::Creative,
                        ] {
                            ui.selectable_value(
                                &mut cognitive.sampling_preset,
                                option,
                                option.label(),
                            );
                        }
                    })
                    .response
                    .labelled_by(label.id);
            });
            ui.end_row();
        });
    if !runtime_supported {
        ui.add_space(4.0);
        ui.label(
            RichText::new(
                "Reasoning effort, soft thinking budget, and calibrated sampling presets require \
                 a compatible runtime release.",
            )
            .small()
            .weak(),
        );
    }
    before != *cognitive
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::ResidualProjectionReadiness;
    use crate::window::ResidualProjectionState;
    use egui_kittest::{Harness, kittest::Queryable as _};

    #[test]
    fn residual_threshold_hint_is_gated_on_availability_and_mentions_non_vulkan() {
        let mut harness = Harness::builder().with_size([520.0, 520.0]).build_ui_state(
            |ui, state: &mut ResidualProjectionState| {
                let _ = residual_projection_preferences(ui, state, true);
            },
            ResidualProjectionState::default(),
        );
        harness.run();
        assert!(
            harness
                .query_by_label_contains("Half-space threshold")
                .is_none()
        );
        assert!(harness.query_by_label_contains("SB2STR02").is_none());

        harness.state_mut().readiness = ResidualProjectionReadiness {
            available: true,
            is_v2: false,
            threshold_supported: false,
            ..ResidualProjectionReadiness::default()
        };
        harness.run();
        assert!(
            harness
                .query_by_label_contains(
                    "Half-space threshold requires Prism v0.1.49+ on non-Vulkan placement."
                )
                .is_some()
        );

        harness.state_mut().readiness.is_v2 = true;
        harness.run();
        assert!(
            harness
                .query_by_label_contains(
                    "Global threshold disabled for v2 SB2STR02 bundles (uses per-layer embedded thresholds)."
                )
                .is_some()
        );
    }

    #[test]
    fn residual_custom_band_preset_tracks_exact_bounds_across_conversation_switches() {
        use egui_kittest::kittest::NodeT as _;

        let state = ResidualProjectionState {
            readiness: ResidualProjectionReadiness {
                available: true,
                ..ResidualProjectionReadiness::default()
            },
            enabled: true,
            ..ResidualProjectionState::default()
        };
        let mut harness = Harness::builder().with_size([520.0, 520.0]).build_ui_state(
            |ui, state: &mut ResidualProjectionState| {
                let _ = residual_projection_preferences(ui, state, true);
            },
            state,
        );
        harness.run();

        let combo = harness.get_by_role_and_label(egui::Role::ComboBox, "Layer band");
        assert_eq!(
            combo.accesskit_node().value().as_deref(),
            Some("All layers (0–63)")
        );

        // Select Custom from the Layer band combo box.
        combo.click();
        harness.run();
        harness.get_by_label("Custom").click();
        harness.run();
        assert_eq!(harness.state().layer_min, Some(0));
        assert_eq!(harness.state().layer_max, Some(63));
        assert!(
            harness
                .query_by_role_and_label(egui::Role::Slider, "Min layer")
                .is_some()
        );
        assert_eq!(
            harness
                .get_by_role_and_label(egui::Role::ComboBox, "Layer band")
                .accesskit_node()
                .value()
                .as_deref(),
            Some("Custom")
        );

        // Switching to a conversation with All layers (None, None) must not stay on Custom.
        harness.state_mut().layer_min = None;
        harness.state_mut().layer_max = None;
        harness.run();
        assert_eq!(
            harness
                .get_by_role_and_label(egui::Role::ComboBox, "Layer band")
                .accesskit_node()
                .value()
                .as_deref(),
            Some("All layers (0–63)")
        );
        assert!(
            harness
                .query_by_role_and_label(egui::Role::Slider, "Min layer")
                .is_none()
        );
    }
}
