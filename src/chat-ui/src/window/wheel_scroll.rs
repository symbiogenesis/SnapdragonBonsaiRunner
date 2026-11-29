//! Smooth mouse-wheel and high-resolution scroll input filtering.
//!
//! `egui::WheelState` flushes `unprocessed_wheel_delta` in one frame as soon as
//! the remaining magnitude drops below `1.0` point, creating a visible snap at
//! the end of a scroll, and treats Windows Precision Touchpad `LineDelta`
//! events as discrete mouse-wheel notches. `WheelScroll` intercepts wheel
//! events in `raw_input_hook` and feeds `smooth_scroll_delta` in `App::logic`:
//! high-resolution touchpad/pixel deltas pass through 1:1 with zero added lag,
//! while discrete wheel notches glide smoothly to a finite-time sub-pixel stop.

use eframe::egui;

const GLIDE_TAU: f32 = 0.055;
const GLIDE_MIN_SPEED: f32 = 14.0;
const HIGH_RES_WINDOW_SECS: f64 = 0.30;
const MAX_DELTA: f32 = 4096.0;
const FRACT_EPSILON: f32 = 1e-4;
const STOP_EPSILON: f32 = 0.01;
const MIN_DT: f32 = 1.0 / 240.0;
const MAX_DT: f32 = 1.0 / 24.0;

/// Per-frame wheel input filter owned by the native chat window.
pub(super) struct WheelScroll {
    direct: egui::Vec2,
    glide: egui::Vec2,
    high_res_until: f64,
}

impl Default for WheelScroll {
    fn default() -> Self {
        Self {
            direct: egui::Vec2::ZERO,
            glide: egui::Vec2::ZERO,
            high_res_until: f64::NEG_INFINITY,
        }
    }
}

impl WheelScroll {
    /// Capture wheel events from raw input before `egui::WheelState` processes them.
    pub(super) fn capture(&mut self, ctx: &egui::Context, raw_input: &mut egui::RawInput) {
        let options = ctx.options(|opts| opts.input_options);
        let viewport_height = raw_input
            .screen_rect
            .unwrap_or_else(|| ctx.content_rect())
            .height()
            .max(1.0);
        self.capture_events(raw_input, options, viewport_height);
    }

    fn capture_events(
        &mut self,
        raw_input: &mut egui::RawInput,
        options: egui::InputOptions,
        viewport_height: f32,
    ) {
        let now = raw_input.time;
        raw_input.events.retain(|event| match *event {
            egui::Event::WindowFocused(false)
            | egui::Event::PointerButton { pressed: true, .. } => {
                self.glide = egui::Vec2::ZERO;
                true
            }
            egui::Event::MouseWheel {
                unit,
                delta,
                phase,
                source,
                modifiers,
            } => {
                if modifiers.matches_any(options.zoom_modifier) {
                    self.glide = egui::Vec2::ZERO;
                    return true;
                }
                if phase != egui::TouchPhase::Move {
                    if matches!(phase, egui::TouchPhase::End | egui::TouchPhase::Cancel) {
                        self.glide = egui::Vec2::ZERO;
                    }
                    return true;
                }
                if !delta.x.is_finite() || !delta.y.is_finite() {
                    return false;
                }

                let is_high_res = unit == egui::MouseWheelUnit::Point
                    || matches!(
                        source,
                        egui::MouseWheelSource::Trackpad | egui::MouseWheelSource::Momentum
                    )
                    || (unit == egui::MouseWheelUnit::Line
                        && (delta.x.fract().abs() > FRACT_EPSILON
                            || delta.y.fract().abs() > FRACT_EPSILON));
                if is_high_res && let Some(t) = now {
                    self.high_res_until = t + HIGH_RES_WINDOW_SECS;
                }
                let use_direct = is_high_res || now.is_some_and(|t| t <= self.high_res_until);

                let mut delta_pt = match unit {
                    egui::MouseWheelUnit::Point => delta,
                    egui::MouseWheelUnit::Line => delta * options.line_scroll_speed,
                    egui::MouseWheelUnit::Page => delta * viewport_height,
                };
                let is_horizontal = modifiers.matches_any(options.horizontal_scroll_modifier);
                let is_vertical = modifiers.matches_any(options.vertical_scroll_modifier);
                if is_horizontal && !is_vertical {
                    delta_pt = egui::vec2(delta_pt.x + delta_pt.y, 0.0);
                } else if !is_horizontal && is_vertical {
                    delta_pt = egui::vec2(0.0, delta_pt.x + delta_pt.y);
                }

                for d in 0..2 {
                    let step = delta_pt[d].clamp(-MAX_DELTA, MAX_DELTA);
                    if step == 0.0 {
                        continue;
                    }
                    if self.glide[d] * step < 0.0 {
                        self.glide[d] = 0.0;
                    }
                    if use_direct {
                        self.direct[d] = (self.direct[d] + step).clamp(-MAX_DELTA, MAX_DELTA);
                    } else {
                        self.glide[d] = (self.glide[d] + step).clamp(-MAX_DELTA, MAX_DELTA);
                    }
                }
                false
            }
            _ => true,
        });
    }

    /// Inject this frame's direct and smoothed wheel deltas into `egui::InputState`.
    pub(super) fn apply(&mut self, ctx: &egui::Context) {
        if ctx.current_pass_index() != 0 {
            return;
        }
        let dt = ctx.input(|input| input.stable_dt).clamp(MIN_DT, MAX_DT);
        let step = self.take_step(dt);
        if step != egui::Vec2::ZERO {
            ctx.input_mut(|input| input.smooth_scroll_delta += step);
        }
        if self.glide != egui::Vec2::ZERO {
            ctx.request_repaint();
        }
    }

    fn take_step(&mut self, dt: f32) -> egui::Vec2 {
        let mut step = std::mem::take(&mut self.direct);
        if self.glide != egui::Vec2::ZERO {
            let decay = (-dt / GLIDE_TAU).exp();
            let bias = GLIDE_MIN_SPEED * GLIDE_TAU;
            for d in 0..2 {
                let rem = self.glide[d];
                if rem == 0.0 {
                    continue;
                }
                let mag = rem.abs();
                let next = ((mag + bias) * decay - bias).max(0.0);
                let next = if next < STOP_EPSILON { 0.0 } else { next };
                step[d] += (mag - next).copysign(rem);
                self.glide[d] = if next == 0.0 { 0.0 } else { next.copysign(rem) };
            }
        }
        step
    }

    /// Discard any pending scroll glide (for example on conversation switches).
    pub(super) fn cancel(&mut self) {
        self.direct = egui::Vec2::ZERO;
        self.glide = egui::Vec2::ZERO;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn wheel_event(
        unit: egui::MouseWheelUnit,
        delta: egui::Vec2,
        modifiers: egui::Modifiers,
    ) -> egui::Event {
        egui::Event::MouseWheel {
            unit,
            delta,
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Unknown,
            modifiers,
        }
    }

    #[test]
    fn discrete_wheel_glides_monotonically_without_end_snap_at_60hz_and_120hz() {
        for dt in [1.0_f32 / 60.0, 1.0_f32 / 120.0] {
            let mut wheel = WheelScroll::default();
            let options = egui::InputOptions::default();
            let mut raw = egui::RawInput {
                time: Some(1.0),
                events: vec![wheel_event(
                    egui::MouseWheelUnit::Line,
                    egui::vec2(0.0, -1.0),
                    egui::Modifiers::NONE,
                )],
                ..Default::default()
            };
            wheel.capture_events(&mut raw, options, 700.0);
            assert!(raw.events.is_empty());

            let mut steps = vec![-wheel.take_step(dt).y];
            while wheel.glide != egui::Vec2::ZERO && steps.len() < 40 {
                steps.push(-wheel.take_step(dt).y);
            }

            assert_eq!(wheel.glide, egui::Vec2::ZERO);
            assert!(steps.len() <= 35, "expected finite settle, got {steps:?}");
            let total: f32 = steps.iter().sum();
            assert!((total - options.line_scroll_speed).abs() < 0.01);
            for pair in steps.windows(2) {
                assert!(
                    pair[1] <= pair[0] + 1e-4,
                    "step must decay monotonically without an end snap: {steps:?}"
                );
            }
        }
    }

    #[test]
    fn precision_touchpad_fractional_lines_pass_through_directly_with_hysteresis() {
        let mut wheel = WheelScroll::default();
        let options = egui::InputOptions::default();

        let mut raw = egui::RawInput {
            time: Some(1.0),
            events: vec![wheel_event(
                egui::MouseWheelUnit::Line,
                egui::vec2(0.0, -0.375),
                egui::Modifiers::NONE,
            )],
            ..Default::default()
        };
        wheel.capture_events(&mut raw, options, 700.0);
        assert_eq!(wheel.glide, egui::Vec2::ZERO);
        let first = wheel.take_step(1.0 / 60.0);
        assert!((first.y - (-0.375 * options.line_scroll_speed)).abs() < 1e-4);

        let mut raw = egui::RawInput {
            time: Some(1.1),
            events: vec![wheel_event(
                egui::MouseWheelUnit::Line,
                egui::vec2(0.0, -1.0),
                egui::Modifiers::NONE,
            )],
            ..Default::default()
        };
        wheel.capture_events(&mut raw, options, 700.0);
        assert_eq!(wheel.glide, egui::Vec2::ZERO);
        let second = wheel.take_step(1.0 / 60.0);
        assert!((second.y - (-options.line_scroll_speed)).abs() < 1e-4);
    }

    #[test]
    fn direction_reversal_pointer_press_and_focus_loss_cancel_glide() {
        let mut wheel = WheelScroll::default();
        let options = egui::InputOptions::default();

        let mut raw = egui::RawInput {
            time: Some(1.0),
            events: vec![wheel_event(
                egui::MouseWheelUnit::Line,
                egui::vec2(0.0, -1.0),
                egui::Modifiers::NONE,
            )],
            ..Default::default()
        };
        wheel.capture_events(&mut raw, options, 700.0);
        assert!(wheel.glide.y < 0.0);

        // Reversal discards prior downward remainder immediately.
        let mut raw = egui::RawInput {
            time: Some(1.016),
            events: vec![wheel_event(
                egui::MouseWheelUnit::Line,
                egui::vec2(0.0, 1.0),
                egui::Modifiers::NONE,
            )],
            ..Default::default()
        };
        wheel.capture_events(&mut raw, options, 700.0);
        assert!(wheel.glide.y > 0.0);

        // Pointer press cancels remaining glide while keeping the click event.
        let mut raw = egui::RawInput {
            time: Some(1.032),
            events: vec![egui::Event::PointerButton {
                pos: egui::pos2(10.0, 10.0),
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            }],
            ..Default::default()
        };
        wheel.capture_events(&mut raw, options, 700.0);
        assert_eq!(wheel.glide, egui::Vec2::ZERO);
        assert_eq!(raw.events.len(), 1);

        // Window focus loss also cancels remaining glide.
        let mut raw = egui::RawInput {
            time: Some(1.048),
            events: vec![wheel_event(
                egui::MouseWheelUnit::Line,
                egui::vec2(0.0, -1.0),
                egui::Modifiers::NONE,
            )],
            ..Default::default()
        };
        wheel.capture_events(&mut raw, options, 700.0);
        assert!(wheel.glide.y < 0.0);
        let mut raw = egui::RawInput {
            time: Some(1.064),
            events: vec![egui::Event::WindowFocused(false)],
            ..Default::default()
        };
        wheel.capture_events(&mut raw, options, 700.0);
        assert_eq!(wheel.glide, egui::Vec2::ZERO);
        assert_eq!(raw.events.len(), 1);
    }

    #[test]
    fn zoom_modifier_passes_through_and_shift_horizontal_glides() {
        let mut wheel = WheelScroll::default();
        let options = egui::InputOptions::default();

        let zoom_ev = wheel_event(
            egui::MouseWheelUnit::Line,
            egui::vec2(0.0, 1.0),
            egui::Modifiers::CTRL,
        );
        let mut raw = egui::RawInput {
            time: Some(1.0),
            events: vec![zoom_ev.clone()],
            ..Default::default()
        };
        wheel.capture_events(&mut raw, options, 700.0);
        assert_eq!(wheel.glide, egui::Vec2::ZERO);
        assert_eq!(raw.events, vec![zoom_ev]);

        let mut raw = egui::RawInput {
            time: Some(1.016),
            events: vec![wheel_event(
                egui::MouseWheelUnit::Line,
                egui::vec2(0.0, -1.0),
                egui::Modifiers::SHIFT,
            )],
            ..Default::default()
        };
        wheel.capture_events(&mut raw, options, 700.0);
        let first = wheel.take_step(1.0 / 60.0);
        let second = wheel.take_step(1.0 / 60.0);
        assert!(first.x < 0.0 && second.x < 0.0);
        assert_eq!((first.y, second.y), (0.0, 0.0));
    }

    #[test]
    fn end_to_end_scroll_area_moves_monotonically_without_residual_repaint_loop() {
        let ctx = egui::Context::default();
        let mut wheel = WheelScroll::default();
        let mut time = 1.0_f64;
        let dt = 1.0_f64 / 120.0;
        let dt_f32 = Duration::from_secs_f64(dt).as_secs_f32();
        let mut offsets = Vec::new();

        let run_frame = |wheel: &mut WheelScroll, time: f64, events: Vec<egui::Event>| -> f32 {
            let mut raw = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(600.0, 400.0),
                )),
                time: Some(time),
                predicted_dt: dt_f32,
                events,
                ..Default::default()
            };
            wheel.capture(&ctx, &mut raw);
            let mut scroll_offset_y = 0.0_f32;
            ctx.run_ui(raw, |ui| {
                wheel.apply(ui.ctx());
                egui::CentralPanel::default().show(ui, |ui| {
                    let out = egui::ScrollArea::vertical()
                        .id_salt("wheel-scroll-e2e")
                        .animated(false)
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.set_min_height(2000.0);
                        });
                    scroll_offset_y = out.state.clamped_offset().y;
                });
            })
            .drop_without_applying_deltas();
            scroll_offset_y
        };

        offsets.push(run_frame(
            &mut wheel,
            time,
            vec![egui::Event::PointerMoved(egui::pos2(200.0, 200.0))],
        ));

        time += dt;
        offsets.push(run_frame(
            &mut wheel,
            time,
            vec![wheel_event(
                egui::MouseWheelUnit::Line,
                egui::vec2(0.0, -1.0),
                egui::Modifiers::NONE,
            )],
        ));

        for _ in 0..40 {
            if wheel.glide == egui::Vec2::ZERO {
                break;
            }
            time += dt;
            offsets.push(run_frame(&mut wheel, time, Vec::new()));
        }
        assert_eq!(wheel.glide, egui::Vec2::ZERO);

        let final_offset = *offsets.last().unwrap_or(&0.0);
        for _ in 0..10 {
            time += dt;
            assert_eq!(run_frame(&mut wheel, time, Vec::new()), final_offset);
            if !ctx.has_requested_repaint() {
                break;
            }
        }
        assert!(!ctx.has_requested_repaint());
        assert!((final_offset - 40.0).abs() < 0.05);

        let deltas: Vec<f32> = offsets.windows(2).map(|w| w[1] - w[0]).collect();
        for pair in deltas.windows(2) {
            assert!(
                pair[1] <= pair[0] + 1e-4,
                "ScrollArea deltas must decay monotonically: {deltas:?}"
            );
        }
    }
}
