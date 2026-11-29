//! Smooth mouse-wheel and high-resolution scroll input filtering.
//!
//! `egui::WheelState` flushes `unprocessed_wheel_delta` in one frame as soon as
//! the remaining magnitude drops below `1.0` point, creating a visible catch/snap
//! at the end of a scroll, and treats Windows Precision Touchpad `LineDelta`
//! events as discrete mouse-wheel notches. This pre-filter smooths discrete
//! wheel notches with a finite-time analytical stop (zero snap cliff) and feeds
//! `egui` only sub-`8.0`-point `MouseWheelUnit::Point` chunks so `egui` applies
//! them directly without double-smoothing or snapping.

use eframe::egui;
use std::time::Duration;

const DISCRETE_DECAY_TAU: f32 = 0.055;
const DISCRETE_MIN_SPEED: f32 = 25.0;
const HIGH_RES_WINDOW_SECS: f64 = 0.35;
const MAX_SMOOTH_CHUNK_LEN: f32 = 7.0;
const MAX_EVENT_DELTA: f32 = 4096.0;
const FRACT_EPSILON: f32 = 1e-4;
const STOP_EPSILON: f32 = 0.005;
const MIN_DT: f32 = 1.0 / 240.0;
const MAX_DT: f32 = 1.0 / 24.0;
const DEFAULT_DT: f32 = 1.0 / 60.0;

/// Per-frame wheel input pre-filter owned by the native chat window.
pub(super) struct WheelSmoother {
    remaining: egui::Vec2,
    last_time: Option<f64>,
    last_high_res_time: f64,
    frame_dt: f32,
    has_measured_dt: bool,
    was_animating: bool,
}

impl Default for WheelSmoother {
    fn default() -> Self {
        Self {
            remaining: egui::Vec2::ZERO,
            last_time: None,
            last_high_res_time: f64::NEG_INFINITY,
            frame_dt: DEFAULT_DT,
            has_measured_dt: false,
            was_animating: false,
        }
    }
}

impl WheelSmoother {
    /// Filter raw input wheel events using the current context's input options.
    pub(super) fn process_raw_input(
        &mut self,
        ctx: &egui::Context,
        raw_input: &mut egui::RawInput,
    ) {
        let options = ctx.options(|opts| opts.input_options);
        let viewport_height = raw_input
            .screen_rect
            .unwrap_or_else(|| ctx.content_rect())
            .height()
            .max(1.0);
        self.process_events(raw_input, options, viewport_height);
    }

    /// Filter raw input wheel events with explicit input options and viewport height.
    pub(super) fn process_events(
        &mut self,
        raw_input: &mut egui::RawInput,
        options: egui::InputOptions,
        viewport_height: f32,
    ) {
        let now = raw_input.time;
        let raw_dt = now.zip(self.last_time).map(|(current, prev)| {
            Duration::from_secs_f64((current - prev).clamp(0.0, 0.5)).as_secs_f32()
        });
        if self.was_animating
            && let Some(measured) = raw_dt
            && (MIN_DT..=MAX_DT).contains(&measured)
        {
            self.frame_dt = if self.has_measured_dt {
                0.8 * self.frame_dt + 0.2 * measured
            } else {
                measured
            };
            self.has_measured_dt = true;
        }
        let dt = if self.was_animating
            && let Some(measured) = raw_dt
            && measured > 0.0
            && measured <= 0.05
        {
            measured
        } else if self.has_measured_dt {
            self.frame_dt
        } else {
            raw_input.predicted_dt.clamp(MIN_DT, 1.0 / 30.0)
        };
        self.last_time = now;

        let incoming = std::mem::take(&mut raw_input.events);
        let mut kept = Vec::with_capacity(incoming.len() + 2);
        let mut frame_delta = egui::Vec2::ZERO;

        for event in incoming {
            match event {
                egui::Event::WindowFocused(false)
                | egui::Event::PointerButton { pressed: true, .. } => {
                    self.remaining = egui::Vec2::ZERO;
                    kept.push(event);
                }
                egui::Event::MouseWheel {
                    unit,
                    delta,
                    phase,
                    source,
                    modifiers,
                } => {
                    if phase != egui::TouchPhase::Move
                        || modifiers.matches_any(options.zoom_modifier)
                    {
                        if matches!(phase, egui::TouchPhase::End | egui::TouchPhase::Cancel)
                            || modifiers.matches_any(options.zoom_modifier)
                        {
                            self.remaining = egui::Vec2::ZERO;
                        }
                        kept.push(egui::Event::MouseWheel {
                            unit,
                            delta,
                            phase,
                            source,
                            modifiers,
                        });
                        continue;
                    }
                    if !delta.x.is_finite() || !delta.y.is_finite() {
                        continue;
                    }

                    let is_fractional_line = unit == egui::MouseWheelUnit::Line
                        && (delta.x.fract().abs() > FRACT_EPSILON
                            || delta.y.fract().abs() > FRACT_EPSILON);
                    let is_high_res = unit == egui::MouseWheelUnit::Point
                        || matches!(
                            source,
                            egui::MouseWheelSource::Trackpad | egui::MouseWheelSource::Momentum
                        )
                        || is_fractional_line;
                    if is_high_res && let Some(current) = now {
                        self.last_high_res_time = current;
                    }
                    let use_direct = is_high_res
                        || now.is_some_and(|current| {
                            current >= self.last_high_res_time
                                && (current - self.last_high_res_time) <= HIGH_RES_WINDOW_SECS
                        });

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
                    delta_pt.x = delta_pt.x.clamp(-MAX_EVENT_DELTA, MAX_EVENT_DELTA);
                    delta_pt.y = delta_pt.y.clamp(-MAX_EVENT_DELTA, MAX_EVENT_DELTA);

                    if use_direct {
                        for d in 0..2 {
                            if delta_pt[d] != 0.0 && self.remaining[d] * delta_pt[d] < 0.0 {
                                self.remaining[d] = 0.0;
                            }
                        }
                        frame_delta += delta_pt;
                    } else {
                        for d in 0..2 {
                            if delta_pt[d] != 0.0 {
                                if self.remaining[d] * delta_pt[d] < 0.0 {
                                    self.remaining[d] = 0.0;
                                }
                                self.remaining[d] = (self.remaining[d] + delta_pt[d])
                                    .clamp(-MAX_EVENT_DELTA, MAX_EVENT_DELTA);
                            }
                        }
                    }
                }
                other => kept.push(other),
            }
        }

        let decay = (-dt / DISCRETE_DECAY_TAU).exp();
        let bias = DISCRETE_MIN_SPEED * DISCRETE_DECAY_TAU;
        for d in 0..2 {
            let rem = self.remaining[d];
            if rem != 0.0 {
                let mag = rem.abs();
                let mut next_mag = ((mag + bias) * decay - bias).max(0.0);
                if next_mag < STOP_EPSILON {
                    next_mag = 0.0;
                }
                let step = (mag - next_mag).copysign(rem);
                frame_delta[d] += step;
                self.remaining[d] = if next_mag == 0.0 {
                    0.0
                } else {
                    next_mag.copysign(rem)
                };
            }
        }

        self.was_animating = self.remaining != egui::Vec2::ZERO;
        emit_smooth_wheel_chunks(frame_delta, &mut kept);
        raw_input.events = kept;
    }

    /// True while discrete wheel glide still has remaining delta to emit.
    pub(super) fn is_active(&self) -> bool {
        self.remaining != egui::Vec2::ZERO
    }

    /// Discard any pending scroll glide (for example on conversation switches).
    pub(super) fn cancel(&mut self) {
        self.remaining = egui::Vec2::ZERO;
        self.was_animating = false;
    }
}

fn emit_smooth_wheel_chunks(total: egui::Vec2, events: &mut Vec<egui::Event>) {
    if !total.x.is_finite() || !total.y.is_finite() || total == egui::Vec2::ZERO {
        return;
    }
    let mut left = total;
    let max_sq = MAX_SMOOTH_CHUNK_LEN * MAX_SMOOTH_CHUNK_LEN;
    while left.length_sq() > max_sq {
        let len = left.length();
        if !len.is_finite() || len <= MAX_SMOOTH_CHUNK_LEN {
            break;
        }
        let step = left * (MAX_SMOOTH_CHUNK_LEN / len);
        events.push(egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: step,
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Wheel,
            modifiers: egui::Modifiers::NONE,
        });
        left -= step;
    }
    if left != egui::Vec2::ZERO {
        events.push(egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: left,
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Wheel,
            modifiers: egui::Modifiers::NONE,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    fn sum_wheel_deltas(events: &[egui::Event]) -> egui::Vec2 {
        let mut total = egui::Vec2::ZERO;
        for event in events {
            if let egui::Event::MouseWheel { unit, delta, .. } = event {
                assert_eq!(*unit, egui::MouseWheelUnit::Point);
                assert!(
                    delta.length() < 8.0,
                    "chunk must stay under egui's 8.0 pt smoothing threshold: {delta:?}"
                );
                total += *delta;
            }
        }
        total
    }

    #[test]
    fn discrete_wheel_decelerates_monotonically_without_end_snap_at_60hz_and_120hz() {
        for dt in [1.0_f64 / 60.0, 1.0_f64 / 120.0] {
            let mut smoother = WheelSmoother::default();
            let options = egui::InputOptions::default();
            let mut time = 1.0_f64;
            let mut frame_steps = Vec::new();

            let mut raw = egui::RawInput {
                time: Some(time),
                predicted_dt: Duration::from_secs_f64(dt).as_secs_f32(),
                events: vec![wheel_event(
                    egui::MouseWheelUnit::Line,
                    egui::vec2(0.0, -1.0),
                    egui::Modifiers::NONE,
                )],
                ..Default::default()
            };
            smoother.process_events(&mut raw, options, 700.0);
            frame_steps.push(-sum_wheel_deltas(&raw.events).y);
            assert!(smoother.is_active());

            let mut frames = 1_usize;
            while smoother.is_active() && frames < 40 {
                time += dt;
                let mut raw = egui::RawInput {
                    time: Some(time),
                    predicted_dt: Duration::from_secs_f64(dt).as_secs_f32(),
                    ..Default::default()
                };
                smoother.process_events(&mut raw, options, 700.0);
                frame_steps.push(-sum_wheel_deltas(&raw.events).y);
                frames += 1;
            }

            assert!(!smoother.is_active(), "must settle within finite frames");
            assert!(
                frames <= 30,
                "expected finite settle in <= 30 frames, took {frames}"
            );
            let total: f32 = frame_steps.iter().sum();
            assert!(
                (total - options.line_scroll_speed).abs() < 0.01,
                "total scroll {total} should match 1 line ({})",
                options.line_scroll_speed
            );
            for pair in frame_steps.windows(2) {
                assert!(
                    pair[1] <= pair[0] + 1e-4,
                    "scroll step must decay monotonically without an end snap: {frame_steps:?}"
                );
            }
        }
    }

    #[test]
    fn precision_touchpad_fractional_lines_pass_through_directly_with_hysteresis() {
        let mut smoother = WheelSmoother::default();
        let options = egui::InputOptions::default();

        // Fractional LineDelta (typical Precision Touchpad on Windows) passes through 1:1.
        let mut raw = egui::RawInput {
            time: Some(1.0),
            events: vec![wheel_event(
                egui::MouseWheelUnit::Line,
                egui::vec2(0.0, -0.375),
                egui::Modifiers::NONE,
            )],
            ..Default::default()
        };
        smoother.process_events(&mut raw, options, 700.0);
        assert!(!smoother.is_active());
        let first = sum_wheel_deltas(&raw.events);
        assert!((first.y - (-0.375 * options.line_scroll_speed)).abs() < 1e-4);

        // An exact integer LineDelta within the 0.35 s hysteresis window also passes through directly.
        let mut raw = egui::RawInput {
            time: Some(1.0 + 0.1),
            events: vec![wheel_event(
                egui::MouseWheelUnit::Line,
                egui::vec2(0.0, -1.0),
                egui::Modifiers::NONE,
            )],
            ..Default::default()
        };
        smoother.process_events(&mut raw, options, 700.0);
        assert!(!smoother.is_active());
        let second = sum_wheel_deltas(&raw.events);
        assert!((second.y - (-options.line_scroll_speed)).abs() < 1e-4);
    }

    #[test]
    fn direction_reversal_and_pointer_press_cancel_remaining_glide() {
        let mut smoother = WheelSmoother::default();
        let options = egui::InputOptions::default();

        // Start scrolling down.
        let mut raw = egui::RawInput {
            time: Some(1.0),
            events: vec![wheel_event(
                egui::MouseWheelUnit::Line,
                egui::vec2(0.0, -1.0),
                egui::Modifiers::NONE,
            )],
            ..Default::default()
        };
        smoother.process_events(&mut raw, options, 700.0);
        assert!(smoother.is_active());

        // Reverse direction: old downward remainder is discarded immediately.
        let mut raw = egui::RawInput {
            time: Some(1.016),
            events: vec![wheel_event(
                egui::MouseWheelUnit::Line,
                egui::vec2(0.0, 1.0),
                egui::Modifiers::NONE,
            )],
            ..Default::default()
        };
        smoother.process_events(&mut raw, options, 700.0);
        assert!(sum_wheel_deltas(&raw.events).y > 0.0);
        assert!(smoother.remaining.y > 0.0);

        // Pressing a mouse button cancels remaining glide.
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
        smoother.process_events(&mut raw, options, 700.0);
        assert!(!smoother.is_active());
        assert_eq!(sum_wheel_deltas(&raw.events), egui::Vec2::ZERO);

        // Losing window focus also cancels remaining glide.
        let mut raw = egui::RawInput {
            time: Some(1.048),
            events: vec![wheel_event(
                egui::MouseWheelUnit::Line,
                egui::vec2(0.0, -1.0),
                egui::Modifiers::NONE,
            )],
            ..Default::default()
        };
        smoother.process_events(&mut raw, options, 700.0);
        assert!(smoother.is_active());
        let mut raw = egui::RawInput {
            time: Some(1.064),
            events: vec![egui::Event::WindowFocused(false)],
            ..Default::default()
        };
        smoother.process_events(&mut raw, options, 700.0);
        assert!(!smoother.is_active());
    }

    #[test]
    fn zoom_modifier_passes_through_and_shift_horizontal_persists_across_release() {
        let mut smoother = WheelSmoother::default();
        let options = egui::InputOptions::default();

        // Ctrl+Wheel passes through untouched with its original unit and modifiers.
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
        smoother.process_events(&mut raw, options, 700.0);
        assert!(!smoother.is_active());
        assert_eq!(raw.events, vec![zoom_ev]);

        // Shift+Wheel glides horizontally even on subsequent frames after Shift is released.
        let mut raw = egui::RawInput {
            time: Some(1.016),
            events: vec![wheel_event(
                egui::MouseWheelUnit::Line,
                egui::vec2(0.0, -1.0),
                egui::Modifiers::SHIFT,
            )],
            ..Default::default()
        };
        smoother.process_events(&mut raw, options, 700.0);
        let first = sum_wheel_deltas(&raw.events);
        assert!(first.x < 0.0);
        assert_eq!(first.y, 0.0);

        let mut raw = egui::RawInput {
            time: Some(1.032),
            ..Default::default()
        };
        smoother.process_events(&mut raw, options, 700.0);
        let second = sum_wheel_deltas(&raw.events);
        assert!(second.x < 0.0);
        assert_eq!(second.y, 0.0);
    }

    #[test]
    fn end_to_end_scroll_area_moves_monotonically_with_zero_unprocessed_snap() {
        let ctx = egui::Context::default();
        let mut smoother = WheelSmoother::default();
        let mut time = 1.0_f64;
        let dt = 1.0_f64 / 120.0;
        let dt_f32 = Duration::from_secs_f64(dt).as_secs_f32();
        let mut offsets = Vec::new();

        let run_scroll_frame = |smoother: &mut WheelSmoother,
                                time: f64,
                                events: Vec<egui::Event>|
         -> f32 {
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
            smoother.process_raw_input(&ctx, &mut raw);
            let expected_delta = sum_wheel_deltas(&raw.events);
            let mut scroll_offset_y = 0.0_f32;
            let mut observed_smooth_delta = egui::Vec2::ZERO;
            ctx.run_ui(raw, |ui| {
                observed_smooth_delta = ui.input(|input| input.smooth_scroll_delta());
                egui::CentralPanel::default().show(ui, |ui| {
                    let out = egui::ScrollArea::vertical()
                        .id_salt("wheel-smoother-e2e")
                        .animated(false)
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.set_min_height(2000.0);
                        });
                    scroll_offset_y = out.state.clamped_offset().y;
                });
            })
            .drop_without_applying_deltas();
            assert!(
                (observed_smooth_delta - expected_delta).length() < 1e-4,
                "egui must apply exact emitted delta without buffering into unprocessed_wheel_delta: got {observed_smooth_delta:?}, expected {expected_delta:?}"
            );
            scroll_offset_y
        };

        // Prime hover state over the ScrollArea.
        let initial = run_scroll_frame(
            &mut smoother,
            time,
            vec![egui::Event::PointerMoved(egui::pos2(200.0, 200.0))],
        );
        offsets.push(initial);

        time += dt;
        offsets.push(run_scroll_frame(
            &mut smoother,
            time,
            vec![wheel_event(
                egui::MouseWheelUnit::Line,
                egui::vec2(0.0, -1.0),
                egui::Modifiers::NONE,
            )],
        ));

        for _ in 0..35 {
            if !smoother.is_active() {
                break;
            }
            time += dt;
            offsets.push(run_scroll_frame(&mut smoother, time, Vec::new()));
        }
        assert!(!smoother.is_active());

        // Settle idle frames and verify no residual repaint loop or scroll jump occurs.
        let final_offset = *offsets.last().unwrap_or(&0.0);
        for _ in 0..30 {
            time += dt;
            let settled = run_scroll_frame(&mut smoother, time, Vec::new());
            assert_eq!(settled, final_offset);
            if !ctx.has_requested_repaint() {
                break;
            }
        }
        assert!(!ctx.has_requested_repaint());

        let deltas: Vec<f32> = offsets.windows(2).map(|w| w[1] - w[0]).collect();
        assert!(
            (*offsets.last().unwrap_or(&0.0) - 40.0).abs() < 0.05,
            "expected ~40 pt scroll, got {offsets:?}"
        );
        for pair in deltas.windows(2) {
            assert!(
                pair[1] <= pair[0] + 1e-4,
                "ScrollArea deltas must decay monotonically without end-of-scroll jump: {deltas:?}"
            );
        }
    }
}
