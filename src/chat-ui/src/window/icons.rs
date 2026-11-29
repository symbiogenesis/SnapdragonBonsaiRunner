//! Unified pure-vector icon primitives on a normalized 16x16 optical grid.
#![forbid(unsafe_code)]

use super::egui::{self, Color32, Pos2, Rect, Shape, Stroke, epaint::CubicBezierShape};
use std::f32::consts::FRAC_1_SQRT_2;

#[derive(Clone, Copy)]
pub(super) enum ChevronDir {
    Up,
    Down,
    Right,
}

#[derive(Clone, Copy)]
pub(super) enum SettingsPageIcon {
    Response,
    Appearance,
    Memory,
    Voice,
    Privacy,
    Application,
}

#[derive(Clone, Copy)]
struct Grid {
    origin: Pos2,
    scale: f32,
}

impl Grid {
    fn fit(rect: Rect, max_side: f32) -> Self {
        let side = rect.width().min(rect.height()).min(max_side).max(1.0);
        let center = rect.center();
        Self {
            origin: center - egui::vec2(side * 0.5, side * 0.5),
            scale: side / 16.0,
        }
    }

    fn pt(self, x: f32, y: f32) -> Pos2 {
        self.origin + egui::vec2(x, y) * self.scale
    }

    fn len(self, d: f32) -> f32 {
        d * self.scale
    }

    fn rect(self, x0: f32, y0: f32, x1: f32, y1: f32) -> Rect {
        Rect::from_min_max(self.pt(x0, y0), self.pt(x1, y1))
    }

    fn stroke(self, weight: f32, color: Color32) -> Stroke {
        Stroke::new((weight * self.scale).clamp(1.05, 2.4), color)
    }
}

pub(super) fn paint_close(ui: &egui::Ui, rect: Rect, color: Color32) {
    let g = Grid::fit(rect, 14.0);
    let stroke = g.stroke(1.6, color);
    let painter = ui.painter_at(rect);
    painter.line_segment([g.pt(4.0, 4.0), g.pt(12.0, 12.0)], stroke);
    painter.line_segment([g.pt(12.0, 4.0), g.pt(4.0, 12.0)], stroke);
}

pub(super) fn paint_more(ui: &egui::Ui, rect: Rect, color: Color32) {
    let g = Grid::fit(rect, 15.0);
    let radius = g.len(1.2);
    let painter = ui.painter_at(rect);
    for x in [3.5_f32, 8.0, 12.5] {
        painter.circle_filled(g.pt(x, 8.0), radius, color);
    }
}

pub(super) fn paint_plus(ui: &egui::Ui, rect: Rect, color: Color32) {
    let g = Grid::fit(rect, 16.0);
    let stroke = g.stroke(1.65, color);
    let painter = ui.painter_at(rect);
    painter.line_segment([g.pt(3.0, 8.0), g.pt(13.0, 8.0)], stroke);
    painter.line_segment([g.pt(8.0, 3.0), g.pt(8.0, 13.0)], stroke);
}

pub(super) fn paint_arrow_up(ui: &egui::Ui, rect: Rect, color: Color32) {
    let g = Grid::fit(rect, 16.0);
    let stroke = g.stroke(1.8, color);
    let painter = ui.painter_at(rect);
    painter.line_segment([g.pt(8.0, 13.2), g.pt(8.0, 3.2)], stroke);
    painter.add(Shape::line(
        vec![g.pt(3.6, 7.6), g.pt(8.0, 3.0), g.pt(12.4, 7.6)],
        stroke,
    ));
}

pub(super) fn paint_arrow_down(ui: &egui::Ui, rect: Rect, color: Color32) {
    let g = Grid::fit(rect, 16.0);
    let stroke = g.stroke(1.65, color);
    let painter = ui.painter_at(rect);
    painter.line_segment([g.pt(8.0, 2.8), g.pt(8.0, 12.6)], stroke);
    painter.add(Shape::line(
        vec![g.pt(3.8, 8.6), g.pt(8.0, 13.0), g.pt(12.2, 8.6)],
        stroke,
    ));
}

pub(super) fn paint_chevron(ui: &egui::Ui, rect: Rect, color: Color32, dir: ChevronDir) {
    let g = Grid::fit(rect, 12.0);
    let stroke = g.stroke(1.5, color);
    let points = match dir {
        ChevronDir::Up => vec![g.pt(3.2, 10.2), g.pt(8.0, 5.4), g.pt(12.8, 10.2)],
        ChevronDir::Down => vec![g.pt(3.2, 5.8), g.pt(8.0, 10.6), g.pt(12.8, 5.8)],
        ChevronDir::Right => vec![g.pt(5.8, 3.2), g.pt(10.6, 8.0), g.pt(5.8, 12.8)],
    };
    ui.painter_at(rect).add(Shape::line(points, stroke));
}

pub(super) fn paint_search(ui: &egui::Ui, rect: Rect, color: Color32) {
    let g = Grid::fit(rect, 16.0);
    let stroke = g.stroke(1.5, color);
    let painter = ui.painter_at(rect);
    let cx = 6.7_f32;
    let cy = 6.7_f32;
    let r = 4.4_f32;
    painter.circle_stroke(g.pt(cx, cy), g.len(r), stroke);
    let offset = r * FRAC_1_SQRT_2;
    painter.line_segment([g.pt(cx + offset, cy + offset), g.pt(13.6, 13.6)], stroke);
}

pub(super) fn paint_sidebar_toggle(ui: &egui::Ui, rect: Rect, color: Color32, high_contrast: bool) {
    let box_rect = Rect::from_center_size(rect.center(), egui::vec2(18.0, 15.0));
    let stroke = Stroke::new(1.4, color);
    let divider = box_rect.left() + 6.0;
    let painter = ui.painter_at(rect);
    if !high_contrast {
        let pane_rect = Rect::from_min_max(box_rect.min, egui::pos2(divider, box_rect.bottom()));
        painter.rect_filled(
            pane_rect,
            egui::CornerRadius {
                nw: 3,
                sw: 3,
                ne: 0,
                se: 0,
            },
            color.gamma_multiply(0.15),
        );
    }
    painter.rect_stroke(box_rect, 3.5, stroke, egui::StrokeKind::Middle);
    painter.line_segment(
        [
            egui::pos2(divider, box_rect.top()),
            egui::pos2(divider, box_rect.bottom()),
        ],
        stroke,
    );
}

pub(super) fn paint_settings_gear(ui: &egui::Ui, rect: Rect, color: Color32) {
    let g = Grid::fit(rect, 16.0);
    let painter = ui.painter_at(rect);
    let center = g.pt(8.0, 8.0);
    let stroke = g.stroke(1.3, color);
    painter.circle_stroke(center, g.len(2.15), stroke);

    let r_inner = g.len(4.8);
    let r_outer = g.len(6.7);
    let mut points = Vec::with_capacity(30);
    for tooth in 0..6_u8 {
        let base = -std::f32::consts::FRAC_PI_2 + std::f32::consts::TAU * (f32::from(tooth) / 6.0);
        for (offset_deg, radius) in [
            (-30.0_f32, r_inner),
            (-16.5, r_inner),
            (-11.5, r_outer),
            (11.5, r_outer),
            (16.5, r_inner),
        ] {
            let (sin, cos) = (base + offset_deg.to_radians()).sin_cos();
            points.push(center + egui::vec2(cos, sin) * radius);
        }
    }
    painter.add(Shape::closed_line(points, stroke));
}

pub(super) fn paint_speaker(ui: &egui::Ui, rect: Rect, color: Color32) {
    let g = Grid::fit(rect, 15.0);
    let stroke = g.stroke(1.4, color);
    let painter = ui.painter_at(rect);
    painter.add(Shape::closed_line(
        vec![
            g.pt(2.2, 6.2),
            g.pt(4.6, 6.2),
            g.pt(8.0, 3.4),
            g.pt(8.0, 12.6),
            g.pt(4.6, 9.8),
            g.pt(2.2, 9.8),
        ],
        stroke,
    ));
    let arc_origin = g.pt(8.8, 8.0);
    for radius in [2.6_f32, 4.8] {
        let mut points = Vec::with_capacity(7);
        for step in 0..=6_u8 {
            let angle = -0.78 + 1.56 * (f32::from(step) / 6.0);
            let (sin, cos) = angle.sin_cos();
            points.push(arc_origin + egui::vec2(cos, sin) * g.len(radius));
        }
        painter.add(Shape::line(points, stroke));
    }
}

pub(super) fn paint_stop_square(ui: &egui::Ui, rect: Rect, color: Color32) {
    let g = Grid::fit(rect, 15.0);
    ui.painter_at(rect).rect_filled(
        g.rect(4.0, 4.0, 12.0, 12.0),
        egui::CornerRadius::ZERO,
        color,
    );
}

pub(super) fn paint_microphone(ui: &egui::Ui, rect: Rect, color: Color32) {
    let g = Grid::fit(rect, 16.0);
    let stroke = g.stroke(1.45, color);
    let painter = ui.painter_at(rect);
    painter.rect_stroke(
        g.rect(5.6, 1.6, 10.4, 9.4),
        g.len(2.4),
        stroke,
        egui::StrokeKind::Middle,
    );
    let cradle_center = g.pt(8.0, 6.8);
    let mut cradle = Vec::with_capacity(13);
    for step in 0..=12_u8 {
        let angle = std::f32::consts::PI * (f32::from(step) / 12.0);
        let (sin, cos) = angle.sin_cos();
        cradle.push(cradle_center + egui::vec2(cos * g.len(4.6), sin * g.len(4.6)));
    }
    painter.add(Shape::line(cradle, stroke));
    painter.line_segment([g.pt(8.0, 11.4), g.pt(8.0, 14.2)], stroke);
    painter.line_segment([g.pt(5.2, 14.2), g.pt(10.8, 14.2)], stroke);
}

pub(super) fn paint_copy(ui: &egui::Ui, rect: Rect, color: Color32) {
    let g = Grid::fit(rect, 15.0);
    let stroke = g.stroke(1.4, color);
    let painter = ui.painter_at(rect);
    painter.rect_stroke(
        g.rect(5.6, 5.4, 13.4, 13.6),
        g.len(1.6),
        stroke,
        egui::StrokeKind::Middle,
    );
    painter.add(Shape::line(
        vec![g.pt(3.0, 10.6), g.pt(3.0, 3.2), g.pt(10.4, 3.2)],
        stroke,
    ));
}

pub(super) fn paint_check(ui: &egui::Ui, rect: Rect, color: Color32) {
    let g = Grid::fit(rect, 15.0);
    let stroke = g.stroke(1.65, color);
    ui.painter_at(rect).add(Shape::line(
        vec![g.pt(3.0, 8.4), g.pt(6.5, 11.8), g.pt(13.0, 4.4)],
        stroke,
    ));
}

pub(super) fn paint_history_calendar(
    ui: &egui::Ui,
    rect: Rect,
    frame_color: Color32,
    state_color: Color32,
    enabled: bool,
) {
    let g = Grid::fit(rect, 14.0);
    let stroke = g.stroke(1.3, frame_color);
    let painter = ui.painter_at(rect);
    painter.rect_stroke(
        g.rect(2.0, 3.0, 14.0, 14.0),
        g.len(1.8),
        stroke,
        egui::StrokeKind::Middle,
    );
    for x in [5.2_f32, 10.8] {
        painter.line_segment([g.pt(x, 1.4), g.pt(x, 4.4)], stroke);
    }
    painter.line_segment([g.pt(2.0, 6.2), g.pt(14.0, 6.2)], stroke);
    let state_stroke = g.stroke(1.45, state_color);
    if enabled {
        painter.add(Shape::line(
            vec![g.pt(4.8, 10.2), g.pt(7.0, 12.2), g.pt(11.4, 8.0)],
            state_stroke,
        ));
    } else {
        painter.line_segment([g.pt(2.4, 13.6), g.pt(13.6, 2.4)], state_stroke);
    }
}

pub(super) fn paint_lock(ui: &egui::Ui, rect: Rect, color: Color32) {
    let g = Grid::fit(rect, 14.0);
    let stroke = g.stroke(1.3, color);
    let painter = ui.painter_at(rect);
    painter.rect_stroke(
        g.rect(2.8, 7.2, 13.2, 14.2),
        g.len(1.8),
        stroke,
        egui::StrokeKind::Middle,
    );
    let mut shackle = Vec::with_capacity(15);
    shackle.push(g.pt(5.2, 7.2));
    for step in 0..=12_u8 {
        let angle = std::f32::consts::PI + std::f32::consts::PI * (f32::from(step) / 12.0);
        let (sin, cos) = angle.sin_cos();
        shackle.push(g.pt(2.8_f32.mul_add(cos, 8.0), 2.8_f32.mul_add(sin, 4.8)));
    }
    shackle.push(g.pt(10.8, 7.2));
    painter.add(Shape::line(shackle, stroke));
    painter.circle_filled(g.pt(8.0, 10.1), g.len(0.9), color);
    painter.line_segment([g.pt(8.0, 10.8), g.pt(8.0, 12.1)], g.stroke(1.15, color));
}

pub(super) fn paint_brain(ui: &egui::Ui, rect: Rect, color: Color32) {
    let g = Grid::fit(rect, 18.0);
    let outer_stroke = g.stroke(1.25, color);
    let inner_stroke = g.stroke(1.1, color);
    let painter = ui.painter_at(rect);
    painter.line_segment([g.pt(8.0, 3.4), g.pt(8.0, 12.4)], inner_stroke);

    for mirror in [false, true] {
        let px = |x: f32, y: f32| g.pt(if mirror { 16.0 - x } else { x }, y);
        let mut cortex = Vec::with_capacity(34);
        for (cx, cy, radius, start_deg, end_deg, steps) in [
            (6.0_f32, 3.4_f32, 2.0_f32, 0.0_f32, -175.0_f32, 8_u8),
            (4.4, 5.7, 2.5, -99.0, -221.0, 8),
            (4.3, 9.2, 2.65, -134.0, -243.3, 8),
            (5.55, 12.0, 2.48, -170.0, -350.7, 10),
        ] {
            let start = start_deg.to_radians();
            let span = (end_deg - start_deg).to_radians();
            let first = u8::from(!cortex.is_empty());
            for step in first..=steps {
                let t = f32::from(step) / f32::from(steps);
                let (sin, cos) = span.mul_add(t, start).sin_cos();
                cortex.push(px(radius.mul_add(cos, cx), radius.mul_add(sin, cy)));
            }
        }
        painter.add(Shape::line(cortex, outer_stroke));

        for [start, c1, c2, end] in [
            [
                px(4.01, 3.23),
                px(3.98, 3.85),
                px(4.20, 4.38),
                px(4.65, 4.78),
            ],
            [px(8.0, 6.0), px(7.9, 7.4), px(7.0, 8.3), px(5.7, 8.7)],
            [
                px(3.11, 11.57),
                px(3.75, 11.45),
                px(4.35, 11.20),
                px(4.85, 10.85),
            ],
        ] {
            painter.add(CubicBezierShape::from_points_stroke(
                [start, c1, c2, end],
                false,
                Color32::TRANSPARENT,
                inner_stroke,
            ));
        }
    }
}

pub(super) fn paint_pencil(ui: &egui::Ui, rect: Rect, color: Color32) {
    let g = Grid::fit(rect, 15.0);
    let stroke = g.stroke(1.35, color);
    let painter = ui.painter_at(rect);
    painter.add(Shape::closed_line(
        vec![
            g.pt(2.2, 13.8),
            g.pt(2.6, 10.4),
            g.pt(11.0, 2.0),
            g.pt(14.0, 5.0),
            g.pt(5.6, 13.4),
        ],
        stroke,
    ));
    painter.line_segment([g.pt(9.2, 3.8), g.pt(12.2, 6.8)], stroke);
}

pub(super) fn paint_sparkle(ui: &egui::Ui, rect: Rect, color: Color32) {
    let g = Grid::fit(rect, 16.0);
    let stroke = g.stroke(1.35, color);
    let painter = ui.painter_at(rect);
    for [start, c1, c2, end] in [
        [
            g.pt(8.0, 1.8),
            g.pt(8.3, 6.4),
            g.pt(9.6, 7.7),
            g.pt(14.2, 8.0),
        ],
        [
            g.pt(14.2, 8.0),
            g.pt(9.6, 8.3),
            g.pt(8.3, 9.6),
            g.pt(8.0, 14.2),
        ],
        [
            g.pt(8.0, 14.2),
            g.pt(7.7, 9.6),
            g.pt(6.4, 8.3),
            g.pt(1.8, 8.0),
        ],
        [
            g.pt(1.8, 8.0),
            g.pt(6.4, 7.7),
            g.pt(7.7, 6.4),
            g.pt(8.0, 1.8),
        ],
    ] {
        painter.add(CubicBezierShape::from_points_stroke(
            [start, c1, c2, end],
            false,
            Color32::TRANSPARENT,
            stroke,
        ));
    }
}

pub(super) fn paint_checklist(ui: &egui::Ui, rect: Rect, color: Color32) {
    let g = Grid::fit(rect, 15.0);
    let stroke = g.stroke(1.4, color);
    let painter = ui.painter_at(rect);
    for y in [3.8_f32, 8.0, 12.2] {
        painter.circle_filled(g.pt(2.8, y), g.len(1.15), color);
        painter.line_segment([g.pt(5.8, y), g.pt(13.8, y)], stroke);
    }
}

pub(super) fn paint_queue(ui: &egui::Ui, rect: Rect, primary: Color32, secondary: Color32) {
    let g = Grid::fit(rect, 16.0);
    let painter = ui.painter_at(rect);
    painter.circle_filled(g.pt(2.6, 4.0), g.len(1.45), primary);
    painter.line_segment([g.pt(5.6, 4.0), g.pt(14.2, 4.0)], g.stroke(1.6, primary));
    painter.line_segment([g.pt(2.2, 8.0), g.pt(14.2, 8.0)], g.stroke(1.45, secondary));
    painter.line_segment(
        [g.pt(2.2, 12.0), g.pt(11.4, 12.0)],
        g.stroke(1.45, secondary),
    );
}

pub(super) fn paint_file_doc(ui: &egui::Ui, rect: Rect, color: Color32) {
    let g = Grid::fit(rect, 16.0);
    let stroke = g.stroke(1.35, color);
    let painter = ui.painter_at(rect);
    painter.add(Shape::closed_line(
        vec![
            g.pt(3.0, 1.6),
            g.pt(9.8, 1.6),
            g.pt(13.0, 4.8),
            g.pt(13.0, 14.4),
            g.pt(3.0, 14.4),
        ],
        stroke,
    ));
    painter.add(Shape::line(
        vec![g.pt(9.8, 1.6), g.pt(9.8, 4.8), g.pt(13.0, 4.8)],
        stroke,
    ));
    painter.line_segment([g.pt(5.4, 8.2), g.pt(10.6, 8.2)], stroke);
    painter.line_segment([g.pt(5.4, 11.2), g.pt(9.4, 11.2)], stroke);
}

pub(super) fn paint_waveform(ui: &egui::Ui, rect: Rect, color: Color32) {
    let g = Grid::fit(rect, 16.0);
    let stroke = g.stroke(1.45, color);
    let painter = ui.painter_at(rect);
    for (x, half_h) in [
        (2.5_f32, 2.5_f32),
        (5.2, 5.2),
        (8.0, 3.4),
        (10.8, 5.6),
        (13.5, 2.8),
    ] {
        painter.line_segment([g.pt(x, 8.0 - half_h), g.pt(x, 8.0 + half_h)], stroke);
    }
}

pub(super) fn paint_media_frame(ui: &egui::Ui, rect: Rect, color: Color32) {
    let g = Grid::fit(rect, 16.0);
    let stroke = g.stroke(1.35, color);
    let painter = ui.painter_at(rect);
    painter.rect_stroke(
        g.rect(1.6, 2.6, 14.4, 13.4),
        g.len(2.0),
        stroke,
        egui::StrokeKind::Middle,
    );
    painter.circle_stroke(g.pt(5.2, 6.2), g.len(1.25), stroke);
    painter.add(Shape::line(
        vec![
            g.pt(2.6, 12.2),
            g.pt(6.4, 8.4),
            g.pt(9.2, 11.0),
            g.pt(11.4, 8.8),
            g.pt(13.8, 11.6),
        ],
        stroke,
    ));
}

pub(super) fn paint_settings_page(
    ui: &egui::Ui,
    rect: Rect,
    page: SettingsPageIcon,
    color: Color32,
) {
    let g = Grid::fit(rect, 15.0);
    let stroke = g.stroke(1.35, color);
    let painter = ui.painter_at(rect);
    match page {
        SettingsPageIcon::Response => {
            painter.add(Shape::closed_line(
                vec![
                    g.pt(2.2, 3.0),
                    g.pt(13.8, 3.0),
                    g.pt(13.8, 11.0),
                    g.pt(6.8, 11.0),
                    g.pt(3.6, 13.6),
                    g.pt(3.6, 11.0),
                    g.pt(2.2, 11.0),
                ],
                stroke,
            ));
        }
        SettingsPageIcon::Appearance => {
            for (y, dot_x) in [(4.6_f32, 5.4_f32), (8.0, 10.6), (11.4, 6.6)] {
                painter.line_segment([g.pt(2.2, y), g.pt(13.8, y)], stroke);
                painter.circle_filled(g.pt(dot_x, y), g.len(1.5), color);
            }
        }
        SettingsPageIcon::Memory => {
            painter.rect_stroke(
                g.rect(2.4, 2.4, 13.6, 13.6),
                g.len(2.2),
                stroke,
                egui::StrokeKind::Middle,
            );
            painter.line_segment([g.pt(5.2, 6.0), g.pt(10.8, 6.0)], stroke);
            painter.line_segment([g.pt(5.2, 9.8), g.pt(9.4, 9.8)], stroke);
        }
        SettingsPageIcon::Voice => {
            paint_waveform(ui, rect, color);
        }
        SettingsPageIcon::Privacy => {
            painter.add(Shape::closed_line(
                vec![
                    g.pt(8.0, 2.0),
                    g.pt(13.2, 4.0),
                    g.pt(12.6, 9.6),
                    g.pt(8.0, 14.0),
                    g.pt(3.4, 9.6),
                    g.pt(2.8, 4.0),
                ],
                stroke,
            ));
        }
        SettingsPageIcon::Application => {
            painter.rect_stroke(
                g.rect(2.4, 2.4, 7.0, 7.0),
                g.len(1.2),
                stroke,
                egui::StrokeKind::Middle,
            );
            painter.rect_stroke(
                g.rect(9.0, 2.4, 13.6, 7.0),
                g.len(1.2),
                stroke,
                egui::StrokeKind::Middle,
            );
            painter.rect_stroke(
                g.rect(2.4, 9.0, 7.0, 13.6),
                g.len(1.2),
                stroke,
                egui::StrokeKind::Middle,
            );
            painter.rect_stroke(
                g.rect(9.0, 9.0, 13.6, 13.6),
                g.len(1.2),
                stroke,
                egui::StrokeKind::Middle,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape_bounds(shape: &Shape) -> Option<Rect> {
        match shape {
            Shape::Noop => None,
            Shape::Vec(shapes) => shapes.iter().filter_map(shape_bounds).reduce(Rect::union),
            Shape::LineSegment { points, .. } => Some(Rect::from_points(points)),
            Shape::Path(path) => Some(Rect::from_points(&path.points)),
            Shape::CubicBezier(bezier) => Some(Rect::from_points(&bezier.points)),
            _ => Some(shape.visual_bounding_rect()),
        }
    }

    #[test]
    fn brain_icon_stays_within_target_rect_and_is_taller_than_wide() {
        let ctx = egui::Context::default();
        let target = Rect::from_min_size(Pos2::new(10.0, 12.0), egui::vec2(18.0, 18.0));
        let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
            paint_brain(ui, target, Color32::WHITE);
        });
        output.textures_delta.clear();
        let bounds = output
            .shapes
            .iter()
            .filter_map(|clipped| shape_bounds(&clipped.shape))
            .reduce(Rect::union);
        assert!(bounds.is_some(), "paint_brain should emit vector shapes");
        if let Some(bounds) = bounds {
            assert!(
                target.expand(1.5).contains_rect(bounds),
                "brain geometry escaped target rect: {bounds:?} vs {target:?}"
            );
            assert!(
                bounds.height() > bounds.width(),
                "brain silhouette should be slightly taller than wide: {bounds:?}"
            );
            assert!(
                (bounds.center().x - target.center().x).abs() < 0.2,
                "brain should be horizontally symmetric around target center: {bounds:?}"
            );
        }
    }
}
