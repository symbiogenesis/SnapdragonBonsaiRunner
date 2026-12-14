//! Math stays in the offline parser. Only a bounded coverage mask crosses the pipe.
use super::{Builder, Style, svg};
use bonsai_markdown_wire::{
    MATH_OBJECT, MATH_PIXELS_PER_EM, MAX_EQUATIONS, MAX_MATH_HEIGHT, MAX_MATH_PIXELS,
    MAX_MATH_WIDTH,
};
use latex_rust::{
    Dim, MathFont, MathStyle, ParseOptions, SvgOptions, layout_with_max_depth, parse_with_options,
    render_svg_with_metrics,
};
use std::{ops::Range, sync::LazyLock};

const MAX_FORMULA_BYTES: usize = 2048;
const MAX_TOTAL_BYTES: usize = 8192;
const MAX_DEPTH: usize = 24;

#[derive(Default)]
pub(super) struct Budget {
    attempts: usize,
    source_bytes: usize,
    pixels: usize,
}

pub(super) struct Equation {
    pub(super) display: bool,
    pub(super) width: u16,
    pub(super) height: u16,
    pub(super) baseline: u16,
    pub(super) alpha: Vec<u8>,
}

impl Builder<'_> {
    pub(super) fn emit_math(
        &mut self,
        source: Range<usize>,
        formula: &str,
        display: bool,
        style: Style,
    ) -> bool {
        if formula.is_empty()
            || formula.len() > MAX_FORMULA_BYTES
            || self.math.attempts >= MAX_EQUATIONS
            || self.math.source_bytes + formula.len() > MAX_TOTAL_BYTES
            || self.math.pixels >= MAX_MATH_PIXELS
        {
            return false;
        }
        // Count failed attempts too. Malformed input cannot force an unbounded
        // number of parses while a partial reply is being streamed.
        self.math.attempts += 1;
        self.math.source_bytes += formula.len();
        let Some(equation) = render(formula, display, MAX_MATH_PIXELS - self.math.pixels) else {
            return false;
        };
        self.math.pixels += equation.alpha.len();
        if display {
            self.ensure_trailing_newlines(1);
        }
        let followed_by_text = source.end < self.source.len();
        self.append(MATH_OBJECT, Some(source), style);
        if !self.out.limited
            && let Some(mapping) = self.out.mappings.last_mut()
        {
            mapping.equation = Some(Box::new(equation));
        }
        if display && followed_by_text {
            self.ensure_trailing_newlines(1);
        }
        true
    }
}

fn render(formula: &str, display: bool, remaining: usize) -> Option<Equation> {
    static FONT: LazyLock<Option<MathFont>> = LazyLock::new(|| MathFont::stix_two_math().ok());
    let font = FONT.as_ref()?;
    let (ast, _) =
        parse_with_options(formula, &ParseOptions::new().with_max_depth(MAX_DEPTH)).ok()?;
    let style = if display {
        MathStyle::Display
    } else {
        MathStyle::Text
    };
    let layout = layout_with_max_depth(&ast, font, style, MAX_DEPTH).ok()?;
    // Render paths from the embedded font. Apply the same offline XML policy
    // and path limits used for SVG attachments.
    let image = render_svg_with_metrics(
        &layout,
        font,
        &SvgOptions {
            font_size_pt: Dim::from_i64(i64::from(MATH_PIXELS_PER_EM)),
            ..SvgOptions::new()
        },
    )
    .ok()?;
    let width = u16::try_from(image.width_pt.ceil_to_u32().ok()?).ok()?;
    let height = u16::try_from(image.height_pt.ceil_to_u32().ok()?).ok()?;
    let baseline = u16::try_from(image.baseline_pt.ceil_to_u32().ok()?).ok()?;
    if !(1..=MAX_MATH_WIDTH).contains(&width)
        || !(1..=MAX_MATH_HEIGHT).contains(&height)
        || baseline > height
        || usize::from(width) * usize::from(height) > remaining
    {
        return None;
    }
    let tree = svg::parse_tree(&image.svg)?;
    let mut pixmap = resvg::tiny_skia::Pixmap::new(u32::from(width), u32::from(height))?;
    let scale = resvg::tiny_skia::Transform::from_scale(
        f32::from(width) / tree.size().width(),
        f32::from(height) / tree.size().height(),
    );
    resvg::render(&tree, scale, &mut pixmap.as_mut());
    let alpha: Vec<_> = pixmap.pixels().iter().map(|pixel| pixel.alpha()).collect();
    alpha
        .iter()
        .any(|&coverage| coverage != 0)
        .then_some(Equation {
            display,
            width,
            height,
            baseline,
            alpha,
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latex_typesets_real_ink_and_rejects_unsupported_or_excessive_work() {
        for formula in [
            r"E=mc^2",
            r"\frac{-b\pm\sqrt{b^2-4ac}}{2a}",
            r"\int_0^\infty e^{-x}\,dx",
            r"\sum_{i=1}^n \alpha_i",
            r"\begin{pmatrix}a&b\\c&d\end{pmatrix}",
        ] {
            let result = render(formula, true, MAX_MATH_PIXELS);
            assert!(result.is_some(), "{formula}");
            if let Some(eq) = result {
                assert!(eq.alpha.contains(&0) && eq.alpha.iter().any(|&a| a > 128));
                assert_eq!(
                    eq.alpha.len(),
                    usize::from(eq.width) * usize::from(eq.height)
                );
                assert!(eq.height > MATH_PIXELS_PER_EM / 2);
            }
        }
        assert!(render(r"\frac{a}{b}", false, 1).is_none());
        assert!(render(r"\input{file}", true, MAX_MATH_PIXELS).is_none());
        let deep = format!("{}x{}", "{".repeat(32), "}".repeat(32));
        assert!(render(&deep, false, MAX_MATH_PIXELS).is_none());
        let source = format!("{}$y$ and $z$.", "$x$ ".repeat(MAX_EQUATIONS));
        let layout = crate::parse_layout(&source);
        assert_eq!(layout.text.matches(MATH_OBJECT).count(), MAX_EQUATIONS);
        assert!(layout.text.ends_with("$y$ and $z$."));
        for literal in ["$y$", "$z$"] {
            assert!(layout.mappings.iter().any(|mapping| {
                mapping.verbatim
                    && mapping.equation.is_none()
                    && &source[mapping.source.clone()] == literal
                    && &layout.text[mapping.display.clone()] == literal
            }));
        }
        let overlong = format!(r"\({}\)", "x".repeat(MAX_FORMULA_BYTES + 1));
        assert_eq!(crate::parse_layout(&overlong).text, overlong);
    }
}
