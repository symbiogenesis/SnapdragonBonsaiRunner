//! Frozen visual facts for the discovery and held-out ZwZ2 screens.
use std::{collections::BTreeMap, io::Cursor, sync::OnceLock};

use serde::Deserialize;

const MANIFEST: &str = include_str!("../../../docs/fixtures/zwz2/cases.json");
const PINS: &str = include_str!("../../../docs/fixtures/zwz2/normalized/sha256.json");
const WIDTH: usize = 1280;
const HEIGHT: usize = 640;

fn png(id: &str) -> crate::Result<&'static [u8]> {
    let bytes: &'static [u8] = match id {
        "queue-cards" => {
            include_bytes!("../../../docs/fixtures/zwz2/normalized/queue-cards.png")
        }
        "weekly-bars" => {
            include_bytes!("../../../docs/fixtures/zwz2/normalized/weekly-bars.png")
        }
        "sensor-map" => {
            include_bytes!("../../../docs/fixtures/zwz2/normalized/sensor-map.png")
        }
        "alert-trays" => {
            include_bytes!("../../../docs/fixtures/zwz2/normalized/alert-trays.png")
        }
        "route-lengths" => {
            include_bytes!("../../../docs/fixtures/zwz2/normalized/route-lengths.png")
        }
        "transfer-map" => {
            include_bytes!("../../../docs/fixtures/zwz2/normalized/transfer-map.png")
        }
        _ => return Err(format!("Unknown ZwZ2 case {id}")),
    };
    Ok(bytes)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Manifest {
    schema_version: u32,
    colors: BTreeMap<String, [u8; 3]>,
    cases: Vec<Case>,
}

#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct Case {
    split: String,
    pub(crate) prompt_id: String,
    pub(crate) category: String,
    kind: String,
    pub(crate) prompt_text: String,
    pub(crate) expected_answer: BTreeMap<String, String>,
    pub(crate) rubric: String,
    objects: Vec<Feature>,
    #[serde(skip)]
    pub(crate) image_sha256: String,
    #[serde(skip)]
    png: &'static [u8],
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Shape {
    Rect,
    Circle,
    Diamond,
    Triangle,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Feature {
    shape: Shape,
    color: String,
    bounds: [u16; 4],
}

/// Remove the single leading reasoning envelope emitted by DR-G2 capture.
/// Empty output leaves incomplete or ambiguous envelopes unresolved.
pub(crate) fn final_answer(text: &str) -> &str {
    let Some(body) = text.trim_start().strip_prefix("<think>") else {
        return text;
    };
    let Some((reasoning, answer)) = body.split_once("</think>") else {
        return "";
    };
    if reasoning.contains("<think>") || answer.contains("<think>") || answer.contains("</think>") {
        return "";
    }
    answer.trim_start()
}

impl Case {
    pub(crate) fn prompt_sha256(&self) -> String {
        crate::identity::sha256(self.prompt_text.as_bytes())
    }

    pub(crate) fn png(&self) -> &'static [u8] {
        self.png
    }

    /// A malformed answer is unresolved. A well-formed answer names every
    /// incorrect fact independently so repeated misses can intersect by fact.
    pub(crate) fn missed_facts(&self, text: &str) -> Option<Vec<String>> {
        let value = crate::strict_json::decode(final_answer(text).as_bytes()).ok()?;
        let fields = value.as_object()?;
        if fields.len() != self.expected_answer.len() + 1
            || fields.get("grounding")?.as_str()?.trim().is_empty()
        {
            return None;
        }
        let mut missed = Vec::new();
        for (key, expected) in &self.expected_answer {
            let actual = fields.get(key)?.as_str()?;
            if actual != expected {
                missed.push(key.clone());
            }
        }
        Some(missed)
    }

    pub(crate) fn matched_facts(&self, text: &str) -> Option<usize> {
        self.missed_facts(text)
            .map(|missed| self.expected_answer.len() - missed.len())
    }
}

// Inspect every pixel in each specified region. The two-pixel band around a
// colored object's edge absorbs antialiasing by the source renderer and WIC.
// Outside all regions, any extra object in an audited color fails the fixture.
fn verify_features(case: &Case, colors: &BTreeMap<String, [u8; 3]>) -> crate::Result<()> {
    let fail = |detail| format!("ZwZ2 feature oracle: {}: {detail}", case.prompt_id);
    let mut reader = png::Decoder::new(Cursor::new(case.png()))
        .read_info()
        .map_err(|e| e.to_string())?;
    let info = reader.info();
    if info.width != 1280
        || info.height != 640
        || info.color_type != png::ColorType::Rgba
        || info.bit_depth != png::BitDepth::Eight
        || info.animation_control.is_some()
    {
        return Err(fail("expected a static 1280x640 8-bit RGBA frame"));
    }
    let mut bytes = vec![0; WIDTH * HEIGHT * 4];
    reader
        .next_frame(&mut bytes)
        .and_then(|_| reader.finish())
        .map_err(|e| e.to_string())?;
    let (rgba, _) = bytes.as_chunks::<4>();
    let mut claimed = vec![false; WIDTH * HEIGHT];
    for feature in &case.objects {
        let color = colors
            .get(&feature.color)
            .ok_or_else(|| fail("unknown color"))?;
        let [x, y, w, h] = feature.bounds;
        if w < 12
            || h < 12
            || u32::from(x) + u32::from(w) > 1280
            || u32::from(y) + u32::from(h) > 640
        {
            return Err(fail("invalid feature bounds"));
        }
        for dy in 0..h {
            for dx in 0..w {
                let index = usize::from(y + dy) * WIDTH + usize::from(x + dx);
                if std::mem::replace(&mut claimed[index], true) {
                    return Err(fail("overlapping feature bounds"));
                }
                let u = (2.0 * f64::from(dx) + 1.0) / f64::from(w) - 1.0;
                let v = (2.0 * f64::from(dy) + 1.0) / f64::from(h) - 1.0;
                // Values below one are inside the mathematical silhouette.
                let distance = match feature.shape {
                    Shape::Rect => u.abs().max(v.abs()),
                    Shape::Circle => u.hypot(v),
                    Shape::Diamond => u.abs() + v.abs(),
                    Shape::Triangle => v.max(2.0 * u.abs() - v),
                };
                let tolerance = 5.0 / f64::from(w.min(h));
                let observed = rgba[index][..3] == color[..];
                if (distance < 1.0 - tolerance && !observed)
                    || (distance > 1.0 + tolerance && observed)
                    || (!observed && colors.values().any(|c| rgba[index][..3] == c[..]))
                {
                    return Err(fail("color or silhouette disagrees with supporting region"));
                }
            }
        }
    }
    if rgba.iter().zip(claimed).any(|(pixel, inside)| {
        pixel[3] != 255 || (!inside && colors.values().any(|color| pixel[..3] == color[..]))
    }) {
        return Err(fail("unclaimed colored object or non-opaque pixel"));
    }
    Ok(())
}

fn load(split: &str) -> crate::Result<Vec<Case>> {
    let manifest: Manifest = serde_json::from_str(MANIFEST).map_err(|e| e.to_string())?;
    let pins: BTreeMap<String, String> = serde_json::from_str(PINS).map_err(|e| e.to_string())?;
    if manifest.schema_version != 1 || pins.len() != 6 || manifest.cases.len() != 6 {
        return Err("Invalid frozen ZwZ2 inventory".into());
    }
    let mut kinds = std::collections::BTreeSet::new();
    let mut selected = Vec::new();
    for mut case in manifest.cases.into_iter().filter(|c| c.split == split) {
        let pin = pins
            .get(&case.prompt_id)
            .ok_or("Missing frozen normalized PNG identity")?;
        case.png = png(&case.prompt_id)?;
        case.image_sha256 = crate::identity::sha256(case.png());
        if &case.image_sha256 != pin
            || !crate::identity::is_lower_hex(pin, 64)
            || case.category != "multimodal"
            || case.objects.is_empty()
            || case.expected_answer.is_empty()
            || case.expected_answer.contains_key("grounding")
            || case.rubric.is_empty()
            || !kinds.insert(case.kind.clone())
        {
            return Err(format!(
                "Invalid frozen identity or rubric for {}",
                case.prompt_id
            ));
        }
        verify_features(&case, &manifest.colors)?;
        selected.push(case);
    }
    if kinds
        != ["chart", "diagram", "screenshot"]
            .into_iter()
            .map(str::to_owned)
            .collect()
    {
        return Err(format!("Incomplete ZwZ2 {split} inventory"));
    }
    Ok(selected)
}

pub(crate) fn cases(split: &str) -> crate::Result<Vec<Case>> {
    static DISCOVERY: OnceLock<crate::Result<Vec<Case>>> = OnceLock::new();
    static HELDOUT: OnceLock<crate::Result<Vec<Case>>> = OnceLock::new();
    let cache = match split {
        "discovery" => &DISCOVERY,
        "heldout" => &HELDOUT,
        _ => return Err(format!("Unknown ZwZ2 split: {split}")),
    };
    cache.get_or_init(|| load(split)).clone()
}

pub(crate) fn case(
    split: &str,
    id: &str,
    prompt_sha256: &str,
    image_sha256: &str,
) -> crate::Result<Case> {
    cases(split)?
        .into_iter()
        .find(|c| {
            c.prompt_id == id
                && c.prompt_sha256() == prompt_sha256
                && c.image_sha256 == image_sha256
        })
        .ok_or_else(|| format!("Unknown ZwZ2 {split} prompt/image binding for {id}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn zwz2_oracle_admits_disjoint_exact_images_and_checks_answer_schema() -> crate::Result<()> {
        let mut ids = BTreeSet::new();
        let mut images = BTreeSet::new();
        let mut prompts = BTreeSet::new();
        for split in ["discovery", "heldout"] {
            for item in cases(split)? {
                assert!(ids.insert(item.prompt_id.clone()));
                assert!(images.insert(item.image_sha256.clone()));
                assert!(prompts.insert(item.prompt_sha256()));
                assert!(
                    case(
                        split,
                        &item.prompt_id,
                        &item.prompt_sha256(),
                        &item.image_sha256
                    )
                    .is_ok()
                );
                assert!(
                    case(
                        split,
                        &item.prompt_id,
                        &item.prompt_sha256(),
                        &"0".repeat(64)
                    )
                    .is_err()
                );
                let mut fields = item.expected_answer.clone();
                fields.insert("grounding".into(), "Compared both regions.".into());
                let text = serde_json::to_string(&fields).map_err(|e| e.to_string())?;
                assert_eq!(item.matched_facts(&text), Some(item.expected_answer.len()));
                let wrapped = format!(" \n<think>private reasoning</think>\n{text}");
                assert_eq!(final_answer(&wrapped), text);
                assert_eq!(
                    item.matched_facts(&wrapped),
                    Some(item.expected_answer.len())
                );
                for prefix in [
                    "<think>unfinished",
                    "<think>nested<think>reason</think>",
                    "<think>reason</think><think>more</think>",
                    "<think>reason</think></think>",
                    "preamble <think>reason</think>",
                ] {
                    assert_eq!(item.matched_facts(&format!("{prefix}{text}")), None);
                }
                let duplicate = text.replacen('{', r#"{"grounding":"duplicate","#, 1);
                assert_eq!(item.matched_facts(&duplicate), None);
                fields.insert("extra".into(), "unknown".into());
                assert_eq!(
                    item.matched_facts(&serde_json::json!(fields).to_string()),
                    None
                );
                let Some(key) = item.expected_answer.keys().next() else {
                    return Err("No fact".into());
                };
                fields.remove("extra");
                fields.insert(key.clone(), "incorrect".into());
                assert_eq!(
                    item.missed_facts(&serde_json::json!(fields).to_string()),
                    Some(vec![key.clone()])
                );
            }
        }
        Ok(())
    }
}
