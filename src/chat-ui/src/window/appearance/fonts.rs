//! Reading faces are loaded once before the native event loop starts.
use super::egui;
use egui::epaint::text::{Blob, FontTweak, HintingTarget, SmoothHinting, VariationCoords};
use std::{fs::File, path::PathBuf, sync::Arc, sync::LazyLock};

pub(super) const READING_DATA_NAME: &str = "Bonsai Reading";
pub(super) const SEMIBOLD_DATA_NAME: &str = "Bonsai Semibold";
pub(super) const STRONG_DATA_NAME: &str = "Bonsai Strong";
pub(super) const ITALIC_DATA_NAME: &str = "Bonsai Italic";
pub(super) const STRONG_ITALIC_DATA_NAME: &str = "Bonsai Strong Italic";
pub(super) const MONOSPACE_DATA_NAME: &str = "Bonsai Monospace";
pub(super) const CODE_BLOCK_DATA_NAME: &str = "Bonsai Code Block";
pub(super) const CODE_ITALIC_DATA_NAME: &str = "Bonsai Code Italic";
pub(super) const SYMBOLS_DATA_NAME: &str = "Bonsai Symbols";

pub(super) const STRONG_FAMILY: &str = "Bonsai Strong";
pub(super) const SEMIBOLD_FAMILY: &str = "Bonsai Semibold";
pub(super) const ITALIC_FAMILY: &str = "Bonsai Italic";
pub(super) const STRONG_ITALIC_FAMILY: &str = "Bonsai Strong Italic";
pub(super) const CODE_BLOCK_FAMILY: &str = "Bonsai Code Block";
pub(super) const CODE_ITALIC_FAMILY: &str = "Bonsai Code Italic";

const MAX_FONT_BYTES: u64 = 4 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LoadedFontFace {
    pub(crate) path: PathBuf,
    pub(crate) is_variable: bool,
    pub(crate) default_weight: f32,
    pub(crate) italic: bool,
    pub(crate) tweak_scale: f32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct LoadedFontSet {
    pub(crate) reading: Option<LoadedFontFace>,
    pub(crate) semibold: Option<LoadedFontFace>,
    pub(crate) strong: Option<LoadedFontFace>,
    pub(crate) italic: Option<LoadedFontFace>,
    pub(crate) strong_italic: Option<LoadedFontFace>,
    pub(crate) monospace: Option<LoadedFontFace>,
    pub(crate) code_block: Option<LoadedFontFace>,
    pub(crate) code_italic: Option<LoadedFontFace>,
    pub(crate) symbols: Option<LoadedFontFace>,
}

struct FontBundle {
    definitions: egui::FontDefinitions,
    loaded: LoadedFontSet,
}

static FONTS: LazyLock<FontBundle> = LazyLock::new(load);

fn crisp_tweak(scale: f32, weight: Option<f32>) -> FontTweak {
    FontTweak {
        scale,
        hinting: Some(true),
        hinting_target: HintingTarget::Smooth(SmoothHinting {
            light: true,
            symmetric_rendering: false,
            preserve_linear_metrics: true,
        }),
        subpixel_binning: Some(true),
        coords: match weight {
            Some(wght) => VariationCoords::new([(b"wght", wght)]),
            None => VariationCoords::default(),
        },
        ..FontTweak::default()
    }
}

fn fallback() -> egui::FontDefinitions {
    let mut fonts = egui::FontDefinitions::default();
    let proportional = fonts
        .families
        .get(&egui::FontFamily::Proportional)
        .cloned()
        .unwrap_or_default();
    for name in [
        STRONG_FAMILY,
        SEMIBOLD_FAMILY,
        ITALIC_FAMILY,
        STRONG_ITALIC_FAMILY,
    ] {
        fonts
            .families
            .insert(egui::FontFamily::Name(name.into()), proportional.clone());
    }
    let monospace = fonts
        .families
        .get(&egui::FontFamily::Monospace)
        .cloned()
        .unwrap_or_default();
    for name in [CODE_BLOCK_FAMILY, CODE_ITALIC_FAMILY] {
        fonts
            .families
            .insert(egui::FontFamily::Name(name.into()), monospace.clone());
    }
    fonts
}

fn read_font_blob(directory: &std::path::Path, file_name: &str) -> Option<(PathBuf, Blob)> {
    let path = directory.join(file_name);
    let bytes = crate::bounded_file::read(File::open(&path).ok()?, MAX_FONT_BYTES)
        .ok()?
        .filter(|bytes| !bytes.is_empty())?;
    let blob: Blob = Arc::new(bytes);
    Some((path, blob))
}

fn insert_primary(
    fonts: &mut egui::FontDefinitions,
    family: egui::FontFamily,
    data_name: &str,
    blob: Blob,
    tweak: FontTweak,
) {
    fonts.font_data.insert(
        data_name.into(),
        egui::FontData::from_blob(blob, 0).tweak(tweak).into(),
    );
    fonts
        .families
        .entry(family)
        .or_default()
        .insert(0, data_name.into());
}

fn load() -> FontBundle {
    let mut fonts = fallback();
    let mut loaded = LoadedFontSet::default();
    let Some(directory) = super::super::platform::fonts_directory().or_else(|| {
        std::env::var_os("SystemRoot")
            .map(PathBuf::from)
            .filter(|directory| directory.is_absolute())
            .map(|directory| directory.join("Fonts"))
    }) else {
        return FontBundle {
            definitions: fonts,
            loaded,
        };
    };

    // Prefer Windows 11 Segoe UI Variable so body, semibold, and headings share
    // a single optical family; fall back to the matched static Segoe UI faces.
    if let Some((var_path, var_blob)) = read_font_blob(&directory, "SegUIVar.ttf") {
        let specs = [
            (
                egui::FontFamily::Proportional,
                READING_DATA_NAME,
                400.0_f32,
                &mut loaded.reading,
            ),
            (
                egui::FontFamily::Name(SEMIBOLD_FAMILY.into()),
                SEMIBOLD_DATA_NAME,
                600.0_f32,
                &mut loaded.semibold,
            ),
            (
                egui::FontFamily::Name(STRONG_FAMILY.into()),
                STRONG_DATA_NAME,
                650.0_f32,
                &mut loaded.strong,
            ),
        ];
        for (family, data_name, weight, slot) in specs {
            insert_primary(
                &mut fonts,
                family,
                data_name,
                Arc::clone(&var_blob),
                crisp_tweak(1.0, Some(weight)),
            );
            *slot = Some(LoadedFontFace {
                path: var_path.clone(),
                is_variable: true,
                default_weight: weight,
                italic: false,
                tweak_scale: 1.0,
            });
        }
    } else if let (Some((reg_path, reg_blob)), Some((bold_path, bold_blob))) = (
        read_font_blob(&directory, "segoeui.ttf"),
        read_font_blob(&directory, "segoeuib.ttf"),
    ) {
        insert_primary(
            &mut fonts,
            egui::FontFamily::Proportional,
            READING_DATA_NAME,
            reg_blob,
            crisp_tweak(1.0, None),
        );
        loaded.reading = Some(LoadedFontFace {
            path: reg_path,
            is_variable: false,
            default_weight: 400.0,
            italic: false,
            tweak_scale: 1.0,
        });

        if let Some((semi_path, semi_blob)) = read_font_blob(&directory, "seguisb.ttf") {
            insert_primary(
                &mut fonts,
                egui::FontFamily::Name(SEMIBOLD_FAMILY.into()),
                SEMIBOLD_DATA_NAME,
                semi_blob,
                crisp_tweak(1.0, None),
            );
            loaded.semibold = Some(LoadedFontFace {
                path: semi_path,
                is_variable: false,
                default_weight: 600.0,
                italic: false,
                tweak_scale: 1.0,
            });
        } else {
            insert_primary(
                &mut fonts,
                egui::FontFamily::Name(SEMIBOLD_FAMILY.into()),
                SEMIBOLD_DATA_NAME,
                Arc::clone(&bold_blob),
                crisp_tweak(1.0, None),
            );
            loaded.semibold = Some(LoadedFontFace {
                path: bold_path.clone(),
                is_variable: false,
                default_weight: 700.0,
                italic: false,
                tweak_scale: 1.0,
            });
        }

        insert_primary(
            &mut fonts,
            egui::FontFamily::Name(STRONG_FAMILY.into()),
            STRONG_DATA_NAME,
            bold_blob,
            crisp_tweak(1.0, None),
        );
        loaded.strong = Some(LoadedFontFace {
            path: bold_path,
            is_variable: false,
            default_weight: 700.0,
            italic: false,
            tweak_scale: 1.0,
        });
    }

    // Install true typographic italic and bold-italic faces when both exist.
    if let (Some((it_path, it_blob)), Some((bi_path, bi_blob))) = (
        read_font_blob(&directory, "segoeuii.ttf"),
        read_font_blob(&directory, "segoeuiz.ttf"),
    ) {
        insert_primary(
            &mut fonts,
            egui::FontFamily::Name(ITALIC_FAMILY.into()),
            ITALIC_DATA_NAME,
            it_blob,
            crisp_tweak(1.0, None),
        );
        loaded.italic = Some(LoadedFontFace {
            path: it_path,
            is_variable: false,
            default_weight: 400.0,
            italic: true,
            tweak_scale: 1.0,
        });

        insert_primary(
            &mut fonts,
            egui::FontFamily::Name(STRONG_ITALIC_FAMILY.into()),
            STRONG_ITALIC_DATA_NAME,
            bi_blob,
            crisp_tweak(1.0, None),
        );
        loaded.strong_italic = Some(LoadedFontFace {
            path: bi_path,
            is_variable: false,
            default_weight: 700.0,
            italic: true,
            tweak_scale: 1.0,
        });
    }

    // Monospace (inline code) and Code Block (fenced blocks with ligatures).
    let cascadia_mono = read_font_blob(&directory, "CascadiaMono.ttf");
    let cascadia_code = read_font_blob(&directory, "CascadiaCode.ttf");
    let consolas = read_font_blob(&directory, "consola.ttf");

    if let Some((path, blob, is_variable, scale)) = cascadia_mono
        .as_ref()
        .map(|(p, b)| (p.clone(), Arc::clone(b), true, 0.93_f32))
        .or_else(|| {
            cascadia_code
                .as_ref()
                .map(|(p, b)| (p.clone(), Arc::clone(b), true, 0.93_f32))
        })
        .or_else(|| {
            consolas
                .as_ref()
                .map(|(p, b)| (p.clone(), Arc::clone(b), false, 0.94_f32))
        })
    {
        insert_primary(
            &mut fonts,
            egui::FontFamily::Monospace,
            MONOSPACE_DATA_NAME,
            blob,
            crisp_tweak(scale, is_variable.then_some(400.0)),
        );
        loaded.monospace = Some(LoadedFontFace {
            path,
            is_variable,
            default_weight: 400.0,
            italic: false,
            tweak_scale: scale,
        });
    }

    if let Some((path, blob, is_variable, scale)) = cascadia_code
        .map(|(p, b)| (p, b, true, 0.92_f32))
        .or_else(|| cascadia_mono.map(|(p, b)| (p, b, true, 0.92_f32)))
        .or_else(|| consolas.map(|(p, b)| (p, b, false, 0.94_f32)))
    {
        insert_primary(
            &mut fonts,
            egui::FontFamily::Name(CODE_BLOCK_FAMILY.into()),
            CODE_BLOCK_DATA_NAME,
            blob,
            crisp_tweak(scale, is_variable.then_some(400.0)),
        );
        loaded.code_block = Some(LoadedFontFace {
            path,
            is_variable,
            default_weight: 400.0,
            italic: false,
            tweak_scale: scale,
        });
    }

    if let Some((path, blob)) = read_font_blob(&directory, "consolai.ttf") {
        let scale = 0.94_f32;
        insert_primary(
            &mut fonts,
            egui::FontFamily::Name(CODE_ITALIC_FAMILY.into()),
            CODE_ITALIC_DATA_NAME,
            blob,
            crisp_tweak(scale, None),
        );
        loaded.code_italic = Some(LoadedFontFace {
            path,
            is_variable: false,
            default_weight: 400.0,
            italic: true,
            tweak_scale: scale,
        });
    } else if let Some(mono) = loaded.monospace.clone()
        && let Some(data) = fonts.font_data.get(MONOSPACE_DATA_NAME).cloned()
    {
        fonts.font_data.insert(CODE_ITALIC_DATA_NAME.into(), data);
        fonts
            .families
            .entry(egui::FontFamily::Name(CODE_ITALIC_FAMILY.into()))
            .or_default()
            .insert(0, CODE_ITALIC_DATA_NAME.into());
        loaded.code_italic = Some(LoadedFontFace {
            italic: false,
            ..mono
        });
    }

    // Native Windows symbols (arrows, checkmarks, bullets, box drawing) sit
    // behind the primary face and ahead of the bundled fallback fonts.
    if let Some((sym_path, sym_blob)) = read_font_blob(&directory, "seguisym.ttf") {
        fonts.font_data.insert(
            SYMBOLS_DATA_NAME.into(),
            egui::FontData::from_blob(sym_blob, 0)
                .tweak(crisp_tweak(1.0, None))
                .into(),
        );
        let families = [
            egui::FontFamily::Proportional,
            egui::FontFamily::Monospace,
            egui::FontFamily::Name(SEMIBOLD_FAMILY.into()),
            egui::FontFamily::Name(STRONG_FAMILY.into()),
            egui::FontFamily::Name(ITALIC_FAMILY.into()),
            egui::FontFamily::Name(STRONG_ITALIC_FAMILY.into()),
            egui::FontFamily::Name(CODE_BLOCK_FAMILY.into()),
            egui::FontFamily::Name(CODE_ITALIC_FAMILY.into()),
        ];
        for family in families {
            let list = fonts.families.entry(family).or_default();
            let pos = usize::from(!list.is_empty());
            list.insert(pos, SYMBOLS_DATA_NAME.into());
        }
        loaded.symbols = Some(LoadedFontFace {
            path: sym_path,
            is_variable: false,
            default_weight: 400.0,
            italic: false,
            tweak_scale: 1.0,
        });
    }

    FontBundle {
        definitions: fonts,
        loaded,
    }
}

/// Call before creating the native window so production configure never hits disk.
pub(super) fn prepare() {
    let _ = LazyLock::force(&FONTS);
}

pub(super) fn configure(ctx: &egui::Context) {
    ctx.set_fonts(FONTS.definitions.clone());
}

pub(super) fn has_native_italics() -> bool {
    FONTS.loaded.italic.is_some() && FONTS.loaded.strong_italic.is_some()
}

pub(super) fn has_native_code_italic() -> bool {
    FONTS
        .loaded
        .code_italic
        .as_ref()
        .is_some_and(|face| face.italic)
}

#[allow(
    dead_code,
    reason = "Consumed by DirectWrite engine initialization."
)]
pub(crate) fn loaded_font_set() -> &'static LoadedFontSet {
    &FONTS.loaded
}

#[cfg(test)]
pub(super) fn base_fonts() -> egui::FontDefinitions {
    prepare();
    FONTS.definitions.clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markdown_native_reading_faces_keep_distinct_weight_and_bundled_fallbacks() {
        prepare();
        let fonts = FONTS.definitions.clone();
        let regular = &fonts.families[&egui::FontFamily::Proportional];
        let semibold = &fonts.families[&egui::FontFamily::Name(SEMIBOLD_FAMILY.into())];
        let strong = &fonts.families[&egui::FontFamily::Name(STRONG_FAMILY.into())];
        let italic = &fonts.families[&egui::FontFamily::Name(ITALIC_FAMILY.into())];
        let strong_italic = &fonts.families[&egui::FontFamily::Name(STRONG_ITALIC_FAMILY.into())];
        let monospace = &fonts.families[&egui::FontFamily::Monospace];
        let code_block = &fonts.families[&egui::FontFamily::Name(CODE_BLOCK_FAMILY.into())];

        assert_eq!(
            regular.first().map(String::as_str),
            Some(READING_DATA_NAME)
        );
        assert_eq!(
            semibold.first().map(String::as_str),
            Some(SEMIBOLD_DATA_NAME)
        );
        assert_eq!(strong.first().map(String::as_str), Some(STRONG_DATA_NAME));
        assert_eq!(italic.first().map(String::as_str), Some(ITALIC_DATA_NAME));
        assert_eq!(
            strong_italic.first().map(String::as_str),
            Some(STRONG_ITALIC_DATA_NAME)
        );
        assert_eq!(
            monospace.first().map(String::as_str),
            Some(MONOSPACE_DATA_NAME)
        );
        assert_eq!(
            code_block.first().map(String::as_str),
            Some(CODE_BLOCK_DATA_NAME)
        );

        assert_ne!(
            fonts.font_data[READING_DATA_NAME],
            fonts.font_data[STRONG_DATA_NAME]
        );
        assert_ne!(
            fonts.font_data[READING_DATA_NAME],
            fonts.font_data[SEMIBOLD_DATA_NAME]
        );
        assert_ne!(
            fonts.font_data[ITALIC_DATA_NAME],
            fonts.font_data[STRONG_ITALIC_DATA_NAME]
        );
        for family in [regular, semibold, strong, italic, strong_italic] {
            assert!(family.iter().any(|name| name == "Ubuntu-Light"));
        }
        for family in [monospace, code_block] {
            assert!(family.iter().any(|name| name == "Hack"));
        }

        let loaded = loaded_font_set();
        assert!(loaded.reading.is_some());
        assert!(loaded.strong.is_some());
        assert!(has_native_italics());

        let fallback = fallback();
        assert_eq!(
            fallback.families[&egui::FontFamily::Name(STRONG_FAMILY.into())],
            fallback.families[&egui::FontFamily::Proportional]
        );
        assert_eq!(
            fallback.families[&egui::FontFamily::Name(ITALIC_FAMILY.into())],
            fallback.families[&egui::FontFamily::Proportional]
        );
        assert_eq!(
            fallback.families[&egui::FontFamily::Name(CODE_BLOCK_FAMILY.into())],
            fallback.families[&egui::FontFamily::Monospace]
        );
    }
}
