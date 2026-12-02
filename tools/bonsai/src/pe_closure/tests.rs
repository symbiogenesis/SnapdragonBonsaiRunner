//! Independent PE extent and API-set selection controls.

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use super::{Aliases, Result, imports, normalize_aliases, parse_image, resolve, run};

fn put16(data: &mut [u8], offset: usize, value: u16) {
    data[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}

fn put32(data: &mut [u8], offset: usize, value: u32) {
    data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn image() -> Vec<u8> {
    let mut data = vec![0; 0x1400];
    data[..2].copy_from_slice(b"MZ");
    put32(&mut data, 60, 0x80);
    put32(&mut data, 0x80, 0x4550);
    put16(&mut data, 0x84, 0xaa64);
    put16(&mut data, 0x86, 1);
    put16(&mut data, 0x94, 240);
    put16(&mut data, 0x98, 0x20b);
    put32(&mut data, 0x98 + 108, 16);
    data[0x188..0x18e].copy_from_slice(b".rdata");
    for offset in [0x190, 0x194, 0x198] {
        put32(&mut data, offset, 0x1000);
    }
    put32(&mut data, 0x19c, 0x400);
    data
}

fn write_pe_image(path: &Path, normal: &[&str], delayed: &[&str]) -> Result<()> {
    let mut data = image();
    for (names, directory, start, width, strings) in [
        (normal, 1_usize, 0x1000_u32, 20_usize, 0x1100_u32),
        (delayed, 13_usize, 0x1300_u32, 32_usize, 0x1500_u32),
    ] {
        if !names.is_empty() {
            put32(&mut data, 0x98 + 112 + directory * 8, start);
            put32(
                &mut data,
                0x98 + 116 + directory * 8,
                u32::try_from((names.len() + 1) * width).map_err(|e| e.to_string())?,
            );
        }
        for (i, name) in names.iter().enumerate() {
            let record =
                usize::try_from(start - 0x1000).map_err(|e| e.to_string())? + 0x400 + i * width;
            let rva = strings + u32::try_from(i * 80).map_err(|e| e.to_string())?;
            put32(
                &mut data,
                record + if directory == 13 { 4 } else { 12 },
                rva,
            );
            if directory == 13 {
                put32(&mut data, record, 1);
            }
            let raw_offset = usize::try_from(rva - 0x1000 + 0x400).map_err(|e| e.to_string())?;
            data[raw_offset..raw_offset + name.len()].copy_from_slice(name.as_bytes());
        }
    }
    fs::write(path, data).map_err(|error| error.to_string())
}

fn write_namespace_image(path: &Path) -> Result<()> {
    let mut data = image();
    data[0x188..0x190].fill(0);
    data[0x188..0x18f].copy_from_slice(b".apiset");
    let mut space = vec![0_u8; 200];
    let name: Vec<u8> = "api-ms-win-core-test-l1-1-2"
        .encode_utf16()
        .flat_map(u16::to_le_bytes)
        .collect();
    let host: Vec<u8> = "kernel32.dll"
        .encode_utf16()
        .flat_map(u16::to_le_bytes)
        .collect();
    put32(&mut space, 0, 6);
    put32(&mut space, 4, 200);
    put32(&mut space, 12, 1);
    put32(&mut space, 16, 28);
    put32(&mut space, 24, 31);
    put32(&mut space, 32, 52);
    put32(
        &mut space,
        36,
        u32::try_from(name.len()).map_err(|e| e.to_string())?,
    );
    put32(
        &mut space,
        40,
        u32::try_from(name.len() - 4).map_err(|e| e.to_string())?,
    );
    put32(&mut space, 44, 120);
    put32(&mut space, 48, 1);
    space[52..52 + name.len()].copy_from_slice(&name);
    put32(&mut space, 132, 140);
    put32(
        &mut space,
        136,
        u32::try_from(host.len()).map_err(|e| e.to_string())?,
    );
    space[140..140 + host.len()].copy_from_slice(&host);
    data[0x400..0x400 + space.len()].copy_from_slice(&space);
    fs::write(path, data).map_err(|error| error.to_string())
}

struct ClosureFixture {
    _guard: crate::fs_guard::TempDirGuard,
    bundle: PathBuf,
    system: PathBuf,
}

impl ClosureFixture {
    fn new(name: &str) -> Result<Self> {
        let root = std::env::temp_dir().join(format!(
            "pe-closure-{name}-{}",
            crate::startup_process::unique()
        ));
        fs::create_dir(&root).map_err(|error| error.to_string())?;
        let guard = crate::fs_guard::TempDirGuard::new(root.clone());
        let bundle = root.join("bundle");
        let system = root.join("system");
        fs::create_dir(&bundle).map_err(|error| error.to_string())?;
        fs::create_dir(&system).map_err(|error| error.to_string())?;
        write_pe_image(&bundle.join("candidate.exe"), &["common.dll"], &[])?;
        write_pe_image(&bundle.join("common.dll"), &["kernel32.dll"], &[])?;
        write_pe_image(&system.join("kernel32.dll"), &[], &[])?;
        Ok(Self {
            _guard: guard,
            bundle,
            system,
        })
    }

    fn invoke(&self, aliases: Option<Value>) -> Result<Value> {
        run(json!({
            "bundleDirectory": self.bundle,
            "systemDirectory": self.system,
            "aliases": aliases.unwrap_or_else(|| json!({})),
        }))
    }

    fn invoke_system_namespace(&self) -> Result<Value> {
        run(json!({
            "bundleDirectory": self.bundle,
            "systemDirectory": self.system,
        }))
    }
}

#[test]
fn static_arm64_import_bounds_reject_virtual_tail_and_unterminated_tables() -> Result<()> {
    let mut data = image();
    put32(&mut data, 0x98 + 120, 0x1000);
    put32(&mut data, 0x98 + 124, 40);
    put32(&mut data, 0x40c, 0x1100);
    data[0x500..0x50d].copy_from_slice(b"kernel32.dll\0");
    assert_eq!(
        imports(&parse_image(data.clone())?, false)?,
        ["kernel32.dll"]
    );
    put32(&mut data, 0x98 + 124, 20);
    assert_eq!(
        imports(&parse_image(data.clone())?, false),
        Err("Unterminated import directory".into())
    );
    data.resize(0x2400, 0);
    put32(&mut data, 0x98 + 120, 0x1ff0);
    put32(&mut data, 0x98 + 124, 40);
    assert_eq!(
        imports(&parse_image(data)?, false),
        Err("PE RVA extent outside raw section".into())
    );
    Ok(())
}

#[test]
fn static_arm64_headers_and_delay_va_are_checked() -> Result<()> {
    let mut data = image();
    put16(&mut data, 0x84, 0x8664);
    assert!(parse_image(data).is_err());
    let mut data = image();
    put16(&mut data, 0x94, 111);
    assert!(parse_image(data).is_err());
    let mut data = image();
    put32(&mut data, 0x98 + 108, 17);
    assert!(parse_image(data).is_err());
    let mut data = image();
    put32(&mut data, 0x98 + 112 + 13 * 8, 0x1000);
    put32(&mut data, 0x98 + 116 + 13 * 8, 64);
    put32(&mut data, 0x98 + 24, 0x1000);
    put32(&mut data, 0x404, 0x2100);
    data[0x500..0x50d].copy_from_slice(b"kernel32.dll\0");
    assert_eq!(
        imports(&parse_image(data.clone())?, true)?,
        ["kernel32.dll"]
    );
    put32(&mut data, 0x404, 1);
    assert!(imports(&parse_image(data)?, true).is_err());
    Ok(())
}

#[test]
fn static_api_set_alias_selection_preserves_importer_and_ambiguity_rules() -> Result<()> {
    let dependency = "api-ms-win-core-test-l1-1-0.dll";
    let aliases = Aliases::from([(
        "api-ms-win-core-test-l1-1-*.dll".into(),
        vec![
            (String::new(), "default.dll".into()),
            ("caller".into(), "selected.dll".into()),
        ],
    )]);
    assert_eq!(resolve(&aliases, dependency, "caller.dll")?, "selected.dll");
    assert_eq!(resolve(&aliases, dependency, "other.dll")?, "default.dll");
    let aliases = Aliases::from([(dependency.into(), Vec::new())]);
    assert!(resolve(&aliases, dependency, "caller.dll").is_err());
    let aliases = normalize_aliases(Aliases::from([(
        dependency.to_uppercase(),
        vec![(String::new(), "selected.dll".into())],
    )]))?;
    assert_eq!(resolve(&aliases, dependency, "caller.dll")?, "selected.dll");
    assert!(
        normalize_aliases(Aliases::from([
            (dependency.into(), Vec::new()),
            (
                dependency.to_uppercase(),
                vec![(String::new(), "selected.dll".into())]
            ),
        ]))
        .is_err()
    );
    let aliases = Aliases::from([(
        dependency.into(),
        vec![
            (String::new(), "one.dll".into()),
            (String::new(), "two.dll".into()),
        ],
    )]);
    assert!(resolve(&aliases, dependency, "caller.dll").is_err());
    Ok(())
}

#[test]
fn end_to_end_candidate_and_system_gui_reject_normal_and_delayed_imports() -> Result<()> {
    let fixture = ClosureFixture::new("gui")?;
    let common = fixture.bundle.join("common.dll");
    let kernel = fixture.system.join("kernel32.dll");

    write_pe_image(&common, &["shell32.dll"], &[])?;
    assert!(
        fixture
            .invoke(None)
            .err()
            .unwrap_or_default()
            .contains("GUI dependency")
    );
    write_pe_image(&common, &[], &["user32.dll"])?;
    assert!(
        fixture
            .invoke(None)
            .err()
            .unwrap_or_default()
            .contains("GUI dependency")
    );

    write_pe_image(&common, &["kernel32.dll"], &[])?;
    write_pe_image(&kernel, &["gdi32.dll"], &[])?;
    assert!(
        fixture
            .invoke(None)
            .err()
            .unwrap_or_default()
            .contains("GUI dependency")
    );
    Ok(())
}

#[test]
fn end_to_end_optional_delay_and_api_alias_preserve_scope_and_rejections() -> Result<()> {
    let delay = ClosureFixture::new("delay")?;
    write_pe_image(&delay.system.join("kernel32.dll"), &[], &["user32.dll"])?;
    let report = delay.invoke(None)?;
    let kernel = report["modules"]
        .as_array()
        .and_then(|modules| modules.iter().find(|entry| entry["name"] == "kernel32.dll"))
        .ok_or("Missing kernel32.dll module entry.")?;
    assert_eq!(kernel["delayImports"][0], "user32.dll");
    assert_eq!(report["modelExecuted"], false);

    let alias_fixture = ClosureFixture::new("alias")?;
    let dependency = "api-ms-win-core-test-l1-1-0.dll";
    write_pe_image(&alias_fixture.bundle.join("common.dll"), &[dependency], &[])?;
    for pattern in [dependency, "api-ms-win-core-test-l1-1-*.dll"] {
        let report = alias_fixture.invoke(Some(json!({ pattern: [["", "kernel32.dll"]] })))?;
        let matches = report["requiredEdges"]
            .as_array()
            .map(|edges| {
                edges
                    .iter()
                    .filter(|edge| {
                        edge["import"] == dependency && edge["resolved"] == "kernel32.dll"
                    })
                    .count()
            })
            .unwrap_or(0);
        assert_eq!(matches, 1);
    }
    assert!(
        alias_fixture
            .invoke(Some(json!({ dependency: [] })))
            .err()
            .unwrap_or_default()
            .contains("Unresolved API-set")
    );
    assert!(
        alias_fixture
            .invoke(Some(json!({ dependency: [["", "user32.dll"]] })))
            .err()
            .unwrap_or_default()
            .contains("GUI dependency")
    );
    Ok(())
}

#[test]
fn end_to_end_malformed_headers_raw_extent_and_namespace_controls() -> Result<()> {
    let malformed = ClosureFixture::new("malformed")?;
    let common = malformed.bundle.join("common.dll");
    let kernel = malformed.system.join("kernel32.dll");
    fs::remove_file(&kernel).map_err(|error| error.to_string())?;
    assert!(malformed.invoke(None).is_err());
    fs::write(&kernel, b"MZ").map_err(|error| error.to_string())?;
    assert!(malformed.invoke(None).is_err());
    write_pe_image(&kernel, &[], &[])?;
    let mut data = fs::read(&common).map_err(|error| error.to_string())?;
    put32(&mut data, 0x98 + 124, 20);
    fs::write(&common, data).map_err(|error| error.to_string())?;
    assert!(
        malformed
            .invoke(None)
            .err()
            .unwrap_or_default()
            .contains("Unterminated import")
    );

    let headers = ClosureFixture::new("headers")?;
    let common_headers = headers.bundle.join("common.dll");
    for (offset, is_u16, value) in [
        (0x94_usize, true, 111_u32),
        (0x94, true, 224),
        (0x98 + 108, false, 1),
        (0x98 + 108, false, 17),
    ] {
        write_pe_image(&common_headers, &["kernel32.dll"], &[])?;
        let mut data = fs::read(&common_headers).map_err(|error| error.to_string())?;
        if is_u16 {
            put16(
                &mut data,
                offset,
                u16::try_from(value).map_err(|e| e.to_string())?,
            );
        } else {
            put32(&mut data, offset, value);
        }
        fs::write(&common_headers, data).map_err(|error| error.to_string())?;
        let error = headers.invoke(None).err().unwrap_or_default();
        assert!(
            error.contains("optional header") || error.contains("directory count"),
            "{error}"
        );
    }

    let raw_extent = ClosureFixture::new("raw-extent")?;
    let common_extent = raw_extent.bundle.join("common.dll");
    for directory in [1_usize, 13] {
        write_pe_image(&common_extent, &[], &[])?;
        let mut data = fs::read(&common_extent).map_err(|error| error.to_string())?;
        data.resize(data.len() + 4096, 0);
        put32(&mut data, 0x98 + 112 + directory * 8, 0x1ff0);
        put32(
            &mut data,
            0x98 + 116 + directory * 8,
            if directory == 1 { 40 } else { 64 },
        );
        fs::write(&common_extent, data).map_err(|error| error.to_string())?;
        assert!(
            raw_extent
                .invoke(None)
                .err()
                .unwrap_or_default()
                .contains("extent outside raw section")
        );
    }

    let ns = ClosureFixture::new("namespace")?;
    let schema = ns.system.join("apisetschema.dll");
    write_namespace_image(&schema)?;
    write_pe_image(
        &ns.bundle.join("common.dll"),
        &["api-ms-win-core-test-l1-1-2.dll"],
        &[],
    )?;
    let report = ns.invoke_system_namespace()?;
    let matches = report["requiredEdges"]
        .as_array()
        .map(|edges| {
            edges
                .iter()
                .filter(|edge| {
                    edge["import"] == "api-ms-win-core-test-l1-1-2.dll"
                        && edge["resolved"] == "kernel32.dll"
                })
                .count()
        })
        .unwrap_or(0);
    assert_eq!(matches, 1);
    for (offset, value) in [
        (4_usize, 27_u32),
        (4, 40),
        (16, 190),
        (32, 180),
        (44, 190),
        (132, 184),
    ] {
        write_namespace_image(&schema)?;
        let mut data = fs::read(&schema).map_err(|error| error.to_string())?;
        put32(&mut data, 0x400 + offset, value);
        fs::write(&schema, data).map_err(|error| error.to_string())?;
        assert!(ns.invoke_system_namespace().is_err());
    }

    assert_eq!(run(json!({ "operation": "self-check" }))?["passed"], true);
    Ok(())
}
