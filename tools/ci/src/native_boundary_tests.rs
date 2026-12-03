//! Miniature independent file-set, tamper and qualification-refusal controls.

use super::{Entry, Exclusion, Family, Manifest, digest, ordinary_path, verify};
use crate::impact::workspace::ScratchDir;
use std::fs;

type TestResult = Result<(), Box<dyn std::error::Error>>;

struct Scratch(ScratchDir);

impl Scratch {
    fn new() -> Result<Self, Box<dyn std::error::Error>> {
        Ok(Self(ScratchDir::new("Bonsai-NativeBoundary")?))
    }

    fn fixture(&self) -> Result<Manifest, Box<dyn std::error::Error>> {
        fs::write(self.0.join("adapter.cpp"), b"native source identity")?;
        fs::write(self.0.join("CMakeLists.txt"), b"operative compiler edge")?;
        let entry = |path: &str| -> Result<Entry, Box<dyn std::error::Error>> {
            let (bytes, sha256) = digest(&self.0.join(path), super::MAX_FILE)?;
            Ok(Entry {
                path: path.into(),
                bytes,
                sha256,
                family: "reference".into(),
            })
        };
        Ok(Manifest {
            schema_version: 1,
            kind: "checked-in-native-retirement-boundary".into(),
            repository: "runner".into(),
            source_revision: "a".repeat(40),
            exclusions: [".git", ".worktrees", "target", "third_party"]
                .into_iter()
                .map(|path| Exclusion {
                    path: path.into(),
                    reason: "explicit build/vendor boundary".into(),
                })
                .collect(),
            families: vec![Family {
                id: "reference".into(),
                obligations: vec!["Preserve original assertions and independent replay.".into()],
                retirement_qualified: false,
            }],
            files: vec![entry("adapter.cpp")?],
            edges: vec![entry("CMakeLists.txt")?],
        })
    }
}

#[test]
fn native_boundary_binds_exact_files_edges_and_never_grants_retirement() -> TestResult {
    let scratch = Scratch::new()?;
    let manifest = scratch.fixture()?;
    let report = verify(&scratch.0, &manifest)?;
    assert_eq!(report["nativeFiles"], 1);
    assert_eq!(report["operativeAndContractEdges"], 1);
    for field in [
        "sourceExecuted",
        "gitRevisionVerified",
        "externalSourceClosureQualified",
        "compiledClosureQualified",
        "independentParityQualified",
        "nativeRetirementQualified",
    ] {
        assert_eq!(report[field], false, "{field}");
    }
    Ok(())
}

#[test]
fn native_boundary_rejects_added_deleted_changed_files_and_changed_edges() -> TestResult {
    let scratch = Scratch::new()?;
    let manifest = scratch.fixture()?;
    fs::write(scratch.0.join("unreviewed.HPP"), b"extra native header")?;
    assert!(verify(&scratch.0, &manifest).is_err());
    fs::remove_file(scratch.0.join("unreviewed.HPP"))?;
    fs::remove_file(scratch.0.join("adapter.cpp"))?;
    assert!(verify(&scratch.0, &manifest).is_err());
    fs::write(scratch.0.join("adapter.cpp"), b"changed source identity")?;
    assert!(verify(&scratch.0, &manifest).is_err());
    fs::write(scratch.0.join("adapter.cpp"), b"native source identity")?;
    fs::write(scratch.0.join("CMakeLists.txt"), b"changed compiler edge")?;
    assert!(verify(&scratch.0, &manifest).is_err());
    Ok(())
}

#[test]
fn native_boundary_rejects_qualification_flips_empty_obligations_and_hidden_sources() -> TestResult
{
    let scratch = Scratch::new()?;
    let mut manifest = scratch.fixture()?;
    manifest.families[0].retirement_qualified = true;
    assert!(verify(&scratch.0, &manifest).is_err());
    manifest.families[0].retirement_qualified = false;
    manifest.families[0].obligations.clear();
    assert!(verify(&scratch.0, &manifest).is_err());
    manifest.families[0]
        .obligations
        .push("Required independent assertions".into());
    manifest.exclusions.push(Exclusion {
        path: "adapter.cpp".into(),
        reason: "attempted omission".into(),
    });
    assert!(verify(&scratch.0, &manifest).is_err());
    manifest.exclusions.pop();
    manifest.edges[0].path = "../outside".into();
    assert!(verify(&scratch.0, &manifest).is_err());
    for path in [
        "../outside",
        "a//b",
        "C:/outside",
        "a\\b",
        "NUL.cpp",
        "a/COM1.h",
        "a/trailing.",
    ] {
        assert!(!ordinary_path(path), "{path}");
    }
    Ok(())
}

#[test]
fn native_boundary_keeps_build_vendor_and_historical_data_exclusions_explicit() -> TestResult {
    let scratch = Scratch::new()?;
    let manifest = scratch.fixture()?;
    for directory in ["target", ".worktrees", "third_party"] {
        fs::create_dir(scratch.0.join(directory))?;
        fs::write(
            scratch.0.join(directory).join("external.cpp"),
            b"excluded build or vendor source",
        )?;
    }
    fs::create_dir(scratch.0.join("evidence"))?;
    fs::write(
        scratch.0.join("evidence/native.c.txt"),
        b"historical data, not an operative source file",
    )?;
    assert!(verify(&scratch.0, &manifest).is_ok());
    fs::write(
        scratch.0.join("evidence/operative.c"),
        b"new operative source cannot hide as evidence",
    )?;
    assert!(verify(&scratch.0, &manifest).is_err());
    Ok(())
}

#[test]
fn verify_in_tree_reads_runner_manifest_and_rejects_tamper() -> TestResult {
    let scratch = Scratch::new()?;
    let manifest = scratch.fixture()?;
    let document = serde_json::json!({
        "schemaVersion": manifest.schema_version,
        "kind": manifest.kind,
        "repository": manifest.repository,
        "sourceRevision": manifest.source_revision,
        "exclusions": manifest.exclusions.iter().map(|entry| serde_json::json!({
            "path": entry.path,
            "reason": entry.reason,
        })).collect::<Vec<_>>(),
        "families": manifest.families.iter().map(|family| serde_json::json!({
            "id": family.id,
            "obligations": family.obligations,
            "retirementQualified": family.retirement_qualified,
        })).collect::<Vec<_>>(),
        "files": manifest.files.iter().map(|entry| serde_json::json!({
            "path": entry.path,
            "bytes": entry.bytes,
            "sha256": entry.sha256,
            "family": entry.family,
        })).collect::<Vec<_>>(),
        "edges": manifest.edges.iter().map(|entry| serde_json::json!({
            "path": entry.path,
            "bytes": entry.bytes,
            "sha256": entry.sha256,
            "family": entry.family,
        })).collect::<Vec<_>>(),
    });
    fs::create_dir_all(scratch.0.join("tools/ci"))?;
    fs::write(
        scratch.0.join("tools/ci/native-boundary.runner.json"),
        serde_json::to_vec_pretty(&document)?,
    )?;
    assert!(super::verify_in_tree(&scratch.0).is_ok());
    fs::write(scratch.0.join("adapter.cpp"), b"tampered native source")?;
    assert!(super::verify_in_tree(&scratch.0).is_err());
    Ok(())
}

#[test]
fn native_boundary_refresh_updates_only_cargo_identities() -> TestResult {
    let scratch = Scratch::new()?;
    let mut manifest = scratch.fixture()?;
    let mut cargo_paths = vec![
        "Cargo.lock".to_owned(),
        "Cargo.toml".to_owned(),
        "member/Cargo.toml".to_owned(),
        "tools/native-reference/pins.json".to_owned(),
    ];
    fs::create_dir(scratch.0.join("member"))?;
    fs::create_dir_all(scratch.0.join("tools/native-reference"))?;
    cargo_paths.sort();
    for path in &cargo_paths {
        let mut edge = Entry {
            path: path.into(),
            bytes: 0,
            sha256: "0".repeat(64),
            family: "reference".into(),
        };
        let file = scratch.0.join(path);
        fs::write(&file, b"old\r\n")?;
        (edge.bytes, edge.sha256) = digest(&file, super::MAX_FILE)?;
        manifest.edges.push(edge);
        fs::write(file, b"new identity\r\n")?;
    }
    fs::create_dir_all(scratch.0.join("tools/ci"))?;
    let path = scratch.0.join(super::RUNNER_MANIFEST);
    fs::write(&path, serde_json::to_vec_pretty(&manifest)?)?;
    let parent = "b".repeat(40);
    assert_eq!(
        super::refresh_runner_cargo_edges(&scratch.0, &parent, &cargo_paths, |file| {
            digest(&scratch.0.join(file), super::MAX_FILE)
        })?,
        super::RUNNER_MANIFEST
    );
    let refreshed: Manifest = serde_json::from_slice(&fs::read(path)?)?;
    assert_eq!(refreshed.source_revision, parent);
    assert_eq!(refreshed.edges[0].sha256, manifest.edges[0].sha256);
    assert_eq!(refreshed.files[0].sha256, manifest.files[0].sha256);
    verify(&scratch.0, &refreshed)?;
    Ok(())
}

#[test]
fn native_boundary_accepts_empty_file_set_and_rejects_untracked_cpp() -> TestResult {
    let scratch = Scratch::new()?;
    let mut manifest = scratch.fixture()?;
    fs::remove_file(scratch.0.join("adapter.cpp"))?;
    manifest.repository = "prism".into();
    manifest.exclusions.pop();
    manifest.files.clear();
    let report = verify(&scratch.0, &manifest)?;
    assert_eq!(report["nativeFiles"], 0);
    assert_eq!(report["operativeAndContractEdges"], 1);
    assert_eq!(report["nativeRetirementQualified"], false);
    fs::write(scratch.0.join("rogue.cpp"), b"untracked c++")?;
    assert!(verify(&scratch.0, &manifest).is_err());
    Ok(())
}

#[test]
fn native_boundary_refresh_updates_stale_entries_checks_and_preserves_clean_noop() -> TestResult {
    let scratch = Scratch::new()?;
    let manifest = scratch.fixture()?;
    fs::create_dir_all(scratch.0.join("tools/ci"))?;
    let manifest_path = scratch.0.join(super::RUNNER_MANIFEST);
    let mut initial = serde_json::to_string_pretty(&manifest)?;
    initial.push_str("\r\n");
    let initial = initial.replace('\n', "\r\n").replace("\r\r\n", "\r\n");
    fs::write(&manifest_path, &initial)?;

    // Clean manifest is a no-op for both check and refresh without rewriting bytes.
    let noop = super::refresh_in_tree(&scratch.0, None, false)?;
    assert!(noop.contains("already up to date"));
    assert_eq!(fs::read_to_string(&manifest_path)?, initial);
    assert!(super::refresh_in_tree(&scratch.0, None, true)?.contains("already up to date"));

    // Mutate both a tracked C/C++ file and a tracked edge.
    fs::write(
        scratch.0.join("adapter.cpp"),
        b"updated native source identity",
    )?;
    fs::write(scratch.0.join("CMakeLists.txt"), b"updated compiler edge")?;

    // --check fails listing stale paths without rewriting the manifest.
    let check_err = super::refresh_in_tree(&scratch.0, None, true)
        .err()
        .ok_or("Expected --check to reject stale native boundary entries")?;
    assert!(check_err.contains("adapter.cpp"));
    assert!(check_err.contains("CMakeLists.txt"));
    assert_eq!(fs::read_to_string(&manifest_path)?, initial);

    // Refresh updates bytes, sha256, and explicit sourceRevision, preserving CRLF.
    let next_rev = "b".repeat(40);
    let refreshed_msg = super::refresh_in_tree(&scratch.0, Some(&next_rev), false)?;
    assert!(refreshed_msg.contains(&next_rev));
    assert!(refreshed_msg.contains("adapter.cpp"));
    assert!(refreshed_msg.contains("CMakeLists.txt"));
    let written = fs::read_to_string(&manifest_path)?;
    assert!(written.ends_with("\r\n"));
    let parsed: Manifest = serde_json::from_str(&written)?;
    assert_eq!(parsed.source_revision, next_rev);
    super::verify_in_tree(&scratch.0)?;
    Ok(())
}

#[test]
fn native_boundary_refresh_forbids_added_or_deleted_native_files() -> TestResult {
    let scratch = Scratch::new()?;
    let manifest = scratch.fixture()?;
    fs::create_dir_all(scratch.0.join("tools/ci"))?;
    let manifest_path = scratch.0.join(super::RUNNER_MANIFEST);
    let initial = serde_json::to_vec_pretty(&manifest)?;
    fs::write(&manifest_path, &initial)?;

    fs::write(scratch.0.join("extra.cpp"), b"added unreviewed C++")?;
    assert!(super::refresh_in_tree(&scratch.0, None, false).is_err());
    assert!(super::refresh_in_tree(&scratch.0, None, true).is_err());
    assert_eq!(fs::read(&manifest_path)?, initial);
    fs::remove_file(scratch.0.join("extra.cpp"))?;

    fs::remove_file(scratch.0.join("adapter.cpp"))?;
    assert!(super::refresh_in_tree(&scratch.0, None, false).is_err());
    assert_eq!(fs::read(&manifest_path)?, initial);
    Ok(())
}

#[test]
fn native_boundary_refresh_cli_validates_flags() -> TestResult {
    let scratch = Scratch::new()?;
    let manifest = scratch.fixture()?;
    fs::create_dir_all(scratch.0.join("tools/ci"))?;
    fs::write(
        scratch.0.join(super::RUNNER_MANIFEST),
        serde_json::to_vec_pretty(&manifest)?,
    )?;

    let root_os = scratch.0.as_os_str().to_os_string();
    let rev = "c".repeat(40);
    let err = crate::command::run(&[
        "native-boundary-refresh".into(),
        "--root".into(),
        root_os.clone(),
        "--revision".into(),
        rev.clone().into(),
        "--check".into(),
    ])
    .err()
    .ok_or("Expected stale sourceRevision check failure")?;
    assert!(err.contains(&rev));

    let ok = crate::command::run(&[
        "native-boundary-refresh".into(),
        "--root".into(),
        root_os.clone(),
        "--revision".into(),
        rev.clone().into(),
    ])?;
    assert!(ok.contains("sourceRevision") && ok.contains(&rev));
    super::verify_in_tree(&scratch.0)?;

    assert!(
        crate::command::run(&[
            "native-boundary-refresh".into(),
            "--root".into(),
            root_os,
            "--revision".into(),
            "not-a-sha".into(),
        ])
        .is_err()
    );
    Ok(())
}
