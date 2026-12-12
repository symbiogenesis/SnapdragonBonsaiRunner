//! Bounded source sanity against Git's immutable outgoing ref tips.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use crate::Result;

#[cfg(windows)]
#[path = "push_sanity_windows.rs"]
mod windows;

#[cfg(windows)]
pub(super) fn prepare_prism(root: &Path, revision: &str) -> Result<String> {
    windows::prepare_prism(root, revision)
}

#[cfg(windows)]
pub(super) fn check_prism_release(root: &Path, cache: &Path) -> Result<String> {
    windows::check_prism_release(root, cache)
}

const USAGE: &str = "bonsai-ci push-sanity --root PATH [--policy-root PATH] (Git pre-push updates on stdin)\n\
                     bonsai-ci push-sanity --power-status";

#[derive(Debug, PartialEq, Eq)]
struct RefUpdate {
    local_oid: String,
    remote_ref: String,
    remote_oid: String,
}

fn is_git_object_id(value: &str) -> bool {
    matches!(value.len(), 40 | 64) && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn parse_ref_updates(text: &str) -> Result<Vec<RefUpdate>> {
    let mut result = Vec::new();
    for line in text.lines().filter(|line| !line.trim().is_empty()) {
        let fields: Vec<_> = line.split_whitespace().collect();
        if fields.len() != 4 || !is_git_object_id(fields[1]) || !is_git_object_id(fields[3]) {
            return Err("Push blocked: malformed Git pre-push ref update.".into());
        }
        if !fields[1].bytes().all(|byte| byte == b'0') {
            result.push(RefUpdate {
                local_oid: fields[1].to_ascii_lowercase(),
                remote_ref: fields[2].into(),
                remote_oid: fields[3].to_ascii_lowercase(),
            });
        }
    }
    Ok(result)
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Selection {
    rust: bool,
    workflows: bool,
    powershell: Vec<String>,
    markdown: Vec<String>,
    markdown_policy: bool,
    cache_actions: Vec<&'static str>,
    cache_closures: bool,
    workspace_registry: bool,
    native_boundary: bool,
    hexagon_locks: bool,
    release_tools: bool,
    source_fixture: bool,
    foundation_handoff: bool,
    device_concurrency: bool,
    ci_bootstrap_cache: bool,
    rust_toolchain_fixture: bool,
}

fn is_native_source(path: &str) -> bool {
    ["c", "cc", "cpp", "cxx", "h", "hh", "hpp", "hxx", "m", "mm"]
        .into_iter()
        .any(|ext| extension(path, ext))
}

fn select_checks(paths: &[String]) -> Selection {
    let owned: Vec<_> = paths
        .iter()
        .filter(|path| !path.starts_with("third_party/"))
        .collect();
    Selection {
        rust: owned.iter().any(|path| {
            extension(path, "rs")
                || path.ends_with("Cargo.toml")
                || matches!(
                    Path::new(path).file_name().and_then(|name| name.to_str()),
                    Some("rustfmt.toml" | ".rustfmt.toml")
                )
                || path.as_str() == "rust-toolchain.toml"
                || path.starts_with(".cargo/")
        }),
        workflows: owned.iter().any(|path| {
            extension(path, "yml")
                || extension(path, "yaml")
                || path.as_str() == ".github/workflows/actions.lock"
                || path.as_str() == "tools/ci/check_workflow_startup.ps1"
                || path.as_str() == "tools/ci/check_workflow_syntax.ps1"
        }),
        powershell: owned
            .iter()
            .filter(|path| {
                ["ps1", "psm1", "psd1"]
                    .into_iter()
                    .any(|ext| extension(path, ext))
            })
            .map(|path| (*path).clone())
            .collect(),
        markdown: owned
            .iter()
            .filter(|path| extension(path, "md") || extension(path, "markdown"))
            .map(|path| (*path).clone())
            .collect(),
        markdown_policy: owned.iter().any(|path| {
            matches!(
                Path::new(path).file_name().and_then(|name| name.to_str()),
                Some(".rumdl.toml" | ".gitignore" | ".markdownlintignore")
            )
        }),
        cache_actions: ["bonsai-tools", "ci-tool"]
            .into_iter()
            .filter(|action| {
                owned.iter().any(|path| {
                    path.as_str() == format!(".github/actions/{action}/action.yml")
                        || [
                            "tools/ci/resolve_cache_host.ps1",
                            "tools/ci/test_tools_cache_inputs.ps1",
                            "tools/ci/test_support.ps1",
                        ]
                        .contains(&path.as_str())
                })
            })
            .collect(),
        cache_closures: owned.iter().any(|path| {
            extension(path, "rs")
                || path.ends_with("Cargo.toml")
                || path.as_str() == "Cargo.lock"
                || [
                    ".github/actions/check-rust/action.yml",
                    ".github/actions/bonsai-tools/action.yml",
                    ".github/actions/ci-tool/action.yml",
                    "tools/ci/resolve_cache_host.ps1",
                    "tools/ci/test_tools_cache_inputs.ps1",
                    "tools/ci/test_support.ps1",
                ]
                .contains(&path.as_str())
        }),
        workspace_registry: owned.iter().any(|path| {
            path.ends_with("Cargo.toml")
                || path.as_str() == "Cargo.lock"
                || path.as_str() == "config/rust-packages.json"
                || path.as_str() == ".github/ci/impact.json"
                || path.as_str() == "tools/ci/src/checks/mod.rs"
                || path.as_str() == "tools/ci/src/impact.rs"
                || path.as_str() == "tools/ci/src/workspace.rs"
        }),
        native_boundary: owned.iter().any(|path| {
            is_native_source(path)
                || path.as_str() == ".gitattributes"
                || path.ends_with("/.gitattributes")
                || extension(path, "rs")
                || path.ends_with("Cargo.toml")
                || path.as_str() == "Cargo.lock"
                || path.ends_with("CMakeLists.txt")
                || path.as_str() == "tools/ci/native-boundary.runner.json"
                || path.starts_with(".github/workflows/")
                || path.starts_with("tools/hexagon/")
                || path.starts_with("tools/native-reference/")
        }),
        hexagon_locks: owned.iter().any(|path| {
            path.starts_with("tools/hexagon/")
                || path.starts_with("tools/bonsai/src/hexagon_tools")
                || path.starts_with("tools/bonsai/src/hexagon_policy")
                || path.starts_with("config/hexagon-")
                || path.as_str() == "docs/evidence/hexagon-swift-operation-ledger.json"
        }),
        release_tools: owned.iter().any(|path| {
            matches!(
                path.as_str(),
                "tools/bonsai/src/release_package.rs"
                    | "tools/bonsai/src/release_tool.rs"
                    | "tools/ci/stage_release_lane.ps1"
                    | "scripts/Build-WindowsExecutable.ps1"
            ) || path.starts_with("tools/bonsai/src/release_package/")
                || path.starts_with("tools/bonsai/src/release_tool/")
                || path.starts_with("scripts/release/")
        }),
        source_fixture: owned.iter().any(|path| {
            [
                ".github/workflows/source-checks.yml",
                "tools/ci/select_source_checks.ps1",
                "tools/ci/test_source_checks.ps1",
                "tools/ci/test_support.ps1",
            ]
            .contains(&path.as_str())
        }),
        foundation_handoff: owned.iter().any(|path| {
            [
                ".github/workflows/foundation.yml",
                ".github/workflows/release.yml",
                ".github/ci/impact.json",
                "config/rust-packages.json",
                ".github/actions/check-rust/action.yml",
                ".github/actions/planner-cache/action.yml",
                ".github/actions/use-bonsai-tools/action.yml",
                "tools/ci/maintenance_tools_package.ps1",
                "tools/ci/src/checks/mod.rs",
                "tools/ci/src/workflow_contracts.rs",
            ]
            .contains(&path.as_str())
        }),
        device_concurrency: owned.iter().any(|path| {
            [
                ".github/workflows/sandbox-qualification.yml",
                ".github/workflows/tts-evaluation.yml",
                "tools/ci/src/workflow_contracts.rs",
            ]
            .contains(&path.as_str())
        }),
        ci_bootstrap_cache: owned.iter().any(|path| {
            [
                ".github/actions/ci-tool/action.yml",
                "tools/ci/native_ci_cache.ps1",
                "tools/ci/test_native_ci_cache.ps1",
                "tools/ci/test_support.ps1",
            ]
            .contains(&path.as_str())
        }),
        rust_toolchain_fixture: owned.iter().any(|path| {
            [
                ".github/actions/rust-toolchain/action.yml",
                "tools/ci/test_rust_toolchain.ps1",
                "tools/ci/test_support.ps1",
            ]
            .contains(&path.as_str())
        }),
    }
}

#[cfg(any(windows, test))]
pub(super) fn is_exact_semver_core(version: &str) -> bool {
    let mut parts = version.split('.');
    let Some(major) = parts.next() else {
        return false;
    };
    let Some(minor) = parts.next() else {
        return false;
    };
    let Some(patch) = parts.next() else {
        return false;
    };
    parts.next().is_none()
        && [major, minor, patch]
            .into_iter()
            .all(|part| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit()))
}

#[cfg(any(windows, test))]
fn is_version_only_release_path(path: &str) -> bool {
    matches!(
        path,
        "Cargo.toml"
            | "Cargo.lock"
            | "config/prism-inference.lock.json"
            | "tools/native-reference/pins.json"
            | "tools/ci/native-boundary.runner.json"
    ) || path.ends_with("/Cargo.toml")
}

#[cfg(any(windows, test))]
pub(super) fn is_version_only_release_paths(paths: &[String]) -> bool {
    !paths.is_empty() && paths.iter().all(|path| is_version_only_release_path(path))
}

#[cfg(any(windows, test))]
pub(super) fn is_version_only_release_commit(subject: &str, paths: &[String]) -> bool {
    subject
        .strip_prefix("Prepare runner v")
        .is_some_and(is_exact_semver_core)
        && is_version_only_release_paths(paths)
}

fn extension(path: &str, expected: &str) -> bool {
    Path::new(path)
        .extension()
        .is_some_and(|actual| actual.eq_ignore_ascii_case(expected))
}

pub(super) fn canonical_path(path: PathBuf) -> Result<PathBuf> {
    let path = std::fs::canonicalize(path).map_err(|error| error.to_string())?;
    // Canonical Windows paths have a verbatim prefix. The Job boundary accepts
    // ordinary drive/UNC paths and deliberately rejects device path spellings.
    #[cfg(windows)]
    {
        let text = path.to_str().ok_or("Push sanity paths must be UTF-8.")?;
        if let Some(suffix) = text.strip_prefix("\\\\?\\UNC\\") {
            return Ok(PathBuf::from(format!("\\\\{suffix}")));
        }
        if let Some(suffix) = text.strip_prefix("\\\\?\\") {
            return Ok(PathBuf::from(suffix));
        }
    }
    Ok(path)
}

pub(super) fn run(arguments: &[OsString]) -> Result<String> {
    #[cfg(windows)]
    if arguments.len() == 2 && arguments[1] == "--power-status" {
        return Ok(windows::power_snapshot());
    }
    let mut cursor = super::ArgCursor::new(arguments, USAGE);
    cursor.skip_command()?;
    let root = canonical_path(PathBuf::from(cursor.expect_path("--root")?))?;
    let mut policy = None;
    let mut bootstrap_milliseconds = 0_u64;
    if let Some(flag) = cursor.next_flag()? {
        if flag != "--policy-root" {
            return Err(USAGE.into());
        }
        policy = Some(canonical_path(cursor.next_path()?)?);
    }
    if let Some(flag) = cursor.next_flag()? {
        if flag != "--bootstrap-milliseconds" {
            return Err(USAGE.into());
        }
        bootstrap_milliseconds = cursor.next_u64()?;
    }
    cursor.finish()?;
    let policy = policy.unwrap_or_else(|| root.clone());
    let input = String::from_utf8(crate::impact::workspace::read_bounded_stream(
        std::io::stdin(),
        65536,
        "Push blocked: ref-update input exceeds 64 KiB.",
    )?)
    .map_err(|error| error.to_string())?;
    let updates = parse_ref_updates(&input)?;
    if updates.is_empty() {
        return Ok("No outgoing source tips (deletions only).".into());
    }
    #[cfg(windows)]
    return windows::check(&root, &policy, &updates, bootstrap_milliseconds);
    #[cfg(not(windows))]
    {
        let _ = (
            root,
            policy,
            updates,
            bootstrap_milliseconds,
            select_checks(&[]),
        );
        Err(
            "Push sanity requires native Windows ARM64 and the pinned Rust/PowerShell tools."
                .into(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_sanity_routes_full_tree_markdown_on_policy_inputs() {
        for path in [
            ".rumdl.toml",
            ".gitignore",
            "docs/.gitignore",
            ".markdownlintignore",
        ] {
            assert!(select_checks(&[path.into()]).markdown_policy);
        }
        assert!(!select_checks(&["src/lib.rs".into()]).markdown_policy);
    }

    #[test]
    fn push_sanity_reads_all_ref_tips_and_skips_only_deletions() -> Result<()> {
        let first = "a".repeat(40);
        let second = "b".repeat(40);
        let zero = "0".repeat(40);
        let text = format!(
            "refs/heads/other {first} refs/heads/main {second}\nrefs/tags/v1 {second} refs/tags/v1 {zero}\n(delete) {zero} refs/heads/old {first}\n"
        );
        assert_eq!(
            parse_ref_updates(&text)?,
            vec![
                RefUpdate {
                    local_oid: first,
                    remote_ref: "refs/heads/main".into(),
                    remote_oid: second.clone()
                },
                RefUpdate {
                    local_oid: second,
                    remote_ref: "refs/tags/v1".into(),
                    remote_oid: zero
                },
            ]
        );
        for bad in [
            "refs/heads/main HEAD refs/heads/main HEAD",
            "only three fields",
        ] {
            assert!(parse_ref_updates(bad).is_err());
        }
        Ok(())
    }

    #[test]
    fn push_sanity_selects_syntax_without_style_checks_for_docs_or_vendors() {
        let paths = [
            "README.md",
            "third_party/library/invalid.rs",
            "third_party/library/ignored.md",
        ]
        .map(String::from);
        assert_eq!(
            select_checks(&paths),
            Selection {
                markdown: vec!["README.md".into()],
                ..Selection::default()
            }
        );
        let paths = [
            "scripts/file with spaces.ps1",
            "scripts/module.psd1",
            "src/audio/src/lib.rs",
        ]
        .map(String::from);
        let plan = select_checks(&paths);
        assert!(plan.rust);
        assert!(plan.cache_closures);
        assert!(plan.native_boundary);
        assert!(!plan.workflows);
        assert!(plan.markdown.is_empty());
        assert_eq!(
            plan.powershell,
            ["scripts/file with spaces.ps1", "scripts/module.psd1"]
        );
    }

    #[test]
    fn push_sanity_selects_registry_boundary_cache_closures_and_hexagon_locks() {
        let registry = select_checks(&["config/rust-packages.json".into()]);
        assert!(registry.workspace_registry);
        assert!(!registry.rust);

        let closure = select_checks(&[".github/actions/check-rust/action.yml".into()]);
        assert!(closure.workflows);
        assert!(closure.cache_closures);

        let native = select_checks(&["tools/native-reference/helper.cpp".into()]);
        assert!(native.native_boundary);
        assert!(!native.rust);

        for path in [".gitattributes", "tools/bonsai/.gitattributes"] {
            let attributes = select_checks(&[path.into()]);
            assert!(attributes.native_boundary, "{path}");
            assert!(!attributes.rust, "{path}");
        }

        let hexagon = select_checks(&["tools/hexagon/windows-queue-abi.lock.json".into()]);
        assert!(hexagon.hexagon_locks);
        assert!(hexagon.native_boundary);
    }

    #[test]
    fn push_sanity_routes_known_environment_and_source_regressions() {
        let plan = select_checks(&[".github/actions/bonsai-tools/action.yml".into()]);
        assert!(plan.workflows);
        assert_eq!(plan.cache_actions, ["bonsai-tools"]);
        assert!(!plan.source_fixture);
        let plan = select_checks(&[".github/actions/ci-tool/action.yml".into()]);
        assert_eq!(plan.cache_actions, ["ci-tool"]);
        assert!(plan.cache_closures && plan.ci_bootstrap_cache);
        let plan = select_checks(&["tools/ci/test_support.ps1".into()]);
        assert_eq!(plan.cache_actions, ["bonsai-tools", "ci-tool"]);
        assert!(plan.source_fixture && plan.ci_bootstrap_cache && plan.rust_toolchain_fixture);
        let plan = select_checks(&[".github/workflows/source-checks.yml".into()]);
        assert!(plan.workflows && plan.source_fixture);
        assert_eq!(plan.cache_actions, Vec::<&str>::new());
        assert!(select_checks(&[".github/workflows/foundation.yml".into()]).foundation_handoff);
        assert!(
            select_checks(&[".github/actions/planner-cache/action.yml".into()]).foundation_handoff
        );
        assert!(
            select_checks(&[".github/workflows/sandbox-qualification.yml".into()])
                .device_concurrency
        );
        assert!(select_checks(&[".github/workflows/tts-evaluation.yml".into()]).device_concurrency);
        assert!(
            select_checks(&[".github/actions/rust-toolchain/action.yml".into()])
                .rust_toolchain_fixture
        );
        let check_rust = select_checks(&[".github/actions/check-rust/action.yml".into()]);
        assert!(check_rust.foundation_handoff);
    }

    #[test]
    fn push_sanity_formats_changed_root_and_nested_rustfmt_configuration() {
        for path in [
            "rustfmt.toml",
            ".rustfmt.toml",
            "src/audio/rustfmt.toml",
            "src/audio/.rustfmt.toml",
        ] {
            assert!(select_checks(&[path.into()]).rust, "{path}");
        }
        for path in ["docs/settings.toml", "docs/rustfmt.toml.example"] {
            assert!(!select_checks(&[path.into()]).rust, "{path}");
        }
    }

    #[test]
    fn push_sanity_detects_version_only_release_commits_strictly() {
        let allowed = [
            "Cargo.toml",
            "Cargo.lock",
            "src/broker/Cargo.toml",
            "tools/bonsai/Cargo.toml",
            "tools/ci/Cargo.toml",
            "config/prism-inference.lock.json",
            "tools/native-reference/pins.json",
            "tools/ci/native-boundary.runner.json",
        ]
        .map(String::from);
        assert!(is_version_only_release_commit(
            "Prepare runner v0.3.30",
            &allowed
        ));
        assert!(!is_version_only_release_commit(
            "Prepare runner v0.3.30",
            &[]
        ));
        for non_release_subject in [
            "Prepare runner v",
            "Prepare runner v0.3",
            "Prepare runner v0.3.30.1",
            "Prepare runner v1.0.0-rc.1",
            "Prepare runner v0.3.30 extra",
            "Prepare runner v0.3.30 ",
            "Prepare prism v0.3.30",
            "Fix Prepare runner v0.3.30",
            "Revert \"Prepare runner v0.3.30\"",
            "",
        ] {
            assert!(
                !is_version_only_release_commit(non_release_subject, &allowed),
                "{non_release_subject}"
            );
        }
        for extra_path in [
            "src/broker/src/lib.rs",
            "tools/bonsai/src/release_package.rs",
            "scripts/release/Invoke-CoordinatedRelease.ps1",
            "Cargo.toml.bak",
            "fooCargo.toml",
            "docs/README.md",
            "Cargo.lock.md",
        ] {
            let mut mixed = allowed.to_vec();
            mixed.push(extra_path.into());
            assert!(
                !is_version_only_release_commit("Prepare runner v0.3.30", &mixed),
                "{extra_path}"
            );
        }
    }
}
