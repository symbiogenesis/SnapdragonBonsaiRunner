//! Contributor source executable builds after a native compiler bootstrap.

use super::{
    Path, PathBuf, Result, ThirdPartyNotices, Value, cleanup, completed, fs, json, native, require,
    resolve, version,
};
use crate::trial_linker::TrialLinker;
use bonsai_artifacts::{ArtifactError, VerifiedFile};
use serde::Deserialize;
use std::{collections::BTreeMap, fmt::Write as _};

#[derive(Deserialize)]
struct Workspace {
    workspace: WorkspaceTable,
}
#[derive(Deserialize)]
struct WorkspaceTable {
    package: PackageTable,
}
#[derive(Deserialize)]
struct PackageTable {
    version: String,
}

struct Plan {
    repository: PathBuf,
    data: PathBuf,
    target: PathBuf,
    shared_target: Option<PathBuf>,
    output: PathBuf,
    version: String,
    channel: String,
    revision: String,
    linker: Option<TrialLinker>,
}

fn plan(
    repository: &Path,
    data: &Path,
    target: Option<&Path>,
    output: Option<&Path>,
    revision: &str,
    linker: Option<TrialLinker>,
) -> Result<Plan> {
    let repository = resolve(repository, true, false)?;
    let data = resolve(data, true, true)?;
    let manifest = String::from_utf8(crate::release_tool::bytes(
        &repository.join("Cargo.toml"),
        2_097_152,
    )?)
    .map_err(|error| error.to_string())?;
    let workspace: Workspace = toml::from_str(&manifest).map_err(|error| error.to_string())?;
    let version = version(
        &format!("v{}", workspace.workspace.package.version),
        revision,
    )?;
    let channel = crate::source_build::channel(&repository)?;
    let default_output = if linker.is_some() {
        "SnapdragonBonsaiRunner-bald-trial.exe"
    } else {
        "SnapdragonBonsaiRunner.exe"
    };
    let output = resolve(
        &output.map_or_else(
            || data.join("build/distribution").join(default_output),
            Path::to_owned,
        ),
        false,
        true,
    )?;
    require(
        output
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("exe"))
            && !output.exists(),
        "Bundle output must be a new .exe path.",
    )?;
    let shared_target = target.map(|path| resolve(path, true, true)).transpose()?;
    let target = shared_target
        .clone()
        .unwrap_or_else(|| data.join("build/maintenance"));
    let target = if let Some(linker) = &linker {
        linker.target_directory(&target)
    } else {
        target
    };
    Ok(Plan {
        repository,
        data,
        target,
        shared_target,
        output,
        version,
        channel,
        revision: revision.into(),
        linker,
    })
}
fn invoke(
    executable: &str,
    arguments: &Value,
    seconds: u64,
    build: bool,
    environment: &Value,
) -> Result<String> {
    let result = crate::release_tool::run(
        &json!({"operation":"invoke","filePath":executable,"arguments":arguments,"timeoutSeconds":seconds,"buildCommand":build,"environment":environment}),
    )?;
    Ok(result["stdout"]
        .as_str()
        .ok_or("Missing native command output.")?
        .into())
}
fn invoke_maintenance_command(command: &str, request: &Value) -> Result<Value> {
    let executable = std::env::current_exe().map_err(|error| error.to_string())?;
    let stdout = invoke(
        executable.to_str().ok_or("Non-Unicode maintenance path.")?,
        &json!([
            command,
            "--json",
            serde_json::to_string(request).map_err(|error| error.to_string())?
        ]),
        600,
        true,
        &json!({}),
    )?;
    serde_json::from_str(&stdout).map_err(|error| error.to_string())
}
fn execute(operation: &str, request: Value) -> Result<Value> {
    match operation {
        "launcher" => {
            invoke(
                "cargo.exe",
                &request["arguments"],
                600,
                true,
                &request["environment"],
            )?;
            Ok(Value::Null)
        }
        "chat" => invoke_maintenance_command("source-build", &request),
        "speech" => invoke_maintenance_command("speech-build", &request),
        "notices" => notices(
            &PathBuf::from(
                request["repositoryRoot"]
                    .as_str()
                    .ok_or("Missing source root.")?,
            ),
            &PathBuf::from(
                request["outputPath"]
                    .as_str()
                    .ok_or("Missing notice output.")?,
            ),
        ),
        "package" => crate::chat_package::run(request),
        "bundle" => crate::chat_package::bundle::run(request),
        _ => Err("Unknown executable build stage.".into()),
    }
}

fn build_with(
    plan: &Plan,
    third_party_notices: Option<&ThirdPartyNotices>,
    get_environment: impl Fn(&str) -> Option<String>,
    mut execute: impl FnMut(&str, Value) -> Result<Value>,
) -> Result<Value> {
    let verified_notices = third_party_notices.map(verify_notices).transpose()?;
    let stage = std::env::temp_dir().join(format!(
        "Bonsai-Executable-{}",
        crate::startup_process::unique()
    ));
    fs::create_dir(&stage).map_err(|error| error.to_string())?;
    let mut stage_guard = crate::fs_guard::TempDirGuard::new(stage.clone());
    let result = (|| {
        fs::create_dir_all(
            plan.output
                .parent()
                .ok_or("Missing bundle output parent.")?,
        )
        .map_err(|error| error.to_string())?;
        let config = plan.repository.join(crate::source_build::CARGO_CONFIG);
        let environment = crate::source_build::portable_build_environment_with_linker(
            &config,
            |name| plan.linker.as_ref().and_then(|_| get_environment(name)),
            plan.linker.as_ref(),
            &plan.target,
        )?;
        let arguments = json!([
            format!("+{}", plan.channel),
            "build",
            "--locked",
            "--release",
            "--config",
            config,
            "--manifest-path",
            plan.repository.join("Cargo.toml"),
            "--package",
            "bonsai-tools",
            "--no-default-features",
            "--bin",
            "bonsai-launcher",
            "--target",
            "aarch64-pc-windows-msvc",
            "--target-dir",
            plan.target
        ]);
        execute(
            "launcher",
            json!({"arguments":arguments,"environment":environment}),
        )?;
        let launcher = resolve(
            &plan
                .target
                .join("aarch64-pc-windows-msvc/release/bonsai-launcher.exe"),
            false,
            false,
        )?;
        let chat = execute(
            "chat",
            json!({"operation":"chat","repositoryRoot":plan.repository,"workingDirectory":stage,"dataDirectory":plan.data,"packages":["bonsai-chat","bonsai-broker"],"targetDirectory":plan.shared_target}),
        )?;
        let speech = execute(
            "speech",
            json!({"operation":"build","repositoryRoot":plan.repository,"workingDirectory":stage,"dataDirectory":plan.data,"model":"All","targetDirectory":plan.shared_target}),
        )?;
        let notices = if let Some(verified) = &verified_notices {
            verified.path().to_owned()
        } else {
            let notices = stage.join("THIRD-PARTY-NOTICES.txt");
            execute(
                "notices",
                json!({"repositoryRoot":plan.repository,"outputPath":notices}),
            )?;
            notices
        };
        let package = stage.join("package");
        let receipt = execute(
            "package",
            json!({"operation":"create","outputDirectory":package,"version":plan.version,"sourceRevision":plan.revision,"chatPath":chat["ChatPath"],"brokerPath":chat["BrokerPath"],"asrPath":speech["AsrPath"],"ttsPath":speech["TtsPath"],"toolPath":launcher,"thirdPartyNoticePath":notices}),
        )?;
        if let Some(notices) = third_party_notices {
            require(
                receipt["Manifest"]["files"]
                    .as_array()
                    .is_some_and(|files| {
                        files.iter().any(|file| {
                            file["name"] == "THIRD-PARTY-NOTICES.txt"
                                && file["bytes"] == notices.bytes
                                && file["sha256"] == notices.sha256
                        })
                    }),
                "The packaged third-party notices differ from the verified input.",
            )?;
        }
        let mut bundle = execute(
            "bundle",
            json!({"operation":"create","packageDirectory":package,"manifestSha256":receipt["ManifestSha256"],"outputPath":plan.output}),
        )?;
        if let Some(notices) = third_party_notices {
            bundle["ThirdPartyNoticesSha256"] = json!(notices.sha256);
        }
        if let Some(linker) = &plan.linker {
            // Hosted publication consumes its own five lane receipts. This
            // contributor build reports trial provenance without minting them.
            bundle["TrialLinkerSha256"] = json!(linker.sha256());
            bundle["ReleaseQualified"] = json!(false);
        }
        Ok(bundle)
    })();
    stage_guard.disarm();
    completed(result, cleanup(&stage))
}

fn verify_notices(input: &ThirdPartyNotices) -> Result<VerifiedFile> {
    require(
        (1024..=16 * 1024 * 1024).contains(&input.bytes),
        "Precollected third-party notices exceed the portable package size bounds.",
    )?;
    VerifiedFile::verify_with(&input.path, input.bytes, &input.sha256, || {
        crate::startup_cancel::checkpoint().map_err(|_| ArtifactError::Cancelled)
    })
    .map_err(|error| format!("Invalid precollected third-party notices: {error}"))
}

pub(super) fn build(
    repository: &Path,
    data: &Path,
    target: Option<&Path>,
    output: Option<&Path>,
    third_party_notices: Option<&ThirdPartyNotices>,
) -> Result<Value> {
    native()?;
    let linker = TrialLinker::from_environment()?;
    resolve(repository, true, false)?;
    let revision = invoke(
        "git.exe",
        &json!(["-C", repository, "rev-parse", "HEAD"]),
        180,
        false,
        &json!({}),
    )?;
    build_with(
        &plan(repository, data, target, output, revision.trim(), linker)?,
        third_party_notices,
        |name| std::env::var_os(name).map(|value| value.to_string_lossy().into_owned()),
        execute,
    )
}

fn github(arguments: &Value) -> Result<Value> {
    serde_json::from_str(&invoke("gh.exe", arguments, 180, false, &json!({}))?)
        .map_err(|error| error.to_string())
}
fn upstream<'a>(
    section: &Value,
    cache: &'a mut BTreeMap<String, String>,
    mut github: impl FnMut(&Value) -> Result<Value>,
) -> Result<&'a str> {
    let identity = crate::release_tool::run(
        &json!({"operation":"notice-provenance","directory":section["directory"],"repository":section["repository"],"source":section["source"],"packageName":section["packageName"],"packageVersion":section["packageVersion"]}),
    )?;
    let upstream = identity["upstream"]
        .as_str()
        .ok_or("Missing notice upstream.")?;
    let revision = identity["revision"]
        .as_str()
        .ok_or("Missing notice revision.")?;
    let key = format!("{upstream}@{revision}");
    // Polonius lends from `cache` on a hit while a miss ends the borrow to insert.
    if let Some(cached) = cache.get(&key) {
        return Ok(cached.as_str());
    }
    let tree = github(&json!([
        "api",
        format!("repos/{upstream}/git/trees/{revision}")
    ]))?;
    let files = crate::release_tool::run(&json!({"operation":"notice-tree","response":tree}))?;
    let mut result = String::new();
    if identity["recordedRevision"] != revision {
        writeln!(result,"Archive source commit: {}. Shared license material: reviewed 0.37.0 release commit {revision}.",identity["recordedRevision"].as_str().ok_or("Missing archive revision.")?).map_err(|error|error.to_string())?;
    }
    for file in files.as_array().ok_or("Missing selected notice files.")? {
        let sha = file["sha"].as_str().ok_or("Missing notice blob.")?;
        let blob = github(&json!(["api", format!("repos/{upstream}/git/blobs/{sha}")]))?;
        let notice = crate::release_tool::run(
            &json!({"operation":"notice-blob","response":blob,"file":file}),
        )?;
        writeln!(
            result,
            "\n--- https://github.com/{upstream}/blob/{revision}/{} sha256={} ---\n{}\n",
            file["path"].as_str().ok_or("Missing notice path.")?,
            notice["sha256"].as_str().ok_or("Missing notice digest.")?,
            notice["text"].as_str().ok_or("Missing notice text.")?
        )
        .map_err(|error| error.to_string())?;
    }
    Ok(cache.entry(key).or_insert(result).as_str())
}
pub(super) fn notices(repository: &Path, output: &Path) -> Result<Value> {
    let repository = resolve(repository, true, false)?;
    resolve(output, false, true)?;
    let channel = crate::source_build::channel(&repository)?;
    let metadata: Value = serde_json::from_str(&invoke(
        "cargo.exe",
        &json!([
            format!("+{channel}"),
            "metadata",
            "--locked",
            "--format-version",
            "1",
            "--filter-platform",
            "aarch64-pc-windows-msvc",
            "--manifest-path",
            repository.join("Cargo.toml")
        ]),
        180,
        true,
        &json!({}),
    )?)
    .map_err(|error| error.to_string())?;
    let sections = crate::release_tool::run(
        &json!({"operation":"notice-sources","metadata":metadata,"repositoryRoot":repository}),
    )?;
    let mut text = String::from(
        "Snapdragon Bonsai Runner - third-party copyright and license material\nGenerated from the locked Windows ARM64 dependency sources. Includes build/development dependencies conservatively; inclusion does not imply runtime use.\nUbuntu Light font: Copyright 2011 Canonical Ltd.\n",
    );
    let mut cache = BTreeMap::new();
    for section in sections.as_array().ok_or("Missing notice sections.")? {
        writeln!(
            text,
            "\n===== {} =====\n",
            section["label"].as_str().ok_or("Missing notice label.")?
        )
        .map_err(|error| error.to_string())?;
        let content = if section["upstreamRequired"] == true {
            upstream(section, &mut cache, github)?
        } else {
            section["text"].as_str().ok_or("Missing notice text.")?
        };
        text.push_str(content);
        text.push('\n');
    }
    fs::write(output, text).map_err(|error| error.to_string())?;
    Ok(json!({"NoticePath":output}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    use sha2::{Digest as _, Sha256};

    #[test]
    fn upstream_notices_bind_exact_endpoints_bytes_rendering_and_cache() -> Result<()> {
        const COMMIT: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        const BLOB: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        const EGUI_ARCHIVE: &str = "7c0b40402271e8d40cda69f87cf3c2617c2e4382";
        const EGUI_REVIEWED: &str = "841a328ba2dd8f6996beb7189ebb7fc00e668a2a";
        const NOTICE: &str =
            "Copyright Example contributors\nPermission is hereby granted. Unicode-β";

        let root = std::env::temp_dir().join(format!(
            "Bonsai-NoticeFixture-{}",
            crate::startup_process::unique()
        ));
        fs::create_dir(&root).map_err(|error| error.to_string())?;
        let _guard = crate::fs_guard::TempDirGuard::new(root.clone());
        let record = root.join(".cargo_vcs_info.json");
        let write_provenance = |revision: &str| {
            fs::write(&record, json!({"git": {"sha1": revision}}).to_string())
                .map_err(|error| error.to_string())
        };
        write_provenance(COMMIT)?;
        let tree = json!({"tree": [
            {"path": "LICENSE-MIT", "type": "blob", "mode": "100644", "sha": BLOB, "size": NOTICE.len()}
        ]});
        let blob = json!({
            "sha": BLOB, "encoding": "base64", "size": NOTICE.len(), "content": STANDARD.encode(NOTICE)
        });
        let digest = const_hex::encode(Sha256::digest(NOTICE));
        let example_tree = json!(["api", format!("repos/example/library/git/trees/{COMMIT}")]);
        let example_blob = json!(["api", format!("repos/example/library/git/blobs/{BLOB}")]);
        let egui_tree = json!(["api", format!("repos/emilk/egui/git/trees/{EGUI_REVIEWED}")]);
        let egui_archive_tree =
            json!(["api", format!("repos/emilk/egui/git/trees/{EGUI_ARCHIVE}")]);
        let egui_blob = json!(["api", format!("repos/emilk/egui/git/blobs/{BLOB}")]);
        let mut calls = Vec::new();
        let mut fetch = |arguments: &Value| {
            calls.push(arguments.clone());
            if [&example_tree, &egui_tree, &egui_archive_tree].contains(&arguments) {
                Ok(tree.clone())
            } else if [&example_blob, &egui_blob].contains(&arguments) {
                Ok(blob.clone())
            } else {
                Err(format!("Unexpected upstream notice request: {arguments}"))
            }
        };
        let mut cache = BTreeMap::new();
        let mut section =
            json!({"directory": root, "repository": "https://github.com/example/library"});
        let expected = format!(
            "\n--- https://github.com/example/library/blob/{COMMIT}/LICENSE-MIT sha256={digest} ---\n{NOTICE}\n\n"
        );
        assert_eq!(upstream(&section, &mut cache, &mut fetch)?, expected);
        section["repository"] = json!("https://github.com/example/library.git");
        assert_eq!(upstream(&section, &mut cache, &mut fetch)?, expected);
        section["repository"] = json!("https://untrusted.example/library");
        assert_eq!(
            upstream(&section, &mut cache, &mut fetch).err().as_deref(),
            Some("Missing notices require reviewed GitHub repository provenance.")
        );
        section["repository"] = json!("https://github.com/example/library");
        let mut changed_blob = blob.clone();
        changed_blob["sha"] = json!("c".repeat(40));
        let mut fresh = BTreeMap::new();
        let rejected = upstream(&section, &mut fresh, |arguments| {
            if *arguments == example_tree {
                Ok(tree.clone())
            } else if *arguments == example_blob {
                Ok(changed_blob.clone())
            } else {
                Err(format!("Unexpected upstream notice request: {arguments}"))
            }
        });
        assert_eq!(
            rejected.err().as_deref(),
            Some("Upstream notice identity changed.")
        );
        assert!(fresh.is_empty());

        write_provenance(EGUI_ARCHIVE)?;
        section = json!({
            "directory": root, "repository": "https://github.com/emilk/egui/tree/main/crates/egui-wgpu",
            "packageName": "egui-wgpu", "packageVersion": "0.37.0"
        });
        let expected = format!(
            "Archive source commit: {EGUI_ARCHIVE}. Shared license material: reviewed 0.37.0 release commit {EGUI_REVIEWED}.\n\n--- https://github.com/emilk/egui/blob/{EGUI_REVIEWED}/LICENSE-MIT sha256={digest} ---\n{NOTICE}\n\n"
        );
        assert_eq!(upstream(&section, &mut cache, &mut fetch)?, expected);
        section["packageVersion"] = json!("0.36.0");
        let ordinary = format!(
            "\n--- https://github.com/emilk/egui/blob/{EGUI_ARCHIVE}/LICENSE-MIT sha256={digest} ---\n{NOTICE}\n\n"
        );
        assert_eq!(upstream(&section, &mut cache, &mut fetch)?, ordinary);
        section["packageVersion"] = json!("0.37.0");
        section["packageName"] = json!("unreviewed");
        assert_eq!(upstream(&section, &mut cache, &mut fetch)?, ordinary);
        assert_eq!(
            calls,
            [
                example_tree,
                example_blob,
                egui_tree,
                egui_blob.clone(),
                egui_archive_tree,
                egui_blob
            ]
        );
        Ok(())
    }

    #[test]
    fn source_build_preserves_cache_selection_and_marks_bald_trial_bundle() -> Result<()> {
        for mode in ["default", "environment", "explicit", "trial", "notices"] {
            if matches!(mode, "trial" | "notices") && !cfg!(all(windows, target_arch = "aarch64")) {
                continue;
            }
            let root = std::env::temp_dir().join(format!(
                "Bonsai-ExecutableFixture-{}",
                crate::startup_process::unique()
            ));
            fs::create_dir(&root).map_err(|error| error.to_string())?;
            let result = (|| {
                fs::write(
                    root.join("Cargo.toml"),
                    "[workspace.package]\nversion=\"0.2.2\"\n",
                )
                .and_then(|()| fs::write(root.join("Cargo.lock"), "version = 4\n"))
                .and_then(|()| {
                    fs::write(
                        root.join("rust-toolchain.toml"),
                        "[toolchain]\nchannel = \"nightly-2026-11-29\"\n",
                    )
                })
                .and_then(|()| fs::create_dir(root.join(".cargo")))
                .and_then(|()| {
                    fs::write(
                        root.join(crate::source_build::CARGO_CONFIG),
                        include_str!("../../../../.cargo/config.toml"),
                    )
                })
                .map_err(|error| error.to_string())?;
                let data = root.join(mode);
                let selected = (mode != "default").then(|| root.join(format!("{mode} cache")));
                let linker = if mode == "trial" {
                    // Inert header admitted by the same machine and digest checks
                    // as a real linker. The intercepted Cargo stage never runs it.
                    let mut image = [0; 512];
                    image[..2].copy_from_slice(b"MZ");
                    image[60..64].copy_from_slice(&128_u32.to_le_bytes());
                    image[128..132].copy_from_slice(b"PE\0\0");
                    image[132..134].copy_from_slice(&0xaa64_u16.to_le_bytes());
                    let path = root.join("bald-pe.exe");
                    fs::write(&path, image).map_err(|error| error.to_string())?;
                    Some(TrialLinker::verify(
                        path.into_os_string(),
                        crate::identity::sha256(&image).into(),
                    )?)
                } else {
                    None
                };
                let plan = plan(
                    &root,
                    &data,
                    selected.as_deref(),
                    None,
                    &"a".repeat(40),
                    linker,
                )?;
                require(
                    plan.version == "0.2.2",
                    "Workspace version was replaced by helper version.",
                )?;
                let output_name = if mode == "trial" {
                    "SnapdragonBonsaiRunner-bald-trial.exe"
                } else {
                    "SnapdragonBonsaiRunner.exe"
                };
                require(
                    plan.output == data.join("build/distribution").join(output_name),
                    "Source build output name differs.",
                )?;
                let precollected = if mode == "notices" {
                    let path = root.join("reviewed-notices.txt");
                    let content = b"Reviewed notice material.\n".repeat(100);
                    fs::write(&path, &content).map_err(|error| error.to_string())?;
                    let invalid = ThirdPartyNotices {
                        path,
                        bytes: u64::try_from(content.len()).map_err(|error| error.to_string())?,
                        sha256: "0".repeat(64),
                    };
                    let mut started_build = false;
                    let rejected = build_with(
                        &plan,
                        Some(&invalid),
                        |_| None,
                        |_, _| {
                            started_build = true;
                            Err("Invalid notices must fail before starting a build stage.".into())
                        },
                    );
                    assert!(rejected.is_err() && !started_build);
                    Some(ThirdPartyNotices {
                        sha256: crate::identity::sha256(&content),
                        ..invalid
                    })
                } else {
                    None
                };
                let mut calls = Vec::new();
                let bundle = build_with(
                    &plan,
                    precollected.as_ref(),
                    |_| None,
                    |operation, request| {
                        calls.push((operation.to_owned(), request));
                        match operation {
                            "launcher" => {
                                let launcher = plan
                                    .target
                                    .join("aarch64-pc-windows-msvc/release/bonsai-launcher.exe");
                                fs::create_dir_all(
                                    launcher.parent().ok_or("Missing fixture parent.")?,
                                )
                                .and_then(|()| fs::write(launcher, b"inert launcher"))
                                .map_err(|error| error.to_string())?;
                                Ok(Value::Null)
                            }
                            "chat" => Ok(json!({"ChatPath":"chat","BrokerPath":"broker"})),
                            "speech" => Ok(json!({"AsrPath":"asr","TtsPath":"tts"})),
                            "notices" => Ok(Value::Null),
                            "package" => {
                                let files = if let Some(notices) = &precollected {
                                    assert_eq!(
                                        calls.last().ok_or("Missing package call.")?.1["thirdPartyNoticePath"],
                                        json!(notices.path),
                                    );
                                    assert!(
                                        fs::OpenOptions::new()
                                            .write(true)
                                            .open(&notices.path)
                                            .is_err()
                                    );
                                    vec![
                                        json!({"name":"THIRD-PARTY-NOTICES.txt","bytes":notices.bytes,"sha256":notices.sha256}),
                                    ]
                                } else {
                                    vec![]
                                };
                                Ok(
                                    json!({"ManifestSha256":"b".repeat(64),"Manifest":{"files":files}}),
                                )
                            }
                            "bundle" => {
                                fs::write(&plan.output, b"inert bundle")
                                    .map_err(|error| error.to_string())?;
                                Ok(json!({"ExecutablePath":plan.output}))
                            }
                            _ => Err("Unexpected fixture stage.".into()),
                        }
                    },
                )?;
                let expected_stages: &[_] = if precollected.is_some() {
                    &["launcher", "chat", "speech", "package", "bundle"]
                } else {
                    &["launcher", "chat", "speech", "notices", "package", "bundle"]
                };
                require(
                    calls
                        .iter()
                        .map(|(name, _)| name.as_str())
                        .collect::<Vec<_>>()
                        == expected_stages,
                    "Build duplicated or skipped preparation.",
                )?;
                assert_eq!(
                    bundle
                        .get("ThirdPartyNoticesSha256")
                        .and_then(Value::as_str),
                    precollected.as_ref().map(|notices| notices.sha256.as_str()),
                );
                let package = calls
                    .iter()
                    .find(|(name, _)| name == "package")
                    .ok_or("Missing package call.")?;
                let expected = selected
                    .clone()
                    .unwrap_or_else(|| data.join("build/maintenance"));
                let launcher = &calls[0].1;
                let expected = if let Some(linker) = &plan.linker {
                    require(
                        bundle["TrialLinkerSha256"] == linker.sha256()
                            && bundle["ReleaseQualified"] == false,
                        "Trial bundle receipt must identify the candidate and its status.",
                    )?;
                    let partition = linker.target_directory(&expected);
                    require(
                        launcher["environment"]["CARGO_BUILD_BUILD_DIR"] == json!(partition),
                        "Trial launcher build artifacts must use the candidate cache.",
                    )?;
                    partition
                } else {
                    require(
                        bundle.get("TrialLinkerSha256").is_none()
                            && bundle.get("ReleaseQualified").is_none()
                            && launcher["environment"]
                                .get("CARGO_BUILD_BUILD_DIR")
                                .is_none(),
                        "Default bundle receipt or compiler cache changed.",
                    )?;
                    expected
                };
                require(plan.target == expected, "Target cache selection changed.")?;
                for index in [1, 2] {
                    require(
                        calls[index].1["targetDirectory"] == json!(selected),
                        "Shared cache override was not forwarded.",
                    )?;
                }
                let arguments = launcher["arguments"]
                    .as_array()
                    .ok_or("Missing launcher arguments.")?;
                let config = json!(root.join(crate::source_build::CARGO_CONFIG));
                require(
                    arguments
                        .array_windows::<2>()
                        .any(|pair| pair[0] == "--config" && pair[1] == config)
                        && arguments.iter().any(|arg| arg == "--no-default-features")
                        && arguments.array_windows::<2>().any(|pair| {
                            pair[0] == "--target" && pair[1] == "aarch64-pc-windows-msvc"
                        })
                        && arguments
                            .array_windows::<2>()
                            .any(|pair| pair[0] == "--target-dir" && pair[1] == json!(expected))
                        && launcher["environment"]["CARGO_ENCODED_RUSTFLAGS"]
                            .as_str()
                            .is_some_and(|flags| {
                                flags.contains("target-feature=+crt-static")
                                    && flags.contains("threads=")
                                    && if let Some(linker) = &plan.linker {
                                        flags.contains(linker.path().to_string_lossy().as_ref())
                                            && !flags.contains("linker=rust-lld")
                                            && flags.contains("link-arg=--no-fork")
                                    } else {
                                        flags.contains("linker=rust-lld")
                                            && !flags.contains("link-arg=--no-fork")
                                    }
                            })
                        && launcher["environment"]["CARGO_BUILD_FINGERPRINT"] == "content"
                        && package.1["version"] == "0.2.2"
                        && plan.output.is_file(),
                    "Source build CRT/version/output changed.",
                )
            })();
            completed(result, cleanup(&root))?;
        }
        Ok(())
    }
}
