//! Source identities for hosted compiler snapshots. Cached outputs supply no verdict.

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::path::Path;

use bonsai_native_hash::{Hasher, hash_reader};

use crate::Result;
use crate::impact::{self, Config, workspace::Workspace};

const CARGO_INPUTS: &[&str] = &[
    "Cargo.lock",
    "**/Cargo.toml",
    "rust-toolchain.toml",
    ".cargo/**",
    "rustfmt.toml",
    "clippy.toml",
];

pub(super) fn read_policy(root: &Path, workspace: &Workspace) -> Result<Config> {
    let config: Config = serde_json::from_slice(
        &fs::read(root.join(".github/ci/impact.json")).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    impact::validate(&config, workspace)?;
    Ok(config)
}

pub(super) fn identity(
    root: &Path,
    workspace: &Workspace,
    config: &Config,
    owned: &[String],
) -> Result<(String, String)> {
    let raw = super::super::planning::git(root, &["ls-files", "--full-name", "-z", "--"])?;
    let paths = std::str::from_utf8(&raw).map_err(|error| error.to_string())?;
    let paths: BTreeSet<_> = paths.split_terminator('\0').collect();
    let (cargo, sources) = select_paths(workspace, config, owned, &paths)?;
    let mut buffer = vec![0; 65536];
    Ok((
        hash_paths(root, cargo, &mut buffer)?,
        hash_paths(root, sources, &mut buffer)?,
    ))
}

fn select_paths<'a>(
    workspace: &Workspace,
    config: &Config,
    owned: &[String],
    paths: &BTreeSet<&'a str>,
) -> Result<(Vec<&'a str>, Vec<&'a str>)> {
    let packages = workspace.dependency_closure(owned)?;
    let directories: Vec<_> = packages
        .iter()
        .map(|name| &workspace.packages[*name].directory)
        .collect();
    let mut extra: Vec<_> = config
        .cache_shared_inputs
        .iter()
        .map(String::as_str)
        .collect();
    for name in packages {
        for patterns in [&config.package_inputs, &config.cache_package_inputs] {
            if let Some(paths) = patterns.get(name) {
                extra.extend(paths.iter().map(String::as_str));
            }
        }
    }
    let (mut cargo, mut sources) = (Vec::new(), Vec::new());
    for &path in paths {
        if CARGO_INPUTS
            .iter()
            .any(|pattern| impact::matches(path, pattern))
        {
            cargo.push(path);
        } else if directories.iter().any(|directory| {
            *directory == "."
                || path
                    .strip_prefix(directory.as_str())
                    .is_some_and(|tail| tail.starts_with('/'))
        }) || extra.iter().any(|pattern| impact::matches(path, pattern))
        {
            sources.push(path);
        }
    }
    Ok((cargo, sources))
}

fn hash_paths(root: &Path, paths: Vec<&str>, buffer: &mut [u8]) -> Result<String> {
    let mut hasher = Hasher::new().map_err(|error| error.to_string())?;
    for path in paths {
        if !impact::workspace::validate_repo_relative_path(path) {
            return Err(format!("Invalid compiler cache input path: {path:?}"));
        }
        let source = root.join(path);
        let metadata = source
            .symlink_metadata()
            .map_err(|error| format!("{path}: {error}"))?;
        if !metadata.is_file() || impact::workspace::is_link(&metadata) {
            return Err(format!(
                "Compiler cache input must be a regular file: {path}."
            ));
        }
        let mut file = File::open(source).map_err(|error| format!("{path}: {error}"))?;
        let digest = hash_reader(&mut file, metadata.len(), buffer, &mut || Ok(()))
            .map_err(|error| format!("{path}: {error}"))?;
        hasher
            .update(path.as_bytes())
            .map_err(|error| error.to_string())?;
        hasher.update(&[0]).map_err(|error| error.to_string())?;
        hasher.update(&digest).map_err(|error| error.to_string())?;
    }
    hasher
        .finish()
        .map(const_hex::encode)
        .map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lane_cache_covers_local_dependencies_and_declared_external_inputs() -> Result<()> {
        let root = crate::command::test_workspace_root();
        let canonical = root.canonicalize().map_err(|error| error.to_string())?;
        let workspace = impact::workspace::read(&canonical)?;
        let config: Config = serde_json::from_slice(
            &fs::read(root.join(".github/ci/impact.json")).map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        let paths = [
            ".cargo/config.toml",
            "Cargo.toml",
            "Cargo.lock",
            "LICENSE",
            "NOTICE",
            "config/prism-inference.lock.json",
            "src/audio/src/lib.rs",
            "src/broker/tests/fixtures/swift-control-tokens.json",
            "src/chat-ui/assets/bonsai.ico",
            "src/speech-asr/model.lock.json",
            "tools/native-reference/reference_numerics.rs",
            "src/markdown/src/lib.rs",
            "src/markdown-wire/src/lib.rs",
            "src/windows-process/src/lib.rs",
        ]
        .into_iter()
        .collect();
        for lane in [
            &["bonsai-chat"][..],
            &["bonsai-broker", "bonsai-markdown", "bonsai-speech-service"],
            &["bonsai-speech-asr"],
            &["bonsai-speech-tts"],
            &["bonsai-tools"],
            &["bonsai-ci", "bonsai-audio"],
        ] {
            let owned = lane.iter().map(|&name| name.to_owned()).collect::<Vec<_>>();
            let (cargo, sources) = select_paths(&workspace, &config, &owned, &paths)?;
            assert_eq!(cargo, [".cargo/config.toml", "Cargo.lock", "Cargo.toml"]);
            assert!(sources.contains(&"src/audio/src/lib.rs"), "{lane:?}");
            assert!(
                sources.contains(&"src/windows-process/src/lib.rs"),
                "{lane:?}"
            );
            assert!(
                sources.contains(&"config/prism-inference.lock.json"),
                "{lane:?}"
            );
            if lane.contains(&"bonsai-chat") || lane.contains(&"bonsai-markdown") {
                assert!(
                    sources.contains(&"src/markdown-wire/src/lib.rs"),
                    "{lane:?}"
                );
            }
            if lane == ["bonsai-tools"] {
                for path in [
                    "tools/native-reference/reference_numerics.rs",
                    "src/broker/tests/fixtures/swift-control-tokens.json",
                    "src/chat-ui/assets/bonsai.ico",
                    "src/speech-asr/model.lock.json",
                    "LICENSE",
                    "NOTICE",
                ] {
                    assert!(sources.contains(&path), "{path}");
                }
                assert!(!sources.contains(&"src/markdown/src/lib.rs"));
            }
        }
        Ok(())
    }

    #[test]
    fn lane_cache_hashes_paths_and_actual_file_bytes() -> Result<()> {
        let root = impact::workspace::ScratchDir::new("bonsai-lane-cache")?;
        let mut buffer = [0; 4096];
        let write = |name: &str, bytes: &[u8]| {
            fs::write(root.join(name), bytes).map_err(|error| error.to_string())
        };
        write("first", b"same")?;
        write("second", b"same")?;
        let initial = hash_paths(&root, vec!["first"], &mut buffer)?;
        assert_eq!(hash_paths(&root, vec!["first"], &mut buffer)?, initial);
        assert_ne!(hash_paths(&root, vec!["second"], &mut buffer)?, initial);
        write("first", b"next")?;
        assert_ne!(hash_paths(&root, vec!["first"], &mut buffer)?, initial);
        assert!(hash_paths(&root, vec!["missing"], &mut buffer).is_err());
        assert!(hash_paths(&root, vec!["../first"], &mut buffer).is_err());
        Ok(())
    }
}
