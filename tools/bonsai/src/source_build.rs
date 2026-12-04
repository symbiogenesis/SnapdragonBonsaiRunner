//! Source-build entry points and unchanged-build reuse for native startup.

use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

use bonsai_artifacts::validate_external_path;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{startup_cache as cache, startup_process, trial_linker::TrialLinker};

mod bootstrap;

pub(crate) const CARGO_CONFIG: &str = ".cargo/config.toml";
const ARM64_TARGET: &str = "aarch64-pc-windows-msvc";

#[derive(Clone)]
pub(crate) struct BuildSpec {
    pub(crate) repository_root: PathBuf,
    pub(crate) working_directory: PathBuf,
    pub(crate) target_directory: PathBuf,
    pub(crate) packages: Vec<String>,
    pub(crate) channel: String,
    pub(crate) target: Option<String>,
    pub(crate) identity: String,
    pub(crate) force: bool,
}

impl BuildSpec {
    fn for_linker(mut self, linker: Option<&TrialLinker>) -> crate::Result<Self> {
        if let Some(linker) = linker {
            if self.target.as_deref() != Some(ARM64_TARGET) {
                return Err("The Bald trial requires the explicit Windows ARM64 target.".into());
            }
            self.target_directory = linker.target_directory(&self.target_directory);
            self.identity.push_str("\nbald-pe-sha256=");
            self.identity.push_str(linker.sha256());
        }
        Ok(self)
    }
}

pub(crate) fn channel(repository: &Path) -> crate::Result<String> {
    if !repository.is_absolute() {
        return Err("RepositoryRoot must be expanded and absolute.".into());
    }
    for name in ["Cargo.toml", "Cargo.lock", "rust-toolchain.toml"] {
        if !repository.join(name).is_file() {
            return Err(format!("Source build input is missing: {name}"));
        }
    }
    let toolchain = fs::read_to_string(repository.join("rust-toolchain.toml"))
        .map_err(|error| error.to_string())?;
    let value = toolchain
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once('=')?;
            (name.trim() == "channel").then(|| value.trim().trim_matches('"'))
        })
        .ok_or("Source builds require the repository-pinned Rust compiler.")?;
    let value = parse_nightly_channel(value)
        .ok_or("Source builds require a dated nightly compiler pin.")?;
    Ok(format!("{value}-aarch64-pc-windows-msvc"))
}

/// Validates and returns an exact `nightly-YYYY-MM-DD` toolchain channel pin.
pub(crate) fn parse_nightly_channel(channel: &str) -> Option<&str> {
    let date = channel.strip_prefix("nightly-")?;
    (date.len() == 10
        && date.bytes().enumerate().all(|(index, byte)| {
            if matches!(index, 4 | 7) {
                byte == b'-'
            } else {
                byte.is_ascii_digit()
            }
        }))
    .then_some(channel)
}

pub(crate) fn cache_key(repository: &Path, channel: &str) -> String {
    crate::identity::sha256(
        format!("{}\n{channel}", repository.to_string_lossy().to_uppercase()).as_bytes(),
    )
    // MSVC still rejects some archive paths beyond MAX_PATH. The full source
    // identity stays in the verified receipt; a 96-bit directory label leaves
    // room for Cargo's target, package and artifact names on ordinary profiles.
    .chars()
    .take(24)
    .collect()
}

fn outputs(spec: &BuildSpec) -> crate::Result<BTreeMap<String, PathBuf>> {
    let mut directory = spec.target_directory.clone();
    if let Some(target) = &spec.target {
        if target != "aarch64-pc-windows-msvc" {
            return Err("Source builds require the native ARM64 target.".into());
        }
        directory.push(target);
    }
    directory.push("release");
    let mut outputs = BTreeMap::new();
    if spec.packages.is_empty() {
        return Err("Source builds require at least one package.".into());
    }
    for package in &spec.packages {
        if package.is_empty()
            || !package
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
        {
            return Err("Invalid source-build package name.".into());
        }
        let path = directory.join(format!("{package}.exe"));
        validate_external_path(&path).map_err(|error| error.to_string())?;
        outputs.insert(package.clone(), path);
    }
    Ok(outputs)
}

fn identity(spec: &BuildSpec) -> String {
    format!(
        "crt-static-v1\n{}\n{}\n{}\n{}",
        spec.identity,
        spec.channel,
        spec.target.as_deref().unwrap_or("host"),
        spec.packages
            .iter()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    )
}

fn receipt_path(spec: &BuildSpec, identity: &str) -> PathBuf {
    spec.target_directory.join(format!(
        "startup-build-{}.json",
        crate::identity::sha256(identity.as_bytes())
    ))
}

fn cargo_arguments(spec: &BuildSpec) -> Vec<OsString> {
    let mut args = vec![
        format!("+{}", spec.channel).into(),
        "build".into(),
        "--locked".into(),
        "--release".into(),
        "--config".into(),
        spec.repository_root.join(CARGO_CONFIG).into_os_string(),
        "--manifest-path".into(),
        spec.repository_root.join("Cargo.toml").into_os_string(),
        "--target-dir".into(),
        spec.target_directory.clone().into_os_string(),
    ];
    if let Some(target) = &spec.target {
        args.extend(["--target".into(), target.into()]);
    }
    for package in &spec.packages {
        args.extend(["--package".into(), package.into()]);
    }
    args
}

#[derive(Deserialize)]
struct CargoConfig {
    target: BTreeMap<String, CargoTarget>,
}

#[derive(Deserialize)]
struct CargoTarget {
    rustflags: Option<Vec<String>>,
}

fn target_rustflags(config: &Path) -> crate::Result<String> {
    let bytes = crate::bounded_input::read_regular_file(
        config,
        1024 * 1024,
        "Source build Cargo configuration exceeds its byte bound.",
    )?;
    let content = std::str::from_utf8(&bytes).map_err(|error| error.to_string())?;
    let config: CargoConfig = toml::from_str(content).map_err(|error| error.to_string())?;
    let flags = config
        .target
        .get(ARM64_TARGET)
        .and_then(|target| target.rustflags.as_ref())
        .ok_or("Source builds require the repository's ARM64 compiler flags.")?;
    Ok(flags.join("\u{1f}"))
}

/// Applies the source target policy and content freshness from an external work directory.
pub(crate) fn portable_build_environment(
    config: &Path,
    get_rustflags: impl Fn(&str) -> Option<String>,
) -> crate::Result<BTreeMap<String, String>> {
    let flags = effective_rustflags(target_rustflags(config)?, get_rustflags)?;
    Ok(build_environment(flags))
}

fn build_environment(flags: String) -> BTreeMap<String, String> {
    BTreeMap::from([
        ("CARGO_ENCODED_RUSTFLAGS".into(), flags),
        ("CARGO_BUILD_FINGERPRINT".into(), "content".into()),
        ("CARGO_UNSTABLE_CHECKSUM_FRESHNESS".into(), "true".into()),
    ])
}

pub(crate) fn portable_build_environment_with_linker(
    config: &Path,
    get: impl Fn(&str) -> Option<String>,
    linker: Option<&TrialLinker>,
    target_directory: &Path,
) -> crate::Result<BTreeMap<String, String>> {
    let Some(linker) = linker else {
        return portable_build_environment(config, get);
    };
    reject_linker_overrides(|name| get(name).is_some())?;
    let path = linker
        .path()
        .to_str()
        .ok_or("The verified linker path must be Unicode.")?;
    let flags = bald_rustflags(&target_rustflags(config)?, path)?;
    let mut environment = build_environment(effective_rustflags(flags, |_| None)?);
    let build_directory = target_directory
        .to_str()
        .filter(|_| target_directory.is_absolute())
        .ok_or("The Bald trial requires an absolute Unicode build directory.")?;
    environment.insert("CARGO_BUILD_BUILD_DIR".into(), build_directory.into());
    environment.insert("BALD_CACHE".into(), "0".into());
    environment.insert("BALD_INCREMENTAL".into(), "0".into());
    Ok(environment)
}

fn reject_linker_overrides(has: impl Fn(&str) -> bool) -> crate::Result<()> {
    for name in [
        "CARGO_ENCODED_RUSTFLAGS",
        "RUSTFLAGS",
        "CARGO_BUILD_RUSTFLAGS",
        "CARGO_TARGET_AARCH64_PC_WINDOWS_MSVC_RUSTFLAGS",
        "CARGO_TARGET_AARCH64_PC_WINDOWS_MSVC_LINKER",
        "CARGO_BUILD_BUILD_DIR",
        "RUSTC",
        "RUSTC_WRAPPER",
        "RUSTC_WORKSPACE_WRAPPER",
        "CARGO_BUILD_RUSTC",
        "CARGO_BUILD_RUSTC_WRAPPER",
        "CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER",
        "LLD_REPRODUCE",
        "LINK",
        "_LINK_",
    ] {
        if has(name) {
            return Err(format!("The Bald trial cannot be combined with {name}."));
        }
    }
    Ok(())
}

fn bald_rustflags(defaults: &str, path: &str) -> crate::Result<String> {
    let mut flags: Vec<_> = defaults.split('\u{1f}').collect();
    let position = flags
        .windows(2)
        .position(|pair| pair == ["-C", "linker=rust-lld"])
        .ok_or("The Bald trial requires the checkout's rust-lld baseline.")?;
    for prefix in ["linker=", "linker-flavor="] {
        if flags
            .iter()
            .filter(|flag| flag.strip_prefix("-C").unwrap_or(flag).starts_with(prefix))
            .count()
            != 1
        {
            return Err("The Bald trial requires one linker and the lld-link flavor.".into());
        }
    }
    if !flags
        .windows(2)
        .any(|pair| pair == ["-C", "linker-flavor=lld-link"])
    {
        return Err("The Bald trial requires the lld-link flavor.".into());
    }
    let replacement = format!("linker={path}");
    flags[position + 1] = &replacement;
    // Keep large links in the supervised linker process.
    flags.extend(["-C", "link-arg=--no-fork"]);
    Ok(flags.join("\u{1f}"))
}

fn effective_rustflags(
    defaults: String,
    get: impl Fn(&str) -> Option<String>,
) -> crate::Result<String> {
    // Keep Cargo's encoded-first override behavior for explicit Rust flags,
    // including hosted compiler/linker candidate comparisons.
    let mut flags = get("CARGO_ENCODED_RUSTFLAGS")
        .or_else(|| {
            get("RUSTFLAGS").map(|flags| {
                flags
                    .split_ascii_whitespace()
                    .collect::<Vec<_>>()
                    .join("\u{1f}")
            })
        })
        .unwrap_or(defaults);
    if flags.contains("-crt-static") {
        return Err("Application builds cannot disable the portable static CRT.".into());
    }
    let arguments: Vec<_> = flags.split('\u{1f}').collect();
    let z_flags = arguments.iter().enumerate().filter_map(|(index, &arg)| {
        arg.strip_prefix("-Z")
            .filter(|rest| !rest.is_empty())
            .or_else(|| {
                (arg == "-Z")
                    .then(|| arguments.get(index + 1).copied())
                    .flatten()
            })
    });
    for flag in z_flags {
        if flag
            .strip_prefix("next-solver=")
            .is_some_and(|mode| mode != "globally")
        {
            return Err(
                "Application builds require the default next-generation trait solver.".into(),
            );
        }
        if flag == "polonius"
            || flag
                .strip_prefix("polonius=")
                .is_some_and(|mode| mode != "next")
        {
            return Err("Application builds require the default Polonius borrow analysis.".into());
        }
    }
    let has_static_crt = arguments.contains(&"-Ctarget-feature=+crt-static")
        || arguments
            .array_windows::<2>()
            .any(|pair| *pair == ["-C", "target-feature=+crt-static"]);
    if !has_static_crt {
        if !flags.is_empty() {
            flags.push('\u{1f}');
        }
        flags.push_str("-C\u{1f}target-feature=+crt-static");
    }
    Ok(flags)
}

fn default_build_jobs() -> String {
    std::thread::available_parallelism()
        .map_or(4, |parallelism| parallelism.get().clamp(4, 12))
        .to_string()
}

pub(crate) fn cached_build_with_timeout(
    spec: &BuildSpec,
    prepare: impl FnOnce() -> crate::Result<BTreeMap<String, String>>,
    timeout: Duration,
) -> crate::Result<BTreeMap<String, PathBuf>> {
    let linker = TrialLinker::from_environment()?;
    let spec = spec.clone().for_linker(linker.as_ref())?;
    run_cargo_build(&spec, prepare, timeout, linker.as_ref())
}

fn run_cargo_build(
    spec: &BuildSpec,
    prepare: impl FnOnce() -> crate::Result<BTreeMap<String, String>>,
    timeout: Duration,
    linker: Option<&TrialLinker>,
) -> crate::Result<BTreeMap<String, PathBuf>> {
    cached_build_with(
        spec,
        prepare,
        linker,
        |spec, environment, arguments, log| {
            let result = startup_process::run(
                "cargo.exe".as_ref(),
                arguments,
                &spec.working_directory,
                environment,
                startup_process::build_timeout(timeout),
                log,
            )?;
            if result.code != 0 {
                return Err(format!(
                    "Source build failed; see {}\n{}",
                    log.display(),
                    result.failure_summary()
                ));
            }
            Ok(())
        },
    )
}

fn cached_build_with(
    spec: &BuildSpec,
    prepare: impl FnOnce() -> crate::Result<BTreeMap<String, String>>,
    linker: Option<&TrialLinker>,
    build: impl FnOnce(&BuildSpec, &BTreeMap<String, String>, &[OsString], &Path) -> crate::Result<()>,
) -> crate::Result<BTreeMap<String, PathBuf>> {
    crate::startup_cancel::checkpoint()?;
    let config = spec.repository_root.join(CARGO_CONFIG);
    if linker.is_some() {
        // Even a valid receipt cannot silently accept conflicting caller flags.
        reject_linker_overrides(|name| std::env::var_os(name).is_some())?;
    }
    validate_external_path(&spec.target_directory).map_err(|error| error.to_string())?;
    validate_external_path(&spec.working_directory).map_err(|error| error.to_string())?;
    fs::create_dir_all(&spec.target_directory).map_err(|error| error.to_string())?;
    fs::create_dir_all(&spec.working_directory).map_err(|error| error.to_string())?;
    let _guard = cache::lock_file(&spec.target_directory.join("build.lock"))?;
    let outputs = outputs(spec)?;
    let identity = identity(spec);
    let fingerprint =
        cache::fingerprint(&spec.repository_root, &spec.working_directory, &identity)?;
    let receipt = receipt_path(spec, &identity);
    cache::remove_abandoned_receipts(&receipt)?;
    if !spec.force
        && fingerprint
            .as_ref()
            .is_some_and(|fingerprint| cache::matches(&receipt, &identity, fingerprint, &outputs))
    {
        return Ok(outputs);
    }
    match fs::remove_file(&receipt) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.to_string()),
    }
    // Cargo tracks source contents, but does not attest a manually replaced
    // top-level executable. Remove only these fixed, externally owned outputs.
    for path in outputs.values() {
        match fs::remove_file(path) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.to_string()),
        }
    }
    let mut environment = prepare()?;
    if linker.is_some() {
        crate::trial_linker::reject_bald_environment(environment.keys())?;
    }
    let build_environment = portable_build_environment_with_linker(
        &config,
        |name| {
            environment
                .get(name)
                .cloned()
                .or_else(|| std::env::var(name).ok())
        },
        linker,
        &spec.target_directory,
    )?;
    environment.extend(build_environment);
    if !environment.contains_key("CARGO_BUILD_JOBS") {
        environment.insert("CARGO_BUILD_JOBS".into(), default_build_jobs());
    }
    let arguments = cargo_arguments(spec);
    let log = spec
        .working_directory
        .join(format!("source-build-{}.log", startup_process::unique()));
    build(spec, &environment, &arguments, &log)?;
    for path in outputs.values() {
        cache::assert_arm64(path)?;
    }
    if let Some(fingerprint) = fingerprint
        && cache::fingerprint(&spec.repository_root, &spec.working_directory, &identity)?.as_ref()
            == Some(&fingerprint)
    {
        cache::write_receipt(&receipt, identity, fingerprint, &outputs)?;
    }
    Ok(outputs)
}

#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "kebab-case", deny_unknown_fields)]
enum Request {
    #[serde(rename_all = "camelCase")]
    Tool {
        repository_root: PathBuf,
        working_directory: PathBuf,
        target_directory: PathBuf,
        #[serde(default)]
        force_build: bool,
        #[serde(default)]
        publish_bootstrap: bool,
    },
    #[serde(rename_all = "camelCase")]
    Chat {
        repository_root: PathBuf,
        working_directory: PathBuf,
        data_directory: PathBuf,
        packages: Vec<String>,
        #[serde(default)]
        target_directory: Option<PathBuf>,
        #[serde(default)]
        force_build: bool,
    },
}

/// Builds native startup executables only when their source or output identities change.
///
/// # Errors
/// Rejects unsupported requests, unsafe cache paths, concurrent preparation,
/// missing compiler inputs, failed builds and non-ARM64 executable outputs.
pub fn run(request: Value) -> crate::Result<Value> {
    let request: Request = serde_json::from_value(request).map_err(|error| error.to_string())?;
    let linker = TrialLinker::from_environment()?;
    let linker = linker.as_ref();
    match request {
        Request::Tool {
            repository_root,
            working_directory,
            target_directory,
            force_build,
            publish_bootstrap,
        } => {
            if publish_bootstrap && linker.is_some() {
                return Err("Use prebuilt maintenance tooling for the Bald trial. Trial builds cannot publish a maintenance bootstrap.".into());
            }
            let channel = channel(&repository_root)?;
            let spec = BuildSpec {
                repository_root,
                working_directory,
                target_directory,
                packages: vec!["bonsai-tools".into()],
                channel,
                target: Some("aarch64-pc-windows-msvc".into()),
                identity: "maintenance".into(),
                force: force_build,
            }
            .for_linker(linker)?;
            let paths = run_cargo_build(
                &spec,
                || Ok(BTreeMap::new()),
                Duration::from_hours(1),
                linker,
            )?;
            let tool = paths
                .get("bonsai-tools")
                .ok_or("Missing maintenance build output.")?;
            if publish_bootstrap {
                bootstrap::publish(&spec.target_directory, &spec.working_directory, tool)
            } else {
                Ok(json!({"ToolPath": tool}))
            }
        }
        Request::Chat {
            repository_root,
            working_directory,
            data_directory,
            packages,
            target_directory,
            force_build,
        } => {
            if packages
                .iter()
                .any(|name| !matches!(name.as_str(), "bonsai-chat" | "bonsai-broker"))
            {
                return Err("Unsupported native chat package.".into());
            }
            let channel = channel(&repository_root)?;
            let target_directory = target_directory.unwrap_or_else(|| {
                data_directory
                    .join("build/chat")
                    .join(cache_key(&repository_root, &channel))
            });
            let spec = BuildSpec {
                repository_root,
                working_directory,
                target_directory,
                packages,
                channel,
                target: Some("aarch64-pc-windows-msvc".into()),
                identity: "chat".into(),
                force: force_build,
            }
            .for_linker(linker)?;
            let paths = run_cargo_build(
                &spec,
                || Ok(BTreeMap::new()),
                Duration::from_hours(1),
                linker,
            )?;
            Ok(
                json!({"ChatPath": paths.get("bonsai-chat"), "BrokerPath": paths.get("bonsai-broker"), "TargetDirectory": spec.target_directory}),
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn bald_selects_the_candidate_and_keeps_it_in_the_supervised_process() -> crate::Result<()> {
        let flags = "-C\u{1f}target-feature=+crt-static\u{1f}-Z\u{1f}threads=8\u{1f}-C\u{1f}linker=rust-lld\u{1f}-C\u{1f}linker-flavor=lld-link";
        let path = "C:/reviewed linker/bald-pe.exe";
        assert_eq!(
            bald_rustflags(flags, path)?,
            format!(
                "{}\u{1f}-C\u{1f}link-arg=--no-fork",
                flags.replace("linker=rust-lld", &format!("linker={path}"))
            )
        );
        for suffix in ["\u{1f}-Clinker=MSVC", "\u{1f}-C\u{1f}linker-flavor=msvc"] {
            assert!(bald_rustflags(&format!("{flags}{suffix}"), path).is_err());
        }
        assert!(
            bald_rustflags(&flags.replace("linker=rust-lld", "linker=link.exe"), path).is_err()
        );
        Ok(())
    }

    #[test]
    fn chat_target_override_is_optional_and_preserves_literal_paths() -> crate::Result<()> {
        let mut request = json!({"operation": "chat", "repositoryRoot": "source",
            "workingDirectory": "work", "dataDirectory": "data", "packages": ["bonsai-chat"]});
        let parsed: Request =
            serde_json::from_value(request.clone()).map_err(|error| error.to_string())?;
        assert!(matches!(
            parsed,
            Request::Chat {
                target_directory: None,
                ..
            }
        ));
        let target = PathBuf::from("target cache & fixtures");
        request["targetDirectory"] = json!(target);
        let parsed: Request = serde_json::from_value(request).map_err(|error| error.to_string())?;
        assert!(
            matches!(parsed, Request::Chat { target_directory: Some(path), .. } if path == target)
        );
        Ok(())
    }

    #[test]
    fn portable_build_preserves_codegen_options_and_rejects_dynamic_runtime_overrides()
    -> crate::Result<()> {
        let spec = fixture()?;
        let _scratch = crate::fs_guard::TempDirGuard::new(
            spec.repository_root
                .parent()
                .ok_or("Missing fixture parent.")?
                .to_path_buf(),
        );
        let defaults = target_rustflags(&spec.repository_root.join(CARGO_CONFIG))?;
        assert!(defaults.contains("threads=") && defaults.contains("linker=rust-lld"));
        assert_eq!(effective_rustflags(defaults.clone(), |_| None)?, defaults);
        assert_eq!(
            effective_rustflags(defaults.clone(), |name| match name {
                "CARGO_ENCODED_RUSTFLAGS" => Some("-C\u{1f}opt-level=2".into()),
                "RUSTFLAGS" => Some("-C opt-level=1".into()),
                _ => None,
            })?,
            "-C\u{1f}opt-level=2\u{1f}-C\u{1f}target-feature=+crt-static"
        );
        assert_eq!(
            effective_rustflags(defaults.clone(), |name| {
                (name == "RUSTFLAGS").then(|| "-C opt-level=1".into())
            })?,
            "-C\u{1f}opt-level=1\u{1f}-C\u{1f}target-feature=+crt-static"
        );
        assert!(
            effective_rustflags(defaults.clone(), |name| (name == "RUSTFLAGS")
                .then(|| "-C target-feature=-crt-static".into()))
            .is_err()
        );
        for disabled in [
            "-Znext-solver=no",
            "-Znext-solver=coherence",
            "-Z next-solver=coherence",
            "-Zpolonius",
            "-Z polonius",
            "-Zpolonius=off",
            "-Z polonius=off",
        ] {
            assert!(
                effective_rustflags(defaults.clone(), |name| (name == "RUSTFLAGS")
                    .then(|| disabled.into()))
                .is_err(),
                "{disabled}"
            );
        }
        assert_eq!(
            effective_rustflags(defaults, |name| (name == "RUSTFLAGS")
                .then(|| "-Znext-solver=globally -Z polonius=next".into()))?,
            "-Znext-solver=globally\u{1f}-Z\u{1f}polonius=next\u{1f}-C\u{1f}target-feature=+crt-static"
        );
        Ok(())
    }

    #[test]
    fn cache_labels_leave_room_for_windows_linker_artifacts() {
        let repository = Path::new("C:/Users/symbi/source/repos/SnapdragonBonsaiRunner");
        let compiler = "nightly-2026-11-29-aarch64-pc-windows-msvc";
        let key = cache_key(repository, compiler);
        assert_eq!(key.len(), 24);
        assert_eq!(key, cache_key(repository, compiler));
        assert_ne!(key, cache_key(Path::new("C:/another-checkout"), compiler));
        let artifact = Path::new("C:/Users/symbi/AppData/Local/SnapdragonBonsai")
            .join("build/rust-speech")
            .join(key)
            .join("aarch64-pc-windows-msvc/release/build/bonsai-windows-credentials")
            .join("032c9bd086e4ceb8/out/libbonsai_windows_credentials-032c9bd086e4ceb8.rlib");
        assert!(artifact.as_os_str().len() < 240);
    }

    fn fixture() -> crate::Result<BuildSpec> {
        let scratch =
            std::env::temp_dir().join(format!("Bonsai-SourceBuild-{}", startup_process::unique()));
        let repository = scratch.join("repository");
        fs::create_dir_all(repository.join("src")).map_err(|error| error.to_string())?;
        fs::write(repository.join("src/main.rs"), "source").map_err(|error| error.to_string())?;
        fs::create_dir(repository.join(".cargo"))
            .and_then(|()| {
                fs::write(
                    repository.join(CARGO_CONFIG),
                    include_str!("../../../.cargo/config.toml"),
                )
            })
            .map_err(|error| error.to_string())?;
        Ok(BuildSpec {
            repository_root: repository,
            working_directory: scratch.join("work"),
            target_directory: scratch.join("target"),
            packages: vec!["bonsai-chat".into(), "bonsai-broker".into()],
            channel: "nightly-2026-11-29-aarch64-pc-windows-msvc".into(),
            target: Some("aarch64-pc-windows-msvc".into()),
            identity: "fixture".into(),
            force: false,
        })
    }

    fn fake_build(
        spec: &BuildSpec,
        environment: &BTreeMap<String, String>,
        arguments: &[OsString],
        _log: &Path,
    ) -> crate::Result<()> {
        assert_eq!(
            environment
                .get("CARGO_BUILD_FINGERPRINT")
                .map(String::as_str),
            Some("content")
        );
        assert_eq!(
            environment
                .get("CARGO_UNSTABLE_CHECKSUM_FRESHNESS")
                .map(String::as_str),
            Some("true")
        );
        assert_eq!(
            arguments.get(1).map(OsString::as_os_str),
            Some(std::ffi::OsStr::new("build"))
        );
        assert!(arguments.contains(&"--locked".into()));
        assert!(arguments.array_windows::<2>().any(|pair| {
            pair[0] == "--config" && pair[1] == spec.repository_root.join(CARGO_CONFIG).as_os_str()
        }));
        assert_eq!(
            arguments
                .array_windows::<2>()
                .filter(|pair| pair[0] == "--target" && pair[1] == "aarch64-pc-windows-msvc")
                .count(),
            1
        );
        for path in outputs(spec)?.values() {
            fs::create_dir_all(path.parent().ok_or("Missing output parent.")?)
                .map_err(|error| error.to_string())?;
            let mut bytes = vec![0; 512];
            bytes[..2].copy_from_slice(b"MZ");
            bytes[60..64].copy_from_slice(&128_u32.to_le_bytes());
            bytes[128..134].copy_from_slice(&[b'P', b'E', 0, 0, 0x64, 0xaa]);
            fs::write(path, bytes).map_err(|error| error.to_string())?;
        }
        Ok(())
    }

    #[test]
    fn warm_build_skips_preparation_and_cargo_but_repairs_changed_output() -> crate::Result<()> {
        let mut spec = fixture()?;
        let preparations = Cell::new(0);
        let builds = Cell::new(0);
        let prepare = || {
            preparations.set(preparations.get() + 1);
            Ok(BTreeMap::new())
        };
        let build =
            |spec: &BuildSpec, env: &BTreeMap<String, String>, args: &[OsString], log: &Path| {
                builds.set(builds.get() + 1);
                fake_build(spec, env, args, log)
            };
        let first = cached_build_with(&spec, prepare, None, build)?;
        let second = cached_build_with(&spec, prepare, None, build)?;
        assert_eq!(first, second);
        assert_eq!((preparations.get(), builds.get()), (1, 1));
        fs::write(
            first.get("bonsai-chat").ok_or("Missing chat fixture.")?,
            "modified executable",
        )
        .map_err(|error| error.to_string())?;
        let _ = cached_build_with(&spec, prepare, None, build)?;
        assert_eq!((preparations.get(), builds.get()), (2, 2));
        spec.force = true;
        let _ = cached_build_with(&spec, prepare, None, build)?;
        assert_eq!((preparations.get(), builds.get()), (3, 3));
        spec.force = false;
        let source = spec.repository_root.join("src/main.rs");
        let stamp = fs::metadata(&source)
            .map_err(|error| error.to_string())?
            .modified()
            .map_err(|error| error.to_string())?;
        fs::write(&source, "edited").map_err(|error| error.to_string())?;
        fs::OpenOptions::new()
            .write(true)
            .open(&source)
            .map_err(|error| error.to_string())?
            .set_modified(stamp)
            .map_err(|error| error.to_string())?;
        let _ = cached_build_with(&spec, prepare, None, build)?;
        assert_eq!((preparations.get(), builds.get()), (4, 4));
        Ok(())
    }

    #[test]
    fn failures_and_concurrent_builds_never_publish_paths() -> crate::Result<()> {
        let spec = fixture()?;
        assert!(
            cached_build_with(
                &spec,
                || Err("Preparation failed.".into()),
                None,
                fake_build
            )
            .is_err()
        );
        assert!(!receipt_path(&spec, &identity(&spec)).exists());
        let guard = cache::lock_file(&spec.target_directory.join("build.lock"))?;
        assert!(cached_build_with(&spec, || Ok(BTreeMap::new()), None, fake_build).is_err());
        drop(guard);
        assert!(
            cached_build_with(
                &spec,
                || Ok(BTreeMap::new()),
                None,
                |_, _, _, _| Err("Compiler failed.".into())
            )
            .is_err()
        );
        assert!(!receipt_path(&spec, &identity(&spec)).exists());
        Ok(())
    }

    #[test]
    fn package_variants_reuse_receipts_only_while_exact_outputs_match() -> crate::Result<()> {
        let mut spec = fixture()?;
        let builds = Cell::new(0);
        let build =
            |spec: &BuildSpec, env: &BTreeMap<String, String>, args: &[OsString], log: &Path| {
                builds.set(builds.get() + 1);
                fake_build(spec, env, args, log)
            };
        let _ = cached_build_with(&spec, || Ok(BTreeMap::new()), None, build)?;
        let complete = receipt_path(&spec, &identity(&spec));
        spec.packages = vec!["bonsai-chat".into()];
        let narrow = receipt_path(&spec, &identity(&spec));
        let _ = cached_build_with(&spec, || Ok(BTreeMap::new()), None, build)?;
        assert!(complete.is_file() && narrow.is_file());
        spec.packages.push("bonsai-broker".into());
        spec.packages.reverse();
        let outputs = cached_build_with(&spec, || Err("Warm prepare ran.".into()), None, build)?;
        assert_eq!(builds.get(), 2);
        let chat = outputs.get("bonsai-chat").ok_or("Missing chat fixture.")?;
        let mut changed = fs::read(chat).map_err(|error| error.to_string())?;
        changed.push(1);
        fs::write(chat, changed).map_err(|error| error.to_string())?;
        let _ = cached_build_with(&spec, || Ok(BTreeMap::new()), None, build)?;
        assert_eq!(builds.get(), 3);
        Ok(())
    }

    #[test]
    fn documentation_edits_keep_warm_build_but_embedded_and_config_edits_rebuild()
    -> crate::Result<()> {
        let spec = fixture()?;
        fs::create_dir(spec.repository_root.join("docs")).map_err(|error| error.to_string())?;
        fs::create_dir(spec.repository_root.join("config")).map_err(|error| error.to_string())?;
        fs::write(spec.repository_root.join("README.md"), "embedded")
            .map_err(|error| error.to_string())?;
        fs::write(
            spec.repository_root.join("src/main.rs"),
            "const TEXT: &str = include_str!(\"../README.md\");",
        )
        .map_err(|error| error.to_string())?;
        let builds = Cell::new(0);
        let build =
            |spec: &BuildSpec, env: &BTreeMap<String, String>, args: &[OsString], log: &Path| {
                builds.set(builds.get() + 1);
                fake_build(spec, env, args, log)
            };
        let _ = cached_build_with(&spec, || Ok(BTreeMap::new()), None, build)?;
        fs::write(spec.repository_root.join("docs/guide.md"), "updated guide")
            .map_err(|error| error.to_string())?;
        let _ = cached_build_with(&spec, || Err("Documentation rebuilt.".into()), None, build)?;
        assert_eq!(builds.get(), 1);
        fs::write(spec.repository_root.join("README.md"), "changed embedded")
            .map_err(|error| error.to_string())?;
        let _ = cached_build_with(&spec, || Ok(BTreeMap::new()), None, build)?;
        assert_eq!(builds.get(), 2);
        fs::write(spec.repository_root.join("config/input.json"), "{}")
            .map_err(|error| error.to_string())?;
        let _ = cached_build_with(&spec, || Ok(BTreeMap::new()), None, build)?;
        assert_eq!(builds.get(), 3);
        fs::write(
            spec.repository_root.join(CARGO_CONFIG),
            "[target.aarch64-pc-windows-msvc]\nrustflags = [\"-C\", \"target-feature=+crt-static\", \"-Z\", \"threads=2\"]\n",
        )
        .map_err(|error| error.to_string())?;
        let _ = cached_build_with(&spec, || Ok(BTreeMap::new()), None, build)?;
        assert_eq!(builds.get(), 4);
        Ok(())
    }

    #[test]
    fn interrupted_and_malformed_receipts_recover_without_blessing_partial_outputs()
    -> crate::Result<()> {
        let spec = fixture()?;
        let receipt = receipt_path(&spec, &identity(&spec));
        let _ = cached_build_with(&spec, || Ok(BTreeMap::new()), None, fake_build)?;
        fs::write(&receipt, "{\"version\":2,").map_err(|error| error.to_string())?;
        assert!(
            cached_build_with(
                &spec,
                || Ok(BTreeMap::new()),
                None,
                |spec, _, _, _| {
                    for path in outputs(spec)?.values() {
                        fs::write(path, "interrupted").map_err(|error| error.to_string())?;
                    }
                    Err("Compiler was interrupted.".into())
                }
            )
            .is_err()
        );
        assert!(!receipt.exists());
        let _ = cached_build_with(&spec, || Ok(BTreeMap::new()), None, fake_build)?;
        let abandoned = receipt.with_file_name(format!(
            "{}.1-2-3.tmp",
            receipt
                .file_name()
                .ok_or("Missing receipt name.")?
                .to_string_lossy()
        ));
        fs::write(&abandoned, "{partial").map_err(|error| error.to_string())?;
        let obsolete = spec
            .target_directory
            .join(format!("startup-build-{}.json.9-8-7.tmp", "0".repeat(64)));
        fs::write(&obsolete, "{obsolete partial").map_err(|error| error.to_string())?;
        let unrelated = spec.target_directory.join("unrelated.tmp");
        fs::write(&unrelated, "keep").map_err(|error| error.to_string())?;
        let _ = cached_build_with(
            &spec,
            || Err("Warm prepare ran.".into()),
            None,
            |_, _, _, _| Err("Warm Cargo ran.".into()),
        )?;
        assert!(!abandoned.exists());
        assert!(!obsolete.exists());
        assert!(unrelated.exists());
        Ok(())
    }

    #[test]
    fn source_commands_reject_unknown_fields_and_packages() {
        assert!(run(json!({"operation": "chat", "unknown": true})).is_err());
        assert!(run(json!({"operation": "chat", "repositoryRoot": "relative", "workingDirectory": "relative", "dataDirectory": "relative", "packages": ["arbitrary"]})).is_err());
    }
}
