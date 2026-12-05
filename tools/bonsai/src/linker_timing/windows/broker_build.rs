//! Actual pinned Rust final-link and Cargo time in a warm broker rebuild.

use super::{
    Context, FileIdentity, IMAGE, Result, Start, bounded_input, check_machine,
    compatibility_receipt, external, host_cpu, identity, json, linked_output, ordinary_file,
    path_text, power, read_manifest, require, startup_process, verify,
};
use bonsai_artifacts::VerifiedFile;
use serde::Deserialize;
use serde_json::Value;
use std::{
    collections::BTreeMap,
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

use crate::{
    pe_closure::{self, LinkerArtifact, LinkerOutput},
    source_build,
    trial_linker::TrialLinker,
};

pub(super) const KIND: &str = "runner-broker-build-timing";
const TARGET: &str = "aarch64-pc-windows-msvc";
const PACKAGE: &str = "bonsai-broker";
const PINNED_RUSTC: &str = "6181cc4f077f1a16ce605e297173b01c6ddff553";
const LINK_COMMAND: &str = "linker-command.txt";

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Manifest {
    schema_version: u64,
    kind: String,
    revision: String,
    compatibility_receipt_sha256: String,
    repository_root: PathBuf,
    cargo_home: PathBuf,
    target_directory: PathBuf,
    cargo: FileIdentity,
    rustc: FileIdentity,
    rust_lld: FileIdentity,
    bald: FileIdentity,
    git: Option<FileIdentity>,
    cargo_lock_sha256: String,
    cargo_config_sha256: String,
    cargo_home_config_sha256: Option<String>,
    library_search_paths: Vec<PathBuf>,
    arm_timeout_seconds: u64,
    prewarm_timeout_seconds: Option<u64>,
}

pub(super) struct Build {
    manifest: Manifest,
    linker: TrialLinker,
    _guards: Vec<VerifiedFile>,
    git: PathBuf,
    removed: Vec<String>,
    library_paths: String,
    search_path: String,
    latest: [Option<LinkerOutput>; 2],
}

fn same_path(left: &Path, right: &Path) -> bool {
    let left = left.to_string_lossy().replace('/', "\\");
    left.eq_ignore_ascii_case(&right.to_string_lossy().replace('/', "\\"))
}

fn common_rustflags(encoded: &str) -> Result<String> {
    // Cargo may append global target flags after the final unit's extra args.
    // Put the common LLD choice in Cargo's target-linker setting instead.
    let mut flags: Vec<_> = encoded.split('\u{1f}').collect();
    let baseline = flags
        .windows(2)
        .position(|pair| pair == ["-C", "linker=rust-lld"])
        .ok_or("Broker timing requires the checkout's rust-lld baseline.")?;
    flags.drain(baseline..baseline + 2);
    require(
        flags.iter().all(|arg| {
            let setting = arg
                .trim_start_matches("-C")
                .trim_start_matches("--codegen=");
            !setting.starts_with("linker=")
        }) && flags
            .windows(2)
            .any(|pair| pair == ["-C", "linker-flavor=lld-link"]),
        "Broker timing requires one production linker and the lld-link flavor.",
    )?;
    Ok(flags.join("\u{1f}"))
}

fn cargo_base_args(
    subcommand: &str,
    repository: &Path,
    target: &Path,
    rust_lld: &Path,
) -> Result<Vec<OsString>> {
    // The checkout keeps target linker settings off the host units. Select the
    // verified LLD explicitly for build scripts and proc macros as well.
    // JSON quotes the validated path as a TOML-compatible basic string.
    let host_linker =
        serde_json::to_string(&path_text(rust_lld)?).map_err(|error| error.to_string())?;
    Ok(vec![
        "-Ztarget-applies-to-host".into(),
        "-Zhost-config".into(),
        subcommand.into(),
        "--frozen".into(),
        "--release".into(),
        "--target".into(),
        TARGET.into(),
        "--package".into(),
        PACKAGE.into(),
        "--bin".into(),
        PACKAGE.into(),
        "--config".into(),
        repository.join(source_build::CARGO_CONFIG).into_os_string(),
        "--config".into(),
        format!("host.{TARGET}.linker={host_linker}").into(),
        "--config".into(),
        format!("host.{TARGET}.rustflags=[\"-C\",\"linker-flavor=lld-link\"]").into(),
        "--manifest-path".into(),
        repository.join("Cargo.toml").into_os_string(),
        "--target-dir".into(),
        target.as_os_str().to_owned(),
    ])
}

fn verify_link_command(command: &str, expected: &Path, use_bald: bool) -> Result<()> {
    // Pinned rustc prints Windows Command's Debug form before executing the linker.
    // Its first tokens are the program and the lld driver selector.
    let prefix = format!("{:?} \"-flavor\" \"link\" ", expected.as_os_str());
    require(
        command.lines().count() == 1
            && command.starts_with(&prefix)
            && command.contains(" \"--no-fork\"") == use_bald,
        "The compiler-selected linker and flags differ from the reviewed broker arm.",
    )
}

fn copy_artifact(input: LinkerArtifact, directory: &Path, start: &Start) -> Result<LinkerArtifact> {
    let path = directory.join(
        input
            .path
            .file_name()
            .ok_or("Missing Cargo output filename.")?,
    );
    external(&path)?;
    require(
        !path.exists(),
        "Broker arm outputs must have independent names and scratch paths.",
    )?;
    let spec = FileIdentity {
        path: input.path,
        bytes: input.bytes,
        sha256: input.sha256,
    };
    let source = verify(&spec, &spec.path, &|| start.work())?;
    let count = fs::copy(source.path(), &path).map_err(|error| error.to_string())?;
    require(
        count == spec.bytes,
        "Broker arm output extent changed during the owned copy.",
    )?;
    start.work()?;
    Ok(LinkerArtifact {
        path,
        bytes: spec.bytes,
        sha256: spec.sha256,
    })
}

fn library_paths(paths: &[PathBuf]) -> Result<String> {
    require(
        (1..=24).contains(&paths.len()),
        "The reviewed MSVC and Windows SDK library search order is required.",
    )?;
    let mut ordered = Vec::new();
    for path in paths {
        external(path)?;
        let path_str = path_text(path)?;
        require(
            path.is_dir() && !path_str.contains(';'),
            "A reviewed Windows library search path is invalid.",
        )?;
        ordered.push(path_str);
    }
    Ok(ordered.join(";"))
}

fn removed_env() -> Vec<String> {
    std::env::vars_os()
        .filter_map(|(name, _)| name.into_string().ok())
        .filter(|name| {
            let upper = name.to_ascii_uppercase();
            upper.starts_with("ACTIONS_")
                || upper.starts_with("BALD_")
                || upper.starts_with("CARGO_")
                || upper.starts_with("GIT_")
                || upper.starts_with("RUSTC")
                || upper.starts_with("RUSTDOC")
                || matches!(
                    upper.as_str(),
                    "BONSAI_TRIAL_BALD_PE_PATH"
                        | "BONSAI_TRIAL_BALD_PE_SHA256"
                        | "RUSTFLAGS"
                        | "RUSTUP_TOOLCHAIN"
                        | "RUSTUP_HOME"
                        | "LINK"
                        | "_LINK_"
                        | "LIB"
                        | "LIBPATH"
                        | "LLD_REPRODUCE"
                        | "GITHUB_TOKEN"
                        | "GH_TOKEN"
                        | "CC"
                        | "CXX"
                        | "CL"
                        | "_CL_"
                )
        })
        .collect()
}

fn run_file_hash(path: &Path, expected: &str, start: &Start) -> Result<()> {
    let mut file = bounded_input::open_plain_regular_file(path)?;
    let bytes = file.metadata().map_err(|error| error.to_string())?.len();
    require(
        (1..=4 * 1024 * 1024).contains(&bytes),
        "A reviewed Cargo configuration exceeds its extent.",
    )?;
    identity::hash_reader_checked(&mut file, Some(bytes), Some(expected), &mut || {
        start.work().map(|_| ())
    })?;
    Ok(())
}

fn check_cargo_home(manifest: &Manifest, start: &Start) -> Result<()> {
    let mut existing = [
        manifest.cargo_home.join("config"),
        manifest.cargo_home.join("config.toml"),
    ]
    .into_iter()
    .filter(|path| fs::symlink_metadata(path).is_ok());
    let first = existing.next();
    require(
        existing.next().is_none(),
        "Cargo home has ambiguous configuration files.",
    )?;
    match (first, manifest.cargo_home_config_sha256.as_deref()) {
        (None, None) => Ok(()),
        (Some(path), Some(digest)) => {
            run_file_hash(&path, digest, start)?;
            let bytes = bounded_input::read_regular_file(
                &path,
                1024 * 1024,
                "Oversized Cargo home configuration.",
            )?;
            let config: toml::Table =
                toml::from_str(std::str::from_utf8(&bytes).map_err(|error| error.to_string())?)
                    .map_err(|error| error.to_string())?;
            require(
                config.iter().all(|(section, value)| {
                    value.as_table().is_some_and(|table| {
                        table.keys().all(|key| match section.as_str() {
                            "build" => matches!(key.as_str(), "build-dir" | "target-dir" | "jobs"),
                            "unstable" => matches!(
                                key.as_str(),
                                "checksum-freshness"
                                    | "fine-grain-locking"
                                    | "profile-rustflags"
                                    | "gc"
                            ),
                            "profile" => matches!(key.as_str(), "dev" | "test"),
                            _ => false,
                        })
                    })
                }),
                "The reviewed Cargo home configuration overrides another part of the Release build.",
            )
        }
        _ => Err("The existing Cargo home configuration needs its reviewed SHA-256.".into()),
    }
}

impl Build {
    pub(super) fn prepare(
        path: &Path,
        context: &Context,
        start: &Start,
        work: &Path,
    ) -> Result<Self> {
        start.work()?;
        let manifest: Manifest = read_manifest(path, context)?;
        require(
            manifest.schema_version == 1
                && manifest.kind == KIND
                && manifest.revision == context.revision
                && (1..=start.budget_seconds / 4).contains(&manifest.arm_timeout_seconds)
                && manifest
                    .prewarm_timeout_seconds
                    .is_none_or(|seconds| (1..=start.budget_seconds).contains(&seconds))
                && manifest.bald.sha256 != manifest.rust_lld.sha256,
            "Invalid or foreign broker build timing manifest.",
        )?;
        let compatibility =
            compatibility_receipt(&context.root, &manifest.compatibility_receipt_sha256)?;
        require(
            compatibility["status"] == "passed"
                && compatibility["runnerRevision"] == manifest.revision
                && compatibility["rustcSha256"] == manifest.rustc.sha256
                && compatibility["bundledLldSha256"] == manifest.rust_lld.sha256
                && compatibility["baldSha256"] == manifest.bald.sha256
                && compatibility["runnerLockSha256"] == manifest.cargo_lock_sha256
                && compatibility["runnerCargoConfigSha256"] == manifest.cargo_config_sha256
                && compatibility["brokerComparison"]["passed"] == true
                && compatibility["brokerHelpMatched"] == true
                && ["lld", "bald"].into_iter().all(|name| {
                    compatibility["portable"][name]["maintenanceExecutableStarted"] == true
                        && compatibility["portable"][name]["inventoryVerified"] == true
                }),
            "The broker trial requires matching passed hosted Runner compatibility evidence.",
        )?;
        bounded_input::validate_plain_absolute(&manifest.repository_root)?;
        for path in [&manifest.cargo_home, &manifest.target_directory] {
            external(path)?;
        }
        require(
            manifest.repository_root.is_dir() && manifest.cargo_home.is_dir(),
            "The broker trial requires the reviewed checkout and a prepared offline registry cache.",
        )?;
        check_cargo_home(&manifest, start)?;
        run_file_hash(
            &manifest.repository_root.join("Cargo.lock"),
            &manifest.cargo_lock_sha256,
            start,
        )?;
        run_file_hash(
            &manifest.repository_root.join(source_build::CARGO_CONFIG),
            &manifest.cargo_config_sha256,
            start,
        )?;
        let compiler_bin = manifest
            .rustc
            .path
            .parent()
            .ok_or("Missing reviewed Rust compiler directory.")?;
        let expected_lld = compiler_bin
            .parent()
            .ok_or("Missing reviewed Rust toolchain root.")?
            .join("lib/rustlib")
            .join(TARGET)
            .join("bin/rust-lld.exe");
        require(
            manifest
                .rustc
                .path
                .file_name()
                .is_some_and(|name| name.eq_ignore_ascii_case("rustc.exe"))
                && same_path(&manifest.cargo.path, &compiler_bin.join("cargo.exe"))
                && same_path(&manifest.rust_lld.path, &expected_lld),
            "Cargo and rust-lld must belong to the reviewed compiler installation.",
        )?;

        let mut guards = Vec::new();
        for spec in [&manifest.cargo, &manifest.rustc, &manifest.rust_lld] {
            let guard = verify(spec, &spec.path, &|| start.work())?;
            check_machine(&guard, spec.bytes)?;
            guards.push(guard);
        }
        let git = if let Some(spec) = &manifest.git {
            require(
                spec.path
                    .file_name()
                    .is_some_and(|name| name.eq_ignore_ascii_case("git.exe")),
                "The reviewed source verifier must be installed Git.",
            )?;
            guards.push(verify(spec, &spec.path, &|| start.work())?);
            spec.path.clone()
        } else {
            startup_process::resolve("git.exe".as_ref())?
        };
        require(
            ordinary_file(&manifest.bald.path)? == manifest.bald.bytes
                && identity::is_lower_hex(&manifest.bald.sha256, 64),
            "Bald executable identity differs.",
        )?;
        let linker = TrialLinker::verify(
            manifest.bald.path.clone().into_os_string(),
            manifest.bald.sha256.clone().into(),
        )?;
        let library_paths = library_paths(&manifest.library_search_paths)?;
        let mut search = vec![
            expected_lld
                .parent()
                .ok_or("Missing rust-lld directory.")?
                .to_owned(),
            compiler_bin.to_owned(),
        ];
        search.extend(std::env::split_paths(
            &std::env::var_os("PATH").ok_or("Missing Windows tool path.")?,
        ));
        let search_path = std::env::join_paths(search)
            .map_err(|error| error.to_string())?
            .into_string()
            .map_err(|_| "The native tool path must be Unicode.")?;
        let build = Self {
            manifest,
            linker,
            _guards: guards,
            git,
            removed: removed_env(),
            library_paths,
            search_path,
            latest: [None, None],
        };
        build.verify_source(start, work, "initial")?;
        let output = startup_process::run_strict_with_removed(
            build.manifest.rustc.path.as_os_str(),
            &["--version".into(), "--verbose".into()],
            work,
            &BTreeMap::new(),
            &build.removed,
            start.work()?.min(Duration::from_secs(15)),
            &work.join("compiler-identity.log"),
        )?;
        require(
            output.code == 0
                && output
                    .stdout
                    .lines()
                    .any(|line| line.strip_prefix("commit-hash: ") == Some(PINNED_RUSTC))
                && output
                    .stdout
                    .lines()
                    .any(|line| line.strip_prefix("host: ") == Some(TARGET)),
            "The verified compiler does not implement the pinned native run_linker timing contract.",
        )?;
        Ok(build)
    }

    pub(super) const fn arm_timeout(&self) -> u64 {
        self.manifest.arm_timeout_seconds
    }

    pub(super) const fn setup_allowance(&self) -> u64 {
        match self.manifest.prewarm_timeout_seconds {
            Some(seconds) => seconds,
            None => 0,
        }
    }

    pub(super) fn verify_source(&self, start: &Start, work: &Path, stage: &str) -> Result<()> {
        for (index, (arguments, expected)) in [
            (&["rev-parse", "--show-prefix"][..], Some("")),
            (
                &["rev-parse", "HEAD"][..],
                Some(self.manifest.revision.as_str()),
            ),
            (
                &[
                    "status",
                    "--porcelain=v1",
                    "--untracked-files=all",
                    "--ignore-submodules=none",
                ][..],
                Some(""),
            ),
            (&["ls-files", "-v", "-z"][..], None),
        ]
        .into_iter()
        .enumerate()
        {
            let mut args = vec![
                "--no-optional-locks".into(),
                "-C".into(),
                self.manifest.repository_root.as_os_str().to_owned(),
            ];
            args.extend(arguments.iter().map(OsString::from));
            let output = startup_process::run_strict_with_removed(
                self.git.as_os_str(),
                &args,
                work,
                &BTreeMap::new(),
                &self.removed,
                start.work()?.min(Duration::from_secs(15)),
                &work.join(format!("source-{stage}-{index}.log")),
            )?;
            require(
                output.code == 0
                    && expected.map_or_else(
                        || {
                            output
                                .stdout
                                .split_terminator('\0')
                                .all(|entry| entry.starts_with("H "))
                        },
                        |expected| output.stdout.trim() == expected,
                    ),
                "The broker timing checkout differs from the clean reviewed revision.",
            )?;
        }
        Ok(())
    }

    fn target(&self) -> PathBuf {
        self.manifest.target_directory.join("rust-lld")
    }

    fn selected_linker(&self, use_bald: bool) -> &Path {
        if use_bald {
            self.linker.path()
        } else {
            &self.manifest.rust_lld.path
        }
    }

    fn environment(
        &self,
        target: &Path,
        work: &Path,
        use_bald: bool,
    ) -> Result<BTreeMap<String, String>> {
        let config = self
            .manifest
            .repository_root
            .join(source_build::CARGO_CONFIG);
        let mut environment = source_build::portable_build_environment_with_linker(
            &config,
            |_| None,
            use_bald.then_some(&self.linker),
            target,
        )?;
        if use_bald {
            // Keep the existing trial's Bald cache/process environment, then restore
            // the common production flags for all Cargo dependency units.
            environment.extend(source_build::portable_build_environment(&config, |_| None)?);
        }
        let encoded = environment
            .get_mut("CARGO_ENCODED_RUSTFLAGS")
            .ok_or("Missing production target Rust flags.")?;
        *encoded = common_rustflags(encoded)?;
        let temp = work
            .parent()
            .ok_or("Missing broker timing scratch root.")?
            .join("tmp");
        environment.extend([
            ("RUSTC".into(), path_text(&self.manifest.rustc.path)?),
            ("CARGO_HOME".into(), path_text(&self.manifest.cargo_home)?),
            (
                "CARGO_TARGET_AARCH64_PC_WINDOWS_MSVC_LINKER".into(),
                path_text(&self.manifest.rust_lld.path)?,
            ),
            ("CARGO_BUILD_BUILD_DIR".into(), path_text(target)?),
            (
                "CARGO_BUILD_JOBS".into(),
                std::thread::available_parallelism()
                    .map_or(4, |count| count.get().clamp(4, 12))
                    .to_string(),
            ),
            ("CARGO_INCREMENTAL".into(), "0".into()),
            ("CARGO_CACHE_AUTO_CLEAN_FREQUENCY".into(), "never".into()),
            ("PATH".into(), self.search_path.clone()),
            ("LIB".into(), self.library_paths.clone()),
            ("TMP".into(), path_text(&temp)?),
            ("TEMP".into(), path_text(&temp)?),
        ]);
        Ok(environment)
    }

    fn cargo_args(
        &self,
        target: &Path,
        work: &Path,
        use_bald: bool,
        metadata: Option<&str>,
    ) -> Result<Vec<OsString>> {
        let subcommand = if metadata.is_some() { "rustc" } else { "build" };
        let mut args = cargo_base_args(
            subcommand,
            &self.manifest.repository_root,
            target,
            &self.manifest.rust_lld.path,
        )?;
        if let Some(metadata) = metadata {
            args.extend([
                "--message-format=json".into(),
                "--".into(),
                "-C".into(),
                format!("metadata={metadata}").into(),
                "-C".into(),
                format!("linker={}", path_text(self.selected_linker(use_bald))?).into(),
                "-Z".into(),
                "time-passes".into(),
                "-Z".into(),
                "time-passes-format=json".into(),
                "--print".into(),
                format!("link-args={}", path_text(&work.join(LINK_COMMAND))?).into(),
            ]);
            if use_bald {
                args.extend(["-C".into(), "link-arg=--no-fork".into()]);
            }
        }
        Ok(args)
    }

    fn cargo(
        &self,
        start: &Start,
        work: &Path,
        use_bald: bool,
        metadata: Option<&str>,
        timeout: u64,
    ) -> Result<startup_process::ProcessOutput> {
        fs::create_dir(work).map_err(|error| error.to_string())?;
        let target = self.target();
        external(&target)?;
        let environment = self.environment(&target, work, use_bald)?;
        let output = startup_process::run_strict_with_removed(
            self.manifest.cargo.path.as_os_str(),
            &self.cargo_args(&target, work, use_bald, metadata)?,
            work,
            &environment,
            &self.removed,
            start.work()?.min(Duration::from_secs(timeout)),
            &work.join("cargo.log"),
        )?;
        require(
            output.code == 0,
            &format!(
                "The supervised broker build failed: {}",
                output.failure_summary()
            ),
        )?;
        Ok(output)
    }

    pub(super) fn setup(&self, start: &Start, work: &Path, record: &mut Value) -> Result<()> {
        fs::create_dir(work.join("tmp")).map_err(|error| error.to_string())?;
        record["compatibilityReceiptSha256"] = json!(self.manifest.compatibility_receipt_sha256);
        record["cargoLockSha256"] = json!(self.manifest.cargo_lock_sha256);
        record["cargoConfigSha256"] = json!(self.manifest.cargo_config_sha256);
        record["cargoHomeConfigSha256"] = json!(self.manifest.cargo_home_config_sha256);
        record["cargoSha256"] = json!(self.manifest.cargo.sha256);
        record["rustcSha256"] = json!(self.manifest.rustc.sha256);
        record["rustLldSha256"] = json!(self.manifest.rust_lld.sha256);
        record["baldSha256"] = json!(self.manifest.bald.sha256);
        record["rustcRevision"] = json!(PINNED_RUSTC);
        record["verifiedGitSha256"] = json!(self.manifest.git.as_ref().map(|spec| &spec.sha256));
        record["sameObjectBytesEstablished"] = json!(false);
        record["linkerOverrideScope"] = json!("broker-final-binary-unit");
        record["configuredHostLinkerSha256"] = json!(self.manifest.rust_lld.sha256);
        record["sharedDependencySeedLinker"] = json!("rust-lld");
        record["prewarms"] = json!([]);
        record["seedCachesRetained"] = json!(true);
        if let Some(cap) = self.manifest.prewarm_timeout_seconds {
            let baseline = power(&start.power_before).ok_or("Unknown device power at setup.")?;
            require(
                start.work()? >= Duration::from_secs(cap + 4 * self.arm_timeout()),
                "The fixed seed and measured broker arms no longer fit.",
            )?;
            let before = host_cpu::power_snapshot();
            let outcome = if power(&before) == Some(baseline) {
                self.cargo(start, &work.join("prewarm-rust-lld"), false, None, cap)
                    .map(|_| ())
            } else {
                Err("Power changed before the fixed broker seed.".into())
            };
            let after = host_cpu::power_snapshot();
            record["prewarms"] = json!([{
                "linker":"rust-lld","powerBefore":before,"powerAfter":after,"succeeded":outcome.is_ok(),
            }]);
            outcome?;
            require(
                power(&after) == Some(baseline),
                "Power changed during the fixed broker seed.",
            )?;
        }
        let target = self.target();
        external(&target)?;
        ordinary_file(&target.join(TARGET).join("release").join(IMAGE)).map_err(|error| {
            format!("The shared broker lane needs a seed Release output before measuring: {error}")
        })?;
        Ok(())
    }

    pub(super) fn sample(
        &mut self,
        start: &Start,
        work: &Path,
        index: usize,
        use_bald: bool,
        record: &mut Value,
    ) -> Result<()> {
        // Pair-specific, target-only metadata forces the last unit through rustc;
        // both arms of each paired comparison receive the same value.
        let metadata = format!("bonsai_linker_{}_{}", start.run_id, index / 2 + 1);
        let output = self.cargo(start, work, use_bald, Some(&metadata), self.arm_timeout())?;
        record["jobEmpty"] = json!(true);
        record["exitCode"] = json!(output.code);
        record["elapsedNanoseconds"] = json!(
            u64::try_from(output.elapsed_through_owned_exit.as_nanos())
                .map_err(|_| "Invalid broker build duration.")?
        );
        let phase = linker_seconds(&output.stderr)?;
        require(
            phase <= output.elapsed_through_owned_exit.as_secs_f64(),
            "Reported linker time exceeds its complete Cargo arm.",
        )?;
        record["rustcRunLinkerSeconds"] = json!(phase);
        record["rustcMetadataPair"] = json!(metadata);
        let command = bounded_input::read_regular_file(
            &work.join(LINK_COMMAND),
            256 * 1024,
            "Oversized pinned linker command trace.",
        )?;
        verify_link_command(
            std::str::from_utf8(&command).map_err(|error| error.to_string())?,
            self.selected_linker(use_bald),
            use_bald,
        )?;
        record["rustcSelectedLinkerSha256"] = json!(if use_bald {
            &self.manifest.bald.sha256
        } else {
            &self.manifest.rust_lld.sha256
        });

        let expected_image = self.target().join(TARGET).join("release").join(IMAGE);
        artifact(&output.stdout, &expected_image)?;
        let (bytes, sha256) = linked_output(&expected_image, false, &|| start.work())?;
        let bound = pe_closure::bind_cargo_linker_output(
            LinkerArtifact {
                path: expected_image,
                bytes,
                sha256,
            },
            || start.work().map(|_| ()),
        )?;
        let linked = LinkerOutput {
            image: copy_artifact(bound.image, work, start)?,
            pdb: bound
                .pdb
                .map(|pdb| copy_artifact(pdb, work, start))
                .transpose()?,
        };
        record["output"] = json!(&linked);
        let lane = usize::from(use_bald);
        self.latest[lane] = Some(linked);
        if let [Some(baseline), Some(candidate)] = &self.latest {
            let parity = pe_closure::run(
                json!({"operation":"compare-linker-outputs", "baseline":baseline, "candidate":candidate}),
            )?;
            let passed = parity["passed"] == true;
            record["outputParity"] = parity;
            require(
                passed,
                "Measured broker outputs differ in native PE/PDB compatibility.",
            )?;
        }
        start.work()?;
        Ok(())
    }
}

fn linker_seconds(stderr: &str) -> Result<f64> {
    let mut selected = None;
    for line in stderr
        .lines()
        .filter_map(|line| line.strip_prefix("time: "))
    {
        let event: Value = super::parse(line.as_bytes())?;
        if event["pass"] == "run_linker" {
            let time = event["time"]
                .as_f64()
                .filter(|time| time.is_finite() && *time > 0.0)
                .ok_or("The broker link phase has an invalid duration.")?;
            require(
                selected.replace(time).is_none(),
                "The selected rustc unit produced multiple linker timing events.",
            )?;
        }
    }
    selected.ok_or_else(|| {
        "The selected rustc unit did not execute one timed linker invocation.".into()
    })
}

fn artifact(stdout: &str, expected: &Path) -> Result<()> {
    let mut binary = false;
    let mut complete = false;
    for line in stdout.lines().filter(|line| !line.is_empty()) {
        let event: Value = serde_json::from_str(line).map_err(|error| error.to_string())?;
        match event["reason"].as_str() {
            Some("compiler-artifact") => {
                let selected =
                    event["target"]["name"] == PACKAGE && event["target"]["kind"] == json!(["bin"]);
                if selected {
                    require(
                        !binary
                            && event["fresh"] == false
                            && event["executable"]
                                .as_str()
                                .is_some_and(|path| same_path(Path::new(path), expected)),
                        "The selected broker did not produce one fresh release binary.",
                    )?;
                    binary = true;
                } else {
                    require(
                        event["fresh"] == true,
                        "A measured broker arm rebuilt an unplanned dependency or build tool.",
                    )?;
                }
            }
            Some("build-finished") => {
                require(
                    !complete && event["success"] == true,
                    "The Cargo measurement completion event differs.",
                )?;
                complete = true;
            }
            _ => {}
        }
    }
    require(
        binary && complete,
        "Missing completed broker rebuild evidence.",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn broker_linker_timing_keeps_the_common_flags_without_a_competing_linker() -> Result<()> {
        let origin = "-C\u{1f}target-feature=+crt-static\u{1f}-Z\u{1f}threads=8\u{1f}-C\u{1f}linker=rust-lld\u{1f}-C\u{1f}linker-flavor=lld-link";
        assert_eq!(
            common_rustflags(origin)?,
            "-C\u{1f}target-feature=+crt-static\u{1f}-Z\u{1f}threads=8\u{1f}-C\u{1f}linker-flavor=lld-link"
        );
        for suffix in [
            "\u{1f}-Clinker=unexpected",
            "\u{1f}--codegen=linker=unexpected",
        ] {
            assert!(common_rustflags(&format!("{origin}{suffix}")).is_err());
        }
        Ok(())
    }

    #[test]
    fn broker_linker_timing_pins_host_lld_for_seed_and_measured_builds() -> Result<()> {
        let repository = Path::new("C:/checkout");
        let target = Path::new("C:/targets/rust-lld");
        let lld = Path::new(r"C:\Profil de l'utilisateur\outils\rust-lld.exe");
        for subcommand in ["build", "rustc"] {
            let args = cargo_base_args(subcommand, repository, target, lld)?;
            assert_eq!(
                args[..3],
                ["-Ztarget-applies-to-host", "-Zhost-config", subcommand]
            );
            let config = args
                .windows(2)
                .filter(|pair| pair[0] == "--config")
                .filter_map(|pair| pair[1].to_str())
                .filter(|value| value.starts_with("host."))
                .collect::<Vec<_>>()
                .join("\n");
            let config: toml::Table = config
                .parse()
                .map_err(|error: toml::de::Error| error.to_string())?;
            let host = &config["host"][TARGET];
            assert_eq!(host["linker"].as_str(), lld.to_str());
            assert_eq!(
                host["rustflags"].as_array().map(Vec::as_slice),
                Some(
                    ["-C", "linker-flavor=lld-link"]
                        .map(|arg| toml::Value::String(arg.into()))
                        .as_slice()
                )
            );
            assert!(args.windows(2).any(|pair| pair == ["--target", TARGET]));
        }
        Ok(())
    }

    #[test]
    fn broker_linker_timing_requires_the_compiler_reported_executable() -> Result<()> {
        let candidate = Path::new("C:/trial linker/bald-pe.exe");
        let baseline = Path::new("C:/pinned/rust-lld.exe");
        let trace = format!(
            "{:?} \"-flavor\" \"link\" \"--no-fork\" \"/DEBUG\"\n",
            candidate.as_os_str()
        );
        verify_link_command(&trace, candidate, true)?;
        assert!(verify_link_command(&trace, baseline, true).is_err());
        assert!(verify_link_command(&trace, candidate, false).is_err());
        assert!(verify_link_command(&format!("{trace}{trace}"), candidate, true).is_err());
        verify_link_command(
            &format!(
                "{:?} \"-flavor\" \"link\" \"/DEBUG\"\n",
                baseline.as_os_str()
            ),
            baseline,
            false,
        )
    }

    #[test]
    fn broker_linker_timing_requires_exactly_one_positive_pinned_event() -> Result<()> {
        let event = r#"time: {"pass":"run_linker","time":0.125,"rss_start":null,"rss_end":123}"#;
        assert!((linker_seconds(event)? - 0.125).abs() < f64::EPSILON);
        assert!(linker_seconds(&format!("{event}\n{event}")).is_err());
        assert!(linker_seconds(&event.replace("0.125", "0")).is_err());
        assert!(linker_seconds(&event.replace("run_linker", "link_binary")).is_err());
        Ok(())
    }

    #[test]
    fn broker_linker_timing_rejects_fresh_binary_or_cold_dependency() -> Result<()> {
        let expected = Path::new("C:/target/bonsai-broker.exe");
        let bin = json!({"reason":"compiler-artifact","target":{"name":PACKAGE,"kind":["bin"]},
            "fresh":false,"executable":"C:\\target\\bonsai-broker.exe"});
        let dependency = json!({"reason":"compiler-artifact","target":{"name":"serde","kind":["lib"]},"fresh":true});
        let done = json!({"reason":"build-finished","success":true});
        artifact(&format!("{dependency}\n{bin}\n{done}"), expected)?;
        let mut cold = dependency;
        cold["fresh"] = json!(false);
        assert!(artifact(&format!("{cold}\n{bin}\n{done}"), expected).is_err());
        let mut cached = bin;
        cached["fresh"] = json!(true);
        assert!(artifact(&format!("{cached}\n{done}"), expected).is_err());
        Ok(())
    }
}
