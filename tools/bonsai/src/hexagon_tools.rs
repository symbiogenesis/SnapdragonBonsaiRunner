//! Hosted preparation of source-bound Hexagon diagnostics and data-only SDK review.
//!
//! These operations never load DSP code, change trust or admit a runtime profile.

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::fs::{self, File, OpenOptions};
use std::io::{Read as _, Seek as _};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use bonsai_artifacts::{is_redirect, validate_external_path};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::hexagon_policy::{SOURCE_NAMES as NATIVE_INPUTS, TOOLCHAIN};
use crate::{Result, identity, startup_cache, startup_process};

mod device;
mod geniex_bench;
#[cfg(windows)]
mod model_device;
mod owner;
mod preflight;
mod prepare_model;
mod projection_build;
mod public_control;

const TARGET: &str = "aarch64-pc-windows-msvc";

#[derive(Deserialize)]
#[serde(
    tag = "operation",
    rename_all = "kebab-case",
    rename_all_fields = "camelCase",
    deny_unknown_fields
)]
enum Request {
    #[cfg(windows)]
    OwnerOperation {
        request: owner::Request,
    },
    PublicControl {
        request: public_control::Request,
    },
    PrepareModelControl {
        request: prepare_model::Request,
    },
    GeniexBenchPlan {
        #[serde(default)]
        artifacts: Option<geniex_bench::Artifacts>,
    },
    BuildDispatch {
        repository_directory: PathBuf,
        output_directory: PathBuf,
    },
    BuildPackedArtifact {
        repository_directory: PathBuf,
        gguf_source_directory: PathBuf,
        output_directory: PathBuf,
        #[serde(default)]
        build_target_directory: Option<PathBuf>,
    },
    SdkInventory {
        repository_directory: PathBuf,
        output_directory: PathBuf,
    },
    #[cfg(windows)]
    Device {
        request: device::Probe,
    },
    #[cfg(windows)]
    DeviceWorker {
        request: device::Probe,
    },
    #[cfg(windows)]
    ModelDevice {
        request: model_device::Request,
    },
    Preflight {
        #[serde(default)]
        package_path: Option<PathBuf>,
        #[serde(default)]
        output_path: Option<PathBuf>,
        maximum_seconds: u32,
    },
    PreflightWorker {
        #[serde(default)]
        package_path: Option<PathBuf>,
    },
}

struct Context {
    repo: PathBuf,
    output: PathBuf,
    revision: String,
    run: String,
    attempt: String,
    holds: Vec<File>,
    environment: BTreeMap<String, String>,
    linker: Value,
}

fn digits(text: &str, maximum: usize) -> bool {
    !text.is_empty() && text.len() <= maximum && text.bytes().all(|byte| byte.is_ascii_digit())
}

fn hosted() -> Result<(String, String, String)> {
    if !cfg!(all(windows, target_arch = "aarch64"))
        || std::env::var("GITHUB_ACTIONS").as_deref() != Ok("true")
        || std::env::var("RUNNER_ENVIRONMENT").as_deref() != Ok("github-hosted")
    {
        return Err("Hexagon preparation requires hosted Windows ARM64; owner-device fallback is unsupported.".into());
    }
    let revision = std::env::var("GITHUB_SHA").unwrap_or_default();
    let run = std::env::var("GITHUB_RUN_ID").unwrap_or_default();
    let attempt = std::env::var("GITHUB_RUN_ATTEMPT").unwrap_or_default();
    if !identity::is_lower_hex(&revision, 40) || !digits(&run, 32) || !digits(&attempt, 8) {
        return Err("Hosted Hexagon preparation requires exact source and run identities.".into());
    }
    Ok((revision, run, attempt))
}

fn plain(path: &Path) -> Result<()> {
    if !path.is_absolute() || path.to_string_lossy().contains(['%', '\0']) {
        return Err("Use expanded absolute Hexagon paths.".into());
    }
    #[cfg(windows)]
    {
        use std::path::{Component, Prefix};
        if !matches!(path.components().next(),Some(Component::Prefix(prefix)) if matches!(prefix.kind(),Prefix::Disk(_)))
            || path
                .to_string_lossy()
                .get(2..)
                .is_none_or(|tail| tail.contains(':'))
        {
            return Err(
                "Use expanded local drive paths without device syntax or alternate streams.".into(),
            );
        }
    }
    for ancestor in path.ancestors() {
        match fs::symlink_metadata(ancestor) {
            Ok(metadata) if is_redirect(&metadata) => {
                return Err("Hexagon paths cannot redirect.".into());
            }
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.to_string()),
        }
    }
    Ok(())
}

fn hold(path: &Path, maximum: u64) -> Result<(File, String)> {
    plain(path)?;
    let mut file = crate::bounded_input::open_regular_file(path)?;
    let length = file.metadata().map_err(|error| error.to_string())?.len();
    if length == 0 || length > maximum {
        return Err("Hexagon input exceeds its fixed file bound.".into());
    }
    let (_, digest) = identity::hash_reader_checked(&mut file, Some(length), None, &mut || Ok(()))?;
    file.rewind().map_err(|error| error.to_string())?;
    Ok((file, digest))
}

fn write_json(path: &Path, value: &Value) -> Result<()> {
    crate::bounded_input::write_pretty_json_new(path, value)
}

impl Context {
    fn new(repo: PathBuf, output: PathBuf) -> Result<Self> {
        let (revision, run, attempt) = hosted()?;
        plain(&repo)?;
        if !repo.join("tools/hexagon").is_dir() {
            return Err("Select the Runner repository root.".into());
        }
        validate_external_path(&output).map_err(|error| error.to_string())?;
        fs::create_dir(&output)
            .map_err(|_| "Hexagon output must be new external storage.".to_string())?;
        Ok(Self {
            repo,
            output,
            revision,
            run,
            attempt,
            holds: Vec::new(),
            environment: BTreeMap::from([("VSCMD_SKIP_SENDTELEMETRY".into(), "1".into())]),
            linker: Value::Null,
        })
    }
    fn digest(&mut self, path: &Path, maximum: u64) -> Result<String> {
        let (file, digest) = hold(path, maximum)?;
        self.holds.push(file);
        Ok(digest)
    }
    fn json(&mut self, path: &Path, maximum: u64) -> Result<Value> {
        let (mut file, _) = hold(path, maximum)?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)
            .map_err(|error| error.to_string())?;
        self.holds.push(file);
        crate::hexagon_policy::run(
            json!({"operation":"json", "json":String::from_utf8(bytes).map_err(|error| error.to_string())?}),
        )
    }
    fn run(
        &self,
        executable: &OsStr,
        args: &[OsString],
        seconds: u64,
        log: &Path,
    ) -> Result<startup_process::ProcessOutput> {
        let output = startup_process::run_strict(
            executable,
            args,
            &self.output,
            &self.environment,
            Duration::from_secs(seconds),
            log,
        )?;
        if output.code != 0 {
            return Err(format!(
                "Hexagon preparation failed; inspect {}",
                log.display()
            ));
        }
        Ok(output)
    }
    fn rustc(&mut self) -> Result<(PathBuf, String)> {
        let rustc = pinned_rustc()?;
        self.digest(&rustc, 256 * 1024 * 1024)?;
        let linker = pinned_linker(&rustc)?;
        self.linker = self.image(&linker, "rust-lld.exe", 256 * 1024 * 1024)?;
        self.environment
            .extend(crate::source_build::pinned_cargo_linker_environment(
                &linker,
            )?);
        let compiler = self.run(
            rustc.as_os_str(),
            &["-vV".into()],
            20,
            &self.output.join("compiler.txt"),
        )?;
        if !compiler
            .stdout
            .lines()
            .any(|line| line.trim_end() == "host: aarch64-pc-windows-msvc")
        {
            return Err("Pinned native compiler host differs.".into());
        }
        Ok((rustc, identity::sha256(compiler.stdout.as_bytes())))
    }
    fn input_set(&mut self, root: &Path, names: &[&str]) -> Result<Vec<Value>> {
        names
            .iter()
            .map(|name| {
                Ok(json!({"Name":name,"Sha256":self.digest(&root.join(name),4*1024*1024)?}))
            })
            .collect()
    }
    fn executable(&mut self, path: &Path, name: &str) -> Result<Value> {
        self.image(path, name, 64 * 1024 * 1024)
    }
    fn image(&mut self, path: &Path, name: &str, maximum_bytes: u64) -> Result<Value> {
        startup_cache::assert_arm64(path)?;
        let bytes = fs::metadata(path).map_err(|error| error.to_string())?.len();
        Ok(json!({"Name":name,"Bytes":bytes,"Sha256":self.digest(path,maximum_bytes)?}))
    }
}

pub(crate) fn pinned_rustc() -> Result<PathBuf> {
    let rustup = std::env::var_os("RUSTUP_HOME")
        .map_or_else(
            || std::env::var_os("USERPROFILE").map(|path| PathBuf::from(path).join(".rustup")),
            |path| Some(path.into()),
        )
        .ok_or("Rustup home is unavailable.")?;
    Ok(rustup
        .join("toolchains")
        .join(TOOLCHAIN)
        .join("bin/rustc.exe"))
}

pub(crate) fn pinned_linker(rustc: &Path) -> Result<PathBuf> {
    Ok(rustc
        .parent()
        .and_then(Path::parent)
        .ok_or("Pinned compiler has no toolchain root.")?
        .join("lib/rustlib/aarch64-pc-windows-msvc/bin/rust-lld.exe"))
}

fn linker_arguments(rustc: &Path) -> Result<[OsString; 4]> {
    // Use the same self-contained linker as packed-artifact preparation. MSVC's
    // default /DEBUG link can start a persistent PDB server; strict Job teardown
    // must still reject surviving children rather than exempting that helper.
    Ok([
        "-C".into(),
        format!("linker={}", pinned_linker(rustc)?.display()).into(),
        "-C".into(),
        "linker-flavor=lld-link".into(),
    ])
}

fn compile_arguments(manifest: &Path, rustc: &Path) -> Result<Vec<OsString>> {
    Ok([
        "--edition=2024",
        "--target",
        TARGET,
        "-C",
        "opt-level=2",
        "-C",
        "overflow-checks=yes",
        "-C",
        "link-arg=/MANIFEST:EMBED",
        "-C",
    ]
    .map(OsString::from)
    .into_iter()
    .chain([
        OsString::from(format!("link-arg=/MANIFESTINPUT:{}", manifest.display())),
        "-D".into(),
        "warnings".into(),
    ])
    .chain(linker_arguments(rustc)?)
    .collect())
}

#[expect(
    clippy::too_many_lines,
    reason = "The fixed hosted recipe retains all compiler/source/output identities through its three independent controls."
)]
fn dispatch(mut context: Context) -> Result<Value> {
    let manifest = context.repo.join("tools/hexagon/diagnostic.manifest");
    let manifest_digest = context.digest(&manifest, 65_536)?;
    let lock_digest = context.digest(
        &context.repo.join("config/hexagon-dispatch.lock.json"),
        1024 * 1024,
    )?;
    let source = context.repo.join("tools/hexagon/dispatch_fixture.rs");
    let source_digest = context.digest(&source, 1024 * 1024)?;
    let (rustc, compiler_digest) = context.rustc()?;
    let bundle = context.output.join("bundle");
    fs::create_dir(&bundle).map_err(|error| error.to_string())?;
    let compiled = context.output.join("hexagon-dispatch-fixture.exe");
    let mut args = compile_arguments(&manifest, &rustc)?;
    args.extend([
        source.into_os_string(),
        "-o".into(),
        compiled.clone().into_os_string(),
    ]);
    context.run(
        rustc.as_os_str(),
        &args,
        120,
        &context.output.join("dispatch-build.txt"),
    )?;
    let exe = bundle.join("hexagon-dispatch-fixture.exe");
    fs::copy(compiled, &exe).map_err(|error| error.to_string())?;
    let check = context.run(
        exe.as_os_str(),
        &["--self-test".into()],
        15,
        &context.output.join("dispatch-self-test.json"),
    )?;
    if check.stdout.len() > 65_536 || check.stderr.len() > 65_536 {
        return Err("Hexagon self-check exceeded its output contract.".into());
    }
    let exe_identity = context.executable(&exe, "hexagon-dispatch-fixture.exe")?;
    let receipt = json!({"SchemaVersion":1,"RunnerRevision":context.revision,"RunId":context.run,"RunAttempt":context.attempt,"RustToolchain":TOOLCHAIN,"Target":TARGET,"HostedBuild":true,"BuildEnvironment":context.environment,"Linker":context.linker,"CompilerIdentitySha256":compiler_digest,"SourceSha256":source_digest,"ManifestSha256":manifest_digest,"LockSha256":lock_digest,"Executable":exe_identity,"DeviceCodeLoaded":false,"DeviceExecutionQualified":false});
    write_json(&bundle.join("fixture-build.json"), &receipt)?;
    let native = context.output.join("native-rpc");
    let native_bundle = context.output.join("native-rpc-bundle");
    fs::create_dir(&native)
        .and_then(|()| fs::create_dir(&native_bundle))
        .map_err(|error| error.to_string())?;
    let native_source = context.repo.join("tools/hexagon/native_rpc");
    let sources = context.input_set(&native_source, NATIVE_INPUTS)?;
    let library = native.join("libhexagon_native_rpc.rlib");
    let query = native.join("native-hexagon-query.exe");
    let contract = native.join("native-hexagon-contract.exe");
    for (name, extra) in [
        (
            "library",
            vec![
                "--crate-type".into(),
                "lib".into(),
                "--crate-name".into(),
                "hexagon_native_rpc".into(),
                native_source.join("lib.rs").into_os_string(),
                "-o".into(),
                library.clone().into_os_string(),
            ],
        ),
        (
            "query",
            vec![
                native_source.join("query.rs").into_os_string(),
                "--extern".into(),
                format!("hexagon_native_rpc={}", library.display()).into(),
                "-o".into(),
                query.clone().into_os_string(),
            ],
        ),
        (
            "contract",
            vec![
                "--test".into(),
                native_source.join("lib.rs").into_os_string(),
                "-o".into(),
                contract.clone().into_os_string(),
            ],
        ),
    ] {
        let mut args = compile_arguments(&manifest, &rustc)?;
        args.extend(extra);
        context.run(
            rustc.as_os_str(),
            &args,
            120,
            &native.join(format!("{name}-build.txt")),
        )?;
    }
    context.run(
        query.as_os_str(),
        &["--self-test".into()],
        15,
        &native.join("self-test.json"),
    )?;
    context.run(
        contract.as_os_str(),
        &[],
        15,
        &native.join("contract-tests.txt"),
    )?;
    let exe_identity = context.executable(&query, "native-hexagon-query.exe")?;
    let native_receipt = json!({"SchemaVersion":1,"RunnerRevision":context.revision,"RunId":context.run,"RunAttempt":context.attempt,"RustToolchain":TOOLCHAIN,"Target":TARGET,"HostedBuild":true,"BuildEnvironment":context.environment,"Linker":context.linker,"CompilerIdentitySha256":compiler_digest,"SourceFiles":sources,"ManifestSha256":manifest_digest,"LockSha256":lock_digest,"Executable":exe_identity,"ExecutableSha256":exe_identity["Sha256"],"DeviceCodeLoaded":false,"DspCodeLoaded":false,"ProfileEligible":false});
    write_json(&native.join("native-build.json"), &native_receipt)?;
    fs::copy(query, native_bundle.join("native-hexagon-query.exe"))
        .and_then(|_| {
            fs::copy(
                native.join("native-build.json"),
                native_bundle.join("native-build.json"),
            )
        })
        .map_err(|error| error.to_string())?;
    let packed = context.output.join("packed-projection");
    fs::create_dir(&packed).map_err(|error| error.to_string())?;
    let packed_source = context.repo.join("tools/hexagon/packed_projection.rs");
    let source_digest = context.digest(&packed_source, 1024 * 1024)?;
    let packed_test = packed.join("packed-projection-contract.exe");
    let packed_inputs = context.input_set(
        &context.repo.join("tools/hexagon"),
        projection_build::INPUTS,
    )?;
    let mut args: Vec<OsString> = [
        "--edition=2024",
        "--target",
        TARGET,
        "--test",
        "-C",
        "opt-level=2",
        "-C",
        "overflow-checks=yes",
        "-D",
        "warnings",
    ]
    .map(Into::into)
    .into();
    args.extend(linker_arguments(&rustc)?);
    args.extend([
        packed_source.into_os_string(),
        "-o".into(),
        packed_test.clone().into_os_string(),
    ]);
    context.run(rustc.as_os_str(), &args, 120, &packed.join("build.txt"))?;
    context.run(
        packed_test.as_os_str(),
        &[],
        30,
        &packed.join("contract-tests.txt"),
    )?;
    let exe_identity = context.executable(&packed_test, "packed-projection-contract.exe")?;
    write_json(
        &packed.join("build.json"),
        &json!({"SchemaVersion":1,"RunnerRevision":context.revision,"RunId":context.run,"BuildEnvironment":context.environment,"Linker":context.linker,"CompilerIdentitySha256":compiler_digest,"Target":TARGET,"SourceSha256":source_digest,"SourceFiles":packed_inputs,"ExecutableSha256":exe_identity["Sha256"],"ExecutionBackend":"CPU-control-only","DspCodeLoaded":false,"ProfileEligible":false}),
    )?;
    projection_build::build(&mut context, &rustc, &manifest, &compiler_digest, &library)?;
    Ok(receipt)
}

fn packed_build_target(
    output: &Path,
    sources: [&Path; 2],
    supplied: Option<&Path>,
) -> Result<PathBuf> {
    let Some(target) = supplied else {
        return Ok(output.join("target"));
    };
    plain(target)?;
    validate_external_path(target).map_err(|error| error.to_string())?;
    let normalized = |path: &Path| -> Result<String> {
        #[cfg(windows)]
        if path.components().any(|component| {
            matches!(component, std::path::Component::Normal(part) if part.to_str().is_none_or(|part| part.ends_with(['.', ' ']) || part.contains('~')))
        }) {
            return Err("Cached build paths cannot use Windows trailing-dot, trailing-space or short-name aliases.".into());
        }
        let path: PathBuf = path.components().collect();
        Ok(path
            .to_str()
            .ok_or("Cached build paths must have unambiguous Unicode spelling.")?
            .replace('/', "\\")
            .trim_end_matches('\\')
            .to_uppercase())
    };
    let target_key = normalized(target)?;
    for path in [output, sources[0], sources[1]] {
        let key = normalized(path)?;
        if target_key == key
            || target_key.starts_with(&(key.clone() + "\\"))
            || key.starts_with(&(target_key.clone() + "\\"))
        {
            return Err(
                "Cached Cargo outputs must be separate from source and fresh Hexagon evidence."
                    .into(),
            );
        }
    }
    Ok(target.to_owned())
}

#[expect(
    clippy::too_many_lines,
    reason = "The source-bound extractor recipe retains exact dependency artifacts, compiler images and model-free controls together."
)]
fn packed_artifact(
    mut context: Context,
    gguf: &Path,
    build_target: Option<&Path>,
) -> Result<Value> {
    const PIN: &str = "7aca2251f09acb345d4afb53d5ce411f81017745";
    plain(gguf)?;
    let git = startup_process::resolve(OsStr::new("git.exe"))?;
    let git_query = |arguments: &[&str], log: &str| -> Result<String> {
        let mut args = vec![OsString::from("-C"), gguf.as_os_str().to_owned()];
        args.extend(arguments.iter().map(OsString::from));
        Ok(context
            .run(git.as_os_str(), &args, 10, &context.output.join(log))?
            .stdout
            .trim()
            .to_owned())
    };
    let root = git_query(&["rev-parse", "--show-toplevel"], "gguf-root.txt")?;
    if !Path::new(&root)
        .as_os_str()
        .to_string_lossy()
        .replace('/', "\\")
        .eq_ignore_ascii_case(&gguf.as_os_str().to_string_lossy().replace('/', "\\"))
        || git_query(&["rev-parse", "HEAD"], "gguf-revision.txt")? != PIN
        || !git_query(&["status", "--porcelain"], "gguf-status.txt")?.is_empty()
    {
        return Err("Prism must be the exact clean pinned GGUF checkout root.".into());
    }
    let (rustc, compiler_digest) = context.rustc()?;
    let bin = rustc.parent().ok_or("Missing compiler directory.")?;
    let cargo = bin.join("cargo.exe");
    let linker = pinned_linker(&rustc)?;
    let mut images = Vec::new();
    for path in [&cargo, &rustc, &linker] {
        let name = path
            .file_name()
            .and_then(OsStr::to_str)
            .ok_or("Invalid tool image name.")?;
        images.push(context.image(path, name, 256 * 1024 * 1024)?);
    }
    let source = context.repo.join("tools/hexagon/packed_artifact.rs");
    let source_digest = context.digest(&source, 4 * 1024 * 1024)?;
    let manifest = context.repo.join("tools/hexagon/diagnostic.manifest");
    let manifest_digest = context.digest(&manifest, 65_536)?;
    let lock_digest = context.digest(&gguf.join("Cargo.lock"), 16 * 1024 * 1024)?;
    let target = packed_build_target(&context.output, [&context.repo, gguf], build_target)?;
    let examples = gguf.join("tools/gguf/examples");
    fs::create_dir_all(&examples).map_err(|error| error.to_string())?;
    let example = examples.join("packed_artifact.rs");
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&example)
        .map_err(|error| error.to_string())?;
    let mut source_file = File::open(&source).map_err(|error| error.to_string())?;
    std::io::copy(&mut source_file, &mut file).map_err(|error| error.to_string())?;
    drop(file);
    if context.digest(&example, 4 * 1024 * 1024)? != source_digest {
        return Err("Temporary extractor differs from reviewed source.".into());
    }
    context.environment.extend(BTreeMap::from([
        // The pinned workspace lock names Runner before its repository rename.
        // Git resolves the old URL to the public repository at the same locked commit.
        ("CARGO_NET_GIT_FETCH_WITH_CLI".into(), "true".into()),
        ("GIT_CONFIG_COUNT".into(), "1".into()),
        (
            "GIT_CONFIG_KEY_0".into(),
            "url.https://github.com/symbiogenesis/SnapdragonBonsaiRunner.insteadOf".into(),
        ),
        (
            "GIT_CONFIG_VALUE_0".into(),
            "https://github.com/symbiogenesis/SwiftBonsai2Runner".into(),
        ),
        ("GIT_TERMINAL_PROMPT".into(), "0".into()),
        ("RUSTC".into(), rustc.to_string_lossy().into_owned()),
        ("RUSTC_WRAPPER".into(), String::new()),
        ("RUSTC_WORKSPACE_WRAPPER".into(), String::new()),
        (
            "CARGO_ENCODED_RUSTFLAGS".into(),
            [
                "-C".to_owned(),
                format!("linker={}", linker.display()),
                "-C".into(),
                "linker-flavor=lld-link".into(),
                "-C".into(),
                "link-arg=/MANIFEST:EMBED".into(),
                "-C".into(),
                format!("link-arg=/MANIFESTINPUT:{}", manifest.display()),
            ]
            .join("\u{1f}"),
        ),
        (
            "CARGO_TARGET_AARCH64_PC_WINDOWS_MSVC_LINKER".into(),
            linker.to_string_lossy().into_owned(),
        ),
    ]));
    let arguments: Vec<OsString> = vec![
        "--locked".into(),
        "--release".into(),
        "--no-default-features".into(),
        "--manifest-path".into(),
        gguf.join("Cargo.toml").into_os_string(),
        "--target-dir".into(),
        target.clone().into_os_string(),
        "-p".into(),
        "bonsai-gguf".into(),
        "--example".into(),
        "packed_artifact".into(),
    ];
    let mut build_arguments = vec![
        "build".into(),
        "--message-format=json-render-diagnostics".into(),
    ];
    build_arguments.extend(arguments.clone());
    let build = context.run(
        cargo.as_os_str(),
        &build_arguments,
        180,
        &context.output.join("extractor-build.txt"),
    )?;
    let mut executables = Vec::new();
    let mut dependencies = Vec::new();
    for line in build.stdout.lines().filter(|line| !line.is_empty()) {
        let message: Value = serde_json::from_str(line).map_err(|error| error.to_string())?;
        if message["reason"] != "compiler-artifact" {
            continue;
        }
        let kinds = message["target"]["kind"]
            .as_array()
            .ok_or("Cargo omitted target kind.")?;
        if message["target"]["name"] == "packed_artifact" && kinds.contains(&json!("example")) {
            if Path::new(
                message["manifest_path"]
                    .as_str()
                    .ok_or("Cargo omitted manifest path.")?,
            ) != gguf.join("tools/gguf/Cargo.toml")
            {
                return Err("Cargo compiled an unrelated extractor.".into());
            }
            executables.push(PathBuf::from(
                message["executable"]
                    .as_str()
                    .ok_or("Cargo omitted extractor executable.")?,
            ));
        }
        if kinds.contains(&json!("lib"))
            && [json!("bonsai_gguf"), json!("sha2")].contains(&message["target"]["name"])
        {
            for filename in message["filenames"]
                .as_array()
                .ok_or("Cargo omitted dependency files.")?
            {
                let path = PathBuf::from(filename.as_str().ok_or("Invalid Cargo artifact path.")?);
                if !path.starts_with(&target) {
                    return Err("Dependency artifact escaped owned target storage.".into());
                }
                dependencies.push(json!({"Crate":message["target"]["name"],"Name":path.file_name().map(|name| name.to_string_lossy()),"Sha256":context.digest(&path,256*1024*1024)?}));
            }
        }
    }
    if executables.len() != 1 || !executables[0].starts_with(&target) {
        return Err("The extractor executable is ambiguous or escaped its target.".into());
    }
    startup_cache::assert_arm64(&executables[0])?;
    let bundle = context.output.join("bundle");
    fs::create_dir(&bundle).map_err(|error| error.to_string())?;
    let exe = bundle.join("hexagon-packed-artifact.exe");
    fs::copy(&executables[0], &exe).map_err(|error| error.to_string())?;
    context.run(
        exe.as_os_str(),
        &["--self-test".into()],
        15,
        &context.output.join("self-test.txt"),
    )?;
    let mut test_arguments = vec!["test".into()];
    test_arguments.extend(arguments);
    test_arguments.extend([
        "--".into(),
        "--exact".into(),
        "tests::fixed_transform_sign_selection_and_malformed_control".into(),
    ]);
    let tested = context.run(
        cargo.as_os_str(),
        &test_arguments,
        120,
        &context.output.join("contract-tests.txt"),
    )?;
    if !tested.stdout.contains("test result: ok. 1 passed;") {
        return Err("The extraction contract must execute and pass exactly one named test.".into());
    }
    context.run(
        git.as_os_str(),
        &[
            "-C".into(),
            gguf.as_os_str().to_owned(),
            "diff".into(),
            "--exit-code".into(),
        ],
        10,
        &context.output.join("gguf-final-diff.txt"),
    )?;
    let executable = context.executable(&exe, "hexagon-packed-artifact.exe")?;
    let receipt = json!({"SchemaVersion":1,"RunnerRevision":context.revision,"RunId":context.run,"RunAttempt":context.attempt,"HostedBuild":true,"Target":TARGET,"RustToolchain":TOOLCHAIN,"GgufRevision":PIN,"GgufDefaultFeatures":false,"LinkerFlavor":"lld-link","ToolImages":images,"DependencyArtifacts":dependencies,"CompilerIdentitySha256":compiler_digest,"SourceSha256":source_digest,"AddedExampleSourceSha256":source_digest,"PinnedTrackedSourceUnchanged":true,"ManifestSha256":manifest_digest,"DependencyCargoLockSha256":lock_digest,"Executable":executable,"ModelLoaded":false,"DeviceCodeLoaded":false,"ProfileEligible":false});
    write_json(&bundle.join("artifact-build.json"), &receipt)?;
    Ok(receipt)
}

fn hold_pinned(path: &Path, bytes: u64, expected: &str) -> Result<File> {
    let (file, actual) = hold(path, bytes)?;
    if file.metadata().map_err(|error| error.to_string())?.len() != bytes || actual != expected {
        return Err("SDK input changed before acquiring its immutable file guard.".into());
    }
    Ok(file)
}

fn receive(context: &mut Context, pin: &Value, name: &str, seconds: u64) -> Result<PathBuf> {
    if name.is_empty()
        || name.len() > 128
        || !name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"_.-".contains(&byte))
    {
        return Err("Invalid bounded SDK filename.".into());
    }
    let bytes = pin["bytes"]
        .as_u64()
        .filter(|bytes| *bytes != 0)
        .ok_or("Invalid SDK byte pin.")?;
    let digest = pin["sha256"]
        .as_str()
        .filter(|digest| identity::is_lower_hex(digest, 64))
        .ok_or("Invalid SDK digest pin.")?;
    let url = pin["url"]
        .as_str()
        .filter(|url| url.starts_with("https://") && !url.contains(['\r', '\n']))
        .ok_or("SDK inputs require HTTPS.")?;
    let path = context.output.join(name);
    crate::startup_download::receive_with_timeout(
        url,
        &path,
        bytes,
        digest,
        &context.output,
        Duration::from_secs(seconds),
    )?;
    context.holds.push(hold_pinned(&path, bytes, digest)?);
    Ok(path)
}

fn sdk_inventory_report(
    context: &mut Context,
    source: &Path,
    pin_path: &Path,
    pin: &Value,
) -> Result<Value> {
    let source_digest = context.digest(source, 4 * 1024 * 1024)?;
    let pin_digest = context.digest(pin_path, 1024 * 1024)?;
    let supervisor = context.digest(
        &context.repo.join("tools/bonsai/src/hexagon_tools.rs"),
        4 * 1024 * 1024,
    )?;
    let functional = context.digest(
        &context
            .repo
            .join("tools/hexagon/sdk-reader/src/functional.rs"),
        4 * 1024 * 1024,
    )?;
    let archive_reader_sources = context.input_set(
        &context.repo.join("tools/hexagon/sdk-reader"),
        &[
            "Cargo.toml",
            "Cargo.lock",
            "src/main.rs",
            "src/inventory.rs",
            "src/functional.rs",
            "src/recipe.rs",
            "src/strict_json.rs",
        ],
    )?;
    let common_source = context.digest(
        &context.repo.join("tools/hexagon/sdk-reader/src/recipe.rs"),
        1024 * 1024,
    )?;
    Ok(
        json!({"SchemaVersion":1,"Kind":"hexagon-hosted-sdk-inventory","RunnerRevision":context.revision,"RunId":context.run,"RunAttempt":context.attempt,"HostedOnly":true,"Outcome":"pending","Stage":"reviewed-source-inputs","ElapsedMilliseconds":0,"SourceSha256":source_digest,"SupervisorSha256":supervisor,"PinSha256":pin_digest,"FunctionalReviewSourceSha256":functional,"RecipeReviewSourceSha256":common_source,"ArchiveReaderSources":archive_reader_sources,"ReviewedInputs":[],"Archive":pin["asset"],"InventoryReceiptSha256":null,"ArchiveReaderExecutable":null,"SdkCodeExecuted":false,"GeneratorExecuted":false,"GeneratedSourceUploaded":false,"ModelLoaded":false,"DeviceCodeLoaded":false,"ProfileEligible":false,"LicenseReview":"pending","GeneratorInvocationReviewed":false}),
    )
}

fn sdk_reader(context: &mut Context, rustc: &Path) -> Result<PathBuf> {
    let cargo = rustc
        .parent()
        .ok_or("Pinned compiler directory missing.")?
        .join("cargo.exe");
    context.digest(&cargo, 256 * 1024 * 1024)?;
    let target = context.output.join("sdk-reader-build");
    context.run(
        cargo.as_os_str(),
        &[
            "build".into(),
            "--locked".into(),
            "--release".into(),
            "--manifest-path".into(),
            context
                .repo
                .join("tools/hexagon/sdk-reader/Cargo.toml")
                .into_os_string(),
            "--target-dir".into(),
            target.clone().into_os_string(),
        ],
        360,
        &context.output.join("reader-build.txt"),
    )?;
    Ok(target.join("release/bonsai-sdk-reader.exe"))
}

fn sdk_inventory(mut context: Context) -> Result<Value> {
    let clock = Instant::now();
    let review = context.output.join("review");
    fs::create_dir(&review).map_err(|error| error.to_string())?;
    let pin_path = context.repo.join("tools/hexagon/sdk-inventory.lock.json");
    let source = context
        .repo
        .join("tools/hexagon/sdk-reader/src/inventory.rs");
    let pin = context.json(&pin_path, 1024 * 1024)?;
    if pin["schemaVersion"] != 1
        || pin["generatorExecutionAllowed"] != false
        || pin["deviceExecutionAllowed"] != false
        || pin["profileEligible"] != false
        || pin["asset"]["filename"] != "hexagon-sdk-v6.7.0.0-arm64-wos.tar.xz"
        || pin["asset"]["bytes"] != 900_461_020_u64
        || pin["asset"]["sha256"]
            != "9eb256cc7b102f721365151a470a33980069a18b9209e1d56a6d2fa430369759"
        || pin["asset"]["url"]
            != "https://github.com/snapdragon-toolchain/hexagon-sdk/releases/download/v6.7.0.0/hexagon-sdk-v6.7.0.0-arm64-wos.tar.xz"
    {
        return Err("Reviewed SDK archive or data-only boundary changed.".into());
    }
    let mut report = sdk_inventory_report(&mut context, &source, &pin_path, &pin)?;
    let result = (|| -> Result<()> {
        let (rustc, compiler_digest) = context.rustc()?;
        context.environment.extend(BTreeMap::from([
            ("RUSTC".into(), rustc.to_string_lossy().into_owned()),
            ("RUSTUP_TOOLCHAIN".into(), TOOLCHAIN.into()),
            ("RUSTC_WRAPPER".into(), String::new()),
            ("RUSTC_WORKSPACE_WRAPPER".into(), String::new()),
            (
                "CARGO_ENCODED_RUSTFLAGS".into(),
                "-C\u{1f}target-feature=+crt-static".into(),
            ),
        ]));
        report["CompilerIdentitySha256"] = json!(compiler_digest);
        report["RustToolchain"] = json!(TOOLCHAIN);
        let inputs = pin["reviewedInputs"]
            .as_array()
            .filter(|inputs| inputs.len() <= 32)
            .ok_or("Invalid SDK reviewed input set.")?;
        for input in inputs {
            let name = input["name"].as_str().ok_or("SDK input name missing.")?;
            if input["bytes"]
                .as_u64()
                .is_none_or(|bytes| bytes == 0 || bytes > 1024 * 1024)
            {
                return Err("SDK reviewed source exceeds its fixed bound.".into());
            }
            receive(&mut context, input, name, 30)?;
            report["ReviewedInputs"].as_array_mut().ok_or("Invalid SDK report.")?.push(json!({"Name":name,"Url":input["url"],"Bytes":input["bytes"],"Sha256":input["sha256"]}));
        }
        report["Stage"] = json!("sdk-archive-download");
        let archive_name = pin["asset"]["filename"]
            .as_str()
            .ok_or("SDK archive name missing.")?;
        let archive = receive(&mut context, &pin["asset"], archive_name, 240)?;
        let reader = sdk_reader(&mut context, &rustc)?;
        report["ArchiveReaderExecutable"] = context.executable(&reader, "bonsai-sdk-reader.exe")?;
        report["Stage"] = json!("sdk-data-only-inventory");
        let inventory = review.join("sdk-inventory.json");
        let output = context.run(
            reader.as_os_str(),
            &[
                "inventory".into(),
                archive.into_os_string(),
                pin_path.into_os_string(),
                inventory.clone().into_os_string(),
                context.output.clone().into_os_string(),
            ],
            360,
            &context.output.join("inventory.txt"),
        )?;
        if output.stdout.len() > 4096 || output.stderr.len() > 65_536 {
            return Err("SDK inventory exceeded its fixed process output contract.".into());
        }
        report["InventoryReceiptSha256"] = json!(context.digest(&inventory, 1024 * 1024)?);
        report["Stage"] = json!("sdk-data-only-inventory-complete");
        report["Outcome"] = json!("inventoried-generation-pending");
        Ok(())
    })();
    report["ElapsedMilliseconds"] = json!(clock.elapsed().as_millis());
    write_json(&review.join("host.json"), &report)?;
    result.map(|()| report)
}

/// Prepare Hexagon controls and data-only external benchmark plans.
///
/// # Errors
/// Rejects unadmitted device operations, mutable identities, unsafe paths,
/// changed pins, failed bounded children and incomplete source-bound build receipts.
pub fn run(request: Value) -> Result<Value> {
    match serde_json::from_value(request).map_err(|error| error.to_string())? {
        #[cfg(windows)]
        Request::OwnerOperation { request } => owner::run(&request),
        Request::PublicControl { request } => public_control::run(&request),
        Request::PrepareModelControl { request } => prepare_model::run(&request),
        Request::GeniexBenchPlan { artifacts } => geniex_bench::plan(artifacts.as_ref()),
        Request::BuildDispatch {
            repository_directory,
            output_directory,
        } => dispatch(Context::new(repository_directory, output_directory)?),
        Request::BuildPackedArtifact {
            repository_directory,
            gguf_source_directory,
            output_directory,
            build_target_directory,
        } => packed_artifact(
            Context::new(repository_directory, output_directory)?,
            &gguf_source_directory,
            build_target_directory.as_deref(),
        ),
        Request::SdkInventory {
            repository_directory,
            output_directory,
        } => sdk_inventory(Context::new(repository_directory, output_directory)?),
        #[cfg(windows)]
        Request::Device { request } => device::supervise(&request),
        #[cfg(windows)]
        Request::DeviceWorker { request } => device::worker(&request),
        #[cfg(windows)]
        Request::ModelDevice { request } => model_device::run(&request),
        Request::Preflight {
            package_path,
            output_path,
            maximum_seconds,
        } => preflight::supervise(package_path.as_deref(), output_path, maximum_seconds),
        Request::PreflightWorker { package_path } => preflight::inventory(package_path.as_deref()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    fn hexagon_hosted_compiler_closes_its_owned_process_tree() -> Result<()> {
        let scratch = std::env::temp_dir().join(format!(
            "bonsai-hexagon-linker-test-{}",
            startup_process::unique()
        ));
        fs::create_dir(&scratch).map_err(|error| error.to_string())?;
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../hexagon");
        let rustc = pinned_rustc()?;
        let executable = scratch.join("hexagon-dispatch-fixture.exe");
        let mut arguments = compile_arguments(&root.join("diagnostic.manifest"), &rustc)?;
        arguments.extend([
            root.join("dispatch_fixture.rs").into_os_string(),
            "-o".into(),
            executable.clone().into_os_string(),
        ]);
        let compiled = startup_process::run_strict(
            rustc.as_os_str(),
            &arguments,
            &scratch,
            &BTreeMap::new(),
            Duration::from_secs(120),
            &scratch.join("build.txt"),
        )?;
        assert_eq!(compiled.code, 0, "{}", compiled.stderr);
        startup_cache::assert_arm64(&executable)?;
        let checked = startup_process::run_strict(
            executable.as_os_str(),
            &["--self-test".into()],
            &scratch,
            &BTreeMap::new(),
            Duration::from_secs(15),
            &scratch.join("self-test.json"),
        )?;
        assert_eq!(checked.code, 0, "{}", checked.stderr);
        let receipt: Value =
            serde_json::from_str(&checked.stdout).map_err(|error| error.to_string())?;
        assert_eq!(receipt["Outcome"], "passed");
        assert_eq!(receipt["SelfTest"], true);
        assert_eq!(receipt["ModelLoaded"], false);
        fs::remove_dir_all(scratch).map_err(|error| error.to_string())
    }

    #[test]
    fn hosted_operations_reject_without_creating_output() {
        if hosted().is_ok() {
            return;
        }
        for operation in ["build-dispatch", "build-packed-artifact", "sdk-inventory"] {
            assert!(run(json!({"operation":operation,"repositoryDirectory":"relative","outputDirectory":"relative","ggufSourceDirectory":"relative"})).is_err());
        }
    }
    #[test]
    fn hexagon_cached_build_target_keeps_source_and_evidence_separate() -> Result<()> {
        // This contract only inspects paths. Hosted TEMP can use an 8.3 alias;
        // keep the valid cases alias-free while testing alias rejection below.
        #[cfg(windows)]
        let root = PathBuf::from(r"C:\bonsai-hexagon-target-contract");
        #[cfg(not(windows))]
        let root = std::env::temp_dir().join("bonsai-hexagon-target-contract");
        let output = root.join("evidence");
        let repo = root.join("runner");
        let gguf = root.join("prism");
        let sources = [repo.as_path(), gguf.as_path()];
        assert_eq!(
            packed_build_target(&output, sources, None)?,
            output.join("target")
        );
        let target = root.join("cargo");
        assert_eq!(
            packed_build_target(&output, sources, Some(&target))?,
            target
        );
        for path in [
            &root,
            &output,
            &output.join("target"),
            &repo,
            &gguf,
            &repo.join("target"),
        ] {
            assert!(packed_build_target(&output, sources, Some(path)).is_err());
        }
        assert!(packed_build_target(&output, sources, Some(Path::new("relative"))).is_err());
        let parent = root.join("cargo").join("..").join("escape");
        assert!(packed_build_target(&output, sources, Some(&parent)).is_err());
        assert!(packed_build_target(&output, sources, Some(&output.join("."))).is_err());
        #[cfg(windows)]
        for alias in [
            output.to_string_lossy().to_uppercase(),
            output.to_string_lossy().replace('\\', "\\\\"),
            format!("{}.cargo\\..", output.display()),
        ] {
            assert!(packed_build_target(&output, sources, Some(Path::new(&alias))).is_err());
        }
        #[cfg(windows)]
        for alias in ["evidence.", "evidence ", "EVIDEN~1"] {
            let alias = root.join(alias);
            assert!(packed_build_target(&output, sources, Some(&alias)).is_err());
            assert!(packed_build_target(&alias, sources, Some(&target)).is_err());
            assert!(packed_build_target(&output, [&alias, &gguf], Some(&target)).is_err());
        }
        Ok(())
    }

    #[test]
    fn hexagon_cached_build_target_is_an_optional_typed_request_field() -> Result<()> {
        let mut request = json!({
            "operation":"build-packed-artifact", "repositoryDirectory":"C:/runner",
            "ggufSourceDirectory":"C:/prism", "outputDirectory":"C:/evidence"
        });
        assert!(matches!(
            serde_json::from_value::<Request>(request.clone()).map_err(|error| error.to_string())?,
            Request::BuildPackedArtifact {
                build_target_directory: None,
                ..
            }
        ));
        request["buildTargetDirectory"] = json!("C:/cargo");
        assert!(matches!(
            serde_json::from_value::<Request>(request.clone()).map_err(|error| error.to_string())?,
            Request::BuildPackedArtifact {
                build_target_directory: Some(_),
                ..
            }
        ));
        request["buildTargetDirectory"] = json!(123);
        assert!(serde_json::from_value::<Request>(request).is_err());
        Ok(())
    }

    #[test]
    fn retained_sdk_inputs_recheck_exact_pins() -> Result<()> {
        let directory = std::env::temp_dir().join(format!(
            "bonsai-hexagon-sdk-guard-test-{}",
            startup_process::unique()
        ));
        fs::create_dir(&directory).map_err(|error| error.to_string())?;
        let path = directory.join("input.bin");
        fs::write(&path, [1, 2, 3]).map_err(|error| error.to_string())?;
        let expected = identity::sha256(&[1, 2, 3]);
        drop(hold_pinned(&path, 3, &expected)?);
        assert!(hold_pinned(&path, 4, &expected).is_err());
        fs::write(&path, [3, 2, 1]).map_err(|error| error.to_string())?;
        assert!(hold_pinned(&path, 3, &expected).is_err());
        fs::remove_dir_all(&directory).map_err(|error| error.to_string())?;
        Ok(())
    }

    #[test]
    fn identities_reject_coercions_and_extra_fields() {
        assert!(!digits("123x", 32));
        assert!(!digits("", 32));
        assert!(serde_json::from_value::<Request>(json!({"operation":"build-dispatch","repositoryDirectory":"C:/repo","outputDirectory":"C:/out","deviceExecutionAllowed":true})).is_err());
    }
}
