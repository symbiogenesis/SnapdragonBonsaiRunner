//! Hosted Windows ABI controls and retained independent public-wire replay.
#[cfg(any(windows, test))]
use super::{hold, plain};
use crate::Result;
#[cfg(any(windows, test))]
use crate::{bounded_input, hexagon_policy, identity as ids, startup_process};
use serde::Deserialize;
use serde_json::Value;
#[cfg(any(windows, test))]
use serde_json::json;
use std::path::PathBuf;
#[cfg(any(windows, test))]
use std::{
    collections::BTreeMap,
    fs::{self, File},
    path::Path,
};
#[cfg(windows)]
use std::{
    ffi::OsString,
    time::{Duration, Instant},
};

#[cfg(windows)]
mod process;
#[cfg(any(windows, test))]
mod retained;
#[cfg(any(windows, test))]
mod windows;
#[cfg(any(windows, test))]
mod wire;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
#[cfg_attr(
    not(windows),
    expect(
        dead_code,
        reason = "The request keeps the same wire fields when the host cannot execute the control."
    )
)]
pub(super) struct Request {
    operation: String,
    repository_directory: PathBuf,
    output_directory: PathBuf,
    rustc: PathBuf,
}

fn require(valid: bool, message: &str) -> Result<()> {
    if valid {
        Ok(())
    } else {
        Err(message.to_owned())
    }
}
#[cfg(any(windows, test))]
fn string<'a>(value: &'a Value, name: &str) -> Result<&'a str> {
    value[name]
        .as_str()
        .ok_or_else(|| format!("Missing string field: {name}"))
}
#[cfg(any(windows, test))]
fn list<'a>(value: &'a Value, name: &str) -> Result<&'a [Value]> {
    value[name]
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| format!("Missing array field: {name}"))
}
#[cfg(any(windows, test))]
fn identity(path: &Path) -> Result<Value> {
    let (file, digest) = hold(path, 512 * 1024 * 1024)?;
    Ok(
        json!({"name":path.file_name().and_then(|s|s.to_str()).ok_or("Invalid input filename.")?,"bytes":file.metadata().map_err(|error|error.to_string())?.len(),"sha256":digest}),
    )
}
#[cfg(any(windows, test))]
fn store_input(path: &Path, bytes: &[u8]) -> Result<Value> {
    {
        let mut output = fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(path)
            .map_err(|error| error.to_string())?;
        std::io::Write::write_all(&mut output, bytes).map_err(|error| error.to_string())?;
        output.sync_all().map_err(|error| error.to_string())?;
    }
    // Identity intake denies writers on Windows. Close our own writer first;
    // weakening sharing would permit mutation during the retained hash read.
    let stored = identity(path)?;
    require(
        stored["bytes"] == bytes.len() && stored["sha256"] == ids::sha256(bytes),
        "Stored public input differs from the verified download.",
    )?;
    Ok(stored)
}
#[cfg(any(windows, test))]
fn pinned(path: &Path, expected: &Value) -> Result<Value> {
    let actual = identity(path)?;
    require(
        actual["bytes"] == expected["bytes"] && actual["sha256"] == expected["sha256"],
        "Input differs from exact reviewed identity.",
    )?;
    Ok(actual)
}
#[cfg(any(windows, test))]
fn read(path: &Path, maximum: u64) -> Result<Vec<u8>> {
    plain(path)?;
    bounded_input::read(File::open(path).map_err(|e| e.to_string())?, maximum)
        .map_err(|e| e.into_message("Public control input exceeds byte bound."))
}
#[cfg(any(windows, test))]
fn json_file(path: &Path, maximum: u64) -> Result<Value> {
    hexagon_policy::data_json_with_limit(
        std::str::from_utf8(&read(path, maximum)?).map_err(|e| e.to_string())?,
        usize::try_from(maximum).map_err(|error| error.to_string())?,
    )
}
#[cfg(windows)]
fn save(path: &Path, value: &Value) -> Result<()> {
    let encoded = serde_json::to_vec_pretty(value).map_err(|e| e.to_string())?;
    require(
        encoded.len() <= 2 * 1024 * 1024,
        "Public control receipt exceeds byte bound.",
    )?;
    fs::write(path, encoded).map_err(|e| e.to_string())
}
#[cfg(windows)]
fn copy(original: &Path, destination: &Path) -> Result<Value> {
    identity(original)?;
    fs::copy(original, destination).map_err(|e| e.to_string())?;
    identity(destination)
}
#[cfg(windows)]
fn directory(path: &Path) -> Result<()> {
    fs::create_dir(path).map_err(|e| e.to_string())
}
#[cfg(any(windows, test))]
fn fields_equal(left: &Value, right: &Value, fields: &[&str]) -> Result<()> {
    for field in fields {
        require(
            left.get(*field)
                .is_some_and(|value| right.get(*field) == Some(value)),
            "Independent public capture fields differ.",
        )?;
    }
    Ok(())
}
#[cfg(any(windows, test))]
fn flags_false(value: &Value, names: &[&str]) -> Result<()> {
    for name in names {
        require(
            value[*name] == false,
            "Public control cannot grant independent SDK/device/profile authority.",
        )?;
    }
    Ok(())
}

#[cfg(windows)]
struct Control {
    root: PathBuf,
    output: PathBuf,
    review: PathBuf,
    deadline: Instant,
    environment: BTreeMap<String, String>,
    removed: Vec<String>,
    commands: Vec<Value>,
}

#[cfg(windows)]
const REMOVED_ENVIRONMENT: &[&str] = &[
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "ACTIONS_RUNTIME_TOKEN",
    "ACTIONS_ID_TOKEN_REQUEST_TOKEN",
    "ACTIONS_ID_TOKEN_REQUEST_URL",
    "GHC_PACKAGE_PATH",
    "GHC_ENVIRONMENT",
    "GHC_OPTIONS",
    "CABAL_CONFIG",
    "CABAL_DIR",
    "CABAL_BUILDDIR",
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "GCC_EXEC_PREFIX",
    "COMPILER_PATH",
    "LIBRARY_PATH",
    "CPATH",
    "C_INCLUDE_PATH",
    "CPLUS_INCLUDE_PATH",
    "CFLAGS",
    "CPPFLAGS",
    "LDFLAGS",
    // Do not let inherited MSVC driver/linker options change the fixed
    // compile-only C control or the separately owned LLD link.
    "CL",
    "_CL_",
    "LINK",
    "_LINK_",
];

#[cfg(windows)]
impl Control {
    fn provenance(&self, report: &mut Value) -> Result<()> {
        let names = [
            "tools/bonsai/Cargo.toml",
            "Cargo.lock",
            "tools/bonsai/src/hexagon_tools.rs",
            "tools/bonsai/src/hexagon_tools/public_control/mod.rs",
            "tools/bonsai/src/hexagon_tools/public_control/process.rs",
            "tools/bonsai/src/hexagon_tools/public_control/retained.rs",
            "tools/bonsai/src/hexagon_tools/public_control/windows.rs",
            "tools/bonsai/src/hexagon_tools/public_control/wire.rs",
            "tools/bonsai/src/https_transfer.rs",
        ];
        let sources = names
            .iter()
            .map(|name| {
                let mut value = identity(&self.root.join(name))?;
                value["path"] = json!(name);
                Ok(value)
            })
            .collect::<Result<Vec<_>>>()?;
        report["nativeControlSources"] = json!(sources);
        report["nativeSupervisor"] =
            identity(&std::env::current_exe().map_err(|error| error.to_string())?)?;
        Ok(())
    }
    fn new(request: &Request, seconds: u64) -> Result<Self> {
        for (name, length) in [
            ("GITHUB_SHA", 40),
            ("GITHUB_RUN_ID", 32),
            ("GITHUB_RUN_ATTEMPT", 8),
        ] {
            let value = std::env::var(name).unwrap_or_default();
            require(
                if name == "GITHUB_SHA" {
                    ids::is_lower_hex(&value, length)
                } else {
                    !value.is_empty()
                        && value.len() <= length
                        && value.bytes().all(|b| b.is_ascii_digit())
                },
                "Exact hosted source/run identity required.",
            )?;
        }
        plain(&request.repository_directory)?;
        plain(&request.output_directory)?;
        bonsai_artifacts::validate_external_path(&request.output_directory)
            .map_err(|e| e.to_string())?;
        let scratch = std::env::var_os("RUNNER_TEMP")
            .map(PathBuf::from)
            .ok_or("Hosted scratch unavailable.")?;
        require(
            request.output_directory.starts_with(scratch),
            "Select a new output directory inside hosted scratch.",
        )?;
        directory(&request.output_directory)?;
        let review = request.output_directory.join("review");
        directory(&review)?;
        let removed = REMOVED_ENVIRONMENT
            .iter()
            .map(|name| (*name).to_owned())
            .collect();
        Ok(Self {
            root: request.repository_directory.clone(),
            output: request.output_directory.clone(),
            review,
            deadline: Instant::now() + Duration::from_secs(seconds),
            // The native supervisor inherits system/profile variables and removes
            // selected names before applying compiler-specific overrides.
            environment: BTreeMap::new(),
            removed,
            commands: Vec::new(),
        })
    }
    fn source(&self, name: &str) -> PathBuf {
        self.root.join("tools/hexagon").join(name)
    }
    fn command(
        &mut self,
        name: &str,
        arguments: Vec<OsString>,
        directory: &Path,
        seconds: u64,
        expected_failure: bool,
    ) -> Result<String> {
        self.command_until(
            name,
            arguments,
            directory,
            Instant::now() + Duration::from_secs(seconds),
            expected_failure,
        )
    }
    fn command_until(
        &mut self,
        name: &str,
        arguments: Vec<OsString>,
        directory: &Path,
        command_deadline: Instant,
        expected_failure: bool,
    ) -> Result<String> {
        require(
            !arguments.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'),
            "Invalid fixed hosted command.",
        )?;
        let reserve = self
            .deadline
            .checked_sub(Duration::from_secs(15))
            .ok_or("Invalid aggregate deadline.")?;
        let deadline = reserve.min(command_deadline);
        require(
            deadline > Instant::now(),
            "Aggregate hosted source allowance exhausted.",
        )?;
        let executable = startup_process::resolve(&arguments[0])?;
        let mut record = json!({"name":name,"arguments":arguments.iter().map(|s|s.to_string_lossy()).collect::<Vec<_>>(),"completed":false});
        let command_arguments = arguments.into_iter().skip(1).collect::<Vec<_>>();
        let result = process::run(
            &process::Spec {
                executable: &executable,
                arguments: &command_arguments,
                directory,
                environment: &self.environment,
                removed: &self.removed,
                stdout: &self.review.join(format!("{name}.log")),
                stderr: &self.review.join(format!("{name}.stderr.log")),
                deadline,
            },
            &mut record,
        );
        let valid = record["exitCode"]
            .as_i64()
            .is_some_and(|code| (code == 0) != expected_failure);
        self.commands.push(record);
        let output = result?;
        require(valid, "Hosted command outcome differed from fixed control.")?;
        Ok(output)
    }
    fn run(&mut self, name: &str, arguments: Vec<OsString>, seconds: u64) -> Result<String> {
        self.command(name, arguments, &self.output.clone(), seconds, false)
    }
    fn run_until(
        &mut self,
        name: &str,
        arguments: Vec<OsString>,
        deadline: Instant,
    ) -> Result<String> {
        self.command_until(name, arguments, &self.output.clone(), deadline, false)
    }
    fn receive(&self, pin: &Value, directory: &Path, maximum: u64) -> Result<Value> {
        let name = string(pin, "name")?;
        let url = string(pin, "url")?;
        let size = pin["bytes"]
            .as_u64()
            .filter(|size| *size > 0 && *size <= maximum)
            .ok_or("Invalid bounded public byte pin.")?;
        require(
            !name.is_empty()
                && name.len() <= 128
                && name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
                && url.starts_with("https://raw.githubusercontent.com/"),
            "Invalid reviewed public-source download.",
        )?;
        let path = directory.join(name);
        let timeout = self
            .deadline
            .saturating_duration_since(Instant::now())
            .min(Duration::from_secs(30));
        require(
            !timeout.is_zero(),
            "Public download aggregate allowance exhausted.",
        )?;
        let response = crate::https_transfer::metadata_no_redirects(url, timeout, size)?;
        require(
            response.status == 200
                && u64::try_from(response.body.len()).map_err(|e| e.to_string())? == size
                && pin["sha256"] == ids::sha256(&response.body),
            "Public input differs from exact byte/digest pin.",
        )?;
        let mut result = store_input(&path, &response.body)?;
        result["url"] = json!(url);
        Ok(result)
    }
}

pub(super) fn run(request: &Request) -> Result<Value> {
    const WRONG_HOST: &str = "Hosted public compiler target differs from its independent lane.";
    match request.operation.as_str() {
        "windows-abi" => {
            require(
                std::env::var("GITHUB_ACTIONS").as_deref() == Ok("true")
                    && std::env::var("RUNNER_ENVIRONMENT").as_deref() == Ok("github-hosted"),
                "Public compiler controls require hosted execution; owner fallback is unsupported.",
            )?;
            #[cfg(windows)]
            {
                require(cfg!(target_arch = "aarch64"), WRONG_HOST)?;
                windows::run(request)
            }
            #[cfg(not(windows))]
            Err(WRONG_HOST.into())
        }
        "public-qaic" => Err(
            "Public QAIC generation is retired; use the retained independent wire replay.".into(),
        ),
        _ => Err("Unknown public compiler control.".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn retired_public_qaic_generation_rejects_before_intake() -> Result<()> {
        let request: Request = serde_json::from_value(json!({
            "operation":"public-qaic", "repositoryDirectory":"missing-source",
            "outputDirectory":"missing-output", "rustc":"missing-compiler"
        }))
        .map_err(|error| error.to_string())?;
        assert_eq!(
            run(&request),
            Err(
                "Public QAIC generation is retired; use the retained independent wire replay."
                    .into()
            )
        );
        Ok(())
    }
    #[test]
    fn public_input_writer_closes_before_guarded_identity() -> Result<()> {
        let path = std::env::temp_dir().join(format!(
            "Bonsai-Public-Input-{}.h",
            startup_process::unique()
        ));
        let bytes = b"reviewed public ABI header\n";
        let result = (|| {
            let received = store_input(&path, bytes)?;
            assert_eq!(received["bytes"], bytes.len());
            assert_eq!(received["sha256"], ids::sha256(bytes));
            assert!(store_input(&path, b"replacement").is_err());
            assert_eq!(fs::read(&path).map_err(|error| error.to_string())?, bytes);
            Ok(())
        })();
        fs::remove_file(&path).map_err(|error| error.to_string())?;
        result
    }
    #[cfg(windows)]
    #[test]
    fn windows_compiler_child_inherits_profile_and_rejects_mixed_case_credential_reintroduction()
    -> Result<()> {
        let root = std::env::temp_dir().join(format!(
            "Bonsai-Compiler-Environment-{}",
            startup_process::unique()
        ));
        directory(&root)?;
        let result = (|| {
            let environment =
                BTreeMap::from([("BONSAI_HEXAGON_ENV_FIXTURE".into(), "expected".into())]);
            let removed = REMOVED_ENVIRONMENT
                .iter()
                .map(|name| (*name).to_owned())
                .collect::<Vec<_>>();
            let executable = startup_process::resolve(std::ffi::OsStr::new("cmd.exe"))?;
            let arguments=vec!["/d".into(),"/c".into(),"if not defined SystemRoot exit /b 41 & if not defined USERPROFILE exit /b 42 & if defined gH_tOkEn exit /b 43 & if defined GitHub_Token exit /b 44 & if not \"%BONSAI_HEXAGON_ENV_FIXTURE%\"==\"expected\" exit /b 45 & exit /b 0".into()];
            let mut record = json!({"name":"compiler-environment-fixture","completed":false});
            process::run(
                &process::Spec {
                    executable: &executable,
                    arguments: &arguments,
                    directory: &root,
                    environment: &environment,
                    removed: &removed,
                    stdout: &root.join("stdout.log"),
                    stderr: &root.join("stderr.log"),
                    deadline: Instant::now() + Duration::from_secs(5),
                },
                &mut record,
            )?;
            assert_eq!(record["exitCode"], 0);
            assert_eq!(record["cleanupConfirmed"], true);
            Ok(())
        })();
        fs::remove_dir_all(&root).map_err(|error| error.to_string())?;
        result
    }
    #[test]
    fn public_json_intake_preserves_independent_cabal_plan_extent() -> Result<()> {
        let path = std::env::temp_dir().join(format!(
            "Bonsai-Cabal-Plan-{}.json",
            startup_process::unique()
        ));
        let text = format!("{{\"padding\":\"{}\"}}", "x".repeat(1_048_577));
        fs::write(&path, &text).map_err(|error| error.to_string())?;
        let result = (|| {
            let accepted = json_file(&path, 2 * 1024 * 1024)?;
            assert_eq!(accepted["padding"].as_str().map(str::len), Some(1_048_577));
            assert!(json_file(&path, 1024 * 1024).is_err());
            Ok(())
        })();
        fs::remove_file(&path).map_err(|error| error.to_string())?;
        result
    }
}
