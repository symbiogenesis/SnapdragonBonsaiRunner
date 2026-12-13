//! Windows Job supervision, temporary-index checkout and source checks.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs;
use std::io::{Read as _, Seek as _, SeekFrom, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bonsai_windows_process::{OwnedProcess, ToolProcessSpec};

use super::super::native_boundary::{RUNNER_MANIFEST, inspect_push_tip};
use super::super::native_source_inventory::plain_ancestors;
use super::{RefUpdate, Selection, select_checks};
use crate::Result;

#[derive(serde::Serialize)]
struct ScriptCall {
    script: &'static str,
    parameters: BTreeMap<&'static str, serde_json::Value>,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct CachedBlob {
    blob: String,
    len: u64,
    modified_ns: u128,
}

#[derive(Default, serde::Serialize, serde::Deserialize)]
struct CachedSource {
    attributes: BTreeMap<String, String>,
    files: BTreeMap<String, CachedBlob>,
}

struct OutgoingTip {
    paths: Vec<String>,
    bases: Vec<String>,
    blobs: Option<BTreeMap<String, String>>,
}

#[cfg(not(test))]
const PUSH_CACHE_INCREMENTAL_LIMIT_BYTES: u64 = 6 * 1024 * 1024 * 1024;
#[cfg(not(test))]
const PUSH_CACHE_HARD_LIMIT_BYTES: u64 = 10 * 1024 * 1024 * 1024;
const COMMAND_OUTPUT_LIMIT: u64 = 4 * 1024 * 1024;

fn command_output_tail(path: &Path) -> Option<String> {
    const TAIL_BYTES: u64 = 4096;
    let mut file = fs::File::open(path).ok()?;
    let start = file.metadata().ok()?.len().saturating_sub(TAIL_BYTES);
    file.seek(SeekFrom::Start(start)).ok()?;
    let mut bytes = Vec::new();
    file.take(TAIL_BYTES).read_to_end(&mut bytes).ok()?;
    let text = String::from_utf8_lossy(&bytes);
    let tail = text.trim();
    (!tail.is_empty()).then(|| tail.to_owned())
}

fn format_elapsed(duration: Duration) -> String {
    format!("{:.1}s", duration.as_secs_f64())
}

fn pre_cargo_result(results: [Result<()>; 4]) -> Result<()> {
    // The four workers have already finished. Keep every failed diagnostic in
    // a stable order so fixing one does not reveal another on the next push.
    let errors: Vec<_> = results.into_iter().filter_map(Result::err).collect();
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors.join("\n"))
    }
}

fn format_command(program: &str, arguments: &[OsString]) -> String {
    let mut text = program.to_owned();
    for arg in arguments {
        text.push(' ');
        text.push_str(&arg.to_string_lossy());
    }
    text
}

struct PushCheckSession {
    directory: PathBuf,
    started: Instant,
    sequence: AtomicUsize,
    #[cfg_attr(
        test,
        expect(
            dead_code,
            reason = "Target cache pruning runs only under non-test push sanity checks."
        )
    )]
    pruned_target_cache: bool,
}

impl Drop for PushCheckSession {
    fn drop(&mut self) {
        let in_temp = super::canonical_path(std::env::temp_dir())
            .is_ok_and(|temp| self.directory.starts_with(&temp))
            || self.directory.starts_with(std::env::temp_dir());
        if in_temp {
            let _ = Self::remove_entry(&self.directory);
        }
    }
}

impl PushCheckSession {
    fn command(
        &self,
        root: &Path,
        program: &str,
        arguments: &[OsString],
        environment: BTreeMap<String, String>,
    ) -> Result<Vec<u8>> {
        self.bounded_command(
            root,
            program,
            arguments,
            environment,
            Duration::from_secs(270),
        )
    }

    fn bounded_command(
        &self,
        root: &Path,
        program: &str,
        arguments: &[OsString],
        environment: BTreeMap<String, String>,
        budget: Duration,
    ) -> Result<Vec<u8>> {
        if self.started.elapsed() >= budget {
            return Err(format!(
                "Push blocked before starting {program} {arguments:?}: aggregate work deadline {budget:.2?} exhausted after {:.2?}.",
                self.started.elapsed()
            ));
        }
        let command_started = Instant::now();
        if program == "pwsh.exe" {
            // Packaged PowerShell rejects suspended direct creation. CMD starts
            // it normally inside our already-owned Job; no breakaway is enabled.
            let image =
                std::env::var_os("BONSAI_PUSH_PWSH_PATH").unwrap_or_else(|| "pwsh.exe".into());
            let mut words = vec![image];
            words.extend_from_slice(arguments);
            let words = words
                .iter()
                .map(|word| {
                    let text = word
                        .to_str()
                        .ok_or("PowerShell startup arguments must be UTF-8.")?;
                    if text.contains(['\"', '\r', '\n', '\0']) {
                        return Err("Unsupported PowerShell startup argument.".into());
                    }
                    Ok(format!("\"{}\"", text.replace('%', "%%")))
                })
                .collect::<Result<Vec<_>>>()?;
            let batch_id = self.sequence.fetch_add(1, Ordering::Relaxed);
            let batch = self.directory.join(format!("shell-{batch_id}.cmd"));
            fs::write(
                &batch,
                format!(
                    "@echo off\r\nchcp 65001 >nul\r\nset \"ERRORLEVEL=\"\r\n{}\r\nexit /b %errorlevel%\r\n",
                    words.join(" ")
                ),
            )
            .map_err(|error| error.to_string())?;
            return self
                .bounded_command(
                    root,
                    "cmd.exe",
                    &["/d".into(), "/c".into(), batch.into_os_string()],
                    environment,
                    budget,
                )
                .map_err(|error| format!("PowerShell command {arguments:?}: {error}"));
        }
        let search = std::env::var_os("PATH").unwrap_or_default();
        let executable = std::env::split_paths(&search)
            .map(|directory| directory.join(program))
            .find(|path| path.is_absolute() && path.is_file())
            .ok_or_else(|| format!("Push sanity requires {program} on PATH."))?;
        if !executable.is_absolute() || !executable.is_file() {
            return Err(format!(
                "Invalid native tool image: {}",
                executable.display()
            ));
        }
        let name = self.sequence.fetch_add(1, Ordering::Relaxed);
        let stdout = self.directory.join(format!("{name}.stdout"));
        let stderr = self.directory.join(format!("{name}.stderr"));
        let streams = [("stdout", &stdout), ("stderr", &stderr)];
        let output_over_limit = || {
            streams.iter().find_map(|&(name, path)| {
                fs::metadata(path)
                    .is_ok_and(|metadata| metadata.len() > COMMAND_OUTPUT_LIMIT)
                    .then_some(name)
            })
        };
        let failure = |reason: &str| {
            let cmd = format_command(program, arguments);
            format!(
                "[push-check] BLOCKED: {cmd} {reason} ({}, total {}).",
                format_elapsed(command_started.elapsed()),
                format_elapsed(self.started.elapsed())
            )
        };
        let with_output = |mut message: String| {
            for (name, path) in streams {
                if let Some(tail) = command_output_tail(path) {
                    let _ = write!(message, "\n[{name} tail]\n{tail}");
                }
            }
            message
        };
        let child = OwnedProcess::start_tool(&ToolProcessSpec {
            executable,
            arguments: arguments.into(),
            working_directory: root.into(),
            stdout: stdout.clone(),
            stderr: stderr.clone(),
            environment,
        })
        .map_err(|error| format!("Cannot start {program} in {}: {error}", root.display()))?;
        const OUTPUT_CHECK_INTERVAL: Duration = Duration::from_millis(25);
        let code = loop {
            let wait = budget
                .saturating_sub(self.started.elapsed())
                .min(OUTPUT_CHECK_INTERVAL);
            if let Some(code) = child
                .wait_for_exit(wait)
                .map_err(|error| error.to_string())?
            {
                break code;
            }
            let stop_reason = if self.started.elapsed() >= budget {
                Some(format!("reached the {budget:.2?} aggregate work deadline"))
            } else {
                output_over_limit().map(|name| {
                    format!("exceeded the {COMMAND_OUTPUT_LIMIT}-byte {name} output limit")
                })
            };
            if let Some(reason) = stop_reason {
                let error = failure(&reason);
                child
                    .stop(Duration::from_secs(5))
                    .map_err(|cleanup| format!("{error}\nCommand cleanup failed: {cleanup}"))?;
                drop(child);
                return Err(with_output(error));
            }
        };
        child
            .stop(Duration::from_secs(5))
            .map_err(|error| error.to_string())?;
        drop(child);
        if let Some(name) = output_over_limit() {
            return Err(with_output(failure(&format!(
                "exceeded the final {COMMAND_OUTPUT_LIMIT}-byte {name} output limit"
            ))));
        }
        let output = fs::read(&stdout).map_err(|error| error.to_string())?;
        if std::env::var("BONSAI_PUSH_TIMINGS").as_deref() == Ok("1") {
            let cmd = format_command(program, arguments);
            let _ = writeln!(
                std::io::stderr().lock(),
                "[push-check] timing: {cmd} ({})",
                format_elapsed(command_started.elapsed())
            );
        }
        if code != 0 {
            let mut detail = output;
            detail.extend(fs::read(&stderr).map_err(|error| error.to_string())?);
            let tail_start = detail.len().saturating_sub(8192);
            let highlights = if tail_start > 0 {
                super::super::checks::execute::extract_prefix_highlights(&detail[..tail_start])
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            let prefix = if highlights.is_empty() {
                String::new()
            } else {
                format!(
                    "[key diagnostic lines before truncated tail]\n{}\n[final 8192 bytes]\n",
                    String::from_utf8_lossy(&highlights).trim_end()
                )
            };
            let excerpt = String::from_utf8_lossy(&detail[tail_start..]);
            let cmd = format_command(program, arguments);
            return Err(format!(
                "[push-check] BLOCKED: {cmd} failed (exit {code}, {}):\n{prefix}{excerpt}",
                format_elapsed(command_started.elapsed())
            ));
        }
        Ok(output)
    }

    fn git(&self, root: &Path, arguments: &[&str]) -> Result<Vec<u8>> {
        self.command(
            root,
            "git.exe",
            &arguments.iter().map(OsString::from).collect::<Vec<_>>(),
            BTreeMap::new(),
        )
    }

    fn peel_commit(&self, root: &Path, object: &str) -> Result<String> {
        let raw = self.git(
            root,
            &["rev-parse", "--verify", &format!("{object}^{{commit}}")],
        )?;
        Ok(std::str::from_utf8(&raw)
            .map_err(|error| error.to_string())?
            .trim()
            .to_owned())
    }

    fn outgoing_tips(
        &mut self,
        root: &Path,
        updates: &[RefUpdate],
        reuse_tree: bool,
    ) -> Result<BTreeMap<String, OutgoingTip>> {
        // Resolve required local tips before attempting optional remote bases.
        let mut peeled = BTreeMap::new();
        for update in updates {
            if let std::collections::btree_map::Entry::Vacant(entry) =
                peeled.entry(&update.local_oid)
            {
                entry.insert(Some(self.peel_commit(root, &update.local_oid)?));
            }
        }

        for update in updates {
            if let std::collections::btree_map::Entry::Vacant(entry) =
                peeled.entry(&update.remote_oid)
            {
                entry.insert(if update.remote_oid.bytes().all(|byte| byte == b'0') {
                    None
                } else {
                    self.peel_commit(root, &update.remote_oid).ok()
                });
            }
        }

        let mut bases_by_commit = BTreeMap::<&str, BTreeSet<Option<&str>>>::new();
        for update in updates {
            let commit = peeled
                .get(&update.local_oid)
                .and_then(Option::as_deref)
                .ok_or("Missing peeled local push tip.")?;
            let base = peeled.get(&update.remote_oid).and_then(Option::as_deref);
            let bases = bases_by_commit.entry(commit).or_default();
            if base != Some(commit) {
                bases.insert(base);
            }
        }

        let mut tips = BTreeMap::new();
        for (commit, bases) in bases_by_commit {
            let mut changed = BTreeSet::new();
            let mut known_bases = Vec::new();
            let mut blobs = None;
            let has_known_base = bases.iter().any(Option::is_some);
            for base in bases {
                if let Some(base) = base {
                    known_bases.push(base.to_owned());
                    // Even a tip with a full-tree scan needs deletions from known bases.
                    let diff = self.git(
                        root,
                        &[
                            "diff",
                            "--no-renames",
                            "--name-only",
                            "-z",
                            base,
                            commit,
                            "--",
                        ],
                    )?;
                    changed.extend(paths(&diff)?);
                } else if reuse_tree {
                    let tree = self.commit_tree_blobs(root, commit)?;
                    if !has_known_base {
                        changed.extend(tree.keys().cloned());
                    }
                    blobs = Some(tree);
                } else if !has_known_base {
                    let tree = self.git(root, &["ls-tree", "-r", "--name-only", "-z", commit])?;
                    changed.extend(paths(&tree)?);
                }
            }
            tips.insert(
                commit.to_owned(),
                OutgoingTip {
                    paths: changed.into_iter().collect(),
                    bases: known_bases,
                    blobs,
                },
            );
        }
        Ok(tips)
    }

    fn script(
        &self,
        source: &Path,
        policy: &Path,
        name: &str,
        arguments: &[OsString],
    ) -> Result<()> {
        let mut command = vec![
            "-NoLogo".into(),
            "-NoProfile".into(),
            "-NonInteractive".into(),
            "-File".into(),
            policy.join("tools/ci").join(name).into_os_string(),
        ];
        command.extend_from_slice(arguments);
        self.command(source, "pwsh.exe", &command, BTreeMap::new())?;
        Ok(())
    }

    fn checkout(
        &self,
        root: &Path,
        commit: &str,
        number: usize,
        source: &Path,
        files: &[String],
    ) -> Result<()> {
        fs::create_dir(source).map_err(|error| error.to_string())?;
        let index = self.directory.join(format!("index-{number}"));
        let environment = BTreeMap::from([(
            "GIT_INDEX_FILE".into(),
            index.to_string_lossy().into_owned(),
        )]);
        self.command(
            root,
            "git.exe",
            &["read-tree".into(), commit.into()],
            environment.clone(),
        )?;
        let mut arguments = vec![
            format!("--attr-source={commit}").into(),
            "-c".into(),
            "checkout.workers=4".into(),
            "checkout-index".into(),
            format!("--prefix={}/", source.display()).into(),
        ];
        if files.is_empty() {
            arguments.push("--all".into());
        } else {
            arguments.push("--".into());
            arguments.extend(files.iter().map(OsString::from));
        }
        self.command(root, "git.exe", &arguments, environment)?;
        Ok(())
    }

    fn snapshot(&self, root: &Path, commit: &str, number: usize) -> Result<PathBuf> {
        let source = self.directory.join(format!("source-{number}"));
        self.checkout(root, commit, number, &source, &[])?;
        Ok(source)
    }

    fn refresh_native_boundary(&self, root: &Path, commit: &str, patch: &str) -> Result<()> {
        let short = &commit[..commit.len().min(8)];
        let patch_path = self.directory.with_extension("native-boundary.patch");
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&patch_path)
            .map_err(|error| {
                format!(
                    "[push-check] BLOCKED: {RUNNER_MANIFEST} is out of date for {short}: {error}"
                )
            })?;
        if let Err(error) = file.write_all(patch.as_bytes()) {
            drop(file);
            let _ = fs::remove_file(&patch_path);
            return Err(format!(
                "[push-check] BLOCKED: {RUNNER_MANIFEST} is out of date for {short}: {error}"
            ));
        }
        drop(file);

        let apply = (|| -> Result<bool> {
            let head = self.git(root, &["rev-parse", "--verify", "HEAD"])?;
            if std::str::from_utf8(&head)
                .map_err(|error| error.to_string())?
                .trim_end()
                != commit
            {
                return Ok(false);
            }
            let status = self.git(
                root,
                &[
                    "--no-optional-locks",
                    "-c",
                    "core.fsmonitor=false",
                    "status",
                    "--porcelain=v1",
                    "--untracked-files=no",
                    "--",
                    RUNNER_MANIFEST,
                ],
            )?;
            let tracked = self.git(root, &["ls-files", "-v", "--", RUNNER_MANIFEST])?;
            if !status.is_empty() || !tracked.starts_with(b"H ") {
                return Ok(false);
            }
            plain_ancestors(&root.join(RUNNER_MANIFEST))?;
            let patch_path = patch_path
                .to_str()
                .ok_or("Native boundary patch path is not UTF-8.")?;
            self.git(
                root,
                &[
                    "-c",
                    "apply.ignoreWhitespace=no",
                    "apply",
                    "--unidiff-zero",
                    "--whitespace=nowarn",
                    "--",
                    patch_path,
                ],
            )?;
            Ok(true)
        })();
        match apply {
            Ok(true) => {
                fs::remove_file(&patch_path).map_err(|error| {
                    format!(
                        "Refreshed {RUNNER_MANIFEST}, but could not remove {}: {error}",
                        patch_path.display()
                    )
                })?;
                Err(format!(
                    "[push-check] BLOCKED: {RUNNER_MANIFEST} is out of date for {short}. Refreshed it in your working tree -- commit it and retry `git push`."
                ))
            }
            result => {
                let detail = result
                    .err()
                    .map_or_else(String::new, |error| format!("\n{error}"));
                Err(format!(
                    "[push-check] BLOCKED: {RUNNER_MANIFEST} is out of date for {short}. Refresh patch saved to {}. Run `git apply --unidiff-zero --whitespace=nowarn {}`, commit, and retry `git push`.{detail}",
                    patch_path.display(),
                    patch_path.display(),
                ))
            }
        }
    }

    fn checks(
        &mut self,
        root: &Path,
        policy: &Path,
        commit: &str,
        bases: &[String],
        source: &Path,
        paths: &[String],
    ) -> Result<()> {
        let plan = select_checks(paths);
        if plan.native_boundary
            && (source.join(RUNNER_MANIFEST).exists()
                || paths.iter().any(|path| path == RUNNER_MANIFEST))
            && let Some(patch) = inspect_push_tip(source, commit)?
        {
            self.refresh_native_boundary(root, commit, &patch)?;
        }
        if !plan.markdown.is_empty() {
            super::super::push_markdown::check(source, &plan.markdown)?;
        }
        let run_markdown = !plan.markdown.is_empty()
            || plan.markdown_policy
            || paths.iter().any(|path| !source.join(path).exists());
        if plan.workspace_registry
            && (source.join("config/rust-packages.json").exists()
                || paths.iter().any(|path| {
                    path == "config/rust-packages.json" || path == ".github/ci/impact.json"
                }))
        {
            super::super::checks::verify_workspace_registry(source)?;
        }
        if plan.hexagon_locks {
            verify_hexagon_locks(source, paths)?;
        }
        Self::native_adapter_checks(source, &plan)?;
        let mut read_only_calls = vec![ScriptCall {
            script: "check_owned_languages.ps1",
            parameters: BTreeMap::from([("Root", serde_json::json!(source))]),
        }];
        let powershell: Vec<_> = plan
            .powershell
            .iter()
            .filter(|path| source.join(path.as_str()).is_file())
            .cloned()
            .collect();
        if !powershell.is_empty() {
            let paths_file = self.directory.join("powershell-paths.json");
            fs::write(
                &paths_file,
                serde_json::to_vec(&powershell).map_err(|error| error.to_string())?,
            )
            .map_err(|error| error.to_string())?;
            read_only_calls.push(ScriptCall {
                script: "check_powershell_syntax.ps1",
                parameters: BTreeMap::from([
                    ("Root", serde_json::json!(source)),
                    ("PathsFile", serde_json::json!(paths_file)),
                ]),
            });
        }
        if plan.workflows {
            read_only_calls.push(ScriptCall {
                script: "check_workflow_startup.ps1",
                parameters: BTreeMap::from([("Root", serde_json::json!(source))]),
            });
            let mut parameters = BTreeMap::from([("Root", serde_json::json!(source))]);
            if let Some(path) = std::env::var_os("BONSAI_ACTIONLINT_PATH") {
                let path = path
                    .into_string()
                    .map_err(|_| "Push sanity actionlint path must be UTF-8.")?;
                parameters.insert("ActionlintPath", serde_json::json!(path));
            }
            read_only_calls.push(ScriptCall {
                script: "check_workflow_syntax.ps1",
                parameters,
            });
        }
        read_only_calls.extend(Self::static_closure_calls(source, &plan));
        let candidate_calls = Self::candidate_adapter_calls(source, &plan);
        #[cfg(not(test))]
        let prune_dir = if !self.pruned_target_cache {
            std::env::var_os("BONSAI_PUSH_CARGO_TARGET_DIR")
                .filter(|value| !value.is_empty())
                .map(PathBuf::from)
        } else {
            None
        };
        // Candidate adapter bodies may mutate the materialized committed snapshot;
        // run only read-only checks concurrently and block candidate execution
        // until Rust formatting has passed.
        let (format_result, markdown_result, scripts_result, prune_result) =
            std::thread::scope(|scope| {
                let format_handle = plan
                    .rust
                    .then(|| scope.spawn(|| self.format_check(source, paths)));
                let markdown_handle =
                    run_markdown.then(|| scope.spawn(|| self.markdown_check(source)));
                #[cfg(not(test))]
                let prune_handle = prune_dir.as_ref().map(|dir| {
                    scope.spawn(|| {
                        if dir.is_dir() {
                            let canonical = super::canonical_path(dir.clone())?;
                            Self::prune_target_cache(
                                &canonical,
                                PUSH_CACHE_INCREMENTAL_LIMIT_BYTES,
                                PUSH_CACHE_HARD_LIMIT_BYTES,
                            )?;
                        }
                        Ok(())
                    })
                });
                let scripts_result = self.script_calls(policy, source, &read_only_calls);
                let join = |handle: Option<std::thread::ScopedJoinHandle<'_, Result<()>>>,
                            name: &str|
                 -> Result<()> {
                    match handle {
                        Some(handle) => handle
                            .join()
                            .unwrap_or_else(|_| Err(format!("Push {name} worker panicked."))),
                        None => Ok(()),
                    }
                };
                #[cfg(not(test))]
                let prune_result = join(prune_handle, "cache prune");
                #[cfg(test)]
                let prune_result: Result<()> = Ok(());
                (
                    join(format_handle, "format"),
                    join(markdown_handle, "markdown"),
                    scripts_result,
                    prune_result,
                )
            });
        pre_cargo_result([format_result, markdown_result, scripts_result, prune_result])?;
        #[cfg(not(test))]
        if prune_dir.is_some() {
            self.pruned_target_cache = true;
        }
        if !candidate_calls.is_empty() {
            self.script_calls(policy, source, &candidate_calls)?;
        }
        #[cfg(not(test))]
        self.cargo_checks(root, commit, bases, source, paths, &plan)?;
        #[cfg(test)]
        let _ = bases;
        Ok(())
    }

    fn markdown_check(&self, source: &Path) -> Result<()> {
        const PIN: &str = "rumdl 0.3.2";
        let search = std::env::var_os("PATH").unwrap_or_default();
        let available = std::env::split_paths(&search)
            .filter(|directory| directory.is_absolute())
            .any(|directory| directory.join("rumdl.exe").is_file());
        let configured = source.join(".rumdl.toml").is_file();
        if available && configured {
            let version =
                self.command(source, "rumdl.exe", &["--version".into()], BTreeMap::new())?;
            if std::str::from_utf8(&version).is_ok_and(|text| text.trim() == PIN) {
                self.command(
                    source,
                    "rumdl.exe",
                    &["check".into(), "--no-cache".into(), ".".into()],
                    BTreeMap::new(),
                )?;
                let _ = writeln!(
                    std::io::stderr().lock(),
                    "[push-check] Markdown passed ({PIN})."
                );
                return Ok(());
            }
        }
        let _ = writeln!(
            std::io::stderr().lock(),
            "[push-check] Markdown: {PIN} not installed locally (will run in CI)."
        );
        Ok(())
    }

    #[cfg(not(test))]
    fn toolchain_root(toolchain: &str) -> Option<PathBuf> {
        let rustup_home = std::env::var_os("RUSTUP_HOME")
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("USERPROFILE")
                    .filter(|value| !value.is_empty())
                    .map(|home| PathBuf::from(home).join(".rustup"))
            })?;
        let toolchains = rustup_home.join("toolchains");
        [
            toolchains.join(format!("{toolchain}-aarch64-pc-windows-msvc")),
            toolchains.join(toolchain),
        ]
        .into_iter()
        .find(|candidate| candidate.is_dir())
    }

    #[expect(
        clippy::permissions_set_readonly_false,
        reason = "Windows-only helper clearing FILE_ATTRIBUTE_READONLY before replacing or removing cached files"
    )]
    fn clear_readonly_metadata_io(path: &Path, metadata: &fs::Metadata) -> std::io::Result<()> {
        if metadata.file_type().is_symlink() {
            return Ok(());
        }
        let mut permissions = metadata.permissions();
        if permissions.readonly() {
            permissions.set_readonly(false);
            fs::set_permissions(path, permissions)?;
        }
        Ok(())
    }

    fn clear_readonly_metadata(path: &Path, metadata: &fs::Metadata) -> Result<()> {
        Self::clear_readonly_metadata_io(path, metadata).map_err(|error| error.to_string())
    }

    fn is_transient_remove_error(error: &std::io::Error) -> bool {
        error.kind() == std::io::ErrorKind::PermissionDenied
            || error.kind() == std::io::ErrorKind::WouldBlock
            || error.kind() == std::io::ErrorKind::DirectoryNotEmpty
            || matches!(error.raw_os_error(), Some(5 | 32 | 33 | 145))
    }

    fn remove_entry_once(path: &Path) -> std::io::Result<()> {
        let metadata = match fs::symlink_metadata(path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(error),
        };
        Self::clear_readonly_metadata_io(path, &metadata)?;
        let file_type = metadata.file_type();
        if file_type.is_symlink() {
            return fs::remove_dir(path).or_else(|_| fs::remove_file(path));
        }
        if !file_type.is_dir() {
            return fs::remove_file(path);
        }
        let mut stack = vec![path.to_path_buf()];
        let mut dirs = Vec::new();
        while let Some(dir) = stack.pop() {
            dirs.push(dir.clone());
            for entry in fs::read_dir(&dir)? {
                let entry = entry?;
                let child = entry.path();
                let child_meta = fs::symlink_metadata(&child)?;
                Self::clear_readonly_metadata_io(&child, &child_meta)?;
                let child_type = child_meta.file_type();
                if child_type.is_symlink() {
                    fs::remove_dir(&child).or_else(|_| fs::remove_file(&child))?;
                } else if child_type.is_dir() {
                    stack.push(child);
                } else {
                    fs::remove_file(&child)?;
                }
            }
        }
        while let Some(dir) = dirs.pop() {
            fs::remove_dir(&dir)?;
        }
        Ok(())
    }

    fn remove_entry(path: &Path) -> Result<()> {
        const MAX_ATTEMPTS: usize = 6;
        let mut delay = Duration::from_millis(10);
        for attempt in 1..=MAX_ATTEMPTS {
            match Self::remove_entry_once(path) {
                Ok(()) => return Ok(()),
                Err(error) if attempt < MAX_ATTEMPTS && Self::is_transient_remove_error(&error) => {
                    std::thread::sleep(delay);
                    delay = delay.saturating_mul(2);
                }
                Err(error) => return Err(error.to_string()),
            }
        }
        Ok(())
    }

    fn files_equal(left: &Path, left_len: u64, right: &Path, right_len: u64) -> Result<bool> {
        if left_len != right_len {
            return Ok(false);
        }
        let mut left_file = fs::File::open(left).map_err(|error| error.to_string())?;
        let mut right_file = fs::File::open(right).map_err(|error| error.to_string())?;
        let mut left_buf = [0_u8; 32_768];
        let mut right_buf = [0_u8; 32_768];
        loop {
            let left_read = std::io::Read::read(&mut left_file, &mut left_buf)
                .map_err(|error| error.to_string())?;
            if left_read == 0 {
                let mut trailing = [0_u8; 1];
                let extra = std::io::Read::read(&mut right_file, &mut trailing)
                    .map_err(|error| error.to_string())?;
                return Ok(extra == 0);
            }
            let mut right_filled = 0;
            while right_filled < left_read {
                let Some(dest_slice) = right_buf.get_mut(right_filled..left_read) else {
                    return Err("Internal buffer slice out of bounds during comparison.".into());
                };
                let chunk = std::io::Read::read(&mut right_file, dest_slice)
                    .map_err(|error| error.to_string())?;
                if chunk == 0 {
                    return Ok(false);
                }
                right_filled += chunk;
            }
            if left_buf.get(..left_read) != right_buf.get(..left_read) {
                return Ok(false);
            }
        }
    }

    fn sync_tree(source: &Path, destination: &Path) -> Result<()> {
        let source_meta = fs::symlink_metadata(source).map_err(|error| error.to_string())?;
        if source_meta.file_type().is_symlink() || !source_meta.is_dir() {
            return Err(format!(
                "Push blocked: source tree root '{}' must be a directory.",
                source.display()
            ));
        }
        match fs::symlink_metadata(destination) {
            Ok(dest_meta) => {
                if dest_meta.file_type().is_symlink() || !dest_meta.is_dir() {
                    Self::remove_entry(destination)?;
                    fs::create_dir_all(destination).map_err(|error| error.to_string())?;
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                fs::create_dir_all(destination).map_err(|error| error.to_string())?;
            }
            Err(error) => return Err(error.to_string()),
        }
        // Resolve names and prune conflicting root entries before any worker
        // touches a subtree. Each worker then owns disjoint destinations.
        let mut subtrees = Vec::new();
        Self::sync_directory(source, destination, &mut subtrees)?;
        let workers = subtrees.len().min(4);
        let subtrees = std::sync::Mutex::new(subtrees.into_iter());
        let mirror = || -> Result<()> {
            let mut pending = Vec::new();
            loop {
                let next = subtrees.lock().map_err(|error| error.to_string())?.next();
                let Some(subtree) = next else { return Ok(()) };
                pending.push(subtree);
                while let Some((src_dir, dst_dir)) = pending.pop() {
                    Self::sync_directory(&src_dir, &dst_dir, &mut pending)?;
                }
            }
        };
        std::thread::scope(|scope| {
            let workers: Vec<_> = (1..workers).map(|_| scope.spawn(&mirror)).collect();
            let mut result = mirror();
            for worker in workers {
                let worker_result = worker
                    .join()
                    .unwrap_or_else(|_| Err("Push source mirror worker panicked.".into()));
                result = result.and(worker_result);
            }
            result
        })
    }

    fn sync_directory(
        src_dir: &Path,
        dst_dir: &Path,
        pending: &mut Vec<(PathBuf, PathBuf)>,
    ) -> Result<()> {
        let mut src_entries: BTreeMap<OsString, (PathBuf, bool, u64)> = BTreeMap::new();
        for entry in fs::read_dir(src_dir).map_err(|error| error.to_string())? {
            let entry = entry.map_err(|error| error.to_string())?;
            let file_type = entry.file_type().map_err(|error| error.to_string())?;
            if file_type.is_symlink() {
                return Err(format!(
                    "Push blocked: staged source entry '{}' cannot be a symlink.",
                    entry.path().display()
                ));
            }
            let len = if file_type.is_dir() {
                0
            } else if file_type.is_file() {
                entry.metadata().map_err(|error| error.to_string())?.len()
            } else {
                return Err(format!(
                    "Push blocked: unsupported staged source entry '{}'.",
                    entry.path().display()
                ));
            };
            src_entries.insert(entry.file_name(), (entry.path(), file_type.is_dir(), len));
        }
        let mut kept: BTreeMap<OsString, fs::Metadata> = BTreeMap::new();
        for entry in fs::read_dir(dst_dir).map_err(|error| error.to_string())? {
            let entry = entry.map_err(|error| error.to_string())?;
            let name = entry.file_name();
            let dst_path = entry.path();
            let dst_meta = entry.metadata().map_err(|error| error.to_string())?;
            let dst_type = dst_meta.file_type();
            let matches = src_entries.get(&name).is_some_and(|(_, is_dir, _)| {
                !dst_type.is_symlink()
                    && if *is_dir {
                        dst_type.is_dir()
                    } else {
                        dst_type.is_file()
                    }
            });
            if matches {
                kept.insert(name, dst_meta);
            } else {
                Self::remove_entry(&dst_path)?;
            }
        }
        for (name, (src_path, is_dir, src_len)) in src_entries {
            let dst_path = dst_dir.join(&name);
            let kept_meta = kept.get(&name);
            if is_dir {
                if kept_meta.is_none() {
                    fs::create_dir_all(&dst_path).map_err(|error| error.to_string())?;
                }
                pending.push((src_path, dst_path));
            } else {
                let unchanged = if let Some(dst_meta) = kept_meta {
                    Self::files_equal(&dst_path, dst_meta.len(), &src_path, src_len)?
                } else {
                    false
                };
                if !unchanged {
                    if let Some(dst_meta) = kept_meta {
                        Self::clear_readonly_metadata(&dst_path, dst_meta)?;
                    }
                    fs::copy(&src_path, &dst_path).map_err(|error| error.to_string())?;
                }
            }
        }
        Ok(())
    }

    fn stable_source_dir(target_dir: &Path) -> Result<PathBuf> {
        let leaf = target_dir
            .file_name()
            .ok_or("Push cargo target directory must have a directory name.")?;
        let mut name = leaf.to_os_string();
        name.push("-source");
        Ok(target_dir.with_file_name(name))
    }

    fn modified_ns(metadata: &fs::Metadata) -> Option<u128> {
        metadata
            .modified()
            .ok()?
            .duration_since(UNIX_EPOCH)
            .ok()
            .map(|duration| duration.as_nanos())
    }

    fn commit_tree_blobs(&mut self, root: &Path, commit: &str) -> Result<BTreeMap<String, String>> {
        let raw = self.git(root, &["ls-tree", "-r", "-z", "--full-tree", commit])?;
        let mut blobs = BTreeMap::new();
        for record in raw
            .split(|byte| *byte == 0)
            .filter(|record| !record.is_empty())
        {
            let text = std::str::from_utf8(record).map_err(|error| error.to_string())?;
            let Some((header, path)) = text.split_once('\t') else {
                return Err("Malformed git ls-tree record.".into());
            };
            let mut parts = header.split_whitespace();
            let (Some(mode), Some(kind), Some(oid), None) =
                (parts.next(), parts.next(), parts.next(), parts.next())
            else {
                return Err("Malformed git ls-tree header.".into());
            };
            if mode == "120000" {
                return Err(format!(
                    "Push blocked: staged source entry '{path}' cannot be a symlink."
                ));
            }
            if kind != "blob" {
                return Err(format!(
                    "Push blocked: unsupported staged source entry '{path}'."
                ));
            }
            blobs.insert(path.to_owned(), format!("{mode}:{oid}"));
        }
        Ok(blobs)
    }

    fn record_stable_blobs(
        stable_source: &Path,
        commit_blobs: &BTreeMap<String, String>,
    ) -> BTreeMap<String, CachedBlob> {
        let mut recorded = BTreeMap::new();
        let mut pending = vec![(String::new(), stable_source.to_path_buf())];
        while let Some((rel_dir, dir_path)) = pending.pop() {
            let Ok(entries) = fs::read_dir(&dir_path) else {
                continue;
            };
            for entry in entries.flatten() {
                let Ok(meta) = entry.metadata() else {
                    continue;
                };
                let name_os = entry.file_name();
                let Some(name) = name_os.to_str() else {
                    continue;
                };
                let rel_path = if rel_dir.is_empty() {
                    name.to_owned()
                } else {
                    format!("{rel_dir}/{name}")
                };
                if meta.is_dir() {
                    pending.push((rel_path, entry.path()));
                } else if meta.is_file()
                    && let (Some(blob), Some(modified_ns)) =
                        (commit_blobs.get(&rel_path), Self::modified_ns(&meta))
                {
                    recorded.insert(
                        rel_path,
                        CachedBlob {
                            blob: blob.clone(),
                            len: meta.len(),
                            modified_ns,
                        },
                    );
                }
            }
        }
        recorded
    }

    fn sync_commit(
        &mut self,
        root: &Path,
        commit: &str,
        number: usize,
        target_dir: &Path,
        stable_source: &Path,
        commit_blobs: &BTreeMap<String, String>,
    ) -> Result<()> {
        let state_path = target_dir.join(".bonsai-source-blobs.json");
        // An attribute change can alter the checkout of any descendant even
        // when the file's blob and cached metadata are identical.
        let attributes: BTreeMap<_, _> = commit_blobs
            .iter()
            .filter(|(path, _)| path.rsplit('/').next() == Some(".gitattributes"))
            .map(|(path, blob)| (path.clone(), blob.clone()))
            .collect();
        let cached_source: CachedSource = fs::read(&state_path)
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .filter(|state: &CachedSource| state.attributes == attributes)
            .unwrap_or_default();
        let mut cached = cached_source.files;
        let cached_len = cached.len();
        let mut expected_dirs = BTreeMap::<&str, BTreeMap<&str, bool>>::new();
        for path in commit_blobs.keys() {
            let mut relative = path.as_str();
            let mut is_dir = false;
            loop {
                let (parent, name) = relative.rsplit_once('/').unwrap_or(("", relative));
                let children = expected_dirs.entry(parent).or_default();
                if children.insert(name, is_dir).is_some() || parent.is_empty() {
                    break;
                }
                relative = parent;
                is_dir = true;
            }
        }
        expected_dirs.entry("").or_default();

        let mut verified: BTreeMap<String, CachedBlob> = BTreeMap::new();
        let stable_exists = match fs::symlink_metadata(stable_source) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.is_dir() {
                    Self::remove_entry(stable_source)?;
                    false
                } else {
                    true
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
            Err(error) => return Err(error.to_string()),
        };

        if stable_exists && cached_len != 0 {
            let mut pending = vec![(String::new(), stable_source.to_path_buf())];
            while let Some((rel_dir, dst_dir)) = pending.pop() {
                let Some(expected_children) = expected_dirs.get(rel_dir.as_str()) else {
                    continue;
                };
                for entry in fs::read_dir(&dst_dir).map_err(|error| error.to_string())? {
                    let entry = entry.map_err(|error| error.to_string())?;
                    let name_os = entry.file_name();
                    let dst_path = entry.path();
                    let dst_meta = entry.metadata().map_err(|error| error.to_string())?;
                    let dst_type = dst_meta.file_type();
                    let Some(name) = name_os.to_str().filter(|name| {
                        expected_children.get(*name).is_some_and(|is_dir| {
                            !dst_type.is_symlink()
                                && if *is_dir {
                                    dst_type.is_dir()
                                } else {
                                    dst_type.is_file()
                                }
                        })
                    }) else {
                        Self::remove_entry(&dst_path)?;
                        continue;
                    };
                    let rel_path = if rel_dir.is_empty() {
                        name.to_owned()
                    } else {
                        format!("{rel_dir}/{name}")
                    };
                    if dst_type.is_dir() {
                        pending.push((rel_path, dst_path));
                    } else if let std::collections::btree_map::Entry::Occupied(entry) =
                        cached.entry(rel_path)
                        && let (Some(expected_blob), Some(modified_ns)) =
                            (commit_blobs.get(entry.key()), Self::modified_ns(&dst_meta))
                        && entry.get().blob == *expected_blob
                        && entry.get().len == dst_meta.len()
                        && entry.get().modified_ns == modified_ns
                    {
                        let (rel_path, prev) = entry.remove_entry();
                        verified.insert(rel_path, prev);
                    }
                }
            }
        }

        let dirty: Vec<String> = commit_blobs
            .keys()
            .filter(|path| !verified.contains_key(*path))
            .cloned()
            .collect();

        if !stable_exists {
            self.checkout(root, commit, number, stable_source, &[])?;
            verified = Self::record_stable_blobs(stable_source, commit_blobs);
        } else if dirty.len() > 64 || cached_len == 0 {
            let staged = self.snapshot(root, commit, number)?;
            Self::sync_tree(&staged, stable_source)?;
            Self::remove_entry(&staged)?;
            verified = Self::record_stable_blobs(stable_source, commit_blobs);
        } else if !dirty.is_empty() {
            let staged = self.directory.join(format!("source-{number}"));
            self.checkout(root, commit, number, &staged, &dirty)?;
            for rel_path in &dirty {
                let src_path = staged.join(rel_path);
                let dst_path = stable_source.join(rel_path);
                let src_meta =
                    fs::symlink_metadata(&src_path).map_err(|error| error.to_string())?;
                if src_meta.file_type().is_symlink() || !src_meta.is_file() {
                    return Err(format!(
                        "Push blocked: staged source entry '{}' must be a regular file.",
                        src_path.display()
                    ));
                }
                if let Some(parent) = dst_path.parent() {
                    fs::create_dir_all(parent).map_err(|error| error.to_string())?;
                }
                let existing_meta = fs::symlink_metadata(&dst_path).ok();
                let unchanged = if let Some(dst_meta) = existing_meta.as_ref()
                    && !dst_meta.file_type().is_symlink()
                    && dst_meta.is_file()
                {
                    Self::files_equal(&dst_path, dst_meta.len(), &src_path, src_meta.len())?
                } else {
                    false
                };
                if !unchanged {
                    if let Some(dst_meta) = existing_meta.as_ref() {
                        if dst_meta.file_type().is_symlink() || !dst_meta.is_file() {
                            Self::remove_entry(&dst_path)?;
                        } else {
                            Self::clear_readonly_metadata(&dst_path, dst_meta)?;
                        }
                    }
                    fs::copy(&src_path, &dst_path).map_err(|error| error.to_string())?;
                }
                let final_meta =
                    fs::symlink_metadata(&dst_path).map_err(|error| error.to_string())?;
                if let (Some(blob), Some(modified_ns)) =
                    (commit_blobs.get(rel_path), Self::modified_ns(&final_meta))
                {
                    verified.insert(
                        rel_path.clone(),
                        CachedBlob {
                            blob: blob.clone(),
                            len: final_meta.len(),
                            modified_ns,
                        },
                    );
                }
            }
            Self::remove_entry(&staged)?;
        }

        // A verified hit already has the same blob IDs and file metadata on disk.
        if (!dirty.is_empty() || cached_len == 0 || cached_len != verified.len())
            && let Ok(encoded) = serde_json::to_vec(&CachedSource {
                attributes,
                files: verified,
            })
        {
            let _ = fs::write(&state_path, encoded);
        }
        Ok(())
    }

    fn lock_source_cache(&self, target_dir: &Path) -> Result<fs::File> {
        use std::os::windows::fs::OpenOptionsExt;
        fs::create_dir_all(target_dir).map_err(|error| error.to_string())?;
        let lock_path = target_dir.join(".bonsai-source.lock");
        let wait_started = Instant::now();
        loop {
            match fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .share_mode(0)
                .open(&lock_path)
            {
                Ok(file) => return Ok(file),
                Err(error)
                    if matches!(error.raw_os_error(), Some(32 | 33))
                        || error.kind() == std::io::ErrorKind::WouldBlock =>
                {
                    if self.started.elapsed() >= Duration::from_secs(270) {
                        return Err(
                            "Push blocked: timed out waiting for the source cache lock.".into()
                        );
                    }
                    let elapsed = wait_started.elapsed();
                    let step = if elapsed < Duration::from_millis(25) {
                        Duration::from_millis(1)
                    } else if elapsed < Duration::from_millis(250) {
                        Duration::from_millis(5)
                    } else {
                        Duration::from_millis(10)
                    };
                    std::thread::sleep(step);
                }
                Err(error) => return Err(error.to_string()),
            }
        }
    }

    fn cache_bytes(root: &Path, incremental: &[PathBuf]) -> (u64, u64) {
        let mut total = 0_u64;
        let mut retained = 0_u64;
        let mut stack = vec![(root.to_path_buf(), false)];
        while let Some((dir, is_incremental)) = stack.pop() {
            let Ok(entries) = fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let Ok(meta) = entry.metadata() else {
                    continue;
                };
                let kind = meta.file_type();
                if kind.is_symlink() {
                    continue;
                }
                let is_incremental = is_incremental
                    || (entry.file_name() == "incremental" && incremental.contains(&entry.path()));
                if kind.is_dir() {
                    stack.push((entry.path(), is_incremental));
                } else if kind.is_file() {
                    total = total.saturating_add(meta.len());
                    if !is_incremental {
                        retained = retained.saturating_add(meta.len());
                    }
                }
            }
        }
        (total, retained)
    }

    fn prune_target_cache(
        target_dir: &Path,
        incremental_limit: u64,
        hard_limit: u64,
    ) -> Result<()> {
        let incremental = [
            "debug/incremental",
            "aarch64-pc-windows-msvc/debug/incremental",
            "aarch64-unknown-linux-gnu/debug/incremental",
        ]
        .map(|relative| target_dir.join(relative));
        let (total, retained) = Self::cache_bytes(target_dir, &incremental);
        if total <= incremental_limit {
            return Ok(());
        }
        for path in incremental {
            Self::remove_entry(&path)?;
        }
        // The caller holds the source-cache lock. Confirm a hard reset only
        // when the estimate still exceeds the bound, for example if Windows
        // removed a known path whose spelling differed in case.
        if retained <= hard_limit || Self::cache_bytes(target_dir, &[]).0 <= hard_limit {
            return Ok(());
        }
        // Multi-toolchain accumulation exceeded the hard bound: drop cached
        // dependency units while preserving verified helper binaries, receipts,
        // source blob state and the held `.bonsai-source.lock` file.
        for relative in [
            "debug",
            "aarch64-unknown-linux-gnu",
            "aarch64-pc-windows-msvc/debug/deps",
            "aarch64-pc-windows-msvc/debug/build",
            "aarch64-pc-windows-msvc/debug/examples",
            "aarch64-pc-windows-msvc/debug/.fingerprint",
        ] {
            Self::remove_entry(&target_dir.join(relative))?;
        }
        Ok(())
    }

    fn format_check(&self, source: &Path, paths: &[String]) -> Result<()> {
        let scoped = format_packages(source, paths);
        if let Some(packages) = &scoped
            && packages.is_empty()
        {
            return Ok(());
        }
        let toolchain = super::super::push_format::toolchain(source)?;
        #[cfg(test)]
        let environment = BTreeMap::new();
        #[cfg(not(test))]
        let environment = {
            let direct = Self::toolchain_root(&toolchain)
                .map(|root| root.join("bin").join("rustfmt.exe"))
                .filter(|path| path.is_file());
            let image = if let Some(path) = direct {
                super::canonical_path(path)?
                    .into_os_string()
                    .into_string()
                    .map_err(|_| "Formatter binary path must be UTF-8.".to_string())?
            } else {
                let output = self.command(
                    source,
                    "rustup.exe",
                    &[
                        "which".into(),
                        "--toolchain".into(),
                        toolchain.clone().into(),
                        "rustfmt".into(),
                    ],
                    BTreeMap::new(),
                )?;
                std::str::from_utf8(&output)
                    .map_err(|error| error.to_string())?
                    .trim()
                    .to_string()
            };
            let adapter = std::env::current_exe().map_err(|error| error.to_string())?;
            let remaining = 270_000_u128
                .checked_sub(self.started.elapsed().as_millis())
                .filter(|remaining| *remaining >= 6000)
                .ok_or("Push sanity has no formatting work and cleanup allowance remaining.")?;
            BTreeMap::from([
                (
                    "RUSTFMT".into(),
                    adapter
                        .to_str()
                        .ok_or("Formatter adapter path must be UTF-8.")?
                        .into(),
                ),
                (super::super::push_format::IMAGE.into(), image),
                (
                    super::super::push_format::BUDGET.into(),
                    remaining.to_string(),
                ),
            ])
        };
        let mut arguments: Vec<OsString> = vec![format!("+{toolchain}").into(), "fmt".into()];
        match &scoped {
            Some(packages) => {
                for package in packages {
                    arguments.push("-p".into());
                    arguments.push(package.into());
                }
            }
            None => arguments.push("--all".into()),
        }
        arguments.extend(["--".into(), "--check".into()]);
        self.command(source, "cargo.exe", &arguments, environment)?;
        Ok(())
    }

    fn script_calls(&self, policy: &Path, source: &Path, calls: &[ScriptCall]) -> Result<()> {
        let calls_id = self.sequence.fetch_add(1, Ordering::Relaxed);
        let calls_file = self.directory.join(format!("script-calls-{calls_id}.json"));
        fs::write(
            &calls_file,
            serde_json::to_vec(calls).map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        self.script(
            source,
            policy,
            "check_push_snapshot.ps1",
            &["-CallsFile".into(), calls_file.into_os_string()],
        )
    }

    fn static_closure_calls(source: &Path, plan: &Selection) -> Vec<ScriptCall> {
        let mut calls = Vec::new();
        let has_files = |paths: &[&str]| paths.iter().all(|path| source.join(path).is_file());
        let cache_test = "test_tools_cache_inputs.ps1";
        let ci_tool = ".github/actions/ci-tool/action.yml";
        if plan.cache_closures && source.join("Cargo.lock").is_file() {
            if has_files(&[
                ".github/actions/check-rust/action.yml",
                ".github/actions/bonsai-tools/action.yml",
            ]) {
                for case in [
                    "lane_dependency_and_embedded_closures_hashed",
                    "real_dependency_embedded_closure_hashed",
                ] {
                    calls.push(ScriptCall {
                        script: cache_test,
                        parameters: BTreeMap::from([
                            ("Case", serde_json::json!(case)),
                            ("CandidateRoot", serde_json::json!(source)),
                        ]),
                    });
                }
            }
            if source.join(ci_tool).is_file() {
                calls.push(ScriptCall {
                    script: cache_test,
                    parameters: BTreeMap::from([
                        (
                            "Case",
                            serde_json::json!("ci_tool_dependency_and_embedded_closure_hashed"),
                        ),
                        ("CandidateRoot", serde_json::json!(source)),
                    ]),
                });
            }
        }
        calls
    }

    fn candidate_adapter_calls(source: &Path, plan: &Selection) -> Vec<ScriptCall> {
        // Assertions and support come from the committed checking policy. Inputs
        // come from this outgoing snapshot even when it is not checking HEAD.
        // Candidate fixture scripts are never used, so later controls can also
        // exercise historical adapters that did not yet contain those fixtures.
        let mut calls = Vec::new();
        let mut add = |script, arguments: &[(&'static str, &str)]| {
            let mut parameters: BTreeMap<_, _> = arguments
                .iter()
                .map(|&(key, value)| (key, serde_json::json!(value)))
                .collect();
            parameters.insert("CandidateRoot", serde_json::json!(source));
            calls.push(ScriptCall { script, parameters });
        };
        let cache_test = "test_tools_cache_inputs.ps1";
        for action in &plan.cache_actions {
            for case in [
                "mixed_case_names_have_same_build_identity",
                "environment_fixture_preserves_absent_and_empty_values",
            ] {
                add(cache_test, &[("Case", case), ("EnvironmentAction", action)]);
            }
        }
        if plan.source_fixture {
            add(
                "test_source_checks.ps1",
                &[("Case", "main_push_always_records_source_verdict")],
            );
        }
        if plan.rust_toolchain_fixture
            && source
                .join(".github/actions/rust-toolchain/action.yml")
                .is_file()
        {
            add("test_rust_toolchain.ps1", &[]);
        }
        calls
    }

    #[cfg(test)]
    fn adapter_calls(source: &Path, plan: &Selection) -> Vec<ScriptCall> {
        let mut calls = Self::static_closure_calls(source, plan);
        calls.extend(Self::candidate_adapter_calls(source, plan));
        calls
    }

    fn native_adapter_checks(source: &Path, plan: &Selection) -> Result<()> {
        let has_files = |paths: &[&str]| paths.iter().all(|path| source.join(path).is_file());
        if plan.foundation_handoff
            && has_files(&[
                ".github/workflows/foundation.yml",
                ".github/workflows/release.yml",
                ".github/ci/impact.json",
                "config/rust-packages.json",
                ".github/actions/check-rust/action.yml",
                ".github/actions/use-bonsai-tools/action.yml",
                "tools/ci/src/checks/mod.rs",
            ])
        {
            super::super::workflow_contracts::verify_foundation_handoff(source, true)?;
        }
        if plan.device_concurrency
            && has_files(&[
                ".github/workflows/sandbox-qualification.yml",
                ".github/workflows/tts-evaluation.yml",
            ])
        {
            super::super::workflow_contracts::verify_device_concurrency(source)?;
        }
        if plan.ci_bootstrap_cache && source.join(".github/actions/ci-tool/action.yml").is_file() {
            super::super::workflow_contracts::verify_ci_bootstrap_codegen(source)?;
        }
        if plan.source_fixture
            && has_files(&[
                ".github/workflows/source-checks.yml",
                ".github/workflows/foundation.yml",
            ])
        {
            super::super::workflow_contracts::verify_source_checks_workflow(source)?;
        }
        Ok(())
    }

    #[cfg(not(test))]
    fn cargo_stage(
        &self,
        source: &Path,
        stage: &str,
        arguments: &[OsString],
        environment: &BTreeMap<String, String>,
    ) -> Result<()> {
        let started = Instant::now();
        self.command(source, "cargo.exe", arguments, environment.clone())?;
        let _ = writeln!(
            std::io::stderr().lock(),
            "[push-check] {stage} passed ({}).",
            format_elapsed(started.elapsed())
        );
        Ok(())
    }

    #[cfg(not(test))]
    fn commit_subject(&self, root: &Path, commit: &str) -> Result<String> {
        let raw = self.git(root, &["log", "-1", "--format=%s", commit])?;
        Ok(std::str::from_utf8(&raw)
            .map_err(|error| error.to_string())?
            .trim()
            .to_owned())
    }

    #[cfg(not(test))]
    fn is_version_only_cargo_toml_diff(
        &self,
        root: &Path,
        bases: &[String],
        commit: &str,
        paths: &[String],
    ) -> Result<bool> {
        let touches_cargo_toml = paths
            .iter()
            .any(|path| path == "Cargo.toml" || path.ends_with("/Cargo.toml"));
        if !touches_cargo_toml {
            return Ok(true);
        }
        if bases.is_empty() {
            return Ok(false);
        }
        for base in bases {
            let diff = self.git(
                root,
                &[
                    "diff",
                    "-U0",
                    &format!("{base}..{commit}"),
                    "--",
                    "Cargo.toml",
                    "*/Cargo.toml",
                ],
            )?;
            let Ok(text) = std::str::from_utf8(&diff) else {
                return Ok(false);
            };
            if !is_version_only_cargo_toml_diff_text(text) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    #[cfg(not(test))]
    fn cargo_checks(
        &mut self,
        root: &Path,
        commit: &str,
        bases: &[String],
        source: &Path,
        paths: &[String],
        plan: &Selection,
    ) -> Result<()> {
        if !source.join("config/rust-packages.json").is_file()
            || !source.join(".github/ci/impact.json").is_file()
        {
            return Ok(());
        }
        let impact_bytes =
            fs::read(source.join(".github/ci/impact.json")).map_err(|error| error.to_string())?;
        let impact_config: serde_json::Value =
            serde_json::from_slice(&impact_bytes).map_err(|error| error.to_string())?;
        let (impact_plan, workspace) =
            crate::impact::select_with_workspace(source, paths, false, &impact_config, "pre-push")?;
        let affected: BTreeSet<String> = impact_plan.packages.into_iter().collect();
        // Release scripts can select the release group with no changed Cargo package.
        if affected.is_empty()
            && !plan.workspace_registry
            && !plan.hexagon_locks
            && !plan.release_tools
        {
            return Ok(());
        }
        let toolchain = super::super::push_format::toolchain(source)?;
        let cache_target = std::env::var_os("BONSAI_PUSH_CARGO_TARGET_DIR")
            .filter(|value| !value.is_empty())
            .map(PathBuf::from);
        let cache_enabled = cache_target.is_some();
        let target_dir = cache_target.unwrap_or_else(|| self.directory.join("cargo-target"));
        fs::create_dir_all(&target_dir).map_err(|error| error.to_string())?;
        let target_dir = super::canonical_path(target_dir)?;
        if cache_enabled && !self.pruned_target_cache {
            Self::prune_target_cache(
                &target_dir,
                PUSH_CACHE_INCREMENTAL_LIMIT_BYTES,
                PUSH_CACHE_HARD_LIMIT_BYTES,
            )?;
            self.pruned_target_cache = true;
        }
        let manifest = source.join("Cargo.toml");
        let target_dir_str = target_dir
            .to_str()
            .ok_or("Push cargo target path must be UTF-8.")?;
        if target_dir_str.contains(['{', '}']) {
            return Err(
                "Push cargo target path cannot contain build-directory template braces.".into(),
            );
        }
        let check_env = BTreeMap::from([
            (
                "CARGO_UNSTABLE_CHECKSUM_FRESHNESS".to_string(),
                "true".to_string(),
            ),
            ("CARGO_BUILD_FINGERPRINT".to_string(), "content".to_string()),
            (
                "CARGO_BUILD_BUILD_DIR".to_string(),
                target_dir_str.to_string(),
            ),
            ("CARGO_INCREMENTAL".to_string(), "0".to_string()),
        ]);
        let test_env = BTreeMap::from([
            (
                "CARGO_UNSTABLE_CHECKSUM_FRESHNESS".to_string(),
                "true".to_string(),
            ),
            ("CARGO_BUILD_FINGERPRINT".to_string(), "content".to_string()),
            (
                "CARGO_BUILD_BUILD_DIR".to_string(),
                target_dir_str.to_string(),
            ),
            ("CARGO_INCREMENTAL".to_string(), "1".to_string()),
        ]);

        let debug_dir = target_dir.join("aarch64-pc-windows-msvc").join("debug");
        let saved_helpers: Vec<(PathBuf, Vec<u8>)> = [
            ("push-checker.json", "bonsai-ci.exe"),
            ("push-recovery.json", "bonsai-push-recovery.exe"),
        ]
        .into_iter()
        .filter_map(|(receipt, binary)| {
            if target_dir.join(receipt).is_file() {
                let path = debug_dir.join(binary);
                fs::read(&path).ok().map(|bytes| (path, bytes))
            } else {
                None
            }
        })
        .collect();

        let base_cargo_args = |subcommand: &str, target: &str| -> Vec<OsString> {
            vec![
                format!("+{toolchain}").into(),
                subcommand.into(),
                "--quiet".into(),
                "--locked".into(),
                "--offline".into(),
                "--manifest-path".into(),
                manifest.as_os_str().into(),
                "--target".into(),
                target.into(),
                "--target-dir".into(),
                target_dir.as_os_str().into(),
            ]
        };
        let test_cargo_args = || {
            let mut args = base_cargo_args("test", "aarch64-pc-windows-msvc");
            // These local regressions need assertions and exit statuses, but no PDBs or opt-level=1 codegen.
            args.extend([
                "--config".into(),
                "profile.test.opt-level=0".into(),
                "--config".into(),
                "profile.test.debug=0".into(),
            ]);
            args
        };

        let result = (|| -> Result<()> {
            let version_only_release = if super::is_version_only_release_paths(paths) {
                let subject = self.commit_subject(root, commit)?;
                if super::is_version_only_release_commit(&subject, paths)
                    && self.is_version_only_cargo_toml_diff(root, bases, commit, paths)?
                {
                    Some(subject)
                } else {
                    None
                }
            } else {
                None
            };
            let scope = cargo_check_scope(
                version_only_release.is_some(),
                &affected,
                plan,
                paths,
                &workspace,
            );
            if let Some(subject) = &version_only_release {
                let workspace_check = if scope.workspace_check {
                    "workspace cargo check, "
                } else {
                    ""
                };
                let _ = writeln!(
                    std::io::stderr().lock(),
                    "[push-check] Version-only release commit ({subject}): running {workspace_check}bonsai-ci Clippy and tests.",
                );
            }
            let append_standard_workspace_packages = |args: &mut Vec<OsString>| {
                for package in workspace
                    .packages
                    .keys()
                    .filter(|package| package.as_str() != "bonsai-speech-asr")
                {
                    args.push("-p".into());
                    args.push(package.into());
                }
            };
            // Always check the complete standard Windows workspace set when any
            // standard package is affected so Cargo resolves one invariant
            // unified feature graph and never thrashes cached dependency units.
            if scope.workspace_clippy {
                let mut args = base_cargo_args("clippy", "aarch64-pc-windows-msvc");
                args.push("--all-features".into());
                args.push("--all-targets".into());
                append_standard_workspace_packages(&mut args);
                args.extend(["--".into(), "-D".into(), "warnings".into()]);
                self.cargo_stage(source, "Windows workspace Clippy", &args, &check_env)?;
            } else {
                if scope.workspace_check {
                    let mut args = base_cargo_args("check", "aarch64-pc-windows-msvc");
                    args.push("--all-features".into());
                    args.push("--all-targets".into());
                    append_standard_workspace_packages(&mut args);
                    self.cargo_stage(source, "Windows workspace check", &args, &check_env)?;
                }
                if scope.ci_clippy_only {
                    let mut args = base_cargo_args("clippy", "aarch64-pc-windows-msvc");
                    args.extend([
                        "-p".into(),
                        "bonsai-ci".into(),
                        "--all-features".into(),
                        "--all-targets".into(),
                        "--".into(),
                        "-D".into(),
                        "warnings".into(),
                    ]);
                    self.cargo_stage(source, "Windows CI Clippy", &args, &check_env)?;
                }
            }

            if scope.asr_clippy {
                let mut args = base_cargo_args("clippy", "aarch64-pc-windows-msvc");
                args.extend([
                    "-p".into(),
                    "bonsai-speech-asr".into(),
                    "--no-default-features".into(),
                    "--features".into(),
                    "rust-qualification".into(),
                    "--all-targets".into(),
                    "--".into(),
                    "-D".into(),
                    "warnings".into(),
                ]);
                self.cargo_stage(source, "Windows ASR Clippy", &args, &check_env)?;
            }

            let linux_portable_affected = scope.linux_portable_clippy;
            let linux_ci_affected = scope.linux_ci_clippy;
            let linux_affected = linux_portable_affected || linux_ci_affected;
            let has_linux_target = if !linux_affected {
                false
            } else if let Some(rustlib) = Self::toolchain_root(&toolchain)
                .map(|root| root.join("lib").join("rustlib"))
                .filter(|path| path.is_dir())
            {
                rustlib.join("aarch64-unknown-linux-gnu").is_dir()
            } else {
                let installed = self.command(
                    source,
                    "rustup.exe",
                    &[
                        "target".into(),
                        "list".into(),
                        "--installed".into(),
                        "--toolchain".into(),
                        toolchain.clone().into(),
                    ],
                    BTreeMap::new(),
                )?;
                let installed_text =
                    std::str::from_utf8(&installed).map_err(|error| error.to_string())?;
                installed_text
                    .lines()
                    .any(|line| line.trim() == "aarch64-unknown-linux-gnu")
            };
            if has_linux_target {
                if linux_portable_affected {
                    let mut args = base_cargo_args("clippy", "aarch64-unknown-linux-gnu");
                    args.push("--all-targets".into());
                    for package in PORTABLE_LINUX_CRATES
                        .into_iter()
                        .filter(|package| workspace.packages.contains_key(*package))
                    {
                        args.push("-p".into());
                        args.push(package.into());
                    }
                    args.extend(["--".into(), "-D".into(), "warnings".into()]);
                    self.cargo_stage(source, "Linux portable Clippy", &args, &check_env)?;
                }
                if linux_ci_affected {
                    let mut args = base_cargo_args("clippy", "aarch64-unknown-linux-gnu");
                    args.extend([
                        "-p".into(),
                        "bonsai-ci".into(),
                        "--no-default-features".into(),
                        "--all-targets".into(),
                        "--".into(),
                        "-D".into(),
                        "warnings".into(),
                    ]);
                    self.cargo_stage(source, "Linux CI Clippy", &args, &check_env)?;
                }
            } else if linux_affected {
                let _ = writeln!(
                    std::io::stderr().lock(),
                    "[push-check] Linux Clippy skipped (cross target not installed; will run in CI)."
                );
            }

            // Check analyzers before paying to link and run the selected tests.
            if scope.ci_tests {
                let mut test_args = test_cargo_args();
                test_args.extend([
                    "-p".into(),
                    "bonsai-ci".into(),
                    "--lib".into(),
                    "--test".into(),
                    "routing".into(),
                    "--".into(),
                    "--skip".into(),
                    "push_sanity_".into(),
                ]);
                self.cargo_stage(source, "CI Rust regression tests", &test_args, &test_env)?;
            }

            if scope.run_hexagon || scope.run_release {
                let mut tools_args = test_cargo_args();
                // The workspace's wildcard dependency override otherwise builds
                // these generated kernels at O2 even with test.opt-level=0.
                // Keep the full tools feature graph and every selected test.
                for package in [
                    "nano-gemm-c32",
                    "nano-gemm-c64",
                    "nano-gemm-f32",
                    "nano-gemm-f64",
                    "faer",
                ] {
                    tools_args.push("--config".into());
                    tools_args.push(format!("profile.test.package.{package}.opt-level=0").into());
                }
                tools_args.extend([
                    "-p".into(),
                    "bonsai-tools".into(),
                    "--lib".into(),
                    "--".into(),
                ]);
                if scope.run_hexagon {
                    tools_args.push("hexagon_tools::public_control".into());
                    tools_args.push(
                        "hexagon_policy::audit::tests::payload_ledgers_preserve_exact_totals_and_native_fixture_inputs"
                            .into(),
                    );
                }
                if scope.run_release {
                    tools_args.push("release_package".into());
                    tools_args.push("release_tool::".into());
                }
                self.cargo_stage(
                    source,
                    "native tools regression tests",
                    &tools_args,
                    &test_env,
                )?;
            }

            Ok(())
        })();

        for (path, bytes) in saved_helpers {
            if fs::read(&path).ok().as_deref() != Some(bytes.as_slice()) {
                let _ = fs::write(path, bytes);
            }
        }

        result
    }

    #[cfg(test)]
    fn adapter_checks(&mut self, policy: &Path, source: &Path, plan: &Selection) -> Result<()> {
        Self::native_adapter_checks(source, plan)?;
        self.script_calls(policy, source, &Self::adapter_calls(source, plan))
    }
}

const PORTABLE_LINUX_CRATES: [&str; 7] = [
    "bonsai-artifacts",
    "bonsai-audio",
    "bonsai-cpu-policy",
    "bonsai-broker",
    "bonsai-markdown",
    "bonsai-markdown-wire",
    "bonsai-speech-service",
];

#[derive(Debug, PartialEq, Eq)]
struct CargoCheckScope {
    workspace_clippy: bool,
    workspace_check: bool,
    asr_clippy: bool,
    ci_clippy_only: bool,
    linux_portable_clippy: bool,
    linux_ci_clippy: bool,
    ci_tests: bool,
    run_hexagon: bool,
    run_release: bool,
}

fn normalize_version_only_toml_line(line: &str) -> Option<String> {
    let line = line.strip_suffix('\r').unwrap_or(line);
    if line.trim_start().starts_with('[') {
        return None;
    }
    let parsed = toml::de::DeTable::parse(line).ok()?;
    let table = parsed.get_ref();
    if table.len() != 1 {
        return None;
    }
    let (key, item) = table.iter().next()?;
    let key = key.get_ref().as_ref();
    let value = item.get_ref();
    let span = if key == "version" {
        let version = value.as_str()?;
        if !super::is_exact_semver_core(version) {
            return None;
        }
        item.span()
    } else if key != "rust-version" {
        let (req, span) = if let Some(req) = value.as_str() {
            (req, item.span())
        } else if let Some(inline) = value.as_table() {
            // Reject dotted keys (e.g. `foo.version = "1.0.0"`) so only inline tables match.
            if !line
                .get(item.span())
                .is_some_and(|raw| raw.starts_with('{') && raw.ends_with('}'))
            {
                return None;
            }
            let ver = inline.get("version")?;
            (ver.get_ref().as_str()?, ver.span())
        } else {
            return None;
        };
        let core = req.strip_prefix('=').unwrap_or(req);
        if !super::is_exact_semver_core(core) {
            return None;
        }
        span
    } else {
        return None;
    };
    let raw_value = line.get(span.clone())?;
    let replacement = if raw_value.starts_with("\"= ") || raw_value.starts_with("\"=") {
        "\"=<VERSION>\""
    } else {
        "\"<VERSION>\""
    };
    let mut normalized = line.to_owned();
    normalized.replace_range(span, replacement);
    Some(normalized)
}

fn flush_version_only_hunk(removed: &mut Vec<&str>, added: &mut Vec<&str>) -> bool {
    if removed.is_empty() && added.is_empty() {
        return true;
    }
    if removed.len() != added.len() {
        return false;
    }
    for (old, new) in removed.drain(..).zip(added.drain(..)) {
        let Some(old_norm) = normalize_version_only_toml_line(old) else {
            return false;
        };
        let Some(new_norm) = normalize_version_only_toml_line(new) else {
            return false;
        };
        if old_norm != new_norm {
            return false;
        }
    }
    true
}

fn is_version_only_cargo_toml_diff_text(diff: &str) -> bool {
    let mut in_hunk = false;
    let mut removed = Vec::new();
    let mut added = Vec::new();
    for line in diff.lines() {
        if line.starts_with("diff --git ") {
            if !flush_version_only_hunk(&mut removed, &mut added) {
                return false;
            }
            in_hunk = false;
            continue;
        }
        if line.starts_with("@@ ") {
            if !flush_version_only_hunk(&mut removed, &mut added) {
                return false;
            }
            in_hunk = true;
            continue;
        }
        if !in_hunk {
            if line.starts_with("new file mode ") || line.starts_with("deleted file mode ") {
                return false;
            }
            continue;
        }
        if let Some(old) = line.strip_prefix('-') {
            if !added.is_empty() {
                return false;
            }
            removed.push(old);
        } else if let Some(new) = line.strip_prefix('+') {
            added.push(new);
        } else if line.starts_with("\\ No newline at end of file") {
            continue;
        } else {
            return false;
        }
    }
    flush_version_only_hunk(&mut removed, &mut added)
}

fn format_packages(source: &Path, paths: &[String]) -> Option<Vec<String>> {
    if paths.is_empty() {
        return None;
    }
    let mut rs_paths = Vec::new();
    for path in paths {
        if path.starts_with("third_party/") {
            continue;
        }
        let file_name = Path::new(path).file_name().and_then(|name| name.to_str());
        if path == "rust-toolchain.toml"
            || path.ends_with("Cargo.toml")
            || path.starts_with(".cargo/")
            || matches!(file_name, Some("rustfmt.toml" | ".rustfmt.toml"))
        {
            return None;
        }
        if super::extension(path, "rs") && source.join(path).is_file() {
            rs_paths.push(path.as_str());
        }
    }
    if rs_paths.is_empty() {
        return Some(Vec::new());
    }
    let canonical = source.canonicalize().ok()?;
    let workspace = crate::impact::workspace::read(&canonical).ok()?;
    let mut packages = BTreeSet::new();
    for path in rs_paths {
        let matched = workspace
            .packages
            .iter()
            .filter(|(_, pkg)| {
                if pkg.directory == "." {
                    true
                } else {
                    path.strip_prefix(&pkg.directory)
                        .is_some_and(|suffix| suffix.starts_with('/'))
                }
            })
            .max_by_key(|(_, pkg)| {
                if pkg.directory == "." {
                    0
                } else {
                    pkg.directory.len()
                }
            })
            .map(|(name, _)| name)?;
        packages.insert(matched.clone());
    }
    Some(packages.into_iter().collect())
}

fn is_hexagon_tools_path(path: &str) -> bool {
    path.starts_with("tools/bonsai/") && path.contains("hexagon")
}

fn cargo_check_scope(
    version_only_release: bool,
    affected: &BTreeSet<String>,
    plan: &Selection,
    paths: &[String],
    workspace: &crate::impact::workspace::Workspace,
) -> CargoCheckScope {
    let has_ci = workspace.packages.contains_key("bonsai-ci");
    let has_standard_packages = workspace
        .packages
        .keys()
        .any(|package| package.as_str() != "bonsai-speech-asr");
    if version_only_release {
        let needs_workspace_check = has_standard_packages
            && paths.iter().any(|path| {
                path == "Cargo.toml"
                    || path.ends_with("/Cargo.toml")
                    || path == "Cargo.lock"
                    || path == "config/prism-inference.lock.json"
            });
        return CargoCheckScope {
            workspace_clippy: false,
            workspace_check: needs_workspace_check,
            asr_clippy: false,
            ci_clippy_only: has_ci,
            linux_portable_clippy: false,
            linux_ci_clippy: has_ci,
            ci_tests: has_ci,
            run_hexagon: false,
            run_release: false,
        };
    }
    let non_asr_affected: Vec<&str> = affected
        .iter()
        .map(String::as_str)
        .filter(|package| *package != "bonsai-speech-asr")
        .collect();
    let ci_only = has_ci && non_asr_affected.as_slice() == ["bonsai-ci"];
    CargoCheckScope {
        workspace_clippy: !non_asr_affected.is_empty() && !ci_only,
        workspace_check: false,
        asr_clippy: affected.contains("bonsai-speech-asr"),
        ci_clippy_only: ci_only,
        linux_portable_clippy: affected
            .iter()
            .any(|package| PORTABLE_LINUX_CRATES.contains(&package.as_str())),
        linux_ci_clippy: (affected.contains("bonsai-ci") || plan.workspace_registry) && has_ci,
        ci_tests: affected.contains("bonsai-ci") || plan.workspace_registry,
        run_hexagon: plan.hexagon_locks
            || (affected.contains("bonsai-tools")
                && paths.iter().any(|path| is_hexagon_tools_path(path))),
        run_release: plan.release_tools && workspace.packages.contains_key("bonsai-tools"),
    }
}

fn paths(raw: &[u8]) -> Result<Vec<String>> {
    raw.split(|byte| *byte == 0)
        .filter(|path| !path.is_empty())
        .map(|path| {
            std::str::from_utf8(path)
                .map(str::to_owned)
                .map_err(|error| error.to_string())
        })
        .collect()
}

fn verify_lockfiles_in_dir(dir: &Path, prefix: Option<&str>) -> Result<()> {
    if !dir.is_dir() {
        return Ok(());
    }
    for entry in fs::read_dir(dir).map_err(|error| error.to_string())? {
        let entry = entry.map_err(|error| error.to_string())?;
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|value| value.to_str()) else {
            continue;
        };
        if !name.ends_with(".lock.json") {
            continue;
        }
        if let Some(expected_prefix) = prefix
            && !name.starts_with(expected_prefix)
        {
            continue;
        }
        if entry
            .file_type()
            .map_err(|error| error.to_string())?
            .is_file()
        {
            let bytes = fs::read(&path).map_err(|error| error.to_string())?;
            let _: serde_json::Value = serde_json::from_slice(&bytes).map_err(|error| {
                format!(
                    "Push blocked: invalid Hexagon lockfile JSON {}: {error}",
                    path.display()
                )
            })?;
        }
    }
    Ok(())
}

fn verify_hexagon_locks(source: &Path, paths: &[String]) -> Result<()> {
    verify_lockfiles_in_dir(&source.join("tools/hexagon"), None)?;
    verify_lockfiles_in_dir(&source.join("config"), Some("hexagon-"))?;

    let lock_rel = "tools/hexagon/windows-queue-abi.lock.json";
    let c_rel = "tools/hexagon/windows_queue_abi.c";
    let lock_path = source.join(lock_rel);
    let c_path = source.join(c_rel);
    if !lock_path.is_file() {
        if paths.iter().any(|path| path == lock_rel || path == c_rel) || c_path.is_file() {
            return Err(format!("Push blocked: missing {lock_rel}."));
        }
        return Ok(());
    }

    let raw = fs::read(&lock_path).map_err(|error| error.to_string())?;
    let document: serde_json::Value = serde_json::from_slice(&raw)
        .map_err(|error| format!("Push blocked: invalid {lock_rel}: {error}"))?;
    if document
        .get("schemaVersion")
        .and_then(serde_json::Value::as_u64)
        != Some(1)
    {
        return Err(format!(
            "Push blocked: {lock_rel} must declare integer schemaVersion 1."
        ));
    }
    let inputs = document
        .get("publicInputs")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| format!("Push blocked: {lock_rel} must declare publicInputs array."))?;
    let mut pinned = BTreeSet::new();
    for input in inputs {
        let object = input.as_object().ok_or_else(|| {
            format!("Push blocked: {lock_rel} publicInputs entries must be JSON objects.")
        })?;
        let name = object
            .get("name")
            .and_then(serde_json::Value::as_str)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| format!("Push blocked: {lock_rel} publicInput missing name."))?;
        if !pinned.insert(name.to_owned()) {
            return Err(format!(
                "Push blocked: duplicate publicInput '{name}' in {lock_rel}."
            ));
        }
        let bytes = object
            .get("bytes")
            .and_then(serde_json::Value::as_u64)
            .filter(|value| *value > 0)
            .ok_or_else(|| format!("Push blocked: {lock_rel} entry '{name}' invalid bytes."))?;
        let _ = bytes;
        let sha256 = object
            .get("sha256")
            .and_then(serde_json::Value::as_str)
            .filter(|value| crate::impact::workspace::is_lower_hex(value, 64))
            .ok_or_else(|| format!("Push blocked: {lock_rel} entry '{name}' invalid sha256."))?;
        let _ = sha256;
        let revision = object
            .get("revision")
            .and_then(serde_json::Value::as_str)
            .filter(|value| {
                matches!(value.len(), 40 | 64) && value.bytes().all(|byte| byte.is_ascii_hexdigit())
            })
            .ok_or_else(|| format!("Push blocked: {lock_rel} entry '{name}' invalid revision."))?;
        let _ = revision;
        let url = object
            .get("url")
            .and_then(serde_json::Value::as_str)
            .filter(|value| value.starts_with("https://"))
            .ok_or_else(|| format!("Push blocked: {lock_rel} entry '{name}' invalid url."))?;
        let _ = url;
    }

    if !pinned.contains("AEEStdDef.h") {
        return Err(format!(
            "Push blocked: {lock_rel} must pin transitive public header AEEStdDef.h."
        ));
    }

    if c_path.is_file() {
        let c_text = fs::read_to_string(&c_path).map_err(|error| error.to_string())?;
        for (index, line) in c_text.lines().enumerate() {
            let trimmed = line.trim_start();
            if let Some(after_include) = trimmed.strip_prefix("#include") {
                let after = after_include.trim_start();
                if let Some(quoted) = after.strip_prefix('"')
                    && let Some((header, _)) = quoted.split_once('"')
                    && !pinned.contains(header)
                {
                    return Err(format!(
                        "Push blocked: {c_rel}:{} includes \"{header}\" which is missing from {lock_rel}.",
                        index + 1
                    ));
                }
            }
        }
    }

    Ok(())
}

fn finalize_with_cleanup(result: Result<String>, cleanup: Result<()>) -> Result<String> {
    match (result, cleanup) {
        (Err(primary), Err(cleanup_error)) => {
            let mut output = std::io::stderr().lock();
            let _ = writeln!(output, "{cleanup_error}");
            Err(primary)
        }
        (Err(primary), Ok(())) => Err(primary),
        (Ok(_), Err(cleanup_error)) => Err(cleanup_error),
        (Ok(summary), Ok(())) => Ok(summary),
    }
}

pub(super) fn prepare_prism(root: &Path, revision: &str) -> Result<String> {
    // Reserve five seconds for owned process-tree teardown inside the three-minute allowance.
    const WORK_LIMIT: Duration = Duration::from_secs(175);
    let started = Instant::now();
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| error.to_string())?
        .as_nanos();
    let temporary = super::canonical_path(std::env::temp_dir())?;
    let directory = temporary.join(format!(
        "bonsai-prism-prepare-{}-{nonce}",
        std::process::id()
    ));
    fs::create_dir(&directory).map_err(|error| error.to_string())?;
    let work = PushCheckSession {
        directory,
        started,
        sequence: AtomicUsize::new(0),
        pruned_target_cache: false,
    };
    let result = (|| {
        let source = work.bounded_command(
            root,
            "git.exe",
            &[
                "show".into(),
                format!("{revision}:.github/ci/Check-PushSanity.ps1").into(),
            ],
            BTreeMap::from([("GIT_NO_REPLACE_OBJECTS".into(), "1".into())]),
            WORK_LIMIT,
        )?;
        let adapter = work.directory.join("Check-PushSanity.ps1");
        fs::write(&adapter, source).map_err(|error| error.to_string())?;
        let arguments = [
            "-NoLogo".into(),
            "-NoProfile".into(),
            "-NonInteractive".into(),
            "-File".into(),
            adapter.into_os_string(),
            "-Root".into(),
            root.as_os_str().into(),
            "-Prepare".into(),
        ];
        let output =
            work.bounded_command(root, "pwsh.exe", &arguments, BTreeMap::new(), WORK_LIMIT)?;
        String::from_utf8(output).map_err(|error| error.to_string())
    })();
    finalize_with_cleanup(result, PushCheckSession::remove_entry(&work.directory))
}

pub(super) fn check_prism_release(root: &Path, cache: &Path) -> Result<String> {
    // Fetch and Clippy share one allowance, with five seconds reserved for Job teardown.
    const WORK_LIMIT: Duration = Duration::from_secs(175);
    const TARGET: &str = "aarch64-pc-windows-msvc";
    if !cfg!(target_arch = "aarch64") || !root.is_absolute() || !cache.is_absolute() {
        return Err(
            "Prism release analysis requires native Windows ARM64 and absolute paths.".into(),
        );
    }
    let cache_text = cache.to_str().ok_or("Prism release cache must be UTF-8.")?;
    let started = Instant::now();
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| error.to_string())?
        .as_nanos();
    let temporary = super::canonical_path(std::env::temp_dir())?;
    let directory = temporary.join(format!(
        "bonsai-prism-release-{}-{nonce}",
        std::process::id()
    ));
    fs::create_dir(&directory).map_err(|error| error.to_string())?;
    let before = power_snapshot();
    let work = PushCheckSession {
        directory,
        started,
        sequence: AtomicUsize::new(0),
        pruned_target_cache: false,
    };
    let result = (|| {
        let toolchain = super::super::push_format::toolchain(root)?;
        let toolchain_arg = format!("+{toolchain}");
        let fetch = [
            toolchain_arg.as_str(),
            "fetch",
            "--locked",
            "--target",
            TARGET,
        ]
        .map(OsString::from);
        let environment = BTreeMap::from([
            ("RUSTUP_AUTO_INSTALL".into(), "0".into()),
            ("CARGO_NET_OFFLINE".into(), "false".into()),
        ]);
        work.bounded_command(root, "cargo.exe", &fetch, environment, WORK_LIMIT)?;

        let clippy = [
            toolchain_arg.as_str(),
            "clippy",
            "--quiet",
            "--keep-going",
            "--locked",
            "--offline",
            "--release",
            "--target",
            TARGET,
            "--target-dir",
            cache_text,
            "-p",
            "prism-inference",
            "-p",
            "prism-inference-server",
            "-p",
            "bonsai-hexagon-native",
            "-p",
            "bonsai-hexagon-runtime",
            "--all-targets",
            "--features",
            "prism-inference/parallel-rows,prism-inference-server/parallel-rows",
            "--",
            "-D",
            "warnings",
        ]
        .map(OsString::from);
        let environment = BTreeMap::from([
            ("RUSTUP_AUTO_INSTALL".into(), "0".into()),
            ("CARGO_UNSTABLE_CHECKSUM_FRESHNESS".into(), "true".into()),
            ("CARGO_BUILD_FINGERPRINT".into(), "content".into()),
            ("CARGO_BUILD_BUILD_DIR".into(), cache_text.into()),
            ("CARGO_INCREMENTAL".into(), "0".into()),
            // This wins over inherited RUSTFLAGS and matches the bundle's static CRT target.
            (
                "CARGO_ENCODED_RUSTFLAGS".into(),
                "-Ctarget-feature=+crt-static".into(),
            ),
        ]);
        work.bounded_command(root, "cargo.exe", &clippy, environment, WORK_LIMIT)?;
        Ok("Prism bundle Release Clippy passed for the staged source.".into())
    })();
    let cleanup = PushCheckSession::remove_entry(&work.directory);
    let after = power_snapshot();
    let _ = writeln!(
        std::io::stderr().lock(),
        "Prism release analysis power before [{before}], after [{after}]. Elapsed {:?}.",
        work.started.elapsed()
    );
    finalize_with_cleanup(result, cleanup)
}

pub(super) fn power_snapshot() -> String {
    use bonsai_windows_process::EnergySaverStatus;

    let power = bonsai_windows_process::power_status().ok();
    let ac = match power.and_then(|status| status.ac_online) {
        Some(true) => "Online",
        Some(false) => "Offline",
        None => "unknown",
    };
    let charge = power
        .and_then(|status| status.battery_percent)
        .map_or_else(|| "unknown".into(), |percent| format!("{percent}%"));
    let saver = match bonsai_windows_process::energy_saver_status() {
        Ok(EnergySaverStatus::Off) => "off",
        Ok(EnergySaverStatus::Standard) => "on (standard)",
        Ok(EnergySaverStatus::HighSavings) => "on (high savings)",
        Err(_) => "unknown",
    };
    format!("AC={ac}, {charge}, Energy Saver={saver}")
}

fn main_related_updates(updates: &[RefUpdate]) -> impl Iterator<Item = (&str, &str)> {
    updates
        .iter()
        .filter(|update| update.remote_ref != "refs/heads/main")
        .map(|update| (update.remote_ref.as_str(), update.local_oid.as_str()))
}

pub(super) fn check(
    root: &Path,
    policy: &Path,
    updates: &[RefUpdate],
    bootstrap_milliseconds: u64,
) -> Result<String> {
    if !cfg!(target_arch = "aarch64") {
        return Err("Push sanity requires native Windows ARM64.".into());
    }
    if bootstrap_milliseconds >= 270_000 {
        return Err("Push sanity bootstrap exhausted the shared allowance; push blocked.".into());
    }
    let started = Instant::now()
        .checked_sub(Duration::from_millis(bootstrap_milliseconds))
        .ok_or("Push bootstrap start predates the monotonic clock.")?;
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| error.to_string())?
        .as_nanos();
    let temporary = super::canonical_path(std::env::temp_dir())?;
    let directory = temporary.join(format!("bonsai-push-sanity-{}-{nonce}", std::process::id()));
    fs::create_dir(&directory).map_err(|error| error.to_string())?;
    let before = power_snapshot();
    let mut work = PushCheckSession {
        directory,
        started,
        sequence: AtomicUsize::new(0),
        pruned_target_cache: false,
    };
    let result = (|| {
        let cache_target = std::env::var_os("BONSAI_PUSH_CARGO_TARGET_DIR")
            .filter(|value| !value.is_empty())
            .map(PathBuf::from);
        let reserved_tag = if let Some(main) = updates
            .iter()
            .find(|update| update.remote_ref == "refs/heads/main")
        {
            let common = work.git(
                root,
                &["rev-parse", "--path-format=absolute", "--git-common-dir"],
            )?;
            let common = std::str::from_utf8(&common).map_err(|error| error.to_string())?;
            super::super::coordinated_release::promotion::check_outgoing_main(
                Path::new(common.trim_end()),
                &main.remote_oid,
                &main.local_oid,
                main_related_updates(updates),
            )?
        } else {
            None
        };
        let commits = work.outgoing_tips(root, updates, cache_target.is_some())?;
        let count = commits.len();
        for (number, (commit, tip)) in commits.into_iter().enumerate() {
            let (source, _cache_lock) = if let Some(target_dir) = cache_target.as_ref() {
                let lock = work.lock_source_cache(target_dir)?;
                let stable_source = PushCheckSession::stable_source_dir(target_dir)?;
                let blobs = match tip.blobs {
                    Some(blobs) => blobs,
                    None => work.commit_tree_blobs(root, &commit)?,
                };
                work.sync_commit(root, &commit, number, target_dir, &stable_source, &blobs)?;
                (stable_source, Some(lock))
            } else {
                (work.snapshot(root, &commit, number)?, None)
            };
            if let Some(tag) = reserved_tag.as_deref() {
                // A reservation permits only the exact main commit and its
                // matching tag. Check that tip even for a version-only diff.
                super::super::release_validate::verify_release_source(&source, tag)
                    .and_then(|()| super::super::coordinated_release::verify_runner_pins(&source))
                    .map_err(|error| {
                        format!("Push blocked: reserved Runner {tag} at {commit}: {error}")
                    })?;
            }
            work.checks(root, policy, &commit, &tip.bases, &source, &tip.paths)?;
        }
        super::super::coordinated_release::promotion::check_outgoing_audit()?;
        let noun = if count == 1 { "commit" } else { "commits" };
        Ok(format!(
            "[push-check] Passed ({count} {noun}, {}).",
            format_elapsed(work.started.elapsed())
        ))
    })();
    // Only remove this invocation's verified direct child of system temporary storage.
    let cleanup = if work.directory.parent() != Some(temporary.as_path()) {
        Err("Push sanity scratch ownership changed.".into())
    } else {
        PushCheckSession::remove_entry(&work.directory)
            .map_err(|error| format!("Push sanity cleanup failed: {error}"))
    };
    let after = power_snapshot();
    if std::env::var_os("BONSAI_PUSH_WRAPPER_POWER").as_deref() != Some(std::ffi::OsStr::new("1")) {
        let mut output = std::io::stderr().lock();
        let _ = writeln!(
            output,
            "[push-check] Power: {before} -> {after} ({}).",
            format_elapsed(work.started.elapsed())
        );
    }
    finalize_with_cleanup(result, cleanup)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn main_related_updates_excludes_main_and_preserves_other_refs() {
        let candidate = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let base = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        let other = "cccccccccccccccccccccccccccccccccccccccc";
        let main_only = [RefUpdate {
            local_oid: candidate.into(),
            remote_ref: "refs/heads/main".into(),
            remote_oid: base.into(),
        }];
        assert_eq!(main_related_updates(&main_only).count(), 0);

        let mixed = [
            RefUpdate {
                local_oid: candidate.into(),
                remote_ref: "refs/heads/main".into(),
                remote_oid: base.into(),
            },
            RefUpdate {
                local_oid: candidate.into(),
                remote_ref: "refs/tags/v0.3.35".into(),
                remote_oid: "0000000000000000000000000000000000000000".into(),
            },
            RefUpdate {
                local_oid: other.into(),
                remote_ref: "refs/heads/other".into(),
                remote_oid: base.into(),
            },
        ];
        assert_eq!(
            main_related_updates(&mixed).collect::<Vec<_>>(),
            vec![
                ("refs/tags/v0.3.35", candidate),
                ("refs/heads/other", other)
            ]
        );
    }

    #[test]
    fn push_sanity_refreshes_stale_boundary_only_in_clean_current_checkout() -> Result<()> {
        let scratch = crate::impact::workspace::ScratchDir::new("Bonsai-PushBoundaryRefresh")?;
        let root = scratch.join("repo");
        let directory = scratch.join("check");
        fs::create_dir_all(root.join("tools/ci")).map_err(|error| error.to_string())?;
        fs::create_dir(&directory).map_err(|error| error.to_string())?;
        let work = PushCheckSession {
            directory,
            started: Instant::now(),
            sequence: AtomicUsize::new(0),
            pruned_target_cache: false,
        };
        work.git(&root, &["init", "--quiet"])?;
        work.git(&root, &["config", "core.autocrlf", "false"])?;
        let old_hash = const_hex::encode(
            bonsai_native_hash::hash_bytes(b"old").map_err(|error| error.to_string())?,
        );
        let exclusions = [".git", ".worktrees", "target", "third_party"]
            .map(|path| serde_json::json!({"path": path, "reason": "outside owned source"}));
        let edges = ["first.rs", "second.yml"].map(|path| {
            serde_json::json!({"path": path, "bytes": 3, "sha256": old_hash, "family": "build"})
        });
        let original = serde_json::json!({
            "schemaVersion": 1, "kind": "checked-in-native-retirement-boundary",
            "repository": "runner", "sourceRevision": "a".repeat(40),
            "exclusions": exclusions,
            "families": [{"id": "build", "obligations": ["Preserve the original control."], "retirementQualified": false}],
            "files": [],
            "edges": edges,
        });
        let original = serde_json::to_vec_pretty(&original).map_err(|error| error.to_string())?;
        let manifest_path = root.join(RUNNER_MANIFEST);
        fs::write(&manifest_path, &original).map_err(|error| error.to_string())?;
        fs::write(root.join("first.rs"), b"new").map_err(|error| error.to_string())?;
        fs::write(root.join("second.yml"), b"another new source")
            .map_err(|error| error.to_string())?;
        work.git(&root, &["add", "--all"])?;
        work.git(
            &root,
            &[
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                "-c",
                "core.hooksPath=",
                "commit",
                "--no-gpg-sign",
                "--quiet",
                "-m",
                "Stale boundary",
            ],
        )?;
        let revision = work.git(&root, &["rev-parse", "HEAD"])?;
        let revision = std::str::from_utf8(&revision)
            .map_err(|error| error.to_string())?
            .trim();
        let source = work.snapshot(&root, revision, 0)?;
        let patch = inspect_push_tip(&source, revision)?.ok_or("Expected a refresh patch.")?;
        let saved_patch = work.directory.with_extension("native-boundary.patch");

        fs::write(&manifest_path, b"local edit").map_err(|error| error.to_string())?;
        let blocked = work
            .refresh_native_boundary(&root, revision, &patch)
            .err()
            .ok_or("A dirty manifest must keep the push blocked.")?;
        assert!(blocked.contains("Refresh patch saved"), "{blocked}");
        assert_eq!(
            fs::read(&manifest_path).map_err(|error| error.to_string())?,
            b"local edit"
        );
        fs::remove_file(&saved_patch).map_err(|error| error.to_string())?;

        fs::write(&manifest_path, &original).map_err(|error| error.to_string())?;
        let blocked = work
            .refresh_native_boundary(&root, revision, &patch)
            .err()
            .ok_or("A refreshed manifest must keep the stale tip blocked.")?;
        assert!(blocked.contains("Refreshed"), "{blocked}");
        assert!(
            work.git(&root, &["diff", "--cached", "--name-only"])?
                .is_empty()
        );
        assert!(inspect_push_tip(&source, revision)?.is_some());
        assert!(inspect_push_tip(&root, revision)?.is_none());
        assert!(!saved_patch.exists());

        fs::write(source.join("extra.cpp"), b"new native source")
            .map_err(|error| error.to_string())?;
        let failure = inspect_push_tip(&source, revision)
            .err()
            .ok_or("Added native source must require an inventory change.")?;
        assert!(failure.contains("source set changed"), "{failure}");
        Ok(())
    }

    #[test]
    fn push_sanity_reports_parallel_failures_together_without_allowing_empty_errors() -> Result<()>
    {
        pre_cargo_result([Ok(()), Ok(()), Ok(()), Ok(())])?;
        assert_eq!(
            pre_cargo_result([
                Err("format".into()),
                Ok(()),
                Err("workflow startup".into()),
                Err("cache".into()),
            ]),
            Err("format\nworkflow startup\ncache".into())
        );
        assert!(pre_cargo_result([Ok(()), Err(String::new()), Ok(()), Ok(())]).is_err());
        Ok(())
    }

    #[test]
    fn push_sanity_failure_output_tail_only_retains_bounded_nonblank_bytes() -> Result<()> {
        let scratch = crate::impact::workspace::ScratchDir::new("BonsaiPushOutputTail")?;
        let path = scratch.path().join("command.stderr");
        assert!(command_output_tail(&path).is_none());
        fs::write(&path, "\r\n").map_err(|error| error.to_string())?;
        assert!(command_output_tail(&path).is_none());
        let output = format!("old output\n{}\nfinal error\n", "x".repeat(4096));
        fs::write(&path, output).map_err(|error| error.to_string())?;
        let tail = command_output_tail(&path).ok_or("Missing bounded failure output tail.")?;
        assert!(!tail.contains("old output"));
        assert!(tail.ends_with("final error"));
        assert!(tail.len() <= 4096);
        Ok(())
    }

    #[derive(serde::Deserialize)]
    struct PreparationOutcome {
        passed: bool,
        error: Option<String>,
    }

    fn run_preparation_batch() -> Result<BTreeMap<String, std::result::Result<(), String>>> {
        const SHARDS: [&[&str]; 8] = [
            &[
                "cargo_path_fallback_discovers_cargo_and_restores_path",
                "fresh_preparation_reaches_committed_bootstrap",
                "failed_preparation_invalidates_existing_receipt",
            ],
            &[
                "ordinary_push_archives_only_committed_policy",
                "stale_checker_recovers_from_committed_source",
                "malformed_checker_receipt_recovers_from_committed_source",
            ],
            &[
                "corrupt_checker_recovers_from_committed_source",
                "missing_checker_receipt_recovers_from_committed_source",
                "collection_checker_source_recovers_from_committed_source",
            ],
            &[
                "collection_checker_digest_recovers_from_committed_source",
                "unverified_supervisor_triggers_preparation",
                "absent_target_directory_triggers_preparation",
            ],
            &[
                "missing_recovery_receipt_triggers_preparation",
                "missing_recovery_helper_triggers_preparation",
                "stale_recovery_source_triggers_preparation",
            ],
            &[
                "corrupt_recovery_helper_triggers_preparation",
                "automatic_preparation_invokes_committed_helper_once",
                "automatic_preparation_rejects_invalid_prepared_outputs",
            ],
            &[
                "failed_automatic_recovery_invalidates_existing_receipt",
                "collection_recovery_source_triggers_preparation",
                "collection_recovery_digest_triggers_preparation",
            ],
            &[
                "push_file_retry_and_atomic_receipt_cleanup",
                "hooks_path_rejection_restores_pwsh_env",
            ],
        ];
        let temporary = super::super::canonical_path(std::env::temp_dir())?;
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|error| error.to_string())?
            .as_nanos();
        let scratch = temporary.join(format!("bonsai-push-preparation-{nonce}"));
        fs::create_dir(&scratch).map_err(|error| error.to_string())?;
        // This bootstrap adapter requires Windows. Foundation's native CI
        // library lane owns it; the Linux planner does not exercise WinForms.
        let policy = super::super::canonical_path(crate::command::test_workspace_root())?;
        let outcomes = std::thread::scope(|scope| {
            let handles: Vec<_> = SHARDS
                .into_iter()
                .enumerate()
                .map(|(index, cases)| {
                    let scratch = &scratch;
                    let policy = &policy;
                    scope.spawn(
                        move || -> Result<BTreeMap<String, std::result::Result<(), String>>> {
                            let shard_dir = scratch.join(format!("shard-{index}"));
                            fs::create_dir(&shard_dir).map_err(|error| error.to_string())?;
                            let report_path = shard_dir.join("report.json");
                            let work = PushCheckSession {
                                directory: shard_dir,
                                started: Instant::now(),
                                sequence: AtomicUsize::new(0),
                                pruned_target_cache: false,
                            };
                            let script_result = work.script(
                                policy,
                                policy,
                                "test_push_sanity.ps1",
                                &[
                                    "-Case".into(),
                                    cases.join(",").into(),
                                    "-ReportPath".into(),
                                    report_path.clone().into_os_string(),
                                ],
                            );
                            if report_path.is_file() {
                                let parsed: BTreeMap<String, PreparationOutcome> =
                                    serde_json::from_slice(
                                        &fs::read(&report_path)
                                            .map_err(|error| error.to_string())?,
                                    )
                                    .map_err(|error| error.to_string())?;
                                if parsed.len() != cases.len() {
                                    return script_result.and_then(|()| {
                                    Err(format!(
                                        "Push preparation shard {index} reported {} of {} cases.",
                                        parsed.len(),
                                        cases.len()
                                    ))
                                });
                                }
                                let any_failed = parsed.values().any(|outcome| !outcome.passed);
                                if script_result.is_err() && !any_failed {
                                    script_result?;
                                }
                                Ok(parsed
                                    .into_iter()
                                    .map(|(name, outcome)| {
                                        (
                                            name,
                                            if outcome.passed {
                                                Ok(())
                                            } else {
                                                Err(outcome.error.unwrap_or_else(|| {
                                                    "Push preparation fixture failed.".into()
                                                }))
                                            },
                                        )
                                    })
                                    .collect())
                            } else {
                                script_result.and_then(|()| {
                                Err(format!(
                                    "Push preparation shard {index} exited without writing report."
                                ))
                            })
                            }
                        },
                    )
                })
                .collect();
            let mut merged = BTreeMap::new();
            for handle in handles {
                let shard = handle
                    .join()
                    .map_err(|_| String::from("Push preparation shard thread panicked."))??;
                for (name, result) in shard {
                    match merged.entry(name) {
                        std::collections::btree_map::Entry::Occupied(entry) => {
                            return Err(format!(
                                "Duplicate push preparation fixture result for {}.",
                                entry.key()
                            ));
                        }
                        std::collections::btree_map::Entry::Vacant(entry) => {
                            entry.insert(result);
                        }
                    }
                }
            }
            Ok(merged)
        });
        if scratch.parent() != Some(temporary.as_path()) {
            return Err("Push preparation fixture cleanup escaped temp.".into());
        }
        fs::remove_dir_all(scratch).map_err(|error| error.to_string())?;
        outcomes
    }

    fn preparation_case(case: &str) -> Result<()> {
        static BATCH_RESULTS: std::sync::OnceLock<
            Result<BTreeMap<String, std::result::Result<(), String>>>,
        > = std::sync::OnceLock::new();
        let outcomes = BATCH_RESULTS
            .get_or_init(run_preparation_batch)
            .as_ref()
            .map_err(Clone::clone)?;
        outcomes
            .get(case)
            .ok_or_else(|| format!("Missing push preparation fixture result for {case}."))?
            .clone()
    }

    #[test]
    fn push_sanity_fresh_preparation_reaches_committed_bootstrap() -> Result<()> {
        preparation_case("fresh_preparation_reaches_committed_bootstrap")
    }

    #[test]
    fn push_sanity_failed_preparation_invalidates_existing_receipt() -> Result<()> {
        preparation_case("failed_preparation_invalidates_existing_receipt")
    }

    #[test]
    fn push_sanity_ordinary_push_archives_only_committed_policy() -> Result<()> {
        preparation_case("ordinary_push_archives_only_committed_policy")
    }

    #[test]
    fn push_sanity_stale_checker_recovers_from_committed_source() -> Result<()> {
        preparation_case("stale_checker_recovers_from_committed_source")
    }

    #[test]
    fn push_sanity_malformed_checker_receipt_recovers_from_committed_source() -> Result<()> {
        preparation_case("malformed_checker_receipt_recovers_from_committed_source")
    }

    #[test]
    fn push_sanity_corrupt_checker_recovers_from_committed_source() -> Result<()> {
        preparation_case("corrupt_checker_recovers_from_committed_source")
    }

    #[test]
    fn push_sanity_missing_checker_receipt_recovers_from_committed_source() -> Result<()> {
        preparation_case("missing_checker_receipt_recovers_from_committed_source")
    }

    #[test]
    fn push_sanity_unverified_supervisor_triggers_preparation() -> Result<()> {
        preparation_case("unverified_supervisor_triggers_preparation")
    }

    #[test]
    fn push_sanity_absent_target_directory_triggers_preparation() -> Result<()> {
        preparation_case("absent_target_directory_triggers_preparation")
    }

    #[test]
    fn push_sanity_missing_recovery_receipt_triggers_preparation() -> Result<()> {
        preparation_case("missing_recovery_receipt_triggers_preparation")
    }

    #[test]
    fn push_sanity_missing_recovery_helper_triggers_preparation() -> Result<()> {
        preparation_case("missing_recovery_helper_triggers_preparation")
    }

    #[test]
    fn push_sanity_stale_recovery_source_triggers_preparation() -> Result<()> {
        preparation_case("stale_recovery_source_triggers_preparation")
    }

    #[test]
    fn push_sanity_corrupt_recovery_helper_triggers_preparation() -> Result<()> {
        preparation_case("corrupt_recovery_helper_triggers_preparation")
    }

    #[test]
    fn push_sanity_automatic_preparation_invokes_committed_helper_once() -> Result<()> {
        preparation_case("automatic_preparation_invokes_committed_helper_once")
    }

    #[test]
    fn push_sanity_automatic_preparation_rejects_invalid_prepared_outputs() -> Result<()> {
        preparation_case("automatic_preparation_rejects_invalid_prepared_outputs")
    }

    #[test]
    fn push_sanity_failed_automatic_recovery_invalidates_existing_receipt() -> Result<()> {
        preparation_case("failed_automatic_recovery_invalidates_existing_receipt")
    }

    #[test]
    fn push_sanity_collection_checker_source_recovers_from_committed_source() -> Result<()> {
        preparation_case("collection_checker_source_recovers_from_committed_source")
    }

    #[test]
    fn push_sanity_collection_checker_digest_recovers_from_committed_source() -> Result<()> {
        preparation_case("collection_checker_digest_recovers_from_committed_source")
    }

    #[test]
    fn push_sanity_collection_recovery_source_triggers_preparation() -> Result<()> {
        preparation_case("collection_recovery_source_triggers_preparation")
    }

    #[test]
    fn push_sanity_collection_recovery_digest_triggers_preparation() -> Result<()> {
        preparation_case("collection_recovery_digest_triggers_preparation")
    }

    #[test]
    fn push_sanity_cargo_path_fallback_discovers_cargo_and_restores_path() -> Result<()> {
        preparation_case("cargo_path_fallback_discovers_cargo_and_restores_path")
    }

    #[test]
    fn push_sanity_file_retry_and_atomic_receipt_cleanup() -> Result<()> {
        preparation_case("push_file_retry_and_atomic_receipt_cleanup")
    }

    #[test]
    fn push_sanity_hooks_path_rejection_restores_pwsh_env() -> Result<()> {
        preparation_case("hooks_path_rejection_restores_pwsh_env")
    }

    #[test]
    fn push_sanity_script_batch_preserves_scopes_and_rejections() -> Result<()> {
        let temporary = super::super::canonical_path(std::env::temp_dir())?;
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|error| error.to_string())?
            .as_nanos();
        let scratch = temporary.join(format!("bonsai-push-script-batch-{nonce}"));
        fs::create_dir(&scratch).map_err(|error| error.to_string())?;
        let work = PushCheckSession {
            directory: scratch.clone(),
            started: Instant::now(),
            sequence: AtomicUsize::new(0),
            pruned_target_cache: false,
        };
        let policy = super::super::canonical_path(crate::command::test_workspace_root())?;
        let result = work.script(&policy, &policy, "test_push_snapshot.ps1", &[]);
        if scratch.parent() != Some(temporary.as_path()) {
            return Err("Push batch fixture cleanup escaped temp.".into());
        }
        fs::remove_dir_all(scratch).map_err(|error| error.to_string())?;
        result
    }

    #[test]
    fn push_sanity_checks_format_before_candidate_adapter_execution() -> Result<()> {
        let temporary = super::super::canonical_path(std::env::temp_dir())?;
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|error| error.to_string())?
            .as_nanos();
        let scratch = temporary.join(format!("bonsai-push-format-order-{nonce}"));
        fs::create_dir(&scratch).map_err(|error| error.to_string())?;
        let mut work = PushCheckSession {
            directory: scratch.clone(),
            started: Instant::now(),
            sequence: AtomicUsize::new(0),
            pruned_target_cache: false,
        };
        let result = (|| {
            let policy = super::super::canonical_path(crate::command::test_workspace_root())?;
            let source = scratch.join("candidate");
            fs::create_dir_all(source.join("src")).map_err(|error| error.to_string())?;
            fs::write(
                source.join("Cargo.toml"),
                "[package]\nname = \"push-format-fixture\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[workspace]\n",
            )
            .map_err(|error| error.to_string())?;
            fs::copy(
                policy.join("rust-toolchain.toml"),
                source.join("rust-toolchain.toml"),
            )
            .map_err(|error| error.to_string())?;
            let rust_source = source.join("src/main.rs");
            let unformatted = "fn main( ){ }\n";
            fs::write(&rust_source, unformatted).map_err(|error| error.to_string())?;
            let escaped = rust_source
                .to_str()
                .ok_or("Format fixture path must be UTF-8.")?
                .replace('\'', "''");
            let resolver_rel = "tools/ci/resolve_cache_host.ps1";
            if policy.join(resolver_rel).is_file() {
                let text = fs::read_to_string(policy.join(resolver_rel))
                    .map_err(|error| error.to_string())?;
                let mutated = text.replace(
                    "$buildInputs = @(",
                    &format!(
                        "[IO.File]::WriteAllText('{escaped}', 'fn main() {{}}' + [Environment]::NewLine); $buildInputs = @("
                    ),
                );
                assert_ne!(mutated, text, "Cache mutation must change {resolver_rel}.");
                let target = source.join(resolver_rel);
                fs::create_dir_all(target.parent().ok_or("Missing resolver parent.")?)
                    .map_err(|error| error.to_string())?;
                fs::write(target, mutated).map_err(|error| error.to_string())?;
            }
            for action in ["bonsai-tools", "ci-tool"] {
                let relative = format!(".github/actions/{action}/action.yml");
                let text = fs::read_to_string(policy.join(&relative))
                    .map_err(|error| error.to_string())?;
                let content = if text.contains("resolve_cache_host.ps1") {
                    text
                } else {
                    let mutated = text.replace(
                        "$buildInputs = @(",
                        &format!(
                            "$buildInputs = $null; [IO.File]::WriteAllText('{escaped}', 'fn main() {{}}' + [Environment]::NewLine); $buildInputs = @("
                        ),
                    );
                    assert_ne!(mutated, text, "Cache mutation must change {action}.");
                    mutated
                };
                let target = source.join(relative);
                fs::create_dir_all(target.parent().ok_or("Missing action parent.")?)
                    .map_err(|error| error.to_string())?;
                fs::write(target, content).map_err(|error| error.to_string())?;
            }
            let failure = work
                .checks(
                    &source,
                    &policy,
                    "unused",
                    &[],
                    &source,
                    &[
                        "src/main.rs".into(),
                        "tools/ci/test_tools_cache_inputs.ps1".into(),
                    ],
                )
                .err()
                .ok_or("Committed formatting must fail before candidate repair.")?;
            assert!(failure.contains("cargo.exe"), "{failure}");
            assert_eq!(
                fs::read_to_string(rust_source).map_err(|error| error.to_string())?,
                unformatted
            );
            Ok(())
        })();
        if scratch.parent() != Some(temporary.as_path()) {
            return Err("Push format fixture cleanup escaped temp.".into());
        }
        fs::remove_dir_all(scratch).map_err(|error| error.to_string())?;
        result
    }

    #[test]
    fn push_sanity_trusted_controls_reject_non_head_candidate_adapters() -> Result<()> {
        let temporary = super::super::canonical_path(std::env::temp_dir())?;
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|error| error.to_string())?
            .as_nanos();
        let scratch = temporary.join(format!("bonsai-push-adapters-{nonce}"));
        fs::create_dir(&scratch).map_err(|error| error.to_string())?;
        let work = PushCheckSession {
            directory: scratch.clone(),
            started: Instant::now(),
            sequence: AtomicUsize::new(0),
            pruned_target_cache: false,
        };
        let result = (|| {
            let policy = super::super::canonical_path(crate::command::test_workspace_root())?;
            let root = scratch.join("repository");
            fs::create_dir(&root).map_err(|error| error.to_string())?;
            work.git(&root, &["init", "--quiet"])?;
            let adapters = [
                ".github/actions/bonsai-tools/action.yml",
                ".github/actions/ci-tool/action.yml",
                "tools/ci/select_source_checks.ps1",
            ];
            let mut originals = Vec::new();
            let resolver_path = root.join("tools/ci/resolve_cache_host.ps1");
            if policy.join("tools/ci/resolve_cache_host.ps1").is_file() {
                let text = fs::read_to_string(policy.join("tools/ci/resolve_cache_host.ps1"))
                    .map_err(|error| error.to_string())?;
                fs::create_dir_all(resolver_path.parent().ok_or("Missing resolver parent.")?)
                    .map_err(|error| error.to_string())?;
                fs::write(&resolver_path, &text).map_err(|error| error.to_string())?;
            }
            for name in adapters {
                let text =
                    fs::read_to_string(policy.join(name)).map_err(|error| error.to_string())?;
                let broken = if name.ends_with("action.yml") {
                    if text.contains("resolve_cache_host.ps1") {
                        text.replacen("-SourceId $env:", "-SourceId '0000000000000000000000000000000000000000000000000000000000000000' #", 1)
                    } else {
                        text.replace(
                            "$buildInputs = @(",
                            "$buildInputs = @('constant'); $ignoredInputs = @(",
                        )
                    }
                } else {
                    text.replace(
                        "$selected.audit=$eligible.audit -and",
                        "$selected.audit=$eligible.audit -or",
                    )
                };
                assert_ne!(text, broken, "The adapter mutation must change {name}.");
                let path = root.join(name);
                fs::create_dir_all(path.parent().ok_or("Missing adapter parent.")?)
                    .map_err(|error| error.to_string())?;
                fs::write(&path, broken).map_err(|error| error.to_string())?;
                originals.push((path, text));
            }
            for name in ["source-checks", "foundation"] {
                let relative = format!(".github/workflows/{name}.yml");
                let path = root.join(&relative);
                fs::create_dir_all(path.parent().ok_or("Missing workflow parent.")?)
                    .map_err(|error| error.to_string())?;
                fs::copy(policy.join(relative), path).map_err(|error| error.to_string())?;
            }
            // An outgoing candidate cannot replace trusted fixture assertions
            // or support with its own successful or failing script.
            for name in [
                "test_native_ci_cache",
                "test_tools_cache_inputs",
                "test_source_checks",
                "test_support",
            ] {
                fs::write(
                    root.join(format!("tools/ci/{name}.ps1")),
                    "throw 'Candidate fixture must never execute.'",
                )
                .map_err(|error| error.to_string())?;
            }
            work.git(&root, &["add", "--all"])?;
            let commit = [
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                "-c",
                "core.hooksPath=",
                "-c",
                "commit.gpgsign=false",
                "commit",
                "--quiet",
                "-m",
                "adapter fixture",
            ];
            work.git(&root, &commit)?;
            for (path, text) in originals {
                fs::write(path, text).map_err(|error| error.to_string())?;
            }
            work.git(&root, &["add", "--all"])?;
            work.git(&root, &commit)?;
            let broken = work.snapshot(&root, "HEAD~1", 0)?;
            let repaired = work.snapshot(&root, "HEAD", 1)?;
            std::thread::scope(|scope| -> Result<()> {
                let mut broken_handles = Vec::with_capacity(adapters.len());
                for (idx, path) in adapters.into_iter().enumerate() {
                    let dir = scratch.join(format!("adapter-broken-{idx}"));
                    fs::create_dir(&dir).map_err(|error| error.to_string())?;
                    let policy_ref = &policy;
                    let broken_ref = &broken;
                    broken_handles.push((
                        path,
                        scope.spawn(move || -> Result<()> {
                            let mut sub_work = PushCheckSession {
                                directory: dir,
                                started: Instant::now(),
                                sequence: AtomicUsize::new(0),
                                pruned_target_cache: false,
                            };
                            sub_work.adapter_checks(
                                policy_ref,
                                broken_ref,
                                &select_checks(&[path.into()]),
                            )
                        }),
                    ));
                }
                let repaired_dir = scratch.join("adapter-repaired");
                fs::create_dir(&repaired_dir).map_err(|error| error.to_string())?;
                let mut repaired_work = PushCheckSession {
                    directory: repaired_dir,
                    started: Instant::now(),
                    sequence: AtomicUsize::new(0),
                    pruned_target_cache: false,
                };
                let repaired_res = repaired_work.adapter_checks(
                    &policy,
                    &repaired,
                    &select_checks(&adapters.map(String::from)),
                );
                for (path, handle) in broken_handles {
                    let res = handle
                        .join()
                        .map_err(|_| "Adapter fixture worker panicked.".to_owned())?;
                    assert!(
                        res.is_err(),
                        "Trusted controls must reject the non-HEAD candidate's {path}."
                    );
                }
                repaired_res
            })
        })();
        if scratch.parent() != Some(temporary.as_path()) {
            return Err("Push adapter fixture cleanup escaped temp.".into());
        }
        fs::remove_dir_all(scratch).map_err(|error| error.to_string())?;
        result
    }

    #[test]
    fn push_sanity_snapshot_is_independent_of_index_and_worktree() -> Result<()> {
        let temporary = super::super::canonical_path(std::env::temp_dir())?;
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|error| error.to_string())?
            .as_nanos();
        let scratch = temporary.join(format!("bonsai-push-fixture-{nonce}"));
        fs::create_dir(&scratch).map_err(|error| error.to_string())?;
        let work = PushCheckSession {
            directory: scratch.clone(),
            started: Instant::now(),
            sequence: AtomicUsize::new(0),
            pruned_target_cache: false,
        };
        let result = (|| {
            let root = scratch.join("repository");
            fs::create_dir(&root).map_err(|error| error.to_string())?;
            work.git(&root, &["init", "--quiet"])?;
            fs::write(root.join("file with spaces.ps1"), "committed")
                .map_err(|error| error.to_string())?;
            work.git(&root, &["add", "--all"])?;
            work.git(
                &root,
                &[
                    "-c",
                    "user.name=Fixture",
                    "-c",
                    "user.email=fixture@example.invalid",
                    "-c",
                    "core.hooksPath=",
                    "-c",
                    "commit.gpgsign=false",
                    "commit",
                    "--quiet",
                    "-m",
                    "baseline",
                ],
            )?;
            fs::write(root.join("file with spaces.ps1"), "staged repair")
                .map_err(|error| error.to_string())?;
            work.git(&root, &["add", "--all"])?;
            fs::write(root.join("file with spaces.ps1"), "unstaged repair")
                .map_err(|error| error.to_string())?;
            let index = work.git(&root, &["ls-files", "--stage", "-z"])?;
            let snapshot = work.snapshot(&root, "HEAD", 0)?;
            assert_eq!(
                fs::read_to_string(snapshot.join("file with spaces.ps1"))
                    .map_err(|error| error.to_string())?,
                "committed"
            );
            assert_eq!(
                fs::read_to_string(root.join("file with spaces.ps1"))
                    .map_err(|error| error.to_string())?,
                "unstaged repair"
            );
            assert_eq!(work.git(&root, &["ls-files", "--stage", "-z"])?, index);
            Ok(())
        })();
        if scratch.parent() != Some(temporary.as_path()) {
            return Err("Push fixture cleanup escaped temp.".into());
        }
        fs::remove_dir_all(scratch).map_err(|error| error.to_string())?;
        result
    }

    #[test]
    fn push_sanity_groups_tag_and_branch_updates_without_losing_deletions() -> Result<()> {
        let temporary = super::super::canonical_path(std::env::temp_dir())?;
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|error| error.to_string())?
            .as_nanos();
        let scratch = temporary.join(format!("bonsai-push-refs-{nonce}"));
        let root = scratch.join("repo");
        fs::create_dir_all(&root).map_err(|error| error.to_string())?;
        let mut work = PushCheckSession {
            directory: scratch,
            started: Instant::now(),
            sequence: AtomicUsize::new(0),
            pruned_target_cache: false,
        };
        work.git(&root, &["init", "--quiet"])?;
        let identity = [
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "-c",
            "core.hooksPath=",
            "-c",
            "commit.gpgsign=false",
        ];
        fs::write(root.join("removed.ps1"), "old").map_err(|error| error.to_string())?;
        work.git(&root, &["add", "--all"])?;
        work.git(
            &root,
            &[identity.as_slice(), &["commit", "-qm", "base"]].concat(),
        )?;
        let base = work.peel_commit(&root, "HEAD")?;
        fs::remove_file(root.join("removed.ps1")).map_err(|error| error.to_string())?;
        fs::write(root.join("kept.md"), "new").map_err(|error| error.to_string())?;
        work.git(&root, &["add", "--all"])?;
        work.git(
            &root,
            &[identity.as_slice(), &["commit", "-qm", "tip"]].concat(),
        )?;
        work.git(
            &root,
            &[identity.as_slice(), &["tag", "-am", "release", "release"]].concat(),
        )?;
        let tag = String::from_utf8(work.git(&root, &["rev-parse", "refs/tags/release"])?)
            .map_err(|error| error.to_string())?;
        let tag = tag.trim();
        let tip = work.peel_commit(&root, "HEAD")?;
        let make_update = |tip: &str, base: &str| RefUpdate {
            local_oid: tip.into(),
            remote_ref: "refs/heads/topic".into(),
            remote_oid: base.into(),
        };
        let updates = [
            make_update(&tip, &base),
            make_update(tag, &base),
            make_update(tag, &"f".repeat(tip.len())),
            make_update(&tip, &"0".repeat(tip.len())),
            make_update(&tip, &tip),
        ];
        let before = work.sequence.load(Ordering::Relaxed);
        let outgoing = work.outgoing_tips(&root, &updates, true)?;
        assert_eq!(
            work.sequence.load(Ordering::Relaxed) - before,
            6,
            "four peels, one diff and one tree"
        );
        assert_eq!(outgoing.len(), 1);
        let plan = outgoing.get(&tip).ok_or("Missing grouped tip.")?;
        assert_eq!(plan.paths, ["kept.md", "removed.ps1"]);
        let blobs = plan.blobs.as_ref().ok_or("Missing reusable tree.")?;
        assert_eq!(
            blobs.keys().map(String::as_str).collect::<Vec<_>>(),
            ["kept.md"]
        );
        let invalid_tip = [
            make_update(&tip, &updates[2].remote_oid),
            make_update(&updates[2].remote_oid, &base),
        ];
        assert!(work.outgoing_tips(&root, &invalid_tip, true).is_err());
        Ok(())
    }

    #[test]
    fn push_sanity_verify_hexagon_locks_rejects_unpinned_includes() -> Result<()> {
        let temporary = super::super::canonical_path(std::env::temp_dir())?;
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|error| error.to_string())?
            .as_nanos();
        let scratch = temporary.join(format!("bonsai-push-hexlock-{nonce}"));
        fs::create_dir(&scratch).map_err(|error| error.to_string())?;
        let result = (|| {
            let policy = super::super::canonical_path(crate::command::test_workspace_root())?;
            fs::create_dir_all(scratch.join("tools/hexagon")).map_err(|error| error.to_string())?;
            fs::copy(
                policy.join("tools/hexagon/windows-queue-abi.lock.json"),
                scratch.join("tools/hexagon/windows-queue-abi.lock.json"),
            )
            .map_err(|error| error.to_string())?;
            fs::copy(
                policy.join("tools/hexagon/windows_queue_abi.c"),
                scratch.join("tools/hexagon/windows_queue_abi.c"),
            )
            .map_err(|error| error.to_string())?;
            verify_hexagon_locks(&scratch, &["tools/hexagon/windows_queue_abi.c".into()])?;

            fs::write(
                scratch.join("tools/hexagon/windows_queue_abi.c"),
                "#include \"dspqueue.h\"\n#include \"unpinned_extra.h\"\n",
            )
            .map_err(|error| error.to_string())?;
            let error =
                verify_hexagon_locks(&scratch, &["tools/hexagon/windows_queue_abi.c".into()])
                    .err()
                    .ok_or("Expected unpinned include failure.")?;
            assert!(error.contains("unpinned_extra.h"), "{error}");
            Ok(())
        })();
        if scratch.parent() != Some(temporary.as_path()) {
            return Err("Push hexlock fixture cleanup escaped temp.".into());
        }
        fs::remove_dir_all(scratch).map_err(|error| error.to_string())?;
        result
    }

    #[test]
    fn push_sanity_sync_tree_preserves_unchanged_files_and_repairs_mutations() -> Result<()> {
        let temporary = std::env::temp_dir();
        let scratch = temporary.join(format!("bonsai-push-sync-test-{}", std::process::id()));
        if scratch.exists() {
            PushCheckSession::remove_entry(&scratch)?;
        }
        let result = (|| -> Result<()> {
            let src = scratch.join("src");
            let dst = scratch.join("dst");
            fs::create_dir_all(src.join("nested")).map_err(|error| error.to_string())?;
            fs::create_dir_all(src.join("other")).map_err(|error| error.to_string())?;
            fs::write(src.join("keep.txt"), b"unchanged").map_err(|error| error.to_string())?;
            fs::write(src.join("nested").join("modify.txt"), b"expected")
                .map_err(|error| error.to_string())?;
            fs::write(src.join("other/replace.txt"), b"peer expected")
                .map_err(|error| error.to_string())?;
            fs::write(src.join("RenameMe.txt"), b"case").map_err(|error| error.to_string())?;

            PushCheckSession::sync_tree(&src, &dst)?;

            let old_time = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
            {
                let keep_file = fs::OpenOptions::new()
                    .write(true)
                    .open(dst.join("keep.txt"))
                    .map_err(|error| error.to_string())?;
                keep_file
                    .set_times(fs::FileTimes::new().set_modified(old_time))
                    .map_err(|error| error.to_string())?;
            }

            fs::write(dst.join("nested").join("modify.txt"), b"corrupted")
                .map_err(|error| error.to_string())?;
            fs::write(dst.join("other/replace.txt"), b"peer modified")
                .map_err(|error| error.to_string())?;
            let mut lock_ro = fs::metadata(dst.join("nested").join("modify.txt"))
                .map_err(|error| error.to_string())?
                .permissions();
            lock_ro.set_readonly(true);
            fs::set_permissions(dst.join("nested").join("modify.txt"), lock_ro)
                .map_err(|error| error.to_string())?;

            fs::write(dst.join("extra.txt"), b"extra").map_err(|error| error.to_string())?;
            fs::create_dir_all(dst.join("extra_dir")).map_err(|error| error.to_string())?;
            fs::write(dst.join("extra_dir").join("stale.txt"), b"stale")
                .map_err(|error| error.to_string())?;
            fs::remove_file(dst.join("RenameMe.txt")).map_err(|error| error.to_string())?;
            fs::write(dst.join("renameme.txt"), b"case").map_err(|error| error.to_string())?;

            PushCheckSession::sync_tree(&src, &dst)?;

            let observed_time = fs::metadata(dst.join("keep.txt"))
                .map_err(|error| error.to_string())?
                .modified()
                .map_err(|error| error.to_string())?;
            if observed_time != old_time {
                return Err("Unchanged file modified time was altered during sync_tree.".into());
            }
            let repaired = fs::read(dst.join("nested").join("modify.txt"))
                .map_err(|error| error.to_string())?;
            if repaired != b"expected" {
                return Err("Mutated readonly file was not repaired during sync_tree.".into());
            }
            assert_eq!(
                fs::read(dst.join("other/replace.txt")).map_err(|error| error.to_string())?,
                b"peer expected"
            );
            if dst.join("extra.txt").exists() || dst.join("extra_dir").exists() {
                return Err("Extra stale entries were not removed during sync_tree.".into());
            }
            let mut names = Vec::new();
            for entry in fs::read_dir(&dst).map_err(|error| error.to_string())? {
                names.push(entry.map_err(|error| error.to_string())?.file_name());
            }
            if !names.contains(&OsString::from("RenameMe.txt"))
                || names.contains(&OsString::from("renameme.txt"))
            {
                return Err(format!("Case-only rename was not repaired: {names:?}"));
            }
            Ok(())
        })();
        if scratch.parent() != Some(temporary.as_path()) {
            return Err("Push sync test fixture cleanup escaped temp.".into());
        }
        if scratch.exists() {
            PushCheckSession::remove_entry(&scratch)?;
        }
        result
    }

    #[test]
    fn prune_target_cache_trims_incremental_before_deps_and_keeps_receipts() -> Result<()> {
        let temporary = std::env::temp_dir();
        let scratch = temporary.join(format!("bonsai-push-prune-test-{}", std::process::id()));
        if scratch.exists() {
            PushCheckSession::remove_entry(&scratch)?;
        }
        let result = (|| -> Result<()> {
            let win_debug = scratch.join("aarch64-pc-windows-msvc/debug");
            fs::create_dir_all(win_debug.join("incremental/session-1"))
                .map_err(|error| error.to_string())?;
            fs::create_dir_all(win_debug.join("deps")).map_err(|error| error.to_string())?;
            fs::create_dir_all(scratch.join("debug/incremental"))
                .map_err(|error| error.to_string())?;
            fs::create_dir_all(scratch.join("aarch64-unknown-linux-gnu/debug/deps"))
                .map_err(|error| error.to_string())?;

            fs::write(scratch.join(".bonsai-source.lock"), b"lock")
                .map_err(|error| error.to_string())?;
            fs::write(scratch.join(".bonsai-source-blobs.json"), b"{}")
                .map_err(|error| error.to_string())?;
            fs::write(scratch.join("push-checker.json"), b"{\"SchemaVersion\":1}")
                .map_err(|error| error.to_string())?;
            fs::write(scratch.join("push-recovery.json"), b"{\"SchemaVersion\":1}")
                .map_err(|error| error.to_string())?;
            fs::write(win_debug.join("bonsai-ci.exe"), b"checker-bytes")
                .map_err(|error| error.to_string())?;
            fs::write(
                win_debug.join("bonsai-push-recovery.exe"),
                b"recovery-bytes",
            )
            .map_err(|error| error.to_string())?;
            fs::write(win_debug.join("deps/libdep.rmeta"), &[b'd'; 400])
                .map_err(|error| error.to_string())?;
            fs::write(
                win_debug.join("incremental/session-1/work.bin"),
                &[b'i'; 700],
            )
            .map_err(|error| error.to_string())?;
            fs::write(scratch.join("debug/incremental/host.bin"), &[b'h'; 200])
                .map_err(|error| error.to_string())?;
            fs::write(
                scratch.join("aarch64-unknown-linux-gnu/debug/deps/linux.rmeta"),
                &[b'l'; 300],
            )
            .map_err(|error| error.to_string())?;

            // Stage 1: exceeds incremental_limit (1000), drops incremental/ but stays <= hard_limit (1200).
            PushCheckSession::prune_target_cache(&scratch, 1000, 1200)?;
            assert!(!win_debug.join("incremental").exists());
            assert!(!scratch.join("debug/incremental").exists());
            assert!(win_debug.join("deps/libdep.rmeta").is_file());
            assert!(
                scratch
                    .join("aarch64-unknown-linux-gnu/debug/deps/linux.rmeta")
                    .is_file()
            );
            assert!(win_debug.join("bonsai-ci.exe").is_file());
            assert!(scratch.join("push-checker.json").is_file());

            // Stage 2: tightening hard_limit (200) drops deps/host/linux caches while keeping helpers & receipts.
            PushCheckSession::prune_target_cache(&scratch, 100, 200)?;
            assert!(!win_debug.join("deps").exists());
            assert!(!scratch.join("debug").exists());
            assert!(!scratch.join("aarch64-unknown-linux-gnu").exists());
            assert_eq!(
                fs::read(win_debug.join("bonsai-ci.exe")).map_err(|error| error.to_string())?,
                b"checker-bytes"
            );
            assert_eq!(
                fs::read(win_debug.join("bonsai-push-recovery.exe"))
                    .map_err(|error| error.to_string())?,
                b"recovery-bytes"
            );
            assert!(scratch.join("push-checker.json").is_file());
            assert!(scratch.join("push-recovery.json").is_file());
            assert!(scratch.join(".bonsai-source.lock").is_file());
            assert!(scratch.join(".bonsai-source-blobs.json").is_file());
            Ok(())
        })();
        if scratch.parent() != Some(temporary.as_path()) {
            return Err("Push prune test fixture cleanup escaped temp.".into());
        }
        if scratch.exists() {
            PushCheckSession::remove_entry(&scratch)?;
        }
        result
    }

    #[test]
    fn push_sanity_work_drop_cleans_readonly_scratch_and_preserves_primary_error() -> Result<()> {
        let temporary = super::super::canonical_path(std::env::temp_dir())?;
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|error| error.to_string())?
            .as_nanos();
        let scratch = temporary.join(format!(
            "bonsai-push-drop-test-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir_all(scratch.join("nested")).map_err(|error| error.to_string())?;
        let locked_file = scratch.join("nested").join("readonly.txt");
        fs::write(&locked_file, b"locked").map_err(|error| error.to_string())?;
        let mut permissions = fs::metadata(&locked_file)
            .map_err(|error| error.to_string())?
            .permissions();
        permissions.set_readonly(true);
        fs::set_permissions(&locked_file, permissions).map_err(|error| error.to_string())?;
        {
            let _work = PushCheckSession {
                directory: scratch.clone(),
                started: Instant::now(),
                sequence: AtomicUsize::new(0),
                pruned_target_cache: false,
            };
        }
        assert!(
            !scratch.exists(),
            "PushCheckSession Drop guard must remove scratch tree."
        );

        assert_eq!(
            finalize_with_cleanup(Err("primary".into()), Ok(())),
            Err("primary".into())
        );
        assert_eq!(
            finalize_with_cleanup(Err("primary".into()), Err("cleanup".into())),
            Err("primary".into())
        );
        assert_eq!(
            finalize_with_cleanup(Ok("ok".into()), Err("cleanup".into())),
            Err("cleanup".into())
        );
        assert_eq!(
            finalize_with_cleanup(Ok("ok".into()), Ok(())),
            Ok("ok".into())
        );

        // PushCheckSession::is_transient_remove_error classification
        for code in [5_i32, 32, 33, 145] {
            assert!(PushCheckSession::is_transient_remove_error(
                &std::io::Error::from_raw_os_error(code)
            ));
        }
        assert!(PushCheckSession::is_transient_remove_error(
            &std::io::Error::new(std::io::ErrorKind::DirectoryNotEmpty, "not empty")
        ));
        assert!(!PushCheckSession::is_transient_remove_error(
            &std::io::Error::new(std::io::ErrorKind::NotFound, "missing")
        ));

        // PushCheckSession::drop refuses directory outside temp_dir and PushCheckSession::remove_entry removes a junction without recursing
        let outside = PathBuf::from("non-temp-push-work-guard-path");
        drop(PushCheckSession {
            directory: outside,
            started: Instant::now(),
            sequence: AtomicUsize::new(0),
            pruned_target_cache: false,
        });

        let j_root = temporary.join(format!(
            "bonsai-push-junction-test-{}-{nonce}",
            std::process::id()
        ));
        let j_scratch = j_root.join("scratch");
        let j_target = j_root.join("target");
        let sentinel = j_target.join("sentinel.txt");
        fs::create_dir_all(&j_scratch).map_err(|e| e.to_string())?;
        fs::create_dir_all(&j_target).map_err(|e| e.to_string())?;
        fs::write(&sentinel, b"must-survive").map_err(|e| e.to_string())?;
        let link = j_scratch.join("link-to-target");
        let out = std::process::Command::new("cmd")
            .args([
                "/c",
                "mklink",
                "/J",
                &link.to_string_lossy(),
                &j_target.to_string_lossy(),
            ])
            .output()
            .map_err(|e| e.to_string())?;
        assert!(out.status.success(), "mklink /J failed");
        PushCheckSession::remove_entry(&j_scratch)?;
        assert!(!j_scratch.exists());
        assert!(sentinel.exists(), "junction target must not be deleted");
        PushCheckSession::remove_entry(&j_root)?;
        Ok(())
    }

    #[test]
    fn sync_commit_prunes_stale_files_when_cache_empty_and_replaces_nonfile_targets() -> Result<()>
    {
        let temporary = super::super::canonical_path(std::env::temp_dir())?;
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|error| error.to_string())?
            .as_nanos();
        let root = temporary.join(format!(
            "bonsai-push-sync-commit-{}-{nonce}",
            std::process::id()
        ));
        let repo = root.join("repo");
        let work_dir = root.join("work");
        let target_dir = root.join("target");
        let stable_source = target_dir.join("src");
        fs::create_dir_all(&repo).map_err(|e| e.to_string())?;
        fs::create_dir_all(&work_dir).map_err(|e| e.to_string())?;
        fs::create_dir_all(&stable_source).map_err(|e| e.to_string())?;

        let git = |args: &[&str]| -> Result<String> {
            let out = std::process::Command::new("git")
                .current_dir(&repo)
                .args(args)
                .output()
                .map_err(|e| e.to_string())?;
            if !out.status.success() {
                return Err(format!(
                    "git {args:?} failed: {}",
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
            Ok(String::from_utf8_lossy(&out.stdout).trim().to_owned())
        };
        let _ = git(&["init"])?;
        let _ = git(&["config", "user.email", "test@example.com"])?;
        let _ = git(&["config", "user.name", "Test"])?;
        fs::write(repo.join(".gitattributes"), "*.txt text eol=crlf\n")
            .map_err(|error| error.to_string())?;
        fs::write(repo.join("a.txt"), b"alpha-v1").map_err(|e| e.to_string())?;
        fs::write(repo.join("b.txt"), b"beta-v1\n").map_err(|e| e.to_string())?;
        fs::create_dir_all(repo.join("nested/deeper")).map_err(|e| e.to_string())?;
        fs::write(repo.join("nested/deeper/c.txt"), b"gamma").map_err(|e| e.to_string())?;
        fs::write(repo.join("nested/deeper/d.txt"), b"delta").map_err(|e| e.to_string())?;
        let _ = git(&["add", "."])?;
        let _ = git(&["commit", "-m", "v1"])?;
        let commit1 = git(&["rev-parse", "HEAD"])?;

        // 1. Pre-populate stale file in `stable_source` without `.bonsai-source-blobs.json`.
        // Even with <= 64 files, `stable_exists && cached.is_empty()` triggers full sync and prunes `stale.txt`.
        fs::write(stable_source.join("stale.txt"), b"stale").map_err(|e| e.to_string())?;
        let mut work = PushCheckSession {
            directory: work_dir,
            started: Instant::now(),
            sequence: AtomicUsize::new(0),
            pruned_target_cache: false,
        };
        let blobs = work.commit_tree_blobs(&repo, &commit1)?;
        work.sync_commit(&repo, &commit1, 1, &target_dir, &stable_source, &blobs)?;
        assert!(!stable_source.join("stale.txt").exists());
        assert_eq!(
            fs::read(stable_source.join("a.txt")).map_err(|e| e.to_string())?,
            b"alpha-v1"
        );
        assert_eq!(
            fs::read(stable_source.join("b.txt")).map_err(|e| e.to_string())?,
            b"beta-v1\r\n"
        );
        assert!(target_dir.join(".bonsai-source-blobs.json").is_file());

        // 2. Replace `a.txt` destination with a directory before incremental dirty <= 64 checkout.
        fs::write(repo.join("a.txt"), b"alpha-v2").map_err(|e| e.to_string())?;
        let _ = git(&["add", "a.txt"])?;
        let _ = git(&["commit", "-m", "v2"])?;
        let commit2 = git(&["rev-parse", "HEAD"])?;
        let dst_a = stable_source.join("a.txt");
        fs::remove_file(&dst_a).map_err(|e| e.to_string())?;
        fs::create_dir(&dst_a).map_err(|e| e.to_string())?;
        let nested = stable_source.join("nested/deeper");
        fs::write(nested.join("stale.txt"), b"stale").map_err(|e| e.to_string())?;

        let blobs = work.commit_tree_blobs(&repo, &commit2)?;
        work.sync_commit(&repo, &commit2, 2, &target_dir, &stable_source, &blobs)?;
        assert!(dst_a.is_file());
        assert_eq!(fs::read(&dst_a).map_err(|e| e.to_string())?, b"alpha-v2");
        assert!(nested.join("c.txt").is_file());
        assert!(nested.join("d.txt").is_file());
        assert!(!nested.join("stale.txt").exists());

        let before = work.sequence.load(Ordering::Relaxed);
        work.sync_commit(&repo, &commit2, 3, &target_dir, &stable_source, &blobs)?;
        assert_eq!(
            work.sequence.load(Ordering::Relaxed),
            before,
            "warm sync needs no checkout"
        );

        fs::write(repo.join(".gitattributes"), "*.txt text eol=lf\n")
            .map_err(|error| error.to_string())?;
        let _ = git(&["add", ".gitattributes"])?;
        let _ = git(&["commit", "-m", "pin LF"])?;
        let commit3 = git(&["rev-parse", "HEAD"])?;
        fs::write(repo.join(".gitattributes"), "*.txt text eol=crlf\n")
            .map_err(|error| error.to_string())?;
        let changed_attributes = work.commit_tree_blobs(&repo, &commit3)?;
        assert_eq!(blobs.get("b.txt"), changed_attributes.get("b.txt"));
        work.sync_commit(
            &repo,
            &commit3,
            4,
            &target_dir,
            &stable_source,
            &changed_attributes,
        )?;
        assert_eq!(
            fs::read(stable_source.join("b.txt")).map_err(|error| error.to_string())?,
            b"beta-v1\n"
        );
        work.sync_commit(&repo, &commit2, 5, &target_dir, &stable_source, &blobs)?;
        assert_eq!(
            fs::read(stable_source.join("b.txt")).map_err(|error| error.to_string())?,
            b"beta-v1\r\n"
        );

        drop(work);
        PushCheckSession::remove_entry(&root)
    }

    #[test]
    fn push_sanity_branch_and_tag_atomic_push_omits_unchanged_tree_paths_from_diff() -> Result<()> {
        let temporary = super::super::canonical_path(std::env::temp_dir())?;
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|error| error.to_string())?
            .as_nanos();
        let scratch = temporary.join(format!("bonsai-push-atomic-{nonce}"));
        let root = scratch.join("repo");
        fs::create_dir_all(&root).map_err(|error| error.to_string())?;
        let mut work = PushCheckSession {
            directory: scratch.clone(),
            started: Instant::now(),
            sequence: AtomicUsize::new(0),
            pruned_target_cache: false,
        };
        let result = (|| {
            work.git(&root, &["init", "--quiet"])?;
            let identity = [
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                "-c",
                "core.hooksPath=",
                "-c",
                "commit.gpgsign=false",
            ];
            fs::write(root.join("unchanged.rs"), "pub fn keep() {}\n")
                .map_err(|error| error.to_string())?;
            fs::write(root.join("removed.ps1"), "old").map_err(|error| error.to_string())?;
            fs::write(root.join("Cargo.toml"), "[package]\nversion = \"0.3.29\"\n")
                .map_err(|error| error.to_string())?;
            work.git(&root, &["add", "--all"])?;
            work.git(
                &root,
                &[identity.as_slice(), &["commit", "-qm", "base"]].concat(),
            )?;
            let base = work.peel_commit(&root, "HEAD")?;

            fs::remove_file(root.join("removed.ps1")).map_err(|error| error.to_string())?;
            fs::write(root.join("Cargo.toml"), "[package]\nversion = \"0.3.30\"\n")
                .map_err(|error| error.to_string())?;
            work.git(&root, &["add", "--all"])?;
            work.git(
                &root,
                &[
                    identity.as_slice(),
                    &["commit", "-qm", "Prepare runner v0.3.30"],
                ]
                .concat(),
            )?;
            work.git(
                &root,
                &[identity.as_slice(), &["tag", "-am", "v0.3.30", "v0.3.30"]].concat(),
            )?;
            let tag = String::from_utf8(work.git(&root, &["rev-parse", "refs/tags/v0.3.30"])?)
                .map_err(|error| error.to_string())?;
            let tag = tag.trim();
            let tip = work.peel_commit(&root, "HEAD")?;
            let zero = "0".repeat(tip.len());
            let updates = [
                RefUpdate {
                    local_oid: tip.clone(),
                    remote_ref: "refs/heads/main".into(),
                    remote_oid: base,
                },
                RefUpdate {
                    local_oid: tag.into(),
                    remote_ref: "refs/tags/v0.3.30".into(),
                    remote_oid: zero.clone(),
                },
            ];

            let before = work.sequence.load(Ordering::Relaxed);
            let no_cache = work.outgoing_tips(&root, &updates, false)?;
            assert_eq!(
                work.sequence.load(Ordering::Relaxed) - before,
                4,
                "three peels and one diff; no ls-tree when known base exists"
            );
            let plan = no_cache.get(&tip).ok_or("Missing tip.")?;
            assert_eq!(plan.paths, ["Cargo.toml", "removed.ps1"]);
            assert!(plan.blobs.is_none());

            let before = work.sequence.load(Ordering::Relaxed);
            let with_cache = work.outgoing_tips(&root, &updates, true)?;
            assert_eq!(
                work.sequence.load(Ordering::Relaxed) - before,
                5,
                "three peels, one diff, and one tree blob scan for sync"
            );
            let plan = with_cache.get(&tip).ok_or("Missing cached tip.")?;
            assert_eq!(plan.paths, ["Cargo.toml", "removed.ps1"]);
            let blobs = plan.blobs.as_ref().ok_or("Missing cached blobs.")?;
            assert_eq!(
                blobs.keys().map(String::as_str).collect::<Vec<_>>(),
                ["Cargo.toml", "unchanged.rs"]
            );

            let tag_only = [RefUpdate {
                local_oid: tag.into(),
                remote_ref: "refs/tags/v0.3.30".into(),
                remote_oid: zero,
            }];
            let tag_only_tips = work.outgoing_tips(&root, &tag_only, false)?;
            let tag_plan = tag_only_tips.get(&tip).ok_or("Missing tag-only tip.")?;
            assert_eq!(tag_plan.paths, ["Cargo.toml", "unchanged.rs"]);
            Ok(())
        })();
        drop(work);
        PushCheckSession::remove_entry(&scratch)?;
        result
    }

    #[test]
    fn push_sanity_cargo_check_scope_skips_heavy_checks_for_version_only_release() -> Result<()> {
        let root = crate::command::test_workspace_root()
            .canonicalize()
            .map_err(|error| error.to_string())?;
        let workspace = crate::impact::workspace::read(&root)?;
        let release_paths = vec![
            "Cargo.toml".into(),
            "Cargo.lock".into(),
            "tools/ci/native-boundary.runner.json".into(),
        ];
        let plan = select_checks(&release_paths);
        let affected: BTreeSet<String> = workspace.packages.keys().cloned().collect();
        let scoped = cargo_check_scope(true, &affected, &plan, &release_paths, &workspace);
        assert_eq!(
            scoped,
            CargoCheckScope {
                workspace_clippy: false,
                workspace_check: true,
                asr_clippy: false,
                ci_clippy_only: true,
                linux_portable_clippy: false,
                linux_ci_clippy: true,
                ci_tests: true,
                run_hexagon: false,
                run_release: false,
            }
        );

        let pins_only_paths = vec![
            "tools/native-reference/pins.json".into(),
            "tools/ci/native-boundary.runner.json".into(),
        ];
        let pins_only_plan = select_checks(&pins_only_paths);
        let pins_only = cargo_check_scope(
            true,
            &affected,
            &pins_only_plan,
            &pins_only_paths,
            &workspace,
        );
        assert!(!pins_only.workspace_check);
        assert!(pins_only.ci_clippy_only);
        assert!(pins_only.ci_tests);

        let lock_only_paths = vec!["config/prism-inference.lock.json".into()];
        let lock_only_plan = select_checks(&lock_only_paths);
        let lock_only = cargo_check_scope(
            true,
            &affected,
            &lock_only_plan,
            &lock_only_paths,
            &workspace,
        );
        assert!(lock_only.workspace_check);

        let normal_paths = vec![
            "Cargo.toml".into(),
            "tools/bonsai/src/release_package.rs".into(),
        ];
        let normal_plan = select_checks(&normal_paths);
        let normal = cargo_check_scope(false, &affected, &normal_plan, &normal_paths, &workspace);
        assert!(normal.workspace_clippy);
        assert!(!normal.workspace_check);
        assert!(normal.asr_clippy);
        assert!(!normal.ci_clippy_only);
        assert!(normal.linux_portable_clippy);
        assert!(normal.linux_ci_clippy);
        assert!(normal.ci_tests);
        assert!(normal.run_release);
        Ok(())
    }

    #[test]
    fn push_sanity_cargo_check_scope_covers_release_submodules_and_staging() -> Result<()> {
        let root = crate::command::test_workspace_root()
            .canonicalize()
            .map_err(|error| error.to_string())?;
        let workspace = crate::impact::workspace::read(&root)?;
        for (path, selected) in [
            ("tools/bonsai/src/release_package.rs", true),
            ("tools/bonsai/src/release_package/source.rs", true),
            ("tools/bonsai/src/release_tool.rs", true),
            ("tools/bonsai/src/release_tool/notices.rs", true),
            ("tools/bonsai/src/release_tool/publication/driver.rs", true),
            ("scripts/release/Invoke-CoordinatedRelease.ps1", true),
            ("scripts/Build-WindowsExecutable.ps1", true),
            ("tools/ci/stage_release_lane.ps1", true),
            ("tools/bonsai/src/release_toolbox.rs", false),
            ("tools/bonsai/src/adapter_stack.rs", false),
            ("docs/releases.md", false),
        ] {
            let paths = [path.to_owned()];
            let plan = select_checks(&paths);
            let scope = cargo_check_scope(false, &BTreeSet::new(), &plan, &paths, &workspace);
            assert_eq!(scope.run_release, selected, "{path}");
        }
        Ok(())
    }

    #[test]
    fn push_sanity_cargo_check_scope_scopes_hexagon_tests_to_hexagon_code_and_locks() -> Result<()>
    {
        let root = crate::command::test_workspace_root()
            .canonicalize()
            .map_err(|error| error.to_string())?;
        let workspace = crate::impact::workspace::read(&root)?;
        let bonsai_tools_affected = BTreeSet::from(["bonsai-tools".to_owned()]);
        let empty_affected = BTreeSet::new();

        for non_code_path in [
            ".github/workflows/hexagon-qualification.yml",
            "docs/hexagon.md",
            "docs/evidence/hexagon-x2-session-metadata.json",
        ] {
            let paths = vec![
                "tools/bonsai/src/weight_patch.rs".into(),
                non_code_path.into(),
            ];
            let plan = select_checks(&paths);
            let scoped =
                cargo_check_scope(false, &bonsai_tools_affected, &plan, &paths, &workspace);
            assert!(
                !scoped.run_hexagon,
                "expected run_hexagon=false for {non_code_path}"
            );
        }

        let fixture_paths = vec!["tools/bonsai/tests/fixtures/hexagon-dispatch-v1.json".into()];
        let fixture_plan = select_checks(&fixture_paths);
        let fixture_scoped = cargo_check_scope(
            false,
            &bonsai_tools_affected,
            &fixture_plan,
            &fixture_paths,
            &workspace,
        );
        assert!(fixture_scoped.run_hexagon);

        for lock_or_code_path in [
            "tools/bonsai/src/hexagon_tools/public_control/mod.rs",
            "tools/hexagon/packed-sources.json",
            "config/hexagon-dispatch.lock.json",
            "docs/evidence/hexagon-swift-operation-ledger.json",
        ] {
            let paths = vec![lock_or_code_path.into()];
            let plan = select_checks(&paths);
            let scoped = cargo_check_scope(false, &empty_affected, &plan, &paths, &workspace);
            assert!(
                scoped.run_hexagon,
                "expected run_hexagon=true for {lock_or_code_path}"
            );
        }

        Ok(())
    }

    #[test]
    fn push_sanity_version_only_cargo_toml_diff_rejects_non_version_edits() {
        let valid_diff = "\
diff --git a/Cargo.toml b/Cargo.toml
index 1111111..2222222 100644
--- a/Cargo.toml
+++ b/Cargo.toml
@@ -20 +20 @@ members = [
-version = \"0.3.29\"
+version = \"0.3.30\"
@@ -33,3 +33,3 @@ bonsai-gguf = { version = \"=0.1.21\", default-features = false }
-bonsai-native-hash = \"=0.1.18\"
-bonsai-neon-dot = { version = \"=0.1.21\", default-features = false }
-bonsai-windows-credentials = { version = \"=0.1.13\", path = \"src/windows-credentials\" }
+bonsai-native-hash = \"=0.1.19\"
+bonsai-neon-dot = { version = \"=0.1.22\", default-features = false }
+bonsai-windows-credentials = { version = \"=0.1.14\", path = \"src/windows-credentials\" }
diff --git a/src/windows-credentials/Cargo.toml b/src/windows-credentials/Cargo.toml
index 3333333..4444444 100644
--- a/src/windows-credentials/Cargo.toml
+++ b/src/windows-credentials/Cargo.toml
@@ -18 +18 @@
-bonsai-native-hash = \"0.1.18\"
+bonsai-native-hash = \"0.1.19\"
";
        assert!(is_version_only_cargo_toml_diff_text(valid_diff));
        assert!(is_version_only_cargo_toml_diff_text(""));

        for invalid in [
            // Added dependency key
            "\
@@ -32,0 +33 @@
+evil = \"=1.0.0\"
",
            // Removed dependency key
            "\
@@ -32 +31,0 @@
-serde = \"=1.0.229\"
",
            // Feature addition on dependency pin
            "\
@@ -32 +32 @@
-bonsai-gguf = { version = \"=0.1.21\", default-features = false }
+bonsai-gguf = { version = \"=0.1.22\", default-features = false, features = [\"evil\"] }
",
            // Lint or profile change
            "\
@@ -104 +104 @@
-warnings = \"deny\"
+warnings = \"allow\"
",
            // Section header edit
            "\
@@ -63 +63 @@
-[profile.release]
+[profile.release.package.\"*\"]
",
            // Prerelease or non-core version
            "\
@@ -20 +20 @@
-version = \"0.3.29\"
+version = \"0.3.30-alpha.1\"
",
            // rust-version edit
            "\
@@ -23 +23 @@
-rust-version = \"1.101.0\"
+rust-version = \"1.102.0\"
",
            // Changed crate name
            "\
@@ -33 +33 @@
-bonsai-native-hash = \"=0.1.18\"
+other-crate = \"=0.1.19\"
",
            // Dotted table key edit rather than string or inline table pin
            "\
@@ -33 +33 @@
-bonsai-native-hash.version = \"=0.1.18\"
+bonsai-native-hash.version = \"=0.1.19\"
",
        ] {
            assert!(
                !is_version_only_cargo_toml_diff_text(invalid),
                "expected rejection for:\n{invalid}"
            );
        }
    }

    #[test]
    fn push_sanity_cargo_check_scope_uses_ci_clippy_only_for_ci_only_edits() -> Result<()> {
        let root = crate::command::test_workspace_root()
            .canonicalize()
            .map_err(|error| error.to_string())?;
        let workspace = crate::impact::workspace::read(&root)?;

        let ci_paths = vec!["tools/ci/src/push_sanity.rs".into()];
        let ci_plan = select_checks(&ci_paths);
        let ci_affected = BTreeSet::from(["bonsai-ci".to_owned()]);
        let ci_scoped = cargo_check_scope(false, &ci_affected, &ci_plan, &ci_paths, &workspace);
        assert!(!ci_scoped.workspace_clippy);
        assert!(!ci_scoped.workspace_check);
        assert!(ci_scoped.ci_clippy_only);
        assert!(!ci_scoped.asr_clippy);
        assert!(ci_scoped.linux_ci_clippy);
        assert!(ci_scoped.ci_tests);

        let mixed_paths = vec![
            "tools/ci/src/push_sanity.rs".into(),
            "src/broker/src/lib.rs".into(),
        ];
        let mixed_plan = select_checks(&mixed_paths);
        let mixed_affected = BTreeSet::from(["bonsai-ci".to_owned(), "bonsai-broker".to_owned()]);
        let mixed_scoped = cargo_check_scope(
            false,
            &mixed_affected,
            &mixed_plan,
            &mixed_paths,
            &workspace,
        );
        assert!(mixed_scoped.workspace_clippy);
        assert!(!mixed_scoped.ci_clippy_only);
        assert!(mixed_scoped.ci_tests);
        Ok(())
    }

    #[test]
    fn push_sanity_format_packages_scopes_rs_edits_and_falls_back_for_config() -> Result<()> {
        let root = crate::command::test_workspace_root()
            .canonicalize()
            .map_err(|error| error.to_string())?;

        assert_eq!(
            format_packages(&root, &["src/broker/src/launcher.rs".into()]),
            Some(vec!["bonsai-broker".into()])
        );
        assert_eq!(
            format_packages(
                &super::super::canonical_path(root.clone())?,
                &["src/broker/src/launcher.rs".into()]
            ),
            Some(vec!["bonsai-broker".into()])
        );
        assert_eq!(
            format_packages(
                &root,
                &[
                    "tools/ci/src/push_sanity.rs".into(),
                    "src/broker/src/lib.rs".into(),
                    "src/broker/src/launcher.rs".into(),
                ]
            ),
            Some(vec!["bonsai-broker".into(), "bonsai-ci".into()])
        );
        assert_eq!(
            format_packages(&root, &["src/broker/src/does_not_exist_deleted.rs".into()]),
            Some(Vec::new())
        );

        for fallback in [
            vec![],
            vec!["rustfmt.toml".into()],
            vec!["src/audio/.rustfmt.toml".into()],
            vec!["Cargo.toml".into()],
            vec!["src/broker/Cargo.toml".into()],
            vec!["rust-toolchain.toml".into()],
            vec![".cargo/config.toml".into()],
            vec!["tools/native-reference/reference_numerics.rs".into()],
        ] {
            assert_eq!(
                format_packages(&root, &fallback),
                None,
                "expected full format fallback for {fallback:?}"
            );
        }
        Ok(())
    }
}
