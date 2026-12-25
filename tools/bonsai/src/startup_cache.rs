//! Content identities and checked executable receipts for native startup.
#![expect(
    clippy::redundant_pub_crate,
    reason = "Private startup modules expose only a crate-local implementation API."
)]

use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    ffi::OsString,
    fs::{self, File, OpenOptions, TryLockError},
    io::{Read as _, Seek as _, SeekFrom},
    path::{Component, Path, PathBuf},
    thread,
    time::{Duration, Instant},
};

use crate::{
    identity::Hasher,
    pe_format::{PeProbeError, read_pe_machine},
};
use bonsai_artifacts::{is_redirect, validate_external_path};
use serde::{Deserialize, Serialize};

const BUSY_CACHE_ERROR: &str = "Another process is preparing this startup cache.";

fn is_lock_busy(error: &std::io::Error) -> bool {
    if error.kind() == std::io::ErrorKind::WouldBlock {
        return true;
    }
    #[cfg(windows)]
    if matches!(error.raw_os_error(), Some(32 | 33)) {
        return true;
    }
    false
}

fn try_lock_file(path: &Path) -> crate::Result<Option<File>> {
    validate_external_path(path).map_err(|error| error.to_string())?;
    let mut options = OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt as _;
        // Keep the persistent sentinel at one name while owned. Open the leaf
        // itself so a replacement after path validation cannot redirect the lock.
        options.share_mode(0).custom_flags(0x0020_0000);
    }
    let guard = match options.open(path) {
        Ok(guard) => guard,
        Err(error) if is_lock_busy(&error) => return Ok(None),
        Err(error) => return Err(error.to_string()),
    };
    let metadata = guard.metadata().map_err(|error| error.to_string())?;
    if !metadata.is_file() || is_redirect(&metadata) {
        return Err("Startup cache locks must be ordinary files.".into());
    }
    match guard.try_lock() {
        Ok(()) => Ok(Some(guard)),
        Err(TryLockError::WouldBlock) => Ok(None),
        Err(TryLockError::Error(error)) if is_lock_busy(&error) => Ok(None),
        Err(TryLockError::Error(error)) => Err(error.to_string()),
    }
}

pub(crate) fn lock_file(path: &Path) -> crate::Result<File> {
    try_lock_file(path)?.ok_or_else(|| BUSY_CACHE_ERROR.into())
}

pub(crate) fn lock_file_waiting(path: &Path, timeout: Duration) -> crate::Result<File> {
    let deadline = Instant::now() + timeout;
    let mut attempt = 0_usize;
    loop {
        crate::startup_cancel::checkpoint()?;
        if let Some(guard) = try_lock_file(path)? {
            return Ok(guard);
        }
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            return Err(BUSY_CACHE_ERROR.into());
        };
        if remaining.is_zero() {
            return Err(BUSY_CACHE_ERROR.into());
        }
        let delay_ms = match attempt {
            0 => 5,
            1 => 10,
            2 => 20,
            _ => 40,
        };
        attempt = attempt.saturating_add(1);
        thread::sleep(Duration::from_millis(delay_ms).min(remaining));
    }
}

fn source_file(path: &Path) -> crate::Result<File> {
    crate::bounded_input::open_sequential_file(path)
        .map_err(|_| "Build inputs must be ordinary files.".into())
}

pub(crate) fn digest_file(path: &Path) -> crate::Result<String> {
    crate::startup_cancel::checkpoint()?;
    let mut file = source_file(path)?;
    let length = file.metadata().map_err(|error| error.to_string())?.len();
    #[cfg(windows)]
    if let Some(digest) = bonsai_windows_credentials::try_hash_locked_file_mapped(
        &file,
        length,
        &mut crate::startup_cancel::checkpoint,
        |error| error.to_string(),
    )? {
        return Ok(crate::identity::hex(&digest));
    }
    crate::identity::hash_reader_checked(
        &mut file,
        Some(length),
        None,
        &mut crate::startup_cancel::checkpoint,
    )
    .map(|(_, digest)| digest)
}

pub(crate) fn assert_arm64_file(file: &mut File, length: u64) -> crate::Result<()> {
    let machine = read_pe_machine(file, length).map_err(|error| match error {
        PeProbeError::DosRead(_) | PeProbeError::DosSignature => {
            "Invalid executable DOS header.".into()
        }
        PeProbeError::Offset => "Invalid executable PE offset.".into(),
        PeProbeError::Io(error) => error.to_string(),
        PeProbeError::PeSignature => "Expected a native ARM64 PE image.".into(),
    })?;
    if machine != 0xaa64 {
        return Err("Expected a native ARM64 PE image.".into());
    }
    Ok(())
}

pub(crate) fn assert_arm64(path: &Path) -> crate::Result<()> {
    let mut file = source_file(path)?;
    let length = file.metadata().map_err(|error| error.to_string())?.len();
    assert_arm64_file(&mut file, length)
}

fn hash_length_prefixed_bytes(hash: &mut Hasher, bytes: &[u8]) -> crate::Result<()> {
    hash.update(&bytes.len().to_le_bytes())?;
    hash.update(bytes)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BuildScope {
    All,
    Chat,
    Speech,
}

impl BuildScope {
    fn from_identity(identity: &str) -> Self {
        if identity.starts_with("crt-static-v1\nchat\n") {
            return Self::Chat;
        }
        if identity.starts_with("crt-static-v1\n") {
            let mut has_speech_pkg = false;
            let mut all_speech_pkgs = true;
            for line in identity.lines().rev() {
                if !line.starts_with("bonsai-") {
                    break;
                }
                if matches!(line, "bonsai-speech-asr" | "bonsai-speech-tts") {
                    has_speech_pkg = true;
                } else {
                    all_speech_pkgs = false;
                }
            }
            if has_speech_pkg && all_speech_pkgs {
                return Self::Speech;
            }
        }
        Self::All
    }

    fn excludes_non_manifest_in(self, root: &Path, path: &Path) -> bool {
        if self == Self::All {
            return false;
        }
        let Ok(relative) = path.strip_prefix(root) else {
            return false;
        };
        let mut parts = relative.components();
        let Some(first) = parts.next().and_then(|c| c.as_os_str().to_str()) else {
            return false;
        };
        let second = parts.next().and_then(|c| c.as_os_str().to_str());
        match self {
            Self::All => false,
            Self::Chat => {
                first == "tools"
                    || (first == "src"
                        && matches!(second, Some("speech-asr" | "speech-tts" | "speech-service")))
            }
            Self::Speech => {
                (first == "src" && matches!(second, Some("chat-ui" | "broker" | "markdown")))
                    || (first == "tools"
                        && matches!(
                            second,
                            Some("bonsai" | "ci" | "hexagon" | "native-reference" | "validation")
                        ))
            }
        }
    }
}

fn non_build_input(root: &Path, path: &Path) -> bool {
    let Ok(relative) = path.strip_prefix(root) else {
        return false;
    };
    let mut parts = relative.components();
    let Some(first) = parts.next() else {
        return false;
    };
    let first = first.as_os_str();
    // Parallel workers use this root-owned storage for independent checkouts.
    // Their sources and outputs are not inputs to this checkout. Explicit
    // include macros still add individual files below it in embedded_inputs;
    // Cargo path dependencies below it disable reuse in external_dependencies.
    matches!(
        first.to_str(),
        Some("docs" | ".github" | "scripts" | ".worktrees")
    ) || (parts.next().is_none()
        && path
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("md")))
        || (first == "tests"
            && path
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("ps1")))
}

#[cfg(test)]
fn enumerate(root: &Path, directory: &Path, files: &mut BTreeSet<PathBuf>) -> crate::Result<()> {
    enumerate_scoped(root, directory, BuildScope::All, files)
}

fn enumerate_scoped(
    root: &Path,
    directory: &Path,
    scope: BuildScope,
    files: &mut BTreeSet<PathBuf>,
) -> crate::Result<()> {
    crate::startup_cancel::checkpoint()?;
    for entry in fs::read_dir(directory).map_err(|error| error.to_string())? {
        let entry = entry.map_err(|error| error.to_string())?;
        let path = entry.path();
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if non_build_input(root, &path)
            || matches!(
                name.as_ref(),
                ".git" | ".agents" | ".codex" | "target" | "node_modules"
            )
            || (directory == root && matches!(name.as_ref(), "bin" | "obj" | "artifacts"))
            || (directory == root.join("tools/validation")
                && matches!(name.as_ref(), "bin" | "obj"))
        {
            continue;
        }
        let metadata = fs::symlink_metadata(&path).map_err(|error| error.to_string())?;
        if is_redirect(&metadata) {
            return Err("Reparse-point build inputs are unsupported.".into());
        }
        if metadata.is_dir() {
            enumerate_scoped(root, &path, scope, files)?;
        } else if metadata.is_file() {
            if !scope.excludes_non_manifest_in(root, &path)
                || path
                    .file_name()
                    .is_some_and(|file_name| file_name == "Cargo.toml")
            {
                files.insert(path);
            }
        } else {
            return Err("Build inputs must be ordinary files or directories.".into());
        }
    }
    Ok(())
}

fn is_build_environment_variable(name: &str) -> bool {
    let name = name.to_ascii_uppercase();
    if matches!(
        name.as_str(),
        "RUST_LOG" | "RUST_BACKTRACE" | "RUST_LIB_BACKTRACE"
    ) {
        return false;
    }
    [
        "CARGO",
        "RUST",
        "BONSAI",
        "CFLAGS",
        "CXXFLAGS",
        "VSCMD",
        "VCTOOLS",
        "WINDOWSSDK",
        "UNIVERSALCRT",
        "BINDGEN",
        "PKG_CONFIG",
        "PROGRAMFILES",
    ]
    .iter()
    .any(|prefix| name.starts_with(prefix))
        || matches!(
            name.as_str(),
            "CC" | "CXX"
                | "CL"
                | "_CL_"
                | "AR"
                | "RC"
                | "INCLUDE"
                | "LIB"
                | "LIBPATH"
                | "PATH"
                | "PATHEXT"
                | "SYSTEMROOT"
                | "SYSTEMDRIVE"
                | "WINDIR"
                | "PROGRAMDATA"
                | "USERPROFILE"
                | "LOCALAPPDATA"
                | "APPDATA"
                | "VSINSTALLDIR"
                | "VCINSTALLDIR"
                | "UCRTVERSION"
                | "HOST"
                | "TARGET"
                | "NUM_JOBS"
                | "OPT_LEVEL"
                | "PROFILE"
                | "DEBUG"
                | "SDKROOT"
        )
        || ["CC_", "CXX_", "AR_", "HOST_", "TARGET_"]
            .iter()
            .any(|prefix| name.starts_with(prefix))
}

#[derive(Debug)]
enum RustToken<'a> {
    Word(&'a str),
    Literal(Option<Cow<'a, str>>),
    Punctuation(u8),
}

// Only include expressions need parsing. Skip comments and complete literals so
// examples, tests and documentation mentioning include macros are never inputs.
fn rust_tokens(source: &str) -> Vec<RustToken<'_>> {
    let bytes = source.as_bytes();
    let mut index = 0;
    let mut tokens = Vec::new();
    while index < bytes.len() {
        if bytes[index..].starts_with(b"//") {
            index += bytes[index..]
                .iter()
                .position(|byte| *byte == b'\n')
                .unwrap_or(bytes.len() - index);
        } else if bytes[index..].starts_with(b"/*") {
            index += 2;
            let mut depth = 1;
            while index < bytes.len() && depth > 0 {
                if bytes[index..].starts_with(b"/*") {
                    depth += 1;
                    index += 2;
                } else if bytes[index..].starts_with(b"*/") {
                    depth -= 1;
                    index += 2;
                } else {
                    index += 1;
                }
            }
        } else if let Some((end, literal)) = rust_literal(source, index) {
            tokens.push(RustToken::Literal(literal));
            index = end;
        } else if bytes[index].is_ascii_alphabetic() || bytes[index] == b'_' {
            let start = index;
            index += 1;
            while index < bytes.len()
                && (bytes[index].is_ascii_alphanumeric() || bytes[index] == b'_')
            {
                index += 1;
            }
            tokens.push(RustToken::Word(&source[start..index]));
        } else {
            if !bytes[index].is_ascii_whitespace() {
                tokens.push(RustToken::Punctuation(bytes[index]));
            }
            index += 1;
        }
    }
    tokens
}

fn rust_literal(source: &str, start: usize) -> Option<(usize, Option<Cow<'_, str>>)> {
    let bytes = source.as_bytes();
    if matches!(bytes[start], b'b' | b'c')
        && bytes
            .get(start + 1)
            .is_some_and(|byte| matches!(*byte, b'r' | b'"' | b'\''))
    {
        return rust_literal(source, start + 1).map(|(end, _)| (end, None));
    }
    if bytes[start] == b'\'' {
        let content = &source[start + 1..];
        let character = content.chars().next()?;
        let mut end = start + 1 + character.len_utf8();
        if character == '\\' {
            let escaped = *bytes.get(end)?;
            end += 1;
            if escaped == b'x' {
                end += 2;
            } else if escaped == b'u' {
                end += source.get(end..)?.find('}')? + 1;
            }
        }
        return (bytes.get(end) == Some(&b'\'')).then_some((end + 1, None));
    }
    if bytes[start] == b'r' {
        let hashes = bytes[start + 1..]
            .iter()
            .take_while(|byte| **byte == b'#')
            .count();
        let quote = start + hashes + 1;
        if bytes.get(quote) == Some(&b'"') {
            let content = quote + 1;
            let end = bytes[content..]
                .iter()
                .enumerate()
                .find_map(|(offset, &byte)| {
                    (byte == b'"'
                        && bytes
                            .get(content + offset + 1..content + offset + 1 + hashes)
                            .is_some_and(|tail| tail.iter().all(|&item| item == b'#')))
                    .then_some(content + offset)
                })
                .unwrap_or(bytes.len());
            return Some((
                (end + 1 + hashes).min(bytes.len()),
                Some(Cow::Borrowed(&source[content..end])),
            ));
        }
    }
    if bytes[start] != b'"' {
        return None;
    }
    let mut end = start + 1;
    let mut escaped = false;
    while end < bytes.len() {
        if bytes[end] == b'\\' {
            escaped = true;
            end = (end + 2).min(bytes.len());
        } else if bytes[end] == b'"' {
            end += 1;
            let literal = if escaped {
                serde_json::from_str::<String>(&source[start..end])
                    .ok()
                    .map(Cow::Owned)
            } else {
                Some(Cow::Borrowed(&source[start + 1..end - 1]))
            };
            return Some((end, literal));
        } else {
            end += 1;
        }
    }
    Some((end, None))
}

fn punctuation(tokens: &[RustToken<'_>], index: &mut usize, value: u8) -> Option<()> {
    if matches!(tokens.get(*index), Some(RustToken::Punctuation(found)) if *found == value) {
        *index += 1;
        Some(())
    } else {
        None
    }
}

fn include_expression<'a>(
    tokens: &[RustToken<'a>],
    index: &mut usize,
    manifest: &Path,
    depth: usize,
) -> Option<Cow<'a, str>> {
    if depth > 8 {
        return None;
    }
    if let Some(RustToken::Literal(value)) = tokens.get(*index) {
        *index += 1;
        return value.clone();
    }
    let Some(RustToken::Word(name @ ("concat" | "env"))) = tokens.get(*index) else {
        return None;
    };
    *index += 1;
    punctuation(tokens, index, b'!')?;
    punctuation(tokens, index, b'(')?;
    if *name == "env" {
        let value = include_expression(tokens, index, manifest, depth + 1)?;
        if value != "CARGO_MANIFEST_DIR" {
            return None;
        }
        punctuation(tokens, index, b')')?;
        return Some(Cow::Owned(manifest.to_string_lossy().into_owned()));
    }
    let mut value = String::new();
    loop {
        value.push_str(&include_expression(tokens, index, manifest, depth + 1)?);
        if punctuation(tokens, index, b',').is_none() {
            break;
        }
        if matches!(tokens.get(*index), Some(RustToken::Punctuation(b')'))) {
            break;
        }
    }
    punctuation(tokens, index, b')')?;
    Some(Cow::Owned(value))
}

// The frozen ZwZ2 scorer uses a local, single-literal macro to name its PNGs.
// Accept only this shape and direct calls in the same file. An exported macro,
// indirect call or unrecognized argument must still disable reuse.
fn literal_macro_inputs(tokens: &[RustToken<'_>], index: usize) -> Option<Vec<String>> {
    use RustToken::{Literal, Punctuation as P, Word};

    let [
        before @ ..,
        Word("macro_rules"),
        P(b'!'),
        Word(name),
        P(b'{'),
        P(b'('),
        P(b'$'),
        Word(parameter),
        P(b':'),
        Word("literal"),
        P(b')'),
        P(b'='),
        P(b'>'),
        P(b'{'),
    ] = &tokens[..index]
    else {
        return None;
    };
    let [
        Word("include_bytes" | "include_str"),
        P(b'!'),
        P(b'('),
        Word("concat"),
        P(b'!'),
        P(b'('),
        Literal(Some(prefix)),
        P(b','),
        P(b'$'),
        Word(argument),
        P(b','),
        Literal(Some(suffix)),
        tail @ ..,
    ] = &tokens[index..]
    else {
        return None;
    };
    let mut cursor = 0;
    let _ = punctuation(tail, &mut cursor, b',');
    punctuation(tail, &mut cursor, b')')?;
    punctuation(tail, &mut cursor, b')')?;
    if let [P(b'.'), Word("as_slice"), P(b'('), P(b')'), ..] = &tail[cursor..] {
        cursor += 4;
    }
    let _ = punctuation(tail, &mut cursor, b';');
    punctuation(tail, &mut cursor, b'}')?;
    let _ = punctuation(tail, &mut cursor, b';');
    punctuation(tail, &mut cursor, b'}')?;
    if parameter != argument
        || tokens.iter().any(|t| matches!(t, Word("macro_export")))
        || tokens.windows(3).any(|window| {
            matches!(
                window,
                [Word("mod"), Word(_), P(b';')] | [Word("include"), P(b'!'), _]
            )
        })
    {
        return None;
    }
    let mut inputs = Vec::new();
    for (position, token) in tokens.iter().enumerate() {
        if !matches!(token, Word(id) if id == name) {
            continue;
        }
        if position == before.len() + 2 {
            continue;
        }
        if position < index {
            return None;
        }
        let [P(b'!'), P(b'('), Literal(Some(value)), P(b')'), ..] = &tokens[position + 1..] else {
            return None;
        };
        inputs.push(format!("{prefix}{value}{suffix}"));
    }
    (!inputs.is_empty()).then_some(inputs)
}

#[cfg(test)]
fn embedded_inputs(repository: &Path, files: &mut BTreeSet<PathBuf>) -> crate::Result<bool> {
    embedded_inputs_with_digests(repository, files, None)
}

fn embedded_inputs_with_digests(
    repository: &Path,
    files: &mut BTreeSet<PathBuf>,
    mut digests: Option<&mut BTreeMap<PathBuf, String>>,
) -> crate::Result<bool> {
    let mut pending = files
        .iter()
        .filter(|path| path.extension().is_some_and(|extension| extension == "rs"))
        .cloned()
        .collect::<BTreeSet<_>>();
    let mut parsed = BTreeSet::new();
    let mut supported = true;
    while let Some(file) = pending.pop_first() {
        if !parsed.insert(file.clone()) {
            continue;
        }
        crate::startup_cancel::checkpoint()?;
        let mut reader = source_file(&file)?;
        let mut source = String::new();
        reader
            .read_to_string(&mut source)
            .map_err(|error| error.to_string())?;
        if let Some(digests) = digests.as_deref_mut() {
            digests.insert(file.clone(), crate::identity::sha256(source.as_bytes()));
        }
        if !source.contains("include") {
            continue;
        }
        let tokens = rust_tokens(&source);
        let manifest = file
            .ancestors()
            .find(|path| path.join("Cargo.toml").is_file())
            .unwrap_or(repository);
        for (index, token) in tokens.iter().enumerate() {
            let RustToken::Word(name @ ("include" | "include_str" | "include_bytes")) = token
            else {
                continue;
            };
            let mut cursor = index + 1;
            if punctuation(&tokens, &mut cursor, b'!').is_none() {
                continue;
            }
            let ending = match tokens.get(cursor) {
                Some(RustToken::Punctuation(b'(')) => b')',
                Some(RustToken::Punctuation(b'{')) => b'}',
                Some(RustToken::Punctuation(b'[')) => b']',
                _ => {
                    supported = false;
                    continue;
                }
            };
            cursor += 1;
            let values = if let Some(value) = include_expression(&tokens, &mut cursor, manifest, 0)
            {
                let _ = punctuation(&tokens, &mut cursor, b',');
                if punctuation(&tokens, &mut cursor, ending).is_none() {
                    supported = false;
                    continue;
                }
                vec![value.into_owned()]
            } else if let Some(values) = literal_macro_inputs(&tokens, index) {
                values
            } else {
                supported = false;
                continue;
            };
            for value in values {
                let input =
                    normalize_path_components(&file.parent().unwrap_or(repository).join(value));
                if !input.starts_with(repository) {
                    supported = false;
                    continue;
                }
                if !files.contains(&input) {
                    for ancestor in input
                        .ancestors()
                        .take_while(|path| path.starts_with(repository))
                    {
                        if is_redirect(
                            &fs::symlink_metadata(ancestor).map_err(|error| error.to_string())?,
                        ) {
                            return Err("Reparse-point embedded inputs are unsupported.".into());
                        }
                    }
                    if *name == "include" {
                        files.insert(input.clone());
                        if !parsed.contains(&input) {
                            pending.insert(input);
                        }
                    } else {
                        files.insert(input);
                    }
                } else if *name == "include" && !parsed.contains(&input) {
                    pending.insert(input);
                }
            }
        }
    }
    Ok(supported)
}

fn assignments<'a>(content: &'a str, key: &str) -> Vec<&'a str> {
    let mut values = Vec::new();
    for (index, _) in content.match_indices(key) {
        if index > 0 && content.as_bytes()[index - 1].is_ascii_alphanumeric() {
            continue;
        }
        let suffix = &content[index + key.len()..];
        let Some(suffix) = suffix.trim_start().strip_prefix('=') else {
            continue;
        };
        let suffix = suffix.trim_start();
        let Some(quote @ ('\'' | '"')) = suffix.chars().next() else {
            values.push("");
            continue;
        };
        let suffix = &suffix[1..];
        if let Some(end) = suffix.find(quote) {
            values.push(&suffix[..end]);
        }
    }
    values
}

fn normalize_path_components(path: &Path) -> PathBuf {
    let mut result = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                result.pop();
            }
            _ => result.push(component.as_os_str()),
        }
    }
    result
}

fn external_dependencies(content: &str, manifest: &Path, root: &Path) -> bool {
    assignments(content, "path").into_iter().any(|value| {
        let dependency = Path::new(value);
        let dependency = normalize_path_components(&if dependency.is_absolute() {
            dependency.to_owned()
        } else {
            manifest.parent().unwrap_or(root).join(dependency)
        });
        value.is_empty()
            || !dependency.starts_with(root)
            || non_build_input(root, &dependency)
            || dependency.strip_prefix(root).is_ok_and(|relative| {
                relative.components().any(|part| {
                    matches!(
                        part.as_os_str().to_str(),
                        Some(".git" | ".agents" | ".codex" | "target" | "node_modules")
                    )
                }) || relative.starts_with("bin")
                    || relative.starts_with("obj")
                    || relative.starts_with("artifacts")
                    || relative.starts_with("tools/validation/bin")
                    || relative.starts_with("tools/validation/obj")
            })
    })
}

fn configs_from(directory: &Path, paths: &mut BTreeSet<PathBuf>) -> crate::Result<()> {
    for ancestor in directory.ancestors() {
        for name in ["config", "config.toml"] {
            let path = ancestor.join(".cargo").join(name);
            match fs::symlink_metadata(&path) {
                Ok(metadata) if metadata.is_file() && !is_redirect(&metadata) => {
                    paths.insert(path);
                }
                Ok(_) => return Err("Cargo configuration must be an ordinary file.".into()),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.to_string()),
            }
        }
    }
    Ok(())
}

fn build_configurations(
    repository: &Path,
    working: &Path,
    environment: &BTreeMap<String, String>,
) -> crate::Result<(BTreeSet<PathBuf>, bool)> {
    let mut configs = BTreeSet::new();
    configs_from(repository, &mut configs)?;
    configs_from(working, &mut configs)?;
    let home = environment
        .get("CARGO_HOME")
        .map(PathBuf::from)
        .or_else(|| {
            environment
                .get("USERPROFILE")
                .map(|profile| PathBuf::from(profile).join(".cargo"))
        });
    if let Some(home) = home {
        if !home.is_absolute() {
            return Ok((configs, false));
        }
        for name in ["config", "config.toml"] {
            let path = home.join(name);
            match fs::symlink_metadata(&path) {
                Ok(metadata) if metadata.is_file() && !is_redirect(&metadata) => {
                    configs.insert(path);
                }
                Ok(_) => return Err("Cargo configuration must be an ordinary file.".into()),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.to_string()),
            }
        }
    }
    Ok((configs, true))
}

fn cargo_config_supports_reuse(config: &toml::Table) -> bool {
    config.iter().all(|(key, value)| {
        !matches!(
            key.as_str(),
            "paths"
                | "path"
                | "directory"
                | "local-registry"
                | "replace-with"
                | "rustc"
                | "rustc-wrapper"
                | "rustc-workspace-wrapper"
        ) && (key != "linker" || value.as_str() == Some("rust-lld"))
            && value.as_table().is_none_or(cargo_config_supports_reuse)
    })
}

pub(crate) fn fingerprint(
    repository: &Path,
    working: &Path,
    identity: &str,
) -> crate::Result<Option<String>> {
    crate::startup_cancel::checkpoint()?;
    let Some(environment) = build_environment_values(std::env::vars_os()) else {
        return Ok(None);
    };
    fingerprint_with(repository, working, identity, &environment)
}

fn build_environment_values(
    entries: impl IntoIterator<Item = (OsString, OsString)>,
) -> Option<BTreeMap<String, String>> {
    let mut environment = BTreeMap::new();
    for (name, value) in entries {
        let name = name.to_str()?;
        if is_build_environment_variable(name) {
            // Receipts use Unicode strings. An unrepresentable input disables
            // reuse instead of aliasing distinct native values through U+FFFD.
            environment.insert(name.to_ascii_uppercase(), value.into_string().ok()?);
        }
    }
    Some(environment)
}

fn fingerprint_with(
    repository: &Path,
    working: &Path,
    identity: &str,
    environment: &BTreeMap<String, String>,
) -> crate::Result<Option<String>> {
    if !repository.is_absolute()
        || !working.is_absolute()
        || repository
            .components()
            .any(|part| matches!(part, Component::ParentDir))
    {
        return Err("Build paths must be expanded and absolute.".into());
    }
    let Some(repository_name) = repository.to_str() else {
        return Ok(None);
    };
    for ancestor in repository.ancestors() {
        if is_redirect(&fs::symlink_metadata(ancestor).map_err(|error| error.to_string())?) {
            return Err("Reparse-point repository storage is unsupported.".into());
        }
    }
    let mut files = BTreeSet::new();
    enumerate_scoped(
        repository,
        repository,
        BuildScope::from_identity(identity),
        &mut files,
    )?;
    let mut digests = BTreeMap::new();
    let mut supported = embedded_inputs_with_digests(repository, &mut files, Some(&mut digests))?;
    let mut hash = Hasher::new()?;
    // Bind the source-build policy as well as its Cargo config and environment.
    // Older receipts may represent builds that only forwarded static CRT flags.
    hash_length_prefixed_bytes(&mut hash, b"bonsai-rust-startup-v3")?;
    hash_length_prefixed_bytes(&mut hash, repository_name.as_bytes())?;
    hash_length_prefixed_bytes(&mut hash, identity.as_bytes())?;
    for file in files {
        let relative = file
            .strip_prefix(repository)
            .map_err(|error| error.to_string())?;
        let Some(relative) = relative.to_str() else {
            return Ok(None);
        };
        hash_length_prefixed_bytes(&mut hash, relative.as_bytes())?;
        if file.file_name().is_some_and(|name| name == "Cargo.toml") {
            crate::startup_cancel::checkpoint()?;
            let mut reader = source_file(&file)?;
            let mut content = String::new();
            reader
                .read_to_string(&mut content)
                .map_err(|error| error.to_string())?;
            hash_length_prefixed_bytes(
                &mut hash,
                crate::identity::sha256(content.as_bytes()).as_bytes(),
            )?;
            supported &= !external_dependencies(&content, &file, repository);
        } else if let Some(digest) = digests.get(&file) {
            hash_length_prefixed_bytes(&mut hash, digest.as_bytes())?;
        } else {
            hash_length_prefixed_bytes(&mut hash, digest_file(&file)?.as_bytes())?;
        }
    }
    for (name, value) in environment {
        hash_length_prefixed_bytes(&mut hash, name.as_bytes())?;
        hash_length_prefixed_bytes(&mut hash, value.as_bytes())?;
    }
    for name in [
        "RUSTC",
        "RUSTC_WRAPPER",
        "RUSTC_WORKSPACE_WRAPPER",
        "CARGO_BUILD_RUSTC",
        "CARGO_BUILD_RUSTC_WRAPPER",
        "CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER",
    ] {
        supported &= environment.get(name).is_none_or(String::is_empty);
    }
    let (configs, configurations_supported) =
        build_configurations(repository, working, environment)?;
    supported &= configurations_supported;
    for config in configs {
        let content = fs::read_to_string(&config).map_err(|error| error.to_string())?;
        let Some(config_name) = config.to_str() else {
            return Ok(None);
        };
        hash_length_prefixed_bytes(&mut hash, config_name.as_bytes())?;
        hash_length_prefixed_bytes(&mut hash, content.as_bytes())?;
        // Only the pinned toolchain's bundled linker name is admitted as a
        // Cargo linker setting; external linker paths still disable reuse.
        // Rustflags, including explicit comparison overrides, are hashed.
        supported &= toml::from_str::<toml::Table>(&content)
            .is_ok_and(|config| cargo_config_supports_reuse(&config));
    }
    if supported {
        Ok(Some(hash.finalize_hex()?))
    } else {
        Ok(None)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Output {
    path: PathBuf,
    sha256: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    version: u32,
    identity: String,
    fingerprint: String,
    outputs: BTreeMap<String, Output>,
}

pub(crate) fn matches(
    receipt: &Path,
    identity: &str,
    fingerprint: &str,
    outputs: &BTreeMap<String, PathBuf>,
) -> bool {
    read_receipt(receipt, identity, fingerprint, outputs).is_ok()
}

fn read_receipt(
    receipt: &Path,
    identity: &str,
    fingerprint: &str,
    outputs: &BTreeMap<String, PathBuf>,
) -> crate::Result<()> {
    validate_external_path(receipt).map_err(|error| error.to_string())?;
    let data = crate::bounded_input::read_open_file(
        source_file(receipt)?,
        65536,
        "Build receipt is too large.",
    )?;
    let record: Receipt = serde_json::from_slice(&data).map_err(|error| error.to_string())?;
    if record.version != 2
        || record.identity != identity
        || record.fingerprint != fingerprint
        || record.outputs.len() != outputs.len()
    {
        return Err("Build receipt is stale.".into());
    }
    for (name, path) in outputs {
        validate_external_path(path).map_err(|error| error.to_string())?;
        let output = record
            .outputs
            .get(name)
            .ok_or("Build output is missing from receipt.")?;
        if output.path != *path {
            return Err("Build output digest or path changed.".into());
        }
        crate::startup_cancel::checkpoint()?;
        let mut file = source_file(path)?;
        let (length, digest) = crate::identity::hash_reader_checked(
            &mut file,
            None,
            None,
            &mut crate::startup_cancel::checkpoint,
        )?;
        if output.sha256 != digest {
            return Err("Build output digest or path changed.".into());
        }
        file.seek(SeekFrom::Start(0))
            .map_err(|error| error.to_string())?;
        assert_arm64_file(&mut file, length)?;
    }
    Ok(())
}

fn preparation_nonce(value: &str) -> bool {
    let mut parts = value.split('-');
    (0..3).all(|_| {
        parts
            .next()
            .is_some_and(|part| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit()))
    }) && parts.next().is_none()
}

// Called under the target-directory build lock. Include obsolete identities:
// their unpublished temporaries are never read again by current preparation.
pub(crate) fn remove_abandoned_receipts(receipt: &Path) -> crate::Result<()> {
    validate_external_path(receipt).map_err(|error| error.to_string())?;
    let directory = receipt.parent().ok_or("Missing receipt directory.")?;
    let prefix = format!(
        "{}.",
        receipt
            .file_name()
            .ok_or("Missing receipt name.")?
            .to_string_lossy()
    );
    for entry in fs::read_dir(directory).map_err(|error| error.to_string())? {
        let entry = entry.map_err(|error| error.to_string())?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let Some(temporary) = name.strip_suffix(".tmp") else {
            continue;
        };
        let unique = temporary.strip_prefix(&prefix).or_else(|| {
            let (digest, unique) = temporary
                .strip_prefix("startup-build-")?
                .split_once(".json.")?;
            crate::identity::is_lower_hex(digest, 64).then_some(unique)
        });
        if !unique.is_some_and(preparation_nonce) {
            continue;
        }
        let path = entry.path();
        validate_external_path(&path).map_err(|error| error.to_string())?;
        fs::remove_file(path).map_err(|error| error.to_string())?;
    }
    Ok(())
}

pub(crate) fn write_receipt(
    receipt: &Path,
    identity: String,
    fingerprint: String,
    outputs: &BTreeMap<String, PathBuf>,
) -> crate::Result<()> {
    validate_external_path(receipt).map_err(|error| error.to_string())?;
    let outputs = outputs
        .iter()
        .map(|(name, path)| {
            crate::startup_cancel::checkpoint()?;
            let mut file = source_file(path)?;
            let length = file.metadata().map_err(|error| error.to_string())?.len();
            assert_arm64_file(&mut file, length)?;
            file.seek(SeekFrom::Start(0))
                .map_err(|error| error.to_string())?;
            let (_, sha256) = crate::identity::hash_reader_checked(
                &mut file,
                Some(length),
                None,
                &mut crate::startup_cancel::checkpoint,
            )?;
            Ok((
                name.clone(),
                Output {
                    path: path.clone(),
                    sha256,
                },
            ))
        })
        .collect::<crate::Result<_>>()?;
    let record = Receipt {
        version: 2,
        identity,
        fingerprint,
        outputs,
    };
    let bytes = serde_json::to_vec(&record).map_err(|error| error.to_string())?;
    crate::bounded_input::write_atomic_synced(receipt, &bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> crate::Result<(PathBuf, PathBuf)> {
        let scratch = std::env::temp_dir().join(format!(
            "Bonsai-RustCache-{}",
            crate::startup_process::unique()
        ));
        let repo = scratch.join("repository");
        fs::create_dir_all(repo.join("src")).map_err(|error| error.to_string())?;
        fs::write(repo.join("Cargo.toml"), "[package]\nname = 'fixture'\n")
            .map_err(|error| error.to_string())?;
        fs::write(repo.join("src/main.rs"), "first source").map_err(|error| error.to_string())?;
        Ok((scratch, repo))
    }

    #[test]
    fn cache_lock_keeps_sentinel_stable_and_releases_without_deleting() -> crate::Result<()> {
        let (scratch, _) = fixture()?;
        let path = scratch.join("build.lock");
        let original = b"persistent lock sentinel";
        fs::write(&path, original).map_err(|error| error.to_string())?;
        let guard = lock_file(&path)?;
        assert!(lock_file(&path).is_err());
        #[cfg(windows)]
        {
            assert!(fs::remove_file(&path).is_err());
            assert!(fs::rename(&path, scratch.join("moved.lock")).is_err());
        }
        drop(guard);
        assert_eq!(
            fs::read(&path).map_err(|error| error.to_string())?,
            original
        );
        let guard = lock_file(&path)?;
        assert!(lock_file(&path).is_err());
        drop(guard);
        assert!(path.is_file());
        fs::remove_dir_all(&scratch).map_err(|error| error.to_string())
    }

    #[test]
    fn lock_file_waiting_acquires_after_release_and_honors_timeout_and_cancellation()
    -> crate::Result<()> {
        use std::sync::{Arc, atomic::AtomicBool};

        let (scratch, _) = fixture()?;
        let path = scratch.join("wait.lock");
        let guard = lock_file(&path)?;
        let timed_out = lock_file_waiting(&path, Duration::from_millis(20))
            .err()
            .ok_or("Accepted a busy cache lock before timeout.")?;
        assert_eq!(timed_out, BUSY_CACHE_ERROR);

        let cancelled = Arc::new(AtomicBool::new(true));
        let cancel_error = crate::startup_cancel::with_peer_cancellation(&cancelled, || {
            lock_file_waiting(&path, Duration::from_secs(5))
        })
        .err()
        .ok_or("Accepted a peer-cancelled cache lock.")?;
        assert_eq!(
            cancel_error,
            "Startup operation cancelled after a peer failed."
        );

        let waiter_path = path.clone();
        let acquired = thread::scope(|scope| {
            let handle = thread::Builder::new()
                .name("wait-lock-test".into())
                .spawn_scoped(scope, move || {
                    lock_file_waiting(&waiter_path, Duration::from_secs(2))
                })
                .map_err(|error| error.to_string())?;
            thread::sleep(Duration::from_millis(25));
            drop(guard);
            handle
                .join()
                .map_err(|_| "Lock waiter thread panicked.".to_owned())?
        })?;
        drop(acquired);
        fs::remove_dir_all(&scratch).map_err(|error| error.to_string())
    }

    #[test]
    fn fingerprint_tracks_contents_config_and_new_inputs() -> crate::Result<()> {
        let (scratch, repo) = fixture()?;
        let env = BTreeMap::new();
        let first = fingerprint_with(&repo, &scratch, "test", &env)?;
        assert!(first.is_some());
        assert_eq!(
            first,
            fingerprint_with(&repo, &scratch.join("another-launch"), "test", &env)?
        );
        let source = repo.join("src/main.rs");
        let old_time = fs::metadata(&source)
            .map_err(|error| error.to_string())?
            .modified()
            .map_err(|error| error.to_string())?;
        fs::write(&source, "other source").map_err(|error| error.to_string())?;
        OpenOptions::new()
            .write(true)
            .open(&source)
            .map_err(|error| error.to_string())?
            .set_modified(old_time)
            .map_err(|error| error.to_string())?;
        let changed = fingerprint_with(&repo, &scratch, "test", &env)?;
        assert_ne!(first, changed);
        fs::write(repo.join("src/new.rs"), "new").map_err(|error| error.to_string())?;
        assert_ne!(changed, fingerprint_with(&repo, &scratch, "test", &env)?);
        fs::remove_file(repo.join("src/new.rs")).map_err(|error| error.to_string())?;
        assert_eq!(changed, fingerprint_with(&repo, &scratch, "test", &env)?);
        fs::create_dir(repo.join(".cargo")).map_err(|error| error.to_string())?;
        fs::write(
            repo.join(".cargo/config.toml"),
            include_str!("../../../.cargo/config.toml"),
        )
        .map_err(|error| error.to_string())?;
        let with_config = fingerprint_with(&repo, &scratch, "test", &env)?;
        assert!(with_config.is_some());
        assert_ne!(changed, with_config);
        let mut host_override = env.clone();
        host_override.insert("CARGO_HOST_RUSTFLAGS".into(), "-C opt-level=1".into());
        assert_ne!(
            with_config,
            fingerprint_with(&repo, &scratch, "test", &host_override)?
        );
        fs::write(
            repo.join(".cargo/config.toml"),
            "[target.aarch64-pc-windows-msvc]\n\"linker\" = 'C:/external/link.exe'\n",
        )
        .map_err(|error| error.to_string())?;
        assert!(fingerprint_with(&repo, &scratch, "test", &env)?.is_none());
        fs::write(
            repo.join(".cargo/config.toml"),
            "[host.aarch64-pc-windows-msvc]\nlinker = 'C:/external/link.exe'\n",
        )
        .map_err(|error| error.to_string())?;
        assert!(fingerprint_with(&repo, &scratch, "test", &env)?.is_none());
        fs::write(
            repo.join(".cargo/config.toml"),
            "[patch.crates-io]\nexample = { path = 'C:/external' }\n",
        )
        .map_err(|error| error.to_string())?;
        assert!(fingerprint_with(&repo, &scratch, "test", &env)?.is_none());
        assert!(!is_build_environment_variable("WT_SESSION"));
        assert!(!is_build_environment_variable("CODEX_THREAD_ID"));
        assert!(is_build_environment_variable("RUSTFLAGS"));
        Ok(())
    }

    #[test]
    fn fingerprint_environment_preserves_unicode_without_normalizing() {
        let values = build_environment_values([
            ("rustflags".into(), "--cfg=\u{e9}".into()),
            ("CARGO_HOME".into(), "C:/\u{6a21}\u{578b}/\u{1f331}".into()),
            ("WT_SESSION".into(), "ignored".into()),
        ]);
        assert_eq!(
            values,
            Some(BTreeMap::from([
                ("RUSTFLAGS".into(), "--cfg=\u{e9}".into()),
                ("CARGO_HOME".into(), "C:/\u{6a21}\u{578b}/\u{1f331}".into()),
            ]))
        );
        assert_ne!(
            values,
            build_environment_values([
                ("RUSTFLAGS".into(), "--cfg=e\u{301}".into()),
                ("CARGO_HOME".into(), "C:/\u{6a21}\u{578b}/\u{1f331}".into()),
            ])
        );
    }

    #[cfg(windows)]
    #[test]
    fn fingerprint_unrepresentable_native_inputs_disable_reuse() -> crate::Result<()> {
        use std::os::windows::ffi::OsStringExt as _;

        for unit in [0xd800, 0xd801] {
            let invalid = OsString::from_wide(&[unit]);
            assert!(build_environment_values([("RUSTFLAGS".into(), invalid.clone())]).is_none());
            assert!(build_environment_values([(invalid.clone(), "value".into())]).is_none());
            // Non-build values have no effect on the executable identity.
            assert_eq!(
                build_environment_values([("WT_SESSION".into(), invalid)]),
                Some(BTreeMap::new())
            );
        }
        let (scratch, repo) = fixture()?;
        let environment = BTreeMap::new();
        assert!(fingerprint_with(&repo, &scratch, "test", &environment)?.is_some());
        let source = repo.join("src").join(OsString::from_wide(&[
            0xd800,
            u16::from(b'.'),
            u16::from(b'r'),
            u16::from(b's'),
        ]));
        fs::write(&source, "native filename").map_err(|error| error.to_string())?;
        assert!(fingerprint_with(&repo, &scratch, "test", &environment)?.is_none());
        fs::remove_dir_all(scratch).map_err(|error| error.to_string())
    }

    #[test]
    fn absolute_and_relative_external_sources_disable_reuse() {
        let root = std::env::temp_dir().join("repository");
        let manifest = root.join("src/app/Cargo.toml");
        assert!(external_dependencies(
            "dependency = { path = '../../../outside' }",
            &manifest,
            &root
        ));
        let absolute = std::env::temp_dir().join("outside");
        assert!(external_dependencies(
            &format!("dependency = {{ path = '{}' }}", absolute.display()),
            &manifest,
            &root
        ));
        assert!(!external_dependencies(
            "dependency = { path = '../local' }",
            &manifest,
            &root
        ));
        assert!(external_dependencies(
            "dependency = { path = '../../docs/local' }",
            &manifest,
            &root
        ));
        assert!(external_dependencies(
            "dependency = { path = '../../.worktrees/worker/local' }",
            &manifest,
            &root
        ));
    }

    #[test]
    fn worker_checkouts_are_not_scanned_but_explicit_embeds_are_tracked() -> crate::Result<()> {
        let (scratch, repo) = fixture()?;
        let environment = BTreeMap::new();
        let before = fingerprint_with(&repo, &scratch, "test", &environment)?;
        let worker = repo.join(".worktrees/worker");
        fs::create_dir_all(worker.join("src")).map_err(|error| error.to_string())?;
        // Unknown worker embeds would disable reuse if that checkout were scanned.
        fs::write(worker.join("src/main.rs"), "include!(unknown!());")
            .map_err(|error| error.to_string())?;
        let embedded = worker.join("message.txt");
        fs::write(&embedded, "first").map_err(|error| error.to_string())?;
        assert_eq!(
            before,
            fingerprint_with(&repo, &scratch, "test", &environment)?
        );
        fs::write(
            repo.join("src/main.rs"),
            "const TEXT: &str = include_str!(\"../.worktrees/worker/message.txt\");",
        )
        .map_err(|error| error.to_string())?;
        let first_embed = fingerprint_with(&repo, &scratch, "test", &environment)?;
        assert!(first_embed.is_some());
        fs::write(&embedded, "other").map_err(|error| error.to_string())?;
        assert_ne!(
            first_embed,
            fingerprint_with(&repo, &scratch, "test", &environment)?
        );
        fs::remove_dir_all(scratch).map_err(|error| error.to_string())
    }

    #[test]
    fn non_build_edits_are_ignored_but_all_embedded_inputs_are_hashed() -> crate::Result<()> {
        let (scratch, repo) = fixture()?;
        let environment = BTreeMap::new();
        let before = fingerprint_with(&repo, &scratch, "test", &environment)?;
        for (path, content) in [
            ("README.md", "readme"),
            ("docs/guide.md", "guide"),
            (".github/workflows/build.yml", "workflow"),
            ("scripts/Start-Chat.ps1", "script"),
            ("tests/Test-Chat.ps1", "test"),
        ] {
            let path = repo.join(path);
            fs::create_dir_all(path.parent().ok_or("Missing fixture directory.")?)
                .map_err(|error| error.to_string())?;
            fs::write(path, content).map_err(|error| error.to_string())?;
        }
        assert_eq!(
            before,
            fingerprint_with(&repo, &scratch, "test", &environment)?
        );
        fs::write(
            repo.join("docs/source.inc"),
            "const NESTED: &str = include_str!(\"../README.md\");",
        )
        .map_err(|error| error.to_string())?;
        fs::write(
            repo.join("src/main.rs"),
            r##"
            let quote = b'"'; let character = '\''; let value: &'static str = "";
            let example = r#"include_str!(unknown!())"#;
            /* include_bytes!(unknown!()) /* nested */ */
            const README: &str = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/README.md"));
            const SCRIPT: &[u8] = include_bytes!(r#"../scripts/Start-Chat.ps1"#);
            include!("../docs/source.inc");
        "##,
        )
        .map_err(|error| error.to_string())?;
        let embedded = fingerprint_with(&repo, &scratch, "test", &environment)?;
        assert!(embedded.is_some());
        fs::write(
            repo.join("scripts/Start-Chat.ps1"),
            "edited embedded script",
        )
        .map_err(|error| error.to_string())?;
        assert_ne!(
            embedded,
            fingerprint_with(&repo, &scratch, "test", &environment)?
        );
        fs::write(
            repo.join("src/main.rs"),
            "include_str!(concat!(env!(\"UNKNOWN_INPUT\"), \"/file\"));",
        )
        .map_err(|error| error.to_string())?;
        assert!(fingerprint_with(&repo, &scratch, "test", &environment)?.is_none());
        assert!(!is_build_environment_variable("RUST_LOG"));
        assert!(!is_build_environment_variable("RUST_BACKTRACE"));
        Ok(())
    }

    #[test]
    fn literal_macro_embeds_hash_every_call_and_reject_unknown_arguments() -> crate::Result<()> {
        let (scratch, repo) = fixture()?;
        let environment = BTreeMap::new();
        let fingerprint = || fingerprint_with(&repo, &scratch, "test", &environment);
        let source = r#"
            macro_rules! image {
                ($name:literal) => {
                    include_bytes!(concat!("../docs/", $name, ".png")).as_slice()
                };
            }
            const A: &[u8] = image!("one");
            const B: &[u8] = image!("two");
        "#;
        let main = repo.join("src/main.rs");
        fs::write(&main, source).map_err(|error| error.to_string())?;
        fs::create_dir(repo.join("docs")).map_err(|error| error.to_string())?;
        let paths = ["one", "two"].map(|name| repo.join(format!("docs/{name}.png")));
        for path in &paths {
            fs::write(path, "first").map_err(|error| error.to_string())?;
        }
        for path in &paths {
            let before = fingerprint()?.ok_or("Literal macro input was not resolved")?;
            fs::write(path, "other").map_err(|error| error.to_string())?;
            let after = fingerprint()?.ok_or("Literal macro input was lost")?;
            assert_ne!(before, after);
        }
        for unknown in ["variable", "unknown!()", r#""../../outside""#] {
            fs::write(&main, source.replace(r#""two""#, unknown))
                .map_err(|error| error.to_string())?;
            assert!(fingerprint()?.is_none());
        }
        fs::remove_dir_all(scratch).map_err(|error| error.to_string())
    }

    #[test]
    fn checked_in_repository_embeds_have_complete_content_identities() -> crate::Result<()> {
        let repository = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .ok_or("Missing workspace root.")?;
        let mut files = BTreeSet::new();
        enumerate(repository, repository, &mut files)?;
        assert!(embedded_inputs(repository, &mut files)?);
        for image in [
            "queue-cards",
            "weekly-bars",
            "sensor-map",
            "alert-trays",
            "route-lengths",
            "transfer-map",
        ] {
            assert!(
                files.contains(
                    &repository.join(format!("docs/fixtures/zwz2/normalized/{image}.png"))
                )
            );
        }
        Ok(())
    }

    #[test]
    fn receipts_reject_missing_malformed_changed_and_redirected_outputs() -> crate::Result<()> {
        let (scratch, _) = fixture()?;
        let executable = scratch.join("fixture.exe");
        let mut bytes = vec![0; 512];
        bytes[..2].copy_from_slice(b"MZ");
        bytes[60..64].copy_from_slice(&128_u32.to_le_bytes());
        bytes[128..134].copy_from_slice(&[b'P', b'E', 0, 0, 0x64, 0xaa]);
        fs::write(&executable, bytes).map_err(|error| error.to_string())?;
        let receipt = scratch.join("build.json");
        let outputs = BTreeMap::from([("fixture".into(), executable.clone())]);
        assert!(!matches(&receipt, "variant", "fingerprint", &outputs));
        write_receipt(&receipt, "variant".into(), "fingerprint".into(), &outputs)?;
        assert!(matches(&receipt, "variant", "fingerprint", &outputs));
        assert!(!matches(
            &receipt,
            "another variant",
            "fingerprint",
            &outputs
        ));
        assert!(!matches(&receipt, "variant", "other", &outputs));
        fs::write(&executable, "changed output").map_err(|error| error.to_string())?;
        assert!(!matches(&receipt, "variant", "fingerprint", &outputs));
        fs::write(&receipt, "{").map_err(|error| error.to_string())?;
        assert!(!matches(&receipt, "variant", "fingerprint", &outputs));
        Ok(())
    }

    #[test]
    fn chat_and_speech_fingerprints_ignore_unrelated_package_sources_but_track_manifests()
    -> crate::Result<()> {
        let (scratch, repo) = fixture()?;
        for dir in [
            "src/chat-ui/src",
            "src/broker/src",
            "src/markdown/src",
            "src/audio/src",
            "src/speech-asr/src",
            "src/speech-tts/src",
            "src/speech-service/src",
            "tools/bonsai/src",
            "tools/ci/src",
        ] {
            fs::create_dir_all(repo.join(dir)).map_err(|error| error.to_string())?;
        }
        for (path, content) in [
            (
                "src/chat-ui/Cargo.toml",
                "[package]\nname = 'bonsai-chat'\n",
            ),
            ("src/chat-ui/src/main.rs", "fn main() {}"),
            (
                "src/broker/Cargo.toml",
                "[package]\nname = 'bonsai-broker'\n",
            ),
            ("src/broker/src/lib.rs", "pub fn broker() {}"),
            ("src/markdown/src/lib.rs", "pub fn md() {}"),
            ("src/audio/src/lib.rs", "pub fn audio() {}"),
            (
                "src/speech-asr/Cargo.toml",
                "[package]\nname = 'bonsai-speech-asr'\n",
            ),
            ("src/speech-asr/src/lib.rs", "pub fn asr() {}"),
            (
                "src/speech-tts/Cargo.toml",
                "[package]\nname = 'bonsai-speech-tts'\n",
            ),
            ("src/speech-tts/src/lib.rs", "pub fn tts() {}"),
            ("src/speech-service/src/lib.rs", "pub fn service() {}"),
            ("tools/bonsai/src/lib.rs", "pub fn tools() {}"),
            ("tools/ci/src/lib.rs", "pub fn ci() {}"),
        ] {
            fs::write(repo.join(path), content).map_err(|error| error.to_string())?;
        }

        let env = BTreeMap::new();
        let chat_id = "crt-static-v1\nchat\nnightly-2026-12-25-aarch64-pc-windows-msvc\naarch64-pc-windows-msvc\nbonsai-broker\nbonsai-chat";
        let speech_id = "crt-static-v1\n{\"Engine\":\"rust-qwen-tts-v1\"}\nnightly-2026-12-25-aarch64-pc-windows-msvc\naarch64-pc-windows-msvc\nbonsai-speech-asr\nbonsai-speech-tts";
        assert_eq!(BuildScope::from_identity(chat_id), BuildScope::Chat);
        assert_eq!(BuildScope::from_identity(speech_id), BuildScope::Speech);
        assert_eq!(BuildScope::from_identity("test"), BuildScope::All);

        let chat_before = fingerprint_with(&repo, &scratch, chat_id, &env)?;
        let speech_before = fingerprint_with(&repo, &scratch, speech_id, &env)?;
        assert!(chat_before.is_some() && speech_before.is_some());

        // Speech or tool source edits must not invalidate pre-window chat builds.
        for unrelated in [
            "src/speech-asr/src/lib.rs",
            "src/speech-tts/src/lib.rs",
            "src/speech-service/src/lib.rs",
            "tools/bonsai/src/lib.rs",
            "tools/ci/src/lib.rs",
        ] {
            fs::write(repo.join(unrelated), "modified unrelated source")
                .map_err(|error| error.to_string())?;
        }
        assert_eq!(
            chat_before,
            fingerprint_with(&repo, &scratch, chat_id, &env)?
        );
        let speech_after_asr_edit = fingerprint_with(&repo, &scratch, speech_id, &env)?;
        assert_ne!(speech_before, speech_after_asr_edit);

        // Chat/broker/markdown source edits must not invalidate speech builds.
        for chat_only in [
            "src/chat-ui/src/main.rs",
            "src/broker/src/lib.rs",
            "src/markdown/src/lib.rs",
        ] {
            fs::write(repo.join(chat_only), "modified chat source")
                .map_err(|error| error.to_string())?;
        }
        assert_eq!(
            speech_after_asr_edit,
            fingerprint_with(&repo, &scratch, speech_id, &env)?
        );
        let chat_after_ui_edit = fingerprint_with(&repo, &scratch, chat_id, &env)?;
        assert_ne!(chat_before, chat_after_ui_edit);

        // Shared crate edits (e.g. src/audio) invalidate both.
        fs::write(repo.join("src/audio/src/lib.rs"), "modified shared audio")
            .map_err(|error| error.to_string())?;
        assert_ne!(
            chat_after_ui_edit,
            fingerprint_with(&repo, &scratch, chat_id, &env)?
        );
        assert_ne!(
            speech_after_asr_edit,
            fingerprint_with(&repo, &scratch, speech_id, &env)?
        );

        // External path dependency in any workspace Cargo.toml still disables reuse.
        fs::write(
            repo.join("src/speech-asr/Cargo.toml"),
            "[package]\nname = 'bonsai-speech-asr'\n[dependencies]\noutside = { path = '../../../outside' }\n",
        )
        .map_err(|error| error.to_string())?;
        assert!(fingerprint_with(&repo, &scratch, chat_id, &env)?.is_none());
        fs::remove_dir_all(&scratch).map_err(|error| error.to_string())
    }
}
