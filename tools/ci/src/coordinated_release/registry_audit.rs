//! Check reciprocal Git pins and the current crates.io sparse index.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use serde::Deserialize;

use crate::Result;
use crate::impact::workspace::is_lower_hex;

const CRATES_IO_SOURCE: &str = "registry+https://github.com/rust-lang/crates.io-index";
const CRATES_IO_SPARSE: &str = "sparse+https://index.crates.io/";
const MAX_LOCKS: usize = 8;
const MAX_LOCK_BYTES: usize = 8 * 1024 * 1024;
const MAX_PACKAGES: usize = 4_096;
const MAX_CRATES: usize = 2_048;
const WORKERS: usize = 8;
const AUDIT_ALLOWANCE: Duration = Duration::from_secs(120);
const REQUEST_ALLOWANCE: Duration = Duration::from_secs(12);
const MAX_INDEX_BYTES: usize = 8 * 1024 * 1024;

#[derive(Clone, Copy)]
pub(super) enum GitPins<'a> {
    None,
    Prism(&'a str),
    // An already published Prism lock carries its own historical Runner revision.
    Runner(Option<&'a str>),
}

pub(super) type ReleaseLock<'a> = (&'a str, &'a str, GitPins<'a>);

impl GitPins<'_> {
    fn accepts(self, name: &str, source: &str) -> bool {
        let (repo, packages, expected) = match self {
            Self::None => return false,
            Self::Prism(rev) => (
                super::PRISM,
                super::manifests::RUNNER_PRISM_CRATES.as_slice(),
                Some(rev),
            ),
            Self::Runner(rev) => (
                super::RUNNER,
                super::manifests::PRISM_WINDOWS_CRATES.as_slice(),
                rev,
            ),
        };
        let Some((url, rev)) = source.split_once("?rev=") else {
            return false;
        };
        let Some((rev, commit)) = rev.split_once('#') else {
            return false;
        };
        packages.contains(&name)
            && url.strip_prefix("git+https://github.com/") == Some(repo)
            && is_lower_hex(rev, 40)
            && rev == commit
            && expected.is_none_or(|pin| rev == pin)
    }
}

#[derive(Deserialize)]
struct Lockfile {
    version: u32,
    #[serde(rename = "package")]
    packages: Vec<LockedPackage>,
}

#[derive(Deserialize)]
struct LockedPackage {
    name: String,
    version: String,
    source: Option<String>,
    checksum: Option<String>,
}

struct CrateRequest<'a> {
    name: String,
    versions: BTreeMap<String, LockedVersion<'a>>,
}

struct LockedVersion<'a> {
    checksum: String,
    locks: BTreeSet<&'a str>,
}

#[derive(Deserialize)]
struct IndexRecord<'a> {
    name: &'a str,
    vers: &'a str,
    cksum: &'a str,
    yanked: bool,
}

fn labels<'a>(names: impl IntoIterator<Item = &'a str>) -> String {
    names.into_iter().collect::<Vec<_>>().join(", ")
}

fn valid_name(name: &str) -> bool {
    (1..=64).contains(&name.len())
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
}

fn valid_version(version: &str) -> bool {
    version.len() <= 128
        && version.as_bytes().first().is_some_and(u8::is_ascii_digit)
        && version
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'+' | b'-'))
}

fn collect_crates<'a>(locks: &[ReleaseLock<'a>]) -> Result<BTreeMap<String, CrateRequest<'a>>> {
    if !(1..=MAX_LOCKS).contains(&locks.len()) {
        return Err(
            "Release registry audit requires one to eight labeled Cargo.lock files.".into(),
        );
    }
    let mut crates = BTreeMap::<String, CrateRequest<'a>>::new();
    let mut seen_labels = BTreeSet::new();
    for &(label, lock, pins) in locks {
        if label.is_empty() || !seen_labels.insert(label) || lock.len() > MAX_LOCK_BYTES {
            return Err(format!("{label}: invalid Cargo.lock label or byte length."));
        }
        let document: Lockfile = toml::from_str(lock)
            .map_err(|error| format!("{label}: invalid Cargo.lock: {}", error.message()))?;
        if !matches!(document.version, 3 | 4)
            || !(1..=MAX_PACKAGES).contains(&document.packages.len())
        {
            return Err(format!(
                "{label}: unsupported Cargo.lock version or package count."
            ));
        }
        let mut git_source = None;
        for package in document.packages {
            let source = package.source.as_deref();
            let name = package.name;
            let version = package.version;
            match source {
                Some(CRATES_IO_SOURCE | CRATES_IO_SPARSE) => {}
                None if package.checksum.is_none() => continue,
                Some(url) if package.checksum.is_none() && pins.accepts(&name, url) => {
                    // Both sides pin one revision for all packages from their peer.
                    if git_source.is_some() && git_source != package.source {
                        return Err(format!("{label}: inconsistent Git revisions for {name}."));
                    }
                    git_source = package.source;
                    continue;
                }
                _ => {
                    return Err(format!(
                        "{label}: {name} {version} has an unsupported source or Git pin."
                    ));
                }
            }
            let checksum = package
                .checksum
                .filter(|value| is_lower_hex(value, 64))
                .ok_or_else(|| {
                    format!("{label}: {name} {version} lacks a canonical registry checksum.")
                })?;
            if !valid_name(&name) || !valid_version(&version) {
                return Err(format!(
                    "{label}: invalid crates.io package name or version."
                ));
            }
            // Borrow existing lowercase entries directly and allocate a folded
            // key only when the first crate entry arrives.
            let request = if let Some(request) = crates.get_mut(&name) {
                request
            } else {
                crates
                    .entry(name.to_ascii_lowercase())
                    .or_insert_with(|| CrateRequest {
                        name: name.clone(),
                        versions: BTreeMap::new(),
                    })
            };
            if name != request.name {
                return Err(format!(
                    "{label}: {name} conflicts with the crates.io name {}.",
                    request.name
                ));
            }
            if let Some(entry) = request.versions.get_mut(&version) {
                if entry.checksum != checksum {
                    return Err(format!(
                        "{label}: {name} {version} has a different checksum in {}.",
                        labels(entry.locks.iter().copied())
                    ));
                }
                if !entry.locks.insert(label) {
                    return Err(format!(
                        "{label}: duplicate registry lock entry for {name} {version}."
                    ));
                }
            } else {
                request.versions.insert(
                    version,
                    LockedVersion {
                        checksum,
                        locks: BTreeSet::from([label]),
                    },
                );
            }
        }
        if crates.len() > MAX_CRATES {
            return Err(format!(
                "{label}: release registry audit exceeds {MAX_CRATES} distinct crates."
            ));
        }
    }
    Ok(crates)
}

fn sparse_path(name: &str) -> String {
    match name.len() {
        1 => format!("1/{name}"),
        2 => format!("2/{name}"),
        3 => format!("3/{}/{name}", &name[..1]),
        _ => format!("{}/{}/{name}", &name[..2], &name[2..4]),
    }
}

fn crate_labels(request: &CrateRequest<'_>) -> String {
    labels(
        request
            .versions
            .values()
            .flat_map(|entry| entry.locks.iter().copied())
            .collect::<BTreeSet<_>>(),
    )
}

fn verify_records(request: &CrateRequest<'_>, index: &str) -> Result<()> {
    let mut matched = BTreeSet::new();
    for (offset, line) in index.lines().enumerate() {
        let record: IndexRecord<'_> = serde_json::from_str(line).map_err(|error| {
            format!(
                "{}: invalid crates.io {} index record {}: {error}",
                crate_labels(request),
                request.name,
                offset + 1,
            )
        })?;
        if record.name != request.name {
            return Err(format!(
                "{}: crates.io index contains a foreign entry for {}.",
                crate_labels(request),
                request.name
            ));
        }
        let Some(expected) = request.versions.get(record.vers) else {
            continue;
        };
        if !matched.insert(record.vers) || record.cksum != expected.checksum {
            return Err(format!(
                "{}: crates.io {} {} index identity differs from its lock or is duplicated.",
                labels(expected.locks.iter().copied()),
                request.name,
                record.vers
            ));
        }
        if record.yanked {
            return Err(format!(
                "{}: crates.io {} {} is yanked.",
                labels(expected.locks.iter().copied()),
                request.name,
                record.vers
            ));
        }
    }
    if let Some((version, expected)) = request
        .versions
        .iter()
        .find(|(version, _)| !matched.contains(version.as_str()))
    {
        return Err(format!(
            "{}: crates.io {} {version} is absent from the index.",
            labels(expected.locks.iter().copied()),
            request.name
        ));
    }
    Ok(())
}

fn verify_crate(
    name: &str,
    request: &CrateRequest<'_>,
    fetch: &(impl Fn(&str, Duration) -> Result<String> + ?Sized),
    deadline: Instant,
) -> Result<()> {
    let timeout = deadline
        .saturating_duration_since(Instant::now())
        .min(REQUEST_ALLOWANCE);
    if timeout.is_zero() {
        return Err(format!(
            "{}: crates.io {} registry audit reached its deadline.",
            crate_labels(request),
            request.name
        ));
    }
    let index = fetch(&sparse_path(name), timeout).map_err(|error| {
        format!(
            "{}: crates.io {} index unavailable: {error}.",
            crate_labels(request),
            request.name
        )
    })?;
    if index.len() > MAX_INDEX_BYTES {
        return Err(format!(
            "{}: crates.io {} index exceeded its byte bound.",
            crate_labels(request),
            request.name
        ));
    }
    verify_records(request, &index)
}

fn verify_with(
    locks: &[ReleaseLock<'_>],
    fetch: impl Fn(&str, Duration) -> Result<String> + Sync,
) -> Result<()> {
    let crates: Vec<_> = collect_crates(locks)?.into_iter().collect();
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let deadline = Instant::now() + AUDIT_ALLOWANCE;
    thread::scope(|scope| {
        let workers: Vec<_> = (0..crates.len().min(WORKERS))
            .map(|_| {
                scope.spawn(|| {
                    while !failed.load(Ordering::Relaxed) {
                        let Some((name, request)) =
                            crates.get(next.fetch_add(1, Ordering::Relaxed))
                        else {
                            break;
                        };
                        if let Err(error) = verify_crate(name, request, &fetch, deadline) {
                            failed.store(true, Ordering::Relaxed);
                            return Err(error);
                        }
                    }
                    Ok(())
                })
            })
            .collect();
        let mut result = Ok(());
        for worker in workers {
            let verdict = worker.join().unwrap_or_else(|_| {
                Err("Release registry audit worker stopped unexpectedly.".into())
            });
            result = result.and(verdict);
        }
        result
    })
}

pub(super) fn sparse_index_versions(name: &str, index: &str) -> Result<Vec<(String, bool)>> {
    let mut versions = Vec::new();
    for (offset, line) in index.lines().enumerate() {
        let record: IndexRecord<'_> = serde_json::from_str(line).map_err(|error| {
            format!(
                "invalid crates.io {name} index record {}: {error}",
                offset + 1,
            )
        })?;
        if record.name != name {
            return Err(format!(
                "crates.io index contains a foreign entry for {name}."
            ));
        }
        versions.push((record.vers.to_owned(), record.yanked));
    }
    Ok(versions)
}

#[cfg(feature = "github-api")]
fn sparse_agent() -> ureq::Agent {
    let config = ureq::Agent::config_builder()
        .https_only(true)
        .max_redirects(0)
        .max_response_header_size(64 * 1024)
        .max_idle_connections_per_host(WORKERS);
    #[cfg(windows)]
    let config = config.tls_config(
        ureq::tls::TlsConfig::builder()
            .provider(ureq::tls::TlsProvider::NativeTls)
            .root_certs(ureq::tls::RootCerts::PlatformVerifier)
            .build(),
    );
    ureq::Agent::new_with_config(config.build())
}

#[cfg(feature = "github-api")]
fn fetch_index_path(agent: &ureq::Agent, path: &str, timeout: Duration) -> Result<String> {
    let limit = u64::try_from(MAX_INDEX_BYTES).map_err(|error| error.to_string())?;
    let mut response = agent
        .get(format!("https://index.crates.io/{path}"))
        .config()
        .timeout_global(Some(timeout))
        .build()
        .header("Cache-Control", "no-cache")
        .call()
        .map_err(|error| super::super::sanitize_github_error(&error))?;
    if response.status().as_u16() != 200 {
        return Err(format!("HTTP status {}", response.status().as_u16()));
    }
    let bytes = response
        .body_mut()
        .with_config()
        .limit(limit)
        .read_to_vec()
        .map_err(|error| super::super::sanitize_github_error(&error))?;
    String::from_utf8(bytes).map_err(|_| "index response was not UTF-8".into())
}

pub(super) fn fetch_sparse_index(name: &str, timeout: Duration) -> Result<String> {
    if !valid_name(name) {
        return Err(format!("Invalid crates.io package name: {name}"));
    }
    #[cfg(feature = "github-api")]
    {
        let agent = sparse_agent();
        let path = sparse_path(&name.to_ascii_lowercase());
        fetch_index_path(&agent, &path, timeout)
    }
    #[cfg(not(feature = "github-api"))]
    {
        let _ = timeout;
        Err("crates.io sparse index lookup requires the github-api build feature".into())
    }
}

/// Verify exact locked checksums and current yank flags without a stale local index.
pub(super) fn verify(locks: &[ReleaseLock<'_>]) -> Result<()> {
    #[cfg(feature = "github-api")]
    {
        let agent = sparse_agent();
        verify_with(locks, |path, timeout| {
            fetch_index_path(&agent, path, timeout)
        })
    }
    #[cfg(not(feature = "github-api"))]
    verify_with(locks, |_, _| {
        Err("release registry audit requires the github-api build feature".into())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lock(name: &str, version: &str, source: &str, checksum: &str) -> String {
        format!(
            "version = 4\n[[package]]\nname = '{name}'\nversion = '{version}'\nsource = '{source}'\nchecksum = '{checksum}'\n"
        )
    }

    fn record(name: &str, version: &str, checksum: &str, yanked: bool) -> String {
        serde_json::json!({"name": name, "vers": version, "cksum": checksum, "yanked": yanked})
            .to_string()
    }

    #[test]
    fn github_published_archives_match_the_reviewed_pins() -> Result<()> {
        // Independent of the locks. Recheck the crates.io publisher and the
        // workflow at its commit per docs/dependency-audit.md before updating.
        let reviewed = [
            (
                "const-hex",
                "1.20.0",
                "dec64a10a1f3012c9950a1759c99e09444a61087441a9b1ced0039c21365f859",
            ),
            (
                "flate2",
                "1.1.11",
                "626d4928326b646e70f65ed36fc7cf9f206bdb68a0019ee7c6b4709da4e084c4",
            ),
            (
                "serde-saphyr",
                "3.1.0",
                "5587fbafefea75483aab6909a20bb990d235b20b98e9d021e41c761cc9b38d02",
            ),
            (
                "sha2",
                "0.11.3",
                "820083d430c52864bf834423fc988cbcf61685d6f9d22a765a64e3f6cfe3521c",
            ),
            (
                "tar",
                "0.4.47",
                "371538b942cd836601a670383ddda29bd103594ebfeec5b0aa66e3de8365287c",
            ),
            (
                "zeroize",
                "1.9.2",
                "85ccff8a4805aba1eaa4cd4afcd49f7557dd2cf5fd79ffc37f8959466effc5aa",
            ),
            (
                "zip",
                "9.10.1",
                "2818a6b0a5ec71ca380f55ac6af397b26bfdb8e3764115e2e628245e096a6611",
            ),
        ];
        let root = crate::command::test_workspace_root();
        let mut seen = BTreeSet::new();
        for path in [
            "Cargo.lock",
            "tools/hexagon/sdk-reader/Cargo.lock",
            "tools/native-reference/zwz2-tokenizer/Cargo.lock",
        ] {
            let text = super::super::read_input(&root, path)?;
            let lock: Lockfile = toml::from_str(&text).map_err(|error| error.to_string())?;
            for package in lock.packages {
                let name = package.name.as_str();
                if !reviewed
                    .iter()
                    .any(|&(crate_name, _, _)| crate_name == name)
                {
                    continue;
                }
                let identity = (
                    name,
                    package.version.as_str(),
                    package.checksum.as_deref().unwrap_or_default(),
                );
                if !matches!(
                    package.source.as_deref(),
                    Some(CRATES_IO_SOURCE | CRATES_IO_SPARSE)
                ) || !reviewed.contains(&identity)
                {
                    return Err(format!(
                        "{path}: review the GitHub Trusted Publishing record for {name} {} per docs/dependency-audit.md",
                        package.version
                    ));
                }
                seen.insert(package.name);
            }
        }
        for (name, _, _) in reviewed {
            assert!(
                seen.contains(name),
                "Retire the unused publisher review for {name}."
            );
        }
        Ok(())
    }

    #[test]
    fn shared_crate_versions_use_one_canonical_index_request() -> Result<()> {
        let checksum = "a".repeat(64);
        let first = lock("Example", "1.0.0", CRATES_IO_SOURCE, &checksum);
        let second = lock("Example", "2.0.0-rc.1", CRATES_IO_SPARSE, &checksum);
        let calls = AtomicUsize::new(0);
        verify_with(
            &[
                ("Runner", &first, GitPins::None),
                ("Prism", &first, GitPins::None),
                ("SDK", &second, GitPins::None),
            ],
            |path, timeout| {
                assert_eq!(path, "ex/am/example");
                assert!(!timeout.is_zero() && timeout <= REQUEST_ALLOWANCE);
                let _ = calls.fetch_add(1, Ordering::Relaxed);
                Ok([
                    record("Example", "0.1.0", &checksum, true),
                    record("Example", "1.0.0", &checksum, false),
                    record("Example", "2.0.0-rc.1", &checksum, false),
                ]
                .join("\n"))
            },
        )?;
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(sparse_path("a"), "1/a");
        assert_eq!(sparse_path("ab"), "2/ab");
        assert_eq!(sparse_path("abc"), "3/a/abc");
        Ok(())
    }

    #[test]
    fn locked_yank_missing_and_wrong_checksum_are_named() {
        let checksum = "a".repeat(64);
        let locked = lock("example", "1.0.0", CRATES_IO_SOURCE, &checksum);
        let valid = record("example", "1.0.0", &checksum, false);
        for (index, reason) in [
            (record("example", "1.0.0", &checksum, true), "is yanked"),
            (record("example", "2.0.0", &checksum, false), "is absent"),
            (
                record("example", "1.0.0", &"b".repeat(64), false),
                "identity differs",
            ),
            (format!("{valid}\n{valid}"), "is duplicated"),
            (
                format!(r#"{{"name":"example","vers":"1.0.0","cksum":"{checksum}"}}"#),
                "invalid crates.io",
            ),
        ] {
            let result = verify_with(&[("Runner Cargo.lock", &locked, GitPins::None)], |_, _| {
                Ok(index.clone())
            });
            assert!(
                result.is_err_and(|error| error.contains("Runner Cargo.lock")
                    && error.contains("example")
                    && error.contains(reason))
            );
        }
    }

    #[test]
    fn only_matching_reciprocal_git_pins_bypass_registry_lookups() -> Result<()> {
        let rev = "a".repeat(40);
        let other = "b".repeat(40);
        let source = |repository, revision| {
            format!("git+https://github.com/{repository}?rev={revision}#{revision}")
        };
        let entry = |name, url| {
            format!("[[package]]\nname = '{name}'\nversion = '0.1.0'\nsource = '{url}'\n")
        };
        let prism = source(super::super::PRISM, &rev);
        let runner = source(super::super::RUNNER, &rev);
        let helper = entry("bonsai-gguf", &prism);
        let process = entry("bonsai-windows-process", &runner);
        let check = |packages: &str, pins| {
            let lock = format!("version = 4\n{packages}");
            verify_with(&[("Test", &lock, pins)], |_, _| {
                Err("unexpected request".into())
            })
        };
        check(&helper, GitPins::Prism(&rev))?;
        check(&process, GitPins::Runner(Some(&rev)))?;
        check(&process, GitPins::Runner(None))?;
        assert!(check(&helper, GitPins::None).is_err());
        assert!(check(&helper, GitPins::Runner(None)).is_err());
        assert!(check(&process, GitPins::Runner(Some(&other))).is_err());
        for invalid in [
            helper.replace("bonsai-gguf", "foreign"),
            helper.replace("github.com/", "github.com.example/"),
            helper.replace("?rev=", "?branch="),
            helper.replace(&rev, "abc123"),
            helper.replace(&rev, &other),
            helper.replace(&format!("#{rev}"), &format!("#{other}")),
            format!("{helper}checksum = '{}'\n", "a".repeat(64)),
        ] {
            assert!(
                check(&invalid, GitPins::Prism(&rev))
                    .is_err_and(|error| error.contains("unsupported source"))
            );
        }
        let credentials = entry(
            "bonsai-windows-credentials",
            &source(super::super::RUNNER, &other),
        );
        assert!(
            check(&format!("{process}{credentials}"), GitPins::Runner(None))
                .is_err_and(|error| error.contains("inconsistent Git revisions"))
        );
        Ok(())
    }

    #[test]
    fn rejects_invalid_locks_before_any_network_work() {
        let first = lock("example", "1.0.0", CRATES_IO_SOURCE, &"a".repeat(64));
        let changed = lock("example", "1.0.0", CRATES_IO_SOURCE, &"b".repeat(64));
        assert!(
            verify_with(
                &[
                    ("Runner", &first, GitPins::None),
                    ("Prism", &changed, GitPins::None)
                ],
                |_, _| { Err("unexpected request".into()) }
            )
            .is_err_and(
                |error| error.contains("Prism: example 1.0.0 has a different checksum in Runner")
            )
        );

        let foreign = lock(
            "example",
            "1.0.0",
            "registry+https://example.invalid/index",
            &"a".repeat(64),
        );
        let path_like = lock("../unsafe", "1.0.0", CRATES_IO_SOURCE, &"a".repeat(64));
        for invalid in [&foreign, &path_like] {
            assert!(
                verify_with(&[("SDK", invalid, GitPins::None)], |_, _| Err(
                    "unexpected request".into()
                ))
                .is_err_and(
                    |error| error.starts_with("SDK:") && !error.contains("unexpected request")
                )
            );
        }
    }
}
