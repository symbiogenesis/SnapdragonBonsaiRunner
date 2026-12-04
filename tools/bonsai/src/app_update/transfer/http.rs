//! Conditional public metadata requests with bounded gzip decoding and storage.

use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::Read as _,
    path::Path,
    sync::{Mutex, MutexGuard, TryLockError},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};

use crate::https_transfer::{FailureKind, Response, TransportResult};

use super::super::policy::Asset;
use super::{MAX_METADATA, external};

const MAX_HEADERS: u64 = 64 * 1024;
const API_VERSION: &str = "2022-11-28";
const CACHE_LOCK_WAIT: Duration = Duration::from_secs(5);
static HTTP_CACHE_MUTEX: Mutex<()> = Mutex::new(());

struct CacheLock {
    // Drop the OS file lock before releasing the in-process mutex so the next
    // local waiter does not observe the closing handle still held.
    _file: File,
    _in_process: MutexGuard<'static, ()>,
}

fn acquire_cache_lock_with_wait(root: &Path, wait: Duration) -> crate::Result<CacheLock> {
    let deadline = Instant::now() + wait;
    let in_process = loop {
        crate::startup_cancel::checkpoint()?;
        match HTTP_CACHE_MUTEX.try_lock() {
            Ok(guard) => break guard,
            Err(TryLockError::Poisoned(error)) => break error.into_inner(),
            Err(TryLockError::WouldBlock) => {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Err("Another worker is preparing the update metadata cache.".into());
                }
                thread::sleep(remaining.min(Duration::from_millis(10)));
            }
        }
    };
    let file = crate::startup_cache::lock_file_waiting(
        &root.join("cache.lock"),
        deadline.saturating_duration_since(Instant::now()),
    )?;
    Ok(CacheLock {
        _file: file,
        _in_process: in_process,
    })
}

fn acquire_cache_lock(root: &Path) -> crate::Result<CacheLock> {
    acquire_cache_lock_with_wait(root, CACHE_LOCK_WAIT)
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Cached {
    url: String,
    sha256: String,
    etag: Option<String>,
    modified: Option<String>,
}

#[derive(Default, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Cooldown {
    until: u64,
    failures: u32,
    #[serde(default)]
    offline: bool,
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn header_value(value: &str) -> bool {
    !value.is_empty() && value.len() <= 1024 && value.bytes().all(|byte| (32..127).contains(&byte))
}

fn slot(url: &str) -> crate::Result<&'static str> {
    let api = format!("https://api.github.com/repos/{}/", super::super::REPOSITORY);
    for (page, slot) in [(1, "releases-1"), (2, "releases-2"), (3, "releases-3")] {
        if url == format!("{api}releases?per_page=100&page={page}") {
            return Ok(slot);
        }
    }
    if let Some(version) = url.strip_prefix(&format!("{api}commits/v")) {
        super::super::policy::Version::parse(version)?;
        return Ok("source");
    }
    let prefix = format!(
        "https://github.com/{}/releases/download/v",
        super::super::REPOSITORY
    );
    if let Some((version, name)) = url
        .strip_prefix(&prefix)
        .and_then(|tail| tail.split_once('/'))
    {
        super::super::policy::Version::parse(version)?;
        return match name {
            "release-manifest.json" => Ok("manifest"),
            "SHA256SUMS.txt" => Ok("checksums"),
            _ => Err("Unsupported update metadata asset URL.".into()),
        };
    }
    Err("Unsupported update metadata URL.".into())
}

fn cached(root: &Path, slot: &str, url: &str) -> Option<(Cached, Vec<u8>)> {
    let descriptor = super::read_bounded(&root.join(format!("{slot}.json")), MAX_HEADERS).ok()?;
    let entry: Cached = serde_json::from_slice(&descriptor).ok()?;
    if entry.url != url
        || !crate::identity::is_lower_hex(&entry.sha256, 64)
        || entry
            .etag
            .as_deref()
            .is_some_and(|value| !header_value(value))
        || entry
            .modified
            .as_deref()
            .is_some_and(|value| !header_value(value))
    {
        return None;
    }
    let body = super::read_bounded(&root.join(format!("{slot}.body")), MAX_METADATA).ok()?;
    (crate::identity::sha256(&body) == entry.sha256).then_some((entry, body))
}

fn discovery_cache(
    root: &Path,
    slot: &str,
    url: &str,
    conditional: bool,
    asset: Option<&Asset>,
) -> Option<(Cached, Vec<u8>)> {
    conditional
        .then(|| cached(root, slot, url))
        .flatten()
        .filter(|(entry, body)| asset.is_none_or(|asset| matches_asset(asset, body, &entry.sha256)))
}

fn matches_asset(asset: &Asset, body: &[u8], sha256: &str) -> bool {
    u64::try_from(body.len()).ok() == Some(asset.bytes) && sha256 == asset.sha256
}

fn store_response(
    root: &Path,
    slot: &str,
    url: &str,
    response: &Response,
    body: &[u8],
    asset: Option<&Asset>,
) -> crate::Result<()> {
    let sha256 = crate::identity::sha256(body);
    if asset.is_some_and(|asset| !matches_asset(asset, body, &sha256)) {
        return Err("Release metadata differs from GitHub's published asset digest.".into());
    }
    let descriptor = Cached {
        url: url.into(),
        sha256,
        etag: response
            .headers
            .get("etag")
            .filter(|value| header_value(value))
            .cloned(),
        modified: response
            .headers
            .get("last-modified")
            .filter(|value| header_value(value))
            .cloned(),
    };
    super::write_current(&root.join(format!("{slot}.body")), body)?;
    super::write_current(
        &root.join(format!("{slot}.json")),
        &serde_json::to_vec(&descriptor).map_err(|error| error.to_string())?,
    )
}

fn content_encoding(headers: &BTreeMap<String, String>) -> crate::Result<Option<&str>> {
    let mut found = None;
    for (name, value) in headers {
        if name.eq_ignore_ascii_case("content-encoding") {
            if found.is_some() {
                return Err("Ambiguous update metadata content encoding.".into());
            }
            found = Some(value.as_str());
        }
    }
    Ok(found)
}

fn decoded(bytes: &[u8], encoding: Option<&str>) -> crate::Result<Vec<u8>> {
    if u64::try_from(bytes.len()).map_err(|error| error.to_string())? > MAX_METADATA {
        return Err("Update metadata exceeds its byte limit.".into());
    }
    let encoding = encoding.map(str::trim).unwrap_or("identity");
    if encoding.eq_ignore_ascii_case("identity") {
        Ok(bytes.to_vec())
    } else if encoding.eq_ignore_ascii_case("gzip") {
        let mut decoder = flate2::bufread::GzDecoder::new(bytes);
        let mut body = Vec::new();
        decoder
            .by_ref()
            .take(MAX_METADATA + 1)
            .read_to_end(&mut body)
            .map_err(|error| error.to_string())?;
        if u64::try_from(body.len()).map_err(|error| error.to_string())? > MAX_METADATA {
            return Err("Expanded update metadata exceeds its byte limit.".into());
        }
        if !decoder.into_inner().is_empty() {
            return Err("Update metadata gzip stream has unexpected trailing bytes.".into());
        }
        Ok(body)
    } else {
        Err("Unsupported update metadata content encoding.".into())
    }
}

const MAX_COOLDOWN_SECONDS: u64 = 86_400;

fn server_cooldown_until(headers: &BTreeMap<String, String>, now: u64) -> u64 {
    let retry = headers.get("retry-after").and_then(|value| {
        let value = value.trim();
        value
            .parse::<u64>()
            .ok()
            .map(|seconds| now.saturating_add(seconds))
            .or_else(|| crate::https_transfer::parse_http_date(value))
    });
    let reset = (headers.get("x-ratelimit-remaining").map(String::as_str) == Some("0"))
        .then(|| {
            headers
                .get("x-ratelimit-reset")
                .and_then(|value| value.parse::<u64>().ok())
        })
        .flatten();
    retry.unwrap_or(0).max(reset.unwrap_or(0))
}

fn cooldown_delay(headers: &BTreeMap<String, String>, now: u64, failures: u32) -> u64 {
    // No immediate retries. Repeated failures grow from 15 minutes to six hours,
    // and server-supplied horizons remain capped to 24 hours.
    let default = now.saturating_add(900_u64.saturating_mul(1_u64 << failures.min(5)).min(21_600));
    default
        .max(server_cooldown_until(headers, now))
        .min(now.saturating_add(MAX_COOLDOWN_SECONDS))
}

fn load_cooldown(root: &Path) -> Cooldown {
    super::read_bounded(&root.join("cooldown.json"), MAX_HEADERS)
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or_default()
}

fn store_cooldown(root: &Path, cooldown: &Cooldown) -> crate::Result<()> {
    super::write_current(
        &root.join("cooldown.json"),
        &serde_json::to_vec(cooldown).map_err(|error| error.to_string())?,
    )
}

fn request_headers(cached: Option<&Cached>) -> Vec<(String, String)> {
    let mut headers = vec![
        ("Accept".into(), "application/vnd.github+json".into()),
        ("X-GitHub-Api-Version".into(), API_VERSION.into()),
        (
            "User-Agent".into(),
            format!("SnapdragonBonsaiRunner/{}", env!("CARGO_PKG_VERSION")),
        ),
        // The shared client disables automatic decoding. Bound compressed and
        // expanded metadata independently before accepting a cache entry.
        ("Accept-Encoding".into(), "gzip, identity".into()),
    ];
    if let Some(cached) = cached {
        if let Some(etag) = &cached.etag {
            headers.push(("If-None-Match".into(), etag.clone()));
        } else if let Some(modified) = &cached.modified {
            headers.push(("If-Modified-Since".into(), modified.clone()));
        }
    }
    headers
}

#[derive(Clone, Copy)]
pub(in super::super) struct MetadataPolicy {
    pub(in super::super) conditional: bool,
    pub(in super::super) bypass_offline_cooldown: bool,
    pub(in super::super) retry_transient: bool,
}

fn format_wait_duration(seconds: u64) -> String {
    if seconds < 60 {
        "for less than a minute".into()
    } else {
        let minutes = seconds.div_ceil(60);
        if minutes < 60 {
            if minutes == 1 {
                "for about 1 minute".into()
            } else {
                format!("for about {minutes} minutes")
            }
        } else {
            let hours = seconds.div_ceil(3600);
            if hours == 1 {
                "for about 1 hour".into()
            } else {
                format!("for about {hours} hours")
            }
        }
    }
}

fn cooldown_blocked(cooldown: &Cooldown, now_secs: u64, bypass_offline: bool) -> bool {
    let remaining = cooldown.until.saturating_sub(now_secs);
    remaining > 0 && remaining <= MAX_COOLDOWN_SECONDS && !(bypass_offline && cooldown.offline)
}

fn cooldown_error_at(cooldown: &Cooldown, now_secs: u64) -> String {
    let wait = format_wait_duration(cooldown.until.saturating_sub(now_secs));
    if cooldown.offline {
        format!(
            "{} GitHub update requests are paused {wait} after a network failure. Your installed app is unchanged.",
            crate::https_transfer::OFFLINE_PREFIX,
        )
    } else {
        format!(
            "GitHub update requests are paused {wait} after a server or network failure. Your installed app is unchanged.",
        )
    }
}

fn cooldown_error(cooldown: &Cooldown) -> String {
    cooldown_error_at(cooldown, now())
}

fn cooldown_after_failure(
    headers: &BTreeMap<String, String>,
    previous: &Cooldown,
    now: u64,
    offline: bool,
) -> Cooldown {
    let hard_cooldown = cooldown_blocked(previous, now, true);
    if hard_cooldown && offline {
        return Cooldown {
            until: previous.until,
            failures: previous.failures.saturating_add(1),
            offline: false,
        };
    }
    let mut until = cooldown_delay(headers, now, previous.failures);
    if hard_cooldown {
        until = until.max(previous.until);
    }
    Cooldown {
        until,
        failures: previous.failures.saturating_add(1),
        offline,
    }
}

fn clear_cooldown_after_success(root: &Path, cooldown: &Cooldown) -> crate::Result<()> {
    // A request already in flight may succeed after another worker receives a
    // server failure. Its response cannot clear the active cooldown.
    if (cooldown.failures != 0 || cooldown.until != 0) && !cooldown_blocked(cooldown, now(), true) {
        store_cooldown(root, &Cooldown::default())?;
    }
    Ok(())
}

fn response_body(
    response: &Response,
    cached: Option<&(Cached, Vec<u8>)>,
) -> crate::Result<Vec<u8>> {
    if response.status == 304 {
        let (_, body) = cached
            .filter(|(entry, _)| entry.etag.is_some() || entry.modified.is_some())
            .ok_or("GitHub returned 304 without a valid conditional cache entry.")?;
        return Ok(body.clone());
    }
    super::require_successful_http(response.status)?;
    decoded(&response.body, content_encoding(&response.headers)?)
}

fn is_resilient_retry_response(response: &Response, now: u64) -> bool {
    matches!(response.status, 408 | 500 | 502 | 503 | 504)
        && server_cooldown_until(&response.headers, now) <= now
}

fn wait_resilient_backoff(delay: Duration, deadline: Instant) -> crate::Result<bool> {
    let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
        return Ok(false);
    };
    if delay >= remaining {
        return Ok(false);
    }
    let wake = Instant::now() + delay;
    loop {
        crate::startup_cancel::checkpoint()?;
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            return Ok(false);
        };
        let Some(wait) = wake.checked_duration_since(Instant::now()) else {
            return Ok(true);
        };
        if wait.is_zero() {
            return Ok(true);
        }
        thread::sleep(wait.min(remaining).min(Duration::from_millis(50)));
    }
}

fn fetch_metadata_resilient(
    root: &Path,
    mut fetch: impl FnMut(Duration) -> TransportResult<Response>,
) -> crate::Result<TransportResult<Response>> {
    const RETRIES: usize = 2;
    let deadline = Instant::now() + Duration::from_secs(15);
    crate::startup_cancel::checkpoint()?;
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return Err(
            "GitHub update request exceeded its retry allowance. Your installed app is unchanged."
                .into(),
        );
    }
    let mut result = fetch(remaining.min(Duration::from_secs(10)));
    for attempt in 0..RETRIES {
        let retry = match &result {
            Ok(response) => is_resilient_retry_response(response, now()),
            Err(error) => error.is_offline() || error.kind == FailureKind::Truncated,
        };
        if !retry {
            break;
        }
        let delay = Duration::from_millis(250_u64 * (1_u64 << attempt));
        if !wait_resilient_backoff(delay, deadline)? {
            break;
        }
        {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            let _lock = acquire_cache_lock_with_wait(root, remaining.min(CACHE_LOCK_WAIT))?;
            let cooldown = load_cooldown(root);
            if cooldown_blocked(&cooldown, now(), true) {
                // Another helper may have received a server backoff while
                // this request was in flight. The pause is not a new failure.
                return Err(cooldown_error(&cooldown));
            }
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        result = fetch(remaining.min(Duration::from_secs(10)));
    }
    Ok(result)
}

fn record_failure_best_effort(root: &Path, headers: &BTreeMap<String, String>, offline: bool) {
    if let Ok(_lock) = acquire_cache_lock(root) {
        let latest_cooldown = load_cooldown(root);
        let cooldown = cooldown_after_failure(headers, &latest_cooldown, now(), offline);
        let _ = store_cooldown(root, &cooldown);
    }
}

pub(in super::super) fn metadata_with_policy(
    url: &str,
    _working: &Path,
    asset: Option<&Asset>,
    policy: MetadataPolicy,
) -> crate::Result<Vec<u8>> {
    let root = super::super::cache_root()?.join("http");
    external(&root)?;
    fs::create_dir_all(&root).map_err(|error| error.to_string())?;
    external(&root)?;
    metadata_with_policy_in(&root, url, asset, policy, |headers, timeout| {
        crate::https_transfer::metadata(url, headers, timeout, MAX_METADATA)
    })
}

fn metadata_with_policy_in(
    root: &Path,
    url: &str,
    asset: Option<&Asset>,
    policy: MetadataPolicy,
    mut fetch: impl FnMut(&[(String, String)], Duration) -> TransportResult<Response>,
) -> crate::Result<Vec<u8>> {
    let slot = slot(url)?;

    let cached = {
        let _lock = acquire_cache_lock(root)?;
        // User-writable cache is only an efficiency hint for read-only discovery.
        // Every mutating gate requires new unconditional HTTPS publication bytes.
        let cached = discovery_cache(root, slot, url, policy.conditional, asset);
        if let (Some(_), Some((_, body))) = (asset, &cached) {
            // The freshly revalidated catalog authenticates these immutable bytes.
            return Ok(body.clone());
        }
        let cooldown = load_cooldown(root);
        if cooldown_blocked(&cooldown, now(), policy.bypass_offline_cooldown) {
            return Err(cooldown_error(&cooldown));
        }
        cached
    };

    let headers = request_headers(cached.as_ref().map(|(entry, _)| entry));
    let result = if policy.retry_transient && !policy.conditional {
        fetch_metadata_resilient(root, |timeout| fetch(&headers, timeout))?
    } else {
        fetch(&headers, Duration::from_secs(10))
    };
    let response = match result {
        Ok(response) => response,
        Err(error) => {
            if crate::startup_cancel::checkpoint().is_ok() {
                record_failure_best_effort(root, &BTreeMap::new(), error.is_offline());
            }
            return Err(error.into());
        }
    };
    let body = match response_body(&response, cached.as_ref()) {
        Ok(body) => body,
        Err(error) => {
            record_failure_best_effort(root, &response.headers, false);
            return Err(error);
        }
    };

    let _lock = acquire_cache_lock(root)?;
    let latest_cooldown = load_cooldown(root);
    if response.status == 304 {
        clear_cooldown_after_success(root, &latest_cooldown)?;
        return Ok(body);
    }
    if let Err(error) = store_response(root, slot, url, &response, &body, asset) {
        let cooldown = cooldown_after_failure(&response.headers, &latest_cooldown, now(), false);
        let _ = store_cooldown(root, &cooldown);
        return Err(error);
    }
    clear_cooldown_after_success(root, &latest_cooldown)?;
    Ok(body)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as _;

    #[test]
    fn update_http_cache_admits_only_exact_bounded_slots_and_conditional_headers() {
        assert_eq!(
            super::super::super::REPOSITORY,
            "symbiogenesis/SnapdragonBonsaiRunner"
        );
        let api = format!(
            "https://api.github.com/repos/{}/",
            super::super::super::REPOSITORY
        );
        for page in 1..=3 {
            assert!(slot(&format!("{api}releases?per_page=100&page={page}")).is_ok());
        }
        assert!(slot(&format!("{api}releases?per_page=100&page=4")).is_err());
        assert!(
            slot("https://api.github.com/repos/symbiogenesis/SwiftBonsai2Runner/releases?per_page=100&page=1")
                .is_err()
        );
        assert!(
            slot("https://api.github.com/repos/symbiogenesis/SwiftBonsai2Runner/commits/v0.3.6")
                .is_err()
        );
        assert!(
            slot("https://github.com/symbiogenesis/SwiftBonsai2Runner/releases/download/v0.3.6/release-manifest.json")
                .is_err()
        );
        assert!(slot("https://evil.invalid/releases").is_err());
        assert!(!header_value("\"etag\"\r\nAuthorization: secret"));
        let entry = Cached {
            url: String::new(),
            sha256: String::new(),
            etag: Some("W/\"version\"".into()),
            modified: Some("date".into()),
        };
        let headers = request_headers(Some(&entry));
        assert!(headers.iter().any(|(name, value)| name == "User-Agent"
            && *value == format!("SnapdragonBonsaiRunner/{}", env!("CARGO_PKG_VERSION"))));
        assert!(
            headers
                .iter()
                .any(|(name, value)| name == "If-None-Match" && value == "W/\"version\"")
        );
        assert!(!headers.iter().any(|(name, _)| name == "If-Modified-Since"));
        let fallback = Cached {
            etag: None,
            ..entry
        };
        assert!(
            request_headers(Some(&fallback))
                .iter()
                .any(|(name, value)| name == "If-Modified-Since" && value == "date")
        );
    }

    #[test]
    fn update_http_gzip_bounds_expansion_and_rejects_corruption() -> crate::Result<()> {
        let compress = |bytes: &[u8]| -> crate::Result<Vec<u8>> {
            let mut encoder =
                flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
            encoder
                .write_all(bytes)
                .map_err(|error| error.to_string())?;
            encoder.finish().map_err(|error| error.to_string())
        };
        let gzip = Some("gzip");
        assert_eq!(decoded(&compress(b"[]")?, gzip)?, b"[]");
        assert_eq!(decoded(&compress(b"[]")?, Some("GZip"))?, b"[]");
        assert_eq!(decoded(b"[]", Some("Identity"))?, b"[]");
        let mut with_trailing = compress(b"[]")?;
        with_trailing.push(0);
        assert!(decoded(&with_trailing, gzip).is_err());
        let mut concatenated = compress(b"[")?;
        concatenated.extend_from_slice(&compress(b"]")?);
        assert!(decoded(&concatenated, gzip).is_err());
        assert!(decoded(b"corrupt", gzip).is_err());
        let oversized =
            vec![0; usize::try_from(MAX_METADATA).map_err(|error| error.to_string())? + 1];
        assert!(decoded(&compress(&oversized)?, gzip).is_err());
        for unsupported in ["br", "Br", "DEFLATE"] {
            assert!(decoded(b"[]", Some(unsupported)).is_err());
        }
        let mixed = BTreeMap::from([("Content-Encoding".into(), "GZip".into())]);
        assert_eq!(content_encoding(&mixed)?, Some("GZip"));
        let mixed_bad = BTreeMap::from([("Content-Encoding".into(), "Br".into())]);
        assert!(decoded(b"[]", content_encoding(&mixed_bad)?).is_err());
        let duplicate = BTreeMap::from([
            ("Content-Encoding".into(), "gzip".into()),
            ("content-encoding".into(), "identity".into()),
        ]);
        assert!(content_encoding(&duplicate).is_err());
        Ok(())
    }

    #[test]
    fn update_http_backoff_honors_server_deadlines_and_grows_without_retrying() {
        let mut headers = BTreeMap::from([("retry-after".into(), "7200".into())]);
        assert_eq!(cooldown_delay(&headers, 100, 0), 7300);
        headers.insert("x-ratelimit-remaining".into(), "0".into());
        headers.insert("x-ratelimit-reset".into(), "9000".into());
        assert_eq!(cooldown_delay(&headers, 100, 0), 9000);
        assert_eq!(cooldown_delay(&BTreeMap::new(), 100, 0), 1000);
        assert_eq!(cooldown_delay(&BTreeMap::new(), 100, 1), 1900);
        assert_eq!(cooldown_delay(&BTreeMap::new(), 100, 30), 21_700);
        let mut dated =
            BTreeMap::from([("retry-after".into(), "Sat, 29 Feb 2020 00:00:00 GMT".into())]);
        let before_leap_day = 1_582_934_400 - 7_200;
        assert_eq!(cooldown_delay(&dated, before_leap_day, 0), 1_582_934_400);
        dated.insert("retry-after".into(), "Tue, 29 Feb 2022 00:00:00 GMT".into());
        assert_eq!(
            cooldown_delay(&dated, before_leap_day, 0),
            before_leap_day + 900
        );
    }

    #[test]
    fn resilient_update_requests_do_not_retry_past_server_backoff() {
        let now = 100;
        let mut response = Response {
            status: 503,
            headers: BTreeMap::new(),
            body: Vec::new(),
        };
        assert!(is_resilient_retry_response(&response, now));
        response.headers.insert("retry-after".into(), " 4 ".into());
        assert!(!is_resilient_retry_response(&response, now));
        response.headers.insert("retry-after".into(), "0".into());
        assert!(is_resilient_retry_response(&response, now));
        response
            .headers
            .insert("x-ratelimit-remaining".into(), "0".into());
        response
            .headers
            .insert("x-ratelimit-reset".into(), "11000".into());
        assert!(!is_resilient_retry_response(&response, now));
        assert!(is_resilient_retry_response(&response, 11000));
    }

    #[test]
    fn resilient_update_rechecks_shared_cooldown_before_retry() -> crate::Result<()> {
        let root = crate::bounded_input::ScratchDir::new("update-retry-cooldown")?;
        for offline in [false, true] {
            let mut attempts = 0;
            let result = fetch_metadata_resilient(&root, |_| {
                attempts += 1;
                if attempts == 1 {
                    let _lock = acquire_cache_lock(&root)?;
                    store_cooldown(
                        &root,
                        &Cooldown {
                            until: now() + 3600,
                            failures: 1,
                            offline,
                        },
                    )?;
                }
                Ok(Response {
                    status: if attempts == 1 { 503 } else { 200 },
                    headers: BTreeMap::new(),
                    body: Vec::new(),
                })
            });
            if offline {
                assert_eq!(result??.status, 200);
                assert_eq!(attempts, 2);
            } else {
                let error = result
                    .err()
                    .ok_or("Server cooldown did not stop the retry.")?;
                assert!(error.starts_with("GitHub update requests are paused"));
                assert_eq!(attempts, 1);
            }
            assert_eq!(load_cooldown(&root).failures, 1);
        }
        Ok(())
    }

    #[test]
    fn concurrent_responses_preserve_an_active_server_cooldown() -> crate::Result<()> {
        let root = std::env::temp_dir().join(format!(
            "Bonsai-Cooldown-Concurrent-{}",
            crate::startup_process::unique()
        ));
        fs::create_dir(&root).map_err(|error| error.to_string())?;
        let _root_guard = crate::fs_guard::TempDirGuard::new(root.clone());
        let now = now();
        let original = cooldown_after_failure(
            &BTreeMap::from([("retry-after".into(), "7200".into())]),
            &Cooldown::default(),
            now,
            false,
        );
        let offline = cooldown_after_failure(&BTreeMap::new(), &original, now, true);
        assert_eq!(offline.until, original.until);
        assert!(cooldown_blocked(&offline, now, true));
        let later_server = cooldown_after_failure(&BTreeMap::new(), &offline, now, false);
        assert_eq!(later_server.until, original.until);
        store_cooldown(&root, &later_server)?;
        clear_cooldown_after_success(&root, &load_cooldown(&root))?;
        assert_eq!(load_cooldown(&root).until, original.until);

        let expired = Cooldown {
            until: now,
            ..later_server
        };
        store_cooldown(&root, &expired)?;
        clear_cooldown_after_success(&root, &load_cooldown(&root))?;
        assert_eq!(load_cooldown(&root).until, 0);
        assert_eq!(load_cooldown(&root).failures, 0);
        Ok(())
    }

    #[test]
    fn update_http_failed_or_invalid_responses_never_reuse_cached_success() -> crate::Result<()> {
        let cached = (
            Cached {
                url: "https://example.invalid".into(),
                sha256: crate::identity::sha256(b"cached catalog"),
                etag: Some("\"validator\"".into()),
                modified: None,
            },
            b"cached catalog".to_vec(),
        );
        let mut response = Response {
            status: 429,
            headers: BTreeMap::from([("retry-after".into(), "7200".into())]),
            body: Vec::new(),
        };
        assert!(response_body(&response, Some(&cached)).is_err());
        assert_eq!(cooldown_delay(&response.headers, 100, 0), 7300);
        response.status = 200;
        response
            .headers
            .insert("content-encoding".into(), "gzip".into());
        response.body = b"corrupt gzip".to_vec();
        assert!(response_body(&response, Some(&cached)).is_err());
        response.status = 304;
        assert_eq!(response_body(&response, Some(&cached))?, b"cached catalog");
        assert!(response_body(&response, None).is_err());
        let cached_without_validator = (
            Cached {
                etag: None,
                ..cached.0
            },
            cached.1,
        );
        assert!(response_body(&response, Some(&cached_without_validator)).is_err());
        Ok(())
    }

    #[test]
    fn update_http_fresh_gates_ignore_forged_cache_and_discovery_rejects_partial_pairs()
    -> crate::Result<()> {
        let root = std::env::temp_dir().join(format!(
            "Bonsai-Http-Cache-{}",
            crate::startup_process::unique()
        ));
        fs::create_dir(&root).map_err(|error| error.to_string())?;
        let url = format!(
            "https://api.github.com/repos/{}/releases?per_page=100&page=1",
            super::super::super::REPOSITORY
        );
        let body = b"locally forged publication bytes";
        let descriptor = Cached {
            url: url.clone(),
            sha256: crate::identity::sha256(body),
            etag: Some("\"genuine-server-validator\"".into()),
            modified: None,
        };
        super::super::write_current(&root.join("releases-1.body"), body)?;
        super::super::write_current(
            &root.join("releases-1.json"),
            &serde_json::to_vec(&descriptor).map_err(|error| error.to_string())?,
        )?;
        assert!(discovery_cache(&root, "releases-1", &url, true, None).is_some());
        // A new HTTPS request must authenticate every authoritative byte. The
        // writable body/hash/validator triple cannot authorize a mutating gate.
        let fresh = discovery_cache(&root, "releases-1", &url, false, None);
        assert!(fresh.is_none());
        let headers = request_headers(fresh.as_ref().map(|(entry, _)| entry));
        assert!(!headers.iter().any(|(name, _)| name.starts_with("If-")));
        assert!(discovery_cache(&root, "releases-1", "different-url", true, None).is_none());
        super::super::write_current(&root.join("releases-1.body"), b"partial publication")?;
        assert!(discovery_cache(&root, "releases-1", &url, true, None).is_none());
        fs::remove_file(root.join("releases-1.body")).map_err(|error| error.to_string())?;
        fs::remove_file(root.join("releases-1.json")).map_err(|error| error.to_string())?;
        fs::remove_dir(root).map_err(|error| error.to_string())
    }

    #[test]
    fn metadata_asset_cache_binds_validators_and_writes_to_published_bytes() -> crate::Result<()> {
        let root = crate::bounded_input::ScratchDir::new("update-metadata-asset")?;
        let slot = "manifest";
        let url = "https://example.invalid/release-manifest.json";
        let previous = b"old manifest";
        let current = b"new manifest";
        let previous_asset = Asset {
            name: "release-manifest.json".into(),
            bytes: u64::try_from(previous.len()).map_err(|error| error.to_string())?,
            sha256: crate::identity::sha256(previous),
            url: url.into(),
        };
        let current_asset = Asset {
            sha256: crate::identity::sha256(current),
            ..previous_asset.clone()
        };
        let mut response = Response {
            status: 200,
            headers: BTreeMap::from([("etag".into(), "\"old\"".into())]),
            body: Vec::new(),
        };
        store_response(&root, slot, url, &response, previous, Some(&previous_asset))?;
        let matching_cache = discovery_cache(&root, slot, url, true, Some(&previous_asset));
        assert!(matching_cache.is_some());
        assert!(discovery_cache(&root, slot, url, true, Some(&current_asset)).is_none());

        response.headers.insert("etag".into(), "\"new\"".into());
        for wrong_bytes in [b"bad manifest".as_slice(), b"new"] {
            assert!(
                store_response(
                    &root,
                    slot,
                    url,
                    &response,
                    wrong_bytes,
                    Some(&current_asset)
                )
                .is_err()
            );
            let (preserved, body) = discovery_cache(&root, slot, url, true, Some(&previous_asset))
                .ok_or("The previously verified cache entry was lost.")?;
            assert_eq!(body, previous);
            assert_eq!(preserved.etag.as_deref(), Some("\"old\""));
        }
        store_response(&root, slot, url, &response, current, Some(&current_asset))?;
        let (replacement, body) = discovery_cache(&root, slot, url, true, Some(&current_asset))
            .ok_or("The current verified cache entry was omitted.")?;
        assert_eq!(body, current);
        assert_eq!(replacement.etag.as_deref(), Some("\"new\""));
        Ok(())
    }

    #[test]
    fn cooldown_preserves_legacy_schema_and_offline_classification() -> crate::Result<()> {
        let legacy: Cooldown = serde_json::from_str(r#"{"until":1234,"failures":2}"#)
            .map_err(|error| error.to_string())?;
        assert!(!legacy.offline);
        let server_message = cooldown_error(&legacy);
        assert!(!server_message.starts_with(crate::https_transfer::OFFLINE_PREFIX));

        let offline = Cooldown {
            until: 1234,
            failures: 1,
            offline: true,
        };
        let offline_message = cooldown_error(&offline);
        assert!(offline_message.starts_with(crate::https_transfer::OFFLINE_PREFIX));
        assert!(!offline_message.contains("Unix time"));

        // Manual and mutating probes bypass stale offline cooldowns, while
        // honoring server/rate-limit cooldowns.
        assert!(cooldown_blocked(&offline, 1000, false));
        assert!(!cooldown_blocked(&offline, 1000, true));
        assert!(cooldown_blocked(&legacy, 1000, false));
        assert!(cooldown_blocked(&legacy, 1000, true));

        let minute_msg = cooldown_error_at(
            &Cooldown {
                until: 1090,
                failures: 1,
                offline: true,
            },
            1000,
        );
        assert!(minute_msg.contains("for about 2 minutes"));
        let hour_msg = cooldown_error_at(
            &Cooldown {
                until: 4600,
                failures: 1,
                offline: false,
            },
            1000,
        );
        assert!(hour_msg.contains("for about 1 hour"));
        Ok(())
    }

    #[test]
    fn concurrent_http_cache_lock_serializes_threads_and_waits_for_external_holder()
    -> crate::Result<()> {
        let root = std::env::temp_dir().join(format!(
            "Bonsai-Http-Cache-Concurrent-{}",
            crate::startup_process::unique()
        ));
        external(&root)?;
        fs::create_dir(&root).map_err(|error| error.to_string())?;

        thread::scope(|scope| -> crate::Result<()> {
            let mut handles = Vec::with_capacity(4);
            for worker in 0..4_usize {
                let root_ref = &root;
                let handle = thread::Builder::new()
                    .name(format!("http-cache-worker-{worker}"))
                    .spawn_scoped(scope, move || -> crate::Result<()> {
                        for step in 0..5_usize {
                            let _guard = acquire_cache_lock(root_ref)?;
                            let slot = match worker % 3 {
                                0 => "manifest",
                                1 => "checksums",
                                _ => "source",
                            };
                            let body = format!("worker-{worker}-step-{step}");
                            super::super::write_current(
                                &root_ref.join(format!("{slot}.body")),
                                body.as_bytes(),
                            )?;
                            let descriptor = Cached {
                                url: format!("https://example.invalid/{slot}"),
                                sha256: crate::identity::sha256(body.as_bytes()),
                                etag: None,
                                modified: None,
                            };
                            super::super::write_current(
                                &root_ref.join(format!("{slot}.json")),
                                &serde_json::to_vec(&descriptor)
                                    .map_err(|error| error.to_string())?,
                            )?;
                            store_cooldown(
                                root_ref,
                                &Cooldown {
                                    until: 0,
                                    failures: 0,
                                    offline: false,
                                },
                            )?;
                        }
                        Ok(())
                    })
                    .map_err(|error| error.to_string())?;
                handles.push(handle);
            }
            for handle in handles {
                handle
                    .join()
                    .map_err(|_| "HTTP cache test worker panicked.".to_owned())??;
            }
            Ok(())
        })?;

        let local_lock = acquire_cache_lock(&root)?;
        thread::scope(|scope| -> crate::Result<()> {
            let (sender, receiver) = std::sync::mpsc::channel();
            let root_ref = &root;
            let worker = scope.spawn(move || {
                sender.send(acquire_cache_lock_with_wait(root_ref, Duration::ZERO).map(drop))
            });
            let result = receiver.recv_timeout(Duration::from_secs(2));
            drop(local_lock);
            worker
                .join()
                .map_err(|_| "Local cache waiter panicked.")?
                .map_err(|error| error.to_string())?;
            assert_eq!(
                result.map_err(|error| error.to_string())?,
                Err("Another worker is preparing the update metadata cache.".into())
            );
            Ok(())
        })?;

        let external_lock = crate::startup_cache::lock_file(&root.join("cache.lock"))?;
        thread::scope(|scope| -> crate::Result<()> {
            let root_ref = &root;
            let handle = thread::Builder::new()
                .name("http-cache-external-waiter".into())
                .spawn_scoped(scope, move || {
                    acquire_cache_lock_with_wait(root_ref, Duration::from_secs(2)).map(drop)
                })
                .map_err(|error| error.to_string())?;
            thread::sleep(Duration::from_millis(25));
            drop(external_lock);
            handle
                .join()
                .map_err(|_| "External cache waiter panicked.".to_owned())??;
            Ok(())
        })?;

        crate::fs_guard::remove_dir_all_with_retry(&root).map_err(|error| error.to_string())
    }

    #[test]
    fn cooldown_delay_is_capped_and_clock_rollback_does_not_block() {
        let now = 1_700_000_000_u64;
        let headers = BTreeMap::from([
            ("retry-after".to_owned(), "999999999".to_owned()),
            ("x-ratelimit-remaining".to_owned(), "0".to_owned()),
            ("x-ratelimit-reset".to_owned(), "9999999999".to_owned()),
        ]);
        let capped = cooldown_delay(&headers, now, 0);
        assert_eq!(capped, now + MAX_COOLDOWN_SECONDS);

        let cooldown = Cooldown {
            until: now + 3_600,
            failures: 1,
            offline: false,
        };
        assert!(cooldown_blocked(&cooldown, now, false));
        // Clock jumped backward by >24h: do not permanently lock out checks.
        assert!(!cooldown_blocked(
            &cooldown,
            now - MAX_COOLDOWN_SECONDS,
            false
        ));
    }

    #[test]
    fn record_failure_best_effort_does_not_fail_when_cache_lock_is_blocked_or_records_when_unlocked()
    -> crate::Result<()> {
        let root = std::env::temp_dir().join(format!(
            "Bonsai-Cooldown-BestEffort-{}",
            crate::startup_process::unique()
        ));
        external(&root)?;
        fs::create_dir(&root).map_err(|error| error.to_string())?;
        // Block `cache.lock` with a directory so acquiring the lock fails.
        fs::create_dir(root.join("cache.lock")).map_err(|error| error.to_string())?;
        record_failure_best_effort(&root, &BTreeMap::new(), true);
        assert!(!root.join("cooldown.json").exists());
        fs::remove_dir(root.join("cache.lock")).map_err(|error| error.to_string())?;

        // Once unblocked, failure is recorded into cooldown.json cleanly.
        record_failure_best_effort(&root, &BTreeMap::new(), true);
        let recorded = load_cooldown(&root);
        assert_eq!(recorded.failures, 1);
        assert!(recorded.offline);

        crate::fs_guard::remove_dir_all_with_retry(&root).map_err(|error| error.to_string())
    }

    #[test]
    fn metadata_digest_mismatch_persists_cooldown_and_preserves_prior_cache() -> crate::Result<()> {
        let root = crate::bounded_input::ScratchDir::new("update-metadata-mismatch-cooldown")?;
        let url = format!(
            "https://github.com/{}/releases/download/v0.1.0/release-manifest.json",
            super::super::super::REPOSITORY
        );
        let previous = b"old manifest";
        let current = b"new manifest";
        let previous_asset = Asset {
            name: "release-manifest.json".into(),
            bytes: u64::try_from(previous.len()).map_err(|error| error.to_string())?,
            sha256: crate::identity::sha256(previous),
            url: url.clone(),
        };
        let current_asset = Asset {
            sha256: crate::identity::sha256(current),
            ..previous_asset.clone()
        };
        let initial_response = Response {
            status: 200,
            headers: BTreeMap::from([("etag".into(), "\"old\"".into())]),
            body: Vec::new(),
        };
        store_response(
            &root,
            "manifest",
            &url,
            &initial_response,
            previous,
            Some(&previous_asset),
        )?;

        let policy = MetadataPolicy {
            conditional: true,
            bypass_offline_cooldown: true,
            retry_transient: false,
        };
        let error = metadata_with_policy_in(&root, &url, Some(&current_asset), policy, |_, _| {
            Ok(Response {
                status: 200,
                headers: BTreeMap::from([
                    ("etag".into(), "\"bad\"".into()),
                    ("retry-after".into(), "7200".into()),
                ]),
                body: b"bad manifest".to_vec(),
            })
        })
        .err()
        .ok_or("Expected asset digest mismatch error.")?;
        assert_eq!(
            error,
            "Release metadata differs from GitHub's published asset digest."
        );

        let (preserved, body) =
            discovery_cache(&root, "manifest", &url, true, Some(&previous_asset))
                .ok_or("The previously verified cache entry was lost.")?;
        assert_eq!(body, previous);
        assert_eq!(preserved.etag.as_deref(), Some("\"old\""));

        let cooldown = load_cooldown(&root);
        assert_eq!(cooldown.failures, 1);
        assert!(!cooldown.offline);
        assert!(cooldown_blocked(&cooldown, now(), true));

        let mut called_after_cooldown = false;
        let blocked = metadata_with_policy_in(&root, &url, Some(&current_asset), policy, |_, _| {
            called_after_cooldown = true;
            Ok(Response {
                status: 200,
                headers: BTreeMap::new(),
                body: current.to_vec(),
            })
        })
        .err()
        .ok_or("Expected active cooldown after digest mismatch.")?;
        assert!(blocked.starts_with("GitHub update requests are paused"));
        assert!(!called_after_cooldown);
        Ok(())
    }
}
