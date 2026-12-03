//! Conservative crate-aware CI routing from source manifests and changed paths.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};

#[path = "workspace.rs"]
pub(crate) mod workspace;

/// The complete routing decision consumed by CI jobs and the aggregate gate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Plan {
    /// Sorted workspace package names, including all transitive consumers.
    pub packages: Vec<String>,
    /// Whether each configured application group is selected.
    pub groups: BTreeMap<String, bool>,
    /// Whether conservative policy requires every package and group.
    pub full: bool,
    /// Sorted, deduplicated repository-relative changed paths.
    pub paths: Vec<String>,
    /// The reason for selecting incremental or complete coverage.
    pub reason: String,
}

#[derive(Default, Deserialize)]
struct Group {
    #[serde(default)]
    packages: BTreeSet<String>,
    #[serde(default)]
    exclude_packages: BTreeSet<String>,
    #[serde(default)]
    groups: BTreeSet<String>,
    #[serde(default)]
    paths: Vec<String>,
    #[serde(default)]
    observes: Vec<String>,
}

impl Group {
    fn owns(&self, package: &str) -> bool {
        !self.exclude_packages.contains(package)
            && (self.packages.contains("*") || self.packages.contains(package))
    }
}

#[derive(Deserialize)]
pub(crate) struct Config {
    groups: BTreeMap<String, Group>,
    #[serde(default)]
    matrices: BTreeMap<String, BTreeMap<String, String>>,
    #[serde(default)]
    shared: Vec<String>,
    #[serde(default)]
    ignored: Vec<String>,
    #[serde(default)]
    pub(crate) package_inputs: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub(crate) cache_shared_inputs: Vec<String>,
    #[serde(default)]
    pub(crate) cache_package_inputs: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    package_paths: BTreeMap<String, Vec<String>>,
}

impl Config {
    pub(crate) fn lane_packages(
        &self,
        workspace: &workspace::Workspace,
        lane: &str,
        release: bool,
    ) -> crate::Result<Vec<String>> {
        let group = |name: &str| {
            self.groups
                .get(name)
                .ok_or_else(|| format!("Unknown CI group for Rust lane: {name}."))
        };
        let owner = match lane {
            "maintenance" | "tools" => group(lane)?,
            _ => {
                let mut owners = ["broker_lanes", "speech_lanes"]
                    .into_iter()
                    .filter_map(|matrix| self.matrices.get(matrix)?.get(lane));
                let (Some(owner), None) = (owners.next(), owners.next()) else {
                    return Err(format!("Unknown or ambiguous Rust lane: {lane}."));
                };
                group(owner)?
            }
        };
        // Release links the maintenance CLI with the other maintenance packages.
        let release_tools = (release && lane == "maintenance")
            .then(|| group("tools"))
            .transpose()?;
        let packages: Vec<_> = workspace
            .packages
            .keys()
            .filter(|package| owner.owns(package) || release_tools.is_some_and(|g| g.owns(package)))
            .cloned()
            .collect();
        if packages.is_empty() {
            return Err(format!("Rust lane {lane} owns no workspace packages."));
        }
        Ok(packages)
    }
}

#[derive(Clone, Copy)]
enum Token {
    Literal(char),
    Character,
    Segment,
    Anything,
    Directories,
}

fn tokens(pattern: &str) -> Vec<Token> {
    let characters: Vec<_> = pattern.chars().collect();
    let mut result = Vec::new();
    let mut index = 0;
    while index < characters.len() {
        if characters[index..].starts_with(&['*', '*', '/']) {
            result.push(Token::Directories);
            index += 3;
        } else if characters[index..].starts_with(&['*', '*']) {
            result.push(Token::Anything);
            index += 2;
        } else {
            result.push(match characters[index] {
                '*' => Token::Segment,
                '?' => Token::Character,
                character => Token::Literal(character),
            });
            index += 1;
        }
    }
    result
}

/// Match repository-relative globs, with a single `*` confined to one segment.
///
/// `**/` also matches zero directories. Other punctuation is literal, and `?`
/// matches one Unicode character other than `/`.
#[must_use]
pub fn matches(path: &str, pattern: &str) -> bool {
    let Some(wildcard) = pattern.find(['*', '?']) else {
        return path == pattern;
    };
    let (prefix, pattern) = pattern.split_at(wildcard);
    let Some(path) = path.strip_prefix(prefix) else {
        return false;
    };
    if pattern == "**" {
        // The recursive wildcard crosses path separators but cannot consume LF.
        return !path.contains('\n');
    }
    let characters: Vec<_> = path.chars().collect();
    let mut previous = vec![false; characters.len() + 1];
    let mut next = vec![false; previous.len()];
    previous[0] = true;
    for token in tokens(pattern) {
        next[0] =
            previous[0] && matches!(token, Token::Segment | Token::Anything | Token::Directories);
        let mut directory_start = false;
        for (index, &character) in characters.iter().enumerate() {
            next[index + 1] = match token {
                Token::Literal(expected) => previous[index] && character == expected,
                Token::Character => previous[index] && character != '/',
                Token::Segment => previous[index + 1] || (next[index] && character != '/'),
                Token::Anything => previous[index + 1] || (next[index] && character != '\n'),
                Token::Directories => {
                    directory_start |= previous[index];
                    directory_start &= character != '\n';
                    previous[index + 1] || (directory_start && character == '/')
                }
            };
        }
        std::mem::swap(&mut previous, &mut next);
    }
    previous[characters.len()]
}

fn any_match(path: &str, patterns: &[String]) -> bool {
    patterns.iter().any(|pattern| matches(path, pattern))
}

pub(crate) fn validate(config: &Config, workspace: &workspace::Workspace) -> crate::Result<()> {
    for group in config.groups.values() {
        if group
            .packages
            .iter()
            .any(|name| name != "*" && !workspace.packages.contains_key(name))
        {
            return Err("CI group references an unknown workspace package".into());
        }
        if group
            .groups
            .iter()
            .any(|name| !config.groups.contains_key(name))
        {
            return Err("CI group references an unknown group".into());
        }
    }
    if config
        .package_inputs
        .keys()
        .chain(config.package_paths.keys())
        .chain(config.cache_package_inputs.keys())
        .any(|name| !workspace.packages.contains_key(name))
    {
        return Err("CI input map references an unknown workspace package".into());
    }
    Ok(())
}

fn parse_config(config: &serde_json::Value) -> crate::Result<Config> {
    Config::deserialize(config).map_err(|error| error.to_string())
}

#[cfg(any(windows, test))]
pub(crate) fn validate_config(
    config: &serde_json::Value,
    workspace: &workspace::Workspace,
) -> crate::Result<()> {
    validate(&parse_config(config)?, workspace)
}

fn is_owned(path: &str, directory: &str, patterns: Option<&Vec<String>>) -> bool {
    patterns.map_or_else(
        || {
            if directory == "." {
                [
                    "src/**",
                    "tests/**/*.rs",
                    "examples/**",
                    "benches/**",
                    "build.rs",
                ]
                .iter()
                .any(|pattern| matches(path, pattern))
            } else {
                path.strip_prefix(directory)
                    .is_some_and(|suffix| suffix.starts_with('/'))
            }
        },
        |patterns| any_match(path, patterns),
    )
}

fn select_groups(
    config: &Config,
    affected: &BTreeSet<&str>,
    selected: &mut BTreeMap<String, bool>,
) {
    for (name, group) in &config.groups {
        if affected.iter().any(|package| group.owns(package))
            && let Some(flag) = selected.get_mut(name)
        {
            *flag = true;
        }
    }
    loop {
        let mut changed = false;
        for (name, group) in &config.groups {
            if selected.get(name) == Some(&false)
                && group
                    .groups
                    .iter()
                    .any(|dependency| selected.get(dependency) == Some(&true))
                && let Some(flag) = selected.get_mut(name)
            {
                *flag = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

/// Select affected workspace packages and groups without resolving dependencies.
///
/// Shared inputs, added or removed manifests and unclassified changes require
/// complete coverage. A lint observer alone does not establish an input owner.
///
/// # Errors
/// Returns a diagnostic for malformed configuration, invalid manifests or an
/// unreadable workspace. Unknown configured package/group names are rejected.
pub fn select(
    root: &Path,
    paths: &[String],
    full: bool,
    config: &serde_json::Value,
    reason: &str,
) -> crate::Result<Plan> {
    select_with_workspace(root, paths, full, config, reason).map(|(plan, _)| plan)
}

pub(crate) fn select_with_workspace(
    root: &Path,
    paths: &[String],
    mut full: bool,
    config: &serde_json::Value,
    reason: &str,
) -> crate::Result<(Plan, workspace::Workspace)> {
    let config = parse_config(config)?;
    let root = root.canonicalize().map_err(|error| error.to_string())?;
    let workspace = workspace::read(&root)?;
    validate(&config, &workspace)?;
    let paths: Vec<_> = paths
        .iter()
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let mut affected = BTreeSet::new();
    let mut selected: BTreeMap<_, _> = config
        .groups
        .keys()
        .map(|name| (name.clone(), false))
        .collect();
    let mut reason = reason.to_owned();
    let manifests: BTreeSet<_> = workspace
        .packages
        .values()
        .map(|package| {
            if package.directory == "." {
                "Cargo.toml".to_owned()
            } else {
                format!("{}/Cargo.toml", package.directory)
            }
        })
        .collect();
    let mut owners: Vec<_> = workspace.packages.iter().collect();
    owners.sort_by_key(|(_, package)| std::cmp::Reverse(package.path.components().count()));
    for path in &paths {
        if any_match(path, &config.shared) {
            full = true;
            reason = "shared build or CI input".into();
        }
        if (path == "Cargo.toml" || path.ends_with("/Cargo.toml")) && !manifests.contains(path) {
            full = true;
            reason = "added or removed workspace manifest".into();
        }
        let mut known = false;
        for (name, package) in &owners {
            if is_owned(path, &package.directory, config.package_paths.get(*name)) {
                affected.insert(name.as_str());
                known = true;
                break;
            }
        }
        for (name, patterns) in &config.package_inputs {
            if any_match(path, patterns) {
                affected.insert(name.as_str());
                known = true;
            }
        }
        for (name, group) in &config.groups {
            if any_match(path, &group.paths) {
                if let Some(flag) = selected.get_mut(name) {
                    *flag = true;
                }
                known = true;
            } else if any_match(path, &group.observes)
                && let Some(flag) = selected.get_mut(name)
            {
                *flag = true;
            }
        }
        if !known && !any_match(path, &config.ignored) {
            full = true;
            reason = "unclassified input (conservative full validation)".into();
        }
    }
    let packages = if full {
        for value in selected.values_mut() {
            *value = true;
        }
        workspace.packages.keys().cloned().collect()
    } else {
        let mut pending: Vec<_> = affected.iter().copied().collect();
        while let Some(package) = pending.pop() {
            if let Some(consumers) = workspace.reverse.get(package) {
                for consumer in consumers {
                    if affected.insert(consumer.as_str()) {
                        pending.push(consumer.as_str());
                    }
                }
            }
        }
        select_groups(&config, &affected, &mut selected);
        affected.into_iter().map(str::to_owned).collect()
    };
    Ok((
        Plan {
            packages,
            groups: selected,
            full,
            paths,
            reason,
        },
        workspace,
    ))
}

#[cfg(test)]
mod tests {
    use super::matches;

    #[test]
    fn glob_prefix_fast_paths_preserve_wildcard_semantics() {
        for (path, pattern, expected) in [
            ("", "", true),
            ("café\n.json", "café\n.json", true),
            ("CAFE.json", "cafe.json", false),
            ("docs", "docs/**", false),
            ("docs/", "docs/**", true),
            ("docs/sub/readme.md", "docs/**", true),
            ("docs/non\nstandard.md", "docs/**", false),
            ("docs\n/sub/readme.md", "docs\n/**", true),
            ("", "*a", false),
            ("", "*?", false),
            ("café/é.rs", "café/?.rs", true),
            ("café/.rs", "café/?.rs", false),
            ("café/é.rs", "café/**/*.rs", true),
            ("café/sub/é.rs", "café/**/*.rs", true),
            ("café/sub/é.rs", "café/*.rs", false),
            ("café/\n.rs", "café/*.rs", true),
            ("anything/anywhere", "**", true),
            ("anything/\nanywhere", "**", false),
        ] {
            assert_eq!(matches(path, pattern), expected, "{path:?} vs {pattern:?}");
        }
    }
}
