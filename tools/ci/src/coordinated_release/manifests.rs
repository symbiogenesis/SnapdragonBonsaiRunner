use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::thread;

use serde::Deserialize;
use toml::Spanned;
use toml::de::{DeTable, DeValue};

use super::{
    CrateVersionChange, ReleasePlan, RunnerCrateChange, RunnerSha2Change, capture, runner_crates,
};

const ROOT_MANIFEST: &str = "Cargo.toml";
const PRISM_RUNTIME: &str = "prism-inference";
const PRISM_SERVER: &str = "prism-inference-server";
pub(super) const PRISM_WINDOWS_CRATES: [&str; 2] =
    ["bonsai-windows-credentials", "bonsai-windows-process"];
pub(super) const RUNNER_PRISM_CRATES: [&str; 4] = [
    "bonsai-gguf",
    "bonsai-native-hash",
    "bonsai-neon-dot",
    "bonsai-ternary",
];
const DEPENDENCY_GROUPS: [&str; 5] = [
    "dependencies",
    "build-dependencies",
    "dev-dependencies",
    "build_dependencies",
    "dev_dependencies",
];

#[derive(Deserialize)]
struct Metadata {
    workspace_root: PathBuf,
    packages: Vec<Package>,
}

#[derive(Deserialize)]
struct Package {
    name: String,
    version: String,
    manifest_path: PathBuf,
    publish: Option<Vec<String>>,
    dependencies: Vec<Dependency>,
}

#[derive(Deserialize)]
struct Dependency {
    name: String,
    path: Option<PathBuf>,
    kind: Option<String>,
    req: String,
    source: Option<String>,
    registry: Option<String>,
}

impl Metadata {
    fn read(root: &Path) -> Result<Self, String> {
        let output = capture(
            root,
            "cargo",
            &[
                "metadata",
                "--format-version",
                "1",
                "--locked",
                "--offline",
                "--no-deps",
            ],
        )?;
        let metadata: Self = serde_json::from_str(&output)
            .map_err(|error| format!("Cargo metadata for {}: {error}", root.display()))?;
        if canonical(&metadata.workspace_root)? != canonical(root)? {
            return Err(format!("{} must be a Cargo workspace root", root.display()));
        }
        Ok(metadata)
    }

    fn relative_manifest(&self, package: &Package) -> Result<String, String> {
        let root = canonical(&self.workspace_root)?;
        let path = canonical(&package.manifest_path)?;
        let relative = path
            .strip_prefix(root)
            .map_err(|_| format!("Manifest is outside the workspace: {}", path.display()))?;
        relative
            .to_str()
            .map(|value| value.replace('\\', "/"))
            .ok_or_else(|| format!("Manifest path is not UTF-8: {}", path.display()))
    }

    fn manifests(&self) -> Result<BTreeSet<String>, String> {
        let mut manifests = BTreeSet::from([ROOT_MANIFEST.into()]);
        for package in &self.packages {
            manifests.insert(self.relative_manifest(package)?);
        }
        Ok(manifests)
    }

    fn publishable(&self) -> impl Iterator<Item = &Package> {
        self.packages.iter().filter(|package| {
            package
                .publish
                .as_ref()
                .is_none_or(|registries| registries.iter().any(|name| name == "crates-io"))
        })
    }
}

fn canonical(path: &Path) -> Result<PathBuf, String> {
    fs::canonicalize(path).map_err(|error| format!("{}: {error}", path.display()))
}

pub(in crate::command) fn version_numbers(version: &str) -> Result<[u64; 3], String> {
    let parse = |number: &str| {
        number
            .parse::<u64>()
            .ok()
            .filter(|value| value.to_string() == number)
    };
    let parts: Vec<_> = version.split('.').collect();
    if let [major, minor, patch] = parts.as_slice()
        && let (Some(major), Some(minor), Some(patch)) = (parse(major), parse(minor), parse(patch))
    {
        return Ok([major, minor, patch]);
    }
    Err(format!(
        "A stable major.minor.patch version is required: {version}"
    ))
}

fn next_patch(version: &str) -> Result<String, String> {
    let [major, minor, patch] = version_numbers(version)?;
    let patch = patch
        .checked_add(1)
        .ok_or_else(|| format!("Patch version cannot be incremented: {version}"))?;
    Ok(format!("{major}.{minor}.{patch}"))
}

pub(in crate::command) fn validate_runner_version(version: &str) -> Result<(), String> {
    // Shared with release-validate so Runner application version bounds have one source of truth.
    let [major, minor, patch] = version_numbers(version)?;
    if major > u64::from(u8::MAX) || minor > u64::from(u8::MAX) || patch > u64::from(u16::MAX) {
        return Err(format!(
            "Runner version {version} exceeds the supported application version bounds"
        ));
    }
    Ok(())
}

fn latest_release_tag(prism: &Path) -> Option<String> {
    let tags = capture(prism, "git", &["tag", "--list", "v*", "--sort=-v:refname"]).ok()?;
    for tag in tags.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let Some(version) = tag.strip_prefix('v') else {
            continue;
        };
        if version_numbers(version).is_err() {
            continue;
        }
        if capture(prism, "git", &["merge-base", "--is-ancestor", tag, "HEAD"]).is_ok() {
            return Some(tag.to_owned());
        }
    }
    None
}

fn crate_dir_changed_since(prism: &Path, baseline: &str, dir: &str) -> Result<bool, String> {
    let args = if dir.is_empty() {
        vec!["diff", "--quiet", baseline, "HEAD"]
    } else {
        vec!["diff", "--quiet", baseline, "HEAD", "--", dir]
    };
    let output = std::process::Command::new("git")
        .current_dir(prism)
        .args(args)
        .output()
        .map_err(|error| format!("git diff: {error}"))?;
    match output.status.code() {
        Some(0) => Ok(false),
        Some(1) => Ok(true),
        _ => Err(format!(
            "git diff failed for {dir}: {}",
            String::from_utf8_lossy(&output.stderr).trim_end()
        )),
    }
}

fn ordered_crates(prism: &Path, metadata: &Metadata) -> Result<Vec<CrateVersionChange>, String> {
    let packages: BTreeMap<_, _> = metadata
        .publishable()
        .map(|package| (package.name.as_str(), package))
        .collect();
    let mut pending = BTreeMap::new();
    for package in packages.values() {
        let mut dependencies = BTreeSet::new();
        for dependency in &package.dependencies {
            let Some(member) = packages.get(dependency.name.as_str()) else {
                continue;
            };
            if let Some(path) = &dependency.path {
                let expected = member
                    .manifest_path
                    .parent()
                    .ok_or("Workspace member has no manifest directory")?;
                if canonical(path)? != canonical(expected)? {
                    return Err(format!(
                        "{} uses a different path for workspace crate {}",
                        package.name, dependency.name
                    ));
                }
                if dependency.req == "*" {
                    if dependency.kind.as_deref() == Some("dev") {
                        // Cargo removes unversioned path dev-dependencies from packages.
                        continue;
                    }
                    return Err(format!(
                        "{} requires a registry version for path dependency {}",
                        package.name, dependency.name
                    ));
                }
            } else if dependency
                .registry
                .as_deref()
                .into_iter()
                .chain(dependency.source.as_deref())
                .any(|source| {
                    !matches!(
                        source,
                        "registry+https://github.com/rust-lang/crates.io-index"
                            | "https://github.com/rust-lang/crates.io-index"
                            | "sparse+https://index.crates.io/"
                    )
                })
            {
                continue;
            }
            dependencies.insert(dependency.name.clone());
        }
        let release = CrateVersionChange {
            name: package.name.clone(),
            manifest_path: metadata.relative_manifest(package)?,
            current_version: package.version.clone(),
            next_version: next_patch(&package.version)?,
            dependencies: dependencies.into_iter().collect(),
        };
        pending.insert(release.name.clone(), release);
    }

    let mut ordered = Vec::new();
    while !pending.is_empty() {
        let ready = pending
            .values()
            .find(|package| {
                package
                    .dependencies
                    .iter()
                    .all(|name| !pending.contains_key(name))
            })
            .map(|package| package.name.clone())
            .ok_or("Crates.io release dependencies contain a cycle")?;
        ordered.push(
            pending
                .remove(&ready)
                .ok_or("Release package disappeared")?,
        );
    }

    if let Some(baseline) = latest_release_tag(prism) {
        let mut bumped = BTreeSet::from([PRISM_RUNTIME.to_owned()]);
        for package in &mut ordered {
            if package.name == PRISM_RUNTIME {
                continue;
            }
            let dir = package
                .manifest_path
                .rsplit_once('/')
                .map_or("", |(parent, _)| parent);
            let changed = crate_dir_changed_since(prism, &baseline, dir)?;
            let dep_bumped = package.dependencies.iter().any(|dep| bumped.contains(dep));
            if changed || dep_bumped {
                bumped.insert(package.name.clone());
            } else {
                package.next_version = package.current_version.clone();
            }
        }
    }
    Ok(ordered)
}

pub(super) fn current_prism_version(prism: &Path) -> Result<String, String> {
    let source = read_manifest_source(&prism.join(ROOT_MANIFEST))?;
    let document = parse_manifest(&source, ROOT_MANIFEST)?;
    Ok(required_version(document.get_ref(), false)?.1.to_owned())
}

pub(super) fn plan(
    prism: &Path,
    runner: &Path,
    prism_base_commit: String,
    runner_base_commit: String,
    publish_runner_crates: bool,
) -> Result<ReleasePlan, String> {
    let (prism_metadata, runner_metadata) = thread::scope(|scope| {
        let prism_metadata = scope.spawn(|| Metadata::read(prism));
        let runner_metadata = Metadata::read(runner);
        let prism_metadata = prism_metadata
            .join()
            .map_err(|_| "Prism workspace discovery stopped unexpectedly")??;
        Ok::<_, String>((prism_metadata, runner_metadata?))
    })?;
    let crates = ordered_crates(prism, &prism_metadata)?;
    let prism_version = crates
        .iter()
        .find(|package| package.name == PRISM_RUNTIME && package.manifest_path == ROOT_MANIFEST)
        .ok_or("Prism is missing its publishable root package")?
        .next_version
        .clone();
    let runner_version = next_runner_version(runner)?;
    let runner_crates = if publish_runner_crates {
        runner_crates::plan(runner, prism)?
    } else {
        Vec::new()
    };
    let plan = ReleasePlan {
        prism_base_commit,
        runner_base_commit,
        runner_remote_base: None,
        prism_version,
        runner_version,
        crates,
        runner_crates,
        runner_sha2: plan_runner_sha2(runner, &prism_metadata)?,
        requires_prism_runtime: false,
        include_prism_runtime: false,
        reuse_prism_from: None,
        prism_mode: None,
        skip_prism_crates: false,
        no_wait: false,
    };
    // Validate both sets of edits before the operation can change either repository.
    prism_updates(
        prism,
        &prism_metadata,
        &plan,
        plan.published_runner_base(None),
    )?;
    runner_updates(runner, &runner_metadata, &plan)?;
    Ok(plan)
}

pub(super) fn next_runner_version(root: &Path) -> Result<String, String> {
    let source = read_manifest_source(&root.join(ROOT_MANIFEST))?;
    let document = parse_manifest(&source, ROOT_MANIFEST)?;
    let version = next_patch(required_version(document.get_ref(), true)?.1)?;
    validate_runner_version(&version)?;
    Ok(version)
}

fn read_manifest_source(path: &Path) -> Result<String, String> {
    let source =
        fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))?;
    parse_manifest(&source, &path.display().to_string())?;
    Ok(source)
}

fn parse_manifest<'a>(source: &'a str, label: &str) -> Result<Spanned<DeTable<'a>>, String> {
    DeTable::parse(source).map_err(|error| format!("{label}: {error}"))
}

fn table<'a, 'src>(parent: &'a DeTable<'src>, name: &str) -> Option<&'a DeTable<'src>> {
    parent.get(name)?.get_ref().as_table()
}

fn runner_sha2_item<'a, 'src>(root: &'a DeTable<'src>) -> Option<&'a Spanned<DeValue<'src>>> {
    let workspace = table(root, "workspace")?;
    let dependency = table(workspace, "dependencies")?.get("sha2")?;
    let Some(settings) = dependency.get_ref().as_table() else {
        return Some(dependency);
    };
    if settings.get("path").is_some()
        || settings.get("git").is_some()
        || settings
            .get("package")
            .and_then(|item| item.get_ref().as_str())
            .is_some_and(|package| package != "sha2")
        || settings
            .get("registry")
            .and_then(|item| item.get_ref().as_str())
            .is_some_and(|registry| registry != "crates-io")
    {
        return None;
    }
    settings.get("version")
}

fn plan_runner_sha2(runner: &Path, prism: &Metadata) -> Result<Option<RunnerSha2Change>, String> {
    let Some(new) = prism
        .publishable()
        .find(|package| package.name == "bonsai-native-hash")
        .and_then(|package| {
            package.dependencies.iter().find(|dependency| {
                dependency.name == "sha2"
                    && dependency.kind.is_none()
                    && dependency.source.as_deref()
                        == Some("registry+https://github.com/rust-lang/crates.io-index")
            })
        })
        .and_then(|dependency| dependency.req.strip_prefix('='))
    else {
        return Ok(None);
    };
    version_numbers(new)?;
    let source = read_manifest_source(&runner.join(ROOT_MANIFEST))?;
    let manifest = parse_manifest(&source, ROOT_MANIFEST)?;
    let old = runner_sha2_item(manifest.get_ref())
        .and_then(|item| item.get_ref().as_str())
        .and_then(|requirement| requirement.strip_prefix('='))
        .ok_or("Expected an exact Runner workspace sha2 pin from crates.io")?;
    version_numbers(old)?;
    Ok((old != new).then(|| RunnerSha2Change {
        old: old.to_owned(),
        new: new.to_owned(),
    }))
}

fn package_version<'a, 'src>(
    root: &'a DeTable<'src>,
    workspace: bool,
) -> Option<&'a Spanned<DeValue<'src>>> {
    let mut scope = root;
    if workspace {
        scope = table(scope, "workspace")?;
    }
    table(scope, "package")?.get("version")
}

fn required_version<'a, 'src>(
    root: &'a DeTable<'src>,
    workspace: bool,
) -> Result<(&'a Spanned<DeValue<'src>>, &'a str), String> {
    package_version(root, workspace)
        .and_then(|item| item.get_ref().as_str().map(|value| (item, value)))
        .ok_or_else(|| {
            format!(
                "Missing {}package.version string",
                if workspace { "workspace." } else { "" }
            )
        })
}

struct Edit {
    span: Range<usize>,
    value: String,
}

fn edit_value(item: &Spanned<DeValue<'_>>, current: &str, version: &str, edits: &mut Vec<Edit>) {
    if current != version {
        edits.push(Edit {
            span: item.span(),
            value: version.to_owned(),
        });
    }
}

fn edit_package(
    root: &DeTable<'_>,
    workspace: bool,
    old: &str,
    new: &str,
    edits: &mut Vec<Edit>,
) -> Result<(), String> {
    let (item, current) = required_version(root, workspace)?;
    if current != old && current != new {
        return Err(format!("Expected version {old} or {new}, found {current}"));
    }
    edit_value(item, current, new, edits);
    Ok(())
}

fn edit_runner_sha2(
    root: &DeTable<'_>,
    change: &RunnerSha2Change,
    edits: &mut Vec<Edit>,
) -> Result<(), String> {
    version_numbers(&change.old)?;
    version_numbers(&change.new)?;
    let (item, current) = runner_sha2_item(root)
        .and_then(|item| item.get_ref().as_str().map(|value| (item, value)))
        .ok_or("Missing Runner workspace sha2 pin")?;
    let old = format!("={}", change.old);
    let new = format!("={}", change.new);
    if current != old && current != new {
        return Err(format!(
            "Expected Runner sha2 pin {old} or {new}, found {current}"
        ));
    }
    edit_value(item, current, &new, edits);
    Ok(())
}

fn rewrite(mut source: String, mut edits: Vec<Edit>) -> Result<String, String> {
    edits.sort_unstable_by_key(|edit| std::cmp::Reverse(edit.span.start));
    for Edit { span, value } in edits {
        let raw = source.get(span.clone()).ok_or("Invalid TOML value span")?;
        let delimiter = ["\"\"\"", "'''", "\"", "'"]
            .into_iter()
            .find(|delimiter| raw.starts_with(delimiter) && raw.ends_with(delimiter))
            .ok_or("TOML version is missing its string delimiters")?;
        source.replace_range(span, &format!("{delimiter}{value}{delimiter}"));
    }
    // Validate the resulting manifest even when it used less common TOML string forms.
    DeTable::parse(&source).map_err(|error| error.to_string())?;
    Ok(source)
}

fn edit_dependency_group(
    group: &DeTable<'_>,
    versions: &BTreeMap<&str, &str>,
    include_paths: bool,
    preserve_caret: bool,
    edits: &mut Vec<Edit>,
) {
    for (name, item) in group {
        let settings = item.get_ref().as_table();
        let actual_name = settings
            .and_then(|settings| {
                settings
                    .get("package")
                    .and_then(|pkg| pkg.get_ref().as_str())
            })
            .unwrap_or_else(|| name.get_ref().as_ref());
        let Some(new) = versions.get(actual_name) else {
            continue;
        };
        let version = if let Some(settings) = settings {
            if settings.get("git").is_some()
                || (!include_paths && settings.get("path").is_some())
                || settings
                    .get("registry")
                    .and_then(|reg| reg.get_ref().as_str())
                    .is_some_and(|registry| registry != "crates-io")
            {
                continue;
            }
            settings.get("version")
        } else {
            Some(item)
        };
        if let Some((item, current)) =
            version.and_then(|item| item.get_ref().as_str().map(|value| (item, value)))
        {
            let replacement = if preserve_caret && !current.starts_with('=') {
                (*new).to_owned()
            } else {
                format!("={new}")
            };
            edit_value(item, current, &replacement, edits);
        }
    }
}

fn edit_dependencies(
    root: &DeTable<'_>,
    versions: &BTreeMap<&str, &str>,
    include_paths: bool,
    preserve_caret: bool,
    edits: &mut Vec<Edit>,
) {
    let targets = table(root, "target")
        .into_iter()
        .flat_map(|target_map| target_map.iter())
        .filter_map(|(_, target)| target.get_ref().as_table());
    for scope in std::iter::once(root).chain(targets) {
        for group in DEPENDENCY_GROUPS {
            if let Some(group) = table(scope, group) {
                edit_dependency_group(group, versions, include_paths, preserve_caret, edits);
            }
        }
    }
    for (section, name) in [("workspace", "dependencies"), ("patch", "crates-io")] {
        if let Some(group) = table(root, section).and_then(|section| table(section, name)) {
            edit_dependency_group(group, versions, include_paths, preserve_caret, edits);
        }
    }
}

fn versions(plan: &ReleasePlan) -> BTreeMap<&str, &str> {
    plan.crates
        .iter()
        .map(|package| (package.name.as_str(), package.next_version.as_str()))
        .collect()
}

fn prism_versions(plan: &ReleasePlan) -> BTreeMap<&str, &str> {
    let mut map = versions(plan);
    for crate_change in &plan.runner_crates {
        map.insert(
            crate_change.name.as_str(),
            crate_change.next_version.as_str(),
        );
    }
    map
}

type ManifestUpdates = BTreeMap<String, String>;

fn prism_updates(
    root: &Path,
    metadata: &Metadata,
    plan: &ReleasePlan,
    runner_revision: &str,
) -> Result<ManifestUpdates, String> {
    let mut packages = BTreeMap::new();
    let mut workspace_release = None;
    for package in metadata.publishable() {
        let actual = metadata.relative_manifest(package)?;
        let release = plan
            .crates
            .iter()
            .find(|release| release.name == package.name && release.manifest_path == actual)
            .ok_or_else(|| format!("Unplanned Prism workspace crate {}", package.name))?;
        if package.version != release.current_version && package.version != release.next_version {
            return Err(format!(
                "{} has unexpected version {}",
                package.name, package.version
            ));
        }
        let source = read_manifest_source(&root.join(&actual))?;
        let document = parse_manifest(&source, &actual)?;
        if package_version(document.get_ref(), false)
            .and_then(|version| version.get_ref().as_table())
            .and_then(|version| version.get("workspace"))
            .and_then(|workspace| workspace.get_ref().as_bool())
            == Some(true)
        {
            let bump = (
                release.current_version.as_str(),
                release.next_version.as_str(),
            );
            if workspace_release
                .replace(bump)
                .is_some_and(|previous| previous != bump)
            {
                return Err("Inconsistent inherited Prism release versions".into());
            }
        } else {
            packages.insert(
                actual,
                (
                    release.current_version.as_str(),
                    release.next_version.as_str(),
                ),
            );
        }
    }
    if metadata.publishable().count() != plan.crates.len() {
        return Err("Prism publishable package inventory changed".into());
    }
    let runtime = plan
        .crates
        .iter()
        .find(|package| package.name == PRISM_RUNTIME && package.next_version == plan.prism_version)
        .ok_or("Missing planned Prism runtime version")?;
    let server = metadata
        .packages
        .iter()
        .find(|package| package.name == PRISM_SERVER)
        .ok_or("Missing Prism server package")?;
    packages.insert(
        metadata.relative_manifest(server)?,
        (&runtime.current_version, &runtime.next_version),
    );

    let versions = prism_versions(plan);
    let mut updates = BTreeMap::new();
    for manifest in metadata.manifests()? {
        let source = read_manifest_source(&root.join(&manifest))?;
        let document = parse_manifest(&source, &manifest)?;
        let root_table = document.get_ref();
        let mut edits = Vec::new();
        if let Some((old, new)) = packages.get(&manifest) {
            edit_package(root_table, false, old, new, &mut edits)?;
        }
        if manifest == ROOT_MANIFEST
            && let Some((old, new)) = workspace_release
        {
            edit_package(root_table, true, old, new, &mut edits)?;
        }
        edit_dependencies(root_table, &versions, true, false, &mut edits);
        if manifest == ROOT_MANIFEST {
            edit_git_rev_pins(
                root_table,
                super::RUNNER,
                &PRISM_WINDOWS_CRATES,
                runner_revision,
                &mut edits,
            )?;
        }
        if !edits.is_empty() {
            updates.insert(manifest, rewrite(source, edits)?);
        }
    }
    Ok(updates)
}

fn edit_git_rev_pins_in_group(
    group: &DeTable<'_>,
    repository: &str,
    packages: &[&str],
    new_rev: &str,
    edits: &mut Vec<Edit>,
) -> Result<(), String> {
    if !super::is_lower_hex(new_rev, 40) {
        return Err(format!(
            "Expected 40-hex git rev for {repository}, got {new_rev}"
        ));
    }
    for (name, item) in group {
        let Some(settings) = item.get_ref().as_table() else {
            continue;
        };
        let actual_name = settings
            .get("package")
            .and_then(|pkg| pkg.get_ref().as_str())
            .unwrap_or_else(|| name.get_ref().as_ref());
        if !packages.contains(&actual_name) {
            continue;
        }
        let Some(git_url) = settings.get("git").and_then(|git| git.get_ref().as_str()) else {
            continue;
        };
        if git_url.strip_prefix("https://github.com/") != Some(repository) {
            return Err(format!(
                "Git dependency {actual_name} must use https://github.com/{repository}."
            ));
        }
        let Some((rev_item, current)) = settings
            .get("rev")
            .and_then(|item| item.get_ref().as_str().map(|value| (item, value)))
            .filter(|(_, value)| super::is_lower_hex(value, 40))
        else {
            return Err(format!(
                "Git dependency {actual_name} on {git_url} must pin a full commit."
            ));
        };
        edit_value(rev_item, current, new_rev, edits);
    }
    Ok(())
}

fn edit_git_rev_pins(
    root: &DeTable<'_>,
    repository: &str,
    packages: &[&str],
    new_rev: &str,
    edits: &mut Vec<Edit>,
) -> Result<(), String> {
    for group in DEPENDENCY_GROUPS {
        if let Some(group) = table(root, group) {
            edit_git_rev_pins_in_group(group, repository, packages, new_rev, edits)?;
        }
    }
    for (section, name) in [("workspace", "dependencies"), ("patch", "crates-io")] {
        if let Some(group) = table(root, section).and_then(|section| table(section, name)) {
            edit_git_rev_pins_in_group(group, repository, packages, new_rev, edits)?;
        }
    }
    Ok(())
}

pub(super) fn verify_prism_git_pins(runner: &Path, revision: &str) -> Result<(), String> {
    let source = read_manifest_source(&runner.join(ROOT_MANIFEST))?;
    let document = parse_manifest(&source, ROOT_MANIFEST)?;
    let root = document.get_ref();
    for (section, name) in [("workspace", "dependencies"), ("patch", "crates-io")] {
        let group = table(root, section).and_then(|section| table(section, name));
        for package in RUNNER_PRISM_CRATES {
            let entry = group.and_then(|group| table(group, package));
            let field = |key: &str| entry?.get(key)?.get_ref().as_str();
            if field("git") != Some("https://github.com/symbiogenesis/prism-inference")
                || field("rev") != Some(revision)
                || field("package").is_some_and(|actual| actual != package)
            {
                return Err(format!(
                    "{ROOT_MANIFEST}: [{section}.{name}] {package} must pin Prism {revision}."
                ));
            }
        }
    }
    Ok(())
}

pub(super) fn edit_runner_prism_pins(
    runner: &Path,
    prism_revision: &str,
) -> Result<Vec<String>, String> {
    let manifest_path = runner.join(ROOT_MANIFEST);
    let source = read_manifest_source(&manifest_path)?;
    let updated = {
        let document = parse_manifest(&source, ROOT_MANIFEST)?;
        let mut edits = Vec::new();
        edit_git_rev_pins(
            document.get_ref(),
            super::PRISM,
            &RUNNER_PRISM_CRATES,
            prism_revision,
            &mut edits,
        )?;
        if edits.is_empty() {
            return Ok(Vec::new());
        }
        drop(document);
        rewrite(source, edits)?
    };
    fs::write(&manifest_path, updated)
        .map_err(|error| format!("{}: {error}", manifest_path.display()))?;
    Ok(vec![ROOT_MANIFEST.to_owned()])
}

fn runner_updates(
    root: &Path,
    metadata: &Metadata,
    plan: &ReleasePlan,
) -> Result<ManifestUpdates, String> {
    validate_runner_version(&plan.runner_version)?;
    let versions = prism_versions(plan);
    let mut updates = BTreeMap::new();
    for manifest in metadata.manifests()? {
        let source = read_manifest_source(&root.join(&manifest))?;
        let document = parse_manifest(&source, &manifest)?;
        let root_table = document.get_ref();
        let mut edits = Vec::new();
        if manifest == ROOT_MANIFEST {
            let (item, current) = required_version(root_table, true)?;
            if current != plan.runner_version && next_patch(current)? != plan.runner_version {
                return Err(format!("Unexpected Runner workspace version {current}"));
            }
            edit_value(item, current, &plan.runner_version, &mut edits);
            if let Some(sha2) = &plan.runner_sha2 {
                edit_runner_sha2(root_table, sha2, &mut edits)?;
            }
        }
        edit_dependencies(
            root_table,
            &versions,
            false,
            manifest != ROOT_MANIFEST,
            &mut edits,
        );
        if !edits.is_empty() {
            updates.insert(manifest, rewrite(source, edits)?);
        }
    }
    Ok(updates)
}

fn write_updates(root: &Path, updates: ManifestUpdates) -> Result<Vec<String>, String> {
    let mut changed = Vec::new();
    for (manifest, content) in updates {
        let path = root.join(&manifest);
        fs::write(&path, content).map_err(|error| format!("{}: {error}", path.display()))?;
        changed.push(manifest);
    }
    Ok(changed)
}

pub(super) fn edit_prism(
    root: &Path,
    plan: &ReleasePlan,
    runner_revision: &str,
) -> Result<Vec<String>, String> {
    let updates = prism_updates(root, &Metadata::read(root)?, plan, runner_revision)?;
    write_updates(root, updates)
}

pub(super) fn edit_runner(root: &Path, plan: &ReleasePlan) -> Result<Vec<String>, String> {
    write_updates(root, runner_updates(root, &Metadata::read(root)?, plan)?)
}

pub(super) fn edit_runner_crates(
    root: &Path,
    changes: &[&RunnerCrateChange],
) -> Result<Vec<String>, String> {
    let metadata = Metadata::read(root)?;
    let versions: BTreeMap<&str, &str> = changes
        .iter()
        .map(|change| (change.name.as_str(), change.next_version.as_str()))
        .collect();
    let mut packages = BTreeMap::new();
    for change in changes {
        if change.current_version != change.next_version {
            packages.insert(
                change.manifest_path.as_str(),
                (
                    change.current_version.as_str(),
                    change.next_version.as_str(),
                ),
            );
        }
    }
    let mut updates = BTreeMap::new();
    for manifest in metadata.manifests()? {
        let source = read_manifest_source(&root.join(&manifest))?;
        let document = parse_manifest(&source, &manifest)?;
        let root_table = document.get_ref();
        let mut edits = Vec::new();
        if let Some((old, new)) = packages.get(manifest.as_str()) {
            edit_package(root_table, false, old, new, &mut edits)?;
        }
        edit_dependencies(
            root_table,
            &versions,
            manifest == ROOT_MANIFEST,
            manifest != ROOT_MANIFEST,
            &mut edits,
        );
        if !edits.is_empty() {
            updates.insert(manifest, rewrite(source, edits)?);
        }
    }
    write_updates(root, updates)
}

pub(super) fn verify_runner_source(root: &Path, plan: &ReleasePlan) -> Result<(), String> {
    let source = read_manifest_source(&root.join(ROOT_MANIFEST))?;
    let document = parse_manifest(&source, ROOT_MANIFEST)?;
    let (_, current) = required_version(document.get_ref(), true)?;
    if next_patch(current)? != plan.runner_version {
        return Err(format!("Unexpected Runner workspace version {current}"));
    }
    runner_updates(root, &Metadata::read(root)?, plan)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edits_only_the_reviewed_runner_workspace_sha2_pin() -> Result<(), String> {
        let input = concat!(
            "[workspace.dependencies]\n",
            "sha2 = { version = '=0.11.2', default-features = false }\n",
            "[dev-dependencies]\n",
            "sha2 = '=0.11.2'\n",
        );
        let document = parse_manifest(input, "test")?;
        let change = RunnerSha2Change {
            old: "0.11.2".into(),
            new: "0.11.1".into(),
        };
        let mut edits = Vec::new();
        edit_runner_sha2(document.get_ref(), &change, &mut edits)?;
        assert_eq!(
            rewrite(input.to_owned(), edits)?,
            input.replacen("0.11.2", "0.11.1", 1)
        );
        let unrelated_src = input.replace("0.11.2", "0.11.3");
        let unrelated = parse_manifest(&unrelated_src, "test")?;
        assert!(edit_runner_sha2(unrelated.get_ref(), &change, &mut Vec::new()).is_err());
        Ok(())
    }

    #[test]
    fn edits_only_the_selected_toml_values() -> Result<(), String> {
        let original = concat!(
            "[package]\r\nversion = '0.1.9' # release version\r\n",
            "[workspace.dependencies]\r\n",
            "bonsai-ternary = { version = \"=0.1.9\", path = 'tools/ternary' }\r\n",
            "bonsai-windows-process = '=0.1.9'\r\n",
            "[target.'cfg(windows)'.build-dependencies.alias]\r\n",
            "package = 'bonsai-ternary'\r\nversion = '0.1.9' # pin\r\n",
            "[dev-dependencies]\r\nbonsai-ternary.workspace = true\r\n",
            "[patch.crates-io]\r\nbonsai-ternary = { path = 'tools/ternary' }\r\n",
        );
        let document = parse_manifest(original, "test")?;
        let mut edits = Vec::new();
        edit_package(document.get_ref(), false, "0.1.9", "0.1.10", &mut edits)?;
        edit_dependencies(
            document.get_ref(),
            &BTreeMap::from([("bonsai-ternary", "0.1.10")]),
            true,
            false,
            &mut edits,
        );
        assert_eq!(edits.len(), 3);
        assert_eq!(
            rewrite(original.to_owned(), edits)?,
            original
                .replace("'0.1.9' # release", "'0.1.10' # release")
                .replace("\"=0.1.9\"", "\"=0.1.10\"")
                .replace("'0.1.9' # pin", "'=0.1.10' # pin")
        );
        Ok(())
    }

    #[test]
    fn runner_repins_registry_dependencies_and_retains_local_forks() -> Result<(), String> {
        let original = concat!(
            "[dependencies]\n",
            "bonsai-ternary = '=0.1.9'\n",
            "fork = { package = 'bonsai-ternary', path = 'fork', version = '=0.1.9' }\n",
        );
        let document = parse_manifest(original, "test")?;
        let mut edits = Vec::new();
        edit_dependencies(
            document.get_ref(),
            &BTreeMap::from([("bonsai-ternary", "0.1.10")]),
            false,
            false,
            &mut edits,
        );
        assert_eq!(edits.len(), 1);
        assert_eq!(
            rewrite(original.to_owned(), edits)?,
            original.replace("bonsai-ternary = '=0.1.9'", "bonsai-ternary = '=0.1.10'")
        );
        Ok(())
    }

    #[test]
    fn runner_preserves_caret_requirement_in_member_manifest() -> Result<(), String> {
        let original = concat!(
            "[dependencies]\n",
            "bonsai-native-hash = \"0.1.17\"\n",
            "bonsai-ternary = \"=0.1.9\"\n",
        );
        let document = parse_manifest(original, "test")?;
        let mut edits = Vec::new();
        edit_dependencies(
            document.get_ref(),
            &BTreeMap::from([
                ("bonsai-native-hash", "0.1.18"),
                ("bonsai-ternary", "0.1.10"),
            ]),
            false,
            true,
            &mut edits,
        );
        assert_eq!(edits.len(), 2);
        assert_eq!(
            rewrite(original.to_owned(), edits)?,
            original
                .replace("\"0.1.17\"", "\"0.1.18\"")
                .replace("\"=0.1.9\"", "\"=0.1.10\"")
        );
        Ok(())
    }

    #[test]
    fn increments_only_stable_patch_versions() {
        assert_eq!(next_patch("0.1.9"), Ok("0.1.10".into()));
        for invalid in ["0.1", "0.01.1", "0.1.2-rc1", "0.1.18446744073709551615"] {
            assert!(next_patch(invalid).is_err(), "{invalid}");
        }
    }

    #[test]
    fn runner_version_matches_windows_release_bounds() -> Result<(), String> {
        validate_runner_version(&next_patch("0.3.13")?)?;
        validate_runner_version(&next_patch("255.255.65534")?)?;
        for base in ["256.255.65534", "255.256.65534", "255.255.65535"] {
            assert!(
                validate_runner_version(&next_patch(base)?).is_err(),
                "{base}"
            );
        }
        Ok(())
    }

    #[test]
    fn prism_versions_includes_runner_crates_for_pin_updates() -> Result<(), String> {
        let plan = ReleasePlan {
            prism_base_commit: "a".repeat(40),
            runner_base_commit: "b".repeat(40),
            runner_remote_base: None,
            prism_version: "0.1.50".into(),
            runner_version: "0.3.31".into(),
            crates: vec![CrateVersionChange {
                name: "prism-inference".into(),
                manifest_path: "Cargo.toml".into(),
                current_version: "0.1.49".into(),
                next_version: "0.1.50".into(),
                dependencies: Vec::new(),
            }],
            runner_crates: vec![RunnerCrateChange {
                name: "bonsai-windows-credentials".into(),
                manifest_path: "src/windows-credentials/Cargo.toml".into(),
                current_version: "0.1.13".into(),
                next_version: "0.1.14".into(),
                publish: true,
            }],
            runner_sha2: None,
            requires_prism_runtime: false,
            include_prism_runtime: false,
            reuse_prism_from: None,
            prism_mode: None,
            skip_prism_crates: false,
            no_wait: false,
        };
        let prism_map = prism_versions(&plan);
        assert_eq!(prism_map.get("prism-inference"), Some(&"0.1.50"));
        assert_eq!(prism_map.get("bonsai-windows-credentials"), Some(&"0.1.14"));
        let runner_map = versions(&plan);
        assert!(!runner_map.contains_key("bonsai-windows-credentials"));

        let prism_toml = concat!(
            "[workspace.dependencies]\n",
            "bonsai-windows-credentials = \"=0.1.13\"\n",
        );
        let doc = parse_manifest(prism_toml, "test")?;
        let mut edits = Vec::new();
        edit_dependencies(doc.get_ref(), &prism_map, true, false, &mut edits);
        assert_eq!(
            rewrite(prism_toml.to_owned(), edits)?,
            "[workspace.dependencies]\nbonsai-windows-credentials = \"=0.1.14\"\n"
        );
        Ok(())
    }

    #[test]
    fn prism_reuse_requires_all_workspace_and_patch_revisions() -> Result<(), String> {
        let scratch = crate::impact::workspace::ScratchDir::new("PrismPins")?;
        let revision = "a".repeat(40);
        let pins = RUNNER_PRISM_CRATES.map(|name| format!(
            "{name} = {{ git = \"https://github.com/symbiogenesis/prism-inference\", rev = \"{revision}\" }}\n"
        )).concat();
        let check = |deps: &str, patches: &str| {
            fs::write(
                scratch.path().join(ROOT_MANIFEST),
                format!("[workspace.dependencies]\n{deps}\n[patch.crates-io]\n{patches}"),
            )
            .map_err(|e| e.to_string())?;
            verify_prism_git_pins(scratch.path(), &revision)
        };
        check(&pins, &pins)?;
        let stale = pins.replacen(&revision, &"b".repeat(40), 1);
        assert!(check(&pins, &stale).is_err());
        assert!(check(&stale, &pins).is_err());
        assert!(check(&pins, "").is_err());
        assert!(check(&pins, &pins.replace("inference", "inference-copy")).is_err());
        Ok(())
    }

    #[test]
    fn refuses_to_repin_lookalike_git_sources_and_floating_revisions() -> Result<(), String> {
        let pin = "a".repeat(40);
        let url = "https://github.com/symbiogenesis/prism-inference";
        let manifest =
            format!("[workspace.dependencies]\nbonsai-gguf = {{ git = '{url}', rev = '{pin}' }}\n");
        for invalid in [
            manifest.replace("github.com", "example.invalid"),
            manifest.replace(url, &format!("{url}-fork")),
            manifest.replace(&pin, "main"),
            manifest.replace(&pin, "abcdef0"),
        ] {
            let doc = parse_manifest(&invalid, "test")?;
            let mut edits = Vec::new();
            assert!(
                edit_git_rev_pins(
                    doc.get_ref(),
                    super::super::PRISM,
                    &RUNNER_PRISM_CRATES,
                    &"b".repeat(40),
                    &mut edits,
                )
                .is_err()
            );
            assert!(edits.is_empty());
        }
        Ok(())
    }

    #[test]
    fn edits_git_rev_pins_across_workspace_and_patch_tables() -> Result<(), String> {
        let rev1 = "a".repeat(40);
        let rev2 = "b".repeat(40);
        let manifest = format!(
            "[workspace.dependencies]\n\
             bonsai-gguf = {{ git = \"https://github.com/symbiogenesis/prism-inference\", rev = \"{rev1}\", default-features = false }}\n\
             bonsai-ternary = {{ git = \"https://github.com/symbiogenesis/prism-inference\", rev = \"{rev1}\" }}\n\
             [patch.crates-io]\n\
             bonsai-ternary = {{ git = \"https://github.com/symbiogenesis/prism-inference\", rev = \"{rev1}\" }}\n"
        );
        let doc = parse_manifest(&manifest, "test")?;
        let mut edits = Vec::new();
        edit_git_rev_pins(
            doc.get_ref(),
            "symbiogenesis/prism-inference",
            &RUNNER_PRISM_CRATES,
            &rev2,
            &mut edits,
        )?;
        assert_eq!(edits.len(), 3);
        let updated = rewrite(manifest, edits)?;
        assert!(!updated.contains(&rev1));
        assert_eq!(updated.matches(&rev2).count(), 3);
        Ok(())
    }
}
