//! Locked source notice selection and exact immutable upstream fallback policy.
use super::{Result, bytes, path, read_json, resolve, text};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde_json::{Value, json};
use std::fmt::Write as _;
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
};

fn notice_name(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    [
        "LICENSE",
        "LICENCE",
        "COPYING",
        "COPYRIGHT",
        "NOTICE",
        "AUTHORS",
    ]
    .into_iter()
    .any(|prefix| {
        upper
            .strip_prefix(prefix)
            .is_some_and(|suffix| suffix.is_empty() || suffix.starts_with(['.', '_', '-']))
    }) || [
        "HACK-REGULAR.TXT",
        "UFL.TXT",
        "OFL.TXT",
        "EMOJI-ICON-FONT-MIT-LICENSE.TXT",
        "EGUI-ICONS.TXT",
    ]
    .contains(&upper.as_str())
}

fn decoded(bytes: &[u8]) -> Result<String> {
    if bytes.starts_with(&[0xff, 0xfe, 0, 0]) || bytes.starts_with(&[0, 0, 0xfe, 0xff]) {
        if bytes.len() % 4 != 0 {
            return Err("Invalid UTF-32 notice extent.".into());
        }
        let little = bytes[0] == 0xff;
        return bytes[4..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|unit| {
                let scalar = if little {
                    u32::from_le_bytes(*unit)
                } else {
                    u32::from_be_bytes(*unit)
                };
                char::from_u32(scalar).ok_or_else(|| "Invalid UTF-32 notice scalar.".into())
            })
            .collect();
    }
    if bytes.starts_with(&[0xff, 0xfe]) || bytes.starts_with(&[0xfe, 0xff]) {
        let little = bytes[0] == 0xff;
        if bytes.len() % 2 != 0 {
            return Err("Invalid UTF-16 notice extent.".into());
        }
        let units: Vec<_> = bytes[2..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| {
                if little {
                    u16::from_le_bytes([b[0], b[1]])
                } else {
                    u16::from_be_bytes([b[0], b[1]])
                }
            })
            .collect();
        String::from_utf16(&units).map_err(|error| error.to_string())
    } else {
        String::from_utf8(
            bytes
                .strip_prefix(&[0xef, 0xbb, 0xbf])
                .unwrap_or(bytes)
                .to_vec(),
        )
        .map_err(|error| error.to_string())
    }
}

fn git_source_revision<'a>(source: &'a str, upstream: &str) -> Result<Option<&'a str>> {
    let Some(rest) = source.strip_prefix("git+https://github.com/") else {
        return Ok(None);
    };
    let Some((repo_part, commit)) = rest.split_once('#') else {
        return Err("Missing commit hash in Git source provenance.".into());
    };
    let repo_path = repo_part
        .split('?')
        .next()
        .unwrap_or(repo_part)
        .trim_end_matches('/');
    let normalized = repo_path.strip_suffix(".git").unwrap_or(repo_path);
    if !normalized.eq_ignore_ascii_case(upstream) {
        return Err("Git source repository does not match declared repository provenance.".into());
    }
    if !crate::identity::is_lower_hex(commit, 40) {
        return Err("Missing notices require exact 40-hex Git source commit.".into());
    }
    Ok(Some(commit))
}

pub(super) fn provenance(value: &Value) -> Result<Value> {
    let repository = text(value, "repository")?;
    let rest = repository
        .strip_prefix("https://github.com/")
        .ok_or("Missing notices require reviewed GitHub repository provenance.")?
        .trim_end_matches('/');
    if rest.contains(['\r', '\n', '?', '#']) {
        return Err("Invalid upstream notice repository.".into());
    }
    let parts: Vec<_> = rest.split('/').collect();
    let valid = |name: &str| {
        !name.is_empty()
            && name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
    };
    if parts.len() < 2
        || !valid(parts[0])
        || !valid(parts[1])
        || (parts.len() > 2 && (parts.len() < 4 || parts[2] != "tree"))
    {
        return Err("Invalid upstream notice repository.".into());
    }
    let upstream = format!(
        "{}/{}",
        parts[0],
        parts[1].strip_suffix(".git").unwrap_or(parts[1])
    );
    let vcs_path = path(value, "directory")?.join(".cargo_vcs_info.json");
    let vcs_commit;
    let recorded = if vcs_path.is_file() {
        let record = read_json(&vcs_path)?;
        vcs_commit = text(&record["git"], "sha1")?.to_owned();
        vcs_commit.as_str()
    } else if let Some(source) = value["source"].as_str() {
        git_source_revision(source, &upstream)?
            .ok_or("Missing .cargo_vcs_info.json provenance for non-Git dependency.")?
    } else {
        let record = read_json(&vcs_path)?;
        vcs_commit = text(&record["git"], "sha1")?.to_owned();
        vcs_commit.as_str()
    };
    if !crate::identity::is_lower_hex(recorded, 40) {
        return Err("Missing notices require exact source commit.".into());
    }
    let revision = if upstream == "emilk/egui"
        && recorded == "7c0b40402271e8d40cda69f87cf3c2617c2e4382"
        && value["packageVersion"] == "0.37.0"
        && [
            "ecolor",
            "egui",
            "egui-wgpu",
            "egui-winit",
            "emath",
            "epaint",
        ]
        .contains(&text(value, "packageName")?)
    {
        "841a328ba2dd8f6996beb7189ebb7fc00e668a2a"
    } else {
        recorded
    };
    Ok(json!({"upstream":upstream,"revision":revision,"recordedRevision":recorded}))
}

pub(super) fn tree(value: &Value) -> Result<Value> {
    let response = &value["response"];
    let files = response["tree"]
        .as_array()
        .ok_or("Invalid upstream notice tree.")?;
    if files.len() > 100_000 || response["truncated"] == true {
        return Err("Incomplete upstream notice tree.".into());
    }
    let mut selected = Vec::new();
    let mut seen = BTreeSet::new();
    for file in files {
        let name = text(file, "path")?;
        if file["type"] == "blob"
            && file["mode"] == "100644"
            && !name.contains('/')
            && notice_name(name)
        {
            if !seen.insert(name)
                || !crate::identity::is_lower_hex(text(file, "sha")?, 40)
                || file["size"]
                    .as_u64()
                    .is_none_or(|size| size == 0 || size > 4 * 1024 * 1024)
            {
                return Err("Invalid upstream notice identity or size.".into());
            }
            selected.push(file);
        }
    }
    if selected.is_empty() {
        return Err("No repository-root license material at immutable source.".into());
    }
    selected.sort_by(|a, b| a["path"].as_str().cmp(&b["path"].as_str()));
    Ok(json!(selected))
}

fn base64(source: &str) -> Result<Vec<u8>> {
    if source.len() > 8 * 1024 * 1024 {
        return Err("Invalid notice base64 extent.".into());
    }
    let cleaned: String = source
        .chars()
        .filter(|ch| !ch.is_ascii_whitespace())
        .collect();
    if cleaned.len() > 6 * 1024 * 1024 {
        return Err("Invalid notice base64 extent.".into());
    }
    STANDARD
        .decode(&cleaned)
        .map_err(|_| "Invalid notice base64.".into())
}

pub(super) fn blob(value: &Value) -> Result<Value> {
    let response = &value["response"];
    let file = &value["file"];
    if response["sha"] != file["sha"]
        || response["encoding"] != "base64"
        || response["size"] != file["size"]
        || file["size"]
            .as_u64()
            .is_none_or(|size| size == 0 || size > 4 * 1024 * 1024)
    {
        return Err("Upstream notice identity changed.".into());
    }
    let raw = base64(text(response, "content")?)?;
    if u64::try_from(raw.len()).ok() != file["size"].as_u64() {
        return Err("Upstream notice size changed.".into());
    }
    let mut digest = crate::identity::Hasher::new()?;
    digest.update(&raw)?;
    Ok(json!({"text":decoded(&raw)?,"sha256":digest.finalize_hex()?}))
}

fn collect(
    root: &Path,
    current: &Path,
    files: &mut BTreeSet<PathBuf>,
    count: &mut usize,
    depth: u32,
) -> Result<()> {
    if depth > 64 {
        return Err("Notice source nesting exceeds bound.".into());
    }
    resolve(current, true, false)?;
    for entry in fs::read_dir(current).map_err(|error| error.to_string())? {
        let entry = entry.map_err(|error| error.to_string())?;
        *count += 1;
        if *count > 100_000 {
            return Err("Notice source inventory exceeds bound.".into());
        }
        let metadata = fs::symlink_metadata(entry.path()).map_err(|error| error.to_string())?;
        if bonsai_artifacts::is_redirect(&metadata) {
            return Err("Redirected notice source.".into());
        }
        if metadata.is_dir() {
            collect(root, &entry.path(), files, count, depth + 1)?;
        } else if metadata.is_file() && notice_name(&entry.file_name().to_string_lossy()) {
            files.insert(
                entry
                    .path()
                    .strip_prefix(root)
                    .map_err(|error| error.to_string())?
                    .to_owned(),
            );
        }
    }
    Ok(())
}

fn append_faer_notice(package: &Value, root: &Path, content: &mut String) -> Result<bool> {
    const REPOSITORY: &str = "https://codeberg.org/sarah-quinones/faer";
    let name = text(package, "name")?;
    let revision = match (name, text(package, "version")?) {
        ("faer", "0.24.4") => "0539947ffb757a739d7e703a7d2fa0c792a909c1",
        ("faer-traits", "0.24.0") => "8dfcceee8eb3d81231366acc9d3f157ac5e7057a",
        _ => return Ok(false),
    };
    let recorded = read_json(&root.join(".cargo_vcs_info.json"))?;
    if package["repository"] != REPOSITORY
        || package["source"] != "registry+https://github.com/rust-lang/crates.io-index"
        || package["license"] != "MIT"
        || recorded["git"]["sha1"] != revision
        || recorded["path_in_vcs"] != name
    {
        return Err(format!(
            "Unexpected provenance for the reviewed {name} license."
        ));
    }
    // Both exact source trees contain this root LICENSE (Git blob 0c340871fdf57acdd040c835ad3e9d6b9be912fb).
    let notice = include_str!("LICENSE-faer.txt");
    let digest = crate::identity::sha256(notice.as_bytes());
    if digest != "1f6b7e2a30afc2f5f253cb3535e041f91de1e1f9815b38714dfd94e53e61d972" {
        return Err("Reviewed faer license bytes changed.".into());
    }
    writeln!(
        content,
        "\n--- {REPOSITORY}/src/commit/{revision}/LICENSE sha256={digest} ---\n{notice}"
    )
    .map_err(|error| error.to_string())?;
    Ok(true)
}

fn source(package: &Value) -> Result<Value> {
    let root = path(package, "manifest_path")?
        .parent()
        .ok_or("Missing package source root.")?
        .to_owned();
    let mut files = BTreeSet::new();
    collect(&root, &root, &mut files, &mut 0, 0)?;
    if package["name"] == "latex-rust" {
        // The embedded STIX font and modified dvips table have their own
        // terms. Include the complete table with its provenance header and
        // require the accompanying notices even if the archive changes.
        files.insert(PathBuf::from("NOTICE"));
        files.insert(PathBuf::from("fonts/stix-two-math/OFL.txt"));
        files.insert(PathBuf::from("data/dvipsnames.tsv"));
    }
    if let Some(license) = package["license_file"].as_str().filter(|s| !s.is_empty()) {
        let declared = PathBuf::from(license);
        let declared = if declared.is_absolute() {
            declared
        } else {
            root.join(declared)
        };
        resolve(&declared, false, false)?;
        let declared = declared.strip_prefix(&root).unwrap_or(&declared).to_owned();
        let already_selected = files.iter().any(|file| {
            if cfg!(windows) {
                file.to_string_lossy()
                    .eq_ignore_ascii_case(&declared.to_string_lossy())
            } else {
                file == &declared
            }
        });
        if !already_selected {
            files.insert(declared);
        }
    }
    let mut content = String::new();
    for file in &files {
        let path = root.join(file);
        let raw = bytes(&path, 4 * 1024 * 1024)?;
        write!(
            content,
            "\n--- {} ---\n{}\n",
            file.display(),
            decoded(&raw)?
        )
        .map_err(|error| error.to_string())?;
    }
    let includes_faer_license = append_faer_notice(package, &root, &mut content)?;
    Ok(
        json!({"label":format!("{} {} [{}] source={}",text(package,"name")?,text(package,"version")?,package["license"].as_str().unwrap_or(""),text(package,"source")?),"text":content,"upstreamRequired":files.is_empty()&&!includes_faer_license,"directory":root,"repository":package["repository"],"source":package["source"],"packageName":package["name"],"packageVersion":package["version"]}),
    )
}

pub(super) fn sources(value: &Value) -> Result<Value> {
    let metadata = &value["metadata"];
    let packages = metadata["packages"]
        .as_array()
        .ok_or("Missing Cargo packages.")?;
    let nodes = metadata["resolve"]["nodes"]
        .as_array()
        .ok_or("Missing resolved Cargo inventory.")?;
    if packages.len() > 10_000 || nodes.len() > 10_000 {
        return Err("Cargo notice inventory exceeds bound.".into());
    }
    let resolved = nodes
        .iter()
        .map(|node| text(node, "id"))
        .collect::<Result<BTreeSet<_>>>()?;
    let mut ordered: Vec<_> = packages.iter().collect();
    ordered.sort_by(|a, b| {
        (a["name"].as_str(), a["version"].as_str())
            .cmp(&(b["name"].as_str(), b["version"].as_str()))
    });
    let mut result = Vec::new();
    for package in ordered {
        if package["source"].is_null() || !resolved.contains(text(package, "id")?) {
            continue;
        }
        if package["license"].as_str().is_none_or(str::is_empty)
            && package["license_file"].as_str().is_none_or(str::is_empty)
        {
            return Err("Missing source license declaration.".into());
        }
        result.push(source(package)?);
    }
    let fonts: Vec<_> = packages
        .iter()
        .filter(|p| p["name"] == "epaint_default_fonts")
        .collect();
    if fonts.len() != 1 {
        return Err("Expected exactly one locked epaint_default_fonts package.".into());
    }
    let font_root = path(fonts[0], "manifest_path")?
        .parent()
        .ok_or("Missing font source root.")?
        .join("fonts");
    for name in [
        "Hack-Regular.txt",
        "UFL.txt",
        "emoji-icon-font-mit-license.txt",
        "egui-icons.txt",
    ] {
        resolve(&font_root.join(name), false, false)?;
    }
    let repository = path(value, "repositoryRoot")?;
    for name in ["LICENSE.qwen-core", "LICENSE.ggml"] {
        result.push(json!({"label":format!("Rust speech port provenance: {name}"),"text":decoded(&bytes(&repository.join("src/speech-tts").join(name),4*1024*1024)?)?,"upstreamRequired":false}));
    }
    Ok(json!(result))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn release_notice_includes_latex_font_and_modified_color_table() -> Result<()> {
        let root = std::env::temp_dir().join(format!(
            "release-notice-latex-{}",
            crate::startup_process::unique()
        ));
        fs::create_dir(&root).map_err(|error| error.to_string())?;
        let _guard = crate::fs_guard::TempDirGuard::new(root.clone());
        let mut package = json!({
            "name":"latex-rust","version":"3.0.3","license":"MIT OR Apache-2.0",
            "source":"registry+https://github.com/rust-lang/crates.io-index",
            "manifest_path":root.join("Cargo.toml")
        });
        let table = "# Modified color table\nname\tc\tm\ty\tk\nRed\t0\t1\t1\t0\n";
        let materials = [
            ("NOTICE", "LaTeX attribution"),
            ("fonts/stix-two-math/OFL.txt", "STIX font license"),
            ("data/dvipsnames.tsv", table),
        ];
        for (file, content) in materials {
            let path = root.join(file);
            fs::create_dir_all(path.parent().ok_or("Missing notice directory.")?)
                .and_then(|()| fs::write(path, content))
                .map_err(|error| error.to_string())?;
        }
        let section = source(&package)?;
        let included = text(&section, "text")?;
        for (file, content) in materials {
            assert_eq!(included.matches(content).count(), 1);
            let path = root.join(file);
            fs::remove_file(&path).map_err(|error| error.to_string())?;
            assert!(source(&package).is_err());
            fs::write(path, content).map_err(|error| error.to_string())?;
        }
        package["name"] = json!("other");
        assert!(!text(&source(&package)?, "text")?.contains(table));
        Ok(())
    }

    #[test]
    fn release_notice_includes_exact_faer_root_license_with_archive_provenance() -> Result<()> {
        let root = std::env::temp_dir().join(format!(
            "release-notice-faer-{}",
            crate::startup_process::unique()
        ));
        fs::create_dir(&root).map_err(|error| error.to_string())?;
        let _guard = crate::fs_guard::TempDirGuard::new(root.clone());
        for (name, version, revision) in [
            ("faer", "0.24.4", "0539947ffb757a739d7e703a7d2fa0c792a909c1"),
            (
                "faer-traits",
                "0.24.0",
                "8dfcceee8eb3d81231366acc9d3f157ac5e7057a",
            ),
        ] {
            let provenance = root.join(".cargo_vcs_info.json");
            fs::write(
                &provenance,
                json!({"git":{"sha1":revision},"path_in_vcs":name}).to_string(),
            )
            .map_err(|error| error.to_string())?;
            let package = json!({
                "name":name,"version":version,"license":"MIT",
                "source":"registry+https://github.com/rust-lang/crates.io-index",
                "repository":"https://codeberg.org/sarah-quinones/faer",
                "manifest_path":root.join("Cargo.toml")
            });
            let section = source(&package)?;
            assert_eq!(section["upstreamRequired"], false);
            let content = text(&section, "text")?;
            assert!(content.contains(&format!("/src/commit/{revision}/LICENSE sha256=")));
            assert!(content.contains(include_str!("LICENSE-faer.txt")));
            fs::write(&provenance, b"{}").map_err(|error| error.to_string())?;
            assert!(source(&package).is_err());
        }
        Ok(())
    }

    #[test]
    fn release_notice_preserves_bom_decoding_and_deduplicates_declared_licenses() -> Result<()> {
        assert_eq!(decoded(&[0xff, 0xfe, 0, 0, b'b', 0, 0, 0])?, "b");
        assert_eq!(decoded(&[0, 0, 0xfe, 0xff, 0, 0, 0, b'b'])?, "b");
        assert!(decoded(&[0xff, 0xfe, 0, 0, 0, 0xd8, 0, 0]).is_err());
        let root = std::env::temp_dir().join(format!(
            "release-notice-source-{}",
            crate::startup_process::unique()
        ));
        fs::create_dir(&root).map_err(|e| e.to_string())?;
        let license = root.join("LICENSE-MIT");
        fs::write(&license, b"Copyright fixture").map_err(|e| e.to_string())?;
        let section = source(
            &json!({"name":"example","version":"1.0.0","source":"registry+example","license":"MIT","license_file":license,"manifest_path":root.join("Cargo.toml")}),
        )?;
        assert_eq!(
            text(&section, "text")?.matches("Copyright fixture").count(),
            1
        );
        fs::remove_file(license)
            .and_then(|()| fs::remove_dir(root))
            .map_err(|e| e.to_string())?;
        Ok(())
    }
    #[test]
    fn release_notice_admits_ordinary_source_files_inside_the_checkout() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .ok_or("Missing source root.")?;
        let license = bytes(&root.join("src/speech-tts/LICENSE.ggml"), 4 * 1024 * 1024)?;
        assert_ne!(license, Vec::<u8>::new());
        Ok(())
    }
    #[test]
    fn release_notice_base64_and_tree_reject_changed_size_redirects_and_padding() -> Result<()> {
        assert_eq!(base64("Y W J j\n")?, b"abc");
        for bad in ["YQ=Z", "YQ==YQ==", "YR==", "YQ="] {
            assert!(base64(bad).is_err());
        }
        let file = json!({"path":"LICENSE-MIT","type":"blob","mode":"100644","sha":"a".repeat(40),"size":3});
        assert_eq!(tree(&json!({"response":{"tree":[file]}}))?, json!([file]));
        assert!(tree(&json!({"response":{"tree":[file],"truncated":true}})).is_err());
        assert!(blob(&json!({"file":file,"response":{"sha":"a".repeat(40),"encoding":"base64","size":3,"content":"YQ=="}})).is_err());
        Ok(())
    }
    #[test]
    fn release_notice_provenance_accepts_git_source_without_vcs_json() -> Result<()> {
        let dir = std::env::temp_dir().join(format!(
            "release-notice-git-prov-{}",
            crate::startup_process::unique()
        ));
        fs::create_dir(&dir).map_err(|e| e.to_string())?;
        let commit = "de1940a4aa953d426232f9d59d4409bcf24df702";
        let resolved = provenance(&json!({
            "directory": dir,
            "repository": "https://github.com/symbiogenesis/prism-inference",
            "source": format!("git+https://github.com/symbiogenesis/prism-inference?rev={commit}#{commit}"),
            "packageName": "bonsai-ternary",
            "packageVersion": "0.1.18"
        }))?;
        assert_eq!(resolved["upstream"], "symbiogenesis/prism-inference");
        assert_eq!(resolved["revision"], commit);
        assert!(
            provenance(&json!({
                "directory": dir,
                "repository": "https://github.com/symbiogenesis/prism-inference",
                "source": format!("git+https://github.com/other/repo?rev={commit}#{commit}"),
                "packageName": "bonsai-ternary",
                "packageVersion": "0.1.18"
            }))
            .is_err()
        );
        assert!(
            provenance(&json!({
                "directory": dir,
                "repository": "https://github.com/symbiogenesis/prism-inference",
                "source": "registry+https://github.com/rust-lang/crates.io-index",
                "packageName": "bonsai-ternary",
                "packageVersion": "0.1.18"
            }))
            .is_err()
        );
        fs::remove_dir(dir).map_err(|e| e.to_string())?;
        Ok(())
    }
}
