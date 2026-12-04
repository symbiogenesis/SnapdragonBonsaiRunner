//! Resumable publication with one mutation attempt and authoritative readback.
use super::{Result, response, text, validate};
use crate::release_tool::{assets, path, portable_executable_name, process, resolve, version};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

struct Publication {
    repository_root: PathBuf,
    policy: Value,
}

impl Publication {
    fn repository(&self) -> Result<&str> {
        text(&self.policy, "repository")
    }
    fn tag(&self) -> Result<&str> {
        text(&self.policy, "tag")
    }
    fn revision(&self) -> Result<&str> {
        text(&self.policy, "sourceRevision")
    }
    fn url(&self) -> Result<String> {
        Ok(format!(
            "https://github.com/{}/releases/tag/{}",
            self.repository()?,
            self.tag()?
        ))
    }
    fn endpoint(&self, suffix: &str) -> Result<String> {
        Ok(format!("repos/{}/{suffix}", self.repository()?))
    }
    fn check(&self, release: &Value, draft: bool, id: u64, complete: bool) -> Result<()> {
        let mut policy = self.policy.clone();
        policy["release"] = release.clone();
        policy["expectedDraft"] = draft.into();
        policy["expectedId"] = id.into();
        policy["complete"] = complete.into();
        validate(&policy)
    }
    fn get(
        &self,
        transport: &mut (impl FnMut(&str, &[String], u64) -> Result<String> + ?Sized),
        id: u64,
    ) -> Result<Value> {
        response(&transport(
            "gh",
            &["api".into(), self.endpoint(&format!("releases/{id}"))?],
            180,
        )?)
    }
    fn find(
        &self,
        transport: &mut (impl FnMut(&str, &[String], u64) -> Result<String> + ?Sized),
    ) -> Result<Option<Value>> {
        let raw = transport(
            "gh",
            &[
                "api".into(),
                self.endpoint("releases?per_page=100")?,
                "--paginate".into(),
                "--jq".into(),
                ".[] | {id, tag_name} | @json".into(),
            ],
            180,
        )?;
        let id = super::catalog(&json!({"text":raw,"tag":self.tag()?}))?;
        match id.as_u64() {
            Some(id) => {
                let release = self.get(transport, id)?;
                if super::id(&release["id"])? != id {
                    return Err("Release identity differs from catalog entry.".into());
                }
                Ok(Some(release))
            }
            None => Ok(None),
        }
    }
    fn confirm_tag_mode(
        &self,
        transport: &mut (impl FnMut(&str, &[String], u64) -> Result<String> + ?Sized),
        require_existing: bool,
    ) -> Result<Option<String>> {
        let tag_name = self.tag()?;
        let expected_ref = format!("refs/tags/{tag_name}");
        let raw = transport(
            "gh",
            &[
                "api".into(),
                self.endpoint(&format!("git/matching-refs/tags/{tag_name}"))?,
            ],
            180,
        )?;
        let mut object = super::tag(
            &json!({"text":raw,"tag":tag_name,"sourceRevision":self.revision()?,"requireExisting":require_existing}),
        )?;
        let tag_identity = serde_json::from_str::<Vec<Value>>(&raw)
            .map_err(|error| error.to_string())?
            .iter()
            .find(|reference| reference["ref"] == expected_ref)
            .map(|reference| text(&reference["object"], "sha").map(str::to_owned))
            .transpose()?;
        for depth in 1..=8 {
            if object.is_null() {
                return Ok(tag_identity);
            }
            let sha = text(&object, "sha")?;
            let annotation = response(&transport(
                "gh",
                &["api".into(), self.endpoint(&format!("git/tags/{sha}"))?],
                180,
            )?)?;
            if annotation["sha"] != sha {
                return Err(
                    "Remote annotated release tag differs from its requested identity.".into(),
                );
            }
            object = super::tag_step(
                &json!({"object":annotation["object"],"depth":depth,"sourceRevision":self.revision()?}),
            )?;
        }
        if object.is_null() {
            Ok(tag_identity)
        } else {
            Err("Release tag nesting exceeds bound.".into())
        }
    }
    fn confirm_tag(
        &self,
        transport: &mut (impl FnMut(&str, &[String], u64) -> Result<String> + ?Sized),
    ) -> Result<()> {
        self.confirm_tag_mode(transport, true).map(|_| ())
    }
    fn recheck_tag(
        &self,
        transport: &mut (impl FnMut(&str, &[String], u64) -> Result<String> + ?Sized),
        expected: &mut Option<String>,
    ) -> Result<()> {
        // An initially absent tag can be created at finalization. Once observed,
        // the ref must continue to name the same object through publication.
        let current = self.confirm_tag_mode(transport, expected.is_some())?;
        if expected.is_some() && *expected != current {
            return Err("Remote release tag changed during publication.".into());
        }
        *expected = current;
        Ok(())
    }
    fn ensure_tag(
        &self,
        transport: &mut (impl FnMut(&str, &[String], u64) -> Result<String> + ?Sized),
        working: &Path,
        tag_identity: &mut Option<String>,
    ) -> Result<()> {
        self.confirm_mutation_source(transport, tag_identity)?;
        if tag_identity.is_some() {
            return Ok(());
        }
        let input = working.join("release-tag.json");
        write_json(
            &input,
            &json!({"ref":format!("refs/tags/{}", self.tag()?),"sha":self.revision()?}),
        )?;
        let _failure = transport(
            "gh",
            &[
                "api".into(),
                "--method".into(),
                "POST".into(),
                self.endpoint("git/refs")?,
                "--input".into(),
                input.to_string_lossy().into_owned(),
            ],
            180,
        )
        .err();
        *tag_identity = self.confirm_tag_mode(transport, true)?;
        self.main_matches(transport)
    }
    fn main_matches(
        &self,
        transport: &mut (impl FnMut(&str, &[String], u64) -> Result<String> + ?Sized),
    ) -> Result<()> {
        let main = transport(
            "gh",
            &[
                "api".into(),
                self.endpoint("commits/main")?,
                "--jq".into(),
                ".sha".into(),
            ],
            180,
        )?;
        if main.trim() != self.revision()? {
            return Err("Remote main advanced; publication requires settled source.".into());
        }
        Ok(())
    }
    fn confirm_mutation_source(
        &self,
        transport: &mut (impl FnMut(&str, &[String], u64) -> Result<String> + ?Sized),
        tag_identity: &mut Option<String>,
    ) -> Result<()> {
        self.recheck_tag(transport, tag_identity)?;
        self.main_matches(transport)
    }
    fn existing(
        &self,
        transport: &mut (impl FnMut(&str, &[String], u64) -> Result<String> + ?Sized),
        release: &Value,
    ) -> Result<Value> {
        self.check(release, false, 0, true)?;
        self.confirm_tag(transport)?;
        self.check(
            &self.get(transport, super::id(&release["id"])?)?,
            false,
            super::id(&release["id"])?,
            true,
        )?;
        Ok(json!(self.url()?))
    }
    fn create(
        &self,
        transport: &mut (impl FnMut(&str, &[String], u64) -> Result<String> + ?Sized),
        working: &Path,
        tag_identity: &mut Option<String>,
    ) -> Result<Value> {
        let body = json!({"tag_name":self.tag()?,"target_commitish":self.revision()?,"name":format!("Snapdragon Bonsai Runner {}",self.tag()?),"body":self.policy["notes"],"draft":true,"prerelease":self.policy["prerelease"]});
        let input = working.join("release-create.json");
        write_json(&input, &body)?;
        self.confirm_mutation_source(transport, tag_identity)?;
        let created = transport(
            "gh",
            &[
                "api".into(),
                "--method".into(),
                "POST".into(),
                self.endpoint("releases")?,
                "--input".into(),
                input.to_string_lossy().into_owned(),
            ],
            180,
        )
        .and_then(|raw| response(&raw))
        .and_then(|release| super::id(&release["id"]));
        match created {
            Ok(id) => {
                // The catalog may not show a new draft yet. Its mutation reply
                // supplies only a lookup identity; an independent GET must
                // confirm that identity and every reviewed policy field.
                let release = self.get(transport, id)?;
                self.check(&release, true, id, false)?;
                Ok(release)
            }
            Err(failure) => {
                let release = self.find(transport)?.ok_or_else(|| {
                    format!("Draft creation was not confirmed; mutation is not retried. {failure}")
                })?;
                self.check(&release, true, 0, false)?;
                Ok(release)
            }
        }
    }
    fn upload(
        &self,
        transport: &mut (impl FnMut(&str, &[String], u64) -> Result<String> + ?Sized),
        id: u64,
        tag_identity: &mut Option<String>,
    ) -> Result<()> {
        let assets = self.policy["assets"].as_object().ok_or("Missing assets.")?;
        for (name, asset) in assets {
            let release = self.get(transport, id)?;
            self.check(&release, true, id, false)?;
            if has_asset(&release, name) {
                continue;
            }
            let file = path(asset, "Path")?;
            if crate::startup_cache::digest_file(&file)? != text(asset, "Sha256")?
                || fs::metadata(&file).map_err(|e| e.to_string())?.len()
                    != asset["Bytes"].as_u64().ok_or("Invalid upload extent.")?
            {
                return Err("Release upload bytes changed.".into());
            }
            self.confirm_mutation_source(transport, tag_identity)?;
            let failure = transport(
                "gh",
                &[
                    "api".into(),
                    "--method".into(),
                    "POST".into(),
                    format!(
                        "https://uploads.github.com/repos/{}/releases/{id}/assets?name={name}",
                        self.repository()?
                    ),
                    "--header".into(),
                    "Content-Type: application/octet-stream".into(),
                    "--input".into(),
                    file.to_string_lossy().into_owned(),
                ],
                600,
            )
            .err();
            let release = self.get(transport, id)?;
            self.check(&release, true, id, false)?;
            if !has_asset(&release, name) {
                return Err(format!(
                    "Upload was not confirmed for {name}; release remains draft. {}",
                    failure.unwrap_or_default()
                ));
            }
        }
        Ok(())
    }
    fn finish(
        &self,
        transport: &mut (impl FnMut(&str, &[String], u64) -> Result<String> + ?Sized),
        id: u64,
        working: &Path,
        tag_identity: &mut Option<String>,
    ) -> Result<Value> {
        let release = self.get(transport, id)?;
        self.check(&release, true, id, true)?;
        let input = working.join("release-publish.json");
        write_json(
            &input,
            &json!({"draft":false,"prerelease":self.policy["prerelease"],"make_latest":if self.policy["prerelease"]==true { "false" } else { "true" }}),
        )?;
        self.ensure_tag(transport, working, tag_identity)?;
        let _failure = transport(
            "gh",
            &[
                "api".into(),
                "--method".into(),
                "PATCH".into(),
                self.endpoint(&format!("releases/{id}"))?,
                "--input".into(),
                input.to_string_lossy().into_owned(),
            ],
            180,
        )
        .err();
        self.check(&self.get(transport, id)?, false, id, true)?;
        self.recheck_tag(transport, tag_identity)?;
        Ok(json!(self.url()?))
    }
    fn execute(
        &self,
        transport: &mut (impl FnMut(&str, &[String], u64) -> Result<String> + ?Sized),
        working: &Path,
    ) -> Result<Value> {
        let release = self.find(transport)?;
        if let Some(release) = release
            .as_ref()
            .filter(|release| release["draft"].as_bool() == Some(false))
        {
            return self.existing(transport, release);
        }
        let mut tag_identity = None;
        self.confirm_mutation_source(transport, &mut tag_identity)?;
        let root = self.repository_root.to_string_lossy().into_owned();
        let tag = self.tag()?.to_owned();
        if !transport(
            "git",
            &[
                "-C".into(),
                root.clone(),
                "tag".into(),
                "--list".into(),
                tag.clone(),
            ],
            180,
        )?
        .trim()
        .is_empty()
            && transport(
                "git",
                &[
                    "-C".into(),
                    root,
                    "rev-parse".into(),
                    format!("{tag}^{{commit}}"),
                ],
                180,
            )?
            .trim()
                != self.revision()?
        {
            return Err("Local release tag points to different source.".into());
        }
        let release = if let Some(release) = release {
            self.check(&release, true, 0, false)?;
            release
        } else {
            self.create(transport, working, &mut tag_identity)?
        };
        let id = super::id(&release["id"])?;
        self.upload(transport, id, &mut tag_identity)?;
        self.finish(transport, id, working, &mut tag_identity)
    }
}

fn has_asset(release: &Value, name: &str) -> bool {
    release["assets"]
        .as_array()
        .is_some_and(|assets| assets.iter().any(|asset| asset["name"] == name))
}
fn write_json(path: &Path, value: &Value) -> Result<()> {
    fs::write(path, serde_json::to_vec(value).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())
}

pub(super) fn publish(value: &Value) -> Result<Value> {
    let repository = text(value, "repository")?;
    let revision = text(value, "sourceRevision")?;
    let tag = text(value, "tag")?;
    let prerelease = value["prerelease"]
        .as_bool()
        .ok_or("Missing release prerelease policy.")?;
    if crate::ci_context::repository() != Some(repository)
        || std::env::var("GITHUB_REPOSITORY").as_deref() != Ok(repository)
        || std::env::var("GITHUB_REF").as_deref() != Ok("refs/heads/main")
        || std::env::var("GITHUB_SHA").as_deref() != Ok(revision)
    {
        return Err("Publishing requires repository main at dispatched source.".into());
    }
    let version = version(tag, revision)?;
    let root = resolve(&path(value, "repositoryRoot")?, true, false)?;
    resolve(&root.join("README.md"), false, false)?;
    let directory = resolve(&path(value, "assetDirectory")?, true, false)?;
    let mut identities = BTreeMap::new();
    let mut guards = Vec::new();
    for name in [
        portable_executable_name(&version),
        "release-manifest.json".into(),
        "SHA256SUMS.txt".into(),
    ] {
        let file = directory.join(&name);
        guards.push(crate::build_tools::input_file(&file)?);
        identities.insert(name,json!({"Path":file,"Bytes":fs::metadata(&file).map_err(|e| e.to_string())?.len(),"Sha256":crate::startup_cache::digest_file(&file)?}));
    }
    assets::validate(value)?;
    let publication = Publication {
        repository_root: root,
        policy: json!({"repository":repository,"tag":tag,"sourceRevision":revision,"notes":format!("See the [application guide](https://github.com/{repository}/blob/{revision}/README.md) for features, setup and qualification status."),"prerelease":prerelease,"assets":identities}),
    };
    let working = std::env::temp_dir().join(format!(
        "Bonsai-Publish-{}",
        crate::startup_process::unique()
    ));
    fs::create_dir(&working).map_err(|e| e.to_string())?;
    let result = publication.execute(
        &mut |file, args, timeout| {
            let output = process::invoke(
                &json!({"filePath":file,"arguments":args,"timeoutSeconds":timeout}),
            )?;
            Ok(text(&output, "stdout")?.into())
        },
        &working,
    );
    let cleanup = process::cleanup(
        &json!({"path":working,"parentDirectory":std::env::temp_dir(),"leafName":working.file_name().and_then(|name| name.to_str()).ok_or("Missing publication leaf.")?}),
    );
    drop(guards);
    match (result, cleanup) {
        (Ok(value), Ok(_)) => Ok(value),
        (Err(error), Ok(_)) | (Ok(_), Err(error)) => Err(error),
        (Err(primary), Err(cleanup)) => {
            Err(format!("{primary}\nRelease cleanup also failed: {cleanup}"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matching_tag(tag: &str, revision: &str) -> String {
        json!([{"ref":format!("refs/tags/{tag}"),"object":{"type":"commit","sha":revision}}])
            .to_string()
    }

    #[test]
    fn release_publication_binds_every_annotated_tag_reply_to_its_requested_sha() -> Result<()> {
        let revision = "a".repeat(40);
        let first = "b".repeat(40);
        let second = "c".repeat(40);
        let publication = Publication {
            repository_root: PathBuf::new(),
            policy: json!({"repository":"example/repo","tag":"v0.3.2","sourceRevision":revision}),
        };
        for identity in [json!(second), json!("d".repeat(40)), Value::Null] {
            let result = publication.confirm_tag(&mut |command, arguments, _| {
                assert_eq!(command, "gh");
                let endpoint = arguments[1].as_str();
                let response = if endpoint == "repos/example/repo/git/matching-refs/tags/v0.3.2" {
                    json!([{"ref":"refs/tags/v0.3.2","object":{"type":"tag","sha":first}}])
                } else if endpoint == format!("repos/example/repo/git/tags/{first}") {
                    json!({"sha":first,"object":{"type":"tag","sha":second}})
                } else if endpoint == format!("repos/example/repo/git/tags/{second}") {
                    json!({"sha":identity,"object":{"type":"commit","sha":revision}})
                } else {
                    return Err(format!("Unexpected endpoint: {endpoint}"));
                };
                Ok(response.to_string())
            });
            if identity == second {
                result?;
            } else {
                assert_eq!(
                    result.err().as_deref(),
                    Some("Remote annotated release tag differs from its requested identity.")
                );
            }
        }
        Ok(())
    }

    fn creation_source(
        publication: &Publication,
        endpoint: &str,
        calls: &mut Vec<&'static str>,
    ) -> Result<Option<String>> {
        match endpoint {
            "repos/example/repo/git/matching-refs/tags/v0.3.2" => {
                calls.push("tag");
                Ok(Some(matching_tag(
                    publication.tag()?,
                    publication.revision()?,
                )))
            }
            "repos/example/repo/commits/main" => {
                calls.push("main");
                Ok(Some(publication.revision()?.into()))
            }
            _ => Ok(None),
        }
    }

    fn creation_fixture() -> Result<(Publication, Value)> {
        let root = std::env::temp_dir().join(format!(
            "release-create-test-{}",
            crate::startup_process::unique()
        ));
        fs::create_dir(&root).map_err(|error| error.to_string())?;
        let revision = "a".repeat(40);
        let publication = Publication {
            repository_root: root,
            policy: json!({"repository":"example/repo","tag":"v0.3.2","sourceRevision":revision,"notes":"reviewed notes","prerelease":true,"assets":{}}),
        };
        let draft = json!({"id":445_527_014,"url":"https://api.github.com/repos/example/repo/releases/445527014","html_url":"https://github.com/example/repo/releases/tag/untagged-0123456789abcdef0123","tag_name":"v0.3.2","target_commitish":revision,"name":"Snapdragon Bonsai Runner v0.3.2","body":"reviewed notes","draft":true,"prerelease":true,"assets":[]});
        Ok((publication, draft))
    }

    fn discard_creation(publication: &Publication) -> Result<()> {
        fs::remove_file(publication.repository_root.join("release-create.json"))
            .and_then(|()| fs::remove_dir(&publication.repository_root))
            .map_err(|error| error.to_string())
    }

    #[test]
    fn release_publication_created_draft_uses_id_readback_when_catalog_is_stale() -> Result<()> {
        let (publication, draft) = creation_fixture()?;
        let mut calls = Vec::new();
        let created = publication.create(
            &mut |command, args, _| {
                assert_eq!(command, "gh");
                if let Some(reply) = creation_source(&publication, &args[1], &mut calls)? {
                    return Ok(reply);
                }
                if args[1] == "--method" {
                    assert_eq!(args[2], "POST");
                    assert_eq!(args[3], "repos/example/repo/releases");
                    calls.push("POST");
                    return Ok(draft.to_string());
                }
                if args[1].ends_with("?per_page=100") {
                    calls.push("stale catalog");
                    return Ok(String::new());
                }
                assert_eq!(args[1], "repos/example/repo/releases/445527014");
                calls.push("GET by ID");
                Ok(draft.to_string())
            },
            &publication.repository_root,
            &mut None,
        )?;
        assert_eq!(created, draft);
        assert_eq!(calls, ["tag", "main", "POST", "GET by ID"]);
        discard_creation(&publication)
    }

    #[test]
    fn release_publication_created_draft_requires_matching_authoritative_readback() -> Result<()> {
        let (publication, draft) = creation_fixture()?;
        let mut readbacks = vec![None];
        for (field, value) in [
            ("id", json!(445_527_015)),
            ("tag_name", json!("v0.3.3")),
            ("target_commitish", json!("b".repeat(40))),
            ("name", json!("changed title")),
            ("body", json!("changed notes")),
            ("draft", json!(false)),
            ("prerelease", json!(false)),
            ("assets", json!([{"name":"unreviewed.exe"}])),
        ] {
            let mut changed = draft.clone();
            changed[field] = value;
            readbacks.push(Some(changed));
        }
        for readback in readbacks {
            let mut calls = Vec::new();
            let result = publication.create(
                &mut |command, args, _| {
                    assert_eq!(command, "gh");
                    if let Some(reply) = creation_source(&publication, &args[1], &mut calls)? {
                        return Ok(reply);
                    }
                    if args[1] == "--method" {
                        assert_eq!(args[2], "POST");
                        calls.push("POST");
                        return Ok(draft.to_string());
                    }
                    assert_eq!(args[1], "repos/example/repo/releases/445527014");
                    calls.push("GET by ID");
                    readback
                        .as_ref()
                        .map(Value::to_string)
                        .ok_or_else(|| "Authoritative readback unavailable".into())
                },
                &publication.repository_root,
                &mut None,
            );
            assert!(
                result.is_err(),
                "Trusted mutation response without readback"
            );
            assert_eq!(calls, ["tag", "main", "POST", "GET by ID"]);
        }
        discard_creation(&publication)
    }

    #[test]
    fn release_publication_uncertain_creation_uses_catalog_without_repeating_post() -> Result<()> {
        let (publication, draft) = creation_fixture()?;
        let replies: [Result<String>; 4] = [
            Err("Lost mutation response".into()),
            Ok("malformed response".into()),
            Ok(json!({"id":0}).to_string()),
            Ok(json!({"id":445_527_014.0}).to_string()),
        ];
        for reply in replies {
            let mut calls = Vec::new();
            let created = publication.create(
                &mut |command, args, _| {
                    assert_eq!(command, "gh");
                    if let Some(reply) = creation_source(&publication, &args[1], &mut calls)? {
                        return Ok(reply);
                    }
                    if args[1] == "--method" {
                        assert_eq!(args[2], "POST");
                        calls.push("POST");
                        return reply.clone();
                    }
                    if args[1].ends_with("?per_page=100") {
                        calls.push("catalog");
                        return Ok(json!({"id":445_527_014,"tag_name":"v0.3.2"}).to_string());
                    }
                    assert_eq!(args[1], "repos/example/repo/releases/445527014");
                    calls.push("GET by ID");
                    Ok(draft.to_string())
                },
                &publication.repository_root,
                &mut None,
            )?;
            assert_eq!(created, draft);
            assert_eq!(calls, ["tag", "main", "POST", "catalog", "GET by ID"]);
        }
        discard_creation(&publication)
    }

    #[test]
    fn release_publication_ambiguous_mutations_are_read_back_once_and_published_replay_never_writes()
    -> Result<()> {
        let root = std::env::temp_dir().join(format!(
            "release-publish-test-{}",
            crate::startup_process::unique()
        ));
        fs::create_dir(&root).map_err(|e| e.to_string())?;
        let file = root.join("sample.exe");
        fs::write(&file, b"inert").map_err(|e| e.to_string())?;
        let revision = "a".repeat(40);
        let digest = crate::identity::sha256(b"inert");
        let policy = json!({"repository":"example/repo","tag":"v1.0.0","sourceRevision":revision,"notes":"reviewed notes","prerelease":true,"assets":{"sample.exe":{"Path":file,"Bytes":5,"Sha256":digest}}});
        let publication = Publication {
            repository_root: root.clone(),
            policy,
        };
        let mut release = Value::Null;
        let mut mutations = Vec::new();
        let asset = json!({"id":2,"name":"sample.exe","state":"uploaded","size":5,"digest":format!("sha256:{digest}")});
        publication.execute(&mut |command,args,_| {
            if command=="git" { return Ok(String::new()); }
            let method=if args.get(1).is_some_and(|s| s=="--method") { args[2].as_str() } else { "GET" };
            let endpoint=if method=="GET" { &args[1] } else { &args[3] };
            if method!="GET" {
                mutations.push(method.to_owned());
                if endpoint.ends_with("/releases") { release=json!({"id":1,"tag_name":"v1.0.0","target_commitish":revision,"name":"Snapdragon Bonsai Runner v1.0.0","html_url":"https://github.com/example/repo/releases/tag/v1.0.0","body":"reviewed notes","draft":true,"prerelease":true,"assets":[]}); }
                else if method=="POST" { release["assets"]=json!([asset.clone()]); }
                else { release["draft"]=false.into(); }
                return Err("Lost mutation response".into());
            }
            if endpoint.ends_with("commits/main") { return Ok(revision.clone()); }
            if endpoint.contains("matching-refs") { return Ok(matching_tag("v1.0.0", &revision)); }
            if endpoint.ends_with("?per_page=100") { return Ok(if release.is_null() { String::new() } else { json!({"id":1,"tag_name":"v1.0.0"}).to_string() }); }
            Ok(release.to_string())
        },&root)?;
        assert_eq!(mutations, ["POST", "POST", "PATCH"]);
        publication.execute(
            &mut |command, args, _| {
                assert_eq!(command, "gh");
                assert_ne!(args[1], "--method");
                assert!(!args[1].contains("commits/main"));
                if args[1].contains("matching-refs") {
                    return Ok(matching_tag("v1.0.0", &revision));
                }
                if args[1].ends_with("?per_page=100") {
                    return Ok(json!({"id":1,"tag_name":"v1.0.0"}).to_string());
                }
                Ok(release.to_string())
            },
            &root,
        )?;
        fs::remove_file(file)
            .and_then(|()| fs::remove_file(root.join("release-create.json")))
            .and_then(|()| fs::remove_file(root.join("release-publish.json")))
            .and_then(|()| fs::remove_dir(root))
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    #[test]
    fn release_publication_unconfirmed_mutations_and_advanced_main_never_retry_or_publish()
    -> Result<()> {
        for stage in [
            "create",
            "upload",
            "publish",
            "readback",
            "advance",
            "advance-before-upload",
            "wrong-tag",
            "missing-before-upload",
            "retarget-before-upload",
            "reannotate-before-upload",
        ] {
            rejected_stage(stage)?;
        }
        Ok(())
    }

    #[test]
    fn release_publication_creates_missing_tag_only_on_green_finish() -> Result<()> {
        let root = std::env::temp_dir().join(format!(
            "release-tag-on-green-test-{}",
            crate::startup_process::unique()
        ));
        fs::create_dir(&root).map_err(|e| e.to_string())?;
        let file = root.join("sample.exe");
        fs::write(&file, b"inert").map_err(|e| e.to_string())?;
        let revision = "a".repeat(40);
        let digest = crate::identity::sha256(b"inert");
        let policy = json!({"repository":"example/repo","tag":"v1.0.0","sourceRevision":revision,"notes":"reviewed notes","prerelease":true,"assets":{"sample.exe":{"Path":file,"Bytes":5,"Sha256":digest}}});
        let publication = Publication {
            repository_root: root.clone(),
            policy,
        };
        let mut release = Value::Null;
        let mut tag_created = false;
        let mut events = Vec::new();
        let asset = json!({"id":2,"name":"sample.exe","state":"uploaded","size":5,"digest":format!("sha256:{digest}")});
        publication.execute(&mut |command, args, _| {
            if command == "git" {
                return Ok(String::new());
            }
            let method = if args.get(1).is_some_and(|s| s == "--method") {
                args[2].as_str()
            } else {
                "GET"
            };
            let endpoint = if method == "GET" { &args[1] } else { &args[3] };
            if method != "GET" {
                if endpoint.ends_with("/releases") {
                    events.push("POST releases");
                    release = json!({"id":1,"tag_name":"v1.0.0","target_commitish":revision,"name":"Snapdragon Bonsai Runner v1.0.0","html_url":"https://github.com/example/repo/releases/tag/v1.0.0","body":"reviewed notes","draft":true,"prerelease":true,"assets":[]});
                    return Ok(release.to_string());
                }
                if endpoint.ends_with("/assets?name=sample.exe") {
                    events.push("POST asset");
                    release["assets"] = json!([asset.clone()]);
                    return Ok(asset.to_string());
                }
                if endpoint.ends_with("/git/refs") {
                    events.push("POST git/refs");
                    tag_created = true;
                    return Ok(json!({"ref":"refs/tags/v1.0.0","object":{"type":"commit","sha":revision}}).to_string());
                }
                if method == "PATCH" {
                    assert!(tag_created, "Tag must exist before draft release is finalized");
                    events.push("PATCH release");
                    release["draft"] = false.into();
                    return Ok(release.to_string());
                }
                return Err(format!("Unexpected mutation: {method} {endpoint}"));
            }
            if endpoint.ends_with("commits/main") {
                return Ok(revision.clone());
            }
            if endpoint.contains("matching-refs") {
                return Ok(if tag_created {
                    matching_tag("v1.0.0", &revision)
                } else {
                    "[]".into()
                });
            }
            if endpoint.ends_with("?per_page=100") {
                return Ok(if release.is_null() {
                    String::new()
                } else {
                    json!({"id":1,"tag_name":"v1.0.0"}).to_string()
                });
            }
            Ok(release.to_string())
        }, &root)?;
        assert_eq!(
            events,
            [
                "POST releases",
                "POST asset",
                "POST git/refs",
                "PATCH release"
            ]
        );
        fs::remove_file(file).map_err(|e| e.to_string())?;
        for name in [
            "release-create.json",
            "release-tag.json",
            "release-publish.json",
        ] {
            let path = root.join(name);
            if path.exists() {
                fs::remove_file(path).map_err(|e| e.to_string())?;
            }
        }
        fs::remove_dir(root).map_err(|e| e.to_string())?;
        Ok(())
    }

    fn rejected_stage(stage: &str) -> Result<()> {
        let root = std::env::temp_dir().join(format!(
            "release-reject-test-{}",
            crate::startup_process::unique()
        ));
        fs::create_dir(&root).map_err(|e| e.to_string())?;
        let file = root.join("sample.exe");
        fs::write(&file, b"inert").map_err(|e| e.to_string())?;
        let revision = "a".repeat(40);
        let digest = crate::identity::sha256(b"inert");
        let asset = json!({"id":2,"name":"sample.exe","state":"uploaded","size":5,"digest":format!("sha256:{digest}")});
        let publication = Publication {
            repository_root: root.clone(),
            policy: json!({"repository":"example/repo","tag":"v1.0.0","sourceRevision":revision,"notes":"reviewed notes","prerelease":true,"assets":{"sample.exe":{"Path":file,"Bytes":5,"Sha256":digest}}}),
        };
        let release = if stage == "create" {
            Value::Null
        } else {
            json!({"id":1,"tag_name":"v1.0.0","target_commitish":revision,"name":"Snapdragon Bonsai Runner v1.0.0","html_url":"https://github.com/example/repo/releases/tag/v1.0.0","body":"reviewed notes","draft":true,"prerelease":true,"assets":if ["publish","advance"].contains(&stage) { vec![asset] } else { vec![] }})
        };
        let mut mutations = Vec::new();
        let mut unreadable = false;
        let mut main_reads = 0;
        let mut tag_reads = 0;
        let result = publication.execute(
            &mut |command, args, _| {
                if command == "git" {
                    return Ok(String::new());
                }
                if args[1] == "--method" {
                    mutations.push(args[2].clone());
                    unreadable = stage == "readback";
                    return Err("Unconfirmed mutation".into());
                }
                if args[1].ends_with("commits/main") {
                    main_reads += 1;
                    return Ok(
                        if ["advance", "advance-before-upload"].contains(&stage) && main_reads > 1 {
                            "b".repeat(40)
                        } else {
                            revision.clone()
                        },
                    );
                }
                if args[1].contains("matching-refs") {
                    tag_reads += 1;
                    return Ok(match (stage, tag_reads > 1) {
                        ("wrong-tag", _) | ("retarget-before-upload", true) => {
                            matching_tag("v1.0.0", &"b".repeat(40))
                        }
                        ("missing-before-upload", true) => "[]".into(),
                        ("reannotate-before-upload", true) => {
                            json!([{"ref":"refs/tags/v1.0.0","object":{"type":"tag","sha":"b".repeat(40)}}]).to_string()
                        }
                        _ => matching_tag("v1.0.0", &revision),
                    });
                }
                if args[1].contains("git/tags/") && stage == "reannotate-before-upload" {
                    return Ok(json!({"sha":"b".repeat(40),"object":{"type":"commit","sha":revision}}).to_string());
                }
                if args[1].ends_with("?per_page=100") {
                    return Ok(if release.is_null() {
                        String::new()
                    } else {
                        json!({"id":1,"tag_name":"v1.0.0"}).to_string()
                    });
                }
                if unreadable {
                    return Err("Authoritative readback unavailable".into());
                }
                Ok(release.to_string())
            },
            &root,
        );
        let error = result
            .err()
            .ok_or_else(|| format!("Accepted incomplete {stage}"))?;
        if stage == "missing-before-upload" {
            assert_eq!(error, "Published release tag missing or duplicated.");
        }
        if stage == "reannotate-before-upload" {
            assert_eq!(error, "Remote release tag changed during publication.");
        }
        let expected = match stage {
            "publish" => vec!["PATCH"],
            "advance"
            | "advance-before-upload"
            | "wrong-tag"
            | "missing-before-upload"
            | "retarget-before-upload"
            | "reannotate-before-upload" => vec![],
            _ => vec!["POST"],
        };
        assert_eq!(mutations, expected);
        fs::remove_file(file).map_err(|e| e.to_string())?;
        for name in ["release-create.json", "release-publish.json"] {
            let path = root.join(name);
            if path.exists() {
                fs::remove_file(path).map_err(|e| e.to_string())?;
            }
        }
        fs::remove_dir(root).map_err(|e| e.to_string())?;
        Ok(())
    }
}
