use super::*;

fn installer(version: &str) -> crate::Result<policy::Installer> {
    serde_json::from_value(json!({
        "schemaVersion": 1, "version": version, "sourceRevision": "a".repeat(40),
        "target": TARGET,
        "asset": {
            "name": format!("SwiftBonsai2Runner-{version}-windows-arm64.msi"),
            "url": format!("https://github.com/{REPOSITORY}/releases/download/v{version}/SwiftBonsai2Runner-{version}-windows-arm64.msi"),
            "bytes": 8, "sha256": crate::identity::sha256(b"original"),
        }
    }))
    .map_err(|error| error.to_string())
}

fn portable_fixture_named(prefix: &str) -> crate::Result<(PathBuf, String, policy::Installer)> {
    let directory = std::env::temp_dir().join(format!(
        "Bonsai-Portable-Stage-{}",
        crate::startup_process::unique()
    ));
    external(&directory)?;
    fs::create_dir(&directory).map_err(|error| error.to_string())?;
    let version = Version::parse(env!("CARGO_PKG_VERSION"))?.next_for_test()?;
    let mut published = installer(&version)?;
    published.asset.name = format!("{prefix}-{version}-windows-arm64.exe");
    published.asset.url = format!(
        "https://github.com/{REPOSITORY}/releases/download/v{version}/{}",
        published.asset.name
    );
    published.validate(&version)?;
    Ok((directory, version, published))
}

fn portable_fixture() -> crate::Result<(PathBuf, String, policy::Installer)> {
    portable_fixture_named("SnapdragonBonsaiRunner")
}

#[test]
fn update_handoffs_reject_positional_records_and_duplicate_fields() -> crate::Result<()> {
    let scratch = crate::bounded_input::ScratchDir::new("Bonsai-Update-Handoff")?;
    let queued = scratch.join("chat-startup-fixture.update.json");
    let startup = scratch.join("chat-startup-fixture.json");
    fs::write(&startup, br#"{"ChatPath":"legacy.exe"}"#).map_err(|error| error.to_string())?;
    assert_eq!(startup_handoff(&queued)?["ChatPath"], "legacy.exe");
    for bytes in [
        br#"{"PortableExecutable":"first","Portable\u0045xecutable":"second"}"#.as_slice(),
        br#"{"ChatPath":"first","Chat\u0050ath":"second"}"#.as_slice(),
    ] {
        fs::write(&startup, bytes).map_err(|error| error.to_string())?;
        assert!(startup_handoff(&queued).is_err_and(|error| error.contains("duplicate JSON key")));
    }

    for (bytes, expected) in [
        (
            br#"[1,"C:\\installed","0.1.0"]"#.as_slice(),
            "Update handoff must be a JSON object.",
        ),
        (
            br#"{"schemaVersion":2,"distribution":"portable-executable","version":"0.1.0","releaseIdentity":"id","restart":false,"restart":true}"#.as_slice(),
            "duplicate JSON key",
        ),
    ] {
        fs::write(&queued, bytes).map_err(|error| error.to_string())?;
        assert!(apply_after_exit(&queued).is_err_and(|error| error.contains(expected)));
    }
    Ok(())
}

#[test]
fn portable_staging_accepts_snapdragon_and_legacy_executable_asset_names() -> crate::Result<()> {
    for prefix in ["SnapdragonBonsaiRunner", "SwiftBonsai2Runner"] {
        let (directory, version, published) = portable_fixture_named(prefix)?;
        let path = directory.join(&published.asset.name);
        let receipt = directory.join("verified-release.json");
        let identity = stage_portable_with(&directory, &version, &published, |destination| {
            fs::write(destination, b"original").map_err(|error| error.to_string())
        })?;
        assert_eq!(identity, published.release_identity()?);
        drop(verify_stage(&directory, &version, &published)?);
        fs::remove_file(path)
            .and_then(|()| fs::remove_file(receipt))
            .and_then(|()| fs::remove_dir(directory))
            .map_err(|error| error.to_string())?;
    }
    Ok(())
}

#[test]
fn portable_stage_repairs_poisoned_receipts_only_after_verified_download() -> crate::Result<()> {
    let (directory, version, published) = portable_fixture()?;
    let path = directory.join(&published.asset.name);
    let receipt = directory.join("verified-release.json");
    fs::write(&path, b"tampered").map_err(|error| error.to_string())?;
    fs::write(&receipt, b"damaged receipt").map_err(|error| error.to_string())?;
    assert!(
        stage_portable_with(&directory, &version, &published, |_| Err("offline".into())).is_err()
    );
    assert_eq!(
        fs::read(&receipt).map_err(|error| error.to_string())?,
        b"damaged receipt"
    );
    assert!(stage_portable_with(&directory, &version, &published, |_| Ok(())).is_err());
    assert_eq!(
        fs::read(&receipt).map_err(|error| error.to_string())?,
        b"damaged receipt"
    );
    let identity = stage_portable_with(&directory, &version, &published, |destination| {
        fs::write(destination, b"original").map_err(|error| error.to_string())
    })?;
    assert_eq!(identity, published.release_identity()?);
    assert_eq!(
        stage_portable_with(&directory, &version, &published, |_| Ok(()))?,
        identity
    );
    drop(verify_stage(&directory, &version, &published)?);
    assert_eq!(
        fs::read_dir(&directory)
            .map_err(|error| error.to_string())?
            .count(),
        2
    );
    fs::remove_file(path)
        .and_then(|()| fs::remove_file(receipt))
        .and_then(|()| fs::remove_dir(directory))
        .map_err(|error| error.to_string())
}

#[test]
fn cancelled_portable_staging_keeps_previous_receipt_and_unconfirmed_bytes() -> crate::Result<()> {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    let (directory, version, published) = portable_fixture()?;
    let path = directory.join(&published.asset.name);
    let receipt = directory.join("verified-release.json");
    fs::write(&receipt, b"previous receipt").map_err(|error| error.to_string())?;
    let cancelled = Arc::new(AtomicBool::new(false));
    crate::startup_cancel::with_peer_cancellation(&cancelled, || {
        assert!(
            stage_portable_with(&directory, &version, &published, |destination| {
                fs::write(destination, b"original").map_err(|error| error.to_string())?;
                cancelled.store(true, Ordering::Release);
                Ok(())
            })
            .is_err()
        );
    });
    assert_eq!(
        fs::read(&receipt).map_err(|error| error.to_string())?,
        b"previous receipt"
    );
    assert_eq!(
        fs::read(&path).map_err(|error| error.to_string())?,
        b"original"
    );
    fs::remove_file(path)
        .and_then(|()| fs::remove_file(receipt))
        .and_then(|()| fs::remove_dir(directory))
        .map_err(|error| error.to_string())
}

#[test]
fn fresh_portable_confirmation_replaces_stale_queue_and_binds_changed_publication()
-> crate::Result<()> {
    let (directory, version, published) = portable_fixture()?;
    let handoff = directory.join("chat-startup-fixture.update.json");
    fs::write(&handoff, b"stale or incomplete authorization").map_err(|error| error.to_string())?;
    let identity = published.release_identity()?;
    write_portable_handoff(&handoff, &version, &identity, &published, true)?;
    let confirmed = transfer::read_bounded(&handoff, 8192)?;
    let queued: PortableHandoff =
        serde_json::from_slice(&confirmed).map_err(|error| error.to_string())?;
    queued.verify(&published)?;
    assert!(queued.restart);
    write_portable_handoff(&handoff, &version, &identity, &published, false)?;
    let deferred = transfer::read_bounded(&handoff, 8192)?;
    let deferred_request: PortableHandoff =
        serde_json::from_slice(&deferred).map_err(|error| error.to_string())?;
    deferred_request.verify(&published)?;
    assert!(!deferred_request.restart);
    let mut changed = serde_json::to_value(&published).map_err(|error| error.to_string())?;
    changed["sourceRevision"] = "b".repeat(40).into();
    let changed: policy::Installer =
        serde_json::from_value(changed).map_err(|error| error.to_string())?;
    assert!(queued.verify(&changed).is_err());
    assert!(write_portable_handoff(&handoff, &version, &identity, &changed, true).is_err());
    assert_eq!(transfer::read_bounded(&handoff, 8192)?, deferred);
    let mut old_handoff = serde_json::to_value(&queued).map_err(|error| error.to_string())?;
    old_handoff
        .as_object_mut()
        .ok_or("Missing handoff object.")?
        .remove("restart");
    let old_handoff: PortableHandoff =
        serde_json::from_value(old_handoff).map_err(|error| error.to_string())?;
    assert!(old_handoff.restart);
    let mut legacy = serde_json::to_value(&queued).map_err(|error| error.to_string())?;
    legacy["schemaVersion"] = 1.into();
    let legacy: PortableHandoff =
        serde_json::from_value(legacy).map_err(|error| error.to_string())?;
    assert!(legacy.verify(&published).is_err());
    assert!(
        serde_json::from_value::<PortableHandoff>(json!({
            "schemaVersion": 2, "distribution": "portable-executable", "version": version
        }))
        .is_err()
    );
    fs::remove_file(handoff)
        .and_then(|()| fs::remove_dir(directory))
        .map_err(|error| error.to_string())
}

#[test]
fn final_stage_requires_published_identity_and_retains_immutable_ancestry() -> crate::Result<()> {
    let root = std::env::temp_dir().join(format!(
        "Bonsai-Update-Stage-{}",
        crate::startup_process::unique()
    ));
    external(&root)?;
    fs::create_dir(&root).map_err(|error| error.to_string())?;
    let version = Version::parse(env!("CARGO_PKG_VERSION"))?.next_for_test()?;
    let other_version = Version::parse(&version)?.next_for_test()?;
    let published = installer(&version)?;
    let path = root.join(&published.asset.name);
    let receipt = root.join("verified-release.json");
    let encoded = serde_json::to_vec(&published).map_err(|error| error.to_string())?;
    transfer::write_exclusive(&path, b"original")?;
    transfer::write_exclusive(&receipt, &encoded)?;
    let guard = verify_stage(&root, &version, &published)?;
    assert_eq!(guard.path(), path);
    assert!(fs::write(&path, b"tampered").is_err());
    assert!(fs::rename(&root, root.with_extension("moved")).is_err());
    drop(guard);

    // An attacker can change both the file and its cached hash. The online
    // published identity still rejects this internally consistent replacement.
    fs::write(&path, b"tampered").map_err(|error| error.to_string())?;
    let mut rewritten = serde_json::to_value(&published).map_err(|error| error.to_string())?;
    rewritten["asset"]["sha256"] = crate::identity::sha256(b"tampered").into();
    fs::write(
        &receipt,
        serde_json::to_vec(&rewritten).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    let error = verify_stage(&root, &version, &published)
        .err()
        .ok_or("Accepted a rewritten installer receipt.")?;
    assert!(error.contains("differs from the published release"));

    fs::write(&receipt, &encoded).map_err(|error| error.to_string())?;
    assert!(verify_stage(&root, &version, &published).is_err());
    fs::write(&path, b"original").map_err(|error| error.to_string())?;
    assert!(verify_stage(&root, &other_version, &published).is_err());
    fs::remove_file(&path)
        .and_then(|()| fs::remove_file(&receipt))
        .and_then(|()| fs::remove_dir(&root))
        .map_err(|error| error.to_string())
}

#[test]
fn portable_replacement_stage_accepts_legacy_repo_handoff_and_rejects_mismatched_or_foreign_receipts()
-> crate::Result<()> {
    let (directory, version, published) = portable_fixture_named("SwiftBonsai2Runner")?;
    let path = directory.join(&published.asset.name);
    let receipt = directory.join("verified-release.json");
    fs::write(&path, b"original").map_err(|error| error.to_string())?;
    let legacy = published
        .legacy_portable_handoff()
        .ok_or("Missing legacy portable handoff.")?;
    let canonical_id = published.release_identity()?;
    let legacy_id = legacy.release_identity()?;

    let encoded_legacy = serde_json::to_vec(&legacy).map_err(|error| error.to_string())?;
    fs::write(&receipt, &encoded_legacy).map_err(|error| error.to_string())?;
    assert!(verify_stage(&directory, &version, &published).is_err());
    drop(verify_portable_replacement_stage(
        &directory,
        &version,
        &published,
        Some(&legacy_id),
    )?);
    drop(verify_portable_replacement_stage(
        &directory, &version, &published, None,
    )?);
    assert!(
        verify_portable_replacement_stage(&directory, &version, &published, Some(&canonical_id))
            .is_err()
    );

    let encoded_canonical = serde_json::to_vec(&published).map_err(|error| error.to_string())?;
    fs::write(&receipt, &encoded_canonical).map_err(|error| error.to_string())?;
    drop(verify_portable_replacement_stage(
        &directory,
        &version,
        &published,
        Some(&canonical_id),
    )?);
    drop(verify_portable_replacement_stage(
        &directory, &version, &published, None,
    )?);
    assert!(
        verify_portable_replacement_stage(&directory, &version, &published, Some(&legacy_id))
            .is_err()
    );

    let mut foreign = legacy.clone();
    foreign.asset.url = format!(
        "https://github.com/symbiogenesis/SwiftBonsai2/releases/download/v{version}/{}",
        foreign.asset.name
    );
    let foreign_id = foreign.release_identity()?;
    fs::write(
        &receipt,
        serde_json::to_vec(&foreign).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    assert!(verify_portable_replacement_stage(&directory, &version, &published, None).is_err());
    assert!(
        verify_portable_replacement_stage(&directory, &version, &published, Some(&foreign_id))
            .is_err()
    );

    let mut tampered_receipt = legacy;
    tampered_receipt.asset.sha256 = "f".repeat(64);
    let tampered_id = tampered_receipt.release_identity()?;
    fs::write(
        &receipt,
        serde_json::to_vec(&tampered_receipt).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    assert!(verify_portable_replacement_stage(&directory, &version, &published, None).is_err());
    assert!(
        verify_portable_replacement_stage(&directory, &version, &published, Some(&tampered_id))
            .is_err()
    );

    fs::write(&receipt, &encoded_legacy).map_err(|error| error.to_string())?;
    fs::write(&path, b"tampered").map_err(|error| error.to_string())?;
    assert!(verify_portable_replacement_stage(&directory, &version, &published, None).is_err());
    assert!(
        verify_portable_replacement_stage(&directory, &version, &published, Some(&legacy_id))
            .is_err()
    );

    fs::remove_file(&path)
        .and_then(|()| fs::remove_file(&receipt))
        .and_then(|()| fs::remove_dir(&directory))
        .map_err(|error| error.to_string())?;

    let (directory, version, snapdragon_published) =
        portable_fixture_named("SnapdragonBonsaiRunner")?;
    let path = directory.join(&snapdragon_published.asset.name);
    let receipt = directory.join("verified-release.json");
    fs::write(&path, b"original").map_err(|error| error.to_string())?;
    let mut synthetic = snapdragon_published.clone();
    synthetic.asset.url = format!(
        "https://github.com/{LEGACY_REPOSITORY}/releases/download/v{version}/{}",
        synthetic.asset.name
    );
    let synthetic_id = synthetic.release_identity()?;
    fs::write(
        &receipt,
        serde_json::to_vec(&synthetic).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    assert!(
        verify_portable_replacement_stage(&directory, &version, &snapdragon_published, None)
            .is_err()
    );
    assert!(
        verify_portable_replacement_stage(
            &directory,
            &version,
            &snapdragon_published,
            Some(&synthetic_id),
        )
        .is_err()
    );

    fs::remove_file(path)
        .and_then(|()| fs::remove_file(receipt))
        .and_then(|()| fs::remove_dir(directory))
        .map_err(|error| error.to_string())
}

#[test]
fn missing_update_handoff_is_an_error() {
    let path = std::env::temp_dir().join(format!(
        "Bonsai-Missing-Update-{}.json",
        crate::startup_process::unique()
    ));
    assert!(apply_after_exit(&path).is_err());
}

#[test]
fn release_catalog_requires_complete_pages_and_retains_later_newest_release() -> crate::Result<()> {
    let mut calls = Vec::new();
    let bytes = collect_releases(|page| {
        calls.push(page);
        serde_json::to_vec(&if page == 1 {
            vec![json!({"tag_name": "v0.1.0"}); 100]
        } else {
            vec![json!({"tag_name": "v0.9.0"})]
        })
        .map_err(|error| error.to_string())
    })?;
    let entries: Vec<Value> = serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;
    assert_eq!(calls, vec![1, 2]);
    assert_eq!(entries.len(), 101);
    assert_eq!(entries[100]["tag_name"], "v0.9.0");
    assert!(collect_releases(|_| Ok(b"{}".to_vec())).is_err());
    assert!(
        collect_releases(
            |_| serde_json::to_vec(&vec![json!({}); 101]).map_err(|error| error.to_string())
        )
        .is_err()
    );
    let mut calls = 0;
    assert!(
        collect_releases(|_| {
            calls += 1;
            serde_json::to_vec(&vec![json!({}); 100]).map_err(|error| error.to_string())
        })
        .is_err()
    );
    assert_eq!(calls, 3);
    assert!(
        collect_releases(|page| if page == 1 {
            serde_json::to_vec(&vec![json!({}); 100]).map_err(|error| error.to_string())
        } else {
            Err("offline".into())
        })
        .is_err()
    );
    Ok(())
}

#[test]
fn replacement_stage_lookup_prefers_current_dir_and_falls_back_to_legacy_updates()
-> crate::Result<()> {
    let root = std::env::temp_dir().join(format!(
        "Bonsai-Replace-Stage-{}",
        crate::startup_process::unique()
    ));
    external(&root)?;
    let current_updates = root.join("SnapdragonBonsai/updates");
    let legacy_updates = root.join("SwiftBonsai2/updates");
    let version = Version::parse(env!("CARGO_PKG_VERSION"))?.next_for_test()?;
    let current_ver = current_updates.join(&version);
    let legacy_ver = legacy_updates.join(&version);
    fs::create_dir_all(&current_ver).map_err(|error| error.to_string())?;
    fs::create_dir_all(&legacy_ver).map_err(|error| error.to_string())?;

    assert!(staged_for_replacement_in(&current_updates, Some(&legacy_updates), "invalid").is_err());
    assert_eq!(
        staged_for_replacement_in(&current_updates, Some(&legacy_updates), &version)?,
        None
    );

    fs::write(legacy_ver.join("verified-release.json"), b"{}")
        .map_err(|error| error.to_string())?;
    assert_eq!(
        staged_for_replacement_in(&current_updates, Some(&legacy_updates), &version)?,
        Some(legacy_ver.clone())
    );

    fs::write(current_ver.join("verified-release.json"), b"{}")
        .map_err(|error| error.to_string())?;
    assert_eq!(
        staged_for_replacement_in(&current_updates, Some(&legacy_updates), &version)?,
        Some(current_ver)
    );

    crate::fs_guard::remove_dir_all_with_retry(&root).map_err(|error| error.to_string())
}

#[test]
fn obsolete_cache_pruning_preserves_http_locked_newer_and_kept_bundles() -> crate::Result<()> {
    let root = std::env::temp_dir().join(format!(
        "Bonsai-Prune-Caches-{}",
        crate::startup_process::unique()
    ));
    external(&root)?;
    let updates_root = root.join("updates");
    let http_dir = updates_root.join("http");
    let older_unlocked = updates_root.join("0.1.0");
    let current_unlocked = updates_root.join(env!("CARGO_PKG_VERSION"));
    let current_version = Version::parse(env!("CARGO_PKG_VERSION"))?;
    let newer_version = current_version.next_for_test()?;
    let newer_unlocked = updates_root.join(&newer_version);
    let locked_older = updates_root.join("0.0.1");
    for dir in [
        &http_dir,
        &older_unlocked,
        &current_unlocked,
        &newer_unlocked,
        &locked_older,
    ] {
        fs::create_dir_all(dir).map_err(|error| error.to_string())?;
    }
    fs::write(http_dir.join("releases-1.body"), b"[]").map_err(|error| error.to_string())?;
    fs::write(older_unlocked.join("old.exe"), b"old").map_err(|error| error.to_string())?;
    fs::write(newer_unlocked.join("new.exe"), b"new").map_err(|error| error.to_string())?;
    let update_lock = crate::startup_cache::lock_file(&locked_older.join("update.lock"))?;

    let removed_updates = prune_obsolete_updates_in(&updates_root, current_version)?;
    assert_eq!(removed_updates, 2);
    assert!(http_dir.exists());
    assert!(newer_unlocked.exists());
    assert!(locked_older.exists());
    assert!(!older_unlocked.exists());
    assert!(!current_unlocked.exists());
    drop(update_lock);

    let bundles_root = root.join("application-bundles");
    let keep_active = "a".repeat(24);
    let keep_staged = "b".repeat(24);
    let obsolete_bundle = "c".repeat(24);
    let locked_bundle = "d".repeat(24);
    let non_hex_dir = "custom-notes";
    for name in [
        keep_active.as_str(),
        keep_staged.as_str(),
        obsolete_bundle.as_str(),
        locked_bundle.as_str(),
        non_hex_dir,
    ] {
        fs::create_dir_all(bundles_root.join(name)).map_err(|error| error.to_string())?;
    }
    let bundle_lock =
        crate::startup_cache::lock_file(&bundles_root.join(&locked_bundle).join("package.lock"))?;

    let removed_bundles = prune_obsolete_bundles_in(&bundles_root, &[&keep_active, &keep_staged])?;
    assert_eq!(removed_bundles, 1);
    assert!(bundles_root.join(&keep_active).exists());
    assert!(bundles_root.join(&keep_staged).exists());
    assert!(bundles_root.join(&locked_bundle).exists());
    assert!(bundles_root.join(non_hex_dir).exists());
    assert!(!bundles_root.join(&obsolete_bundle).exists());
    drop(bundle_lock);

    crate::fs_guard::remove_dir_all_with_retry(&root).map_err(|error| error.to_string())
}

#[test]
fn obsolete_bundle_pruning_preserves_a_running_bundles_entire_cache() -> crate::Result<()> {
    let root = crate::bounded_input::ScratchDir::new("active-bundle-pruning")?;
    let name = "a".repeat(24);
    let bundle = root.join(&name);
    let bin = bundle.join("versions").join("current").join("bin");
    fs::create_dir_all(&bin).map_err(|error| error.to_string())?;
    drop(crate::startup_cache::lock_file(
        &bundle.join("package.lock"),
    )?);
    let files = [
        (bundle.join("active.json"), "active selection"),
        (bundle.join("separate-receipt.json"), "separate metadata"),
        (bin.join("bonsai-chat.exe"), "current executable"),
    ];
    for (path, bytes) in &files {
        fs::write(path, bytes).map_err(|error| error.to_string())?;
    }
    let mut held = std::collections::BTreeMap::new();
    // Hold the cache-root lease that a launcher takes as part of its ancestry.
    // Leave children unlocked so enumeration order cannot hide premature deletion.
    crate::bounded_input::hold_directory_chain(&bundle, &mut held, true, 3)?;

    assert_eq!(prune_obsolete_bundles_in(&root, &[])?, 0);
    for (path, bytes) in &files {
        assert_eq!(
            fs::read_to_string(path).map_err(|error| error.to_string())?,
            *bytes
        );
    }
    drop(held);
    assert_eq!(prune_obsolete_bundles_in(&root, &[])?, 1);
    assert!(!bundle.exists());
    Ok(())
}

#[test]
fn prune_locked_directory_removes_unlocked_and_skips_locked_or_redirect() -> crate::Result<()> {
    let root = std::env::temp_dir().join(format!(
        "Bonsai-Prune-LockedDir-{}",
        crate::startup_process::unique()
    ));
    external(&root)?;

    // 1. Unlocked directory with nested subdir + files is pruned cleanly.
    let unlocked = root.join("unlocked");
    fs::create_dir_all(unlocked.join("nested")).map_err(|e| e.to_string())?;
    fs::write(unlocked.join("nested").join("payload.bin"), b"old").map_err(|e| e.to_string())?;
    assert!(prune_locked_directory(&unlocked, "update.lock"));
    assert!(!unlocked.exists());

    // 2. Locked directory is skipped and its files survive.
    let locked = root.join("locked");
    fs::create_dir_all(&locked).map_err(|e| e.to_string())?;
    fs::write(locked.join("keep.bin"), b"keep").map_err(|e| e.to_string())?;
    let guard = crate::startup_cache::lock_file(&locked.join("update.lock"))?;
    assert!(!prune_locked_directory(&locked, "update.lock"));
    assert!(locked.join("keep.bin").is_file());
    drop(guard);

    // 3. Directory containing a junction is rejected without deleting target contents.
    let redirected = root.join("redirected");
    let target = root.join("outside-target");
    let sentinel = target.join("sentinel.txt");
    fs::create_dir_all(&redirected).map_err(|e| e.to_string())?;
    fs::create_dir_all(&target).map_err(|e| e.to_string())?;
    fs::write(&sentinel, b"must-survive").map_err(|e| e.to_string())?;
    let junction = redirected.join("link");
    let mklink = std::process::Command::new("cmd")
        .args([
            "/c",
            "mklink",
            "/J",
            &junction.to_string_lossy(),
            &target.to_string_lossy(),
        ])
        .output()
        .map_err(|e| e.to_string())?;
    assert!(mklink.status.success(), "mklink /J failed");
    assert!(!prune_locked_directory(&redirected, "update.lock"));
    assert!(sentinel.is_file());
    let _ = fs::remove_dir(&junction);

    crate::fs_guard::remove_dir_all_with_retry(&root).map_err(|error| error.to_string())
}
