//! Cross-repository wire compatibility and evidence invalidation regressions.

use super::*;
use serde_json::{Value, json};

const RUNTIME: &str = include_str!("../../tests/fixtures/runtime-capabilities-v1.json");

#[test]
fn snapdragon_evidence_preserves_x2_extreme_and_rejects_family_relabeling() {
    for (name, family) in [
        ("Qualcomm Snapdragon X Elite", SnapdragonFamily::XElite),
        (
            "Snapdragon(R) X Elite - X1E78100 - Qualcomm(R) Oryon(TM) CPU",
            SnapdragonFamily::XElite,
        ),
        (
            "Snapdragon(R) X2 Elite Extreme - X2E-96-100 - Qualcomm(R) Oryon(TM) CPU",
            SnapdragonFamily::X2EliteExtreme,
        ),
        (
            "Qualcomm(R) Snapdragon(R) X2 Elite(TM) Extreme - X2E-94-100",
            SnapdragonFamily::X2EliteExtreme,
        ),
    ] {
        assert_eq!(SnapdragonFamily::from_processor_name(name), Some(family));
        assert_eq!(
            SnapdragonFamily::from_evidence(family.device_model(), Some(name)),
            Some(family)
        );
        for other in [SnapdragonFamily::XElite, SnapdragonFamily::X2EliteExtreme] {
            if other != family {
                assert_eq!(
                    SnapdragonFamily::from_evidence(other.device_model(), Some(name)),
                    None
                );
            }
        }
    }
    assert_eq!(
        SnapdragonFamily::from_evidence("Snapdragon X Elite", None),
        Some(SnapdragonFamily::XElite)
    );
    assert_eq!(
        SnapdragonFamily::from_evidence("Snapdragon X2 Elite Extreme", None),
        None
    );
    for name in [
        "Snapdragon X3 Elite",
        "Snapdragon X Plus",
        "Snapdragon X Elite Extreme",
        "Snapdragon X2 Elite",
        "Snapdragon(R) X2 Elite - X2E-88-100",
        "unverified Snapdragon X2 Elite",
        "Snapdragon X2 Elite\n",
    ] {
        assert_eq!(SnapdragonFamily::from_processor_name(name), None, "{name}");
    }
    assert_eq!(
        SnapdragonFamily::from_processor_name(&"x".repeat(513)),
        None
    );
    assert_eq!(
        SnapdragonFamily::from_evidence("unknown", Some("Snapdragon X2 Elite Extreme")),
        None
    );
    for name in ["Snapdragon X2 Elite", "Snapdragon X2 Elite Extreme"] {
        assert_eq!(
            SnapdragonFamily::from_evidence("Snapdragon X2 Elite", Some(name)),
            None
        );
    }
    assert_eq!(
        SnapdragonFamily::default_native_row_workers(Some(SnapdragonFamily::XElite)),
        8
    );
    assert_eq!(
        SnapdragonFamily::default_native_row_workers(Some(SnapdragonFamily::X2EliteExtreme)),
        8
    );
    assert_eq!(SnapdragonFamily::default_native_row_workers(None), 4);
    assert_eq!(
        SnapdragonFamily::default_native_row_worker_budget(Some(SnapdragonFamily::XElite)),
        (8, 12)
    );
    assert_eq!(
        SnapdragonFamily::default_native_row_worker_budget(Some(SnapdragonFamily::X2EliteExtreme)),
        (8, 16)
    );
    assert_eq!(
        SnapdragonFamily::default_native_row_worker_budget(None),
        (4, 4)
    );
}

#[test]
fn snapdragon_processor_sku_requires_one_scoped_family_match() {
    for (name, sku) in [
        ("Snapdragon(R) X Elite - X1E78100", "X1E-78-100"),
        ("Qualcomm Snapdragon X Elite - x1e-78-100", "X1E-78-100"),
        ("Snapdragon X2 Elite Extreme - X2E94100", "X2E-94-100"),
        (
            "Qualcomm(R) Snapdragon(R) X2 Elite(TM) Extreme - X2E-96-100 - Oryon(TM) CPU",
            "X2E-96-100",
        ),
    ] {
        assert_eq!(SnapdragonFamily::observed_processor_sku(name), Some(sku));
    }
    for name in [
        "Snapdragon X Elite",
        "Snapdragon X2 Elite Extreme",
        "Snapdragon X Elite - X2E-94-100",
        "Snapdragon X2 Elite - X2E-94-100",
        "Snapdragon X2 Elite Extreme - X2E-88-100",
        "Snapdragon X2 Elite Extreme - X2E-96-100 / X2E-94-100",
        "Snapdragon X2 Elite Extreme - X2E-94-100 / X2E-99-100",
        "Snapdragon X2 Elite Extreme - X2E-94-100-extra",
        "Snapdragon X2 Elite Extreme - X2E-94-100\n",
        "X2E-94-100",
    ] {
        assert_eq!(
            SnapdragonFamily::observed_processor_sku(name),
            None,
            "{name}"
        );
    }
}

fn key() -> Value {
    json!({
        "schema_version": 1,
        "objective": "interactive",
        "model_sha256": "1".repeat(64),
        "adapter": {"kind": "none"},
        "runtime": {
            "archive_sha256": "2".repeat(64),
            "source_revision": "3".repeat(40),
            "target": {"architecture": "aarch64", "os": "windows", "environment": "msvc"}
        },
        "capability_class_sha256": "4".repeat(64),
        "backend_driver_sha256": "5".repeat(64),
        "graph_contract": "qwen35-text-v1:nonflash-f16:kv-f16:gdn-f32:prism-arm64-fused-v1",
        "state_layout": "kv-f16:gdn-f32",
        "settings_sha256": "6".repeat(64),
        "workload": {
            "context_tokens": 8192,
            "minimum_prompt_tokens": 1,
            "maximum_prompt_tokens": 4096,
            "maximum_output_tokens": 4096,
            "state": "fresh"
        }
    })
}

fn receipt(compatibility: &Value) -> Value {
    json!({
        "schema_version": 1,
        "compatibility": compatibility,
        "tested_main_revision": "7".repeat(40),
        "ci_run_id": "123456789",
        "capture_sha256": "8".repeat(64),
        "verdict": "unknown",
        "energy_verdict": "unknown"
    })
}

#[test]
fn frozen_prism_report_is_scoped_discovery_and_rejects_hostile_claims() -> Result<(), String> {
    let report = RuntimeCapabilities::from_json(RUNTIME)?;
    assert!(report.target().is_windows_arm64());
    assert!(report.neon_build_eligible());
    assert!(
        report.declares_contract("qwen35-text-v1:nonflash-f16:kv-f16:gdn-f32:prism-arm64-fused-v1")
    );
    assert!(!report.declares_contract("vulkan"));
    let valid: Value = parse(RUNTIME)?;
    for (pointer, replacement) in [
        ("/schema_version", json!(2)),
        ("/schema_version", json!("1")),
        ("/kind", json!("runner-host-capabilities")),
        ("/runtime/name", json!("other-runtime")),
        ("/runtime/version", json!("x".repeat(193))),
        ("/runtime/target/architecture", json!("x86_64")),
        ("/runtime/target/os", json!("linux")),
        ("/cpu/scalar", json!(false)),
        ("/cpu/neon_build_eligible", json!("true")),
        ("/backends/vulkan", json!("available")),
        ("/qualification", json!("passed")),
        ("/supported_contracts", json!([])),
        ("/supported_contracts", json!(["same", "same"])),
        ("/supported_contracts", json!(vec!["x"; 17])),
        ("/supported_contracts", json!(["invalid\ncontract"])),
    ] {
        let mut changed = valid.clone();
        *changed
            .pointer_mut(pointer)
            .ok_or("Invalid test pointer.")? = replacement;
        assert!(
            RuntimeCapabilities::from_json(&changed.to_string()).is_err(),
            "{pointer}"
        );
    }
    for pointer in ["", "/runtime", "/runtime/target", "/cpu", "/backends"] {
        let mut changed = valid.clone();
        changed
            .pointer_mut(pointer)
            .and_then(Value::as_object_mut)
            .ok_or("Invalid fixture object.")?
            .insert("unreviewed".into(), json!(true));
        assert!(RuntimeCapabilities::from_json(&changed.to_string()).is_err());
    }
    assert!(RuntimeCapabilities::from_json(&" ".repeat(MAX_DOCUMENT_BYTES + 1)).is_err());
    assert!(
        RuntimeCapabilities::from_json(&RUNTIME.replacen(
            "\"schema_version\": 1",
            "\"schema_version\": 1, \"schema_version\": 1",
            1
        ))
        .is_err()
    );
    let mut scalar_only = valid;
    scalar_only["runtime"]["target"]["architecture"] = json!("x86_64");
    scalar_only["cpu"]["neon_build_eligible"] = json!(false);
    let scalar_only = RuntimeCapabilities::from_json(&scalar_only.to_string())?;
    assert!(!scalar_only.target().is_windows_arm64());
    assert!(!scalar_only.neon_build_eligible());
    Ok(())
}

#[test]
fn evidence_keys_invalidate_on_each_immutable_compatibility_change() -> Result<(), String> {
    let valid = key();
    let current = ProfileCompatibilityKey::from_json(&valid.to_string())?;
    let evidence = ProfileEvidence::from_json(&receipt(&valid).to_string())?;
    // The unknown verdict deliberately still matches structurally; this API
    // cannot grant qualification or admission from a receipt's asserted status.
    assert!(evidence.applies_to(&current));
    for (pointer, replacement) in [
        ("/objective", json!("battery")),
        ("/model_sha256", json!("a".repeat(64))),
        (
            "/adapter",
            json!({"kind": "artifact", "sha256": "a".repeat(64)}),
        ),
        ("/runtime/archive_sha256", json!("a".repeat(64))),
        ("/runtime/source_revision", json!("a".repeat(40))),
        ("/runtime/target/architecture", json!("x86_64")),
        ("/capability_class_sha256", json!("a".repeat(64))),
        ("/backend_driver_sha256", json!("a".repeat(64))),
        ("/graph_contract", json!("other-contract")),
        ("/state_layout", json!("other-state")),
        ("/settings_sha256", json!("a".repeat(64))),
        ("/workload/context_tokens", json!(16384)),
        ("/workload/minimum_prompt_tokens", json!(2)),
        ("/workload/maximum_prompt_tokens", json!(4095)),
        ("/workload/maximum_output_tokens", json!(4095)),
        ("/workload/state", json!("reused")),
    ] {
        let mut changed = valid.clone();
        *changed
            .pointer_mut(pointer)
            .ok_or("Invalid test pointer.")? = replacement;
        let changed = ProfileCompatibilityKey::from_json(&changed.to_string())?;
        assert!(!evidence.applies_to(&changed), "{pointer}");
    }
    assert_eq!(
        serde_json::to_value(&current).map_err(|error| error.to_string())?,
        valid
    );
    Ok(())
}

#[test]
fn unknown_identity_and_impossible_reservations_never_become_keys() -> Result<(), String> {
    let valid = key();
    for (pointer, replacement) in [
        ("/schema_version", json!(2)),
        ("/model_sha256", Value::Null),
        ("/model_sha256", json!("A".repeat(64))),
        ("/adapter", Value::Null),
        ("/adapter", json!({"kind": "unknown"})),
        ("/adapter", json!({"kind": "none", "sha256": null})),
        ("/adapter", json!({"kind": "artifact", "sha256": "unknown"})),
        (
            "/adapter",
            json!({"kind": "none", "sha256": "a".repeat(64)}),
        ),
        ("/capability_class_sha256", json!("unknown")),
        ("/backend_driver_sha256", Value::Null),
        ("/runtime/source_revision", json!("main")),
        ("/runtime/target/architecture", json!("unknown")),
        ("/runtime/target/os", json!("unknown")),
        ("/runtime/target/environment", json!("unknown")),
        ("/graph_contract", json!("unknown")),
        ("/state_layout", json!("UNKNOWN")),
        ("/workload/maximum_output_tokens", json!(0)),
        ("/workload/maximum_output_tokens", json!(4097)),
        ("/workload/maximum_prompt_tokens", json!(u32::MAX)),
        ("/workload/minimum_prompt_tokens", json!(4097)),
        ("/workload/minimum_prompt_tokens", json!(0)),
        ("/workload/state", json!("unknown")),
    ] {
        let mut changed = valid.clone();
        *changed
            .pointer_mut(pointer)
            .ok_or("Invalid test pointer.")? = replacement;
        assert!(
            ProfileCompatibilityKey::from_json(&changed.to_string()).is_err(),
            "{pointer}"
        );
    }
    for name in valid.as_object().ok_or("Invalid fixture.")?.keys() {
        let mut changed = valid.clone();
        changed
            .as_object_mut()
            .ok_or("Invalid fixture.")?
            .remove(name);
        assert!(
            ProfileCompatibilityKey::from_json(&changed.to_string()).is_err(),
            "{name}"
        );
    }
    let duplicate = valid.to_string().replace(
        "\"kind\":\"none\"",
        "\"kind\":\"artifact\",\"kind\":\"none\"",
    );
    assert!(ProfileCompatibilityKey::from_json(&duplicate).is_err());
    Ok(())
}

#[test]
fn battery_pass_requires_energy_evidence_and_fallback_reasons_are_value_free() -> Result<(), String>
{
    let mut battery = key();
    battery["objective"] = json!("battery");
    let mut evidence = receipt(&battery);
    evidence["verdict"] = json!("passed");
    assert!(ProfileEvidence::from_json(&evidence.to_string()).is_err());
    evidence["energy_verdict"] = json!("passed");
    assert!(ProfileEvidence::from_json(&evidence.to_string()).is_ok());
    for (name, replacement) in [
        ("schema_version", json!(2)),
        ("tested_main_revision", json!("main")),
        ("capture_sha256", json!("unknown")),
        ("ci_run_id", json!("https://example.test/run")),
        ("ci_run_id", json!(123)),
        ("ci_run_id", json!("")),
        ("verdict", json!("accepted")),
        ("additional", json!(true)),
    ] {
        let mut changed = evidence.clone();
        changed[name] = replacement;
        assert!(
            ProfileEvidence::from_json(&changed.to_string()).is_err(),
            "{name}"
        );
    }
    assert_eq!(
        serde_json::to_value(FallbackReason::StaleEvidence).map_err(|error| error.to_string())?,
        json!("stale-evidence")
    );
    assert!(serde_json::from_value::<FallbackReason>(json!("driver-name:private")).is_err());
    Ok(())
}

#[test]
fn hardware_contracts_reject_positional_json_arrays() -> Result<(), String> {
    let report: Value = parse(RUNTIME)?;
    assert!(RuntimeCapabilities::from_json("[]").is_err());
    for (pointer, array) in [
        (
            "/runtime",
            json!(["prism-inference", "0.1.41", ["aarch64", "windows", "msvc"]]),
        ),
        ("/runtime/target", json!(["aarch64", "windows", "msvc"])),
        ("/cpu", json!([true, true])),
        ("/backends", json!(["unavailable", "unavailable"])),
    ] {
        let mut changed = report.clone();
        *changed
            .pointer_mut(pointer)
            .ok_or("Invalid report pointer.")? = array;
        assert!(
            RuntimeCapabilities::from_json(&changed.to_string()).is_err(),
            "{pointer}"
        );
    }

    let valid_key = key();
    assert!(ProfileCompatibilityKey::from_json("[]").is_err());
    for (pointer, array) in [
        ("/adapter", json!(["none"])),
        (
            "/runtime",
            json!([
                "0".repeat(64),
                "a".repeat(40),
                ["aarch64", "windows", "msvc"]
            ]),
        ),
        ("/runtime/target", json!(["aarch64", "windows", "msvc"])),
        ("/workload", json!([8192, 1, 4096, 4096, "fresh"])),
    ] {
        let mut changed = valid_key.clone();
        *changed.pointer_mut(pointer).ok_or("Invalid key pointer.")? = array;
        assert!(
            ProfileCompatibilityKey::from_json(&changed.to_string()).is_err(),
            "{pointer}"
        );
    }

    let valid_receipt = receipt(&valid_key);
    assert!(ProfileEvidence::from_json("[]").is_err());
    let mut bad_receipt = valid_receipt;
    bad_receipt["compatibility"] = json!([]);
    assert!(ProfileEvidence::from_json(&bad_receipt.to_string()).is_err());
    Ok(())
}

#[test]
fn frozen_profile_classes_and_ceilings_validate_and_reject_invalid_bounds() -> Result<(), String> {
    let classes = [
        (ProfileClass::Creative, "creative", Objective::Interactive),
        (ProfileClass::Daily, "daily", Objective::Interactive),
        (
            ProfileClass::LongContext,
            "long-context",
            Objective::Interactive,
        ),
        (ProfileClass::Battery, "battery", Objective::Battery),
    ];
    for (class, expected_name, expected_objective) in classes {
        assert_eq!(class.name(), expected_name);
        assert_eq!(class.objective(), expected_objective);
        assert_eq!(
            serde_json::to_value(class).map_err(|error| error.to_string())?,
            json!(expected_name)
        );
        let ceilings = class.frozen_ceilings();
        ceilings.validate(class)?;
        let raw = serde_json::to_value(ceilings).map_err(|error| error.to_string())?;
        assert_eq!(
            ProfileCeilings::from_json(&raw.to_string(), class)?,
            ceilings
        );
    }

    assert!(ProfileCeilings::from_json("[]", ProfileClass::Daily).is_err());
    let daily_json =
        serde_json::to_value(ProfileClass::Daily.frozen_ceilings()).map_err(|e| e.to_string())?;
    let mut extra = daily_json.clone();
    extra
        .as_object_mut()
        .ok_or("Invalid ceiling fixture.")?
        .insert("unreviewed".into(), json!(true));
    assert!(ProfileCeilings::from_json(&extra.to_string(), ProfileClass::Daily).is_err());

    for (field, value) in [
        ("max_job_commit_bytes", json!(0)),
        ("max_system_commit_bytes", json!(GIB)),
        ("max_physical_bytes", json!(0)),
        ("max_energy_uj", json!(0)),
        ("max_complete_task_ns", json!(0)),
        ("max_input_to_frame_ns", json!(0)),
        ("max_stop_retry_ns", json!(0)),
        ("max_temp_milli_c", json!(0)),
    ] {
        let mut changed = daily_json.clone();
        changed[field] = value;
        assert!(
            ProfileCeilings::from_json(&changed.to_string(), ProfileClass::Daily).is_err(),
            "{field}"
        );
    }

    let mut battery_without_energy =
        serde_json::to_value(ProfileClass::Battery.frozen_ceilings()).map_err(|e| e.to_string())?;
    battery_without_energy["max_energy_uj"] = Value::Null;
    assert!(
        ProfileCeilings::from_json(&battery_without_energy.to_string(), ProfileClass::Battery)
            .is_err()
    );

    assert_eq!(
        serde_json::to_value(CeilingViolation::Responsiveness).map_err(|e| e.to_string())?,
        json!("responsiveness")
    );
    Ok(())
}

#[test]
fn speculative_mode_and_accelerator_trial_options_default_off_and_preserve_budgets()
-> Result<(), String> {
    assert_eq!(SpeculativeMode::default(), SpeculativeMode::None);
    assert!(!SpeculativeMode::None.is_enabled());
    assert!(SpeculativeMode::Suffix.is_enabled());
    assert!(SpeculativeMode::Mtp.is_enabled());
    for (mode, expected) in [
        (SpeculativeMode::None, "none"),
        (SpeculativeMode::Suffix, "suffix"),
        (SpeculativeMode::Mtp, "mtp"),
    ] {
        assert_eq!(mode.as_str(), expected);
        assert_eq!(SpeculativeMode::from_cli(expected), Some(mode));
        assert_eq!(
            serde_json::to_value(mode).map_err(|err| err.to_string())?,
            json!(expected)
        );
        let decoded: SpeculativeMode =
            serde_json::from_value(json!(expected)).map_err(|err| err.to_string())?;
        assert_eq!(decoded, mode);
    }
    for invalid in ["", "MTP", "ngram", "suffix-mtp", "mtp\n"] {
        assert_eq!(SpeculativeMode::from_cli(invalid), None, "{invalid}");
    }

    let defaults = AcceleratorTrialOptions::default();
    assert!(!defaults.hexagon_full_residency);
    assert!(!defaults.hexagon_prefill_n_gt_1);
    assert!(!defaults.vulkan_coopmat_prefill);
    assert!(!defaults.vulkan_chunkwise_gdn);
    assert!(!defaults.any_enabled());

    let empty: AcceleratorTrialOptions =
        serde_json::from_str("{}").map_err(|err| err.to_string())?;
    assert_eq!(empty, defaults);
    assert!(serde_json::from_str::<AcceleratorTrialOptions>(r#"{"unknown_flag":true}"#).is_err());

    let opted_in: AcceleratorTrialOptions = serde_json::from_str(
        r#"{"hexagon_full_residency":true,"hexagon_prefill_n_gt_1":true,"vulkan_coopmat_prefill":true,"vulkan_chunkwise_gdn":true}"#,
    )
    .map_err(|err| err.to_string())?;
    assert!(opted_in.any_enabled());
    assert!(opted_in.hexagon_full_residency);
    assert!(opted_in.hexagon_prefill_n_gt_1);
    assert!(opted_in.vulkan_coopmat_prefill);
    assert!(opted_in.vulkan_chunkwise_gdn);

    // X1 (8/12) and X2 (8/16) decode/prefill worker budgets remain unchanged.
    assert_eq!(
        SnapdragonFamily::default_native_row_worker_budget(Some(SnapdragonFamily::XElite)),
        (8, 12)
    );
    assert_eq!(
        SnapdragonFamily::default_native_row_worker_budget(Some(SnapdragonFamily::X2EliteExtreme)),
        (8, 16)
    );
    assert_eq!(
        SnapdragonFamily::default_native_row_worker_budget(None),
        (4, 4)
    );
    Ok(())
}
