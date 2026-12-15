use super::*;
use crate::hardware::{Objective, ProfileCompatibilityKey, ProfileEvidence};
use serde_json::json;

const GIB: u64 = 1024 * 1024 * 1024;

struct Evidence {
    key: ProfileCompatibilityKey,
    receipt: ProfileEvidence,
    comparison: String,
}

impl Evidence {
    fn new() -> Result<Self, String> {
        let key = ProfileCompatibilityKey::from_json(
            &json!({"schema_version":1, "objective":Objective::Interactive,
                "model_sha256":"a".repeat(64), "adapter":{"kind":"none"},
                "runtime":{"archive_sha256":"b".repeat(64),"source_revision":"c".repeat(40),
                    "target":{"architecture":"aarch64","os":"windows","environment":"msvc"}},
                "capability_class_sha256":"d".repeat(64),"backend_driver_sha256":"e".repeat(64),
                "graph_contract":"swift-pq2","state_layout":"hybrid-fp32-fp16",
                "settings_sha256":"f".repeat(64),
                "workload":{"context_tokens":8192,"minimum_prompt_tokens":1,
                    "maximum_prompt_tokens":4096,"maximum_output_tokens":4096,"state":"fresh"}})
            .to_string(),
        )?;
        let receipt = ProfileEvidence::from_json(
            &json!({"schema_version":1,"compatibility":key,
                "tested_main_revision":"1".repeat(40),"ci_run_id":"123",
                "capture_sha256":"2".repeat(64),"verdict":"passed","energy_verdict":"unknown"})
            .to_string(),
        )?;
        Ok(Self {
            key,
            receipt,
            comparison: "3".repeat(64),
        })
    }

    fn profile(&self, id: &'static str, backend: Backend, latency: u64) -> Profile<'_> {
        Profile {
            observation: Observation {
                id,
                current: &self.key,
                evidence: &self.receipt,
                independently_reviewed: true,
                ready_and_admitted: true,
                placement: Placement {
                    prefill: backend,
                    decode: backend,
                },
                phase_handoff_reviewed: false,
                comparison_sha256: &self.comparison,
                complete_task_ns: latency,
                upper_task_ns: latency,
                energy_uj: None,
                upper_energy_uj: None,
            },
            resources: ResourceCharge {
                job_commit_bytes: 8 * GIB,
                system_commit_bytes: 9 * GIB,
                physical_bytes: if backend == Backend::Cpu {
                    10 * GIB
                } else {
                    14 * GIB
                },
                adreno_bytes: if backend == Backend::Adreno {
                    4 * GIB
                } else {
                    0
                },
                hexagon_bytes: if backend == Backend::Hexagon {
                    4 * GIB
                } else {
                    0
                },
            },
            backend: BackendStatus::Ready,
        }
    }
}

fn budgets() -> LiveBudgets {
    LiveBudgets {
        available_physical_bytes: Some(24 * GIB),
        available_commit_bytes: Some(20 * GIB),
        job_limit_bytes: 12 * GIB,
        adreno_available_bytes: Some(5 * GIB),
        hexagon_available_bytes: Some(5 * GIB),
    }
}

fn reservation() -> Reservation {
    Reservation {
        prompt_tokens: 100,
        output_tokens: 4096,
        state: StateUse::Fresh,
    }
}

#[test]
fn changed_live_budgets_choose_eligible_plan_without_reducing_output() -> Result<(), String> {
    let fixture = Evidence::new()?;
    let cpu = fixture.profile("cpu", Backend::Cpu, 100);
    let npu = fixture.profile("npu", Backend::Hexagon, 60);
    let gpu = fixture.profile("gpu", Backend::Adreno, 70);
    let selection = select(
        &cpu,
        &[npu, gpu],
        reservation(),
        budgets(),
        Intent::Automatic,
    )?;
    assert_eq!(selection.recommendation.profile_id, "npu");
    assert_eq!(selection.reservation.output_tokens, 4096);
    assert_eq!(selection.resources, npu.resources);
    assert_eq!(selection.fallback_reason, None);

    let changed = LiveBudgets {
        hexagon_available_bytes: None,
        ..budgets()
    };
    let selection = select(&cpu, &[npu, gpu], reservation(), changed, Intent::Automatic)?;
    assert_eq!(selection.recommendation.profile_id, "gpu");
    assert_eq!(
        selection.fallback_reason,
        Some(FallbackReason::InsufficientMemory)
    );
    let changed = LiveBudgets {
        available_physical_bytes: Some(17 * GIB),
        ..changed
    };
    let selection = select(&cpu, &[gpu, npu], reservation(), changed, Intent::Automatic)?;
    assert_eq!(selection.recommendation.profile_id, "cpu");
    assert_eq!(selection.reservation, reservation());
    Ok(())
}

#[test]
fn outside_job_commit_physical_reserve_and_unknowns_are_independent() -> Result<(), String> {
    let fixture = Evidence::new()?;
    let cpu = fixture.profile("cpu", Backend::Cpu, 100);
    let npu = fixture.profile("npu", Backend::Hexagon, 60);
    for insufficient in [
        LiveBudgets {
            available_commit_bytes: None,
            ..budgets()
        },
        LiveBudgets {
            available_physical_bytes: None,
            ..budgets()
        },
        LiveBudgets {
            available_commit_bytes: Some(8 * GIB),
            ..budgets()
        },
        LiveBudgets {
            job_limit_bytes: 7 * GIB,
            ..budgets()
        },
        LiveBudgets {
            available_physical_bytes: Some(14 * GIB - 1),
            ..budgets()
        },
    ] {
        assert!(select(&cpu, &[npu], reservation(), insufficient, Intent::Automatic).is_err());
    }
    let boundary = LiveBudgets {
        available_commit_bytes: Some(9 * GIB),
        available_physical_bytes: Some(14 * GIB),
        job_limit_bytes: 8 * GIB,
        ..budgets()
    };
    assert_eq!(
        select(&cpu, &[], reservation(), boundary, Intent::Automatic)?.resources,
        cpu.resources
    );
    let mut overflow = cpu;
    overflow.resources.physical_bytes = u64::MAX;
    assert!(select(&overflow, &[], reservation(), budgets(), Intent::Automatic).is_err());
    Ok(())
}

#[test]
fn strict_backend_and_changed_identity_refuse_silent_fallback() -> Result<(), String> {
    let fixture = Evidence::new()?;
    let cpu = fixture.profile("cpu", Backend::Cpu, 100);
    let npu = fixture.profile("npu", Backend::Hexagon, 60);
    let intent = Intent::Strict(npu.observation.placement);
    assert_eq!(
        select(&cpu, &[npu], reservation(), budgets(), intent)?
            .recommendation
            .profile_id,
        "npu"
    );
    for (backend, reason) in [
        (BackendStatus::Unknown, FallbackReason::UnknownCapability),
        (
            BackendStatus::Unavailable,
            FallbackReason::UnavailableBackend,
        ),
        (
            BackendStatus::RuntimeChanged,
            FallbackReason::IncompatibleRuntime,
        ),
        (
            BackendStatus::DriverChanged,
            FallbackReason::IncompatibleDriver,
        ),
    ] {
        let changed = Profile { backend, ..npu };
        assert_eq!(
            select(&cpu, &[changed], reservation(), budgets(), intent),
            Err("strict-backend-unavailable".into())
        );
        let selection = select(
            &cpu,
            &[changed],
            reservation(),
            budgets(),
            Intent::Automatic,
        )?;
        assert_eq!(selection.recommendation.profile_id, "cpu");
        assert_eq!(selection.fallback_reason, Some(reason));
        let selection = select(
            &cpu,
            &[changed],
            reservation(),
            budgets(),
            Intent::Strict(cpu.observation.placement),
        )?;
        assert_eq!(selection.recommendation.profile_id, "cpu");
        assert_eq!(selection.fallback_reason, None);
    }
    Ok(())
}

#[test]
fn workload_and_accelerator_ledger_cannot_be_omitted_or_shrunk() -> Result<(), String> {
    let fixture = Evidence::new()?;
    let cpu = fixture.profile("cpu", Backend::Cpu, 100);
    for request in [
        Reservation {
            output_tokens: 4097,
            ..reservation()
        },
        Reservation {
            output_tokens: 0,
            ..reservation()
        },
        Reservation {
            prompt_tokens: 4097,
            ..reservation()
        },
        Reservation {
            state: StateUse::Reused,
            ..reservation()
        },
    ] {
        assert!(select(&cpu, &[], request, budgets(), Intent::Automatic).is_err());
    }
    let mut npu = fixture.profile("npu", Backend::Hexagon, 60);
    npu.resources.hexagon_bytes = 0;
    assert_eq!(
        select(&cpu, &[npu], reservation(), budgets(), Intent::Automatic)?
            .recommendation
            .profile_id,
        "cpu"
    );
    npu.resources.hexagon_bytes = 4 * GIB;
    npu.resources.system_commit_bytes = 1;
    assert_eq!(
        select(&cpu, &[npu], reservation(), budgets(), Intent::Automatic)?
            .recommendation
            .profile_id,
        "cpu"
    );
    Ok(())
}

#[test]
fn unreviewed_fast_profiles_and_duplicate_ids_remain_rejected() -> Result<(), String> {
    let fixture = Evidence::new()?;
    let cpu = fixture.profile("cpu", Backend::Cpu, 100);
    let mut npu = fixture.profile("npu", Backend::Hexagon, 1);
    npu.observation.independently_reviewed = false;
    assert_eq!(
        select(&cpu, &[npu], reservation(), budgets(), Intent::Automatic)?
            .recommendation
            .profile_id,
        "cpu"
    );
    npu.observation.independently_reviewed = true;
    assert!(
        select(
            &cpu,
            &[npu, npu],
            reservation(),
            budgets(),
            Intent::Automatic
        )
        .is_err()
    );
    assert!(
        select(
            &cpu,
            &[npu; 33],
            reservation(),
            budgets(),
            Intent::Automatic
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn stale_evidence_emits_fallback_reason_and_rejects_strict_backend() -> Result<(), String> {
    let fixture = Evidence::new()?;
    let cpu = fixture.profile("cpu", Backend::Cpu, 100);
    let gpu = fixture.profile("gpu", Backend::Adreno, 70);
    let mut stale_key = fixture.key.clone();
    stale_key.0.settings_sha256 = "9".repeat(64);

    let mut stale_npu = fixture.profile("npu", Backend::Hexagon, 60);
    stale_npu.observation.current = &stale_key;

    let selection = select(
        &cpu,
        &[stale_npu],
        reservation(),
        budgets(),
        Intent::Automatic,
    )?;
    assert_eq!(selection.recommendation.profile_id, "cpu");
    assert_eq!(
        selection.fallback_reason,
        Some(FallbackReason::StaleEvidence)
    );

    let selection = select(
        &cpu,
        &[stale_npu, gpu],
        reservation(),
        budgets(),
        Intent::Automatic,
    )?;
    assert_eq!(selection.recommendation.profile_id, "gpu");
    assert_eq!(
        selection.fallback_reason,
        Some(FallbackReason::StaleEvidence)
    );

    assert_eq!(
        select(
            &cpu,
            &[stale_npu],
            reservation(),
            budgets(),
            Intent::Strict(stale_npu.observation.placement)
        ),
        Err("strict-backend-unavailable".into())
    );
    let strict_cpu = select(
        &cpu,
        &[stale_npu],
        reservation(),
        budgets(),
        Intent::Strict(cpu.observation.placement),
    )?;
    assert_eq!(strict_cpu.recommendation.profile_id, "cpu");
    assert_eq!(strict_cpu.fallback_reason, None);

    // Non-passing or non-qualifying stale candidates should not emit StaleEvidence.
    let mut failed_receipt = fixture.receipt.clone();
    failed_receipt.0.verdict = crate::hardware::Verdict::Failed;
    let mut failed_stale_npu = stale_npu;
    failed_stale_npu.observation.evidence = &failed_receipt;
    let selection = select(
        &cpu,
        &[failed_stale_npu],
        reservation(),
        budgets(),
        Intent::Automatic,
    )?;
    assert_eq!(selection.recommendation.profile_id, "cpu");
    assert_eq!(selection.fallback_reason, None);

    let mut slow_stale_npu = fixture.profile("npu", Backend::Hexagon, 95);
    slow_stale_npu.observation.current = &stale_key;
    let selection = select(
        &cpu,
        &[slow_stale_npu],
        reservation(),
        budgets(),
        Intent::Automatic,
    )?;
    assert_eq!(selection.recommendation.profile_id, "cpu");
    assert_eq!(selection.fallback_reason, None);

    // DriverChanged still takes precedence over StaleEvidence when flagged by backend status.
    let mut driver_changed_npu = stale_npu;
    driver_changed_npu.backend = BackendStatus::DriverChanged;
    let selection = select(
        &cpu,
        &[driver_changed_npu],
        reservation(),
        budgets(),
        Intent::Automatic,
    )?;
    assert_eq!(selection.recommendation.profile_id, "cpu");
    assert_eq!(
        selection.fallback_reason,
        Some(FallbackReason::IncompatibleDriver)
    );

    // Control with stale evidence cannot serve as a valid comparison baseline.
    let mut stale_cpu = cpu;
    stale_cpu.observation.current = &stale_key;
    assert!(
        select(
            &stale_cpu,
            &[gpu],
            reservation(),
            budgets(),
            Intent::Automatic
        )
        .is_err()
    );
    Ok(())
}

fn comfort_telemetry() -> ComfortTelemetry {
    ComfortTelemetry {
        upper_input_to_frame_ns: Some(45_000_000),
        upper_stop_retry_ns: Some(180_000_000),
        max_frame_stall_ns: Some(16_000_000),
        peak_temp_milli_c: Some(70_000),
        thermal_throttled: Some(false),
    }
}

impl Evidence {
    fn new_battery() -> Result<Self, String> {
        let key = ProfileCompatibilityKey::from_json(
            &json!({"schema_version":1, "objective":Objective::Battery,
                "model_sha256":"a".repeat(64), "adapter":{"kind":"none"},
                "runtime":{"archive_sha256":"b".repeat(64),"source_revision":"c".repeat(40),
                    "target":{"architecture":"aarch64","os":"windows","environment":"msvc"}},
                "capability_class_sha256":"d".repeat(64),"backend_driver_sha256":"e".repeat(64),
                "graph_contract":"swift-pq2","state_layout":"hybrid-fp32-fp16",
                "settings_sha256":"f".repeat(64),
                "workload":{"context_tokens":8192,"minimum_prompt_tokens":1,
                    "maximum_prompt_tokens":4096,"maximum_output_tokens":4096,"state":"fresh"}})
            .to_string(),
        )?;
        let receipt = ProfileEvidence::from_json(
            &json!({"schema_version":1,"compatibility":key,
                "tested_main_revision":"1".repeat(40),"ci_run_id":"123",
                "capture_sha256":"2".repeat(64),"verdict":"passed","energy_verdict":"passed"})
            .to_string(),
        )?;
        Ok(Self {
            key,
            receipt,
            comparison: "3".repeat(64),
        })
    }
}

#[test]
fn class_selection_enforces_all_five_frozen_ceilings_and_strict_intent() -> Result<(), String> {
    let fixture = Evidence::new()?;
    let cpu = ClassProfile {
        profile: fixture.profile("cpu", Backend::Cpu, 20_000_000_000),
        telemetry: comfort_telemetry(),
    };
    let mut npu = ClassProfile {
        profile: fixture.profile("npu", Backend::Hexagon, 10_000_000_000),
        telemetry: comfort_telemetry(),
    };
    let large_budgets = LiveBudgets {
        available_physical_bytes: Some(28 * GIB),
        available_commit_bytes: Some(24 * GIB),
        job_limit_bytes: 18 * GIB,
        adreno_available_bytes: Some(8 * GIB),
        hexagon_available_bytes: Some(8 * GIB),
    };

    // Daily selects NPU when within frozen bounds, then rejects 17 GiB memory while LongContext admits it.
    let daily_selection = select_for_class(
        ProfileClass::Daily,
        &ProfileClass::Daily.frozen_ceilings(),
        &cpu,
        &[npu],
        reservation(),
        large_budgets,
        Intent::Automatic,
    )?;
    assert_eq!(daily_selection.class, ProfileClass::Daily);
    assert_eq!(daily_selection.selection.recommendation.profile_id, "npu");
    assert!(daily_selection.excluded_ceilings.is_empty());

    let mut heavy_npu = npu;
    heavy_npu.profile.resources.physical_bytes = 17 * GIB;
    let daily_rejected = select_for_class(
        ProfileClass::Daily,
        &ProfileClass::Daily.frozen_ceilings(),
        &cpu,
        &[heavy_npu],
        reservation(),
        large_budgets,
        Intent::Automatic,
    )?;
    assert_eq!(daily_rejected.selection.recommendation.profile_id, "cpu");
    assert_eq!(
        daily_rejected.excluded_ceilings,
        vec![("npu", CeilingViolation::Memory)]
    );
    assert_eq!(
        select_for_class(
            ProfileClass::Daily,
            &ProfileClass::Daily.frozen_ceilings(),
            &cpu,
            &[heavy_npu],
            reservation(),
            large_budgets,
            Intent::Strict(heavy_npu.profile.observation.placement),
        ),
        Err("strict-backend-unavailable".into())
    );

    let long_ctx = select_for_class(
        ProfileClass::LongContext,
        &ProfileClass::LongContext.frozen_ceilings(),
        &cpu,
        &[heavy_npu],
        reservation(),
        large_budgets,
        Intent::Automatic,
    )?;
    assert_eq!(long_ctx.selection.recommendation.profile_id, "npu");
    assert!(long_ctx.excluded_ceilings.is_empty());

    // Creative allows 90s latency that Daily's 30s ceiling rejects.
    npu.profile.observation.complete_task_ns = 90_000_000_000;
    npu.profile.observation.upper_task_ns = 90_000_000_000;
    let creative_cpu = ClassProfile {
        profile: fixture.profile("cpu", Backend::Cpu, 110_000_000_000),
        telemetry: comfort_telemetry(),
    };
    let creative_selection = select_for_class(
        ProfileClass::Creative,
        &ProfileClass::Creative.frozen_ceilings(),
        &creative_cpu,
        &[npu],
        reservation(),
        large_budgets,
        Intent::Automatic,
    )?;
    assert_eq!(
        creative_selection.selection.recommendation.profile_id,
        "npu"
    );
    let mut daily_over_latency = npu;
    daily_over_latency.profile.observation.complete_task_ns = 25_000_000_000;
    daily_over_latency.profile.observation.upper_task_ns = 31_000_000_000;
    let daily_latency_rejected = select_for_class(
        ProfileClass::Daily,
        &ProfileClass::Daily.frozen_ceilings(),
        &cpu,
        &[daily_over_latency],
        reservation(),
        large_budgets,
        Intent::Automatic,
    )?;
    assert_eq!(
        daily_latency_rejected.excluded_ceilings,
        vec![("npu", CeilingViolation::Latency)]
    );

    // Responsiveness and thermal ceiling violations exclude candidates and refuse strict fallback.
    let mut stalled_npu = ClassProfile {
        profile: fixture.profile("npu", Backend::Hexagon, 10_000_000_000),
        telemetry: ComfortTelemetry {
            max_frame_stall_ns: Some(80_000_000),
            ..comfort_telemetry()
        },
    };
    let stalled_selection = select_for_class(
        ProfileClass::Daily,
        &ProfileClass::Daily.frozen_ceilings(),
        &cpu,
        &[stalled_npu],
        reservation(),
        large_budgets,
        Intent::Automatic,
    )?;
    assert_eq!(stalled_selection.selection.recommendation.profile_id, "cpu");
    assert_eq!(
        stalled_selection.excluded_ceilings,
        vec![("npu", CeilingViolation::Responsiveness)]
    );
    stalled_npu.telemetry = ComfortTelemetry {
        peak_temp_milli_c: Some(88_000),
        ..comfort_telemetry()
    };
    assert_eq!(
        select_for_class(
            ProfileClass::Daily,
            &ProfileClass::Daily.frozen_ceilings(),
            &cpu,
            &[stalled_npu],
            reservation(),
            large_budgets,
            Intent::Automatic,
        )?
        .excluded_ceilings,
        vec![("npu", CeilingViolation::Thermal)]
    );
    assert_eq!(
        select_for_class(
            ProfileClass::Daily,
            &ProfileClass::Daily.frozen_ceilings(),
            &cpu,
            &[stalled_npu],
            reservation(),
            large_budgets,
            Intent::Strict(stalled_npu.profile.observation.placement),
        ),
        Err("strict-backend-unavailable".into())
    );

    // Battery class enforces energy ceiling and 14 GiB physical / 75C thermal limits.
    let bat_fixture = Evidence::new_battery()?;
    let mut bat_cpu = ClassProfile {
        profile: bat_fixture.profile("cpu", Backend::Cpu, 20_000_000_000),
        telemetry: comfort_telemetry(),
    };
    bat_cpu.profile.observation.energy_uj = Some(1_100_000_000);
    bat_cpu.profile.observation.upper_energy_uj = Some(1_100_000_000);

    let mut bat_npu = ClassProfile {
        profile: bat_fixture.profile("npu", Backend::Hexagon, 15_000_000_000),
        telemetry: comfort_telemetry(),
    };
    bat_npu.profile.observation.energy_uj = Some(750_000_000);
    bat_npu.profile.observation.upper_energy_uj = Some(850_000_000);

    let bat_selection = select_for_class(
        ProfileClass::Battery,
        &ProfileClass::Battery.frozen_ceilings(),
        &bat_cpu,
        &[bat_npu],
        reservation(),
        large_budgets,
        Intent::Automatic,
    )?;
    assert_eq!(bat_selection.selection.recommendation.profile_id, "npu");

    let mut bat_over_energy = bat_npu;
    bat_over_energy.profile.observation.upper_energy_uj = Some(1_600_000_000);
    assert_eq!(
        select_for_class(
            ProfileClass::Battery,
            &ProfileClass::Battery.frozen_ceilings(),
            &bat_cpu,
            &[bat_over_energy],
            reservation(),
            large_budgets,
            Intent::Automatic,
        )?
        .excluded_ceilings,
        vec![("npu", CeilingViolation::Energy)]
    );

    // CPU control violation or duplicate candidate IDs reject.
    let mut bad_cpu = cpu;
    bad_cpu.profile.resources.physical_bytes = 17 * GIB;
    assert!(
        select_for_class(
            ProfileClass::Daily,
            &ProfileClass::Daily.frozen_ceilings(),
            &bad_cpu,
            &[],
            reservation(),
            large_budgets,
            Intent::Automatic,
        )
        .is_err()
    );
    assert!(
        select_for_class(
            ProfileClass::Battery,
            &ProfileClass::Battery.frozen_ceilings(),
            &bat_cpu,
            &[bat_npu, bat_npu],
            reservation(),
            large_budgets,
            Intent::Automatic,
        )
        .is_err()
    );
    Ok(())
}
