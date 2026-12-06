//! Literal geometry answers and malformed-plan admission controls.

use super::*;

fn request(sites: Value) -> Value {
    let mut request = json!({"schemaVersion":1,"weightRepresentation":"PQ2_0"});
    request["sites"] = sites;
    request
}

fn repeated_sites(groups: &[u32], rank: u32) -> Value {
    json!(
        (0..64)
            .map(|layer| json!({"layer":layer,"omittedGroups":groups,"recoveryRank":rank}))
            .collect::<Vec<_>>()
    )
}

#[test]
fn sensitivity_counts_each_physical_ffn_layer_once() {
    let site = json!({
        "layer": 3, "role": "ffn", "target": "blk.3.ffn_up.weight",
        "magnitudeScore": 1.0, "branchMagnitude": 1.0,
        "logitDeltaL2": 0.1, "residualDrift": 0.1,
        "candidates": [{"omittedGroups": [0], "recoveryRank": 1, "expectedKlLoss": 0.1}]
    });
    let mut other = site.clone();
    other["target"] = json!("blk.3.ffn_down.weight");
    let plan = json!({
        "schemaVersion": 2, "weightRepresentation": "PQ2_0",
        "maxRecoveryFactorBytes": 81_920, "fitPromptSha256s": ["1".repeat(64)],
        "devPromptSha256s": ["2".repeat(64)], "heldoutPromptSha256s": ["3".repeat(64)],
        "sites": [site, other]
    });
    assert!(matches!(run(plan), Err(error) if error.contains("Duplicate U2 screen entry")));
}

#[test]
fn heterogeneous_sites_keep_factor_and_packed_work_separate() -> crate::Result<()> {
    let plan = run(request(json!([
        {"layer":1,"omittedGroups":[0],"recoveryRank":1},
        {"layer":63,"omittedGroups":[2,16],"recoveryRank":16}
    ])))?;
    assert_eq!(plan["selectedSiteCount"], 2);
    assert_eq!(plan["sites"][0]["omittedGroups"], json!([0]));
    assert_eq!(plan["sites"][1]["recoveryRank"], 16);
    assert_eq!(
        plan["sites"][0]["accounting"]["grossOmittedPackedPayloadBytes"],
        4_177_920
    );
    assert_eq!(
        plan["sites"][1]["accounting"]["newFactorPayloadBytes"],
        655_360
    );
    assert_eq!(
        plan["aggregate"],
        json!({"grossOmittedPackedPayloadBytes":12_533_760,
            "newFactorPayloadBytes":696_320,"netPackedMinusFactorPayloadBytes":11_837_440,
            "omittedBaseProjectionMultiplyAccumulatesPerToken":47_185_920,
            "newFactorProjectionMultiplyAccumulatesPerToken":174_080})
    );
    assert_eq!(
        plan["materialTarget"]["payloadEnvelopeReachesTarget"],
        false
    );
    assert_eq!(plan["packedAndF32MacsHaveDifferentCosts"], true);
    for field in [
        "sourceAuthenticated",
        "bottleneckSelected",
        "runtimeImplemented",
        "selectiveLoadingImplemented",
        "performanceQualified",
        "processMemoryQualified",
        "behaviorQualified",
    ] {
        assert_eq!(plan[field], false, "{field}");
    }
    for field in [
        "actualProcessMemoryBenefitBytes",
        "usefulAnswerLatencyBenefit",
        "heldoutQualityBenefit",
    ] {
        assert!(plan[field].is_null(), "{field}");
    }
    Ok(())
}

#[test]
fn fixed_material_envelope_rejects_two_groups_and_accepts_three() -> crate::Result<()> {
    let two = run(request(repeated_sites(&[0, 16], 16)))?;
    assert_eq!(
        two["aggregate"]["grossOmittedPackedPayloadBytes"],
        534_773_760
    );
    assert_eq!(two["aggregate"]["newFactorPayloadBytes"], 41_943_040);
    assert_eq!(
        two["aggregate"]["netPackedMinusFactorPayloadBytes"],
        492_830_720
    );
    assert_eq!(
        two["materialTarget"]["netPackedMinusFactorPayloadBytes"],
        536_870_912
    );
    assert_eq!(two["materialTarget"]["payloadEnvelopeReachesTarget"], false);
    let three = run(request(repeated_sites(&[0, 8, 16], 16)))?;
    assert_eq!(
        three["aggregate"]["netPackedMinusFactorPayloadBytes"],
        760_217_600
    );
    assert_eq!(
        three["materialTarget"]["payloadEnvelopeReachesTarget"],
        true
    );
    let mut ptq1 = request(repeated_sites(&[0, 8, 16], 16));
    ptq1["weightRepresentation"] = json!("current-repacked-PTQ1_0");
    let ptq1 = run(ptq1)?;
    assert_eq!(ptq1["geometry"]["packedBlockBytes"], 28);
    assert_eq!(
        ptq1["aggregate"]["grossOmittedPackedPayloadBytes"],
        660_602_880
    );
    assert_eq!(
        ptq1["aggregate"]["netPackedMinusFactorPayloadBytes"],
        618_659_840
    );
    assert_eq!(ptq1["materialTarget"]["payloadEnvelopeReachesTarget"], true);
    Ok(())
}

#[test]
fn rejects_unsupported_shapes_and_noncanonical_sites() {
    let valid = json!([{"layer":0,"omittedGroups":[0,16],"recoveryRank":1}]);
    for groups in [
        json!([]),
        json!([0, 0]),
        json!([16, 0]),
        json!([17]),
        json!((0..17).collect::<Vec<_>>()),
    ] {
        let mut sites = valid.clone();
        sites[0]["omittedGroups"] = groups;
        assert!(run(request(sites)).is_err());
    }
    for (field, value) in [
        ("layer", json!(64)),
        ("layer", json!(-1)),
        ("recoveryRank", json!(17)),
        ("recoveryRank", json!(1.5)),
        ("unknown", json!(true)),
    ] {
        let mut sites = valid.clone();
        sites[0][field] = value;
        assert!(run(request(sites)).is_err(), "{field}");
    }
    assert!(run(request(json!([]))).is_err());
    assert!(run(request(json!([valid[0], valid[0]]))).is_err());
    assert!(
        run(request(json!(
            (0..65)
                .map(|layer| json!({"layer":layer,"omittedGroups":[0],"recoveryRank":1}))
                .collect::<Vec<_>>()
        )))
        .is_err()
    );
    for (field, value) in [
        ("schemaVersion", json!(2)),
        ("weightRepresentation", json!("PTQ1_0")),
        ("weightRepresentation", json!("F16")),
        ("targetBytes", json!(1)),
    ] {
        let mut value_request = request(valid.clone());
        value_request[field] = value;
        assert!(run(value_request).is_err(), "{field}");
    }
}

#[test]
fn omission_only_and_mixed_rank_geometry_uses_same_canonical_groups() -> crate::Result<()> {
    let sites = json!([
        {"layer":1,"omittedGroups":[0],"recoveryRank":0},
        {"layer":63,"omittedGroups":[2,16],"recoveryRank":16}
    ]);
    let plan = run(request(sites.clone()))?;
    assert_eq!(plan["sites"][0]["accounting"]["newFactorPayloadBytes"], 0);
    assert_eq!(
        plan["aggregate"]["grossOmittedPackedPayloadBytes"],
        12_533_760
    );
    assert_eq!(plan["aggregate"]["newFactorPayloadBytes"], 655_360);
    assert_eq!(
        plan["aggregate"]["netPackedMinusFactorPayloadBytes"],
        11_878_400
    );
    for groups in [json!([]), json!([0, 0]), json!([16, 0]), json!([17])] {
        let mut invalid = sites.clone();
        invalid[0]["omittedGroups"] = groups;
        assert!(run(request(invalid)).is_err());
    }
    Ok(())
}

#[test]
fn u2_sensitivity_screen_enforces_splits_separates_roles_and_beats_baselines() -> crate::Result<()>
{
    let fit_a = "aa".repeat(32);
    let dev_a = "bb".repeat(32);
    let held_a = "cc".repeat(32);
    // Single-rank factor cost = 2 * 5120 * rank * 4 = 40960 * rank bytes.
    // Budget for 2 FFN sites = 4 * 40960 = 163_840 bytes (rank 4 total across 2 layers: 0+4, 2+2, or 4+0).
    let budget_bytes = 163_840_u64;
    let plan = run(json!({
        "schemaVersion": 2,
        "weightRepresentation": "PQ2_0",
        "maxRecoveryFactorBytes": budget_bytes,
        "fitPromptSha256s": [fit_a],
        "devPromptSha256s": [dev_a],
        "heldoutPromptSha256s": [held_a],
        "sites": [
            {
                "layer": 0,
                "role": "ffn",
                "target": "blk.0.ffn_down.weight",
                "magnitudeScore": 10.0,
                "branchMagnitude": 3.0,
                "logitDeltaL2": 0.4,
                "residualDrift": 0.1,
                "candidates": [
                    { "omittedGroups": [0], "recoveryRank": 0, "expectedKlLoss": 0.05, "klGap": 0.0 },
                    { "omittedGroups": [0], "recoveryRank": 2, "expectedKlLoss": 0.04, "klGap": 0.01 },
                    { "omittedGroups": [0], "recoveryRank": 4, "expectedKlLoss": 0.03, "klGap": 0.02 }
                ]
            },
            {
                "layer": 63,
                "role": "ffn",
                "target": "blk.63.ffn_down.weight",
                "magnitudeScore": 1.0,
                "branchMagnitude": 2.5,
                "logitDeltaL2": 2.1,
                "residualDrift": 0.8,
                "candidates": [
                    {
                        "omittedGroups": [0, 1],
                        "recoveryRank": 0,
                        "teacherDevLogits": [[4.0, 0.0], [1.2, 1.0]],
                        "baseDevLogits": [[0.0, 3.0], [3.0, 0.0]],
                        "recoveredDevLogits": [[0.0, 3.0], [3.0, 0.0]]
                    },
                    {
                        "omittedGroups": [0, 1],
                        "recoveryRank": 2,
                        "expectedKlLoss": 0.60,
                        "klGap": 1.2
                    },
                    {
                        "omittedGroups": [0, 1],
                        "recoveryRank": 4,
                        "teacherDevLogits": [[4.0, 0.0], [1.2, 1.0]],
                        "baseDevLogits": [[0.0, 3.0], [3.0, 0.0]],
                        "recoveredDevLogits": [[4.0, 0.0], [1.2, 1.0]]
                    }
                ]
            },
            {
                "layer": 3,
                "role": "recurrent-projection",
                "target": "blk.3.attn_qkv.weight",
                "magnitudeScore": 4.2,
                "branchMagnitude": 1.8,
                "logitDeltaL2": 0.7,
                "residualDrift": 0.25,
                "expectedKlLoss": 0.02,
                "klGap": 0.15,
                "softmaxFisherMean": 0.42
            },
            {
                "layer": 7,
                "role": "attention-projection",
                "target": "blk.7.attn_q.weight",
                "magnitudeScore": 3.1,
                "branchMagnitude": 1.2,
                "logitDeltaL2": 0.5,
                "residualDrift": 0.12,
                "expectedKlLoss": 0.01,
                "klGap": 0.08
            }
        ]
    }))?;

    assert_eq!(plan["schemaVersion"], 2);
    assert_eq!(plan["heldoutSplitUsedForSelection"], false);
    assert_eq!(plan["performanceQualified"], false);
    assert_eq!(plan["behaviorQualified"], false);
    assert_eq!(plan["splitCounts"]["pairwiseDisjoint"], true);
    assert_eq!(plan["aggregate"]["newFactorPayloadBytes"], budget_bytes);
    assert_eq!(
        plan["materialTarget"]["netPackedMinusFactorPayloadBytes"],
        536_870_912
    );
    assert_eq!(
        plan["materialTarget"]["payloadEnvelopeReachesTarget"],
        false
    );
    // MCKP must give rank 4 to critical high-KL layer 63 (not high-magnitude layer 0!).
    assert_eq!(plan["selectedFfnSites"][0]["recoveryRank"], 0);
    assert_eq!(plan["selectedFfnSites"][1]["recoveryRank"], 4);
    assert!(
        plan["baselines"]["uniform"]["knapsackImprovementKl"]
            .as_f64()
            .unwrap_or(-1.0)
            > 0.0
    );
    assert!(
        plan["baselines"]["magnitudeGreedy"]["knapsackImprovementKl"]
            .as_f64()
            .unwrap_or(-1.0)
            > 0.0
    );
    assert!(plan["roleSummaries"]["ffn"].is_object());
    assert!(plan["roleSummaries"]["recurrent-projection"].is_object());
    assert!(plan["roleSummaries"]["attention-projection"].is_object());
    assert!(
        !plan["frozenSelectionSha256"]
            .as_str()
            .unwrap_or("")
            .is_empty()
    );

    // Changing only heldoutPromptSha256s must NOT alter frozenSelectionSha256.
    let plan2 = run(json!({
        "schemaVersion": 2,
        "weightRepresentation": "PQ2_0",
        "maxRecoveryFactorBytes": budget_bytes,
        "fitPromptSha256s": [fit_a],
        "devPromptSha256s": [dev_a],
        "heldoutPromptSha256s": ["dd".repeat(32)],
        "sites": [
            {
                "layer": 0,
                "role": "ffn",
                "target": "blk.0.ffn_down.weight",
                "magnitudeScore": 10.0,
                "branchMagnitude": 3.0,
                "logitDeltaL2": 0.4,
                "residualDrift": 0.1,
                "candidates": [
                    { "omittedGroups": [0], "recoveryRank": 0, "expectedKlLoss": 0.05, "klGap": 0.0 },
                    { "omittedGroups": [0], "recoveryRank": 4, "expectedKlLoss": 0.03, "klGap": 0.02 }
                ]
            },
            {
                "layer": 63,
                "role": "ffn",
                "target": "blk.63.ffn_down.weight",
                "magnitudeScore": 1.0,
                "branchMagnitude": 2.5,
                "logitDeltaL2": 2.1,
                "residualDrift": 0.8,
                "candidates": [
                    { "omittedGroups": [0, 1], "recoveryRank": 0, "expectedKlLoss": 1.5, "klGap": 0.0 },
                    { "omittedGroups": [0, 1], "recoveryRank": 4, "expectedKlLoss": 0.0, "klGap": 1.5 }
                ]
            }
        ]
    }))?;
    assert_eq!(
        plan2["frozenSelectionSha256"],
        plan["frozenSelectionSha256"]
    );
    // Same selected geometry does not imply the same evidence. The independent
    // request pin covers the sealed held-out inventory and unselected options.
    assert_ne!(plan2["selectionInputSha256"], plan["selectionInputSha256"]);

    // Reject overlapping heldout / fit / dev prompt digests (U1 split disjointness).
    assert!(
        run(json!({
            "schemaVersion": 2,
            "weightRepresentation": "PQ2_0",
            "maxRecoveryFactorBytes": budget_bytes,
            "fitPromptSha256s": [fit_a],
            "devPromptSha256s": [dev_a],
            "heldoutPromptSha256s": [dev_a],
            "sites": [{
                "layer": 0,
                "role": "ffn",
                "magnitudeScore": 1.0,
                "branchMagnitude": 1.0,
                "logitDeltaL2": 0.1,
                "residualDrift": 0.1,
                "candidates": [{ "omittedGroups": [0], "recoveryRank": 1, "expectedKlLoss": 0.1 }]
            }]
        }))
        .is_err()
    );

    Ok(())
}

#[test]
fn sensitivity_rejects_duplicate_split_and_option_evidence() -> crate::Result<()> {
    let input = json!({
        "schemaVersion":2,"weightRepresentation":"PQ2_0","maxRecoveryFactorBytes":40960,
        "fitPromptSha256s":["a".repeat(64)],"devPromptSha256s":["b".repeat(64)],
        "heldoutPromptSha256s":["c".repeat(64)],
        "sites":[{"layer":0,"role":"ffn","magnitudeScore":1.0,"branchMagnitude":1.0,
            "logitDeltaL2":0.1,"residualDrift":0.1,
            "candidates":[{"omittedGroups":[0],"recoveryRank":1,"expectedKlLoss":0.1}]}]
    });
    let baseline = run(input.clone())?;
    let mut heldout = input.clone();
    heldout["heldoutPromptSha256s"] = json!(["d".repeat(64)]);
    let adjusted = run(heldout)?;
    assert_eq!(
        adjusted["frozenSelectionSha256"],
        baseline["frozenSelectionSha256"]
    );
    assert_ne!(
        adjusted["selectionInputSha256"],
        baseline["selectionInputSha256"]
    );
    let mut duplicate_split = input.clone();
    duplicate_split["fitPromptSha256s"] = json!(["a".repeat(64), "a".repeat(64)]);
    assert!(run(duplicate_split).is_err());
    let mut duplicate_option = input;
    duplicate_option["sites"][0]["candidates"] = json!([
        {"omittedGroups":[0],"recoveryRank":1,"expectedKlLoss":0.1},
        {"omittedGroups":[0],"recoveryRank":1,"expectedKlLoss":0.2}
    ]);
    assert!(run(duplicate_option).is_err());
    Ok(())
}

#[test]
fn accepts_bonsai_25_representation_aliases_and_rejects_unknown_fields() -> crate::Result<()> {
    let mut pq2_alias = request(repeated_sites(&[0, 8, 16], 16));
    pq2_alias["weightRepresentation"] = json!("Bonsai-2.5-PQ2_0");
    let pq2_plan = run(pq2_alias)?;
    assert_eq!(pq2_plan["geometry"]["packedBlockBytes"], 34);
    assert_eq!(
        pq2_plan["aggregate"]["netPackedMinusFactorPayloadBytes"],
        760_217_600
    );

    let mut ptq1_alias = request(repeated_sites(&[0, 8, 16], 16));
    ptq1_alias["weightRepresentation"] = json!("Bonsai-2.5-PTQ1_0");
    let ptq1_plan = run(ptq1_alias)?;
    assert_eq!(ptq1_plan["geometry"]["packedBlockBytes"], 28);
    assert_eq!(
        ptq1_plan["aggregate"]["netPackedMinusFactorPayloadBytes"],
        618_659_840
    );

    let v2_alias = run(json!({
        "schemaVersion": 2,
        "weightRepresentation": "Bonsai-2.5-PTQ1_0",
        "maxRecoveryFactorBytes": 81_920_u64,
        "fitPromptSha256s": ["11".repeat(32)],
        "devPromptSha256s": ["22".repeat(32)],
        "heldoutPromptSha256s": ["33".repeat(32)],
        "sites": [{
            "layer": 0,
            "role": "ffn",
            "magnitudeScore": 1.0,
            "branchMagnitude": 1.0,
            "logitDeltaL2": 0.1,
            "residualDrift": 0.1,
            "candidates": [{ "omittedGroups": [0], "recoveryRank": 2, "expectedKlLoss": 0.1 }]
        }]
    }))?;
    assert_eq!(v2_alias["schemaVersion"], 2);

    let mut bad_field = request(json!([{"layer":0,"omittedGroups":[0],"recoveryRank":1}]));
    bad_field["weightRepresentation"] = json!("Bonsai-2.5-PQ2_0");
    bad_field["unexpected"] = json!(true);
    assert!(run(bad_field).is_err());

    let mut bad_repr = request(json!([{"layer":0,"omittedGroups":[0],"recoveryRank":1}]));
    bad_repr["weightRepresentation"] = json!("Bonsai-2.5-UNKNOWN");
    assert!(run(bad_repr).is_err());
    Ok(())
}

#[test]
fn sensitivity_rejects_conflicting_raw_controls_and_impossible_zero_rank() -> crate::Result<()> {
    let teacher = json!([[3.0, 1.0], [1.0, 2.0]]);
    let omitted = json!([[1.0, 1.0], [2.0, 1.0]]);
    let candidate = |rank, recovered: &Value| {
        json!({"omittedGroups":[0],"recoveryRank":rank,
            "teacherDevLogits":teacher,"baseDevLogits":omitted,"recoveredDevLogits":recovered})
    };
    let original = json!({
        "schemaVersion":2,"weightRepresentation":"PQ2_0","maxRecoveryFactorBytes":40960,
        "fitPromptSha256s":["a".repeat(64)],"devPromptSha256s":["b".repeat(64)],
        "heldoutPromptSha256s":["c".repeat(64)],
        "sites":[{"layer":0,"role":"ffn","magnitudeScore":1.0,"branchMagnitude":1.0,
            "logitDeltaL2":0.1,"residualDrift":0.1,
            "candidates":[candidate(0, &omitted),candidate(1, &teacher)]}]
    });
    assert_eq!(
        run(original.clone())?["selectedFfnSites"][0]["recoveryRank"],
        1
    );
    let mut omission_only = original.clone();
    omission_only["maxRecoveryFactorBytes"] = json!(0);
    let plan = run(omission_only)?;
    assert_eq!(plan["selectedFfnSites"][0]["recoveryRank"], 0);
    assert_eq!(plan["aggregate"]["newFactorPayloadBytes"], 0);

    for (index, field, value) in [
        (0, "recoveredDevLogits", teacher.clone()),
        (1, "teacherDevLogits", json!([[3.0, 1.0], [1.0, 3.0]])),
        (1, "baseDevLogits", json!([[1.0, 1.0], [2.0, 2.0]])),
        (1, "expectedKlLoss", json!(0.0)),
        (0, "omittedGroups", json!([])),
    ] {
        let mut altered = original.clone();
        altered["sites"][0]["candidates"][index][field] = value;
        assert!(run(altered).is_err(), "candidate {index}: {field}");
    }

    let mut changed_site = original.clone();
    let mut second = changed_site["sites"][0].clone();
    second["layer"] = json!(1);
    second["candidates"][0]["teacherDevLogits"] = json!([[1.0, 3.0], [1.0, 2.0]]);
    second["candidates"][1]["teacherDevLogits"] =
        second["candidates"][0]["teacherDevLogits"].clone();
    changed_site["sites"] = json!([original["sites"][0], second]);
    assert!(run(changed_site).is_err());

    for candidate in [
        json!({"omittedGroups":[0],"recoveryRank":0,"expectedKlLoss":0.1,"klGap":0.1}),
        json!({"omittedGroups":[],"recoveryRank":0,"expectedKlLoss":0.1}),
        json!({"omittedGroups":[0],"recoveryRank":1,"expectedKlLoss":0.1,"klGap":-0.2}),
    ] {
        let mut altered = original.clone();
        altered["sites"][0]["candidates"] = json!([candidate]);
        assert!(run(altered).is_err());
    }
    Ok(())
}

#[test]
fn sensitivity_freezes_canonical_ties_and_keeps_input_order_identity() -> crate::Result<()> {
    let site = |layer| {
        json!({"layer":layer,"role":"ffn","magnitudeScore":1.0,
        "branchMagnitude":1.0,"logitDeltaL2":0.1,"residualDrift":0.1,
        "candidates":[
            {"omittedGroups":[1],"recoveryRank":0,"expectedKlLoss":0.1},
            {"omittedGroups":[0],"recoveryRank":0,"expectedKlLoss":0.1}
        ]})
    };
    let original = json!({
        "schemaVersion":2,"weightRepresentation":"PQ2_0","maxRecoveryFactorBytes":0,
        "fitPromptSha256s":["a".repeat(64)],"devPromptSha256s":["b".repeat(64)],
        "heldoutPromptSha256s":["c".repeat(64)],
        "sites":[site(2),site(1)]
    });
    let first = run(original.clone())?;
    assert_eq!(first["selectedFfnSites"][0]["layer"], 1);
    assert_eq!(first["selectedFfnSites"][0]["omittedGroups"], json!([0]));
    let mut reordered = original.clone();
    reordered["sites"] = json!([site(1), site(2)]);
    for i in 0..2 {
        reordered["sites"][i]["candidates"] = json!([
            original["sites"][i]["candidates"][1],
            original["sites"][i]["candidates"][0]
        ]);
    }
    let second = run(reordered)?;
    assert_eq!(first["selectedFfnSites"], second["selectedFfnSites"]);
    assert_eq!(
        first["frozenSelectionSha256"],
        second["frozenSelectionSha256"]
    );
    assert_ne!(
        first["selectionInputSha256"],
        second["selectionInputSha256"]
    );
    Ok(())
}

#[test]
fn sensitivity_selects_minimum_loss_within_factor_cap_and_net_payload_floor() -> crate::Result<()> {
    let all_but_one = (0..16).collect::<Vec<_>>();
    let site = |layer, options: Value| {
        json!({
            "layer":layer, "role":"ffn", "magnitudeScore":1, "branchMagnitude":1,
            "logitDeltaL2":0, "residualDrift":0, "candidates":options
        })
    };
    let mut sites: Vec<Value> = (0..8)
        .map(|layer| {
            site(
                layer,
                json!([
                    {"omittedGroups":all_but_one,"recoveryRank":0,"expectedKlLoss":0}
                ]),
            )
        })
        .collect();
    // The eight fixed sites omit 510 MiB. Either remaining site suffices;
    // the lower-loss recovery on layer 8 costs one rank of factor storage.
    let unchanged = json!({"omittedGroups":[],"recoveryRank":0,"expectedKlLoss":0});
    sites.push(site(
        8,
        json!([
            unchanged, {"omittedGroups":[0],"recoveryRank":1,"expectedKlLoss":0.1}
        ]),
    ));
    sites.push(site(
        9,
        json!([
            unchanged, {"omittedGroups":[1],"recoveryRank":0,"expectedKlLoss":0.5}
        ]),
    ));
    let mut request = json!({
        "schemaVersion":2,"weightRepresentation":"PQ2_0","maxRecoveryFactorBytes":40960,
        "fitPromptSha256s":["a".repeat(64)],"devPromptSha256s":["b".repeat(64)],
        "heldoutPromptSha256s":["c".repeat(64)],"sites":sites
    });
    let unconstrained = run(request.clone())?;
    assert_eq!(
        unconstrained["materialTarget"]["payloadEnvelopeReachesTarget"],
        false
    );
    request["requireMaterialTarget"] = json!(true);
    let selected = run(request.clone())?;
    assert_eq!(selected["selectedFfnSites"][8]["recoveryRank"], 1);
    assert_eq!(selected["selectedFfnSites"][9]["omittedGroups"], json!([]));
    assert_eq!(
        selected["materialTarget"]["payloadEnvelopeReachesTarget"],
        true
    );
    assert!(selected["baselines"]["uniform"]["knapsackImprovementKl"].is_null());
    request["maxRecoveryFactorBytes"] = json!(0);
    let no_factor = run(request.clone())?;
    assert_eq!(no_factor["selectedFfnSites"][8]["omittedGroups"], json!([]));
    assert_eq!(
        no_factor["selectedFfnSites"][9]["omittedGroups"],
        json!([1])
    );
    request["weightRepresentation"] = json!("current-repacked-PTQ1_0");
    assert!(run(request).is_err_and(|error| error.contains("No finite FFN selection")));
    Ok(())
}
