//! Shared frozen-factor admission for replay and the model-free stack planner.

use super::{APPLICATION_ARITHMETIC, Request, Value, WIDTH, sign_hash, solver};
use crate::ffn_plan::Representation;
use serde_json::json;

#[derive(PartialEq, Eq)]
pub(crate) struct RecoveryGeometry {
    pub(crate) representation: Representation,
    pub(crate) layer: u32,
    pub(crate) omitted_groups: Vec<usize>,
    pub(crate) rank: usize,
    pub(crate) adapter_sha256: Option<String>,
    pub(crate) adapter_scale_bits: String,
}

fn fixed_screen(screen: &Value) -> bool {
    screen["kind"] == "algebraic-development-screen-only"
        && screen["passed"] == true
        && screen["maximumDevelopmentRelativeSquaredError"] == 0.1
        && screen["maximumDevelopmentMinusFitRelativeSquaredError"] == 0.05
        && screen["requireNoWorseThanUncompensatedDevelopment"] == true
        && screen["rejectionReasons"]
            .as_array()
            .is_some_and(Vec::is_empty)
        && screen["thresholdsAreDesignChoices"] == true
        && screen["answerQualityQualified"] == false
        && screen["changedPrefixDriftRecoveryQualified"] == false
}

pub(super) fn admit(artifact: &mut Value) -> crate::Result<(RecoveryGeometry, solver::Solution)> {
    // The serving consumer uses a closed artifact schema. In particular,
    // do not allow a multi-site container to masquerade as a single artifact.
    const FIELDS: &[&str] = &[
        "schemaVersion",
        "kind",
        "enabled",
        "qualification",
        "source",
        "studentExecution",
        "captureSha256",
        "site",
        "omission",
        "modelBoundSignSha256",
        "signPayloadArithmetic",
        "signBindingRecipe",
        "composition",
        "teacherAndRetainedTargetsIncludeStandardAdapter",
        "applyStandardAdapterAgain",
        "formula",
        "factorApplicationArithmetic",
        "fitTargetArithmetic",
        "fitInputSha256",
        "controls",
        "rank",
        "factors",
        "developmentScreen",
        "exportedFactorF64DevelopmentScreen",
        "sourceOrderF32DevelopmentScreen",
        "sourceAuthenticated",
        "changedPrefixDriftRecoveryQualified",
        "runtimeImplemented",
        "runtimeImplementedScope",
        "behaviorQualified",
    ];
    if artifact.as_object().is_none_or(|fields| {
        fields.len() != FIELDS.len() || FIELDS.iter().any(|key| !fields.contains_key(*key))
    }) || artifact["factors"].as_object().is_none_or(|fields| {
        fields.len() != 5
            || ["layout", "a", "b", "aSha256", "bSha256"]
                .iter()
                .any(|key| !fields.contains_key(*key))
    }) {
        return Err("Frozen recovery artifact schema is incomplete or ambiguous.".into());
    }
    // Reuse the fitter's typed source and omission admission instead of a
    // second set of activation-basis and Hadamard stride constants.
    let request: Request = serde_json::from_value(json!({
        "schemaVersion":artifact["schemaVersion"],
        "source":artifact["source"],"studentExecution":artifact["studentExecution"],
        "captureSha256":artifact["captureSha256"],"site":artifact["site"],
        "omission":artifact["omission"],"controls":artifact["controls"],"rows":[]
    }))
    .map_err(|_| "Invalid frozen recovery source or geometry.")?;
    request.validate_source()?;
    request.validate_omission()?;
    let representation: Representation =
        serde_json::from_value(json!(request.source.weight_representation))
            .map_err(|_| "Invalid frozen recovery representation.")?;
    let rank = artifact["rank"]
        .as_u64()
        .and_then(|r| usize::try_from(r).ok())
        .filter(|r| (1..=16).contains(r))
        .ok_or("Invalid frozen recovery rank.")?;
    if !crate::calibration_manifest::current_model_matches(
        representation.model_label(),
        &request.source.model_sha256,
    ) || artifact["kind"] != "experimental-structured-ffn-compensation-v2"
        || artifact["enabled"] != false
        || artifact["qualification"] != "unqualified-research-only"
        || artifact["modelBoundSignSha256"] != sign_hash(&request)?
        || artifact["signPayloadArithmetic"]
            != "complete metadata sign_values array in original order, I32-le +/-1"
        || artifact["signBindingRecipe"]
            != "SHA256(domain bonsai-ffn-model-bound-signs-v1 NUL || modelSha256 ASCII || layer U32-le || fullSignsSha256 ASCII || downSignOffset U32-le || downSignCount U32-le)"
        || artifact["composition"]
            != "retained-ffn-branch-plus-normalized-input-low-rank-compensation"
        || artifact["teacherAndRetainedTargetsIncludeStandardAdapter"] != true
        || artifact["applyStandardAdapterAgain"] != false
        || artifact["formula"]
            != "retained_branch + sum_k b[k] * dot(a[k], normalized_original_basis_student_input)"
        || artifact["factorApplicationArithmetic"] != APPLICATION_ARITHMETIC
        || artifact["fitTargetArithmetic"] != "F64(teacherTarget F32) - F64(retainedBranch F32)"
        || !artifact["fitInputSha256"]
            .as_str()
            .is_some_and(|sha| crate::identity::is_lower_hex(sha, 64))
        || artifact["sourceAuthenticated"] != false
        || artifact["changedPrefixDriftRecoveryQualified"] != false
        || artifact["runtimeImplemented"] != false
        || artifact["runtimeImplementedScope"] != "released-serving-and-selective-loading"
        || artifact["behaviorQualified"] != false
        || !fixed_screen(&artifact["developmentScreen"])
        || artifact["developmentScreen"]["requireExportedFactorF64Screen"] != true
        || artifact["developmentScreen"]["requireSourceOrderF32Screen"] != true
        || artifact["developmentScreen"]["factorApplicationArithmetic"] != APPLICATION_ARITHMETIC
        || !fixed_screen(&artifact["exportedFactorF64DevelopmentScreen"])
        || !fixed_screen(&artifact["sourceOrderF32DevelopmentScreen"])
        || !(rank..=16).contains(&request.controls.rank)
        || !request.controls.ridge.is_finite()
        || !(1e-8..=1e6).contains(&request.controls.ridge)
        || !(1..=30_000).contains(&request.controls.time_budget_milliseconds)
        || artifact["factors"]["layout"] != "rank-major-f32-le"
    {
        return Err(
            "Frozen recovery failed model, basis, sign or development-screen admission.".into(),
        );
    }
    let mut factor = |name: &str| -> crate::Result<Vec<Vec<f32>>> {
        let rows: Vec<Vec<f32>> = serde_json::from_value(artifact["factors"][name].take())
            .map_err(|_| "Invalid frozen recovery factor.")?;
        if rows.len() != rank
            || rows
                .iter()
                .any(|row| row.len() != WIDTH || row.iter().any(|v| !v.is_finite()))
        {
            return Err("Invalid frozen recovery shape or coefficient.".into());
        }
        Ok(rows)
    };
    let factors = solver::Solution {
        a: factor("a")?,
        b: factor("b")?,
        work: 0,
    };
    if artifact["factors"]["aSha256"] != super::super::factor_hash(&factors.a)?
        || artifact["factors"]["bSha256"] != super::super::factor_hash(&factors.b)?
    {
        return Err("Frozen recovery coefficient digest mismatch.".into());
    }
    Ok((
        RecoveryGeometry {
            representation,
            layer: request.site.layer,
            omitted_groups: request.omission.omitted_groups,
            rank,
            adapter_sha256: request.source.adapter_sha256,
            adapter_scale_bits: request.source.adapter_scale_bits,
        },
        factors,
    ))
}

pub(crate) fn recovery_geometry(artifact: &mut Value) -> crate::Result<RecoveryGeometry> {
    admit(artifact).map(|(geometry, _)| geometry)
}
