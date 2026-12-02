//! Fixed-step scalar and NEON logit parity on independently pinned owner captures.

use bonsai_cpu_policy::hardware::SnapdragonFamily;

use super::super::compare_bytes;
use super::{VOCABULARY, Value, json, read_comparison, require, text};

const ABSOLUTE_TOLERANCE: f64 = 0.001;
const RELATIVE_TOLERANCE: f64 = 0.001;

pub(super) fn compare(request: &Value, layout: &[(String, u64)]) -> crate::Result<Value> {
    let scalar_request = &request["scalar"];
    let neon_request = &request["neon"];
    require(
        scalar_request["backend"] == "scalar"
            && neon_request["backend"] == "neon"
            && ["rowWorkers", "captureRunnerRevision", "captureToolsSha256"]
                .iter()
                .all(|field| scalar_request[*field] == neon_request[*field]),
        "DaisyRose backend comparison requires scalar and NEON captures with the same checker and row workers",
    )?;
    require(
        text(scalar_request, "ownerReceiptSha256")? != text(neon_request, "ownerReceiptSha256")?,
        "DaisyRose backend comparison requires two independently pinned owner receipts",
    )?;
    let scalar = read_comparison(scalar_request, layout, || Ok(()))?.with_owner(scalar_request)?;
    let neon = read_comparison(neon_request, layout, || Ok(()))?.with_owner(neon_request)?;
    let scalar_execution = &scalar.report["ownerExecution"];
    let neon_execution = &neon.report["ownerExecution"];
    let device_model = text(scalar_execution, "deviceModel")?;
    require(
        [SnapdragonFamily::XElite, SnapdragonFamily::X2EliteExtreme]
            .iter()
            .any(|family| family.device_model() == device_model)
            && neon_execution["deviceModel"] == device_model,
        "DaisyRose backend comparison requires the same supported Snapdragon family",
    )?;

    let component = json!({"code":"f32","elements":VOCABULARY,"offset":0,"stride":4});
    let mut arms = Vec::with_capacity(scalar.arms.len());
    for (lane, (reference, observed)) in super::owner::LANES
        .into_iter()
        .zip(scalar.arms.iter().zip(&neon.arms))
    {
        require(
            reference.graph_identity == observed.graph_identity,
            "DaisyRose backend comparison requires matching graph identities for each arm",
        )?;
        let metrics = compare_bytes(
            &reference.logits,
            &observed.logits,
            &component,
            ABSOLUTE_TOLERANCE,
            RELATIVE_TOLERANCE,
        )?;
        arms.push(json!({
            "name":lane,"graphIdentity":reference.graph_identity,"logits":metrics,
            "scalarLogitsSha256":reference.logits_sha256,
            "neonLogitsSha256":observed.logits_sha256,
            "scalarGreedyToken":reference.greedy_token,"neonGreedyToken":observed.greedy_token,
            "greedyTokenMatches":reference.greedy_token == observed.greedy_token,
        }));
    }
    let single_backend_controls_passed = [&scalar.report, &neon.report]
        .into_iter()
        .all(|report| report["status"] == "passed-fixed-step-cpu-replay");
    let passed = single_backend_controls_passed
        && arms
            .iter()
            .all(|arm| arm["logits"]["failedElements"] == 0 && arm["greedyTokenMatches"] == true);
    Ok(json!({
        "schemaVersion":1,"status":if passed {"passed-fixed-step-cpu-backend-parity"} else {"failed-fixed-step-cpu-backend-parity"},
        "deviceModel":device_model,"modelSha256":scalar.report["modelSha256"],"adapterSha256":scalar.report["adapterSha256"],
        "checker":scalar.report["checker"],"captureToolsSha256":scalar.report["captureToolsSha256"],
        "captureRunnerRevision":scalar.report["captureRunnerRevision"],"prismSource":scalar.report["prismSource"],
        "rowWorkers":scalar.report["rowWorkers"],"suppliedToken":scalar.report["suppliedToken"],
        "kvCache":scalar.report["kvCache"],"configuredScaleBits":scalar.report["configuredScaleBits"],
        "absoluteTolerance":ABSOLUTE_TOLERANCE,"relativeTolerance":RELATIVE_TOLERANCE,
        "scalar":{"execution":scalar_execution,"loadedZeroBitExact":scalar.report["loadedZeroBitExact"],
            "configuredFiniteLogitsChanged":scalar.report["configuredFiniteLogitsChanged"]},
        "neon":{"execution":neon_execution,"loadedZeroBitExact":neon.report["loadedZeroBitExact"],
            "configuredFiniteLogitsChanged":neon.report["configuredFiniteLogitsChanged"]},
        "arms":arms,"writerBasisQualified":false,"performanceQualified":false,
        "rollbackQualified":false,"tiledQualified":false,"acceleratorQualified":false,"defaultMayChange":false,
    }))
}
