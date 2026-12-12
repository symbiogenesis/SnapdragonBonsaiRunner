# Residual steering and surgical abliteration

**Surgical Runtime Steering v2 (`prism.residual_steering.v2`, `SB2STR02`)** is the
primary active path for opt-in refusal relief and `W9` behavioral steering on
[Ternary Bonsai 2.5 27B](model-selection.md#default-native-model-representations)
(`PQ2_0` and `current-repacked-PTQ1_0`) and [NariQ](model-selection.md#opt-in-qwen38-27b-nariq-trellis-representations).
All steering directions must be derived strictly from the **active base model's own**
weights or activations using pure Rust and PowerShell 7.6+ tooling, leaving the
packed base GGUF (`~5.95–7.21 GiB`), stacked `DaisyRose` (`r = 16`), and all 64
Hexagon NPU fused FFN chains untouched.

The legacy Bonsai-2 Orca rank-1 LoRA (`bonsai-abliterate-lora.gguf`) is **retired**
from application use and backlog; see [Swift LoRA](swift-lora.md) strictly for its
historical archive and [`qualification`](validation.md#historical-scorer-replay)
replay contract.

## Executive decision and five-way paradigm comparison

| Paradigm | Artifact / Mechanism | Weight edits | Runtime toggle & `0.0` bypass | Status in Runner |
| --- | --- | --- | --- | --- |
| **Orca Bonsai-2 rank-1 LoRA** | `bonsai-abliterate-lora.gguf` (`9,682,464 B`, PTQ1-derived) | External LoRA GGUF | Scale `0.0` | **Retired.** `4.58%–12.08%` trit drift vs Bonsai 2.5 (`relW = 0.26–0.42`) and unresolved `gdn_v_grouped=true` `ssm_out` ordering ([archive](swift-lora.md)). |
| **Community in-place ternary edits** | `AtomicChat/Ternary-Bonsai-2.5-27B-Uncensored-GGUF`, `dealignai/Bonsai-2.5-27B-UNCENSORED-GGUF` | Rewrites packed ternary base | None (fixed weights) | **No-go.** Violates Runner's immutable-GGUF invariant, breaks verified base digests/caches, and duplicates `~6–7 GiB` base storage. |
| **Heretic 2.0 ARA / `W9` low-rank weight LoRA** | `r = 1..4` F16/F32 LoRA (`weight-patch` `pdlp-preconditioned` + `nullSpacePreserveRidge`, `lora-diff-audit` `fold-patch`) | External `< 10 MiB` LoRA GGUF | Scale `0.0` (`MultiRankAdapter`) | **Phase 3 fallback only.** Targets `npu-friendly` residual writers (`ffn_down`, `attn_output`); kept in reserve only if runtime steering proves insufficient. |
| **Orca v1 runtime residual projection** | `prism.residual_projection.v1` (`refusal_dir_fp32.bin`, `20,480 B`) | None | Per-turn (`0.0..=2.0`) | **Superseded opt-in baseline.** Single cross-layer unit direction; lacks per-layer specialization, multi-direction cones, and CAST gating. |
| **Surgical Runtime Steering v2** | **`prism.residual_steering.v2` (`SB2STR02`)** | **None** | **Per-turn (`0.0..=2.0`), bit-exact `0.0` bypass** | **Primary active path.** Multi-direction (`k = 1..=4`), half-space rectification (`0.0` KL on benign tokens), optional CAST gate & Adaptive Withdrawal. |

Low-rank residual steering modulates existing linear traits (refusal, prose clichés,
sycophancy, or rumination length); it does **not** add coding, math, or reasoning
intelligence. Primary capability-per-GB work remains multi-rank spectral-denoised
RL adapters ([DaisyRose composition](daisyrose-composition.md)), reserved `*-mtp`
speculation, Hexagon NPU / Adreno Vulkan acceleration, and future base upgrades.

## Mathematical and binary contracts

### Orca v1 (`prism.residual_projection.v1`)

`prism.residual_projection.v1` applies a single cross-layer 5,120-dimensional unit
vector `d` (`directions/refusal_dir_fp32.bin`, `20,480` bytes, little-endian `F32`,
L2 norm within `1e-5` of `1.0`, pinned in
[swift-lora.direction.json](../config/swift-lora.direction.json)):

- **Update rule:** Across active layers `[layer_min, layer_max]`,

  ```text
  c = (y · d)                         # or max(0, y · d - threshold) on v0.1.49+
  y' = y - alpha * c * d
  ```

  with optional exact `f64` L2 norm preservation (`y'_np = y' * (||y||_2 / ||y'||_2)`
  computed in binary64 with a zero-norm guard).
- **Scale and bypass:** `alpha` spans `[0.0, 2.0]`; `alpha == 0.0` short-circuits
  before touching hidden states for bit-exact baseline parity.
- **v0.1.49+ half-space option:** `threshold` adds half-space gating on `v1` without
  changing the `20,480 B` direction payload; full per-layer multi-direction cones
  require `v2`.

### Surgical Runtime Steering v2 (`prism.residual_steering.v2`, `SB2STR02`)

`prism.residual_steering.v2` upgrades single-vector `v1` subtraction to a per-layer,
half-space-rectified, conditionally gated steering artifact (`SB2STR02`):

- **Binary container (`SB2STR02`):** 8-byte magic `SB2STR02` followed by typed
  header metadata (hidden dimension `5120`, layer range within `0..63`, direction
  rank `k` in `1..=4`, optional CAST detector record, optional Adaptive Withdrawal
  token window) and per-layer orthonormalized `F32` unit directions `d_{l,j}`
  (`||d_{l,j}||_2 = 1`) paired with calibrated half-space thresholds `tau_{l,j}`.
- **Half-space rectified multi-direction update:** At each active layer `l` and
  orthonormal direction `j = 1..=k`:

  ```text
  c_{l,j} = max(0, y · d_{l,j} - tau_{l,j})
  y'      = y - alpha * sum_{j=1..k} (c_{l,j} * d_{l,j})
  ```

  Whenever `y · d_{l,j} <= tau_{l,j}` for all `j`, every `c_{l,j} = 0`, producing
  **bit-exact `0.0` KL divergence on benign tokens** without modifying unrelated
  syntax, tool-call framing, or self-correction loops.
- **Optional CAST detector gate (`arXiv:2409.05907`):** Evaluates a calibrated
  conditional activation detector (`y · d_cast >= tau_cast`) before enabling the
  layer's steering projection, suppressing false-positive triggers on benign
  technical or reasoning contexts.
- **Optional Adaptive Withdrawal token window:** Limits or tapers steering to the
  early assistant-response decision window after the prompt boundary so initial
  refusal/register commitment is steered while longer downstream reasoning and
  prose generation run unmodified.
- **Exact binary64 norm preservation:** Accumulates dot products and renormalizes
  `||y'||_2` to `||y||_2` in `f64` when norm preservation is active, preventing
  across-layer residual norm inflation or collapse.

### Hardware and backend boundaries

| Backend | `v1` (`prism.residual_projection.v1`) | `v2` (`SB2STR02`) | Invariants |
| --- | --- | --- | --- |
| **CPU NEON** | Supported (`v0.1.42+`) | Supported (`v0.1.49+`) | Inline hidden-state projection; `alpha == 0.0` bypasses arithmetic bit-exactly. |
| **Hexagon NPU** | Deferred residual add | Deferred residual add | All 64 fused `external_ffn_swiglu` packed ternary chains remain untouched; steering runs at the host residual stream boundary outside `ssm_out` / NPU matmuls. |
| **Adreno Vulkan** | GPU kernel (`v0.1.42+`) | Pending `v0.1.49+` qualification | Must preserve exact `alpha == 0.0` parity, rollback state, and F64 norm bounds. |

## Pure-Rust Bonsai-2.5-native extraction and calibration workflow

When reusing producer-bound capture receipts, each `captureEvidence` pin
contains the receipt `path`, its independently retained `sha256`, and the
independently frozen `promptTokensSha256` (SHA-256 of comma-separated decimal
token IDs in rendered order). Extraction checks the receipt schema, prompt
token identity and count, capture bytes, graph and checker identity, and
rejects prompt/capture reuse across roles. This is an input-identity check,
not proof of semantic disjointness, behavioral effectiveness or deployment
qualification.

All extraction, calibration, and comparison steps run in **pure Rust and
PowerShell 7.6+** with **zero Python** and **zero `cargo` builds during
owner-device trials** (prebuild `bonsai-tools.exe` and `swift_model_check.exe`
offline).

1. **Capture native residuals (`swift_model_check residual-capture`, `SB2CAP01`):**
   Record per-layer (`0..63`) Bonsai-2.5-native residual activations across strictly
   disjoint target/contrast, benign/preserve, and development splits in `SB2CAP01`
   format, binding model, runtime, template, and scale digests.
2. **Extract and calibrate `SB2STR02` (`bonsai-tools steering-extract`):**
   Run `plan`, `extract`, and `inspect` against `SB2CAP01` inputs:
   - **Biprojection:** orthogonalizes the target contrast direction against the
     benign/capability mean difference so shared formatting or refusal-adjacent
     syntax is preserved.
   - **Rank `1..=4` Jacobi SVD:** extracts an orthonormal multi-direction cone
     (`k = 1..=4`) per selected layer without Python/LAPACK dependencies.
   - **AlphaSteer Tikhonov null-space projection (`arXiv:2506.07022`):** projects
     steering vectors into the regularized null space of the preserve-split
     activation covariance `(H_preserve^T H_preserve + ridge * I)` to minimize
     collateral drift on capability and creative prompts.
   - **Quantile threshold `tau` calibration & optional CAST gate:** sets `tau_{l,j}`
     from benign/preserve projection quantiles so benign tokens remain in the
     zero-response half-space, and optionally fits a CAST detector gate.
3. **Verify logit & KL parity (`bonsai-tools teacher-forced-compare`):**
   Compare retained `swift_model_check forward` full-vocabulary snapshots between
   baseline (`alpha = 0.0`) and steered runs on benign and target sequences,
   verifying bit-exact `0.0` KL at `alpha = 0.0` and near-`0.0` KL on benign splits.
4. **Orchestrate end-to-end (`scripts/weight-editing/Invoke-SteeringPipeline.ps1`):**
   Composes `residual-capture`, `steering-extract`, `inspect`, and evaluation
   under [WeightEditing.Common.psm1](../scripts/weight-editing/WeightEditing.Common.psm1)
   with `New-BudgetTracker` (default `300 s`, ceiling `900 s`), `Get-HostPowerSnapshot`,
   and `Test-PowerEligibility` AC/battery guards.

For file-backed extraction, retain each live `Capture` summary with
`-SummaryOutputPath`. Supply a fresh capture output path and pin the
prebuilt checker with `-ExpectedCheckerSha256`. The native capture command
supervises the checker and its descendants until the original UTC or
monotonic deadline, then verifies the event against the staged binary
before publishing it.

Pass `-CaptureEvidencePath` to `Extract` to bind the contributing bytes
to those receipts. The JSON object declares `modelSha256`, `checkerSha256`,
`graphIdentity`, `backend` and `rowWorkers`. Its `positive`, `negative` and
optional `preserve` arrays each contain one `{ "path": "...", "sha256": "..." }`
per capture in the corresponding input order. Freeze these pins from the
reviewed capture summaries. The extraction receipt records content digests
and roles and rejects repeated capture bytes or repeated prompt token
sequences. Separate group, template and held-out review still establish
semantic split independence. Legacy extraction without receipts records
`captureInventory.producer` as null.

### Unified `W9` behavioral steering scope

The same `SB2STR02` extraction pipeline covers both surgical refusal relief and
`W9` behavioral sliders when an observed Bonsai 2.5 defect motivates opt-in tuning:

- **Surgical refusal relief:** avoids false-positive refusals in creative fiction
  or defensive technical/security analysis without harming Qwen3.8-27B
  self-correction loops.
- **Anti-slop and anti-sycophancy sliders:** dampens AI prose clichés and
  excessive deference via contrast-pair residual projections rather than GPU
  fine-tuning.
- **Base-native anti-overthinking / conciseness:** contrasts Bonsai 2.5's own
  concise versus ruminating chains of thought (never cross-checkpoint diffs such
  as the closed `Swift-1.5` transfer) with half-space/CAST gating so necessary
  multi-step reasoning is not truncated.

## Application CLI, broker policy, and native Settings UI

- **Provisioning (`v1` direction):**

  ```powershell
  bonsai-tools provision --json (@{ operation = 'residual-direction'; dataDirectory = "$env:LOCALAPPDATA/SnapdragonBonsai" } | ConvertTo-Json -Compress)
  ```

  Stages and verifies `data/directions/<sha256>/refusal_dir_fp32.bin` (`20,480 B`,
  SHA-256 `06ab5afef2529d9302748507c85913d55dff53b7b739ccc98d8db7716ebd36b2`).
- **CLI & launcher flags:** `bonsai-chat`, `bonsai-broker`, `bonsai-tools chat`,
  and [Start-Chat.ps1](../scripts/Start-Chat.ps1) accept
  `--residual-direction <ABS_FILE>` / `--no-residual-direction`
  (`-ResidualDirection` / `-NoResidualDirection`). Passing `--residual-direction`
  against a pinned Prism runtime `< 0.1.42` is rejected fail-closed at startup;
  `v2` (`SB2STR02`) artifacts and `v1` half-space `threshold` controls require
  Prism `v0.1.49+`. Runner pins `v0.1.54`.
  An explicitly supplied and verified `SB2STR02` bundle starts enabled in new
  conversations at scale 1.0, using its recorded norm-preservation setting.
  To run a loaded-zero control, set the per-turn scale to zero. To launch
  without the bundle, omit the explicit path and use `--no-residual-direction`.
  [Runtime lock](../config/prism-inference.lock.json)
- **Local v2 default**. Run `bonsai-tools steering-extract --request C:\Edits\activate.json`
  with `operation` set to `activate-steering`, an existing `dataDirectory`,
  optional `primaryPath` and a nested `extract` recipe with `captureEvidence`.
  Omit the nested operation and output paths. The tool selects the base from
  the producer receipts, regenerates the 5,120-wide, 64-layer bundle in
  temporary storage and installs the replayed digest as a
  [local weight edit](chat-packages.md#local-weight-edits). The first turn of
  a new conversation uses the bundle's norm setting. A prior selection or
  deactivation survives unless `replaceExisting` is true.
- **Broker policy (`bonsai-cpu-policy::residual_projection` & `bonsai-broker`):**
  [swift-lora.direction.json](../config/swift-lora.direction.json) keeps
  `defaultEnabled: false` (`Bonsai 2.5`) and `defaultEnabledNariq: false` (`NariQ`),
  with opt-in defaults `defaultScaleTenths: 10` (`alpha = 1.0`),
  `defaultNormPreserving: true`, and scale bounds `[0.0, 2.0]`. The broker forwards
  per-turn `"residual_projection"` settings only when verified ready at startup.
- **Native Rust `egui` Settings UI (`bonsai-chat`):** Exposes the opt-in steering
  toggle, scale slider (`0.0–2.0`), norm preservation checkbox, surgical layer-band
  presets (`All layers 0–63`, `Mid-late surgical 24–47`, `Late peak 40–63`,
  `Custom`), and the `v0.1.49+` half-space threshold control.

## X2 vetting status, remaining gates, and Phase 3 fallback

- **X2 Trial #1 & Trial #2 ([orca-residual-projection-x2-vet.md](evidence/orca-residual-projection-x2-vet.md)):**
  - Trial #1 (`50.632 s`, AC `17% -> 18%`) passed `0.0` bit-exact parity (`8/8`
    logit SHA-256 digests, `maxAbsDiff = 0.0`), 64-layer cosine probe (late peak
    `L58 = 0.022814`), and `:1.0:np` rollback (`cancelledProvisionalToken: 4`,
    `continuationToken: 4`).
  - Trial #2 Arm 4 (`2.426 s`, AC `22% -> 22%`) exited cleanly at `stage=memory`
    admission (`11.2 GiB` available RAM while `vmmemWSL` held `14,133 MiB`).
- **Remaining qualification gates:** Hosted CI conformance across `v1`/`v2`
  on the pinned runtime and a new bounded AC X2 workload (`>= 16 GiB`
  free host RAM) covering `0.0` parity, full-state rollback, `DaisyRose` / `NariQ`
  composition, and `DR-G2`-style blind quality review before any opt-in promotion.
  See [PLAN.md](../PLAN.md#secondary-adapter-compression-refitting-and-qualification).
- **Phase 3 fallback (persistent weight-space LoRA):** Only if runtime `v2`
  steering cannot resolve a specific defect, fall back to a `< 10 MiB` `r = 1..4`
  `npu-friendly` weight LoRA via `bonsai-tools weight-patch` (`pdlp-preconditioned`
  + `nullSpacePreserveRidge`) and `lora-diff-audit` (`fold-patch` / `edit-adapter`),
  governed by the [weight-editing playbook](weight-editing-playbook.md) and
  [weight-space programming](weight-space-programming.md#offline-fitting-and-an-explicit-native-research-path).
