# Weight-editing playbook

This playbook synthesizes the repository's gradient-free and linear-program
weight-editing primitives for **Ternary Bonsai 2.5 27B** (`PQ2_0` and
`current-repacked-PTQ1_0`) on native Windows ARM64, alongside the reusable
PowerShell 7.6+ wrappers in [`scripts/weight-editing/`](../scripts/weight-editing/WeightEditing.Common.psm1).
Use [weight-space-programming.md](weight-space-programming.md) for the research
boundaries and [PLAN.md](../PLAN.md#direct-lora-weight-editing) for backlog status.

All offline edits preserve the packed ternary base (`~5.95–7.21 GiB`) and
`npu-friendly` residual-writer boundaries (`ffn_down`, `attn_output`, `attn_q`,
`attn_k`, `attn_v`, excluding `ssm_out` and leaving all 64 Hexagon NPU fused FFN
chains intact). Never invoke Python or compile via `cargo` during an
owner-device trial.

## Decision table: editing goal to Rust tool and PowerShell script

| Editing goal | Primary method | Rust command (`bonsai-tools`) | PowerShell wrapper |
| --- | --- | --- | --- |
| Runtime residual steering & surgical abliteration | `SB2STR02` multi-direction (`k = 1..4`) biprojection + AlphaSteer null-space + half-space `tau` + CAST | `swift_model_check residual-capture` -> `steering-extract` (`plan`, `extract`, `inspect`) -> `teacher-forced-compare` | [Invoke-SteeringPipeline.ps1](../scripts/weight-editing/Invoke-SteeringPipeline.ps1) |
| Rank-1 FFN behavioral patch + folding/refit | Optional `ffn_patch_probe`, preconditioned restarted PDLP + active-set polishing, AlphaEdit null-space ridge | `weight-patch` (`direction`, `fit`) + optional `lora-diff-audit` (`fold-patch`, `refit-a`) | [Invoke-LpWeightPatch.ps1](../scripts/weight-editing/Invoke-LpWeightPatch.ps1) |
| In-band surgical Orca sweep *(historical/legacy)* | Band/family/layer-gain magnitude pruning (`linear-a-band-magnitude-edit-v1`) | `adapter-edit` (`inspect`, `create`) | [Invoke-AdapterSweep.ps1](../scripts/weight-editing/Invoke-AdapterSweep.ps1) (`-Mode OrcaBand`) |
| Multi-rank DaisyRose algebraic sweep | Rank cap, depth curves, orthogonalization, AlphaEdit ridge, CANS/LS-LoRA | `lora-diff-audit` (`edit-adapter`, `verify-adapter`) | [Invoke-AdapterSweep.ps1](../scripts/weight-editing/Invoke-AdapterSweep.ps1) (`-Mode MultiRankEdit`) |
| Equal-byte variable-rank allocation | `swift_model_check site-sensitivity` + LookAtMyQuant KL-gap & Softmax-Fisher exact MCKP | `swift_model_check site-sensitivity` -> `lora-diff-audit` (`reallocate-ranks`, `verify-adapter`) | [Invoke-AdapterSweep.ps1](../scripts/weight-editing/Invoke-AdapterSweep.ps1) (`-Mode ReallocateRanks`) |
| W4 direct `A`-factor refitting | EoRA/Wanda activation-weighted ridge, aligned LP, CANS, sparsity constraints | `lora-diff-audit` (`refit-a`, `realign-factors`, `verify-adapter`) | [Invoke-AdapterSweep.ps1](../scripts/weight-editing/Invoke-AdapterSweep.ps1) (`-Mode RefitA`) |
| Speech TTS/ASR LoRA inspection & pruning | Target-scoped GGUF diff extraction, build, inspect, and coefficient pruning | `speech-lora` (`inspect`, `inspect-gguf`, `diff-extract`, `build`, `prune`) | [Invoke-AdapterSweep.ps1](../scripts/weight-editing/Invoke-AdapterSweep.ps1) (`-Mode SpeechLora`) |
| W8 structured FFN omission & recovery | 1,024-coord Hadamard group omission, U2 MCKP, schema-2 dual-screen ridge fit, schema-3 replay | `ffn-timing` -> `ffn-plan` (v1/v2) -> `calibration-manifest` -> `ffn_patch_probe` -> `ffn-surrogate` (schema 2) | [Invoke-FfnOmissionPipeline.ps1](../scripts/weight-editing/Invoke-FfnOmissionPipeline.ps1) |
| W2/W8 3-arm dense/sparse evaluation | Paired `original-dense`/`edited-dense`/`edited-sparse` or `original`/`omitted`/`compensated` execution & scoring | `weight-edit-eval` (`execute` or `plan` + `swift_model_check` + `score`) + `lora-diff-audit` (`verify-edit-replay`) | [Invoke-ThreeArmEval.ps1](../scripts/weight-editing/Invoke-ThreeArmEval.ps1) |

## Optimal gradient-free and LP methods

### 1. Preconditioned restarted PDLP and AlphaEdit null-space projection

For rank-one FFN behavioral corrections (`delta_W = -d * c^T` at `blk.<layer>.ffn_down.weight`),
vanilla PDHG struggles on ill-conditioned `17,408`-wide post-SwiGLU activations.
The upgraded `weight-patch fit` solver adds:

- **Preconditioned restarted PDLP (`pdlp-preconditioned`)**: diagonal row/column
  Ruiz-style equilibration, adaptive step-size/primal-weight updates, and
  adaptive restarts while retaining the exact primal-dual L1 + hinge optimality
  certificate (`vanilla-pdhg` remains selectable for ablation).
- **Active-set polishing**: refines the final sparse support after convergence and
  recertifies all rounded F32 coefficients before export.
- **AlphaEdit null-space projection (`nullSpacePreserveRidge`)**: projects the
  fit step into the regularized null space of the preserve-split activation
  covariance `(H_preserve^T H_preserve + ridge * I)` so target steering causes
  minimal drift on preserved prompts. Use `alphaEditNullSpaceRidge` in
  `lora-diff-audit edit-adapter` for the same null-space safeguard on multi-rank
  LoRA factors.

### 2. W4 direct `A`-factor refitting (`refit-a`) and `realign-factors`

When an existing multi-rank adapter already owns suitable output directions `B`:

- **Activation-weighted ridge (`EoRA` / `Wanda`)**: fits `A` against captured
  `[in_features]` activations weighted by calibration second moments so rank
  capacity focuses on active hidden subspaces rather than isotropic weight SVD.
- **Aligned LP & CANS**: aligns rank-one LP directions (`sign`, `scale`, `u`)
  directly onto existing `B` columns (`fold-patch` or `refit-a`), constrains
  **final** `A` sparsity (not only `delta_A`), and supports closed-form `CANS`
  neuron scaling (`cans-neuron-scale` with `preserveDistortionBudget`) to
  protect the declared preserve rows. Refit support uses the actual stored
  F16/F32 coefficients; the LP gap is rechecked on those coefficients against
  its narrowed F32 operator, not claimed as production-backend parity. The
  support limit applies to coupled LP ranks (uncoupled ranks remain untouched)
  and to all CANS ranks when provided; a CANS edit must also satisfy its fit
  preservation budget after storage rounding. With pinned `refit-a-ffn`
  captures, every site needs a distinct original receipt, the same parent scale
  and scalar execution profile, and activation-only rows. Exploratory rows
  cannot be mixed with a partially pinned multi-site fit.
- **Manifold realignment (`realign-factors`)**: closed-form Cholesky/Jacobi
  Tikhonov ridge (`realign-b`, `realign-a`, or `alternating-ab`) with fail-closed
  development MSE gating (`allowDevelopmentRegression: false`).

### 3. LookAtMyQuant MCKP rank allocation and Abliterlitics surgical sweeps

- **MCKP variable-rank allocation (`reallocate-ranks` and `ffn-plan` v2)**:
  replaces uniform rank truncation with exact multiple-choice knapsack
  optimization over per-site KL gap (`KL(all) - KL(site = ref)`) weighted by
  output Softmax-Fisher (`E[p_v (1 - p_v)]`) within a strict byte cap
  (`maxPayloadBytes <= 64 MiB`).
- **In-band surgical sweeps (`adapter-edit` / `edit-adapter`)**: forensic
  audits (`Abliterlitics` / `Heretic`) show uniform all-layer subtraction harms
  Qwen3.8-27B self-correction loops. Constrain edits to targeted bands
  (`layerMin`/`layerMax`, e.g. layers `20..47`), `familyScales`, explicit
  `layerGains`, and `depthGainCurve` (`linear`, `cosine`, `power`).

### 4. W8 structured FFN omission, compaction, and selective loading

- **Hadamard block invariance**: `ffn_down` uses folded 1,024-coordinate signed
  Hadamard blocks (17 groups per 17,408-wide layer; down signs at offset `11,264`,
  count `17,408`). Only omit complete contiguous 1,024-coordinate groups while
  preserving original signs and canonical indices.
- **512 MiB material envelope (`ffn-plan`)**: omitting 2 groups across all 64
  layers falls short (`470 MiB` net PQ2 / `380 MiB` net PTQ1 at `r = 16`).
  At least 3 omitted groups per site (or sensitivity-selected heterogeneous mixes
  via `ffn-plan` v2) are required to cross the `512 MiB` net packed-minus-factor
  envelope before allocator/metadata overhead.
- **Dual-arithmetic development gates (`ffn-surrogate` schema 2)**: recovery
  factors fit `teacherTarget - retainedBranch` on normalized width-5,120 inputs
  and must pass **all 3 gates** in **both** algebraic F64 and source-order F32
  (`rank-major-source-order-f32-dot-add-v1`):
  1. Development relative squared error `<= 0.10` (`<= 10%` of teacher energy)
  2. Generalization gap `dev_rel_err - fit_rel_err <= 0.05` (`<= 5pp`)
  3. Compensated development error `<=` uncompensated retained-branch error

### 5. W2 three-arm evaluation (`weight-edit-eval`)

In native chat, each verified adapter supplied with `--extra-lora` starts at
scale 1.0 in a new conversation. Settings can disable or rescale individual
slots. Bonsai remembers these choices with the adapter fingerprint when the
launch order changes. The broker applies the same defaults for API requests
that omit the `lora` list.

#### Prepare a local DaisyRose edit

For ordinary use, PQ2 setup builds the quarter-density edit from the locked
local parent. To keep a separately replayable GGUF or choose a different
recipe, close Chat and run the matching maintenance tool. Use a fresh output
path in an existing external folder.

```powershell
$data = Join-Path $env:LOCALAPPDATA 'SnapdragonBonsai'
bonsai-tools weight-edit-eval prepare-daisyrose --data $data --output C:\Edits\quarter.gguf
```

The command looks up the exact DR-W1 parent. Use `--parent PATH` for
another copy of those same bytes. It regenerates the canonical GGUF and
matches the published file before selecting it for PQ2. Check
`activation.activated`. A prior local selection or opt-out survives unless
`--replace-existing` is supplied. That flag replaces the whole selection.
For an offline candidate only, use `--no-activate`.

For a diagnosed writer, pass `--edit-config` with a JSON object containing
`siteGains` keyed by exact GGUF writer names. Each multiplier must be positive
and at most 100. This selects a custom edit instead of the frozen quarter
recipe. For measured rank reductions use `--reallocate-config` with the
[sensitivity evidence and budget](../tools/bonsai/README.md). This mode
preserves unmeasured sites and requires both factor payload and GGUF byte
reductions. See [activation and rollback](chat-packages.md#local-weight-edits)
for installation details.

#### Compare frozen candidates

Separating weight-edit quality effects from sparse kernel execution requires three
frozen controls at identical base, scale, sampler, context, and prompts:

1. `original-dense`: exact approved/parent adapter on `MultiRankAdapter`.
2. `edited-dense`: frozen candidate GGUF on the same dense `MultiRankAdapter` path.
3. `edited-sparse`: the identical frozen candidate GGUF on the coefficient-sparse
   `A` reduction profile.

Verify the candidate before evaluation with `verify-adapter` and `verify-edit-replay`
so the candidate digest, byte count, envelope, and replay recipe are cryptographically
bound.

Native `execute` runs teacher-forced forward diagnostics for W2 and W8. Its
receipt records `execution.evidenceKind` as `teacher-forced-forward` and reports
per-arm completed forward runs. If the plan supplies `graphIdentities`, every
arm invocation must report its planned identity. Timings describe the selected
forward workload. The receipt remains ineligible for promotion. Use `score`
with independent complete-answer captures and reviewed resource measurements
for the W1 decision.

Native execution requires the reviewed base, parent, candidate and prebuilt
checker SHA-256 values (`-BaseSha256`, `-ParentSha256`, `-CandidateSha256`
and `-CheckerSha256`). For W2 the parent and candidate identify the two
adapter GGUFs. For W8 they identify the compaction plan and frozen compensation
file respectively. Supply `-CommonAdapterSha256` for the standard adapter
when a W8 comparison uses one. The Rust executor verifies the files within
the aggregate allowance and holds them through child teardown on Windows.

When preparing several lanes against a shared Cargo build directory, copy
each reviewed executable to its own revision-specific directory before building
another revision. Record the digest of the copy and use that path for the
trial. Cargo can replace even the executable under a `build/.../out` path
when a later build uses the same target and feature set.

For W1 advancement, submit the independent reviewed plan through
`-PlanRequestPath` or `weight-edit-eval plan`. Its `w1Assessment` contains
`sealedPacketSha256`, `executionSettingsSha256` and a `tasks` object keyed by
each fit, development and held-out task digest listed in `splits`. Each entry
declares its content-group digest in `groupId`, its `dimensions` and one
`category` (`facts`, `reasoning`, `instructions`, `creative-output` or
`intended-adapter-behavior`). Freeze at least four distinct groups per split
and category, all three graph identities, `pins.checkerSha256` and measured
correction/logit max-abs tolerances before opening the held-out packet.
The seal covers the prompts, references, rubrics, rendering and prior
turns. The settings digest covers the execution profile, sampling, resource
accounting and cache policy. Verify those records, blinding, semantic
disjointness, packet diversity and reported values mechanically where possible;
use the [gate decision protocol](validation.md#mechanical-and-agent-decidable-gates)
for residual judgments. Keep review provenance distinct from the scorer's
current record format until qualified admission binds it explicitly.

Pass the original plan as `frozenPlan` and its `planSha256` to `score`.
Supply `infrastructureValid` with the independent infrastructure verdict.
Each end-to-end pair names its frozen `taskSha256`, group, category and
ordering (in the frozen held-out task/order sequence), identifies the exact
captures in `baselineCaptureSha256` and `candidateCaptureSha256` and the
answers and independent review in
`baselineAnswerSha256`, `candidateAnswerSha256` and `reviewSha256`, and
supplies ratings, objective checks, both process peaks and four power
endpoints. Each pair also supplies `middleControl`, the edited-dense invocation:
its `captureSha256`, `answerSha256`, `reviewSha256`, `powerBefore`, `powerAfter`,
`latencyMs`, `peakPrivateBytes`, `complete`, `mandatoryChecksPassed`,
`objectiveChecksPassed` and `ratings` (a map from frozen dimension to 0–4 score).
The middle arm's outcome is retained for weight-versus-execution attribution,
not substituted for the approved baseline or the sparse candidate. The scorer
rejects reused capture digests, checks all six power endpoints, the task/order denominator, measured edited-arm
parity against the plan and per-order benefit thresholds. It reports planned,
completed and scored pair counts by category and separate edited-dense coverage.
The assessment plan digest binds the ordered split lists. Retain the referenced review
and answers for independent replay. W8 has its own three-way and equal-resource
acceptance criteria.

Both `score` and `w8-screen` emit a domain-separated `observationsSha256`
over the typed observations and plan identity. For independent replay, supply
the previously retained digest in `expectedObservationsSha256`; a changed
observation rejects the replay. A matched digest confirms byte-derived typed
identity, not the truth or independence of the measurements or reviewers.
Earlier assessment-plan receipts must be regenerated using the new ordered
split identity before evaluation; they do not qualify new candidates.

For W1 independent source replay, also supply `sourceReplay: {path, sha256}`
in the native `score` request, alongside `expectedObservationsSha256`. The
independently retained manifest (schema 1) has these fields:

  - `planSha256`: the original frozen W1 plan digest.
  - `rubric`: a file pin `{path, sha256}` to the exact frozen rubric bytes,
    matching `w1Assessment.rubricSha256`.
  - `policies`: a map keyed by the frozen held-out task digests. Each value
    pins the original schema-1 objective-policy JSON object. Replay checks both
    its raw file digest and the canonical digest recorded in the task.
  - `captures`: a map keyed by the exact distinct arm capture digests. Each
    value is `{answer, reviews}`, where `answer` pins the exact UTF-8 complete
    answer bytes (no added newline or BOM), and `reviews` is an ordered pair
    of pins to the original typed dimension-review JSON objects.

All paths are expanded, ordinary absolute file paths. The source consumer
rejects missing, surplus, duplicate or altered sources, replays every ordered
objective check against the retained answers and verifies exact typed review
records against the score. It reads files incrementally under a 512 MiB
aggregate byte bound. The path-free receipt reports only replay counts, the
manifest pin and byte accounting. Retain the original sources and their
independent pins rather than copying answers or policies into the score.
Legacy score-only receipts remain diagnostic; even successful source replay
does not verify reviewer/producer authenticity or establish promotion.

When assembling a score from imported arm and pair files, pass the original
`before` and `after` power record with `-AggregatePowerPath`, and use
`-InfrastructureValid` for the infrastructure verdict. Missing capture-time
aggregate power leaves the performance verdict pending.

## Practical recipes (dry-run and live execution)

### Screen W8 normal-effort and equal-resource comparisons

Use `bonsai-tools weight-edit-eval --request <absolute-json-path>` for both
operations. Add `w8Assessment` to a counterbalanced W8 `plan` with distinct
original, omitted and compensated graph identities plus the checker and runtime
pins. Freeze `rubricSha256`, `normalEffortSha256`, `originalEqualEffortSha256`
and `compensatedEqualEffortSha256` in the assessment. Its `tasks` map keys are
the held-out prompt digests. Each entry declares `category`, `groupSha256`,
`equalTimeLimitMs` and `equalPrivateLimitBytes`. Retain the original plan,
the returned `planSha256`, and the independently frozen rubric and effort policies.

Submit `operation: "w8-screen"` with `frozenPlan`, `planSha256`,
`aggregatePower` and `observations` keyed by the same task digests. Each
task has one block per declared ordering, with `ordering`, `normal` (all
three arms) and `equalResource` (original and compensated in the same
relative order). Each observation names the arm and graph and records
`effortSha256`, `captureSha256`, `rubricSha256`, `totalMs`,
`servingPrivateBytes`, `complete` and the arm's before/after `power`.
Include the complete answer and independent review digests as `answerSha256`
and `reviewSha256`, with the reviewed `score` from 0 to 4. Charge all
attempts and verification through completion to that task.

The screen requires the median paired latency ratio to be at most 0.90
and median paired serving-private savings to reach 512 MiB in each
normal-effort ordering. It reports the five arms' reviewed score totals by
category. The normal compensated arm must gain on the original in at least
one category and preserve every category. The equal-resource candidate must
do the same against both the equal-resource original and the normal candidate.
Incomplete attempts, exceeded ceilings and mismatched power retain explicit
outcomes. A passing screen still requires independently verified captures,
review provenance, uncertainty analysis and application qualification.

All workflow scripts share [`WeightEditing.Common.psm1`](../scripts/weight-editing/WeightEditing.Common.psm1)
and support `-PrintRequestOnly` to inspect exact JSON request payloads without
needing a compiled `bonsai-tools.exe` or activation captures.

### Recipe A: Inspect LP + fold-patch / refit-a + probe requests

```powershell
pwsh -NoLogo -NoProfile -File scripts/weight-editing/Invoke-LpWeightPatch.ps1 `
    -PrintRequestOnly -Layer 31 -SolverMode pdlp-preconditioned `
    -NullSpacePreserveRidge 1e-4 -PostFitAction fold-patch

pwsh -NoLogo -NoProfile -File scripts/weight-editing/Invoke-LpWeightPatch.ps1 `
    -PrintRequestOnly -Layer 31 -PostFitAction refit-a `
    -RefitMethod activation-weighted-ridge -MaxNonzeroPerRank 64 `
    -FfnProbePath C:\External\Tools\ffn_patch_probe.exe
```

### Recipe B: Surgical multi-rank sweep, site-sensitivity reallocation, and speech LoRA extraction

```powershell
pwsh -NoLogo -NoProfile -File scripts/weight-editing/Invoke-AdapterSweep.ps1 `
    -Mode MultiRankEdit -LayerMin 20 -LayerMax 47 -TargetMaxRank 16 `
    -DepthGainStart 0.85 -DepthGainEnd 1.15 -DepthGainCurve cosine `
    -AlphaEditNullSpaceRidge 0.01 -PrintRequestOnly

pwsh -NoLogo -NoProfile -File scripts/weight-editing/Invoke-AdapterSweep.ps1 `
    -Mode ReallocateRanks -SwiftModelCheckPath C:\External\Tools\swift_model_check.exe `
    -ModelPath C:\External\Models\Ternary-Bonsai-2.5-27B-PQ2_0.gguf `
    -PreserveUnmeasured -RequireSmaller -MaxRank 16 -PrintRequestOnly

pwsh -NoLogo -NoProfile -File scripts/weight-editing/Invoke-AdapterSweep.ps1 `
    -Mode SpeechLora -Operation diff-extract -SpeechTarget tts -Rank 8 `
    -KeepNumerator 1 -KeepDenominator 2 -SparseA -PrintRequestOnly
```

#### Derive one speech candidate

For a voice-design transfer experiment, take the difference between the pinned
VoiceDesign donor and the pinned Base talker at one shared projection. The speech
service applies the resulting adapter to Base when it synthesizes with the designed
reference voice. Keep the reference description, text and sampler fixed across
baseline and candidate for each blind listening pair. The following preview
selects one key projection in layer 0, rank one and half of the input coefficients.
Supply absolute GGUF paths and a fresh output file under an existing directory.

```powershell
pwsh -NoLogo -NoProfile -File scripts/weight-editing/Invoke-AdapterSweep.ps1 `
    -Mode SpeechLora -Operation diff-extract -SpeechTarget tts `
    -SpeechProfileName voicedesign-to-base-k0-r1 -SiteFilter talker.blk.0.attn_k.weight `
    -BaseGgufPath $baseTalker -TunedGgufPath $voiceDesignTalker -OutputPath $candidate `
    -Rank 1 -KeepNumerator 1 -KeepDenominator 2 -SparseA -PrintRequestOnly
```

To derive a correction for a smaller ASR model, set `-SpeechTarget asr`,
`-BaseGgufPath` to a compatible lower-precision ASR GGUF and `-TunedGgufPath`
to its higher-precision counterpart. For instance, select
`-SiteFilter dec.blocks.0.attn.q.weight` with the same rank and keep fraction.
The extractor accepts F32, F16, Q8_0, Q4_K and Q6_K projections and binds both
GGUF digests in its receipt. Check the selected site's reported types and dimensions.
The shipping ASR service verifies the pinned Q8_0 model. An end-to-end comparison
needs independently admitted smaller weights, paired held-out transcripts and
actual latency and peak process memory for each configuration.
For the current resource screen, independently pin the exact ordered workload
JSON and all normalized 16 kHz mono F32 little-endian PCM files it names.
Supply its pin as `resourceAssessment.workload`, alongside the plan and capture
pins; the plan's `workloadSha256` must match those exact JSON bytes. The schema-1
workload binds `referenceSha256`, `settingsSha256` and ordered `clips` entries
`{"pcm":{"path":"…","sha256":"…"},"sampleCount":…}`. Each clip must contain
1–480,000 finite samples, with one unique PCM digest per reference transcript.
Each resource observation supplies the exact ordered `pcmSha256s`. Missing
workload bytes or order evidence leaves performance eligibility pending;
mismatched order or modified bytes reject. This replay checks input identity,
not that the recorded native process actually consumed those bytes.

#### Prepare a smaller ASR base

Use the locked Q8_0 reference and the Q4_K_M donor from the same conversion
revision. The donor is `Qwen3-ASR-1.7B-Q4_K_M.gguf`, 1,319,830,496 bytes,
SHA-256 `b7afe3674f653fa84f712ed2440353c6e7cf7f93697fef76b05a26538b24844e`.
The reference is 2,185,030,624 bytes. Both identities are checked on open
files. [Pinned donor](https://huggingface.co/handy-computer/Qwen3-ASR-1.7B-gguf/blob/0e0a596e3959c3f3f2ab7d443a5b6f0f4a4bba6f/Qwen3-ASR-1.7B-Q4_K_M.gguf)

Pass this request to `bonsai-tools speech-lora --request PATH`, supplying
existing absolute input paths and a fresh external output path.

```json
{
  "schemaVersion": 1,
  "operation": "prepare-asr-base",
  "referenceGgufPath": "C:/Models/Qwen3-ASR-1.7B-Q8_0.gguf",
  "donorGgufPath": "C:/Models/Qwen3-ASR-1.7B-Q4_K_M.gguf",
  "outputPath": "C:/Models/asr-decoder-mixed.gguf"
}
```

The writer substitutes Q4_K or Q6_K payloads for eligible Q8_0 decoder
projections. To limit the substitution, supply a nonempty `sites` array such
as `["dec.blocks.0.attn.q.weight"]`. The encoder, tokenizer and other tensors
come from the reference. Use the output GGUF and its `baseSha256` for the
separate schema-2 `diff-extract` step. The donor digest identifies a different
file and cannot stand in for the generated base in capture.

The frozen `asr-decoder-mixed-q0-r1` candidate uses all 169 eligible
projections. The mixed GGUF is 1,463,747,552 bytes, SHA-256
`825a522ce3373256513bbc092a00d3306090824b211f73d462cea7dc1ec20b3f`.
With that base, use schema-2 `diff-extract`, `name: "asr-decoder-mixed-q0-r1"`,
`target: "asr"`, the original Q8_0 as `tunedGgufPath` and both source
pins. Select only `dec.blocks.0.attn.q.weight`, rank 1, scale 1.0,
`keepNumerator: 1`, `keepDenominator: 2` and `sparseA: true`.
The resulting adapter is 44,647 bytes, SHA-256
`99aee45ec23273fe27bcc3e90f2af3d22211ad413127d71b9735bbb8dfb4c2fc`.
The extractor verified 475,853,376 bytes of retained tensors. At the selected
projection the exported correction's relative reconstruction error is 0.998154.
End-to-end word error, latency and process memory still need all three capture arms.

#### Capture a frozen ASR recovery candidate

Chat now requests the frozen mixed decoder with recovery by default. The
original Q8_0 model remains selectable in **Settings → Voice → Speech models**
and with `--no-asr-weight-edit`. Setup can use the original recognizer when
it cannot acquire the donor or reserve enough space. Check the selected
model in Settings before diagnosing the installed path. Keep qualification
on the three explicit arms below. Default selection supplies no accuracy
or performance verdict.

The frozen English screen uses two LibriSpeech `test-clean` recordings,
`1089-134686-0001` and `1221-135766-0002`. They contain 106,000 and
77,200 mono samples at 16 kHz, or 11.45 seconds per arm. The recordings come
from different readers and books. Selection and reference preparation used
the published corpus and book text before running the recovery candidate.
This small read-speech screen covers 29 words. Exposure of the original ASR
model to public material during pretraining is unknown. Credit Vassil
Panayotov, Guoguo Chen, Daniel Povey, Sanjeev Khudanpur and the LibriVox
readers. The corpus is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[LibriSpeech SLR12](https://www.openslr.org/12/)

The native example verifies the WAVs and `trans.txt` against their pinned
digests and converts signed PCM16 to normalized little-endian F32. The
literal WER references use the original books' capitalization and punctuation.
The tool also checks their word sequences against the mirror's independent
utterance labels. [Frozen WAVs and labels](https://huggingface.co/csukuangfj/icefall-asr-librispeech-pruned-transducer-stateless5-2022-05-13/tree/4f87c720a53a66b2b827b8a5fa65b5a21d4e5ed4/test_wavs),
[A Portrait of the Artist as a Young Man, chapter III](https://www.gutenberg.org/cache/epub/4217/pg4217-images.html),
[The Scarlet Letter, chapter VI](https://www.gutenberg.org/files/33/33-h/33-h.htm)

In PowerShell, choose a fresh temporary source directory and a fresh external
output directory under an existing parent. Build the converter before starting
any model trial. Four workers here fixes the subsequent workload settings.

```powershell
$source = Join-Path $env:TEMP ("librispeech-test-clean-" + [guid]::NewGuid())
$output = Join-Path $env:LOCALAPPDATA 'SnapdragonBonsai/research/weight-editing/librispeech-test-clean-pair-v1'
$upstream = 'https://huggingface.co/csukuangfj/icefall-asr-librispeech-pruned-transducer-stateless5-2022-05-13/resolve/4f87c720a53a66b2b827b8a5fa65b5a21d4e5ed4/test_wavs'
New-Item -ItemType Directory -Path $source -ErrorAction Stop | Out-Null
foreach ($leaf in '1089-134686-0001.wav', '1221-135766-0002.wav', 'trans.txt') {
    Invoke-WebRequest "$upstream/$leaf" -OutFile (Join-Path $source $leaf)
}
cargo run --locked --offline -p bonsai-tools --no-default-features --example prepare_asr_edit_pair -- $source $output 4
```

Keep the two F32 files with the emitted `reference` and `workload` pins for
the three-arm capture. The reference pin travels with the PCM. The workload
pin includes absolute PCM paths and changes if the pair is prepared elsewhere.

The native `bonsai-asr-replay --edit-capture` route produces complete,
source-pinned three-arm recognition corpora rather than independent transcripts
with matching labels. Build the native ARM64 replay binary with
`rust-qualification` in its owning source lane **before** starting a device
allowance. Independently authenticate its source/executable, the existing
locked Q8_0 ASR model, smaller model and extraction receipt before selecting
the experiment. No model is provisioned or production lock changed.

Use `speech-evaluation` operation `asr-edit-profile` with `workers` (1–18,
explicit for every arm) for the canonical native settings digest. Prepare the
independent schema-1 reference transcripts, PCM workload and resource plan
described above. For actual native capture each PCM clip must contain
201–480,000 finite normalized F32 samples in `[-1, 1]`, with its exact
little-endian bytes pinned. The resource plan freezes a permutation of
`original`, `smaller` and `edited`, the original `budgetMs` (whole seconds,
between 60 and 900 seconds), reason, model/adapter/derivation/settings and
workload identities, and positive latency/private-commit savings thresholds.

Prepare this plan without loading a model using `asr-edit-plan`. Supply
`reference`, `workload` and `derivation` as independently reviewed file pins,
`executableSha256`, `workers`, `adapterScale`, `order`, `budgetMs`,
`budgetReason`, `estimatedSeconds`, `minLatencySavingsBasisPoints` and
`minPrivateSavingsBytes`. The tool derives the model identities from the
compiled reference lock and pinned extraction receipt, replays the native PCM
extent/normalization and reference identities, rejects a zero reference-word
denominator, and emits a schema-2 `planJson` with its exact `planSha256`. Save
the embedded bytes without reserializing and use that pin for capture. Review
the ordered clips, sample counts and conservative estimate before starting
the declared allowance. Schema 2 binds the estimate for capture and retained
native-run replay; changing it requires a new reviewed plan before the trial.
The plan does not verify actual model/executable bytes, authenticate provenance,
or establish that the workload will fit on hardware.

Use operation `asr-edit-capture` with these fields:

- `plan`, `reference`, `workload`: independent absolute file paths and
  SHA-256 pins to the frozen inputs;
- `executable`, `executableBytes`: absolute path and reviewed length of the
  prebuilt `bonsai-asr-replay.exe`;
- `referenceModel`, `smallerModel`, `adapter`: absolute local paths to the
  admitted locked reference, smaller base and recovery adapter;
- `evidenceDirectory`: fresh external absolute output directory;
- `workers`, `ownerStartedTick`, `clockFrequency`, `estimatedSeconds`:
  common worker count, original monotonic start/frequency and predeclared
  conservative estimate covering intake, all three arms, cleanup and retention;
- `parentProcessId`, `parentCreationTimeFileTime`: live owning process identity.

Each arm is one fresh single-process Job, with 9 GiB initial available RAM,
5 GiB ongoing physical reserve and 16 GiB memory limit, under the same inherited
deadline (30 seconds reserved for teardown/retention). Keep the guards on all
reviewed inputs, per-arm request/receipt/corpus pins, per-arm and aggregate clock
and power observations, and failed/no-go outcomes. Stop if the selected workload
cannot fit; never reset the clock or rerun a failed arm in that allowance.

On completion, the producer returns a pinned-input `comparisonRequest` for
`asr-edit-compare`. The schema-2 resource record now references the native run,
which independently replays each exact child handoff, ordered complete corpus,
receipt, compiled model/derivation identities, timing and teardown. The
reported sampled private-commit peak is a 25 ms lower bound, not mapped model
residency or a measured continuous peak. Equal power endpoints do not establish
uninterrupted stability. Legacy resource screens remain diagnostics;
`sourceBoundCaptureVerified` and `sourceBoundScreenPassed` distinguish the
native replay. New captures require a schema-2 plan with its independently
frozen conservative estimate. Historical native proofs remain replayable but
cannot pass the current source-bound screen without
`independentlyFrozenEstimateVerified`. External authentication, held-out acceptance, hosted/actual
device evidence and production qualification remain separate and required.

#### Capture the frozen TTS candidate against its parent

The source-bound diagnostic capture is separate from the ordinary TTS
quantization matrix. Build the native ARM64 `bonsai-tts-replay` binary with
`rust-qualification` in the owning source lane **before** any device budget
starts. Authenticate the executable and its source, compiler and model lock
independently. Use `speech-evaluation` with operation `tts-edit-profile` and
`workers` (an explicit integer) to derive the compiled Q8_0 model-set digest and
canonical common settings digest without loading weights. Independently review
those identities and the executable SHA-256; supply them to
`tts-edit-plan`. Include a `workload` object containing
`totalAllowanceSeconds`, `estimatedSeconds` and `workloadReason`. This binds
the original allowance, conservative estimate and reason to the independently
frozen assessment alongside the paired request inventory. Save and pin its
entire JSON result and exact embedded `assessmentJson` before capture.

Use `speech-evaluation` with operation `tts-edit-capture` and these fields:

- `plan`: absolute path and SHA-256 of the independently reviewed plan;
- `executable`, `executableBytes`: the prebuilt, reviewed
  `bonsai-tts-replay.exe` and its byte count;
- `dataDirectory`, `adapterPath`: the already provisioned locked Q8_0 speech
  model set and frozen rank-one candidate (30,460 bytes, scale 1.0);
- `evidenceDirectory`: a fresh absolute directory outside the checkout;
- `workers`: the same explicitly reviewed worker count;
- `ownerStartedTick`, `clockFrequency`: the original owner's monotonic counter
  and frequency; `totalAllowanceSeconds`, `estimatedSeconds`,
  `workloadReason`: the original, predeclared allowance, conservative estimate
  including preparation, both arms, cleanup and retention, and the reason
  (exactly as frozen in the plan);
- `parentProcessId`, `parentCreationTimeFileTime`: the live owning process identity.

The operation neither provisions nor compiles. It requires two fresh supervised
processes, one absent-adapter and one Base-only fixed edit, in that order, each
capturing both frozen, distinct voice/text pairs under identical settings. The
unchanged 9 GiB admission, 5 GiB physical reserve and 16 GiB per-process Job
commit ceiling apply. The native tool owns one inherited clock with 30 seconds
reserved for teardown and retention. If the fixed work cannot fit the original
budget, do not run it or split it into repeated trials.

Each successful arm preserves the original canonical mono 24 kHz PCM16 WAVs
and exact, pre-conditioning Design-reference F32 samples in little-endian
order. They are not reconstructed or normalized from the edited waveform.
The native producer verifies that both independently generated Design
references have identical bytes for each pair, that the child returned every
requested case, and that both Jobs were torn down. The run summary preserves
per-arm and aggregate power observations, resource observations, original
deadline, failure/teardown and exact child receipt/request pins. Incomplete or
mismatched runs do not publish a usable listening manifest. Retain the producer
requests, receipt, original reference PCM and WAVs for independent replay.
Current replay also enforces the fixed resource-policy constants and rejects
missing/nonpositive process and memory samples, sampled or Job peaks above
the 16 GiB process limit, sampled availability below 5 GiB, and nonpositive
arm duration. Sampled peaks remain lower bounds; equal endpoint power snapshots
do not establish uninterrupted power stability.

The resulting `captures.json` schema 2 references the exact plan, run
summary and per-arm reference PCM. `tts-edit-listening` re-verifies those
original bytes and the frozen assessment, requires review schema 2 and explicit
`reviewMethod: "independent-blinded-audio-capable-agent"` before deriving
`sourceBoundCaptureVerified` and the source-bound rubric screen outcome.
Historical schema-1 captures remain readable as rubric diagnostics, not
source-bound capture evidence. For the current two-review comparison use
`tts-edit-listening-consensus` with `captures`, `assessment`, `policy` and
exactly two `reviews` (all absolute paths and SHA-256 pins).
Older source-bound plans without the workload declaration may still be replayed
as rubric diagnostics, but a favorable consensus remains
`pending-frozen-workload`. Before collecting either review, run
`tts-edit-review-contexts` with the same `captures`,
`assessment` and `rubric` pins plus the fixed
`firstReviewerEditedFirst` boolean array and confirm
`independentlyFrozenWorkloadVerified`. The result contains a separate
`contextJson` and `contextSha256` for each reviewer and an operator-only file
copy inventory. Save the exact context JSON bytes (not a reserialization);
present each reviewer only their own context, exact rubric and complete
original WAVs copied under the assigned neutral filenames. Verify the
copies against the context's WAV digests. Do not present the operator result,
source paths, capture manifest, unblinding information or other review.
Retain the original replay inputs and exact contexts instead of duplicating
the WAVs in durable evidence.

The independent
schema-2 policy binds `capturesSha256`, `assessmentSha256`, a rubric file pin,
two assigned audio-capable agent reviewers (`listener`, `modelVersion`, `configurationSha256`,
`contextSha256`), a two-element ordered `contexts` pin array and one
`firstReviewerEditedFirst` boolean per frozen pair in capture order.
Native consensus replays both exact neutral contexts; a schema-1
opaque context digest can supply historical screen diagnostics but cannot
produce a context-verified passing verdict. Keep the policy and unblinding key separate from the
reviewers' isolated contexts; only complete exact neutral-identity clips,
text/design context and the anchored rubric enter those contexts.
The second reviewer receives the opposite within-pair order.
Each schema-3 review extends the schema-2 review with
`provenance: {reviewer, policySha256, rubricSha256}` and optional ordered
`abstentions` entries (`position`, `requestSha256`, `wavSha256`, `reason`;
1-based position in the assigned clip order). A byte-identical pair is
reviewed once by each reviewer; it cannot establish a design gain. The native
consensus checks both inventories and assignments, applies the unchanged
rubric thresholds independently, and leaves abstention or material disagreement
pending. It does not authenticate external reviewer independence or actual
audio access, or qualify uninterrupted power, production parity, performance or
promotion. Actual clips and qualified audio-capable assessment agents remain required
under the existing [gate decision protocol](validation.md#mechanical-and-agent-decidable-gates).

For either experiment, omit `-PrintRequestOnly` during the declared workload.
`relativeReconstructionError` measures the residual against the selected weight
difference using the exported F32 factors and their stored scale, accumulated
in F64. A value of one matches the zero-correction error for a nonzero difference.
`subspaceRelativeReconstructionError` measures the unpruned decomposition.

### Recipe C: W8 FFN omission timing, geometry, probe capture, and schema-2/3 replay

```powershell
pwsh -NoLogo -NoProfile -File scripts/weight-editing/Invoke-FfnOmissionPipeline.ps1 `
    -PlanSchemaVersion 2 -FitPrompts @('fit-0', 'fit-1') -DevelopmentPrompts @('dev-0') `
    -HeldoutPrompts @('heldout-0') -Layer 15 -OmittedGroups 0,8,16 -RecoveryRank 16 `
    -SwiftModelCheckPath C:\External\Tools\swift_model_check.exe `
    -FfnProbePath C:\External\Tools\ffn_patch_probe.exe -PrintRequestOnly
```

Before a live schema-2 pipeline, independently review the complete
`ffn-plan` sensitivity request and pin its native `selectionInputSha256`
with `-SensitivityInputSha256`. The separately reviewed
`-CalibrationManifestSha256` and `-FitPlanSha256` bind the selected site and
fitting controls; matching geometry alone cannot substitute for the full
sensitivity evidence pin. The preview produces no actual sensitivity verdict.

### Recipe D: W2/W8 three-arm evaluation harness (`plan`+`score` or native `-UseNativeExecute`)

```powershell
pwsh -NoLogo -NoProfile -File scripts/weight-editing/Invoke-ThreeArmEval.ps1 `
    -ComparisonFamily w2-weight-edit -OrderingMode counterbalanced -BudgetSeconds 300 -PrintRequestOnly

pwsh -NoLogo -NoProfile -File scripts/weight-editing/Invoke-ThreeArmEval.ps1 `
    -UseNativeExecute -ComparisonFamily w8-omitted-ffn -OrderingMode counterbalanced `
    -SwiftModelCheckPath C:\External\Tools\swift_model_check.exe `
    -CompactedFfnPlanPath C:\External\Artifacts\compacted-ffn.json `
    -FfnCompensationPath C:\External\Artifacts\ffn-comp.json -PrintRequestOnly
```

### Recipe E: Verify all PowerShell scripts and language boundaries

```powershell
pwsh -NoLogo -NoProfile -File scripts/weight-editing/Test-WeightEditingScripts.ps1
pwsh -NoLogo -NoProfile -File tools/ci/check_owned_languages.ps1
```

### Recipe F: Runtime steering v2 pipeline (`Capture` -> `Extract` -> `Inspect` -> `Compare`)

See [Residual steering and abliteration](residual-steering.md) for the
`prism.residual_steering.v2` format, writer selectors and qualification rules.
These PowerShell 7.6+ previews use example token IDs. A live writer capture
requires the updated prebuilt Prism checker. Freeze actual rendered tokens,
the checker digest, the model and the role of each example first.

```powershell
$pipeline = './scripts/weight-editing/Invoke-SteeringPipeline.ps1'
& $pipeline -Operation Capture -ModelProfile bonsai-2-5-pq2 -RowWorkers 4 `
    -CaptureSite ffn-down -LayerSelection '24-47' -TokenIds @(1,2,3,4) -PrintRequestOnly
& $pipeline -Operation Extract -CaptureSite ffn-down -PrintRequestOnly
& $pipeline -Operation Compare -TokenIds @(1,2,3,4) `
    -CandidateResidualDirectionPath 'C:\Edits\steering.sb2str02' -PrintRequestOnly
```

For live `Compare`, pin both stdout digests. Add
`-ReferenceResidualDirectionPath` if the reference also loaded a direction.
For opt-in local installation, use `-Operation Activate` with the same
capture evidence, input files and recipe as `Extract`, plus `-DataDirectory`.
Leave out the output paths. Verify the regenerated digest and activation
result. Only use `-ReplaceExisting` to intentionally change a saved selection.

## Mandatory pre-trial checklists

### Split-disjointness checklist

- Hash all `fit`, `development`, and `heldout` prompts/files into canonical
  lowercase 64-hex SHA-256 digests with `New-SplitManifest` / `Test-SplitDisjointness`.
- Never allow a sample ID, content `groupId`, rendered input digest, token
  sequence digest, or shared capture prefix to cross split boundaries.
- Seal `heldout` prompts before fitting; never inspect or tune on held-out
  scores and reuse the same held-out set.

### Execution-budget and prebuilt-tool checklist

- Prebuild `bonsai-tools.exe` offline before starting any owner-device trial
  (`Resolve-BonsaiToolsExe` searches `-BonsaiToolsPath`, `$env:BONSAI_TOOLS_EXE`,
  `target/release/bonsai-tools.exe`, and `target/debug/bonsai-tools.exe`, and
  never invokes `cargo`).
- Track elapsed time with `New-BudgetTracker` (default `300s`, hard ceiling `900s`
  per [owner-device execution budgets](../AGENTS.md#owner-device-execution-budgets)).
- Call `Assert-WithinBudget` with explicit remaining-time reserves before each
  stage; stop immediately on overrun without retrying or resetting clocks.

### Host-power eligibility checklist

- Capture `Get-HostPowerSnapshot` before intake, before/after every comparison arm,
  and after cleanup.
- Keep `acConnected = 'unknown'` explicitly unknown; never infer AC status from a
  later query.
- Run `Test-PowerEligibility` across all captured snapshots; reject any speed
  comparison with `'unknown'` power, AC/battery transitions, or battery-saver flips.
