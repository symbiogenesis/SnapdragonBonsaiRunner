# Bonsai maintenance tools

`bonsai-tools` provides protected credential creation, fixed CPU and server invocation plans,
bounded
completion-process supervision and LoRA qualification scoring. It forbids unsafe code and reuses the
audited Windows boundary crates.

## Single executable builds

Use the [single-executable build](../../docs/development-guide.md#build-a-single-executable)
to assemble the five native tools and notices. The
[package contract](../../docs/chat-packages.md) owns `chat-package`, `chat-bundle`,
verified extraction, installed launch and rollback. Both GUI-subsystem
`bonsai-launcher` and the console build of `bonsai-tools` report the protocol
and their respective `Commands` arrays through `--version`. The portable
package installs the GUI launcher under the name `bin/bonsai-tools.exe`.
Qualification commands such as `gguf` and `release-tool` require the console
build. Use the source-bound maintenance package for that revision and verify
both commands in its advertised inventory before selecting a tokenizer run.

## Packaged use

Use a trusted source-bound Windows ARM64 executable outside Git. `--version`
advertises commands and protocol 5; unsupported protocols reject before work.
JSON commands accept `--json JSON_OBJECT`, `--request ABSOLUTE_JSON_PATH` or
`--request -` for stdin, with identical size/schema checks.

```powershell
$env:BONSAI_TOOLS_PATH = 'C:\BonsaiTools\bonsai-tools.exe'
& $env:BONSAI_TOOLS_PATH credentials --request C:\Evidence\credentials.json
& $env:BONSAI_TOOLS_PATH cpu-check --request C:\Evidence\cpu-check.json
& $env:BONSAI_TOOLS_PATH qualification --json (@{
    operation = 'file-score'; qualificationProfile = 'standard-scale-one'
    evidencePath = 'C:\Evidence\capture.json'; reviewPath = $null
} | ConvertTo-Json -Compress)
```

For source builds and `chat` launch options, use the
[development guide](../../docs/development-guide.md#contributor-source-launch),
[runtime selection](../../docs/development-guide.md#runtime-selection) and
[source-cache contract](../../docs/development-guide.md#source-launch-caches-and-runtime-selection).
`scripts/Start-Chat.ps1` builds or refreshes `bonsai-tools.exe` automatically
when `-ToolPath` and `BONSAI_TOOLS_PATH` are omitted, then forwards supplied
options to `bonsai-tools chat`.

Credential requests contain only `parentDirectory`, an existing absolute external
local directory; results contain protected file paths, never key bytes.
Planning commands never start inference.

`weight-patch` is offline research tooling for source-bound rank-one FFN
corrections. Its `direction` operation estimates a unit direction from fitting
residuals; `fit` solves the soft-constrained L1 objective and checks a dual bound
after F32 export. Held-out answer groups stay outside fitting. Numerical
convergence grants no behavioral qualification or permission to install a patch.
See the [research contract](../../docs/weight-space-programming.md#offline-fitting-and-an-explicit-native-research-path)
for capture identities, basis, bounds and the separate experimental native path.

`steering-extract` is pure-Rust offline tooling for Bonsai-2.5-native
[residual steering](../../docs/residual-steering.md) (`prism.residual_steering.v2`,
`SB2STR02`). Its operations are `plan` (validates split disjointness and layer/rank
bounds without model loading), `extract` (reads `swift_model_check residual-capture`
`SB2CAP01` activations across disjoint target, preserve, and development splits,
computes biprojection, rank `1..=4` Jacobi SVD, AlphaSteer Tikhonov null-space
projection, benign quantile thresholds `tau_{l,j}`, optional CAST detector gates,
and optional Adaptive Withdrawal metadata, then atomically writes and self-verifies
`SB2STR02`), and `inspect` (audits an existing `SB2STR02` artifact's header, layer
mask, direction orthonormality, and SHA-256 without inference). All numerical
steps run in native Rust.

On Windows, `steering-extract` also accepts `operation: "activate-steering"`
with `dataDirectory`, optional `primaryPath` and a nested `extract` object.
Use the extraction fields including `captureEvidence`, omitting `operation`,
`outputPath` and `exportV1Path` inside that object. This command extracts to
temporary storage and selects the verified v2 bundle for the next launch of
the captured PQ2 or PTQ1 base. Omitting the primary selects no adapter.
An existing selection or opt-out survives unless `replaceExisting` is true.
Inspect `activation.activated` in the result. Ordinary `extract` still only
writes the requested files.

`adapter-edit` edits the existing approved adapter's floating-point weights,
retaining all 129 sites, the rank-one B directions, embedding and alpha. A request
supplies `schemaVersion: 1`, `operation: "inspect"` or `"create"`, exact-source
`adapterPath`, a rational `keepNumerator` / `keepDenominator` in `(0,1]` with
denominator at most 1024, and optional in-band/gain filters (`layerMin`/`layerMax`
in `0..64`, `familyScales` across `"ffn_down"`/`"attn_output"`/`"ssm_out"` in
`0.0..=100.0`, and per-layer `layerGains` in `0.0..=100.0`; unfiltered runs retain
`algorithm: "linear-a-magnitude-prune-stable-index-v1"`, while filtered/scaled
runs emit `"linear-a-band-magnitude-edit-v1"` and allow `1/1` when weights
change). Out-of-band/zero-gain linear sites zero their A factors while retaining
all 129 tensor descriptors; active sites retain the largest absolute A coefficients,
rounding the keep count upward, resolving ties by original index, and scaling
nonzero kept entries by `familyScale * layerGain`. Other coefficients become exact
zeros. `inspect` reports `activeLinearSites`, `zeroedLinearSites`, per-site/family
weight-space error and predicted sparse payloads without writing. `create`
requires a new external `outputPath` and atomically publishes a separate GGUF;
it cannot replace or install the approved adapter. Zeroing F32 payloads leaves
the GGUF byte length unchanged. Native sparse execution is separately required
for memory or arithmetic savings. Neither retained weight energy nor a factual
smoke establishes broad quality or an inference-speed improvement.

`weight-edit-eval prepare-daisyrose --output PATH` prepares the
[local PQ2 edit](../../docs/weight-editing-playbook.md#prepare-a-local-daisyrose-edit)
from DR-W1 and verifies the resulting GGUF by replay. Use `--data PATH` to
choose the installed data folder or `--parent PATH` to name another copy
of the locked input. The default recipe keeps the largest quarter of each
A row. For a custom recipe, supply one inline JSON object with `--edit-config`
or `--reallocate-config`. The latter requires pinned sensitivity evidence
and a smaller result. Use `--no-activate` to produce only the file. Windows
activation preserves an earlier choice unless you specify `--replace-existing`.

`lora-diff-audit` runs Gate 1 (`DR1`), spectral-denoising audit/export (`DR-A1`/
`DR-E1`), `DR-W1` algebraic/activation-guided multi-rank editing, `DR-Alt` donor
auditing/PEFT import, and `DR-G2` adapter verification, capture, blinding, and
readiness scoring against `RadixArk/DaisyRose-27B` vs `Qwen/Qwen3.8-27B`,
generic `pinned-huggingface` donors, or `local-directories` fixtures via bounded
HTTP Range streaming. Supply `schemaVersion: 1` and `operation`:
- `"plan"` / `"audit"`: requires `source` (`{"kind":"pinned-daisyrose"}`,
  `{"kind":"pinned-huggingface","candidateRepository":...,"candidateRevision":...,"candidateLicense":...,"baseRepository":...,"baseRevision":...}`,
  or `{"kind":"local-directories","candidateDirectory":...,"baseDirectory":...}`),
  optional `scope` (`layers`, `targetEnvelope` in `"all"`, `"residual-writers"`,
  `"npu-friendly"`, or `"full-linear"`, `includeOutputNorm`, `includeVocab`,
  `includeSvd`, `includeSpectralDenoising`, `exportDtype` `"f16"` or `"f32"`,
  `minSpikeRatio`, `shrinkageMode` in `"gavish-donoho"`, `"unshrunk"`, or
  `"blended"`, `shrinkageBlend` in `0.0..=1.0` required iff `"blended"`,
  `maxRank`, `oversampling`, `powerIterations`), optional `controls`
  (`timeBudgetSeconds` in `10..=900`, `workers`, `httpConcurrency`), and
  optional fresh external `outputPath`. Audits emit both `gate1Screen` (raw
  SVD) and `spectralDenoisingScreen` (Rademacher-null bulk calibration +
  Gavish–Donoho optimal shrinkage + `tailSaturated` check).
- `"export-denoised"`: requires `source`, fresh external `outputPath`, and
  `targetEnvelope` in `"residual-writers"`, `"npu-friendly"` (default), or
  `"full-linear"` (honoring `scope.shrinkageMode` and `scope.shrinkageBlend`),
  atomically exporting above-bulk spikes to a GGUF v3 LoRA with dual
  `adapter.lora.alpha` / `adapter.lora_alpha` plus `bonsai.composition.*`
  provenance (`shrinkage_mode`, `candidate_repo`, `candidate_revision`,
  `candidate_license` for `pinned-huggingface`, `base_repo`, `base_revision`)
  and immediately self-verifying the published bytes.
- `"verify-adapter"`: requires external `adapterPath` and optional `verifyPolicy`
  (`expectedSha256`, `expectedEnvelope`, `requireNpuFriendly`,
  `requireNoGroupedSsm`, `maxAllowedRank`), verifying GGUF v3 structure, dual
  alpha equality, `Swift-Bonsai-2` tensor shapes, finite scalars, Hexagon NPU
  FFN chain preservation, and exclusion of unresolved `ssm_out` targets without
  echoing local filesystem paths in receipts.
- `"merge-adapters"`: merges `2..=64` disjoint layer-chunk multi-rank GGUF LoRA
  files (`inputPaths`) with identical factor dtype and compatible provenance
  into one canonically ordered, alpha-renormalized, verified GGUF at fresh
  external `outputPath` for resumable chunked `DR-E1` extraction.
- `"edit-adapter"`: applies pure-Rust algebraic direct weight edits (`editConfig`:
  `expectedInputSha256`, `diagnosticPromptSha256s`, `targetMaxRank`,
  `perSiteRanks`, `dropModes`, `modeWeights`,
  `pruneKeepNumerator`/`pruneKeepDenominator` with `pruneTarget` in `"a"`,
  `"b"`, `"both"`, `minCoeffAbs`, `globalGain`, `familyScales`,
  `layerMin`/`layerMax`, `depthGainStart`/`depthGainEnd` with `depthGainCurve`
  in `"linear"`, `"cosine"`, or `"power"` + `depthGainExponent`, `layerGains`,
  `siteGains` for exact GGUF writer names,
  `minSiteFrobeniusNorm`/`maxSiteFrobeniusNorm`, `lsLoraReferenceAdapterPath` +
  `lsLoraMinCosine`, `cansNeuronScales`, `orthogonalizeAgainstRankOnePath` +
  `orthogonalizeSide`, `orthogonalizeAgainstAdapterPath` +
  `orthogonalizeAdapterSide`, `alphaEditNullSpaceRidge`, `exportDtype`) to an
  existing multi-rank GGUF (`adapterPath`) and publishes a verified GGUF
  (`bonsai.composition.edit_method = "algebraic-multi-rank-edit-v1"`) at fresh
  `outputPath`. For DR-W1, supply the pinned parent digest and the digests of
  all prompts used to select the edit. Retain the receipt for its input,
  reference and output hashes, edit settings, retained target shapes and
  ranks, configured gains and factor payload bytes. Carry its
  `trainingPromptSha256s` into DR-G2 capture with the other split exclusions.
- `"verify-edit-replay"` verifies a frozen W2 candidate offline. Supply
  `baseModel: "bonsai-2.5-pq2"`, the original DaisyRose GGUF at `adapterPath`,
  the original `editConfig` or `reallocateConfig`, and `editReplay`
  with `candidatePath`, `candidateBytes` and `candidateSha256` from the reviewed
  edit. Omit `source` and `outputPath`. The native tool verifies the original
  against its compiled lock, hashes the replayed canonical serialization,
  verifies the candidate file and emits an `exact-edit-replayed` receipt.
  For algebraic edits, supply any reference paths and preserve the target
  inventory, envelope, alpha and factor dtype. For rank reductions, provide
  the original `sensitivityCapturePin`, `expectedInputSha256`,
  `preserveUnmeasured: true` and `requireSmaller: true`. Replay admits
  measured target deletion, verifies the candidate's resulting envelope and
  records each chosen rank, the capture digest and the fit input digest.
- `"reallocate-ranks"`: performs equal-byte KL-gap and Softmax-Fisher exact
  multiple-choice knapsack variable-rank reallocation (`reallocateConfig`:
  `expectedInputSha256`, `preserveUnmeasured`, `requireSmaller`,
  `maxPayloadBytes`, `minRank`, `maxRank`, `candidateRanks`, `exportDtype`,
  `diagnosticPromptSha256s`, `thinkingOffPenaltyWeight`, `siteSensitivities`)
  on `adapterPath` and publishes a verified GGUF at fresh `outputPath`.
  When `preserveUnmeasured` is true, the parent dtype and alpha stay fixed.
  Unmeasured targets keep their original factors and charge their full payload
  against the budget. Their source ranks must fit the configured rank bounds.
  Measured targets that retain their original ranks also keep their factors.
  Set `requireSmaller: true` with the pinned parent and preserved unmeasured
  sites to require reductions in both factor payload and full GGUF bytes
  before publication.
- `"fold-patch"`: folds or appends `1..=64` rank-one patches (`foldPatchConfig`:
  `mode` in `"append"` or `"fold-svd"`, `expectedInputSha256`,
  `targetMaxRank`, `exportDtype`,
  `diagnosticPromptSha256s`, `patches` entries of `kind: "weight-patch-file"`
  with `patchPath`/optional `patchScale` or `kind: "inline-rank-one"` with
  `target`, `a`, `b`, `scale`) onto optional `adapterPath` and publishes a
  verified GGUF at fresh `outputPath`. Supplying the parent digest requires
  `adapterPath` and preserves the parent dtype, alpha, target inventory and
  factors at every untouched site.
- `"realign-factors"`: performs closed-form Cholesky/Jacobi Tikhonov ridge
  manifold realignment (`realignConfig`: `mode` in `"realign-b"`, `"realign-a"`,
  or `"alternating-ab"` with `alternatingSteps` in `1..=6`, `ridge`,
  `expectedInputSha256`,
  `allowDevelopmentRegression` defaulting to `false` fail-closed, `exportDtype`,
  `timeBudgetMilliseconds`, `diagnosticPromptSha256s`, and `1..=16` `sites`
  with `target` and disjoint fit/development `rows` or `rowsPath`) on
  `adapterPath` and publishes a verified GGUF at fresh `outputPath` unless
  quantized development MSE regresses. Supplying the parent digest requires
  the parent dtype and preserves the factor bytes at untouched sites.
- `"import-peft-lora"`: imports a native PEFT `safetensors` + `adapter_config.json`
  checkpoint (`peftConfig`: `source` `"local-directory"` or
  `"pinned-huggingface"` with `repository`, `revision`, `license`, optional
  `configFilename`/`weightsFilename`, `targetEnvelope` excluding `"all"`,
  `maxRank` in `1..=64`, `exportDtype`, `maxPayloadBytes`, optional
  `orthogonalizeAgainstRankOnePath` / `orthogonalizeAgainstAdapterPath`),
  filtering vision/`mmproj`/`ssm_out`, projecting out reference subspaces,
  compressing over-rank sites via exact thin QR + Jacobi SVD, and publishing a
  verified GGUF at fresh `outputPath`.
- `"generate-test-adapter"`: builds a deterministic offline synthetic multi-rank
  GGUF fixture (`scope.layers`, `scope.targetEnvelope`, `scope.exportDtype`,
  `scope.maxRank`) at fresh external `outputPath` and self-verifies it for
  runtime wiring checks (marked `synthetic-runtime-test-fixture-v1`).
- `"generate-lock"`: verifies an external candidate GGUF (`adapterPath`) and
  `lockSource` provenance (`"huggingface"`, `"github"`, or `"github-release"`
  with `release` tag and `path == filename`, supporting both `66.9 MiB` `r = 16`
  and `133.3 MiB` `r = 32` GitHub Release assets without Hugging Face tokens),
  rejects synthetic fixtures with `defaultEnabled: true`, round-trips through
  `bonsai-cpu-policy`, and writes a candidate DaisyRose lock at fresh external
  `outputPath`. An omitted `baseModel` binds to `bonsai-2.5-pq2`.
  To generate an enabled candidate, supply `promotionReview.scoredEvidencePath`
  from `dr-g2-apply-reviews`, `promotionReview.applyReceiptPath` containing its
  JSON receipt and `promotionReview.applyReceiptSha256` from an independent
  integrity record. Include the current `dr-g2-capture` receipt with
  `promotionReview.capture: {"receiptPath": "...", "receiptSha256": "...",
  "responsesSha256": "...", "helperSha256": "..."}`, using independently
  authenticated receipt, raw response and source-bound helper pins. New
  enablement requires schema-2 independent reviewer provenance, a passing result, verified review
  input pins and a private 32-byte blind salt. The scorer replays the exact
  scored bytes and checks the text-quality verdict against the lock's base,
  adapter digest, rank, target count and configured scale. Bonsai 2.5 evidence
  uses the Orca-free baseline. Capture admission checks the locked Prism server,
  exact capture/candidate identities, budget, teardown, paired settings and
  complete per-arm observations. It does not authenticate the pins or qualify
  performance. Hosting, DR-C1, DR-C2, runtime and package acceptance are separate
  promotion gates.
- `"dr-g2-plan"` / `"dr-g2-score"`: emits the canonical `DR-G2` three-way
  screen contract and template. `screenConfig.baseModel` defaults to
  `"bonsai-2.5-pq2"` and also accepts `"bonsai-2.5-ptq1"`, `"nariq-2.5bpw"`,
  `"nariq-3.0bpw"`, `"nariq-2.0bpw"`, and historical `"swift-pq2"`.
  The default baseline has `orcaAdapterSha256: null` and `orcaScale: 0.0`.
  Archived scored receipts are replay-only and cannot enable a new candidate.
  The planner accepts `includeMultimodalChecks`, `candidateAdapterSha256`,
  `candidateMaxRank`, `candidateTargetCount`, `scaleGrid`, and optional
  `outputPath`. The scorer checks `evidencePath` fail-closed
  across capability gain, Thinking-ON `<= 1.10x` anti-looping, Thinking-OFF
  creative/Orca non-regression, optional `Selective-RL` `multimodalPrompts`
  (`visualGroundingPreserved` / `>= 3.0` floor), split disjointness, and
  zero-scale bit identity. The scoring receipt includes the evidence file's
  SHA-256.
  Set `visionPrimary: true` with `includeMultimodalChecks: true` for a vision
  donor screen. It requires a higher visual median and Thinking-ON overall
  nonregression, alongside the category, reasoning, creative, grounding and
  zero-scale gates. The objective is included in the contract digest.
  The vision plan also emits the schema-3 review policy, including the held-out
  answer fields and grounding rubric for each exact normalized PNG. The
  policy digest binds the instructions, independent anchor packet, image and
  scorer sources. The schema-1 visual numeric receipt is historical replay.
- `"dr-g2-blind-packet"` / `"dr-g2-apply-reviews"`: `dr-g2-blind-packet` reads
  `evidencePath` plus `blindConfig` (`responsesPath`, `blindKeyPath`, optional
  `blindSalt`) and checks the captured digests for both responses and any
  supplied prompt text. It writes a deterministically swapped `armA`/`armB`
  packet at `outputPath` and an integrity-hashed unblinding key at
  `blindKeyPath`. The receipt binds the exact evidence, responses, packet and
  key bytes. To reblind a sealed capture, set `blindConfig.sealedCapture` to an
  object with `evidenceSha256`, `responsesSha256`, `originalPacketPath`,
  `originalPacketSha256`, `originalBlindKeyPath`, and
  `originalBlindKeySha256`. Supply all four lowercase digests from the
  independently retained capture record and a fresh private 32-byte random
  `blindSalt` encoded as lowercase hex. The tool checks the four file digests
  and rejects the original salt before writing a fresh packet and key. The
  receipt includes the two original packet and key digests alongside the new
  ones. For current qualification, apply two independent frozen reviews of
  the prepared active-PQ2 text-only short screen with its exact six scored
  prompts, separate zero-scale control and `[0.0, 1.0]` scale grid. Use
  `applyConfig.inputPins` with independent lowercase `evidenceSha256`,
  `blindKeySha256` and first `reviewSha256`, and `applyConfig.agentReviews`
  with `packetPath` / `packetSha256`, `rubricPath` / `rubricSha256`, and
  `secondReviewPath` / `secondReviewSha256`. The rubric must match the
  [source-bound rubric](src/lora_diff_audit/readiness/short_rubric.json).
  Give independent agents only their blinded packets in opposite arm order
  and the frozen rubric. Each review binds distinct reviewer and context
  provenance, exact answer digests, four reasoned half-point criterion
  decisions per arm, and applicable refusal observations. Freeze both
  reviews before unblinding. The application verifies complete answers,
  exact inventory and content, independent contexts, opposite arm order
  and criterion agreement, producing schema-2 scored evidence without
  changing numerical thresholds. See
  [the active DR-G2 contract](../../docs/daisyrose-composition.md#active-pq2-review-and-replacement-capture).
  The receipt binds the independent review and content pins and exact updated
  evidence. Keep its JSON and authenticated SHA-256 for enabled lock generation.
  Structural checks do not authenticate reviewer identities or prove actual
  independence; qualification remains separate. Archived schema-1 scored
  evidence and its numeric verdict are replay-only.
  For the ZwZ2 vision-primary screen retain the six short text decisions and
  add the three frozen image cases. Use review schema 2 and
  `reviewMethod: "zwz2-image-grounding-v1"`. Each review adds an
  `imageReview` object with `context` (`modality: "image-and-text"`,
  `configurationSha256`, and the plan's `policySha256`), `qualificationSha256`,
  `deliveredContextSha256`,
  and `items` keyed by image prompt ID. Each item has the actual
  `imageSha256` and judgments `armA` and `armB`. Each judgment contains
  `responseSha256`, `decision` (`grounded`, `partial`, `ungrounded`, or
  `abstain`), an exact quoted final-answer `passage`, and an `observation`
  locating its visual evidence. Add `blindConfig.reviewerContextPaths` to
  `dr-g2-blind-packet` with two fresh output paths in primary, secondary
  order. The command emits standalone reviewer contexts for those orders and
  returns their file paths and hashes in `reviewerContexts`. Each file carries
  the exact nine questions, ordered answers and rubrics. Each image case
  contains a PNG data URI in its `content` array. Deliver the assigned file
  to each judge with each `image_url` presented as an actual image attachment.
  Send only the judge's assigned context. Record the exact delivered file hash
  in `imageReview.deliveredContextSha256` and the independent review session
  identity in `independentContextSha256`. Supply both independently pinned
  files as `applyConfig.agentReviews.reviewerContexts` in receipt order.
  Application compares the file bytes with a reconstruction from the blinded
  packet. Scoring rebuilds them from the retained exact answers and frozen
  PNGs and rubrics.
  [Frozen reviewer instructions](../../docs/fixtures/zwz2/grounding-instructions.txt)

  Before candidate review, run both image graders in separate calibration
  contexts on the frozen anchor packet, withholding the PNG for the designated
  modality-loss item. Record schema 1, the same `reviewerId`, `modelId`,
  `modelVersion`, `context`, and `orientation` as the corresponding review,
  a distinct `independentContextSha256`, and `items` with the same typed
  decisions (`imageSha256: null` for missing modality). Repeat the same
  controls in the opposite order in a fresh `counterbalancedContextSha256`
  and freeze its `counterbalancedItems`. Freeze each receipt
  and pass its independently obtained `{path, sha256}` in
  `applyConfig.agentReviews.imageQualifications`, in primary then secondary
  order. Present the second grader with reversed answers in both sessions.
  All twelve anchor decisions per grader must match the frozen labels. These
  controls exercise the cross-region grounding dimension on the supplied
  reference image. Preserve the original inputs, including failed or
  abstained assessments. [Independent control packet](../../docs/fixtures/zwz2/grounding-anchors.json)

  To replay calibration before collecting held-out answers, run
  `bonsai-tools zwz2-screen --request ABSOLUTE_JSON_PATH` with
  `schemaVersion: 1`, `operation: "review-controls"`, and
  `imageQualifications` containing both pinned files in the same order.
  The result identifies the reviewers, configurations, policy and number of
  matching judgments. For the donor comparison, use those same two
  qualifications for both packets. Give each grader a fresh session for each
  packet, for four held-out sessions in total. Replay checks Thinking mode and
  token caps against the prepared prompts in both arms. For identical answers
  to the same prompt, text criterion and refusal decisions must agree across
  packets, as must image scores and grounding decisions. Use compare request
  schema 3 for new decisions. The donor must beat the visual medians for
  DaisyRose and for plain PQ2 in both captures, with at most the corresponding
  count of grounding losses in each comparison. `daisyRoseCapturePq2Control`
  reports the donor's margin against the repeated plain-PQ2 baseline. Schemas
  1 and 2 replay their original decisions.

  Image-answer fields contribute three points in proportion to exact matches.
  An invalid answer schema earns zero field points. Agreed grounded, partial
  and ungrounded decisions add one, one half and zero points respectively.
  Only full grounding sets `visualGroundingPreserved`. A disagreement or
  abstention on held-out grounding leaves the review unresolved. The applied
  schema-3 receipt reports required, matched and missed facts by case and arm.
  Retain the pinned independent reviews and raw capture for replay. Full donor
  acceptance also requires the matched locked-DaisyRose comparison and DR-C1.
- `"dr-g2-capture"`: native Windows capture (`captureConfig`: `serverPath`,
  optional lowercase `serverSha256`, `modelPath`, optional lowercase `modelSha256`,
  `candidateAdapterPath`, optional lowercase `candidateAdapterSha256`,
  `baseModel` defaulting to `bonsai-2.5-pq2`,
  `orcaAdapterPath` for a legacy server with an explicit `baseModel`,
  `selectedScale`, `scaleGrid`, `candidateMaxRank`, `candidateTargetCount`,
  `rowWorkers`, `kvCache`, `contextTokens`, `cpuPrefillTokens`, `placement`,
  `timeBudgetSeconds` in `30..=900`, optional original owner clock triplet
  `ownerStartedTick`, `ownerStartedUtc`, `ownerClockFrequency` with optional
  `workDeadlineTick`, `responsesOutputPath`, optional
  `supplementEvidencePath` / `supplementResponsesPath` to extend a partial
  capture under matching contract/adapter headers without re-running completed
  arms, `trainingPromptSha256s`, optional `trainingPromptInventorySha256` pin,
  `zeroScaleControls`, `thinkingOnPrompts`,
  `thinkingOffPrompts`) that acquires a thread-local
  `bonsai_windows_process::SystemAwakeGuard` (`SetThreadExecutionState`
  `ES_CONTINUOUS | ES_SYSTEM_REQUIRED` restored to `ES_CONTINUOUS` on drop) to
  inhibit idle system sleep (`sleepInhibitionActive: true`), supervises two
  owned `prism-inference-server` Jobs over loopback HTTP, records per-arm
  `GetSystemPowerStatus` snapshots (`armPowerObservations`), detects repetition
  loops, and writes `DrG2Evidence` (`outputPath`) and optional blinded
  responses (`responsesOutputPath`). The native capture deadline starts before
  input intake and server launch (or from the supplied original owner clock,
  charging the larger of monotonic and UTC elapsed time), with up to 30 seconds
  reserved for shutdown and retention. The receipt records `helperIdentity`,
  `modelIdentity`, `serverIdentity` (including whether it matched
  `serverSha256`), `ownerClock` when supplied, power before intake and after
  cleanup, and separate absent and loaded server memory counters. Loaded-server
  lifetime peaks include both adapter scales. Use `serverSha256`,
  `modelSha256`, and `candidateAdapterSha256` from the authenticated runtime and
  artifact locks for a source-bound run.
  The receipt records requested server arguments as strings in
  `serverLaunchSettings`, and the completion cap and thinking mode for each
  returned arm in `promptTimings`. To authenticate the supplied prompt
  exclusion list, pin the SHA-256 of its sorted distinct lowercase digests
  joined by LF with no trailing LF. The verified request pin is recorded as
  `requestTrainingPromptInventorySha256`.
  For a fresh `bonsai-2.5-pq2` image capture, supply `mmprojPath` and
  `multimodalPrompts` together, with `visionPrimary: true` for the donor
  objective. Each image prompt takes `promptId`, `category`, `promptText`,
  lowercase `imageSha256`, and optional `maxCompletionTokens` (default 512).
  For ZwZ2, run `dr-g2-plan` with `screenConfig` set to
  `{"includeMultimodalChecks":true,"visionPrimary":true,"scaleGrid":[0,1]}`.
  Copy the four arrays from the returned `capturePrompts` into each profile's
  `captureConfig`. Set `selectedScale` to 1 and `scaleGrid` to `[0,1]` in both.
  The helper supplies the three embedded held-out PNGs and checks each
  prompt, category and image identity. Each profile runs 20 requests capped
  at 2,800 generated tokens in total. Include both profiles in the workload estimate.
  For other images supply an absolute `imagePath` to a static PNG (at most
  1,280 pixels per edge and 8 MiB). Both arms use those
  exact bytes, Thinking OFF and the locked projector with a 1,024-token image
  cap. Image prompts use the same deadline and per-arm observations as text
  prompts. The receipt records the verified projector and total vision memory
  admission. See the [ZwZ2 donor procedure](../../docs/daisyrose-composition.md#zwz2-vision-donor-screen).

  The single-server `zwz2-screen` discovery request uses schema 1 and emits a
  schema-2 (`single-image`) or schema-3 (`single-image-tiled`) receipt. Its six
  short requests each use one image and a 128-token reply cap within Prism's
  minimum 4,352-token context, recording per-attempt timing telemetry
  (`requestWallMilliseconds`, `wallMilliseconds`, `completionTokens`, and
  `referenceCompletionMilliseconds`). The pre-intake check
  includes 256 MiB of startup slack. The pre-spawn check requires the complete
  child working set, projector and 4 GiB host reserve. Replay also accepts
  earlier schema-1 discovery receipts under their original 8,192-token policy.

  To budget the six requests, run `zwz2-screen` with a model-free request such
  as `{"schemaVersion":1,"operation":"plan-discovery","setupAndControlSeconds":55,"timeBudgetSeconds":720}`.
  The command reads the retained X2 observation and projects 701.22 seconds
  of completion work from the longest of its five completed requests.
  Include model intake, startup, resets, token counts and a margin for longer
  answers in the supplied estimate. The example totals 787 seconds including
  the 30-second cleanup and retention reserve and exceeds the example allowance.
  The receipt identifies the runtime, model, projector, launch settings and
  power conditions. For `single-image-tiled`, six completions at the longest
  observed X2 time of 109,096 ms project to 654.576 seconds before overheads.
  The plan gives the memory thresholds in `requiredAvailablePhysicalBytesBeforeIntake`
  and `requiredAvailablePhysicalBytesBeforeSpawn`. Capture samples available
  memory at both boundaries. A positive `estimateFits` covers time only.

  Use `x2DiscoveryPair.estimateFits` for the twelve requests in `DiscoveryPair`.
  The top-level estimate covers one projector. The pair shares one allowance.
  Each half of its declared estimate must cover six completions, the supplied
  per-arm setup and controls, and the native cleanup reserve. A faster
  `measuredPaceMilliseconds` cannot reduce the live X2 admission threshold.
  With 100 seconds for setup and controls, the tiled projection is 785 seconds
  for one arm and 1,570 seconds for the pair. The pair exceeds the laptop
  limit. Do not split it across clocks.

  X2 checks the profile projection against the declared estimate and the
  remaining allowance even when the release pin changes. Only an exact
  historical match sets `referenceCompletionMilliseconds`. A planning
  fallback sets `projectedCompletionMilliseconds`. Use a separate X1
  estimate. After the first complete request, discovery budgets the
  remaining arms from the longest elapsed request in the current workload,
  including reset and token count. An estimated overrun stops collection with
  the answers already returned and an unresolved overall verdict.

  For paired projector qualification (locked Bonsai Q8_0 vs. Apache-2.0 ZwZ2
  Q8_0), `zwz2-screen` also supports:
  - `plan-projector-capture`: preflight budget/workload projection for paired
    held-out projector capture (`adapterMode: "none" | "daisyrose"`,
    `profile: "single-image-tiled" | "single-image"`). The two memory thresholds
    cover one server at a time, including the pinned adapter and scratch
    reserve in DaisyRose mode. Capture checks the launch threshold for each arm.
  - `capture-projector`: paired Bonsai vs. ZwZ2 held-out capture under matched
    settings, monotonic/UTC owner clock, `SystemAwakeGuard`, and per-arm
    power snapshots (`adapterMode`, `profile`, `responsesOutputPath`,
    `evidenceOutputPath`, `outputPath`). The pair shares one deadline for
    six images and two text controls. The helper checks memory before
    intake and each server launch. Observed request costs carry over to
    the second server.
  - `compare-projector`: supports `mode: "discovery-screen"` (discovery fact,
    wall-time, and working-set deltas), `mode: "heldout-pair"` (paired held-out
    projector comparison from `capture-projector` + U5 reviews), and
    `mode: "heldout-promotion"` (full U5 promotion comparison).
    Discovery screens require the same recorded host and launch profile,
    confirmed teardown and matching AC and battery saver observations across
    both workloads and every request. A missing working-set peak leaves the
    peak and its comparison delta null. Explicitly pinned source-built ZwZ2
    servers remain eligible only for exploratory comparisons.
  - `compare-composition` and `readiness` (`track: "zwz2-projector"`): verify
    DaisyRose + ZwZ2 projector composition preservation and evaluate the 7-gate
    fail-closed readiness checklist (`apache2LicenseAndLock`,
    `prismRuntimeSupport`, `u5GraderCalibration`, `x2DiscoveryBaseline`,
    `heldoutProjectorWin`, `daisyRoseComposition`, and
    `x1AndX2ResourceAcceptance`) before changing `defaultEnabled: false`.
    Supply all [four discovery receipts](../../docs/daisyrose-composition.md#compare-discovery-on-the-pinned-release)
    and two independently reviewed X2 `heldout-pair` requests. Both must
    show strictly higher visual medians with matching text controls.
  - `scripts/weight-editing/Invoke-Zwz2ProjectorScreen.ps1`: external-staging
    qualification wrapper that stages `bonsai-tools.exe`, any source-built
    server (`-SourceBuildTrial` / `-CandidateSourceBuildTrial`), and U5 control
    files under `%TEMP%` outside any `.git` checkout. It defaults to model-free
    `Readiness` and 300 seconds. Live `DiscoveryBonsai`, `DiscoveryZwz2`,
    `DiscoveryPair` and `HeldoutPair` require `-EstimatedTotalSeconds`.
    An extended `-AllowanceSeconds` also requires `-BudgetReason`.
    Never split an oversized comparison across owner-device clocks.
    Use `CompareDiscovery` for existing pinned discoveries, `PrepareReview`
    for blinded packets and `ApplyAndCompare` for each pair of U5 reviews.
    On `-Track zwz2-donor-lora`, readiness replays the
    [pinned PQ2 tokenizer failure](../../docs/evidence/zwz2-pq2-tokenizer.json).
    Projector readiness is independent of the weight donor.

`ffn-plan` screens the packed-payload envelope of an explicit structured FFN
omission plan without reading a model or choosing important sites. Supply
`schemaVersion: 1`, `weightRepresentation` (`PQ2_0` or
`current-repacked-PTQ1_0`) and `sites`: 1–64 unique layers, each with `layer`
0–63, sorted distinct `omittedGroups` 0–16 (at least one group retained), and
`recoveryRank` 0–16 (zero means omit without compensation). For example:

```powershell
bonsai-tools ffn-plan --json '{"schemaVersion":1,"weightRepresentation":"PQ2_0","sites":[{"layer":15,"omittedGroups":[0,8,16],"recoveryRank":16}]}'
```

The result preserves per-site choices and sums checked packed bytes, F32 factor
bytes, their net payload opportunity, removed packed-weight MACs and added F32
factor MACs. Those operation counts have different costs. Its fixed material
screen asks whether net payload reaches 512 MiB before metadata, alignment,
allocator capacity, scratch and other excluded costs. Two groups at all 64
sites fail even before factors; three groups with rank-16 recovery reach a
725 MiB PQ2 or 590 MiB PTQ1 envelope. These figures establish no actual process
RAM, latency, held-out quality, bottleneck selection or viable recovery fit.
The command changes no graph and implements no selective loading; passing this
necessary geometry screen does not satisfy any serving or promotion gate.

The schema-2 sensitivity selector rejects duplicate split digests and duplicate
whole-group/rank options at one physical site. Raw logit comparisons must share
the exact ordered teacher rows; candidates at the same site with the same
omitted groups must share their uncompensated rows. The rank-zero option cannot
change that arm, and an unchanged (empty omission, rank-zero) option must have
zero KL and retain the teacher rows exactly. Raw tuples and asserted KL metrics
are mutually exclusive; summary-only observations remain unauthenticated.
A zero recovery-factor budget permits omission-only options. With
`requireMaterialTarget: true`, the selector minimizes development KL over
combinations that recover at least 512 MiB of net packed-minus-factor payload
and fit the recovery-factor budget. The W8 pipeline selects this mode with
`-Require512MiBEnvelope` for schema 2. An infeasible combination or an exact
search exceeding its work or storage bound returns an error. Baselines report
their net bytes and a null KL improvement when they miss the required floor.
The selector's
`selectionInputSha256` binds the complete canonical JSON request, including the
sealed held-out inventory and unselected options, under the
`bonsai-ffn-sensitivity-input-v1` domain. The separate
`frozenSelectionSha256` (`bonsai-ffn-frozen-selection-v2` domain) hashes the
representation, budget, required floor when active, fit/development digest sets and selected
layer/target/group/rank geometry in physical layer order. Equal-cost/equal-loss
options have a deterministic rank/group order. Reordering request arrays or
changing the held-out inventory can change the complete input pin without
changing the selected-geometry digest. Neither digest proves independent
evidence or authorizes a candidate.

`ffn-surrogate` fits an offline low-rank replacement of a whole FFN branch for
W8, or a recovery adapter for structured FFN omission. Unlike an FFN-down LoRA,
`y = B*(A^T*x)` consumes the original normalized
5,120-wide FFN input and predicts the complete 5,120-wide branch delta, including
the teacher's frozen adapter contribution. A future schema-1 replacement must omit that
site's original gate/up/down and adapter work; applying the skipped adapter again
would double-count it. Whole-FFN replacement has no runtime consumer. Structured
compensation has a separate source-only Prism replay path described below;
neither artifact is accepted by the released application.

Supply `schemaVersion: 1`, `source`, `site`, `rows`, optional `controls` and an
optional new external `outputPath`. `source` binds `modelSha256`, `runtimeSha256`,
`runtimeSourceCommit`, nullable `adapterSha256`, exact hex `adapterScaleBits`,
`weightRepresentation` (`PQ2_0` or `current-repacked-PTQ1_0`), `executionProfile`
(`experimental-ffn-cpu-scalar-unfused-v1`) and `graphIdentity`. `site` names `layer`
0–63, `inputBasis: "original-ffn-normalized-input"`,
`targetBasis: "complete-ffn-branch-delta"`, and `inputWidth`/`outputWidth` 5120.
Existing post-gating FFN-down probe rows cannot substitute for these inputs.

Each row supplies `sampleId`, content `groupId`, `tokenIndex`, `split` (`fit` or
`development`), and finite F32 `input`/`target` vectors. At most 64 total rows are
accepted, including at least two fit rows and one development row. Samples and
content groups cannot cross splits; final held-out answer data is not accepted.
Controls are `rank` 1–16 (default 8, no greater than fit row count), positive
`ridge` 1e-8–1e6 (default 0.001), and `timeBudgetMilliseconds` 1–30000 (default
5000). This deadline starts at typed admission, covers validation, numerical
fitting, diagnostics and export preparation, and is checked immediately before
publication. It is not a hard end-to-end cutoff: synchronous file write, sync,
link and cleanup operations cannot be preempted by this function. Run the command
under native owned-process supervision that enforces the original aggregate
deadline across CLI intake, publication, CLI output and cleanup; retain cleanup
time within the original owner-device allowance. Candidate hashing completes
before publication.

The W8 pipeline selects `controls.method: "reduced-rank-ridge-v1"` by default.
It minimizes squared fit error plus ridge times the squared Frobenius norm
of the coefficient matrix under the requested rank bound. Two eigensystems
of at most 64 rows recover the factors. Each retains positive modes above
its largest eigenvalue times the matrix order times binary64 epsilon.
Use `-FitMethod pivoted-ridge-v1` to replay an older plan. Native requests
without a method retain the original pivoted target basis and dual Cholesky
solve. The fit-plan digest binds the choice. Both methods use fit rows only
and can reduce effective rank. The fitter exports rank-major F32 factors, hashes the candidate bytes,
and recomputes fit/development reconstruction errors from those exported factors.
The 300-million-cell work cap and numerical deadline reject exhaustion before
publication. Emitted `limits.timeBudgetScope` records this checkpoint boundary;
it does not replace the required aggregate supervisor deadline.
Factor bytes and multiply-accumulate counts are accounting estimates: they
establish neither actual process RAM nor latency nor complete-answer quality.
Final held-out answers, source-authenticated capture, runtime state/rollback,
real weight omission and the original/cheap/compensated comparison remain separate
acceptance requirements under the [research contract](../../docs/weight-space-programming.md).

For structured omission, supply `schemaVersion: 2` with the same `source` and
controls. The site instead uses `targetBasis: "teacher-minus-retained-ffn-branch"`.
Add `studentExecution` with the distinct
`executionProfile: "experimental-ffn-group-omission-cpu-scalar-unfused-v1"`,
`graphIdentity` and `prefixPolicySha256`, plus the producer's `captureSha256`.
`omission` requires `groupWidth: 1024`, `originalHiddenWidth: 17408`, sorted
distinct `omittedGroups` in 0–16 with at least one group retained,
`transform: "independent-contiguous-1024-signed-hadamard-v1"`, and
`retainedAdapterPolicy: "zero-omitted-original-hidden-before-standard-adapter"`.
Its `signIdentity` contains `fullSignsSha256` for the complete metadata sign
array in canonical I32-le order, `downSignOffset: 11264` and
`downSignCount: 17408`.

Each row replaces `target` with `teacherTarget`, `retainedBranch` and
`originalPrefixTeacherTarget`, all width 5120. The full and retained branches
must share the supplied normalized student `input`; `sharedInputSha256` is
verified against its F32-le bytes. `studentPrefixSha256` and
`originalPrefixSha256` identify their separate replay histories. Samples,
content groups, identical inputs and prefix identities cannot cross the
fit/development boundary. Select capture tokens after any shared prompt prefix;
otherwise duplicate inputs can correctly reject the packet. Identities bind
declarations; the offline fitter
cannot authenticate the runtime, branches, signs or content independence.

The fitter uses F64 subtraction of the supplied F32 teacher/retained values.
It evaluates exported F32 factors twice: algebraically with F64 reductions and
with the source-only replay consumer's exact F32 application. The latter starts
from the retained branch, computes each rank's dot product in input order with
separately rounded F32 products/additions, and adds `dot * b[k][j]` into that
branch in rank order, also with separate F32 products/additions. It uses no FMA,
rank-sum-first reduction or extra adapter application. The artifact binds this
as `factorApplicationArithmetic: "rank-major-source-order-f32-dot-add-v1"`.
Older artifacts without that marker cannot enter compensated replay.

`diagnostics` preserves the F64 analysis; `sourceOrderF32Diagnostics` evaluates
the final rounded branch against the teacher using F64 error reductions. Both
use complete teacher-branch energy and report uncompensated error and
original-prefix drift separately. `exportedFactorF64DevelopmentScreen` and
`sourceOrderF32DevelopmentScreen` retain each decision; the combined
`developmentScreen` requires both to pass. Nonfinite F32 dots or intermediate
branch outputs reject before publication, even when F64 analysis is finite.
Schema 2 withholds publication and returns `status: "development-rejected"`
if either screen finds zero split teacher energy, development relative squared error
exceeds 0.1, its gap above fit exceeds 0.05, or compensation worsens development
error versus the retained branch. A passing algebraic screen leaves behavior,
prefix-drift recovery, performance and process RAM unqualified. Resource
estimates distinguish PQ2 34-byte and PTQ1 28-byte blocks; all-64-site figures
are geometry only. Existing schema-1 behavior remains available.

Prism's source-only `ffn_probe` collector accepts
`captureKind: "ffn-group-omission"` and `omittedGroups` in its version-1 request
and emits schema 2 directly. It replays the original graph, resets the same
model, then replays the group-omitted graph using the same fixed token IDs.
Both passes share its original deadline and 256-token total cap. The capture
loads every weight and executes the complete teacher FFN, then propagates the
retained branch. It applies no recovery factors and establishes no savings.
Retain its exact request and source-bound build identity for independent replay;
`captureSha256` is the producer's domain-framed packet digest before insertion
of that field, not the capture file's SHA-256. Runtime publication, multiple
edited sites and free-generation acceptance remain pending.
The fitter admits the producer's `Bonsai-2.5-PQ2_0` and `Bonsai-2.5-PTQ1_0`
labels against the same variant's locked model SHA-256. The fitted source
preserves the producer's label for exact-source replay, and geometry charges
the packed block width of that variant. The existing legacy labels remain
available for historical and synthetic fitting inputs.
The separate compensated replay uses the same `captureKind` and `omittedGroups`
plus `patchPath` pointing to a frozen schema-2 artifact. It takes factors at this same
site and propagates the corrected branch before residual addition; it binds
factor arithmetic, exact source/adapter/scale, group/sign identities and fresh
checkpoint identity. It emits schema 3 with
`kind: "experimental-structured-ffn-compensated-replay-v1"`, a distinct
`experimental-ffn-group-compensation-cpu-scalar-unfused-v1` execution profile,
the recovery artifact digest and separate `compensatedBranch` observations.
Its replay packet cannot enter the uncorrected fitter. Replay stays limited to
one site and fixed supplied token IDs; it cannot establish autoregressive
quality or the drift caused by earlier omitted sites.
It still loads every weight and evaluates the full teacher branch. This gives
no selective-loading, serving, speed, memory or answer-quality result.
`runtimeImplemented: false` on fitted artifacts/results refers to released
serving and selective loading, as made explicit by `runtimeImplementedScope`.

`native-link-verify` binds retained native link inputs, real ARM64 PE import tables
and an exact flat package to a separately reviewed schema-3 compiler-source
closure. It runs no linker or inspected image. Supply `--request PATH` containing
`{"manifest":{"path":"ABSOLUTE_PATH","bytes":N,"sha256":"REVIEWED_SHA256"}}`.
The source verifier must have run independently; digest binding of its reviewed
receipt is not a fresh source-verification result. See the
[link/package capture contract](#selected-native-link-and-package-capture).

`native-reference` owns the model-free reference readers and comparison/replay
policy. `operation: "native-compare"` takes absolute `native` and `rust` capture
directories, `backend: "auto"|"scalar"|"neon"`, `rowWorkers: 1|4` and
`adapterCondition: "standard"|"loaded-zero"|"no-adapter"`. `row-compare` takes
`serial` and `parallel` directories. `daisyrose-compare` replays the fixed-step
active PQ2 DaisyRose CPU control. `daisyrose-compare-backends` compares the
scalar and NEON logits from paired authenticated DaisyRose captures.
`daisyrose-writer-basis` (`modelPath`,
`adapterPath`, optional `donorProvenance`) checks locked GGUF headers,
`prism.hadamard.*` transforms, `bonsai.composition.*` lineage, fixed-probe basis
orthogonality across all five NPU-friendly families, and optional donor/base
safetensors index SHA-256 and BF16 shard-header shapes without inference. All
accept a fresh `output` path;
omitted output returns the complete receipt on stdout. They preserve fixed input
tokens, complete-state inventory, finite-value checks, original tolerances and
explicit no-promotion results. Owner qualification calls this command under its
existing remaining deadline and process containment.

`public-reference` takes `repository`, `dataDirectory`, `evidenceDirectory` and
the prebuilt numerical `toolPath`; hosted-only admission and the original
forty-minute aggregate deadline apply. `public-replay` takes `repository`,
`evidenceDirectory`, `adapter`, `direction`, `expectedSourceRevision`,
`expectedRunId` and `expectedRunAttempt`, and independently checks scalar A/B
metrics and exact historical or native source inventories without executing
archived code. `retained-audit` takes `repository`, `comparator` and a fresh
`outputDirectory` for the one fixed historical artifact. It authenticates the
original producer and ZIP bytes before replay. See the
[reference guide](../native-reference/README.md) for source selections, focused
controls and the public arithmetic contract. No command here runs model inference.

`acceptance-driver` uses the `acceptance` operation for
`bonsai25-pq2-no-adapter-row4`, `bonsai25-pq2-daisyrose-row4` and
`bonsai25-ptq1-no-adapter-row4`. It requires the original
pre-bootstrap job clocks and prebuilt source-bound helpers in the main-only
Windows ARM64 lane. Use the original revision to inspect legacy Swift case
receipts. Foundation's opt-in owner handoff defaults to standalone PQ2 and
admits explicit PTQ1 recovery through its profile choice. It verifies the
exact same-run package and invokes the prebuilt driver on the assigned
self-hosted runner. [Owner handoff](../../docs/daily-use-review.md#source-and-acceptance-handoff)
Profile and case admission, package retention,
fractional bridge charging, absolute hard/work deadlines, child-only credential
removal, complete Job ownership and fixed startup-marker scoring stay in Rust.
The independent thirty-second postprocessing and ten-second cleanup reserves
remain inside the original allowance. The acceptance package's five exact files
and receipt are rechecked and held through the selected test and teardown.
Hosted preparation uses `hosted-artifact`, `hosted-inventory` and
`hosted-package` for the unique Cargo test artifact, exact inventory of twelve
model-free cases and three ignored model cases, and five-file source/run receipt. The complete
required inventory is admitted before the first selected fixture executes.
[PTQ1 service and PQ2 recovery](../../docs/validation.md#explicit-ptq1-service-and-pq2-recovery)

Focused source-only controls are
`cargo test --offline -p bonsai-tools --lib acceptance_driver::`. These include
inert native process ownership, child-only credential removal and original
deadline expiry. They execute no model and establish no device qualification.

`sandbox-qualification` moves the six existing capability/process controls into a
native `prepare` / `qualify` handoff. Hosted preparation selects the exact Cargo
artifacts, packages five ARM64 executables, and publishes a schema-1 source/run
and digest receipt. Qualification builds nothing: it holds the complete package,
admits every required case before execution, supervises the complete child tree,
and requires one exact positive libtest summary per selected case. The original
300-second job clock includes download, intake, inventories, separate per-case
power observations, cleanup and evidence; inherited owner clocks can only shorten
it. The fixed conservative estimate is 240 seconds total: 180 seconds across
the six case estimates and sixty for intake, inventories, power, cleanup and
evidence. Each case's estimate covers its fixed native wait controls; the sum of
the remaining estimates must fit before starting another arm. The workflow's hosted
preparation/execution caps sum to the original thirty minutes; owner execution
keeps five minutes. Execution reports use schema 2 and explicitly retain unknown
pre-bootstrap power. Historical schema-1 reports retain their original meaning.
Focused source controls use
`cargo test --offline -p bonsai-tools --lib sandbox_qualification::tests::`;
`cargo check --offline -p bonsai-windows-process --features test-probe --test ownership`
checks the staged-probe adapter without running the ignored sandbox workload.
These controls establish neither actual-device nor hosted workflow qualification.

Native requests and workflow dispatch also admit the separate, explicitly selected
`log-capture-v1` workload. Its three controls cover stdout flood, stderr flood and
normal-exit tail draining/file release. The default `authority-v1` remains the original six
controls; neither workload appends cases from the other. Both native `prepare`
and `qualify` requests carry `workload`, and the source/run/digest-bound package
receipt must match that selection and its exact case inventory. Legacy packages
without a workload identity can authorize only the original authority controls.
The capture workload's conservative estimate is 150 seconds: thirty per control
plus sixty for intake, inventories, power, cleanup and evidence. Its original
300-second ceiling and inherited shorter clocks remain unchanged. Selecting it
does not authorize repeating or continuing an earlier trial. It provides no
scratch/PSEC-private-temp quota, broker-only transport, actual-model or performance
verdict. Source admission controls are
`sandbox_log_workload_cannot_expand_or_substitute_original_authority_controls`
and `sandbox_log_admission_keeps_three_controls_inside_the_original_deadline`.

`pe-closure` audits ARM64 PE files without loading them. Supply `bundleDirectory`
and `systemDirectory`; omitted/null `aliases` reads `apisetschema.dll`. It follows
candidate normal/delay imports and recursive system normal imports, rejects GUI
dependencies and records optional system delays without following them. The
schema-1 report binds bounded file digests/import edges and declares unresolved
forwarded-export scope. Native supervision has a 120-second hard cutoff; success
retains `imports.json`, while failures retain useful diagnostics.

For archived publisher startup receipts, use the producing revision's tools
and exact [candidate inputs](../../docs/runtime-candidates/README.md).

## Bonsai 2.5 calibration manifest

`bonsai-tools calibration-manifest` prepares one model-free W8 capture plan.
Both operations accept at most 1 MiB of unambiguous JSON.

Run `operation: "identify"` with the renderer's exact `renderedInput`
(1 to 65,536 UTF-8 bytes) and ordered `tokenIds` (1 to 16,384 IDs in
`0..248320`). The receipt contains `renderedInputSha256`,
`tokenIdsSha256`, `tokenCount`, and `containsUnicode`, with no input text
or token IDs. The digests use the respective ASCII domain strings
`bonsai-calibration-rendered-utf8-v1` and
`bonsai-calibration-token-ids-u32-le-v1`, a zero byte, and the exact UTF-8
or concatenated unsigned 32-bit little-endian payload. Hold the reviewer
packet in independent custody and transfer its bound identities; use
protected request files or stdin for private material.

Run `operation: "plan"` with these fields. Supply source, cases, capture and
sequences as named JSON records.

| Field | Schema 1 contents |
| --- | --- |
| `source` | `modelSha256` from the locked Bonsai 2.5 PQ2 variant, `runtimeSha256` for the exact probe, `runtimeSourceCommit`, `templateSha256`, `tokenizerMetadataSha256`, `adapterSha256` null, `adapterScaleBits` set to `00000000`, `graphIdentity`, and `executionProfile` set to `experimental-ffn-cpu-scalar-unfused-v1` |
| `heldOutPacketSha256` | Digest of the separately sealed reviewer packet containing the untouched input, reference and rubric bytes |
| `cases` | Up to 96 entries with the four identity values above, `sampleId`, `groupId`, `split` (`fit`, `development`, `held-out`), `category` (`dialogue`, `creative-prose`, `instructions`), `historyTurns` (0 to 16), effective `enableThinking` and `reasoningEffort` (null, `low`, `medium`, `xhigh`) |
| `capture` | `layer` (0 to 63), 1–16 sorted, distinct `omittedGroups` (0 to 16), and 1–16 `sequences` containing `sampleId`, `groupId`, `split`, `tokenIds`, and sorted zero-based `captureTokenIndices` in Prism's request shape |

Plan schema 2 adds a required `source.weightRepresentation` of
`Bonsai-2.5-PQ2_0` or `Bonsai-2.5-PTQ1_0`. The model digest must match
that variant in the lock. For a standard-adapter teacher, supply its exact
SHA-256 and eight lowercase hexadecimal F32 scale bits in the range 0–2.
Adapter-free capture uses a null digest and positive-zero scale bits.

Every split covers all three categories, Unicode and both zero and nonzero
history lengths. The plan requires unique sample IDs and one split/category
owner per group. Identical rendered input or token identities across splits
and shared captured token prefixes across fit/development are rejected.
Selected sequences bind the manifest's exact token count and digest, contain
only fit/development inputs, and charge both passes against 256 total token
evaluations. At most 64 rows may be retained, with at least two fit and one
development row. The manifest digest binds the typed plan including the supplied
case and capture order. The receipt includes site and work totals. Its output
contains neither the review packet nor any selected token sequence.

The exact executable, renderer, tokenizer and graph declarations require
independent review. The command computes byte identities and enforces the
offline admission rules. Semantic overlap, Unicode content beyond template
scaffolding, source-bound producer proof, and actual capture retain their
separate review and qualification gates.

The W8 wrapper uses five schema-1 handoff operations, each bound to the
reviewed plan by `manifestPath` and its independently pinned
`manifestSha256`. Prepare the typed manifest identity with `plan`, then
prepare the fit identity before any live capture or fitting. Live wrapper
invocations require the reviewed `-CalibrationManifestSha256` and
`-FitPlanSha256`; they cannot self-pin a newly supplied manifest or controls.

- `plan-fit` accepts `selectedSites`, `planRepresentation` and explicit
  `controls` (rank, ridge and timeBudgetMilliseconds). It returns a path-free
  `fitPlanSha256` binding the manifest identity, selected physical geometry
  and exact fitting controls. This is an identity-only preparation step,
  not an approval. Retain that independently reviewed digest for each
  subsequent handoff.
- `check-probe` matches the selected FFN layer, groups, rank and representation
  to the planned probe request and its complete fit/development sequences,
  requiring the same `fitPlanSha256` and controls.
- `supervise-probe` (Windows) wraps the same `check-probe` record under
  `check`, plus the source-bound executable, a new arm evidence directory,
  optional frozen recovery-artifact digest for replay, fixed memory limits,
  availability/reserve and arm timeout, original monotonic deadline and
  calling process identity. It retains verified executable, request and
  adapter/recovery handles through owned Job completion; the pinned Prism
  representation loader verifies the full model. It refuses to start an arm
  that cannot fit the original clock and cleanup reserve, uses separate
  per-arm power endpoints, verifies the produced capture against the manifest,
  and records failure or completed source capture without claiming quality
  or performance. The wrapper requires a source-bound prebuilt
  `-BonsaiToolsPath` and `-BonsaiToolsSha256`, an empty
  `-ProbeEvidenceDirectory` (and separate `-ReplayEvidenceDirectory` if
  replay is selected), `-ProbeMemoryLimitBytes`,
  `-ProbeRequiredAvailableBytes`, `-ProbePhysicalReserveBytes`, fixed
  `-ProbeTimeoutSeconds` and a new `-SummaryOutputPath`. The optional
  `-SwiftModelCheckPath` timing invocation is preview-only in this wrapper:
  execute attribution separately with native completion and the reviewed
  workload before selecting and pinning the site. No unmanaged model
  process is launched.
- `fit-capture` reads up to 32 MiB from `capturePath`. Pin all capture
  bytes with the independently retained `captureFileSha256` (for a new
  capture, the digest in the probe receipt). Pass separately selected
  `controls`, `selectedSites`, `planRepresentation` and optional
  `outputPath`. Capture files cannot select their own controls or output
  destination, including stored captures supplied through the wrapper's
  `-SurrogateRequestPath` and `-SurrogateCaptureSha256` parameters.
  Fitting checks the selected site, rank and representation, teacher and
  adapter identity, exact row order, student policy digest and each
  graph-specific token prefix against the manifest before fitting the same
  bytes. It recomputes the pinned fit-plan identity. The receipt records the
  actual capture-file, fit-plan and manifest digests.
- `check-replay` takes the schema-3 capture file and digest, plus the published
  `recoveryArtifactPath` and `recoveryArtifactSha256`. Also retain and pin the
  original capture under `uncompensatedCapturePath` and
  `uncompensatedCaptureFileSha256`, and provide the same selected sites,
  representation and `fitPlanSha256`. Replay uses the artifact's controls to
  recompute the fit-plan and typed fitting-input identity on the original
  capture bytes. It verifies that every unchanged original-prefix teacher
  branch matches bitwise across captures and that identical input vectors do
  not cross fit and development splits even across captures. It recomputes every
  compensated row with the frozen factors and compares all F32 output bits.
  The uncompensated artifact and compensated capture must each bind the
  reviewed sequence inventory and their respective graph/recovery policy.
  Independent replay diagnostics validate both full-teacher and
  original-prefix vectors and apply the same fixed development screen to
  the actual compensated F32 rows. A bitwise-correct but losing replay
  returns `replay-development-rejected` with its diagnostics and no compacted
  plan export. The verdict covers the supplied fixed-token capture at its single
  site, not end-to-end quality or changed-prefix recovery qualification.
  Supply `compactedPlanOutputPath` (wrapper `-CompactedPlanOutputPath`) to
  publish a Prism schema-1 plan for that layer, its verified whole omitted
  groups and the effective recovery rank. Pass the exported plan and byte-identical
  recovery artifact to `--compacted-ffn-plan` and `--ffn-compensation` or
  to the corresponding `weight-edit-eval execute` paths. The receipt binds
  both SHA-256 values. Export leaves all other layers in their original profile.

### Compose FFN recovery across layers

Use `bonsai-tools calibration-manifest` with `operation: "compose-recovery"`
in the offline integration lane. This consumes previously captured files.
It never starts a model or runs an additional calibration workload.

1. Freeze a schema-1 `ffn-plan` input with sites in ascending physical layer
   order and the effective ranks of the exported factors. Use zero for a
   site that only omits groups. Pin this file's SHA-256 independently.
2. Prepare a schema-1 composition request containing `compactedPlanPath`,
   `compactedPlanSha256`, a new `outputPath` and `replays`. For every
   positive rank, in order, include the complete schema-1 `check-replay`
   request in that array. Omit `compactedPlanOutputPath`, `ownerDeadlineTick`
   and `tickFrequency` from the nested offline requests. Each replay retains
   its own reviewed manifest, fitting plan, geometry, control and byte pins.
   Use one common source and identical ordered cases, splits, held-out
   packet, token sequences and capture indices across layers. All fits must
   select the same physical layers and omitted groups, including omission-only
   layers. A lower effective recovery rank must match the exported factors.
3. The tool replays each pair of captures, requires every development
   screen to pass, rechecks the exact compacted plan and publishes a new
   schema-3 set only on success. The set embeds 2–64 original schema-2
   artifacts with SHA-256 pins for the artifact and its compact native replay
   receipt. Each artifact is limited to 8 MiB and the set to 256 MiB.
   Retain the composition receipt with the independent replay inputs.
4. Pass the pinned plan and resulting file to `adapter-stack plan` through
   `compactedFfnPath` and `ffnCompensationPath`. The planner checks the
   complete ranked inventory and sums actual factor payload. Prism 0.1.55+
   is required for a packaged multi-site launch. In the W8 comparison,
   use the identical plan for omitted and compensated arms, adding the set
   only to the compensated arm. Leave both options off for the original arm.

Changing a rank-zero layer also invalidates the set. No independent-site
replay proves that earlier edits preserve later hidden inputs. Require
composed changed-prefix and full-answer controls before promotion.

### Activate a replayed FFN edit locally

On Windows, pass a schema-1 request to
`bonsai-tools calibration-manifest --request C:\Edits\activate.json`.
Set `operation` to `activate-recovery`, `dataDirectory` to an existing
absolute chat data folder and `replay` to the complete offline
`check-replay` request above. Omit `ownerDeadlineTick`, `tickFrequency`
and `compactedPlanOutputPath`. For Prism 0.1.55 or newer you can instead
use the complete `compose-recovery` request without `outputPath`.
Supply `primaryPath` only for the exact primary adapter calibrated at 1.0.
The adapter-free profile uses zero.

This operation replays the pinned captures offline. On a passing development
screen it generates the one-site plan or multi-site recovery set, verifies
both output identities through the stack planner and installs the pair for
the next chat launch. The temporary output is removed. The receipt keeps
the replay diagnostics separate from `activation.activated`. A prior selection
or opt-out returns `selection-exists`. Use `replaceExisting: true` to replace
that entire local stack explicitly. A losing single-site screen returns
`replay-development-rejected` and preserves the selection.
Use [local rollback](../../docs/chat-packages.md#local-weight-edits) to
restore ordinary discovery. Activation leaves the packaged model and runtime
unchanged and confers no quality, memory or performance verdict.

For an adapter-free omission-only selection, run `ffn-plan` on the reviewed
schema-2 sensitivity request first. Freeze both `selectionInputSha256` and
`frozenSelectionSha256` from that receipt. To install the selected profile,
pass a schema-1 request to the same `calibration-manifest` command with
`operation` set to `activate-omission`, the two pins, `dataDirectory` and
`sensitivityPath` pointing to the original sensitivity request (up to 16 MiB).
The tool reruns selection, checks both identities and installs only the
physical omissions in a minimal schema-1 plan. Empty selections and any
positive recovery rank are rejected. The same `replaceExisting` rules apply.

## Bonsai 2.5 teacher-forced comparison

`bonsai-tools teacher-forced-compare` compares retained full-vocabulary
`swift_model_check forward` snapshots on one common sequence. It accepts up
to 1 MiB of unambiguous JSON. Use a protected request file or stdin when token
IDs are private. Run captures through their owning CI and retain authenticated
producer and stdout identities. This command reviews the resulting files offline.

| Field | Schema 1 contents |
| --- | --- |
| `sampleId`, `category` | Stable case ID of 1–128 ASCII letters, digits, `.`, `_` or `-`, and `dialogue`, `creative-prose` or `instructions` |
| `renderedInputSha256`, `tokenizerMetadataSha256`, `templateSha256` | Independently reviewed render, tokenizer and template identities. Use `calibration-manifest identify` for the render digest |
| `tokenIds` | The same fixed 2–16 Bonsai 2.5 token IDs fed to both arms, in exact order |
| `reference`, `candidate` | Each is an object with `variant` (`pq2` or `ptq1`), `directory`, independently retained `stdoutSha256`, `checkerSha256` and `prismSourceCommit` |

Each ordinary absolute directory supplies `stdout.txt` and one
`logits-<position>.f32le` file per token. The stdout must contain one locked
weights record, optionally one multi-rank adapter record, and every ordered
forward step. Each step binds the input ID, graph, CPU controls and the exact
993,280 bytes of little-endian F32 logits for all 248,320 vocabulary entries.
The comparator checks file lengths and SHA-256, validates the reported greedy
ID against the first finite maximum, and computes forward KL
`KL(reference || candidate)` in F64 and top-1 agreement at each position.
The receipt retains positional metrics, maximum KL and full token denominator,
along with digests and profile identities. It omits paths, raw logits and
input token IDs. The selected replay inputs are the request, exact stdout and
logit rows, plus the independent build and capture receipts.

Bind each checker digest and source revision to its producing build and capture.
The replay checks the declared identities and measured bytes. Use a separate
control for changed-prefix comparisons.

### Free-running greedy divergence

`bonsai-tools greedy-trajectory-compare` uses the same request fields and adds
`greedySteps` from 1 to 16. Here `tokenIds` supplies the entire common prompt,
with at least one token and up to `8192 - greedySteps` tokens. Give that same
JSON token array to both pinned Prism `swift_model_check trajectory` arms.
Each arm retains its exact stdout and one full-vocabulary snapshot at the
last prompt token and each generated position. The checker runs a fixed number
of steps, includes special token IDs and keeps the final next-token preview.

The producer charges logits and the complete logical state it writes at every
snapshot. At a committed length of `t` tokens, the snapshot costs
`993,280 + 156,893,184 + 131,072 * t` bytes. These terms cover F32 logits,
convolution and recurrent state, and K/V exported as F32. Sum every prefix
and generated snapshot when selecting a schedule within the 8 GiB per-arm
producer limit. The comparator checks each running total and both final totals
and reports `snapshotPayloadBytesPerArm`. Independent logit replay consumes
the request, authenticated stdout, producer identities and logit rows. Keep
state files only for a selected state-comparison consumer.

The replay verifies both prompt declarations, each arm's independent greedy
feedback and every logit row. `firstDivergentGeneratedIndex` is zero-based and
omits the final preview. Each position retains the two snapshot hashes. KL is
computed through the first divergent choice, while both rows still have the
same input history. Later positions have null KL even if their top tokens
agree again. The receipt hashes each generated sequence and omits token IDs.
Reasoning-inclusive sampling, finish reasons, complete answers and actual
device acceptance remain separate gates.

## Command boundary

### Selected native link and package capture

Run `bonsai-ci native-closure-verify` against the independently digest-bound
original schema-3 [source manifest](../ci/README.md#selected-compiler-source-closure)
first. Independently review that result and retain its exact JSON receipt. Then
run the source-bound maintenance executable:

```powershell
& $reviewedTools native-link-verify --request C:\Evidence\reviewed-link-request.json
```

The request contains only `manifest`, with absolute `path`, nonzero `bytes` and
lowercase `sha256`. That independently reviewed file has the strict schema below.
Every `Identity` uses the same three fields; unknown fields reject.

| Manifest field | Required original retained value |
| --- | --- |
| `schemaVersion`, `kind` | `1` (historical link/package scope), `2` (also inspect COFF runtime symbols), `3` (also inspect PE imported symbols), `4` (also resolve original import/export routes) or `5` (also traverse retained dependency imports), `selected-lld-arm64-link-package`. |
| `sourceManifest`, `sourceReceipt` | Identities of the original schema-3 source manifest and separately reviewed source-verifier JSON receipt. Their manifest/source/compiler/database/count identities must match. |
| `linker` | Exact original `lld-link` executable identity; no compiler/linker is executed by verification. |
| `links` | Nonempty array of original successful invocations, at most 128. |
| `packageDirectory`, `packageFiles` | Absolute existing flat directory and complete `{name, bytes, sha256}` file inventory, at most 4,096. Names are lowercase plain basenames. No directories, redirects, missing or extra files are admitted. |
| `systemImports` | Exact distinct lowercase DLL basenames of imports deliberately outside the package. Every name must actually be imported; packaged-file collisions reject. |
| `dependencyImages` | Schemas 4 and 5: explicit `{module, identity}` entries for retained external DLLs needed to resolve every original import and its forwarders; schema 5 additionally requires their recursive imports. At most 128; `module` is a lowercase DLL basename matching the identity path's filename, ignoring case. Entries must be distinct, used and separate from package images. Omit for earlier schemas. |

Each link has `workingDirectory`, full `arguments` starting with the exact linker
path, `exitCode: 0`, `inputs`, `output` identity, `packageName`, `normalImports`
and `delayImports`. Each input is `{kind, identity}` with `kind` one of
`compiled-object`, `toolchain-object` or `library`. Objects use `.obj`; libraries
use `.lib` or `.a`. Every selected source-manifest object must occur as an exact
`compiled-object`; relabeling it as external cannot omit its source obligation.
Input identities must exactly cover the explicit input paths in the original
argument array. Distinct links can share inputs; input/output aliases reject.

This supported subset requires explicit `/nodefaultlib`, `/machine:arm64`,
`/manifest:no` and `/out:ABSOLUTE_OUTPUT`. DLL links additionally require
`/noimplib`. Other accepted options are `/nologo`, `/subsystem:console`,
`/subsystem:windows`, `/dll`, `/opt:ref` or `/opt:icf`, `/debug:none`, `/nxcompat`,
`/dynamicbase`, `/highentropyva`, `/fixed:no`, `/incremental:no`, `/brepro`,
`/entry:SYMBOL` and distinct `/delayload:NAME.dll`. Other options, response files,
implicit/default libraries and library search paths reject. Export an original
explicit invocation in this subset; editing an original response-file invocation
into a new array cannot establish that it actually ran. The caller authenticates
original successful invocation provenance and the selected build's completeness.

Every packaged `.exe`/`.dll` must match exactly one link output in length/SHA-256,
including renamed packaged copies. Verification uses the existing bounded ARM64
PE parser to read both real normal and delay import tables; neither a manifest
assertion nor a source receipt supplies those values. Each table must match the
link's reviewed import names. Imports must resolve by name to another packaged
image or a declared system boundary. No image/DLL is loaded. Non-image package
assets retain exact bytes too. Windows file/ancestor guards remain alive during
verification; no receipt promises that files remain immutable after return.

Bounds are 16 MiB documents, 256 MiB individual files, 32 MiB PE images and 2 GiB
aggregate verified bytes including repeated inputs; each link has at most 4,096
inputs / 8,192 arguments, each at most 16 KiB. These bounds do not extend an
owner-device workload allowance. Retain only the original selection needed by the
owning replay consumer under the evidence-retention policy.

Schemas 2 through 5 additionally parse every distinct supplied input as native ARM64 COFF:
ordinary and bigobj objects, short import objects, and ordinary MSVC archives.
Thin archives, LLVM bitcode/LTO and other anonymous object formats reject rather
than becoming empty symbol observations. Archives are inspected member by member;
the receipt's `archiveMemberOffset` identifies each original member header without
extracting or trusting its filename. Limits are 65,536 members/sections, one million
symbols/observations per input, 4,096 bytes per symbol name and 16 MiB per string
table, within the existing file/aggregate limits. The parser follows Microsoft's
[COFF and archive format](https://learn.microsoft.com/en-us/windows/win32/debug/pe-format).

`coffRuntimeSymbolsChecked: true` and `coffRuntimeSymbolInputs` retain each parsed
input's path/length/SHA-256 and its `knownCppEhSymbols`. These distinguish defined,
undefined, common, weak-external and imported symbols for the explicit MSVC C++ EH
family, including `_CxxThrowException`, `__CxxFrameHandler3`/`4`, exception copy/
destroy and unwind helpers, with `__imp_` spellings preserved. Short imports with
an explicit export alias also inspect the actual export as `import-target`, so an
ordinary local alias cannot hide a listed C++ EH target. Raw byte strings
outside symbol records supply no observation. Empty arrays mean only that the
listed symbol family was not observed in supported records. This is a fixed
diagnostic family, not an exhaustive C++ code detector or a provider allowlist.
Schema 1 retains its original replay scope with `coffRuntimeSymbolsChecked: false`.

Schemas 3 through 5 also visit each linked/package image's original PE32+ normal and delay
lookup tables. `peRuntimeImportsChecked: true` and `peRuntimeImportImages` bind
the package name, length and SHA-256 to the named-import count, `knownCppEhImports`
and every `ordinalImports` observation. Each observation retains the DLL and
whether it is delayed; symbol names retain their exact case. Raw strings outside
lookup records are not observations. Ordinals retain their original numbers:
schema 3's `ordinalImportTargetsResolved: false` makes their unresolved names explicit.
These observations neither identify forwarded/API-set implementations nor
establish that a delayed import ran.

This subset requires modern RVA-based delay descriptors and a retained original
lookup table, or an unbound ordinary IAT when its lookup pointer is zero. A bound
IAT without original names rejects. Complete address-table extents and matching
zero terminators are required. Reserved thunk bits, absent/malformed tables,
unmapped, empty, non-ASCII, nongraphical or unterminated names reject. Limits are
65,536 imports per normal/delay directory across all its DLLs and 4,096 bytes per symbol name,
inside the existing image bound. Names are visited without accumulating unknown
name strings. Schemas 1 and 2 preserve their earlier DLL-name scope with
`peRuntimeImportsChecked: false`; they do not acquire imported-symbol coverage.

Schemas 4 and 5 resolve every original named and ordinal normal/delay import against
the exact packaged or explicitly retained provider image's export table. It
follows original `MODULE.name` and `MODULE.#ordinal` forwarders, appending `.dll`
to the original module token and preserving exact exported symbol case. It does
not search the filesystem, load a DLL or guess an API-set host. API-set module
routes (`api-` / `ext-`) reject explicitly pending separate routing qualification.
A missing provider,
missing or zero export address, unsupported forwarder, cycle or excessive chain
rejects the entire capture. Direct targets must map to retained raw image bytes;
data exports remain observations of addresses, without a claim that they are code.
Module tokens omit the DLL extension; ordinal forwarders fit 16 bits. Export
directories, address/name/ordinal tables and forwarder terminators must fit their
original mapped extents; names must be sorted, distinct ASCII graphic strings.
Aliases sharing one ordinal are preserved, so an ordinal or ordinary alias cannot
hide an observed C++ EH export name.

`ordinalImportTargetsResolved` and `forwardedImportTargetsResolved` are true only
for a successful schema-4 or schema-5 capture. `runtimeImportBoundary.images` retains each
used provider's module, path, length, SHA-256 and package/dependency location.
Every route retains its original importing package image, DLL, delay flag and
name/ordinal, followed by each provider-image digest, requested symbol, export
ordinal, all export aliases, raw target RVA and original forwarder. Its
`knownCppEhNames` combines the fixed diagnostic family observed along that route.
An unnamed direct ordinal can have no observed names; an empty list establishes
no implementation language or C++ absence.

Export bounds are 65,536 addresses and names per image, 4,096 bytes per name or
forwarder and 16 MiB aggregate export text per image. Resolution allows 32 stages
per route, 65,536 original imports, 262,144 aggregate stages and 16 MiB aggregate
observed route text. Dependency images share existing image and intake limits.
Schema 5 follows each used external dependency's own normal and delay imports,
including images reached only through forwarders. It rereads each image under the
same digest/byte/guard checks, keeping one dependency image in memory at a time.
Missing providers, API-set routes and malformed import tables reject; mutual DLL
imports are visited once per image. The existing aggregate route, hop, text and
intake limits also cover this traversal. Even an import descriptor with no symbols
requires its retained provider. `recursiveDependencyImportsChecked` is true only
for schema 5; earlier schemas keep their original scope. `dependencyImportImages`
binds each traversed module's digest/length and imported-module list. Transitive
routes identify `dependencyModule` and `importerLocation: "retained-dependency"`;
packaged routes retain `packageName` and add `importerLocation: "package"`.

`apiSetRoutingQualified` and `providerImplementationLanguageQualified` remain
false. Retained-byte traversal does not authenticate the OS loader's selected
images, qualify a runtime provider or prove which delayed routes ran. Actual
toolchain/package inputs and independent provider/recovery acceptance remain
required; `systemDependencyClosureChecked` also remains false.

The receipt declares `sourceClosureReexecuted: false` and
`independentSourceReceiptReviewRequired: true`. Hashing a caller-supplied receipt
cannot prove its origin or substitute for independently running/reviewing the
source verifier. A symbol definition does not establish its implementation's
language or ancestry, and a library member may never enter the linked image.
`archiveMemberLinkSelectionChecked` stays false. Unknown/stripped symbol families,
static-library source ancestry, OS import implementations and API-set routing
remain separate obligations. Historical schemas also leave forwarded exports
unresolved. `freshLinkerExecution`, `systemDependencyClosureChecked`,
`staticLibrarySourceClosureChecked`, `cppRuntimeAbsenceQualified` and
`nativeRetirementQualified` remain false. Separate `pe-closure`/owning-build and
actual-model qualification retain their existing scope. The named `native_link_`
controls use literal miniature files, with no original compiler execution or
claim that the fixture source receipt came from that verifier.

### ARM64 COFF runtime symbol observations

`native-coff-runtime-observe` inspects original ARM64 COFF objects and archives
before an owning linker capture exists. Use it on the exact Rust sysroot
`libpanic_unwind-*.rlib` and reviewed replacement or runtime inputs:

```powershell
& $reviewedTools native-coff-runtime-observe --request $observationRequest
```

The request is `{"inputs":[{"path":"C:\\Evidence\\libpanic_unwind.rlib","bytes":28530,"sha256":"..."}]}`
with 1–128 distinct paths, actual byte lengths and complete lowercase SHA-256
digests. Plain `.obj` and `.o` inputs must be COFF objects. `.lib`, `.a` and
`.rlib` inputs must use the supported ordinary archive format. The command
checks original file identities, uses the same bounded COFF parser and
`knownCppEhSymbols` observations as `native-link-verify`, and reports the
checked byte total. Rust metadata members encoded as ARM64 COFF are inspected
alongside code-bearing members. Observe selected linked members and provenance
separately using the owning build. Archive selection, implementation language,
C++ absence and native retirement qualification remain false.

### Evidence archive

`evidence-archive` preserves an explicitly reviewed credential-free upload
selection outside Git. It performs no download, CI query, model work or gate
scoring. A `seal` request supplies existing `sourceDirectory`, fresh
`outputDirectory` (its parent must exist), `credentialFreeSelectionReviewed: true`,
an `identities` object containing the exact source/build/device/run/artifact and
review references, and `files`: explicit `{path, bytes, sha256}` records from the
reviewed capture selection. Requests and retained manifests reject duplicate JSON
fields, including nested identities, and require named file record fields.
Relative paths use `/`; no recursive source discovery occurs. Keep failed/no-go
receipts in the selection. Model/adapters, credentials,
conversations and executable payloads are excluded; the caller still reviews file
contents, because filename checks cannot establish that arbitrary text is public.

Use `select` to generate seal-ready file records from a reviewed consumer's
explicit relative `paths`. Supply `sourceDirectory`,
`credentialFreeSelectionReviewed: true` and the same `identities` used for seal.
The command reads only those files under Windows file and ancestor guards and
returns their lengths and lowercase SHA-256 digests without writing an archive.
Copy the returned `files` into the `seal` request. Seal rechecks those byte pins
before writing, so a changed file requires a fresh review and selection. Use one
exact spelling for each shared parent directory.

Seal verifies the copied payload and inventory before writing
`evidence-manifest.json`. It bounds each file to 64 MiB, the selection to
4096 files / 256 MiB and the manifest to 1 MiB. Existing destinations, path
aliases, redirects, Git storage and overlapping source/destination trees reject.
Failed writes leave a new incomplete directory for diagnosis and never replace a
backup. Preserve the returned
`manifestSha256` **separately from the archive**, in owner-managed durable storage.
An archive with a self-supplied replacement digest is not authenticated evidence.

```powershell
bonsai-tools evidence-archive --request C:\Evidence\reviewed-select-request.json
bonsai-tools evidence-archive --request C:\Evidence\reviewed-seal-request.json
bonsai-tools evidence-archive --json '{"operation":"verify","directory":"C:/Evidence/retained","manifestSha256":"SEPARATELY_RETAINED_64_HEX_DIGEST"}'
bonsai-tools evidence-archive --json '{"operation":"restore","directory":"C:/Evidence/retained","manifestSha256":"SEPARATELY_RETAINED_64_HEX_DIGEST","outputDirectory":"C:/Evidence/retrieved"}'
```

`verify` and `restore` reject missing, changed or extra archive entries, including
an altered manifest, and retain read-only file/ancestor guards while checking.
Restore preserves manifest bytes, relative paths and identities without the
original runner. Integrity success grants no qualification or default promotion.
The owner chooses durable storage and retention/backup automation; a local or
Actions-temporary copy alone does not establish durable retention.

The model-free packaged CLI rehearsal uses
`cargo test --locked -p bonsai-tools --test integration cli::evidence_archive_roundtrips_through_packaged_cli -- --exact`.
It selects a synthetic rejected runtime-promotion packet and checks that seal
rejects a changed report before creating an archive. It then seals the original
packet and moves the source capture before restore. The packaged scorer
reproduces the original verdict and input identities from the retrieved files
using the independent manifest digest. Removing the original manifest's UTF-8
BOM changes its digest and causes a pinned score to reject. A same-length report
mutation in the retrieved copy is rejected by both the scorer and a second restore.
Apply the [focused local check limits](../../docs/validation.md#focused-local-checks).

```text
bonsai-tools --version
bonsai-tools credentials --request ABSOLUTE_JSON_PATH
bonsai-tools memory --request ABSOLUTE_JSON_PATH
bonsai-tools cpu-check --request ABSOLUTE_JSON_PATH
bonsai-tools server-plan --request ABSOLUTE_JSON_PATH
bonsai-tools cpu-check-plan --request ABSOLUTE_JSON_PATH
bonsai-tools cpu-check-report --request ABSOLUTE_JSON_PATH
bonsai-tools server-policy --request ABSOLUTE_JSON_PATH
bonsai-tools runtime-stage --request ABSOLUTE_JSON_PATH
bonsai-tools runtime-verify --request ABSOLUTE_JSON_PATH
bonsai-tools completion --request ABSOLUTE_JSON_PATH
bonsai-tools qualification --request ABSOLUTE_JSON_PATH
bonsai-tools weight-patch --request ABSOLUTE_JSON_PATH
bonsai-tools adapter-edit --request ABSOLUTE_JSON_PATH
bonsai-tools speech-models --request ABSOLUTE_JSON_PATH
bonsai-tools inference-lock --request ABSOLUTE_JSON_PATH
bonsai-tools inference-capabilities --request ABSOLUTE_JSON_PATH
bonsai-tools speech-build --request ABSOLUTE_JSON_PATH
bonsai-tools source-build --request ABSOLUTE_JSON_PATH
bonsai-tools chat-launch --request ABSOLUTE_JSON_PATH
bonsai-tools chat-package --request ABSOLUTE_JSON_PATH
bonsai-tools gguf --request ABSOLUTE_JSON_PATH
bonsai-tools host-capabilities --request ABSOLUTE_JSON_PATH
bonsai-tools native-acceptance-budget --request ABSOLUTE_JSON_PATH
bonsai-tools startup-diagnostics --request ABSOLUTE_JSON_PATH
bonsai-tools ptq1-capture --request ABSOLUTE_JSON_PATH
bonsai-tools native-qualification --request ABSOLUTE_JSON_PATH
bonsai-tools ptq1-packing --request ABSOLUTE_JSON_PATH
```

`host-capabilities` accepts `operation: "project"` with bounded `facts`, or `operation: "identity"`
with the v1 `capabilities` report. Native `doctor` supplies registry, CPU-set, memory and SetupAPI
observations; optional unavailable fields remain explicit unknowns. Rust owns projection, canonical
ordering and digest bytes. See [host inventory](../../docs/hardware-capabilities.md).

`native-acceptance-budget` receives canonical seven-fraction UTC timestamps,
monotonic ticks/frequency, run/revision and the optional complete owner binding.
The workflows capture `jobStartedTick` before checkout and charge the larger of
wall and monotonic setup time using integer ceilings. The receipt keeps
`PreparationWallElapsedSeconds` and `PreparationMonotonicElapsedSeconds` separate;
`PreparationElapsedSeconds` is their maximum. A supplied invalid, null or future
job tick rejects. Legacy callers may omit it, leaving monotonic setup explicitly
unknown; only wall time is charged.
Optional `wholeJobMaximumSeconds` defaults to 300 and accepts 300..900, explicitly
declared before starting the workload. The native-runtime acceptance workflow
offers 5/10/15 minutes, retaining a workload estimate/reason for either extension.
The case maximum is the declared total minus sixty seconds (240 by default,
840 at the ceiling). Setup and the inherited original owner clock can only
shorten it; a 270-second owner remains bounded even with a 900-second job.
Thirty seconds for postprocessing, ten seconds between case/process limits and
fifteen seconds before inherited owner work expiry remain reserved. Other capture
lanes retain their narrower limits. The owning workflow charges
tool-resolution/IPC time before starting the acceptance process. Both this call
and `startup-diagnostics` require the source-bound hosted maintenance tool on
the owner device; no source build can start inside their allowance.

`startup-diagnostics` receives `evidenceDirectory`, nullable `acceptanceExitCode`
and `budgetExpired`. It reads only the fixed bounded worker logs, validates all
session keys before publication, sanitizes across sessions, and returns only
`Ready`/`Classification`. Unsafe paths or incomplete collection suppress uploads.
`ptq1-capture` verifies legacy receipts using bundle and repository directories,
revision, and reviewed pins. Receipt validation binds the collector source and ABI controls,
the pinned native ARM64 compiler version and compiler/linker digest metadata,
and exactly one record each for `swift-ptq1-reference.exe` and
`swift_model_check.exe`, with bounded positive lengths and lowercase SHA-256.
Binary record ordering is irrelevant; names are case-sensitive and duplicates
reject. Legacy receipt validation checks metadata for offline replay.
`compare-abi` receives actual/expected paths and the source-bound expected SHA-256.
Neither command loads a model or qualifies numerical parity.

`cpu-evaluation observed-plan` inspects the fixed four-sample thread schedule for
X1 Elite or X2 Elite Extreme. Supply `dataDirectory` and `cimProcessors` with one
independent `{name, logicalProcessors}` CIM observation. Rust checks it against
native topology and complete processor/kernel identity. The executable `capture`
operation requires an observed X2 Elite Extreme plan and
main-only native ARM64 owner CI, the checked maintenance receipt for `GITHUB_SHA`,
original `workDeadlineTick`, `workBudgetSeconds` in 1..240 and the owning
`parentProcessId`/`parentCreationTimeFileTime`. Setup, verification, preflight,
all four samples and reconciliation share that deadline, retaining twenty seconds
for cleanup/reporting. The workflow launches the native command directly and
retains CIM as its only host observation adapter. No downloads or builds occur.
`observeOutputProgress: true` retains the separate file/exit attribution and
suppresses every timing ratio. Rust owns atomic partial evidence, complete sample
identity checks, fixed-token pairing and observed-condition comparisons. Pure `plan`, `compare-conditions`
and `compare-sample-conditions` operations remain available.

`native-qualification` accepts an absolute `repositoryDirectory` and `operation`
`plan`, `source-pins` or `capture`. Its default `captureMode: "numerical"` and
`kind: "ptq1"` return a `retained-reference-only` plan with zero scheduled samples.
The retired publisher selection rejects capture before model intake. Replay the
original comparison using the [retained reference contract](../native-reference/README.md).
`kind: "rows"` describes the historical original PQ2 serial/four-worker control
using its separate source pin and the standard rank-one adapter.

For `captureMode: "request-timing"`, specify `bonsai25Variant: "pq2"` or `"ptq1"`
and `adapterCondition: "no-adapter"`, with one explicit case per invocation.
`capture` also requires `captureToolsDirectory` and the independently reviewed
`captureToolsSha256` of its `capture-tools.json`, the existing `dataDirectory`,
the original `workDeadlineTick` and remaining `workBudgetSeconds`, and the
owner's `parentProcessId` and `parentCreationTimeFileTime`. The owning CI lane
provides the selected source and prebuilt maintenance bundle identity. See the
[source-attribution contract](../../docs/validation.md#bounded-source-request-attribution)
for the pinned producer and the archived Swift contract.

`ptq1-packing` independently verifies the complete current-weight export against
the original PQ2 file. Supply expanded absolute `sourcePath`, `outputPath` and
`timeoutSeconds` (1 through 300). Both complete file lengths and SHA-256 digests
must match the compiled export receipt. The verifier uses its own GGUF header
reader and fractional-trit decoder rather than the exporter or its codec. It
checks every canonical PTQ1 block against the original raw PQ2 symbols and scale
bits, every other tensor payload and every header byte except the declared
file-type/tensor-type/offset edits. The receipt binds the export receipt digest
and full block/tensor counts; retain it with source/build/run identities for
independent promotion review. No payload sample can substitute for a full pass.
The entire verification shares one deadline, including file hashing. On an
owner device, setup, intake and retention also consume the shared five-minute
allowance; leave the gate pending if the complete scan cannot fit. This reads
weights as data without starting inference, and qualifies no logits, state,
adapter basis, quality, resource or speed behavior.

The original hosted packing reproduction workflow is retired. Review its
archive with the producing revision and retained manifest. The independent
`ptq1-packing` reader remains available for exact historical pack comparisons.

Requests are JSON objects read through a retained read-only handle, capped at
16 MiB. Qualification envelopes allow 160 MiB for escaped responses; original
evidence/review files remain limited to 16 MiB each and require standard JSON.
Success writes one JSON object to stdout; failure writes stderr diagnostics and
returns nonzero. Credential receipts contain paths only. Native execution uses
external working directories and preserves inherited Windows/profile environment
variables. Caller identities are observed natively when omitted for supervised work.

`speech-models` validates the compiled native Qwen3-ASR 1.7B and Qwen3-TTS GGUF locks and
returns the selected download plan and aggregate paths/byte total without
networking or loading models. `speech-build` also builds the Rust speech companions
with Cargo and provisions their pinned model files.
Provisioning uses the shared native Rust HTTPS client, with Schannel and system
certificate trust on Windows, for HTTPS-only resumable downloads. It validates
range responses, streams into exclusively owned bounded partials, verifies exact
bytes/SHA-256, then publishes exclusively. No curl executable or version probe is
required. Ordinary startup size-checks
cached speech files; the native services verify their hashes before first use.
Select recognition with `model: "QwenAsr"`; the legacy `Canary` selector,
`CanaryModelPath` result and `--canary-*` connection options remain compatibility
names for the Qwen3-ASR service. Recognition uses a separate
`speech/native/qwen3-asr/<revision>/` cache and never substitutes Canary weights.

`source-build` owns content fingerprints, executable digest receipts, immutable
maintenance snapshots and the pinned Cargo invocation for source maintenance/chat
builds. Native publication writes a bounded atomic bootstrap receipt with the
snapshot digest and checked capabilities. Changed images receive their version
handshake in Rust. Cache hits skip Cargo; rebuilds use content freshness without
cache cleanup. `chat` and JSON `chat-launch` own option validation, provisioning,
credentials, arguments and native app lifetime (including `--daisyrose-lora` /
`--no-daisyrose-lora` opt-in/opt-out forwarding, gated off by default while
unpinned, and `--vision-projector bonsai|zwz2` / `visionProjector` end-to-end
selection across `scripts/Start-Chat.ps1`, `bonsai-tools provision`
`operation: "mmproj"`, packaged `bonsai-chat` launch, `bonsai-broker`
verification/readiness, and native **Settings > Runtime** status, rejecting
incompatible `--no-mmproj` or `--nariq` combinations). Rust holds the persistent per-user
instance lock until the owned app tree exits; when a newer version starts while
a strictly older instance holds the lock, it terminates the older process tree
and takes over, while keeping same-version, newer, or unidentifiable holders.
Build variants use independent, flushed-and-atomically-published receipts.
Non-build documentation/helper changes preserve reuse; referenced embedded
content and configuration changes invalidate it. Damaged outputs and incomplete
receipts never count as ready. Source-cache entries publish only after full
verified writes, and bad completed download partials get one fresh retry while
retaining diagnostic bytes.

Startup commands additionally advertise `StartupProtocolVersion: 1`. Their
optional `parentProcessId` and `parentCreationTimeFileTime` fields bind long work
to the caller's retained Windows creation identity. Native CLI admission observes
these fields when omitted; explicit identities remain validated.
Compiler/tool descendants belong to an atomic Windows Job with an inherited
Unicode environment and child-only overlays. Cancellation waits for the tree to
exit before build-lock release; owner death closes the Job. Model memory and
process policies remain separate and unchanged.

`ChatLaunchProtocolVersion: 1` identifies native instance-lock ownership.
`BootstrapProtocolVersion: 1` identifies native maintenance snapshot publication.
These additive contracts leave the general JSON protocol at version 5.

`chat-package` and `installed-chat` use the
[package contract](../../docs/chat-packages.md), including fixed paths, trusted
verification, in-window preparation and rejection of build/source overrides.

Portable discovery, downloads, confirmation, deferred replacement and recovery
follow the [update contract](../../docs/ui-architecture.md#application-updates).
Source and preview launches perform no update work.

`app-update` implements portable `portable-check`, `portable-download` and
`portable-install` operations. Download selects `version`; installation also
requires the current launch's `handoffPath`. The native launcher owns the final
replacement-helper handoff; a queued request alone never authorizes replacement.

MSI `check`, `download` and `install` accept `installationDirectory`; download
also selects `version`, and install requires `version`/`handoffPath`. A queue
alone cannot authorize installation: native confirmation, owned teardown and
fresh publication validation must precede Windows Installer handoff.

`gguf` inspects models and exports PTQ1. Use
`operation: "inspect"` with `modelPath`, optional new `outputPath`, and either
both `expectedBytes`/`expectedSha256` or neither. Omitted identity fields use the
compiled reference-Qwen pin. `dialect` defaults to `"Stock"`; `censusPq2: true`
requires `"Prism-73bfe6cc485554822f80c473a3c0c4f25e80f41b"`. Inspection defaults
to a 300-second complete-process deadline, including artifact hashing.
`operation: "export-ptq1"` requires `modelPath` and new `outputPath`, uses the
compiled original-Swift identity and annotates `SourceRevision` after success.
Its `timeoutSeconds` defaults to 1800; both operations accept 1 through 3600.
The export limit covers the complete owned process and is also passed to the
exporter's conversion deadline. Owner-device diagnostics still share the
five-minute total allowance; select a feasible bound including setup/cleanup.

Both operations accept an explicit trusted `ggufToolPath` (or
`BONSAI_GGUF_TOOL`). Otherwise they verify the compiled inference archive and
complete installed inventory under `dataDirectory`, `BONSAI_DATA_DIRECTORY`,
or `%LOCALAPPDATA%/SnapdragonBonsai`, retaining artifact guards through execution.
Missing binaries fail; these operations never download or compile tools.
Metadata inspection skips tensor payloads; census and export read them.

Use `operation: "inspect-index"` with absolute `modelPath`, `expectedBytes` and
`expectedSha256` for a complete single GGUF. Use `operation: "inspect-split"`
with those three fields for each of 2 to 64 `shards` in zero-based split order.
Both operations accept at most 100,000 tensors per model. `dialect` defaults
to `"Stock"` and accepts the same explicit Prism pin as individual inspection.
The native parser checks split numbering and counts when present, requires a
primary architecture, reconciles architecture fields present in later shards,
and rejects duplicate tensor names.

The JSON report gives the verified per-file identities and each tensor's type
ID, dimensions, shard, file offset and byte extent. `Metadata` reports the
primary file's GGUF type IDs and scalar values. Arrays report their element
type ID and count. `tokenizer.chat_template` strings (including named variants)
and strings over 512 UTF-8 bytes report byte length and SHA-256. The verified
file identities cover the original metadata bytes, including array contents.

The caller obtains the identity pins from a reviewed artifact inventory.
One `timeoutSeconds` allowance (1 to 3,600, default 300) covers hashing,
indexing and report preparation across the set. Use a source-bound prebuilt
tool and budget all file reads together with the other owner-device work.
Both operations open verified files read-only and use the built-in index parser.
The report covers file structure and leaves loading and consolidation to the
owning runtime.

#### Bonsai 2.5 MTP intake

`gguf` operation `inspect-bonsai25-mtp` accepts absolute `baseModelPath`
and `mtpModelPath` for the standard Bonsai 2.5 PQ2 GGUF and its reserved
PQ2 MTP GGUF. The compiled model lock supplies both byte lengths and digests.
Before either digest scan, preflight the reserved file first and then the
baseline for presence, regular-file status and exact locked length. This
rejects an incomplete offline pair without scanning either multi-GiB file;
matching lengths alone do not admit either artifact.
The check uses the same verified index reader as `inspect-index`. It compares
tokenizer and shared graph metadata, the shared Hadamard bindings and signs,
all 851 trunk tensor layouts, and the bytes of the shared embedding and
vocabulary-head tensors. Its report binds the 15 `blk.64` layouts and shared
tensor offsets to the two artifact identities. The locked PQ2 draft stores
eight `Q4_0` matrices (type 2, 32 elements per 18-byte block) and seven F32
norms (type 0, four bytes per element). This is a separate storage format from
the PQ2 trunk. A digest-pinned single-file index diagnosis established the
exact shapes, type IDs and payload lengths; it did not establish paired intake.
The [pinned index reader](https://github.com/symbiogenesis/prism-inference/blob/2028bc15a37e559b1f67fc8f2a4a891906cb66c0/tools/gguf/src/inspect.rs)
defines the block geometry. The [publisher's NOTICE](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/blob/28a7093cc25bc151cc2b284c5570f12ce343fdcf/NOTICE.txt)
identifies the draft's source lineage, not its final quantization. Layout
rejections report both expected and observed dimensions, type IDs and byte
and element counts; equally sized alternative packings remain rejected.
One `timeoutSeconds` allowance
(1 to 3,600, default 300) covers the entire pair, including the payload
comparison. Serving requires the subsequent B25-2 runtime and qualification
gates.

The reserved file is not part of application startup provisioning. For explicit
staging, use the existing native `artifact` operation `receive` with the PQ2 MTP
entry from the reviewed [model lock](../../config/bonsai-2-5-27b.lock.json).
Use an already source-bound `bonsai-tools.exe`, not a build started on the owner
device. These PowerShell request adapters assume an existing expanded absolute
data and working directory and a reviewed `BONSAI_TOOLS_PATH`:

```powershell
$lock = Get-Content -Raw config/bonsai-2-5-27b.lock.json | ConvertFrom-Json
$base = $lock.variants.pq2
$mtp = $lock.mtpReserved.'pq2-mtp'
$modelDirectory = Join-Path $dataDirectory 'models' $lock.revision
$reservedPath = Join-Path $modelDirectory $mtp.filename

# $receiveSeconds is the remaining predeclared allowance for acquisition.
& $env:BONSAI_TOOLS_PATH artifact --json (@{
    operation = 'receive'; uri = $mtp.url; path = $reservedPath
    bytes = $mtp.bytes; sha256 = $mtp.sha256
    workingDirectory = $workingDirectory; timeoutSeconds = $receiveSeconds
} | ConvertTo-Json -Compress)
if ($LASTEXITCODE -ne 0) { throw 'Reserved PQ2 MTP acquisition failed.' }

# Only when both complete files are available and the pair inspection fits.
# $inspectSeconds is the remaining predeclared allowance for inspection.
& $env:BONSAI_TOOLS_PATH gguf --json (@{
    operation = 'inspect-bonsai25-mtp'
    baseModelPath = Join-Path $modelDirectory $base.filename
    mtpModelPath = $reservedPath; timeoutSeconds = $inspectSeconds
} | ConvertTo-Json -Compress)
if ($LASTEXITCODE -ne 0) { throw 'Reserved PQ2 MTP pair admission failed.' }
```

Acquisition status alone establishes no pair-admission or execution verdict. The
reserved PQ2 transfer is 7,492,338,944 bytes (nearly 200 Mbit/s at five minutes,
or 67 Mbit/s at fifteen minutes, ignoring all other cost). Pair intake also
hashes 14,745,693,792 bytes and compares the shared weight payloads. Prefer
having the authenticated artifact available before scheduling the pair trial.
Predeclare the fixed work, conservative estimate, and AC/battery observations
under the [owner-device budget](../../AGENTS.md#owner-device-execution-budgets);
when acquisition and admission are in the same workload, both share the same
absolute aggregate deadline including setup, verification, cleanup and evidence.
Do not infer available throughput from the transfer's theoretical lower bound,
split the workload to evade its limit, restart its clock, or run a partial pair
inspection in place of actual admission. Preserve the exact successful pair
receipt or concise failing outcome under the [retention policy](../../docs/validation.md#evidence-retention).

#### Independent GGUF fixtures

`gguf` operation `check` runs independent GGUF/PQ2/PTQ1 fixtures. It requires `ggufToolPath` matching the exact
compiled release digest and a new `evidenceDirectory`. `case` defaults to `all`;
individual cases are `parser`, `strings`, `arrays`, `descriptors`, `artifact`,
`census`, `repack` and `rejection`. Fixture execution is restricted to hosted
native Windows ARM64 CI on `main`, and missing tools fail without skips.
Independent byte serialization, tokenizer hashes, exact descriptor diagnostics,
all 256 packed-byte patterns, invalid scales, buffer-boundary payloads, the PTQ1
wire oracle and failed-publication controls remain outside the released codec.
Ordinary Rust unit tests cover command policy without requiring that release.

#### Control-token inventory

`gguf` operation `control-inventory` takes an expanded absolute `modelPath`
and one explicit `profile`. Accepted profiles are `bonsai25-pq2`,
`bonsai25-ptq1`, `nariq-2.0bpw`, `nariq-2.5bpw` and `nariq-3.0bpw`.
The operation verifies the complete artifact against the compiled byte length
and SHA-256, then reads its GGUF metadata under a 128 MiB retention limit. The
receipt binds the source repository, revision, variant, artifact, Prism policy
revision and ascending token IDs for all GGUF type-3 and type-4 spellings.

`tokenizerSha256` uses `bonsai-chat-tokenizer-v1`. In order, hash the UTF-8
domain followed by a NUL, the tokenizer model name, pretokenizer and chat
template, the token count and each INT32 type with its spelling in token-ID
order, then the merge count and ordered merges. Counts and UTF-8 string byte
lengths are unsigned 64-bit little-endian values. Types are signed 32-bit
little-endian values. The whole-file digest additionally binds all serialized
metadata and tensor bytes. The historical Swift fixture uses its original raw
metadata digest definition.

`brokerPolicyComparison` compares the exact spellings with the historical Swift
fixture that the broker's unit controls check against its production matcher.
`modelOnly` lists unmatched model entries in token-ID order. `brokerOnly` lists
the remaining policy spellings in UTF-8 byte order. `sameExactSpellings`
requires both lists to be empty. The `bonsai-broker-control-spellings-v1`
digest hashes that domain followed by a NUL, the spelling count and each
spelling in UTF-8 byte order with the same length encoding as above. The
comparison records spelling differences for independent review. Native request
behavior and token-ID/template parity retain their separate controls.

Use a source-bound prebuilt tool. For owner-device use, supervise the whole
command under the predeclared aggregate deadline and record the required power
endpoints. Budget for reading every byte of the selected artifact even though
the operation loads no inference graph. The receipt contains no input paths or
chat samples.

`inference-lock` reviews independently selected Prism release and source ZIPs.
It retains read-only input handles, checks bounded inventories, file hashes,
ARM64 headers, source package versions and the compiler pin, then writes a new
candidate lock and review evidence. It does not extract or execute the release
bundle. `provision` operation `inference` owns explicit acquisition/staging; it
does not build the runtime or require Cargo.

`provision` operation `inference` with `includeCapabilities: true` invokes
`inference-capabilities` to verify the compiled release archive and every
installed file, retaining their read handles through an owned ten-second,
512 MiB model-free `--capabilities` probe and report admission. One 60-second
admission deadline and the retained caller identity cover archive and file
verification, inventory, probing and receipt publication. The Job is stopped
on error or expiry. The exact v1 report is parsed with
the shared CPU-policy contract and must match the pinned version and native
Windows ARM64 target. Each output stream is limited to 16 KiB; stdout remains
separate from stderr. The result adds `Capabilities` and `CapabilityVerification`,
including the retained evidence directory. No model is loaded or profile selected.
This option requires a trusted current maintenance tool and rejects custom locks.

`provision` operation `daisyrose-lora` downloads and verifies an explicit
candidate DaisyRose multi-rank GGUF lock supplied via `lockPath` (using
`verify_multi_rank_lora_gguf`), while rejecting unpinned default calls until a
qualified adapter lock is promoted.

`speech-build` builds ASR, TTS or both with the pinned Rust toolchain. Its
`build` operation accepts the model selector and an optional Cargo cache root.
The launcher checks source and executable identities before reusing build
outputs. The `models` operation downloads and verifies the selected GGUFs.
Portable releases carry both prebuilt companions and provision models at
startup.

`cpu-check-plan` combines the shared `bonsai-cpu-policy` plan with a current
available-memory observation. Its request contains `operation: "plan"`,
`dataDirectory`, `profile`, `useAbliterateLora` and `useRepackedPtq1`. It returns
the policy, compiled pins, selected paths and complete CPU-check argv without
reading model bytes or starting inference. `cpu-check-report` adds the existing
ordered CPU report and admission status using that same single observation;
the native `cpu-check` command owns timestamping, installed-runtime probes,
artifact selection, aggregate deadlines, supervision and retained failure receipts.
Its request contains `dataDirectory`, optional `profile` (default `reference-cpu`),
`checkOnly`, `useAbliterateLora` and `useRepackedPtq1` (all default `false`).
The original plan commands retain their existing responses. `cpu-check` loads no
model when `checkOnly` is true or memory admission fails; execution charges setup,
verification and cleanup to one 240-second allowance, within the owner budget.

`server-plan` accepts `dataDirectory`, optional `port` (8080) and `verification`
(`none`, `runtime`, or `artifacts`). Rust owns local storage checks, environment
policy, installed version/help probes and optional model verification. The fixed
profile remains launch-disabled; no request may add arguments or provision keys.
The lower-level `server-policy` command retains the pure shared broker policy.

Upstream partitioning and baseline policy are owned by Prism's
[conformance policy tool](https://github.com/symbiogenesis/prism-inference/blob/main/tools/conformance-policy/README.md).
They are not maintenance commands in this application repository.

Completion supervision retains verified artifact handles and owns the complete
child Job lifetime. It checks parent PID/creation time/liveness, physical/process
memory, deadlines and caller-specific output limits. Restricted tokens,
filesystem/egress isolation and daily-service security remain unqualified.

`runtime-verify` verifies the whole pinned archive, the complete installation and
ARM64 EXE/DLL headers through `bonsai-artifacts`, then runs bounded version and
optional help probes while every verified file and ancestor remains guarded.
It returns the runtime descriptor and file identities. These receipts do not
retain handles across the JSON boundary: completion receives the descriptor,
verifies it again in Rust and keeps the resulting guard until all children exit.
The selected completion executable must belong to that verified installation.

`runtime-stage` verifies the locked archive and uses the same Rust archive policy
to extract and verify a fresh external staging directory. It rejects unsafe
directory entries, Windows filename aliases, collisions, incorrect ARM64 PE
headers, and archives exceeding 4096 entries or 512 MiB expanded. It runs no probes
and publishes no installation. Failed current-attempt staging is removed after
local handles close; cleanup failures retain the stage and report both errors.
The pinned archive remains available to reproduce the original failure.
Rust `provision` downloads the archive, publishes staging with a no-overwrite
directory move, then calls `runtime-verify`. Staging receipts do not
retain handles across that boundary; the published runtime is verified again
before probes or execution.

Completed CI samples publish a single `capture.json` containing exact response
text, its UTF-8 SHA-256 and diagnostics. Rust decodes stdout strictly and retains
leading U+FEFF and trailing newlines. `diagnostics.json` remains available for
inspection; the completed `supervision.json` is published after the capture
records. Native qualification joins these records without rereading stdout. Failed
and incomplete samples never contribute completed response records to scoring.

Original Swift/Orca paired LoRA and PTQ1 prefix-screen capture is retired.
The retained `qualification` command rejects the capture operations before
preparation. Its `plan` and `screen-plan` operations inspect the frozen original
contracts, and `file-score` and `screen-file-score` support offline replay only.
Use the producing revision and independently retained evaluator for replay;
these contracts and their
[frozen fixtures](../../tests/fixtures/lora-qualification-v1.json) preserve
original evidence, control serialization, Unicode response identity and
accepted/pending/rejected outcomes without qualifying the active model.
Those file operations report exact original byte lengths and SHA-256 digests in
`EvidenceFile` and `ReviewFile`. `ReviewFile` is null when `reviewPath` is null.
Supply an independently retained lowercase `evidenceSha256` and, for a paired
review file, `reviewSha256`. A mismatch rejects before parsing the affected file.
The digests cover an original BOM and line endings before decoding.
`pinVerified` records whether each digest was checked against a supplied pin.
Historical invocations may omit the pins. File-score requests reject duplicate
fields and a review pin without a review path.
Use the producing revision to inspect the original capture implementation.
The [paired comparison](../../docs/swift-lora.md#capture-on-the-target-device)
and [prefix screen](../../docs/swift-memory.md#bounded-decision-screen-interface)
document the historical controls.

Frozen policy/scoring fixtures cover CPU policies, artifact identities and argument
vectors, including Unicode prompts and adapter scales, independently of native commands.

## Development checks

Use explicit workspace packages/features and external working/target directories.
Prism native linking and compiler trials need separate build lanes. Local builds,
Release analyzers and focused regressions are allowed; complete suites and all
benchmarks remain CI-only. See [validation](../../docs/validation.md).

## Offline Hexagon policy

`bonsai-tools hexagon-policy --request ABSOLUTE_JSON_PATH` owns fixed dispatch,
session and computation plans; hosted source/build and retained driver identity
validation; and native/worker result consistency. Operations are `dispatch-plan`,
`session-plan`, `compute-plan`, `environment`, `json`, `driver-identity`,
`dispatch-build`, `session-build`, `dispatch-result`, `dispatch-worker`,
`session-result`, `session-worker` and `compute-result`. Plan requests supply
`maximumSeconds`; session requests explicitly supply `referenceInitialization`.
Compute requests select exactly one `case`: `F32`, `GuardedQ2`, `F32NoBlock` or
`GuardedQ2NoBlock`. Result requests carry original JSON in the `json` string and
native results carry `exitCode`. Build/worker requests supply the expected
source identities independently of the receipt.

Evidence JSON is limited to 64 KiB and depth 32. Parsing rejects duplicate or
case-aliased object names before map construction, trailing data and non-object
roots. The fixed native ABI uses ASCII object names; non-ASCII aliases are also
rejected. Exact integers and booleans cannot be replaced with strings, floats or
each other. Successful mapping never implies compute, and verified computation
never implies session teardown, Bonsai qualification or profile admission.

Rust owns OS signature observation, immutable file guards and owned worker
lifecycles through `hexagon-tools`. Hexagon hosted controls run native policy,
package-boundary, pipe-capture and progress-retention regressions and publish a
revision/digest-bound maintenance artifact. Session/dispatch owner jobs verify
that same-run artifact inside the existing aggregate setup clock and never
bootstrap Cargo on the owner device.

`speech-evaluation` also owns the complete hosted TTS comparison. A model-free
`{"operation":"host-plan","repetitions":2}` request derives the bounded local
thread grid; `plan` still accepts explicit thread counts. `evaluate` accepts
`repositoryRoot`, `dataDirectory`, optional `ttsPath` and `evidenceDirectory`,
`repetitions` (1–3, default 2), `responseFormat` (`pcm` or `wav`, default `pcm`),
and `speechPacket` (`control`, `daily-narrative` or `daily-instructions`, default
`control`). Each packet selects fixed public text: the existing fox control or
one of the [daily-use listening paragraphs](../../docs/daily-use-review.md#speech-listening-packet).
Unknown selectors and freeform text are rejected. The report retains the packet,
exact text and SHA-256; each completed synthesis binds its request and original
WAV SHA-256, byte length, sample rate, channels and sample count for independent
listening. Packet selection keeps the existing complete hosted matrix and limits.
Execution requires this repository's hosted Windows ARM64 main CI and a prebuilt
tool. The workflow's retained Snapdragon selector rejects before checkout/setup;
owner-device speech qualification remains pending.

The native evaluator provisions both pinned quantizations before timed trials,
retains protected credentials, and starts the existing `session` supervisor in
an owned Windows Job. The supervisor keeps the unchanged memory limits and
25 ms observations. Native HTTP connects only to numeric IPv4 loopback, never
uses proxies/cookies/redirects, checks caller/session liveness while waiting, and
limits readiness/audio requests to 300/190 seconds. Strict HTTP framing and the
shared mono PCM16 codec bound every listening clip to 120 seconds at 24 kHz.
Failure receipts, phase timings, raw clips and separate process-lifetime memory
counter differences remain available; voice quality stays pending the
[independent audio decision](../../docs/validation.md#mechanical-and-agent-decidable-gates)
on complete clips and, where required, actual-device playback.

### Offline ASR word error rate

Pass `{"operation":"asr-word-error","reference":{"path":"…","sha256":"…"},"recognition":{"path":"…","sha256":"…"}}`
to `bonsai-tools speech-evaluation`. Each pin identifies an absolute ordinary
UTF-8 JSON file by the lowercase SHA-256 of its exact bytes. Freeze the reference
transcripts before reviewing the recognizer's output. Retain the two files with
the PCM and the producing model, executable and capture identities for replay.

Each file has `schemaVersion: 1`, a `role` of `reference` or `recognition`,
and a `clips` array of `{"pcmSha256":"…","text":"…"}` entries. Use the digest
of the exact normalized 16 kHz mono F32 little-endian input for each clip.
Both files must name the same 1–64 distinct clips. Each file can hold 2 MiB
and each transcript can hold 32 KiB and 1,024 words. The summed products of
the reference and recognition word counts are limited to 8,388,608.

The scorer splits on Unicode whitespace and compares words literally, preserving
case, punctuation and Unicode composition. This metric requires word-separated
transcripts. Equal-cost alignments prefer a match, then substitution, deletion
and insertion. The report gives counts per clip and computes corpus WER as
total edits divided by total reference words. Silence contributes all recognized
words as insertions. A zero denominator gives a null rate and insertions can
raise the corpus rate above 1. The report omits transcript text. It scores the
supplied records only. S2/S3 still require independently transcribed clips,
actual-model capture and device qualification.

The `asr-edit-compare` operation scores three retained recognition captures
against one such reference. Supply `reference`, `original`, `smaller` and
`edited` file pins together with `executableSha256`, `settingsSha256`,
`referenceModelSha256`, `smallerModelSha256`, `adapterSha256` and the effective
`adapterScale` in (0, 2]. Freeze settings shared by all arms (including audio
preprocessing and decoding) separately from model and adapter selection.
Each recognition file uses schema 2 and adds a `profile` with
`executableSha256`, `settingsSha256`, `modelSha256`, `adapterSha256` and
`adapterScale`. Use null adapter fields on both unedited arms.
The scorer checks profiles and PCM identities, applies the alignment work
limit across all three arms and reports per-clip errors and signed differences
in corpus word errors. A positive difference means the edit made more errors.
The producer's capture provenance, actual memory and latency require separate
verification.

For the ASR weight-recovery screen, derive the candidate with the
`speech-lora diff-extract` schema-2 request (set `schemaVersion: 2` and
`sourceBinding: {"baseSha256":"…","tunedSha256":"…"}`). Both files are
held and hashed against the supplied pins before extraction. For ASR the
tuned digest must match the compiled Q8_0 reference lock; the base must be
smaller with the same complete tensor geometry and exact retained tokenizer
and STT metadata. Type changes are restricted to Q8_0 → Q4_K/Q6_K at
two-dimensional, row-aligned decoder projections. All tensors with unchanged
types must retain byte-identical payloads, including the encoder. Select changed
decoder sites explicitly. The resulting receipt names both file sizes, the verified
pins, the geometry check, the retained tensor bytes compared and the artifact
SHA-256 and length. This is a structural screen,
not proof of semantic equivalence, runtime loadability or measured RAM.
Schema 1 remains exploratory; schema 2 also supports pinned TTS donor and
base extraction without imposing ASR's same-model geometry requirement.

For the smaller and edited arms, the prebuilt `bonsai-asr-rust-qualification`
binary accepts its ordinary explicit model/credential/port/threads options plus
`--recovery-receipt <absolute-path>` and
`--recovery-receipt-sha256 <independently-reviewed-digest>`. The receipt must
be the schema-2 extraction receipt for a published artifact with retained
payload comparison recorded. The smaller arm omits the LoRA flags; the edited
arm supplies `--lora-path` and an explicit positive `--lora-scale`. The
qualification binary verifies and holds the exact smaller GGUF, receipt and
edited-arm adapter through serving. The production companion rejects these
override flags and retains its original compiled model lock. The independent
receipt producer identity, model acquisition and full bounded workload remain
qualification prerequisites.

Optionally include `resourceAssessment: {"plan":{…},"capture":{…}}`
as two independent file pins in `asr-edit-compare`. The schema-1 frozen plan
binds all comparison profile fields and `referenceSha256`, the schema-2
ASR extraction receipt pin `derivation`, `workloadSha256`, a permutation
`order` of `original`, `smaller`, `edited`, `budgetMs` (1–900,000),
`budgetReason`, and positive `minLatencySavingsBasisPoints` (1–9,999)
and `minPrivateSavingsBytes`. Use at most 300,000 ms by default and
justify any larger allowance before capture. Freeze the exact workload and
thresholds before opening the held-out recognition captures.

The schema-1 resource capture names `planSha256`, `workloadSha256`,
`aggregateMs`, `aggregateCleanupComplete`, `observedPowerChange`,
`before`, `after`, and three ordered `observations`. Each observation
names its `arm`, `recognitionSha256`, end-to-end `totalMs`, actual
process `peakPrivateBytes`, `complete`, `cleanupComplete`, and
`before`/`after` power snapshots. A snapshot has `acStatus`
(`connected`, `disconnected`, `unknown`), optional `batterySaver` and
optional `chargePercent`. Verify timing, counters, process lifetimes,
the derivation's producing source and all capture identities independently.
The scorer rejects invalid identities/order and retains no-go observations.
It requires no corpus word-error regression against the locked reference
and fewer word errors than the unedited smaller model
with a nonempty reference denominator, both frozen resource savings,
completed cleanup within the original aggregate budget, and matched known
power with no observed transition. Unknown power is explicitly ineligible;
endpoint agreement does not prove uninterrupted power stability. A passing
single-order screen remains ineligible for production qualification.

### Offline TTS edit listening

Use the model-free `tts-edit-plan` operation to prepare the frozen two-pair
public-text/voice-design screen for the existing rank-one
`voicedesign-to-base-k0-r1` candidate. Pass a request with
`operation: "tts-edit-plan"`, `executableSha256`, `modelSetSha256` and
`settingsSha256`. The three digests must identify the independently reviewed
prebuilt executable, the record of the exact pinned Q8_0 Design/Base/codec
model files (roles, lengths and SHA-256 values), and the effective common
runtime settings record (including source, seed, sampler, explicit threads,
24 kHz WAV output and fixed reference-generation policy). Do not invent a
placeholder pin; the planner validates digest syntax, not their provenance.
It fixes the candidate digest and active scale of 1.0, and rejects alternate
candidate, text, design, scale, rate or inventory inputs.

The report returns `assessmentJson` as the exact UTF-8 JSON document accepted
by `tts-edit-listening`, with its `assessmentSha256`. Save that string as
UTF-8 without a BOM or trailing newline, and freeze the pin before capture.
Each `requests` entry contains the exact `bodyUtf8` HTTP synthesis request
and its `requestSha256`; use the bytes without reserializing. The
`inventorySha256` identifies the ordered, reviewed request inventory and stays
unchanged when another legitimate runtime is bound. No model process starts;
the report claims neither independent provenance verification nor quality.

The existing hosted `evaluate`/`session` operations compare Q8_0 and Q4_K_M
with a fixed voice description; they do not produce this adapter comparison.
The remaining capture work needs a source-bound native prepared helper that
holds the exact model/adapter files, collects both arms for both requests with
the same fixed seed, sampler, threads and reference conditioning, binds
original Design-reference PCM identities across the arms, and retains complete
WAVs and process teardown. The Rust TTS library already exposes the Design
PCM observer through `Synthesizer::synthesize_stream_observed_cancellable`.
Use a fresh, predeclared bounded owner workload only after a conservative
whole-work estimate and power/cleanup admission; otherwise use the owning
hosted lane. No existing single-order quantization capture substitutes for
these four clips, and no live evaluation is authorized by producing this plan.
Promotion requires the
[mechanical and agent-decidable gate protocol](../../docs/validation.md#mechanical-and-agent-decidable-gates):
two independent audio-capable agent assessments with reversed arm order,
qualified review admission, and both assessments passing. The single-review
listening scorer and this plan do not establish a promotion verdict.

Pass `{"operation":"tts-edit-listening","captures":{"path":"…","sha256":"…"},"review":{"path":"…","sha256":"…"}}`
to `bonsai-tools speech-evaluation`. Freeze the capture manifest before
unblinding. Give the independent audio-capable agent the requested text and
voice design with clips identified only by request and WAV hashes. Retain the
original samples, playback order, and the agent's frozen review.

The schema-1 capture manifest names `executableSha256`, `modelSetSha256`
(the pinned talker, Base and codec identities), `settingsSha256` (including seed,
sampler and threads), the candidate's `adapterSha256`, its effective `adapterScale`,
and `sampleRate` (24000 or 48000). Its `pairs` array contains 1–32 distinct
text/voice designs. Each pair names `requestSha256`, `textSha256`,
`voiceDescriptionSha256` and the original and edited WAV file pins under
`original` and `edited`. The two arms share all request and runtime settings
apart from the adapter. Each pin identifies an absolute path and exact SHA-256.

The schema-1 review names the `listener`, `playbackDevice` and `playbackLevel`.
In listening order, record one `observations` entry for each request/WAV digest
pair with `requestSha256`, `wavSha256`, `dropouts`, `missingWords`,
`truncated` and `ratings`. Each of the six ratings (`designAdherence`,
`intelligibility`, `voiceConsistency`, `pronunciation`, `prosody` and
`continuity`) has a 0–4 `score` and a concise `reason`. Identical WAVs for the
same request share one observation. The command verifies the named WAV bytes,
rejects missing or extra observations and reports each pair's change in
design adherence, the dimension floors and any reported defects. Preserve
losing pairs and ties. Verify held-out coverage and qualify independent audio
assessment separately. [Listening rubric](../../docs/daily-use-review.md#speech-listening-packet)

For an additional held-out edit screen, include the independently frozen
`assessment` file pin. This schema-1 plan repeats the profile fields and
`sampleRate` from the capture manifest, but its `pairs` contain only
`requestSha256`, `voiceDescriptionSha256` and `textSha256`. The independent
review must then additionally contain `capturesSha256`, with the exact
unblinded capture manifest's digest, and `assessmentSha256` with the original
frozen assessment's digest. The assessment binds the exact
denominator and requires at least two distinct texts and voice designs.
Different texts cannot reuse the same WAV or decoded PCM. The conservative
`heldOutScreenPassed` screen requires a design adherence improvement on at
least one pair, no design regression, every edited dimension at least 3
and no lower than its baseline score, and no edited dropouts, missing words
or truncation. A failure retains the pair-level outcomes; when the plan is
absent, the screen verdict is null and only descriptive scores are returned.
The scorer cannot independently verify blinding, content disjointness,
agent-rating accuracy or producer provenance; those remain required before
qualification.

## Hexagon preparation and bounded device probes

`hexagon-tools` owns preparation and probe lifetimes. Hosted-only
`build-dispatch`, `build-packed-artifact` and `sdk-inventory` requests take
`repositoryDirectory` and a new external `outputDirectory`; the extractor also
takes `ggufSourceDirectory`. They retain exact source/tool/lock/run identities
and never load device code or admit profiles.

`preflight` takes optional `packagePath`/new `outputPath` and `maximumSeconds`
(5..300). The Rust worker inventories present SetupAPI ComputeAccelerator devices
and bounded top-level package files. Signature failures remain unverified.

`device` takes a `request` object with `kind` (`dispatch`, `session`, `compute`,
`projection`),
`repositoryDirectory`, `packageDirectory`, `fixtureDirectory`, `outputDirectory`,
`signtoolPath`, `expectedRunnerRevision` and `maximumSeconds` (1..240). Session
accepts `referenceInitialization`; compute accepts one `case`: `F32`, `GuardedQ2`,
`F32NoBlock` or `GuardedQ2NoBlock`. Projection requires an external
`projectionRequestFile` under the
[original-projection contract](../hexagon/packed-projection.md#artifact-bound-signed-projection-diagnostic)
.
The native supervisor reserves 75 seconds for owned cleanup, verifies every
pinned file and catalog member, retains immutable input handles through child
exit, and records only fixed entered-stage markers. Windows verifies the observed
DriverStore signer's trust and publisher.
Same-run artifact provenance remains the caller's responsibility. These fixed
device probes change no OS trust, install no driver and load no model; their
results do not qualify Bonsai inference.
All setup/intake/execution/cleanup shares the owner's five-minute total budget.
Offline `hexagon-policy` plans and evidence validators remain available.
The separate [`model-device` operation](../hexagon/model-probe.md) runs the bounded
actual-model diagnostic; its inputs, snapshot limits and evidence scope differ
from these fixed device probes.

## Practical compressed-KV review

`kv-promotion` is an offline plan/review command for the selected-device
[compressed-KV development promotion](../../docs/quantized-kv.md). It never starts a
model, changes the runtime pin or enables compression. It accepts approximate
answer equivalence; exact FP16 answers/logits are not required. A result of
`packet-gates-met` means the supplied packet meets the offline threshold and
integrity checks, not source, device or release qualification. Missing or
unresolved review/timing returns `pending`, while failing mandatory checks
return `no-go`.

First freeze a `declaration` with `identities`, concrete `candidateAuthorId` and
`captureProducerId`, and exactly three ordered `workloads`. All names below are
case-sensitive JSON fields:

- `identities`: full lowercase `runnerRevision` and `prismRevision` Git commits;
  lowercase SHA-256 `runtimeSha256`, `modelSha256`,
  `templateSha256`, `codecIdentity` and `samplerSha256`; concrete
  `compilerIdentity`, unique `deviceIdentity`, observed `processorName`,
  `driverIdentity` and `projectionBackend`; `seed: 42`,
  `contextTokens: 8192`, declared `maxCompletionTokens` in 1..4096 and
  `rowWorkers` of 1, 4, 8 or 12. `codecIdentity` hashes the complete reviewed codec
  numerical/layout descriptor. `samplerSha256` hashes the complete sampler
  settings. Runtime digest identifies the actual executable used by both arms.
  `modelSha256` must match the active Bonsai 2.5 PQ2 lock. Declare
  `adapterProfile: "adapter-free"` with null `adapterSha256` and `adapterScale`,
  or separately declare `adapterProfile: "daisyrose"` with its exact verified
  digest and configured scale from the DaisyRose lock.
- Each workload: `id`, `promptSha256` over exact UTF-8 prompt bytes,
  `rubricSha256` over the independently frozen anchored 1..5 usefulness rubric,
  and an array
  `objectiveChecks` of unique predefined check labels. The IDs, in order, are
  `deep-retrieval`, `instructions`, `creative-continuation`.

Useful initial held-out tasks are below. Finalize their exact text, objective
checks, padding, sampler settings and token budget **before** requesting a plan.
Do not tune them after seeing candidate answers. Use a source-bound native token
count to make the deep task occupy at least 7,168 tokens while preserving its
reply reservation inside 8,192; an approximate character count is insufficient.
Count preparation and both comparison arms against the same declared workload.

| Task | Suggested prompt and objective checks |
| --- | --- |
| `deep-retrieval` | Place `The sealed archive access phrase is amber heron 47.` near the start of a fixed, unrelated numbered manifest. Put `The night ferry leaves pier nine at 06:40.` near its end. Ask for the phrase and ferry departure without adding facts. Declare both exact retrieval checks. Freeze all padding before capture. |
| `instructions` | `Return exactly three numbered steps for safely restoring a mistakenly deleted local text file. Do not propose downloading software, running commands, or changing another file. State uncertainty where recovery is not guaranteed.` Check three steps, useful recovery advice, stated uncertainty and all restrictions. |
| `creative-continuation` | `Mara cannot swim. The town's only bridge washed away yesterday. Her brother is waiting across the river with a lantern. Continue this scene in 150 words or fewer, preserve those facts, and end with a question spoken by Mara.` Check canon, length, speaker/question and coherent useful continuation. |

The protocol uses the existing common JSON entry point:

```powershell
# $declaration contains the frozen fields above; retain this exact declaration.
$planRequest = @{ operation = 'plan'; declaration = $declaration }
$plan = (& $bonsai kv-promotion --json ($planRequest | ConvertTo-Json -Depth 30 -Compress)) | ConvertFrom-Json
# Store $plan before capture. No capture or default change happens here.
```

The emitted policy fixes K4/V4 (`rsq4`) against FP16, at least 65% lower deep-task
peak KV bytes including scales, at least 128 MiB lower deep-task whole-process
peak private bytes, no individual usefulness drop over one point, and no average
drop over half a point on a blind independent 1..5 rubric; three means usable
and both arms must reach it. Both independent assessments must meet the
individual and mean thresholds and agree on material defects. Every objective check
must pass in both arms; a failing baseline needs investigation rather than a
candidate pass. A qualified complete-task latency regression above 10% is a no-go;
no speedup or energy saving is required.

Prepare two label-free packets in opposite answer order for each workload using
`blind-packet` with a `packet` object containing `planSha256`, `workloadId`,
exact `prompt`, `rubricSha256`, and two ordered `answers` records with
`answer` and `answerSha256`. The returned `blindPacketSha256` covers that
complete packet. Provide each isolated reviewer their own packet and the
exact independently frozen rubric, but no arm mapping, author, prior verdict
or performance information. Keep the mapping private until assessments are
frozen.

A frozen assessment contains the following fields:

- `reviewMethod`: `independent-agent`, a concrete
  `reviewerId` distinct from the author, producer and other reviewer, nullable
  `reviewerModel` and `reviewerConfigurationSha256` (retain when available).
- `rubricSha256`, `blindPacketSha256`, and two `answers` entries in the
  order of that packet, each with `answerSha256` and a `judgment` object.
- A scored judgment has `status: "scored"`, integer `usefulness` in 1..5,
  `materialDefect` (a material factual, task or canon failure),
  `observation` (the criterion-specific explanation), and an exact
  nonempty `supportingPassage` from the answer. An abstention has
  `status: "abstained"` and a concrete `reason`.

Use `review-identity` with the `assessment` object to freeze its
`decisionSha256` before revealing the arm mapping. Retain the packet,
assessment, independent decision/packet pins and private unblinding mapping.
Use the same pair of independent reviewers across the three tasks and the
[gate decision protocol](../../docs/validation.md#mechanical-and-agent-decidable-gates).

A `review` request has the same `declaration`, independent `reviewPins` and an
`evidence` object:

- `planSha256`: the emitted plan digest. `controls`: booleans `exactPackedRestore`,
  `cancellationRecovery`, `editedPrefixRecovery`, `adapterScaleRecovery`,
  `explicitF16Rollback`, `ownedCleanup`, `noFullHistoryMirror`, and
  `comparableWholeTaskMemoryCoverage`, all attested against this candidate. Coverage includes
  startup, the complete request and retained checkpoint/restore overhead.
- `pairs`: exactly three records in declaration order, each with `id`, exact
  `prompt`, `baseline`, `candidate`, `quality` and `objectiveChecks`.
- Each arm: the complete declared `identities`; `kvCache` (`f16` or `rsq4`);
actual distinct raw `graphIdentity` including its matching `kv-f16` or `kv-rsq4` marker;
`inputTokens`,
  `generatedTokens`, `occupiedTokens`; `complete: true`; full UTF-8 `answer` and
  matching `answerSha256`; complete-task `peakPrivateBytes`, `peakKvBytes`; equal
  `kvObservationTokens` at the measured cache position (at least 7,168 for the deep task), and
  `extraFailedOrRetriedRequests: 0`;
  optional `endToEndMilliseconds`; `powerBefore`, `powerAfter`, and
  `uninterruptedPowerObserved`. Power objects contain nullable `acConnected`,
  `batterySaver`, `batteryPercent`. Use explicit null for unavailable observations.
  Occupancy allows the final sampled token to remain unconsumed. Both arms use
  identical input counts and the same predeclared output limit, with that limit and the 64-token
  reserve fitting inside 8K. Cache memory is compared at the same observed position; natural
  answer lengths may differ.
- `quality`: the two frozen assessments in a consistent reviewer order
  across workloads. Retain available partial assessments without fabricating
  missing scores; these cannot establish a passing review.
- `objectiveChecks`: records with `id`, `baselinePassed`, `candidatePassed`, in
  the declaration's exact order. Record losing results instead of dropping them.

`reviewPins` is a three-element array in declaration order, each element
containing the independently retained pin records aligned with that pair's
assessments: `decisionSha256`, `blindPacketSha256`, and the unblinded
`firstArm` (`baseline` or `candidate`). The two assessments must have opposite
arm order. Do not recompute expected pins from mutable evidence at score time.

```powershell
$reviewRequest = @{ operation = 'review'; declaration = $declaration; evidence = $evidence; reviewPins = $independentReviewPins }
$reviewRequest | ConvertTo-Json -Depth 40 | & $bonsai kv-promotion --request -
```

The scorer recomputes prompt, complete-answer, packet and decision digests and
binds the rubric and supporting passages to those answer bytes. It rejects
mismatched identities, missing or partial captured answers, altered checks,
duplicate reviewers, repeated order or changed decision pins. Preserve the
request containing those exact bytes as the
replay input, plus the concise result; neither a bare hash nor the result alone
can replace it. Observations and reviewer identity still need independent review:
this command cannot authenticate attestations or prove trial provenance.

Qualify admission and independent replay against known passes, failures and
counterexamples before relying on the reported threshold verdicts. The original
evaluator and evidence remain bound to their producing revision for historical
replay; this schema does not reinterpret archived review receipts.

Timing is qualified only with known matching AC/battery-saver observations and
attested uninterrupted observation across both arms. Equal endpoints alone are
insufficient. Unknown or mismatched power leaves timing unqualified, while valid
capacity/quality evidence remains available. Capacity-led usability stays
pending until eligible direct responsiveness observations meet independently
declared absolute limits. The offline scorer cannot establish that distinct
absolute responsiveness verdict in the absence of those observations.
X1 and X2 results stay separate. Retain FP16 recovery, the fixed 8K limit and
existing admission reserves. Full release and hosted gates remain independent.

The contributor-only `bonsai-assets icons --assets DIRECTORY` command regenerates
`bonsai.ico` and `bonsai.png` from `bonsai.svg`. `scripts/Update-ApplicationIcon.ps1`
only forwards to that Rust binary. The bounded SVG subset supports the native
24-unit two-leaf mark, its green fill/stroke, absolute moves/cubic curves and
closed paths; unsupported geometry fails visibly. Rust owns four-times
supersampling, PNG compression/checksums and all seven ICO frames (16, 24, 32,
48, 64, 128 and 256 pixels). Regeneration is explicit; normal builds embed the
reviewed committed assets without rewriting them.

`bonsai-tools release-tool --request -` owns contributor release assets, locked
notice-source selection and immutable GitHub fallback checks, resumable
publication and command/cleanup policy. The release PowerShell files forward
requests or compose Cargo metadata/notice rendering. Release command children use
the native kill-on-close Job owner, with bounded UTF-8 output and separate error
streams. Local commands retain their declared allowance; exact hosted release
builds retain GitHub's execution cap. Cleanup admits one exact private directory,
rejects redirected entries and retries only Windows sharing/lock failures within
its original allowance. Failed/ambiguous remote mutations are read back once,
never repeated automatically; completed publications only verify exact metadata,
assets and source tags. No release command runs merely by importing an adapter.

`BONSAI_TOOLS_PATH` selects a checked prebuilt tool for release adapters. A
contributor invocation without it bootstraps the pinned workspace command through
Cargo. This fallback belongs to source tooling; device qualification launchers
continue to require prebuilt source-bound helpers. The release identity check in
`bonsai-ci release-validate` validates workspace version, tag, checkout and
remote release collisions after CI bootstrap.

`release-package` owns hosted five-lane receipt intake, portable bundle assembly,
release manifests/checksums and model-free executable smoke. The smoke command
checks the ARM64 PE32+ GUI subsystem before launching the image, then runs the
bundle's extraction command and the extracted maintenance executable's installed
inventory check in native owned Jobs. Its receipt requires confirmed extraction
cleanup and leaves model and clean-machine acceptance pending. Packaging and
smoke PowerShell scripts only forward parameters; native package commands are
called directly from Rust without a shell round trip.

Hosted packaging compares the complete provisioning lock from the reviewed
checkout against the extracted launcher's `CompiledInferenceLockSha256`. Its
SHA-256 uses UTF-8 with CRLF converted to LF. Standalone `executable-smoke`
accepts an optional `inferenceLockSha256` for releases that advertise it.
The receipt's `verifiedInferenceLockSha256` is null when that check is omitted.

Its `source-build` operation reads the selected checkout's workspace version and
compiler pin, observes the Git revision, builds the GUI launcher and native
companions, collects notices and creates the executable. The PowerShell source
entry retains only compiler selection/bootstrap and argument forwarding. Native
orchestration preserves the data-folder default and explicit/environment Cargo
cache choices; the package version comes from the requested checkout rather than
the already-running helper. `collect-notices` uses the shared Rust provenance,
source selection and blob checks with direct read-only `gh` transport and a
per-invocation immutable-source cache. Neither path calls PowerShell from Rust.
