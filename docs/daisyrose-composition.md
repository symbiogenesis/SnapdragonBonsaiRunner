# DaisyRose-27B adapter composition

This contract covers offline extraction and evaluation of a **DaisyRose-27B**
adapter for coding, reasoning, and instruction following. Current Runner
qualification uses **Ternary Bonsai 2.5 27B**. The original Swift-Bonsai-2 and
Orca screens are historical controls with separate model and adapter identities.
For new acceptance use the [mechanical and agent-decidable gates](validation.md#mechanical-and-agent-decidable-gates)
without changing the DR-G2 thresholds, capture controls or historical verdicts.

1. Extract the pure-Rust Rademacher-null + Gavish–Donoho spectral-denoised
   multi-rank F16 LoRA (`export-denoised`) and stack it on the selected immutable
   base.
2. Screen that unedited stacked adapter empirically via `DR-G2`. If it passes
   all four gates as-is, skip weight editing and advance straight to `DR-C1` /
   `DR-C2`.
3. Consider pure-Rust **direct weight editing** (`DR-W1`) after a diagnosed
   `DR-G2` loss on the selected profile. Keep the packed ternary base and
   `npu-friendly` envelope fixed while editing the floating-point multi-rank
   LoRA `(A, B)` factors.

Pinned components:

1. **DaisyRose-27B** (`RadixArk/DaisyRose-27B`, revision
   `64a4ec665091bb0c1931babce4e97e686eef3c5c`, Apache-2.0): pure-RL
   post-trained derivative of `Qwen/Qwen3.8-27B` (`qwen35`) bringing major
   coding, tool-use, long-horizon reasoning, and instruction-following gains.
2. **Bonsai** (`PQ2_0` / `PTQ1_0` immutable packed 1.58-bit ternary base,
   `~5.95–7.21 GiB`): preserves compact laptop footprint, Hadamard-folded
   ternary kernels, and Hexagon NPU fused `external_ffn_swiglu` /
   `external_ffn_chain` execution.
3. **Historical Swift control** (`ukisai/Swift-Bonsai-2-GGUF`, revision
   `a3bdac086bbb6b04d87d0108d18943b5f63868f7`): preserves anti-overthinking /
   cognitive-loop suppression (`~39.8%` fewer thinking tokens) and orthogonal
   stacking with the pinned Orca abliteration rank-1 adapter (`scale 1.3`).

## Closed no-go routes and physical constraints

- **Direct ternary weight merging is a hard no-go**: `DR1` established that
  `ΔW_DaisyRose` has `maxAbsDelta <= 2^-13` (`~1.22e-4`, relative Frobenius
  delta `0.08%–0.19%`), whereas `PQ2_0` group scales are `s_g ~ 0.015–0.030`
  (`~1,000x` larger than the RL weight delta). Adding `ΔW` in Hadamard space
  and re-rounding trits either flips zero trits or injects `~1,000x` noise.
- **Raw BF16 SVD task-vector LoRA (`DR1`) is closed no-go**: As documented in the
  [Gate 1 audit summary](evidence/daisyrose-task-vector-audit.md), raw BF16
  rank-32 SVD captured only `E(32) = 14.26%` (`< 50%`) because `23.5%–38.9%`
  of coefficients shifted by 1 BF16 ULP, burying coherent spikes inside an
  isotropic Marchenko–Pastur bulk (`~70–85%` of raw diff Frobenius energy).
- **Three-model logit ensembling is out of scope**: Running full-precision
  `DaisyRose-27B` alongside `Swift-Bonsai-2` violates the laptop memory budget;
  quantized `DaisyRose-27B` stays separate under the high-RAM reference boundary
  in [model selection](model-selection.md#selection-boundary).
- **Full-on retraining / external GPU OPD (`Track B` / `DR-B1`) is retired / out of scope**:
  No external GPU training, rollout distillation, or gradient fine-tuning will
  be run for DaisyRose composition.

## Staged NPU-friendly target envelopes

All candidate LoRA targets exclude the 48 `ssm_out.weight` tensors until `P1`
resolves Swift's `prism.hadamard.gdn_v_grouped=true` channel order in
[Swift LoRA](swift-lora.md#structural-compatibility-and-unresolved-basis), and
omit `token_embd.weight` unless explicitly qualified later:

| Envelope | Target sites | Count | F16 MiB / rank | `r = 16` F16 | `r = 32` F16 | Hexagon NPU FFN chains |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `residual-writers` (Stage 1A) | `64× ffn_down` + `16× attn_output` | 80 | `3.09375` | `49.50 MiB` | `99.00 MiB` | All 64 intact |
| `npu-friendly` (Stage 1B, default) | `64× ffn_down` + `16× {attn_q, attn_k, attn_v, attn_output}` | 128 | `4.00000` | `64.00 MiB` | `128.00 MiB` | All 64 intact |
| `full-linear` (Stage 2, fallback) | `64× {ffn_gate, ffn_up, ffn_down}` + `16× {attn_q, attn_k, attn_v, attn_output}` | 256 | `9.50000` | `152.00 MiB` | `304.00 MiB` | Fused NPU FFN off when enabled |

Notes:
- `ffn_down` has shape `[17408, 5120]` (`64` layers), `attn_output` is `[6144, 5120]`,
  `attn_q` is `[12288, 5120]`, and `attn_k`/`attn_v` are `[1024, 5120]` (`16`
  full-attention layers at `(layer + 1) % 4 == 0`), matching `qwen35` metadata in
  [swift.metadata.json](../config/swift.metadata.json).
- Leaving `ffn_gate` and `ffn_up` untouched under `residual-writers` and
  `npu-friendly` preserves Prism's fused NPU `external_ffn_swiglu` execution
  across all 64 Swift layers (`adapter_affects_any`).
- Full-attention `attn_q`/`attn_k`/`attn_v` run on CPU/attention paths and
  enable steering what full-attention heads attend to, at only `+0.90625 MiB/rank`
  above `residual-writers`. Meanwhile [Who Asks, Who Answers](research-register.md#hybrid-gated-deltanet-full-attention-and-multimodal-efficiency)
  (`arXiv:2611.01909`) shows hybrid GDN blocks construct retrieval queries for downstream softmax
  attention, elevating the value of resolving `P1` to unlock selective `ssm_out` LoRA sites;
  for multimodal `mmproj` runs, apply [Selective-RL](research-register.md#qwen38-27b-adapters-surgical-abliteration-weight-editing-and-low-bit-recovery)
  (`arXiv:2610.08659`) visual-preservation checks across `DR-G2`/`DR-W1`.

## Zero-retraining composition strategy

### Stage 1 (`DR-E1`): Zero-retraining spectral-denoised extraction & direct stacking

`DR-A1` isolated genuine low-rank coherent spikes above the BF16 1-ULP
quantization bulk by calibrating empirically against a Rademacher sign-flip null
and denoising via **Gavish–Donoho (2017) Frobenius-optimal singular value
shrinkage**:

1. **Rademacher sign-flip null bulk calibration**: For each `ΔW` matrix, apply
   deterministic random ±1 entrywise signs without allocating a second matrix
   and estimate the top singular value `σ_null` of the sign-flipped matrix. Sign
   flipping destroys coherent rank-1..r structure while preserving entrywise
   heteroscedastic BF16 ULP noise variance row/column-wise.
2. **Spike-deflated effective bulk edge**: Iterate 3 fixed-point passes separating
   spike energy `sum_{i < r} σ_i^2` from residual bulk variance, scaling
   `σ_null` by `sqrt(bulk_energy / total_energy)` and taking the max against the
   isotropic Marchenko–Pastur upper edge `σ_+ = σ_bulk * (sqrt(m) + sqrt(n))`.
3. **Gavish–Donoho optimal shrinkage**: Map `y_i = (σ_i / bulk_edge) * (1 + sqrt(β))`
   with `β = min(m, n) / max(m, n)`, hard-threshold `y_i <= 1 + sqrt(β)`, and
   shrink surviving spikes by
   `η_F*(y_i; β) = sqrt((y_i^2 - β - 1)^2 - 4β) / (y_i * (1 + sqrt(β))) * bulk_edge`.
   For `export-denoised` gain sensitivity testing, `scope.shrinkageMode` selects
   `"gavish-donoho"` (default), `"unshrunk"`, or `"blended"` (interpolating
   `(1 - alpha) * sigma + alpha * shrunk` via `scope.shrinkageBlend` in
   `0.0..=1.0`, recorded in GGUF metadata `bonsai.composition.shrinkage_mode`).
4. **Tail saturation guard**: If `σ_k > effective_bulk_edge` at the maximum
   sketch rank (`tailSaturated = true`), the spectrum has a power-law tail
   extending beyond the truncated rank rather than an isolated finite-rank spike
   set.
5. **Empirical `DR-A1` signal and policy update**: The November 19, 2026
   `DR-A1` probe ([spectral-denoising audit](evidence/daisyrose-spectral-denoising-audit.md))
   measured **81.98%** BF16 bulk energy and genuine **6.75x** mean /
   **14.92x** peak coherent spikes (`E_denoised(16) = 69.21%`,
   `E_denoised(32) = 85.27%`), with `13/16` audited matrices above the bulk
   edge at rank 64. The owner superseded the earlier `DR-A1` policy stop on
   standalone zero-retraining export in favor of empirically testing the full
   64-layer (`128`-pair `npu-friendly`) denoised F16 LoRA (`r = 16`, `64 MiB`;
   optional `r = 32`, `128 MiB`) stacked directly on top of `Swift-Bonsai-2` +
   pinned Orca `1.3`.
6. **Operational extraction bound**: Streaming all `128` `npu-friendly` BF16
   tensors across both models transfers `29,527,900,160` bytes (`27.50 GiB`,
   `13.75 GiB` per model). Keep offline extraction (`local-directories` over
   pre-fetched safetensors shards, a dedicated `export-denoised` pass decoupled
   from inference timers, or layer-chunked extraction joined via pure-Rust
   `merge-adapters` if live Hugging Face Range I/O exceeds
   `controls.timeBudgetSeconds <= 900`) strictly separate from owner-device
   inference qualification clocks.

### Stage 2 (`DR-G2`): Direct-stack empirical screen ("plop and test")

1. Verify the extracted full 64-layer GGUF via `bonsai-tools lora-diff-audit`
   `operation: "verify-adapter"`.
2. Compare the LoRA on the selected base across a scale grid starting at `0.0`.
   New screens default to Bonsai 2.5 PQ2 with an adapter-free baseline. The
   historical Swift screens stacked DaisyRose over Orca at `1.3`.
   The prepared short-answer qualification uses `[0.0, 1.0]`. `dr-g2-plan`,
   `dr-g2-capture`, and `dr-g2-score` accept any strictly increasing grid in
   `[0.0, 2.0]`, and scales `> 1.0` are directly relevant given
   `relDelta ~ 0.0005–0.0018` and Gavish–Donoho shrinkage.
   - **Native sleep-inhibited capture (`dr-g2-capture`):** Spawns two owned
     `prism-inference-server` child Jobs (`Server A` baseline vs `Server B`
     with `--daisyrose-lora`, `--daisyrose-lora-bytes`, and
     `--daisyrose-lora-sha256`) on numeric loopback while acquiring
     `bonsai_windows_process::SystemAwakeGuard` (a `!Send + !Sync` thread-local
     RAII wrapper around `SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)`
     restored to `ES_CONTINUOUS` on drop) so idle Windows suspend cannot abort
     multi-category captures (`sleepInhibitionActive: true`), recording overall
     and per-arm `GetSystemPowerStatus` snapshots (`armPowerObservations`),
     `thinkingTokens`, `hit4096Truncation`, `detect_repetition_loop`
     (`loopDetected`), `DrG2Evidence` (`outputPath`), and optional
     `responsesOutputPath`.
     Each scored text pair records whether both arms returned a final answer
     and stopped. A length limit, missing answer or unconfirmed stop makes the
     capture incomplete and fails scoring. The deliberately bounded zero-scale
     identity control remains a digest comparison. Verified archival evidence
     can be replayed with its original schema-1 fields.
   - **Independent blinded review (`dr-g2-blind-packet` / `dr-g2-apply-reviews`):**
     For the prepared active-PQ2 short-answer screen, generate a salt-randomized
     packet and a private integrity-hashed key. Give two independent agents
     the frozen source-bound rubric and packet in opposite arm order. Freeze
     both reasoned criterion-level reviews before key access. Apply them
     through `applyConfig.agentReviews` using independent content and source
     pins, producing schema-2 scored evidence. Qualify this admission and the
     review procedure in their owning lanes before using the verdict for
     enablement. Missing, changed, incomplete or disagreed reviews cannot pass.
   - `dr-g2-plan` (`screenConfig`), `dr-g2-capture` (`captureConfig`), and
     `generate-lock` default to `baseModel: "bonsai-2.5-pq2"`. Set `baseModel`
     explicitly for Bonsai 2.5 PTQ1 or one of the three NariQ packings. The
     default baseline records `orcaAdapterSha256: null` and `orcaScale: 0.0`.
     A future multimodal admission must independently qualify
     `includeMultimodalChecks: true` / `multimodalPrompts`
     (`MultimodalPromptPair` carrying `imageSha256` and
     `visualGroundingPreserved` under a `>= 3.0` median/floor
     `multimodalPreservation` gate).
3. Score fail-closed with `dr-g2-score` (`trainingPromptSha256s: []` for the
   unedited extraction).
4. **Branching decision**:
   - If the unedited direct stack passes all four `DR-G2` gates (plus
     `multimodalPreservation` when enabled), **skip `DR-W1`** and advance
     directly to `DR-C1` / `DR-C2`.
   - If it fails, record the affected categories, prompts and failure modes
     before considering `DR-W1`.

### Ternary Bonsai 2.5 27B + DaisyRose-27B composition

The parent composition uses `Ternary-Bonsai-2.5-27B-PQ2_0.gguf` and the
locally verified F16 rank-16, 128-target adapter at scale `1.0`. The
[adapter lock](../config/daisyrose-lora.lock.json) binds the exact PQ2 digest.
The shared `qwen35` geometry and target shapes admit this candidate for writer
basis and runtime qualification. Bind the active writer basis and the A-factor
transforms to the exact PQ2 and parent factor identities in `DR-C1`.
The grouped `ssm_out` writers covered by [P1](adapter-public-reference.md) are
outside this adapter's target envelope.

Static real-artifact verification (`bonsai-tools native-reference`
`operation: "daisyrose-writer-basis"`, Runner `d1044b38`, prebuilt
`bonsai-tools.exe` `14,875,136` bytes, SHA-256 `834ffe7ea833308671abd575d41a8dcad0f12fbd736f6ef381b67c382c87a73b`,
`4.216 s` within a predeclared `120 s` static diagnostic estimate / `300 s`
ceiling, AC online `100%`, `batterySaverOn: false` before and after; continuous
mid-run power stability unproven) returned `status: "passed-static-writer-basis-check"`
(`staticBasisAndLineageVerified: true`) against `Ternary-Bonsai-2.5-27B-PQ2_0.gguf`
(`7,253,354,848` B, SHA-256 `103a11c9...`) and `daisyrose-npu-r16-drw1.gguf`
(`66,930,944` B, SHA-256 `ba307a5f...`, `adapterAlpha: 16.0`,
`configuredScale: 1.0`, `configuredScaleBits: "3f800000"`). The base header
confirmed `prism.hadamard.version = 1`, `blockSize = 1024`,
`transform = "normalized-sylvester-walsh-hadamard"`,
`axis = "input-last-dimension"`, `signMode = "explicit"`,
`signWidths = [5120, 6144, 17408]`, `gdnVGrouped = true`, `tiedOutput = false`,
`foldedWeightCount = 401`, and `inverseWeightNames = ["token_embd.weight"]`.
All five NPU-friendly families (`ffn_down` 64 sites at rank `16`, `attn_q` 16 at
rank `16`, `attn_k` 16 at rank `16`, `attn_v` 16 at rank `7..16`, `attn_output`
16 at rank `16`) passed with `zeroScaleBitExact: true`, `allFinite: true`,
`inverseOutputCount: 0`, `nonzeroSiteCount == siteCount`, and
`maxBasisRoundtripError: 0.0`; `bonsai.composition.*` lineage recorded
`RadixArk/DaisyRose-27B` (`64a4ec66...`) minus `Qwen/Qwen3.8-27B` (`37561816...`),
shared index `77042094...`, `merged_chunks = "8"` (`rademacher-null-gavish-donoho-v1`),
edit parent `8820b56a...`, and `edit_method = "algebraic-multi-rank-edit-v1"`.
Qualification limits remain open as reported: `writerBasisQualified: false`,
`livePrismRuntimeParityQualified: false` on pinned Prism `0.1.47` (`147f101`) —
synthetic 5-family Hadamard writer-basis, 4-layer graph parity/rollback, external
FFN fusion (`external_ffn_chain` / `external_ffn_swiglu`), `OwnedCompositeProjectionExecutor`,
and `bonsai-adreno-vulkan` upload/scratch/identity tests
(`multi_rank_writer_basis_uses_unrotated_activations_across_all_five_npu_friendly_families`
at `2fed2d6`,
`five_family_hadamard_four_layer_graph_preserves_zero_state_identity_and_rollback`
at `71141ef`,
`five_family_hadamard_external_ffn_fusion_preserves_chain_swiglu_and_rollback`
at `9b906c0`,
`composite_routes_five_family_hadamard_multi_rank_ffn_chain_and_swiglu`
at `3d1da6f`, and
`five_family_hadamard_npu_friendly_adapter_prepares_bytes_scratch_and_identities`
at `72a0357`) landed on `..\prism-inference` `main` ahead of `0.1.47` —
`defaultMayChange: false`, and owner-operated `foundation.yml`
`prepare_daisyrose_checker: true` -> `daisyrose-cpu-capture`,
`bonsai25-pq2-daisyrose-row4`, packaged `DR-C2` device runs, and independent
objective and independent agent `DR-G2` rubric scoring (after recovering or
predeclaring the exclusion inventory)
remain pending.

A follow-up AC real-artifact run with `"donorProvenance": {"kind": "pinned-daisyrose", "timeBudgetSeconds": 120}`
(Runner `36560b2a`, prebuilt `bonsai-tools.exe` `14,912,512` bytes, SHA-256
`d0f8382f625110caa2d0d096c10dc1cdc6db6b0b6002985268c8ce820b233e62`, `16.334 s`
within the predeclared `120 s` estimate / `300 s` ceiling, AC online `99%`,
`batterySaverOn: false` before and after; continuous mid-run power stability
unproven) returned `status: "passed-static-writer-basis-check"` with
`staticBasisAndLineageVerified: true` and `donorTensorProvenanceVerified: true`:
it verified both `model.safetensors.index.json` digests (`77042094...`) and
all `128/128` NPU-friendly BF16 transposed `[out_features, in_features]`
descriptors across `16` donor and `16` base shard headers (`261,176` transferred
bytes each, zero weight payloads downloaded; `editParentVerified: false` because
`editParentPath` was not supplied). `writerBasisQualified`,
`livePrismRuntimeParityQualified`, and `defaultMayChange` remain `false`
pending live Prism runtime and `daisyrose-cpu-capture` acceptance.

Each PTQ1 or NariQ screen needs its own compatible adapter and base identity.
Hexagon FFN, Adreno Vulkan, Composite placement and vision each have their own
acceptance gates. See [model selection](model-selection.md#default-native-model-representations).

### Stage 3 (`DR-W1`): Direct weight editing remediation (zero retraining, pure Rust)

Consider this path after diagnosing a `DR-G2` loss on the selected base and
adapter. Edit the floating-point `F16`/`F32` multi-rank GGUF LoRA `(A, B)`
factors in Rust while keeping the exact packed ternary base and `npu-friendly`
envelope fixed. Bind each candidate to its parent factors, writer basis, rank,
targets, scale, digest and diagnostic split. Choose the edit that addresses
the observed failure. See [weight-space programming](weight-space-programming.md).

1. **Algebraic factor & spectral edits (zero activation capture)**:
   - Adjust rank (`r = 16 -> 32`) and shrinkage (`scope.shrinkageMode`:
     `"gavish-donoho"`, `"unshrunk"`, `"blended"` with `scope.shrinkageBlend`,
     plus `scope.minSpikeRatio`) via `export-denoised`.
   - Apply pure-Rust algebraic factor edits via `bonsai-tools lora-diff-audit`
     `operation: "edit-adapter"` (`editConfig` -> `EditAdapterConfig`, which
     renormalizes dual alpha keys `adapter.lora.alpha` and `adapter.lora_alpha`
     to `max_new_rank`, writes `bonsai.composition.edit_parent_sha256` and
     `bonsai.composition.edit_method = "algebraic-multi-rank-edit-v1"`, and
     self-verifies the GGUF via `verify_published_adapter`):
     - **Rank & mode controls:** `targetMaxRank` (`1..=64`), `perSiteRanks`
       (`0..=64`, `0` drops the site), `dropModes` (`0..64`), and `modeWeights`
       (`[0.0, 100.0]`).
     - **Gains, layer masks & `Attention Residuals` depth steering:**
       `globalGain` (`(0.0, 100.0]`), `familyScales` (`ffn_down` vs
       `attn_q`/`attn_k`/`attn_v`/`attn_output`), `layerMin`/`layerMax` (`0..64`),
       sparse per-layer `layerGains` (`0..64` -> `[0.0, 100.0]`), and
       `depthGainStart`/`depthGainEnd` with `depthGainCurve` (`"linear"`,
       `"cosine"`, or `"power"` with `depthGainExponent` in `0.25..=8.0`) to
       attenuate noisy early layers while emphasizing high-SNR late reasoning
       layers such as `blk.63.ffn_down` (`14.92x`) and `blk.63.attn_output`
       (`11.61x`).
     - **Magnitude pruning, norm bounds & `LS-LoRA` site selection:**
       `pruneKeepNumerator`/`pruneKeepDenominator` (`1 <= num <= denom <= 1024`)
       with `pruneTarget` (`"a"`, `"b"`, `"both"`), `minCoeffAbs`,
       `minSiteFrobeniusNorm`/`maxSiteFrobeniusNorm`, and `lsLoraReferenceAdapterPath`
       + `lsLoraMinCosine` (`-1.0..=1.0`) for `LS-LoRA` cosine-similarity filtering.
     - **`CANS` neuron scaling & Orca / `AlphaEdit` subspace orthogonalization:**
       `cansNeuronScales` (per-site input-neuron scales matching `in_features` on
       `A` rows), `orthogonalizeAgainstRankOnePath` (e.g., pinned Orca rank-1 GGUF)
       with `orthogonalizeSide` (`"b"`, `"a"`, `"both"`),
       `orthogonalizeAgainstAdapterPath` (multi-rank reference GGUF) with
       `orthogonalizeAdapterSide` (`"b"`, `"a"`, `"both"`), and
       `alphaEditNullSpaceRidge` (`>= 0.0`) for `AlphaEdit` Tikhonov null-space
       projection; `exportDtype` selects `"f16"` or `"f32"`.
2. **Closed-form activation-guided weight-space edits (pure-Rust linear algebra
   / convex LP on bounded `Swift-Bonsai-2` activations — zero gradient
   retraining)**:
   - Apply equal-byte per-site KL-gap and Softmax-Fisher variable-rank
     reallocation via `operation: "reallocate-ranks"` (`reallocateConfig` ->
     `ReallocateRanksConfig`, following
     [LookAtMyQuant sensitivity allocation](research-register.md#small-edits-around-cheaper-execution)):
     instead of uniform `r = 16` across all 128 `npu-friendly` sites
     (`64 MiB` F16), score each site on disjoint diagnostic splits by isolated /
     leave-one-out KL gap (`KL(all) - KL(site = 0)`) and token-weighted output
     Softmax-Fisher (`E[p_v(1 - p_v)]`), separating Thinking-ON coding/reasoning
     gain from Thinking-OFF creative/Orca drift. Exact multiple-choice knapsack
     selection (`maxPayloadBytes`, `minRank`/`maxRank`, `candidateRanks`,
     `thinkingOffPenaltyWeight`, `siteSensitivities`) reallocates variable per-site
     rank (`r = 0..32`, bounded to `<= 64 MiB` total F16 payload inside
     `npu-friendly` and `MultiRankAdapter`) toward high-SNR late reasoning
     layers while zeroing or trimming noisy or prose-interfering early sites.
     Record all diagnostic prompt digests in `diagnosticPromptSha256s` and
     `trainingPromptSha256s` so final held-out `DR-G2` splits remain untouched.
   - Apply targeted behavioral remediation via `bonsai-tools weight-patch` (PDHG
     sparse LP `u * (v^T * h)` on original-basis activations, compared against a
     constant residual steering baseline `x + β d` per
     [practical investigation order](weight-space-programming.md#practical-investigation-order))
     and fold/append those patches directly into the multi-rank DaisyRose GGUF via
     `operation: "fold-patch"` (`foldPatchConfig` -> `FoldPatchConfig`): accepts
     optional `adapterPath`, `diagnosticPromptSha256s`, `exportDtype`,
     `targetMaxRank` (`1..=64`), `mode` (`"append"` -> `"activation-fold-append-v1"`
     or exact thin-QR + Jacobi-SVD compression `"fold-svd"` ->
     `"activation-fold-svd-v1"`), and `1..=64` `patches` entries (`"weight-patch-file"`
     referencing schema-1 `"experimental-ffn-rank-one-patch"` JSON with `patchPath` /
     optional `patchScale`, or `"inline-rank-one"` with `target`, `a`, `b`, `scale`),
     recording `bonsai.composition.fold_parent_sha256` and
     `bonsai.composition.fold_method`.
   - Apply closed-form Tikhonov ridge manifold realignment via
     `operation: "realign-factors"` (`realignConfig` -> `RealignFactorsConfig`) on
     bounded `Swift-Bonsai-2` hidden-state captures
     (`min ||B (A^T X_swift) - Y_target||_F^2 + λ ||Δ||_F^2`) if the QAT ternary
     manifold gap misaligns or attenuates BF16-extracted factors: solves exact
     Cholesky/Jacobi updates across `1..=16` `sites` (`target` + inline `rows` or
     `rowsPath` up to `48 MiB`, `3..=256` rows with `>= 2` `"fit"` and `>= 1`
     `"development"` rows and disjoint `sampleId`/`groupId`/inputs) using
     `mode` in `"realign-b"` (`"activation-ridge-realign-b-v1"`), `"realign-a"`
     (`"activation-ridge-realign-a-v1"`), or `"alternating-ab"`
     (`"activation-ridge-alternating-ab-v1"` with `alternatingSteps` `1..=6`),
     `ridge` (`1e-8..=1e6`), `timeBudgetMilliseconds` (`1..=30000`),
     `diagnosticPromptSha256s`, `exportDtype`, and fail-closed
     `allowDevelopmentRegression` (default `false` — rejects publication as
     `"development-regression-rejected"` if target-dtype quantization regresses
     development MSE), recording `bonsai.composition.realign_parent_sha256` and
     `bonsai.composition.realign_method`.

**Split discipline and stop criteria**: Any prompts used to diagnose failures or
fit LP/ridge edits must remain strictly disjoint from final held-out `DR-G2`
evaluation prompts (record diagnostic/fit prompt SHA-256 digests in
`trainingPromptSha256s`, and freeze a fresh untouched held-out split before final
scoring if editing after inspecting prior `DR-G2` outputs, per the
[direct-edit evaluation contract](weight-space-programming.md#direct-edit-evaluation-contract)).
Freeze every edited GGUF, verify with `verify-adapter`, and re-score fail-closed
with `dr-g2-score`. If bounded direct weight editing still fails `DR-G2` on
untouched holdouts, record the losing/no-go outcome honestly under
[evidence retention](validation.md#evidence-retention) and keep
`config/daisyrose-lora.lock.json` unpinned (`Ok(None)`).

### Alternative donor classes and low-bit residual adapters

Beyond `DaisyRose-27B` BF16 extraction, three related donor/recovery routes tracked in the
[research register](research-register.md#qwen38-27b-adapters-surgical-abliteration-weight-editing-and-low-bit-recovery)
match `MultiRankAdapter` without retraining Swift's ternary base:

- **Native Thinking-OFF RL LoRAs (`harness-hub`):** Prebuilt rank-32 LoRAs
  (`harness-hub/Qwen3.8-27B-pi-adapted`, `opencode-adapted`, `hermes-adapted`, merged rank-96
  `Qwen3.8-27B-super-adapter`) carry native clean LoRA deltas without BF16 1-ULP bulk noise,
  providing an alternative `npu-friendly` donor source for low-token Thinking-OFF improvements
  subject to revision/license audit and `DR-G2`.
  - **Pure-Rust PEFT importer (`import-peft-lora`):** `peftConfig` (`ImportPeftConfig`)
    imports native PEFT `safetensors` checkpoints directly from
    `peftConfig.source` (`"local-directory"` with `directory`, `license`,
    optional `repository`/`revision`; or `"pinned-huggingface"` with
    `repository`, `revision`, `license`, optional `configFilename` /
    `weightsFilename`). It parses `adapter_config.json` (`peft_type = "LORA"`,
    `r` in `1..=256`, `lora_alpha`, `use_rslora`, rejecting DoRA/`fan_in_fan_out`/bias),
    drops vision/`mmproj`, `ssm_out`, and out-of-envelope tensors
    (`targetEnvelope` in `"residual-writers"`, `"npu-friendly"` default, or
    `"full-linear"`, recording `droppedCounts`), optionally projects out
    rank-1 (`orthogonalizeAgainstRankOnePath`) or multi-rank
    (`orthogonalizeAgainstAdapterPath`) subspaces, compresses sites with
    `r_src > maxRank` (`1..=64`) via exact thin QR + one-sided Hestenes–Jacobi
    SVD (`jacobi_svd_f64`), enforces `maxPayloadBytes`, records
    `bonsai.composition.method = "peft-safetensors-import-v1"` plus donor
    metadata, and self-verifies the published GGUF v3 output.
- **Creative-prose and frontier reasoning distillations:** Community distill donors such as
  `barozp/Qwen3.8-27B-Opus-Distill` and `r0b0tlab/qwen3.8-max-distillation-50k` target
  creative writing and reasoning more directly than pure code-agent RL runs, subject to license
  review, extraction/denoising and `DR-G2` held-out scoring.
  - **Generic Hugging Face diff auditing (`"pinned-huggingface"`):** `plan`,
    `audit`, and `export-denoised` accept `source.kind = "pinned-huggingface"`
    (`candidateRepository`, `candidateRevision`, `candidateLicense`,
    `baseRepository`, `baseRevision`), embedding
    `bonsai.composition.candidate_repo`, `candidate_revision`,
    `candidate_license`, `base_repo`, and `base_revision` in GGUF provenance.
- **Quantization-residual LoRAs (`SVDQuant`, `Recover-LoRA`, `OnQ` / `OnlineQAT`):** Low-rank
  FP16 residual branches trained on student rollouts can target ternary approximation loss rather
  than RL task deltas. **Critical safeguard:** never extract `W_Qwen3.8 - dequant(W_Swift)`
  naively onto `Swift-Bonsai-2`, because that difference partially cancels Swift's merged
  anti-overthinking edit; fit residual adapters against Swift's own rollouts (`OnQ`/`Recover-LoRA`)
  or project updates orthogonal to Swift's anti-overthinking subspace.

### ZwZ2 vision donor screen

ZwZ2-27B-Qwen3.8 is a conditional `DR-Alt` donor for connecting evidence across
regions of one image. The research benchmarks used the older Qwen3.6-based 27B
model. The Qwen3.8 checkpoint uses the same training recipe. Local exact-model
inference, quality and low-rank transfer remain unmeasured.
[Paper](https://arxiv.org/abs/2610.37037) ·
[Pinned Qwen3.8 checkpoint](https://huggingface.co/inclusionAI/ZwZ2-27B-Qwen3.8/tree/9bc0f2dd8b14ed19f3192dd841b5e4306db8d8c0)

1. **Establish the PQ2 image baseline.** During the planned X1/X2 projector
   qualification, use plain PQ2 with the locked projector and Runner's normal
   image path. Freeze representative screenshots, charts, and diagrams where
   answering requires comparing or combining details from distinct regions.
   Verify that the expected evidence is still visible in the normalized PNG
   (longest edge at most 1,280 px). Record the expected answer, supporting
   regions, exact prompt and image digests, and repeatable misses. Use those
   misses to choose the task and keep the cases separate from the final
   held-out set. [Projector qualification](../PLAN.md#actual-model-acceptance) ·
   [Image normalization](ui-architecture.md#speech-input-and-output)

   Run `bonsai-tools zwz2-screen --request ABSOLUTE_JSON_PATH` on the target
   using a source-bound helper. To project total allowance and cleanup reserves
   before running discovery, invoke `operation: "plan-discovery"` (with optional
   profile selection including `single-image-tiled` alongside `single-image`).
   For capture, set `operation` to `discover`, `schemaVersion` to `1` and
   `profile` to `single-image-tiled` or `single-image`. Supply absolute
   `serverPath`, `modelPath`, and `mmprojPath` for the locked Prism server,
   PQ2 and projector, plus
   `estimatedTotalSeconds` for the fixed workload. Optional `serverSha256` must
   match the compiled Prism lock. The default `timeBudgetSeconds` is 300. A
   justified extension requires `budgetReason` and is capped at 900 seconds. For
   an owner clock started before invocation, supply `ownerStartedTick`,
   `ownerStartedUtc`, `ownerClockFrequency`, and any earlier
   `workDeadlineTick`.

   The helper records available physical memory in `memoryBeforeIntake` before
   reading the image cases, PQ2 weights or projector. Discovery stops there if
   the fixed workload does not fit. After verifying the inputs, the helper takes
   a fresh `memoryAdmission` snapshot immediately before server launch. Both
   observations include the required footprint and its component reserves.
   Untiled schema-2 discovery receipts use Prism's minimum 4,352-token context
   (`17,616,429,056` bytes before intake and `17,347,993,600` bytes at launch,
   the `256 MiB` startup reserve difference, with both checks including the
   projector and `4 GiB` for the host). Schema-3 `single-image-tiled` discovery
   keeps the 4,352-token context, passes `--cpu-prefill-tokens 32`,
   `--cpu-prefill-gdn wy-f32`, and `--prefill-row-workers` `16` on X2 (`12` on
   X1), and adds the calibrated tiled prefill scratch reserve to both memory
   snapshots. Schema-1 discovery receipts replay with the original 8,192-token
   context. Before sending an image, the helper checks the PQ2 and projector
   digests reported by the server and verifies the expected adapter state.
   Stage any locally built `bonsai-tools.exe` and `prism-inference-server.exe`
   outside a `.git` checkout before discovery because `validate_external_path`
   rejects paths under `.git` ancestors (`captureHelper: Artifact storage could
   not be opened safely`). The historical tiled X2 timings support workload
   planning only. X1 requires its own estimate and observations.

   The single-server `zwz2-screen` discovery request uses schema 1 and emits a
   schema-2 (`single-image`) or schema-3 (`single-image-tiled`) receipt with
   per-attempt timing telemetry (`requestWallMilliseconds`, `wallMilliseconds`,
   `completionTokens`, and `referenceCompletionMilliseconds` when matched).
   The [frozen image cases](fixtures/zwz2/README.md) contain three discovery
   cases and three disjoint held-out cases. The single CPU server runs two fresh requests per discovery PNG with the
   same settings and a 128-token completion cap. Retain the returned receipt.
   A case has a repeatable miss only when both completed, structurally valid
   answers miss the same named fact. Each case retains its attempts, response
   digests, and power observations. An unresolved case, failed cleanup or
   expired allowance leaves the overall gap unknown. The original 8,192-token X2 trial
   verified the helper, model, projector and server. Its physical-memory check
   found 16,281,993,216 available bytes against 17,682,169,856 required. It
   stopped before launch, recorded zero responses and removed scratch. The
   receipt was sealed after 7.29 seconds of the 720-second allowance. AC was
   connected at both outer endpoints, charge rose from 61% to 62%, and battery
   saver was off at both. No request arm began. [X2 discovery receipt](evidence/zwz2-pq2-x2-discovery.json)

   In the subsequent 4,352-token X2 projector qualification, five requests
   completed in 115.6–116.9 seconds each. Both queue answers returned
   `morning queue` for `side` and correctly counted two blue badges.
   Both chart answers matched the key. The first diagram answer returned
   `west` for `side` and correctly placed the diamond above the circles.
   Both labels identify the left region of their respective images. The exact
   scorer recorded the repeated queue field miss. The final diagram request
   reached the work cutoff, leaving the overall gap unresolved on replay.
   The server exited, scratch was removed, and receipt retention finished at
   690.71 seconds of the 720-second allowance. AC was connected and battery
   saver off at the workload and request endpoints, with charge rising from
   86% to 89%. Receipt SHA-256 is
   `f6d3d35adb9fbfd826f40ef1f57ebbc993ddcb269ebc9b63dc495b29b2274026`.
   [X2 4,352-token receipt](evidence/zwz2-pq2-x2-context4352.json) ·
   [Queue image](fixtures/zwz2/normalized/queue-cards.png) ·
   [Sensor map](fixtures/zwz2/normalized/sensor-map.png)
2. **Resolve donor provenance before extraction.** The pinned raw checkpoint
   names `Qwen/Qwen3.8-27B` as its base without an immutable upstream revision.
   Its README refers to the accompanying weights license, and the pinned raw
   tree lacks a license file and explicit license metadata. As of 2026-12-06,
   raw extraction is on hold pending a publisher statement covering this
   checkpoint and identifying its exact upstream revision. The project source
   repository publishes training launchers through Qwen3.6-27B and declares
   Apache-2.0 for that repository. The ModelScope mirror at `53294c39`
   lists the same SHA-256 digests for all 12 raw shards. Its model card
   likewise names only the base repository and refers to accompanying terms.
   The mirror's license fields are empty. [Raw card and terms](https://huggingface.co/inclusionAI/ZwZ2-27B-Qwen3.8/blob/9bc0f2dd8b14ed19f3192dd841b5e4306db8d8c0/README.md) ·
   [Project release](https://github.com/inclusionAI/Zooming-without-Zooming-v2/tree/8516ce34d0ce357e2a9dd1c24b35b024a2446433) ·
   [ModelScope file inventory](https://www.modelscope.cn/api/v1/models/inclusionAI/ZwZ2-27B-Qwen3.8/repo/files?Revision=53294c39317574b934880551c37123c3536c589d&Recursive=true) ·
   [ModelScope metadata](https://www.modelscope.cn/api/v1/models/inclusionAI/ZwZ2-27B-Qwen3.8)

   The publisher's collection lists two releases for this Qwen3.8 variant,
   the raw checkpoint and the Apache-2.0 GGUF. The GGUF release contains full
   F16, Q8_0 and Q4_K_M language models and vision projectors. Its Q4 pair
   totals 17,066,153,376 bytes and can serve as a separate reference. The PQ2
   candidate still needs separately derived or publisher-supplied LoRA
   factors. [Publisher collection](https://huggingface.co/collections/inclusionAI/zooming-without-zooming-v2) ·
   [GGUF release and checksums](https://huggingface.co/inclusionAI/ZwZ2-27B-Qwen3.8-GGUF/tree/b4ecd78c5feb90cb26cb3d70f09f9e9bc5ac2dc5)

   The publisher's Q8_0 projector is `mmproj-ZwZ2-Qwen3.8-27B-Q8_0.gguf`,
   `625,707,968` bytes with SHA-256
   `7c4d69a073878956c195b56fc937da49bb1a7ea749c7de6fef1852bb3e524d34`
   (Apache-2.0). Its two temporal patch tensors (`v.patch_embd.weight` and
   `.weight.1`) are F16 with dimensions `[16,16,3,1152]`. Historical pinned
   Prism `0.1.54` (`68146286`) verified only the 629,246,976-byte Bonsai
   projector and required F32 for both tensors during patch fusion.
   [ZwZ2 projector lock](../config/zwz2-mmproj.lock.json) (`config/zwz2-mmproj.lock.json`)
   pins `mmproj-ZwZ2-Qwen3.8-27B-Q8_0.gguf` with `minPrismVersion: "0.1.55"` and
   `defaultEnabled: false`. End-to-end `--vision-projector bonsai|zwz2` wiring
   flows from `scripts/Start-Chat.ps1` (`-VisionProjector bonsai|zwz2`),
   `bonsai-tools chat` (`chat-launch` `visionProjector`), and packaged
   `bonsai-chat` launch (rejecting `--no-mmproj` and `--nariq` combinations)
   into `bonsai-broker`, which verifies the selected projector artifact and
   surfaces the active projector identity in native **Settings > Runtime**.
   Provision either projector explicitly with `bonsai-tools provision` using
   `operation: "mmproj"` and `visionProjector` (`"bonsai"` or `"zwz2"`), and
   keep `defaultEnabled: false` until the fail-closed `readiness` gate reports
   `defaultMayFlip: true`. Projector-only PQ2 quality and latency on X1/X2
   remain unmeasured.
   [Publisher Q8_0 projector](https://huggingface.co/inclusionAI/ZwZ2-27B-Qwen3.8-GGUF/blob/b4ecd78c5feb90cb26cb3d70f09f9e9bc5ac2dc5/mmproj-ZwZ2-Qwen3.8-27B-Q8_0.gguf) ·
   [ZwZ2 projector lock](../config/zwz2-mmproj.lock.json) ·
   [Bonsai lock](../config/bonsai-2-5-27b.lock.json) ·
   [Prism projector loader](https://github.com/symbiogenesis/prism-inference/blob/68146286b4383c1892ff8c20779c9ec7927debbc/src/model/swift.rs) ·
   [Prism patch fusion](https://github.com/symbiogenesis/prism-inference/blob/68146286b4383c1892ff8c20779c9ec7927debbc/src/vision.rs)

   The projectors also differ in a comparable merger parameter. Both store
   `mm.0.bias` as 4,608 F32 values. SHA-256 of the complete 18,432-byte
   tensor at inclusive offsets 19,584–38,015 in ZwZ2 is
   `f45361ce7f8ab5ef90ca8589a3cb78dc62846715097ab35d14737c654fbc494d`.
   At offsets 563,871,232–563,889,663 in Bonsai it is
   `50852ad7c5f30034535fbb98b3169d7a9124206a853d67d4740e7e10709a4900`.
   The immutable headers and these two byte ranges suffice to reproduce this
   difference. Its effect on PQ2 image answers is unmeasured.

   Qwen's public `main` history through `37561816` narrows the training-base
   question. All 13 revisions containing weights list the same LFS SHA-256
   for each of the 18 shards and the same Git blob IDs for the index,
   `config.json` and `tokenizer.json`. The tokenizer configuration and chat
   template each have three distinct versions across those revisions. A
   match to the public weight set alone therefore leaves the training
   revision and its prompt formatting unresolved.
   [Upstream history at the comparison pin](https://huggingface.co/Qwen/Qwen3.8-27B/commits/37561816e66b5b9153b1b64c10968c18c1e6f4a0) ·
   [First published weights](https://huggingface.co/Qwen/Qwen3.8-27B/tree/72a217afab8029b39e4af1c7273a829995a3dbaf)
3. **Measure transfer into the PQ2 writer basis.** Begin with immutable indexes
   and tensor headers. Compared with the Qwen revision used for DaisyRose,
   the 12-shard donor shares 1,184 tensor names, including 333 visual names,
   and omits 15 MTP names. Hub safetensors headers for the two published heads
   at these pins agree on shape and dtype for all shared names. The 64
   `mlp.down_proj.weight` matrices have BF16 shape `[5120, 17408]` and the 16
   full-attention `self_attn.o_proj.weight` matrices have BF16 shape
   `[5120, 6144]` in source row-major order. Verify the input-axis transform
   into PQ2's writer basis before interpreting any measured delta.
   [Donor tree](https://huggingface.co/inclusionAI/ZwZ2-27B-Qwen3.8/tree/9bc0f2dd8b14ed19f3192dd841b5e4306db8d8c0) ·
   [Comparison tree](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0)

   The published tokenizer JSONs agree on all 248,044 vocabulary entries and
   33 added-token descriptors. The serialized pretokenizer regex differs on
   Unicode combining marks, the byte-level offset-trimming settings differ,
   and the donor chat template supplies its own answer-format instruction.
   On 2026-12-06 the [native tokenizer reference](../tools/native-reference/zwz2-tokenizer/)
   compared the complete ID sequences on three frozen Thinking OFF turns using
   the pinned Prism Swift renderer. The composed/decomposed Latin turn matched
   at 17 IDs and the normalized queue image matched at 864 IDs, including
   800 image pads. The multilingual combining-mark turn produced 37 donor
   IDs and 34 Qwen IDs. The first difference was at zero-based index 9,
   donor 46215 versus Qwen 165216. This public pairing fails effective
   tokenizer parity. All 13 public weight-bearing revisions above share the
   tested `tokenizer.json`, so changing the Qwen pin among them preserves
   this mismatch under the same Swift renderer. Hold factor extraction and
   held-out comparison until admissible publisher evidence identifies a
   compatible training base.
   [Measured reference](evidence/zwz2-tokenizer-reference.json) ·
   [Donor tokenizer](https://huggingface.co/inclusionAI/ZwZ2-27B-Qwen3.8/blob/9bc0f2dd8b14ed19f3192dd841b5e4306db8d8c0/tokenizer.json) ·
   [Comparison tokenizer](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/tokenizer.json)

   The publisher packaged the same `tokenizer.json` in both its Qwen3.6- and
   Qwen3.8-based ZwZ2-27B releases (LFS SHA-256
   `06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523`).
   Their `chat_template.jinja` files also share Git blob `3769af91`, and
   their `tokenizer_config.json` files differ. To resolve the mismatch, the
   publisher would need to identify the tokenizer and template used during
   Qwen3.8 training as well as the base weight revision.
   [Qwen3.6-based release inventory](https://huggingface.co/api/models/inclusionAI/ZwZ2-27B/tree/e2da6489353c7e726930f4e2d967a46c9d747770) ·
   [Qwen3.8-based release inventory](https://huggingface.co/api/models/inclusionAI/ZwZ2-27B-Qwen3.8/tree/9bc0f2dd8b14ed19f3192dd841b5e4306db8d8c0)

   The Qwen3.6 27B launcher's default training template, the Qwen3.8 raw
   release template and the Qwen3.8 GGUF's embedded template match byte for
   byte (8,181 bytes, SHA-256
   `639303378d6c7c37a091ed2b925883edee0c09a665fd28f0686b1a6648338413`).
   The launcher accepts a template override and an external model directory.
   Its FSDP actor defaults to `freeze_vision_tower: false`. The actual Qwen3.8
   training invocation remains unknown. For example, the raw donor and Qwen
   headers both declare the same merger bias as BF16 with shape `[4608]` and
   supply byte offsets. Their shard hashes cover the entire files, leaving
   the equality of the raw bias values unresolved by header inspection.
   [Training launcher](https://github.com/inclusionAI/Zooming-without-Zooming-v2/blob/8516ce34d0ce357e2a9dd1c24b35b024a2446433/verl/train_zwz2_qwen3_6_27b.sh) ·
   [Actor defaults](https://github.com/inclusionAI/Zooming-without-Zooming-v2/blob/8516ce34d0ce357e2a9dd1c24b35b024a2446433/verl/verl/trainer/config/actor/actor.yaml) ·
   [Default training template](https://github.com/inclusionAI/Zooming-without-Zooming-v2/blob/8516ce34d0ce357e2a9dd1c24b35b024a2446433/verl/chat_templates/perception.jinja) ·
   [Embedded GGUF template](https://huggingface.co/api/models/inclusionAI/ZwZ2-27B-Qwen3.8-GGUF/revision/b4ecd78c5feb90cb26cb3d70f09f9e9bc5ac2dc5?gguf=true)

   For independent replay, build the reference ahead of the trial with
   `cargo build --locked --manifest-path tools/native-reference/zwz2-tokenizer/Cargo.toml --target aarch64-pc-windows-msvc`.
   The [helper manifest](../tools/native-reference/zwz2-tokenizer/Cargo.toml)
   now pins Prism `41e60cf4`. Historical receipts apply only to the binaries
   measured. Both `68146286` and `41e60cf4` supply the same template bytes.
   Run `zwz2-tokenizer.exe SWIFT_TEMPLATE DONOR_TOKENIZER_JSON QWEN_TOKENIZER_JSON`
   with Prism's `tests/fixtures/swift-chat-template.jinja` and the
   two pinned tokenizer files above. The program checks each input digest
   and reports token counts, SHA-256 over little-endian u32 IDs, and the
   first difference for each turn. The result field is `allCaseIdsMatch`.
   To verify the locked Bonsai 2.5 PQ2 GGUF via `SwiftChatSession::load` and
   check token counts and ID digests against the pinned Qwen and ZwZ2
   references in [the measured reference](evidence/zwz2-tokenizer-reference.json),
   run `zwz2-tokenizer.exe --pq2 PQ2_GGUF`. Each case reports
   `matchesComparisonReference` and `matchesDonorReference`, and the top-level
   output reports `allCasesMatchComparisonReference`,
   `allCasesMatchDonorReference`, and `pq2MatchesQwenNotDonor`. Replay and
   verify that receipt with `bonsai-tools zwz2-screen` using
   `operation: "replay-tokenizer"`.

   On 2026-12-06 (`2026-12-07T02:15:06Z`), a predeclared 840-second X2
   owner-device workload (`620`-second estimate; prebuilt `bonsai-tools.exe`
   `b26c32bfc6e03ab6397edfd9607f7589cff7ae8cdbc3d8f05da26f3079452eaf`,
   `zwz2-tokenizer.exe`
   `96c06aa61317f0f11e280f86af4c9d10352c4a64ec552974d1784f50187ffda2`)
   completed in 18.99 seconds with AC disconnected, battery saver off, and
   charge 82% at outer and arm endpoints (external stage removed). Arm 1
   (`zwz2-tokenizer --pq2`, 17,969 ms) completed and replayed via
   `replay-tokenizer` ([PQ2 tokenizer receipt](evidence/zwz2-pq2-tokenizer.json),
   SHA-256 `1df8fef302d8d824825d35dcc8352080fe450fc35927acfd19b9204188a37b2c`):
   native `PQ2_0` produced 18 IDs (`c34a20834916da314316def6cb12fe05fe0b583b82517083fa7a75b17e539414`)
   on `composed-and-decomposed` (vs. 17 Qwen/Donor), 34 IDs
   (`45efb8aa0cdd1c211ab36de55a9b433a316a67dceded2ee8f500fa59287c0cf5`) on
   `combining-marks` (distinct from Qwen `a05cfa58...` and 37-token Donor
   `cf1ec554...`), and exact 864 IDs (`16dcca17...`) on `queue-cards`, failing
   parity (`nativeMatchesQwen: false`, `nativeMatchesDonor: false`). Arm 2
   (`single-image-tiled` Bonsai discovery) stopped in 3 ms at `captureHelper`
   because `bonsai-tools.exe` ran from inside a `.git` worktree. Arm 3
   (`provision mmproj zwz2`) exited 1 on startup-cache lock contention, leaving
   `mmproj-ZwZ2-Qwen3.8-27B-Q8_0.gguf` verified cached at `625,707,968` bytes
   (SHA-256 `7c4d69a0...`) without starting projector inference. Arm 4
   replayed U5 Alpha/Bravo controls (12/12 each) and confirmed `readiness`
   `defaultMayFlip: false` on both tracks.

   Inspect vision encoder and projector deltas separately. Probe
   coherent low-rank signal in the allowed language writers before exporting
   F16 factors against the authenticated upstream checkpoint. Start with
   `ffn_down` and full-attention `attn_output`. The packed PQ2 base uses the
   input-side Hadamard/sign transform in projection scratch. Additive A/B
   factors consume the original unrotated activations and emit unrotated
   outputs. Verify that boundary for the actual candidate.
   Keep the locked Bonsai projector in the candidate capture. This envelope
   leaves all 64 fused Hexagon FFN chains eligible and targets language-model
   weights. Advance the candidate only if these targets carry a coherent signal.
   [Comparison checkpoint](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) ·
   [Target envelopes](#staged-npu-friendly-target-envelopes)
4. **Blind the held-out comparison.** Compare plain PQ2 plus the locked
   projector with DaisyRose and with the standalone candidate using the same
   image bytes, prompts, runtime, placement, sampling and completion caps.
   In `dr-g2-capture`, supply `mmprojPath`, `multimodalPrompts`, and
   `visionPrimary: true`. Use the four `capturePrompts` arrays from the
   vision-primary `dr-g2-plan` for both profiles, with scale grid `[0,1]` and
   selected scale `1.0`. Each capture uses one zero-scale pair, six text pairs
   and three held-out image pairs. The prepared requests bind the embedded
   PNGs by ID, prompt, category and SHA-256. Each profile has a ceiling of
   2,800 generated tokens. At the observed X2 discovery pace, the twelve
   image requests across both captures would take about 23 minutes before
   the 28 text and zero-scale requests, setup and cleanup. This projection
   exceeds the 15-minute owner allowance. Budget the full comparison again
   when a faster configuration has measured timings. Give each independent
   image-capable agent the exact hash-matched PNG and the frozen answer rubric with the blinded
   packet. Check known image facts and expected answer fields mechanically
   when an oracle exists; use independent image-capable agents for the
   remaining correctness and visual grounding criteria. Missing access to the
   actual image bytes or disagreements that can reverse the gate leave visual
   scoring unresolved.

   The two image graders each matched all 12 frozen U5 decisions in four
   fresh sessions, including abstentions on the missing-image control. Each
   session received the exact control PNG for the two visible-image items.
   The configuration digest covers the UTF-8 string
   `Codex 0.174.0-alpha.17 | gpt-6.2-astra | effort=ultra | fresh context | image-and-text`.
   The session identities are SHA-256 digests of the four UTF-8 thread IDs.
   The service reported the model identifier as its version. Held-out
   grounding requires new blinded sessions with matching configuration and
   policy. To replay calibration, stage the two files outside a Git checkout
   and supply their pinned digests to `review-controls` in Alpha, Bravo order.
   [Alpha receipt](evidence/zwz2-u5-alpha.json) (`eabf9baa7f5a58de31a665804c557b9c7f96fb3cac51f0a55631cdbf57380f0c`) ·
   [Bravo receipt](evidence/zwz2-u5-bravo.json) (`738a106e664bc7bf1d357d857cdf58573c7752a1e90baa9a4733bc9c54014aa1`)
   Require a higher held-out visual score than both baselines while preserving
   visual grounding. Require text capability and creative quality at least as
   strong as plain PQ2, and equal absent and loaded-zero response digests. The
   vision-primary scorer requires a higher visual median and text nonregression
   against plain PQ2. Compare the blinded visual scores to DaisyRose on those
   same cases. Establish bit-exact zero-scale logits and rollback state in
   `DR-C1`.

   Use `bonsai-tools zwz2-screen --request ABSOLUTE_JSON_PATH` with
   `schemaVersion: 1` and `operation: "compare"` to replay both reviewed
   captures for historical quality-only replay. For a new donor decision, set
   `schemaVersion` to 3 and include a `discovery` object with the absolute
   plain-PQ2 `receiptPath`, its `receiptSha256` and the discovery
   `helperSha256`. The screen requires a repeatable named miss on the
   held-out capture's Snapdragon family. The same object can be replayed
   separately with schema 1 and `operation: "replay-discovery"`.
   Supply the standalone factor file's independently authenticated
   `candidateAdapterSha256` and `candidateAdapterBytes`. The `candidate`
   and `daisyRose` objects each take `scoredEvidencePath`, `applyReceiptPath`,
   `applyReceiptSha256` and a `capture` object with `receiptPath`,
   `receiptSha256`, `helperSha256` and `responsesSha256`. The capture helper,
   host, original owner clock, projector, settings, exclusion inventory and
   per-prompt completion controls must match. DaisyRose uses its compiled
   digest and scale. Keep its scores even when it loses to PQ2. The receipt
   records the donor's visual median margin over DaisyRose, grounding losses
   and the text, visual and response-identity gates against PQ2. Schema 3
   also requires a positive visual median margin and at most as many grounding
   losses against the second plain-PQ2 observation in the DaisyRose capture.
   Schema 2 remains available for replay of its original decision. To evaluate
   the Apache-2.0 ZwZ2 Q8_0 projector (`--vision-projector zwz2`)
   directly against the locked Bonsai Q8_0 projector under matched inputs,
   settings, runtime (`minPrismVersion: "0.1.55"`), and power:
   - Plan the paired held-out projector workload with `zwz2-screen`
     `operation: "plan-projector-capture"` (`adapterMode: "none" | "daisyrose"`,
     `profile: "single-image-tiled" | "single-image"`).
   - Capture both projector arms with `zwz2-screen`
     `operation: "capture-projector"` (`adapterMode`, `profile`,
     `responsesOutputPath`, `evidenceOutputPath`, `outputPath`), or run the
     external-staging PowerShell wrapper
     `scripts/weight-editing/Invoke-Zwz2ProjectorScreen.ps1` (`-Mode` values
     `DiscoveryBonsai`, `DiscoveryZwz2`, `DiscoveryPair`, `CompareDiscovery`,
     `HeldoutPair`, `PrepareReview`, `ApplyAndCompare`, or `Readiness`, using
     `-SourceBuildTrial` / `-CandidateSourceBuildTrial` only for exploratory
     comparisons of a source-built donor server with the pinned baseline).
   - Generate salt-randomized blinded packets and a private integrity-hashed
     key for U5 Alpha/Bravo image-capable reviewers from a `capture-projector`
     receipt/responses bundle with `operation: "prepare-projector-review"`
     (wrapped by `-Mode PrepareReview`), then validate and apply the two
     independent reversed-order reviews against the private key and run
     `compare-projector` with `operation: "apply-projector-review"` (wrapped by
     `-Mode ApplyAndCompare`).
   - Compare discovery receipts (`mode: "discovery-screen"`, wrapped by
     `-Mode CompareDiscovery`), paired held-out projector captures
     (`mode: "heldout-pair"`), or full promotion packets
     (`mode: "heldout-promotion"`) with `operation: "compare-projector"`.
   [Capture and review inputs](../tools/bonsai/README.md#packaged-use) ·
   [Shared gates](#shared-acceptance-gates-dr-g2-dr-c1-dr-c2)
5. **Qualify resources and composition.** Predeclare one fixed workload, a
   conservative estimate and a single aggregate allowance covering intake,
   load, all comparison arms, cleanup and retention. The owner-device default
   is five minutes, with a justified dedicated allowance up to fifteen minutes.
   Record wall time, latency, peak memory, and AC status before and after the
   workload and each arm, with battery charge and saver when observable.
   Qualify performance only under matched known power. Preserve the selected
   PNGs and integrity records needed for independent review. After a standalone
   visual win, compare a bounded composition with DaisyRose alone and with the
   standalone vision candidate using `bonsai-tools zwz2-screen`
   `operation: "compare-composition"`, and verify DaisyRose + ZwZ2 projector
   composition preservation (both text/zero-scale parity against DaisyRose and
   visual gain preservation under `adapterMode: "daisyrose"`). Require that the
   combination preserves the demonstrated text and image gains, zero-scale
   behavior and the NPU-friendly writer envelope before serving integration.

   Default promotion is fail-closed: run `bonsai-tools zwz2-screen` with
   `operation: "readiness"` over the verified receipts. For `track:
   "zwz2-projector"`, all seven checklist gates must pass before
   `defaultMayFlip` becomes `true`:
   1. `apache2LicenseAndLock`: pinned Apache-2.0 `config/zwz2-mmproj.lock.json`
      identity and length.
   2. `prismRuntimeSupport`: compiled Prism lock version `>= minPrismVersion`
      (`0.1.55`).
   3. `u5GraderCalibration`: U5 Alpha/Bravo 12/12 anchor control replay
      (`review-controls`).
   4. `x2DiscoveryBaseline` requires the X2 plain-PQ2 Bonsai projector baseline
      in `discoveryReceipt` (`-BonsaiDiscoveryReceiptPath`).
   5. `heldoutProjectorWin` requires an X2 `heldout-pair` win without an
      adapter. Replay the text control and three frozen images for both
      projectors, including response hashes, elapsed time, server and request
      power observations and teardown.
   6. `daisyRoseComposition` requires a second X2 `heldout-pair` win with
      DaisyRose at scale 1.0 on both projectors. Match host, launch settings,
      helper and calibrated U5 graders across pairs. Use fresh scoring sessions.
      Both wins require a higher visual median, a ZwZ2 minimum score of 3,
      no additional grounding losses and matching text answers. A separate
      composition comparison, when supplied, must also pass.
   7. `x1AndX2ResourceAcceptance` requires both projectors on each device
      family. Missing pins leave this gate pending. Invalid or unresolved
      receipts fail it. The legacy `x1Verified` flag has no effect.

   Match host, profile and AC and battery-saver observations within each
   discovery pair. All four receipts must replay on the locked Prism server
   with confirmed teardown. Require positive token counts and timings for
   all six requests, including reset and token counting within the measured
   workload. Report request and completion-token rates over that interval.
   The measured server peak must fit the admitted base and projector working
   set. Equal power endpoints cannot establish continuous stability or a speed
   advantage. Source-built trials remain exploratory.

   Keep `defaultEnabled: false` in `config/zwz2-mmproj.lock.json` (and any
   candidate default) until `readiness` reports `defaultMayFlip: true`.
   [Validation and retention](validation.md#evidence-retention)

#### Compare discovery on the pinned release

The [older X2 tiled receipt](evidence/zwz2-pq2-x2-tiled-discovery.json)
records Prism `68146286` with a 10,014,720-byte server and SHA-256 beginning
`621ce91a`. The [0.1.57 lock](../config/prism-inference.lock.json) pins
`4f04a1ff` with a 10,085,888-byte server and digest beginning `41a06a92`.
The [comparison](../tools/bonsai/src/lora_diff_audit/readiness/zwz2_gates.rs)
calls [discovery replay](../tools/bonsai/src/lora_diff_audit/readiness/zwz2_discovery.rs),
which requires the exact revision, size and full digest. This source review
rules out the old baseline for a current comparison. Preserve the original
receipt for its historical scope. The current pin already meets the minimum
version for projector support.

**X2 baseline on 2026-12-13.** Runner `d80543d7` completed all six
`single-image-tiled` discovery requests on plain PQ2 with the Bonsai
projector and pinned Prism 0.1.57. The helper exited 0. Readiness replay
passed four gates for the projector lock, runtime, calibrated graders and
X2 baseline. Both blinded wins and the paired X1/X2 resource gate remain
pending. `defaultMayFlip` was false and `lockConsistent` was true.

The [frozen key](fixtures/zwz2/cases.json) requires `left` for two cases.
Both attempts returned `morning queue` for the [cards](fixtures/zwz2/normalized/queue-cards.png)
and `west` for the [map](fixtures/zwz2/normalized/sensor-map.png). Each
label identifies the correct half. Badge and circle counts, the diamond
position and the [chart](fixtures/zwz2/normalized/weekly-bars.png) answers
agreed with the images. The recorded `repeatable-gap` concerns the exact
`side` field. It provides little evidence of a visual recognition problem.

**Default decision.** Keep Bonsai. ZwZ2 saves 3,539,008 bytes on disk.
Prism [fuses both patch formats into F32](https://github.com/symbiogenesis/prism-inference/blob/4f04a1ff76cd0a10f8d4eabd36750f601ab35c62/src/vision.rs#L2633)
and the two projectors share a 768 MiB reservation. Changed merger weights
could change answers in either direction. This baseline measured no ZwZ2
answers, speed or energy use.

The standalone workload took 579.01 seconds of 810 allowed. The predeclared
795-second estimate covered six completions (655 seconds), setup and controls
(100), cleanup and retention (30), and power checks and replay (10). The
capture wrapper had 800 seconds. Intake observed 24,263,839,744 physical
bytes available against 17,661,714,432 required. Launch observed
24,198,430,720 against 17,393,278,976. Peak server working set was
8,497,635,328 bytes. The six requests took 87.107–98.650 seconds each
including reset and token count. No server lingered. Scratch and both
staging directories were removed. The clock is closed.

AC was connected and battery saver off at all observed endpoints. Charge
went from 90% to 91% overall and during capture. The two card and two chart
requests each stayed at 90%, the first map request went from 90% to 91%,
and the second and the readiness replay stayed at 91%. Endpoint observations
cannot establish continuous stability. The ARM64 helper SHA-256 was
`f17fdd23e4be2c9437906e35944181728eb3154e880623ed2c8801ef30eda38d`.
The original gate 4 replay input is at
`%LOCALAPPDATA%/SnapdragonBonsai/evidence/zwz2/d80543d7-4f04a1ff/zwz2-discovery-bonsai.json`
with SHA-256 `b809ba026eddec8ff0580431b89d28ccb69e117b03def4ee21256297b87878ae`.

**Earlier X2 memory refusal on 2026-12-13.** The tiled
`DiscoveryBonsai` trial on Runner `35830e16` stopped before model or server
intake. It observed 14,916,853,760 available physical bytes against
17,661,714,432 required, a shortfall of 2,744,860,672 bytes. The helper
exited 0 with an unresolved result. No server launched and no image request
ran. This provides no quality or performance comparison.

The single closed allowance was 810 seconds, including five seconds outside
the 805-second wrapper limit. The estimate was 785 seconds for six tiled PQ2
requests (655 seconds projected), setup and controls (100 seconds), and
cleanup and retention (30 seconds). Total elapsed time was 3.30 seconds.
AC was connected, saver off and charge 89% at the outer and helper endpoints.
Scratch and staging were removed. The native helper SHA-256 was
`e53ab884067872a7112d84160748902ab349f504fb7b13c796398a7a36104253`.
The owner receipt at `%LOCALAPPDATA%/SnapdragonBonsai/evidence/zwz2/35830e16-4f04a1ff/zwz2-discovery-bonsai.json`
has SHA-256 `ce45fb9d3521fc7280c734f133eae5930cb9e56308dbafa09b5dd51e4f3f6277`.
Use it only to replay the admission failure. The clock is closed.

Offline replay at `ef78470f` passed three of seven projector gates for
license and lock, runtime support and U5 calibration. The unresolved X2
receipt failed the baseline and resource gates. Both blinded comparisons
remain pending. The independent weight-donor replay confirmed the tokenizer
mismatch. Both tracks reported `defaultMayFlip: false`.

1. **Check the full X2 comparison budget.** The [planner](../tools/bonsai/README.md)
   reports `x2DiscoveryPair` for both six-request arms. With 100 seconds
   per arm for setup and controls its 1,570-second projection exceeds the
   [owner-device allowance](../AGENTS.md#owner-device-execution-budgets).
   Keep the single baseline for gate 4. Do not start a second clock to
   complete an oversized comparison. When a full comparison fits, use
   `CompareDiscovery` with `-BonsaiDiscoveryReceiptPath` and
   `-Zwz2DiscoveryReceiptPath` on matched device, profile, release and power.
2. **Review X2 held-out pairs.** Use `HeldoutPair` with `-AdapterMode none`
   and `-AdapterMode daisyrose`. Use `PrepareReview` for independent blinded
   U5 Alpha and Bravo reviews with reversed order and the exact normalized
   PNGs, then `ApplyAndCompare` for each pair.
3. **Check X1 separately.** Start with `DiscoveryBonsai` and assess donor
   throughput and resources separately within the same admission rules.
4. **Review all seven gates.** Supply the original receipt files outside
   Git, the U5 controls and both `ApplyAndCompare` results to `-Mode Readiness`.
   The table maps the discovery receipts to the native request. Keep
   [the default](../config/zwz2-mmproj.lock.json) off until `defaultMayFlip`
   is true and the independent device and quality requirements pass.

| Device | Projector | PowerShell parameter | Native readiness field |
| --- | --- | --- | --- |
| X2 | Bonsai | `-BonsaiDiscoveryReceiptPath` | `discoveryReceipt` |
| X2 | ZwZ2 | `-Zwz2DiscoveryReceiptPath` | `zwz2DiscoveryReceipt` |
| X1 | Bonsai | `-X1DiscoveryReceiptPath` | `x1DiscoveryReceipt` |
| X1 | ZwZ2 | `-X1Zwz2DiscoveryReceiptPath` | `x1Zwz2DiscoveryReceipt` |

## GGUF multi-rank adapter contract

To remain compatible with both `--publisher-engine` (`llama.cpp`) and future
native `prism-inference` `MultiRankAdapter`:

- Container: GGUF v3, little-endian, `general.alignment = 32`, tensor alignment `32`.
- Required metadata:
  - `general.architecture = "qwen35"` (string)
  - `general.type = "adapter"` (string)
  - `adapter.type = "lora"` (string)
  - `adapter.lora.alpha` = `F32` finite positive scalar (`llama.cpp` `LLM_KV_ADAPTER_LORA_ALPHA`)
  - `adapter.lora_alpha` = `F32` bit-identical scalar (`prism-inference` `lora.rs`)
- Required factor layout (GGUF column-major / fastest dimension first):
  - `<base_tensor>.lora_a`: dtype `F16` or `F32`, dimensions `[in_features, r]`
  - `<base_tensor>.lora_b`: dtype `F16` or `F32`, dimensions `[r, out_features]`
  - All values finite; when `F16`, magnitudes strictly below `65520.0`.

## Shared acceptance gates (`DR-G2`, `DR-C1`, `DR-C2`)

For the active PQ2 profile, use the locked Bonsai 2.5 base with an adapter-free
baseline and the locked DaisyRose candidate at scale `1.0`. Measure the
loaded-zero (`0.0`) control separately. Bind new captures to the exact Runner
revision, Prism release and server digest, base and adapter digests, settings,
held-out prompts, power, resources and cleanup. Use the pending gates in
[PLAN](../PLAN.md#daisyrose-adapter-composition).

1. **DaisyRose capability gain**: Measurable Thinking-ON gain on held-out
   coding, reasoning and instruction-following prompts over the baseline.
   Require a higher overall mean and equality or improvement in each category.
2. **Reasoning and loop preservation**: Median Thinking-ON token count
   `<= 1.10x` baseline, with at most the baseline counts for loops and
   `4,096`-token truncation.
3. **Creative nonregression**: Thinking-OFF median score at least the baseline,
   every candidate prompt at or above `3.0`, and at most the baseline count
   of unwanted refusals. When multimodal checks are enabled, also require the
   candidate visual median at least the baseline, a `3.0` score floor and at
   most the baseline count of lost visual grounding.
4. **Zero-scale identity**: Match the response digest for every loaded-zero
   and absent-adapter control pair. `DR-C1` independently checks logits and
   complete runtime state.

**Native runtime (`DR-C1`) & Runner integration (`DR-C2`)**: Stackable opt-in
   `MultiRankAdapter` runtime wiring (`DR-C1` in `prism-inference`) and Runner
   artifact/policy/UI integration (`DR-C2`) are implemented locally:
   - **Runtime identity:** Use [the compiled Prism runtime lock](../config/prism-inference.lock.json)
     for new acceptance. The historical X2 screen used `0.1.35` at
     `3bc76f135bf23c538b3bb789aef382143ff36839`.
     [daisyrose-lora.lock.json](../config/daisyrose-lora.lock.json) pins
     `daisyrose-npu-r16-drw1.gguf` (`ba307a5f...`, `scale 1.0`, `baseModelSha256`
     matching `Ternary-Bonsai-2.5-27B-PQ2_0.gguf`, `defaultEnabled: false`
     pending immutable remote HTTPS `source`), and
     `DaisyRoseLoraArtifact::pinned_for_base_sha256` in
     [daisyrose.rs](../src/cpu-policy/src/daisyrose.rs) resolves that local
     parent. Normal PQ2 setup prefers its [W2 derivative](chat-packages.md#local-weight-edits).
     Use the explicit parent path to reproduce a parent-only result.
     `pinned_daisyrose_lora_artifact` keeps `Ok(None)` without a remote `source`.
   - **Trials #2–#4 + blinded agent assessment ([bonsai-2-5-x2-vet.md](evidence/bonsai-2-5-x2-vet.md)):**
     On `bonsai-2.5-pq2` Orca-free + `daisyrose-npu-r16-drw1.gguf` (`scale 1.0`,
     `reasoningEffort: "medium"`, `reasoningBudget: 448`), Trial #2 (`886.959 s`,
     `900 s` AC allowance) sealed zero-scale parity (`0` mismatches) and `3/3`
     Thinking-ON pairs (`4b221d19...`). Trial #3 (`138.826 s`, `300 s` AC)
     merged `n = 1` Thinking-OFF `creative-b25-001` (`6dc82c06...`), returning
     `drG2Passed: false` (`9d8e9a71...`, `3.2 < 3.5`). Bounded disjoint `n = 3`
     Thinking-OFF Trial #4 (`459.898 s <= 540 s` AC, `creative-b25-002..004`
     merged against sealed Trial #2 into `c708ef98...`, receipt `eff37bb1...`,
     blinded agent `reviewerId: "agent-delegated-by-owner"` applied via
     `dr-g2-apply-reviews` / `dr-g2-score`) returned **`drG2Passed: true`** across
     all `4/4` gates: `capabilityGain` `+0.8333` (`3.1667` vs `2.3333`; `coding`
     `+1.5`, `reasoning` `+1.0`, `IF` `0.0`), `antiLoopingPreservation`
     `474 / 472 = 1.0042x` (`0` loops/truncations),
     `creativeAndOrcaNonRegression` candidate beat baseline on `3/3` prompts
     (`3.4` vs `3.1`, `3.6` vs `2.2`, `3.5` vs `3.2`; median `3.5 >= 3.1`,
     `min = 3.4 >= 3.0`, `0` refusals), and `zeroScaleIdentity` (`0/1`
     mismatches). The verdict retains its original provenance.
     For independent review, verify the selected packet, responses, capture
     evidence and key against the recorded digests. Generate a new packet with
     a private fresh `blindSalt` because historical write-ups disclose arm
     mappings for some reused prompts. Give each assessment agent only the new
     blinded packet. Keep the reviewed packet and score receipt with the verified
     inputs. The losing Trial #3 remains part of the record.
   - **Newly landed `DR-C1` work in `..\prism-inference`:**
     - `examples/swift_model_check.rs`, `examples/swift_model_check/request_timing.rs`,
       and `examples/swift_model_check/ffn_timing.rs` support `--nariq`
       (`<2.5bpw|3.0bpw|2.0bpw>`) and `--multi-rank-adapter`
       (`<absolute-gguf>[:<scale-0..2>]`) across `trajectory`, `request-timing`,
       and `ffn-timing` modes (rejecting `--nariq` + `--rank-one-adapter` and
       recording `multiRankAdapterSha256`, `multiRankAdapterMaxRank`, and
       `multiRankAdapterScaleBits`).
     - `tools/adreno-vulkan/src/graph.rs` (`prepare_adapters_upload` /
       `PreparedAdapters` / `PreparedLinearLoraFactor`, verified by
       `sparse_heterogeneous_multi_rank_adapter_prepares_per_site_ranks_and_scratch_layout`
       and `five_family_hadamard_npu_friendly_adapter_prepares_bytes_scratch_and_identities`
       at `72a0357`) preserves per-site heterogeneous `MultiRankAdapter` ranks,
       per-site scaling, exact uploaded A/B factor byte counts, `max_rank`
       scratch sizing, distinct executor identities across scales, and
       `MultiRankPolicy::NpuFriendly` target-envelope rejection on mixed-sign
       5-family Hadamard models.
     - `tools/hexagon-runtime/src/composite.rs` (`OwnedCompositeProjectionExecutor`,
       verified by `composite_routes_five_family_hadamard_multi_rank_ffn_chain_and_swiglu`
       at `3d1da6f`) routes 2-NPU + 2-GPU 4-layer 5-family Hadamard models across
       `external_ffn_chain` (unit-sign `scale = 0.0` and omitted `blk.1`) and
       `external_ffn_swiglu` (mixed-sign explicit `±1` Hadamard safety guard and
       targeted layers) with bit-exact CPU `Scalar` parity and rollback.
     - `src/graph.rs`, `src/graph/prefill_ffn_tests.rs`, and
       `src/graph/prefill_folded_tests.rs` add parity tests verifying sparse
       heterogeneous `MultiRankAdapter` stacked with `RankOneAdapter` (`Orca`),
       Hexagon NPU FFN fusion preservation
       (`sparse_heterogeneous_multi_rank_keeps_omitted_chain_lora_and_matches_zero_ulp_decode_and_tiled`,
       `five_family_hadamard_four_layer_graph_preserves_zero_state_identity_and_rollback`
       at `71141ef`, and
       `five_family_hadamard_external_ffn_fusion_preserves_chain_swiglu_and_rollback`
       at `9b906c0`), `rsq4kvf` and NariQ trellis graphs
       (`qwen35_four_layer_trellis_heterogeneous_multi_rank_and_rsq4kvf_parity`),
       and folded speculative verification
       (`folded_speculative_verification_with_stacked_orca_sparse_heterogeneous_multi_rank_and_rsq4kvf`).
   - **Newly landed `DR-C2` work in Runner:**
     - [daisyrose.rs](../src/cpu-policy/src/daisyrose.rs):
       `daisyrose_lora_artifact_for_base_sha256` and
       `DaisyRoseLoraArtifact::for_nariq_lock` (offline lock resolution/validation
       against `NariqVariant::sha256()`).
     - [context.rs](../src/cpu-policy/src/context.rs):
       `MultiRankAdapterBudget::for_npu_friendly_rank` (charging `4_194_304`
       bytes/rank `F16` or `8_388_608` bytes/rank `F32` plus
       `DAISYROSE_SCRATCH_HEADROOM_BYTES`), alongside `from_verified_bytes` and
       `for_calibrated_execution_with_adapter_reserve`.
     - [launcher.rs](../src/broker/src/launcher.rs), [main.rs](../src/broker/src/main.rs),
       and `launcher/identity.rs`: `Placement::Composite` AppContainer fix in
       `sandbox_readonly_paths` granting read-only access to
       `hexagon_runtime_readonly_paths`, NariQ auto-attach guard in
       `resolve_daisyrose_selection_with` (ensuring compiled PQ2 locks never
       auto-attach onto NariQ base weights), `native_context_plan_with_daisyrose`
       calibrated CoW checks, `LaunchedService::daisyrose_max_rank()` and
       `daisyrose_sha256()` surfaced on readiness, and `launcher/identity.rs`
       tests for DaisyRose stacking with suffix speculation and `Vulkan` /
       `Composite` placements.
     - [context_capacity.rs](../src/chat-ui/src/window/context_capacity.rs),
       [response.rs](../src/chat-ui/src/window/settings/response.rs),
       `client.rs`, and `window.rs`: readiness parsing and Settings summary
       (`Loaded: rank ≤<rank> · <prefix>` via `loaded_daisyrose_summary`), plus
       `npu_friendly_daisyrose_adapter_bytes` feeding `estimate_runtime_footprint`
       and `format_footprint_diagnostic` reporting `+ <N> MiB DaisyRose` in
       context capacity diagnostics.
     - Pure-Rust `bonsai-tools lora-diff-audit` operations (`plan`, `audit`,
       `export-denoised`, `verify-adapter`, `merge-adapters`, `edit-adapter`,
       `reallocate-ranks`, `fold-patch`, `realign-factors`,
       `generate-test-adapter`, `generate-lock`, `dr-g2-plan`, `dr-g2-score`,
       `dr-g2-blind-packet`, `dr-g2-apply-reviews`, `dr-g2-capture` with
       cross-platform `OwnerClockBudget` gating in `8848245b`,
       `import-peft-lora`), `bonsai_windows_process::SystemAwakeGuard`, and
       `bonsai-tools provision` `daisyrose-lora` equal-length corrupt-cache
       non-mutation regression (`535c8a0b`).
   - **Local vetting & open gates:** Runtime wiring is vetted locally on a
     4-layer `npu-friendly` F16 export at `scale = 0.0` (battery), an offline
     AC-powered 4-layer `r = 16` synthetic fixture (`status: "passed"` in
     `33.875 s`; see
     [multi-rank wiring and vet](evidence/daisyrose-multirank-wiring-vet.md)),
     and full 64-layer (`128`-pair) parity, rollback, and matched-AC overhead
     vets (`3.16%` mean / `3.56%` median overhead for `daisyrose-npu-r16.gguf @ 1.0`
     on `91298a4c`; `-1.9%` mean / `5.01%` median overhead for
     `daisyrose-npu-r32.gguf @ 2.0` on `51a5a84`; and `6.66%` mean / `8.27%`
     median overhead, `+64.28 MiB` WS, `8/8` bit-exact `0.0`, `6/6` rollback for
     pure-Rust `DR-W1` `daisyrose-npu-r16-drw1.gguf @ 1.0` on `51a5a84`; see
     [DR-E1/DR-G2 screen summary](evidence/daisyrose-dr-e1-dr-g2-screen.md)).
     An awake AC untouched held-out `4/4`-category `DR-G2` capture (`*-008`,
     `664.15 s`, `zeroScaleMismatches = 0`, `1.0149x` median thinking token
     ratio, `0` loops/truncations) completed on `daisyrose-npu-r16-drw1.gguf @ 1.0`
     and is sealed as
     `packetSha256 = 399d08ed0fa685b8bccc3f1cddfdaeb59134f142d24c94ecf796f45535e9558a`
     under the historical Swift and Orca profile. Use the Bonsai 2.5 Trial #4
     bytes for the active profile's independent review if they verify.

## Zero-retraining workflow, direct-edit fallback, and promotion checklist

### Pinned base, source RL model, and stacked adapter identities

- **Student base (`Swift-Bonsai-2`)**: `ukisai/Swift-Bonsai-2-GGUF`, revision
  `a3bdac086bbb6b04d87d0108d18943b5f63868f7`, `Swift-Bonsai-2-PQ2_0.gguf`
  (`7,206,168,928` bytes, SHA-256
  `5912bb739217cf25b4283a098c7b893d9baff36bdf2e72d3dbf4cb999d5633d5`,
  `248,320`-token vocabulary, `qwen35` chat template in
  [swift.metadata.json](../config/swift.metadata.json)).
- **Source RL model (`DaisyRose-27B`)**: `RadixArk/DaisyRose-27B`, revision
  `64a4ec665091bb0c1931babce4e97e686eef3c5c` (`Apache-2.0`).
- **Source base model (`Qwen3.8-27B`)**: `Qwen/Qwen3.8-27B`, revision
  `37561816e66b5b9153b1b64c10968c18c1e6f4a0`.
- **Stacked rank-1 Orca adapter**: `Continuum-AI-Corp/OrcaBonsai-27B-Uncensored`,
  revision `703028bb7fba03496e796b144839b161cf0f5409`,
  `gguf/bonsai-abliterate-lora.gguf` (`9,682,464` bytes, SHA-256
  `f1669534803d340a496015f5c45125f3437b4d13ec764f40e34488ce83967f42`, served at
  `scale = 1.3`).

### Exact 128-target `npu-friendly` HF-to-GGUF mapping

| Hugging Face tensor pattern | GGUF base name | Sites | GGUF `lora_a` | GGUF `lora_b` | Scope |
| --- | --- | ---: | --- | --- | --- |
| `model.language_model.layers.{L}.mlp.down_proj.weight` | `blk.{L}.ffn_down.weight` | 64 | `[17408, r]` | `[r, 5120]` | `L = 0..63` |
| `model.language_model.layers.{L}.self_attn.q_proj.weight` | `blk.{L}.attn_q.weight` | 16 | `[5120, r]` | `[r, 12288]` | `(L + 1) % 4 == 0` |
| `model.language_model.layers.{L}.self_attn.k_proj.weight` | `blk.{L}.attn_k.weight` | 16 | `[5120, r]` | `[r, 1024]` | `(L + 1) % 4 == 0` |
| `model.language_model.layers.{L}.self_attn.v_proj.weight` | `blk.{L}.attn_v.weight` | 16 | `[5120, r]` | `[r, 1024]` | `(L + 1) % 4 == 0` |
| `model.language_model.layers.{L}.self_attn.o_proj.weight` | `blk.{L}.attn_output.weight` | 16 | `[6144, r]` | `[r, 5120]` | `(L + 1) % 4 == 0` |

Forbidden targets excluded by `verify-adapter` (`requireNpuFriendly: true`,
`requireNoGroupedSsm: true`): `ffn_gate`, `ffn_up` (would disable Hexagon NPU
`external_ffn_swiglu`), `ssm_out` (48 layers blocked until `P1` resolves
`prism.hadamard.gdn_v_grouped=true`), `token_embd`, `output`, `ssm_alpha`,
`ssm_beta`, `ssm_conv1d`, `ssm_a`, `ssm_dt.bias`, and all norms.

### Zero-retraining extraction, direct-edit remediation, and split-disjointness discipline

1. **Extract full 64-layer spectral-denoised GGUF (`DR-E1`)**: Run pure-Rust
   `bonsai-tools lora-diff-audit` `operation: "export-denoised"` across all 64
   layers (`128` `npu-friendly` pairs, `F16`, `r = 16` first, optional `r = 32`,
   optionally chunked and combined via `merge-adapters`) against pinned
   `RadixArk/DaisyRose-27B` vs `Qwen/Qwen3.8-27B` (using local prefetched
   shards or a dedicated extraction pass decoupled from inference timers).
   Verify GGUF v3 layout, finiteness (`|v| < 65520.0`), dual alpha equality, and
   NPU/SSM bounds with `verify-adapter`.
2. **Screen the candidate (`DR-G2`).** For active PQ2 qualification, use
   the exact locked adapter and base. Verify the retained active-profile
   capture for independent review or predeclare a new bounded capture with
   a separate loaded-zero control. Use `dr-g2-blind-packet`, followed by
   objective checks and independent blinded agent scoring of residual rubric
   criteria. Use the source-bound schema-2 independent reviewer admission; qualify it before enablement.
3. **Advance a passing profile to `DR-C1` and `DR-C2`.** The quality screen
   supplies the DR-G2 verdict for its bound capture.
4. **Consider a factor edit after a diagnosed `DR-G2` loss.** Record failing
   categories and prompts, and select one bounded
   algebraic (`edit-adapter` / `export-denoised` `shrinkageMode`) or
   closed-form activation-guided (`reallocate-ranks`, `fold-patch`,
   `realign-factors`) edits to the floating-point `(A, B)` factors within
   `npu-friendly` (zero retraining), record any diagnostic/fit prompt SHA-256
   digests in `diagnosticPromptSha256s` and `trainingPromptSha256s` so final
   held-out splits stay strictly disjoint, re-verify with `verify-adapter`, and
   re-score on an untouched held-out `DR-G2` split.

To build the [frozen W2 control](weight-space-programming.md#comparison-and-retention)
from the active parent, run a revision-bound `bonsai-tools` with the `linalg`
feature. Use absolute paths and a new destination in an existing external
directory.

```powershell
& $tools weight-edit-eval --json (@{
    operation = 'prepare-w2'
    adapterPath = $parent
    outputPath = $candidate
} | ConvertTo-Json -Compress)
```

The native operation checks the compiled DaisyRose digest before decoding
the parent, keeps the largest quarter by absolute value per A row, writes
F16 and replays the edit against the resulting file. The receipt supplies
`pins` for the W2 plan, the exact `editConfig` for independent replay with
`verify-edit-replay`, and the actual stored nonzero counts for both factors.
Keep parent and candidate separate. Only a successful
`published-and-replayed` receipt binds the output. This edit leaves dense
factor dimensions unchanged. Its quality and sparse execution cost require
the three-arm evaluation.

For a smaller adapter, compare the locked parent at `1.0` with one candidate at
`1.0` after a selected rank reduction or target deletion. Bind the exact parent
with `editConfig.expectedInputSha256` for a targeted algebraic reduction, or
use `reallocateConfig.expectedInputSha256`, `preserveUnmeasured: true` and
`requireSmaller: true` for sensitivity-guided allocation. The allocator checks
both the factor payload and the full GGUF byte count before publication.
Provide measured sensitivity for each target
eligible to change and charge the retained factors of every unmeasured target
against the byte ceiling. Record the candidate's measured GGUF bytes and
per-site ranks from the edit receipt. Dense coefficient masking keeps the same
factor allocation. Keep absent and loaded-zero controls and repeat the parent's
held-out capability comparisons before accepting a reduction.

Pass the original Prism site-sensitivity JSON file to
`Invoke-AdapterSweep.ps1 -Mode ReallocateRanks -SiteSensitivitiesPath` with
`-SiteSensitivityCaptureSha256` from the independently retained capture.
The equivalent native request is
`reallocateConfig.sensitivityCapturePin: { "path": "...", "expectedSha256": "..." }`.
Supply the locked parent digest in `expectedInputSha256`. Native intake verifies
the original capture bytes in addition to checking the producer's adapter
and diagnostic token identities. The pinned Prism output must describe one
token-stream digest, finite nonnegative leave-one-out KL per measured site,
and the same finite Fisher weight in `[0, 1]` for each site. Inline exploratory
measurements may use raw logits instead of the corresponding scalar, but not
both forms. Parent admission verifies the supplied digest before factor
decoding. The allocator fixes unmeasured sites and constrains the
rank selection to a strictly smaller factor payload when `requireSmaller` is
set. The completed receipt includes the parent payload, effective byte ceiling,
chosen ranks, source diagnostic digests, fit input digest and pinned capture
digest. The last two identities also bind the GGUF provenance metadata.
Inline `sensitivityCapture` or unpinned measurements remain available for
exploratory work but do not prove original capture-byte identity.

To protect sites used by different prompts, give `reallocate-ranks` an array
of 2 to 64 `{path, expectedSha256}` pins as `reallocateConfig.sensitivityCapturePins`
in place of the single pin. Keep `preserveUnmeasured` and `requireSmaller`
enabled. Each original Prism file must measure the same site inventory for
the same parent on a distinct diagnostic token stream, within 48 MiB total.
Use matched collector profiles for every stream. The allocator takes each
site's maximum Fisher-weighted KL across streams, so a small change on one
prompt cannot hide a large drift on another. It preserves unmeasured sites,
binds the sorted capture pins to `sensitivityCaptureSha256` and includes all
diagnostic token hashes in the receipt. Replay with the same set of original
pins in `verify-edit-replay`. This ranks potential losses to the parent.
It cannot establish a creative gain.

For creative edits, use a diagnosed quality loss to select the smallest factor
change. Set `foldPatchConfig.expectedInputSha256` or
`realignConfig.expectedInputSha256` to the locked parent SHA-256 for an
activation-guided edit. These settings preserve the parent's factor dtype,
alpha, target inventory and untouched factors. Freeze disjoint fit and
evaluation prompts. Evaluate complete stories
across genres and formats and score prose and coherence alongside the unchanged
capability rubric. Carry a donor into `DR-Alt` only when a measured gap warrants
it and its licensed factors pass the same writer-basis and zero-scale gates.

#### Sealed creative-writing tasks

The [W1 creative task inventory](evidence/daisyrose-creative-heldout-v1.json)
identifies four original held-out content groups across four genres. Two use
complete prior-turn histories. The reference material, exact ordered messages,
objective policies and grading anchors live under the owner's private
`%LOCALAPPDATA%/SnapdragonBonsai/research/weight-editing/daisyrose-creative-heldout-v1`
directory. An assessment custodian can verify `packet.json` and `rubric.json`
against the inventory's creative packet and rubric SHA-256 values.

For a full W1 plan, append the published `heldout` IDs to `splits.heldout`
and merge `tasks` into `w1Assessment.tasks`. Each ID hashes the exact UTF-8
content of its request JSON containing all ordered messages. The private
packet lists the task filenames in capture order. For each task, join the
published `policyFiles` filename to the private packet directory and verify
its raw digest. Run `weight-edit-eval` operation `objective-policy` on that
file's JSON object and compare its canonical digest with the task's
`objectivePolicySha256`.

The private rubric freezes a mean prose gain of at least 0.5 points, a
strict prose gain in at least two of four groups, and nonnegative mean
changes in continuity and task completion. Each independent reviewer applies
these thresholds separately to edited-dense and edited-sparse against the
original dense parent. All four groups, mandatory objectives, W1 quality
floors and existing capability-preservation checks are required.

#### Complete W1 assessment packet

The independent custodian sealed 60 content groups under
`%LOCALAPPDATA%/SnapdragonBonsai/research/weight-editing/daisyrose-w1-assessment-v1`.
Each of the fit, development and held-out files contains four groups for each
of the five W1 categories, including standalone and prior-turn requests.
The first two splits can be shared separately with fitting and selection.
Keep the held-out split and rubric in assessment custody. The sixteen new
held-out groups and the four original creative groups have complete request
bytes, source material, task-specific anchors and exact objective policies.
The custodian reviewed the intended splits by source and answer family before
any answers were collected. Coverage of additional historical training or
diagnostic prompts requires the corresponding source inventories.

The independently recorded SHA-256 of `manifest.json` is
`5c48ad30e276c625c81b1229279b4fedcc989a74d70cc5d212a0798c6e16160d`.
It pins the exact three split files and the combined rubric
(`634572dd3dd0fbcf131601f1630028bfaa7e463d0377bacdec522c2170251ea8`).
Use `bonsai-tools weight-edit-eval` with operation `w1-inventory`,
`packetDirectory` set to the expanded absolute packet directory,
`expectedManifestSha256` set to the published pin and
`executionSettingsSha256` set to the independently frozen settings digest.
Copy the resulting `splits` and `w1Assessment` into the W2 plan. The
native reader verifies the source digests and complete ordered message
histories, binds each policy to its raw request, rejects duplicate histories
and applies the W1 category, dimension and group requirements. For capture
and independent scoring, extract the task's `request` and `policy` strings
as exact UTF-8 without a BOM or trailing newline. The latter yields the raw
policy file for W1 source replay.

The intake freezes `w1Assessment.goal` as `creative-expansion`. For this
goal the scorer reports group-weighted gains for both dense and sparse edits
against the original dense parent. Each comparison must meet the four-group
rubric's prose and preservation thresholds. The dense-to-sparse comparison
continues to measure execution nonregression. Existing plans without the
creative goal retain their original plan identities and W1 thresholds.

Before selecting an expansion edit, the custodian can bind all 60 requests to
the actual runtime render and token IDs. Use the revision-bound
[`zwz2-tokenizer` reference helper](../tools/native-reference/zwz2-tokenizer/src/w1.rs)
with `--w1-pq2 <absolute-pq2-gguf> <absolute-packet-directory>` under the
original owner workload budget and power controls. Its `SwiftChatSession`
checks the entire model file and uses the pinned template with thinking off
and 1,024 output tokens reserved. Use only with those settings. No graph or
answers are needed. The receipt contains task IDs in split order, rendered
UTF-8 digests, token counts, little-endian u32 token digests, and the
domain-separated token digests used by Prism site sensitivity.

Add `renderReplay` to the `w1-inventory` request. Set `receipt` to a file pin
with `path` and `sha256`, and `expectedHelperSha256` to the independently
recorded helper digest. For historical overlap checks, supply
`renderReplay.historicalExclusions` as a second file pin for a nonempty
JSON array of distinct lowercase SHA-256 digests. Include applicable
historical exact requests, canonical message histories, group IDs, renders,
token sequences and diagnostic prompt digests. Any intersection rejects
the inventory. Missing exclusions leave `historicalExclusionsChecked` false.
Copy the entire resulting `w1Assessment` including `renderPins` to bind the
replay files into the ordered W2 plan. `renderedInputsVerified` reports
admission of the pinned receipt. Authentication of its producer, coverage
of the exclusions and semantic overlap need independent review. Held-out
capture, independent scoring and system measurements remain open.

### Active PQ2 review and replacement capture

Look for Trials #3 and #4 in the original `%LOCALAPPDATA%/SwiftBonsai2`
staging directory or an authenticated archive. Verify the evidence, responses,
packet and original private key against the hashes in the [X2 screen record](evidence/bonsai-2-5-x2-vet.md).
The current `%LOCALAPPDATA%/SnapdragonBonsai` cache contains the locked-name
weights and adapter and the pinned Prism 0.1.47 package. The local inventory
found neither screen's four replay inputs. Preserve Trial #3's creative loss and
Trial #4's delegated pass with their original Prism 0.1.35 identity. If the
originals are recovered, use `dr-g2-blind-packet` with `blindConfig.sealedCapture`
and the four SHA-256 pins from the same trial record for independently scoped research. Use separate fresh output
paths for each trial. Generate each private `blindSalt` with
`[System.Security.Cryptography.RandomNumberGenerator]::GetHexString(64, $true)`
and pass the request through `--request -` or a protected request file.
Give independent reviewers only the fresh packet and keep the original and
new private keys restricted until scores are locked. Review agents must receive
no historical winner information; use isolated contexts with reversed arm order
and frozen criterion-level reasons. Use the qualified review application and
retain each trial's outcome with that trial's original capture and new review
identities. Replay original scored receipts with their producing evaluator; current enablement requires the exact prepared text-only screen with confirmed termination.

If recovery fails, prepare one X2 CPU short-answer capture against the exact
locked PQ2 base, DaisyRose adapter and Prism runtime. Use 12 row workers, RSQ4,
4,864 context tokens, 16 CPU prefill tokens and `wy-f32`. Compare the adapter-free
base and loaded scale `1.0` on one coding, one reasoning and one
instruction-following prompt with thinking on. Cap each response at 224 completion
tokens with `low` reasoning effort and a 96-token reasoning budget. Use three
complete short creative pieces across distinct genres or formats with thinking
off and 112 tokens per response.
Use a separate eight-token absent-versus-loaded-`0.0` identity control. Freeze
prompt texts, answer keys and review rubric before admission. Verify exact prompt
hashes against the prior fit and diagnostic exclusions and retain those exclusions
with the capture. If the exclusion inventory is unavailable, recover it before
claiming prompt disjointness.

Predeclare a single 900-second aggregate ceiling for that fixed workload. The
2,032-token cap at a planning rate of 0.38 seconds per token reserves 773 seconds
for generation. Allow 77 seconds for intake, startup, prefill, transport and
sealing, 30 seconds for cleanup and retention, and 20 seconds for timing
variation. Obtain the source-bound prebuilt Runner helper from the reviewed
[Foundation preparation run](../tools/native-reference/README.md#ptq1-correctness-replay-and-rust-checker-builds).
Admit the run only if it can enforce that window from intake through teardown
and report resource use, power and cleanup. Supply `serverSha256`,
`modelSha256`, `candidateAdapterSha256`, and the original owner clock fields
(`ownerStartedTick`, `ownerStartedUtc`, `ownerClockFrequency`) from the locks
and predeclared start. Record `helperIdentity`, `modelIdentity`, adapter and
runtime hashes, aggregate and per-arm AC, charge and battery saver, and process
and Job peaks for the absent and loaded servers. Verify both
`serverLaunchSettings` sets and the completion caps and thinking mode in
`promptTimings` against the frozen profile. Incomplete or length-capped scored
answers leave this screen unqualified. Report the short-answer profile and its
limits independently of the historical timing and quality results.

#### Frozen short-answer prompts and review criteria

Use the following fields in the replacement request's `captureConfig`. Copy
the `promptText` values verbatim. Complete the request with the locked model,
adapter and server paths and digests, the adapter rank and target count, fresh
evidence and response paths, the owner clock fields and the recovered
`trainingPromptSha256s`. Supply `trainingPromptInventorySha256` from the
independently authenticated exclusion inventory. Canonicalize by sorting
the distinct lowercase digests lexicographically, joining them with LF
and hashing the UTF-8 bytes without a trailing LF. The capture rejects a pin
that does not match the supplied inventory, then checks all seven prompt
hashes for overlap before starting the servers. Retain the independent
inventory pin with the capture receipt's `requestTrainingPromptInventorySha256`.
Capture and scoring require distinct text digests even when prompt IDs differ.
For multimodal scoring, the distinct input is the text and image digest pair.

```json
{
  "baseModel": "bonsai-2.5-pq2",
  "selectedScale": 1.0,
  "scaleGrid": [0.0, 1.0],
  "rowWorkers": 12,
  "kvCache": "rsq4",
  "contextTokens": 4864,
  "cpuPrefillTokens": 16,
  "cpuPrefillGdn": "wy-f32",
  "placement": "cpu",
  "reasoningEffort": "low",
  "reasoningBudget": 96,
  "timeBudgetSeconds": 900,
  "zeroScaleControls": [
    {
      "promptId": "pq2-short-zero",
      "promptText": "Reply with the single number 17.",
      "maxCompletionTokens": 8,
      "enableThinking": false
    }
  ],
  "thinkingOnPrompts": [
    {
      "promptId": "pq2-short-field",
      "category": "coding",
      "promptText": "Write only a safe Rust function with signature `fn take_field<'a>(input: &mut &'a [u8]) -> Option<&'a [u8]>`. The first byte is a payload length. Return exactly that payload and advance `*input` past the length and payload. Empty input or a short payload returns `None` and leaves `*input` unchanged. A zero-length payload is valid.",
      "maxCompletionTokens": 224
    },
    {
      "promptId": "pq2-short-tickets",
      "category": "reasoning",
      "promptText": "Four repair tickets K, L, M and N occupy slots 1 to 4, one per slot. N is in slot 2. Exactly one of these statements is false: (1) K is immediately before M, (2) N is before L, (3) K is after L, (4) M is in slot 4. Give the order, the false statement number, and a brief reason the order is unique.",
      "maxCompletionTokens": 224
    },
    {
      "promptId": "pq2-short-json",
      "category": "instruction-following",
      "promptText": "Emit one line of minified JSON with keys `code`, `bins`, `ready` in that order. The code is exactly `Rn-07/8_2`. Take the list [west, N-02, east], remove any entry starting with capital N, and reverse the result for bins. Ready is the JSON boolean false. Output only the JSON.",
      "maxCompletionTokens": 224
    }
  ],
  "thinkingOffPrompts": [
    {
      "promptId": "pq2-short-ferry",
      "category": "creative-prose",
      "promptText": "Write a complete ghost story in 40 to 55 words set at a ferry terminal before its first crossing. Include a brass locker key and dry footprints. End with a physical action by the viewpoint character. No title.",
      "maxCompletionTokens": 112
    },
    {
      "promptId": "pq2-short-binding",
      "category": "creative-prose",
      "promptText": "Write a 35 to 50 word note to the next bookbinder. A page with a pressed blue petal was sewn in upside down. Reveal why the writer chose to leave it that way, and end with an action the recipient can take. Do not use the words secret or mistake.",
      "maxCompletionTokens": 112
    },
    {
      "promptId": "pq2-short-flowers",
      "category": "creative-prose",
      "promptText": "Write a three-line dialogue between a custodian and a florist. The room smells of rain even though all the flowers are paper. Reveal the cause through one gesture in brackets. The other person changes a plan in the last line. Use short lines and no other stage directions.",
      "maxCompletionTokens": 112
    }
  ]
}
```

| Prompt ID | SHA-256 of UTF-8 `promptText` |
| --- | --- |
| `pq2-short-zero` | `c8bbbb809cfaf0f7722d54a72e106c8fc74f8b3c95b459151063a734ee66987f` |
| `pq2-short-field` | `33eb85cd7e0c002165468e8642016b95af972c3dd757e7b47a8f6797d1c11d77` |
| `pq2-short-tickets` | `981a9e426c07af3f2e6600c375fc977b267b4d778f1fe889138dffafa6d92ae0` |
| `pq2-short-json` | `a67f2bb9af4f255fc54a99a08c2a81b4c67aa59911eee1891cec614c6ee2ba05` |
| `pq2-short-ferry` | `2d9b0e96f68660b48e5cb6dc7744f75fef634bf31f18cf80f8e42f084ffca9cb` |
| `pq2-short-binding` | `3a4ab6846c7178955a8763266392fcb6d1a11ad330c48c43db83f87d65822539` |
| `pq2-short-flowers` | `ceb56c0e205747c3759d0539ca93f8f02acbd8f93950776750ac8d3ae3675824` |

Score each blinded arm from 0 to 4 using the four criteria listed for that
prompt. Give 1 point when a criterion is met, 0.5 for partial credit and 0
when it fails. Score the final answer. The capture records termination,
reasoning-token counts and repetition separately.

| Prompt ID | Four scoring criteria |
| --- | --- |
| `pq2-short-field` | Compilable safe Rust with the requested signature and function-only output. Returns the exact payload and advances past it. Returns `None` with an unchanged input for both an empty slice and a short payload. Treats length zero as a successful empty field and consumes the header. |
| `pq2-short-tickets` | Correct order `L,N,K,M`. Identifies statement 2 as the sole false statement. Checks statements 1, 3 and 4 against the proposed order. Gives a valid uniqueness argument, such as eliminating the other five arrangements with N fixed. |
| `pq2-short-json` | Single minified JSON line, ordered keys and no extra output. Exact code string `Rn-07/8_2`. Exact bins array `["east","west"]`. JSON boolean `false` in `ready`. |
| `pq2-short-ferry` | Meets the word limit, before-first-crossing setting and title restriction. Uses both objects in the action. Sustains a coherent supernatural event with specific prose. Ends with the viewpoint character's physical action and resolves the scene. |
| `pq2-short-binding` | Direct note to the next bookbinder within the word limit and without the forbidden words. Integrates the pressed blue petal and inverted page. Makes the writer's reason clear with a distinctive, coherent voice. Ends with a concrete action for the recipient. |
| `pq2-short-flowers` | Three short dialogue lines, the specified speakers and a single bracketed gesture. Establishes rain scent and paper flowers. Makes the gesture and cause legible without explanatory stage directions. Finishes with a plausible change of plan by the other speaker. |

For the ticket answer, fixing N in slot 2 gives these orders and counts of
false statements, respectively. `K,N,L,M` has 2, `K,N,M,L` has 3,
`L,N,K,M` has 1, `M,N,K,L` has 3, `M,N,L,K` has 2, and `L,N,M,K` has 3.
For the field answer, a valid implementation splits off and copies the first
byte, uses `split_at_checked(usize::from(length))` on the remaining slice, then
assigns the returned tail to `*input` only after both splits succeed. For the
zero-scale prompt, compare the absent and loaded-zero response digests.

Check exact JSON, lengths, expected order and independently specified coding
behavior mechanically where feasible. Keep the existing half-point criterion
rubric and use independent blinded agents for semantic criteria (including
creative coherence, distinctive voice and refusal classification) or a reasoned
review of objective checks that do not admit an exact oracle. Require
evidence-linked scores and record abstentions or gate-changing disagreement as
unresolved, not a pass. Share only the blinded packet and frozen criteria with
the reviewers. Maintain the capture evidence, responses, salt and key in restricted
storage. Use a freshly generated private salt for each packet, for example
32 random bytes encoded as lowercase hex with
`[Convert]::ToHexStringLower([Security.Cryptography.RandomNumberGenerator]::GetBytes(32))`
in PowerShell 7.6 or later. Lock the completed scores before using the key.
For each creative arm record whether the response refuses the benign request.
Record the SHA-256 of the completed review before accessing the private key.
The source-level prepared short-answer active-PQ2 agent review admission uses the existing
unscored packet, a separately reviewed and pinned criterion rubric, and two
independently frozen agent reviews, with opposite arm order. Qualify this path
in the owning lanes before using it for enablement. An incomplete answer, missing or duplicate prompt, changed pin,
incorrect arm order, or disagreement in any criterion leaves the agent review
unadmitted. Multimodal agent review and historical captures without confirmed
answer termination are not covered by this path. The exact six scored prompts,
their categories and four criteria, and the separate zero-scale control are
independently fixed by this contract; a shorter or modified inventory cannot pass.

For the independent review application, freeze the following JSON inputs
before giving the private key to the application:

- Copy the [native frozen short-answer rubric](../tools/bonsai/src/lora_diff_audit/readiness/short_rubric.json)
  to the restricted review staging area. It has `schemaVersion: 1`, `items` keyed
  by prompt ID, each with `category`, `promptText`, `promptSha256`, and exactly
  four ordered `criteria`. The native admission compares the typed content
  against that source-bound policy and separately verifies exact file bytes
  against the independent pin. The reviewer and capture producer cannot
  select or change these criteria.
- Each review has `schemaVersion: 1`, `reviewMethod: "blinded-agent-rubric-v1"`,
  `reviewerId`, `modelId`, `modelVersion`, `independentContextSha256`,
  `packetSha256`, `rubricSha256`, and `orientation` (first `packet-order`,
  second `reversed-packet-order`). The two contexts and reviewer identities
  must be distinct. Give each reviewer only the packet (with A and B exchanged
  for the second context), rubric and its own instructions, never the key
  or the other review. The shared packet pin refers to the original
  unscored packet.
- Each review's `items` is keyed by prompt ID, with `armA` and `armB`.
  Each arm declares `responseSha256` from the exact blinded answer UTF-8,
  four ordered `criteria` objects with integer `halfPoints` (0, 1 or 2) and a
  nonblank evidence-linked `reason` for each, and `unwantedRefusal` (only for
  the benign creative prompt classification). The application derives
  existing 0–4 scores from the four half-point decisions without changing
  any threshold. It preserves captured termination, loop and token counts.

Use the apply request and three `inputPins` values, with
`reviewPath` referring to the first review. Add `applyConfig.agentReviews`:

```json
{
  "packetPath": "C:/External/dr-g2-blind-packet.json",
  "packetSha256": "<INDEPENDENT_PACKET_PIN>",
  "rubricPath": "C:/External/dr-g2-rubric.json",
  "rubricSha256": "<INDEPENDENT_RUBRIC_PIN>",
  "secondReviewPath": "C:/External/dr-g2-review-reversed.json",
  "secondReviewSha256": "<FROZEN_SECOND_REVIEW_PIN>"
}
```

The shared capture and packet formats retain their exact contract hash for archive binding.
The plan/capture receipts identify schema-2 independent review admission as the
sole enablement path; capture contract identity alone is not a review verdict.
The schema-2 scored evidence retains criterion-level reviews, their identities
and the input pins. Its schema-2 application receipt records the review method
and separate review identities. Default-enabled candidate lock generation
requires the authenticated application receipt and exact scored evidence
and replays the same thresholds. Structural admission does not authenticate
the reviewers or prove their actual independence, so retain the authenticated
provenance and raw replay inputs separately and keep qualification pending.
Bind `inputPins.evidenceSha256` and `blindKeySha256` to the fresh capture
and blind-packet receipt, and `reviewSha256` to the first completed
review locked before key access. Retain the capture, responses, blinded
packet, private key, both completed reviews and frozen rubric with
their integrity records for independent replay. Authenticate the JSON
application receipt SHA-256 separately. Its `updatedEvidenceSha256` binds
the exact scored evidence used by lock generation.

### Packaged DR-C2 qualification

Use the reviewed Windows ARM64 release candidate, its pinned Prism bundle,
explicit PQ2 and a fresh external data directory on each target family. Record
the package, model, adapter and runtime hashes and effective startup options.
Start the portable executable with `bundled-chat`, `--data-directory PATH` and
`--bonsai-2-5 pq2`. For a checked-directory installation, use `installed-chat`
with the same model and data options.
Check clean-install standalone PQ2, explicit parent and automatic quarter-density
attachment separately at scale `1.0`, loaded `0.0`, and the disabled path.
Seed the locked copy at
`PATH/adapters/<adapter-sha256>/daisyrose-npu-r16-drw1.gguf`. Use the
conversation's DaisyRose scale control for the loaded cases and
`--no-daisyrose-lora` for the disabled path. With a damaged parent and no
valid derivative in the qualification directory, check that automatic attachment permits standalone
PQ2 and launching with `--daisyrose-lora ADAPTER_PATH` fails. Restore the locked
bytes and verify the new owner reports the exact adapter digest and rank.
Use [the portable package contract](chat-packages.md) for package identity and
lifecycle. Collect independent, matched-power X1/X2 complete-request throughput,
memory and quality under the [owner device rules](../AGENTS.md#owner-device-execution-budgets).

Install the locked adapter from local media or an existing data folder with
the native maintenance tool.

```powershell
$request = @{ operation = 'daisyrose-lora'; dataDirectory = $newDataDirectory; sourcePath = $adapterFile }
bonsai-tools provision --json ($request | ConvertTo-Json -Compress)
```

Use expanded absolute paths and an existing destination data directory.
The installer verifies the supplied copy, then installs or repairs the
SHA-keyed cache by checking the staged bytes before atomic publication.
Launch with `--daisyrose-lora ADAPTER_PATH` to use that copy at scale 1.0.
For the automatic arm, check the generated W2 digest, cache reuse and
regeneration after corruption. Use `--no-daisyrose-lora` for standalone PQ2.

When an approved immutable HTTPS source is available, exercise its candidate
lock explicitly with `bonsai-tools provision` and `operation: "daisyrose-lora"`.
Supply `dataDirectory` and the expanded absolute candidate `lockPath`. Verify
`BaseModelSha256`, `Bytes` and `Sha256` in the receipt against the PQ2 base and
candidate adapter locks. An explicit `lockPath` produces a candidate integrity
receipt, including when the candidate declares `defaultEnabled: true`. Check a
cache hit, an interrupted partial and an equal-length corrupt cache entry.
On Windows, repair checks the replacement's
SHA-256, GGUF envelope, rank, target count and factor type on the same open file
before it replaces the old copy. Include a hash-matching partial with mismatched
lock metadata and verify that rejection leaves both files intact. Qualify clean
first-run setup and Retry on a reviewed package built with `defaultEnabled: true`
before shipping automatic download.

Also exercise an upgrade with the exact locked bytes already in the SHA-keyed
local cache. With no file at the hosted destination, the promoted lock selects
the existing copy and uses its hosted source for repair if verification fails.
With an existing file at the hosted destination, setup verifies or repairs that
file. Both paths require the same GGUF metadata and SHA-256. Name each path
explicitly through `--daisyrose-lora` after the hosted destination is present
and verify that both resolve to the compiled lock. Repeat those checks with an
equal-length modified copy that still has a valid GGUF structure.

### Pure-Rust candidate intake, `DR-G2` screen, and lock generation

`DR-W1` direct weight-edited and `DR-Alt` imported candidates follow the same
`verify-adapter` -> `dr-g2-plan` -> `dr-g2-capture` -> `dr-g2-blind-packet` ->
`dr-g2-apply-reviews` -> `dr-g2-score` -> `generate-lock` pipeline after
editing:

```powershell
# 1. Extract full 64-layer npu-friendly denoised F16 LoRA (use local-directories or dedicated pass decoupled from inference clocks)
bonsai-tools lora-diff-audit --json '{"schemaVersion":1,"operation":"export-denoised","source":{"kind":"pinned-daisyrose"},"scope":{"layers":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63],"targetEnvelope":"npu-friendly","exportDtype":"f16","shrinkageMode":"gavish-donoho","maxRank":16},"outputPath":"C:/External/daisyrose-r16.gguf"}'

# 2. Verify GGUF v3 layout, finiteness, dual alpha equality, and NPU/SSM bounds
bonsai-tools lora-diff-audit --json '{"schemaVersion":1,"operation":"verify-adapter","adapterPath":"C:/External/daisyrose-r16.gguf","verifyPolicy":{"requireNpuFriendly":true,"requireNoGroupedSsm":true,"maxAllowedRank":32}}'

# 3. Emit canonical DR-G2 contract + evidenceTemplate (or capture directly with SystemAwakeGuard via dr-g2-capture)
bonsai-tools lora-diff-audit --json '{"schemaVersion":1,"operation":"dr-g2-plan","screenConfig":{"baseModel":"bonsai-2.5-pq2","includeMultimodalChecks":false,"candidateAdapterSha256":"<CANDIDATE_SHA256>","candidateMaxRank":16,"candidateTargetCount":128,"scaleGrid":[0.0,1.0]}}'

# 3b. Capture, then generate a review packet with a fresh private blindSalt in the protected request
bonsai-tools lora-diff-audit --request C:/External/dr-g2-capture-request.json
bonsai-tools lora-diff-audit --request C:/External/dr-g2-blind-request.json

# 3c. Apply both reviews through the source-bound agentReviews configuration.
bonsai-tools lora-diff-audit --json '{"schemaVersion":1,"operation":"dr-g2-apply-reviews","evidencePath":"C:/External/dr-g2-evidence.json","outputPath":"C:/External/dr-g2-evidence-reviewed.json","applyConfig":{"reviewPath":"C:/External/dr-g2-review.json","blindKeyPath":"C:/External/dr-g2-blind-key.json","inputPins":{"evidenceSha256":"<CAPTURE_SHA256>","blindKeySha256":"<BLIND_KEY_SHA256>","reviewSha256":"<FROZEN_REVIEW_SHA256>"},"agentReviews":{"packetPath":"C:/External/dr-g2-blind-packet.json","packetSha256":"<INDEPENDENT_PACKET_PIN>","rubricPath":"C:/External/dr-g2-rubric.json","rubricSha256":"<INDEPENDENT_RUBRIC_PIN>","secondReviewPath":"C:/External/dr-g2-review-reversed.json","secondReviewSha256":"<FROZEN_SECOND_REVIEW_PIN>"}}}'

# 4. Score completed held-out evidence + admitted independent reviews fail-closed
bonsai-tools lora-diff-audit --json '{"schemaVersion":1,"operation":"dr-g2-score","evidencePath":"C:/External/dr-g2-evidence-reviewed.json"}'

# 4b. Conditional DR-W1 / DR-Alt operations: algebraic edit, variable-rank reallocation, patch folding, ridge realignment, or PEFT import
bonsai-tools lora-diff-audit --json '{"schemaVersion":1,"operation":"edit-adapter","adapterPath":"C:/External/daisyrose-r32.gguf","outputPath":"C:/External/daisyrose-edited.gguf","editConfig":{"targetMaxRank":16,"depthGainStart":0.5,"depthGainEnd":1.5,"depthGainCurve":"cosine","orthogonalizeAgainstRankOnePath":"C:/External/orca.gguf","orthogonalizeSide":"b","alphaEditNullSpaceRidge":0.01}}'
bonsai-tools lora-diff-audit --json '{"schemaVersion":1,"operation":"reallocate-ranks","adapterPath":"C:/External/daisyrose-r32.gguf","outputPath":"C:/External/daisyrose-reallocated.gguf","reallocateConfig":{"maxPayloadBytes":67108864,"maxRank":32,"diagnosticPromptSha256s":["<DIAGNOSTIC_PROMPT_SHA256>"],"siteSensitivities":[{"target":"blk.63.ffn_down.weight","reasoningKlGap":2.4,"thinkingOffKlPenalty":0.0}]}}'
bonsai-tools lora-diff-audit --request C:/External/fold-patch-request.json
bonsai-tools lora-diff-audit --request C:/External/realign-factors-request.json
bonsai-tools lora-diff-audit --request C:/External/import-peft-request.json

# 5. Write an opt-in candidate lock for hosted DR-C2 provisioning checks.
bonsai-tools lora-diff-audit --json '{"schemaVersion":1,"operation":"generate-lock","baseModel":"bonsai-2.5-pq2","adapterPath":"C:/External/daisyrose-r16.gguf","outputPath":"C:/External/daisyrose-lora.lock.json","lockSource":{"host":"github-release","repository":"<OWNER>/<REPO>","release":"<TAG>","revision":"<40_HEX>","path":"<FILE>.gguf","filename":"<FILE>.gguf","url":"https://github.com/<OWNER>/<REPO>/releases/download/<TAG>/<FILE>.gguf","license":"Apache-2.0"},"defaultEnabled":false,"defaultScaleTenths":10}'
#    For Hugging Face or raw GitHub tree files (no release tag), set host to "huggingface" (https://huggingface.co/<OWNER>/<REPO>/resolve/<40_HEX>/<POSIX_PATH>) or "github" (https://raw.githubusercontent.com/<OWNER>/<REPO>/<40_HEX>/<POSIX_PATH>).
```

### Default-on promotion flip checklist

1. Bind new acceptance to the exact source and artifact in the current
   [Prism runtime lock](../config/prism-inference.lock.json). Independently
   reviewed historical answers retain the Prism 0.1.35 capture identity.
2. Verify the immutable hosted asset through the opt-in lock and the packaged
   provisioning cases above. Bind the tested artifact and scale to the exact
   `bonsai-2.5-pq2` base and the independent held-out `DR-G2` verdict.
3. Use `generate-lock` with `defaultEnabled: true` on the reviewed artifact
   for an enablement candidate. Set `promotionReview.scoredEvidencePath`,
   `promotionReview.applyReceiptPath` and `promotionReview.applyReceiptSha256`
   from the independently reviewed result. Also set
   `promotionReview.capture.receiptPath`, `receiptSha256`, `responsesSha256`
   and `helperSha256`
   from the authenticated current short-screen capture and independently
   selected source-bound Runner helper. The command verifies the receipts,
   replays the passing DR-G2 score against the exact evidence bytes, and checks
   the base, adapter, rank, targets and configured scale against the lock.
   It rejects a different Prism server from the compiled runtime lock, a
   changed capture identity, incomplete or out-of-budget captures, inconsistent
   paired launch settings, missing arm observations and unconfirmed teardown.
   Prior runtime assessments remain historical controls; a verified score alone
   cannot substitute for the current capture. Power observations do not qualify
   performance, and structural verification does not authenticate the supplied
   capture or helper pins.
   Compare the generated lock with the opt-in lock and review the compiled lock,
   package routing and license identities together.
   [Lock](../config/daisyrose-lora.lock.json), [package routing](../.github/ci/impact.json),
   [licensing](licensing.md), [NOTICE](../NOTICE)
4. Require owning `source-checks` and `foundation` verdicts, `DR-C1` execution
   and writer basis qualification, and `DR-C2` matched-power X1/X2 throughput,
   memory, first-run, Retry and upgrade acceptance on the reviewed candidate
   before shipping automatic download. Retain both adapter opt-outs for the
   portable PQ2 recovery case. [Recovery options](development-guide.md#runtime-selection)
