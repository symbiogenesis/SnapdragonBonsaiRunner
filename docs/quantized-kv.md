# Native Snapdragon quantized KV

The [runtime lock](../config/prism-inference.lock.json) selects TurboQuant-inspired
**K4/V4 (`rsq4`)** for development on Snapdragon X1/X2. It is approximate;
actual-model quality, memory and device qualification remain pending under the
paired packet below. Larger windows and each device family need separate gates.
Explicit `f16` starts a comparison/recovery session. Requests and failed compressed
sessions cannot silently change precision. [PLAN.md](../PLAN.md#bounded-calibration-and-optional-precision)
owns remaining work.

## Source selection and current checks

The safe codec API is `kv_quant::Quantizer::{new, scalar}`. Graph construction
selects `graph::KvCachePolicy::{F16, Rotated4, Rotated4FittedValues, Rotated4Keys3Values}` explicitly;
generic graph constructors retain FP16 reference behavior. Normal `SwiftSession`
loaders, raw CLI generation with verified Bonsai weights and the private Prism
service default to `rsq4`; other raw CLI models retain FP16.
The raw generation CLI accepts
`--kv-cache f16|rsq4|rsq4vf|rsq4k3v` and records the policy and current graph identity in
its completion metadata. Tokenize mode rejects this generation-only option.

`SwiftSession::load_profile_with_kv_cache` and the private server's trusted
`--kv-cache` option expose the selected cache under the [memory-selected serving bound](swift-memory.md#memory-selected-serving-context).
Client request bodies cannot select precision. Non-FP16 readiness reports
`kv_cache` and the actual `startup_graph_identity`; the startup label remains
accurate when a later request changes the adapter scale. Runner's trusted launch
policy selects the cache from the exact reviewed runtime source and checks the
matching cache and startup graph identity. Application use requires a published, verified Prism bundle with that
source identity. Trusted launch parsing accepts `--kv-cache f16|rsq4|rsq4k3v`
without exposing precision in client request bodies. The current 0.1.34 pin admits
`f16` and `rsq4`; `rsq4k3v` remains rejected until a separately reviewed, source-bound
release delivers the K4/V3 profile and M1/M2 memory contract together. Its prepared
planner charges 14,848 KV and 29,920 process bytes per token, retaining two complete
caches, sequential scratch, metadata and the existing host/startup reserves.

The model-free capability inventory still lists the FP16 graph contracts and is
not the cache selector. Rotated-profile discovery remains follow-up integration
work; current cache selection relies on reviewed source and live readiness.

The sibling Prism checkout owns `src/kv_quant.rs`,
`src/graph/quantized_kv.rs` and its `docs/quantized-kv.md` runtime contract.
Runner's 0.1.34 pin consumes the reviewed codec implementation. Model-free codec
and graph controls do not establish full-model quality, usable
capacity, performance or device qualification. Require current-source owning
checks and the complete packet below for each selected profile.

## Scope and algorithm

Bonsai has 16 full-attention layers with four 256-channel KV heads per layer.
Compression applies to those keys and values. Its 48 Gated DeltaNet/convolution
layers retain their existing FP32 state; model weights, adapters, sampler and
output reservations are separate identities and costs.

The native Rust candidate combines inspectable algorithmic ideas:

| Source | Selected idea | Transfer boundary |
| --- | --- | --- |
| [TurboQuant paper](https://arxiv.org/abs/2504.19874) | Deterministic orthogonal rotation followed by symmetric Lloyd-Max scalar codebooks | Published distortion and downstream scores do not prove Bonsai quality or identical text. |
| [Qdrant engineering](https://qdrant.tech/articles/turboquant-quantization/) | CPU SIMD consumption, explicit normalization and real storage accounting | Embedding search is not KV softmax/value attention; the complete internal crate includes C helpers. |
| [turbovec](https://github.com/RyanCodrai/turbovec) | Packed-code scoring and ARM NEON kernels | A search index does not supply causal attention, weighted values or hybrid-state rollback. |
| [Standalone Rust KV implementation](https://github.com/SaschaOnTour/turboquant) | Small codec/cache interfaces and explicit compression modes | Its QJL-based modes have reported quality problems; its CUDA/mistral.rs path supplies no Snapdragon qualification. |

This is an original implementation from those concepts, with no external
TurboQuant dependency or copied third-party source. Retain research attribution.
Any later source reuse requires an immutable revision and an independent review
of the copied bytes, applicable licenses and notices.

The codec uses fixed 256-channel heads, three deterministic signed, normalized
Walsh-Hadamard passes and 3-bit or 4-bit packed scalar codes. A four-byte
little-endian per-head scale accompanies each record. Symmetric Gaussian
Lloyd-Max levels approximate the rotated distribution; no exact optimality or
negligible downstream loss is claimed. Queries rotate once, packed keys supply
scores directly and packed values accumulate in the rotated basis before one
inverse transform. Per-head/tile scratch is bounded, with no whole-history
expansion or retained FP16/F32 mirror.

K4/V4 is the selected development default; K4/V3 is the opt-in capacity candidate.
Their codebooks, transform/sign seed, normalization, layout version and arithmetic
must be sealed into the numerical identity. QJL residual sketches, fitted
anisotropy corrections and precision changes to recurrent state are excluded
until separately justified. An unbiased inner-product estimator alone does not
establish unbiased softmax, negligible quality loss or faster inference.

For future hybrid-architecture capacity extensions beyond uniform K4/V4:

- **[GateSight](research-register.md#hybrid-gated-deltanet-full-attention-and-multimodal-efficiency)
  (`arXiv:2610.14754`, tested on `Qwen3.8-27B`):** uses existing GDN write gates, decay and write
  magnitudes for query-agnostic KV eviction, compounding multiplicatively with `rsq4` if trained
  per-head scorers and rollback/retrieval gates pass.
- **[Who Asks, Who Answers](research-register.md#hybrid-gated-deltanet-full-attention-and-multimodal-efficiency)
  (`arXiv:2611.01909`):** identifies full-attention heads performing final retrieval lookup after
  GDN query formation, motivating retrieval-head protection under `U3` eviction or `rsq4k3v`.
- **[Lost in Rounding](research-register.md#hybrid-gated-deltanet-full-attention-and-multimodal-efficiency)
  (`arXiv:2611.12127`):** prohibits Round-to-Nearest (RTN) `bf16`/`fp16` GDN state compression due
  to overthinking loops; any future 16-bit GDN state lane must use Stochastic Rounding (SR).
- **[iS-KV](research-register.md#hybrid-gated-deltanet-full-attention-and-multimodal-efficiency)**
  (`arXiv:2610.02815`) and [AbridgeKV](research-register.md#hybrid-gated-deltanet-full-attention-and-multimodal-efficiency)
  (`arXiv:2610.20641`): separate long-CoT online-SVD and trained pause-token KV approximations.
- **[2026 complexity & dimension-reduction bounds](open-math-conjectures.md#kv-compression-dimension-reduction-online-paging-and-space-time) (`T14`, `T16`):**
  `OpenAI 094`/`098` (exact `Theta(n^2)` vs. distorted `n^o(1)` `L_p` reduction) and
  `OpenAI 140` (`A d^2` recurrent state floor) formalize Bonsai's separation between lossless
  FP16 KV / protected FP32 GDN state and approximate rotated `rsq4`/`rsq4k3v` KV, while
  asymptotic sub-`n log n` abelian transforms (`OpenAI 130/379`) leave the pinned
  256-channel WHT butterfly contract unchanged.

## Fitted-value scale candidate

The Prism 0.1.34 runtime (incorporating `0.1.31`/`0.1.32`) includes explicit `rsq4vf` (`Rotated4FittedValues`) for
investigating reconstruction accuracy without increasing record size. Version-1
K4 keys remain unchanged; V4 values use codec version 2's guarded fitted scale.
After the existing normalization, rotation and code selection, the fitter proposes
`s = s_norm * dot(y,c) / dot(c,c)`. Codes remain fixed. It accepts a positive finite
binary32 scale only when actual binary32 reconstruction products strictly reduce
the measured binary64 squared error in the normalized rotated basis, rescaled
by `s_norm`. Equal error or unusable candidates retain the original scale.

Both records still occupy 132 bytes per head. Packed readers and attention
operations remain unchanged; encoding adds two bounded 256-coordinate scans and
a division per nonzero value head. Current-token values use the same fitter.
The separate profile/codec identities preserve checkpoint and readiness isolation.
For identical incoming projections, keys and attention probabilities remain
unchanged. Future states can diverge through changed values.

The guard precedes the rounded inverse transform and guarantees neither lower
original-space/attention error nor better answers. In `bonsai-cpu-policy::context`,
`BonsaiKvCacheFormat::Rotated4FittedValues` (`16,896` bytes/token) integrates into
`BonsaiExecutionShape` / `BonsaiMemoryBreakdown` alongside `Rsq4`, `Rsq4K3v` and `F16`
without relaxing conservative admission. Native encoding cost,
complete-request cost and held-out model quality remain pending under K1.
The candidate keeps the ordinary graph state ceiling. Runner's trusted launch
policy does not expose or select `rsq4vf`; inclusion in the runtime bundle does
not qualify that profile. The sibling Prism
`docs/quantized-kv.md` specifies its complete numerical and selection contract.

## Snapdragon execution and state

X1 and X2 share a runtime-detected 128-bit NEON execution path with an explicit
scalar reference. There is no SKU-specific timing or thread-count tuning.
The pinned 0.1.34 source (incorporating `0.1.31`/`0.1.32`) distributes independent query heads over the existing
zero-allocation spin-then-park `NativeRowPool` and adds bit-exact
`G in {2, 3, 6}` grouped GQA packed-KV decode and tiled-prefill attention
(`PreparedQueryGroup` / `ValueGroupAccumulator`). Each head retains its score,
softmax, value and inverse transform order; joined workers return the earliest
failing head chunk. The path adds no cache expansion or second pool, and
cancellation retains the ordinary synchronous-token boundary. Complete-model
state/adapter/recovery, resource and matched request-time qualification remain
required; binary delivery does not close those gates. X2 qualification
cannot establish an X1 speedup, and source concurrency is not a measured benefit.

Checkpoint/restore must preserve the **exact bytes of the selected quantized
profile**, including scale bits, packed tails, page ownership and sequence
position. That is exact restoration of an approximate profile, not exact recovery
of the original FP16 values. Failed append/allocation, cancellation, edited-prefix
reuse and adapter changes must preserve transaction atomicity and provenance.
State export must identify reconstructed quantized rows instead of labelling
them as original FP16 observations. The pinned source's explicit CPU tiles support these profiles
by sharing surrounding projections while retaining causal per-token quantized
attention and encoded append. The same route supplies each target-verification
position. It adds no FP16 history expansion or additional worker pool. Ordinary
sequential ingestion remains supported, and triangular GDN stays a separate FP16
profile. Explicit `--cpu-prefill-tokens 8|16|32` tile selection (paired with exact
`--cpu-prefill-scratch-bytes` reservation and `:cpu-tiled-ffn-v1:{tokens}` readiness)
is wired end-to-end in Runner's native launch path and omitted by default; sampled
suffix speculation remains outside Runner launch policy.

Full-context admission must charge packed records and scales, page tables,
retained checkpoint pages/tails, transform/codebook storage and scratch. Keep
FP32 recurrent/convolution storage and process physical reserves separate. A
smaller serialized cache is insufficient grounds to lower process admission.

For a 256-channel record with one four-byte scale, K4/V4 uses 132 bytes per key
and value head; K4/V3 uses 132 key bytes and 100 value bytes. Under that candidate
layout, calculated attention payloads are:

| Total context | FP16 | K4/V4 including scales | K4/V3 including scales |
| --- | ---: | ---: | ---: |
| 8K | 512 MiB | 132 MiB | 116 MiB |
| 32K | 2 GiB | 528 MiB | 464 MiB |
| 64K | 4 GiB | 1,056 MiB | 928 MiB |

These are arithmetic projections, not measured process peaks. They exclude the
other storage above. Increasing context still requires matching runtime,
tokenizer, broker, capability/readiness and UI limits, supported request bounds
and an exact-source verified runtime release.

### Affine two-bit value capacity screen

`bonsai-tools kv-promotion` accepts `{"operation":"capacity-projection","occupiedTokens":65536}`
for offline payload accounting. It evaluates the same occupied tokens using
K4/V4, K4/V3 and one proposed affine V2 record geometry. The proposed value
record contains 256 two-bit codes and a binary32 minimum and step, giving 72
bytes per value head. The 132-byte K4 key is unchanged. Across 16 attention layers
and four KV heads the projected total is 13,056 bytes per token, including the
affine metadata. The report includes a single cache and two full cache copies
for a rollback case. It excludes checkpoint recurrence, tails, page tables,
decoder scratch and runtime allocations. This geometry is an explicit planning
assumption. [Upstream affine V2 prior art](https://github.com/PrismML-Eng/llama.cpp/pull/428),
[upstream CPU/Vulkan draft](https://github.com/ggml-org/llama.cpp/pull/33243).

Screen a codec only after K1, the K4/V3 gate and M3 show that V storage still limits
usable capacity. Bind the format, range/rounding and transform identity to the
runtime and checkpoint, then compare K4/V4 and K4/V3 controls at the same occupied
context on X1 and X2. Measure scale storage, decoder scratch, full checkpoint
peaks, Job commit, physical headroom and complete-request latency with matched
power. Require held-out retrieval, instructions and prose, adapter behavior and
complete-state restore before any profile is offered.

## Qualification contract

Closed screening item **#1** (`ClampedL2`) retains Prism's `Q8_0` clipping/scale
reference identity per `PrismML-Eng/llama.cpp@73bfe6cc485554822f80c473a3c0c4f25e80f41b`
and `6447906bf96c1a023980d3453fb59daa6af3bb23` (distinct from `ggml-org/llama.cpp@5fdfa628`).
Deferred screening item **#21** (calibrated K-cache mean centering) remains gated behind
K1 K4/V4 baseline attribution; before admission or kernel implementation, it requires
separate center-vector storage accounting, bounded native calibration provenance,
complete state/checkpoint identity isolation and held-out quality comparison.

Freeze the exact Runner/Prism source, model/adapter, compiler, codec/layout,
selected precision, context/output bounds and device/driver identities before
acceptance. Meaningful focused controls must cover independent packed-code and
transform oracles, zero/extreme/nonfinite inputs, invalid lengths, scalar/NEON
agreement, attention outputs and complete graph logits. Complete-state and
lifecycle controls must cover checkpoint independence, restore atomicity,
reset/scale changes, edited/reused histories, cancellation and failure recovery.

### First practical promotion packet

Start with K4/V4 alone against FP16. K4/V3 is a later capacity experiment and does
not enlarge this first comparison. The fixed packet contains three held-out tasks:
a deep-context factual retrieval, a practical instruction-following task and a
canon-sensitive creative continuation. Declare the exact prompts and required
facts/constraints before generating either arm. The retrieval case must reach at
least 7,168 occupied tokens within this packet's fixed 8,192-token total bound; keep the
same reserved output in both arms. Do not tune the codec or replace losing prompts
after observing results. Bind the exact active Bonsai 2.5 PQ2 model from the
[model lock](../config/bonsai-2-5-27b.lock.json). First use the explicit adapter-free
profile; qualify the exact configured
[DaisyRose composition](../config/daisyrose-lora.lock.json) separately. Preserve
the same selected composition, prompt/template, seed, sampler, worker count,
accelerator placement and request limits in each arm.

The initial decision margins are deliberately practical:

| Observation | Passing margin |
| --- | --- |
| Useful answer quality | Independent rubric-constrained reviewers (agents permitted), with candidate labels hidden, score complete answers from 1 (unusable) to 5 (fully useful), with both arms at least 3 (usable). Apply the [blinded review controls](validation.md#mechanical-and-agent-decidable-gates); unresolved review disagreement leaves quality pending. Mean compressed quality may be at most 0.5 lower, with no individual task more than 1 lower. All predeclared objective checks passed by FP16 remain passing; no new material factual, canon or task-completion failure is accepted. |
| Cache memory | Actual packed K/V storage, including scales, is at most 35% of matched FP16 K/V storage at the same occupied positions. Verify that no full-history FP16/F32 mirror remains. |
| Process memory | Near-full-context complete-task peak private bytes fall by at least 128 MiB, with matched measurement coverage and checkpoint/recovery costs included. Report absolute peaks and the actual saved fraction of total process memory. |
| Responsiveness and reliability | Where matched-power timing is available, no complete task is more than 10% slower. Otherwise retain valid capacity and quality results but leave comparative latency unqualified. For capacity-led usability, require eligible direct observations passing frozen absolute responsiveness limits under the [shared controls](validation.md#mechanical-and-agent-decidable-gates); missing evidence leaves usability pending. No extra failed/retried request or selected-profile state, cancellation or recovery regression is accepted. A speedup or energy improvement is not required for a memory-led decision. |

Use [`bonsai-tools kv-promotion`](../tools/bonsai/README.md#practical-compressed-kv-review)
to freeze the packet and review its retained complete answers, matched cache
positions, quality scores and process-memory observations offline. The scorer
verifies two independently pinned rubric assessments with opposite answer order
and preserves separate capacity, quality and latency verdicts. Missing timing or
unresolved review leaves the applicable verdict pending; any failed mandatory
gate is a no-go. The command cannot authenticate the reviewer or observations,
capture a model run or change defaults. K1 in [PLAN.md](../PLAN.md) owns source and
device qualification, including independently qualified review and direct
absolute responsiveness evidence for capacity-led usability. The suggested
prompts and exact request fields are documented with the command.

`Qwen35::state_memory` and `SwiftSession::state_memory` supply committed cache
payload, the calculated full-context payload bound and live state capacities;
the raw generation CLI includes `state_memory` in its completion record.
Retained capacities after reset remain charged. These observations exclude model,
workspace, external checkpoints, allocator and process/device memory; collect
complete-task process peaks independently rather than treating a state budget or
full-context calculation as a measured saving.

Bind the declaration and complete paired answers to immutable source, executable,
model/adapter and profile identities. Retain every pair, objective result and
bound independent rubric score, including losing cases. Report cache storage
separately from process peaks: the projected 8K K4/V4 saving is 380 MiB of attention payload, not a 74%
reduction of the whole model process. Missing memory observations, quality review
or a comparison arm leave the decision pending; source tests alone cannot pass it.
A baseline that fails its own required task is not positive equivalence evidence.
Unknown or mismatched power prevents a latency/energy verdict; it does not erase
valid directly measured cache/process memory and answer-quality observations.
Keep that capacity-only result and its usability-evidence limit explicit.

This small packet supports a scoped measured qualification, with limited confidence
about unseen tasks; it does not establish universal quality equivalence. It is
follow-up validation of the owner-selected development default. Keep
ordinary application release, isolation and installation obligations separate.
Longer held-out reviews can use the same retained complete answers where applicable,
without making a broader matrix a prerequisite for this selected-device decision.

### Delivery and profile decision

Deliver an exact-source published and verified Prism runtime bundle and matching
Runner launch, readiness and context contracts. The reviewed source selects
`rsq4` by default and requires it for that session; requests cannot quietly
override it or fall back to FP16 after a failure. Keep an explicit FP16
comparison/recovery profile, selected at a safe fresh-session boundary. Do not
reduce process admission or increase context from cache arithmetic alone.

Passing the source/lifecycle controls and paired actual-model packet qualifies
the measured device profile. A pass on X2 leaves X1 qualification pending, and
vice versa; the shared development selection does not transfer evidence between
them. Record the selected source/device scope and every no-go. K4/V3, precision changes to GDN or
convolution state and windows above the packet's fixed 8K require separate qualification.

Follow the [research budget and power rules](research-register.md#experiment-scope-and-budgets):
five minutes total by default, with only a predeclared justified extension up to
fifteen minutes. Complete suites and benchmarks remain owner-operated CI work.
Retain only the [evidence needed](validation.md#evidence-retention) for the exact claim.
