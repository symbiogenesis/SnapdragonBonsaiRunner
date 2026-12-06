# Native Rust Prism engine contract

[Prism Inference](https://github.com/symbiogenesis/prism-inference) owns the Rust
CPU runtime, tokenizer, packed kernels and hybrid graph. Runner owns the native
app, broker, provisioning and release integration. The
[compiled release lock](../config/prism-inference.lock.json) is authoritative for
the runtime version, source, archive and installed file identities.

Native chat uses the pinned Prism runtime and selects [Bonsai 2.5 PQ2 or PTQ1](model-selection.md#default-native-model-representations)
by cache and available memory. A verified local DaisyRose adapter can attach to
the matching PQ2 base at scale `1.0`. Native chat uses eight CPU row workers on
Snapdragon X1/X2 and four when the host family is unknown, `calibrated-cow`
admission and K4/V4 cache. On supported X2 configurations the automatic
placement attempts [resident Hexagon `native-q2`](hexagon.md) and retains CPU
execution when accelerator initialization is unavailable.

The desktop launcher selects 16-token CPU tiled FFN prefill, `wy-f32` prefill
and `prompt-end-and-latest` reuse when suffix speculation is disabled and the
caller omits the options. Direct broker launches may supply the same options
explicitly. The worker verifies exact `--cpu-prefill-scratch-bytes` and
`:cpu-tiled-ffn-v1:{tokens}` readiness. `--prompt-reuse-checkpoints 1..=8`,
`--prompt-reuse-checkpoint-bytes`, `--spec-type none|suffix`, `--draft-max 1..=8`
and `--cpu-family x1|x2` remain explicit choices. Use explicit adapter-free
Bonsai 2.5 PQ2 on CPU for model or placement recovery. Engine regression
recovery uses a verified previous portable release and its pinned runtime.

Development defaults do not establish full-context, creative-quality,
performance, daily-isolation or clean-machine acceptance. Those gates remain in
[PLAN.md](../PLAN.md). The [native Rust UI](ui-architecture.md) is a broker
client. Native inference has its own acceptance gates.

## Bonsai CPU supported subset

The Swift-named runtime APIs also serve the current native models.

| Area | Contract |
| --- | --- |
| Platform | Native Windows ARM64 on Snapdragon X and X2; other device profiles require independent acceptance |
| Model | Pinned [Bonsai 2.5 PQ2/PTQ1](../config/bonsai-2-5-27b.lock.json) or opt-in [Qwen3.8 NariQ](../config/nariq-qwen38.lock.json). Length, SHA-256 and metadata are mandatory. |
| Weights | Bonsai 2.5 is dense `qwen35` with 449 F32 tensors and 402 PQ2_0 or PTQ1_0 tensors. NariQ has separate trellis packing and CPU/text limits. |
| Execution | Scalar or eligible NEON CPU kernels, with the explicit [X2 placement subset](hexagon.md); unsupported operations reject |
| State | One active conversation; 16 full-attention and 48 recurrent blocks; [K4/V4](quantized-kv.md) by default, explicit FP16 recovery, F32 recurrent/convolution state |
| Capacity | Context selected once at launch from available RAM under [cache-aware memory accounting](swift-memory.md#memory-selected-serving-context); readiness, counting and generation share that capacity |
| Input/output | Verified embedded template, exact prompt tokens, supplied reasoning history, declared stops and incremental text |
| Generation | [Inference defaults](inference-defaults.md), optional Thinking and production MT19937 draw ordering/native sampler ties; total completion cap 4,096 tokens |
| Lifecycle | Verified readiness, canonical count/generation requests, one active generation, authentication, streaming, cancellation, deadlines, reset and recovery |
| Admission | Selected context and Job budget, 4 GiB running physical reserve and startup margin. Historical fixed 8K controls bind an 11.5 GiB Job limit and 15.5 GiB admission threshold. |

The runtime and exact-source numerical capture locks advance together.
Reviewed capabilities require the matching source, archive and installed file
digests. Publishing the public runtime crate and publishing the private server
are separate release operations.

The service supports standalone inference and an exact, base-matched multi-rank
adapter. Canonical count/generation requests bind the DaisyRose slot and a finite
scale in `[0, 2]` when attached. [Prefix reuse](#latest-prefix-reuse) can retain
a complete committed prefix. Changing the scale invalidates its provenance.
Successful requests preserve sampler progression. Explicit reset reseeds it.

Private readiness must identify the instantiated row-worker budget and every
selected capability. Missing, duplicate, coerced, unsupported or mismatched
fields reject startup. Worker counts identify a budget, not actual utilization
or device benefit. Capability depends on the compiled source/file identity guard.

Typed context rejection invalidates stale counts while preserving same-owner
recovery. Startup validates immutable payloads before graph publication, without
rescanning them during shape binding. PTQ1 keeps extent/finite-scale checks
without decoding and discarding valid trits. Windows hashing uses CNG through
the retained verified file handle.

The FP16 numerical reference requires logits and complete logical KV,
recurrent and convolution state within `1e-3 + 1e-3 * abs(reference)` against
pinned native execution. This does not qualify K4/V4's different numerical and
state identity; it needs its [independent packet](quantized-kv.md#first-practical-promotion-packet).
Exact prompt/tokenizer and sampler fixtures belong to Prism. Runner's serving
subset exposes explicit suffix speculation under the runtime's supported options.
Shared drafter embeddings/head (`#35`), transactional grammar speculation
(`#38`), delayed recurrent checkpoint replay (`#37`) and partial-file tensor
unmapping (`#18`) remain research. Cache, worker and backend selection are fixed
for an owned session. See the
[screening ledger](research-register.md#august-to-november-2026-screening-ledger) and
[memory ledger](swift-memory.md#memory-selected-serving-context) for how pinned runtime
source controls (`#2`–`#7`, `#9`–`#13`, `#15`, `#19`–`#20`, `#22`, `#26`, `#28`,
`#30`–`#34`, `#36`) and `#14` execution-shape accounting retain compiled CI and X1/X2
device qualification gates.

The historical [owned request-attribution mode](validation.md#bounded-source-request-attribution)
binds the original Swift model, tools and hosted source-bound package. A current
Bonsai 2.5 collector and receipt contract remain pending in [PLAN.md](../PLAN.md).

## Numerical and replacement boundaries

Preserve model/adapter identities, decoded scales, activation/cache precision,
transforms, attention topology, sampler and ordinary decoding. Bind each Bonsai
2.5 representation, NariQ source, and Qwen reference separately. A lossless
repack preserves weights while activation arithmetic can differ. Generic PQ2
continues to support a fourth symbol after the historical Swift ternary census.

Lossless layout changes, SIMD, tiling, buffer reuse, fusion and scheduling use the same
arithmetic contract. Reassociation and altered reductions/FMA need declared numerical
tolerances. Precision reduction, approximate attention, pruning, retraining and
speculation are separate numerical experiments. The [algorithm
reference](inference-algorithms.md) defines packed-lookup, attention-rounding, chunkwise
recurrence and state-recovery constraints.

A CPU replacement owns Rust model/LoRA storage, has no C/C++ inference-library dependency
and confines device/OS calls to audited safe boundaries; ggml pointer bindings do not
satisfy it. Source reuse needs immutable revisions, licenses/notices, hardware assumptions
and correctness evidence.

Prefill, decode and completed-task
time are separate measurements, with cold load/repacking, allocation/copying,
synchronization, memory traffic and the measured critical path included. [Orangu's
published results](https://mnemosyne-systems.github.io/orangu/doc/server.html#scope) on
CIX P1/Mali use [different activation/repacking
choices](https://mnemosyne-systems.github.io/orangu/doc/server-internals.html);
[Camelid's results](https://github.com/timtoole02/Camelid/blob/main/docs/BONSAI2.md)
include speculation. Neither establishes unchanged-arithmetic Snapdragon gains.

## Token and worker API semantics

These generic token-driver APIs are separate from the pinned Swift chat session and
native sampler:

| Interface | Supported behavior |
| --- | --- |
| Generation stops | Verified EOS/EOT/EOM plus ordered caller stops, at most 256 distinct IDs; vocabulary/BOS/padding/insertion declarations are checked. Stops are neither emitted nor committed to history. |
| Raw IDs | Exact order and duplicates, with complete context/output reservation; no text parsing or implicit BOS/EOS insertion. Strict JSON files/stdin have independent byte/token bounds. |
| Text input | Verified `gpt2`/`qwen35` vocabulary, ranked leftmost-tie BPE with exact byte fallback and bounded heap work, pinned Qwen35 Unicode boundaries; no normalization or dropped bytes and no invented boundaries for oversized pieces. |
| Special input | Explicit literal/parse policy; control/user-defined spellings use bounded earliest-start/longest-match scanning, ambiguous spellings reject, recognition inserts no BOS/EOS. |
| Insertion | `--insert-special none\|model`, default `none`; model mode honors declared flags, adds enabled boundaries even when supplied explicitly, and charges them against prompt allowance. |
| Prompt reader | Explicit absolute UTF-8 file or stdin, mutually exclusive with inline input; 1 MiB plus one overflow byte, preserving newlines/BOM. Empty/malformed/failed reads return no partial prompt; sanitized errors retain I/O kind and return immediately, including interruption. Synchronous readers do not own I/O deadlines or cancellation. |
| Text output | Exact original token bytes plus incremental lossy UTF-8 display; at most three incomplete bytes retained, truncation flushed on finish, provisional suffix discarded on reset. Failed pushes preserve prior state. |
| Reference sampler | Explicit seeded temperature/top-k/top-p selection with stable ID ties and defined draws; greedy driver default, checked options before model loading. This generic sampler is distinct from native Swift sampler parity. |
| Tokenization-only mode | Full artifact identity and bounded metadata verified without graph allocation or retained weight payload; whole-file hashing still reads the artifact. |
| Verified sessions | Fixed tokenizer/special-token declarations and exact text/raw-ID accounting; failed requests leave sessions reusable. Output-piece sessions retain a bounded vocabulary and declared control status, supplying independent display streams without retaining the model file. |
| JSONL worker | Fixed verified readiness identity/policy and bounded count/encode operations; malformed requests have value-free recoverable errors, oversized framing/transport failures terminate. |
| Worker client | Exact readiness identity, policy, response shape, correlation, counts and vocabulary/raw sequences checked; protocol/transport faults close admission. Callers own process lifetime, deadlines and cancellation. |

## Transactional state

Generation, graph work and caller-owned cloneable sampling state participate in one
transaction. Admission, sampling, decoder, delivery, cancellation and deadline failures
restore state, including failed graph recovery. Successful stop draws advance sampling
state without entering conversation history. Absolute deadlines bracket synchronous
decoder and delivery work; an in-flight operation must return before expiry is detected.

Reusable logits and graph scratch never alias independently owned checkpoints.
State-only prompt ingestion omits unused output/logit work while validating every
computed state value; final uncached tokens and decode steps produce logits, and exact
prefix hits restore saved output. Explicit 1–256-token blocks retain sequential
arithmetic and whole-request rollback, with cancellation and deadline checks between
tokens. Sequential blocks do not imply tiled matrix-matrix execution or measured prefill
benefit.

Matvec activation preparation is call-scoped and shared only for matching input,
basis/permutation, width and quantizer; mixed Q8_K/Q8_0 or transformed/plain inputs stay
separate. Under the FP16 reference policy, full-attention state stores exact
binary16 bits and widens them before scalar products. The K4/V4 development
policy checkpoints its exact packed bytes and scale bits. Convolution/GDN stays
FP32.
Snapshot budgets conservatively charge every referenced sealed 64-token KV page, page
table, mutable-tail capacity and recurrent state per snapshot, without depending on
sharing for admission.

### Latest-prefix reuse

`bonsai-tools chat --prompt-reuse latest` (PowerShell
`Start-Chat.ps1 -PromptReuse latest`) selects the native runtime's latest
committed prefix. Explicit `disabled` resets each request, as does omission by a
direct broker caller. The desktop launcher defaults to `prompt-end-and-latest`
without suffix speculation. Selection survives preparation and Retry. The compiled
capability guard requires reviewed source/file identities and authenticated
readiness `"prompt_reuse":"latest"`, omitted when disabled. Any mismatch rejects
startup without fallback.

Reuse retains current committed state and logits, with no saved-prefix tree.
It requires an exact token prefix in the same model session and bit-identical
adapter scale. Shortened, switched or edited nonextending histories recompute
from empty state. Scale changes, including signed zero and change-back,
invalidate provenance. Changing policy clears model state while preserving
sampler progression. Reset also clears the count seal and reseeds sampling.
Cancellation or failed provisional output restores the transaction and closes
service admission until an acknowledged reset.

Requests cannot override cache policy. Compare complete multi-turn latency,
cached/uncached token counts, resources and complete logits/state against fresh
recomputation across edits, switches, scales, page boundaries, cancellation and
reset. Decode TPS alone cannot demonstrate saved prefill. Actual-model service
acceptance and measured benefit remain pending. After single-tip `latest`
acceptance, a conditional bounded sparse-checkpoint ring/tree (`<= 8` saved
prefixes per [hybrid cache reuse](inference-algorithms.md#hybrid-cache-reuse-and-speculative-state),
binding sealed 64-token KV pages, complete recurrent state, pre-convolution
window and adapter scale under `BonsaiExecutionShape::reuse_recurrent_copies`) can
extend reuse across edited, regenerated and switched branches.

## Acceptance ownership

### Long-request runtime deadline

Runner's ordinary chat path and the pinned Prism private server impose
no total generation deadline, including prefill. Explicit diagnostic deadlines,
Stop/cancellation, bounded header/body intake and per-write limits remain in
force. The original change is documented in the historical
[Prism 0.1.34 delivery record](evidence/prism-0.1.34-release.md).

The previous 0.1.27 private server imposed a ten-minute cutoff that could surface
as `backend_generation_failed` before response headers. Older empty backend logs
do not establish that as their cause. Long-prefill completion, stage/cause
diagnostics and actual-model Stop/Retry remain independent acceptance gates;
virtual-time controls and a release do not qualify them.

The [conformance contract](prism-upstream-tests.md) preserves original source inputs,
assertions, tolerances, unsupported results and production bridges. Full source
conformance, generic APIs and accelerator coverage exceed the bounded chat subset.
The [lock-update procedure](development-guide.md#prepare-a-runtime-lock-update)
separately reviews source, immutable released bytes and Runner integration.

[Validation policy](validation.md) permits local builds, analyzers, assembly inspection
and focused correctness checks. Full suites and benchmarks are CI-only. Current
Bonsai 2.5 and DaisyRose promotion depends on the exact candidates, recovery and
independent quality gates in [PLAN.md](../PLAN.md). Snapdragon performance needs
device evidence. Backend changes also require complete-state phase handoff and
compatible state/numerical identity.

## Runtime work and storage contracts

The selected source includes the following mechanisms. Counts describe source
work or logical payload; they establish no measured latency or process-memory gain.
Conservative snapshot and admission charges remain in force.

| Mechanism | Required behavior |
| --- | --- |
| Grouped six-head decode/prefill | Reuse cached K/V conversion across the six query heads of each KV group where worker partitioning permits. Preserve each head's reduction lanes, FP16 probabilities, gates and current-token F32 K/V. Other geometries retain their own paths. |
| Paired prefill scores/values | Consecutive prompt tokens share common cached K/V conversion. Each token retains its causal prefix and original current-token F32 values; second-only history remains FP16. Odd tails use the existing path. Private scratch may discover a later failure earlier, but incomplete work cannot publish success. |
| Immutable logits snapshots | Checkpoints share complete immutable logits; later evaluation detaches without copying stale output. Retained snapshots cannot observe mutation. A Bonsai result is 248,320 F32 values (993,280 logical bytes); logical budget charges remain conservative. |
| Reset-only terminal ingestion | When prompt reuse is disabled, ingest the final non-stop capped token without computing unused next-token logits. Complete state and sampler rollback remain transactional. EOS enters neither state nor output. Generic Runtime, prefix reuse and speculative APIs retain terminal logits. |
| Bounded special parsing | Scan bounded windows with longest-spelling lookahead, retaining earliest-start/longest-at-start matching and borrowed UTF-8. Window boundaries create no token boundaries; failure returns no partial result. |
| Request-local BPE reuse | Repeated short pretokenized pieces reuse exact completed token IDs within one encoding request/rule owner. Full byte comparison prevents collision reuse; long pieces bypass it. No cross-piece merges or persistent tokenizer cache. |
| Empty reset/checkpoint | Canonical empty state avoids redundant zero filling and copying 149.625 MiB of zero recurrent/convolution payload. Nonempty state and independent checkpoints remain complete. |
| Bounded top-20 sampling | Traverse all logits for finite-value validation while retaining only the required candidates. Preserve tie order, softmax and RNG progression; reject nonfinite tail values before drawing. |
| Projection/preparation reuse | Stream eligible F32/BF16 weights and share only identical call-scoped activation preparation. Preserve decoded-scale, rounded-product, F64-sum and failure contracts; retained storage never substitutes for input identity. |

Terminal-ingestion receipts must reject double-counted decode/terminal work or EOS ingestion. The source's BPE cache is bounded at sixteen entries of
at most 32 bytes and 32 token IDs; hits retain ordinary token-limit/error precedence.

[Resident packets and prefill](hexagon.md#resident-packets-and-prefill) own the
separate NPU transport, operation lifetime and signed-solver boundaries.
[CPU kernels](cpu-kernels.md) owns later source candidates and dispatch policy.

## Bounded parallel-row qualification

Runner admits explicit `--native-row-workers 1|4|8|12` for the reviewed parallel
release and defaults omitted live host launches to `8` on Snapdragon X1 and
Snapdragon X2 Elite Extreme (`4` otherwise; pure CLI/plan parsers remain
host-independent at `4`), while trusted
`bonsai-tools chat --native-row-workers 1` selects serial execution. A persistent pool and
readiness identity establish availability, not correctness or benefit.

For each selected source and worker policy, compare all logits and every logical
KV, convolution and recurrent component against the declared reference, including
finite values, exact extents, checkpoint/reset behavior and failed-request recovery.
Retain observed dispatch separately from the configured worker budget. Require
actual-model lifecycle, cancellation, resources and complete-answer benefit under
[application acceptance](validation.md#actual-model-application-acceptance).
Fixed-step timings exclude costs such as loading/snapshots and cannot supply
application throughput or full-runtime promotion.

Full-output workloads need a feasibility estimate covering prefill, decoding,
cleanup and retention under one original owner allowance. Leave an infeasible
gate pending; a longer ceiling alone does not make the workload eligible.

## Default-runtime promotion

Qualify the released native Bonsai 2.5 model and runtime under the
[active backlog](../PLAN.md), [model selection](model-selection.md#default-native-model-representations)
and [promotion criteria](validation.md#promotion-criteria). Bind the exact
selected weight representation, adapter composition, placement, state policy,
worker settings, runtime release and application source. Require scoped
numerical, state/lifecycle, resource, quality, isolation, installation,
rollback and complete-request benefit evidence against the selected controls.
Qualify [compressed KV](quantized-kv.md#first-practical-promotion-packet),
prefix reuse and automatic X2 placement independently of CPU/FP16 acceptance.
Device gates require actual native Windows ARM64 X1 or X2 evidence for the
qualified profile; matched comparison and power controls determine the scope
of any measured benefit.

Derive technical readiness using the
[mechanical and agent-decidable gate protocol](validation.md#mechanical-and-agent-decidable-gates).
Use independently derived, source-bound check inventories and typed verdicts
for objective requirements, and independently frozen rubric assessments for
residual quality criteria. Require measured responsiveness, resources and
thermal observations for sustained device claims. Missing, stale or
contradictory evidence leaves the applicable gate pending or rejected;
no offline integrity report substitutes for the owning checks. Publication
authorization and CI ownership remain separate under [AGENTS.md](../AGENTS.md).

### Historical scorer replay

The `runtime-promotion` command is scoped to the original Swift/Orca CPU,
FP16, fixed-8K, standard-adapter-scale-1.3 assessment profile and its
separate current-weight Swift PTQ1 representation. It does not qualify
Bonsai 2.5 or any active serving defaults. Retain its original schema,
requirements and behavior for the source-bound
[historical scorer replay](validation.md#historical-scorer-replay).

Recover the producing revision's exact evaluator, policy, artifact locks,
manifest and reports rather than constructing a new packet from an older
assessment. Use the original recorded Runner revision, row-worker count,
weight representation and service harness revision (when supplied). Pin the
manifest from an independently retained exact-byte SHA-256; regenerate the
policy only with the original evaluator and recorded invocation.

```powershell
$revision = '<original recorded Runner revision>'
$independentlyRetainedEvidenceDigest = '<lowercase SHA-256 of the original manifest>'
# Use the executable retained with the originating assessment and the actual
# original profile, worker count and optional service harness revision.
& $originalEvaluator runtime-promotion --json (@{
    operation = 'file-score'; runnerRevision = $revision
    nativeRowWorkers = $originalRowWorkers; weightRepresentation = $originalWeightRepresentation
    evidencePath = 'D:\Evidence\promotion.json'
    evidenceSha256 = $independentlyRetainedEvidenceDigest
} | ConvertTo-Json -Depth 64 -Compress) | ConvertFrom-Json -AsHashtable
```

Replay checks the selected historical policy, evidence integrity and exact
artifact/run identity fields offline; it does not authenticate independent
decisions or reproduce an execution. Preserve its original result and
independent provenance without carrying its verdict to current source or
another serving profile. Retain the required report and service-package paths
for replay under [evidence retention](validation.md#evidence-retention).
