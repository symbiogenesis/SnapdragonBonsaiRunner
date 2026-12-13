# CPU kernels and X2 thread evaluation

Baseline NEON supports PQ2, odd-group PQ2 and PTQ1 with scalar reference/fallback.
The target profiles are native Windows ARM64 on Snapdragon X Elite (X1) and
Snapdragon X2 Elite Extreme (X2). Portable/scalar and feature-disabled controls
run on native ARM64 as part of target-profile acceptance.
This guide owns arithmetic, dispatch and qualification, and records the
[historical X2 thread screen](#x2-cpu-thread-screen). Synthetic parity qualifies neither
whole-model parity nor device speedup. Runner's active
[release lock](../config/prism-inference.lock.json) pins Prism 0.1.34 at
`c64c9648f85ac4c99ff8d57f709871b31e785370`; later source candidates retain separate identities. The fixed CPU
comparison baseline remains 0.1.23 with explicit FP16 KV. The current development repin
does not qualify CPU performance; [PLAN.md](../PLAN.md#cpu-kernels) owns remaining work.

## Cross-generation CPU promotion

Shared CPU work reductions may be promoted across X1 and X2 after matched CPU-only
complete-request benefit on one selected family and an applicability review of
the other. This permits common runtime promotion; measured speed, energy and
sustained-use claims remain specific to the tested device.

The review must establish:

- Final-source numerical, complete-state, adapter, cancellation, Release/linking
  and resource acceptance, including native, portable and feature-disabled paths.
  Optional SDOT/I8MM keeps checked CPU/OS detection and baseline fallback.
- A paired same-artifact comparison charging preparation, dispatch, fallback and
  cleanup under the [promotion criteria](validation.md#promotion-criteria),
  [measurement rules](performance-expectations.md#measurement-and-comparison) and
  [device budget](../AGENTS.md#owner-device-execution-budgets).
- Why the work reduction applies without depending on the unmeasured family's
  cache size, topology, optional ISA or increased memory admission. Source work
  counts alone do not establish benefit.
- An explicit control or matching-family qualification for cost tradeoffs such
  as LUT versus SDOT, tile/cache sizes, workers/affinity or extra reads to reduce
  register pressure. Without a selector, defer uncertain choices from shared
  promotion.

The families share ARM64/NEON but differ in core topology, cache and bandwidth;
see Qualcomm's [X1][x1-brief] and [X2][x2-brief] briefs. A regression reopens the
shared choice and requires verified rollback or an available explicit control.
Keep device receipts separate. Accelerator, precision/quality, memory-admission
and complete device-profile changes retain their own qualification gates.

## CPU comparison controls

The [native CPU bundle lane](../tools/cpu-bundle/README.md) fixes Prism 0.1.23
versus 0.1.25, FP16 KV, adapter 1.3 and four workers. It does not qualify the active
runtime, K4/V4 default or individual optimizations. The
[historical X2 thread screen](#x2-cpu-thread-screen) compared publisher `4/4` and
`6/6` thread budgets. Current CPU performance uses
[source-bound comparisons](#current-source-comparison-admission).

### CPU worker wait comparison

Build two locked, checked native Windows ARM64 arms from the same Prism
revision. The baseline adds `parallel-rows`. The candidate adds
`experimental-early-row-park`, which enables `parallel-rows` and reduces the
background workers' spin bound from 32,768 to 256 before parking. Both use the
same dispatch generation, task claims, wakeup and shutdown handshakes and
caller completion wait. Set the same explicit decode and prefill worker counts
in both. Record the build feature sets and executable digests. Use the ordinary
`parallel-rows` build for the released profile.

For each family, declare the quiet and contended arms together. Pair each
condition in both policy orders, with the same prompt, output limit and seed,
graph, model, backend, KV codec and occupancy, tile and scratch reserve,
adapter identity and scale, and warm-up and reuse policy. Use the same speech
input, render/scroll actions, overlap window and contention process profile in
the contended pairs. Confirm that speech and UI work actually overlaps the
request, and record frame delays and speech underruns. Run only if the fixed
work fits within the original aggregate device allowance, including setup,
intake, both conditions, all power observations, cleanup and retention. Use
prebuilt source-bound helpers and native Job supervision. Record AC, charge and
battery saver when available before and after the overall workload and each
arm. Missing or mismatched power conditions leave the timing unqualified.

- Compare steady decode tokens per second using generation timestamps and
  report p95 of adjacent generated-token gaps with the sample counts. Record
  visible text-delivery gaps separately when text chunks contain multiple tokens
  or token output is buffered. Include TTFT and complete-request wall time.
- Run Stop at the same declared request phase and token boundary. Measure from
  delivery of Stop to terminal outcome and to worker quiescence. Verify exact
  committed checkpoint restoration and fresh continuation, including KV, GDN,
  full convolution windows and logit bits.
- Record inference Job user plus kernel CPU time over a fixed warmed idle
  window. Report the start/end samples and elapsed window. Separate time after
  the first idle window from dispatch-phase CPU consumption. Keep incomplete,
  losing and infeasible outcomes with their conditions and cleanup state.
- Run the worker dispatch/wakeup/parked-shutdown controls and Prism's
  `graph_parallel_rows_preserve_logits_checkpoints_and_recovery` for both
  build profiles. In Prism's hosted model-free source checks, require
  `row_pool::regression::alternating_generations_detect_late_writes_and_missed_wakes`.
  It checks current and previous output buffers across generations under both
  wait policies. Its subprocess control verifies that the watchdog detects a
  withheld wake after a worker parks. Retain the model-free results separately
  from actual-model state, cancellation and latency evidence.

Attribute shared task claims in a separate profiling pass at the same task
boundaries. Dispatches with at most one initial task per active worker avoid the
shared claim counter. When dynamic dispatch is used, distinguish successful
claims of remaining tasks from the terminal failed claim by each participating
worker. Record claim-loop samples and wait/completion time before considering
task granularity changes. If profiling identifies projection bandwidth as a
limiter, run the existing `#24` crossover screen with `PRFM` enabled and
disabled at identical arithmetic, projection shape and reduction order.

Attribute the caller's spin and parked completion time separately from worker
idle waits in the contended comparison. If caller spinning materially contributes
to token gaps or CPU time, compare the fixed poll bound with a monotonic
elapsed-time cap on spinning. Keep the worker policy, poll ceiling, generation
handoff, cancellation and wakeup behavior identical in the pair. Record the cap
and timing-read cost, and apply the same source, state, power and workload controls
on each family before considering a caller-policy change.

The upstream designs motivate measuring worker waits and prefetch independently
for this workload. [Adaptive barriers](https://github.com/alesha-pro/llm.asm/commit/66c4ed50addcb0c090539305ff7f2d3ae48a274c),
[AArch64 wait and prefetch](https://github.com/jpr5/llm.asm/blob/main/aarch64/DESIGN.md),
[Arm synchronization](https://github.com/vllm-project/vllm-project.github.io/blob/main/_posts/2026-07-29-optimizing-vllm-on-arm-cpus.md#synchronization-at-high-core-counts).

The [current-source bundle evaluator](#current-source-comparison-admission)
uses fixed collector digests and distinct source revisions. This comparison
needs an owning capture that binds the two feature sets, generated-token and
Stop timings, idle CPU and contention observations. Require the complete-state
and matched-power gates on both families before changing the wait default.

## Snapdragon CPU performance experiments

The [native CPU inventory](hardware-capabilities.md#native-cpu-observations)
reports individual SVE, SVE2, SVE I8MM, SME and SME2 flags and a model-free
X2 CPU-set placement candidate. Compare the Windows default and planned
placement with the same eight row workers, exact model and prompt profile.
Verify the actual selected worker sets for the candidate and preserve the
default scheduler control. Use separate prefill and decode observations, and
include responsiveness during speech or UI work. If Windows reports a flat
cache map, use `GetLogicalProcessorInformationEx(RelationCache)` to investigate
real cache sharing before designing another policy. Evaluate background QoS
only for deferrable tasks, with foreground token gaps and idle CPU time in the
same scope.

Compare Prism's existing PTQ1 SVE kernel with its feature-disabled NEON
path, including exact parity and executed-path evidence. Before trying an SME
tile, test the exact instructions and streaming vector length in a contained
prebuilt probe, including ZA state preservation and fallback. Use the
[LLVM Oryon-1 schedule](https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/AArch64/AArch64SchedOryon.td)
and [llvm-mca](https://llvm.org/docs/CommandGuide/llvm-mca.html) for offline
inspection of the existing register layouts. Qualcomm Ripple, Arm KleidiAI,
XNNPACK and BitNet are [kernel design references](research-register.md#oryon-cpu-kernels-and-compiler)
for a measured packing, tile or lookup bottleneck.

An ordinary Rust hotspot can justify a hosted, source-bound PGO comparison
using held-out requests and a non-PGO build with identical inputs.
If scalar exponentiation shows up separately, compare Arm's AdvSIMD
`expf` with the existing Prism path. Runner speech already has SIMD
exponentiation. Preserve rounding, nonfinite behavior and model or audio
acceptance in any change.

## External layout and microkernel references

The [packed-kernel source catalog](research-register.md#packed-projections-cpu-kernels-and-compression)
records the applicability review of ciot T2P, rten-gemm and KleidiAI. ciot's four-row
weight repack is distinct from Prism's existing activation preparation; its
upstream speed comparisons do not qualify the current Rust runtime. Affine
correction hoisting already exists, and current block-local prompt tails do not
establish the older runtime's repeated whole-weight streaming problem.

Revisit ciot after the selected CPU candidate passes and a projection bottleneck
is measured. Any selected repack must charge preparation, peak duplicate weight storage,
verified derived-file/cache identity, cancellation and retained mappings. Cover
all PQ2 codes, including generic `+2`, activation `-128`, tails, scales and floating reduction/FMA
order with independent controls. No visible root license was found for ciot;
resolve permission before copying its code.

Revisit rten-gemm or KleidiAI for an attributed speech or Prism projection
bottleneck. rten-gemm offers Rust kernel and packing interfaces. KleidiAI's
C/assembly tile layouts can inform focused Rust ports. Require checked
DOTPROD/I8MM dispatch, baseline fallback, bounded storage and independent
arithmetic/state controls. Verify ISA availability on the selected Snapdragon
device and measure complete-request benefit for any selected candidate.

Under [T13](research-register.md#t13-asymptotic-matmul-output-sparse-thin-products-and-circuit-bounds)
and [T14](research-register.md#t14-sub-n-log-n-finite-abelian-transforms-versus-fixed-size-rounding-stability)
([open math conjectures](open-math-conjectures.md#matrix-multiplication-rectangular-prefill-and-output-sparse-attention)),
the October–November 2026 asymptotic `omega = 9/4` matmul (`OpenAI 107/379`),
output-sparse thin matmul (`3sum-apsp/`), and `N (log N)^(1/2+o(1))` finite
abelian transform bounds (`OpenAI 130/379`) do not supersede Bonsai's
DRAM-bandwidth-bound `M = 1` `PQ2`/`PTQ1` `SDOT`/`I8MM` decode kernels,
cache-tiled `8/16/32`-token prefill, or fixed-order `1024`/`256` WHT and
`512`-point speech FFT paths (galactic crossover sizes and exact-field
constructions break ternary/Q8 integer packing and binary32 stability).

## Prompt and attention consumers

The pinned source includes these consumers. Parallel quantized attention serves
the selected packed-cache path; explicit `--cpu-prefill-tokens 8|16|32` prompt
tiling is wired end-to-end through `bonsai-cpu-policy`, `bonsai-tools`, `bonsai-chat`
and `bonsai-broker` (omitted by default, pairing exact `--cpu-prefill-scratch-bytes`
and `:cpu-tiled-ffn-v1:{tokens}` readiness on Prism `0.1.34` (with mixed-phase
Hexagon decode retained unless `--placement cpu` or `--spec-type suffix` is selected,
alongside `--cpu-prefill-gdn sequential|wy-f32`, `--spec-type none|suffix`,
`--draft-max 1..=8`, and `--cpu-family x1|x2`):

| Consumer | Contract |
| --- | --- |
| Parallel quantized attention | Share the private row pool across independent query heads; preserve each head's arithmetic and complete-state transaction. Serial compressed attention is the control. |
| `SwiftSession::load_profile_with_prefill` and private server | Explicit 8/16/32-token tiles with FP16, K4/V4 or K4/V3 cache. Pair tile size with scratch and charge the full reserve before artifact I/O. Readiness binds tile/reserve/graph; implicit Hexagon installation is skipped. Latest-prefix reuse remains explicit. |
| Sampled suffix profile | Use the actual target sampler with the tiled verifier. Matching draws accept deterministic proposals; rejection restores complete state and replays the accepted prefix. Charge separate logits and full-prefix checkpoints in addition to tile and ordinary rollback reserves; load no second model. |

The [algorithm contract](inference-algorithms.md#hybrid-cache-reuse-and-speculative-state)
owns verifier and speculative-state requirements. Triangular GDN remains a
separate profile. The source changes below retain the
[cross-generation gates](#cross-generation-cpu-promotion), and surveyed screening source
controls (`#22`, `#26`, `#28` alongside the preparation, attention and GDN candidates
below) remain gated on compiled strict Release checks, fallback controls and matched X1/X2
complete-request CI receipts. The `#23` and `#24` performance screens require an
attributed bottleneck and their own exact arithmetic, tail/scale and benefit
controls. The `0.1.34` binary delivery (incorporating `0.1.31`/`0.1.32`) includes its source-bound helper
implementations; it does not establish model parity, benefit or profile promotion. Changed
helper registry APIs still require publication before dependent registry crates; binary
delivery does not establish that separate publication.

### 0.1.31–0.1.34 runtime candidates (pending hosted CI and device qualification)

Pinned `0.1.34` incorporates `0.1.31`/`0.1.32`'s CPU runtime optimizations alongside
`--cpu-prefill-gdn wy-f32` (`:gdn-wy-f32-v1`, including rotated-KV profiles), `--spec-type suffix`
(`--draft-max 1..=8`), `--prompt-reuse prompt-end-and-latest`, and `[token][head]`
probabilities (verified in local unit/workspace checks; awaiting full hosted
Foundation acceptance and complete X1/X2 device qualification):

- **Zero-allocation spin-then-park `NativeRowPool`:** Replaces `rayon::ThreadPool`
  across parallel row, sibling and tile kernels (`kernels::parallel`) with a
  fixed-worker atomic-generation spin-then-park pool, eliminating per-dispatch heap
  allocations and Rayon thread-pool wake overhead while preserving task/error order.
- **Bit-exact grouped GQA packed-KV attention (`G in {2, 3, 6}`):** Introduces
  `PreparedQueryGroup<'a, const G: usize>` and `ValueGroupAccumulator<'a, const G: usize>`
  across NEON and portable `kv_quant` paths, decoding each shared packed K/V record
  once per KV head across all `G` query heads in both decode (`6:1` for Bonsai's
  24 query / 4 KV heads) and tiled prefill while preserving exact binary32/binary64
  rounding and reduction order.
- **Consumer-layout attention probabilities (`#29`).** The implementation
  emits binary16 probabilities in `[token][head]` order and uses KV-group-aligned
  head and tile scheduling to balance tails. The owning
  compiled and X1/X2 attention controls must verify the same FP16 boundary,
  reduction order, parity and whole-request throughput.
- **CPU kernels and scheduler updates included in pinned `0.1.34` (`75e1a69`, `f2efd9c`, `af6274d`, and Wave 5 NEON kernels; awaiting paired CI/device qualification):**
  - `75e1a69` (`NativeRowPool`): cache-line padded atomics, `SPIN_ITERATIONS = 32_768`,
    and Dekker sleep/wake skipping hot-path mutex/condvar syscalls.
  - `f2efd9c` (`neon-dot`, `prefill_neon`): eliminated register spills on `pq2_scaled_rows` /
    `dot_pq2_8x8` and added a fused `8x32`-token `I8MM`/`SDOT` PQ2 prefill kernel
    (`dot_scaled_8x8_chunks`).
  - `af6274d` (`graph/prefill`): allows `supports_tile_tokens() == true` executors in
    `with_tiled_verification` / `evaluate_verification_block`.
  - **Single-arm AC-logged X2E94100 observation (`3fafc84` `SWIFT_ARM_A_CPU_TILED`;
    not a paired lock-promotion packet):** `Swift-Bonsai-2-PQ2_0.gguf`, 12 row workers,
    8-token tiled prefill, FP16 KV, `context = 2048`, thinking off, `72` prompt + `16`
    generated tokens, `Win32_Battery` `BatteryStatus = 2` AC, charge `43%`,
    `EnergySaverStatus = Disabled`: prefill `3,384.46 ms` (`21.27 tok/s`), decode
    `1,469.09 ms` (`10.21 tok/s`, `15` evals), total `5,010.70 ms`.

## CPU preparation candidates

### Recurrent preparation and fused convolution

The recurrent sibling source audit (`#25`, Prism `a308b7c`) found ordinary
decode grouping QKV, gate, beta and alpha. State-only decode groups QKV, beta and
alpha. Tiled prefill pairs QKV with gate and beta with alpha through `TileReuse`.
Evaluate any newly identified consumer under the existing exact-input, basis,
width and quantizer requirements.

Prism `bf63af8` implements `#27` in pinned tiled prefill. The joined BF16
alpha/beta preparation retains its arithmetic boundary. The fused causal
three-tap convolution, SiLU and `ClampedL2` Q/K normalization retain exact
unfused controls, including width and token tails and rejection of invalid
results. The owning CPU acceptance still requires compiled fallback and
production controls, actual-model parity and physical X1 measurements.

### Joined BF16 recurrent projections and four-bit KV lookup

Pinned Prism source includes commits `0d28f12` (BF16) and `24aaaa6` (KV lookup) for ordinary
CPU ingestion and decode on X1 without changing weight or cache precision:

- Compatible BF16 sibling projections share one joined row-pool submission and
  their existing rounded activation buffer. The graph consumes this for the
  recurrent alpha/beta pair, including the standard adapter path. Bonsai's 48
  recurrent layers omit 48 worker-pool joins per token with multiple row workers.
  Each matrix keeps its original row partitions and exact 8/4/1-row arithmetic.
  Geometry and output growth precede submission, sibling/chunk failure order is
  retained after joining, and every grouped output is cleared on failure.
  Single-worker, incompatible and external-executor paths keep their controls;
  no weight copy, additional worker pool or memory-admission increase is added.
- Native four-bit packed-KV consumption loads the sixteen-centroid codebook as
  four byte-table vectors. Each four-coordinate tile extracts its four nibbles
  from two packed bytes and uses baseline NEON table lookup to recover the exact
  binary32 centroid bytes, replacing scalar code extraction and centroid gathers.
  Key dots retain their binary64 lane products, sums and reduction; values retain
  separate binary32 multiply/add and finite-result checks. Three-bit and portable
  consumption retain their existing paths. Runtime NEON detection, record bytes,
  failure publication and public helper APIs remain unchanged.

These source changes supply no measured X1 speedup. Require separate final-source
native ARM64 strict Release analysis, named arithmetic and failure controls,
feature-disabled fallback, production linking and ARM64 codegen/stack review.
In particular, inspect table-register residency and lookup/setup costs rather
than inferring machine savings from source counts. Complete-model logits/state,
adapter and cancellation parity and matched CPU-only complete-request benefit
remain separate gates under [cross-generation promotion](#cross-generation-cpu-promotion).
The reviewed 0.1.31 bundle delivers these paths without closing those gates.
Changed NEON helper registry APIs retain their separate publication obligation.

### Joined BF16 prompt tiles and fused packed-KV scans

The pinned source extends the ordinary CPU and explicit tiled-prefill
paths without changing precision or selecting a device profile:

- Compatible BF16 prompt projections share the existing joined row-worker
  submission and rounded activations. The recurrent beta/alpha pair already uses
  that consumer. Existing exact 8/4/1-row kernels and bounded sibling partitioning
  are reused; transform, targeted-adapter and external-executor guards keep
  their existing paths. Failure joins all work and clears every grouped output.
- Packed-KV encoding checks finite coordinates during its existing ordered
  binary64 norm accumulation. Portable value accumulation checks each rounded
  result during its existing separate binary32 multiply/add traversal. Record
  bytes, public unchanged-output rejection and poisoned private scans retain
  their contracts; no persistent storage or helper API is added.

These omit repeated preparation/submissions or validation traversals. They do
not establish lower machine cost: interleaved checks, register pressure and
dispatch costs still require codegen and complete-request review. Native,
portable and feature-disabled controls, complete-model state/logit/adapter/
cancellation parity and matched CPU-only benefit remain separate gates under
[cross-generation promotion](#cross-generation-cpu-promotion). X1 applicability
does not supply an X1 timing result. The fixed X2 CPU-bundle comparison cannot
qualify these sources. The 0.1.31 binary delivery does not replace a newly
declared matching-source workload or its independent acceptance.

### Provisional GDN and prepared current-token KV

- Graph-owned eight-row GDN writes directly to an unpublished recurrent delta.
  Committed state remains immutable until success; public defensive helpers
  retain their failure behavior. Bonsai's geometry omits a nominal 144 MiB final
  copy per token, without removing recurrent reads/writes or changing admission.
- Packed attention prepares the current K/V once in private records and reuses
  those bytes at final append. Layer entry, failure, commit, reset and copying
  invalidate reuse; narrowed final-layer evaluation retains ordinary encoding.
  Tail/page reservation still occurs at append. No new record payload is retained.

Qualify exact native/portable arithmetic, stale-record and late-failure rejection,
selected-cache and FP16 state/adapter/cancellation behavior, codegen and resources.
Packed-cache equivalence is within the selected codec, not equivalence to FP16.

### Preparation storage and tokenizer

- PQ2 SDOT uses compact byte planes; baseline NEON retains widened lanes.
  Each 128-column native payload is 136 rather than 392 bytes, plus a 24-byte
  vector header per scratch owner. Q8_K bytes and floating accumulation order
  remain unchanged; these are logical storage counts, not process-memory savings.
- Width-four short convolution prepares immutable coefficients at graph
  construction without a second copy. Decode/prefill retain FMA, SiLU and history
  order; other widths and raw-slice helpers keep their existing representation.
- Uncached BPE pieces up to sixteen bytes merge on bounded stack storage.
  Adjacent-rule caching preserves minimum-rank/leftmost selection, corruption
  errors and token limits; longer pieces retain the bounded heap path.

### Dispatch and attention preparation

- Prepared PQ2 activations retain a safely detected SDOT capability for one-,
  four- and eight-row consumption, avoiding feature probes inside block loops.
  Native scratch adds eight padded header bytes; fallback remains independent.
- Six-head and paired-token attention keep aligned native score reductions in
  registers with scalar tails, preserving temporal FMA lanes and addition order.
- Eligible parallel attention joins query normalization/RoPE with K/V
  normalization, RoPE and rounding. Divisible partitions omit one submission and
  error-slot allocation per full-attention layer. Query failures take precedence;
  the earliest original K/V chunk wins after all workers join. Only provisional
  scratch may change on failure.

### Tiled dispatch and adapter preparation

- PQ2 prefill reuses prepared SDOT/I8MM capabilities across row/token tiles and
  tails, preserving integer kernels, symbols, scales and baseline fallback.
- Single-, paired- and triple-buffer dispatches keep at most eighteen error
  slots on the stack, including nested calls. All tasks join before returning
  the earliest failing chunk; worker reservations remain conservative.
- Adapter-enabled FFN combines original-basis SwiGLU preparation with the down
  projection's signed Hadamard preparation in existing buffers. The down adapter
  continues to consume original-basis input; accelerator eligibility is unchanged.

### Grouped dispatch, hardware half widening and exact LUT execution

- Compatible PQ2/Q8_K siblings share one row-pool submission and scoped input
  preparation. Check every extent first; clear all sibling outputs on failure
  and retain sibling/chunk error order. At most four matrices use seventy-two
  bounded descriptors, without weight copies or a second pool.
- Safe `bonsai-neon-dot` FP16 helpers use baseline NEON `FCVTL`/`FCVTL2` for finite
  arrays and exact integer decoding for infinity/NaN arrays, retaining sign and
  signaling-NaN payloads. Portable decoding and raw-u32 rounding remain controls.
- Explicit `Pq2LutExecutor` builds a 2,048-byte activation-pair table per 128
  columns for all output rows. Each invocation, including siblings, rebuilds its
  tables; retained capacity is bounded by maximum width (80 KiB at 5,120).
  Preserve Q8_K fused/separate accumulation, odd-group Q8_0 and all PQ2 symbols.
  Unsupported tensors stay on CPU. Include table/cache costs against SDOT before
  selecting this executor; it is never selected automatically.

### Complete-row SDOT, fixed attention lanes and bounded GDN phases

- SDOT keeps complete one-/four-/eight-row projections, half widening and ordered
  floating accumulation inside one feature call. Preserve Q8_K scales, symbols,
  fused/separate arithmetic and 136-byte prepared blocks. Baseline NEON, scalar
  and multi-token kernels retain their paths.
- Six-head/paired-twelve-query attention consumes sixteen key columns per loop
  with four fixed accumulator indices, preserving half-conversion sharing,
  FMA lanes, masks, tails, reductions and paired-token sharing.
- Eight-row GDN uses two four-row arithmetic phases with sixteen accumulator
  vectors per dot phase. All key dots precede updates; publication remains atomic.
  Keep 4 KiB staging and eight scalar deltas. Repeated key/query reads must be
  included in benefit and codegen/spill/stack review.

### Scoped PQ2 validation, tiled Q/K/V preparation and temporal GDN

- A borrowed prepared-PQ2 view validates activation scales once per projection
  or sibling group. The immutable borrow binds current bytes; weight-scale,
  geometry and result checks remain. Public unprepared calls stay defensive.
- Tiled attention joins Q/K/V preparation in one token-partitioned submission,
  preserving query-first and earliest-K/V error precedence and transactional state.
- Multi-token eight-row GDN uses four-row phases for source-state and in-place
  paths. All key dots precede updates; staging and publication stay atomic.
  Lower source register pressure alone does not establish benefit.

### Native Q8_K preparation, fitted KV errors and WY score storage

Prism candidate `f2088d2c87dee78730cf5e582dd35301b47db195` combines three CPU
changes against same-collector baseline `1b9a33e`.

- Native Q8_K preparation (`5467320`) retains four quarter maxima during the
  existing 256-value scan. It searches the first matching 64-value quarter for
  the signed maximum and keeps the original first-index tie rule. Valid signed
  codes narrow directly and sum in 16-bit lanes. Check the existing independent
  half-boundary capture and `simd_neon_q8k_preserves_leftmost_ties_and_signed_block_sums`.
- Fitted K/V encoding (`9bd16a2`) evaluates two distinct scales in one walk of
  the code and target rows. Each scale retains its own ordered binary64 FMA chain
  and binary32 reconstruction rounding. Check the paired helper against two
  single-scale calls, including one-sided overflow and corrupt codes. Use the
  codec's existing scalar-reference and native packed-record identity tests.
- WY-F32 prefill (`90e1bf7`) stores only causal shared query and key scores.
  A subchunk of `n` tokens uses `n²` floats per key head. A 16-token tile with
  16 key heads uses 16 KiB of active shared-score storage, down from 128 KiB.
  Retained capacity can reflect an earlier wider tile. Check fused/unfused
  bitwise parity, 33/40/64-token splits against independently computed scores,
  and rejection of truncated score storage before state or output writes.

The bounded local test launch ended at supervisor admission before Cargo
started. Native and feature-disabled compilation and tests remain pending.
Compare matched-power X1/X2 complete requests for latency and throughput before
claiming benefit or repinning Runner. For individual attribution, use the same
collector with one of the three commits applied per candidate.

### Combined token-inference headroom candidates

The local Prism fan-out starts at `c10c205`, first integrated in
`05506fdb1b8f485649381bebe51c3ad57866c1c8`. The reviewed follow-up candidate is
`74596baf1521d002be08508b4d55e339cf660b35`. These exact-execution source
candidates are independent of the published runtime pin; no measured throughput
or capacity increase is implied:

- Projection (`2dd5ab8`, `8022b51`): scope immutable PTQ1 and Q8 prefill tile
  validation across output rows, retain panel/token extents and odd tails, and
  use native FCVTNS/FCVTAS for the respective Q8 rounding contracts. Reject
  out-of-range and nonfinite products before returning integer codes and sums.
- Attention (`e751a48`, `4471ca0`, `71f6810`, `19e5eb1`): bounded ordered K3/K4
  encoding uses precomputed exact rounded decision thresholds, with exhaustive
  fallback; grouped and paired packed value scans compact admitted weighted
  windows, portable grouped queries share centroid decoding, and exact pinned
  softmax uses padded vector tails and a singleton result.
- Recurrent (`f819e9a`, `be0521f`, `b83fd4b`, `2a975d3`): pair adjacent exact
  temporal updates, reuse the four-row singleton state-only kernel, retain one
  rolling WY decay row and emit scaled deltas in the solve, and feed completed
  head borrows directly into the existing Hadamard instead of gathering them.
  Preserve the independent chunkwise opt-in and state publication controls.
- Adapter and sampling (`c3a7e33`, `a2c72e8`, `b59d228`): finish provisional
  LoRA B corrections four rows at a time, prune the pinned vocabulary heap in
  64-logit blocks without changing ties or adjustment order, and share LoRA A
  input loads across pairs while using idle row workers when the existing work
  threshold and pair geometry admit it.

The follow-up source review adds exact active prefill panel identity against
borrowed tokens (`e67f8bb`), retains the portable paired-key first-error order
and strengthens threshold/softmax rejection controls (`768a3af`, `bd1e473`),
consolidates singleton recurrent phases and narrows singleton provisional
output scratch (`10970eb`), and independently checks late LoRA worker failure
and retry (`6bb7906`). No new numerical profile or backend is enabled.

The 2026-12-05 integrated local correctness pass used the pinned
`nightly-2026-11-09-aarch64-pc-windows-msvc`, locked offline Cargo, explicit
ARM64 target and four Cargo jobs. The declared 12-minute allowance (estimated
10–11 minutes) covered setup, compilation, checks, power and cleanup. No lane
ran tests on its own. The actual results were:

- `cargo fmt --all` completed and source-diff whitespace checks passed.
- Combined `cargo test -p prism-inference -p bonsai-neon-dot --lib
  --features prism-inference/parallel-rows` at `91e2806`, with 22 named filters
  and one test thread: exit 101 before any test executed, because two ARM64 KV
  threshold intrinsic imports were missing. Corrected them in `dce8325`.
- Release Clippy over both explicit packages, `--all-targets --features
  prism-inference/parallel-rows -- -D warnings`, at `dce8325`: exit 101 on the
  Q8 helper's doc paragraph; corrected in `6493d36`.
- Separate ARM64 `--no-default-features` Release Clippy over both packages and
  all targets at `6493d36`: exit 101 on source and test lints (constant chunk
  slicing, tuple conversion, naming, closures, empty assertions and regression
  length); corrected in `05506fd`. Neither failed Clippy invocation nor the
  failed test invocation was replayed. The non-ARM target was not installed.
- Narrowed native Release `cargo check -p prism-inference -p bonsai-neon-dot
  --lib --features prism-inference/parallel-rows` at `05506fd`: exit 0 (29.74 s),
  which establishes library type checking only, not test compilation, linking,
  strict lint acceptance or numerical parity. The owned-language guard passed
  for both repositories.

The X2E94100 laptop was on battery at both observed endpoints (80% to 76%,
battery saver off at both); continuous power stability is unknown. The workload,
including generated-target cleanup and final power observation, took 9m47s.
The four started command-shell PIDs were absent at cleanup; no independent
native-Job closure receipt was collected. No model, benchmark, complete test
suite or CI ran. Only this concise record is retained; the two generated target
directories were removed. This earlier record supplies no test or strict-analysis
verdict.

In the subsequent owner-requested follow-up, the three independent source lanes
ran no validation. The one integration workload declared a 15-minute maximum,
estimated 13–14 minutes including cold named-test linking, strict native and
fallback analysis, power, cleanup and evidence retention. It used the same
pinned compiler, locked offline Cargo, explicit ARM64 target and four Cargo
jobs. Results:

- The 30-filter test build at `fd89af4` stopped with exit 101 before any test
  executed on denied trivial empty-array casts; fixed in `1f60af8`. The first
  native strict analysis at `1f60af8` stopped with exit 101 on two typed tuple
  conversions; corrected in `74596ba`. No failed executed test was replayed,
  and no clock was restarted.
- At exact final source `74596ba`, Release `cargo clippy -p prism-inference
  -p bonsai-neon-dot --all-targets --features prism-inference/parallel-rows
  -- -D warnings` passed (30.10 s). The same explicit packages and all targets
  with separate output and `--no-default-features` passed (10.12 s).
  Only native ARM64 was installed; non-ARM cross-target analysis was skipped.
- At the same revision, `cargo test -p prism-inference -p bonsai-neon-dot --lib
  --features prism-inference/parallel-rows --no-fail-fast -- --test-threads=1`
  with the following 30 unique filters linked and passed all 30 cases (8 helper,
  22 runtime, zero failed or ignored). Build/link elapsed 1m36s; test execution
  was 0.08s and 0.07s respectively. The other tests were filtered out.

  - Projection/Q8: `scoped_ptq1_prefill_matches_scalar_with_odd_tails_and_panel_extent_checks`,
    `scoped_q8_prefill_matches_scalar_with_odd_tails_and_panel_extent_checks`,
    `scoped_ptq1_prefill_rejects_stale_pair_panels_before_dispatch`,
    `scoped_q8_prefill_rejects_stale_pair_panels_before_dispatch`,
    `tiled_ptq1_and_q8_0_16_and_32_token_tiles_match_scalar_bits_and_reject_nonfinite`,
    `exact_q8_code_conversion_matches_scalar_rounding_and_rejects_range`,
    `pinned_q8_preparation_matches_independent_native_rounding_capture`.
  - Attention/KV: `bounded_ordered_pack_matches_exhaustive_rounded_distances`,
    `strided_scanners_and_accumulators_match_portable_0_ulp_across_pages`,
    `strided_v4_group_rejects_late_malformed_scales_without_publishing`,
    `neon_assisted_encode_matches_scalar_bit_for_bit_across_sweeps`,
    `scalar_paired_group_dot_shares_codes_without_changing_lane_order`,
    `scalar_pair_strided_scores_preserve_first_failure_and_unpublished_row`,
    `pinned_softmax_partial_rows_match_scalar_padded_order`,
    `pinned_softmax_rejects_nonfinite_full_and_partial_groups_atomically`,
    `pinned_attention_softmax_matches_native_masked_physical_rows`.
  - Recurrent: `pinned_gdn_temporal_pipeline_fuses_distinct_tokens_and_preserves_group_bits`,
    `pinned_gdn_staged_rows_match_independent_scalar_bits`,
    `pinned_gdn_grouped_finite_masks_replay_original_row_failure_bits`,
    `singleton_state_only_decode_group_matches_defensive_rows_and_retries`,
    `chunkwise_gdn_four_row_and_vector_update_matches_single_row_bits`,
    `borrowed_gdn_hadamard_heads_match_gathered_bits_with_token_stride`.
  - Adapter and sampling: `lora_multi_b_decode_quad_finish_preserves_zero_bits_and_late_rejection`,
    `lora_multi_b_decode_pinned_ranks_match_scalar_bit_exact`,
    `lora_multi_b_decode_late_rejection_keeps_output_and_retries`,
    `lora_multi_a_decode_pairs_match_scalar_and_clear_late_failure`,
    `lora_multi_4way_a_matches_scalar_bits_across_ranks_and_tokens`,
    `wide_heap_lane_mask_preserves_every_lane_and_signed_zero_tie`,
    `wide_heap_pruning_preserves_sparse_adjustments_at_block_boundaries`,
    `lane_pruned_heap_preserves_native_ties_threshold_advances_and_tails`.
- Formatting, final source diff whitespace check and both owned-language
  guards passed. The checked comparison collector files and manifests match
  the baseline; the matching-source pair is named in the
  [comparison guide](../tools/cpu-bundle/README.md#current-source-preparation-and-capture).

The X2E94100 laptop was on battery at both observed endpoints (66% to 56%,
battery saver off); continuous power stability is unknown. Workload and cleanup
finished in 5m57s, well before the 15-minute ceiling. All four command-shell
PIDs were absent at cleanup; no independent native-Job receipt was collected.
The two generated target directories were removed, with no raw logs or binary
evidence retained. No model inference, benchmark, complete test suite or CI ran.

The owning qualification still requires production Release linking,
feature-disabled execution parity, generated-code and scratch-accounting review,
and full-model logits, state, adapters, cancellation and replay. Use the same
reviewed collector, prompt,
completion extent, cache, worker and tile configuration on both X1 and X2,
with matched aggregate and per-arm power. Separate prefill, decode, cache-write,
adapter and sampling attribution only where needed for a concrete decision.
Preserve the existing runtime pin and rollback until the owning gates admit a
new release; do not infer a measured gain from removed operations or scratch.

#### Further integrated exact-work candidates

A second four-lane source fan-out from Prism `74596ba` integrates at
`d78c05411496b7b1c909e42cf85791a3467445a0`. This is a source candidate, not
a measured or compiled improvement over the earlier qualified source:

- Projection (`bc5ddfa`, `ab23f37`): share the scoped PQ2 prefill tile proof
  across row dispatches, including exact panel bytes, correction sums and scale
  bits; rebuild from original tokens on fallback. Use integer-magnitude NEON
  reductions for Q8/Q8_K maxima and nonfinite rejection, preserving the signed
  leftmost Q8_K maximum and the original quantization and scale arithmetic.
- Packed attention (`51c84dc`, `e429699`, `0a97b67`, `4d86168`): fuse
  rotation signs into the initial butterflies using disposable rows, reuse
  grouped strided scan preparation for long singleton partitions, use native
  binary32 division for exact binary32-input normalization (independent
  binary64 oracle retained), and keep pinned softmax pairwise reductions
  native with an all-head-validated singleton shortcut.
- Recurrent (`6287b6d`, `8e8f271`): run temporal GDN two-row work directly
  in unpublished graph deltas, relying on complete query dots to reject
  nonfinite updated cells; retain immutable-source defensive replay and
  singleton state-copy/decay fusion. Defensive publication remains separate.
- Adapter and sampler (`c1d8544`, `9a9e12d`, `b562aef`): finish pinned
  LoRA prefill token pairs four rows at a time, preserving row-prefix failure
  behavior; use wide ordered greedy masks, one block finite reduction, and a
  linear sparse-adjustment cursor without resequencing the pinned heap.

Integrated source formatting completed at `211971b`, followed by the final
sign-index safety comment in `d78c054`; the final source diff whitespace check
passed. No independent lane built or ran tests.

The 2026-12-05 integration correctness workload declared 12 minutes total
(estimated 8–10 minutes anticipating native and feature-disabled test linking,
strict lint checks and cleanup). The intended fixed commands used the pinned
`nightly-2026-11-09-aarch64-pc-windows-msvc`, locked offline Cargo, explicit
ARM64 target and four jobs:

- Native `cargo test -p prism-inference -p bonsai-neon-dot --lib --features prism-inference/parallel-rows --no-fail-fast -- --test-threads=1`,
  with 33 named filters covering the new PQ2 scoped panel, magnitude, rotation,
  normalization, singleton scans/softmax, provisional GDN, LoRA and sparse
  sampler checks plus existing cross-path parity/rejection controls.
- Strict Release Clippy for both packages, all targets, with the native
  parallel-rows features and separately with `--no-default-features`, each
  with `-- -D warnings`; a feature-disabled runtime-only named test command.
- Final format check and each repository's owned-language guard.

Every command admission returned exit 1, `Artifact storage could not be opened safely.`,
before any Cargo/test output; no build, lint, compiled regression, formatting
check or language-guard verdict was obtained from the workload. The native
maintenance supervisor image SHA-256 was
`f65e3a697f0175c4f723a56123b1bdc5bea9583c6ded3801ac9416aa1fd0d589`.
The request files were inadvertently placed beneath the Runner Git checkout;
the file-request path policy rejects Git ancestry. Use the documented admitted
external request path or stdin on a separately authorized future workload,
without relaxing that guard. The closed attempt was not retried.

All aggregate and command endpoint power observations were AC online, charge
64%, energy saver off, using the digest-verified prebuilt `bonsai-ci` power
helper from `58739f972aabf7daaa22d2459ef8c0e983fc2a5c`. Continuous stability
is unknown. Total observed elapsed time including cleanup was 1.47 s; scratch
was absent at cleanup. No native child-start/closure receipt was available.
No model, benchmark, complete test suite, CI or publication ran. This concise
record retains the losing admission; no request files, raw logs or target trees
are retained from the workload.

Retain final integrated native and feature-disabled compilation, strict lint and
named test acceptance as open gates, including helper/runtime source identities,
production linking, generated-code and scratch review, complete-model state,
logits, adapters, cancellation and matched-power X1/X2 complete requests.
The earlier `74596ba` verdict applies only to that earlier revision. No
runtime pin, precision default, performance claim or accelerator promotion has
changed.

#### Integrated PQ2 decode and prefill candidate

Prism `8062e9fbaa82906a6d62c740c1b24c20a3eb8cc5` combines four source lanes
from `8d1b49f3e76206308787e513381c560b362a4c8f`. The [comparison procedure](../tools/cpu-bundle/README.md#current-source-preparation-and-capture)
identifies the matching collector. Runner retains its released 0.1.54 pin.

- PQ2 decode interleaves four SDOT rows. The two middle masked digits contribute
  multiples of 16 and 4, so two successive arithmetic shifts by two preserve the
  signed integer sum exactly. I8MM prefill pairs packed rows once per half before
  extracting the four digit planes. Q8_0 and PQ2 load eight half scales directly
  into conversion lanes and check both signs of infinity and NaN.
- Packed K4/V4 scans use four byte planes of the original centroid bits.
  A 64-coordinate rotation tile combines six ordered butterfly stages before
  storing the intermediate row. Paired three- and four-bit value scans stream
  strips for one to three heads and retain shared strips for larger groups.
- Provisional temporal GDN combines two query and two next-key reductions while
  tracking intermediate overflow. The 128-wide decode path keeps the scale pairs
  in NEON and checks all eight query outputs before group publication.
- CPU decode can overwrite an initialized private logits row, saving a zero fill
  of 993,280 bytes on a same-size Swift step. Shared snapshots stay immutable.
  Activation and logit checks reduce unsigned magnitudes over at most 1,024
  floats at a time. Swift sampling applies sparse history adjustments to wide
  selections too. For k above 128 the working set holds at most min(2k, vocabulary)
  candidates and sorts only k by descending logit and ascending ID. The native
  small heap retains its separate tie behavior. Zero keeps unsorted input order.

On 2026-12-12 the single integration workload took 417.43 seconds through
scratch cleanup and final power observation. The 600-second allowance
(480–540 estimated for cold compilation, linking, checks, cleanup and reporting)
also covered recording the result. The verified prebuilt Rust supervisor and
power helper identified in the preceding record were used with stdin requests.
Cargo used pinned `nightly-2026-11-09-aarch64-pc-windows-msvc`, locked offline,
four jobs and the explicit native target. Only ARM64 was installed.

| Integrated check | Result | Charge before / after |
| --- | --- | --- |
| Formatting changed Rust files | Passed | 53% / 53% |
| Release Clippy, both packages, all targets, parallel rows, warnings denied | Exit 101 at `4276d91` on one test's empty-vector assertion. Corrected in `8062e9f` without replay | 53% / 54% |
| Same strict analysis with default features disabled and no parallel rows | Passed at `8062e9f` | 54% / 54% |
| NEON helper `i8mm_prefill_parity`, filter `pq2_i8mm_` | 2 passed | 54% / 55% |
| `prism-inference` and `bonsai-neon-dot` libraries with `prism-inference/parallel-rows` | 32 runtime and 21 helper cases passed, zero failed or ignored | 55% / 57% |
| Pinned format check, both source-language guards and both source whitespace checks | Passed | 57% / 57% |

The focused cases included ordered and scalar parity, malformed scales, overflow
and signed zeros, checkpoint cancellation, immutable logits, seeded selection
and wide full-sort controls. Capability-gated tests can return early. The run
did not trace individual instructions. AC was connected and energy saver off
at every observed endpoint (aggregate 53% to 57%). Continuous stability is
unknown. The dedicated temporary target was removed and Cargo's shared build
cache retained. No model, benchmark, complete suite or CI ran. Native lint
acceptance on corrected source and matched X1/X2 request timing remain open.

#### Short verification and packed projection candidate

Compare Prism 0.1.58 with the [integrated source pair](../tools/cpu-bundle/README.md#current-source-preparation-and-capture)
ending at `d159cb7`. Runner's runtime and helper pins stay at the release.

- PQ2 SDOT shares its odd tail with the unrolled loop. NEON Q8_K narrows
  rounded words directly and checks block extrema. PTQ1 reuses adjacent
  base-three residues and reduces integer lanes with pairwise addition.
- PQ2 I8MM streams row pairs for two through seven tokens, avoiding a
  1–4 KiB expanded weight tile. The eight- and sixteen-token kernels keep
  native output pairs together. Inspect sixteen-token code for spills.
- Each prepared PQ2 or PTQ1 eight-row result shrinks from 2,048 bytes to
  256 bytes through eight tokens and 512 bytes for nine through sixteen.
  NEON WY prefill reads each initial state row pair eleven times for
  sixteen tokens, down from sixteen, retaining the per-dot reduction order.
- A two-token Swift packed attention tile can use eight or twelve workers
  instead of four. Four tokens can use sixteen instead of eight. Splitting
  a six-head group keeps the score budget fixed but can scan its KV history
  two or three times. Compare short and long histories separately. A failed
  split replays the first failing group in original head order after join.

On 2026-12-13 one integration workload took 290 seconds through scratch
cleanup (360 estimated, 420 allowed for cold builds, checks and cleanup).
Cargo ran locked and offline on `nightly-2026-11-09-aarch64-pc-windows-msvc`.
Strict Release Clippy on all targets for `prism-inference` and `bonsai-neon-dot`
with parallel rows exited 101 on intermediate source. After corrections it
passed on native ARM64 and the x86_64 fallback compile check. Changed-file
format and source-language checks passed. Native focused tests passed all
five I8MM parity cases, sixteen helper and sixteen runtime cases. Capability
guards can return early. Individual instructions were not traced.

The initial power helper rejected the status option. Aggregate start and
first native lint endpoints are unknown. The fallback check first observed
AC at 95% with saver unknown. The successful tests and final lint checks
started and ended on AC at 96% with saver off. Cleanup ended the same way. Continuous
power is unknown. Temporary output was removed and Cargo's shared cache
retained. No model, benchmark, full suite or CI ran. The counts above
describe source changes. End-to-end performance on X1 and X2 remains open.

### Prepared packed-KV queries and CPU preparation reuse

- Prepare each immutable rotated query before scanning keys, moving query/
  codebook validation and native selection outside the history loop. Each
  record still validates length, scale, canonical zero and finite result;
  public single-record scoring stays defensive.
- Internally quantized PQ2 activations reuse exact per-sixteen-value sums.
  Arbitrary public blocks retain value-derived sums. Bytes, scales, reduction,
  ISA fallback and allocations are unchanged.
- Eligible prompt convolution reads committed history into provisional next
  history without a preceding copy. Preserve FMA/SiLU and publication order;
  other geometries keep their existing path.

### Scan-owned packed values and joined prompt projections

- Packed attention owns one provisional value accumulator for the complete
  history scan. Validate codebook/native dispatch once and each record's
  encoding, weight, scale and arithmetic. Failure prevents publication;
  public single-record accumulation keeps unchanged-output rejection.
- Compatible prompt-tile PQ2 siblings share a row-pool submission and prepared
  activations. Targeted adapters retain sequential failure precedence;
  unsupported geometry/transforms/executors keep existing paths. Ordinary
  single-token ingestion does not acquire prompt tiles.
- Prepared native PQ2 consumption uses the helper's extent check on success
  and classifies malformed extents after rejection, preserving shape-error
  precedence. Baseline NEON and portable consumers keep their own checks.

Verify the exact release lock and consumer before execution.

### Ordered packed-KV code selection

Pinned Prism source includes `57de5193ce5aaad20eecfe6ce6c646b88ca7cabc`, which reduces
repeated distance calculations during packed K/V encoding. Automatic encoding
brackets the nearest entries in the existing ordered 8/16-entry codebook,
compares the original rounded binary32 distances, and recovers the earliest
entry when several distances round to the same minimum. It uses no midpoint
approximation, new codebook, persistent scratch or additional allocation.
Explicit `Quantizer::scalar` encoding retains the exhaustive search as an
independent control.

The consumer is current-token `PackedCache::prepare` for K4/V4, fitted K4/V4
and K4/V3 caches. FP16 caches do not consume it. Native, portable and
feature-disabled automatic encoding share the same search; no optional ISA
or helper publication is added. Focused controls compare exhaustive selection
at centroid/midpoint boundaries, neighboring binary32 values, extreme rounded
ties and deterministic finite bit patterns, then compare complete packed
records across scale extremes and fitted-scale selection.

The reviewed 0.1.31 bundle includes this source change without a measured X1 speedup.
Strict native/fallback compilation, exact codec and failure controls do not
replace complete-model state/logit/adapter/cancellation acceptance, codegen,
resources or matched CPU-only complete-request benefit under the
[cross-generation promotion gates](#cross-generation-cpu-promotion).

### Head-scoped GDN decode and packed value result checks

The pinned source removes repeated work from ordinary CPU decode:

- Eligible pinned GDN decode admits a complete head before traversing its
  eight-row groups. Geometry and baseline-NEON selection happen once per head;
  the existing four-row arithmetic phases, immutable committed source and
  defensive failure replay remain unchanged. At Bonsai's 128-row head geometry,
  this replaces sixteen admissions/selections with one, omitting 34,560 repeated
  selections across 48 recurrent layers and 48 value heads per token. Completed
  groups alone publish their output into provisional scratch; the graph retains
  its complete-state transaction. Unsupported shapes, arithmetic profiles and
  feature-disabled builds retain their existing grouping.
- Packed value accumulation checks finite results during its existing update
  loop. Native execution combines exponent-bit predicates while the four results
  remain in NEON registers; portable execution checks each updated scalar. This
  omits the separate scan of 256 stored results for every accumulated value row.
  Separate binary32 multiply/add rounding, codebook/record validation, poisoned
  scan rejection and the public single-row helper's unchanged-output failure
  contract remain intact. No cache payload or retained scratch is added.

These are source work reductions, not measured X2 speedups. Focused controls
cover scalar-bit agreement, complete-head geometry and fallback, late failure
and recovery, each SIMD lane's overflow detection and public failure atomicity.
Compiled controls, strict native ARM64 Release analysis and linking, feature-disabled
execution, ARM64 codegen/resources, full-model state/logit/adapter/cancellation
parity and matched CPU-only complete-request benefit remain pending. Apply the
[cross-generation promotion gates](#cross-generation-cpu-promotion); X1 deployment
and performance claims retain their applicability and measurement boundaries.
The reviewed 0.1.31 bundle consumes these paths; binary delivery does not qualify
their benefit. Changed NEON helper registry APIs retain separate publication gates.

### Zero-weight packed values, temporal GDN heads and joined Q8 tiles

The pinned shared CPU source extends ordinary packed-cache attention and the
explicit tiled-prefill consumer. They do not change cache or weight precision:

- A private packed-value scan validates each record, weight and weighted scale
  before skipping decoding and all 256 channel updates when the weighted scale
  rounds to either signed zero. The scan owns its initial positive-zero sum;
  separate finite binary32 additions cannot introduce negative zero. Public
  single-record operations retain their defensive arithmetic for caller-owned
  negative-zero destinations. Invalid records still poison the entire scan.
- Exact temporal GDN prefill admits immutable token geometry and selects native
  execution once for a complete 128- or 256-row square head. Every eight-row
  group retains its existing temporal kernel, staging and publication order.
  A failed native group replays the defensive row-major path from committed
  source; unsupported targets and geometry retain their existing grouping.
- Joined prompt projections also admit PTQ1, odd-group PQ2 and short row tails
  through their existing exact row kernels. Each format retains its activation
  quantizer and arithmetic. Original-basis transforms, targeted adapters and
  external executors retain their existing admission and fallback. This extends
  the explicit prompt consumer; ordinary decode does not acquire prompt tiles.

These changes add no persistent scratch, expanded weights, optional ISA or helper
API. Scalar-bit, signed-zero/subnormal, corrupt-record, late-failure, recovery,
cancellation, adapter and integrated-consumer controls are independent of timing.
The zero-weight opportunity depends on the selected history's actual probabilities;
head-scoped admission and fewer worker joins likewise establish no speedup alone.

Qualification requires final-source native and fallback strict Release analysis and
focused controls, ARM64 codegen/stack review, complete-model logits/state/adapter/
cancellation acceptance, and a newly declared matching-source CPU-only request
comparison under the [cross-generation gates](#cross-generation-cpu-promotion).
Keep ordinary K4/V4 decode, exact tiled prefill and PTQ1 acceptance distinct.
The fixed 0.1.23/0.1.25 comparison cannot qualify these paths, and their inclusion
in the 0.1.31 development bundle does not close those independent gates.

### Compact KV rotations and joined Q8 decode siblings

The pinned Prism source extends the shared CPU pathway:

- Packed-cache rotation signs use 768 bytes of boolean masks instead of 3,072
  bytes of binary32 multipliers per quantizer. The native helper stages one row
  for all three rotation or inverse passes, selecting NEON once and retaining
  finite-result checks after every pass. Scalar multiplication and Hadamard
  remain independent controls. Seed order, binary32 rounding, signed zero,
  subnormals, packed record bytes and unchanged-output rejection are preserved.
  This applies to packed query and K/V preparation, including ordinary K4/V4.
- Same-format PTQ1 and odd-group PQ2 decode siblings reuse one prepared Q8_0
  activation and row-worker submission through their existing exact row kernels.
  Format, quantizer, transformed basis, adapter and external-executor guards stay
  separate. Failure joins work and clears all sibling outputs. Ordinary Bonsai's
  even-width original-PQ2 projections retain their existing Q8_K consumer; this
  extension supplies no benefit claim for that path.
- Integrated exact temporal GDN controls use an independent scalar recurrence
  at 128/256-channel heads and 8/16/32-token tiles, including unsupported-width
  fallback, signed zero/subnormals, final-token/final-row failure, immutable source
  and dirty-delta recovery. These controls change no recurrent runtime arithmetic.

Prism's separate `cpu_candidate_check` collector describes explicit current-source
FP16/K4/V4 and ordinary/exact-tiled profiles. Its adapter-free Bonsai 2.5 PQ2
schema-3 receipts bind context, tile and full caller-provided scratch reserve.
The collector covers at most 128 rendered prompt tokens and 32 output tokens.
The separate original-PQ2/Orca and fixed registry packets retain their historical
replay formats. See Prism's
[collector contract](https://github.com/symbiogenesis/prism-inference/blob/main/docs/cpu-bundle-comparison.md#current-source-cpu-profiles).

The earlier predeclared local source diagnostic stopped at native supervisor
process creation before Cargo or any test started; it was not retried. The
source-bound 0.1.31 binary delivery does not convert that failed attempt into
compiled-control acceptance. Separate native ARM64 strict Release analysis,
helper tests, feature-disabled controls, collector linking, ARM64 codegen/stack,
complete-model state/logit/adapter/cancellation and matched complete-request
benefit remain pending. Changed helper registry APIs retain their publication
obligation. No precision default, X1 timing or accelerator-profile promotion
follows from binary delivery, source work counts or synthetic controls.

### Scoped recurrent RMS weights

The pinned ordinary CPU source validates immutable recurrent RMS weights once
per layer traversal or complete temporal tile. The borrowed scope retains the
weights for all value heads, allowing native and portable square-sum scans to
omit repeated weight loads and finite checks. Input, epsilon, geometry, scale
and output checks remain per invocation. The defensive RMS operations retain
their existing validation; the scope adds no persistent scratch, new ISA or
precision change. RMS reduction, normalization and SwiGLU ordering are unchanged.

Independent arithmetic and failure controls cover repeated heads, row tails,
signed zero, subnormals, invalid inputs and graph recovery. These controls and
the reduced source work do not establish complete-model parity or X2 benefit.
Require final-source native/portable/feature-disabled analysis, production
linking, codegen/resources and matched CPU-only complete-request acceptance.
Inclusion in the 0.1.31 development bundle does not close those gates.

### Current-source comparison admission

Runner's `cpu-evaluation` operation `evaluate-source-comparison` checks the
collection packet. It binds independently reviewed
preparation and owner digests, matching cache/context/tile/full scratch, exact
build and helper identities, fixed messages, reversed source pairs, original
aggregate and arm clocks, native observations, output identity and cleanup.
The [packet contract](../tools/cpu-bundle/README.md#current-source-offline-admission)
defines its format and producer trust boundary. Its offline admission does not
run models, authenticate a producer, qualify continuous power stability or
permit a default change. It cannot admit the frozen registry collector's
schema-1 receipts or establish long-prefill acceptance.

For current X1 and X2 comparisons, `plan-source-comparison-build` emits exact phase
commands and source digests, `prepare-source-comparison` verifies independently
reviewed prebuilt receipts, and `capture-source-comparison` runs the declared
native ABBA workload against schema-2 preparation with the pinned Bonsai 2.5 PQ2
model, explicit adapter absence and a matching observed Snapdragon family.
Prism's `--no-adapter` collector seals the adapter condition in schema-3 arm
receipts. Select and review two compatible exact
revisions before building either arm. Prepare all helpers before the declared
device allowance and retain failed/no-go outcomes. Qualify PTQ1, adapters,
explicit tiled prefill, packed-cache, full state and long prefill independently.

When a schema-3 collector records `attention_scratch`, the evaluator reports
each arm's before/after lengths and retained capacities for shared scores,
packed decode probabilities, tiled F16 task scores and tiled packed worker scores.
The same row carries Job peak commit and available supervisor samples of private
bytes and working set. Older arms can leave scratch unknown. The two snapshots
measure endpoint Vec payloads and cannot identify transient allocation churn or
phase peaks. Apply the same source-bound collector across arms and use the
separate long-context gates before changing scratch or admission policy.

Historical schema-1 preparations bind original Swift-Bonsai-2 PQ2 and Orca at
1.3 to schema-2 arm receipts. Prism `ccec6dc286cab3fa866237ba93bca67d6ae0d5d2`
switched the runtime and collector to Bonsai 2.5 PQ2. Prism 0.1.41 includes
that switch and predates the explicit adapter-free collector contract.

Prism added the current-source collector in `68c47dfb348b5f8744257527188747a00db13510`,
after both the [joined BF16 prompt tile and fused packed-KV changes](#joined-bf16-prompt-tiles-and-fused-packed-kv-scans).
Isolating either earlier change requires a reviewed baseline carrying the
identical collector and lacking the selected change.

These source changes have pinned formatting, whitespace and owned-language
checks, with compiled acceptance pending. The predeclared ten-minute local
diagnostic stopped after about 63 seconds while linking its temporary native
supervisor against a metadata-only cached library. No Cargo command, analyzer
or test started, and the attempt was not retried. AC was connected at both
aggregate endpoints, battery saver was off and charge changed from 42% to 43%;
uninterrupted power stability remains unknown. A concise local summary retains
the original source identities, allowance, failure and cleanup. The changed
source and later review corrections still require their own owning checks.

The named model-free filters are `recurrent_rms_weight_scope` in Prism's library,
`resident_cache_index` in `bonsai-hexagon-runtime`, and `source_comparison_` in
Runner's `bonsai-tools` library. CPU coverage includes serial execution without
`parallel-rows` and a separate feature-enabled four-worker control. Select these
under the owning repositories' focused Release check recipes; include the
applicable native/fallback analyzer and feature-disabled branches. This is a
check selection, not authorization for another owner-device trial or CI run.

### Exact rotation butterflies, BF16 row pairs and recurrent validation

The pinned X1-applicable CPU source retains the existing packed-cache and
recurrent arithmetic, without changing precision or memory admission:

- Native packed-KV Hadamard rotation evaluates its first two ordered butterfly
  stages in deinterleaved sixteen-coordinate NEON tiles. The final butterfly
  normalizes and checks its results before their only store, omitting separate
  normalization and finite-result traversals. Every binary32 add/subtract and
  multiply boundary, three-pass sign order and unchanged-output failure rule
  remains intact. This serves ordinary K4/V4 query, K/V and inverse-output
  preparation; portable butterflies remain an independent control.
- Four/eight-row BF16 projections pair independent rows in NEON binary64
  lanes. Each product still rounds to binary32, then enters its row's binary64
  sum in original column order, starting from negative zero. The final sum
  rounds once to binary32. Interleaving rows shares conversion/add instructions
  without regrouping columns. Single-row and portable runtime paths remain
  controls; the helper's safe checked-slice API also has scalar fallback.
- Private provisional GDN decode uses the existing complete query reduction to
  reject nonfinite updated state. Every updated cell feeds a temporal FMA lane;
  NaN or infinity cannot become a finite reduced output, including multiplication
  by signed zero. Only the disposable, complete-width native consumer omits its
  redundant per-cell finite masks. Defensive helpers, committed-state ownership
  and scalar failure replay retain their existing behavior.
- Eligible singleton convolution tiles use the existing direct native kernel
  before the staged single-token fallback. Immutable projected rows and previous
  history feed provisional output/history without preceding copies. Unsupported
  geometry and portable execution retain staging. This covers exact-prefill
  singleton tails, not a new ordinary-ingestion convolution selection.

Independent controls cover ordered butterfly bits, BF16 row/tail boundaries and
order-sensitive cancellation, signed zero/subnormals, overflow and atomic
rejection; every GDN column with nonfinite updates and
zero/subnormal queries; and raw/prepared convolution coefficients, untouched
inputs and dirty-delta recovery. These source reductions add no persistent
storage. BF16 adds `bonsai_neon_dot::dot_bf16_rows`; the other changes add no
public helper API. Deinterleaving and row-transpose costs, codegen/stack,
strict native ARM64 analysis and linking, feature-disabled execution, complete-model
state/logits/adapters/cancellation and matched CPU-only complete-request benefit
remain independent gates under [cross-generation promotion](#cross-generation-cpu-promotion).
The source-bound 0.1.31 bundle includes the changed helper implementation;
publishing its registry API before a dependent registry crate remains separate.

The fixed local source check at Prism
`5c99a51bcfcf970bb0b07857e807af3a4a4471e4` stopped after 57.007 seconds of its
480-second allowance. Native supervision bootstrap, the owned-language guard,
compiler invocation and workspace formatting passed. Native Release Clippy
rejected BF16 binding names, combined unsafe operations and an unfulfilled lint
expectation. The follow-up source correction separates loads from reinterpretation
and removes that expectation; it was not retried. Arithmetic tests, native ARM64
analysis completion, feature-disabled checks and collector linking remain pending.
Every launched native Job reported zero remaining processes. Aggregate power
endpoints on the X2 host observed AC connected, battery saver off and charge
45% to 46%; uninterrupted power and X1 performance were not established.
Temporary driver sources, selected binaries and duplicate receipts were removed;
one concise summary remained, with retention complete 257.161 seconds after the
original start, within the same 480-second allowance.

### Fusion witnesses, precision admission and few-token tiles

The [ggml 1.0 reference review](research-register.md#ggml-10-execution-and-regression-references)
adds selected controls to the pinned Prism paths. Decode preparation reports
attempted/completed/fallback fusion counts separately from model-state commit and
packed backend dispatch. Controls must assert the path actually executed and
compare it to separately evaluated arithmetic. A completed CPU graph branch is
not proof that a particular device kernel executed. Adapters, unsupported
capabilities and failed work must not create a successful-fusion verdict.

Prepared grouped/SwiGLU/full-FFN external calls enforce their existing capability
before invoking an executor, including direct callers. This admits no new
precision: pinned Prism F16/BF16 activation rounding and speech's F32 operands
remain separate contracts. Range fixtures must distinguish BF16 from FP16,
values between representable levels, long sums and cancellation-sensitive sums.

PQ2/PTQ1 prompt tiles already share block decoding across up to 32 tokens. The
new portable Q4/Q8 tile fallback also decodes each block once across its token
rows, using a 64-byte stack-scoped integer block. It retains the existing
activation quantizer, per-block scale/product/add rounding and native dispatch.
Independent arithmetic/work-count and late-failure recovery controls include
2/3/7/9/17/24-token cases and row/column tails. Decoded-block counts are source
work observations, not latency or memory measurements.

Native ARM64/feature-disabled analysis, scalar controls, production linking,
full-model state/logit/adapter/cancellation acceptance and matched complete-request
benefit remain required. Runner's 0.1.34 development pin consumes these source
changes without qualifying the named controls, model behavior or benefit.

### Bounded attention score growth

Prism source candidate `508edc3a2d5239918f9f568de3d5833e7d730af9`
reuses initialized attention scores and grows their
allocation geometrically within the existing full-context scratch reservation.
Ordinary packed/FP16 attention and explicit prompt tiles overwrite every consumed
score before softmax; unused causal suffixes remain unread. Growth initializes
only newly exposed elements, preserves fallible reservation and changes no
arithmetic, KV state, worker policy or memory admission.

For sequential ingestion of `N` tokens with four packed-cache score rows, this
removes `8 * N * (N - 1)` redundant zero-store bytes: 512 MiB minus 64 KiB at
8,192 tokens. These are source work counts. Geometric growth can retain more
early-context capacity than exact growth; it establishes no peak-RAM reduction.
The same work reduction applies to X1 and X2 without relying on cache topology
or optional instructions.

Poisoned ordinary/tiled score controls, allocation refusal, non-power-of-two
ceilings and short tails cover storage ownership independently of timing.
Strict Release analysis/linking, compiled controls, complete-model state/logits/
adapters/cancellation and matched CPU request benefit remain pending. Runner's
0.1.34 development pin consumes these source changes without qualifying the
complete-model controls or matched CPU request benefit.

## Execution and dispatch

The default `experimental-neon` feature uses [`fearless_simd` 1.1.0][fearless]'s safe core API under
`forbid(unsafe_code)`. `MatvecBackend::Auto` selects once per matrix operation; Qwen35 and the token
driver inherit it. `Qwen35::with_backend` and `--backend auto|scalar|neon` select explicit policies.

`backend_requested` reports the requested policy. `backend_statistics` retains cumulative matrix
attempts/successes, scalar/NEON dispatches, preparation failures and fallback reasons, including
provisional work. `MatvecScratch::with_backend` forces a kernel policy; `selected_backend()` reports
the last operation and `statistics()` exposes aggregate counts without payloads. Counters saturate
at `u64::MAX`; reset and checkpoint restoration preserve diagnostics. These
packed-kernel diagnostics report floating projections as scalar; independent
baseline SIMD helpers can still execute inside those floating/state operations.
Ineligible packed operations retain their scalar path.

The pinned state SIMD implementation also uses safe baseline NEON for pinned GDN dot/update
arithmetic and attention value
tiles on the same supported Windows ARM64 build. These graph helpers retain their
scalar implementations when the feature or target is unavailable. `MatvecBackend`
continues to govern packed projections. Direct floating/BF16 helpers and pinned
graph-state helpers have separate compile-time baseline-NEON gates, preserving
their original reduction contracts. Their use is not identified by the packed
dispatch counters. These graph helpers add no optional ISA, precision mode,
graph-state layout or selection profile.

GDN keeps four independent native FMA registers, the same reduction tree and unfused
scalar tails. Its scaled update checks four results together; a failing group is
replayed in scalar lane order before publication, preserving the original finite-prefix
mutation and untouched failing lane. Attention groups four adjacent channels in each
vector while retaining all sixteen temporal accumulators, FP16 decoding, rounded
probabilities, masked-zero FMAs and the original reduction/publication order. The
accumulator payload remains 2 KiB; non-multiple-of-four tile widths stay scalar.
No model or KV payload is expanded. Compiler code generation, actual stack footprint,
complete-model parity and matched request/prompt benefit remain qualification gates;
explicit vectors alone do not establish fewer instructions or a speedup.

Baseline eligibility requires native `aarch64-pc-windows-msvc`, the compiled feature and baseline
NEON. Complete PQ2/PTQ1 rows use packed kernels; unsupported formats/targets and disabled features
use scalar. Scalar runs natively on ARM64. Optional `dotprod`/`i8mm` primitives
use the isolated `bonsai-neon-dot` feature checks; they do not require a global
target override or persistent expanded weight copy. Kernel `Auto` does not
select Snapdragon generations or
CPU/GPU/NPU profiles; that boundary belongs to the [hardware contract](hardware-capabilities.md#automatic-profile-selection).

Runtime, loader, graph, codecs and broker retain `forbid(unsafe_code)`. Safe dependency APIs are the
first boundary. Intrinsics requiring local unsafe belong in a reviewed isolated crate with safe
slice APIs and explicit bounds, alignment, aliasing, initialization, lifetime and CPU/OS feature
invariants. Public vector types and a relaxed runtime prohibition are outside that contract; Rust's
[target-feature rules][target-feature] apply.

The checked facade validates kinds, dimensions, byte extents, input/output lengths and finite
activations. Immutable payloads are checked at load or per checked block; public arbitrary `Tensor`
calls still reject malformed payloads. Fallible scratch growth stays outside hot loops, errors leave
empty output, and immutable weights/LoRA B remain shareable. Unaligned loads, scalar tails or local
copies are bounded; overreads are invalid.

Optional dotprod and i8mm require verified Windows CPU/OS detection, independently qualified
layouts/shapes/arithmetic and useful device benefit. Compile-time enabled features can bypass
runtime probing; model names, Linux reports, compilation and fault recovery do not establish
eligibility. The relevant interfaces are [`is_aarch64_feature_detected!`][detection],
[`IsProcessorFeaturePresent`][windows-features] and the installed SDK. Distributable flags remain at
the reviewed baseline; global `target-cpu=native`, `+dotprod` or `+i8mm` are outside the contract.
Detection/policy selection stays outside row/block loops. Overrides can disable features or request
supported paths.

## Packed arithmetic

The [kernel module][kernels], [graph][graph], [ternary codec][ternary], [Swift
metadata](../config/swift.metadata.json) and [symbol census](../config/swift.pq2-census.json) define
format identities. Q4_0/Q8_0/F16 helpers do not establish loader support for every artifact
inventory.

| Operation | Required arithmetic |
| --- | --- |
| PQ2 rows divisible by 256 | Q8_K activation groups; each 128-weight block decodes two-bit codes to -1, 0, 1, 2; preserve integer dots and ordered floating scales/adds |
| Odd-group PQ2 | Four independent Q8_0 scales per 128 weights, then ordered sums |
| PTQ1 | Direct canonical base-three decode, four Q8_0 groups per 128 weights (or direct `dot_ptq1_q8k` over `Q8_K` blocks), then block scale; no intermediate PQ2 block |
| TQ1_0 / TQ2_0 / TL1 LUT | Compile-time `TQ1_BYTE_LUT`/`TQ2_BYTE_LUT` tables, 128-bit NEON `dot_tq2_block`, and 16-entry INT16 `Tl1BlockLut` nibble tables |
| Hadamard/elementwise work | Preserve stage boundaries, signs, axes/basis, normalization and multiply/add order |
| Activation quantizers | Preserve maxima/ties, clipping, scales, rounding and rejection |
| Floating reductions/RMS/attention/recurrent work | Rounded f32 products and specified f64 accumulation; reassociation has a separate numerical contract |
| Prefill tiles | Bounded causal/state scheduling; faster matvec alone does not batch graph execution |
| Isolated `bonsai-neon-dot` (`SDOT`/`SMMLA`) & `u8x16` `PTQ1_0` | Safe boundary crate (`tools/neon-dot`) wrapping ARMv8.2-A `vdotq_s32` (`dotprod`) and `vmmlaq_s32` (`i8mm` `2x2` row-by-token tiles) behind runtime feature checks, plus `16`-row `PQ2`/`Q8_0`/`PTQ1` SIMD tiles and non-widening `u8x16` base-3 division-by-multiplication `PTQ1_0` trit unpacking (`dot_ptq1_q80_block`, `dot_ptq1_q8k`) |
| Fused `RMSNorm + Sign*FWHT`, `SwiGLU + Sign*FWHT` & GDN/Attention | Single-pass 16-register NEON block helpers (`rms_norm_signed_fwht_in_place`, `swiglu_signed_fwht_into`) plus Prism fused GDN causal-conv + clamped-L2 normalization and X1 `3`-head/`2`-head grouped attention & `[token][head]` F16-packed `4`-head decode; last-layer state-only prefill (`Evaluation::full_attention_kv_only`, `Evaluation::recurrent_attention_state_only`) skips dead output-proj/FFN on `layer 63`; `parallel_tile` uses a spin-then-park completion barrier |
| `speech-tts` 4-row SIMD tiles & X1 thread/speculation policy | `Dot::load_inputs`, `Dot::push_loaded`, `q8_four`, `q4_k_four`, and `q6_k_four` 4-row `rows()` tiles (`kind in 8 \| 12 \| 14`) in `src/speech-tts/src/engine/packed.rs`; `SnapdragonFamily::default_thread_budget` (`(8, 12)` X1, `(6, 6)` X2) and `SpeculationPolicy` / `completion_arguments_for_family` in `src/cpu-policy/src/`; Prism server `--cpu-family x1\|x2` (`8`/`6` row-workers), `--spec-type none\|suffix`, and `--draft-max 1..=8` |
| `speech-asr` bit-exact SIMD tiles, 4-frame frontend & batched causal prefill | Non-FMA `fearless_simd` `1x4` / `4x8` `F32`/`Q8_0` projection tiles (`PreparedBatch`, `multiply_single_into`, `multiply_batch_prepared_into`), 4-key/4-value attention kernels (`dot_4keys_seq`, `weighted_value_accum_4`), calling-thread-owned bounded `row_workers` pool, 4-frame `mixed_fft_4` + Slaney `f64` mel frontend, batched encoder convolutions/blocks, `DecoderWorkspace` + layer-wise causal `Session::prefill`, and `SnapdragonFamily::default_speech_asr_budget` / `select_asr_threads` (`(8, 10)` X1, `(8, 16)` X2) with bounded `--threads 1..=256`; preserves `ARITHMETIC_IDENTITY` bit-for-bit (`f32::to_bits()`); physical X1 throughput and model qualification pending |
| Partial-executor CPU sibling dispatch, tiled/head-major ViT & scanline RGBA downscaling | Per-group `Transforms::project_group_into_with_executor` CPU sibling eligibility (joining unclaimed `PQ2`/`PTQ1` groups and `BF16` `[beta, alpha]` pairs under partial `Pq2ProjectionExecutor` sessions), `ProjectionTile` (`MAX_TILE_TOKENS = 32`) / head-major 4-query parallel ViT self-attention / parallel `LayerNorm` and bicubic resize in Prism `SwiftVisionEncoder`, plus scanline `x_spans`/`row_sums` RGBA downscaling and chunked BGRX normalization in `bonsai-chat`; bit-exact (`f32::to_bits()` / exact integer box average); physical X1 throughput and model qualification pending |

The explicit `Pq2LutExecutor` connects bounded LUT preparation to matvec and graph
execution; it is not automatically selected. Cross-token Vec-LUT remains a
separate consumer. Existing packed token tiles reuse decoded weight blocks,
which is different from activation-LUT execution. The
[lookup contract](inference-algorithms.md#packed-lookup-kernels) distinguishes them.

An integrated exact LUT path must share bounded activation preparation across
eligible output rows and token tiles while preserving Q8_K/Q8_0 quantizers,
128-weight scales, block/lane accumulation order and all intermediate bounds.
Generic PQ2 must retain its +2 symbol or take the checked generic fallback;
Swift's ternary census does not narrow the public tensor contract. Include
table construction, cache traffic, layouts/repacking, overlapping retained
storage and dispatch in comparisons with qualified SDOT/I8MM and baseline
NEON. Smaller integer work or a faster isolated lookup does not establish a
complete-request improvement. PLAN retains the bounded candidate comparisons
and release/qualification gates; this review enables no new kernel default.

PQ2 code 3 means **+2**, despite the exporter's narrower ternary-only contract. PTQ1 digits are
interleaved: bytes 0–15 hold five digits at stride 16, bytes 16–23 hold five at stride 8, and bytes
24–25 hold four at stride 2. Q4_0 stores 16 low nibbles before 16 high nibbles. Canonicality and
byte order remain exact.

The [integer-bound derivation](research-register.md#t3-exact-low-bit-dots-need-bounds-at-every-intermediate)
covers arbitrary i8 activations, including -128: a 128-element PQ2 dot fits i16
(`[-32768, 32512]`), but its uncorrected unsigned-code dot does not (`[-49152, 48768]`).
At 32 elements the ternary/PQ2 absolute bounds are 4,096/8,192. Bound every intermediate and
correction before narrowing; Rust overflow flags do not check wrapping SIMD. Apply each block's
scale before accumulating later blocks. Malformed scales/noncanonical PTQ1 bytes reject even at
zero scale.

The pinned Prism PQ2 decode source accumulates signed product pairs in two
independent i16 vectors, then widens before the horizontal i32 reduction. Products
are in `[-256, 254]`, pairs in `[-512, 508]`, each accumulator lane in
`[-2048, 2032]`, and their combined lane in `[-4096, 4064]`. These bounds cover
arbitrary PQ2 fourth symbols and i8 activations, independent of the Swift census.
No floating operation, quantizer, PTQ1 native lane reduction or dispatch eligibility
changes. Fewer source-level widening operations require Release code-generation
inspection and matched request measurements before a performance claim.

The explicit tiled-prefill runtime profile selects baseline NEON integer reductions
over one decoded PQ2/PTQ1 block shared across the tile's tokens. It preserves odd
PQ2 groups, PTQ1's four native integer lanes, ordered scales/FMAs, explicit scalar
selection and unsupported-target fallback. The graph passes its requested backend
into the tile; decoded vectors remain bounded stack storage, and preparation does
not allocate unused PQ2 digit-plane activations. The pinned source also
shares the graph's existing private row-worker pool across disjoint output slices,
without transposition or a second pool. The original non-Sync cancellation callback
stays on the caller; workers observe cancellation between rows and join before
failed output is cleared. Its extra 16 KiB reservation is charged separately from
existing worker stacks. Compare complete prompt cost with the ordinary
NEON/four-worker control before choosing this path.
Model and performance qualification remain pending; source controls do not
establish measured benefit.

The CPU implementation also covers direct BF16 weight consumption for Bonsai's recurrent alpha/beta
projections. Tensor geometry is checked before row access, each weight remains
finite-checked, and BF16 activations, rounded F32 products and the original F64
sum/final F32 rounding are unchanged. No decoded row is materialized. Across
48 recurrent layers' two 5,120-by-48 matrices this avoids a nominal 90 MiB of
F32 scratch writes and matching rereads per token; compiler behavior and actual
traffic/latency remain unmeasured. Eligible NEON builds use direct eight/four-row
BF16 helpers through the existing row-worker pool;
the unsupported-build path retains direct scalar row consumption. This does
not require a decoded F32 row or change the conservative memory admission.

Q8_K chooses the first signed value with strictly greater absolute magnitude, uses `-127 / maximum`,
generic ties-to-even rounding and an f32 scale. Pinned Bonsai instead retains
the native fused magic-add Q8_K rounding; independent half-boundary captures
distinguish the two in the [packed control](../tools/hexagon/packed-projection.md).
Q8_0 uses an absolute maximum, ties-away rounding and an
FP16-rounded stored scale, while quantizing with the original inverse scale. Opposite-sign ties,
signed zero, finite extremes and nonfinite rejection are part of the contract. Equal decoded
PQ2/PTQ1 weights can produce different matvec outputs; see the [packing
assessment](swift-memory.md).

## Signed constant floor division

[Ben Joffe's algorithm](https://www.benjoffe.com/fast-floordiv) is conditional on
an identified signed constant-divisor hotspot with floor-rounding semantics.
No eligible production caller is identified. Unsigned indexing, power-of-two
extents, floating scales and runtime-stride division do not supply that consumer.

For a proven sign-selected multiplier/shift pair, the formula is
`(i128(x) * (M + (x >> 63))) >> S`. Some divisors require bounded adjustment;
the formula is not universal. Preserve the full admitted range, reject zero and
`i64::MIN / -1`, and prepare invariant parameters outside hot loops. Rust `/`
truncates toward zero; `div_euclid` is not a general negative-divisor floor oracle.

A selected implementation needs a pinned licensed reference, independent widened
quotient/remainder checks across signs/extrema/multiples/neighbors, ARM64 codegen
review and complete-request benefit including setup/dispatch. Keep this work
within the chosen kernel's [backlog](../PLAN.md#cpu-kernels).

## Numerical and resource acceptance

Before choosing further CPU integration, cap a screened workload at four NEON
layouts across at most three shapes and two exact LUT candidates. Admit further
candidate work after baseline bottleneck attribution and require per-kernel
numerical, tail and resource acceptance. The landed `#22`, `#26` and `#28`
controls retain their owning compiled CI and X1/X2 device gates.

Optimized-Rust/scalar and Rust/Prism comparisons have separate purposes; an existing
scalar/reference tolerance does not authorize additional SIMD drift.

| Scope | Acceptance |
| --- | --- |
| Symbols, scales, activations, integer sums | Exact bytes/bits/integers, including ties and signs |
| Order-preserving packed dots, elementwise work, butterflies | Bitwise finite f32 parity, signed zero and matching failures; preserve grouping and avoid unintended FMA |
| Reassociated reductions/FMA | Predeclared absolute/relative bounds, error distribution and logits/state/token checks |
| Full graph | Fixed IDs/positions/context/cache/adapter/decoding; layer/logit, KV/GDN, greedy tie, long-prefix, restoration and cancellation checks |

Full attention retains FP16 Q/K/V and normalized-probability conversions. GDN retains
decay/delta/state-update/output order. Fusion cannot move reads across state mutation. Scalar
transcendental functions are the control; vector versions have explicit NaN/infinity/subnormal/mask
and accuracy contracts. Negative-infinity masking and all-masked-row rejection remain required.
[Algebraic float operators][algebraic] and fast-math have distinct numerical contracts.

Exact fixtures include packed codes/offsets, lane extrema, immutable C++ bytes, unaligned blocks,
scale/quantization edges, awkward rows, malformed extents, format changes and error/rollback
recovery. Incomplete packed blocks are invalid. Negative optional-capability cases are simulated;
real optional ISA execution requires eligible hardware. See [kernel fixtures][kernel-tests] and
[SIMD fixtures][simd-tests].

A performance receipt binds artifacts, workload, context, threads, power/cache state, adapter,
tolerances, primary metric, useful-benefit threshold and allowed regressions. It distinguishes
row/tile dispatch, hot-cache/streaming weights, quantization/unpack/dot/transforms/scheduling, cold
load/repack, prefill/first-token/ decode/task cost, scratch/residency/allocations and overlapping
source/destination storage. Compiler/LLVM/options, actual backend/fallback and native CPU/OS
identity are part of its scope. A microkernel result does not qualify a whole-model replacement or
another X1/X2 device. Selected-family whole-request CPU evidence may support shared source
promotion under [the applicability review](#cross-generation-cpu-promotion); measured performance
claims remain device-specific. Standard LoRA TPS/quality remains independent.

Record a promotion or hold decision from a matched complete-request pair. Update
README measurements after a freshly declared, source-bound capture with aggregate
and per-arm power and cleanup observations.

Local builds, disassembly and focused correctness checks are permitted. Full suites and every
benchmark run only in CI under the [validation policy](validation.md). Hosted ARM64 supplies
correctness infrastructure; target-device CI supplies performance/thermal/energy evidence. Four
threads and total core count are control settings, not universal optima; phase placement and
mixed-device contention are part of a profile's declared scope.

## X2 CPU thread screen

This historical protocol records the original publisher screen on native
Windows ARM64 X2 Elite Extreme. Its executable capture and workflow examples
refer to the producing revision. Current native Bonsai CPU acceptance follows
the [current-source comparison contract](#current-source-comparison-admission).
The model-free planner is still available. Native ISA semantics live in
[capability contracts](hardware-capabilities.md).

The retired manual `x2-cpu-evaluation.yml` workflow prepared exact maintenance
tools on hosted ARM64 CI. Its default `run_device: false` performed no owner-device
execution. The optional device job required settled `main`, an ephemeral native
ARM64 owner runner with the single-run label `x2-cpu-<run_id>` and the shared
model-capture concurrency group. Performance execution remains
[CI-only](validation.md).

### Controls and cost

The Rust maintenance planner selects only `6/6` decode/prefill threads against the unchanged
`4/4` control. These are thread counts without affinity pinning; Windows chooses placement.
For X1 evaluation (`12..=256` logical processors), `tools/bonsai/src/cpu_evaluation.rs`
also defines `"runner-x1-cpu-evaluation-plan"` with `d8-p12` matching the
`SnapdragonFamily::default_thread_budget` `(8, 12)` X1 policy in `bonsai-cpu-policy`
(source-level planning only; physical X1 hardware qualification remains open).
One fixed short synthetic creative-writing prompt runs in two reversed pairs: at most four fresh processes, a 16-token cap and a 45-second process deadline. OS file cache is not flushed. Other thread budgets and long prompts remain in PLAN.

All bootstrap, setup, verification, preflight, model loading, comparison and
retention share one original five-minute allowance. Hosted tool compilation is
outside that device job; the owner supplies the exact checked native helper,
its schema-3 receipt and both bound companion helpers before starting the
pre-bootstrap declaration. The device's same-run intake must match that helper
identity and never compiles a replacement.

Before registering the run-specific ephemeral runner, use that checked helper:

```powershell
$env:BONSAI_TOOLS_PATH = '<absolute same-run checked bonsai-tools.exe>'
$env:BONSAI_X2_OWNER_START_RECEIPT = Join-Path $env:TEMP ('x2-owner-' + $runId + '.json')
& $env:BONSAI_TOOLS_PATH cpu-evaluation --json (@{
    operation = 'ci-owner-start'; outputPath = $env:BONSAI_X2_OWNER_START_RECEIPT
    runId = $runId; runnerRevision = $runnerRevision
} | ConvertTo-Json -Compress)
```

Carry both variables into owner-managed bootstrap. Rust admits that receipt
before checkout, checks its original monotonic/UTC anchors, and retains AC,
battery saver and available charge observations before setup and after owned
work, plus each sample's existing independent observations and final post-upload
power. Missing/mismatched power blocks eligibility; later observations never fill
an earlier unknown. Equal endpoints do not establish continuous stability.

Native `ci-capture` owns the credential-free worker Job and original deadline.
It reserves **70 seconds** for the upload's one-minute workflow bound and final
power, closing work by original second 230 within the unchanged 300-second cap.
The worker's separate maximum remains 240 seconds; setup consumes the original
clock and can leave less. Rust retains its twenty-second cleanup/report reserve
and refuses the entire fixed screen when the four sample deadlines and teardown
cannot fit. This conservative retention reserve can make the selected screen
infeasible: retain the no-go, never reduce the matrix, retry or create a new clock.
The owning CI's post-upload native check remains a separate acceptance gate.

The completion batch's opt-in `totalTimeoutSeconds` (1..240) charges artifact/runtime hashing and
all samples to one monotonic clock. Hash verification checks that clock at the existing one-second
caller checkpoints. Before each launch, native supervision requires room for the full per-sample
deadline, the ten-second owned teardown and one watchdog interval. Exhaustion retains failure and
partial sample receipts; it neither resumes the matrix nor produces a completed comparison.
The outer process watchdog also bounds synchronous setup and reporting. If startup, verification
or even one sample cannot fit, leave the gate pending; never weaken policy or extend the job.

The screen fixes the pinned original PQ2 model, runtime, adapter at scale 1.3, publisher sampler,
seed 42, 8,192-token context, FP16 KV, 128/64 prompt batches, CPU-only placement, no repacking and
zero polling. The legacy completion executable uses its own template defaults; these differ from the
chat server's explicit thinking policy. This is a CPU thread screen, not chat qualification.

Artifacts must already exist; the batch supervisor verifies and holds exact model, adapter and
runtime files. Every sample retains 15.5 GiB admission, an 11.5 GiB Job commit ceiling, 4 GiB
physical reserve, one-process/caller ownership and bounded logs. The screen downloads no models
and promotes no runtime/default.

Before verifying model bytes or starting thread trials, execution runs the exact verified completion
executable with only `--version` under the ordinary headless worker policy. This model-free
preflight retains a separate `worker-preflight/` receipt and bounded logs, with a 512 MiB Job and
ten-second deadline. Failure stops the screen and leaves `ModelTrialsRequested: false` in its
report. The shared supervisor's `ModelProcessStarted` field means an executable was started; the
preflight's explicit `ModelLoaded: false` distinguishes it from model trials. `observed-plan` remains
nonexecuting. The relaxed inspection launch cannot satisfy this worker check.

### Inspecting the plan

From native ARM64 PowerShell 7.6+, use an existing checked maintenance executable and an absolute
data directory outside Git:

```powershell
$processors = @(Get-CimInstance Win32_Processor -Property Name, NumberOfLogicalProcessors -OperationTimeoutSec 10 |
    ForEach-Object { @{ name = $_.Name; logicalProcessors = [int]$_.NumberOfLogicalProcessors } })
$request = Join-Path $env:TEMP 'x2-plan-request.json'
@{ operation = 'observed-plan'; dataDirectory = $data; cimProcessors = $processors } |
    ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $request -Encoding utf8NoBOM
& $tool cpu-evaluation --request $request
& $tool doctor --json '{"nativeGraphics":true}'
```

Plan inspection probes hardware and reads compiled policy without loading a model. It accepts
observed X1 Elite and X2 Elite Extreme names. The CIM and native CPU-set counts must agree, as
must the CIM processor name and bounded native registry name. Missing native processor, kernel
or feature identity rejects planning. The plan retains `HostIdentity` separately from live power
and CPU availability. ISA eligibility still requires its own capability check. Unknown topology or
a foreign device rejects the screen. The executable `capture` operation requires an observed X2
Elite Extreme plan before creating evidence or verifying runtime and model artifacts.

Native `doctor` exposes the same `host-cpu` output as `NativeCpuObservations`. [Native CPU observations](hardware-capabilities.md#native-cpu-observations)
defines group-relative topology, transient availability and the separate compatibility-digest scope.
CPU-set IDs/classes are not persistent affinity settings.

### Reading evidence

The workflow retains plans, CIM/native processor/kernel/feature/topology observations, ISA,
effective arguments, response hashes, raw synthetic captures and per-sample supervision.
Prompt/decode timings and process wall time remain separate. `WallMilliseconds` includes load,
but excludes prior artifact verification and CPU/power observations before creation/after owned
teardown. Fresh processes retain OS file cache; they are not cold-storage trials.

| Memory observation | Meaning and limitation |
| --- | --- |
| `ProcessMemory` | Existing nominal one-second supervisor queries plus final exit when available; successful count retained, including failed/over-ceiling samples; missing data is null with zero samples |
| `SampledPeakPrivateBytes`, `SampledPeakWorkingSetBytes` | Maxima of current process counters; brief allocations may escape sampling |
| `LifetimePeakWorkingSetBytes` | Windows lifetime resident peak, including mapped pages |
| Job commit / system available RAM | Job commit omits mapped residency; one-second physical observations can miss brief pressure |

Private commit, working set, Job commit and available RAM overlap: never add them. These
aggregates identify neither phase allocations/lifetimes, complete model storage nor energy.

For a separate main-only CI attribution capture, select the X2 workflow's
`observe_output_progress` dispatch input, or set `observeOutputProgress: true` in
the native `cpu-evaluation` capture request in its owning CI lane. The default remains off.
Supervision's optional `observeOutputProgress: true` requires a finite stdout cap and reuses the existing
file-length checks; it reads no payload and creates no extra polling loop.
`ProcessMemory.OutputProgress` partitions current-counter samples before the first
observed nonempty stdout, after that observation while the root has not been observed
exited, and after root exit. It retains the last observed empty-file time, first
nonempty-file time and whether that first observation happened after exit. Missing
boundaries and unsampled stage peaks remain null, with zero stage samples.

These are file/exit observations: prompt echoes, progress, buffering, final markers and
an exit racing a running observation prevent startup/prefill/decode or first-token
claims. The final exit observation belongs only to the exit bucket. The OS lifetime
working-set peak remains process-wide; stage maxima cannot be summed. Instrumented
captures set `InstrumentedAttribution: true` and suppress every timing ratio even when
conditions and token counts match. Actual-model coverage, phase instrumentation inside
the runtime and complete allocation/lifetime attribution remain pending.

Timing ratios require **both** gates below; invalid conditions preserve raw samples and
independent token-count comparability:

| Gate | Required comparison |
| --- | --- |
| Batch `ExecutionConditions` | Known unchanged native topology, AC, battery saver, active scheme/effective mode and CPU/kernel/full-feature identity at initial/final boundaries |
| `PairExecutionConditions` | Both samples' `CpuConditions.Before`/`After`/`Comparison` plus the transition between them, captured by optional `observeCpuConditions` outside process wall time without model polling |

The pair gate catches mode changes that reverse before batch end. Missing/malformed observations
or legacy receipts without `host_identity` remain raw-only. CIM/registry agreement proves neither
physical SKU nor optional-kernel parity. Power notifications are sequential with a one-second
initial wait. Charge percentage/transient parking/allocation do not gate comparison; equal
boundaries cannot exclude within-sample changes or same-scheme edits. Conditions measure no energy.

All repository device workflows, including TTS/sandbox trials, share one non-cancelling physical-
runner concurrency group; unrelated applications may still contend. Emit candidate/control
ratios only when both reach 16 tokens with matching prompt/decode counts. Natural early
completion stays visible without a fixed-length ratio; response equality is separate from quality.
Two short pairs give an initial smoke, not significance or sustained qualification.
Retain losses/failures; advance only phases with a measured benefit exceeding
the predeclared screening threshold. Their follow-up needs complete-task quality
and the [measured responsiveness and thermal verdicts](validation.md#mechanical-and-agent-decidable-gates).
The screen supplies no energy verdict, accelerator enablement or new default.

#### Headless startup prerequisite

Model trials require the exact verified publisher completion binary to pass the
bounded worker preflight under unchanged containment. Inspection-only help or
version success cannot substitute for that launch. Diagnose a startup failure
before timing models; never weaken Win32k denial to make it run. The
[UCRT argv source candidate](runtime-candidates/README.md#headless-ucrt-argv-candidate)
has a separate source, build and device-qualification contract and does not
automatically replace the installed publisher runtime.

### Device evidence separation

The speech companions select ARM64 kernels using runtime CPU feature checks.
Bind each speech device observation to its own CPU, operating system and exact
binary. Moving the same binary from X1 to X2 still requires separate qualification
of the selected kernels, resource use and ordinary speech behavior.

LoRA and PTQ1 captures retain the observed processor name and distinguish the target families
`Snapdragon X Elite` and `Snapdragon X2 Elite Extreme`. X2 receipts require a matching processor
observation; relabeling X1 evidence rejects. Device-dependent runtime promotion gates
cannot combine different families. The [shared CPU promotion rule](#cross-generation-cpu-promotion)
reuses a reviewed deployment decision, without relabeling or mixing those records.
Identity observations alone do not qualify an X2 profile.

## Parallel packed-cache prompt attention

The pinned Prism source parallelizes token attention in the existing explicit
tiled-prefill path for K4/V4, fitted-value K4/V4 and K4/V3 caches. Each token uses
its own causal history and one bounded score row; immutable packed history is
shared across row workers without expanding the cache. Serial head order, codec,
softmax, reduction and current-token arithmetic remain unchanged. Provisional
outputs clear on failure, and request checkpoints retain complete-state rollback.

Tiled scratch now charges `tile_tokens * context_tokens * 4` score bytes in
addition to ordinary graph/worker/checkpoint charges. The runtime includes this
path; ordinary Runner launch policy still does not select prompt tiles.
Source controls compare serial and tiled
causal results across page boundaries, raw packed rows, cancellation and late
failure. Owning hosted analysis, production linking, complete-model parity,
ARM64 code generation/resources and matched X2 complete-request benefit remain
pending; source parallelism supplies no measured acceleration verdict.

## Speech kernel, mapping, and K-quant source controls (pending model/device qualification)

- **Audited `bonsai-windows-process` primitives**: `bonsai-windows-process` isolates
  checked ARM64 `SDOT` (`vdotq_s32`) and `I8MM` (`smmla`) matrix/dot kernels
  (`Q8_0 × Q8_0`, `Q4_K × Q8_K`, 8-row `Q4_K` repacking, `Q6_K × Q8_K`), NEON `FCVTN`/`FCVTL`
  binary16 KV narrowing/widening, a spin-then-park `AtomicUsize` `RowWorkerPool`
  (caller as worker 0), and read-only `MappedFile` (`CreateFileMappingW` + `MapViewOfFile` +
  `PrefetchVirtualMemory`), allowing `bonsai-speech-tts` and `bonsai-speech-asr` crate roots
  to keep `#![forbid(unsafe_code)]`.
- **Speech arithmetic identities and graph lifts.** The TTS graph includes
  zero-copy mmap weight slices, packed `codec_embd`,
  lazy Mimi encoder, `gate+up`/QKV fusion, batched Talker prefill, `u16` F16 KV, vectorized
  `SnakeBeta`, `col2im_1d` `CausalTransConv1d`, tail-12 priming, dyadic `1 -> 2 -> 4 -> 8`
  streaming ramp, warm cancel, and a 1024-pt real FFT speaker encoder. The ASR graph
  includes mapped model intake, `Q4_K`/`Q6_K` + `Q8_0` kernels, QKV fusion,
  `u16` F16 KV, `f32x4` minimax `erf`-GELU,
  radix-2/5 400-pt FFT, `cu_seqlens` windowed encoder, 8s incremental `LiveCapture` prefill,
  short-clip language hints, and repetition trimming. Bind each capture to its
  producing revision's arithmetic identity.
  [TTS observation identity](../src/speech-tts/src/observation.rs) ·
  [ASR graph identity](../src/speech-asr/rust-engine.json)
- **Prism direct 8-lane `kquants::dot`**: `prism-inference/src/kernels/kquants.rs` evaluates
  8-lane `i32` block dots directly from packed `Q2_K`–`Q6_K` bytes without temporary block
  unpacking, preserving bit-exact binary32 parity with `unpack()` across all five K-quant kinds.
- **Pending qualification gates**: These land source implementations and unit parity controls
  only; owning hosted CI and actual-model `fp64`/teacher-forced/WER/independent
  listening-rubric and X1/X2 device qualification remain open in
  [PLAN.md](../PLAN.md#complete-c-retirement).

[fearless]: https://docs.rs/fearless_simd/1.1.0/fearless_simd/
[target-feature]: https://doc.rust-lang.org/reference/attributes/codegen.html#the-target_feature-attribute
[detection]: https://doc.rust-lang.org/std/arch/macro.is_aarch64_feature_detected.html
[windows-features]: https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-isprocessorfeaturepresent
[algebraic]: https://doc.rust-lang.org/std/primitive.f32.html#algebraic-operators
[kernels]: https://github.com/symbiogenesis/prism-inference/blob/main/src/kernels.rs
[graph]: https://github.com/symbiogenesis/prism-inference/blob/main/src/graph.rs
[ternary]: https://github.com/symbiogenesis/prism-inference/blob/main/tools/ternary/src/lib.rs
[kernel-tests]: https://github.com/symbiogenesis/prism-inference/blob/main/tests/kernels.rs
[simd-tests]: https://github.com/symbiogenesis/prism-inference/blob/main/tests/simd.rs
[x1-brief]: https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/Product-Brief-Snapdragon-X-Elite.pdf
[x2-brief]: https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/Snapdragon-X2-Elite-Product-Brief.pdf
