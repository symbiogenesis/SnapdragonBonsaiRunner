# Application and inference research register

This register holds reusable proof obligations and optional application,
inference and validation sources for Bonsai 2.5 and the earlier Swift work.
Topic contracts define supported behavior. [PLAN.md](../PLAN.md) owns
outstanding work. A paper, report or source example supplies a design reference
and has its own evidence limits.
Derivations below are reviewable arguments, not machine-checked proofs.

## Existing evidence and project scope

The [runtime contract](native-rust-engine.md) and [inference defaults](inference-defaults.md)
define Bonsai's Windows ARM64 scope. Locks/metadata take precedence over similarly
named paper models. Prism owns language-model kernels; Runner owns speech,
provisioning, admission, orchestration and [native presentation](ui-architecture.md).

Hardware research targets Snapdragon X Elite and Snapdragon X2 Elite Extreme.
Other-device sources belong here only for transferable algorithms, numerical
constraints or system-design principles; their hardware backends, training rigs
and device-specific optimization work are outside this project's backlog.

Evidence labels: **theorem** = published result under stated assumptions;
**derivation** = local algebra/counting; **paper** = authors' algorithm/evaluation;
**implementation** = inspectable source needing revision/license/conformance
review; **report** = author/maintainer account. Trace discussion leads to originals.

Repository links below identify review sources, not installed dependencies or
approved imports. Before reuse, pin an immutable revision, verify the selected
files' licenses/notices and review native Windows ARM64, numerical and ownership
boundaries. License labels describe the surveyed declaration and need verification
at adoption. Algorithm, product-design and regression references do not require
adopting their runtime, frontend, build tools or complete architecture.
Python implementations remain source references only. Project experiments,
fitting, reproduction and validation must use Rust or PowerShell under the
[language policy](../AGENTS.md#tooling-languages), including any build helpers.

## Experiment scope and budgets

Predeclare candidate count, shapes, prompts/tokens, memory and complete workload
estimate under [validation](validation.md) and [owner-device budget/power policy](../AGENTS.md#owner-device-execution-budgets).
Use available native X/X2 hardware, compatible published artifacts and source-bound
prebuilt tools. WSL/emulation, unavailable kernels, full retraining and architecture
changes are outside this laptop lane.

## Priorities for this model and hardware

These are applicability judgments, not measured rankings. Check the pinned Prism
implementation before proposing existing work again; PLAN owns execution order.

| Priority | Candidate | Decisive question |
| --- | --- | --- |
| 1 | Exact packed decode: BitNet/T-MAC tables, NEON layouts | Can unpack/dot savings retain quantizers, scales, integer bounds and floating reduction order without expansion? |
| 2 | Vec-LUT/cache-tiled batched projections | Does weight reuse across prompt tokens repay LUT construction, packing and scratch? Sequential blocks alone do not reuse tiles. |
| 3 | Faithful chunkwise GDN | Can matrix prompt work preserve grouped/sign transforms within declared long-prefix/restore tolerances? |
| 4 | Immutable KV pages/sparse recurrent checkpoints | Which allocation dominates: KV, recurrent snapshots, transaction scratch or mappings? |
| 5 | Grouped-head KV reuse/bounded attention scratch | Preserve FP16 probability rounding, or declare a distinct numerical/state identity. |
| 6 | Suffix/prompt-lookup speculation | Does creative-prose acceptance pay for block verification and recurrent recovery without second-model weights? |
| 7 | Fusion, persistent workers, prepared plans | Does complete-request profiling justify more scheduling complexity? |
| 8 | Adreno/Hexagon phase placement | Include signed Windows access, packed support, mappings, state handoff, duplicate weights and sustained power. |
| Conditional learned-proposal lane | Compatible published trained drafters | An unchanged target with correct conditional verification can preserve its distribution; artifacts, feature interfaces, memory and complete-cycle benefit still need review. |
| Separate approximation lane | KV quantization, approximate attention/GDN, pruning | Compare changed target precision/computation/artifacts as distinct profiles. |

Implementation availability must be checked against the selected source before
proposing an experiment. Generic LUT/verifier APIs, configured draft interfaces
and token batching do not establish production consumers, compatible trained
artifacts or true multi-token matrix execution. Source work counts do not
establish complete-request benefit. Bit-identical storage, identical float
execution, distribution-preserving sampling and similar task scores are distinct claims.

## Mathematical results and proof obligations

### T1. Packing limits and the difference between sparse and small

**Derivation:** an independent 128-symbol ternary block has `3^128` strings, so an
injective fixed-length encoding needs `ceil(log2(3^128)) = 203` bits, or 26 bytes.
PTQ1's 26 code bytes plus unchanged two-byte scale reach that independent,
byte-aligned bound. Correlated/variable-length/cross-block coding remains possible
but must pay for indexes, padding, decoding and random access.
[Swift's 32.76154% zeros](swift-memory.md#packing-decision) miss BITCOS's
37.5% ideal break-even. Zeros do not skip dense-loop work; sparsity must repay
indexes and irregular execution.

### T2. Traffic, arithmetic and the whole-request ceiling

[Roofline](https://escholarship.org/uc/item/5tz795vq) (Williams/Waterman/Patterson, 2009)
models `P <= min(P_peak, B*F/Q)`, hence `t >= max(F/P_peak, Q/B)` for work `F` and
traffic `Q` at a chosen memory boundary. If each decode step streams `W` weight
bytes there, `tokens/s <= B_effective/W`. This does not prove achieved peak or
advertised-bandwidth saturation; cache/batching/speculation change traffic, and
GGUF length does not measure bytes/token. Prefill can amortize tiles across tokens.

For fraction `f` sped up by `s`, [Amdahl's relation](https://doi.org/10.1145/1465482.1465560)
is `speedup = 1/((1-f)+f/s)` if other work is unchanged. A 42x drafting microbenchmark
cannot imply 42x inference. Overlap retains the slowest stage's service-time limit;
bounded queues trade latency against memory rather than create compute.

### T3. Exact low-bit dots need bounds at every intermediate

**Derivation:** signed i8 `q_i` (including `-128`) and ternary `w_i` give
`abs(sum(w_i*q_i)) <= 128*n`; at `n=128`, 16,384 fits i16. Generic PQ2 also permits
`+2`: conservative absolute bound 32,768, tight final range `[-32768,32512]`, still
i16. That does not certify LUT construction, partial sums or bias corrections.
For codes `0..3`, `sum((code_i-1)*q_i) = sum(code_i*q_i)-sum(q_i)`, but the
uncorrected 128-term dot spans `[-49152,48768]` and needs wider storage.
Preserve grouping/scale order; checked scalar Rust does not check wrapping SIMD.
[Bitnet.cpp](https://arxiv.org/abs/2502.11880) distinguishes exact INT16 and approximate
INT8 tables; [T-MAC](https://arxiv.org/abs/2407.00088) also quantizes tables and may
approximate aggregation. LUTs are not automatically exact Q8_K/Q8_0 replacements.
Following [arXiv:2609.37693v1](https://arxiv.org/abs/2609.37693v1)'s exactness-cap decomposition (`kappa_acc`, `R |> C` vs `C |> R`, and build-time table certification), Prism encodes these asymmetric operand intervals in `bonsai-ternary::ExactDotBounds` and certifies constructed LUTs directly via `Tl1BlockLut::certify_bounds`.

### T4. Attention I/O optimality has a computation model

[Saha/Ye, ICML 2024](https://proceedings.mlr.press/v235/saha24a.html) prove
FlashAttention I/O-optimal up to constants for fast memory `M >= d^2` in their
model, with separate small-memory results: no universal latency optimum or
unconditional exact subquadratic attention follows. The October 2026 `3SUM`/`APSP`
and `ETH` refutations do not relax Saha–Ye's unconditional I/O lower bound; see
[open math conjectures](open-math-conjectures.md#matrix-multiplication-rectangular-prefill-and-output-sparse-attention).
[FlashAttention](https://arxiv.org/abs/2205.14135) merges tiled online-softmax
statistics `(m_a,l_a,o_a)`/`(m_b,l_b,o_b)` by rescaling sums to `m=max(m_a,m_b)`.
That real-arithmetic identity does not reproduce Prism's globally normalized
probabilities rounded to FP16 **before V**. Preserve that boundary or declare
separate tolerances and state identity.

### T5. Chunking recurrence and recovering rejected tokens

[Gated Delta Networks](https://arxiv.org/abs/2412.06464v3) derives triangular/WY
chunking. In column-vector convention,
`S_t = alpha_t*S_(t-1)*(I-beta_t*k_t*k_t^T) + beta_t*v_t*k_t^T`.
Real-arithmetic equivalence permits parallel prompt work; reordered floats still
need logits/state and long-continuation checks.

**Derived rollback limit:** transition eigenvalues `alpha_t` and
`alpha_t*(1-beta_t*||k_t||^2)` can be zero/near-zero, making the transition
singular or inversion unstable; convolution overwrites history too. Retain snapshots or saved factors
with forward reconstruction and atomic commit. For strictly triangular size-`c`
`L`, `L^c=0` and `(I-L)^(-1)=I+L+...+L^(c-1)` exactly, but short-truncation error
depends on powers/norms of `L`, not spectral radius zero alone. This constrains
[multiplication-only approximations](inference-algorithms.md#chunkwise-gated-deltanet-prefill);
[T15](#t15-sharp-non-normal-gdn-polynomial-truncation-bounds-via-crouzeix)
supplies a computable numerical-range error certificate for those truncations.

### T6. Exact speculative sampling preserves a distribution

[Leviathan/Kalman/Matias, ICML 2023](https://proceedings.mlr.press/v202/leviathan23a.html):
for normalized target `p`, proposal `q`, propose `x~q`, accept with
`min(1,p(x)/q(x))`, otherwise sample normalized `(p-q)_+`. Accepted mass `min(p,q)`
plus rejected correction recovers `p`. Apply conditionally at each accepted prefix
with the actual temperature/top-k/top-p/repetition policy. Distributional equality
does not imply seed/draw-order identity; greedy agreement is narrower.
Recurrent/convolution state must match the accepted prefix, not just a KV watermark.
Under independent constant acceptance `a`, `k` proposals plus a target token give
expected progress `1+a+...+a^k`; charge drafting/verification/recovery. Creative
prose acceptance can differ sharply from repeated code/text.

### T7. State size, lifetimes and prefix identity

**Derived payload** from [metadata](../config/swift.metadata.json):
`16*8192*4*(256 K+256 V)*2 = 536,870,912 bytes = 512 MiB` full-attention KV at 8K.
Only the 16 full-attention layers count here; the 48 recurrent layers separately
retain [149.625 MiB FP32 matrix/convolution state](native-rust-engine.md).
Capacity, alignment, snapshots, scratch and allocator metadata are extra.
Physical accounting counts unique pages and independent recurrent snapshots,
including transient restore/rollback. Admission conservatively charges every
referenced sealed page per snapshot without relying on sharing; this survey
changes neither budget nor policy.

For deterministic execution, exact tokens/reset state/positions plus model, adapter,
transforms, precision and execution contract determine exact prefix state. A recurrent checkpoint cannot
stand for a shorter position; immutable sharing saves copies only with independent
mutable tails. Simultaneously live buffers bound storage; reuse waits for the
last use, including asynchronous device work. [Memory Allocation for Constant-Bounded Programs](https://arxiv.org/abs/2608.14471v1)
(2026-08-14 preprint) allows defragmentation/control-flow transformations beyond
a fixed arena. Existing [scratch reuse](inference-algorithms.md#scratch-lifetimes)
saves 152 KiB nominal payload, not a proved process peak.

### T8. Floating-point and approximation claims

[Goldberg](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html) explains
reassociation, FMA, rounding and underflow differences. Integer dots, decoded
weights, logit tolerances, sampled-token identity and task quality are distinct
guarantees; none implies all others. Lossy KV compression changes attention; recurrent
quantization can accumulate prefix-wide error. Instantiate metric, Q/K norms,
randomness/failure probability, dimension and horizon before using a bound:
head/vector error does not certify creative-answer quality.

### T9. Per-call certificates need a run-wide failure budget

**Derivation:** conditional per-call failure bounds `delta_i` imply
`P(any failed certificate) <= sum(delta_i)` by the union bound. For at most `K`
calls, `delta_i <= delta_total/K` suffices without independence, but guarantees
must survive adaptive queries. Reused randomness can violate assumptions;
[perturbed retrieval](https://arxiv.org/abs/2610.24991v1) uses fresh perturbations
per decoding call. An output certificate still certifies neither token nor answer.

### T10. Recurrent quantization error depends on the trajectory

**Derivation:** for the same affine transitions `A_t`, state difference obeys
`E_t=E_(t-1)*A_t+R_t`, where `R_t` is local update error. Submultiplicativity gives
`norm(E_T) <= norm(E_0)*product(norm(A_j)) + sum_i(norm(R_i)*product_(j>i)(norm(A_j)))`.
This conditional bound does not establish uniform stability when perturbed hidden
states change future gates. Small one-step MSE misses coherent persistent error.
[Low-rank bypass/directional rounding](https://arxiv.org/abs/2610.15709v1) and
[decay-aware precision](https://arxiv.org/abs/2608.27513v2) address it experimentally,
without proving exact FP32 continuation.
[Lost in Rounding](https://arxiv.org/abs/2611.12127) (**paper**, Nov 2026) reinforces this for hybrid Gated DeltaNet / Mamba-2 reasoning models: standard Round-to-Nearest (RTN) `bf16` recurrent-state rounding introduces directional bias that lengthens chains of thought (`1.07x`–`1.27x`) and increases token-cap truncations, whereas same-width Stochastic Rounding (SR) recovers near-FP32 accuracy and conciseness without proving bit-exact FP32 continuation.
Information-theoretically, [T16](#t16-recurrent-state-capacity-dimension-reduction-paging-and-lp-and-packing-limits) (`OpenAI 140`'s `A d^2` streaming regression floor) independently bounds compressing GDN's `O(d^2)` matrix state below `Theta(d^2)` bits.

### T11. Quantization search theorems optimize a stated objective

[CoS-VQ](https://arxiv.org/abs/2610.37336v1) proves surrogate-search properties over
finite candidate pools, not a global quantized-model optimum.
[YAQA](https://arxiv.org/abs/2505.22988v3) bounds second-order error under Hessian,
rounding and incoherence assumptions, not unconditional nonlinear KL/answer error.
[FastKron](https://arxiv.org/abs/2608.06291v2) proves core rounding equivalence and
reduced depth/work in its arithmetic model, excluding other offline preparation
and token generation. Retain objective, feasible set and included work for every
"optimal" or "equivalent" claim.

### T12. A logit-error bound preserves greedy choice only with a margin

**Derivation:** absolute per-logit error `epsilon` can shrink the top-two gap
`Delta` by `2*epsilon`, so `Delta > 2*epsilon` retains a unique greedy winner.
Arbitrarily small errors can swap near ties. Maximum-logit difference alone does
not prove token identity; greedy ranks do not prove equal sampling probabilities.
Reordered kernels/quantizers still need sampler and continuation checks.

### T13. Asymptotic matmul, output-sparse thin products and circuit bounds

**Theorems (`OpenAI 107/379`, `arXiv:2610.06783`, `OpenAI 135`, `Anthropic vp-vnp`):**
Over every field, square matrix multiplication has asymptotic exponent `omega = 9/4`
with claimed `>= n^(9/4)/2` nonscalar mul/div gates (`OpenAI 107/379`), while
`N x D` by `D x N` integer products with `D <= N^(1/18)` compute `N^2/sqrt(D)`
selected entries in `O(N^2 / D^0.063)` (`3sum-apsp/`). Separately, iterated
`n x n` matrix products require `n^Theta(sqrt(n))` depth-5 homogeneous gates
(`OpenAI 135`) and `VP != VNP` over every field (`vp-vnp/` / `Family 379`).
For Swift (`K = 5,120`, `D = 256`, `N <= 262,144`), `D <= N^(1/18)` requires
`N >= 2^144`, batch-one decode stays DRAM-bandwidth-bound `GEMV` (`T2`), and
`VP != VNP` reinforces autoregressive factorization; see
[open math conjectures](open-math-conjectures.md#matrix-multiplication-rectangular-prefill-and-output-sparse-attention).

### T14. Sub-n log n finite abelian transforms versus fixed-size rounding stability

**Theorems (`OpenAI 130`, `OpenAI 109`, `Family 379`):** Finite abelian Fourier
transforms of order `N` admit `N (log N)^(1/2+o(1))` binary linear gates
(explicit `O(n (log n)^(1 - 10^-13))` exact-complex DFT), and multitape integer
multiplication runs in `n (1 + log n)^(1/2+o(1))` bit steps. Because Swift uses
fixed `1024`-point activation FWHT, `256`-point KV WHT and `512`-point speech
FFT (`log2 N <= 10`) under pinned binary32/`ARITHMETIC_IDENTITY` rounding (`T8`),
these asymptotic constructions yield no finite-size speedup; see
[open math conjectures](open-math-conjectures.md#finite-abelian-fourier-transforms-and-bit-arithmetic).

### T15. Sharp non-normal GDN polynomial truncation bounds via Crouzeix

**Theorem (`OpenAI 325`, Complete Crouzeix Conjecture):** For any bounded Hilbert-space
operator `A` and polynomial `P`, `||P[A]|| <= 2 sup_{z in W(A)} ||P(z)||` where
`W(A) = {<Ax, x> : ||x|| = 1}` is the numerical range and constant `2` is sharp.
For chunkwise GDN's non-normal strictly lower-triangular transition `L` (`T5`),
spectral radius `0` cannot bound truncated Neumann error `R_m(L) = (I - L)^(-1) - sum_{j=0}^m L^j`,
whereas `||R_m(L)|| <= 2 sup_{z in W(L)} |z^(m+1) / (1 - z)|` provides a
computable pre-implementation certificate for multiplication-only (`arXiv:2606.06034`)
or `#42` HMX FP16 candidates; see
[open math conjectures](open-math-conjectures.md#gated-deltanet-non-normal-stability-and-recurrent-state-capacity).

### T16. Recurrent state-capacity, dimension-reduction, paging and LP and packing limits

**Theorems (`OpenAI 140`, `094`, `098`, `110`, `137`, `380`, `118`, `102`, Cogentic):**
One-pass Gaussian regression with `A d^2` bits needs `Omega_A(d log(1/eps))`
samples (`140`), reinforcing FP32 `O(d^2)` GDN state protection (`T10`); `L_p`
(`p != 2`) distorted `n^o(1)` vs. exact `Theta(n^2)` reduction (`094`/`098`)
justifies separating lossless FP16 KV from approximate `rsq4`/`rsq4k3v` KV;
`O(log^2(k+1))` `k`-server (`110`) applies conditionally only at `k >> 8` (tiered
MoE/KV paging), while `O(T^(2/5) polylog T)` space simulation (`137`) violates
interactive latency; strongly polynomial LP/QP (`380`) leaves dense offline
PDHG/ridge intact, while unbounded bin-packing LP gaps (`118`) and `UGC` (`102`)
require explicit discrete NPU arena packing (`#41`); and Cogentic Log-Rank / VC
bounds do not beat `PTQ1_0` (`T1`) or relax `U1`/`DR-G2` held-out splits. See
[open math conjectures](open-math-conjectures.md#kv-compression-dimension-reduction-online-paging-and-space-time).

## Research catalog

Keep research scoped to a selected usability need or demonstrated bottleneck.
These are references for selected design questions, not a proposed implementation
backlog or a performance ranking.

### November 2026 Snapdragon X Elite and X2 Elite Extreme performance survey

The near-term opportunities are to attribute whole-request stalls, establish a
signed Hexagon comparison, and measure the packed CPU and Adreno paths already
available in source. The target is native Windows ARM64. The project's PQ2 and
PTQ1 arithmetic, adapters and recurrent state constrain third-party runtime
substitution. Qualcomm lists up to 135 GB/s for X Elite and 228 GB/s for the
X2 Elite Extreme SKUs. Those are shared memory bandwidth ceilings. A faster
kernel can help prompt ingestion while single-token decode still spends most
of its time reading weights. [X Elite specifications](https://www.qualcomm.com/laptops/products/snapdragon-x-elite),
[X2 specifications](https://www.qualcomm.com/laptops/products/snapdragon-x2-elite),
[project traffic and timing boundaries](performance-expectations.md).

#### Measurement, scheduling and startup

- **Windows Performance Recorder and Analyzer.** Correlate CPU running and
  ready time, waits, context switches, hard faults and file I/O with model
  verification, prefill, token gaps and teardown. Rust TraceLogging can add
  bounded phase and request identifiers. Use Windows' enumerated PMU events
  when available. Arm WindowsPerf is a second option if its driver and relevant
  counters are supported on the machine. Keep tracing for attribution and time
  the candidate separately with tracing disabled. [WPT](https://learn.microsoft.com/en-us/windows-hardware/test/wpt),
  [PMU events](https://learn.microsoft.com/en-us/windows-hardware/test/wpt/recording-pmu-events),
  [Microsoft TraceLogging for Rust](https://github.com/microsoft/tracelogging),
  [Arm WindowsPerf](https://learn.arm.com/install-guides/wperf/).
- **Qualcomm tools and remote access.** Snapdragon Profiler can correlate GPU,
  CPU, memory, power and thermal activity. Qualcomm Profiler has an HTP-focused
  route through Qualcomm Device Cloud. Query counter coverage on the exact
  target, and record the remote board and driver separately from retail hardware.
  AI Hub compiled-model profiling and Device Cloud native application profiling
  serve different workloads. [Snapdragon Profiler](https://www.qualcomm.com/developer/software/snapdragon-profiler),
  [QDC Qualcomm Profiler](https://qdc.qualcomm.com/support/user-guide/profiling-devices/qualcomm-profiler),
  [Qualcomm Windows developer workflow](https://www.qualcomm.com/developer/windows-on-snapdragon).
- **Oryon worker locality and QoS.** Runner already inventories CPU sets. If
  waits or migration dominate the existing worker screen, compare Windows
  default scheduling with one cache-aware CPU set placement at the same worker
  count. X2 Elite Extreme has 12 Prime and six Performance cores. Compare
  prompt and decode separately and include speech/UI contention.
  Reserve a background QoS experiment for genuinely deferrable work. Power
  source and saver notifications can supplement required endpoint observations.
  [CPU sets](https://learn.microsoft.com/en-us/windows/win32/procthread/cpu-sets),
  [X2 core counts](https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/Snapdragon-X2-Elite-Product-Brief.pdf#page=3),
  [cache topology](https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/nf-sysinfoapi-getlogicalprocessorinformationex),
  [thread QoS](https://learn.microsoft.com/en-us/windows/win32/procthread/quality-of-service),
  [power notifications](https://learn.microsoft.com/en-us/windows/win32/power/power-setting-guids),
  [worker wait controls](cpu-kernels.md#cpu-worker-wait-comparison).
- **Cold launch.** Attribute Runner and Prism's existing mapped read-ahead and
  ordered CNG SHA-256 verification separately using fault and I/O traces. Check
  whether model I/O, hashing, repack, or shader compilation owns the delay before
  testing storage changes. Qualcomm's X2 Advanced Shader Delivery is a D3D12
  shader compilation route. Its transferable lesson is to measure cache misses
  and safely persist driver-bound pipeline artifacts where the existing Vulkan
  contract permits it. [Windows buffering](https://learn.microsoft.com/en-us/windows/win32/fileio/file-buffering),
  [Advanced Shader Delivery](https://www.qualcomm.com/developer/blog/2026/10/announcing-advanced-shader-delivery-snapdragon-x2-series),
  [mapping and startup](swift-memory.md#mapping-and-startup).

#### Oryon CPU kernels and compiler

- **Packed tiles and instruction scheduling.** Use LLVM's Oryon-1 model and
  `llvm-mca` to examine instruction pressure, unroll and dependency chains in
  emitted NEON/DOTPROD/I8MM code. Use Arm KleidiAI for packing/tile interfaces,
  XNNPACK for shape dispatch and narrow kernels, and BitNet for low-bit lookup
  patterns. Compare exact PQ2/PTQ1 against the existing feature-disabled
  controls. The LLVM model describes Oryon-1. X2 instruction costs and each
  kernel's Windows ABI need direct evidence. [LLVM schedule model](https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/AArch64/AArch64SchedOryon.td),
  [llvm-mca](https://llvm.org/docs/CommandGuide/llvm-mca.html),
  [KleidiAI](https://github.com/ARM-software/kleidiai),
  [ONNX Runtime KleidiAI integration](https://onnxruntime.ai/docs/performance/kleidiai/),
  [XNNPACK](https://github.com/google/XNNPACK),
  [Microsoft BitNet](https://github.com/microsoft/BitNet).
- **SVE and SME.** Qualcomm's Ripple example illustrates separate GEMV/GEMM
  register tiles, packed loads and predicated tails. The example uses a 512-bit
  streaming vector and documents a QEMU path. Attribute Prism's existing
  non-streaming PTQ1 SVE path first. Consider SME only after proving the exact
  instruction, OS state and vector length on the installed target. A reported X2
  KleidiAI illegal-instruction failure illustrates the dispatch risk.
  Windows exposes separate SME and SME2 feature checks. Qualcomm's QMX
  measurements used a phone SoC, and its new CPULLVM runs on Windows hosts
  with documented bare-metal/Linux targets. [Ripple](https://www.qualcomm.com/developer/blog/2026/10/ripple-llvm-aarch64-sve-sme-kernel-implementation),
  [Windows feature IDs](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-isprocessorfeaturepresent),
  [X2 KleidiAI report](https://github.com/ggml-org/llama.cpp/issues/22182),
  [Qualcomm QMX](https://www.qualcomm.com/developer/blog/2026/04/llama-models-acceleration-on-cpu-qmx),
  [CPULLVM targets](https://www.qualcomm.com/developer/blog/2026/04/announcing-an-open-source-llvm-toolchain-for-snapdragon-cpus-mcus).
- **Ordinary Rust hot paths.** Branch- and layout-heavy measured work such as
  parsing, scheduling and request preparation could justify a CI-built
  rustc PGO comparison with held-out requests. If softmax or speech profiles
  identify scalar exponentiation as significant, Arm's AdvSIMD `expf` provides
  a reference for a narrow Rust experiment with rounding and special-case
  checks. [Rust PGO](https://doc.rust-lang.org/rustc/profile-guided-optimization.html),
  [Arm optimized routines](https://github.com/ARM-software/optimized-routines/releases).

#### Adreno GPU

- **Qualcomm OpenCL and ggml.** Qualcomm's IWOCL material shows separate
  quantized payloads/scales, coalesced weight loads, image-backed GEMV,
  shape-specific tiles and subgroup reduction. The X2 multi-column GEMV in
  ggml is a reference for short prompt and verifier batches. Test a small
  packed tile only when traffic or dispatch counts justify it. The licensed
  prebuilt X2 library documents selected `MUL_MAT_ID` MoE formats. Its
  format-specific entries require independent PQ2/PTQ1 arithmetic and layout
  work. [IWOCL presentation](https://www.iwocl.org/wp-content/uploads/IWOCL-2026-Wang-Llamacpp.pdf#page=18),
  [multi-column GEMV](https://github.com/ggml-org/llama.cpp/pull/31694),
  [ggml OpenCL backend](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/OPENCL.md).
- **Vulkan cooperative matrices and fusion.** Compare direct cooperative
  loads with in-register conversion of packed operand tiles after the existing
  projection screen. Qualcomm's sample requires
  `VK_QCOM_cooperative_matrix_conversion` and a 64-lane subgroup for its
  vector-to-matrix variant. Query both on the exact target. The fused MLP
  sample and decomposed attention work suggest opposite choices for different
  resource limits. Use shader register pressure, KV bytes, scratch, dependency
  waits and numerical boundaries to choose. [Cooperative matrix sample](https://github.com/SnapdragonGameStudios/adreno-gpu-vulkan-code-sample-framework/blob/main/samples/cooperative_matrix/README.md),
  [fused MLP sample](https://github.com/SnapdragonGameStudios/adreno-gpu-vulkan-code-sample-framework/blob/main/samples/fully_fused_mlp/README.md),
  [decomposed attention](https://github.com/ggml-org/llama.cpp/pull/32046),
  [Prism Adreno contract](adreno.md).
- **Dispatch and residency.** Vulkan timestamps and GPUView can distinguish
  shader execution, host waits and queue stalls. Use LunarG capture/replay
  for correctness diagnosis. In a separate OpenCL experiment,
  `cl_khr_command_buffer` or Qualcomm recordable queues may help a
  dispatch-bound graph. Device-local hot scratch via Qualcomm's on-chip-memory
  extension is another feature-gated experiment. Confirm Windows driver
  support and account for replay invalidation, cancellation and storage
  lifetime. PIX with Qualcomm counters is a D3D12 option. [Vulkan profiling](https://docs.vulkan.org/guide/latest/profiling.html),
  [GPUView](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/using-gpuview),
  [LunarG ARM tooling](https://www.lunarg.com/lunarg-releases-vulkan-sdk-1-4-350-0/),
  [Khronos command buffers](https://registry.khronos.org/OpenCL/specs/unified/refpages/man/html/cl_khr_command_buffer.html),
  [Qualcomm OpenCL guide](https://docs.qualcomm.com/doc/80-NB295-11/80-NB295-11_REV_C_Qualcomm_Snapdragon_Mobile_Platform_Opencl_General_Programming_and_Optimization.pdf),
  [PIX Arm64](https://devblogs.microsoft.com/pix/pix-2205-24/).
- **Driver-specific regressions.** Keep exact driver and kernel artifacts in
  the admission record. The upstream Adreno Vulkan fixes supply focused
  checks for RMSNorm/RoPE loops and subgroup reduction after divergence.
  A first-hand X2 OpenCL report associates a large decode regression with a
  compiler-path change. A subsequent upstream change disables blanket E17
  workarounds and merits a separately verified comparison. [Vulkan loop fix](https://github.com/ggml-org/llama.cpp/pull/30824),
  [Vulkan subgroup fix](https://github.com/ggml-org/llama.cpp/pull/30826),
  [X2 OpenCL report](https://github.com/ggml-org/llama.cpp/issues/31960),
  [E17 change](https://github.com/ggml-org/llama.cpp/pull/33013).

#### Hexagon NPU and compatible auxiliary models

- **GenieX as an independent Windows control.** Qualcomm's v0.12.0 release
  publishes a Microsoft-signed HTP catalog for its bundled llama.cpp revision
  and moves its QAIRT plugin to 2.51. Compare CPU, NPU and hybrid on one
  supported small GGUF with the same inputs. Charge repacking, effective
  placement, useful prompt tokens, and memory to each arm. The existing
  v0.10.0 route has its own lock and ABI. The newer catalog covers the supplied
  bytes, so a Prism kernel rebuild needs its own supported signing route.
  [GenieX release](https://github.com/qualcomm/GenieX/releases/tag/v0.12.0),
  [benchmark definitions](https://github.com/qualcomm/GenieX/blob/main/docs/en/tutorials/benchmarking.mdx),
  [Prism Hexagon contract](hexagon.md).
- **QAIRT driver and HTP kernel guidance.** Qualcomm's Windows NPU update
  describes lower-overhead shared-memory task queuing with a compatible
  QAIRT/driver pair. Its FastRPC guide distinguishes host service libraries
  from the MCDM driver. Use the actual installed path and trace graph work,
  copies and waits. ggml's newer Hexagon implementation provides W8A8 INT-HMX
  and generic DMA pipeline references. For Bonsai, screen resident
  packed-weight reuse and overlapping DMA first. X1 v73 and X2 v81 have
  separate memory-placement and kernel gates, and changed FP16 rounding needs
  its own numerical profile. [Windows Hexagon driver changes](https://www.qualcomm.com/developer/blog/2025/12/hexagon-npu-driver-update-snapdragon-pcs),
  [FastRPC on Windows](https://www.qualcomm.com/developer/blog/2026/10/how-ai-models-reach-hexagon-npu-qairt-fastrpc-hexagon-explained),
  [ggml releases](https://github.com/ggml-org/ggml/releases).
- **HMX and HVX low-bit prior art.** Qualcomm publishes instruction manuals
  and a Hexagon-MLIR compiler with packing and DMA examples. The MixFold
  paper's symmetric W2 bias correction and output-channel alignment suggest
  a shape-specific prefill experiment if the signed X2 path is eligible.
  Its measurements use a mobile device. Prove Bonsai's centroids, block
  scales, activation rounding and Hadamard transform for the selected tile.
  Keep the compiler's Linux/Python setup outside the native project workflow.
  [v81 HMX reference](https://docs.qualcomm.com/doc/80-N2040-62/80-N2040-62_REV_AA_Qualcomm_Hexagon_V81_HMX_Programmers_Reference_Manual.pdf),
  [v73 HVX reference](https://docs.qualcomm.com/doc/80-N2040-54/80-N2040-54.pdf),
  [Hexagon-MLIR](https://github.com/qualcomm/hexagon-mlir),
  [MixFold](https://arxiv.org/html/2611.26976v1).
- **ONNX Runtime QNN and Windows ML.** QNN EP's 2.7/2.8 release notes cover
  native block-quantized MatMulNBits, graph splitting, cross-device context
  preparation and ORT timelines across QAIRT 2.51/2.52. Use a compatible fixed
  ASR encoder or embedding graph to compare resident and cold contexts, verify
  graph placement with CPU fallback disabled, and measure simultaneous chat.
  Match ORT, plugin, QAIRT and driver versions. Microsoft's current Windows ML
  provider matrix explicitly lists X1 QNN. Verify X2 catalog acquisition
  independently of standalone QAIRT support. API-level block quantization
  does not supply a faithful packed Bonsai export, and runtime support for
  multi-core NPU execution does not establish the target topology.
  [QNN EP release notes](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/release-notes.md),
  [QNN EP options](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/QNN-ExecutionProvider.md),
  [Windows ML provider matrix](https://learn.microsoft.com/en-us/windows/ai/new-windows-ml/supported-execution-providers),
  [QAIRT platform matrix](https://docs.qualcomm.com/nav/home/QNN_general_overview.html?product=924033590759186372).
- **QNN power, profiling and adapter boundaries.** Use QNN's detailed
  profiling to attribute cold initialization, copies and execution. Compare
  one balanced or burst setting with a quieter mode only when useful-answer
  time, device contention and power can be measured together. Windows MCDM
  owns final graph scheduling. For a faithful prepared QNN graph, LoRAv3
  documents preprepared adapter sections, runtime alpha and group-switch
  boundaries. Treat zero-scale parity and rollback as independent controls.
  [QNN profiling and LoRA options](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/QNN-ExecutionProvider.md),
  [Qualcomm HTP scheduling](https://docs.qualcomm.com/doc/80-63442-10/topic/htp_yielding.html).
- **AI Hub, speech and retrieval.** Qualcomm AI Hub publishes model artifacts
  and profiles on selected devices. A published small Qwen model can control
  access. The Snapdragon X Elite RAG paper gives a direct reason to screen
  embedding/reranking offload. OpenWritr's Rust Windows ARM64 ASR source shows
  CPU audio features and decoding around a precompiled, fixed-window NPU
  encoder. Compare clip latency, long-clip seams and chat contention before
  considering adoption. Microsoft's experimental speech APIs also offer
  comparisons subject to packaging and model requirements. These examples
  use different models from Runner's Qwen3-ASR and have separate quality
  and resource gates.
  [AI Hub Workbench](https://workbench.aihub.qualcomm.com/docs/hub/release_notes.html),
  [AI Hub Qwen3.5-2B](https://aihub.qualcomm.com/compute/models/qwen3_5_2b),
  [X Elite RAG paper](https://arxiv.org/abs/2606.11257),
  [OpenWritr NPU backend](https://github.com/trsdn/openwritr-windows#npu-backend),
  [Windows AI Speech Recognition](https://learn.microsoft.com/en-us/windows/ai/apis/speech-recognition),
  [Windows ML speech API](https://learn.microsoft.com/en-us/windows/ai/new-windows-ml/runtime/speech-recognition).

#### Experiment selection

Once the applicable [PLAN gates](../PLAN.md#daily-use-decision-order) permit the
work, choose one observed bottleneck and one change. For CPU, start with the
existing wait and worker screen using Windows traces as attribution. For
Hexagon access, a signed small-model control can establish device execution
before attempting packed Bonsai. For Adreno, require serving-path access,
then compare existing packed prefill or an individual supported tile. DX CGC
and Vulkan compiled QNN data graphs warrant capability checks before any
integration. Keep exact model/adapter/state and layer placement, useful answer
latency, peak memory and responsiveness in comparisons. Use the predeclared
aggregate workload and matched observed power per [validation](validation.md)
and [AGENTS.md](../AGENTS.md#owner-device-execution-budgets).
[Microsoft DX CGC](https://devblogs.microsoft.com/foundry-on-windows/winml-cgc/),
[Khronos QNN data graph proposal](https://docs.vulkan.org/features/latest/features/proposals/VK_QCOM_data_graph_model.html).

### August to November 2026 screening ledger

The August 14 to November 14, 2026 screening covered **51 items** (`#1`–`#51`)
across three frozen upstream source snapshots, mapped cleanly to owning docs and
[PLAN.md](../PLAN.md):

| Surveyed repository / branch | Frozen revision | Snapshot date | Surveyed entries |
| --- | --- | --- | ---: |
| `PrismML-Eng/llama.cpp` (`prism`) | `6447906bf96c1a023980d3453fb59daa6af3bb23` | 2026-11-06 | 1,713 |
| `ggml-org/llama.cpp` (`master`) | `a956a852c9c8bc1fb07206364838ddef299178c0` | 2026-11-14 | 1,964 |
| `vllm-project/vllm` (`main`) | `5e51c0ca1041168de7aa9e096982aebaeebabd38` | 2026-11-14 | 5,456 |

Screening triage preserves strict separation between implemented source controls,
closed audits, deferred research leads and compiled/device acceptance gates:

| Screening status | Items | Owning boundary and gate |
| --- | --- | --- |
| Closed audit | `#1` | `ClampedL2` `Q8_0` clipping/scale reference contract retained per `PrismML-Eng/llama.cpp@73bfe6cc485554822f80c473a3c0c4f25e80f41b` and `6447906bf96c1a023980d3453fb59daa6af3bb23` (distinguished from `ggml-org/llama.cpp@5fdfa628`); tracked in [quantized KV](quantized-kv.md#qualification-contract). |
| Implemented Runner source controls (pending compiled CI & device gates) | `#8`, `#14`, `#45`–`#51` | Landed in source across `bonsai-artifacts`, `bonsai-broker`, `bonsai-chat`, `bonsai-cpu-policy`, `bonsai-speech-tts`, `bonsai-tools` and `bonsai-windows-credentials` (`#8` cancellation/schedule exploration, `#14` itemized execution-shape memory ledger + `bonsai_tiled_prefill_scratch_bytes` + `physical_cow_footprint_bytes`, `#45`–`#48` sampler/GGUF/UTF-8 scanner hardening, `#49`–`#50` single-pass JSON error & proportional streaming Markdown/TTS cursor, `#51` bounded `calibration_metrics`/path-free hashes & receipts/redaction, plus mapped `16 MiB` `PrefetchVirtualMemory` + cancellable `4 MiB` CNG SHA-256 verification, X2 `8`-worker live-host default, and end-to-end `--cpu-prefill-tokens 8\|16\|32`). Compiled `source-checks`/`foundation`, actual-model and X1/X2 device gates remain pending in [validation](validation.md#promotion-criteria). |
| Pinned Prism/Runner source controls (pending Runner CI, X1 & sustained device gates) | `#2`–`#7`, `#9`–`#13`, `#15`, `#19`–`#20`, `#22`, `#26`, `#28`, `#30`–`#34`, `#36` | Landed source controls inside pinned Prism `0.1.34` and Runner (including `calibrated-cow` default admission, `--broker-pipe` section inheritance, zero-copy `MappedSlice` GGUF + 8-worker validation, `NativeRowPool`, `6:1` grouped GQA packed-KV decode/tile attention, `ffn_down` LoRA side-branch fusion, `gdn-wy-f32-v1`, multi-branch `1..=8` checkpoints, and `--spec-type suffix` / `--draft-max 1..=8`) awaiting Runner CI, M1–M3 calibration, physical X1 hardware and `Q1`/`P5` quality gates in [the runtime contract](native-rust-engine.md), [algorithms](inference-algorithms.md) and [CPU kernels](cpu-kernels.md). |
| Closed source audit | `#25` | Direct inspection of Prism `a308b7c` found the compatible recurrent siblings already sharing preparation in decode and tiled prefill. Newly identified consumers use the existing compatibility and parity gates. See [recurrent preparation](cpu-kernels.md#recurrent-preparation-and-fused-convolution). |
| Pinned source with owning acceptance | `#27`, `#29`, `#38` | Fused GDN convolution and balanced consumer-layout attention retain their [CPU gates](cpu-kernels.md#cross-generation-cpu-promotion). Transactional grammar rollback retains its [batched verifier gates](inference-algorithms.md#hybrid-cache-reuse-and-speculative-state). |
| Deferred / conditional backlog | `#16`–`#18`, `#21`, `#23`–`#24`, `#35`, `#37`, `#39`–`#44` | Gated behind measured bottlenecks, artifact/interface readiness and predeclared allowances: `#16` aligned staging reuse, `#17` optional Windows unbuffered direct I/O and `#18` selective tensor-range mapping, Job-commit residency credit & host/NPU `blk.0..=26` deduplication ([memory](swift-memory.md)); `#21` calibrated K-cache mean centering ([quantized KV](quantized-kv.md)); `#23` and `#24` conditional CPU performance screens ([CPU kernels](cpu-kernels.md)); `#35` shared drafter embeddings/head and `#37` checkpointable delayed recurrent updates / `ReplaySSM` ([algorithms](inference-algorithms.md)); `#39`–`#44` Adreno GPU, Hexagon NPU, async storage lifetime and DCVS/power-scaling gates ([Hexagon](hexagon.md), [Adreno](adreno.md)). |

**November 6–27, 2026 `PrismML-Eng/llama.cpp` follow-up (`prism@43f31f400c`, 147 commits from Oct 28–Nov 27):**

- **Conceptual improvements adopted in sibling `prism-inference` (pending hosted CI and X1/X2 device qualification):** load-before-store residual decoupling in Adreno Vulkan `add_rms_norm_vec4` (`1bd2961bb1`), 4-token chunk-staged cooperative `Q`/`K` staging in `gdn_scan_batched_4row_d128_vec4_f32_with_subgroup` (`aea08b7737`), Adreno 6xx `OpSDot` hardware erratum guard (`f6b9cc456d`), skipping deliberately unloaded MTP tensors in `prism.hadamard.weight_names` (`7097bb4883`), and opt-in periodic mid-prompt checkpoints via `Runtime::set_checkpoint_every_tokens` (`3f035ba664`).
- **Already covered or surpassed locally:** sparse `O(|history|)` top-k penalties (`38e87bc9b8`, surpassed by `SwiftSampler::build_sparse_adjusted_logits`), hoisted `sum(q)` and zero-spill NEON PQ2 kernels (`802b53737a`/`3f0a42e855`), per-128-block PTQ1 scaling (`872dab5ef6`), fused FWHT+Q8 (`28b9655b13`), GQA=6 FlashAttention prefill tiling (`3aed882793`), bounded scratch-free suffix drafting (`05ca9c41cc`/`7f86390bac`), and non-destructive prompt-cache restore (`856b1529e6`).
- **Tracked for future evaluation / outside active codecs:** `PQ1_0` (`144`, 1-bit group-64 binary weight codec, `5cb699ee56`), `PQ2_0M` (`145`, 2-bit range-scale KV-cache codec with head-size block-alignment checks, `d12ca13bb9`/`aef067e06b`), graph-based K-rotation detection for `kv-mean-center` (`09bd58268b`, under deferred `#21`), and Qwen3-Coder `</think>` closure before JSON `response_format` (`660022d4b3`).

### November 28, 2026 upstream Prism open-PR screening

All 43 open PRs in upstream `PrismML-Eng/llama.cpp` were screened on `2026-11-28`
against sibling `..\prism-inference` and this repository (native Windows ARM64
Snapdragon X1/X2 scope, keeping `prism-inference` conformance commit `b87ca722`
fixed):

- **Adopted into sibling `..\prism-inference` `main` (pending Runner repin beyond
  `0.1.35`, hosted CI, and physical X1/X2 device gates):**
  - `#438` (`bd0b247`): inward page-aligned `VirtualUnlock` working-set
    retirement (`MappingOwner::retire_range`, `MappedSlice::retire_working_set`,
    `TensorBytes::release_mapped`) to release interior cold-mapped weight pages
    under `#18` without breaking adjacent shared boundary pages.
  - `#439` (`79fc737`): honor `GGML_PREC_F32` (`10`) in
    `CpuBackend::attention_values` plus `ggml_prec_set_acc` F32 cancellation
    regression coverage, leaving default F16 accumulation unchanged.
  - `#495` (`2e0ba2e`): single-dispatch Adreno Vulkan
    `ADD + RMS_NORM + [optional norm_out] + MulSign + Hadamard(1024) + Quant(Q8K_4plane|Q8_0)`
    kernels (`81 -> 86` prepared pipelines in `bonsai-adreno-vulkan`) for
    `tokens <= 4`, guarded against split `Ptq1`+`Q8_0` / cross-basis aliasing and
    `allow_skip` / unrotated-LoRA consumers; unit and structural SPIR-V checks
    passed locally while live `adreno_live` / `batched_graph_parity` hardware
    tests remain ignored pending physical Adreno X1/X2 runs.
  - `#485` + `#501` (`5e13f2c`, `clippy` cleanup `3efaec2`): backend 4D
    `ne[3]`-broadcast Hadamard `mul_mat` hint test (`tests/backend/ops.rs`)
    and executor construction-time `validate_state_and_scratch_isolation`
    guard in `bonsai-adreno-vulkan` rejecting aliased KV, GDN, and scratch
    buffer IDs.
  - `#441` (`ac3b578`): honor explicit `tokenizer.ggml.eog_token_ids` overrides
    and `tokenizer.ggml.normalizer.nfc` Unicode NFC normalization in BPE/session
    tokenizers.
  - `#232` (`3d43e24`): looser newline framing around XML `parameter_closer`
    markers in `src/peg_tools.rs` so multi-parameter XML tool calls parse cleanly.
  - `#208` (`a4753f9`): per-request `speculative.n_max` override (`0` opt-out,
    `1..=8` draft cap) across `SwiftSession` and `prism-inference-server`
    native `/chat` and `/v1/chat/completions` paths.
  - `#488` + `#310` (`1f6b4c9`): Adreno Vulkan fused
    `ffn_gate + ffn_up + SwiGLU` kernels for `PQ2_0` and `PTQ1_0` (`tokens == 1..=4`,
    expanding prepared pipelines `86 -> 98` in `bonsai-adreno-vulkan`); unit and
    36-variant SPIR-V structural checks passed locally while live
    `live_fused_ffn_gate_up_swiglu_decode_and_4tok_parity` remains ignored
    pending physical Adreno X1/X2 runs.
- **Held at conformance or broker boundary / non-target numerics:** `#234`
  (`{}` -> `value` schema change breaks pinned `b87ca722`
  `tests/upstream_prism/json-schema-cases.json`, which asserts `{}` ->
  `object`), `#472` (Gemma post-norm outside Qwen3.5), and `#492` (FP16
  subnormal guard; unsuitable for ARM64 SDOT and left out).
- **Already covered locally:** `#470` (packed `u64` `MergeTable` in
  `src/bpe.rs`), `#207` & `#276` (in-place GDN updates), `#494`
  (`conv1d_silu_batched_inplace_tap_major_k4_f32` and `pinned_convolution.rs`),
  `#469` (`deinterleave_q_gate_rms_norm_rope` and `rms_norm_rope_kv_append_f16`),
  and `#249` (single-thread `src1` quantization in `parallel_rows.rs`).
- **Deferred watch items / out of scope:** deferred items `#442`
  (`qwen35moe` embedded correction graphs), `#450` (perplexity KLD sharding),
  `#375`, `#498`, and `#451`; non-Snapdragon hardware/OS PRs (`#500`, `#251`,
  `#319`, `#480`, `#243`, `#116`, `#344`, `#497`, `#328`, `#327`, `#94`, `#493`,
  `#468`, `#297`, `#280`, `#275`, `#281`) excluded per target-hardware scope.

### Unsloth calibration, sensitivity and evaluation principles

The [Dynamic 4-bit analysis](https://unsloth.ai/blog/dynamic-4bit),
[Dynamic 2.0 report](https://unsloth.ai/blog/dynamic-v2),
[Dynamic 3.x documentation](https://unsloth.ai/docs/basics/dynamic-3.0-ggufs) and
[3.1 evaluation notes](https://unsloth.ai/docs/basics/dynamic-3.0-ggufs/dynamic-3.1-ggufs)
describe useful principles: model-specific sensitivity, representative calibration,
multi-token evaluation and verified graders. These are author reports, not an
authenticated complete V3.1 recipe or Bonsai quality evidence. No model switch,
Unsloth runtime dependency or change to Bonsai's packed base is selected.

| Evidence | Transfer to current Bonsai and boundary |
| --- | --- |
| **Report:** Dynamic 4-bit compares weight and activation error and selectively protects sensitive components; Dynamic 2.0 describes model-specific precision allocation. | Measure per-site output/trajectory sensitivity before allocating W8 omissions, recovery rank or cache precision. Parameter magnitude and layer position alone do not establish importance. Bonsai's ternary weights cannot regain lost precision by decoding them into a wider type. |
| **Implementation:** the pinned [importance collector][unsloth-imatrix] accumulates activation second moments and counts, checks finite observations and supports rendered special tokens. Its [usage guide][unsloth-imatrix-guide] discusses coverage and output-head handling. | Build bounded native Bonsai statistics on the actual template, reasoning mode, adapter and activation basis. Include chat/prose, constraints, Unicode and long-history groups; retain coverage, counts, outliers and provenance. Unsloth's upstream-Qwen imatrix is not calibrated for the Bonsai derivative or its changed execution profiles. |
| **Implementation:** a pinned [export preset][unsloth-preset] assigns different formats to FFN-down, embeddings and output; the [quantizer][unsloth-quantizer] validates importance data. | This demonstrates explicit tensor-role policies, not the V3.1 search algorithm. Investigate role-specific activation/cache/recovery budgets with immutable base weights. Keep embeddings/output, norms and recurrent state explicit in sensitivity review; no preset bit widths or GPU assumptions transfer automatically. |
| **Report:** Dynamic 3.x separates calibration from evaluation and compares short trajectories; 3.1 documents grader, extraction, timeout and CPU-contention corrections. | Extend W1/W8/K1 and Q1 controls with independent splits, teacher-forced distribution checks, separate free-running continuations and complete task review. Distinguish invalid infrastructure from model outcomes. Greedy agreement, KLD and local reconstruction error cannot substitute for sampled-answer or creative quality. |

Applying these principles to W8 recovery and heterogeneous cache/activation
precision is a local inference, not an Unsloth implementation claim. Compare the
unchanged current Bonsai graph against the selected approximation, then its frozen
compensation. F32 recurrent/convolution state remains protected initially. Count
factor payload, cached originals, scratch and all failed/rejected work in actual
process resources and useful-answer latency. Generic Qwen, CUDA and agentic scores
do not establish a Bonsai/Snapdragon benefit. Existing artifact guards, canonical
count/generation requests, terminal framing and held-out review remain authoritative;
[PLAN](../PLAN.md#bounded-calibration-and-optional-precision) owns further work.

[unsloth-imatrix]: https://github.com/unslothai/llama.cpp/blob/a1e6855b3c714d2938bd32a1d559928e804177c3/tools/imatrix/imatrix.cpp
[unsloth-imatrix-guide]: https://github.com/unslothai/llama.cpp/blob/a1e6855b3c714d2938bd32a1d559928e804177c3/tools/imatrix/README.md
[unsloth-preset]: https://github.com/unslothai/unsloth-zoo/blob/dcc56b55295b617397bc815a99ce971490bb7694/unsloth_zoo/llama_cpp.py
[unsloth-quantizer]: https://github.com/unslothai/llama.cpp/blob/a1e6855b3c714d2938bd32a1d559928e804177c3/src/llama-quant.cpp

The inspected llama.cpp fork declares MIT; the inspected unsloth-zoo revision
declares LGPL-3.0. They are source references only; no code is copied or executed.
Verify selected file licenses/notices before any later implementation reuse.

### Packed projections, CPU kernels and compression

| Reference | Useful question and boundary |
| --- | --- |
| [BitNet](https://arxiv.org/abs/2502.11880), [T-MAC](https://arxiv.org/abs/2407.00088), [Vec-LUT](https://github.com/OpenBitSys/vlut.cpp) | Can packed table/layout reuse repay preparation and scratch? Preserve intermediate bounds, all generic PQ2 symbols, scale groups and floating order. Different activation/table quantizers are separate profiles. |
| [ciot T2P](https://github.com/Cintu07/ciot) | Algorithm/layout reference for Bonsai 2 on Windows ARM64 Snapdragon X: repack four weight rows into a same-size 136-byte block for SDOT/SMMLA. Unlike the surveyed Prism activation packing, this changes weight layout; account for load-time work, temporary duplicate weights and verified cache storage. No root license was visible: code copying is not selected without license clarification. Preserve generic PQ2 `+2`, i8 `-128`, scale groups and floating order. |
| [rten-gemm](https://github.com/robertknight/rten/tree/main/rten-gemm) | MIT/Apache-2.0 Rust implementation source for NEON/DOTPROD/I8MM dispatch, reusable packed operands and separate matrix/vector paths, including speech projections. Packing and dispatch already exist locally; retain the selected quantizers and reductions rather than substituting a generic GEMM contract. |
| [Arm KleidiAI microkernels](https://github.com/ARM-software/kleidiai/tree/main/kai/ukernels/matmul) | Apache-2.0 C/assembly algorithm reference for stateless tiles, operand packing and caller-owned scheduling/storage. Port only useful DOTPROD/I8MM mechanisms into Rust; SVE/SME availability and upstream results do not establish Snapdragon compatibility or benefit. |
| [BITCOS](https://arxiv.org/abs/2609.16338v1) | A sparse packing must beat PTQ1 after indexes/padding. Swift's census already rules out its proposed same-scale layout on serialized size; see [packing](swift-memory.md#packing-decision). |
| [Signed floor division](https://www.benjoffe.com/fast-floordiv) | Consider only a measured signed constant-divisor hotspot with the existing floor-rounding contract; see [CPU constraints](cpu-kernels.md#signed-constant-floor-division). |

Full-precision entropy codecs do not establish savings on already packed ternary
weights. Charge random access, indexes, reconstruction, per-token decoding and
retained copies before selecting a new codec.

ciot's affine correction hoisting is not a new Prism task: unsigned-code dots
already subtract prepared activation sums. Its older runtime's repeated
full-weight scans for remainder tokens also do not describe the surveyed Prism
tail traversal inside each weight block. Padded tails remain a separate tactic
to justify; upstream speed ratios against older publisher builds do not measure
the current Rust runtime. BitNet, T-MAC and Vec-LUT remain existing research
sources, not newly discovered missing consumers.

### ggml 1.0 execution and regression references

The reviewed release is ggml `v1.0.0`, commit
[`417a024b4fb6bc3116d41af7c067166a039bdf12`][ggml-one]. Its root
[license][ggml-one-license] declares MIT. These are design/regression references;
the selected Rust changes add no ggml dependency or copied implementation.

| Mechanism | Selected application and limit |
| --- | --- |
| [Fusion execution counts and fused/unfused comparisons](https://github.com/ggml-org/llama.cpp/commit/61d447234482cc0807cab652d763e0fdb5f5d816) | Instrument the existing Prism graph paths and assert both actual fused execution and capability/adapter fallback. Keep attempted, failed and completed execution distinct. Full-model parity remains independent. |
| [Fusion boundaries](https://github.com/ggml-org/llama.cpp/pull/31688), [stale prefetch](https://github.com/ggml-org/llama.cpp/pull/32100), [hidden synchronization and descriptor shapes](https://github.com/ggml-org/llama.cpp/pull/31744) | Exercise publication, cache coherency, unused arenas, shape identity and packet boundaries in the existing Hexagon path. Reject unsupported late uploads before mutation; do not borrow ggml's scheduler or rely on incidental splits as fences. |
| [Operand precision admission](https://github.com/ggml-org/llama.cpp/commit/494d0f47bde61fd45018acab8334cdfd0d8b3ca0) | Enforce existing executor capabilities before callbacks. Use BF16/F32 range and long-sum controls without changing Prism's pinned activation rounding or speech's existing F32 operands/accumulation. |
| [Few-token weight reuse](https://github.com/ggml-org/llama.cpp/pull/31533) | PQ2/PTQ1 already share decoded blocks across up to 32 tokens. Extend the portable Q4/Q8 fallback's real tile consumer and cover 2/3/7/9/17/24-token boundaries with independent arithmetic and work counts. NVIDIA instructions and upstream throughput are not Snapdragon evidence. |
| [Decomposed Adreno attention](https://github.com/ggml-org/llama.cpp/commit/e1f7593c32e8dd782fc7addb908d0911260511ae) | Follow the [bounded candidate design](adreno.md#decomposed-attention-candidate) only after driver/access and packed-projection prerequisites. Preserve the FP16 probability boundary and account for additional stages, scratch and fences. No GPU attention consumer is present. |

The release's FastRPC handle-width correction overlaps the existing authoritative
`u64` boundary. Speech already has captured sampler tie/NaN controls. Its ARM
4x4 change repairs Linux feature-macro selection; it does not establish a new
Windows ARM64 kernel or speedup. PLAN owns remaining qualification and adoption.

[ggml-one]: https://github.com/ggml-org/ggml/commit/417a024b4fb6bc3116d41af7c067166a039bdf12
[ggml-one-license]: https://github.com/ggml-org/ggml/blob/417a024b4fb6bc3116d41af7c067166a039bdf12/LICENSE

### Small edits around cheaper execution

Primary-source review as of 2026-11-14 supports W8's distinction between
capability edits and execution compression. These are applicability judgments,
not a qualified Bonsai ranking; the [direct-edit contract](weight-space-programming.md#direct-edit-evaluation-contract)
owns controls and [PLAN.md](../PLAN.md#direct-lora-weight-editing) owns work.

| Reference and date | Useful mechanism and Bonsai transfer limit |
| --- | --- |
| [SLiM](https://arxiv.org/abs/2410.09615), ICML 2025; first preprint 2024-10-12 | Compute low-rank compensation against the **combined** sparse/quantized residual rather than compensate each approximation in isolation. Its 2:4 INT4 NVIDIA implementation is not a packed ternary ARM64 kernel. Reuse the objective, with Bonsai's retained packed weights immutable, and select a structured omission the native runtime can actually execute and unload. |
| [EoRA v6](https://arxiv.org/abs/2410.21271v6), revised 2026-03-17; first preprint 2024-10-28 | Weight compression errors by calibration-input eigenspaces before constructing low-rank compensation; raw weight-difference SVD can spend rank on inactive directions. Recovery relative to a compressed LLaMA is not improvement over its uncompressed teacher. Apply the objective to native captured residuals; its CUDA speedups establish no Bonsai kernel, and [noncommercial source licensing](https://github.com/NVlabs/EoRA#licenses) requires separate review before any code reuse. |
| [LaCo](https://aclanthology.org/2026.acl-long.1342/), ACL July 2026 | Sequential hidden-state reconstruction targets error accumulation after pruning. It motivates fitting compensation on inputs produced by the already-changed prefix, with original-model targets retained separately. Its recovery-memory/data results concern training, not serving RAM; this is gradient-based recovery, not direct gradient-free programming. |
| [COEC v1](https://arxiv.org/abs/2608.21142v1), 2026-08-21 | Calibration-statistic compensation after structured column pruning uses constrained rotations and rescaling without LLM backpropagation. It warns that unconstrained least-squares reconstruction can overfit limited calibration. Its retained-weight transformations do not directly preserve Bonsai's immutable packed base; study regularization and geometry controls rather than adopt its artifact pipeline. |
| [CORP v3](https://arxiv.org/abs/2602.05243v3), revised 2026-11-09; first preprint 2026-02-05 | Closed-form ridge recovery models omitted components using retained components, then folds compensation into surviving weights. Its reported experiments are DeiT vision transformers, not autoregressive LLMs. Reuse a bounded reconstruction objective; folding dense updates into retained ternary weights violates this investigation's immutable-base boundary. |
| [TokenGate v1](https://arxiv.org/abs/2610.26754v1), 2026-10-19 | Learned prompt-token retention plus rank-16 Q/V LoRA explicitly supports Qwen3.5-2B's attention/Gated DeltaNet hybrid. This is a serious long-prefill candidate: compare full context, the same retention without new compensation, and frozen compensated retention. The hybrid result is task-specific BF16 GPU prefill against a fine-tuned baseline, not a Bonsai CPU/decode result or general reasoning improvement. |
| [WSP-Scope v1](https://arxiv.org/abs/2611.09382v1), 2026-11-06 | Direct edits on Qwen3.5-0.8B/9B show localized held-out gains and uneven cross-task transfer; six of sixteen trajectories retain the original weights. Gains at 9B are generally smaller. Inspect diagnosed mechanisms and include an unchanged candidate; do not transfer the 0.8B loop repair, selected layer/head or success rate to packed 27B Bonsai. Small edits alone remove no model work. |
| [Deletion Tuning v1](https://arxiv.org/abs/2611.10866v1), 2026-11-07 | Learns a gate-projection binary mask through RL/SFT/distillation, with compact updates and less forgetting in the evaluated settings. This requires gradient training, not a gradient-free mask discovery recipe. Deleting under 0.05% of weights is a behavioral edit, not material dense-kernel acceleration or removal of corresponding resident matrices. An immutable-base overlay also needs explicit packed-basis handling. |
| [SPARE v1](https://arxiv.org/abs/2611.07552v1), 2026-11-05 | Fixed calibrated key subspaces, per-head ranks and write-strength compensation execute Gated DeltaNet directly with compact recurrent states. The pure 1.3B GDN GPU experiment starts with 48 MiB persistent state; its 12 MiB configuration lowers mean downstream accuracy from 41.02 to 32.42 despite beating matched-budget pruning. This is an approximation with a quality cost, not evidence of all-three improvement or major Bonsai weight-memory savings. |
| [FiveTechSoft weight-edit log](https://github.com/FiveTechSoft/weights#main-result-2026-11-09), results 2026-11-09 through 2026-11-12 | Same-base donor-minus-base SVD can export a conventional LoRA without gradient fitting. The Qwen3.5-9B log includes sealed confirmation and same-norm placebo controls, but a diffuse donor fails even at ranks 64–512; another transferred edit shortens reasoning while lowering GSM8K from 92 to 83/100. Donor compatibility, content grouping, full answers and losing outcomes matter more than retained weight energy. No compatible Bonsai capability donor is established. |
| [dspy-wsp](https://github.com/cmpnd-ai/dspy-wsp#results), reviewed 2026-11-14 | Separates writer practice, repeatedly scored validation and final hidden paired evaluation. Five decision-model experiments use 25 forward passes; reported elapsed runs take 68–167 minutes. Allowing the writer to recompute and fit the decision head changes the result materially: one reported gain falls from 16.1 to 2.8 points under the original restricted-forward rule. Reuse split and attribution controls; this Python prototype neither fits the laptop allowance nor demonstrates open-ended Bonsai capability or execution savings. |
| [LookAtMyQuant sensitivity allocation](https://github.com/ShinMegamiBoson/lookatmyquant/tree/51069235db259ea30d273ac87c20252b1a2c671c) (`51069235`), MIT, surveyed 2026-11-21 | Uses per-site continuous-vs-stored KL gap (`KL(all) - KL(site = reference)`) and output Softmax-Fisher (`E[p_v(1 - p_v)]`) weighting (`compiler.py`, `row_importance.py`, `finetune.py`) to allocate variable capacity within a fixed byte budget instead of uniform rank or bit width. Transferable as pure-Rust variable-rank reallocation (`r = 0..32` within `<= 64 MiB` F16 `npu-friendly` payload) in `DR-W1` and site sensitivity screening in `U2` on strictly disjoint development splits; excludes LookAtMyQuant's Python compiler, GPU distillation, 12-bit trellis codes and replacing Bonsai's immutable ternary base. |

For short-context decode, structured FFN omission plus bounded low-rank
reconstruction is the more direct hypothesis for removing both packed-weight
traffic and resident weight payload. For long prefill, learned token retention
can remove upper-layer work and KV entries without removing base parameters.
Neither is selected by paper headline speedups: first attribute the selected
request's cost and distinguish removed operations, unmapped/unloaded weights,
smaller KV and additional compensation storage.

The higher-capacity hypothesis is bounded compensation for structured FFN
omission that preserves most nonlinear computation. Whole-branch
replacement is a separate, more demanding capacity hypothesis. Fit the missing
contribution after the existing quantization and adapter at the frozen scale;
do not claim recovery of an unavailable pre-quantization teacher. Success on
reconstruction can justify a native execution experiment, but capability gains
still need a diagnosed behavioral target and independent complete-answer review.
The [published Swift tree](https://huggingface.co/ukisai/Swift-Bonsai-2-GGUF/tree/a3bdac086bbb6b04d87d0108d18943b5f63868f7)
supplies merged packed models rather than original floating-point correction
factors. Dequantizing those files cannot recover the lost pre-quantization weights
or create a stronger teacher.

TokenGate's hybrid details matter for native design. A pre-gate Gated DeltaNet
state summarizes the full prompt and cannot be pruned by deleting token rows;
post-gate recurrent layers process the retained sequence. Its paper adapts Q/V
only at full-attention layers, leaving Gated DeltaNet unadapted. Gate scores,
retained original positions, attention bias, recurrent history and prefix/cache
invalidation therefore belong to a new execution profile. A smaller transformer
KV cache does not establish a smaller recurrent matrix state or compatible
checkpoint. Keep long-context retrieval, multi-turn edits and continuation in
held-out review before any general chat claim.

Fit reconstruction on disjoint calibration/development groups and freeze edits
before held-out reasoning, knowledge, instruction and creative-answer review.
Measure improved capability independently from preserving the original graph's
quality: an approximation that recovers baseline answers has not demonstrated
greater cognitive ability. None of these sources establishes all three of
lower useful-answer latency, lower actual-process memory and better Bonsai
held-out quality. Calibration/training cost remains a separately bounded task;
paper GPU workloads are outside the owner-laptop trial allowance.

### Hybrid recurrence, prefix caching and speculative decoding

| Reference | Useful question and boundary |
| --- | --- |
| [Gated Delta Networks](https://arxiv.org/abs/2412.06464v3) | Chunkwise algebra can parallelize prompt work, but reordered floats require complete logits/state and continuation acceptance. |
| [Sparse Prefix Caching](https://arxiv.org/abs/2605.05219v1) | Sparse checkpoints trade retained state for exact suffix recomputation in edited/branching histories. Append-only chat can first use the existing [latest prefix](native-rust-engine.md#latest-prefix-reuse). |
| [vLLM hybrid checkpoint planner/exporter](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/mamba/checkpoint.py) | Apache-2.0 policy/regression reference: publish a usable checkpoint only after both recurrent state and the complete pre-convolution window are written at a valid boundary. Allocation alone is insufficient. Existing sparse-checkpoint work can borrow these invariants and shared-prefix/divergent-suffix cases into Rust; Python serving infrastructure is outside scope. |
| [Exact speculative sampling](https://proceedings.mlr.press/v202/leviathan23a.html), [SuffixDecoding](https://arxiv.org/abs/2411.04975v3) | Proposals need conditional target verification and accepted-prefix KV/GDN/convolution recovery. Greedy agreement does not qualify the deployed sampler. |
| [KVBuffer](https://arxiv.org/abs/2605.19049v2) | Deferred state writes must charge factor reads, conversion, flush/materialization and pending convolution history; batch gains do not establish Bonsai batch-one benefit. |
| [Bonsai DFlash2 draft](https://huggingface.co/naklitechie/Qwen3.8-27B-DFlash2-ternary-bonsai2) | A compatible trained proposal needs exact target/adapter, tokenizer, feature and shared-head identities, native resource admission and full stochastic verification. Another Bonsai target does not establish Bonsai 2.5 compatibility. |
| [LookAtMyQuant Qwen3.5/3.8 runtime](https://github.com/ShinMegamiBoson/lookatmyquant/tree/51069235db259ea30d273ac87c20252b1a2c671c/runtime_mlx) (`51069235`), MIT, surveyed 2026-11-21 | Implements (a) deferred/folded accepted-prefix GDN/convolution replay inside the next verification block (`block_q35.py`, flushing on serial exit) to eliminate a redundant weight-streaming replay pass after partial rejection, and (b) self-calibrating adaptive break-even speculation gating (`drafter_q35.py`) that pauses drafting into short exact serial bursts when rolling `verify / serial` cost exceeds acceptance, paired with moving source-cursor n-gram continuation (`strategies/ngram_source_cursor.py`). Transferable to native Rust on `prism-inference`'s `--spec-type suffix` and batched verifier while preserving `generate_sampled_speculative_until` stochastic sampler/RNG parity and complete KV/GDN/conv rollback; excludes Apple MLX/Metal kernels, greedy-only `block_argmax_q35.py`, raw-Qwen 4-bit DSpine drafter (`1.02 GB`) and 96k draft shortlist. |

Tree/phrase/parallel proposals remain conditional on a useful verifier, compatible
published auxiliary and complete-cycle benefit. Smaller draft weights do not
establish runtime support or sampled-target preservation.

### Attention kernels and memory hierarchy

[FlashAttention](https://arxiv.org/abs/2205.14135), the [attention I/O theorem](https://proceedings.mlr.press/v235/saha24a.html)
and [PagedAttention](https://arxiv.org/abs/2309.06180) inform tiling, state lifetimes
and immutable sharing. Preserve the deployed FP16 probability boundary or declare
a different numerical profile. Hardware-specific GPU/RVV results do not forecast
NEON latency; low traffic does not prove low complete-task cost. Exact BF16 cache
codecs are not automatically FP16 or already-compressed K4/V4 codecs.

[Burritt's Ergo demonstration](https://burrittcenter.com/insights/ergo-on-a-16gb-laptop/)
combines storage read-ahead, selective expert reads and speculative verification.
It reports deterministic outputs on a different architecture without isolating
each change. For [Bonsai 3](bonsai-3-launch.md#screen-sparse-reads), prompt IDs
let us identify n-gram pages in advance. Wait for actual routing to group
expert reads across tokens. Keep the dense Bonsai 2.5 path unchanged.

### Approximation, quantization theory and numerical analysis

| Reference | Useful question and boundary |
| --- | --- |
| [TurboQuant](https://arxiv.org/abs/2504.19874v1), [KIVI](https://proceedings.mlr.press/v235/liu24bz.html) | Rotated/asymmetric KV quantization changes attention. The current [K4/V4 contract](quantized-kv.md) owns quality, resource and explicit FP16 recovery gates. |
| [DAMP](https://arxiv.org/abs/2608.27513v2), [low-bit recurrent updates](https://arxiv.org/abs/2610.15709v1) | Recurrent error is trajectory-dependent. Charge factors, scales, rounding state and complete checkpoint/rollback lifetimes; local MSE is insufficient. |
| [Certified sparse attention](https://arxiv.org/abs/2610.24991v1) | Per-call certificates need exact candidates, appropriate fresh randomness and a run-wide failure budget. Indexing/full-KV overhead remains charged; attention output bounds do not certify complete answers. |
| [QuIP#](https://arxiv.org/abs/2402.04396v2), [CoS-VQ](https://arxiv.org/abs/2610.37336v1), [YAQA](https://arxiv.org/abs/2505.22988v3) | New codebooks/rounding optimize stated objectives under assumptions. They are new-artifact research, not lossless PQ2/PTQ1 conversion or creative-quality guarantees. |
| [Goldberg](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html), [Higham](https://nhigham.com/wp-content/uploads/2023/10/high93s.pdf) | Reduction order, precision, FMA and range assumptions determine error bounds. Small logit error does not guarantee identical tokens near ties. |

Keep exact checkpoint reuse and suffix recomputation as the baseline. Revisit
approximate checkpoint omission only for a demonstrated need beyond the
capabilities of both exact paths on X1 or X2. Wide trees, low-rank/SVD caches and
learned sparse indexes require an attributed bottleneck and bounded native
benefit. Qualify the full quality and state behavior of each approximation
against exact restoration.

### 2026 mobile acceleration and speech

[Qualcomm's Adreno talk](https://www.iwocl.org/wp-content/uploads/IWOCL-2026-Wang-Llamacpp.pdf)
is a packed-layout and scheduling reference, subject to public Windows kernel
availability. [PowerBench](https://arxiv.org/html/2607.05475v2) and
[Sereno](https://www.usenix.org/conference/osdi26/presentation/xin) motivate
whole-task power and foreground-responsiveness measurement. Phone/GPU results
and private assembly do not establish supported Windows Bonsai placement.

[Qwen3-TTS](https://arxiv.org/abs/2601.15621) separates talker, residual predictor
and codec rates. Stage fusion or RVQ speculation must retain voice identity,
accepted-prefix state, bounded scratch and cancellation. Model-family similarity
does not establish compatible streaming ASR state or artifact support. The
[speech measurement contract](performance-expectations.md#q4-speech-resource-comparison)
requires real-device audio observations and qualified independent audio-capable
agent assessment of residual perceptual criteria.

### 2026 systems, measurement and output-budget work

[Roofline](https://escholarship.org/uc/item/5tz795vq), [ProfInfer](https://proceedings.mlsys.org/paper_files/paper/2026/hash/03dbc11a22e79cd38bea53cf518c2371-Abstract-Conference.html)
and [MLPerf Client](https://mlcommons.org/benchmarks/client/) inform attribution,
separate TTFT/decode and workload/quality controls. Use Runner's
[measurement protocol](performance-expectations.md#measurement-and-comparison).
Windows instrumentation, phase coordination and polling costs need native evidence.

Length predictors, trained budget tokens and multi-candidate stopping alter work
or answers; treat them as [output-budget experiments](inference-defaults.md#output-budget-experiments),
including predictor/extra-prefill cost and useful-answer quality. Fewer tokens do
not prove faster or better completed tasks.

### November 2026 Qwen3.8-27B capability and hybrid-architecture survey

Surveyed 2026-11-22 beyond [screening ledger `#1`–`#51`](#august-to-november-2026-screening-ledger). These entries capture transferable Qwen3.8-27B capability mechanisms (late October–November 2026 preprints, community releases, and older pure-win inference methods) without qualifying defaults, changing Bonsai's packed ternary base or importing Python pipelines.

#### Decoding, samplers and test-time scaling

| Reference | Mechanism and Bonsai transfer boundary |
| --- | --- |
| [TempQuant](https://arxiv.org/abs/2611.22128) (**paper**, Athmaram et al., Nov 2026) | Quantization systematically warms/flattens next-token distributions relative to BF16 teachers; static or per-step `temperature`/`top_p` recalibration aligns quantized distributions without weight changes. Pure-Rust offline logit fitters (`fit_tempquant_temperature`, `fit_tempquant_top_p`) live in `tools/bonsai/src/calibration_metrics.rs`; deployed `T=1`, `top_p=0.95`, `top_k=20` sampler remains unchanged pending `U6`. |
| [DeepConf](https://arxiv.org/abs/2508.15260) (**paper**, Fu et al.) | Sliding-window top-k token logprob confidence (`C_i = -(1/k) sum log P(j)`) prunes weak reasoning branches online via a warmup quantile cutoff (`s_tau`) and weights surviving traces for consensus. Pure-Rust window tracker and consensus vote (`DeepConfWindowTracker`, `deepconf_warmup_threshold`, `deepconf_weighted_vote`) live in `calibration_metrics.rs`; serving consumption requires per-token logprobs from Prism SSE plus independent `Q1`/`U6` evaluation. |
| [Recursive Self-Aggregation (RSA)](https://arxiv.org/abs/2509.26626) (**paper**, Venkatraman et al.) | Iteratively synthesizes/refines small candidate populations (`2`–`4` traces across `1`–`2` rounds) on open-ended prose, planning and code where final-answer voting fails. Candidate upgrade/arm alongside sequential 3-stage [Extra effort](inference-defaults.md#experimental-extra-effort-mode) inside equal-resource controls. |
| [Architectural Sampling](https://arxiv.org/abs/2610.01687) (**paper**, Singh et al., Oct 2026) | Varies reused decoder blocks across parallel VLM rollouts to avoid lexical collapse and raise `pass@k` without new weights. Requires a separate Prism execution/KV-state profile and matched-resource laptop checks before transfer. |
| [`rawmodels/Qwen3.8-27B-antislop`](https://huggingface.co/rawmodels/Qwen3.8-27B-antislop) (**report**) | GRPO/preference anti-slop prose tuning and decode-time cliché suppression for creative writing. Decode-time n-gram downweighting remains an unqualified opt-in [output-budget experiment](inference-defaults.md#output-budget-experiments), keeping default penalties zero/one. |

#### Hybrid Gated DeltaNet, full-attention and multimodal efficiency

| Reference | Mechanism and Bonsai transfer boundary |
| --- | --- |
| [GateSight](https://arxiv.org/abs/2610.14754) (**paper**, Li et al., Oct 2026 — tested on `Qwen3.8-27B`) | Tiny per-head MLP scores native prefill GDN write gates, decay rates and write magnitudes for query-agnostic full-attention KV eviction. Compounds multiplicatively with [K4/V4 `rsq4`](quantized-kv.md) as a separate approximate KV profile requiring trained gate scorers, rollback isolation and retrieval/creative parity. |
| [Who Asks, Who Answers](https://arxiv.org/abs/2611.01909) (**paper**, Zeng et al., Nov 2026) | Encode–Address circuit in hybrid Qwen/Granite models: GDN builds the retrieval query ("asks") while softmax full attention executes the lookup ("answers"). Reinforces completing `P1` (`prism.hadamard.gdn_v_grouped`) to unlock `ssm_out` LoRA/editing sites and protecting full-attention retrieval heads under `K1`/`U3` eviction or K4/V3 compression. |
| [Lost in Rounding](https://arxiv.org/abs/2611.12127) (**paper**, Weng et al., Nov 2026) | Standard Round-to-Nearest (RTN) `bf16` recurrent state induces longer reasoning (`1.07x`–`1.27x`) and cap hits in GDN/Mamba-2 hybrids; Stochastic Rounding (SR) recovers FP32-like accuracy/length. Mandates SR (never RTN) for any future 16-bit GDN checkpoint or NPU/GPU recurrent compression around Bonsai's `149.625 MiB` FP32 state. |
| [iS-KV](https://arxiv.org/abs/2610.02815), [AbridgeKV](https://arxiv.org/abs/2610.20641) (**papers**, Oct 2026) | Training-free online block-incremental SVD for long-CoT KV (`iS-KV`) and trained pause-token KV folding of finished reasoning blocks (`AbridgeKV`). Separate long-CoT approximation lanes requiring distinct arithmetic/artifact contracts. |
| [VisionWeave](https://arxiv.org/abs/2610.07987) (**paper**, Feng et al., Oct 2026 — evaluated on `Qwen3.8-27B`) | Gated spatial pooler + granularity router inside shared MRoPE cutting visual tokens ~43% (~2.3× VLM throughput at ~98.9% accuracy). Requires compatible trained projector weights and native Rust MRoPE/router support before `mmproj` adoption. |

#### Qwen3.8-27B adapters, surgical abliteration, weight editing and low-bit recovery

| Reference | Mechanism and Bonsai transfer boundary |
| --- | --- |
| [`harness-hub/Qwen3.8-27B-pi-adapted`](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted), `opencode-adapted`, `hermes-adapted`, `Qwen3.8-27B-super-adapter` (**implementation** / **report**, Nov 2026) | Native clean rank-32 (merged rank-96) RL LoRAs on `q/k/v/o` + `gate/up/down` matching `xhigh` accuracy with Thinking OFF (~4.5× fewer tokens on coding/agent harnesses). Candidate clean donor source avoiding DaisyRose's BF16 1-ULP noise floor (`~82%` bulk energy) for `npu-friendly` projection, pending revision/license verification and `DR-G2` screening. |
| [`DreamFast/Qwen-3.8-27b-abliterlitics`](https://huggingface.co/DreamFast/Qwen-3.8-27b-abliterlitics), [`Heretic`](https://github.com/p-e-w/heretic), [`wangzhang/Qwen3.8-27B-abliterated`](https://huggingface.co/wangzhang/Qwen3.8-27B-abliterated) (**report** / **implementation**, Oct–Nov 2026) | Forensic audits show uniform all-layer refusal subtraction harms Qwen3.8-27B self-correction loops; in-band mid-to-late edits (~layers `20`–`47`), Heretic minimum-KL TPE optimization (Python algorithm reference only), or iterative LoRA self-distillation preserve capability. `bonsai-tools adapter-edit` now supports `layerMin`/`layerMax`/`familyScales`/`layerGains` (`linear-a-band-magnitude-edit-v1`) for pure-Rust per-band Orca audits. |
| [CANS](https://arxiv.org/abs/2610.35530), [Depth-Aware Steering via Attention Residuals](https://arxiv.org/abs/2611.21655), [Selective-RL](https://arxiv.org/abs/2610.08659), [Off-Policy Merging](https://arxiv.org/abs/2610.05872), [LS-LoRA](https://arxiv.org/abs/2610.11620), [AlphaEdit](https://arxiv.org/abs/2410.02355) / [repro](https://arxiv.org/abs/2606.26783) (**papers**) | Closed-form MMLU/BBH-constrained FFN neuron scaling (`CANS`), depth-weighted steering via Attention Residuals, VLM-safe RL direction isolation (`Selective-RL` to keep `mmproj` intact during `DR-G2`/`DR-W1`), cosine-similarity layer selection (`LS-LoRA`), null-space edit projection (`AlphaEdit`), and off-policy merging retention. `lora-diff-audit` `edit-adapter` now supports explicit `layerGains` alongside `familyScales` and depth tapers. |
| [`barozp/Qwen3.8-27B-Opus-Distill`](https://huggingface.co/barozp/Qwen3.8-27B-Opus-Distill), [`r0b0tlab/qwen3.8-max-distillation-50k`](https://huggingface.co/datasets/r0b0tlab/qwen3.8-max-distillation-50k) (**report**) | Frontier creative-prose and reasoning distillations for Qwen3.8-27B, better aligned with creative writing/brainstorming than coding-only RL donors; requires license/revision audit and `DR-G2` screening. |
| [OnQ](https://arxiv.org/abs/2610.29378), [OnlineQAT](https://arxiv.org/abs/2610.09346), [`nvidia/Qwen3.8-27B-NVFP4-QAD`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD), [Recover-LoRA](https://arxiv.org/abs/2510.08600) / [2-bit](https://arxiv.org/abs/2606.04238), [SVDQuant](https://arxiv.org/abs/2411.05007), [RoleQ](https://arxiv.org/abs/2610.21808) (**papers** / **report**, Oct–Nov 2026) | Student on-policy reverse/dynamic-KL distillation (`OnQ`, `OnlineQAT`, `QAD`), FP16 quantization-residual LoRAs matching `MultiRankAdapter` geometry (`Recover-LoRA`, `SVDQuant`), and role-aligned ternary scales (`RoleQ`). **Critical Swift caveat:** naive `W_Qwen3.8 - dequant(W_Swift)` would partially cancel Swift's merged anti-overthinking edit; any residual adapter on immutable `Swift-Bonsai-2` must fit against Swift's own rollouts (`OnQ`/`Recover-LoRA`) or project orthogonal to Swift's overthinking subspace. |
| [`nari-labs/Qwen3.8-27B-NariQ-GGUF`](https://huggingface.co/nari-labs/Qwen3.8-27B-NariQ-GGUF) (`17886395feb8a752b5ca5f02ad0c25543950915e`, Apache-2.0) | 16-band Viterbi trellis quantization (`2.0bpw` with `embed_bands = 16`, `2.5bpw`, `3.0bpw`) wired strictly opt-in alongside `MultiRankAdapter` (DaisyRose) and Prism `K4/V4` (`rsq4`), excluding Orca `abliterate_lora`, GPU/NPU offload, and `mmproj`. Keeps `Swift-Bonsai-2-PQ2_0` + Orca default unchanged; native launch remains gated (`NARIQ_TRELLIS_RELEASE = None`) pending release bundle and matched X1/X2 qualification. |

#### Speculative decoding, KV-free context and confirmed low-ROI controls

| Reference | Mechanism and Bonsai transfer boundary |
| --- | --- |
| [DSpine](https://arxiv.org/abs/2609.36173), [`tencent/Qwen3.8-27B-DSpine-b16`](https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16) (**paper** / Apache-2.0 **implementation**) | 5-layer block-16 parallel drafter with adjacent causal injection outperforming DFlash2 acceptance/throughput on code and math. Conditional under `F1` only with a compact ternary/Bonsai-compatible checkpoint, feature-tap contract, admitted RAM and stochastic target verification. |
| Native `Qwen3.8-27B` MTP (`draft-mtp`), [Test-Time Speculation (TTS)](https://arxiv.org/abs/2605.09329) (**paper**) | Compact native Multi-Token Prediction predictor path (much smaller than 4.2B `nvidia/Qwen3.5-4B-Qwen3.8-27B-Draft`) paired with online target-feedback draft adaptation over long sequences. Requires verified MTP tensor extraction, Prism consumer support and stochastic verification under `F1`. |
| [Doc-to-LoRA](https://arxiv.org/abs/2602.15902) (**paper**, Sakana AI) | Single-forward-pass hypernetwork internalizing long reference documents or story bibles into a temporary LoRA without KV cache consumption. Conditional long-term complement to [writing context](../PLAN.md#writing-context) once Qwen3.8 hypernetwork weights and Rust adapter streaming exist. |
| **Negative / low-ROI:** [Dynamic Evaluation on Hybrid Models](https://arxiv.org/abs/2610.33025) (**paper**, Oct 2026); RTN `bf16` GDN (`2611.12127`); unaudited all-layer abliteration (`Abliterlitics`) | Gradient test-time training yields `<1%` loss improvement on `Qwen3.8-27B` / `Qwen3.5-4B` because GDN recurrence already performs rapid in-context adaptation: exclude gradient TTT from laptop/CI budgets. Avoid RTN 16-bit GDN state compression and unaudited uniform refusal subtraction. |
| **Negative core / transferable controls:** [FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All You Have](https://arxiv.org/abs/2609.37693v1) (**paper**, Mazumder/Calotoiu/Hoefler, ETH Zurich, Sep 2026) | Core Ozaki II `FP64` emulation (`P_M > K * 2^107`) is no-go on Snapdragon X1/X2: no FP4/FP6/FP8 tensor units exist, Oryon NEON `SDOT`/`I8MM` (`<= 16x` FP64 peak) cannot beat native ARM64 `FP64` against the `Q >= 16` INT8 lower bound, and `M = 1` decode / skinny prefill violate Sections VIII-A/VIII-B. Only four engineering controls transfer and are wired locally in Prism (pending hosted CI and physical X1/X2 device qualification): (1) `bonsai-ternary::ExactDotBounds` & `Tl1BlockLut::certify_bounds`, (2) CPU + Adreno Vulkan adversarial accumulator-ceiling parity tests (`-32_768`, `+524_288`, `+-2^24`), (3) Adreno `32tok` `RowBanded(8)` L2 tile swizzling (`banded_tile_coords`), and (4) `adreno_live.rs` interleaved verification-gated paired-ratio benchmarking. |

### Runtime residual steering and surgical abliteration (2025–2026)

This literature grounds Runner's active
[residual steering contract](residual-steering.md) (`prism.residual_steering.v2`,
`SB2STR02`) and keeps weight-space low-rank edits strictly as a Phase 3 fallback.

| Reference | Label & Mechanism | Runner adoption boundary |
| --- | --- | --- |
| [Abliteration Is Not a Scalpel](https://arxiv.org/abs/2607.17427) (`arXiv:2607.17427`) | **Paper:** Shows naive global refusal subtraction damages unrelated representations, syntax, and capability features when target and benign subspaces overlap. | Motivates biprojection, surgical mid-late layer bands (`24–47` / `40–63`), and half-space gating in `SB2STR02` rather than unconditional all-layer subtraction. |
| [Is Abliteration Getting Harder? Not Uniformly](https://arxiv.org/abs/2611.17846) (`arXiv:2611.17846`) | **Paper:** Evaluates newer models including Qwen3.8-27B and compares directional abliteration against Heretic-style Adaptive Refusal Abliteration (ARA) / low-rank weight tuning tradeoffs. | Retains runtime steering as primary (zero weight edits, bit-exact `0.0` bypass) while reserving `W9` low-rank `npu-friendly` LoRA (`weight-patch`) strictly as Phase 3 fallback. |
| [Concept Cones](https://arxiv.org/abs/2502.17420) (`arXiv:2502.17420`) | **Paper:** Multi-dimensional polyhedral refusal/trait cones (`k > 1` orthonormal directions) capture behaviors that no single rank-1 vector spans. | Adopted as `k = 1..=4` Jacobi SVD multi-direction extraction per layer in `bonsai-tools steering-extract` and `SB2STR02`. |
| [Gabliteration](https://arxiv.org/abs/2512.18901) (`arXiv:2512.18901`) & Grimjim MPOA | **Paper** / **Implementation:** Orthogonalized multi-direction projection (MPOA / Gabliteration) preserves capability geometry while suppressing target traits. | Biprojection and orthonormalized `k = 1..=4` cones implemented in pure Rust; no Python extraction scripts or weight-merging pipelines imported. |
| [AlphaSteer](https://arxiv.org/abs/2506.07022) (`arXiv:2506.07022`) | **Paper:** Null-space-constrained steering via Tikhonov-regularized preserve covariance `(H_preserve^T H_preserve + ridge * I)` protects benign capabilities from steering drift. | Adopted in `steering-extract` (`AlphaSteer` ridge projection) alongside existing `weight-patch` `nullSpacePreserveRidge`. |
| [CAST](https://arxiv.org/abs/2409.05907) (`arXiv:2409.05907`), GAPS, & Adaptive Withdrawal | **Paper** / **Report:** Conditional Activation Steering (`CAST`), gated activation-projected steering (`GAPS`), and early-token Adaptive Withdrawal restrict intervention to matching contexts and decision-window tokens. | `SB2STR02` encodes half-space rectification `max(0, y · d - tau)` (`0.0` KL on benign tokens), optional CAST detector gate, and optional Adaptive Withdrawal token window. |
| [`AtomicChat/Ternary-Bonsai-2.5-27B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Ternary-Bonsai-2.5-27B-Uncensored-GGUF) & [`dealignai/Bonsai-2.5-27B-UNCENSORED-GGUF`](https://huggingface.co/dealignai/Bonsai-2.5-27B-UNCENSORED-GGUF) | **Implementation** / **Report:** Community in-place ternary GGUF edits baking abliteration directly into packed base weights. | **Explicit no-go:** Breaks Runner's immutable-GGUF invariant, invalidates verified base digests/caches, duplicates `~6–7 GiB` storage, and lacks runtime toggle or `0.0` parity. |

### Conditional learned corpus retrieval

[Apple's learned retrieval](https://machinelearning.apple.com/research/faster-retrieval)
and its [paper](https://arxiv.org/html/2603.08001v3) are leads only after corpus
retrieval demonstrates a need for embeddings and vector search becomes a measured
bottleneck. For a large, stable corpus and representative queries, KeyNet maps
query vectors before an existing index; SupportNet is a separate cluster-routing
candidate. Neither is an active dependency, runtime integration or device trial.

If that future corpus-retrieval lane justifies an IVF or cluster-partitioned
vector index (including centroid partitions paired with a router such as
SupportNet), [SuperEMeans](https://www.lkuffo.com/superemeans/) (**report**,
Leonardo Kuffo, 2026-11-17) is the primary centroid-clustering reference. It
fuses [SuperKMeans](https://arxiv.org/abs/2603.20009) (**paper**, 2026-03-20:
high-dimensional pruning during assignment and early termination by recall)
with [e-means](https://arxiv.org/abs/2611.09501) (**paper**, 2026-11-06:
mini-batch exponential moving average centroid updates, decay/batch-size
scaling laws and periodic dead-cluster revival converging in 2–5 epochs instead
of 10–25 Lloyd iterations), with an inspectable MIT-licensed C++/Python
**implementation** at [`cwida/SuperKMeans`](https://github.com/cwida/SuperKMeans)
(surveyed `main` revision `50ee8caacda2cdea381bdf6451636bddf506f45d`). The
report also notes quantized-vector clustering
([arXiv:2608.14648](https://arxiv.org/abs/2608.14648)) as a related direction.

SuperEMeans carries explicit algorithmic, hardware and ownership limits:

- **Cluster balance versus WCSS:** Mini-batch EMA updates can leave bloated
  clusters in high-density query regions, reaching lower WCSS and slightly
  higher recall@100 at a fixed 1% probed-centroid ratio while scanning 10–20%
  more vectors per query than 10-iteration Lloyd's k-means (on 10M 1024D Cohere
  embeddings, matching scanned-vector count leaves e-means behind Lloyd's
  recall/scan tradeoff). Raising the dead-cluster revival threshold from `0.1`
  to `0.3` of mean batch usage narrowed that Cohere scan penalty from `1.20x`
  to `1.06x` with a small recall tradeoff; hierarchical k-means also interacted
  poorly with e-means in the report's baseline setup. Qualify actual query-time
  scanned-vector latency and cluster balance alongside recall, not WCSS or
  fixed-probe recall alone.
- **Scale and hardware boundary:** Reported speedups (`1.8x` over base e-means
  at 2 epochs and `3.0x`–`3.2x` at 5 epochs; ~`7.7x`–`8.5x` over 10-iteration
  Lloyd's) come from a 16-core AMD Zen 5 server (`128 GB` RAM) over 5M–10M
  embeddings (`27–40 GB`). Neither server x86 throughput nor multi-million-vector
  indexing establishes Snapdragon X1/X2 Windows ARM64 laptop benefit.
- **Rust-only implementation boundary:** `cwida/SuperKMeans` is C++ with Python
  bindings and serves as an algorithm reference only, not a dependency, C++
  import or Python helper under the [language policy](../AGENTS.md#tooling-languages).
  Any future local index builder belongs in native Rust (ARM64 NEON plus scalar
  fallback), charging full index-build time, memory and exact-scan fallback.
- **Non-applicable project areas:** High-dimensional embedding clustering does
  not apply to Bonsai's fixed 1D scalar symmetric Gaussian Lloyd-Max KV tables
  ([quantized KV](quantized-kv.md#scope-and-algorithm)), pretrained Mimi/Qwen3-TTS
  RVQ exact nearest-centroid inference lookup, immutable packed ternary weights
  (`PQ2`/`PTQ1`), low-dimensional Hessian-weighted weight-VQ research or the
  initial embedding-free [writing-context](../PLAN.md#writing-context) packet
  milestone. Any hypothetical future cluster-indexed sparse KV attention would
  separately need incremental per-token maintenance, bounded attention-error
  controls and Snapdragon latency evidence.

Applicability depends on exact corpus, chunking, encoder, clustering-parameter
and learned-model identities, with invalidation or requalification after
changes. Original-query candidate scoring and ordinary exact-scan/retrieval
fallback remain required. Top-1 recovery does not establish passage relevance
or complete scene-packet quality: evaluation must cover multiple useful
passages and complete-task latency. Offline training, centroid/index building,
exact-target generation, vectors/index and auxiliary weights all count toward
native Windows ARM64 time and shared-memory budgets. GPU/batched and server-CPU
results supply no Snapdragon benefit or generation/attention shortcut.

### Native application and writing references

These sources support the [native UI contract](ui-architecture.md) and
[transcript/draft bounds](streaming-resources.md#native-chat-and-transcript).
They describe candidate improvements, not available controls or accepted device
behavior. Existing conversation branches, layout caches and IME handling remain
the starting point.

| Reference | Useful idea and adoption boundary |
| --- | --- |
| [hello_egui virtual list](https://github.com/lucasmerlin/hello_egui/tree/main/crates/egui_virtual_list) — MIT | Rust implementation reference for lazy variable-height measurements, bounded layout work per frame and preserving the first visible item/fraction after resize. Extend existing transcript caching/culling while retaining exact Find targets, selection, streaming and width/DPI/font invalidation; review egui-version compatibility before using the crate. |
| [Ferrite undo history](https://github.com/OlaProeis/Ferrite/blob/master/src/editor/ferrite/history.rs) — MIT | Operation-based insert/delete history and atomic replacement groups could reduce duplicated draft snapshots and deepen undo. Borrow focused editor/IME regression cases; enforce a byte budget as well as a group count and preserve oversized-edit rejection, cursor/selection and atomic IME replacement. Whole-editor adoption is not selected. |
| [similar](https://github.com/mitsuhiko/similar) — Apache-2.0 | Rust dependency candidate for word, character and grapheme diffs between regenerated replies or alternate drafts. Bound background comparison work and preserve exact original versions; visual differences are presentation, not automatic branch merging or proof of improved writing. |
| [Spindle](https://github.com/VerifiedOrganic/spindle) — MIT | Product/data-model reference for scene packets containing characters, world rules, summaries and unresolved narrative promises, with proposed canon changes reviewed before acceptance. A small local native Rust feature can borrow this organization without its broad MCP tool surface or web console. Machine-derived facts need explicit user acceptance and branch/source provenance. |
| [SillyTavern world info](https://github.com/SillyTavern/SillyTavern-Docs/blob/main/Usage/worldinfo.md) and [implementation](https://github.com/SillyTavern/SillyTavern/blob/release/public/scripts/world-info.js) — AGPL-3.0 implementation | Design reference for keyword activation, deterministic priority and bounded story-card selection. Explain included/excluded cards, allow explicit user control and keep canonical broker token counting authoritative. No AGPL code/dependency adoption or web UI is selected; a native Rust design needs its own license/provenance review and does not imply recursive/random activation. |
| [uiautomation-rs](https://github.com/leexgone/uiautomation-rs) — Apache-2.0 | Rust acceptance-tool candidate for the actual Windows UI Automation tree: process-filtered controls, supported patterns, focus and property changes. Complement egui tests with installed-app checks; UIA alone does not establish actual Narrator announcements, system IME, high-contrast or scaling behavior. Script the desktop and check captures against independent fixtures or use capable agent adjudication under the [validation gate](validation.md#mechanical-and-agent-decidable-gates). |
| [cosmic-text](https://github.com/pop-os/cosmic-text) — MIT/Apache-2.0 | Native Rust test/design reference for multilingual editing, bidi selection and complex-script layout. Adapt representative insert/delete round trips while retaining byte/character/grapheme distinctions. Test ideas do not require replacing egui's text engine or establish its accessibility parity. |

Story packets and context cards are a proposed feature, not implicit permission
to extract canon, rewrite history, trim the draft or send new requests. They need
bounded storage, explicit inclusion controls, exact prompt provenance and
branch/edit invalidation under the existing conversation-saving preference.
Larger context windows do not by themselves provide reliable story memory.

### Speech and creative review references

These sources support [speech measurement](performance-expectations.md#q4-speech-resource-comparison)
and [sample/resource conservation](streaming-resources.md). They do not replace
qualified independent agent assessment of complete audio or answers for residual
rubric criteria.

| Reference | Useful idea and adoption boundary |
| --- | --- |
| [Vocello Qwen tone guide](https://github.com/PowerBeef/Vocello/blob/main/docs/qwen_tone.md#pauses-in-the-spoken-text) | Implementation-author guidance: ordinary punctuation and paragraph breaks cue pauses; repeated spaces, ellipses and unsupported SSML do not provide reliable explicit timing. Preserve live paragraph separators and prefer complete clauses when a bounded request must split. These are text-planning choices, with actual-model pacing and listening acceptance still required. |
| [Qwen3-TTS Streaming Wyoming](https://github.com/MvRens/Qwen3-TTS-streaming-wyoming/blob/main/README.md) and [MLX Swift Qwen3-TTS](https://github.com/hamptus/mlx-swift-qwen3-tts) | Implementation references for short Hann edge fades and text-chunk blending. Runner uses its own duration-preserving ramps at independently synthesized segment edges, with bounded tail storage; it does not overlap words or smooth the already stateful codec's internal callbacks. Sample conservation and zero endpoints do not establish audible prosody or eliminate synthesis starvation. No upstream runtime or source is imported. |
| [ebur128](https://github.com/sdroege/ebur128) — MIT | Rust analysis candidate for integrated/short-term loudness, range and true peak in speech review packets. Loudness-matched listening copies can reduce level bias; retain original PCM and record presentation changes separately from numerical output. Loudness metrics establish neither intelligibility nor voice identity/quality. |
| [Earshot](https://github.com/pykeio/earshot) — MIT/Apache-2.0 | Pure Rust voice-detection candidate consuming 256-sample frames at 16 kHz. Compare speech-aware cut ranking/hysteresis with the existing RMS chooser under the same recognizer limit, full PCM coverage, EOF/tail and cancellation rules. Do not import default silence trimming or assume better boundary-word accuracy without a declared comparison. |
| [Longform Writing Bench](https://github.com/EQ-bench/longform-writing-bench) — README declares MIT | Rubric/test-design reference separating chapter prose from whole-story consistency, with positive and negative criteria. Adapt a small held-out packet to objective checks and independent blinded agent review against a frozen rubric under the [validation gate](validation.md#mechanical-and-agent-decidable-gates). Its Python harness, automatic judge and full eight-chapter workload are not adopted; a local adaptation is not leaderboard-equivalent. |
| [qwentts.cpp](https://github.com/ServeurpersoCom/qwentts.cpp) (`5916bf7c`..`f1a69247`) — MIT | Reference TTS/codec/speaker optimizations: dyadic `1 -> 2 -> 4 -> 8` codec streaming chunk ramp (minimal 80 ms TTFA with amortized steady-state conv throughput), pre-folded `SnakeBeta` (`a`, `1/b`), pre-permuted `[IC, K*OC]` `CausalTransConv1d` via `col2im_1d`, lazy Mimi encoder loading, and FNV-1a keyed `CodecStateSnap` restore. |
| [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) (`4d7c1cce`..`adfc5021`) — MIT | Reference ASR/decoder optimizations: Win32 `MapViewOfFile` + `PrefetchVirtualMemory` zero-copy GGUF mapping, zero-copy adjacent `gate+up` weight aliasing, `slice_last_before_ffn` on the final prefill block, bounded `kConvChunkGroup` CNN scratch reuse, and `trim_repetition_at_budget_stop`. |
| [ignis `crates/speech`](https://github.com/gpillon/ignis/tree/main/crates/speech) (`19b23fc4`) — Apache-2.0 | Pure-Rust CPU Qwen3-ASR architecture reference: ARM64 `SDOT`/`I8MM` kernels (`Q8_0`/`Q4_K × Q8_K` + 8-row `BlockQ4Kx8` repack), low-overhead spin-then-park `AtomicUsize` pool (caller as worker 0), mixed `Q4_K_M` decoder + `Q8_0` encoder quant, incremental 8s `cu_seqlens` live-mic prefill, short-clip `Languages:` system-prompt hint, and Silero VAD (`snakers4/silero-vad`, MIT). |
| [moshi `moshi-core`](https://github.com/kyutai-labs/moshi/tree/main/rust/moshi-core) (`e6a55d27`) — Apache-2.0 | Pure-Rust streaming Mimi neural audio codec reference for causal conv padding/overlap state and bounded transformer KV ring buffers. |

Upstream reuse and oracle independence note: Runner and Prism share Apache-2.0 with compatible permissive upstream sources (Apache-2.0 or MIT, retaining required attribution and notices per [licensing.md](licensing.md#external-engines)), so clean-room reimplementation is not required. Test-only reference oracles (`prism-inference/tests/upstream_prism/reference_*.rs`) remain separate from production Prism code solely so conformance checks cannot share engine bugs, not as a clean-room barrier against upstream. Production speech and runtime crates (`speech-tts`, `speech-asr`, `prism-inference` runtime) may directly port or adapt permissive hardware-native SIMD, memory mapping, or DSP implementations from license-compatible upstreams, provided changes retain required notices, update the declared `ARITHMETIC_IDENTITY` (where float rounding changes), and pass stagewise `fp64`/teacher-forced/WER/listening acceptance.

Implementation status (2026-11-15): The Tier 2 `qwentts.cpp`, `transcribe.cpp`, `ignis`, and `moshi-core` mechanisms above — plus `bonsai-audio` sub-band adaptive VAD / pause boundary segmentation, `bonsai-windows-process` ARM64 `SDOT`/`I8MM`, `MappedFile`, and spin-park `RowWorkerPool`, and `prism-inference` direct 8-lane packed `kquants::dot` — have been wired into Rust source with unit parity tests under `rust-tts-sdot-i8mm-v3-f16-kv-snake-rfft` and `rust-asr-sdot-i8mm-v3-f16-kv-minimax-gelu`. Compiled CI, actual-model WER/listening acceptance, and Snapdragon X1/X2 device benchmarks remain pending.

### Reliability and distribution references

These sources inform [validation](validation.md), [file publication](sandboxing.md#files-locks-and-publication)
and [portable updates](releases.md#update-and-remove). Existing ownership,
verified-artifact and recovery contracts remain authoritative.

| Reference | Useful idea and adoption boundary |
| --- | --- |
| [tough](https://github.com/awslabs/tough) — MIT/Apache-2.0 | Rust TUF implementation/reference for signed, expiring update metadata and trusted-root rotation. Extending update authenticity beyond hashes needs a deliberate publisher/key lifecycle, offline/clock policy, rollback/freeze controls and recovery design; this source does not install a new update trust scheme. |
| [Codex no-reparse directory handling](https://github.com/openai/codex/blob/main/codex-rs/windows-sandbox-rs/src/no_reparse_dir.rs) — Apache-2.0 | Independent Rust review/regression reference for `NtCreateFile`/`OBJ_DONT_REPARSE`, retained ancestor handles and guards against directory reparse conversion. Compare sharing/rename semantics with existing artifact/update protections. Its full sandbox/account/network architecture does not replace Runner's selected containment. |
| [Shuttle](https://github.com/awslabs/shuttle) — Apache-2.0 | Rust test-tool candidate for controlled randomized thread schedules and deterministic failure replay in small cancellation, ownership and shutdown components. Complement existing scheduler simulations; wrappers must cover the operations under test, and a passing randomized run is not exhaustive correctness or real Windows process-lifetime acceptance. |

## Turning a lead into an experiment

1. Identify the usability need or bottleneck and missing evidence; check existing
   Runner/Prism consumers before selecting a mechanism.
2. For numerical changes, declare numerical/state identity: exact bytes/integers,
   reordered floats with tolerances, distribution-preserving sampling or explicit approximation.
   Pin source/license, artifacts, adapter, checkpoint and complete resource costs.
3. Keep language-model kernels in Prism and Runner speech/application/validation
   changes in their owning Rust components, preserving policy and native UI. Qualify relevant tails,
   generic PQ2 `+2`, i8 `-128`, continuation, edits, restore, cancellation and failed
   commit using independent controls. Application changes retain accessibility,
   bounded storage/work, exact user text and no automatic request replay.
4. Apply [promotion criteria](validation.md#promotion-criteria),
   [measurement requirements](performance-expectations.md#measurement-and-comparison)
   and [evidence retention](validation.md#evidence-retention). Include application
   delivery and speech costs; put outstanding work in PLAN.

## Keeping the register current

Keep only sources serving a current design decision or selected research question.
Pin the version/revision when adopting a source, retain its assumptions and
applicability limits, and verify mutable claims before use. Remove completed
review diaries and superseded trial summaries; keep useful numerical contracts
in their owning topics and outstanding work in PLAN.
