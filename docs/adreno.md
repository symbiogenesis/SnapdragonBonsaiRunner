# Adreno GPU contracts and OpenCL feasibility

Native Windows ARM64 Adreno GPU inference is unqualified on X1/X2. The current
Rust runtime uses CPU inference with the separate [X2 Hexagon development
default](hexagon.md); that NPU path establishes no GPU support.
[PLAN.md](../PLAN.md#adreno-vulkan) owns outstanding work. The shared
[profile policy](hardware-capabilities.md#automatic-profile-selection) governs selection,
admission, state transitions and promotion for both Vulkan and OpenCL.

## Backend and device boundaries

The historical publisher C++ Vulkan backend supplies source references for
independent Rust GPU work. Current [Bonsai 2.5 PQ2 and PTQ1](model-selection.md#default-native-model-representations)
qualify separately. The [backend audit][prism-audit] identifies packed scalar,
coopmat1 and integer-dot paths. Device execution requires its own evidence.

| Repository fact | Execution boundary |
| --- | --- |
| [Rust release lock](../config/prism-inference.lock.json) | CPU inference, separate X2 Hexagon policy, and opt-in `--placement vulkan`/`composite` under the reviewed runtime gate. Adreno acceptance remains open. |
| [Original Swift assessment lock](../config/swift-assessment.lock.json) | Historical 6.71 GiB PQ2 and its matching `win-cpu-arm64` publisher engine. Replay uses the original revision. |
| Historical [publisher baseline build][publisher-baseline] and [overlay build][overlay] | The CPU recipes disable Vulkan and OpenCL. |
| Qwen reference [server policy](../tools/bonsai/src/server.rs) | The separate planned CPU reference uses `--gpu-layers 0` and `--device none`, with KV and operation offload disabled. |
| Rust [Doctor](hardware-capabilities.md#host-inventory) reports GPU identity/driver | Inventory does not establish loader/ICD, API features, kernels or budgets |

Explicit Vulkan uses the pinned whole-graph executor with FP16 KV and text-only
inputs. Runner requires its `adreno-vulkan-batched-v1:<sha256>` startup identity.
Both explicit accelerator profiles reject an effective CPU startup observation.
The pinned Vulkan graph uses its fixed sampler. A Vulkan readiness response
that advertises per-request cognitive controls fails broker startup.
Desktop and source chat disable Win32k system calls in native containment. The
direct development broker also disables them through its headless process
profile. Both serving routes need their own ICD access proof. The graphics
probe has a separate mitigation policy.

The owner-operated [sandbox qualification workflow](../.github/workflows/sandbox-qualification.yml)
offers `vulkan-serving-access-v1` with the `snapdragon` target. Its prebuilt
fixtures observe Vulkan instance and compute-adapter enumeration under each
launch policy, record the failure stage when available, and confirm Win32k
denial and worker Job teardown. The workload estimates 125 seconds, including
intake, power observations and cleanup. The receipt's pass flag covers
collection. Adreno access is recorded per route in `VulkanInstanceAccess`.
`VulkanServingAccessMatched` requires both routes to enumerate a unique
X1-85 or X2-90 adapter matching the observed Snapdragon family. Its device,
driver and API identities must agree after both workers stop. The receipt also
records the observed CPU family and SKU when Windows supplies a recognized SKU.
Device creation, batched graph execution and model performance require separate
qualification on each family.

For a post-pin accelerator trial, first obtain the owning compiled verdicts
for the exact Prism source and Runner broker argument/readiness controls. Use
the coordinated release and verify the immutable runtime pin before admitting
either experimental broker flag. On each physical X1-85 and X2-90 target,
obtain the matched serving-access verdict before using that route for a model
comparison. Keep F16 whole-graph and compact-top-k controls separate from
composite/Hexagon schedules and quantized-KV experiments; a working access
probe or readiness assertion is not a graph or numerical verdict. Freeze
one eligible profile, model/adapter, cache, prompt, output cap, seed and work
budget before the owner starts a comparison. Retain each arm's distinct graph,
device/driver, power, transfer/work and state/recovery verdicts. Use the original
aggregate allowance through setup, all arms, teardown and evidence retention;
do not start or restart a model trial to supply otherwise missing prerequisites.

The pinned Prism source prepares RoPE axes and inverse frequencies
once per graph and reuses them for prefill and decode. Position multiplication,
cosine/sine and conversion to binary32 keep their original arithmetic order.
Compare cold startup through authenticated readiness as well as complete
requests. Its private `vulkanTrackedGraphSubmissions` diagnostic counts tracked
graph batches per request. Utility and drain submissions are outside this
counter, and a failed batch sequence may leave additional submits uncounted.

The Vulkan pipeline cache resolves below the Prism child's `LOCALAPPDATA`.
The desktop broker pipe sets that directory to private per-launch scratch.
Warm cache reuse across process launches requires a route with admitted
persistent cache storage and independent device acceptance.

[OpenCL access and source coverage](#opencl-access-and-source-audit) remain unqualified.
X1-85 needs independent evidence from X2 prebuilt-kernel claims. [DirectML][directml]/Windows ML needs faithful
model/runtime integration rather than a GGUF switch. Conversion/custom DX12 is a separate route
requiring a measured limitation; Hexagon discovery is independent of Vulkan.

The recorded X1 device is Adreno X1-85 in X1E-78-100. X2 variants, including X2-90, have independent
capability/driver and graph evidence. Family names and advertised APIs do not prove subgroup,
integer-dot, cooperative-matrix or allocation support. Native ARM64 executable/loader/ICD/dependency
identities, enabled extensions, queues, selected device and shader build tools are separate facts;
software adapters and emulated inference are outside this native-device contract.

Feature evidence includes buffer/allocation/workgroup limits, heaps/types, subgroup properties,
FP16/storage, integer-dot support **and** acceleration, cooperative-matrix shapes and memory-budget
availability. See [capability queries][vulkan-query], [subgroup properties][subgroups], [integer-dot
properties][integer-dot] and [memory budgets][memory-budget]. Missing budget telemetry requires
conservative admission. Shared-memory/UMA reports and 128 MB dedicated memory are not total-capacity
or allocation entitlements.

The model-free Vulkan report distinguishes the advertised QCOM matrix conversion
extension from the queried `qcom_cooperative_matrix_conversion_supported` feature.
It also records the queried KHR feature, matrix shapes, default subgroup width,
and subgroup size control features and limits. A candidate requiring 64 lanes
needs a matching default or a supported compute-stage size request, plus the
required types, tile and precision. The probe creates no logical device, so
the serving path must independently enable features and observe the actual pipeline.
Null means a feature or limit was unavailable to the read-only query.

## Bonsai arithmetic and placement

Use the [placement/state contract](hexagon.md#packed-arithmetic-and-graph-state)
for complete graph ownership, transfers and synchronization. Fix token IDs,
settings, artifact, CPU oracle and numerical tolerances before comparison.
CPU PQ2/Q8_K, PTQ1/Q8_0 and odd-width PQ2/Q8_0 differ from the Vulkan integer-dot [Q8_1 shader
family][prism-matvec] ([PTQ1 shader][prism-ptq1]). Exact weights do not imply bit-identical logits
across activation arithmetic. Awkward shapes, supported strides, extremes/zeros and explicit
fallback/rejection belong to packed-kernel acceptance. Whole-model scope includes prefill/decode
logits and KV/GDN state, tokenizer/template/sampler, prefixes, edits, reset, cancellation and
recovery; no-LoRA and approved-adapter basis/forward execution are separate lanes.

The historical pinned [Qwen35 graph][prism-graph] and [Vulkan guards][prism-vulkan]
disable row-indexed recurrent reads and raw-gate fusion. The gathered-state/activated-gate
route is the numerical control. The original Swift `[5120, 248320]` embedding has about
322.07 MiB PQ2 payload or 265.23 MiB PTQ1. Descriptor limits and indexing need
their own evidence. Forced-limit overrides
are outside the observed capability contract. [LoRA sharing][lora-pool] admits CPU buffers only; its
2.5 MiB storage saving does not establish device allocations, basis or adapter execution.

Scalar nonflash attention rounds globally normalized probabilities to FP16 before multiplying V.
Ordinary online softmax changes that intermediate and therefore has a distinct numerical contract.
[Attention/locality and chunkwise GDN](inference-algorithms.md) also retain state/logit, adapter and
lifecycle requirements after any scheduling or reduction change. Approximation and speculation have
separate qualification scopes.

## Decomposed attention candidate

The ggml 1.0 [Adreno decomposition][ggml-adreno-decomposition] is a resource-pressure
reference for native Rust GPU work (`..\prism-inference\tools\adreno-vulkan`,
`bonsai-adreno-vulkan`), contrasting a bounded single-dispatch fused attention path
against three explicit stages: `QK` scores, globally normalized probabilities with
explicit binary16 rounding, and `probs * V` accumulation, while keeping Runner's pinned
release lock (`backend_ready: false`) unqualified for application serving pending hosted
CI, X1-85 evidence, and complete-model comparison.

### Resolved X2 probe access and local SPIR-V 1.6 pilot (`bonsai-adreno-vulkan`)

On Snapdragon X2 Elite Extreme (`X2E94100`), Runner's headless probe originally hit
`VK_ERROR_INCOMPATIBLE_DRIVER` and GDI32 lookup error `126` because `HEADLESS_MITIGATIONS`
disabled Win32k system calls (`1 << 28`), blocking WDDM/DXCore ICD initialization, and
`qcvkarm64xum.dll` (`32,157,248` B) exceeded the earlier `16 MiB` per-file hash cap.
`MitigationProfile::GraphicsProbe` (`OwnedProcess::start_graphics_probe`, allowlisted for
`host-gpu-query`, `host-opencl-query`, and `opencl-projection-worker`), dynamic `user32.dll`
loading in `error_dialog`, and raised `host_gpu` hash limits (`64 MiB`/`192 MiB`/`1500 ms`)
unblocked live X2-90 discovery via `bonsai-tools doctor --json '{"nativeGraphics":true}'`:
- Vulkan loader `1.3.301`, `Adreno(TM) X2-90 GPU` device API `1.4.327`, ICD
  `qcvkarm64xum.dll` (`32,157,248` B, SHA-256 `eab059ad149a0370e4097b98e027abc2161b426aa094c75b5f94ab546b332c59`),
  `max_compute_shared_memory_size = 32,768` B, `max_compute_work_group_invocations = 1,024`,
  `max_storage_buffer_range = 2,147,483,647` B, `integer_dot_4x8_packed_signed_accelerated = true`,
  `VK_KHR_cooperative_matrix` shapes + `VK_QCOM_cooperative_matrix_conversion`, and
  Qualcomm OpenCL `3.0 QUALCOMM build: 863.0` (`25,563,551,744` B global / `32,768` B local).

In the sibling `..\prism-inference` repository, `bonsai-adreno-vulkan` emits SPIR-V 1.6
(`0x0001_0600`, complete global `OpEntryPoint` interfaces) on Vulkan 1.3+ (core integer
dot product `OpSDot`) for `#39` (`VulkanPq2Executor` + `Qwen35` +
`CompositeProjectionExecutor` / `OwnedCompositeProjectionExecutor`) and `#40`
(`VulkanAttentionExecutor` with fused `total_seq <= 512` vs 3-stage decomposed /
single-CB pipelined execution), expanded in post-lock local candidate commits `6c0a3b5`,
`0489989`, `1bfdb25`, `7697d3c`, `af6274d`, `e8c96be`, and `3fafc84` with persistent host
buffer mappings, `256 MiB` `WeightArena` allocations, `vk::PipelineCache`, a resettable
transient descriptor pool, coalesced 64-row `PQ2_0`/`PTQ1_0` GEMV & 4-token GEMM, GPU
4-plane `Q8_K` quantization using Veltkamp-Dekker `exact_fdiv_dekker` (eliminating the
`1 ULP` Adreno `OpFDiv` residual; `OpLogicalOr = 166` opcode fix), fused GPU FFN chain
(`gate/up + SwiGLU + Hadamard + down + residual` + rank-1 LoRA side-branch), zero-scale
`f16` block handling, full `Pq2ProjectionExecutor` FFN/tile forwarding on composite
executors, tiled verification admission for `supports_tile_tokens()` executors, and
explicit server `--placement vulkan|composite` with strict readiness and `8 GiB` weight
prewarm:
- **Live X2-90 parity (`5/5` unit tests + `9/9` non-ignored live tests)**: `PQ2_0 x Q8_K`
  (`fused=false`, batched `tokens=4`, zero-scale blocks, and `5120x17408`), `PQ2_0 x Q8_0`,
  `PTQ1_0 x Q8_0` (`pinned=false/true`), `PTQ1_0 x Q8_K`, GPU 4-plane `Q8_K` quantization,
  direct `F32` projections (`0 ULP` bit-identical to CPU), fused `F32` FFN chain + Hadamard +
  LoRA (`<= 1e-4`), 8-token tiled `Qwen35` decode/checkpoint/rollback, and
  `CompositeProjectionExecutor` overflow routing all pass against CPU.
- **Empirical compiler/precision findings on X2-90**: `fused=true` emits `GLSL.std.450`
  `Fma` (`NoContraction`), which Adreno's shader compiler lowers to hardware `mad.f32`
  (2-rounding, `<= 1 ULP` difference vs CPU `f32::mul_add`, `OpSDot == Portable` at `0 ULP`;
  gated separately from `fused=false`, which forced replacing Markstein FMA division with
  non-FMA Veltkamp-Dekker splitting in `exact_fdiv_dekker`); attention `round_f16` uses an
  explicit bitwise IEEE-754 binary16 shift/add + `GLSLstd450UnpackHalf2x16` (`62`) rather
  than `packHalf2x16` + `unpackHalf2x16` because Adreno QGLC peephole-folded the round-trip
  back to unrounded `f32`.
- **Bounded AC-logged X2E94100 trial (`3fafc84`; predeclared `180 s` ceiling overrun at
  `282.29 s` total because `bench_swift_arm_b_vulkan_seq` alone took `265.48 s`, stopped early
  before Arms C/D without retrying; every before/after `Win32_Battery` snapshot recorded
  `BatteryStatus = 2` AC, charge `43% -> 45%`, `EnergySaverStatus = Disabled`)**:
  - **Kernel micro-timings (`adreno_live`, `5.55 s` across all 4 arms)**:
    - `ARM1` (`PQ2_0 x Q8_K`, `5120x17408`): `OpSDot` `8.325 ms` median (`8.005 ms` min)
      vs portable `8.993 ms` (single-thread CPU scalar oracle `48.846 ms`).
    - `ARM2` (`PTQ1_0 x Q8_0` pinned, `5120x17408`): `OpSDot` `15.551 ms` median
      (`8.014 ms` min) vs portable `8.549 ms` (`1.525 ms` min; single-thread CPU scalar
      oracle `62.175 ms`).
    - `ARM3` (Attention `Q=1, H=24, KV=4, D=256`): `seq=64` fused `8.393 ms` /
      decomposed `8.529 ms`; `seq=512` fused `8.940 ms` / decomposed `8.702 ms`;
      `seq=2048` auto decomposed `15.275 ms`.
    - `ARM4` (coalesced `5120x17408` + 3-matrix `5120->17408->5120` FFN chain, `3` tensors =
      `71,024,640` B prewarmed in `24.676 ms`): `gemv1` `12.328 ms` (`2.748 ms` min),
      `gemm4` `8.199 ms` (`2.243 ms` min), `ffn_chain1` `9.419 ms` (`1.388 ms` min),
      `ffn_chain4` `12.375 ms` (`8.526 ms` min).
  - **Full-model `Swift-Bonsai-2-PQ2_0.gguf` losing/no-go verdict (`context=2048`, FP16 KV,
    12 row workers, seed `42`, thinking off, `72` prompt tokens, `16` generated tokens)**:
    - **CPU Arm A** (8-token tiled NEON `I8MM`/`SDOT` prefill): `load 4,808.1 ms`, prefill
      `3,384.46 ms` (`21.27 tok/s`), decode `1,469.09 ms` (`10.21 tok/s`, `15` evals), total
      `5,010.70 ms`, text `"1. **Memory Bandwidth**: Coalesced GPU weight layouts (transposed"`.
    - **Vulkan Arm B** (sequential, `401` resident tensors = `6,799,564,800` B prewarmed in
      `1,878.5 ms`): `load 4,945.0 ms`, prefill `214,684.18 ms` (`0.34 tok/s`), decode
      `40,097.79 ms` (`0.37 tok/s`, `15` evals), total `257,293.49 ms`, text
      `"1. **Memory Bandwidth**: Coalesced GPU weight layouts (swizz"` (matching tokens 1–13,
      with a near-tie argmax flip at token 14 within FP32 `SwiGLU`/`Hadamard` tolerance).
  - **Root cause and gating verdict (do not promote; keep `backend_ready: false`)**: Even
    with persistent scratch buffers and `1.388 ms` minimum GPU FFN-chain execution,
    per-projection synchronous `vkQueueSubmit` + `vkWaitForFences` incurs `~8–10 ms`
    WDDM/Vulkan submission round-trip latency across `~256` submissions/token (`64` layers),
    making sequential end-to-end Vulkan `~28x` slower on decode and `~63x` slower on prefill
    than 12-worker Oryon CPU. Moving norms, RoPE, attention/GDN, and projections into
    whole-layer / whole-graph single-submission command buffers is required before Adreno
    Vulkan can compete with multi-worker Oryon CPU.

For the first eligible Bonsai shape, compare a bounded fused candidate with three
explicit stages: QK scores, globally normalized probabilities, and probability/V
accumulation. Keep Prism's existing score and value reduction order, causal masks,
grouped-head ownership, current-token F32 K/V and selected stored-cache precision.
The normalization stage must round probabilities to FP16 before V. A tiled online
softmax that changes that boundary is a separate numerical profile, even if its
real-arithmetic formula is equivalent.

Declare token/head tiles and checked byte counts before allocation. Charge score
storage, rounded probabilities, reduction scratch, descriptors, cache conversion
and transfers as well as weights/KV. Device capacity alone cannot admit them.
Select the smallest justified tile from measured kernel resource limits; a phone
or another Adreno's tile size is not a Windows X1/X2 entitlement. Compare total
dispatch, synchronization, scratch and request cost, including cold compilation.

Each stage consumes only completed predecessors. Queue events must own the
producer/consumer dependency; incidental graph splits are not synchronization.
Retain all asynchronously accessed buffers until terminal completion or confirmed
worker exit, including cancelled/failed stages. Cache keys must bind complete
shape, stride, precision, kernel and device/driver identity.

The first controls must identify the path actually executed, compare each stage
and complete logits/state to independent CPU arithmetic, and exercise odd tiles,
causal boundaries, long sums, changed shapes and cancellation between stages.
Moving packet boundaries or adding unused work must not silently change arithmetic
or upload unread inputs. Adapters, native policy access and complete-request
benefit retain their separate gates. Runner's pinned release exposes an opt-in batched Vulkan
path. Later local Prism candidates in `bonsai-adreno-vulkan` await hosted CI,
physical X1-85 verification, lock promotion and complete-request benefit in PLAN.

### K/V reuse across verifier query rows

Prism's existing `attn_flash_gqa6_prefill_bq4_f16kv` path stages K/V across
four query rows and splits the six grouped query heads across two workgroups.
It uses packed F16 K/V and online softmax. A verifier candidate preserving
current-token F32 K/V and globally normalized binary16 probability rounding
requires its own control and qualification.

The Prism `attention_verifier_rows_match_causal_rounded_probability_control`
fixture supplies the `#40` fused and decomposed controls for two through eight
query rows, six query heads per KV head, and contexts ending near 64 and 512
positions. Inputs before the final token are binary16-representable. The final
token has F32 K/V and is visible only to the last query row. Compare each
output to the independent rounded-probability oracle and check every
decomposed row's masked positions and probability representation.

After native Vulkan and sampled verification pass their gates, measure K/V
traffic on the admitted verifier before selecting a shared-tile prototype.
Fix score/value reduction order, split count, precision and causal boundaries
between `#40` and the candidate. Record dispatches, transferred bytes, scratch
and complete-cycle latency with matched power on X1-85 and X2-90 independently.
Verify exact sampler/RNG continuation, logits and complete restored state on
each family before serving promotion. [Upstream tile reuse](https://github.com/ggml-org/llama.cpp/pull/30190),
[upstream packed projections](https://github.com/ggml-org/llama.cpp/pull/31694).

## Resources, failure and acceptance

Follow [profile eligibility](hardware-capabilities.md#automatic-profile-selection),
[accelerator storage/lifetimes](hardware-capabilities.md#accelerator-storage-and-lifetime)
and [measurement rules](performance-expectations.md#measurement-and-comparison).
Apply cache identity/invalidation to pipelines, descriptors and allocations.
Compare CPU-only, partial and maximum offload for both phases, charging cold
compilation/repack, submission/waits, transfers, state migration and duplicates.

GPU attribution separates pipeline first use, queue/kernel timestamps,
submission/waits and critical-path traces, including faults, evictions and
sustained failures. Overlapping durations cannot be summed; utilization is not
energy. [GPUView][gpuview] requires native ARM64 tooling. Native diagnostics use
absolute system-temp lanes and inherited Windows system/profile variables.
Moving source links are leads, not build pins. Serving admission, async storage and
DCVS/power-scaling gates from the August–November 2026 screening (`#39`–`#44` in the
[screening ledger](research-register.md#august-to-november-2026-screening-ledger)) remain
behind hosted CI, physical X1-85 evidence, pinned lock promotion, and matched host/device
resource accounting even though X2 probe access and the local `bonsai-adreno-vulkan`
SPIR-V 1.6 pilot are live-verified on X2-90.

### Performance experiments and driver controls

Use `host-gpu`'s timestamp period and the selected compute queue family's
valid bit count before using Vulkan timestamps. A zero bit count supplies no
device clock. Account for rollover within one timed interval, and use same-queue
query pairs to attribute dispatches. Use GPUView or Snapdragon Profiler to
resolve queue waits and host overlap. Keep LunarG GFXReconstruct captures for
replay or correctness diagnosis, and use native arm64 PIX for a separately
admitted D3D12 route. Compare unprofiled request latency separately.
[Vulkan profiling](https://docs.vulkan.org/guide/latest/profiling.html),
[LunarG ARM tooling](https://www.lunarg.com/lunarg-releases-vulkan-sdk-1-4-350-0/),
[PIX Arm64](https://devblogs.microsoft.com/pix/pix-2205-24/).

Bind shader and device/driver identities in the existing parity screen.
Exercise a fixed/unrolled RMSNorm or RoPE loop and a divergent subgroup
reduction against scalar and unmodified paths, including short tails and fused
residual input. Qualcomm's Vulkan fixes give focused regression shapes.
Compare earlier and later driver results only with controlled machine state,
cache identity, and shader bytes. An OpenCL decode regression associated with
X2's E17 compiler path and the upstream change to E17 workarounds are separate
observations. [Vulkan loop fix](https://github.com/ggml-org/llama.cpp/pull/30824),
[subgroup fix](https://github.com/ggml-org/llama.cpp/pull/30826),
[X2 OpenCL report](https://github.com/ggml-org/llama.cpp/issues/31960),
[E17 change](https://github.com/ggml-org/llama.cpp/pull/33013).

After the packed projection gate in [PLAN.md](../PLAN.md#adreno-vulkan), compare
one supported direct cooperative load against in-register conversion of the same
packed operand. Include packing and readback, exact PQ2/PTQ1 arithmetic, short
tiles, cache cold starts and the full request. Prefer the existing fused FFN
or decomposed attention controls when the trace indicates register or scratch
pressure. OpenCL source experiments can reuse the existing four-column pilot to
compare coalesced payload/scale loads, short verifier tiles or bounded program
cache reuse. Track source hashes and driver identity and preserve cleanup on a
kernel or cache failure. The prebuilt X2 library supplies controls for supported
formats. PQ2/PTQ1 needs independent format and arithmetic validation.
[Cooperative matrix sample](https://github.com/SnapdragonGameStudios/adreno-gpu-vulkan-code-sample-framework/blob/main/samples/cooperative_matrix/README.md),
[fused MLP sample](https://github.com/SnapdragonGameStudios/adreno-gpu-vulkan-code-sample-framework/blob/main/samples/fully_fused_mlp/README.md),
[IWOCL Adreno kernels](https://www.iwocl.org/wp-content/uploads/IWOCL-2026-Wang-Llamacpp.pdf#page=18),
[OpenCL multi-column GEMV](https://github.com/ggml-org/llama.cpp/pull/31694).

Screen optional OpenCL queue replay only after an enqueue-bound observation.
Khronos command buffers and Qualcomm recordable queues have distinct queue,
object lifetime and dependency contracts. Query the advertised properties and
resolve the exact entry points before attempting a bounded replay. Compare event
profiling with ordinary one-shot dispatch, and fence completion before reusing
or reclaiming referenced storage. For on-chip memory, capacity and actual
placement require a separate bounded scratch or hot tile experiment. Measure
the complete spill and fallback costs. [Khronos command buffers](https://registry.khronos.org/OpenCL/specs/unified/refpages/man/html/cl_khr_command_buffer.html),
[Qualcomm OpenCL guide](https://docs.qualcomm.com/doc/80-NB295-11/80-NB295-11_REV_C_Qualcomm_Snapdragon_Mobile_Platform_Opencl_General_Programming_and_Optimization.pdf).

Qualcomm Advanced Shader Delivery is a D3D12 precedent for avoiding redundant
shader compilation. The Vulkan route already has a driver-bound pipeline cache.
Apply cold versus warm startup attribution to that cache before considering a
second graphics backend. Microsoft's experimental DX CGC and the provisional
Vulkan compiled QNN data graph extensions need separate device and operator
eligibility. Compare a faithful supported model slice and account for conversions
and host/device handoffs before any proposed integration.
[Advanced Shader Delivery](https://www.qualcomm.com/developer/blog/2026/10/announcing-advanced-shader-delivery-snapdragon-x2-series),
[Microsoft DX CGC](https://devblogs.microsoft.com/foundry-on-windows/winml-cgc/),
[Khronos QNN data graph proposal](https://docs.vulkan.org/features/latest/features/proposals/VK_QCOM_data_graph_model.html).

## Cross-device research limits

Attribute CPU preparation, GPU service, shared-DRAM traffic and polling/wake-ups separately: faster
kernels may leave host gaps unchanged. Residency can increase register pressure and rendering/audio
contention; include frame delivery and speech underruns even when TPS is stable. Phone telemetry
and power controls provide no Windows authority, saving or launch prerequisite.

## OpenCL access and source audit

The pinned public OpenCL backend has **no reusable Bonsai PQ2/PTQ1 packed projection**: neither
format appears in `GGML_OP_MUL_MAT` eligibility, and PQ2/PTQ1/Hadamard implementations are absent.
Generic Q1/Q4/Q8 or an installed compiler cannot supply them. Public kernels remain possible;
this information-query/source audit selects no profile and is independent of Vulkan qualification.

The ten-second query
uses a 512 MiB one-process Job and 1 MiB per-output-stream bounds, creating no context, queue,
program, kernel or device allocation.

### Reproducible native query

`bonsai-tools host-opencl --request <absolute-empty-object.json>` (or `doctor --json '{"nativeGraphics":true}'`)
launches the ARM64 child with `MitigationProfile::GraphicsProbe` (`graphics-probe-worker`,
retaining all non-Win32k headless mitigations while permitting WDDM/DXCore ICD queries). It
loads only the absolute Windows system `OpenCL.dll`, restricting initial dependency search
to that directory and System32. `OCL_*`, `OPENCL_*` and `CL_*` environment overrides reject. Loader/ICD calls still execute installed native code and remain an
operator trust boundary. The internal `host-opencl-query` command has no intrinsic driver timeout;
callers must use the owning wrapper.

The query bounds eight platforms, sixteen total GPU devices, 16 KiB per native string and 512
extension names per device. Malformed UTF-8, missing terminators, invalid native sizes, non-GPU
handles and excessive counts reject. CPU devices are not requested. A successful empty enumeration
is observed, while load, driver, framing or deadline failure returns unknown and retains bounded
stderr. There is no retry with a weaker process policy.

The separate `runner-native-opencl-observations` report records platform/device, driver and OpenCL C
versions, compiler/device availability, address width, extensions and capacity limits. The loader
size/SHA-256 is a bounded file observation after querying, not proof that exactly those bytes or
every dependency were executed. DLL signatures, ICD dependencies and provenance remain unverified.
Global/local memory and maximum-allocation capacities are not live free-memory budgets and cannot
change admission. `backend_ready` stays false.

The per-device `performance` object records profiling timer resolution and host
queue flags where queried, raw command-buffer property bitfields when the
extension is advertised, and separate advertisement for Qualcomm recordable
queues and on-chip global memory. Optional property errors remain null. A
separate execution must resolve entry points and verify recording, replay,
event timing or allocation for the experiment that uses them.

`bonsai-tools doctor --json '{"nativeGraphics":true}'` adds this report as
`NativeOpenClObservations`.
It neither builds tools nor changes the existing CPU compatibility digest or launch policy. The
native query follows the Khronos
[platform](https://registry.khronos.org/OpenCL/specs/unified/refpages/man/html/clGetPlatformIDs.html),
[GPU
enumeration](https://registry.khronos.org/OpenCL/specs/unified/refpages/man/html/clGetDeviceIDs.html)
and
[device-information](https://registry.khronos.org/OpenCL/specs/unified/refpages/man/html/clGetDeviceInfo.html)
contracts.

### Immutable public source audit

The historical audit uses C++ runtime revision `73bfe6cc485554822f80c473a3c0c4f25e80f41b`
in `PrismML-Eng/llama.cpp`. Its files remain an independent source reference.

| Checked source | Result |
| --- | --- |
| [OpenCL dispatch](https://github.com/PrismML-Eng/llama.cpp/blob/73bfe6cc485554822f80c473a3c0c4f25e80f41b/ggml/src/ggml-opencl/ggml-opencl.cpp#L7734) | Packed PQ2/PTQ1 projections are ineligible; the limited FP32 GDN and convolution branches do not establish complete Bonsai coverage. |
| [Build recipe](https://github.com/PrismML-Eng/llama.cpp/blob/73bfe6cc485554822f80c473a3c0c4f25e80f41b/ggml/src/ggml-opencl/CMakeLists.txt) | The external upstream recipe embeds kernels using an OpenCL SDK and a Python generator. Runner must replace any adopted generation step with Rust; this recipe is not an approved project build path. No accelerated Runner binary is built in this screen. |
| [Backend documentation](https://github.com/PrismML-Eng/llama.cpp/blob/73bfe6cc485554822f80c473a3c0c4f25e80f41b/docs/backend/OPENCL.md) | Windows ARM64 and X2-90 are listed, but optional Qualcomm prebuilt kernels are a separate manually provisioned library for selected other formats. They are excluded from this public-source comparison. |

Bonsai 2.5 CPU placement uses the pinned native Prism runtime. Recovery from a
Prism engine regression uses a verified previous portable release. The original
publisher archive pin remains available for source-bound historical replay.

Local Prism `bonsai-hexagon-runtime` also provides `plan_three_processor_placement`
(`HeterogeneousPlacementPlan`, `AdrenoQ2KernelKind::WgslSubgroupShuffle` /
`OpenClSubgroupBlockRead`) and `plan_x1_v73_three_processor_placement`
(`X1_V73_MAX_NPU_LAYERS = 27`), partitioning `blk.0..=blk.26` (`168` `PQ2_0`
projections, `2,888,663,040` bytes) onto Hexagon NPU `native-q2` and
`blk.27..=blk.63` (`232` `PQ2_0` projections, `3,967,856,640` bytes) onto Adreno
X2-90 / X1-85 `Q2_0+FWHT` while keeping GDN/attention state and `lm_head` on CPU,
alongside `CompositeProjectionExecutor`, `CompositeTelemetry`, and
`HybridPrefillCoordinator`. In the Runner repository,
`src/windows-process/src/native/opencl/projection.rs` adds
`AdrenoFamily::{X1_85, X2_90}` and pure OpenCL C 1.2 integer `OpenClKernelKind`
variants (`BlockDots`, `Gemv4Row`, `Gemv8Row`, `Prefill4Col`, `FwhtLocal1024`)
via `opencl_pq2_kernel_source_for` and `opencl_pq2_projection_with_kernel`.
These are source-level placements, executors, and kernel sources, not physical
X1/X2 Adreno hardware parity or qualified application serving admission.

The opt-in [standalone original-PQ2 OpenCL pilot](adreno-pilot.md) implements one
Bonsai FFN-gate shape with exact per-128 integer dots and CPU ordered-FMA
reduction, an independent scalar control and a supervised graphics-probe Job.
The CLI selects the fixed X2-90 block-dot kernel. The parameterized Windows
library exposes X1-85 and X2-90 family selection with separate kernel variants.
Each selected device path still needs exact-source execution and parity.

The [Prism runtime lock](../config/prism-inference.lock.json) pins the independent
Vulkan source and ARM64 release artifacts at 0.1.47. That source contains the
historical Vulkan pilot (`3fafc84`) and the
`pq2_q8k_exact_zero_ulp_parity_sdot_and_portable` control in
`tools/adreno-vulkan/tests/adreno_live.rs`. The control uses a synthetic PQ2
matrix at the Bonsai FFN-gate geometry (`5120 × 17408`) and exercises scalar CPU
comparison on both shader paths. The standalone OpenCL pilot retains its own
raw matrix, activation, kernel and device identities. The pinned Vulkan
control still needs unchanged-policy worker access and exact-source physical
device parity. New kernels require reviewed builds and arithmetic, placement,
transfer, state and fallback evidence. Follow the
[validation policy](validation.md) for model/kernel comparisons and full suites.

[prism-audit]: https://github.com/PrismML-Eng/Bonsai-demo/blob/main/BACKEND-SUPPORT.md
[directml]: https://learn.microsoft.com/en-us/windows/ai/directml/dml
[vulkan-query]: https://docs.vulkan.org/guide/latest/querying_extensions_features.html
[subgroups]: https://docs.vulkan.org/guide/latest/subgroups.html
[integer-dot]: https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceShaderIntegerDotProductProperties.html
[memory-budget]: https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_memory_budget.html
[gpuview]: https://learn.microsoft.com/en-us/windows-hardware/drivers/display/using-gpuview
[prism-graph]: https://github.com/PrismML-Eng/llama.cpp/blob/73bfe6cc485554822f80c473a3c0c4f25e80f41b/src/models/qwen35.cpp
[prism-vulkan]: https://github.com/PrismML-Eng/llama.cpp/blob/73bfe6cc485554822f80c473a3c0c4f25e80f41b/ggml/src/ggml-vulkan/ggml-vulkan.cpp
[prism-matvec]: https://github.com/PrismML-Eng/llama.cpp/blob/73bfe6cc485554822f80c473a3c0c4f25e80f41b/ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vecq.comp
[prism-ptq1]: https://github.com/PrismML-Eng/llama.cpp/blob/73bfe6cc485554822f80c473a3c0c4f25e80f41b/ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vecq_ptq1_0.comp
[publisher-baseline]: https://github.com/symbiogenesis/SnapdragonBonsaiRunner/blob/6e77b4be580c6f83f62b864b9f66136cfbb99b23/tools/bonsai/src/build_tools/engine.rs
[overlay]: https://github.com/symbiogenesis/prism-inference/blob/main/scripts/Build-PrismEngine.ps1
[lora-pool]: https://github.com/symbiogenesis/prism-inference/blob/main/tools/prism/src/pool.rs
[ggml-adreno-decomposition]: https://github.com/ggml-org/llama.cpp/commit/e1f7593c32e8dd782fc7addb908d0911260511ae
