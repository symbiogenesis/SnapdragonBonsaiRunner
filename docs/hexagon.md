# Hexagon deployment and execution contracts

Runner's [runtime lock](../config/prism-inference.lock.json) records the shipped
Prism version and source. On Windows ARM64 Snapdragon X2 (`v81`),
`prism-inference-server` selects experimental `native-q2` resident NPU acceleration
when the verified signed GenieX v0.10.0 package and CDSP driver are available.
The expected DSP file is `<data_directory>/hexagon/runtime/libggml-htp-v81.so`.
When those prerequisites are absent, the [Rust runtime][rust-runtime] retains CPU
inference, defaulting omitted live host launches to eight NEON row workers on
Snapdragon X1 and Snapdragon X2 Elite Extreme (`X2`), and four otherwise (admitting explicit
`--native-row-workers 1|4|8|12`).

The fixed placement (`DEFAULT_NATIVE_Q2_PROJECTIONS`) covers 168 `PQ2_0`
projections across `blk.0..=blk.26`. Its 2,888,663,040 resident weight bytes
(2,754.84 MiB) occupy six FastRPC arenas, each at most 480 MiB:
`[502_824_960, 460_062_720, 502_824_960, 460_062_720, 502_824_960, 460_062_720]` bytes.
Queue descriptors select those arenas through `req.n_bufs > 1` and `tensor.bi > 0`.
Weights are prepared at worker startup. Submission uses scoped cache flushes of
at most 92 KiB, 2/3-operation sibling packets, 4/8-operation prefill packets and
fused `ffn_gate + ffn_up + HTP_OP_GLU_SWIGLU` VTCM chains, with no per-token fixture allocation.

The [experimental lock](../config/hexagon-experiment.lock.json) records
`"admission": "default-x2-native-q2-resident"` and `"automaticSelection": true`
for this fixed development policy. Full-model X1/X2 qualification and the
[qualified profile selector](hardware-capabilities.md#automatic-profile-selection)
with interactive/battery objectives remain separate work in [PLAN.md](../PLAN.md#hexagon-npu).
`native-q2` uses
bounded floating-point tolerance; it does not promise the bitwise PQ2/Q8_K
parity of the independent block-preserving controls. The pinned Prism release
retains a model-thread initialization handshake before authenticated serving
readiness and reports a versioned `startup_projection` observation. Runner
checks both pinned Bonsai 2.5 PQ2 and PTQ1 reports against the requested and
effective placement, the fixed 168-tensor/2,888,663,040-byte resident layout
and bounded host metadata (`"hexagon-native-q2-resident"`),
or—under `auto` placement when secondary CDSP arenas fall back cleanly without
repacking—`"hexagon-native-q2-partial"` (`hexagon-v73-hvx-native-q2-partial-v1-experimental`
or `hexagon-v81-hvx-native-q2-partial-v1-experimental` with `1..168` resident
tensors, `1..2,888,663,040` resident weight bytes, and `1..=524,288` host
metadata bytes); CPU and
external observations cannot assert resident weights. Explicit legacy 0.1.27
source retains its older readiness contract and may omit the object. These
startup facts do not qualify executed operations, model state, signed-device
lifetimes, resources or performance.

The [GenieX v0.12.1 vendor-signed candidate](hexagon-source-audit.md#vendor-signed-v2-package-candidate-2026-12-04)
is an availability observation only. Its source unary parameter ABI differs from
Prism's earlier V2 candidate, and neither the SDK bytes nor the selected
catalog/DSP have been independently admitted. Continue requiring the active
V1 package; no runtime, package, placement or signing-policy change follows
from this discovery.

Multi-token prefill packets batch independent `N = 1` operations; a true
`N > 1` matrix solver remains separate work.

For X1/`HTP v73`, Prism `bonsai-hexagon-native` and `bonsai-hexagon-runtime`
also implement `HtpArchProfile::v73_default` (supporting partial secondary
arenas), `X1_V73_MAX_NPU_LAYERS = 27`, `plan_x1_v73_three_processor_placement`
(`168` NPU `Q2_0` + `232` GPU `Q2_0` projections), `CompositeTelemetry`,
`CompositeProjectionExecutor`, and `HybridPrefillCoordinator`. These are
source-level placements and executors pending physical X1 hardware parity and
end-to-end serving qualification.

Explicit `--placement composite` in the pinned worker prepares an NPU prefix
from the admitted layers and warms the remaining layers on Adreno Vulkan. The
authenticated readiness observation reports aggregate resident tensor counts and
weight bytes for both accelerators. Runner requires a `composite-projection-v1:` identity
with 64 lowercase hexadecimal digits. The worker computes the SHA-256 digest from
the placement plan and both component identities. Device qualification needs
independent evidence of the DSP architecture, GPU, per-accelerator placement and
executed-projection telemetry. The `168`/`232` split describes the fixed X1 planner.

The later source's `--serial-hybrid-prefill` is a bounded development trial,
not a demonstrated throughput improvement. Keep the current released pin as
rollback. Runner's broker-only trial route requires a reviewed released runtime
commit, explicit composite placement, sequential tiled prefill and text-only
execution without suffix speculation. Authenticated readiness must report
`serial_hybrid_prefill: true` from the initialized model thread; the absent
field denotes no trial. This neither admits a new signed Hexagon solver nor
establishes hybrid execution or overlap. Use NPU-1 through NPU-6 in
[PLAN.md](../PLAN.md#promotion-sequence) for each actual signed v73/v81 candidate.

## Resident packets and prefill

The native-Q2 executor submits the existing gate/up, SwiGLU, optional supported
Hadamard, down and optional residual chain in one correlated packet.
Operation/tensor pairs are 4/12, 5/14, 5/15 and 6/17. Borrowed and owned
sessions retain checked handles, dimensions, cache flushes and exact response
Prism `0.1.34` incorporates `0.1.31`/`0.1.32`'s per-layer active-target gating
(`adapter_affects_any`, pending X1/X2 device qualification) so
`external_ffn_chain` stays enabled whenever `[ffn_gate, ffn_up, ffn_down]` have
no active LoRA (`scale == 0.0` or untargeted layer) and `external_ffn_swiglu`
(`ffn_gate + ffn_up + HTP_OP_GLU_SWIGLU`) runs across all 64 Swift layers under
active `RankOneAdapter` (which targets only residual writers and `token_embd`),
and adds full `ffn_down`-inclusive FFN-chain LoRA
side-branch fusion (`supports_ffn_chain_lora` / `submit_resident_ffn_chain_lora`
and `supports_f32_ffn_chain_lora` / `project_f32_ffn_chain_lora`, evaluating
`RankOneAdapter::dense_rank_one_factor` into a single finite scalar `lora_dot`
without spilling intermediate `17,408` FFN activations back to host DRAM).
Arbitrary signs and grouped rotations are unsupported, and the optional down
Hadamard requires every authored sign to be positive one. Keeping that full VTCM
chain active under active LoRA still requires signed hardware parity, full-model
logit checks and X1/X2 device qualification.

Two complete independent token chains can share one packet, with odd tails using
the single-token path. Queue writes become `ceil(tokens / 2)`; every logical operation,
lifetime attempt and conservative memory charge still applies. Multi-tile packets
likewise batch independent single-token projections against one resident weight tile.
The signed solver remains `HVX_QUANT_ROW_N1`; batching does not implement an `N > 1`
matrix solver or qualify new arithmetic.

Tile-major preparation packs each weight tile once across token rows and reuses one
partial-output buffer. Each token keeps its original row/column accumulation order.
Inputs validate before submission; provisional completion follows the declared
submission order. Correlated completion and validation of every output precede
publication. Unsupported shapes reject before submission. Failure faults the executor,
clears outputs and retains uncertain owners through terminal completion or supervised
exit, without replay.

The pinned native source seals each secondary weight arena after
its first DSP import. All of that arena's append-only weights must be prepared
before import: a later initialization faults before its writer callback, byte
mutation or handle publication. The supported pre-import cache-clean operation
cannot be treated as a fence for later writes to a persistent imported mapping.
Unused secondary arenas remain dirty and unimported; already prepared views can
still be submitted together after import. Primary-arena append preparation keeps
its separate populated-prefix flush. Native fake-session controls exercise those
boundaries; signed-driver coherency and complete serving acceptance
remain independent. The pinned native source also implements
`"SB2HQ2C1"` `NativeQ2ArenaCache` (`bonsai_native_hash`-verified persistent repacked
arena images, exposed via opt-in `--hexagon-arena-cache <dir>` under
`HEXAGON_ARENA_CACHE_RELEASE`) and `Qwen35::release_executor_resident_host_weights`
(`TensorBytes::release_mapped` when `tiled_prefill` is absent and an external
executor is attached, forwarded through `SwiftSession` and `NativeQ2Executor` /
`OwnedCompositeProjectionExecutor`); full digest/fallback lifetime qualification and host
`blk.0..=26` deduplication (`#18`, `~2.69 GiB`) in live serving remain open in
[PLAN.md](../PLAN.md#hexagon-npu).

Source work counts establish no measured latency, memory or energy saving. Complete
model state/logit/adapter and cancellation acceptance, ARM64 code generation, signed
vendor lifetimes/resources and matched complete-request benefit remain independent
qualification gates under [PLAN.md](../PLAN.md#hexagon-npu).

### Resident identity and bounded lookup

The pinned Prism source keeps resident projection records append-only
and uses a separately reserved sorted index for lookup. Cache identity includes
immutable shared storage and matrix geometry; presentation names remain outside
cache identity. Distinct matrix views sharing bytes cannot hide one another,
and inserting a lower search key cannot invalidate saved projection indices.
Native-Q2 repeated sibling references reuse one prepared weight extent while
every submitted operation still consumes its own capacity. The HMX cache uses
the same bounded lookup design instead of a linear scan.

All vector capacities, including the new indirection, count against the existing
metadata reservation. Fewer entries may fit; a full index admits no further
record, preserving the existing executor admission and fallback rules.
Selected tensor admission remains
name-sensitive and distinguishes shared-storage views independently of caching.
Model-free identity, stable-handle, shared-view, duplicate-sibling and capacity
controls do not qualify signed execution, device lifetime or request benefit.
Native/fallback compiled controls, production linking, full-model state/adapters,
cancellation/resources and source-bound device acceptance remain required.
The earlier [local source check](cpu-kernels.md#current-source-comparison-admission)
failed during supervisor setup before compiled controls. The source-bound `0.1.34` binary delivery (incorporating `0.1.31`/`0.1.32`) does not supply that missing independent control acceptance.

Guarded/model-probe whole-request reservation and explicit partial placement
already exist in source. Their terminal 24,000-attempt policy remains separate
from default native-Q2 persistent serving, which selects a distinct session
lifetime policy. Reset cannot replenish the guarded cap. Neither those source
controls nor this cache change qualifies persistent service admission.

## Device and route boundaries

X1/v73 and X2/v81 qualify independently. Receipts bind actual SKU/capabilities,
package/DSP/catalog, installed driver, host executable, ABI and resource limits.
Unknown or changed identities exclude the candidate. Source availability cannot
replace Windows ABI, supported signing or distribution. The
[GenieX v0.10.0 catalog][geniex-signed] covers only bundled kernels. Trust,
certificate, Secure Boot or test-signing changes require a separate owner decision;
missing signed deployment blocks execution.

| Route | Required boundary |
| --- | --- |
| Prism/ggml Hexagon | Packed formats, transforms, hybrid graph, adapters and signed deployment |
| GenieX `llama_cpp` | Exact plugin/package, supported format and measured placement |
| GenieX `qairt` or ONNX Runtime GenAI/QNN | Faithful prepared package with chipset/precision/shapes/cache identity and bounded memory |
| Native Rust | Audited safe driver/ownership boundary without a C/C++ inference library |

[Plugins][geniex-sdk], [format recommendations][geniex-models] and the
[ternary HTP prototype][htp-prototype] are leads, not Swift support.
[QNN][qnn-genai] requires a prepared package; expanding 27B weights to one/two
bytes costs roughly 27/54 GB before scales, state or duplicates. Small-model
access controls cannot change model selection, and another large resident model
exceeds the 32 GB contract.

[DMA64][hexagon-dma64] targets v81+ mapping limits; [Q1/Q2 Hadamard support][hexagon-q2]
does not establish Swift PQ2/PTQ1, full-graph or signed Windows coverage. Preserve
independent X1 mapping/HVX and X2 DMA/VTCM/HMX evidence. TOPS and utilization do
not qualify latency, energy or complete-request benefit.

### Signed GenieX access control

The console maintenance request `{"operation":"geniex-bench-plan"}` to
`bonsai-tools.exe hexagon-tools --request <request.json>` returns the
fixed access workload, expected artifact digests and remaining admission
checks. It uses the Windows ARM64 `geniex-bench` v0.12.0 release archive
and the publisher's immutable Qwen3-0.6B Q4_0 file. The optional
`artifacts` object accepts both `archivePath` and `modelPath` as expanded
absolute local paths. It streams the files through the existing SHA-256
verifier and reports verified byte counts. Reads are byte-bounded and check
one 20-second verification deadline between chunks. This operation produces
a plan with optional input identity observations. It does not extract
archives, verify catalog membership, load any executable or start a trial.
[GenieX release assets](https://github.com/qualcomm/GenieX/releases/expanded_assets/v0.12.0),
[pinned Q4_0 file](https://huggingface.co/bartowski/Qwen_Qwen3-0.6B-GGUF/blob/adb0e62f492f04514107b5f65e83a6c376ada654/Qwen_Qwen3-0.6B-Q4_0.gguf).

The first CI access screen has three arms in one aggregate allowance,
`cpu`, `npu` and `hybrid`, all using the `llama_cpp` plugin and the
same model, 128 seeded prompt tokens and 16 generated tokens. Budget one
execution without warmup per arm. With staged inputs and the installed
driver, reserve up to 45 seconds for intake, power and verification,
65 seconds per arm including launch and arm cleanup, and 30 seconds for
final teardown and evidence, for a 270-second planning estimate and
300-second ceiling. This screen reports access and effective placement.
Any timing is descriptive. A later performance comparison needs a CI
workload with balanced order and repeated arms within its own declared
budget. The standalone QAIRT plugin reports prompt work over padded
128-token chunks, so compare useful tokens separately on that route.
[Tagged benchmark flags](https://github.com/qualcomm/GenieX/blob/v0.12.0/sdk/benchmark/README.md),
[measurement definitions](https://github.com/qualcomm/GenieX/blob/v0.12.0/docs/en/tutorials/benchmarking.mdx).

Before launching the access screen, bind prebuilt supervisor/source,
archive/extracted executable and dependency hashes, native machine type,
the installed driver and accepted catalog membership for the selected DSP
file. Keep launch, artifact intake, cleanup and evidence under one original
deadline. Require effective CPU/HTP placement and report CPU fallback for
each arm. Record aggregate and per-arm AC before/after, saver and charge
when available, outer elapsed time, startup and inference phase timings,
peak resources and terminal cleanup. Retain a concise per-arm result for
refused, failed or timed-out work. The Microsoft-signed v0.12.0 catalog
covers the released bytes. Prism's v0.10.0 serving path and its ABI
continue to have their own evidence gates. Signed benchmarks remain
owner-operated CI work; this plan supplies no runner authorization.
[v0.12.0 signing release note](https://github.com/qualcomm/GenieX/releases/tag/v0.12.0),
[validation](validation.md#promotion-criteria).

### Prepared graphs and kernel experiments

| Candidate | Admission and decisive comparison |
| --- | --- |
| Windows QAIRT queue and mapped contexts | Bind installed MCDM, FastRPC libraries and QAIRT runtime. Attribute time to graph load, task queue or legacy messaging, buffer import, RPC, device work and waits. Compare mapped and buffered context intake only with identical compiled bytes. Bind DMA64 to the actual v81 import path. Include failure cleanup and verify the observed path on X1 and X2. [Driver changes](https://www.qualcomm.com/developer/blog/2025/12/hexagon-npu-driver-update-snapdragon-pcs) · [Windows stack](https://www.qualcomm.com/developer/blog/2026/10/how-ai-models-reach-hexagon-npu-qairt-fastrpc-hexagon-explained) |
| Direct QNN EP and Windows ML | Bind graph, precision, calibration, shape, ORT/QNN/QAIRT versions and driver. Qualify cold prepare, cold load and reuse with a validated context digest. Test cross-device preparation only on the supported device combination. Capture executed node placement and reject unexpected CPU fallback. On one supported graph compare native block quantization, fused RoPE, graph splitting or preparation parallelism only when profiling identifies the cost. Verify Windows ML's separate catalog download and selected provider independently on each device. [QNN EP releases](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/release-notes.md) · [Windows ML provider matrix](https://learn.microsoft.com/en-us/windows/ai/new-windows-ml/supported-execution-providers) |
| HMX, HVX and MixFold | Use the existing artifact-bound projection to compare unpack, DMA and device compute. Establish overlapped double-buffer staging with terminal fences before changing arithmetic. Screen v81 `N > 1` shapes separately from v73 HVX and record actual signed dispatch, exact centroid/scale translation, accumulator bounds, transforms, state/adapter parity, allocation and release. Apply the MixFold bias correction to one measured tile only if its numerical premises match. Use Hexagon-MLIR lowering and packing as source references for Rust/native work. [v81 HMX manual](https://docs.qualcomm.com/doc/80-N2040-62/80-N2040-62_REV_AA_Qualcomm_Hexagon_V81_HMX_Programmers_Reference_Manual.pdf) · [v73 HVX manual](https://docs.qualcomm.com/doc/80-N2040-54/80-N2040-54.pdf) · [MixFold](https://arxiv.org/html/2611.26976v1) · [Hexagon-MLIR](https://github.com/qualcomm/hexagon-mlir) |
| Speech and embedding control | Choose a published fixed-shape graph with reviewable terms and digests. Keep CPU frontend/decoder and NPU encoder boundaries explicit. Compare fixed input and output, cold/warm latency, process and device memory, frontend and copies, seams and word error rate for speech or ranking parity for embeddings, and end-to-end completion with concurrent chat. Check Windows AI Speech packaging and runtime support if that separate model is used. Public AI Hub timing can price a candidate, with local acceptance bound to the exact device and graph. [OpenWritr split](https://github.com/trsdn/openwritr-windows#npu-backend) · [Qualcomm Whisper bundle](https://aihub.qualcomm.com/models/whisper_large_v3_turbo_quantized) · [AI Hub notes](https://workbench.aihub.qualcomm.com/docs/hub/release_notes.html) · [Windows Speech API](https://learn.microsoft.com/en-us/windows/ai/apis/speech-recognition) |
| LoRAv3 | Requires a faithful prepared graph with versioned base and adapter packages, correct basis and compiled shape identity. Separate adapter-only persistence, hot alpha changes and ordered group-switch transitions. Require zero-scale base parity, adapter-on full output/state checks and rollback or refusal after a failed switch before comparing transfer and initialization costs. [QNN LoRA controls](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/QNN-ExecutionProvider.md#lora-support) |
| Burst and sustained power | Pin one graph, device, driver and workload. Change one DCVS/RPC/priority setting per comparison and record requested mode and observed scheduler/device behavior. Windows MCDM owns graph priority. Attribute profiler overhead separately. Require matched per-arm AC, measured completed-work time and interaction contention, with valid energy telemetry before interpreting energy. [QNN profiling and options](https://github.com/onnxruntime/onnxruntime-qnn/blob/main/docs/execution_providers/QNN-ExecutionProvider.md) · [HTP scheduling](https://docs.qualcomm.com/doc/80-63442-10/topic/htp_yielding.html) |

## Packed arithmetic and graph state

The [assessment lock](../config/swift-assessment.lock.json) identifies original
PQ2; [current-weight PTQ1](swift-memory.md) is separate. Fix artifact, tokenizer/
template, sampler, transforms and activation/cache precision in comparisons.
[CPU arithmetic](cpu-kernels.md#packed-arithmetic) owns independent fixtures:
PQ2 Q8_K/odd-group Q8_0, PTQ1 Q8_0 and generic upstream types differ.

Splitting 128-weight PQ2 into two 64-weight Q2 blocks preserves symbols and raw
scale bits while adding 5.88235% storage. It does not preserve activation
quantization, floating reduction order or logits/state by itself. The exact
HMX bridge and tolerance-based `native-q2` path have separate numerical contracts;
see [source/ABI boundaries](hexagon-source-audit.md) and the
[packed operation control](../tools/hexagon/packed-projection.md).

A placement ledger owns every graph operation, adapter, cache/checkpoint,
shape/stride/precision and prefill/decode fallback, transfer and synchronization.
Transform signs, normalization, axes and grouped recurrent basis are artifact
identity. [LoRA basis acceptance](swift-lora.md) survives fusion. Preserve complete
attention/convolution/GDN state, checkpoints and deterministic continuation across
prefix reuse/edits, reset, cancellation and failure. Projection completion cannot
commit a token. [Chunkwise GDN](inference-algorithms.md#chunkwise-gated-deltanet-prefill),
cache approximation and speculation retain separate algorithm gates.

## Memory, lifecycle and failure

Apply the [accelerator resource contract](hardware-capabilities.md#accelerator-storage-and-lifetime)
to storage, asynchronous buffers, recovery and private
caches. Packed weights may stay in shared RAM; bound VTCM expansion, DMA staging, padding/alignment
and repack scratch. Persistent expansion needs its own budget. One session is the control;
partitions charge overhead and state duplication.

The [X1/v73 design][hexagon-design] describes an approximate 3.5 GB mapping window/dynamic mapping;
the selected signed X2/v81 runtime has separate DMA64/VTCM-only constraints. Address windows are not
physical capacity. Preserve the selected Swift service allowance and 4 GiB physical reserve,
including allocations outside Job commit; Qwen's 18 GiB allowance does not apply. Smaller placement
needs a qualified profile; refusal cannot silently shorten context or change model policy.

Retain reviewed libraries, fixed arguments, child-only environment, authentication, exact
Host/Origin/routes, canonical counts, one active conversation, caps, cancellation and deadlines.
Qualified readiness must bind effective placement/resources; the current
authenticated serving handshake does not report effective NPU placement.
Strict backend requests fail explicitly; preferred
fallback precedes generation under qualified eligibility and memory/state-transition rules.
Arbitrary inherited overrides remain unsupported. Helpers need owned lifetime, parent-death teardown
and independent resource/isolation qualification; drivers/services are not implicitly contained by
the single-process Job. Deferred August–November 2026 screening candidates covering Hexagon
NPU, Adreno GPU, async storage lifetimes and DCVS/power-scaling gates (`#39`–`#44` in
[PLAN.md](../PLAN.md#hexagon-npu)) leave these Job commit, arena-sealing, signed-package
and benefit rules intact until explicitly reopened and qualified. Under
[T15](research-register.md#t15-sharp-non-normal-gdn-polynomial-truncation-bounds-via-crouzeix)
and [T16](research-register.md#t16-recurrent-state-capacity-dimension-reduction-paging-and-lp-and-packing-limits)
([open math conjectures](open-math-conjectures.md#offline-pure-rust-weight-space-optimization-and-npu-arena-packing)),
`OpenAI 118`/`102` (unbounded bin-packing configuration-LP gaps and `UGC`
hardness) reinforce explicit verified discrete VTCM/arena placement (`#41`) over
LP-relaxation rounding, and `OpenAI 325`'s Crouzeix numerical-range bound
provides a computable pre-implementation error certificate for any future
multiplication-only or `#42` HMX FP16 chunkwise GDN candidate.

## Qualification evidence

Follow [profile qualification](hardware-capabilities.md#qualification-scope),
[measurement rules](performance-expectations.md#measurement-and-comparison) and
[owner-device budgets](../AGENTS.md#owner-device-execution-budgets). Compare the
same artifact on CPU, qualified Adreno and NPU, charging RPC/submission, waits,
mappings and complete setup/teardown. Verify effective power modes; the
[Hexagon guide][hexagon-guide] documents burst aliases and warning fallbacks.

Admitted 8K coverage includes 512/2K/near-limit prompts, full output reservation,
128/512-token and natural creative outputs, occupied state, cancellation and
failed recovery. Larger contexts qualify separately. Retain median/p95/variance;
sustained acceptance remains pending when it cannot fit the laptop allowance.

The [fixed compute supervisor](../tools/bonsai/src/hexagon_tools/device.rs)
checks F32/guarded-Q2 access under source-bound runtime, catalog and installed-driver
identities. Independent hosted ABI/build controls precede device intake; callers
verify same-run provenance. Native diagnostics use absolute system-temp lanes
and inherited Windows system/profile variables.

The [artifact-bound projection diagnostic](../tools/hexagon/packed-projection.md#artifact-bound-signed-projection-diagnostic)
extends this to hashed Swift weights/signs and an explicit activation vector.
It owns operation/input bounds, per-limb and ordered-FMA checks, runtime/catalog
verification, native lifetimes and cleanup deadlines. A passing receipt does not
qualify actual model activations, full state/adapters, serving isolation or speed.
The [model probe](../tools/hexagon/model-probe.md) separately defines bounded
CPU-shadow graph comparisons. Remaining acceptance belongs in
[PLAN.md](../PLAN.md#hexagon-npu).
[rust-runtime]: https://github.com/symbiogenesis/prism-inference/blob/main/README.md
[geniex-sdk]: https://github.com/qualcomm/GenieX/blob/main/sdk/README.md
[geniex-models]: https://geniex.aihub.qualcomm.com/en/models/supported
[geniex-signed]: https://github.com/qualcomm/GenieX/releases/tag/v0.10.0
[hexagon-guide]: https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/snapdragon/README.md
[hexagon-design]: https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/snapdragon/developer.md
[hexagon-dma64]: https://github.com/ggml-org/llama.cpp/pull/29197
[hexagon-q2]: https://github.com/ggml-org/llama.cpp/pull/30627
[qnn-genai]: https://github.com/microsoft/onnxruntime-genai/blob/main/docs/qnn.md
[htp-prototype]: https://github.com/aakar-mutha/llama.cpp/tree/ternary-bonsai-htp
