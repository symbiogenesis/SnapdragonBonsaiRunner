# Qwen reference model

[runtime.lock.json](../config/runtime.lock.json) pins Qwen as a reproducible,
development-only reference. The native application selects
[Bonsai 2.5](#default-native-model-representations).

The reference is **Qwen3.8-27B UD-Q3_K_XL**, revision
`4ca720788d1e01f1bff70c033e0d0028fd02e502`, with **Gemma 4 12B IT QAT Q4_0** as a
literature-nominated fallback. Published evidence gives moderate confidence in the
base-model creative preference, but low confidence in this quantization and laptop
comfort. There is no local candidate benchmark. Generic reference provisioning
without a lock override selects Qwen. Native chat uses its own
[in-app setup](development-guide.md#native-chat-app). The Gemma
fallback is not selected.

## Selection boundary

Published creative-writing scores motivated the Qwen reference, but they evaluate
different serving representations and often use LLM judges. They establish no
creative-quality ranking for the exact GGUF packs on this laptop. Swift's
reasoning benchmarks likewise do not establish prose quality. The Gemma fallback
is unselected; there is no local exact-artifact comparison or comfort acceptance.

Compare complete held-out tasks with exact model, template, sampler, thinking,
quantization and termination identities. Keep independently scored prose quality,
instruction following, memory, useful-answer latency and measured temperature/fan/
throttling behavior separate under the
[shared gates](validation.md#mechanical-and-agent-decidable-gates). Missing benchmark
entries mean missing evidence, not zero scores.

## Source-only compatibility and memory sanity check

The [verified metadata](../config/model.metadata.json) describes 866 tensors across 14
types, architecture `qwen35`, 65 blocks including one MTP block, four KV heads and
256-dimensional K/V. The main graph has 16 full-attention and 48 recurrent blocks. Full
size/SHA-256, dimensions and embedded-template identity are verified; actual CPU loading
remains pending.

The reference runtime is llama.cpp **b11840**, commit
`36e36e63a54fc8f85b95e9c499a022b597e478dd`. This daily release is an upstream
prerelease. Its [Qwen
graph](https://github.com/ggml-org/llama.cpp/blob/36e36e63a54fc8f85b95e9c499a022b597e478dd/src/models/qwen35.cpp)
handles MTP separately; its [CPU
backend](https://github.com/ggml-org/llama.cpp/tree/36e36e63a54fc8f85b95e9c499a022b597e478dd/ggml/src/ggml-cpu)
supports the artifact's tensor types, SSM convolution and Gated Delta Net. The
[release](https://github.com/ggml-org/llama.cpp/releases/tag/b11840) includes a native
Windows ARM64 CPU archive. This establishes source compatibility only.

For one sequence, 8,192 context tokens, FP16 K/V, speculation off, no prompt cache and
no retained checkpoints:

```text
weights                            13,146,393,504 bytes = 12.2435 GiB
KV = 8192 × 16 × 4 × 256 × 2 × 2       536,870,912 bytes = 0.5000 GiB
recurrent state (F32, including conv)   156,893,184 bytes = 0.1461 GiB
subtotal                           13,840,157,600 bytes = 12.8897 GiB
remaining under 18 GiB               5,487,195,232 bytes = 5.1103 GiB
```

Batch 256 / microbatch 128 also needs scratch, graph buffers and allocation overhead;
the subtotal is not peak residency. Reuse/checkpoints stay disabled because server
defaults exceed this estimate. The immutable file retains its MTP block, but speculation
and projector/vision allocations are not admitted. The guarded CPU check requires 22 GiB
available and refuses launch when that admission is unavailable; the profile remains
development-only and chat-launch-disabled.

Preserve and verify the embedded template. The [pinned quantizer
instructions](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/blob/4ca720788d1e01f1bff70c033e0d0028fd02e502/README.md)
document thinking control. A future non-thinking creative candidate uses temperature
0.7, top-p 0.8, top-k 20, min-p 0, presence penalty 1.5 and repetition penalty 1; that
does not establish that a lower-reasoning switch works.

## Published Qwen 4 reference

Qwen4-35B-A3B is the expected base for Bonsai 3. Its published `qwen4_moe`
configuration has 40 text layers alternating groups of three Gated DeltaNet
layers and one Qwen Sparse Attention layer. Each layer uses eight routed experts
out of 256 plus a shared expert. The 35B main parameters include about 3B active
per token. Qwen reports a further 20B n-gram embedding parameters and 2B for
multi-token prediction (MTP). Use the base model as a reference until the Bonsai
publisher supplies its own weights and configuration. See the
[model card](https://huggingface.co/Qwen/Qwen4-35B-A3B#model-overview) and the
[pinned upstream configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/config.json).

Runner's pinned Prism Qwen graph accepts `qwen35` and rejects populated MoE
metadata. Indexed expert operations are available for reuse. The graph also
needs gated residuals, per-layer n-gram embeddings, and the release's Gated
DeltaNet and attention projections. The upstream `qwen4exp` implementation
provides a separate graph reference. See the
[Prism pin](../config/prism-inference.lock.json), the
[runtime conformance contract](prism-upstream-tests.md) and the
[llama.cpp Qwen 4 graph](https://github.com/ggml-org/llama.cpp/blob/74e7f44650e264c311e777cd894e24f9847dc050/src/models/qwen4exp.cpp).

Compare exact token IDs for message content, template controls and reasoning
boundaries. In Qwen's published text fixture, the user-text suffix consisting of
a space and `<think>` uses IDs `361, 26003, 29`. The assistant reasoning
delimiter uses `248068`.
Matching rendered text can yield different IDs with the compatibility Jinja
template. Prism's `tests/fixtures/qwen4-text-chat.json` retains both complete
sequences. Its `qwen4_reference` tests cover literal and protocol segmentation
and exercise the production `Qwen4ChatTokenizer` with a reduced vocabulary.
The graph tests of the same name exercise Prism's `Decoder` API with an
eight-token context, synthetic weights and a separate binary64 oracle for
prefill, decode and checkpoint replay. The reduced graph covers one indexed
attention layer, routed and shared experts, gated residual streams and n-gram
history. It uses identity rotary embeddings and a reduced per-layer embedding
path. Use these fixtures in the model-free source check. Full-vocabulary and
release-graph checks require the candidate's tokenizer and weights. See the
[pinned Qwen 4 tokenizer example](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/README-tokenizer.md#chat-encoding).

Prism's local `Qwen4Ngram` path validates the published GGUF table layout and
computes row IDs with unsigned rolling hashes and EOS-padded history.
`prefetch_tile_into` can hint the mapped pages of known prompt rows. The
reduced decoder uses the same tile lookup and can group routed experts across
verification rows. The full graph still needs the table reads, projections,
gates and causal convolution with replayable history. See the
[sparse read checks](bonsai-3-launch.md#screen-sparse-reads).

The upstream Q4_K_M GGUF totals about 32.9 GB across three shards. Its size is a
reference for acquisition planning. Bonsai 3's packed types, shard sizes and
X1/X2 working set require its own artifacts and measurements. See the
[reviewed GGUF file list](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/06c1bf24df22f0045948928730f4ac8169a81f30).

### Local Qwen 4 BF16 ternary-basis cache

For local Bonsai-style Hadamard ternary (`PQ2_0` or `PTQ1_0`) quantization
research if Bonsai 3 is never released, the lossless `BF16` representation from
Apache-2.0 [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad)
at pinned revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad` is cached locally at
`%LOCALAPPDATA%\SnapdragonBonsai\models\3260a77d6f04ad2a5b227b1915b6a1d148140fad\`.

Starting from `BF16` avoids compounding pre-quantization error prior to
1.58–2.0 bpw ternary quantization and preserves exact source precision for
retained non-ternary tensors (norms, MoE routers, Gated DeltaNet
`ssm_alpha`/`ssm_beta`, gated residuals) and the standalone 20.5B per-layer
n-gram table in shard 3, alongside precomputed importance statistics
(`imatrix_unsloth.gguf_file`) and the lossless vision projector
(`mmproj-BF16.gguf`). This cache is kept separate from the Bonsai 2.5 lock
(`28a7093cc25bc151cc2b284c5570f12ce343fdcf`) and is not wired into Runner's
default serving profile or runtime lock.

| File | Role | Bytes | SHA-256 |
| --- | --- | --- | --- |
| `Qwen4-35B-A3B-BF16-00001-of-00003.gguf` | BF16 weights shard 1/3 | `36,113,704,416` | `395c2816afa6350a6ad980d892c562912962d59c3057bde68c186536ead23bf1` |
| `Qwen4-35B-A3B-BF16-00002-of-00003.gguf` | BF16 weights shard 2/3 | `35,736,365,888` | `abb6e4ca93dbed61788cddb2d27e2c9d1f8b75997a86637c54a234b05d79bbb4` |
| `Qwen4-35B-A3B-BF16-00003-of-00003.gguf` | BF16 per-layer n-gram table shard 3/3 | `40,960,917,696` | `44bd68cdb9d018921156a0f8616163ca89876c37f61152f8ecb88f6496d11dc9` |
| `imatrix_unsloth.gguf_file` | Precomputed importance matrix | `389,173,984` | `47db5944ed3727c94f750061785bdb5949f34e77e8e5ecc715f313d9e5e96694` |
| `mmproj-BF16.gguf` | Lossless BF16 vision projector | `902,822,144` | `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e` |
| `LICENSE` | Apache-2.0 license text | `11,544` | — |
| `README.md` | Upstream model card | `16,223` | — |

## Conditional future Bonsai MoE design

Use the published reference for source-only preparation and model-free
conformance fixtures. Actual Bonsai 3 intake starts with the publisher's
revision, license, file sizes and hashes, tensor types and shapes, tokenizer and
template identities. Verify what the release includes for embeddings, MTP,
vision and adapters before selecting a profile or scheduling device work.
[PLAN](../PLAN.md#future-qwen-moe-migration) owns the outstanding tasks.

Use `bonsai-tools gguf` with explicit `expectedBytes` and `expectedSha256` for
each locked file. Use `inspect-index` for a complete file or `inspect-split`
with every shard in published order. Use the reported tensor extents, typed
metadata and template digests to reconcile the inventory with the candidate
graph before planning a load. Prism's current Swift session loads one GGUF, so
a split release needs an explicit shard-loading or verified consolidation path before
runtime acceptance. Account for the verified files, partials and any consolidation
output on their actual destination volumes. See the
[maintenance command contract](../tools/bonsai/README.md#command-boundary).

The pinned [Colibri source](https://github.com/JustVugg/colibri/tree/0a5504a1dc64f86fcd0fe7db298b0448c730e7e6)
supplies design references, not Snapdragon qualification:

- [Resident/expert capacity accounting](https://github.com/JustVugg/colibri/blob/0a5504a1dc64f86fcd0fe7db298b0448c730e7e6/c/resource_plan.py)
  reserves dense/shared and router weights, context/recurrent state, workspace,
  metadata, staging and host headroom before sizing expert caches. Unequal experts
  use each layer's maximum resident size. Account separately for the n-gram
  table's storage, mapped and resident bytes and lookup I/O, plus sparse indexer
  state. Count all retained copies and duplicated allocations within
  Snapdragon's shared physical CPU/GPU/NPU memory pool.
  Keep arithmetic checked and unknown capacity explicit. Capacity coverage does
  not establish cache hit rate or admission.
- Hot/warm/cold placement may keep frequently used experts on an accelerator,
  warm experts in RAM and cold experts in verified local storage. Preserve every
  weight, precision and router decision. Admit only tiers justified by a measured
  batch-one bottleneck, including integrated-device copies, transfer and full
  restoration costs. Bound metadata, staging, I/O and cancellation/teardown;
  persistent usage traces require an explicit storage/privacy policy.
- [Download-space preflight](https://github.com/JustVugg/colibri/blob/0a5504a1dc64f86fcd0fe7db298b0448c730e7e6/c/setup_catalog.py)
  informs Runner's destination-space check for repair and immutable acquisition.
  Both paths check the remaining locked bytes plus headroom. After validating
  an ignored-Range `200` response, the HTTPS worker checks the full requirement
  and waits for the first writable block before truncating the partial.
  A denied restart or a disconnect before the first block preserves those bytes.
  A free-space snapshot reserves no storage. Account separately for any staging
  or extraction. See [download admission](../tools/bonsai/src/startup_download.rs) and
  [HTTPS transfer](../tools/bonsai/src/https_transfer.rs).

Any selected upgrade needs native Rust support, complete state/resource admission,
quality, cancellation, Stop/Retry, cleanup, native application acceptance and
measured benefit before profile selection. Preserve explicit Bonsai 2.5 rollback and
the [native UI boundary](ui-architecture.md). Colibri CUDA/Vulkan results establish
neither Adreno/Hexagon behavior nor local disk latency; use the existing
[qualification budgets and power observations](validation.md).

### Bonsai 3 launch qualification

Follow the [first native text run](bonsai-3-launch.md) for the intake and
acceptance sequence.

Bind the publisher's immutable revision and reviewed license to the exact candidate
inventory. Record each filename, byte length and SHA-256, including tokenizer and
template sources supplied separately. Record the graph, packed types, tensor shapes,
and which files or tensors supply the n-gram table, MTP, projector and any adapter.
Resolve absent or unsupported required text components before admitting a load.
Keep the candidate in a separate profile and cache from the Bonsai 2.5 lock.

For the first CPU text profile, check whether the release's Qwen Sparse
Attention can use the existing causal grouped-query attention over a bounded
context. In the pinned references, a query with `V` visible tokens partitions
them into `floor(V / R)` complete blocks of size `R` and a partial tail. The
indexer keeps up to `floor(K / R)` complete blocks for a token budget `K`, then
keeps the partial tail. If all complete blocks fit, the resulting mask keeps
every token the causal mask allows. This follows from the
[Qwen selector](https://github.com/huggingface/transformers/blob/e5f7ee364564d7ab48ae13507bbbb7bd4326fbda/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L764-L805)
and the
[llama.cpp selector](https://github.com/ggml-org/llama.cpp/blob/74e7f44650e264c311e777cd894e24f9847dc050/src/models/qwen4exp.cpp#L784-L810).

Use a conservative ceiling no greater than `floor(K / R) * R` for every
sparse-attention layer, with `K` and `R` taken from the authenticated candidate.
For the published Qwen configuration this is 2,048 tokens. Freeze a smaller
context when the smoke workload permits it. Admission includes template
tokens and the entire requested output reserve. Validate the retained masks
on full-block and partial-tail prefixes, and reject a request or restored
state that exceeds the selected context. Keep the release's Q/K normalization,
position encoding, value projections, output gate and cache semantics in the
comparison. Verify logits and replay against the release reference before
using this shortcut. Longer contexts need the sparse indexer and a separate
qualification workload. [Published attention budget](https://huggingface.co/Qwen/Qwen4-35B-A3B#model-overview)

Establish CPU text correctness first. Freeze a short context, exact messages and
expected prompt IDs from the candidate's reference, one prefill, one forced decode
token and a replay after checkpoint restoration. Include literal delimiter-like
message text. Compare logits and logical state to the reference under reviewed
tolerances, then require deterministic replay for the same implementation and
settings. Disable speculation and exclude optional projectors and adapters from this
first workload. An auxiliary component needs its own identity and acceptance before
it can enter a serving profile.

Before selecting a device workload, account for verified weights and temporary disk
space, mapped and resident weights, private commit, sparse and recurrent state,
n-gram lookup costs, decode workspace, checkpoint copies and shared physical-memory
headroom. Separate estimates from observations. Record peak private/Job commit,
resident usage and physical availability independently. Test explicit admission and
cleanup before considering expert placement. Retain measured no-go outcomes and
record missing artifact, resource, workload or cleanup verdicts as pending. Follow
[the resource accounting contract](swift-memory.md#memory-selected-serving-context).

Use the [actual-model acceptance controls](validation.md#actual-model-application-acceptance)
for a prebuilt, source-bound owner workload on each of X1 and X2. Freeze setup,
loading, requests, cleanup and evidence retention under one declared budget. Record
observed AC, saver and charge conditions at the aggregate and per-arm endpoints.
Verify authenticated readiness, output framing, Stop, Retry, acknowledged shutdown,
empty Jobs and released listeners. The rollback arm explicitly selects the locked
Bonsai 2.5 configuration and verifies readiness and a bounded request after the
candidate is torn down. Keep one baseline representation and the same declared
request and worker policy across comparable arms. Keep quality and complete-answer
latency acceptance separate from replay and lifecycle checks. See the
[promotion criteria](validation.md#promotion-criteria).

## Opt-in Qwen3.8-27B NariQ trellis representations

[nariq-qwen38.lock.json](../config/nariq-qwen38.lock.json) pins the Apache-2.0
[`nari-labs/Qwen3.8-27B-NariQ-GGUF`](https://huggingface.co/nari-labs/Qwen3.8-27B-NariQ-GGUF)
repository at revision `17886395feb8a752b5ca5f02ad0c25543950915e` as an opt-in
native CPU representation (`--nariq 2.5bpw|3.0bpw|2.0bpw`). Without an explicit
NariQ selection, native chat uses Bonsai 2.5.

| Variant | Filename | Bytes | SHA-256 | Tensors | Notes |
| --- | --- | --- | --- | --- | --- |
| `2.5bpw` | `Qwen3.8-27B-NariQ-2.5bpw.gguf` | `8,443,119,712` | `2445372e6de20620b940fbfab53aa718af9ba741f202da30cd2f02b5df78d05c` | `2,710` | `lm_head_bands = 16`, unbanded `token_embd.weight`, `9 GiB` ceiling |
| `3.0bpw` | `Qwen3.8-27B-NariQ-3.0bpw.gguf` | `10,123,626,592` | `1eaad934aa05579b8eba47ed9b26450392f9875fc2354efe8cfa8b29be8f4419` | `2,710` | `lm_head_bands = 16`, unbanded `token_embd.weight`, `11 GiB` ceiling |
| `2.0bpw` | `Qwen3.8-27B-NariQ-2.0bpw.gguf` | `6,753,954,304` | `3a9e4955329dba8ba0be5509a9552220e5ccdae2f66bcc72c21c4580cd49bbb2` | `2,771` | `lm_head_bands = 16`, `embed_bands = 16` (`token_embd.vocab_gather`), `8 GiB` ceiling |

The lock also records `Qwen3.8-27B-NariQ-mmproj-BF16.gguf` (`931,145,760` bytes,
SHA-256 `8832425f593068d3278e08eda4c1591072c7a2d8dc90f21e4f86394e4b2eb002`) as a
reserved text-excluded projector (runtime vision remains disabled for NariQ).
Native CPU NariQ supports a base-matched `MultiRankAdapter` and Prism's
`K4/V4` (`rsq4`) KV cache. NariQ is text-only and CPU-only. X1/X2 device and
quality qualification remain pending.

## Default native model representations

[bonsai-2-5-27b.lock.json](../config/bonsai-2-5-27b.lock.json) pins the Apache-2.0
[`prism-ml/Ternary-Bonsai-2.5-27B-GGUF`](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)
repository at revision `28a7093cc25bc151cc2b284c5570f12ce343fdcf`.
Use `--bonsai-2-5 pq2|ptq1` to select an exact native representation. Automatic
selection reuses a single cached variant. When both or neither are cached,
memory-constrained hosts select PTQ1 and other hosts select PQ2. Native PQ2
prefers the [local quarter-density edit](chat-packages.md#local-weight-edits)
derived from the verified `daisyrose-npu-r16-drw1.gguf` at scale `1.0`.
Automatic discovery falls back to the verified original, then standalone PQ2.
It leaves rejected parent bytes in place so a verified copy can be supplied
before the next launch. An explicit `--daisyrose-lora`
selection requires verification to complete startup. Explicit extra-adapter or
compacted-FFN launches must choose `--daisyrose-lora` or
`--no-daisyrose-lora` so changes in cache availability or memory admission
cannot silently alter the edited composition. An adapter digest may occupy
only one slot. See the
[DaisyRose lock](../config/daisyrose-lora.lock.json).
Runner launches chat with the pinned native Prism runtime. The original Swift
Bonsai 2 publisher engine and Orca rank-one serving paths are retired. See the
[CPU recovery profile and previous-release rollback](development-guide.md#runtime-selection).

| Variant | Filename | Bytes | SHA-256 | Tensors | Notes |
| --- | --- | --- | --- | --- | --- |
| `pq2` (`PQ2_0`) | `Ternary-Bonsai-2.5-27B-PQ2_0.gguf` | `7,253,354,848` | `103a11c94324029d8bae3f8152f30bba414730064cfb77438f8589db72e1aa85` | `851` | `[449 F32, 0 BF16, 402 PQ2_0]`, `ssm_alpha`/`ssm_beta` in `F32` |
| `ptq1` (`PTQ1_0`) | `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` | `5,993,834,848` | `929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe` | `851` | `[449 F32, 0 BF16, 402 PTQ1_0]`, `ssm_alpha`/`ssm_beta` in `F32` |
| `mmproj` (`Q8_0`) | `Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf` | `629,246,976` | `6807ede61d570bb86ba34b756a0fa109edc33668604de867c6ea6d8f1d631903` | — | Byte-identical to the [previous projector](../config/swift-mmproj.lock.json), so verified copies use the same cache path |
| `pq2-mtp` (reserved) | `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf` | `7,492,338,944` | `ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23` | `866` | `qwen35.nextn_predict_layers = 1`, `runtimeWired = false` |
| `ptq1-mtp` (reserved) | `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` | `6,232,818,944` | `e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431` | `866` | `qwen35.nextn_predict_layers = 1`, `runtimeWired = false` |

Use the [offline PQ2 MTP intake](../tools/bonsai/README.md#bonsai-25-mtp-intake) with the
two complete locked files before using the reserved draft. The intake binds
the draft block geometry, shared embedding and vocabulary head against
standard PQ2. Its expected attention, FFN and NextN dimensions follow the
[pinned Qwen35 graph](https://github.com/PrismML-Eng/llama.cpp/blob/41c86f7d6d0ab27c5d0529958d7ee7aa3091309f/src/models/qwen35.cpp#L87-L105).

Bonsai 2.5 uses `qwen35` geometry, Hadamard sign transforms and the verified
projector. The [Prism lock](../config/prism-inference.lock.json) supplies the
exact native runtime. See the [X2 vetting record](evidence/bonsai-2-5-x2-vet.md)
for historical PQ2/PTQ1 observations, the delegated DaisyRose review and its
limits. Independent blinded rubric scoring, full X1/X2 acceptance and reserved MTP
runtime support remain open in [PLAN](../PLAN.md).

## Stop and reopen conditions

Reject file/hash/header mismatches and unsupported graphs or types. Limit the first
compatibility investigation to one working day and one narrow, upstream-supported
repair. That investigation window does not extend the aggregate owner-device
allowances in [validation](validation.md). Custom quantization and backend kernels
are outside this reference bring-up.

Reopen the reference choice if that route cannot produce correct bounded output, exceeds
18 GiB at 8K with reuse off, or later fails the frozen creative, interactive-wait
or measured thermal/fan limits after bounded tuning. Record the failing verdict
and an evidence-bound selection of a compatible fallback (artifact, license,
graph and budget constraints) before provisioning it. Keep candidate benchmarks on CI.

See [PLAN.md](../PLAN.md) for qualification, the [development
guide](development-guide.md) for commands and [licensing](licensing.md) for
redistribution.
