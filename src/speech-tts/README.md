# Rust Qwen VoiceDesign inference

The service runs Qwen3-TTS 1.7B VoiceDesign/Base Talker, CodePredictor, codec and
speaker inference in Rust on CPU. The app prepares models in its native window.
[ASR](../speech-asr/README.md) has a separate build boundary.

`model.lock.json` pins Q8_0 talkers and codec; `model-q4.lock.json` selects Q4_K_M
talkers with the same codec. Callers verify and retain every file before loading.
The bounded GGUF reader validates geometry and packed weights, retains compressed
projections and dequantizes embedding rows on demand.

Inputs are plain text and a voice description. Design/Base weights must identify
`voice_design`/`base`; presets, reference recordings and arbitrary engine options
are unsupported. Output is finite mono 24 kHz PCM, at most 120 seconds. Missing
EOS, exhausted token limits or invalid samples fail speech, even after playback.
The library opens no devices/listeners; its separately supervised process owns
admission, cancellation, deadlines and shutdown. See the
[HTTP contract](../../tools/qwen-tts/README.md#http-contract),
[app controls](../../docs/development-guide.md#speech-setup-and-operation) and
[resource bounds](../../docs/streaming-resources.md#native-speech-generation-and-streaming).

## Voice conditioning

The app selects the embedded `voicedesign-to-base-k0-r1` edit when it owns the
locked Q8_0 synthesis service. This scale-1 rank-one adapter edits the first
Base talker key projection. Design reference synthesis uses the original donor.
The companion verifies the adapter digest and the complete model set before use.
Start chat with `--no-tts-weight-edit` to restore the original Base talker.
From a checkout, use `./scripts/Start-Chat.ps1 -NoTtsWeightEdit`.
Direct companion launches select the edit with `--voice-design-edit`. Q4_K_M
and the quantization evaluation continue to use the original talkers. Held-out
listening and production qualification are pending.

The first request designs a fixed reference phrase with seed 42, independently
of the message. Design weights are released before Base loads; Rust retains
reference samples, speaker embedding, RVQ codes and transcript across the handoff.
These condition subsequent utterances for that profile. The synthesizer caches
up to 32 derived references for its model and codec configuration. Previously
used descriptions can reuse their references and the loaded Base talker.
Restart regenerates references from the same phrase and seed. Conversation IDs
and line breaks do not choose voices.

This follows Qwen's [Voice Design then Clone workflow](https://github.com/QwenLM/Qwen3-TTS#voice-design-then-clone).
Only one talker is resident. Reference/loading/extraction failure releases owned
state and stops speech instead of redesigning each segment's voice.

The production Design-to-Base handoff uses the same ownership routine as the
independent drop-order control. It releases Design before Base weight intake and
keeps one waveform allocation alive through speaker and acoustic extraction,
including failure exits. Bootstrap, codec priming, missing audio after EOS,
generation and output failures clear both the selected voice and retained codec
reference before retry. Successful turns may reuse the exact reference prefix.

## CPU execution

With the default team size, `Synthesizer::load_with_threads` reserves two logical
CPUs, with at least one worker. It and companion `--threads` accept 1–256 as an
explicit team size. A bounded reusable thread pool belongs to the inference
thread. Projections and codec convolutions/
ConvNeXt frames share that team; short convolutions may split output channels.
Independent ranges run concurrently, preserving accumulation order and sequential
streaming history/overlap ownership. `--threads 1` retains serial execution.

Within each utterance, CodePredictor retains its per-layer KV buffer capacities
across acoustic frames. Each frame still begins with empty keys/values and position
zero. Completion, admission failure, cancellation, numerical failure and unwinding
clear the logical state through one scoped guard. The selected Base Talker can
retain the empty workspace between warm utterances. Allocation identity, reset
and fresh-frame replay controls cover ownership. Matched-power measurements
remain necessary for actual-model latency attribution and the observed regression.

Talker and CodePredictor share one decoder workspace across layers, prompt
positions and acoustic frames. Ten vectors retain temporary norm, Q/K/V,
attention/score, projection, residual and gate/up storage. Every consumer
overwrites its inputs before reading them. The gate becomes the SwiGLU output
in place, and O/down projections share one buffer. Predictor frame guards clear
temporary lengths on return, cancellation and unwind. The workspace returns to
the Talker on success or a returned error. Design teardown and dropping the
selected Base Talker release their respective capacities. Reuse removes twelve
temporary allocation sites per decoder step after capacity is available. Output,
RoPE and ternary-fold allocations have their own lifetimes.

For single-row decode with hidden/query/KV/FFN widths `H/Q/K/I` and history
length `S`, the temporary vector lengths total `4 * (3H + 2Q + 2K + 2I + S)`
payload bytes. Tiled prefill widens the batched buffers. Measure the sum of each
vector's capacity in bytes after prefill, at codec delivery and after warm
generation to account for growth and retained overlap. A short predictor frame
can retain the preceding Talker's larger scores buffer.
One returned hidden vector is additional, as are existing KV, folded inputs,
sampler and prefix-cache storage. Literal output/cache bits, poisoned scratch,
changing widths, allocation identity and late-failure recovery provide focused
source controls. They establish neither actual peak/process RAM savings nor
X1/X2 request latency; conservative serving admission remains unchanged.

F32/F16, Q8_0, Q4_K and Q6_K projections decode directly during multiplication,
without whole-weight expansion or activation requantization. Four-row groups
retain per-row rounding/accumulation; SIMD dispatch stays outside block loops.

Base retains one bounded exact reference-prefix snapshot between successful
utterances. Reuse requires identical input-row bits; changed rows, voice
replacement, cancellation or synthesis failure discard it. It retains no generated
continuation state and changes no sampling. The resource contract owns its bounds.

## Native ABI and failure handling

Rust errors expose only fixed synthesis-stage labels and I/O categories, excluding
request text, descriptions and raw model diagnostics. Speech failure leaves chat
available. Readiness covers initial loading; voice-reference/Base setup is lazy.
Cancellation checks bracket prompt projection, layers/codebooks and frame delivery;
the supervisor tears down work already executing.

Each decoder position publishes its KV append only after the complete layer
returns finite output. Projection/adapter failures and unwinding truncate the
provisional append to the previous key/value lengths and position. Invalid cache,
head and projection/bias geometry rejects before publication. These layer-level
controls do not replace complete-model cancellation and recovery qualification.

Codec encoder/decoder transformer positions are also transactional across every
layer and the final normalization/projection. Attention reads only the selected
causal window while eviction waits for a complete finite result. Errors and
unwinding restore all original cache lengths and the committed position, including
signed-zero bits; rollback retains length checkpoints rather than copied KV
tensors. Invalid previous-position geometry rejects before mutation. Four focused
`codec_transaction_` controls retain literal two-layer outputs/cache states,
full-window late failures, cold/fresh recovery and unwind behavior. They supply
model-free correctness controls, not pinned-codec parity or device acceptance.

## Build boundary

Cargo uses the pinned Rust compiler and ordinary Windows linking tools, without
a native speech library or CMake toolchain. The port derives from reviewed
`qwentts.cpp` revision `5916bf7c79dbb4e66fc059cdc507a79a23a28bb4` and its model layout.
Retain MIT attribution in `LICENSE.qwen-core`, applicable GGML terms in
`LICENSE.ggml` and model Apache-2.0 notices.

## Optional Hexagon runtime

Serving is CPU-only. Signed execution requires the independent
[Windows queue ABI](../../tools/hexagon/windows_queue_abi.c) and
[source-bound RPC](../../tools/hexagon/native_rpc/README.md) controls, exact
package/catalog/driver admission, contained execution, a supported Q8 tensor/solver
mapping, immutable placement/cache ownership and validated correlated completions.
Cancellation and failure must retain uncertain buffers through supervised exit.
CPU PTQ1 bitplanes cannot substitute for the signed DSP's tiled Q2 format.

Fixed F32/guarded-Q2 controls do not qualify Q8 prefill, shared KV coherence or
complete Talker/CodePredictor/codec state. These requirements and NPU/GPU serving,
ternary talkers and 48 kHz artifacts remain in [PLAN.md](../../PLAN.md).

## Rust sampler port

`philox.rs` preserves Philox4x32-10 draws, signed seed/subsequence bits and separate
floating rounding. `sampling.rs` preserves reserved-token suppression, a trailing
72-token repetition window, greedy/top-k/top-p selection and stochastic sampling.
Each frame draws one semantic and fifteen acoustic codes. Both profiles use
seed 42, top-k 50 and repetition penalty 1.05:

| Profile | Semantic temperature / top-p | Acoustic temperature / top-p |
| --- | --- | --- |
| Design | 0.9 / 1.0 | 0.9 / 1.0 |
| Base | 0.85 / 0.9 | 0.6 / 0.9 |

Reserved semantic tokens except EOS are suppressed. Exhausting token/context
budgets without EOS fails. Independent scalar fixtures retain tie ordering,
exceptional-float observations and source provenance.

Philox and sampler fixtures call the same safe Rust functions as serving. Their
obsolete C ABI adapters have been removed; all 4,411 Philox draws, 722 masking/
penalty cases (36,540 output words) and 714 greedy cases still bind the original
capture digests and input schedules. The former graph-cache lifetime assertions
also run directly on the safe Rust cache: eviction precedes rebuilding, compute
leases prevent replacement, partial failures clean up and owners stay isolated.
Rust closures and `Drop` now provide the builder/destructor pairing; no raw graph
handles, exported symbols or C callbacks remain in these replay paths.

## Rust speech tokenizer

`tokenizer.rs` preserves the reviewed byte encoder, pretokenization, ranked merges,
special matching and prompt framing. It uses speech-specific tables rather than
Prism's text tokenizer. Bounds are 64 KiB UTF-8 input, 4 KiB spellings, one million
IDs/ranks/table entries, 64 special tokens, 64 MiB unique spelling bytes and
64 million merge-pair probes per encoding. Invalid metadata/encoding publishes
no partial IDs.

All 1,810 captured tokenizer requests now call the safe serving tokenizer directly,
with the original metadata, request schedule, expected IDs and capture digests.
The obsolete opaque tokenizer C ABI adapter is removed. Loading controls share
serving's bounded GGUF intake and exercise candidate cleanup, transactional owner
replacement, duplicate indices, metadata/type failures and all required speech
specials. Owned results remain valid after the tokenizer drops; copy refusal and
safe Rust unwinding release temporary results. Historical optional-key/signed-ID
observations remain separately replayed; production still requires every speech
special key and rejects unsigned IDs outside `i32`.

## Native waveform ownership

WAV samples remain Rust-owned through PCM conversion and HTTP writes. Streaming
may play chunks before a later failure. The resource contract owns scratch,
output limits and successful completion.

## Independent graph observations

`Synthesizer::synthesize_stream_observed` runs the ordinary serving graph with
borrowed, synchronous observations. A cold profile exposes the complete Design
prompt, raw semantic logits before masking/sampling, seeded decisions including
EOS, every Talker layer's committed K/V, each acoustic frame's predictor prefill,
all fifteen raw codebook logits/decisions and complete committed K/V, complete
code frames and the validated reference PCM. Both cold and warm profiles expose
the selected speaker embedding/reference codes and the same Base graph events,
validated output chunks and a final sample-count/rate event. Prompt rows include
all trailing overlays; caches use `[position, kv_head, head_dim]` ordering. Exact
prefix reuse still exposes the complete restored state rather than just a suffix.

The `observation::ARITHMETIC_IDENTITY` identifies the serving arithmetic, including
packed-weight projections and F16 KV. Version 5 includes two-token CodePredictor
prefill with both FFN rows propagated through intermediate layers and the SEANet
voice-reference encoder's reduced-range SIMD ELU. Replay requires the current
candidate identity. Earlier observations retain the identity they recorded.
Before collecting, callers bind exact reviewed
source, compiler/target/executable, worker count, all model locks and input bytes.
Retain independent provider identities, original expected float bits/codes/PCM,
dimensions, tolerances, observation schedule and exclusions. Rust events are not
native-engine captures, and their hashes cannot replace original replay bytes.
Callback work, output and cleanup share the caller's original workload
allowance. Normal serving skips observation and the predictor's diagnostic
K/V snapshots.

Observer refusal stops the request. Unwinding and failures after input admission
discard voice/codec reuse; invalid input preserves the selected voice. Previously
delivered chunks and events remain partial. The final event is valid only if the
method returns `Ok`; refused completion cannot establish a successful capture.
Three `tts_observer_` controls exercise a real miniature two-layer Talker and
two-layer predictor: literal prompt/logit/code decisions, complete cache lengths,
the full 37-event schedule through EOS, refusal/unwind at each graph event and
fresh replay, plus exact-prefix invalidation. These model-free controls do not
exercise a complete pinned codec/speaker graph or qualify audio/listening,
actual-model numerical parity, resources or latency. Independent expected
observations and owning hosted/device acceptance remain required.

Actual-model parity, first-audio/synthesis latency, Q8/Q4 listening, lifecycle,
combined resources and clean-machine acceptance remain in [PLAN.md](../../PLAN.md).
Model-free controls and captured fixtures do not qualify those properties.

## Streaming independent replay

### Prebuilt consumer

Build `bonsai-tts-replay` outside any owner-device qualification allowance:

```powershell
cargo build --locked --release -p bonsai-speech-tts --features rust-qualification --bin bonsai-tts-replay --target aarch64-pc-windows-msvc
& $reviewedReplay --request C:\Replay\request.json --sha256 $reviewedRequestDigest
```

The explicit feature keeps qualification out of ordinary application builds.
The executable opens no audio device and invokes no native reference engine.
Its reviewed JSON request has these required fields, with unknown fields rejected:

| Field | Required value |
| --- | --- |
| `schemaVersion` | `1` |
| `reference`, `candidate` | Objects containing `revision` (40 lowercase hexadecimal characters), `compiler`, `target`, `executableSha256` (64 lowercase hexadecimal characters), and `arithmetic`. Authenticate both builds separately. Candidate target is `aarch64-pc-windows-msvc` and arithmetic is `observation::ARITHMETIC_IDENTITY`; reference arithmetic and image digest must differ. |
| `quantization` | `q8` or `q4`, selecting the complete compiled `model.lock.json` or `model-q4.lock.json`. |
| `models` | Absolute `design`, `base`, and `codec` paths. Bytes and digests come exclusively from that compiled lock. |
| `workers` | Explicit integer from 1 through 256. |
| `cases` | One through eight ordered objects, each containing `text`, `voice`, `packet`, and `retainedVoice`. Each artifact is `{ "path": "absolute path", "bytes": originalByteCount, "sha256": "reviewed original digest" }`. |
| `tolerances` | Six explicit `prompt`, `hidden`, `logits`, `cache`, `speaker`, and `pcm` rules, each `{ "kind": "bits" }` or `{ "kind": "finite", "absolute": nonnegativeFiniteF32, "relative": nonnegativeFiniteF32 }`. |
| `ownerStartedTick`, `workDeadlineTick`, `clockFrequency` | Original owner's Windows performance-counter start, absolute work deadline and frequency. |
| `fixedWork`, `estimatedSeconds` | Nonblank fixed workload declared before starting; conservative 1–240 second aggregate estimate fitting the remaining allowance. |

Text and voice files contain original UTF-8, without stripping whitespace or
changing line endings. Limits are 8,192/4,096 bytes and 2,048/1,024 Unicode
scalars respectively; blank text, NUL and malformed UTF-8 reject. Each original
packet is bounded to 16,777,216,000 bytes. All headers and original input/packet
digests are verified before model loading, with immutable file/ancestor guards
held through consumption. The first case requires `retainedVoice: false`;
subsequent cases require true exactly when the preceding successful voice bytes
match. This supports cold, repeated, edited and changed-voice comparisons in one
process. A mismatch or failed case stops the selection; later cases stay unattempted.

One inherited five-minute owner allowance covers setup, intake, hashing, loading,
all selected comparisons and cleanup. Work ends no later than 270 seconds after
the original start, reserving thirty seconds for forced cleanup, power and
retention. The consumer never renews the clock, compiles helpers or retries a
case. The external native Rust owner must enforce that original process lifetime:
TTS model loading, graph compute and synchronous OS I/O remain nonpreemptible.

The value-free JSON report records request/input/packet identities, each case's
pass/failure/unattempted status and AC, battery-saver and charge observations at
consumer entry/exit and around each candidate synthesis, including unwind.
Unavailable power stays unknown. Aggregate setup, independent reference-arm and
post-retention observations remain the owner's responsibility; equal endpoints
do not prove continuous stability. Performance, production and native retirement
qualification remain false. Retain the original packets, text/voice bytes and
reviewed request with integrity records; summaries or hashes cannot replace replay
inputs. The three `rust_tts_consumer_` controls exercise admission, original-clock
bounds, pinned Q8/Q4 identities, voice transitions and lossless private inputs
without loading a model. Actual independent packets and S1 acceptance remain open.

### Comparator and packet format

`replay::Replay::synthesize` compares the ordinary Rust synthesis graph with an
authenticated original observation packet. It reads expected values through one
fixed 16 KiB buffer and borrows live observations; it allocates no duplicate
tensor, KV cache or waveform, invokes no reference engine and opens no audio
device. Complete prompts/overlays, hidden rows, every raw semantic/acoustic logit,
seeded decisions through EOS, every layer's complete committed K/V, all code
frames, speaker conditioning, reference codes and validated Design/Base PCM are
mandatory. The engine determines the complete event schedule: missing, extra,
reordered or changed expected records fail when matched against live events.

Callers supply reviewed `Binding` identities for both providers: original Git
revision, exact compiler/target, executing image SHA-256 and arithmetic identity.
The header also binds the complete model-lock digest, the complete Design/Base/
codec file digests in that order, effective worker count, exact request digest
and whether an unchanged selected voice must already be retained. The request
digest covers u64 text UTF-8 byte count, text bytes, u64 voice byte count and
voice bytes. The comparator hashes the actual bounded inputs and checks live
worker/voice state before inference. All digest/revision fields must be nonzero;
identity strings are nonempty, at most 1,024 bytes and contain no control
characters. The candidate arithmetic must match `observation::ARITHMETIC_IDENTITY`.
The caller still authenticates the packet, actual executing image/source and
loaded artifacts, retaining immutable file/ancestor guards. Matching claims do
not prove provenance, provider independence or full-model/native parity.

Predeclare separate `Tolerances` for prompt, hidden, logits, cache, speaker and
PCM values. Exact mode preserves all f32 bits, including signed zero and
exceptional payloads. Finite mode rejects nonfinite values or allowances and
uses nonnegative allowances evaluated in f64:
`abs(actual-expected) <= relative.mul_add(abs(expected), absolute)`.
No tensor, position, vocabulary entry or cache layer may be silently excluded.

The version-one format uses unsigned little-endian u64 counts/indices, signed
little-endian i32 codes and original little-endian f32 bits. Phase is one byte:
zero for Design, one for Base. Booleans are one byte, zero or one. Strings are a
u64 UTF-8 byte count plus original bytes without a terminator; arrays are a u64
element count plus complete elements. Rows are an outer u64 row count followed
by each complete float array. Cache is a u64 layer count followed by each ordered
layer index, committed position count, complete key array and complete value
array; arrays retain `[position, kv_head, head_dim]` order. Code frames contain
exactly sixteen i32 values without an additional count.

| Record | Original bytes in order |
| --- | --- |
| Header | Eight ASCII bytes `TTSREPL1`; reference provider; candidate provider; 32-byte model-lock SHA-256; three 32-byte model SHA-256s; 32-byte request SHA-256; worker count; retained-voice boolean; six tolerance rules in prompt/hidden/logits/cache/speaker/PCM order. |
| Provider | 20 original Git revision bytes; compiler string; target string; 32 executing-image SHA-256 bytes; arithmetic string. |
| Tolerance | One byte `0` for exact bits, or byte `1` followed by absolute then relative f32 bits. |
| Prompt | Byte `1`; phase; complete rows; complete trailing rows; maximum cacheable-row count before the byte bound. |
| Semantic logits | Byte `2`; phase; frame index; hidden array; complete vocabulary-logit array; complete cache. |
| Semantic decision | Byte `3`; phase; frame index; i32 token; EOS boolean. |
| Predictor prefill | Byte `4`; phase; frame index; complete cache. |
| Predictor logits | Byte `5`; phase; frame index; codebook index; hidden array; complete vocabulary-logit array; complete cache. |
| Predictor decision | Byte `6`; phase; frame index; codebook index; i32 token. |
| Acoustic frame | Byte `7`; phase; frame index; complete code frame. |
| Speaker | Byte `8`; complete embedding float array. |
| Reference codes | Byte `9`; frame count; each complete code frame in order. |
| PCM | Byte `10`; phase; complete finite mono sample array in playback order. |
| Complete | Byte `11`; total Base sample count; u32 codec sample rate. |
| Terminal | Byte `255`; total event count including Complete; mandatory EOF. |

Only a successful live synthesis return, matching Complete/Terminal and EOF can
grant comparison success. EOF is checked synchronously within the Complete
callback, while ordinary synthesis cleanup still owns reusable voice/codec
state. Mismatch, I/O failure, cancellation and unwind therefore invalidate reuse
after input admission; rejected inputs preserve the prior selected voice. Already
emitted events remain partial. Checks bracket each event, every 4,096 numerical
values and the final EOF probe. Supply trusted regular files or readers with
caller-bounded I/O: cooperative cancellation cannot interrupt a blocked `Read`
call or model compute already executing. Retain the existing contained process
owner, original absolute workload deadline, power observations and cleanup.

Five named `tts_replay_` controls use literal miniature observations with distinct
two-layer K/V, all fifteen predictor codebooks, both phases, signed zero and
known PCM. They cover complete ordering/terminal, all identity boundaries,
truncation/mutations/trailing bytes, numerical rules and sticky cancellation/
unwind. They test the comparator contract, rather than loading complete pinned
codec/speaker models or obtaining independent native captures. Independent
original full-model observations, owning hosted acceptance and device/listening/
resource qualification remain required.

`replay::CaptureWriter` writes the same packet from borrowed original events;
it executes no engine and authenticates no provider. Review `CaptureLayout`
independently against both models before execution: complete Talker/predictor
hidden/vocabulary/layer/KV dimensions, authoritative EOS, speaker width and
codec rate. `CaptureEvent` accepts original contiguous prompt rows and all-layer
F32 cache views without copying complete tensors. `CaptureEvent::from` also
borrows ordinary Rust observations directly; those bytes record Rust execution
only and cannot supply an independent native reference.

The writer enforces cold Design/EOS/PCM teardown order or warm-voice omission,
complete Base conditioning, contiguous semantic frames, every predictor prefill
and all fifteen ordered logits/decisions, sampled-frame identity, all committed
cache positions/extents, finite nonempty PCM and exact delivered sample totals.
Only `finish(actual_provider_result, cancel)` writes Terminal after observed
Complete and the provider's successful return. Refusal, reordered/partial input,
cancellation, I/O failure and caught callback unwinding invalidate the writer.
Retain a packet only after final flush and `finish` succeed. The caller still
owns output I/O bounds, actual provider completion, source/model/input guards,
original aggregate allowance, power and cleanup. This adapter supplies no native
observation ABI or independent pinned-model capture. Five focused `tts_capture_`
controls compare against the literal packet and cover native-compatible borrowed
views, cold/warm schedules, geometry/decision/terminal failures, cancellation,
unwinding and failed flush.

The `speaker_reference_` controls include a complete miniature waveform-to-vector
graph with closed-form embedding answers, in addition to individual primitives.
It exercises all three ordered SE-Res2Net outputs, aggregation, temporal pooling
and final projection. Literal coefficient and quadrature controls distinguish
double-angle baking from the former F32 angles. This graph uses synthetic small
weights; pinned-weight speaker/voice and full native-model parity remain separate.

Reference RVQ encoding rejects nonfinite weights, centroid norms, projected
residuals and every candidate distance before selecting a code. Checked geometry
and code-index conversion reject invalid layouts without substituting centroid
zero. A scoped append preserves the caller's existing codes on failure or unwind;
successful encoding retains the original projection/FMA order, first-index ties,
residual subtraction and codebook-major output. Four `rvq_reference_` controls
provide literal two-layer nearest-centroid answers, grouped/tail ties, finite
overflow refusals, late failure rollback and mutable-geometry rejection. These
synthetic controls do not qualify complete pinned-codec/native-model parity.

The `dac_reference_` controls execute the complete four-block 8/5/4/3 DAC
topology with nonzero overlap and all three dilated residual branches per block.
An independently factored impulse polynomial supplies exact dyadic PCM answers
and a flushed all-zero state across three chunk schedules. A separate nonlinear
final-Snake control checks both finite saturation endpoints. DAC output must be
finite before clipping: an overflowing final projection cannot become apparently
valid full-scale PCM. These small synthetic weights do not supply pinned-codec
observations, listening acceptance or a model-performance verdict.

Four additional `codec_reference_` mathematical controls cover complete miniature
Mimi and decoder transformer layers: biased LayerNorm, erf GELU, signed layer
scales, RoPE positions, SwiGLU, final RMSNorm/projection and committed sliding-window
KV. Separate nonuniform grouped-attention answers use literal probability ratios
`1:2:4` and `1:4:16`; expected outputs do not call serving numerical helpers.
Mimi LayerNorm rejects invalid parameters and finite reduction/output overflow
instead of publishing apparently valid bias-only values after infinite variance.
Successful finite arithmetic keeps its existing operation order. These controls
remain synthetic; original pinned-weight observations and S1 acceptance are open.
