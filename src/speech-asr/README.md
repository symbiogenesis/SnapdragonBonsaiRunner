# Native Qwen3-ASR recognition

The Windows ARM64 `bonsai-speech-asr` executable runs **Qwen3-ASR 1.7B** on CPU.
Rust implements GGUF intake, tokenizer, log-mel frontend, CNN, transformer and
decoder. Cargo builds the executable with the ARM64 MSVC target libraries and
Windows SDK. ARM64 DOTPROD and I8MM dispatch checks host support at runtime and
retains a fallback for each feature.

The app uses the locked Q8_0 recognizer by default. Use `--asr-weight-edit`
to select the 1,463,747,552-byte mixed decoder in `model-decoder-mixed.lock.json`
and its embedded rank-one recovery factors. On first use of this option,
native setup downloads the locked Q8_0 reference and Q4_K_M donor
as needed and constructs the mixed GGUF. The two sources and the generated
file occupy 4,968,608,672 bytes during setup. After publication, setup removes
its freshly downloaded donor and retains the 3,648,778,176-byte reference
and mixed-model pair. Preinstalled donors remain in place. Later launches verify the
generated file directly. Interrupted setup can publish a fully verified stage
or reclaim an incomplete stage before checking free space. If a preinstalled
donor fails its digest, or the donor transfer or disk allowance prevents
derivation, setup can use the verified Q8_0 reference. The Diagnostics view
records the selected recognizer. Use `--no-asr-weight-edit` with the chat launcher to
select the original Q8_0 model and omit recovery. The companion holds the
selected model under its compiled digest for the lifetime of recognition. Intake
checks the bounded GGUF metadata, tokenizer tables, complete required tensor
catalog and aligned, nonoverlapping file ranges while holding an immutable
mapped file guard. It accepts up to thirty seconds of normalized mono 16 kHz
audio, detects language automatically and returns complete text. The graph
discards partial text and resets request state when cancelled. The app owns the
service process and enforces deadlines and memory limits.

The original Qwen model and converted GGUF are **Apache-2.0** licensed; their
immutable source and conversion revisions are recorded in the lock.
The Q8_0 reference file is 2,185,030,624 bytes. Its revision, size and SHA-256
come from the converter publisher's public Hugging Face file metadata.
The transcribe.cpp conversion uses a single GGUF. The MIT-licensed upstream
engine at `4d7c1ccefd39e5a9ea36cca5f8fefc6dcc14b99b` remains an independent
reference for arithmetic, model metadata and token contracts.

Native device qualification of loading, transcription, microphone lifecycle,
quality, accuracy, performance and resources remains pending. Model-free regressions cover family/variant/audio
identity rejection, bounded input and cancellation; compilation and protocol checks
do not establish model qualification.

## Rust graph and source controls

`protocol.rs` implements the automatic-language prompt,
chunk/pad geometry, EOS completion boundary and first-`<asr_text>` envelope split.
The prompt leaves 256 output tokens inside the smaller of the model context and
the current 8,192-token session ceiling. Per-chunk three-stage convolution
rounding retains 390 real audio rows for 3,000 mel frames in 100-frame chunks.

The named `rust_asr_protocol_` controls use literal symbolic prompt expansion,
hand-calculated integer geometry, UTF-8 byte bounds and incomplete/cancelled
output rejection. They need no speech engine or model execution and are not
captured native inference. `rust-protocol.json` binds their scope to the exact
reviewed upstream source bytes; `LICENSE.transcribe` retains MIT attribution.

`intake.rs` admits GGUF v3 metadata and tensors and checks tokenizer table types,
special IDs and Qwen tensor geometry before loading.
Its 64 MiB charged metadata budget, bounded counts/strings, checked arithmetic,
alignment and range checks reject malformed inputs before model allocation.
`rust-intake.json` binds the reviewed native source and ten independent wire/
miniature-catalog controls. The explicitly ignored `rust_asr_intake_pinned_model_index`
case additionally admits the cached 2,185,030,624-byte model's metadata and tensor
index; it does not read every weight, authenticate the file or execute inference.
The caller still owns complete SHA-256 verification and lifetime guards.

`frontend.rs` implements the 16 kHz/128-bin log-mel subset with periodic Hann,
400-point mixed-radix FFT, reflect padding, Slaney filters and per-utterance
normalization. Checkpoint window/filterbank tensors override generated tables.
Cancellation and invalid input publish no partial features. Seven mathematical
`rust_asr_frontend_` controls cover independent DFT answers, reflection, tables,
layout, normalization and cancellation; `rust-frontend.json` binds source identities.
The [original native package inventory](native-sources.json) preserves 1,718
immutable file identities, including GGML, build inputs and notices, for
independent upstream evidence. Selected compiled/preprocessed/generated-source
closure remains a separate requirement for original native observations.

`tokenizer.rs` now provides bounded Qwen2 pretokenization, ranked byte-level BPE
and literal GPT-2 byte decoding, with a GGUF extraction entry point that first
admits the complete model index. It preserves first-occurrence duplicate entries,
leftmost merge ties, missing-merged-piece byte fallback and split UTF-8 bytes.
It does not recognize special-looking input as prompt controls; decoding retains
their literal spellings. The pinned Unicode category table is part of the
tokenizer definition and does not change with the host Rust Unicode version.
Only absent/empty/`qwen2` pretokenizer metadata is admitted by this replacement.
Focused `rust_asr_tokenizer_` controls use literal Unicode splits, byte answers and
hand-calculated miniature merge schedules; `rust-tokenizer.json` binds their
source and scope. Complete pinned-vocabulary observations and owning-crate
acceptance remain necessary.

`decoder.rs` implements a complete independent scalar causal decoder: token/audio
prefill, GQA, per-head Q/K RMSNorm, temporal NeoX RoPE, SwiGLU, tied output logits
and isolated session state. Its GGUF loader reads F32/F16/Q8_0 decoder projections
and F32 normalization vectors from the admitted tensor ranges. Projection and
convolution loading preserve GGML's omitted trailing unit axes, matching catalog
admission; literal F32/F16/Q8_0 wire controls cover one-row matrices and
one-channel kernels. F16 and F32 cache
policies are explicit; the native engine defaults to F16. No cache append becomes
visible until every layer and the logits succeed. Step failure/unwind preserves
all committed KV bits, while failed prefill resets the entire attempted prompt.
The `rust_asr_decoder_` controls cover signed matrix answers, real wire ranges,
binary16 rounding/overflow, uniform grouped attention, complete cache/reset and
cancellation/unwind. `rust-decoder.json` identifies this scalar arithmetic
separately from native activation requantization and flash attention.

Rust model loading passes the caller's cancellation/deadline check through each
GGUF index scan, including buffered vocabulary/merge entries and tensor ranges,
before any initial seek and before returning the complete index. Cancellation
returns `Interrupted` without admitting a partial index; a new load starts at the
original file header. Two `rust_asr_intake_` controls cover pre-cancelled graph and
tokenizer intake without source I/O and cancellation while metadata is buffered.
These checks do not bound a blocking OS read or qualify actual-model cancellation;
the caller still supervises the original absolute lifetime.

Prompt prefill evaluates the tied vocabulary projection only at the final
position, matching the pinned native graph's selected output. Earlier positions
retain all block, final-normalization and cache-commit validation; only their
discarded vocabulary outputs are omitted. Literal controls cover unused-head
overflow, exact cache contents, final-head failure/reset and fresh replay. This
removes redundant source work without establishing measured model latency.

`encoder.rs` now implements the full scalar CNN/transformer graph: three
kernel-three stride-two convolutions, independently padded chunks, channel/frequency
flattening, per-chunk positional sinusoids, ragged-tail trimming, full bidirectional
attention, biased layer normalization/GELU FFNs and the decoder-width output head.
Its GGUF loader rejects different frontend metadata and preserves checkpoint
window/filterbank tensors. `encode` consumes Rust frontend mel spectrograms directly.
The `rust_asr_encoder_` controls cover hand-calculated convolution edges, GELU,
normalization, bidirectional attention, sinusoidal positions and complete chunk-tail
output, including failure/cancellation replay. The F16-operand/F32-sum convolution,
f64 erf-based GELU and F32-activation Q8 projections have distinct arithmetic
identities in `rust-encoder.json`; they do not establish native optimized-kernel
or full-model parity.

Each convolution now narrows kernels and im2col activations to nearest-even
binary16, matching the pinned `ggml_conv_2d` operand boundary, including F32
kernel conversion by its F16 dot provider. Kernels narrow once during encoder
admission; each stage narrows the preceding GELU output separately. Biases and
scalar accumulation retain F32. Independent dyadic tie/subnormal/overflow and
two-stage GELU controls cover this correction. Candidate arithmetic is v2;
old v1 packet identities reject rather than being reinterpreted. Native SIMD
reduction order, complete model parity and S2 acceptance remain pending.

`rust_engine::RustRecognizer` composes the complete Rust graph. It loads all
components through one immutable model-file handle and enforces the selected
16 kHz PCM, automatic-language prompt, output budget and repetition rules,
lowest-ID greedy ties, mandatory EOS and bounded complete-transcript contract.
Every request clears all KV/position state at entry and on success, failure,
cancellation or unwind. Six `rust_asr_engine_` controls exercise a miniature
Rust frontend/CNN/transformer/decoder graph with known EOS, plus numerical
driver boundaries and reset/cancellation. `rust-engine.json` binds the
arithmetic and qualification limits.

Prompt intake retains the three admitted audio IDs from the model metadata,
including a selected later duplicate spelling; chat-role IDs retain the first
vocabulary occurrence, as in the pinned native provider. A literal duplicate-ID
control covers this distinction without loading a model or executing C++.

## Build and qualification

Source launch and release packaging use the default `rust-service` feature and
the `bonsai-speech-asr` executable. The portable package stores it as
`bin/bonsai-asr.exe`. The companion's `--version` reports
`Name: "bonsai-speech-asr"`, `Provider: "rust"`, its `ArithmeticIdentity` and
`ProductionQualified: false`. For a standalone build and owning-crate checks:

```powershell
cargo build --locked --package bonsai-speech-asr --bin bonsai-speech-asr --release --target aarch64-pc-windows-msvc
cargo clippy --locked --package bonsai-speech-asr --all-targets --release --target aarch64-pc-windows-msvc
```

Select only named focused controls for local execution; full suites stay CI-only.
For example, after the build, `rust_asr_engine_complete_rust_pipeline_eos_and_fresh_replay`
exercises the complete miniature Rust graph and session reset without models.

An explicit qualification service uses the same graph, compiled model lock,
immutable file/ancestor guards, protected credentials, bounded loopback protocol
and native Windows ARM64 host requirement:

```powershell
cargo build --locked --package bonsai-speech-asr --no-default-features --features rust-qualification --bin bonsai-asr-rust-qualification --release
```

Both services accept `--model`, `--token-file`, optional `--port` and optional
`--threads 1..=256` (`RustRecognizer::load_with_threads`
defaults to `(8, 10)` decode/batch threads on 12-core X1 and `(8, 16)` on
18-core X2 while keeping `ARITHMETIC_IDENTITY` unchanged via bit-exact non-FMA
`fearless_simd` `1x4` / `4x8` tiles, 4-frame `mixed_fft_4`, batched encoder and
causal prefill, and `row_workers`). `--version` identifies the separately built
qualification companion as `bonsai-asr-rust-qualification`. Active service
inference still requires a contained process owner, an absolute deadline and
verified teardown.

Owning hosted build/link acceptance, independent numerical observations and
actual-model transcript/state, microphone integration, quality and resource
comparisons remain pending in [PLAN S2](../../PLAN.md#complete-c-retirement).

### Independent numerical replay boundary

`RustRecognizer::transcribe_observed` exposes the Rust provider's complete
normalized mel features, trimmed encoder rows, exact prompt IDs/audio injection
range, and every generation position's full vocabulary logits, greedy selection
and all layers' committed K/V. The EOS decision is observed before unconditional
request reset. `Session::layer_count` defines the complete cache inventory; each
layer is read in `[position, kv_head, head_dim]` order. Values are borrowed only
during the synchronous callback. The engine allocates no capture or duplicate
cache and does not expose mutable state. Normal service inference installs no
capture writer.

The caller owns the independent observation provider and replay packet. Before
collecting any values, bind the reviewed source revision, compiler/target and
executable digest, complete verified model lock/file identity, exact PCM bytes,
`ARITHMETIC_IDENTITY`, F16 KV policy and ordered observation schedule. Retain the
original expected observations, their independent provider/source identities,
dimensions, float bits, tolerances and exclusions; hashes alone cannot replace
the replay inputs. This API supplies observations of Rust execution and grants no
native parity verdict. Native frontend/layerwise/logit/KV captures still require
an independent provider and owning qualification.

Callbacks may compare or stream data without retaining an entire second cache.
Their work, power observations, output and cleanup share the original declared
workload allowance. Callback errors, panic and cancellation clear all committed
state and publish no partial transcript; previously emitted events remain an
incomplete failed capture. Four focused `rust_asr_observer_` controls check literal
mel/encoder/prompt/logit answers, all bits of distinct two-layer F16 caches,
every generation step, refusal at each boundary, unwind, cancellation and fresh
replay. These are mathematical miniature-graph controls, with no model loading or
native inference observation.

### Streaming independent replay

`replay::Replay` compares an authenticated retained observation stream directly
with `RustRecognizer::transcribe_observed`, using one fixed 16 KiB input buffer
and borrowed candidate tensors/caches. The caller supplies reviewed `Binding`
identities for both independent and candidate providers (source revision, exact
compiler, target, executable SHA-256 and arithmetic), the complete verified model
SHA-256 and normalized mono PCM SHA-256. The packet header must match them exactly.
`transcribe` hashes the actual f32 little-endian PCM before execution. The caller
still authenticates the expected packet, the actual candidate image/source and
loaded model, retaining immutable file/ancestor guards. Matching claims alone do
not establish provider independence, source provenance or native parity.

Declare separate frontend, encoder, full-logit and complete-KV tolerances before
the comparison. Each is either exact f32 bits (including signed zero and
exceptional payloads) or finite absolute/relative tolerance, evaluated in f64 as
`abs(actual-expected) <= relative.mul_add(abs(expected), absolute)`. The header
also binds these rules. Finite mode rejects NaN/infinity and negative/nonfinite
allowances. No stage, vocabulary entry, decoder position or cache layer may be
excluded by this format; a separately reviewed exclusion needs a new explicit
contract rather than truncating the stream.

The version-one wire format is deliberately simple for an independent producer.
Integers are unsigned little-endian: counts/indices are u64, token IDs and f32
bits are u32. Strings have a u64 UTF-8 byte count and no terminator. Numeric arrays
have a u64 element count followed by original f32 bits. No padding is present.

| Record | Bytes in order |
| --- | --- |
| Header | Eight ASCII bytes `ASRREPL1`; reference provider; candidate provider; 32-byte complete-model SHA-256; 32-byte PCM SHA-256; four tolerance rules in frontend/encoder/logits/cache order. |
| Provider | 20 original Git revision bytes; compiler string; target string; 32 executable SHA-256 bytes; arithmetic string. Identity strings are nonempty, at most 1,024 bytes and contain no control characters; all-zero revisions/digests are rejected. |
| Tolerance | One byte `0` for exact bits, or byte `1` followed by absolute then relative f32 bits. |
| Frontend | Byte `1`; frame count; complete bin-major mel array. |
| Encoder | Byte `2`; row count; width; complete time-major encoder array. |
| Prompt | Byte `3`; ID count; all token IDs; audio-placeholder start and exclusive end. |
| Decoder | Byte `4`; generation index; full vocabulary-logit array; greedy token ID; committed position count; layer count; then each ordered layer index and complete key/value arrays, in `[position, kv_head, head_dim]` order. |
| Terminal | Byte `5`; decoder-record count; transcript UTF-8 byte count; exact complete transcript bytes (at most 128 KiB); mandatory EOF. |

Exactly one frontend, encoder and prompt record precede contiguous decoder
indices beginning at zero. Every decoder record binds all committed positions
and every layer; the EOS decision is included. Only a successful engine return,
matching terminal transcript and EOF complete a comparison. Reordered/duplicate,
missing/truncated, mismatched or extra records fail; failure is sticky. Engine
failure, cancellation, observer I/O failure and unwind retain the engine's complete
reset contract and cannot turn a partial stream into success. Cancellation checks
occur between records, every 4,096 numerical values, during terminal transcript
intake and after the final EOF probe. Supply a trusted regular file or another
reader with caller-bounded I/O and an absolute deadline: a blocking `Read`
implementation cannot be interrupted cooperatively. Comparison and retained
bytes share the original workload/deadline and evidence-retention rules.

Seven named `rust_asr_replay_` controls use literal mathematical miniature-graph
answers, including distinct two-layer F16 caches and known RoPE zero signs. They
cover complete/fresh replay, identity/PCM/tolerance changes, every record boundary,
cache bits, truncation/trailing bytes, sticky ordering failures and cancellation/
unwind while the decoder is active, and cancellation during terminal/EOF intake.
They establish streaming comparison behavior; they provide no full-model or
native-engine observation. Independent complete
native captures and owning hosted/model/device qualification remain pending.

### Prebuilt independent replay consumer

`bonsai-asr-replay` is an explicit Rust-only consumer of one retained complete
`ASRREPL1` packet. Build it before any owner-device allowance begins:

```powershell
cargo build --locked --package bonsai-speech-asr --no-default-features --features rust-qualification --bin bonsai-asr-replay --release --target aarch64-pc-windows-msvc
```

The prebuilt executable accepts exactly `--request <absolute-json-path> --sha256
<reviewed-request-sha256>`. Its single JSON report goes to standard output on
success, refusal, numerical failure or caught unwind. Capture that report within
the original allowance and preserve failed/no-go results. A report write failure
returns failure; an absent report establishes no verdict. The request is bounded
to 64 KiB, rejects duplicate/unknown fields and has this schema (the strings below
describe required reviewed values, rather than supplying replay evidence):

```json
{
  "schemaVersion": 1,
  "reference": {
    "revision": "40 lowercase hexadecimal Git revision characters",
    "compiler": "exact independent compiler identity",
    "target": "exact independent target",
    "executableSha256": "64 lowercase hexadecimal digest characters",
    "arithmetic": "reviewed independent provider arithmetic identity"
  },
  "candidate": {
    "revision": "40 lowercase hexadecimal reviewed Runner revision characters",
    "compiler": "exact candidate compiler identity",
    "target": "aarch64-pc-windows-msvc",
    "executableSha256": "64 lowercase hexadecimal digest characters for this replay executable",
    "arithmetic": "arithmeticIdentity from the candidate revision's rust-engine.json"
  },
  "model": "C:\\Models\\Qwen3-ASR-1.7B-Q8_0.gguf",
  "pcm": { "path": "C:\\Replay\\original.f32le", "bytes": 804, "sha256": "reviewed digest" },
  "packet": { "path": "C:\\Replay\\original.asrrepl", "bytes": 1, "sha256": "reviewed digest" },
  "tolerances": {
    "frontend": { "kind": "bits" },
    "encoder": { "kind": "finite", "absolute": 0.0, "relative": 0.0 },
    "logits": { "kind": "bits" },
    "cache": { "kind": "bits" }
  },
  "ownerStartedTick": 1,
  "workDeadlineTick": 2,
  "clockFrequency": 1,
  "fixedWork": "Describe the one selected PCM replay, verification, loading and cleanup.",
  "estimatedSeconds": 240
}
```

Set `candidate.arithmetic` to the exact `arithmeticIdentity` in the reviewed
candidate revision and check it against `ArithmeticIdentity` from the matching
qualification service's `--version` receipt. Pin the replay executable's own
digest in `candidate.executableSha256`. Earlier packets retain their recorded
provider identities. [ASR arithmetic contract](rust-engine.json)

Supply the original owner's Windows performance-counter start, frequency and
absolute work deadline. This consumer admits only the ordinary five-minute
owner workload: work ends at most 270 seconds after that original start, leaving
at least thirty seconds for the owner's forced cleanup, report retention and
aggregate power observations. The conservative estimate must be 1 through 240
seconds and fit the *remaining* work allowance at intake. Setup is charged to the
same start; the consumer cannot renew it. The estimate and fixed work must be
reviewed before starting. An external Rust process owner must enforce that
original lifetime because synchronous OS file/output I/O cannot be preempted by
cooperative checks. The executable neither compiles helpers nor retries work.

The consumer verifies its actual executing image, the compiled model lock's
complete pinned bytes, the original raw mono 16 kHz f32 little-endian PCM, and
the entire retained packet with immutable file/ancestor guards. It bounds PCM
to 201 through 480,000 samples and the retained packet to 16 GiB. The packet's
source/compiler/target/arithmetic/model/PCM/tolerance header must match the
reviewed request before Rust model loading begins. All stage, generation and
complete-cache comparisons and terminal/EOF validation then use `Replay`.
Reference arithmetic must differ from this Rust scalar provider and reference
and candidate image digests must differ. Those checks prevent obvious
self-comparison; they cannot authenticate source independence or compiler
provenance. The owner still authenticates both reviewed builds and original
reference observations. No native packet is generated or substituted.

The report retains the request digest, phase, value-free failure kind and
entry/exit AC, battery-saver and charge snapshots, preserving unavailable values
as unknown. It records a successful transcript by length and digest, without
duplicating text. Its power scope covers only this consumer; aggregate setup,
reference-arm and post-retention power remain the owner's separate observations.
Equal endpoints do not prove continuous stability. Performance eligibility,
production qualification and native retirement stay false. Retain the reviewed
request plus original packet/PCM and their integrity records for independent
replay; one summary or hashes alone cannot replace those inputs. Three focused
`rust_asr_consumer_` controls cover request identity/shape, inherited deadline/
estimate admission and literal PCM bit/boundary handling. They load no model and
supply no independent native or full-model acceptance.

### Original observation packet writer

`replay::CaptureWriter` writes the same `ASRREPL1` format from provider-neutral
borrowed slices. An independent provider supplies every frontend/encoder value,
prompt ID, raw generation logit and complete ordered layer cache; it needs no
Rust decoder `Session`. Before capture, supply reviewed `Binding`, `Tolerances`
and `CaptureLayout` values, including complete vocabulary, layer count, KV width
and the verified model's EOS ID. The writer checks exact dimensions, contiguous
positions, complete layers, lowest-ID finite greedy decisions and final EOS.
It cannot infer omitted model layers from a partial first snapshot.

The writer copies no tensor or cache and uses one fixed 16 KiB output buffer.
`CacheValues::F16` borrows original binary16 words and widens them one scalar at
a time, retaining zero signs and exceptional payloads without an expanded cache.
It checks caller cancellation between records and every 4,096 numerical values;
caller-owned output I/O still needs an absolute deadline. Ordering, geometry,
write, cancellation and caught-callback-unwind failures are sticky. Pass the
actual successful complete provider result to `finish` after its cleanup/reset;
only successful finalization and flush permits retaining the packet as complete.
Failed output remains an incomplete capture, even if some bytes were written.
Binding/layout claims, provider success and actual source/model/PCM ownership
still require independent authentication. The writer supplies no model evidence.

The pinned `transcribe-cpp` 0.4.1 Rust API and `transcribe.h` currently expose
no numerical observation callback. Qwen's `decoder.cpp` keeps `step.logits`
internally while reading back `step.argmax`; its debug dumps do not supply all
generation logits and complete all-layer committed KV. A reviewed upstream
observation ABI and its source/build/lifetime qualification remain necessary
before this writer can consume complete native observations. No native capture
was performed or synthesized. Five `rust_asr_capture_` controls cover original
literal packet bytes, replay compatibility, missing/changed state, EOS/success,
sticky refusal/unwind and bounded-buffer write/flush failures.
