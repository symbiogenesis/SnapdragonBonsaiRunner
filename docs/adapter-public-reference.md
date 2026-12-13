# Independent public-pack authoring reference

The immutable public pack supplies a concrete reconstruction candidate for all
48 SSM A vectors. This is source preparation, with no successful reconstruction
claimed. The existing authenticated-original-input intake remains separate.

The publisher describes its evaluation checkpoint as an
[FP16 expansion of the packed ternary representation](https://github.com/Continuum-AI-Corp/OrcaBonsai-27B-Uncensored/blob/703028bb7fba03496e796b144839b161cf0f5409/README.md#L237-L241)
and says that the [unfolded checkpoint is not shipped](https://github.com/Continuum-AI-Corp/OrcaBonsai-27B-Uncensored/blob/703028bb7fba03496e796b144839b161cf0f5409/README.md#L680-L683).
Those facts permit an independent public reconstruction attempt; they do not
authenticate the author's original checkpoint bytes or conversion invocation.

The native `bonsai-tools native-reference` command and dependency-free Rust
`bonsai-reference-numerics` helper implement exactly one declared recipe,
`public-mlx-f16-inverse1024-f16-rust-scalar-f32-dot-v2`, before seeing payload results.
Schema-2 packets bind this exact arithmetic identity.

1. Verify the complete immutable 8,595,477,990-byte public MLX safetensors file's
   SHA-256 before reading its bounded header, then rehash a read-only handle held
   throughout numerical reconstruction. Require distinct tensor names, exact
   nonoverlapping extents, canonical 48 locations, U32 weights `[5120,384]`, F16
   scales/biases `[5120,48]`, binary signs `[6144]` and declared grouped layout.
2. Decode little-endian two-bit lanes with group128 affine arithmetic. Require
   codes 0, 1 or 2, exact raw F16 `bias=-scale`, finite `abs(scale)<=32752`.
   Evaluate in F16, then widen to F32. The immutable MLX
   [dtype selection](https://github.com/ml-explore/mlx/blob/7a1d4f5c12ac82f4b4d0a6e71538d89ca0605247/mlx/ops.cpp#L5105)
   and [affine kernel](https://github.com/ml-explore/mlx/blob/7a1d4f5c12ac82f4b4d0a6e71538d89ca0605247/mlx/backend/metal/kernels/quantized.h#L2701-L2760)
   support the F16 output stage. In this restricted ternary domain, products and
   sums are exactly representable; fused versus split affine evaluation cannot
   select a different numeric value. The fixtures check every accepted F16 scale,
   including signed zero, against an independent FMA oracle. Code3 is rejected.
3. Apply F32 increasing-span block1024 Hadamard butterflies, normalization 1/32,
   then signs, following the public [inverse transform](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-mlx-2bit/blob/fcba37d2117a7077eac6b613b2668d14d9779edd/runtime/runtime.py#L16-L28)
   and pinned MLX [CPU transform](https://github.com/ml-explore/mlx/blob/7a1d4f5c12ac82f4b4d0a6e71538d89ca0605247/mlx/backend/cpu/hadamard.cpp).
   Round the reconstructed matrix to F16 storage, then widen to F32. This final
   storage round and the exact transform/reduction order are explicit candidate
   assumptions; the public exporter does not identify the original serialization,
   MLX version or BLAS build. No alternative precision or channel permutation runs.
4. Verify the approved adapter and selected public direction against repository
   locks. Normalize that F32 direction using a sequential F64 sum/square root
   rounded once to F32, and check all 129 B factors separately.
   Compute F32 `r @ W`, as in the publisher's
   [A/B export](https://github.com/Continuum-AI-Corp/OrcaBonsai-27B-Uncensored/blob/703028bb7fba03496e796b144839b161cf0f5409/scripts/export_gguf_lora.py#L254-L269),
   with a sequential F32 multiply/add reduction without FMA in the pinned Rust
   helper. Compare every one of
   all 48 A vectors under the unchanged `1e-5 + 1e-5 * abs(reference)` bound. Finish
   all numeric comparisons and retain disagreements; never search variants or
   enlarge a tolerance after observing results.

The retired `ptq1-public-authoring-reference.yml` hosted workflow
ran only on GitHub-hosted `windows-11-arm` from `main`. Its default path built
the Rust helper and checked small independent math, parser and admission
fixtures. The `run_reconstruction` dispatch input selected the full
public-input attempt. A fresh attempt needs a reviewed hosted producer bound
to the source, inputs and execution lane listed here. The reconstruction
command enforces its lane and a single absolute 40-minute deadline between
bounded operations. It reads weights as data and leaves them in an external
runner-temp data directory. The selected evidence goes in a separate,
non-overlapping runner-temp directory so uploads exclude weights and scratch.
The native producer rejects unknown request fields and checks overlap using
resolved existing directory ancestry. Git storage and ambiguous Windows path
components are rejected before data or evidence is written.

Retained evidence includes exact source/input identities, compiler and native
policy/helper source/executable identities, the declared normalization/reduction,
per-site input and candidate-F16 matrix
hashes, the bounded raw model header, actual per-site dtype/shape/absolute byte
extents, all 48 independently produced little-endian F32 A files, shipped-factor
hashes and complete metrics. A failure retains its stage and partial results.
Archive and independently review the exact raw output before artifact expiration.

The producer also retains `replay-source/source-manifest.json`. New schema-2 source
manifests seal the original seven selected source files plus the six native Rust
reference modules. Historical schema-1 manifests retain their exact seven-file
selection: producer, format adapter, independent auditor, recipe pins, approved
adapter/direction locks and the unchanged Rust numerical source. Its terminal
report binds the manifest's SHA-256. The upload includes that finite source subtree,
so later checkout line endings do not destroy replayability. Validation failures retain a bounded fixed
reason; arbitrary HTTP, OS and library exception text is excluded.

`bonsai-tools native-reference` with `operation: public-replay` independently
replays the retained comparisons in Rust. The PowerShell entry point forwards
parameters to that command. It verifies the complete
approved adapter and direction bytes, producer scripts, selected source/run,
raw configuration/header, exact all-48 inventory and source tensor descriptors,
every retained A file and all 129 B factors. Its separate GGUF reader and scalar
comparison loop check every reported metric under the unchanged bounds. Valid
losing results remain losing results. A missing complete result cannot pass.
The receipt hashes the exact report and toolchain bytes the auditor checked.
An independently retained digest can pin either input before parsing. The
historical hosted workflow retained this replay after a complete match or
disagreement.

The hosted producer keeps its original forty-minute aggregate allowance,
HTTP-200-only fresh intake and thirty-second transfer idle bound. It holds the
fully rehashed model through a read-only, non-share-write handle during all 48
sites. Native parsing and orchestration do not change the scalar-v2 arithmetic
or relabel historical source/executable identities. Archived producer code is
always data; replay executes the current independently selected Rust auditor.

Focused local controls, after building the native tools outside any device
qualification allowance:

```powershell
cargo test --offline -p bonsai-tools --lib native_reference::
cargo test --offline -p bonsai-tools --test integration native_reference::public_pack_
cargo test --offline -p bonsai-tools --test integration native_reference::public_audit_
```

The compatibility fixtures create finite synthetic inputs and call native policy;
complete inventories and the public reconstruction remain in their hosted lane.

An independent reviewer can repeat it without a Python runtime, a model download or another
model workload. The current trusted auditor automatically checks the retained
source bundle as data, including its exact finite inventory, types, lengths and
digests; it executes none of the archived producer code. Parsed retained recipe
pins must equal the reviewer's independently selected recipe, and adapter/direction
locks and payload identities still need to match. Require the retained source bundle and matching raw producer bytes, including
line endings:

```text
pwsh -NoLogo -NoProfile -File tools/native-reference/audit_public_reference.ps1 -EvidenceDirectory ABSOLUTE_RETAINED_DIRECTORY -Adapter VERIFIED_APPROVED_ADAPTER -Direction VERIFIED_PUBLIC_DIRECTION -ExpectedSourceRevision FULL_REVISION -ExpectedRunId RUN_ID -ExpectedRunAttempt ATTEMPT -ExpectedReportSha256 RETAINED_REPORT_DIGEST -ExpectedToolchainSha256 RETAINED_TOOLCHAIN_DIGEST
```

Select the producer and digests from separately authenticated artifact records.
The receipt records successful comparisons as `reportPinVerified` and
`toolchainPinVerified`. The pin parameters are optional for historical packets
that lack a separately retained digest. Replay rejects duplicate request fields
and unrecognized field names so a misspelled pin cannot silently go unchecked.
The replay does not reopen the public model pack or independently reproduce the
matrix reconstruction. Input tensor and candidate-matrix digests remain
declarations tied to that separately reviewed producer. Automatic scalar replay
is evidence for the independent review and does not itself perform that review.

A complete all 48 match would establish reproducibility of this public-input
candidate at the fixed bound. It would leave authenticated original-run
provenance, authoring-to-native writer mappings and residual captures,
loaded-zero/nonzero logits/state, independent quality, performance and promotion gates
pending. The report keeps those qualification/default flags false even on a
numeric match. Owner-device execution is outside this hosted reconstruction lane.
