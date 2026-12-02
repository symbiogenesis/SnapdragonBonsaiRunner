# PTQ1 correctness replay and Rust checker builds

The former owner-laptop PTQ1 smoke executed one publisher and one Rust process
on input token `248045`, with one selected Rust backend and one/four row
workers. Both arms used the same adapter condition (`standard` at 1.3,
`loaded-zero`, or `no-adapter`). The live publisher comparison is retired.
`bonsai-tools native-qualification` reports the historical selection with
`Status: "retained-reference-only"` and zero scheduled samples. A capture
request for that selection rejects before source intake or model work.

The active DaisyRose control uses the current Prism checker. The owner can
dispatch [Foundation](../../.github/workflows/foundation.yml) on `main` with
`prepare_daisyrose_checker: true` and the other inputs at their defaults. That
job runs `build-tools` with `operation: "ptq1-capture"` to build
`swift_model_check.exe` from the exact Prism source tuple in
`config/prism-inference.lock.json`. Its `capture-tools.json`
schema 4 binds `RunnerRevision`, `RustSource`, the pinned `RustToolchain`,
`BuildFeatures` and `CheckerFeatures` both equal to `["parallel-rows"]`,
`SupportedRowWorkers: [1,4]`, compiler and linker identities, and a single file
record for the checker. The `daisyrose-checker-<run>-<attempt>` artifact holds
those two files. The separate `daisyrose-runner-tools-<run>-<attempt>` artifact
holds the exact `bonsai-tools.exe` used by the build. Review the source commit,
run and attempt, and the `daisyrose-checker-build-<run>-<attempt>` receipt.
Check `RunnerRevision`, `CaptureReceiptSha256`, and the byte length and SHA-256
in `MaintenanceTool` before launching the downloaded helper. Keep the helper
outside the checker directory. Owner execution verifies the checker receipt,
Prism source, and checker ARM64 identity. The packaging job executes no model.
The prebuilt helper and original owner clock are mandatory under the
[device workload rules](../../docs/validation.md).
The current checker also implements Bonsai 2.5 request timing. The
[source-attribution contract](../../docs/validation.md#bounded-source-request-attribution)
records the pending Runner handoff and the original Swift/Orca timing contract.

Historical schema-2 and schema-3 bundles bind the original collector,
independent public-header ABI fixture/provenance and native runtime pins.
Keep those exact inputs for legacy receipt/ABI verification and replay.
`fixtures/collector-abi-v1.txt` contains all 369 original native observations.
The collector source remains available for verifying historical receipt
digests. The current hosted build has no collector compile, package or DLL
loader step. The original capture retained the pinned `0xaf143cd8` sequence-zero
header, 16 FP16 K/V layers and 48 F32 convolution/recurrent layers. The Rust
comparator still checks all 129 files and 39,504,384 finite values, using
`1e-3 + 1e-3 * abs(reference)`. Claimed greedy IDs must match the first
maximum independently recovered from the retained logits. The bounded parser
rejects unconsumed state bytes and changed layout, control conditions or extents.

The retained-file auditor is fixed to numerical run `41568281287` at Runner
`469f57b`. The auditor downloads the original evidence archive,
verifies its authenticated producer and artifact digest, and checks every unique
regular ZIP member against the 155 frozen inventory entries. The
tracked inventory is copied producer metadata; it supplies expected identities
for the cloud check and does not itself prove that retained payloads match.

After checking the original comparator source as immutable data by SHA-256, the
audit replays the native replacement against retained native/Rust data
and requires its complete report to
equal the original comparison, including payload, native-state, control/stdout
hashes and the explicit NEON/four-worker/standard-1.3 condition. Its artifact
contains the audit, file manifest, producer metadata and original/replayed
comparison reports. Focused synthetic controls cover archive and producer rejection.
No model, reference executable or checker runs.

A successful cloud audit preserves the original runtime/source execution;
it supplies no new device trial, renewed owner allowance, full-context, adapter
provenance, quality or default-promotion qualification. This fixed auditor does
not qualify later numerical captures.

## Active PQ2 DaisyRose CPU replay

### Capture on a target device

Use a prebuilt, source-bound `bonsai-tools` from the reviewed Runner revision
and the hosted checker package above. Before starting, record one backend
and worker count, the exact checker receipt digest and Runner revision, the
installed model and adapter paths, and a conservative estimate for the
fixed work. Use one allowance capped at 300 seconds. The capture reserves
70 seconds for each of the three fresh checker processes (55 seconds to
execute each arm), 30 seconds for comparison and retention, and the
remaining time for setup and intake. Verify that the complete workload fits
before admission. Complete compilation and network preparation before the
trial. Preserve any failed attempt and its original deadline.

At the start of the declared workload, before setup or CLI intake, record
`[System.Diagnostics.Stopwatch]::GetTimestamp()`, the matching
`[System.Diagnostics.Stopwatch]::Frequency`, and
`[DateTime]::UtcNow.ToString('o')` on the target machine. Use the original
values as `ownerStartedTick`, `ownerClockFrequency`, and
`ownerStartedUtc`. Set `ownerWorkSeconds` to the original allowance, and
pass the original `workDeadlineTick` when a supervisor imposes an earlier
absolute monotonic cutoff. The capture accepts the smallest allowance and
charges the greater of the UTC and monotonic elapsed times. Retain the
owner's AC, battery-saver, and charge observations from the original start
as available, with unavailable observations recorded as unknown.

Pass this request to `bonsai-tools native-qualification --request` on native
Windows ARM64. Substitute reviewed paths and identities. Choose `scalar` or
`neon` and `1` or `4` row workers before declaring the workload.

~~~json
{
  "operation": "daisyrose-cpu-capture",
  "evidenceDirectory": "C:\\qualification\\daisyrose-cpu",
  "captureTools": "C:\\qualification\\checker\\capture-tools.json",
  "captureToolsSha256": "<owning build's CaptureReceiptSha256>",
  "captureRunnerRevision": "<owning Runner commit>",
  "modelPath": "C:\\models\\Ternary-Bonsai-2.5-27B-PQ2_0.gguf",
  "adapterPath": "C:\\models\\daisyrose-npu-r16-drw1.gguf",
  "backend": "neon",
  "rowWorkers": 4,
  "workloadPredeclared": true,
  "estimatedSeconds": 285,
  "ownerStartedTick": 123456789000,
  "ownerStartedUtc": "2026-11-30T18:30:00.0000000Z",
  "ownerClockFrequency": 10000000,
  "ownerWorkSeconds": 300
}
~~~

Replace the example estimate and clock readings with the original declaration
for the target device. The evidence directory must be fresh. Capture verifies
the checker receipt, native ARM64 executable and
locked artifact bytes, charges each Job and its cleanup to the original
deadline, and records AC, saver and charge at capture entry, exit and each
arm's endpoints. The native capture keeps the system awake against Windows
idle sleep through evidence retention and records `sleepInhibitionActive`.
Explicit sleep and lid actions remain possible. An unavailable power reading
remains unknown. Equal endpoints
leave continuous power stability unknown. `owner.json` binds the checker and all attempted
arms. Each started arm keeps its supervision receipt. The comparison binds
all retained replay inputs. Retain both absent and loaded-zero state trees
and the configured logits and stdout, together with the selected checker
receipt and producing build receipt. Failed capture writes its observed
execution and cleanup outcome for diagnosis.

The resulting `absent`, `loaded-zero` and `configured` directories are the
inputs to the independent replay below. The capture covers one fixed CPU
selection. Keep qualification of other backends, rollback, writer basis
and service with their owning controls.

### Replay the fixed CPU comparison

`bonsai-tools native-reference --request ABSOLUTE_JSON_PATH` accepts
`operation: "daisyrose-compare"` for the fixed one-token (`248045`), F16 KV
`swift_model_check forward` control on the active Bonsai 2.5 PQ2 lock. Supply
absolute capture directories `absent`, `loadedZero` and `configured`, one
explicit `backend` (`scalar` or `neon`) and one `rowWorkers` selection (`1` or
`4`). Each capture directory contains the checker's `stdout.txt` and
`logits-0.f32le`. The absent and loaded-zero arms also retain all 128
`state-0/*.f32le` KV, convolution and recurrent components. The configured
arm uses the locked service scale and retains its logits for this replay.

Supply the absolute `captureTools` path to the schema-4
`capture-tools.json` and independently selected `captureToolsSha256` and
`captureRunnerRevision` from its owning hosted build. The existing
`build-tools` `ptq1-capture` package provides the source-bound
`swift_model_check.exe` when its Rust source pin matches the active Prism
lock. Historical replay also accepts original schema-3 checker receipts. All
three captures use the verified checker from the selected package. Its invocation
selects `--bonsai-2-5 pq2 --row-workers N` before the mode and, in the two
loaded arms, `--multi-rank-adapter ABSOLUTE_GGUF:SCALE` before `forward`.

The replay reads bounded files without inference or compilation. It checks
the declared checker build provenance, active weight and adapter hashes,
loaded adapter rank and target count, graph identity and scale bits, explicit
CPU controls, logits digests and derived greedy IDs. The absent and
loaded-zero arms must match every logit and complete logical state bit.
The configured arm must have finite logits and change at least one numerical
logit value. A fresh optional `output` path preserves the comparison with
all consumed stdout, logit and state hashes. A valid numerical loss gets a
failed comparison receipt. Missing or invalid capture files reject.

To authenticate this replay against an owner capture, also supply the absolute
`ownerReceipt` path and the original `owner.json` digest as `ownerReceiptSha256`.
Obtain that digest from the capture owner separately from the replay files. Keep
each arm's `supervision.json` alongside its numerical inputs. Replay matches the
complete owner comparison, including the checker identity and all consumed file
digests. It verifies the original workload allowance and matches each Job receipt
to the checker evidence argument and retained stdout. It requires completed
execution and owned teardown in all three Jobs. The result carries the available
process and Job memory observations and the original aggregate and arm-level
power observations, including explicit unknown values.
With no owner receipt fields, replay checks the numerical controls and reports
`captureExecutionAuthenticated: false`. Keep the original power declaration
under the [device workload rules](../../docs/validation.md). Scalar and NEON
selections report their own controls.

### Compare scalar and NEON logits

Use `operation: "daisyrose-compare-backends"` with `scalar` and `neon` objects
containing the corresponding fixed replay request fields above. Both objects
require their own `ownerReceipt` and independently obtained
`ownerReceiptSha256`, along with matching checker receipt digests, Runner
revisions and row workers. The captures must report the same supported
Snapdragon family. Use only captures independently admitted under their
original device workloads and deadlines. This offline operation starts
no capture and executes no model.

The operation authenticates both three-arm replays, matches their graph
identities per arm and compares all 248,320 logits per arm against scalar
using `abs(neon - scalar) <= 0.001 + 0.001 * abs(scalar)`. A pass also requires
the same independently verified greedy token per arm, loaded-zero bit identity
within each backend and a finite numerical change at configured scale.
A valid loss returns a failed parity receipt with the per-arm errors and greedy
tokens. Supply a fresh optional `output` path. Keep both original capture
receipts and replay inputs. The parity receipt records both original power
observations and covers this token and requested backend pair. Per-operation
backend attribution, cross-backend state, rollback, tiled execution,
accelerator placement, writer-basis acceptance, timing and promotion require
their own controls.

### Replay configured DaisyRose source-graph rollback

The pinned checker also supplies the configured-scale source-graph cancellation
control. Use a separate owner workload and fresh evidence directory. Reuse the
capture request shape above with `operation: "daisyrose-rollback-capture"` and
the original clock and intended CPU selection for this workload. The fixed work
is one checker process on token `248045` at the locked DaisyRose scale, followed
by replay and retention of four complete logical snapshots. The allowance is
capped at 300 seconds. The checker has 180 seconds, with 15 seconds reserved
for supervision and teardown and 35 seconds for comparison and retention. The
remainder covers setup and pinned artifact intake. Declare an estimate covering
all work that fits the original allowance before executing. Record aggregate
original power observations and use the same source-bound hosted checker and
prebuilt Runner tools as for the forward capture.

For independent replay, use `bonsai-tools native-reference --request
ABSOLUTE_JSON_PATH` with `operation: "daisyrose-compare-rollback"`. Supply the
same `captureTools`, `captureToolsSha256`, `captureRunnerRevision`, `backend`
and `rowWorkers` fields. Set `rollback` to the absolute `configured-rollback`
directory, `ownerReceipt` to the absolute `owner.json` and
`ownerReceiptSha256` to the digest received independently from the target
capture owner. A fresh optional `output` path retains the replay report.

The checker cancels after evaluating one provisional token on an extended
prompt. Replay verifies the pre-cancellation versus restored state before any
reset, then compares the restored continuation with a reset and fresh
continuation. It checks both committed token histories, derives the continuation
token from the retained pre-cancellation logits and matches verified hashes for
each complete F16 logical KV, F32 convolution/recurrent and F32 logits payload.
It binds the four snapshot manifests, checker load events, `rollback.json` and
the owned Job receipt to the original capture. Replay verifies the original
workload allowance and the aggregate and arm-level power observations. Keep
these files and all their replay payloads, the owner receipt and the selected
checker and producing build receipts. For a failed or interrupted capture,
retain the owner and available
supervisor/checker receipts and the specific diagnostic files needed to explain
the stopped phase. A successful replay covers configured source-graph rollback
on the recorded CPU selection. Effective backend attribution, service
cancellation, the production sampler, timing and promotion have independent
gates.

### Writer basis

The active lock binds the PQ2 bytes to the verified DaisyRose artifact, and
Prism admits the 128 named targets and shapes in the live graph. The grouped
GDN `ssm_out` basis replay covers a different adapter and target inventory.
The DaisyRose basis needs independent evidence for the five NPU-friendly
families (`ffn_down`, `attn_q`, `attn_k`, `attn_v`, `attn_output`). Bind the
exact Qwen donor/base tensors and the selected factors' extraction and edit
lineage to the active PQ2 export. Verify the original input and output lane
ordering used at each live writer and independently compare the correction
on fixed inputs. For writers whose packed projection uses Hadamard, sign or
inverse output transforms, record the boundary at which Prism consumes the
LoRA input and adds its output. The one-token replay can show a nonzero
behavioral effect. It leaves independent writer-basis qualification false.

`bonsai-tools native-reference --request ABSOLUTE_JSON_PATH` accepts
`operation: "daisyrose-writer-basis"` with absolute `modelPath` and `adapterPath`
(and optional fresh `output`) to verify the locked PQ2 base and DaisyRose GGUF
digests, parse the base model's `prism.hadamard.*` contract and 128 target
shapes, extract `bonsai.composition.*` lineage, verify zero-scale identity and
finiteness across all five NPU-friendly families on deterministic probes, and
check Hadamard/sign input-basis orthogonality without executing inference.
Supply an optional `donorProvenance` object (`kind`: `"pinned-daisyrose"` or
`"local-directories"` with `candidateDirectory`/`baseDirectory`, plus optional
`timeBudgetSeconds` in `1..=300` and `editParentPath`) to also verify
`bonsai.composition.*` provenance against the pinned `RadixArk/DaisyRose-27B`
and `Qwen/Qwen3.8-27B` `model.safetensors.index.json` SHA-256 digests and BF16
transposed tensor shapes/byte extents in shard headers (without downloading
tensor weights). When supplied and verified, `donorTensorProvenanceVerified`
becomes `true` (and `editParentVerified` becomes `true` when `editParentPath`
is verified against `edit_parent_sha256`); `writerBasisQualified`,
`livePrismRuntimeParityQualified`, and `defaultMayChange` remain `false`
pending live Prism runtime controls.

## Public authoring reconstruction

The [public reference contract](../../docs/adapter-public-reference.md) owns the
schema-2 all-48 A-vector reconstruction, arithmetic identity, hosted execution
and independent replay. `bonsai-tools native-reference` owns strict safetensors,
GGUF and serialized-state decoding, complete-state comparison, hosted intake,
independent replay and historical ZIP/producer admission. PowerShell entry points
forward parameters; their compatibility helpers serve the existing synthetic
fixtures. The dependency-free `bonsai-reference-numerics` arithmetic source stays
unchanged. Owner trials consume source-bound prebuilt native tools and call the
comparison command directly, without a PowerShell process between Rust tools.

Public replay selects the producer toolchain from the verified source inventory.
The native source manifest requires the producer's `native-rust-v1` identity
and policy executable SHA-256. Historical packets use their recorded PowerShell
version. Supply `expectedReportSha256` and `expectedToolchainSha256` from
independently retained producer records to require the exact bytes before
parsing. The receipt includes both observed digests and records which pins
were verified. The historical unpinned invocation still returns the observed
digests for comparison.

Set `BONSAI_TOOLS_PATH` to the checked maintenance command and
`BONSAI_REFERENCE_NUMERIC_TOOL` to its numerical companion, or pass `-ToolPath`
for a sibling checked numerical executable. Select named focused controls locally;
unselected complete suites run only under GitHub Actions. See the
[public-reference contract](../../docs/adapter-public-reference.md) for exact
focused parser/replay commands and the distinct old/new source-manifest selections.
