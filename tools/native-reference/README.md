# Five-minute PTQ1 correctness smoke

The owner-laptop trial compares one native reference and one Rust process on
the single ID `[248045]`. Select one Rust backend (`auto`,
`scalar` or `neon`), one row-worker count (`1`, the default, or `4`), and one
`adapter_condition`: `standard` (default, approved adapter at 1.3), `loaded-zero`
(approved adapter loaded at zero) or `no-adapter` (adapter loading omitted).
Both processes use the same condition; no worker, backend or adapter matrix runs.
The entire job has a five-minute hard limit under the
[owner-device policy](../../AGENTS.md#owner-device-execution-budgets).
Its clock starts before checkout/intake; the at-most-240-second work allowance
reserves teardown/upload time. Parent and child share the original monotonic
deadline, capped around every external call. Record active phases before work;
startup, handoffs and receipts cannot renew the deadline.

Cross-condition loaded-zero identity, changed nonzero logits, scalar, explicit NEON,
writer authoring basis, quality, performance, full context and service remain
pending. A passing result covers only one supplied token with the exact
selected adapter condition, backend and worker count. One condition cannot prove
identity or application relative to another condition. The comparator requires the reported worker
count to match and requires positive parallel-operation counts for four workers
(zero for one); these counters do not establish a performance gain.
Backend requests do not provide operation-level dispatch counters. No default or
admission change is authorized.

The application, ordinary inference service and reference collector are Rust.
The isolated collector resolves the unchanged released native DLL API without the
CLI's shell dependency. Its private `repr(C)` declarations are bound to the exact
pinned public header. Compile-time guards check all 62 field offsets, three sizes
and alignments before any native structure return is read. The collector compiles
no inference implementation; the reference DLL engine remains native.

`fixtures/collector-abi-v1.txt` retains 369 independently captured native layout,
type, enum, default/configured parameter and returned-aggregate observations.
Adjacent provenance binds the exact headers, compiler, DLLs, original driver and
license. Rust computes observations from its own declarations and the actual DLLs;
expected records are not used to generate observations. Focused tests retain success, every native failure phase,
cleanup order, bounded output, create-new collisions and partial evidence.
Returned native errors release acquired resources in order; an unexpected foreign
exception aborts the isolated collector before damaged native state can be reused.

`pins.json` binds native and Rust source archives and the native header. Both
preparation and capture require the Rust source's commit, archive size, digest
and URL to equal the current runtime lock. Build capture tools in hosted CI and
deliver them with `capture-tools.json`:
`SchemaVersion: 3`, `CheckerFeatures: ["parallel-rows"]`,
`SupportedRowWorkers: [1,4]`, `RunnerRevision`, `NativeSource`, `RustSource`,
`CollectorLanguage: rust`, `CollectorSourcePath`, `CollectorSourceSha256`,
`AbiControlSha256`, `AbiProvenanceSha256`, `Compiler`, `RustToolchain`, and exactly two `Files`
entries (`Name`, `Bytes`, lowercase `Sha256`) for `swift-ptq1-reference.exe` and
`swift_model_check.exe`. Rust checks the current Runner revision, source
pins, Rust source/control digests, binary hashes/sizes and ARM64 PE architecture. Both binaries
and their receipt are guarded during execution. There is no owner build fallback.
Run the separately hosted-prepared maintenance executable directly. Its adjacent
`receipt.json` must bind its complete digest to the current Runner revision.

Hosted preparation uses the pinned Rust compiler/LLD for the collector and its
model-free controls. The native source pins identify the DLL ABI. Controls
distinguish an omitted adapter from loaded-at-zero, retain release order and
reject unsupported scales before native loading.

Before owner model admission, both the original JSON ABI probe and the complete
live 369-record observation set must match the frozen native control. Duplicate,
missing, extra, changed or overflowing records reject the trial, as do changed
expected control bytes after receipt validation. These checks share the existing
240-second work allowance and do not replace the logits/state comparison.

```text
bonsai-tools native-qualification --request C:\Evidence\native-plan.json
```

```json
{"operation":"plan","kind":"ptq1","repositoryDirectory":"C:\\Source\\SwiftBonsai2Runner","rustBackend":"auto","rowWorkers":1,"adapterCondition":"standard"}
```

The owning workflow uses `operation: "capture"` and adds existing
`dataDirectory`, `captureToolsDirectory`, `workBudgetSeconds` and the original
`workDeadlineTick`. Source pins, hosted tool receipts, native ABI checks, model
admission, each owned capture and bounded atomic partial receipts live in Rust.
The independent Rust full-state decoder and comparison remain owned,
deadline-bound native work. Hosted-prepared source-bound helpers are required;
no compiler runs inside a device trial. The workflow forwards to the native
`acceptance-driver` command, which preserves the original whole-job and inherited
owner clocks and strips credentials only from its contained child environment.

Actual execution belonged only to the retired main-only manual `native-ptq1-numerics.yml` workflow on a
native ARM64 Snapdragon ephemeral runner with only the `ptq1-numerics-<run_id>` label,
`run_device: true`, its physical-runner concurrency group and credential-clean child. The default
`run_device: false` prepares and tests the source-bound bundle on hosted CI only. It retains bounded
compiler/test log tails and a build receipt, including failed preparation; it does not start an
owner-device or model process. The exact PTQ1 export and native package must already be provisioned;
loaded conditions also require the approved adapter. Both numerical workloads refuse an existing
Bonsai app or project model process before model work. One model runs at a time. The shared policy
retains 15.5 GiB admission, 11.5 GiB Job commit and 4 GiB physical reserve. Source preparation and
compilation run in hosted CI; all owner preparation is included in its 240-second work budget.
Snapshots occupy approximately 301 MiB before metadata/compression; the Rust owner requires 1 GiB
external disk headroom. The upload selection excludes weights, adapters and build caches. Archive
credential-free evidence durably before temporary artifacts expire.

The collector saves one logits row and complete native sequence-zero state. Its
expected artifact identity is meaningful together with the Rust owner's retained
guards; the standalone collector does not attest authenticity. All writes are
create-new and each state snapshot is capped at 512 MiB. It samples no token.
The native sequence header must be magic `0xaf143cd8`, then sequence ID zero.
The strict decoder then requires the pinned single-stream text IMRoPE, non-replay
hybrid layout: 16 FP16 K/V layers and 48 F32 convolution/recurrent layers, exact
positions/types/extents and complete consumption. Control JSON, stdout and logits
are bounded before reads. Every value must be finite and satisfy
`1e-3 + 1e-3 * abs(reference)`; greedy-ID equality cannot override a value failure.
Each claimed greedy ID must also equal the first maximum independently recovered
from its retained logits, including signed-zero ties. Agreement between two
unverified claimed IDs cannot establish greedy equality.
The complete one-token comparison is 129 files / 39,504,384 values.

Model-free synthetic checks cover transposed V, recurrent inventory, the native
magic/sequence header, truncated/tailing input, finite values, exact extents,
the unchanged tolerance, control binding and pre-read limits. No actual-model
smoke is established by adding this tool. Writer authoring basis remains pending
even if all numerical values match; native writer inputs/corrections are absent.

```text
pwsh -NoLogo -NoProfile -File tools/native-reference/test_compare.ps1 -Name test_transposed_v_and_complete_recurrent_inventory_match_logical_rows
pwsh -NoLogo -NoProfile -File tools/native-reference/test_compare.ps1 -Name test_state_decoder_rejects_truncation_trailing_bytes_and_changed_schema
pwsh -NoLogo -NoProfile -File tools/native-reference/test_compare.ps1 -Name test_comparator_enforces_finite_values_exact_extents_and_original_tolerance
pwsh -NoLogo -NoProfile -File tools/native-reference/test_compare.ps1 -Name test_control_binding_rejects_changed_adapter_scale_tokens_and_backend
pwsh -NoLogo -NoProfile -File tools/native-reference/test_compare.ps1 -Name test_capture_pre_read_bounds_reject_oversized_json_and_logits
```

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

`bonsai-tools native-reference --request ABSOLUTE_JSON_PATH` accepts
`operation: "daisyrose-compare"` for the fixed one-token (`248045`), F16 KV
`swift_model_check forward` control on the active Bonsai 2.5 PQ2 lock. Supply
absolute capture directories `absent`, `loadedZero` and `configured`, one
explicit `backend` (`scalar` or `neon`) and one `rowWorkers` selection (`1` or
`4`). Each capture directory contains the checker's `stdout.txt` and
`logits-0.f32le`. The absent and loaded-zero arms also retain all 128
`state-0/*.f32le` KV, convolution and recurrent components. The configured
arm uses the locked service scale and retains its logits for this replay.

Supply the absolute `captureTools` path to the original schema-3
`capture-tools.json` and independently selected `captureToolsSha256` and
`captureRunnerRevision` from its owning hosted build. The existing
`build-tools` `ptq1-capture` package provides the source-bound
`swift_model_check.exe` when its Rust source pin matches the active Prism
lock. The publisher reference collector is not used by this replay. All
three captures use the verified checker from that package. Its invocation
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

The owner must authenticate the actual capture execution separately with
the verified checker identity and supervised process receipts. A future
comparison workload needs its own fixed work and original aggregate deadline,
including verified intake, three model loads, snapshot writes and cleanup.
Keep aggregate and per-arm power observations with that trial under the
[device workload rules](../../docs/validation.md). No device capture is
admitted by the replay operation. Scalar and NEON selections report their
own controls. Cross-backend parity, rollback, tiled execution, accelerator
placement, timing qualification and promotion remain separate gates.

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

Set `BONSAI_TOOLS_PATH` to the checked maintenance command and
`BONSAI_REFERENCE_NUMERIC_TOOL` to its numerical companion, or pass `-ToolPath`
for a sibling checked numerical executable. Select named focused controls locally;
unselected complete suites run only under GitHub Actions. See the
[public-reference contract](../../docs/adapter-public-reference.md) for exact
focused parser/replay commands and the distinct old/new source-manifest selections.
