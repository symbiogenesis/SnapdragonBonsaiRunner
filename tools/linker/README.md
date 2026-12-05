# Bald linker performance qualification

Compare the qualified, source-built `bald-pe.exe` with the `rust-lld.exe`
shipped in Runner's pinned `aarch64-pc-windows-msvc` toolchain. Require the
reviewed executable hash, native PE and PDB compatibility, static CRT closure
and portable package acceptance before measuring adoption. An independent
rebuild with the corrected configuration reproduced the candidate bytes.
[Bald build evidence](../../docs/evidence/bald-source-build.md)
· [Bald trial entry points](../../docs/development-guide.md#bald-linker-trial)

## Prepare the same-input final link

Use an owner-authorized hosted Windows ARM64 preparation job for a single
Release `bonsai-broker` link. Pin the clean Runner revision, lockfile, exact
native toolchain and Windows SDK/MSVC tools. Record their identities alongside
the candidate build and the source-bound native maintenance and timing tools.
Use a short private scratch path and an isolated Cargo target and build directory.
Caches from a different source root or toolchain count as unverified until
Cargo confirms freshness at the destination.

From the preparation job, set `$source` to the reviewed absolute checkout
path, `$cargo` to the reviewed rustup Cargo proxy and `$scratch` to a new
absolute directory outside Git. Stage the locked dependencies before running
the capture. The temporary build directory and archive live in that scratch
directory. Use the ARM64 developer environment with the recorded `LIB` search
roots. Clear compiler wrappers and inherited compiler or linker flags including
`RUSTFLAGS`, `CARGO_ENCODED_RUSTFLAGS`, `LINK`, `_LINK_`, `LLD_REPRODUCE`, and both
Bald trial variables.

```powershell
$target = 'aarch64-pc-windows-msvc'
$env:CARGO_BUILD_BUILD_DIR = Join-Path $scratch 'build'
$cargoTarget = Join-Path $scratch 'target'
$archive = Join-Path $scratch 'broker-link.tar'
& $cargo '+nightly-2026-11-29-aarch64-pc-windows-msvc' rustc --frozen --release `
    --manifest-path (Join-Path $source 'Cargo.toml') `
    --config (Join-Path $source '.cargo/config.toml') `
    --target $target --target-dir $cargoTarget --package bonsai-broker --bin bonsai-broker -- `
    '-C' "link-arg=/reproduce:$archive"
if ($LASTEXITCODE -ne 0) { throw "Baseline link capture failed ($LASTEXITCODE)." }
```

Record the successful baseline invocation and verify that the archive contains
`response.txt` and every input it names or resolves. LLVM LLD constructs the
response file for replay, uses basenames for output options and records
library search paths relative to the archive root. Preserve the original file
and document any necessary path-only transport adjustments as a separately
hashed replay input. The capture command includes archive creation and provides
no timing sample. [Pinned COFF reproducer](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.6/lld/COFF/Driver.cpp#L875-L929)
· [Pinned COFF options](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.6/lld/COFF/Options.td#L164-L170)

Review the extracted read-only fixture before device intake. Reject redirected
or escaping members, repeated paths, unexpected inputs and output paths that
alias inputs. Bind the response file and classified native COFF object,
archive, SDK and resource inputs by exact size and SHA-256. Verify no unresolved
option or implicit search reaches outside the fixture except the explicitly
bound Windows toolchain boundary. Check the staged `rust-lld` replay against
the baseline compatibility expectations before timing. Retain only the
credential-free, redistribution-reviewed files required for independent replay.
The existing `native-link-verify` operation admits a separate explicit C/C++
capture subset and cannot execute this Rust response file or cover its PDB work.
[Native link verification contract](../bonsai/README.md#selected-native-link-and-package-capture)

### Stage the reviewed replay

The `bonsai-tools linker-timing --request -` maintenance entry point requires
the reviewed native Windows ARM64 CI context for its execution operations.
Device replay accepts only the original CI attempt. Bind the
current native supervisor and normalized manifest with `BONSAI_LINKER_TIMING_TOOL_SHA256` and
`BONSAI_LINKER_TIMING_MANIFEST_SHA256`. The private device run root is
`<scratchRoot>/Bonsai-LinkerTiming-<GITHUB_RUN_ID>-1`.

Place `manifest.json`, `compatibility.json`, `tools/rust-lld.exe`,
`tools/bald-pe.exe` and the reviewed `fixture/` input tree in the run root.
The manifest binds the replay inputs and ordered typed arguments.

```json
{
  "schemaVersion": 1,
  "revision": "<FULL RUNNER REVISION>",
  "captureSha256": "<CAPTURE HASH>",
  "compatibilityReceiptSha256": "<COMPATIBILITY RECEIPT HASH>",
  "inputs": [{ "path": "broker.obj", "bytes": 1, "sha256": "<INPUT HASH>" }],
  "arguments": [
    { "kind": "flag", "value": "/machine:arm64" },
    { "kind": "flag", "value": "/nodefaultlib" },
    { "kind": "input", "path": "broker.obj" },
    { "kind": "output" }
  ],
  "rustLld": { "path": "rust-lld.exe", "bytes": 1, "sha256": "<LLD HASH>" },
  "bald": { "path": "bald-pe.exe", "bytes": 1, "sha256": "<BALD HASH>" },
  "armTimeoutSeconds": 30
}
```

This example omits application-specific flags and libraries. Every `fixture/`
input must appear in the typed argument sequence. Use `whole-archive` and
`natvis` argument entries for those file operands, `output` for the executable
and `pdb` for the debug companion. File operands accept forward-slash relative
paths. `/NODEFAULTLIB` suppresses default-library directives. Record each
resolved archive in its reviewed resolution order and compare the normalized
LLD output with the original LLD build, including imports, static CRT closure
and PDB policy. Validate the verdict independently and bind that receipt's
digest before device intake.

The GitHub-hosted `linker-performance-prepare` job may pass
`{"operation":"preflight","manifest":"<ABSOLUTE MANIFEST PATH>"}`. It performs
one functional link per tool with the same admission rules, records
`preflight.json` without elapsed times and stages only the PE and requested PDB
under `preflight-outputs/<LINKER>/` for compatibility inspection. The workflow
checks `status` and selects the evidence to retain. Hosted observations do not
establish Snapdragon performance or promote a default.

The pinned compiler's experimental `.rlink` is a fallback for a preparation
environment that can reproduce every recorded path. `-Z no-link` serializes
the compiled modules and output paths. `-Z link-only` uses the new session's
`-C linker` and `-C linker-flavor` with the retained codegen artifacts. A
repeated `-Z link-only` run needs `-C save-temps` to keep its input objects,
including the allocator object. The `.rlink` alone does not carry their bytes
or relocate those paths. Validate the complete closure, preserved objects and
arm-specific output handling in hosted CI before relying on this route.
[Pinned receipt writer](https://github.com/rust-lang/rust/blob/6181cc4f077f1a16ce605e297173b01c6ddff553/compiler/rustc_codegen_ssa/src/lib.rs#L311-L332)
· [Pinned receipt reader](https://github.com/rust-lang/rust/blob/6181cc4f077f1a16ce605e297173b01c6ddff553/compiler/rustc_driver_impl/src/lib.rs#L518-L552)
· [Pinned linker selection](https://github.com/rust-lang/rust/blob/6181cc4f077f1a16ce605e297173b01c6ddff553/compiler/rustc_codegen_ssa/src/back/link.rs#L1838-L1859)
· [Pinned object cleanup](https://github.com/rust-lang/rust/blob/6181cc4f077f1a16ce605e297173b01c6ddff553/compiler/rustc_codegen_ssa/src/back/link.rs#L409-L450)

## Run two measurements on physical Snapdragon hardware

Use the same prepared fixture on physical Snapdragon X2 Elite Extreme (X2),
with the exact CPU and native Windows ARM64 build in each receipt. The hosted
`windows-11-arm` Foundation build timings can estimate cost and calibrate
noise. The documented X2 owner runner has been used for bounded device CI.
The supervisor also accepts a reviewed physical Snapdragon X Elite (X1) lane.
Record X1 as unmeasured while a native runner is unavailable. The owner must
identify the physical runner and authorize its work.
[Hosted build timing](../ci/README.md#hosted-build-timing) · [Recorded device inventories](../../docs/development-guide.md#x1x2-configuration-boundary)

For the final-link sample, run the pinned `rust-lld.exe -flavor link @response.txt`
and `bald-pe.exe -flavor link --no-fork --no-incremental --cache=0 @response.txt`
from the same fixture working directory and against the same immutable input
paths. In each sample's response file, redirect only declared output options
into a fresh directory outside the fixture and preserve output basenames and
PDB policy. Bind each response file before launch. Clear ambient linker and
reproducer overrides. Keep inputs ready under the same cache conditions for
both arms. Record whether the workload is a fresh-output link
with warmed reads or an independently established cold-cache control. A fresh
output directory alone does not yield cold disk reads. Treat SDK subprocesses
outside the predeclared closure as failures. Use native owned-process timing
from launch through exit and an empty Job, then check successful output and
required PE/PDB facts. Keep the correctness checks outside the phase interval
and inside the overall device allowance.

For the end-to-end sample, time the actual `bonsai-tools source-build` `chat`
operation with `packages` set to `["bonsai-broker"]`. Both arms use the same
`repositoryRoot`, reviewed source edit, compiler, Release profile and toolchain
inputs. Use `forceBuild: true`, explicit absolute `workingDirectory`,
`dataDirectory` and `targetDirectory` under the owned scratch root. Keep both
Cargo targets and intermediate build roots separate. Set the baseline
`CARGO_BUILD_BUILD_DIR` to its isolated root and clear it for the candidate so
Runner sets the digest-bound path. With Bald, set the two `BONSAI_TRIAL_BALD_PE_`
variables to the admitted path and digest. Both arms use the same offline
dependency closure and job count. Seed each cache from the same pre-edit inputs
and restore its matching seed before each timed sample. Record and charge any
physical cache preparation and restoration. Check that the selected edit
actually produced a final link, since a missing top-level binary can be
restored by Cargo without compilation. Do not count such a restore as an
edited rebuild. Use hosted cold builds for diagnostic estimates. Include an
X1 or X2 cold build only if it is part of the predeclared device workload and
its conservative estimate fits the aggregate allowance.

An optional hosted calibration can add `-Z time-passes -Z time-passes-format=json`
to one selected `cargo rustc` final unit in both arms. The pinned compiler's
`time: {...}` stderr record with `pass: "run_linker"` reports seconds across
`exec_linker`, including response-file handling and the final output flush.
Require exactly one finite, positive event from the intended successful final
unit. Repeated events can
indicate a retry. The phase timer locates linker cost inside an actual build.
It does not prove that separately compiled arms used the same object bytes or
replace the same-input replay. Cargo `--timings` reports unit durations and
does not isolate this phase. [Pinned rustc linker timer](https://github.com/rust-lang/rust/blob/6181cc4f077f1a16ce605e297173b01c6ddff553/compiler/rustc_codegen_ssa/src/back/link.rs#L1203-L1224)
· [Pinned timing output](https://github.com/rust-lang/rust/blob/6181cc4f077f1a16ce605e297173b01c6ddff553/compiler/rustc_data_structures/src/profiling.rs#L784-L831)

### Time the real broker rebuild and link phase together

Use `linker-timing` with `{"operation":"measure-build","manifest":"<ABSOLUTE MANIFEST PATH>"}`
to compare the pinned compiler's actual ARM64 MSVC link in both build lanes.
The target enables linker default libraries, which carry part of the C runtime
closure. The explicit `/NODEFAULTLIB` replay subset above therefore requires
independent reconstruction and parity review before it can represent this
link. The build measurement keeps the original archive selection behavior and
requires separate compatibility acceptance. [Rust MSVC target policy](https://doc.rust-lang.org/nightly/nightly-rustc/src/rustc_target/spec/base/windows_msvc.rs.html)

Set `kind` to `runner-broker-build-timing` and `schemaVersion` to `1` in the
staged `manifest.json`. Bind the exact clean checkout with `revision`,
`repositoryRoot`, `cargoLockSha256` and `cargoConfigSha256`. Use the public
`release` profile with Runner's normal target flags. Set `cargoHome` to the
offline cache. If it has a global Cargo config, bind its digest with
`cargoHomeConfigSha256`. The helper accepts unrelated dev/test profile settings
and the known directory, job and freshness settings it controls for the
Release lanes. Set `targetDirectory` to the absolute private target base.
The two lanes are `rust-lld` and
`bald/bald-v2-<24 hexadecimal digits of the Bald SHA-256>` under that base.
Set `librarySearchPaths` to the ordered, reviewed ARM64 MSVC and Windows SDK
library search paths. Bind `cargo`, `rustc`, `rustLld` and `bald` as objects with
absolute `path`, `bytes` and lowercase `sha256`. The first three come from the
same pinned native compiler installation. If Git is absent from the runner's
PATH, bind its installed executable with an optional `git` identity using the
same fields. Bind the privately staged passing hosted Runner smoke receipt
with `compatibilityReceiptSha256`. Its source revision, Cargo inputs,
compiler, both linkers, broker checks and portable acceptance must match.

Set `armTimeoutSeconds` for each measured arm. To prepare a fresh cache, set
`prewarmTimeoutSeconds` to the cap for one offline Release broker build with
the pinned `rust-lld`. Intake, that optional prewarm, all four timed rebuilds,
correctness checks, cleanup and retention share the original owner allowance.
Choose the smallest justified total allowance and record power before and
after the prewarm. Only the measured ABBA arms contribute to the paired
performance result.

The selected broker binary is rebuilt from the same checked-in source, with
identical final-unit metadata within each pair. Both linkers use one dependency
cache. The benchmark supplies each verified linker to the final binary unit
and checks the link program in the pinned compiler's actual command. Cargo
JSON must show that every other compiled unit was fresh. Each successful
sample records the pinned rustc `run_linker` duration and complete supervised
Cargo wall time. Before the next build can replace an output, the helper binds
and preserves that arm's PE and its CodeView-matched PDB. The PE checks compare
the actual measured outputs, including native imports, resource and unwind
facts, and available PDB metadata. Each arm produces its own object bytes.
The run retains the
already private dependency caches and writes the selected result to
`receipt.json`, followed by the existing `finalize.json` power and budget
receipt. Compare both opposite-order pairs against the predeclared noise
limit. X2 may qualify both defaults after compatibility acceptance and review
of X1 applicability, with X1 performance recorded as unmeasured.

## Admit and interpret owner CI evidence

Before a device job, use hosted pilot observations to estimate its fixed work
conservatively, including intake, source/cache preparation, all samples,
correctness checks, cleanup and selected evidence retention. A paired sequence
of LLD, Bald, Bald, LLD for the final link and for the edited rebuild controls
order with two oppositely ordered pairs per case. Declare the selected order,
sample count, conservative estimate, cleanup reserve and reason before starting.
Use five minutes by default, or the smallest justified longer allowance up to
fifteen minutes. Keep a single monotonic aggregate deadline and reserve its
remaining time for cleanup. A job that cannot fit is a no-go. Missing acceptance
cannot be retired by retrying an expired workload or splitting a matrix. Device
jobs use the existing non-cancelling `swift-lora-snapdragon` concurrency group.
[Owner-device controls](../../AGENTS.md#owner-device-execution-budgets) · [CI ownership](../../AGENTS.md#ci-ownership-and-completion)

Prepare and verify the source-bound native supervisor before the device
allowance. Dispatch
[Bald X2 linker performance](../../.github/workflows/linker-performance.yml)
on reviewed `main` once the workflow is registered there. For the reviewed
`codex/bald-runner-preparation` branch, dispatch the registered
[Sandbox Qualification workflow](../../.github/workflows/sandbox-qualification.yml)
at that ref, with `target=hosted-arm64` and the same benchmark inputs. Only the
benchmark job is eligible on that branch. Submit the exact supervisor and
manifest SHA-256s, fixed work estimate, allowance, retention reserve and reason.

Before registering or starting the ephemeral Windows ARM64 runner, record
the original local clock and power using the already verified supervisor
outside CI. Supply the queued run's exact ID, source revision, allowance in
seconds and existing private absolute scratch root to
`{"operation":"owner-start","runId":"<RUN ID>","revision":"<REVISION>","budgetSeconds":300,"scratchRoot":"<ABSOLUTE SCRATCH ROOT>"}`.
Pass the returned object as compact JSON in the listener's process environment
`BONSAI_LINKER_OWNER_START`. Retain unknown power as a no-go before registering.
Use the dedicated runner label
`linker-performance-<run-id>` and stop the listener and its children by the
original deadline. Include runner registration, intake, startup, teardown and
selected evidence retention in that allowance.

Stage `bonsai-tools.exe`, `manifest.json` and `compatibility.json` in
`<scratchRoot>/Bonsai-LinkerTiming-Intake-<revision>` through private storage.
The same-input replay also needs `fixture/` and `tools/`. Keep this root
outside the runner installation and work tree.
GitHub Actions clears its own temp directory at job startup and teardown.
The workflow checks the original clock and the first workflow-step AC status
before helper admission, verifies the helper and reads native power before
copying the fixture. It retains JSON receipts and removes the copied fixture
and tools.

The self-hosted `linker-performance-device` job starts the native replay with
`{"operation":"start","device":"x2","jobStartedTick":<QPC TICK>,"budgetSeconds":300,"estimateSeconds":240,"retentionSeconds":60,"reason":"<FIXED WORK AND ESTIMATE>"}`.
The first workflow statement captures `jobStartedTick`. The helper writes
`start.json` with both owner and workflow power observations before copying
inputs. Set the estimate, reserve and reason from the reviewed workload. The
workflow selects `measure-build` for the broker manifest and `replay` for the
same-input manifest. Check `receipt.json` for either four-arm result. Use `{"operation":"finalize"}`
after selected evidence retention and check `finalize.json` or its CI summary.
After listener exit and teardown, pass
`{"operation":"owner-finish","listenerExitCode":0}` to the verified supervisor
with the original environment value, using the observed exit code. Omit the exit
code if unknown. The post-runner receipt checks the owner deadline, native power
and job-completion receipt. Require `endpointPerformanceEligible` in the
replay, job-finalization and post-runner receipts before comparing device times.
The supervisor records AC status, battery saver and charge before setup, around
every final-link arm and after cleanup and retention.
Use the same rules for the separate edited-build timing. Unknown or mismatched
power rejects the performance comparison. Matching endpoints do not establish
continuous power stability.
[Validation power rules](../../docs/validation.md#boundary-overhead-acceptance)

Keep absolute wall times, paired differences and ratios, observed noise and
order, accepted or rejected correctness checks, expiry and cleanup. Compare
within each device and workload. Require an X2 edited rebuild benefit outside
the predeclared noise limit before changing the default on X1 and X2. For the
first paired X2 decision, calculate the larger of the two within-linker
absolute differences for each metric. Require both opposite-order Bald gains
to exceed that difference for total Cargo wall time and for the linker phase.
Review X1 applicability and report its performance as unmeasured. Record the
noise limit and both oppositely ordered paired differences. Two
pairs provide limited evidence about variability. A faster final link with
overlapping end-to-end results leaves the build benefit inconclusive. Retain
losing and no-go outcomes with the exact fixture, source revision, linker
digests, device identities and CI run attempt.
[Evidence retention](../../docs/validation.md#evidence-retention)
