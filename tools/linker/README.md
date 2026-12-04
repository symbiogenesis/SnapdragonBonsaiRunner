# Bald linker performance qualification

Compare the qualified, source-built `bald-pe.exe` with the `rust-lld.exe`
shipped in Runner's pinned `aarch64-pc-windows-msvc` toolchain. Require the
reviewed executable hash, native PE and PDB compatibility, static CRT closure
and portable package acceptance before measuring adoption. The original
two-build result remains a no-go until an independent rebuild produces the
same executable bytes. [Bald build evidence](../../docs/evidence/bald-source-build.md)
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

## Run two measurements on each Snapdragon family

Use the same prepared fixture on physical Snapdragon X Elite (X1) and
Snapdragon X2 Elite Extreme (X2), with the exact CPU and native Windows ARM64
build in each receipt. The hosted `windows-11-arm` Foundation build timings
can estimate cost and calibrate noise. They do not select a physical X1 or X2
runner. The documented X2 owner runner has been used for bounded device CI.
Historical X1 inventory does not establish a currently available CI runner.
Require the owner to identify the physical runner and authorize its work.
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

Prepare a source-bound native supervisor in hosted CI before opening the owner
clock. Use the existing strict Job supervision and the native `host-cpu --json '{}'`
observation code. Record aggregate power before setup and after the workload,
with separate before/after snapshots for every link and rebuild arm. Keep AC
connection, battery saver, charge and observed policy changes. Unknown or
mismatched power rejects the performance comparison. Matching endpoints do
not establish continuous power stability. The current hosted Foundation timing
job and native verification commands do not implement this paired device job.
[Validation power rules](../../docs/validation.md#boundary-overhead-acceptance)

Keep absolute wall times, paired differences and ratios, observed noise and
order, accepted or rejected correctness checks, expiry and cleanup. Compare
within each device and workload. Require an edited rebuild benefit outside the
predeclared noise limit on both families before changing the default. Record
the basis for that limit and both oppositely ordered paired differences. Two
pairs provide limited evidence about variability. A faster final link with
overlapping end-to-end results leaves the build benefit inconclusive. Retain
losing and no-go outcomes with the exact fixture, source revision, linker
digests, device identities and CI run attempt.
[Evidence retention](../../docs/validation.md#evidence-retention)
