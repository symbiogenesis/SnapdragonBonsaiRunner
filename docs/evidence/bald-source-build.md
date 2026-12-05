# Bald PE offline build reproducibility

On December 4, 2026, two offline release builds of `bald-pe` completed on
native Windows ARM64. Both produced 17,735,680-byte ARM64 executables with
identical `.text` sections. The SHA-256 digests differed, so the trial did
not qualify a candidate for adoption.

| Clean build | Exit | Executable SHA-256 |
| --- | --- | --- |
| A | 0 | `d50505763c9e3451c96db77ee4055c2930cd11c9448632fbeeff9f34f3c2abd1` |
| B | 0 | `83a9b226cb24d0f430a389109380a6c296995551e7396419f22f5fc8f161cce9` |

The files differed at 20 bytes. The four differing bytes in the COFF header
and eight bytes in the two debug-directory timestamps accompany eight
differing bytes in the CodeView PDB identifier. Both images referenced
`bald_pe.pdb`. The [recipe](../../tools/linker/Build-BaldPe.ps1) now explicitly
requests `/DEBUG:NONE` for building the linker itself. The revised flags
produced an ARM64 Rust fixture with no PDB file or CodeView entry. [LLVM COFF driver](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.5/lld/COFF/Driver.cpp#L1672-L1703)

Both arms used the original recipe in Runner commit `3889d1a1`, Bald source
`a805f099c5f1914b794425e9f646c3e041f4f030`, tree
`d2c4a1e468e0235583133b399e1caf7b364c8c53` and `Cargo.lock` SHA-256
`1de9a71885a838bc2bd5e3731ecc2c4b6ef372963d52a2e40615a6848bb2f79d`.
Both matched all 43 staged registry archive digests and used Rust 1.100.0
(`0ef1bc386059596dada8fb65b50425aab2ea637a`) with bundled LLVM 23.1.5.
The build requested the ARM64 MSVC 14.44.35207 libraries and Windows SDK
10.0.26100.0 through `LIB`. The revised recipe passes the chosen library
paths directly because `rustc` can supply a discovered `LIB` value.

The fixed workload was two offline release builds in separate source,
Cargo home and target directories, then exact executable comparison and
cleanup. The predeclared allowance was 12 minutes with an 11½-minute
estimate for two cold release builds and observations. The supervised arms
took 158.14 seconds including their setup and process exits.

The Snapdragon X2 Elite Extreme showed AC disconnected and Battery Saver
off at all six snapshots. Overall charge was 41% before and 38% after,
with 41% to 38% in arm A and 38% at both ends of arm B. These observations
do not establish uninterrupted power stability. No performance comparison,
candidate execution or repeat build was performed. The executable images,
build trees and transient logs were discarded after comparison.

## Corrected recipe

Two independent clean builds with the corrected recipe on the same
Snapdragon X2 Elite Extreme X2E94100 (Windows build 28000) exited 0 and
produced byte-identical ARM64 executables. Both were 17,735,680 bytes,
with SHA-256 `8bd0d2d91c95c90aa8aacd04bcdcd5127d71b2228d577871794d25b06f80b6fe`.
Native DUMPBIN found a reproducibility debug entry, no CodeView entry, and
imports of `VCRUNTIME140.dll` and the Windows UCRT API sets. The next recipe
sets `target-feature=+crt-static`. Its reproducibility and import closure
remain to be checked before distributing it.

The corrected recipe SHA-256 was
`5e5e7fdc6c110094a5630a19eea9e45b16434022c3130a6f7974d52590709bae`.
The two arms reused the Bald commit, tree and lockfile above, each staging
and matching all 43 archive hashes from the same inventory
(`4fab4b5acb4bba61e7da83c34339f4215e7788dd028e3efd3a0f85f99e8694b0`).
They used the same MSVC and SDK versions with explicit library search paths.

| Builder component | SHA-256 |
| --- | --- |
| Rust 1.100.0 compiler | `56d3fac1fdfc982e64b910f3031cc86c53ed7a2a8f6b6c6c1dc0674a665571c2` |
| Cargo 1.100.0 | `39c6765d046481ce3246d2c1d97faedf01289ccc39df554485217c87289df746` |
| Bundled LLVM 23.1.5 `rust-lld` | `0145d1bce419152b4cdb182ad6062c6916de60923fc486433eb9c843659ed92f` |

For the static recipe, the tool hashes are checked before running the compiler
or Cargo, including `rustc_driver-871bbe00b4ea3ef9.dll`
(`079624b14e6b2ca881c299ba50c87530bde7d10270ac988f0d25001098de6b9f`).
The official Rust 1.100.0 channel manifest matched its published SHA-256
`3051e859570f64a8c5acb9d09e87425db52c7d97287c67e8f6d57d7d34ef9258`.
Its Windows ARM64 XZ archive digests are
`6aed8eb1e9dc4fb1bd6e294a6ccb9d9fb74ca0e73fb9b9f2d8fc4f497be7abd5`
for Cargo,
`c002385afb94f49cbf0be6fc0da0cc563b509c675ef79cb429601beba418a5dd` for
rustc, and
`685fe68603036a9726d42ddc287ea8d15a42b50e538018efdd1b4a39dd427fd6`
for Rust std. The manifest check does not independently verify the installed
standard-library files. [Rust 1.100.0 manifest](https://static.rust-lang.org/dist/channel-rust-1.100.0.toml)

The fixed corrected-recipe workload included two offline release builds in
separate trees and Cargo homes, exact byte comparison, power observations and
cleanup. The allowance was five minutes and the conservative estimate was
4 minutes 40 seconds based on the first two builds and cleanup reserve. The
bounded workload closed after 179.62 seconds. Both Jobs were empty at exit.
Temporary build trees and logs were removed. One matched image was selected
for compatibility checks.

| Snapshot | AC before / after | Charge before / after |
| --- | --- | --- |
| Overall | Disconnected / connected | 31% / 27% |
| Build A | Disconnected / disconnected | 31% / 31% |
| Build B | Disconnected / connected | 31% / 27% |

Battery Saver was off at each observation. The power transition does not
affect the byte comparison. No build-time comparison or sustained power
condition was established.

## Native fixture intake

The selected image was held open and its SHA-256 matched before compiling a
model-free ARM64 Rust fixture. The planned paired check used a single
resource and Rust object build, followed by `rust-lld` and Bald links,
static CRT and CodeView inspection, and native resource lookup and panic
unwind checks. The predeclared estimate was 45 seconds and the allowance
90 seconds for intake, both arms and cleanup.

The SDK resource compiler exited 0. The Rust compiler exited 1 with
`E0433` because the standalone invocation omitted the edition required
by the fixture's `core` import. Both Jobs were empty. Neither linker arm
started, so there were no per-arm power observations or linker results.
The driver removed its work directory and closed the workload after 0.72
seconds. AC was connected, Battery Saver was off, and the charge was 27%
at both aggregate observations. The trial was closed without retry.

## Hosted intake

The first hosted static-CRT job installed the pinned Rust ARM64 toolchain.
Its Git probe returned three executable paths and passed them together
as one command. The job failed before fetching Bald or building either
arm. The next revision selects a single application for each tool probe.
[Hosted preparation run](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/47446096950)

The second hosted run fetched the pinned source and verified its lockfile.
Stable Cargo then picked up Runner's nightly-only flags from the calling
checkout. It stopped during dependency staging before either build. Hosted
staging now uses the system directory and the explicit stable compiler,
matching the offline recipe's separation from the Runner Cargo configuration.
[Hosted Runner preparation run](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/47446538426)

A third hosted run completed both offline static-CRT builds with identical
executable hashes and reached Runner smoke after both standalone ARM64
resource, unwind and PDB checks. Runner smoke stopped at its clean-checkout
admission before compiling either arm. The standalone fixture now runs in
scratch and checkout admission reports the specific SHA or working-tree
difference. Hosted logs retain the compact digest and compatibility
receipts for machine-readable intake.
[Hosted static candidate and fixture run](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/47446949089)

The next hosted run reproduced the 17,831,936-byte static candidate with
SHA-256 `7f5267446ddd5df29fe065038ccc202a5aea0ada2951f2bbabd06d7bf88d5eae`
in both arms. The candidate's PE passed the native ARM64, CRT import and
CodeView checks. Both standalone linked programs passed loading, resource,
unwind and PDB identity checks. Runner product intake still reported tracked
checkout differences before either application build. The Git overrides now
apply only while fetching Bald, and the build uses Runner's full maintenance
CLI feature set. [Hosted match and checkout diagnostics](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/47448264140)

The hosted ARM64 run at `f0d072dbf011ac245e6a8cb935d3271a323b6ca8`
built both real Release broker executables and ran both native `--help`
probes. The PE check then rejected the baseline input because the adapter
assumed the PDB was named after the published executable. The pinned rustc
requests a PDB with a filename-only CodeView reference. Cargo can retain it
in the dependency output directory or publish it under the underscore form
of the crate name. Portable bundle checks did not start, and this run did not
qualify the physical benchmark. The available 357 seconds between maintenance
build completion and the comparison failure cover both broker builds and the
loader checks together. [Hosted real broker run](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/47449636389)

The next hosted run at `03b5071bf816ac16440cfff4a9156ceae89a26a4` used
the CodeView-bound PDB lookup. Both brokers loaded and returned the same
`--help` output. Both had 199 matching imported symbols, 14,471 valid ARM64
unwind records, matching hardening and separate PDBs with their own matching
GUID and age. The cold source-build calls took 203.042 seconds for
`rust-lld` and 202.044 seconds for Bald. These calls provide a setup
estimate for the X2 trial. The hosted job stopped during the baseline
portable build when the notice collector tried to query GitHub without
a credential. The portable package results remained pending.
[Hosted broker parity and notice collection](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/47453260968)

Hosted run `47458592868` passed isolated notice collection and real broker
parity. It produced and extracted the baseline portable bundle. The smoke
adapter supplied a raw checkout digest for the Prism runtime lock, while
the launcher hashes the text with LF line endings. Git now checks out the
lock with LF under either `core.autocrlf` setting. Both local checkout
fixtures matched the compiled native lock digest
`cacff8af90976eac33b9f431558b793d2a23a8e337610e26cbbb667280a8afea`.
The hosted bootstrap checks this digest before the linker builds.
[Hosted portable lock check](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/47458592868)

## Private X2 static candidate

One clean offline build on the Snapdragon X2 Elite Extreme X2E94100
reproduced the hosted 17,831,936-byte static executable with SHA-256
`7f5267446ddd5df29fe065038ccc202a5aea0ada2951f2bbabd06d7bf88d5eae`.
The build reused the pinned Bald commit, tree, lockfile and 43 registry
archives, the exact hosted recipe
`45a9047cec34d2db946e6737262a9e45b16434022c3130a6f7974d52590709bae`,
and the matching ARM64 Rust, MSVC and SDK inputs above. Native DUMPBIN
confirmed ARM64, the reproducibility debug marker, no CodeView entry,
and no dynamic CRT imports.

The fixed workload was one static offline build, digest and PE
inspection, power observations and cleanup. The predeclared estimate was
3 minutes 45 seconds within a five-minute allowance. Build and inspection
Jobs both exited 0 with zero active processes. The workload closed after
83.63 seconds including cleanup. AC was connected, Battery Saver was off
and charge was 44% at both aggregate and build-arm endpoints. These
observations support reproduction. The build roots and logs were removed
and one digest-matched image was staged privately for the X2 benchmark.

## Hosted product compatibility

[Run 47462152877, attempt 1](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/47462152877)
passed on Runner revision `6472a7f6b5fef40aa383f51558c3774b49242a8d`.
Both clean Bald builds reproduced the private X2 candidate. Real ARM64 broker
builds reported the same native `--help` output, 199 imported symbols, 14,471
unwind records, matching PE hardening properties, and valid CodeView/PDB pairs.
Both portable launchers passed native startup, extraction, inventory, compiled
Prism lock and maintenance execution checks. The package smoke did not run a
model or establish clean-machine acceptance. It used the same third-party
notices with SHA-256
`1f16256c44b106311716c45028bfb7cc358c74f04cf939b9941b2b340f539a2b`.

[Dispatch 47465901667, attempt 1](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/47465901667)
failed before GitHub created the self-hosted job. The ordinary Sandbox jobs
were skipped. An explicit numeric REST request also failed validation with
HTTP 422. The dedicated workflow now dispatches directly and uses the same
source, budget, power and cleanup checks. No laptop clock started and no
linker timing samples were collected by either dispatch request.

## Original X2 timing attempt

[Hosted run 47466568698, attempt 1](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/47466568698)
passed the same product checks on revision
`9a57b9b45fdfd0eef7b693a49a59f9bf95f85c3a` and reproduced the pinned Bald image.
[X2 run 47468995836, attempt 1](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/47468995836)
used that revision, timing supervisor SHA-256
`9ecd511194457508900a27dfcb94e333f3577672cefff9fe7691a189fc81c394`,
manifest SHA-256 `908a85fffa1fdf5febc15b19dd17362c803e0852c04df56d281c274dccdd15b4`,
and bundled `rust-lld` SHA-256
`da316690344c38596353e132b599a1ef5e8baea856f31f3755aa549fb26dce52`.

The fixed plan estimated 880 seconds within one 900-second aggregate allowance
for registration, intake, one offline `rust-lld` seed, four warm rebuilds in
`rust-lld`, Bald, Bald, `rust-lld` order, cleanup and retention. On the X2E94100
with Windows build 28000 the seed's Cargo root exited 0. The strict supervisor
still counted one owned Job member after its exit grace, stopped the Job and
rejected the seed. The member's identity and exit state were unavailable.
Zero timed arms ran. No speed or default-selection verdict can be drawn.

Owner start, job admission, both seed endpoints, post-cleanup, post-retention
and owner finish all recorded AC online, 99% charge and Battery Saver off.
These observations cover the endpoints. The listener exited 0 with an empty
Job, the work and runner scratch were removed, and the exact ephemeral
registration was absent. Total owner time was 83.43 seconds. The no-go receipt
SHA-256 was `a2cae545f3ad43e300fda02c80a7c985327a98bff90dea170c25ce1141cf7153`.
The original attempt is closed.

Cargo's `target-applies-to-host = false` setting excluded host build scripts
and proc macros from the benchmark's target linker setting. The corrected
harness explicitly uses the verified bundled `rust-lld` for those host units
in the seed and all measured arms. Strict exit handling now records up to
four verified Job members by sanitized executable basename and exit-signal
state before teardown. These changes address the configuration gap and future
failure diagnosis. The original member's identity remains unknown.

The focused native ARM64 regressions passed for the host linker settings and
strict descendant teardown. One offline Cargo fixture checked the actual
compiler arguments for a build script and proc macro with the corrected
settings. Both reported the pinned `rust-lld` path and `lld-link` flavor. The
fixed fixture and cleanup used 2.69 seconds of a 60-second allowance. AC was
online, Battery Saver was off and charge was 100% at the fixture and aggregate
endpoints. The scratch directory was removed.

## Corrected X2 comparison and verdict

[Hosted run 47469880637, attempt 1](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/47469880637)
passed on revision `dbf5a283154da620c745b66aa9386b12a2d70614`, including
byte-for-byte Bald reproduction and the real broker and portable smoke checks.
The separate, owner-authorized [X2 run 47472062292, attempt 1](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/47472062292)
passed intake, the fixed dependency seed, output comparisons, all four arms
and cleanup. The corrected supervisor SHA-256 was
`bc172861b0c7be87d8e7d879bf6b468d2dd83994318de83fd09f1291c5f659ab`,
the manifest SHA-256 was
`7dd32029bfa322b01cb4144c2d73b7962f1b10a6d1d078d148669fe38031ff07`,
and the compatibility receipt SHA-256 was
`953755df9d86978d4baf84ec2d4fe3dc9d5645ece322f6f90f3906223593ff41`.
The candidate, bundled LLD, Rust compiler, Cargo and locked project inputs
matched the sealed manifest. Both final linker selections, the configured LLD
host linker digest, fresh broker units and dependency cache reuse were checked.

| Arm | Linker | Cargo wall (s) | Rustc linker phase (s) |
| --- | --- | ---: | ---: |
| 1 | rust-lld | 4.188693900 | 0.3847225 |
| 2 | Bald | 5.401633000 | 1.7465674 |
| 3 | Bald | 4.000657000 | 0.3448950 |
| 4 | rust-lld | 4.062213900 | 0.3638193 |
| Mean | rust-lld | 4.125454 | 0.374271 |
| Mean | Bald | 4.701145 | 1.045731 |

The paired total-rebuild gains (LLD minus Bald) were -1.212939 and 0.061557
seconds, versus 1.400976 seconds of observed drift. Linker-phase gains were
-1.361845 and 0.018924 seconds, versus 1.401672 seconds of drift. The native
scorer returned `both_metrics_passed=false`. Bald took about 14% more total
rebuild time and 2.8 times the linker-phase time on average. The second Bald
arm was slightly faster. LLD seeded the comparison, so the timing includes
the first invocation of Bald. Startup and operating-system cache effects were
not separately instrumented. Two pairs on this broker workload provide limited
evidence of variability and no established steady-state advantage. The arms
used the common source and compiler settings, pair-specific metadata and
separate final recompiles. Identical object bytes were not established.
X1 and larger application rebuild performance remain unmeasured.

All measured outputs passed the structural PE/PDB comparison, including 199
imported symbols, 14,427 unwind records and matching hardening properties.
Each PDB matched its own CodeView identity. All four build Jobs exited 0 and
were empty. All recorded power endpoints, including setup, the seed, every
arm, cleanup, retention and owner finish, showed AC online, Battery Saver
off and 100% charge. Continuous power was unobserved. The full trial used
104.57 seconds of the predeclared 900-second allowance (880-second estimate).
The listener exited successfully, all owned Jobs became empty, runner and
build scratch were removed and the registration was absent. The timing receipt
SHA-256 was `a1ee2fd907a3b8fc54466b8fc51328473a179b25d00375942c49a2573b9482dc`
and the finalization receipt SHA-256 was
`72e2d7c8bcefc22c4d3dde1f50fe5128c853f096d352231a94e420fca3913a80`.

**Adoption decision:** the pinned Bald candidate did not establish the required
X2 build-time benefit. Retain bundled `rust-lld` as the default for both
Snapdragon families. The reviewed, source-built Bald executable remains
available for explicit trials. Its single verified private copy is under the
owner's data directory at `build/linker/bald-pe.exe`. It was not committed or
redistributed because the embedded MSVC runtime grant remains unresolved.
