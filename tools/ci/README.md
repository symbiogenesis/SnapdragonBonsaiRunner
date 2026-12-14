# Rust CI tooling

`bonsai-ci` provides workspace impact planning, Cargo check orchestration, regression tests and the
aggregate gate. It reads Cargo manifests directly and uses the routing policy in
`.github/ci/impact.json`. Impact planning never builds inspected packages or runs Cargo metadata.
Git is required for ancestor and diff queries; HTTPS baseline lookup uses Rust with a 20-second
timeout and the supplied `GITHUB_TOKEN`.

```powershell
$scratch = Join-Path ([IO.Path]::GetTempPath()) ('Bonsai-CI-' + [guid]::NewGuid().ToString('N'))
cargo build --locked --package bonsai-ci --target-dir $scratch
& (Join-Path $scratch 'debug/bonsai-ci.exe') impact --root $PWD --full
```

`impact` uses `GITHUB_WORKSPACE`, falling back to the current directory, unless
`--root` is supplied. `--config` overrides the policy path. Manual events and
`--full` select all groups. Push events compare `--after` (default `HEAD`) against
the newest successful main-push ancestor for `--workflow`. Missing credentials,
API/diff failure or an unusable baseline select full coverage, never the event's
unvalidated parent. Without `--workflow`, `--before` supplies the baseline.
Invalid UTF-8 diff paths also select full coverage.

The complete JSON plan is printed to stdout. `GITHUB_OUTPUT` receives the
gate's group decisions under `plan`, the package list, individual boolean groups
and filtered matrices. `GITHUB_STEP_SUMMARY` receives a readable selection summary.

`gate --workflow foundation` reads `CI_NEEDS` and verifies the exact configured
job set. It reports a decision for each expected job and rejects planner
failure, missing or invalid evidence, duplicate job and selection fields, and
unsuccessful selected jobs. Only deliberately unselected skips are permitted.
The `orchestration` job is required for every plan, including one with no
selected Rust lanes.
The gate uses the Linux executable built by the same run's planner.
The `tools-package` producer
builds the maintenance CLI and publishes its same-run revision/digest-bound bundle.
`checked-tools` starts alongside the producer and runs formatting, strict Release
Clippy, documentation and complete tests. Numerical and PE controls in
`tools-references`, native integration and release integration start when the
package is ready. ASR, TTS, the six other maintenance crates, broker and UI start
after planning. Foundation requires each selected producer, check and consumer
result independently.

When the planner selects the UI, the broker matrix runs formatting, analyzers,
documentation and all UI tests in parallel with the production build.
Only the build job stages the UI executable on main pushes. Both jobs use
the same affected packages and feature profile, with independent evidence.
The core lane still checks and builds its selected packages in one job.

Each production package has one owning lane. Foundation's ASR lane uses
`--all-features` for its analyzer, documentation, test and build phases. This
covers the Rust service, qualification executable and replay executable.
Affected main pushes also link the production service with `rust-service` in a
parallel `Native` matrix job. Each job restores its own cache on a separate
runner. Only `Native` stages the ASR release artifact. Both jobs must pass
when selected. S2 still requires separate actual-model and device acceptance.

The production build and the Rust checks have separate immutable Cargo cache
suffixes. Each job can start from its own prior compiler outputs. All selected
checks execute even on exact hits, and cache saves remain optional.

Foundation `clippy`, `doc`, and `build` share Cargo's standard non-incremental
`[profile.release]` codegen (`opt-level = 3`, `codegen-units = 16`,
`incremental = false`, overflow checks enabled, static CRT) with Release, while
Foundation `test` defaults to `[profile.test]` (`--release-tests` opts into
Release tests). Incremental Release compilation is explicitly disabled in
`check-rust` because `rustc` incremental + `opt-level = 3` on
`aarch64-pc-windows-msvc` miscompiles cross-CGU SEH `.xdata` unwind tables
(`0xc0000409`) and diverges from published binaries. Dependency artifacts remain
cached per lane in `CARGO_TARGET_DIR`. For local inner-loop `check`, `build`,
`run`, and focused `test` invocations, omit `--release`: `[profile.dev]` and
`[profile.test]` share `opt-level = 1`, `debug = "line-tables-only"`,
incremental workspace compilation, and `opt-level = 2`, `debug = 0`
dependencies, letting `build` and `test` share compiled dependencies without O3
rebuilds or the incremental + O3 SEH unwind bug.

An ASR- or TTS-only source edit selects its Rust lane. Changes to speech model
lockfiles also rebuild and check the CLI that embeds those identities.

The Linux planner restores locked downloads and compiler/image-isolated incremental
outputs after source changes, then builds and runs impact selection. The Linux
orchestration job starts independently with its own cache and runs the PowerShell
fixtures, CPU-bundle tests and the full CI-tool regression suite while Windows
jobs run. Windows Release is dispatch-only: the release coordinator waits for
successful Foundation and Source checks for the exact reserved main-push
source, then confirms one version-specific `workflow_dispatch` with required
`tag`, `expected_revision` and `prerelease` inputs. The run is titled
`Windows ARM64 release <tag>` and validates both prerequisite runs before the
build fan-out, then again before publication. Successful ordinary pushes or
prerequisite completions do not dispatch releases. `-NoWait` stops waiting
only after confirming dispatch, preserving the reservation while the run is
active; resume the same operation with `-Publish` to verify publication.
Historical automatically triggered releases remain verifiable, not a path for
new dispatches. Foundation owns formatting, Clippy, documentation and tests.

`release-prerequisites --revision SHA --json` selects production artifacts by
ID from the successful Foundation push. The fallback matrix links only missing
or expired lanes with the same non-incremental production `[profile.release]`
codegen. The launcher, notices and maintenance CLI come from one producer.
A missing maintenance artifact or CLI rebuilds that pair. Duplicate available
names or IDs fail validation. Packaging verifies all five build manifests and
the CLI even when the inputs come from both runs. After downloads, publication
uses `--expected-json` with the original report and stops if a prerequisite run,
attempt or selected artifact ID changed.

`Foundation`'s `release-integration` verifies PowerShell
syntax and the pinned Qwen reference runtime's server plan against the same-run
CLI bundle; `checked-tools` owns the Rust release, cleanup, notice, asset and
process controls. `Release` retains package validation and smoke checks as
independent obligations.

Hexagon runs its layout and ranking controls alongside one policy-tool producer.
Both native builders consume that run's revision/digest-verified CLI. Policy tests,
ranking, native builds and their independent controls execute on every run, including
cache hits. Cargo targets are cached separately from fresh run-bound bundles and
evidence. The packed-artifact request's optional `buildTargetDirectory` selects an
external Cargo target isolated from both source trees and the new evidence directory;
omitting it retains the original target beneath the output directory. Owner-device
admission, the shared mutex and its single five-minute allowance retain their contracts.

Owner-managed hosted acceptance remains pending for all three workflows: check a cold
build, an exact hit and a relevant-input miss, confirm every selected check and fresh
receipt still runs, and compare elapsed times on matching runner images. Local fixture
passes establish no hosted timing or complete-suite verdict; follow
[the existing publication prerequisites](../../PLAN.md#publication-and-qualification-prerequisites).

The routing, baseline, output and gate regressions are Rust tests. Use named
focused selections locally with external targets/working directories; complete
suites remain CI-only under [the validation policy](../../docs/validation.md).

Native Cargo test logs report each test's execution time using the pinned nightly's
libtest `--report-time` flag. Use these durations to locate slow tests separately
from compilation and setup in the command receipt. Timing reports do not impose
per-test limits or change test selection and concurrency.

Repository tooling and CI need Rust and PowerShell 7.6 or newer. They do not
install or invoke a Python runtime, including through external or vendored
build/generation helpers. The same prohibition covers application code,
diagnostics, research, validation and qualification under the
[language policy](../../AGENTS.md#tooling-languages).
Standalone PowerShell startup/index/cache
guards run before any Rust bootstrap, using .NET APIs without downloaded modules.

After native bootstrap, `bonsai-tools ci-report` owns the hosted Foundation
capability, admission-only and Qwen runtime-server report gates, plus native
capture-mode and work-count admission. The command validates
exact typed fields without reading the host, launching a model or granting
qualification, and returns the original report. Workflow blocks compose and
forward the corresponding request; native fixtures own the domain assertions.
The source-language guard rejects owned Python files, bytecode, Python workflow
shells/setup and literal interpreter commands. PowerShell's native parser checks
direct calls and `Start-Process`, including quoted paths and case variants, while
leaving strings/comments as data. Computed executable names are outside this
static check; source review remains required. Required replay inputs and external
artifact identities retain their names. Vendored sources are excluded from this
static scan; that exclusion does not authorize executing Python from them.
Each `test_*.ps1` fixture script accepts `-Case NAME` for a focused local check;
their complete selections remain hosted CI work.

Same-run source-bound tool bundles use receipt schema 3, with `NumericSha256` for
`bonsai-reference-numerics.exe` alongside the CLI and completion probe. Exact-input
executable caches use schema 4. Native qualification verifies and holds the
helper bytes; it never compiles a replacement during a device trial. Foundation
requires reference, audit, row and PE fixtures in the independent `tools-references`
job. PE fixtures consume that same run's source-bound `bonsai-tools` executable;
the audit's binary parsing and closure policy run in Rust. CPU policy fixtures run
in its portable source-control step.

## Native source inventory

`native-source-verify` checks the historical ASR native package. Set
`$historicalRepositoryRoot` to an absolute path containing the original
`Cargo.lock` and `src/speech-asr/native-sources.json` from the reviewed revision
`3c03a74841f93ae2fd3bfe0e884aacd7328dfdfe` with their original relative paths.
Supply the preserved external package directory and original `.crate` archive.

```powershell
& $reviewedCiTool native-source-verify --root $historicalRepositoryRoot --source $transcribeSysSource --archive $transcribeSysArchive
```

The checked-in `src/speech-asr/native-sources.json` covers every file in the
`transcribe-cpp-sys` 0.4.1 registry package, including optional backend families,
GGML, generated inputs, build logic and notices. The command binds the archive's
SHA-256 to `Cargo.lock`, requires the recorded upstream VCS revision and verifies
each file's length and SHA-256. Missing/additional files, unsafe/colliding paths,
unsupported schemas and symbolic links/reparse points reject. Cargo's local
`.cargo-ok` marker is the sole excluded file. Bounds are 4,096 inventory files,
32 MiB per source file and 128 MiB aggregate source bytes. No inspected source,
generator, compiler, driver or model is executed.

The compact JSON receipt identifies the inventory, archive, source revision and
verified file/byte counts. Acceptance covers package-file identity. The selected
preprocessed and compiled source closure, independent numerical controls,
inference parity, actual-device behavior and owning hosted builds have separate
acceptance. The archival verifier's focused controls use the
`native_source_inventory_` filter.

### Immutable external source archives

`native-archive-inventory` expands a reviewed source ZIP into a sorted, complete
file-identity inventory without extracting or executing its contents:

```powershell
& $reviewedCiTool native-archive-inventory --archive $originalSourceZip --pin $archivePin --expected-pin-sha256 $reviewedPinSha256
```

Both paths are absolute. The small strict JSON pin has `schemaVersion: 1`,
`repository` (HTTPS), `revision` (40 lowercase hex characters), `archiveRoot`
(one portable directory name), `archiveBytes` and `archiveSha256`. Copy these
identities from the owning immutable source lock; review the pin's exact bytes
and SHA-256 independently. Pins and manifests do not authorize downloads or CI.
The command checks original archive length/digest before parsing the same open
file. On Windows it denies archive writers and rename/delete until completion.

Each directory must have one exact spelling throughout the ZIP, including
parents without an explicit directory entry, and duplicate central directory
names reject. The output records every regular
member, including optional backends, build inputs, generators, binary fixtures
and notices, by root-relative path, byte length and SHA-256. It preserves the
original archive/source/pin identities.
Missing submodule contents remain outside that archive and require their own
pinned inventory. A source archive inventory cannot establish a selected
compiled/preprocessed/generated-input or linked-library closure.

Bounds are 256 MiB compressed, 64 MiB per expanded file, 1 GiB total expansion
and 32,768 entries including directories. Only stored/deflated ZIP members are
supported. CRC/length failures, encryption, symlinks/special files, prepended
payloads, entries outside the pinned root, nonportable names, duplicate/case
aliases and explicit/implicit file-directory collisions reject. All files are
streamed with bounded scratch; source bytes are never written to disk.
`native_archive_inventory_` selects its four focused synthetic controls.

Retain the file inventory when it supplies a concrete retirement review; remove
temporary downloads and pins afterward. `sourceExecuted`,
`compiledTranslationUnitClosureQualified`, `inferenceParityQualified` and
`nativeRetirementQualified` stay false. These records enable file-by-file
planning and do not supply native numerical observations or retirement approval.

### Selected compiler source closure

`native-closure-verify` checks a reviewed selection of Clang translation units,
including system headers and generated inputs, without running any compiler or
generator:

```powershell
& $reviewedCiTool native-closure-verify --manifest $closureManifest --expected-sha256 $reviewedManifestSha256
```

The caller supplies the manifest's independently reviewed SHA-256. Capture the
original compiler dependency reports with Clang's
[`-MD -MF`](https://clang.llvm.org/docs/ClangCommandLineReference.html#dependency-file-generation)
and the preprocessed bytes with an explicit `-E` command under the same build
configuration. Use absolute paths and an absolute object target (`-MT` when
necessary). Preserve each successful exit code. Do not substitute `-MMD`, which
omits system headers. The supported subset excludes response files, Make
variables/comments, multiple/phony rules, NMake format and relative dependencies;
unsupported captures reject rather than silently dropping inputs.

The strict schema-2/3 manifest has `kind: selected-clang-native-source-closure`,
`sourceRevision` (40 lowercase hex characters), `target`, `configuration`,
`compiler` and a nonempty `units` array. Every file identity is an object with
absolute `path`, `bytes` and lowercase `sha256` fields. The compiler is one such
identity. Each unit supplies:

| Field | Required capture |
| --- | --- |
| `source`, `workingDirectory` | Absolute original translation-unit and working-directory paths. |
| `arguments`, `preprocessingArguments` | Full argument arrays, starting with the exact compiler path. Compilation includes explicit `-MD`, `-MF PATH` and `-o PATH`; preprocessing includes `-E` and `-o PATH`. Both include the exact source path. |
| `compilerExitCode`, `preprocessorExitCode` | Both must be zero. |
| `dependencies`, `preprocessed`, `object` | Distinct file identities for the original dependency report, nonempty preprocessed output and nonempty object. |
| `inputs` | Exact source/header identities from the dependency report, each as `{identity, origin, generation}`. `origin` is `source`, `toolchain` or `generated`. |
| `generation` | Null for source/toolchain inputs; generated inputs require `{generator, arguments, workingDirectory, exitCode, inputs}`, binding the generator executable, original arguments, absolute original working directory and successful exit code (zero). |

Each schema-2 generation input is another complete `{identity, origin, generation}`
record. Follow generated intermediates recursively until every leaf is classified
as source or toolchain input. This retains the original bytes and invocations
behind generated headers, rather than recording only the final intermediate.
All generator executables and source/intermediate inputs retain their own byte
lengths and SHA-256 identities; generator executable build/link closure remains
a separate owning-build obligation. Ancestor cycles, duplicate/aliased sibling
inputs, missing provenance and failed generation reject. Generation depth is
bounded at 64 records (the JSON parser's own nesting bound also applies).

Schema 1 remains readable for historical captures with direct identity-only
generation inputs. Its receipt has `manifestSchemaVersion: 1` and
`recursiveGenerationProvenanceChecked: false`; changing its version to 2 without
the additional provenance rejects. A schema-2 receipt sets that field true only
after checking every classified input. `generatedInputs` counts all verified
generation records, including repeated transitive records.

Schema 3 additionally requires `compilationDatabase`, an identity for the original
selected build's complete JSON compilation database. Every entry must contain
absolute `directory` and `file` paths and the original `arguments` array beginning
with the exact compiler path; an optional absolute `output` must match the unit's
object. Shell `command` strings, unknown fields, response files and relative paths
are outside this supported subset. Retain an argument-array database from the
owning capture; rewriting a shell command string is not an independent original
invocation. Its entries must match every unit's complete compile arguments,
working directory and translation unit exactly, once each. Multiple configurations
of one source are allowed with distinct invocations and object outputs; omission,
extra/duplicate entries, changed flags and output aliases reject. Entry order is
irrelevant. Recursive generation rules remain mandatory.

Only schema 3 sets `selectedBuildInventoryChecked: true` and records
`compilationDatabaseSha256`. Earlier schemas leave that claim false and cannot
attach a database without upgrading and satisfying schema 3. This verifies
coverage of the retained database, not whether the producer exported every build
configuration, runtime dependency or generated compilation. The owning build
still establishes that the database is the complete selected original inventory.

The verifier rejects omitted/extra/aliased inputs, changed bytes, unsafe paths,
reparse ancestors and absent generated-input provenance. It binds dependency
parsing to the verified report bytes. Bounds are 4,096 units, 8,192 inputs per
unit, 16 MiB documents, 256 MiB per file and 2 GiB aggregate checked bytes,
including repeated inputs. `native_source_closure_` controls use literal miniature
fixtures; they are not captures of a compiler execution.

`native-closure-collect` assembles this schema-3 manifest from original files
already retained by the owning build. It hashes the files and runs the complete
source verifier before emitting a manifest on stdout; failure emits no manifest.
It runs no compiler, preprocessor or generator and copies no source tree:

```powershell
$manifest = & $reviewedCiTool native-closure-collect --request $collectionRequest --expected-sha256 $reviewedRequestSha256
if ($LASTEXITCODE -ne 0) { throw 'Native closure collection failed.' }
[IO.File]::WriteAllText($closureManifest, $manifest + "`n", [Text.UTF8Encoding]::new($false))
$reviewedManifestSha256 = (Get-FileHash -LiteralPath $closureManifest -Algorithm SHA256).Hash.ToLowerInvariant()
& $reviewedCiTool native-closure-verify --manifest $closureManifest --expected-sha256 $reviewedManifestSha256
```

The strict request has `schemaVersion: 1`,
`kind: selected-clang-native-source-collection`, `sourceRevision`,
`target: aarch64-pc-windows-msvc`, `configuration`, `compiler`,
`compilationDatabase` and `units`. It uses the same unit fields listed above,
except `compiler`, `compilationDatabase`, `dependencies`, `preprocessed` and
`object` are absolute path strings, whose byte identities the collector computes.
Each input is `{path, origin, generation}`; generated inputs recursively supply
`{generator, arguments, workingDirectory, exitCode, inputs}`, with `generator`
also an absolute path string. Source/toolchain leaves omit `generation` or set it
to null. Every original compiler/preprocessor/generator exit must be supplied
explicitly and be zero. No successful code or missing provenance is inferred.

The request SHA-256 binds the reviewed selection and invocation records. Output
is the ordinary schema-3 manifest, usable by the existing link/package verifier.
Retain only its required original files and receipt; collection does not package
them or change their paths. Bounds above still apply, with an additional 100,000
classified-input record limit. The verifier rehashes originals before emission
and detects changes between collection and verification. Later replay detects
subsequent mutations; this is not an atomic filesystem snapshot.

Exit codes, source revision and effective target/configuration remain the owning
producer's claims. Collection does not observe their execution or establish
source ancestry. Shell-command databases and response files remain outside this
supported subset. In particular, this assembler does not
instrument ASR's CMake build or supply its missing original compiler captures.
The owning CI build must export the admitted original argument arrays and
artifacts; link, PE, model and retirement gates remain separate.

Original `clang-cl`/`clang-cl.exe` argument arrays also have a separate admitted
subset, selected by the retained compiler basename. Compilation requires `/c`
(or `-c`), `/FoABSOLUTE_OBJECT` (or `/Fo ABSOLUTE_OBJECT`) and the forwarded
`/clang:-MD`, `/clang:-MFABSOLUTE_DEPFILE`, `/clang:-MTABSOLUTE_OBJECT` options;
the `-clang:` spelling is also admitted. Preprocessing requires `/P` and
`/FiABSOLUTE_PREPROCESSED` (or `/Fi ABSOLUTE_PREPROCESSED`). `-P`, `-Fo` and `-Fi`
spellings are equivalent. Both commands retain the exact source argument and
identical ordered remaining configuration, including CRT/ISA flags. `clang-cl`
`-MD` selects the CRT; it never substitutes for forwarded `-MD` dependency
generation. An optional `--` may precede only the one source and must occur in
both configurations. Output aliases resolve to the retained ordinary absolute
file identities. Original argument arrays are preserved without rewriting.

This subset rejects PCH, extra output selectors (including `/Fd`), hidden or
partial dependency controls, response files, driver-mode overrides and additional
source arguments. Other configuration values must use joined option spellings
(such as `/IABSOLUTE_DIRECTORY` or `-DNAME=VALUE`). Common options use an explicit
allowlist for macros, includes, language/CRT, optimization, warnings and floating
point settings; forwarded common options are limited to `-march=`, `-mcpu=`,
`-mtune=` and `-ffp-contract=`. Unknown options, hidden forwarded PCH/module inputs
and separate positional configuration values reject. Owning builds must record supported original
invocations and a complete argument-array database at execution time. Existing
CMake shell-command databases, relative outputs, and missing dependency captures
cannot be converted into original evidence by this support. Literal regressions
exercise parser and manifest binding only; no actual `clang-cl` capture or
effective target is qualified.

This verifies the declared selection and its retained bytes. A trusted owning
build must independently establish the original inventory's completeness, generated-file
classification, effective compiler/environment configuration, matching
preprocessing/compilation and linker/library closure. The separate native
[`native-link-verify` command](../bonsai/README.md#selected-native-link-and-package-capture)
binds every selected object to explicit retained link inputs, checks actual
normal/delay PE imports and verifies exact packaged copies. Its independently
reviewed source receipt must come from this verifier; it does not repeat source
verification or establish static-library ancestry or OS dependency closure.
The source receipt explicitly
leaves complete-build, linkage, inference and retirement qualification false.
Retain only the selected bytes needed by that consumer, under the evidence policy.

#### Explicit live compiler capture

`native-closure-capture` executes a newly reviewed, explicit Clang/clang-cl
selection on native Windows, then passes its original outputs to the existing
schema-3 collector and verifier:

```powershell
& $reviewedCiTool native-closure-capture --request $executionRequest --expected-sha256 $reviewedExecutionSha256
```

Its strict request has `schemaVersion: 1`,
`kind: explicit-clang-native-source-execution`, `sourceRevision`, `target`,
`configuration`, `compiler` (the reviewed absolute path, byte length and SHA-256),
`outputDirectory`, `environment`, `clock` and `units`. Each unit uses the
collector's `source`, `workingDirectory`, `arguments`, `preprocessingArguments`,
`dependencies`, `preprocessed`, `object` and classified recursive `inputs` fields.
It accepts no supplied compiler/preprocessor exit codes. Both original argument
arrays start with the exact pinned compiler path and must already select the
matching supported configuration, explicit actions and absolute outputs. The
command forwards those arrays without rewriting them. Generated-input provenance
is supplied original evidence; this command executes no generators.

`outputDirectory` must be new; all declared compiler outputs are distinct direct
files there. Existing evidence is never reused or overwritten. `environment`
permits only explicit `INCLUDE`, `LIB`, `PATH`, `TEMP`, `TMP` and `SystemRoot`
overrides. Inherited compiler injection variables, including `CL`, `_CL_`,
`CCC_OVERRIDE_OPTIONS`, header-search variables and inherited `INCLUDE`, are
removed before those overrides. Unrelated inherited system environment remains;
this is not proof of complete effective compiler configuration.

The original `clock` contains `startedUnixMilliseconds`, `startedTick`,
`tickFrequency`, `maximumSeconds`, `estimatedTotalSeconds` and optional
`budgetReason`. Windows counter values must come from the owner's original
native performance-counter clock. Admission charges the larger wall/counter
elapsed cost, including setup, using integer ceilings. One absolute local work
deadline covers intake, every command, hashing and verification; hash/read loops
poll it between 16 KiB reads, including recursive collector/verifier passes. Thirty seconds
remain for owned teardown, retention and exit. The maximum is 900 seconds;
allowances above the default 300 require a nonblank predeclared reason and a
conservative estimate within that allowance. This does not authorize a trial,
extend a narrower owning workload or reopen a historical deadline. The external
owner retains supervision and aggregate/per-arm power observations; missing power
stays explicitly null in this receipt. Synchronous OS reads, path queries,
bounded JSON operations and receipt flushes cannot be preempted by cooperative
checks; the external owner must supervise the entire prebuilt helper under the
original deadline, including preparation and final publication/cleanup.

Before execution, the command retains exact request bytes and writes the original
argument-array database. Each invocation has a durable journal before dispatch.
The final `capture.json` records every selected compile/preprocess phase,
including unattempted work, actual returned root codes and unknown start/completion
when the supervisor cannot establish them. A failure stops the remaining
selection. Native Job supervision rejects surviving compiler descendants, enforces
the original work deadline and bounds logs and declared output files. Empty
reserved outputs and passing compiler chatter are removed; completed journals
are consolidated into the final receipt. Empty/oversized declared outputs are
discarded with byte counts; failure diagnostics retain their original nonblank
stdout/stderr instead of a duplicate combined log. Interrupted invocations retain their
journals without a success claim.

Success retains the original `.d`, preprocessed and object files, exact
`request.json`, argument-array database, `manifest.json`, `verification.json` and
one execution receipt. The request is bounded at 8 MiB; existing manifest/input
bounds remain effective. Source/compiler endpoint identities must agree before
and after execution; these are endpoint hashes, without continuously retained
immutable compiler/input guards. `sourceRevision`, target and configuration
remain producer claims; selected overrides and removed variable names do not
capture the complete inherited environment. Observed command completion from the
supplied path does not authenticate which compiler bytes were mapped at launch.
Retain the selected
original source/generated/toolchain inputs required by independent replay,
including their provenance and notices. Review an explicit retained file
selection; do not archive the complete output tree or unrelated build source.
The `native_source_capture_` controls
use synthetic compiler outputs plus a native failed-root/deadline fixture; they
provide no authentic C++ build or model observations.

This is an opt-in explicit selection, with no CMake launcher or automatic ASR
build instrumentation. Its generated database covers only that selection.
Complete owning-build selection, actual original captures, compiler target and
configuration, link/package closure and no-project-C++ hosted builds remain
separate gates. Neither command execution nor collector success qualifies
inference parity or native retirement.

### Checked-in native retirement boundary

`native-boundary-verify` checks every owned checked-in C/C++/Objective-C source
and header against a separately reviewed immutable manifest, without compiling
or executing the inspected source:

```powershell
$manifest = Join-Path $snapshotRoot 'tools/ci/native-boundary.runner.json'
bonsai-ci native-boundary-verify --root $snapshotRoot --manifest $manifest --expected-sha256 $reviewedManifestDigest
```

Use `native-boundary.prism.json` with the independently retained Prism checkout
as `--root`. Each manifest's `sourceRevision` identifies its reviewed source
snapshot. The command verifies exact file bytes,
not Git branch/HEAD provenance: `gitRevisionVerified` stays false. Bind the
reviewed manifest digest and original source revision independently; computing a
new digest from changed bytes is not inventory acceptance.

Here `$snapshotRoot` supplies the manifest's exact reviewed input bytes. Runner's
manifest tracks its sole remaining Windows queue ABI C control
(`tools/hexagon/windows_queue_abi.c`, zero checked-in C++ files) and native Rust
replay/build edges after public-wire retirement; Prism's manifest
(`sourceRevision`: `2215167fca93d67a86df7caccee28532c8fcce3b`) binds **zero**
checked-in C/C++ files (`"files": []`) and 143 operative/contract edges across
all 44 families following full retirement of `tools/prism/upstream/common/`
(while retaining the Rust `PQ2`/`PTQ1` `bridge/` and build files without checked-in
C++, with `retirementQualified: false` pending hosted CI acceptance). The verifier
checks bytes rather than Git revision provenance; inventory acceptance supplies no
native-model or hosted compiler verdict.

The manifests enumerate Runner's remaining Windows queue ABI C control and
Prism's zero checked-in C/C++ source set alongside retained Rust/build/contract
edges. Each family retains explicit replacement obligations.
Additional identities bind operative compiler/provisioning/dispatcher/cache/
packaging paths and immutable catalog, migration, required-green-ID and complete
ordered backend geometry contracts. The 22,817 correctness geometries and 1,530
performance workloads retain their separate original byte identities.

The scan rejects added, omitted, deleted or changed native files, changed declared
edges, unsafe/aliased paths, links/reparse points, empty obligations and every
`retirementQualified: true` claim. A reviewed deletion is an inventory change;
independent parity and retirement qualification remain separate requirements.
Git administration, independent worktrees and Cargo `target` outputs have fixed
explicit exclusions; Runner's separately pinned `third_party` vendor submodules
are outside the owned-file boundary. Historical `.c.txt` observations remain data;
an operative `.c` file cannot hide in an evidence directory. External archives,
generated translation-unit closure, downloaded DLLs, vendor ABI decisions and
MSVC unwinding retain their separate inventories and acceptance gates.

Limits are 2 MiB per manifest, 4,096 source files and edges each, 64 families,
32 MiB per retained identity, 128 MiB aggregate identity bytes, 100,000 visited
filesystem entries and 64 directory levels. Named `native_boundary_`
controls exercise exact sets, tamper, deletion, qualification refusal, refresh
behavior and explicit vendor/data boundaries. They supply no native model, ABI
or performance verdict.

To refresh tracked `files`, `edges` and `sourceRevision` in
`tools/ci/native-boundary.runner.json` from on-disk working-tree bytes without
adding or deleting tracked native files:

```powershell
bonsai-ci native-boundary-refresh --check
bonsai-ci native-boundary-refresh --revision $reviewedSha
```

`--root PATH` selects the repository root (defaulting to `GITHUB_WORKSPACE` or
the current directory), `--revision SHA` sets an explicit 40-character lowercase
`sourceRevision`, and `--check` fails listing stale entries without modifying
the manifest. Clean manifests return a no-op message without rewriting bytes,
and added or deleted C/C++/Objective-C files continue to reject.

## Workflow scope

The retained workflows own current checks or open gates in [PLAN.md](../../PLAN.md):

| Purpose | Workflows |
| --- | --- |
| Routine source checks | `foundation`, `source-checks` |
| Hosted Bonsai 2.5 lifecycle package preparation | `foundation` with `prepare_model_acceptance=true` |
| Windows ARM64 packaging and publication | `release` |
| Native accelerator and containment controls | `hexagon-qualification`, `sandbox-qualification` |
| Hosted speech evaluation | `tts-evaluation` |

Legacy Swift Bonsai 2, PTQ1, Orca, Prism `0.1.23`–`0.1.25` (`cpu-bundle-comparison`,
`x2-cpu-evaluation`, `native-ptq1-numerics`, `native-runtime-acceptance`,
`ptq1-packing-qualification`, `ptq1-public-authoring-reference`), and `json-candidate`
workflows were retired after upgrading to Ternary Bonsai 2.5.
Their source-bound historical receipts use their producing revision and validator.

Source checks select portable, Markdown and dependency jobs by changed paths.
Hexagon qualification owns the independent hosted Windows ABI control.

The [native CPU bundle evaluator](../cpu-bundle/README.md) documents the
retired `0.1.23`/`0.1.25` comparison and current-source offline admission.

Native `plan`/`screen-plan` commands inspect LoRA/PTQ1 policy without capture.
Outstanding model/device/provenance/performance and independent evaluation gates live in [PLAN.md](../../PLAN.md).

## Current source acceptance contract

[C1 in PLAN.md](../../PLAN.md#publication-and-qualification-prerequisites)
owns the pending exact-source CI decision. These checks define its acceptance.

Require owner-operated Source checks,
Foundation and dependency-audit acceptance for the published startup,
staged-index, ASR/UI fixture, workflow-consolidation and dependency corrections,
syntax/selector guards, portable and planner compiler-cache recovery, portable
environment fixtures and separate hosted/device scheduling. Qualify
producer/check overlap, TTS-only routing, complete lane cache-input closure,
separate build/check snapshots, coordinator-only fast bootstrap and exact-source
Foundation acceptance before release. Verify cache hits and rejection of invalid
artifacts. Verify that source builds use the checked ARM64 flags, retain static
CRT and reuse receipts for unchanged inputs. Verify that a cold Windows ARM64
build links host build scripts/proc macros and target binaries/tests with the
pinned Rust toolchain's bundled `rust-lld`, including plain Cargo tests and
explicit-target named tests, with no Microsoft linker fallback. Keep target CRT
flags off host artifacts and verify PE machine, imports, debug symbols and
strict owned-process teardown in their respective lanes. Include host linker
configuration in cache-input mutation and exact-hit coverage. The independent
Windows public ABI lane retains its C compiler and checks its bundled-LLD link
and source-bound compiler/linker identity separately. Compare cold, unchanged
and edited production builds on matching hosted images using [build timing](#hosted-build-timing),
including cache transfer and storage costs. Measure ASR build timings with
Cargo and keep qualification-only modules out of ordinary service builds.
Preserve every selected analyzer, test, reference and integration verdict and
keep O3 Release builds non-incremental. Include fresh
advisory and yank checks for the Runner workspace, SDK reader, standalone
ZwZ2 tokenizer and exact distributed Prism lockfiles. Replay the pinned SDK
archive with the patched tar parser and Unicode 16 collision checks. Verify
cold/hit/input-change paths, failed-regression recovery and independent push handoffs.
Verify per-test timing reports, shared UI font discovery, native process-tree
fixtures and concurrent/virtual-time broker controls in their owning lanes.
Compare source-selector setup, cache-input mutations, ASR attention and
ARM64 quantization references, concurrent TTS convolution, Unicode Find,
CPU replay identity controls and LoRA audit fixtures on matching hosted
images. Confirm the original selections, case matrices and verdicts.

Include first-failure termination and explicit pending selections for local
focused checks while preserving hosted ordinary-verdict coverage.
Follow the [startup preflight](#action-dependency-pins) before
workflow changes and verify supported self-hosted runner versions.
Include the [failure audit and latest ten-run follow-up](../../docs/evidence/ci-failure-audit.md), exact-source
Release prerequisite/rerun admission, dispatch-only required tag/revision and
version title, no successful skip when prerequisites or identity fail,
production-only lanes and same-run tool reuse. Verify the coordinator dispatches
once after both exact push prerequisites are green, retains the reservation on
`-NoWait`, and resumes that run without re-dispatching. The release prerequisite
report records both run attempts, rechecks
them after artifact intake, and rejects repeated artifact IDs and ambiguous
available build names. Verify unrestricted main-push verdicts with unchanged
scoped selection; immutable outgoing-tip push checks; public-input writer/identity handoff; and
narrow projection dependency builds. Local focused checks leave hosted gates
pending. The audit records the historical linker-child identity as unknown.

Qualify the final snapshot-config regression and complete push adapter, preparation
receipt/invalidation, packaged-shell and historical-tip/output-bound controls
in owning CI; local focused controls do not establish complete acceptance. Keep
helper preparation independent of redirected standard input and supervised in
Rust within its declared allowance; explicit preparation retains external
supervision. Qualify one-attempt full automatic preparation through an
independently provisioned prebuilt maintenance executable when the recovery
supervisor is unavailable or invalid: prerequisite/capability admission,
archived committed preparation, both receipt checks/invalidation, native
timeout and original-ref continuation within the original shared push allowance.

Qualify one-attempt automatic checker recovery through
the independently source/digest-bound native supervisor: missing/stale/corrupt
checker receipts, array-valued receipt-field rejection, unchanged fast path,
recovery-helper rejection, nonce-driven corrupted linked-output regeneration,
target-specific recompilation with dependency/library reuse, legacy-cache
compatibility without directory deletion or cache marking, offline incremental reuse,
failed-build receipt invalidation, process-tree teardown
and immutable-tip continuation within the original shared push allowance.

Qualify trusted candidate-root adapter controls for both cache actions and
source selection, including non-HEAD mutations and poisoned candidate fixtures;
assertions and support remain bound to committed checking policy. Qualify
failed-preparation receipt invalidation. Verify explicit target/output preparation
against inherited Cargo target overrides before claiming prepared-helper admission.

Include policy-only bootstrap closure, batched script scope/rejection controls
and source-language scan newline diagnostics in owning CI acceptance.
Qualify parallel formatter root/configuration/failure parity, managed AST
traversal and pinned linter archive cache-hit/poisoning controls.
Include portable maintenance consumer selection and budget/verdict fixtures,
complete pinned public-ABI source intake before downloads, formatter-config
and native-boundary Git-attribute push selection, and behavior-focused Clippy
policy. Qualify the push guard's WinRT and Win32 Energy Saver readings against
Windows Settings on battery and AC, including an unavailable pre-bootstrap
checker.

Evaluate the checked-tools producer, shared regression runner and native
acceptance cache on cold builds, exact hits and relevant input changes. Verify
fresh same-run packages, source and digest admission, and every selected check.
Verify recovery after failed analyzers or tests, immutable exact hits, skipped
saves after cancellation or setup failure, and nonblocking optional saves.

Require the owning Source checks and Foundation compiler, analyzer and selected
regression verdicts for the [screening hardening controls](../../docs/validation.md#focused-local-checks)
(`#8`, `#14`, `#45`–`#51`).

## Admit a candidate before updating main

Review and integrate the candidate locally first. Record the advertised
remote main as the base and stage the exact candidate SHA under
`refs/heads/candidates/<sha>`. The tracked hook checks staged refs without
contacting hosted CI. With the candidate workflow already on trusted
remote main, the owner dispatches it at that main ref.

```powershell
gh workflow run candidate-sanity.yml --ref main -f base=$base -f candidate=$candidate
```

The run checks out the trusted workflow base and the exact candidate
separately. The reviewed impact policy selects portable Cargo compilation,
Windows Rustdoc, full-tree Markdown and device-free Hexagon ledgers. The
four-lock dependency audit always runs on the candidate. The verdict
requires every selected job to succeed and verifies each deliberate skip.

From a separately controlled, reviewed checker build, run the attester with
an installation token for the dedicated GitHub App already present in
`BONSAI_CANDIDATE_APP_TOKEN`. Give the App repository metadata, Actions read
and Checks write access. Keep that token outside candidate jobs and their
runner environments. The attester checks the completed run attempt, its
authenticated GitHub job results and the current remote base, then posts
`Runner candidate sanity` on the candidate. The audit must be at most one
hour old at issuance and promotion.

```powershell
bonsai-ci candidate-attest --base $base --candidate $candidate --run-id $runId --app-id $appId
git config --local bonsai.promotionCheckAppId $appId
bonsai-ci promote-main --root . --base $base --candidate $candidate
```

First qualify a blocked and an accepted fast-forward on a controlled branch.
Then enable a main-only ruleset requiring `Runner candidate sanity` from the
expected App, with force updates and deletion disabled and no bypass of the
required check. Restrict main writers separately to the owner-controlled
publisher and apply the check rule to that publisher too. Use the same
coordinator checkout for ordinary promotion and coordinated release. The
local reservation is shared across its linked worktrees. The remote writer
restriction is what gives that reservation authority across other clones.
Exact main-push Foundation and Source checks still qualify a release.
[GitHub ruleset options](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-rulesets/available-rules-for-rulesets)

## Native acceptance admission

The library and `native-acceptance-guard --json REQUEST` validate libtest
results for native sandbox and regression checks. The `test-output` operation
requires a successful process and exactly one complete summary with positive
passes, zero failures and zero ignored tests. Supply `expectedCase` for an exact
named control. The guard requires one successful result line for that case
before the summary and a pass count of one. Summary-only consumers can supply
`expectedPassed` for a fixed count or `null` for a nonempty group. Duplicate
summaries and malformed trailing content fail.

The [shared native regression action](../../.github/actions/native-regressions/action.yml)
forwards one bounded request to `bonsai-ci native-regressions --request -`.
Rust admits the complete package, compiler, external target and typed selection
inventory before the first Cargo invocation and uses
`native-acceptance-guard`'s output policy in-process. The Windows runner
contains each process tree and passes the checkout's Cargo configuration and
explicit Windows ARM64 target when compiling from scratch.
The runner and the native UI test launcher require a single matching Cargo
test-executable record. Repeated records fail even when their paths are equal.
Exact selections verify the case name printed by libtest. Groups require their
declared positive count or a nonempty result. Missing, failed, ignored,
duplicate or malformed results stop the selection. Passing work retains no
build chatter. Actionable failures keep a selected diagnostic.
`planOnly: true` returns admitted arguments without executing them.

For one authorized physical test whose native ARM64 executable is already built,
use `bonsai-ci prebuilt-test --json REQUEST`. Prepare both binaries separately
from the declared owner workload. Bind the exact source revision, executable
path, length and SHA-256 to the producing build's reviewed compiler-artifact
record. The typed request contains `sourceRevision` (40 lowercase hex digits),
`executable` (absolute PE executable path), `executableBytes`,
`executableSha256` (64 lowercase hex digits), `case` (full libtest name),
`ignoredOnly` (true for an ignored physical fixture; false otherwise),
`ownerStartedUnixMs` and `deadlineUnixMs` (one predeclared UTC interval, at
most 300 seconds), and `evidence` (new absolute JSON receipt path in an
existing plain directory). The native supervisor checks the held image and
its digest before launching exactly one case, with no Cargo invocation.
It stops admitting work ten seconds before the same deadline to reserve
Job teardown and receipt retention. It rejects missing/ignored/multiple
results, nonzero exit, incomplete output and surviving Job members, records
aggregate and arm power endpoints (unknown explicitly preserved), and requires
confirming Job emptiness and scratch cleanup. A passing receipt also requires
the supervisor's successful exit within the original owner deadline; native
synchronous I/O is not preemptible. This is a focused device control, not a
benchmark, full-suite result, source-provenance issuer or promotion verdict.


Native regression fixture tests run directly in Rust (`checks::regressions::tests`),
and Foundation handoff/cache/workflow contracts run via `bonsai-ci workflow-contracts`
and `cargo test --package bonsai-ci`. Hosted/device acceptance remains pending.
[Source checks](../../.github/workflows/source-checks.yml) run separate portable,
Markdown and dependency-audit jobs on hosted Linux ARM64. Pull requests to `main`
select portable checks for changes outside documentation: workspace formatting,
portable CI/CPU-policy/broker compilation and six exact named routing, gate and
request-policy regressions. Missing named cases fail the screen. Markdown or
linter changes select `rumdl` against [`.rumdl.toml`](../../.rumdl.toml), while
relevant main pushes and the weekly schedule select a fresh dependency audit.
Manual dispatch selects portable and Markdown checks on any branch, plus the
audit on `main`. Unknown source ranges select all checks eligible for that event.
Pull-request checks supersede only their own pending work; other eligible events
keep independent runs. A failed preflight fails every eligible check before checkout or compilation.
Source-checks workflow edits select every eligible check. These jobs retain read-only repository
permissions and use no models or physical devices; Foundation and device acceptance
remain separate requirements.

Markdown checks run `rumdl check --no-cache .` to catch structural defects
(broken links, fragments, nested/unclosed code fences and encoding errors)
without enforcing stylistic wrapping, spacing or table alignment preferences.

Source checks share one checkout for selection, language/startup guards, tracked
PowerShell syntax, workflow syntax and action-lock verification. The PowerShell
check parses tracked `.ps1`, `.psm1` and `.psd1` files without running them. A
failed preflight fails every eligible downstream check before its checkout. Only
pull-request runs supersede one another because their source range is cumulative.
Push, weekly and manual runs use independent groups, so incremental push coverage
survives a later unrelated push and an older preflight cannot cancel a newer result
after finishing out of order.

The portable screen restores compiler outputs isolated by image, compiler and
locked inputs, with Cargo content freshness enabled. Every selected check still
runs. Failed compilation/tests can preserve useful outputs; cancelled runs,
setup failures and exact hits do not save, and an optional save cannot change
the check verdict. Hosted cold/hit/input-change acceptance remains pending.

Preparation-only X2 and CPU-bundle dispatches use separate hosted concurrency
groups. Only explicit device requests reserve the shared laptop lane; rejected
legacy TTS targets also stay hosted. Device budgets and admission remain unchanged.

## Native Rust checks

`rust-select` resolves `RUST_LANE` package ownership from the Cargo workspace
and `.github/ci/impact.json` when called with `--lane-scope`. `affected` intersects
the complete lane with the planner's `AFFECTED_PACKAGES` JSON array. `complete`
selects the full lane for build timings. `release` selects the full lane and
includes the tools group in maintenance for production linking. The explicit
selector without `--lane-scope` still accepts ownership in `LANE_PACKAGES`.
The selector writes `BROKER_PACKAGES` to `GITHUB_ENV` and `has-packages` to
`GITHUB_OUTPUT`. Empty intersections stay empty and unknown packages fail.
`config/rust-packages.json` records feature overrides. Historical tips with an
explicit package registry retain their original validation.

`rust-plan` prints the exact Cargo commands without executing them.
`rust-check` executes the same plan on Windows using owned Jobs. Both accept
`--root`, repeated `--package` or `--packages-json`, `--group All|Broker`,
`--profile Foundation|Compatibility|Native`, repeated `--phase`, `--toolchain`,
`--offline`, `--full-tests` and `--build`. The default phases are format, Clippy
and rustdoc; the default compiler comes from the repository's pinned channel
with its production Windows ARM64 host. Formatting shares one invocation;
compile phases batch all-feature packages while isolating restricted features.
Rustdoc emits JSON. Commands never widen an explicit package selection.

Focused regressions use one explicit package and up to sixteen repeated
`--test-case module::case` options. Names select exact individual tests, with no
ignored-test override. The default target is `--test-kind lib`; `bin` and `test`
require `--test-target NAME`. With no explicit phase these options select only
the test phase. They cannot combine with `--full-tests`. Each invocation requires
exactly one passing test, zero failures and zero ignored tests; zero matches fail.
The existing aggregate deadline and source/compiler receipts apply, including the
named case and target. Focused selections must not reconstruct a complete suite.
On the owner device, the first failed focused selection stops the command; later
selections remain explicitly pending in `SkippedChecks`. This includes compilation
failures and zero-match or invalid test summaries. Hosted checks continue after
ordinary exit/test failures and retain each selected verdict; supervision or
setup failures still terminate execution.

```powershell
bonsai-ci rust-plan --root $PWD --package bonsai-broker --phase clippy
bonsai-ci rust-check --root $PWD --package bonsai-broker --phase clippy --target C:\Scratch\target --evidence C:\Scratch\new-evidence --timeout-seconds 120
bonsai-ci rust-check --root $PWD --package bonsai-chat --test-kind bin --test-target bonsai-chat --test-case audio_import::isolated::tests::isolated_frames_flush_small_recordings_before_waiting_for_permit --target C:\Scratch\target --evidence C:\Scratch\focused-evidence --timeout-seconds 120
```

Execution requires expanded absolute external `--target` and new `--evidence`
directories that do not overlap. Place both outside every Git checkout, including
the primary checkout when checking a linked worktree. Both `rust-check` and `native-regressions`
set `CARGO_TARGET_DIR` and `CARGO_BUILD_BUILD_DIR` to their selected target
directory, so inherited Cargo settings cannot redirect intermediate artifacts.
The target path cannot contain Cargo build-directory template braces.
The schema-v2 `rust-checks.json` receipt and logs retain command arguments,
selected packages, source/lock/registry
SHA-256 values, compiler identity, elapsed time and failures. Synthetic test
temporary files remain in a separate retained system-temp directory and are not
uploaded with evidence. Child environment overlays preserve inherited Windows
and profile variables. A command timeout or output overflow kills its complete
Job; stdout and stderr each have a 16 MiB bound. Nonzero checks are retained
while later planned checks continue. Process/timeout errors stop the plan.
The console identifies each command and its log, then prints the final 12 KiB
of each failed command's stdout and stderr, including timeout/output-limit
failures. Excerpts label truncation and empty streams, replace terminal controls
and prefix captured lines so output cannot become GitHub workflow commands.
Full original logs and the source-bound receipt remain in the lane artifact;
the final error names the unsuccessful checks.

Complete suites require `GITHUB_ACTIONS=true` and `GITHUB_REF=refs/heads/main`
before creating outputs. Ordinary hosted checks retain per-command timeouts
(1-3600 seconds). Windows Release explicitly selects `--github-release` for its
Cargo checks/builds and preparation: these inherit GitHub's execution cap without
a project deadline. That flag requires this repository's exact main release
workflow on hosted Windows ARM64 and its explicit build marker; other contexts
are rejected. Network, model, output-size and owned-cleanup safeguards retain
their bounds. Other executions share a 290-second maximum, reserving time within
the owner's five-minute aggregate allowance for teardown; setup before this
command still consumes that allowance. The caller must select a feasible
smaller workload and timeout. This command never runs benchmarks.

Foundation bootstraps this command on hosted Windows using the pinned compiler
and a separate target/image so it can subsequently check and rebuild itself.
A verified exact-input executable cache avoids repeated bootstrap compilation and
Rust setup. Its receipt binds source, toolchain, runner image/OS, build overrides,
Cargo-home configuration and the native ARM64 executable digest; it never supplies
test or acceptance results. Changed inputs use the incremental target fallback and
build again. Invalid receipts or executable bytes fail before selection. The host
key distinguishes one multiline override from multiple separate overrides. The
shared toolchain action skips duplicate cache extraction/installation only for the same
request already verified in that job, and rechecks compiler, sysroot and components
on every invocation. Only the coordinator's own bootstrap build disables LLVM
optimization and uses 256 code generation units to reduce cold startup work.
These overrides are scoped to that build step and bound by its source identity;
application strict Release profiles and all check/test flags remain unchanged.
The packaged maintenance-tool cache includes every local dependency and embedded
production input, including audio, speech model locks, the diagnostic
manifest, launcher icon and notices. Its exact executable and incremental target
keys share the same source/build-environment identity. Exact executable caches have
no fallback keys; restored Cargo targets still require fresh build/check commands.
The shared Rust lanes use `rust-select --cache-inputs` to key compiler
snapshots on tracked Cargo inputs and the
lane's transitive workspace dependency files. Shared and external package
inputs are declared in [impact policy](../../.github/ci/impact.json). One source
identity serves build and check snapshots, which keep distinct keys.
The shared Rust lanes restore and save compiler caches separately. A failed
analyzer or test can retain compiler outputs after owned cleanup, so its repair
can reuse dependency builds. Cancelled runs and failed cache restores do not
save, and exact hits remain immutable. Optional save failures cannot change a
check verdict. Cache paths contain no evidence or acceptance receipts; every
format, analyzer, documentation, test and build command still runs. Hosted cold,
warm and failed-check recovery acceptance remains pending under C1.
A self-hosted cache miss never compiles the CI bootstrap. Rust tests own feature,
batching, selection, suite guards, caller identity and immutable publication.

The Linux Foundation planner and orchestration job restore and save compiler
outputs separately. The planner and Windows Release validation share the
`ci-planner` profile. Its short-lived Linux ARM64 CI executable and dependencies
build without optimization, debug symbols or incremental state. The same
executable runs the Foundation gate. Production binaries retain the release profile.
The orchestration archive serves the Linux Rust test targets. An attempted impact
or CI-tool regression step permits an optional save in its own job, including
after failure. Setup failures, cancellation and immutable exact hits skip saves.
Every fixture, Rust regression, impact selection and executable publication still
runs on cache hits. The caches contain build inputs/outputs, never gate results.

### Hosted build timing

The owner can manually dispatch Foundation with `build_timings` set to `cold`
or `cached` and choose one `timing_lane`. This runs the selected build phase on
hosted Windows ARM64 with Release optimization. The ASR timing lane uses the
same `rust-service` feature selection as Windows Release.
The default `off` retains ordinary Foundation scheduling and acceptance.
Timing-only runs supply build evidence and are ineligible for release prerequisites.

Use `cold` to bypass the selected lane's Cargo cache. Compiler and tool
bootstrap caches can still be reused. Use `cached` to observe ordinary lane
cache behavior. Compare cold, unchanged and edited sources on matching runner
images with the same compiler, lane, feature selection and build profile.
Compare cache restore/save step times separately from Cargo
wall time. An exact cache hit can produce a report with zero compilation
units. Check the requested and restored cache keys in `rust-checks.json`.
The cache key binds the feature profile and separates `checks` from `build`.
A matching profile's `checks` snapshot can supply unchanged-source outputs
for a `build` key. An edited rebuild needs a restored snapshot with different
source inputs.

The lane's `broker-checks` artifact includes the timed command receipt and
Cargo's [HTML build timing reports](https://doc.rust-lang.org/cargo/reference/timings.html).
Use the reports to identify expensive units and their dependency paths.
Record image, compiler, checked revision, cache outcome and elapsed times in
the comparison summary.

## Action dependency pins

Keep every external action and reusable-workflow `uses:` reference at a full
40-character commit SHA, including references inside composite actions. Keep
release versions in comments for review. Same-repository actions use `$/` paths
so GitHub and the lockfile tool can inspect their dependency closure.

The generated [actions.lock](../../.github/workflows/actions.lock) records the
upstream reference, resolved commit and repository identities. Source checks run
`gh actions-lock --verify` to reject missing, stale or unverifiable lock entries.
The independent [startup preflight](check_workflow_startup.ps1) also checks the
literal references GitHub requires before creating any jobs, including the
dependency closure of same-repository composites, and enforces our inline-SHA
policy. A tag-keyed lock entry does not cover an inline `@SHA` reference even when
both resolve to the same commit. Local startup checks do not verify upstream
provenance or replace GitHub workflow validation.

The separate [syntax check](check_workflow_syntax.ps1) uses checksum-pinned
[actionlint 1.7.12](https://github.com/rhysd/actionlint/releases/tag/v1.7.12) to
reject malformed YAML, expressions, job dependencies and local action inputs.
It downloads a small standalone binary with bounded retries, verifies the archive,
and removes its scratch directory afterward. Optional shellcheck and pyflakes
integrations are disabled, so checks are consistent without extra runtimes.
The older parser receives only actual `$/` action references normalized to `./`
in memory; embedded scripts and original files are preserved. The startup guard
continues to validate the original pins and dependency closure independently.

Run `pwsh -NoProfile -File tools/ci/check_workflow_syntax.ps1` locally, or supply
`-ActionlintPath C:\Tools\actionlint.exe` for an already trusted offline binary
at that version. Hosted preflight adds `-CheckFixtures` to run the syntax mutation
controls with the same binary. A focused local control adds, for example,
`-CheckFixtures -FixtureCase syntax_checks_normalized_local_action_inputs`.

The official lock identity is `owner/repository@SHA`: sub-actions such as
`actions/cache/restore@SHA` and external reusable-workflow paths share that exact
repository/SHA key. The startup guard validates the entire reference before
matching this repository key; a mutable reference or different SHA still fails.
A `sha-as-ref` warning is expected for deliberate full-SHA references; keep the
SHA and its exact lockfile key rather than changing the reference to a tag.

Use only the official `github/gh-actions-lock` tool at the version and binary
SHA-256 recorded in Source checks. The workflow verifies the downloaded bytes
before executing them. Keep additions to CI dependencies sparse: each action,
linter and downloaded tool adds code and maintainers to the trust boundary.
Update the tool's release version and reviewed checksum together; do not fetch a
fresh checksum at runtime or install an unpinned extension. No extra YAML parser
or security linter is required for this lockfile check.

For native Windows ARM64 maintenance, the same official v0.4.1 release supplies
[`windows-arm64.exe`](https://github.com/github/gh-actions-lock/releases/download/v0.4.1/windows-arm64.exe),
SHA-256 `6e769101eb05342b1e29585f39aa14b8a0be8cac8fe8cb9fd0b21177abe7294f`.
Verify those bytes before execution. The native extension executable accepts
`--no-narrow` and `--verify` directly when no global `gh` extension is installed.

When changing an action, use a disposable worktree and the same verified tool:

1. Resolve the intended upstream release to its commit and update every affected
   workflow and composite-action SHA, retaining its version comment.
2. Run `gh actions-lock --no-narrow` to regenerate the lockfile while preserving
   inline SHA references. The generated dependency keys must match the literal
   `uses:` references; a symbolic upstream `ref` retains provenance separately.
   Never restore inline SHAs after generating a tag-keyed lockfile without
   regenerating the matching entries. To repair an existing tag-keyed lockfile
   after that mistake, run `gh actions-lock --relock --no-narrow` once to rebuild
   the closure, and verify that reviewed commits and repository identities stay
   unchanged. A routine generation can otherwise retain the existing tag keys.
3. Before committing any workflow, composite action or lockfile change, run
   `pwsh -NoProfile -File tools/ci/check_workflow_startup.ps1` and
   `pwsh -NoProfile -File tools/ci/test_workflow_startup.ps1` from
   the repository root. These offline checks need no compiler or downloaded tool.
   A GitHub startup rejection also prevents its CI preflight from running, so
   this local check is required.
4. Run `gh actions-lock --verify` against the complete workflow directory. Review
   the workflow, composite-action and lockfile changes together, including any
   added transitive dependencies or changed repository identities.

Do not use `--accept-moved` in automation. Investigate moved references before
accepting them. Local verification does not establish a hosted CI verdict, and
push authorization and CI ownership follow [AGENTS.md](../../AGENTS.md).

### Local commit guard

Enable the tracked offline pre-commit guard once per clone, after reviewing its
contents. If `git config --get core.hooksPath` reports an existing hook directory,
integrate this check into that hook instead of replacing it.

```powershell
git config --local core.hooksPath .githooks
```

The hook runs `pwsh -NoProfile -File tools/ci/check_staged_workflows.ps1` with PowerShell 7.6 or
newer. It checks the index that will become the commit: an unstaged lockfile
repair cannot conceal a broken staged workflow, and an unrelated unstaged edit
cannot invalidate a correct staged snapshot. It copies only staged YAML and
`actions.lock` to temporary storage, follows the existing startup preflight's
same-repository dependency closure, and removes that storage afterward. Git errors,
conflicted inputs, unsupported manifest symlinks and missing PowerShell 7.6+ block the
commit. The guard leaves the index and working tree unchanged and uses no
network, compiler or models.

Any staged YAML change selects the check because same-repository actions can
live outside `.github/actions`; lockfile and guard changes also select it.
Ordinary Rust and documentation edits skip the snapshot check. Hooks are local
and can be bypassed, so keep the required pre-commit commands above, the hosted
offline preflight and `gh actions-lock --verify`. The guard checks lock coverage
and pin policy, not general YAML/Actions syntax or upstream provenance.

Run its focused real-index regressions with
`pwsh -NoProfile -File tools/ci/test_staged_workflows.ps1`.

### Local push guard

The tracked `pre-push` hook uses the same `core.hooksPath = .githooks` setting.
It admits a prepared, source/digest-bound `bonsai-ci` and reads committed `HEAD`
policy in temporary storage, then checks the actual outgoing branch/tag objects supplied by Git.
Each distinct commit is checked once, with the union of changes for every ref
that sends it. Annotated tags resolve to their commits, deleted refs introduce
no source, and an unavailable remote base selects the complete tree.
Ref aliases share object lookups and diffs. A complete-tree selection supplies
the same blob inventory used for cached source synchronization, and diffs
against known bases still contribute paths deleted from the outgoing tree.
A separate temporary Git index materializes each tip with its committed
`.gitattributes` via `git --attr-source`. Large checkouts use up to four Git
workers. Unstaged fixes cannot conceal a broken commit.
The wrapper clears the caller's Git repository context before running native
checks so linked-worktree hooks can exercise temporary Git test repositories.

Before publishing Prism for a coordinated Runner release, the coordinator
checks the committed Runner workspace version, README, Foundation handoff,
Windows Release dispatch and Source checks contracts in the same snapshot
used for native inventory verification. The push guard repeats those offline
checks on a reserved Runner main tip, matches the workspace version to the
reserved tag and verifies the Prism runtime lock against the native reference
and Cargo Git pins. This also covers version-only diffs without an additional
checkout or hosted request.

If the native-boundary check finds stale fingerprints in a valid inventory, it
generates a refresh from that exact tip. The hook applies the refresh to the
working-tree manifest when `HEAD` matches the rejected tip and the manifest is
clean in both the index and working tree. Otherwise it prints the path to a
temporary patch. Commit the refresh before retrying the push. Added or missing
inventory files require a reviewed inventory change. Passing checks do no repair
work.

Pushes with a valid checker resolve its ordered input identities in one Git command
and extract only the committed checking-policy scripts and their support.
Full automatic preparation also extracts the committed preparation adapter and
passes the captured commit to the supervised process. The complete source
archive is extracted once in that process. Bootstrap ZIPs use storage mode.
Preparation and checker-only recovery synchronize the committed source
under `<target>-source` (coordinated via an exclusive `.bonsai-source.lock` file lock)
so Cargo paths and unchanged-file timestamps and fingerprints remain warm across runs;
outgoing tip snapshots passed to `push-sanity` synchronize into `<target>-source`
for the same content-fingerprint reuse. Preparation, recovery and `push-sanity`
isolate `CARGO_BUILD_BUILD_DIR` to `<target>` alongside
`CARGO_BUILD_FINGERPRINT=content` so build-script and intermediate units never
thrash against a developer's `shared-build` directory. An empty
source cache can be checked out directly. Full Rust source mirrors compare
disjoint subtrees across up to four threads and preserve timestamps for equal
files. A change to any committed
`.gitattributes` invalidates cached checkout identities, even for unchanged
blobs. The workspace registry and impact config share a parsed workspace graph
for their early validation.
Under `.bonsai-source.lock`, `push-sanity` bounds the shared `<target>` cache by
pruning `incremental/` directories above 6 GiB and resetting accumulated dependency
generations above 10 GiB while preserving verified helper binaries, receipts and
`.bonsai-source-blobs.json`. The first cache walk also counts the files that
survive incremental pruning, avoiding a second walk when they fit below the
hard limit.
When an outgoing commit passes the fast in-process guards, `push-sanity` runs
read-only pre-Cargo checks concurrently: workspace formatting, full-tree
Markdown, target-cache pruning and a single supervised PowerShell process for
owned-language, PowerShell-syntax, workflow-startup/syntax and static
cache-closure checks. Candidate-executing adapter scripts only run after
all four checks pass. The guard reports every failed parallel check together.
Within that PowerShell batch, each trusted script runs in a
child scope and rejects a failed call before starting another. Source-language
scanning filters whole files with the existing expressions before entering
per-line diagnostics; PowerShell AST checks and multiline Rust resolution checks
still inspect their complete inputs. AST traversal uses a managed command-type
predicate, preserving nested command inspection without entering PowerShell for
every AST node.

Cargo still discovers formatting targets from package boundaries, using the
outgoing source's dated compiler pin and at most four supervised native workers.
When an outgoing tip edits only workspace `.rs` files without touching
`Cargo.toml`, `rust-toolchain.toml`, `.cargo/` or formatter configurations,
`rustfmt` scopes checks to the affected packages; otherwise it falls back to
`--all`. External roots
or nested formatter configurations retain the original ordered single session.
Every worker must pass before candidate adapter bodies can execute; all workers
share the original process/output bounds and cleanup reserve.

The screen checks owned-language policy, parses changed PowerShell scripts,
modules and data files without executing them, and checks workspace Rust formatting
when Rust/build inputs or root/nested `rustfmt.toml` / `.rustfmt.toml` files change.
Markdown edits, linter-policy edits and deleted paths select a full-tree
Markdown check on the same immutable snapshot when rumdl 0.3.2 is available.
The hook reports deferred full-tree coverage when the pinned tool is absent.
The hosted candidate owns that verdict on every selected Markdown change.
It also validates workflow startup and Actions syntax when YAML or action inputs
change. Named cache-environment, cache-closure, CI orchestration, toolchain and
source-routing controls exercise the selected candidate workflows and actions.
Affected Rust packages (including embedded lock/asset inputs) also run Windows
ARM64 Clippy across all targets (`--all-features` on standard crates and
`rust-qualification` on `bonsai-speech-asr`) plus `aarch64-unknown-linux-gnu`
Clippy across all targets on portable crates and `bonsai-ci` (`--no-default-features`).
Changes affecting only `bonsai-ci` (without other non-ASR packages) scope
Windows Clippy to `bonsai-ci` alone (`ci_clippy_only`). Analyzer (`clippy` and
`check`) invocations disable incremental compilation (`CARGO_INCREMENTAL=0`) to
avoid metadata cache bloat, while local test builds use `CARGO_INCREMENTAL=1`,
`opt-level = 0` and no PDBs (`debug = 0`). The hook reports local Linux coverage
or a missing cross target. The hosted
candidate compiles the actual planner and CPU-bundle contexts on Linux ARM64.
Clippy runs before the selected Rust regressions link test executables. The guard
reports stage and cumulative Cargo times as each
stage passes, under the same aggregate deadline.
Edits to portable packaging, publication, their submodules or release
scripts select both packaging and release tool library tests in one Cargo
invocation, even when a script selects no Cargo package. These use local
fixtures for publication, notice collection, manifest checks and recovery.
The local tools regression command also sets test optimization to zero for
`faer` and the four generated `nano-gemm` kernel crates. The workspace's
dependency override otherwise optimizes them even in an unoptimized test
build. Features, test filters and the aggregate work limit stay the same.
Trusted assertions and support come from committed checking policy; adapter
inputs come from each immutable outgoing snapshot, including non-HEAD/historical
tips. Candidate fixture scripts cannot replace those assertions. Basic
syntax/format/workflow checks also inspect every outgoing snapshot. It adds no PowerShell style rules, model work, full test suite,
dependency audit or benchmark. Foundation retains Release compilation, analyzers and
complete tests; this screen does not establish their verdicts.

Prerequisites are native Windows ARM64, PowerShell 7.6+, Git, the pinned Rust
toolchain and cached locked dependencies. When `cargo.exe` is absent from
`PATH`, `check_push_sanity.ps1` prepends `$env:CARGO_HOME\bin` or
`%USERPROFILE%\.cargo\bin` (when present) for the duration of the check and
restores the caller's `PATH` on exit. A valid checker requires no maintenance
executable. When both the checker and its recovery supervisor need repair, the
hook automatically prepares them through an independently trusted prebuilt
`bonsai-tools.exe`. It selects `BONSAI_TOOLS_PATH`, then
`aarch64-pc-windows-msvc/release/bonsai-tools.exe` or `release/bonsai-tools.exe`
under `%LOCALAPPDATA%\SnapdragonBonsai\build\maintenance`, then `bonsai-tools.exe` on
PATH. This maintenance executable is a provisioning
prerequisite with the existing `release-tool invoke` capability and can come from
an earlier source revision. An unavailable or unsupported maintenance executable
fails closed; automatic bootstrap compilation is not attempted.

Explicit preparation remains available. It builds both `bonsai-ci.exe` and
`bonsai-push-recovery.exe` from committed source. Run it in a predeclared
source-build allowance under external Rust process-tree supervision:

```powershell
pwsh -NoLogo -NoProfile -File tools/ci/check_push_sanity.ps1 -Prepare
```

Explicit preparation ignores standard input, so an open redirected input stream
cannot block it before the build starts.

Preparation selects the explicit Windows ARM64 target and matching output paths,
so inherited Cargo target settings cannot cause old host binaries to be receipted.
Each receipt records committed Git input identities and the executable digest.
The checker receipt binds both the complete input tree and the compiler source
view. Helper builds omit the Runner native-boundary manifest from that view.
Manifest-only commits can reuse the verified checker, which still validates the
manifest from the immutable outgoing tip. Earlier checker receipts trigger a
one-time rebuild.

Receipt admission rejects array-valued identity or digest fields, and every helper
is verified before execution. The recovery helper's independent
identity covers the root manifest, lockfile, compiler pin, `.cargo` and
`src/windows-process`, so ordinary `tools/ci` changes can invalidate the checker
without invalidating its recovery supervisor. Explicit preparation synchronizes
`<target>-source` and makes two target-specific `cargo rustc` calls, one for
each binary, with a fresh invocation metadata nonce, `CARGO_BUILD_BUILD_DIR`
pinned to `<target>`, `opt-level = 0`, `debug = 0`, and content-fingerprint
caching enabled, without duplicating workspace check builds that `push-sanity`
runs per outgoing tip. This forces binary recompilation and relinking while
preserving dependency, unchanged-source timestamp, and library artifacts.
A failed build cannot admit previous helper bytes. An explicit preparation's
caller must enforce the declared source-build allowance.

A missing, stale or corrupt checker or checker receipt triggers one automatic
recovery attempt. The hook removes the invalid checker receipt before verifying
the independent recovery helper and snapshotting committed `HEAD`. The native
supervisor owns one locked, offline `cargo rustc --bin bonsai-ci` invocation and
its descendants with `opt-level = 0`, `debug = 0` and `CARGO_BUILD_BUILD_DIR`
pinned to `<target>`. A fresh target-specific `-C metadata=<nonce>` argument forces
the selected binary to recompile and relink, replacing its output aliases instead
of accepting corrupted cached executable bytes as fresh. Dependency and library
artifacts remain reusable; recovery neither cleans build directories nor marks
an existing cache as safe to delete. The compilation has a 90-second maximum with
reserves for the remaining checks and process-tree cleanup inside the original
push allowance. Nightly checksum/content fingerprints preserve reuse of
unchanged dependency artifacts across fresh archive paths. A successful build
publishes the new checker receipt; the hook verifies it and resumes immutable
outgoing-tip checks, passing all elapsed preparation time into the existing
aggregate deadline. A failed build, exhausted allowance or unavailable dependency
blocks the push without another attempt.

When recovery-helper bytes or their receipt are missing, stale or corrupt, the
hook instead makes one full preparation attempt. The maintenance tool's existing
native `release-tool invoke` operation owns an absolute CMD batch that starts
packaged PowerShell normally inside its Job and calls the archived committed
adapter with `-Prepare`. `buildCommand` remains false, preserving the native
timeout even in a hosted release environment. The timeout is at most 180 seconds,
shrinks with the original elapsed time and retains 35 seconds before the
270-second work deadline for subsequent checking and cleanup. The hook retains
the original outgoing ref updates and passes the outer elapsed time into the
checker after preparation; preparation cannot renew the push allowance.
Successful preparation must verify both source/digest-bound receipts against the
outer invocation's committed input identities before checking resumes. A failed
native invocation or failed receipt verification invalidates both receipts and
blocks the push without another attempt. Existing binary and dependency artifacts
remain available for diagnosis and reuse; an invalid checker is never used as
the recovery authority.

A valid checker keeps the policy-only fast path and does not compile. Recovery
fetches no Cargo dependencies and cannot renew an expired clock. Neither recovery
nor explicit preparation supplies an outgoing-tip verdict or authorizes a push.
Owning CI still qualifies complete preparation and recovery receipts, invalidation,
typed receipt-field rejection, nonce-driven corrupted-output regeneration,
dependency/library reuse, legacy-cache compatibility, shared deadlines,
process-tree cleanup, snapshots and batched script controls. It also qualifies
full automatic preparation admission, maintenance prerequisite failures, both
receipt checks, original-ref continuation and budget/failure invalidation.
Local focused checks do not establish that CI verdict.
`BONSAI_ACTIONLINT_PATH` can supply the reviewed actionlint 1.7.12 executable for
an offline syntax check. Otherwise, the checker caches its pinned archive under
`%TEMP%\Bonsai-Actionlint-Cache`, keyed by the compiled archive digest, and fetches
the asset on a cache miss. Every use copies bytes into invocation-private storage
and verifies the digest before extraction. Corrupt cache entries block the check;
cached executables and cached check verdicts are never used. Snapshot intake and
native work share the original allowance;
the native supervisor stops admitting commands at 270 seconds, retaining cleanup
reserve. The wrapper samples power before helper preparation or outgoing checks
and again before it removes the private checker copy, printing a single
`[push-check] Power: before -> after (elapsed)` summary (the checker emits that
summary directly only when invoked standalone). When a verified checker is available, both
reports read Windows 11's `PowerManager.EnergySaverStatus2` directly when
supported. Older Windows builds use the `GUID_ENERGY_SAVER_STATUS` notification.
Standard and high savings both report as on, including on AC. power probe fallback loads `System.Windows.Forms` lazily only when a
verified checker is unavailable or fails. Before a cold
bootstrap, or when the probe cannot determine the state, Energy Saver is
explicitly unknown. These endpoint observations accompany correctness checks.
They do not qualify a performance comparison.

Set `$env:BONSAI_PUSH_TIMINGS = '1'` before a push to print elapsed times for the
supervised native commands. Remove it afterward with
`Remove-Item Env:BONSAI_PUSH_TIMINGS`. Timing output is diagnostic and does not
qualify a performance comparison.

[AGENTS.md](../../AGENTS.md#runner-repository-workflow) prohibits bypassing this
guard. Git hooks remain a local control: an operator who can change Git config
or invoke `--no-verify` can technically bypass them. An absolute remote rejection
requires GitHub rules and restricted bypass/push credentials. This change does
not install remote rules or change the owner's direct-main delivery workflow.
Release separately enforces trusted exact-source CI results at publication.

The workspace requires correctness, suspicious-code and performance Clippy groups,
plus explicit native safety and ownership rules. Style, complexity, pedantic,
nursery and Cargo preference groups are explicitly allowed under `-D warnings`;
new toolchain preferences cannot silently become required checks. Digit grouping,
optional const promotion, unit-expression punctuation, wire field names,
independent selector booleans and source line counts are explicitly allowed.
The operation-grouping heuristic is also disabled after misreading a correct
run/job identity comparison. These preferences must not become release failures.
