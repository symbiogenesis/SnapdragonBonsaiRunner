# Validation

Runner validates its native UI, broker, process/artifact policy, provisioning and
released-runtime integration.
[Prism](https://github.com/symbiogenesis/prism-inference/blob/main/docs/build-and-validation.md)
owns algorithm/upstream conformance. **Local builds, Release analyzers and named
focused tests are allowed. Full suites and benchmarks are CI-only; local filters
must not reconstruct a suite.**

Follow [CI ownership](../AGENTS.md#ci-ownership-and-completion) and the
[owner-device budget and power rules](../AGENTS.md#owner-device-execution-budgets).
Workflow documentation authorizes no dispatch/query; pending CI does not delay
local completion.

Native application acceptance records model-case `powerBefore`, `powerAfter` and
`powerConditions`, with separate observations for each owner, representation or worker
comparison arm. These Rust endpoints follow workflow checkout, package intake and
release verification; they do not establish power during that earlier setup or
later receipt uploads. The owner must separately retain pre-setup and post-workload
aggregate observations within the same declared allowance before another device trial.
Absent aggregate observations remain unknown; later case snapshots cannot fill them.
Native numerical and request-timing captures retain the same
observations for each model sample and the overall capture. Queries use the
existing read-only Windows power API. Unknown or mismatched AC/battery-saver
conditions set `performanceComparisonEligible: false` and leave eligible timing
ratios null; explicitly unqualified ratios and raw observations remain available.
Evaluate completed answers separately from recovery correctness.

Physical Snapdragon capture/qualification workflows, including speech/sandbox,
share the non-cancelling `swift-lora-snapdragon` concurrency group. Hosted targets
have independent groups. Serialization prevents overlapping laptop CI jobs,
without proving the machine otherwise idle. [PLAN.md](../PLAN.md) owns pending acceptance.

## Runner gates

### Actual-model application acceptance

A1 uses the source-bound `bonsai25-pq2-no-adapter-row4`
[broker test](../src/broker/tests/native_model.rs). It explicitly selects
Bonsai 2.5 PQ2 on CPU with four decode and four prefill row workers,
without DaisyRose, residual projection or vision. It checks authenticated
readiness, supplied-history streaming, owned Stop, disconnect recovery,
fresh restart and cleanup. The [daily-use review packet](daily-use-review.md#source-and-acceptance-handoff)
owns the preparation and owner handoff.

The [Foundation workflow](../.github/workflows/foundation.yml) has a separate
hosted preparation mode. It runs strict Release all-target Clippy and production
linking for `bonsai-chat`, `bonsai-broker` and `bonsai-tools` plus model-free
fixture, renderer, profile and owner-shutdown controls.
The source-bound schema-2 package holds `native-model-acceptance.exe`,
`bonsai-tools.exe`, `bonsai-ci.exe`, `strict-release-analyzers.json`,
`workflow-contract.json` and `receipt.json`. Package admission checks the same
run, revision and attempt, bounded exact inventory, file digests and ARM64 PE
identity. The owner uses prebuilt native executables for the selected workload.
Foundation's manual owner opt-in defaults to the standalone PQ2 case and offers
an explicit PTQ1 recovery case. It assigns the selected case to the ephemeral
Windows ARM64 runner registered for that run.
The job shares the non-cancelling Snapdragon device group. It uses the
same-run attempt's hosted package and retains selected acceptance receipts and
sanitized diagnostics under their separate artifact names. The job cap also
covers uploads, scratch cleanup and its final AC and charge observation.

Freeze one original UTC and monotonic clock before checkout and intake, charge
the larger elapsed cost and apply an inherited shorter allowance. Preserve
setup, model-case, process-exit and cleanup reserves under the
[native budget](../tools/bonsai/src/native_acceptance_budget.rs) and
[owner-device rules](../AGENTS.md#owner-device-execution-budgets). Start with
five minutes total and predeclare the smallest supported longer allowance only
when required. Record pending work when the selected workload cannot complete
within that clock.

Keep the credential-free case and host receipts, including partial outcomes,
framed terminal responses, native startup/exit observations, aggregate and
per-owner power, and verified cleanup. Readiness requires the expected model
and worker-policy identities. Cleanup needs the private model acknowledgment,
broker exit, verified empty Jobs and connection refusal on the released listener.
Unknown cleanup blocks another owner. Capture owners and caps are part of the
scope of the recorded lifecycle verdict.

Qualify native UI Stop/Retry independently. B25-1 covers explicit PQ2 CPU recovery
and the previous portable release with its matching runtime and model artifacts.
DaisyRose and PTQ1 retain independent gates for their own profiles.

### Verified DaisyRose broker service

The exact-source Foundation preparation package also contains the ignored
`bonsai25-pq2-daisyrose-row4` profile. Select it in a separate owner-operated
Foundation dispatch with `run_model_acceptance=true` and
`model_acceptance_profile=bonsai25-pq2-daisyrose-row4`. The workflow invokes
`acceptance-driver` with both optional workload flags false. Stage the locked
PQ2, Prism runtime and matching DaisyRose GGUF before admission and use a fresh
evidence directory. The launcher must attach the pinned adapter through its
normal base-matched selection, and authenticated readiness must confirm its
digest, rank and configured scale.

The fixed case loads one contained CPU owner with four decode and four prefill
workers, streams two thinking-off requests with four completion tokens each,
and stops the owner. The first request inherits the locked 1.0 scale and the
second explicitly selects 0.0. The case records each request's power endpoints,
both framed generation results, peak backend resources, acknowledged shutdown,
an empty Job and a released listener. Select the case only if the verified
intake, one load, both requests, cleanup and evidence retention fit the original
declared aggregate allowance. It supplies service evidence for this profile.
DR-G2 quality, DR-C1 numerical zero-scale identity and DR-C2 packaged
qualification still require their own evidence.

### Explicit PTQ1 service and PQ2 recovery

The exact-source Foundation preparation package contains the ignored
`bonsai25-ptq1-no-adapter-row4` P3 profile. Select it in a separate owner-operated
Foundation dispatch with `run_model_acceptance=true` and
`model_acceptance_profile=bonsai25-ptq1-no-adapter-row4`. The workflow fixes
both optional workload flags to `false` and uses the prebuilt driver, same-run
package, original job clocks and fresh evidence directory described above.
Stage both locked GGUFs and the pinned Prism runtime in one data directory
before admission.

The fixed workload uses three successive native sandboxed CPU owners with
four decode and four prefill row workers, DaisyRose and residual projection
disabled, and vision off. The first explicit PTQ1 owner must return the framed
context-limit response from the exact-count path, complete a short stream and
close admission after a separate stream is disconnected following its first
visible content. A fresh explicit PTQ1 owner serves the same short request
and shuts down. A final explicit PQ2 owner serves that request from the same
data directory and shuts down. Each transition requires an empty Job and a
released listener. After cleanup, the case rechecks both GGUF lengths and
whole-file digests. The positive receipt requires all three arms, per-owner
and aggregate power observations, and final verification inside the original
allowance. A failed arm can retain a post-teardown-attempt power endpoint with
cleanup still unconfirmed.

Select the case only when exact package and artifact intake, three model
loads, fixed requests, final verification, cleanup and evidence retention fit
one declared budget. It provides service and recovery evidence. P2 numerical
parity, P4 comparative benefit and P5 daily-use acceptance have separate gates.

### Historical Swift Bonsai 2 application acceptance

Replay retired Swift PQ2, PTQ1 and Orca receipts with their producing revision
and packaged validator. The
[archived validation contract and profile matrix](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/blob/6361f6d4fe16b9d948fc55c2b46127631203956d/docs/validation.md#actual-model-application-acceptance)
and [archived workflow](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/blob/6361f6d4fe16b9d948fc55c2b46127631203956d/.github/workflows/native-runtime-acceptance.yml)
provide a reference for that workflow generation. Use each receipt's revision
for its exact behavior, assets and replay limits.

### Bounded source request attribution

The pinned Prism 0.1.48 checker implements `swift_model_check --bonsai-2-5
<pq2|ptq1> request-timing` with explicit backend and row-worker selections and
optional multi-rank adapter identity. The source-session control uses FP16 KV,
production sampling and stops, thinking disabled, seed 42, disabled prefix reuse,
at most 128 rendered prompt tokens and a bounded 1–16-token output reservation.
The consumer discards text and a sampled stop can commit zero output tokens.
[Checker selection](https://github.com/symbiogenesis/prism-inference/blob/1c9a975c0dc55a42a75d53b0d0dfae408e5dae0f/examples/swift_model_check.rs)

The producer writes create-new `request-timing-started.json` and
`request-timing.json` receipts with executable and input hashes, the declared
source commit, package version, model digest, multi-rank adapter fields, settings,
original deadline, completion status and timed phase counters. It also records
returned failures. The caller authenticates the build independently and verifies
receipt identities, successful terminal status, finite timing brackets and
consistent operation/token counts. An incomplete final receipt leaves attempted
work unknown. Phase counters and no-op callback brackets describe source-session
work within this diagnostic's settings.
[Receipt producer](https://github.com/symbiogenesis/prism-inference/blob/1c9a975c0dc55a42a75d53b0d0dfae408e5dae0f/examples/swift_model_check/request_timing.rs)

Runner's `native-qualification` selects one adapter-free Bonsai 2.5 variant
explicitly and resolves its exact GGUF from the provisioned data directory. The
Foundation `prepare_daisyrose_checker` job produces the pinned checker and its
schema-4 `capture-tools.json` receipt. The owner consumes that binary, the
receipt digest from reviewed build evidence and the same Runner revision's
source-bound maintenance package. Timing admission checks the compiler, checker
and GGUF identities. The started receipt must report the fixed selection, zero
phase work and unset generation outcomes. The returned receipt binds the file
hashes, explicit absent-adapter fields and 12 ordered phase counters. With
reset-only completion, the committed output belongs to terminal ingestion.
A sampled stop commits zero output tokens.

The owner handoff and compiled controls remain qualification gates. Each
selected capture uses its original monotonic budget, a 32-second verification
and cleanup reserve, native Job ownership and power observations. Complete-answer
quality, HTTP serving and promotion have their own acceptance workloads.

Use the archive for the original one-token Swift/Orca timing contract,
including its 32-second verification and cleanup reserve. The retired publisher
comparison has its own exact retained replay.
[Archived timing workflow](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/blob/3b8e899e94e04500f7fc4c297a8689946b97c584/.github/workflows/native-ptq1-numerics.yml) ·
[Retained numerical replay](../tools/native-reference/README.md)

### Windows broker trace attribution

The native broker publishes the `SnapdragonBonsaiRunner.Broker` TraceLogging
provider. An ETW recording opts in. Its `BrokerMarker` events carry a
process-local operation number, fixed stage and edge names, and a bounded
response group index. Use the process ID and operation number together in
Windows Performance Analyzer (WPA). Marker payloads omit paths, prompts,
responses and credentials.

Predeclare a fixed benign request and the aggregate time and power observations
under the [owner-device rules](../AGENTS.md#owner-device-execution-budgets),
including WPR setup, application launch, request, teardown and trace stop. Use
the selected source-bound prebuilt broker and the matching
[WPR profile](../tools/bonsai/runner-broker.wprp). From an elevated PowerShell
session at the repository root, start the recording before launching the
broker. Stop it after the selected workload and cleanup.

```powershell
wpr.exe -start GeneralProfile -start "tools/bonsai/runner-broker.wprp!RunnerBroker"
# Run the predeclared request and stop the owned broker.
wpr.exe -stop "$env:TEMP\bonsai-broker-trace.etl" "Bonsai request attribution"
```

Omit `-start GeneralProfile` for marker-only attribution. For a narrower
system trace, use `wpr.exe -profiles` to check for the relevant built-in
profiles and combine the broker profile with selected `-start CPU`,
`-start DiskIO`, `-start FileIO`, or `-start Power` arguments. Use
`wpr.exe -pmcsources` to enumerate hardware counters before relying on any
particular PMU event. If this recording cannot finish within its allowance,
stop the selected workload and end its recording within the same clock.
`wpr.exe -cancel` discards a recording started for this workload when no raw
trace needs retention. [WPR command reference](https://learn.microsoft.com/en-us/windows-hardware/test/wpt/wpr-command-line-options)

In WPA, filter **System Activity > Generic Events** by provider. Align the
startup verification and readiness brackets and `owned-process-stop` with
CPU Usage (Precise) for thread waits, CPU Usage (Sampled) for sampled stacks,
and Hard Faults, Disk Usage and File I/O where captured. Compare process
or thread IDs and timestamps across views. For a request, `token-count` brackets
exact-count admission, `generation-exchange` starts the private exchange
and marks backend headers, and `response-payload` marks the first available
payload plus the first 128 successfully forwarded groups. A group is an
HTTP payload span. It can contain multiple SSE events or part of an event and
carries no inference-token count. Use the
[source request timing](#bounded-source-request-attribution) for internal phase
attribution. Check lost-event counts before interpreting gaps. An open
bracket or an interrupted/failed marker supplies incomplete evidence. If a
power view or event exposes an AC/battery transition, align it with the
request markers and record it. Keep missing transition visibility unknown
and retain the required aggregate and per-arm power observations. Matched
endpoints cannot establish uninterrupted stability or energy use.
[Viewing TraceLogging in WPA](https://learn.microsoft.com/en-us/windows/win32/tracelogging/tracelogging-record-and-display-tracelogging-events)

System providers can record unrelated local process and file data. Apply
[evidence retention](#evidence-retention) before copying or uploading raw
traces. Use separate, untraced arms for a matched-power performance decision.

### First-run setup and portable update regressions

The normal Foundation crate checks collect the model-free tests below. They must
remain executable without model weights or real release downloads; refactoring
must preserve their observable ordering, identities and failure boundaries.

| Contract | Regression owner |
| --- | --- |
| A fresh data folder uses compiled Bonsai pins, preserves explicit engine/model/adapter options and finishes setup before broker handoff; failure cannot start speech or inference | `chat_launch::tests::automatic_setup_` and `chat_launch::setup::tests::` in `bonsai-tools` |
| Valid files need no transfer; interrupted downloads resume; corrupt originals remain until a verified atomic replacement; unsafe paths, concurrent writers and cancellation cannot publish | `startup_download::tests::setup_repair_` in `bonsai-tools` |
| Runtime repairs use fresh staging, preserve unrelated files, check expanded storage and restore the previous directory if publication fails | Focused `provision::tests::` runtime setup and repair controls |
| Pause beats a queued model handoff; retry preserves draft/history/options without sending; first-session persistence works; unknown cleanup disables retry and updates | `window::startup_tests::`, `window::setup::tests::` and `startup::tests::` in `bonsai-chat` |
| Missing, unreadable and changed model bytes have distinct safe guidance; untrusted diagnostic text cannot select a recovery path | `client::tests::model_verification_guidance` and broker artifact marker controls |
| Update discovery retains bounded numeric/prerelease selection, conditional metadata requests, compression and server-directed backoff without stale success on HTTP errors | `app_update::` in `bonsai-tools` |
| Updates retain publication/digest/source binding, repair poisoned staging within one deadline and preserve the original on failure. Settings shows one action for the current update state. Verified background downloads show a nonmodal restart nudge without blocking typing or generation; only initiating restart opens the shared confirmation popup, and Cancel grants no installation approval. Later dismisses that release's nudge and leaves a Settings badge; deferred close installs without reopening, while confirmed immediate installation restarts. Both require current release authorization and confirmed owned teardown; unfinished downloads and unknown cleanup cannot activate a handoff. MSI remains explicit-only | `app_update::` in `bonsai-tools` and `window::updates::tests::` in `bonsai-chat` |

Select named controls or these focused filters under one predeclared local budget.
Complete crate/workspace suites and real download/update acceptance remain with
the owner-operated CI lanes. Synthetic passes cannot establish fresh-machine,
actual-model, public-network, replacement/restart or continuous-power acceptance.

### Foundation and routing

[Source checks](../.github/workflows/source-checks.yml) provide a limited
hosted Linux ARM64 portable screen for pull requests to `main` and manual dispatch: workspace
Rust formatting, portable CI/CPU-policy/broker compilation and six exact named
model-free routing, gate and request-policy regressions. A missing named case fails.
The workflow also owns Markdown standards on relevant pushes and pull requests,
and fresh dependency audits on relevant main pushes and the weekly schedule.
Changed paths select each job without a compiler; documentation-only changes skip
portable compilation. Missing or unusable ranges select every check eligible for
that event. Manual dispatch selects portable and Markdown checks on any branch,
and dependency auditing on `main`. Each check supersedes only its own pending
work, while manual checks keep independent runs. A failed selector fails every
eligible check before checkout or compilation. These read-only jobs run no complete suite,
model, benchmark or self-hosted job; they qualify neither native Windows behavior
nor actual-model/device acceptance.

External actions and their transitive dependencies use full SHA pins and exact
lockfile coverage. Same-repository `$/` references require self-hosted runner
**v2.338.0 or newer**. Before committing workflow/action/lock changes, follow the
[action-pin preflight and maintenance commands](../tools/ci/README.md#action-dependency-pins):
GitHub startup rejection prevents its own verifier from running. Pin review and
upstream verification remain distinct from offline startup/syntax checks.

[Foundation](../.github/workflows/foundation.yml) runs on `main` pushes/manual
dispatch, skipping root-Markdown/`docs/`-only pushes. Its [Rust planner](../tools/ci/README.md)
reads [impact routing](../.github/ci/impact.json), selects changed packages plus
transitive workspace consumers, and requires every selected lane/app group to
pass. Only planned skips are accepted. [Cargo workspace membership](../Cargo.toml)
defines the package inventory. [Feature overrides](../config/rust-packages.json)
record exceptions to the default checks.

| Group | Coverage |
| --- | --- |
| Broker, UI, speech, maintenance | Affected packages/consumers with independent caches |
| Native integration | Released GGUF integration, native reference/PE fixtures and admission-only checks; Rust maintenance tests own provisioning, plans, supervision and package lifecycle/tamper/path checks |
| Released runtime | Archive/install/profile/adapter/admission policy, GGUF wrappers, help switching and actual pinned Rust inference provisioning with `includeCapabilities: true` |

For example, a broker edit selects broker checks; shared Windows-boundary edits also select
broker/CLI consumers. CLI edits select CLI/app integration. Missing/unclassified diffs or changes to
workspace/lockfile/toolchain/CI inputs select full coverage. Manual dispatch selects everything.
Each workflow compares with its newest successful main-push ancestor, covering failed/cancelled
intervening changes. New automatic pushes supersede older Foundation push runs; manual dispatch
groups remain independent. Linux orchestration regressions run concurrently with the
planner and the Windows lanes. Foundation requires their success even on a plan
with no selected Windows lanes. The planner hands its same-run Linux executable
to aggregation, which avoids a second compiler install/build or Cargo metadata.

The `maintenance` lane owns affected checks for the six supporting maintenance
crates, including Windows Job tests. The `tools-package` producer builds and
publishes the source-bound CLI, numerical reference and feature-gated Rust
completion probe. Consumers verify the revision, all three digests and ARM64
identities; lifecycle fixtures retain production headless mitigations. The
independent `checked-tools` lane runs format, analyzers, documentation and full
CLI tests alongside the production build. `tools-references` runs numerical,
retained-audit, row and PE controls against the same-run package. It shares the
package dependency with native integration and release integration. The aggregate
gate requires every selected result before qualifying Foundation.
ASR and TTS use independent Rust lanes and lane-specific Cargo caches. The ASR
lane checks all features and builds the ordinary service, qualification service
and replay executable. Embedded model lockfile changes still select their CLI
consumer. Cached compiler output never replaces selected checks or fresh receipts.

Pinned C++ `--version`/`--help` use fixed-command inspection with 512 MiB,
one-process Job limits, caller lifetime, output bounds and deadlines. Inspection
permits required shell-DLL initialization; inference retains Win32k denial.
Inspection success cannot qualify legacy worker startup. Rust discovery retains
the ordinary headless policy. Package/runtime checks prove neither signing nor
actual-model/device acceptance.

Maintenance/UI regressions cover early-window preparation, preserved drafts,
bounded output, failures, descendant teardown, warm/build-variant reuse, damaged
inputs/receipts, non-build versus embedded-input changes, interrupted publication,
model-only provisioning and resumable partial downloads. Synthetic compiler trees
must leave no descendants after cancellation/timeout/early root exit before lock
reacquisition. Environment checks preserve Unicode/profile entries and reject
protected overlays. Rust checks packages and single-instance launch. These establish
correctness, not startup speed or inference performance.

Upstream-only coverage runs in Prism's
[conformance](https://github.com/symbiogenesis/prism-inference/blob/main/.github/workflows/runtime-conformance.yml)
,
[Foundation](https://github.com/symbiogenesis/prism-inference/blob/main/.github/workflows/foundation.yml),
[standards](https://github.com/symbiogenesis/prism-inference/blob/main/.github/workflows/standards.yml)
and
[compiler](https://github.com/symbiogenesis/prism-inference/blob/main/.github/workflows/rust-nightly.yml)
workflows, including source/backend catalogs, baseline/codec corpora, overlays and
focused upstream diagnostics. Runner's
[LoRA qualification contracts](swift-lora.md#fixed-acceptance-contract)
retain their native planning and scoring commands. Actual capture requires reviewed
artifacts and a suitable hosted Snapdragon target; qualification remains pending.

### Paired speech comparison

Main-only manual [TTS evaluation](../.github/workflows/tts-evaluation.yml) alternates
fresh Q8_0/Q4_K_M VoiceDesign processes over bounded thread budgets, reversing pair
order between repetitions. It separates first-request voice bootstrap from warm
Base synthesis. The Rust supervisor owns one kill-on-close process, caller lifetime,
deadlines and bounded logs, with **9 GiB admission, 16 GiB commit and 5 GiB reserve**.

Receipts retain revision, CPU, exact artifacts/executable, readiness, first audio,
real-time factor and synthetic WAV clips. Report sampled 25 ms phase private/resident
maxima, OS lifetime working-set peak, Job commit peak and minimum system available
memory separately: sampling misses brief peaks, mapped residency is outside commit,
and Design/Base talkers never coexist. Retain unsigned numeric/hex exit status,
observation before/after shutdown and last phase/sample count. Pre-shutdown exit
rejects even after complete audio; an earlier failure retains precedence.
Failed sessions cannot enter completed paired comparisons.

Schema-3 receipts record `GetSystemPowerStatus` before and after the complete
workload and each independently supervised Q8/Q4 arm, including failed arms.
Unavailable AC, battery-saver and charge observations remain explicit unknowns.
Paired counter comparisons reject unknown or mismatched AC/saver endpoints while
retaining the raw sessions. Matching endpoints establish only observed endpoint
agreement: `PowerStability` remains `unknown-between-endpoints` and
`PerformanceQualified` remains false. Charge changes remain recorded rather than
being treated as a performance measurement.

All execution, even one short profile, remains GitHub-hosted CI-only; the native
evaluator and supervisor reject local, self-hosted and unknown runner environments.
The retained `snapdragon` dispatch target fails on a hosted runner before checkout,
build or download, without queuing laptop work. The full matrix does not enforce
the complete five-minute owner-device budget across native builds, fresh model
provisioning and multiple bootstrap/warm sessions. X1-to-X2 speech migration and actual-model
speech acceptance remain pending a hosted-prepared reduced workload with one
aggregate setup/loading/comparison/cleanup allowance; repeated shorter runs cannot
partition this matrix. Host-partitioned cache checks alone do not close those gates.
`speech-evaluation` with `operation: "host-plan"` and `repetitions: 2` inspects the
local CPU thread schedule without provisioning/loading. The `evaluate` operation
owns preparation, paired requests, bounded PCM/WAV capture and retained comparisons.
Focused `speech_evaluation::tests::`/`speech_evaluation::windows::tests::` cover schedules,
context, phases, incomplete Stop, counter domains and prelaunch rejection.
`speech_evaluation::evaluate::tests::` and `speech_evaluation::http::tests::` cover
independent audio fixtures, readiness types, incomplete comparison pairs, hostile
HTTP framing and original request deadlines. Evaluation requires a prebuilt tool;
self-hosted, missing and unknown environments reject before preparation storage.
Hosted speech resource results establish no Snapdragon conclusion. Actual-model
quality needs independent measurements and qualified audio-capable agent assessment.

## Standards

Repository tooling uses Rust and PowerShell 7.6 or newer. Python is prohibited
in the application, builds, tooling, CI, diagnostics, research, validation and
qualification, including external or vendored build/generation helpers. Do not
install or invoke a Python runtime; implement required helpers in the permitted
languages. Rust owns binary/numerical work, typed policy and validation,
and native process lifetimes. PowerShell owns small environment/command adapters
and checks that must run before Rust bootstrap. Native application provisioning
and supervision stay in Rust; installed use must not require PowerShell.
Required replay receipts, pinned external source paths, inventories and license
records retain their identities as inert evidence, without authorizing execution.
The [language guard](../tools/ci/check_owned_languages.ps1)
checks executable source rather than deleting those records. Remaining migrations
are tracked under [publication and qualification prerequisites](../PLAN.md#publication-and-qualification-prerequisites).

Rust uses the [exact nightly](../rust-toolchain.toml), edition 2024, checked Release
arithmetic, warnings-as-errors and strict Clippy/rustdoc. Safe roots forbid unsafe
code; documented Win32 operations stay in boundary crates reused by maintenance.
Scoped allowances retain reasons and safety documentation. UI checks preserve
[native Rust presentation and the explicit API subset](ui-architecture.md).

`bonsai-cpu-policy` shares profile limits, memory accounting, completion flags and
source/PTQ1 selection. Qualification derives argv from validated controls and
reports their canonical identity. Prism's ARM source route requires Clang rather
than silently reusing the MSVC builder; archives, configuration and overlays stay
pinned. Compiler-object and Cargo caches are separate and cannot bypass checks.
Native codec checks run the production Rust codec against the pinned DLL in a
supervised probe, using independent base-3 bytes, frozen FP32 scale bits and
captured C++ fixtures.

The [pinned nightly](../rust-toolchain.toml) enables Polonius Alpha and the
next-generation trait solver by default. Keep the dated pin reproducible across
local builds, hosted checks and source-build receipts. Do not override these
defaults with `-Zpolonius=off` or `-Znext-solver=coherence`.
See the Rust team's
[Polonius Alpha announcement](https://blog.rust-lang.org/2026/08/04/enabling-polonius-alpha-on-nightly/)
and
[trait solver announcement](https://blog.rust-lang.org/2026/08/21/enabling-next-solver-on-nightly/)
.

[Compiler regressions](../tools/ci/tests/compiler.rs) exercise branch-sensitive
and loop-carried mutable lending, recursive return-position `impl Trait`
inference, and higher-ranked associated-type normalization under the ordinary
Cargo invocation. Foundation compiles and runs these during hosted Linux CI
bootstrap before impact selection;
the native maintenance lane also checks and runs this registered package. These
gates detect a compiler or flag change that removes the required semantics.
Mark source that relies on the new trait solver with a `Next-gen trait solver:`
comment describing the specific inference or normalization involved.
Polonius already supports branch-sensitive broker lending; caller-owned reusable
logits also work on stable. Both compiler components analyze code at compile time;
their use alone establishes no application throughput or memory improvement.

All workspace packages inherit edition, minimum Rust version and lint policy.
Keep borrowing and disjoint-field mutation ahead of temporary copies or interior
mutability used solely to satisfy the borrow checker. Retain fallible allocation,
checked sizes, bounded I/O and cancellation at untrusted data boundaries. Native
unsafe operations stay small, documented and behind safe owners. Prefer scoped
`#[expect(..., reason = "...")]` for a known diagnostic; permanent boundary
allowances still require their specific reason. Existing all-target Clippy,
rustdoc and owning tests enforce the policy across supported feature profiles.

Clippy requires correctness, suspicious-code and performance checks plus explicit
safety and ownership requirements. The [workspace lint policy](../Cargo.toml)
applies in both the [push guard](../tools/ci/README.md#local-push-guard) and
Foundation whenever they select a package for Clippy.

- `unnecessary_mut_passed` rejects exclusive borrows passed to shared parameters.
  `borrowed_box` catches APIs that require a caller to box a value just to lend
  it. `mut_mutex_lock` catches locking through an exclusive borrow where
  `Mutex::get_mut` already provides access.
- `trait_duplication_in_bounds` rejects repeated generic constraints.
  `implied_bounds_in_impls` rejects redundant supertraits such as `Clone` in
  `impl Copy + Clone`. Keep bounds that express distinct obligations, including
  the higher-ranked view constraints in the compiler regressions.

Keep `redundant_clone` allowed because it can misdiagnose Polonius lending
paths. Cache lending tests check buffer identity where a copy would be an
observable regression. Style, complexity, pedantic, nursery and Cargo groups
remain allowed by default. New required lints need a concrete defect or
boundary contract.

Settled-source hosted acceptance must use the current compiler and include owning
speech fixtures and production linking; see [PLAN.md](../PLAN.md#runtime-and-correctness).

[Compiler probes](https://github.com/symbiogenesis/prism-inference/blob/main/tools/rust-trial/README.md)
retain stable as an isolated control. Release overflow checks stay enabled and
debug assertions disabled to preserve
[subtle's release contract](https://github.com/dalek-cryptography/subtle/blob/2.6.1/src/lib.rs#L50-L53).

Shared `doc` planning uses `cargo doc --no-deps -Z unstable-options --output-format json`
for selected packages/features in Release, through `bonsai-ci rust-check` locally and in
Foundation. Missing docs, intra-doc links, markup and Rust-block lints still fail.
JSON emits no rustdoc HTML/JS, avoiding the generated `trait.Send.js` quarantine
trigger; this does not determine whether Defender's detection was false.
Existing HTML caches/machine settings are untouched. Recheck the
[unstable output option](https://doc.rust-lang.org/nightly/cargo/commands/cargo-doc.html#option-cargo-doc---output-format)
on toolchain changes. Ordinary validation builds neither browsable docs nor doctests;
complete tests retain their CI guard.

## Boundary overhead acceptance

Permission, file, process and authenticated transport boundaries share the same
overhead requirement. Review and measure both existing paths and new paths; an
isolated helper or a successful source check supplies no blanket performance
verdict. The target is at most 1% additional complete-operation time attributable
to boundary work on representative warm operations. Report cold startup and short
inputs separately, with absolute latency as well as ratios, so model loading or
long inference cannot hide an interactive regression. User time in a permission
prompt or picker is excluded from machine latency and reported separately.

| Boundary | Required independent observations |
| --- | --- |
| Microphone | Permission/start/finalize and observed revocation latency; active capture polling, bounded memory and Stop/close. |
| Picker and pasted files | Selected-file/ancestor admission, multi-file COM picker bounds (`MAX_PICKED_FILES = 8`), cold helper creation, first decoded segment or video keyframe, complete short/long audio import and isolated WIC/Media Foundation image/video context normalization, cancellation/cleanup; unrelated-file and network denial. |
| Model and speech processes | Real policy admission, Job/identity verification, cold start and reused-service requests; no duplicate empty-environment probe during ordinary launch. |
| Authenticated chat and speech transport | Header/authentication/framing work, multipart collision scanning, payload copies/allocations, fragmented reads/writes, backpressure and cancellation. |
| Artifact and credential handoff | Required full verification and retained identity lifetime, separate from per-request/stream work; changed identities must still reject. |

Run timing benchmarks only in owner-authorized CI. Use an immutable reviewed
baseline/candidate pair, identical inputs and release/compiler identities, and
separate cold/warm cases. Retain losing results and confidence/noise limits; a
ratio within measurement noise stays inconclusive. Owner-device comparisons also
require the predeclared aggregate allowance and aggregate/per-arm power endpoints;
unknown or mismatched conditions cannot qualify performance. Do not disable
containment, authentication, dynamic consent or admission in the application to
meet the target. Native negative controls and byte/sample identity remain
independent correctness gates.

The current source changes remove redundant launch probes and reduce multipart
scan work, while keeping one decoder process per import and bounded pipe frames.
These mechanisms do not yet qualify the 1% target or cold helper latency.

## Focused local checks

Keep scripts/logs/captures/native working directories in a unique system-temp
lane outside Git. Expand absolute paths, preserve inherited Windows/profile
environment variables and choose the compiler explicitly.

```powershell
$scratch = Join-Path ([IO.Path]::GetTempPath()) ('Runner-Checks-' + [guid]::NewGuid().ToString('N'))
bonsai-ci rust-check --root $PWD --package bonsai-broker --target (Join-Path $scratch 'target') --evidence (Join-Path $scratch 'evidence')
```

Choose a relevant named Rust regression, such as
`cli::tests::bounded_input_rejects_nonobjects_truncation_and_overflow`, with
`cargo test --locked --package bonsai-tools --lib NAME -- --exact` and external
target/working
directories. Local inner-loop checks omit `--release` so `[profile.dev]` and
`[profile.test]` share tuned incremental dependencies (`opt-level = 1`,
`debug = "line-tables-only"`, `opt-level = 2` / `debug = 0` deps), reserving
`--release` for production builds and CI `clippy`/`doc`/`build` phases (while
Foundation `test` defaults to `[profile.test]`, with `--release-tests` opting into
Release tests). `--full-tests` is reserved for
main-branch GitHub Actions; benchmarks
are always CI-only.

For native deadline and process-tree ownership, `bonsai-ci rust-check` accepts
one explicit package and up to sixteen exact `--test-case NAME` selections.
For cases on the same test target, repeat `--test-case` in one invocation.
Each new invocation assigns a fresh Cargo working directory and `TEMP`/`TMP`.
A second invocation can rebuild dependencies and the test binary even with the
same target cache. Omit `--toolchain` to derive the Windows ARM64 host from the
checkout's pin, or pass the full `CHANNEL-aarch64-pc-windows-msvc` name. Use
`--test-kind bin --test-target bonsai-chat` for UI tests, `--test-kind test
--test-target ownership` for process integration tests, or the default `lib`
target. Each selected invocation must report exactly one passing and no ignored
tests; a misspelled name or zero matches fails. These selectors authorize neither
complete suites nor ignored native qualification fixtures.

`window::interaction_tests::` drives egui input/accessibility with inert channels:
Enter/Shift+Enter, `+` attachment menu popup (`Audio files` disabled with
spinner/`Loading ASR…` until ASR readiness, `Text files`, and `Images and Videos`),
draft-only attachment staging/removal while Bonsai prepares without auto-sending,
vision capability gating and `Attachment preview` lightbox navigation, streaming
selection and startup drafting, with no GPU/model/audio required. Set external
absolute `BONSAI_UI_CAPTURE_DIRECTORY` and select
`window::interaction_tests::capture_chat_layouts_when_requested` for PNGs of wide,
narrow, empty and maximum-draft/minimum-window layouts. Captures do not qualify
native screen readers, actual-model streaming or audio.

For appearance/sidebar captures, set external absolute
`BONSAI_ERGONOMICS_CAPTURE_DIRECTORY` and select
`ergonomics_capture_when_requested`. Related controls use `ergonomics_sidebar_`,
`profile_`, `appearance_` and `reader_size_reflows_`; select named checks within
the local-check policy.

The [streaming/storage contract](streaming-resources.md) owns resource invariants.
Choose one named regression from the source locations below. These untimed checks
establish byte/pointer identity, ownership and bounded work; they measure neither
device latency nor process peak memory. Module prefixes locate cases, not permission
to run a complete module or reconstruct a suite locally.

| Area / source | Regression coverage |
| --- | --- |
| Input capability [`protocol controls`](../src/chat-ui/src/audio_import/isolated/protocol_tests.rs), [`attachment_import`](../src/chat-ui/src/attachment_import.rs) and process [`containment`](../src/windows-process/src/native/containment.rs) | Independent wire/PCM fixtures, multi-file COM picker bounds ([`com_dialog`](../src/chat-ui/src/com_dialog.rs)), bounded UTF-8 text and WIC/Media Foundation worker pipe controls ([`isolated`](../src/chat-ui/src/attachment_import/isolated.rs)), fragmented/interrupted reads, exact sample limits, malformed headers/errors, truncation and buffered-frame flushing; cancellation/deadlines/disconnect, one-permit backpressure, unread flooded tails, terminal surplus, direct-worker refusal and exclusive admission. Selected-file guards cover ancestor replacement and sibling writes. Offline policy, pipe byte/EOF and inheritance controls preserve headless restrictions; the typed failed-start marker distinguishes unknown cleanup. The separate ignored ownership fixture proves real offline file/network/child/handle denial, NUL stderr and Job cleanup in owner-run sandbox CI. Source tests do not qualify Win32k-denied WIC/Media Foundation initialization or measured overhead. |
| UI multimodal previews & admission ([`window::image_cache`](../src/chat-ui/src/window/image_cache.rs), [`window::interaction_tests`](../src/chat-ui/src/window/interaction_tests.rs), [`cpu-policy`](../src/cpu-policy/src/lib.rs), [`broker`](../src/broker/src/launch_policy.rs)) | `png_bytes_and_data_url_textures_decode_and_cache_failures`, `+` popup menu (`Audio files` disabled with spinner/`Loading ASR…`, `Text files`, `Images and Videos`), draft-only attachment staging while Bonsai prepares without auto-sending, lightbox frame stepping, `mmproj` lock/memory/server-flag guards (`768 MiB` reserve, `--no-mmproj`) and multimodal `16 MiB` / `24`-image JSON request bounds. Actual-model multimodal quality, latency and memory remain device/CI gates. |
| Microphone [`consent and resources`](../src/chat-ui/src/window/microphone.rs), ASR [`multipart scanning`](../src/chat-ui/src/canary.rs) | All Windows consent states and unknown values fail closed unless allowed; repeated cleanup closes each resource once and excludes stale capture generations. A scalar byte oracle checks the optimized multipart scanner at short/block/slice boundaries with malformed/truncated markers and bounded cancellation polls. These controls activate no microphone and supply no latency verdict. |
| Broker [`request_buffer`](../src/broker/src/request_buffer.rs), [`backend` storage/payload tests](../src/broker/src/backend/) and [`response` memory tests](../src/broker/src/response/memory_tests.rs) | Final-destination/spare-tail reads, bounded growth, fragments/coalesced prefixes/chunk tails, empty reads, sticky truncation/I/O failure, exact-cap overflow probes, framing, deadlines and cancellation. Eligible payloads bypass 8 KiB staging. |
| UI [`model_lifecycle`](../src/chat-ui/src/window/model_lifecycle.rs) and [`window` lifecycle regressions](../src/chat-ui/src/window/tests.rs) | Explicit model states; late readiness, completion and teardown notices cannot reopen Send in the wrong phase. Retry waits for teardown and explicit action; terminal failure stays unavailable. Stop preserves completed history, retained effort drafts and newer composer text. Recoverable rejections preserve newer drafts. These model-free checks do not qualify actual-model lifecycle behavior. |
| UI [`startup`](../src/chat-ui/src/startup.rs), [`transcript layout`](../src/chat-ui/src/window/transcript/layout.rs) and tools [`HTTPS reads`](../tools/bonsai/src/https_transfer/read_poll.rs) | Unsigned setup exits survive empty/unreadable stderr; Rust process fixtures cover output bounds and descendant cancellation. Transcript controls cover frame-shared job admission, Unicode Find and reading anchors. Fake-clock HTTPS controls preserve read/global deadlines, cancellation independent of socket shutdown and CONNECT tunnel passthrough; native loopback controls require joining before the request deadline. These do not qualify actual-model recovery, native display/selection behavior, real Schannel/proxies or clean installation. |
| UI [`bounded_json`](../src/chat-ui/src/bounded_json.rs), [`client` memory tests](../src/chat-ui/src/client/memory_tests.rs), [`recovery`](../src/chat-ui/src/recovery.rs) and [`persistence`](../src/chat-ui/src/window/persistence.rs) | Escaped-byte limits before full encoding; immutable body sharing with independent turn vectors; request bytes retained through partial write/flush and released before response reads/on failure; snapshot reservation through encryption/save; busy saves skip encoding. Exact restore counts reject extra objects before fields and preserve the live workspace. |
| [`startup_process`](../tools/bonsai/src/startup_process.rs) | UTF-8 allocation transfer, lossy-decode identity and stdout-before-stderr ordering. |
| Completion [`memory`](../tools/bonsai/src/completion/memory.rs), [`completion`](../tools/bonsai/tests/native/completion.rs) | Optional output attribution keeps first stdout observations separate from token latency, partitions current counters by observed output/exit, leaves unsampled peaks unknown and never assigns lifetime peaks to a stage. Native supervision requires a stdout cap and preserves total sample coverage. Model-phase and actual-model/device qualification remain pending. |
| Speech service [`http`](../src/speech-service/src/http.rs), [`request`](../src/speech-service/src/request.rs) and UI [`canary`](../src/chat-ui/src/canary.rs) | Borrowed multipart fields/PCM, pre-decode excess-field rejection, canonical/extensible WAV identity, boundary collisions, maximum clip, authenticated wire bytes and partial/cancelled writes. Final-storage JSON/WAV reads cover retained headers, coalesced/partial delivery, exact limits, overflow and truncation. Header tests count delimiter comparisons and cover every delimiter split at exact limits. |
| UI [`client`](../src/chat-ui/src/client.rs) and [`canary::pcm`](../src/chat-ui/src/canary/pcm.rs) | Ready prefixes arrive before remaining body/chunk framing. Gated reads check fixed-buffer reuse, odd PCM fragments, buffered cancellation, truncation and terminal validation without byte-sized socket reads. |
| [`speech` workers](../src/chat-ui/src/speech/) and [`command_queue`](../src/chat-ui/src/speech/command_queue.rs) | Stalled-worker queue/payload bounds, coalescing, overload, tail compaction, cancellation and fresh recovery. Cold workers wake on command/disconnect/Stop/shutdown; active, warm and retained-input workers continue periodic monitoring. |
| Speech [`segmentation`](../src/chat-ui/src/speech/segmentation.rs) and [`stream`](../src/chat-ui/src/speech/stream.rs) | Clause-aware hard cuts, numeric/token punctuation exclusions, Unicode character bounds, text conservation and paragraph separators across fragmented appends. Line breaks count toward clip limits and never generate whitespace-only requests. These controls do not qualify actual-model prosody. |
| [`speech::pipeline`](../src/chat-ui/src/speech/pipeline.rs) | `segment_edges_` and `segment_onset_smoothing_` cover zero endpoints, duration/middle-sample conservation, bounded tail storage, odd-byte callback invariance, exact packet endings and real-time synthetic codec supply at 24/48 kHz. Paragraph coalescing covers both stages at the exact character cap. Raw framing retains byte identity, bounded packet/spare reuse, nonblocking recycling, WASAPI `f32` conversion/route constants (`DEVINTERFACE_AUDIO_RENDER`), immediate post-render packet recycling, queue cap enforcement, ceiling frame-padding accounting and unwritten-frame recovery across `AUDCLNT_E_DEVICE_INVALIDATED`. Fake `Output` helpers and `RenderStaging` unit tests do not invoke an audio driver or qualify audible continuity. |
| Rust TTS [`engine`](../src/speech-tts/src/engine.rs), [`codec`](../src/speech-tts/src/codec.rs) and [`rust_talker`](../src/speech-tts/src/rust_talker.rs) | Model-free controls cover parallel projection/codebook consistency, cancellation between layers, streaming/offline PCM parity and bounded exact-prefix reuse/invalidation. They compile ordinary Rust and do not load a native speech library. Full pinned-model speech, resource and listening acceptance remain separate. |
| Rust TTS decoder recovery | `decoder_kv_` controls cover failed output/FFN projections, malformed biases, nonfinite output, unwind rollback and bit-exact fresh replay. Failed positions preserve prior keys, values and sequence length; this is layer-level recovery, not full-model qualification. |
| Rust ASR preparation | `rust_asr_intake_` controls independently assemble GGUF wire/catalog cases. `rust_asr_frontend_` uses mathematical FFT/mel answers. The ignored `rust_asr_intake_pinned_model_index` requires an explicit absolute `BONSAI_ASR_INTAKE_MODEL` and a predeclared device allowance/power observations. It reads the structural metadata/index. Complete-file authenticity and inference parity require separate checks. See [ASR scope](../src/speech-asr/README.md#rust-graph-and-source-controls). |
| Transcript [`cache_tests`](../src/chat-ui/src/window/transcript/cache_tests.rs), [`search` work tests](../src/chat-ui/src/window/transcript/search/performance_tests.rs) and [`shortcuts`](../src/chat-ui/src/window/transcript/search/shortcuts.rs) | Fixed highlight identities at 10,000 results; navigation, same-length replacements/queries, Find reopen/eviction and no duplicated range vectors. Appends scan/copy only new bytes/results with one continuation, query-sized scratch and folded-Unicode oracle checks; saturated prefixes skip tail work while preserving lookahead, selection and navigation. Accounting checks exact totals and a combined count/byte eviction prefix at the shared 512-message live/restore limit, without visiting completed messages on ordinary append. Keyboard/IME/Escape precedence needs no service. |
| Screening hardening (`#8`, `#14`, `#45`–`#51`) across broker, UI, speech, memory policy and tools | Broker 864-interleaving deterministic `RequestGate` schedule exploration ([scheduler simulation](../src/broker/tests/integration/scheduler_simulation.rs)) without external test crates, queue-wait closure/`poll_peek` abandonment and `json-candidate` single-pass malformed-JSON rejection; UI `50 ms` TCP connect slices, `error_ui` frame-zero-clone copy action, Markdown `Pending` prefix-layout retention without UI parsing and incremental `stream.rs` `scanned_bytes` cursor; `speech-tts` cooperative `CancelHook`, `f64`/finite/`Option<usize>` greedy sampler, hardened GGUF (`TYPE_BOOL`, UTF-8/no-NUL, unsigned power-of-two `general.alignment`) and scalar-boundary multibyte Unicode whitespace scanning; `bonsai-cpu-policy::context` itemized `BonsaiExecutionShape`/`BonsaiMemoryBreakdown` and `Rotated4FittedValues` (`16,896` B/tok); and `tools/bonsai` `calibration_metrics`, path-free `fitInputSha256` & omitted receipt paths, top-8 violation caps, single-pass `startup_diagnostics.rs` path/64-hex redaction, `<= 256`-byte scalar-free `cli::bounded_json_error` and `evidence_archive.rs` identity path rejection. Compiled `source-checks`, `foundation` and X1/X2 device gates remain pending. |

For promotion tooling, the Rust `release_lock` integration test (also in
Foundation's maintenance crate checks) uses synthetic bundles without a model. Candidate generation
cannot promote a pin; follow the
[lock-update review](development-guide.md#prepare-a-runtime-lock-update).

### Candidate reference-guided controls

The [ggml execution references](research-register.md#ggml-10-execution-and-regression-references)
also inform the existing CPU/Hexagon paths. Select Prism's `few_token_` controls
for shared decoding and odd tiles, `fusion_verification_` for actual path execution
and fallback, and `projection_precision_` for capability rejection and pinned
operand rounding. The exact native controls are
`windows::compute_native::projection_native::tests::resident_native_q2_scopes_queue_buffer_flush_after_initial_dirty_submission`
and
`windows::compute_native::projection_native::tests::resident_native_q2_multi_arena_populates_secondary_buffer_and_batches_across_arenas`
in `bonsai-hexagon-native --lib`; they cover unused arenas and imported-arena
sealing. Runner's exact
`engine::packed::tests::packed_half_precision_preserves_f32_operands_and_accumulation`
uses literal F32 range, sub-half-minimum, long-sum and cancellation answers through
the production speech projection, including four-row groups and scalar tails.
Run only selected named controls under one allowance. These checks establish no
GPU execution, signed cache coherency, whole-model parity or throughput verdict.

The [native application references](research-register.md#native-application-and-writing-references)
and [reliability references](research-register.md#reliability-and-distribution-references)
suggest additional controls; they are not installed test dependencies or completed
acceptance. [PLAN.md](../PLAN.md) owns outstanding work. Pin and review each source
before adapting a control, and use the existing focused-check, device-budget and
evidence-retention rules.

The [preview accessibility fixture](../src/chat-ui/tests/preview_accessibility.rs)
uses the existing Windows bindings and starts Cargo's matching `bonsai-chat --preview`
in a Job. It locates the window and its controls by process ID, control type and
accessible name. It checks the Message editor's Text pattern, invokes enabled
Settings buttons, observes focus inside Settings on Response, and checks that focus
returns to the same editor. Prepare `cargo test --locked --target aarch64-pc-windows-msvc
-p bonsai-chat --test preview_accessibility --no-run` in the build lane. Keep the
prepared test binary and preview at their build paths. For an authorized interactive
desktop trial, run the test binary under the native deadline supervisor with
`--ignored --exact settings_focus_round_trip_in_owned_preview`. Its 30-second
internal allowance includes preview teardown. The owner trial's original aggregate
deadline and power observations also apply.

The [composer widget controls](../src/chat-ui/src/window/composer_unicode_tests.rs)
exercise Japanese IME commit, Hebrew selection replacement and backward selection
deletion across a decomposed accent and joined emoji. Undo restores the exact
UTF-8 text and logical selection direction, and redo checks the resulting caret.
Use the named `composer_unicode_backward_selection_deletes_whole_clusters_and_restores_direction`
case under `window::composer_unicode_tests` for deletion. Actual Narrator, keyboard,
system IME, bidirectional display, high contrast and scaling remain desktop checks.

Shuttle can inform narrowly scoped cancellation, ownership and shutdown schedule
exploration with reproducible failing schedules. Supplement the existing broker
scheduler model and late-event controls rather than replacing their independent
oracles. Controlled Rust scheduling establishes no native Job, process teardown,
driver or actual-model verdict; passing sampled schedules is not an exhaustive
concurrency proof.

Codex's retained no-reparse directory handles provide an independent source review
for existing artifact/staging ancestor guards. Adapt rename, sharing and reparse
mutation attempts with outside-containment negative controls and observable final
file/handle state. An invalid attack control or unknown cleanup cannot count as a
denial pass, and source similarity alone establishes no Windows isolation result.

## Acceptance limits

| Boundary | What focused/native evidence establishes |
| --- | --- |
| TTS bootstrap | `tests::voice_bootstrap_keeps_one_waveform_through_model_switch_and_releases_on_every_exit` checks Rust waveform identity/limits through Design teardown/Base extraction; failure releases once and retains at most one model. |
| Rust speech threads | `tests::cpu_threads_reserve_ui_capacity_and_bound_explicit_overrides` checks the serving thread policy: reserve two logical CPUs, use at least one, and accept explicit 1–256 overrides. See [CPU execution](../src/speech-tts/README.md#cpu-execution). |
| Rust speech sampler/tokenizer | `philox::tests::`, `native::philox_tests::rust_philox_scalar_matches_captured_bits`, `native::sampling_tests::` and `native::tokenizer_tests::` check independent answers and captured observations with bound fixture/input identities. Philox replay covers 4,411 observations. These Rust checks start no C++ compiler or native reference process and do not qualify complete-model codes/audio, resources or listening quality. See [sampler](../src/speech-tts/README.md#rust-sampler-port), [tokenizer](../src/speech-tts/README.md#rust-speech-tokenizer) and [retirement](cpp-retirement.md) contracts. |
| ISA discovery | `native::isa::tests::native_isa_queries_neon_dotprod_and_neon_i8mm_independently`: exact Windows feature IDs through an injected query, without executing optional kernels. |
| X2 conditions | `cpu_evaluation::conditions::tests::condition_comparison_rejects_known_drift_and_unknowns_without_treating_charge_as_energy`; `condition_comparison_binds_exact_native_host_even_when_core_counts_match`; `host_cpu::tests::host_identity_retains_native_cpu_kernel_and_feature_facts_separately`: reject topology/power/registry/kernel/feature drift, malformed/missing identities, legacy receipts and cross-sample changes; separate identity from live availability. |
| OpenCL inventory | `opencl_inventory_rejects_unbounded_or_malformed_native_properties` (process crate), `opencl_inventory_rejects_overrides_and_unqualified_claim_changes` (tools): property/count bounds without a driver. `host-opencl` only queries bounded information; no executable GPU workload or inference verdict. See [feasibility](adreno.md#opencl-access-and-source-audit). |
| Native containment | Main-only [sandbox qualification](../.github/workflows/sandbox-qualification.yml) runs explicitly ignored PSEC fixtures on hosted ARM64/selected owner hardware, retaining revision/SDK/OS and synthetic logs. Checks file/temp authority, external-network denial, broader host-loopback scope, process limits, artifact/key validation and abrupt-owner cleanup. Foundation excludes these cases; no model/benchmark runs. |

The X2 screen records CPU/power before/after each sample outside process wall
time and rejects changed/unknown observations within or between paired boundaries,
even if the batch returns to its initial mode. There is no inside-sample monitoring
or energy verdict. Inspection success does not qualify worker startup or executing-thread
attribution.

Synthetic checks establish the tested policy/parser/storage/process properties;
native checks establish only the tested Windows behavior. Neither establishes
actual-model/daily acceptance, broker-only/same-user bypass prevention, quality,
throughput, sustained comfort, physical audio-driver behavior or speech/chat overlap.
In particular, untimed storage checks do not qualify the 15.5 GiB admission/11.5 GiB
Job budget. Source checks do not qualify a provisioned binary; release acceptance
requires independently reviewed artifacts and promotion evidence.

### Reusing qualification controls

Reuse existing control implementations and exact applicable fixtures when extending
prefix reuse, tiled prefill, speculative verification and accelerator recovery.
Declare which path each observation exercises; shared tooling does not transfer a
passing verdict between paths, releases, adapters or devices.

| Shared mechanism | Reuse boundary |
| --- | --- |
| [Latest-prefix controls](native-rust-engine.md#latest-prefix-reuse) and fresh-recompute comparisons | Compare complete logits, KV, recurrent/convolution state and sampler progression. Add each path's edited-history, provisional-failure, cancellation and restore cases; prefix agreement alone does not qualify tiled or speculative execution. |
| [Native acceptance budget](../tools/bonsai/src/native_acceptance_budget.rs) | Preserve one original deadline, residual setup charge and cleanup reserves. Reusing the calculator never starts another allowance or removes an independent owner. |
| [Power conditions](../src/cpu-policy/src/power.rs) | Retain aggregate and per-arm endpoints and explicit unknowns. Matching endpoints do not prove continuous stability or energy benefit. |
| [Typed receipt guard](../tools/ci/src/native_acceptance_guard.rs) and [selected regression action](../.github/actions/native-regressions/action.yml) | Execute each selected control and bind fresh results to exact source/compiler/package identities. Compilation caches supply no prior check verdict. |
| [Evidence archive](../tools/bonsai/README.md#evidence-archive) and selected receipt staging | Preserve required replay bytes before temporary cleanup, then seal and retrieve the reviewed selection. Local staging is separate from durable storage deployment and independent review. |

Keep path-specific numerical, adapter, ownership, resource, quality and benefit
assertions alongside these shared controls. Reuse retained complete answers for
rubric preparation and eligible independent review before scheduling new captures;
historical answers retain their original identities and cannot qualify new source.

### Mechanical and agent-decidable gates

Technical qualification derives a verdict from evidence under the owning
contract's thresholds and scope using mechanical checks and qualified
independent agent assessments.
Owner CI operation, push/publication authorization, credentials, private-data
disclosure and explicit preference choices remain separate authorization
boundaries under [AGENTS.md](../AGENTS.md); qualification never grants them.

1. Freeze the expected inventory, inputs, oracle, thresholds, review rubric,
   measurement boundary, comparison arms and allowed skips independently of the
   candidate before capture or inspection. Prefer existing assertions, exact
   hashes, typed receipts, independent references, deterministic content/format
   checks and measured limits. A reviewer cannot waive a failed mandatory check.
2. Use independent agents only for the residual semantic, visual or auditory
   criteria. Give them complete exact evidence, context and fixed anchored
   criteria in isolated review contexts, excluding the candidate author and
   hiding candidate identity, performance, prior results, expected winner and
   blind key. Treat captured output as data, not reviewer instructions. For
   a comparison, obtain two independent assessments with opposite arm order;
   for a single answer, obtain two independent assessments of the same rubric.
   Bind each criterion score or defect to a passage, observable feature or
   timestamp and include an explicit abstention for insufficient evidence.
   Freeze assessments and their digests before unblinding. Require agreement
   on the applicable threshold verdict and material defects. Evaluate absolute
   and paired thresholds independently for each assessment and report the
   least favorable margin; both must pass. Record gate-changing disagreement
   as unresolved, never a pass or a dropped denominator. Do not reroll judges
   to obtain a favorable decision. Order reversal reduces
   but cannot eliminate judge bias (see [MT-Bench judge evaluation](https://arxiv.org/abs/2306.05685)
   and [position bias study](https://arxiv.org/abs/2406.07791)).
3. Qualify each decision method on predeclared independent known passes, failures
   and borderline/counterexample fixtures (including available previously
   independently reviewed evidence, missing or mutated inputs, reversed order
   and misleading fluent outputs). Compare verdicts with the applicable oracle
   and retain the disagreement/abstention rates. Resolve material mismatches
   before relying on the method; a pass on known bad evidence blocks
   qualification. The candidate and its reviewer must not select their own
   easier rubric, calibration set, or alternate reviewer after seeing scores.
4. Bind the policy/rubric and all reviewed content digests, assessment identity,
   method (mechanical or independent agent), agent model/version/configuration
   where available, review order, structured criterion results and supporting
   observations, independent verdict and limitations. Independently pin
   review evidence and unblinding inputs. Native scorers must validate exact
   scope, evidence identity, required review inventory, thresholds and distinct
   provenance; fail closed on missing, stale, ambiguous or contradictory
   records. Require the exact applicable versioned admission policy and
   qualify its decision method before accepting mechanical or rubric verdicts.
   Replay archived receipts with their producing revision and original meaning;
   never relabel or use them to establish a new gate verdict.
5. For desktop acceptance, drive fixed keyboard, IME, Narrator and interaction
   cases against the shipped entry point; assert UI Automation properties/events,
   focus, expected text/caret/selection, bounds, clipping, reflow, contrast and
   task completion. Qualified independent agents compare process-bound captures
   and recorded assistive output against expected outcomes for residual visual
   or auditory checks. See [Windows accessibility testing](https://learn.microsoft.com/en-us/windows/apps/design/accessibility/accessibility-testing).
   For speech, use frozen independent transcript references, WER/CER,
   known pronunciation targets, PCM/sample integrity, silence/clipping/glitches,
   loudness and playback timing/underrun checks. Require actual audio and
   qualified independent audio-capable agent assessments for residual timbre,
   prosody, intelligibility and audible continuity; ASR or waveform metrics
   alone do not prove these properties. Keep real-device playback separate from
   file capture. If an observation or modality is unavailable, retain its gate as
   pending rather than turning a proxy measurement into an acceptance claim. The
   [prosody/intelligibility evaluation study](https://arxiv.org/abs/2509.20485)
   describes limitations of WER and pitch metrics; it does not add a new
   runtime dependency or establish an accepted audio judge.
6. Qualify comfort and responsiveness using measured limits against a
   qualified matching baseline and fixed absolute limits where applicable:
   input-to-frame and Stop/Retry latency, frame stalls during generation/speech,
   memory headroom/paging, thermal throttling and available temperature/fan
   telemetry, idle recovery and energy only with valid counters. Predeclare
   statistic, sampling cadence, workload/duration and acceptable regression or
   absolute cap before measuring. Prefer existing project limits; for a new
   gate, derive and freeze limits from qualified baseline observations and
   applicable device constraints independently of candidate results. Require
   eligible matched power and complete observations for the claimed scope;
   missing sensors or short trials leave unsupported sustained/thermal claims
   pending, not implicitly passing. A capacity-only win establishes neither
   responsiveness nor an energy/performance benefit. Owner observations may
   diagnose a defect or express a preference, but do not replace these limits.

Retain the minimal evidence and decisions needed by the original consumer and
independent replay; do not create a new unbounded review workload or external
service dependency. All captures/reviews remain subject to the original trial
allowance, data privacy, and CI/architecture boundaries. No change to the
decision method establishes a passing device, quality or promotion verdict.

### R3 restore and cache-hit controls

The [Prism release lock](../config/prism-inference.lock.json) binds the source
of the fixtures below. In the owning compiled lane, select
`-p prism-inference --lib` for split-and-resume and folded suffix,
`-p prism-inference --test swift` for reasoning edits and tool history,
`-p prism-inference --test graph` for tiled prefill and sampled suffix, and
`-p bonsai-hexagon-native --lib` for the fake guarded queue. Verify each named
test ran. Record the compiled verdict, complete-model comparison and any
required resource evidence for each selected path. Keep adapter identity and
scale with the fixture or request and use the same numerical boundary on the
fresh control.

| Path | Independent control |
| --- | --- |
| CPU sparse split-and-resume | Prism's `split_prefill_checkpoint_restores_complete_hybrid_state_after_cancelled_reuse` exercises a scalar F16 hybrid graph with three recurrent layers and one attention layer. It switches branches at a real state-only checkpoint, aborts during output, checks the previous committed token history and complete state, then compares retry logits and every KV, GDN and convolution component with a fresh sequential run. |
| Reasoning edits | Prism's `swift_reasoning_history_reuse_depends_on_rendered_token_ids` uses the verified Swift template and a synthetic tokenizer fixture. A whitespace-only edit that trims to identical input produces identical IDs. A content change in reasoning diverges at the changed token while visible reply text stays fixed. In full-model qualification, require the selected reuse position to lie within the common rendered token prefix, then compare full state and continuation logits with fresh recomputation. |
| Tool history | The native Swift request accepts user/system/assistant text and assistant reasoning. `swift_native_chat_rejects_structured_tool_history_before_rendering` covers both tool-call fields and tool-role history at native admission. If serving later accepts structured history, add equivalent and divergent tool histories to the rendered-token and full-state comparisons. |
| CPU tiled prefill | Prism's `tiled_prefill_runtime_failure_restores_all_layer_state_before_replay` rejects an injected token-delivery failure after a page-crossing prompt, verifies empty restored state and compares retry state and tokens with sequential generation. Keep exact sequential GDN and tolerance-bounded `wy-f32` controls in their own scopes. `tiled_prefill_adapter_scale_reset_preserves_execution_identity_and_provenance` checks scale invalidation and rejects stale checkpoints. Retain selected-cache scratch, worker and cancellation observations on the production request. |
| Sampled suffix | Prism's `sampled_suffix_matches_target_draws_full_state_and_reused_continuation` compares against ordinary target generation. `sampled_suffix_delivery_failure_restores_graph_prefix_and_sampler_draws` checks token history, KV/GDN/convolution state and the next draw after delivery refusal on F16, K4/V4 and K4/V3 fixtures. Exercise the selected profile including its adapter and measure the complete-cycle resource cost. |
| Folded suffix | Prism's `folded_speculation_preserves_exact_draws_logits_state_and_bridges_cursor` compares scripted draws, logits, tokens and state with ordinary generation across rejection positions and full acceptance. It checks the cursor and pending-replay boundary. Compare the model's state and continuation with eager replay, and observe flush on Stop, deadline and failure. |
| Paired restore | The active suffix verifier uses a target checkpoint and token proposals. A paired target/draft implementation must inject draft restore failure after a successful target restore, preserve previous target/draft checkpoint bytes and committed state, and block publication of the partial result. |
| Adreno and Hexagon | Prism's fake guarded Hexagon queue in `actual_session_reuses_only_correlated_results_and_never_retries_failure` now delays completion before both a valid and a stale reply. It checks that valid completion permits consumption and that failed correlation revokes output and prevents another submission. For each device route, delay the final transfer and cancel or fail before completion. Require checkpoint publication to stop and retain revoked buffers until terminal completion or verified worker exit. Device and signed-route controls have independent acceptance. |

Attribute copy traffic per reuse, fresh start and session switch before
removing copies. In the current CPU source, a position-zero checkpoint keeps
metadata and owns no graph-layer payload. An occupied checkpoint shares sealed
KV pages and copies the KV tail and all recurrent convolution and matrix
elements. Runtime copies token/media metadata and shares populated logits.
An already-empty consistent graph reset skips recurrent zeroing. An occupied
reset clears KV and zeros live recurrent storage. Faulted admission returns
before a new request snapshot. Record any restore/copy, zero-fill, metadata
and backing-allocation bytes independently, including when a switch uses reset,
adapter invalidation or saved-prefix restore. The split capture timing phases
identify where to attribute this work without interpreting allocation charges
as copied bytes. [Upstream cache restore](https://github.com/ggml-org/llama.cpp/pull/32828),
[upstream transfer completion](https://github.com/sgl-project/sglang/pull/44220),
[upstream reasoning history](https://github.com/alesha-pro/llm.asm/issues/12),
[upstream empty and closed state copies](https://github.com/google-ai-edge/LiteRT-LM/issues/4406).

## Evidence retention

Keep only evidence supporting a current claim, actionable failure or required
independent replay. Routine edits and focused checks normally need commands,
results and limits in the commit/delivery message, not a dated evidence bundle.

For durable evidence, prefer one summary of workload, source/input/tool identities,
checks, outcomes, limits and pending gates. Owner-device trials also need predeclared
work/estimate/allowance, elapsed time, closed-clock status, aggregate/per-arm power
and cleanup. Preserve losing/no-go results and unknowns. Avoid duplicate summary,
delivery and status files unless a consumer requires a particular receipt format.

Capture output outside the repository and review an explicit selection before committing,
uploading or archiving. Omit blank logs, empty placeholder receipts, successful
build chatter, duplicate payloads/manifests, copied source and temporary validation
drivers. Record meaningful empty output, exit status, missing observations and
skips in the summary; a missing file never means success. Keep otherwise omitted
bytes only for a named gate, replay consumer or actionable diagnosis, stating why.
Use the smallest useful failure excerpt; retain full logs only when review needs
the context. Do not inventory omitted clutter. Purposeful empty fixtures and
schema-required files are valid. Selection must preserve collector intermediates
and receipt formats; missing/empty required terminal receipts mean incomplete evidence.

Device acceptance, sandbox, LoRA, PTQ1, X2 CPU and TTS workflows request 90-day
artifact retention. This extends the review window; Actions artifacts remain
temporary, and repository or organization policy can shorten their availability.
Before using a capture for promotion or a published claim, preserve its minimal
reviewed credential-free evidence selection in durable owner-managed storage.
Keep required raw receipts and replay inputs byte-for-byte, with their SHA-256
digests, repository revision, run URL/attempt, artifact
identity, device/build identities and independent reviews, including losing/no-go
results. A summary cannot replace raw data required to independently verify the
claim. Verify the archived bytes against the recorded digests before review.
Do not expand upload selections to include credentials, private conversations,
model weights or adapters. Run URLs and expired artifacts alone cannot reproduce
evidence; unavailable evidence leaves the associated gate pending.

The native `evidence-archive select` operation derives file sizes and digests
from an explicit reviewed consumer path inventory. Seal independently checks
the selected bytes and retains their lengths, SHA-256s and identities.
Verification and restore use a separately retained manifest digest.
The command rejects missing, changed, extra,
redirected or local-path-bearing entries (such as drive-letter paths, UNC paths
with either slash spelling, `file://`, `/users/` or `/home/` strings in identities),
omits raw `"directory"` paths from
receipts, redacts local paths in command errors, uses bounded JSON parse diagnostics
(`cli::bounded_json_error`), and never overwrites archives. Durable owner-managed
storage and capture before expiry remain separate requirements. Integrity establishes
neither execution, provenance, independent review nor promotion.
[Evidence archive](../tools/bonsai/README.md#evidence-archive)

Before trimming evidence, check links, replay consumers and integrity manifests.
Preserve required claim/replay bytes in durable storage. Reconstructible scratch
and source reviews may remain in Git history with exact revisions and replay limits.
Never silently edit sealed archives, historical results or closed trials; revised
archives need a new selection and integrity record.

### Historical scorer replay

The original Swift/Orca and registry CPU capture paths are retired. Their
documented offline consumers still need their producing revision, the exact
retained evaluator and its digest, and the original input files.

| Retained consumer | Inputs and invocation |
| --- | --- |
| Swift/Orca paired qualification | The `qualification` operation `file-score` reads the captured evidence and independent review for `standard-scale-one` or `app-scale-1.3`. Preserve the exact profile and its contract digest. [Paired qualification](swift-lora.md#standard-profile-qualification) |
| Original Swift PTQ1 prefix screen | The `qualification` operation `screen-file-score` reads the captured screen evidence with `reviewPath: null`. Preserve the fixed fourteen-process schedule and original resource/power observations. [Decision screen](swift-memory.md#bounded-decision-screen-interface) |
| Original Swift runtime promotion | The `runtime-promotion` operation `file-score` reads the original evidence manifest with the recorded Runner revision, row-worker count, representation and applicable service harness revision. [Promotion scoring](native-rust-engine.md#default-runtime-promotion) |
| Registry CPU comparison | The `cpu-evaluation` operation `bundle-evaluate` reads the preparation and owner packets. Retain the bound evaluator and exact files from their inventories so the original hashes and ABBA samples can be verified. [Registry replay](../tools/cpu-bundle/README.md#historical-registry-bundle-replay) |

Before removing current-checkout scorers, use the retained evaluator to replay a
complete real packet from durable storage without the original runner. Confirm
rejection of changed inputs. Preserve current-source X1/X2 preparation, capture
and independent replay under the [CPU comparison contract](cpu-kernels.md#current-source-comparison-admission).

The offline paired and prefix `qualification` file scorers report the length and
SHA-256 of the exact input bytes before decoding, including any original BOM.
Duplicate JSON fields reject in both evidence and review files.
When independent capture or review digests exist, supply `evidenceSha256` and,
for paired review, `reviewSha256` to reject altered files before scoring. The
retained evaluator still follows its own recorded invocation and contract.
For byte-binding regression acceptance include BOM-bearing input, duplicate
fields, independent evidence/review/manifest pins, positional promotion
provenance and rejection of BOM-only completed-gate reports.

1. Select the complete input packet and independent reviews for one consumer.
   Use the original invocation and producing revision to identify all required
   bytes, including original file inventories and losing receipts. Preserve any
   required native evaluator executable as a separately retained build artifact
   with its length and SHA-256. The evidence archive excludes executable payloads.
2. Record the evaluator artifact identity with the archive's capture and review
   identities. Retain the archive's manifest digest separately. On the replay
   machine, restore into a new local directory using that digest and verify the
   retrieved evaluator against its independent build record before running it.
   Place the verified evaluator at the recorded relative path when a packet
   needs it there. Preserve the archived copy and original packet bytes.
3. Run the consumer's recorded operation with the restored inputs and compare
   the verdict and input identities with the original. Use a separate disposable
   working copy for the changed-input control. Check the original consumer's
   rejection behavior and retain the exact evaluator identity, checked input
   identities, replay and rejection verdicts, and any missing observations.

The [packaged CLI rehearsal](../tools/bonsai/README.md#evidence-archive) exercises
these file paths with a synthetic rejected promotion packet and a changed report.
The real-packet rehearsal requires the original evidence and its retained evaluator.

## Promotion criteria

Native Bonsai 2.5 is the owner-directed development default. A1, B25-1 and
P2–P5 in [PLAN.md](../PLAN.md) own daily-use, recovery and PTQ1 acceptance.
Promotion and removal of the qualification disclaimer require complete reviewed
evidence for the selected profile.

Shared CPU source promotion follows the
[cross-generation applicability rule](cpu-kernels.md#cross-generation-cpu-promotion):
matched CPU-only whole-request benefit on X2 may authorize reviewed common CPU
paths on X1 without a separate X1 benchmark. All applicable source correctness,
state, fallback and resource gates remain required. This does not qualify a full
X1 device profile, authorize mixed-family evaluator packets or establish X1
performance, energy or sustained-use results. Family-sensitive tuned defaults
retain matching-family evidence.

Every promoted runtime/profile must:

- Pass its correctness, security, full-state recovery, creative-quality and
  resource gates, including independent LoRA decode-TPS and quality requirements.
- Keep memory bounded without sustained paging, and meet predeclared,
  measured responsiveness and sustained-use thermal/resource limits under the
  [mechanical and agent-decidable gates](#mechanical-and-agent-decidable-gates).
  Report missing observations separately; unsupported sustained-use claims
  remain pending.
- Show paired target-device CI benefit: initially **10% lower end-to-end latency**,
  or documented capacity/energy benefit within accepted latency/quality limits.
  Predeclare tolerances and retain losing/no-go results.
- Reproduce on settled `main` with immutable artifact, build and device identities,
  run/capture references, limitations and a rollback profile.

Full suites and benchmarks run only in their owning main-only CI workflows.
Local builds, analyzers and focused correctness checks remain allowed. Passing
an experiment or synthetic check does not waive any independent promotion gate.
