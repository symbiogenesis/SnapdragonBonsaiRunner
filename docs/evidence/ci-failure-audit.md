# CI failure audit

## Most recent 100 failed runs, November 21–30, 2026

The sample is the latest 100 Runner runs returned by `gh run list --status
failure --limit 100`, ordered by creation time. It spans November 21 at
12:07 a.m. through November 30 at 9:35 p.m. Central time. It contains 68
Foundation, 17 Source checks, 14 Hexagon and one Windows Release run.
There were 98 pushes, one scheduled run and one manual release dispatch.
All 100 selected runs were on `main` and at attempt 1 in the snapshot.
The query selects runs whose current conclusion is failure.

The audit covered all 188 failed jobs and four named diagnostic artifacts.
Each of the 68 Foundation aggregate failures follows an upstream failure.
A run can have multiple independent causes. The source comparison is against
local `48e1cdec` and published `543ad787`. A source correction, a later
passing step and an exact-source qualification each establish different facts.

**The Clippy relaxation alone would have prevented zero of these 100 red
runs.** Forty-five Foundation runs encountered Linux Rust compiler errors or
denied compiler warnings. Twelve Foundation runs had broken Rustdoc links.
Thirteen Source checks runs had structural Markdown defects. The current
Clippy policy keeps correctness, suspicious-code, performance and explicit
safety checks required and permits preference groups. Keep Rustc, Rustdoc
and structural Markdown verdicts.

### Foundation

| Cause and affected runs | Current correction and remaining prevention |
| --- | --- |
| Linux orchestration compiled Windows-only imports for LoRA provisioning (19), DR-G2 capture fields, functions and imports (7, including an intermediate partial repair), or a broken portable LoRA artifact verifier (8). | `60d1dc58` scopes the provisioning imports, `1a1ae4a8` and `f024879e` align DR-G2 cfg boundaries, and `b51d6169` restores the portable streaming verifier and removes the unreachable code and type inference error. The existing Linux push selection omits `bonsai-tools` and runs only when the Linux target is installed. Derive the early check from the hosted planner's actual package, lib/test and feature contexts, including the CPU-bundle fixture's tools and artifacts dependencies. Require the hosted planner verdict for the exact candidate if local coverage is unavailable. |
| Linux compiler rejected the Windows system-tool selector (3), Windows-only use of the model argument (4), Windows capture and formatter helpers (1), or updater mutation and unused identity fields (3). A separate Linux cleanup fixture asserted Windows locked-file behavior (1). | `12b05228`, `c51c3bca`, `f2b3e598`, `397a295e` and `bd045e0d` align cfg with consumers while keeping serialized compatibility. Compile library and test targets in the Linux consumer contexts before promotion and exercise both platform branches with the relevant fixtures. |
| CI orchestration asserted missing timing fields when its fixture omitted ordinary timing mode `off` (6). | `06d386e0` supplies the mode. Exercise the actual action argument and environment handoff in both ordinary and timing-enabled cases. Keep the pinned environment in cache identity and assert the selected work ran. Later hosted `changes` passed. [Foundation run](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46569593106) |
| Rustdoc resolved test-only SVG helper links in production docs (11) and a public type linked to private `split_row_major_bands` (1). | `77c3a4e8` and `78bf318c` repair the links. Add package-scoped Rustdoc on affected crates in the owning target and feature context, including private/test cfg differences. A Rustdoc verdict requires running Rustdoc separately from push Clippy. |
| UI test executable exited with `0xc0000005` (8). The ASR cooperative-cancellation test separately failed once. | Later UI and ASR jobs passed. The representative UI artifact has completed-test lines and the access violation, with no fault stack or uniquely attributable in-flight test. The ASR artifact names `load_mapped_blocks_obeys_cooperative_cancellation` and omits the assertion. Collect per-test start and completion records plus a bounded Windows crash dump with matching executable and symbols on a crash. Keep the ASR assertion and stderr, and use a deterministic cancellation checkpoint around the actual mapped read. A targeted reproducer and a matching regression are needed for causal closure. [UI failure](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46250010837) · [ASR failure](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46230811143) |
| Maintenance recovery fixtures invoked multiple Git paths as one executable (2), leaving seeded receipts or missing the archive call. One of those runs independently exhausted mutable Windows Job process-list retries during Swift provisioning. | Both Maintenance artifacts contain the concatenated paths. `75ac919e` selects one native `git.exe`. Preserve the initial exception in recovery fixtures and test with two Git executables on PATH. `b00a2b1a` fixes the retry condition during process exit. Keep the racing-exit regression and positive termination proof. The old provisioning lane subsequently passed before `c5bbc375` retired it. [Both failures](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/45758804224) · [Later provisioning pass](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46073707146) |
| One run had independent UI extra-effort, transcript-recovery and diagnostic assertions plus a worker-default fixture failure. A separate native integration run rejected synthetic GGUF padding. | `7123b917`, `b72be314`, `e5a9e008` and `fbca8c0d` address the UI and fixture cases. `039b07f0` corrects fixture padding and alignment. Keep the behavioral assertions and build representative fixtures with the current schema and configuration defaults. Later owning UI and native integration jobs passed. |
| The newest Foundation run had four independent failures (1 run). Windows formatter capture hit sharing error 32. An absent optional residual-projection parent masked the intended runtime reason. Hosted Rust flags prevented source-build receipt reuse. The release adapter selected removed Cargo test target `release_process`. | Local `713ae9bb` uses shared capture reads and waits for teardown. `82d5efac` admits absent storage while checking existing ancestors. `cc9019c6` binds effective normalized flags. `c2b68b15` selects the native test harness. Require the owning hosted cases at the exact integrated revision. Cover release flags in cold, warm and receipt-recovery fixtures. Check the release adapter's Cargo target early and assert that the named test actually ran. [Latest Foundation failure](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46569593106) |

### Windows Rust cache and Hexagon

- **Windows Rust toolchain restoration affected five runs** across Foundation
  and Hexagon. The archive was rooted on the checkout drive while the actual
  rustup home was on the system drive. The cache reported a hit, rustup install
  skipped and verification found no pinned nightly. Published `543ad787` moves
  hosted rustup to runner temp, checks volume compatibility, versions the cache
  key and installs the exact pin when a reported hit lacks the compiler. The
  next Foundation and Hexagon runs reached real checks. Qualify cold install,
  exact restore, false hit and partial restore separately under C1. The current
  fall-back checks compiler presence. Host, sysroot and required-component
  verification can still fail afterward. A controlled invalid-restore case
  should test repair and full re-verification before changing that policy.
  [Failure](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46567847723) · [Later Hexagon jobs](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46569593037)
- **Eleven Hexagon runs failed on stale ledger inputs.** Ten passed traffic
  checking and stopped at the operation-budget ledger after `2862e23c` renamed
  helpers in `native_rpc/projection.rs`. The newest stopped earlier at traffic
  after `ba8489fc` changed `packed_projection.rs`. One of the ten also had the
  Rust restore failure. Local `515c6253` refreshes traffic, budget and dependent
  resident ledger hashes and records a passing six-command local replay. Put
  the existing three derivations in dependency order in a required, model-
  and device-free candidate check. Select it on each ledger and every
  dependency, including the operation-budget and original-operation fixture
  paths currently missing from the Hexagon push trigger. Report the first
  differing field and digest. Regenerate explicitly and review the changes
  with the source edit. The newest failed layout lane did not reach the new
  standalone SDK reader format and Clippy step. [Oldest ledger failure](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46297909528) · [Newest](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46569593037)

### Source checks and publication

- **Thirteen Markdown runs** rejected genuine document defects. Ten found
  both a missing table header/delimiter (`MD075`) and a stale DaisyRose PLAN
  anchor (`MD051`). Three found a stale Swift memory link to the renamed
  default-model section. `ff1e6e27` and `1a1ae4a8` repair the source. The
  current push guard checks changed Markdown files for present relative
  targets and closed fences. Use pinned full-tree rumdl for the exact
  candidate on Markdown or policy changes, since inbound fragments can break
  in unchanged files. Keep those structural rules. Later hosted Markdown
  passed. [Original failures](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/45111364584) · [Later pass](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46567847609)
- **Five Source checks runs had dependency audit failures.** One overlapped
  the Markdown failures and flagged `url` 2.5.8. `bd2390b1` updates it to the
  patched 2.5.9. Four later runs rejected yanked `sha2` 0.11.2 in all three
  audited locks. Runner and the pinned Prism 0.1.47 lock now use 0.11.1 and
  the standalone SDK reader uses 0.11.3. The freshest verified Source checks
  run passed all three fresh-audit steps. `567f50b9` already checks current
  registry yank state in the release coordinator. Run fresh dependency
  admission on the exact candidate before its promotion as well, preserving
  the separate scheduled audit for changes upstream can make after admission.
  Keep vulnerabilities and yanks blocking. Advisory-only maintenance notices
  remained visible and did not cause these failures.
  [RustSec advisory](https://rustsec.org/advisories/RUSTSEC-2026-0592.html) · [Yank failure](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46550605504) · [Three audit passes](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46569593091)
- **Windows Release v0.3.14** finished production build and packaging, then
  correctly refused publication because remote `main` advanced. Another
  exact-source release subsequently published. `39ec1560` brings a stale
  prepared operation's check forward and supports read-only verification of
  an already published release. Prevent the remaining race by serializing
  all Runner main promotions with the active release operation. Stage
  unrelated commits until publication and verification finish. Preserve
  the workflow's settled-source and artifact checks.
  [Refused publication](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46254190704) · [Later release](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46256871381)

The highest-leverage change is the existing [pre-main enforcement work in
PLAN](../../PLAN.md) and [C1](../../tools/ci/README.md#current-source-acceptance-contract).
GitHub returned no active rules for `main`. Use an owner-operated candidate
ref to run the selected checks above for the exact SHA. Have a separately
controlled issuer attest the intended jobs, policy, inputs and completed
attempt, then require its verdict for fast-forward promotion to `main`.
Keep the local hook for immediate feedback within its existing budget.
The candidate path can contain deterministic rejections before they multiply
across main pushes. New upstream yanks, advisories and hosted infrastructure
failures can still occur after promotion.

## Prevention design

### Promote only checked source

Keep the local [push guard](../../tools/ci/README.md#local-push-guard) fast and
offline. Preserve its immutable outgoing-tip intake, trusted policy, per-ref
checks and existing deadline. Use a pinned full-tree Markdown check when its
inputs change, retain the startup and workflow guards, and report which
target and feature contexts actually ran. Record unavailable local coverage
for hosted admission. Keep staging refs usable before a hosted verdict exists.

For main admission, stage the exact commit and validate it using an
owner-dispatched hosted workflow pinned to a reviewed revision through a
protected ref. Pass
the candidate SHA and its expected main base separately from the workflow
ref. This matters because the dispatch run identifies the workflow ref. Run
candidate build and test code on disposable hosted runners with read-only
repository permissions. Keep status-issuer credentials separate. A trusted
issuer should verify the repository, workflow revision, run and attempt, the
actual checkout, the reviewed main base, and all required job conclusions before
posting a required status on the candidate commit. Missing, cancelled, stale
or unexpectedly skipped jobs should block promotion. Apply the required
status from its expected GitHub App and block force updates and deletion.
Recheck the expected base under the main promotion lock before an ordinary
fast-forward. Keep exact main-push release prerequisites.
[GitHub ruleset options](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-rulesets/available-rules-for-rulesets)

Stage the verifier and test it before activating a main rule. Exercise a
wrong or impersonated status, stale base, different checkout SHA, rerun,
missing required job and an accepted candidate. Verify that an ordinary
fast-forward advances main only to the checked commit. When check policy
changes, validate the candidate with the reviewed policy and explicitly
review and qualify the replacement policy before it issues verdicts.

### Make platform boundaries explicit and check the actual Cargo consumers

Move Windows APIs, imports and native state behind module-level `cfg` gates
and use target-specific Cargo dependencies. Keep portable parsing, policy and
serializable data in shared modules. For a platform-dependent operation with
a shared caller, give each implementation the same narrow interface, including
any explicitly supported unavailable result. Preserve wire fields across
targets and scope test fixtures to the platform behavior they assert. These
changes remove the need to keep independent `cfg` attributes in sync on a
struct field, imports, initializer and call site. Start at the audited LoRA
provisioning, DR-G2 capture, updater and Windows system-tool boundaries.
For example, scope the DaisyRose GGUF envelope inspection as a unit, and
split DR-G2's Windows process, storage and power orchestration from its shared
request and evidence types. Give the LoRA adapter separate cfg-selected
implementations so the Linux compiler sees the typed unavailable result and
Windows keeps its streaming verifier and held handles.

Derive candidate selection from the [existing Cargo impact planner](../../tools/ci/README.md#current-source-acceptance-contract),
including reverse consumers, compiler inputs and relevant fixtures. Reuse
the Foundation CPU-bundle `bonsai-tools --lib` test compile and its default
features on native Linux ARM64. The Windows push cross-check's reduced
`bonsai-ci` feature set is useful feedback and covers a different dependency
graph. Include `bonsai-artifacts` and other consumer contexts selected by the
plan. Compile both the ordinary library and test context with the same
toolchain, target, features and warning policy as their hosted consumer.
Unknown routing or changes to routing policy should select full validation.
Qualify each selector with an actual failing Windows-only import on Linux,
a feature-specific error and a changed fixture or build input. Retain owning
native build and test verdicts for code generation, linking and behavior.

### Keep the documentation easy to change safely

Use stable, unique headings for sections that PLAN and other documents cite.
Put model names and release versions in the section body when they are
expected to change. Update every inbound link with a heading move or rename.
Use bullets for independent cases and complete Markdown tables with a header
and delimiter for comparisons. Keep structural rules `MD051` and `MD075`
enabled under the existing [.rumdl.toml](../../.rumdl.toml) policy. Run the same
pinned rumdl over the candidate tree when Markdown, policy or a linked path is
removed, renamed or changed. A single edited-file pass misses inbound links
in unchanged files. Exercise that exact case, a renamed non-Markdown target,
and a table with a missing delimiter.

Use code spans for private or test-only names in public Rust doc comments.
Link to public items available in the documented target and feature context.
Run affected packages through `cargo doc --locked --no-deps` with the owning
target and feature flags and the workspace Rustdoc lints. Add a public-to-private
link and a test-only link to negative coverage. Rustdoc checks those links
independently of Clippy. [Rustdoc lint reference](https://doc.rust-lang.org/rustdoc/lints.html)

### Remove duplicated inputs and verify caches at consumption

The [Hexagon ledger validator](../../tools/bonsai/src/hexagon_policy/audit/ledgers.rs)
already computes traffic and budget before comparing their checked-in JSON.
Prefer deriving the current traffic, budget and resident reports in one Rust
command from candidate inputs. Derive resident identities from the canonical
generated bytes. Retain the original-operation ledger, independent fixtures
and any snapshots with a named historical replay consumer. Until current
snapshots can be retired, run read-only equality in dependency order and
regenerate explicitly in the source change. Route original-operation and
budget fixture paths as well as the generated files and source inputs. Check
both a provenance-only source change and a genuine operation or payload change
against independent expected totals. This makes source-digest updates part of
derivation and preserves a check on accounting correctness.

The [Rust toolchain action](../../.github/actions/rust-toolchain/action.yml)
now fixes cache volume placement and repairs a hit missing the compiler. To
remove archive restoration as a failure source, install the exact toolchain
once per distinct request per hosted Windows job, reuse the verified in-job
installation and keep downstream Cargo caches. If compiler archive savings
justify retention, run the same probe against a restore and a fresh install.
Check compiler and Cargo identity, target sysroot, required tools and a minimal
compile to metadata. On an invalid restore, perform one clean pinned install
in validated disposable runner storage and repeat the probe before exporting
or saving. Exercise cold, complete, partial and false hits and prove owner
toolchains remain outside this repair path.

### Make fixtures and failure reporting match execution

- Keep named release test selection in the Rust harness that owns the tests.
  Validate external Cargo target names against Cargo metadata and require the
  compiled test binary to list every externally selected case. A matching
  test count of zero should fail. For CI timing, exercise the ordinary and
  enabled paths through the adapter with the same typed argument parser and
  defaults as the planner. Include effective Rust flags in build-reuse
  identity and verify cold, warm and mismatched receipts.
- Resolve one native Git executable for the whole recovery fixture, surface
  the initial failure and test with two entries on PATH. Centralize capture
  file sharing and process teardown policy at the Windows boundary. Keep the
  racing-exit regression and positive descendant-cleanup evidence. Model an
  absent optional path explicitly and use the same admission helper in
  fixtures and production. Construct synthetic GGUF headers and padding with
  the layout rules, with independent expected offsets and malformed controls.
- Capture UI test starts, results and the executable's native exit status.
  Use the compiled test binary from Cargo's artifact output and the existing
  owned-process runner, with a verified test-event schema. Preserve a bounded
  crash dump and matching executable and symbols on an access violation. Test
  collection and teardown with a synthetic crash. Isolate the
  failing case before changing Win32 ownership. If the stack identifies a
  handle, callback or fixture lifetime defect, give acquisition, teardown
  and message dispatch one owner and add a reproducer at that boundary.
- In [mapped ASR loading](../../src/speech-asr/src/intake_decoder.rs), a
  spawned worker's panic maps to `WorkerOutcome::Panicked`. A panic in the
  caller worker or serial loader can still escape that conversion. Apply
  one unwind boundary to every worker in unwind-enabled builds, preserving
  abort ordering and joining peers before publishing any output. Select
  fixture worker counts explicitly. The current two-party barrier can hang
  when available parallelism is one. Use bounded handshakes to force caller
  and peer failures and cancellation, including cancellation during a read.
  Keep assertion text and stderr
  even if the harness terminates early. The historical ASR failure lacks
  the assertion needed to confirm which path caused it.

### Check changing upstream state and serialize publication

Reuse the three-lock audit from Source checks for candidate admission. Bind
the workspace, standalone SDK reader and pinned distributed Prism lockfiles
to the exact candidate. Report the fresh advisory and registry observations,
and rerun stale observations before promotion. Keep the scheduled audit for
advisories and yanks that become visible afterward. A fresh audit can prevent
promotion with a known bad dependency at the time of the check.

Use one owner-controlled main promotion path for ordinary updates and
coordinated releases. A durable reservation should bind the release operation
and prepared SHA before Runner's main advances to it. Stage other candidates
while it is active, and release the reservation after publication verification
or explicit recovery. Enforce the reservation at the path that can write
main. A workflow concurrency group controls workflow runs and cannot prevent
an ordinary Git push during a release. Exercise concurrent ordinary promotion,
interrupted release and same-operation resume while preserving exact-source
publication checks. [GitHub Actions concurrency](https://docs.github.com/en/actions/concepts/workflows-and-actions/concurrency)
[GitHub required status checks](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-rulesets/available-rules-for-rulesets#require-status-checks-to-pass)

### Run inventory

Source abbreviations identify the exact commits through their run links.
The inventory lists originating failures observed in each run.

| Run | Workflow | Source | Observed causes |
| --- | --- | --- | --- |
| [46569593037](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46569593037) | Hexagon | `543ad787` | Hexagon traffic ledger |
| [46569593106](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46569593106) | Foundation | `543ad787` | Formatter capture, broker runtime path, source-build reuse, release test target |
| [46567847655](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46567847655) | Hexagon | `5e492455` | Windows Rust cache |
| [46567847723](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46567847723) | Foundation | `5e492455` | Windows Rust cache |
| [46550605856](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46550605856) | Foundation | `5ed5d457` | Linux system-tool selector |
| [46550605459](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46550605459) | Hexagon | `5ed5d457` | Windows Rust cache |
| [46550605504](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46550605504) | Source checks | `5ed5d457` | Yanked SHA-2 across three locks |
| [46523652663](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46523652663) | Source checks | `d867cba6` | Yanked SHA-2 across three locks |
| [46523652825](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46523652825) | Hexagon | `d867cba6` | Windows Rust cache |
| [46523652622](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46523652622) | Foundation | `d867cba6` | CI timing fixture + Linux system-tool selector |
| [46517142469](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46517142469) | Source checks | `11c585e7` | Yanked SHA-2 across three locks |
| [46493750312](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46493750312) | Hexagon | `11c585e7` | Windows Rust cache + Hexagon operation budget ledger |
| [46493750753](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46493750753) | Source checks | `11c585e7` | Yanked SHA-2 across three locks |
| [46493750452](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46493750452) | Foundation | `11c585e7` | CI timing fixture + Linux system-tool selector |
| [46352860893](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46352860893) | Foundation | `3b6af6cc` | CI timing fixture |
| [46351085053](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46351085053) | Hexagon | `7e3c9818` | Hexagon operation budget ledger |
| [46351085032](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46351085032) | Foundation | `7e3c9818` | CI timing fixture |
| [46345620301](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46345620301) | Foundation | `ca555a7a` | CI timing fixture |
| [46345620264](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46345620264) | Hexagon | `ca555a7a` | Hexagon operation budget ledger |
| [46336392779](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46336392779) | Foundation | `7b414ded` | CI timing fixture |
| [46336392697](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46336392697) | Hexagon | `7b414ded` | Hexagon operation budget ledger |
| [46311827415](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46311827415) | Hexagon | `03742219` | Hexagon operation budget ledger |
| [46309771059](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46309771059) | Hexagon | `38971650` | Hexagon operation budget ledger |
| [46309770980](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46309770980) | Foundation | `38971650` | UI behavior and diagnostics, native worker-default fixture |
| [46309282410](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46309282410) | Hexagon | `8c7cff10` | Hexagon operation budget ledger |
| [46309282398](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46309282398) | Foundation | `8c7cff10` | Linux model parameter |
| [46307844341](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46307844341) | Hexagon | `9ca7130e` | Hexagon operation budget ledger |
| [46307844302](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46307844302) | Foundation | `9ca7130e` | Linux model parameter |
| [46302988136](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46302988136) | Hexagon | `a18ca81c` | Hexagon operation budget ledger |
| [46302988120](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46302988120) | Foundation | `a18ca81c` | Linux model parameter |
| [46297909528](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46297909528) | Hexagon | `7f8f5865` | Hexagon operation budget ledger |
| [46297909453](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46297909453) | Foundation | `7f8f5865` | Linux model parameter |
| [46254190704](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46254190704) | Windows Release | `abcf01c0` | Main advanced during Release |
| [46250010837](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46250010837) | Foundation | `d2a38c0a` | SVG rustdoc + UI access violation |
| [46241048552](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46241048552) | Foundation | `2fd15bc0` | SVG rustdoc + UI access violation |
| [46238310398](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46238310398) | Foundation | `1e7094df` | SVG rustdoc + UI access violation |
| [46237013823](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46237013823) | Foundation | `5e67dfd7` | SVG rustdoc + UI access violation |
| [46235453229](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46235453229) | Foundation | `17ec89c5` | SVG rustdoc + UI access violation |
| [46233213539](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46233213539) | Foundation | `f9c2a608` | SVG rustdoc + UI access violation |
| [46230811143](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46230811143) | Foundation | `4c3e8df0` | SVG rustdoc + UI access violation + ASR cancellation assertion |
| [46225485921](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46225485921) | Foundation | `d3d8dc41` | SVG rustdoc + UI access violation |
| [46221978241](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46221978241) | Foundation | `63fd7bf6` | SVG rustdoc |
| [46219687858](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46219687858) | Foundation | `e04eecc9` | SVG rustdoc |
| [46216251796](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46216251796) | Foundation | `c39ce60e` | SVG rustdoc |
| [46188040015](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46188040015) | Foundation | `c2e5390d` | GGUF integration fixture |
| [46187499435](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46187499435) | Foundation | `e62bb049` | Linux locked-file cleanup fixture |
| [46186843672](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46186843672) | Foundation | `7046cb47` | Linux capture and formatter helpers |
| [46123788159](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46123788159) | Foundation | `94c80c70` | Linux updater |
| [46122467932](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46122467932) | Foundation | `6ff1a5dd` | Linux updater |
| [46121670209](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46121670209) | Foundation | `4cae532a` | Linux updater |
| [46073707146](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46073707146) | Foundation | `77152e09` | Private-function rustdoc link |
| [46068762231](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46068762231) | Foundation | `840566b8` | Linux LoRA artifact verifier |
| [46056306897](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46056306897) | Foundation | `4253a24d` | Linux LoRA artifact verifier |
| [46050400485](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46050400485) | Foundation | `6472adf5` | Linux LoRA artifact verifier |
| [46049271983](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46049271983) | Foundation | `90a4d931` | Linux LoRA artifact verifier |
| [46042975241](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46042975241) | Foundation | `9d02ae66` | Linux LoRA artifact verifier |
| [46034465438](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46034465438) | Foundation | `5da1cb33` | Linux LoRA artifact verifier |
| [46031213414](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/46031213414) | Foundation | `98da71f7` | Linux LoRA artifact verifier |
| [45946452395](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/45946452395) | Foundation | `f1bbd930` | Linux LoRA artifact verifier |
| [45758804224](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/45758804224) | Foundation | `f024879e` | Windows recovery fixture resolves multiple Git paths + Windows Job cleanup |
| [45757947469](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/45757947469) | Foundation | `1003a868` | Linux DR-G2 imports after partial repair |
| [45700000394](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/45700000394) | Foundation | `0e4d202f` | Linux DR-G2 capture gating |
| [45700000604](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/45700000604) | Source checks | `0e4d202f` | Outdated Swift memory anchor |
| [45667592565](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/45667592565) | Source checks | `bf937a49` | Outdated Swift memory anchor |
| [45667592542](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/45667592542) | Foundation | `bf937a49` | Linux DR-G2 capture gating |
| [45665602483](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/45665602483) | Source checks | `1d3d53a0` | Outdated Swift memory anchor |
| [45665602048](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/45665602048) | Foundation | `1d3d53a0` | Linux DR-G2 capture gating |
| [45583348625](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/45583348625) | Foundation | `96a6c086` | Linux DR-G2 capture gating |
| [45557013096](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/45557013096) | Foundation | `8f1bbd31` | Linux DR-G2 capture gating |
| [45348881569](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/45348881569) | Foundation | `ebe1ad60` | Linux DR-G2 capture gating |
| [45323429900](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/45323429900) | Foundation | `2a6259eb` | Windows recovery fixture resolves multiple Git paths |
| [45111364702](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/45111364702) | Foundation | `b9ead77e` | Linux LoRA provisioning imports |
| [45111364584](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/45111364584) | Source checks | `b9ead77e` | Malformed Markdown table and outdated PLAN anchor + URL security advisory |
| [45106536173](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/45106536173) | Source checks | `de57117e` | Malformed Markdown table and outdated PLAN anchor |
| [45106536163](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/45106536163) | Foundation | `de57117e` | Linux LoRA provisioning imports |
| [45099723478](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/45099723478) | Foundation | `87128152` | Linux LoRA provisioning imports |
| [45093361006](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/45093361006) | Source checks | `bd91a85e` | Malformed Markdown table and outdated PLAN anchor |
| [45093360969](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/45093360969) | Foundation | `bd91a85e` | Linux LoRA provisioning imports |
| [45085377683](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/45085377683) | Source checks | `08947d5a` | Malformed Markdown table and outdated PLAN anchor |
| [45085377625](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/45085377625) | Foundation | `08947d5a` | Linux LoRA provisioning imports |
| [45001717866](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/45001717866) | Source checks | `28d0155a` | Malformed Markdown table and outdated PLAN anchor |
| [45001717900](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/45001717900) | Foundation | `28d0155a` | Linux LoRA provisioning imports |
| [44995822149](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/44995822149) | Foundation | `2f8cd8ef` | Linux LoRA provisioning imports |
| [44994934354](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/44994934354) | Foundation | `a4c7c5ad` | Linux LoRA provisioning imports |
| [44994230219](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/44994230219) | Foundation | `aaed973b` | Linux LoRA provisioning imports |
| [44993715013](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/44993715013) | Foundation | `f2d3224c` | Linux LoRA provisioning imports |
| [44992679112](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/44992679112) | Foundation | `3eec3e4a` | Linux LoRA provisioning imports |
| [44991758714](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/44991758714) | Foundation | `ef544977` | Linux LoRA provisioning imports |
| [44991574700](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/44991574700) | Source checks | `82a60e56` | Malformed Markdown table and outdated PLAN anchor |
| [44991574685](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/44991574685) | Foundation | `82a60e56` | Linux LoRA provisioning imports |
| [44989597094](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/44989597094) | Foundation | `23ba458b` | Linux LoRA provisioning imports |
| [44988859542](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/44988859542) | Foundation | `acd2e2fe` | Linux LoRA provisioning imports |
| [44985268461](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/44985268461) | Foundation | `2dc90743` | Linux LoRA provisioning imports |
| [44985268394](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/44985268394) | Source checks | `2dc90743` | Malformed Markdown table and outdated PLAN anchor |
| [44981334018](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/44981334018) | Foundation | `106f6bb0` | Linux LoRA provisioning imports |
| [44981334040](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/44981334040) | Source checks | `106f6bb0` | Malformed Markdown table and outdated PLAN anchor |
| [44891740832](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/44891740832) | Foundation | `07b5c186` | Linux LoRA provisioning imports |
| [44881299671](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/44881299671) | Source checks | `82af646b` | Malformed Markdown table and outdated PLAN anchor |
| [44881299667](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/44881299667) | Foundation | `82af646b` | Linux LoRA provisioning imports |
| [44874045094](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/44874045094) | Source checks | `518545aa` | Malformed Markdown table and outdated PLAN anchor |

Historical logs and the four selected artifacts were inspected in temporary
storage. This record retains the diagnoses, source identities and evidence
limits. GitHub access was read-only. Local validation covered report integrity.

## Latest ten-run follow-up

`gh run list --status failure --limit 10` on 2026-11-14 returned the following
**ten runs across all workflows**: five Foundation, three Hexagon and two Windows
Release runs, spanning 18:51 through 21:33 UTC. Cancelled runs are outside this
sample. All failed jobs were inspected; Release run 43628943271 includes both
failed attempts. Six runs overlap the earlier audit below. Four newer runs expose
different failures after the earlier cache and download-handle corrections.
The starting checkout was `dcb66cb9`; concurrent, unrelated work through
`79a520bb` was preserved during integration.

| Run | Workflow / source | Confirmed root cause and prevention |
| --- | --- | --- |
| [43643423171](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43643423171) | Foundation / `94c25987` | Linux maintenance lib-test compilation rejected five unused Windows-only helpers/fields. Match platform selection to consumers and exercise portable accounting/verdict/identity policy in its existing tests. The aggregate rejection follows the planner failure. |
| [43643423275](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43643423275) | Hexagon / `94c25987` | Public ABI intake referenced nonexistent `hexagon-public-qaic-41_171_859_264`; the archive is `hexagon-public-qaic-41171859264`. Correct the path and validate all seven pinned retained inputs before downloads or compiler work. |
| [43641937848](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43641937848) | Foundation / `0d1f2c7f` | Same five Linux compilation diagnostics as 43643423171. Earlier cache-environment fixtures passed; this is a new failure reached afterward. |
| [43641937940](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43641937940) | Hexagon / `0d1f2c7f` | Same retained-source pathname defect as 43643423275. Both ABI artifacts contain `commands: []` and only the two downloaded public headers, placing failure before compiler selection. |
| [43633113374](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43633113374) | Foundation / `3d3ffe77` | F2 below: fixture removed an environment variable with `$null`, which PowerShell 7.5+ treated as an empty value. Preserve absent versus empty values with actual-null deletion. |
| [43631697910](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43631697910) | Windows Release / `8aca8b02` | R4 below: digit grouping of opaque test IDs failed Clippy after successful formatting. Remove preference lint groups from required verdicts; retain behavior and explicit safety checks. |
| [43631695104](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43631695104) | Foundation / `8aca8b02` | Same F2 cache fixture failure. No product-check verdict was reached. |
| [43631695096](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43631695096) | Hexagon / `8aca8b02` | H2 and H4 below: oversized dependency preparation exceeded 180 seconds; public input identity intake overlapped its writable download handle. Narrow dependency owners and close the writer before guarded reads. Both source corrections already existed. |
| [43628943271](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43628943271) | Windows Release / `a0873e69` | R3 below: valid temporary draft URL was rejected after creation, then again on attempt 2 reread. Admit that URL only for the exact draft; keep source, metadata and asset identity checks. Correction already existed. |
| [43628943863](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43628943863) | Foundation / `a0873e69` | Same F2 cache fixture failure. |

The malformed pathname first appears in migration commit `03c9f155`; its parent
PowerShell control has the correct spelling. There is no evidence establishing
that a later cosmetic-lint repair caused this path defect. The new Foundation
diagnostics concern `Version::next_for_test`, `Bridge::elapsed_seconds`,
`apply_budget`, `carries_workload_verdict` and `Workload::{name,scope}`. The repair
does not disable compiler warnings or broadly allow dead code.

### Process corrections and remaining limits

Clippy's correctness, suspicious-code and performance groups remain required,
along with explicit safety and ownership checks. Style, complexity, pedantic,
nursery and Cargo preference groups are explicitly allowed even under
`-D warnings`. This avoids replacing each new cosmetic failure with another
individual exception. Compiler warnings, Rustfmt, workflow syntax, pin integrity
and behavioral tests retain their existing responsibilities.

The outgoing-tip checker now selects Rust formatting when root or nested
`rustfmt.toml` or `.rustfmt.toml` changes. The focused selector also checks that
unrelated TOML and example filenames do not select formatting. Existing
immutable-tip intake, trusted checking policy, prepared-helper identities,
per-ref checks and failure closure remain in force.

Release already checks the latest successful exact-SHA main-push Foundation and
Source checks before fan-out and again before publication. Its production-only
builds use a different profile from Foundation's incremental builds; analyzers
and tests are not repeated. Packaging and publication reuse the same-run checked
maintenance tools. The review found no new Release gate defect; the tooling guide
now corrects its stale claim that Release TTS repeats the full check suite.

Remote inspection found no active rules on `main` and no branch protection. The
only repository ruleset, `26259738`, is disabled and covers deletion and force
pushes, without required checks. Local hooks prevent ordinary unchecked pushes
when configured, but cannot enforce GitHub acceptance against disabled hooks or
administrative credentials.

A concrete remote option preserves direct-main delivery: first check the exact
candidate commit on another branch; then require its `Source sanity` status
before fast-forwarding reviewed `main`. A main-only active ruleset would have no
bypass actors, disallow deletion and non-fast-forward updates, and require that
check. It needs a candidate workflow before activation: the existing main-only
triggers cannot supply a pre-push verdict for a new commit. GitHub Actions app
binding alone does not identify a trusted workflow; strong enforcement also needs
a separately controlled check issuer and session credentials without repository
administration. See GitHub's [required-check rule contract](https://docs.github.com/en/rest/repos/rules#create-a-repository-ruleset).
No remote rules, credentials, pushes or CI runs were changed in this follow-up.

### Follow-up verification and retention

The fixed workload was declared before execution: two copied-policy Clippy
controls, five exact Rust regressions, scoped formatting, the owned-language
guard and cleanup. The ceiling was 420 seconds with a conservative 360-second
estimate because two test targets needed compilation and no compatible test
executables had been found. It ran from 2026-11-14 21:51:34 through 21:54:41 UTC,
including setup, retained-result intake and cleanup: **187 seconds total**.
Native test invocations had narrower aggregate bounds of 100 and 230 seconds;
each Clippy arm had 30 seconds. No clock was restarted or failed Rust test retried.

AC was connected, charge 66% and charging before and after the workload.
The cosmetic arm's before/after observations at 21:51:44–45 UTC and defect arm's
before/after observations at 21:51:45 UTC separately recorded the same conditions.
Battery saver was unknown throughout. These correctness controls make no
performance comparison; endpoint observations do not prove uninterrupted power
stability.

The native supervisor was an invocation-private digest-verified copy bound to
reviewed source `79a520bbe92a4af2c971422b381f44ca3bcc95eb`, executable SHA-256
`02c44eb41de5ba9d44063601deb025079605974a5b95f9958802562b7b262a84`.
The selected tests consumed the integrated code through `e9971f1e` plus the
format-only assertion correction. They used pinned
`nightly-2026-11-12-aarch64-pc-windows-msvc`, rustc `1.102.0-nightly`
(`3ef0c22cdb86ac42dc6b8f0f1ec36857daa6f2a1`) and PowerShell 7.7.0.
Both native receipts recorded lockfile SHA-256
`1765bb78a66af5030fee89f7a9f5f982809a281ad3a029b807016c6c099839b0`,
registry SHA-256 `b5efe1ecf8cec95674a7cc5d99cd5768b81e59b19b96ed971bc6bcbf27ae6ab3`
and workspace-manifest SHA-256
`76ddbf7923a8b0ed3324a0298ff69087004fd3f09e9d91ad0eda0e287a06f6c9`.

| Selection | Result |
| --- | --- |
| `command::push_sanity::tests::push_sanity_formats_changed_root_and_nested_rustfmt_configuration` | Passed: one exact test, zero failures/ignored. |
| `acceptance_driver::tests::bridge_charges_every_fraction_without_restarting_deadlines` | Passed: one exact test, zero failures/ignored. |
| `acceptance_driver::tests::profile_and_markers_require_exact_fixed_controls` | Passed: one exact test, zero failures/ignored. |
| `sandbox_qualification::tests::sandbox_log_admission_keeps_three_controls_inside_the_original_deadline` | Passed: one exact test, zero failures/ignored. |
| `hexagon_tools::public_control::windows::tests::reviewed_sources_require_complete_exact_archive` | Passed: seven pinned sources, missing-root and changed-digest controls; one exact test, zero failures/ignored. |
| Copied actual workspace lint tables, dependency-free Clippy fixture, `--locked --release --offline --all-features --all-targets -- -D warnings` | Cosmetic arm passed. Deliberate `value / value` arm exited 101 and specifically reported `clippy::eq_op`, as required. |
| `pwsh -NoLogo -NoProfile -File tools/ci/check_owned_languages.ps1` | Passed. |
| `cargo +nightly-2026-11-12 fmt --manifest-path Cargo.toml --package bonsai-ci --package bonsai-tools -- --check` | Initially exited 1 for two new ABI-test assertions. Applied exactly the reported wrapping; final `--package bonsai-tools` formatting check passed. |

No complete suite, model trial, benchmark, CI dispatch or push was selected.
Linux compilation and complete owning-lane hosted acceptance remain pending in
C1; local Windows tests do not establish that verdict. The checker preparation
must match the final committed inputs before a future push; these focused checks
are not an outgoing-tip push verdict.

The two ABI artifact scratch directories, copied-policy scratch, private helper,
temporary driver, compiler outputs, native working directories and raw successful
logs/receipts were removed. This concise summary is the retained diagnosis and
focused-check result; no independent replay consumer requires those temporary
files. Existing required numerical/ABI replay inputs remain untouched.

## Earlier 30-run sample

The earlier audit recorded **30 failed workflow runs**, across all workflows, returned
by `gh run list --status failure --limit 30` on 2026-11-14. It is 30 runs in total,
not 30 per workflow: 16 Foundation, 10 Hexagon and four Windows Release runs.
The sample spans 2026-11-13 22:31 through 2026-11-14 19:37 UTC. Cancelled runs are
outside this failure sample. Run 43628943271 has two failed attempts; both were
inspected. Failures in multiple jobs of one run are listed together.

The reviewed local starting revision was `d195bc778d0e17df0e90555abfac826af5af90fa`,
27 commits ahead of the local `origin/main` at
`3d3ffe77a39c8afbe9edf30f28b0d8ca8cd7e5d8`. Many historical corrections already
existed locally. A local correction is not a successful hosted rerun.

## Earlier sample: every run

Run links identify the full source revision, attempt and retained logs. Cause
codes below identify the originating job/step and correction; aggregate rejection
after a failed planner is a consequence, not another root cause.

| Run | Workflow | Source | Causes |
| --- | --- | --- | --- |
| [43633113374](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43633113374) | Foundation | `3d3ffe77` | F2 |
| [43631697910](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43631697910) | Windows Release | `8aca8b02` | R4 |
| [43631695104](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43631695104) | Foundation | `8aca8b02` | F2 |
| [43631695096](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43631695096) | Hexagon | `8aca8b02` | H2, H4 |
| [43628943863](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43628943863) | Foundation | `a0873e69` | F2 |
| [43628943271](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43628943271) | Windows Release | `a0873e69` | R3, attempts 1 and 2 |
| [43580820777](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43580820777) | Foundation | `d3fe70d5` | F2 |
| [43580820773](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43580820773) | Hexagon | `d3fe70d5` | H2, H4 |
| [43580820113](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43580820113) | Windows Release | `d3fe70d5` | R2a–R2e |
| [43580406374](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43580406374) | Hexagon | `b008b2d7` | H3, H4 |
| [43580406370](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43580406370) | Foundation | `b008b2d7` | F2 |
| [43579574922](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43579574922) | Foundation | `da2311c1` | F2 |
| [43579574822](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43579574822) | Hexagon | `da2311c1` | H3, H4 |
| [43578257461](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43578257461) | Foundation | `a05c11de` | F2 |
| [43577726760](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43577726760) | Foundation | `3546ba73` | F2 |
| [43577726709](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43577726709) | Windows Release | `3546ba73` | R1 |
| [43577726696](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43577726696) | Hexagon | `3546ba73` | H3 |
| [43576602927](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43576602927) | Foundation | `250c3e9b` | F2 |
| [43575640226](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43575640226) | Foundation | `ca1c99ab` | F2 |
| [43575640207](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43575640207) | Hexagon | `ca1c99ab` | H3 |
| [43574528631](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43574528631) | Foundation | `1fc86278` | F2 |
| [43574528645](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43574528645) | Hexagon | `1fc86278` | H2 |
| [43565674892](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43565674892) | Hexagon | `ba6db31d` | H2 |
| [43565674757](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43565674757) | Foundation | `ba6db31d` | F2 |
| [43562543809](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43562543809) | Foundation | `7c09d422` | F2 |
| [43526969258](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43526969258) | Hexagon | `90e6e876` | H1 |
| [43526969076](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43526969076) | Foundation | `90e6e876` | F1 |
| [43523437861](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43523437861) | Hexagon | `feca21a1` | H1 |
| [43523438099](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43523438099) | Foundation | `feca21a1` | F1 |
| [43519935649](https://github.com/symbiogenesis/SwiftBonsai2Runner/actions/runs/43519935649) | Foundation | `83077b76` | F1 |

## Earlier causes and prevention

| Code | Confirmed cause and source correction | Prevention and limits |
| --- | --- | --- |
| F1 | `changes` cache-input fixture used `RustFlags` and `RUSTFLAGS` in PowerShell's case-insensitive hash literal; parsing rejected duplicate keys. Existing `1b486bf9` uses an ordinal map. | Keep case-sensitive environment fixtures. Name the failed fixture before rethrowing its original error. |
| F2 | `mixed_case_names_have_same_build_identity` attempted removal with `$null`; PowerShell 7.5+ bound that call to an empty string, leaving a hashed override. Existing `2f20e3ab` uses actual-null deletion. The step was initially bundled under `Check CI selection and gate regressions`, then split into `Check CI orchestration fixtures`. | New focused fixture preserves and restores both absent and deliberately empty values; do not normalize distinct inputs into a false cache match. The Foundation aggregate correctly rejected the failed planner. No product check verdict was reached. |
| H1 | `controls` / `Prepare source-bound…`: `dispatch-build.txt` reports that the root exited with one surviving owned Job member; strict teardown stopped it and rejected the run. Neither child identity nor root exit code was retained in these historical records. | Existing `e74ab4c8`/`c1b18b80` use pinned LLD to avoid persistent MSVC linker-service descendants. Attribution of these particular historical children to a PDB server is an inference, not an established identity. Keep strict teardown; no basis exists to waive it as a false positive or claim this historical uncertainty eliminated. |
| H2 | Same `controls` preparation exceeded its fixed 180-second dependency-build bound. Latest capture was 197,898 stdout bytes and 9,956 stderr bytes, below the output bound; compilation reached Windows process/MXC dependencies without completing. It built the entire tools library merely to obtain three externs; Windows SHA-256 was also only a dev dependency there. | Build CPU policy for serde/JSON, then only locked SHA-256 using its normal dependency context in the CI manifest. Both commands share the original 180 seconds. Preserve pinned host/target linking and independent numerical/source controls. The focused fixture makes both large owners unbuildable and requires the actual dependency artifacts. Hosted cold-build duration remains pending. |
| H3 | `ranking-controls` / `Validate comparative…`: `cargo fmt -p bonsai-cpu-policy` rejected array wrapping at `hardware/tests.rs:27`, after all eight ranking tests passed. Existing `d3fe70d5` repaired formatting. | Keep the package-scoped formatter once in its owning lane; pre-push Rust formatting catches this before publication. This was a format failure, not failed ranking arithmetic. |
| H4 | `public-native-abi` / `Compare real public queue declarations…`: Win32 sharing violation (`os error 32`). `Control::receive` retained its writable download handle while restrictive read-only identity intake denied write sharing. Latest provenance had `commands: []`, placing failure before compilation. | Sync and close the writer before guarded identity intake, then verify length/hash again. A network-free Windows fixture checks identity, duplicate refusal and cleanup. Do not weaken the immutable-read sharing contract or retry the same deterministic failure. |
| R1 | `validate` release primitive probe merged compiler/rustup stderr into successful JSON stdout; JSON parsing saw an `info:` prefix. Existing `f39ae0bc` separates stderr; `4ee2037d` pins bootstrap. | Keep machine-readable stdout separate from diagnostics. Package/publish now consume the same-run checked helper bundle instead of bootstrapping it again. |
| R2a | `maintenance` tests: seven failures shared a stale numerical capture source (`1429a337…`) while the runtime lock selected `99671be7…`. An expected allowance-error assertion was masked by that earlier identity failure. Existing `56feb066` updates the capture pin. | Preserve source identity admission and its focused controls. A mismatch is actionable, not a reason to weaken numerical evidence. |
| R2b | `core` test `invalid_scale_closes_schema_connection_before_backend_and_preserves_service` expected empty EOF although the service correctly returned a framed 400 `invalid_chat_request`. Existing `a78e1936` corrects the expectation. | Assert the documented protocol response; retain the independent no-backend-launch/service-preservation checks. |
| R2c | `ui`: eleven failed controls covered transcript reflow/viewport anchors, continuous repaint effects, recovery initialization and missing font/glyph initialization. Existing `143eb46e`, `a0873e69`, `9737da04` address these source/fixture defects. | Preserve UI behavioral tests and shared font setup in the owning Foundation lane. Do not suppress failed UI behavior as cosmetic lint. Actual UI/device acceptance remains separate. |
| R2d | `ui` Clippy rejected optional const promotion, unit-expression punctuation and a deliberate `expect_err`; maintenance rejected a redundant clone. Existing `63da734e` and ownership cleanup corrected the source. | Allow optional const promotion and unit punctuation globally, alongside digit grouping below; preserve panic/ownership and correctness controls. No blanket analyzer waiver was added. |
| R2e | `tts` notice collection bootstrapped Cargo outside the checkout with default rustc 1.99.1, below the workspace's 1.101 requirement. Existing `4ee2037d` pins the dated toolchain in the release adapter and notice collector. | Pin the compiler explicitly across working-directory changes; reuse existing native outputs where possible. Notice completeness remains required. |
| R3 | `publish`: attempt 1 created a draft but confirmation rejected GitHub's valid temporary `untagged-` draft URL; attempt 2 rejected the same draft on reread. Existing `f61a2242` permits that temporary URL for the exact draft while preserving canonical published URLs and metadata/asset checks. | Reuse and independently inspect an existing same-run draft; do not repeat ambiguous mutations. Preserve source, tag, description, flags and byte identities. Both failed attempts remain part of the history. |
| R4 | `maintenance` Clippy rejected grouping of opaque numeric fixture IDs (`unreadable_literal`); `3d3ffe77` reformatted them. | Allow this cosmetic lint in the workspace. The root check never demonstrated incorrect program behavior. |

## Earlier structural corrections

Release previously started expensive checks even while Foundation's planner for
the same SHA had already failed. It now requires the latest successful exact-SHA
main-push Foundation and Source checks, verifies attempt-specific paginated jobs
and mandatory gate steps, and checks again before publication. Older successes,
ancestors, skipped mandatory jobs, bundle-only work and changing rerun attempts
cannot substitute. Release then builds its five production lanes without
repeating Foundation's analyzers/tests, and shares its source/digest-bound native
tools with packaging and publication. Independent release primitives, notices,
packaging and executable smoke checks remain required.

Both prerequisite workflows now emit a verdict for every main push. Existing
selectors retain their scope: unrelated changes do not select expensive jobs,
unless earlier code still lacks a successful baseline. This avoids a permanently
missing exact-SHA verdict for code-only or documentation-only release commits.

The tracked pre-push guard materializes outgoing branch/tag tips with a separate
Git index and applies basic source checks before an ordinary push. Agent
instructions prohibit bypassing it. Only changed PowerShell syntax and existing
workflow/format/policy checks are selected, plus named controls for known fragile
adapters. It adds no general style linter or full local suite. Local hooks cannot
technically prevent a privileged operator from disabling them; absolute remote
enforcement requires GitHub rules plus restricted push/bypass credentials. No
remote rules, pushes, CI dispatches or new runs were performed in this audit.

## Earlier local validation and retention

The predeclared workload started 2026-11-14 19:52:30 UTC with a 720-second ceiling
and conservative 600-second estimate. Two Rust tool crates plus focused fixtures,
source checks, integration and cleanup justified extending the default five
minutes. AC was disconnected, charge was 86%, and battery saver was unknown at
the start. No models, full suites, benchmarks or performance comparisons were
selected. Equal endpoint observations cannot prove uninterrupted power stability.

The last aggregate power observation was 2026-11-14 20:04:42 UTC: AC disconnected,
80% charge, battery saver unknown. The observed wall-clock interval was about
12 minutes 12 seconds, **12 seconds beyond the declared limit** and below the
absolute 15-minute ceiling. The final check and its cleanup/observation ran late;
this is an allowance overrun, not a qualified timing result. No diagnostic clock
was restarted and no further diagnostics were run.
Intermediate native push-check snapshots observed battery saver off at 82% and
81% charge; these do not fill the unknown aggregate endpoint saver observations.

| Selected work | Result and scope |
| --- | --- |
| Four cache-environment cases, two Source routing/trigger cases, startup guard, one startup fixture, owned-language guard | Nine focused commands passed in the Foundation worktree. |
| Integrated workflow syntax plus `same_repository_action_and_script_text_pass` | All 13 manifests and the named fixture passed before snapshot-specific changes. |
| Native release-prerequisite fixtures | Four passed: exact identity/latest failure, complete gate/attempt binding, pagination/legitimate skips and rerun race. |
| Native outgoing-tip fixtures | Four passed after fixing Windows verbatim paths, including a real temporary-index snapshot with conflicting staged/unstaged repairs. |
| Public-input writer handoff | The one network-free Windows fixture passed. |
| Projection dependency/linker handoff | Initial selection failed because Cargo pruned the hash package from the selected owner's context; corrected two-context source passed the named fixture. |
| Strict Release Clippy, CI and tools library/test targets | Passed after resolving the native path arithmetic and removing nonsemantic blockers. This preceded the final CMD/config/preparation source follow-ups; their final analyzer verdict remains pending. |
| Complete local push adapter | Earlier failures exposed direct packaged-PowerShell launch restrictions, then snapshot actionlint config discovery. The owned-CMD correction compiled and reached the workflow syntax stage, where custom runner labels were incorrectly rejected. No passing complete-adapter verdict is claimed. |

The final source makes actionlint's config explicit, adds its named snapshot
regression, handles final output bounds and historical fixture compatibility,
and changes ordinary pushes to require an already prepared source/digest-bound
helper. The last change removes an unbounded hidden Cargo bootstrap from a push;
explicit preparation remains a caller-supervised source build. These source-only
follow-ups were reviewed after the allowance closed and were **not rerun**.
Preparation now binds an explicit Windows ARM64 target/output, closing a source-
review finding where a Cargo target override could leave an older host binary.
Named adapter self-checks use the committed checking policy; they do not qualify
non-HEAD candidate adapter behavior. All outgoing snapshots still receive static
checks. Candidate-root adapter controls remain a scoped follow-up in C1.
No helper preparation receipt for the final source was created. A push therefore
fails closed until its prerequisite is prepared and the remaining checks pass.
Owning hosted acceptance stays in [C1](../../PLAN.md).

Failed logs and only specifically selected nonblank artifact files were inspected
in temporary storage. The per-run source identities, errors, losing outcomes and
limits above are the durable diagnosis; no complete artifact ZIP, copied source
tree, successful build chatter or placeholder receipt belongs in this record.
This summary does not replace any independent numerical/ABI replay inputs already
required by the repository's existing evidence consumers.
