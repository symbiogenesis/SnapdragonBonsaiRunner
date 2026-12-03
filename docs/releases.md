# Windows distribution

Runner is available as a
[Windows ARM64 prerelease](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/releases).
Build a portable executable with the
[development guide](development-guide.md#build-a-single-executable).
The format, setup and update behavior below still require the acceptance work
in [PLAN.md](../PLAN.md).

## Download and open

The distribution format is one portable executable for Snapdragon X and X2
laptops. A publication contains three assets:

| Asset | Purpose |
| --- | --- |
| `SnapdragonBonsaiRunner-<version>-windows-arm64.exe` | Five application tools, package metadata and notices |
| `SHA256SUMS.txt` | Executable and manifest checksums |
| `release-manifest.json` | Version, source, build identities and executable digest |

Verify the executable against the same publication's checksums, then open it.
Only the `.exe` needs deploying. It opens the native UI without a terminal,
checkout, compiler, installer or separate Microsoft runtime installation.
Checksums establish byte integrity within GitHub's trust boundary; the executable
is unsigned.

The launcher verifies and extracts its package into
`%LOCALAPPDATA%\SnapdragonBonsai\application-bundles\<first-24-manifest-sha256-characters>\`
and verifies cached files before reuse. Process ownership follows
[Windows sandboxing](sandboxing.md).

## First launch and in-app setup

Use serviced Windows 11 ARM64 with the required
[containment capabilities](sandboxing.md). Startup selects context and memory
from available RAM, reserving 4 GiB for Windows and other apps. Unknown or
insufficient memory stops startup; see [context sizing](swift-memory.md#memory-selected-serving-context).

The app prepares the selected Bonsai 2.5 weights, pinned Prism runtime and
speech models under their [license terms](licensing.md). A verified local
DaisyRose adapter can attach to PQ2. Text chat can start before speech
preparation finishes. Microphone capture requires consent.

**Pause setup** retains partial downloads; **Retry setup** or reopening resumes
preparation. Verified files are reused. Corrupt model files are replaced only
after the replacement verifies. Unsafe paths, unreadable files and unrelated
runtime files require attention. Repair needs storage for both copies.
Setup details and **Copy diagnostics** identify the failed step and data folder.
Speech has a separate **Retry speech setup** action in **Settings > Voice**.

Setup keeps the selected model and runtime through repair. The
[runtime selection guide](development-guide.md#runtime-selection) describes
explicit Bonsai 2.5 CPU recovery and previous-release rollback.

## Update and remove

Portable builds check GitHub 10 seconds after startup and every 15 minutes at below-normal
background priority; **Settings > Application** also offers a manual check (which probes
past stale local offline cooldowns while still honoring server rate limits). Discovery
selects the highest numeric version, including prereleases, from a bounded catalog,
excluding drafts and older versions. An incomplete catalog or invalid newest release fails
without falling back. Conditional requests reuse unchanged metadata. Manifest and
checksum cache entries and response validators are accepted only for bytes that
match the current catalog's published length and digest. Failed checks honor server
backoff.

Settings shows the current version, update status (with live download phase and byte
progress, or deferred close-install status) and one relevant action without opening another
settings area. The app downloads and verifies the asset digest, manifest, checksums and
tag/source identity in the background, pre-extracts the verified portable bundle for fast
restart, and prunes obsolete staged updates and bundle caches best-effort. A quiet nudge
offers **Restart to update** and **Later** while typing and generation continue, and shows
a compact inline status strip while stopping to update. The Settings badge also shows that
an update is ready.

Choosing **Restart to update** from the nudge or Settings opens one confirmation
popup. **Restart and update** closes, replaces and reopens the app with its original
options and data directory; **Cancel** leaves it running without authorizing an
installation. **Later** dismisses the nudge for that verified release during the
session, keeps the Settings badge and installs on close without reopening. No
confirmation appears automatically when a download finishes. Closing before
verification finishes exits without replacement.

Replacement requires confirmed process teardown and revalidated publication.
Download or replacement failure preserves the existing executable. If restart
fails, reopen manually; read-only locations require manual replacement. Source
and preview launches do not check for updates.

Manual replacement also works: close the app, replace the verified executable
and reopen with the same data directory. To remove it, delete the executable and
optionally its package cache. Models, conversations and preferences remain in the
data directory until explicitly deleted. Developer
[checked-directory packages](chat-packages.md) have separate activation controls.

## Publish a release

Follow push authorization and CI ownership under [AGENTS.md](../AGENTS.md).

### Release Prism crates and Runner together

From Runner's `main`, with the sibling `prism-inference` checkout also clean and
on `main`, run PowerShell 7.6 or later:

```powershell
./scripts/release/Invoke-CoordinatedRelease.ps1 -Operation release-2026-11
./scripts/release/Invoke-CoordinatedRelease.ps1 -Operation release-2026-11 -Preflight
./scripts/release/Invoke-CoordinatedRelease.ps1 -Operation release-2026-11 -Publish -Preflight -IncludePrismRuntime -PublishRunnerCrates
```

The first command records and previews the patch bumps and exact source commits.
Review all local `main` commits ahead of `origin` in both repositories before
using `-Publish`. If either checkout advances before preparation, use a new
operation name and review the new plan.

Optional coordinator switches:

- `-Preflight`: runs bounded (`<= 5` minute) local checks before cutting tags
  (or standalone during preview), recording AC power and Energy Saver status
  before and after: Prism `cargo check -p prism-inference --lib --no-default-features`,
  Prism workspace `cargo doc` with `RUSTDOCFLAGS="-D warnings"`, and Runner
  `bonsai-broker` `inference::tests::` capability tests.
- `-PublishRunnerCrates`: before the Prism stage, checks whether
  `bonsai-windows-credentials` (`src/windows-credentials`) or
  `bonsai-windows-process` (`src/windows-process`) changed since its latest
  published crates.io release or whether Prism pins an older version. When
  needed, it bumps Runner crate manifests/lockfile/native-boundary inventory in
  a temporary worktree (`refs/coordinated-releases/<operation>/runner-crates`),
  pushes Runner `main`, dispatches both `.github/workflows/publish-crates.yml`
  runs in parallel, waits for crates.io sparse-index visibility, and updates
  Prism's dependency pins before tagging Prism.
- `-IncludePrismRuntime`: implies the Prism runtime stage and runs
  `publish-crates.yml` alongside `foundation-bundle.yml` in parallel on the
  pushed Prism commit (waiting without a repository-imposed timeout). It
  downloads the bundle artifact and GitHub source archive, verifies and emits
  the candidate runtime lock via `bonsai-tools inference-lock`, idempotently
  creates the Prism GitHub prerelease `v<version>`, re-downloads and verifies
  the published bundle SHA-256, then writes `config/prism-inference.lock.json`,
  updates `tools/native-reference/pins.json` (`rustSource`), refreshes
  `tools/ci/native-boundary.runner.json`, verifies `verify_prism_runtime`, audits
  all three lockfiles, and runs `bonsai-broker` capability tests in one Runner
  release commit.

The coordinator verifies the recorded Runner source against its checked-in
native boundary inventory during preview and before starting Prism publication.
If it reports a stale file identity, review the changed source and refresh the
inventory before starting the release. The tracked push guard verifies the
prepared release commit independently.
[Native boundary verification](../tools/ci/README.md#checked-in-native-retirement-boundary)

The command uses the logged-in `gh` account and Git credentials with permission
to push both repositories and dispatch their release workflows. Each public
Prism crate must register `symbiogenesis/prism-inference`, workflow
`publish-crates.yml` and environment `crates-io` in
[crates.io Trusted Publishing](https://crates.io/docs/trusted-publishing). Restrict
that GitHub Actions environment to the `main` branch. Supply `-PrismRoot` when
Prism is checked out somewhere other than the default sibling directory.

The coordinator commits Prism's publishable package versions, matching internal
pins and lockfile. It prepares the native checker in a three-minute supervised
allowance, then pushes `main` and its tag through the tracked Git hook.
Prism's hosted `publish-crates.yml` builds, publishes and verifies the crates.
After it succeeds, the coordinator updates Runner's Prism registry pins and
lockfile, bumps Runner's version, and commits those changes together. If the
released `bonsai-native-hash` needs a different exact `sha2` version, the
preview records the shared pin change and the same commit applies it. It caches
the locked dependencies before pushing Runner's `main` and tag. It waits for the
exact Runner Foundation and Source checks, then dispatches Windows Release as a
prerelease and verifies the resulting publication. The separate Prism runtime
binary and its qualification lock have their own release process.

Before it records a prepared commit, the coordinator checks each locked crates.io
version and checksum against the registry's current index, including yank status.
The Runner check includes the workspace, standalone Hexagon SDK reader and exact
pinned Prism runtime source. Hosted Source checks still run the full advisory audit.

When the coordinated release also needs a new Prism runtime, preview the
operation, then run `-PublishPrismOnly` with the same name. This publishes and
verifies the recorded Prism crates and records a required matching runtime. Before
tagging, the coordinator runs the runtime bundle's strict native Release Clippy
selection under the local three-minute allowance. Prepare
and verify the separately authorized runtime release from the tagged source,
then commit the reviewed runtime lock on Runner's `main`. Refresh and review
the Runner source with `-RefreshRunnerSource`, then run `-Publish` with the same
name. The coordinator checks the published runtime and its receipt against the
recorded Prism source and Runner lock before preparing Runner.
[Prepare a runtime lock update](development-guide.md#prepare-a-runtime-lock-update)

Rerun `-Publish` with the same operation name after a network interruption or a
failed stage. The operation is recorded under Runner's Git directory and reuses
its prepared commits and exact-source GitHub run IDs. If dispatch was interrupted
before GitHub returned an ID, the coordinator checks for the matching run before
proceeding. Inspect the Actions run catalog if that outcome is still unknown.
A workflow failure reports its run ID. Resolve the failure and rerun the failed
job from that same run before continuing. Prism accepts already uploaded
versions when their Cargo provenance identifies the exact clean release commit.
Use a new operation name for a new release.

If Runner needs corrective source changes after the Prism stage has started,
commit them on Runner's `main`. Before the script prepares the Runner release
commit, rerun the preview with `-RefreshRunnerSource` and the same operation name.
This records the new Runner source while retaining the original Prism versions
and run ID. Review the updated plan, then resume with `-Publish`.

Keep Runner's `main` at the prepared release commit through publication. If
`main` advances before publication, retain the prepared tag and any workflow
run. Follow the same recovery after a tracked push guard rejection that requires
a source correction. With the reviewed source on `main`, preview a new Runner
patch and reuse the published Prism crates from the previous operation.

The coordinator records a durable main reservation for the prepared operation
before promoting Runner. When candidate admission is configured, it stages
the exact release SHA and reports when an owner-operated candidate verdict is
needed. Obtain that verdict and resume the same named operation. Ordinary main
promotion uses the same coordinator lock and waits for publication
verification to clear the reservation. Other candidate refs can still be
staged. [Candidate admission](../tools/ci/README.md#admit-a-candidate-before-updating-main)

For an explicitly abandoned operation, use `-AbandonReservation` with its
original name. The coordinator checks the prepared identity and the recorded
or discoverable release run and refuses an active or unconfirmed dispatch.
The command clears the reservation and preserves the original release state,
tag and hosted run for recovery.

```powershell
./scripts/release/Invoke-CoordinatedRelease.ps1 -Operation runner-recovery -ReusePrismFrom release-2026-11
./scripts/release/Invoke-CoordinatedRelease.ps1 -Operation runner-recovery -Publish
```

The new operation verifies the original Prism tag, commit, and successful hosted
publication. It publishes only the new Runner version.

### Runner publication gates

The coordinated script dispatches `release.yml` with the exact commit and tag
and `prerelease=true`. The tag must match `workspace.package.version` in
`Cargo.toml`. The publication body links to the README at that immutable source
revision.

Before dispatch, Foundation and Source checks must have completed successfully
for that exact main-push commit. Both workflows record a verdict on every main
push; their selectors still avoid unrelated expensive work. Follow CI ownership
when inspecting those runs. Release does not dispatch, wait for or retry them.
Its native `release-prerequisites` gate checks repository, workflow, exact SHA,
main-push event, latest attempt and complete paginated job inventory, including
the successful Foundation planner/aggregate and Source lock-verification step.
Missing, pending, failed, cancelled, skipped required or bundle-only results
block Release before its build fan-out. The gate repeats before publication.

Foundation owns formatting, analyzers, documentation and tests. Windows Release
consumes that verdict and builds five production lanes on hosted Windows ARM64,
without repeating those checks. Both workflows use the same non-incremental
`[profile.release]` codegen. Packaging and publication reuse the maintenance
lane's same-run, revision/digest-verified native tools instead of rebuilding them.
The ASR and TTS lanes compile their Rust companions through Cargo. ASR's
source and binary checks precede packaging. Actual-model ASR acceptance remains
tracked in [PLAN S2](../PLAN.md#complete-c-retirement).
Release retains its own primitive/argument controls, source checks, notices,
packaging and executable smoke checks. It verifies source-bound receipts and notices,
assembles the executable, and checks its GUI header, extraction and identities.
The packaging smoke test runs the extracted launcher's `--version` in an owned
Job and compares its provisioning lock digest with `config/prism-inference.lock.json`
from the release checkout. The smoke receipt records the verified SHA-256
over the complete lock text with LF line endings.
Missing notice material stops publication. These checks do not establish
clean-machine, actual-model, quality, performance or isolation acceptance.

Only the publication job writes release content. It uploads the exact three-asset
inventory to a draft and verifies remote assets and source before publication.
Before creating the draft, uploading a missing asset or publishing, the job
rechecks that the remote tag and `main` both identify the reviewed commit.
Existing publications are never replaced.

Successful draft creation is confirmed by an independent API read of the returned
release ID, without relying on immediate catalog visibility. Draft admission
allows GitHub's temporary `untagged-` URL within the same repository while checking
the exact ID, tag, source, description, flags and asset identities. Published
releases must use the canonical tag URL.

To recover interrupted publication, rerun the failed job from the same run:

```powershell
gh run rerun RUN_ID --failed --repo symbiogenesis/SnapdragonBonsaiRunner
```

Recovery reuses retained packaging assets and requires matching source, description,
title, prerelease setting and asset identities. It uploads missing assets,
verifies existing ones and resolves ambiguous responses through readback. A
completed publication is verified without writes, even if `main` has advanced.
Draft mutation still requires the original current `main`. Unknown assets,
changed metadata or bytes, and absent or changed tags stop recovery. A new
dispatch refuses an existing release; rebuilding or deleting a draft is not a
recovery path.
If a source correction is needed after a draft was created, retain that failed
outcome and prepare a new version from the corrected source.
