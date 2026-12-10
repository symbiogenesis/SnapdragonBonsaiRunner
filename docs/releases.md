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
./scripts/release/Invoke-CoordinatedRelease.ps1
./scripts/release/Invoke-CoordinatedRelease.ps1 -Preflight
./scripts/release/Invoke-CoordinatedRelease.ps1 -Publish
```

`-Operation` is optional: omitting it derives a deterministic name from
Runner's next version (for example `release-v0-3-35`). Running without
`-Publish` previews the detected Prism stage mode, selective crate bumps, and
Runner commit plan. Review all local `main` commits ahead of `origin` in both
repositories before using `-Publish`.

When a local `main` matches GitHub, the coordinator lists its existing Actions
runs, latest first, with their status and links. Before changing release source,
inspect failed jobs with `gh run view RUN_ID --repo OWNER/REPO --log-failed`.
Check active runs again for their final result.

Prism and Runner cross-repository crates are decoupled from crates.io during
coordinated releases:

- Runner pins shared Prism crates (`bonsai-gguf`, `bonsai-native-hash`,
  `bonsai-neon-dot`, `bonsai-ternary`) to exact Prism Git commits via
  `Cargo.toml` `[workspace.dependencies]` and `[patch.crates-io]`.
- Prism pins Runner's window helper crates (`bonsai-windows-credentials`,
  `bonsai-windows-process`) to exact Runner Git commits.

During preview and publication, the coordinator auto-detects one of three Prism
modes from `prism-inference` `HEAD`, `config/prism-inference.lock.json`,
`tools/native-reference/pins.json`, and Runner `Cargo.toml` Git `rev` pins:

- `already_pinned`: Runner already pins `prism-inference` `HEAD` in its lock,
  pins, and Git dependencies. Prism CI is skipped completely; only Runner is
  bumped and pushed.
- `reuse_published_release`: `prism-inference` `HEAD` already has a verified
  GitHub release (`v<version>`) carrying the schema-1 `.lock.json` and bundle
  `.zip`. Prism CI builds are skipped; the `.lock.json` is verified and
  applied to Runner directly.
- `build_and_publish`: `prism-inference` has unreleased commits. The
  coordinator updates Prism (`prism-inference`, `prism-inference-server`, and
  only helper crates modified since the last Prism release tag), pushes Prism
  `main`, and dispatches `foundation-bundle.yml` (whose `publish` job generates
  and uploads `.lock.json` directly to the GitHub prerelease) in parallel with
  `publish-crates.yml`. It then reads `.lock.json` from the release without
  relaying archives through the local machine.

Optional coordinator switches:

- `-Operation <name>`: override the auto-generated operation name.
- `-Preflight`: runs bounded (`<= 5` minute) local checks with AC power and
  Energy Saver reporting (`prism-inference` no-default-features, workspace docs,
  and `bonsai-broker` `inference::tests::`).
- `-SkipPrismCrates`: skip dispatching `publish-crates.yml` during
  `build_and_publish` when publishing only binaries/locks.
- `-NoWait`: after pushing Runner `main`, still wait for the green exact-source
  Foundation and Source checks and confirm dispatch of the version-specific
  Windows Release run. If it is still active, exit without waiting for
  publication and retain the operation and `main` reservation. Resume the same
  operation with `-Publish` (without `-NoWait`) to wait for and verify
  publication; if the run has already succeeded, verify publication and release
  the reservation.
- `-PublishRunnerCrates`: legacy opt-in to bump/publish
  `bonsai-windows-credentials` and `bonsai-windows-process` to crates.io before
  Prism.
- `-IncludePrismRuntime`: accepted as a backward-compatible no-op; runtime lock
  verification runs automatically whenever Prism is not `already_pinned`.

The coordinator refreshes `tools/ci/native-boundary.runner.json` and verifies
checked-in locks before pushing Runner `main`. Neither Prism nor Runner pushes
a local Git tag ahead of CI; remote tags are created by CI only on green
publication.

For interrupted Runner operations or recovery of a Runner patch against an
already published Prism release, resume with `-Publish` using the same
operation name (or start a new operation with `-ReusePrismFrom <old-op>`). The
coordinator reuses the confirmed exact dispatch instead of creating another run.
Keep Runner `main` at the reserved preparation commit through publication and
verification. To clear a stuck local `main` reservation when no release run is
active, use `-AbandonReservation`.

Releasing Prism `>= 0.1.55` alongside Runner satisfies `prismRuntimeSupport`
(`minPrismVersion: "0.1.55"` in [zwz2-mmproj.lock.json](../config/zwz2-mmproj.lock.json))
for ZwZ2 Q8_0 projector promotion qualification; keep `defaultEnabled: false`
until the [ZwZ2 projector readiness gates](daisyrose-composition.md#zwz2-vision-donor-screen)
report `defaultMayFlip: true`.

### Runner publication gates

Foundation validates formatting, analyzers, docs, and test suites on exact
main pushes and exports the five production build artifacts
(`release-build-{maintenance,core,ui,asr,tts}`) alongside
`bonsai-tools-windows-arm64-<sha>`. Source checks verifies lockfiles and action
pins in parallel. Both workflows use the same non-incremental
`[profile.release]` codegen.

Windows Release (`release.yml`) is **dispatch-only**, not a `workflow_run`
subscriber. The coordinator waits for both `Foundation` and `Source checks` to
complete green against the exact push of the reserved preparation commit
(`Prepare runner vMAJOR.MINOR.PATCH`). It then dispatches one run on `main`
with explicit required `tag` (`vMAJOR.MINOR.PATCH`), `expected_revision` (the
exact 40-character lowercase commit SHA) and `prerelease` (default `true`).
The run title is `Windows ARM64 release vMAJOR.MINOR.PATCH`. The workflow
rejects missing or mismatched inputs, a moved `main`, an incorrect source or
incorrect prerequisite run before building or publishing. Ordinary successful
pushes do not create Windows Release runs. Historical `workflow_run` releases
can still be verified as existing publications, but are not a dispatch or
wait path for new releases.

The explicit run performs three gates:

1. `validate` (`ubuntu-24.04-arm`) runs `bonsai-ci release-prerequisites --revision <sha> --json`
   and `release-validate --tag <tag> --expected-revision <sha> --check-remote`.
   When all 6 Foundation artifacts exist,
   `reuse_foundation_builds=true` skips all 5 `build` matrix jobs completely;
   otherwise the 5-lane fallback `build` matrix runs automatically.
2. `package` (`windows-11-arm`) downloads the verified maintenance CLI and 5
   build manifests (from `foundation_run_id` or fallback `build`), verifies their
   exact revisions and SHA-256 digests, collects `THIRD-PARTY-NOTICES.txt`,
   assembles portable release assets, and runs executable smoke checks.
3. `publish` (`windows-11-arm`, unique `contents: write` job) re-checks
   `release-prerequisites` and runs `bonsai-tools release-tool`, which creates
   or updates the draft release, uploads assets, creates `refs/tags/v<version>`
   at `sourceRevision` on green right before finalizing the prerelease, and
   verifies canonical readback. Existing finalized releases are never replaced.
   When the tag already exists, the publisher binds its exact object SHA and
   rejects removal or replacement later in the same attempt. It checks the
   reviewed `main` before each publication mutation.

To recover an interrupted publication, rerun the failed job from the same run:

```powershell
gh run rerun RUN_ID --failed --repo symbiogenesis/SnapdragonBonsaiRunner
```
