# Portable native chat packages

This contributor guide covers checked-directory assembly, installation and
rollback. To use the app, follow [Windows releases](releases.md): deploy only
the portable Windows ARM64 `.exe` and open it. Its setup runs inside the window.

Checked-directory packages use explicit install/rollback commands, without
automatic discovery or running-app replacement. Current-source single-executable
bundles instead use [portable updates](releases.md#update-and-remove), including
confirmed replacement/restart and deferred installation on close. Always preserve
the same user data directory.

`bonsai-tools chat-package` assembles reviewed Windows ARM64 files, installs
versioned directories, activates updates atomically and retains a rollback choice.
Install and launch with a trusted maintenance executable; no checkout, PowerShell
or compiler is needed. The native preparation worker downloads and verifies
models, adapters and the selected runtime after the window opens.

Packages provide no signed installer or publisher authentication. Verify the
manifest digest through a trusted channel and use an independently trusted
`bonsai-tools.exe` for installation and launch. SHA-256 detects changed bytes;
an unverified package cannot authenticate itself. Same-user replacement is outside
this boundary. Distribution and actual-model acceptance remain in
[PLAN.md](../PLAN.md#application-and-daily-service).

## Native command

Write one of the following JSON requests to an expanded absolute path outside
Git, then invoke the trusted executable directly:

```text
bonsai-tools.exe chat-package --request C:\BonsaiRequests\package.json
```

Success emits a JSON receipt on stdout; failure emits stderr and a nonzero exit
code. Unknown fields are rejected. Use expanded absolute paths without links,
device namespaces or alternate data streams. Keep outputs, artifacts and
installation storage outside Git.

## Assemble a package

Build and review the five executables from the intended settled `main` revision
using the pinned compiler and native speech build procedure. Creation does not
compile, sign, download or execute these inputs. Version and source revision are
supplied declarations, not proof of build provenance.

```json
{
  "operation": "create",
  "outputDirectory": "C:\\BonsaiPackages\\0.3.0",
  "version": "0.3.0",
  "sourceRevision": "0000000000000000000000000000000000000000",
  "chatPath": "C:\\ReviewedBuild\\bonsai-chat.exe",
  "brokerPath": "C:\\ReviewedBuild\\bonsai-broker.exe",
  "asrPath": "C:\\ReviewedBuild\\bonsai-asr.exe",
  "ttsPath": "C:\\ReviewedBuild\\bonsai-tts.exe",
  "toolPath": "C:\\ReviewedBuild\\bonsai-tools.exe",
  "thirdPartyNoticePath": "C:\\ReviewedBuild\\THIRD-PARTY-NOTICES.txt"
}
```

Replace the example revision with the reviewed build identity. Creation includes
the trusted tool's embedded `LICENSE`/`NOTICE` and supplied third-party notices.
Review them against exact shipped dependencies under the
[redistribution requirements](licensing.md#redistribution); the tool cannot certify
completeness. Models, adapters and runtimes remain separate artifacts with their own terms.

Schema-2 packages contain exactly five ARM64 executables under `bin/`, three
notice files and bounded `package.json` metadata with each file's size and
SHA-256. No scripts or install hooks are included. New staging is checked before
publication; an existing output is never replaced. Distribute the directory
intact and retain the returned `ManifestSha256` independently. `inspect` accepts
`packageDirectory` and `manifestSha256` for the same complete offline validation.

## Bundle a package into one executable

A verified schema-2 package can become one `.exe`, embedding all five executables,
metadata and notices while preserving separate contained workers. Models, adapters
and runtimes remain separate downloads; computation settings are unchanged.

ZIP deflate compresses new payloads. Inspection/extraction also accept retained
stored entries, with the same fixed inventory, expanded-byte limits and SHA-256
checks. Duplicate ZIP central directory entries are rejected before extraction.
Bundle construction and extraction check startup cancellation between
bounded payload chunks and before publishing. The Windows `chat-bundle` command
retains the caller's process identity so it can observe caller exit at those
checkpoints. Use GUI-subsystem
`bonsai-launcher.exe` as `toolPath`, stored as
`bin/bonsai-tools.exe`, to launch without a terminal. The packaged launcher
exposes chat launch, setup, diagnostics, package/bundle management and updates.
The console build also provides the contributor and qualification commands.

The Windows launcher embeds the two-leaf application icon at build time. Bundling
preserves those launcher bytes, so the portable executable carries the same icon
without modifying its verified prefix after packaging.

```powershell
./scripts/Build-WindowsExecutable.ps1 -PackageDirectory C:\BonsaiPackages\0.3.0 -ManifestSha256 REPLACE_WITH_THE_REVIEWED_64_HEX_DIGEST -OutputPath C:\BonsaiPackages\SnapdragonBonsaiRunner.exe
```

The helper invokes the trusted package's maintenance binary with this request:

```json
{
  "operation": "create",
  "packageDirectory": "C:\\BonsaiPackages\\0.3.0",
  "manifestSha256": "REPLACE_WITH_THE_REVIEWED_64_HEX_DIGEST",
  "outputPath": "C:\\BonsaiPackages\\SnapdragonBonsaiRunner.exe"
}
```

Use `chat-bundle --request` or `chat-bundle --json` for these operations. Creation
rejects changed package bytes and existing output files. `inspect` accepts
`executablePath`; `extract` accepts that path and `installationDirectory` and
verifies the package before publication. Neither operation starts chat or loads
a model. Review the outer executable's checksum before executing a received
bundle; its internal checks do not independently authenticate its publisher.

Open the generated executable to extract and launch its verified package through
the native package launcher. The retained cache is under
`%LOCALAPPDATA%\SnapdragonBonsai\application-bundles\<first-24-manifest-sha256-characters>\` and is
verified on reuse. `bundled-chat` accepts the installed launch options,
including `--data-directory` and `--no-speech-models`, while preserving its own
package location. Bundled launches automatically check and download verified
published releases. Immediate replacement restarts the app; a deferred verified
update installs on close without reopening it. Source and preview launches perform
no update discovery. The local
[single-executable build](development-guide.md#build-a-single-executable) builds
the five components and assembles this same distribution format.

## Install, update and roll back

```json
{
  "operation": "install",
  "installationDirectory": "C:\\BonsaiChat",
  "packageDirectory": "C:\\BonsaiPackages\\0.3.0",
  "manifestSha256": "REPLACE_WITH_THE_REVIEWED_64_HEX_DIGEST"
}
```

Activation validates inventory, architecture, sizes, hashes and external paths.
A single-writer lock serializes operations: copy to private staging, verify again,
publish a version directory and atomically replace `active.json`. Failure preserves
the current selection; existing versions are retained. Uppercase digests are
canonicalized before deriving directory identity.

Install the next reviewed package with the same operation and its new digest.
Rollback verifies the retained previous package before switching:

```json
{"operation":"rollback","installationDirectory":"C:\\BonsaiChat"}
```

Rollback retains the displaced version for an explicit switch back; unchanged
installation preserves the previous choice. Installation/rollback never restarts
a running app or changes model/recovery data.

## Launch without a checkout

Run the same trusted maintenance executable with this request. It resolves the
current active version on every launch; retain the trusted tool separately from
unverified incoming distributions.

```json
{
  "operation": "start",
  "installationDirectory": "C:\\BonsaiChat",
  "options": {"DataDirectory":"C:\\BonsaiData"}
}
```

`start` verifies the active manifest/inventory, derives fixed executable paths and
launches the app. Options cannot override executable paths or request builds. `launch` accepts
an explicitly bound `expectedDirectory`, `expectedId` and `expectedManifestSha256`.
Models/runtime/adapter/speech preparation runs inside the window.

PQ2 can attach a verified local DaisyRose edit. Set `NoDaisyRoseLora: true` to disable it or
`DaisyRoseLora` to an expanded absolute adapter path to require verification of
that file. The corresponding CLI flags are `--no-daisyrose-lora` and
`--daisyrose-lora PATH`. The options are mutually exclusive.

### Local weight edits

On a normal PQ2 launch with the [locked local DR-W1 adapter](daisyrose-composition.md#packaged-dr-c2-qualification),
Chat prepares the [W2 recipe](weight-space-programming.md#comparison-and-retention)
once. This keeps the largest quarter of each A-factor row by magnitude.
The F16 GGUF still stores dense rows, so allow about 67 MB of extra cache
space and temporary space for generation. Setup replays the edit from the
original before publishing a separate user-protected cache identity. The
broker verifies the resulting GGUF before loading it at scale 1.0. While
the original file is present, a valid cached edit can run without reading
the original again, even if the original has since been damaged. If the
edit is unavailable or fails verification, the broker verifies the parent
before using it. Both automatic choices can yield to memory pressure.
No adapter download is enabled by this change. Quality and speed remain
unmeasured for the edited graph.

For one launch, pass `--daisyrose-lora` with the original file to require the
parent, or `--no-daisyrose-lora` to run without it. A saved selection or
deactivation takes precedence over the generated cache, including after
an upgrade. PTQ1 and NariQ never select the PQ2 edit.

Use the matching Runner tools to install an edited graph for this Windows
user. Close Chat first. For example, to make an existing edited PQ2 adapter
the default in the standard data directory, run

```powershell
$data = Join-Path $env:LOCALAPPDATA 'SnapdragonBonsai'
bonsai-tools adapter-stack activate --data $data --bonsai-2-5 pq2 --primary C:\Edits\candidate.gguf
```

Activation verifies the stack and stores pinned files under `weight-edits`
alongside a user-protected selection for that base and runtime. On the next
normal launch the broker checks those pins and applies the selection. Loose
files never select themselves. A different runtime uses ordinary launch
defaults until the stack is activated again. Each of `pq2` and `ptq1` has
its own selection. Use the same data directory when starting Chat.

Include up to three `--extra PATH` arguments, a `--compacted-ffn PATH` plan
with optional `--ffn-compensation PATH`, or a `--steering PATH` SB2STR02
bundle in the same activation. Omitting the primary leaves slot zero
empty. The selected artifacts must already exist and match the model.
Activation checks compatibility and integrity. It cannot predict answer
quality or speed.

An explicit adapter, FFN or steering launch choice bypasses the entire saved
selection for that launch. Use `--no-daisyrose-lora` to bypass a damaged
selection. In the response controls, **Disable adapters and steering**
zeros those scales and **Use loaded defaults** restores the loaded settings.
New conversations use the loaded settings. Chat remembers the primary and
steering settings by full digest and follows extra adapters across slot
changes. A different primary or steering artifact gets its own defaults.
Changing FFN compaction requires relaunching. A saved scale for an unchanged
primary still applies after activating FFN recovery. Select **Use loaded defaults**
or start a new conversation to restore the calibrated scale. To restore the original
adapter and opt out of automatic quarter-density generation, run

```powershell
bonsai-tools adapter-stack deactivate --data $data --bonsai-2-5 pq2
```

Deactivation leaves the cached files intact. To select the quarter-density
edit again, use [DaisyRose preparation](weight-editing-playbook.md#prepare-a-local-daisyrose-edit)
with `--replace-existing`. Pinned [FFN replays](../tools/bonsai/README.md#activate-a-replayed-ffn-edit-locally)
and [steering captures](residual-steering.md#application-cli-broker-policy-and-native-settings-ui)
can also be installed directly. Each selection describes a whole graph.

### Automatic preparation

A compiled hosted default must be present when the broker verifies its files.
If it disappears after setup, a fresh app launch runs setup and repair again.
If the automatic download fails during setup, use Retry setup to resume or
relaunch with `--no-daisyrose-lora` to use the base model alone.

`NoSpeechModels: true` skips automatic speech preparation; `NoTts: true` skips
output speech. `NativeEngine`, `NativeRowWorkers`, `PromptReuse`, `KvCache`,
`TtsQuantization`, `TtsThreads`, `FrontendPort`, `BackendPort`,
`CanaryPort` and `TtsPort` remain explicit settings with the native launcher's
existing validation. Native Rust owns the per-user launch guard, artifact/speech
preparation, credentials, Jobs and retry policy. Progress, Pause setup and Retry
setup are available in the window; speech retry stays separate. No microphone
activates at installation or launch.

Use **Settings → Voice → Speech models** for separate device preferences
for transcription and read aloud. Select **Apply speech changes** when
audio is idle to replace only the speech workers. Changes also apply on the
next launch. Explicit launch choices override the corresponding preference.

The Q8_0 TTS companion includes the frozen VoiceDesign-to-Base adapter.
Set `TtsWeightEdit: true` for the edited Q8_0 Base talker or
`TtsWeightEdit: false` or `NoTtsWeightEdit: true` for the original.

ASR defaults to the mixed decoder and its embedded rank-one recovery factors.
First setup can download 3.50 GB and temporarily use 4.97 GB of disk for ASR.
If disk space, donor transfer or generation prevents setup, the verified Q8_0
recognizer remains available. Use **Retry smaller model** to try the mixed
decoder again. Set `NoAsrWeightEdit: true` or `AsrWeightEdit: false` to use
the original Q8_0 recognizer at next launch and skip the extra download.
Use `AsrWeightEdit: true` to explicitly select the mixed decoder.
Held-out recognition and listening results are pending.

[Runtime selection](development-guide.md#runtime-selection) owns worker, cache and
representation defaults. Omit `NativeEngine` or set it to `true`. A request with
`NativeEngine: false` fails with a retirement message. Set `Bonsai25Variant: "pq2"`
to select an exact PQ2 identity through setup and Retry. Switching representations
requires an explicit launch choice after an artifact failure.

## Validation

Foundation's `bonsai-tools` suite checks creation, installation, updates,
bidirectional rollback, legacy compatibility, write contention, tampering,
inventory, metadata and launch handoff.
Inert ARM64 headers and injected handoffs establish package behavior only;
actual-model, speech, signing and daily-service acceptance remain separate.
Complete suites are CI-only.
