# Development guide

Use a [Windows ARM64 prerelease](releases.md#download-and-open),
[build a portable executable](#build-a-single-executable)
or use [contributor source launch](#contributor-source-launch). Application
controls are under [Native chat app](#native-chat-app); publication procedures
live in the [Windows distribution guide](releases.md).

Run contributor examples from the repository root in native Windows ARM64
PowerShell 7.6+. Follow [validation](validation.md) for standards and focused checks.

## Current state

The app uses the [locked native Prism runtime](../config/prism-inference.lock.json)
and [Ternary Bonsai 2.5 27B](model-selection.md#native-default-ternary-bonsai-25-27b-representations).
Verified local DaisyRose attaches to the matching PQ2 base at scale `1.0` by
default. CPU execution defaults to eight row workers on Snapdragon X1 and X2
(four when the host family is unknown). On supported Snapdragon X2 Elite Extreme
installations, the runtime enables the experimental resident Hexagon `native-q2`
path, with CPU fallback
when the signed runtime package or CDSP driver is absent. See [Hexagon policy](hexagon.md)
for placement, resource charges and qualification limits.
Publisher C++ rollback, Qwen `reference-cpu` and current-weight PTQ1
use explicit immutable selections. No training is required. [Runtime selection](#runtime-selection)
defines supported combinations; [memory](swift-memory.md) and
[LoRA qualification](swift-lora.md#standard-profile-qualification) distinguish
development evidence from pending quality, performance and service acceptance.

This is a development default with full-context/output, creative-quality,
sustained-performance, daily-isolation and clean-machine qualification pending.
It makes no speed claim. Missing or failed artifacts never select another engine
or representation automatically.

[Automatic profiles](hardware-capabilities.md#automatic-profile-selection),
[Adreno](adreno.md) and [Hexagon](hexagon.md) remain unqualified.
Inventory and nonlaunching policy plans load no model and cannot promote defaults; the
[X2 thread screen](cpu-kernels.md#x2-cpu-thread-screen) runs in device CI.
Owned UI inference/speech requires [native containment](sandboxing.md), whose
actual-model and broker-only/same-user isolation limits still apply.

## Implementation delivery

[PLAN.md](../PLAN.md) owns outstanding work. Identify whether the next action is
implementation, integration, qualification or an owner/external dependency.
Use [AGENTS.md](../AGENTS.md) for worktrees, commits, local-main integration,
push authorization and CI ownership; local completion need not wait for CI.

### Candidate and worker ownership

Freeze reviewed local-main source before qualification: Runner/Prism revisions,
compiler/channel/target, executable digests, runtime archive/file locks,
model/representation, adapter/scale and device/driver/kernel. Versions alone are
insufficient. Give shared pins, schemas and final serving integration one owner;
agree producer/consumer interfaces before dependent work.

Runtime repins require genuine published bundles, synchronized binary/source locks
and review under [runtime lock updates](#prepare-a-runtime-lock-update).
Use the [CPU verification contract](cpu-kernels.md) and keep fixed
[comparison inputs](../tools/cpu-bundle/README.md) separate from local candidates.

### Speech integration interfaces

| Boundary | Contract |
| --- | --- |
| Verified tensors | Immutable views bind locks, shapes, dtype, transforms and adapter identity; retain file/model guards and transactional state/sampler rollback. |
| Codec/speaker streaming | Fix sample rate, channels, frame geometry, bounded PCM and bootstrap inputs. One owner controls mutable caches and teardown; release Design before Base. |
| Native RPC | Typed operation/tensor/stride descriptors bind the signed FastRPC subset. Preserve in-flight buffers until terminal completion or verified teardown; serialization alone is no completion fence. |
| Serving | One integrator owns speech-service/UI wiring, cancellation and cache invalidation. Interface completion cannot replace model, listening or resource acceptance. |

Prepare Q4 speech with a Q8 control before qualifying ternary/48 kHz artifacts or
signed offload. ASR retains independent artifact, transcript/state, lifecycle and
quality gates. Follow [dependency retirement](cpp-retirement.md) and the
[native UI boundary](ui-architecture.md).

### Qualification reuse and owner handoff

Reuse [qualification controls](validation.md#reusing-qualification-controls)
without transferring verdicts between paths. Deliver exact reviewed commits,
artifact identities and PLAN IDs; concrete owner commands/refs/workflow inputs;
expected assets, receipt schemas/digests and rollback identities; fixed device
work, estimate/allowance and cleanup reserves; local results/limits and pending
hosted/device/human gates. Include only selected credential-free evidence required
by [retention policy](validation.md#evidence-retention).

## Build a single executable

On Windows ARM64 with PowerShell 7.6+, the pinned Rust compiler and the native
speech prerequisites, run this from the checkout:

```powershell
./scripts/Build-WindowsExecutable.ps1
```

The script builds or reuses all five native application executables, collects
the complete locked-dependency notices and writes one
`%LOCALAPPDATA%\SnapdragonBonsai\build\distribution\SnapdragonBonsaiRunner.exe`.
Use `-OutputPath C:\Bonsai\SnapdragonBonsaiRunner.exe` for another absolute output.
Existing outputs are never overwritten; choose a new path or explicitly remove
an earlier local build first. `-RepositoryRoot` and `-DataDirectory` select an
alternate checkout or local data/cache root. Existing source-launch caches remain
the default. `-TargetDirectory` (or `CARGO_TARGET_DIR`) selects an absolute Cargo
cache root for local builds or CI cache restoration: maintenance and chat share
native-target artifacts there; speech keeps its required repository/compiler/host/ISA
partition beneath that root. Cargo checks content freshness, and native receipts
still verify source, host and executable identities. Notice collection reuses
verified speech sources without repeating compiler or Visual Studio preparation.
Cold native compiler/source setup
and compilation can take several minutes; this build performs no model trial,
application launch or CI operation.

The executable embeds the native window, broker, ASR, TTS, maintenance tool,
package manifest and notices. Double-click it to verify and extract the package into
the user cache and open chat without a terminal, checkout, PowerShell or compiler.
Workers retain their containment and teardown rules. The app downloads and verifies
the pinned model weights, adapter, inference runtime and speech models on first
launch; users do not provision them before opening the executable.
For a manual update, verify the new executable's published SHA-256, close Swift
and replace your copy. Keep the same data directory to preserve models and data.

To bundle an already reviewed schema-2 package without compiling or collecting
notices again:

```powershell
./scripts/Build-WindowsExecutable.ps1 -PackageDirectory C:\BonsaiPackages\0.3.0 -ManifestSha256 $reviewedDigest -OutputPath C:\Bonsai\SnapdragonBonsaiRunner.exe
```

The same package-to-executable helper runs in Windows Release. Local builds
record the current Git revision in their package; a dirty checkout's local
changes remain part of that build and do not become source-provenance evidence.
Review the final source and executable digest before redistribution. The
[Windows release guide](releases.md) describes published checksums, prerequisites
and the remaining hosted and clean-machine acceptance gates.

## Native chat app

Open the [portable executable](releases.md#download-and-open) on serviced Windows
11 ARM64. The native window opens first; its setup worker then downloads and
verifies the pinned Swift model, adapter, selected inference engine and speech
models. Text chat starts as soon as its files are ready while speech preparation
continues separately. Microphone capture and playback require explicit action.

Keep the window open to follow progress. **Pause setup** preserves partial
downloads, and **Retry setup** resumes after the reported problem is resolved.
Speech has its own **Retry speech setup** control in **Settings > Voice**;
retrying speech preserves the running text model, drafts and conversations.
Closing and reopening also resumes preparation. Use **Copy error** or
**Copy diagnostics** to report the failed step and selected data directory.
Keep the same data directory across updates to retain downloads and local data.

### Contributor source launch

The following commands build and launch from a checkout; they are not deployment
steps. Source launch requires native Windows ARM64,
the pinned Rust toolchain, a built maintenance executable, internet access for setup and
sufficient available RAM for the selected native context and launch budget.
Serviced Windows 11 must admit PSEC 1.1 and
container-hosted loopback; failed containment never falls back to caller authority.

Build the maintenance executable outside Git once, then launch. The native setup
worker prepares Swift and its pinned adapter. Rebuild after maintenance-source changes:

```powershell
$repo = $PWD.Path
$target = Join-Path $env:LOCALAPPDATA 'SnapdragonBonsai/build/maintenance'
cargo --config 'target.aarch64-pc-windows-msvc.rustflags=["-C","target-feature=+crt-static"]' build --locked --release --target aarch64-pc-windows-msvc --manifest-path (Join-Path $repo 'Cargo.toml') --package bonsai-tools --bin bonsai-tools --target-dir $target
$env:BONSAI_TOOLS_PATH = Join-Path $target 'aarch64-pc-windows-msvc/release/bonsai-tools.exe'
$env:PATH = (Split-Path $env:BONSAI_TOOLS_PATH) + [IO.Path]::PathSeparator + $env:PATH
$data = Join-Path $env:LOCALAPPDATA 'SnapdragonBonsai'
bonsai-tools chat --data-directory $data
```

The explicit target keeps application static-CRT flags out of host build scripts
and procedural macros, including when the host is also Windows ARM64.

The convenience launcher builds or refreshes `bonsai-tools.exe` into
`%LOCALAPPDATA%\SnapdragonBonsai\build\maintenance` automatically when `-ToolPath`
and `BONSAI_TOOLS_PATH` are omitted (falling back to a cached or `PATH`
executable when Cargo is unavailable), and skips Cargo when `-ToolPath` or
`BONSAI_TOOLS_PATH` is explicitly provided:

```powershell
./scripts/Start-Chat.ps1
./scripts/Start-Chat.ps1 -PublisherEngine
```

It accepts `-DataDirectory`, `-ForceBuild` (which forwards `--force-build`),
and `-ToolPath`. Omitting engine options selects Rust. `-NativeEngine` remains
an explicit Rust selection; `-PublisherEngine` selects publisher rollback,
prepared from its pinned release. See [runtime selection](#runtime-selection).
Once `bonsai-tools.exe` is ready, the script forwards options to
`bonsai-tools chat` and propagates its exit code; Rust owns startup, builds,
provisioning, and application policy.

The launcher prepares the UI and headless broker image before opening the window.
The native window warms the Markdown worker before Swift or TTS preparation,
while drafting and browsing remain available. The first formatted viewport or
terminal parser failure releases model setup; failure keeps plain source visible without
retrying. Preparation then verifies/provisions the pinned runtime. Models and
adapters use compiled locks. Explicit PTQ1 is verify-only. Speech preparation
continues independently, with at most two artifact workers and below-normal CPU
priority for compiler descendants. Models load on demand. Closing cancels and
joins owned preparation/processes. The [UI contract](ui-architecture.md#launch-and-ownership)
owns detailed startup, repair, cancellation and cleanup semantics.

Direct executable overrides must match the maintenance tool's checkout/package.
Rebuild after source/compiler changes, and fix an invalid `-ToolPath` or
`BONSAI_TOOLS_PATH` before retrying. No model/speech setup command is required for
ordinary source or bundled launches.

**Stop** cancels the active response without raising a model error: on the native
Rust runtime the broker aborts the active backend stream and resets the single-user
session in place so the warm model stays immediately ready; on the publisher
rollback runtime the worker confirms Job teardown and automatically restarts a
fresh warm instance. Explicit model teardown (such as before installing an
application update) releases the owned broker/backend cleanly without raising a
model alert. **Retry model** (after a runtime failure) or **Reload model** (after
explicit model teardown) waits for confirmed teardown, then repeats identity,
artifact and selected-memory admission checks with a fresh instance and retained
completed turns. Retry explicitly after uncertain transport/protocol failures or
after freeing RAM. Requests never replay automatically or fall back to a smaller
profile. Interrupted prompts return only to an empty composer, preserving newer
drafts; a closed connection alone identifies no token/memory cause.

### Conversations and response settings

Each conversation keeps its own draft and response settings. Use the sidebar to
switch chats, create a new one, or rename, copy and delete through a row's actions
menu. Conversations are ordered by most recent update—creating or branching a
chat, sending or receiving messages, editing a draft or confirming a rename moves
that conversation to the top, while viewing a chat alone preserves order. Deleting
the last chat creates an empty one. Creation and branching have no count cap; the
encrypted workspace still has an 8 MiB saving budget and per-conversation message
safeguards.

Drag the sidebar's inner edge to resize it. Its toggle or **Ctrl+Shift+B** hides
and reopens it. Narrow windows use a drawer that closes on selection, backdrop
click or Escape. Width and docked visibility are saved separately from chats.

**Search conversations** filters titles and visible message bodies by Unicode
case-insensitive substring, excluding reasoning and drafts. Filtering preserves
the selected chat and draft. Clear or Escape in the focused field clears the
query before dismissing the drawer or stopping generation. New conversations and
branches clear it; the query is not saved. Selecting a result opens Find in that
chat. A title-only match can have no matching message body.

Only one response runs at a time. While it generates, you can draft, browse or
create another conversation. Enter cannot queue a second request. Other chats show
the background-response notice below the composer and keep **Send** disabled with
hover text explaining why; select the sidebar row with the response indicator to
return, where **Stop** controls generation.
Completion, rejection and Stop preserve newer drafts. The generating chat cannot
be deleted until it settles. Switching conversations stops speech and never starts
playback for a hidden response.

| Control | Action |
| --- | --- |
| **Enter / Shift+Enter** | Send when ready / insert a newline. |
| **Ctrl+F** | Open or focus Find for visible message bodies; excludes reasoning. |
| **F3 / Shift+F3** | Next / previous Find match; Enter/Shift+Enter does the same while Find is focused. |
| **Close find / Escape** | Close Find and clear its highlights. A further Escape stops generation in the responding chat, or speech, when no popup or dialog owns it. |
| **Latest / down arrow** | Return to the newest message. |
| Message **Copy** | Copy exact source text, including Markdown. Assistant responses render supported Markdown natively; selecting text copies its displayed form. Generated links remain inert, HTML stays literal and code never executes. |
| **Edit and resend / Regenerate** | Create and send a branch using the verified history prefix, preserving the original chat and draft. |
| **Branch from here** | Create a branch without sending. A selected user message becomes the new draft. |
| **Continue response** | Send an explicit continuation for the latest answer in context, preserving the current draft. Appears directly beneath the latest interrupted or reply-capped answer, and in the latest answer's message menu. |
| **Retry response** | Retry the identified failed prompt using its existing message card, preserving the composer and cursor. For an interrupted or reply-capped answer, retry its original prompt in a new branch. |
| Message **Reload model** | After teardown completes, reload the model without sending. Select Continue response or Retry response when ready. |

Sidebar queries update Find without taking focus, and clearing the search box
hides Find across conversations. Editing or closing Find leaves
the sidebar filter intact. Iteration actions require verified message positions
and ordinary readiness/context checks; recovered messages without verified
positions remain copyable and searchable. A locally identified interrupted answer
can be used as context; intermediate Extra effort drafts cannot.

Assistant responses support headings, emphasis, strong text, strikethrough, code,
lists and task lists, quotes, simple text-column tables and thematic breaks.
Link labels and image alt text render without opening URLs or fetching images;
unsupported extensions stay literal. Find searches the original response and maps
matches to the rendered text. A match entirely within hidden syntax or a hidden
destination shows that message's source so every result remains visible. Message Copy, export,
recovery and model history keep the original response bytes.

**Continue response** and **Retry response** appear directly beneath an identified
interrupted or reply-length-capped answer, and **Retry response** appears beneath
an identified unanswered prompt (**Continue response** stays on the latest
incomplete answer in context). When a reply reaches the selected output cap and
**Auto-continue long responses** is enabled (default on in
**Settings → Response → Advanced response controls**), Swift seamlessly continues
within context capacity (up to 32 segments and `768 KiB` stitched text) inside one
continuous message card without raising a model alert, preserving your draft, cursor
and active read-aloud stream. In **Extra effort**, Draft, Review, Draft A, and
Synthesis stages also auto-continue while preserving stage status labels and initial
confidence (Plan and speculative Draft B stay single-pass). The worker adapts its
wire history to `PromptReuse`: keeping an append-only prefix when `PromptReuse` is
enabled (with a one-token thinking handoff when cognitive controls are active, and
automatic compaction near message/byte bounds), or coalescing segments into one
stitched assistant turn with `enable_thinking = false` when `PromptReuse` is disabled.
It preserves closing fences while stripping preambles, redundant opening fences,
ellipses, and overlaps, inserts safe SVG/Markdown block separators, enforces a sticky
context stepdown ceiling and multi-retry 429 backoff, and stops cleanly on
degeneration, repetition, byte, or context limits. If the response settles at a context,
segment, or repetition guard (or when auto-continue is disabled), the turn settles
cleanly with **Continue response** and **Retry response** available on its card. The
original prompt can also remain in the composer for editing; these controls preserve
whatever is currently in the composer. An unanswered prompt keeps its existing card when
retried. Starting a different message removes that prompt's retry control.
During model preparation or teardown, message footer controls stay disabled. After confirmed
teardown, the card first offers **Reload model**; reloading never sends a
message automatically. Once ready, select **Continue response** or **Retry response** explicitly.

**Settings** opens a native modal. Changes apply immediately; Done, Close or Escape
dismisses it and restores composer focus. An open selector consumes Escape first.
Background Send, Find and Stop shortcuts are blocked while the modal is open;
an existing response continues.

| Page | Scope and controls |
| --- | --- |
| **Response** | Selected conversation: Thinking, Extra effort and advanced reply/adapter controls. |
| **Voice** | Device-wide voice profile and read-aloud setup. |
| **Appearance** | Device-wide System/Light/Dark theme, reading size/width and reset. Windows high contrast takes precedence. |
| **Privacy** | Conversation saving and its persistent opt-out. |
| **Application** | Runtime information, updates and diagnostics. |

The composer's **Thinking** popup also offers Thinking and Extra effort. These
settings apply to the selected conversation and lock during generation. Escape
closes the popup; Enter cannot send the background draft.

| Response setting | Default and behavior |
| --- | --- |
| **Thinking** | Off. Enables reasoning on the next response and every Extra effort pass. |
| **Extra effort** | Off. Makes at most three sequential plan/draft/review calls. Stage labels and complete drafts stay visible; a truncated revision does not replace a complete draft. Quality gains remain unproven. |
| **Reply length** | 4,096 reasoning-inclusive tokens per segment. Advanced controls also offer 512/1,024/2,048, subject to exact context admission and the 64-token reserve, plus per-conversation **Auto-continue long responses** (on by default). |
| **Adapter strength** | 1.3 for the pinned adapter; advanced controls offer 0–2 in 0.1 steps. Zero disables its correction for that response. Effects on quality remain experimental. |

**Context:** estimates the next Send, including committed history and reasoning,
the trimmed draft, approximate framing, selected reply reservation and fixed
64-token reserve. Capacity stays pending until the broker reports it. Extra effort
estimates cover its first pass only; later generated working material is unknown.
Message iteration may use a different prompt. The ring and percentage are guidance,
not an exact token count or permission to send. Near estimated capacity, **Start
fresh** preserves the existing conversation and draft. Guidance never trims history,
changes reply limits or disables Send automatically.

Drafts accept up to 1,048,576 Unicode characters. Oversized edits reject as a whole.
The independent serialized request bound (1 MiB text-only, or 16 MiB when
multimodal PNG `image_url` data URLs are attached, up to 24 `image_url` parts
across history and the current turn) includes history and JSON escaping;
the broker also counts the exact prompt and reserves reply space. A recognized
input/context rejection keeps the model ready and restores the prompt (including
staged draft attachments when unedited) only to an
empty composer. Edit the draft, reduce the reply limit or start a conversation.
Other uncertain failures require explicit Retry; requests never replay
automatically. See the [broker error contract](broker-policy.md#native-client-completion-and-recovery)
and [storage limits](streaming-resources.md#native-chat-and-transcript).

### Optional recovery and preview

Chat automatically saves drafts,
response settings, voice description, transcript and exact completed history in
`DataDirectory/chat-recovery.dpapi`, rotating the preceding encrypted snapshot into
`DataDirectory/chat-recovery.backup.dpapi` on each save. User-scoped DPAPI encrypts the bounded 8 MiB
workspace; a file lock permits one writer per data folder. Structural conversation
changes (creating, switching, renaming, deleting, or undoing deletion) and prompt
submissions/commits flush immediately instead of waiting for the idle autosave timer.
If `chat-recovery.dpapi` cannot be decoded or fails strict schema checks on startup,
recovery automatically attempts tolerant salvage (preserving healthy conversations around
unknown future fields or isolated corrupt entries) and falls back to
`chat-recovery.backup.dpapi`; unreadable primary bytes are quarantined into
`DataDirectory/chat-recovery.preserved.dpapi` before replacement so nothing is silently
overwritten. Deleting a conversation retains the most recently deleted entry in session
memory for immediate **Undo** from the deletion notice or **Settings > Privacy**
(**Restore last deleted conversation**).
An interrupted reply with a locally identified prompt and visible answer is marked
**Interrupted** and retained as conversation context; a reply that reaches the
selected output cap without retaining a complete Extra effort draft is marked
**Max length**. Later prompts can reference it;
its message menu supports Continue response and Branch from here, and its visible
card footer offers Continue response (while it remains the latest turn) alongside
Retry response, which starts a new branch from the original prompt. Stop, failure
and recovery never automatically resend the original request. If no usable answer
exists, a locally identified prompt retains Retry response on its existing card.
Unbound trailing pairs enter history only
when saved completion state and the last answer identify the interruption;
ambiguous partial replies remain visible outside history.

Restore activates neither microphone nor playback.
In **Settings > Privacy**, disable **Save conversations on this device** to delete
all encrypted workspace copies (`chat-recovery.dpapi`, `chat-recovery.backup.dpapi` and
`chat-recovery.preserved.dpapi`), clear the in-session delete-undo buffer, and keep the
workspace open without saving. This choice survives restarts;
the locked `chat-recovery.lock` sentinel retains only the saving preference.
Enable the setting again to resume saving. When neither salvage nor backup can restore
an unreadable primary file, it is preserved with a warning until explicit saving replaces
it (quarantining the unreadable bytes to `chat-recovery.preserved.dpapi`).
Save failures identify the failed step and available Windows error code without
including conversation text or paths. Unsaved changes stay in the open window;
the next automatic save retries the latest workspace.
Keep the data folder private and outside Git: DPAPI does not isolate other
same-user processes, and deletion is neither secure erasure nor backup removal.

The native window separately remembers its normal size, position and maximized
state in `DataDirectory/chat-window.json`. This small file contains geometry only
and remains active when conversation saving is off. Closing while minimized keeps
the previous visible placement; Windows moves a wholly offscreen restored window
back onto the current monitor configuration. Invalid settings use the ordinary
default window. Preview neither reads nor writes these settings.

**Settings > Appearance** adjusts prose, code, thinking and composer text from
14–24 points and the reading column from 640–1,040 points, constrained by the
available window width. Interface controls keep their ordinary size. The default
window is 1,080×780 points and can shrink to 480×480 for split-screen use.
Appearance, sidebar width and docked visibility persist separately in the bounded
`DataDirectory/chat-appearance.json`; this file contains no conversation content
and remains active when conversation saving is off. Writes run on a coalescing
worker and flush on close. Preview neither reads nor writes these preferences.

Window placement, appearance, sidebar geometry and the device-wide voice profile
form the local user profile. A manual sidebar resize remains at the chosen width
after releasing the handle, hiding/reopening it and switching window layouts;
wide content cannot expand it again. The voice profile saves separately with
Windows user encryption in `DataDirectory/chat-profile.dpapi`, including when
conversation saving is off. Existing saved conversations supply the initial voice
preference when no separate profile exists. Response options remain specific to
each conversation and recover with that conversation. Preview leaves all profile
files untouched.

The app supports Windows high contrast, display scaling, labelled AccessKit
controls and selectable/copyable text. Full bidirectional editing and native-control
accessibility parity remain unqualified. Check layout, streaming selection,
resizing and keyboard navigation with a marked model-free preview:

```powershell
$previewTarget = Join-Path ([IO.Path]::GetTempPath()) ('Bonsai-Preview-' + [guid]::NewGuid().ToString('N'))
cargo build --locked --release --package bonsai-chat --target-dir $previewTarget
Start-Process -FilePath (Join-Path $previewTarget 'release/bonsai-chat.exe') -ArgumentList '--preview' -WorkingDirectory ([IO.Path]::GetTempPath())
```

Preview uses the same UI and sample content, without broker, credentials,
microphone or speech services. It establishes neither real-model nor audio behavior.

### Native renderer failures

If chat exits with code 101 and `chat.log` records egui-wgpu's
`Failed to create staging buffer for index data` (or vertex data), the native
window's GPU upload failed. A sufficient destination-buffer capacity does not
establish a working staging allocation or device. The error alone identifies
neither the inference runtime nor the underlying driver failure. New launches
record the selected graphics adapter/backend and any device-lost reason in the
same retained stderr evidence.

The native UI supports DX12, Vulkan and OpenGL/GLES through wgpu. After rebuilding
the maintenance executable, select one explicitly with
`bonsai-tools chat --graphics-backend dx12` or
`./scripts/Start-Chat.ps1 -GraphicsBackend dx12`. Accepted values are `dx12`,
`vulkan` and `gl`. The option overrides `WGPU_BACKEND` only for the chat child;
omitting it preserves the inherited setting and upstream adapter selection.
The deferred request retains the requested option, while `chat.log` records
the actual selected adapter/backend. This selects only the window renderer;
it does not enable NPU inference or change model selection.

There is no automatic relaunch or request replay. A model-free `--preview` checks
the same renderer without loading a model; device diagnostics and their setup,
comparison and cleanup still share the five-minute owner-device budget.

### Speech setup and operation

The app prepares native ARM64 Qwen3-ASR 1.7B and Qwen3-TTS 1.7B
VoiceDesign/Base companions. Rust owns services, authentication, validation, WAV
processing and process ownership. TTS also performs Talker, acoustic prediction,
codec and speaker inference in Rust on the CPU; it requires no native speech
library or compiler at deployment. Qwen3-ASR retains its reviewed CPU C++ core.
The portable application's runtime dependencies are linked into its executables;
users do not install a separate Visual C++ speech runtime.
Swift's `native-q2` policy is separate. TTS NPU/GPU, ternary and new 48 kHz
artifacts retain independent gates. See the [TTS contract](../src/speech-tts/README.md).
The four pinned Q8_0 GGUF files total about 6.1 GiB under
`%LOCALAPPDATA%/SnapdragonBonsai/speech/native/` by default; ASR uses `qwen3-asr/<revision>/`, and TTS uses
`qwen-tts/<revision>/`. Downloads resume with exact size/SHA-256
verification. Background speech preparation fully verifies cached files and repairs
corrupt bytes before starting the services; each service independently hashes and
holds files before first load. Original snapshots/private runtimes are preserved.

Speech setup starts automatically after text preparation. Follow its progress in
**Settings > Voice** and select **Retry speech setup** after fixing a reported
network, storage or permissions problem. Verified downloads are reused; a speech
failure leaves text chat available. No microphone opens during setup, and speech
models load only when transcription or read-aloud is requested.

The microphone button beside Send starts input only after explicit action and
Windows `AppCapability` permission. Event-driven shared-mode WASAPI 16 kHz mono
PCM16 capture runs off the UI thread at above-normal priority with a 1-second
WASAPI buffer, releasing each locked capture packet before segmentation or
memory checks and waking immediately on Finish/Stop/Cancel. Capture streams
pause-aware 25–30 second mono 16 kHz WAV chunks into memory over a bounded
`Condvar`-signaled queue (`32` queued segments, subject to available RAM and
commit admission) to Qwen3-ASR 1.7B with language autodetection, skipping
all-zero digital-silence WAV segments. Click **Done** or the microphone again
to stop recording and release capture hardware immediately while any
already-captured segments finish transcribing.
There is no 1-minute or 25-second capture cutoff; recognized text enters the
composer as a draft for review and explicit Send, and stopping capture or model
readiness never sends it automatically. Live capture and ASR requests remain
sequential on one worker (silence packets feed the segmenter so pause detection
stays time-aligned). Cancel/Escape, permission revocation, Send, conversation
changes, read-aloud or closing cancel input and invalidate late results.
Missing/not-ready Qwen3-ASR or denied permission keeps capture off and exposes
setup guidance.

The **plus button** (`+`, accessible name **Add attachment**) at the composer's
lower left opens the native **Attachment options** popup with **Audio files**,
**Text files** and **Images and Videos**. **Audio files** stays greyed out with
a loading spinner and `Loading ASR…` alongside it until Qwen3-ASR is ready (or
`ASR unavailable` when disabled/unconfigured). When ASR is ready, choosing
**Audio files** — or pressing **Ctrl+V** while the composer has focus after
copying an audio file in Explorer — imports MP3, WAV, M4A, AAC, FLAC or WMA
subject to the installed Windows media decoders. Meanwhile, **Text files** and
**Images and Videos** remain active while Swift is still loading, attaching
selected files strictly as draft attachments on the active message (up to 8
attachments per message; readiness or import completion never auto-sends a draft
with attachments). Supported UTF-8 text attachments (`256 KiB` per file,
`512 KiB` total per message) format as fenced blocks on send; images
(WIC-normalized to `<= 1,280` px PNGs) and videos (up to `6` evenly spaced
Media Foundation keyframes at `<= 768` px PNGs, `64 MiB` source cap) decode
inside an isolated offline AppContainer `--attachment-import-worker` child and
appear as removable composer chips and transcript attachment cards with an
**Attachment preview** lightbox (including **Previous frame** / **Next frame**
stepping for video keyframes). **Send** stays disabled with a clear tooltip if
media attachments are staged on a text-only launch without vision (`mmproj`)
support. Audio import and conversion also run off the UI thread,
keep audio in memory and require no microphone permission. Select one audio file at a
time. Audio file size and total duration have no fixed cap; available physical memory
and commit govern buffer and transcript allocation. Decoding/recognition runs sequentially with at most one segment of lookahead.
Each request fits the 30-second ASR contract and prefers a quiet pause while
preserving every sample. Actual decoder EOF ends the import, not duration tags.
Failure preserves completed transcription. See the
[file-input contract](ui-architecture.md#speech-input-and-output) for segmentation,
memory admission and decoder teardown.

Import uses the unified `stream_input` Qwen3-ASR 1.7B transcription path alongside
live microphone input (joining live microphone segments with spaces and file
segments with newlines). Transcripts replace the composer selection or insert at
its cursor and remain in the draft for review, editing and explicit Send;
completion, model readiness or closing the transcript viewer never sends that
draft automatically.
A transcript that exceeds the chat prompt size stays complete in the separate
transcript view; it never truncates the recording or modifies the existing draft.
Both imported files and live microphone recordings share one compact single-row
composer strip with concise status, live elapsed time and audio activity meter
while recording, segment ranges (plus estimated total duration for files or
recorded length when finishing microphone capture), **Done**, **View**, and
**Cancel transcription** (`×`). A slim 3 px bar shows completed audio only while
file duration metadata or recorded microphone length supports it; it does not
predict remaining processing time. Cleanly inserted transcripts auto-dismiss the
strip for both microphone and files, while rejections and failures route cleanly
to the shared alert panel with **View transcript** and **Copy transcript** even
after microphone cleanup.
**View** opens a centered modal with read-only selectable scrolling text
and copy feedback; background shortcuts are blocked, and Escape closes the viewer.
**Copy** / **Copy transcript** also retains completed segments after failure or
cancellation.
Retained partial/oversized transcripts stay in session memory until **Dismiss audio status**
or a new live/file session replaces them. Cancelling the picker or failing a new
import preserves the previous transcript; copy it to keep it after closing the app.
Outside the viewer, Escape cancels import/transcription; conversation changes and
closing also cancel it and discard late results. Unsupported, empty or failed audio
leaves the existing draft intact.

Each completed response's header **speaker button** reads it independently,
including while a newer response generates. While speech loads or waits for audio,
the active button shows a spinner and remains available to cancel. Once audio
plays, it becomes **Stop**. Normal preparation, playback and explicit cancellation
do not open the error panel; only an observed failure does. After a failure,
**Settings > Voice** offers in-app speech setup repair. The app retains service
paths and failure categories in **Settings > Application > Diagnostics**;
request text, voice descriptions and server error bodies are excluded.
Selecting another response switches playback. Empty/streaming responses cannot
start manual playback. Only visible answer text is spoken, excluding reasoning.
Describe the **Voice profile** in **Settings > Voice**, for example "A warm,
low-pitched narrator with a calm pace and clear consonants." No preset or
reference recording is required.
The native library's [fixed voice conditioning](../src/speech-tts/README.md#voice-conditioning)
reuses one reference across segments and messages with the same profile.
Changing the profile creates a new reference; restarts regenerate it from the
same fixed inputs. This design does not guarantee perceived speaker identity.

**Read Aloud** is off by default per conversation. It sends
visible answer deltas in bounded sentence/word chunks while Swift generates;
loading/synthesis can lag text. **Stop speech** or manual replay suppresses
automatic reading for that response; the next prompt re-enables it. Disabling the
checkbox stops automatic reading while preserving manual replay. Extra effort
reads visible stages and cancels queued audio on replacement. Conversation
switch or generation Stop cancels speech. Model failure cancels the active chat's
speech; a hidden response never interrupts manual playback in the visible chat. Saving retains the
checkbox without replay on restore. Working drafts and reasoning are excluded.

Owned speech uses separate Windows Jobs and mutual exclusion: read-aloud releases
Qwen3-ASR before TTS loads; microphone or file transcription releases TTS.
Live microphone streams queue `Transcribe` immediately once Windows capture
starts so Qwen3-ASR verification/loading overlaps capture; while waiting for
the first or subsequent live WAV chunks, the worker continues checking ASR
service health. It never uploads audio or runs recognition before each finalized
WAV segment validates, and an empty live recording (zero emitted segments)
grants no idle lease while cancellation or capture failure releases its owner.
Imported files still validate the first completed segment before an unprepared
model starts. After a complete non-empty input,
its verified model and session stay warm for at most 30 idle seconds, avoiding
another full-file verification and model load for the next recording or file.
Reuse rechecks authenticated readiness and owned listener identity; each request
resets native recognition state. Cancellation, failure, conversation changes,
read-aloud, idle expiry or shutdown releases the owner. Resource monitoring
continues during the lease. Submitting completed text alone preserves the lease.
Qwen3-TTS loads on demand after Swift startup, synthesizes sequential 256-character
segments with bounded streaming playback/prefetch and stays warm at most 30 idle
seconds after success. Stop, failure, transcription or shutdown releases it immediately;
resource monitoring continues while warm. Each service requires 9 GiB available,
a 5 GiB physical reserve and a 16 GiB Job commit ceiling. Swift retains its
selected context and memory admission with a 4 GiB host reserve; speech failure
preserves text chat and answers.
[Streaming resources](streaming-resources.md) owns queue, segmentation and playback bounds.

TTS automatically reserves two logical CPUs, with at least one inference thread;
`bonsai-tools chat --tts-threads 1` through `256` selects an explicit budget and zero restores
automatic sizing. More threads do not imply better throughput. Q8_0 remains the
default. Evaluate smaller Q4_K_M talkers with
the unchanged Q8 codec explicitly:

```powershell
bonsai-tools chat --data-directory $data --tts-quantization Q4_K_M
& $env:BONSAI_TOOLS_PATH speech-build --json (@{
    operation = 'models'; dataDirectory = $data; workingDirectory = [IO.Path]::GetTempPath()
    model = 'QwenTts'; ttsQuantization = 'Q4_K_M'; verifyOnly = $false; deferCachedVerification = $false
} | ConvertTo-Json -Depth 64 -Compress) | ConvertFrom-Json -AsHashtable
& $env:BONSAI_TOOLS_PATH speech-evaluation --json (@{ operation = 'host-plan'; repetitions = 2 } | ConvertTo-Json -Depth 64 -Compress) | ConvertFrom-Json -AsHashtable
```

Each immutable profile is verified before loading. Actual evaluation belongs to
the main-only TTS workflow; [speech memory](performance-expectations.md#q4-speech-resource-comparison) defines paired
fresh/warm resource and listening review. Q4 is not qualified as equivalent to Q8;
streaming, prefetch and warm reuse alone establish no throughput or peak-memory gain.

For external services, pass `bonsai-tools chat --canary-key-file C:\Speech\canary.key`
and/or `--tts-key-file C:\Speech\qwen-tts.key`. Default ports 8766/8767 must differ from
each other and chat ports. Key-only services remain externally owned and trigger
no unused provisioning/builds. Authenticated capabilities are checked; TTS requires
`consistent_voice: true` and can use complete-WAV playback without streaming.
No substitute recognizer or Windows voice is used. Idle controls expose missing
setup guidance. See [Qwen3-ASR](../tools/canary-asr/README.md) and
[Qwen](../tools/qwen-tts/README.md) for protocols. Native smoke checks establish a
working path, not full audio quality, latency or daily-use qualification.

### Source launch, caches and runtime selection

This section covers contributor tooling. ASR builds require the pinned Rust
compiler, Visual Studio 18 ARM64 C++ tools and Windows SDK. TTS builds through
Cargo without GGML, CMake or external native source provisioning. These build tools
are not required on a machine running the portable executable. Pinned LLVM
ARM64 compiler archives and all outputs stay outside Git; only child compiler settings
change. Downloads use the shared native Rust HTTPS client with Windows Schannel,
HTTPS-only redirects and resumable verified partials; LLVM extraction uses
`System32/tar.exe`. Downloads require no separately installed curl executable.

For model-only inspection, `bonsai-tools chat --speech-models-only` returns verified
artifact paths without building or launching companions. `speech-build` with
`operation: "models"` and `model: "QwenAsr"` or `"QwenTts"` selects one engine.
The legacy `"Canary"` selector, `CanaryModelPath` result and `--canary-*` connection
options name Qwen3-ASR. The explicit `provision` operation `speech-reference`
downloads only the original Qwen TTS reference snapshot, which the app does not use.
`--no-tts` skips automatic TTS preparation; `--no-speech-models` skips all automatic
speech preparation. `--asr-path PATH` and `--tts-path PATH` select built executables;
services still verify their models.

`bonsai-tools chat` directly opens the native application; an owned `chat-prepare`
worker runs after the first UI tick. Rust owns options, speech setup, builds,
credentials, per-user admission and teardown. The maintenance executable can be
selected from a trusted hosted artifact or built once with the commands above;
when `-ToolPath` and `BONSAI_TOOLS_PATH` are omitted, `Start-Chat.ps1` builds or
reuses the maintenance executable automatically and forwards to `bonsai-tools chat`
(passing `-ToolPath` or `BONSAI_TOOLS_PATH` skips Cargo). There is no
source-bootstrap script or PowerShell module dependency. Direct `bonsai-tools chat`
launches (and unchanged builds) call the executable without running Cargo. The JSON
`chat-launch` command remains available for automation.

Native commands observe and retain the caller's PID and creation identity before
supervised work; explicit caller identities remain supported. Caller loss stops
owned work, and native Jobs retain descendant cleanup. Source builds publish
checked immutable snapshots when requested through `source-build`.

Chat/broker outputs use `DataDirectory/build/chat/`; companions use
`DataDirectory/build/native-speech/`. Source/build fingerprints and SHA-256 executable
receipts skip Cargo, LLVM checks and VS setup when unchanged.
Speech receipts/output additionally bind CPU registry identity, Windows kernel
and OS processor-feature observations: moving X1 data to X2 rebuilds native
objects and CMake ISA probes. Missing mandatory host facts reject reuse/build.
Source, embedded/configuration pins, locks, local dependencies, build environment
or executable changes invalidate receipts; unknown embedded inputs disable reuse.
Unrepresentable native environment names, build-affecting values or fingerprinted
paths disable reuse instead of hashing lossy replacement text. Supported Unicode
inputs keep their exact spelling, including canonically equivalent sequences.
Documentation and CI changes alone do not rebuild Rust. Cargo's
content freshness handles preserved timestamps. Each variant has an atomic receipt,
and short labels protect MSVC path space. Build locks protect cleanup of abandoned
receipt temporaries, including obsolete identities. Compiler preparation removes
abandoned compiler extraction arenas under its namespace lock. Valid build variants
remain reusable. The former TTS source ZIP staging and source-cache paths are removed;
original Qwen/GGML source identities remain attribution data.
A version probe is reused only for the executable digest checked during that launch.

Root `.worktrees/` storage is excluded from the automatic source inventory, so
unrelated worker checkouts cannot delay launch or invalidate these receipts.
Explicit embedded files there still enter the fingerprint; Cargo path dependencies
there disable receipt reuse rather than treating untracked dependencies as stable.

Build cancellation, owner exit or crash closes its Windows Job and waits for
descendants before releasing the build lock. Writes complete before source/receipt
publication. Corrupt completed partials are preserved during one fresh attempt;
successful publication removes that attempt's quarantine and redundant partial.
Session credentials and diagnostics stay fresh. `--force-build` repeats Cargo/native
preparation, including after external compiler/cache changes. Absolute `--chat-path`
and `--broker-path` must select matching current builds. Unique system-temp lanes retain `source-build-*.log` and `chat.log`.

One user-wide exclusive `%LOCALAPPDATA%/SnapdragonBonsai/chat.lock` covers preparation
through app exit, including launches from other checkouts/packages/data/ports.
If another running instance is proven to be a strictly older version, the newer
launcher terminates that older process tree, waits for exit, and takes over
admission; same-version, newer, or unidentifiable holders keep the existing
instance and report already starting/running. The empty sentinel persists
after release; `--speech-models-only` is independent. Direct `bonsai-tools chat`
and installed-package launches retain native admission. Installed launches use [package verification](chat-packages.md#launch-without-a-checkout).

### Runtime selection

| Runtime/model | Source and installed launch options | Boundary |
| --- | --- | --- |
| Native Rust Prism 0.1.34, original Swift PQ2 | Development default; optional explicit `--native-engine --use-original-pq2`; pinned adapter enabled | Eight CPU row workers on Snapdragon X1/X2 (four when unknown), adapter scale 1.3, `calibrated-cow` admission, K4/V4 cache and supported X2 resident `native-q2` acceleration. Exact artifact/readiness checks remain mandatory; full daily-use qualification is pending. |
| Native Rust Prism 0.1.34, current-weight PTQ1 export | `--use-repacked-ptq1`, optionally `--native-engine` | Experimental opt-in; separate [PTQ1 qualification](swift-memory.md#current-weight-ptq1-option) remains pending. Missing/changed bytes reject. |
| Publisher Prism CPU, original Swift PQ2 | `--publisher-engine`, optionally `--use-original-pq2` | Manual rollback with the same pinned adapter and response scale; no automatic fallback. |
| Publisher Prism CPU, current-weight PTQ1 export | `--publisher-engine --use-repacked-ptq1` | Same adapter opt-out/scale. No older publisher PTQ1 substitution. |

`--no-abliterate-lora` (direct app `--no-abliterate-lora`) omits the adapter and disables
its control. Launch prepares the selected pinned runtime automatically, including
an explicitly selected publisher rollback. No prior runtime-provisioning command
is required. Keep the same model, adapter and data-directory options when changing
an explicit engine selection.

For multimodal context (`Images and Videos`), Swift setup also prepares and
verifies `config/swift-mmproj.lock.json` (`Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf`,
`629,246,976` bytes), reserving `768 MiB` in memory planning (`--no-mmproj-offload`,
`1,024` default max image tokens) unless disabled with `--no-mmproj` (PowerShell
`-NoMmproj`, installed JSON `NoMmproj: true`) or automatically suppressed when
`--spec-type suffix` is selected. `--publisher-engine` and pinned
native Rust `0.1.34` activate `Input modalities: text, image` when the vision
reserve fits, and `--no-mmproj` disables the projector.

Engine options are mutually exclusive. Installed launches retain
`NativeEngine: false` for publisher rollback and `NativeEngine: true` for explicit
Rust selection; omitting it selects the current development default.

The owner selects [TurboQuant-inspired K4/V4 (`rsq4`)](quantized-kv.md) as the
development default in new Swift runtime source. Runner activates that default
only for the exact reviewed runtime source after published-bundle verification
and repinning. The 0.1.34 development pin retains it. This selection supplies no
measured CPU or cache benefit. Trusted
source launches accept `--kv-cache f16|rsq4|rsq4k3v`
(`-KvCache F16|Rsq4|Rsq4K3V` through `Start-Chat.ps1`); installed-launch JSON uses
`KvCache: "f16"`, `"rsq4"` or `"rsq4k3v"`.
Omission follows the pinned runtime's reviewed default. Explicit `rsq4` rejects
an unsupported pin before starting inference. Publisher/reference launches reject
this native cache selection. Choose `f16` on a fresh launch for comparison or
recovery; retry preserves the cache, and client requests cannot change it.
Cache readiness includes the expected numerical graph identity. The development
choice accepts approximation and pending measured quality/memory qualification;
context and process admission follow the selected-cache memory planner.
Trusted native `--placement cpu` (installed JSON `Placement: "cpu"`,
PowerShell `-Placement cpu`) skips accelerator initialization with the reviewed
0.1.34 pin and survives setup and Retry. Readiness must report both CPU placement
and CPU projection execution. Omission or `auto` retains automatic placement;
this selection does not reduce the conservative memory allowance.

On the `0.1.34` pin, native source/installed/broker launches also expose
`--require-broker-pipe` (`-RequireBrokerPipe` / `RequireBrokerPipe`),
`--cpu-family x1|x2` (`-CpuFamily`), `--prompt-reuse disabled|latest|prompt-end-and-latest`
(`-PromptReuse`), `--prompt-reuse-checkpoints 1..=8` (`-PromptReuseCheckpoints`),
`--prompt-reuse-checkpoint-bytes` (`-PromptReuseCheckpointBytes`),
`--cpu-prefill-tokens 8|16|32` (`-CpuPrefillTokens`), `--cpu-prefill-gdn sequential|wy-f32`
(`-CpuPrefillGdn`, `wy-f32` supports `f16` and rotated-KV profiles on `0.1.34`, cannot combine with speculation),
`--spec-type none|suffix` (`-SpecType`, `suffix` requires `--cpu-prefill-tokens` and
suppresses optional `mmproj`), `--draft-max 1..=8` (`-DraftMax`), opt-in Vulkan/composite placement (`--placement vulkan`, `--placement composite`), opt-in `--hexagon-arena-cache`, and multi-rank LoRA adapters.

The prepared `rsq4k3v` capacity option rejects the current pin. Activation requires
a separate exact-source review of K4/V3 with the complete
[memory-selected context contract](swift-memory.md#memory-selected-serving-context).

A publisher startup diagnostic of `process=exited-0xC0000142` means Windows failed
runtime initialization. **Retry model** repeats the selected runtime; it does not
switch to Rust. Close the window and relaunch with `--native-engine` to select Rust
explicitly; the launcher prepares its pinned runtime. Retain the same data directory,
model and adapter options;
`--native-engine` alone keeps original PQ2 and the approved adapter selected.

Use `bonsai-tools chat --native-engine --use-original-pq2` to select the pinned
original Swift weights explicitly. `--use-original-pq2` and `--use-repacked-ptq1`
are mutually exclusive in the launcher, native app and broker. The thin
`Start-Chat.ps1` facade forwards `-UseOriginalPq2` or `-UseRepackedPtq1` to the
same Rust policy. Installed launches use `UseRepackedPtq1: false` for original
PQ2. Explicit selection survives deferred startup and retry without relying on
an omitted representation option; artifact failure never switches representation.
Original PQ2 and adapter scale 1.3 remain the defaults. The engine selection is
independent of the weight selection; current-release device rollback still
requires qualification.

Native Rust defaults to eight row workers on Snapdragon X1/X2 (four when host
family is unknown) using the reviewed 0.1.34 implementation. `--native-row-workers 1` explicitly selects one worker. Publisher/reference
launches default to one and reject four; no request can override this private launch setting.
Worker arithmetic, complete-state parity, application startup/streaming and
complete-answer latency require their own qualification. Keep the same model,
adapter and resource limits when comparing.

The [full runtime-promotion policy](native-rust-engine.md#default-runtime-promotion)
remains unchanged and independent of this Rust/PQ2 development choice. Thinking
uses the same setting across engines; native quality, throughput and daily-service
qualification remain pending. Native HTTP remains numeric loopback
with the [broker's strict public subset](broker-policy.md).

`--frontend-port`/`--backend-port` select distinct local ports. Launch prepares the
compiled Swift model, selected adapter and runtime automatically before broker
handoff. Setup progress, safe Pause/Retry and separate speech retry need no shell
commands. Explicit PTQ1 still requires its reviewed export and cannot trigger a
PQ2 fallback. Keep credentials and complete
evidence directories private.

## X1/X2 configuration boundary

Retained inventories cover Snapdragon X2 Elite Extreme X2E94100 and a 32 GB
X Elite X1E-78-100; see [device evidence](cpu-kernels.md#x2-cpu-thread-screen).
The Rust/PQ2 development policy can use resident `native-q2` acceleration on X2;
X1 Hexagon/Adreno acceleration needs independent qualification. Shared CPU
work reductions may use [X2 benefit with an X1 applicability review](cpu-kernels.md#cross-generation-cpu-promotion)
for common deployment without an X1 benchmark. This fixed policy is separate
from qualified automatic profile selection.
[Hardware profiles](hardware-capabilities.md#automatic-profile-selection)
defines qualification for device/workload/objective selection, phase
placement, live-budget admission and CPU fallback/refusal. SKU names and TOPS
never authorize acceleration; [PLAN.md](../PLAN.md) owns pending work.

## Inventory and provisioning

These are contributor inspection and artifact-tool API examples. Ordinary app
launch performs its own setup; users do not run this section before opening Swift.

Use an absolute local data directory outside Git on a hard-link-capable filesystem
such as NTFS; junctions/device paths reject. The default folder is
`%LOCALAPPDATA%\SnapdragonBonsai`, separate from the `SnapdragonBonsaiRunner` checkout;
launching with that default folder automatically migrates persistent data
(conversations, preferences, models, speech, adapters, downloads and updates)
from legacy `%LOCALAPPDATA%\SwiftBonsai2`, clears transient `build`, `staging` and
`application-bundles` caches, and removes the old directory once empty.

```powershell
bonsai-tools doctor --json '{}'
# Optional existing data directory and new report file:
bonsai-tools doctor --json '{"dataPath":"D:\\BonsaiData","outputPath":"D:\\Reports\\doctor.json"}'

$data = Join-Path $env:LOCALAPPDATA 'SnapdragonBonsai'
bonsai-tools provision --json (@{ operation = 'engine'; dataDirectory = $data } | ConvertTo-Json -Compress)
bonsai-tools provision --json (@{ operation = 'model'; dataDirectory = $data } | ConvertTo-Json -Compress)
bonsai-tools provision --json (@{ operation = 'engine'; dataDirectory = $data; verifyOnly = $true } | ConvertTo-Json -Compress)
bonsai-tools provision --json (@{ operation = 'model'; dataDirectory = $data; verifyOnly = $true } | ConvertTo-Json -Compress)
```

These defaults provision the Qwen reference lock: about 13.15 GB of model data
and a 12.78 MB CPU runtime archive. To provision Swift instead, add
`lockPath = (Join-Path $PWD 'config/swift-assessment.lock.json')` to both requests.
Neither path downloads fallback, projector or full-precision weights.

Model bytes live under `models/<revision>/`, archives under `downloads/`, and
installed runtimes under `runtime/<commit>/`. Native downloads resume immutable URLs
through the shared Rust HTTPS client and per-artifact synchronization lock.
Every request and redirect requires a credential-free HTTPS URL; artifact requests
follow at most ten redirects within the caller's existing aggregate deadline.
The client requests identity encoding, streams bounded buffers into an exclusively
owned partial, and validates resumed `Content-Range` and response lengths against
the locked total before appending. A server that ignores Range can restart from
its full response only after safely truncating that same owned partial. Network
resolution and connection each have a five-second limit. Artifact header and
individual read/write waits allow up to 60 seconds without restarting the aggregate
deadline. The caller polls cancellation and that deadline every 50 ms, shuts down
the client's sockets when either fires, and joins the scoped HTTP worker before
returning. Resolution and connection already in progress retain their shorter
limits; no HTTP worker is detached. Windows uses Schannel and the system trust store.
The verified partial remains open with writes/deletion denied through same-volume
hard-link publication, which cannot overwrite a destination. Invalid complete
partials are quarantined before one fresh retry; a second digest failure stops.
Cancellation and deadlines stop the complete owned transfer. Failed transfers and
publication retain recovery bytes. A verified final artifact permits cleanup of its
redundant partial under the download lock; persistent lock sentinels stay in place.
Verified Prism Inference downloads also remove superseded `prism-inference`
archives, partials and idle download locks, and verified installations remove
superseded `inference/<commit>/` revisions whose contents match the admitted
runtime inventory. Automatic runtime repair removes recognized invalid backups
only after the selected installation verifies, preserving unknown layouts,
publisher rollback selections and active locks. Failed current-attempt extraction files are removed
after local handles close; the pinned archive and original error remain available
for diagnosis. Cleanup failures identify the retained stage and preserve both
errors. The low-level `stage_runtime` API retains its explicit inspection contract;
automatic provisioning uses `stage_runtime_cleaned`. Provisioning never substitutes
another model/runtime.

`bonsai-artifacts` shares ZIP, SHA-256, installed-file and PE checks between the
broker and maintenance. Extraction rejects unsafe or duplicate paths and excessive
expansion. Runtime verification compares installed files to the verified archive,
ARM64 PE architecture and reported build identity. Guards deny write/delete access
to the archive, verified files and ancestors through bounded version/help probes.
CPU and paired completion re-verify and hold fresh guards through execution;
GGUF inspection/export holds its source and validates output before publication.
Provisioning invokes a trusted maintenance executable directly and never builds it.
Receipts cannot transfer live file ownership, prove parser isolation or attest
source-to-binary provenance. See the API contracts for
[bounded native downloads](../tools/bonsai/src/startup_download.rs),
[PE images](https://learn.microsoft.com/en-us/windows/win32/debug/pe-format),
[exclusive creation](https://doc.rust-lang.org/std/fs/struct.OpenOptions.html#method.create_new)
and [hard links](https://learn.microsoft.com/en-us/windows/win32/fileio/hard-links-and-junctions).

Doctor marks unavailable facts when inventory queries are denied. Reports include
local paths; review them before sharing.

For bounded GGUF v3 metadata inspection after full size/SHA-256 verification:

```powershell
$inference = bonsai-tools provision --json (@{ operation = 'inference'; dataDirectory = $data } | ConvertTo-Json -Compress) | ConvertFrom-Json
$request = Join-Path $data 'inspect-request.json'
@{ operation = 'inspect'; modelPath = (Join-Path $data 'models/4ca720788d1e01f1bff70c033e0d0028fd02e502/Qwen3.8-27B-UD-Q3_K_XL.gguf'); ggufToolPath = $inference.Gguf } |
    ConvertTo-Json | Set-Content -LiteralPath $request -Encoding utf8NoBOM
bonsai-tools gguf --request $request
```

The [GGUF tool](https://github.com/symbiogenesis/prism-inference/blob/main/tools/gguf/README.md) also supports explicit Prism census and
streaming PQ2-to-PTQ1 export. The trusted prebuilt `bonsai-tools.exe` selected
during setup supplies the [native `gguf` command](../tools/bonsai/README.md), which
owns artifact defaults, policy and complete-process deadlines. `ggufToolPath`
selects an explicit trusted GGUF executable; otherwise Rust verifies the installed
pinned inference release without compiling or downloading.
Metadata inspection skips tensor payloads; census and export read them.

## Bounded CPU load/decode check

Run the trusted prebuilt maintenance executable directly:

```text
bonsai-tools cpu-check --request C:\Evidence\cpu-check.json
```

```json
{"dataDirectory":"C:\\BonsaiData","profile":"swift-pq2-assessment","checkOnly":true,"useAbliterateLora":false,"useRepackedPtq1":false}
```

Set `checkOnly` to `false` for one bounded load/decode check. The default profile
is `reference-cpu`; Swift options require `swift-pq2-assessment`. Provision the
selected runtime, model and optional adapter first. Select one workload within
the shared owner-device budget.

`checkOnly: true` reports admission without starting a model. Execution uses in-process
`llama-completion`, a 16-token cap, 8K context, FP16 K/V, F32 recurrent/convolution
state, no prompt-cache reuse and a 180-second model deadline. One 240-second
aggregate allowance includes setup, artifact verification and owned cleanup. Swift uses batch
128/microbatch 64. The embedded template's
thinking behavior is requested explicitly with `--reasoning on` and
`--reasoning-effort xhigh`, alongside the publisher sampler. No system-only
preamble is injected: Swift's verified template rejects it. This check preserves
that template and does not qualify another chat profile. It is not a
finished-answer quality check; see
[inference defaults](inference-defaults.md) for the pinned completion renderer's
template-argument limitation. Modern `llama-cli` starts a server and is not used
here.

| Profile | Service allowance | Required available RAM, including 4 GiB reserve |
| --- | --- | --- |
| `reference-cpu` (default Qwen) | 18 GiB | 22 GiB |
| `swift-pq2-assessment` | 11.5 GiB | 15.5 GiB |

Admission fails closed without closing other applications. The packaged
[maintenance tool](../tools/bonsai/README.md) owns the process in a kill-on-close
Windows Job from creation, with a job-wide commit cap, one-process limit and no
breakaway. It monitors process memory, available physical memory, parent liveness,
deadlines and output bounds. A Job commit cap does not cover every resident
file-backed mapping, so the physical-memory watchdog remains necessary. Reported
Job peaks can include denied allocations; these diagnostics are not performance
or peak-memory acceptance.

Select a trusted prebuilt Windows ARM64 `bonsai-tools` executable from the evaluated
main revision and invoke that executable directly (the examples select it through
`BONSAI_TOOLS_PATH`). Prepare the executable before the device allowance begins.
Model-free planning never starts inference.

Swift and LoRA load/decode success does not establish finished-answer quality,
throughput, numerical basis or refusal behavior. The approved standard LoRA
requires [paired same-backend TPS and quality gates](swift-lora.md#standard-profile-qualification).

## Prepare the server policy

```text
bonsai-tools server-plan --request C:\Evidence\server-plan.json
```

```json
{"dataDirectory":"C:\\BonsaiData","port":8080,"verification":"none"}
```

Native policy planning creates no model/key storage, inference process or listener.
Set `verification` to `runtime` for bounded installed-runtime version/help probes,
or `artifacts` to additionally verify the existing model. These operations never
download or load a model. Rust rejects unknown options, unsafe/network paths and
inherited runtime overrides, including `AIP_*`/`MTMD_*`, and checks every planned
switch against the verified server help. Environment values stay in the parent.

The planned arguments select numeric loopback, one 8K FP16 CPU slot, a private
key-file path, no host tools/MCP/UI, no reuse/speculation and the reference sampler.
Help checks establish switch availability, not option enforcement. Native server
Host/Origin checks, control routes, per-request overrides and total duration need
the broker policy; an offline flag is not OS egress denial. The Rust
preflight remains launch-disabled even though the separate development broker
implements authentication, request bounds and lifecycle controls.

## Explicit development broker

The [broker contract](broker-policy.md) defines authentication, exact counting,
HTTP bounds and cancellation: one active request, zero through eight waiting,
30-second queue wait and no total generation-time limit. Intake, connection and
write operations retain their individual deadlines. Keep the sending side open
until completion. Interrupted generation closes admission permanently; recovery
requires explicit backend teardown/relaunch.

Build from an external native working directory:

```powershell
$repo = (Get-Location).Path
$scratch = Join-Path ([IO.Path]::GetTempPath()) ('SwiftBonsai-Broker-' + [guid]::NewGuid().ToString('N'))
[void][IO.Directory]::CreateDirectory($scratch)
$previous = [Environment]::CurrentDirectory
Push-Location $scratch
try {
    [Environment]::CurrentDirectory = $scratch
    cargo +nightly-2026-11-29-aarch64-pc-windows-msvc build --locked --release --manifest-path (Join-Path $repo 'src/broker/Cargo.toml') --target-dir (Join-Path $scratch 'build')
    if ($LASTEXITCODE) { throw 'Broker build failed.' }
} finally {
    [Environment]::CurrentDirectory = $previous
    Pop-Location
}
$broker = Join-Path $scratch 'build/release/bonsai-broker.exe'
```

### Connect an existing development backend

Create fresh protected keys under an existing owner-controlled external parent:

```powershell
$keys = & $env:BONSAI_TOOLS_PATH credentials --json (@{ parentDirectory = $data } | ConvertTo-Json -Depth 64 -Compress) | ConvertFrom-Json -AsHashtable
```

Configure the separate backend to use `$keys.BackendKeyFile`, then run the broker
from the external native working directory:

```powershell
$previous = [Environment]::CurrentDirectory
Push-Location $scratch
try {
    [Environment]::CurrentDirectory = $scratch
    & $broker --development --allow-unverified-key-files `
        --frontend-port 5173 --backend-port 8081 `
        --frontend-key-file $keys.FrontendKeyFile --backend-key-file $keys.BackendKeyFile --max-waiting 2
} finally {
    [Environment]::CurrentDirectory = $previous
    Pop-Location
}
```

This mode binds only `127.0.0.1`; frontend port zero requests an OS-assigned port.
It requires both opt-ins because it does not verify key ACLs, ancestor ownership
or backend process identity. The helper returns paths only and creates distinct
64-byte lowercase-hex credentials with protected owner/LocalSystem ACLs. Keys and
partial private directories remain for inspection. Same-user processes and the
parent-directory owner remain within the trust boundary. No UI route is supplied.

### Owned Windows development backend

The launcher defaults to the compiled-in Qwen `reference-cpu` pins; Swift and
its pinned adapter require the explicit selections below. Selecting the Swift
profile defaults to Rust with four row workers; add `--publisher-engine` for
publisher comparison/rollback. It performs no download
and accepts no arbitrary arguments. Use existing external data/evidence directories:

```powershell
$previous = [Environment]::CurrentDirectory
Push-Location $scratch
try {
    [Environment]::CurrentDirectory = $scratch
    & $broker --launch-development --allow-unisolated-backend `
        --data-directory $data --evidence-parent ([IO.Path]::GetTempPath()) `
        --frontend-port 5173 --backend-port 8081 --max-waiting 2
} finally {
    [Environment]::CurrentDirectory = $previous
    Pop-Location
}
```

Append `--check-only` for read-only artifact/policy verification and memory
admission reporting, without credentials, a listener or a process.

Pass `--profile swift-pq2-assessment` for Swift's original PQ2 model, provisioned
with `config/swift-assessment.lock.json`. Provision the native runtime with
`provision` operation `inference`; publisher rollback instead uses operation
`engine` with the Swift lock, as shown in [runtime selection](#runtime-selection).
Publisher Swift uses batch/microbatch 128/64. Native Prism 0.1.34 and publisher
Swift select context and the Job/admission budget from available memory under the
[context policy](swift-memory.md#memory-selected-serving-context). The native planner
charges the selected cache and sequential scratch, retaining the 4 GiB host reserve
and startup margin. The separate [CPU load/decode check](#bounded-cpu-loaddecode-check)
uses a fixed 8K context and its own budget.
Add `--use-abliterate-lora` for the pinned adapter and per-request scale (default
1.3); the native UI requests it automatically, while direct broker launches omit it.
Publisher Prism and the pinned native Rust service both accept the approved adapter with PQ2 or explicit
`--use-repacked-ptq1`; native Rust verifies representation and adapter readiness.
The [runtime-selection table](#runtime-selection) lists app options. Profile names
are exact; arbitrary adapters, models, runtimes and inference overrides reject.

The [launcher contract](broker-policy.md#owned-windows-development-launcher) owns
retained artifact handles, fresh protected credentials/evidence, health/authentication
and listener-PID checks, memory guards and whole-Job teardown. Reference uses an
18 GiB Job cap/22 GiB admission with the same 4 GiB physical reserve. Startup,
guard or backend failure, Ctrl-C, closed generation admission and owner loss all
stop the Job; every backend connection rechecks listener identity.

The printed evidence directory contains `frontend.key`, `backend.key` and technical
logs. A client may read `frontend.key`; never share either key or the whole
directory. This example explicitly retains caller authority. The native UI instead requires
[sandboxing](sandboxing.md); broker-only/same-user bypass prevention and actual-model
daily acceptance remain unqualified.

## Inference runtimes and source builds

### Provision a native Rust Swift backend

Provision the independently released
[Prism Inference](https://github.com/symbiogenesis/prism-inference) Windows ARM64
executables, then select the Swift profile in the owned launcher. Its engine
default is Rust; the explicit `--native-engine` option remains accepted.
This is a prebuilt-runtime launch, not a source build. Use `$broker` and `$scratch`
from [development broker setup](#explicit-development-broker), and the provisioned
Swift weights from [app setup](#native-chat-app):

```powershell
$inference = bonsai-tools provision --json (@{ operation = 'inference'; dataDirectory = $data } | ConvertTo-Json -Compress) | ConvertFrom-Json
bonsai-tools provision --json (@{ operation = 'inference'; dataDirectory = $data; verifyOnly = $true } | ConvertTo-Json -Compress)
$previous = [Environment]::CurrentDirectory
Push-Location $scratch
try {
    [Environment]::CurrentDirectory = $scratch
    & $broker --launch-development --allow-unisolated-backend `
        --profile swift-pq2-assessment --native-engine `
        --data-directory $data --evidence-parent ([IO.Path]::GetTempPath()) `
        --frontend-port 5173 --backend-port 8081 --max-waiting 2
} finally {
    [Environment]::CurrentDirectory = $previous
    Pop-Location
}
```

The [release lock](../config/prism-inference.lock.json) pins the source revision,
archive and every installed file by length and SHA-256. Provisioning checks the
ARM64 executable architecture and installs under
`inference/<commit>/aarch64-pc-windows-msvc/` in the external data directory.
Rust `provision` and the launcher consume these binaries without invoking
Cargo. Updating the runtime means reviewing a new release lock and provisioning
that release. For GGUF commands using a custom data directory, set
`BONSAI_DATA_DIRECTORY` to the same absolute path, or supply the native `gguf`
request's `dataDirectory` or explicit `ggufToolPath`.
The crates.io packages provide the Rust source distribution;
ordinary `cargo install` compiles that source.

Add `includeCapabilities: true` to the inference provisioning request for a bounded model-free probe
of the verified release. It checks the reported version/native target and the
shared H0 schema, retains archive/file guards through exit and returns external
verification evidence. Invoke a trusted prebuilt `bonsai-tools` directly; provisioning
does not build the maintenance tool. See the
[capability contract](hardware-capabilities.md#runtime-inventory).

Run from an external native working directory. The selection accepts only the
original Swift model or explicit verified current-weight PTQ1 export and the verified
release. The exact approved adapter is optional; arbitrary models/adapters and backend
overrides are unsupported.
It retains the executable against replacement, fixes seed 42 and requires matching
native identity before frontend readiness. The selected context and Job/admission
budget, 4 GiB watchdog, protected keys and listener checks apply. Interrupted generation
closes admission and stops the backend; relaunch creates a fresh owned instance.

The [runtime contract](native-rust-engine.md) defines the pinned release's supported
loading, logits/state, tokenizer, sampler and recovery behavior;
[PLAN.md](../PLAN.md#runtime-and-correctness) owns pending qualification.
Private child protocol alone proves neither Job ownership nor same-user bypass
prevention.

### Prepare a runtime lock update

Runtime promotion uses checked prebuilt files from Prism's `main` Foundation
workflow. Review the exact source revision, all required run results and the
Windows ARM64 bundle receipt before generating a candidate. A receipt records
identities; it does not prove that the run passed or authorize publication.

Download the ARM64 bundle ZIP and receipt from that run, and the source ZIP from
`https://github.com/symbiogenesis/prism-inference/archive/<full-commit>.zip`,
into a new system-temp lane outside Git. Set `$reviewedVersion`, `$reviewedRevision`
and `$reviewedRunId` from the independently reviewed release and run, rather than
copying them from an unreviewed receipt:

```powershell
& $env:BONSAI_TOOLS_PATH inference-lock --json (@{
    receiptPath = Join-Path $lane "prism-inference-$reviewedVersion-aarch64-pc-windows-msvc.receipt.json"
    archivePath = Join-Path $lane "prism-inference-$reviewedVersion-aarch64-pc-windows-msvc.zip"
    sourceArchivePath = Join-Path $lane 'source.zip'
    sourceRevision = $reviewedRevision; version = $reviewedVersion
    runId = $reviewedRunId; runAttempt = 1
    outputPath = Join-Path $lane 'prism-inference.lock.candidate.json'
} | ConvertTo-Json -Depth 64 -Compress) | ConvertFrom-Json -AsHashtable
```

The command uses a trusted prebuilt `bonsai-tools` executable selected through
`BONSAI_TOOLS_PATH`; invoke it directly.
Production Rust provisioning still requires no Rust toolchain when using a prebuilt executable.
The review checks receipt identities, archive and individual file hashes,
the complete executable/license inventory, ARM64 PE headers and the source
archive's commit root, package versions and compiler pin. It writes a new
external candidate and retains `candidate.lock.json` and `verification.json` in
its verification directory. It verifies ZIP contents directly without extracting
the runtime, executing the reviewed binaries, building Prism source, publishing a
release or replacing the repository's lock.

Publication requires separate authorization under the session's repository
rules. After the exact checked bundle is available at the candidate's immutable
release URL, verify those downloaded bytes and review the candidate before
replacing `config/prism-inference.lock.json`. Rebuild the maintenance tool,
broker and native UI from that same checkout: all three embed the runtime pin.
Provision with the rebuilt tool's `provision` operation `inference`, then run the
required checks on the settled `main` revision. Preserve the previous runtime pin for
rollback. Packaging and hosted synthetic checks do not broaden the retained model/device evidence.

### Publisher Prism source build

Install Visual Studio 2026 native ARM64 C++ tools and CMake, or explicitly choose
the supported Visual Studio 2022 generator. The builder installs no toolchain.

```powershell
$doctor = bonsai-tools doctor --json '{}' | ConvertFrom-Json
$gitPath = ($doctor.Tools | Where-Object Name -eq Git).Path
$cmakePath = ($doctor.Tools | Where-Object Name -eq CMake).Path
& $env:BONSAI_TOOLS_PATH build-tools --json (@{ operation = 'engine'; repositoryRoot = $PWD.Path; dataDirectory = $data; gitPath = $gitPath; cmakePath = $cmakePath; fetchSource = $true } | ConvertTo-Json -Compress)
```

The builder fetches only the pinned commit, requires an exact clean checkout on
reuse, and builds Release `llama-server` under `builds/<commit>/cpu/`. External
receipts record configuration, compiler, hashes and version. Subprocess tools,
accelerators and automatic dependency/UI downloads are disabled. No test suite,
inference or benchmark runs; the native Rust UI is built separately from inference.

Default parallelism reserves two CPU threads and 2 GiB, budgets 1 GiB per compiler,
and caps project/shared compiler workers at eight. If memory is unavailable it
uses at most two. The `build-tools` request's `parallel` field accepts 1 through
12 to override that budget.
Incremental outputs are reused only after source/configuration checks.
