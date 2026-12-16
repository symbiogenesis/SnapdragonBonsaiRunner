# Native Rust UI and local API contract

The first-party UI must remain **entirely native Rust**, including state, events,
rendering and network clients. Native OS APIs and audited Rust bindings are
allowed. The installed app owns first-run downloads, verification and repair in
its native window. PowerShell remains contributor build and launch tooling.

No JavaScript/TypeScript frontend, HTML/CSS UI, browser/WebView shell, Electron,
web-rendered Tauri frontend or inference-server browser UI is allowed, including
in a replacement toolkit. Interoperability belongs at the HTTP API boundary.

## Native application

`src/chat-ui/` provides the Windows `bonsai-chat` application using `egui`,
`eframe`, a native window and `wgpu`. State, widgets and HTTP clients are Rust.
The production manifest selects DX12, Vulkan and OpenGL/GLES through eframe's
`wgpu_no_default_features`, retaining upstream adapter selection and
`WGPU_BACKEND`. When the chosen adapter supports `DUAL_SOURCE_BLENDING`,
`bonsai-chat` requests it for hardware ClearType LCD subpixel text compositing
and automatically falls back to grayscale anti-aliasing on unsupported adapters
or Windows high contrast. Source launches can explicitly override that variable
for the chat child with `--graphics-backend dx12|vulkan|gl`; omission preserves
inheritance and upstream selection. Browser/Metal backends are not requested;
upstream test features and installed drivers can affect backend availability.
Toolkit portability does not make Runner cross-platform: process ownership,
credentials and speech remain Windows-specific.

The native UI offers System, Light and Dark appearance and runs separately from
the broker/inference worker. Network, disk,
DPAPI and speech stay off the event loop, with bounded queues, cancellation and
joined shutdown. Windows high contrast, per-monitor scaling, labelled
AccessKit controls and keyboard navigation are supported. Full bidirectional
editing and native-control accessibility parity still require qualification.

Presentation primitives live in `window/controls.rs`: theme-aware buttons,
dialog surfaces and lazy clipboard controls. They accept borrowed presentation
values and return egui responses; they do not depend on application state,
services or persistence. Feature controls own their labels, availability and
stable widget identities. Conversation rows and dialogs return actions or
decisions for workspace controllers to apply after rendering. Settings value
editors borrow only the preferences they edit; the window owns persistence and
generation locks. The composer keeps text editing, cursor/focus restoration,
IME-safe submission, responsive actions and feedback in separate helpers.
Clipboard payloads are constructed only on activation, with caller-owned source
identities for transient confirmation.

### Launch and ownership

The native `bonsai-tools chat` command owns build reuse,
immutable tool snapshots and the per-user launch guard through teardown (replacing
a strictly older running instance when a newer version starts, while keeping any
same-version or newer instance).
The [development guide](development-guide.md#source-launch-caches-and-runtime-selection)
owns source-launch receipts/cache rules; the [package contract](chat-packages.md#launch-without-a-checkout)
owns verified installed launches.

The native Rust single-file launcher embeds five application executables, their
manifest and notices. It verifies and extracts the inventory into the per-user cache
and uses verified package launch. Broker, UI and speech retain separate ownership,
containment and teardown. The preparation worker provisions the selected model,
adapter and pinned Prism runtime before broker handoff. Portable update
behavior is described [below](#application-updates).

[Runtime selection](development-guide.md#runtime-selection) owns engine,
representation, adapter, worker, cache and placement options. Retry preserves
explicit choices. The broker verifies exact runtime readiness and binds
[memory-selected context](swift-memory.md#memory-selected-serving-context)
to immutable cache/scratch charges, process limits and a 4 GiB host reserve.
Retry observes memory again; the UI uses broker-reported capacity for guidance.
These development defaults do not establish model, device or promotion acceptance.

The launcher checks/builds presentation and the headless broker image before
opening the window. The UI warms the Markdown parser before starting Bonsai or
speech preparation, without waiting for a response to request formatting.
Drafting and browsing remain available during its asynchronous handshake.
The first formatted viewport or terminal parser failure releases model setup;
offscreen responses do not delay it. Failure leaves source visible without a
parser retry. An owned preparation worker then
verifies/provisions the selected pinned Rust runtime and hands off text chat.
Speech artifact preparation, companion builds and fresh speech credentials continue separately
while Bonsai loads and serves text chat. A speech preparation failure leaves text
chat and its drafts/history intact; closing cancels both owned stages.
Verified package launches use a typed preparation response when the launcher
advertises it and the UI selects it. Mixed-version launches continue to accept
the established argument response. Both responses use the same native runtime,
path and service admission before the UI starts work.
Each preparation process receives one ten-second cleanup allowance. A failed
explicit cleanup cannot restart that wait when its process owner is dropped.
When a failed start or stop leaves preparation-process exit unconfirmed, Bonsai
retains the stage request and requires a fresh app launch before retrying that
setup. Unconfirmed speech setup cleanup leaves text chat available while
blocking application replacement, including a deferred update on close.
Speech artifact preparation uses at most two concurrent workers, preserves exact
verification and partial-download ownership, and cancels peers on failure.
The complete speech preparation Job, including compiler descendants, runs at
below-normal CPU priority so it yields to model loading and text chat. This does
not reserve disk bandwidth or change inference priority. Full-file artifact
verification uses bounded 1 MiB sequential reads and retains complete SHA-256,
length, cancellation and immutable-file checks before use.
Model preparation uses compiled immutable locks without a checkout. It
checks free disk space, reuses verified files and resumes partial downloads. Damaged
model files stay in place until a complete verified replacement is published;
runtime repair stages verified files and refuses unknown or redirected entries.
Explicit PTQ1 remains verify-only and never falls back to PQ2. Fixed bounded status
reports and partial lengths are read by the preparation worker, outside the event
loop. The compact setup card distinguishes a selected model found at attempt start
from first-time setup using current file availability. Explicit activity reports distinguish downloads/resume, saved-file and
download verification, and local runtime preparation. Byte progress appears only
during a reported download; legacy reports retain conservative preparation text.
Pause and Retry setup preserve drafts and launch options, use fresh attempt
directories and require confirmed owned-process cleanup; unexpected worker exits
disable retry. Speech has its own retry path and cannot block text chat. Drafts and
recovered conversations survive preparation;
model preparation failures leave the window available. Closing cancels preparation
and waits for owned descendants. Artifact verification and memory admission precede model use.
Owned inference and speech require [native containment](sandboxing.md), with no
uncontained fallback. Microphone consent is a separate UI capability check.

The client atomically places its broker in a separate kill-on-close Job before
the broker starts. Each attempt also has fresh ACL-protected private shutdown
storage. Stop and startup cancellation ask the broker to stop its independent
model Job and publish a fixed empty cleanup acknowledgment. The UI requires that
acknowledgment, broker exit and confirmed outer-Job cleanup before offering Retry;
a brokered PSEC model can lie outside the outer Job. All UI cleanup phases share
one fifteen-second absolute allowance, including the broker's ten-second model
stop and three seconds reserved for outer cleanup. Synchronous OS calls remain
nonpreemptible. Failed or timed-out teardown, or unknown model creation cleanup,
leaves the model unavailable and requires closing the app. This private file
control adds no HTTP endpoint and changes no model sandbox or resource admission.

Each launch or explicit **Retry model** authorizes one local broker. Its
[startup memory recovery](broker-policy.md) shares one deadline across at most
three worker attempts. A transient load, allocation or backend failure parks
the client after confirmed cleanup. Fixed model, adapter, runtime, identity,
environment and launch-policy errors that need setup or a fresh session
end the worker instead of offering Retry. Normal Stop keeps the session
warm. If Stop reaches worker teardown, the client permits one automatic
replacement before requiring an explicit retry. No failure redirects chat
to a remote service. Failure clears reported capabilities while keeping
conversation settings, drafts, committed turns and the paused queue.

The UI cannot load weights, choose arbitrary runtime arguments or bypass broker
artifact, model, memory, context or sampler policy. Explicit
[runtime/format and adapter choices](development-guide.md#runtime-selection) do not
establish promotion or full-model/device qualification.

### Long drafts and context guidance

Draft/edit transactions and serialized requests retain independent
[storage bounds](streaming-resources.md#native-chat-and-transcript): 1 MiB
text-only and 16 MiB when multimodal PNG `image_url` data URLs are attached
(up to 24 `image_url` parts across history and the current turn). Reject an
oversized edit as a whole, preserving text, selection and undo. Restore rejected
or interrupted prompts only to an empty composer in the originating conversation
(and restore staged draft attachments with rejected prompts when the originating
composer remains unedited).

Context guidance estimates the most recent history that fits the request's
message count. Exact [broker admission](broker-policy.md#text-chat-admission)
governs Send. When count or image limits require it, the worker sends a suffix
of whole turns. When local serialization or a complete, recognized pre-reply
capacity rejection prevents admission, the worker tries progressively shorter
suffixes, with at most four history candidates per reply stage. The final
candidate contains the full current prompt and its attachments, active memory
and selected reply limit. The UI indicates when earlier turns were left out of
a request. A shortened request leaves stored history available to read and branch
within its independent limits. An input that exceeds capacity on its own remains
editable. Ambiguous failures and streamed responses never trigger a resend.

Auto-continue compacts previous continuation segments when their framing crowds
the request. Estimated context pressure, local size limits, or a complete
capacity rejection can shorten the original history window up to twice during
a reply stage. Each reduction removes whole prior turns. The current task,
attachments, active memory and stitched answer remain in the request. An
interrupted stream keeps its last valid continuation text for recovery.

Extra effort answers the original task directly after a fully received but
incomplete or empty plan. A fully received review with no visible revision keeps
the complete draft and its reasoning. With **Sequential Thinking (External Ledger)**,
Extra effort keeps an append-only trace, mutable working state, and rejected-idea
tombstones outside the model's context (up to 10 steps with two-stage `RECALL`/`GET`
retrieval before a final answering pass), strips prior ledger blocks from wire requests,
and attaches the compacted self-delimiting Markdown ledger to the answer's thinking so
it can resume across turns or when pasted into a message.

Capacity stays pending until authenticated startup reports it. Retry clears stale
capacity. Extra effort guidance covers its first pass only. A smaller reply limit
releases prompt capacity. A fresh launch or Retry can change selected memory capacity.

### Application updates

Current-source portable builds check GitHub shortly after startup (after a 10-second delay so
model and UI initialization do not contend) and every 15 minutes at below-normal CPU priority, and
automatically download the highest newer numeric version, including published prereleases.
The native Settings view shows the version, update status (including live download phase and
byte progress, or deferred close-install status after choosing **Later**) and one action for the
current state: check, download/retry or restart to update. It opens no additional settings area.
Discovery exhausts at most three pages of 100 releases; a full final page fails explicitly because
catalog completeness is unknown. Drafts are excluded, and invalid newest assets never cause
fallback. GitHub SHA-256 identities, the release manifest, checksum inventory
and tag/source revision are fetched concurrently and must agree before download or use.

Metadata requests use the shared native Rust HTTPS client with Windows Schannel,
credential-free HTTPS URLs at every hop, at most three redirects, the GitHub JSON
media type, application User-Agent and an explicit API version. Read-only discovery
uses a fixed
six-slot disk cache binding each body to its exact URL and SHA-256 without holding
the cache lock across network transfers. It prefers
`If-None-Match`, with `If-Modified-Since` as a fallback; a valid 304 reuses the bounded
body without a cache rewrite. This user-writable cache cannot authenticate release
publication: download, queue, launcher and replacement-helper gates request fresh
catalog, manifest, checksum and source metadata unconditionally (with bounded retries
for transient HTTP/network failures). During discovery,
manifest and checksum bodies can be reused only when their length and SHA-256 match
the revalidated catalog. Requests advertise gzip and identity; native decoding
independently bounds the compressed and expanded bodies at 2 MiB. The HTTP client
does not decompress automatically, and no curl executable is required.
No authentication, conversation or model data accompanies
these requests.
Network and HTTP failures persist an exponential cooldown across helper processes,
honoring `Retry-After` and exhausted GitHub rate-limit reset instructions. Failed
discovery requests never fall back to cached success or immediately retry; explicit
manual checks and confirmed download/replacement gates probe past stale local offline
cooldowns while continuing to honor server-directed rate-limit cooldowns. Before retrying
publication metadata, a helper rechecks the shared cooldown within the same request
allowance, so a server pause observed by another helper can stop the retry. Offline or
no-internet update failures do not surface in the shared chat-area alert panel
and appear only as a small inline notice in the Settings update area.

After the download is verified, portable updates best-effort pre-extract the staged
bundle so restarting can reuse verified cached files without redundant decompression,
and obsolete staged updates and bundle caches are pruned best-effort when idle.
Pruning checks directory delete access under the package lock before touching
cache contents. A running bundle's held directory handles protect its complete
cache.
A nonmodal nudge offers **Restart to update** or
**Later** without interrupting typing or generation, and transitions into a compact
inline status strip during teardown. A pending-update badge stays
on the bottom-left Settings button. Choosing restart from the nudge or Settings
opens one shared native confirmation popup; **Restart and update** authorizes
immediate installation, while **Cancel** leaves the app running without authorizing
installation. Confirmation never opens automatically after a background check or
download. Later dismisses the nudge for that verified release during the session
and defers installation until normal close. Downloads do not depend on acceptance.
Immediate installation closes and reopens Bonsai; closing with a deferred verified
portable update replaces the executable and leaves the app closed. Closing during
an unfinished download exits normally.

Replacing the executable requires the current verified release and successful
owned model, speech and UI teardown. Explicit immediate installation or a normal
close with the deferred update authorizes only that release. The launcher consumes
its launch-specific handoff after fresh publication/staging verification and starts
only the verified replacement
helper. This bounded helper runs from the staged new bundle, waits cleanly on the
exiting launcher process handle when supplied, independently
revalidates publication and staged bytes, copies and verifies a sibling file using
mapped CNG hashing when available, and
atomically replaces the original with adaptive backoff after its launcher exits. Changed originals,
network/verification failures or exhausted sharing retries retain the old file.
Immediate replacement reopens with the same launch options and user data directory;
deferred-close replacement skips restart. The handoff and helper explicitly carry
that choice. Restart
failure leaves the updated executable available for manual launch.
Models, runtime downloads, conversations and preferences stay separate.
Source and preview launches start no update discovery or installer work.

MSI operations are an optional distribution path. Settings offers download before
installation and uses the shared confirmation popup with **Close and install**.
MSI installation requires explicit confirmation, fresh publication/staged-byte
verification, successful teardown and the dedicated update exit. A leftover queue
or ordinary close cannot install.
Installed upgrade/rollback acceptance is independent of portable updates.

### Conversation and failure semantics

| Component | Contract |
| --- | --- |
| Workspace | Each conversation owns its draft, response settings, visible transcript and exact committed history. Switching conversations restores the draft's cursor or selection within the current session. Creation/branching has no count cap; encoded recovery and per-conversation message bounds still apply. Transcript eviction never changes model history. |
| Presentation | Assistant answers render supported Markdown and standalone `` ```svg `` blocks with native Rust widgets; user messages stay literal. Generated links and external image labels remain inert, HTML stays literal and scripts or event attributes never execute. Bounded parsing, offline SVG rasterization, bounded progressive GPU texture caching, full-window Lightbox inspection, native PNG/SVG file export, and Find-hit source fallback keep Copy, speech fence stripping, recovery and model history tied to exact source. |
| Message iteration | Edit/Regenerate branch the verified history prefix, preserving the original draft. Branch cards rebuilt from committed history retain each prompt's formatted text and ordered image inputs, including image-only prompts and video keyframes. For an evicted multimodal prompt, Regenerate reuses those same committed inputs. Branch creates without sending; Continue sends a followup turn preserving the draft. Identified interrupted answers can enter history; intermediate effort drafts cannot. |
| Response retry | When a reply reaches the selected output cap and the per-conversation **Auto-continue long responses** setting is enabled (default on), the client worker seamlessly continues up to 32 segments within context capacity (`768 KiB` stitched cap, minimum `64` continuation tokens), folding all streamed output into one continuous assistant message and one committed history pair without raising a model alert or disrupting the composer, cursor, or active read-aloud stream. In **Extra effort**, Draft, Review, Draft A, and Synthesis stages likewise auto-continue across token limits while preserving stage labels and initial Draft A confidence (Plan and speculative Draft B stay single-pass). Continuations are prefix-reuse-aware: when `PromptReuse` is enabled, they preserve an append-only prefix (keeping `enable_thinking`/`reasoning_effort` intact with `reasoning_budget = 1` when cognitive controls are active, folding any triggered memory appendix onto the original user turn, and compacting cleanly near the 127-message or serialized-request byte limit); when `PromptReuse` is disabled (or without cognitive controls), they coalesce prior segments into one stitched assistant turn with `enable_thinking = false`. The worker also rescues thinking-only truncation, preserves closing fences while stripping preambles/redundant opening fences/ellipses/overlaps, inserts safe SVG/Markdown block-boundary separators, guards control tokens, settles overlap-only natural endings as complete, clamps/steps down budgets with a sticky 413 ceiling, retries up to three 429 limits per segment, and stops cleanly on intra-segment degeneration, repetition-loop, byte, or context limits. If continuation hits a limit or auto-continue is disabled, visible **Continue response** and **Retry response** controls belong to the identified failed prompt, interrupted answer, or reply-length-capped answer. Continuing the latest incomplete answer sends an explicit followup turn in the current conversation while preserving the composer and cursor. Retrying an unanswered prompt reuses its existing transcript card and preserves the composer and cursor; retrying a partial or reply-capped answer creates a branch from its original prompt, preserving the source conversation and draft. After confirmed teardown, Reload model only restores readiness; a separate Continue response or Retry response action sends the prompt. |
| Recovery | Atomic saves of up to 64 MiB of encoded workspace data with user-scoped DPAPI, a rolling encrypted backup (`chat-recovery.backup.dpapi`), unreadable-file quarantine (`chat-recovery.preserved.dpapi`), tolerant salvage and backup fallback including a missing primary. There is one writer per data folder, session-scoped Undo for the latest deleted conversation, and persistent opt-out that removes all encrypted copies. Restore leaves generation, capture and playback idle. Unreadable bytes stay on disk until an explicit save. See [recovery operation](development-guide.md#optional-recovery-and-preview). |
| Preferences | Window geometry, appearance/sidebar and encrypted voice profile persist independently of conversation saving. Writes coalesce off the event loop and join on close. Preview opens none of these stores; response choices remain per conversation. |
| Appearance | System/Light/Dark, with Windows high contrast taking precedence; 14–24-point reading text and 640–1,040-point reading width. Default/minimum window: 1,080×780 / 480×480 points. Sidebar: 216–340 points; below 900 points it becomes a modal drawer. Manual width survives layout changes. |
| Settings | Native modal with immediate changes, explicit conversation/device scope, scoped page resets (Response, Appearance, Memory, Voice), and a confirmed global **Reset all settings to defaults** action on Application (preserving conversations, drafts, persistent instructions, context cards and conversation saving preference). Response opens first; narrow/short layouts wrap navigation. Done/Close/Escape restores composer focus. Open selectors and confirmation dialogs consume Escape first; background Send/Find/Stop stay blocked while generation may continue. |
| Runtime | **Settings → Runtime** (on the Application page) surfaces active runtime status and a device-wide vision projector preference selector (`Follow default`, `Bonsai 2.5 Q8_0`, `ZwZ2 Q8_0 (Apache-2.0)`), persisted separately from conversation saving and disabled in `--preview`. Changing the selector shows **Reload model to apply** to perform confirmed model teardown, verify/provision the selected projector, and reload the broker session without sending or altering drafts. Explicit `--vision-projector` and `--no-mmproj` launch options (plus text-only NariQ or Vulkan placement) take precedence over the saved UI preference; when the compiled Prism lock is `< 0.1.55` (`minPrismVersion` in `config/zwz2-mmproj.lock.json`), `ZwZ2 Q8_0 (Apache-2.0)` stays fail-closed/locked with an inline disclosure. |
| Response controls | Per-conversation settings lock during generation. The composer popup exposes Thinking/Extra effort; advanced reply/adapter controls live in Settings. [Application controls](development-guide.md#conversations-and-response-settings) own defaults and actions. |
| Stop/retry | No generation elapsed-time cutoff. Response Stop freezes queued updates, wakes network/backpressure waits and resets the warm native session through authenticated `/reset`. Explicit model teardown (`StopModel`, such as before installing an update) parks cleanly until `Reload model` or shutdown. Retry and reload require acknowledged teardown, fresh credentials and diagnostics, and repeated artifact, identity and memory admission. Completed turns and newer drafts remain available. Completion winning the Stop race must leave transcript and history consistent. |
| Rejections | Only the exact [broker recovery errors](broker-policy.md#native-client-completion-and-recovery) retain readiness and restore input. Other disconnects require explicit Retry and identify no token/memory cause. |

### Model-initiated conversation search

Enable **Let the model search other conversations** in **Settings → Memory**.
The setting starts off and follows encrypted workspace saving. When enabled,
the model may request one keyword lookup before answering or during the first
Extra effort pass. A reply that needs no search uses the usual number of model
passes. The lookup is read-only and runs on this device.

Search uses visible sent messages and committed replies in the current
workspace, including restored conversations. It excludes the conversation
that owns the request, even when generation continues in the background.
Drafts, deleted conversations, attachments, intermediate work and hidden
reasoning are outside the search corpus.

The worker ranks Unicode keyword matches by nearby term coverage and title
relevance. It examines up to 8 MiB across 32,768 recent message candidates
and takes the beginning and end of messages over 64 KiB. It can return up to
four 640-byte excerpts, with at most two per conversation, labeled with the
conversation title, local ID, message number and role. No persistent index
is created. A verified complete lookup command is handled privately by the
client, using the existing chat request format. Excerpts go into a temporary
user-message appendix as quoted evidence. The query and appendix stay out of
committed history. The final answer is committed normally and may cite or
quote that evidence. A context or request-size rejection introduced by search
lets the original request proceed without the added context.
| Alerts | One shared native panel selects among setup/model/saving/speech/audio/update failures. Each has a two-line summary, an `×` dismiss control and source-specific actions. Details provides a bounded scrollable modal; Copy error copies the complete message. Successful progress stays separate. Offline or no-internet update failures are excluded from this shared panel and appear only as a small inline notice inside the Settings update area. |

When confirmed teardown makes a model failure retryable, **Retry model** remains
in the composer after dismissing the model alert. Retry preserves the current
draft and queued prompts for explicit submission.

Markdown parsing, LaTeX math layout and SVG rasterization use the same persistent [offline native sandbox worker](sandboxing.md#markdown-parser-worker),
with bounded background pipe I/O and trusted-parent validation (`BMD2` segmented
parse responses and `BSMG0001`/`BMG1` premultiplied RGBA8 raster packets). The
pure Rust `bonsai-markdown` and `resvg` libraries run in a separate private
`--markdown-worker` invocation of the configured headless broker image, before
model, credential or network setup. The GUI image cannot initialize under the
worker's required Win32k denial. The prepared broker path starts one parser
handshake before model setup, including for direct configured launches. No
synthetic source request is needed. Older source launchers without that handoff
retain deferred formatting until their configured broker is prepared.
The UI creates native egui text widgets and inline image cards from admitted
results; incomplete streamed `` ```svg `` fences show a bounded placeholder until
closed, while unrenderable SVGs fall back cleanly to source without scripts,
event attributes, external URLs or UI-thread XML parsing. Unavailable or failed
parsing leaves complete plain source visible and ends the session; parsing and
rasterization never fall back into the trusted production UI process. A bounded
progressive 24-texture GPU cache (`ImageCache`) sharpens previews on demand,
double-clicking or `Expand` opens the near-full-window Lightbox (~94%×92%
viewport, dismissed by `Escape`, `Close`, or scrim click), and `Save` writes
`.png` or `.svg` files atomically via the native `IFileSaveDialog`.

Assistant replies support [inline and display LaTeX math](development-guide.md)
including scripts, roots, fractions, integrals and matrices. The worker typesets
each formula with an embedded math font. The UI reserves one unbreakable glyph
in the text layout, scales the validated coverage mask to fit the reading size
and available width, then paints it in the current text color. Display equations
occupy their own line. Unsupported or oversized formulas stay readable as
source or fenced code. Hover reveals the source, and a Find hit touching a
formula shows the original message. Message Copy and Copy quote retain the
formula source. Text selection treats each equation as one embedded object.

Markdown uses the current appearance theme and reading size: six heading sizes,
native semibold/bold and true italic faces for headings, emphasis and table
headers, comfortable line leading and compact paragraph gaps. Windows 11 Segoe UI
Variable (`SegUIVar.ttf` with `wght` and `opsz` axes), true Segoe UI italics,
Cascadia Code/Mono monospace (or Consolas/Segoe UI fallbacks) and Segoe UI
Symbols load once before the window starts, alongside bundled fonts and
system-script fallback. A native DirectWrite and GPU `egui::Plugin` shapes runs
with `IDWriteFontFallback1`, tracks live per-monitor ClearType calibration, and
renders a 4-bin subpixel glyph atlas while Direct2D COLRv1 rasterizes native
`Segoe UI Emoji` color clusters and preserves `egui` selection, Find highlights,
underlines, strikethroughs and AccessKit semantics. Nested lists indent; top-level
blockquotes use padded rounded native surfaces with a left accent rail and lazy
top-right `Copy quote` action, while nested quotes repeat their marker on
authored lines. Inline code has a compact background; top-level code blocks use
padded rounded full-width native cards with a sanitized language header, lazy
per-block `Copy code` action, and bounded 3-bit syntax token classes mapped by
the trusted UI to WCAG AA Light/Dark theme colors behind selectable text and
Find highlights (nested code blocks inside quotes or lists retain syntax
highlighting and rounded surfaces). Card and surface bounds share the galley's
cache and reflow with width, DPI and reading size. A fixed code-block style bit,
closed syntax-token/heading-size allowlists and bounded ASCII language tags
remain subject to trusted-parent validation; the worker supplies no arbitrary
fonts, coordinates or theme colors. Windows high contrast continues to take
precedence, collapsing syntax tokens to the theme's foreground ink. These styles
add no separately persisted theme.

The model states are unavailable, preparing, ready, generating, awaiting teardown,
stopping, stopping model, stopped, retryable and restarting. Send requires
acknowledged readiness; Retry/reload requires teardown notification and explicit
action. Replace the ordered event channel on worker attachment. Late
events cannot reopen admission in another phase.

Drafting, browsing, conversation creation and message queuing remain available during
preparation, failure and generation. Only one request runs at a time: incoming
content, reasoning, stages and history belong to its submitting conversation,
which cannot be deleted until it settles. While generating, `Queue  ↑` or `Enter`
queues up to `8` messages (text and/or staged attachments) FIFO across
conversations without disturbing active drafts, cursors or unrelated read-aloud
playback. Stop and Escape-to-stop control generation only while the generating
owner is selected; other conversations show `Queue  ↑` (without Stop) and a
single background-response notice below the composer, with no duplicate workspace
banner or return button. Queued messages for the selected conversation appear in a
queued-message tray above the composer with `Edit` (when the composer is empty), `×`
remove, `Clear`, and (when ready) `Send next`, while inactive sidebar rows with
queued messages show a `N queued` badge. Normal completion (`Finished`) dispatches
the next queued message automatically; Stop, reply-cap completion (`TokenLimit`),
rejection, failure or update teardown pauses the queue without discarding items or
replaying them after recovery.
Its sidebar row shows an animated vertical activity indicator while generating,
including thinking and responses received while another conversation is selected;
selecting that row returns to the response.
Completion, Stop, rejection or failure removes the indicator.
Coalesce history changes and restore the selected history before the next Send,
without replay. Teardown/unacknowledged restart blocks navigation until turn events
settle. Late rejections restore only their still-existing originating conversation.

Switching conversations cancels speech/capture and invalidates late input;
hidden responses cannot restart playback or finish another conversation's readout.
Speech readiness is independent of text readiness and cannot queue playback while
preparing. Explicit readout retains on-demand loading/authenticated readiness.

Sidebar search and Find share Unicode scalar lowercase matching. Selecting a
sidebar result opens Find at the trimmed query, including title-only results with
no body match. Query changes update an open Find without taking focus, and clearing
the sidebar query closes Find across conversations; unchanged queries preserve local
Find edits, dismissal and navigation. Find edits/closure leave the sidebar filter
intact. Ctrl+F precedes text editors, while dialogs/popups retain keyboard priority.
[Streaming resources](streaming-resources.md#native-chat-and-transcript)
owns matching, layout invalidation and work bounds.

The Context ring shows approximate reserved occupancy, clamped full; pending
capacity uses a hollow ring/dash without stale values or animation. Its popup and
Thinking consume Escape/Enter before Find, Stop or background Send. The active
owner stays updating until its turn settles; browsing estimates the selected draft.
Guidance performs no network/disk work.

Message headers contain speaker, Copy, read-aloud and iteration actions. Cards use
16-point horizontal/12-point vertical insets with a 12-point gap; text wrapping and
Find geometry use those same insets. Thinking expands to measured text height beside
a **Copy thinking** action.
Read-aloud/Stop stays keyboard accessible; unavailable speech reserves no footer.

Full model errors remain in session memory across conversation switches; recovery
saves only bounded status. Recent bounded diagnostics have a separate copy action.
Fatal launcher/graphics errors use a native scrollable/copyable dialog, falling back
to a short OS error message if dialog creation fails. Preview uses marked sample
content with no broker, credentials, microphone or speech service.

## Interoperability belongs at the API boundary

Use local LLM HTTP/JSON/SSE conventions: numeric loopback, bearer authorization,
`POST /v1/chat/completions`, text messages (or multimodal user content arrays
combining `text` and bounded PNG `image_url` `data:image/png;base64,...` parts
when the backend reports `Input modalities: text, image`) and `text/event-stream`. Preserve supplied
assistant reasoning separately as `reasoning_content`. [Broker policy](broker-policy.md#public-request-contract)
owns the supported subset, bounds, errors and native completion semantics.
Route names alone establish neither arbitrary-server nor OpenAI SDK compatibility;
clients emitting extra fields need an explicit adapter.

Protocol changes must preserve plain-text/streaming semantics and document
unsupported features. Keep backend policy outside presentation. Compatibility
cannot bypass ownership, admission, credentials or context limits.

## Speech input and output

Rust owns companion HTTP/authentication, schema validation, WAV processing and
verified model files. The owned ASR executable runs GGUF loading, log-mel, encoder
and decoder inference in Rust. The separate TTS executable runs weight loading,
Talker/CodePredictor, the 24 kHz codec and speaker inference in Rust. Application
executables carry the static CRT and install without a compiler or separate runtime.
The dependency-free `bonsai-audio` codec borrows
validated mono PCM16 WAV payloads and opens no devices; callers retain their own
sample-rate, duration and error policies.

Qwen3-ASR 1.7B and the Rust TTS engine use CPU. TTS does not load GGML backend
DLLs or dispatch the experimental Hexagon helper. Bonsai's resident `native-q2`
acceleration remains separate. The [ASR contract](../src/speech-asr/README.md)
and [TTS contract](../src/speech-tts/README.md) record pending parity, audio-quality
and resource gates. Containment and resource admission still apply.

Microphone access is requested on the UI thread (`AppCapability`) only after
explicit action and polled periodically for revocation during live capture.
Denied, cancelled or unavailable access fails closed; stale permission, capture
or transcription results cannot reactivate it. Audio stays on authenticated
numeric loopback. Event-driven shared-mode WASAPI 16 kHz mono PCM16 capture runs
off-thread at above-normal thread priority with a 1-second capture buffer,
copies incoming packets before releasing the WASAPI buffer prior to memory or
segmentation work, wakes immediately on Finish/Stop/Cancel, releases OS capture
hardware immediately on Finish/Stop/Cancel, and streams pause-segmented (up to
30-second) WAV chunks through the shared bounded `audio_stream` channel
(`32`-chunk limit with RAM/commit admission and `Condvar` wakeup) into the same
sequential `Qwen3-ASR 1.7B` pipeline as audio files (skipping all-zero
digital-silence WAV segments). There is no fixed
25-second or single-clip duration cap; recognized parts leave the completed
transcript in the composer draft for explicit Send, with no automatic
submission. Cancel, revocation, conversation changes and teardown invalidate
late results. Speech output uses only visible assistant answers, excluding
reasoning/private drafts.

ASR preparation, generation ownership, empty-recording handling and the
successful-input idle lease follow the
[speech scheduling contract](streaming-resources.md#speech-scheduling-and-playback).
Qwen3-ASR preparation starts eagerly once live recording begins, and no audio
upload or inference precedes finalized-WAV validation.

The composer's `+` button (`Add attachment`) opens the native `Attachment options`
popup with `Audio files`, `Text files` and `Images and Videos`. `Audio files` is
disabled with a spinner and `Loading ASR…` until Qwen3-ASR is ready (or
`ASR unavailable` when disabled or unconfigured). While Bonsai is loading or
responding, `Text files` and `Images and Videos` remain enabled and attach files
strictly to the active draft without auto-sending on import completion or model
readiness.
Up to `8` attachments fit on one message: UTF-8 text files (`256 KiB` per file,
`512 KiB` per message) format as fenced blocks on send; source media files
(`<= 64 MiB`) decode off the UI thread inside the private headless
`--attachment-import-worker` entry point in an offline AppContainer (WIC
normalization to `<= 1,280` px PNGs for images, and sequential Media Foundation
extraction of up to `6` evenly spaced `<= 768` px PNG keyframes for videos).
Staged attachments render as removable composer chips and committed transcript
cards, opening the `Attachment preview` lightbox (with `Previous frame` /
`Next frame` stepping for videos). `Send` remains disabled with guidance if
media attachments are present without vision (`mmproj`) capability.

When ASR is ready, choosing `Audio files` selects one audio file, and `Ctrl+V` in
the focused composer accepts audio files copied from Explorer. Selection stays in the trusted UI;
retained file/ancestor handles bind that authorization through decoder cleanup.
One offline MXC process normalizes MP3/WAV and Windows-supported M4A/AAC/FLAC/WMA
to in-memory mono 16 kHz
PCM16 WAV through one persistent asynchronous Media Foundation source reader.
The existing chat executable has a private headless decoder entry point, admitted
only inside an actual AppContainer. It adds no package executable or public API.
The parent grants only the selected input, executable/runtime and private scratch,
with no device, presentation or network capability. Binary pipe frames are bounded
and validated before ASR use; no complete recording is staged or base64 encoded.
Native initialization/admission failures stop import without decoding in the UI.
The reader advances sequentially, without reopening, seeking or recreating a
transcoder for each ASR request. File size and recording duration have no fixed
admission cap: available physical RAM and commit govern decoder buffers and
transcript growth. Each segment fits the recognizer's 30-second request contract;
an allocation-free PCM energy scan prefers a quiet 100 ms window in its final
five seconds. A pause needs RMS at most 256 PCM units and at most one quarter of
the loudest searched window's RMS. Without a qualifying pause, or when the final
window is equally quiet, the segment stays whole. The cut retains the exact PCM
suffix, and the next decode fills only the remaining request capacity. One bounded
decoder frame of lookahead identifies actual end of stream, including an exact
request boundary; duration metadata never truncates decoding. Final input flushes
every remaining sample. Progress ranges follow emitted samples. The heuristic neither
changes samples nor establishes transcription accuracy. Memory admission includes
the retained PCM allocation, bounded decoder frame and one additional WAV segment.
Recognition releases one decoder advance before each nonfinal request so decoding
can overlap inference. Backpressure retains at most the segment being recognized
and one following segment; recognition requests remain sequential. Callback waits
poll cancellation and share one deadline
per segment. Unsupported output-format changes, timeline gaps and decoder failures
stop import explicitly. Native source creation and release remain synchronous OS
calls; asynchronous sample waits do not make those calls preemptible.
Reader teardown in the helper waits at most two seconds for Flush and callback
quiescence. The parent requires successful helper exit and an empty Job before
accepting final audio, and stops the helper on cancellation or a segment deadline.
Its explicit cleanup wait is two seconds; the shared native owner's best-effort
Drop may wait a further ten seconds. Unconfirmed cleanup retains one bounded
quarantine of source/executable guards, scratch and pipe-thread ownership until
application exit, reports failure and closes file-import admission until restart.
Native Media Foundation/Win32k compatibility and measured boundary overhead remain
separate [acceptance gates](validation.md#boundary-overhead-acceptance).
File input needs no microphone permission. Both imported audio files and
live microphone transcriptions share one compact single-row composer strip: live
microphone sessions show elapsed recording time, a live input activity meter,
`Done` (`Finish recording`), `View` (when parts have arrived), and `×`
(`Cancel transcription`); active file and finishing microphone sessions show a
compact spinner, concise status/segment range, `View` (when parts have arrived),
`×` (`Cancel transcription`), and a slim 3 px completed-audio bar when total
duration is known (estimated from file metadata for files, or exact recorded
length when finishing microphone capture; this is no wall-time estimate). Cleanly
inserted transcripts auto-dismiss the strip for both microphone and audio files,
while oversized or cancelled-partial transcripts retain `View`, `Copy`, and
`Dismiss`, and failures route solely to the shared `Audio transcription failed`
alert when a transcript or file session was active. Both inputs use
authenticated Qwen3-ASR and insert at the draft selection/cursor, leaving the
text in the draft for review, editing and explicit Send with no automatic
submission. Model readiness or closing the transcript viewer never sends it
later.
The centered native transcript modal has read-only selectable scrolling text,
copy feedback and background shortcut blocking. Escape closes the viewer.
Full/partial transcripts stay viewable and copyable until dismissed or a new
import's first segment is accepted; cancelling the picker or failing a new import
preserves the previous transcript. Oversized transcripts remain complete in that
view, preserve the draft and send no message.
File decoding adds no public route or model capability.

[Speech operation](development-guide.md#speech-setup-and-operation) defines
provisioning, capture lifecycle, fixed voice conditioning, mutually exclusive
talkers, budgets, service lifetime and external-service requirements (including
`consistent_voice: true` and complete-WAV fallback). The [ASR](../tools/canary-asr/README.md)
and [Qwen](../tools/qwen-tts/README.md) READMEs define companion protocols.
Service failure exposes setup guidance without substituting a recognizer or
Windows voice. Image and video keyframe context uses the verified active vision
projector (`Bonsai 2.5 Q8_0` by default, or opt-in `ZwZ2 Q8_0 (Apache-2.0)` on
Prism `0.1.55+`) with `Input modalities: text, image`. On Prism `0.1.50` and
later, suffix speculation can run with the projector when memory admits both.
`--no-mmproj`, NariQ and explicit Vulkan placement select text-only operation.
The profile generates text responses.

## Candidate native improvements

The [native application and writing references](research-register.md#native-application-and-writing-references)
identify candidate mechanisms, not implemented features or selected dependencies.
[PLAN.md](../PLAN.md) owns their implementation and qualification order. Source
reuse requires a reviewed immutable revision, license and compatibility with the
current egui version; native Rust presentation and broker policy remain binding.

For long transcripts, hello_egui's variable-height list is a reference for lazy row
measurement, bounded layout work and preserving the first visible item through
width, display-scale and font changes. Runner's focused Rust implementation works
with the pinned egui without adding a list dependency. It retains measured row
heights as estimates, prioritizes the exact queued Find target and visible rows,
and admits at most eight changed-message layout jobs per egui frame, shared across
additional passes. A 256 KiB text target admits one oversized existing bounded
message alone; whole selectable galleys mean this is not a hard per-frame glyph
or elapsed-time limit. Spare work measures offscreen rows without keeping an idle
window awake solely to complete them. Identity-based reading and visible active
Find anchors compensate estimated-height changes while user scrolling chooses a
new anchor. Exact Find navigation waits for current geometry. Native selection,
streaming, conversation switches and width/DPI/font changes retain independent
device acceptance under [validation](validation.md).

`draft_buffer.rs` implements a Ferrite-style byte-bounded inverse-operation
undo/redo log (`<= 1_048_576` retained bytes, `<= 64` groups, independent
transaction scratch capped at `4 * INPUT_LIMIT + 4_096` bytes, `max_undos: 0` on
`egui::TextEditState`, `TextFingerprint` invalidation, and single-group IME
preedit-to-commit batching) in place of full-draft snapshots while preserving
whole-edit overflow rejection, cursor and undo restoration, and atomic source
insertion. Text-engine update note: `cosmic-text` supplies
multilingual and bidirectional editing cases rather than a selected replacement
text engine. In `bonsai-chat` source (`window/branch_diff.rs`, `window/iteration.rs`,
and `window.rs`), `BranchDiffJob` runs Runner's bounded Myers comparison
off-thread. The worker verifies every diff span against both immutable
`BranchDiffSource` snapshots before publishing the result. Applying either
snapshot requires explicit acceptance in the comparison dialog. Desktop
interactive UI qualification remains open.

Spindle's scene packets and SillyTavern's context cards inform native persistent
instructions and keyword-triggered context cards. Settings shows a memory token
estimate and inclusion or exclusion reasons. The selected memory budget applies
to the estimated size of the assembled pinned and triggered appendices, including
their internal blank-line separators. Exact broker counting governs the complete
request. Generated canon changes remain proposals until accepted. Local encrypted
storage and saving opt-out cover retained writing context. These references select
neither an MCP tool surface nor a web UI, and authorize no external manuscript
transmission.

## Review and validation

Review native Rust presentation and protocol preservation through native builds,
focused UI/protocol checks and actual-model acceptance as appropriate. Full suites
and benchmarks stay CI-only under [validation](validation.md). Window launch and
synthetic work counts establish neither model quality, speech behavior, sustained
performance nor daily-service isolation. [PLAN.md](../PLAN.md) owns pending qualification.
