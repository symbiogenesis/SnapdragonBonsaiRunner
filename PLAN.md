# Snapdragon Bonsai Runner TODO

This is the single backlog. [Technical docs](docs/README.md) own behavior,
contracts, commands and required evidence. Remove completed items and record
each outcome as a one-line summary in the [completion log](docs/completion-log.md).

Target native Windows ARM64 on **Snapdragon X Elite** (X1) and
**Snapdragon X2 Elite Extreme** (X2). Every hardware, kernel and deferred research
item below must serve those profiles. Qualify scalar and feature-disabled
fallbacks on ARM64; other CPU/GPU families and their platform-specific kernels
are outside this backlog. Prior-art references may supply general principles,
without adding another hardware target or qualification obligation.

Prioritize native daily use, then correctness, isolation, creative quality and
comfort, then measured optimization. Task IDs identify related work across docs.

The active native model family is [Ternary Bonsai 2.5 27B](docs/model-selection.md#default-native-model-representations).
Qualify explicit PQ2 and PTQ1 separately from automatic weight selection. Use
adapter-free PQ2 as an independent baseline and qualify the locally verified
DaisyRose PQ2 composition separately. Original Swift Bonsai 2 PQ2 is reserved
for historical assessment and offline research. Bind historical native Swift
and rank-one Orca evidence to its producing revision, weights and invocation.
Names such as `swift_model_check` and `SwiftSession` still identify
current pinned Prism code.
Follow [delivery ownership](docs/development-guide.md#implementation-delivery),
[execution budgets](docs/validation.md),
[mechanical and agent-decidable gates](docs/validation.md#mechanical-and-agent-decidable-gates)
and [promotion criteria](docs/validation.md#promotion-criteria). Local checks
leave unexecuted hosted, device and evidence-adjudication gates pending; push
authorization and CI ownership follow [AGENTS.md](AGENTS.md).

The [repository research catalog](docs/research-register.md#research-catalog)
records candidate sources, overlap and reuse limits. Its references are not
installed dependencies or qualified improvements; the scoped tasks below own
adoption decisions without displacing native daily-use acceptance.

## Daily-use decision order

1. Prepare the exact candidate and derive its gate verdicts; report unresolved
   evidence and authorization requests separately before owner publication.
   Collect the owner-operated C1/L1 source verdicts and bind the pinned Prism
   package under R1.
2. Use A1's prepared standalone PQ2 broker case and the model-free Stop/Retry
   control to automate objective assertions for the released native UI flow.
   Qualify B25-1 recovery independently.
3. Qualify D1 fresh setup and updates, the DaisyRose composition
   (DR-G2/DR-C1/DR-C2), and explicit PTQ1 (P2–P5) through their own gates.
4. Use qualified complete-request observations to choose optimization work.
   Keep conditional candidates under the triggers listed in their owning sections.

The entries below own pending decisions. Their linked contracts own the cases,
commands and evidence required to close them.

## Automate qualification and review

Apply these tasks as the owning gates come up. Reuse the existing native
checkers, fixtures and receipts under the
[qualification controls](docs/validation.md#reusing-qualification-controls).

- [ ] **Derive and verify the required verdicts.** Start with C1/L1/R2, then
  reuse the checks for R1, device, desktop and quality handoffs. Derive the
  expected lanes, scenarios, comparison arms, tolerances and permitted skips
  from reviewed policy independent of the evidence producer. Extend the owning
  Rust tools to verify authenticated provenance and exact applicable source,
  run attempt, build, tool, artifact, model/profile and device identities. Bind
  independent controls and replay inputs to their original consumers. Emit each
  required verdict, including failures, measured no-go outcomes, invalid or
  missing evidence and permitted skips. Reject duplicate, ambiguous or mismatched
  evidence. Enforce the gate's freshness rules even on build or cache hits.
  Reuse prior accepted evidence only where the owning contract permits its exact
  scope and identities. Produce a read-only report with failed or pending checks
  and the missing evidence or authorization still needed. Use the shared
  [gate decision protocol](docs/validation.md#mechanical-and-agent-decidable-gates)
  so agents can derive technical readiness without waiting for discretionary
  owner sign-off. Keep owner authorization for dispatch and publication and
  any owner-reserved promotion decision under
  [AGENTS.md](AGENTS.md#ci-ownership-and-completion).
- [ ] **Prove coverage before retiring a manual assertion.** Match its scope,
  inputs, thresholds, applicable independent oracle and expected failure outcomes.
  Compare old and new verdicts on representative passes and counterexamples,
  including missing, stale and mutated evidence. Resolve disagreements before
  relying on automation. Keep changes to check selection, fixtures, tolerances,
  trust and reviewer rubrics independently reviewable so a candidate cannot
  loosen its own gate. Prefer exact assertions and measured bounds; for
  semantic, visual and audio criteria not captured by them, qualify independent
  rubric-bound agent assessments of the actual evidence. Use fixed desktop and
  speech observations and matched responsiveness/resource/thermal telemetry;
  never infer inaccessible modalities, sustained behavior or a passing verdict
  from proxy checks. Replace discretionary human sign-off with the shared gate
  protocol, including a fail-closed pending/no-go outcome for disagreement or
  insufficient evidence. Automate packet preparation, blinding, score validation
  and existing thresholds. Migrate native scorer policies, schemas, admission
  fixtures and replay consumers to explicit review method, identity, evidence
  and decision provenance (including runtime promotion, DR-G2, weight edits and
  compressed KV); never label agent reviews as human or rewrite historical
  receipts. Until the replacement verifier is qualified, leave the affected
  new gate pending, not passed by a legacy boolean or free-form approval.

## Publication and qualification prerequisites

- [ ] **L1 — Qualify the Rust/PowerShell tooling migration.** Collect the
  owner-operated Source checks/Foundation results for published source. Check
  migrated fixture inventories, exact native helper/cache handoffs and separate
  SDK/ABI verdicts against their reviewed inventories and typed receipts.
  Include native CPU packet/evaluator and retained scalar replay identities;
  SDK, wire, Windows ABI and source-ledger controls; Rust icon,
  release/publication and notice tools; native report/fixture admission; and
  prebuilt sandbox, acceptance and X2 owner clock/power/teardown handoffs.
  Preserve missing pre-bootstrap power as unknown and qualify exact cache hits,
  original aggregate deadlines, losing/no-go retention and independent replay.
  Include the expanded language guard and native PE closure. Hosted and actual-system
  acceptance remain pending until their owning checks run.
  Public reconstruction and replay retain P1's schema-2 scalar-v2 identity.
- [ ] **C1 — Qualify current CI source.** Obtain owner-operated Source checks,
  Foundation and dependency-audit verdicts against the exact published source.
  Close the [C1 acceptance contract](tools/ci/README.md#current-source-acceptance-contract)
  for routing, build and check reuse, push admission and publication prerequisites.
  Verify Cargo-derived lane and feature routing and hosted cache cold, exact-hit
  and dependency/input mutation paths with fresh verdicts. Verify shared
  planner-cache restore in Foundation and Release, including Foundation's save.
  Include multiline override identities and checks-only/build-only fixture
  isolation. Cover isolated Cargo intermediate and final outputs and
  Windows ARM64 named-test builds with the checkout's linker and CRT settings.
  Qualify bundled LLD for cold host proc-macro/build-script and target links,
  plain and explicit-target local/hosted tests, and launcher/diagnostic fixture
  paths, including cache invalidation, PE/PDB and strict process-tree closure.
  Verify no Microsoft linker fallback and retain independent Windows C ABI
  compiler/linker identities and verdicts in the owning lane.
  Confirm the parallel CLI Rust checks, production package and same-run
  reference controls all retain independent verdicts, and measure elapsed time.
  Compare cold dependency-audit setup and total time on matching hosted Linux
  ARM64 images. Verify the pinned RustSec binary runs on that image and all
  three exact lockfiles still produce independent fresh-advisory verdicts.
  Compare Foundation's Windows lane start times and final gate time on matching
  runner images. Verify the independent orchestration job must pass even when
  no Windows lane is selected. Verify the merged native-reference integration
  inventory and sealed replay cases in the Tools lane. Compare the expected job
  and named-case matrix with authenticated results. Verify the shared Foundation
  evaluator's missing, ambiguous and skipped verdicts in the hosted gate.
  Verify the native acceptance guard binds exact case results and the runner
  rejects duplicate Cargo test executable records. Calculate timing comparisons
  from matched-image records and keep timing and coverage verdicts separate.
- [ ] Qualify and activate exact-candidate admission on remote `main`. Publish
  the reviewed workflow and issuer, provision the isolated check App, and
  prove a blocked and an allowed fast-forward before requiring the App's check.
  Include actual Linux target/feature and Rustdoc mutations, Markdown inbound
  links, the three-lock audit, Hexagon input routing, hosted Windows cold and
  in-job toolchain reuse, native UI crash evidence and ASR worker controls.
  Automate controlled-branch rejection and acceptance checks, including stale
  attempts, bases and audit verdicts and an interrupted release reservation.
  Verify the enabled ruleset and required-check issuer by readback, including
  the expected App and absence of bypass. Verify credential isolation in the
  issuer and workflow controls.
  [Candidate admission](tools/ci/README.md#admit-a-candidate-before-updating-main)
- [ ] Complete owning-lane compiler/analyzer and focused regression acceptance
  for centralized UI bounded reads, atomic settings publication and transcript
  insertion and popup shortcut ownership; speech synthesis object-only intake;
  complete-event UTF-8 validation, HTTP/MIME whitespace, rejection of final
  speech request bytes after the intake deadline and final buffered or PCM
  response writes at expiry, Unicode mandatory speech
  breaks, pinned ASR ASCII/decode paths and lossless startup-cache identities;
  native chat's test-only console attachment and captured Unicode speech/SSE,
  editor and Find test summaries;
  TTS numerical/GGUF primitives, checked projection layouts, packed-half F32
  operand/range/long-sum controls and invalid sampler distribution rejection;
  and tools bounded intake, selected nonblank startup
  diagnostics, PE probing, release/Hexagon validation, target-family evidence
  and startup admission, component-aware ASR Visual Studio discovery with
  side-by-side installations and missing-component guidance, and Qwen-only
  reference-snapshot selection and the feature-gated native runtime-probe test
  handoff to the compiled library;
  native startup exit/descendant fixtures, transcript reflow/selection/anchors,
  cancellable HTTPS raw reads with CONNECT tunnel passthrough, late successful
  reads at the original per-read or aggregate expiry and independent direct
  `memchr` transport scans.
  Include the broker's single-poll forwarding of ready SSE prefixes, covering
  partial writes, immediate coalescing, exact byte caps and terminal framing.
  Verify the broker's spare-capacity request intake (`3570283e`) through its
  HTTP entry point. Cover independent byte and time limits, incomplete and
  surplus input, authorization before body intake and cancellation.
  Exercise the broker's borrowed TCP halves through loopback disconnect and
  reset. Cover complete and fragmented SSE lines through native chat, including
  mixed line endings, multiline data, UTF-8 rejection and terminal framing.
  Verify direct payload borrowing for complete LF-delimited single-line SSE
  events, including event names, error handling and the fragmented fallback.
  Cover shared speech LoRA authoring and loader validation, ASR checkpoint and
  constructor geometry, full-length 48 kHz WAV fallback, Markdown and SVG worker
  framing, DaisyRose memory estimates, locked sequential reads and synchronized
  file publication.
  Verify the Hexagon inventory alias correction and pinned-linker process-tree
  regression in the compiled owning lane, including cold Cargo host/target links.
- [ ] Qualify coordinated publication recovery and dispatch-only handoff. The
  original Prism v0.1.53 stage and
  [Runner v0.3.41 recovery publication](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/47479131237)
  were verified; retain v0.3.40's
  [failed portable source run](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/47477647613)
  and untagged `874df7e5` candidate.
  For the next coordinated release, verify that ordinary and failed prerequisite
  runs never create a Windows Release run, one exact green-source handoff
  dispatches one version-titled run, and a resumed operation never duplicates
  it. Test `-NoWait` after a confirmed dispatch with the reservation retained,
  and plain `-Publish` resumption through verified publication. Cross-check the
  coordinator and prerequisite reports against the exact
  registry and GitHub records, including the original operation and run
  identities, source, tag object, manifest and asset digests. Match the
  published executable to the owning release run's retained smoke receipt.
  Qualify rejection of ambiguous build artifacts and prerequisite attempts
  that change during artifact intake.
  Exercise resumption after a partial crates.io upload and an existing release
  run without creating replacement publications. Cover same-run recovery from
  partial drafts and ambiguous API responses, verify exact completed releases
  without writes and reject changed source, tag, metadata or asset identities.
  Verify rejection before asset upload when an observed tag disappears, moves
  to another commit or changes object at the same commit, or when `main` advances.
  Cover first publication with a tag created at finalization and rejection of
  an annotated tag response carrying the wrong object SHA.
  See the [release recovery contract](docs/releases.md#runner-publication-gates).
- [ ] **R1 — Qualify the current Runner release with its pinned Prism bundle.**
  Verify the full-lock digest check in the next
  [release smoke test](docs/releases.md#runner-publication-gates).
  Complete native Bonsai 2.5 model, state, resource, quality and device acceptance.
- [ ] Qualify the single-executable builder from a checkout and on a clean
  Windows ARM64 installation: double-click launch, visible native startup errors,
  stored/deflated package compatibility, duplicate ZIP entries, malformed compression
  and expansion limits on the released executable.
  Qualify direct publication of a verified bundle extraction stage, final-path
  verification, launcher-prefix identity on cache reuse, concurrent extraction,
  competing publication to one output file and tampered-version rejection.
  Verify cancellation during payload copying and cleanup of the unpublished
  stage in the released builder and launcher, including caller-lifetime admission
  at the packaged builder entry point. Cover cancelled bundle activation after
  final-path verification, preserving the previous selection and allowing a later
  retry.
  Measure cold bundle launch to first frame on X1.
  Verify no separately installed VC runtime or TTS inference DLL is required.
- [ ] **D1 — Qualify portable setup, repair and updates.** Cover fresh/custom data folders,
  automatic model/adapter/runtime setup, interruption/resume, corruption repair,
  pause/retry, disk/network/permission failures and independent speech retry.
  In owning Foundation and clean-device checks, verify packaged GUI launch,
  developer-console command access and mixed-version startup receipt fallback.
  Confirm typed model/speech startup parity, malformed-receipt rejection and
  updater Stop, queued approval and cleanup gating. Verify rejection of ambiguous
  startup and apply handoffs, including duplicate startup fields in both legacy
  and portable updates, and cleanup after a failed legacy receipt write.
  Include the shared deadline through verified cache hits, hashing, recovery,
  publication and cleanup; the follow-up local check stopped before compilation.
  Qualify portable replacement's shared copy/hash/publication deadline and
  in-copy cancellation from the held verified handle, preserving original bytes
  and removing unpublished sibling files. Synchronous native I/O remains
  nonpreemptible. Verify failed-start process cleanup gating for model and speech
  Retry, and explicit/deferred update gating after unconfirmed speech cleanup.
  Drive repeatable cases through the released entry points and assert receipt
  identity, original bytes, preserved settings, approved replacement and teardown
  directly. Use clean-device runs for the installation and replacement claims.
- [ ] Qualify the shared native Rust HTTPS replacement in its owning compiler,
  analyzer and regression lanes, then exercise Windows Schannel/system trust,
  proxies, CI baseline lookup with Windows system trust, patched-client address
  fallback, HTTPS-only credential-free redirects, interrupted and ignored-Range
  transfers, rejection of unsolicited partial responses on fresh downloads,
  strict length/range bounds, final chunk framing before completing a resumable
  partial, cancellation and aggregate deadlines through
  actual provisioning and updates. Qualify prompt stalled-body
  cancellation and worker joining with real Schannel and proxy connections;
  cached owner isolation coverage does not qualify these paths. Local checks
  establish no measured binary-size, latency or throughput improvement.
- [ ] Qualify automatic startup/15-minute release discovery, conditional metadata
  requests, compression, server-directed backoff and manual checks. Verify
  concurrent responses preserve an active server cooldown, metadata retries honor a
  peer's recorded cooldown and both cache locks share the same wait allowance.
  Cover paginated numeric/prerelease selection, incomplete/no-release/network failures,
  rejection of a missing publication timestamp on the newest numeric release,
  changed publication with cached manifest and checksum validators, and tampered
  staging/original bytes. Verify compact Settings with
  one action per update state, background download and a nonmodal restart nudge
  that preserves typing and generation. Qualify one shared confirmation only after
  initiating restart, cancellation without approval, Later and the Settings badge,
  deferred replacement on close without reopening, explicit replacement/restart,
  close during download or generation, renamed executables, original options,
  read-only targets, sharing exhaustion, restart failure, data preservation and
  rollback. Verify that obsolete cache pruning preserves the entire cache of a
  concurrently running bundle. Source and preview launches must stay silent.
  See [update behavior](docs/releases.md#update-and-remove).

## Application and daily service

### Actual-model acceptance

- [ ] **A1 — Qualify native Bonsai 2.5 PQ2 for daily use.** After C1, qualify the
  current-profile [acceptance package](docs/validation.md#actual-model-application-acceptance)
  from Foundation's hosted preparation mode with pinned runtime and model digests,
  strict Release analysis and production linking. Qualify the bounded same-run
  Foundation owner handoff for the prepared `bonsai25-pq2-no-adapter-row4`
  broker lifecycle case, including package mismatch rejection and whole-job
  power, deadline and cleanup. Verify power endpoints for each contained owner.
  Confirm authenticated readiness, Stop, disconnect recovery, acknowledged
  model/broker shutdown, descendant teardown, empty Jobs, released listeners and
  fresh-owner replay. Qualify startup timeout, failed-cleanup receipt retention
  and one shared absolute deadline in their owning controls. Cover pipe readiness
  at expiry, memory retries within the original readiness deadline, duplicate
  readiness `data` rejection, revocation after worker output closes, and Stop
  received during launch admission before model process creation. Verify
  inherited owner admission against the larger UTC/monotonic elapsed cost, including
  fractional expiry and a shorter inherited allowance. Qualify UI Stop/Retry
  and the [verified DaisyRose broker case](docs/validation.md#verified-daisyrose-broker-service)
  separately. Qualify the recovery options under B25-1.
  Run the compiled Stop/Retry control and exercise the released window with
  pending, confirmed and unconfirmed teardown, including Retry after alert
  dismissal and preservation of history, drafts and queued prompts.
  Verify the cleanup acknowledgment cutoff preserves the original outer-Job
  teardown allowance.
  Reuse the prebuilt case driver and typed receipts to check required events,
  exact case identity, readiness, recovery and terminal cleanup. Use prebuilt
  helpers within the original aggregate allowance, including power and cleanup.
  Check both clocks and aggregate/per-arm power, keep unknown power explicit and
  retain failed cleanup receipts. Block the next owner on unconfirmed teardown.
- [ ] Qualify native startup descendant-cancellation and bounded failure/output
  fixtures, visible child readiness diagnostics, exact root exit/capture summaries
  and pre-cleanup status/teardown receipts. Preserve a single cleanup allowance
  through explicit preparation stop and contained-process destruction, including
  failure and unattempted-drop controls. Run the occupied-port worker-stop and
  pipe-teardown ordering regression in the owning compiled lane. Keep raw
  compiler captures out of presentation. Close the focused compiled
  controls and owning-lane checks; the [local workload](docs/evidence/daily-use-readiness.md)
  supplied no passing Rust-test verdict.
- [ ] Qualify source-launch first frame/readiness, staged text/speech setup,
  bounded parallel artifact preparation, runtime/broker overlap, peer cancellation
  and descendant cleanup. Measure cold and unchanged launches separately, including
  X1 whole-file SHA-256 with one pending prefetch hint and speech-build contention.
  Verify exact large-file digest and short-tail coverage, mapped/buffered fallback,
  cancellation with an in-flight hint and a full hint queue, and matched-power
  startup cost on the same runtime, model and launch profile.
  Exercise peer-triggered model hash cancellation for runtime, adapter and
  projector rejection, including the reported peer failure and worker joins.
- [ ] Qualify all native UI flows at normal/minimum window sizes, display scaling,
  high contrast, keyboard/IME input and with assistive technologies under the
  [application guide](docs/development-guide.md#native-chat-app). Run the
  [reference-guided controls](docs/validation.md#candidate-reference-guided-controls)
  for process-bound Settings focus and backward multilingual selection through
  Delete, Undo and Redo. Extend the native desktop fixture to drive the shipped
  entry points and check UI Automation roles, names, focus, state and input
  ownership, real IME composition/commit/cancel, bidi selection and clipboard,
  and the measurable layout and contrast checks. Keep preview and packaged
  verdicts scoped to their entry points. Drive fixed desktop scripts and check
  expected Narrator utterance content/order from actual captured announcements,
  system IME text/selection transitions and bidirectional glyph/selection
  positions against known fixtures. Check control visibility, bounds, overlap,
  clipping, reachable actions and the existing 4.5:1 text contrast minimum at
  declared sizes and DPI/theme combinations, using theme-resolved colors. Measure
  input-to-present and frame latency against frozen responsiveness bounds. Use
  an independent vision/audio-capable agent with captured
  pixels/audio and a frozen rubric for residual appearance/announcement checks
  not covered by instrumentation; keep missing observations pending rather than
  inferring accessibility from UI Automation alone. Follow the [mechanical and
  agent-decidable gates](docs/validation.md#mechanical-and-agent-decidable-gates).
  Complete final-source native UI analysis and named ergonomics, appearance,
  profile, reader-size, Settings, deletion, context/Thinking and iteration controls.
  Verify first-frame shortcut and Escape ownership in audio setup help and
  background Find and composer input suppression when conversation dialogs open.
  Use [optional capture recipes](docs/validation.md#focused-local-checks) as needed.
- [ ] Qualify shared error selection, full-message Copy error, details/startup
  dialogs and Retry with simultaneous setup/model/speech/audio/update failures,
  preserving the composer and modal shortcut ownership. Include the `#49`
  copy-on-activation control in owning compiled checks and actual-model use.
- [ ] Qualify [long-chat recovery](docs/ui-architecture.md#long-drafts-and-context-guidance)
  on X1/X2. Cover whole-turn request windows across count, image, encoded-byte
  and exact tokenizer limits, including a current turn that cannot fit by itself.
  Verify Standard, Auto-continue and Extra effort, including bounded continuation
  window reductions, direct answers after incomplete plans, and retained complete
  drafts after empty reviews. Verify retained context estimates against a full
  history scan across continuation appends, compaction and history drops. Include
  Unicode reasoning, images and system instructions, with matched-power X1
  request preparation observations. Use actual complex prompts to distinguish
  canonical request-size/schema rejections from counter/generation stage failures.
  Preserve drafts/history and require confirmed cleanup before model retry.
  Qualify the pinned Prism ordinary-request deadline correction with long-prefill
  completion, stage/cause diagnostics, explicit diagnostic deadlines, Stop and
  cancellation, and bounded intake/writes. Measure the supplied modest critique
  prompt before selecting prefill optimizations and keep its private text out of
  evidence. Confirm Stop during admission, preservation of the current prompt
  and active memory, and incomplete or ambiguous disconnects without automatic
  replay. Cover stalled uploads and terminal framing, broker
  exit during prefill, acknowledged reset after stalled client delivery, and
  full allowed SSE prefixes before size rejection. Verify retained draft reasoning,
  queue ownership while browsing, verbatim restoration when editing a queued
  draft, and branch bindings across rolling count and
  byte limits. Reopen large encrypted workspaces, legacy snapshots, backup-only
  saves and preserved checkpoints. Exercise tampered chunks, interrupted writes,
  large interrupted multimodal turns, background snapshot encoding and
  save-limit feedback through the normal UI. Verify that shared transcript text
  preserves the queued snapshot through append and replacement. Cover source
  insertion and complete rejected or interrupted draft restoration. Measure X1
  frame latency during large-workspace saves and retention during streaming.
  Before raising serialized request limits, coordinate Prism server/message/
  tokenizer/worker limits with Runner request/recovery bounds and qualify
  Unicode and escaped byte limits alongside exact token limits.
- [ ] Qualify compact message headers, thinking expansion, speech/iteration
  controls and native Markdown responses: headings, nested emphasis/lists/quotes,
  code, task lists and text-column tables; Unicode selection, original-source
  Copy/export/recovery, rendered Find mapping and source display for hidden-syntax
  matches, malformed/streaming input and bounded plain-source fallback. Keep
  native accessibility, X1/X2 responsiveness and complete CommonMark claims
  separate from focused supported-subset checks.
  Include native regular/bold reading faces, all six heading sizes, line/paragraph
  spacing, nested list/quote prefixes and full-width code surfaces in Light, Dark
  and Windows high contrast, including width/DPI/reading-size reflow and Find
  highlights over code. Focused source controls do not establish device acceptance.
- [ ] Qualify the persistent offline Markdown worker's MXC/PSEC admission and
  denial controls, one-process/memory limits, bounded binary IPC and trusted-parent
  validation. Cover malformed/stale results, queue backpressure, worker exits and
  timeouts, failed cleanup and window-close teardown; require plain-source
  availability after failure without in-process parsing. Qualify actual native
  network/loopback/file/device/desktop/child denial and boundary overhead separately
  from portable parser/DTO regressions. Complete final-source strict native
  analysis and named regressions, including minimal child-environment contents.
  Include the configured headless broker image's production handshake/Unicode
  regression, private-entry direct-invocation refusal, pure `bonsai-markdown`
  parsing without native UI/graphics imports, and the six-key minimal environment
  with private `LOCALAPPDATA` in owning native acceptance. Verify recovered
  responses format before model preparation and after model setup failures using
  the launcher's prepared image, including explicit nonadjacent broker paths,
  initial bottom scrolling, offscreen backlogs and the under-one-second rendering
  target. Require the first formatted viewport before model and TTS work and
  unchanged-source asynchronous layout invalidation and repaint after request
  admission in an idle window. Include the source launch's
  early broker build and preserved source-lock provenance; explicit parser warmup
  without a source request, readiness before model and TTS preparation in staged and
  direct configured launches, responsive browsing/drafting during the handshake,
  and terminal-failure release of setup without parser retry. Older launchers
  without an image handoff retain deferred formatting. Parser entry must precede
  model, credential and network setup. Retain actual child exit state before cleanup
  when diagnosing failed startup or pipe exchange.
- [ ] Qualify Settings scope, compact/wrapped navigation, persistence, generation
  locks, adapter disclosure, diagnostics, scrolling and Close/Escape focus return.
  Assert the documented visible/reachable navigation, focus and enabled-state
  matrix at normal and minimum dimensions, not a subjective style preference.
- [ ] Qualify responsive sidebar/drawer/hide/reopen behavior, stable manual width,
  branding/footer contrast, narrow composer controls, reading size/width and
  appearance persistence across restart and conversation-saving opt-out.
  Check documented sidebar mode/width, reading size/width and theme transitions
  from geometry, resolved colors and persisted values.
- [ ] Qualify more than 16 conversations, branching/saving/reopening, virtualized
  live search and bounded encrypted storage while preserving drafts, settings,
  history, selection and keyboard focus.
- [ ] Qualify edited/regenerated/interrupted reply branches, Continue and exact
  committed-prefix submission through Stop, recovery, background ownership,
  completion races, eviction and capacity limits. Include visible Retry response,
  same-card unanswered retries, preserved composer/cursor, interrupted-answer
  branches and explicit Reload model without automatic resend.
  Exercise exact multimodal regeneration after the visible prompt is evicted,
  including image-only and video-keyframe inputs, vision gating and Stop recovery.
  Verify verbatim text-only regeneration and same-card Retry after eviction.
  Cover reconstructed branch prompt cards and their committed image bindings.
- [ ] Qualify composer context estimates/rings and pending states through draft,
  reasoning, branch and recovery changes; preserve Extra effort first-pass scope,
  reply settings, Start fresh and authoritative broker rejection.
- [ ] Qualify conversation switching/creation/deletion during startup, generation
  and failure: preserve drafts/cursors, route hidden responses/rejections to their
  owner, show vertical response activity only on the generating owner's sidebar
  row and keep speech readiness independent of text readiness. Cover backward
  Unicode selections across conversation switches and background rejection.
- [ ] Qualify encrypted conversation, window and voice-profile persistence,
  opt-out, unreadable-byte preservation, monitor/DPI changes and no automatic
  request replay, microphone capture or playback after restore.
- [ ] Qualify Qwen3-ASR microphone permission, recording beyond 25 seconds
  with pause-segmented recognition and explicit Finish,
  autodetection, cancellation, draft insertion and explicit chat submission. Cover
  unavailable-model drafts, late results, ASR/TTS exclusion and recorder cleanup.
- [ ] Qualify microphone model preparation after permission and successful
  recording startup: loading/capture overlap, empty/invalid final clips,
  denied/revoked permission, Stop/read-aloud/switch/close during loading,
  generation ownership and no premature upload, transcript or idle lease.
  Measure cold and repeated microphone completion latency with matched power.
- [ ] Qualify the 30-second successful-input ASR lease: state reset, authenticated
  readiness/listener ownership, monitoring and cancellation/failure/expiry release.
  Compare repeated-input latency/resources with cold loading under matched power.
- [ ] Qualify source-built ASR DOTPROD/I8MM selection against ARMv8-A: independent
  feature discovery, unknown-feature fallback, cache separation, complete
  transcript parity and matched microphone/file latency.
- [ ] Qualify audio-file picker/paste, supported Windows decoders, rate/channel
  conversion, long files, unknown/changing-memory admission, full transcripts,
  draft insertion, editable-draft review, explicit ordinary submission and preserved drafts without
  deferred Send under the
  [audio contract](docs/streaming-resources.md).
- [ ] Qualify persistent sequential Media Foundation decoding, one-segment
  lookahead, exact EOF/tail coverage, pause-aware cuts, failure/cancellation/flush
  cleanup and transcript-viewer behavior. Measure total import latency and
  boundary-word accuracy before making benefit claims. Run the named pause-boundary,
  segment-conservation, sequential-decoder and sequential-stream controls and
  final native analysis on the settled source.
- [ ] Qualify speech after X1/X2 data-directory moves, CPU-feature or Windows
  changes, retaining pinned-model loading/tokenization/sampling, workspace/lease,
  the S1 audio quality and S3 transcript gates and lifecycle checks.
- [ ] Qualify [Bonsai 2.5 `mmproj`](config/bonsai-2-5-27b.lock.json)
  verification and provisioning, offline reuse of verified cached projectors,
  the `768 MiB` reserve, and `--no-mmproj` across X1/X2 memory configurations.
  Exercise image and video-keyframe turns and advertised modalities in native
  PQ2/PTQ1.
  Qualify suffix/projector coexistence on the pinned Prism release, projector
  suppression on older suffix runtimes and text-only profiles, composer loading,
  draft staging during model preparation and encrypted attachment persistence.
  Use repeated PQ2 failures against held-out known image answers to decide whether
  `DR-Alt` is warranted. Check the required features survive Runner's normalization
  against fixed region/feature fixtures or independent image-capable agent review
  of the exact normalized bytes; missing or ambiguous feature evidence stays pending.
  [ZwZ2 baseline procedure](docs/daisyrose-composition.md#zwz2-vision-donor-screen)
- [ ] Qualify full selected context/output, long histories, speech, offline
  restart, memory pressure and recovery. Independently exercise requested
  `bounded_history` and `stalled_consumer` workloads under the acceptance contract.
- [ ] Extend [transcript/Find](docs/streaming-resources.md#native-chat-and-transcript)
  device acceptance through appends, replacements, switches, eviction, Unicode
  wrapping, saturated results, selection and queued navigation. Qualify bounded
  variable-height reflow and stable reading/Find anchors through width, DPI and
  font changes, including one oversized selectable message and deferred layouts.
  Exercise retained plain-source blocks during unavailable or size-limited
  Markdown formatting, including split CRLF, active Find and parser recovery.
  Qualify retained layouts across Markdown parser revisions with shared settled
  parts, changed tails, image numbering, buffered raw paragraphs and Find or
  style changes. Verify cached cumulative block heights and Find coordinates
  across streaming appends, width reflow and replacement. Measure X1 streaming
  frame work with matched power.
  Verify the single-pass Find segment lookup across mapped text, unmapped
  text and images, with unchanged underline, anchor and queued-scroll results.
  Qualify retained plain-source blocks with active Find, including new tail
  matches, prefix-boundary matches, query changes and cached source coordinates.
  Cover Find/sidebar query synchronization, Unicode, long and title-only
  results, Clear/Close, focus and preserved local Find edits/navigation across
  live changes, including sidebar padding edits and Enter during a streaming
  append. Verify the `#50` streaming Markdown prefix and paragraph dispatch
  across the minimum and adaptive delays, including split CRLF and blank lines
  containing spaces or tabs, in owning checks and actual-model use.
- [ ] Complete signed-distribution acceptance: binary provenance, dependency and
  license notices, clean-machine prerequisites, installation, upgrades and rollback.
  Compare signatures, artifact and dependency locks, and shipped notice inventories
  automatically. Check changed trust or license obligations against independently
  pinned policy and primary-source license/notice evidence; unexplained or
  unsupported changes fail admission, while changing policy requires separate
  authorization.

### Native application improvements

- [ ] Qualify long-draft editing on X1 under the
  [native editing contract](docs/ui-architecture.md#candidate-native-improvements).
  Cover block comparisons and changed-span replacement, equal-block and Unicode
  boundaries, empty replacements, exact context estimation, bounded retained
  undo bytes, atomic oversized-edit rollback at the scratch limit, IME composition,
  selection/cursor restoration and undo/redo recovery, including Undo with Paste
  in the same input frame and preservation of successful Undo or Redo when a
  later paste in that frame exceeds the limit.
  Attribute draft edit work and measure keystroke-to-frame latency with matched power.
- [ ] Qualify [native branch comparison](docs/ui-architecture.md#candidate-native-improvements)
  in owning CI and interactive desktop use. Exercise cancellation inside long
  Unicode spans and source verification. Verify that composer edits and changed
  history prefixes disable acceptance, append-only history retains its valid
  prefix, and replacement requires an explicit action.

### Isolation, transport and recovery

- [ ] Qualify the [input capability boundary](docs/sandboxing.md#input-capabilities):
  exact selected-file/ancestor lifetime, offline same-executable MXC decoder,
  native Media Foundation under Win32k denial, denied unrelated files/devices/
  networking, malformed/flooded/truncated pipes, Stop/close and confirmed teardown
  or bounded quarantine. Cover portable and installed app identities and Windows
  microphone consent/revocation independently; no in-process decoder fallback.
  Qualify AppContainer `--attachment-import-worker` WIC image normalization and
  Media Foundation sequential video keyframe extraction independently of audio
  decoding. For both attachment modalities, verify Win32k, network and
  unrelated-file denial, multi-file COM picker bounds, bounded pipe framing,
  cancellation/deadlines and confirmed Job teardown.
- [ ] Qualify [negligible boundary overhead](docs/validation.md#boundary-overhead-acceptance)
  for existing microphone/file, process, artifact/credential and authenticated
  transport paths as well as new isolation. Measure cold setup separately from
  representative warm operations, with the 1% warm-operation target, identical
  inputs, independent correctness and eligible power conditions. Source work/
  allocation controls and removed duplicate probes alone provide no timing verdict.
  Include directly written broker-pipe frame batches for long canonical count
  and generation requests. Verify wire parity, queue bounds, backpressure,
  buffer reuse, flush and reset, including full 64 KiB writes with a shortened
  fourth frame. Verify directly filled reply packets across split and back-to-back
  frames, truncated payloads and buffer recycling. Measure transfer to the start
  of prefill and streamed reply delivery with matched X1 power. Independently
  qualify Prism's direct large private request intake (`13fbb30`) for count,
  generation and warm requests. Verify fragmented and coalesced bodies, declared
  lengths, truncation, trailing bytes, deadlines and exact canonical parity over
  the broker pipe. Include the broker's content-based canonical buffer reservation
  for compact, escaped and whitespace-padded prompts in long-request intake timing.
  Measure long-request intake on X2 with matched power.
- [ ] Establish [restricted inference authority](docs/sandboxing.md#worker-authority):
  approved read-only artifacts, bounded private cache/temp, denied unrelated
  files/credentials and egress, broker-only communication and no same-user bypass.
  Offline `--broker-pipe` transport (`SB2PIPE1`/`SB2OKAY1`, `KIND_SERVER_READY`,
  `KIND_RESET`, `KIND_VERIFIED_SECTION`), `PrivateCredentials::create_frontend_only`,
  `OwnedProcess::start_sandboxed_broker_pipe_with_sections` (`SandboxNetwork::Offline`,
  6-entry minimal environment, pre-resume kernel `TokenIsAppContainer`/`GetAppContainerFolderPath`
  verification, `64 MiB`/`1_024`-entry private storage ceiling), `BROKER_PIPE_RELEASE`
  (`0.1.35`), and `inference-authority-v1` fixture/tooling support are wired
  end-to-end. Qualify `inference-authority-v1` in sandbox CI and verify actual-model
  X1/MXC loading, atomic Job limits and exact identity without weaker fallback.
  Evaluate typed effective-policy, case and teardown receipts against the reviewed
  authority matrix. Require the matching sandbox and actual-model verdicts;
  changed permissions outside the declared matrix or unexplained results fail
  admission rather than relying on an informal sign-off.
- [ ] Qualify trusted-host artifact ancestor sharing and nested rename/DELETE
  regressions through native/AppContainer integration; host guards must outlive
  contained readers and preserve their narrower rights. Exercise successful
  sibling publication while host guards are retained. Compare Codex's
  [no-reparse handle controls](docs/research-register.md#reliability-and-distribution-references)
  as an independent review source for staging/ancestor mutation races.
- [ ] Qualify parent-drained stdout/stderr's hard 16 MiB per-stream cap,
  read/write/panic failure, complete tail retention and shared-deadline cleanup.
  Qualify the separate source-bound `log-capture-v1` workload for stdout/stderr
  flood and normal-exit tail/file release, preserving the original six-case
  authority workload and each original deadline. Independently bound scratch and
  PSEC-private temp storage; qualify exhaustion, diagnostic/credential retention
  and owner-loss cleanup.
- [ ] Qualify the [broker contract](docs/broker-policy.md): authentication, numeric
  loopback, Host/Origin/routes, rejected tools/loading/overrides, queue/byte/token
  bounds, rate limits, absolute operation deadlines and disconnect/stalled-consumer
  cancellation. Cover complete 429 responses, constant-space draining and explicit
  resend without replay; ordinary generation retains no elapsed-time cap. Include
  the `#8` queue-wait cancellation (`AcceptedChat::serve`, `poll_peek`), broker
  schedule model and UI `50 ms` TCP connect slices in owning compiled checks,
  with live long-prefill HTTP Stop/disconnect and UI cancellation in actual-model
  acceptance.
- [ ] Qualify actual-model [streaming/audio resources](docs/streaming-resources.md):
  ready prefixes, chat/speech overlap, PCM/WASAPI reuse, final-storage intake,
  fragmented framing, caps/tails/truncation, failed writes, device invalidation,
  Stop/recovery, task latency and peak memory. Include `#8` `Worker::settled_within`
  and the `speech-tts` cooperative `CancelHook`, plus `#50` incremental TTS
  segmentation, in owning compiled checks and actual-model use.
- [ ] Generate and independently verify exact-artifact Bonsai 2.5 and NariQ
  inventories with [`gguf` control-inventory](tools/bonsai/README.md#control-token-inventory).
  Use the compiled exact-set comparison to verify both directions against the
  broker's independently pinned guard fixture. Classify new or reclassified
  spellings from immutable tokenizer metadata, template use and independent
  parser/tokenizer controls; bind each agent decision and its source evidence to
  positive and negative regression cases. Leave unexplained differences pending.
  Qualify native count/generation sessions for escaped and
  split text, history and reasoning, accepted lookalikes, fixed-400 recovery and
  canonical request parity. Retain the existing 33-spelling Swift fixture for
  its bound tokenizer and keep the Qwen reference vocabulary controls independent.
  See the [token contract](docs/prism-upstream-tests.md#chat-parser-and-tokenizer-contracts).
- [ ] Qualify load/allocation/backend-loss recovery, bounded restore attempts and
  unchanged workspace on failure, with no restart loops, silent profile changes,
  corruption or automatic cloud fallback.

### Durable qualification evidence

- [ ] Before retiring current-checkout historical Swift/Orca and registry CPU
  scorers, rehearse retrieval and replay for the
  [inventoried consumers](docs/validation.md#historical-scorer-replay) with the
  producing revision and exact retained evaluator. Verify a complete real packet
  and rejection of changed inputs. Qualify the scorers' exact parsed-byte digest
  binding and BOM-bearing admission with the original packet, including independent
  pins for Swift/Orca and PTQ1 evidence and human reviews and the runtime-promotion
  manifest. Include rejection of duplicate fields in pinned evidence and reviews,
  positional promotion provenance and BOM-only completed-gate reports.
  Script the offline retrieval, digest checks, original invocation and
  changed-input rejection with the exact retained evaluator. Preserve the
  current-source X1/X2 comparison and its independent replay controls.
- [ ] Deploy native `evidence-archive` selection/seal/restore to durable owner
  storage, finish CLI/analyzer/guard acceptance, capture selected required bytes
  before artifact expiry and rehearse digest-verified retrieval without the
  original runner. Follow [evidence retention](docs/validation.md#evidence-retention)
  and retain independent reviews and losing/no-go outcomes. Qualify the packaged
  rejection replay, ambiguous archive input, slash-form UNC path rejection and
  scorer/restore tamper controls in owning CI. Use the original evaluator and
  authentic packet for the independent offline handoff.
  Validate typed records against the native selection from each reviewed
  consumer inventory before sealing. Require allowed credential-free fields
  and known replay consumers; exclude unstructured or potentially sensitive
  output until independently classified from its exact bytes. Never treat a
  redaction scan as authorization to retain private data; if required replay
  bytes cannot be admitted, keep the associated gate pending.
  Verify retrieval and independent replay with the separately retained manifest
  digest. Keep required raw bytes, including review inputs and losing outcomes.

## Runtime and correctness

- [ ] **R2 — Qualify settled Prism source.** Complete pinned-compiler Foundation
  checks for all 12 crates: strict Release Clippy/rustdoc, tests, builds and
  public-reference intake/lifetime controls under [Prism conformance](docs/prism-upstream-tests.md).
  Retain the Windows ARM64 verdict for `stream_index_reads_sparse_gguf_across_four_gib`,
  including mapped/buffered reads and truncation rejection.
  Verify Foundation scheduling and source-package/Hexagon caches on matching
  hosted images, preserving complete correctness, input mutation, packaging
  and independent ABI/SDK obligations. Compare named reference cases, inputs,
  geometry and order, numerical tolerances, exclusions and unsupported outcomes
  with independently pinned inventories. Report changed coverage and assumptions
  as explicit differences; require independent source-backed justification and
  counterexamples before admitting a revised inventory, or retain the original
  gate. Preserve the linked gates' independent execution and replay.
- [ ] Qualify released private HTTP and internal-worker counting, adapter
  readiness/scales, active-graph cancellation, reset/rollback and stale-state
  rejection, with independently retained Prism-owned receipts.
- [ ] Run `swift_model_check rollback` on a source-bound Bonsai 2.5 PQ2 build.
  Compare every token/logit and complete KV/GDN/convolution bits before reset,
  then compare continuation against fresh computation under the
  [runtime contract](docs/native-rust-engine.md).
- [ ] Qualify scalar/NEON full-context and output behavior, multi-rank writer
  basis, no-adapter/zero-scale identity, nonzero effect, sampling, termination
  and full-state lifecycle for the selected Bonsai 2.5 profile.
- [ ] **R3 — Share complete-state/fault tooling.** Complete the [independent
  restore, transfer and rendered-token controls](docs/validation.md#r3-restore-and-cache-hit-controls)
  for each supported path, with logits, KV/GDN/convolution, sampler, adapter and
  resource verdicts. Attribute state-copy traffic before removing copies.
- [ ] Use batch-one attribution to select allocation/copy work. Qualify existing
  reset checkpoints, top-20/finite-logit checks, adapter/attention changes,
  immutable logits and BPE/special parsing under the
  [engine contract](docs/native-rust-engine.md) and
  [Hexagon execution contract](docs/hexagon.md).
  Verify borrowed Swift prompt rendering preserves exact rendered bytes and
  token IDs, role rewrites, variable overrides and input bounds. Verify request
  sampler setup preserves seeded tokens and rollback after cancelled delivery
  with one fewer snapshot. Verify the joined Swift top-p cutoff and draw-weight
  sum against the separate steps, including retained and discarded probability
  bits, singleton draws, reset and fallback. Attribute any complete-request
  benefit separately. Include Prism's ARM64 block-maximum filter (`063d330`)
  in top-k and greedy sampling comparisons with sparse and dense contenders.
- [ ] Qualify tiled CPU prefill (8/16/32/64 tokens), spin-then-park workers,
  grouped packed-KV attention, `--cpu-prefill-gdn wy-f32` and mixed placement
  with resident Hexagon decode. Bind the runtime, packing, cache, worker policy
  and adapter. Verify scratch/admission, complete state, cancellation, fallback
  and whole-request benefit on X1/X2. Extend tiled consumers only when runtime
  correctness and current-source CPU comparisons establish a gap. Preserve
  transformed bases, causal state, bounded scratch and rollback.
- [ ] Qualify six-head/paired-token score/value reuse. Extend score/value or
  online-softmax work only if selected-context attention is a measured bottleneck.
  (Prism commit `9dca673` additionally added zero-spill 2-pass `dot_pair_six_neon` /
  2-key `dot_two_keys_six_neon` decode, once-per-group F16 score pre-packing, and 2D
  `(token_chunk, kv_head)` prefill parallelism (`0 ULP`).)
- [ ] Qualify explicit [latest-prefix reuse](docs/native-rust-engine.md#latest-prefix-reuse) across service,
  broker and UI: edited/switched histories, scale changes, cancellation/faults,
  fresh-state parity, bounded eviction/resources and repeated-history benefit.
  Include the [vLLM checkpoint review cases](docs/inference-algorithms.md#hybrid-cache-reuse-and-speculative-state):
  allocated-but-unwritten checkpoints, complete recurrent/convolution history,
  and shared attention prefixes without a usable matching recurrent checkpoint.
- [ ] After `latest-prefix reuse` acceptance, qualify the exposed sparse
  multi-branch checkpoints (`--prompt-reuse prompt-end-and-latest`,
  `--prompt-reuse-checkpoints 1..=8`, `--prompt-reuse-checkpoint-bytes`) on
  edited, regenerated and switched conversations. Check count and byte limits,
  complete recurrent-state restoration, bounded RAM and multi-turn TTFT.
  After reuse and tiled-prefill parity, use the
  [split-and-resume baseline](docs/inference-algorithms.md#split-and-resume-prefill-checkpoints)
  to decide whether to prototype interior exports. Keep state-only stops and the
  split fallback, and require fresh-state, continuation and retained-byte checks.
- [ ] Qualify the batched verifier and sampled suffix on Bonsai 2.5: per-position
  logits, sampler/RNG progression, checkpoint admission, accepted-prefix
  restoration, EOS/Stop/failure and complete-cycle benefit.
  Compare `#30`–`#34` and `#36` against single-token decode on X1/X2 before
  default enablement. Retain `SpeculativeStats` proposed/verified/accepted
  histograms, `replay_steps` and `VerificationLimits` stop/cap truncation.
  Qualify the broker's authenticated `speculative.n_max` override with the
  pinned runtime. Cover omission, serial opt-out and the admitted width cap,
  identical count/generate requests and schema rejection on a serial launch.
  Compare Prism's leading-draw short circuit against the prior verifier on
  matched source and sampling inputs. Verify that a leading mismatch or Stop
  skips an unused tile when the target logits are ready, with exact RNG and
  committed state. Cover both carried recurrent state and pending correction
  anchors, and reconcile target evaluation counts with executed work.
  Include the exact suffix index without empirical continuation counts
  (`ac14d8e`). Verify proposal source positions and cursor decisions across
  extensions, branch switches and failed delivery, including multimodal history.
  Attribute index setup and update cost separately from target verification.
  Qualify the later source's direct GDN and convolution commit for fully
  accepted tiles against deferred replay, including tiles after a carried
  prefix, mixed acceptance, Stop and cancellation. Compare the fused final
  prompt tile at short tails, exact tile boundaries and reused prompts.
  Attribute replay savings to decode and the fused prompt pass to first-token
  latency on matched-power X1/X2 complete requests.
  Qualify request-local suffix index updates at long occupied contexts, across
  edited prompts, rollback and serial bursts. Compare proposals, emitted tokens,
  sampler state and complete graph state with full-prefix synchronization.
  Under the [speculative replay contract](docs/inference-algorithms.md#speculative-suffix-replay-folding-and-adaptive-gating),
  compare folded replay state and logits with eager replay, including flush on
  serial exit, Stop, cancellation, deadline and checkpoint capture. Check the
  moving source cursor, adaptive break-even gate and exact sampler/RNG order.
  Before enablement, measure matched-power whole-request benefit separately for
  standalone Bonsai 2.5 creative prose and DaisyRose coding/copying.
  Qualify folded GDN carry without the duplicate state-matrix scan. Check exact
  state bits, poisoned scratch, invalid extents and late nonfinite results on
  native ARM64 and the feature-disabled path. Measure matched-power complete
  requests that exercise carried replay on X1/X2.
  Qualify single-token correction blocks that publish carried GDN/convolution
  state and correction logits together. Compare against flush-then-decode at
  the output cap, before serial bursts and after an unmatched lookup. Confirm
  exact sampler continuation, checkpoint state and cancellation rollback.
  Include transactional grammar speculation (`#38`) in owning hosted CI and
  actual-model parity. Bind grammar cursor and rejection-sampling masks to
  atomic KV/GDN/convolution/sampler rollback on rejection, Stop and failure.
- [ ] After fixed-width sampled and folded replay parity, compare short suffix
  chains and bounded adaptive widths under the
  [full-cycle screen](docs/inference-algorithms.md#full-cycle-verifier-width-screen).
  Screen a published Bonsai DFlash2 drafter separately when compatible weights
  are available. Charge target features, shared embeddings/head,
  adapters/tokenizers, both models and rejected work under
  [speculation contracts](docs/inference-algorithms.md#hybrid-cache-reuse-and-speculative-state).
  Consider `#35` embedding/head sharing only for a compatible Bonsai 2.5
  drafter, with exact target weight, tokenizer, transformed basis, scale,
  adapter, feature order and mask identities. Require atomic
  KV/GDN/convolution/sampler rollback and complete-cycle benefit.
- [ ] Apply reviewed [cache/batch/transfer planning](docs/inference-algorithms.md#cache-batch-and-transfer-planning)
  to selected consumers: complete page identities, one cache owner, bounded
  transfer queues, terminal completion and cancellation before publication/reuse.
  Qualify fault paths, resources and whole-request benefit.
- [ ] Consider FP32 factor buffers or SpecLA/TreeWY/RecoverSSM recovery only for
  measured state/checkpoint cost; preserve complete checkpoints and numerical scope,
  and require a `T15` Crouzeix numerical-range error certificate
  ([open math conjectures](docs/open-math-conjectures.md#gated-deltanet-non-normal-stability-and-recurrent-state-capacity))
  before implementing any truncated-Neumann / multiplication-only GDN inverse approximation.
  Consider `#37` delayed recurrent updates (`ReplaySSM`) only for measured
  state-copy traffic. Bind ring cursors, pending inputs, materialization
  boundaries and weight/feature/mask identity to the checkpoint. Require atomic
  KV/GDN/convolution/sampler rollback and complete-cycle benefit.

## Complete C++ retirement

- [ ] **S1 — Qualify Rust TTS.** Compare pinned Q8/Q4 models against independent
  complete graph/cache/code/PCM observations using the
  [speech acceptance workloads](docs/cpp-retirement.md#speech-acceptance).
  Close tokenizer/sampler, voice identity, Design/Base lifetime, cancellation,
  recovery, audio quality and resources; diagnose the latency regression with
  matched power. Apply objective spoken-coverage, waveform, gap/underrun and
  timing checks to the complete clips and live playback under the [speech
  packet](docs/daily-use-review.md#speech-listening-packet). Apply the existing
  rubric to the remaining intelligibility, pronunciation, prosody, voice
  consistency and audible continuity dimensions using independent blinded
  audio-capable agent review of exact audio; absent suitable audio observations
  remain pending. Mathematical controls and replay tooling do not close model
  acceptance.
  Include owning compiled CI and actual-model validation of `#8` (`synthesize_*_cancellable`)
  and `#45`–`#48` (`sampling.rs` finite/`f64`/`Option<usize>` greedy and repetition-penalty
  ordering, GGUF `TYPE_BOOL`/UTF-8/`INT32` `general.alignment`/bounds, and scalar-boundary
  multibyte Unicode whitespace scanning).
- [ ] Qualify the [native Q8 transport](tools/hexagon/native_rpc/README.md#q8-matrix-preparation-and-immutable-placement)
  under contained HTP0 execution and owning hosted compilation. Bind Q8
  tensor/solver mapping and exact source/model/package/catalog/driver/VTCM/
  loaded-DSP admission; qualify signed arithmetic, correlated completions,
  buffers, cancellation, teardown and TTS/shared-KV integration. Simulated native
  transport, fixed F32 and guarded-Q2 controls do not qualify speech state.
  First supply a reviewed session-bound provider for exact loaded-DSP bytes and
  effective usable VTCM; package/URI selection and capacity attributes cannot
  supply those missing observations. `Q8HvxQuantizationOracle` covers independent
  host HVX (`0x2008` binary16/QF16) quantization arithmetic controls; still derive
  and freeze independently justified scalar projection-error tolerances for
  ordinary speech activations from numerical/reference controls before capture,
  then qualify actual signed-path error on device independently of the exact diagnostic
  subset. Verify cancellation and the original absolute work deadline through
  controlled oracle preparation and final review, preserving native cleanup reserves.
- [ ] **S2 — Qualify Rust ASR for production.** Compare the default Rust graph
  and service against independent pinned Qwen3-ASR 1.7B observations. Complete
  the owning hosted Rust-only build/link and preserve independent frontend,
  numerical and tokenizer controls. Qualify transcript/state, microphone-to-chat
  submission, quality, cancellation, lifecycle and resources on X1 and X2.
  Supply a reviewed upstream numerical observation ABI and capture every generation
  step's raw logits and complete all-layer committed KV through the bounded packet
  writer; current debug output and device argmax cannot populate the complete
  independent replay.
  Qualify the prebuilt source-bound replay consumer with actual independent
  packets, matching provider identities and the original owner clock/power scope.
  Keep `ProductionQualified: false` until this acceptance is complete.
- [ ] **S3 — Qualify speech & kernel Tier 2 performance, memory, and reliability lifts.**
  Cover the [speech kernel and mapping controls](docs/cpu-kernels.md#speech-kernel-mapping-and-k-quant-source-controls-pending-modeldevice-qualification),
  including exact and disabled-feature projection paths, verified model mapping,
  worker and workspace reuse, packed KV, fused and tiled speech graphs, TTS
  streaming codec and speaker conditioning, and ASR frontend, encoder and live
  transcription behavior. Qualify paired TTS GQA key-score and value-row tiles
  with ARM64 and fallback bit parity,
  including score maxima, signed zero and uneven tails. Qualify reused stochastic
  weights and cumulative draw boundaries against the captured sampler controls.
  Qualify the single-dispatch DAC residual convolution across chunk lengths, scalar/ARM64
  paths and channel-parallel dispatch. Verify warm Base TTS assistant-role
  projection reuse, including exact token keys, boundary-token misses, prompt
  parity and cancellation. Qualify borrowed DAC PCM in 1/2/4/8-frame streaming
  callbacks, complete and overlapping decode, and cancellation before delivery.
  Verify fused DAC stage activations against separate passes for PCM and streaming
  state bits, including short chunks and scalar/parallel paths.
  Qualify fused ASR query/key RMS normalization and rotary embedding for single
  decode and causal prefill, including exact rounding, tails, nonfinite rejection
  and rollback. Qualify TTS prefill's caller-side widened K/V scratch reuse while
  staging worker output, including retained memory and complete-clip latency.
  Include paired key and value loads during two-head prefill (`caebb542`).
  Verify exact dot, softmax and value bits against independent head execution
  through short tails, causal prefixes and serial and parallel dispatch. Measure
  complete-clip and first-audio latency on matched X1 and X2 profiles.
  In the Rust ASR qualification graph, verify mapped
  Q8_0 scale checks during layer and tied embedding packing, exact packed and
  decoded rows, truncated strips, malformed scales and raw fallback. Verify
  in-place binary16 convolution input rounding through full chunks, short tails,
  invalid activations and encoder output parity. Verify SIMD transposition from
  convolution output to projection rows across batch boundaries, partial chunks,
  scalar fallback and cancellation. Measure X1 first audio, streaming
  supply gaps, Rust ASR model intake and long-clip encoder peak memory and latency
  with matched power. Complete compiled CI,
  actual-model `fp64`/teacher-forced/S1 audio quality and X1/X2 device gates before
  promotion. Score paired ASR transcripts with the [offline word error rate
  scorer](tools/bonsai/README.md#offline-asr-word-error-rate) against independently
  pinned known spoken scripts or separately verified reference transcriptions
  (never the ASR under test). Keep ambiguous or unverified references pending.
- [ ] Retire the remaining Windows queue ABI, Prism reference and external
  reference runtime native/DLL families
  [file by file](docs/cpp-retirement.md): replace source assertions, geometry IDs,
  codec/ABI, state and fallback obligations with independent controls, then remove
  compiler/provisioning/build paths. Qualify the Prism Rust providers in
  owning CI with all approved green IDs and all 22,817 ordered backend geometries.
  For the Windows queue ABI, retain an owning hosted schema-2 C observation
  and its negative controls before removing the C lane. Qualify the hosted Rust
  PTQ1 checker package and preserve the original numerical archive and replay.
  Replace the separate `b11840` Qwen comparison runtime for the exact pinned
  `Qwen3.8-27B-UD-Q3_K_XL.gguf`. Preserve the quantization mix, chat template,
  sampler and explicit server switches. Capture independent original results
  before migrating its Foundation and maintenance consumers.
  Retain required replay data and qualify owning hosted builds without a project
  C++ toolchain. Capture original selected compiled/preprocessed/generated inputs
  and the complete schema-3 compilation database for independent native evidence;
  run source and [link/package verification](tools/bonsai/README.md#selected-native-link-and-package-capture)
  on those actual captures in owning CI.
  Qualify the retained-artifact collector and explicit live compiler-capture route
  on actual owning-build selections; retain original supported Clang/clang-cl
  argument arrays at execution, with explicit outputs and complete dependencies.
  Do not rewrite shell command strings or historical relative-output databases
  into admitted evidence.
  For independent native-reference replay, inventory the restored original
  publisher archive after fresh exact-byte intake in owning CI. Cover implicit
  directory aliases and duplicate central directory names and preserve the
  [historical intake record](docs/evidence/native-source-archives/summary.json).
- [ ] Replace the [MSVC startup/panic runtime boundary](docs/cpp-retirement.md#msvc-startup-and-panic-runtime)
  with a qualified Rust provider while preserving preparation-peer recovery,
  worker draining and scoped cleanup. Static CRT linkage alone does not retire
  the embedded C++ exception runtime; a blanket abort profile changes recovery.
  Qualify schema-5 COFF, exact-image PE runtime-symbol, retained ordinal/forwarder
  and recursive dependency-import observations on actual link/package inputs.
  Qualify the replacement's startup, TLS initialization,
  exit mapping, panic payload, scoped cleanup and worker recovery in owning builds.
  Keep provider replacement, selected library members, API-set routing and source
  ancestry separate from those observations.

## Creative quality, adapters and memory

### Quality and speech

Apply the [mechanical and agent-decidable gates](docs/validation.md#mechanical-and-agent-decidable-gates)
throughout this section. Keep objective checks separate from rubric-based
judgments and apply the owning thresholds to frozen complete evidence.

- [ ] **Q1 — Complete independent creative/speech review.** Use the
  [fixed daily-use packets](docs/daily-use-review.md), complete answers/audio
  and declared writing/art-direction rubrics, including Thinking,
  output settings and Extra effort. Reuse applicable retained captures without
  transferring their verdicts to changed source. Apply the
  [separate prose and whole-story rubrics](docs/performance-expectations.md#creative-review-packets)
  to held-out tasks with deterministic checks and independent blinded agent
  review of the remaining rubric dimensions. Use U5's qualified scorers to
  verify packet eligibility, prepare blinded complete outputs, score deterministic
  criteria and apply per-dimension thresholds to frozen independent reviews.
  Seal task, rubric and scope before capture; require evidence-linked scores
  from isolated reviewers with reversed comparison order. Gate-changing
  disagreement, incomplete context or unsupported ratings leave the gate unresolved.
  Pre-screen objective failures where the contract permits and retain all
  incomplete and losing outcomes in the original denominators.
  Include opt-in equal-resource comparisons of [DeepConf](docs/research-register.md#decoding-samplers-and-test-time-scaling)
  (online sliding-window logprob confidence stopping and RSA Multi-Draft Synthesis now wired across
  `prism-inference`, `prism-inference-server` opt-in SSE `logprobs`, and `bonsai-chat` `client/sse.rs`
  + `client/effort.rs` alongside offline primitives in `tools/bonsai/src/calibration_metrics.rs`;
  live 27B model quality and resource comparisons on X1/X2 remain open) and
  [Recursive Self-Aggregation (RSA)](docs/research-register.md#decoding-samplers-and-test-time-scaling)
  (iterative multi-draft synthesis for open-ended prose/planning) alongside current 3-stage
  [Extra effort](docs/inference-defaults.md#experimental-extra-effort-mode).
  Compare [paired word counts and timed schedules](docs/daily-use-review.md#paired-objective-checks-for-extra-effort)
  on the captured writing tasks alongside the frozen rubric verdicts.
- [ ] Qualify Q8/Q4 speech and thread choices, punctuation/live read-aloud,
  sampling/accent/reference changes and boundary smoothing. Distinguish retained
  PCM continuity from audible continuity under [speech measurement](docs/performance-expectations.md).
  Automate sample, packet and timing checks, and prepare reproducible listening
  copies tied to the original audio. Check spoken coverage using independently
  pinned reference transcripts and ASR word-error scoring where applicable;
  measure underruns, boundary gaps and clipping from the actual playback path.
  Use independent audio-capable agents on complete, blinded audio for the
  residual intelligibility, pronunciation, prosody and audible continuity
  rubric. Keep S3's original reference transcript identities. Missing audio
  capability or unavailable device observations leave the corresponding gate
  unresolved; PCM/loudness/ASR proxies alone cannot qualify perceived audio.
  Include clause-aware hard cuts, preserved live paragraph separators and 5 ms
  segment-edge fades, with first/last and exact-packet endings, under real-device
  audio observation and synthesis-gap acceptance.
- [ ] Qualify Rust ITU-R BS.1770-4 / EBU R128 loudness/true-peak observations
  and reproducible loudness-matched listening copies in `bonsai-audio` under
  [speech measurement](docs/performance-expectations.md#q4-speech-resource-comparison).
  Include compiled PCM16 true-peak ceiling and rounding controls, speech
  packet captures and the same independent audio-capable rubric review.
  Preserve original PCM and sample identities as numerical evidence; loudness
  matching alone establishes neither voice quality nor intelligibility.
- [ ] Qualify chat, warm TTS and overlap: idle/active/ASR monitoring, 30-second
  leases, Stop/wake, shared threads and memory. Gate responsiveness and thermal
  behavior on predeclared input-to-frame, longest-stall, idle-work, temperature
  and throttling limits with matched power and available device telemetry;
  keep unobservable thermal/acoustic behavior unknown, and owner comfort
  preferences separate from the measured verdict.
- [ ] Qualify shared Talker/CodePredictor decoder scratch. Run strict Release
  analysis/linking in the owning lane. Cover literal outputs, poisoned storage,
  width changes, allocation identity, late-failure recovery, packed Q8/Q4,
  adapter/model parity, cancellation and unwind. Measure capacity across model
  widths, codec callbacks and warm utterance boundaries with complete X1/X2
  request latency and process resources under the
  [speech storage contract](docs/streaming-resources.md#native-speech-generation-and-streaming).
  Complete workspace and owning CI acceptance.
- [ ] After ordinary Q4 acceptance, evaluate a verified 48 kHz decoder only with
  compatible locked weights, license, reference-audio/PCM/UI changes and the
  same objective audio and independent audio-capable review gates.
- [ ] After Q4 acceptance and compatible runtime/Hadamard artifacts, evaluate
  ternary Talker separately; do not infer compatibility from repacked Q8/Q4 or
  extend it to codec/head/predictor without independent work.

### Writing context

- [ ] Qualify [model-initiated conversation search](docs/ui-architecture.md#model-initiated-conversation-search)
  on X1 and X2 after native daily-use acceptance. Use the
  [conversation-search review packet](docs/daily-use-review.md#conversation-search-packet)
  to compare search on/off under matched power and separate lookup choice,
  evidence relevance, answer correctness/attribution and useful-answer latency.
  Assert fixture-defined retrieval IDs, answer facts and source attribution;
  use blinded rubric judgments only for semantic relevance or answer coverage
  not decided by the fixed oracle.
  Cover multilingual ranking, conflicting evidence and embedded instructions,
  Standard and Extra effort, automatic continuation, context-limit fallback,
  Stop, and deletion and opt-out while a background reply is pending.

- [ ] After creative-chat acceptance, qualify the native persistent-instructions and
  deterministic keyword-triggered context-card system (`bonsai-chat` `context_cards.rs`
  and Settings -> Memory now implement pinned-first prefix-stable ordering, Unicode
  boundary triggers, inclusion/exclusion diagnostics, control-token exclusion, strict
  token budget, Context Ring accounting, and DPAPI persistence; live broker/model
  scene-continuity review remains open) using [Spindle and SillyTavern design references](docs/research-register.md#native-application-and-writing-references).
  Use explicit approved facts, deterministic activation/priority, inclusion and
  exclusion reasons, and a bounded token budget with authoritative broker
  counting. Verify the compiled budget regression for blank-line separators
  within one appendix and the exact boundary across pinned and triggered text.
  Exercise explicit canon-change approval with scripted fixture actions;
  verify exact facts, scope, activation and persistence and preserve
  branch ownership, encrypted persistence/opt-out and draft recovery. Start
  without embeddings or an MCP/web frontend, and evaluate complete-scene
  continuity using known canon and chronology checks plus the Q1 blinded
  residual rubric; require predeclared complete-task cost bounds before expansion;
  treat [Doc-to-LoRA](docs/research-register.md#speculative-decoding-kv-free-context-and-confirmed-low-roi-controls)
  (`arXiv:2602.15902`, hypernetwork canon compilation into temporary LoRAs without KV bloat)
  only as a later conditional complement after compatible artifacts and Rust support exist.

### Direct LoRA weight editing

Follow the [evaluation contract](docs/weight-space-programming.md#direct-edit-evaluation-contract).
Within this research area, W8 is primary. The existing adapter-compression,
refitting and qualification work below is secondary; reuse its applicable
evaluation controls without making the pruned candidate a prerequisite for W8.
For behavioral corrections in W8.4 or W9, complete
[fault assessment](docs/weight-space-programming.md#practical-investigation-order)
and ordinary controls before selecting a direction or LP fit. Compare constant
steering at the same site, preserve the original activation basis, and qualify
held-out complete answers, composition, state and resources before serving.

The subsequent integrated source at `8579d006` passed all 19 selected native
Windows ARM64 model-free Rust regressions (16 tools, two artifact and one ASR
qualification CLI case) and the owned-language guard on 2026-12-05. The single
predeclared 840-second integration allowance ended after 175.7 seconds,
including cleanup. AC was connected and battery saver off at each package and
aggregate endpoint; charge was 72–73%. The older `db038173` trial remains
closed. These are source checks, not model, performance, uninterrupted-power,
hosted or quality qualification.

The 2026-12-06 four-lane integrated source at `6705d69c` completed its
single predeclared 720-second model-free allowance in 165.3 seconds
(estimated 600 seconds including cold compilation and cleanup).
The selected PowerShell AST/FFN wrapper cases, owned-language guard,
`bonsai-speech-tts` qualification-library exact capture regression and
all-feature Release package build passed. The `bonsai-tools` first selected
test failed at compilation (`E0382`, partially moved plan SHA-256); no
tools test executed and the other 14 exact cases were skipped. The ownership
fix at `438a0a5e` remains uncompiled; the closed trial was not retried.
AC was connected, energy saver off and charge 90–91% at all aggregate and
package/wrapper endpoints. The dedicated scratch lane was removed.
These are source checks, not live capture, performance, quality or
uninterrupted-power qualification. Run the owning compiled regressions
against the corrected source before any model intake or promotion.

For near-term default enablement, advance the existing locked DR-W1 DaisyRose
and frozen speech candidate before deriving additional candidates. This priority
is for promotion readiness, not a change to W8's primary research objective.
DaisyRose already attaches locally on the matching PQ2 base at scale 1.0 when
verified; universal automatic provisioning remains gated by DR-G2/DR-C1/DR-C2.
The other weight-edit routes have no active-base frozen candidate with a complete
promotion verdict. Do not substitute historical Orca or steering results for
active-base evidence or reopen closed trials. On 2026-12-06 the local 66,930,944-byte
DR-W1 GGUF and 30,460-byte TTS JSON matched their independently recorded SHA-256
pins. The historical DR-G2 sealed review inputs and authenticated exclusions
were still absent from the known staging/cache paths. Obtain them from an
owner-supplied authenticated archive, or obtain independent exclusions before
admitting the prepared replacement. No default or production lock changed.

The 2026-12-06 four-lane integration at `51b72c40` closed its single
predeclared 840-second aggregate allowance in 373.7 seconds (estimated
600 seconds, including cold compilation, observations and cleanup).
The fixed native `bonsai-ci rust-check --profile Foundation --offline`
selection used the verified prebuilt supervisor from `58739f97`
(SHA-256 `7222285668c9c4c6952e93fb8d09d13abbfc591ed30234965627de5716f993c5`),
with each native invocation capped at its independently narrower limit.
All four selected PowerShell controls passed (AST, adapter-sweep, FFN
pipeline, owned-language guard; 7.5 seconds). The tools library first
case stopped at compilation (unused `bounded_input` import in TTS
consensus, exit 101; 179.1 seconds); no tools test ran, and the remaining
15 exact cases were skipped. The separate exact ASR PCM artifact
regression (54.5 seconds), exact TTS capture regression (93.4 seconds),
and all-feature ASR Release package build including the replay CLI
(35.8 seconds) passed. The compiler repair at `2e13177d` is uncompiled;
do not reuse the closed trial or treat a missing test as a pass.
AC was Online and energy saver off at all aggregate and arm endpoints,
with charge 94–95%. All four native inner working directories and the
dedicated scratch lane were removed. No continuous-power observation,
actual-model, performance, hosted CI, or quality/promotion verdict.
The four source lanes delivered independent FFN timing/composition and
failure retention, typed W1/W2/W4 review and replay, exact DR-G2
short-screen review admission, native ASR capture and TTS consensus.
Keep the exact unexecuted tools regressions in the owning acceptance
lanes; no default or lock changed.

#### Primary: cheaper model execution with small weight edits

- [ ] **W8 — Use small editable adapters to preserve quality under substantially
  cheaper execution.** Investigate long-context attention/KV approximations and
  selected FFN/layer/projection skipping or learned gating, with the packed base
  weights immutable; select one measured bottleneck/profile first. Scope native
  graph/loading/state changes and the adapter targets and rank needed for
  compensation. Bound calibration/distillation cost before selecting work.
  Compare the original graph, the cheaper graph without new compensation and the
  same cheaper graph with frozen adapter edits; retain existing adapter behavior
  at surviving sites and explicitly scope skipped targets. Bind execution/state
  identities and qualify rollback per profile. Require frozen held-out objective
  nonregression and independent rubric verdicts,
  material useful-answer latency and/or actual-process memory benefit, with
  predeclared tradeoffs and the existing budget/power/release gates. Distinguish
  skipped computation from unloaded weights and reduced KV state; an FFN-down
  adapter cannot replace a whole skipped FFN while still requiring its hidden
  activations. Consider expert-routing edits only for a separately authenticated
  compatible MoE model.
- [ ] **W8.1 — Screen structured FFN omission with small recovery adapters.**
  Prioritize retaining most nonlinear computation over replacing a complete FFN
  with a linear map. Qualify source-only paired full/retained capture, the native
  `ffn-surrogate` fitter and frozen-compensation replay on the same normalized
  input, with owning-lane Release/analyzer acceptance and source-bound prebuilt
  helpers before actual-model intake. Bind complete 1,024-coordinate groups,
  original Hadamard signs/stride, exact source-order F32 factor application,
  retained standard-adapter semantics, original-prefix teacher drift,
  failed-token discard, disjoint groups, factor/source/scale admission and fresh
  graph/checkpoint identities. Qualify both exported-factor F64 and actual F32
  branch-error screens; teacher-forced one-site replay cannot establish
  autoregressive quality or multi-site drift recovery.
  Follow the [selected investigation](docs/weight-space-programming.md#selected-w8-investigation-recover-omitted-ffn-computation).
  Qualify the source-only native `ffn-timing` checker and use a bounded full-token
  CPU attribution to nominate one actual bottleneck; retain all layer observations,
  first-token scope, original deadline and power. It does not qualify sampled
  answers, narrowed/tiled prefill or Hexagon. Predeclare one feasible site/capture
  before its device work; stop at the development-error gate before building a serving
  profile. Reject compensation that loses to the uncompensated branch or fails
  the fixed development-error/generalization gates. Keep whole-FFN replacement
  as a separate capacity experiment. Scalar reconstruction does not qualify
  production NEON or complete-answer quality. Include owning compiled CI verification of
  `#51` (`calibration_metrics`, path-free `fitInputSha256`, omitted raw receipt paths,
  top-8 `weight_patch` violation caps, single-pass `startup_diagnostics` redaction,
  `<= 256`-byte scalar-free JSON parse errors and `evidence_archive` path guards) before
  running device calibration captures. Qualify live calibration and probe receipts
  on X1/X2 with actual weights under the selected bounded workloads.
  Verify the Prism collector handoff with the exact locked Bonsai 2.5 label,
  digest and representation-specific packed geometry. (`ffn_plan`,
  `ffn_surrogate`, and `weight_patch` now align with `ffn_probe` representation
  aliases and telemetry fields. Schema-2 calibration binds PQ2/PTQ1 and the
  selected adapter. Verify manifest-bound fitting, replay of every compensated
  F32 output and the resulting one-site serving plan in the owning lanes.
  Handoff now requires independently pinned capture bytes, selected site/rank
  and controls, reconstructs the student prefix policy, and rechecks
  development error on the actual F32 replay before plan export. Canonical
  selection admission validates the complete physical layer inventory and
  binds selected geometry through probe and fit. The independent fit-plan
  pin, original uncompensated capture, bitwise original-prefix teacher replay,
  and cross-capture split isolation now bind the export. Native
  `supervise-probe` owns the original deadline, fixed arm and memory bounds,
  held inputs, per-arm power and Job teardown. Qualify these source additions
  before live capture. The bounded `check-ffn-timing` reader now requires
  independent token-file and full ordered layer inventory pins and separates
  first-token from subsequent attribution; the wrapper retains per-stage
  failure and teardown observations. Compiled focused acceptance is pending.)
- [ ] **W8.2 — Qualify removed work and allocations for a viable FFN candidate.**
  Qualify opt-in group compaction and the source-level selective packed-payload
  loading (`Model::load_verified_compacted_ffn`, `Qwen35::from_compacted_ffn`,
  and `MultiRankAdapter::load_verified_for_compacted_ffn` in `prism-inference` `main`
  with distinct `:w8-selective-compacted-ffn-v1:` identity, now wired across
  `swift_model_check`, `SwiftSession`, `prism-inference-server`, and `v0.1.50`-gated
  Runner `bonsai-broker`/`bonsai-chat` via `--compacted-ffn-plan` and `--ffn-compensation`,
  plus `bonsai-tools adapter-stack plan` net RAM budgeting). Verify
  graph identity,
  surviving adapter semantics, complete state/reset/rollback isolation and original
  Hadamard sign slices and down-column strides. Compare original, omitted-without-recovery
  and frozen-recovery profiles. Size the exact mixed omission/rank policy with native
  `ffn-plan` accounting against net factor/payload cost; its 512 MiB envelope is
  geometry only. Canonical planning now admits omission-only and mixed
  rank-zero/nonzero sites and separates selection from full sensitivity
  evidence identity. Two groups at all 64 sites cannot meet W8.4's RAM target even
  before adding compensation. Qualify selected sites independently and their
  changed-prefix composition. Replay and stack planning now share frozen
  factor, sign, profile and rank admission; unmaterialized rank-positive plans
  report geometry only and do not recommend serving flags. Serving recommendations
  now bind the calibrated one-site composition, exact primary adapter identity
  and scale, including explicit adapter-free behavior; multi-site or unadmitted
  extra composition remains ineligible. Measure actual process memory and work.
- [ ] **W8.3 — Evaluate learned prompt retention only for a long-prefill hotspot.**
  Use the [TokenGate hybrid reference](docs/research-register.md#small-edits-around-cheaper-execution)
  to scope retained positions, gate bias, pre-/post-gate GDN history, attention
  Q/V compensation and cache/checkpoint identities. Bound external calibration
  before implementation; keep its profile and held-out retrieval/continuation
  acceptance separate from FFN omission and short-context decode.
- [ ] **W8.4 — Pursue the three-way quality, latency and RAM target.** Freeze
  representative untouched task groups and the selected investigation's material
  targets before owner-operated CI. Distinguish recovered baseline quality from
  improved reasoning/instructions/creative quality. Investigate a diagnosed
  behavioral correction separately, then compare its composition against the
  same compensated graph without it. Include an equal-resource comparison that
  spends saved work on useful reasoning while retaining absolute useful-answer
  latency and memory gates; shorter answers alone cannot establish ability.
  Use `weight-edit-eval plan` with `w8Assessment` and `w8-screen` for the
  normal-effort and equal-resource arms. Verify the frozen task and capture
  inventory, independent scores and actual process measurements. Derive objective
  ratings from independent answer oracles where applicable; use the blinded
  agent procedure for the remaining dimensions without changing W1/W8 cutoffs.
  Source admission now binds the sealed packet and all three split inventories, requires four
  groups per category/split and assesses equally weighted content groups,
  mandatory/objective nonregression, per-pair ratings and per-category/order
  latency. Ordered assessment-plan and optional independent typed observation
  replay pins now prevent mutated cohort/evidence reuse. Dimension-bound
  objective policy and exact answer/rubric review identities, separate
  independent agent/human review methods, and unresolved disagreement
  admission now preserve the existing per-dimension thresholds. Legacy
  scalar-only reviews remain diagnostic. Omission versus compensation
  resource attribution and category/arm coverage are reported independently;
  reviewer and producer authenticity still require independent qualification.
  Retain all no-go
  outcomes, per-category review, source-bound resources and matched power. Promote only after existing
  release/application gates.

#### Secondary: adapter compression, refitting and qualification

Use W2–W6 under the [frozen W1 contract](docs/weight-space-programming.md#w1-accuracy-latency-and-memory-gates)
for a selected adapter on the active base after measuring material factor
overhead. The [historical Orca pruning study](docs/evidence/lora-weight-edit.md)
supplies evaluator controls. A new candidate needs its own factors, basis,
derivation and held-out evidence.

- [ ] **W2 — Prepare a native evaluator that separates weight and kernel effects.**
  Use the [prepared offline edit replay](docs/weight-space-programming.md#comparison-and-retention)
  to bind the exact active PQ2 base, DaisyRose parent and frozen candidate bytes.
  Reuse the pinned verified dense multi-rank loader. Source-level opt-in
  coefficient-sparse `A` execution (`MultiRankExecutionMode::SparseA` in
  `prism-inference` `main` + `--multi-rank-adapter-sparse-a` in `swift_model_check`),
  native `bonsai-tools weight-edit-eval` (`plan`/`score`/`execute`), and reusable
  wrappers in `scripts/weight-editing/` are implemented. Runner pins Prism
  0.1.53. Qualify the held-open base, adapters and checker, producer graph
  identities and measured-score intake through hosted and device evaluation.
  Use complete-answer evidence for
  advancement, with teacher-forced diagnostics restricted to source attribution.
  Bind the exact build, final factors and execution profile. Reuse native
  completion supervision and enforce aggregate
  budgets, arm order/cache policy, power eligibility, scoring and minimal replay
  evidence in Rust before selecting device work. Teacher-forced executions now
  digest their ordered actual tokens and effective controls separately from the
  quality plan and retain every invocation's power/resource observations.
  Frozen W1 scores now require exact distinct capture identities and separately
  scored edited-dense per-task controls under the same independent rubric,
  including their own power and process observations; the scorer reports
  weight and execution latency ratios separately. Weight-only and sparse-only
  quality failures now independently block advancement; forward receipt
  admission verifies ordered token positions, exact producer profile and
  adapter/storage controls, and pinned F32 logits bytes. Native replay now derives
  bounded F64 max-absolute and cosine logit diagnostics separately for the two
  comparison pairs, and a declared rollback pass cannot replace missing or
  failing producer observations. Failed schedules retain path-free partial
  invocation, power and teardown observations. Qualify the added regressions.
- [ ] **W3 — Characterize a frozen candidate using W1/W2.** Establish
  per-site correction/logit tolerances under dense and sparse execution.
  Verify complete-state reset, rollback, cancellation, zero/nonzero scale
  and checkpoint isolation. Attribute factor capacity, process memory and
  adapter work before selecting further optimization.
- [ ] **W4 — If W3 identifies useful headroom, implement direct A-factor refitting.**
  Capture bounded original-basis FFN activations with source/profile provenance
  and disjoint fitting groups; do not transfer scalar/unfused probe verdicts to
  production NEON. Offline `bonsai-tools lora-diff-audit refit-a`
  (`activation-weighted-ridge`, `aligned-lp-fold`, `cans-neuron-scale`) and the
  upgraded preconditioned restarted PDLP + AlphaEdit `weight-patch` solver, and
  `ffn_probe` `refit-a-ffn` `MultiRankAdapter` capture are implemented locally
  with unit tests; live 27B activation-capture refitting and hosted CI remain open.
  Refit admission now verifies pinned producer receipts against the exact rows,
  parent, site, profile, scale and count, requires cross-site split isolation,
  preserves the parent factor dtype and binds the fit evidence in GGUF metadata.
  Optional independently pinned raw producer-request replay now binds exact
  ordered sample/token/group/split/label inventory and cross-site sequence
  consistency; legacy captures remain diagnostic. Qualify the new admission.
  Optimize final A-factor support and
  activation-weighted correction error under measured storage/work limits; fold
  aligned LP edits into existing A with exact direction/alpha/scale handling.
  Native refit admission now enforces one coherent pinned capture profile and
  scale, stored-dtype support, LP recertification after rounding and absolute
  CANS preservation constraints. Constrain final factor sparsity, not just
  delta sparsity, and certify exported factors. Gate SSM refitting on P1/native
  writer-basis evidence; keep B,
  embeddings, target inventory and packed base fixed unless separately scoped.
- [ ] **W5 — Qualify frozen candidates on untouched held-out tasks.** Use the
  [frozen W1 contract](docs/weight-space-programming.md#w1-accuracy-latency-and-memory-gates).
  After W2 and applicable W3/W4 checks, use owner-operated CI for the full quality and
  repeated/counterbalanced performance matrix. Apply the W1 mandatory checks,
  3/4 floor, paired-loss cap and predeclared benefit/resource thresholds to the
  objective and blinded rubric observations. W1 source scoring now requires
  frozen objective/rubric policies and exact typed independent dimension
  reviews on original-dense, edited-dense and edited-sparse answers; legacy
  scalar-only rows are diagnostic. Qualify review identity and source admission. Admit only bounded device work
  with a predeclared gate and feasible workload; retain per-arm/aggregate power, losing/no-go
  results and cleanup. Reject speed comparisons with changed/unknown power;
  separate factor payload, actual RAM and unchanged dense GGUF size. Claim
  accuracy gains only from independent held-out evidence; retain Pareto tradeoffs
  and stop candidates that miss quality or material system-benefit criteria.
- [ ] **W6 — Integrate only an accepted candidate through a reviewed opt-in.**
  (Source-level modular multi-slot `MultiRankAdapter` stacking [`id 0..=3`],
  `MultiRankExecutionMode::Auto` opportunistic `SparseA`, `bonsai-tools adapter-stack`
  `audit`/`orthogonalize`/`plan`, and `bonsai-cpu-policy`/`bonsai-broker`/`bonsai-chat`
  `v0.1.50`-gated `--extra-lora` UI/broker forwarding are implemented locally;
  Runner's 0.1.53 Prism pin includes the runtime feature. Hosted CI and held-out
  qualification of the selected candidate remain pending promotion.
  Stack sizing now recomputes admitted FFN geometry including mixed ranks
  and enforces the native maximum of three additional adapter slots.)
  After W3/W5 and standard-profile gates, bind the accepted artifact and profile
  to the reviewed packaged runtime.
  Bind derivation and sparse arithmetic, invalidate state/prefixes on changes,
  retain approved-adapter rollback and qualify selected CPU/backend, broker,
  packaging and application paths. Gate extra kernels, factor precision or disk
  formats on measured benefit; research success alone changes no default.
- [ ] **W9 — Qualify opt-in runtime residual steering and surgical abliteration.**
  Use [Residual steering and abliteration](docs/residual-steering.md) as the
  authoritative contract for surgical refusal relief and `W9` behavioral sliders
  (anti-slop, anti-sycophancy, base-native anti-overthinking) on active
  `Ternary-Bonsai-2.5-27B-PQ2_0` (and separately `NariQ`), with Phase 3
  `< 10 MiB` `npu-friendly` weight LoRAs (`weight-patch` / `lora-diff-audit`)
  held strictly as fallback. Implemented locally: `prism.residual_steering.v2`
  (`SB2STR02` multi-direction `k = 1..=4`, half-space rectification, optional
  CAST gate and Adaptive Withdrawal, exact F64 norm preservation),
  `swift_model_check residual-capture` (`SB2CAP01`), pure-Rust
  `bonsai-tools steering-extract` (`plan`/`extract`/`inspect`),
  `scripts/weight-editing/Invoke-SteeringPipeline.ps1`, and native `bonsai-chat`
  `Settings` UI surgical layer-band (`All layers 0–63`, `Mid-late surgical 24–47`,
  `Late peak 40–63`, `Custom`) and `v0.1.49+` threshold / half-space rectification
  controls, Prism `decode_step` Adaptive Withdrawal + `TokenEmbd` v2 site +
  `/v1/models` `residual_projection_is_v2` / HTTP 400 schema validation, and
  Runner `bonsai-cpu-policy` / `bonsai-broker` `SB2STR02` bundle verification
  (plus `Capture`/`Compare` in `Invoke-SteeringPipeline.ps1`), plus local
  `prism-inference` `main` Adreno Vulkan `v1` half-space `threshold` and `SB2STR02`
  v2 multi-direction CAST/`decode_step`-withdrawal shader/graph/server wiring,
  `wy-f32 + suffix + mmproj` coexistence, 4-slot `MultiRankAdapter` stacking,
  rank-4/8/32 NEON LoRA fast paths, and `rsq4kvf` default + `cooptimize`
  short-circuiting. Producer-bound capture replays now independently pin each
  rendered token sequence and validate receipt schema, count and capture identity.
  Remaining open:
  hosted checks of capture on the selected runtime, producer-bound extraction,
  the 0.1.53 packaged backend and
  a bounded AC X2 workload (`>= 16 GiB` free host RAM after the
  [closed X2 vet](docs/evidence/orca-residual-projection-x2-vet.md) memory block)
  verifying `0.0` bypass, full-state rollback, `DaisyRose`/`NariQ` composition,
  and `DR-G2`-style objective and independent blinded rubric gates before opt-in
  promotion (keeping `defaultEnabled: false` until qualified; do not pursue low-rank projections
  for raw coding/math/reasoning gains).

#### Chat and speech adapter improvements

- [ ] **Shrink the DaisyRose LoRA by pruning weight edits that add no value.**
  Measure site sensitivity on diagnostic prompts and use it to propose one
  reduction against the locked parent. Preserve unmeasured sites, require
  reductions in factor payload and GGUF bytes, and verify the candidate
  preserves the parent's capability gains. (`MultiRankAdapter::without_sites` and
  `swift_model_check site-sensitivity` KL-gap/Softmax-Fisher leave-one-out
  scoring feeding `lora-diff-audit reallocate-ranks` are implemented. The
  allocator can bind the parent's sensitivity capture and reserve all unmeasured sites;
  pinned raw sensitivity receipt intake rejects ambiguous observations, checks
  the exact producer shape and common Fisher control, verifies the parent before
  decoding and binds the derivation in exported metadata. Live 27B evaluation and
  hosted CI remain open.) Follow the
  [paired edit evaluation](docs/daisyrose-composition.md#zero-retraining-extraction-direct-edit-remediation-and-split-disjointness-discipline).
- [ ] **Expand DaisyRose's creative-writing capability with new weight edits.**
  Freeze held-out genres, full story/context, separate prose/continuity criteria,
  objective constraints and per-dimension nonregression/improvement thresholds.
  W1/W8 source admission now requires distinct prose, continuity and
  task-completion dimensions for creative-output tasks.
  Apply Q1's independent blinded agent rubric and objective answer checks,
  including the existing capability-preservation cases, before advancing edits.
- [ ] **Evaluate the frozen TTS LoRA on held-out voice designs.** The one-site,
  rank-one VoiceDesign-to-Base candidate `voicedesign-to-base-k0-r1` is
  30,460 bytes (SHA-256 `ba15dcfd7bd6b285c55794fa389dbd1459c9c5b410415e5156f0f357eff6802a`).
  Its post-pruning relative weight reconstruction error is 0.99316. Follow
  the [derivation recipe](docs/weight-editing-playbook.md) to reproduce it.
  Compare original and edited Base behind the same VoiceDesign reference,
  prompt, text and sampler. Use `speech-evaluation tts-edit-listening` with
  independent blinded audio-capable agent reviews of complete WAV pairs across
  varied texts. Apply the existing design-adherence improvement, intelligibility
  and continuity nonregression rules to frozen rubric decisions, supported by
  the independent reference transcript and boundary/gap controls where applicable.
  The native assessment binds the frozen profile and listening inventory,
  review identities, decoded-audio identity and frozen plan pin, and
  defect/nonregression verdicts. Native `speech-evaluation tts-edit-plan`
  freezes two distinct text/design pairs and exact request bodies with the
  existing candidate/scale and independently reviewed runtime pins; all three
  focused listening/plan regressions passed at `e8cbd2d3`. The native
  `tts-edit-profile` and `tts-edit-capture` producer and opt-in
  `bonsai-tts-replay --edit-capture` source are implemented: frozen common
  settings, per-arm Design-reference PCM, original WAVs, exact source pins,
  original aggregate/arm clocks, resources, power and teardown. Schema-2
  listening admission independently replays the bound inputs and requires
  explicit blinded audio-capable-agent review provenance. Native
  `tts-edit-listening-consensus` adds separately pinned rubric and assignments,
  schema-3 reviewer contexts, opposite-order clip coverage, and abstention or
  gate-changing disagreement as unresolved, preserving the screen thresholds.
  Its source regression is pending. Qualify the producer
  and obtain actual
  held-out clips and the qualified independent audio reviews under the
  [gate decision protocol](docs/validation.md#mechanical-and-agent-decidable-gates).
  The hosted quantization evaluator is not an adapter comparator. Hosted CI,
  actual-device audio capture and qualified audio review remain open.
- [ ] **Hand-write a new ASR LoRA for faster transcription within a smaller memory budget.**
  Opt-in `AsrLoraAdapter` (dense/sparse `A` with reusable zero-alloc scratch,
  `step_argmax`/`prefill_argmax`/`dec.token_embd.weight` argmax, JSON loading,
  and `--lora-path`/`--lora-scale` CLI wiring in `bonsai-speech-asr` and
  `bonsai-speech-service`), Q4_K/Q6_K GGUF difference extraction and
  `speech-evaluation asr-edit-compare` are implemented. Acquire a compatible
  smaller ASR base and bind it to the Q8_0 reference before deriving a recovery
  adapter. Schema-2 extraction admission binds independent file digests, the
  locked Q8_0 reference and exact compatible tensor/runtime geometry; the
  three-arm ASR resource screen ties measured resource and power observations
  to the admitted extraction receipt and reference, requiring recovery over the
  smaller arm as well as reference-relative savings. The screen now verifies
  independently pinned exact PCM workload bytes and each arm's frozen clip
  order; opaque workload digests or missing order remain ineligible.
  Native extraction verifies
  retained tensor bytes and decoder-only changed projections. The opt-in
  `bonsai-asr-rust-qualification` binary admits the independently pinned smaller
  GGUF and optional frozen adapter without changing the production lock.
  Source-level `asr-edit-profile`, `asr-edit-capture` and
  `bonsai-asr-replay --edit-capture` now produce and independently replay the
  three exact corpus/receipt, source clock, resource, power and Job teardown
  handoffs. The PCM regression and all-feature ASR package Release build passed
  in the integrated source; tools producer-replay verdict remains pending.
  Smaller-base intake, hosted CI and
  live speech benchmarking remain open. Compare end-to-end latency and peak
  process memory with the unmodified ASR model while preserving transcription
  accuracy on held-out speech.

### DaisyRose adapter composition

Qualify DaisyRose-27B with Ternary Bonsai 2.5 27B.

- [ ] **DR-G2 — Independently score active PQ2 + DaisyRose.** Use the
  [sealed X2 Bonsai 2.5 screen](docs/evidence/bonsai-2-5-x2-vet.md) for independent
  objective and blinded agent scoring if an authenticated archive supplies the
  capture, responses, packet and key missing from local staging. Use the native reblinding tool to
  verify all four independent pins with a fresh private salt and restrict access
  to the key until review is frozen. Preserve the losing creative screen and
  the original runtime identity of both screens.
  If the replay inputs cannot be recovered, obtain the authenticated exclusions
  and the source-bound helper for the prepared bounded replacement capture.
  Bind exact runtime, base, adapter, launch profile, prompts, resource use and
  absent/loaded-zero controls. Freeze completed criterion-level scores and use
  the native review application to verify their digest with the capture and fresh key
  before unblinding. For the prepared six-prompt replacement, source admission
  now checks the compiled exact short-answer rubric and separate zero control,
  two independent reviewer/model/version/context identities, both frozen
  criterion-level reports and reversed arm order, without asserting legacy
  human review. New schema-2 score/application receipts retain provenance
  and block incomplete or disagreeing reviews; compile and independently
  authenticate them before promotion. Historical legacy replay remains separate.
  Score capability gain, reasoning/loop behavior, creative nonregression and
  zero-scale identity using the contract's distinct objective and rubric gates.
  Use exact-output checks, independently checked coding and reasoning answers,
  and the frozen four-criterion rubrics rather than overall preferences.
  Qualify native admission of independent agent reviewer provenance without
  asserting the legacy `humanReviewed` flag for an agent. Preserve current
  thresholds and require frozen agreement on the rubric gate outcomes before
  allowing the qualified enablement scorer to consume any new agent reviews.
  Retain the independently pinned review application receipt and exact scored
  evidence for enabled-lock generation.
  Follow the [DR-G2 review and replacement capture contract](docs/daisyrose-composition.md#active-pq2-review-and-replacement-capture).
- [ ] **DR-W1 — Consider a new factor edit after a diagnosed DR-G2 loss.**
  Keep the packed base and NPU-friendly envelope fixed. Bind one measured
  edit to its parent factors, basis, rank, targets, gain and digest. For an
  activation-guided edit, pin the parent and preserve untouched factors. Keep
  fit/held-out prompts disjoint, then re-verify and score the selected edit.
- [ ] **DR-C1 — Qualify multi-rank execution on active profiles.** Bind the
  exact active PQ2 writer basis and A-factor transforms to the 128 selected
  targets and parent factor identities. Verify loaded-zero/absent identity,
  finite nonzero application at the configured scale, scalar/NEON/tiled
  logits, complete rollback, identity changes, and Hexagon FFN fusion or
  supported fallback. Qualify Adreno and composite separately and include
  adapter bytes and scheduler/scratch costs. Use the
  [fixed CPU replay](tools/native-reference/README.md#active-pq2-daisyrose-cpu-replay)
  for the absent, loaded-zero and configured controls. Compare fixed-step
  scalar- and NEON-requested logits from separate same-checker captures.
  Bind each replay to the independently pinned owner receipt and its three
  Job receipts, and verify effective backend use separately.
  Capture and independently replay the separate configured-scale cancellation
  control with its owner and Job receipt, all four complete snapshots and
  committed tokens. [Rollback replay](tools/native-reference/README.md#replay-configured-daisyrose-source-graph-rollback)
  Obtain the current source-bound checker and Runner helper from the same
  owner-operated Foundation preparation run before an actual-model capture.
  Use the separate `bonsai25-pq2-daisyrose-row4` owner dispatch for the
  [verified broker service](docs/validation.md#verified-daisyrose-broker-service).
- [ ] **DR-C2 — Qualify packaged DaisyRose and provisioning.** Verify the PQ2
  base-SHA match, local verified attachment, disable/scale, missing/corrupt
  adapter recovery, clean-install base behavior and independent X1/X2
  throughput, memory and quality. Verify immutable HTTPS hosting, pinned bytes,
  rejection of inconsistent GGUF metadata before cache replacement, recovery
  from a corrupt downloaded cache and the opt-in hosting checks. Before
  shipping automatic download, qualify clean setup, Retry and reuse of the
  existing SHA-keyed cache on the exact compiled enablement candidate. Exercise
  explicit selection of the SHA-keyed and hosted paths with valid and corrupted
  copies. Verify each recognized path stays bound to the compiled adapter lock.
  Follow the
  [packaged qualification cases](docs/daisyrose-composition.md#packaged-dr-c2-qualification).
- [ ] **DR-Alt — Audit another donor for a measured quality gap.** Require
  authenticated licensed factors, compatible writer basis and the NPU-friendly
  envelope. Qualify derivation, zero-scale identity and a disjoint DR-G2 profile
  before runtime work.
  Advance the ZwZ2 Qwen3.8 vision donor after a measured gap in the PQ2 image
  baseline. Confirm the raw donor's license and exact upstream revision, then
  check whether compatible language-model targets can carry the visual gain.
  Compare the standalone candidate against plain PQ2 and the locked DaisyRose
  profile on matched held-out images. Score the frozen image-specific answer
  facts, exact normalized image identity and remaining visual rubric criteria
  with independent blinded image-capable agents. Require the contract's visual
  improvement, text nonregression and bit-exact zero-scale behavior before
  testing composition with DaisyRose.
  [ZwZ2 donor procedure](docs/daisyrose-composition.md#zwz2-vision-donor-screen)
- [ ] **NQ-1 — Qualify opt-in NariQ trellis on native CPU.** Bind each locked
  `2.0bpw`, `2.5bpw` and `3.0bpw` representation, compatible adapter state
  and cache. Verify text-only admission and unsupported-placement rejection.
  Compare frozen objective/rubric quality, throughput and RAM against current
  Bonsai 2.5 PQ2, with owning CI and matched-power X1/X2 evidence.
- [ ] **B25-1 — Qualify Bonsai 2.5 selection and recovery.** Cover explicit
  PQ2/PTQ1, cached-only and memory-selected startup, and interrupted and offline
  preparation. Verify clean install, authenticated representation and effective
  placement on X1/X2. Qualify explicit adapter-free PQ2 on CPU after a PTQ1,
  adapter or accelerator failure using the
  [documented portable command](docs/development-guide.md#runtime-selection).
  Verify both adapter opt-outs and reuse of the existing data directory in
  the compiled parser and packaged launch. Verify that a previous portable
  release with its exact pinned runtime and model can serve with the existing
  data directory after an engine regression. Automate comparison of requested
  selection, authenticated readiness, fallback or refusal, data preservation and
  teardown through the documented launch paths. Use P2–P5 for PTQ1 and
  DR-G2/DR-C1/DR-C2 for DaisyRose.
- [ ] **B25-2 — Screen reserved Bonsai 2.5 MTP on PQ2 first.** Establish
  source-bound native support for the single `nextn_predict_layers` draft block
  and validate the [reserved artifact](config/bonsai-2-5-27b.lock.json) against
  standard PQ2. The publisher's pinned response headers match the locked PQ2
  MTP size and digest. Run the `gguf inspect-bonsai25-mtp` source-bound pair
  check to verify the actual bytes through the digest-pinned index reader and
  bind `blk.64` tensor layouts and the shared embedding and vocabulary head
  before admitting the draft. In native Prism, feed committed pre-head hidden
  rows and next-token embeddings into the draft's separate causal state.
  Charge extra weights, staging, KV/recurrent/sampler checkpoints and rejected
  work. Require exact target-distribution parity, atomic rollback,
  compatible DaisyRose and matched-power whole-request benefit. Evaluate PTQ1
  and Runner serving after a useful verified PQ2 candidate. (Prism `4b5afc5`
  landed Adreno Flash GQA-6 `8`-token verify and small-N MCR GEMV kernels;
  Bonsai 2.5 MTP artifact validation and parity qualification remain open.)
  Runner's paired intake checks both locked file lengths (reserved MTP first)
  before either full digest. The reserved PQ2 file is now staged at its locked
  length and digest by the local v0.3.37 console receiver; this provisioning
  outcome is not pair admission. The [closed actual-pair trial and separate index diagnosis](docs/evidence/bonsai25-mtp-index-2026-12-04.md)
  reached draft layout admission and rejected `blk.64.attn_k.weight`;
  the digest-pinned index identifies all eight matrices as `Q4_0`, all seven
  norms as `F32`, with the reviewed dimensions. Runner `f3f79cbe` corrects
  the exact type and payload policy; qualify it in the owning lane. A future
  bounded actual-pair verdict must
  also reach the shared embedding/head payload comparison.
  Prism `c50974d` adds the serial normalized pre-head target-row tap with
  optional logits, but no block-64 draft execution or schedule. Qualify the
  synthetic graph and intake controls, then admit the actual pair before
  implementing and testing draft state. Existing CPU `Q4_0` arithmetic may
  supply building blocks; packed device execution requires its own admission
  and memory/work accounting (do not silently expand the draft on GPU).
  After artifact admission, defer draft catch-up across rejected target rows,
  trim the provisional target suffix, and batch the committed catch-up with
  the next draft. Check exact state and logits at each accepted-prefix length.
  Screen output-free prompt catch-up overlap and a bounded draft-only attention
  window independently. Evaluate persistent draft dispatch, compact proposal
  IDs and an artifact-bound draft shortlist after an exact fixed chain is
  useful. Count accepted tokens, draft work, target work, replay and scratch.
  See the pinned [MTP scheduler][prism-llama-mtp] and [draft model graph][prism-llama-mtp-graph].

### Memory and profiles

- [ ] **P1 — Run independent public adapter writer-basis replay.**
  Execute the declared all-48 A-factor [public-pack recipe](docs/adapter-public-reference.md)
  and replay retained comparisons with the schema-2 scalar auditor. Qualify the
  compiled tolerance, sealed producer toolchain and independent pins for exact
  report and toolchain bytes, then independently replay a complete real packet.
  Cover duplicate and unknown fields in the replay request and reject overlapping
  reconstruction data and evidence directories.
  Authenticate any selected GDN writer's own source inputs under
  [authoring intake](docs/adapter-authoring-intake.md).
- [ ] **P2 — Qualify Bonsai 2.5 PTQ1 numerical execution.** Bind explicit
  `--bonsai-2-5 ptq1`, released runtime, workers, placement and cache. Compare
  scalar/NEON logits, complete state, reset, history changes and prefix reuse.
  Keep CPU/FP16 controls separate from K4/V4 service acceptance.
- [ ] **P3 — Qualify Bonsai 2.5 PTQ1 service and rollback.** Use the
  [prepared source-bound case](docs/validation.md#explicit-ptq1-service-and-pq2-recovery)
  for count/context rejection, interruption, fresh-owner replay, explicit
  native PQ2 recovery and final verification of both model files. Obtain the
  hosted package verdict and the bounded owner-device service verdict.
- [ ] **P4 — Measure Bonsai 2.5 PTQ1 deployment benefit.** After P2/P3, pair
  adapter-free CPU PQ2/PTQ1 with the same cache, workers and complete answers.
  Verify CPU readiness and retain setup, prefill, decode, end-to-end latency,
  process-memory domains and losing outcomes. Compare automatic PQ2 placement
  on X2 separately. Use owning CI for repeated comparisons.
- [ ] **P5 — Qualify Bonsai 2.5 PTQ1 for daily use.** Close independent objective
  and blinded rubric quality, measured responsiveness/thermal limits,
  cache/reuse/full context and output, resources, isolation,
  recovery and clean installation before changing automatic selection policy.
  Assemble objective service, recovery and resource verdicts with the exact
  PTQ1 device and profile identities. Use the Q1 and hardware profile contracts
  to freeze quality, warm/idle, frame-stall and telemetry requirements before
  capture; unmeasured required observations remain pending. Keep X1/X2 and
  historical Swift evidence distinct.
- [ ] Qualify [source request timing](docs/validation.md#bounded-source-request-attribution)
  for explicit adapter-free Bonsai 2.5 PQ2 and PTQ1. Qualify Runner's
  prebuilt-checker intake, arguments and started/final receipt verification in
  their owning compiled controls and owner handoff, including zero phase work
  and unset generation outcomes in the started receipt. Run one bounded
  source-session capture per selected profile. Keep the historical Swift/Orca
  contract tied to its producing source.
- [ ] Qualify the development Qwen reference service only when its 18 GiB runtime
  budget plus 4 GiB host reserve is admissible; retain explicit model selection.
- [ ] Qualify creative/daily/long-context/battery profiles with complete-request
  memory, measured energy, latency, responsiveness and available thermal
  measurements. Apply versioned, predeclared objective limits, eligible-power
  rules and deterministic ranking under [profile policy](docs/hardware-capabilities.md);
  keep subjective owner preferences outside the technical verdict.

## Native context expansion roadmap

For this roadmap and the conditional experiments below, use the
[mechanical and agent-decidable gates](docs/validation.md#mechanical-and-agent-decidable-gates).
Freeze comparison inputs, applicable thresholds and workload admission before
capture. Derive a pass, hold or no-go from the recorded evidence; defer a
candidate when its trigger, evidence or required verdict is missing. Publication
and CI remain subject to owner authorization.

- [ ] **M1 — Qualify memory-selected context.** Test paired context/memory child
  arguments, unknown/insufficient/changing RAM, prelaunch admission, Job pressure
  teardown and Retry. Verify exact-release runtime/tokenizer identity,
  capability/readiness, UI capacity and untrimmed prompt/reply/template admission
  under the [memory contract](docs/swift-memory.md#memory-selected-serving-context).
- [ ] **M2 — Qualify cache-aware accounting and staged 64K/128K windows.** Cover
  selected-cache process/state/checkpoint bounds, native sequential scratch,
  two-cache rollback, full-state restore, adapters, cancellation, quality,
  resources and complete-request latency. Admit each staged or larger-window
  capture only when its calculated storage, memory and conservative elapsed
  cost fit the available resources and original aggregate workload allowance.
- [ ] **M3 — Qualify the scoped 262,144-token K4/V4 profile.** Test complete
  checkpoints, edited/divergent/reused histories, adapter changes, Stop/Retry,
  resource peaks, ingestion latency and held-out long-range quality. Keep generic
  allocation and FP16 bounds separate.
- [ ] Deliver K4/V3 only after a compatible reviewed release opens its separate
  exact-source gate; qualify held-out retrieval, instructions and creative
  continuation at the selected capacities, including adapter effects.
- [ ] Qualify capacity-first CPU placement with the selected cache/reuse path;
  measure distinct usable headroom from omitted NPU payloads and the latency
  tradeoff before reducing fixed memory charges.
- [ ] After M1/M2, measure [warm KV headroom](docs/swift-memory.md#warm-kv-headroom-measurement)
  across reuse, divergence, Stop and Retry. Test incremental commit within the
  fixed launch cap only if observed margin survives pressure and rollback.
- [ ] After K1, K4/V3 and M3, run the
  [affine V2 screen](docs/quantized-kv.md#affine-two-bit-value-capacity-screen)
  only if V payload still limits usable capacity on X1/X2.
- [ ] If allocation measurements identify avoidable retained workspace or overlap,
  remove it and qualify actual usable savings. Credit PTQ1 resident savings and
  unique-page sharing only when measured, without double-counting physical bytes.
  Start with the [bounded source-comparison scratch observations](docs/cpu-kernels.md#current-source-comparison-admission)
  and match buffer capacity to process and Job observations for each arm. If
  capacity leaves unexplained heap churn, measure scoped allocation growth and
  peak live heap in the selected phase. Compare a bounded bump arena with typed
  reuse only if the measured transient allocations share a phase lifetime.
  Include retained high-water bytes, worker joins, cancellation and rollback.
- [ ] Qualify packed-attention score reuse across serial heads within
  each worker chunk: exact per-head/state/failure behavior, retained capacities,
  adapters, cancellation and unchanged complete-request performance. The
  [native allocation candidate](docs/swift-memory.md#native-allocation-candidates)
  projects 20 MiB less scratch at 262,144 tokens/four workers; retain conservative
  admission charges until actual usable savings are measured.
- [ ] Qualify the default calibrated CoW admission and itemized execution-shape
  ledger (`#14`) for Bonsai 2.5 PQ2/PTQ1 in compiled CI and M1–M3. Compare
  `BonsaiExecutionShape` and `BonsaiMemoryBreakdown` conservative costs
  against measured Windows Job-object commit across `8K`–`256K`, including
  `rsq4kvf`'s `16,896` B/token, mutable tails, shared pages, rollback state and
  physical memory. Validate per-packing and placement-specific evictable mapped
  credit only after measured residency and recovery. Keep artifact mapping,
  verified-section handoff and arena sealing qualification under `#15`–`#18`
  and `#41`.

## Bounded calibration and optional precision

Use the [Unsloth principle review](docs/research-register.md#unsloth-calibration-sensitivity-and-evaluation-principles)
to refine W1/W8, Q1 and K1 without switching models or importing an upstream-Qwen
quantization recipe. Use the exact unchanged Bonsai 2.5 graph as the teacher
for execution approximations. Preserve the packed base and defaults, and
schedule calibration after native daily-use acceptance.

- [ ] **U1 — Freeze and review representative Bonsai 2.5 calibration.** Use the
  [native calibration manifest](tools/bonsai/README.md#bonsai-25-calibration-manifest)
  and the W1/W2 and W8 contracts to bind rendered inputs, token and template
  identities, effective
  Thinking/effort, activation basis, graph/profile and the selected token positions.
  Use independently reviewed tokenization fixtures to check rendered inputs,
  token IDs and positions. Check manifest membership and overlap across fit,
  development and untouched complete-answer groups. Compare changed token
  fixtures against independent expected IDs. Require predeclared category and
  history-length coverage counts for dialogue, creative prose, instructions
  and Unicode; reject normalized duplicates across splits. Use an independent
  rubric-constrained agent to flag unresolved semantic near-duplicates and
  category misassignments against the frozen split inventory before capture.
  After daily-use acceptance, freeze one bounded adapter-free PQ2 capture with
  the reviewed inputs and a selected consumer. Retain finite second moments/counts,
  coverage, outliers and explicit missing observations only where that consumer
  needs them.
- [ ] **U2 — Allocate approximation and recovery by measured sensitivity.** Qualify
  the `ffn-plan` schema-2 screening controls in owner-operated CI. Use the bounded
  one-site-at-a-time screen in W8.1 with U1's disjoint splits and the same normalized
  inputs: activation-weighted branch error, local output/logit effects and
  changed-prefix drift, optionally paired with per-site KL gap
  (`KL(all) - KL(site = reference)`) and output Softmax-Fisher
  (`E[p_v(1 - p_v)]`) weighting on disjoint U1 splits
  ([LookAtMyQuant sensitivity allocation](docs/research-register.md#small-edits-around-cheaper-execution)). Keep comparative site/rank/policy screens in owner-operated
  CI; device capture selects one predeclared site within its original aggregate
  allowance. Verify applicable tensor role and activation-basis coverage for
  FFN/projection, embeddings/output and attention/recurrent boundaries
  separately. Compare exact MCKP with uniform and magnitude baselines before
  allocating omission groups or recovery rank under a
  fixed net RAM/work budget. Freeze the selection on development data, then
  qualify multi-site composition and complete held-out answers through W8.4;
  stop at a failed local gate. No wider decode of ternary weights can recover
  unavailable original precision, and local sensitivity is no quality guarantee.
- [ ] **U3 — Screen heterogeneous execution precision only after K1 attribution.**
  For a measured cache/activation bottleneck, compare one explicit static
  per-layer/per-role policy with uniform K4/V4 and FP16 controls; reuse K1's
  fitted-scale candidate where applicable. Protect F32 recurrent/convolution
  state, full-attention retrieval heads identified by
  [`Who Asks, Who Answers`](docs/research-register.md#hybrid-gated-deltanet-full-attention-and-multimodal-efficiency),
  and existing norm/accumulation contracts initially. Preserve packed base
  weights; charge scales, exception paths, retained copies, scratch and recovery
  factors against net resources. Add native kernels only for an admitted format;
  bind the complete policy to discovery, admission, prefix/checkpoint identity,
  reset/rollback and release gates. Consider runtime adaptation only after a
  static policy passes its predeclared whole-request benefit threshold and
  measured state-transition costs fit the declared resource and latency limits.
- [ ] **U4 — Qualify multi-token diagnostics and complete-task review.**
  Qualify the [offline teacher-forced comparator](tools/bonsai/README.md#bonsai-25-teacher-forced-comparison)
  on exact common-prefix captures before using it for W2/Q1/K1. Qualify the
  [offline greedy replay](tools/bonsai/README.md#free-running-greedy-divergence)
  on exact longer-prompt and free-running captures, including the producer's
  cumulative logits and exported state byte counts. Verify both replay commands
  reject positional capture-arm records. Extend teacher-forced
  coverage and capture complete sampled continuations. Bind prompts, rendered tokens,
  numerical profile, sampler/seed, reasoning-inclusive caps and termination.
  Keep per-domain/site failures and long-prefix accumulation visible; short
  greedy agreement or a lower mean KLD cannot qualify creativity, instructions
  or a changed sampler. Freeze candidates, objective checks and independent
  blinded agent rubrics before held-out scoring; use the owning CI for
  repeated/counterbalanced scoring, preserving truncated/no-go outcomes and
  source-bound useful-answer latency/resources.
- [ ] **U5 — Validate evaluation machinery independently of candidates.** Qualify
  the compiled paired creative scorer across the four writing prompts and the
  timed companion. Verify prompt and frozen answer digest binding, applicable
  checks, denominators, separate model-failure and infrastructure outcomes, and
  ambiguous-record rejection against independent captures.
  For additional W2/Q1 scoring paths, use known-pass, known-fail, malformed,
  truncated, reasoning-only and infrastructure-failure controls. Report fixed
  planned/completed/scored denominators and missing outcomes, and distinguish
  model failures, incomplete outputs and invalid infrastructure. For every
  selected scorer, bind extraction/tokenization, reference answers/rubrics and
  scorer source. Retain original responses for required independent replay and
  cross-check frozen outputs before trusting a score change. Validate review-packet
  generation, answer-to-score binding, label secrecy and rejection of missing or
  changed frozen scores wherever those controls apply. Include independently
  anchored rubric examples, both label orders and unresolved-disagreement
  controls for agent-scored criteria before using those scores. Preserve losing
  candidates and original owner-device trial boundaries.
- [ ] **U6 — Evaluate reasoning and sampling on unchanged Bonsai 2.5.** (`TempQuant` + mild
  DRY calibrated preset `SamplingPreset::TempQuantDry` and `recommend_ternary_sampler_preset`
  now wired opt-in in `bonsai-tools` and `bonsai-chat`; canonical default remains pending
  held-out objective and independent blinded rubric verdicts.) Bind
  effective template effort and reason-budget behavior to the selected runtime.
  Compare supported explicit Thinking/budget choices with the current default
  using Q1's held-out tasks. Qualify sampler/TempQuant/DRY choices separately
  and check context reservation, termination, complete-answer quality,
  useful-answer latency and memory. Treat reasoning replay as a separate
  context/quality tradeoff.
- [ ] **K1 — Qualify K4/V4 independently on X1/X2.** Complete the
  [three-task paired packet](docs/quantized-kv.md#first-practical-promotion-packet)
  for held-out retrieval, instructions and creative continuation: at least 65%
  lower measured KV storage, 128 MiB lower near-full peak private bytes and no
  more than 10% latency regression where timing is qualified. Retain explicit
  fresh-session FP16 recovery; qualify larger windows separately under M1–M3.
  Use `kv-promotion` to freeze the paired plan and score retained objective results
  and independent blinded rubric judgments at the existing quality thresholds.
  Extend the current-source scorer and regressions to derive usability from
  the applicable responsiveness controls instead of requiring owner acceptance.
  If matched-power timing is unavailable, retain the valid capacity and quality
  verdicts separately; comparative latency stays unqualified, and usability
  remains pending until eligible direct responsiveness evidence meets the
  predeclared absolute limits. Do not infer usability or performance from
  memory savings or a reviewer assertion.
- [ ] Close selected-profile packed-attention, scalar/NEON, exact quantized
  checkpoint, prefix/adapter/cancellation and discovery-inventory gates. Charge
  scales, rotations, scratch and retained copies; preserve FP32 GDN/conv state.
  Evaluate `#21` calibrated K-cache mean centering independently only after K1
  baseline attribution. Bind rotated `K4` per-layer/head/channel means to
  separate center-vector storage and identity accounting, and qualify held-out
  answer parity under the [quantized KV contract](docs/quantized-kv.md#qualification-contract).
- [ ] Qualify Prism's explicit `rsq4vf` fitted-value and `rsq4kvf` scale–code co-optimized
  (`K`+`V`, codec v3, `262,144`-token ceiling in source across `prism-inference`,
  `bonsai-cpu-policy`, and `bonsai-broker` release-gate) candidates against
  unchanged `rsq4`: bounded native encoding/whole-request cost and held-out
  quality under K1's source, power and budget controls (hosted CI and live X1/X2 device
  qualification remain pending). Its guarded rotated
  reconstruction improvement and unchanged record size do not qualify answer
  quality or a default change. See the [candidate contract](docs/quantized-kv.md#fitted-value-scale-candidate).
- [ ] Only for material recurrent-state traffic/storage, compare FP16/BF16 recurrence
  with FP32 using mandatory **Stochastic Rounding (SR)** per
  [Lost in Rounding](docs/research-register.md#hybrid-gated-deltanet-full-attention-and-multimodal-efficiency)
  (`arXiv:2611.12127`; Round-to-Nearest 16-bit GDN state is rejected due to
  overthinking loops and cap hits), then at most one DAMP-inspired split; qualify
  trajectory error, convolution, rounding/RNG, restore and total benefit before
  extra factors.
- [ ] For long-context/thinking KV pressure beyond K4/V4 (`rsq4`), evaluate
  [GateSight](docs/research-register.md#hybrid-gated-deltanet-full-attention-and-multimodal-efficiency)
  (`arXiv:2610.14754` GDN-gate-guided query-agnostic eviction compounding
  multiplicatively with `rsq4`), long-CoT `iS-KV`/`AbridgeKV`, and conditional
  [VisionWeave](docs/research-register.md#hybrid-gated-deltanet-full-attention-and-multimodal-efficiency)
  (`arXiv:2610.07987` elastic spatial visual tokens for multimodal `mmproj`) as
  separate artifact/profile gates requiring retrieval, creative-continuation and
  rollback qualification.
- [ ] Only for a demonstrated weight/codec bottleneck, evaluate exact entropy
  coding, including full-precision codecs, with random access and decode cost
  against PTQ1. Gate exact FP16 KV codecs on material selected-context traffic
  and transfer/inactive-session codecs on a demonstrated capacity or transfer
  need. New codebooks/rotations/scales need bounded native layerwise cost and
  held-out quality preflight under
  [compression constraints](docs/inference-algorithms.md#compression-and-approximation-constraints).
- [ ] Investigate multi-head latent attention (MLA) only for a measured
  full-attention/cache bottleneck and compatible trained or converted weights
  for the selected base, with reviewed quantization, adapters and Rust kernels.
  Scope conversion to the 16 GQA full-attention layers; preserve the 48
  GDN/convolution layers. Use a separate model/graph identity and explicit rollback.
  Compare against current GQA/K4/V4 for held-out complete-answer and long-context
  quality, prefill/decode latency and total memory, including workspace,
  checkpoints and retained copies, under [source, power and budget controls](docs/validation.md).
  Require quality acceptance and measured whole-request benefit before adoption.

## Hardware selection

- [ ] Extend checked inventory and model-free plans with independently verified
  SoC/SKU, accelerator runtime/firmware and signed backend readiness under
  [hardware policy](docs/hardware-capabilities.md). Qualify Doctor's scoped
  registry SKU label and compare it with independent hardware evidence.
  Qualify the shared model-free capability deadline, final output bounds, native
  Job teardown and receipt admission in the Tools lane and on the pinned runtime.
- [ ] Qualify scalar/NEON, detected DOTPROD/I8MM, thread topology, wait and power
  choices, with independent fallback and source-bound code generation.
- [ ] Measure event waits versus polling and valid energy telemetry before
  selecting idle/active power policy or claiming energy benefit.
- [ ] Qualify the bounded deterministic profile catalog and live-resource
  admission against independently verified common evidence. Populate profiles
  from exact-source passing backend verdicts and connect serving only after
  applicable profile evidence passes the independent policy checks;
  the current catalog is an offline policy. Verify fallback diagnostics for Auto
  and direct success or rejection for strict backend selection.
- [ ] Connect truthful requested/effective diagnostics and native Auto controls
  only to qualified profiles and explicit supported subsets.
- [ ] Qualify request-boundary invalidation, complete state migration, driver/
  memory changes, device loss and strict-backend failure without silent replay.
- [ ] Qualify X1/X2 automatic operation, clean installation, pressure, upgrades
  and rollback independently; CPU fallback must retain its own acceptance.

### Snapdragon performance survey implementation

The [November survey](docs/research-register.md#november-2026-snapdragon-x-elite-and-x2-elite-extreme-performance-survey)
supplies sources for these experiments. The daily-use decision order and each
backend's existing acceptance sequence govern when to run them.

- [ ] Qualify native broker ETW attribution under the
  [broker trace contract](docs/validation.md#windows-broker-trace-attribution).
  Validate startup, first delivery, terminal framing, Stop, error and teardown
  markers. Correlate WPR/WPA CPU ready/wait, file I/O and faults. Enumerate
  supported PMU sources before using WPR or Arm WindowsPerf counters. Evaluate
  Snapdragon Profiler and the separate Qualcomm Device Cloud HTP workflow on
  matching target and driver identities. Use AC and saver transition observations
  where exposed alongside required endpoint snapshots. Keep timing arms
  unprofiled and energy claims tied to independently valid telemetry.
- [ ] Qualify the added Windows SVE/SVE2/SVE I8MM/SME/SME2 observations and
  matched-worker X2 placement plan. Bind the plan to a measured worker
  placement, with defaults on the control arm, phase-specific latency and
  speech/UI contention. Use native cache relationships if CPU sets report
  a flat LLC. Use the [CPU experiment contract](docs/cpu-kernels.md#snapdragon-cpu-performance-experiments)
  for existing SVE versus NEON, the exact SME/ZA probe and any resulting packed
  tile. Apply LLVM Oryon-1 and `llvm-mca` to diagnosed issue pressure. Evaluate
  Ripple, KleidiAI, XNNPACK and BitNet layouts under the existing packed
  kernel gates. Gate hosted Rust PGO, AdvSIMD `expf` and background thread
  QoS on a measured hotspot or contention case.
- [ ] Use cold-launch attribution to compare Runner/Prism mapped read-ahead
  and ordered digest costs separately in matched X2 cold and warm launches.
  For Prism `f488939`, verify distinct 16 MiB hints, the one-pending-window
  bound, exact ordered 4 MiB hash checkpoints, short tails, cancellation,
  joins and buffered fallback. Use the
  [mapping and startup controls](docs/swift-memory.md#mapping-and-startup) to
  screen bounded, largest-first aligned staging reuse and excess-capacity
  release (`#16`) only for measured accelerator upload or cold-load staging
  costs. Attribute physical storage wait and ordered CNG work in each verifier
  before screening device-aligned unbuffered I/O against mapped verification
  (`#17`). Require an end-to-end cold-loading improvement, exact digest parity,
  logical seek semantics and buffered fallback. Keep `#18` selective mapping
  conditional on an observed storage bottleneck and preserve independent digest
  verification in each path.
- [ ] Qualify the expanded Vulkan and OpenCL discovery with actual X1/X2
  driver identities. Under [Adreno](docs/adreno.md#performance-experiments-and-driver-controls)
  and `#39`–`#40`,
  attribute time with Vulkan timestamps, GPUView and host waits, and add the
  upstream RMSNorm/RoPE and divergent subgroup numerical controls. Screen
  direct and in-register packed cooperative loads, short verifier tiles,
  fused/decomposed attention, or coalesced payload/scale layouts only where
  the corresponding bottleneck is observed. Evaluate OpenCL command buffers
  or Qualcomm recordable queues for dispatch overhead and on-chip memory
  for bounded hot scratch. Bind driver/compiler, cache lifetime and replay
  dependencies, and use a stock supported OpenCL model as a separate control.
  Quantify Vulkan pipeline misses under current per-launch scratch before
  admitting a persistent cache tied to the driver and pipeline artifacts.
  Qualcomm's D3D12 Advanced Shader Delivery is a reference for this decision.
- [ ] Qualify the [GenieX v0.12.0 signed control](docs/hexagon.md#signed-geniex-access-control)
  independently on X1 and X2 with one pinned stock GGUF and CPU/NPU/hybrid
  arms. Verify the catalog, Windows runtime, driver and effective placement,
  and charge input padding, repacking and initialization. Use the
  [Hexagon contract](docs/hexagon.md) for QAIRT/MCDM queue attribution,
  HMX/HVX and MixFold low-bit studies, resident packed DMA work (`#41`–`#43`),
  and matched sustained/burst policy (`#44`). Gate numerical changes and
  any update of the existing signed production candidate independently.
- [ ] Screen QNN EP and Windows ML with one faithful prepared speech or
  retrieval graph, including CPU fallback detection, cached/cold preparation,
  host/HTP timeline, competing chat and quality. Use AI Hub profile evidence
  for external controls and verify WinML X2 provider acquisition separately
  from direct QAIRT. Require fidelity and resource admission before using
  QNN block quantization, LoRAv3 or Windows speech alternatives. Investigate
  DX CGC and Vulkan compiled QNN data graphs once real Windows adapter and
  operator capability is established. See [Hexagon](docs/hexagon.md#prepared-graphs-and-kernel-experiments)
  and [Adreno](docs/adreno.md#performance-experiments-and-driver-controls).

## CPU kernels

- [ ] Qualify the explicit one-worker broker override with X1 and X2 family
  selection. Verify the pinned native child starts with one effective decode
  worker and that readiness matches before using it as a serial control.
- [ ] Qualify direct NEON scale loads in the 1-, 4-, 8- and 16-row PQ2 decode
  kernels. Verify native ARM64 release linking, bitwise parity with the existing
  fallback, malformed scales, odd-aligned rows and exact tails. Compare matched
  CPU-only X1/X2 requests before claiming decode throughput improvement.
- [ ] Qualify fused binary64 accumulation in native packed-key attention.
  Check ordered scalar-bit parity for three- and four-bit codecs, grouped and
  paired score scans, page tails and rejected nonfinite scores. Verify native
  ARM64 code generation and compare matched long-context X1/X2 complete requests
  using the selected K4/V4 cache.
- [ ] Run the [CPU worker wait comparison](docs/cpu-kernels.md#cpu-worker-wait-comparison)
  with prebuilt matched X1/X2 arms, quiet and under representative speech/UI
  contention. Run Prism's supervised row-pool regression in hosted native
  Windows ARM64 CI, then establish wakeup, shutdown and complete-state parity
  before any default decision. Attribute the caller's completion wait separately.
  Compare an elapsed-time cap only if caller spinning materially contributes to
  contended token gaps or CPU time. Use claim attribution and `#24` for any later
  granularity or projection-prefetch change.
- [ ] Qualify [bounded attention score growth](docs/cpu-kernels.md#bounded-attention-score-growth)
  in the later Prism source candidate: strict native Release analysis/linking,
  poisoned ordinary/tiled scores, reservation refusal, capacity ceilings and
  short tails; complete-model state/logits/adapters/cancellation and matched
  CPU-only request benefit. Account for larger early-context capacity within
  unchanged admission; source zero-store counts establish no process-RAM savings.
  The shared local run stopped before Prism compilation/tests. Release and repin
  only through the existing source/bundle workflow; preserve 0.1.28 rollback.
- [ ] Qualify the [ggml-inspired execution controls](docs/cpu-kernels.md#fusion-witnesses-precision-admission-and-few-token-tiles):
  actual completed fusion counts versus separate arithmetic, adapter/unsupported
  capability rejection before callbacks, pinned BF16/F32 precision boundaries,
  portable Q4/Q8 shared weight decoding and 2/3/7/9/17/24-token tails/recovery.
  Require native/feature-disabled strict Release analysis and focused controls,
  ARM64 scalar fallback, full-model state/logits/adapters and matched request
  benefit before promotion of the selected execution path.
- [ ] Qualify final-source exact/failure controls, strict native ARM64 Release
  analysis/linking, disabled-feature fallback, ARM64 codegen/resources, complete
  model state/logits/adapters/cancellation and matched CPU-only request benefit
  under [CPU acceptance](docs/cpu-kernels.md#numerical-and-resource-acceptance).
  Preserve matching helper/runtime source identities; apply [cross-generation promotion](docs/cpu-kernels.md#cross-generation-cpu-promotion)
  only within its reviewed shared-path scope.
  Qualify changes already present in the comparison baseline at its existing
  pin. Bind newer release candidates to their exact source locks. Revisit the
  [reviewed layout references](docs/cpu-kernels.md#external-layout-and-microkernel-references)
  only for an attributed projection bottleneck.
- [ ] Qualify the [current-source X1 and X2 CPU comparisons](docs/cpu-kernels.md#current-source-comparison-admission).
  Select and independently review two exact revisions with the same reviewed
  adapter-free Bonsai 2.5 PQ2 collector. Produce prebuilt checked arms and a
  source-bound Runner helper, then verify the preparation, positive and rejection
  controls, including admission of Prism 0.1.43's exact collector files and
  rejection of mixed file sets, duplicate request pins and positional replay
  records with matching digests. Verify producer provenance, native resource and
  cleanup supervision, and aggregate/per-arm power. Use the existing native
  plan, prepare, capture and evaluate commands to check comparable arms before
  execution and score retained results against declared limits. Verify the
  reviewed scratch-reporting collector sets used by Prism 0.1.51 and subsequent
  source, including rejection of different collector bytes across the arms.
  The [comparison preparation](tools/cpu-bundle/README.md#current-source-preparation-and-capture)
  names same-collector pairs for the post-0.1.51 CPU changes and for the later
  combined prefill, packed-KV rotation and GDN decode changes. For the latter,
  qualify complete-model state and logits with reused projection outputs and
  compare K4/V4 complete requests with the same 16-token tiles on both families.
  Require separate state, numerical and fallback evidence. Record ineligible timing or energy
  comparisons. Equal power endpoints leave continuous stability unknown.
  Capture an eligible short-request comparison independently on each family,
  then record the promotion or hold decision. Update README measurements only
  after a freshly declared, source-bound capture with aggregate and per-arm power
  and cleanup observations. Qualify long prefill and daily-use adapters independently.
- [ ] Qualify Prism's retained I8MM activation panels (`05ccb6a`) and grouped
  provisional GDN decode admission (`439e713`). Cover growing, shrinking and
  odd prefill tiles, active-prefix identity and scratch bounds, malformed GDN
  geometry, late-group replay, native ARM64 and feature-disabled arithmetic,
  strict Release analysis/linking and full-model state/logit parity. Compare
  matched X2 complete requests for the selected prefill and decode profiles.
  Include whole-head provisional GDN decode (`68b32ec`). Verify late dot or
  scale overflow with zero operands, publication at the eight-row boundary and
  replay from immutable state. Screen the exact path on both X1 and X2.
- [ ] Qualify Prism's zero-state pinned WY prefill (`5c9766e`) and grouped FP16
  value scan (`adbb3bc`). Verify positive-zero state, nonfinite input rejection,
  resumed state, packed probability and output bits at cache boundaries, and
  the scalar fallback and bounded NEON stack on native ARM64. Compare cold-prompt
  latency with the default K4/V4 cache and FP16 decode separately on matched X2
  requests. Production linking and complete-model parity remain required.
  Include the native store-time WY state check (`1cb0326`). Check late nonfinite
  values, vector and scalar tails, preserved state-before-output rejection and
  the feature-disabled path. Attribute the removed matrix read with matched
  complete requests and review the native mask's register and stack cost.
- [ ] Qualify Prism's grouped K4/V4 decode scale reuse (`74531b4`, `d0871c2`).
  Verify exact F32 weighting and accumulation, zero-scale rows, late-window
  rejection without publication and 64-row block tails across sealed pages
  and the current row. Check native NEON and portable fallback separately,
  including compiled parity and complete-model state. Compare matched X1 and
  X2 short and long requests with the default cache before release and repin.
- [ ] Qualify Prism's shared packed-KV decode head schedule. Check that scratch
  sizing and dispatch use the same head groups and order across worker counts,
  including serial dispatch, and verify exact logits and state with native NEON
  and the feature-disabled fallback before measuring complete requests.
  Include direct query and inverse-value rotation in provisional packed-KV
  scratch. Check grouped, paired-token and scalar parity, nonfinite and overflow
  rejection, publication boundaries and X1/X2 CPU-only complete requests.
- [ ] Qualify Prism's causal tiled-prefill scheduler changes (`98f5f1b`) on X1 and X2.
  Cover reuse across attention layers with identical scheduling geometry and
  rebuilds after geometry changes or failure. Check growing tiles, odd tails
  and tied sort keys, then compare
  complete requests with the same explicit tile size, workers and KV codec.
  Include the desktop's 16-token prefill path and separate FP16 and packed KV
  controls. Qualify Runner hosted CI and X1/X2 parity and throughput for
  `#29`'s consumer-layout `[token][head]` FP16 probabilities and KV-group-aligned
  head and tile tail balancing. Preserve the FP16 boundary and reduction order.
  Include final-layer parallel packed K/V append (`1b57099`) with one-worker
  controls, odd tails, page crossings, state-only and final-logit parity, and
  cancellation before publication. Attribute cache encoding separately.
- [ ] Qualify [scan-owned values and joined prompt projections](docs/cpu-kernels.md#scan-owned-packed-values-and-joined-prompt-projections).
- [ ] Qualify [joined BF16 recurrent projections and four-bit KV lookup](docs/cpu-kernels.md#joined-bf16-recurrent-projections-and-four-bit-kv-lookup):
  native ARM64 strict Release analysis, exact arithmetic/failure and disabled-feature
  controls, production linking, ARM64 codegen/resources, complete-model
  state/logit/adapter/cancellation parity and matched CPU-only request benefit.
  Retain matching helper/runtime identities and a verified runtime rollback.
- [ ] Qualify [ordered packed-KV code selection](docs/cpu-kernels.md#ordered-packed-kv-code-selection):
  exhaustive-search record identity, rounded first-code ties, atomic rejection,
  native/portable and feature-disabled controls, complete-model state/adapters/
  cancellation and matched CPU-only complete-request benefit before promotion.
  Include Prism's fused fitted-scale reconstruction error for `rsq4kvf`.
  Verify ordered binary64 sums, binary32 reconstruction rounding, late rejection
  and packed-record identity. Confirm native ARM64 compilation after restoring
  the fitted-error kernel's NEON imports. Attribute cache-write costs in prefill
  and decode on matching X1/X2 requests before claiming a speedup.
- [ ] Qualify [joined BF16 prompt tiles and fused packed-KV scans](docs/cpu-kernels.md#joined-bf16-prompt-tiles-and-fused-packed-kv-scans):
  final-source native/portable and feature-disabled arithmetic, adapter, failure
  and recovery controls, strict Release analysis/linking, codegen/resources and
  complete-model parity. Use a matching-candidate complete-request packet for
  X1 benefit. An attribution run needs a baseline carrying the same collector
  without the selected changes. The collector landed after both changes.
- [ ] Qualify [head-scoped GDN decode and packed value result checks](docs/cpu-kernels.md#head-scoped-gdn-decode-and-packed-value-result-checks):
  compiled native/portable arithmetic and failure controls, feature-disabled
  fallback, strict ARM64 Release analysis/linking, codegen/resources,
  complete-model parity and matched X2 CPU-only request benefit. Preserve the
  earlier failed Cargo diagnostic separately from source-bound tool-Job checks;
  retain the pinned runtime as rollback.
- [ ] Qualify [provisional GDN and prepared current-token KV](docs/cpu-kernels.md#provisional-gdn-and-prepared-current-token-kv):
  native/portable exact arithmetic, late-failure rollback, stale-record rejection,
  selected-cache and FP16 state/adapter/cancellation parity, codegen/resources and
  matched CPU-only complete-request benefit. Retain the pinned runtime as rollback.
- [ ] Qualify [prepared packed-KV queries and CPU preparation reuse](docs/cpu-kernels.md#prepared-packed-kv-queries-and-cpu-preparation-reuse).
- [ ] Qualify [parallel packed-cache prompt attention](docs/cpu-kernels.md#parallel-packed-cache-prompt-attention):
  serial/tiled causal logits and complete-state parity, sealed-page boundaries,
  raw-row identity, cancellation/late-failure rollback, strict Release analysis,
  worker/score-scratch bounds and matched X2 complete-request benefit. Preserve
  the explicit tiled-prefill opt-in and published runtime rollback. Include
  reuse of all complete caller score slices (`2f0c2dd`) in scratch accounting
  across tile sizes and context lengths.
- [ ] Qualify [zero-weight packed values, temporal GDN heads and joined Q8 tiles](docs/cpu-kernels.md#zero-weight-packed-values-temporal-gdn-heads-and-joined-q8-tiles):
  exact native/portable and feature-disabled controls, strict ARM64 Release
  analysis/linking, codegen/stack and resource review, complete-model
  logits/state/adapters/cancellation and matched CPU-only complete-request benefit.
  Keep ordinary K4/V4 decode, explicit tiled prefill and PTQ1 gates separate;
  retain a verified rollback while qualifying the selected execution path.
- [ ] Qualify [compact KV rotations and joined Q8 decode siblings](docs/cpu-kernels.md#compact-kv-rotations-and-joined-q8-decode-siblings):
  native ARM64 strict Release analysis, helper/runtime arithmetic and failure
  controls, feature-disabled execution, production collector linking, codegen/
  stack/resources, complete-model state/logits/adapters/cancellation and matched
  complete-request benefit. Include the independent integrated temporal GDN
  controls. Preserve matching helper/runtime source identities
  and a verified rollback while qualifying the selected execution path.
- [ ] Qualify [scoped recurrent RMS weights](docs/cpu-kernels.md#scoped-recurrent-rms-weights):
  native/portable and feature-disabled arithmetic/failure controls, graph
  recovery, strict ARM64 Release analysis/linking, codegen/resources,
  complete-model state/logits/adapters/cancellation and matched CPU-only request
  benefit before promoting the selected execution path.
- [ ] Qualify [CPU preparation candidates](docs/cpu-kernels.md#cpu-preparation-candidates),
  [dispatch and attention preparation](docs/cpu-kernels.md#dispatch-and-attention-preparation) and
  [tiled dispatch and adapters](docs/cpu-kernels.md#tiled-dispatch-and-adapter-preparation), retaining each
  path's independent integration, numerical, fallback and benefit gates.
- [ ] Qualify [exact rotation butterflies, BF16 row pairs and recurrent validation](docs/cpu-kernels.md#exact-rotation-butterflies-bf16-row-pairs-and-recurrent-validation):
  final-source native ARM64 strict Release analysis and linking, independent
  scalar-bit/failure and disabled-feature controls, ARM64 codegen/stack/resources,
  complete-model state/logit/adapter/cancellation parity and matching-source
  complete-request CPU benefit. Keep singleton exact-prefill convolution separate
  from ordinary decode. Preserve matching helper/runtime source identities
  and a verified rollback while qualifying the selected execution path.
  Include exact parity and physical X1 timing for `#27`'s fused causal 3-tap
  convolution, SiLU and ClampedL2 Q/K normalization with joined BF16 alpha/beta.
  Verify pinned decode still rejects nonfinite prior state and projections
  through the raw convolution check, including zero coefficients and SIMD tails.
- [ ] Qualify [grouped dispatch, half widening and exact LUT execution](docs/cpu-kernels.md#grouped-dispatch-hardware-half-widening-and-exact-lut-execution).
  For the explicit opt-in executor, compare preparation, retained scratch,
  scalar/NEON identity and complete-request cost. Extend cross-token LUT
  consumers only when runtime correctness and current-source CPU comparisons
  attribute useful work. Preserve transformed bases, causal state and rollback.
- [ ] Qualify [complete-row SDOT, fixed attention lanes and bounded GDN phases](docs/cpu-kernels.md#complete-row-sdot-fixed-attention-lanes-and-bounded-gdn-phases).
- [ ] Qualify [scoped PQ2 validation, tiled Q/K/V and temporal GDN](docs/cpu-kernels.md#scoped-pq2-validation-tiled-qkv-preparation-and-temporal-gdn).
- [ ] Qualify [native Q8_K preparation, fitted KV errors and WY score storage](docs/cpu-kernels.md#native-q8_k-preparation-fitted-kv-errors-and-wy-score-storage).
  Run the named native and feature-disabled correctness controls, strict ARM64
  Release analysis and production linking, and full-model logits, state, adapter
  and cancellation checks. Compare adapter-free PQ2 complete requests on both
  X1 and X2 with the same collector, cache, worker and tile profiles and matched
  power. Attribute decode, cache-write and prefill effects separately. Preserve
  the pinned runtime as rollback until exact-source qualification and publication.
- [ ] Qualify [combined token-inference headroom candidates](docs/cpu-kernels.md#combined-token-inference-headroom-candidates).
  Keep projection, packed-KV, recurrent, adapter and sampler controls independent
  while admitting only the final integrated source. Prism `74596ba` passed
  strict native ARM64 and feature-disabled Release analysis and 30 named native
  regressions, including scalar-bit and failure/retry controls. The further
  four-lane exact-work candidate is Prism `d78c054` (scoped PQ2 and Q8 maxima,
  packed-KV scans/rotation/normalization/softmax, temporal GDN deltas,
  LoRA prefill and ordered sampling). Its sole declared integration workload
  failed at native supervisor request-path admission before Cargo started;
  no final-source compiled verdict exists. Prepare an admitted external or
  stdin request for the next independently authorized workload, and collect
  strict native/fallback Release analysis and the named integrated regressions.
  Remaining gates include production Release linking, feature-disabled execution parity,
  scratch and generated-code review, full-model state/logit/adapter/cancellation
  parity, and matched-power X1/X2 complete-request comparisons. Keep adapter-free
  PQ2, explicit PTQ1, selected K4/V4 cache and DaisyRose adapter gates separate.
- [ ] Qualify direct PTQ1-by-Q8_K arithmetic separately from original-PQ2 and
  scalar controls; preserve packed scales, transforms, block boundaries and FMA order.

## Adreno Vulkan

Use the [published PrismML backends][prism-llama-snapshot] as prior art for
dispatch, layout traversal and scheduling. The public OpenCL/HTP low-bit
formats differ from active Bonsai PQ2/PTQ1. Keep the packed Vulkan reference and
the Rust runtime's exact model arithmetic as separate sources of truth.

- [ ] Qualify Runner's explicit Vulkan launch profile against the pinned worker
  on X1-85 and X2-90. Verify F16 KV admission, CPU-option exclusion, fixed
  sampler capabilities and effective batched-graph placement. Qualify the
  source-bound `vulkan-serving-access-v1` prebuilt
  workflow and verify ICD access, mitigation and teardown under both desktop
  PSEC and direct headless launch policies on each family before model loading.
  Review the family-matched two-route verdict and its observed adapter, driver
  and API identity on each host.
  Retain losing outcomes.
- [ ] **Adreno suffix verification.** Serve exact sampled suffix proposals on
  the explicit F16-KV Vulkan graph using existing small-N packed projection and
  Flash GQA-6 kernels (`#39`/`#40`). Prism `f7203f6` adds opt-in all-row
  causal execution for 2–8 tokens. Serving leaves it disabled pending device
  parity. Prism `338a7a2` and `ab3650d` reuse append-only history during sampled
  rollback and attribute sampled serving phases. Account for initial prompt
  logits and provisional output rows. Commit accepted KV, GDN/conv, token, sampler,
  grammar and RNG state atomically through mismatch, EOS, output cap,
  cancellation and backend error. Compare sequential full logits and complete
  state with `1`, `2`, `4` and `8` rows, then measure committed tokens per
  second, TTFT and full answers on X1-85 and X2-90. Share the verifier with
  B25-2 where its target contract matches. Qualify the supported Runner request
  path without admitting CPU-only options to the Vulkan profile.
- [ ] **Compact vocabulary output.** Qualify the resident Vulkan vocabulary
  head's compact argmax for the attested `top_k: 1` subset. Prism `e1b2c97`
  integrates the sampler and the Runner broker admits the explicit request only
  on a worker advertising the capability. Verify exact ties, subnormals,
  nonfinite handling, RNG, checkpoint reuse, cancellation and full-logit fallback.
  Qualify the opt-in Prism `--vulkan-compact-sampled-top-k` candidate for
  `k=2..20` and its full-logit fallbacks. Runner's explicit broker-only route
  and Prism `5c53b20` bind the option to active authenticated readiness. Run
  the owning parser, readiness and canonical-request regressions. The verified
  Prism v0.1.53 release commit `31d60fa` is the exact broker allowlist entry;
  Runner v0.3.41 pins that verified bundle and the coordinated broker capability
  regression passed. Qualify the exact physical request and readiness rejection
  paths; all other pins remain rejected.
  Compare signed Hexagon separately
  after solver admission. Include masks, history penalties, operation order,
  ties, RNG and logprobs in the controls. Record
  transfer bytes and complete-request crossover for supported PQ2/PTQ1 and
  adapter profiles. See [upstream stable HTP top-k][llama-htp-topk].
- [ ] Qualify the pinned Prism X1-85 GQA-3 decode, dual-wave Hadamard and 16-token
  GEMM path (`5b8da0a`) and shared X1/X2 batched graph improvements. Compare
  submission counts, arithmetic, placement, prefill and complete-request
  latency independently for each family before serving promotion.
- [ ] Qualify the pinned Prism direct Vulkan logits readback (`902007f`): native
  Release analysis/linking, mapped-buffer and request failure controls,
  full-vocabulary bit parity and X1/X2 complete-request timings before serving
  promotion.
- [ ] Qualify Prism's model-bound Vulkan RoPE preparation (`a0abac6`) on X1-85 and X2-90.
  Check bit parity across tile widths and positions, full-model logits/state
  and cancellation, then compare complete-request prefill and decode timings on
  each family. Record the private graph submission count (`8f4ae39`) alongside
  phase timings for the whole-graph candidate.
- [ ] Qualify Prism's capability-selected Vulkan pipeline cache on X1-85 and
  X2-90. Confirm cold initialization and warm reuse on launches with persistent
  cache storage, including portable integer dot and non-wave64 shader variants.
  Verify stale and corrupt cache recovery, the explicit kernel-path contract,
  and matched-power startup through authenticated readiness.
- [ ] Qualify packed Vulkan upload scale validation during coalesced repacking
  (`0abf67b`). Verify PQ2, PTQ1 and Q8_0 layouts, padded and partial row tiles,
  late rejection before upload and private scratch reuse through both graph
  and composite paths. Compare matched X1-85 and X2-90 startup through readiness.
- [ ] Qualify explicit Vulkan/composite placement on the pinned runtime and
  active Bonsai 2.5 profiles. Bind operation support, effective placement,
  fallback and transfer ledgers to selected graph shapes. Qualify PQ2 and PTQ1
  independently with adapter-free and approved multi-rank LoRA arms. Verify
  admitted weights and scratch, complete logits/state, lifecycle and cleanup.
  Compare whole-layer/graph batching with matched CPU and qualified Hexagon
  serving under TDR, pressure and cancellation controls on X1-85 and X2-90.
  Attribute startup, preparation, transfers, synchronization and complete requests.
  Retain the [historical synchronous per-projection X2 loss](docs/adreno.md)
  as a design limit. Compare bounded fused and
  [decomposed attention](docs/adreno.md#decomposed-attention-candidate) only
  after attributing complete-request cost.
- [ ] Qualify the opt-in native ARM64 OpenCL original-PQ2/Q8_K projection
  pilot under the fixed graphics-probe policy, including owning hosted analysis/linking,
  exact input/kernel/device identities, every-block scalar replay and terminal
  cleanup. Qualify X1-85 through its separately selected kernel and device path.
  See the [Adreno source and device contract](docs/adreno.md#opencl-access-and-source-audit).
- [ ] Optimize measured bottlenecks only, including packed kernels, reusable
  weights, cache/lifetime accounting and bounded scratch.
  After Vulkan and sampled-verifier parity, screen
  [K/V tile reuse across query rows](docs/adreno.md#kv-reuse-across-verifier-query-rows)
  if measured K/V traffic limits throughput. Compare with `#40` independently
  on X1-85 and X2-90. Keep short-block projections conditional under `#24`/`#39`.
- [ ] **Reduce Adreno recording and submission overhead.** Attribute recording,
  queue wait, submissions and transfer time. Compare range-scoped dependencies
  for overlapping reads/writes, including scratch and split-K, with the current
  synchronized graph. Preserve visibility and terminal buffer ownership under
  cancellation, loss and scratch reuse. Qualify the shared GQA-3 cached decode
  path and the early cold-cache submissions in Prism `9aa8f89`. Compare host
  recording, submission, fence wait and mapped transfer using Prism `f976d9c`.
  Prism `3f6202f` scopes cached barriers to one backing buffer where shader
  bindings and byte ranges prove the dependency. Validate physical parity and
  dispatch cost. See
  [PrismML Vulkan queueing][prism-llama-vk-queue] and
  [range dependencies][prism-llama-vk-ranges].
- [ ] **Tune packed Adreno geometry in the active graph.** Screen 4/8-output
  rows, coalesced packed loads, PTQ1 short-column scheduling and a packed-weight
  FP32-activation alternative when quantization dominates. Compare bounded
  scalar attention tiles for head dimensions above `128` when spills or TDR
  limit throughput. Qualify signed and mixed-dot capabilities independently
  using Runner's separate packed-dot properties (`16640ebf`),
  check packed byte extraction for X1/X2 compiler errata, and isolate skinny
  F16/cooperative-matrix numerics. Reuse existing OpenCL row variants and Vulkan
  kernels. Preserve active PQ2/PTQ1 layouts and reference arithmetic. See
  Qualcomm's [row tiling][llama-adreno-rows], [attention spill bound][llama-adreno-attn]
  and [packed byte lowering][llama-adreno-bytes] and PrismML's [PTQ1 scheduling][prism-llama-vk-ptq1],
  [FP32 activation path][prism-llama-vk-f32] and [integer dot admission][prism-llama-vk-dot].
- [ ] **Reduce recurrent and KV traffic.** Check indexed FP32 state and narrowed
  state copies against sequential and verifier replay where multiple owners
  share storage. Prism `ac871a3` adds exact disjoint descriptor slots and
  pre-recording geometry rejection, including a two-owner physical replay
  fixture at every accepted prefix. Prism `f54cef9` extends the ignored physical
  replay fixture to the fused convolution/GDN lifecycle, including zero through
  full accepted prefixes, independently derived raw history, divergent replay
  and neighboring owner bits. The two model-free controls and the exact
  physical X2 fixture passed on released Prism v0.1.53 in the
  [bounded X2 replay workload](docs/evidence/adreno-x2-replay-2026-12-04.md).
  X1 remains unavailable; qualify its independent physical fixture and
  integrate and qualify the indexed path in the graph/serving lifecycle before
  promotion. Qualify direct KV checkpoint delta readback and recurrent matrix
  capture across append, divergence and failure. Qualify Prism's
  opt-in gate calculation per value head/token
  in the fused Conv1D/SiLU/L2 epilogue (`aa7d18d`) against the separate gate
  launch. Verify
  bit parity for the alpha/beta outputs and complete rollback across exp/log
  and divide lowering on X1/X2. Preserve independent owners and exact
  checkpoint bytes. Keep BF16 state under its separate numerical gate.
  The released v0.1.53 X2 synthetic F16 fused/decomposed attention and all-row
  short-verifier state/logit and rollback cases also passed in the same evidence
  record's separate workload. Actual-model placement and verifier parity and
  physical X1 remain open. After those gates, screen native `rsq4kvf` tile
  decode when long-context K/V traffic
  limits whole requests. Prism `97fe7e3` adds a CPU GQA-6 fitted-KV causal tile
  regression across 65 pages plus a three-row tail; its default and parallel
  owning compiled verdicts remain pending. This is not a native GPU codec or
  a quality/resource result. Include grouped K/V reuse, terminal tails, causal
  masks and existing quantized-KV quality and resource gates. See PrismML's
  [GDN gate fusion][prism-llama-gdn-gates], [indexed state][prism-llama-gdn-index]
  and [state storage][prism-llama-gdn-storage].
- [ ] Qualify full-device benefit, pressure/device-loss/cancellation recovery,
  rollback, resources and safety before selecting a GPU profile. Keep serving-level Adreno
  GPU, async storage and DCVS/power-scaling gates from screening items `#39`–`#44`
  behind hosted CI, physical hardware evidence and matched host/device attribution.

## Hexagon NPU

- [ ] Qualify imported-secondary-arena sealing in the native resident path:
  refusal before writer callback, byte/handle/report mutation or queue submission;
  unused arenas stay dirty/unimported and preprepared views remain usable after
  import. Verify primary append-after-warm flushes and independent shape identity,
  native ARM64 strict Release analysis, owning compiled controls and signed-device
  coherency/lifecycle acceptance before device-profile promotion.
- [ ] Qualify the implemented six-arena/168-projection `native-q2` placement:
  exact selected tensors, adapter/full-state parity, arena admission, load costs,
  fallback, persistent lifecycle and complete-request benefit under [Hexagon policy](docs/hexagon.md).
- [ ] Qualify the implemented `HTP v73` X1 composite placement and telemetry in
  physical X1 hardware runs: Prism `bonsai-hexagon-native` (`HtpArchProfile::v73_default`,
  partial secondary arenas), `bonsai-hexagon-runtime` (`X1_V73_MAX_NPU_LAYERS = 27`,
  nominal `plan_x1_v73_three_processor_placement` partitioning `168` NPU `Q2_0` + `232`
  GPU `Q2_0` projections), `CompositeProjectionExecutor`, `CompositeTelemetry`,
  `HybridPrefillCoordinator`, Runner `bonsai-broker` `"hexagon-native-q2-partial"`
  (`v73`/`v81`) startup readiness admission, Runner `1|4|8|12` row-worker admission
  with Snapdragon X1/X2 `8`-worker live host default, and Prism per-group
  `Transforms::project_group_into_with_executor` CPU sibling dispatch under partial
  executors under [Hexagon policy](docs/hexagon.md). Qualify Prism's private
  placement report and per-generation counts in the owning compiled lanes,
  then bind actual v73 and Adreno device identities, residency, completed
  projections and the fault latch in matched physical X1 runs.
- [ ] **Execute a bounded hybrid prefill schedule.** Qualify Prism's opt-in
  `--serial-hybrid-prefill` serving schedule with contiguous layer handoffs,
  generation-bound work counts and cancellation rollback. Prism `5c53b20` and
  Runner's broker-only source route bind the initialized serial schedule to
  its authenticated readiness fact. The released Runner v0.3.41 pins the
  allowlisted v0.1.53 `31d60fa` runtime. Qualify both matching and rejected
  handoffs and the serving-access route before a physical trial.
  Compare whole Adreno
  graph prefill and CPU tiled prefill with resident Hexagon decode. Screen
  double-buffered handoff for compatible placement, preserving generation-bound
  completion, causal state, bounded shared memory and cancellation. Prism
  `897ee3f` supplies model-free two-bank admission and generation-bound stage
  lease/terminal-drain controls; `dc1bcf6` binds each lease to exact row, layer
  and live activation-byte extents and rejects contradictory completion counts.
  Qualify those controls before connecting them to device work. Whole-graph
  state handoff, compatible split execution,
  real overlap and its benefit are still open. Account for
  transfer, overlap and contention in complete requests and retain losing schedules.
- [ ] Qualify the pinned model-thread initialization/readiness handshake
  and `startup_projection` facts, including failed initialization, CPU/external
  executors, actual resident counts/bytes and Runner's bounded observation
  parser. Cover both Bonsai 2.5 PQ2 and PTQ1 under full and partial admission on
  the supported v73/v81 placements. Bind the receipt to the selected active
  profile and exact runtime.
- [ ] Qualify existing full-FFN chains, sibling packets, multi-tile N=1 and
  tile-major reuse independently. Implement true N>1 short verification and
  prefill with a supported signed solver, causal state and bounded VTCM/DMA.
  Compare K-block partitioning for a few rows and row partitioning for larger
  batches with the N=1 controls. Charge RHS preparation, terminal drainage,
  accepted-prefix replay and complete-request cost independently on v73/v81.
  See [PrismML HTP shape selection][prism-llama-htp-params].
- [ ] **Reuse prepared Hexagon packets and RHS.** Cache compatible signed
  operation shapes and descriptors by arena generation and exact buffer ranges,
  pack/transform, K, tiling and ABI. Group eligible siblings behind a shared
  prepared RHS and reject reuse when epilogue geometry or adapter dependencies
  change. Invalidate on remap, release, shape change or fault. Check late
  failures leave descriptor, cache and queue state clean. Compare RPCs,
  staging bytes and complete requests against existing resident FFN and
  sibling paths. Prism `5360b47`, `7859bd0` and `50af60c` reuse FFN stage
  preparation and resident MulMat descriptor geometry. Prism `738bc1b` admits
  every member before arena import. Signed replay, shared prepared RHS and
  request comparisons remain open. See [PrismML graph reuse][prism-llama-htp-cache] and
  [same-input fusion][prism-llama-htp-fusion].
- [ ] Qualify Prism's checked-input reuse for resident FFN packets (`1fd73c4`).
  Verify one- and two-token packet descriptors, pre-import nonfinite rejection,
  geometry rebinding before writes, residual/LoRA parity and terminal fault
  handling. Measure matched X2 complete requests with the signed runtime under NPU-5.
- [ ] Qualify per-layer active-target gating and resident `ffn_down`
  multi-rank side branches on Bonsai 2.5. Verify completed fused packets with
  adapter-free, loaded-zero and configured DaisyRose conditions, including
  model-state/logit parity, finite factors, signed driver behavior and bounded
  scratch on X1/X2. See [resident packets and prefill](docs/hexagon.md#resident-packets-and-prefill).
- [ ] Integrate remaining RMSNorm/RoPE/attention/conv/GDN VTCM chains only where
  signed operation support, transformed bases, full-state ownership and measured
  benefit justify placement. Start with the existing V2 `RmsNormMulAdd`
  descriptor builder when the matching signed implementation is admitted.
  Prism `dbd7588` adds a source-only v73/v81 V2 candidate with fixed operand
  geometry, guarded VTCM and literal independent kparams byte fixtures; qualify
  those model-free results without treating them as signed queue support.
  Close package, catalog, session-start and queue ABI review before enabling
  V2. Prism's native Q2 entry points currently require the adopted V1 ABI.
  Qualcomm's [GenieX v0.12.1 candidate](docs/hexagon-source-audit.md#vendor-signed-v2-package-candidate-2026-12-04)
  has a published Microsoft-signed catalog claim and matching V2 opcodes, but
  a different unary parameter layout and VTCM semantics. Independently verify
  the exact SDK/catalog/DSP bytes and port its source-matched solver before any
  new queue admission. Retain V1 until that gate passes.
  Check grouped K/V reuse, direct compatible tails into provisional COW
  storage, DMA lookahead, padded VTCM short gathers and tail tiles with and
  without a mask. Preserve causal state and independent replay across rollback
  and partial completion. See [PrismML HTP fusion][prism-llama-htp-kv]
  and [attention DMA][prism-llama-htp-attn].
- [ ] Extend guarded-Q2/HMX projection controls to broader live activations,
  shapes, tokens, adapters, logits and complete state. Preserve original Q8_K and
  per-128 FMA, every-limb/plane comparisons, selected DSP identity, cleanup and
  source-bound numerical acceptance under [packed arithmetic](docs/hexagon.md#packed-arithmetic-and-graph-state).
- [ ] Qualify [bounded resident projection lookup](docs/hexagon.md#resident-identity-and-bounded-lookup):
  native-Q2/HMX shared-storage geometry, name-sensitive selection, stable handles,
  sibling reuse and complete metadata reservations; native/fallback controls,
  strict Release analysis/linking, signed execution, full-model state/adapters,
  cancellation/resources and matched complete-request benefit.
  Include reuse of the admitted resident entries for FFN-chain accounting, with
  failed preparation leaving evaluation flags and cache-hit counts unchanged on
  signed v73/v81 paths. Verify single resident-index resolution (`be3a020`)
  per group or chain member, exact selected names after host-weight release
  and unchanged queue and cache counters on rejected bindings.
  Include the single-projection path (`2c65407`) with released host weights,
  nonresident fallback, and unchanged geometry and allowlist rejections.
  Verify the one-pass paired FFN output copy (`0f5038b`) under native correlation,
  late nonfinite rejection, both-output poisoning, deadline and queue hygiene.
- [ ] Qualify persistent guarded-bridge session admission through the implemented
  explicit partial placement and whole-request reservation or a separately
  reviewed supported lifetime/fused design. Account for all prompt/output/attempted
  operations; resets must not replenish the terminal cap. Keep the default native-Q2
  persistent-session policy separate from guarded/model-probe controls.

### Promotion sequence

- [ ] **NPU-1 — Prepare the qualification packet.** Freeze Runner/Prism/compiler/
  executable, Bonsai 2.5 PQ2/adapter, X1 or X2 SKU, driver/runtime/catalog and
  DSP identities. Before expanding a selected workload, close applicable
  [signed-runtime/SDK/Windows ABI prerequisites](docs/hexagon-source-audit.md)
  and independent raw-byte replay. Retain raw inputs, outputs, hashes, oracles,
  cleanup codes and driver-owner lifetime policy. (Prism `707d652`/`71cea03` and
  Runner `geniex_bench` `AbiCompatibility` track `v1-geniex-0.10`/`0.12` and
  `v2-hexagon-2.0-candidate` builders; frozen device packets remain pending.)
- [ ] **NPU-2 — Qualify arithmetic and adapters.** Compare every offloaded result,
  final logits and complete state with the same-artifact CPU oracle for varied
  prompts, shapes and generated history with the selected CPU worker and backend
  policy. Include loaded-zero identity, the configured DaisyRose scale and
  history changes. Qualify PTQ1 and Q8_0 separately.
- [ ] **NPU-3 — Qualify placement, resources and lifetime admission.** Bind actual
  DSP/VTCM/DMA/mapping/cache behavior to tensors; charge host/device resources
  outside Job commit. Reserve whole-request work and qualify the guarded bridge's
  24,000-attempt lifetime or a separately reviewed serving design before admission.
- [ ] **NPU-4 — Qualify persistent serving and failures.** Cover fresh/reused/
  edited prefixes, full context/output reservations, repeated requests,
  cancellation before/after submission, Stop/Retry/reset, queue saturation,
  unsupported shapes, pressure, allocation/mapping failures, loss and stale caches.
  Require complete committed-state rollback and verified teardown; preserve
  uncertain buffers until terminal completion or supervised exit.
- [ ] **NPU-5 — Establish end-to-end benefit.** Select measured bottlenecks and
  compare matched CPU/default settings with repeated complete answers, prefill/
  decode, resources, objective and blinded rubric quality scores, and the
  [responsiveness and thermal controls](docs/validation.md#mechanical-and-agent-decidable-gates).
  Charge startup, transfers, RPC and synchronization; require the
  [promotion benefit](docs/validation.md#promotion-criteria) and eligible
  matched power conditions.
- [ ] **NPU-6 — Qualify the explicit application profile.** Release/pin supported
  Rust helpers and signed kernels; verify broker/launcher placement/readiness,
  authentication/counting/one-slot/cancellation, child-only environment, override
  rejection and isolation beyond one Job. Cover clean install, absent/changed
  drivers/runtime, upgrades, pressure and Bonsai 2.5 PQ2 CPU rollback.
- [ ] **NPU-7 — Independently review and promote the scoped release.** Score all
  correctness, adapter, lifecycle, resource, quality, benefit, packaging/isolation
  and rollback gates against one settled source/release/device tuple. Automate
  exact signed-artifact, loaded-DSP and placement checks, independent oracle
  replay, state/lifetime/teardown checks and eligible benefit scoring. Bind
  independent numerical checks, blinded rubric score records and measured
  responsiveness/thermal verdicts; retain supported subsets and no-go cases.
  Require all applicable verdicts before requesting authorized promotion.
  Requalify after relevant identity changes.
- [ ] **NPU-8 — Qualify later expansion separately.** Add common-evidence
  request-boundary CPU/GPU/NPU selection only after backend/resource/fallback
  acceptance. Qualify HMX, PTQ1, X1 and Adreno independently of an explicit X2
  partial-HVX profile. (Prism `4b5afc5` and Runner `StartupProjection` added
  optional `htp_abi_version`/`cooperative_matrix` reporting; independent
  qualification remains open.)

Run sustained qualification under NPU-5 or the applicable Adreno gate only when
setup, every arm, power observations, cleanup and retention fit the original
allowance. Keep conditional Hexagon NPU, Adreno GPU, async storage lifetime and
DCVS/power-scaling gates (`#39`–`#44`) deferred until predeclared workload evidence
supports reopening them under the applicable promotion gate.

## August to November 2026 upstream screening follow-up

Track remaining qualification, conditional candidates and housekeeping from the
51-item screening (`PrismML-Eng/llama.cpp@6447906bf96c1a023980d3453fb59daa6af3bb23`,
`ggml-org/llama.cpp@a956a852c9c8bc1fb07206364838ddef299178c0` and
`vllm-project/vllm@5e51c0ca1041168de7aa9e096982aebaeebabd38`) in the
[screening ledger](docs/research-register.md#august-to-november-2026-screening-ledger).

Hosted acceptance belongs to C1 for Runner and R2 for Prism. The
[focused checks](docs/validation.md#focused-local-checks) enumerate the Runner
controls for `#8`, `#14` and `#45`–`#51`. Each owning section retains its
independent actual-model and X1/X2 gates within the predeclared power-logged
allowance in [the owner-device rules](AGENTS.md#owner-device-execution-budgets).

### Conditional screening items deferred pending bottleneck or prerequisite evidence

Use existing native planners and evaluators to check each item's trigger before
scheduling work. Record the measured bottleneck or prerequisite artifact, X1/X2
capability, bounded work and applicable controls. Keep the item deferred when a
required input is missing. Check new trust/license obligations against the
admitted policy and require a verified numerical/quality gate for approximation
changes before adoption. Escalate actual trust or license exceptions.

#### Memory, loading and approximate cache

- [ ] **Single-pass verified-handle inheritance, parallel chunked `SHA256` and
  cached Hexagon arenas.** Qualify the shipped Runner/Prism implementation of
  end-to-end section inheritance (`--verified-sections` /
  `OwnedProcess::start_sandboxed_broker_pipe_with_sections` /
  `PipeBackend::connect_stdio_with_sections`), `bonsai-windows-credentials`
  parallel mapped-chunk digest helpers, `bonsai-artifacts` chunked verification,
  and `"SB2HQ2C1"` `NativeQ2ArenaCache`; post-lock Runner commit `4d24ecff`
  wired optional schema-compatible parallel chunked SHA-256 verification and
  `bonsai-tools chunk-manifest` without changing locked model digests. Before a
  new approved workload, verify the exact PQ2, PTQ1 and projector input paths,
  the existing output parent and the supervisor working directory. The prior
  0.3.15 trial produced no manifests and left the cause of path error 3 unknown.
  Qualify the focused input/output path regression in the owning compiled lane.
  Bind each generated manifest to its existing whole-file identity before
  enabling the parallel path in the Bonsai 2.5 lock. Hosted CI,
  full-byte launch hashing verification across all cold/warm paths, and X1
  Oryon device qualification remain open under
  [mapping and startup](docs/swift-memory.md#mapping-and-startup).
- [ ] **#18 — Owned tensor-range mapping, Job-commit credit and host/NPU
  deduplication.** Whole-file read-only `MapViewOfFile` (`>= 4 MiB` `MappedSlice`
  tensor views and `Qwen35::release_executor_resident_host_weights` /
  `TensorBytes::release_mapped` in `prism-inference` `main`, with `bd0b247`
  adding inward page-aligned `VirtualUnlock` working-set retirement via
  `MappedSlice::retire_working_set`) plus `bonsai-cpu-policy`
  `BonsaiWeightPacking`, `evictable_mapped_weight_bytes`,
  `HEXAGON_RESIDENT_PQ2_HOST_DEDUP_BYTES` (`2,888,663,040`),
  `private_job_commit_with_mapped_credit`, opt-in `BonsaiExecutionShape` /
  `bonsai-chat` `window/context_capacity.rs` live footprint diagnostics and
  default `--admission-policy calibrated-cow` admission are wired;
  selective tensor-range mapping, M1–M3 Job-commit verification, physical-RAM
  watchdog checks and explicit NPU-fault recovery qualification remain open.

#### CPU kernel tuning

- [ ] **#23 — Weight-stationary multirow decode.** Evaluate reusing quantized
  activation blocks across multiple output rows on X1/X2, measuring register
  pressure and L1/L2 cache behavior while preserving per-block reduction order.
  Include the post-0.1.53 Prism CPU decode changes in the next matched-power
  standalone Bonsai 2.5 PQ2 comparison. Use the same worker count, cache
  format, model, prompt and output length in both arms. Record warm tokens/s
  and complete-reply latency. The historical seven-token X2 run used 12
  workers; the desktop default uses eight.
  Implemented in source (physical X1/X2 throughput, parity and power qualification
  open): Prism `16`-row `PQ2`/`Q8_0`/`PTQ1` SIMD tiles, X1 `3`-head/`2`-head
  grouped attention, `[token][head]` F16-packed `4`-head decode, and `0.1.34`
  (incorporating `0.1.31`/`0.1.32`) bit-exact `G in {2, 3, 6}` grouped GQA packed-KV
  attention + zero-alloc spin-then-park `NativeRowPool`,
  `bonsai-speech-tts` `4`-row `Q8_0`/`Q4_K`/`Q6_K` SIMD tiles in
  `src/speech-tts/src/engine/packed.rs`, `bonsai-speech-asr` bit-exact non-FMA
  `1x4`/`4x8` `F32`/`Q8_0` SIMD tiles, 4-frame `mixed_fft_4` frontend, batched
  encoder/causal prefill and `row_workers` in `src/speech-asr/src/`, X1 `(8, 12)`
  TTS / `(8, 10)` ASR thread budgets / `SpeculationPolicy` /
  `"runner-x1-cpu-evaluation-plan"` (`d8-p12`) in `cpu-policy` / `bonsai-tools`,
  Prism server `--cpu-family x1|x2`, `--spec-type none|suffix`, and
  `--draft-max 1..=8`, Runner `1|4|8|12` row-worker admission with Snapdragon X1/X2
  `8`-worker live host default and end-to-end `--cpu-prefill-tokens 8|16|32`, Prism per-group CPU sibling dispatch under partial
  executors, Prism tiled (`ProjectionTile`) / head-major 4-query parallel
  `SwiftVisionEncoder` (with parallel `LayerNorm` & bicubic resize), and
  `bonsai-chat` scanline RGBA box downscaling / chunked BGRX normalization, plus
  Prism `158e6b7`/`d5369f3` (`bonsai-neon-dot` KleidiAI `vqtbl1q_s8` 2-bit
  sign-table LUT, `Q1_0`/`Q2_0`/odd-128 `PQ2` `SDOT`/`I8MM` `SMMLA` kernels,
  stationary multi-head `rms_norm_rope_round_f16_256_heads_*`, and
  `64`-token COW page `kv_request_reserve_tokens` shared with Runner
  `bonsai-cpu-policy`).
- [ ] **#24 — Token-count projection crossover tuning.** Benchmark separate 1-token
  decode, short verification block (`2`–`9`) and larger prefill tile crossovers with
  odd-tail retention, keeping any rounding change behind an explicit profile gate.
  (Source kernels for full-K spill-free `PQ2` `2..=7`/tails, `PTQ1` decode/tile,
  and `Q8_0` 8-row tiles landed locally in Prism `14ff98e`, `ce0a00c`, `43809de`,
  full-K spill-free `Q8_0` `16/8/4/1`-row `SDOT` decode kernels + long-context
  `attend_tile` grouped KV reuse landed in `c4b94e4` and `da699ed`, and
  `prfm pldl1keep` decode L1 prefetch + full-K `PTQ1_0`/`Q8_0` `dot_scaled_8x8_chunks`
  `8..=32` token prefill kernels + 4-way register-blocked `MultiRankAdapter` NEON
  kernels (`0 ULP`) landed in `ec4bcfa`, and `dot_pair`/`gdn_wy_update_eight_rows`
  NEON register-spill elimination plus 4-row fused-pass state-only GDN prefill
  (`0 ULP` bit-exact) landed in Prism `4c745eb` and `3d4ef57`, followed by
  Wave 5 Prism commits `ce41d2f`/`7b31409`/`bc408d0`/`9dca673`/`11a4db4`
  (PQ2/PTQ1 8x8 prefill & 16-row PTQ1 sibling decode, caller-participating
  `NativeRowPool`, zero-spill 6-head GQA + 2-key decode + 2D prefill, and
  batched `2x4` GDN state dots + fused state-only carry flush, all `0 ULP`),
  and Prism `158e6b7`/`d5369f3`/`4b5afc5` (`I8MM` `SMMLA` & Adreno small-N MCR
  GEMV / `8`-token Flash GQA-6 verify crossovers);
  device crossover benchmarking remains open.)

#### Adreno Vulkan, Hexagon NPU and power policy

- [ ] **#39 — Native packed Vulkan (`PQ2`/`PTQ1` / integer-dot) kernels.** Source
  implementation and live X2-90 parity/AC micro-timings landed locally in
  `..\prism-inference\tools\adreno-vulkan` (`bonsai-adreno-vulkan`, SPIR-V 1.6 + Vulkan
  1.3 core `OpSDot` and portable fallback; `0 ULP` on `PQ2 x Q8_K fused=false`,
  `PQ2 x Q8_0`, `PTQ1 x Q8_0`, `PTQ1 x Q8_K`, `Qwen35` decode/checkpoint/rollback, and
  `CompositeProjectionExecutor`; documented `<= 1 ULP` Adreno `mad.f32` behavior for
  `fused=true` `GLSL_FMA`; `prism-inference` `main` commits `2e0ba2e`, `5e13f2c`,
  and `1f6b4c9` added fused `ADD + RMS_NORM + Hadamard(1024) + Quant(Q8K_4plane|Q8_0)`
  decode kernels (`tokens <= 4`), `validate_state_and_scratch_isolation`, and fused
  `PQ2_0`/`PTQ1_0` `ffn_gate + ffn_up + SwiGLU` decode/`4tok` kernels (`tokens <= 4`),
  passing offline unit/SPIR-V checks while live hardware parity tests including
  `live_fused_ffn_gate_up_swiglu_decode_and_4tok_parity` remain ignored
  locally, and `4b5afc5` added `VK_KHR_cooperative_matrix` / Vulkan Memory
  Model capability probing, `DeviceLutBuffer`, `sdot_tmp_vars` X2 erratum copy,
  `pack_b_f16_coopmat`, `pq2_q8k_gemm_coopmat_f16`, `pq2_q8k_verify_mcr_gemv`,
  `soft_max_short_f32`, `sum_rows_short_f32`, and
  `gdn_scan_batched_4row_d128_vec4_replay_f32_with_subgroup` with Runner
  `StartupProjection::cooperative_matrix`); Runner `graphics-probe-worker` and
  extended Vulkan capability queries verified on X2E94100. Hosted CI, physical
  X1-85, pinned lock promotion, and production multi-thread NEON
  complete-request comparisons remain open under [Adreno](docs/adreno.md).
- [ ] **#40 — Resource-pressure fused versus decomposed GPU attention.** Resource-planned
  fused (`total_seq <= 512`) and 3-stage decomposed/pipelined SPIR-V 1.6 kernels with
  QGLC-safe binary16 probability rounding and explicit pipeline barriers implemented and
  verified live on X2-90 in `..\prism-inference\tools\adreno-vulkan`, plus
  `4b5afc5` multi-token Flash GQA-6 verify (`ATTN_FLASH_GQA6_MAX_VERIFY_TOKENS = 8`
  split-K + combine); hosted CI, X1-85, complete serving latency vs CPU, and
  sustained TDR/pressure gates remain open.
- [ ] **#41 — Hexagon `PQ2`/`PTQ1` tile packing, VTCM sizing and IOVA placement.**
  Tailor host repacking and mapping placement to actual queried VTCM capacity and
  active Bonsai 2.5 `PQ2`/`PTQ1` layouts under [Hexagon](docs/hexagon.md). (Source
  support for lossless `PTQ1_0` transcoding and `#41` VTCM-aware dynamic
  multi-arena placement landed locally in Prism `bonsai-hexagon-runtime` commits
  `a2551de` and `359f88a`, `prism-inference-server` wired `#41` dynamic
  VTCM placement + opt-in `--hexagon-arena-cache <dir>` in `74d8884`, Prism
  commits `c362ae0`, `7532363`, and `89ce18b` admitted `PTQ1_0` on `supports_f32`
  executors and wired `#18` `release_executor_resident_host_weights` through
  `Runtime<Qwen35>`, `SwiftSession`, `NativeQ2Executor` /
  `OwnedCompositeProjectionExecutor` resident handle rebinding
  (`release_host_weight_binding` / `has_released_host_weight`), and
  `prism-inference-server` (when `cpu_prefill` is `None`), and Runner commit
  `eebb25ba` wired release-gated opt-in `--hexagon-arena-cache <dir>` forwarding in `bonsai-broker`,
  while Prism commits `b135ffd` and `0a7eade` added word-packed `PTQ1_0` LUT
  cold transcoding, streamlined `PQ2` packing, and `4 MiB` buffered fail-closed
  SHA-256 `SB2HQ2C1` arena cache I/O, and Prism `707d652`/`71cea03` + Runner
  ported `HtpLibraryDiscovery`, checked DSP domain URIs, `MmapRetryPolicy`,
  `MappedArenaStack`/`MappedArenaExtent` (`4096`/`128` guards), `HtpAbiVersion`,
  `RUDIN_SHAPIRO_32_SIGNS`, `pack_q{1,2}_0_vrmpy_tile`, `WarmupUbatchFallback`,
  and `--hexagon-poll-ms <0..=500>` (Runner `>= 0.1.49` CLI gate,
  `StartupProjection::htp_abi_version`, and `geniex_bench` `AbiCompatibility`);
  physical NPU device qualification remains open.)
  Screen lossless ARM64 NEON bit transposition on the current cold PQ2 packer
  against its scalar bytes and existing parallel/cache paths. Include scale
  bits, padding, partial tiles, shape fallback and readiness on a cold miss.
  Prism `5788c88` implements the transpose and passes basis and packing parity
  controls. Cold readiness comparisons remain open.
  See [PrismML HTP repacking][prism-llama-htp-repack].
- [ ] **#42 — Pipelined DMA, HVX preparation and HMX chunkwise GDN.** Screen
  [arithmetic-preserving DMA overlap](tools/hexagon/packed-projection.md#dma-overlap-preparation)
  first after signed X1/X2 placement under NPU-3 through NPU-5 and `#43`. Gate HMX FP16
  GDN intermediates under a separate numerical profile with a small-token
  CPU/HVX fallback. Require a `T15` Crouzeix
  [numerical-range error certificate](docs/open-math-conjectures.md#gated-deltanet-non-normal-stability-and-recurrent-state-capacity)
  for any truncated-Neumann chunkwise approximation. Verify its conservative
  bound reproducibly against the declared tolerance before admitting the
  approximation. (Source ABI parameter builders `HtpHmxW8A8Params` and
  `HtpGdnKernelParams` landed in Prism
  `707d652`; physical qualification remains open.)
  For v81 X2, compare double-buffered packed DMA prefetch, HVX unpack, HMX
  compute and store, including fill/drain, tail tiles and scratch reservation.
  Retain original PQ2/PTQ1 arithmetic and admit any FP16 HMX path under its
  separate numerical profile. See [PrismML's X2 HMX pipeline][prism-llama-htp-hmx].
- [ ] **#43 — Device-side explicit async storage fences.** Extend implicit-storage
  dependency tracking and terminal-completion transfer batching to Adreno/Hexagon
  async arenas. (Source `MappedArenaStack`/`MappedArenaExtent` lifetime guards
  and `CompletionPollPolicy` landed in Prism `707d652`/`71cea03`; async arena
  qualification remains open.) Prism `3405b34` binds recorded Adreno copies to
  checked byte ranges and `b547105` gates mapped access and release on queue
  completion with separate graph staging banks. Prism `94faad7` checks aligned
  F32 DMA32 strides before encoding. Extend range batching to admitted signed
  asynchronous transfers and qualify large offsets, aliasing, partial
  submission, timeout and cancellation with device-specific lifetime accounting.
- [ ] **#44 — Sustained versus burst accelerator DCVS/HMX power policy.** Compare
  sustained versus burst clock/power modes on X1/X2 using complete-answer latency,
  eligible energy observations, charge delta (not an energy estimate), and
  measured thermal/fan/throttling and responsiveness limits rather than peak
  microbenchmark clocks or subjective comfort. Retain unavailable sensors and
  resulting unqualified claims explicitly.
  (Source `--hexagon-poll-ms <0..=500>` hybrid FastRPC completion polling hook
  landed in Prism `71cea03` and Runner `bonsai-broker`/`bonsai-tools` (`>= 0.1.49`
  gate); matched-power X1/X2 qualification remains open.)

## Survey ideas outside the current laptop backlog

- [ ] **F1 — Conditional research.** After a verifier passes its target-distribution
  and complete-request benefit gates and a compatible published auxiliary
  exists, screen trained parallel/phrase proposals — including
  Apache-2.0 [`DSpine`](docs/research-register.md#speculative-decoding-kv-free-context-and-confirmed-low-roi-controls)
  (`arXiv:2609.36173`, conditional on a compact Bonsai-compatible draft),
  compact extracted native `Qwen3.8` `draft-mtp` heads,
  [Test-Time Speculation](docs/research-register.md#speculative-decoding-kv-free-context-and-confirmed-low-roi-controls)
  (`arXiv:2605.09329`), and [Architectural Sampling](docs/research-register.md#decoding-samplers-and-test-time-scaling)
  (`arXiv:2610.01687`) — with admitted native resources and full stochastic target
  verification. After a fixed chain passes its predeclared acceptance and
  net-work/complete-request benefit limits, consider scheduling, rejected-suffix
  conditioning or overlap only with required target features and independent hardware
  capacity under the [research scope](docs/research-register.md#research-catalog).
- [ ] Consider [learned corpus retrieval and clustered vector indexing](docs/research-register.md#conditional-learned-corpus-retrieval)
  (including KeyNet/SupportNet routing and native Rust SuperEMeans-style
  dimension-pruned EMA centroid clustering for IVF/partitioned indexes) only
  after a frozen retrieval evaluation establishes a relevance gap for the
  existing non-embedding path and vector search or index construction is a
  measured bottleneck; qualify passage relevance against independently anchored
  task judgments, cluster balance and scanned-vector query latency (including
  dead-cluster revival tuning),
  complete-task cost, resource bounds and exact-scan fallback on X1/X2.
- [ ] After portable-update acceptance, design a separate signed-metadata trust
  extension using the [tough/TUF reference](docs/research-register.md#reliability-and-distribution-references).
  Specify publisher key custody/rotation, trust bootstrap, expiry/clock and offline
  behavior, rollback/freeze rejection and recovery before changing release
  publication or the installed updater. Current checksums remain within GitHub's
  trust boundary; this research does not establish signing or authenticity.

## Future Qwen MoE migration

The [first native text run](docs/bonsai-3-launch.md) sequences model-free checks,
release intake, CPU text parity and application acceptance.

- [ ] Before Bonsai 3 ships, collect native Windows ARM64 focused results for
  the implemented [Qwen 4 reference paths](docs/model-selection.md#published-qwen-4-reference).
  Run the Prism `qwen4_` cases in the `graph` and `tokenizer` targets. Verify
  exact prompt IDs, n-gram geometry and row IDs, synthetic CPU prefill, one-token
  decode and checkpoint replay. Collect the remaining Runner split GGUF rejection
  verdicts in the `bonsai-tools` library.
- [ ] When Bonsai 3 ships, authenticate one text representation and reconcile
  the verified tensor inventory, tokenizer and template with the release graph.
  Establish verified loading across its actual files and packed types. Resolve
  unsupported required components before admitting the candidate.
- [ ] Establish opt-in native Rust CPU text support with a short fixed context
  and speculation disabled. Verify the release's exact chat token IDs, prefill,
  forced decode and checkpoint replay. Evaluate the bounded causal attention
  path against the release's masks and logits before reuse. If selected, qualify
  longer contexts, MTP, projectors and adapters under their own evidence gates.
- [ ] Evaluate expert capacity/tiering only when resident expert demands exceed
  the measured/calculated admission budget or expert traffic is a measured
  bottleneck; complete release intake
  under the [conditional MoE design](docs/model-selection.md#conditional-future-bonsai-moe-design)
  (using `OpenAI 110` weighted `k`-server competitive bounds in
  [open math conjectures](docs/open-math-conjectures.md#kv-compression-dimension-reduction-online-paging-and-space-time)
  only as a conditional reference for large-`k` tiered expert/KV eviction while
  preserving deterministic policy controls). On X1 and X2, qualify state and
  resource bounds, fixed held-out objective and independent blinded rubric
  quality scores, useful-answer latency, Stop/Retry, cleanup and native
  application behavior against Bonsai 2.5 with explicit rollback. Follow the
  [launch qualification contract](docs/model-selection.md#bonsai-3-launch-qualification).

## Deferred Prism migration

- [ ] Reopen broader Prism work for an identified active Runner dependency or
  an unmet requirement of a selected milestone recorded in this backlog;
  close reference provenance/backend, geometry/performance and Windows-source
  inventories under [conformance](docs/prism-upstream-tests.md). Follow the
  independent source contracts for each selected numerical/codec, callback,
  backward graph, importance encoder, owned `qb-*`, chat/parser/template/tokenizer,
  capability/server, acquisition/CLI/model/session/architecture/state/concurrency,
  DSpark, LoRA, grammar or public ABI migration.

## Deferred dependency experiments

- [ ] After sequential-decoder and ASR acceptance, compare optional Earshot
  speech-boundary ranking against the existing RMS chooser under the
  [sample-conservation contract](docs/streaming-resources.md#candidate-asr-boundary-selection). Preserve every PCM
  sample, the 30-second recognizer limit and current decoding path; charge detector
  state/work, transcript boundary accuracy, cancellation and complete import cost
  within one predeclared workload before any adoption.
- [ ] Re-evaluate [Wild linker](https://github.com/wild-linker/wild) only after
  an upstream release provides full Windows support, including native
  `aarch64-pc-windows-msvc` linking. Verify MSVC/PE-COFF, static CRT and debug-symbol
  compatibility, then compare final-link and end-to-end build times against the
  current bundled LLD path under [source, power and budget controls](docs/validation.md).
  Require correctness, packaging acceptance and measured build-time benefit before adoption.
- [ ] Evaluate a published MXC ProcessContainer feature that exposes PSEC
  environment and schema support without unrelated SDK backends. Bind the exact
  release, compare Windows ARM64 dependency and build footprints, and verify
  existing sandbox and Job enforcement on X1 and X2 before changing the pin.

## Optional agents

- [ ] After creative-chat qualification, evaluate OpenCode, then Aider, through
  a bounded authenticated inference bridge.
- [ ] Qualify MXC ProcessContainer isolation for agents/plugins/hooks/descendants
  with `allowDaclMutation:false`, file/reparse/handle/subprocess/network bypass
  checks and no unsandboxed fallback. Qualify a separate-kernel VM tier separately.

[prism-llama-mtp]: https://github.com/PrismML-Eng/llama.cpp/blob/41c86f7d6d0ab27c5d0529958d7ee7aa3091309f/common/speculative.cpp#L2290-L2466
[prism-llama-mtp-graph]: https://github.com/PrismML-Eng/llama.cpp/blob/41c86f7d6d0ab27c5d0529958d7ee7aa3091309f/src/models/qwen35.cpp#L760-L926
[prism-llama-vk-queue]: https://github.com/PrismML-Eng/llama.cpp/blob/ba8becbe83fc7026ead9775f9f9696b576f64417/ggml/src/ggml-vulkan/ggml-vulkan.cpp#L14587-L14634
[prism-llama-vk-ranges]: https://github.com/PrismML-Eng/llama.cpp/blob/41c86f7d6d0ab27c5d0529958d7ee7aa3091309f/ggml/src/ggml-vulkan/ggml-vulkan.cpp#L11442-L11521
[prism-llama-vk-ptq1]: https://github.com/PrismML-Eng/llama.cpp/pull/188
[prism-llama-vk-f32]: https://github.com/PrismML-Eng/llama.cpp/pull/252
[prism-llama-vk-dot]: https://github.com/PrismML-Eng/llama.cpp/pull/498
[prism-llama-gdn-gates]: https://github.com/PrismML-Eng/llama.cpp/pull/165
[prism-llama-gdn-index]: https://github.com/PrismML-Eng/llama.cpp/pull/298
[prism-llama-gdn-storage]: https://github.com/PrismML-Eng/llama.cpp/pull/299
[prism-llama-htp-params]: https://github.com/PrismML-Eng/llama.cpp/blob/ba8becbe83fc7026ead9775f9f9696b576f64417/ggml/src/ggml-hexagon/htp-kparams.cpp#L774-L832
[prism-llama-htp-cache]: https://github.com/PrismML-Eng/llama.cpp/blob/ba8becbe83fc7026ead9775f9f9696b576f64417/ggml/src/ggml-hexagon/ggml-hexagon.cpp#L2538-L2575
[prism-llama-htp-fusion]: https://github.com/PrismML-Eng/llama.cpp/blob/ba8becbe83fc7026ead9775f9f9696b576f64417/ggml/src/ggml-hexagon/htp-fusion.cpp#L212-L300
[prism-llama-htp-kv]: https://github.com/PrismML-Eng/llama.cpp/blob/ba8becbe83fc7026ead9775f9f9696b576f64417/ggml/src/ggml-hexagon/htp-fusion.cpp#L344-L379
[prism-llama-htp-attn]: https://github.com/PrismML-Eng/llama.cpp/blob/ba8becbe83fc7026ead9775f9f9696b576f64417/ggml/src/ggml-hexagon/htp/flash-attn-ops.c#L428-L531
[prism-llama-htp-repack]: https://github.com/PrismML-Eng/llama.cpp/blob/ba8becbe83fc7026ead9775f9f9696b576f64417/ggml/src/ggml-hexagon/htp-repack.cpp#L175-L204
[prism-llama-htp-hmx]: https://github.com/PrismML-Eng/llama.cpp/blob/ba8becbe83fc7026ead9775f9f9696b576f64417/ggml/src/ggml-hexagon/htp/matmul-ops.c#L2741-L2845
[llama-htp-topk]: https://github.com/ggml-org/llama.cpp/pull/31279
[llama-adreno-rows]: https://github.com/ggml-org/llama.cpp/pull/31577
[llama-adreno-attn]: https://github.com/ggml-org/llama.cpp/pull/30829
[llama-adreno-bytes]: https://github.com/ggml-org/llama.cpp/pull/30821
[prism-llama-snapshot]: https://github.com/PrismML-Eng/llama.cpp/tree/ba8becbe83fc7026ead9775f9f9696b576f64417/ggml/src
