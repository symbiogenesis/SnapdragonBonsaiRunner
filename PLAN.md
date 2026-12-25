# Snapdragon Bonsai Runner plan

Track open decisions here. The [technical docs](docs/README.md) own the test
cases, commands and thresholds. When an item closes, remove it and record the
outcome in the [completion log](docs/completion-log.md).

Target native Windows ARM64 on Snapdragon X Elite (X1) and Snapdragon X2 Elite
Extreme (X2), including scalar and feature-disabled fallbacks. Use
[Ternary Bonsai 2.5 27B](docs/model-selection.md#default-native-model-representations)
for current serving and performance work.

## Daily-use decision order

1. **Identify the candidate.** Record the reviewed Runner source, compiler,
   [Prism lock](config/prism-inference.lock.json) and model hashes in the
   [acceptance handoff](docs/daily-use-review.md#source-and-acceptance-handoff).
   Collect [C1 and L1](#source-and-ci) for the published source and
   [R2](#runtime-and-correctness) for Prism. Track the released package
   under [R1](#release-and-distribution).
2. **Verify the basic chat loop.** After C1, run [A1](#actual-model-acceptance)
   with standalone PQ2 on CPU. Verify Stop, Reload and Retry in the released
   app. Exercise B25-1 recovery independently.
3. **Check the defaults on both families.** Run [D1](#setup-and-updates) on
   clean installs and upgrades. Confirm which model and adapter actually load.
   Keep the four-worker baseline, [original DaisyRose](#daisyrose-adapter-composition)
   (DR-G2, DR-C1, DR-C2), [local edit](#secondary-adapter-compression-refitting-and-qualification)
   (W6) and [explicit PTQ1](#memory-and-profiles) (P2–P5) distinct.
4. **Measure before tuning.** Resolve [isolation](#isolation-transport-and-recovery),
   [correctness](#runtime-and-correctness) and [quality](#quality-and-speech)
   for the selected profile. Use complete requests to identify bottlenecks
   before tuning [CPU](#cpu-kernels), [Adreno](#adreno-vulkan) or
   [Hexagon](#hexagon-npu). Revisit [conditional work](#conditional-upstream-screening)
   only when its trigger is met. Keep prior art in the [research catalog](docs/research-register.md#research-catalog).

Follow [delivery and CI ownership](AGENTS.md),
[device budgets and power observations](AGENTS.md#owner-device-execution-budgets),
[evidence retention](docs/validation.md#evidence-retention)
and [promotion criteria](docs/validation.md#promotion-criteria). Keep local,
hosted, packaged and physical-device verdicts separate. Leave unobserved
gates pending.

## Automate qualification and review

- [ ] **Report readiness from independent evidence.** Local `bonsai-ci source-readiness`
  archive receipt inspection (`receipts.rs`), `--receipt-reviews`, and `readinessSummary`
  passed offline controls (10/10). Verify
  [source-readiness](docs/daily-use-review.md#review-hosted-job-coverage)
  against owner-selected C1/L1/R2 runs, including partial pushes, reruns
  and cache hits. Use `--foundation-archives` to verify the Runner Foundation
  archive bytes. Verify other uploaded bytes and independent case, tool and
  artifact receipts using the [native checkers](docs/validation.md#reusing-qualification-controls),
  then R1, device, desktop and quality reviews. Derive expected
  checks, arms, tolerances and allowed skips from reviewed policy. Authenticate
  the exact run, attempt, source, tools, artifacts, profile and device. Reject
  stale, missing, duplicate or conflicting evidence even on cache hits. Produce
  a read-only report of passes, failures, measured no-go outcomes, allowed
  skips and pending work. List missing inputs and owner decisions separately.

## Publication and qualification prerequisites

### Source and CI

- [ ] **C1 — Verify the published Runner revision.** Obtain owner-operated
  Source checks, Foundation and dependency-audit verdicts under the
  [current source contract](tools/ci/README.md#current-source-acceptance-contract).

  - **Hosted coverage and timing.** Compare expected jobs and named cases with
    authenticated results. Include orchestration with no Windows lane,
    parallel CLI/package/reference checks, merged Tools replay cases and both
    ASR jobs. Reject duplicate test executables and ambiguous or missing
    verdicts. Confirm the pinned RustSec binary checks all four locks against
    fresh advisories. Compare audit setup, Windows starts and end-to-end gate
    times on [matched images](tools/ci/README.md#hosted-build-timing).
  - **Builds and caches.** Check Cargo lane and feature routing, the pinned
    nightly, bundled LLD, isolated host/target outputs, static CRT, PE/PDB and
    process cleanup. Exercise cold, exact-hit and mutated inputs across build,
    check and shared planner caches, including multiline overrides and Release
    reuse.
  - **Owning CI lanes.** Require compiler, analyzer and
    [focused regression results](docs/validation.md#focused-local-checks) on the
    final source in each lane. Cover UI bounded reads, atomic settings,
    transcript edits, popup ownership and Unicode console captures. Include
    object-only speech intake and deadlines, ASR discovery, geometry and cache
    identity, TTS projection and sampler limits, shared LoRA validation and
    48 kHz fallback. Check startup diagnostics, PE and release probes, Hexagon
    aliases, locked file publication, Qwen reference selection and the
    feature-gated runtime probe. Use the
    [broker and native chat transport controls](#isolation-transport-and-recovery)
    for HTTP and SSE coverage.
  - **Startup failure controls.** In Foundation, verify the combined Tools and
    UI [broker startup handoff](docs/broker-policy.md). Exercise acknowledgment
    and explicit stop within the original outer Job reserve. Check root exit
    and pre-cleanup status through descendant cancellation, including fractional
    expiry under the shorter inherited deadline. (`source_readiness` 20/20
    including `--prism-foundation-archives` and policy-derived verdicts plus
    all 16/16 pending `daily-use-readiness.md` controls passed locally; hosted
    C1 remains open.)
- [ ] **L1 — Verify the Rust and PowerShell migration.** Reconcile migrated
  fixture inventories, language checks, PE closure, independent SDK, wire,
  source-ledger and Windows ABI verdicts. Check CPU packet/evaluator and P1
  schema-2 scalar-v2 replay, icons, release notices and report admission.
  Verify prebuilt sandbox, acceptance and X2 helper handoffs across cache
  hits, inherited clocks, unknown initial power, failed cleanup and replay.
  [Tooling standards](docs/validation.md#standards)
- [ ] **Activate [candidate admission](tools/ci/README.md#admit-a-candidate-before-updating-main).**
  Verify the isolated App, credentials and workflow on a controlled branch.
  Prove one blocked and one allowed fast-forward, stale base/attempt/audit
  rejection and interrupted reservation recovery. Include Linux feature and
  Rustdoc changes, inbound Markdown links, Hexagon routing, Windows toolchain
  reuse, UI crashes and ASR workers. Read back the required issuer and
  no-bypass ruleset before relying on remote `main` enforcement.

### Release and distribution

- [ ] **Verify [coordinated release recovery](docs/releases.md#runner-publication-gates).**
  Confirm ordinary pushes and failed prerequisites dispatch nothing. One
  eligible operation must dispatch exactly once across `-NoWait` and resumed
  `-Publish`. Test overlapping preparation, changed bases, missing reservation
  names, partial crates.io uploads, draft recovery and ambiguous API replies.
  Keep Runner publication behind successful requested Prism publication.
  Reject changed attempts, ambiguous builds and moved source or tag objects.
  Check partial reuse by artifact ID, paired maintenance fallback and first
  tag creation. Verify completed releases without writes.
- [ ] **R1 — Verify the released Runner and pinned Prism bundle.** Match the
  original operation, registry and GitHub records, tag object, full-lock hash,
  manifest and asset digests to the publishing run and its smoke receipt.
  Reconcile shipped bytes, dependencies and licenses against independent policy
  and primary notices. Resolve unexplained changes before admission. The
  [portable release](docs/releases.md#download-and-open) is unsigned. For signed
  distribution, verify signatures and clean-machine install, upgrade and
  rollback against the approved publisher identity.
  Bind model, state, resource, quality and device results to that package.
- [ ] **Check the [single executable](docs/development-guide.md#build-a-single-executable).**
  Build from source and double-click on clean Windows ARM64 without a separate
  VC runtime or TTS DLL. Check visible launch errors, stored/deflated ZIPs,
  duplicate entries, expansion limits, launcher-prefix and final-path identity.
  Race concurrent extraction and publication, tamper with cached versions and
  cancel during copy or activation. Preserve the prior selection, remove
  unpublished stages and verify retry. Measure X1 cold launch to first frame.

### Setup and updates

- [ ] **D1 — Qualify [portable setup, repair and updates](docs/daily-use-review.md#portable-setup-and-update-review).**
  Exercise fresh and custom folders, automatic provisioning, interruption,
  corrupt files, disk/network/permission failures and independent speech
  retry. Run [startup and update regressions](docs/validation.md#first-run-setup-and-portable-update-regressions)
  through GUI and console paths. Verify mixed-version fallback, duplicate or
  malformed MSI/portable handoffs, receipt write failure and cleanup before
  Retry or replacement. Preserve original bytes, settings and launch options.

  For [release discovery and replacement](docs/releases.md#update-and-remove),
  check startup, 15-minute and manual requests, pagination, prerelease ordering,
  missing timestamps, validators, changed publications and shared cooldowns under
  concurrent responses. Verify background download while typing or generating,
  Later, one restart confirmation and deferred close without reopening. Test
  renamed, tampered, locked and read-only targets, cancelled copies and failed
  restarts. Preserve running bundles during cache pruning. Keep source and
  preview launches silent.
- [ ] **Exercise native HTTPS on real connections.** Verify Schannel trust,
  system proxies, CONNECT, address fallback and credential-free HTTPS
  redirects for setup, updates and CI baseline lookup. Test interrupted,
  ignored and unsolicited ranges, final chunk framing, stalled reads,
  cancellation and worker joins. Enforce the original deadline through
  cache hits, hashing, recovery, verified-handle copying and cleanup.

## Application and daily service

### Actual-model acceptance

- [ ] **A1 — Prove the standalone PQ2 lifecycle.** After C1, verify the
  [same-run Foundation package](docs/validation.md#actual-model-application-acceptance)
  and its mismatch controls. Run `bonsai25-pq2-no-adapter-row4` with both
  optional workloads off. Require authenticated readiness, a framed history
  response, Stop, disconnect recovery and a fresh successful owner. Check
  shutdown acknowledgments, empty Jobs and released listeners after each
  owner. Retain failed cleanup receipts. Block the next owner until teardown
  is confirmed.

  Exercise sustained use under pressure at the full selected context and output
  limits, with long histories, speech and memory recovery. Qualify the optional
  `bounded_history` and `stalled_consumer` cases independently.
- [ ] **Verify Stop and Retry in the released window.** Automate the
  [desktop sequence](docs/daily-use-review.md#source-and-acceptance-handoff)
  from DX12 launch and drafting during setup through send, Stop, explicit
  Reload and Retry response. Run the model-free control too. Cover pending,
  confirmed and unconfirmed teardown, alert dismissal and preserved drafts,
  history and queued prompts. Reload alone must never resend. (Offline
  model-free desktop Stop/Reload/Retry controls passed in `bonsai-chat`
  `window::iteration_ui_tests::` 16/16; released DX12 window and model runs
  remain open.)
- [ ] **B25-1 — Check selection and recovery on X1 and X2.** Exercise explicit
  PQ2/PTQ1, single-cache and memory-based selection, offline restart and
  interrupted setup. Compare requested and authenticated effective weights,
  adapter digest, cache, worker counts and placement on an ordinary launch.
  Cover the [automatic edit and fallback order](docs/model-selection.md#default-native-model-representations)
  separately from the [verified original](docs/validation.md#verified-daisyrose-broker-service).
  After PTQ1, adapter or accelerator failure, verify [explicit PQ2 CPU recovery](docs/development-guide.md#runtime-selection)
  with both adapter opt-outs. Reuse the data directory with the previous
  portable release and its matching runtime and model. Check preserved data
  and clean teardown through both launch paths.

### Startup and recovery

- [ ] **Measure [source launch](docs/development-guide.md#contributor-source-launch).**
  Compare X1 cold and unchanged time to first frame and readiness with staged
  text/speech setup, parallel preparation and runtime/broker overlap. Check
  whole-file SHA-256, short tails and mapped/buffered fallback. On runtime,
  adapter or projector rejection, cancel peer hashing, join workers and
  surface the original failure.

  For `#15`, qualify [verified section inheritance and chunked hashing](docs/swift-memory.md#mapping-and-startup)
  with compiled controls for PQ2, PTQ1, projector, output parent and supervisor
  directory. Bind signed manifests to whole-file digests before enabling chunked
  locks. Verify every byte on cold and warm launches, X1 crypto throughput and X2
  read-ahead versus ordered hashing. Check 16 MiB hints, one pending window,
  4 MiB checkpoints, tails, cancellation and joins.
- [ ] **Verify [long-chat recovery](docs/ui-architecture.md#long-drafts-and-context-guidance).**
  Exercise whole-turn trimming and oversized current turns across count,
  images, Unicode, escaped bytes and exact tokens. Compare incremental context
  estimates with full rescans through append, compaction and eviction. Check
  the composer ring, pending states, Start fresh and broker refusals. Align
  Runner and Prism limits end to end before raising request caps. (Offline
  incremental committed-history token tracking and parity controls passed in
  `bonsai-chat` `context::tests::` 11/11 and `window::context_capacity::tests::`
  22/22; live broker refusals and end-to-end cap checks remain open.)
- [ ] **Recover interrupted generation.** Check Standard, Auto-continue and
  Extra effort through shortened windows, incomplete plans, empty reviews
  and continuation limits. Preserve the prompt, reasoning, active memory
  and completed drafts. Distinguish intake, count and generation failures.
  Verify long prefill, diagnostic deadlines, Stop during admission, stalled
  uploads/delivery, broker exit and incomplete terminal framing without
  automatic replay. Measure the private critique prompt before tuning prefill
  and exclude its text from evidence.
- [ ] **Restore encrypted workspaces.** Reopen supported snapshots, backups and
  checkpoints after large multimodal turns, interrupted writes, tampering and
  save-limit failures. Preserve unreadable bytes, queued snapshots, window and
  voice settings and opt-out choices across restart and monitor/DPI changes.
  Require explicit action for resend, recording and playback. Measure X1
  streaming and background save frame latency.

### Desktop and conversations

- [ ] **Drive the [native app](docs/development-guide.md#native-chat-app).**
  Extend the [desktop controls](docs/validation.md#candidate-reference-guided-controls)
  to packaged entry points. Check UI Automation roles, keyboard focus, IME
  commit/cancel, bidi selection, clipboard and actual Narrator announcements.
  At normal and minimum sizes across DPI and themes, verify reachable actions,
  clipping, reflow, high contrast, 4.5:1 text contrast and input-to-present
  bounds. Use U5 for residual pixel and audio judgments. Keep preview separate.

  Check Settings navigation, locks, adapter disclosure, focus return,
  sidebar/drawer widths and persistence of reading and appearance settings.
  Exercise concurrent setup, speech, model and update errors, Copy error (`#49`),
  details and Retry. Verify first-frame Escape ownership and suppression of
  background shortcuts while dialogs are open.

  On X1, check [long-draft editing](docs/ui-architecture.md#candidate-native-improvements)
  through changed spans, empty and Unicode replacements, source insertion,
  IME, cursor restoration and bounded undo/redo. Verify oversized paste rolls
  back atomically without undoing earlier successful edits in the same frame.
  Measure keystroke-to-frame latency.

  Qualify branch comparison independently in CI and on desktop. Cancel inside
  long Unicode spans, reject acceptance after composer or history-prefix edits,
  retain valid prefixes on append and require explicit replacement.
- [ ] **Verify [transcript and Find](docs/streaming-resources.md#native-chat-and-transcript).**
  Check anchors, Unicode selection, saturated results, queued navigation and
  sidebar synchronization through streaming, replacement, reflow and eviction.
  Compare cached heights and coordinates with fresh layout for oversized
  messages, images and changed Markdown tails. Cover plain-source recovery,
  cross-append matches, split CRLF, blank lines and `#50` dispatch delays.
  Measure X1 frame work.
- [ ] **Check rendered replies against fixed documents.** Offline fixed-document
  Markdown, LaTeX, static SVG rasterization, `<script>`/external-URL rejection,
  and malformed/streamed source-preservation controls passed in `bonsai-markdown`
  (2/2), and offline live-harness fixed-document controls (Light/Dark themes,
  14/16/24 pt reading sizes, equation meshes, Thinking toggle, Copy, Find, and
  Lightbox) passed in `bonsai-chat` (`window::image_ui_tests::` 7/7,
  `window::lightbox::tests::` 3/3). Still verify live X1 window responsiveness,
  equation wrapping under resize and PNG/SVG export in the packaged app. Keep
  external references inert and rejected content readable.
- [ ] **Qualify the [offline Markdown worker](docs/sandboxing.md).** Verify
  the prepared broker image, private entry, six-key environment, process and
  memory limits, denied capabilities and bounded IPC. Cover stale frames,
  backpressure, timeout, child exit and close. Keep plain source available
  without parsing in the UI. In staged and direct launches, warm the parser
  before model, credential and network setup. Check recovered and offscreen
  replies, first formatted viewport in under one second, idle repaint,
  terminal failure without retry and deferred formatting on older launchers.

### Speech input and vision

- [ ] **Exercise the [microphone](docs/ui-architecture.md#speech-input-and-output).**
  Start model preparation only after permission and recording. Record beyond
  25 seconds with pauses, autodetection and explicit Finish. Check invalid
  clips, revocation, Stop, switching, read-aloud exclusion, close and late
  results. Require an editable draft and explicit Send. Verify the 30-second
  successful-input lease, state reset, listener release and cold/repeat cost.
- [ ] **Qualify [audio import](docs/streaming-resources.md#candidate-asr-boundary-selection).**
  Check picker/paste, Windows decoders, rate/channel conversion, long files
  and changing memory. Verify sequential Media Foundation decode, one-segment
  lookahead, pause cuts, exact PCM and EOF coverage, cancellation and flush.
  Inspect and correct the full transcript without deferred Send. Measure
  boundary-word accuracy and total import latency.
- [ ] **Recheck speech portability.** Move data across X1/X2 and Windows or CPU
  feature changes. Verify independent DOTPROD/I8MM detection, unknown-feature
  fallback, cache separation and transcript parity against ARMv8-A. Compare
  microphone and file latency under matched power. Apply S1–S3 to the selected
  service, quality and resource claims.
- [ ] **Verify the [Bonsai projector](config/bonsai-2-5-27b.lock.json).**
  Cover provisioning, offline reuse, the 768 MiB reserve and suffix coexistence
  on PQ2/PTQ1. Check text-only and older-pin suppression, advertised modalities,
  draft staging, encrypted attachments and keyframes. Verify saved Settings
  selection, explicit launch overrides and Reload without resending.
- [ ] **Qualify the [ZwZ2 projector](config/zwz2-mmproj.lock.json) before enabling it.**
  The [Prism 0.1.57 X2 Bonsai baseline](docs/daisyrose-composition.md#compare-discovery-on-the-pinned-release)
  passed replay. Four of seven gates passed. Obtain matched Bonsai and
  ZwZ2 throughput and peak memory on X1 and X2 and replay with
  `CompareDiscovery`. The projected X2 pair exceeds the laptop limit.
  Do not split the comparison across clocks. Require blinded X2 U5
  held-out wins with and without DaisyRose. Keep the default off until
  all seven gates pass and `defaultMayFlip` is true.

### Isolation, transport and recovery

- [ ] Verify both packaged [import workers](src/chat-ui/src/isolated_worker.rs)
  start in offline AppContainers with Win32k denied. Test Media Foundation
  audio, sequential video keyframes and WIC images separately. Check portable
  and installed [input capabilities](docs/sandboxing.md#input-capabilities),
  picker limits, microphone consent and revocation, denial of unrelated files,
  devices and networking, malformed or flooded pipes, Stop, deadlines and Job
  teardown or quarantine. Forbid in-process fallback.
- [ ] Run `authority-v1` and `inference-authority-v1` as separate
  [sandbox workloads](.github/workflows/sandbox-qualification.yml) on their
  original budgets. Match grants and teardown receipts to
  [worker policy](docs/sandboxing.md#worker-authority). Confirm X1 MXC model
  loading, identity, atomic Job limits and broker-only access. Close any
  same-user bypass or unexplained grant before accepting isolation.
- [ ] Run [`log-capture-v1`](docs/daily-use-review.md#separate-sandbox-log-capture-handoff)
  for stdout and stderr floods, normal-exit tail drain and file release.
  Verify the 16 MiB per-stream cap in the packaged workload. Keep the
  separate compiled read/write error and panic cases in Foundation.
- [ ] Independently bound scratch and PSEC temp storage to 64 MiB and 1,024
  entries combined across real contained workloads. Private storage enforcement
  is wired across all offline UI workers (`markdown_service`, `audio_import`,
  `attachment_import`) alongside broker/speech, and model-free `WorkerScratch`
  budget controls passed (`bonsai-windows-process` and `bonsai-chat`); qualify
  exhaustion and owner-loss cleanup under real AppContainer execution, including
  credentials and diagnostics.
- [ ] Verify real contained host file and ancestor guards outlive contained
  readers on physical workloads. Model-free `PathLock` controls passed in
  `bonsai-chat` for nested rename/deletion/reparse rejection while allowing
  sibling publication.
- [ ] Verify [broker admission](docs/broker-policy.md) and HTTP streaming
  through native chat. Check authentication, numeric loopback, Host, Origin,
  routes, rejected overrides and authorization before body reads. Cover request
  intake, independent byte/time caps, surplus input, cancellation and borrowed
  TCP halves on disconnect/reset. Under queue pressure and stalled consumers,
  verify complete 429 replies, bounded drains and explicit resend. Cover `#8`
  queue abandonment, scheduling and 50 ms UI connect slices in CI. Exercise
  disconnect and Stop during long prefill without imposing a generation deadline.

  Verify SSE prefix forwarding on partial writes, coalescing and terminal
  framing. Compare borrowed single-line payloads with fragmented, multiline,
  mixed-ending and invalid UTF-8 events through native chat, including named
  errors and direct `memchr` scans. [Stream limits](docs/streaming-resources.md)
- [ ] Check canonical count, generation and warm request bytes across broker
  pipes and direct Prism intake. Cover compact, escaped and padded prompts,
  split and coalesced frames, 64 KiB writes with a short fourth frame,
  length errors, deadlines, backpressure, buffer reuse, flush and reset.
  (Canonical compact/escaped/padded pipe round-trip control passed in
  `bonsai-broker` `pipe_transport` 1/1; split/coalesced 64 KiB frames,
  backpressure and warm Prism intake on X1/X2 remain open.)
- [ ] Measure [boundary overhead](docs/validation.md#boundary-overhead-acceptance)
  on every path with matched power. Target ≤1% per warm operation and report
  cold costs separately. Time transfer to prefill and streamed replies on X1
  and long-request intake on X2.
- [ ] Verify [streaming and audio](docs/streaming-resources.md) in CI and live
  chat with speech. Cover ready prefixes, fragmented and failed I/O, PCM/WASAPI
  reuse, device loss, `#8` cancellation and worker teardown, `#50` incremental
  segmentation, recovery, latency and peak memory.
- [ ] Compare the Bonsai 2.5 and NariQ [token inventories](tools/bonsai/README.md#control-token-inventory)
  both ways against the broker fixture. Resolve each difference with tokenizer,
  template and parser evidence and positive and negative tests. Verify native
  [count, generation and 400 recovery](docs/prism-upstream-tests.md#chat-parser-and-tokenizer-contracts).
  (Offline HTTP 400 control-token recovery without backend contact passed in
  `bonsai-broker` `integration control_tokens::` 4/4; full Bonsai 2.5 vs NariQ
  inventory parity and parser evidence remain open.)

### Durable qualification evidence

- [ ] Deploy [`evidence-archive`](tools/bonsai/README.md#evidence-archive) to
  durable owner storage. Check typed, credential-free selections against
  [consumer inventories](docs/validation.md#evidence-retention) and seal
  required bytes before artifact expiry.
  Require independent classification of sensitive or unstructured bytes.
  Keep the gate pending if required replay bytes cannot be retained safely.
  Qualify CLI and analyzer checks, packaged rejection replay, ambiguous input,
  slash-form UNC paths and tampering in CI. (Offline slash-form UNC CLI
  rejection and bundle/archive round-trip controls passed in `bonsai-tools`
  `cli::evidence_archive_roundtrips_through_packaged_cli` 1/1 and
  `chat_package::bundle::tests::` 11/11; durable storage deployment and CI
  qualification remain open.)
- [ ] Before retiring scorers, replay real historical packets per consumer using
  [`evidence-archive offline-replay`](docs/validation.md#historical-scorer-replay)
  without the original runner. Model-free manifest restore, PE/SHA-256 evaluator
  binding, verdict matching and 1-byte changed-input rejection controls passed
  (2/2); validate each real consumer packet from durable storage and preserve
  independent current-source X1/X2 replay.

## Runtime and correctness

- [ ] **R2 — Verify Prism Foundation against the pinned workspace.** Reconcile
  every crate and lane with the reviewed source. Require strict Release
  Clippy, rustdoc, builds, tests and independent [reference checks](docs/prism-upstream-tests.md)
  with the pinned compiler. Verify scheduling, source/Hexagon cache hits and
  mutations on matched images with independent package, ABI and SDK verdicts.
  Require independent justification and counterexamples for coverage changes.
  Verify mapped and buffered reads and truncation rejection on Windows ARM64
  in `stream_index_reads_sparse_gguf_across_four_gib`.
  Retain Prism receipts for HTTP and worker token counts, adapter readiness,
  scales, mid-graph cancellation, reset and stale-state rejection.
- [ ] Run `swift_model_check rollback` on source-bound PQ2. Compare all token,
  logit and KV/GDN/convolution bits before reset, then compare continuation
  with fresh execution. Check scalar and NEON at full context, termination
  and multi-rank writer basis. Verify zero scale reproduces adapter-free
  output and nonzero scale has the expected effect.
- [ ] **R3 — Share restore and fault checks.** Complete the
  [independent controls](docs/validation.md#r3-restore-and-cache-hit-controls)
  for each supported path. Attribute batch-one copies and allocations before
  removing them. Check the [runtime contract](docs/native-rust-engine.md),
  rendered bytes and IDs across role and variable changes, seeded rollback,
  joined top-p weight and cutoff bits, sparse/dense top-k and greedy maxima.
- [ ] Qualify [latest-prefix reuse](docs/native-rust-engine.md#latest-prefix-reuse)
  across service, broker and UI, then `prompt-end-and-latest` with 1–8 saved
  checkpoints and a byte limit. Compare edits and switches with fresh execution,
  including incomplete saves, regeneration, scale changes and faults.
  Measure RAM and multi-turn first-token latency. After reuse and tiled parity,
  use [split and resume](docs/inference-algorithms.md#split-and-resume-prefill-checkpoints)
  to decide whether interior checkpoint exports reduce first-token latency.

  After M1/M2, test [warm KV headroom](docs/swift-memory.md#warm-kv-headroom-measurement)
  across reuse, divergence, Stop and Retry. Admit incremental commit within
  the launch cap only if the margin survives pressure and rollback.
- [ ] **`#30`–`#34`, `#36` — Verify sampled suffixes against serial decode.**
  Compare every logit, sampler draw and committed state through rejection,
  Stop, caps and failed delivery. Verify authenticated `speculative.n_max`
  omission, opt-out, launch cap, serial rejection and count/generate parity.
  Check incremental suffix positions against full indexing at long contexts,
  after edits, multimodal switches, rollback and serial bursts.
- [ ] Compare [folded replay](docs/inference-algorithms.md#speculative-suffix-replay-folding-and-adaptive-gating)
  with eager replay. Check leading mismatch and Stop, accepted tile commits,
  carried corrections, flush boundaries and fused final tiles on short,
  exact-width and reused prompts. Separate replay savings from first-token
  latency and indexing from verification cost.
  Exercise poisoned scratch, bad extents and late nonfinite results with ARM64
  features enabled and disabled. Verify `#38` grammar cursor and mask rollback
  with the complete graph and sampler in CI and on actual models.
- [ ] After fixed-width and folded parity, compare
  [adaptive widths](docs/inference-algorithms.md#full-cycle-verifier-width-screen).
  Reconcile proposal, verification, acceptance, replay and truncation counts.
  Require matched-power X1/X2 whole-request gains separately for standalone
  prose and DaisyRose coding/copying before enabling speculation.
- [ ] For selected [cache and transfer paths](docs/inference-algorithms.md#cache-batch-and-transfer-planning),
  verify page identity, single ownership, queue bounds and terminal completion
  before reuse, including cancellation. Check whole-request benefit.

  For `#43`, extend range dependencies and completion fences to asynchronous
  Adreno and signed Hexagon transfers. Validate staging banks, DMA32 strides,
  aliases, large offsets and terminal ownership through partial submission,
  timeout and cancellation before mapped access or release.
- [ ] Consider factor recovery or `#37` delayed updates only for measured
  state-copy costs. Checkpoint pending inputs, cursors and materialization
  state. Require a
  [T15 Crouzeix bound](docs/open-math-conjectures.md#gated-deltanet-non-normal-stability-and-recurrent-state-capacity)
  before implementing a truncated Neumann approximation to a GDN inverse.
  (Pure-Rust T15 Crouzeix numerical-range certificate controls passed in
  `bonsai-tools` `calibration_metrics::tests::` 13/13; measured device
  state-copy cost justification remains open.)

## Complete C++ retirement

- [ ] **S1 — Qualify Rust TTS.** Compare pinned Q8/Q4 graph, cache, code and
  PCM against [independent observations](src/speech-tts/README.md#independent-graph-observations).
  Diagnose the latency regression under matched power. Apply the
  [speech workloads](docs/cpp-retirement.md#speech-acceptance) and U5 blinded
  listening to complete clips and playback. Include compiled and live `#8` and
  `#45`–`#48` cancellation, sampler ordering, GGUF bounds and INT32 alignment,
  UTF-8 and Unicode whitespace controls.
- [ ] Before [native Q8 transport](tools/hexagon/native_rpc/README.md#q8-matrix-preparation-and-immutable-placement)
  capture, bind loaded DSP bytes and usable VTCM to the signed session. Freeze
  independently derived projection error limits for ordinary speech. Verify
  hosted compilation and contained HTP0 arithmetic, tensor mapping, completions,
  shared KV, cancellation and teardown under the original deadline.
- [ ] **S2 — Qualify Rust ASR.** Supply an independent Qwen3-ASR 1.7B observation
  ABI for every step's raw logits and all-layer committed KV. Verify the
  [prebuilt replay consumer](src/speech-asr/README.md#prebuilt-independent-replay-consumer)
  with actual packets. Keep `ProductionQualified` false pending Rust-only hosted
  linking, frontend, tokenizer, numerical and transcript checks and X1/X2
  microphone-to-chat quality, cancellation, lifecycle and resource acceptance.
- [ ] **S3 — Measure speech kernels on X1/X2.** Require CI, scalar fallback and
  [actual-model parity](docs/cpu-kernels.md#speech-kernel-mapping-and-k-quant-source-controls-pending-modeldevice-qualification)
  against FP64 and teacher-forced controls before promotion. Verify TTS paired
  GQA, sampler boundaries, K/V scratch and role reuse, DAC convolution, fused
  activations and borrowed PCM over 1/2/4/8 frames. Measure first audio, gaps
  and full-clip latency with S1 quality. Verify ASR mapped Q8 scales and rows,
  half rounding, transposition and fused RMS/RoPE across tails and rollback.
  Measure intake, long-clip encoder memory and latency. Score
  [word error rate](tools/bonsai/README.md#offline-asr-word-error-rate)
  against independent scripts or verified transcripts.

  Qualify [shared Talker/CodePredictor scratch](docs/streaming-resources.md#native-speech-generation-and-streaming)
  in Release analysis, linking and workspace CI. Check literal Q8/Q4 and adapter
  outputs, poisoned storage, width changes, allocation reuse, failures,
  cancellation and unwind. Measure capacity through callbacks and warm
  utterances with complete-request latency and process memory on both families.
- [ ] Apply the [file-by-file retirement rules](docs/cpp-retirement.md) to
  Windows queue ABI, Prism and external references. Retain hosted schema-2 C
  observations and negatives before deleting the C lane. Verify Prism green IDs
  and all 22,817 ordered geometries. Verify the Rust PTQ1 package and original
  replay. Capture independent `b11840` results against the [Qwen pin](config/runtime.lock.json)
  before replacing Foundation and maintenance consumers.
- [ ] Verify retained and live [native build captures](tools/bonsai/README.md#selected-native-link-and-package-capture)
  in CI with original schema-3 compiler argument arrays, inputs, dependencies,
  outputs and package bytes. After verified retrieval, inventory the
  [publisher archive](docs/evidence/native-source-archives/summary.json)
  including directory aliases and duplicate names.
  Confirm clean hosted builds without a project C++ toolchain.
- [ ] Replace the [MSVC startup and panic runtime](docs/cpp-retirement.md#msvc-startup-and-panic-runtime)
  in Rust. Verify entry, TLS, exit, panic payloads, cleanup, peer recovery and
  worker draining. Qualify schema-5 COFF, PE and recursive import checks on
  actual packages. Establish selected library members, API-set routing and
  provider ancestry independently.

## Creative quality, adapters and memory

### Quality and speech

- [ ] **Q1 — Score complete answers and audio.** Freeze the
  [daily-use packets](docs/daily-use-review.md), Thinking, output limits and
  effort settings. Check explicit instructions, required and forbidden facts,
  chronology, [word counts and schedules](docs/daily-use-review.md#paired-objective-checks-for-extra-effort)
  mechanically. Use U5 for the remaining
  [prose, whole-story and art-direction criteria](docs/performance-expectations.md#creative-review-packets)
  and perceptual speech review. Keep failures in the original denominators.
- [ ] Compare Q8/Q4, threads, sampling, accent and voice references with the
  [speech packet](docs/daily-use-review.md#speech-listening-packet). Check S3
  transcript coverage, packet continuity, first audible sound, gaps, clipping
  and underruns on real playback. Exercise punctuation, clause cuts, retained
  paragraphs, 5 ms fades and exact-packet endings in live read-aloud. Require
  blinded audio review of complete clips with each dimension at least 3/4.
- [ ] Test chat, warm TTS and ASR alone and overlapping. Exercise 30-second
  leases, idle monitoring, Stop and wake against frozen input-to-frame,
  stall, idle-work, thread, memory, temperature and throttling limits.
- [ ] After Q4 acceptance, screen a licensed 48 kHz decoder with compatible
  locked weights, reference audio, PCM and UI support. Evaluate ternary Talker
  separately once runtime and Hadamard artifacts exist. Reapply Q1 to each
  change and keep codec, head and predictor qualification separate.

### Writing context

- [ ] After daily-use acceptance, compare X1/X2 answers with and without
  [conversation search](docs/daily-use-review.md#conversation-search-packet).
  Score lookup choice, retrieved IDs, recall and ranking at frozen cutoffs,
  cited facts, semantic coverage and useful-answer latency. Cover multilingual,
  conflicting and adversarial text, both effort modes, continuation, context
  fallback, Stop, deletion and opt-out during background replies. (Offline
  `conversation_retrieval::tests::` 6/6 and Stop/opt-out mid-background-reply
  controls in `window::background_tests::` 24/24 passed in `bonsai-chat`; X1/X2
  model-backed search evaluation remains open.)
- [ ] After creative-chat acceptance, test persistent instructions and keyword
  cards with pinned-first ordering, Unicode triggers and explicit canon changes.
  Check inclusion reasons, control-token exclusion and exact broker/Context Ring
  counts at appendix and blank-line boundaries. Verify branch ownership,
  DPAPI persistence, opt-out and draft recovery. Require Q1 scene continuity
  and bounded total cost before expanding beyond deterministic matching.
  (Offline `MemoryStore` appendix/blank-line boundary, DPAPI persistence,
  opt-out, branch ownership and draft-recovery controls passed in `bonsai-chat`
  `window::persistence::tests::` 40/40; live creative-chat and Q1 continuity
  checks remain open.)

### Direct LoRA weight editing

W8 leads [direct-edit research](docs/weight-space-programming.md#direct-edit-evaluation-contract).
Qualify the local W2 selection independently. For W8.4 and W9, first
[diagnose a specific failure](docs/weight-space-programming.md#practical-investigation-order)
and compare ordinary controls and constant steering at the same site.

#### Cheaper model execution with small weight edits

- [ ] **W8 — Select one measured bottleneck.** Bound calibration and compare the
  original graph, cheaper graph and same graph with frozen compensation on an
  immutable packed base. Preserve surviving adapters and separate state,
  checkpoint and rollback identities. Attribute computation, resident weights
  and KV savings independently. Require held-out nonregression and material
  latency or process-memory benefit before expanding the profile.
- [ ] **W8.1 — Screen one [structured FFN omission](docs/weight-space-programming.md#selected-w8-investigation-recover-omitted-ffn-computation).**
  Qualify `#51` [redaction and receipt checks](docs/weight-space-programming.md#offline-fitting-and-an-explicit-native-research-path),
  ordered layer/token pins, first and subsequent token timing, schema-2
  PQ2/PTQ1 geometry, adapter identity and native probe supervision before
  live calibration. Use separate full-token CPU attribution to choose one
  feasible site. Pin paired full/retained captures, rank, signs, 1,024-wide
  groups and fit plan. Keep fit and development groups disjoint. Verify
  bitwise replay of the original-prefix teacher and check every
  compensated F32 output. Require both F64 and source-order F32 to pass the
  [development and generalization limits](docs/weight-space-programming.md#bounded-native-capacity-screen)
  and match or beat omission alone. Check reduced-rank and historical ridge
  replay separately. Stop failed sites before serving.
- [ ] **W8.2 — Verify [compaction and selective loading](docs/weight-space-programming.md#structured-geometry-and-the-long-prefill-alternative).**
  Test omission-only, rank-zero and mixed recovery with the
  [pinned Prism package](config/prism-inference.lock.json). Check one-site
  compatibility and schema-3 sets of 2–64 sites. Reject extra sites, changed
  factors or scales and launch recommendations for unmaterialized plans.
  Verify retained strides, signs, stack budgets, first launch, changed-prefix
  composition and full rollback. Measure removed work and actual process
  memory independently of the geometry estimate.
- [ ] **W8.3 — Only for costly long prefill, screen TokenGate.** Bound calibration
  and isolate retained positions, gate bias, GDN history, Q/V compensation and
  cache identity. Check held-out retrieval and continuation separately.
- [ ] **W8.4 — Test the [three-way target](docs/weight-space-programming.md#three-way-success-and-capability-improvement).**
  Require improved held-out quality, at least 10% lower useful-answer latency
  and at least 512 MiB less serving private commit at normal effort. Qualify
  `w8-screen` on three sealed splits, four groups per category per split,
  independent typed replay and per-category/order caps. Score edits against the
  same compensated graph without them. Measure gains from reinvesting saved
  work separately under equal resource limits.

#### Secondary adapter compression, refitting and qualification

- [ ] **W2 — Isolate weight and kernel effects.** Reproduce the quarter-density
  edit from the locked 128-target DR-W1 parent. Verify bytes and support, then
  [replay](docs/weight-space-programming.md#comparison-and-retention) original
  dense, edited dense and edited sparse on PQ2. Qualify held inputs, distinct
  graph/capture identities, supervision, power and partial failures. Replay
  ordered F32 logits, error and rollback for each pair. Require complete answers
  to advance and report weight and execution effects separately.
- [ ] **W3 — Characterize the frozen edit.** Set site correction and logit
  tolerances for dense and sparse execution. Verify scale changes, checkpoint
  isolation, reset, cancellation and rollback. Measure factor storage, actual
  RAM and adapter work before further optimization.
- [ ] **W4 — Refit A only if W3 shows headroom.** Qualify live 27B original-basis
  [activation capture and refitting](docs/weight-editing-playbook.md#2-w4-direct-a-factor-refitting-refit-a-and-realign-factors)
  with independently pinned requests and disjoint groups across sites. Verify
  ridge, aligned LP and CANS constraints on exported factors after rounding.
  Require final support and correction error within budget. Keep B, embeddings,
  targets and packed weights fixed. Gate SSM work on P1 and native basis proof.
- [ ] **W5 — Apply the [W1 acceptance gates](docs/weight-space-programming.md#w1-accuracy-latency-and-memory-gates).**
  After W2 and applicable W3/W4 checks, run the three-arm held-out matrix in
  owner-operated CI. Qualify independent `sourceReplay` and objective replay,
  reject per-check losses and require the 3/4 floor and paired-loss bounds.
  Test latency or capacity in both orders. Stop on quality, lifecycle or
  material-benefit failure.
- [ ] **W6 — Verify [local selection and rollback](docs/chat-packages.md#local-weight-edits).**
  Exercise DR-W1 import, automatic W2 generation, protected cache repair,
  memory pressure, saved opt-out and overrides through upgrades, Retry and
  background replies. Test fallback from W2 to the verified parent and then
  standalone PQ2. Check first-turn digests and scales including zero.
  Confirm PTQ1 and NariQ never attach PQ2 edits.
  Verify sparse dispatch, mixed ranks, three extra slots, duplicate rejection,
  explicit primary selection or opt-out, compacted FFN and state invalidation.
  Bind packaged promotion to W3/W5 and standard profile acceptance.
- [ ] **W9 — Qualify opt-in [residual steering](docs/residual-steering.md).**
  Recheck the [observed omission](docs/residual-steering.md#pq2-diagnosis-on-2026-12-12)
  under the original and revised chat instructions. Obtain reproducible
  explicit refusals separately. Compare ordinary controls and same-site
  constant steering before fitting. Use pinned writer captures from the
  updated Prism checker. Verify live v2 ranks 1–4, norms, thresholds,
  withdrawal, activation and digest changes through packaged UI and broker
  on CPU and separately Adreno. Require hosted checks and AC X2 evidence
  with at least 16 GiB free RAM for loaded-zero parity, full rollback,
  DaisyRose and separate NariQ composition and blind DR-G2 quality. Check
  every held-out answer for refusals, evasion and omissions. Keep steering
  off by default. Reserve sub-10 MiB LoRAs for unresolved defects.

#### Chat and speech adapter improvements

- [ ] If factor overhead is material, test one
  [DaisyRose reduction](docs/daisyrose-composition.md#zero-retraining-extraction-direct-edit-remediation-and-split-disjointness-discipline).
  Bind live 27B leave-one-out KL/Fisher sensitivity to the parent. Preserve
  unmeasured sites and capability gains while reducing factor and GGUF bytes.
- [ ] Freeze creative edits before opening the
  [60-group W1 packet](docs/daisyrose-composition.md#complete-w1-assessment-packet).
  Verify rendered tokens and training/diagnostic overlap. Compare prose,
  continuity, task completion and capability preservation on the four creative
  groups across W2's three arms. Verify W1/W8 scoring of each dimension.
- [ ] Compare the [frozen Q8 rank-one TTS edit](docs/weight-editing-playbook.md#capture-the-frozen-tts-candidate-against-its-parent)
  against Base on both held-out pairs. Qualify capture, identical VoiceDesign
  references, original WAV replay, neutral review contexts and opposite-order
  consensus. Require improved design adherence with intelligibility and
  continuity preserved. Verify opt-out, idle shutdown, re-enable and rollback.
- [ ] Compare locked Q8, smaller ASR alone and smaller with rank-one recovery
  on the [two-reader workload](docs/weight-editing-playbook.md#capture-a-frozen-asr-recovery-candidate).
  Qualify schema-2 extraction and plan, ordered PCM and independent replay.
  Require recovery over smaller-only, preserved transcription accuracy and
  lower latency and peak private memory than Q8. Verify packaged mixed weights
  and factors, interrupted derivation, donor corruption and cleanup, opt-out,
  Q8 fallback and idle retry without losing chat.

### DaisyRose adapter composition

- [ ] **DR-G2 — Score [PQ2 with DaisyRose](docs/daisyrose-composition.md#active-pq2-review-and-replacement-capture).**
  Recover authenticated capture, responses, packet and key for the
  [sealed X2 screen](docs/evidence/bonsai-2-5-x2-vet.md) or obtain authenticated
  exclusions for the bounded six-prompt replacement. Keep the losing creative
  result and original runtime identities. Verify exact helper, profile,
  absent and loaded-zero controls. Reblind with a fresh private salt and freeze
  both U5 reviews before unblinding. Qualify schema-2 admission and replay
  for capability gain, reasoning and loops, creative nonregression and exact
  zero behavior. Pin the application receipt and scored inputs for enablement.
- [ ] **DR-C1 — Qualify the original 128-target parent explicitly.** Verify PQ2
  writer basis and transformed A factors independently of automatic W2. Obtain
  checker and helper from the same Foundation preparation. Compare
  [CPU replay](tools/native-reference/README.md#active-pq2-daisyrose-cpu-replay)
  for absent, loaded-zero and configured scales across scalar and NEON. Verify
  actual backend, tiled logits and separate [cancellation replay](tools/native-reference/README.md#replay-configured-daisyrose-source-graph-rollback).
  Check identity changes, Hexagon fusion or fallback, Adreno and composite
  costs separately. Obtain the independent [broker verdict](docs/validation.md#verified-daisyrose-broker-service).
- [ ] **DR-C2 — Qualify [packaged setup](docs/daisyrose-composition.md#packaged-dr-c2-qualification).**
  Check base and adapter pins, clean-install base behavior and W6 selection.
  Before automatic download, verify immutable HTTPS hosting, both recognized
  cache paths, metadata rejection before replacement, corruption repair, Retry,
  disable and scale. Measure quality, throughput and memory on X1 and X2.
- [ ] **DR-W1 — Only after a diagnosed DR-G2 loss, test one new edit.** Keep
  the packed base and NPU envelope fixed. Bind parent, basis, rank, targets,
  gain and untouched factors. Re-score on disjoint prompts.
- [ ] **DR-Alt — Screen donors only for measured gaps.** Require licensed,
  authenticated factors, compatible writer basis, low-rank signal and separate
  DR-G2 acceptance. Keep the [ZwZ2 weight donor](docs/daisyrose-composition.md#zwz2-vision-donor-screen)
  closed after [tokenizer failure](docs/evidence/zwz2-pq2-tokenizer.json)
  until a measured PQ2 image gap and publisher evidence for the training base,
  tokenizer, template and raw weight terms justify reopening. Require both
  schema-3 replays with fresh U5 graders, visual gains over PQ2 and DaisyRose,
  text nonregression and bit-exact zero scale. Qualify the projector separately.

### Memory and profiles

- [ ] **P1 — Replay all 48 public A factors** with the
  [schema-2 scalar auditor](docs/adapter-public-reference.md). Check compiled
  tolerance, sealed toolchain and independent pins against a real packet.
  Reject malformed requests and overlapping output directories. Authenticate
  any GDN writer's [own inputs](docs/adapter-authoring-intake.md).
- [ ] **P2 — Verify explicit PTQ1 numerics.** Pin released runtime, placement,
  workers and cache. Compare scalar/NEON logits, full state, reset, changed
  histories and prefix reuse. Separate CPU/FP16 controls from K4/V4 service.
- [ ] **P3 — Verify [PTQ1 service and PQ2 recovery](docs/validation.md#explicit-ptq1-service-and-pq2-recovery).**
  Obtain hosted package and bounded device verdicts for count and context
  rejection, interruption, fresh-owner replay and both final model digests.
- [ ] **P4 — Measure PTQ1 benefit after P2/P3.** Match adapter-free CPU PQ2
  and PTQ1 on cache, workers and complete tasks. Record readiness, setup,
  prefill, decode, total latency and process memory. Compare automatic PQ2
  placement separately on X2. Keep repeated comparisons in CI.
- [ ] **P5 — Decide PTQ1 daily use per device family.** Require Q1 quality,
  full context and output, reuse, clean install, isolation, recovery and
  measured resource, responsiveness and thermal limits before changing
  automatic selection.
- [ ] Qualify [request timing](docs/validation.md#bounded-source-request-attribution)
  on explicit adapter-free PQ2 and PTQ1. Verify checker intake and started
  receipts with zero phase work and unset outcomes. Reconcile final receipts
  in one bounded source session per selected profile. (Model-free
  request-timing receipt controls passed in `bonsai-tools`
  `native_qualification::request_timing::tests::` 7/7; X1/X2 PQ2/PTQ1 runs
  remain open.)
- [ ] **NQ-1 — Qualify [NariQ](docs/model-selection.md#opt-in-qwen38-27b-nariq-trellis-representations)**
  on opt-in native CPU at 2.0, 2.5 and 3.0 bpw. Verify text-only admission,
  placement rejection and cache/adapter isolation. Compare Q1 quality, RAM
  and throughput with PQ2 on X1/X2. (Offline NariQ catalog/policy controls passed
  in `bonsai-cpu-policy` `nariq` 5/5; opt-in 27B X1/X2 runs remain open.)
- [ ] Qualify the development Qwen service only with explicit selection,
  18 GiB runtime and 4 GiB host reserve.
- [ ] **B25-2 — Admit the [reserved PQ2 MTP pair](tools/bonsai/README.md#bonsai-25-mtp-intake).**
  Offline base-length preflight controls passed in `bonsai-tools`
  `gguf::mtp::tests::` (7/7), and offline MTP pre-head capture, grouped
  6-head attention, `step_greedy_into`, `CpuSpeculationMode::Mtp` session/server
  readiness, and broker `SpeculativeMode::Mtp` fail-closed authentication controls
  passed in Prism (`35ad9773`) and Runner (`5429ed36`). Verify both lengths before hashes, shared payloads and `blk.64` layouts.
  Qualify the synthetic graph and normalized pre-head tap before native draft
  state. Check committed rows, next-token embeddings, exact target distribution,
  logits and atomic rollback at every accepted prefix, including DaisyRose.
  Charge draft weights, staging, state, rejected work, replay and scratch.
  Require matched-power whole-request benefit before PTQ1 or serving.
  Screen deferred catch-up, overlap, bounded attention and shortlist dispatch
  separately after a useful fixed chain. See [scheduler][prism-llama-mtp]
  and [draft graph][prism-llama-mtp-graph].

## Native context expansion roadmap

- [ ] **M1 — Qualify [memory-selected context](docs/swift-memory.md#memory-selected-serving-context).**
  Test paired child arguments, missing or changing RAM, prelaunch rejection,
  Job pressure, teardown and Retry. Verify runtime/tokenizer readiness and
  UI capacity against untrimmed prompts, templates and reserved replies.
- [ ] **M2 — Stage 64K then 128K.** Bound selected-cache state, scratch,
  checkpoints and two-cache rollback. Test full restore, adapters, cancellation,
  K1/Q1 quality, resource peaks and complete latency only where the workload fits.
- [ ] **M3 — Qualify 262,144-token K4/V4 separately.** Exercise full checkpoints,
  changed and reused histories, adapter changes and Stop/Retry. Measure ingestion
  and resource peaks. Check seeded facts and canon at frozen depths before
  blinded continuation review. Keep generic and FP16 limits separate.
- [ ] **#14 — Reconcile calibrated CoW admission** for PQ2/PTQ1 with Windows Job
  commit and physical memory across 8K–256K in M1–M3. Verify `rsq4kvf` at
  16,896 bytes/token, tails, rollback and shared pages. Measure capacity-first
  CPU headroom and latency. Credit omitted NPU payloads, PTQ1 or evictable
  mappings only once, after verifying residency and recovery under `#15`–`#17`,
  `#18` and `#41`.

  For `#18`, verify mapped view retirement, live footprint, Job commit,
  physical-RAM watchdog and NPU-fault recovery in M1–M3 before crediting mapped
  or deduplicated host weights. Consider selective mapping only for a measured
  storage cost. Check offsets across 4 GiB, truncation and independent
  whole-file verification.
- [ ] Compare [scratch capacity](docs/cpu-kernels.md#current-source-comparison-admission)
  with process and Job peaks. Verify packed-attention score reuse across
  serial heads per worker, including failure, adapters, cancellation, state
  and latency. Keep charges until usable savings are measured. Investigate
  remaining heap churn only if unexplained by capacity. Compare typed reuse
  and an arena only for a measured common lifetime including worker joins.
- [ ] Open K4/V3 only with a compatible reviewed release. Repeat K1/Q1 at
  selected capacities with adapters. After K1, K4/V3 and M3, consider
  [affine V2](docs/quantized-kv.md#affine-two-bit-value-capacity-screen)
  only if V storage still limits usable context.

## Bounded calibration and optional precision

- [ ] **U5 — Qualify scorers before relying on them.** Apply the
  [independent controls](docs/validation.md#mechanical-and-agent-decidable-gates)
  to each scorer and independent grader by rubric dimension and modality.
  Start with the four writing prompts and timed companion. Test digest
  binding and label secrecy on valid, truncated and reasoning-only answers.
  Separate model and infrastructure failures in planned, completed and
  scored counts. Predeclare anchor verdicts, agreement and abstention limits
  independently of candidates. Include seeded defects, borderline and
  misleading outputs, embedded instructions, reversed orders and lost
  modalities. A missed mandatory defect or gate-changing mismatch
  blocks use. Requalify changes to judge, configuration, instructions, rubric
  or context. Obtain separate approval for external services or dependencies.
  Automate packet preparation, blinding, score validation and threshold checks
  for runtime promotion, DR-G2, weight edits and compressed KV. Qualify each
  method independently. Use two qualified independent reviewers for residual
  judgments on actual evidence. Keep disagreements unresolved and replay old
  receipts under their original policy. (Offline `failureCounts`
  `modelFailures`/`infrastructureFailures` separation, digest binding across
  valid/truncated/reasoning-only answers, blinding and anchor-calibration
  controls passed in `bonsai-tools` `creative_review::tests::` 9/9 and
  `cli::creative_review_` 4/4; live human/model grading remains open.)
- [ ] **U1 — Freeze [calibration groups](tools/bonsai/README.md#bonsai-25-calibration-manifest).**
  Independently verify rendered tokens, template, positions, effort, basis,
  profile, category and history coverage. Reject fit/development/held-out
  leakage, including normalized duplicates and unresolved semantic overlap.
  After daily-use acceptance, capture one bounded adapter-free PQ2 teacher
  workload for a selected consumer using the unchanged Bonsai 2.5 graph.
  (Offline normalized-duplicate and lexical-shingle semantic-overlap leakage
  controls passed in `bonsai-tools` `calibration_manifest::tests::` 6/6; PQ2
  teacher capture on device remains open.)
- [ ] **U2 — Allocate by measured sensitivity.** Qualify schema-2 `ffn-plan`
  on U1 splits. Use W8.1 to measure branch error, logits and prefix drift by
  site and tensor role. In CI compare exact MCKP with uniform and magnitude
  controls under fixed net RAM and work limits. Freeze selection on development
  data and test multi-site composition under W8.4 only for passing sites.
  (Offline `ffn_plan::tests::` 11/11 passed in `bonsai-tools`; W8.1/W8.4 X1/X2
  captures remain open.)
- [ ] **U3 — After K1 identifies a bottleneck**, compare one static layer/role
  precision policy with K4/V4 and FP16. Protect retrieval heads, F32 recurrence,
  convolution, norms and accumulation. Charge exceptions and copies. Bind
  discovery, admission and state to the policy. Consider adaptation only after
  whole-request benefit and affordable transitions.
- [ ] **U4 — Qualify [teacher-forced](tools/bonsai/README.md#bonsai-25-teacher-forced-comparison)
  and [greedy replay](tools/bonsai/README.md#free-running-greedy-divergence).**
  Reject positional records and verify cumulative logits and exported state
  bytes. Extend long-prefix coverage and score complete sampled continuations
  with fixed tokens, profile, seed, reasoning budget and termination. Report
  domain failures and truncation separately from numerical drift. (Offline
  `sampled-continuation-compare` CLI/unit and cumulative-logit controls passed in
  `bonsai-tools` `native_reference::teacher_forced::` 6/6; actual-model
  long-prefix replay remains open.)
- [ ] **U6 — Compare Thinking and budget settings** against current defaults.
  Test TempQuant/DRY, sampler recommendations and reasoning replay separately.
  Check reservation, termination, Q1 quality, latency and memory. Compare
  [DeepConf and RSA](docs/research-register.md#decoding-samplers-and-test-time-scaling)
  with Extra effort only as opt-in, equal-resource experiments.
- [ ] **K1 — Compare K4/V4 with FP16 on X1 and X2.** Qualify schema-2
  `kv-promotion` on the [three-task packet](docs/quantized-kv.md#first-practical-promotion-packet)
  for plain PQ2 then DaisyRose separately. Require quality acceptance, at
  least 65% less KV storage, 128 MiB lower near-full peak private bytes and
  at most 10% slowdown per task where timing qualifies. Add direct evidence
  checks for absolute responsiveness. Without eligible timing, keep latency
  unresolved and require those checks before claiming capacity-led usability.
  (Offline K1 direct absolute-responsiveness ceiling and
  `capacityLedUsabilityPassed` gate controls passed in `bonsai-tools`
  `kv_promotion::tests::` 7/7; X1/X2 PQ2/DaisyRose runs remain open.)

  Qualify packed attention, scalar/NEON parity, discovery, exact checkpoints,
  prefix and adapter changes, cancellation and fresh FP16 recovery. Compare
  [fitted scales](docs/quantized-kv.md#fitted-value-scale-candidate) (`rsq4vf`,
  `rsq4kvf`) against `rsq4` for encoding cost, complete latency and K1 quality.
  After attribution, screen [#21 K centering](docs/quantized-kv.md#qualification-contract)
  separately, charging per-layer/head/channel means and binding their identity.
- [ ] Only for material recurrent traffic, compare FP16/BF16 with mandatory
  stochastic rounding against FP32, then at most one DAMP split. Verify error,
  convolution, RNG replay, restore and net benefit. If K4/V4 still limits
  long or visual contexts, screen [eviction and visual-token alternatives](docs/research-register.md#hybrid-gated-deltanet-full-attention-and-multimodal-efficiency)
  separately for retrieval, creative continuity and rollback.
- [ ] For measured [codec bottlenecks](docs/inference-algorithms.md#compression-and-approximation-constraints),
  compare lossless random-access weight decoding against PTQ1. Gate FP16 KV,
  transfer and inactive-session codecs on their own measured costs. Require
  layerwise cost and held-out quality checks for new codebooks or transforms.
- [ ] Only with compatible weights and a measured full-attention bottleneck,
  test MLA on the 16 GQA layers, preserving all 48 GDN layers. Require separate
  graph identity, reviewed kernels, adapters and quantization, rollback and
  better total memory or latency than GQA/K4/V4 at accepted long-context quality.

## Hardware selection

- [ ] Verify Doctor's SKU against independent hardware evidence and check the
  model-free deadline, bounded output, receipt and Job teardown on the pinned
  runtime. `Firmware`, `PinnedRuntimeInventory` and `SignedBackendReadiness`
  [inventory](docs/hardware-capabilities.md#host-inventory) fields and bounded
  controls passed in `bonsai-windows-process` (6/6) and `bonsai-tools`
  (`doctor::tests::` 11/11, +1 ignored subprocess helper, including live-timeout
  Job teardown and schema-v2 `outputPath` receipts); independent SKU hardware
  evidence and X1/X2 runtime verification remain open.
- [ ] Qualify [profile selection](docs/hardware-capabilities.md#automatic-profile-selection)
  offline against independent evidence and live memory limits. Admit only
  exact-source backend verdicts to serving. Show requested and effective
  placement in native Auto controls, explain fallback and reject unsupported
  strict requests. Qualify CPU fallback independently. Apply the frozen
  full-request memory, energy, latency, responsiveness and thermal limits
  when ranking creative, daily, long-context and battery profiles. (Offline
  `ProfileClass` `Creative`/`Daily`/`LongContext`/`Battery`,
  `FallbackReason::StaleEvidence` and frozen ceilings passed in
  `bonsai-cpu-policy` `hardware::` 24/24; live memory limits and X1/X2 device
  verdicts remain open.)
- [ ] On each family, test clean install, upgrade, rollback, pressure, driver
  change and device loss. Invalidate profiles at request boundaries and prove
  complete state migration or explicit failure without silent replay.

### Snapdragon performance survey implementation

- [ ] Validate [broker ETW markers](docs/validation.md#windows-broker-trace-attribution)
  from startup to delivery, Stop, error and teardown. Correlate CPU waits,
  I/O and faults with WPR/WPA. Verify available PMU sources and target/driver
  identity for profiler or cloud controls. Time requests without profiling.
  (Offline ETW marker, `TraceScope`, `DeliveryTrace` 128-group cap and WPR XML
  controls passed in `bonsai-windows-process` `native::etw::tests::` 2/2 and
  `bonsai-broker` `trace::tests::` 4/4; live WPR/WPA PMU correlation on device
  remains open.)
- [ ] Check scalar, NEON, DOTPROD, I8MM and [SVE/SME capabilities](docs/cpu-kernels.md#snapdragon-cpu-performance-experiments)
  against executed code and fallback. Check ZA preservation before testing
  SME tiles. Compare X2 worker placement with Windows defaults at eight
  workers, including speech and UI contention.
  Require an attributed hotspot before trying new layouts, PGO, SIMD math or QoS.
- [ ] Run the [signed GenieX control](docs/hexagon.md#signed-geniex-access-control)
  separately on X1 and X2. Verify stock GGUF identity, catalog, driver and
  effective CPU/NPU/hybrid placement, including padding and setup costs.
- [ ] For one faithful speech or retrieval graph, compare
  [QNN EP and Windows ML](docs/hexagon.md#prepared-graphs-and-kernel-experiments).
  Verify provider acquisition, node placement, cold and cached preparation,
  CPU fallback, resources and quality during chat. Require operator support
  and fidelity before testing quantization, LoRAv3 or other graph providers.

## CPU kernels

Apply [CPU acceptance](docs/cpu-kernels.md#numerical-and-resource-acceptance)
to each selected path. Require strict ARM64 Release Clippy and production
linking, hosted checks, scalar and feature-disabled parity, failure cases,
code generation, stack and scratch review, and full-model logits, state,
adapters and cancellation. Preserve a verified runtime rollback. Limit
[cross-generation promotion](docs/cpu-kernels.md#cross-generation-cpu-promotion)
to reviewed shared paths. Performance claims stay device-specific.

- [ ] **Verify the control arms.** Check explicit one-worker decode and
  authenticated readiness on X1 and X2. Verify the separate default
  [decode and prefill budgets](src/cpu-policy/src/hardware.rs) of 8/12 on X1
  and 8/16 on X2. Run the supervised row-pool regression, then compare
  [wait policies](docs/cpu-kernels.md#cpu-worker-wait-comparison), including
  spin-then-park, at idle and under speech/UI load on both families. Check
  wakeup, shutdown, admission, scratch, fallback and complete-request benefit.
  Cap caller spin only if its measured cost affects token gaps or CPU use.
- [ ] **Decide whether to promote the integrated CPU changes.** Start with
  [reviewed source pairs](tools/cpu-bundle/README.md#current-source-preparation-and-capture)
  and prebuilt arms. Verify [collector admission](docs/cpu-kernels.md#current-source-comparison-admission),
  including provenance, scratch, cleanup and rejection of mixed files,
  duplicate pins and positional replays. For `8d1b49f` versus `8062e9f`, use
  adapter-free PQ2, K4/V4, four workers and 16-token tiles on each family.
  Keep the collector, prompts and output cap identical across both arms.
  Record warm tokens/s and complete latency under matched power. Update
  README only from eligible fresh captures. Qualify long prompts, adapters
  and explicit PTQ1 separately.
- [ ] **Projection and dispatch.** Check the [combined changes](docs/cpu-kernels.md#combined-token-inference-headroom-candidates)
  and [integrated decode and prefill](docs/cpu-kernels.md#integrated-pq2-decode-and-prefill-candidate)
  against independent projection, cache, GDN, LoRA and sampler controls.
  Cover direct NEON scale loads for 1/4/8/16 rows, malformed and unaligned
  tails, retained I8MM panel identity and joined BF16/Q8 siblings. Verify
  direct PTQ1 by Q8_K against original PQ2 and scalar controls, preserving
  scales, transforms, block boundaries and FMA order. For the
  [short verification and packed projection candidate](docs/cpu-kernels.md#short-verification-and-packed-projection-candidate),
  inspect sixteen-token I8MM spills and compare short tiles over short and
  long histories at 8, 12 and 16 workers separately from the four-worker run.
- [ ] **Preparation and fusion.** Qualify [dispatch, tiles and adapters](docs/cpu-kernels.md#cpu-preparation-candidates)
  and [fusion and precision](docs/cpu-kernels.md#fusion-witnesses-precision-admission-and-few-token-tiles).
  Count completed fusions and reject unsupported callbacks before execution.
  Check exact LUT scratch and cost before extending reuse across tokens.
- [ ] **Packed KV.** Verify [code selection](docs/cpu-kernels.md#ordered-packed-kv-code-selection),
  fitted-scale error and direct rotations against exhaustive records. Check
  ordered binary64 K3/K4 scores, grouped and paired scans, exact F32 scale
  reuse, zero scales, shared head schedules and late rejection across 64-row
  tails. Require 0 ULP for six-head and paired-token score/value reuse.
  Compare grouped packed KV on X1 and X2 across short and long K4/V4 requests,
  accounting for admission, scratch, fallback and complete-request benefit.
  Isolate cache-write cost.
- [ ] **Causal prefill and attention.** Verify [bounded score growth](docs/cpu-kernels.md#bounded-attention-score-growth)
  and [parallel prompt attention](docs/cpu-kernels.md#parallel-packed-cache-prompt-attention).
  Include poisoned score slices, reservation failure, scheduler rebuilds,
  tied keys, page crossings and final-layer parallel append. Preserve the
  Prism 0.1.28 rollback for the bounded-growth comparison. Check state-only
  and final logits with one worker and parallel workers. Preserve `#29` FP16
  probability order, group-aligned tails and separate FP16 and packed paths.
  Run both compiled variants of the `rsq4kvf` GQA-6 case over 65 pages plus
  three rows. Compare 8/16/32/64-token CPU prefill on X1 and X2 for admission,
  scratch, fallback and complete-request benefit. Extend tiles or online
  softmax only for a measured gap at the selected context.
- [ ] **Recurrent state.** Qualify [rotation and convolution](docs/cpu-kernels.md#exact-rotation-butterflies-bf16-row-pairs-and-recurrent-validation),
  [provisional GDN](docs/cpu-kernels.md#provisional-gdn-and-prepared-current-token-kv)
  and `wy-f32` prefill. Compare admission, scratch, fallback and complete-request
  benefit on X1 and X2. Check `#27` fused three-tap convolution on X1, singleton
  prefill separately from decode, RMS scope, positive-zero and resumed state,
  nonfinite operands with zero coefficients, eight-row publication and
  immutable replay after late overflow. Time cold K4/V4 and FP16 value scans
  separately on X2.

## Adreno Vulkan

- [ ] **Prove access before loading a model.** On X1-85 and X2-90, verify
  [`vulkan-serving-access-v1`](docs/adreno.md#backend-and-device-boundaries)
  under desktop PSEC and direct headless policy. Require matching adapter,
  driver and API, mitigation checks and teardown on both routes. Then verify
  text-only F16 KV, fixed sampler, CPU-option rejection and actual batched
  placement on the pinned worker. Before enabling serial hybrid prefill or
  compact sampled top-k, review the source and bundle and repeat the
  [broker argument and authenticated readiness checks](docs/broker-policy.md)
  with serving access on that host.
- [ ] **Qualify the batched graph and composite path.** Bind support, weights,
  scratch, transfers and fallbacks to each [model and placement](docs/adreno.md#bonsai-arithmetic-and-placement).
  Check PQ2 and PTQ1 separately with and without approved multi-rank LoRA.
  Verify repacking and rejection before upload, GQA-3, Hadamard, 16-token
  GEMM, RoPE and direct logits readback. Compare full logits and state,
  startup, submissions and complete answers against CPU and qualified
  Hexagon under pressure, TDR, cancellation, device loss and rollback.
- [ ] **Qualify cache reuse and synchronization.** Attribute recording,
  submission, fence waits and transfer time. Measure per-launch pipeline misses
  before adding persistence. Check cold, warm, stale and corrupt caches on
  routes allowing persistence, including portable dot and non-wave64 paths.
  Compare range-scoped barriers with the synchronized graph for cold and
  cached dispatch. Verify scratch, split-K and mapped transfer ownership
  through the final fence.
- [ ] **Verify sampled suffixes.** Compare 1/2/4/8 causal rows with sequential
  full logits and state before enabling suffixes on Vulkan. Reuse the verifier
  for B25-2 only if the target contract matches. Commit
  accepted KV, convolution/GDN, token, sampler, grammar and RNG state together
  across mismatch, EOS, cap, cancellation and errors. Include prompt logits,
  provisional rows, time to first token, committed tokens/s and full latency.
- [ ] **Qualify compact output.** Test attested argmax and opt-in sampled
  top-k (2–20) independently. Cover canonical requests, masks, penalties,
  ties, subnormals, nonfinite values, RNG, logprobs, checkpoints, cancellation
  and full-logit fallback. Measure bytes and request crossover per profile.
  Compare Hexagon only after signed solver admission.
- [ ] **Prove recurrent isolation.** Apply the [X2 replay controls](docs/evidence/adreno-x2-replay-2026-12-04.md)
  independently on X1. Integrate indexed FP32 state. Verify disjoint slots,
  both owners' bytes, raw history, KV deltas and divergent replay at each prefix.
  Compare fused per-head alpha/beta gates with the separate launch, including
  exp/log/divide lowering and rollback in serving. Gate BF16 separately.
- [ ] Qualify the [OpenCL PQ2/Q8_K pilot](docs/adreno.md#opencl-access-and-source-audit)
  under graphics-probe policy, including its own X1-85 kernel, hosted linking,
  driver/compiler identities, every-block scalar replay and terminal cleanup.

## Hexagon NPU

### Promotion sequence

Apply these gates to each signed candidate under the
[Hexagon contract](docs/hexagon.md#qualification-evidence).

- [ ] **NPU-1** Freeze source, toolchain, binaries, model, adapter, SKU, driver,
  runtime, catalog and loaded DSP. Close [SDK and ABI checks](docs/hexagon-source-audit.md)
  and preserve raw bytes, hashes, independent replay and cleanup records.
- [ ] **NPU-2** Compare each offload, logits and full state with the same
  artifact on CPU across prompts, shapes and history changes. Include no
  adapter, loaded-zero and configured DaisyRose. Separate PTQ1 and Q8_0.
- [ ] **NPU-3** Verify live placement, VTCM, DMA, mappings, cache and resources
  outside Job commit. Reserve whole requests. Enforce the guarded bridge's
  24,000-attempt lifetime across resets independently of native-Q2 serving.

  For `#41`, fit PQ2/PTQ1 packing and IOVA placement to queried VTCM. Check
  lossless transcode, DSP discovery, map retries, 4096/128 alignment and
  host release and rebinding with CPU prefill disabled. Test fallback and
  release-gated `SB2HQ2C1` cache integrity with 4 MiB buffered SHA-256 reads.
  Compare cold NEON packing with scalar bytes, parallel packing and cache hits.
- [ ] **NPU-4** Test fresh, reused and edited prefixes, full reservations,
  repeat requests, Stop/Retry/reset, queue saturation, pressure, failed
  mappings, unsupported shapes, stale caches and loss. Prove state rollback
  and retain uncertain buffers until terminal completion or supervised exit.
- [ ] **NPU-5** Compare repeated answers with matched CPU defaults. Charge
  startup, transfers, RPC and waits. Require [promotion benefit](docs/validation.md#promotion-criteria),
  resources, Q1/U5 quality, responsiveness, thermal and matched-power verdicts.

  For `#44`, compare FastRPC waits versus polling at 0–500 ms and sustained
  versus burst power separately on each family. Check full latency, thermal
  behavior, throttling and responsiveness. Require valid energy telemetry
  for energy claims and record charge change separately.
- [ ] **NPU-6** Verify pinned helpers, signed kernels, broker and launcher
  readiness, authentication, counts, one-slot cancellation, child-only
  environment, override rejection and isolation beyond the Job. Test clean
  install, driver changes, upgrades and PQ2 CPU rollback.
- [ ] **NPU-7** Automate artifact, placement, oracle, state, lifetime and
  benefit checks. Require all verdicts for one source, release and device
  before requesting promotion. Record unsupported cases and losses. Requalify
  affected gates when identities change.
- [ ] **NPU-8** Qualify X1, HMX, PTQ1 and Adreno separately from partial X2
  HVX. Verify optional ABI and cooperative matrix reporting. Revisit Auto only
  after backend, resource and fallback acceptance.

### Placement and execution

- [ ] Verify authenticated model-thread startup, failed initialization and
  `startup_projection` counts and bytes for CPU, external, full and partial
  v73/v81 placements. Test the six-arena 168-projection layout and physical
  X1 composite split (168 NPU, 232 GPU). Check per-generation completions,
  CPU siblings, actual residency and fault latching.
- [ ] Verify [arena sealing and resident packets](docs/hexagon.md#resident-packets-and-prefill)
  on signed devices. Refuse secondary writes after import before any mutation.
  Check primary flush, unused and prepared views, per-layer gating, residual
  and multi-rank `ffn_down` branches and paired-output poisoning on failure.
- [ ] Qualify [bounded lookup](docs/hexagon.md#resident-identity-and-bounded-lookup)
  after host-weight release, including single and grouped projections. Verify
  one resolution per member, exact names, fallback and unchanged counters on
  rejection. Reuse FFN and sibling descriptors and shared RHS only for exact
  geometry, generation, ranges, ABI and adapter dependencies. Reject nonfinite
  inputs before import. Invalidate on remap, fault, release or shape change.
- [ ] Compare serial hybrid, whole Adreno graph and tiled CPU prefill with
  resident Hexagon decode on X1 and X2. Verify admission, scratch, fallback,
  contiguous handoffs, generation counts, rollback and complete-request benefit.
  Test two-bank row, layer and byte leases and terminal drain before overlapping
  work.

  After NPU-3 through NPU-5 and `#43`, compare [DMA overlap](tools/hexagon/packed-projection.md#dma-overlap-preparation)
  under `#42` with unchanged arithmetic. Check v81 double buffering, HVX unpack,
  HMX ABI, tails and drain. Measure overlap, contention and transfers. Gate
  FP16 GDN separately with CPU/HVX fallback. Require a reproducible
  [T15 certificate](docs/open-math-conjectures.md#gated-deltanet-non-normal-stability-and-recurrent-state-capacity)
  within tolerance before admitting truncated Neumann approximations.
- [ ] Qualify FFN chains, sibling and multi-tile N=1 packets and tile-major
  reuse. With a signed N>1 solver, implement causal verification and prefill.
  Compare K-block and row partitions with N=1 including RHS preparation,
  VTCM, DMA, replay and drainage. Extend [guarded Q2/HMX controls](docs/hexagon.md#packed-arithmetic-and-graph-state)
  to actual activations, preserving Q8_K, per-128 FMA and every plane and limb.
- [ ] Keep V1 until independent [V2 package and ABI review](docs/hexagon-source-audit.md#vendor-signed-v2-package-candidate-2026-12-04)
  resolves SDK, catalog, DSP, session, queue, unary layout and VTCM differences.
  Verify model-free `RmsNormMulAdd` bytes and port the matching signed solver.
  Extend chains only for supported operations with measured benefit, full
  state ownership and replay through masked tails and partial completion.

## Conditional upstream screening

Open a [screening item](docs/research-register.md#august-to-november-2026-screening-ledger)
only with its measured bottleneck or prerequisite, target capability, bounded
workload and applicable trust, license and numerical checks. This also applies
to `#15`, `#18` and `#41`–`#44` in their owning entries. C1 owns the
[Runner checks](docs/validation.md#focused-local-checks) for `#8`, `#14` and
`#45`–`#51`. R2 owns Prism checks. Accelerator promotion requires hosted CI,
the reviewed runtime pin and matched host/device evidence on physical
hardware. Keep sustained claims pending when work cannot fit its allowance.

### Memory, loading and approximate cache

- [ ] **#16 and #17** After tracing staging or storage stalls, compare bounded
  aligned staging reuse or device-aligned unbuffered I/O independently.
  Require faster cold readiness, exact digests, logical seeks and buffered
  fallback. Separate disk waits from hashing for each verifier.

### CPU kernel tuning

- [ ] **CPU projection screens `#23` and `#24`.** For `#23`, require a measured
  projection bottleneck before comparing multirow activation reuse, register
  pressure and cache behavior with fixed reduction order.
  Include post-0.1.53 decode, 16-row tiles, grouped GQA, LUTs, partial CPU
  dispatch, 1/4/8/12 decode workers and 64-token COW. Qualify suffix (1–8)
  and tiled vision separately. For [speech kernels](docs/cpu-kernels.md#speech-kernel-mapping-and-k-quant-source-controls-pending-modeldevice-qualification),
  compare X1 TTS at 8/12 threads and ASR at 8/10.

  Run `#24` as a separate projection crossover measurement for decode, 2–9
  verification tokens and larger prefill tiles. Cover odd tails, SDOT/I8MM,
  prefetch, row-pool participation, grouped KV, GDN, multi-rank adapters and
  small-N Adreno.
  Require 0 ULP for exact paths and a separate profile for changed rounding.

### Accelerator kernels and power

- [ ] **#39** Check [packed Vulkan](docs/adreno.md#bonsai-arithmetic-and-placement)
  integer dot and portable paths on both families against multithreaded NEON.
  Require 0 ULP for unfused PQ2/PTQ1 by Q8_K/Q8_0, checkpoint replay and
  composite routing. Allow at most 1 ULP for documented fused `mad.f32`.
  Verify signed and mixed dot capabilities independently. Check fused
  normalization and FFN through four tokens, scratch isolation, cooperative
  matrices, divergent subgroups and packed-byte compiler workarounds.
  Use [driver traces](docs/adreno.md#performance-experiments-and-driver-controls)
  to select row tiling, short projections or OpenCL replay and scratch work.
- [ ] **#40** Compare fused attention through 512 positions with three-stage
  [decomposed attention](docs/adreno.md#decomposed-attention-candidate)
  and eight-token split-K Flash GQA-6. Preserve binary16 probability rounding
  and barriers. Measure serving latency and sustained pressure/TDR. After
  verifier parity, screen [query-row reuse](docs/adreno.md#kv-reuse-across-verifier-query-rows)
  or native `rsq4kvf` only for measured KV traffic, with separate quality gates.

## Conditional research

- [ ] **F1 — Screen [trained speculation](docs/research-register.md#speculative-decoding-kv-free-context-and-confirmed-low-roi-controls)**
  only after the verifier preserves the target distribution, improves complete
  requests and has a compatible published draft. Admit the full resource cost.
  Try scheduling or overlap only after a fixed chain saves net work and
  latency with spare capacity.

  Screen DFlash2 and `#35` embedding/head sharing only with compatible
  published Bonsai weights. Verify model, tokenizer, basis, scale, adapter,
  feature order and mask identity, atomic rollback and full two-model costs.
- [ ] **Evaluate [learned retrieval](docs/research-register.md#conditional-learned-corpus-retrieval)**
  only after frozen labels expose a relevance gap and search or indexing
  becomes a measured bottleneck. Compare Recall@k, nDCG@k, cluster balance,
  latency and complete-task cost against exact scan. Keep exact fallback.
  Use U5 for unjudged relevance and retain disagreements and denominators.
- [ ] **Design [signed update metadata](docs/research-register.md#reliability-and-distribution-references)**
  after D1. Define trusted bootstrap, key custody and rotation, expiry,
  offline behavior, rollback and freeze rejection, and recovery before
  changing the publisher or updater.

## Future Qwen MoE migration

- [ ] **On release**, authenticate one text representation, including shards,
  tensors, tokenizer and template. Resolve unsupported components before an
  [opt-in CPU run](docs/bonsai-3-launch.md#admit-a-short-cpu-text-run).
  With short context and speculation off, verify prompt IDs, masks, logits,
  forced decode and checkpoint replay against the release reference.
- [ ] **Before adoption**, compare resources, Q1/U5 quality, useful-answer
  latency, Stop, Retry and rollback to Bonsai 2.5 on X1 and X2 under the
  [launch contract](docs/model-selection.md#bonsai-3-launch-qualification).
  Gate longer contexts, MTP, vision and adapters separately. Evaluate expert
  tiering only if residency exceeds budget or traffic limits performance.
- [ ] **After CPU parity**, [screen sparse reads](docs/bonsai-3-launch.md#screen-sparse-reads)
  independently on X1 and X2. If n-gram lookups stall prefill, connect bounded
  page hints to the verified table. If verification rereads routed weights,
  group expert access within each layer and block. Require exact results and
  a whole-request gain for each change before enabling it.

## Deferred Prism migration

- [ ] Reopen [upstream conformance](docs/prism-upstream-tests.md) for a specific
  Runner dependency or unmet milestone. Verify provenance, source and backend
  inventories, numerical or API parity, geometry and performance for the
  selected migration.

## Deferred dependency experiments

- [ ] After sequential decoding and ASR acceptance, compare Earshot with RMS
  [pause selection](docs/streaming-resources.md#candidate-asr-boundary-selection).
  Preserve every sample and the 30-second recognizer limit. Measure boundary
  errors, state, cancellation and complete import cost.
- [ ] Revisit Wild only with full upstream Windows ARM64 MSVC support. Require
  PE/COFF, static CRT, debug symbols and packaging parity with bundled LLD
  plus measured link and end-to-end build gains.
- [ ] When MXC ships a ProcessContainer-only PSEC feature, compare its
  [dependency footprint](docs/dependency-audit.md), build cost and sandbox
  and Job enforcement with the current pin on both families.

## Optional agents

- [ ] After creative-chat acceptance, qualify MXC isolation for agents,
  plugins, hooks and descendants with `allowDaclMutation:false`. Test file,
  reparse, handle, child-process and network restrictions. Refuse unsandboxed
  fallback. Assess any separate-kernel VM tier independently.
- [ ] With containment verified, evaluate OpenCode, then Aider, through a
  bounded authenticated inference bridge.

[prism-llama-mtp]: https://github.com/PrismML-Eng/llama.cpp/blob/41c86f7d6d0ab27c5d0529958d7ee7aa3091309f/common/speculative.cpp#L2290-L2466
[prism-llama-mtp-graph]: https://github.com/PrismML-Eng/llama.cpp/blob/41c86f7d6d0ab27c5d0529958d7ee7aa3091309f/src/models/qwen35.cpp#L760-L926
