# Snapdragon Bonsai Runner plan

Track open decisions here. The [technical docs](docs/README.md) own the test
cases, commands and thresholds. When an item closes, remove it and record the
outcome in the [completion log](docs/completion-log.md).

Target native Windows ARM64 on Snapdragon X Elite (X1) and Snapdragon X2 Elite
Extreme (X2), including scalar and feature-disabled fallbacks. Use
[Ternary Bonsai 2.5 27B](docs/model-selection.md#default-native-model-representations)
for current serving and performance work.

## Daily-use decision order

1. **Establish the candidate.** Bind the reviewed Runner source, compiler,
   [Prism lock](config/prism-inference.lock.json) and model hashes in the
   [acceptance handoff](docs/daily-use-review.md#source-and-acceptance-handoff).
   Collect C1/L1 for the published source and R2 for Prism. Track packaged
   acceptance under R1.
2. **Prove the basic chat loop.** After C1, run A1 with standalone PQ2 on CPU,
   then verify Stop, Reload and Retry in the released app. Exercise B25-1
   recovery independently. [Application gates](#actual-model-acceptance)
3. **Prove what users get.** Check D1 on a clean install and upgrade. Verify
   automatic startup separately from the four-worker baseline, the
   [DaisyRose profiles](#daisyrose-adapter-composition) (DR-G2, DR-C1, DR-C2
   and W6) and [explicit PTQ1](#memory-and-profiles) (P2–P5).
4. **Measure before tuning.** Resolve [isolation](#isolation-transport-and-recovery),
   [runtime correctness](#runtime-and-correctness) and [quality](#quality-and-speech)
   for the selected profile. Use complete requests to choose the next
   [hardware or kernel](#hardware-selection) bottleneck. Revisit conditional
   work only when its trigger is met. Keep prior art in the
   [research catalog](docs/research-register.md#research-catalog).

Follow [delivery and CI ownership](AGENTS.md), [device budgets and power
observations](AGENTS.md#owner-device-execution-budgets), [evidence retention](docs/validation.md#evidence-retention)
and [promotion criteria](docs/validation.md#promotion-criteria). Keep local,
hosted, packaged and physical-device verdicts separate. Leave unobserved
gates pending.

## Automate qualification and review

- [ ] **Report readiness from independent evidence.** Extend the
  [native checkers](docs/validation.md#reusing-qualification-controls) for
  C1/L1/R2 first, then R1, device, desktop and quality reviews. Derive expected
  checks, arms, tolerances and allowed skips from reviewed policy. Authenticate
  the exact run, attempt, source, tools, artifacts, profile and device. Reject
  stale, missing, duplicate or conflicting evidence even on cache hits. Produce
  a read-only report of passes, failures, measured no-go outcomes, allowed
  skips and pending work. List missing inputs and owner decisions separately.
- [ ] **Automate review under U5.** Qualify each method independently under the
  [decision protocol](docs/validation.md#mechanical-and-agent-decidable-gates).
  Automate packet preparation, blinding, score validation and threshold checks
  for runtime promotion, DR-G2, weight edits and compressed KV. Use two
  qualified independent reviewers for residual judgments on actual evidence.
  Keep disagreements unresolved and replay old receipts under their original
  policy.

## Publication and qualification prerequisites

### Source and CI

- [ ] **C1 — Verify the published Runner revision.** Obtain owner-operated
  Source checks, Foundation and dependency-audit verdicts under the
  [current source contract](tools/ci/README.md#current-source-acceptance-contract).
  Check Cargo lane and feature routing, the pinned nightly, bundled LLD,
  isolated host/target outputs, static CRT, PE/PDB and process cleanup.
  Exercise cold, exact-hit and mutated inputs across build, check and shared
  planner caches, including multiline overrides and Release reuse.
- [ ] **Reconcile hosted coverage and timing.** Compare expected jobs and named
  cases with authenticated results, including orchestration with no Windows
  lane, parallel CLI/package/reference checks, merged Tools replay cases and
  both ASR jobs. Reject duplicate test executables and ambiguous or missing
  verdicts. Confirm the pinned RustSec binary checks all three locks against
  fresh advisories. Compare audit setup, Windows starts and end-to-end gate
  times on [matched images](tools/ci/README.md#hosted-build-timing).
- [ ] **L1 — Verify the Rust and PowerShell migration.** Reconcile migrated
  fixture inventories, language checks, PE closure, independent SDK, wire,
  source-ledger and Windows ABI verdicts. Check CPU packet/evaluator and P1
  schema-2 scalar-v2 replay, icons, release notices and report admission.
  Verify prebuilt sandbox, acceptance and X2 helper handoffs across cache
  hits, inherited clocks, unknown initial power, failed cleanup and replay.
  [Tooling standards](docs/validation.md#standards)
- [ ] **Close compiled regression coverage.** Match the final source to owning
  compiler, analyzer and [focused checks](docs/validation.md#focused-local-checks).
  Cover UI bounded reads, atomic settings, transcript edits, popup ownership
  and Unicode console captures. Include speech intake and deadline boundaries,
  ASR discovery, geometry and cache identity, TTS projection and sampler
  limits, shared LoRA validation and 48 kHz fallback. Check startup diagnostics,
  PE and release probes, Hexagon aliases, locked file publication, Qwen
  reference selection and the feature-gated runtime probe.
- [ ] **Verify transport changes at the public entry points.** Exercise broker
  request intake, authorization before body reads, independent byte/time caps,
  surplus input, cancellation and borrowed TCP halves on disconnect/reset.
  Cover SSE prefix forwarding on partial writes, coalescing and terminal
  framing. Compare borrowed single-line payloads with fragmented, multiline,
  mixed-ending and invalid UTF-8 events through native chat, including named
  errors and direct `memchr` scans. [Stream limits](docs/streaming-resources.md)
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
  Bind model, state, resource, quality and device results to that package.
- [ ] **Check the [single executable](docs/development-guide.md#build-a-single-executable).**
  Build from source and double-click on clean Windows ARM64 without a separate
  VC runtime or TTS DLL. Check visible launch errors, stored/deflated ZIPs,
  duplicate entries, expansion limits, launcher-prefix and final-path identity.
  Race concurrent extraction and publication, tamper with cached versions and
  cancel during copy or activation. Preserve the prior selection, remove
  unpublished stages and verify retry. Measure X1 cold launch to first frame.
- [ ] **Verify distribution provenance and notices.** Reconcile shipped bytes,
  dependencies and licenses against independent policy and primary notices.
  Resolve unexplained changes before admission. The [portable release](docs/releases.md#download-and-open)
  is unsigned. For signed distribution, verify signatures and clean-machine
  install, upgrade and rollback against the approved publisher identity.

### Setup and updates

- [ ] **D1 — Qualify [portable setup, repair and updates](docs/daily-use-review.md#portable-setup-and-update-review).**
  Exercise fresh and custom folders, automatic provisioning, interruption,
  corrupt files, disk/network/permission failures and independent speech
  retry. Run [startup and update regressions](docs/validation.md#first-run-setup-and-portable-update-regressions)
  through GUI and console paths. Verify mixed-version fallback, duplicate or
  malformed MSI/portable handoffs, receipt write failure and cleanup before
  Retry or replacement. Preserve original bytes, settings and launch options.
- [ ] **Exercise native HTTPS on real connections.** Verify Schannel trust,
  system proxies, CONNECT, address fallback and credential-free HTTPS
  redirects for setup, updates and CI baseline lookup. Test interrupted,
  ignored and unsolicited ranges, final chunk framing, stalled reads,
  cancellation and worker joins. Enforce the original deadline through
  cache hits, hashing, recovery, verified-handle copying and cleanup.
- [ ] **Qualify [release discovery and replacement](docs/releases.md#update-and-remove).**
  Check startup, 15-minute and manual requests, pagination and prerelease
  ordering, missing timestamps, validators, changed publications and shared
  cooldowns under concurrent responses. Verify background download while
  typing or generating, Later, one restart confirmation and deferred close
  without reopening. Test renamed, tampered, locked and read-only targets,
  cancelled copies and failed restarts. Preserve running bundles during cache
  pruning. Keep source and preview launches silent.

## Application and daily service

### Actual-model acceptance

- [ ] **A1 — Prove the standalone PQ2 lifecycle.** After C1, verify the
  [same-run Foundation package](docs/validation.md#actual-model-application-acceptance)
  and its mismatch controls. Run `bonsai25-pq2-no-adapter-row4` with both
  optional workloads off. Require authenticated readiness, a framed history
  response, Stop, disconnect recovery and a fresh successful owner. Check
  shutdown acknowledgments, empty Jobs and released listeners after each
  owner. Retain failed cleanup receipts and block reuse on unknown teardown.
- [ ] **Verify Stop and Retry in the released window.** Automate the
  [desktop sequence](docs/daily-use-review.md#source-and-acceptance-handoff)
  from DX12 launch and drafting during setup through send, Stop, explicit
  Reload and Retry response. Run the model-free control too. Cover pending,
  confirmed and unconfirmed teardown, alert dismissal and preserved drafts,
  history and queued prompts. Reload alone must never resend.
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
- [ ] **Exercise sustained use and pressure.** Cover full selected context
  and output, long histories, speech and memory recovery. Qualify the
  optional `bounded_history` and `stalled_consumer` cases independently.

### Startup and recovery

- [ ] **Close startup failure controls.** Verify launch-time Stop, occupied
  ports, duplicate or late pipe readiness, worker exit and revocation. Test
  memory retries and fractional expiry against the shorter inherited deadline,
  charging the larger UTC or monotonic elapsed time. Preserve the outer Job
  cleanup reserve across acknowledgment, explicit stop and drop. Check bounded
  diagnostics, root exit and pre-cleanup status through descendant cancellation.
  [Pending compiled controls](docs/evidence/daily-use-readiness.md)
- [ ] **Measure [source launch](docs/development-guide.md#contributor-source-launch).**
  Compare X1 cold and unchanged time to first frame and readiness with staged
  text/speech setup, parallel preparation and runtime/broker overlap. Check
  whole-file SHA-256, short tails, mapped/buffered fallback and one pending
  prefetch hint. On runtime, adapter or projector rejection, cancel peer
  hashing, join workers and surface the original failure.
- [ ] **Verify [long-chat recovery](docs/ui-architecture.md#long-drafts-and-context-guidance).**
  Exercise whole-turn trimming and oversized current turns across count,
  images, Unicode, escaped bytes and exact tokens. Compare incremental context
  estimates with full rescans through append, compaction and eviction. Check
  the composer ring, pending states, Start fresh and broker refusals. Align
  Runner and Prism limits end to end before raising request caps.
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
- [ ] **Verify controls under contention.** Check Settings navigation, locks,
  adapter disclosure, focus return, sidebar/drawer widths and reading and
  appearance persistence. Exercise concurrent setup, speech, model and update
  errors, Copy error (`#49`), details and Retry. Check first-frame Escape
  ownership and suppress background shortcuts while dialogs are open.
- [ ] **Preserve [conversation ownership](docs/ui-architecture.md#conversation-and-failure-semantics).**
  Switch, create, search and delete across more than 16 chats during startup,
  streaming and failure. Route activity, hidden replies and rejections to
  their owner. Preserve drafts, cursor, backward Unicode selections, exact
  queued edits and speech readiness.
- [ ] **Check branch and retry identity.** Exercise edits, Continue, same-card
  retries and interrupted-answer branches through Stop, completion races,
  recovery and eviction. Submit only committed prefixes. Regenerate verbatim
  text, image-only and video-keyframe prompts from their original bindings,
  including after the visible card has gone.
- [ ] **Verify [transcript and Find](docs/streaming-resources.md#native-chat-and-transcript).**
  Check anchors, Unicode selection, saturated results, queued navigation and
  sidebar synchronization through streaming, replacement, reflow and eviction.
  Compare cached heights and coordinates with fresh layout for oversized
  messages, images and changed Markdown tails. Cover plain-source recovery,
  cross-append matches, split CRLF, blank lines and `#50` dispatch delays.
  Measure X1 frame work.
- [ ] **Check rendered replies against fixed documents.** Verify message and
  thinking controls, all heading sizes, nested styling, lists, quotes, code,
  task lists and tables across themes and reading sizes. Preserve exact source
  for Copy, Find, export and recovery through malformed or streamed input.
  Exercise offline SVG rendering, bounded texture reuse, Lightbox and PNG/SVG
  export. Keep external references inert and rejected content readable.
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
- [ ] **Require evidence for ZwZ2 readiness.** In the [Rust checker](tools/bonsai/src/lora_diff_audit/readiness/zwz2_gates.rs),
  prevent `x1Verified: true` alone from passing the resource gate. Require a
  verified `x1DiscoveryReceipt` for new decisions. Test missing, wrong-device,
  unresolved and failed-cleanup receipts with the other gates passing.
- [ ] **Decide whether to enable [ZwZ2](config/zwz2-mmproj.lock.json).** Use
  the current pinned Prism package for the [projector screen](docs/daisyrose-composition.md#zwz2-vision-donor-screen).
  Check the [X2 baseline](docs/evidence/zwz2-pq2-x2-tiled-discovery.json)
  for comparability before `DiscoveryZwz2` and `CompareDiscovery`. Require
  X2 paired held-out wins with and without DaisyRose under blinded U5 review
  and X1 discovery, throughput and resource evidence. Admit a six-request arm
  only if it fits the declared time and memory limits. Keep the default off
  until all seven gates yield `defaultMayFlip: true`.

### Native application improvements

- [ ] **Check [long-draft editing](docs/ui-architecture.md#candidate-native-improvements) on X1.**
  Exercise changed spans, empty and Unicode replacements, source insertion,
  IME, cursor restoration and bounded undo/redo. Verify oversized paste rolls
  back atomically without undoing earlier successful edits in the same frame.
  Measure keystroke-to-frame latency.
- [ ] **Qualify native branch comparison in CI and on desktop.** Cancel inside
  long Unicode spans. Reject acceptance after composer or history-prefix edits,
  retain valid prefixes on append and require explicit replacement.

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
- [ ] Run `log-capture-v1` separately. Verify the 16 MiB per-stream cap, flood,
  read/write failure, panic, tail drain and file release within the deadline.
  Test exhaustion and owner loss across scratch and PSEC temp (64 MiB and
  1,024 entries combined), including credential and diagnostic cleanup.
- [ ] Verify host file and ancestor guards outlive contained readers. Reject
  nested rename, deletion and reparse races while allowing sibling publication.
- [ ] Test [broker admission and recovery](docs/broker-policy.md) under queue
  pressure and stalled consumers. Check complete 429 replies, bounded drains and
  explicit resend. Cover `#8` queue abandonment, scheduling and 50 ms UI connect
  slices in CI. Exercise disconnect and Stop during long prefill without
  imposing a generation deadline.
- [ ] Check canonical count, generation and warm request bytes across broker
  pipes and direct Prism intake. Cover compact, escaped and padded prompts,
  split and coalesced frames, 64 KiB writes with a short fourth frame,
  length errors, deadlines, backpressure, buffer reuse, flush and reset.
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
- [ ] Bound recovery attempts after load, allocation and backend failure.
  Preserve the workspace and profile. Prevent restart loops and automatic
  cloud fallback.

### Durable qualification evidence

- [ ] Deploy [`evidence-archive`](tools/bonsai/README.md#evidence-archive) to
  durable owner storage. Check typed, credential-free selections against
  [consumer inventories](docs/validation.md#evidence-retention) and seal
  required bytes before artifact expiry.
  Keep the gate pending if required replay bytes cannot be retained safely.
  Qualify CLI and analyzer checks, packaged rejection replay, ambiguous input,
  slash-form UNC paths and tampering in CI.
- [ ] Before retiring scorers, automate [offline replay](docs/validation.md#historical-scorer-replay)
  without the original runner. Restore a real packet per consumer using the
  separate manifest digest. Verify evaluator and inputs, reproduce the verdict
  on the producing revision and reject changed inputs. Preserve independent
  current-source X1/X2 replay.

## Runtime and correctness

- [ ] **R2 — Verify Prism Foundation against the pinned workspace.** Reconcile
  every crate and lane with the reviewed source. Require strict Release
  Clippy, rustdoc, builds, tests and independent [reference checks](docs/prism-upstream-tests.md)
  with the pinned compiler. Verify scheduling, source/Hexagon cache hits and
  mutations on matched images with independent package, ABI and SDK verdicts.
  Require independent justification and counterexamples for coverage changes.
  Verify both mapped and buffered reads across 4 GiB in the sparse GGUF
  fixture, including truncation rejection.
- [ ] Retain Prism receipts for HTTP and worker token counts, adapter readiness,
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
- [ ] Compare 8/16/32/64-token CPU prefill, `wy-f32`, spin-then-park workers,
  grouped packed KV and resident Hexagon decode on X1/X2. Verify admission,
  scratch, fallback and complete-request benefit. Require 0 ULP for six-head
  and paired-token score/value reuse. Extend tiles or online softmax only for
  a measured gap at the selected context.
- [ ] Qualify [latest-prefix reuse](docs/native-rust-engine.md#latest-prefix-reuse)
  across service, broker and UI, then `prompt-end-and-latest` with 1–8 saved
  checkpoints and a byte limit. Compare edits and switches with fresh execution,
  including incomplete saves, regeneration, scale changes and faults.
  Measure RAM and multi-turn first-token latency. After reuse and tiled parity,
  use [split and resume](docs/inference-algorithms.md#split-and-resume-prefill-checkpoints)
  to decide whether interior checkpoint exports reduce first-token latency.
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
- [ ] Screen DFlash2 and `#35` embedding/head sharing only with compatible
  published Bonsai weights. Verify model, tokenizer, basis, scale, adapter,
  feature order and mask identity, atomic rollback and full two-model costs.
- [ ] For selected [cache and transfer paths](docs/inference-algorithms.md#cache-batch-and-transfer-planning),
  verify page identity, single ownership, queue bounds and terminal completion
  before reuse, including cancellation. Check whole-request benefit.
- [ ] Consider factor recovery or `#37` delayed updates only for measured
  state-copy costs. Checkpoint pending inputs, cursors and materialization
  state. Require
  a [T15 Crouzeix bound](docs/open-math-conjectures.md#gated-deltanet-non-normal-stability-and-recurrent-state-capacity)
  before implementing a truncated Neumann approximation to a GDN inverse.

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
- [ ] Verify `bonsai-audio` [loudness and true peak](docs/performance-expectations.md#q4-speech-resource-comparison)
  against BS.1770-4 / EBU R128 controls, including PCM16 rounding and ceilings.
  Keep matched listening copies traceable to the original numerical samples.
- [ ] Test chat, warm TTS and ASR alone and overlapping. Exercise 30-second
  leases, idle monitoring, Stop and wake against frozen input-to-frame,
  stall, idle-work, thread, memory, temperature and throttling limits.
- [ ] Qualify [shared Talker/CodePredictor scratch](docs/streaming-resources.md#native-speech-generation-and-streaming)
  in Release analysis, linking and workspace CI. Check literal Q8/Q4 and
  adapter outputs, poisoned storage, width changes, allocation reuse, failures,
  cancellation and unwind. Measure capacity through callbacks and warm utterances
  alongside X1/X2 complete-request latency and process memory.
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
  fallback, Stop, deletion and opt-out during background replies.
- [ ] After creative-chat acceptance, test persistent instructions and keyword
  cards with pinned-first ordering, Unicode triggers and explicit canon changes.
  Check inclusion reasons, control-token exclusion and exact broker/Context Ring
  counts at appendix and blank-line boundaries. Verify branch ownership,
  DPAPI persistence, opt-out and draft recovery. Require Q1 scene continuity
  and bounded total cost before expanding beyond deterministic matching.

### Direct LoRA weight editing

W8 leads [direct-edit research](docs/weight-space-programming.md#direct-edit-evaluation-contract).
Qualify the local W2 selection independently. For W8.4 and W9, first
[diagnose a specific failure](docs/weight-space-programming.md#practical-investigation-order)
and compare ordinary controls and constant steering at the same site.

- [ ] Close outstanding Tools, native UI, Release and analyzer checks from the
  [integration attempts](docs/completion-log.md) on pinned toolchains. Cover
  tokenizer, FFN, W1 scoring, DR-G2 admission, stacking, saved launch choices
  and both speech edits. Before W2 or ASR intake, pin each executable in a
  revision-specific location so another build cannot replace it.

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
- [ ] **W5 — Decide the candidate under [W1](docs/weight-space-programming.md#w1-accuracy-latency-and-memory-gates).**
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
  Verify sparse dispatch, mixed ranks, three extra slots, duplicate
  rejection, explicit primary or absence, compacted FFN and state invalidation.
  Bind packaged promotion to W3/W5 and standard profile acceptance.
- [ ] **W9 — Qualify opt-in [residual steering](docs/residual-steering.md).**
  Verify pinned capture, v2 extraction, 1–4 directions, norm preservation,
  threshold and withdrawal controls, activation and digest changes through
  packaged UI and broker on CPU and separately Adreno. Require hosted checks
  and an AC X2 trial with at least 16 GiB free RAM for exact zero bypass,
  full rollback, DaisyRose and separate NariQ composition and DR-G2 quality.
  Keep steering off by default. Reserve sub-10 MiB LoRAs for unresolved defects.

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
  in one bounded source session per selected profile.
- [ ] Rank creative, daily, long-context and battery profiles using
  [frozen policy](docs/hardware-capabilities.md#automatic-profile-selection)
  for full-request memory, energy, latency, responsiveness and thermal limits.
- [ ] **NQ-1 — Qualify [NariQ](docs/model-selection.md#opt-in-qwen38-27b-nariq-trellis-representations)**
  on opt-in native CPU at 2.0, 2.5 and 3.0 bpw. Verify text-only admission,
  placement rejection and cache/adapter isolation. Compare Q1 quality, RAM
  and throughput with PQ2 on X1/X2.
- [ ] Qualify the development Qwen service only with explicit selection,
  18 GiB runtime and 4 GiB host reserve.
- [ ] **B25-2 — Admit the [reserved PQ2 MTP pair](tools/bonsai/README.md#bonsai-25-mtp-intake).**
  Verify both lengths before hashes, shared payloads and `blk.64` layouts.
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
  mappings only once, after verifying residency and recovery under `#15`–`#18`
  and `#41`.
- [ ] Compare [scratch capacity](docs/cpu-kernels.md#current-source-comparison-admission)
  with process and Job peaks. Verify packed-attention score reuse across
  serial heads per worker, including failure, adapters, cancellation, state
  and latency. Keep charges until usable savings are measured. Investigate
  remaining heap churn only if unexplained by capacity. Compare typed reuse
  and an arena only for a measured common lifetime including worker joins.
- [ ] After M1/M2, test [warm KV headroom](docs/swift-memory.md#warm-kv-headroom-measurement)
  across reuse, divergence, Stop and Retry. Admit incremental commit within
  the launch cap only if the margin survives pressure and rollback.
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
- [ ] **U1 — Freeze [calibration groups](tools/bonsai/README.md#bonsai-25-calibration-manifest).**
  Independently verify rendered tokens, template, positions, effort, basis,
  profile, category and history coverage. Reject fit/development/held-out
  leakage, including normalized duplicates and unresolved semantic overlap.
  After daily-use acceptance, capture one bounded adapter-free PQ2 teacher
  workload for a selected consumer using the unchanged Bonsai 2.5 graph.
- [ ] **U2 — Allocate by measured sensitivity.** Qualify schema-2 `ffn-plan`
  on U1 splits. Use W8.1 to measure branch error, logits and prefix drift by
  site and tensor role. In CI compare exact MCKP with uniform and magnitude
  controls under fixed net RAM and work limits. Freeze selection on development
  data and test multi-site composition under W8.4 only for passing sites.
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
  domain failures and truncation separately from numerical drift.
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
- [ ] Qualify packed attention, scalar/NEON parity, discovery, exact checkpoints,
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
  without the selected changes.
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
  while admitting only the final integrated source. Include scalar-bit and
  failure/retry controls, scoped PQ2 and Q8 maxima,
  packed-KV scans/rotation/normalization/softmax, temporal GDN deltas,
  LoRA prefill and ordered sampling. Include the [integrated PQ2 decode and prefill candidate](docs/cpu-kernels.md#integrated-pq2-decode-and-prefill-candidate).
  Collect strict native Release Clippy on the corrected combined source, hosted
  controls, and independent fallback execution. Cover SDOT and I8MM, Q8_0
  scale lanes, K4/V4 strips and rotations, provisional GDN, finite windows,
  private vocabulary row reuse and wide top-k selection.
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
  head's compact argmax for the attested `top_k: 1` subset. Verify the
  Runner broker admits the explicit request only
  on a worker advertising the capability. Verify exact ties, subnormals,
  nonfinite handling, RNG, checkpoint reuse, cancellation and full-logit fallback.
  Qualify the opt-in Prism `--vulkan-compact-sampled-top-k` candidate for
  `k=2..20` and its full-logit fallbacks. Bind the broker-only option to
  authenticated readiness and the exact allowlisted runtime release. Run
  the owning parser, readiness and canonical-request regressions.
  Qualify the exact physical request and readiness rejection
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
  share storage. Verify disjoint descriptor slots and pre-recording geometry
  rejection, two-owner physical replay and fused convolution/GDN lifecycle
  at every accepted prefix, independently derived raw history, divergent
  replay and neighboring owner bits. Qualify the independent X1 fixture
  using the applicable controls from the
  [bounded X2 replay workload](docs/evidence/adreno-x2-replay-2026-12-04.md).
  Integrate and qualify the indexed path in the graph/serving lifecycle before
  promotion. Qualify direct KV checkpoint delta readback and recurrent matrix
  capture across append, divergence and failure. Qualify Prism's
  opt-in gate calculation per value head/token
  in the fused Conv1D/SiLU/L2 epilogue (`aa7d18d`) against the separate gate
  launch. Verify
  bit parity for the alpha/beta outputs and complete rollback across exp/log
  and divide lowering on X1/X2. Preserve independent owners and exact
  checkpoint bytes. Keep BF16 state under its separate numerical gate.
  Qualify actual-model placement and verifier parity and physical X1.
  After those gates, screen native `rsq4kvf` tile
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
  decode, resources, objective and Q1/U5 blinded agent rubric quality scores,
  and the [responsiveness and thermal controls](docs/validation.md#mechanical-and-agent-decidable-gates).
  Charge startup, transfers, RPC and synchronization; require the
  [promotion benefit](docs/validation.md#promotion-criteria) and eligible
  matched power conditions.
- [ ] **NPU-6 — Qualify the explicit application profile.** Release/pin supported
  Rust helpers and signed kernels; verify broker/launcher placement/readiness,
  authentication/counting/one-slot/cancellation, child-only environment, override
  rejection and isolation beyond one Job. Cover clean install, absent/changed
  drivers/runtime, upgrades, pressure and Bonsai 2.5 PQ2 CPU rollback.
- [ ] **NPU-7 — Derive scoped release verdicts for authorized promotion.** Score all
  correctness, adapter, lifecycle, resource, quality, benefit, packaging/isolation
  and rollback gates against one settled source/release/device tuple. Automate
  exact signed-artifact, loaded-DSP and placement checks, independent oracle
  replay, state/lifetime/teardown checks and eligible benefit scoring. Bind
  independent numerical checks, qualified blinded agent rubric score records and
  measured responsiveness/thermal verdicts; retain supported subsets and no-go cases.
  Require all applicable verdicts before requesting authorized promotion.
  Requalify after relevant identity changes.
- [ ] **NPU-8 — Qualify later expansion separately.** Add common-evidence
  request-boundary CPU/GPU/NPU selection only after backend/resource/fallback
  acceptance. Qualify HMX, PTQ1, X1 and Adreno independently of an explicit X2
  partial-HVX profile. Qualify `StartupProjection` optional
  `htp_abi_version`/`cooperative_matrix` reporting.

Run sustained qualification under NPU-5 or the applicable Adreno gate only when
setup, every arm, power observations, cleanup and retention fit the original
allowance. Keep conditional Hexagon NPU, Adreno GPU, async storage lifetime and
DCVS/power-scaling gates (`#39`–`#44`) deferred until predeclared workload evidence
supports reopening them under the applicable promotion gate.

## Conditional upstream screening

Qualify and pursue the applicable candidates in the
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
  and `"SB2HQ2C1"` `NativeQ2ArenaCache`, plus schema-compatible parallel chunked
  SHA-256 verification and `bonsai-tools chunk-manifest`. Before a
  new approved workload, verify the exact PQ2, PTQ1 and projector input paths,
  the existing output parent and the supervisor working directory.
  Qualify the focused input/output path regression in the owning compiled lane.
  Bind each generated manifest to its existing whole-file identity before
  enabling the parallel path in the Bonsai 2.5 lock. Hosted CI,
  full-byte launch hashing verification across all cold/warm paths, and X1
  Oryon device qualification remain open under
  [mapping and startup](docs/swift-memory.md#mapping-and-startup).
- [ ] **#18 — Owned tensor-range mapping, Job-commit credit and host/NPU
  deduplication.** Qualify whole-file read-only `MapViewOfFile` (`>= 4 MiB` `MappedSlice`
  tensor views and `Qwen35::release_executor_resident_host_weights` /
  `TensorBytes::release_mapped`, inward page-aligned `VirtualUnlock` working-set retirement via
  `MappedSlice::retire_working_set`) plus `bonsai-cpu-policy`
  `BonsaiWeightPacking`, `evictable_mapped_weight_bytes`,
  `HEXAGON_RESIDENT_PQ2_HOST_DEDUP_BYTES` (`2,888,663,040`),
  `private_job_commit_with_mapped_credit`, opt-in `BonsaiExecutionShape` /
  `bonsai-chat` `window/context_capacity.rs` live footprint diagnostics and
  default `--admission-policy calibrated-cow` admission.
  Qualify selective tensor-range mapping, M1–M3 Job-commit verification,
  physical-RAM watchdog checks and explicit NPU-fault recovery.

#### CPU kernel tuning

- [ ] **#23 — Weight-stationary multirow decode.** Evaluate reusing quantized
  activation blocks across multiple output rows on X1/X2, measuring register
  pressure and L1/L2 cache behavior while preserving per-block reduction order.
  Include the post-0.1.53 Prism CPU decode changes in the next matched-power
  standalone Bonsai 2.5 PQ2 comparison. Use the same worker count, cache
  format, model, prompt and output length in both arms. Record warm tokens/s
  and complete-reply latency. Qualify parity, throughput and power for
  the 16-row PQ2/Q8_0/PTQ1 SIMD tiles, 2/3/6-head grouped GQA, F16-packed
  4-head decode, zero-allocation spin-then-park row pool, 2-bit sign-table LUT,
  Q1_0/Q2_0 and odd-128 PQ2 SDOT/I8MM kernels, multi-head RMS norm/RoPE
  and 64-token COW reservation. Include partial-executor CPU sibling dispatch,
  X1/X2 row-worker admission (1/4/8/12, default 8), prefill tile sizes (8/16/32),
  suffix speculation (draft sizes 1–8), and tiled vision encoder and image
  preprocessing (parallel normalization, resize, RGBA/BGRX).
  Qualify speech separately: TTS four-row Q8_0/Q4_K/Q6_K tiles and X1
  8/12-thread choices; ASR non-FMA 1x4/4x8 F32/Q8_0 tiles, four-frame
  FFT, batched encoder/causal prefill and X1 8/10-thread choices.
- [ ] **#24 — Token-count projection crossover tuning.** Benchmark separate 1-token
  decode, short verification block (`2`–`9`) and larger prefill tile crossovers with
  odd-tail retention, keeping any rounding change behind an explicit profile gate.
  Include full-K spill-free PQ2 2–7-token and tail kernels, PTQ1 tiles and
  16-row sibling decode, Q8_0 16/8/4/1-row SDOT, L1 prefetch, grouped
  KV reuse, PQ2/PTQ1/Q8_0 8x8 and 8–32-token prefill, four-way NEON
  multi-rank adapters, caller-participating row pool, six-head/two-key GQA,
  2D prefill, spill-free GDN paired dot/state updates (2x4) and four-row
  fused state-only carry flush. Qualify 0-ULP paths and compare I8MM and
  Adreno small-N MCR GEMV/8-token Flash GQA-6 crossovers.

#### Adreno Vulkan, Hexagon NPU and power policy

- [ ] **#39 — Native packed Vulkan (`PQ2`/`PTQ1` / integer-dot) kernels.**
  Qualify `bonsai-adreno-vulkan` SPIR-V 1.6/Vulkan 1.3 core `OpSDot`
  and portable fallback; require `0 ULP` on `PQ2 x Q8_K fused=false`,
  `PQ2 x Q8_0`, `PTQ1 x Q8_0`, `PTQ1 x Q8_K`, `Qwen35` decode/checkpoint/rollback, and
  `CompositeProjectionExecutor`; enforce documented `<= 1 ULP` Adreno
  `mad.f32` behavior for `fused=true` `GLSL_FMA`. Verify fused
  `ADD + RMS_NORM + Hadamard(1024) + Quant(Q8K_4plane|Q8_0)`
  decode kernels (`tokens <= 4`), `validate_state_and_scratch_isolation`, and fused
  `PQ2_0`/`PTQ1_0` `ffn_gate + ffn_up + SwiGLU` decode/`4tok` kernels (`tokens <= 4`),
  through owning CI and live hardware parity including
  `live_fused_ffn_gate_up_swiglu_decode_and_4tok_parity`. Qualify
  `VK_KHR_cooperative_matrix` / Vulkan Memory
  Model capability probing, `DeviceLutBuffer`, `sdot_tmp_vars` X2 erratum copy,
  `pack_b_f16_coopmat`, `pq2_q8k_gemm_coopmat_f16`, `pq2_q8k_verify_mcr_gemv`,
  `soft_max_short_f32`, `sum_rows_short_f32`, and
  `gdn_scan_batched_4row_d128_vec4_replay_f32_with_subgroup` with Runner
  `StartupProjection::cooperative_matrix`. Obtain X1-85 physical verdicts,
  pinned lock promotion and production multi-thread NEON complete-request
  comparisons under [Adreno](docs/adreno.md).
- [ ] **#40 — Resource-pressure fused versus decomposed GPU attention.** Resource-planned
  fused (`total_seq <= 512`) and 3-stage decomposed/pipelined SPIR-V 1.6 kernels with
  QGLC-safe binary16 probability rounding, explicit barriers and multi-token
  Flash GQA-6 verify (eight-token split-K + combine): qualify owning CI,
  X1-85, complete serving latency vs CPU and sustained TDR/pressure.
- [ ] **#41 — Hexagon `PQ2`/`PTQ1` tile packing, VTCM sizing and IOVA placement.**
  Tailor host repacking and mapping placement to actual queried VTCM capacity and
  active Bonsai 2.5 `PQ2`/`PTQ1` layouts under [Hexagon](docs/hexagon.md).
  Qualify lossless PTQ1 transcoding, VTCM-aware multi-arena placement,
  `supports_f32` executor admission, host-weight release and resident rebinding
  when CPU prefill is disabled, release-gated `--hexagon-arena-cache` forwarding,
  word-packed LUT/cold PQ2 packing and 4 MiB buffered fail-closed SHA-256
  `SB2HQ2C1` cache I/O. Verify HTP library discovery, DSP domain URIs,
  map retries, arena lifetime/alignment (4096/128), ABI identity,
  Rudin-Shapiro signs, VRMPY tile packing, warmup fallback and 0–500 ms
  completion polling on physical X1/X2.
  Screen lossless ARM64 NEON bit transposition on the current cold PQ2 packer
  against its scalar bytes and existing parallel/cache paths. Include scale
  bits, padding, partial tiles, shape fallback and readiness on a cold miss.
  See [PrismML HTP repacking][prism-llama-htp-repack].
- [ ] **#42 — Pipelined DMA, HVX preparation and HMX chunkwise GDN.** Screen
  [arithmetic-preserving DMA overlap](tools/hexagon/packed-projection.md#dma-overlap-preparation)
  first after signed X1/X2 placement under NPU-3 through NPU-5 and `#43`. Gate HMX FP16
  GDN intermediates under a separate numerical profile with a small-token
  CPU/HVX fallback. Require a `T15` Crouzeix
  [numerical-range error certificate](docs/open-math-conjectures.md#gated-deltanet-non-normal-stability-and-recurrent-state-capacity)
  for any truncated-Neumann chunkwise approximation. Verify its conservative
  bound reproducibly against the declared tolerance before admitting the
  approximation. Qualify ABI parameter builders `HtpHmxW8A8Params`
  and `HtpGdnKernelParams` on physical devices.
  For v81 X2, compare double-buffered packed DMA prefetch, HVX unpack, HMX
  compute and store, including fill/drain, tail tiles and scratch reservation.
  Retain original PQ2/PTQ1 arithmetic and admit any FP16 HMX path under its
  separate numerical profile. See [PrismML's X2 HMX pipeline][prism-llama-htp-hmx].
- [ ] **#43 — Device-side explicit async storage fences.** Extend implicit-storage
  dependency tracking and terminal-completion transfer batching to Adreno/Hexagon
  async arenas. Qualify mapped arena lifetime guards and completion polling,
  checked Adreno copy ranges, queue-completion-gated mapped access and release,
  separate graph staging banks and aligned F32 DMA32 strides. Extend range batching to admitted signed
  asynchronous transfers and qualify large offsets, aliasing, partial
  submission, timeout and cancellation with device-specific lifetime accounting.
- [ ] **#44 — Sustained versus burst accelerator DCVS/HMX power policy.** Compare
  sustained versus burst clock/power modes on X1/X2 using complete-answer latency,
  eligible energy observations, charge delta (not an energy estimate), and
  measured thermal/fan/throttling and responsiveness limits across complete
  requests. Retain unavailable sensors and
  resulting unqualified claims explicitly.
  Qualify hybrid FastRPC completion polling (`--hexagon-poll-ms <0..=500>`)
  in the matched-power X1/X2 workload.

## Conditional research

- [ ] **F1 — Screen [trained speculation](docs/research-register.md#speculative-decoding-kv-free-context-and-confirmed-low-roi-controls)**
  only after the verifier preserves the target distribution, improves complete
  requests and has a compatible published draft. Admit the full resource cost.
  Try scheduling or overlap only after a fixed chain saves net work and
  latency with spare capacity.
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

- [ ] **Before Bonsai 3 ships**, collect the [model-free ARM64 results](docs/bonsai-3-launch.md#prepare-before-the-release).
  Cover Prism `qwen4_` graph and tokenizer cases for prompt IDs, n-gram rows,
  prefill, decode and replay, plus the remaining Runner split GGUF rejections.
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
