# Snapdragon Bonsai Runner TODO

This is the single backlog. [Technical docs](docs/README.md) own behavior,
contracts, commands and required evidence. Delete completed items and their
completion notes instead of marking them done or applying strikethrough.

Target native Windows ARM64 on **Snapdragon X Elite** (X1) and
**Snapdragon X2 Elite Extreme** (X2). Every hardware, kernel and deferred research
item below must serve those profiles. Qualify scalar and feature-disabled
fallbacks on ARM64; other CPU/GPU families and their platform-specific kernels
are outside this backlog. Prior-art references may supply general principles,
without adding another hardware target or qualification obligation.

Prioritize native daily use, then correctness, isolation, creative quality and
comfort, then measured optimization. Task IDs identify related work across docs.

The active native model family is [Ternary Bonsai 2.5 27B](docs/model-selection.md#native-default-ternary-bonsai-25-27b-representations).
Qualify explicit PQ2 and PTQ1 separately from automatic weight selection. Use
adapter-free PQ2 as an independent baseline and qualify the locally verified
DaisyRose PQ2 composition separately. Original Swift Bonsai 2 PQ2 is reserved
for historical assessment and offline research. Bind historical native Swift
and rank-one Orca evidence to its producing revision, weights and invocation.
Names such as `swift_model_check` and `SwiftExecutionShape` still identify
current code.
Follow [delivery ownership](docs/development-guide.md#implementation-delivery),
[execution budgets](docs/validation.md) and
[promotion criteria](docs/validation.md#promotion-criteria). Local checks leave
hosted, device and human acceptance pending; push authorization and CI ownership
follow [AGENTS.md](AGENTS.md).

The [repository research catalog](docs/research-register.md#research-catalog)
records candidate sources, overlap and reuse limits. Its references are not
installed dependencies or qualified improvements; the scoped tasks below own
adoption decisions without displacing native daily-use acceptance.

## Immediate next steps from upstream research

Start with the CPU wait comparison design and R3 fault fixtures. Prepare the
other candidates as their prerequisites clear. Existing publication, daily-use
and backend acceptance gates apply. Use prebuilt source-bound helpers for
owner-device work. Predeclare the aggregate allowance for setup, all arms,
power observations, teardown and evidence retention. Record power before and
after the workload and each comparison arm. Require matched power for
performance qualification and retain losing outcomes.

1. [ ] **Compare contention-aware CPU worker waits.** Hold worker count, graph,
   model, cache and adapter fixed. Compare the current spin-then-park policy
   with an earlier bounded park on X1 and X2, both quiet and under representative
   speech/UI contention. Measure throughput, p95 token gaps, Stop latency and
   idle CPU. Verify wakeup, shutdown and complete-state parity before changing the
   default. Attribute shared task-claim overhead before changing task granularity.
   If projection bandwidth is limiting, compare current `PRFM` against disabled
   prefetch with identical arithmetic under `#24`'s existing screen. [CPU kernels](#cpu-kernels),
   [llm.asm wait policy](https://github.com/alesha-pro/llm.asm/commit/66c4ed50addcb0c090539305ff7f2d3ae48a274c),
   [AArch64 wait and prefetch results](https://github.com/jpr5/llm.asm/blob/main/aarch64/DESIGN.md),
   [vLLM Arm synchronization](https://github.com/vllm-project/vllm-project.github.io/blob/main/_posts/2026-07-29-optimizing-vllm-on-arm-cpus.md#synchronization-at-high-core-counts).
2. [ ] **Export exact prefix checkpoints inside prefill tiles.** Attribute the
   current split-and-resume cost at latest-prefix and sparse checkpoint stops.
   After the existing reuse and tiled-prefill gates, prototype export where a stop
   cuts a useful tile. Publish only after every recurrent layer's GDN state, full
   convolution window and matching KV are complete at the same token boundary.
   Preserve state-only interior stops and the split path as a fallback. Check
   restored state and continuation logits against fresh recomputation. Compare
   prefill/TTFT and retained backing allocation bytes, including convolution
   window copies, against split-and-resume. [Runtime and correctness](#runtime-and-correctness),
   [vLLM #60050](https://github.com/vllm-project/vllm/pull/60050),
   [Ollama #19913](https://github.com/ollama/ollama/pull/19913),
   [Ollama #19881](https://github.com/ollama/ollama/pull/19881).
3. [ ] **Add transactional restore and cache-hit regressions under R3.** For
   paired target/draft restore, fail the draft restore after the target restore
   succeeds. Require the previous checkpoint bytes and committed state to
   survive without partial publication. Delay the final Adreno/Hexagon
   transfer and inject cancellation or failure before completion. Require
   consuming work to wait and revoked buffers to stay owned until terminal
   completion or supervised exit. For supported reasoning and tool-history
   edits, compare actual rendered token IDs before admitting reuse and check
   reused continuation logits and full KV/GDN/convolution state against fresh
   computation. Attribute empty-state and closed-state copy traffic on reuse
   and session switches before removing any copies. [Runtime and correctness](#runtime-and-correctness),
   [llama.cpp #32828](https://github.com/ggml-org/llama.cpp/pull/32828),
   [SGLang #44220](https://github.com/sgl-project/sglang/pull/44220),
   [llm.asm #12](https://github.com/alesha-pro/llm.asm/issues/12),
   [LiteRT-LM #4406](https://github.com/google-ai-edge/LiteRT-LM/issues/4406).
4. [ ] **Choose short suffix verifier widths by full-cycle cost.** After
   fixed-width sampled verification and folded replay pass parity, extend the
   existing break-even gate with acceptance through each position and measured
   proposal, verification, replay and flush costs. Compare bounded adaptive
   widths against fixed widths and serial decode at short and long contexts, on
   adapter-free creative prose and DaisyRose coding/copying separately. Verify
   exact sampler/RNG progression, complete state, Stop and checkpoint behavior
   before enablement. Keep learned-drafter work behind compatible weights and
   separate qualification. [Speculative replay contract](docs/inference-algorithms.md#speculative-suffix-replay-folding-and-adaptive-gating),
   [vLLM #60339](https://github.com/vllm-project/vllm/pull/60339).
5. [ ] **Overlap Hexagon DMA with unchanged arithmetic.** After supported
   signed execution and placement are established, screen preissued next-tile
   transfers within the actual VTCM and mapping limits of the selected X1/X2
   route. Use bounded staging buffers and explicit completion before consuming
   a tile, reusing storage or publishing state. Verify complete-state and
   adapter parity, teardown and whole-request benefit under NPU-3 through NPU-5
   and `#42`–`#43`. Treat W8A8, hybrid FP16 exception paths and online FWHT as
   separate numerical candidates with long-context retrieval and continuation
   gates. [Hexagon NPU](#hexagon-npu),
   [llama.cpp #32582](https://github.com/ggml-org/llama.cpp/pull/32582),
   [llama.cpp #33347](https://github.com/ggml-org/llama.cpp/pull/33347).
6. [ ] **Reuse Adreno K/V tiles across verifier queries.** After the native
   Vulkan and sampled-verifier gates, prototype sharing a loaded tile across
   2–8 query rows and up to Bonsai's six query heads per KV head if K/V traffic
   limits performance. Preserve causal masks, current-token F32 and binary16
   probability rounding. Control split count and reduction order in comparisons
   with `#40`, then check sampled parity and complete-cycle latency independently
   on X1-85 and X2-90. Consider short-block packed projections under `#24` and
   `#39` only if projection remains a measured cost after the existing paths.
   [Adreno Vulkan](#adreno-vulkan),
   [llama.cpp #30190](https://github.com/ggml-org/llama.cpp/pull/30190),
   [llama.cpp #31694](https://github.com/ggml-org/llama.cpp/pull/31694).
7. [ ] **Measure usable warm KV headroom after M1/M2.** Compare conservative
   charges with cold-load and warmed Job commit and physical memory under reuse,
   divergence, Stop and Retry. Keep hard limits and workspace, checkpoint and
   rollback margins. If material headroom remains, evaluate address-space
   reservation with incremental commit within the fixed per-launch context cap.
   Measure usable capacity and p95 complete-request latency under pressure
   before changing launch admission. [Native context expansion](#native-context-expansion-roadmap),
   [vLLM #56492](https://github.com/vllm-project/vllm/pull/56492).
8. [ ] **Screen K4/V2 for a low-RAM profile.** After K1, K4/V3 and the scoped
   long-context K4/V4 gates, test affine 2-bit values with the existing K4 keys
   only if measured V-cache storage still limits useful context. Compare with
   native K4/V4 and K4/V3 at the same occupied context and charge scales,
   scratch, checkpoint peaks and total Job commit. Require held-out retrieval,
   instructions and prose, adapter and complete-state restore, and end-to-end
   latency on X1/X2. Keep codec identity explicit. [Native context expansion](#native-context-expansion-roadmap),
   [PrismML llama.cpp #428](https://github.com/PrismML-Eng/llama.cpp/pull/428),
   [llama.cpp draft #33243](https://github.com/ggml-org/llama.cpp/pull/33243).

## Publication and qualification prerequisites

- [ ] **L1 — Qualify the Rust/PowerShell tooling migration.** Have the owner
  qualify published source in Source checks/Foundation, migrated fixture
  inventories, exact native helper/cache handoffs and separate SDK/ABI controls.
  Include native CPU packet/evaluator and retained scalar replay identities;
  SDK, wire, Windows ABI and source-ledger controls; Rust icon,
  release/publication and notice tools; native report/fixture admission; and
  prebuilt sandbox, acceptance and X2 owner clock/power/teardown handoffs.
  Preserve missing pre-bootstrap power as unknown and qualify exact cache hits,
  original aggregate deadlines, losing/no-go retention and independent replay.
  Include the expanded language guard and native PE closure. Hosted and actual-system
  acceptance remain pending until their owning checks run.
  Public reconstruction and replay retain P1's schema-2 scalar-v2 identity.
- [ ] **C1 — Qualify current CI source.** Require owner-operated Source checks,
  Foundation and dependency-audit acceptance for the published startup,
  staged-index, ASR/UI fixture, workflow-consolidation and dependency corrections,
  syntax/selector guards, portable and planner compiler-cache recovery, portable
  environment fixtures and separate hosted/device scheduling. Qualify
  producer/check overlap, TTS-only routing, complete lane cache-input closure,
  separate build/check snapshots, coordinator-only fast bootstrap and exact-source
  Foundation acceptance before release. Verify cache hits and rejection of invalid
  artifacts. Verify that source builds use the checked ARM64 flags, retain static
  CRT and reuse receipts for unchanged inputs. Compare cold, unchanged and edited
  production builds on matching hosted images using [build timing](tools/ci/README.md#hosted-build-timing),
  including cache transfer and storage costs. Measure ASR build timings with
  Cargo and keep qualification-only modules out of ordinary service builds.
  Preserve every selected analyzer, test, reference and integration verdict and
  keep O3 Release builds non-incremental. Include fresh
  advisory/yank checks for both Runner lockfiles and the exact distributed Prism
  lockfile. Replay the pinned SDK archive with the patched tar parser and Unicode
  16 collision checks. Verify
  cold/hit/input-change paths, failed-regression recovery and independent push handoffs.
  Verify per-test timing reports, shared UI font discovery, native process-tree
  fixtures and concurrent/virtual-time broker controls in their owning lanes.
  Compare source-selector setup, cache-input mutations, ASR attention and
  ARM64 quantization references, concurrent TTS convolution, Unicode Find,
  CPU replay identity controls and LoRA audit fixtures on matching hosted
  images. Confirm the original selections, case matrices and verdicts.
  Include first-failure termination and explicit pending selections for local
  focused checks while preserving hosted ordinary-verdict coverage.
  Follow the [startup preflight](tools/ci/README.md#action-dependency-pins) before
  workflow changes and verify supported self-hosted runner versions.
  Include the [failure audit and latest ten-run follow-up](docs/evidence/ci-failure-audit.md), exact-source
  Release prerequisite/rerun admission, production-only lanes and same-run tool
  reuse; unrestricted main-push verdicts with unchanged scoped selection;
  immutable outgoing-tip push checks; public-input writer/identity handoff; and
  narrow projection dependency builds. Local focused checks leave hosted gates
  pending, including the historical linker-child identity that was not retained.
  Qualify the final snapshot-config regression and complete push adapter, preparation
  receipt/invalidation, packaged-shell and historical-tip/output-bound controls
  in owning CI; local focused controls do not establish complete acceptance. Keep
  helper preparation independent of redirected standard input and supervised in
  Rust within its declared allowance; explicit preparation retains external
  supervision. Qualify one-attempt full automatic preparation through an
  independently provisioned prebuilt maintenance executable when the recovery
  supervisor is unavailable or invalid: prerequisite/capability admission,
  archived committed preparation, both receipt checks/invalidation, native
  timeout and original-ref continuation within the original shared push allowance.
  Qualify one-attempt automatic checker recovery through
  the independently source/digest-bound native supervisor: missing/stale/corrupt
  checker receipts, array-valued receipt-field rejection, unchanged fast path,
  recovery-helper rejection, nonce-driven corrupted linked-output regeneration,
  target-specific recompilation with dependency/library reuse, legacy-cache
  compatibility without directory deletion or cache marking, offline incremental reuse,
  failed-build receipt invalidation, process-tree teardown
  and immutable-tip continuation within the original shared push allowance.
  Qualify trusted candidate-root adapter controls for both cache actions and
  source selection, including non-HEAD mutations and poisoned candidate fixtures;
  assertions and support remain bound to committed checking policy. Qualify
  failed-preparation receipt invalidation. Verify explicit target/output preparation
  against inherited Cargo target overrides before claiming prepared-helper admission.
  Include policy-only bootstrap closure, batched script scope/rejection controls
  and source-language scan newline diagnostics in owning CI acceptance.
  Qualify parallel formatter root/configuration/failure parity, managed AST
  traversal and pinned linter archive cache-hit/poisoning controls.
  Include portable maintenance consumer selection and budget/verdict fixtures,
  complete pinned public-ABI source intake before downloads, formatter-config
  and native-boundary Git-attribute push selection, and behavior-focused Clippy
  policy. Qualify the push guard's WinRT and Win32 Energy Saver readings against
  Windows Settings on battery and AC, including an unavailable pre-bootstrap
  checker.
- [ ] Establish remote enforcement of basic sanity before updating `main`.
  Stage a trusted exact-commit candidate check before activating required-check
  rules, preserve reviewed direct-main promotion without routine pull requests,
  and restrict session administration/check-issuer credentials. Local hooks alone
  cannot enforce remote acceptance; the current repository has no active rules.
  See the [concrete rule/process requirements](docs/evidence/ci-failure-audit.md#process-corrections-and-remaining-limits).
- [ ] Qualify Runner's checked-tools producer, shared regression runner and
  native-acceptance caches: cold build, exact hit and relevant-input invalidation,
  fresh same-run packages, source/digest verification and every selected check.
- [ ] Complete owning-lane compiler/analyzer and focused regression acceptance
  for centralized UI bounded reads, atomic settings publication and transcript
  insertion and popup shortcut ownership; speech synthesis object-only intake;
  complete-event UTF-8 validation, HTTP/MIME whitespace, Unicode mandatory speech
  breaks, pinned ASR ASCII/decode paths and lossless startup-cache identities;
  native chat's test-only console attachment and captured Unicode speech/SSE,
  editor and Find test summaries;
  TTS numerical/GGUF primitives, checked projection layouts, packed-half F32
  operand/range/long-sum controls and invalid sampler distribution rejection;
  and tools bounded intake, selected nonblank startup
  diagnostics, PE probing, release/Hexagon validation, target-family evidence
  and startup admission, component-aware ASR Visual Studio discovery with
  side-by-side installations and missing-component guidance, and Qwen-only
  reference-snapshot selection;
  native startup exit/descendant fixtures, transcript reflow/selection/anchors,
  and cancellable HTTPS raw reads with CONNECT tunnel passthrough.
  The Hexagon inventory alias correction and pinned-linker
  process-tree regression still need compiled owning-lane verification, including
  cold Cargo host/target links; the local direct diagnostic compile/self-test and
  Windows process-identity control passed.
- [ ] Complete owning-lane `source-checks` / `foundation` compiler, analyzer and
  focused regression acceptance for the August–November 2026 screening controls
  (`#8`, `#14`, `#45`–`#51` in the
  [screening ledger](docs/research-register.md#august-to-november-2026-screening-ledger)):
  broker queue-wait closure/`poll_peek` abandonment and 864-interleaving scheduler
  simulation, UI `50 ms` TCP
  connect slices, `error_ui` frame-zero-clone copy action, Markdown prefix-layout
  retention without in-process UI parsing, incremental `stream.rs` cursor,
  cooperative `speech-tts` `CancelHook` entrypoints, `sampling.rs` `f64`/finite/greedy-argmax
  fixes, hardened GGUF validation and scalar-boundary multibyte whitespace tokenization,
  `bonsai-cpu-policy::context` itemized `SwiftExecutionShape` / `SwiftMemoryBreakdown`
  and `Rotated4FittedValues` (`16,896` B/tok), and `tools/bonsai` `calibration_metrics`,
  path-free `fitInputSha256` & omitted receipt paths, top-8 violation caps, single-pass
  startup path/64-hex redaction, `<= 256`-byte JSON parse errors and `evidence-archive`
  path guards. Audit `#1` (`ClampedL2`) is closed; pinned runtime/Runner source controls
  (`#2`–`#7`, `#9`–`#13`, `#15`, `#19`–`#20`, `#22`, `#26`, `#28`, `#30`–`#34`, `#36`)
  retain their compiled CI, actual-model and X1/X2 device gates below.
- [ ] Qualify compiler-cache recovery after failed analyzers/tests, immutable
  exact hits, cancelled/setup-failure skips and nonblocking optional saves.
  Qualify same-run publication recovery from partial drafts and ambiguous API
  responses, plus exact completed-release verification without writes; reject
  changed source, tag, metadata or asset identities.
- [ ] Qualify coordinated publication in the next scheduled release. Verify the
  exact Prism crates run, Runner registry pins and exact-source Windows release.
  Exercise resumption after a partial crates.io upload and an existing release
  run without creating replacement publications.
- [ ] Qualify Prism's Foundation scheduling and source-package/Hexagon caches
  on matching hosted images, preserving complete correctness, mutation, packaging
  and independent ABI/SDK obligations.
- [ ] **R1 — Qualify the current Runner release with its pinned Prism bundle.**
  Bind the exact [runtime lock](config/prism-inference.lock.json) (currently
  Prism `0.1.41`) and [distributed package](docs/releases.md) to the Runner source.
  Complete native Bonsai 2.5 model, state, resource, quality and device acceptance.
- [ ] Qualify the single-executable builder from a checkout and on a clean
  Windows ARM64 installation: double-click launch, visible native startup errors,
  stored/deflated package compatibility, malformed compression and expansion limits.
  Qualify direct publication of a verified bundle extraction stage, final-path
  verification, launcher-prefix identity on cache reuse, concurrent extraction
  and tampered-version rejection. Measure cold bundle launch to first frame on X1.
  Verify no separately installed VC runtime or TTS inference DLL is required.
- [ ] **D1 — Qualify portable setup, repair and updates.** Cover fresh/custom data folders,
  automatic model/adapter/runtime setup, interruption/resume, corruption repair,
  pause/retry, disk/network/permission failures and independent speech retry.
  Include the shared deadline through verified cache hits, hashing, recovery,
  publication and cleanup; the follow-up local check stopped before compilation.
  Qualify portable replacement's shared copy/hash/publication deadline and
  cancellation, preserving original bytes and removing unpublished sibling files;
  synchronous native I/O remains nonpreemptible.
- [ ] Qualify the shared native Rust HTTPS replacement in its owning compiler,
  analyzer and regression lanes, then exercise Windows Schannel/system trust,
  proxies, CI baseline lookup with Windows system trust, patched-client address
  fallback, HTTPS-only credential-free redirects, interrupted and ignored-Range
  transfers, strict length/range bounds, cancellation and aggregate deadlines
  through actual provisioning and updates. Qualify prompt stalled-body
  cancellation and worker joining with real Schannel and proxy connections;
  cached owner isolation coverage does not qualify these paths. Local checks
  establish no measured binary-size, latency or throughput improvement.
- [ ] Qualify automatic startup/15-minute release discovery, conditional metadata
  requests, compression, server-directed backoff and manual checks. Cover paginated
  numeric/prerelease selection, incomplete/no-release/network failures, changed
  publication and tampered staging/original bytes. Verify compact Settings with
  one action per update state, background download and a nonmodal restart nudge
  that preserves typing and generation. Qualify one shared confirmation only after
  initiating restart, cancellation without approval, Later and the Settings badge,
  deferred replacement on close without reopening, explicit replacement/restart,
  close during download or generation, renamed executables, original options,
  read-only targets, sharing exhaustion, restart failure, data preservation and
  rollback; source and preview
  launches must stay silent. See [update behavior](docs/releases.md#update-and-remove).

## Application and daily service

### Actual-model acceptance

- [ ] **A1 — Qualify native Bonsai 2.5 PQ2 for daily use.** After C1, prepare a
  current-profile [acceptance package](docs/validation.md#actual-model-application-acceptance)
  with pinned runtime and model digests, strict Release analysis and production
  linking. Prepare an exact-source producer and owner handoff for the bounded
  `bonsai25-pq2-no-adapter-row4` broker lifecycle case. Confirm authenticated
  readiness, Stop, disconnect recovery and cleanup. Qualify UI Stop/Retry and
  verified DaisyRose service separately. Qualify the recovery options under
  B25-1 before publishing the removal of the Swift publisher path.
- [ ] Qualify acknowledged model/broker shutdown, descendant teardown, empty
  Jobs, released listeners and fresh-owner replay. Include startup timeout,
  failed-cleanup receipt retention and one shared absolute deadline. Qualify
  inherited owner admission against the larger UTC/monotonic elapsed cost,
  including fractional expiry and a shorter inherited allowance.
- [ ] Qualify native startup descendant-cancellation and bounded failure/output
  fixtures, visible child readiness diagnostics, exact root exit/capture summaries
  and pre-cleanup status/teardown receipts. Preserve a single cleanup allowance
  through explicit preparation stop and contained-process destruction, including
  failure and unattempted-drop controls,
  and keep raw compiler captures out of presentation. Close the focused compiled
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
- [ ] Qualify Prism's mapped model read-ahead candidate (`f488939`). Verify
  distinct 16 MiB hints, the one-pending-window bound, exact ordered 4 MiB hash
  checkpoints, short tails, cancellation, join and buffered fallback. Attribute
  Runner and Prism verification separately in matched X2 cold and warm launches.
- [ ] Qualify all native UI flows at normal/minimum window sizes, display scaling,
  high contrast, keyboard/IME input and with assistive technologies under the
  [application guide](docs/development-guide.md#native-chat-app). Extend the
  [reference-guided controls](docs/validation.md#candidate-reference-guided-controls)
  with process-bound Windows UI Automation checks and representative cosmic-text
  multilingual edit cases; retain manual Narrator, IME and bidirectional review.
- [ ] Qualify shared error selection, full-message Copy error, details/startup
  dialogs and Retry with simultaneous setup/model/speech/audio/update failures,
  preserving the composer and modal shortcut ownership.
- [ ] Qualify pre-reply failure recovery with actual complex prompts: distinguish
  canonical request-size/schema rejections from counter/generation stage failures,
  preserve drafts/history and require confirmed cleanup before model retry.
- [ ] Qualify [long-chat recovery](docs/ui-architecture.md#long-drafts-and-context-guidance)
  on X1/X2. Cover whole-turn request windows across count, image, encoded-byte
  and exact tokenizer limits, including a current turn that cannot fit by itself.
  Verify Standard, Auto-continue and Extra effort, including bounded continuation
  window reductions, direct answers after incomplete plans, and retained complete
  drafts after empty reviews. Verify retained context estimates against a full
  history scan across continuation appends, compaction and history drops. Include
  Unicode reasoning, images and system instructions, with matched-power X1
  request preparation observations. Confirm Stop during admission, preservation of
  the current prompt and active memory, and incomplete or ambiguous disconnects
  without automatic replay. Cover stalled uploads and terminal framing, broker
  exit during prefill, acknowledged reset after stalled client delivery, and
  full allowed SSE prefixes before size rejection. Verify retained draft reasoning,
  queue ownership while browsing, and branch bindings across rolling count and
  byte limits. Reopen large encrypted workspaces, legacy snapshots, backup-only
  saves and preserved checkpoints. Exercise tampered chunks, interrupted writes,
  large interrupted multimodal turns, background snapshot encoding and
  save-limit feedback through the normal UI. Verify that shared transcript text
  preserves the queued snapshot through append and replacement. Measure X1
  frame latency during large-workspace saves and retention during streaming.
- [ ] Qualify the pinned Prism ordinary-request deadline correction with actual
  long-prefill completion, stage/cause diagnostics, explicit diagnostic deadlines,
  Stop/cancellation and bounded intake/writes. Measure the supplied modest critique prompt
  before selecting prefill optimizations; keep its private text out of evidence.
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
- [ ] Qualify responsive sidebar/drawer/hide/reopen behavior, stable manual width,
  branding/footer contrast, narrow composer controls, reading size/width and
  appearance persistence across restart and conversation-saving opt-out.
- [ ] Complete final-source native UI analysis and named ergonomics, appearance,
  profile, reader-size, Settings, deletion, context/Thinking and iteration controls.
  Optional capture recipes live in [validation](docs/validation.md#focused-local-checks).
- [ ] Qualify Find/sidebar query synchronization, Unicode/long/title-only results,
  Clear/Close, focus and preserved local Find edits/navigation across live changes.
- [ ] Qualify more than 16 conversations, branching/saving/reopening, virtualized
  live search and bounded encrypted storage while preserving drafts, settings,
  history, selection and keyboard focus.
- [ ] Qualify edited/regenerated/interrupted reply branches, Continue and exact
  committed-prefix submission through Stop, recovery, background ownership,
  completion races, eviction and capacity limits. Include visible Retry response,
  same-card unanswered retries, preserved composer/cursor, interrupted-answer
  branches and explicit Reload model without automatic resend.
- [ ] Qualify composer context estimates/rings and pending states through draft,
  reasoning, branch and recovery changes; preserve Extra effort first-pass scope,
  reply settings, Start fresh and authoritative broker rejection.
- [ ] Qualify conversation switching/creation/deletion during startup, generation
  and failure: preserve drafts/cursors, route hidden responses/rejections to their
  owner, show vertical response activity only on the generating owner's sidebar
  row and keep speech readiness independent of text readiness.
- [ ] Qualify encrypted conversation, window and voice-profile persistence,
  opt-out, unreadable-byte preservation, monitor/DPI changes and no automatic
  request replay, microphone capture or playback after restore.
- [ ] Qualify Qwen3-ASR microphone permission, explicit/25-second completion,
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
  boundary-word accuracy before making benefit claims.
- [ ] Run the named pause-boundary, segment-conservation, sequential-decoder and
  sequential-stream controls and final native analysis on the settled source.
- [ ] Qualify speech after X1/X2 data-directory moves, CPU-feature or Windows
  changes, retaining pinned-model loading/tokenization/sampling, workspace/lease,
  listening and lifecycle gates.
- [ ] Qualify [Bonsai 2.5 `mmproj`](config/bonsai-2-5-27b.lock.json)
  verification and provisioning, offline reuse of verified cached projectors,
  the `768 MiB` reserve, and `--no-mmproj` across X1/X2 memory configurations.
  Exercise image and video-keyframe turns and advertised modalities in native
  PQ2/PTQ1.
  Cover projector suppression with suffix speculation and text-only profiles,
  composer loading state, draft staging during model preparation and encrypted
  attachment persistence.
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
- [ ] Complete signed-distribution acceptance: binary provenance, dependency and
  license notices, clean-machine prerequisites, installation, upgrades and rollback.

### Native application improvements

- [ ] After long-draft resource attribution, evaluate Ferrite-style operation
  undo against the current full-draft snapshots under the
  [native candidate contract](docs/ui-architecture.md#candidate-native-improvements).
  Bound retained edit bytes and preserve atomic oversized-edit rejection,
  IME composition, selection/cursor restoration and complete undo/redo recovery.
- [ ] Qualify block comparisons and changed-span replacement for long-draft
  editing on X1. Cover equal-block and Unicode boundaries, empty replacements,
  exact context estimation, oversized-edit rollback and undo/redo. Measure
  keystroke-to-frame latency with matched power.
- [ ] Qualify bounded native comparison of alternate replies/drafts using the
  [similar reference](docs/research-register.md#native-application-and-writing-references)
  (`bonsai-chat` `window/branch_diff.rs` now implements `diff_unicode_spans`,
  cancellable off-thread `BranchDiffJob`, immutable `BranchDiffSource`, and
  explicit `accept_comparison_replacement` in source; pending hosted CI and
  interactive desktop review). Keep Unicode-aware diff work cancellable and
  off the event loop; preserve immutable branch identities and require explicit
  acceptance of any replacement.

### Isolation, transport and recovery

- [ ] Qualify the [input capability boundary](docs/sandboxing.md#input-capabilities):
  exact selected-file/ancestor lifetime, offline same-executable MXC decoder,
  native Media Foundation under Win32k denial, denied unrelated files/devices/
  networking, malformed/flooded/truncated pipes, Stop/close and confirmed teardown
  or bounded quarantine. Cover portable and installed app identities and Windows
  microphone consent/revocation independently; no in-process decoder fallback.
- [ ] Qualify AppContainer `--attachment-import-worker` WIC image
  normalization and Media Foundation sequential video keyframe extraction
  under Win32k, network and unrelated-file denial, including multi-file COM
  picker bounds, bounded pipe framing, cancellation/deadlines and confirmed Job
  teardown.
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
  of prefill and streamed reply delivery with matched X1 power.
- [ ] Qualify Prism's direct large private request intake (`13fbb30`) for
  count, generation and warm requests. Verify fragmented and coalesced bodies,
  declared lengths, truncation, trailing bytes, deadlines and exact canonical
  parity over the broker pipe. Measure long-request intake on X2 with matched power.
- [ ] Establish [restricted inference authority](docs/sandboxing.md#worker-authority):
  approved read-only artifacts, bounded private cache/temp, denied unrelated
  files/credentials and egress, broker-only communication and no same-user bypass.
  Offline `--broker-pipe` transport (`SB2PIPE1`/`SB2OKAY1`, `KIND_SERVER_READY`,
  `KIND_RESET`, `KIND_VERIFIED_SECTION`), `PrivateCredentials::create_frontend_only`,
  `OwnedProcess::start_sandboxed_broker_pipe_with_sections` (`SandboxNetwork::Offline`,
  6-entry minimal environment, pre-resume kernel `TokenIsAppContainer`/`GetAppContainerFolderPath`
  verification, `64 MiB`/`1_024`-entry private storage ceiling), `BROKER_PIPE_RELEASE`
  (`0.1.35`), and `inference-authority-v1` fixture/tooling support are wired
  end-to-end; qualifying `inference-authority-v1` in sandbox CI
  (after a closed local Case 1 fixture failure repaired without retry), and
  qualifying actual-model X1/MXC loading, atomic Job limits and exact identity
  without weaker fallback remain open.
- [ ] Qualify trusted-host artifact ancestor sharing and nested rename/DELETE
  regressions through native/AppContainer integration; host guards must outlive
  contained readers and preserve their narrower rights. Compare Codex's
  [no-reparse handle controls](docs/research-register.md#reliability-and-distribution-references)
  as an independent review source for staging/ancestor mutation races.
- [ ] Qualify parent-drained stdout/stderr's hard 16 MiB per-stream cap,
  read/write/panic failure, complete tail retention and shared-deadline cleanup.
  Qualify the separate source-bound `log-capture-v1` workload for stdout/stderr
  flood and normal-exit tail/file release, preserving the original six-case
  authority workload and each original deadline. Finish its workflow input/plumbing
  integration after mandatory startup/syntax preflight; the stopped local bootstrap
  ran none of those checks. Independently bound scratch and
  PSEC-private temp storage; qualify exhaustion, diagnostic/credential retention
  and owner-loss cleanup.
- [ ] Qualify the [broker contract](docs/broker-policy.md): authentication, numeric
  loopback, Host/Origin/routes, rejected tools/loading/overrides, queue/byte/token
  bounds, rate limits, absolute operation deadlines and disconnect/stalled-consumer
  cancellation. Cover complete 429 responses, constant-space draining and explicit
  resend without replay; ordinary generation retains no elapsed-time cap.
- [ ] Extend selected cancellation/ownership/shutdown models with
  [Shuttle schedule replay](docs/validation.md#candidate-reference-guided-controls)
  where existing scheduler histories leave a concrete concurrency gap. Keep
  models small and independently asserted; replay controls do not qualify real
  Windows process, Job, handle or network enforcement. Include owning CI and
  actual-model acceptance for screening items `#8`, `#49` and `#50` (`AcceptedChat::serve`
  queue-wait cancellation/`poll_peek`, deterministic 864-interleaving simulation without
  adding `shuttle` to workspace manifests, UI `50 ms` TCP connect slices, `error_ui` frame-zero-clone copy action,
  streaming Markdown prefix-layout retention without UI parsing and incremental TTS
  segmentation).
- [ ] Qualify actual-model [streaming/audio resources](docs/streaming-resources.md):
  ready prefixes, chat/speech overlap, PCM/WASAPI reuse, final-storage intake,
  fragmented framing, caps/tails/truncation, failed writes, device invalidation,
  Stop/recovery, task latency and peak memory.
- [ ] Bind control-token inventories to the current model tokenizer identities.
  Qualify native Bonsai 2.5 and NariQ count/generation sessions for escaped and
  split text, history and reasoning, accepted lookalikes, fixed-400 recovery and
  canonical request parity. Retain the existing 33-spelling Swift fixture for
  its bound tokenizer and keep the Qwen reference vocabulary controls independent.
  See the [token contract](docs/prism-upstream-tests.md#chat-parser-and-tokenizer-contracts).
- [ ] Qualify load/allocation/backend-loss recovery, bounded restore attempts and
  unchanged workspace on failure, with no restart loops, silent profile changes,
  corruption or automatic cloud fallback.

### Durable qualification evidence

- [ ] Deploy native `evidence-archive` selection/seal/restore to durable owner
  storage, finish CLI/analyzer/guard acceptance, capture selected required bytes
  before artifact expiry and rehearse digest-verified retrieval without the
  original runner. Follow [evidence retention](docs/validation.md#evidence-retention)
  and retain independent reviews and losing/no-go outcomes.

## Runtime and correctness

- [ ] **R2 — Qualify settled Prism source.** Complete pinned-compiler Foundation
  checks for all 12 crates: strict Release Clippy/rustdoc, tests, builds and
  public-reference intake/lifetime controls under [Prism conformance](docs/prism-upstream-tests.md).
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
- [ ] **R3 — Share complete-state/fault tooling.** Map each prefix, prefill,
  speculation and accelerator path to its own independent logits, KV/GDN/conv,
  sampler, restore, adapter and resource assertions under
  [qualification reuse](docs/validation.md#reusing-qualification-controls).
  Include the [restore, transfer and rendered-token regressions](#immediate-next-steps-from-upstream-research).
- [ ] Use batch-one attribution to select allocation/copy work. Qualify existing
  reset checkpoints, top-20/finite-logit checks, adapter/attention changes,
  immutable logits and BPE/special parsing under the
  [engine contract](docs/native-rust-engine.md) and
  [Hexagon execution contract](docs/hexagon.md).
- [ ] Qualify tiled CPU prefill (8/16/32/64 tokens), spin-then-park workers,
  grouped packed-KV attention, `--cpu-prefill-gdn wy-f32` and mixed placement
  with resident Hexagon decode. Bind the runtime, packing, cache, worker policy
  and adapter. Verify scratch/admission, complete state, cancellation, fallback
  and whole-request benefit on X1/X2.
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
- [ ] Qualify the batched verifier and sampled suffix on Bonsai 2.5: per-position
  logits, sampler/RNG progression, checkpoint admission, accepted-prefix
  restoration, EOS/Stop/failure and complete-cycle benefit.
- [ ] After a useful verifier, screen short suffix chains and bounded adaptive
  suffix length under the [immediate steps](#immediate-next-steps-from-upstream-research).
  Screen a published Bonsai DFlash2 drafter separately when compatible weights
  are available. Charge target features, shared embeddings/head,
  adapters/tokenizers, both models and rejected work under
  [speculation contracts](docs/inference-algorithms.md#hybrid-cache-reuse-and-speculative-state).
- [ ] Qualify folded accepted-prefix GDN/conv replay, moving suffix cursor and
  adaptive break-even gating under the
  [speculative replay contract](docs/inference-algorithms.md#speculative-suffix-replay-folding-and-adaptive-gating).
  Verify flush on serial exit, Stop, cancellation, deadline and checkpoint
  capture. Compare state/logits with eager replay and assert exact sampler/RNG
  order. Measure matched-power whole-request benefit separately for standalone
  Bonsai 2.5 creative prose and DaisyRose coding/copying before enablement.
- [ ] Apply reviewed [cache/batch/transfer planning](docs/inference-algorithms.md#cache-batch-and-transfer-planning)
  to selected consumers: complete page identities, one cache owner, bounded
  transfer queues, terminal completion and cancellation before publication/reuse.
  Qualify fault paths, resources and whole-request benefit.
- [ ] Consider FP32 factor buffers or SpecLA/TreeWY/RecoverSSM recovery only for
  measured state/checkpoint cost; preserve complete checkpoints and numerical scope,
  and require a `T15` Crouzeix numerical-range error certificate
  ([open math conjectures](docs/open-math-conjectures.md#gated-deltanet-non-normal-stability-and-recurrent-state-capacity))
  before implementing any truncated-Neumann / multiplication-only GDN inverse approximation.
  Deferred screening items `#35` (shared drafter embeddings/head), `#37` (checkpointable
  delayed recurrent updates / `ReplaySSM`) and `#38` (transactional grammar speculation)
  likewise require explicit weight/feature/mask identity, atomic KV/GDN/convolution/sampler
  rollback and complete-cycle benefit before integration.

## Complete C++ retirement

- [ ] **S1 — Qualify Rust TTS.** Compare pinned Q8/Q4 models against independent
  complete graph/cache/code/PCM observations using the
  [speech acceptance workloads](docs/cpp-retirement.md#speech-acceptance).
  Close tokenizer/sampler, voice identity, Design/Base lifetime, cancellation,
  recovery, listening and resources; diagnose the latency regression with matched
  power. Mathematical controls and replay tooling do not close model acceptance.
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
  host HVX (`0x2008` binary16/QF16) quantization arithmetic controls; still review
  predeclared scalar projection-error tolerances for ordinary speech activations,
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
  Source implementations and unit parity controls have landed across
  `bonsai-windows-process`, `bonsai-audio`, `bonsai-chat`, `bonsai-speech-tts`,
  `bonsai-speech-asr`, and sibling `prism-inference` (updating `ARITHMETIC_IDENTITY`
  while keeping `#![forbid(unsafe_code)]` on `speech-tts`/`speech-asr` crate roots
  by isolating `unsafe` intrinsics and Win32 FFI inside `bonsai-windows-process`),
  covering: checked ARM64 `DOTPROD`/`I8MM` kernels (`Q8_0 × Q8_0`, `Q4_K × Q8_K`,
  `Q6_K × Q8_K`, 8-row `Q4_K` load-time repack, and direct 8-lane `kquants::dot`);
  verified-handle read-only GGUF `MapViewOfFile` + `PrefetchVirtualMemory`, on-demand
  `codec_embd` row lookup, and lazy Mimi encoder loading; spin-then-park
  `AtomicUsize` `RowWorkerPool`, adjacent `gate+up`/`QKV` fusion, batched Talker
  prefill, and `u16` F16 KV storage; `speech-tts` vectorized/parallel `SnakeBeta`,
  dyadic `1 -> 2 -> 4 -> 8` streaming codec ramp, pre-permuted `CausalTransConv1d`,
  tail-12 priming + `CodecWorkspace`, ring-buffer `TransformerState`, warm `Voice`
  retention, and 1024-pt real FFT / GEMM `TdnnConv1d` / decomposed `AttentiveStatPool`;
  and `speech-asr` / `audio` `f32x4` minimax `erf` GELU, radix-2/5 400-pt FFT,
  `Q4_K`/`Q6_K` decoder intake, windowed `cu_seqlens` + 8s `LiveCapture` prefill,
  short-clip language hints, repetition trimming, and sub-band adaptive VAD.
  Runner commit `5bf8cbe0` additionally landed `[k, ic, oc]` pre-permuted
  `CausalTransConv1d` with 4-frame reuse, `4x4`-tiled `CausalConv1d`, and
  `f32x4` Padé `tanh` GELU in `bonsai-speech-tts`, plus parallel
  `quantize_batch_activations` and zero-allocation 4-row `Q4_K`/`Q6_K` SIMD
  kernels in `bonsai-speech-asr`, followed by Runner commit `eebb25ba` adding
  `PredictorWorkspace` scratch reuse across `CodePredictor` frames and parallel
  `f32x4` minimax-exp `attend_query_f16` in `bonsai-speech-tts`, plus parallel
  GQA KV-head-grouped `0-ULP` `attend_into` in `bonsai-speech-asr`, and
  Runner commits `9450ac9c`/`ea2489ae`/`7cde4855`/`d1b76fa4` (`bonsai-speech-tts`
  Talker/CodePredictor/Mimi 8-row `Q4_K` repacks, SIMD `swiglu_in_place`,
  batched QKV/Gate+Up fusion + parallel RMSNorm/attention, and SIMD/parallel
  Mimi pre-transformer) plus `cbfd8765`/`6c78adc4`/`267d4b00`/`87128152`
  (`bonsai-speech-asr` 8-row repacked `Q4_K`, unified `row_workers` batch
  quantization, parallel SIMD 4x4 `scatter_rows_to_batch`, and SIMD encoder
  LayerNorm/bias/residual/tiled attention), plus Wave 5 Runner commits
  `6bdb6b22`/`4b5cd1fa`/`6e3e4660`/`63b970a3`/`fe1ebae2`/`de57117e` (ARM64 8-row
  `SDOT` and `8x8`/`8x4`/`8x2` `I8MM` `Q8_0` kernels in `bonsai-windows-process`,
  `[oc, k, ic]` zero-spill `4x4` L1-blocked `CausalConv1d`, `0-ULP` phase-blocked
  `CausalTransConv1d` gather GEMM + 3-stage `ConvNeXtBlock`, 4x Estrin `SnakeBeta` +
  parallel copy/residual, `speech-asr` Conv2d stem & lazy `PreparedBatch`, and
  `speech-tts` zero-alloc `forward_group_into` + cached RoPE tables). Qualify the
  paired TTS GQA key-score and value-row tiles with ARM64 and fallback bit parity,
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
  In the Rust ASR qualification graph, verify mapped
  Q8_0 scale checks during layer and tied embedding packing, exact packed and
  decoded rows, truncated strips, malformed scales and raw fallback. Verify
  in-place binary16 convolution input rounding through full chunks, short tails,
  invalid activations and encoder output parity. Verify SIMD transposition from
  convolution output to projection rows across batch boundaries, partial chunks,
  scalar fallback and cancellation. Measure X1 first audio, streaming
  supply gaps, Rust ASR model intake and long-clip encoder peak memory and latency
  with matched power. Complete compiled CI,
  actual-model `fp64`/teacher-forced/WER/listening and X1/X2 device gates before
  promotion.
- [ ] Retire the remaining Windows queue ABI, Prism reference and external
  reference runtime native/DLL families
  [file by file](docs/cpp-retirement.md): replace source assertions, geometry IDs,
  codec/ABI, state and fallback obligations with independent controls, then remove
  compiler/provisioning/build paths. Prism has completed its **12 -> 0**
  checked-in C++ retirement locally (`2215167fca93d67a86df7caccee28532c8fcce3b`:
  0 checked-in C/C++ files in Prism and 0 checked-in C++ files across both repos,
  retaining `tools/hexagon/windows_queue_abi.c` in Runner and
  `tools/prism/upstream/bridge/` Rust GGML adapter in that snapshot). Subsequent
  Prism commits removed the GGML CMake bridge. Qualify the Rust providers in
  owning CI with all approved green IDs and all 22,817 ordered backend geometries.
  Runner's Rust queue control now uses the runtime's queue declarations and
  exercises the complete ordered call sequence. Retain an owning hosted schema-2
  Windows C observation and its negative controls before removing the C lane.
  Runner's live PTQ1 publisher collector is removed. Qualify the hosted Rust
  checker package and preserve the original numerical archive and replay.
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
  publisher archive after fresh exact-byte intake in owning CI. Preserve the
  failed historical `prism-engine` HTTP 404 outcome and original pin under the
  [evidence retention policy](docs/validation.md#evidence-retention).
- [ ] Replace the [MSVC startup/panic runtime boundary](docs/cpp-retirement.md#msvc-startup-and-panic-runtime)
  with a qualified Rust provider while preserving preparation-peer recovery,
  worker draining and scoped cleanup. Static CRT linkage alone does not retire
  the embedded C++ exception runtime; a blanket abort profile changes recovery.
  Qualify schema-5 COFF, exact-image PE runtime-symbol, retained ordinal/forwarder
  and recursive dependency-import observations on actual link/package inputs.
  The standalone COFF observer can inspect digest-bound Rust sysroot archives
  before linker capture. Qualify the replacement's startup, TLS initialization,
  exit mapping, panic payload, scoped cleanup and worker recovery in owning builds.
  Keep provider replacement, selected library members, API-set routing and source
  ancestry separate from those observations.

## Creative quality, adapters and memory

### Quality and speech

- [ ] **Q1 — Complete independent creative/speech review.** Use the
  [fixed daily-use packets](docs/daily-use-review.md), complete answers/audio
  and declared writing/art-direction rubrics, including Thinking,
  output settings and Extra effort. Reuse applicable retained captures without
  transferring their verdicts to changed source. Adapt the
  [Longform Writing Bench rubric split](docs/performance-expectations.md#creative-review-packets)
  between local prose and complete-story continuity/coherence; retain independent
  human review and held-out tasks without importing its Python/cloud-judge harness
  or claiming leaderboard equivalence for a shortened packet.
  Include opt-in equal-resource comparisons of [DeepConf](docs/research-register.md#decoding-samplers-and-test-time-scaling)
  (online sliding-window logprob confidence stopping and RSA Multi-Draft Synthesis now wired across
  `prism-inference`, `prism-inference-server` opt-in SSE `logprobs`, and `bonsai-chat` `client/sse.rs`
  + `client/effort.rs` alongside offline primitives in `tools/bonsai/src/calibration_metrics.rs`;
  live 27B model quality and resource comparisons on X1/X2 remain open) and
  [Recursive Self-Aggregation (RSA)](docs/research-register.md#decoding-samplers-and-test-time-scaling)
  (iterative multi-draft synthesis for open-ended prose/planning) alongside current 3-stage
  [Extra effort](docs/inference-defaults.md#experimental-extra-effort-mode).
- [ ] Qualify Q8/Q4 speech and thread choices, punctuation/live read-aloud,
  sampling/accent/reference changes and boundary smoothing. Distinguish retained
  PCM continuity from audible continuity under [speech measurement](docs/performance-expectations.md).
  Include clause-aware hard cuts, preserved live paragraph separators and 5 ms
  segment-edge fades, with first/last and exact-packet endings, under real-device
  listening and synthesis-gap acceptance.
- [ ] Qualify Rust ITU-R BS.1770-4 / EBU R128 loudness/true-peak observations
  and reproducible loudness-matched listening copies (`bonsai-audio`
  `src/audio/src/loudness.rs` now implements `LoudnessObservation`,
  `measure_loudness_f32`, `measure_loudness_mono_pcm16_wav` and
  `build_loudness_matched_listening_wav` in source; speech packet captures and
  human listening reviews remain open) under
  [speech measurement](docs/performance-expectations.md#q4-speech-resource-comparison).
  Preserve original PCM and sample identities as numerical evidence; loudness
  matching alone establishes neither voice quality nor intelligibility.
- [ ] Qualify chat, warm TTS and overlap: idle/active/ASR monitoring, 30-second
  leases, Stop/wake, shared threads, memory, heat and comfort.
- [ ] Qualify shared utterance-owned Talker/CodePredictor decoder scratch:
  owning-lane strict Release analysis/linking; literal outputs, poisoned storage,
  width changes, allocation identity and late-failure recovery; packed Q8/Q4,
  adapter/model parity, cancellation and unwind. Measure retained cross-model
  capacities and codec-callback overlap with complete X1/X2 request latency and
  process resources under the [speech storage contract](docs/streaming-resources.md#native-speech-generation-and-streaming).
  Local `cargo +nightly-2026-11-12 clippy --locked --offline --release -p bonsai-speech-tts --all-targets --all-features -- -D warnings`
  and the three named workspace unit tests passed locally on Windows ARM64;
  complete workspace/CI acceptance remains pending.
- [ ] After ordinary Q4 acceptance, evaluate a verified 48 kHz decoder only with
  compatible locked weights, license, reference-audio/PCM/UI changes and listening
  acceptance.
- [ ] After Q4 acceptance and compatible runtime/Hadamard artifacts, evaluate
  ternary Talker separately; do not infer compatibility from repacked Q8/Q4 or
  extend it to codec/head/predictor without independent work.

### Writing context

- [ ] Qualify [model-initiated conversation search](docs/ui-architecture.md#model-initiated-conversation-search)
  on X1 and X2 after native daily-use acceptance. Cover direct answers that
  skip lookup, useful and empty lookups, multilingual ranking, source
  attribution, evidence containing instructions, Standard and Extra effort
  flows, automatic continuation, context-limit fallback, Stop, and deletion
  and opt-out while a background reply is pending. Compare useful-answer
  latency and correctness with the setting off under matched power conditions.

- [ ] After creative-chat acceptance, qualify the native persistent-instructions and
  deterministic keyword-triggered context-card system (`bonsai-chat` `context_cards.rs`
  and Settings -> Memory now implement pinned-first prefix-stable ordering, Unicode
  boundary triggers, inclusion/exclusion diagnostics, control-token exclusion, strict
  token budget, Context Ring accounting, and DPAPI persistence; live broker/model
  scene-continuity review remains open) using [Spindle and SillyTavern design references](docs/research-register.md#native-application-and-writing-references).
  Use explicit approved facts, deterministic activation/priority, inclusion and
  exclusion reasons, and a bounded token budget with authoritative broker
  counting. Require reviewed canon changes; preserve branch ownership, encrypted
  persistence/opt-out and draft recovery. Start without embeddings or an MCP/web
  frontend, and evaluate complete-scene continuity and task cost before expansion;
  treat [Doc-to-LoRA](docs/research-register.md#speculative-decoding-kv-free-context-and-confirmed-low-roi-controls)
  (`arXiv:2602.15902`, hypernetwork canon compilation into temporary LoRAs without KV bloat)
  only as a later conditional complement after compatible artifacts and Rust support exist.

### Direct LoRA weight editing

Follow the [evaluation contract](docs/weight-space-programming.md#direct-edit-evaluation-contract).
Within this research area, W8 is primary. The existing adapter-compression,
refitting and qualification work below is secondary; reuse its applicable
evaluation controls without making the pruned candidate a prerequisite for W8.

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
  identities and qualify rollback per profile. Require held-out answer quality,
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
  running device calibration captures.
- [ ] **W8.2 — Turn a viable FFN candidate into removed work and allocations.**
  Add a distinct opt-in graph/loading identity with selective packed-payload
  admission, surviving adapter semantics and complete state/reset/rollback
  isolation. Compare original, omitted-without-recovery and frozen-recovery
  profiles. Preserve original sign slices and down-column strides when compacting
  complete Hadamard groups. Size the exact mixed omission/rank policy with native
  `ffn-plan` accounting against net factor/payload cost; its 512 MiB envelope is
  geometry only. Two groups at all 64 sites cannot meet W8.4's RAM target even
  before adding compensation. Qualify selected sites independently and their
  changed-prefix composition. Measure real process resources; a bypass retaining
  tensors saves no RAM. (Source support for opt-in FFN group-omission compaction
  (`CompactedFfnPlan`, `Qwen35::with_compacted_ffn`, `:w8-compacted-ffn-v1:<sha256>`,
  surviving `MultiRankAdapter::compact_ffn_down_layers`,
  per-layer sign separation, and `FfnCompensation` decode/tiled wiring) landed
  locally in Prism commit `cca199b` with offline `0-ULP` parity against
  `FfnProbe`; real-model qualification, `ffn-plan` sizing, and process-RAM
  measurements remain open.)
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
  Retain all no-go outcomes, per-category
  review, source-bound resources and matched power; promote only after existing
  release/application gates.

#### Secondary: adapter compression, refitting and qualification

Use W1–W6 for a selected adapter on the active base after measuring material
factor overhead. The [historical Orca pruning study](docs/evidence/lora-weight-edit.md)
supplies evaluator controls. A new candidate needs its own factors, basis,
derivation and held-out evidence.

- [ ] **W1 — Freeze the accuracy, speed and memory decision contract.** Define
  representative calibration/development/held-out answer groups covering facts,
  reasoning, instructions, creative output and intended adapter behavior, with
  independent review. Predeclare quality nonregression margins, useful-answer
  latency and actual-process memory targets, allowed tradeoffs and stop criteria.
  Keep the four familiar facts as smoke checks, outside tuning and held-out scores.
- [ ] **W2 — Prepare a native evaluator that separates weight and kernel effects.**
  Add explicit research loading/helper support for the same edited GGUF with
  dense execution, then compare original-dense, edited-dense and edited-sparse
  at identical scale/settings. Bind exact build/artifact/derivation identities,
  final factors and execution profile. Reuse native completion supervision;
  enforce aggregate budgets, arm order/cache policy, power eligibility, scoring
  and minimal replay evidence in Rust before selecting device work.
- [ ] **W3 — Characterize a frozen candidate using W1/W2.** Establish
  per-site correction/logit tolerances under dense and sparse execution.
  Verify complete-state reset, rollback, cancellation, zero/nonzero scale
  and checkpoint isolation. Attribute factor capacity, process memory and
  adapter work before selecting further optimization.
- [ ] **W4 — If W3 identifies useful headroom, implement direct A-factor refitting.**
  Capture bounded original-basis FFN activations with source/profile provenance
  and disjoint fitting groups; do not transfer scalar/unfused probe verdicts to
  production NEON. Optimize final A-factor support and activation-weighted
  correction error under measured storage/work limits; fold aligned LP edits
  into existing A with exact direction/alpha/scale handling. Constrain final
  factor sparsity, not just delta sparsity, and certify exported F32 factors.
  Gate SSM refitting on P1/native writer-basis evidence; keep B, embeddings,
  target inventory and packed base fixed unless separately scoped.
- [ ] **W5 — Qualify frozen candidates on untouched held-out tasks.** After W1/W2
  and applicable W3/W4 checks, use owner-operated CI for the full quality and
  repeated/counterbalanced performance matrix. Admit only independently useful,
  predeclared bounded device work; retain per-arm/aggregate power, losing/no-go
  results and cleanup. Reject speed comparisons with changed/unknown power;
  separate factor payload, actual RAM and unchanged dense GGUF size. Claim
  accuracy gains only from independent held-out evidence; retain Pareto tradeoffs
  and stop candidates that miss quality or material system-benefit criteria.
- [ ] **W6 — Integrate only an accepted candidate through a reviewed opt-in.**
  After W3/W5 and standard-profile gates, publish a source-bound Prism release
  through the owner workflow, then add explicit Runner artifact/profile handling.
  Bind derivation and sparse arithmetic, invalidate state/prefixes on changes,
  retain approved-adapter rollback and qualify selected CPU/backend, broker,
  packaging and application paths. Gate extra kernels, factor precision or disk
  formats on measured benefit; research success alone changes no default.
- [ ] For a separate behavioral correction, complete [fault assessment](docs/weight-space-programming.md#practical-investigation-order)
  and ordinary controls before selecting a direction/LP fit. Compare constant
  steering at the same site, preserve the original activation basis and qualify
  held-out complete answers, composition, state and resources before serving.
- [ ] **Qualify opt-in runtime residual projection on the active base.**
  After the `0.1.42+` release gate opens, verify the locked direction,
  model compatibility, discovery and graph identity, exact `0.0` bypass, norm behavior,
  full-state rollback and DaisyRose composition. The
  [closed X2 vet](docs/evidence/orca-residual-projection-x2-vet.md) records the
  memory-blocked arm. Admit any new run under a new bounded workload and the
  existing startup memory gate. Keep separate Bonsai 2.5 and NariQ results,
  and require owning compiled gates and independent blind quality before promotion.
- [ ] **W9 — Conditional base-native low-rank (`r = 1..4`) behavioral steering adapters (opt-in only).**
  Trigger only when observed active usage on `Ternary-Bonsai-2.5-27B-PQ2_0` (or a future
  base) exhibits concrete false-positive refusals, prose-slop/sycophancy habits, or
  overthinking latency; do not pursue low-rank projections for raw coding/math/reasoning
  intelligence gains. Derive directions strictly from the active base's own
  weights/activations (never cross-checkpoint diffs), restrict targets to unambiguous
  `npu-friendly` residual writers (`ffn_down` + `attn_output`, excluding `ssm_out` and
  leaving all 64 Hexagon NPU fused FFN chains intact), preserve `< 10 MiB` orthogonal
  stacking alongside `DaisyRose` with bit-exact `0.0` bypass, and require `DR-G2`-style
  blind quality, calibration, and zero-scale identity checks before serving opt-in. See
  [future native low-rank steering adapters](docs/swift-lora.md#future-native-low-rank-steering-adapters)
  and [weight-space steering](docs/weight-space-programming.md#offline-fitting-and-an-explicit-native-research-path).

#### Chat and speech adapter improvements

- [ ] **Research a smaller Orca abliteration LoRA offline.** Refit on the
  original compatible base, compare against the original adapter, and require
  zero false rejections on held-out benign prompts. Use source-bound historical
  tooling and retain the identities required for replay.
- [ ] **Shrink the DaisyRose LoRA by pruning weight edits that add no value.**
  Use controlled comparisons to identify dispensable edits and verify that the
  smaller adapter preserves its existing capability gains.
- [ ] **Expand DaisyRose's creative-writing capability with new weight edits.**
  Review held-out writing across genres and formats for prose quality and
  whole-story coherence, and check for regressions in existing capabilities.
- [ ] **Hand-write a new TTS LoRA for a wider range of voice designs.**
  Compare with the unmodified TTS model and verify that synthesized speech
  follows held-out voice designs more closely across varied text.
- [ ] **Hand-write a new ASR LoRA for faster transcription within a smaller memory budget.**
  Compare end-to-end latency and peak process memory with the unmodified ASR
  model while preserving transcription accuracy on held-out speech.

### DaisyRose-27B and Bonsai 2.5 composition

- [ ] **DR-G2 — Independently review active PQ2 + DaisyRose.** Use the
  [sealed X2 Bonsai 2.5 screen](docs/evidence/bonsai-2-5-x2-vet.md) for independent
  human review if the retained capture, responses, packet and key verify.
  Reblind with a fresh private salt before sharing the packet. Preserve the
  losing creative screen and the original runtime identity of both screens.
  If the replay inputs cannot be recovered, plan a new bounded capture with
  exact base, adapter and runtime hashes, disjoint prompts, scale `0.0`/`1.0`,
  loaded-zero/absent adapter identity and measured resources. Score capability
  gain, reasoning/loop behavior, creative nonregression and zero-scale identity.
  Follow the [DR-G2 contract](docs/daisyrose-composition.md#zero-retraining-workflow-direct-edit-fallback-and-promotion-checklist).
- [ ] **DR-W1 — Consider a new factor edit after a diagnosed DR-G2 loss.**
  Keep the packed base and NPU-friendly envelope fixed. Bind one measured
  edit to its parent factors, basis, rank, targets, gain and digest. Keep
  fit/held-out prompts disjoint, then re-verify and score the selected edit.
- [ ] **DR-C1 — Qualify multi-rank execution on active profiles.** Bind the
  exact active PQ2 writer basis and A-factor transforms to the 128 selected
  targets and parent factor identities. Verify loaded-zero/absent identity,
  finite nonzero application at the configured scale, scalar/NEON/tiled
  logits, complete rollback, identity changes, and Hexagon FFN fusion or
  supported fallback. Qualify Adreno and composite separately and include
  adapter bytes and scheduler/scratch costs. Use the
  [fixed CPU replay](tools/native-reference/README.md#active-pq2-daisyrose-cpu-replay)
  for the absent, loaded-zero and configured control from an authenticated capture.
- [ ] **DR-C2 — Qualify packaged DaisyRose and provisioning.** Verify the PQ2
  base-SHA match, local verified attachment, disable/scale, missing/corrupt
  adapter recovery, clean-install base behavior and independent X1/X2
  throughput, memory and quality. Verify immutable HTTPS hosting, pinned bytes,
  recovery from a corrupt downloaded cache and the clean-install lifecycle
  before considering automatic download.
- [ ] **DR-Alt — Audit another donor for a measured quality gap.** Require
  authenticated licensed factors, compatible writer basis and the NPU-friendly
  envelope. Qualify derivation, zero-scale identity and a disjoint DR-G2 profile
  before runtime work. The [high-rank extraction](docs/evidence/daisyrose-task-vector-audit.md)
  and [Swifting transfer](docs/evidence/bonsai-2-5-x2-vet.md#swifting-bonsai-25-exploration-no-go)
  trials remain closed.
- [ ] **NQ-1 — Qualify opt-in NariQ trellis on native CPU.** Bind each locked
  `2.0bpw`, `2.5bpw` and `3.0bpw` representation, compatible adapter state
  and cache. Verify text-only admission and unsupported-placement rejection.
  Compare quality, throughput and RAM against current Bonsai 2.5 PQ2, with owning
  CI and matched-power X1/X2 evidence.
- [ ] **B25-1 — Qualify Bonsai 2.5 selection and recovery.** Cover explicit
  PQ2/PTQ1, cached-only and memory-selected startup, and interrupted and offline
  preparation. Verify clean install, authenticated representation and effective
  placement on X1/X2. Qualify explicit adapter-free PQ2 on CPU after a PTQ1,
  adapter or accelerator failure. Verify that a previous portable release with
  its exact pinned runtime and model can serve with the existing data directory
  after an engine regression. Use P2–P5 for PTQ1 and DR-G2/DR-C1/DR-C2 for
  DaisyRose.
- [ ] **B25-2 — Screen reserved Bonsai 2.5 MTP on PQ2 first.** Establish
  source-bound native support for the single `nextn_predict_layers` draft block
  and validate the [reserved artifact](config/bonsai-2-5-27b.lock.json) against
  standard PQ2. Charge extra weights, staging, KV/recurrent/sampler checkpoints
  and rejected work. Require exact target-distribution parity, atomic rollback,
  compatible DaisyRose and matched-power whole-request benefit. Evaluate PTQ1
  and Runner serving after a useful verified PQ2 candidate.

### Memory and profiles

- [ ] **P1 — Run independent public adapter writer-basis replay.**
  Execute the declared all-48 A-factor [public-pack recipe](docs/adapter-public-reference.md)
  and replay retained comparisons with the schema-2 scalar auditor. Authenticate
  any selected GDN writer's own source inputs under
  [authoring intake](docs/adapter-authoring-intake.md).
- [ ] **P2 — Qualify Bonsai 2.5 PTQ1 numerical execution.** Bind explicit
  `--bonsai-2-5 ptq1`, released runtime, workers, placement and cache. Compare
  scalar/NEON logits, complete state, reset, history changes and prefix reuse.
  Keep CPU/FP16 controls separate from K4/V4 service acceptance.
- [ ] **P3 — Qualify Bonsai 2.5 PTQ1 service and rollback.** Prepare a
  source-bound service packet for count/context rejection, interruption,
  fresh-owner replay, explicit native PQ2 recovery and final file verification.
  Follow [application acceptance](docs/validation.md#actual-model-application-acceptance).
- [ ] **P4 — Measure Bonsai 2.5 PTQ1 deployment benefit.** After P2/P3, pair
  adapter-free CPU PQ2/PTQ1 with the same cache, workers and complete answers.
  Verify CPU readiness and retain setup, prefill, decode, end-to-end latency,
  process-memory domains and losing outcomes. Compare automatic PQ2 placement
  on X2 separately. Use owning CI for repeated comparisons.
- [ ] **P5 — Qualify Bonsai 2.5 PTQ1 for daily use.** Close independent human
  quality and comfort, cache/reuse/full context and output, resources, isolation,
  recovery and clean installation before changing automatic selection policy.
  Keep X1/X2 and historical Swift evidence distinct.
- [ ] Qualify source request-timing attribution for active profiles. Add a
  Bonsai 2.5 collector and receipt contract before live capture, keeping the
  original Swift/Orca timing contract tied to its historical source.
- [ ] Qualify the development Qwen reference service only when its 18 GiB runtime
  budget plus 4 GiB host reserve is admissible; retain explicit model selection.
- [ ] Qualify creative/daily/long-context/battery profiles with complete-request
  memory, energy, latency and comfort measurements under [profile policy](docs/hardware-capabilities.md).

## Native context expansion roadmap

- [ ] **M1 — Qualify memory-selected context.** Test paired context/memory child
  arguments, unknown/insufficient/changing RAM, prelaunch admission, Job pressure
  teardown, Retry and UI capacity reporting under the
  [memory contract](docs/swift-memory.md#memory-selected-serving-context).
- [ ] **M2 — Qualify cache-aware accounting and staged 64K/128K windows.** Cover
  selected-cache process/state/checkpoint bounds, native sequential scratch,
  two-cache rollback, full-state restore, adapters, cancellation, quality,
  resources and complete-request latency.
- [ ] **M3 — Qualify the scoped 262,144-token K4/V4 profile.** Test complete
  checkpoints, edited/divergent/reused histories, adapter changes, Stop/Retry,
  resource peaks, ingestion latency and held-out long-range quality. Keep generic
  allocation and FP16 bounds separate.
- [ ] Synchronize runtime/tokenizer, broker admission, capability/readiness and
  UI reporting through exact-source releases; count prompt, reply and template
  reserve without silent trimming. Preflight workload feasibility before selecting
  larger-window captures.
- [ ] Deliver K4/V3 only after a compatible reviewed release opens its separate
  exact-source gate; qualify held-out retrieval, instructions and creative
  continuation at the selected capacities, including adapter effects.
- [ ] Qualify capacity-first CPU placement with the selected cache/reuse path;
  measure distinct usable headroom from omitted NPU payloads and the latency
  tradeoff before reducing fixed memory charges.
- [ ] If allocation measurements identify avoidable retained workspace or overlap,
  remove it and qualify actual usable savings. Credit PTQ1 resident savings and
  unique-page sharing only when measured, without double-counting physical bytes.
- [ ] Qualify packed-attention score reuse across serial heads within
  each worker chunk: exact per-head/state/failure behavior, retained capacities,
  adapters, cancellation and unchanged complete-request performance. The
  [native allocation candidate](docs/swift-memory.md#native-allocation-candidates)
  projects 20 MiB less scratch at 262,144 tokens/four workers; retain conservative
  admission charges until actual usable savings are measured.
- [ ] Qualify native long drafts, whole-edit rejection, undo/redo, recovery,
  source insertion and complete rejected/interrupted-draft restoration. Before
  raising serialized request limits, coordinate Prism server/message/tokenizer/
  worker limits with Runner request/recovery bounds and qualify Unicode/escaped
  byte limits as well as exact token limits.
- [ ] Qualify the default calibrated CoW admission and itemized execution-shape
  ledger (`#14`) for Bonsai 2.5 PQ2/PTQ1 in compiled CI and M1–M3. Compare
  modeled fixed costs, `rsq4kvf`'s `16,896` B/token, mutable tails, shared
  pages, rollback state, Job commit and physical memory. Validate per-packing
  and placement-specific evictable mapped credit only after measured residency
  and recovery. Keep artifact mapping, verified-section handoff and arena
  sealing qualification under `#15`–`#18` and `#41`.

## Bounded calibration and optional precision

Use the [Unsloth principle review](docs/research-register.md#unsloth-calibration-sensitivity-and-evaluation-principles)
to refine W1/W8, Q1 and K1 without switching models or importing an upstream-Qwen
quantization recipe. Use the exact unchanged Bonsai 2.5 graph as the teacher
for execution approximations. Preserve the packed base and defaults, and
schedule calibration after native daily-use acceptance.

- [ ] **U1 — Prepare representative Bonsai 2.5 calibration.** Reuse W1/W2
  and W8 capture intake to define a bounded native manifest with canonical rendered
  token/template identities, adapter/scale, effective Thinking/effort, activation
  basis, graph/profile, token positions and content-group ownership. Cover dialogue,
  creative prose, instructions, Unicode and selected history lengths; keep fit,
  development and untouched complete-answer evaluation groups separate. Reject
  exact duplicate inputs crossing splits regardless of declared IDs, and review
  semantic overlap separately. Retain finite second moments/counts, coverage,
  outliers and explicit missing observations only when a selected consumer needs
  them. Choose one bounded capture and keep retained data specific to the
  selected model and consumer.
- [ ] **U2 — Allocate approximation and recovery by measured sensitivity.** Extend
  W8.1 with a bounded one-site-at-a-time screen using U1 and the same normalized
  inputs: activation-weighted branch error, local output/logit effects and
  changed-prefix drift, optionally paired with per-site KL gap
  (`KL(all) - KL(site = reference)`) and output Softmax-Fisher
  (`E[p_v(1 - p_v)]`) weighting on disjoint U1 splits
  ([LookAtMyQuant sensitivity allocation](docs/research-register.md#small-edits-around-cheaper-execution)). Keep comparative site/rank/policy screens in owner-operated
  CI; device capture selects one predeclared site within its original aggregate
  allowance. Review FFN/projection roles, embeddings/output and
  attention/recurrent boundaries separately. Compare magnitude/uniform choices
  against measured choices before allocating omission groups or recovery rank
  under a fixed net RAM/work budget. Freeze the selection on development data,
  then qualify multi-site composition and complete held-out answers through W8.4;
  stop at a failed local gate. No wider decode of ternary weights can recover
  unavailable original precision, and local sensitivity is no quality guarantee.
  (U2 `schemaVersion: 2` bounded one-site-at-a-time sensitivity screening with
  strict U1 split disjointness, separate role reporting, KL-gap/Softmax-Fisher
  scoring, and exact MCKP vs uniform/magnitude baselines landed locally in
  `bonsai-tools ffn-plan` with unit controls; owner CI and X1/X2 capture/W8.4
  qualification remain open.)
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
  static policy establishes useful benefit and its state-transition costs fit.
- [ ] **U4 — Add multi-token diagnostics without replacing complete-task review.**
  Extend W2/Q1/K1 with bounded teacher-forced top-1 agreement and distribution
  error on common Bonsai 2.5 prefixes, plus separately identified free-running
  divergence and complete sampled continuations. Bind prompts, rendered tokens,
  numerical profile, sampler/seed, reasoning-inclusive caps and termination.
  Keep per-domain/site failures and long-prefix accumulation visible; short
  greedy agreement or a lower mean KLD cannot qualify creativity, instructions
  or a changed sampler. Freeze candidates before held-out review and use the
  owning CI for repeated/counterbalanced scoring, preserving truncated/no-go
  outcomes and source-bound useful-answer latency/resources.
- [ ] **U5 — Validate evaluation machinery independently of candidates.** Extend
  W2/Q1's native evaluator with known-pass, known-fail, malformed, truncated,
  reasoning-only and infrastructure-failure controls for each selected scoring
  path. Bind extraction/tokenization, reference answers/rubrics and scorer source;
  retain original responses when required for independent replay. Keep model
  failures, incomplete outputs and invalid infrastructure distinct, report fixed
  planned/completed/scored denominators and missing outcomes, and cross-check
  selected frozen outputs independently before trusting a score change. Do not
  silently turn parser/timeouts or host contention into answer failures, discard
  losing candidates, or retry a closed owner-device trial.
- [ ] **U6 — Evaluate reasoning and sampling on unchanged Bonsai 2.5.** Bind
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
- [ ] Close selected-profile packed-attention, scalar/NEON, exact quantized
  checkpoint, prefix/adapter/cancellation and discovery-inventory gates. Charge
  scales, rotations, scratch and retained copies; preserve FP32 GDN/conv state.
- [ ] Qualify Prism's explicit `rsq4vf` fitted-value and `rsq4kvf` scale–code co-optimized
  (`K`+`V`, codec v3, `262,144`-token ceiling in source across `prism-inference`,
  `bonsai-cpu-policy`, and `bonsai-broker` release-gate) candidates against
  unchanged `rsq4`: bounded native encoding/whole-request cost and held-out
  quality under K1's source, power and budget controls (hosted CI and live X1/X2 device
  qualification remain pending). Its guarded rotated
  reconstruction improvement and unchanged record size do not qualify answer
  quality or a default change. See the [candidate contract](docs/quantized-kv.md#fitted-value-scale-candidate).
  Screening audit `#1` (`ClampedL2` reference identity) is closed; deferred item `#21`
  (calibrated K-cache mean centering) remains gated behind K1 baseline attribution,
  separate center-vector accounting and held-out answer parity.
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
  coding, random access and decode cost against PTQ1; new codebooks/rotations/
  scales need bounded native layerwise cost and held-out quality preflight under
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

- [ ] Extend checked hardware inventory and model-free plans with truthful
  device/driver/kernel, capacity, backend and effective-placement identities
  under [hardware policy](docs/hardware-capabilities.md).
- [ ] Qualify the bounded X2 thread screen and exact-candidate model smoke.
- [ ] Diagnose legacy headless startup; integrate/release the UCRT candidate
  upstream, qualify exact binaries with Unicode model paths, thinking,
  continuation, adapters and cancellation, then repin under the
  [candidate contract](docs/runtime-candidates/README.md).
- [ ] Qualify scalar/NEON, detected DOTPROD/I8MM, thread topology, wait and power
  choices, with independent fallback and source-bound code generation.
- [ ] Measure event waits versus polling and valid energy telemetry before
  selecting idle/active power policy or claiming energy benefit.
- [ ] Qualify the bounded deterministic profile catalog and live-resource
  admission against independently verified common evidence. Populate reviewed
  profiles and connect serving only after exact-source backend acceptance;
  the current catalog is an offline policy, not an execution permit.
- [ ] Connect truthful requested/effective diagnostics and native Auto controls
  only to qualified profiles and explicit supported subsets.
- [ ] Qualify request-boundary invalidation, complete state migration, driver/
  memory changes, device loss and strict-backend failure without silent replay.
- [ ] Qualify X1/X2 automatic operation, clean installation, pressure, upgrades
  and rollback independently; CPU fallback must retain its own acceptance.

## CPU kernels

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
- [ ] Qualify CPU/prefill changes already consumed by the comparison baseline
  without requiring another repin; release newer candidates with exact source locks.
- [ ] Qualify the [current-source X1 and X2 CPU comparisons](docs/cpu-kernels.md#current-source-comparison-admission).
  Select and independently review two exact revisions with the same reviewed
  adapter-free Bonsai 2.5 PQ2 collector. Produce prebuilt checked arms and a
  source-bound Runner helper, then verify the preparation, positive and rejection
  controls, including admission of Prism 0.1.43's exact collector files and
  rejection of mixed file sets. Verify producer provenance, native resource and
  cleanup supervision, and aggregate/per-arm power. Capture an eligible
  short-request comparison independently on each family.
  Qualify long prefill and the daily-use adapter condition independently.
- [ ] Qualify Prism's retained I8MM activation panels (`05ccb6a`) and grouped
  provisional GDN decode admission (`439e713`). Cover growing, shrinking and
  odd prefill tiles, active-prefix identity and scratch bounds, malformed GDN
  geometry, late-group replay, native ARM64 and feature-disabled arithmetic,
  strict Release analysis/linking and full-model state/logit parity. Compare
  matched X2 complete requests for the selected prefill and decode profiles.
- [ ] Qualify Prism's zero-state pinned WY prefill (`5c9766e`) and grouped FP16
  value scan (`adbb3bc`). Verify positive-zero state, nonfinite input rejection,
  resumed state, packed probability and output bits at cache boundaries, and
  the scalar fallback and bounded NEON stack on native ARM64. Compare cold-prompt
  latency with the default K4/V4 cache and FP16 decode separately on matched X2
  requests. Production linking and complete-model parity remain required.
- [ ] Qualify Prism's grouped K4/V4 decode scale reuse (`74531b4`, `d0871c2`).
  Verify exact F32 weighting and accumulation, zero-scale rows, late-window
  rejection without publication and 64-row block tails across sealed pages
  and the current row. Check native NEON and portable fallback separately,
  including compiled parity and complete-model state. Compare matched X1 and
  X2 short and long requests with the default cache before release and repin.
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
  the explicit tiled-prefill opt-in and published runtime rollback.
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
  controls. Preserve the closed local supervisor-start failure separately; it
  ran no Cargo commands or tests. Preserve matching helper/runtime source identities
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
- [ ] Qualify [grouped dispatch, half widening and exact LUT execution](docs/cpu-kernels.md#grouped-dispatch-hardware-half-widening-and-exact-lut-execution).
- [ ] Qualify [complete-row SDOT, fixed attention lanes and bounded GDN phases](docs/cpu-kernels.md#complete-row-sdot-fixed-attention-lanes-and-bounded-gdn-phases).
- [ ] Qualify [scoped PQ2 validation, tiled Q/K/V and temporal GDN](docs/cpu-kernels.md#scoped-pq2-validation-tiled-qkv-preparation-and-temporal-gdn).
- [ ] Qualify direct PTQ1-by-Q8_K arithmetic separately from original-PQ2 and
  scalar controls; preserve packed scales, transforms, block boundaries and FMA order.
- [ ] Qualify explicit opt-in exact LUT integration. Extend cross-token LUT
  consumers only when attribution identifies useful work; include preparation,
  scratch, scalar/NEON identity and complete-request cost.
- [ ] Bound selected CPU screens to at most four NEON layouts on three shapes
  and at most two exact LUT candidates before choosing further integration.
- [ ] Extend selected cross-token and tiled-prefill consumers only after the
  runtime correctness and current-source CPU comparisons identify a gap.
  Preserve transformed bases, causal state, bounded scratch and rollback.
- [ ] Use signed constant floor division only inside a measured parent hotspot
  with unchanged rounding/rejection and charged setup/dispatch costs.
- [ ] After the selected CPU candidate's acceptance, review
  [ciot T2P weight repacking](docs/cpu-kernels.md#external-layout-and-microkernel-references)
  for a demonstrated projection bottleneck. Resolve reuse permission before
  copying code; charge load-time preparation, peak duplicate weights, cache/file
  identity and cancellation. Preserve all PQ2 codes, signed extremes, scales and
  floating order; do not repeat affine-hoisting work or assume the old tail-path
  traffic problem applies to current Prism.
- [ ] For a selected speech/Prism projection bottleneck, review
  [rten-gemm and KleidiAI packing/tile interfaces](docs/cpu-kernels.md#external-layout-and-microkernel-references)
  for focused Rust reuse/ports. Retain checked DOTPROD/I8MM dispatch, baseline
  fallback, bounded storage and independent arithmetic/state controls; source
  availability and upstream microbenchmarks supply no device benefit verdict.
- [ ] Capture a matched complete-request pair and record promotion or hold;
  update README measurements only after a freshly declared, source-bound capture
  with aggregate/per-arm power and cleanup observations. Surveyed source controls `#22`,
  `#26` and `#28` retain the owning compiled CI and X1/X2 device gates above; deferred CPU
  kernel candidates `#23`–`#25`, `#27` and `#29` stay gated behind baseline bottleneck
  attribution and per-kernel numerical/tail/resource acceptance.

## Adreno Vulkan

- [ ] Qualify Runner's explicit Vulkan launch profile against the pinned worker
  on X1-85 and X2-90. Verify F16 KV admission, CPU-option exclusion and batched
  graph readiness. Qualify the source-bound `vulkan-serving-access-v1` prebuilt
  workflow and verify ICD access, mitigation and teardown under both desktop
  PSEC and direct headless launch policies on each family before model loading.
  Retain losing outcomes.
- [ ] Qualify Prism's X1-85-specific GQA-3 decode, dual-wave Hadamard and 16-token
  GEMM path (`5b8da0a`) and the shared X1/X2 batched graph improvements on a
  reviewed exact-source candidate. Compare submission counts, arithmetic,
  placement, prefill and complete-request latency independently for each family
  before release and repin.
- [ ] Qualify Prism's direct Vulkan logits readback (`902007f`): native Release
  analysis/linking, mapped-buffer and request failure controls, full-vocabulary
  bit parity and X1/X2 complete-request timings before release and repin.
- [ ] Qualify explicit Vulkan/composite placement on the pinned runtime and
  active Bonsai 2.5 profiles. Verify actual placement, admitted weights and
  scratch, complete logits/state, multi-rank adapters, fallback and cleanup.
  Compare whole-layer/graph batching with matched CPU and qualified Hexagon
  serving under TDR, pressure and cancellation controls on X1-85 and X2-90.
  Retain the [historical synchronous per-projection X2 loss](docs/adreno.md)
  as a design limit. Compare bounded fused and
  [decomposed attention](docs/adreno.md#decomposed-attention-candidate) only
  after attributing complete-request cost.
- [ ] Qualify the opt-in native ARM64 OpenCL original-PQ2/Q8_K projection
  pilot under unchanged mitigations, including owning hosted analysis/linking,
  exact input/kernel/device identities, every-block scalar replay and terminal
  cleanup. Prepare a separately locked Vulkan candidate under the
  [Adreno contract](docs/adreno.md); neither path admits GPU serving yet.
  Implemented in source: `AdrenoFamily::{X1_85, X2_90}` and
  `OpenClKernelKind::{BlockDots, Gemv4Row, Gemv8Row, Prefill4Col, FwhtLocal1024}`
  via `opencl_pq2_kernel_source_for` and `opencl_pq2_projection_with_kernel` in
  `src/windows-process/src/native/opencl/projection.rs` (awaiting physical X1
  hardware parity and GPU serving qualification).
- [ ] Bind operation support, effective placement, fallback and transfer ledgers
  to selected graph shapes. Qualify PQ2/PTQ1 and no-/approved-LoRA independently,
  including full-state lifecycle and resources.
- [ ] Compare matched CPU, GPU offload and qualified Hexagon paths with complete
  startup, preparation, transfers, synchronization and request attribution.
- [ ] Optimize measured bottlenecks only, including packed kernels, reusable
  weights, cache/lifetime accounting and bounded scratch.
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
- [ ] Close applicable [signed-runtime/SDK/Windows ABI prerequisites](docs/hexagon-source-audit.md)
  and independent raw-byte replay before expanding a selected device workload.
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
- [ ] Qualify the pinned model-thread initialization/readiness handshake
  and `startup_projection` facts, including failed initialization, CPU/external
  executors, actual resident counts/bytes and Runner's bounded observation
  parser. Cover both Bonsai 2.5 PQ2 and PTQ1 under full and partial admission on
  the supported v73/v81 placements. Bind the receipt to the selected active
  profile and exact runtime.
- [ ] Qualify existing full-FFN chains, sibling packets, multi-tile N=1 and
  tile-major reuse independently. Implement true N>1 prefill only with a supported
  signed solver, causal state, bounded VTCM/DMA and measured total-cost benefit.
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
  benefit justify placement.
- [ ] Extend guarded-Q2/HMX projection controls to broader live activations,
  shapes, tokens, adapters, logits and complete state. Preserve original Q8_K and
  per-128 FMA, every-limb/plane comparisons, selected DSP identity, cleanup and
  source-bound numerical acceptance under [packed arithmetic](docs/hexagon.md#packed-arithmetic-and-graph-state).
- [ ] Qualify [bounded resident projection lookup](docs/hexagon.md#resident-identity-and-bounded-lookup):
  native-Q2/HMX shared-storage geometry, name-sensitive selection, stable handles,
  sibling reuse and complete metadata reservations; native/fallback controls,
  strict Release analysis/linking, signed execution, full-model state/adapters,
  cancellation/resources and matched complete-request benefit.
- [ ] Qualify persistent guarded-bridge session admission through the implemented
  explicit partial placement and whole-request reservation or a separately
  reviewed supported lifetime/fused design. Account for all prompt/output/attempted
  operations; resets must not replenish the terminal cap. Keep the default native-Q2
  persistent-session policy separate from guarded/model-probe controls.

### Promotion sequence

- [ ] **NPU-1 — Prepare the qualification packet.** Freeze Runner/Prism/compiler/
  executable, Bonsai 2.5 PQ2/adapter, X1 or X2 SKU, driver/runtime/catalog and
  DSP identities. Close prerequisites and retain independent raw inputs,
  outputs, hashes, oracles, cleanup codes and driver-owner lifetime policy.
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
  decode, resources, quality and comfort. Charge startup, transfers, RPC and
  synchronization; require the [promotion benefit](docs/validation.md#promotion-criteria)
  and eligible matched power conditions.
- [ ] **NPU-6 — Qualify the explicit application profile.** Release/pin supported
  Rust helpers and signed kernels; verify broker/launcher placement/readiness,
  authentication/counting/one-slot/cancellation, child-only environment, override
  rejection and isolation beyond one Job. Cover clean install, absent/changed
  drivers/runtime, upgrades, pressure and Bonsai 2.5 PQ2 CPU rollback.
- [ ] **NPU-7 — Independently review and promote the scoped release.** Score all
  correctness, adapter, lifecycle, resource, quality, benefit, packaging/isolation
  and rollback gates against one settled source/release/device tuple. Retain
  numerical/human review, supported subsets and no-go cases; requalify after
  relevant identity changes.
- [ ] **NPU-8 — Qualify later expansion separately.** Add common-evidence
  request-boundary CPU/GPU/NPU selection only after backend/resource/fallback
  acceptance. Qualify HMX, PTQ1, X1 and Adreno independently of an explicit X2
  partial-HVX profile.
- [ ] Complete sustained qualification only in an eligible environment where
  setup, every arm, power, cleanup and retention fit the original allowance;
  leave it pending when the laptop budget cannot support it. Keep conditional Hexagon
  NPU, Adreno GPU, async storage lifetime and DCVS/power-scaling gates (`#39`–`#44`)
  deferred unless predeclared workload evidence justifies reopening them under `NPU-1`–`NPU-8`.

## August to November 2026 upstream screening follow-up

Track remaining qualification, conditional candidates and housekeeping from the
51-item screening (`PrismML-Eng/llama.cpp@6447906bf96c1a023980d3453fb59daa6af3bb23`,
`ggml-org/llama.cpp@a956a852c9c8bc1fb07206364838ddef299178c0` and
`vllm-project/vllm@5e51c0ca1041168de7aa9e096982aebaeebabd38`) in the
[screening ledger](docs/research-register.md#august-to-november-2026-screening-ledger).
Reference audit `#1` (`ClampedL2` GDN Q/K normalization) is closed.

### CI and device qualification of landed screening controls

- [ ] Complete owning hosted Source checks and Foundation verdicts for current
  Runner and the pinned Prism source. Qualify the landed screening controls
  under the [promotion criteria](docs/validation.md#promotion-criteria) and
  keep each scoped device gate below.
- [ ] Qualify landed controls on actual weights and X1/X2 hardware within
  predeclared 5-to-15-minute AC/battery-logged allowances:
  - [ ] `#8`: Exercise live long-prefill HTTP Stop/disconnect,
    `Worker::settled_within` and `speech-tts` cooperative `CancelHook` cancellation.
  - [ ] `#14`: Compare `SwiftExecutionShape` and `SwiftExecutionMemoryLedger`
    conservative commit charges against measured Windows Job-object commit across
    M1–M3 (`8K`–`256K`).
  - [ ] `#30`–`#34`, `#36`: Measure complete-cycle suffix speculation
    (`SpeculativeStats` proposed/verified/accepted histograms, `replay_steps` and
    `VerificationLimits` stop/cap truncation) against single-token decode before
    enabling speculation by default.
  - [ ] `#49`–`#51`: Qualify live `bonsai-chat` streaming Markdown prefix retention,
    incremental TTS segmentation and `bonsai-tools` calibration/probe receipts.

### Conditional screening items deferred pending bottleneck or prerequisite evidence

#### Memory, loading and approximate cache

- [ ] **Single-pass verified-handle inheritance, parallel chunked `SHA256` and
  cached Hexagon arenas.** Qualify the shipped Runner/Prism implementation of
  end-to-end section inheritance (`--verified-sections` /
  `OwnedProcess::start_sandboxed_broker_pipe_with_sections` /
  `PipeBackend::connect_stdio_with_sections`), `bonsai-windows-credentials`
  parallel mapped-chunk digest helpers, `bonsai-artifacts` chunked verification,
  and `"SB2HQ2C1"` `NativeQ2ArenaCache`; post-lock Runner commit `4d24ecff`
  wired optional schema-compatible parallel chunked SHA-256 verification and
  `bonsai-tools chunk-manifest` without changing locked model digests. Resolve
  Windows path error 3 from the source-bound 0.3.15 helper's first supervised
  PQ2 generation. The closed workload produced no manifest for PQ2, PTQ1 or
  the projector. Bind each generated manifest to its existing whole-file
  identity before enabling the parallel path in the Bonsai 2.5 lock. Hosted CI,
  full-byte launch hashing verification across all cold/warm paths, and X1
  Oryon device qualification remain open under
  [mapping and startup](docs/swift-memory.md#mapping-and-startup).
- [ ] **#16 — Aligned loading and upload staging reuse.** Process largest tensors
  first, reuse bounded aligned staging and shrink excess capacity once accelerator
  upload or cold-load staging demonstrates a measured bottleneck under the
  [memory contract](docs/swift-memory.md).
- [ ] **#17 — Optional Windows unbuffered direct I/O.** Prototype an aligned
  `FILE_FLAG_NO_BUFFERING` handle with logical seek semantics, CNG digest continuity
  and explicit buffered fallback only if cold model loading is I/O-bound and beats
  the existing mapped path.
- [ ] **#18 — Owned tensor-range mapping, Job-commit credit and host/NPU
  deduplication.** Whole-file read-only `MapViewOfFile` (`>= 4 MiB` `MappedSlice`
  tensor views and `Qwen35::release_executor_resident_host_weights` /
  `TensorBytes::release_mapped` in `prism-inference` `main`, with `bd0b247`
  adding inward page-aligned `VirtualUnlock` working-set retirement via
  `MappedSlice::retire_working_set`) plus `bonsai-cpu-policy`
  `SwiftWeightPacking`, `evictable_mapped_weight_bytes`,
  `HEXAGON_RESIDENT_PQ2_HOST_DEDUP_BYTES` (`2,888,663,040`),
  `private_job_commit_with_mapped_credit`, opt-in `SwiftExecutionShape` /
  `bonsai-chat` `window/context_capacity.rs` live footprint diagnostics and
  default `--admission-policy calibrated-cow` admission are wired;
  selective tensor-range mapping, M1–M3 Job-commit verification, physical-RAM
  watchdog checks and explicit NPU-fault recovery qualification remain open.
- [ ] **#21 — Calibrated K-cache mean centering.** Evaluate subtracting a
  per-layer/head/channel key mean on rotated `K4` only after `K1` baseline
  attribution, with separate center-vector storage/identity accounting and held-out
  answer parity under [quantized KV](docs/quantized-kv.md#qualification-contract).

#### CPU kernel tuning

- [ ] **#23 — Weight-stationary multirow decode.** Evaluate reusing quantized
  activation blocks across multiple output rows on X1/X2, measuring register
  pressure and L1/L2 cache behavior while preserving per-block reduction order.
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
  `bonsai-chat` scanline RGBA box downscaling / chunked BGRX normalization.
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
  batched `2x4` GDN state dots + fused state-only carry flush, all `0 ULP`);
  device crossover benchmarking remains open.)
- [ ] **#25 — Remaining shared activation-preparation consumers.** Extend shared
  transform-and-quantize preparation to remaining recurrent sibling projections
  sharing identical input, basis, width and quantizer. (Recurrent sibling audit on
  `..\prism-inference` `a308b7c` confirmed decode `recurrent_attention` /
  `recurrent_attention_state_only` already group `[&layer.qkv, &layer.gate,
  &layer.beta, &layer.alpha]` via `Transforms::project_group_into_with_executor`
  and tiled prefill already shares `TileReuse` across `[&layer.qkv, &layer.gate]`
  and `[&layer.beta, &layer.alpha]`; device/profile audit of any new consumers
  remains open.)
- [ ] **#27 — Fused GDN `conv1d + SiLU + ClampedL2` pass.** Evaluate fusing causal
  3-tap convolution, `SiLU` and `ClampedL2` Q/K normalization alongside joined BF16
  alpha/beta to cut intermediate traversals while preserving exact `ClampedL2`
  numerics. Implemented in source in Prism (`bonsai-neon-dot` / graph kernels;
  physical X1 hardware measurements and parity qualification remain open).
- [ ] **#29 — Consumer-layout attention probabilities and tail balancing.** Emit FP16
  attention probabilities directly in consumer layout (`[token][head]`) and
  split oversized final head/token tasks via KV-group-aligned balanced
  `partition_heads` and `TileTask` partitioning without changing the FP16
  boundary or reduction order (pinned in Prism `0.1.34`, pending Runner hosted
  CI and X1/X2 parity/throughput qualification) under
  [CPU kernels](docs/cpu-kernels.md#cross-generation-cpu-promotion).

#### Speculative decoding extensions

- [ ] **#35 — Shared target embeddings and LM head for learned drafters.** Share
  transformed embeddings/head with strict tokenizer, basis, scale, adapter and
  feature-order identity checks only after a compatible Bonsai 2.5 drafter is
  available under
  [inference algorithms](docs/inference-algorithms.md#hybrid-cache-reuse-and-speculative-state).
- [ ] **#37 — Checkpointable delayed recurrent updates (`ReplaySSM`).** Include ring
  cursors, pending inputs and materialization boundaries in state identity only if
  measured state-copy traffic justifies `KVBuffer`/`SpecLA`-style delayed recurrence.
- [ ] **#38 — Transactional grammar speculation.** Bind grammar state advancement and
  rejection-sampling masks into the atomic KV/GDN/convolution/sampler rollback
  transaction (`GrammarConstrainedSampler` and `GrammarState` `is_accepting`,
  `accept_candidate`, and `filter_candidates` with atomic rollback integration
  are pinned in Prism `0.1.34`, pending Runner hosted CI and model parity qualification).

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
  locally); Runner `graphics-probe-worker` and extended Vulkan capability
  queries verified on X2E94100. Hosted CI, physical X1-85, pinned lock promotion, and
  production multi-thread NEON complete-request comparisons remain open under
  [Adreno](docs/adreno.md).
- [ ] **#40 — Resource-pressure fused versus decomposed GPU attention.** Resource-planned
  fused (`total_seq <= 512`) and 3-stage decomposed/pipelined SPIR-V 1.6 kernels with
  QGLC-safe binary16 probability rounding and explicit pipeline barriers implemented and
  verified live on X2-90 in `..\prism-inference\tools\adreno-vulkan`; hosted CI, X1-85,
  complete serving latency vs CPU, and sustained TDR/pressure gates remain open.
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
  SHA-256 `SB2HQ2C1` arena cache I/O;
  physical NPU device qualification remains open.)
- [ ] **#42 — Pipelined DMA, HVX preparation and HMX chunkwise GDN.** Screen
  arithmetic-preserving DMA overlap first under the
  [immediate steps](#immediate-next-steps-from-upstream-research). Gate HMX FP16
  GDN intermediates under a separate numerical profile with a small-token
  CPU/HVX fallback. Require a `T15` Crouzeix
  [numerical-range error certificate](docs/open-math-conjectures.md#gated-deltanet-non-normal-stability-and-recurrent-state-capacity)
  for any truncated-Neumann chunkwise approximation.
- [ ] **#43 — Device-side explicit async storage fences.** Extend implicit-storage
  dependency tracking and terminal-completion transfer batching to Adreno/Hexagon
  async arenas (CPU `GraphAllocator` multi-hop view/alias liveness is already landed).
- [ ] **#44 — Sustained versus burst accelerator DCVS/HMX power policy.** Compare
  sustained versus burst clock/power modes on X1/X2 using complete-answer latency,
  energy/charge delta and thermal comfort rather than peak microbenchmark clocks.

## Survey ideas outside the current laptop backlog

- [ ] **F1 — Conditional research.** After a useful verifier and compatible
  published auxiliary exist, screen trained parallel/phrase proposals — including
  Apache-2.0 [`DSpine`](docs/research-register.md#speculative-decoding-kv-free-context-and-confirmed-low-roi-controls)
  (`arXiv:2609.36173`, conditional on a compact Bonsai-compatible draft),
  compact extracted native `Qwen3.8` `draft-mtp` heads,
  [Test-Time Speculation](docs/research-register.md#speculative-decoding-kv-free-context-and-confirmed-low-roi-controls)
  (`arXiv:2605.09329`), and [Architectural Sampling](docs/research-register.md#decoding-samplers-and-test-time-scaling)
  (`arXiv:2610.01687`) — with admitted native resources and full stochastic target
  verification. After a useful fixed chain, consider scheduling, rejected-suffix
  conditioning or overlap only with required target features and independent hardware
  capacity under the [research scope](docs/research-register.md#research-catalog).
  (`Dynamic Evaluation / Gradient TTT` on `Qwen3.8-27B` is **closed low-ROI** per
  `arXiv:2610.33025` `<1%` gain on GDN hybrids.)
- [ ] Reopen exact full-precision weight codecs only for a suitable measured
  bottleneck; exact FP16 KV codecs only for material selected-context traffic;
  transfer/inactive-session codecs only for a selected capacity or transfer need.
- [ ] Reopen approximate checkpoint omission only if exact reuse and suffix
  recomputation cannot meet a demonstrated need. Wide trees, SVD caches and sparse
  indexes need a measured bottleneck and bounded native benefit.
- [ ] Consider [learned corpus retrieval and clustered vector indexing](docs/research-register.md#conditional-learned-corpus-retrieval)
  (including KeyNet/SupportNet routing and native Rust SuperEMeans-style
  dimension-pruned EMA centroid clustering for IVF/partitioned indexes) only
  after embeddings are justified and vector search or index construction is a
  measured bottleneck; qualify passage relevance, cluster balance and
  scanned-vector query latency (including dead-cluster revival tuning),
  complete-task cost, resource bounds and exact-scan fallback on X1/X2.
- [ ] After portable-update acceptance, design a separate signed-metadata trust
  extension using the [tough/TUF reference](docs/research-register.md#reliability-and-distribution-references).
  Specify publisher key custody/rotation, trust bootstrap, expiry/clock and offline
  behavior, rollback/freeze rejection and recovery before changing release
  publication or the installed updater. Current checksums remain within GitHub's
  trust boundary; this research does not establish signing or authenticity.
- [ ] **Closed 2026 foundational-proof research boundary.** Keep the October–November 2026
  Anthropic, OpenAI and Google Cogentic proof releases (RH/GRH, Navier–Stokes,
  `VP != VNP`, `ETH`, `omega = 9/4`, sub-`n log n` FFT, `3SUM`/`APSP`, factoring/games
  recorded in [open math conjectures](docs/open-math-conjectures.md)) closed for
  inference-engine implementation unless a finite-size, numerically stable,
  low-constant construction fits the active graph and matched-power acceptance gates.

## Future Qwen MoE migration

- [ ] After Qwen 4 and the corresponding Bonsai upgrade are available,
  authenticate actual architecture/artifacts and establish native Rust support.
- [ ] Evaluate justified expert capacity/tiering and download-space preflight
  under the [conditional MoE design](docs/model-selection.md#conditional-future-bonsai-moe-design)
  (using `OpenAI 110` weighted `k`-server competitive bounds in
  [open math conjectures](docs/open-math-conjectures.md#kv-compression-dimension-reduction-online-paging-and-space-time)
  only as a conditional reference for large-`k` tiered expert/KV eviction while
  preserving deterministic policy controls), then qualify state/resources,
  quality, Stop/Retry, cleanup, native application behavior and practical benefit
  with explicit Bonsai 2.5 rollback.

## Deferred Prism migration

- [ ] Reopen broader Prism work for an active Runner dependency or selected milestone;
  close reference provenance/backend, geometry/performance and Windows-source
  inventories under [conformance](docs/prism-upstream-tests.md).
- [ ] Replace remaining numerical/codec operations, callbacks, backward graphs,
  importance encoders and owned `qb-*` APIs when selected.
- [ ] Replace selected chat/parser/template/tokenizer and capability/server
  conversions with complete independent source contracts.
- [ ] Replace selected acquisition/CLI/model/session/architecture/state/concurrency
  APIs with independently qualified native implementations.
- [ ] Close selected DSpark, LoRA conversion/merge/inference, grammar and safe
  public ABI work, preserving approved corrections and compile-only scope.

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
  current MSVC/LLD paths under [source, power and budget controls](docs/validation.md).
  Require correctness, packaging acceptance and measured build-time benefit before adoption.
- [ ] Evaluate a published MXC ProcessContainer feature that exposes PSEC
  environment and schema support without unrelated SDK backends. Bind the exact
  release, compare Windows ARM64 dependency and build footprints, and verify
  existing sandbox and Job enforcement on X1 and X2 before changing the pin.
- [ ] Reopen wgpu backend removal or archive splitting only for demonstrated
  need and support/device/fallback/build-size acceptance under the
  [dependency audit](docs/dependency-audit.md).
- [ ] Integrate candidate speech SIMD projections, parallel projections and
  four-frame streaming into serving before model
  qualification (source support implemented for `bonsai-speech-tts` and
  `bonsai-speech-asr` `--threads` / X1 cluster-aware budgets, bit-exact non-FMA
  SIMD kernels, 4-frame frontend and batched causal prefill/encoder; model and
  device qualification remain open); qualify direct `memchr` transport scans
  independently.

## Optional agents

- [ ] After creative-chat qualification, evaluate OpenCode, then Aider, through
  a bounded authenticated inference bridge.
- [ ] Qualify MXC ProcessContainer isolation for agents/plugins/hooks/descendants
  with `allowDaclMutation:false`, file/reparse/handle/subprocess/network bypass
  checks and no unsandboxed fallback. Qualify a separate-kernel VM tier separately.
