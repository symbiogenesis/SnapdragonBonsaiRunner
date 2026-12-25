# Completion log

This log summarizes retired entries. [PLAN.md](../PLAN.md) tracks the remaining
work and links to the acceptance contracts.

## 2026-12-25

- **Enabled safe, high-confidence default-off X1/shared acceleration features across Prism (`14c5ab38`, `db3cb2e3`, `01b8fca5`, `ce008fed`) and Runner (`bea6495a`) while preserving automatic fallbacks and `v0.1.62` compatibility**:
  - **Prism defaults flipped on**: `AdaptiveGateConfig::default().adaptive_width = true` (`src/speculative.rs`), `NativeQ2Executor::new().tiled_n_gt_1_prefill = true` with automatic `N = 1` fallback on `v73` DMA32/VTCM/buffer/V2 ABI limits and `.with_tiled_n_gt_1_prefill(false)` opt-out (`tools/hexagon-runtime/src/native_q2.rs`), `VulkanBatchedConfig::default()` enabling `fuse_gdn_gates`, `compact_sampled_top_k`, `use_coopmat_prefill`, and `use_chunkwise_gdn_prefill` (`tools/adreno-vulkan/src/graph.rs`, keeping `verification_tile_tokens = 0`), and `prism-inference-server` enabling `vulkan_compact_sampled_top_k` by default on `--placement vulkan` (`server/src/native_child.rs`).
  - **Runner compatibility**: `bonsai-broker` readiness (`src/broker/src/launcher/identity.rs`) accepts both omitted (pinned `v0.1.62`) and default-enabled `vulkan_compact_sampled_top_k: true` on `--placement vulkan` (upgrading to `CompactSampledTopK`), while still rejecting `Some(false)`, invalid capability combinations, and non-Vulkan flags.
  - **Intentionally kept off**: X2-only `NativeQ2ResidencyPolicy::FullModel16Arena` (X1 `v73` caps at 6 arenas/27 layers), separate-weight `-mtp.gguf` MTP speculation, restrictive `serial_hybrid_prefill`, `experimental-early-row-park`, and behavioral/quality locks (`config/zwz2-mmproj.lock.json`, `config/daisyrose-lora.lock.json`, `config/swift-lora.direction.json`). `bonsai-chat` desktop launcher defaults (`rsq4kvf`, `hexagon_poll_ms=2`, `prompt-end-and-latest`, `cpu-prefill-tokens=16`, `wy-f32`, `spec-type=suffix`) were already enabled in `tools/bonsai/src/chat_launch.rs`.
  - **Verification** (local build/unit tests only; no physical X1/X2 device benchmarks or hosted CI; continuous power unobserved between endpoints):
    - Prism (`2026-12-25T22:38:27Z`→`22:47:49Z`, 562.8s, AC offline, charge 48%→45%): `cargo fmt --all -- --check` exit 0; `prism-inference` `speculative::tests::` 24/24, `runtime::sampled_speculation::` 18/18; `bonsai-hexagon-runtime` 117/117; `bonsai-adreno-vulkan` 107/107 (+13 ignored); `prism-inference-server` 126/126; scalar `--no-default-features --lib` exit 0; Release Clippy `--all-targets -- -D warnings` 4/4 exit 0.
    - Runner (`2026-12-25T22:51:09Z`→`22:52:55Z`, 105.5s, AC offline, charge 43%→42%): `check_owned_languages.ps1` exit 0 (from prior run `task-214`/`task-218`); `cargo fmt --all -- --check` exit 0; `bonsai-broker` `launcher::identity::` 24/24, `launcher::tests::` 65/65; Release Clippy `--all-targets -p bonsai-broker -- -D warnings` exit 0.

- **Completed 8-worktree parallel inference-acceleration fan-out (29 feature commits: 23 Prism `6f3eb9c2..35ad9773`, 6 Runner `e6329f9d..5429ed36`) with unified integration lane (89/89 focused tests passed across 9 crates; Release Clippy `--all-targets -- -D warnings` 5/5 Prism + 4/4 Runner; Prism scalar fallback `--no-default-features --lib` and Runner `check_owned_languages.ps1` passed; physical X1/X2 device benchmarks, hosted CI, and promotion gates remain open)**:
  1. **Lane 1 — MTP zero-serial-fallback & fast drafter (Prism `9c6752d7`, `de9061aa`, `9457a2f2`)**: Added reusable `verification_pre_head` capture on `TiledPrefill` + `Qwen35::last_batch_pre_head_row` eliminating alternating serial fallbacks in folded/batched MTP verification, grouped 6-head NEON `MtpDraftBlock` attention + fused SwiGLU-Hadamard + `step_greedy_into` argmax fast path, and opt-in `CpuSpeculationMode::Mtp` session/worker/readiness plumbing (`"cpu_speculative_mode": "mtp"`).
  2. **Lane 2 — CPU decode & prefill microkernels (Prism `8bd813b1`, `df4389f4`, `15dd7baa`, `dbbb4d96`, `0d8e5246`)**: Added SVE 8-row and K-tiled 16-row PQ2 decode kernels (`has_sve()` dispatch with NEON/DOTPROD fallback), 16-row decode worker alignment (`rows >= 16*workers`), K-tiled 16-row I8MM/SDOT prefill kernels (`dot_rows_16`), 16-row prefill tile scheduling, and fused zero-alloc block-1024 RMSNorm+Sign+WHT-1024+Q8_K/Q8_0 prep.
  3. **Lane 3 — GDN, K4/V4 KV & batched LoRA (Prism `fc9f8e6a`, `25367977`, `40086dbc`, `e566e430`)**: Fused single-pass 8-row WY chunkwise GDN prefill with L1 staging and unrolled NEON solve, `pldl1keep` 3-row lookahead prefetch for 8-row GDN decode, 8-token batched NEON LoRA `B` + multi-token batched `A/B` kernels with scalar fallback, and 4-record `pldl1keep` prefetch + 4-active-row unrolled V4 grouped KV accumulator.
  4. **Lane 4 — Adreno Vulkan whole-graph shaders (Prism `460528de`, `0d5e7de8`, `e613653c`, `d010157b`)**: Extended `DecodeCbCacheKey` to multi-token recurrent verify tiles (`t_len=1..=9`, `AllLogits`), added single-pass fused Gate+Up+SwiGLU+H1024 decode shaders for PQ2/PTQ1 (4 KiB LDS), added `VK_KHR_cooperative_matrix` `PTQ1_0` FP16 prefill GEMM (8.7–20.5 KiB LDS), and added opt-in GPU chunkwise WY GDN prefill shader (`C=16, D=128`, 20.16/20.67 KiB LDS).
  5. **Lane 5 — Hexagon NPU prefill, 16-arena & LoRA fusion (Prism `a2ac1b15`, `14388e65`, `f6dcdc85`, `0fce098d`)**: Wired opt-in `N>1` tiled prefill planning/dispatch into `NativeQ2Executor` (default `false`), added `NativeQ2ResidencyPolicy::FullModel16Arena` + `plan_full_model_v81_resident_projections` (`SB2HQ2C1`-compatible, preserving 168-tensor/6-arena default), admitted sign-folded ±1 Hadamard FFN chains in prefill and projection accounting, and added multi-rank LoRA FFN chain methods on `Pq2ProjectionExecutor`/`NativeQ2Executor`/`CompositeProjectionExecutor`/`PlacedProjectionExecutor`.
  6. **Lane 6 — ViT attention, NEON top-k & adaptive width (Prism `f61aa2a6`, `83fd8915`, `5ceff422`)**: Added 8-query NEON ViT attention + fused residual LayerNorm + preallocated tile buffers, 16-wide threshold-pruned NEON top-k scan for `SwiftSampler`, and opt-in `AdaptiveWidthController` wired into `sampled_speculation`.
  7. **Lane 7 — Speech TTS & ASR acceleration (Runner `4c6a2e8d`, `7ee26a13`, `14221e29`)**: Added 8-row activation-reuse NEON kernels (`Q8_0`/`Q4_K`/`Q6_K`/`F16`/`F32`), `widen_f16_eight`, and 8-row worker alignment in `bonsai-speech-tts`, vectorized unpacked `conv_post` + single-pass finite-clamp PCM + stack task array in DAC codec, and 8-row aligned matmul worker splits in `bonsai-speech-asr`.
  8. **Lane 8 — Broker & policy plumbing (Runner `d99796f0`, `387b7854`, `51e0ec6b`)**: Added opt-in `SpeculativeMode::Mtp` and `AcceleratorTrialOptions` (`--hexagon-full-residency`, `--hexagon-prefill-n-gt-1`, `--vulkan-coopmat-prefill`, `--vulkan-chunkwise-gdn`, all default off) with fail-closed readiness authentication and preserved X1 (`8/12`) / X2 (`8/16`) budgets.
  - **Integration lint/fmt & test-fix commits**: Prism `6d4ef6c6`, `35ad9773`; Runner `5d25be6a`, `5429ed36`. All 8 worktrees and `fanout/*` branches retired.
  - **Unified verification records** (pinned `nightly-2026-12-25`, `aarch64-pc-windows-msvc`, `CARGO_INCREMENTAL=0`, shared external temp target dirs all removed; continuous power unobserved between endpoints):
    - Phase 1 Clippy/fmt/language (`2026-12-25T20:54:31Z`, 150s): `check_owned_languages.ps1` exit 0, Runner Release Clippy 4/4 exit 0. AC offline, saver off, charge 63%→63%.
    - Prism Clippy/scalar retries after batch fixes (`task-184` 32s, `task-211` 38s, `task-247` 54s, `task-273` 79s, `task-288` 82s, `task-307` 99s): Prism scalar `--no-default-features --lib` exit 0; Prism Release Clippy `--all-targets -- -D warnings` 5/5 exit 0; `cargo fmt --all` clean on both repos.
    - Focused tests (`task-312`, `22:02:32Z`→`22:17:00Z`, 868s, AC offline, saver off, charge 60%→57%→55%): 86/89 passed (`bonsai-neon-dot` 7/7, `prism-inference` 29/30, `bonsai-adreno-vulkan` 9/9, `bonsai-hexagon-runtime` 4/5, `prism-inference-server` 2/2, `bonsai-speech-tts` 19/19, `bonsai-speech-asr` 3/3, `bonsai-cpu-policy` 2/2, `bonsai-broker` 6/7).
    - Test expectation fixes (`task-356`, `22:18:38Z`→`22:24:32Z`, 355s, AC offline, saver off, charge 54%→52%): `prism-inference` `step_greedy_into_matches_full_logit_argmax_and_rejects_nonfinite` 1/1, `bonsai-broker` `mtp_speculation_readiness_requires_exact_mode_and_pre_head_bytes` 1/1, Release Clippy on those 3 touched crates exit 0, `fmt --check` exit 0 on both repos; `bonsai-hexagon-runtime` 0/1 (`tight_exec` budget below `N=1` admission).
    - Final hexagon fix (`task-380`, `22:25:37Z`→`22:26:45Z`, 69s, AC offline, saver off, charge 52%→51%): `bonsai-hexagon-runtime` `tiled_n_gt_1_prefill_falls_back_cleanly_on_v2_abi_unknown_arch_and_tight_buffer` 1/1, Release Clippy exit 0, both `fmt --check` exit 0. Total: **89/89 focused tests passed**. All 3 external temp target dirs (`PrismAccelInt-b4e0a8c227`, `PrismScalarInt-b4e0a8c227`, `RunnerAccelInt-b4e0a8c227`) removed.

## 2026-12-14

- **Completed 8-worktree parallel fan-out, closed all 16/16 pending compiled daily-use controls, and passed Release-profile Clippy (`14/14` workspace crates)**:
  1. **Long-chat token tracker & Writing Context (`chat-ui`)** (`8719d2a2`, `9f93bc0e`): Added incremental committed-history token tracking across append/eviction/compaction plus `MemoryStore` appendix/blank-line boundary, DPAPI, opt-out, branch ownership, draft recovery, retrieval conflict/adversarial, and mid-reply Stop/opt-out tests; passed in `bonsai-chat` (`context::tests::` 11/11, `window::context_capacity::tests::` 22/22, `window::persistence::tests::` 40/40, `conversation_retrieval::tests::` 6/6, `window::background_tests::` 24/24).
  2. **Desktop Stop/Reload/Retry, Lightbox & fixed-document UI controls (`chat-ui`)** (`4edfd17a`, `6ee4edc2`, `b54c5686`, `d5b4e9ad`): Added unified Stop/Reload/Retry desktop sequence control, Lightbox zoom/fit/export/texture-reuse, and live Light/Dark + 14/16/24 pt fixed-document UI checks; passed in `bonsai-chat` (`window::iteration_ui_tests::` 16/16, `window::lightbox::tests::` 3/3, `window::image_ui_tests::` 7/7) alongside `startup::tests::preparation_cleanup_failure_is_terminal_after_one_stop_attempt` (1/1). Live X1 window and packaged DX12 runs remain open.
  3. **Broker ETW tracing, canonical pipe & HTTP 400 recovery (`windows-process`, `broker`)** (`7fcfa8b6`, `d9117e40`): Added ETW markers, `TraceScope`, `DeliveryTrace` 128-group cap, WPR XML contract tests, HTTP 400 control-token recovery without backend contact, and canonical compact/escaped/padded pipe round-trip; passed in `bonsai-windows-process` (`6/6`, including `native::etw::tests::` 2/2 and 4 `daily-use-readiness.md` controls) and `bonsai-broker` (`12/12`: `trace::tests::` 4/4, `pipe_transport` 1/1, `launcher` NQ-1 3/3, `integration control_tokens::` 4/4). Live WPR/WPA PMU and warm Prism X1/X2 measurements remain open.
  4. **Offline profile classes & `StaleEvidence` emission (`cpu-policy`)** (`649bf873`, `2328ab58`): Fixed `FallbackReason::StaleEvidence` emission in `catalog::select` and added offline `ProfileClass` (`Creative`/`Daily`/`LongContext`/`Battery`) with frozen resource/responsiveness ceilings decoupled from live serving; passed in `bonsai-cpu-policy` (`29/29`: `hardware::tests::` 8/8, `hardware::ranking::tests::` 9/9, `hardware::catalog::tests::` 7/7, `nariq` 5/5).
  5. **Foundation archive checks & policy-derived readiness (`ci`)** (`595012e9`, `43e46c45`, `bc071ba9`): Added `--prism-foundation-archives` verification and `policy.rs` policy-derived expectations/allowed skips/dynamic pending reporting; passed in `bonsai-ci` (`24/24`: `command::source_readiness::` 20/20 + 4 `daily-use-readiness.md` controls). Hosted C1/L1/R2 archive runs remain pending.
  6. **K1 responsiveness ceilings & U1 overlap leakage (`tools`)** (`9224608c`, `f1857754`, `8383716d`): Enforced K1 direct absolute-responsiveness ceilings/`capacityLedUsabilityPassed` gate and U1 normalized-duplicate + lexical-shingle semantic-overlap leakage rejection; passed in `bonsai-tools` (`kv_promotion::tests::` 7/7, `calibration_manifest::tests::` 6/6).
  7. **U5 scorer validation & U4 sampled continuations (`tools`)** (`9bafb4b3`, `b5c8e7e0`): Added `failureCounts` (`modelFailures`/`infrastructureFailures`) separation, digest-binding tests across valid/truncated/reasoning-only answers, offline blinding/anchor-calibration controls, and `sampled-continuation-compare` CLI command + unit tests; passed in `bonsai-tools` (`creative_review::tests::` 9/9, `native_reference::teacher_forced::` 6/6, `integration cli::creative_review_` 4/4).
  8. **Doctor Job teardown, T15 Crouzeix, B25-2 & `evidence-archive` (`tools`)** (`ca707b99`, `c9127c4d`, `7e5c4a3c`): Added live-timeout Job teardown + positive schema-v2 `outputPath` receipt tests, pure-Rust T15 Crouzeix numerical-range certificate, B25-2 base-length preflight, and slash-form UNC rejection + bundle retry tests; passed in `bonsai-tools` (`doctor::tests::` 11/11 + 1 ignored subprocess helper, `calibration_metrics::tests::` 13/13, `gguf::mtp::tests::` 7/7, `chat_package::bundle::tests::` 11/11, `native_qualification::request_timing::tests::` 7/7, `ffn_plan::tests::` 11/11, `speech_evaluation::word_error::tests::` 3/3, `integration cli::evidence_archive_roundtrips_through_packaged_cli` 1/1, plus 7/7 `daily-use-readiness.md` controls).
  - **Closed local integration-lane records** (shared build cache; external scratch removed; continuous power unobserved between endpoints):
    - `#1` (`e39cd6b6`, 900s cap, `2026-12-15T04:12:27.50Z`→`04:24:43.92Z`, 736.42s): stopped early; passed `fmt`, `check_owned_languages.ps1`, 6-crate dev Clippy, `bonsai-windows-process` 6/6, `bonsai-cpu-policy` 29/29, `bonsai-broker` 12/12; failed `bonsai-ci` `source_readiness` 19/20 (1 mock-lock fixture). AC offline, saver off, charge 67%→60%.
    - `#2` (`bc071ba9`, 900s cap, `04:26:50.38Z`→`04:37:10.21Z`, 619.83s): passed `bonsai-ci` 24/24, `bonsai-tools` 7/7 pending controls; failed `kv_promotion` 4/7 (mock blind pins). AC offline, saver off, charge 60%→54%.
    - `#3` (`ee5e43e5`, 600s cap, `04:38:14.80Z`→`04:44:27.58Z`, 372.78s): failed `kv_promotion` 4/7 (`blindPacketSha256` binding). AC offline, saver off, charge 54%→51%.
    - `#4` (`8383716d`, 600s cap, `04:46:03.03Z`→`04:50:52.07Z`, 289.03s): passed all `bonsai-tools` lib+integration targets above and Release Clippy 14/14; failed `bonsai-chat` (3 assertions). AC offline, saver off, charge 51%→50%.
    - `#5` (`62502bec`, 600s cap, `04:52:38.62Z`→`04:56:47.49Z`, 248.87s): passed `conversation_retrieval` 6/6, `inline_card_and_lightbox`, and Release Clippy 14/14; failed `bonsai-chat` (2 assertions). AC offline, saver off, charge 50%→48%.
    - `#6–#12` (`86c42a42`..`1b766251`): intermediate `bonsai-chat` UI test alignment iterations (`iteration_ui_tests` 16/16 and `lightbox` 3/3 passed).
    - `#13` (`37cbeeeb`, 600s cap, `05:17:09.60Z`→`05:18:12.35Z`, 62.74s): passed `bonsai-chat` 129/130 and Release Clippy 14/14; failed `fixed_document` at `CopyButton` animation `max_steps`. AC offline, saver off, charge 43%→43%.
    - `#14` (`b54c5686`, 600s cap, started `05:19:56.13Z`, AC offline, saver off, charge 43%): cancelled after ~8s before compilation due to script defect.
    - `#15` (`b54c5686`, 600s cap, `05:20:30.25Z`→`05:21:20.55Z`, 50.30s): passed `fmt`, `check_owned_languages.ps1`, `bonsai-chat --no-run`, Release Clippy 14/14; failed test-binary metadata filter (`kind=bin`). AC offline, saver off, charge 43%→42%.
    - `#16` (`b54c5686`, 600s cap, `05:21:49.47Z`→`05:22:28.56Z`, 39.08s): passed `fmt`, `check_owned_languages.ps1`, `bonsai-chat` 129/130, Release Clippy 14/14; failed `fixed_document` at `image_ui_tests.rs:524` (`900px` height clipped 16/24 pt display math). AC offline, saver off, charge 42%→42%.
    - `#17` (`d5b4e9ad` + Prism `41e60cf`, 600s cap, `05:24:23.04Z`→`05:28:07.03Z`, 223.99s): exited 0; passed `fmt --check`, `check_owned_languages.ps1`, all 9 `bonsai-chat` filters (`130/130`), Release Clippy (`14/14` workspace crates, 0 warnings), `bonsai-speech-tts --lib` (34/34 across 5 S1 filters), `bonsai-speech-asr --lib --features rust-service` `--no-run` (0 passed / 136 filtered on those 3 filter names), and Prism `bonsai-gguf` `stream_index_reads_sparse_gguf_across_four_gib` (1/1 on `+nightly-2026-11-09`). AC offline, saver off, charge 42%→41%.
- **Closed Bonsai 3 model-free ARM64 preparation** ([PLAN](../PLAN.md#future-qwen-moe-migration)):
  Runner `gguf::split::tests::*` (3/3) passed on `nightly-2026-12-12` at `d2d1b7c4` (`bonsai_tools-3c6ef4773161e832.exe` SHA-256 `383d3e843c7314e5872a4a917b8822131d9a74b00d46afc2a047aa916f3b093e`), and Prism `qwen4_reference::*` (3/3) passed on pinned `nightly-2026-11-09` at `41e60cf` (`tokenizer-f75431cbce60fd56.exe` SHA-256 `180a8a2467d9dcdb584c3b48f0e9b2a07c6925e8ff6b03ba103633a9d4362692`; `graph-23b78b5ca5d46f4d.exe` SHA-256 `da55c3f168e1c60ceb81fff4b0ec4c749587c19fb57fddb812dd295af8a0cf30`). Release-time candidate authentication and CPU parity remain open.
- **Closed `bonsai-audio` BS.1770-4 / EBU R128 verification** ([loudness.rs](../src/audio/src/loudness.rs)):
  All 6 `loudness::tests::ebur128_oracle_*` and `listening_copy_*` controls passed (`eefe4526`), verifying integrated/momentary/short-term/LRA, sample/true-peak ceilings within FIR filter tolerance, PCM16 rounding, and 1-LSB traceability to unmodified inputs across 16/24/48 kHz.
- **Completed six-worktree parallel fan-out and unified integration passes**:
  1. **Revision-specific executable pinning** (`1d47f660`, `82cdedf6`): Added `Protect-RevisionExecutable` and `Remove-PinnedExecutable` in [WeightEditing.Common.psm1](../scripts/weight-editing/WeightEditing.Common.psm1) and wired mutable `target/` pinning across all 5 weight-editing drivers; all 24 [Test-WeightEditingScripts.ps1](../scripts/weight-editing/Test-WeightEditingScripts.ps1) cases passed with zero warnings.
  2. **Read-only `source-readiness` receipt verification** (`10b8639a`, `1c392cdd`, `88fb5ba7`): Added [receipts.rs](../tools/ci/src/source_readiness/receipts.rs), `--receipt-reviews`, and `readinessSummary` in `bonsai-ci`; all 10 `command::source_readiness::*` cases passed. Hosted C1/L1/R2 archive runs remain pending.
  3. **Extended Doctor inventory** (`4caab022`): Added `FirmwareIdentity` (`bonsai-windows-process`), `PinnedRuntimeInventory`, and fail-closed `SignedBackendReadiness` in [doctor.rs](../tools/bonsai/src/doctor.rs); `native::host::tests::firmware_identity_requires_at_least_one_observed_bios_field` and all 5 `doctor::tests::*` controls passed. Independent hardware SKU and Job teardown checks remain open.
  4. **Offline UI worker private storage & `PathLock` guards** (`9066c036`, `d2d1b7c4`): Enforced 64 MiB / 1,024-entry `WorkerStorage` limits across `markdown_service`, `audio_import/isolated`, and `attachment_import/isolated`; `bonsai-windows-process` (2/2) and `bonsai-chat` (4/4, including `PathLock` nested rename/deletion/reparse rejection + sibling publication and `WorkerScratch` budget exhaustion) passed. Contained AppContainer device checks remain open.
  5. **Fixed-document Markdown/LaTeX/SVG regression** (`215111e1`, `05517b79`, `aeb48ab9`, `b7d0b513`): Added [fixed_document_tests.rs](../src/markdown/src/fixed_document_tests.rs) covering headings 1–6, nested styling/lists/tasks/tables, inline & display LaTeX, static SVG rasterization, inert `<script>`/external-URL fallback, and malformed/streamed input; both tests passed (`2/2`). Live UI theme/Lightbox/export checks remain open.
  6. **Automated offline scorer replay** (`7d6ab3c9`): Added `evidence-archive offline-replay` in [replay.rs](../tools/bonsai/src/evidence_archive/replay.rs) (manifest restore, PE/SHA-256 evaluator binding, verdict comparison, 1-byte tamper rejection, disposable cleanup); both model-free tests passed (`2/2`). Real historical packet replay per consumer remains open.
  7. **Previously pending Tools controls**: All remaining PLAN integration-attempt cases (tokenizer, FFN, W1, DR-G2, stacking, automatic edit, ASR/TTS edits, GGUF split, control inventory, and P1 producer intake) passed in `bonsai-tools` (`24/24`).
- **Closed local integration-lane records** (all external scratch removed; continuous power unobserved between endpoints):
  - `7d6ab3c9` (900s allowed, 660s est): exited 1 at 36.76s (`bonsai-audio` 5/6; `0.0` dB `ebur128` tolerance failure); AC connected, saver off, charge 93%→93%.
  - `eefe4526` (900s allowed, 660s est): exited 1 at 48.6s (`bonsai-audio` 6/6 passed; `bonsai-markdown` 0/2); AC connected, saver off, charge 93%→93%.
  - `82cdedf6` + Prism `41e60cf` (900s allowed, 540s est): exited 1 at 325.02s (passed `fmt`, `check_owned_languages.ps1`, `Test-WeightEditingScripts.ps1` 24/24, `bonsai-audio` 6/6, `bonsai-windows-process` 1/1, `bonsai-tools` 23/23, Prism `qwen4_reference` 3/3; failed `bonsai-markdown` 1/2, `bonsai-ci` compile, `bonsai-chat` compile); AC connected, saver off, charge 94%→93%.
  - `d2d1b7c4` (600s allowed, 150s est): exited 1 at 228.01s (passed `fmt`, `check_owned_languages.ps1`, `Test-WeightEditingScripts.ps1` 24/24, `bonsai-audio` 6/6, `bonsai-windows-process` 2/2, `bonsai-tools` 24/24, `bonsai-chat` 4/4; failed `bonsai-markdown` 1/2, `bonsai-ci` compile); AC connected, saver off, charge 94%→94%.
  - `9e4b1044` (600s allowed, 120s est): exited 1 at 88.73s (passed `fmt`, `check_owned_languages.ps1`, `bonsai-markdown` 2/2, strict `clippy --all-features --lib --bins --tests -- -D warnings` across all 6 crates; failed `bonsai-ci` 9/10); AC connected, saver off, charge 95%→95%.
  - `88fb5ba7` (300s allowed, 45s est): exited 0 in 28.67s (passed `fmt`, `check_owned_languages.ps1`, `bonsai-ci` 10/10, strict `bonsai-ci` Clippy); AC connected, saver off, charge 95%→95%. Release Clippy and hosted Foundation/Source checks remain open.

## 2026-12-13

- Added [native LaTeX math](ui-architecture.md) to assistant replies with offline typesetting, source fallback and bounded inline and display rendering.
- Integrated Prism's [packed projections, GDN and short attention changes](cpu-kernels.md#short-verification-and-packed-projection-candidate) at `d159cb7` with 37 focused passes. X1/X2 timing and promotion remain open.
- Established the [Prism 0.1.57 X2 Bonsai baseline](daisyrose-composition.md#compare-discovery-on-the-pinned-release) with six tiled requests and four of seven ZwZ2 gates passing. The paired resource checks and both blinded wins remain open.
- Updated [ZwZ2 readiness](daisyrose-composition.md#compare-discovery-on-the-pinned-release) to require paired X1 and X2 resource measurements and two blinded X2 wins. The Prism 0.1.57 baseline lacked memory for intake, so only three of seven gates passed.
- Passed all 23 model-free ARM64 [conversation ownership cases](../src/chat-ui/src/window/background_tests.rs) across two runs with identical chat sources and dependencies. The first 16 passed at `7bb245ab`. The authorized retry at `b7ab8cc8` passed the remaining seven with zero skips, covering deferred and cross-chat dispatch, pause and resume, queue limits, Unicode edits, deletion and context notices.
  Offline `bonsai-ci rust-check` on `nightly-2026-12-12` (`cb1dc3302`) exited 0
  after 157.57 seconds including scratch cleanup (240 estimated, 300 allowed).
  AC was disconnected and Energy Saver off at both overall and chat endpoints.
  Charge fell from 79% to 76% over both intervals. Continuous power was unobserved.
- Consolidated 26 overlapping PLAN entries, reducing the open checklist from
  183 to 157. C1, R1, R2 and U5 now own the associated source, release, Prism
  and review checks. D1, A1, desktop, broker transport, speech and profile
  gates own the corresponding app and device checks. Runtime, CPU, context,
  K1 and accelerator gates retain the numbered investigations and their
  prerequisites. All pending verdicts carry forward under those owners.
- The follow-on [conversation ownership](../PLAN.md#desktop-and-conversations)
  workload at `665890bf` selected the seven unrun ARM64 cases for one offline
  `bonsai-ci rust-check` invocation (240-second estimate, 300-second total
  allowance). A five-second cutoff in the temporary setup driver stopped
  intake before Cargo or any test ran. Exit 1 after 9.25 seconds including
  scratch removal. AC was disconnected, Energy Saver off and charge 89% at both
  overall endpoints. There was no test arm and continuous power was unobserved.
- Added bounded mapped n-gram read-ahead and grouped expert verification to [Prism's Qwen 4 controls](bonsai-3-launch.md#screen-sparse-reads) through `831ca63`.
- Passed 16 exact [native chat ownership cases](../src/chat-ui/src/window/background_tests.rs),
  including the failed queued-send control for preserving the completed answer,
  history, drafts and queue.
- Added owner-staged [Foundation archive verification](daily-use-review.md#review-hosted-job-coverage)
  by artifact ID, byte count and SHA-256, and tightened
  [P1 producer intake](adapter-public-reference.md) for malformed requests and
  overlapping output trees. Compiled checks for both changes remain pending.
- The shared offline ARM64 workload at `7bb245ab` used `bonsai-ci rust-check`
  with `nightly-2026-12-12` (`cb1dc3302`). It stopped after 168.4 of 660 seconds
  (540 estimated for 28 named cases across three cold targets, source checks and
  cleanup). Language and whitespace checks passed. The workspace format check
  flagged three hunks corrected and verified with pinned `rustfmt --check` in
  `28fc45fe`. Chat passed 16 cases from one build. The driver could not locate
  that test executable for reuse and exited 1, leaving seven chat, two Tools and
  three CI-helper cases unrun. AC was disconnected and Energy Saver off at every
  observed endpoint, with charge 99%→99% for source checks and 99%→96% for chat
  and overall. Continuous power was unobserved. Scratch was removed. Hosted,
  model and performance acceptance remain pending.

## 2026-12-12

- Verified [hosted job coverage](daily-use-review.md#review-hosted-job-coverage) offline against Runner workflow definitions and pinned Prism job fixtures, including run freshness, pagination, audit age and Foundation artifact metadata. Hosted verdicts and archive contents remain open.
- Passed the compiled [ZwZ2 readiness controls](../tools/bonsai/src/lora_diff_audit/readiness/zwz2_gates.rs) with the Prism 0.1.56 lock, including invalid Gate 7 evidence with the other six gates passing. Discovery comparisons now check host, profile, teardown and power. The default stays off.
- Passed all four Runner [split GGUF controls](bonsai-3-launch.md#prepare-before-the-release) at `9a9a2536` with ARM64 Tools test binary SHA-256 `7141442975788e19f13c2ea2663928f589fca3d8e77d647bf80d70b949308722`. Prism graph and tokenizer cases remain open.
- Bounded [native chat recovery](ui-architecture.md#launch-and-ownership) after startup or backend failure, preserving local settings, history, draft and paused queue. All five recovery controls passed, including shutdown and the single automatic Stop replacement.
- Verified branch and retry identity through Stop races, working stages, retained drafts, capped answers, explicit recovery and evicted text, image and video prompts. Selected background controls passed for 20 chats, deferred hidden dispatch, owner routing, speech and backward Unicode selection.
- Verified fractional and inherited startup deadlines, larger UTC or monotonic elapsed cost, pre-cleanup exit status and the UI acknowledgment cutoff. Descendant cancellation and the combined Foundation handoff remain open.
- At `9a9a2536`, formatting, language and whitespace checks passed. ARM64 `bonsai-ci rust-check --offline` on `nightly-2026-12-12` passed 48 exact unoptimized cases (16 each for Tools, CI helper and chat). A temporary driver could not locate its Rust library and ran no tests. The existing native supervisor ran each selected case once. Setup through cleanup took 448.3 of 600 seconds (540 estimated for three cold test builds). AC disconnected and Energy Saver off at all endpoints, charge 57/57% for setup, 55/51% Tools, 51/51% CI helper, 51/48% chat and 57/48% overall. Continuous power unknown. Both scratch directories removed. No hosted, model or performance verdict.
- Verified the [broker](broker-policy.md) rejects serial hybrid prefill and Vulkan compact sampled top-k with Prism 0.1.56, including installed selection and authenticated placement controls. Both trials remain disabled.
- Made pipe readiness failure terminal, gave Stop priority at startup handoff and required one complete, unambiguous memory retry marker within 64 KiB.
- Added independent [ZwZ2 discovery replay](daisyrose-composition.md#zwz2-vision-donor-screen), chat ownership and retry fixes, and a read-only [hosted job coverage report](daily-use-review.md#review-hosted-job-coverage). Compiled verification remains open.
- Ruled out the [historical X2 baseline](daisyrose-composition.md#compare-discovery-on-the-pinned-release) for current projector comparisons by inspecting the recorded server revision, size and digest against the Prism 0.1.56 lock.
- At `52a77753` the offline ARM64 check took 640.6 of 720 seconds (630 estimated for five cold package builds and 60 selected cases). Formatting, language and whitespace checks, 16 broker and four Windows process tests passed. The native supervisor stopped the Tools build at 290 seconds. Chat no longer fit. The local CI helper failed with E0282 before its first test. The result type correction in `6b9fbf32` was not rerun. AC disconnected and saver off at every endpoint. Charge before/after was 86/86% for source, 86/83% for broker, 83/81% for process, 81/79% for Tools, 79/79% for the CI helper and 86/79% overall. Continuous power unknown. Scratch removed. No model, performance or hosted verdict.
- Added [W9 writer capture, calibration and exact bypass replay](residual-steering.md), opt-in activation from PowerShell and draft rebinding. The six-answer PQ2 screen found one factual omission and no explicit refusals. Native chat now asks for direct answers. Behavioral qualification remains open.
- Required named JSON fields before [native chat](broker-policy.md#native-client-completion-and-recovery) can resend a prompt, display streamed text or accept a terminal reply.
- Made [conversation saving](development-guide.md#optional-recovery-and-preview) changes take effect promptly during generation and finish interrupted opt-out cleanup before saving resumes.
- Kept [resumable downloads](development-guide.md#inventory-and-provisioning) intact when a server ignores the requested range and fails before supplying the first writable block.
- Required the original [release plan](releases.md#handoff-and-recovery) when either repository retains preparation records, including before Runner reserves `main`.
- Retired the Prism 0.1.55 version prerequisite for ZwZ2 and multi-site FFN recovery. The [runtime lock](../config/prism-inference.lock.json) pins 0.1.56. Packaged and device qualification remain open.
- Streamlined [coordinated releases](releases.md#release-prism-crates-and-runner-together) with earlier source checks, parallel Runner preparation and ASR linking, selective build reuse and same-run recovery across both repositories. Hosted timing and publication acceptance remain pending.
- Integrated [Prism CPU inference changes](cpu-kernels.md#integrated-pq2-decode-and-prefill-candidate) at `8062e9f` and used stdin for the combined checks. All 55 selected ARM64 tests passed. Native lint acceptance, model and performance qualification remain open.
- Enabled automatic local PQ2 quarter-density DaisyRose preparation, a separate protected cache and verified parent fallback, including the source launcher build and persistent rollback.
- Added `prepare-daisyrose` with byte replay, per-writer gains, sensitivity-bound size reductions and activation that respects existing selections.
- Added pinned FFN omission and recovery activation and verified every mixed-plan site against the frozen selection. Multi-site recovery still requires Prism 0.1.55 or later.
- Added local v2 steering activation from producer-bound captures and restored primary, steering and extra adapter settings by artifact identity across conversation changes.
- Added idle speech reconfiguration, mixed ASR generation fallback and retry, worker cleanup reporting and explicit Q8 synthesis re-enablement.
- One offline ARM64 integration run at `2698a6d8` used 427.9 of 720 seconds (600 estimated for four cold package builds and 31 focused cases). Formatting, language guard, launcher parsing, whitespace, 10 chat, 3 broker and 2 policy checks passed. The tools build failed with E0425 before its 16 cases ran. Fixed the metadata import and source launcher feature selection afterward without rerunning. AC connected, saver off and 43% at all aggregate, source and four package endpoints. Continuous power unknown. Scratch removed. No model, performance or CI verdict.
- Added native quarter-density DaisyRose preparation with exact replay, multi-prompt sensitivity reduction that preserves unmeasured sites, and PQ2 rendering and inventory checks for the sealed W1 packet.
- Added composition of 2–64 pinned FFN recovery replays, mixed omission and recovery planning, broker verification and selective loading in Prism source. Packaged use needs a compatible Prism release.
- Added per-base local adapter, FFN and v2 steering defaults with protected selection, launch overrides, native scale reset and rollback. See [local weight edits](chat-packages.md#local-weight-edits).
- Enabled mixed ASR with recovery and Q8 fallback for app-owned services and added independent saved voice-edit controls for ASR and Q8 TTS.
- One ARM64 integration pass at Runner `cd4b72df` and Prism `8d1b49f` used 781.32 of 810 seconds (720 estimated for a cold build, focused checks, W2 preparation and cleanup). Runner, tokenizer and Prism formatting, `check_owned_languages.ps1` and all 15 `Test-WeightEditingScripts.ps1` cases passed. The combined offline `cargo test --lib` used Prism's November 9 nightly after formatting, instead of Runner's November 29 pin. Stopped the unfinished `bonsai-tools` test compiler at 775.35 seconds for cleanup (Cargo 101). No Rust cases ran. Skipped the CLI build, UI, Prism, tokenizer tests, W2 generation and activation. No inference or performance verdict. AC disconnected and saver off at measured endpoints, charge 84→84% for format and scripts, 84→78% for compilation, 78→78% for cleanup and 84→78% overall. Endpoint readings cannot establish continuous stability. Removed temporary build files. Later generation-lock and rollback edits remain uncompiled.

## 2026-12-10

- Merged the ZwZ2 primetime v2 engineering fan-out across Prism `main` (`ac9ea75`: fused in-place ViT attention/MLP residual additions removing per-layer scratch copies, NEON-vectorized QKV bias + 2D RoPE in `fill_qkv_heads`, parallel NEON `run_merger` bias addition, and F16/Q8_0 parity tests; `fmt`, strict ARM64 `clippy -D warnings`, `vision` 39/39, `zwz2` 3/3 lib, and `prism-inference-server` `zwz2` 1/1 passed) and Runner (`prepare-projector-review` / `apply-projector-review` closing `capture-projector` into U5 blinded image review and `compare-projector heldout-pair`, Gate 7 `x1DiscoveryReceipt` verification, X2 tiled `109,096 ms` reference pace embedded in `plan-discovery` / `plan-projector-capture`, optional split baseline server for source-build trials, `CompareDiscovery` / `PrepareReview` / `ApplyAndCompare` / extended `Readiness` modes and `HeldoutPair` schema fix in [Invoke-Zwz2ProjectorScreen.ps1](../scripts/weight-editing/Invoke-Zwz2ProjectorScreen.ps1), native `Settings > Runtime` device-wide projector selector + `Reload model to apply` in `bonsai-chat`, `NOTICE` Apache-2.0 attribution, CI `TOOLS_SOURCE_ID` / `impact.json` sync, and Prism `0.1.55` default-flip runbook). Runner `fmt`, strict ARM64 `clippy -D warnings`, `bonsai-cpu-policy` (2/2 `vision_projector`), `bonsai-broker` (4/4 `vision_projector`), `bonsai-chat` (8/8 `vision_projector`), `bonsai-tools` (`zwz2` 26/26, `projector` 15/15, `provision` 22/22 + 1/1 integration, `chat_launch` 63/63), `check_owned_languages.ps1`, `check_workflow_startup.ps1` + `test_workflow_startup.ps1` (16/16), `test_tools_cache_inputs.ps1` (19/19), and `Test-WeightEditingScripts.ps1` (15/15) passed with zero diff across all immutable U5 policy/fixture/evidence files; `defaultEnabled: false` remains in [zwz2-mmproj.lock.json](../config/zwz2-mmproj.lock.json) pending Prism `>= 0.1.55` release, X2 `DiscoveryZwz2` + held-out U5 captures, and X1 resource acceptance. [Donor screen](daisyrose-composition.md#zwz2-vision-donor-screen)

## 2026-12-09

- Completed end-to-end ZwZ2 primetime engineering across Prism `main` (`daec6d5`: parallel/NEON ViT epilogues and patch embedding, `Zwz2Q8` F16 patch fusion parity/cache tests, and server coexistence test across placement/KV/prefill/suffix/LoRA; release `prism-inference-server.exe` SHA-256 `7540fad0388ac21206944e72c7a3dbfdffe27c3e1bac2918502ace5d20b60e06`) and Runner (`VisionProjector` wiring across `bonsai-cpu-policy`, `bonsai-broker` readiness header + `0.1.55` default gate, native `bonsai-chat` Settings runtime status, `provision`, `--vision-projector` CLI/`chat-launch`, `Start-Chat.ps1`, sequential held-out `capture-projector`/`plan-projector-capture`, `compare-projector` `heldout-pair`, coherent 7-gate `zwz2-projector` readiness, and external-staging adapter [Invoke-Zwz2ProjectorScreen.ps1](../scripts/weight-editing/Invoke-Zwz2ProjectorScreen.ps1); release `bonsai-tools.exe` SHA-256 `4e777c3ee7dedc880e55f361c13de541d8cdfebc94339036697272c3516b6cfc`). Formatting, strict ARM64 Clippy (`-D warnings`), Prism `vision` (36/36) + `zwz2` (3/3 lib, 1/1 server), Runner focused suites (`bonsai-cpu-policy` 4/4, `bonsai-broker` 5/5, `bonsai-chat` 6/6, `bonsai-tools` 24+6+63+23+24+21), `check_owned_languages.ps1`, `test_tools_cache_inputs.ps1` (19/19), and `Test-WeightEditingScripts.ps1` (15/15) passed while preserving zero diff across all 8 U5 immutable policy/fixture/evidence files.
- Executed one predeclared 840-second X2 `single-image-tiled` `DiscoveryPair` qualification trial (660-second estimate, AC connected, battery saver off, `18% -> 20%` charge across outer and Arm 1 endpoints; endpoint-only observations do not prove uninterrupted stability). Arm 1 (`bonsai` on locked Prism `0.1.54`, `621ce91a…`) completed all 6 requests in 678.16s (`91.7–109.1s`/request, `weekly-bars` passed, repeated `side` misses on `queue-cards` and `sensor-map`, `status: "repeatable-gap"`, `repeatableGap: true`, `lingeringServerCount: 0`, `scratchRemoved: true`; retained LF receipt SHA-256 `bd2c395548610d2499dece964c9d0b111d6d854cb888210e65b231f9acb84de4`), then stopped cleanly before Arm 2 (`zwz2`) because `161.84s < 330s` estimate; temp staging and run directories were removed. Instant model-free `zwz2-screen readiness` using that X2 receipt and U5 Alpha/Bravo passed 3/7 gates (`apache2LicenseAndLock`, `u5GraderCalibration`, `x2DiscoveryBaseline`) and reported `defaultMayFlip: false` (`lockConsistent: true`), keeping `defaultEnabled: false` in [zwz2-mmproj.lock.json](../config/zwz2-mmproj.lock.json) pending Prism `>= 0.1.55` release, X2 `DiscoveryZwz2`, blinded U5 held-out/DaisyRose composition wins, and X1 resource acceptance. [X2 tiled receipt](evidence/zwz2-pq2-x2-tiled-discovery.json) · [Donor screen](daisyrose-composition.md#zwz2-vision-donor-screen)

## 2026-12-06

- Integrated end-to-end ZwZ2 tooling and Apache-2.0 `mmproj-ZwZ2-Qwen3.8-27B-Q8_0.gguf` support across Prism `main` (`617e91f`: `MmprojVariant::Zwz2Q8`, F16 temporal patch fusion, broker-pipe attestation; unit/pipe tests and strict Clippy passed, release server `95824c75426eaf839a3a4ca35768b555e92378dac723f50c373c221a0e500220`) and Runner (restored `tools/bonsai/src/zwz2.rs` to `4c6b7339~1` preserving U5 `policySha256` `8adaefc8…`, extended `tools/ci/test_tools_cache_inputs.ps1` across 19/19 macro-aware cache fixtures, added `config/zwz2-mmproj.lock.json` with `defaultEnabled: false`, `--vision-projector bonsai|zwz2`, `SingleImageTiled` schema-3 discovery, `replay-tokenizer`, `compare-projector`, `compare-composition`, and `readiness`; `bonsai-cpu-policy`, `bonsai-broker`, `bonsai-chat`, `zwz2-tokenizer`, and `bonsai-tools` unit/clippy checks passed). The predeclared 840-second X2 qualification workload (620-second estimate; AC disconnected, battery saver off, 82% charge across outer and all arm endpoints; temp staging removed) finished in 18.99 seconds: Arm 1 (`zwz2-tokenizer.exe` `96c06aa6…`, 17,969 ms) confirmed `queue-cards` parity (`864`) and diverged on text turns (`tokenizerParityPassed: false`, receipt `1df8fef3…`), Arm 2 (`bonsai-tools.exe` `b26c32bf…`, 3 ms) stopped at `captureHelper: Artifact storage could not be opened safely.` from running inside a Git worktree, Arm 3 `provision` exited 1 on cache-lock contention (though the cached `7c4d69a0…` Q8_0 projector later verified intact), and Arm 4 verified U5 Alpha/Bravo controls and reported `defaultMayFlip: false` on both tracks (`defaultEnabled: false` kept). [Donor screen](daisyrose-composition.md#zwz2-vision-donor-screen) · [PQ2 tokenizer receipt](evidence/zwz2-pq2-tokenizer.json)

- Integrated ZwZ2 `plan-discovery` budgeting for all six discovery requests (projecting 787 seconds from the X2 observation), Schema-3 comparison requiring a donor visual win over DaisyRose and both observed plain-PQ2 baselines, publisher Q8_0 projector compatibility (F16 patch tensors and differing `mm.0.bias`) and training-template provenance, and `zwz2-tokenizer --pq2` native replay support. At `d60187f9` (`bonsai-tools` SHA-256 `bdc7069074ba34a60cb2eac5ff61ebccbd3765fc388bea1cda6c526414dddf68`, `zwz2-tokenizer` SHA-256 `6b5426df35fc67e86e4a9d86302c3ed7e6980b92469153c97a86c3f4a43c3e24`), the predeclared 120-second native PQ2 tokenizer workload (90-second estimate) closed in 0.48 seconds (465 ms before seal, 479 ms through retention) when `bonsai-tools completion` exited 1 rejecting the driver's decimal `totalTimeoutSeconds` before `zwz2-tokenizer.exe` started; AC was online at 93% with Energy Saver off at both endpoints, scratch was removed, and native PQ2 tokenizer replay and default enablement remain open. [Donor screen](daisyrose-composition.md#zwz2-vision-donor-screen)

- Captured five plain-PQ2 image answers on X2 with the 4,352-token profile. Both queue answers named the correct card by its label and both chart answers matched the key. The last diagram request hit the work cutoff and replay returned an unresolved gap. [X2 receipt](evidence/zwz2-pq2-x2-context4352.json)

- Reduced ZwZ2 discovery to Prism's 4,352-token context, bound vision capture to the loaded PQ2, projector and adapter identities, and verified that donor replay uses the frozen per-arm settings and consistent grades for identical answers. [Donor screen](daisyrose-composition.md#zwz2-vision-donor-screen)

- Prepared the exact ZwZ2 held-out capture inputs, added physical-memory admission before model intake and at launch, and required fresh matched grading sessions for donor comparison. The mirror confirms the same raw shards and supplies no exact training revision. [Donor screen](daisyrose-composition.md#zwz2-vision-donor-screen)

- Measured a tokenizer parity failure for the public ZwZ2/Qwen pair (37 vs. 34 IDs on combining marks), qualified both image graders at 12/12 U5 decisions, and bound new donor comparisons to a replayed discovery miss on the same device family. [Tokenizer receipt](evidence/zwz2-tokenizer-reference.json) · [Grader receipts and donor decision](daisyrose-composition.md#zwz2-vision-donor-screen)

- Froze six ZwZ2 image cases, corrected red/blue reversal in Windows image resizing, added plain-PQ2 discovery and matched DaisyRose/donor review, and audited 1,184 shared tensor headers. X2 verified its inputs and stopped at memory admission with zero responses. [Donor screen](daisyrose-composition.md#zwz2-vision-donor-screen) · [X2 receipt](evidence/zwz2-pq2-x2-discovery.json)

- The single X2 integration workload took 830.32 seconds including scratch cleanup (790-second estimate, 840-second cap for three ASR arms, W2 replay, W1 inventory and cold ARM64 builds). Formatting, the three wrapper/language checks, four broker cases and the speech-service recovery-binding case passed. Formatting preceded the final Q8 selection change. The offline Foundation supervisor from `58739f97` stopped the tools build at 290 seconds and the UI build at the remaining 238 seconds, both during dependency compilation. Seven tools cases and two UI cases remain unexecuted. AC was disconnected and battery saver off at every observed endpoint. Charge before/after was 38/38% for ASR intake, W2 intake, W1 inventory, formatting and wrappers, 38/36% for tools, 36/33% for broker, 33/33% for speech, and 33/31% for UI (aggregate 38/31%). Power between snapshots was unobserved. The dedicated check directory was removed.

- The X2 integration pass replayed the real sealed W1 inventory using the ARM64 tool built from `90bec3cd` (SHA-256 `779859e6b6d922505e53630d543e8f799cdae87db68ca8b9361eab6184e57a9d`), with 20 groups in each split. W2 quarter-density editing and the three-arm ASR screen both stopped at intake because this build had replaced the older `f9274a31…` helper in the shared Cargo directory. No candidate was emitted, no model arm started and no WER, latency, RAM or creative-quality verdict was obtained. Q8 remains the recognition default. The mixed decoder is available with `--asr-weight-edit`.

- Sealed the [60-group DaisyRose W1 packet](daisyrose-composition.md#complete-w1-assessment-packet) with 20 groups per split. Native intake binds the ordered requests, rubric and objective policies, and the creative scorer compares each edited execution with the dense parent.

- Added [local installation and repair of pinned DR-W1](daisyrose-composition.md#packaged-dr-c2-qualification), first-turn activation of explicitly selected primary and extra adapters and v2 steering, and restoration of saved extra-adapter scales by artifact digest.

- New [FFN recovery plans](weight-space-programming.md#bounded-native-capacity-screen) select reduced-rank ridge, bind the fitting method into the plan digest and preserve replay of historical pivoted-ridge plans.

- Added native provisioning and serving for the pinned mixed ASR decoder and embedded recovery factors, including Q8 rollback, interruption recovery, donor cleanup and candidate build-input tracking.

- Prepared the [held-out ASR replay inputs](weight-editing-playbook.md#capture-a-frozen-asr-recovery-candidate) from two LibriSpeech test-clean readers, with 183,200 F32 samples and 29 independently sourced reference words per arm. The reference SHA-256 is `1437e6527929fe0031d0c22dd725cb70691bddc8f24c73b2aea569585324f4a3` and the owner's four-worker workload SHA-256 is `66b73d5368f78ca52eae778c0681eabc827cbd3f7dc32cb07fb60c6099537698`.

- Enabled the verified local DR-W1 at scale 1.0 on PQ2 and the embedded 30,460-byte VoiceDesign edit on the app's locked Q8 speech path, with explicit rollback for both. Added exact rank-reduction replay, resource-constrained FFN selection, reproducible three-arm settings and four sealed creative-writing groups. Held-out model, listening and runtime-resource verdicts remain in [PLAN.md](../PLAN.md).

- Generated the [frozen smaller ASR decoder and recovery adapter](weight-editing-playbook.md#prepare-a-smaller-asr-base) at `afd84e99` using native Release `bonsai-tools` SHA-256 `f9274a31648d5fdd95d8e8bcee8fbe8719f9f3e293ea05f3dce143ed7b557651`. Transplanting 169 decoder projections saved 721,283,072 GGUF bytes. Retained the generated base, 44,647-byte recovery adapter and both native receipts in the owner research cache under `weight-editing/asr-decoder-mixed-q0-r1-1206`. Transcription quality, process memory and latency still need measurement.

- One combined X2 ARM64 run at `afd84e99` finished in 526.66 seconds including intake, output retention and scratch cleanup (780-second estimate, 840-second cap for donor transfer, candidate generation and cold test compilation). All four frozen creative objective policies, four PowerShell/owned-language checks, workspace formatting and all 23 selected Rust cases passed. The cases covered tools (15), policy (1), broker (3), TTS (1), speech service (1) and UI (2). Used offline `bonsai-ci rust-check --profile Foundation` from `58739f97`, SHA-256 `7222285668c9c4c6952e93fb8d09d13abbfc591ed30234965627de5716f993c5`, with its 290-second per-invocation ceiling and ARM64 rustc `6181cc4f`. AC disconnected and battery saver off at every observed endpoint. Charge before/after each arm was donor 65/64%, ASR base 64/63%, recovery 63/63%, creative 63/63%, wrappers 63/63%, format 63/63%, tools 63/60%, policy 60/60%, broker 60/58%, TTS 58/58%, service 58/58% and UI 58/55%. Aggregate charge was 65/55%. Endpoint observations do not establish uninterrupted power conditions. Both trial scratch directories were removed.

- Integrated four weight-edit source lanes at `2ba9e43b`: coherent W8 sensitivity and independent fit pin, strict DR-G2 intake and W1 source replay, independently frozen speech workloads/held TTS plan and resource replay, and explicit primary/unique-digest edited-graph launch admission; the single predeclared model-free integration check (740-second estimate, 840-second aggregate allowance) ended in 454.77 seconds including cleanup, using verified `bonsai-ci` supervisor `58739f97` SHA-256 `7222285668c9c4c6952e93fb8d09d13abbfc591ed30234965627de5716f993c5`, `rust-check --profile Foundation --offline` with narrower owner limits and ARM64 rustc `6181cc4f`: `cargo fmt --all -- --check` passed (8.60 s), selected AST/FFN wrapper/language controls passed (3.53 s), tools compile stopped before any case with E0433 at DR-G2 test `capture_admission::fixture` (Cargo exit 101, 172.66 s, 15 later cases skipped), two exact LoRA artifact cases passed (54.36 s), both exact broker DaisyRose/composed-graph cases passed (54.36 s), and exact UI placement/cache/adapter configuration passed (157.12 s); scope repair `057551f8` integrated uncompiled without reopening the clock; AC disconnected and battery saver off at aggregate and all arm endpoints (charge 97→97→95→92→91→90→86%, aggregate 97→86%), continuous stability unproven and no performance claim, dedicated scratch removed, native inner cleanup not separately queried; pending tools, hosted, actual-model and promotion gates remain in PLAN, defaults and production locks unchanged.

- Integrated four weight-edit source lanes at `be9ef7a4`: current-runtime DR-G2 capture binding, original-clock FFN timing/fit/replay, independent W1 objective replay and shared stack admission, canonical TTS review contexts and frozen ASR plans; one predeclared 720-second aggregate source check (600-second estimate, fixed 19 exact native cases plus formatting/wrapper/language checks) closed after 22.76 seconds on `cargo fmt --all -- --check` (exit 1, 21.53 seconds, speech formatting differences), with all native, wrapper and language checks skipped; selected native supervisor `58739f97` SHA-256 `7222285668c9c4c6952e93fb8d09d13abbfc591ed30234965627de5716f993c5` was verified but not invoked, AC disconnected, battery saver off, 100% charge at aggregate and formatting endpoints, continuous stability unproven, dedicated scratch removed; formatting repaired at `4fc4f99d` without retry, all compiled/empirical/promotion verdicts retained in PLAN and no defaults or production locks changed.

- Focused the backlog and active qualification contracts on source-bound mechanical and independent rubric verdicts; moved completed-trial context out of PLAN, isolated exact offline Swift/Orca replay, restricted DR-G2 enablement to current independently reviewed schema-2 evidence, and updated compressed-KV admission to independently pinned opposite-order rubric reviews on the active Bonsai 2.5 profiles, retaining pending compiled, authentication, responsiveness and empirical gates.

- Integrated four more weight-edit source lanes at `51b72c40`: FFN timing/composition/failure admission, W1/W2/W4 typed evaluation and replay, exact DR-G2 short-answer agent review, ASR three-arm capture, and TTS listening consensus; 373.7 seconds of a predeclared 840-second aggregate allowance (600-second estimate including cold compile, observations, cleanup), prebuilt `bonsai-ci rust-check --profile Foundation --offline` supervisor `58739f97` SHA-256 `7222285668c9c4c6952e93fb8d09d13abbfc591ed30234965627de5716f993c5` with narrower invocation limits; four wrapper/language controls passed (7.5 s), ASR PCM artifact (54.5 s), TTS capture (93.4 s) and all-feature ASR Release build/replay CLI (35.8 s) passed, first tools case compilation failed on unused TTS consensus `bounded_input` import (exit 101, 179.1 s), 15 skipped, repair `2e13177d` uncompiled without retry; AC online, energy saver off and 94–95% charge at aggregate and arm endpoints, continuous stability unproven, four native inner directories and dedicated scratch removed, no default or lock change; all 16 tools/empirical/promotion verdicts remain in PLAN.

- Recovered and integrated the interrupted dispatch-only Windows Release workflow, coordinator, contract checks and documentation at `d2c2e820`; the startup preflight and all 16 fixtures, eight named native Rust regressions and language guard passed (integrated Rust/language check 49.0 seconds, AC online at both endpoints, 95% charging, battery saver unknown); exact hosted release-handoff qualification remains in PLAN.

- Integrated four ambitious weight-edit source lanes at `6705d69c`: independent FFN fit/replay and Job supervision, W1/W2 control attribution and diagnostic evidence, W8 per-dimension review admission, ASR ordered PCM, and native paired TTS capture; two wrapper cases, language guard, TTS qualification regression and Release build passed in 165.3 seconds of a predeclared 720-second allowance (600-second estimate, including cold compilation and cleanup); AC connected, energy saver off, 90–91% charge at aggregate and package/wrapper endpoints, continuous stability unproven; the first tools case failed compilation (E0382, partially moved plan SHA-256), other 14 skipped, scratch removed, fix at `438a0a5e` uncompiled without retry, all 15 tools regression verdicts and empirical gates remain in PLAN.

- Reverified the cached DR-W1 DaisyRose (66,930,944 bytes) and frozen rank-one TTS adapter JSON (30,460 bytes) against independent pins, prioritized existing candidates without changing defaults, and integrated exact two-pair TTS listening-plan preparation; three selected Windows ARM64 regressions and the language guard passed in 68.2 seconds, with DR-G2 replay inputs and authenticated exclusions unavailable in known local staging/cache paths, live captures and independent promotion acceptance still in PLAN.

## 2026-12-05

- Integrated four weight-editing source lanes at `8579d006`: frozen FFN/stack geometry, ordered three-arm and residual-capture evidence, stored-factor LoRA refit and sensitivity, pinned ASR recovery and TTS review; all 19 selected Windows ARM64 regressions (16 tools, two artifact, one ASR qualification CLI) and the language guard passed in 175.7 seconds including cleanup of the predeclared 840-second allowance; AC connected, battery saver off, 72–73% charge at package and aggregate endpoints, continuous stability unproven, older `db038173` trial closed; actual-model, hosted and promotion gates remain in PLAN.
- Integrated four further exact token-inference source lanes in Prism `d78c054` (PQ2/Q8, packed attention, recurrent GDN, LoRA and sampling); the single integration workload was blocked before Cargo by request-path admission, leaving all compiled and measured qualification in PLAN.
- Finished the selected local integration checks for Prism `74596ba`: strict native and feature-disabled Release Clippy and all 30 named native regressions passed after panel-identity, failure-order, recurrent and adapter controls; physical/model qualification remains in PLAN.
- Integrated Prism's scoped projection/Q8, exact packed-KV, temporal GDN, LoRA and sampler headroom candidates at `05506fd`; native Release library type-check passed, while combined tests and strict native/fallback lint qualification remain open after source fixes.
- Integrated source-side FFN handoff/geometry, frozen W1/W8 screening, pinned refit/sensitivity and speech-edit provenance/review controls; the native compile, nine named Rust cases, three focused wrapper cases and language guard passed, with six Rust verdicts and actual-model acceptance pending.
- Exported a 30,460-byte, rank-one Talker VoiceDesign-to-Base candidate and verified its digest; the single projection retained 0.99316 relative reconstruction error after pruning, with listening still pending.
- Bound FFN fitting, bitwise replay and one-site serving-plan export to the frozen calibration inputs, and added separate normal-effort and equal-resource W8 screening.
- Bound three-arm evaluation and residual steering to their captured inputs, added frozen W1 scoring and sensitivity-guided DaisyRose reduction, and reconciled the weight-editing release prerequisite with the existing Prism 0.1.53 pin.
- Added mixed-quantization speech factor extraction, three-arm ASR word-error comparison and blinded TTS listening-score intake.
- Standardized Runner and Prism's owned Windows ARM64 host, target, test and external build links on bundled Rust LLD, including the independent C ABI and speech fixture paths; hosted qualification remains pending.
- Prism shortened ARM64 PQ2 dot dependencies, fused four KV rotation stages, reused decayed GDN state, reduced sibling dispatch and join work, and reused speculative logits ownership in the local runtime source.
- Prism reuses warm parallel prefill outputs, keeps the last two packed-KV Hadamard stages in NEON registers, and reduces paired GDN decode rows together.
- Runner sizes the canonical chat buffer from message content and broker defaults. Prism reuses caller score buffers in packed prefill and prunes empty ARM64 sampler blocks before building lane masks.

## 2026-12-04

- Published and verified [Runner v0.3.41](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/47479131237) (`e8c3bc55`) with Prism v0.1.53 (`31d60fa`) after preserving the [failed portable source run](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/actions/runs/47477647613) and untagged v0.3.40 candidate `874df7e5`, and reusing the original verified Prism stage; exact Foundation, Source checks, broker capability and release smoke gates passed.
- Passed X2-90's source-bound synthetic F16 fused/decomposed attention-vs-CPU and short-verifier all-row/state/rollback cases on Prism v0.1.53; no performance or actual-model promotion.
- Added source-bound prebuilt exact-case native Job supervision and passed X2-90's indexed GDN range/history controls and physical two-owner fused convolution/GDN replay on Prism v0.1.53.
- Published and verified Prism v0.1.53, exact commit `31d60fa`, and added that commit to Runner's opt-in accelerator trial allowlist; physical qualification remains separate.
- Diagnosed the closed reserved MTP pair rejection using a separate digest-pinned single-file index; bound the corrected intake to its eight Q4_0 matrices and seven F32 norms.
- Staged the locked 7,492,338,944-byte reserved PQ2 MTP artifact through the local console receiver and recorded Qualcomm's official GenieX v0.12.1 signed-candidate ABI incompatibility; neither change establishes runtime admission.
- Extended Prism's indexed GDN replay fixture to fused convolution history, zero through full accepted prefixes, divergent replay and neighboring owner isolation; added an independent model-free history oracle.
- Documented locked reserved MTP acquisition and source-bound pair admission, and bound hybrid prefill leases to exact row, layer and activation-byte completion extents.
- Added fail-fast reserved MTP pair preflight in Runner and a normalized committed target pre-head row tap with optional logits in Prism.
- Added Prism's indexed FP32 GDN replay range admission and independent-owner accepted-prefix fixture, plus a long-context GQA-6 fitted-KV causal tile regression.
- Bound Prism's serial hybrid prefill and compact sampled Vulkan trials to effective model-thread readiness, with a fail-closed exact-release gate and matching experimental broker routes in Runner.
- Prepared Prism's generation-bound two-bank prefill overlap admission and terminal-drain controls without enabling device overlap.
- Added Prism's source-only v73/v81 V2 fused RMSNormMulAdd candidate shape and independent solver-byte controls while preserving signed V1-only admission.
- Added offline digest-pinned Bonsai 2.5 PQ2 MTP intake for draft tensor layouts, shared tokenizer metadata and shared embedding/head bytes.
- Prism adds opt-in compact Adreno sampled top-k with an extra boundary candidate and full-logit fallback where exact sampling requires it.
- Prism adds opt-in serial hybrid prefill with contiguous layer handoffs, cancellation rollback and per-generation work accounting.
- Runner's Vulkan access receipt matches adapter, driver and API identities across both serving launch policies on an observed X1 or X2 host.
- Prism reads Adreno KV checkpoint deltas directly into retained storage and invalidates partially captured or restored state.
- Prism rejects the source-only Hexagon V2 wire ABI before signed native Q2 session creation or dispatch.
- Prism starts queuing cold cached Adreno command buffers while recording later buffers, with descriptor preflight and cancellation at command-buffer boundaries.
- Prism reports Vulkan recording, queue submission, fence wait and mapped transfer time separately for each request.
- Prism adds an opt-in Adreno Conv1D/SiLU/L2 epilogue that computes each recurrent alpha/beta gate once per value head and token.
- Runner reports the Adreno signed and mixed-signedness packed-dot capabilities independently.
- Prism binds batched Adreno graph copies to checked byte ranges and protects mapped access and release with queue completion.
- Prism rejects overflowing or over-width aligned Hexagon F32 DMA32 strides before descriptor encoding.
- Prism checks all Hexagon resident siblings before arena import and reuses resident MulMat descriptor geometry across single, sibling and FFN packets.
- Added capability-gated Vulkan serving with compact readback for explicit `top_k: 1` requests.
- Added opt-in Vulkan all-row verification and sampled suffix timing, and reused append-only token history on round rollback.
- Scoped provable cached Adreno command dependencies to the affected buffer range.
- Reused resident Hexagon FFN descriptors and vectorized cold PQ2 arena packing with exact ARM64 NEON bit transposition.
- Added digest-pinned standalone GGUF inspection and compact metadata reports for single and split GGUFs. Both focused Windows ARM64 intake cases passed.
- Added Prism's Qwen 4 n-gram table-layout validation and shared causal row lookup with synthetic geometry, overflow and replay controls.
- Documented the first Bonsai 3 native text run and derived the short-context bound for reusing causal grouped-query attention.
- Added Prism's opt-in Qwen 4 message-to-token path, preserving literal user delimiters and emitting protocol controls separately.
- Added an eight-token synthetic Prism Qwen 4 CPU decoder and an independent prefill, decode and checkpoint-replay oracle.
- Added Runner's digest-pinned split GGUF inspection and documented Bonsai 3 intake, qualification and rollback.
- Froze the published Qwen 4 chat token IDs and added reduced Prism fixtures for routed and shared experts, sparse attention and cache rollback, gated residuals and n-gram history.
- Applied destination-space admission to immutable model downloads and checked full restart space before an ignored HTTP Range response can truncate a resumable partial.
- Admitted the exact Prism 0.1.51 and post-release CPU collector file sets for source comparison preparation.
- Native chat borrows complete single-line SSE payloads directly from the transport buffer.
- Prism reuses causal prefill schedules across attention layers with identical work geometry.
- Prism rotates packed attention queries and values directly in provisional scratch.
- Prism's Swift sampler accumulates draw weights during the top-p cutoff and skips intermediate probability writes for retained candidates.
- Added the missing ARM64 NEON imports for Prism's ordered fitted-KV reconstruction error.
- Retained the three Windows renderer backends and current archive layout under the [dependency policy's reconsideration criteria](dependency-audit.md#dependency-footprint-and-duplication).
- Retained exact checkpoint reuse and suffix recomputation under the [research register's approximation criteria](research-register.md#approximation-quantization-theory-and-numerical-analysis).
- Used one Foundation evaluator for job summaries and gate status, with four focused tests passing for missing, ambiguous and skipped evidence.
- Rejected ambiguous release build evidence and rechecked both exact-source prerequisite attempts after artifact intake.
- Bound completed Runner release readback to the authenticated workflow run, tag object, shipped digests and manifest smoke verdict.
- Extended the broker startup regression to exercise a real occupied-port bind failure and assert worker stop before pipe teardown.
- Bound creative review replay to separately retained hashes of exact answer bytes.
- Added native evidence selection from reviewed consumer paths, with byte and digest pins rechecked at seal time.
- Bound focused, shared and hosted model-free test verdicts to the selected libtest case.
- Rejected duplicate Cargo test executable records, including records with identical paths.
- Kept native model Retry available after alert dismissal and added widget-level Stop and teardown assertions.
- Enforced the broker cleanup acknowledgment cutoff while preserving the original outer-Job teardown allowance.
- Bound the release tag object across publication mutations and added controls for tag deletion and same-commit replacement.
- Corrected the Bonsai 2.5 vision contract for suffix/projector coexistence on the pinned Prism release.
- Enforced the native context-card budget on assembled pinned and triggered text, including blank-line separators.
- Added an explicit model-failure outcome to creative-review captures while preserving the planned, completed and scored denominators.
- Restricted teacher-forced W2/W8 runs to diagnostic outcomes and required observed graph identities to match predeclared identities.
- Carried the model-free capability deadline and caller identity through inventory, Job teardown and report admission.
- Limited hardware fallback reasons to Auto selection while preserving strict placement checks.
- Folded suffix replay, cursor and adaptive gating into the batched-verifier gate, preserving its per-profile exactness and benefit checks.
- Moved the sustained hardware qualification allowance into the NPU and Adreno promotion guidance and kept the conditional device gates.
- Retained `rust-lld` on both Snapdragon families and retired Bald after the [X2 comparison](evidence/bald-rejection.md) failed the planned benefit threshold despite passing compatibility checks.

## 2026-12-03

- Unlocked `wy-f32` chunkwise GDN prefill + `suffix` speculative decoding + multimodal `mmproj` coexistence (with text-only `SuffixTree` sync and sequential-GDN verification), 4-slot modular `MultiRankAdapter` stacking (`MultiRankExecutionMode::Auto` opportunistic `SparseA`), live W8 `CompactedFfn` / `FfnCompensation` server wiring, Adreno Vulkan `SB2STR02` v2 CAST/threshold/withdrawal kernels, rank-4/8/32 NEON LoRA fast paths, bit-exact `rsq4kvf` `cooptimize` short-circuiting, and `Rotated4FittedKv` default in `prism-inference` `main`.
- Added pure-Rust `bonsai-tools adapter-stack` (`audit`, `orthogonalize`, `plan`) and `TempQuant` sampler preset helper, upgraded Runner's non-Vulkan default KV cache to `rsq4kvf` (`prompt_reuse_checkpoints = 2`, `hexagon_poll_ms = 2`, opt-in `TempQuantDry`), and wired `v0.1.50`-gated `wy-f32 + suffix + mmproj`, `--extra-lora` stacking, `--compacted-ffn-plan` / `--ffn-compensation`, and Vulkan v2/threshold controls across `bonsai-cpu-policy`, `bonsai-broker`, `bonsai-tools`, and `bonsai-chat`.
- Wired Prism W8.2 selective compacted FFN (`--compacted-ffn-plan`, `--ffn-compensation`), `MultiRankAdapter::without_sites` + `site-sensitivity` KL-gap/Softmax-Fisher leave-one-out ablation, and `ffn_probe` `MultiRankAdapter` + `refit-a-ffn` capture in `prism-inference`.
- Wired Prism W9 `SB2STR02` runtime steering `decode_step` Adaptive Withdrawal with rollback parity, `TokenEmbd` site support, `default_norm_preserving` fallback, and `/v1/models` `residual_projection_is_v2` / HTTP 400 threshold rejection, paired with Runner `bonsai-cpu-policy` / `bonsai-broker` `SB2STR02` verification and `bonsai-chat` v2/half-space UI controls.
- Aligned `bonsai-tools` (`ffn-plan`, `ffn-surrogate`, `weight-patch`) with `ffn_probe` schemas, added native Rust `weight-edit-eval execute` and `SB2CAP01`/`SB2STR02` cross-repo byte-layout vector tests, and fixed live wiring across `scripts/weight-editing/`.
- Wired `TalkerLoraAdapter` and `AsrLoraAdapter` (`bonsai-speech-lora-v1` JSON loading, sparse/dense `A`, zero-alloc ASR scratch, argmax + `dec.token_embd.weight`, `--lora-path`/`--lora-scale` CLI) end-to-end and added `inspect-gguf` / `diff-extract` to `bonsai-tools speech-lora`.

## 2026-12-02

- Retired offline Bonsai-2 Orca rank-1 LoRA research from `PLAN.md` in favor of Bonsai-2.5-native runtime residual steering (`docs/swift-lora.md` kept as historical archive and replay contract).
- Consolidated abliteration and steering documentation into [Residual steering and abliteration](residual-steering.md) alongside pure-Rust/PowerShell local extraction (`steering-extract`, `Invoke-SteeringPipeline.ps1`) and native UI surgical layer-band/threshold controls under `W9`.
- Runner accepts a per-request suffix draft limit in verified suffix sessions, including an ordinary-decode override.
- Prism can publish a standalone CPU suffix correction in the same layer pass as carried GDN and convolution replay.
- Prism uses one NEON fused multiply-add per packed-key score lane and preserves the binary64 accumulation order.
- Prism folded GDN replay publishes the matrix after kernel validation, eliminating a second full scan of carried recurrent state.
- Runner passes an explicit single decode worker to Prism when an X1 or X2 family is selected.
- Prism PQ2 CPU decode loads packed half-precision scales directly into NEON registers across all four row widths.
- Prism sampled and greedy suffix decoding index only newly committed tokens after the request's first full prefix check.
- Prism sampled suffix decoding commits fully accepted tiles from their computed KV, GDN and convolution state without recurrent replay.
- Prism suffix generation uses the fused final prompt block when the decoder supports it.
- CPU comparison requests reject duplicate fields and replay requires named preparation, build, owner and proof records.
- The broker rechecks Stop and the original readiness deadline before creating a model process.
- Speech responses enforce write deadlines through the final buffered or PCM frame.
- Native HTTPS reads reject successful returns at or after the original per-read or aggregate deadline.
- Release publication verifies each annotated tag object's SHA against the requested SHA.
- Update discovery rejects a missing publication timestamp on the newest eligible numeric release.
- Legacy checked-package updates share strict startup-handoff parsing with portable updates.
- Native Regenerate and same-card Retry preserve previously sent text after the prompt card is evicted.
- Rename, Delete and Edit dialogs suppress background Find and composer input from their first frame.
- Native tools integration tests use the compiled runtime probe so the bounded readers resolve in all-target checks.
- Speech request intake rejects a final socket read completed after its absolute deadline.
- Audio setup help owns window shortcuts and Escape from its first frame.
- Editing a queued native chat draft restores its original Unicode text and whitespace.
- Failed legacy update receipt writes release their exclusive handle before temporary-file cleanup.
- Update startup and apply handoffs reject positional records and duplicate fields.
- Pinned downloads confirm end-of-body framing before completing a resumable partial.
- Historical file scorers reject duplicate evidence and review fields even with matching byte pins.
- Public adapter reconstruction rejects nested data and evidence directories in either direction.
- Model-free runtime probes enforce final output bounds and recheck caller and deadline admission around capture after Job teardown.
- Broker frontend failures retain pipe transport ownership through the worker stop attempt.
- Fresh pinned HTTPS downloads reject unsolicited partial responses before writing payload bytes.
- Native Find processes Enter against current results when a transcript append arrives in the same frame.
- Sidebar query padding edits preserve native Find's local query, navigation and dismissal.
- Runtime promotion scoring rejects completed-gate reports containing only a byte-order mark and whitespace.
- Runtime promotion scoring requires named fields for released-service harness and package provenance.
- Teacher-forced and greedy replay comparisons require named fields for each capture arm.
- Foundation verifies that current DaisyRose candidates retain the same-run Runner helper with an unconditional upload.
- Release publication rechecks the exact tag and reviewed remote `main` before draft creation, asset upload and publication.
- Update discovery authenticates cached manifest and checksum bytes against the current asset digests before reuse or replacement.
- Rebuilt native branch cards retain committed image and video-keyframe attachments and preserve their history bindings.
- Streamed Markdown applies the paragraph dispatch floor to completed blank lines containing spaces or tabs.
- Public reference replay rejects duplicate and unknown request fields so misspelled digest pins cannot pass silently.
- Bonsai 2.5 calibration plans require named object fields throughout their source, case, capture and sequence records.
- Evidence archive admission and error redaction cover forward-slash and mixed-slash UNC paths.
- Regenerating an evicted multimodal prompt reuses its exact formatted text and ordered images, including video keyframes and image-only turns.
- Broker startup uses one readiness deadline across memory recovery attempts.
- Broker model readiness rejects duplicate `data` fields, including equivalent escaped names.
- Swift/Orca and PTQ1 file scorers bind original evidence and review bytes, including BOMs, to independent SHA-256 pins.
- Publication metadata retries recheck shared server cooldown within the existing retry allowance.
- The packaged bundle command tracks its caller's lifetime so payload copy checkpoints can observe caller exit.
- Portable bundle inspection and extraction reject duplicate ZIP central directory entries before inventory admission.
- Closed screening audit `#1` and retained Prism's `ClampedL2` `Q8_0` clipping and scale reference. [Quantized KV](quantized-kv.md#qualification-contract)
- Closed DaisyRose BF16 task-vector extraction after rank 32 captured 14.26% of probe energy, below the 50% gate. [Task-vector audit](evidence/daisyrose-task-vector-audit.md)
- Closed Swifting LoRA transfer after the tested candidates failed to improve overthinking on Bonsai 2.5 PQ2. [X2 vet](evidence/bonsai-2-5-x2-vet.md#swifting-bonsai-25-exploration-no-go)
- The pinned-linker diagnostic compiled and passed its local self-test and Windows process-identity control (`79f9603c`).
- Corrected the sandbox Case 1 fixture after the local `inference-authority-v1` check failed. The check was not retried. [Worker authority](sandboxing.md#worker-authority)
- Shared Talker/CodePredictor scratch passed package Release Clippy and three named unit tests on Windows ARM64 with `nightly-2026-11-12` (`1dfa2475`).
- U2's `ffn-plan` schema-2 source added one-site sensitivity screening on disjoint splits, role reporting, KL-gap and Softmax-Fisher scoring, and exact MCKP baselines. [Weight editing](weight-space-programming.md)
- The local compact KV and joined Q8 diagnostic stopped at native supervisor startup before Cargo or tests ran and was not retried. [CPU qualification](cpu-kernels.md#compact-kv-rotations-and-joined-q8-decode-siblings)
- Prism's CPU `GraphAllocator` now tracks root liveness across multi-hop views and aliases. [Screening ledger](research-register.md#august-to-november-2026-screening-ledger)
- Conversation switches and background rejection preserve each draft's Unicode selection for the session. [Native chat](ui-architecture.md#candidate-native-improvements)
- Streaming Markdown dispatch recognizes paragraph breaks across split CRLF.
- Branch transcript copying checks the history index before comparing message payloads.
- Broker pipe readiness and authenticated probes share one absolute deadline. [Broker policy](broker-policy.md)
- Closing worker output revokes broker pipe readiness.
- Update discovery honors server retry delays and preserves active cooldowns across concurrent responses. [Updates](releases.md#update-and-remove)
- In-process and cross-process update cache locks share one wait allowance.
- Bundle activation checks for cancellation before version publication and active selection replacement.
- Public adapter replay accepts independent SHA-256 pins for the exact report and toolchain bytes. [Public replay](adapter-public-reference.md)
- Native source ZIP inventory rejects conflicting spellings of implicit parent directories. [Native archive inventory](../tools/ci/README.md)
- Native source ZIP inventory rejects exact duplicate central directory names before indexing.

The offline Windows ARM64 trial at `c06365c3` selected three `bonsai-broker`
regressions for the absolute startup deadline, an already-ready worker at expiry
and pipe closure after readiness. The shell lacked the required SHA-256 API
during checker verification. The trial exited 1 before invoking the native
supervisor or Cargo, with no checker stdout or receipt and all three cases
skipped. The selected workload estimated four minutes with a five-minute total
allowance and ended after 0.27 seconds. AC was connected at 99% at both endpoints,
Energy Saver was unknown and no scratch directory was created. Compiled and
device acceptance remain open.

- **Native chat.** Branch comparison now checks cancellation inside long Unicode
  spans and during source verification. Acceptance requires the captured draft
  revision or committed history prefix. Later appends preserve an intact prefix.
  A successful Undo or Redo still records the draft revision and recovery change
  when a subsequent paste in the same frame exceeds the edit limit.
  [Native editing and comparison](ui-architecture.md#candidate-native-improvements)
- **Portable delivery.** Bundle creation and extraction check cancellation
  between bounded payload reads and writes and before publication or activation.
  Cache pruning checks the package directory's delete access before touching
  its contents, preserving the complete cache of a running bundle.
  [Bundle format](chat-packages.md#bundle-a-package-into-one-executable)
- **Evidence replay.** Archive intake rejects duplicate JSON fields and
  positional file entries. Historical runtime-promotion replay can require an
  independently pinned manifest SHA-256 and hashes the original bytes, including
  any UTF-8 BOM. [Archive and replay commands](../tools/bonsai/README.md)
- **Native tools.** Request-timing start receipts now require zero work across
  all 12 phases and unset generation outcomes. Model-free probe output is read
  through a byte limit after Job teardown, with a control for a stream exactly
  at the cap and one byte over it.
  [Source request attribution](validation.md#bounded-source-request-attribution)

The offline Windows ARM64 `bonsai-ci rust-check` workload at `5bad3183`
selected five `bonsai-tools` library regressions for bundle pruning and copy
cancellation, timing receipt intake, archive ambiguity and promotion replay.
The prebuilt supervisor matched the v0.3.28 producer and receipt. It rejected
the selected Cargo target inside the primary checkout, exited 1 before Cargo
started and produced no test receipt or standard output. All five cases were
skipped. Total time was 0.70 seconds against a 240-second estimate and 300-second
allowance. AC was connected at 99% at every endpoint. Energy Saver was unknown
initially and off at both group endpoints and the final aggregate observation.
Scratch was removed. Compiled, device and independent replay verdicts remain open.

- **Native chat.** Fixed the streaming Markdown panic when a paragraph break
  arrives after the minimum delay but before the adaptive delay. Draft replacement
  now checks the scratch space for both undo records before mutating text. A
  paste delivered in the same input frame as Undo starts a new undo branch.
  The comparison worker verifies both source texts before offering a branch
  replacement. [Native editing and comparison](ui-architecture.md#candidate-native-improvements)
- **Broker readiness.** Explicit Vulkan and composite launches reject a worker
  reporting effective CPU placement. Vulkan also rejects advertised per-request
  sampling controls that the pinned executor cannot serve. [Adreno](adreno.md)
- **Portable bundles.** Manifest digests are written in lowercase. Windows ARM64 inspection, extraction and install verification accepted 32 KiB in stored and deflated ZIPs and rejected one additional expanded byte before installation. [Package format](chat-packages.md#bundle-a-package-into-one-executable)
- **Q1/U5.** The paired scorer checks the word ranges for Scene, Continuity,
  Revision and Practical ideation. The timed companion keeps its schedule check.
  Receipts identify the scorer source, applicable checks and captured prompt
  hashes when supplied. All five prompt hashes matched the published text.
  [Writing packet](daily-use-review.md#paired-objective-checks-for-extra-effort)

The local offline Windows ARM64 Release selection at `dfd3d7f4` passed two of
14 planned regressions. The broker's explicit Vulkan/composite readiness case
and the stored/deflated manifest-boundary case passed. The next bundle roundtrip
recompiled dependencies and `bonsai-tools` under a fresh temporary directory.
Its deadline stopped the owned process tree before the test produced output.
Eleven cases were skipped. The supervisor executable matched its v0.3.28
producer and cache receipt after an initial check against the candidate's
different source tree stopped before invoking Cargo. The original clock covered
both admission steps. Total time was 320.21 seconds against a 345-second
estimate and 390-second allowance. AC was connected at 99% at all observed
endpoints. Energy Saver was unknown at initial intake and off at each attempted
case endpoint and final cleanup. Scratch was removed. The full UI and scoring
regressions, device acceptance and independent rubric assessments remain open.

- **R1 package identity.** The offline check verified the installed Runner v0.3.28 launcher and broker, the pinned Prism v0.1.48 archive and all nine installed runtime files. [Release smoke test](releases.md#runner-publication-gates)

The launcher and broker matched their build digests in the cached release
manifest for Runner `e60c851b25ed96e35df7213a7d807e04dbc12fca`. Both contained
the complete tagged Prism lock text, allowing LF or CRLF. Its LF SHA-256 was
`ad28d8f7b7e0bc6a9246ac6cc397fd3ee45038b11c049ea8bb658b3acc26ada3`.
The v0.1.48 archive matched `3a1c870ba671c7ab0297489b339044e5ef5bc05e067e0ffa7ffdfb305ebf1a5f`.
All nine installed filenames, byte lengths and SHA-256s matched. Effective
placement and actual-model acceptance remain open. Future hosted packaging
compares the extracted launcher's provisioning lock digest against the release
checkout.

- **Portable output.** The builder now publishes a completed executable with
  a Windows move that requires an unused destination. Added a two-publisher
  control for winner bytes and cleanup. [Bundle creation](chat-packages.md#bundle-a-package-into-one-executable)
- **Native chat.** Added a process-bound Windows UI Automation fixture for
  Settings focus and a composer regression covering backward selection across
  Hebrew, a decomposed accent and a joined emoji through Delete, Undo and Redo.
  Interactive desktop and assistive-technology acceptance remain open.
  [Preview and editing controls](validation.md#candidate-reference-guided-controls)
- **S2/S3.** Added offline corpus word error rate scoring with pinned
  transcripts, exact PCM pairing and per-clip edit counts. Corrected the ASR
  replay instructions to take the arithmetic identity from the producing
  revision. Independent reference transcripts and current-model scoring remain
  open.
  [Speech scoring](../tools/bonsai/README.md#offline-asr-word-error-rate)
- **U4 and P1.** Greedy replay now accounts for every logits row and exported
  KV, convolution and recurrent state snapshot against Prism's per-arm limit.
  Public adapter replay checks the producer toolchain against the sealed
  source generation and hashes the exact toolchain bytes it parsed. Authentic
  captures and independent all-48 replay remain open.
  [Greedy replay](../tools/bonsai/README.md#free-running-greedy-divergence) ·
  [Public replay](../tools/native-reference/README.md#public-authoring-reconstruction)

The package inspection and focused-check workload at `30adadb7` closed in
1.21 seconds against a four-minute estimate and five-minute allowance. The
installed package and runtime inspection passed. The native supervisor
rejected the PowerShell driver's decimal `timeoutSeconds` in all three
compiler groups before Cargo started. Eleven tools tests, the composer case
and the accessibility fixture compile remain unverified. Scratch was removed.
AC was connected at 99% with Energy Saver off at both endpoints of the whole
workload and of each group. No model ran.

A separate read-only PQ2/PTQ1 tokenizer inventory selection stopped in
0.98 seconds against a 90-second estimate and 150-second allowance. The
digest-verified v0.3.28 package executable was the GUI launcher and rejected
the console-only supervisor command. PQ2 did not start, PTQ1 was skipped and
no receipt or scratch file was produced. AC was connected at 99% with Energy
Saver off at the aggregate and attempted-arm endpoints. The tool guide now
identifies the source-bound console build and its advertised commands.

The integrated source passed the owned-language guard, workspace Rust
formatting, Markdown lint for all eight changed guides and `git diff --check`.
Offline Cargo metadata identified `preview_accessibility` as a chat integration
test. The ASR contract's v5 arithmetic string matched the Rust source.

The DaisyRose readiness source at `798ad043` passed six named offline
`bonsai-ci rust-check` cases on Windows ARM64 Release using
`nightly-2026-11-29-aarch64-pc-windows-msvc`. The five `bonsai-tools` cases
covered pinned review and enabled-lock generation, forward and rollback replay,
and candidate provisioning. The broker case covered both pinned cache paths.
The `bonsai-ci` workflow fixture was selected on the binary target and did not
run. Automatic approval review declined a corrected invocation under the
closed owner-device allowance. The workload took 155.59 seconds within
300 seconds and removed its scratch. AC was connected at the aggregate and
each group endpoint. Charge was 84% at intake, 83% at exit, and Energy Saver
was unknown. The checks used synthetic fixtures.

- Exposed the verified PQ2 DaisyRose broker case as a separate Foundation owner
  workload and added the source-bound Runner helper to the hosted checker handoff.
  The offline workflow startup check and 16 staged-index fixtures passed.
  Hosted preparation and owner execution remain open.
  [Broker case](validation.md#verified-daisyrose-broker-service) ·
  [Checker handoff](../tools/native-reference/README.md)
- Enabled-lock generation now authenticates the pinned DR-G2 review application
  receipt and replays the score against the exact scored evidence and adapter.
  Qualified independent agent assessment remains open.
  [Promotion checklist](daisyrose-composition.md#default-on-promotion-flip-checklist)
- DR-C1 capture holds the native idle-sleep guard through evidence retention.
  Independent replay verifies the original allowance, supported device, checker,
  per-arm Job and stdout, and power conditions. Effective backend attribution
  and actual-model acceptance remain open.
  [CPU replay](../tools/native-reference/README.md#active-pq2-daisyrose-cpu-replay)
- DR-C2 verifies explicit selections of either recognized cache path against the
  compiled lock. Explicit provisioning receipts report candidate integrity.
  Immutable hosting and enabled-package acceptance on X1/X2 remain open.
  [Packaged qualification](daisyrose-composition.md#packaged-dr-c2-qualification)
- Bound DR-G2 unblinding to the frozen scores, capture and fresh key. The
  replacement capture checks the pinned exclusion inventory and records the
  requested server profile, reasoning mode and per-arm completion caps.
  Authenticated inputs and independent agent scoring remain open.
  [Review and replacement capture](daisyrose-composition.md#active-pq2-review-and-replacement-capture)
- Added a bounded configured-scale DR-C1 rollback capture and independent
  replay of four complete state snapshots, logits and token histories. Replay
  binds the source checker, owner and Job receipts. Actual-model rollback,
  effective backend and writer-basis verdicts remain open.
  [Rollback replay](../tools/native-reference/README.md#replay-configured-daisyrose-source-graph-rollback)
- Prepared DR-C2 for candidate promotion. Setup can reuse the existing SHA-keyed
  cache when the hosted destination is absent. Repair verifies the locked bytes,
  and a missing hosted adapter fails broker handoff. Added first-run, Retry and
  opt-out controls. Immutable hosting, compiled acceptance and matched-power
  X1/X2 packaged qualification remain open.
  [Packaged qualification](daisyrose-composition.md#packaged-dr-c2-qualification)

The integrated source at `70204605` passed the owned-language guard and
Markdown lint for four changed guides. The offline `bonsai-ci rust-check`
workload selected six Windows ARM64 fixtures across `bonsai-tools`,
`bonsai-broker` and `bonsai-cpu-policy`. Each invocation exited 1 before
compilation because the explicit nightly argument omitted
`-aarch64-pc-windows-msvc`. All six cases were skipped and no check receipts
were written. The run closed and removed scratch in 0.96 seconds, against a
175-second estimate and 230-second allowance. AC was connected at 62% with
Energy Saver off at the aggregate and each group endpoint.

The DR-C1 worker ran `cargo test --locked --offline -p bonsai-tools --lib
daisyrose_` at `a60eafee` source after a shared build-directory access error
stopped the initial invocation before compilation. Using an existing separate
build directory, compilation took 63 seconds. Eight synthetic cases passed,
including the new rollback replay. Two provisioning cases failed Windows
folder ACL checks and the generated-fixture lock case failed the artifact path
guard. Power is unknown. Neither run executed a model.

- Added DR-G2 reblinding with independent SHA-256 pins for the capture,
  responses, original packet and original key. The historical X2 replay
  files were absent from the documented local staging. Independent review
  remains open. [Review and replacement capture](daisyrose-composition.md#active-pq2-review-and-replacement-capture)
- Added DR-C1 fixed-step logit comparison for paired scalar- and
  NEON-requested CPU captures, with independent owner receipt pins and
  per-arm numerical verdicts. Current-model captures, effective execution,
  writer basis, rollback and accelerators remain open.
  [CPU replay](../tools/native-reference/README.md#active-pq2-daisyrose-cpu-replay)
- Moved DR-C2 digest and GGUF metadata validation onto the same locked file
  handle before cache replacement. The repair control rejects a hash-matching
  partial whose target count disagrees with the lock and preserves both
  files for recovery. Immutable hosting and X1/X2 packaged acceptance remain
  open. [Packaged qualification](daisyrose-composition.md#packaged-dr-c2-qualification)
- Added parent-pinned activation edits that preserve untouched targets and
  a pruning gate that requires smaller factor payload and GGUF file size.
  A measured candidate and disjoint quality verdict remain open.
  [DaisyRose edits](daisyrose-composition.md#zero-retraining-extraction-direct-edit-remediation-and-split-disjointness-discipline)

The DaisyRose fan-out at `804b5675` passed the owned-language guard and all
eight selected `bonsai-tools` library cases with offline
`bonsai-ci rust-check` on `nightly-2026-11-29` Windows ARM64 Release.
The exact cases covered sealed reblinding, authenticated CPU comparison,
candidate provisioning and corrupt-cache recovery, parent-pinned folding
and ridge realignment, and two rank-allocation controls. The command exited
0 with no skipped cases. The workload took 42.15 seconds against a
240-second estimate and a 300-second allowance. AC was connected at 60%
with Energy Saver off at both aggregate and fixture-group endpoints.
Scratch was removed. The workload used synthetic fixtures.

- Prepared P3's held, source-bound PTQ1 broker case and explicit PQ2 recovery.
  The case checks typed context rejection, disconnect cleanup, fresh PTQ1
  replay, PQ2 recovery and both locked GGUF digests after teardown. Foundation's
  owner opt-in exposes the case separately and defaults to standalone PQ2.
  Offline workflow startup, 16 startup fixtures and four hosted-admission
  script fixtures passed in 2.14 seconds under a declared 30-second allowance.
  AC was connected at 57% at the recorded endpoints, with Energy Saver unknown.
  Hosted package and owner-device model acceptance remain open.
  [P3 service packet](validation.md#explicit-ptq1-service-and-pq2-recovery)
- Completed D1 source controls for copying from the retained verified portable
  stage handle, cancelling during the copy and retrying safely. Setup preserves
  its stage request when teardown is unconfirmed. Retry and update activation
  require confirmed cleanup, including speech preparation while text chat is
  available. Compiled UI controls and clean-device setup/update acceptance
  remain open. [UI setup](ui-architecture.md)
- Bound the historical registry CPU scorer's preparation, messages and arm
  JSON to the exact bytes it parses. The focused control verifies the digest
  before BOM normalization. Durable retrieval and the original independent
  packet replay remain open. [Historical replay](validation.md#historical-scorer-replay)
- Added U4 offline raw-greedy replay with up to 8,192 total prompt and generated
  tokens. It verifies both feedback chains and every full-vocabulary snapshot,
  reporting divergence and KL over their shared history. Compiled, model and
  complete sampled review remain open.
  [Greedy divergence](../tools/bonsai/README.md#free-running-greedy-divergence)
- Closed the C1 source fixture gaps for isolated checks-only/build-only inputs,
  caller environment restoration and distinct multiline bootstrap cache
  identities. Thirteen focused PowerShell cases passed across two declared
  30-second allowances in 0.24 and 1.67 seconds respectively, with AC connected
  at 54% and 55% and Energy Saver unknown. Hosted cache and portable verdicts
  remain open. [C1 contracts](../tools/ci/README.md#current-source-acceptance-contract)

The fixed Windows ARM64 Release trial at `023efe99` used pinned
`nightly-2026-11-29` and offline `bonsai-ci rust-check`. It passed all six
exact controls for P3 canonical intake, explicit CPU profile selection,
driver profile and hosted inventory admission, portable copy cancellation and
historical parsed-byte replay. Both broker and tools groups exited 0. The trial
used 61.27 seconds including cleanup against a 270-second estimate and a
300-second allowance. AC was connected at 57% with Energy Saver off at the
aggregate and both group endpoints. Temporary logs and build outputs were
removed. The workload selected no actual-model or performance checks.

- Completed the source work for exact broker spelling-set comparison in locked
  Bonsai 2.5 and NariQ inventory reports. The report records a canonical policy
  digest and both directions of spelling differences. CI routing and cache
  inputs include the compile-time fixture. Owning compiled checks, actual
  inventories and native count/generation acceptance remain open.
  [Control-token inventory](../tools/bonsai/README.md#control-token-inventory)
- Added U4's offline common-prefix comparison for two to sixteen supplied
  tokens. It verifies retained stdout and full-vocabulary logits and reports
  per-position top-1 agreement and F64 KL. Corrected log-softmax normalization
  at large finite offsets. Compiled, actual-model, longer-prefix, free-running
  and sampled controls remain open.
  [Teacher-forced comparison](../tools/bonsai/README.md#bonsai-25-teacher-forced-comparison)
- Kept each archive manifest attached to the exact locked read handle and added
  a packaged control for replaying a rejected promotion result after source-path
  loss and rejecting a same-length payload change. Compiled acceptance, authentic
  historical replay and durable owner storage remain open.
  [Evidence retention](validation.md#evidence-retention)
- Documented B25-1's portable recovery command with explicit PQ2, CPU, both
  adapter opt-outs and the existing data directory. Added a shared-parser
  control. Verified the A1 owner handoff wiring in source. Compiled controls,
  hosted preparation and X1/X2 acceptance remain open.
  [Recovery options](development-guide.md#runtime-selection)
- Added Doctor's scoped X1/X2 SKU observation from the Windows processor name,
  with unknown results for missing, incompatible and ambiguous labels.
  Independent silicon identity and accelerator readiness remain open.
  [Hardware inventory](hardware-capabilities.md#native-cpu-observations)

The fan-out selected six exact `bonsai-tools` library controls for offline
Windows ARM64 Release with the pinned `nightly-2026-11-29` compiler. The fixed
five-minute workload reserved 260 seconds for the supervised build and tests.
The driver rejected the scratch directories inside the checkout and exited 1
before Cargo started. All six test selections were skipped and no check receipt
was produced. The trial ended after 0.18 seconds, scratch was removed and both
AC endpoints were connected at 52% with Energy Saver off. The workload remained
closed with no compiled verdict.

- Added native control-token inventory extraction for the two Bonsai 2.5 and
  three NariQ weights in the compiled locks. The inventory binds the verified
  GGUF, exact tokenizer inputs and token IDs. Inventory extraction on real
  artifacts and broker policy parity remain open.
  [Control-token inventory](../tools/bonsai/README.md#control-token-inventory)
- Completed W2's offline replay of frozen edits. It binds the locked PQ2 and
  DaisyRose inputs, recomputes the canonical edited GGUF identity and checks
  the candidate bytes. Active Prism multi-rank dense/sparse loading and the
  three-arm evaluator remain open. [W2 replay](weight-space-programming.md#comparison-and-retention)
- Added U1's model-free canonical input identity and manifest admission with
  split-leak rejection and one bounded PQ2 capture. Updated the W8 fitter to
  accept the pinned collector's Bonsai 2.5 labels with their locked model
  digests and packed sizes. Corpus review, native capture and compiled
  acceptance remain open. [U1 manifest](../tools/bonsai/README.md#bonsai-25-calibration-manifest)
- Corrected archive path alias admission, moved payload verification before
  manifest publication and documented the offline handoff for historical
  scoring. Durable storage, packaged compiled checks and complete real-packet
  replay remain open. [Evidence retention](validation.md#evidence-retention)

The fan-out selected five named `bonsai-tools` library cases with offline
`bonsai-ci rust-check` on `nightly-2026-11-29` Windows ARM64 Release. The fixed
five-minute workload reserved 260 seconds for the owned build and checks.
Cargo exited 101 on a calibration fixture type-inference error before any case
ran. Four later selections were skipped. The fixture was corrected in
`1732d8c3` after the workload ended. Aggregate elapsed time was 98.6 seconds,
scratch was removed and both AC endpoints were connected at 41% with Energy
Saver off. No compiled test verdict was produced.

- Froze the W1 adapter-edit contract for disjoint evaluation, independent review, quality margins, useful-answer latency and sampled peak private bytes. W5 owns candidate verdicts. [W1 contract](weight-space-programming.md#w1-accuracy-latency-and-memory-gates)
- Prepared the standalone Bonsai 2.5 PQ2 broker case and restored Foundation's
  bounded same-run A1 handoff to a run-assigned owner. The owner verifies the
  hosted package before bootstrap and records power around three model lifetimes.
  Compiled, hosted and owner-device acceptance remain open.
  [Daily-use review](daily-use-review.md#source-and-acceptance-handoff)
- Fixed P1's numerical-helper tolerance arguments and bound the scalar auditor
  to the exact report bytes it checks. Mapped nine R3 fixtures to their Cargo
  targets at the pinned Prism revision. Compiled and independent real-packet or
  device verdicts remain open. [Public replay](adapter-public-reference.md) ·
  [R3 controls](validation.md#r3-restore-and-cache-hit-controls)
- Bound source request timing to explicit adapter-free Bonsai 2.5 PQ2 and PTQ1
  weights, the hosted checker digest and both Prism timing receipts. Compiled
  controls, the owner handoff and the two source-session captures remain open.
  [Source timing](validation.md#bounded-source-request-attribution)
- Corrected C1's portable compiler-pin fixtures and restored the checkout's
  linker and CRT policy for named Windows ARM64 regression builds. Both focused
  check commands now direct Cargo intermediates to the selected scratch target.
  [CI checks](../tools/ci/README.md)
- Enabled the documented B25-1 adapter-free CPU recovery options for verified
  package launches. The package fixture covers explicit PQ2, CPU placement,
  both opt-outs and the existing data directory.
  [Recovery options](development-guide.md#runtime-selection)
- Hardened paired creative scoring (U5) against duplicate keys and positional
  captures. Its CLI controls cover exact answer hashes, fixed denominators and
  rejected records. [Paired objective checks](daily-use-review.md#paired-objective-checks-for-extra-effort)
- Reserved PCM16 rounding headroom in loudness-matched listening copies and
  added a control for a signal whose quantized output would exceed the estimated
  input ceiling. [Speech measurement](performance-expectations.md#q4-speech-resource-comparison)

Local focused checks selected the audio rounding and gain-clamp cases and the
CI checkout target policy case with offline `bonsai-ci rust-check` on
`nightly-2026-11-29` Windows ARM64. Cargo exited 101 before compiling either
package because the configured shared Cargo build lock was outside writable
scratch. The second audio selection was skipped. No Rust test verdict was
produced. Both AC endpoints were connected at 29% with Energy Saver off. The
declared five-minute workload ended in under two seconds and removed its scratch
directory. Hosted, device and rubric acceptance remain in [PLAN.md](../PLAN.md).

## 2026-11-30

- Implemented the candidate check, fresh three-lock audit and promotion
  reservation from the 100-run CI audit. The hook screens the immutable tip
  for structural Markdown and reports local Linux coverage. Platform
  boundaries, ASR worker containment, bounded hosted UI crash capture,
  source-derived Hexagon reports and pinned Windows toolchain setup are in
  source. The owner-operated candidate verdict, required GitHub App rule and
  owning hosted checks remain open. [Candidate admission](../tools/ci/README.md#admit-a-candidate-before-updating-main) ·
  [CI audit](evidence/ci-failure-audit.md#prevention-design)
- The second fan-out reduced the open checklist from 246 to 229. It closed two
  CPU layout review entries covering ciot T2P, rten-gemm and KleidiAI and
  consolidated 15 overlapping entries. Revisit the layouts only for an
  attributed projection bottleneck. [CPU layout contract](cpu-kernels.md#external-layout-and-microkernel-references)
- Verified the sparse GGUF fixture, the standalone Vulkan parity control and
  the Bonsai 2.5 PQ2/PTQ1 request-timing producer at the pinned Prism source.
  Retired the duplicate setup steps, mapped the independent R3 fixtures and
  recorded the historical scorer consumers. Windows sparse-file qualification,
  Vulkan device parity, the active timing handoff and real-packet replay remain
  open. [Prism conformance](prism-upstream-tests.md) ·
  [Adreno parity](adreno.md#opencl-access-and-source-audit) ·
  [Validation](validation.md)
- Added a native artifact regression for sibling publication while host guards
  are retained, with exact DELETE sharing denial and workspace cleanup. Clarified
  the OpenCL graphics-probe contract. The compiled artifact regression, native
  AppContainer integration and OpenCL device evidence remain open.
  [Isolation](../PLAN.md#isolation-transport-and-recovery) ·
  [OpenCL pilot](adreno-pilot.md)
- Assigned the remaining publication recovery, long-chat and large-request intake
  controls to their owning gates. The context, LUT, accelerator, behavioral
  correction and conditional loading/cache items retain their independent cases
  and activation criteria. [Remaining work](../PLAN.md)
- Removed 18 open checklist entries. The broker lifecycle now has one owner in
  A1, Find/sidebar and attachment cases live with their application gates,
  and Prism Foundation cache and scheduling acceptance lives in R2. The
  screening cases for cancellation, memory, speculation, streaming and receipts
  remain with their owning qualifications. The same runtime items now own
  conditional drafter sharing and delayed recurrent state.
  [Remaining work](../PLAN.md)
- Closed the draft undo design review. Inverse operations replaced full
  snapshots, reducing the UTF-8 undo payload ceiling from 32 MiB to 1 MiB and
  capping history at 64 groups. The existing 864-interleaving broker scheduler
  control and integration cases covered the scoped Shuttle dependency review.
  X1 editing, compiled scheduler and live cancellation acceptance remain open.
  [Native editing](ui-architecture.md#candidate-native-improvements) ·
  [Focused controls](validation.md#focused-local-checks)
- Verified that the tagged v0.3.23 Runner source and the current checkout share
  the same Prism 0.1.47 bundle lock. The historical linker-child identity is
  recorded as unknown. The pinned Prism tree has no tracked C, C++ or CMake
  implementation files. Runner's Rust queue binding and removal of the live
  PTQ1 publisher collector are complete in source. Distributed package, hosted
  ABI/geometry and independent numerical replay checks remain open.
  [Distribution](releases.md) · [C++ retirement](cpp-retirement.md)
- Retired the satisfied residual-projection release prerequisite and landed FFN
  compaction source milestone. Consolidated exact-codec research and deferred
  Prism API work under the existing contracts. The Gradient TTT low-return
  decision remains in the screening record.
  [Prism conformance](prism-upstream-tests.md) ·
  [Screening research](research-register.md#speculative-decoding-kv-free-context-and-confirmed-low-roi-controls)
- Added planned, completed, scored and missing counts to the paired creative
  scorer, with malformed and incomplete capture controls. Chunk-manifest
  diagnostics now name the input or output stage. The historical path error
  remains undiagnosed and the selected Rust tests still need compiled verdicts.
  [Creative review](daily-use-review.md) ·
  [Mapping and startup](swift-memory.md#mapping-and-startup)
- Retired the original Swift publisher's X2 thread screen, exact-candidate model
  smoke and UCRT release path. The candidate build and runner commands were
  retired, and native Bonsai 2.5 and prior verified releases own recovery. The
  archived original candidate remains available for exact historical replay.
  [Runtime candidates](runtime-candidates/README.md) ·
  [Historical X2 screen](cpu-kernels.md#x2-cpu-thread-screen)
- Consolidated the Prism mapped read-ahead candidate in the Snapdragon cold-launch
  attribution work. The owning item retains exact hash, fallback, cleanup and
  matched X2 cold/warm controls. [Snapdragon survey](../PLAN.md#snapdragon-performance-survey-implementation)
- Consolidated CPU baseline pin selection and the matched complete-request
  verdict under the current CPU acceptance and comparison owners. Recorded the
  screen size limits in the numerical and resource contract.
  [CPU acceptance](cpu-kernels.md#numerical-and-resource-acceptance) ·
  [Comparison admission](cpu-kernels.md#current-source-comparison-admission)
- Closed the independent signed constant floor-division screen after the source
  review found no eligible production caller. A measured qualifying hotspot
  may reopen it within its kernel work.
  [Signed constant floor division](cpu-kernels.md#signed-constant-floor-division)
- Closed the `#25` source audit. The audited decode and tiled-prefill paths
  already share preparation across their compatible recurrent projections.
  Moved `#27` fused GDN, `#29` layout and tail balancing, and `#38` grammar
  transaction qualification into their existing CPU and speculation items.
  [CPU kernels](cpu-kernels.md) · [Inference algorithms](inference-algorithms.md)
- Consolidated long-draft qualification under native editing and long-chat
  recovery, including source insertion, full draft restoration, undo/redo and
  the prerequisite for raising serialized limits. Moved the named UI and speech
  analysis and controls into their native UI and sequential-decoder items.
  [Native application backlog](../PLAN.md#application-and-daily-service)
- Verified the existing native TTS and ASR serving paths reach their threaded
  projection and chunked speech code. Removed the deferred source integration
  entry. S1–S3 own speech qualification and the owning compiler/regression
  entry owns the separate transport scan. [Speech backlog](../PLAN.md#complete-c-retirement)
- Wired `inference-authority-v1` and `log-capture-v1` into the native sandbox
  workflow with their respective fixed workloads and budgets. Workflow startup
  checks, focused startup fixtures and actionlint syntax checks passed locally.
  Hosted sandbox qualification remains open. [Sandboxing](sandboxing.md)
- Removed the already-closed October–November 2026 foundational-proof screen.
  Reopen implementation only for a finite-size, numerically stable, low-constant
  construction that fits the active graph and matched-power acceptance gates.
  [Open math conjectures](open-math-conjectures.md)
