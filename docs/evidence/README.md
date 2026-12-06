# Retained evidence

Keep inputs and records required by the consumers below under the
[retention policy](../validation.md#evidence-retention).
Historical records may name retired Python tools or external Python sources.
Preserve those identities as inert evidence; use the current Rust/PowerShell
consumers below without installing or executing the recorded Python tools.

| Retained material | Current consumer |
| --- | --- |
| [CI failure audit](ci-failure-audit.md) | Root causes for 100 failed runs, targeted prevention and pending hosted acceptance |
| [Prism 0.1.35 delivery](prism-0.1.35-release.md) | Current `0.1.35` runtime/source lock, Foundation bundle `45546690940`, `inference-lock` replay, independent ZIP re-verification and promoted `RSQ4KVF_RELEASE` / `NARIQ_TRELLIS_RELEASE` / `BONSAI_2_5_RELEASE` gates |
| [Bonsai 2.5 X2 vetting](bonsai-2-5-x2-vet.md) | Bounded AC X2 `PTQ1_0` vs `PQ2_0` real-weight parity/memory/latency trial (`106.1 s`), Orca `1.3` digest parity, DaisyRose `r16` rollback (`6/6`), `bonsai-2.5-pq2` Orca-free `DR-G2` Trial #2 (`887.0 s`, 3 Thinking-ON + zero-scale), Trial #3 (`138.8 s`, `n = 1` Thinking-OFF `creative-b25-001` supplement -> `drG2Passed: false`, `9d8e9a71...`), and Trial #4 (`459.9 s`, `n = 3` disjoint Thinking-OFF `creative-b25-002..004` supplement sealing `c708ef98...` -> delegated blinded `drG2Passed: true`, `eff37bb1...` across `4/4` gates, promoting `Ternary-Bonsai-2.5-27B-PQ2_0` Orca-free + local-verified `daisyrose-npu-r16-drw1.gguf @ 1.0` as native default) |
| [Orca residual projection X2 vet](orca-residual-projection-x2-vet.md) | Bounded X2 Trial #1 (`50.632 s`, `0.0` parity, 64-layer probe, `:1.0:np` rollback) and Trial #2 Arm 4 startup memory block (`11.2 GiB` avail vs `14.1 GiB` `vmmemWSL`); default stays off pending `v0.1.49+` repin and bounded AC X2 qualification |
| [Prism 0.1.34 delivery](prism-0.1.34-release.md) | Prior `0.1.34` runtime/source lock, original release receipt, 8-crate registry delivery, promoted capability gates and independent lock-update replay |
| [Prism 0.1.32 delivery](prism-0.1.32-release.md) | Prior 0.1.32 runtime/source lock, original release receipt, registry delivery, bounded X2 broker-pipe trial and independent lock-update replay |
| [Prism 0.1.31 delivery](prism-0.1.31-release.md) | Prior 0.1.31 runtime/source lock, original release receipt, registry delivery and lock-update replay |
| [Prism 0.1.30 delivery](prism-0.1.30-release.md) | Prior 0.1.30 runtime/source lock, original release receipt, registry delivery and lock-update replay |
| [Prism 0.1.28 delivery](prism-0.1.28-release.md) | Prior 0.1.28 runtime/source lock, original release receipt and 0.1.29 registry delivery |
| [Daily-use readiness](daily-use-readiness.md) | Actionable qualification failures, bounded local-check outcome and open daily-use/isolation acceptance gates |
| `cpp-retirement-model-free.json` | [TTS decode-graph fixture provenance](../../src/speech-tts/tests/fixtures/decode-graph-v1.provenance.json) |
| `weight-patch-sanity/` | [Initial four-fact adapter-cost smoke](weight-patch-sanity.md): independent answer, accounting, resource, supervision and power review |
| `lora-weight-edit/` | [Direct LoRA weight edit](lora-weight-edit.md): independent edit derivation, candidate digest, complete factual, storage, supervision and power review |
| [DaisyRose task-vector audit](daisyrose-task-vector-audit.md) | Closed Gate 1 (`DR1`) no-go summary for raw BF16 task-vector LoRA extraction (`E(32) = 14.26% < 50%`) |
| [DaisyRose spectral-denoising audit](daisyrose-spectral-denoising-audit.md) | Closed Track A (`DR-A1`) empirical Rademacher-null + Gavish–Donoho summary (`saturated-high-rank-tail`, `81.98%` bulk, Track A standalone `DR-A2` no-go) |
| [DaisyRose multi-rank wiring & bounded vet](daisyrose-multirank-wiring-vet.md) | Source-bound Prism + Runner multi-rank wiring commits, local verification counts, bounded 4-layer F16 export/verify and 27B `scale = 0.0` parity vet (live `:0.5` rollback arm skipped; repin/lock/CI open) |
| [DaisyRose DR-E1/DR-G2 screen & AC vets](daisyrose-dr-e1-dr-g2-screen.md) | Full 64-layer `DR-E1` extraction, `91298a4c` matched-AC 64-layer parity/rollback/`3.16%`-overhead vet pass (`<= 10%`), and closed incomplete battery/`28d47fe`/`91298a4c` `DR-G2` captures awaiting awake 4-category screen & independent blinded rubric assessment |
| `hexagon-public-qaic-41171859264/` | [Signed-Q2 source lock](../../config/hexagon-signed-q2-candidate.lock.json), public-wire review and [Windows ABI replay inputs](../../tools/hexagon/windows_queue_abi.ps1) |
| `hexagon-public-qaic-41169481882/provenance.json` | Supplemental template notices referenced by the current [QAIC provenance](hexagon-public-qaic-41171859264/provenance.json) |
| [Hexagon operation inventory](hexagon-swift-operation-ledger.json) and [K-tiling audit](hexagon-k-tiling-and-reduction-audit.json) | [Static policy verifiers](../../tools/hexagon/README.md) and [current traffic, budget and resident derivation](../../tools/hexagon/resident-host.md) |
| Hexagon signed-package, projection-binding, FD/session and advance-control records | [Experiment lock](../../config/hexagon-experiment.lock.json), [signed-Q2 lock](../../config/hexagon-signed-q2-candidate.lock.json) and their archive manifest |
| `hexagon-adapter-session-20261103/model-device-request.json` | Request template for native `bonsai-tools hexagon-tools --operation model-device` preparation |

Preserve required replay bytes, notices and integrity records. Supplemental
QAIC provenance supplies template notices, not missing payloads or an independent
replay. An observation qualifies only its recorded source, tools and workload.

For QAIC run `41171859264`, the host receipt and two Cabal install plans are
stored as `.json.gz`. The offline verifier checks each compressed file against
`retention.gzipStorage` and its decompressed bytes against the original
`retainedFiles` entry. Decompress a member to inspect the original hosted paths.
