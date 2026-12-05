# X2-90 indexed recurrent replay and F16 verifier controls — 2026-12-04

## Closed model-free and physical workload

Native Snapdragon X2 Elite Extreme X2E94100, Windows ARM64. The independently
observed system Vulkan inventory returned exactly one eligible Qualcomm native
GPU, `Qualcomm(R) Adreno(TM) X2-90 GPU`, vendor 20803, device 909329968,
driver version raw 2151018496, device API version 4210983. The native loader
and application API versions were 4206893 and 4206592. Both enumerated
Microsoft layered/CPU alternatives are excluded by the Prism selector. This
inventory used the graphics-probe policy, not either broker serving route.
The owner has no available physical X1; no X1 verdict is inferred.

The exact published Prism revision is `31d60fab05d9806b117878c33920a5f99c8629cf`
(v0.1.53). Prepare the source-bound native `bonsai-adreno-vulkan` library-test
image outside the device allowance using `cargo +nightly-2026-11-09 test --locked
--release --target aarch64-pc-windows-msvc -p bonsai-adreno-vulkan --lib --no-run
--message-format=json --jobs 4`. The single matching 3,355,648-byte image has
SHA-256 `58b57b4e267f5e92d3dce3780e3411256ce305e95d02882b086545abf70f38d3`.
The source-bound native supervisor was built separately from Runner
`58739f972aabf7daaa22d2459ef8c0e983fc2a5c`, strict native Release Clippy passed,
6,377,984 bytes, SHA-256
`7222285668c9c4c6952e93fb8d09d13abbfc591ed30234965627de5716f993c5`.
The separately built `host-gpu` console image from Runner `ffa83d1b` is the
20,109,824-byte helper bound in the [MTP intake record](bonsai25-mtp-index-2026-12-04.md).

Fixed work: admit two exact synthetic controls, collect one native graphics
inventory, and only then run the exact ignored physical case under the same
original owner deadline. Estimate under two minutes; declared 180 seconds
including all setup/hash/copies, power, child Jobs and cleanup. Owner UTC start
Unix ms 1796443647748, deadline 1796443827748, end 1796443651617; observed
aggregate elapsed 3.868 seconds (closed). No benchmark or inference.

| Exact libtest case (prefix `graph::gdn_replay::tests::`) | Verdict |
| --- | --- |
| `indexed_gdn_replay_narrows_exact_ranges_and_rejects_aliases` | 1 pass |
| `tap_major_history_tracks_every_accepted_prefix` | 1 pass |
| `live_indexed_gdn_replay_preserves_independent_owners_and_accepted_prefixes` | 1 pass (native physical X2) |

Every case had exit 0, exactly one named result and one complete passing
summary; no failures, no ignored-count anomaly, no stderr. The physical
fixture uses the capability-selected fused Conv1D/SiLU/L2 and GDN scan,
compares both disjoint owners at zero through five accepted prefixes with the
isolated control, restores independently derived raw convolution history and
replays a divergent two-row branch, and asserts exact independent neighboring
state, captured matrix and output bits. The result qualifies this fixture only,
not its integration into a serving owner or full graph, model, speed or memory.

Overall AC online and 98% charge at both endpoints; aggregate Energy Saver
not observed. The native supervisor independently recorded all three case and
arm endpoints as AC online, 98%, battery saver false, Energy Saver off. The
inventory's separate before/after AC and charge observations were also online,
98%; its Energy Saver unknown. Matching endpoints do not demonstrate
uninterrupted power stability. All image digests were verified, each native
Job was observed empty with confirmed cleanup, and all test scratch directories
and temporary copied images were removed. Performance eligibility was false.

### Selected owner-local receipts

The explicit selection is retained byte-for-byte under the owner data evidence
directory `gdn-indexed-x2-2026-12-04`. The raw receipts contain local paths, so
they are not committed or uploaded. The build receipts bind the exact source
and executable; the three native case receipts bind exit, case, power and
cleanup. The inventory is required for the physical device identity.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `01-range.json` | 2046 | `68e6af172420dd80fa48430f10ebe561d034598228172f32014f72291a38e1e8` |
| `02-history.json` | 2022 | `c1999ddf868506625046f1f18f0965148cf1e5238793e664e983f47b7b74fe5c` |
| `03-indexed-live.json` | 2082 | `e0a4a6e92c6ffcbbe0d06c1ae85d2b626d8e384aa7247d6ec2c5f5816460e392` |
| `gpu-inventory.json` | 20220 | `ae13d99f96c7e80f13de2fd7c4e5d0859169f8798c16665909c8dbd79be654fc` |
| `bonsai-ci.build.json` | 1132 | `9fbad158d631284a554900eea744531aa2da52ef8b49b2fc03acb0f14470dd14` |
| `bonsai-adreno-vulkan-lib-tests.build.json` | 1496 | `4983519c467f621da34c425101fe3ed7509176d78bf15d81930fdc14bcd771b3` |

## Separate closed F16/short-verifier workload

Same exact released Prism source, native supervisor and GPU probe identities;
the dedicated integration-test image was built independently from a clean
worktree with `cargo +nightly-2026-11-09 test --locked --release --target
aarch64-pc-windows-msvc -p bonsai-adreno-vulkan --test batched_graph_parity
--no-run --message-format=json --jobs 4`. The single matching executable is
4,083,712 bytes, SHA-256
`8d5f5d68579092949f36fa7d305174d8ca74aa71d623e1723ac7f1e8c4edc4ec`.

Fixed work: one fresh native GPU inventory followed by two exact ignored
synthetic model cases, stopping at the first failure. Estimate up to three
minutes (three pipeline opens and short synthetic generation/verification;
driver startup unknown), declared 240 seconds aggregate. Owner UTC start
Unix ms 1796443774682, deadline 1796444014682, end 1796443788443; elapsed
13.760 seconds, clock closed. The native probe again identified the same
unique X2-90 adapter, device, driver, API and excluded layered alternatives.

| Exact `batched_graph_parity` case | Verdict |
| --- | --- |
| `live_direct_f16kv_attention_strategies_match_cpu_qwen35` | 1 pass: forced fused and decomposed F16 KV vs CPU F16, 1e-4 logits tolerance |
| `live_short_verifier_matches_every_serial_logit_row_and_complete_state` | 1 pass: widths 2–8, exact serial-logit/state and cancellation rollback |

Both use fixed, three-layer synthetic Qwen35 data (256 embedding/FFN width,
two GDN layers and one full-attention layer, context 32), not actual Bonsai
weights. The first compares rows at positions 0 and 3; the second compares
35 batched and 35 serial tokens. Both named cases exited 0 with exactly one
passing libtest result and summary, no failures/ignored tests and empty stderr.
Image verification, empty Jobs, confirmed teardown and scratch removal passed.
All temporary copied images were removed. AC online and 98% charge at aggregate
and inventory endpoints; aggregate/inventory Energy Saver unknown. Native
per-case and per-launch arm power endpoints all AC online, 98%, battery saver
false and Energy Saver off. Internal comparisons within the numerical fixtures
do not have independent power endpoints, so neither timing nor performance is
qualified. No assurance of inter-endpoint power stability. Actual-model F16
placement, serving-route access, complete-request verifier/quantized-KV traffic
and X1 qualification still require their owning gates.

Owner-local receipt selection `f16-verifier-x2-2026-12-04` is retained
byte-for-byte; the supervisor build receipt remains in the preceding selection.
The freshly observed GPU inventory has identical bytes to the preceding
inventory; its separate observation belongs to this workload. No local paths
are committed or uploaded.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `01-f16-attention.json` | 1992 | `ad140f2fe97cd03bbb755edafe3ca841407a74de19a7d35303f347a89d353980` |
| `02-short-verifier.json` | 2021 | `e53b3e7ad7cdd718f0355c9e9886921344f9f58b858f5b9f09b0aefafb7013dc` |
| `gpu-inventory.json` | 20220 | `ae13d99f96c7e80f13de2fd7c4e5d0859169f8798c16665909c8dbd79be654fc` |
| `batched-graph-parity-tests.build.json` | 1369 | `7fa460af87904ff0da658c78ccfef2b8156a2044d24366dc571a70a0d06dd0c7` |
