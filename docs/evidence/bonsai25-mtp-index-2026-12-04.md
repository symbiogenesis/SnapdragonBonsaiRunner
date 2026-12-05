# Reserved Bonsai 2.5 MTP intake — 2026-12-04

The B25-2 pair admission is **rejected**, not qualified. The publisher artifact
is now available locally. A separate single-file index diagnosis identifies a
specific source correction; it is not a retry or passing pair receipt.

## Binding and provisioning

- Publisher: `prism-ml/Ternary-Bonsai-2.5-27B-GGUF`, immutable revision
  `28a7093cc25bc151cc2b284c5570f12ce343fdcf`.
- Standard PQ2: 7,253,354,848 bytes, SHA-256
  `103a11c94324029d8bae3f8152f30bba414730064cfb77438f8589db72e1aa85`.
- Reserved PQ2 MTP: 7,492,338,944 bytes, SHA-256
  `ededc9fc0a8a6a8dd30914d107b2d2ce7674d789f1d05a1a481f240609aa6c23`.
- The standalone immutable `artifact receive` provisioning operation used the
  local console v0.3.37 (protocol 5), executable SHA-256
  `364d4f119098cb741223f6ac0b6f5a027bc817686e0036b559b6ce6e0b78d201`.
  The exact build source of that local binary was not independently retained;
  only the separate inspector below is source-bound. Two pre-transfer invocation
  errors (GUI entry point, then fractional JSON timeout) launched no download.
  The one actual receive used a 15-minute provisioning ceiling with a reduced
  810-second native allowance, returned exit 0 and `Status: verified`, and
  published the exact locked length with no partial left. The observed creation
  and final-write times span 173.5 seconds; exact end-to-end elapsed was not
  captured. AC was online and charge 98% both before the receive and in the
  immediate post-exit observation; Energy Saver and inter-endpoint stability
  are unknown. No model was loaded and no performance claim follows.

## Closed pair trial

Owner host: Snapdragon X2 Elite Extreme X2E94100, Windows ARM64. Source-bound
console tool built independently before the trial from clean Runner
`ffa83d1bfa8287b827dbe817b0f7af1a37207fd7`:
`cargo build --locked --release --target aarch64-pc-windows-msvc -p bonsai-tools --bin bonsai-tools --jobs 4`.
The 20,109,824-byte executable has SHA-256
`f65e3a697f0175c4f723a56123b1bdc5bea9583c6ded3801ac9416aa1fd0d589` and
compiled Prism pin `2028bc15a37e559b1f67fc8f2a4a891906cb66c0`.

Fixed work: one `gguf inspect-bonsai25-mtp` on the two locked files, including
both complete digests, index/metadata comparison, draft geometry and shared
embedding/head comparison if admitted. Estimate 2–4 minutes, declared entire
workload 300 seconds (native remaining allowance 269 seconds after setup).
Start/end 2026-12-05T04:00:06.282Z / 04:00:24.891Z (local December 4),
elapsed 18.6066 seconds. AC online, 98% charge at both endpoints, Energy Saver
unknown, no inference and no timing comparison. Exit 1, zero stdout receipt
bytes; diagnostic: `Unsupported Bonsai 2.5 MTP tensor layout for blk.64.attn_k.weight.`
Reaching `draft_layout` in the reviewed source implies both digest-bound
indexes, locked headers, shared metadata/transforms and the 851 trunk layouts
passed their preceding checks. The embedding/head payload comparison was not
reached. Temporary helper removed; no model modification. The clock is closed.

## Separate failure diagnosis: the reserved index

One `gguf inspect-index` on the reserved file, exact locked length/digest,
explicit `Prism-73bfe6cc485554822f80c473a3c0c4f25e80f41b` dialect, same
source-bound helper. Estimate under 20 seconds, declared 60-second aggregate
allowance including setup/cleanup, native limit at most 45 seconds. No pair
comparison or inference. Start/end 04:02:00.194Z / 04:02:10.022Z,
elapsed 9.8274 seconds, exit 0. AC online, charge 98% before/after;
Energy Saver unknown, no claim of sustained conditions. Temporary helper and
empty stderr removed. The exact 95,886-byte index receipt is retained locally
in the owner data evidence directory `mtp-index-2026-12-04/index-receipt.json`
(SHA-256 `ac67744b0c987798a1d88ae6c4f139c9d0001133ce6e7a7f0ed8afb4ad9538b6`).
It contains a local model path and is not copied into Git or uploaded. The
receipt supplies the tensor offsets and provenance for B25-2 source review.

The 15 `blk.64` tensor records (suffixes, GGUF dimensions, type ID, byte extent):

| Suffix | Dimensions | Type | Bytes |
| --- | --- | --- | ---: |
| `attn_k.weight` | 5120 × 1024 | 2 | 2,949,120 |
| `attn_k_norm.weight` | 256 | 0 | 1,024 |
| `attn_norm.weight` | 5120 | 0 | 20,480 |
| `attn_output.weight` | 6144 × 5120 | 2 | 17,694,720 |
| `attn_q.weight` | 5120 × 12288 | 2 | 35,389,440 |
| `attn_q_norm.weight` | 256 | 0 | 1,024 |
| `attn_v.weight` | 5120 × 1024 | 2 | 2,949,120 |
| `ffn_down.weight` | 17408 × 5120 | 2 | 50,135,040 |
| `ffn_gate.weight` | 5120 × 17408 | 2 | 50,135,040 |
| `ffn_up.weight` | 5120 × 17408 | 2 | 50,135,040 |
| `nextn.eh_proj.weight` | 10240 × 5120 | 2 | 29,491,200 |
| `nextn.enorm.weight` | 5120 | 0 | 20,480 |
| `nextn.hnorm.weight` | 5120 | 0 | 20,480 |
| `nextn.shared_head_norm.weight` | 5120 | 0 | 20,480 |
| `post_attention_norm.weight` | 5120 | 0 | 20,480 |

The dimensions match the reviewed shape; the eight draft matrices are type 2
(`Q4_0`) and the seven norm vectors type 0 (`F32`). The prior approved type
set omitted this matrix representation. This supports an exact artifact-bound
admission correction, not an open-ended type extension. Loading/execution of
the draft block, actual pair admission after a separately authorized future
workload, target parity, scheduling and physical qualification remain pending.
