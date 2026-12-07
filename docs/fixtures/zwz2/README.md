# ZwZ2 image cases

These synthetic queue displays, bar charts, and node diagrams exercise comparisons across regions of one image. Freeze the six inputs and the answer key before collecting responses. Use only the three discovery cases to identify repeatable plain-PQ2 misses. Reserve all three held-out cases for the matched comparison.

| Split | Screenshot | Chart | Diagram |
| --- | --- | --- | --- |
| Discovery | `queue-cards` | `weekly-bars` | `sensor-map` |
| Held out | `alert-trays` | `route-lengths` | `transfer-map` |

[cases.json](cases.json) supplies the exact UTF-8 prompt, expected JSON string fields, per-case grounding rubric, and supporting object regions. Each bounding box gives left, top, width and height in normalized pixels, measured from the upper-left corner. The palette uses 8-bit RGB. The oracle checks each colored object's silhouette, color and position and rejects extra objects in the audited colors. The object counts, relative positions and chart lengths determine the requested facts. Grounding remains a separate reviewer judgment.

The [source PNGs](source/) are original 2,560 × 1,280 fixtures. The [normalized PNGs](normalized/) are the exact 1,280 × 640 model frames produced by Runner's Windows Imaging Component decoder, Fant scaler and PNG encoder. Their [SHA-256 inventory](normalized/sha256.json) binds the images used by capture and independent review. Prompt identities use the UTF-8 prompt string without a trailing newline. Both prompt and image identities participate in case lookup.

Replay the conversion on Windows with `cargo test --locked -p bonsai-chat --bin bonsai-chat zwz2_normalized_pngs_replay_through_wic`. To generate a new reviewed set, set `BONSAI_ZWZ2_EXPORT_DIR` to a new absolute directory, then run `cargo test --locked -p bonsai-chat --bin bonsai-chat attachment_import::worker::zwz2::export_zwz2_normalized_pngs -- --exact --ignored`. The exporter writes the six full-size frames separately from thumbnails.

Score the response as one JSON object with exactly the requested string fields, including a nonempty `grounding` sentence. Compare each fact string to the frozen value. A malformed response, duplicate key, extra field or missing explanation cannot establish a visual miss. The two discovery observations must disagree with the same frozen fact before that fact can motivate donor evaluation.

For the full screening workflow—including `single-image-tiled` discovery (`schemaVersion: 3` via `plan-discovery` / `discover`), provisioning and selecting the Apache-2.0 ZwZ2 Q8_0 projector (`config/zwz2-mmproj.lock.json`, `--vision-projector bonsai|zwz2`), and verifying `replay-tokenizer`, `compare-projector`, `compare-composition`, and `readiness` (`defaultMayFlip: true` before changing `defaultEnabled: false`)—see the [ZwZ2 vision donor screen](../../daisyrose-composition.md#zwz2-vision-donor-screen).
