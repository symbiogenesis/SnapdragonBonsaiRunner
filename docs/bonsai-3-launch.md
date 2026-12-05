# Bonsai 3 first native text run

Use this sequence for native Windows ARM64 on Snapdragon X Elite (X1) and
Snapdragon X2 Elite Extreme (X2). The [launch qualification contract](model-selection.md#bonsai-3-launch-qualification)
owns acceptance. [PLAN.md](../PLAN.md#future-qwen-moe-migration) owns pending work.

## Prepare before the release

Identify the Runner and Prism source commits separately. The installed
[Prism pin](../config/prism-inference.lock.json) identifies the packaged runtime.
Bind each model-free result to the actual test source and ARM64 test binary.
Use these existing cases to check the three paths needed first. The backlog's
remaining focused cases retain their own verdicts.

| Checkout and test target | Exact case |
| --- | --- |
| Prism integration target `tokenizer` | `qwen4_reference::qwen4_reference_chat_encodes_published_ids_with_literal_user_delimiter` |
| Prism integration target `graph` | `qwen4_reference::qwen4_reduced_decoder_prefills_decodes_and_restores_a_short_causal_prefix` |
| Prism integration target `graph` | `qwen4_reference::qwen4_reference_ngram_lookup_respects_history_offsets_and_eos` |
| Runner `bonsai-tools` library | `gguf::split::tests::inspect_index_reports_verified_text_metadata_compactly` |
| Runner `bonsai-tools` library | `gguf::split::tests::inspect_split_reconciles_inventory_and_accepts_metadata_only_first_shard` |
| Runner `bonsai-tools` library | `gguf::split::tests::inspect_split_requires_exact_identity_before_parsing` |

Prepare native test executables from reviewed source in the owning environment
and use `--exact CASE` under the existing process supervisor. Require one
passing case for each selection. A zero-match exit leaves the case pending.
Follow [focused checks](validation.md#focused-local-checks) and
[CI ownership](../AGENTS.md#ci-ownership-and-completion). Owner qualification
uses prebuilt, source-bound executables and includes no compiler invocation.

## Choose and inspect one candidate

1. Record the publisher's immutable revision, reviewed license and authenticated
   artifact inventory. Select one text representation. Pin each file's filename,
   byte length and SHA-256, including separate tokenizer, vocabulary, template
   or required embedding files. Verify downloaded bytes against the reviewed
   pins. Keep the candidate files and profile separate from Bonsai 2.5.
2. Identify the container and packed types from the release information. For
   GGUF, use the source-bound native inspector with the pins for the selected
   representation. Use `inspect-index` for a standalone file or `inspect-split`
   with every shard in published order. Select the supported dialect from the
   publisher's format. A different container needs its own reviewed reader.
   [GGUF command contract](../tools/bonsai/README.md#command-boundary)
3. Map the verified inventory to the candidate graph. Check the attention and
   recurrent layer schedule, sparse indexer, expert counts and layouts, gated
   residuals, and any n-gram table or other input-embedding weights. Identify
   draft/MTP, vision and adapters separately. Retain the result of each check,
   including absent required components and unsupported types.

For a split GGUF, prepare `$shards` as an array of objects in published order,
each containing its absolute `modelPath`, reviewed `expectedBytes` as a JSON
number and lowercase `expectedSha256`. Use a new absolute external `$request`
path, the reviewed prebuilt `$tools` executable and `$dialect` from the format
review. Set `$inspectionSeconds` within the remaining allowance, including time
for cleanup and evidence. This operation hashes every shard even when the
result only needs metadata and tensor indexes.

```powershell
@{
    operation = 'inspect-split'
    shards = $shards
    dialect = $dialect
    timeoutSeconds = $inspectionSeconds
} | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $request -Encoding utf8NoBOM
& $tools gguf --request $request
if ($LASTEXITCODE -ne 0) { throw 'Candidate GGUF inspection failed.' }
```

For `inspect-index`, replace `shards` with the single file's `modelPath`,
`expectedBytes` and `expectedSha256` at the request root. Use the verified
`Shards`, `Tensors` and primary-file `Metadata` to review the graph. Compare
reported tokenizer metadata with the separately reviewed tokenizer sources.
Keep the output only as needed for graph review or an independent replay.
Include acquisition, hashing, temporary files and any verified consolidation
output in disk and time estimates before scheduling an owner workload.

## Admit a short CPU text run

| Finding | Required next result |
| --- | --- |
| Identity or required component is unresolved | Resolve the publisher's inventory and independently verify the exact local bytes. |
| The graph or a packed type is unsupported | Add the missing Prism support and compare it with an independent source-bound oracle. See the [launch qualification contract](model-selection.md#bonsai-3-launch-qualification) for the bounded attention path. |
| The runtime loads one file and the candidate is split | Establish verified native shard loading or verified consolidation before loading the candidate. |
| Tokenizer or template behavior is unresolved | Compare exact candidate prompt IDs, including literal delimiter-like text and assistant boundaries, against its independent reference. |
| Resource admission or cleanup cannot fit the original allowance | Record the blocked or pending result and preserve the Bonsai 2.5 selection. |

Freeze the exact candidate files, reference and runtime commits, binary digests,
messages, prompt IDs, context, CPU worker policy, comparison tolerances and
one forced continuation token before loading. Disable speculation and optional
projectors and adapters. Capture one prefill, one forced decode, and the same
decode after restoring the prefill checkpoint. Compare the logits and logical
state to the independent reference and require deterministic replay on the
candidate. Record parity and replay separately. Qwen's published base fixture
and the reduced graph cases provide source controls. The actual Bonsai 3
reference and production loader supply release-specific evidence.

## Qualify application behavior and recovery

After CPU parity, prepare a source-bound acceptance case for the exact opt-in
candidate profile using the existing broker and process ownership pattern.
The current [actual-model driver](validation.md#actual-model-application-acceptance)
selects locked Bonsai 2.5 cases. A Bonsai 3 case needs its own named admission,
expected model and runtime identities, and fixed workload.

On each hardware family, predeclare one aggregate estimate and allowance for
all selected work. Record AC, saver and charge at aggregate and per-arm
endpoints. Verify authenticated readiness, one bounded streamed text request,
Stop, Retry and orderly shutdown. Require an acknowledged private stop, empty
Jobs and listener refusal before selecting the explicit locked Bonsai 2.5
rollback arm. Verify its readiness and one bounded request. Select the arms
only when all required setup, reads, loads, cleanup and evidence fit the
original clock. Apply the [owner-device rules](../AGENTS.md#owner-device-execution-budgets)
and keep useful-answer latency and quality under their own
[promotion criteria](validation.md#promotion-criteria).
