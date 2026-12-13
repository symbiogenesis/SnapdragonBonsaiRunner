# Native CPU bundle comparison

The retired `cpu-bundle-comparison.yml` owner-operated workflow built
one collector against fixed Prism **0.1.23** and registry **0.1.25** on
hosted Windows ARM64. The exact published Prism tooling revision supplies the
collector; the registry runtime has its own authenticated identity.

The fixed workload uses `SwiftSession` directly, CPU only, four workers, FP16 KV,
approved adapter 1.3, seed 42 and public messages. Request timing includes
preparation and generation; load/process timing remains separate. UI, broker,
speech and the application's K4/V4 default are outside scope. Two reversed short
pairs do not qualify individual optimizations, uncertainty, sustained behavior,
state/quality, promotion or a runtime pin.

Prism's separate `cpu_candidate_check` collector describes newer source profiles
with FP16/K4/V4 and explicit ordinary/8/16/32-token ingestion. Runner's native
current-source path prepares independently reviewed builds, captures a short
comparison on X1 or X2 and replays the retained evidence. Build and hardware qualification
remain in [PLAN.md](../../PLAN.md#cpu-kernels).

## Current-source preparation and capture

Use the following operation names with `bonsai-tools cpu-evaluation --request -`.
All paths in the requests are absolute.

1. Send `plan-source-comparison-build` with `sourceRoot` and `sourceRevision`
   for each exact clean Prism checkout. Both arms use the reviewed `--no-adapter`
   collector and matching collector files. The planner accepts the exact
   collector file sets at these Prism revisions:

   | Review revision | Collector identity |
   | --- | --- |
   | `e065309cde711e9037a23ec30e3f6fa8cb712357` | Adapter-free Bonsai 2.5 |
   | `3121b2dd437bc037cdd8dde10d8d67a00622efab` | Collector carried by Prism 0.1.43 |
   | `6bcdc5253e5dfbae6c6fab61c18f1710577d8f7b` | Final attention scratch observations, carried by Prism 0.1.51 |
   | `77ce1af2c615db49ca4a657ea325c805b83647cf` | Same observations with the `const-hex` digest encoder |

   Use one file set for both arms. The plan emits its review revision, the
   checkout's pinned toolchain, required build inputs and helper source hashes,
   phase commands and expected controls. Execute the phases on the owning native
   ARM64 build lane before the owner-device allowance. Independently review the source,
   command results and executable. Seal each arm's receipt with schema version
   1, kind `prism-cpu-source-comparison-checked-build`, the pinned Bonsai 2.5 PQ2
   `model_sha256`, `adapter_sha256: null` and a `build` object in the format
   below. Use the observed checks and their exit statuses and passed test names.
2. Send `prepare-source-comparison` with `runnerRoot`, `runnerRevision`,
   `deviceModel` (`Snapdragon X Elite` or `Snapdragon X2 Elite Extreme`),
   `profile`, `rustcPath`, `cargoPath`,
   `outputDirectory` (new), and `baseline` and `candidate` objects with
   `sourceRoot`, `executablePath`, `checkedBuildPath` and `checkedBuildSha256`.
   Resolve the actual native Cargo and rustc binaries with `rustup which
   --toolchain <plan.toolchain> cargo` and the equivalent `rustc` command. The output
   contains `preparation.json` and the fixed `messages.json`. The returned
   digest covers the preparation bytes. Retain the checked-build receipts and
   the prebuilt `bonsai-tools` and collector executables for independent review
   or capture. Prepare and review these inputs before the allowance starts.
3. Send `capture-source-comparison` with `preparationPath`, `preparationSha256`,
   `evidenceDirectory` (new), `modelPath`, `baselineExecutable`,
   `candidateExecutable`, `workloadPredeclared: true`, `estimatedSeconds` and
   `budgetReason`. Run the exact prepared `bonsai-tools` on native Windows ARM64
   on the same Snapdragon family selected in preparation, with all inputs
   already present. Record the fixed work and justification for the dedicated
   ten-minute allowance before launch.
   Capture verifies the installed model, owns the fresh collector processes
   in native Jobs and stops on failed or infeasible work. It seals `owner.json`
   and the required arm proof. Keep any actionable failure evidence and replay
   a complete packet with the independently verified preparation and owner digests.

The post-0.1.51 comparison candidate `1b9a33ee705e48e6ce80feec00459c9f8bf51bfa`
and baseline `2cc525e0e0f71f10c64d21574e7d9da50ae197d5` share the last collector
file set, Cargo manifest and lock, compiler pin and native-hash source. Review
and build both arms with the checks above. The pair compares the cumulative
runtime changes on the selected short CPU workload. Select explicit K4/V4 and
16-token prefill to exercise packed attention and tiled scheduling. The fitted
KV codec and the full desktop request path have independent qualification gates.

For the combined prefill and decode changes, use Prism baseline
`955fb097697a30047c66bc10a578469f1412bb67` and candidate
`0e15d0d37a5ccad56f92e2450df67dfbc51a230c`. Both carry the collector file set
reviewed at `77ce1af2`. Select adapter-free PQ2, K4/V4, four workers and
16-token prefill on each family. This pair measures the combined effect of
reusing initialized projection outputs, fusing the last two packed-cache
Hadamard stages and reducing two GDN rows together. Per-kernel attribution
requires separate evidence.

For the integrated token-inference headroom follow-up, review baseline
`c10c205a18e139ee63328aa7d57713a1eca9a023` and candidate
`74596baf1521d002be08508b4d55e339cf660b35`. The three collector files match each
other and the file set reviewed at `77ce1af2`; the root and helper manifests,
lockfile and compiler pin also match between these arms. Use adapter-free PQ2,
K4/V4, four workers and the same explicit 16-token tile on X1 and X2. This
compares the combined projection, packed attention, recurrent and sampling
changes, not any individual optimization. Run the exact checked-build phases
and retain the independent provenance under the procedure above before device
capture. Explicit PTQ1 and DaisyRose adapter requests require separate gates.

For the [integrated PQ2 decode and prefill candidate](../../docs/cpu-kernels.md#integrated-pq2-decode-and-prefill-candidate),
review `8d1b49f3e76206308787e513381c560b362a4c8f` against
`8062e9fbaa82906a6d62c740c1b24c20a3eb8cc5`. Both carry the three collector
files reviewed at `77ce1af2` and share the root and NEON manifests, lockfile,
compiler pin and native-hash sources. Apply the same checked-build procedure
and adapter-free PQ2, K4/V4, four-worker, 16-token prefill controls to both
arms on each family. Attribute wide top-k separately with a sampler that
actually requests more than 128 candidates.

For the [short verification and packed projection candidate](../../docs/cpu-kernels.md#short-verification-and-packed-projection-candidate),
compare `069ce010062af1550f5ace82a450087d41b18866` with
`d159cb70ac946e1d2ed79d33ac9126cb32f35907`. Both carry the three collector
files reviewed at `77ce1af2` and share the manifests, lockfile, compiler pin
and native-hash sources. Use the same checked builds and adapter-free PQ2,
K4/V4, four-worker, 16-token prefill controls on X1 and X2. Short verification
tiles, higher worker counts, adapters and explicit PTQ1 need separate coverage.

## Current-source offline admission

Pass a JSON request on stdin to `bonsai-tools cpu-evaluation --request -`:

```json
{
  "operation": "evaluate-source-comparison",
  "preparationPath": "C:\\packet\\preparation.json",
  "preparationSha256": "<independently reviewed lowercase SHA-256>",
  "ownerPath": "C:\\capture\\owner.json",
  "ownerSha256": "<independently reviewed lowercase SHA-256>"
}
```

The current-source protocol is implemented natively in Rust by
[source_comparison.rs](../bonsai/src/cpu_evaluation/source_comparison.rs)
and its [focused fixtures](../bonsai/src/cpu_evaluation/source_comparison/tests.rs).
All envelopes reject unknown fields, all nested evidence rejects duplicate JSON
fields, and every retained member has a confined relative path and SHA-256.
Reads are bounded before parsing. Digests bind bytes; they authenticate neither
a build producer nor that producer's successful-check declarations. Independently
verify the reviewed clean source/build provenance before supplying the packet
digest. This command performs no build, model execution, device capture or CI work.

The `prism-cpu-source-comparison-preparation` contains:

- `runner_revision`, the exact executing maintenance `evaluator_sha256`,
  `messages` (`path`, `sha256`), `model_sha256`, `adapter_sha256`, `output_tokens`
  fixed at 32, `schedule` fixed at baseline/candidate/candidate/baseline and `arms`.
- `device_model` selects `Snapdragon X Elite` or `Snapdragon X2 Elite Extreme`.
  It is mandatory in schema 2. Omission in schema 1 selects `Snapdragon X2 Elite Extreme`.
  Every native before/after processor observation must match the selected family,
  and the evaluator reports the family with the result.
- One shared `profile`: `kv_cache` (`f16` or `k4-v4`), `context_tokens` 8192,
  `cpu_prefill_tokens` 1/8/16/32 and `cpu_prefill_scratch_bytes`. Ordinary ingestion
  uses 1/0; explicit tiles require a nonzero reserve at most 256 MiB. Precision,
  context, tile and the full reserve match across both sources.
- Each named build arm supplies `source_revision`, `clean: true`, exact matching
  `compiler`, native pinned `toolchain`, `rustc_sha256`, `cargo_sha256`,
  `helper_source_sha256` keyed by both exact helper package names,
  `target: aarch64-pc-windows-msvc`, ordered `features`
  (`cli`, `experimental-neon`, `parallel-rows`), `executable_sha256`,
  `executable_bytes`, `inputs` and `checks`. `inputs` binds `Cargo.toml`,
  `Cargo.lock`, `rust-toolchain.toml`, both helper manifests (`tools/neon-dot`, `tools/native-hash`),
  `examples/cpu_candidate_check.rs` and the shared
  `examples/cpu_bundle_check/{collector,candidate_tests}.rs`. Collector bytes must
  match across sources; the source revisions must differ. Source digests are
  declarations covered by the independently reviewed build packet; copied source
  files are not required replay artifacts.
- Ordered checks are `source_analysis`, `neon_helper_analysis`,
  `hash_helper_analysis`, `portable_library`, `state_fixture`, `collector_analysis`,
  `collector_controls`, `collector_link`. Every check retains `command`,
  `exit_code: 0`, `passed` names and zero `failed`, `ignored`, `measured` counts.
  Commands must match the evaluator's exact phase templates, beginning with
  `cargo +<toolchain>`; execution-suppressing or extra flags reject admission.
  The templates require locked/offline Release execution, explicit package selection
  and strict all-target Clippy for runtime/helper analysis, strict collector-example
  Clippy, scalar library checking,
  the exact named graph state control, all three current-source collector tests
  and production collector linking. Test names use their sorted full Rust names.

The public messages are exactly the fixed count-to-ten fixture. Sources must
support the same production sampler/model stops, seed 42, disabled thinking,
four effective workers, no prompt reuse and no external executor. Schema 2
binds the pinned Bonsai 2.5 PQ2 model and `adapter_sha256: null`. Its schema-3 arm
receipts bind the same model and explicit null adapter identity, observed
adapter identity and scale. Historical schema 1 binds original Swift-Bonsai-2
PQ2 with the approved Orca adapter at 1.3 and uses schema-2 arm receipts.
All four outputs, exact UTF-8 digests, rendered prompt/output counts and terminal
reasons must match. The collector limits remain 128 prompt and 32 output tokens;
this evaluator supplies no long-prefill qualification.

The schema-1 `prism-cpu-source-comparison-owner` contains `preparation_sha256`,
`workload_predeclared: true`, `completed: true`, `budget_seconds: 600`, nonblank
`fixed_work` and `budget_reason`, conservative `estimated_seconds` (301..600),
`clock_frequency`, `started_tick`, `deadline_tick`,
`original_deadline_unix_milliseconds`, `retention_completed_tick`, aggregate
`power_before`/`power_after` and four ordered `arms`. This fixed ten-minute
workload is a protocol bound, not authorization to start a trial; all owner
budget and power requirements still apply.

Each arm retains `id` (`arm-1` through `arm-4`), `role`, `started_tick`,
`execution_deadline_tick` (at most sixty seconds after start),
`collector_deadline_unix_milliseconds` derived from the original aggregate clock,
`cleanup_completed_tick`, `power_before`/`power_after`, `owned_job_empty: true`,
`cleanup_succeeded: true`, `minimum_admission_bytes` (15.5 GiB plus full scratch),
`maximum_job_memory_bytes` (11.5 GiB plus full scratch), and unique SHA-bound
`receipt`, `started_receipt`, `supervision` references. Retain these twelve raw
proof files for independent replay. Confirm cleanup before the next arm; admit
neither missing power/CPU conditions nor failed/partial collector records.
For a schema-2 preparation the supervisor proof also records `OwnedJobEmpty`
and `CleanupSucceeded` as true.

The result retains losing/no-go timing outcomes as admitted comparisons. Both
reversed load-inclusive process-wall ratios must be at most 0.90, and owned-arm
ratios at most 1.10, to report an observed short-request benefit. A matched
length-capped output retains its bounded timing ratios and sets
`complete_answer_observed` to `false`. Schema 2 reports an observed benefit
only for matching complete answers. Equal power endpoints do not prove
uninterrupted stability. State/logits/adapters, uncertainty, quality, comfort,
sustained behavior, producer authentication and promotion remain independent gates;
no runtime pin or default changes follow from this evaluator.

Command requests and retained JSON records reject duplicate fields. Preparation,
build, owner, arm and proof-reference records use named JSON object fields.

Focused hosted command: `cargo test --locked --offline --release -p bonsai-tools
--lib source_comparison_`. It exercises file-bound replay, losing outcomes,
legacy/profile rejection, reviewed family binding, helper/positive-control binding,
power/resource/deadline/cleanup failures, path escape, duplicate JSON, positional
records and changed raw proof bytes.

## Historical registry bundle replay

Use the exact producing revision to inspect the retired registry preparation and
owner capture. Its [archived workflow](https://github.com/symbiogenesis/SnapdragonBonsaiRunner/blob/6361f6d4fe16b9d948fc55c2b46127631203956d/.github/workflows/cpu-bundle-comparison.yml)
records the command and workload. Current `bonsai-tools` rejects those producer
operations and retains [`bundle-evaluate`](../bonsai/src/cpu_evaluation/bundle.rs)
and its offline fixtures. The current-source comparison uses the protocol above.

Historical schema-2 packets retain their original `preparation.json`,
`messages.json` and `evaluator.ps1`, including their original evaluator hash and
PowerShell language identity. Those bytes and owner receipts stay unchanged;
their original script remains the exact historical replay implementation.

Native-evaluator schema-2 packets retain those three files plus `native-evaluator.exe`.
The explicit `native_evaluator` object fixes `format: bonsai-tools-cpu-bundle-v1`,
`language: Rust`, the exact relative `path`, `bytes`, lowercase `sha256` and
`source_revision`. Its revision must match both orchestrator source declarations.
The recorded four-member inventory, retained bytes and executing native helper
must all agree; missing/changed helpers, unsupported formats and mixed historical/
current inventories reject. The helper is a required independent replay input.
The retained PowerShell script is now a forwarding entry point and always selects
that packet's native evaluator for a new packet, independent of ambient helpers.
Its PowerShell language/hash fields identify the entry point; the native object
identifies the policy implementation. Existing owner preparation digests cannot
be reassigned to a new packet form.

Replay can call the exact retained native executable directly with
`cpu-evaluation --json '{"operation":"bundle-evaluate","preparationPath":"...","ownerPath":"..."}'`,
or invoke the retained entry point:
`pwsh -NoLogo -NoProfile -File evaluator.ps1 -Operation evaluate
-Preparation ABSOLUTE_PREPARATION_JSON -Owner ABSOLUTE_OWNER_JSON`.
The archived preparation's bounded Rust tar reader compares extracted Cargo files
with approved archive bytes without extracting archive paths. Admission validates the complete
ABBA set, source/artifact identities, outputs, original deadline, host/power,
resources and cleanup. Hosted preparation and device acceptance remain separate.
The native scorer hashes the exact bounded preparation, messages and arm JSON
bytes before parsing, including any original UTF-8 BOM or trailing whitespace.
The `schema2_json_and_confined_members_reject_ambiguous_or_redirected_inputs`
fixture covers changed bytes and valid BOM-bearing inputs under their own digests.

A focused local check is
`cargo test --locked -p bonsai-tools --lib cpu_evaluation::bundle::tests::archive -- --exact`.
The full inventory belongs to the owning workflow. No fixture loads models or
opens a device.

Historical owner receipts retain the original ten-minute deadline, aggregate and
per-arm power, and verified Job cleanup between arms. The archived job checked its
deadline and final power after upload. A local replay verifies the retained packet
within its documented scope.
