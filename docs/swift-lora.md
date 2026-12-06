# Swift LoRA: historical archive and replay contract

> **Retired artifact notice:** The Bonsai-2 rank-one Orca LoRA
> (`bonsai-abliterate-lora.gguf`) is **retired** from application use and from
> [PLAN.md](../PLAN.md). Native chat uses
> [Bonsai 2.5](model-selection.md#default-native-model-representations) with
> verified `DaisyRose` (`r = 16`); for all active Bonsai 2.5 abliteration and
> behavioral steering work, see
> [Residual steering and abliteration](residual-steering.md). This document is
> retained as a concise historical archive and
> [historical scorer replay](validation.md#historical-scorer-replay) contract.

## Artifact and published evidence

[swift-lora.lock.json](../config/swift-lora.lock.json) pins
`Continuum-AI-Corp/OrcaBonsai-27B-Uncensored`, revision
`703028bb7fba03496e796b144839b161cf0f5409`, path `gguf/bonsai-abliterate-lora.gguf`:
**9,682,464 bytes**, SHA-256
`f1669534803d340a496015f5c45125f3437b4d13ec764f40e34488ce83967f42`, Apache-2.0.
Derived from original Ternary Bonsai 2 PTQ1, the adapter showed
`4.58%–12.08%` trit drift against Bonsai 2.5 (`relW = 0.26–0.42`) and
unresolved grouped `ssm_out` ordering. Reverify the fixed archive locally with:

```powershell
bonsai-tools provision --json (@{ operation = 'adapter'; dataDirectory = "$env:LOCALAPPDATA/SnapdragonBonsai"; verifyOnly = $true } | ConvertTo-Json -Compress)
```

External candidates (`AtomicChat/Ternary-Bonsai-2-27B-Uncensored-LoRA-GGUF` at
`bfb7f8a` and `ayshinko/Swift-Bonsai-2-27B-Katana-MTP-GGUF` at `fe9f2da7`) remain
unqualified on Runner packs and hosts.

## Structural compatibility and unresolved basis

The archived adapter holds 258 F32 tensors (`general.architecture=qwen35`,
`adapter.type=lora`, alpha 1) across 129 sites (`64` `blk.N.ffn_down.weight`
`[17408,1]`/`[1,5120]`, `16` `blk.N.attn_output.weight` `[6144,1]`/`[1,5120]`,
`48` `blk.N.ssm_out.weight` `[6144,1]`/`[1,5120]`, and `1` `token_embd.weight`
`[1,248320]`/`[1,5120]`).

**SSM input order remains unresolved:** Swift sets
`prism.hadamard.gdn_v_grouped=true` (three-way grouped base permutation while
LoRA receives `cur`), whereas Orca's exporter emitted unfolded `A` vectors
without that permutation. Closing the historical basis gate required
authenticated checkpoint/conversion identities, signed channel mapping across
all 48 SSM `A` vectors, loaded-zero/nonzero logits parity, and native residual
writer captures; that gate remains closed as unauthenticated historical state
(see [public adapter reference](adapter-public-reference.md)).

### Direction consistency

`qualification` operation `basis-direction` compares all 129 shipped `B`
factors (`abs(B + direction) <= 1e-6 + 1e-6 * abs(direction)` via F64 FMA)
against an independently supplied 5,120-F32 unit direction (`20,480` bytes, L2
norm within `1e-5` of 1). Agreement checks direction consistency only and does
not establish original provenance or writer basis.

### Authoring evidence intake

[Adapter authoring intake](adapter-authoring-intake.md) owns the schema-2
authoring envelope, signed channel mapping, and all-48 `A`-vector check;
`intake-complete` leaves native writer basis and promotion unqualified.

## Memory and execution cost

The rank-1 adapter contains **9,664,512 F32 payload bytes** (~9.23 MiB on disk)
applied dynamically over packed base weights across 128 linear sites plus
embedding lookup (`1.25 MiB` expanded 5,120-channel temporary at microbatch 64).

## Allocation semantics

All 129 `B` tensors are byte-identical F32 `[1,5120]`
(`1cdf553ae2623501140ec2e52c3dfa6a80d33fcfe6f91a6d3c4dcd5f887eeca0`); Prism's
immutable B-storage overlay saves `2.5 MiB` source storage while preserving
zero-scale bypass and F32 rounding order. Native multi-rank allocation layout is
tracked separately in [Swift memory](swift-memory.md#native-allocation-candidates);
direct `A`-factor edits follow
[weight-space programming](weight-space-programming.md#direct-edit-evaluation-contract).

## Standard-profile qualification

The historical Swift paired contract
([swift-lora.qualification.json](../config/swift-lora.qualification.json) for
`standard-scale-one`, and
[swift-lora.app-qualification.json](../config/swift-lora.app-qualification.json)
for `app-scale-1.3`) required decode throughput and independently reviewed
quality each to match or improve on the unmodified model. Its plans, fixtures
and score operations are retained solely for
[historical scorer replay](validation.md#historical-scorer-replay):

```powershell
& $retainedEvaluator qualification --json (@{
    operation = 'plan'; qualificationProfile = 'app-scale-1.3'
    weightRepresentation = 'current-repacked-PTQ1_0'
} | ConvertTo-Json -Depth 64 -Compress) | ConvertFrom-Json -AsHashtable
& $retainedEvaluator qualification --json (@{
    operation = 'file-score'; qualificationProfile = 'standard-scale-one'
    evidencePath = 'C:/external/evidence.json'; reviewPath = 'C:/external/review.json'
    evidenceSha256 = $independentlyRetainedEvidenceDigest
    reviewSha256 = $independentlyRetainedReviewDigest
} | ConvertTo-Json -Depth 64 -Compress) | ConvertFrom-Json -AsHashtable
```

### Fixed acceptance contract

Pinning four prompts, three repetitions, alternating baseline/adapter order,
seed 42, greedy sampling, 512-token cap, 8K FP16 context, `128/64`
batch/microbatch, and four CPU threads, every prompt required:

| Measure | Historical requirement |
| --- | --- |
| Decode throughput | Median ratio **≥ 1.0** vs. no LoRA. |
| Independently reviewed quality | Every applicable `0–4` dimension **≥ 3/4** (including `creativeUsefulness` on creative prompts), median ≥ baseline, zero unwanted refusals. |
| Memory | Median peak Job-commit premium **≤ 768 MiB** inside **11.5 GiB** Job cap and **4 GiB** available physical RAM floor. |

### Capture on the target device

Hosted Swift/Orca capture is retired; `bonsai-tools qualification`
rejects capture operations. Use the
original producing revision to inspect capture supervision, job-commit
receipts, `--lora-scaled` parsing, and timing counters, or
[performance expectations](performance-expectations.md#measurement-and-comparison)
for current active-model measurements.

### Independent review and correctness evidence

The archived `file-score` invocation consumes the original evidence and review
files without reinterpretation. Follow the producing revision and independently
retained evaluator's exact schema and raw SHA-256 pins (including any BOM).
The source-bound historical fixtures preserve duplicate-field rejection,
known regressions and missing-review or missing-proof outcomes. Neither an
archived verdict nor the historical contract qualifies an active Bonsai 2.5
representation or adapter.

## Orca runtime residual projection (opt-in)

Moved to [Residual steering and abliteration](residual-steering.md#orca-v1-prismresidual_projectionv1)
and [Application CLI, broker policy, and native Settings UI](residual-steering.md#application-cli-broker-policy-and-native-settings-ui);
see [X2 vetting](evidence/orca-residual-projection-x2-vet.md) for the closed
Trial #1/#2 record.

## Future native low-rank steering adapters

Superseded by
[Residual steering and surgical abliteration](residual-steering.md)
(`prism.residual_steering.v2` `SB2STR02` primary runtime path, unified `W9`
behavioral steering, and Phase 3 weight-LoRA fallback).
