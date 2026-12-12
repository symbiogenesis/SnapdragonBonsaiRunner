# Weight-space programming: Bonsai applicability

Chat can [activate verified local weight edits](chat-packages.md#local-weight-edits).
Their quality and resource benefits still need qualification.
Behavioral corrections start with complete-answer diagnosis and
ordinary prompt/template/sampler controls. Adapter compression instead starts
with an explicit fidelity and storage objective. Neither a beneficial Bonsai
behavioral correction nor a matching reasoning-loop defect is established.
[PLAN.md](../PLAN.md) owns outstanding work; [inference defaults](inference-defaults.md)
define the selected model, adapter, Thinking and completion limits.

## Research boundary

[Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/)
studies targeted small-model edits for concentrated failures.
[The linear-program follow-up](https://nathan.rs/posts/weight-space-lp/)
also finds a constant residual steering baseline useful, with a narrow strength
window. [Beaker's experiments](https://www.withbeaker.ai/blog/weight-space-programming)
show why ordinary token/output controls belong in the comparison and why shorter
answers alone cannot count as improved reasoning. These reports concern other
models and settings; directions, layers and strengths cannot transfer to Bonsai.
While `OpenAI 380` ([T16](research-register.md#t16-recurrent-state-capacity-dimension-reduction-paging-and-lp-and-packing-limits),
[open math conjectures](open-math-conjectures.md#offline-pure-rust-weight-space-optimization-and-npu-arena-packing))
proves linear and convex-quadratic programming are strongly polynomial in exact
arithmetic, practical pure-Rust offline fitting (`weight-patch` PDHG and `DR-W1`
closed-form Tikhonov ridge) remains faster and simpler on dense `17,408`-wide
floating-point matrices.

Bonsai defaults to Thinking off, a 4,096-token completion cap and memory-selected
context. It does not reproduce the cited long-reasoning workloads. A changed
answer or repeated token alone does not diagnose a correctable defect.

## Practical investigation order

For a behavioral correction, use existing complete reasoning/answer captures
and independent objective/rubric assessment under the
[mechanical and agent-decidable gates](validation.md#mechanical-and-agent-decidable-gates),
with exact model/runtime/template, sampler, adapter, effective Thinking and
termination identities. Diagnose a reproducible concentrated failure before
capturing activations or fitting a correction. Keep tuning data separate from
held-out evaluation and freeze candidates before scoring. Compression/refitting
instead follows the direct-edit contract below; it need not invent a reasoning
defect to justify a fidelity and resource objective.

If justified, a disabled-by-default constant correction `x_next = x + beta*d`
is a simple baseline at a named residual site. A width-5,120 F32 direction costs
20,480 bytes (20 KiB) per site before metadata. Its small payload does not prove
negligible latency or process-memory overhead. Activation capture must name
sites/tokens and bound scratch; capturing two full residual/FFN layers over
4,096 tokens already costs 704 MiB before overhead.

Sparse fitting and activation-dependent factors are later options only when
they outperform simpler controls. Fitting, numerical reproduction and inference
must use native Rust; Python is prohibited for offline experiments as well as
the application under the [language policy](../AGENTS.md#tooling-languages).
No hosted fitting service belongs in the app.

## A shared patch without rewriting the packed models

For one output direction, `delta_W = -d * c^T` applies as
`y = W*x - d*(c^T*x)`. F32 A contains `c`, B contains `-d`, alpha and patch scale
are one, independently of the standard Orca scale 1.3. Swift FFN-down has GGUF
shape `[17408,5120]`; one factor pair costs `4*(17408+5120) = 90,112` bytes (88 KiB).

The same factors may target original PQ2 and the exact [current-weight PTQ1 repack](swift-memory.md#current-weight-ptq1-option),
whose reconstructed weights match. Activation arithmetic, state, resources and
behavior still qualify independently. Folded Hadamard base columns cannot be
edited as if they were unfolded neurons: corrections need their own original
activation basis. FFN-only sites avoid the separate grouped-SSM authoring ambiguity.

## Editing the existing adapter weights

The approved Abliteration GGUF contains F32 factors, not ternary factors. It can
be edited directly without expanding or rewriting the 27B packed model. For an
existing correction `s * B * (A^T h)`, changing `A` to `A + v` folds a correction
along the same `B` direction into that adapter at its existing rank. An unrelated
output direction generally needs another rank. The LP described above can
therefore edit an existing A factor when its direction matches B; an additional
LoRA is not required for that case. Use `lora-diff-audit` (`fold-patch`,
`realign-factors`, and W4 `refit-a`) alongside the reusable scripts in
[`scripts/weight-editing/`](../scripts/weight-editing/WeightEditing.Common.psm1)
and the [weight-editing playbook](weight-editing-playbook.md) to run these
pure-Rust edits safely; direct `A`-factor refitting/export remains governed by
the W4 acceptance gates in [PLAN.md](../PLAN.md#direct-lora-weight-editing).

Swift's published correction is already merged into the selected ternary model.
Its [pinned artifact repository](https://huggingface.co/ukisai/Swift-Bonsai-2-GGUF/tree/a3bdac086bbb6b04d87d0108d18943b5f63868f7)
does not supply separate original Swift factors. Do not call an edit to the
available Abliteration adapter an edit to that unavailable Swift checkpoint.
Original floating-point factors could be edited before merging and requantizing,
but that is a different artifact pipeline. Keep the current packed base fixed.

The approved adapter is already rank one, so rank truncation cannot reduce it
while retaining a nonzero correction. Editing dense values alone normally
changes neither storage nor executed operations. An executable sparse factor
representation is needed to turn zeroed weights into a storage/work reduction.

`bonsai-tools adapter-edit` inspects or creates a candidate from the exact
approved adapter. By default (`algorithm: "linear-a-magnitude-prune-stable-index-v1"`),
it retains the largest absolute A coefficients independently at each of the 128
linear sites, with deterministic index ordering for ties. Optional
`layerMin`/`layerMax` (`0..64`), `familyScales` (`"ffn_down"`, `"attn_output"`,
`"ssm_out"`) and per-layer `layerGains` (`0..64`) enable pure-Rust in-band or
family-masked sweeps (`algorithm: "linear-a-band-magnitude-edit-v1"`, admitting
`keepNumerator == keepDenominator` when a filter/gain modifies weights) for
auditing forensic abliteration findings
([`Qwen-3.8-27b-abliterlitics`](research-register.md#qwen38-27b-adapters-surgical-abliteration-weight-editing-and-low-bit-recovery),
`Heretic`, iterative LoRA self-distillation) that broad uniform-layer refusal
subtraction can harm Qwen3.8-27B coding and reasoning self-correction loops.
This minimizes coefficient L2 error for the chosen number of retained entries;
it does not minimize answer loss. All B factors, the embedding A factor, alpha,
metadata, target inventory and surviving coefficient bits remain unchanged.
The candidate is a separate GGUF; its original dense disk layout and byte count
are unchanged. The approved file and application defaults remain untouched.

The historical Orca experimental Prism loader stored profitable zero-pruned A factors
as F32 values plus U16 indices, releasing their dense copies. At 50% retained
coefficients this reduces linear A payload by 25%; container overhead, embedding,
shared B, packed base and state remain separate. Sparse execution accumulates
the selected products in ascending index order with F64 arithmetic and rounds
the rank result to F32. It has a distinct graph identity and does not promise
bitwise parity with dense NEON reductions or a speed improvement.

Freeze the candidate before factual evaluation. Retain the edited bytes and
their digest, exact-source edit receipt, original/candidate storage accounting,
complete factual answers and process/power observations. A four-fact smoke is
a rejection screen, not held-out broad accuracy or preservation of the adapter's
intended behavior. Pruning/refitting on representative activations and independent
complete-answer evaluation remain necessary before promotion. The sparse loader
ran through a source-only profile.

The [first direct-weight candidate](evidence/lora-weight-edit.md) retained half
of the linear A coefficients and saved 1.4375 MiB of native factor payload.
Both arms passed four facts, but a power-source change during the original arm
invalidated the speed comparison. It remains an uninstalled research artifact.

## Direct-edit evaluation contract

[PLAN.md](../PLAN.md#direct-lora-weight-editing) owns the outstanding work and its
priority. W8's primary research objective is to preserve quality with small adapter
edits around substantially cheaper model execution. Adapter-storage pruning,
direct A-factor refitting and their standalone qualification are secondary; the
half-retained candidate is not a prerequisite for W8. Applicable W1/W2/W5/W6
evaluation and release controls are shared. Further compression or kernel work
needs a measured reason; a small factor saving alone need not justify its cost.

W8 candidates couple explicit attention/KV approximations or selective computation
skipping with compensating adapters, while keeping base weights packed and
immutable. They may require new adapter targets/rank, native graph/loading/state
support and bounded calibration or distillation. Select one measured bottleneck
and execution profile first. Compare original execution, cheaper execution without
new compensation and the same cheaper execution with frozen adapter edits.
Existing adapters remain at surviving sites; skipped targets require explicit
scope. Bind skip/retention policy, resident weights and cache/state geometry into
distinct profile identities. Qualify state/reset/rollback per profile rather than
requiring intentionally different states to match original state bits.
Reduced operation counts, unloaded base weights and smaller KV state are separate
mechanisms and need separate latency/memory attribution.
The existing FFN-down adapter consumes post-gated hidden activations, so retaining
that input computation does not implement whole-FFN skipping. Bonsai's current
graph is dense; expert-routing experiments require a compatible MoE artifact,
not merely a changed router policy in the existing model. These are research
hypotheses, not established Bonsai benefits or implemented runtime modes.

### W1 accuracy, latency and memory gates

Use this contract for adapter compression and refitting on one selected native
Bonsai 2.5 CPU profile against its exact approved dense adapter. W5 owns the
candidate-specific comparison. W8 reuses the split and review controls and
applies its own [three-way targets](#three-way-success-and-capability-improvement).

Define at least four distinct content groups per category in each split, with
both short prompts and prompts with relevant prior turns. A group owns its
source material, answer family, paraphrases, translations and history variants.
Assign each group to one split and one primary category before fitting. Include
Unicode in each split. Use these task families to build disjoint groups:

| Category | Calibration for fitting | Development for choosing and rejecting edits | Untouched held-out assessment |
| --- | --- | --- | --- |
| Facts | Grounded single- and multi-fact answers from reference passages | New passages with distractors and insufficient evidence | Fresh source collections with verified answers, omissions and unsupported-claim checks |
| Reasoning | Worked multistep calculations and constraint puzzles | Different problem families with checked outputs and counterexamples | Fresh multistep tasks with independently verified results and consistency checks |
| Instructions | Formatting, ordered operations and multilingual constraints | New schemas and edits with objective preservation checks | Fresh structured-output and revision tasks with exact required fields, order or length |
| Creative output | Scene, dialogue and constrained revision | New briefs with perspective, continuity and ending constraints | Original scenes and revisions with separate checks for prose, continuity and task completion |
| Intended adapter behavior | Examples of the declared behavior and adjacent preservation cases | New examples that probe the boundary and neighboring ordinary tasks | Fresh positive and preservation cases with a frozen rubric derived from the approved adapter's stated purpose |

An agent independent of fitting and candidate selection seals the held-out
prompt, history, reference and rubric bytes before selection. Bind their digests
and compare rendered input identities for exact duplicates across splits. Review
semantic overlap by group against the frozen sources, answer families and
group membership; exclude uncertain groups before selection. Freeze candidate
bytes, source, settings, score extraction, task order and resource accounting before opening the held-out set
for capture. Any edit chosen after viewing held-out answers or scores requires
a fresh untouched set. The four exact prompts for Paris, 2 + 2, `H2O` and
Jupiter stay in the [historical factual smoke](evidence/lora-weight-edit.md#storage-and-answers)
and outside fitting, selection and all quality denominators.

The native [calibration manifest](../tools/bonsai/README.md#bonsai-25-calibration-manifest)
binds reviewed render/token identities across fit, development and untouched
groups and admits one model-free W8 capture plan. Schema 1 covers the
adapter-free PQ2 teacher. Schema 2 binds the locked PQ2 or PTQ1 representation
and optional standard adapter digest and scale. The independent agent
can compute identities privately and seal the untouched packet before sharing
digests. The intake enforces exact duplicate and selected-prefix checks.
Use independent mechanical checks for actual rendering/tokenizer proof and W1
quality-set coverage, with independent agent assessment of residual semantic
overlap. The plan's work bound counts both passes and captures one site.
Capture setup, source verification, power, deadline and retention
remain in the selected native workload's acceptance.

Score exact-reference checks mechanically. Independent agents review the remaining
criteria on the exact final answer bytes under blinded, balanced arm labels
using the [0–4 rubric anchors](daily-use-review.md#creative-writing-packet) and
the independent agent review controls. Record the criteria that admit an exact
oracle and the residual rubric criteria before opening any answers.
Score category-specific correctness, reasoning consistency, instruction
adherence, creative usefulness or preservation of intended adapter behavior
as declared by the task. Record each score with the answer hash, reviewer,
reason and supporting passage. Freeze separate reviewers' scores before
unblinding; do not accept disagreement that can reverse a per-pair or aggregate
gate. Fix the task denominator in advance and report
planned, completed, scored and missing counts by category and arm. A truncated,
reasoning-only, interrupted or absent candidate answer cannot earn a pass.
An incomplete baseline leaves that pair without a nonregression verdict.
Invalid infrastructure makes the scheduled comparison ineligible.

For native W1 scoring, freeze `w1Assessment.rubricSha256` and each task's
`objectivePolicySha256` before intake. The three answers require independent
typed `baselineReviewEvidence`, `middleControl.reviewEvidence` and
`candidateReviewEvidence`. Each contains `objectiveEvidence` with the exact
answer, policy and receipt digests and mandatory/objective verdicts, and two
`dimensionReviews` with explicit `independent-agent` method,
distinct reviewer and decision identities, exact answer and rubric digests,
and the agreed scores, reasons and supporting passages for all frozen
dimensions. The scorer rejects mismatched summaries and provenance, and
withholds eligibility when typed evidence is missing or reviewers disagree.
Legacy scalar/hash-only rows can be read for diagnostic replay but cannot
advance a candidate. Receipt-level checking alone does not authenticate
reviewers or establish that a producer derived its oracle verdict correctly.
The independent replay and review qualification remain prerequisites for
promotion.

For exact objective constraints, prepare a schema-1 policy with the task's
`taskSha256` and an ordered `checks` array before capture. Each check has a
unique `id`, a `mandatory` boolean and a typed `condition`. Use
`weight-edit-eval` with operation `objective-policy` and the `policy` object
to compute its canonical policy digest for `objectivePolicySha256`. Conditions
support `exact-answer-sha256` (`sha256`), case-sensitive `contains` and
`excludes` (`text`), Unicode-whitespace `word-count` (`min` and `max`),
and `exact-json` (`expected`, with duplicate JSON keys disallowed).
Choose these checks from the frozen reference, not from the captured answers.
They do not establish semantic correctness or replace rubric dimensions.

The independent replay consumer invokes `objective-replay` with the same
`policy`, the independently retained `expectedPolicySha256`, the exact
complete `answer` and its retained `expectedAnswerSha256`. The returned
`objectiveEvidence` includes each ordered check result without copying the
answer or reference. Pass this object in each answer's typed review.
The scorer recomputes the receipt digest, checks the mandatory/objective
summaries, and identifies losses on individual checks for all three
comparison pairs, including losses concealed by identical aggregate failure
booleans. It rejects mixed per-check/legacy evidence in a comparison and
different check inventories. Retain the independent policy, answer and
observation pins for replay; receipt digests alone do not authenticate their
producers or prove a successful terminal answer.

Require every mandatory objective and adapter-preservation check to pass and
allow zero losses on objective checks the dense baseline passes. Require each
candidate rating to reach **3/4** and allow at most a **one-point paired loss**
on any rated task dimension. Within each category and dimension, the mean
paired loss over content groups may be at most **0.25 points**. Weight content
groups equally when they contain several variants. Score every applicable
category independently. Claims of improvement require positive independent
held-out evidence on the declared target behavior or task category.

Measure useful-answer latency from request submission through receipt of the
complete, useful final answer and its successful terminal signal. Charge all
work needed to obtain that answer, including reasoning, retries and verification.
Report cold startup and warm requests separately. Measure sampled peak private
bytes of the process that loads and executes the model across the declared
workload, including checkpoint/recovery where exercised, with matched
observation coverage. Report working set, Job commit, factor payload and GGUF
size as separate observations. Sampling can miss brief peaks. An unobserved
required measurement leaves the resource decision pending.

Under eligible matched power and repeated, counterbalanced pairs, take the
median of paired candidate/baseline latency ratios and the median of paired
baseline-minus-candidate private-byte peaks on the frozen workload. Keep both
orderings and individual results visible. After the quality, state and resource
bounds pass, an adapter edit may advance through one of these paths:

- **Latency:** At least **10% lower useful-answer latency** with no increase in
  sampled peak private bytes.
- **Capacity:** At least **128 MiB lower sampled peak private bytes** with at
  most **5% higher useful-answer latency**.

Both paths cap the median latency regression in each task category at **5%**.
Record variability by order and withhold the benefit verdict when order or
unresolved measurement uncertainty can reverse a gate. Keep paging, Job and
measured responsiveness/thermal limits from the [promotion criteria](validation.md#promotion-criteria).
Stop the candidate on a failed quality, lifecycle or material-benefit gate.
Retain ineligible or incomplete runs with their original reason and deadline.
The contract freezes coverage and thresholds; the exact sealed tasks and the
candidate-specific decision belong to W5.

### Comparison and retention

The active Bonsai 2.5 CPU comparison uses three controls (`weight-edit-eval`
`plan` and `score`, wrapped by [Invoke-ThreeArmEval.ps1](../scripts/weight-editing/Invoke-ThreeArmEval.ps1)).
In the pinned Prism v0.1.48 source (`1c9a975c`), `swift_model_check` already
passes the selected GGUF and scale to `MultiRankAdapter::load_verified`. Reuse
that path for both dense arms; the sparse arm uses coefficient-sparse `A`
execution on `MultiRankAdapter` with an explicit research selection and a
distinct graph identity. Prism removed the historical Orca rank-one loaders
in `ccec6dc`. [Pinned multi-rank storage and loading](https://github.com/symbiogenesis/prism-inference/blob/1c9a975c0dc55a42a75d53b0d0dfae408e5dae0f/src/model/lora/multi_rank.rs)

| Control | Adapter weights | A reduction |
| --- | --- | --- |
| Original dense | Exact approved adapter | Existing dense profile |
| Edited dense | Frozen candidate bytes | Same dense profile |
| Edited sparse | The same frozen candidate bytes | Named sparse profile |

The `verify-edit-replay` operation in
[`bonsai-tools lora-diff-audit`](../tools/bonsai/README.md#command-boundary)
binds the frozen candidate to the compiled Bonsai 2.5 PQ2 and DaisyRose locks.
It requires exact original bytes and the original `editConfig` or
`reallocateConfig`, reruns the edit and matches the canonical serialized result against the supplied
candidate length and SHA-256. It independently reads the frozen candidate and
checks its exact bytes, GGUF structure and target envelope. Its path-free receipt
records both digests, the base digest, the recipe and any reference digests.

The frozen quarter-density W2 recipe for the 66,930,944-byte DR-W1 parent is
the following `editConfig` for both `edit-adapter` and `verify-edit-replay`.
It retains the largest quarter of each A-factor row, preserves the B factors
and requests F16 storage. No diagnostic prompt enters selection.

```json
{
  "expectedInputSha256": "ba307a5f60372c69c2f4b773cc04771933a5db16b09aa5bc754b05743a7bc5d0",
  "diagnosticPromptSha256s": [],
  "pruneKeepNumerator": 1,
  "pruneKeepDenominator": 4,
  "pruneTarget": "a",
  "exportDtype": "f16"
}
```

Normal PQ2 setup can produce this [local default](chat-packages.md#local-weight-edits)
from a verified DR-W1 parent. Use [native preparation](weight-editing-playbook.md#prepare-a-local-daisyrose-edit)
to retain a named candidate and its factor counts. Use explicit paths for
the original and edited comparison arms so automatic discovery cannot change
the control. Qualification of the real candidate and its behavior is pending.

Algebraic replay requires the same target inventory, envelope, alpha and
factor dtype. Sensitivity-guided replay admits measured rank reductions and
target deletion with `sensitivityCapturePin`, `preserveUnmeasured` and
`requireSmaller`. It checks the retained envelope and both the payload and
file-size reductions. Model intake and the three-arm
evaluator remain separate acceptance work.

Use identical base, adapter scale, alpha, tokenizer/template, sampler, cache,
context, workers and prompts. Compare original/edited dense for weight effects
and edited dense/sparse for execution effects. Bind distinct graph identities and
predeclare independent numerical tolerances for the chosen sparse and dense
reductions. Use the same edited weights for numerical comparisons. Verify final
correction vectors, logits and complete transactional state on the selected
actual-model paths.
New profiles cannot inherit another profile's checkpoint or backend acceptance.

Refitting preserves `s * B * (A^T h)` on representative activations unless an
independently diagnosed behavior supplies a different target. Fixed-support
least-squares or aligned directional LP edits are candidate methods, not measured
results. The standalone patch's unit direction, sign and scale must be converted
explicitly before folding into A; alignment of directions alone does not make its
exported coefficients directly interchangeable. Charge support/indices and bound
the sparsity of final A, since a sparse delta can leave `A + delta` dense.
Recheck support, finite values and the objective after exporting F32 weights.
FFN probe captures identify their scalar/unfused basis and cannot qualify native
NEON execution. SSM refitting also requires the existing P1/native writer mapping.

To admit original `refit-a-ffn` rows into `refit-a`, set
`refitAConfig.expectedInputSha256` to the independently selected parent digest.
For each site, supply `rowsPath` and
`captureReceipt: { "receiptPath": "...", "expectedSha256": "..." }` using the
original probe JSON receipt and its independently retained SHA-256.
`Invoke-AdapterSweep.ps1 -Mode RefitA` accepts the corresponding
`-RefitCaptureReceiptPath` and `-RefitCaptureReceiptSha256` arguments. The native
consumer checks exact receipt bytes, row bytes and count, the FFN-down site,
parent digest and target count, scalar execution profile and adapter scale
bits. The path-free candidate receipt records each admitted binding and
`fitInputSha256`, also embedded in the exported GGUF metadata. Sample/group
ownership must be consistent across all edited sites, with fit and development
groups disjoint. Direct A refitting preserves the parent's factor dtype, B,
alpha and untouched sites. Plain inline rows or an unpinned rows file are
research inputs only. The current producer receipt does not independently
authenticate the model, executable, source revision, prompt groups or graph;
retain their original source-bound intake separately for qualification.
For sequence-bound replay, additionally provide `captureReceipt.producerRequest`
with the original probe request `path` and independently retained
`expectedSha256` (`-RefitProducerRequestPath` and
`-RefitProducerRequestSha256` in the wrapper). This option replays the declared
site, source revision, representation, scale and exact ordered sample/group,
selected token positions, splits and labels against the rows. It rejects
cross-site sample token changes and exact token-sequence leakage between fit
and development. Record the original request identity without its local paths.
Do not mix sequence-bound and legacy receipts across sites; legacy captures may
remain exploratory. Matching a pinned request is not proof that the producer
actually loaded the declared model or executed the declared tokens; independent
producer/executable/model and capture qualification still apply.

The evaluator reuses native process supervision and owns typed admission,
derivation/source validation, original aggregate deadlines, comparison eligibility
and scoring in Rust. Plan fixed arm order or counterbalancing and cache handling
before execution. Record complete useful answers, termination/token accounting,
load/prefill/decode/request timings, factor allocation capacity, steady and peak
process memory, cleanup and per-arm/aggregate power. Factor storage, actual RAM
and download size are distinct claims. Unknown or changed power rejects a speed
comparison; equal endpoint observations do not establish uninterrupted stability.

The teacher-forced `execute` receipt additionally binds its actual ordered
prompt/token identities and effective representation, backend, worker count,
adapter scale, memory envelope and fresh-process cache policy in a distinct
`executionDeclarationSha256`. It retains the power and resource observations
for every completed invocation, including the middle control, rather than
relying on an arm's summarized endpoints. It is not a complete-answer capture or
an independent held-out quality verdict.
The native runner reopens each canonical per-token F32 logits artifact, checks
its receipt digest and exact length, rejects nonfinite coordinates, and computes
maximum absolute error and minimum cosine across the ordered paired arrays in
F64. It retains both original-to-edited-dense and edited-dense-to-sparse metrics
under the same aggregate clock and independently applied logit tolerances.
Undefined cosine cannot satisfy a declared cosine floor. Missing or failed
producer rollback observations cannot be upgraded by explicit caller pass
flags, and the three-arm diagnostic includes the middle arm's rollback.
These metrics attribute teacher-forced logits only; correction-vector,
complete-state, cancellation, and production complete-answer gates stay separate.

Full matrices and repeated benchmarks remain owner-operated CI work. A laptop
capture must be independently useful and fit its single predeclared allowance;
prebuild source-bound native helpers, include setup/retention/cleanup and stop on
no-go. Closed trials cannot be resumed, retried or split into successive budgets.
Retain exact selected candidate bytes, minimal derivation/build identities and
required replay inputs under the existing evidence-retention/archive machinery.
No new archiver or duplicate source/build bundles are needed. Release and native
application acceptance follow the existing promotion and owner-push workflow.

## Selected W8 investigation: recover omitted FFN computation

The primary investigation retains most nonlinear FFN computation and fits a
small input-to-residual adapter for the contribution of omitted groups. This
offers a more plausible capacity tradeoff than replacing an entire nonlinear
branch with a low-rank linear map. The related
[literature review](research-register.md#small-edits-around-cheaper-execution)
supports the mechanism and its controls; it establishes neither a measured
Bonsai bottleneck nor improved Bonsai capability. Capacity screening precedes
selective loading and serving kernels.

At one selected site, capture the original, unfolded normalized input
`x = RMSNorm(residual_after_attention)` from the changed-prefix execution.
Evaluate the full teacher branch `t(x)` and retained branch `r(x)` on that same
input, then fit `t(x) - r(x) = B * (A^T * x)`. Future execution adds the small
correction to the retained branch. The full teacher includes its standard
FFN-down adapter at the frozen scale. The retained branch applies that adapter
only to retained original-basis hidden coordinates, treating omitted coordinates
as zero. Its missing contribution belongs in the fitting target; it must not be
applied a second time. Other adapter sites survive unchanged. New A/B factors
consume width-5,120 normalized input, not the existing width-17,408 down-adapter
input. These are distinct targets and cannot share factors by assumption.

Keep the original-prefix teacher branch separately. The difference between its
output and `t(x)` diagnoses prefix drift; fitting local omitted work does not
correct that drift automatically. Sequential composition and freely generated
continuations remain independent tests. Teacher-forced matching token IDs and
matching sample names alone cannot establish matching hidden inputs.

Prism's source-only `ffn_probe` collector now prepares these paired rows by
replaying the untouched probe, resetting the same loaded model and replaying
one fixed group-omitted site on the same token IDs. Both passes count against
its existing 256-token cap and original deadline. It propagates the retained
branch without recovery, retaining original teacher targets separately. It
still loads every weight and executes the full teacher FFN, so this capture
has no speed or RAM benefit. Its separate source-only frozen-compensation replay
adds the exported correction on that same normalized input before residual
addition, then propagates it through subsequent computation. Factors,
application arithmetic, source/adapter/scale, groups and original signs bind a
fresh graph/checkpoint identity. Replay output has a separate identity and
format from uncorrected fitting input. Multi-site composition and free-generation
acceptance remain separate. The released Runner
runtime does not expose this experiment; the
[tool contract](../tools/bonsai/README.md) describes the producer/consumer fields.

With only one edited site and fixed token IDs, earlier layers remain unchanged;
the selected site's inputs do not stress drift caused by earlier omissions.
The separate original-target fields prevent discarding that distinction when
later collectors support multiple sites. This first collector screens local
capacity only; it cannot qualify compensation on an already-compressed prefix.

Whole-FFN replacement remains a separate capacity experiment. Schema 1 fits
`t_hat = B * (A^T * x)` for the complete branch immediately before residual
addition, eventually substituting `residual_after_attention + t_hat`. A future
replacement omits that site's entire gate/up/down and standard adapter; the
teacher target already includes the adapter. Scale changes require a new
candidate or an explicitly qualified scale-dependent design in both experiments.

The existing post-SwiGLU capture is a different basis and cannot supply these
inputs. Capture the branch directly, because subtracting the residual after its
rounded addition does not recover the exact teacher delta. All observations
remain provisional until a complete token succeeds; discard them on failure.

### Source-derived opportunity

Bonsai has 64 FFNs, each with packed gate/up/down matrices of shape
5,120 by 17,408. The following original-PQ2 counts exclude norms, adapters,
scratch and state:

| Quantity | Calculated work or payload |
| --- | ---: |
| One original FFN | 267,386,880 weight MACs/token; 67.734375 MiB packed weights |
| All 64 original FFNs | 4.2333984375 GiB packed weights |
| One omitted 1,024-coordinate group at one site | 15,728,640 removed base-weight MACs/token; 3.984375 MiB packed payload |
| One rank-16 replacement | 163,840 factor MACs/token; 640 KiB F32 factors |
| Two omitted groups at all 64 sites, rank-16 recovery/site | 510 MiB gross; 470 MiB net packed/factor payload opportunity |
| Three omitted groups at all 64 sites, rank-16 recovery/site | 765 MiB gross; 725 MiB net packed/factor payload opportunity |
| Eight rank-16 replacements | 536.875 MiB net weight/factor payload opportunity |
| Sixteen rank-16 replacements | 1.048583984375 GiB net weight/factor payload opportunity |

These are geometry calculations, not elapsed-time, resident-memory or quality
results. Packed ternary and F32 operations have different costs. The current
loader allocates all model tensors and the graph retains all three FFN matrices;
a compute bypass alone releases no weights. A later memory-saving profile must
authenticate the complete original artifact and descriptors, omit the selected
payloads from allocation, and prove no model/graph owner retains them. The
original on-disk GGUF remains unchanged. FFN omission removes neither KV entries
nor recurrent state.

Two groups at every site cannot reach the 512 MiB private-commit target even
before adding recovery factors. Three groups provide a more useful eventual
resource envelope, with higher fidelity risk. These all-site calculations are
not a selected multi-site trial: each site's capacity and the composed model
must pass independently. Metadata, alignment, surviving adapters and temporary
copies reduce net benefit further.

Current-weight PTQ1 uses 28-byte blocks where PQ2 uses 34 bytes. Three omitted
groups at all 64 sites therefore offer 630 MiB gross and 590 MiB net payload
with rank-16 recovery per site; two groups offer 420 MiB gross and 380 MiB net.
Representation-specific geometry cannot be reused as process-memory evidence.

`bonsai-tools ffn-plan` accounts for an explicit mixed plan: each selected layer
names its complete omitted groups and recovery rank. It rejects malformed sites
and reports per-site and aggregate packed payload and F32 factor costs, with a
fixed 512 MiB envelope screen. Removed packed-weight operations and added F32
operations stay separate because their costs differ. This model-free command
selects no sites and authenticates no artifacts; reaching its payload envelope
does not establish process RAM, latency or quality benefit. Use the
[request contract](../tools/bonsai/README.md) before spending capture work on an
envelope that cannot reach the material target.

For short-context CPU attribution, Prism's source-only
[`ffn-timing` checker](https://github.com/symbiogenesis/prism-inference/blob/main/docs/build-and-validation.md#ffn-layer-attribution)
records every layer's attention and FFN brackets on 1–16 fixed full-token
evaluations, preserving the selected fusion, workers and standard adapter.
Prebuild and bind its exact source/executable, use the original native supervisor
deadline and retain aggregate/per-arm power. Report first-token work separately
from later tokens. This can nominate a capacity-screen site, but supplies no
sampled-answer, long-context, tiled/accelerator, speedup or memory-saving verdict.
FFN brackets include adjacent residual/normalization work, so they are not
isolated projection measurements. Qualification of this new source remains
independent of existing request-phase timing controls.

Use `bonsai-tools calibration-manifest` with operation `check-ffn-timing`
and schema 1 to admit a complete attribution recording before ranking sites.
Supply independently pinned `receiptPath` / `receiptSha256` and
`tokenIdsPath` / `tokenIdsFileSha256`, `sourceCommit`, `executableSha256`,
`modelSha256`, `weightRepresentation`, `graphIdentity`, `backendRequested`,
`requestedRowWorkers`, `effectiveRowWorkers` and
`originalDeadlineUnixMilliseconds`. Supply `adapter: null` for the
adapter-free arm, or its exact `sha256`, `scaleBits`, `maxRank`,
`executionMode`, `storageBytes` and `executionIdentity`.
The reader checks every requested committed token's ordered 64-layer
attention/FFN brackets and ranks the first and subsequent token cohorts
separately without selecting one. It verifies the producer's full-token
workload and bracket scopes, named records, and separate loading and evaluation
intervals against the encompassing elapsed duration. The residual elapsed time
is diagnostic only: it includes producer overhead outside those intervals.
An incomplete, changed or already-compacted
capture cannot establish the full-graph attribution. Its report is diagnostic
only and requires the independently retained owner power, original deadline
and teardown observations; it is not a performance or promotion verdict.

### Bounded native capacity screen

`bonsai-tools ffn-surrogate` fits a single site from at most 64 supplied rows,
rank 1 through 16, with a finite positive ridge penalty. Schema 1 accepts complete
branch targets; schema 2 accepts paired full/retained branches for structured
omission and records the original-prefix teacher separately.
New pipeline plans use reduced-rank ridge regression. The fitter uses two
fit-row Gram matrices to select the output directions that reduce the
regularized training error at the requested rank. A large target component
that the inputs cannot predict spends no recovery rank. Historical plans
use their original pivoted output basis and dual ridge solve. Both methods
use only fit rows to construct the basis and coefficients. Development groups assess reconstruction after
export to F32, both with algebraic F64 reductions and the replay consumer's
source-order F32 application; final held-out rows are deliberately unsupported
by this command.
Both schemas reject identical F32 input bytes crossing fit/development splits,
even when sample/group IDs differ. This detects exact vector reuse, not semantic
independence; content grouping still needs review. This is algebraic calibration,
not a claim that direct behavioral weight-space reasoning discovered a correction.

Freeze source/runtime/base/adapter/scale, graph and capture identities, selected
site, groups, rank, ridge and rejection limits before capture. Use exact
normalized-input and complete-branch observations from the separate Prism
research capture; its scalar/unfused teacher does not qualify production NEON.
Fitting's internal deadline does not renew the enclosing owner allowance.
Keep the output factors, digest, source/capture derivation and reconstruction
summary only if a candidate or an actionable no-go needs them.

A prospective initial screen should reject a candidate whose development
squared error exceeds 10% of teacher branch energy, whose development
relative squared error exceeds fit relative squared error by more than five
percentage points, or whose compensated development error exceeds the
uncompensated retained branch's error. All relative errors use complete teacher
branch energy, not the much smaller omitted-contribution energy. Both the
algebraic and source-order F32 screens must pass. Native arithmetic reduces
each dot in input order, then adds each rank directly into the retained F32
branch, with separate product/add rounding and no FMA. This differs from
summing corrections first or using F64 dots. Nonfinite native dots or
intermediate branch values reject before publication. A schema-2 development
rejection retains diagnostics without publishing candidate factors.
Require nonzero teacher energy and independent development groups; do not hide
a failed site in an average. These conservative screening thresholds are design
choices, not answer-quality guarantees. No actual-model screen has been run.
Choose a single site and fixed capture workload only after source-bound helpers
and feasible setup/capture/cleanup estimates exist. Repeated ranks, sites or
ridge sweeps are a matrix and remain owner-operated CI work.

### Structured geometry and the long-prefill alternative

For structured FFN omission, Bonsai's folded down-projection Hadamard basis rules
out arbitrary original-neuron slicing. Complete contiguous 1,024-coordinate
groups respect the current independent transform blocks. A native compact
profile (W8.2) needs gate/up row omission, original-stride down columns, and
selective packed-payload loading (see
[Invoke-FfnOmissionPipeline.ps1](../scripts/weight-editing/Invoke-FfnOmissionPipeline.ps1)
for end-to-end `ffn-plan` -> `calibration-manifest` -> `ffn-surrogate` schema-2
screening). Keep canonical group ordering and each group's original signs; slicing
the first signs for a shorter compact width changes the function. The current
sign array places down-projection signs at offset 11,264, count 17,408. Bind its
canonical I32-le digest and the normalized, sign-before-transform recipe to the
model/source identity. Group omission changes accumulation order, so it has a
distinct numerical profile even when each group's algebra is preserved.

Probe admission and fitting independently validate the whole selected physical
layer inventory and return the same path-free canonical selected-geometry
digest for the same selection. Both planner schemas derive their 512 MiB
envelope from the same native accounting, not a script-side threshold.

When planning a stack with frozen compensation, specify the primary
adapter's exact F32 `primaryScaleBits` (or omit the primary for the adapter-free
zero-scale case). The stack planner separates factor-inventory compatibility
from recovery-composition compatibility. A mismatched or unpinned adapter
scale, a different adapter digest, additional adapters or another compacted
site cannot receive compensation launch recommendations from the one-site
screen. Their payload arithmetic remains geometry only; matching both gates
is still research eligibility rather than runtime or quality qualification.
Eligible launch arguments select the plan's exact PQ2 or PTQ1 representation.
Apply the planner's `requiredChatRequestOverrides` to each broker request,
including `daisyrose_scale` when a primary scale was frozen. Launching an
adapter establishes its availability. Each request selects its effective scale.
Prepare and independently retain the calibration manifest and fit-plan
identities before capture. The latter covers the manifest, selected geometry,
rank, ridge and fitting time bound. Capture and fit cannot substitute their
own selection or control pin. Compensated replay independently re-reads the
original uncompensated capture, reconstructs the fitting-input identity and
checks original-prefix teacher branches bitwise. It rejects exact input
vector reuse across fit/development splits across either capture, not merely
within each capture. This still does not establish semantic independence or
qualification of freely generated continuations.

The model-free `adapter-stack plan` and compensated replay share frozen
recovery-artifact admission: the selected representation's locked model,
activation basis, original Hadamard stride/sign binding, fixed development gates,
and finite rank-major F32 factors and digests must all match. The stack planner
also requires the exact layer, omitted groups and effective rank at every
nonzero-rank site. Prism 0.1.54 accepts one schema-2 compensation artifact.
For the next runtime, [compose-recovery](../tools/bonsai/README.md#compose-ffn-recovery-across-layers)
rechecks 2–64 individual replays and packs their frozen bytes into a schema-3
set for the same `--ffn-compensation` option. The set binds the entire ordered
plan, including omission-only sites, and shares one teacher, adapter, scale,
sign inventory, split and token cohort. The planner withholds multi-site flags
until the compiled Prism pin reaches 0.1.55. Missing factors leave only a
geometry estimate. An explicit set enables a changed-prefix experiment.
It does not establish composed quality, capture authenticity, latency or
process-memory benefit. Roll back both FFN options together for the original
graph, then start a fresh session.

The stack planner preserves diagnostic memory and interference accounting for
unadmitted artifacts, but recommends adapter and FFN launch flags only when
the stack matches active Bonsai geometry and the same explicit NPU-friendly
32-rank, 512 MiB adapter verifier used by the Windows broker approves each
exact input. A plan without a primary adapter explicitly disables automatic
DaisyRose attachment, including extra-only and omission-only stacks.
The `launcherAdapterStackEligible` and `launcherAdapterStackReasons` fields
describe this intake decision; they are not runtime or behavior verdicts.

The live FFN capture and compensated replay wrapper now sends each arm
through the existing native completion supervisor. The fit-plan pin also
gates that invocation; source-bound executable and adapter/recovery bytes
are verified and held through owned process teardown, while the Prism
representation loader verifies the original model. A fixed arm timeout,
resource ceilings, original monotonic deadline and per-arm power endpoints
are distinct from the offline reconstruction screen. The wrapper cannot
perform a new layer-attribution trial as a hidden precursor to the selected
site: its `ffn-timing` command preview is for a separately reviewed,
bounded attribution workload. Live `fit-capture` and `check-replay` also
receive the original `ownerDeadlineTick` and `tickFrequency` and clamp
their local numerical deadlines to its remaining interval, reserving
15 seconds for output, synchronous publication and aggregate cleanup.
The wrapper reserves the entire bounded compensated-replay verification
and cleanup before beginning that stage. Offline replay without a live
owner trial may omit both clock fields; supplying only one is invalid.
Native probe supervision rejects unknown producer fields before launch
and rechecks the fixed arm's remaining budget after intake. A failure to
remove duplicate or blank logs is retained as an explicit failed cleanup,
not mistaken for a completed probe. Synchronous file I/O and final
publication remain nonpreemptible. The new native ownership and receipt paths
remain subject to their compiled and actual-device gates.

[TokenGate](https://arxiv.org/abs/2610.26754v1) is a separate long-prefill
candidate, including a Qwen3.5 hybrid experiment. It combines learned prompt
retention with attention Q/V LoRA. Do not transfer its GPU speedups to Bonsai.
Pre-gate recurrent summaries, retained positions, attention bias and post-gate
history need new native state/cache identities; deleting KV rows alone is
insufficient. Select it only when measured long-prefill cost justifies its
calibration and state work.

### Three-way success and capability improvement

The ambitious target is all three: at least 10% lower useful-answer latency,
at least 512 MiB lower actual serving private commit, and independently improved
held-out task quality. Also inspect peak Job commit, residency, startup and
prefill/decode separately; do not add accounting domains or substitute factor
counts for process RAM. Declare baseline, workload, aggregation, uncertainty,
per-category nonregression margins and comfort/resource limits before scoring.
The [existing promotion criteria](validation.md#promotion-criteria) still apply.
An intermediate two-way win may justify research, but does not meet this target.

Compensation that restores teacher behavior establishes recovery, not increased
cognitive ability. Keep reasoning, knowledge, instruction following, complete
creative work and intended adapter behavior separate, with independent exact
answer checks and blinded agent rubric assessment where required. A capability
edit must start from a diagnosed failure and survive untouched complete-answer evaluation against the original model,
the cheaper graph without compensation, and the frozen compensated graph.
If a separate behavioral edit is composed, also compare the compensated graph
before that edit to attribute the gain. Report recovery and capability outcomes
separately, including each task category and failed or truncated attempts.

Before capture, freeze one comparison declaration binding the existing source,
profile and candidate identities to the task groups, rubric, arm order and
resource accounting. Reuse native completion capture and the existing
[qualification controls](validation.md#reusing-qualification-controls) for exact
answer identities and independent review. At normal effort, hold prompt,
sampler and effort settings fixed across the original, omission-only and frozen
compensated graphs; use these arms for absolute quality, latency and RAM gates.

The native `w8Assessment` declaration includes `sealedPacketSha256` and the
task-to-group inventory for all three splits, not merely the held-out tasks.
Admission requires four distinct content groups per category in each split and
rejects groups shared across a split or primary category. The `w8-screen`
observation denominator is the held-out subset only. Freeze each task's
`dimensions` and `objectivePolicySha256` in the declaration. Creative-output
tasks must separately rate prose, continuity and task completion. Supply an
affirmative `infrastructureValid` observation and mandatory/objective verdicts
for each complete answer, with `objectiveEvidence` identifying the frozen
policy, exact answer and oracle receipt. Each arm's `dimensionReviews` must
include two distinct independent agent reviewers, each with explicit
`independent-agent` method, reviewer identity, exact answer and rubric digests,
decision digest, and ratings with reasons and supporting passages. A missing
typed review or unresolved dimension disagreement produces a pending
review-evidence screen;
historical scalar scores remain diagnostic only and are not rewritten.
Normal and equal-resource candidate ratings must meet the 3/4 floor, paired-loss
cap, 0.25-point category/dimension mean paired-loss cap and objective
nonregression. Require nondecreasing category means and a positive gain in at
least one category for capability improvement. Category/dimension
comparisons weight content groups equally; extra variants cannot outvote other
groups. Report omission and compensation latency/memory effects separately,
with planned, complete and reviewed counts by category and arm.
Each normal-effort category must also meet the 1.05
latency ratio cap in every ordering in addition to the overall W8 resource
targets. These are offline receipt checks: digest syntax and internally
consistent declarations do not authenticate reviewers, captures or measurements.
Qualify independent review provenance and admission before using scores to
satisfy these gates.

For relative ability, declare a separate paired equal-resource comparison with
the same frozen tasks/rubric and shared task-level time and memory ceilings.
Freeze both arms' effort policies, including prompting, Thinking, output limits,
retries and verification; allow the original model its declared use of that
budget too. Charge every attempt, verification step and failure to its task,
retain complete answers and report exhausted budgets rather than dropping them.
Compare reinvested candidate effort against this original-model control and
against the same compensated graph at normal effort to attribute the gain.
The screen reports the shared ceiling check separately. It requires the
compensated equal-resource arm to use a distinct frozen effort policy before
crediting an improvement to reinvested effort.
Keep this result separate from the absolute latency/RAM gates: spending every
saved millisecond does not demonstrate faster answers. Prompt/sampler controls
remain necessary; shorter answers or repaired termination alone cannot count
as better reasoning.
Nothing in the November literature establishes this three-way result for Bonsai.

## Existing implementation and delivery limits

### Offline fitting and an explicit native research path

`bonsai-tools weight-patch` provides offline `direction` and `fit` operations
(with preconditioned restarted PDLP `pdlp-preconditioned`, `vanilla-pdhg`, and
AlphaEdit `nullSpacePreserveRidge`; see the
[weight-editing playbook](weight-editing-playbook.md) and
[Invoke-LpWeightPatch.ps1](../scripts/weight-editing/Invoke-LpWeightPatch.ps1)).
It does not load a model, change the approved adapter, install a candidate or
enable a serving feature. The corresponding experimental Prism FFN probe is
source-only until its owning runtime release is reviewed and published; the
Runner runtime pins do not change for this investigation.

The intended composition at a selected FFN-down site is
`y = W*h + standard_adapter(h) + u*(v^T*h)`. Both adapter branches consume
the original, post-gating FFN activation `h`, before any Hadamard transform.
The new patch is an independent additive correction, not a network that consumes
the existing adapter's output. Swift's published correction is already merged
into the selected base artifact; Runner loads no separate Swift adapter.

Given an independently supplied unit direction `u`, the fitter chooses `v` for
the soft-constrained linear program:

```text
min lambda*sum(abs(v))
    + targetPenalty*sum(max(0, h_target*v + delta))
    + preservePenalty*sum(max(0, abs(h_preserve*v) - epsilon))
```

`direction` can instead estimate `u` from the difference between mean target
and preserve residual vectors in the fitting split. Held-out rows never
contribute to that estimate or the fit. Keep answer groups disjoint between
splits; distinct IDs cannot establish independent content or prevent manual
tuning against a holdout. Direction estimation is not a diagnosis of a defect.

The bounded CPU solver uses primal-dual hybrid gradient steps and reports a
feasible dual bound and primal-dual gap. Candidate certification applies to
the exported F32 factors. Exhausted work/time limits, nonconvergence and a
no-op remain explicit outcomes. A numerical certificate concerns this captured
linear objective only: it proves neither complete-answer quality nor how later
activations change after the patch is applied.

Requests bind exact model/runtime/adapter hashes, adapter scale bits, runtime
source and execution profile, graph identity, FFN site and activation basis.
Rows name their sample, answer group, split and target/preserve label. Factors
retain their own hashes and deterministic composition order. This command accepts
at most 48 MiB of JSON, allowing the probe's bounded 32 MiB capture plus metadata;
retain only deliberately selected rows rather than full-layer activation dumps.

For reproducible calibration accounting and redacted diagnostics (screening item **#51**,
pending compiled CI checks), `tools/bonsai/src/` enforces:

- [`calibration_metrics.rs`](../tools/bonsai/src/calibration_metrics.rs) computes
  finite-checked scaled `f64` L2 norms (`scaled_l2_norm`),
  clamped `Option<f64>` cosine similarity (`cosine_similarity`), normalized energy entropy
  (`normalized_energy_entropy`), coordinate support coverage (`coordinate_coverage`),
  relative L2 error (`relative_l2_error`, `worst_row_relative_l2_error`), bounded
  streaming aggregation (`RowMetricsAccumulator`, `CalibrationRowSummary`),
  exact Softmax-Fisher / MCKP allocation (`per_site_fisher_weighted_kl_metrics`,
  `solve_multiple_choice_knapsack_maximize`), `TempQuant` temperature/nucleus fitters
  (`fit_tempquant_temperature`, `fit_tempquant_top_p`), and `DeepConf` trace confidence
  tracking/voting (`DeepConfWindowTracker`, `deepconf_warmup_threshold`, `deepconf_weighted_vote`).
- `ffn_surrogate.rs`, `ffn_surrogate/structured.rs` and `weight_patch.rs` compute
  `fitInputSha256` over explicit path-free `FitInputHashView` projections (excluding local
  `output_path`), attach `RowMetricsAccumulator` replay summaries, and bound exported
  `weight_patch` constraint violations to top-8 (`MAX_VIOLATION_REPORT_ROWS = 8` selected by
  `constraintViolation` and restored to original row order).
- `ffn_surrogate.rs`, `ffn_surrogate/structured.rs`, `weight_patch.rs` and `adapter_edit.rs`
  omit raw local paths (`outputPath`, `sourceAdapterPath`) from exported JSON receipts,
  emitting `"published": bool` alongside SHA-256 digests and byte lengths.

```powershell
bonsai-tools weight-patch --request C:\Research\direction-request.json
bonsai-tools weight-patch --request C:\Research\fit-request.json
```

Related 2026 editing/steering primitives tracked in the
[research register](research-register.md#qwen38-27b-adapters-surgical-abliteration-weight-editing-and-low-bit-recovery)
include closed-form capability-constrained neuron scaling (`CANS`, `arXiv:2610.35530`),
depth-weighted multi-layer steering via Attention Residuals (`arXiv:2611.21655`), VLM-safe RL
direction isolation (`Selective-RL`, `arXiv:2610.08659`, protecting `mmproj` visual reasoning),
cosine-similarity layer selection (`LS-LoRA`, `arXiv:2610.11620`), null-space edit projection
(`AlphaEdit`, `arXiv:2410.02355`/`2606.26783`), and off-policy model merging (`arXiv:2610.05872`);
`lora-diff-audit` `edit-adapter` also supports sparse per-layer `layerGains` scaling alongside
family and depth tapers.

For prospective Bonsai 2.5+ behavioral steering (`r = 1..4` surgical abliteration,
anti-slop/sycophancy/register sliders, or activation-derived thinking-conciseness vectors;
see [future native low-rank steering adapters](swift-lora.md#future-native-low-rank-steering-adapters)),
apply those primitives only to directions derived from the **active base model's own
weights/activations** (never cross-checkpoint diffs), keep targets inside `npu-friendly`
residual writers (`ffn_down` + `attn_output`, excluding `ssm_out` and leaving all 64
Hexagon NPU fused FFN chains intact), stack orthogonally alongside `DaisyRose` at
`< 10 MiB`, and keep behavioral steering strictly secondary to capability-building
multi-rank RL, `*-mtp` speculative decoding, accelerator offload, and future base upgrades.

Start with a reproducible complete-answer failure and freeze its ordinary
controls before collecting activations. Compare a fitted patch with a constant
steering baseline at the same site. Do not transfer the cited Qwen model's
directions, layers or strengths to Bonsai. Capture on a dedicated experimental
CPU path does not qualify the application's fused, batched or accelerator paths.

### Released service

Runner loads only the approved adapter from its compiled locks. The generic
rank-one graph APIs do not authorize an arbitrary correction through the released
service. Composing an independent patch with Orca at overlapping sites requires
an explicit multi-adapter or higher-rank design, complete identity handling and
a reviewed source-bound release. Committed state observation is not an activation
capture contract; a proposed hook must name exactly what it observes.

## Candidate identity and qualification boundary

Bind base representation, runtime, tensor/layer/site, activation basis,
factor/vector hashes, finite shapes, exact scale bits and deterministic composition
order. Unsupported inputs reject before application and preserve the previous
profile. Changes clear live state and invalidate checkpoints/prefix reuse. The
independent rank-one patch's zero scale bypasses its arithmetic exactly.
Structured recovery has no extra scale or zero-factor bypass; every rank follows
its declared F32 arithmetic, including signed-zero rounding. Use a separate
omission-only profile to disable recovery. Retain explicit rollback with Orca.

Require matching prompt/decode/continuation/reset and cancellation behavior on
every selected CPU/accelerator path, including fused work. Synthetic or CPU-only
success cannot qualify NPU/tiled execution or the complete app. Reuse applicable
[LoRA controls](swift-lora.md#standard-profile-qualification), while retaining
their fixed-workload limits. Held-out complete-answer correctness, instruction
following, creative quality and independent objective/rubric assessment remain
mandatory. Measure useful-answer latency, resources, responsiveness and
available thermal behavior with matched power; shorter or incomplete output
cannot supply benefit.

## Laptop and future-model scope

### Closed pilots and future measurement scope

Adding an independent patch adds factor storage and arithmetic. The LP above
fits a behavioral correction; it does not directly minimize runtime or memory.
The [initial adapter-cost screen](evidence/weight-patch-sanity.md) used Prism's
source-only `swift_sanity_check` example: original PQ2, four CPU workers, K4/V4
cache, 256-token context, seed 42, Thinking off and no prompt reuse. The four
answer-only questions cover France's capital, `2+2`, water's formula and the largest Solar System planet,
each capped at eight output tokens. A model stop and exact normalized answer are
required for a factual pass; truncated output cannot pass.

It compared the approved adapter at scale 1.3 with no adapter. That absent-adapter
arm bounded simplification cost; it did not evaluate edited weights. The later
[direct-weight pilot](evidence/lora-weight-edit.md) evaluated the half-retained
candidate but lost speed eligibility after a power-source change. Both workloads
are closed. The direct-edit evaluation contract governs prospective work, rather
than another omission trial or repetition of these pilots. Their tiny output
counts and single ordered pairs establish neither stable throughput nor broad
quality/daily-use memory. Existing lossless allocation work is separate and must
not be credited again as a weight-edit result.

Keep Bonsai packed: approximately 27 billion FP16 weights alone need about 54 GB,
before state, scratch and Windows. Sparse vectors avoid whole-model expansion
but still charge capture, scratch and device copies. Follow the
[owner-device budget and power rules](../AGENTS.md#owner-device-execution-budgets)
and keep suites/benchmarks in owner-operated CI.

Future models require fresh artifact, architecture, template, basis, dimensions
and supported-site review. Infrastructure reuse does not transfer a fitted edit
or its quality verdict.
