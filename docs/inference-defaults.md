# Inference defaults and quality evidence

Chat uses the verified template and the [pinned Rust Prism runtime](../config/prism-inference.lock.json)
with thinking off by default. [Bonsai 2.5 selection](model-selection.md#default-native-model-representations)
picks PQ2 or PTQ1 by cached weights and memory. On PQ2, Chat prepares the
[quarter-density DaisyRose edit](chat-packages.md#local-weight-edits) at
scale `1.0` from a verified local `daisyrose-npu-r16-drw1.gguf`. Place the
original in the data directory's `adapters` folder. The SHA-keyed cache takes
precedence when both copies exist. Use `--daisyrose-lora PATH` with the
original file to select it at the same scale.
Use `--no-daisyrose-lora` for standalone PQ2 or set `daisyrose_scale` to zero
for a single request. Chat uses eight CPU row workers on X1 and
X2, and four when the host family is unknown. Automatic placement attempts
[X2 NPU acceleration](hexagon.md) and retains CPU execution if initialization
is unavailable.

A [locally activated weight stack](chat-packages.md#local-weight-edits)
takes precedence over adapter discovery for its base and pinned runtime.
The selection applies to new launches. Explicit adapter, FFN and steering
options bypass it as a unit. Saved conversation scales can override the
starting strengths. In **Settings → Response → Advanced response controls**,
choose **Use loaded defaults** to restore those strengths.

App-owned transcription uses the mixed decoder with rank-one recovery
when setup succeeds and falls back to the verified Q8_0 recognizer if the
donor is unavailable or generation fails. Q8_0 read aloud uses the VoiceDesign
edit. Each has a separate rollback in **Settings → Voice → Speech models**.
Apply changes while audio is idle.

These defaults are not qualified as optimal for laptop use or creative writing.
Actual-model, performance, full-context/output, quality, isolation and installation
acceptance remain pending.

## Applied defaults

| Setting | Default | Reason |
| --- | --- | --- |
| Template | Verified embedded Jinja template | Preserve the model's trained role, turn and reasoning format |
| Thinking / effort | Disabled; `xhigh` when enabled | Chat defaults to off; Settings → Response can enable thinking for the next response |
| Separate thinking budget | `-1` (no extra cutoff) | Avoid forcing an early reasoning exit; total generation and context caps still apply |
| Sampler | Temperature **1**, top-p **0.95**, top-k **20**, min-p **0** | Matches Swift's published evaluation configuration and Qwen's thinking guidance |
| Penalties | Repetition **1**, presence **0**, frequency **0** | No additional repetition/logit correction by default |
| Added system prompt | Native app instructions for requested SVG output | The broker preserves the system text supplied by each client |
| Standard generation harness | One completion, EOS honored | No automatic critique/rewrite, forced extra thinking, majority voting or best-of-N; the app's opt-in Extra effort runs separate passes |
| Assistant history | Preserve supplied `reasoning_content` with `preserve_thinking: true` | Both verified templates support replaying prior assistant reasoning |
| Attention / recurrent state | K4/V4 (`rsq4kvf` scale–code co-optimized default) with F32 recurrent/convolution state | Measured quality and memory qualification remain pending. Explicit `rsq4` and `f16` remain available. |
| Context handling | Exact rendered token count; reject overflow | Preserve supplied history rather than silently shifting or truncating it |
| RoPE | Model metadata, no override | Context extension can change short-context behavior |
| Prompt tiles, cache reuse & speculation | The desktop launcher uses 16-token tiles, `wy-f32`, `prompt-end-and-latest` (2 branch checkpoints when CoW RAM admits), `hexagon-poll-ms 2` on `auto`/`composite`, and `v0.1.50`-gated `suffix` (`draft-max 4`) alongside `mmproj` when memory admits both | Direct broker launches select tiles and reuse explicitly. On pins through `0.1.49`, explicit suffix speculation requires non-`wy-f32` prefill and disables the projector. The [runtime contract](native-rust-engine.md#bonsai-cpu-supported-subset) describes resource and qualification requirements. |

The separate Qwen reference checks and server plan pass sampler/reasoning
arguments explicitly. The reference completion renderer's single-turn check uses
the template's thinking-on/`xhigh` defaults. Native chat requests apply the
settings selected for the request.

For exact counting and generation, the broker uses the identical canonical body with
`chat_template_kwargs`, including selected `enable_thinking` (default false),
`reasoning_effort` (default `xhigh`) and `preserve_thinking: true`. The broker
preserves user and optional system text. Clients must retain and supply
assistant-only `reasoning_content` alongside answers. Both consume context.

The historical [paired LoRA qualification](swift-lora.md#fixed-acceptance-contract)
uses separate greedy/template controls. Native Rust token-level reference also defaults to greedy
with explicit seeded sampling; its SplitMix64 contract proves no Prism RNG parity
and is not the chat backend.

## Experimental extra effort mode

The [native UI](ui-architecture.md) defaults to **Standard**. Opt-in **Extra effort (experimental)**
is a Rust client workflow with no new broker option, following
[GVS5H's scoped calls/working notes](https://github.com/slee-persis/GVS5H/blob/master/codebase/v2-current/escalation/multiagent.py):

1. Plan around user constraints and distinct approaches.
2. Draft from the original task, relevant sources and plan.
3. Review against original constraints and revise, retaining the draft for comparison.

The same model makes at most three sequential calls, each with a fresh context containing
the original task and relevant state. User instructions and approved facts stay authoritative;
generated notes/references are data. There are no autonomous tools or open-ended manager loop.

Each call retains sampler/template/exact admission at the model launch's reported
memory-selected context capacity. Reasoning-inclusive caps are 512/1,024/2,048/4,096
(default 4,096), with the broker's 64-token margin. Smaller caps leave more
prompt room but can stop reasoning before an answer. Count included plan/draft text; reject
overflow rather than dropping history or raising limits. Shared cancellation covers all
stages, with progress labels and no elapsed generation-time limit. Retain failed/incomplete
stages; truncated revisions neither replace complete drafts nor become finished answers.

Focused checks cover single-call defaults, stage order, bounds, cancellation and draft retention.
The experimental option has no qualified quality or speed gain. GVS5H coding results and
Bonsai creative quality require separate evidence. Promotion retains service/security gates and
CI-only benchmarks. For alternative multi-pass scaling after current 3-stage checks,
[DeepConf](research-register.md#decoding-samplers-and-test-time-scaling) (confidence-gated early trace
stopping/consensus, with offline tracker helpers in `tools/bonsai/src/calibration_metrics.rs` pending
Prism SSE logprob streaming) and [Recursive Self-Aggregation (RSA)](research-register.md#decoding-samplers-and-test-time-scaling)
(iterative multi-draft synthesis for open-ended prose and planning) remain opt-in conditional evaluation arms.

## What the benchmarks establish

Original Swift's published evaluation configuration motivates the sampler
baseline. Current-model sampler, effort and creative-quality checks remain open.

[Qwen guidance](https://huggingface.co/Qwen/Qwen3.8-27B#best-practices) supports the thinking sampler,
warns stronger presence penalties can hurt, and separately defines non-thinking settings.
Both exact GGUF templates (SHA-256 checked against committed metadata) accept `xhigh`/`medium`/`low`,
default to `xhigh`, and support `preserve_thinking`. Pinning effort is not evidence of a gain.
Clients must retain reasoning for replay; the two sampler modes stay separate.

Custom system prompt effects on current models remain unqualified.
[Persona](https://aclanthology.org/2025.emnlp-main.1364/) and
[self-correction](https://arxiv.org/abs/2310.01798) experiments show irrelevant personas or revision
without external feedback can hurt; neither supports mandatory expert personas/rewrite loops.
Supply relevant references, audience, voice and constraints; request useful revisions.

[KIVI](https://arxiv.org/abs/2402.02750) validates a specific asymmetric cache method on tested
models, not arbitrary Q4/Q8 Bonsai caches. The owner selects the native
[TurboQuant-inspired K4/V4 default](quantized-kv.md) for development without
claiming completed quality or device qualification. FP16 (512 MiB at 8K) remains
the explicit comparison/recovery option.
Prefix reuse saves computation, not added knowledge/reasoning.

## Capacity and execution limits

Native chat selects context from available memory under the
[memory-selected context policy](swift-memory.md#memory-selected-serving-context).
It caps completions at **4,096 tokens**, including reasoning. The requested reply
and 64-token template reserve must fit alongside the canonical prompt and its
byte limits. Historical qualification packets retain their original fixed context
and output bounds.

Truncation can precede an answer and cannot count as a complete or benchmark-equivalent
result. Larger allocated context does not establish usable capacity, accuracy or
long-range quality. Preserve native RoPE and qualify each cache/window combination,
full-state recovery and resources before making such claims. Offload, thread,
batch and prefix-reuse choices need their own backend/device evidence.

[DaisyRose qualification](daisyrose-composition.md) evaluates complete answers,
quality, runtime cost and state separately. Representations, accelerators and
daily service retain independent acceptance gates.

## Output-budget experiments

Length prediction, guided sampling, trained budget controls and multiple-candidate
selection change work or answer distribution. They are separate from faster
kernels, remain unqualified on current Bonsai models and need compatible artifacts
where applicable.

- **Native reasoning effort and budget.** When the pinned service reports
  cognitive controls, the broker accepts `low`/`medium`/`xhigh` effort and a
  positive request budget. Omission retains `xhigh` and the runtime's
  unrestricted reasoning setting within the reply cap. Forced termination and
  answer quality retain separate held-out `U6` gates.
- **`TempQuant` sampler calibration (`arXiv:2611.22128`):** Offline pure-Rust `temperature`/`top_p`
  recalibration against BF16 teacher logits is implemented in `tools/bonsai/src/calibration_metrics.rs`
  (`fit_tempquant_temperature`, `fit_tempquant_top_p`) to compensate low-bit ternary logit warming,
  keeping the default `T=1`, `top_p=0.95`, `top_k=20` sampler pending `U6` review.
- **Anti-slop decode suppression:** Optional decode-time cliché n-gram downweighting
  ([`Qwen3.8-27B-antislop`](research-register.md#decoding-samplers-and-test-time-scaling)) stays
  opt-in and unqualified under `U6`, preserving zero default penalties.

Charge predictor work, extra prefills, failed attempts and revision work to
useful completed-answer time under the [measurement protocol](performance-expectations.md#measurement-and-comparison).
Preserve selected Thinking/Extra effort, exact reservations, cancellation and
truthful truncation.
