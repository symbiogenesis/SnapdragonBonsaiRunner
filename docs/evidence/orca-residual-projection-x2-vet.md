# Orca Runtime Residual Projection X2 Vetting

This note records bounded owner-device Snapdragon X2 trials and implementation status for Orca runtime output-space projection (`y' = y - alpha * (y · d) * d`, optional exact L2 norm preservation) layered cleanly atop `Ternary-Bonsai-2.5-27B-PQ2_0` and stackable `DaisyRose` (`MultiRankAdapter`) without modifying stored weights.

## Pinned Direction Artifact and Landed Commits

- **Direction lock ([`config/swift-lora.direction.json`](../../config/swift-lora.direction.json)):** `Continuum-AI-Corp/OrcaBonsai-27B-Uncensored`, revision `703028bb7fba03496e796b144839b161cf0f5409`, `directions/refusal_dir_fp32.bin`, `20,480` bytes (`5120` F32 values), SHA-256 `06ab5afef2529d9302748507c85913d55dff53b7b739ccc98d8db7716ebd36b2`, Apache-2.0.
- **`..\prism-inference` `main` commits:** `db44696`, `d1caff3`, `6684db1`, `8be54ed` (CPU + Adreno Vulkan runtime residual projection kernels, graph identity `:residual-proj-v1:`, `swift_model_check` arms, `prism-inference-server` `--residual-direction` and per-request `residual_projection` support).
- **`SnapdragonBonsaiRunner` `main` commits:**
  - `ac7c7d01`: `bonsai-cpu-policy::residual_projection` + `config/swift-lora.direction.json` `runtimeProjection` policy.
  - `91434805`: `bonsai-broker` identity/models/readiness/CLI policy + `v0.1.41` CLI guard (requires `v0.1.42+`).
  - `59474d44`: `bonsai-tools` `residual-direction` provisioning, `--residual-direction` / `--no-residual-direction` chat launch flags, and `Start-Chat.ps1` forwarding.
  - `6cad9fc1`: `bonsai-chat` native `egui` Settings controls, readiness parsing, workspace persistence, and request serialization.

## Trial #1 — Bounded X2 Parity, Layer Probe, and Rollback (`<= 240 s` budget)

- **Timing, power, and cleanup:** `50.632 s` total elapsed (`startedUtc: 2026-11-29T08:58:33.2173019Z`, `budgetSeconds: 240`, prebuilt `swift_model_check.exe`), `GetSystemPowerStatus` recorded `acOnline: true`, `batterySaverOn: false`, `batteryLifePercent: 17 -> 18` at trial and arm boundaries (endpoint observations only; uninterrupted mid-run power stability unproven). `lingeringProcessCount: 0`.

| Arm | Check | Elapsed (s) | Power (`before -> after`) | Outcome / Key Measurements |
| --- | --- | ---: | --- | --- |
| `arm1_bit_exact_zero` | `0.0` scale vs base forward | `25.650` | AC `17% -> 18%` | **Passed:** `8/8` logit SHA-256 digests bit-exact, `maxAbsDiff = 0.0`, greedy tokens `[6253, 220, 4, 5, 9, 24218, 11, 198]` |
| `arm2_direction_probe` | 64-layer cosine probe | `32.184` | AC `18% -> 18%` | **Passed:** `embedding = 0.002386486856266856`, early bump L6 `0.017385`, trough L12–L29 `0.000116..0.006187`, late peak L58 `0.022814` (top 5: L58 `0.022814`, L56 `0.021738`, L61 `0.021542`, L63 `0.020689`, L62 `0.020689`) |
| `arm3_rollback_np` | `:1.0:np` rollback | `44.936` | AC `18% -> 18%` | **Passed:** `status: "passed"`, `cancelledProvisionalToken: 4`, `continuationToken: 4` |

- **Trial #1 Arm 4 stop:** The HTTP server arm inside Trial #1 failed with `HTTP 400` (`"private request rejected"`) due to a two-step `/v1/chat/completions/input_tokens` protocol bug in the scratch validation driver, corrected before Trial #2.

## Trial #2 — Arm 4 Bounded HTTP Probe (`<= 270 s` budget — No-Go / Environment Block)

- **Timing, power, and cleanup:** `2.426 s` elapsed (`startedUtc: 2026-11-29T09:06:53.4980513Z`, `budgetSeconds: 270`), `acOnline: true`, `batterySaverOn: false`, `batteryLifePercent: 22 -> 22`, `lingeringProcessCount: 0`.
- **Outcome (Startup Memory Block):** Exited cleanly at startup memory admission with `private-inference-startup-failed stage=memory errorKind=Other osCode=none`: `GlobalMemoryStatusEx` reported `AvailPhysBytes = 12,021,469,184` (`11.2 GiB`) while `vmmemWSL` held `14,133 MiB`.

## Default Policy & Remaining Gates

- `config/swift-lora.direction.json` keeps `defaultEnabled: false` and `defaultEnabledNariq: false` (opt-in with `defaultScaleTenths: 10`, `defaultNormPreserving: true`, `scaleRange: [0, 2]`).
- At the time of these trials, Runner pinned Prism `v0.1.41`. The broker rejects `--residual-direction` against `< 0.1.42` (`supports_residual_projection_cli()`). The current pin to Prism `v0.1.47` satisfies that version prerequisite. [Runtime lock](../../config/prism-inference.lock.json)
- Any new default-promotion evaluation needs a separately declared bounded workload. The proposed X2 evaluation of `Bonsai 2.5 + DaisyRose r16 @ 1.0 + Orca 1.0 np` requires AC power and at least `16 GiB` of free host RAM. Require independent blind qualification for each selected Bonsai 2.5 and NariQ profile. [Remaining qualification](../../PLAN.md#direct-lora-weight-editing)
