# Broker policy and development service

`src/broker/` owns authenticated text-chat admission, exact context counting,
bounded HTTP I/O and single-slot scheduling. Its Windows launcher owns the pinned
native Prism chat backend and a separate Qwen reference policy. The
[native Rust client](ui-architecture.md) uses the broker to start services.
`server-plan` prepares reference policy only. Daily-service security and
actual-model qualification remain pending.

The transport follows [RFC 9110](https://www.rfc-editor.org/rfc/rfc9110.html) and
[RFC 9112](https://www.rfc-editor.org/rfc/rfc9112.html) within the subset below.
Strict JSON visitors preserve duplicate/unknown-key rejection before constructing
the canonical request; permissive maps or enums can erase that evidence.
[Absolute deadlines](https://docs.rs/tokio/1.54.1/tokio/time/fn.timeout_at.html)
include expiry checks around immediately ready operations. Parser and runtime
selection rationale lives in the [dependency audit](dependency-audit.md).

## Public request contract

Only HTTP/1.1 origin-form `POST /v1/chat/completions` is accepted. Host must be
`127.0.0.1:<port>`; when supplied, Origin must be exactly
`http://127.0.0.1:<port>`. Native clients may omit Origin but still need the bearer
credential. Keys must contain exactly 64 lowercase hexadecimal ASCII characters.
Comparison uses `subtle`; keys and prompt-bearing types have no secret-bearing
Debug/Serialize diagnostics. Format checking does not establish key randomness
or access control.

Headers are validated before body allocation. Critical duplicates, forwarding
headers, transfer/content encodings, trailers, upgrades and Expect are rejected.
A single decimal Content-Length from 1 byte through 1 MiB must match the body.
Content-Type must be `application/json`, optionally with `; charset=utf-8`.
Policy-only callers must bound their own prior allocations.

Each `LocalChatService` owns one constant-space burst budget: eight authenticated
requests, refilled at one per monotonic second up to eight, independent of the
active/waiting gate. Check it after header authorization but before body intake
beyond the 16 KiB head buffer, separate allocation, JSON preparation or counting.
Invalid credentials spend nothing; authorized invalid bodies spend a request,
and rejection preserves fractional refill credit. There is no client-indexed map.

Exhaustion sends framed HTTP 429 `rate_limit_exceeded`, `Retry-After: 1`,
`Connection: close` and ordinary no-store headers, then immediately write-half-closes.
It drains only the remaining declared body with a fixed 4 KiB buffer under the
original intake deadline. Whole-request writers receive the complete error;
header-only clients may read error/FIN and close. Service admission stays reusable;
resend is explicit. Low-level policy/reception/supervisor callers must provide
service-wide admission ownership themselves.

| Bound | Limit |
| --- | --- |
| Parsed header names/values/separators; complete raw request/response head | 16 KiB each |
| Header values | 64 |
| Public body / complete canonical backend body | 1 MiB each |
| Messages | 128 |
| Completion tokens | 1–4096, default 4096 |
| Decoded backend response | 4 MiB |
| Exact-count response | 4 KiB |
| Authenticated burst / sustained request admission | 8 requests / 1 request per second |
| Header intake / complete intake | 5 seconds / 30 seconds from intake start |
| Connect / complete write operation | 5 seconds each |
| Queue wait | 30 seconds from acceptance |
| Total generation time | No automatic elapsed-time limit |

Operation deadlines are absolute and never refreshed by progress. An explicit
supervisor deadline can shorten them; ordinary service requests have no total
deadline. Expiry is checked around timed I/O and after bounded synchronous
parsing; it is not a preemptive CPU limit. Errors expose value-free categories.

## Text-chat admission

This strict local LLM JSON/SSE subset needs an adapter for generic clients that
send unsupported fields; it does not claim full OpenAI SDK compatibility:

```json
{
  "model": "bonsai",
  "messages": [{"role": "user", "content": "Draft a scene."}],
  "max_completion_tokens": 1024,
  "stream": true,
  "enable_thinking": false
}
```

| Field | Contract |
| --- | --- |
| `model` | Optional fixed `bonsai` alias for the already verified profile; stripped before backend serialization. Cannot select paths/models. |
| `stream` | Boolean, defaults true. |
| `enable_thinking` | Boolean, defaults false; controls the next response/every Extra effort pass. |
| `max_completion_tokens` | Reasoning-inclusive integer under the limits above. |
| `messages` | Optional first system message, then alternating user/assistant turns ending on user, avoiding pinned-runtime assistant prefill. |
| Message `content` | String or 1-128 text parts with exactly `type: "text"` and string `text`. Parts concatenate without separators before counting/generation. |
| Assistant `reasoning_content` | Optional string, preserved/countable even when thinking is off; omitted stays omitted. Rejected on user/system messages. |
| `daisyrose_scale` | Optional finite number from 0 to 2 when the broker has a verified DaisyRose adapter. Omission uses the configured scale. Zero disables the adapter's correction for that request. |
| `lora` | With verified extra adapters, an omitted list activates each explicitly launched extra slot at 1.0. A nonempty list selects extra slots by ID (1–3) and scale (0–2). Omitted extra slots in that list are inactive. Slot 0 uses the primary default unless overridden by ID or `daisyrose_scale`. |
| `residual_projection` | Optional object when the verified direction and runtime expose it. Requires finite `scale` from 0 to 2 and accepts `norm_preserving`, `layer_min` and `layer_max`. |
| `speculative` | Optional object on an owned native session launched with `--spec-type suffix`. Requires integer `n_max` from 0 to 8. Zero uses ordinary decode for that request, positive values cap suffix drafting at the smaller of the requested and launched widths, and omission uses the launched width. Logprob requests use ordinary decode. |

Null, wrong types, duplicate/unknown fields at every schema level, empty part
arrays and unknown part types reject. A DaisyRose scale maps to the pinned adapter
slot in identical canonical count/generation requests, without model restart.
Services without DaisyRose reject an explicit scale. The retired
`abliteration_scale` field fails request validation.
Fully received, authenticated schema rejections return framed HTTP 400
`invalid_chat_request` and preserve broker admission. Control-token rejections
use the separate code below.

Before counting/backend contact, caller content and assistant reasoning reject
33 exact control spellings, including role/turn, reasoning/tool and media/TTS
markers. The [original Swift inventory](../src/broker/tests/fixtures/swift-control-tokens.json)
binds their provenance to that tokenizer and its raw metadata digest. Exact
Bonsai 2.5 and NariQ tokenizer parity remains an open gate in [PLAN.md](../PLAN.md).
Validation follows
JSON decoding and part concatenation, covering escapes/split parts; it never
normalizes or strips text, and preserves literal lookalikes. This is a narrow
model-control boundary, not general natural-language prompt-injection protection.
The fixed framed HTTP 400 `input_control_tokens_rejected` with no-store headers
leaves the service ready without backend contact. The client restores the draft
without committing/replaying it. Control spellings already in committed assistant
content/reasoning require new or explicitly edited history.

Model selection, token-cap aliases, tools, media, other template or sampling
controls, undeclared adapter slots and timing overrides are
unsupported. URLs in strings stay plain text; the broker fetches no remote content.

The exported `MODEL_CAPABILITIES` contract declares legacy default capabilities;
`RequestPolicy::capabilities()` reports the selected session's context. Both declare
text input/output, the `bonsai` alias and completion bounds. This is a Rust contract, not a
discovery HTTP route. Native microphone transcription uses the separate
[Qwen3-ASR speech companion](../tools/canary-asr/README.md); its directory retains
the legacy Canary name. Audio bytes never enter this text-model broker. A
compatible verified vision projector and exact media token admission are required
before accepting image parts.

Input is rebuilt as immutable canonical backend JSON with one completion,
cache reuse disabled, EOS honored and the reference sampler: temperature 1,
top-p .95, top-k 20, min-p 0, presence/frequency penalties 0, repetition penalty 1.
An explicitly selected Vulkan worker can admit `top_k: 1` when its verified
native readiness payload advertises `supports_compact_top_k_one: true`.
That capability accepts only the single-candidate override with the canonical
sampler and reasoning settings. Ordinary requests keep the default sampler.
The `--vulkan-compact-sampled-top-k` and `--serial-hybrid-prefill` development
broker options admit the verified Prism v0.1.53 release commit
`31d60fab05d9806b117878c33920a5f99c8629cf` only when the compiled runtime lock
matches it. The v0.1.56 pin (`9628b2a`) and other unreviewed commits reject
both options. Review the source and bundle, check argument and authenticated
readiness controls and verify [serving access](adreno.md#backend-and-device-boundaries)
on the selected host before enabling either trial. The broker
requires the selected trial's active-only
`vulkan_compact_sampled_top_k: true` or `serial_hybrid_prefill: true` fact,
rejecting missing, unsolicited, conflicting or malformed facts. The sampled
Vulkan trial, once admitted, additionally requires the compact top-one fact,
excludes extra LoRAs and compacted FFN plans even from installed selections,
and permits explicit `top_k` values 1 through 20 without broadening other
sampler or reasoning overrides. The hybrid trial requires explicit composite
placement, sequential CPU prefill tiles, no suffix speculation and
`--no-mmproj`. Neither option is a new automatic profile or a native UI option.
The canonical body explicitly carries the selected `enable_thinking` boolean,
`reasoning_effort: "xhigh"` and `preserve_thinking: true` through
`chat_template_kwargs`. Counting and generation receive those same settings.
Supplied assistant reasoning history remains preserved when thinking is off.
The launcher retains effort `xhigh` and no separate reasoning cutoff
(`--reasoning-budget -1`); the total completion cap still includes reasoning and
does not promise that many visible prose tokens. See
[inference defaults and evidence](inference-defaults.md).
Public headers, credentials and original JSON are never forwarded.
The complete canonical body must also fit the backend's 1 MiB request cap.
Preparation rejects expansion past that cap before exact counting or a backend
connection; the fixed policy fields count toward the limit.

`check_head -> prepare -> admit` retains a pending request until a trusted counter
returns the exact rendered prompt length. The counter receives the canonical
bytes for the private `/v1/chat/completions/input_tokens` route; generation must
use those identical bytes and immutable model/runtime/template/thinking mode.
Positive counts and checked arithmetic must satisfy:

```text
rendered prompt tokens + requested completion tokens + 64 reserve <= selected context tokens
```

The owned launcher binds this capacity to the backend launch and exact readiness
identity; independently constructed policies retain their explicit default.
[Memory-selected context](swift-memory.md#memory-selected-serving-context) defines
selection, reserves and the pinned native runtime limitation.

The reserve is conservative policy, not a measured tokenizer-error allowance.
Bytes/characters are never treated as tokens. Counter errors or identity drift
must reject admission.

The private count route can also return the exact typed context rejection:
HTTP 413 with `{"error":{"code":"context_length_exceeded"}}`. The broker accepts
this classification only from its supplied owned counter stream, with strict
HTTP/1.1 framing, one JSON Content-Type, no Content-Encoding, and singleton
`Connection: close`, `Cache-Control: no-store` and `X-Content-Type-Options: nosniff`.
The complete body shares the count route's 4096-byte cap and original deadline;
duplicate/unknown JSON fields, unknown codes, malformed/truncated framing and
all other statuses remain failures. HTTP status alone never identifies context
exhaustion. Generation still requires HTTP 200 and cannot take this recovery path.
Untyped HTTP 400 responses and disconnects are not reclassified.

An exact `ContextLimit` rejection returns HTTP 413 before generation:
`{"error":{"code":"context_length_exceeded"}}`, `Content-Type: application/json`,
computed `Content-Length`, `Connection: close`, `Cache-Control: no-store` and
`X-Content-Type-Options: nosniff`. No prompt, key, counter payload or native diagnostic
is exposed. Admission remains ready for edits. A fully received, authenticated
request whose canonical backend representation exceeds the byte limit returns
HTTP 413 `request_body_too_large`; invalid chat schema or completion settings
return HTTP 400 `invalid_chat_request`. These use the same fixed JSON envelope
and headers, preserve readiness and never contact the backend.

Before response forwarding starts, counter connection/exchange failures return
HTTP 502 `backend_token_count_failed`; generation connection/header failures return
HTTP 502 `backend_generation_failed`. These fixed codes identify the failed stage,
without exposing upstream bytes or claiming a token, memory or runtime cause.
They require explicit model retry. Generation failure still closes admission
until owned-process cleanup completes. No error response is appended after
streaming starts; malformed headers, incomplete intake or unauthenticated
requests still close silently.

The broker retains the fixed stage (`token-count` or `generation`), typed
backend error category and elapsed stage milliseconds in `broker.stderr.log`
before sending a failure response. The generation stage covers connection,
request write and waiting for headers; it is not a prefill or decode measurement.
It records no upstream headers/body, prompt, credentials or native I/O message.
Expected context rejection is not recorded as a model failure. A category such
as `WireSyntax` alone does not establish whether the backend exited, timed out
or returned malformed data; the runtime's separate diagnostics supply that cause.

### Native client completion and recovery

The native SSE client accepts fragmented UTF-8 BOM, CR/LF/CRLF line endings and
UTF-8 charset media parameters. Success requires terminal `finish_reason`,
`[DONE]` and complete HTTP framing. `length` retains partial text with token-limit
status; unsupported terminal reasons, error events and incomplete completion reject.
The client requires JSON objects for streamed chunks, individual choices, deltas,
the sampled logprob entry, and both levels of a broker error reply. Positional
arrays in their place cannot publish text, complete a reply or authorize a resend.
Only bounded, fully framed HTTP 413/400/429 with their matching exact codes above
permit recovery without restarting the model; 429 also requires singleton
`Retry-After: 1`. On an exact pre-generation size or context rejection, the
native client can resubmit a shorter whole-turn history suffix with the same
current prompt and reply limit. Prior context is otherwise available in the
transcript within retention limits. If the current input cannot fit, the draft
remains editable and the broker stays ready. Schema and rate-limit rejections
restore the draft for explicit edit or resend. Rejected attempts never enter
committed history. Fully framed HTTP 502 responses accept only the
two matching stage codes and retain restart-required failure semantics. Unknown
codes, mismatched statuses, extra/duplicate JSON fields and incomplete framing
cannot authorize recovery. Other failures require backend teardown/retry.

## One-request receiver

`reception::receive_chat(stream, &policy, supervisor_deadline)` owns an
`AsyncRead + Unpin + 'static` stream. Its bounded head buffer preserves duplicate
headers and checks raw method/target before URI normalization. HTTP requires CRLF
and no leading blank lines.

Head validation precedes body allocation/intake. Early EOF or buffered bytes past
Content-Length reject; later surplus is discarded on close or caught by the
supervisor. Success returns the stream and `PendingChat` via
`ReceivedChat::into_parts()` without waiting for EOF. Errors/cancellation drop the
stream. Each connection supports one response, then close.

## Private backend HTTP exchange and exact counts

`backend::BackendPolicy::new(port, key)` fixes one numeric-loopback port and
private key. The supervisor must supply a separate random protected backend
credential; this policy alone cannot prove endpoint identity or distinctness.

`backend::count_and_admit(stream, pending_chat, &policy, deadline)` sends the
canonical bytes to `/v1/chat/completions/input_tokens`. It requires HTTP 200 JSON
with exactly positive integer `input_tokens` and string
`object: "response.input_tokens"`. Missing, duplicate, unknown, null, wrong-type
or alternate root/tag shapes reject. The count connection closes before return;
the original canonical allocation is retained for generation.

`backend::request_chat(stream, &admitted_chat, &policy, deadline)` sends those
identical bytes to `/v1/chat/completions`. Both functions rebuild Host,
Authorization, Content-Type, Content-Length, `Accept-Encoding: identity` and
`Connection: close`; caller routes, URLs and headers cannot override them.
There are no redirects or retries. One five-second deadline covers the whole
request write/flush. Exact counting and generation response headers/body have no
elapsed-time limit in ordinary service; a supplied request deadline still bounds
lower-level exchanges. Disconnect and shutdown cancel pending work.

Response parsing requires strict CRLF HTTP/1.1, status 200 and one matching
Content-Type. Content-Encoding, Trailer and Upgrade are rejected. Exactly one
decimal Content-Length or singleton exact `chunked` Transfer-Encoding is
required, including empty bodies. Interim, close-delimited or ambiguously framed
responses are unsupported. Coalesced body bytes remain in the buffered reader.

`BackendBody` implements `AsyncRead`, enforcing decoded-byte limits and any
supplied deadline, 32-byte chunk-size lines including CRLF and 64 KiB cumulative
chunk metadata.
Chunk extensions/trailers are rejected; the pinned server emits neither.
Immediately ready metadata work yields after bounded steps. Short bodies,
malformed delimiters or incomplete termination return sticky I/O errors and
drop the stream after any already-yielded payload. Oversized SSE framing lets
the decoder yield the full permitted prefix before reporting overflow and
closing the stream without waiting for advertised surplus. Framed completion
does not wait for socket EOF; surplus is discarded and the connection is never
reused.

## One-response writer

`response::send_chat_response(client, backend_response, &admitted_chat, deadline)`
owns a client writer and backend response. Its body must already decode HTTP
framing and report incomplete framing as read errors; a raw backend socket is
not valid input. The backend adapter above supplies this contract.

Before writing, the adapter requires status 200, one Content-Type matching the
admitted `stream` flag and no Content-Encoding. Accepted types are
`application/json` or `text/event-stream`, optionally with `; charset=utf-8`,
case-insensitively. Downstream headers are rebuilt with `Connection: close`,
`Cache-Control: no-store`, `X-Content-Type-Options: nosniff`, fixed media type and
computed framing. No upstream cookie, redirect, credential or CORS policy passes
through.

JSON is buffered within 4 MiB, checked for UTF-8/object syntax, then sent unchanged
with computed Content-Length. Invalid JSON fails before client writes; this does
not validate completion schema or duplicate response keys. SSE forwards unchanged
bytes from an 8 KiB buffer as flushed HTTP chunks, without retaining the stream
or interpreting events. At the limit, one extra read distinguishes exact-limit
EOF from surplus; excess payload is never forwarded.

Only clean decoded EOF permits the HTTP zero chunk. Backend errors, excess bytes
or observed expiry abandon streaming without inventing `[DONE]`. Final write,
flush or shutdown can fail after a terminator reached the peer. HTTP completion
does not establish successful generation: SSE can contain an error event.
Clients must interpret completion/errors and render model text safely.

Backend reads observe any supplied request deadline, with no elapsed-time limit
in ordinary service. Each complete client operation (headers, one chunk, or final
flush/shutdown) has at most five seconds; partial writes do not restart it. JSON's
whole write shares one such deadline. Errors can follow partial output, so close
without appending a second response. Shutdown runs only on success. Cancellation
drops both endpoints.

## Development orchestration and loopback transport

`scheduler::RequestGate::new(max_waiting)` permits one active operation and zero
through eight waiting reservations. `reserve()` acquires capacity before socket
acceptance/body allocation. `Reservation::enter` waits fairly under an absolute
deadline; FIFO begins at first polling, not reservation creation. Dropping queued
futures, reservations or active guards releases permits. `close()` permanently
refuses admission and wakes waiters; the active guard alone does not cancel work.

`supervisor::serve_chat` owns one client stream and runs reception, exact counting,
admission, generation and forwarding with the same connector/canonical body.
Rejected counts never start generation. Its `RequestDeadline` can carry a caller's
absolute deadline or omit a total deadline; it adds no fixed request-time cap.
It supports local/non-Send streams and spawns no task.
After intake, a one-byte client read races the backend pipeline. EOF, read error
or extra input wins ties and drops both endpoints. TCP half-close counts as
abandonment: clients must keep their sending side open until response completion.
This rejects pipelining but cannot detect unreachable peers before TCP reports
failure. There is no second response or automatic retry.

`transport::LoopbackBackend` connects only to fixed `127.0.0.1`, without DNS,
redirects or retry. A private HTTP key authenticates requests to the server;
it does not authenticate that server's process/model identity.

`service::LocalChatService::bind(frontend_port, frontend_key, backend_port,
backend_key, max_waiting)` validates distinct ports/keys before opening numeric
IPv4 loopback. Frontend zero permits OS assignment; other ports must be
unprivileged. Windows binding requests
[`SO_EXCLUSIVEADDRUSE`](https://learn.microsoft.com/en-us/windows/win32/winsock/using-so-reuseaddr-and-so-exclusiveaddruse). `accept()` reserves
capacity before accepting; pending accepts and unpolled returned handles count.
The OS backlog is separate. Full capacity returns immediately, so callers must
avoid busy retry loops.

`AcceptedChat::serve()` allows a thirty-second queue wait from acceptance, then
serves without a total elapsed-time limit. During `Reservation::enter(queue_deadline)`
(screening item **#8**), `AcceptedChat::serve` races `service.gate.closed()` and
non-consuming client EOF/error detection via `stream.poll_peek` (stopping further peeks
once request bytes arrive so polling stays edge-driven until wait completion). Shutdown
races accepting/active work (`serve_chat_inner` inherits `service.gate.closed()` around
`receive_admitted`) and wakes queued entries. `close()` retains the listener until service
drop. Async cleanup still requires polling; dropping operations closes sockets/releases
permits directly. Deterministic 864-interleaving schedule exploration in
`src/broker/tests/integration/scheduler_simulation.rs` covers `RequestGate` admission, queued
disconnect/drop, `GenerationAttempt` abort latching and late orphan probes without
requiring external concurrency crates; compiled CI acceptance remains pending.

Once generation connection is attempted, failed delivery, disconnect, expiry or
external cancellation permanently closes admission before releasing the active
permit by default. Clean framed completion disarms the latch. When the caller
explicitly enables `LocalChatService::enable_reset_on_cancel` (via
`--reset-on-cancel` on reviewed native Prism releases), a client disconnect,
delivery failure or client-write timeout during generation drops the generation
socket and issues an authenticated private `POST /reset` while still holding the active permit; only
a framed `200 OK` `{"status":"ok"}` acknowledgement disarms the latch before any
queued or subsequent turn is admitted. Any failed `/reset`, non-client backend
error or external service cancellation still closes admission permanently.
Failures before generation do not latch it.

Receiver/backend/response APIs create no listener, task or process. Owned
`'static` streams must close on Drop; the lifetime bound cannot prove that.
Backend exchange requires `AsyncRead + AsyncWrite + Unpin`; timed APIs require
Tokio's time driver. The supervisor supplies disconnect monitoring unavailable
to a write-only response adapter.

## Executable runner and key files

`runtime::run` polls at most the service capacity of owned request futures;
it spawns no detached tasks and prioritizes shutdown over acceptance. Ctrl-C,
signal/accept failure or the generation latch closes admission and drains work.
Runner drop closes outstanding sockets. It cannot terminate an externally
supplied backend or acknowledge its model cancellation.

External-backend mode requires `--development --allow-unverified-key-files` and
absolute key paths. Keys cannot be passed as values or environment variables.
Files must be regular, free of reparse components and exactly 64 lowercase-hex
bytes without a newline. Windows read-only/share-read handles remain open to
deny write/delete opens. ACLs and ancestor ownership are explicitly unverified.
Routine output contains the numeric endpoint and value-free status, never keys,
prompts, arguments or raw I/O errors.

The Rust `credentials` command creates a fresh random directory with distinct
random keys under an existing owner-controlled external local parent. Protected
owner/LocalSystem ACLs exist before secret writes and are verified. Existing
objects are never reused. It returns paths only. Same-user/admin access and
parent-owner replacement remain
outside its assurance. Partial directories remain for inspection.
See [commands](development-guide.md#explicit-development-broker).

## Owned Windows development launcher

`--launch-development` with exactly one of `--require-native-sandbox` or
`--allow-unisolated-backend` selects `launcher::LaunchConfig`.
Only compiled-in pins and fixed arguments are accepted; reject arbitrary
executables, models, profile JSON and overrides. A direct broker command defaults
to the separate Qwen `reference-cpu` development policy. `server-plan` for that
reference remains launch-disabled. Use `--profile native-chat` for the native
application. The historical
`swift-pq2-assessment` alias selects `native-chat`.

| Launcher option | Boundary |
| --- | --- |
| Model weights | `native-chat` selects Bonsai 2.5 PQ2/PTQ1 by cache and memory unless `--bonsai-2-5 pq2\|ptq1` or `--nariq 2.5bpw\|3.0bpw\|2.0bpw` pins a variant. |
| Engine | `native-chat` runs pinned native Prism and accepts `--native-engine` as confirmation. `--publisher-engine` is accepted only as confirmation on the independent Qwen `reference-cpu` profile. |
| `--native-row-workers 1\|4\|8\|12` | Native chat defaults to eight on Snapdragon X1/X2 and four when the host family is unknown (overridable via `--cpu-family x1\|x2`). Readiness must match the selected budget. |
| `--daisyrose-lora`, `--no-daisyrose-lora` | Require a specified adapter or disable discovery. On matching PQ2, the verified locked DaisyRose inherits scale 1.0 from either the SHA-keyed cache, the data directory's `adapters/daisyrose-npu-r16-drw1.gguf`, or an explicit path. An explicitly selected custom adapter starts at 1.0 after structural verification. Use `daisyrose_scale: 0` for the loaded-zero control. |
| `--reset-on-cancel` | Opt-in in-place `POST /reset` recovery after client disconnects or failed client writes during generation on reviewed native Prism releases. Direct broker launches close admission on abandoned generation when the option is omitted. |
| `--require-broker-pipe` | Require offline anonymous `(stdin, stdout)` pipe transport with `--require-native-sandbox` and `native-chat`. Uses frontend-only credentials, authenticated `SB2PIPE1`/`SB2OKAY1` framing, read-only `KIND_VERIFIED_SECTION` inheritance, authenticated readiness, optional `KIND_RESET` recovery, and `64 MiB` / `1_024`-entry private storage monitoring. |
| `--check-only` | Verify policy/artifacts and report admission without credentials or a process. |

[Runtime selection](development-guide.md#runtime-selection) lists app options.
Selection establishes no real-model qualification. Inherited
LLAMA/LLAMACPP/GGML/AIP/MTMD and model-endpoint/token overrides reject;
Windows/profile environment variables are preserved.

`artifacts::VerifiedArtifacts` verifies complete model/ZIP size/hash, safe archive
paths/expansion, exact installed runtime contents and ARM64 PE images. Retained
Windows handles deny write/delete access to artifacts and ancestors during use.
When selected, the adapter's pinned size/SHA-256 is also verified and its handle
retained through backend shutdown. Missing or altered explicitly requested files
fail startup. Failed auto-discovery leaves the standalone base available.
Artifact verification attests neither source-to-binary builds nor restricted execution.

Safe broker code delegates Win32 ownership to `bonsai-windows-process` and protected
keys to `bonsai-windows-credentials`. Fresh protected evidence holds two keys (or
only `frontend.key` when a frontend-only broker-pipe session avoids writing
`backend.key` on disk; `startup-diagnostics` treats a missing `backend.key` as
optional while still rejecting malformed, oversized or reparse `backend.key`
files) and stdout/stderr. Reference admission is 22 GiB available / 18 GiB service.
Native chat uses the [memory-selected launch budget](swift-memory.md#memory-selected-serving-context).
Historical fixed-8K qualification controls use 15.5 / 11.5 GiB. Both retain a
4 GiB physical reserve. Batch/microbatch is 256/128 for reference and 128/64 for
native chat. Suspended creation applies kill-on-close Job,
commit/process-one/no-breakaway bounds and standard-handle attributes before
execution; Job handles are noninheritable. The external evidence directory is cwd.
See [Windows ownership and storage](sandboxing.md) for retained-handle, identity
and containment contracts.

The frontend opens only after the native worker passes bounded health and
`/v1/models` readiness within the ten-minute startup deadline. Readiness
authenticates native `/health` and requires `/v1/models` to reject a missing key
and accept the generated key. The independent Qwen reference has public
`/health` and retains authenticated model readiness. TCP readiness, count and generation check that the
listener PID matches the owned process. Probes have bounded headers/body,
strict framing and short absolute I/O deadlines. Pipe readiness and subsequent
probes share the startup deadline. The clock starts before the first worker
attempt, after artifact verification and credential setup. Memory recovery
attempts use the time remaining on that clock. A generic backend failure can
trigger a memory retry only when the stopped child's stderr fits in 64 KiB
and contains a single complete, well-formed memory failure marker. Process creation checks for
Stop and remaining time after synchronous launch admission. Stop wins if it
arrives during the final readiness poll. Readiness at expiry is rejected.
A duplicate ready frame or either pipe worker failing permanently revokes
readiness, including when the final model response is already buffered. Same-user/admin
interference remains outside this development assurance.

Startup and serving monitor process exit, private bytes, working set and the
4 GiB physical reserve; serving also checks listener ownership. Guard failure
closes admission/drains sockets. Every serving exit kills the whole owned Job
and waits up to ten seconds for emptiness. Startup failure, owner drop and abrupt
broker death also kill it. There is no automatic restart or public reset route.
Commit limits do not cover
all resident file-backed mappings, so the physical watchdog remains necessary.

Data/evidence parents must exist outside Git on local storage with no reparse
components. Evidence and credentials remain retained; never share either key or
the whole directory. CPU/LoRA checks use the packaged Rust maintenance tool and
same Windows process boundary, with their separate fixed arguments/pins.

The UI requires [native containment](sandboxing.md); direct development has an
explicit opt-out. Sandboxing defines file grants, private/OS temp, atomic Job
ownership and coarse host-loopback limits. Synthetic stream checks do not qualify
broker-only/same-user isolation, actual-model behavior, quality or performance.
See [launch commands](development-guide.md#owned-windows-development-backend) and
[validation](validation.md). Cargo owns dependency/toolchain pins; main-only
Foundation CI owns full suites.
