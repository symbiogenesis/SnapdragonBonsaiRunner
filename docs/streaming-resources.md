# Bounded streaming work and response storage

Runner bounds work and storage from model output through local HTTP to native
presentation. These contracts preserve model/sampler numerics and speech PCM
conversion. Limits include JSON escaping and protocol framing where stated.

## Unicode boundaries

Wire/storage limits count bytes; editor and synthesis character limits count
Unicode scalar values. Neither unit counts user-perceived grapheme clusters.
Source offsets, message Copy and model input retain their original spelling;
normalization and full case folding are not implicit preprocessing. Find uses
the scalar lowercase matching described below. Changing that behavior requires
an explicit matching contract and source-offset mapping. See
[UAX #29](https://www.unicode.org/reports/tr29/) for grapheme boundaries and
[UAX #15](https://www.unicode.org/reports/tr15/) for normalization semantics.
Native IME, bidirectional editing and accessibility retain their separate
[qualification gates](ui-architecture.md#review-and-validation).

HTTP media types and multipart field syntax accept only ASCII space/tab around
tokens, following [RFC 9110 whitespace](https://www.rfc-editor.org/rfc/rfc9110.html#section-5.6.3).
Payload text and supported Unicode filenames retain their exact contents.
Each complete SSE data payload must be valid UTF-8, including ignored JSON fields,
before publishing any delta; network fragments may split encoded scalars.
Unescaped JSON strings still borrow the validated event storage.

ASR classification uses its pinned Unicode table, with a compile-time ASCII
cache derived from that same table. Token decoding joins raw bytes before UTF-8
validation and bounds reservations by remaining decoded-byte capacity. Host Rust
Unicode upgrades do not redefine either model tokenizer. Windows native values
remain lossless `OsString`/UTF-16 at OS boundaries; a Unicode-only receipt cannot
substitute replacement characters into an identity. See Rust's
[lossless Windows conversion](https://doc.rust-lang.org/std/os/windows/ffi/trait.OsStringExt.html#tymethod.from_wide).

## Broker HTTP storage

| Boundary | Storage and work contract |
| --- | --- |
| Authorized request intake | Small requests keep coalesced bodies in the fixed 16 KiB header allocation. Larger requests compact only the received payload prefix, reuse the allocation and reserve fallibly to Content-Length, capped at 1 MiB. Reads fill uninitialized final spare capacity, avoiding a separately zeroed whole-body allocation. Read limits exclude trailing requests even when capacity exceeds Content-Length. Authorization, framing, deadlines and cancellation precede backend work. |
| Canonical requests | A bounded writer rejects the first write exceeding 1 MiB and caps requested vector growth there. Counting and generation use identical bytes. Generation releases them after the complete write/flush, before reading response headers. |
| Broker-pipe uploads | Each producer poll frames up to 65,500 payload bytes into one 64 KiB pooled packet. The largest packet carries three 16 KiB payloads and a short fourth frame. A standalone packet goes directly to the writer. Adjacent packets can share a 64 KiB write. Queue admission counts data frames, capped at 64 before the writer drains them. Used buffers are scrubbed before reuse, and the shared free list retains at most 512 KiB. |
| Broker-pipe replies | Appends received payload bytes from the reader's scrubbed scratch into empty pooled packets without first zero-filling their payload range. The reader consumes exactly one declared payload, enqueues only complete frames and scrubs any partial packet before recycling on error. |
| Backend response headers | Parses complete headers directly from the existing 8 KiB reader buffer. Fragmented headers use a separate bounded 16 KiB accumulation buffer. Both paths consume only the first header ending and leave coalesced payload in the reader. |
| Backend payload intake | Reads into the caller's final storage when staging is empty, at least 8 KiB remains in the destination and that space fits the current Content-Length/chunk payload. Coalesced prefixes and framing tails use buffered reads; chunk endings never enter payload. Direct reads enforce the same empty-read, truncation, sticky-failure and absolute-deadline rules. |
| SSE forwarding | The decoded body implements both direct reads and borrowed buffered payload access with shared framing, byte accounting and sticky errors. Vectored clients can forward full 8 KiB spans directly from reader storage with fixed chunk framing. Partial writes share one deadline. Small spans and non-vectored clients retain an 8 KiB contiguous frame, combining only immediately ready payload, at most 32 reads per group. A pending read immediately releases the prefix. The broker forwards the last admitted bytes before probing for overflow. A surplus byte still fails completion. |
| Buffered JSON responses | Reads into uninitialized final-vector spare capacity using fallible geometric reservations capped at 4 MiB, at most 8 KiB per read. A separate one-byte probe detects overflow at the cap. Complete HTTP framing, UTF-8 and JSON-object validation precede client writes. |

## Native chat and transcript

| Boundary | Storage and work contract |
| --- | --- |
| HTTP decoding | Lends available payload from the 8 KiB reader allocation, consuming it on the next call after parser borrows end. Does not wait to fill the buffer or finish an HTTP chunk. Checks chunk endings before further payload; success requires complete HTTP framing and terminal SSE events. Chunk-size metadata uses fixed stack storage. |
| SSE parsing | Framing storage is separate from accumulated reply text. Complete lines at a fresh line boundary can feed the event directly from the HTTP payload, while fragmented lines join in a bounded buffer. Completed events lend their bytes until the next framing call. Unescaped JSON text and reasoning borrow those bytes; escaped strings own their decoded content. Notifications acquire owned strings at the queue boundary. |
| Request lifetime | Standard generation and each Extra effort pass prepare one bounded request candidate at a time, releasing its serialized bytes after full write/flush and before response headers. Immutable text, reasoning, image URL and active appendix lengths reject candidates whose content already fills the byte cap. The same lengths size the initial buffer for large requests, with the bounded serializer enforcing the full escaped JSON limit. Upload has a 30-second absolute allowance. A recognized error head or a valid terminal SSE reason starts a 10-second absolute allowance for the remaining response framing. Token counting, prefill and active generation have no elapsed-time cutoff. Socket waits observe Stop and owned-broker exit. Local size and exact pre-generation capacity recovery can advance to shorter history candidates. Extra effort can answer directly when initial stage instructions exceed capacity or retain a completed draft, including its reasoning, when a later stage exceeds capacity. |
| Notifications | Admits streaming notifications below 64 queued entries and at most 1 MiB of queued incremental text/reasoning. Adjacent same-kind deltas combine up to 16 KiB within lifecycle boundaries. Another 16 entries are reserved for ordered lifecycle notifications; the window handles at most 64 events/frame. Backpressure observes cancellation without imposing an elapsed generation-time limit. |
| Transcript accounting | Updates text-byte totals per change without scanning the conversation per delta. The 512-message live/recovery limit bounds per-frame traversal even for empty/rejected turns. Count and byte eviction remove one combined prefix. The ordinary visible text cap is 4 MiB, with up to 8 MiB recoverable across the trailing two cards. |
| Conversation history | Conversations remain ordered by most recent update in place without extra timestamps or duplicate snapshots; viewing alone does not reorder. Creation and branching have no conversation-count cap. The sidebar virtualizes rows so offscreen conversations do not create widgets each frame. Live search matches titles and visible message bodies using Unicode case-insensitive substrings, excluding reasoning and drafts. Cached matches are reused for unchanged queries and searchable content; changes invalidate the affected results. Filtering never changes the selected conversation or draft. The query is transient and excluded from recovery/appearance storage; creating a conversation or branch clears it. |
| Native transcript find | Streams scalar-lowercased UTF-8 through a linear matcher with query-sized offset/fallback arrays. Only the current tail retains continuation scratch, so appending an answer scans only its new bytes, including matches spanning appends. Ordinary appends retain completed cache entries and results in place, copying only newly discovered results. Full refreshes update BTreeMap entries in place and prune entries not visited in the current refresh, including saturated suffixes. Saturated result prefixes skip tail work until a structural/query change requires refresh. Retains no whole-message folded string or per-message-byte offset table. Preserves original UTF-8 highlights, nonoverlapping folded matches and the existing 10,000-result cap with one-match lookahead. Replacements invalidate their cached matches even when the byte length is unchanged. |
| Native transcript highlight layouts | Uses fixed-size body/query revisions and visible match counts instead of duplicating and comparing highlight-range vectors each frame. Find navigation reuses the highlighted text galley and caches only the active result's underline glyph runs, without rebuilding all highlight sections or copying the body. Geometry and theme remain separate cache keys. Appending another message preserves completed layouts; replacement, query changes and newly exposed results invalidate affected highlights. Width and display-scale changes refresh both layout and active underline geometry. |
| LaTeX math | Each Markdown request allows 48 attempts, 2 KiB per formula, 8 KiB of formulas in total and a parse/layout depth of 24. The worker rasterizes at 40 pixels per em. Each mask is at most 2,048 by 640 pixels with 384 KiB of single-channel coverage per response within the existing 2 MiB cap. The UI retains up to 64 MiB of masks across conversations and caches at most 128 textures totaling 4,194,304 RGBA pixels per context. Excess work falls back to source. |
| Native Markdown | Assistant responses of at most 256 KiB parse through the exact dependency-free AST pin described in the [dependency audit](dependency-audit.md#native-markdown-parsing). At most 16,384 emitted spans/source-to-display ranges and 1 MiB of rendered text map original Find offsets into the galley. Trusted decoding also limits displayed bytes to four times source bytes, bounding aggregate parsed text by retained source. A match without an exact displayed mapping shows source for that message. Oversized input or exceeded rendering/mapping bounds fall back to complete literal source. During incremental streaming (screening item **#50**), `Pending` retains the immutable parsed prefix on append, completes its in-flight ticket and coalesces later appends into the next request. The native UI renders the formatted prefix and literal trailing source while the worker parses. A newly completed blank line can shorten the adaptive dispatch delay to its 80 ms minimum, including split CRLF and blanks containing ASCII spaces or tabs. Alert banners (item **#49**) clone full error text only when the user activates `Copy error`. Layout caches reuse unchanged results. Selection copies displayed text; message Copy, export, recovery and model history retain original response bytes. |
| Markdown and SVG transport | A persistent [offline parser worker](sandboxing.md#markdown-parser-worker) runs the pure `bonsai-markdown` library in a separate private invocation of the configured headless broker (`SandboxNetwork::Offline`, 256 MiB Job cap, one-process limit), before model, credential or network setup. Recovered responses remain literal until that image is prepared, then enter the formatting queue. Anonymous stdin/stdout carries bounded `BSMD0001` Markdown (`2 MiB` frame cap, at most `8` top-level static `svg` blocks per message) and `BSMG0001` SVG raster (`256 KiB` input cap, `BMG1` output capped at `2,560` px/edge and `4,194,304` premultiplied RGBA8 pixels = `16 MiB` + 13-byte header) frames, with at most `32` in-flight requests/results in `Service` and a `24`-entry (`8` in-flight) GPU LRU `ImageCache`. Pipe I/O stays in the background; the UI independently validates source identity, UTF-8, flags, lengths, source/display spans, intrinsic bounds and premultiplied-alpha pixels. Both `.png` and `.svg` image exports require validated `BMG1` acceptance from the offline worker before writing to disk. Stale results cannot replace changed responses; admission/worker/protocol failure or timeout ends the parser session and leaves complete source visible, without in-process parsing or rasterization. |
| Committed history | Shares immutable content, reasoning and image URLs across worker, UI, queued commits, request snapshots and restored conversations. Each conversation retains up to 512 committed messages and 32 MiB of raw history content, evicting oldest complete pairs and rebasing surviving transcript bindings. Outgoing requests select an independent window. Extra effort allocates its augmented final user task without copying preceding bodies. |
| Native draft editors | Bound each draft to 1,048,576 Unicode scalar characters (at most 4 MiB UTF-8). Edit transactions record atomic slice deltas into bounded transaction scratch (`4 * INPUT_LIMIT + 4,096` bytes) and roll back the entire edit, cursor, and undo state after overflow. Undo/redo uses a Ferrite-style inverse-operation log (`DraftHistory`) capped at 1,048,576 retained bytes and 64 groups (with 1-second typing coalescing and IME preedit-to-commit single-group batching), sets `max_undos: 0` on `egui::TextEditState`, invalidates on external draft switches via `TextFingerprint`, and resolves cursor byte indices in O(1) at head/tail boundaries. Idle frames copy no draft/undo history. Dictation and source insertion preflight the complete addition. Request and recovery byte limits stay independent. |
| Composer context guidance | Caches a scalar estimate of committed content, retained reasoning and message framing with the conversation snapshot. History changes invalidate it; recovery recomputes it rather than trusting serialized estimates. A bounded draft cache keys `IncrementalDraftUnits` and response options. Unchanged frames reuse the estimate. Edits compare common prefix and suffix bytes in 32-byte blocks, round the differing range to UTF-8 character boundaries and estimate only the changed text. Whole-value editor replacement uses the same range for the write. These caches are skipped by recovery serialization and perform no network or disk work. Unicode-aware input estimates remain advisory; the selected reply cap and 64-token reserve stay separate from estimated input. |

Extra effort drafts/answers use ordered lifecycle events, each within the 4 MiB
response cap and incremental stream limit. Committed history retains its bounds.
Lifecycle-capacity exhaustion closes the worker without blocking teardown.

Context guidance counts the most recent history within the wire message limit,
including adopted interrupted turns. The active response owner shows
updating; other conversations retain independent next-draft estimates. Extra
effort estimates include planning instructions, not later generated material.
Exact broker counting and admission govern every request. Known input limits can
shorten the outgoing history window independently of the estimate.

Find retains a queued scroll only while its exact message and UTF-8 range remain
in the current results. Response replacement, message eviction and closing the
query discard stale targets before rendering; retained results preserve active
selection and navigation across prefix eviction. Queries use the same scalar
lowercase mapping as complete and streamed message bodies, including Greek sigma.
Find resolves the source segment boundary once per underline, anchor or scroll
operation, keeping segment lookup linear in the number of laid-out blocks.
This is a model-free correctness boundary; native-device interaction acceptance
remains pending.

Unchanged transcript layout calls return the existing cache without rebuilding
its container or cloning galley owners. Partial updates move reusable owners into
the replacement cache. Reasoning visibility and active selection participate in
reuse; widgets still acquire the owned galley references their APIs require.

Transcript geometry invalidation keeps measured heights as estimates and admits
at most eight changed-message layout jobs per egui frame, including additional
passes. Exact queued Find, the reading anchor and visible rows take priority;
remaining capacity may measure offscreen rows without an idle repaint loop.
The 256 KiB admission target allows one oversized bounded message alone because
native selection uses whole galleys; it supplies no hard glyph-work or frame-time
cap. Reading and visible active Find anchors use stable message/source identities
through reflow and prefix eviction. Exact Find scrolling waits for current layout;
stale source text is never a substitute for a changed response.

## Recovery and startup

| Boundary | Storage and work contract |
| --- | --- |
| JSON serialization | Recovery stops at 64 MiB of encoded workspace data. Periodic recovery encodes active and inactive conversations on the save worker. Snapshots share visible transcript and reasoning text. An append copies its field once when a queued snapshot still owns the previous text. Inactive JSON is cached only after the whole workspace fits, with cache slots tied to the captured conversation revision. Outgoing requests stop at 1 MiB for text or 16 MiB for multimedia, including JSON escapes. Extra effort's temporary encoded material also observes request limits. Requested vector growth stays within its admission bound. An oversized workspace leaves the prior encrypted save and live work available. |
| Recovery admission | One plaintext snapshot slot is reserved from serialization through encryption and disk completion. A busy worker keeps the workspace dirty without encoding another snapshot. Final save waits for the slot. Erase and shutdown retain command ordering. A snapshot up to 8 MiB uses one DPAPI blob. Larger snapshots use up to eight 8 MiB chunks and a DPAPI-protected digest of the complete ordered plaintext. |
| Recovery decoding | The 64 MiB encoded-workspace budget bounds conversation count by bytes. A 512-message limit applies separately to committed and visible history in each conversation, including inactive snapshots. Excess messages reject before their payloads decode. Loaded committed history also observes the 32 MiB content budget. Hash-set validation checks unique conversation identities. Backup recovery also covers a missing primary. Invalid or oversized recovery preserves the live workspace and saved file. |
| Startup tool captures | Valid UTF-8 transfers its bounded allocation into the returned string; invalid UTF-8 keeps replacement-character decoding. Logs write stdout then stderr without a combined string. Each raw stream is capped at 16 MiB. |

## Speech HTTP storage

| Boundary | Storage and work contract |
| --- | --- |
| Request intake | Borrows multipart fields/header lines lazily; rejects the fourth field before parsing without collecting delimiter matches. Reuses authorized HTTP intake storage for the body with exact fallible growth and direct final-storage reads. TTS JSON borrows unescaped fields through synchronous inference and response delivery, with owned decoding for escapes. Recognition converts validated PCM16 into reusable float storage and releases unneeded wire storage before inference. After success or failure, idle scratch retains at most 64 KiB of wire capacity and 64,000 floats (256,000 bytes); larger allocations are released. PCM normalization, supported fields and request limits are unchanged. |
| Microphone upload | Validates WAV framing without copying PCM. Canonicalization builds a 44-byte header and borrows original samples, including extensible WAV. Gathers the HTTP header, multipart fields, WAV header, PCM and ending through five stack descriptors with checked aggregate Content-Length; partial writes preserve slice progress and cancellation checks. Speech connections disable Nagle buffering so a remaining short upload suffix can leave immediately. Boundary checks cover both source slices and their fixed-size join. Upload framing leaves scope before inference response reads. |
| Buffered responses | Reuses validated HTTP header storage for JSON/complete-WAV bodies, moves only received payload, grows fallibly to checked Content-Length and reads directly into final storage. Retains 64 KiB JSON/5,760,044-byte WAV limits, framing, deadlines and cancellation. Streaming PCM uses its separate fixed buffer. |
| Fragmented headers | Buffered responses and companion intake scan each delimiter position once, retaining three overlap bytes. Split delimiters/coalesced bodies preserve the first header ending, 16 KiB header bound, framing, deadlines and cancellation. |

## Speech scheduling and playback

| Boundary | Storage and work contract |
| --- | --- |
| Commands | At most 64 queued entries/1 MiB payload, with control-command reserve. Adjacent same-generation text combines up to 16 KiB. The 32,768 UTF-16-unit lifetime bound applies before enqueueing, including text already consumed. Overload invalidates synthesis and reports failure; Stop/shutdown remain nonblocking. |
| Waits | A cold worker with no output, warm service or retained input generation/service blocks on the queue condition variable. Commands/sender closure wake it under the same lock. Active output, warm TTS and retained Qwen3-ASR input use a 50 ms timeout for streaming, expiry, cancellation and health checks. Owned-service memory monitoring is independent. |
| ASR reuse | Only a non-empty completed recording or file import starts a 30-second idle lease for its owned verified model/session; an empty live recording (zero chunks) releases cleanly without starting a lease. Both files and live microphone streams retain active-generation cancellation until the stream finishes. Reuse checks authenticated model/format readiness and listener ownership; native result/KV state resets per request. Cancel, failure, conversation changes, TTS, expiry and shutdown drop the owner. Memory monitoring continues while warm; submitting completed text alone preserves it. No automatic retry follows a failed readiness check. |
| Live microphone stream | Explicit UI-thread `AppCapability` permission and successful Windows WASAPI startup (`DEVINTERFACE_AUDIO_CAPTURE`, shared-mode 16 kHz mono PCM16, event callback + silent-packet zero fill) open one `CaptureSession` that streams pause-segmented WAV chunks (`PcmSegmenter`, up to 30 s per request) into a bounded live queue (`MAX_QUEUED_LIVE_CHUNKS = 32` with physical/commit admission). ASR prepares once capture starts and polls `Service::check()` while waiting for pending live chunks. Complete WAV validation still precedes inference, and an unprepared file validates before model startup. |
| Segmentation | Scans incremental append tails from `scanned_bytes` / `scanned_chars` (`Text::drain_ready`, item **#50**) and compacts the unconsumed tail at most once/call, preserving Unicode boundaries. Completed text groups available sentences within 256 characters, preserving internal whitespace and preferring the last sentence boundary at the limit. Hard cuts prefer the last clause punctuation in the latter half of the character window, then a word boundary; numeric separators and ASCII punctuation inside tokens are excluded. During continuous generation, completed sentences release text; titles, initials and decimal points stay with their phrases, and CJK sentence punctuation needs no space. Live pieces retain bounded paragraph line breaks, including breaks arriving in a later append. Whitespace alone never creates a synthesis request. The opening can release a clause at punctuation after at least 24 characters. A 250 ms idle check also allows trailing sentence or clause punctuation, preserving abbreviations and partial numbers. The word fallback waits 700 ms so shorter stalls can keep their sentence context. Completion flushes the tail. |
| Playback | Combines immediately queued text, including adjacent sentences, up to 256 characters/request before the two-entry synthesis channel and again at request intake, retaining paragraph separators. No batching timer delays available text. PCM uses 100 ms frames, 400 ms startup pre-roll and 16 seconds of producer lookahead. Supply-speed checks follow the Rust codec's 80 ms callbacks, allowing 40 ms jitter; slow supply/underrun switches to buffering validated complete segments. Playback consumes already queued PCM before declaring an underrun. Staging is capped at 5,760,000 PCM bytes, plus 768,000-byte producer/38,400-byte native queues and two 4,800-byte frame buffers. Short completed segments drain without more text. Independent synthesis segments receive 5 ms raised-cosine fades to/from zero, including the first/last clip and exact packet endings. A fixed 480-byte tail plus one split byte and 480-byte onset scratch cover 24/48 kHz; no samples are removed, overlapped or added. Callback fragmentation does not change the ramp samples. Stateful codec callbacks inside a segment remain continuous. |
| PCM reuse | Shared-mode WASAPI render (`IAudioClient` / `IAudioRenderClient`, `AUDCLNT_STREAMFLAGS_EVENTCALLBACK \| AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM`, `DEVINTERFACE_AUDIO_RENDER`) converts mono PCM16 packets directly to `f32` samples and returns completed packets to synthesis through a nonblocking queue. Reuse spans segments without retaining old audio. At most eight spares (38,400 bytes at 24 kHz) are cached beyond playback bounds; full/disconnected queues discard excess without delaying Stop/playback. |
| Render staging | At most eight pending PCM16 packets queue ahead of `IAudioRenderClient::GetBuffer` transfers; ceiling frame-padding accounting (`div_ceil`) retains partial tails until played out, kernel event waits (`WaitForSingleObject`) drive refill/drain wakeups, and `AUDCLNT_E_DEVICE_INVALIDATED` reopens the active render route cleanly without dropping staged unwritten samples. |

Complete and streamed segmentation preserve internal CRLF, CR, LF, VT, FF, NEL,
LINE SEPARATOR and PARAGRAPH SEPARATOR as mandatory breaks, following
[UAX #14](https://www.unicode.org/reports/tr14/). Breaks count toward scalar clip
limits; separator-only input never creates a synthesis request.

Paragraph separators cue the model when adjacent pieces fit in a coalesced
request. Separate requests trim outer whitespace and receive no synthesized
pause padding. The edge holdback is 5 ms of audio, not a wall-latency guarantee:
emitting a packet can wait for the next codec callback. The
[speech research references](research-register.md#speech-and-creative-review-references)
motivate these changes; audible pacing, request gaps and real-device playback
remain independent audio quality and resource gates. Check supply/underrun and
timing receipts and complete audio; use the [speech packet's rubric](daily-use-review.md#speech-listening-packet)
with qualified independent audio-capable agents for residual audible
quality. Source PCM conservation alone establishes neither actual driver
playback nor audible continuity.

Speech overload ends the readout and leaves text chat available. Explicit readout
or the next response can start a fresh stream; failure never silently replays
queued text. Superseding commands discard obsolete work through generation
cancellation.

## Candidate ASR boundary selection

File import retains its current sequential Media Foundation decoder, RMS pause
chooser and 30-second recognizer request contract under the
[audio input contract](ui-architecture.md). A future comparison may use Rust
[Earshot](https://github.com/pykeio/earshot) frame scores to rank cut points within
the existing search region. Its detector consumes 256 samples per 16 kHz frame;
define final partial-frame handling without changing the retained input samples.
Speech detection would guide boundaries only: preserve every PCM sample in order,
with no silence trimming, dropped samples or duplication between requests.

Before adoption, compare boundary-word accuracy and complete transcript quality
against the current RMS control. Charge sample conversion, detector state/work,
buffering and inference to the complete import; preserve admission, per-segment
deadlines, cancellation and decoder cleanup. Upstream detector claims establish
no Runner latency, accuracy or memory benefit. The
[speech research references](research-register.md#speech-and-creative-review-references)
record source/reuse limits; [PLAN.md](../PLAN.md) owns selection and qualification.

## Native speech generation and streaming

| Boundary | Storage and work contract |
| --- | --- |
| Complete WAV response | The Rust engine's associated waveform type retains its owned samples through validation, PCM conversion and HTTP writes. Success, invalid output and write failure release that owner. The complete clip is validated before success headers. A reusable 32 KiB conversion buffer and 44-byte header avoid a second encoded clip allocation. |
| Voice bootstrap | The Rust-owned VoiceDesign waveform survives Design teardown and synchronous Base extraction, releasing on success/failure. Design/Base remain mutually exclusive. The reference must contain 1,920–720,000 float samples. Startup latency, extraction scratch and process peak memory require qualification of the Rust serving path. |
| Streaming PCM output | Reuses a 32 KiB payload buffer with fixed HTTP-framing spare space. Each encoded chunk uses one write, avoiding a vector allocation and separate prefix/payload/suffix writes. |
| PCM intake | Reuses a fixed 16 KiB buffer for HTTP headers, chunk framing and PCM. Parses buffered metadata without byte-sized socket reads; chunk-size lines use ten fixed bytes. A lending helper owns cursor/alignment rules and releases available even-byte prefixes immediately, retaining at most one split sample in two reader-owned bytes. Checks cancellation/deadlines even for buffered data; requires exact chunk endings, terminal framing and EOF. |
| TTS execution | Rust owns working Talker KV for one request, resets CodePredictor KV per frame and retains the selected codec state through synthesis. Base can retain one exact reference-prefix snapshot, capped at 64 rows and 8 MiB including row keys, hidden output and layer KV; restoring its working prefix adds at most another 8 MiB before ordinary continuation growth. Copies are fallible, matching compares complete row bits, and cancellation/failure or voice replacement discards reuse. Codec convolutions and ConvNeXt share the selected bounded projection team, with per-worker patch/activation scratch and disjoint output windows; streaming context and overlap carry keep their original update order. Cancellation runs between prompt projections, decoder layers, codebooks and frame delivery. No GGML graph allocator or foreign hidden-state bridge remains in serving. The existing output ceiling and contained Job admission still apply; full Rust scratch and peak memory require separate measurement. |

Talker and CodePredictor share one decoder workspace across layers, prompt
positions and acoustic frames. Consumers overwrite all ten temporary vectors
before reading them and reuse the normalization and O/down projection buffers.
SwiGLU replaces the gate values in place. Predictor frame guards clear
temporary lengths on return and unwind. The selected Base Talker can retain
workspace capacity between warm utterances. Design teardown and dropping the
selected Base Talker release their respective capacities.
The [speech CPU contract](../src/speech-tts/README.md#cpu-execution) accounts for
width changes between Talker and CodePredictor, retained score capacity and
separate output/KV/folded-input storage. Retained temporaries overlap codec
callbacks. Compare the buffer capacities with process memory and request latency
under the same workload before choosing allocation changes.
Serving admission is unchanged; X1/X2 resource and request benefit remain pending.

The TTS library documents [Rust waveform ownership](../src/speech-tts/README.md#native-waveform-ownership)
and [voice-conditioning lifetime](../src/speech-tts/README.md#voice-conditioning).
The companion's [HTTP contract](../tools/qwen-tts/README.md#http-contract) owns
WAV/PCM schemas and wire completion rules.

## Completion and cancellation

HTTP limits, framing, absolute deadlines and failure handling remain binding.
Only clean decoded completion permits the broker's zero chunk; clients also
require the terminal SSE reason and `[DONE]`. Speech requires validated complete
generation before terminal framing. Later backend/write failures can close a
response after valid prefixes arrive. Stop/shutdown remain available under
presentation backpressure, which authorizes no retry or replay.

After complete native PCM generation and validation, the speech service disarms
and joins its cancellation watchdog before publishing the terminal zero chunk.
A stop received during a pending socket peek takes precedence over its EOF.
This prevents normal completion closure from terminating a warm speech worker;
disconnects, extra data and deadlines still terminate active inference. Buffered
WAV and JSON responses each have one five-second write deadline. The streaming
header, each PCM frame and the terminal chunk each have a five-second write
deadline shared across partial writes. Focused regressions cover write expiry,
a stop racing with EOF and consecutive PCM/WAV responses followed by immediate
client closure.

Additional client/speech cancellation and parsing source controls (screening items
**#8** and **#45**–**#48**, pending compiled CI and model checks):

- Native chat (`client.rs` `connect_interruptible`, `IO_POLL = 50 ms`) and ASR
  (`canary.rs` `connect_cancellable`, `CONNECT_POLL = 50 ms` slices inside the remaining
  deadline) bound local TCP connect waits into cancellation-checked steps and recheck
  pending worker commands before every request/ASR stage.
- Cooperative Rust TTS entrypoints (`synthesize_owned_cancellable`,
  `synthesize_stream_cancellable` and `synthesize_stream_observed_cancellable` in
  `src/speech-tts/src/lib.rs` and `rust_codec.rs`) poll `CancelHook` callbacks during Talker
  and codec loops while preserving `speech-service`'s out-of-process `exit(70)` watchdog.
- Speech sampler, GGUF and tokenizer hardening (`src/speech-tts/`): `sampling.rs`
  validates finite non-negative `temperature` and finite logits before greedy or `top_p_mask`
  sorting, fixes `greedy_argmax -> Option<usize>` on empty/`NaN`/`+inf`/all-`-inf` vectors,
  applies `repetition_penalty` before the `temperature == 0.0` greedy shortcut, and scales
  shifted logits in `f64`; `weights.rs` enforces `TYPE_BOOL <= 1`, valid
  UTF-8 with no interior NUL bytes, positive `INT32` or `UINT32` `general.alignment` while
  requiring power-of-two alignment `<= 1_048_576`, duplicate key/tensor rejection, positive
  dimensions and checked extents; `tokenizer/scanner.rs` advances and backs up across
  multibyte Unicode whitespace (`\u{00A0}`, `\u{2000}`, `\u{3000}`) on full UTF-8 scalar
  boundaries via `codepoint`. Both `src/speech-tts/src/tokenizer.rs` and
  `src/speech-asr/src/tokenizer.rs` build O(1) open-addressed `(u32, u32)` BPE symbol-pair
  tables (`PairTable`) at <= 50% load factor (retaining synthetic symbol IDs for non-vocab
  intermediate merges and raw/base byte fallback), and `speech-tts` pairs special scanning
  with a `special_first_bytes: [u64; 4]` bitmap fast skip.

## Evidence limits

These contracts establish storage/work bounds and byte identity. They do not
measure throughput, peak process/model memory or justify lower admission limits.
Native interaction, speech/chat overlap, full-model resources, accessibility and
sustained responsiveness/thermal/acoustic behavior require actual-device
observations under the [mechanical and agent-decidable gates](validation.md#mechanical-and-agent-decidable-gates)
and [PLAN acceptance](../PLAN.md#application-and-daily-service). Unknown telemetry
or an unavailable sensory observation stays pending for the affected claim.
Adaptive SSE forwarding also needs a hosted comparison of direct full spans and
small-fragment coalescing before a throughput claim.
