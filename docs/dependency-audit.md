# Dependency policy and choices

[Cargo.toml](../Cargo.toml), package manifests and three lockfiles own the
dependency selection for the [workspace](../Cargo.lock),
[SDK reader](../tools/hexagon/sdk-reader/Cargo.lock) and
[ZwZ2 tokenizer](../tools/native-reference/zwz2-tokenizer/Cargo.lock).
[PLAN.md](../PLAN.md#deferred-dependency-experiments)
owns pending alternatives. This guide explains current responsibilities and acceptance
requirements; prior audit snapshots and prototype results belong in Git history.

## Dependency policy

Artifact verification belongs in `bonsai-artifacts`; the broker has no direct `sha2` dependency.
Shared artifact, maintenance, replay, CI, and credential hashing use `bonsai-native-hash`
(Windows CNG streaming and one-shot hashing on Windows, portable SHA-256 elsewhere).
Tests retain `sha2` as an independent reference.
ZIP disables defaults and enables only `deflate-flate2-zlib-rs`. Bounded custom
extraction remains necessary; upstream hardening does not replace Runner policy.

[The source-checks audit job](../.github/workflows/source-checks.yml) runs for relevant
main pushes, weekly and manually. Pinned cargo-audit checks all three Runner lockfiles
and the third-party packages in the lockfile at the exact
[distributed Prism source commit](../config/prism-inference.lock.json) against
fresh RustSec advisories. Vulnerabilities and yanked packages fail the job, and
maintenance notices remain visible. The Prism checkout uses only its lockfile
and verifies that `HEAD` matches the bundle pin before auditing it.
The job verifies the SHA-256 of the [official Linux ARM64 cargo-audit archive](https://github.com/rustsec/rustsec/releases/tag/cargo-audit%2Fv0.22.2)
before extracting the executable. Update the release version and reviewed
digest together. The job fetches advisories fresh as before.

The [coordinated release audit](../tools/ci/src/coordinated_release/registry_audit.rs)
checks registry checksums and yank status against the live sparse index for
Runner, the SDK reader and the distributed Prism source. The independent
tokenizer stays outside the release. Runner accepts Git sources only for its
four Prism helpers at the bundle commit. A new Prism release accepts the two
Windows helpers at the planned Runner commit. A published Prism lock keeps its
historical Runner commit. Each Git source must use the expected GitHub URL and
the same full commit in both `rev` and the resolved fragment. The SDK reader
allows no Git dependencies.

### Trusted Publishing review

Prefer [Trusted Publishing](https://blog.rust-lang.org/2026/01/21/crates-io-development-update/)
with a public workflow when evaluating otherwise suitable crates. Check the
exact version's registry checksum against the lock and confirm the expected
repository, commit and run ID in the
[GitHub publisher record](https://github.com/rust-lang/crates.io/blob/main/crates/crates_io_database/src/models/trustpub/data.rs#L11-L21).
Inspect the publishing workflow at that commit, including action pins, permissions
and the code selected for publication. A crate's repository link alone gives
no evidence of how that version was uploaded.

The following records match the locked checksums. The workflow links point
to public source at the recorded commits. Run IDs come from crates.io.

| Registry record | Workflow source | Reported run |
| --- | --- | --- |
| [`const-hex 1.20.0`](https://crates.io/api/v1/crates/const-hex/1.20.0) | [DaniPopes/const-hex](https://github.com/DaniPopes/const-hex/blob/ff37dd697cb17898b5ebddd36b7aaa7763bd13d7/.github/workflows/release.yml) | [45672988114](https://github.com/DaniPopes/const-hex/actions/runs/45672988114) |
| [`flate2 1.1.11`](https://crates.io/api/v1/crates/flate2/1.1.11) | [rust-lang/flate2-rs](https://github.com/rust-lang/flate2-rs/blob/e3a3423a16facde6218ed18fd68c0cdd5df68545/.github/workflows/publish.yml) | [42194278107](https://github.com/rust-lang/flate2-rs/actions/runs/42194278107) |
| [`serde-saphyr 3.1.0`](https://crates.io/api/v1/crates/serde-saphyr/3.1.0) | [bourumir-wyngs/serde-saphyr](https://github.com/bourumir-wyngs/serde-saphyr/blob/2df68bfc02d60207286174871e76180fcde31a03/.github/workflows/release.yml) | [49138783545](https://github.com/bourumir-wyngs/serde-saphyr/actions/runs/49138783545) |
| [`sha2 0.11.3`](https://crates.io/api/v1/crates/sha2/0.11.3) | [RustCrypto/hashes](https://github.com/RustCrypto/hashes/blob/9efc7ca3478f4618751e7ad3391f86e774d753f1/.github/workflows/publish.yml) | [46447344746](https://github.com/RustCrypto/hashes/actions/runs/46447344746) |
| [`tar 0.4.47`](https://crates.io/api/v1/crates/tar/0.4.47) | [composefs/tar-rs](https://github.com/composefs/tar-rs/blob/345f692523563e3c57f204b936aa97c75320b610/.github/workflows/cratesio-release.yml) | [49361036819](https://github.com/composefs/tar-rs/actions/runs/49361036819) |
| [`zeroize 1.9.2`](https://crates.io/api/v1/crates/zeroize/1.9.2) | [RustCrypto/utils](https://github.com/RustCrypto/utils/blob/c66481d9952cb8f363e7140c7122e3d238581ca6/.github/workflows/publish.yml) | [44106433886](https://github.com/RustCrypto/utils/actions/runs/44106433886) |
| [`zip 9.10.1`](https://crates.io/api/v1/crates/zip/9.10.1) | [zip-rs/zip2](https://github.com/zip-rs/zip2/blob/2751e6df15df32d56d545951ce9a8333bbe2510c/.github/workflows/release-plz.yml) | [51114462992](https://github.com/zip-rs/zip2/actions/runs/51114462992) |

The offline [`github_published_archives_match_the_reviewed_pins` test](../tools/ci/src/coordinated_release/registry_audit.rs)
checks these names, sources, versions and SHA-256 digests across all three
Runner locks. Review replacement archives before changing the test and this
table, including a coordinated `sha2` update. Keep both reviewed versions
while separate locks need them. Run the check with
`cargo test --locked -p bonsai-ci --lib command::coordinated_release::registry_audit::tests::github_published_archives_match_the_reviewed_pins -- --exact`.

The [registry field](https://github.com/rust-lang/crates.io/blob/main/crates/crates_io_api_types/src/lib.rs#L957-L967)
is optional and unstable. The test uses reviewed identities without fetching
live metadata. Other crates, including `serde`, do not all have publisher
records. This review authenticates the reported upload channel. It does
not verify a workflow attempt, prove that an archive reproduces from source
or establish code safety.

## Dependency footprint and duplication

Assess normal/build/dev dependencies and enabled features for each shipped executable
and target. All-target lockfile counts include foreign platforms; package counts do
not measure linked code, binary size, build cost or runtime speed. Cargo feature
unification can broaden a dependency even when Runner disables its defaults.

The standalone SDK reader uses the `serde_core` traits already supplied by
`serde_json`. Its ARM64 build skips the separate `serde` crate and build script.
Chat's portable prompt compaction needs only `memchr`. Windows owns the UI
serialization, HTTP, error and grapheme dependencies. In the process helper,
`vulkan` enables the Direct3D adapter bindings and `containment` selects the
additional authorization, isolation, COM and pipe bindings. Consumers such as
the credential helper may independently need authorization.

MXC 1.3.0 retains [cleanup on failed PSEC creation](sandboxing.md#native-integration-contract)
and adds development-only service-enumeration and Windows 365 features unused by Runner.
With defaults disabled, 1.3.0 resolves 149 distinct dependency package/version
pairs beneath `mxc-sdk` on Windows ARM64 (normal and build edges).
The [SDK features](https://github.com/microsoft/mxc/blob/v1.3.0/src/mxc-sdk/Cargo.toml#L28-L54)
still offer no ProcessContainer-only build. Full Tokio, URL/ICU and ureq's bundled
TLS roots remain. Runner's own HTTPS client continues to select Windows system
trust. A narrower upstream feature needs the same suspended launch and Job
membership, handle, network and teardown semantics on X1 and X2.

Keep the current archive crate layout. Revisit a split only for a demonstrated
need, with measured build or binary-size benefit and qualification of Windows
ARM64 support, X1/X2 behavior and fallback. A separate supervisor or archive
split also requires reviewed ownership and IPC and preservation of containment.
Native speech remains in separate executables with independently qualified model,
cancellation and resource contracts.

### Renderer features

`wgpu_no_default_features` plus the direct wgpu edge selects Windows DX12, Vulkan and
GLES support. Native chat retains upstream adapter selection and `WGPU_BACKEND`;
source launches can explicitly select a backend with `--graphics-backend`.
Retain all three backends. Revisit removing one only for a demonstrated need,
with a separate Windows ARM64 support decision, X1/X2 device and fallback
qualification, and measured build or binary-size benefit.
Font parsers, color-font rendering and accessibility serve the native UI; they are
not evidence of a browser frontend.

## Direct dependency decisions

| Dependency | Decision |
| --- | --- |
| `serde`, `serde_json`, `tokio` | Retain: [JSON](#json-selection)/[runtime](#runtime-screening) screens did not qualify replacements. Tokio explicitly enables io-util/net/rt/signal/sync/time; test-util is dev-only, while MXC broadens features. |
| `httparse` | Bounded wire parsing paired with crate-local broker head/response types and no general web framework or direct `http` crate dependency. |
| `subtle` | Constant-time byte-slice comparisons for bearer tokens, credential provisioning and mapped chunk digests need neither `std` nor `i128`. Preserve disabled release debug assertions. |
| `sha2`, `zip` | `sha2` supplies an independent test reference and the standalone SDK reader's hashes. The broker and tools opt into `bonsai-artifacts/archive` for bounded ZIP verification and extraction. Speech builds omit ZIP. |
| `windows-sys` | Exact `=0.101.0` for process/credential APIs in `bonsai-windows-process` and `bonsai-windows-credentials`, aligned with Prism (`windows-sys = "=0.101.0"`), `tokio 1.55.0` (`windows-link 0.101.0`), and `zip 9.10.1` (`windows-sys 0.101.0`). `windows-link 0.2.1` remains transitive via `mio`, `socket2`, `mxc-sdk`, and `windows 0.62.2`; Runner's `tools/bonsai/clippy.toml`, `tools/ci/clippy.toml`, and Prism's `clippy.toml` allowlist `windows-link` alongside `windows-sys` until those upstream crates migrate. Broker pre-bind options use Tokio's `TcpSocket` and the native exclusive-address helper; `socket2` is transitive through Tokio. |
| `windows`, `windows-core`, `windows-future` | Win32, COM, and WinRT APIs in `bonsai-chat` (consolidated off `windows-sys`), including microphone permission/capture, clipboard/shell dialogs, contrast palette, and window placement. Intentionally unified on `windows = "=0.62.2"`, `windows-core = "=0.62.2"`, and `windows-future = "=0.3.2"` to share the exact family used by `mxc-sdk 1.3.0`, `wgpu-hal 30.0.2`, `gpu-allocator 0.28.0`, `accesskit_windows 0.35.3`, and `fontique 0.13.0` without compiling a duplicate 12-crate `0.101.0` stack. Reopen when those upstream GUI/containment crates migrate to `0.101+`. |
| `eframe`, `wgpu` | Native UI, accessibility, clipboard, fallback/system fonts and all three explicit Windows backends. |
| `markdown-syntax` | Exact `=0.8.0`, default features disabled: shared dependency-free Markdown AST parser for `bonsai-markdown` (native response rendering; no HTML renderer or web frontend) and `bonsai-ci` (`push_markdown` AST walker replacing hand-rolled fence/link scanning, with explicit container-safe unclosed-fence checks). See [Markdown parsing](#native-markdown-parsing) for the reviewed scope and limits. |
| `faer` | Exact `=0.24.4`, `default-features = false`, `features = ["std", "linalg"]`. Pure-Rust (AArch64 NEON via `pulp`) dense linear algebra backend in `bonsai-tools` (`dense_linalg`). The default `linalg` feature also enables local DaisyRose preparation. The source package builder explicitly enables it for `bonsai-launcher`. Shared MGS/QR, Jacobi SVD/eigen, Cholesky and GEMM helpers serve `adapter_stack`, `lora_diff_audit`, `speech_lora`, `steering_extract`, `weight_patch` and `ffn_surrogate` with deterministic `Par::Seq`, bounded `f32->f64` panels, explicit non-finite checks and preserved work/deadline accounting. |
| `serde-saphyr` | Exact `=3.1.0`, `default-features = false`, `features = ["deserialize"]`: panic-free YAML 1.2 deserializer in CI-only `bonsai-ci` (`workflow_contracts`) with `strict_booleans: true` and duplicate-key rejection, replacing fragile indentation/line slicing. |
| `object` | Runner selects only `pe` (implies `coff`) at `=0.41.1` with defaults disabled. `pe_format` uses the raw PE32+ types and retains bounds, section overlap, RVA, descriptor termination and streaming checks. Prism manages its own reader features. |
| `const-hex` | Exact `=1.20.0`, `default-features = false`, `features = ["alloc"]`: actively maintained drop-in replacement for `hex 0.4.3` across `bonsai-artifacts`, `bonsai-speech-asr`, `bonsai-windows-credentials`, `bonsai-windows-process`, `bonsai-tools`, `bonsai-ci`, and Prism (`alloc` + `core-error`). Uses NEON SIMD internally; strict raw-hex parsers (`parse_sha256_hex`) retain explicit length/character pre-checks so `0x` prefixes remain rejected. |
| `unicase` | Exact `=2.10.0`: zero-dependency Unicode 18.0.0 full case-folding (`UniCase::unicode(...).to_folded_case()`) in standalone `tools/hexagon/sdk-reader`, replacing unmaintained `caseless` and dropping `unicode-normalization`/`tinyvec`. |
| `thiserror`, `unicode-segmentation` | Exact `=2.0.24` and `=1.14.0` (already in `Cargo.lock` via `wgpu`/`egui`): used in `bonsai-chat` for concrete `Display`/`Error` derives (`DiffError`, `SendError`, `UnconfirmedCleanup`) without relaxing value-free boundaries, UAX #29 grapheme tokenization in `branch_diff`, and grapheme-aligned undo diff bounds in `draft_buffer::Buffer::replace_with` (keeping `egui::TextBuffer` `CharIndex` scalar math intact). |
| `ebur128` | Exact `=0.1.11`, `default-features = false`: `[dev-dependencies]` BS.1770-4 / EBU Tech 3341 differential oracle in `bonsai-audio` (`loudness.rs`), keeping `bonsai-audio` runtime zero-dependency. |
| `resvg` | Exact `=0.51.0`, defaults disabled, `text` feature only (no `svgz`, `raster-images`, `system-fonts` or `memmap-fonts`): dual MIT/Apache-2.0 pure Rust SVG rasterization inside the offline `--markdown-worker` container, using bundled `epaint_default_fonts` via `EmbeddedFontResolver` with external/data `href` resolvers disabled and `filtra` 0.1.1 filter rendering. |
| `png` | Exact `=0.18.1`, `default-features = false`: dual MIT/Apache-2.0 pure Rust PNG encoder already in `Cargo.lock`, used in `bonsai-chat` for user-initiated `IFileSaveDialog` PNG export of rasterized generated SVGs. |
| `egui_kittest`, `egui_system_font_provider` | Test harness/font checks; capture-only splitting offers little while production needs graphics. |
| `toml` | Tools and CI parse Cargo configuration and manifests with `parse`, `serde` and `std`. CI edits individual version and pin spans with `toml::de::DeTable` and `toml::Spanned`. |
| `ureq` | Synchronous HTTPS for native provisioning, updates and CI. Reuse the workspace pin with defaults, automatic compression and cookies disabled; Windows selects Schannel and system trust through native-tls-no-default and PlatformVerifier, portable checks select Rustls. No new async runtime is required. |
| `fearless_simd` | Pinned safe SIMD (`=1.4.0` in Runner speech and the active external runtime, with independent locks). ASR uses it in `validate_pcm` and the Rust `frontend`/`encoder`/`decoder`/`packed` SIMD kernels; TTS uses it in the serving Rust `engine`/`codec` modules. |
| `bonsai-gguf` | Pinned Prism Git revision in the [workspace manifest](../Cargo.toml) with `default-features = false`. The checked `Read + Seek` index parser serves ASR and TTS. It validates tightly packed tensor extents and zero padding, with cancellation available to ASR. Speech keeps its model-specific policies and tensor validation. |
| `bonsai-native-hash` | Pinned Prism Git revision in the [workspace manifest](../Cargo.toml). Shared Windows CNG / portable SHA-256 streaming serves `bonsai-windows-credentials`, `bonsai-artifacts`, `bonsai-tools`, `bonsai-speech-asr`, `bonsai-speech-tts`, and `bonsai-ci`, avoiding duplicated CNG FFI handles and reducing direct `sha2` edges to independent dev-test verification. |
| `bonsai-neon-dot` | Pinned Prism Git revision in the [workspace manifest](../Cargo.toml). The ARM64 `SDOT`/`I8MM`/`FCVTL`/`FCVTN` capability and `kquants` (`quantize_row_q8_0`, `quantize_row_q8_k`, row/4-row/repacked dot and GEMM) boundary serves `bonsai-windows-process`, `bonsai-speech-tts`, and `bonsai-speech-asr` (`widen_f16_four`, `widen_f16_eight`, `widen_f16_slice`, `narrow_f32_to_f16_slice`, `dot_q8_0_block`, `smmla_q8_0_4x2`, `has_dotprod`, `has_i8mm`). Retires direct workspace `half` usage alongside `bonsai-ternary` (`half` remains transitive-only in `Cargo.lock` via graphics/image crates). |
| `bonsai-ternary` | Pinned Prism Git revision in the [workspace manifest](../Cargo.toml). Dependency-free binary16 (`half_to_float`, `float_to_half`, `checked_float_to_half`) and quantized block primitives (`unpack_q4_k_scale_min`) serve `bonsai-windows-process`, `bonsai-speech-tts`, `bonsai-speech-asr`, and `bonsai-tools`. |
| `memchr` | Direct in `bonsai-broker`, `bonsai-chat`, and `bonsai-speech-service` for NEON-vectorized HTTP header, SSE line, multipart boundary, and ASCII folded Find scanning. |
| Windows CNG | `bonsai-native-hash` owns streaming and stateless one-shot CNG SHA-256. CPU dispatch belongs to the Windows provider. These paths alone establish no device speedup. |
| `mxc-sdk`, `flatbuffers` | Required security integration; pursue upstream modularity. |
| Internal crates | Retain shared process/credential/audio/policy/artifact boundaries; no unused direct path edge found. |

ASR and TTS have separate executables and ownership. Both CPU engines are Rust
and use `VerifiedFile` from `bonsai-artifacts` with default features (`archive`
disabled), so `bonsai-speech-service`, `bonsai-speech-asr`, and
`bonsai-speech-tts` compile and link without `zip`.

### Native HTTPS downloads

The shared `bonsai-tools` HTTPS client replaces the external curl executable and
its version-admission subprocess. Rust's standard library supplies sockets, not
HTTP or TLS; ureq supplies HTTP framing and the selected TLS provider. Windows
uses the operating system's certificate trust and TLS updates through Schannel.
The pinned Rust dependencies make builds reproducible; they do not freeze the
Windows trust store or qualify every proxy and TLS configuration.

Runner retains URL, redirect, byte, deadline, cancellation and artifact identity
policy above the client. A small connector guard validates credential-free target
URLs, including redirected targets, before transport creation. The guard uses
ureq's pinned unversioned connector API and needs review when that pin changes.
Artifact transfers use fixed-buffer streaming and
validated range responses; updates retain independent compressed/expanded body
limits and conditional-cache/backoff policy. Cancellation invokes `Agent::shutdown()`
and joins the scoped HTTP worker; bounded DNS and TCP connection phases
remain independently necessary. Removing curl removes an installed
executable requirement, but no binary-size, latency or throughput improvement is
claimed without a matching measurement. [PLAN.md](../PLAN.md) owns live-network
and device qualification.

A switch from `ureq` to `windows-sys` WinHTTP on `cfg(windows)` remains deferred.
MXC still pulls in `ureq` and its Windows dependencies in `bonsai-tools`.
Microsoft forbids cross-thread `WinHttpCloseHandle` on synchronous handles.
Cancellation would require `WINHTTP_FLAG_ASYNC` callback state with heap buffers
and raw-pointer lifetimes inside a new `unsafe` boundary plus separate Linux and
Windows HTTP stacks. Reopen only if MXC drops `ureq` or live-network
qualification demonstrates an unfixable `ureq`/Schannel or PAC/WPAD proxy gap.
Similarly deferred: `png = "=0.18.1"` in Prism vision decode (pulls
`miniz_oxide 0.8` beside `flate2`'s `0.9` and relaxes strict `tRNS`/zlib-trailer
rejections), `earshot` neural VAD (gated in [PLAN.md](../PLAN.md#deferred-dependency-experiments)),
`lexopt` (conflicts with strict linear `ArgCursor` and `--`-prefixed `cli.rs`
token rules), and `similar`/`imara-diff` (lack mid-search `AtomicBool`
cancellation and `MAX_EDIT_DISTANCE` error enforcement).

### Native Markdown parsing

The pure Rust `bonsai-markdown` library pins `markdown-syntax = "=0.8.0"` with
`default-features = false`. It has no dependency on `egui`, `eframe`, `winit`,
`wgpu`, or native presentation crates, emitting pure-Rust `BMD1`/`BMD2` wire packets. Production
parsing runs in a separate offline invocation of the configured headless
`bonsai-broker` image; the private entry point precedes model, credential and
network setup. The UI independently validates its output before rendering.
The reviewed crates.io package has no normal, build or development dependencies;
its manifest sets `build = false`, and both `default` and the unused `html` feature
are empty. Its Rust source contains no `unsafe` token. The package is dual licensed
MIT/Apache-2.0; the registry checksum in [Cargo.lock](../Cargo.lock) binds the exact
reviewed bytes. Repeat the source and dependency review before changing this pin.

The [offline MXC parser worker](sandboxing.md#markdown-parser-worker) consumes the
owned AST, absolute UTF-8 spans and validated top-level fenced `svg` blocks. The
trusted UI validates bounded `BMD1`/`BMD2` render descriptions and `BMG1`
rasterized RGBA8 packets before native egui layout and GPU texture upload,
without generating HTML. MXC reuses the application's existing process boundary;
the broker image hosts this separate worker without adding another packaged
executable or initializing its ordinary service.
Unavailable or failed worker parsing leaves plain source visible; there is no
in-process parser fallback. Headings, emphasis/strong/strikethrough, code,
lists/task lists, quotes, text-column tables and thematic breaks form the supported
subset. Link labels and image alt text are inert; raw HTML and unsupported
extensions stay literal. Source-to-display mappings keep Find tied to original
response bytes; matches without an exact displayed mapping show the message's source. Message Copy,
export, recovery and model history keep the original text. Parsing and mapping
retain the [transcript bounds](streaming-resources.md#native-chat-and-transcript)
and existing layout-cache reuse.

This is a young library, not an established reputation or independent performance
qualification. The reviewed source caps block and inline nesting at 32 and leaves
deeper constructs literal. Its upstream claims linear parsing and bounded stack,
but Runner makes no measured latency or throughput claim. The exact-source
[conformance harness](https://github.com/plimeor/markdown-syntax/blob/20c7d290545773044446f6c4421fa79d9fa067f0/tests/html_conformance.rs)
compares against vendored CommonMark/GFM cases, excludes nine CommonMark cases
that its extra syntax changes, and reports results without asserting a pass-rate
threshold. That harness and empty named defect lists do not establish complete
CommonMark conformance. Runner's supported-subset regressions and native device
acceptance remain separate obligations in [PLAN.md](../PLAN.md).

### Offline LaTeX math

`bonsai-markdown` pins `latex-rust = "=3.1.0"` with defaults disabled and only
`std` enabled. The worker uses its embedded STIX Two Math font and SVG path
output. This adds `skrifa` 0.39.0, `read-fonts` 0.36.0 and `font-types` 0.10.1
alongside the existing font stack. The release collector includes the
[font and color table notices](licensing.md#math-font-and-color-table).
The two unsafe pointer reads in `src/layout/engine_walk.rs` rely on boxed nodes
remaining allocated in the append-only arena for the layout walk.

There is no TeX installation, shell execution or package loading. The worker
caps formula count, input bytes and depth, applies the static SVG policy to
the generated paths and sends only the resulting alpha masks with source
mappings. In `BMD1` and `BMD2`, mapping tags 2 and 3 denote inline and display
math. Each carries three little-endian 16-bit fields (width, height and
baseline) followed by one coverage byte per pixel. The parent enforces the
[mask limits](streaming-resources.md#native-chat-and-transcript) before layout.

### Offline SVG parsing and rasterization

`bonsai-markdown` pins `resvg = "=0.51.0"` (`default-features = false`,
`features = ["text"]`), resolving `usvg = "=0.51.0"`, `roxmltree = "=0.21.3"`,
`simplecss = "=0.2.2"`, `svgtypes = "=0.16.2"`, `filtra`/`filtra_core`/
`filtra_kernels`/`filtra_types` `0.1.1` (with `fearless_simd = "=1.4.0"`) and
`tiny-skia = "=0.12.0"` alongside in-memory `epaint_default_fonts = "=0.38.1"`.
`bonsai-chat` has no normal dependency on `bonsai-markdown` or `resvg`; production
SVG inspection and CPU rasterization execute only inside the offline MXC/PSEC
`--markdown-worker` process, with no network stack in `bonsai-markdown`'s crate
graph and kernel-enforced `SandboxNetwork::Offline` denial.

Source review of the pinned closure establishes that the renderer provides **no
scripting, event, animation, DOM, network or host-font capabilities**:

- `resvg`, `usvg`, `roxmltree`, `simplecss`, `filtra`, `filtra_kernels`,
  `filtra_types` and `bonsai-markdown` set `#![forbid(unsafe_code)]` (or contain
  zero `unsafe` tokens). Transitive `unsafe` inside the untrusted worker is
  confined to SIMD and zero-copy data primitives (`tiny-skia`, `bytemuck`,
  `yoke`, `stable_deref_trait`, `base64`, `crc32fast`, `zlib-rs`) and never
  enters the trusted UI process.
- `usvg` disables `svgz`, `system-fonts`, `memmap-fonts` and `raster-images`; its
  closed element/attribute tables omit `<script>`, `<foreignObject>`, SMIL
  `<animate*>`/`<set>`, HTML/media elements and all `on*` event attributes.
- `usvg 0.51.0` removes the `fontdb` dependency; `EmbeddedFontResolver` in
  `src/markdown/src/svg.rs` supplies the static bundled `UBUNTU_LIGHT` and
  `HACK_REGULAR` slices directly with no filesystem, fontconfig or memory-map
  discovery.
- `simplecss` skips all CSS `@`-rules (`@import`, `@font-face`) without fetching
  URLs, and `roxmltree` runs with `entity_resolver: None`.

Because both model/user SVG inputs and the sandboxed worker are treated as
untrusted, `src/markdown/src/svg.rs` and `src/markdown/src/svg/policy.rs` enforce
strict pre- and post-conversion gates rather than relying on `usvg` silently
ignoring active markup:

- Parses XML via `roxmltree::Document::parse_with_options` with `allow_dtd: false`
  and `nodes_limit: 4_096` instead of `usvg::Tree::from_data` (which enables DTDs
  upstream), blocking `<!DOCTYPE ...>` and entity-expansion payloads at the
  tokenizer boundary, and rejects all XML processing instructions (`<?...?>`).
- Enforces closed static SVG element (`51` tags) and attribute allowlists and
  closed namespaces (`svg`, `xlink:href` only, and `xml:space`/`xml:lang` only,
  blocking `xml:base`, XHTML/MathML/XSLT, `<a>`, `<image>`, `<feImage>` and
  `<tref>`).
- Requires every `href`/`xlink:href` and CSS/attribute `url(...)` to be a
  same-document `#<id>` fragment, rejects `javascript:`/`vbscript:`/`data:`/
  `http:`/`https:`/`file:`/`blob:` tokens, CSS `@`-rules and CSS backslash escapes,
  bounds nesting depth (`32`), `feConvolveMatrix` kernels (`8x8`), cycle-free
  `href` chains and `<use>` DAG expansion (`8,192` visits), and verifies resolved
  `usvg::Tree` caps (`16,384` nodes, `262,144` path segments, zero `Node::Image`)
  before `resvg::render`.

Rejected fenced `svg` blocks remain visible as inert `BMD1` code blocks in chat,
and both `.png` and `.svg` file exports require a validated `BMG1` raster response
from the offline MXC worker before writing to disk. Repeat this source and feature
audit before changing any `resvg`/`usvg` pin.

## JSON selection

Production uses `serde_json`. The optional `simd-json` / `json-candidate`
tape-reuse experiment and the retired main-only `json-candidate.yml` workflow
have been removed without changing ordinary request parsing.

## Runtime screening

Tokio remains the broker runtime. A replacement must preserve bounded HTTP parsing,
queues, one-active-request admission, disconnect cancellation and absolute deadlines.
Include thread creation/stacks and lifecycle work when comparing blocking and async
designs; a loopback echo microbenchmark cannot qualify the complete broker or model.

## Reviewed pins and tooling

Use the exact [Rust toolchain](../rust-toolchain.toml), workspace/package manifests,
model/source locks and action pins. A pin gives reproducibility, not continuing
advisory coverage. Review security, source, supported-target and native-linking
obligations independently whenever an identity changes. Follow the
[runtime lock-update procedure](development-guide.md#prepare-a-runtime-lock-update)
for engine releases; speech source locks have their own build and model acceptance.

## Validation and evidence

The owner operates dependency-audit and Foundation acceptance under
[AGENTS.md](../AGENTS.md). Local format, Release analyzers and focused checks establish
only their tested source/target properties. Full suites and benchmarks remain CI-only.
Keep audit notices visible, without blanket ignores or removing accessibility merely
to suppress dependencies. Audits do not exhaustively inspect bundled native sources,
downloaded tools, drivers, models or every transitive build script. Qualification
requires reviewed results bound to the current revision and selected artifacts.
