# Hexagon source and ABI boundaries

[Hexagon deployment and execution](hexagon.md) owns current serving behavior;
[PLAN.md](../PLAN.md#hexagon-npu) owns qualification work. Runner's active
[runtime lock](../config/prism-inference.lock.json) pins the Rust engine. The separate
[signed-Q2 candidate lock](../config/hexagon-signed-q2-candidate.lock.json) binds
package/source inputs and ABI controls; these do not qualify the current runtime, device profile or automatic ranking.

## Pinned packages and source decisions

The active X2 path uses the verified signed GenieX v0.10.0 DSP package and installed
CDSP driver. Package, selected DSP, catalog membership, installed driver and Rust
host executable have separate identities. Source availability is neither a callable
Windows ABI nor permission to replace signed package members. Rebuilt DSP code requires
its own supported signing and distribution route; do not change OS trust policy.

Native Rust integration preserves the model loader, packed arithmetic, transforms,
adapters, sampler and transactional graph state. A small audited vendor RPC/mapping
boundary may use system bindings with safe ownership; it adds no C/C++ inference
library dependency. [Native RPC tooling](../tools/hexagon/native_rpc/README.md) owns
its CLI and operation bounds. Module open, FD mapping and capability queries do not
establish DSP computation, DMA visibility or vendor teardown.

### Vendor-signed V2 package candidate (2026-12-04)

Qualcomm's [GenieX v0.12.1 release](https://github.com/qualcomm/GenieX/releases/tag/v0.12.1)
claims Microsoft-signed HTP catalog files for its pinned llama.cpp source,
without certificate import. The [vendor signing procedure](https://github.com/qualcomm/GenieX/blob/v0.12.1/notes/release.md#hexagon-htp-signing)
binds the catalog and architecture-specific DSP files to the source revision.
The official [release metadata](https://api.github.com/repos/qualcomm/GenieX/releases/tags/v0.12.1) and gitlink metadata identify the following candidate:

| Identity | Published value |
| --- | --- |
| Release / publication UTC | ID 468526475 / 2026-12-04T00:24:50Z |
| GenieX tag commit | `04825a3613e3e7277bcc7e18036bf63621df0ef1` |
| llama.cpp [gitlink](https://github.com/qualcomm/GenieX/tree/v0.12.1/third-party) | `ee4671584cbb7da8a281e7ee846c61083fb63f58` |
| Windows ARM64 SDK [asset](https://api.github.com/repos/qualcomm/GenieX/releases/assets/829725760) | `geniex-sdk-windows-arm64-v0.12.1.zip` / ID 829725760 |
| Asset bytes / SHA-256 | 99,056,851 / `cf15287f393edce2ffabed278b2004ca210790e57020de6af627d5b41b761799` |

These are publisher metadata observations, not a local digest, catalog membership,
signature chain or loaded-module observation. The SDK archive was not acquired
or executed. A vendor-signed newer candidate exists, but no newer solver is
admitted and the active V1 lock is unchanged.

The [pinned opcode definitions](https://github.com/ggml-org/llama.cpp/blob/ee4671584cbb7da8a281e7ee846c61083fb63f58/ggml/src/ggml-hexagon/htp/htp-ops.h)
agree with Prism's source V2 values for fused RMSNorm/multiply/add (11),
SwiGLU (23), GDN (49), Hadamard (72) and multi-matrix/GLU (85).
The [pinned IDL](https://github.com/ggml-org/llama.cpp/blob/ee4671584cbb7da8a281e7ee846c61083fb63f58/ggml/src/ggml-hexagon/htp/htp_iface.idl)
has the seven-field start call. Neither agreement proves wire compatibility:
the [unary parameter declaration](https://github.com/ggml-org/llama.cpp/blob/ee4671584cbb7da8a281e7ee846c61083fb63f58/ggml/src/ggml-hexagon/htp/unary-ops.h)
and [host solver](https://github.com/ggml-org/llama.cpp/blob/ee4671584cbb7da8a281e7ee846c61083fb63f58/ggml/src/ggml-hexagon/htp-kparams.cpp)
use different fields and VTCM allocation semantics from Prism's earlier
source-only 64-byte RMSNorm/Mul/Add candidate (`dbd7588`). In particular the
new byte layout places the flags at offset 12, total VTCM at 16, tiles per
row at 20, scale/bias at 24–39 and fastdiv fields from 40; the earlier
candidate writes broadcast/contiguity flags, VTCM and chunk counts and
starts fastdiv at 32. Opcode equality or a matching parameter block extent
cannot authorize that earlier encoding.

The [v0.12.0 release](https://github.com/qualcomm/GenieX/releases/tag/v0.12.0)
and [v0.11.0 release](https://github.com/qualcomm/GenieX/releases/tag/v0.11.0)
reported Microsoft-signed HTP for the earlier gitlink
`93cf736a8d1d46aa922e27eb64aa712bcd5ebc30`. Its
[unary declaration](https://github.com/ggml-org/llama.cpp/blob/93cf736a8d1d46aa922e27eb64aa712bcd5ebc30/ggml/src/ggml-hexagon/htp/unary-ops.h)
already uses column tiles, row blocks, per-worker double buffering and
different VTCM semantics; its opcode inventory lacks the later fused
multi-matrix/GLU operation. Do not treat either series as a proven match
for the previous V2 descriptor.

Advance v0.12.1 only through independent, data-only archive intake with the
exact published length and digest, signed catalog and selected v73/v81 DSP
identity verification, license review, and matching generated-IDL and queue
ABI replay. Port the exact selected upstream solvers and reproduce fixtures
against an independent source-bound control before any V2 queue support.
Then bind the installed driver, loaded DSP, bounded queue, VTCM, numerical
and state replay, cancellation/drain/teardown, and resource and whole-request
observations separately on physical X1 and X2, using NPU-1 through NPU-7.
Do not import a test cert, enable test signing, substitute DSP members or
reuse an existing V1 catalog for the new bytes.

## Native Rust integration and placement

[Serving placement](hexagon.md) owns current projections and resource charges;
[Swift metadata](../config/swift.metadata.json) owns the 64-layer graph.
[Packed arithmetic](cpu-kernels.md#packed-arithmetic), [LoRA](swift-lora.md) and
[transactional graph state](hexagon.md#packed-arithmetic-and-graph-state) retain
independent acceptance. Device completion cannot commit a token, and cancellation
must drain or tear down in-use buffers before discarding provisional output.

## Native Rust computation requires another reviewed boundary

A compute control must bind generated-IDL marshalling, create/export one bounded queue,
start, register checked buffers/descriptors, submit, verify response extent/buffer
count/sequence and poisoned numeric output, then stop/drain/close or retain every
uncertain owner through verified teardown. Synchronous waiting does not remove
asynchronous device ownership or permit post-submit free.

The pinned newer `htp_iface.idl` adds VTCM-size and power-mode arguments to `start`.
Its wire layout must not inherit an older package's five-argument layout or catalog.
The local Prism source retains the V2 descriptor definitions for offline replay.
Native Q2 session creation and ABI selection require the adopted GenieX v0.10 wire
ABI. The V2 operations need an independently reviewed signed package and matching
session-start and queue ABI before device admission.
The public FastRPC queue header defines a four-u32/pointer-or-u64 record with expected
64-bit C offsets 0/4/8/12/16, size 24 and alignment 8. Declarations alone establish
neither installed Windows ARM64 layout nor calling convention.

Queue export requires later DSP import; close can fail while imported. References
require a prior same-FD mapping and an in-range subsection, but accounting covers the
whole mapping. Reference/dereference and sender/recipient cache flags differ.
`DSPQUEUE_TIMEOUT_NONE` is infinite (`0xffffffff`); the reviewed Windows wrapper routes
explicit zero to nonblocking read. Neither supplies an aggregate deadline. Keep the
native supervisor's owned deadline and uncertain-buffer retention. Preserve u64
`remote_handle64_close`; do not copy a host wrapper's narrowing 32-bit close typedef.

### SDK inputs, recipe and terms

The [SDK inventory lock](../tools/hexagon/sdk-inventory.lock.json) binds archive,
selected inputs, recipe and lexical/declaration controls. The
[candidate lock](../config/hexagon-signed-q2-candidate.lock.json) retains source/run
identities and comparison limits; summaries cannot replace unavailable raw bytes.
The public wire control below retains replay inputs. Installed-driver acceptance
remains separate.
The selected recipe uses SDK 6.7.0.0/tools 21.0.04. Its `qaic.exe` is x64, so local
ARM64 execution would emulate. The public generator and SDK generator are different
binaries. SDK and public whole-header streams differ even where selected prototypes
or comment-aware IDL token sequences match. Lexical comparison evaluates no
preprocessor conditions, imports or types. Effective Windows header closure, ABI,
callback/FD/cache/import-close lifetimes and driver binding need independent controls.

Reproduction preserves generator identity, flags, working directory, ordered include
closure, generated header/stub hashes and wire captures. The reviewed `build_idl`
recipe selects `-mdll -o BINARY_DIR`, SDK include directories and target includes in
order. Duplicate include directories are meaningful. A predicted filename or recipe
inspection does not prove resolved imports or generated bytes.

Review the applicable SDK agreement before execution or output distribution;
public QAIC terms do not establish SDK terms. Further preparation belongs on
owner-operated hosted CI.

### Public QAIC generation and wire control

The [public QAIC lock](../tools/hexagon/public-qaic.lock.json) now selects frozen
independent observations and fresh Rust encoding. The obsolete generator command,
Haskell/Cabal build, GCC mock compiler and generated-C execution paths are removed.
Original generator/compiler identities, dependency plans, IDL/imports, generated
bytes and notices remain inert replay inputs. Retired generation requests reject
before source, network, output or compiler intake.

The [retained passing wire control](evidence/hexagon-public-qaic-41171859264/provenance.json)
is a direct replay input for `windows_queue_abi.ps1`. Its fixed vector uses a synthetic
u64 handle, start scalar `0x02010000`, one 48-byte input with fields at
0/8/16/20/24/32/40 and zero padding 4–7/44–47; stop scalar `0x03000000` has null
arguments. Linux LP64 C and independent Rust agreement qualifies only that fixed
vector. Other input closures require independent replay. The candidate lock owns
prior no-go identities and limits; [supplemental provenance](evidence/hexagon-public-qaic-41169481882/provenance.json)
supplies template notices, not missing replay payloads.

The Windows control verifies the complete original retained selection and both
original C/Rust outputs, then runs fresh ARM64 Rust encoding and its independent
literal vector test. Parsed JSON is authenticated from the same bounded bytes
that are decoded. The original C harness and original Rust provider source were
restored as inert `.txt` data from their matching Git blobs; their original host
receipt lengths/digests are checked without rewriting historical provenance.
The C harness is removed from operative source. No generated C is rebuilt or
executed, and this replay supplies no fresh native C declaration or calling-
convention observation. The separate native Windows queue/header/layout/signature
and negative compiler controls remain operative. SDK equivalence, other methods,
queue/cache/callback ownership, signed computation and model/profile qualification
remain independent; owning hosted acceptance of this migration remains pending.

Queue observation schema 2 retains every C control size, alignment and member
offset, including both queue-buffer union aliases, plus all asserted packet,
cache/reference, operation, dtype and status constants. Fresh Rust layout
observations must match those complete literal expectations, alongside the
distinct timed/nonblocking mocks. The earlier abbreviated receipt omitted HTP
offsets and alignments and cannot supply a complete replacement replay. No
successful independent Windows queue capture is currently retained; keep the C
provider and negative compiler controls until an owning hosted build supplies
the complete original source/header/compiler, command and observation selection.
Schema advancement alone grants neither that missing capture nor retirement.

Captured C/header/Rust files are immutable `.txt` data with hashes and notices, not
production build inputs. Retain the complete QAIC/FastRPC/llama licenses, IDL/version
notices and template provenance. QAIC's BSD-3-Clause-Clear terms exclude a patent
grant. Artifact-service ZIP digests and locally verified retained-file hashes identify
different objects; integrity alone proves neither provenance nor execution.

## Packed arithmetic controls

The [packed projection guide](../tools/hexagon/packed-projection.md) defines original
weight/sign extraction, independent activation inputs, per-limb/plane comparisons and
ordered CPU FMA. The guarded primitive's 576-byte host tile and 640-byte aligned VTCM
destination stride are different layouts. Full-M projection preparation uses forty
original-block operations; derived work counts establish no measured performance.

The exact HMX bitplane bridge and the current tolerance-based `native-q2` serving path
are separate arithmetic contracts. The bridge's terminal cap is 24,000 attempted
operations; reset cannot replenish it. Reserve complete prompt/output/attempted work
before admission. Batching existing operations changes transport, not their charged
logical count. Persistent admission needs an explicitly reviewed partial placement
or supported lifetime design; one successful synthetic operation supplies no serving
capacity, quality or complete-request benefit verdict.
