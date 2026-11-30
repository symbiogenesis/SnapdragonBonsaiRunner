# Runtime source candidates

The headless-startup patch, manifest and immutable receipt preserve the original
candidate and its replay inputs. Runtime changes require a reviewed upstream
release and a separate Runner lock update.

## Headless UCRT argv candidate

The [patch](headless-ucrt-argv.patch), [manifest](headless-ucrt-argv.json) and
[model-free receipt](headless-ucrt-argv.evidence.json) record the candidate
and startup fixture. They bind source, compiler, binary, dependency and
supervision identities; Runner's runtime lock remains separate.

The patch targets MIT-licensed Prism
[`73bfe6cc485554822f80c473a3c0c4f25e80f41b`](https://github.com/PrismML-Eng/llama.cpp/tree/73bfe6cc485554822f80c473a3c0c4f25e80f41b).
It replaces MSVC/clang-cl `CommandLineToArgvW` argument repair and its `SHELL32.dll`
import with UCRT wide-argv initialization through `_configure_wide_argv`,
`__p___wargv` and `__p___argc`. A thread-safe static borrows one startup table,
preventing repeated configuration from leaking the previous allocation.
Wildcard expansion stays disabled, UTF-8 conversion/count repair is preserved,
and configuration failure retains empty repair. MinGW keeps shell parsing and
`LocalFree`.

Compatibility covers Runner's `ProcessSpec` encoding. Arbitrary raw command
lines, wildcard-expanding CRTs and other toolchains require separate review.

### Validation scope

The manifest and immutable model-free receipt identify the original compiler,
source patch, binary and native mitigation checks. Model loading, numerical
equivalence, actual-model state, adapters and performance remain separate gates.

The argument fixture exercises Unicode, quoting, backslashes, whitespace and literal
wildcards without loading a model. Every launch must require effective Win32k,
extension-point and unsafe-image denial, a one-process 512 MiB Job, ten-second
process deadline, 64 KiB output bounds and artifact handles held through teardown.
Version/argument success supplies no inference or power verdict.

The owning runtime must review/integrate/build a CPU release and qualify model loading,
Unicode paths, continuation/state, adapters and cancellation under production
containment before a Runner lock update and settled-main X2 CI preflight/thread screen.
The retained checks are model-free and establish no speed, memory, energy or promotion
verdict. Benchmarks and full suites remain CI-only.

### Historical hosted headless comparator

The retired `build-tools headless-publisher` operation applied this patch to the
verified source archive in the producing revision. It built `llama-completion`,
`llama-server`, `llama-bench` and the argument fixture. Historical replay uses
the exact archived candidate from that build.

The compiler archive and its ARM64 executables reuse the retained LLVM 23.1.4
identities. The build recorded its hosted image, installed MSVC/SDK, compiler,
supervisor, CMake flags/cache and all packaged file digests. It used four compile
jobs and the publisher toolchain's global `armv8.7-a` and floating-point flags.
It enabled shared CPU libraries and disabled dynamic backend loading, OpenMP,
optional accelerators, UI, TLS fetching and subprocess support.
Numerical and performance qualification remain pending.

A bounded static PE audit checked every candidate EXE/DLL, including normal and
delay imports, then followed mandatory system imports through the hosted image's
API-set mapping. GUI modules caused rejection. The report retained optional
Windows delay imports. Export forwarders and runtime `LoadLibrary` calls were
outside the audit's scope. Effective mitigations required a separate startup probe.

On the hosted runner, completion/server received `--version` and the benchmark
tool received `--help`. Seven argument fixtures parsed their inputs without
loading the model paths. The supervisor retained candidate artifact handles
through a one-process 512 MiB Job, ten-second deadline and 64 KiB output bounds.
The fixture required effective Win32k, extension-point and unsafe-image denial.
The preparation child ran these probes with Actions credentials removed.

The resulting artifact is a source-bound candidate for review, not an installed
runtime or a model speed result. A passed hosted preparation still needs a
separately authorized owner-device trial within the existing five-minute total
budget and the independent numerical, adapter, resource and quality gates before
any release or lock update.

### Historical bounded X2 model-free startup

The retired `publisher-startup` command belongs to the original assessment
revision. For the historical command record below, the prebuilt tool is from
that revision and the candidate is the exact archived hosted package.
The compiled [frozen receipt](../../tools/bonsai/tests/fixtures/publisher-startup-v1.json) pins the package identities, rejects
extra/missing or redirected bundle entries, and supplies every pinned file to native
verification with handles retained through worker teardown. It runs the same ten fixed
version/help/argument probes through the ordinary required headless supervisor, without
model artifacts or runtime overrides. The owner X2 identity, supervisor digest, source,
hosted artifact, exact probes and bounded supervision receipts are retained separately.

```powershell
$request = 'C:/external/startup-request.json'
@{ candidateDirectory='C:/external/archived-candidate/candidate'
   outputDirectory='C:/external/fresh-startup-evidence'; workBudgetSeconds=60 } |
    ConvertTo-Json | Set-Content -LiteralPath $request -Encoding utf8NoBOM
& 'C:/external/prebuilt/bonsai-tools.exe' publisher-startup --request $request
```

The aggregate allowance includes setup, file verification, probes and owned teardown,
reserving ten seconds for reporting. Each worker has a ten-second deadline, a
one-process 512 MiB Job and 64 KiB per-stream output bounds. Budget exhaustion or a
failed probe stops the remaining probes and retains their pending status. No downloads,
local builds, production bundle replacement, model inference or benchmark runs occur.
Charge this capture together with all other owner-device work against the same
five-minute total. A pass establishes only these exact model-free startup invocations;
model loading, Unicode model paths, numerics, adapters, cancellation, release integration
and the settled-main thread screen remain separate gates.

### Historical X2 candidate model smoke

The same command accepts `modelSmoke: true` with `dataDirectory`
to replace the ten model-free probes with one original-PQ2 completion. This
requires the exact reviewed hosted bundle and a prebuilt supervisor; it downloads
and builds nothing. It retains the compiled Swift CPU control, 8K context,
11.5 GiB Job ceiling, 15.5 GiB physical admission and 4 GiB available-memory floor.
Only the output cap (four tokens), a request to disable thinking and diagnostic counter
collection differ from that control. No adapter or alternative model is accepted.

```powershell
$request = 'C:/external/model-smoke-request.json'
@{ candidateDirectory='C:/external/archived-candidate/candidate'
   outputDirectory='C:/external/fresh-model-smoke'; workBudgetSeconds=90
   modelSmoke=$true; dataDirectory='C:/external/provisioned-data' } |
    ConvertTo-Json | Set-Content -LiteralPath $request -Encoding utf8NoBOM
& 'C:/external/prebuilt/bonsai-tools.exe' publisher-startup --request $request
```

The allowance includes verification of every candidate file and the 7.2 GB model,
loading, inference and owned teardown. Admission requires at least sixty seconds
of native allowance, preserving a worker deadline of twenty-four to thirty seconds,
twenty-four seconds for verification and eleven for teardown, plus the native-call
margin. A shorter remaining budget leaves the
gate pending. Charge this allowance together with every other owner-device trial
against the five-minute total.

A pass requires successful owned exit, hidden prompt echo, nonempty output and
unique positive prompt, sampler and decode-evaluation counters from the pinned
logger. The receipt distinguishes actual inference observations from executable
creation and records the cap separately from sampled tokens. The single response
does not qualify exact 8K occupancy, complete state, numerical parity, adapters,
cancellation, quality, speed or release/pin promotion. Diagnostic timing lines are
retained only as execution evidence; no performance comparison is evaluated.
Requested reasoning controls do not establish the embedded template's effective
thinking mode; that remains separately unqualified.
