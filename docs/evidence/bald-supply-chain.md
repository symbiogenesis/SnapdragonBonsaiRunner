# Bald PE supply chain and notices

This review covers [Bald source a805f099](https://github.com/kevinheavey/bald/tree/a805f099c5f1914b794425e9f646c3e041f4f030)
and the native Windows ARM64 `bald-pe` 1.0.0 build with its default features disabled.
The [offline recipe](../../tools/linker/Build-BaldPe.ps1) binds the Git tree,
lockfile, Cargo archives and Rust 1.100.0 identity. The upstream binary archives
have release checksums. The reviewed upstream release workflow does not
attest the native executable, and installs Windows LLVM from a rolling MSYS2
repository. Runner's build uses source and checksum-verified crate archives.
[Bald release workflow](https://github.com/kevinheavey/bald/blob/a805f099c5f1914b794425e9f646c3e041f4f030/.github/workflows/npm-release.yml#L97-L169)

## Redistribution

The ARM64 Cargo unit graph for the pinned source and feature selection identified
35 registry packages and two vendored Rayon forks reachable through the link
graph after omitting build scripts and procedural macro units. This is a
conservative notice inventory before link-time code elimination. The
[Bald PE notices](../../tools/linker/BaldPe-NOTICES.txt) preserve Bald's MIT
notice, both Rayon notices and applicable notices from the exact crate
versions. The collection also includes `bytemuck_derive` and `serde_derive`
because their generated implementations enter the compilation. The original
crate archives were checked against the pinned lockfile digests. Foldhash
0.1.5 uses Zlib. Other listed packages offer MIT. [Bald license](https://github.com/kevinheavey/bald/blob/a805f099c5f1914b794425e9f646c3e041f4f030/LICENSE)

Bald embeds GNU binutils 2.42's `pe.sc` and `pep.sc` templates into the
executable. Their Free Software Foundation notices permit redistribution when
the copyright and permission notices are preserved. Both the template and
generated script notices are included in the collection.
[Template use](https://github.com/kevinheavey/bald/blob/a805f099c5f1914b794425e9f646c3e041f4f030/crates/bald-pe-section-plan/src/lib.rs#L61-L80)
[PE notice](https://github.com/kevinheavey/bald/blob/a805f099c5f1914b794425e9f646c3e041f4f030/crates/bald-pe-section-plan/src/pe.sc)
[PE+ notice](https://github.com/kevinheavey/bald/blob/a805f099c5f1914b794425e9f646c3e041f4f030/crates/bald-pe-section-plan/src/pep.sc)

Attach the notice collection and the supplying Rust toolchain's
`share/doc/rust/COPYRIGHT-library.html` with any redistributed linker.
The reviewed Rust 1.100.0 install's copyright file is 1,512,515 bytes and has
SHA-256 `626556344c12679d7cab2c1aa2ce80de01937b62c2c88c62f0650a469be18799`.
Inspect the candidate's imports and selected runtime material before packaging.
Microsoft's terms apply separately to redistributing Visual C++ runtime
binaries. A distribution of additional build dependencies needs its own
notices, including `unicode-ident`'s Unicode-3.0 notice if distributing that
crate. Keep the build tool's notices with the tool when it is shipped.
[Rust standard library notices](https://github.com/rust-lang/rust/blob/0ef1bc386059596dada8fb65b50425aab2ea637a/COPYRIGHT)
[Microsoft redistributable terms](https://learn.microsoft.com/en-us/cpp/windows/redistributing-visual-cpp-files?view=msvc-170)

## Build and invocation trust

- The selected release build skips LLVM SDK discovery and helper compilation.
  The linker rejects LLVM bitcode requiring that helper before it discovers a
  library. Runner's Bald qualification is for native object linking. The
  shared launcher still contains other worker and plugin paths.
  [Build-time feature guard](https://github.com/kevinheavey/bald/blob/a805f099c5f1914b794425e9f646c3e041f4f030/crates/bald-lto-built/build.rs#L6-L25)
  [PE bitcode guard](https://github.com/kevinheavey/bald/blob/a805f099c5f1914b794425e9f646c3e041f4f030/crates/bald-pe-driver-lto/src/lto.rs#L285-L310)
  [Shared launcher](https://github.com/kevinheavey/bald/blob/a805f099c5f1914b794425e9f646c3e041f4f030/crates/bald-native-process/src/lib.rs#L67-L104)
- The static build-hook review covered 13 registry build scripts, both derive
  entry points and the selected first-party generators. Compiler probes
  query the pinned Rust compiler or compile checked-in Rust metadata only.
  `libc` attempts an `emcc.bat` version probe on Windows and can also probe
  FreeBSD when `LIBC_CI` is set. The recipe clears inherited settings, pins
  the compiler, checks for `emcc.bat` and limits the search path. The
  `bald-x86-features` build script returns before its C compiler call on
  Windows ARM64. Cargo's offline mode controls Cargo's own network access.
  The build environment must enforce its offline boundary independently.
  [Target-gated C probe](https://github.com/kevinheavey/bald/blob/a805f099c5f1914b794425e9f646c3e041f4f030/crates/bald-x86-features/build.rs)
- Linker settings and data affect what the build reads, runs and writes.
  Pin the candidate digest and MSVC search inputs, preserve Runner's process
  supervision, and use controlled `BALD_*` settings with cache, incremental
  linking and worker forking disabled for the comparison. Review actual
  process, DLL and file observations for the native Runner invocation. The
  source inspection does not establish the runtime behavior of the whole
  dependency closure.
  [Environment and MSVC settings](https://github.com/kevinheavey/bald/blob/a805f099c5f1914b794425e9f646c3e041f4f030/crates/bald-env/src/lib.rs#L27-L101)

For default selection, retain the corrected recipe's matching full candidate
digests and build receipts, the actual notice files shipped with any linker
binary, and the candidate-bound ARM64 load, CRT, PDB and bundle results.
The [qualification plan](../../PLAN.md#deferred-dependency-experiments) also
requires comparable final-link and end-to-end benefit on X1 and X2. Revisit
the notice and executable-input closure whenever the Bald pin, selected
features or builder toolchain changes.
