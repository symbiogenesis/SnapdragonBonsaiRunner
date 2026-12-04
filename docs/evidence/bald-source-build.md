# Bald PE offline build reproducibility

On December 4, 2026, two offline release builds of `bald-pe` completed on
native Windows ARM64. Both produced 17,735,680-byte ARM64 executables with
identical `.text` sections. The SHA-256 digests differed, so the trial did
not qualify a candidate for adoption.

| Clean build | Exit | Executable SHA-256 |
| --- | --- | --- |
| A | 0 | `d50505763c9e3451c96db77ee4055c2930cd11c9448632fbeeff9f34f3c2abd1` |
| B | 0 | `83a9b226cb24d0f430a389109380a6c296995551e7396419f22f5fc8f161cce9` |

The files differed at 20 bytes. The four differing bytes in the COFF header
and eight bytes in the two debug-directory timestamps accompany eight
differing bytes in the CodeView PDB identifier. Both images referenced
`bald_pe.pdb`. The [recipe](../../tools/linker/Build-BaldPe.ps1) now explicitly
requests `/DEBUG:NONE` for building the linker itself. The revised flags
produced an ARM64 Rust fixture with no PDB file or CodeView entry. The linker
itself has yet to be rebuilt with those flags. [LLVM COFF driver](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.5/lld/COFF/Driver.cpp#L1672-L1703)

Both arms used the original recipe in Runner commit `3889d1a1`, Bald source
`a805f099c5f1914b794425e9f646c3e041f4f030`, tree
`d2c4a1e468e0235583133b399e1caf7b364c8c53` and `Cargo.lock` SHA-256
`1de9a71885a838bc2bd5e3731ecc2c4b6ef372963d52a2e40615a6848bb2f79d`.
Both matched all 43 staged registry archive digests and used Rust 1.100.0
(`0ef1bc386059596dada8fb65b50425aab2ea637a`) with bundled LLVM 23.1.5.
The build requested the ARM64 MSVC 14.44.35207 libraries and Windows SDK
10.0.26100.0 through `LIB`. The revised recipe passes the chosen library
paths directly because `rustc` can supply a discovered `LIB` value.

The fixed workload was two offline release builds in separate source,
Cargo home and target directories, then exact executable comparison and
cleanup. The predeclared allowance was 12 minutes with an 11½-minute
estimate for two cold release builds and observations. The supervised arms
took 158.14 seconds including their setup and process exits.

The Snapdragon X2 Elite Extreme showed AC disconnected and Battery Saver
off at all six snapshots. Overall charge was 41% before and 38% after,
with 41% to 38% in arm A and 38% at both ends of arm B. These observations
do not establish uninterrupted power stability. No performance comparison,
candidate execution or repeat build was performed. The executable images,
build trees and transient logs were discarded after comparison.
