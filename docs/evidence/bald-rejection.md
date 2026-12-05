# Bald linker rejection

On 2026-12-04, Runner retained bundled `rust-lld` for both Snapdragon X1 and
X2 after a source-built Bald candidate passed compatibility checks but failed
the predeclared X2 performance threshold. The experiment is closed.

## Measured result

The owner-authorized comparison on Snapdragon X2 Elite Extreme X2E94100
(Windows build 28000) used Runner revision
`dbf5a283154da620c745b66aa9386b12a2d70614` and Rust nightly-2026-11-29
(`6181cc4f077f1a16ce605e297173b01c6ddff553`). One offline LLD dependency
seed preceded four warm broker rebuilds in LLD, Bald, Bald, LLD order.
The final binary unit used the selected linker, with shared dependency
artifacts, pair-specific metadata and the same production compiler options.
Bald cache reuse, incremental linking and worker forking were disabled.

| Arm | Linker | Cargo wall (s) | Rustc linker phase (s) |
| --- | --- | ---: | ---: |
| 1 | rust-lld | 4.188693900 | 0.3847225 |
| 2 | Bald | 5.401633000 | 1.7465674 |
| 3 | Bald | 4.000657000 | 0.3448950 |
| 4 | rust-lld | 4.062213900 | 0.3638193 |
| Mean | rust-lld | 4.125454 | 0.374271 |
| Mean | Bald | 4.701145 | 1.045731 |

Bald took about 14% more total rebuild time and 2.8 times the linker-phase time
on average. The two paired wall gains (LLD minus Bald) were -1.212939 and
0.061557 seconds, with 1.400976 seconds of within-linker drift. Linker-phase
gains were -1.361845 and 0.018924 seconds, with 1.401672 seconds of drift.
The adoption rule required both gains to exceed the observed drift for each
metric. Neither metric passed. The first Bald invocation was included, and
startup and OS cache effects were unmeasured. Two pairs on one broker workload
offer limited evidence about variability. X1 and larger builds remain unmeasured.

All four builds exited 0 with empty Jobs. The PE/PDB checks matched hardening,
199 imported symbols and 14,427 unwind records, and each PDB matched its CodeView ID.
All power endpoints (including seed, each arm, cleanup and retention) recorded
AC online, Battery Saver off and 100% charge. Continuous power was unobserved.
The fixed workload took 104.57 seconds including setup, four rebuilds, cleanup
and evidence retention (880-second estimate, 900-second allowance). Runner and
build scratch were removed, the owned Jobs were empty and the temporary runner
registration was absent. An earlier attempt stopped during the baseline seed
with one unidentified surviving Job member and collected zero timed arms.
It closed after 83.43 seconds under the same allowance, with AC online, Battery
Saver off and 99% charge at all recorded endpoints. Explicitly pinning the host
linker and improving strict exit diagnostics addressed the configuration gap.

## Candidate and compatibility

The evaluated `bald-pe` 1.0.0 came from [upstream source a805f099](https://github.com/kevinheavey/bald/tree/a805f099c5f1914b794425e9f646c3e041f4f030),
tree `d2c4a1e468e0235583133b399e1caf7b364c8c53`, with default features disabled.
Its `Cargo.lock` SHA-256 was
`1de9a71885a838bc2bd5e3731ecc2c4b6ef372963d52a2e40615a6848bb2f79d`.
Offline builds used 43 checksum-verified registry archives, Rust 1.100.0 and
LLVM 23.1.5, MSVC 14.44.35207 and Windows SDK 10.0.26100.0. Hosted and local
builds reproduced the 17,831,936-byte static CRT candidate with SHA-256
`7f5267446ddd5df29fe065038ccc202a5aea0ada2951f2bbabd06d7bf88d5eae`.
The compared bundled `rust-lld` SHA-256 was
`da316690344c38596353e132b599a1ef5e8baea856f31f3755aa549fb26dce52`.
Hosted ARM64 fixtures, real broker loading, static CRT, PDB and portable
package smoke checks passed. Actual-model and clean-machine package acceptance
were outside this experiment.

The source review and reproducible build established controlled inputs for
the tested native COFF route. Embedded MSVC `libcmt.lib` and `libvcruntime.lib`
redistribution rights remained unresolved, and the candidate was never
publicly distributed. [Visual Studio 2022 redistribution](https://learn.microsoft.com/en-us/visualstudio/releases/2022/redistribution#visual-c-runtime-files)
