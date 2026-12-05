#Requires -Version 7.6

param([switch]$RunnerSmoke)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$PSNativeCommandUseErrorActionPreference = $false
$PSNativeCommandArgumentPassing = 'Standard'

if (-not $IsWindows -or $env:RUNNER_ENVIRONMENT -cne 'github-hosted' -or
    [Runtime.InteropServices.RuntimeInformation]::ProcessArchitecture -ne 'Arm64') {
    throw 'Bald preparation requires a GitHub-hosted native Windows ARM64 process.'
}
if ($env:GH_TOKEN -or $env:GH_ENTERPRISE_TOKEN -or $env:GITHUB_TOKEN) {
    throw 'Bald reproduction and product builds require a credential-free environment.'
}

function Invoke-Checked([string]$Tool, [string[]]$Arguments) {
    & $Tool @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Tool exited with code $LASTEXITCODE." }
}

function Get-Sha256([string]$Path) {
    (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Test-Arm64Image([string]$Path) {
    $metadata = @(Invoke-Checked $readobj @('--file-headers', '--coff-imports', '--coff-debug-directory', $Path))
    if (-not ($metadata -match '^\s*Machine: IMAGE_FILE_MACHINE_ARM64\b')) {
        throw 'Expected a native Windows ARM64 PE image.'
    }
    if ($metadata -match '^\s*Name: (?:vcruntime|msvcp|concrt|vcomp|ucrtbase|api-ms-win-crt-|msvcr[0-9])[^\s]*\.dll\s*$') {
        throw 'Unexpected dynamic MSVC or UCRT import.'
    }
    $metadata
}

function Get-UniqueField([string[]]$Lines, [string]$Name) {
    $selected = @($Lines | Select-String -Pattern "^\s*${Name}:\s*(\S.*)$")
    if ($selected.Count -ne 1) { throw "Expected one $Name field in the metadata tool output." }
    $selected[0].Matches[0].Groups[1].Value.Trim()
}

$target = 'aarch64-pc-windows-msvc'
$stable = "1.100.0-$target"
$sdkVersion = '10.0.26100.0'
$msvcVersion = '14.44.35207'
$commit = 'a805f099c5f1914b794425e9f646c3e041f4f030'
$tree = 'd2c4a1e468e0235583133b399e1caf7b364c8c53'
$lockHash = '1de9a71885a838bc2bd5e3731ecc2c4b6ef372963d52a2e40615a6848bb2f79d'
$scratch = Join-Path ([System.IO.Path]::GetTempPath()) "Bald-ci-$env:GITHUB_RUN_ID-$env:GITHUB_RUN_ATTEMPT"
$upstream = Join-Path $scratch 'upstream'
$registry = Join-Path $scratch 'registry-home'

$receipt = [ordered]@{
    schemaVersion = 1
    runId = $env:GITHUB_RUN_ID
    runAttempt = $env:GITHUB_RUN_ATTEMPT
    imageVersion = $env:ImageVersion
    runnerRevision = $env:GITHUB_SHA
    baldRevision = $commit
    baldTree = $tree
    lockSha256 = $lockHash
    msvcVersion = $msvcVersion
    windowsSdkVersion = $sdkVersion
    status = 'preflight'
    runnerSmokeRequested = [bool]$RunnerSmoke
    builds = [ordered]@{}
    smoke = [ordered]@{}
}

try {
    $git = (Get-Command git.exe -CommandType Application | Select-Object -First 1).Source
    $rustup = (Get-Command rustup.exe -CommandType Application | Select-Object -First 1).Source
    Invoke-Checked $rustup @('toolchain', 'install', $stable, '--profile', 'minimal')
    $stableRustc = (Invoke-Checked $rustup @('which', '--toolchain', $stable, 'rustc')).Trim()
    $toolchain = Split-Path -Parent (Split-Path -Parent $stableRustc)
    $stableCargo = Join-Path $toolchain 'bin/cargo.exe'
    $receipt.stableRustcSha256 = Get-Sha256 $stableRustc
    $receipt.stableCargoSha256 = Get-Sha256 $stableCargo

    $msvc = Join-Path $env:ProgramFiles "Microsoft Visual Studio/18/Enterprise/VC/Tools/MSVC/$msvcVersion"
    $sdk = Join-Path ${env:ProgramFiles(x86)} 'Windows Kits/10'
    $readobj = (Get-Item -LiteralPath (Join-Path $env:ProgramFiles 'LLVM/bin/llvm-readobj.exe')).FullName
    $pdbutil = (Get-Item -LiteralPath (Join-Path $env:ProgramFiles 'LLVM/bin/llvm-pdbutil.exe')).FullName
    $rc = (Get-Item -LiteralPath (Join-Path $sdk "bin/$sdkVersion/arm64/rc.exe")).FullName
    $libraries = @(
        (Get-Item -LiteralPath (Join-Path $msvc 'lib/arm64')).FullName
        (Get-Item -LiteralPath (Join-Path $sdk "Lib/$sdkVersion/ucrt/arm64")).FullName
        (Get-Item -LiteralPath (Join-Path $sdk "Lib/$sdkVersion/um/arm64")).FullName
    )
    $receipt.custody = [ordered]@{
        llvmReadobjSha256 = Get-Sha256 $readobj
        llvmPdbutilSha256 = Get-Sha256 $pdbutil
        llvmReadobjVersion = @(Invoke-Checked $readobj @('--version'))
        rcSha256 = Get-Sha256 $rc
        libcmtSha256 = Get-Sha256 (Join-Path $libraries[0] 'libcmt.lib')
        libvcruntimeSha256 = Get-Sha256 (Join-Path $libraries[0] 'libvcruntime.lib')
        libucrtSha256 = Get-Sha256 (Join-Path $libraries[1] 'libucrt.lib')
        kernel32Sha256 = Get-Sha256 (Join-Path $libraries[2] 'kernel32.lib')
    }

    $receipt.status = 'stage-source-and-crates'
    $null = New-Item -ItemType Directory -Path $scratch
    $isolatedGit = @{
        GIT_CONFIG_NOSYSTEM = '1'
        GIT_CONFIG_GLOBAL = 'NUL'
        GIT_ATTR_NOSYSTEM = '1'
        GIT_NO_REPLACE_OBJECTS = '1'
    }
    $savedGit = @{}
    try {
        foreach ($name in $isolatedGit.Keys) {
            $savedGit[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
            [Environment]::SetEnvironmentVariable($name, $isolatedGit[$name], 'Process')
        }
        Invoke-Checked $git @('init', '--quiet', '--template=', $upstream)
        Invoke-Checked $git @('-C', $upstream, 'fetch', '--no-tags', '--depth=1', 'https://github.com/kevinheavey/bald.git', $commit)
        if ((Invoke-Checked $git @('-C', $upstream, 'rev-parse', 'FETCH_HEAD^{tree}')).Trim() -cne $tree) {
            throw 'Bald Git tree differs from the reviewed pin.'
        }
        Invoke-Checked $git @('-C', $upstream, '-c', 'core.autocrlf=false', 'checkout', '--detach', $commit)
    } finally {
        foreach ($name in $savedGit.Keys) {
            if ($null -eq $savedGit[$name]) {
                [Environment]::SetEnvironmentVariable($name, [NullString]::Value, 'Process')
            } else {
                [Environment]::SetEnvironmentVariable($name, $savedGit[$name], 'Process')
            }
        }
    }
    if ((Get-Sha256 (Join-Path $upstream 'Cargo.lock')) -cne $lockHash) {
        throw 'Bald Cargo.lock differs from the reviewed hash.'
    }
    $env:CARGO_HOME = $registry
    $previousRustc = $env:RUSTC
    Push-Location -LiteralPath ([Environment]::SystemDirectory)
    try {
        $env:RUSTC = $stableRustc
        Invoke-Checked $stableCargo @('fetch', '--locked', '--target', $target, '--manifest-path', (Join-Path $upstream 'Cargo.toml'))
    } finally {
        $env:RUSTC = $previousRustc
        Pop-Location
    }

    $recipe = Join-Path $PSScriptRoot 'Build-BaldPe.ps1'
    $recipeInput = @{
        SourceCheckout = $upstream
        GitPath = $git
        ToolchainRoot = $toolchain
        DependencyCache = $registry
        MsvcLibDirectory = $libraries[0]
        WindowsSdkRoot = $sdk
        WindowsSdkVersion = $sdkVersion
    }
    $receipt.recipeSha256 = Get-Sha256 $recipe
    $receipt.registryInventorySha256 = Get-Sha256 (Join-Path $PSScriptRoot 'bald-pe-registry-sha256.txt')
    foreach ($arm in @('a', 'b')) {
        $receipt.status = "offline-build-$arm"
        $build = Join-Path $scratch $arm
        & $recipe @recipeInput -OutputDirectory $build
        $exe = Join-Path $build 'target/release/bald-pe.exe'
        $buildReceipt = Get-Content -LiteralPath (Join-Path $build 'bald-pe-build.json') -Raw | ConvertFrom-Json
        $sha = Get-Sha256 $exe
        if ($sha -cne $buildReceipt.candidateSha256 -or $buildReceipt.target -cne $target -or
            $buildReceipt.sourceCommit -cne $commit -or $buildReceipt.sourceTree -cne $tree -or
            $buildReceipt.lockSha256 -cne $lockHash -or $buildReceipt.rustcSha256 -cne $receipt.stableRustcSha256 -or
            $buildReceipt.cargoSha256 -cne $receipt.stableCargoSha256) {
            throw 'Bald executable or pinned inputs differ from the build receipt.'
        }
        $metadata = @(Test-Arm64Image $exe)
        if ($metadata -match '^\s*(?:Type: .*CODEVIEW|PDBSignature:)') {
            throw 'The linker executable contains a CodeView debug record.'
        }
        $receipt.builds[$arm] = [ordered]@{
            sha256 = $sha
            bytes = (Get-Item -LiteralPath $exe).Length
            buildReceiptSha256 = Get-Sha256 (Join-Path $build 'bald-pe-build.json')
        }
    }
    $receipt.status = 'compare-offline-builds'
    if ($receipt.builds.a.sha256 -cne $receipt.builds.b.sha256) {
        throw 'The two offline Bald builds produced different executable digests.'
    }
    $bald = Join-Path $scratch 'a/target/release/bald-pe.exe'

    $receipt.status = 'prepare-runner-compiler-and-fixture'
    # Keep any side files emitted by the standalone toolchain off the source tree.
    Push-Location -LiteralPath $scratch
    try {
        $runnerToolchain = Select-String -LiteralPath (Join-Path $PSScriptRoot '../../rust-toolchain.toml') -Pattern '^channel = "(nightly-\d{4}-\d{2}-\d{2})"$'
        if ($null -eq $runnerToolchain) { throw 'Runner needs a dated Rust nightly pin.' }
        $nightly = "$($runnerToolchain.Matches[0].Groups[1].Value)-$target"
        Invoke-Checked $rustup @('toolchain', 'install', $nightly, '--profile', 'minimal')
        $rustc = (Invoke-Checked $rustup @('which', '--toolchain', $nightly, 'rustc')).Trim()
        $rustRoot = Split-Path -Parent (Split-Path -Parent $rustc)
        $lld = (Get-Item -LiteralPath (Join-Path $rustRoot "lib/rustlib/$target/bin/rust-lld.exe")).FullName
        $receipt.runnerRustc = @(Invoke-Checked $rustc @('-vV'))
        $receipt.runnerRustcSha256 = Get-Sha256 $rustc
        $receipt.runnerLldSha256 = Get-Sha256 $lld
        $fixture = Join-Path $PSScriptRoot 'hosted-smoke.rs'
        $support = Join-Path $PSScriptRoot 'hosted-smoke-support.rs'
        $resourceSource = Join-Path $PSScriptRoot 'hosted-smoke.rc'
        $resource = Join-Path $scratch 'shared.res'
        $rlib = Join-Path $scratch 'libbald_smoke_support.rlib'
        $rustFlags = @('--edition=2024', '--target', $target, '-C', 'target-feature=+crt-static', '-C', 'debuginfo=2', '-C', 'panic=unwind')
        Invoke-Checked $rc @('/nologo', "/fo$resource", $resourceSource)
        Invoke-Checked $rustc ($rustFlags + @('--crate-type=rlib', '--crate-name=bald_smoke_support', '-o', $rlib, $support))
        $receipt.inputs = [ordered]@{
            sourceSha256 = Get-Sha256 $fixture
            archiveSourceSha256 = Get-Sha256 $support
            resourceSourceSha256 = Get-Sha256 $resourceSource
            archiveSha256 = Get-Sha256 $rlib
            resourceSha256 = Get-Sha256 $resource
        }
        $env:BALD_CACHE = '0'
        $env:BALD_INCREMENTAL = '0'
        $linkFlags = @('-C', 'linker-flavor=lld-link', '-C', 'link-arg=/lldignoreenv', '-C', "link-arg=$resource")
        foreach ($path in $libraries) { $linkFlags += @('-C', "link-arg=/libpath:$path") }
        foreach ($arm in @('lld', 'bald')) {
            $receipt.status = "link-and-run-fixture-$arm"
            $destination = Join-Path $scratch $arm
            $null = New-Item -ItemType Directory -Path $destination
            $exe = Join-Path $destination 'bald_link_fixture.exe'
            $pdb = Join-Path $destination 'bald_link_fixture.pdb'
            $linker = $lld
            $armFlags = @()
            if ($arm -eq 'bald') {
                $linker = $bald
                $armFlags = @('-C', 'link-arg=--no-fork')
                if ((Get-Sha256 $bald) -cne $receipt.builds.a.sha256) { throw 'Bald changed after verification.' }
            }
            Invoke-Checked $rustc ($rustFlags + $linkFlags + $armFlags + @(
                '--crate-name=bald_link_fixture', '--extern', "bald_smoke_support=$rlib", '-C', "linker=$linker", '-o', $exe, $fixture
            ))
            $headers = @(Test-Arm64Image $exe)
            if (-not ($headers -match '\bIMAGE_DLL_CHARACTERISTICS_DYNAMIC_BASE\b') -or
                -not ($headers -match '\bIMAGE_DLL_CHARACTERISTICS_NX_COMPAT\b')) {
                throw 'The linked fixture is missing ASLR or DEP metadata.'
            }
            $pdb = (Get-Item -LiteralPath $pdb).FullName
            $symbols = @(Invoke-Checked $pdbutil @('dump', '-summary', $pdb))
            if ((Get-UniqueField $headers 'PDBGUID') -cne (Get-UniqueField $symbols 'GUID') -or
                (Get-UniqueField $headers 'PDBAge') -cne (Get-UniqueField $symbols 'Age') -or
                (Get-UniqueField $headers 'PDBFileName') -cne 'bald_link_fixture.pdb' -or
                (Get-UniqueField $symbols 'Has Debug Info') -cne 'true') {
                throw 'The fixture PDB identity or debug stream differs from its executable.'
            }
            $output = @(Invoke-Checked $exe @())
            if ($output.Count -ne 1 -or $output[0] -cne 'ARM64 fixture loaded its exact resource and unwound through its Rust archive') {
                throw 'The native fixture did not produce its expected unwind and resource observation.'
            }
            $receipt.smoke[$arm] = [ordered]@{
                imageSha256 = Get-Sha256 $exe
                pdbSha256 = Get-Sha256 $pdb
                loaderPassed = $true
                unwindPassed = $true
                resourcePassed = $true
                pdbIdentityPassed = $true
            }
        }
    } finally {
        Pop-Location
    }
    if ($RunnerSmoke) {
        Remove-Item Env:BALD_CACHE, Env:BALD_INCREMENTAL
        $receipt.status = 'runner-functional-smoke'
        $runnerInputs = @{
            Toolchain = $nightly
            CandidatePath = $bald
            CandidateSha256 = $receipt.builds.a.sha256
            BundledLldSha256 = $receipt.runnerLldSha256
            Scratch = Join-Path $env:RUNNER_TEMP 'BaldRunner'
        }
        & (Join-Path $PSScriptRoot 'Test-BaldRunnerHosted.ps1') @runnerInputs
    }
    $receipt.status = 'passed'
} catch {
    $message = ($_.Exception.Message -replace '[\r\n]+', ' ').Trim().Replace($scratch, '<scratch>')
    $receipt.failure = $message.Substring(0, [Math]::Min($message.Length, 360))
    throw
} finally {
    # The disposable runner keeps raw tools, archives, executables and PDBs local.
    @('```json', ($receipt | ConvertTo-Json -Depth 8), '```') | Add-Content -LiteralPath $env:GITHUB_STEP_SUMMARY
    Write-Output ('Bald preparation receipt ' + ($receipt | ConvertTo-Json -Depth 8 -Compress))
}
