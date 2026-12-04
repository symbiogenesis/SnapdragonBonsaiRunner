#Requires -Version 7.6
<#
.SYNOPSIS
Build the pinned Bald PE linker for native Windows ARM64.
.DESCRIPTION
Run with pwsh -NoProfile -File on a disconnected builder. SourceCheckout
supplies the pinned Git objects. Build inputs are extracted from those objects.
GitPath names an installed Git executable. ToolchainRoot is the official Rust
1.100.0 ARM64 installation directory, excluding the rustup proxy directory.

DependencyCache is a separately staged Cargo home containing the crates.io
sparse index and original .crate archives from cargo fetch --locked for
aarch64-pc-windows-msvc. Only the index and archives enter the fresh Cargo home.
Each archive's SHA-256 is checked against the pinned Cargo.lock.

MsvcLibDirectory is the installed toolset's lib\arm64 directory.
WindowsSdkRoot and WindowsSdkVersion select installed ARM64 UCRT and UM libraries.
OutputDirectory must be a new directory. Its target\release\bald-pe.exe is the
candidate. bald-pe-build.json records inputs and the candidate's SHA-256.
VerifyInputsOnly runs the staging and identity checks without a Cargo build.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$SourceCheckout,
    [Parameter(Mandatory)][string]$GitPath,
    [Parameter(Mandatory)][string]$ToolchainRoot,
    [Parameter(Mandatory)][string]$DependencyCache,
    [Parameter(Mandatory)][string]$MsvcLibDirectory,
    [Parameter(Mandatory)][string]$WindowsSdkRoot,
    [Parameter(Mandatory)][ValidatePattern('^\d+\.\d+\.\d+\.\d+$')][string]$WindowsSdkVersion,
    [Parameter(Mandatory)][string]$OutputDirectory,
    [switch]$VerifyInputsOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$PSNativeCommandArgumentPassing = 'Standard'

$commit = 'a805f099c5f1914b794425e9f646c3e041f4f030'
$tree = 'd2c4a1e468e0235583133b399e1caf7b364c8c53'
$lockHash = '1de9a71885a838bc2bd5e3731ecc2c4b6ef372963d52a2e40615a6848bb2f79d'
$rustRelease = '1.100.0'
$rustCommit = '0ef1bc386059596dada8fb65b50425aab2ea637a'
$target = 'aarch64-pc-windows-msvc'
$registry = 'index.crates.io-1949cf8c6b5b557f'

function Resolve-BaldBuildPath([string]$Path, [string]$Kind) {
    $item = Get-Item -LiteralPath $Path
    if (($Kind -eq 'directory') -ne $item.PSIsContainer) {
        throw "Expected a $Kind at $Path"
    }

    $item.FullName
}

function Get-BaldBuildHash([string]$Path) {
    (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Invoke-BaldBuildCommand([string]$ProgramPath, [string[]]$Arguments) {
    & $ProgramPath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$ProgramPath exited with code $LASTEXITCODE."
    }
}

if (-not $IsWindows -or [Runtime.InteropServices.RuntimeInformation]::OSArchitecture -ne 'Arm64') {
    throw 'This recipe requires native Windows ARM64.'
}

$checkout = Resolve-BaldBuildPath $SourceCheckout directory
$git = Resolve-BaldBuildPath $GitPath file
$toolchain = Resolve-BaldBuildPath $ToolchainRoot directory
$cargoBin = Resolve-BaldBuildPath (Join-Path $toolchain 'bin/cargo.exe') file
$rustc = Resolve-BaldBuildPath (Join-Path $toolchain 'bin/rustc.exe') file
$rustcDriver = Resolve-BaldBuildPath (Join-Path $toolchain 'bin/rustc_driver-871bbe00b4ea3ef9.dll') file
$linker = Resolve-BaldBuildPath (Join-Path $toolchain "lib/rustlib/$target/bin/rust-lld.exe") file
$rustToolHashes = [ordered]@{
    rustc = Get-BaldBuildHash $rustc
    rustcDriver = Get-BaldBuildHash $rustcDriver
    cargo = Get-BaldBuildHash $cargoBin
    rustLld = Get-BaldBuildHash $linker
}
$expectedRustToolHashes = @{
    rustc = '56d3fac1fdfc982e64b910f3031cc86c53ed7a2a8f6b6c6c1dc0674a665571c2'
    rustcDriver = '079624b14e6b2ca881c299ba50c87530bde7d10270ac988f0d25001098de6b9f'
    cargo = '39c6765d046481ce3246d2c1d97faedf01289ccc39df554485217c87289df746'
    rustLld = '0145d1bce419152b4cdb182ad6062c6916de60923fc486433eb9c843659ed92f'
}
foreach ($name in $expectedRustToolHashes.Keys) {
    if ($rustToolHashes[$name] -cne $expectedRustToolHashes[$name]) {
        throw "Unexpected $name SHA-256 for the Rust 1.100.0 ARM64 builder."
    }
}
$sdk = Resolve-BaldBuildPath $WindowsSdkRoot directory
$libraryPaths = @(
    Resolve-BaldBuildPath $MsvcLibDirectory directory
    Resolve-BaldBuildPath (Join-Path $sdk "Lib/$WindowsSdkVersion/ucrt/arm64") directory
    Resolve-BaldBuildPath (Join-Path $sdk "Lib/$WindowsSdkVersion/um/arm64") directory
)
$staticLibraries = [ordered]@{
    'libcmt.lib' = Get-BaldBuildHash (Join-Path $libraryPaths[0] 'libcmt.lib')
    'libvcruntime.lib' = Get-BaldBuildHash (Join-Path $libraryPaths[0] 'libvcruntime.lib')
    'libucrt.lib' = Get-BaldBuildHash (Join-Path $libraryPaths[1] 'libucrt.lib')
}
$cache = Resolve-BaldBuildPath $DependencyCache directory
$cachedArchives = Resolve-BaldBuildPath (Join-Path $cache "registry/cache/$registry") directory
$cachedIndex = Resolve-BaldBuildPath (Join-Path $cache "registry/index/$registry") directory
$output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory)
if (Test-Path -LiteralPath $output) {
    throw "Output directory already exists. Use a new directory: $output"
}

$systemDirectory = [Environment]::SystemDirectory
$windows = Split-Path -Parent $systemDirectory
$tar = Resolve-BaldBuildPath (Join-Path $systemDirectory 'tar.exe') file
# Cargo reads configuration from the invocation directory and its ancestors.
# Use an OS directory outside the checkout and user profile.
for ($parent = Get-Item -LiteralPath $systemDirectory; $null -ne $parent; $parent = $parent.Parent) {
    foreach ($name in @('config', 'config.toml')) {
        if (Test-Path -LiteralPath (Join-Path $parent.FullName ".cargo/$name")) {
            throw "Unexpected Cargo configuration under $($parent.FullName)."
        }
    }
}

$shaList = Join-Path $PSScriptRoot 'bald-pe-registry-sha256.txt'
$archiveHashes = @{}
foreach ($line in Get-Content -LiteralPath $shaList) {
    $sha, $filename = $line -split '  ', 2
    $archiveHashes.Add($filename, $sha)
}

$source = Join-Path $output 'source'
$buildCargoHome = Join-Path $output 'cargo-home'
$buildRegistryCache = Join-Path $buildCargoHome "registry/cache/$registry"
$buildRegistryIndex = Join-Path $buildCargoHome 'registry/index'
$buildTarget = Join-Path $output 'target'
$buildTemp = Join-Path $output 'temp'
$sourceTar = Join-Path $output 'source.tar'
$receiptPath = Join-Path $output 'bald-pe-build.json'
$null = New-Item -ItemType Directory -Path $source, $buildRegistryCache, $buildRegistryIndex, $buildTemp
Copy-Item -LiteralPath $cachedIndex -Destination $buildRegistryIndex -Recurse
$verifiedArchives = [ordered]@{}
foreach ($archive in Get-ChildItem -LiteralPath $cachedArchives -Filter '*.crate' -File | Sort-Object Name) {
    $expected = $archiveHashes[$archive.Name]
    if ($null -eq $expected) {
        throw "Archive is absent from the pinned Cargo.lock: $($archive.Name)"
    }

    $destination = Join-Path $buildRegistryCache $archive.Name
    Copy-Item -LiteralPath $archive.FullName -Destination $destination
    $actual = Get-BaldBuildHash $destination
    if ($actual -cne $expected) {
        throw "Archive SHA-256 differs from Cargo.lock: $($archive.Name)"
    }

    $verifiedArchives.Add($archive.Name, $actual)
}
if ($verifiedArchives.Count -eq 0) {
    throw 'DependencyCache contains no crate archives.'
}

$compilerFlags = @(
    '-C', "linker=$linker",
    '-C', 'linker-flavor=lld-link',
    # Keep the build helper independent of an app-local Visual C++ runtime DLL.
    '-C', 'target-feature=+crt-static',
    '-C', 'link-arg=/Brepro',
    # Suppress the candidate's CodeView/PDB record, which varied across builds.
    '-C', 'link-arg=/DEBUG:NONE',
    # rustc can replace LIB with the paths it finds in Visual Studio.
    '-C', 'link-arg=/lldignoreenv',
    "--remap-path-prefix=$output=/bald/build",
    "--remap-path-prefix=$source=/bald/source",
    "--remap-path-prefix=$buildCargoHome=/bald/dependencies",
    "--remap-path-prefix=$toolchain=/bald/rust-toolchain"
    foreach ($libraryPath in $libraryPaths) {
        '-C'
        "link-arg=/libpath:$libraryPath"
    }
)
$buildEnvironment = @{
    SystemRoot = $windows
    WINDIR = $windows
    ComSpec = Join-Path $systemDirectory 'cmd.exe'
    PATH = "$(Split-Path -Parent $rustc);$systemDirectory"
    PATHEXT = '.COM;.EXE;.BAT;.CMD'
    TEMP = $buildTemp
    TMP = $buildTemp
    LIB = $libraryPaths -join ';'
    GIT_CONFIG_NOSYSTEM = '1'
    GIT_CONFIG_GLOBAL = 'NUL'
    GIT_ATTR_NOSYSTEM = '1'
    GIT_NO_REPLACE_OBJECTS = '1'
    CARGO_HOME = $buildCargoHome
    CARGO_ENCODED_RUSTFLAGS = $compilerFlags -join [char]0x1f
    CARGO_PROFILE_RELEASE_DEBUG = '0'
    CARGO_PROFILE_RELEASE_STRIP = 'debuginfo'
    CARGO_PROFILE_RELEASE_INCREMENTAL = 'false'
    RUSTC = $rustc
}

$previousEnvironment = [Environment]::GetEnvironmentVariables('Process')
Push-Location -LiteralPath $systemDirectory
try {
    foreach ($key in $previousEnvironment.Keys) {
        [Environment]::SetEnvironmentVariable($key, [NullString]::Value, 'Process')
    }
    foreach ($key in $buildEnvironment.Keys) {
        [Environment]::SetEnvironmentVariable($key, $buildEnvironment[$key], 'Process')
    }

    # libc's build script probes for emcc.bat, even on Windows ARM64.
    if (Get-Command emcc.bat -CommandType Application -ErrorAction SilentlyContinue) {
        throw 'Unexpected emcc.bat on the builder search path.'
    }

    $checkoutGitPath = $checkout.Replace('\', '/')
    $gitArguments = @(
        '-C', $checkout, '-c', "safe.directory=$checkoutGitPath", '-c', 'core.attributesFile=NUL'
    )
    $resolvedTree = Invoke-BaldBuildCommand $git ($gitArguments + @('rev-parse', '--verify', "$commit^{tree}"))
    if ($resolvedTree -cne $tree) {
        throw "Unexpected Bald Git tree: $resolvedTree"
    }

    $localAttributes = Invoke-BaldBuildCommand $git ($gitArguments + @(
        'rev-parse', '--path-format=absolute', '--git-path', 'info/attributes'
    ))
    if (Test-Path -LiteralPath $localAttributes) {
        throw "Checkout-local archive attribute overrides are present: $localAttributes"
    }

    Invoke-BaldBuildCommand $git ($gitArguments + @('archive', '--format=tar', "--output=$sourceTar", $commit))
    Invoke-BaldBuildCommand $tar @('-xf', $sourceTar, '-C', $source)
    $lockedManifest = Join-Path $source 'Cargo.lock'
    if ((Get-BaldBuildHash $lockedManifest) -cne $lockHash) {
        throw "Unexpected Bald Cargo.lock SHA-256: $lockedManifest"
    }

    $rustIdentity = @(Invoke-BaldBuildCommand $rustc @('-vV'))
    if ($rustIdentity -cnotcontains "release: $rustRelease" -or
        $rustIdentity -cnotcontains "commit-hash: $rustCommit" -or
        $rustIdentity -cnotcontains "host: $target") {
        throw "Unexpected rustc identity: $($rustIdentity -join ', ')"
    }

    $cargoIdentity = Invoke-BaldBuildCommand $cargoBin @('--version')
    if (-not $cargoIdentity.StartsWith("cargo $rustRelease ")) {
        throw "Unexpected Cargo identity: $cargoIdentity"
    }

    if ($VerifyInputsOnly) {
        Write-Output "Verified Bald $commit and $($verifiedArchives.Count) locked crate archives with $cargoIdentity."
        return
    }

    # Once the native host is verified, omitting --target applies the same
    # linker and path flags to build scripts and proc macros.
    $cargoArguments = @(
        'build', '--frozen', '--release', '--package', 'bald-pe',
        '--no-default-features', '--bin', 'bald-pe', '--target-dir', $buildTarget,
        '--manifest-path', (Join-Path $source 'Cargo.toml')
    )
    Invoke-BaldBuildCommand $cargoBin $cargoArguments
    $candidate = Resolve-BaldBuildPath (Join-Path $buildTarget 'release/bald-pe.exe') file

    [ordered]@{
        sourceCommit = $commit
        sourceTree = $tree
        lockSha256 = $lockHash
        recipeSha256 = Get-BaldBuildHash $PSCommandPath
        crateInventorySha256 = Get-BaldBuildHash $shaList
        crateArchives = $verifiedArchives
        target = $target
        rustc = $rustIdentity
        rustcSha256 = $rustToolHashes.rustc
        rustcDriverSha256 = $rustToolHashes.rustcDriver
        cargo = $cargoIdentity
        cargoSha256 = $rustToolHashes.cargo
        rustLldSha256 = $rustToolHashes.rustLld
        windowsSdkVersion = $WindowsSdkVersion
        libraryPaths = $libraryPaths
        staticCrtLibraries = $staticLibraries
        cargoArguments = $cargoArguments
        compilerFlags = $compilerFlags
        candidatePath = $candidate
        candidateSha256 = Get-BaldBuildHash $candidate
    } | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $receiptPath -Encoding utf8NoBOM
}
finally {
    foreach ($key in $buildEnvironment.Keys) {
        [Environment]::SetEnvironmentVariable($key, [NullString]::Value, 'Process')
    }
    foreach ($key in $previousEnvironment.Keys) {
        [Environment]::SetEnvironmentVariable($key, $previousEnvironment[$key], 'Process')
    }
    Pop-Location
}
Get-Item -LiteralPath $receiptPath
