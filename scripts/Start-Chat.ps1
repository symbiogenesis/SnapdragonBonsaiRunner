#Requires -Version 7.6

<#
.SYNOPSIS
Launches native chat with the Rust inference engine development default.
.DESCRIPTION
Automatically builds or refreshes bonsai-tools from this checkout when -ToolPath
and BONSAI_TOOLS_PATH are omitted, then launches native chat. Rust owns startup
and application policy. -AsrPath uses a trusted, prebuilt ARM64 ASR companion
and skips building ASR locally.
.EXAMPLE
./scripts/Start-Chat.ps1
.EXAMPLE
./scripts/Start-Chat.ps1 -GraphicsBackend dx12
#>
[CmdletBinding()]
[OutputType([string])]
param(
    [switch]$NativeEngine,
    [Parameter(DontShow)]
    [switch]$PublisherEngine,
    [switch]$RequireBrokerPipe,
    [ValidateSet(1, 4, 8, 12)]
    [int]$NativeRowWorkers,
    [ValidateSet('disabled', 'latest', 'prompt-end-and-latest')]
    [string]$PromptReuse,
    [ValidateRange(1, 8)]
    [int]$PromptReuseCheckpoints,
    [ValidateRange(1, 9223372036854775807)]
    [long]$PromptReuseCheckpointBytes,
    [ValidateSet('f16', 'rsq4', 'rsq4kvf', 'rsq4k3v')]
    [string]$KvCache,
    [ValidateSet(8, 16, 32, 64)]
    [int]$CpuPrefillTokens,
    [ValidateSet('sequential', 'wy-f32')]
    [string]$CpuPrefillGdn,
    [ValidateSet('none', 'suffix')]
    [string]$SpecType,
    [ValidateRange(1, 8)]
    [int]$DraftMax,
    [ValidateSet('x1', 'x2')]
    [string]$CpuFamily,
    [ValidateSet('auto', 'cpu', 'vulkan', 'composite')]
    [string]$Placement,
    [ValidateSet('pq2', 'ptq1')]
    [string]$Bonsai25,
    [string]$DaisyRoseLora,
    [switch]$NoDaisyRoseLora,
    [string[]]$ExtraLora,
    [string]$CompactedFfnPlan,
    [string]$FfnCompensation,
    [switch]$NoTtsWeightEdit,
    [switch]$TtsWeightEdit,
    [switch]$NoAsrWeightEdit,
    [switch]$AsrWeightEdit,
    [string]$ResidualDirection,
    [switch]$NoResidualDirection,
    [switch]$NoMmproj,
    [ValidateSet('bonsai', 'zwz2')]
    [string]$VisionProjector,
    [ValidateSet('dx12', 'vulkan', 'gl')]
    [string]$GraphicsBackend,
    [switch]$ForceBuild,
    [string]$DataDirectory,
    [string]$ToolPath = $env:BONSAI_TOOLS_PATH,
    [string]$AsrPath,
    [Parameter(ValueFromRemainingArguments)]
    [string[]]$ExtraArguments
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

$exitCode = 0
$savedPath = [Environment]::GetEnvironmentVariable('PATH')
try {
    $repoRoot = Split-Path -LiteralPath $PSScriptRoot

    $cargoPath = (Get-Command cargo.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1)?.Source
    if (-not $cargoPath) {
        $cargoCandidates = @(
            if ($env:CARGO_HOME) { Join-Path $env:CARGO_HOME 'bin/cargo.exe' }
            if ($env:USERPROFILE) { Join-Path $env:USERPROFILE '.cargo/bin/cargo.exe' }
        )
        foreach ($candidate in $cargoCandidates) {
            if (Test-Path -LiteralPath $candidate -PathType Leaf) {
                $cargoPath = $candidate
                $cargoDirectory = Split-Path -LiteralPath $cargoPath
                $env:PATH = if ($env:PATH) { "$cargoDirectory$([IO.Path]::PathSeparator)$env:PATH" } else { $cargoDirectory }
                break
            }
        }
    }

    if (-not [string]::IsNullOrWhiteSpace($ToolPath)) {
        $ToolPath = $ToolPath.Trim()
        if (-not (Test-Path -LiteralPath $ToolPath -PathType Leaf)) {
            throw "The selected bonsai-tools executable was not found at '$ToolPath'. Correct -ToolPath or BONSAI_TOOLS_PATH, or remove the override to build and launch automatically."
        }
    } else {
        $maintenanceTarget = if ($env:LOCALAPPDATA) {
            Join-Path $env:LOCALAPPDATA 'SnapdragonBonsai/build/maintenance'
        } elseif ($DataDirectory) {
            Join-Path $DataDirectory 'build/maintenance'
        } else {
            $null
        }

        if ($cargoPath -and $maintenanceTarget) {
            $defaultTool = Join-Path $maintenanceTarget 'aarch64-pc-windows-msvc/release/bonsai-tools.exe'
            $hadCachedTool = Test-Path -LiteralPath $defaultTool -PathType Leaf
            if (-not $hadCachedTool) {
                Write-Host 'Building bonsai-tools (first-time setup; subsequent runs reuse this build)...'
            }

            $savedEnv = @{
                CARGO_UNSTABLE_CHECKSUM_FRESHNESS = [Environment]::GetEnvironmentVariable('CARGO_UNSTABLE_CHECKSUM_FRESHNESS')
                CARGO_BUILD_FINGERPRINT           = [Environment]::GetEnvironmentVariable('CARGO_BUILD_FINGERPRINT')
                RUSTUP_TOOLCHAIN                  = [Environment]::GetEnvironmentVariable('RUSTUP_TOOLCHAIN')
            }
            $pushedLocation = $false
            $buildExitCode = 1
            try {
                Push-Location -LiteralPath $repoRoot
                $pushedLocation = $true
                $env:CARGO_UNSTABLE_CHECKSUM_FRESHNESS = 'true'
                $env:CARGO_BUILD_FINGERPRINT = 'content'
                [Environment]::SetEnvironmentVariable('RUSTUP_TOOLCHAIN', [NullString]::Value)

                & $cargoPath build --locked --release --target aarch64-pc-windows-msvc --manifest-path (Join-Path $repoRoot 'Cargo.toml') --package bonsai-tools --bin bonsai-tools --target-dir $maintenanceTarget
                if ($null -ne $LASTEXITCODE) { $buildExitCode = $LASTEXITCODE }
            } finally {
                if ($pushedLocation) { Pop-Location }
                foreach ($entry in $savedEnv.GetEnumerator()) {
                    [Environment]::SetEnvironmentVariable($entry.Key, $(if ($null -eq $entry.Value) { [NullString]::Value } else { $entry.Value }))
                }
            }

            if ($buildExitCode -ne 0) {
                if ($hadCachedTool) {
                    throw "Failed to build bonsai-tools (exit code $buildExitCode). If Snapdragon Bonsai is currently running, close it before rebuilding, or pass -ToolPath to use an existing executable."
                }
                throw "Failed to build bonsai-tools (exit code $buildExitCode). See docs/development-guide.md#native-chat-app for setup instructions."
            }

            $ToolPath = $defaultTool
            if (-not $hadCachedTool) {
                Write-Host 'Starting Snapdragon Bonsai (first launch also builds the native UI and broker before opening the window)...'
            }
        } else {
            if ($env:LOCALAPPDATA) {
                foreach ($relative in @(
                    'SnapdragonBonsai/build/maintenance/aarch64-pc-windows-msvc/release/bonsai-tools.exe',
                    'SnapdragonBonsai/build/maintenance/release/bonsai-tools.exe'
                )) {
                    $cachedTool = Join-Path $env:LOCALAPPDATA $relative
                    if (Test-Path -LiteralPath $cachedTool -PathType Leaf) {
                        $ToolPath = $cachedTool
                        break
                    }
                }
            }
            if (-not $ToolPath) {
                $ToolPath = (Get-Command bonsai-tools.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1)?.Source
            }
            if (-not $ToolPath -or -not (Test-Path -LiteralPath $ToolPath -PathType Leaf)) {
                throw 'Could not find a prebuilt bonsai-tools.exe or a Rust toolchain (cargo.exe) to build it. Install Rustup (https://rustup.rs) or supply a prebuilt executable with -ToolPath or BONSAI_TOOLS_PATH. See docs/development-guide.md#native-chat-app.'
            }
        }
    }

    $resolvedTool = Resolve-Path -LiteralPath $ToolPath
    if ($resolvedTool.Provider.Name -cne 'FileSystem' -or [IO.Path]::GetExtension($resolvedTool.ProviderPath) -ine '.exe') {
        throw 'The native launcher must be a filesystem executable (.exe).'
    }
    $ToolPath = $resolvedTool.ProviderPath

    $launchArguments = [Collections.Generic.List[string]]@('chat', '--repository-root', $repoRoot)
    if ($DataDirectory) { $launchArguments.AddRange([string[]]@('--data-directory', $DataDirectory)) }
    if ($AsrPath) { $launchArguments.AddRange([string[]]@('--asr-path', $AsrPath)) }
    if ($ForceBuild) { $launchArguments.Add('--force-build') }
    if ($NativeEngine) { $launchArguments.Add('--native-engine') }
    if ($PublisherEngine) { $launchArguments.Add('--publisher-engine') }
    if ($RequireBrokerPipe) { $launchArguments.Add('--require-broker-pipe') }
    if ($PSBoundParameters.ContainsKey('NativeRowWorkers')) { $launchArguments.AddRange([string[]]@('--native-row-workers', [string]$NativeRowWorkers)) }
    if ($Bonsai25) { $launchArguments.AddRange([string[]]@('--bonsai-2-5', $Bonsai25.ToLowerInvariant())) }
    if ($DaisyRoseLora) { $launchArguments.AddRange([string[]]@('--daisyrose-lora', $DaisyRoseLora)) }
    if ($NoDaisyRoseLora) { $launchArguments.Add('--no-daisyrose-lora') }
    foreach ($adapter in $ExtraLora) { $launchArguments.AddRange([string[]]@('--extra-lora', $adapter)) }
    if ($CompactedFfnPlan) { $launchArguments.AddRange([string[]]@('--compacted-ffn-plan', $CompactedFfnPlan)) }
    if ($FfnCompensation) { $launchArguments.AddRange([string[]]@('--ffn-compensation', $FfnCompensation)) }
    if ($NoTtsWeightEdit) { $launchArguments.Add('--no-tts-weight-edit') }
    if ($TtsWeightEdit) { $launchArguments.Add('--tts-weight-edit') }
    if ($NoAsrWeightEdit) { $launchArguments.Add('--no-asr-weight-edit') }
    if ($AsrWeightEdit) { $launchArguments.Add('--asr-weight-edit') }
    if ($ResidualDirection) { $launchArguments.AddRange([string[]]@('--residual-direction', $ResidualDirection)) }
    if ($NoResidualDirection) { $launchArguments.Add('--no-residual-direction') }
    if ($NoMmproj) { $launchArguments.Add('--no-mmproj') }
    if ($VisionProjector) { $launchArguments.AddRange([string[]]@('--vision-projector', $VisionProjector.ToLowerInvariant())) }
    if ($GraphicsBackend) { $launchArguments.AddRange([string[]]@('--graphics-backend', $GraphicsBackend.ToLowerInvariant())) }
    if ($PSBoundParameters.ContainsKey('PromptReuse')) { $launchArguments.AddRange([string[]]@('--prompt-reuse', $PromptReuse.ToLowerInvariant())) }
    if ($PSBoundParameters.ContainsKey('PromptReuseCheckpoints')) { $launchArguments.AddRange([string[]]@('--prompt-reuse-checkpoints', [string]$PromptReuseCheckpoints)) }
    if ($PSBoundParameters.ContainsKey('PromptReuseCheckpointBytes')) { $launchArguments.AddRange([string[]]@('--prompt-reuse-checkpoint-bytes', [string]$PromptReuseCheckpointBytes)) }
    if ($KvCache) { $launchArguments.AddRange([string[]]@('--kv-cache', $KvCache.ToLowerInvariant())) }
    if ($PSBoundParameters.ContainsKey('CpuPrefillTokens')) { $launchArguments.AddRange([string[]]@('--cpu-prefill-tokens', [string]$CpuPrefillTokens)) }
    if ($CpuPrefillGdn) { $launchArguments.AddRange([string[]]@('--cpu-prefill-gdn', $CpuPrefillGdn.ToLowerInvariant())) }
    if ($SpecType) { $launchArguments.AddRange([string[]]@('--spec-type', $SpecType.ToLowerInvariant())) }
    if ($PSBoundParameters.ContainsKey('DraftMax')) { $launchArguments.AddRange([string[]]@('--draft-max', [string]$DraftMax)) }
    if ($CpuFamily) { $launchArguments.AddRange([string[]]@('--cpu-family', $CpuFamily.ToLowerInvariant())) }
    if ($Placement) { $launchArguments.AddRange([string[]]@('--placement', $Placement.ToLowerInvariant())) }
    if ($ExtraArguments) { $launchArguments.AddRange($ExtraArguments) }

    & $ToolPath @launchArguments
    $exitCode = if ($null -ne $LASTEXITCODE) { $LASTEXITCODE } else { 0 }
} finally {
    [Environment]::SetEnvironmentVariable('PATH', $(if ($null -eq $savedPath) { [NullString]::Value } else { $savedPath }))
}
exit $exitCode
