#Requires -Version 7.6
# Invoke the native release coordinator from the primary Runner checkout.
[CmdletBinding()]
param(
    [string]$Operation,
    [string]$PrismRoot,
    [string]$ReusePrismFrom,
    [switch]$Publish,
    [switch]$PublishPrismOnly,
    [switch]$RefreshRunnerSource,
    [switch]$AbandonReservation,
    [switch]$Preflight,
    [switch]$IncludePrismRuntime,
    [switch]$PublishRunnerCrates,
    [switch]$SkipPrismCrates,
    [switch]$NoWait
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$runnerRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).ProviderPath
if (-not $PrismRoot) { $PrismRoot = Join-Path $runnerRoot '../prism-inference' }
$resolvedPrismRoot = (Resolve-Path -LiteralPath $PrismRoot).ProviderPath
$releaseArguments = [Collections.Generic.List[string]]@(
    'coordinated-release', '--runner', $runnerRoot, '--prism', $resolvedPrismRoot
)
if ($PSBoundParameters.ContainsKey('Operation') -and $Operation) {
    $releaseArguments.AddRange([string[]]@('--operation', $Operation))
}
if ($PSBoundParameters.ContainsKey('ReusePrismFrom')) { $releaseArguments.AddRange([string[]]@('--reuse-prism-from', $ReusePrismFrom)) }
if ($Publish) { $releaseArguments.Add('--publish') }
if ($PublishPrismOnly) { $releaseArguments.Add('--publish-prism-only') }
if ($RefreshRunnerSource) { $releaseArguments.Add('--refresh-runner-source') }
if ($AbandonReservation) { $releaseArguments.Add('--abandon-reservation') }
if ($Preflight) { $releaseArguments.Add('--preflight') }
if ($IncludePrismRuntime) { $releaseArguments.Add('--include-prism-runtime') }
if ($PublishRunnerCrates) { $releaseArguments.Add('--publish-runner-crates') }
if ($SkipPrismCrates) { $releaseArguments.Add('--skip-prism-crates') }
if ($NoWait) { $releaseArguments.Add('--no-wait') }

Push-Location -LiteralPath $runnerRoot
$previousPushPwshPath = $env:BONSAI_PUSH_PWSH_PATH
try {
    $env:BONSAI_PUSH_PWSH_PATH = [Environment]::ProcessPath
    if (-not $AbandonReservation) {
        Write-Warning 'Review existing CI for both main commits before making release changes. Inspect errors with gh run view RUN_ID --repo OWNER/REPO --log-failed.'
    }
    & cargo run --locked --package bonsai-ci --bin bonsai-ci -- @releaseArguments
    $exitCode = $LASTEXITCODE
} finally {
    if ($null -eq $previousPushPwshPath) {
        [Environment]::SetEnvironmentVariable('BONSAI_PUSH_PWSH_PATH', [NullString]::Value)
    } else {
        $env:BONSAI_PUSH_PWSH_PATH = $previousPushPwshPath
    }
    Pop-Location
}
exit $exitCode
