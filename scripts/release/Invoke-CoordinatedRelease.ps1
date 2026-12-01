#Requires -Version 7.6
# Invoke the native release coordinator from the primary Runner checkout.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Operation,
    [string]$PrismRoot,
    [string]$ReusePrismFrom,
    [switch]$Publish,
    [switch]$PublishPrismOnly,
    [switch]$RefreshRunnerSource,
    [switch]$AbandonReservation
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$runnerRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).ProviderPath
if (-not $PrismRoot) { $PrismRoot = Join-Path $runnerRoot '../prism-inference' }
$resolvedPrismRoot = (Resolve-Path -LiteralPath $PrismRoot).ProviderPath
$releaseArguments = @('coordinated-release', '--runner', $runnerRoot, '--prism', $resolvedPrismRoot, '--operation', $Operation)
if ($AbandonReservation -and ($Publish -or $PublishPrismOnly -or $RefreshRunnerSource -or $PSBoundParameters.ContainsKey('ReusePrismFrom'))) {
    throw 'Use AbandonReservation separately after reviewing the interrupted operation.'
}
if ($Publish -and $RefreshRunnerSource) { throw 'Preview the refreshed Runner source before publishing.' }
if ($PublishPrismOnly -and ($Publish -or $RefreshRunnerSource -or $PSBoundParameters.ContainsKey('ReusePrismFrom'))) {
    throw 'Use PublishPrismOnly separately from Publish, RefreshRunnerSource, and ReusePrismFrom.'
}
if ($PSBoundParameters.ContainsKey('ReusePrismFrom')) {
    if ($Publish -or $RefreshRunnerSource) { throw 'ReusePrismFrom is for a new operation preview.' }
    $releaseArguments += @('--reuse-prism-from', $ReusePrismFrom)
}
if ($Publish) { $releaseArguments += '--publish' }
if ($PublishPrismOnly) { $releaseArguments += '--publish-prism-only' }
if ($RefreshRunnerSource) { $releaseArguments += '--refresh-runner-source' }
if ($AbandonReservation) { $releaseArguments += '--abandon-reservation' }

Push-Location -LiteralPath $runnerRoot
$previousPushPwshPath = $env:BONSAI_PUSH_PWSH_PATH
try {
    $env:BONSAI_PUSH_PWSH_PATH = [Environment]::ProcessPath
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
