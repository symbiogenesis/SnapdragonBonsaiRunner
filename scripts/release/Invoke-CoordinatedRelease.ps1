#Requires -Version 7.6
# Invoke the native release coordinator from the primary Runner checkout.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Operation,
    [string]$PrismRoot,
    [switch]$Publish,
    [switch]$RefreshRunnerSource
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$runnerRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).ProviderPath
if (-not $PrismRoot) { $PrismRoot = Join-Path $runnerRoot '../prism-inference' }
$prismPath = (Resolve-Path -LiteralPath $PrismRoot).ProviderPath
$releaseArguments = @('coordinated-release', '--runner', $runnerRoot, '--prism', $prismPath, '--operation', $Operation)
if ($Publish -and $RefreshRunnerSource) { throw 'Preview the refreshed Runner source before publishing.' }
if ($Publish) { $releaseArguments += '--publish' }
if ($RefreshRunnerSource) { $releaseArguments += '--refresh-runner-source' }

Push-Location -LiteralPath $runnerRoot
try {
    & cargo run --locked --package bonsai-ci --bin bonsai-ci -- @releaseArguments
    $result = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $result
