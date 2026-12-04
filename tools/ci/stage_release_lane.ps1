#Requires -Version 7.6
[CmdletBinding()]
param(
    [Parameter(Mandatory)] [ValidateSet('maintenance', 'core', 'ui', 'asr', 'tts')] [string]$Lane,
    [Parameter(Mandatory)] [string]$Executable,
    [Parameter(Mandatory)] [string]$BuildDirectory,
    [Parameter(Mandatory)] [string]$OutputDirectory,
    [Parameter(Mandatory)] [string]$Revision,
    [string]$SourceExecutable = '',
    [string]$ToolsPath = '',
    [string]$RepositoryRoot = ''
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true

if ($Revision -cnotmatch '^[a-f0-9]{40}$') {
    throw "Invalid release revision '$Revision'."
}
if (-not $SourceExecutable) {
    $SourceExecutable = $Executable
}

[void][IO.Directory]::CreateDirectory($OutputDirectory)
$sourceFile = Join-Path $BuildDirectory $SourceExecutable
if (-not (Test-Path -LiteralPath $sourceFile -PathType Leaf)) {
    throw "Missing built executable '$sourceFile' for lane '$Lane'."
}
$destination = Join-Path $OutputDirectory $Executable
Copy-Item -LiteralPath $sourceFile -Destination $destination -Force

@{
    schemaVersion = 1
    sourceRevision = $Revision
    target = 'aarch64-pc-windows-msvc'
    lane = $Lane
    file = $Executable
    bytes = (Get-Item -LiteralPath $destination).Length
    sha256 = (Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash.ToLowerInvariant()
} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $OutputDirectory 'build-manifest.json') -Encoding utf8NoBOM

if ($Lane -ceq 'maintenance') {
    if (-not $ToolsPath -or -not (Test-Path -LiteralPath $ToolsPath -PathType Leaf)) {
        throw "Maintenance lane requires valid bonsai-tools executable '$ToolsPath' to collect third-party notices."
    }
    if (-not $RepositoryRoot) {
        throw 'Maintenance lane requires -RepositoryRoot to collect third-party notices.'
    }
    & $ToolsPath release-package --json (@{
        operation = 'collect-notices'
        repositoryRoot = $RepositoryRoot
        outputPath = (Join-Path $OutputDirectory 'THIRD-PARTY-NOTICES.txt')
    } | ConvertTo-Json -Compress) | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "collect-notices failed with exit code $LASTEXITCODE."
    }
}
