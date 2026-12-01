#Requires -Version 7.6
<# Parse tracked PowerShell source, or a supplied selection from a push snapshot. #>
[CmdletBinding()]
param(
    [string]$Root = (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent),
    [string]$PathsFile
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true

$paths = if ($PSBoundParameters.ContainsKey('PathsFile')) {
    Get-Content -LiteralPath $PathsFile -Raw | ConvertFrom-Json
} else {
    # Preserve the bytes of the NUL-delimited Git paths, including embedded newlines.
    $inventory = [IO.Path]::GetTempFileName()
    try {
        git -C $Root ls-files --full-name -z -- ':(icase)*.ps1' ':(icase)*.psm1' ':(icase)*.psd1' > $inventory
        [IO.File]::ReadAllText($inventory).Split([char]0, [StringSplitOptions]::RemoveEmptyEntries)
    } finally {
        Remove-Item -LiteralPath $inventory
    }
}

$failed = $false
foreach ($path in $paths) {
    $tokens = $null; $parseErrors = $null
    [void][Management.Automation.Language.Parser]::ParseFile((Join-Path $Root $path), [ref]$tokens, [ref]$parseErrors)
    foreach ($problem in $parseErrors) {
        [Console]::Error.WriteLine("${path}:$($problem.Extent.StartLineNumber): $($problem.Message)")
        $failed = $true
    }
}
if ($failed) { exit 1 }
'Selected PowerShell syntax passed.'
