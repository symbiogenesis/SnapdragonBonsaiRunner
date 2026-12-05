#Requires -Version 7.6
param(
    [Parameter(Mandatory)][ValidateSet('BONSAI_TOOLS', 'BONSAI_CI')][string]$Prefix,
    [Parameter(Mandatory)][ValidatePattern('^[a-f0-9]{64}$')][string]$SourceId
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
# Compiler/profile overrides and Cargo-home configuration are build inputs too.
# The explicit target directory and forced content mode do not partition reuse.
$buildInputs = @(
    Get-ChildItem Env: |
        ForEach-Object { [pscustomobject]@{ Name = $_.Name.ToUpperInvariant(); Value = $_.Value } } |
        Where-Object {
            $_.Name -cnotin @('CARGO_BUILD_FINGERPRINT', 'CARGO_TARGET_DIR') -and
            $_.Name -cmatch '^(RUSTFLAGS|CARGO_ENCODED_RUSTFLAGS|RUSTC(?:_.*)?|CARGO_INCREMENTAL|CARGO_BUILD_.*|CARGO_PROFILE_RELEASE_.*|CARGO_TARGET_.*|CARGO_HOST_.*|CARGO_UNSTABLE_HOST_CONFIG|CARGO_UNSTABLE_TARGET_APPLIES_TO_HOST)$'
        } |
        Sort-Object Name |
        ForEach-Object { "$($_.Name)=$($_.Value)" }
)
$cargoHome = if ($env:CARGO_HOME) { $env:CARGO_HOME } else { Join-Path $env:USERPROFILE '.cargo' }
foreach ($name in @('config', 'config.toml')) {
    $config = Join-Path $cargoHome $name
    $digest = if (Test-Path -LiteralPath $config -PathType Leaf) {
        (Get-FileHash -LiteralPath $config -Algorithm SHA256).Hash.ToLowerInvariant()
    } else {
        'absent'
    }
    $buildInputs += "cargo-home-$name=$digest"
}
# Environment values may contain newlines. NUL cannot appear in an environment
# entry or a configuration digest, so record boundaries remain unambiguous.
$environmentId = [Convert]::ToHexString(
    [Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes(($buildInputs -join [char]0)))
).ToLowerInvariant()
"${Prefix}_CACHE_HOST=$env:ImageOS-$env:ImageVersion-$([Environment]::OSVersion.Version)-$environmentId" >> $env:GITHUB_ENV
"${Prefix}_SOURCE_ID=$SourceId" >> $env:GITHUB_ENV
