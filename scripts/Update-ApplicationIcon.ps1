#Requires -Version 7.6
# Regenerate the native icon through the Rust asset tool.
[CmdletBinding()]
param()
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$root = Split-Path $PSScriptRoot -Parent
$toolchain = Get-Content -LiteralPath (Join-Path $root 'rust-toolchain.toml') -Raw
$channel = [regex]::Match($toolchain, '(?m)^channel\s*=\s*"(nightly-[0-9]{4}-[0-9]{2}-[0-9]{2})"\s*$').Groups[1].Value
if (-not $channel) { throw 'The icon generator requires the repository-pinned dated nightly.' }
& cargo "+$channel-aarch64-pc-windows-msvc" run --locked --manifest-path (Join-Path $root 'Cargo.toml') --config (Join-Path $root '.cargo/config.toml') -p bonsai-tools --bin bonsai-assets -- icons --assets (Join-Path $root 'src/chat-ui/assets')
exit $LASTEXITCODE
