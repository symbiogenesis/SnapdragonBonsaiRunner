#Requires -Version 7.6
# Model-free Rust fixture entry. Complete fixture execution belongs to owning CI.
[CmdletBinding()]
param([ValidateSet('summary','lock','archive','archive_traversal',
    'schema2_json_and_confined_members_reject_ambiguous_or_redirected_inputs',
    'schema2_replay_preserves_admitted_losing_and_length_scopes',
    'schema2_replay_rejects_identity_types_terminal_power_budget_and_resource_mutations',
    'telemetry_host_registry_and_preparation_controls',
    'native_evaluator_identity_rejects_reinterpretation_missing_bytes_and_unsupported_format')][string]$Test,
    [string]$Root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..')),
    [ValidatePattern('^nightly-[0-9]{4}-[0-9]{2}-[0-9]{2}(?:-aarch64-(?:unknown-linux-gnu|pc-windows-msvc))?$')][string]$Toolchain='nightly-2026-11-29',
    [switch]$CompileOnly)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$arguments = @("+$Toolchain", 'test', '--locked', '--manifest-path', (Join-Path $Root 'Cargo.toml'), '-p', 'bonsai-tools', '--lib')
if ($env:BONSAI_TOOLS_TARGET) { $arguments += @('--target-dir', $env:BONSAI_TOOLS_TARGET) }
if ($CompileOnly) {
    if ($Test) { throw 'Choose compilation or an exact test case.' }
    $arguments += '--no-run'
} else {
    $filter = if ($Test) { 'cpu_evaluation::bundle::tests::' + $Test } else { 'cpu_evaluation::bundle::tests::' }
    $arguments += @($filter, '--', '--nocapture')
    if ($Test) { $arguments += '--exact' }
}
& cargo @arguments
exit $LASTEXITCODE
