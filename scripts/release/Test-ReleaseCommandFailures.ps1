#Requires -Version 7.6
# Native release command regressions use an inert Rust probe, never a shell child.
[CmdletBinding()]
param()
Set-StrictMode -Version Latest
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$selection = @('test', '--locked', '--manifest-path', (Join-Path $PSScriptRoot '../../Cargo.toml'),
    '-p', 'bonsai-tools', '--features', 'test-probe', '--test', 'native', 'release_process::release_command_')
$known = @(
    'release_process::release_command_preserves_exact_unicode_success_and_separate_stderr: test',
    'release_process::release_command_preserves_failure_exit_codes_and_explicit_empty_output: test',
    'release_process::release_command_retains_bounded_first_and_last_failure_context: test'
)
$listed = @(& cargo @selection -- --list)
foreach ($test in $known) {
    if ($listed -cnotcontains $test) { throw "Missing native release command control $test" }
}
& cargo @selection
if ($LASTEXITCODE -ne 0) { throw 'Native release command controls failed.' }
