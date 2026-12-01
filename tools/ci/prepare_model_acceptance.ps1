#Requires -Version 7.6
# Compose the hosted package for the current fixed model acceptance cases.
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
if ($env:GITHUB_ACTIONS -cne 'true' -or $env:RUNNER_ENVIRONMENT -cne 'github-hosted' -or
    $env:RUNNER_OS -cne 'Windows' -or $env:RUNNER_ARCH -cne 'ARM64' -or
    $env:GITHUB_REPOSITORY -cne 'symbiogenesis/SnapdragonBonsaiRunner' -or
    $env:GITHUB_REF -cne 'refs/heads/main') {
    throw 'Model acceptance preparation requires the main-only hosted Windows ARM64 job.'
}

$env:CARGO_TARGET_DIR = $env:ACCEPTANCE_TARGET
$messages = Join-Path $env:RUNNER_TEMP 'bonsai25-acceptance-cargo.jsonl'
$receipt = Join-Path $env:ACCEPTANCE_ANALYZERS 'rust-checks.json'
$analyzers = Get-Content -LiteralPath $receipt -Raw -Encoding utf8 | ConvertFrom-Json
& cargo "+$($analyzers.Toolchain)" test --locked --release --target aarch64-pc-windows-msvc --no-run --message-format=json-render-diagnostics --package bonsai-broker --test native_model |
    Set-Content -LiteralPath $messages -Encoding utf8NoBOM
$artifact = & $env:BONSAI_TOOLS_PATH acceptance-driver --json (@{
    operation = 'hosted-artifact'; messagesPath = $messages
} | ConvertTo-Json -Compress) | ConvertFrom-Json

$listed = @(& $artifact.Executable --list)
$ignored = @(& $artifact.Executable --list --ignored)
$inventory = & $env:BONSAI_TOOLS_PATH acceptance-driver --json (@{
    operation = 'hosted-inventory'; outputLines = $listed; ignoredLines = $ignored
} | ConvertTo-Json -Depth 4 -Compress) | ConvertFrom-Json
$results = foreach ($case in $inventory.ModelFreeCases) {
    $output = @(& $artifact.Executable $case --exact)
    $code = $LASTEXITCODE
    $proof = & $env:BONSAI_CI_PATH native-acceptance-guard --json (@{
        operation = 'test-output'; output = $output; exitCode = $code; expectedPassed = 1
    } | ConvertTo-Json -Depth 4 -Compress) | ConvertFrom-Json
    @{ Name = $case; Passed = $proof.Passed }
}

$package = New-Item -ItemType Directory -Path $env:ACCEPTANCE_PACKAGE
Copy-Item -LiteralPath $artifact.Executable -Destination (Join-Path $package.FullName 'native-model-acceptance.exe')
Copy-Item -LiteralPath $env:BONSAI_TOOLS_PATH -Destination (Join-Path $package.FullName 'bonsai-tools.exe')
Copy-Item -LiteralPath $env:BONSAI_CI_PATH -Destination (Join-Path $package.FullName 'bonsai-ci.exe')
Copy-Item -LiteralPath $receipt -Destination (Join-Path $package.FullName 'strict-release-analyzers.json')
@{
    SchemaVersion = 2; Kind = 'bonsai25-acceptance-hosted-controls'
    Revision = $env:GITHUB_SHA; RunId = $env:GITHUB_RUN_ID; RunAttempt = $env:GITHUB_RUN_ATTEMPT
    ModelFreeCases = @($results); IgnoredCases = @($inventory.IgnoredCases)
} | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $package.FullName 'workflow-contract.json') -Encoding utf8NoBOM
& $env:BONSAI_TOOLS_PATH acceptance-driver --json (@{
    operation = 'hosted-package'; packageDirectory = $package.FullName
    compilerIdentity = $analyzers.CompilerIdentity; toolsSourceId = $env:BONSAI_TOOLS_SOURCE_ID
} | ConvertTo-Json -Compress) | Out-Null
