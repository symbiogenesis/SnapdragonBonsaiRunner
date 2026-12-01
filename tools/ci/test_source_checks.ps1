#Requires -Version 7.6
param([string]$Case, [string]$CandidateRoot)
. (Join-Path $PSScriptRoot 'test_support.ps1')
$repository = if ($CandidateRoot) { (Resolve-Path -LiteralPath $CandidateRoot).ProviderPath } else { Split-Path (Split-Path $PSScriptRoot -Parent) -Parent }
$selector = Join-Path $repository 'tools/ci/select_source_checks.ps1'
$script:SourceTemplate = $null
$changes = [ordered]@{
    baseline = @('initial.txt')
    empty = @()
    docs = @('docs/guide.md')
    deleted_asset = @()
    markdown_policy = @('.rumdl.toml', 'docs/.gitignore')
    source = @('src/broker/request.rs')
    workflow = @('.github/workflows/source-checks.yml')
    root_lock = @('Cargo.lock')
    manifest_and_docs = @('src/broker/Cargo.toml', 'docs/guide.md')
    toolchain = @('.github/actions/rust-toolchain/action.yml')
    sdk_lock = @('tools/hexagon/sdk-reader/Cargo.lock')
    prism_lock = @('config/prism-inference.lock.json')
    nested_lock = @('tools/future-reader/Cargo.lock')
    lock_named_doc = @('docs/Cargo.lock.md')
    base_only = @('src/base-only.rs')
}

function Get-SourceTemplate {
    if ($null -ne $script:SourceTemplate) { return $script:SourceTemplate }
    $scratch = New-CiScratch 'bonsai-source-template-'
    $repo = Join-Path $scratch 'repository'
    try {
        [void][IO.Directory]::CreateDirectory($repo)
        & git -C $repo init --quiet --initial-branch=baseline
        if ($LASTEXITCODE -ne 0) { throw 'Cannot initialize selector fixture.' }

        # Import the fixture histories together. Every variant remains a real Git
        # commit with the same parent so the selector exercises Git's range logic.
        $history = [Text.StringBuilder]::new()
        $mark = 0
        foreach ($name in $changes.Keys) {
            $mark++
            [void]$history.Append("commit refs/heads/$name`nmark :$mark`n")
            [void]$history.Append("committer Fixture <fixture@example.invalid> 1700000000 +0000`ndata 6`nchange`n")
            if ($mark -gt 1) { [void]$history.Append("from :1`n") }
            if ($name -ceq 'deleted_asset') { [void]$history.Append("D initial.txt`n") }
            foreach ($path in $changes[$name]) {
                [void]$history.Append("M 100644 inline $path`ndata 7`nchanged`n")
            }
            [void]$history.Append("`nget-mark :$mark`n")
        }
        [void]$history.Append("done`n")
        $ids = @(Import-SourceFixtureHistory $repo $history.ToString())
        Assert-CiEqual $ids.Count $changes.Count
        $commits = @{}
        $index = 0
        foreach ($name in $changes.Keys) {
            $sha = $ids[$index++]
            Assert-Ci ($sha -cmatch '^[0-9a-f]{40}$') "Unexpected selector fixture commit SHA: $sha"
            $commits[$name] = $sha
        }
        $script:SourceTemplate = @{ Scratch = $scratch; Repo = $repo; Commits = $commits }
        return $script:SourceTemplate
    } catch {
        Remove-CiScratch $scratch
        throw
    }
}

function Import-SourceFixtureHistory([string]$Repository, [string]$Commands) {
    $start = [Diagnostics.ProcessStartInfo]::new('git')
    $start.WorkingDirectory = $Repository
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardInput = $true
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    foreach ($arg in @('fast-import', '--quiet')) { $start.ArgumentList.Add($arg) }
    $process = [Diagnostics.Process]::Start($start)
    try {
        $stdoutTask = $process.StandardOutput.ReadToEndAsync()
        $stderrTask = $process.StandardError.ReadToEndAsync()
        $bytes = [Text.UTF8Encoding]::new($false).GetBytes($Commands)
        $process.StandardInput.BaseStream.Write($bytes, 0, $bytes.Length)
        $process.StandardInput.Close()
        $process.WaitForExit()
        $stderr = $stderrTask.GetAwaiter().GetResult()
        if ($process.ExitCode -ne 0) { throw "Cannot import selector fixture history: $stderr" }
        $stdoutTask.GetAwaiter().GetResult().TrimEnd() -split '\r?\n'
    } finally { $process.Dispose() }
}

function Invoke-SourceSelection([string]$Event, [string]$Ref, [string]$Change = 'empty', [string]$Range = 'valid', [string]$AuditCandidate, [switch]$CandidateMarkdown) {
    $template = Get-SourceTemplate
    $scratch = New-CiScratch 'bonsai-source-selection-'
    $names = @('EVENT_NAME', 'EVENT_REF', 'BASE_SHA', 'HEAD_SHA', 'AUDIT_CANDIDATE', 'CANDIDATE_MARKDOWN', 'GITHUB_OUTPUT', 'GITHUB_STEP_SUMMARY')
    $original = @{}; foreach ($name in $names) { $original[$name] = [Environment]::GetEnvironmentVariable($name) }
    Push-Location $template.Repo
    try {
        $base = $template.Commits.baseline
        $head = $template.Commits[$Change]
        Assert-Ci ($null -ne $head) "Unknown selector fixture change: $Change"
        if ($Range -ceq 'invalid') { $base = '0' * 40 }
        elseif ($Range -ceq 'missing') { $base = 'f' * 40 }
        elseif ($Range -ceq 'diverged') {
            # A base-only source edit must not contaminate a docs-only PR diff.
            $base = $template.Commits.base_only
        }
        $env:EVENT_NAME = $Event; $env:EVENT_REF = $Ref; $env:BASE_SHA = $base; $env:HEAD_SHA = $head
        $env:AUDIT_CANDIDATE = $AuditCandidate
        $env:CANDIDATE_MARKDOWN = $CandidateMarkdown.IsPresent.ToString().ToLowerInvariant()
        $env:GITHUB_OUTPUT = Join-Path $scratch 'output'; $env:GITHUB_STEP_SUMMARY = Join-Path $scratch 'summary'
        & $selector
        $summary = [IO.File]::ReadAllText($env:GITHUB_STEP_SUMMARY)
        if ($Range -cin @('valid', 'diverged') -and $Event -cin @('push', 'pull_request')) { Assert-Ci ($summary.StartsWith('Selected from the complete changed-path range.')) 'A valid source range must use the actual Git diff.' }
        $result = [ordered]@{}
        foreach ($line in [IO.File]::ReadAllLines($env:GITHUB_OUTPUT)) { $pair = $line -split '=', 2; $result[$pair[0]] = ($pair[1] -ceq 'true') }
        Assert-CiEqual @($result.Keys) @('portable', 'markdown', 'audit')
        return , $result
    } finally {
        Pop-Location
        foreach ($name in $names) { [Environment]::SetEnvironmentVariable($name, $original[$name]) }
        Remove-CiScratch $scratch
    }
}
function Assert-SourceSelection($Actual, [bool]$Portable, [bool]$Markdown, [bool]$Audit) {
    Assert-CiEqual $Actual ([ordered]@{portable = $Portable; markdown = $Markdown; audit = $Audit })
}
$cases = [ordered]@{
    changed_path_coverage = {
        Assert-SourceSelection (Invoke-SourceSelection pull_request refs/pull/1/merge docs) $false $true $false
        Assert-SourceSelection (Invoke-SourceSelection pull_request refs/pull/1/merge source) $true $false $false
        Assert-SourceSelection (Invoke-SourceSelection pull_request refs/pull/1/merge workflow) $true $true $false
        Assert-SourceSelection (Invoke-SourceSelection push refs/heads/main root_lock) $false $false $true
        Assert-SourceSelection (Invoke-SourceSelection push refs/heads/main manifest_and_docs) $false $true $true
        Assert-SourceSelection (Invoke-SourceSelection push refs/heads/main toolchain) $false $false $true
    }
    full_tree_markdown_covers_removed_link_targets_and_policy = {
        Assert-SourceSelection (Invoke-SourceSelection push refs/heads/main deleted_asset) $false $true $false
        Assert-SourceSelection (Invoke-SourceSelection push refs/heads/main markdown_policy) $false $true $false
    }
    candidate_runs_fresh_audit_and_optional_markdown = {
        $candidate = 'a' * 40
        Assert-SourceSelection (Invoke-SourceSelection workflow_dispatch refs/heads/main -AuditCandidate $candidate) $false $false $true
        Assert-SourceSelection (Invoke-SourceSelection workflow_dispatch refs/heads/main -AuditCandidate $candidate -CandidateMarkdown) $false $true $true
    }
    event_eligibility = {
        Assert-SourceSelection (Invoke-SourceSelection schedule refs/heads/main) $false $false $true
        Assert-SourceSelection (Invoke-SourceSelection workflow_dispatch refs/heads/main) $true $true $true
        Assert-SourceSelection (Invoke-SourceSelection workflow_dispatch refs/heads/topic) $true $true $false
        Assert-SourceSelection (Invoke-SourceSelection pull_request refs/pull/1/merge) $false $false $false
    }
    nested_lockfile_selects_independent_audit = {
        Assert-SourceSelection (Invoke-SourceSelection push refs/heads/main sdk_lock) $false $false $true
        Assert-SourceSelection (Invoke-SourceSelection push refs/heads/main prism_lock) $false $false $true
        Assert-SourceSelection (Invoke-SourceSelection push refs/heads/main nested_lock) $false $false $true
        Assert-SourceSelection (Invoke-SourceSelection push refs/heads/main lock_named_doc) $false $true $false
    }
    main_push_always_records_source_verdict = {
        foreach ($name in @('source-checks.yml', 'foundation.yml')) {
            $workflow = [IO.File]::ReadAllText((Join-Path $repository ".github/workflows/$name"))
            $trigger = [regex]::Match($workflow, '(?ms)^  push:\r?\n(.*?)(?=^  [a-z_]+:)').Groups[1].Value
            Assert-Ci (-not [string]::IsNullOrWhiteSpace($trigger)) "A push trigger must record $name for release revisions."
            Assert-Ci ($trigger -cnotmatch '(?m)^    paths(?:-ignore)?:') "Path filtering must not leave a release revision without a $name verdict."
        }
        Assert-SourceSelection (Invoke-SourceSelection push refs/heads/main source) $false $false $false
    }
    every_workspace_lock_is_audited_after_root_failure = {
        $workflow = [IO.File]::ReadAllText((Join-Path $repository '.github/workflows/source-checks.yml'))

        $audit = (Get-CiJobBlocks $workflow)['audit']
        $commands = [regex]::Matches($audit, 'audit --file "\$AUDIT_ROOT/([^\"]+)" --deny yanked')
        Assert-CiSet @($commands | ForEach-Object { $_.Groups[1].Value }) @('Cargo.lock', 'tools/hexagon/sdk-reader/Cargo.lock')
        Assert-Ci ($audit.Contains('        id: workspace-audit')) 'The first audit must expose its outcome.'
        Assert-Ci ($audit.Contains("        if: `${{ !cancelled() && (steps.workspace-audit.outcome == 'success' || steps.workspace-audit.outcome == 'failure') }}")) 'The independent audit must run after either workspace-audit result.'
        $expectedPrism = @(
            'config/prism-inference.lock.json',
            'repository: symbiogenesis/prism-inference',
            'ref: ${{ steps.prism-source.outputs.revision }}',
            'sparse-checkout: /Cargo.lock',
            "if: `${{ !cancelled() && steps.prism-source.outcome == 'success' }}",
            "if: `${{ !cancelled() && steps.prism-checkout.outcome == 'success' }}",
            '$head -cne $env:PRISM_REVISION',
            "audit --file (Join-Path `$source 'Cargo.lock') --deny yanked"
        )
        foreach ($fragment in $expectedPrism) {
            Assert-Ci ($audit.Contains($fragment)) "The distributed Prism audit must retain $fragment."
        }
        Assert-Ci (-not $audit.Contains('continue-on-error: true')) 'Audit failures must still fail the job.'
    }
    unknown_ranges_fail_closed = {
        foreach ($range in @('invalid', 'missing')) {
            Assert-SourceSelection (Invoke-SourceSelection push refs/heads/main -Range $range) $false $true $true
            Assert-SourceSelection (Invoke-SourceSelection pull_request refs/pull/1/merge -Range $range) $true $true $false
        }
    }
    pull_request_uses_merge_base = {
        Assert-SourceSelection (Invoke-SourceSelection pull_request refs/pull/1/merge docs diverged) $false $true $false
    }
    powershell_parser_checks_tracked_source_and_push_selections = {
        $fixture = New-CiScratch 'bonsai-powershell-syntax-'
        try {
            $PSNativeCommandUseErrorActionPreference = $false
            & git -C $fixture init --quiet
            Assert-CiEqual $LASTEXITCODE 0
            Write-CiFixture $fixture 'valid script.ps1' 'throw "This script must be parsed without running"'
            Write-CiFixture $fixture 'untracked.ps1' 'function {'
            & git -C $fixture add -- 'valid script.ps1'
            Assert-CiEqual $LASTEXITCODE 0
            $parser = Join-Path $repository 'tools/ci/check_powershell_syntax.ps1'
            $powershell = (Get-Process -Id $PID).Path
            & $powershell -NoLogo -NoProfile -File $parser -Root $fixture | Out-Null
            Assert-CiEqual $LASTEXITCODE 0

            $badPath = 'nested/bad module.PSM1'
            $pathList = Join-Path $fixture 'paths.json'
            Write-CiFixture $fixture $badPath 'function {'
            Write-CiFixture $fixture 'paths.json' '["valid script.ps1"]'
            & git -C $fixture add -- $badPath
            Assert-CiEqual $LASTEXITCODE 0
            $diagnostics = & $powershell -NoLogo -NoProfile -File $parser -Root $fixture 2>&1
            Assert-CiEqual $LASTEXITCODE 1
            Assert-Ci (($diagnostics -join "`n").Contains("${badPath}:1:")) 'Tracked module syntax diagnostics must report its Git path and line.'
            & $powershell -NoLogo -NoProfile -File $parser -Root $fixture -PathsFile $pathList | Out-Null
            Assert-CiEqual $LASTEXITCODE 0
        } finally {
            Remove-CiScratch $fixture
        }
    }
    handoff_preserves_incremental_push_coverage = {
        $jobs = Get-CiJobBlocks ([IO.File]::ReadAllText((Join-Path $repository '.github/workflows/source-checks.yml')))
        Assert-CiSet $jobs.Keys @('actions-lock', 'portable', 'markdown', 'audit')
        $preflight = $jobs['actions-lock']
        Assert-Ci ($preflight.Contains('"pwsh -NoProfile -File tools/ci/check_powershell_syntax.ps1"')) 'Hosted preflight must reject syntax errors in tracked PowerShell source.'
        Assert-Ci ($preflight.Contains("github.event_name == 'pull_request' && 'latest' || github.run_id")) 'Incremental push preflights must keep independent handoffs.'
        Assert-Ci ($preflight.Contains("cancel-in-progress: `${{ github.event_name == 'pull_request' }}")) 'Only cumulative PR preflights may supersede each other.'
        Assert-Ci ($preflight.Contains('fetch-depth: 0'))
        foreach ($name in @('portable', 'markdown', 'audit')) {
            Assert-CiEqual @(Get-CiDependencies $jobs[$name]) @('actions-lock')
            Assert-Ci ($jobs[$name].Contains("needs.actions-lock.result != 'success'")) "Failed preflight cannot silently skip $name."
            Assert-Ci ($jobs[$name].Contains('          exit 1'))
            Assert-Ci ($jobs[$name].Contains("github.event_name == 'pull_request' && 'latest' || github.run_id")) "An older push preflight must not supersede a newer $name check."
            Assert-Ci ($jobs[$name].Contains("cancel-in-progress: `${{ github.event_name == 'pull_request' }}")) "Only cumulative PR checks may supersede $name."
        }
    }
}
try {
    Invoke-CiCases $cases $Case
} finally {
    if ($null -ne $script:SourceTemplate) { Remove-CiScratch $script:SourceTemplate.Scratch }
}
