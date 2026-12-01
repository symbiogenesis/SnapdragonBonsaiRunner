#Requires -Version 7.6
param([string]$Case,[string]$CandidateRoot)
. (Join-Path $PSScriptRoot 'test_support.ps1')
$repository=if ($CandidateRoot) { (Resolve-Path -LiteralPath $CandidateRoot).ProviderPath } else { Split-Path (Split-Path $PSScriptRoot -Parent) -Parent }
$workflow=[IO.File]::ReadAllText((Join-Path $repository '.github/workflows/foundation.yml'))
$jobs=Get-CiJobBlocks $workflow
$config=[IO.File]::ReadAllText((Join-Path $repository '.github/ci/impact.json')) | ConvertFrom-Json -AsHashtable
# The trusted fixture also checks archived outgoing tips predating the hosted package.
$hasModelAcceptance=(-not $CandidateRoot) -or (Test-Path -LiteralPath (Join-Path $repository 'tools/ci/prepare_model_acceptance.ps1') -PathType Leaf)
$hasDaisyRoseChecker=(-not $CandidateRoot) -or $workflow.Contains('prepare_daisyrose_checker:')
$toolsPackageScript='tools/ci/maintenance_tools_package.ps1'
$hasSharedToolsPackage=(-not $CandidateRoot) -or (Test-Path -LiteralPath (Join-Path $repository $toolsPackageScript) -PathType Leaf)
$hasIndependentToolsReferences=(-not $CandidateRoot) -or $config.workflows.foundation.Contains('tools-references')
$referenceJob=if ($hasIndependentToolsReferences) { 'tools-references' } else { 'checked-tools' }
$receiptRevisionCheck=if ($hasSharedToolsPackage) { 'Revision = $env:GITHUB_SHA' } else { '$receipt.Revision -cne $env:GITHUB_SHA' }
function Assert-FoundationPlannerGuard([string]$Job) {
    $steps=@([regex]::Split($Job,'(?m)^      - ') | Select-Object -Skip 1)
    Assert-Ci ($steps.Count -ge 3) 'Foundation must reject planner failure before checking out or downloading artifacts.'
    $guard=$steps[0]
    Assert-Ci ($guard -cmatch '(?m)^        if: needs\.changes\.result != ''success''\s*$') 'The first Foundation step must reject every unsuccessful planner result.'
    Assert-Ci ($guard -cmatch '(?m)^        shell: pwsh\s*$') 'The planner rejection must execute in PowerShell.'
    Assert-Ci ($guard -cmatch '(?m)^          throw ') 'Planner rejection must fail the required Foundation check.'
    $continuation=[regex]::Match($guard,'(?m)^        continue-on-error:[ \t]*(.*)$')
    if ($continuation.Success) { Assert-Ci ($continuation.Groups[1].Value.Trim() -cmatch '^false(?:[ \t]+#.*)?$') 'Planner rejection cannot permit failure.' }
}
function Assert-FoundationPlannerCache([string]$Planner) {
    $steps=@([regex]::Split($Planner,'(?m)^      - ') | Select-Object -Skip 1)
    $restore=@($steps | Where-Object { $_ -cmatch '(?m)^        id: cargo-cache\s*$' })
    $checks=@($steps | Where-Object { $_ -cmatch '(?m)^        id: ci-regressions\s*$' })
    $save=@($steps | Where-Object { $_ -cmatch '^name: Preserve planner compiler outputs after checks' })
    Assert-CiEqual $restore.Count 1; Assert-CiEqual $checks.Count 1; Assert-CiEqual $save.Count 1
    Assert-Ci ($restore[0] -cmatch 'uses: actions/cache/restore@')
    Assert-Ci ($checks[0].Contains('cargo +nightly-2026-11-29 test --locked'))
    Assert-Ci (-not $checks[0].Contains('pwsh -NoProfile')) 'Fixture failures must precede and skip the Cargo step.'
    foreach ($step in @($steps | Where-Object { $_ -cnotmatch '^name: Preserve planner compiler outputs after checks' })) {
        Assert-Ci ($step -cnotmatch '(?m)^        if:') 'A cache hit must never skip planner checks, selection or publication.'
    }
    # Match the complete recovery condition: extra OR arms could bypass a guard.
    $expected='        if: ${{ !cancelled() && steps.cargo-cache.outcome == ''success'' && steps.cargo-cache.outputs.cache-primary-key != '''' && steps.cargo-cache.outputs.cache-hit != ''true'' && (steps.ci-regressions.outcome == ''success'' || steps.ci-regressions.outcome == ''failure'') }}'
    Assert-Ci ($save[0].Contains($expected)) 'Save only after Cargo ran, with a usable non-exact restore and no cancellation.'
    Assert-Ci ($save[0] -cmatch '(?m)^        continue-on-error: true\s*$') 'Optional cache publication cannot change the check verdict.'
    Assert-Ci ($save[0] -cmatch 'uses: actions/cache/save@')
    Assert-Ci ($save[0].Contains('key: ${{ steps.cargo-cache.outputs.cache-primary-key }}'))
    $restorePaths=([regex]::Match($restore[0],'(?s)          path: \|\r?\n(.*?)          key:')).Groups[1].Value
    $savePaths=([regex]::Match($save[0],'(?s)          path: \|\r?\n(.*?)          key:')).Groups[1].Value
    Assert-Ci ($restorePaths.Trim().Length -gt 0); Assert-CiEqual $savePaths $restorePaths
}
$cases=[ordered]@{
 planner_failure_is_reported_before_artifact_intake={
    Assert-FoundationPlannerGuard $jobs.foundation
    Assert-FoundationPlannerGuard ($jobs.foundation.Replace('        shell: pwsh',"        continue-on-error: false`n        shell: pwsh"))
 }
 planner_failure_guard_mutations_rejected={
    $job=$jobs.foundation; $parts=[regex]::Split($job,'(?m)^      - '); $guard=$parts[1]
    Assert-CiReject { Assert-FoundationPlannerGuard ($parts[0]+'      - '+(($parts | Select-Object -Skip 2) -join '      - ')) }
    Assert-CiReject { Assert-FoundationPlannerGuard ($job.Replace("needs.changes.result != 'success'","needs.changes.result == 'failure'")) }
    Assert-CiReject { Assert-FoundationPlannerGuard ($parts[0]+'      - '+$parts[2]+'      - '+$guard+'      - '+(($parts | Select-Object -Skip 3) -join '      - ')) }
    Assert-CiReject { Assert-FoundationPlannerGuard ($job.Replace('          throw ','          Write-Output ')) }
    foreach ($value in @('true','${{ false }}')) { Assert-CiReject { Assert-FoundationPlannerGuard ($job.Replace('        shell: pwsh',"        continue-on-error: $value`n        shell: pwsh")) } }
 }
 consumers_and_checks_overlap_after_source_bound_cli={
    foreach ($name in @($referenceJob,'foundation-tests','release-integration')) { Assert-CiSet (Get-CiDependencies $jobs[$name]) @('changes','tools-package') }
    $plannerOnly=@('tools-package','maintenance','speech','speech-tts')
    if ($hasIndependentToolsReferences) { $plannerOnly+=@('checked-tools') }
    foreach ($name in $plannerOnly) { Assert-CiSet (Get-CiDependencies $jobs[$name]) @('changes') }
    $expected=@($config.workflows.foundation.Keys)+@('changes')
    $allJobs=$expected+@('foundation','build-timings')
    if ($hasModelAcceptance) { $allJobs+=@('model-acceptance-package') }
    if ($hasDaisyRoseChecker) { $allJobs+=@('daisyrose-checker-package') }
    Assert-CiSet (Get-CiDependencies $jobs.foundation) $expected; Assert-CiSet $jobs.Keys $allJobs; Assert-Ci (Test-CiAcyclic $jobs)
 }
 missing_producer_and_cycles_fail={
    $changed=$jobs.Clone()
    $changed.Remove('tools-package')
    Assert-Ci (-not (Test-CiAcyclic $changed)) 'Removing the maintenance CLI producer must leave unresolved dependencies.'
    $changed=$jobs.Clone()
    $changed['tools-package']="`n    needs: $referenceJob`n"
    Assert-Ci (-not (Test-CiAcyclic $changed)) 'Making the producer depend on its reference consumer must create a cycle.'
 }
 lanes_use_policy_and_preserve_affected_or_complete_scope={
    $action=[IO.File]::ReadAllText((Join-Path $repository '.github/actions/check-rust/action.yml'))
    Assert-Ci ($action.Contains('LANE_SCOPE: ${{ inputs.github-release == ''true'' && ''release'' || (inputs.build-timings != ''off'' && ''complete'' || ''affected'') }}'))
    Assert-Ci ($action.Contains('--lane-scope $env:LANE_SCOPE'))
    foreach ($name in @('broker','maintenance','tools-package','checked-tools','speech','speech-tts')) {
        Assert-Ci ($jobs[$name].Contains('affected: ${{ needs.changes.outputs.packages }}')) $name
        Assert-Ci ($jobs[$name] -cnotmatch '(?m)^ +packages:') $name
    }
    $timings=$jobs['build-timings']
    Assert-CiSet (Get-CiDependencies $timings) @()
    Assert-Ci ($timings -cnotmatch '(?m)^ +(?:packages|affected):')
    foreach ($fragment in @('lane: ${{ inputs.timing_lane }}','profile: ${{ inputs.timing_lane == ''asr'' && ''Native'' || ''Foundation'' }}','build-timings: ${{ inputs.build_timings }}',"build-only: 'true'")) {
        Assert-Ci ($timings.Contains($fragment)) $fragment
    }
 }
 cli_built_before_publication_and_fully_checked_independently={
    $producer=$jobs['tools-package']; Assert-Ci ($producer.IndexOf('uses: $/.github/actions/check-rust') -lt $producer.IndexOf('Stage the source-bound maintenance CLI'))
    foreach ($fragment in @('lane: tools',"build-only: 'true'",'SchemaVersion = 3','Revision = $env:GITHUB_SHA','name: bonsai-tools-windows-arm64-${{ github.sha }}')) { Assert-Ci ($producer.Contains($fragment)) $fragment }
    $checks=$jobs['checked-tools']; Assert-Ci ($checks.Contains('uses: $/.github/actions/check-rust')); Assert-Ci (-not $checks.Contains('build-only:')); Assert-Ci ($checks -cnotmatch '(?m)^        continue-on-error:')
    if ($hasIndependentToolsReferences) {
        Assert-Ci ($checks.Contains("checks-only: 'true'"))
        Assert-Ci (-not $checks.Contains('uses: $/.github/actions/use-bonsai-tools'))
        Assert-Ci (-not $producer.Contains('checks-only:'))
        foreach ($name in @('tools-package','checked-tools','tools-references')) {
            Assert-Ci ($jobs[$name] -cmatch "(?m)^    if: needs\.changes\.outputs\.tools == 'true'\s*$") $name
            Assert-Ci ($jobs[$name] -cnotmatch '(?m)^\s+continue-on-error:') $name
            Assert-CiEqual $config.workflows.foundation[$name] 'tools'
        }
        $action=[IO.File]::ReadAllText((Join-Path $repository '.github/actions/check-rust/action.yml'))
        Assert-Ci ($action.Contains('CHECKS_ONLY: ${{ inputs.checks-only }}'))
        Assert-Ci ($action -cmatch '(?ms)if \(\$env:CHECKS_ONLY -ceq ''true''\) \{[^\r\n]*\r?\n.*?\$phaseArguments = @\(''--full-tests''\)\s*\} else \{')
    } else { Assert-Ci ($checks.Contains('uses: $/.github/actions/use-bonsai-tools')) }
    $consumer=[IO.File]::ReadAllText((Join-Path $repository '.github/actions/use-bonsai-tools/action.yml'))
    $sameRun=@([regex]::Split($consumer,'(?m)^    - ') | Where-Object { $_.StartsWith("name: Download the producer job's source-bound CLI") })
    Assert-CiEqual $sameRun.Count 1
    Assert-Ci ($sameRun[0].Contains('name: bonsai-tools-windows-arm64-${{ github.sha }}'))
    Assert-Ci ($sameRun[0] -cnotmatch '(?m)^\s+(?:run-id|github-token):')
    Assert-Ci ($consumer.Contains($receiptRevisionCheck))
    if ($hasSharedToolsPackage) {
        Assert-Ci ($producer.Contains($toolsPackageScript) -and $producer.Contains('Write-MaintenanceToolsPackage'))
        Assert-Ci ($consumer.Contains($toolsPackageScript) -and $consumer.Contains('Use-MaintenanceToolsPackage'))
    } else {
        foreach ($fragment in @('NumericSha256 = (Get-FileHash','bonsai-reference-numerics.exe','ProbeSha256 = (Get-FileHash')) { Assert-Ci ($producer.Contains($fragment)) $fragment }
    }
 }
 router_and_gate_select_producer_and_complete_checks={ Assert-CiEqual $config.workflows.foundation['tools-package'] 'tools'; Assert-CiEqual $config.workflows.foundation['checked-tools'] 'tools'; Assert-CiEqual $config.workflows.foundation.maintenance 'maintenance'; Assert-Ci ('tools' -cnotin $config.groups.maintenance['groups']); Assert-Ci ('bonsai-tools' -cin $config.groups.maintenance.exclude_packages); Assert-Ci ('tools' -cin $config.groups.rust_lanes.groups) }
 speech_lanes_keep_independent_results={
    Assert-CiSet $config.groups.tools.groups @('integration','release')
    foreach ($pair in @(@('speech','asr'),@('speech-tts','tts'))) {
        $block=$jobs[$pair[0]]; $lane=$pair[1]
        foreach ($fragment in @("contains(fromJSON(needs.changes.outputs.speech_lanes), '$lane')","lane: $lane",'uses: $/.github/actions/check-rust')) {
            Assert-Ci ($block.Contains($fragment)) $fragment
        }
        Assert-CiEqual $config.workflows.foundation[$pair[0]] "speech_$lane"
        Assert-Ci ($block -cnotmatch 'bonsai-tools|strategy:|build-only:|profile:')
    }
 }
 speech_runs_full_rust_checks_without_compiler_provisioning={
    $action=[IO.File]::ReadAllText((Join-Path $repository '.github/actions/check-rust/action.yml'))
    Assert-Ci ($action.Contains("'--full-tests', '--build'"))
    Assert-Ci ($action -cnotmatch 'speech-build|native-speech|NATIVE_SPEECH')
    Assert-Ci ([IO.File]::ReadAllText((Join-Path $repository 'tools/ci/src/checks/mod.rs')).Contains('--all-targets'))
 }
 release_asr_links_the_service_after_exact_source_checks={
    $release=[IO.File]::ReadAllText((Join-Path $repository '.github/workflows/release.yml'))
    $releaseJobs=Get-CiJobBlocks $release
    foreach ($fragment in @('lane: asr','executable: bonsai-speech-asr.exe','lane: ${{ matrix.lane }}','profile: ${{ matrix.lane == ''asr'' && ''Native'' || ''Foundation'' }}',"github-release: 'true'","build-only: 'true'")) {
        Assert-Ci ($releaseJobs.build.Contains($fragment)) $fragment
    }
    Assert-Ci ($releaseJobs.build -cnotmatch '(?m)^ +(?:packages|affected):')
    Assert-Ci ($releaseJobs.build -cnotmatch 'uses: \$/\.github/actions/(?:use-)?bonsai-tools')
    Assert-Ci ($release -cmatch '(?m)^          & \$env:BONSAI_CI_PATH release-prerequisites --revision \$env:GITHUB_SHA\r?$')
    Assert-CiSet (Get-CiDependencies $releaseJobs.build) @('validate')
    $consumer=[IO.File]::ReadAllText((Join-Path $repository '.github/actions/use-bonsai-tools/action.yml'))
    Assert-Ci ($consumer.Contains($receiptRevisionCheck))
    if ($hasSharedToolsPackage) {
        foreach ($fragment in @($toolsPackageScript,'Write-MaintenanceToolsPackage','SchemaVersion = 3','Revision = $env:GITHUB_SHA')) { Assert-Ci ($releaseJobs.build.Contains($fragment)) $fragment }
    }
    Assert-Ci ($consumer -cnotmatch '(?m)^\s+(?:continue-on-error|artifact-ids|run-id):')
 }
 planner_reuses_build_but_runs_regressions={
    $planner=$jobs.changes; foreach ($fragment in @('id: compiler','restore-keys:','ci-tool-v3-${{ runner.os }}-${{ runner.arch }}-${{ steps.compiler.outputs.image-identity }}-${{ steps.compiler.outputs.compiler-identity }}','~/.cargo/registry/cache',"'rust-toolchain.toml', '.cargo/**'","'tools/bonsai/**'",'cargo +nightly-2026-11-29 test --locked','test_native_ci_cache.ps1','test_tools_cache_inputs.ps1','test_rust_toolchain.ps1')) { Assert-Ci ($planner.Contains($fragment)) $fragment }
    Assert-Ci ($planner -cnotmatch 'env\.Image(?:OS|Version)') 'Runner OS environment variables are not in GitHub expression env context unless exported.'
    Assert-FoundationPlannerCache $planner
 }
 planner_cache_recovery_guard_mutations_rejected={
    foreach ($pair in @(
        @('!cancelled()','always()'),
        @("steps.cargo-cache.outputs.cache-hit != 'true'",'true'),
        @("steps.cargo-cache.outcome == 'success'",'true'),
        @("steps.ci-regressions.outcome == 'failure'","steps.ci-regressions.outcome == 'skipped'"),
        @('        continue-on-error: true','        continue-on-error: false')
    )) { Assert-CiReject { Assert-FoundationPlannerCache ($jobs.changes.Replace($pair[0],$pair[1])) } }
 }
 cpu_policy_fixtures_run_on_hosted_source_lane={
    $planner=$jobs.changes; Assert-Ci ($planner.Contains('runs-on: ubuntu-24.04-arm')); Assert-Ci ($planner.Contains('pwsh -NoProfile -File "$GITHUB_WORKSPACE/tools/cpu-bundle/test_cpu_bundle.ps1"')); Assert-Ci (-not $planner.Contains('run_device')); Assert-FoundationPlannerCache $planner; Assert-Ci ('tools/native-reference/reference_numerics.rs' -cin $config.package_inputs['bonsai-tools'])
 }
 independent_reference_and_pe_fixtures_gate_the_same_run_package={
    $checks=$jobs[$referenceJob]
    $step='Check independent numerical references and static PE closure without models'
    Assert-Ci ($checks.IndexOf('uses: $/.github/actions/use-bonsai-tools') -lt $checks.IndexOf($step)); Assert-Ci (-not $jobs['tools-package'].Contains($step))
    foreach ($fragment in @('runs-on: windows-11-arm','SwiftBonsai-CheckedTools/bonsai-reference-numerics.exe','$env:BONSAI_REFERENCE_NUMERIC_TOOL = $numeric','tools/native-reference/test_compare.ps1','tools/native-reference/test_audit_retained.ps1',"'tools/row-parallel/test_compare.ps1') -ToolPath `$numeric",'tools/runtime-candidates/test_pe_closure.ps1')) { Assert-Ci ($checks.Contains($fragment)) $fragment }
    Assert-Ci ($checks.Contains("'tools/runtime-candidates/test_pe_closure.ps1') -ToolPath (Join-Path `$env:RUNNER_TEMP 'SwiftBonsai-CheckedTools/bonsai-tools.exe')")) 'PE fixtures must consume the same-run source-bound native CLI.'
    $selection=($checks -split [regex]::Escape($step),2)[1] -split '      - name:',2; Assert-Ci ($selection[0] -cnotmatch '(?m)^\s+if:')
 }
 release_checks_qwen_reference_without_provisioning_swift={
    $release=$jobs['release-integration']
    $qwen=@([regex]::Split($release,'(?m)^      - ') | Where-Object { $_.StartsWith('name: Verify Qwen reference ARM64 runtime') })
    Assert-CiEqual $qwen.Count 1
    foreach ($fragment in @("provision --json (@{ operation = 'engine'; dataDirectory = `$data }", "server-plan --json (@{ dataDirectory = `$data; verification = 'runtime' }", "operation = 'runtime-server-plan'")) { Assert-Ci ($qwen[0].Contains($fragment)) $fragment }
    Assert-Ci ($qwen[0] -cnotmatch '(?m)^        (?:if|continue-on-error):')
    Assert-Ci ($release -cnotmatch 'swift-assessment\.lock|swift-pq2-assessment|useAbliterateLora|useRepackedPtq1')
    Assert-Ci ('config/runtime.lock.json' -cin $config.groups.release.paths)
 }
 check_rust_enforces_non_incremental_production_release_codegen={
    $action=[IO.File]::ReadAllText((Join-Path $repository '.github/actions/check-rust/action.yml'))
    Assert-Ci ($action -cnotmatch '(?m)^\s+incremental:\s*$') 'check-rust must not expose an incremental Release input.'
    Assert-Ci ($action.Contains("`$env:CARGO_INCREMENTAL = '0'")) 'check-rust must disable ambient CARGO_INCREMENTAL.'
    Assert-Ci ($action.Contains("`$env:CARGO_PROFILE_RELEASE_INCREMENTAL = 'false'")) 'check-rust must enforce non-incremental Release codegen.'
    Assert-Ci (-not $action.Contains("`$env:CARGO_PROFILE_RELEASE_INCREMENTAL = 'true'"))
    $workflow=[IO.File]::ReadAllText((Join-Path $repository '.github/workflows/foundation.yml'))
    Assert-Ci ($workflow -cnotmatch '(?m)^\s+incremental:') 'Foundation must use the production Release codegen profile.'
 }
 timing_dispatch_is_separate_from_acceptance_and_cold_cache_reuse={
    $timing=$jobs['build-timings']
    foreach ($fragment in @("github.event_name == 'workflow_dispatch'", "github.ref == 'refs/heads/main'", 'runs-on: windows-11-arm', "build-only: 'true'", 'build-timings: ${{ inputs.build_timings }}')) {
        Assert-Ci ($timing.Contains($fragment)) $fragment
    }
    $gate=if ($hasDaisyRoseChecker) {
        "github.event_name != 'workflow_dispatch' || (inputs.build_timings == 'off' && !inputs.prepare_model_acceptance && !inputs.prepare_daisyrose_checker)"
    } elseif ($hasModelAcceptance) {
        "github.event_name != 'workflow_dispatch' || (inputs.build_timings == 'off' && !inputs.prepare_model_acceptance)"
    } else {
        "github.event_name != 'workflow_dispatch' || inputs.build_timings == 'off'"
    }
    foreach ($job in @($jobs.changes, $jobs.foundation)) { Assert-Ci ($job.Contains($gate)) }
    Assert-Ci ('build-timings' -cnotin (Get-CiDependencies $jobs.foundation))
    $action=[IO.File]::ReadAllText((Join-Path $repository '.github/actions/check-rust/action.yml'))
    foreach ($fragment in @("inputs.build-timings != 'cold'", 'SwiftBonsai-Broker-Cold-', 'steps.cargo-cache.outputs.cache-matched-key', "'--build-timings'")) {
        Assert-Ci ($action.Contains($fragment)) $fragment
    }
 }
 model_acceptance_preparation_is_hosted_only_and_separate_from_foundation={
    if (-not $hasModelAcceptance) {
        Assert-Ci ('model-acceptance-package' -cnotin $jobs.Keys)
        return
    }
    $package=$jobs['model-acceptance-package']
    foreach ($fragment in @("github.event_name == 'workflow_dispatch'", "github.ref == 'refs/heads/main'", 'runs-on: windows-11-arm', "inputs.build_timings == 'off' && inputs.prepare_model_acceptance", '--phase clippy --phase build', 'owner_shutdown_', 'owned_broker_', 'tools/ci/prepare_model_acceptance.ps1', 'native-acceptance-bin-${{ github.run_id }}-${{ github.run_attempt }}')) {
        Assert-Ci ($package.Contains($fragment)) $fragment
    }
    Assert-Ci ($package.IndexOf('--phase clippy --phase build') -lt $package.IndexOf('tools/ci/prepare_model_acceptance.ps1'))
    Assert-Ci ($package.IndexOf('tools/ci/prepare_model_acceptance.ps1') -lt $package.IndexOf('uses: actions/upload-artifact@'))
    Assert-Ci ($package -cnotmatch 'self-hosted|continue-on-error')
    Assert-Ci ('model-acceptance-package' -cnotin (Get-CiDependencies $jobs.foundation))
 }
 daisyrose_checker_preparation_is_opt_in_and_package_only={
    if (-not $hasDaisyRoseChecker) { return }
    Assert-Ci ($workflow -cmatch '(?m)^      prepare_daisyrose_checker:\r?\n        description: [^\r\n]+\r?\n        type: boolean\r?\n        default: false\r?$')
    $job=$jobs['daisyrose-checker-package']
    $guard="    if: github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main' && github.repository == 'symbiogenesis/SnapdragonBonsaiRunner' && inputs.build_timings == 'off' && !inputs.prepare_model_acceptance && inputs.prepare_daisyrose_checker"
    Assert-Ci (($job -split '\r?\n') -ccontains $guard)
    Assert-CiSet (Get-CiDependencies $job) @()
    foreach ($fragment in @('runs-on: windows-11-arm','uses: $/.github/actions/bonsai-tools','build-tools --json',"operation = 'ptq1-capture'",'name: daisyrose-checker-${{ github.run_id }}-${{ github.run_attempt }}','/DaisyRose-Checker/swift_model_check.exe','/DaisyRose-Checker/capture-tools.json','/build-receipt.json')) {
        Assert-Ci ($job.Contains($fragment)) $fragment
    }
    Assert-Ci ('daisyrose-checker-package' -cnotin (Get-CiDependencies $jobs.foundation))
 }
}
if (-not $CandidateRoot) {
    # The trusted push fixture inspects candidate source as data only.
    $cases.maintenance_receipts_bind_exact_identity_and_all_images = {
        . (Join-Path $PSScriptRoot 'maintenance_tools_package.ps1')
        $scratch = New-CiScratch 'bonsai-maintenance-package-'
        try {
            $source = Join-Path $scratch 'source'
            $package = Join-Path $scratch 'package'
            $names = @('bonsai-tools.exe', 'bonsai-reference-numerics.exe', 'bonsai-completion-test-probe.exe')
            foreach ($name in $names) { Write-CiFixture $source $name $name }
            foreach ($identity in @(
                @{ SchemaVersion = 3; Revision = 'source-revision' },
                @{ SchemaVersion = 4; HostId = 'host'; SourceId = 'source'; Toolchain = 'compiler' }
            )) {
                Write-MaintenanceToolsPackage $source $package $identity
                Confirm-MaintenanceToolsReceipt $package $identity 'Wrong receipt'
                foreach ($field in $identity.Keys) {
                    $changed = $identity.Clone()
                    $changed[$field] = 'changed'
                    Assert-CiReject { Confirm-MaintenanceToolsReceipt $package $changed 'Wrong receipt' }
                }
                foreach ($name in $names) {
                    Write-CiFixture $package $name 'changed'
                    Assert-CiReject { Confirm-MaintenanceToolsReceipt $package $identity 'Wrong receipt' } 'Wrong receipt'
                    Write-CiFixture $package $name $name
                }
            }
        } finally { Remove-CiScratch $scratch }
    }
}
Invoke-CiCases $cases $Case
