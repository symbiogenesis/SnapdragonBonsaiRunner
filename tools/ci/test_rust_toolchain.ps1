#Requires -Version 7.6
param([string]$Case,[string]$CandidateRoot)
. (Join-Path $PSScriptRoot 'test_support.ps1')
$repository=if ($CandidateRoot) { (Resolve-Path -LiteralPath $CandidateRoot).ProviderPath } else { Split-Path (Split-Path $PSScriptRoot -Parent) -Parent }
$steps=Get-CiActionSteps ([IO.File]::ReadAllText((Join-Path $repository '.github/actions/rust-toolchain/action.yml')))
function New-ToolchainPhase([string]$Name,[hashtable]$Environment=@{}) { return @{Name=$Name; Environment=$Environment} }
function Invoke-ToolchainFixture([object[]]$Phases) {
    $scratch=New-CiScratch 'bonsai-toolchain-control-'; $original=@{}; foreach ($entry in [Environment]::GetEnvironmentVariables().GetEnumerator()) { $original[$entry.Key]=$entry.Value }
    try {
        $initial = @{
            PINNED_TOOLCHAIN='nightly-2026-11-29-aarch64-pc-windows-msvc'; REQUIRED_COMPONENTS='rustfmt,clippy'; EXPECTED_HOST=''
            RUNNER_ENVIRONMENT='github-hosted'; ImageOS='fixture-os'; ImageVersion='fixture-image'
            RUNNER_TEMP=$scratch; GITHUB_WORKSPACE=(Join-Path $scratch 'workspace')
            GITHUB_OUTPUT=(Join-Path $scratch 'output'); GITHUB_ENV=(Join-Path $scratch 'environment')
            RUSTUP_HOME=$null; RESTORED_CACHE=''; FIXTURE_HOME=(Join-Path $scratch 'rustup')
            FIXTURE_HOST='aarch64-pc-windows-msvc'; FIXTURE_COMPONENTS='clippy,rustfmt'; FIXTURE_SYSROOT=''; FIXTURE_CACHED_COMPILER='false'
        }
        foreach ($key in $initial.Keys) { [Environment]::SetEnvironmentVariable($key,$initial[$key]) }; Remove-Item Env:BONSAI_RUST_TOOLCHAIN_VERIFIED_KEY -ErrorAction SilentlyContinue
        function rustup {
            $rustupHome = if ($env:RUSTUP_HOME) { $env:RUSTUP_HOME } else { $env:FIXTURE_HOME }
            if ($args[0] -ceq 'show' -and $args[1] -ceq 'home') { return $rustupHome }
            if ($args[0] -ceq 'toolchain' -and $args[1] -ceq 'install') { $installCalls.Add(@($args)); return }
            if ($args[0] -ceq 'run' -and $args[-1] -ceq '-vV') { return @('rustc fixture',"host: $env:FIXTURE_HOST") }
            if ($args[0] -ceq 'run' -and $args[-1] -ceq 'sysroot') { if ($env:FIXTURE_SYSROOT) { return $env:FIXTURE_SYSROOT }; return Join-Path (Join-Path $rustupHome 'toolchains') $env:PINNED_TOOLCHAIN }
            if ($args[0] -ceq 'component') { return @($env:FIXTURE_COMPONENTS -split ',' | Where-Object { $_ }) }
            throw "Unexpected rustup fixture invocation: $args"
        }
        function Read-ToolchainFields([string]$Path) { $fields=@{}; foreach ($line in [IO.File]::ReadAllLines($Path)) { if ($line) { $pair=$line -split '=',2; $fields[$pair[0]]=$pair[1] } }; return $fields }
        $results=@(); $selected=@{}
        foreach ($phase in $Phases) {
            foreach ($key in $phase.Environment.Keys) { [Environment]::SetEnvironmentVariable($key,$phase.Environment[$key]) }
            $installCalls = [Collections.Generic.List[object]]::new()
            [IO.File]::WriteAllText($env:GITHUB_OUTPUT,''); [IO.File]::WriteAllText($env:GITHUB_ENV,''); $failure=$null
            try {
                switch -CaseSensitive ($phase.Name) {
                    'paths' {
                        & ([scriptblock]::Create((Get-CiActionBody $steps['Identify the exact toolchain directory and runner image']))) | Out-Null
                    }
                    'install' {
                        $env:REQUIRED_COMPONENTS = $selected.components
                        $env:TOOLCHAIN_PATH = $selected['toolchain-path']
                        if ($env:FIXTURE_CACHED_COMPILER -ceq 'true') {
                            $compiler = if ($IsWindows) { 'bin/rustc.exe' } else { 'bin/rustc' }
                            Write-CiFixture $env:TOOLCHAIN_PATH $compiler 'Synthetic cached compiler marker.'
                        }
                        & ([scriptblock]::Create((Get-CiActionBody $steps['Install the pinned compiler on a cache miss']))) | Out-Null
                    }
                    'verify' {
                        $env:REQUIRED_COMPONENTS = $selected.components
                        $env:EXPECTED_HOST = $selected.host
                        $env:TOOLCHAIN_PATH = $selected['toolchain-path']
                        $env:TOOLCHAIN_REUSE_KEY = $selected['reuse-key']
                        & ([scriptblock]::Create((Get-CiActionBody $steps['Verify the compiler and all required components']))) | Out-Null
                    }
                    default { throw "Unknown toolchain fixture phase: $($phase.Name)" }
                }
            } catch { $failure=$_.ToString() }
            $outputs=Read-ToolchainFields $env:GITHUB_OUTPUT; $published=Read-ToolchainFields $env:GITHUB_ENV
            foreach ($key in $published.Keys) { [Environment]::SetEnvironmentVariable($key,$published[$key]) }; if ($phase.Name -ceq 'paths' -and -not $failure) { $selected=$outputs }
            $results+=@{Outputs=$outputs; Published=$published; Failure=$failure; InstallCalls=$installCalls; RunnerTemp=$env:RUNNER_TEMP}
        }
        return ,$results
    } finally { foreach ($name in @([Environment]::GetEnvironmentVariables().Keys)) { if (-not $original.ContainsKey($name)) { [Environment]::SetEnvironmentVariable($name,$null) } }; foreach ($name in $original.Keys) { [Environment]::SetEnvironmentVariable($name,$original[$name]) }; Remove-CiScratch $scratch }
}
$cases=[ordered]@{
 repeat_reuses_only_after_verification={
    $results=Invoke-ToolchainFixture @((New-ToolchainPhase paths),(New-ToolchainPhase paths),(New-ToolchainPhase verify),(New-ToolchainPhase paths @{REQUIRED_COMPONENTS='clippy rustfmt rustfmt';EXPECTED_HOST=''}),(New-ToolchainPhase verify))
    Assert-CiEqual @($results | ForEach-Object { $_.Outputs['reuse-verified'] }) @('false','false',$null,'true',$null); Assert-Ci (@($results | Where-Object Failure).Count -eq 0); Assert-CiSet $results[2].Published.Keys $results[4].Published.Keys; Assert-CiEqual $results[2].Published['BONSAI_RUST_TOOLCHAIN_VERIFIED_KEY'] $results[4].Published['BONSAI_RUST_TOOLCHAIN_VERIFIED_KEY']; Assert-Ci ($results[4].Outputs.ContainsKey('compiler-identity'))
 }
 minimal_then_full_cannot_skip_installation={ $results=Invoke-ToolchainFixture @((New-ToolchainPhase paths @{REQUIRED_COMPONENTS=''}),(New-ToolchainPhase verify),(New-ToolchainPhase paths @{REQUIRED_COMPONENTS='rustfmt,clippy';EXPECTED_HOST=''})); Assert-CiEqual $results[-1].Outputs['reuse-verified'] 'false'; Assert-Ci ($results[0].Outputs['reuse-key'] -cne $results[-1].Outputs['reuse-key']) }
 changed_image_or_toolchain_cannot_reuse={ foreach ($changes in @(@{ImageVersion='new-image'},@{PINNED_TOOLCHAIN='nightly-2026-11-11-aarch64-pc-windows-msvc'})) { $changes.REQUIRED_COMPONENTS='clippy,rustfmt'; $changes.EXPECTED_HOST=''; $results=Invoke-ToolchainFixture @((New-ToolchainPhase paths),(New-ToolchainPhase verify),(New-ToolchainPhase paths $changes)); Assert-CiEqual $results[-1].Outputs['reuse-verified'] 'false' } }
 reuse_rejects_host_sysroot_missing_component={ foreach ($changes in @(@{FIXTURE_HOST='x86_64-pc-windows-msvc'},@{FIXTURE_SYSROOT=$repository},@{FIXTURE_COMPONENTS='rustfmt'})) { $results=Invoke-ToolchainFixture @((New-ToolchainPhase paths),(New-ToolchainPhase verify),(New-ToolchainPhase paths @{REQUIRED_COMPONENTS='clippy,rustfmt';EXPECTED_HOST=''}),(New-ToolchainPhase verify $changes)); Assert-CiEqual $results[2].Outputs['reuse-verified'] 'true'; Assert-Ci (-not [string]::IsNullOrEmpty($results[-1].Failure)); Assert-CiEqual $results[-1].Published.Count 0 } }
 hosted_windows_uses_a_job_local_rustup_home={
    $results = Invoke-ToolchainFixture @(
        (New-ToolchainPhase paths @{RUNNER_ENVIRONMENT='self-hosted'}),
        (New-ToolchainPhase paths @{RUNNER_ENVIRONMENT='github-hosted'}),
        (New-ToolchainPhase verify)
    )
    Assert-Ci (@($results | Where-Object Failure).Count -eq 0)
    Assert-Ci (-not $results[0].Published.ContainsKey('RUSTUP_HOME'))
    Assert-CiEqual $results[1].Outputs['cache-compatible'] 'true'
    $toolchain = 'nightly-2026-11-29-aarch64-pc-windows-msvc'
    $ownerToolchains = Join-Path $results[0].RunnerTemp 'rustup/toolchains'
    Assert-CiEqual $results[0].Outputs['toolchain-path'] (Join-Path $ownerToolchains $toolchain)
    if ($IsWindows) {
        $rustupHome = $results[1].Published['RUSTUP_HOME']
        Assert-CiEqual $rustupHome (Join-Path $results[1].RunnerTemp 'bonsai-rustup')
        Assert-CiEqual $results[1].Outputs['toolchain-path'] (Join-Path (Join-Path $rustupHome 'toolchains') $toolchain)
        $drive = if ([IO.Path]::GetPathRoot($rustupHome) -ieq 'C:\') { 'D:\' } else { 'C:\' }
        $crossDrive = Invoke-ToolchainFixture @((New-ToolchainPhase paths @{GITHUB_WORKSPACE=($drive + 'workspace')}))
        Assert-Ci (-not $crossDrive[0].Failure)
        Assert-CiEqual $crossDrive[0].Outputs['cache-compatible'] 'false'
    } else {
        Assert-Ci (-not $results[1].Published.ContainsKey('RUSTUP_HOME'))
        Assert-CiEqual $results[1].Outputs['toolchain-path'] $results[0].Outputs['toolchain-path']
    }
 }
 restored_cache_requires_a_compiler={
    $installArguments = @('toolchain','install','nightly-2026-11-29-aarch64-pc-windows-msvc','--profile','minimal','--no-self-update','--component','clippy,rustfmt')
    $scenarios = @(
        @{CacheResult='true'; CompilerPresent='false'; CacheHit='false'},
        @{CacheResult='true'; CompilerPresent='true'; CacheHit='true'},
        @{CacheResult=''; CompilerPresent='false'; CacheHit='false'}
    )
    foreach ($scenario in $scenarios) {
        $results = Invoke-ToolchainFixture @(
            (New-ToolchainPhase paths),
            (New-ToolchainPhase install @{RESTORED_CACHE=$scenario.CacheResult; FIXTURE_CACHED_COMPILER=$scenario.CompilerPresent}),
            (New-ToolchainPhase verify)
        )
        Assert-Ci (@($results | Where-Object Failure).Count -eq 0)
        Assert-CiEqual $results[1].Outputs['cache-hit'] $scenario.CacheHit
        if ($scenario.CacheHit -ceq 'true') {
            Assert-CiEqual $results[1].InstallCalls.Count 0
        } else {
            Assert-CiEqual $results[1].InstallCalls.Count 1
            Assert-CiEqual $results[1].InstallCalls[0] $installArguments
        }
        Assert-Ci ($results[2].Outputs.ContainsKey('compiler-identity'))
    }
 }
 only_transfer_and_installation_gated={
    $cache = $steps['Reuse only the exact toolchain directory']
    $install = $steps['Install the pinned compiler on a cache miss']
    Assert-Ci ($cache.Contains("steps.paths.outputs.reuse-verified != 'true'"))
    Assert-Ci ($cache.Contains("steps.paths.outputs.cache-compatible == 'true'"))
    Assert-Ci ($install -cmatch "(?m)^      if: steps\.paths\.outputs\.reuse-verified != 'true'$")
    Assert-Ci ($install.Contains('RESTORED_CACHE: ${{ steps.cache.outputs.cache-hit }}'))
    Assert-Ci (-not $steps['Verify the compiler and all required components'].Contains('      if:'))
    Assert-Ci (-not $cache.Contains('BONSAI_RUST_TOOLCHAIN_VERIFIED_KEY'))
 }
}
Invoke-CiCases $cases $Case
