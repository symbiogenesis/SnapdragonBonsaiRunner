#Requires -Version 7.6

[CmdletBinding(DefaultParameterSetName = 'Smoke')]
param(
    [Parameter(Mandatory, ParameterSetName = 'Prepare')][switch]$Prepare,
    [Parameter(Mandatory, ParameterSetName = 'CollectNotices')][switch]$CollectNotices,
    [Parameter(Mandatory, ParameterSetName = 'Smoke')][ValidatePattern('^nightly-\d{4}-\d{2}-\d{2}-aarch64-pc-windows-msvc$')][string]$Toolchain,
    [Parameter(Mandatory, ParameterSetName = 'Smoke')][string]$CandidatePath,
    [Parameter(Mandatory, ParameterSetName = 'Smoke')][ValidatePattern('^[a-f0-9]{64}$')][string]$CandidateSha256,
    [Parameter(Mandatory, ParameterSetName = 'Smoke')][ValidatePattern('^[a-f0-9]{64}$')][string]$BundledLldSha256,
    [Parameter(Mandatory)][string]$Scratch
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$PSNativeCommandArgumentPassing = 'Standard'

if (-not $IsWindows -or $env:RUNNER_ENVIRONMENT -cne 'github-hosted' -or
    [Runtime.InteropServices.RuntimeInformation]::ProcessArchitecture -ne 'Arm64') {
    throw 'Runner linker smoke requires a GitHub-hosted native Windows ARM64 process.'
}
if ($CollectNotices.IsPresent -ne (-not [string]::IsNullOrEmpty($env:GH_TOKEN))) {
    throw 'Only the dedicated notice collection step receives the GitHub read credential.'
}

function Invoke-Checked([string]$Tool, [string[]]$Arguments) {
    & $Tool @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Tool exited with code $LASTEXITCODE." }
}

function Invoke-Request([string]$Command, [hashtable]$Request) {
    Invoke-Checked $maintenance @($Command, '--json', (ConvertTo-Json -InputObject $Request -Depth 10 -Compress)) |
        Out-String | ConvertFrom-Json -AsHashtable
}

function Get-Identity([string]$Path) {
    $item = Get-Item -LiteralPath $Path
    @{path = $item.FullName; bytes = $item.Length; sha256 = (Get-FileHash -LiteralPath $item.FullName -Algorithm SHA256).Hash.ToLowerInvariant()}
}

function Select-TrialLinker([string]$Arm) {
    if ($Arm -eq 'bald') {
        if ((Get-Identity $CandidatePath).sha256 -cne $CandidateSha256) { throw 'Bald executable changed before use.' }
        $env:BONSAI_TRIAL_BALD_PE_PATH = $CandidatePath
        $env:BONSAI_TRIAL_BALD_PE_SHA256 = $CandidateSha256
    } else {
        $env:BONSAI_TRIAL_BALD_PE_PATH = $null
        $env:BONSAI_TRIAL_BALD_PE_SHA256 = $null
    }
}

$receipt = [ordered]@{
    schemaVersion = 1
    runId = $env:GITHUB_RUN_ID
    runAttempt = $env:GITHUB_RUN_ATTEMPT
    runnerRevision = $env:GITHUB_SHA
    toolchain = $Toolchain
    bundledLldSha256 = $BundledLldSha256
    baldSha256 = $CandidateSha256
    status = 'preflight'
    broker = [ordered]@{}
    portable = [ordered]@{}
}

try {
    $root = (Get-Item -LiteralPath (Join-Path $PSScriptRoot '../..')).FullName
    $git = (Get-Command git.exe -CommandType Application | Select-Object -First 1).Source
    $cargo = (Get-Command cargo.exe -CommandType Application | Select-Object -First 1).Source
    $rustup = (Get-Command rustup.exe -CommandType Application | Select-Object -First 1).Source
    $head = (Invoke-Checked $git @('-C', $root, 'rev-parse', 'HEAD')).Trim()
    if ($head -cne $env:GITHUB_SHA) {
        throw "Runner checkout $head differs from the workflow revision $env:GITHUB_SHA."
    }
    $changes = @(Invoke-Checked $git @('-C', $root, 'status', '--porcelain'))
    if ($changes.Count) {
        throw ('Runner checkout has local changes: ' + (($changes | Select-Object -First 5) -join ', '))
    }
    $target = 'aarch64-pc-windows-msvc'
    if ($Prepare -or $CollectNotices) {
        $pin = Select-String -LiteralPath (Join-Path $root 'rust-toolchain.toml') -Pattern '^channel = "(nightly-\d{4}-\d{2}-\d{2})"$'
        if ($null -eq $pin) { throw 'Runner needs a dated Rust nightly pin.' }
        $Toolchain = "$($pin.Matches[0].Groups[1].Value)-$target"
    }
    if ($Prepare) { Invoke-Checked $rustup @('toolchain', 'install', $Toolchain, '--profile', 'minimal') }
    $rustc = (Invoke-Checked $rustup @('which', '--toolchain', $Toolchain, 'rustc')).Trim()
    $rustRoot = Split-Path -Parent (Split-Path -Parent $rustc)
    $lld = Get-Identity (Join-Path $rustRoot "lib/rustlib/$target/bin/rust-lld.exe")
    if ($PSCmdlet.ParameterSetName -eq 'Smoke' -and $lld.sha256 -cne $BundledLldSha256) {
        throw 'The Rust toolchain linker differs from the prepared compiler.'
    }
    $receipt.rustcSha256 = (Get-Identity $rustc).sha256
    $receipt.runnerLockSha256 = (Get-Identity (Join-Path $root 'Cargo.lock')).sha256
    $receipt.runnerCargoConfigSha256 = (Get-Identity (Join-Path $root '.cargo/config.toml')).sha256
    $inferenceLockSha256 = (Get-Identity (Join-Path $root 'config/prism-inference.lock.json')).sha256

    Select-TrialLinker 'lld'
    $env:CARGO_HOME = Join-Path $Scratch 'registry'
    $bootstrap = Join-Path $Scratch 'bootstrap'
    $maintenance = Join-Path $bootstrap "$target/release/bonsai-tools.exe"
    if ($Prepare) {
        $null = New-Item -ItemType Directory -Path $Scratch
        $manifest = Join-Path $root 'Cargo.toml'
        $env:CARGO_NET_OFFLINE = $null
        Invoke-Checked $cargo @("+$Toolchain", 'fetch', '--locked', '--target', $target, '--manifest-path', $manifest)
        $env:CARGO_NET_OFFLINE = 'true'
        Invoke-Checked $cargo @("+$Toolchain", 'build', '--locked', '--release', '--target', $target,
            '--target-dir', $bootstrap, '--manifest-path', $manifest, '-p', 'bonsai-tools', '--bin', 'bonsai-tools')
        $version = Invoke-Checked $maintenance @('--version') | Out-String | ConvertFrom-Json
        if ($version.CompiledInferenceLockSha256 -cne $inferenceLockSha256) {
            throw 'The checked-out Prism runtime lock differs from the compiled maintenance lock.'
        }
        "sha256=$((Get-Identity $maintenance).sha256)" >> $env:GITHUB_OUTPUT
        return
    }

    $env:CARGO_NET_OFFLINE = 'true'
    $maintenanceIdentity = Get-Identity $maintenance
    if ($maintenanceIdentity.sha256 -cne $env:BONSAI_RUNNER_MAINTENANCE_SHA256) {
        throw 'The Runner maintenance executable differs from the token-free build step.'
    }
    $noticePath = Join-Path $Scratch 'THIRD-PARTY-NOTICES.txt'
    if ($CollectNotices) {
        $null = Invoke-Request 'release-package' @{
            operation = 'collect-notices'; repositoryRoot = $root; outputPath = $noticePath
        }
        "sha256=$((Get-Identity $noticePath).sha256)" >> $env:GITHUB_OUTPUT
        return
    }

    $notice = Get-Identity $noticePath
    if ($notice.sha256 -cne $env:BONSAI_RUNNER_NOTICE_SHA256) {
        throw 'The notice file differs from the authenticated collection step.'
    }
    $receipt.maintenanceSha256 = $maintenanceIdentity.sha256
    $receipt.thirdPartyNoticesSha256 = $notice.sha256
    $env:BONSAI_TOOLS_PATH = $maintenance

    $arms = [ordered]@{}
    foreach ($arm in @('lld', 'bald')) {
        $receipt.status = "build-and-run-broker-$arm"
        Select-TrialLinker $arm
        $armScratch = Join-Path $Scratch $arm
        $targetRoot = Join-Path $armScratch 't'
        $data = Join-Path $armScratch 'data'
        $working = Join-Path $armScratch 'work'
        $buildClock = [Diagnostics.Stopwatch]::StartNew()
        $built = Invoke-Request 'source-build' @{
            operation = 'chat'; repositoryRoot = $root; targetDirectory = $targetRoot
            dataDirectory = $data; workingDirectory = $working; packages = @('bonsai-broker')
        }
        $buildClock.Stop()
        $effectiveTarget = if ($arm -eq 'bald') {
            Join-Path $targetRoot "bald-v2-$($CandidateSha256.Substring(0, 24))"
        } else { $targetRoot }
        $expected = Join-Path $effectiveTarget "$target/release/bonsai-broker.exe"
        if ([IO.Path]::GetFullPath($built.TargetDirectory) -ine [IO.Path]::GetFullPath($effectiveTarget) -or
            [IO.Path]::GetFullPath($built.BrokerPath) -ine [IO.Path]::GetFullPath($expected)) {
            throw 'The broker did not come from the selected linker build directory.'
        }
        $help = @(Invoke-Checked $built.BrokerPath @('--help')) -join "`n"
        if (-not $help.Contains('Usage: bonsai-broker --development')) { throw 'Unexpected broker help output.' }
        $brokerImage = Get-Identity $built.BrokerPath
        $receipt.broker[$arm] = [ordered]@{
            imageSha256 = $brokerImage.sha256
            loaderPassed = $true
            sourceBuildElapsedMilliseconds = $buildClock.ElapsedMilliseconds
        }
        $receipt.status = "bind-broker-debug-output-$arm"
        $broker = Invoke-Request 'pe-closure' @{operation = 'bind-cargo-linker-output'; image = $brokerImage}
        $arms[$arm] = @{target = $targetRoot; data = $data; scratch = $armScratch; output = $broker; help = $help}
    }
    $receipt.status = 'compare-broker-link-outputs'
    $receipt.brokerComparison = Invoke-Request 'pe-closure' @{
        operation = 'compare-linker-outputs'; baseline = $arms.lld.output; candidate = $arms.bald.output
    }
    $receipt.brokerHelpMatched = $arms.lld.help -ceq $arms.bald.help
    if ($receipt.brokerComparison.passed -ne $true -or -not $receipt.brokerHelpMatched) {
        throw 'The broker executable metadata or native help output differs between linkers.'
    }

    foreach ($arm in @('lld', 'bald')) {
        $receipt.status = "build-and-smoke-portable-$arm"
        Select-TrialLinker $arm
        $lane = $arms[$arm]
        $bundle = Join-Path $lane.scratch 'runner.exe'
        $built = Invoke-Request 'release-package' @{
            operation = 'source-build'; repositoryRoot = $root; targetDirectory = $lane.target
            dataDirectory = $lane.data; outputPath = $bundle; thirdPartyNotices = $notice
        }
        if ($built.ThirdPartyNoticesSha256 -cne $notice.sha256) { throw 'The bundle must use the reviewed notice file.' }
        if ($arm -eq 'bald' -and ($built.TrialLinkerSha256 -cne $CandidateSha256 -or $built.ReleaseQualified -ne $false)) {
            throw 'The bundled candidate did not report its exact experimental linker identity.'
        }
        if ($arm -eq 'lld' -and $built.Contains('TrialLinkerSha256')) {
            throw 'The baseline unexpectedly reported an experimental linker.'
        }
        $identity = Get-Identity $bundle
        $observed = Invoke-Request 'release-package' @{
            operation = 'executable-smoke'; executablePath = $identity.path
            manifestSha256 = $built.ManifestSha256; evidenceDirectory = (Join-Path $lane.scratch 'smoke')
            inferenceLockSha256 = $inferenceLockSha256
        }
        if ($observed.executableSha256 -cne $identity.sha256 -or $observed.sourceRevision -cne $head -or
            $observed.manifestSha256 -cne $built.ManifestSha256 -or $observed.verifiedInferenceLockSha256 -cne $inferenceLockSha256 -or
            -not $observed.guiSubsystemVerified -or -not $observed.inventoryVerified -or -not $observed.extractionVerified -or
            -not $observed.maintenanceExecutableStarted -or -not $observed.extractedFilesRemoved -or
            $observed.modelStarted -ne $false -or $observed.softwareInstalled -ne $false) {
            throw 'Portable smoke did not establish the compiled package identity and loader result.'
        }
        $receipt.portable[$arm] = $observed
    }
    $receipt.status = 'passed'
} catch {
    $message = ($_.Exception.Message -replace '[\r\n]+', ' ').Trim().Replace($Scratch, '<scratch>')
    $receipt.failure = $message.Substring(0, [Math]::Min($message.Length, 360))
    throw
} finally {
    $env:BONSAI_TRIAL_BALD_PE_PATH = $null
    $env:BONSAI_TRIAL_BALD_PE_SHA256 = $null
    if ($PSCmdlet.ParameterSetName -eq 'Smoke') {
        @('## Runner broker and portable smoke', '```json', ($receipt | ConvertTo-Json -Depth 12), '```') |
            Add-Content -LiteralPath $env:GITHUB_STEP_SUMMARY
        Write-Output ('Runner linker compatibility receipt ' + ($receipt | ConvertTo-Json -Depth 12 -Compress))
    }
}
