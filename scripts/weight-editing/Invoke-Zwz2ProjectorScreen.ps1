#Requires -Version 7.6

<#
.SYNOPSIS
External-staging qualification adapter for ZwZ2 projector discovery, paired held-out capture, and readiness gates.
.DESCRIPTION
Stages prebuilt bonsai-tools.exe, any source-built server binaries, and U5 control receipts in a temporary
directory outside any .git checkout so validate_external_path never blocks, captures monotonic/UTC owner
clocks and GetSystemPowerStatus snapshots across outer and per-arm boundaries, and drives `bonsai-tools zwz2-screen`
for DiscoveryBonsai, DiscoveryZwz2, DiscoveryPair, HeldoutPair, or Readiness without invoking Cargo or Python.
.EXAMPLE
./scripts/weight-editing/Invoke-Zwz2ProjectorScreen.ps1 -Mode Readiness -PrintRequestOnly
#>
[CmdletBinding()]
[OutputType([string])]
param(
    [ValidateSet('DiscoveryBonsai', 'DiscoveryZwz2', 'DiscoveryPair', 'HeldoutPair', 'Readiness')]
    [string]$Mode = 'DiscoveryPair',

    [ValidateSet('single-image-tiled', 'single-image')]
    [string]$Profile = 'single-image-tiled',

    [ValidateSet('none', 'daisyrose')]
    [string]$AdapterMode = 'none',

    [ValidateRange(30, 900)]
    [int]$AllowanceSeconds = 840,

    [int]$EstimatedTotalSeconds = 660,

    [string]$BudgetReason = 'Predeclared ZwZ2 projector qualification workload.',

    [Alias('CandidateSourceBuildTrial')]
    [switch]$SourceBuildTrial,

    [string]$DataDirectory,

    [Alias('BonsaiToolsPath')]
    [string]$ToolPath,

    [string]$BonsaiServerPath,

    [string]$Zwz2ServerPath,

    [string]$OutputDirectory,

    [string]$OutputReceiptPath,

    [string]$BonsaiDiscoveryReceiptPath,

    [string]$Zwz2DiscoveryReceiptPath,

    [string]$U5AlphaPath,

    [string]$U5BravoPath,

    [switch]$PrintRequestOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

Import-Module -Name (Join-Path -Path $PSScriptRoot -ChildPath 'WeightEditing.Common.psm1') -Force

function Format-CanonicalUtcTimestamp {
    param([Parameter(Mandatory)][DateTimeOffset]$Timestamp)
    return $Timestamp.UtcDateTime.ToString('yyyy-MM-ddTHH:mm:ss.fffffffZ', [System.Globalization.CultureInfo]::InvariantCulture)
}

function ConvertTo-ObservedPowerSnapshot {
    param($Snapshot)
    if ($null -eq $Snapshot -or $Snapshot.source -cne 'GetSystemPowerStatus' -or $Snapshot.batterySaver -isnot [bool]) {
        return [ordered]@{
            status          = 'unknown'
            source          = 'GetSystemPowerStatus'
            ac_online       = $null
            battery_saver   = $null
            battery_percent = $null
        }
    }
    $acOnline = if ($Snapshot.acConnected -is [bool]) { [bool]$Snapshot.acConnected } else { $null }
    $batteryPercent = if ($null -ne $Snapshot.chargePercent) { [int]$Snapshot.chargePercent } else { $null }
    return [ordered]@{
        status          = 'observed'
        source          = 'GetSystemPowerStatus'
        ac_online       = $acOnline
        battery_saver   = [bool]$Snapshot.batterySaver
        battery_percent = $batteryPercent
    }
}

function Test-HasGitAncestor {
    param([Parameter(Mandatory)][string]$Path)
    $current = [System.IO.Path]::GetFullPath($Path)
    if (Test-Path -LiteralPath $current -PathType Leaf) {
        $current = [System.IO.Path]::GetDirectoryName($current)
    }
    while (-not [string]::IsNullOrWhiteSpace($current)) {
        $gitMarker = Join-Path -Path $current -ChildPath '.git'
        if (Test-Path -LiteralPath $gitMarker) {
            return $true
        }
        $parent = [System.IO.Path]::GetDirectoryName($current)
        if ([string]::IsNullOrWhiteSpace($parent) -or $parent -ceq $current) { break }
        $current = $parent
    }
    return $false
}

function Get-FileIdentity {
    param([Parameter(Mandatory)][string]$Path, [string]$Label = 'File')
    $full = [System.IO.Path]::GetFullPath($Path)
    if (-not (Test-Path -LiteralPath $full -PathType Leaf)) {
        throw "$Label was not found at '$full'."
    }
    $info = [System.IO.FileInfo]::new($full)
    $sha = (Get-FileHash -LiteralPath $full -Algorithm SHA256).Hash.ToLowerInvariant()
    return [pscustomobject]@{
        path   = $full
        bytes  = [long]$info.Length
        sha256 = $sha
    }
}

function Copy-FileToExternalStage {
    param(
        [Parameter(Mandatory)][string]$SourcePath,
        [Parameter(Mandatory)][string]$StageRoot,
        [Parameter(Mandatory)][string]$RelativeDestination,
        [string]$Label = 'Staged file'
    )
    $sourceFull = [System.IO.Path]::GetFullPath($SourcePath)
    if (-not (Test-Path -LiteralPath $sourceFull -PathType Leaf)) {
        throw "$Label source file was not found: '$sourceFull'."
    }
    $destFull = [System.IO.Path]::GetFullPath((Join-Path -Path $StageRoot -ChildPath $RelativeDestination))
    $destParent = [System.IO.Path]::GetDirectoryName($destFull)
    if (-not (Test-Path -LiteralPath $destParent -PathType Container)) {
        [void](New-Item -Path $destParent -ItemType Directory -Force)
    }
    Copy-Item -LiteralPath $sourceFull -Destination $destFull -Force
    return (Get-FileIdentity -Path $destFull -Label $Label)
}

function Write-Utf8NoBomJson {
    param(
        [Parameter(Mandatory)][string]$Path,
        [Parameter(Mandatory)]$Data
    )
    $full = [System.IO.Path]::GetFullPath($Path)
    $parent = [System.IO.Path]::GetDirectoryName($full)
    if (-not (Test-Path -LiteralPath $parent -PathType Container)) {
        [void](New-Item -Path $parent -ItemType Directory -Force)
    }
    $json = $Data | ConvertTo-Json -Depth 32
    [System.IO.File]::WriteAllText($full, $json, [System.Text.UTF8Encoding]::new($false))
    return (Get-FileIdentity -Path $full -Label 'Output JSON')
}

function Invoke-StagedZwz2Screen {
    param(
        [Parameter(Mandatory)][string]$ExePath,
        [Parameter(Mandatory)][string]$StageRoot,
        [Parameter(Mandatory)][string]$RequestName,
        [Parameter(Mandatory)]$Request
    )

    $reqPath = Join-Path -Path $StageRoot -ChildPath ("request-$RequestName.json")
    $reqJson = $Request | ConvertTo-Json -Depth 32 -Compress
    [System.IO.File]::WriteAllText($reqPath, $reqJson, [System.Text.UTF8Encoding]::new($false))

    $utf8NoBom = [System.Text.UTF8Encoding]::new($false)
    $psi = [System.Diagnostics.ProcessStartInfo]::new()
    $psi.FileName = $ExePath
    $psi.Arguments = "zwz2-screen --request `"$reqPath`""
    $psi.WorkingDirectory = $StageRoot
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.StandardOutputEncoding = $utf8NoBom
    $psi.StandardErrorEncoding = $utf8NoBom

    $process = [System.Diagnostics.Process]::new()
    $process.StartInfo = $psi
    try {
        if (-not $process.Start()) {
            throw "Failed to launch '$ExePath zwz2-screen --request $reqPath'."
        }
        $stdoutTask = $process.StandardOutput.ReadToEndAsync()
        $stderrTask = $process.StandardError.ReadToEndAsync()
        $process.WaitForExit()
        $stdoutText = $stdoutTask.GetAwaiter().GetResult()
        $stderrText = $stderrTask.GetAwaiter().GetResult()

        $parsed = $null
        if (-not [string]::IsNullOrWhiteSpace($stdoutText)) {
            try {
                $parsed = $stdoutText | ConvertFrom-Json -Depth 64
            } catch {
                $parsed = $null
            }
        }

        return [pscustomobject]@{
            exitCode   = [int]$process.ExitCode
            stdoutText = $stdoutText
            stderrText = $stderrText.Trim()
            response   = $parsed
        }
    } finally {
        $process.Dispose()
    }
}

function Resolve-ToolSourcePath {
    param([string]$ExplicitToolPath, [string]$Root)
    if (-not [string]::IsNullOrWhiteSpace($ExplicitToolPath)) {
        return [System.IO.Path]::GetFullPath($ExplicitToolPath)
    }
    if (-not [string]::IsNullOrWhiteSpace($env:BONSAI_TOOLS_PATH)) {
        return [System.IO.Path]::GetFullPath($env:BONSAI_TOOLS_PATH)
    }
    return (Resolve-BonsaiToolsExe -RepoRoot $Root)
}

function Resolve-EffectiveDataDirectory {
    param([string]$ExplicitDataDirectory, [switch]$AllowTemplate)
    if (-not [string]::IsNullOrWhiteSpace($ExplicitDataDirectory)) {
        return [System.IO.Path]::GetFullPath($ExplicitDataDirectory)
    }
    if (-not [string]::IsNullOrWhiteSpace($env:BONSAI_DATA_DIRECTORY)) {
        return [System.IO.Path]::GetFullPath($env:BONSAI_DATA_DIRECTORY)
    }
    if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        return [System.IO.Path]::GetFullPath((Join-Path -Path $env:LOCALAPPDATA -ChildPath 'SnapdragonBonsai'))
    }
    if ($AllowTemplate) {
        return 'C:\External\SnapdragonBonsai'
    }
    throw 'Supply -DataDirectory (or set BONSAI_DATA_DIRECTORY / LOCALAPPDATA).'
}

function Get-DiscoveryPinFromReceiptFile {
    param(
        [Parameter(Mandatory)][string]$ReceiptPath,
        [Parameter(Mandatory)][string]$StageRoot,
        [Parameter(Mandatory)][string]$StageName,
        [string]$DefaultHelperSha256
    )

    $full = [System.IO.Path]::GetFullPath($ReceiptPath)
    if (-not (Test-Path -LiteralPath $full -PathType Leaf)) {
        throw "Discovery receipt file not found: '$full'."
    }
    $staged = if (Test-HasGitAncestor -Path $full) {
        Copy-FileToExternalStage -SourcePath $full -StageRoot $StageRoot -RelativeDestination $StageName -Label 'Discovery receipt'
    } else {
        Get-FileIdentity -Path $full -Label 'Discovery receipt'
    }
    $doc = Get-Content -LiteralPath $staged.path -Raw -Encoding UTF8 | ConvertFrom-Json -Depth 64
    $inner = if ($doc.PSObject.Properties['discovery'] -and $null -ne $doc.discovery) { $doc.discovery } else { $doc }
    $helperSha = if ($inner.PSObject.Properties['helperIdentity'] -and $null -ne $inner.helperIdentity -and -not [string]::IsNullOrWhiteSpace([string]$inner.helperIdentity.sha256)) {
        [string]$inner.helperIdentity.sha256
    } elseif ($doc.PSObject.Properties['prebuiltHelperSha256'] -and -not [string]::IsNullOrWhiteSpace([string]$doc.prebuiltHelperSha256)) {
        [string]$doc.prebuiltHelperSha256
    } elseif (-not [string]::IsNullOrWhiteSpace($DefaultHelperSha256)) {
        $DefaultHelperSha256
    } else {
        throw "Discovery receipt '$full' is missing helperIdentity.sha256."
    }

    $pin = [ordered]@{
        receiptPath   = $staged.path
        receiptSha256 = $staged.sha256
        helperSha256  = $helperSha
    }
    $pinScope = if ($inner.PSObject.Properties['serverPinScope']) { [string]$inner.serverPinScope } else { '' }
    if ($pinScope -ceq 'source-built-trial') {
        $serverSha = [string]$inner.serverIdentity.sha256
        if ([string]::IsNullOrWhiteSpace($serverSha)) {
            throw "Source-built discovery receipt '$full' is missing serverIdentity.sha256."
        }
        $pin['sourceBuildServerSha256'] = $serverSha
    }
    return [pscustomobject]@{
        pin     = $pin
        receipt = $inner
    }
}

function Build-OwnerDiscoveryEnvelope {
    param(
        [Parameter(Mandatory)][string]$Workload,
        [string]$RunnerRevision,
        [Parameter(Mandatory)][string]$HelperSha256,
        [Parameter(Mandatory)][int]$EstimatedSeconds,
        [Parameter(Mandatory)][int]$Allowance,
        [Parameter(Mandatory)][string]$Reason,
        [Parameter(Mandatory)][string]$StartUtc,
        [Parameter(Mandatory)]$PowerBefore,
        [Parameter(Mandatory)]$PowerAfter,
        [Parameter(Mandatory)][int]$ExitCode,
        [string]$OperatorError,
        [Parameter(Mandatory)][double]$ElapsedMsBeforeSeal,
        $DiscoveryReceipt
    )

    return [ordered]@{
        schemaVersion               = 1
        workload                    = $Workload
        runnerRevision              = $RunnerRevision
        prebuiltHelperSha256        = $HelperSha256
        estimatedTotalSeconds       = $EstimatedSeconds
        allowanceSeconds            = $Allowance
        budgetReason                = $Reason
        originalStartUtc            = $StartUtc
        operatorPowerBefore         = $PowerBefore
        operatorPowerAfter          = $PowerAfter
        helperExitCode              = $ExitCode
        operatorError               = if ([string]::IsNullOrWhiteSpace($OperatorError)) { $null } else { $OperatorError }
        elapsedMillisecondsBeforeSeal = [Math]::Round($ElapsedMsBeforeSeal, 3)
        discovery                   = $DiscoveryReceipt
    }
}

if ($EstimatedTotalSeconds -lt 1 -or $EstimatedTotalSeconds -gt $AllowanceSeconds) {
    throw "EstimatedTotalSeconds ($EstimatedTotalSeconds) must be within 1..$AllowanceSeconds."
}
if ($AllowanceSeconds -gt 300 -and [string]::IsNullOrWhiteSpace($BudgetReason)) {
    throw '-BudgetReason is required when -AllowanceSeconds exceeds 300.'
}

$startedTick = [Diagnostics.Stopwatch]::GetTimestamp()
$clockFreq = [Diagnostics.Stopwatch]::Frequency
$startedDateTime = [DateTimeOffset]::UtcNow
$startedUtc = Format-CanonicalUtcTimestamp -Timestamp $startedDateTime
$workDeadlineTick = $startedTick + ([long]$AllowanceSeconds * $clockFreq)

$outerPowerBeforeRaw = Get-HostPowerSnapshot
$outerPowerBefore = ConvertTo-ObservedPowerSnapshot -Snapshot $outerPowerBeforeRaw

$repoRoot = [System.IO.Path]::GetFullPath((Split-Path -LiteralPath (Split-Path -LiteralPath $PSScriptRoot)))
$prismLock = Get-Content -LiteralPath (Join-Path -Path $repoRoot -ChildPath 'config/prism-inference.lock.json') -Raw -Encoding UTF8 | ConvertFrom-Json -Depth 32
$bonsaiLock = Get-Content -LiteralPath (Join-Path -Path $repoRoot -ChildPath 'config/bonsai-2-5-27b.lock.json') -Raw -Encoding UTF8 | ConvertFrom-Json -Depth 32
$zwz2MmprojLock = Get-Content -LiteralPath (Join-Path -Path $repoRoot -ChildPath 'config/zwz2-mmproj.lock.json') -Raw -Encoding UTF8 | ConvertFrom-Json -Depth 32
$daisyRoseLock = Get-Content -LiteralPath (Join-Path -Path $repoRoot -ChildPath 'config/daisyrose-lora.lock.json') -Raw -Encoding UTF8 | ConvertFrom-Json -Depth 32

$lockedServerEntry = @($prismLock.files | Where-Object { $_.name -ceq 'prism-inference-server.exe' }) | Select-Object -First 1
if ($null -eq $lockedServerEntry) {
    throw 'config/prism-inference.lock.json is missing prism-inference-server.exe.'
}
$lockedServerSha256 = [string]$lockedServerEntry.sha256

$runId = [Guid]::NewGuid().ToString('N')
$stageRoot = Join-Path -Path ([System.IO.Path]::GetTempPath()) -ChildPath ("Zwz2ProjectorStage-$runId")
if (Test-HasGitAncestor -Path $stageRoot) {
    throw "Temporary staging root '$stageRoot' unexpectedly resides under a .git ancestor."
}

$effectiveDataDir = Resolve-EffectiveDataDirectory -ExplicitDataDirectory $DataDirectory -AllowTemplate:$PrintRequestOnly
$lockedServerPath = Join-Path -Path $effectiveDataDir -ChildPath ("inference\$($prismLock.commit)\$($prismLock.target)\prism-inference-server.exe")
$pq2ModelPath = Join-Path -Path $effectiveDataDir -ChildPath ("models\$($bonsaiLock.revision)\$($bonsaiLock.variants.pq2.filename)")
$bonsaiMmprojPath = Join-Path -Path $effectiveDataDir -ChildPath 'mmproj\6ed5e12bf84b7a63069882c91dd9e9218647d17b\Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf'
$zwz2MmprojPath = Join-Path -Path $effectiveDataDir -ChildPath ("mmproj\$($zwz2MmprojLock.revision)\$($zwz2MmprojLock.filename)")
$daisyRoseAdapterPath = Join-Path -Path $effectiveDataDir -ChildPath ("adapters\$($daisyRoseLock.sha256)\daisyrose-npu-r16-drw1.gguf")

$effectiveOutputDir = if (-not [string]::IsNullOrWhiteSpace($OutputDirectory)) {
    [System.IO.Path]::GetFullPath($OutputDirectory)
} elseif ($PrintRequestOnly) {
    Join-Path -Path ([System.IO.Path]::GetTempPath()) -ChildPath 'Zwz2ProjectorScreen-DryRun'
} else {
    Join-Path -Path ([System.IO.Path]::GetTempPath()) -ChildPath ("Zwz2ProjectorOutput-$runId")
}

$defaultReceiptName = switch ($Mode) {
    'DiscoveryBonsai' { 'zwz2-discovery-bonsai.json' }
    'DiscoveryZwz2' { 'zwz2-discovery-zwz2.json' }
    'DiscoveryPair' { 'zwz2-discovery-pair-summary.json' }
    'HeldoutPair' { 'zwz2-heldout-pair-capture.json' }
    'Readiness' { 'zwz2-readiness.json' }
}
$effectiveReceiptPath = if (-not [string]::IsNullOrWhiteSpace($OutputReceiptPath)) {
    [System.IO.Path]::GetFullPath($OutputReceiptPath)
} else {
    Join-Path -Path $effectiveOutputDir -ChildPath $defaultReceiptName
}

$defaultAlphaSource = if (-not [string]::IsNullOrWhiteSpace($U5AlphaPath)) {
    [System.IO.Path]::GetFullPath($U5AlphaPath)
} else {
    Join-Path -Path $repoRoot -ChildPath 'docs/evidence/zwz2-u5-alpha.json'
}
$defaultBravoSource = if (-not [string]::IsNullOrWhiteSpace($U5BravoPath)) {
    [System.IO.Path]::GetFullPath($U5BravoPath)
} else {
    Join-Path -Path $repoRoot -ChildPath 'docs/evidence/zwz2-u5-bravo.json'
}

if ($PrintRequestOnly) {
    $stagedToolPreview = Join-Path -Path $stageRoot -ChildPath 'bonsai-tools.exe'
    $stagedBonsaiServerPreview = if (-not [string]::IsNullOrWhiteSpace($BonsaiServerPath)) {
        Join-Path -Path $stageRoot -ChildPath 'bonsai-server\prism-inference-server.exe'
    } else {
        $lockedServerPath
    }
    $zwz2UsesCustomServer = -not [string]::IsNullOrWhiteSpace($Zwz2ServerPath)
    $zwz2IsTrialPreview = [bool]$SourceBuildTrial -or $zwz2UsesCustomServer
    $stagedZwz2ServerPreview = if ($zwz2UsesCustomServer) {
        Join-Path -Path $stageRoot -ChildPath 'zwz2-server\prism-inference-server.exe'
    } else {
        $lockedServerPath
    }
    $zwz2ServerShaPreview = if ($zwz2IsTrialPreview) { 'b' * 64 } else { $lockedServerSha256 }

    $alphaShaPreview = if (Test-Path -LiteralPath $defaultAlphaSource -PathType Leaf) {
        (Get-FileHash -LiteralPath $defaultAlphaSource -Algorithm SHA256).Hash.ToLowerInvariant()
    } else {
        'a' * 64
    }
    $bravoShaPreview = if (Test-Path -LiteralPath $defaultBravoSource -PathType Leaf) {
        (Get-FileHash -LiteralPath $defaultBravoSource -Algorithm SHA256).Hash.ToLowerInvariant()
    } else {
        'b' * 64
    }
    $stagedAlphaPreview = Join-Path -Path $stageRoot -ChildPath 'zwz2-u5-alpha.json'
    $stagedBravoPreview = Join-Path -Path $stageRoot -ChildPath 'zwz2-u5-bravo.json'

    $perArmEstimate = if ($Mode -ceq 'DiscoveryPair') {
        [Math]::Max(1, [int][Math]::Ceiling($EstimatedTotalSeconds / 2.0))
    } else {
        $EstimatedTotalSeconds
    }

    $discoverBonsaiReq = [ordered]@{
        schemaVersion         = 1
        operation             = 'discover'
        serverPath            = $stagedBonsaiServerPreview
        serverSha256          = $lockedServerSha256
        modelPath             = $pq2ModelPath
        mmprojPath            = $bonsaiMmprojPath
        estimatedTotalSeconds = $perArmEstimate
        timeBudgetSeconds     = $AllowanceSeconds
        budgetReason          = $BudgetReason
        ownerStartedTick      = $startedTick
        ownerStartedUtc       = $startedUtc
        ownerClockFrequency   = $clockFreq
        workDeadlineTick      = $workDeadlineTick
        profile               = $Profile
        projectorVariant      = 'bonsai'
        sourceBuildTrial      = $false
    }

    $discoverZwz2Req = [ordered]@{
        schemaVersion         = 1
        operation             = 'discover'
        serverPath            = $stagedZwz2ServerPreview
        serverSha256          = $zwz2ServerShaPreview
        modelPath             = $pq2ModelPath
        mmprojPath            = $zwz2MmprojPath
        estimatedTotalSeconds = $perArmEstimate
        timeBudgetSeconds     = $AllowanceSeconds
        budgetReason          = $BudgetReason
        ownerStartedTick      = $startedTick
        ownerStartedUtc       = $startedUtc
        ownerClockFrequency   = $clockFreq
        workDeadlineTick      = $workDeadlineTick
        profile               = $Profile
        projectorVariant      = 'zwz2'
        sourceBuildTrial      = $zwz2IsTrialPreview
    }

    $helperShaPreview = 'c' * 64
    $bonsaiReceiptPreviewPath = if (-not [string]::IsNullOrWhiteSpace($BonsaiDiscoveryReceiptPath)) {
        [System.IO.Path]::GetFullPath($BonsaiDiscoveryReceiptPath)
    } else {
        Join-Path -Path $effectiveOutputDir -ChildPath 'discovery-bonsai.json'
    }
    $zwz2ReceiptPreviewPath = if (-not [string]::IsNullOrWhiteSpace($Zwz2DiscoveryReceiptPath)) {
        [System.IO.Path]::GetFullPath($Zwz2DiscoveryReceiptPath)
    } else {
        Join-Path -Path $effectiveOutputDir -ChildPath 'discovery-zwz2.json'
    }

    $zwz2PinPreview = [ordered]@{
        receiptPath   = $zwz2ReceiptPreviewPath
        receiptSha256 = 'e' * 64
        helperSha256  = $helperShaPreview
    }
    if ($zwz2IsTrialPreview) {
        $zwz2PinPreview['sourceBuildServerSha256'] = $zwz2ServerShaPreview
    }

    $compareDiscoveryReq = [ordered]@{
        schemaVersion = 1
        operation     = 'compare-projector'
        mode          = 'discovery-screen'
        bonsai        = [ordered]@{
            receiptPath   = $bonsaiReceiptPreviewPath
            receiptSha256 = 'd' * 64
            helperSha256  = $helperShaPreview
        }
        zwz2          = $zwz2PinPreview
    }

    $heldoutReq = [ordered]@{
        schemaVersion         = 1
        operation             = 'capture-projector'
        adapterMode           = $AdapterMode
        profile               = $Profile
        modelPath             = $pq2ModelPath
        bonsaiMmprojPath      = $bonsaiMmprojPath
        zwz2MmprojPath        = $zwz2MmprojPath
        bonsaiServerPath      = $stagedBonsaiServerPreview
        zwz2ServerPath        = $stagedZwz2ServerPreview
        estimatedTotalSeconds = $EstimatedTotalSeconds
        timeBudgetSeconds     = $AllowanceSeconds
        budgetReason          = $BudgetReason
        ownerStartedTick      = $startedTick
        ownerStartedUtc       = $startedUtc
        ownerClockFrequency   = $clockFreq
        workDeadlineTick      = $workDeadlineTick
        responsesOutputPath   = (Join-Path -Path $effectiveOutputDir -ChildPath 'heldout-pair-responses.json')
        evidenceOutputPath    = (Join-Path -Path $effectiveOutputDir -ChildPath 'heldout-pair-evidence.json')
        outputPath            = $effectiveReceiptPath
    }
    if ($AdapterMode -ceq 'daisyrose') {
        $heldoutReq['adapterPath'] = $daisyRoseAdapterPath
    }
    if ($zwz2IsTrialPreview) {
        $heldoutReq['sourceBuildTrial'] = $true
        $heldoutReq['zwz2ServerSha256'] = $zwz2ServerShaPreview
    }

    $readinessReq = [ordered]@{
        schemaVersion = 1
        operation     = 'readiness'
        track         = 'zwz2-projector'
        u5Alpha       = [ordered]@{ path = $stagedAlphaPreview; sha256 = $alphaShaPreview }
        u5Bravo       = [ordered]@{ path = $stagedBravoPreview; sha256 = $bravoShaPreview }
    }
    if ($Mode -ceq 'DiscoveryPair' -or -not [string]::IsNullOrWhiteSpace($BonsaiDiscoveryReceiptPath)) {
        $readinessReq['discoveryReceipt'] = [ordered]@{
            receiptPath   = $bonsaiReceiptPreviewPath
            receiptSha256 = 'd' * 64
            helperSha256  = $helperShaPreview
        }
    } elseif (-not [string]::IsNullOrWhiteSpace($Zwz2DiscoveryReceiptPath)) {
        $readinessReq['discoveryReceipt'] = $zwz2PinPreview
    }

    $preview = [ordered]@{
        schemaVersion    = 1
        printRequestOnly = $true
        mode             = $Mode
        profile          = $Profile
        adapterMode      = $AdapterMode
        stagingDirectory = $stageRoot
        stagedToolPath   = $stagedToolPreview
        outputDirectory  = $effectiveOutputDir
        outputReceiptPath = $effectiveReceiptPath
        allowanceSeconds = $AllowanceSeconds
        estimatedTotalSeconds = $EstimatedTotalSeconds
        budgetReason     = $BudgetReason
        ownerClock       = [ordered]@{
            startedTick   = $startedTick
            startedUtc    = $startedUtc
            frequency     = $clockFreq
            deadlineTick  = $workDeadlineTick
        }
    }
    switch ($Mode) {
        'DiscoveryBonsai' {
            $preview['discoverBonsai'] = [ordered]@{ command = 'zwz2-screen'; request = $discoverBonsaiReq }
        }
        'DiscoveryZwz2' {
            $preview['discoverZwz2'] = [ordered]@{ command = 'zwz2-screen'; request = $discoverZwz2Req }
        }
        'DiscoveryPair' {
            $preview['discoverBonsai'] = [ordered]@{ command = 'zwz2-screen'; request = $discoverBonsaiReq }
            $preview['discoverZwz2'] = [ordered]@{ command = 'zwz2-screen'; request = $discoverZwz2Req }
            $preview['compareProjector'] = [ordered]@{ command = 'zwz2-screen'; request = $compareDiscoveryReq }
            $preview['readiness'] = [ordered]@{ command = 'zwz2-screen'; request = $readinessReq }
        }
        'HeldoutPair' {
            $preview['captureProjector'] = [ordered]@{ command = 'zwz2-screen'; request = $heldoutReq }
        }
        'Readiness' {
            $preview['readiness'] = [ordered]@{ command = 'zwz2-screen'; request = $readinessReq }
        }
    }
    ($preview | ConvertTo-Json -Depth 32)
    return
}

$runnerRevision = $null
try {
    $revOut = & git -C $repoRoot rev-parse HEAD 2>$null
    if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace([string]$revOut)) {
        $runnerRevision = ([string]$revOut).Trim()
    }
} catch {
    $runnerRevision = $null
}

[void](New-Item -Path $stageRoot -ItemType Directory -Force)
if (-not (Test-Path -LiteralPath $effectiveOutputDir -PathType Container)) {
    [void](New-Item -Path $effectiveOutputDir -ItemType Directory -Force)
}
if (Test-HasGitAncestor -Path $effectiveOutputDir) {
    throw "OutputDirectory '$effectiveOutputDir' must be outside any .git checkout so validate_external_path admits retained receipts."
}
if (Test-HasGitAncestor -Path $effectiveReceiptPath) {
    throw "OutputReceiptPath '$effectiveReceiptPath' must be outside any .git checkout."
}

$stagingRemoved = $false
try {
    $sourceToolPath = Resolve-ToolSourcePath -ExplicitToolPath $ToolPath -Root $repoRoot
    $stagedTool = Copy-FileToExternalStage -SourcePath $sourceToolPath -StageRoot $stageRoot `
        -RelativeDestination 'bonsai-tools.exe' -Label 'bonsai-tools.exe'

    $stageU5 = {
        $a = Copy-FileToExternalStage -SourcePath $defaultAlphaSource -StageRoot $stageRoot `
            -RelativeDestination 'zwz2-u5-alpha.json' -Label 'U5 Alpha control'
        $b = Copy-FileToExternalStage -SourcePath $defaultBravoSource -StageRoot $stageRoot `
            -RelativeDestination 'zwz2-u5-bravo.json' -Label 'U5 Bravo control'
        return @{ alpha = $a; bravo = $b }
    }

    $resolveBonsaiServer = {
        if (-not [string]::IsNullOrWhiteSpace($BonsaiServerPath)) {
            return (Copy-FileToExternalStage -SourcePath $BonsaiServerPath -StageRoot $stageRoot `
                -RelativeDestination 'bonsai-server\prism-inference-server.exe' -Label 'Bonsai server')
        }
        if (Test-HasGitAncestor -Path $lockedServerPath) {
            return (Copy-FileToExternalStage -SourcePath $lockedServerPath -StageRoot $stageRoot `
                -RelativeDestination 'bonsai-server\prism-inference-server.exe' -Label 'Locked Bonsai server')
        }
        return (Get-FileIdentity -Path $lockedServerPath -Label 'Locked Bonsai server')
    }

    $resolveZwz2Server = {
        if (-not [string]::IsNullOrWhiteSpace($Zwz2ServerPath)) {
            $stagedSrv = Copy-FileToExternalStage -SourcePath $Zwz2ServerPath -StageRoot $stageRoot `
                -RelativeDestination 'zwz2-server\prism-inference-server.exe' -Label 'ZwZ2 server'
            $isTrial = [bool]$SourceBuildTrial -or ($stagedSrv.sha256 -cne $lockedServerSha256)
            return [pscustomobject]@{ identity = $stagedSrv; sourceBuildTrial = $isTrial }
        }
        if ($SourceBuildTrial) {
            throw '-SourceBuildTrial requires -Zwz2ServerPath pointing to the source-built >= 0.1.55 prism-inference-server.exe.'
        }
        $srv = if (Test-HasGitAncestor -Path $lockedServerPath) {
            Copy-FileToExternalStage -SourcePath $lockedServerPath -StageRoot $stageRoot `
                -RelativeDestination 'zwz2-server\prism-inference-server.exe' -Label 'Locked ZwZ2 server'
        } else {
            Get-FileIdentity -Path $lockedServerPath -Label 'Locked ZwZ2 server'
        }
        return [pscustomobject]@{ identity = $srv; sourceBuildTrial = $false }
    }

    $resultSummary = $null

    switch ($Mode) {
        'DiscoveryBonsai' {
            $srv = & $resolveBonsaiServer
            $armPowerBefore = ConvertTo-ObservedPowerSnapshot -Snapshot (Get-HostPowerSnapshot)
            $req = [ordered]@{
                schemaVersion         = 1
                operation             = 'discover'
                serverPath            = $srv.path
                serverSha256          = $lockedServerSha256
                modelPath             = $pq2ModelPath
                mmprojPath            = $bonsaiMmprojPath
                estimatedTotalSeconds = $EstimatedTotalSeconds
                timeBudgetSeconds     = $AllowanceSeconds
                budgetReason          = $BudgetReason
                ownerStartedTick      = $startedTick
                ownerStartedUtc       = $startedUtc
                ownerClockFrequency   = $clockFreq
                workDeadlineTick      = $workDeadlineTick
                profile               = $Profile
                projectorVariant      = 'bonsai'
                sourceBuildTrial      = $false
            }
            $run = Invoke-StagedZwz2Screen -ExePath $stagedTool.path -StageRoot $stageRoot -RequestName 'discover-bonsai' -Request $req
            $armPowerAfter = ConvertTo-ObservedPowerSnapshot -Snapshot (Get-HostPowerSnapshot)
            $elapsedMs = (([double]([Diagnostics.Stopwatch]::GetTimestamp() - $startedTick)) / $clockFreq) * 1000.0
            $opErr = if ($run.exitCode -ne 0) { $run.stderrText } elseif ($null -ne $run.response -and $run.response.PSObject.Properties['error']) { [string]$run.response.error } else { '' }
            $wrapped = Build-OwnerDiscoveryEnvelope -Workload "ZwZ2 discovery ($Profile, bonsai)" -RunnerRevision $runnerRevision `
                -HelperSha256 $stagedTool.sha256 -EstimatedSeconds $EstimatedTotalSeconds -Allowance $AllowanceSeconds `
                -Reason $BudgetReason -StartUtc $startedUtc -PowerBefore $armPowerBefore -PowerAfter $armPowerAfter `
                -ExitCode $run.exitCode -OperatorError $opErr -ElapsedMsBeforeSeal $elapsedMs -DiscoveryReceipt $run.response
            $receiptFile = Write-Utf8NoBomJson -Path $effectiveReceiptPath -Data $wrapped
            $resultSummary = [ordered]@{
                schemaVersion     = 1
                mode              = $Mode
                profile           = $Profile
                stagedHelperSha256 = $stagedTool.sha256
                receiptPath       = $receiptFile.path
                receiptSha256     = $receiptFile.sha256
                exitCode          = $run.exitCode
                status            = if ($null -ne $run.response) { [string]$run.response.status } else { 'failed' }
                repeatableGap     = if ($null -ne $run.response) { $run.response.repeatableGap } else { $null }
                error             = $wrapped.operatorError
            }
        }
        'DiscoveryZwz2' {
            $zwz2Srv = & $resolveZwz2Server
            $armPowerBefore = ConvertTo-ObservedPowerSnapshot -Snapshot (Get-HostPowerSnapshot)
            $req = [ordered]@{
                schemaVersion         = 1
                operation             = 'discover'
                serverPath            = $zwz2Srv.identity.path
                serverSha256          = $zwz2Srv.identity.sha256
                modelPath             = $pq2ModelPath
                mmprojPath            = $zwz2MmprojPath
                estimatedTotalSeconds = $EstimatedTotalSeconds
                timeBudgetSeconds     = $AllowanceSeconds
                budgetReason          = $BudgetReason
                ownerStartedTick      = $startedTick
                ownerStartedUtc       = $startedUtc
                ownerClockFrequency   = $clockFreq
                workDeadlineTick      = $workDeadlineTick
                profile               = $Profile
                projectorVariant      = 'zwz2'
                sourceBuildTrial      = [bool]$zwz2Srv.sourceBuildTrial
            }
            $run = Invoke-StagedZwz2Screen -ExePath $stagedTool.path -StageRoot $stageRoot -RequestName 'discover-zwz2' -Request $req
            $armPowerAfter = ConvertTo-ObservedPowerSnapshot -Snapshot (Get-HostPowerSnapshot)
            $elapsedMs = (([double]([Diagnostics.Stopwatch]::GetTimestamp() - $startedTick)) / $clockFreq) * 1000.0
            $opErr = if ($run.exitCode -ne 0) { $run.stderrText } elseif ($null -ne $run.response -and $run.response.PSObject.Properties['error']) { [string]$run.response.error } else { '' }
            $wrapped = Build-OwnerDiscoveryEnvelope -Workload "ZwZ2 discovery ($Profile, zwz2)" -RunnerRevision $runnerRevision `
                -HelperSha256 $stagedTool.sha256 -EstimatedSeconds $EstimatedTotalSeconds -Allowance $AllowanceSeconds `
                -Reason $BudgetReason -StartUtc $startedUtc -PowerBefore $armPowerBefore -PowerAfter $armPowerAfter `
                -ExitCode $run.exitCode -OperatorError $opErr -ElapsedMsBeforeSeal $elapsedMs -DiscoveryReceipt $run.response
            $receiptFile = Write-Utf8NoBomJson -Path $effectiveReceiptPath -Data $wrapped
            $resultSummary = [ordered]@{
                schemaVersion      = 1
                mode               = $Mode
                profile            = $Profile
                sourceBuildTrial   = [bool]$zwz2Srv.sourceBuildTrial
                stagedHelperSha256 = $stagedTool.sha256
                receiptPath        = $receiptFile.path
                receiptSha256      = $receiptFile.sha256
                exitCode           = $run.exitCode
                status             = if ($null -ne $run.response) { [string]$run.response.status } else { 'failed' }
                repeatableGap      = if ($null -ne $run.response) { $run.response.repeatableGap } else { $null }
                error              = $wrapped.operatorError
            }
        }
        'DiscoveryPair' {
            $bonsaiSrv = & $resolveBonsaiServer
            $zwz2Srv = & $resolveZwz2Server
            $perArmEstimate = [Math]::Max(1, [int][Math]::Ceiling($EstimatedTotalSeconds / 2.0))

            # Arm 1: Bonsai projector
            $arm1PowerBefore = ConvertTo-ObservedPowerSnapshot -Snapshot (Get-HostPowerSnapshot)
            $req1 = [ordered]@{
                schemaVersion         = 1
                operation             = 'discover'
                serverPath            = $bonsaiSrv.path
                serverSha256          = $lockedServerSha256
                modelPath             = $pq2ModelPath
                mmprojPath            = $bonsaiMmprojPath
                estimatedTotalSeconds = $perArmEstimate
                timeBudgetSeconds     = $AllowanceSeconds
                budgetReason          = $BudgetReason
                ownerStartedTick      = $startedTick
                ownerStartedUtc       = $startedUtc
                ownerClockFrequency   = $clockFreq
                workDeadlineTick      = $workDeadlineTick
                profile               = $Profile
                projectorVariant      = 'bonsai'
                sourceBuildTrial      = $false
            }
            $run1 = Invoke-StagedZwz2Screen -ExePath $stagedTool.path -StageRoot $stageRoot -RequestName 'discover-arm1-bonsai' -Request $req1
            $arm1PowerAfter = ConvertTo-ObservedPowerSnapshot -Snapshot (Get-HostPowerSnapshot)
            $arm1ElapsedMs = (([double]([Diagnostics.Stopwatch]::GetTimestamp() - $startedTick)) / $clockFreq) * 1000.0
            $arm1Err = if ($run1.exitCode -ne 0) { $run1.stderrText } elseif ($null -ne $run1.response -and $run1.response.PSObject.Properties['error']) { [string]$run1.response.error } else { '' }
            $arm1Wrapped = Build-OwnerDiscoveryEnvelope -Workload "ZwZ2 discovery pair arm 1 ($Profile, bonsai)" -RunnerRevision $runnerRevision `
                -HelperSha256 $stagedTool.sha256 -EstimatedSeconds $perArmEstimate -Allowance $AllowanceSeconds `
                -Reason $BudgetReason -StartUtc $startedUtc -PowerBefore $arm1PowerBefore -PowerAfter $arm1PowerAfter `
                -ExitCode $run1.exitCode -OperatorError $arm1Err -ElapsedMsBeforeSeal $arm1ElapsedMs -DiscoveryReceipt $run1.response
            $arm1File = Write-Utf8NoBomJson -Path (Join-Path -Path $effectiveOutputDir -ChildPath 'discovery-bonsai.json') -Data $arm1Wrapped
            $arm1Ok = ($run1.exitCode -eq 0) -and ($null -ne $run1.response) -and ([string]$run1.response.status -cne 'unresolved')

            $arm2Summary = $null
            $compareResult = $null
            $readinessResult = $null
            $stoppedReason = $null

            if (-not $arm1Ok) {
                $detail = if (-not [string]::IsNullOrWhiteSpace($arm1Err)) { $arm1Err } else { "exit $($run1.exitCode)" }
                $stoppedReason = "Arm 1 (bonsai) did not complete cleanly: $detail"
            } else {
                $nowTick = [Diagnostics.Stopwatch]::GetTimestamp()
                $remainingSec = ([double]($workDeadlineTick - $nowTick)) / $clockFreq
                if ($remainingSec -lt $perArmEstimate) {
                    $stoppedReason = "Stopped before Arm 2 (zwz2): remaining allowance $([Math]::Round($remainingSec, 2))s < per-arm estimate ${perArmEstimate}s."
                } else {
                    # Arm 2: ZwZ2 projector
                    $arm2PowerBefore = ConvertTo-ObservedPowerSnapshot -Snapshot (Get-HostPowerSnapshot)
                    $req2 = [ordered]@{
                        schemaVersion         = 1
                        operation             = 'discover'
                        serverPath            = $zwz2Srv.identity.path
                        serverSha256          = $zwz2Srv.identity.sha256
                        modelPath             = $pq2ModelPath
                        mmprojPath            = $zwz2MmprojPath
                        estimatedTotalSeconds = $perArmEstimate
                        timeBudgetSeconds     = $AllowanceSeconds
                        budgetReason          = $BudgetReason
                        ownerStartedTick      = $startedTick
                        ownerStartedUtc       = $startedUtc
                        ownerClockFrequency   = $clockFreq
                        workDeadlineTick      = $workDeadlineTick
                        profile               = $Profile
                        projectorVariant      = 'zwz2'
                        sourceBuildTrial      = [bool]$zwz2Srv.sourceBuildTrial
                    }
                    $run2 = Invoke-StagedZwz2Screen -ExePath $stagedTool.path -StageRoot $stageRoot -RequestName 'discover-arm2-zwz2' -Request $req2
                    $arm2PowerAfter = ConvertTo-ObservedPowerSnapshot -Snapshot (Get-HostPowerSnapshot)
                    $arm2ElapsedMs = (([double]([Diagnostics.Stopwatch]::GetTimestamp() - $startedTick)) / $clockFreq) * 1000.0
                    $arm2Err = if ($run2.exitCode -ne 0) { $run2.stderrText } elseif ($null -ne $run2.response -and $run2.response.PSObject.Properties['error']) { [string]$run2.response.error } else { '' }
                    $arm2Wrapped = Build-OwnerDiscoveryEnvelope -Workload "ZwZ2 discovery pair arm 2 ($Profile, zwz2)" -RunnerRevision $runnerRevision `
                        -HelperSha256 $stagedTool.sha256 -EstimatedSeconds $perArmEstimate -Allowance $AllowanceSeconds `
                        -Reason $BudgetReason -StartUtc $startedUtc -PowerBefore $arm2PowerBefore -PowerAfter $arm2PowerAfter `
                        -ExitCode $run2.exitCode -OperatorError $arm2Err -ElapsedMsBeforeSeal $arm2ElapsedMs -DiscoveryReceipt $run2.response
                    $arm2File = Write-Utf8NoBomJson -Path (Join-Path -Path $effectiveOutputDir -ChildPath 'discovery-zwz2.json') -Data $arm2Wrapped
                    $arm2Ok = ($run2.exitCode -eq 0) -and ($null -ne $run2.response) -and ([string]$run2.response.status -cne 'unresolved')

                    $arm2Summary = [ordered]@{
                        receiptPath      = $arm2File.path
                        receiptSha256    = $arm2File.sha256
                        sourceBuildTrial = [bool]$zwz2Srv.sourceBuildTrial
                        serverSha256     = $zwz2Srv.identity.sha256
                        powerBefore      = $arm2PowerBefore
                        powerAfter       = $arm2PowerAfter
                        exitCode         = $run2.exitCode
                        status           = if ($null -ne $run2.response) { [string]$run2.response.status } else { 'failed' }
                        repeatableGap    = if ($null -ne $run2.response) { $run2.response.repeatableGap } else { $null }
                        error            = $arm2Wrapped.operatorError
                    }

                    if (-not $arm2Ok) {
                        $detail2 = if (-not [string]::IsNullOrWhiteSpace($arm2Err)) { $arm2Err } else { "exit $($run2.exitCode)" }
                        $stoppedReason = "Arm 2 (zwz2) did not complete cleanly: $detail2"
                    } else {
                        $zwz2ComparePin = [ordered]@{
                            receiptPath   = $arm2File.path
                            receiptSha256 = $arm2File.sha256
                            helperSha256  = $stagedTool.sha256
                        }
                        if ($zwz2Srv.sourceBuildTrial) {
                            $zwz2ComparePin['sourceBuildServerSha256'] = $zwz2Srv.identity.sha256
                        }
                        $bonsaiPin = [ordered]@{
                            receiptPath   = $arm1File.path
                            receiptSha256 = $arm1File.sha256
                            helperSha256  = $stagedTool.sha256
                        }
                        $compareReq = [ordered]@{
                            schemaVersion = 1
                            operation     = 'compare-projector'
                            mode          = 'discovery-screen'
                            bonsai        = $bonsaiPin
                            zwz2          = $zwz2ComparePin
                        }
                        $cmpRun = Invoke-StagedZwz2Screen -ExePath $stagedTool.path -StageRoot $stageRoot -RequestName 'compare-projector-discovery' -Request $compareReq
                        $compareResult = if ($cmpRun.exitCode -eq 0) { $cmpRun.response } else { [ordered]@{ error = $cmpRun.stderrText; exitCode = $cmpRun.exitCode } }

                        $u5 = & $stageU5
                        $readinessReq = [ordered]@{
                            schemaVersion    = 1
                            operation        = 'readiness'
                            track            = 'zwz2-projector'
                            u5Alpha          = [ordered]@{ path = $u5.alpha.path; sha256 = $u5.alpha.sha256 }
                            u5Bravo          = [ordered]@{ path = $u5.bravo.path; sha256 = $u5.bravo.sha256 }
                            discoveryReceipt = $bonsaiPin
                        }
                        $rdRun = Invoke-StagedZwz2Screen -ExePath $stagedTool.path -StageRoot $stageRoot -RequestName 'readiness' -Request $readinessReq
                        $readinessResult = if ($rdRun.exitCode -eq 0) { $rdRun.response } else { [ordered]@{ error = $rdRun.stderrText; exitCode = $rdRun.exitCode } }
                    }
                }
            }

            $outerPowerAfter = ConvertTo-ObservedPowerSnapshot -Snapshot (Get-HostPowerSnapshot)
            $totalElapsedMs = (([double]([Diagnostics.Stopwatch]::GetTimestamp() - $startedTick)) / $clockFreq) * 1000.0
            $resultSummary = [ordered]@{
                schemaVersion         = 1
                mode                  = $Mode
                profile               = $Profile
                allowanceSeconds      = $AllowanceSeconds
                estimatedTotalSeconds = $EstimatedTotalSeconds
                budgetReason          = $BudgetReason
                stagedHelperSha256    = $stagedTool.sha256
                outerPowerBefore      = $outerPowerBefore
                outerPowerAfter       = $outerPowerAfter
                elapsedMilliseconds   = [Math]::Round($totalElapsedMs, 3)
                stoppedReason         = $stoppedReason
                arm1Bonsai            = [ordered]@{
                    receiptPath   = $arm1File.path
                    receiptSha256 = $arm1File.sha256
                    serverSha256  = $lockedServerSha256
                    powerBefore   = $arm1PowerBefore
                    powerAfter    = $arm1PowerAfter
                    exitCode      = $run1.exitCode
                    status        = if ($null -ne $run1.response) { [string]$run1.response.status } else { 'failed' }
                    repeatableGap = if ($null -ne $run1.response) { $run1.response.repeatableGap } else { $null }
                    error         = $arm1Wrapped.operatorError
                }
                arm2Zwz2              = $arm2Summary
                compareProjector      = $compareResult
                readiness             = $readinessResult
            }
            $written = Write-Utf8NoBomJson -Path $effectiveReceiptPath -Data $resultSummary
            $resultSummary['summaryReceiptPath'] = $written.path
            $resultSummary['summaryReceiptSha256'] = $written.sha256
        }
        'HeldoutPair' {
            $pairSrv = if (-not [string]::IsNullOrWhiteSpace($Zwz2ServerPath) -or $SourceBuildTrial) {
                $zwz2Srv = & $resolveZwz2Server
                [pscustomobject]@{ path = $zwz2Srv.identity.path; sha256 = $zwz2Srv.identity.sha256; sourceBuildTrial = $zwz2Srv.sourceBuildTrial }
            } else {
                $bonsaiSrv = & $resolveBonsaiServer
                [pscustomobject]@{ path = $bonsaiSrv.path; sha256 = $lockedServerSha256; sourceBuildTrial = $false }
            }
            $responsesOut = Join-Path -Path $effectiveOutputDir -ChildPath 'heldout-pair-responses.json'
            $evidenceOut = Join-Path -Path $effectiveOutputDir -ChildPath 'heldout-pair-evidence.json'
            $req = [ordered]@{
                schemaVersion         = 1
                operation             = 'capture-projector'
                adapterMode           = $AdapterMode
                profile               = $Profile
                modelPath             = $pq2ModelPath
                bonsaiMmprojPath      = $bonsaiMmprojPath
                zwz2MmprojPath        = $zwz2MmprojPath
                serverPath            = $pairSrv.path
                estimatedTotalSeconds = $EstimatedTotalSeconds
                timeBudgetSeconds     = $AllowanceSeconds
                budgetReason          = $BudgetReason
                ownerStartedTick      = $startedTick
                ownerStartedUtc       = $startedUtc
                ownerClockFrequency   = $clockFreq
                workDeadlineTick      = $workDeadlineTick
                responsesOutputPath   = $responsesOut
                evidenceOutputPath    = $evidenceOut
                outputPath            = $effectiveReceiptPath
            }
            if ($AdapterMode -ceq 'daisyrose') {
                $req['daisyRoseAdapterPath'] = $daisyRoseAdapterPath
            }
            if ($pairSrv.sourceBuildTrial) {
                $req['sourceBuildTrial'] = $true
                $req['serverSha256'] = $pairSrv.sha256
            } else {
                $req['serverSha256'] = $lockedServerSha256
            }
            $run = Invoke-StagedZwz2Screen -ExePath $stagedTool.path -StageRoot $stageRoot -RequestName 'capture-projector' -Request $req
            $outerPowerAfter = ConvertTo-ObservedPowerSnapshot -Snapshot (Get-HostPowerSnapshot)
            if ($run.exitCode -ne 0) {
                throw "capture-projector failed (exit $($run.exitCode)): $($run.stderrText)"
            }
            $resultSummary = [ordered]@{
                schemaVersion       = 1
                mode                = $Mode
                profile             = $Profile
                adapterMode         = $AdapterMode
                stagedHelperSha256  = $stagedTool.sha256
                outerPowerBefore    = $outerPowerBefore
                outerPowerAfter     = $outerPowerAfter
                outputPath          = $effectiveReceiptPath
                responsesOutputPath = $responsesOut
                evidenceOutputPath  = $evidenceOut
                captureReceipt      = $run.response
            }
        }
        'Readiness' {
            $u5 = & $stageU5
            $req = [ordered]@{
                schemaVersion = 1
                operation     = 'readiness'
                track         = 'zwz2-projector'
                u5Alpha       = [ordered]@{ path = $u5.alpha.path; sha256 = $u5.alpha.sha256 }
                u5Bravo       = [ordered]@{ path = $u5.bravo.path; sha256 = $u5.bravo.sha256 }
            }
            if (-not [string]::IsNullOrWhiteSpace($BonsaiDiscoveryReceiptPath)) {
                $resolvedDisc = Get-DiscoveryPinFromReceiptFile -ReceiptPath $BonsaiDiscoveryReceiptPath `
                    -StageRoot $stageRoot -StageName 'discovery-bonsai-receipt.json'
                $req['discoveryReceipt'] = $resolvedDisc.pin
            } elseif (-not [string]::IsNullOrWhiteSpace($Zwz2DiscoveryReceiptPath)) {
                $resolvedDisc = Get-DiscoveryPinFromReceiptFile -ReceiptPath $Zwz2DiscoveryReceiptPath `
                    -StageRoot $stageRoot -StageName 'discovery-zwz2-receipt.json'
                $req['discoveryReceipt'] = $resolvedDisc.pin
            }
            $run = Invoke-StagedZwz2Screen -ExePath $stagedTool.path -StageRoot $stageRoot -RequestName 'readiness' -Request $req
            if ($run.exitCode -ne 0) {
                throw "zwz2-screen readiness failed (exit $($run.exitCode)): $($run.stderrText)"
            }
            $written = Write-Utf8NoBomJson -Path $effectiveReceiptPath -Data $run.response
            $resultSummary = [ordered]@{
                schemaVersion      = 1
                mode               = $Mode
                stagedHelperSha256 = $stagedTool.sha256
                receiptPath        = $written.path
                receiptSha256      = $written.sha256
                readiness          = $run.response
            }
        }
    }

    ($resultSummary | ConvertTo-Json -Depth 32)
} finally {
    if (Test-Path -LiteralPath $stageRoot) {
        Remove-Item -LiteralPath $stageRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}
