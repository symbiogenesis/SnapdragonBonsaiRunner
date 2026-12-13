#Requires -Version 7.6

<#
.SYNOPSIS
External-staging qualification adapter for ZwZ2 projector discovery, paired held-out capture, and readiness gates.
.DESCRIPTION
Stages prebuilt bonsai-tools.exe, any source-built server binaries, and U5 control receipts in a temporary
directory outside any .git checkout so validate_external_path never blocks, captures monotonic/UTC owner
clocks and GetSystemPowerStatus snapshots across outer and per-arm boundaries, and drives `bonsai-tools zwz2-screen`
for DiscoveryBonsai, DiscoveryZwz2, DiscoveryPair, CompareDiscovery, HeldoutPair, PrepareReview, ApplyAndCompare, or Readiness without invoking Cargo or Python.
.EXAMPLE
./scripts/weight-editing/Invoke-Zwz2ProjectorScreen.ps1 -Mode Readiness -PrintRequestOnly
#>
[CmdletBinding()]
[OutputType([string])]
param(
    [ValidateSet('DiscoveryBonsai', 'DiscoveryZwz2', 'DiscoveryPair', 'CompareDiscovery', 'HeldoutPair', 'PrepareReview', 'ApplyAndCompare', 'Readiness')]
    [string]$Mode = 'Readiness',

    [ValidateSet('zwz2-projector', 'zwz2-donor-lora')]
    [string]$Track = 'zwz2-projector',

    [ValidateSet('single-image-tiled', 'single-image')]
    [string]$Profile = 'single-image-tiled',

    [ValidateSet('none', 'daisyrose')]
    [string]$AdapterMode = 'none',

    [ValidateSet('none', 'daisyrose')]
    [string]$ExpectedAdapterMode = 'none',

    [ValidateRange(30, 900)]
    [int]$AllowanceSeconds = 300,

    [int]$EstimatedTotalSeconds = $AllowanceSeconds,

    [string]$BudgetReason = '',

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

    [string]$X1DiscoveryReceiptPath,

    [string]$X1Zwz2DiscoveryReceiptPath,

    [string]$CaptureReceiptPath,

    [string]$EvidencePath,

    [string]$ResponsesPath,

    [string]$BlindKeyPath,

    [string]$PacketPath,

    [string]$BlindSalt,

    [string]$PrimaryReviewPath,

    [string]$SecondaryReviewPath,

    [string[]]$ReviewerContextPaths = @(),

    [string]$ScoredEvidencePath,

    [string]$ApplyReceiptPath,

    [string]$HeldoutProjectorComparePath,

    [string]$HeldoutDaisyroseComparePath,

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

function ConvertFrom-ProjectorReceipt {
    param([Parameter(Mandatory)][string]$Json)
    # Replay requires all seven fractional digits of ownerClock.startedUtc.
    return ($Json | ConvertFrom-Json -DateKind String -Depth 64)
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

function Resolve-StagedInputFile {
    param(
        [Parameter(Mandatory)][string]$SourcePath,
        [Parameter(Mandatory)][string]$StageRoot,
        [Parameter(Mandatory)][string]$StageName,
        [string]$Label = 'Input file'
    )
    $full = [System.IO.Path]::GetFullPath($SourcePath)
    if (-not (Test-Path -LiteralPath $full -PathType Leaf)) {
        throw "$Label was not found: '$full'."
    }
    if (Test-HasGitAncestor -Path $full) {
        return (Copy-FileToExternalStage -SourcePath $full -StageRoot $StageRoot -RelativeDestination $StageName -Label $Label)
    }
    return (Get-FileIdentity -Path $full -Label $Label)
}

function Resolve-PreviewFileDigest {
    param([string]$Path, [string]$FallbackDigest)
    if (-not [string]::IsNullOrWhiteSpace($Path) -and (Test-Path -LiteralPath $Path -PathType Leaf)) {
        return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
    }
    return $FallbackDigest
}

function Resolve-PreviewStagedPath {
    param(
        [Parameter(Mandatory)][string]$Path,
        [Parameter(Mandatory)][string]$StageRoot,
        [Parameter(Mandatory)][string]$StageName
    )
    $full = [System.IO.Path]::GetFullPath($Path)
    if (Test-HasGitAncestor -Path $full) {
        return (Join-Path -Path $StageRoot -ChildPath $StageName)
    }
    return $full
}

function Resolve-HeldoutComparePayload {
    param(
        [Parameter(Mandatory)][string]$SourcePath,
        [Parameter(Mandatory)][string]$StageRoot,
        [Parameter(Mandatory)][string]$StagePrefix,
        [Parameter(Mandatory)][string]$Label
    )
    $full = [System.IO.Path]::GetFullPath($SourcePath)
    if (-not (Test-Path -LiteralPath $full -PathType Leaf)) {
        throw "$Label was not found: '$full'."
    }
    $doc = ConvertFrom-ProjectorReceipt -Json (Get-Content -LiteralPath $full -Raw -Encoding UTF8)
    if ($null -eq $doc) {
        throw "$Label '$full' did not parse as JSON."
    }
    $payload = if ($doc.PSObject.Properties['compareProjectorRequest'] -and $null -ne $doc.compareProjectorRequest) {
        $doc.compareProjectorRequest
    } elseif ($doc.PSObject.Properties['compareProjector'] -and $null -ne $doc.compareProjector -and $doc.compareProjector.PSObject.Properties['request']) {
        $doc.compareProjector.request
    } else {
        $doc
    }
    if (-not $payload.PSObject.Properties['operation'] -or [string]$payload.operation -cne 'compare-projector') {
        throw "$Label '$full' must contain a compare-projector request payload."
    }
    $clone = [ordered]@{}
    foreach ($prop in $payload.PSObject.Properties) {
        $clone[$prop.Name] = $prop.Value
    }
    foreach ($pathKey in @('captureReceiptPath', 'scoredEvidencePath', 'applyReceiptPath')) {
        if ($clone.Contains($pathKey) -and -not [string]::IsNullOrWhiteSpace([string]$clone[$pathKey])) {
            $staged = Resolve-StagedInputFile -SourcePath ([string]$clone[$pathKey]) -StageRoot $StageRoot `
                -StageName "$StagePrefix-$pathKey.json" -Label "$Label ($pathKey)"
            $clone[$pathKey] = $staged.path
        }
    }
    return $clone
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
                $parsed = ConvertFrom-ProjectorReceipt -Json $stdoutText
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
    $doc = ConvertFrom-ProjectorReceipt -Json (Get-Content -LiteralPath $staged.path -Raw -Encoding UTF8)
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
        [Parameter(Mandatory)][AllowEmptyString()][string]$Reason,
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

$liveCapture = $Mode -in 'DiscoveryBonsai', 'DiscoveryZwz2', 'DiscoveryPair', 'HeldoutPair'
if ($liveCapture -and -not $PrintRequestOnly -and -not $PSBoundParameters.ContainsKey('EstimatedTotalSeconds')) {
    throw '-EstimatedTotalSeconds is required for live capture. Include intake, all requests, cleanup and retention.'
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
# bonsai25_mmproj_artifact in src/cpu-policy/src/bonsai25.rs preserves this shared cache path (sharedWithSwiftMmproj: true).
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
    'CompareDiscovery' { 'zwz2-compare-discovery.json' }
    'HeldoutPair' { 'zwz2-heldout-pair-capture.json' }
    'PrepareReview' { 'zwz2-prepare-review.json' }
    'ApplyAndCompare' { 'zwz2-apply-and-compare.json' }
    'Readiness' { 'zwz2-readiness.json' }
}
$effectiveReceiptPath = if (-not [string]::IsNullOrWhiteSpace($OutputReceiptPath)) {
    [System.IO.Path]::GetFullPath($OutputReceiptPath)
} else {
    Join-Path -Path $effectiveOutputDir -ChildPath $defaultReceiptName
}

$effectiveExpectedAdapterMode = if ($PSBoundParameters.ContainsKey('ExpectedAdapterMode')) {
    $ExpectedAdapterMode
} elseif ($PSBoundParameters.ContainsKey('AdapterMode')) {
    $AdapterMode
} else {
    'none'
}
if ($Mode -ceq 'CompareDiscovery') {
    if ([string]::IsNullOrWhiteSpace($BonsaiDiscoveryReceiptPath)) {
        throw '-BonsaiDiscoveryReceiptPath is required for -Mode CompareDiscovery. Supply the baseline from the pinned Prism release.'
    }
    if ([string]::IsNullOrWhiteSpace($Zwz2DiscoveryReceiptPath)) {
        throw '-Zwz2DiscoveryReceiptPath is required for -Mode CompareDiscovery.'
    }
}
if (-not [string]::IsNullOrWhiteSpace($BlindSalt) -and $BlindSalt -cnotmatch '^[0-9a-f]{64}$') {
    throw '-BlindSalt must be a lowercase 64-hex SHA-256/salt string.'
}
if ($ReviewerContextPaths.Count -gt 0 -and $ReviewerContextPaths.Count -ne 2) {
    throw '-ReviewerContextPaths requires exactly two paths.'
}
$effectiveReviewerContextPaths = if ($ReviewerContextPaths.Count -eq 2) {
    @($ReviewerContextPaths | ForEach-Object { [System.IO.Path]::GetFullPath($_) })
} else {
    @(
        (Join-Path -Path $effectiveOutputDir -ChildPath 'reviewer-context-primary.json'),
        (Join-Path -Path $effectiveOutputDir -ChildPath 'reviewer-context-secondary.json')
    )
}
$effectiveBlindKeyPath = if (-not [string]::IsNullOrWhiteSpace($BlindKeyPath)) {
    [System.IO.Path]::GetFullPath($BlindKeyPath)
} else {
    Join-Path -Path $effectiveOutputDir -ChildPath 'heldout-pair-blind-key.json'
}
$effectivePacketPath = if (-not [string]::IsNullOrWhiteSpace($PacketPath)) {
    [System.IO.Path]::GetFullPath($PacketPath)
} else {
    Join-Path -Path $effectiveOutputDir -ChildPath 'heldout-pair-blind-packet.json'
}
$effectiveScoredEvidencePath = if (-not [string]::IsNullOrWhiteSpace($ScoredEvidencePath)) {
    [System.IO.Path]::GetFullPath($ScoredEvidencePath)
} else {
    Join-Path -Path $effectiveOutputDir -ChildPath 'heldout-pair-scored-evidence.json'
}
$effectiveApplyReceiptPath = if (-not [string]::IsNullOrWhiteSpace($ApplyReceiptPath)) {
    [System.IO.Path]::GetFullPath($ApplyReceiptPath)
} else {
    Join-Path -Path $effectiveOutputDir -ChildPath 'heldout-pair-apply-receipt.json'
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

# Preserve the closed PQ2 weight-donor decision. Replay the original bytes
# and helper identity through the native tokenizer verifier.
$donorTokenizer = [ordered]@{
    schemaVersion = 1
    operation     = 'replay-tokenizer'
    mode          = 'pq2'
    receiptPath   = (Join-Path $stageRoot 'zwz2-pq2-tokenizer.json')
    receiptSha256 = '1df8fef302d8d824825d35dcc8352080fe450fc35927acfd19b9204188a37b2c'
    helperSha256  = '96c06aa61317f0f11e280f86af4c9d10352c4a64ec552974d1784f50187ffda2'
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

    $bonsaiComparePreviewPath = if ($Mode -in 'CompareDiscovery', 'Readiness') {
        Resolve-PreviewStagedPath -Path $bonsaiReceiptPreviewPath -StageRoot $stageRoot -StageName 'discovery-bonsai-receipt.json'
    } else {
        $bonsaiReceiptPreviewPath
    }
    $zwz2ComparePreviewPath = if ($Mode -in 'CompareDiscovery', 'Readiness') {
        Resolve-PreviewStagedPath -Path $zwz2ReceiptPreviewPath -StageRoot $stageRoot -StageName 'discovery-zwz2-receipt.json'
    } else {
        $zwz2ReceiptPreviewPath
    }
    $bonsaiPinPreview = [ordered]@{
        receiptPath   = $bonsaiComparePreviewPath
        receiptSha256 = (Resolve-PreviewFileDigest -Path $bonsaiReceiptPreviewPath -FallbackDigest ('d' * 64))
        helperSha256  = $helperShaPreview
    }
    $zwz2PinPreview = [ordered]@{
        receiptPath   = $zwz2ComparePreviewPath
        receiptSha256 = (Resolve-PreviewFileDigest -Path $zwz2ReceiptPreviewPath -FallbackDigest ('e' * 64))
        helperSha256  = $helperShaPreview
    }
    if ($zwz2IsTrialPreview) {
        $zwz2PinPreview['sourceBuildServerSha256'] = $zwz2ServerShaPreview
    }

    $compareDiscoveryReq = [ordered]@{
        schemaVersion = 1
        operation     = 'compare-projector'
        mode          = 'discovery-screen'
        bonsai        = $bonsaiPinPreview
        zwz2          = $zwz2PinPreview
    }

    if ($Mode -ceq 'HeldoutPair' -and -not $zwz2IsTrialPreview -and -not [string]::IsNullOrWhiteSpace($BonsaiServerPath)) {
        throw '-BonsaiServerPath in HeldoutPair requires -SourceBuildTrial / -Zwz2ServerPath.'
    }
    $heldoutServerShaPreview = if ($zwz2IsTrialPreview) { $zwz2ServerShaPreview } else { $lockedServerSha256 }
    $heldoutReq = [ordered]@{
        schemaVersion         = 1
        operation             = 'capture-projector'
        adapterMode           = $AdapterMode
        profile               = $Profile
        modelPath             = $pq2ModelPath
        bonsaiMmprojPath      = $bonsaiMmprojPath
        zwz2MmprojPath        = $zwz2MmprojPath
        serverPath            = $stagedZwz2ServerPreview
        serverSha256          = $heldoutServerShaPreview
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
        $heldoutReq['daisyRoseAdapterPath'] = $daisyRoseAdapterPath
    }
    if ($zwz2IsTrialPreview) {
        $heldoutReq['sourceBuildTrial'] = $true
        if (-not [string]::IsNullOrWhiteSpace($BonsaiServerPath)) {
            $heldoutReq['bonsaiServerPath'] = $stagedBonsaiServerPreview
            $heldoutReq['bonsaiServerSha256'] = (Resolve-PreviewFileDigest -Path $BonsaiServerPath -FallbackDigest $lockedServerSha256)
        }
    }

    $capPreviewSource = if (-not [string]::IsNullOrWhiteSpace($CaptureReceiptPath)) {
        [System.IO.Path]::GetFullPath($CaptureReceiptPath)
    } else {
        Join-Path -Path $effectiveOutputDir -ChildPath 'zwz2-heldout-pair-capture.json'
    }
    $evPreviewSource = if (-not [string]::IsNullOrWhiteSpace($EvidencePath)) {
        [System.IO.Path]::GetFullPath($EvidencePath)
    } else {
        Join-Path -Path $effectiveOutputDir -ChildPath 'heldout-pair-evidence.json'
    }
    $respPreviewSource = if (-not [string]::IsNullOrWhiteSpace($ResponsesPath)) {
        [System.IO.Path]::GetFullPath($ResponsesPath)
    } else {
        Join-Path -Path $effectiveOutputDir -ChildPath 'heldout-pair-responses.json'
    }
    $primPreviewSource = if (-not [string]::IsNullOrWhiteSpace($PrimaryReviewPath)) {
        [System.IO.Path]::GetFullPath($PrimaryReviewPath)
    } else {
        Join-Path -Path $effectiveOutputDir -ChildPath 'review-primary.json'
    }
    $secPreviewSource = if (-not [string]::IsNullOrWhiteSpace($SecondaryReviewPath)) {
        [System.IO.Path]::GetFullPath($SecondaryReviewPath)
    } else {
        Join-Path -Path $effectiveOutputDir -ChildPath 'review-secondary.json'
    }

    $capPreviewStaged = Resolve-PreviewStagedPath -Path $capPreviewSource -StageRoot $stageRoot -StageName 'capture-receipt.json'
    $evPreviewStaged = Resolve-PreviewStagedPath -Path $evPreviewSource -StageRoot $stageRoot -StageName 'evidence.json'
    $respPreviewStaged = Resolve-PreviewStagedPath -Path $respPreviewSource -StageRoot $stageRoot -StageName 'responses.json'
    $blindKeyPreviewStaged = Resolve-PreviewStagedPath -Path $effectiveBlindKeyPath -StageRoot $stageRoot -StageName 'blind-key.json'
    $packetPreviewStaged = Resolve-PreviewStagedPath -Path $effectivePacketPath -StageRoot $stageRoot -StageName 'blind-packet.json'
    $primPreviewStaged = Resolve-PreviewStagedPath -Path $primPreviewSource -StageRoot $stageRoot -StageName 'review-primary.json'
    $secPreviewStaged = Resolve-PreviewStagedPath -Path $secPreviewSource -StageRoot $stageRoot -StageName 'review-secondary.json'
    $ctx0PreviewStaged = Resolve-PreviewStagedPath -Path $effectiveReviewerContextPaths[0] -StageRoot $stageRoot -StageName 'reviewer-context-primary.json'
    $ctx1PreviewStaged = Resolve-PreviewStagedPath -Path $effectiveReviewerContextPaths[1] -StageRoot $stageRoot -StageName 'reviewer-context-secondary.json'

    $capShaPreview = Resolve-PreviewFileDigest -Path $capPreviewSource -FallbackDigest ('1' * 64)
    $evShaPreview = Resolve-PreviewFileDigest -Path $evPreviewSource -FallbackDigest ('2' * 64)
    $blindKeyShaPreview = Resolve-PreviewFileDigest -Path $effectiveBlindKeyPath -FallbackDigest ('3' * 64)
    $packetShaPreview = Resolve-PreviewFileDigest -Path $effectivePacketPath -FallbackDigest ('4' * 64)
    $primShaPreview = Resolve-PreviewFileDigest -Path $primPreviewSource -FallbackDigest ('5' * 64)
    $secShaPreview = Resolve-PreviewFileDigest -Path $secPreviewSource -FallbackDigest ('6' * 64)
    $ctx0ShaPreview = Resolve-PreviewFileDigest -Path $effectiveReviewerContextPaths[0] -FallbackDigest ('7' * 64)
    $ctx1ShaPreview = Resolve-PreviewFileDigest -Path $effectiveReviewerContextPaths[1] -FallbackDigest ('8' * 64)
    $applyShaPreview = Resolve-PreviewFileDigest -Path $effectiveApplyReceiptPath -FallbackDigest ('9' * 64)

    $prepareReviewReq = [ordered]@{
        schemaVersion        = 1
        operation            = 'prepare-projector-review'
        captureReceiptPath   = $capPreviewStaged
        captureReceiptSha256 = $capShaPreview
        evidencePath         = $evPreviewStaged
        responsesPath        = $respPreviewStaged
        blindKeyPath         = $effectiveBlindKeyPath
        packetOutputPath     = $effectivePacketPath
        reviewerContextPaths = $effectiveReviewerContextPaths
    }
    if (-not [string]::IsNullOrWhiteSpace($BlindSalt)) {
        $prepareReviewReq['blindSalt'] = $BlindSalt
    }

    $applyReviewReq = [ordered]@{
        schemaVersion       = 1
        operation           = 'apply-projector-review'
        captureReceiptPath  = $capPreviewStaged
        captureReceiptSha256 = $capShaPreview
        evidencePath        = $evPreviewStaged
        evidenceSha256      = $evShaPreview
        blindKeyPath        = $blindKeyPreviewStaged
        blindKeySha256      = $blindKeyShaPreview
        packetPath          = $packetPreviewStaged
        packetSha256        = $packetShaPreview
        primaryReviewPath   = $primPreviewStaged
        primaryReviewSha256 = $primShaPreview
        secondaryReviewPath = $secPreviewStaged
        secondaryReviewSha256 = $secShaPreview
        imageQualifications = @(
            [ordered]@{ path = $stagedAlphaPreview; sha256 = $alphaShaPreview },
            [ordered]@{ path = $stagedBravoPreview; sha256 = $bravoShaPreview }
        )
        reviewerContexts    = @(
            [ordered]@{ path = $ctx0PreviewStaged; sha256 = $ctx0ShaPreview },
            [ordered]@{ path = $ctx1PreviewStaged; sha256 = $ctx1ShaPreview }
        )
        outputPath          = $effectiveScoredEvidencePath
    }

    $compareHeldoutReq = [ordered]@{
        schemaVersion        = 1
        operation            = 'compare-projector'
        mode                 = 'heldout-pair'
        expectedAdapterMode  = $effectiveExpectedAdapterMode
        captureReceiptPath   = $capPreviewStaged
        captureReceiptSha256 = $capShaPreview
        helperSha256         = $helperShaPreview
        scoredEvidencePath   = $effectiveScoredEvidencePath
        applyReceiptPath     = $effectiveApplyReceiptPath
        applyReceiptSha256   = $applyShaPreview
    }
    if ($zwz2IsTrialPreview) {
        $compareHeldoutReq['sourceBuildServerSha256'] = $zwz2ServerShaPreview
    }

    $effectiveReadinessTrack = if ($Mode -ceq 'Readiness') { $Track } else { 'zwz2-projector' }
    $readinessReq = [ordered]@{
        schemaVersion = 1
        operation     = 'readiness'
        track         = $effectiveReadinessTrack
        u5Alpha       = [ordered]@{ path = $stagedAlphaPreview; sha256 = $alphaShaPreview }
        u5Bravo       = [ordered]@{ path = $stagedBravoPreview; sha256 = $bravoShaPreview }
    }
    if ($effectiveReadinessTrack -ceq 'zwz2-donor-lora') {
        $readinessReq['tokenizerReceipt'] = $donorTokenizer
    }
    if ($Mode -ceq 'DiscoveryPair' -or -not [string]::IsNullOrWhiteSpace($BonsaiDiscoveryReceiptPath)) {
        $readinessReq['discoveryReceipt'] = $bonsaiPinPreview
    }
    if ($Mode -ceq 'DiscoveryPair' -or -not [string]::IsNullOrWhiteSpace($Zwz2DiscoveryReceiptPath)) {
        $readinessReq['zwz2DiscoveryReceipt'] = $zwz2PinPreview
    }
    if (-not [string]::IsNullOrWhiteSpace($X1DiscoveryReceiptPath)) {
        $x1Full = [System.IO.Path]::GetFullPath($X1DiscoveryReceiptPath)
        $x1Staged = Resolve-PreviewStagedPath -Path $x1Full -StageRoot $stageRoot -StageName 'discovery-x1-receipt.json'
        $readinessReq['x1DiscoveryReceipt'] = [ordered]@{
            receiptPath   = $x1Staged
            receiptSha256 = (Resolve-PreviewFileDigest -Path $x1Full -FallbackDigest ('f' * 64))
            helperSha256  = $helperShaPreview
        }
    }
    if (-not [string]::IsNullOrWhiteSpace($X1Zwz2DiscoveryReceiptPath)) {
        $x1Donor = [System.IO.Path]::GetFullPath($X1Zwz2DiscoveryReceiptPath)
        $readinessReq['x1Zwz2DiscoveryReceipt'] = [ordered]@{
            receiptPath   = (Resolve-PreviewStagedPath -Path $x1Donor -StageRoot $stageRoot -StageName 'discovery-x1-zwz2-receipt.json')
            receiptSha256 = (Resolve-PreviewFileDigest -Path $x1Donor -FallbackDigest ('0' * 64))
            helperSha256  = $helperShaPreview
        }
    }
    if (-not [string]::IsNullOrWhiteSpace($HeldoutProjectorComparePath)) {
        $noneCompareFull = [System.IO.Path]::GetFullPath($HeldoutProjectorComparePath)
        if (Test-Path -LiteralPath $noneCompareFull -PathType Leaf) {
            $readinessReq['heldoutProjectorCompare'] = Resolve-HeldoutComparePayload -SourcePath $noneCompareFull -StageRoot $stageRoot -StagePrefix 'heldout-none' -Label 'HeldoutProjectorComparePath'
        } else {
            $readinessReq['heldoutProjectorCompare'] = [ordered]@{
                schemaVersion        = 1
                operation            = 'compare-projector'
                mode                 = 'heldout-pair'
                expectedAdapterMode  = 'none'
                captureReceiptPath   = $capPreviewStaged
                captureReceiptSha256 = $capShaPreview
                helperSha256         = $helperShaPreview
                scoredEvidencePath   = $effectiveScoredEvidencePath
                applyReceiptPath     = $effectiveApplyReceiptPath
                applyReceiptSha256   = $applyShaPreview
            }
        }
    }
    if (-not [string]::IsNullOrWhiteSpace($HeldoutDaisyroseComparePath)) {
        $daisyCompareFull = [System.IO.Path]::GetFullPath($HeldoutDaisyroseComparePath)
        if (Test-Path -LiteralPath $daisyCompareFull -PathType Leaf) {
            $readinessReq['heldoutDaisyroseProjectorCompare'] = Resolve-HeldoutComparePayload -SourcePath $daisyCompareFull -StageRoot $stageRoot -StagePrefix 'heldout-daisyrose' -Label 'HeldoutDaisyroseComparePath'
        } else {
            $readinessReq['heldoutDaisyroseProjectorCompare'] = [ordered]@{
                schemaVersion        = 1
                operation            = 'compare-projector'
                mode                 = 'heldout-pair'
                expectedAdapterMode  = 'daisyrose'
                captureReceiptPath   = $capPreviewStaged
                captureReceiptSha256 = $capShaPreview
                helperSha256         = $helperShaPreview
                scoredEvidencePath   = $effectiveScoredEvidencePath
                applyReceiptPath     = $effectiveApplyReceiptPath
                applyReceiptSha256   = $applyShaPreview
            }
        }
    }

    $preview = [ordered]@{
        schemaVersion    = 1
        printRequestOnly = $true
        mode             = $Mode
        track            = $effectiveReadinessTrack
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
        'CompareDiscovery' {
            $preview['compareProjector'] = [ordered]@{ command = 'zwz2-screen'; request = $compareDiscoveryReq }
        }
        'HeldoutPair' {
            $preview['captureProjector'] = [ordered]@{ command = 'zwz2-screen'; request = $heldoutReq }
        }
        'PrepareReview' {
            $preview['prepareProjectorReview'] = [ordered]@{ command = 'zwz2-screen'; request = $prepareReviewReq }
        }
        'ApplyAndCompare' {
            $preview['applyProjectorReview'] = [ordered]@{ command = 'zwz2-screen'; request = $applyReviewReq }
            $preview['compareProjector'] = [ordered]@{ command = 'zwz2-screen'; request = $compareHeldoutReq }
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

if (Test-HasGitAncestor -Path $effectiveOutputDir) {
    throw "OutputDirectory '$effectiveOutputDir' must be outside any .git checkout so validate_external_path admits retained receipts."
}
if (Test-HasGitAncestor -Path $effectiveReceiptPath) {
    throw "OutputReceiptPath '$effectiveReceiptPath' must be outside any .git checkout."
}

if (-not (Test-Path -LiteralPath $effectiveOutputDir -PathType Container)) {
    [void](New-Item -Path $effectiveOutputDir -ItemType Directory -Force)
}
[void](New-Item -Path $stageRoot -ItemType Directory)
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
                            zwz2DiscoveryReceipt = $zwz2ComparePin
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
        'CompareDiscovery' {
            $bonsaiResolved = Get-DiscoveryPinFromReceiptFile -ReceiptPath $BonsaiDiscoveryReceiptPath `
                -StageRoot $stageRoot -StageName 'discovery-bonsai-receipt.json'
            $zwz2Resolved = Get-DiscoveryPinFromReceiptFile -ReceiptPath $Zwz2DiscoveryReceiptPath `
                -StageRoot $stageRoot -StageName 'discovery-zwz2-receipt.json'
            $compareReq = [ordered]@{
                schemaVersion = 1
                operation     = 'compare-projector'
                mode          = 'discovery-screen'
                bonsai        = $bonsaiResolved.pin
                zwz2          = $zwz2Resolved.pin
            }
            $cmpRun = Invoke-StagedZwz2Screen -ExePath $stagedTool.path -StageRoot $stageRoot -RequestName 'compare-projector-discovery' -Request $compareReq
            if ($cmpRun.exitCode -ne 0) {
                throw "compare-projector (discovery-screen) failed (exit $($cmpRun.exitCode)): $($cmpRun.stderrText)"
            }
            $written = Write-Utf8NoBomJson -Path $effectiveReceiptPath -Data $cmpRun.response
            $resultSummary = [ordered]@{
                schemaVersion      = 1
                mode               = $Mode
                stagedHelperSha256 = $stagedTool.sha256
                receiptPath        = $written.path
                receiptSha256      = $written.sha256
                compareProjector   = $cmpRun.response
            }
        }
        'HeldoutPair' {
            $pairSrv = if (-not [string]::IsNullOrWhiteSpace($Zwz2ServerPath) -or $SourceBuildTrial) {
                $zwz2Srv = & $resolveZwz2Server
                [pscustomobject]@{ path = $zwz2Srv.identity.path; sha256 = $zwz2Srv.identity.sha256; sourceBuildTrial = $zwz2Srv.sourceBuildTrial }
            } else {
                if (-not [string]::IsNullOrWhiteSpace($BonsaiServerPath)) {
                    throw '-BonsaiServerPath in HeldoutPair requires -SourceBuildTrial / -Zwz2ServerPath.'
                }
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
                if (-not [string]::IsNullOrWhiteSpace($BonsaiServerPath)) {
                    $bonsaiSplitSrv = & $resolveBonsaiServer
                    $req['bonsaiServerPath'] = $bonsaiSplitSrv.path
                    $req['bonsaiServerSha256'] = $bonsaiSplitSrv.sha256
                }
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
        'PrepareReview' {
            foreach ($reqParam in @(
                @{ Name = '-CaptureReceiptPath'; Value = $CaptureReceiptPath },
                @{ Name = '-EvidencePath'; Value = $EvidencePath },
                @{ Name = '-ResponsesPath'; Value = $ResponsesPath }
            )) {
                if ([string]::IsNullOrWhiteSpace($reqParam.Value)) {
                    throw "$($reqParam.Name) is required for -Mode PrepareReview."
                }
            }
            foreach ($outCheck in @($effectiveBlindKeyPath, $effectivePacketPath, $effectiveReviewerContextPaths[0], $effectiveReviewerContextPaths[1])) {
                if (Test-HasGitAncestor -Path $outCheck) {
                    throw "PrepareReview output path '$outCheck' must be outside any .git checkout."
                }
            }
            $capFile = Resolve-StagedInputFile -SourcePath $CaptureReceiptPath -StageRoot $stageRoot -StageName 'capture-receipt.json' -Label 'Capture receipt'
            $evFile = Resolve-StagedInputFile -SourcePath $EvidencePath -StageRoot $stageRoot -StageName 'evidence.json' -Label 'Projector evidence'
            $respFile = Resolve-StagedInputFile -SourcePath $ResponsesPath -StageRoot $stageRoot -StageName 'responses.json' -Label 'Projector responses'
            $prepReq = [ordered]@{
                schemaVersion        = 1
                operation            = 'prepare-projector-review'
                captureReceiptPath   = $capFile.path
                captureReceiptSha256 = $capFile.sha256
                evidencePath         = $evFile.path
                responsesPath        = $respFile.path
                blindKeyPath         = $effectiveBlindKeyPath
                packetOutputPath     = $effectivePacketPath
                reviewerContextPaths = $effectiveReviewerContextPaths
            }
            if (-not [string]::IsNullOrWhiteSpace($BlindSalt)) {
                $prepReq['blindSalt'] = $BlindSalt
            }
            $prepRun = Invoke-StagedZwz2Screen -ExePath $stagedTool.path -StageRoot $stageRoot -RequestName 'prepare-projector-review' -Request $prepReq
            if ($prepRun.exitCode -ne 0) {
                throw "prepare-projector-review failed (exit $($prepRun.exitCode)): $($prepRun.stderrText)"
            }
            $written = Write-Utf8NoBomJson -Path $effectiveReceiptPath -Data $prepRun.response
            $resultSummary = [ordered]@{
                schemaVersion        = 1
                mode                 = $Mode
                stagedHelperSha256   = $stagedTool.sha256
                receiptPath          = $written.path
                receiptSha256        = $written.sha256
                blindKeyPath         = $effectiveBlindKeyPath
                packetOutputPath     = $effectivePacketPath
                reviewerContextPaths = $effectiveReviewerContextPaths
                prepareReview        = $prepRun.response
            }
        }
        'ApplyAndCompare' {
            foreach ($reqParam in @(
                @{ Name = '-CaptureReceiptPath'; Value = $CaptureReceiptPath },
                @{ Name = '-EvidencePath'; Value = $EvidencePath },
                @{ Name = '-BlindKeyPath'; Value = $BlindKeyPath },
                @{ Name = '-PacketPath'; Value = $PacketPath },
                @{ Name = '-PrimaryReviewPath'; Value = $PrimaryReviewPath },
                @{ Name = '-SecondaryReviewPath'; Value = $SecondaryReviewPath }
            )) {
                if ([string]::IsNullOrWhiteSpace($reqParam.Value)) {
                    throw "$($reqParam.Name) is required for -Mode ApplyAndCompare."
                }
            }
            foreach ($outCheck in @($effectiveScoredEvidencePath, $effectiveApplyReceiptPath)) {
                if (Test-HasGitAncestor -Path $outCheck) {
                    throw "ApplyAndCompare output path '$outCheck' must be outside any .git checkout."
                }
            }
            $capFile = Resolve-StagedInputFile -SourcePath $CaptureReceiptPath -StageRoot $stageRoot -StageName 'capture-receipt.json' -Label 'Capture receipt'
            $evFile = Resolve-StagedInputFile -SourcePath $EvidencePath -StageRoot $stageRoot -StageName 'evidence.json' -Label 'Projector evidence'
            $keyFile = Resolve-StagedInputFile -SourcePath $BlindKeyPath -StageRoot $stageRoot -StageName 'blind-key.json' -Label 'Blind key'
            $pktFile = Resolve-StagedInputFile -SourcePath $PacketPath -StageRoot $stageRoot -StageName 'blind-packet.json' -Label 'Blind packet'
            $primFile = Resolve-StagedInputFile -SourcePath $PrimaryReviewPath -StageRoot $stageRoot -StageName 'review-primary.json' -Label 'Primary review'
            $secFile = Resolve-StagedInputFile -SourcePath $SecondaryReviewPath -StageRoot $stageRoot -StageName 'review-secondary.json' -Label 'Secondary review'
            $ctx0File = Resolve-StagedInputFile -SourcePath $effectiveReviewerContextPaths[0] -StageRoot $stageRoot -StageName 'reviewer-context-primary.json' -Label 'Primary reviewer context'
            $ctx1File = Resolve-StagedInputFile -SourcePath $effectiveReviewerContextPaths[1] -StageRoot $stageRoot -StageName 'reviewer-context-secondary.json' -Label 'Secondary reviewer context'
            $u5 = & $stageU5

            $capDoc = ConvertFrom-ProjectorReceipt -Json (Get-Content -LiteralPath $capFile.path -Raw -Encoding UTF8)
            $capHelperSha = if ($capDoc.PSObject.Properties['helperIdentity'] -and $null -ne $capDoc.helperIdentity -and -not [string]::IsNullOrWhiteSpace([string]$capDoc.helperIdentity.sha256)) {
                [string]$capDoc.helperIdentity.sha256
            } else {
                throw "Capture receipt '$($capFile.path)' is missing helperIdentity.sha256."
            }
            $capPinScope = if ($capDoc.PSObject.Properties['serverPinScope']) { [string]$capDoc.serverPinScope } else { '' }
            $capSourceServerSha = if ($capPinScope -ceq 'source-built-trial') {
                if ($capDoc.PSObject.Properties['serverIdentity'] -and $null -ne $capDoc.serverIdentity -and -not [string]::IsNullOrWhiteSpace([string]$capDoc.serverIdentity.sha256)) {
                    [string]$capDoc.serverIdentity.sha256
                } else {
                    throw "Source-built capture receipt '$($capFile.path)' is missing serverIdentity.sha256."
                }
            } else {
                $null
            }

            $applyReq = [ordered]@{
                schemaVersion         = 1
                operation             = 'apply-projector-review'
                captureReceiptPath    = $capFile.path
                captureReceiptSha256  = $capFile.sha256
                evidencePath          = $evFile.path
                evidenceSha256        = $evFile.sha256
                blindKeyPath          = $keyFile.path
                blindKeySha256        = $keyFile.sha256
                packetPath            = $pktFile.path
                packetSha256          = $pktFile.sha256
                primaryReviewPath     = $primFile.path
                primaryReviewSha256   = $primFile.sha256
                secondaryReviewPath   = $secFile.path
                secondaryReviewSha256 = $secFile.sha256
                imageQualifications   = @(
                    [ordered]@{ path = $u5.alpha.path; sha256 = $u5.alpha.sha256 },
                    [ordered]@{ path = $u5.bravo.path; sha256 = $u5.bravo.sha256 }
                )
                reviewerContexts      = @(
                    [ordered]@{ path = $ctx0File.path; sha256 = $ctx0File.sha256 },
                    [ordered]@{ path = $ctx1File.path; sha256 = $ctx1File.sha256 }
                )
                outputPath            = $effectiveScoredEvidencePath
            }
            $applyRun = Invoke-StagedZwz2Screen -ExePath $stagedTool.path -StageRoot $stageRoot -RequestName 'apply-projector-review' -Request $applyReq
            if ($applyRun.exitCode -ne 0) {
                throw "apply-projector-review failed (exit $($applyRun.exitCode)): $($applyRun.stderrText)"
            }
            if ($null -eq $applyRun.response -or -not $applyRun.response.PSObject.Properties['status'] -or [string]$applyRun.response.status -cne 'projector-review-applied') {
                throw "apply-projector-review did not report status 'projector-review-applied'."
            }
            $applyWritten = Write-Utf8NoBomJson -Path $effectiveApplyReceiptPath -Data $applyRun.response

            $compareReq = [ordered]@{
                schemaVersion        = 1
                operation            = 'compare-projector'
                mode                 = 'heldout-pair'
                expectedAdapterMode  = $effectiveExpectedAdapterMode
                captureReceiptPath   = $capFile.path
                captureReceiptSha256 = $capFile.sha256
                helperSha256         = $capHelperSha
                scoredEvidencePath   = $effectiveScoredEvidencePath
                applyReceiptPath     = $applyWritten.path
                applyReceiptSha256   = $applyWritten.sha256
            }
            if (-not [string]::IsNullOrWhiteSpace($capSourceServerSha)) {
                $compareReq['sourceBuildServerSha256'] = $capSourceServerSha
            }
            $cmpRun = Invoke-StagedZwz2Screen -ExePath $stagedTool.path -StageRoot $stageRoot -RequestName 'compare-projector-heldout-pair' -Request $compareReq
            if ($cmpRun.exitCode -ne 0) {
                throw "compare-projector (heldout-pair) failed (exit $($cmpRun.exitCode)): $($cmpRun.stderrText)"
            }
            $summaryPayload = [ordered]@{
                schemaVersion           = 1
                mode                    = $Mode
                expectedAdapterMode     = $effectiveExpectedAdapterMode
                stagedHelperSha256      = $stagedTool.sha256
                scoredEvidencePath      = $effectiveScoredEvidencePath
                applyReceiptPath        = $applyWritten.path
                applyReceiptSha256      = $applyWritten.sha256
                applyProjectorReview    = $applyRun.response
                compareProjectorRequest = $compareReq
                compareProjector        = $cmpRun.response
            }
            $summaryWritten = Write-Utf8NoBomJson -Path $effectiveReceiptPath -Data $summaryPayload
            $summaryPayload['receiptPath'] = $summaryWritten.path
            $summaryPayload['receiptSha256'] = $summaryWritten.sha256
            $resultSummary = $summaryPayload
        }
        'Readiness' {
            $u5 = & $stageU5
            $req = [ordered]@{
                schemaVersion = 1
                operation     = 'readiness'
                track         = $Track
                u5Alpha       = [ordered]@{ path = $u5.alpha.path; sha256 = $u5.alpha.sha256 }
                u5Bravo       = [ordered]@{ path = $u5.bravo.path; sha256 = $u5.bravo.sha256 }
            }
            if ($Track -ceq 'zwz2-donor-lora') {
                $null = Copy-FileToExternalStage -SourcePath (Join-Path $repoRoot 'docs/evidence/zwz2-pq2-tokenizer.json') `
                    -StageRoot $stageRoot -RelativeDestination 'zwz2-pq2-tokenizer.json' -Label 'PQ2 tokenizer receipt'
                $req['tokenizerReceipt'] = $donorTokenizer
            }
            if (-not [string]::IsNullOrWhiteSpace($BonsaiDiscoveryReceiptPath)) {
                $resolvedDisc = Get-DiscoveryPinFromReceiptFile -ReceiptPath $BonsaiDiscoveryReceiptPath `
                    -StageRoot $stageRoot -StageName 'discovery-bonsai-receipt.json'
                $req['discoveryReceipt'] = $resolvedDisc.pin
            }
            if (-not [string]::IsNullOrWhiteSpace($Zwz2DiscoveryReceiptPath)) {
                $resolvedDisc = Get-DiscoveryPinFromReceiptFile -ReceiptPath $Zwz2DiscoveryReceiptPath `
                    -StageRoot $stageRoot -StageName 'discovery-zwz2-receipt.json'
                $req['zwz2DiscoveryReceipt'] = $resolvedDisc.pin
            }
            if (-not [string]::IsNullOrWhiteSpace($X1DiscoveryReceiptPath)) {
                $resolvedX1 = Get-DiscoveryPinFromReceiptFile -ReceiptPath $X1DiscoveryReceiptPath `
                    -StageRoot $stageRoot -StageName 'discovery-x1-receipt.json'
                $req['x1DiscoveryReceipt'] = $resolvedX1.pin
            }
            if (-not [string]::IsNullOrWhiteSpace($X1Zwz2DiscoveryReceiptPath)) {
                $resolvedX1Donor = Get-DiscoveryPinFromReceiptFile -ReceiptPath $X1Zwz2DiscoveryReceiptPath `
                    -StageRoot $stageRoot -StageName 'discovery-x1-zwz2-receipt.json'
                $req['x1Zwz2DiscoveryReceipt'] = $resolvedX1Donor.pin
            }
            if (-not [string]::IsNullOrWhiteSpace($HeldoutProjectorComparePath)) {
                $req['heldoutProjectorCompare'] = Resolve-HeldoutComparePayload -SourcePath $HeldoutProjectorComparePath `
                    -StageRoot $stageRoot -StagePrefix 'heldout-none' -Label 'HeldoutProjectorComparePath'
            }
            if (-not [string]::IsNullOrWhiteSpace($HeldoutDaisyroseComparePath)) {
                $req['heldoutDaisyroseProjectorCompare'] = Resolve-HeldoutComparePayload -SourcePath $HeldoutDaisyroseComparePath `
                    -StageRoot $stageRoot -StagePrefix 'heldout-daisyrose' -Label 'HeldoutDaisyroseComparePath'
            }
            $run = Invoke-StagedZwz2Screen -ExePath $stagedTool.path -StageRoot $stageRoot -RequestName 'readiness' -Request $req
            if ($run.exitCode -ne 0) {
                throw "zwz2-screen readiness failed (exit $($run.exitCode)): $($run.stderrText)"
            }
            $written = Write-Utf8NoBomJson -Path $effectiveReceiptPath -Data $run.response
            $resultSummary = [ordered]@{
                schemaVersion      = 1
                mode               = $Mode
                track              = $Track
                stagedHelperSha256 = $stagedTool.sha256
                receiptPath        = $written.path
                receiptSha256      = $written.sha256
                readiness          = $run.response
            }
        }
    }

} finally {
    if (Test-Path -LiteralPath $stageRoot) {
        Remove-Item -LiteralPath $stageRoot -Recurse -Force
    }
}

# Return the whole operation's endpoints separately from the native arm receipts.
$resultSummary['outerPowerBefore'] = $outerPowerBefore
$resultSummary['outerPowerAfter'] = ConvertTo-ObservedPowerSnapshot -Snapshot (Get-HostPowerSnapshot)
$resultSummary['stagingRemoved'] = -not (Test-Path -LiteralPath $stageRoot)
$resultSummary['elapsedMilliseconds'] = [Diagnostics.Stopwatch]::GetElapsedTime($startedTick).TotalMilliseconds
$resultSummary | ConvertTo-Json -Depth 32
