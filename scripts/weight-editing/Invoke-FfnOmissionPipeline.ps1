#Requires -Version 7.6

<#
.SYNOPSIS
End-to-end W8 structured FFN omission & recovery workflow (`ffn-timing` -> `ffn-plan` -> `calibration-manifest` -> `ffn-group-omission` -> `ffn-surrogate` schema 2 -> schema-3 replay).
.DESCRIPTION
Prints the optional `swift_model_check ffn-timing` attribution command (run separately through
the original owner-operated native completion supervisor before selecting a site), screens the 512 MiB net
packed-minus-factor payload envelope using `ffn-plan` (v1 geometry or v2 U2 MCKP with explicit
disjoint splits), verifies split disjointness and capture bounds with `calibration-manifest`,
optionally captures paired teacher/student rows with `ffn_patch_probe` (`ffn-group-omission`),
runs `ffn-surrogate` schema-2 recovery fitting, verifies all 3 development-error gates in F64 and
source-order F32, and optionally executes schema-3 compensated replay via `ffn_patch_probe`.
.EXAMPLE
./scripts/weight-editing/Invoke-FfnOmissionPipeline.ps1 -PrintRequestOnly -PlanSchemaVersion 2
#>
[CmdletBinding()]
[OutputType([string])]
param(
    [ValidateSet(1, 2)]
    [int]$PlanSchemaVersion = 1,

    [ValidateSet('PQ2_0', 'current-repacked-PTQ1_0', 'Bonsai-2.5-PQ2_0', 'Bonsai-2.5-PTQ1_0')]
    [string]$WeightRepresentation = 'PQ2_0',

    [ValidateRange(0, 63)]
    [int]$Layer = 15,

    [int[]]$OmittedGroups = @(0, 8, 16),

    [ValidateRange(1, 16)]
    [int]$RecoveryRank = 16,

    [ValidateRange(1e-8, 1000000.0)]
    [double]$Ridge = 0.001,

    [ValidateSet('reduced-rank-ridge-v1', 'pivoted-ridge-v1')]
    [string]$FitMethod = 'reduced-rank-ridge-v1',

    [ValidateRange(1, 30000)]
    [int]$TimeBudgetMilliseconds = 5000,

    [long]$MaxRecoveryFactorBytes = 41943040,

    [string[]]$FitPrompts = @(),
    [string[]]$DevelopmentPrompts = @(),
    [string[]]$HeldoutPrompts = @(),

    [string]$SwiftModelCheckPath,
    [string]$ModelPath,
    [string]$RuntimeSourceCommit,
    [string]$FfnTimingEvidenceDir,
    [string]$FfnTimingTokenIdsPath,
    [ValidateSet('auto', 'scalar', 'neon')]
    [string]$Backend = 'auto',
    [ValidateRange(0, 18)]
    [int]$RowWorkers = 0,

    [string]$FfnProbePath,
    [string]$AdapterPath,
    [ValidatePattern('^[0-9a-f]{8}$')]
    [string]$AdapterScaleBits = '00000000',
    [string]$ProbeRequestPath,
    [string]$ProbeSequencesPath,
    [string]$ProbeCaptureOutputPath,
    [string]$CompensatedReplayOutputPath,
    [string]$CompactedPlanOutputPath,
    [string]$ProbeEvidenceDirectory,
    [string]$ReplayEvidenceDirectory,
    [ValidateRange(1, 210)]
    [int]$ProbeTimeoutSeconds = 120,
    [long]$ProbeMemoryLimitBytes,
    [long]$ProbeRequiredAvailableBytes,
    [long]$ProbePhysicalReserveBytes,
    [switch]$IncludeCompensatedReplay,

    [string]$PlanSitesPath,
    [ValidatePattern('^[0-9a-f]{64}$')]
    [string]$SensitivityInputSha256,
    [string]$CalibrationPlanRequestPath,
    [ValidatePattern('^[0-9a-f]{64}$')]
    [string]$CalibrationManifestSha256,
    [ValidatePattern('^[0-9a-f]{64}$')]
    [string]$FitPlanSha256,
    [string]$SurrogateRequestPath,
    [ValidatePattern('^[0-9a-f]{64}$')]
    [string]$SurrogateCaptureSha256,
    [string]$SurrogateOutputPath,
    [switch]$Require512MiBEnvelope,
    [switch]$AllowGateRejection,

    [string]$SummaryOutputPath,
    [ValidateRange(1, 900)]
    [int]$BudgetSeconds = 300,
    [string]$BonsaiToolsPath,
    [Alias('ExpectedToolsSha256')]
    [ValidatePattern('^[0-9a-f]{64}$')]
    [string]$BonsaiToolsSha256,
    [switch]$PrintRequestOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

Import-Module -Name (Join-Path -Path $PSScriptRoot -ChildPath 'WeightEditing.Common.psm1') -Force -DisableNameChecking

function Get-TemplateSha256 {
    param([string]$Seed)
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($Seed)
    return [System.Convert]::ToHexString([System.Security.Cryptography.SHA256]::HashData($bytes)).ToLowerInvariant()
}

function Read-JsonPathOptional {
    param([string]$Path, [string]$Label)
    if ([string]::IsNullOrWhiteSpace($Path)) { return $null }
    $full = [System.IO.Path]::GetFullPath($Path)
    if (-not (Test-Path -LiteralPath $full -PathType Leaf)) {
        throw "$Label file not found: '$full'."
    }
    return (Get-Content -LiteralPath $full -Raw -Encoding UTF8 | ConvertFrom-Json -Depth 64)
}

function Resolve-ExistingFileOrTemplate {
    param([string]$Path, [string]$Label, [string]$TemplateDefault, [switch]$AllowPlaceholder)
    if (-not [string]::IsNullOrWhiteSpace($Path)) {
        $full = [System.IO.Path]::GetFullPath($Path)
        if (-not $AllowPlaceholder -and -not (Test-Path -LiteralPath $full -PathType Leaf)) {
            throw "$Label file not found: '$full'."
        }
        return $full
    }
    if ($AllowPlaceholder) {
        return $TemplateDefault
    }
    throw "$Label is required in live mode."
}

function Resolve-SourceCommitOrTemplate {
    param([string]$Commit, [switch]$AllowPlaceholder)
    if (-not [string]::IsNullOrWhiteSpace($Commit)) {
        $c = $Commit.ToLowerInvariant()
        if ($c -cnotmatch '^[0-9a-f]{40}$') {
            throw "RuntimeSourceCommit must be 40 lowercase hex chars, got '$Commit'."
        }
        return $c
    }
    if ($AllowPlaceholder) {
        return (Get-TemplateSha256 -Seed 'prism-commit').Substring(0, 40)
    }
    throw '-RuntimeSourceCommit is required in live mode.'
}

if ($SurrogateRequestPath -and $FfnProbePath) {
    throw 'Select a pre-existing uncompensated capture or a new probe capture.'
}
if ($SurrogateRequestPath -and -not $SurrogateCaptureSha256 -and -not $PrintRequestOnly) {
    throw '-SurrogateCaptureSha256 must independently pin the pre-existing capture bytes.'
}
if ($SurrogateCaptureSha256 -and -not $SurrogateRequestPath) {
    throw '-SurrogateCaptureSha256 requires -SurrogateRequestPath.'
}
if ($CompactedPlanOutputPath -and (-not $FfnProbePath -or (-not $PrintRequestOnly -and (-not $SurrogateOutputPath -or -not $CompensatedReplayOutputPath)))) {
    throw 'Compacted plan export needs a probe, a frozen surrogate output and a compensated replay output.'
}
if (-not $PrintRequestOnly -and $PlanSchemaVersion -eq 2 -and
    ($FitPrompts.Count -eq 0 -or $DevelopmentPrompts.Count -eq 0 -or $HeldoutPrompts.Count -eq 0)) {
    throw '-FitPrompts, -DevelopmentPrompts, and -HeldoutPrompts are required for live ffn-plan schemaVersion 2.'
}
if (-not $PrintRequestOnly -and $PlanSchemaVersion -eq 2 -and -not $SensitivityInputSha256) {
    throw 'Live schema-2 W8 requires independently reviewed -SensitivityInputSha256 covering the full selection evidence.'
}
if ($PlanSchemaVersion -eq 1 -and $SensitivityInputSha256) {
    throw '-SensitivityInputSha256 applies only to schema-2 sensitivity selection.'
}
if (-not $PrintRequestOnly -and (-not $CalibrationManifestSha256 -or -not $FitPlanSha256)) {
    throw 'Live W8 fitting and capture require independently reviewed -CalibrationManifestSha256 and -FitPlanSha256.'
}
if (-not $PrintRequestOnly -and $SwiftModelCheckPath) {
    throw 'Run FFN attribution separately through native completion before selecting and pinning the W8 site; this pipeline does not launch unmanaged timing work.'
}
if (-not $PrintRequestOnly -and (-not $BonsaiToolsPath -or -not $BonsaiToolsSha256)) {
    throw 'Live W8 requires the prebuilt source-bound -BonsaiToolsPath and independently reviewed -BonsaiToolsSha256.'
}
if (-not $PrintRequestOnly -and -not $SummaryOutputPath) {
    throw 'Live W8 requires a new -SummaryOutputPath for the aggregate deadline, power and outcome.'
}
if (-not $PrintRequestOnly -and $FfnProbePath) {
    if (-not $ProbeEvidenceDirectory -or $ProbeMemoryLimitBytes -le 0 -or $ProbePhysicalReserveBytes -le 0 -or
        $ProbeRequiredAvailableBytes -le $ProbePhysicalReserveBytes) {
        throw 'Live W8 capture requires an empty arm evidence directory and predeclared process memory/physical reserve limits.'
    }
    if (($IncludeCompensatedReplay -or $CompensatedReplayOutputPath -or $CompactedPlanOutputPath) -and -not $ReplayEvidenceDirectory) {
        throw 'Live compensated replay requires its own empty -ReplayEvidenceDirectory.'
    }
}
$originTick = [System.Diagnostics.Stopwatch]::GetTimestamp()
$tracker = New-BudgetTracker -BudgetSeconds $BudgetSeconds
$powerBefore = Get-HostPowerSnapshot
$tickFrequency = [System.Diagnostics.Stopwatch]::Frequency
$ownerDeadlineTick = $originTick + [long]$BudgetSeconds * $tickFrequency
$toolGuard = $null
$pinnedTools = $null
$probePin = $null
$summaryCommitted = $false
$stageName = 'preflight'
# Keep the independently usable outcome identities even when a later stage
# fails. Do not duplicate raw captures, factor arrays or private requests.
$stageLedger = [ordered]@{}
function Publish-W8Summary {
    param([string]$JsonText)
    if ($SummaryOutputPath) {
        $stream = [IO.File]::Open($summaryFull, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
        try {
            $bytes = [System.Text.UTF8Encoding]::new($false).GetBytes($JsonText)
            $stream.Write($bytes, 0, $bytes.Length)
            $stream.Flush($true)
        } finally {
            $stream.Dispose()
        }
    }
}

try {
if ($SummaryOutputPath) {
    $summaryFull = [IO.Path]::GetFullPath($SummaryOutputPath)
    if ((Test-Path -LiteralPath $summaryFull) -or (-not (Test-Path -LiteralPath (Split-Path -LiteralPath $summaryFull) -PathType Container))) {
        throw 'W8 summary must be a new file in an existing directory.'
    }
}
if (-not $PrintRequestOnly) {
    $pinnedTools = Resolve-PinnedBonsaiToolsExe -BonsaiToolsPath $BonsaiToolsPath -ExpectedSha256 $BonsaiToolsSha256
    $BonsaiToolsPath = $pinnedTools.PinnedPath
    $toolGuard = [IO.File]::Open($BonsaiToolsPath, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::Read)
}

function Invoke-SupervisedW8Probe {
    param($Check, [string]$EvidenceDirectory, [string]$RecoverySha256, [string]$LedgerKey)
    $nativeReq = [ordered]@{
        schemaVersion = 1
        operation = 'supervise-probe'
        check = $Check
        executable = $resolvedProbeExe
        evidenceDirectory = [IO.Path]::GetFullPath($EvidenceDirectory)
        recoveryArtifactSha256 = if ($RecoverySha256) { $RecoverySha256 }
        memoryLimitBytes = $ProbeMemoryLimitBytes
        requiredAvailableBytes = $ProbeRequiredAvailableBytes
        physicalReserveBytes = $ProbePhysicalReserveBytes
        timeoutSeconds = $ProbeTimeoutSeconds
        deadlineTick = $ownerDeadlineTick
        tickFrequency = $tickFrequency
        parentProcessId = $PID
        parentCreationTimeFileTime = (Get-Process -Id $PID).StartTime.ToFileTimeUtc()
    }
    $arm = Invoke-BonsaiToolsJson -Command 'calibration-manifest' -BonsaiToolsPath $BonsaiToolsPath -ExpectedToolsSha256 $BonsaiToolsSha256 -Request $nativeReq
    $stageLedger[$LedgerKey] = [ordered]@{
        status = $arm.status
        requestSha256 = $arm.requestSha256
        fitPlanSha256 = $arm.fitPlanSha256
        runtimeSha256 = $arm.runtimeSha256
        recoveryArtifactSha256 = $arm.recoveryArtifactSha256
        ownerDeadlineTick = $arm.ownerDeadlineTick
        executionDeadlineTick = $arm.executionDeadlineTick
        finishedTick = $arm.finishedTick
        clockFrequency = $arm.clockFrequency
        powerBefore = $arm.powerBefore
        powerAfter = $arm.powerAfter
        supervisorStatus = $arm.supervisorStatus
        ownedJobEmpty = $arm.ownedJobEmpty
        cleanupSucceeded = $arm.cleanupSucceeded
        retentionCleanupSucceeded = $arm.retentionCleanupSucceeded
        retentionCleanupFailures = $arm.retentionCleanupFailures
        privateRequestRemoved = $arm.privateRequestRemoved
        captureSha256 = if ($arm.PSObject.Properties['producerReceipt']) { $arm.producerReceipt.captureArtifact.sha256 }
    }
    if ($arm.status -cne 'captured') {
        throw 'The native FFN probe failed; review its bounded supervision and arm receipt before any further work.'
    }
    return $arm
}

$sortedGroups = @($OmittedGroups | Sort-Object -Unique)
if ($sortedGroups.Count -ne $OmittedGroups.Count -or $sortedGroups.Count -lt 1 -or $sortedGroups.Count -gt 16) {
    throw 'OmittedGroups must contain 1..16 unique groups in 0..16.'
}
foreach ($g in $sortedGroups) {
    if ($g -lt 0 -or $g -ge 17) {
        throw "Omitted group index must be in 0..16, got $g."
    }
}

$planRep = if ($WeightRepresentation -in @('PQ2_0', 'Bonsai-2.5-PQ2_0')) {
    'PQ2_0'
} else {
    'current-repacked-PTQ1_0'
}
$probeRep = if ($planRep -eq 'PQ2_0') { 'Bonsai-2.5-PQ2_0' } else { 'Bonsai-2.5-PTQ1_0' }
$smcVariant = if ($planRep -eq 'PQ2_0') { 'pq2' } else { 'ptq1' }

$resolvedModelPath = $null
$resolvedCommit = $null
$resolvedAdapter = if ($AdapterPath) { [System.IO.Path]::GetFullPath($AdapterPath) }
if (-not [string]::IsNullOrWhiteSpace($SwiftModelCheckPath) -or -not [string]::IsNullOrWhiteSpace($FfnProbePath)) {
    $resolvedModelPath = Resolve-ExistingFileOrTemplate -Path $ModelPath -Label 'ModelPath' `
        -TemplateDefault ("C:\External\Models\Ternary-Bonsai-2.5-27B-" + $smcVariant.ToUpperInvariant() + "_0.gguf") -AllowPlaceholder:$PrintRequestOnly
    $resolvedCommit = Resolve-SourceCommitOrTemplate -Commit $RuntimeSourceCommit -AllowPlaceholder:$PrintRequestOnly
}

# 0. Optional swift_model_check ffn-timing attribution hook
$ffnTimingReceipt = $null
if (-not [string]::IsNullOrWhiteSpace($SwiftModelCheckPath)) {
    $timingBudget = Assert-WithinBudget -Tracker $tracker -Stage 'swift-model-check-ffn-timing'
    $resolvedSmc = Resolve-ExistingFileOrTemplate -Path $SwiftModelCheckPath -Label 'SwiftModelCheckPath' `
        -TemplateDefault 'C:\External\Tools\swift_model_check.exe' -AllowPlaceholder:$PrintRequestOnly
    $resolvedTimingDir = if (-not [string]::IsNullOrWhiteSpace($FfnTimingEvidenceDir)) {
        $dFull = [System.IO.Path]::GetFullPath($FfnTimingEvidenceDir)
        if (-not $PrintRequestOnly -and -not (Test-Path -LiteralPath $dFull -PathType Container)) {
            throw "FfnTimingEvidenceDir directory does not exist: '$dFull'."
        }
        $dFull
    } elseif ($PrintRequestOnly) {
        'C:\External\Evidence\ffn-timing'
    } else {
        throw '-FfnTimingEvidenceDir is required when -SwiftModelCheckPath is set.'
    }
    $resolvedTokensJson = Resolve-ExistingFileOrTemplate -Path $FfnTimingTokenIdsPath -Label 'FfnTimingTokenIdsPath' `
        -TemplateDefault 'C:\External\Inputs\ffn-timing-token-ids.json' -AllowPlaceholder:$PrintRequestOnly

    $remMs = [Math]::Min(240000, [int][Math]::Floor($timingBudget.remainingSeconds * 1000))
    $deadlineMs = [Math]::Min($tracker.startedUtc.AddSeconds($BudgetSeconds).ToUnixTimeMilliseconds(), [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() + $remMs)

    $timingArgs = [System.Collections.Generic.List[string]]::new()
    $timingArgs.Add('--bonsai-2-5')
    $timingArgs.Add($smcVariant)
    if ($RowWorkers -gt 0) {
        $timingArgs.Add('--row-workers')
        $timingArgs.Add("$RowWorkers")
    }
    if ($resolvedAdapter) {
        $scale = [BitConverter]::UInt32BitsToSingle([Convert]::ToUInt32($AdapterScaleBits, 16))
        $timingArgs.Add('--multi-rank-adapter')
        $timingArgs.Add($resolvedAdapter + ':' + $scale.ToString('R', [Globalization.CultureInfo]::InvariantCulture))
    }
    $timingArgs.Add('ffn-timing')
    $timingArgs.Add($resolvedModelPath)
    $timingArgs.Add($resolvedTimingDir)
    $timingArgs.Add($Backend)
    $timingArgs.Add($resolvedTokensJson)
    $timingArgs.Add("$deadlineMs")
    $timingArgs.Add($resolvedCommit)

    if ($PrintRequestOnly) {
        $ffnTimingReceipt = [pscustomobject]@{
            status      = 'dry-run'
            executable  = $resolvedSmc
            arguments   = $timingArgs.ToArray()
            evidenceDir = $resolvedTimingDir
        }
    }
}

# 1. ffn-plan (v1 geometry or v2 U2 MCKP sensitivity)
$stageName = 'ffn-plan'
[void](Assert-WithinBudget -Tracker $tracker -Stage 'ffn-plan')
$planSites = Read-JsonPathOptional -Path $PlanSitesPath -Label 'PlanSites'
$planRequest = $null
$splitManifest = $null

if ($PlanSchemaVersion -eq 1) {
    if ($null -eq $planSites) {
        $planSites = @(
            [ordered]@{
                layer         = $Layer
                omittedGroups = $sortedGroups
                recoveryRank  = $RecoveryRank
            }
        )
    }
    $planRequest = [ordered]@{
        schemaVersion        = 1
        weightRepresentation = $planRep
        sites                = @($planSites)
    }
} else {
    if ($FitPrompts.Count -gt 0 -or $DevelopmentPrompts.Count -gt 0 -or $HeldoutPrompts.Count -gt 0) {
        $splitManifest = New-SplitManifest -Fit $FitPrompts -Development $DevelopmentPrompts -Heldout $HeldoutPrompts -RequireAllNonEmpty
    } elseif ($PrintRequestOnly) {
        $splitManifest = New-SplitManifest -Fit @('u2-fit-0', 'u2-fit-1') -Development @('u2-dev-0') -Heldout @('u2-heldout-0') -RequireAllNonEmpty
    } else {
        throw '-FitPrompts, -DevelopmentPrompts, and -HeldoutPrompts are required for live ffn-plan schemaVersion 2.'
    }

    if ($null -eq $planSites) {
        if (-not $PrintRequestOnly) {
            throw '-PlanSitesPath is required for live ffn-plan v2 U2 MCKP screening.'
        }
        $planSites = @(
            [ordered]@{
                layer           = $Layer
                role            = 'ffn'
                target          = "blk.$Layer.ffn_down.weight"
                magnitudeScore  = 0.25
                branchMagnitude = 1.0
                logitDeltaL2    = 0.05
                residualDrift   = 0.02
                candidates      = @(
                    [ordered]@{
                        omittedGroups  = $sortedGroups
                        recoveryRank   = $RecoveryRank
                        expectedKlLoss = 0.015
                        klGap          = 0.010
                    }
                )
            }
        )
    }
    $planRequest = [ordered]@{
        schemaVersion          = 2
        weightRepresentation   = $planRep
        maxRecoveryFactorBytes = $MaxRecoveryFactorBytes
        fitPromptSha256s       = @($splitManifest.fit)
        devPromptSha256s       = @($splitManifest.development)
        heldoutPromptSha256s   = @($splitManifest.heldout)
        sites                  = @($planSites)
    }
    if ($Require512MiBEnvelope) {
        $planRequest['requireMaterialTarget'] = $true
    }
}

$planReceipt = Invoke-BonsaiToolsJson -Command 'ffn-plan' -Request $planRequest `
    -BonsaiToolsPath $BonsaiToolsPath -ExpectedToolsSha256 $BonsaiToolsSha256 -PrintRequestOnly:$PrintRequestOnly
if (-not $PrintRequestOnly -and $PlanSchemaVersion -eq 2) {
    $stageLedger['sensitivity'] = [ordered]@{
        expectedSelectionInputSha256 = $SensitivityInputSha256
        selectionInputSha256 = $planReceipt.selectionInputSha256
        frozenSelectionSha256 = $planReceipt.frozenSelectionSha256
    }
    if ($planReceipt.selectionInputSha256 -cne $SensitivityInputSha256) {
        throw 'Sensitivity selection evidence differs from the independently reviewed input, even if the selected geometry matches.'
    }
}
$selectedSites = if ($PrintRequestOnly) {
    # The preview is a template, not the native sensitivity selector's verdict.
    @([ordered]@{ layer = $Layer; omittedGroups = $sortedGroups; recoveryRank = $RecoveryRank })
} elseif ($PlanSchemaVersion -eq 1) {
    @($planReceipt.sites)
} else {
    @($planReceipt.selectedFfnSites)
}

$envelopeCheck = $null
if (-not $PrintRequestOnly) {
    $netBytes = [long]$planReceipt.aggregate.netPackedMinusFactorPayloadBytes
    $targetBytes = [long]$planReceipt.materialTarget.netPackedMinusFactorPayloadBytes
    $reaches512 = [bool]$planReceipt.materialTarget.payloadEnvelopeReachesTarget
    $envelopeCheck = [pscustomobject]@{
        targetBytes         = $targetBytes
        netPayloadBytes     = $netBytes
        reaches512MiBTarget = $reaches512
    }
    $stageLedger['geometry'] = $envelopeCheck
    if ($Require512MiBEnvelope -and -not $reaches512) {
        throw "ffn-plan net packed-minus-factor payload ($netBytes bytes) is below the $targetBytes byte material envelope."
    }
}

# 2. calibration-manifest verification
$stageName = 'calibration-manifest'
[void](Assert-WithinBudget -Tracker $tracker -Stage 'calibration-manifest')
$calibReq = Read-JsonPathOptional -Path $CalibrationPlanRequestPath -Label 'CalibrationPlanRequest'
if ($null -eq $calibReq) {
    if (-not $PrintRequestOnly) {
        throw '-CalibrationPlanRequestPath is required for live W8 pipeline execution.'
    }
    $calibSource = [ordered]@{
        weightRepresentation    = $probeRep
        modelSha256             = Get-TemplateSha256 -Seed $probeRep
        runtimeSha256           = Get-TemplateSha256 -Seed 'prism-probe'
        runtimeSourceCommit     = (Get-TemplateSha256 -Seed 'prism-commit').Substring(0, 40)
        templateSha256          = Get-TemplateSha256 -Seed 'template'
        tokenizerMetadataSha256 = Get-TemplateSha256 -Seed 'tokenizer'
        adapterSha256           = if ($resolvedAdapter) { Get-TemplateSha256 -Seed 'standard-adapter' }
        adapterScaleBits        = $AdapterScaleBits
        graphIdentity           = 'template-calibration-graph-v1'
        executionProfile        = 'experimental-ffn-cpu-scalar-unfused-v1'
    }
    $calibReq = [ordered]@{
        schemaVersion       = 2
        operation           = 'plan'
        source              = $calibSource
        heldOutPacketSha256 = Get-TemplateSha256 -Seed 'heldout-packet'
        cases               = @(
            [ordered]@{
                sampleId            = 'fit-case-0'
                groupId             = 'grp-fit-0'
                split               = 'fit'
                category            = 'dialogue'
                renderedInputSha256 = Get-TemplateSha256 -Seed 'render-fit-0'
                tokenIdsSha256      = Get-TemplateSha256 -Seed 'tokens-fit-0'
                tokenCount          = 8
                historyTurns        = 0
                containsUnicode     = $true
                enableThinking      = $false
                reasoningEffort     = $null
            },
            [ordered]@{
                sampleId            = 'dev-case-0'
                groupId             = 'grp-dev-0'
                split               = 'development'
                category            = 'instructions'
                renderedInputSha256 = Get-TemplateSha256 -Seed 'render-dev-0'
                tokenIdsSha256      = Get-TemplateSha256 -Seed 'tokens-dev-0'
                tokenCount          = 8
                historyTurns        = 1
                containsUnicode     = $true
                enableThinking      = $false
                reasoningEffort     = $null
            },
            [ordered]@{
                sampleId            = 'heldout-case-0'
                groupId             = 'grp-heldout-0'
                split               = 'held-out'
                category            = 'creative-prose'
                renderedInputSha256 = Get-TemplateSha256 -Seed 'render-heldout-0'
                tokenIdsSha256      = Get-TemplateSha256 -Seed 'tokens-heldout-0'
                tokenCount          = 8
                historyTurns        = 1
                containsUnicode     = $true
                enableThinking      = $false
                reasoningEffort     = $null
            }
        )
        capture             = [ordered]@{
            layer         = $Layer
            omittedGroups = $sortedGroups
            sequences     = @(
                [ordered]@{
                    sampleId            = 'fit-case-0'
                    groupId             = 'grp-fit-0'
                    split               = 'fit'
                    tokenIds            = @(1, 2, 3, 4, 5, 6, 7, 8)
                    captureTokenIndices = @(6, 7)
                },
                [ordered]@{
                    sampleId            = 'dev-case-0'
                    groupId             = 'grp-dev-0'
                    split               = 'development'
                    tokenIds            = @(11, 12, 13, 14, 15, 16, 17, 18)
                    captureTokenIndices = @(6, 7)
                }
            )
        }
    }
} else {
    $fitD = @($calibReq.cases | Where-Object { $_.split -eq 'fit' } | ForEach-Object { $_.renderedInputSha256 })
    $devD = @($calibReq.cases | Where-Object { $_.split -eq 'development' } | ForEach-Object { $_.renderedInputSha256 })
    $holdD = @($calibReq.cases | Where-Object { $_.split -eq 'held-out' } | ForEach-Object { $_.renderedInputSha256 })
    [void](Test-SplitDisjointness -FitSha256s $fitD -DevelopmentSha256s $devD -HeldoutSha256s $holdD)
}

$calibrationReceipt = Invoke-BonsaiToolsJson -Command 'calibration-manifest' -Request $calibReq `
    -BonsaiToolsPath $BonsaiToolsPath -ExpectedToolsSha256 $BonsaiToolsSha256 -PrintRequestOnly:$PrintRequestOnly

# 2b. Optional ffn_patch_probe ffn-group-omission capture hook
$ffnProbeCaptureReceipt = $null
$ffnProbeSupervision = $null
$manifestPath = if ($CalibrationPlanRequestPath) { [IO.Path]::GetFullPath($CalibrationPlanRequestPath) } else { 'C:\External\Inputs\calibration-plan.json' }
$manifestDigest = if ($CalibrationManifestSha256) { $CalibrationManifestSha256 } elseif ($PrintRequestOnly) { Get-TemplateSha256 -Seed 'calibration-plan' }
if (-not $PrintRequestOnly -and $calibrationReceipt.manifestSha256 -cne $manifestDigest) {
    throw 'Calibration manifest differs from the independently reviewed plan.'
}
$stageName = 'plan-fit'
$fitControls = [ordered]@{ rank = $RecoveryRank; ridge = $Ridge; timeBudgetMilliseconds = $TimeBudgetMilliseconds }
if ($FitMethod -ceq 'reduced-rank-ridge-v1') {
    $fitControls['method'] = $FitMethod
}
$fitPlanReq = [ordered]@{
    schemaVersion = 1
    operation = 'plan-fit'
    manifestPath = $manifestPath
    manifestSha256 = $manifestDigest
    selectedSites = @($selectedSites)
    planRepresentation = $planRep
    controls = $fitControls
}
$fitPlanReceipt = Invoke-BonsaiToolsJson -Command 'calibration-manifest' -Request $fitPlanReq `
    -BonsaiToolsPath $BonsaiToolsPath -ExpectedToolsSha256 $BonsaiToolsSha256 -PrintRequestOnly:$PrintRequestOnly
$fitPlanDigest = if ($FitPlanSha256) { $FitPlanSha256 } elseif ($PrintRequestOnly) { Get-TemplateSha256 -Seed 'fit-plan' }
if (-not $PrintRequestOnly -and $fitPlanReceipt.fitPlanSha256 -cne $fitPlanDigest) {
    throw 'Selected W8 geometry or fitting controls differ from the independently reviewed fit plan.'
}
if (-not $PrintRequestOnly) {
    $stageLedger['fitPlan'] = [ordered]@{
        manifestSha256 = $manifestDigest
        fitPlanSha256 = $fitPlanDigest
        selectedGeometrySha256 = $fitPlanReceipt.selectedGeometrySha256
    }
}
$resolvedProbeExe = $null
$probeSequences = $null

if (-not [string]::IsNullOrWhiteSpace($FfnProbePath)) {
    $stageName = 'uncompensated-probe'
    $probeBudget = Assert-WithinBudget -Tracker $tracker -Stage 'ffn-probe-group-omission'
    $resolvedProbeExe = Resolve-ExistingFileOrTemplate -Path $FfnProbePath -Label 'FfnProbePath' `
        -TemplateDefault 'C:\External\Tools\ffn_patch_probe.exe' -AllowPlaceholder:$PrintRequestOnly
    if (-not $PrintRequestOnly -and (Test-MutableCargoTargetPath -Path $resolvedProbeExe)) {
        $probePin = Protect-RevisionExecutable -ExecutablePath $resolvedProbeExe
        $resolvedProbeExe = $probePin.PinnedPath
    }

    $remMs = [Math]::Min(240000, [int][Math]::Floor($probeBudget.remainingSeconds * 1000))
    $deadlineMs = [Math]::Min($tracker.startedUtc.AddSeconds($BudgetSeconds).ToUnixTimeMilliseconds(), [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() + $remMs)
    $probeReq = Read-JsonPathOptional -Path $ProbeRequestPath -Label 'ProbeRequest'
    if ($null -eq $probeReq) {
        $probeSequences = if (-not [string]::IsNullOrWhiteSpace($ProbeSequencesPath)) {
            @(Read-JsonPathOptional -Path $ProbeSequencesPath -Label 'ProbeSequences')
        } elseif ($null -ne $calibReq -and $calibReq.PSObject.Properties['capture'] -and $null -ne $calibReq.capture.sequences) {
            @($calibReq.capture.sequences)
        } elseif ($PrintRequestOnly) {
            @(
                [ordered]@{
                    sampleId            = 'fit-case-0'
                    groupId             = 'grp-fit-0'
                    split               = 'fit'
                    tokenIds            = @(1, 2, 3, 4, 5, 6, 7, 8)
                    captureTokenIndices = @(6, 7)
                },
                [ordered]@{
                    sampleId            = 'dev-case-0'
                    groupId             = 'grp-dev-0'
                    split               = 'development'
                    tokenIds            = @(11, 12, 13, 14, 15, 16, 17, 18)
                    captureTokenIndices = @(6, 7)
                }
            )
        } else {
            throw '-ProbeSequencesPath (or calibration request with capture.sequences) is required when -FfnProbePath is set.'
        }

        $resolvedProbeCaptureOut = if (-not [string]::IsNullOrWhiteSpace($ProbeCaptureOutputPath)) {
            [System.IO.Path]::GetFullPath($ProbeCaptureOutputPath)
        } elseif ($PrintRequestOnly) {
            'C:\External\Captures\ffn-group-omission-schema2.json'
        } else {
            throw '-ProbeCaptureOutputPath (or -ProbeRequestPath) is required when -FfnProbePath is set.'
        }

        $probeReq = [ordered]@{
            schemaVersion          = 1
            captureKind            = 'ffn-group-omission'
            modelPath              = $resolvedModelPath
            adapterPath            = $resolvedAdapter
            adapterScaleBits       = $AdapterScaleBits
            weightRepresentation   = $probeRep
            layer                  = $Layer
            runtimeSourceCommit    = $resolvedCommit
            absoluteDeadlineUnixMs = $deadlineMs
            capturePath            = $resolvedProbeCaptureOut
            omittedGroups          = $sortedGroups
            sequences              = $probeSequences
        }
    } else {
        $probeSequences = @($probeReq.sequences)
        $probeReq.absoluteDeadlineUnixMs = [Math]::Min([long]$probeReq.absoluteDeadlineUnixMs, [long]$deadlineMs)
    }

    if ($PrintRequestOnly) {
        $ffnProbeCaptureReceipt = [pscustomobject]@{
            status     = 'dry-run'
            executable = $resolvedProbeExe
            request    = $probeReq
        }
    } else {
        $probeCheck = [ordered]@{
            schemaVersion = 1
            operation = 'check-probe'
            manifestPath = $manifestPath
            manifestSha256 = $manifestDigest
            probe = $probeReq
            selectedSites = @($selectedSites)
            rank = $RecoveryRank
            controls = $fitControls
            fitPlanSha256 = $fitPlanDigest
            planRepresentation = $planReceipt.weightRepresentation
        }
        $ffnProbeSupervision = Invoke-SupervisedW8Probe -Check $probeCheck -EvidenceDirectory $ProbeEvidenceDirectory -LedgerKey 'uncompensatedProbe'
        $ffnProbeCaptureReceipt = $ffnProbeSupervision.producerReceipt
        $ffnProbeSupervision.PSObject.Properties.Remove('producerReceipt')
    }
}

# 3. ffn-surrogate schema-2 recovery fit
$stageName = 'fit-capture'
[void](Assert-WithinBudget -Tracker $tracker -Stage 'ffn-surrogate' -RequiredRemainingSeconds ([Math]::Ceiling($TimeBudgetMilliseconds / 1000.0) + 15))
$resolvedSurrogateOut = if (-not [string]::IsNullOrWhiteSpace($SurrogateOutputPath)) {
    [System.IO.Path]::GetFullPath($SurrogateOutputPath)
} elseif ($PrintRequestOnly) {
    'C:\External\Artifacts\ffn-surrogate-schema2-candidate.json'
} else {
    $null
}

$fitCapturePath = if ($SurrogateRequestPath) {
    [System.IO.Path]::GetFullPath($SurrogateRequestPath)
} elseif ($FfnProbePath) {
    $probeReq.capturePath
} elseif ($PrintRequestOnly) {
    'C:\External\Captures\ffn-group-omission-schema2.json'
} else {
    throw '-SurrogateRequestPath or -FfnProbePath is required for live W8 fitting.'
}
$fitReq = [ordered]@{
    schemaVersion = 1
    operation = 'fit-capture'
    manifestPath = $manifestPath
    manifestSha256 = $manifestDigest
    capturePath = $fitCapturePath
    outputPath = $resolvedSurrogateOut
    selectedSites = @($selectedSites)
    planRepresentation = $planRep
    controls = $fitControls
    fitPlanSha256 = $fitPlanDigest
    ownerDeadlineTick = $ownerDeadlineTick
    tickFrequency = $tickFrequency
    captureFileSha256 = if ($SurrogateCaptureSha256) {
        $SurrogateCaptureSha256
    } elseif ($PrintRequestOnly) {
        Get-TemplateSha256 -Seed 'capture-file'
    } else {
        $ffnProbeCaptureReceipt.captureArtifact.sha256
    }
}
$surrogateReceipt = Invoke-BonsaiToolsJson -Command 'calibration-manifest' -Request $fitReq `
    -BonsaiToolsPath $BonsaiToolsPath -ExpectedToolsSha256 $BonsaiToolsSha256 -PrintRequestOnly:$PrintRequestOnly
if (-not $PrintRequestOnly -and ($surrogateReceipt.ownerDeadlineTick -ne $ownerDeadlineTick -or
    $surrogateReceipt.clockFrequency -ne $tickFrequency)) {
    throw 'The native fitting receipt does not bind the original owner deadline.'
}
if (-not $PrintRequestOnly -and $surrogateReceipt.published) {
    $surrogateReceipt.PSObject.Properties.Remove('artifact')
}

$gateVerification = if ($PrintRequestOnly) {
    [pscustomobject]@{ mode = 'template-gates' }
} else {
    [pscustomobject]@{
        allGatesPassed = $surrogateReceipt.developmentScreen.passed
        f64Gates = $surrogateReceipt.exportedFactorF64DevelopmentScreen
        sourceOrderF32Gates = $surrogateReceipt.sourceOrderF32DevelopmentScreen
    }
}
if (-not $PrintRequestOnly) {
    $stageLedger['fit'] = [ordered]@{
        captureFileSha256 = $fitReq.captureFileSha256
        ownerDeadlineTick = $surrogateReceipt.ownerDeadlineTick
        clockFrequency = $surrogateReceipt.clockFrequency
        published = $surrogateReceipt.published
        artifactSha256 = if ($surrogateReceipt.PSObject.Properties['artifactSha256']) { $surrogateReceipt.artifactSha256 }
        developmentScreen = $surrogateReceipt.developmentScreen
        exportedFactorF64DevelopmentScreen = $surrogateReceipt.exportedFactorF64DevelopmentScreen
        sourceOrderF32DevelopmentScreen = $surrogateReceipt.sourceOrderF32DevelopmentScreen
    }
}

# 5. Optional ffn_patch_probe schema-3 compensated replay hook
$ffnCompensatedReplayReceipt = $null
$ffnReplaySupervision = $null
$wantsCompensatedReplay = (-not [string]::IsNullOrWhiteSpace($FfnProbePath)) -and ($IncludeCompensatedReplay -or $CompactedPlanOutputPath -or -not [string]::IsNullOrWhiteSpace($CompensatedReplayOutputPath) -or $PrintRequestOnly)
if ($wantsCompensatedReplay -and ($PrintRequestOnly -or $gateVerification.allGatesPassed)) {
    $stageName = 'compensated-probe'
    $replayBudget = Assert-WithinBudget -Tracker $tracker -Stage 'ffn-probe-schema3-replay'
    $resolvedReplayOut = if (-not [string]::IsNullOrWhiteSpace($CompensatedReplayOutputPath)) {
        [System.IO.Path]::GetFullPath($CompensatedReplayOutputPath)
    } elseif ($PrintRequestOnly) {
        'C:\External\Captures\ffn-group-omission-schema3-replay.json'
    } else {
        throw '-CompensatedReplayOutputPath is required when -IncludeCompensatedReplay is set.'
    }
    if (-not $PrintRequestOnly -and [string]::IsNullOrWhiteSpace($resolvedSurrogateOut)) {
        throw '-SurrogateOutputPath is required for schema-3 compensated replay.'
    }

    $remMs = [Math]::Min(240000, [int][Math]::Floor($replayBudget.remainingSeconds * 1000))
    $deadlineMs = [Math]::Min($tracker.startedUtc.AddSeconds($BudgetSeconds).ToUnixTimeMilliseconds(), [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() + $remMs)
    $replayReq = $probeReq | ConvertTo-Json -Depth 32 -Compress | ConvertFrom-Json -AsHashtable -Depth 32
    $replayReq.capturePath = $resolvedReplayOut
    $replayReq.patchPath = $resolvedSurrogateOut
    $replayReq.absoluteDeadlineUnixMs = if ($ProbeRequestPath) { [Math]::Min([long]$probeReq.absoluteDeadlineUnixMs, $deadlineMs) } else { $deadlineMs }

    if ($PrintRequestOnly) {
        $ffnCompensatedReplayReceipt = [pscustomobject]@{
            status     = 'dry-run'
            executable = $resolvedProbeExe
            request    = $replayReq
        }
    } else {
        $probeCheck.probe = $replayReq
        $ffnReplaySupervision = Invoke-SupervisedW8Probe -Check $probeCheck -EvidenceDirectory $ReplayEvidenceDirectory -RecoverySha256 $surrogateReceipt.artifactSha256 -LedgerKey 'compensatedProbe'
        $ffnCompensatedReplayReceipt = $ffnReplaySupervision.producerReceipt
        $ffnReplaySupervision.PSObject.Properties.Remove('producerReceipt')
        $stageName = 'check-replay'
        # Independent scalar replay has its own 30-second maximum, not a
        # renewed owner allowance. Reserve that work and terminal cleanup
        # before admitting it; otherwise preserve the completed capture and
        # stop with an incomplete/rejected handoff.
        [void](Assert-WithinBudget -Tracker $tracker -Stage 'check-replay' -RequiredRemainingSeconds 45)
        $replayCheck = Invoke-BonsaiToolsJson -Command 'calibration-manifest' -BonsaiToolsPath $BonsaiToolsPath -ExpectedToolsSha256 $BonsaiToolsSha256 -Request ([ordered]@{
            schemaVersion = 1
            operation = 'check-replay'
            manifestPath = $manifestPath
            manifestSha256 = $manifestDigest
            capturePath = $resolvedReplayOut
            captureFileSha256 = $ffnCompensatedReplayReceipt.captureArtifact.sha256
            uncompensatedCapturePath = $fitCapturePath
            uncompensatedCaptureFileSha256 = $fitReq.captureFileSha256
            selectedSites = @($selectedSites)
            planRepresentation = $planRep
            fitPlanSha256 = $fitPlanDigest
            ownerDeadlineTick = $ownerDeadlineTick
            tickFrequency = $tickFrequency
            recoveryArtifactSha256 = $surrogateReceipt.artifactSha256
            recoveryArtifactPath = $resolvedSurrogateOut
            compactedPlanOutputPath = if ($CompactedPlanOutputPath) { [IO.Path]::GetFullPath($CompactedPlanOutputPath) }
        })
        if ($replayCheck.ownerDeadlineTick -ne $ownerDeadlineTick -or $replayCheck.clockFrequency -ne $tickFrequency) {
            throw 'The native replay receipt does not bind the original owner deadline.'
        }
        $ffnCompensatedReplayReceipt | Add-Member -NotePropertyName verification -NotePropertyValue $replayCheck
        $gateVerification | Add-Member -NotePropertyName replayDevelopmentScreen -NotePropertyValue $replayCheck.developmentScreen
        $gateVerification.allGatesPassed = $gateVerification.allGatesPassed -and $replayCheck.developmentScreen.passed
        $stageLedger['replay'] = [ordered]@{
            developmentScreen = $replayCheck.developmentScreen
            captureFileSha256 = $replayCheck.captureFileSha256
            ownerDeadlineTick = $replayCheck.ownerDeadlineTick
            clockFrequency = $replayCheck.clockFrequency
            compactedPlanSha256 = $replayCheck.compactedPlanSha256
        }
    }
}

$stageName = 'summary'
$powerAfter = Get-HostPowerSnapshot
$powerCheck = Test-PowerEligibility -Snapshots @($powerBefore, $powerAfter)
$finalBudget = Assert-WithinBudget -Tracker $tracker -Stage 'summary'

$summary = [ordered]@{
    schemaVersion        = 1
    kind                 = 'weight-editing-ffn-omission-receipt'
    printRequestOnly     = [bool]$PrintRequestOnly
    planSchemaVersion    = $PlanSchemaVersion
    expectedSelectionInputSha256 = if ($SensitivityInputSha256) { $SensitivityInputSha256 }
    weightRepresentation = $WeightRepresentation
    splitManifest        = $splitManifest
    budget               = $finalBudget
    ownerDeadlineTick    = $ownerDeadlineTick
    clockFrequency       = $tickFrequency
    power                = [ordered]@{
        before      = $powerBefore
        after       = $powerAfter
        eligibility = $powerCheck
    }
    ffnTiming            = $ffnTimingReceipt
    envelopeCheck        = $envelopeCheck
    ffnPlan              = $planReceipt
    calibrationManifest  = $calibrationReceipt
    fitPlan              = $fitPlanReceipt
    ffnProbeCapture      = $ffnProbeCaptureReceipt
    ffnProbeSupervision  = $ffnProbeSupervision
    ffnSurrogate         = $surrogateReceipt
    gateVerification     = $gateVerification
    ffnCompensatedReplay = $ffnCompensatedReplayReceipt
    ffnReplaySupervision = $ffnReplaySupervision
}

$jsonOut = $summary | ConvertTo-Json -Depth 32
Publish-W8Summary -JsonText $jsonOut
$summaryCommitted = $true
$jsonOut
if (-not $PrintRequestOnly -and -not $gateVerification.allGatesPassed -and -not $AllowGateRejection) {
    throw 'Frozen compensation failed its native fit or replay development screen. See the diagnostics in the receipt.'
}
} catch {
    if (-not $PrintRequestOnly -and -not $summaryCommitted -and $SummaryOutputPath -and
        (Test-Path -LiteralPath (Split-Path -LiteralPath ([IO.Path]::GetFullPath($SummaryOutputPath))) -PathType Container) -and
        (-not (Test-Path -LiteralPath $SummaryOutputPath))) {
        $failurePower = Get-HostPowerSnapshot
        $failureSummary = [ordered]@{
            schemaVersion = 1
            kind = 'weight-editing-ffn-omission-receipt'
            status = 'failed'
            failedStage = $stageName
            completedStages = $stageLedger
            manifestSha256 = $CalibrationManifestSha256
            fitPlanSha256 = $FitPlanSha256
            budgetSeconds = $BudgetSeconds
            ownerDeadlineTick = $ownerDeadlineTick
            clockFrequency = $tickFrequency
            elapsedSeconds = [Math]::Max($tracker.stopwatch.Elapsed.TotalSeconds, ([DateTimeOffset]::UtcNow - $tracker.startedUtc).TotalSeconds)
            power = @{ before = $powerBefore; after = $failurePower; eligibility = (Test-PowerEligibility -Snapshots @($powerBefore, $failurePower)) }
            failure = $_.Exception.Message
        }
        Publish-W8Summary -JsonText ($failureSummary | ConvertTo-Json -Depth 16)
    }
    throw
} finally {
    if ($null -ne $toolGuard) {
        $toolGuard.Dispose()
    }
    Remove-PinnedExecutable -PinRecord $probePin
    Remove-PinnedExecutable -PinRecord $pinnedTools
}
