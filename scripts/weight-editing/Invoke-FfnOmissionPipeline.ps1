#Requires -Version 7.6

<#
.SYNOPSIS
End-to-end W8 structured FFN omission & recovery workflow (`ffn-plan` -> `calibration-manifest` -> `ffn-surrogate` schema 2 -> gate checks).
.DESCRIPTION
Screens the 512 MiB net packed-minus-factor payload envelope using `ffn-plan` (v1 geometry or v2 U2 MCKP),
verifies split disjointness and capture bounds with `calibration-manifest`, runs `ffn-surrogate` schema 2
recovery fitting, and automatically verifies all 3 development-error gates in both F64 and source-order F32.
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

    [ValidateRange(1, 30000)]
    [int]$TimeBudgetMilliseconds = 5000,

    [long]$MaxRecoveryFactorBytes = 41943040,

    [string]$PlanSitesPath,
    [string]$CalibrationPlanRequestPath,
    [string]$SurrogateRequestPath,
    [string]$SurrogateOutputPath,
    [switch]$Require512MiBEnvelope,
    [switch]$AllowGateRejection,

    [string]$SummaryOutputPath,
    [ValidateRange(1, 900)]
    [int]$BudgetSeconds = 300,
    [string]$BonsaiToolsPath,
    [switch]$PrintRequestOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

Import-Module -Name (Join-Path -Path $PSScriptRoot -ChildPath 'WeightEditing.Common.psm1') -Force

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

function Test-FfnSurrogateGateSet {
    param(
        [Parameter(Mandatory)]$Diagnostics,
        [Parameter(Mandatory)][string]$Label
    )

    $fit = $Diagnostics.fit
    $dev = $Diagnostics.development
    $devRelErr = [double]$dev.relativeSquaredError
    $fitRelErr = [double]$fit.relativeSquaredError
    $genGap = $devRelErr - $fitRelErr
    $compErr = [double]$dev.compensatedSquaredError
    $uncompErr = [double]$dev.uncompensatedSquaredError

    $gateTeacherEnergy = ($devRelErr -le 0.1)
    $gateGeneralizationGap = ($genGap -le 0.05)
    $gateBeatsUncompensated = ($compErr -le $uncompErr)

    return [pscustomobject]@{
        arithmetic                 = $Label
        developmentRelativeError   = $devRelErr
        fitRelativeError           = $fitRelErr
        generalizationGap          = $genGap
        compensatedSquaredError    = $compErr
        uncompensatedSquaredError  = $uncompErr
        passesTeacherEnergy10Pct   = $gateTeacherEnergy
        passesGeneralizationGap5pp = $gateGeneralizationGap
        beatsUncompensatedBranch   = $gateBeatsUncompensated
        passed                     = ($gateTeacherEnergy -and $gateGeneralizationGap -and $gateBeatsUncompensated)
    }
}

$tracker = New-BudgetTracker -BudgetSeconds $BudgetSeconds
$powerBefore = Get-HostPowerSnapshot

$sortedGroups = @($OmittedGroups | Sort-Object -Unique)
if ($sortedGroups.Count -lt 1 -or $sortedGroups.Count -gt 16) {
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

# 1. ffn-plan (v1 geometry or v2 U2 MCKP sensitivity)
[void](Assert-WithinBudget -Tracker $tracker -Stage 'ffn-plan')
$planSites = Read-JsonPathOptional -Path $PlanSitesPath -Label 'PlanSites'
$planRequest = $null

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
    $splitManifest = New-SplitManifest -Fit @('u2-fit-0', 'u2-fit-1') -Development @('u2-dev-0') -Heldout @('u2-heldout-0')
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
}

$planReceipt = Invoke-BonsaiToolsJson -Command 'ffn-plan' -Request $planRequest `
    -BonsaiToolsPath $BonsaiToolsPath -PrintRequestOnly:$PrintRequestOnly

$envelopeCheck = $null
if (-not $PrintRequestOnly) {
    $netBytes = [long]$planReceipt.aggregate.netPackedMinusFactorPayloadBytes
    $reaches512 = ($netBytes -ge 536870912L)
    if ($PlanSchemaVersion -eq 1 -and $null -ne $planReceipt.materialTarget) {
        $reaches512 = [bool]$planReceipt.materialTarget.payloadEnvelopeReachesTarget
    }
    $envelopeCheck = [pscustomobject]@{
        targetBytes        = 536870912L
        netPayloadBytes    = $netBytes
        reaches512MiBTarget = $reaches512
    }
    if ($Require512MiBEnvelope -and -not $reaches512) {
        throw "ffn-plan net packed-minus-factor payload ($netBytes bytes) is below the 512 MiB (536870912 byte) material envelope."
    }
}

# 2. calibration-manifest verification
[void](Assert-WithinBudget -Tracker $tracker -Stage 'calibration-manifest')
$calibReq = Read-JsonPathOptional -Path $CalibrationPlanRequestPath -Label 'CalibrationPlanRequest'
if ($null -eq $calibReq) {
    if (-not $PrintRequestOnly) {
        throw '-CalibrationPlanRequestPath is required for live W8 pipeline execution.'
    }
    $calibSource = [ordered]@{
        modelSha256             = Get-TemplateSha256 -Seed 'bonsai-2.5-pq2'
        runtimeSha256           = Get-TemplateSha256 -Seed 'prism-probe'
        runtimeSourceCommit     = (Get-TemplateSha256 -Seed 'prism-commit').Substring(0, 40)
        templateSha256          = Get-TemplateSha256 -Seed 'template'
        tokenizerMetadataSha256 = Get-TemplateSha256 -Seed 'tokenizer'
        adapterSha256           = $null
        adapterScaleBits        = '00000000'
        graphIdentity           = 'template-calibration-graph-v1'
        executionProfile        = 'experimental-ffn-cpu-scalar-unfused-v1'
    }
    $calibReq = [ordered]@{
        schemaVersion       = 1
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
    # Independently check split disjointness across case render/token digests before tool invocation.
    $fitD = @($calibReq.cases | Where-Object { $_.split -eq 'fit' } | ForEach-Object { $_.renderedInputSha256 })
    $devD = @($calibReq.cases | Where-Object { $_.split -eq 'development' } | ForEach-Object { $_.renderedInputSha256 })
    $holdD = @($calibReq.cases | Where-Object { $_.split -eq 'held-out' } | ForEach-Object { $_.renderedInputSha256 })
    [void](Test-SplitDisjointness -FitSha256s $fitD -DevelopmentSha256s $devD -HeldoutSha256s $holdD)
}

$calibrationReceipt = Invoke-BonsaiToolsJson -Command 'calibration-manifest' -Request $calibReq `
    -BonsaiToolsPath $BonsaiToolsPath -PrintRequestOnly:$PrintRequestOnly

# 3. ffn-surrogate schema-2 recovery fit
[void](Assert-WithinBudget -Tracker $tracker -Stage 'ffn-surrogate')
$surrogateReq = Read-JsonPathOptional -Path $SurrogateRequestPath -Label 'SurrogateRequest'
if ($null -eq $surrogateReq) {
    if (-not $PrintRequestOnly) {
        throw '-SurrogateRequestPath is required for live ffn-surrogate schema 2 fitting.'
    }
    $resolvedSurrogateOut = if (-not [string]::IsNullOrWhiteSpace($SurrogateOutputPath)) {
        [System.IO.Path]::GetFullPath($SurrogateOutputPath)
    } else {
        'C:\External\Artifacts\ffn-surrogate-schema2-candidate.json'
    }
    $surrogateReq = [ordered]@{
        schemaVersion    = 2
        source           = [ordered]@{
            modelSha256          = Get-TemplateSha256 -Seed 'bonsai-2.5-pq2'
            runtimeSha256        = Get-TemplateSha256 -Seed 'prism-probe'
            runtimeSourceCommit  = (Get-TemplateSha256 -Seed 'prism-commit').Substring(0, 40)
            adapterSha256        = $null
            adapterScaleBits     = '00000000'
            weightRepresentation = $WeightRepresentation
            executionProfile     = 'experimental-ffn-cpu-scalar-unfused-v1'
            graphIdentity        = 'template-teacher-graph-v1'
        }
        studentExecution = [ordered]@{
            executionProfile  = 'experimental-ffn-group-omission-cpu-scalar-unfused-v1'
            graphIdentity     = 'template-student-omission-graph-v1'
            prefixPolicySha256 = Get-TemplateSha256 -Seed 'prefix-policy'
        }
        captureSha256    = Get-TemplateSha256 -Seed 'capture-packet'
        site             = [ordered]@{
            layer       = $Layer
            inputBasis  = 'original-ffn-normalized-input'
            targetBasis = 'teacher-minus-retained-ffn-branch'
            inputWidth  = 5120
            outputWidth = 5120
        }
        omission         = [ordered]@{
            groupWidth            = 1024
            originalHiddenWidth   = 17408
            omittedGroups         = $sortedGroups
            transform             = 'independent-contiguous-1024-signed-hadamard-v1'
            retainedAdapterPolicy = 'zero-omitted-original-hidden-before-standard-adapter'
            signIdentity          = [ordered]@{
                fullSignsSha256 = Get-TemplateSha256 -Seed 'full-signs'
                downSignOffset  = 11264
                downSignCount   = 17408
            }
        }
        rows             = @()
        controls         = [ordered]@{
            rank                   = $RecoveryRank
            ridge                  = $Ridge
            timeBudgetMilliseconds = $TimeBudgetMilliseconds
        }
        outputPath       = $resolvedSurrogateOut
    }
} elseif (-not [string]::IsNullOrWhiteSpace($SurrogateOutputPath)) {
    $surrogateReq | Add-Member -NotePropertyName 'outputPath' -NotePropertyValue ([System.IO.Path]::GetFullPath($SurrogateOutputPath)) -Force
}

$surrogateReceipt = Invoke-BonsaiToolsJson -Command 'ffn-surrogate' -Request $surrogateReq `
    -BonsaiToolsPath $BonsaiToolsPath -PrintRequestOnly:$PrintRequestOnly

# 4. Automatic verification of the 3 development-error gates in F64 and source-order F32
$gateVerification = $null
if (-not $PrintRequestOnly) {
    $f64Check = Test-FfnSurrogateGateSet -Diagnostics $surrogateReceipt.diagnostics -Label 'exported-factor-f64'
    $f32Check = Test-FfnSurrogateGateSet -Diagnostics $surrogateReceipt.sourceOrderF32Diagnostics -Label 'source-order-f32'
    $toolPassed = ($surrogateReceipt.developmentScreen.passed -eq $true) -and
                  ($surrogateReceipt.exportedFactorF64DevelopmentScreen.passed -eq $true) -and
                  ($surrogateReceipt.sourceOrderF32DevelopmentScreen.passed -eq $true)
    $allPassed = $toolPassed -and $f64Check.passed -and $f32Check.passed

    $gateVerification = [pscustomobject]@{
        allGatesPassed = $allPassed
        toolScreenPassed = $toolPassed
        f64Gates       = $f64Check
        sourceOrderF32Gates = $f32Check
    }

    if (-not $allPassed -and -not $AllowGateRejection) {
        throw "ffn-surrogate schema-2 failed development gates (F64 passed=$($f64Check.passed), F32 passed=$($f32Check.passed), status=$($surrogateReceipt.status))."
    }
} else {
    $gateVerification = [pscustomobject]@{
        mode       = 'template-gates'
        thresholds = [ordered]@{
            maxDevelopmentRelativeSquaredError    = 0.10
            maxGeneralizationGapRelativeSquared   = 0.05
            requireBeatsUncompensatedInF64AndF32  = $true
        }
    }
}

$powerAfter = Get-HostPowerSnapshot
$powerCheck = Test-PowerEligibility -Snapshots @($powerBefore, $powerAfter)
$finalBudget = Assert-WithinBudget -Tracker $tracker -Stage 'summary'

$summary = [ordered]@{
    schemaVersion        = 1
    kind                 = 'weight-editing-ffn-omission-receipt'
    printRequestOnly     = [bool]$PrintRequestOnly
    planSchemaVersion    = $PlanSchemaVersion
    weightRepresentation = $WeightRepresentation
    budget               = $finalBudget
    power                = [ordered]@{
        before      = $powerBefore
        after       = $powerAfter
        eligibility = $powerCheck
    }
    envelopeCheck        = $envelopeCheck
    ffnPlan              = $planReceipt
    calibrationManifest  = $calibrationReceipt
    ffnSurrogate         = $surrogateReceipt
    gateVerification     = $gateVerification
}

$jsonOut = $summary | ConvertTo-Json -Depth 32
if (-not [string]::IsNullOrWhiteSpace($SummaryOutputPath)) {
    $outFull = [System.IO.Path]::GetFullPath($SummaryOutputPath)
    $parentDir = Split-Path -LiteralPath $outFull
    if (-not (Test-Path -LiteralPath $parentDir -PathType Container)) {
        throw "SummaryOutputPath parent directory does not exist: '$parentDir'."
    }
    [System.IO.File]::WriteAllText($outFull, $jsonOut, [System.Text.UTF8Encoding]::new($false))
}
$jsonOut
