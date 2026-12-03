#Requires -Version 7.6

<#
.SYNOPSIS
End-to-end linear-program weight-patch workflow with split validation, PDLP fitting, optional LoRA folding/A-refit, and verification.
.DESCRIPTION
Validates split disjointness and execution budget, optionally estimates a unit direction
via `bonsai-tools weight-patch direction`, solves the soft-constrained L1 LP via
`bonsai-tools weight-patch fit` (defaulting to preconditioned restarted PDLP with optional
null-space preserve ridge), optionally folds the patch into a multi-rank LoRA (`fold-patch`)
or refits A directly (`refit-a`), verifies published GGUF adapters via `verify-adapter` and
optional `verify-edit-replay`, and emits a concise JSON summary receipt.
.EXAMPLE
./scripts/weight-editing/Invoke-LpWeightPatch.ps1 -PrintRequestOnly -PostFitAction fold-patch
#>
[CmdletBinding()]
[OutputType([string])]
param(
    [string]$SourcePath,
    [string]$RowsPath,
    [string]$DirectionPath,
    [int]$Layer = 31,
    [ValidateSet('pdlp-preconditioned', 'vanilla-pdhg')]
    [string]$SolverMode = 'pdlp-preconditioned',
    [double]$NullSpacePreserveRidge = -1.0,
    [ValidateRange(1e-12, 1000000.0)]
    [double]$Lambda = 1.0,
    [ValidateRange(1e-12, 1000000.0)]
    [double]$TargetPenalty = 10.0,
    [ValidateRange(1e-12, 1000000.0)]
    [double]$PreservePenalty = 10.0,
    [ValidateRange(1e-12, 1000000.0)]
    [double]$Delta = 1.0,
    [ValidateRange(0.0, 1000000.0)]
    [double]$Epsilon = 0.01,
    [ValidateRange(1, 20000)]
    [int]$MaxIterations = 10000,
    [ValidateRange(1e-8, 0.01)]
    [double]$RelativeGapTolerance = 0.0001,
    [ValidateRange(1, 30000)]
    [int]$TimeBudgetMilliseconds = 5000,
    [string]$PatchOutputPath,
    [ValidateSet('none', 'fold-patch', 'refit-a')]
    [string]$PostFitAction = 'none',
    [string]$AdapterPath,
    [string]$ExpectedInputSha256,
    [string]$AdapterOutputPath,
    [ValidateSet('append', 'fold-svd')]
    [string]$FoldMode = 'fold-svd',
    [ValidateRange(1, 64)]
    [int]$TargetMaxRank = 16,
    [ValidateSet('f16', 'f32')]
    [string]$ExportDtype = 'f16',
    [double]$PatchScale = 1.0,
    [double]$RefitRidge = 0.001,
    [ValidateSet('activation-weighted-ridge', 'aligned-lp-fold', 'cans-neuron-scale')]
    [string]$RefitMethod = 'activation-weighted-ridge',
    [string[]]$FitPrompts = @(),
    [string[]]$DevelopmentPrompts = @(),
    [string[]]$HeldoutPrompts = @(),
    [string[]]$DiagnosticPromptSha256s = @(),
    [string]$EditReplayConfigPath,
    [switch]$IncludeVerifyEditReplay,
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

function Read-OptionalJsonFile {
    param([string]$Path, [string]$Label)
    if ([string]::IsNullOrWhiteSpace($Path)) { return $null }
    $full = [System.IO.Path]::GetFullPath($Path)
    if (-not (Test-Path -LiteralPath $full -PathType Leaf)) {
        throw "$Label file not found: '$full'."
    }
    return (Get-Content -LiteralPath $full -Raw -Encoding UTF8 | ConvertFrom-Json -Depth 64)
}

function Get-PlaceholderDigest {
    param([string]$Seed)
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($Seed)
    return [System.Convert]::ToHexString([System.Security.Cryptography.SHA256]::HashData($bytes)).ToLowerInvariant()
}

$tracker = New-BudgetTracker -BudgetSeconds $BudgetSeconds
$powerBefore = Get-HostPowerSnapshot

# 1. Validate split disjointness.
$splitManifest = $null
if ($FitPrompts.Count -gt 0 -or $DevelopmentPrompts.Count -gt 0 -or $HeldoutPrompts.Count -gt 0) {
    $splitManifest = New-SplitManifest -Fit $FitPrompts -Development $DevelopmentPrompts -Heldout $HeldoutPrompts
    if ($DiagnosticPromptSha256s.Count -eq 0) {
        $DiagnosticPromptSha256s = @($splitManifest.fit + $splitManifest.development)
    }
} elseif ($DiagnosticPromptSha256s.Count -gt 0) {
    [void](Test-SplitDisjointness -FitSha256s $DiagnosticPromptSha256s)
} elseif ($PrintRequestOnly) {
    $splitManifest = New-SplitManifest -Fit @('template-fit-prompt') -Development @('template-dev-prompt') -Heldout @('template-heldout-prompt')
    $DiagnosticPromptSha256s = @($splitManifest.fit + $splitManifest.development)
}

if ($Layer -lt 0 -or $Layer -ge 64) {
    throw "Layer must be in 0..63, got $Layer."
}

$sourceObj = Read-OptionalJsonFile -Path $SourcePath -Label 'Source'
if ($null -eq $sourceObj) {
    if (-not $PrintRequestOnly) {
        throw '-SourcePath is required when executing live weight-patch fitting.'
    }
    $sourceObj = [ordered]@{
        modelSha256          = Get-PlaceholderDigest -Seed 'model'
        runtimeSha256        = Get-PlaceholderDigest -Seed 'runtime'
        runtimeSourceCommit  = (Get-PlaceholderDigest -Seed 'commit').Substring(0, 40)
        adapterSha256        = $null
        adapterScaleBits     = '00000000'
        weightRepresentation = 'PQ2_0'
        executionProfile     = 'experimental-ffn-cpu-scalar-unfused-v1'
        graphIdentity        = 'template-ffn-probe-graph-v1'
    }
}

$rowsObj = Read-OptionalJsonFile -Path $RowsPath -Label 'Rows'
if ($null -eq $rowsObj) {
    if (-not $PrintRequestOnly) {
        throw '-RowsPath is required when executing live weight-patch fitting.'
    }
    $rowsObj = @(
        [ordered]@{
            sampleId   = 'template-fit-target-0'
            groupId    = 'group-fit-target'
            tokenIndex = 0
            split      = 'fit'
            label      = 'target'
            activation = @()
            residual   = @()
        },
        [ordered]@{
            sampleId   = 'template-fit-preserve-0'
            groupId    = 'group-fit-preserve'
            tokenIndex = 0
            split      = 'fit'
            label      = 'preserve'
            activation = @()
            residual   = @()
        }
    )
} else {
    $fitIds = [System.Collections.Generic.List[string]]::new()
    $holdoutIds = [System.Collections.Generic.List[string]]::new()
    foreach ($row in @($rowsObj)) {
        $key = "$($row.groupId)|$($row.sampleId)"
        if ($row.split -eq 'fit') { $fitIds.Add($key) }
        elseif ($row.split -eq 'holdout') { $holdoutIds.Add($key) }
    }
    if ($fitIds.Count -gt 0 -and $holdoutIds.Count -gt 0) {
        $fitDigests = @($fitIds | ForEach-Object { Get-PlaceholderDigest -Seed $_ })
        $holdDigests = @($holdoutIds | ForEach-Object { Get-PlaceholderDigest -Seed $_ })
        [void](Test-SplitDisjointness -FitSha256s $fitDigests -HeldoutSha256s $holdDigests)
    }
}

$siteObj = [ordered]@{
    tensor      = "blk.$Layer.ffn_down.weight"
    inputBasis  = 'original-ffn-hidden'
    inputWidth  = 17408
    outputWidth = 5120
}

$controlsObj = [ordered]@{
    lambda                 = $Lambda
    targetPenalty          = $TargetPenalty
    preservePenalty        = $PreservePenalty
    delta                  = $Delta
    epsilon                = $Epsilon
    maxIterations          = $MaxIterations
    relativeGapTolerance   = $RelativeGapTolerance
    timeBudgetMilliseconds = $TimeBudgetMilliseconds
    solverMode             = $SolverMode
}
if ($NullSpacePreserveRidge -ge 0.0) {
    $controlsObj['nullSpacePreserveRidge'] = $NullSpacePreserveRidge
}

$directionObj = Read-OptionalJsonFile -Path $DirectionPath -Label 'Direction'
$directionReceipt = $null
$directionVector = $null
$directionSourceSha256 = $null

if ($null -ne $directionObj) {
    $directionVector = $directionObj.direction
    $directionSourceSha256 = $directionObj.directionSourceSha256
} else {
    [void](Assert-WithinBudget -Tracker $tracker -Stage 'weight-patch-direction')
    $dirRequest = [ordered]@{
        operation     = 'direction'
        schemaVersion = 1
        source        = $sourceObj
        site          = $siteObj
        rows          = @($rowsObj)
        controls      = $controlsObj
    }
    $directionReceipt = Invoke-BonsaiToolsJson -Command 'weight-patch' -Request $dirRequest `
        -BonsaiToolsPath $BonsaiToolsPath -PrintRequestOnly:$PrintRequestOnly
    if (-not $PrintRequestOnly) {
        $directionVector = $directionReceipt.direction
        $directionSourceSha256 = $directionReceipt.directionSourceSha256
    } else {
        $directionVector = @()
        $directionSourceSha256 = Get-PlaceholderDigest -Seed 'direction-source'
    }
}

[void](Assert-WithinBudget -Tracker $tracker -Stage 'weight-patch-fit')
$resolvedPatchOut = if (-not [string]::IsNullOrWhiteSpace($PatchOutputPath)) {
    [System.IO.Path]::GetFullPath($PatchOutputPath)
} elseif ($PrintRequestOnly) {
    'C:\External\Artifacts\weight-patch-candidate.json'
} else {
    throw '-PatchOutputPath is required for live weight-patch fit.'
}

$fitRequest = [ordered]@{
    operation             = 'fit'
    schemaVersion         = 1
    source                = $sourceObj
    site                  = $siteObj
    rows                  = @($rowsObj)
    direction             = $directionVector
    directionSourceSha256 = $directionSourceSha256
    controls              = $controlsObj
    outputPath            = $resolvedPatchOut
}

$fitReceipt = Invoke-BonsaiToolsJson -Command 'weight-patch' -Request $fitRequest `
    -BonsaiToolsPath $BonsaiToolsPath -PrintRequestOnly:$PrintRequestOnly

$postFitReceipt = $null
$verifyAdapterReceipt = $null
$verifyEditReplayReceipt = $null

if ($PostFitAction -ne 'none') {
    if ($DiagnosticPromptSha256s.Count -eq 0) {
        throw "PostFitAction '$PostFitAction' requires -DiagnosticPromptSha256s or -FitPrompts/-DevelopmentPrompts."
    }
    $resolvedAdapterIn = if (-not [string]::IsNullOrWhiteSpace($AdapterPath)) {
        [System.IO.Path]::GetFullPath($AdapterPath)
    } elseif ($PrintRequestOnly) {
        'C:\External\Artifacts\daisyrose-parent.gguf'
    } else {
        $null
    }
    $resolvedAdapterOut = if (-not [string]::IsNullOrWhiteSpace($AdapterOutputPath)) {
        [System.IO.Path]::GetFullPath($AdapterOutputPath)
    } elseif ($PrintRequestOnly) {
        "C:\External\Artifacts\adapted-$PostFitAction.gguf"
    } else {
        throw "-AdapterOutputPath is required for PostFitAction '$PostFitAction'."
    }

    [void](Assert-WithinBudget -Tracker $tracker -Stage "lora-diff-audit-$PostFitAction")
    if ($PostFitAction -eq 'fold-patch') {
        $foldCfg = [ordered]@{
            mode                    = $FoldMode
            targetMaxRank           = $TargetMaxRank
            exportDtype             = $ExportDtype
            diagnosticPromptSha256s = @($DiagnosticPromptSha256s)
            patches                 = @(
                [ordered]@{
                    kind       = 'weight-patch-file'
                    patchPath  = $resolvedPatchOut
                    patchScale = $PatchScale
                }
            )
        }
        if (-not [string]::IsNullOrWhiteSpace($ExpectedInputSha256)) {
            $foldCfg['expectedInputSha256'] = $ExpectedInputSha256
        }
        $foldReq = [ordered]@{
            schemaVersion   = 1
            operation       = 'fold-patch'
            adapterPath     = $resolvedAdapterIn
            outputPath      = $resolvedAdapterOut
            foldPatchConfig = $foldCfg
        }
        $postFitReceipt = Invoke-BonsaiToolsJson -Command 'lora-diff-audit' -Request $foldReq `
            -BonsaiToolsPath $BonsaiToolsPath -PrintRequestOnly:$PrintRequestOnly
    } elseif ($PostFitAction -eq 'refit-a') {
        if ([string]::IsNullOrWhiteSpace($resolvedAdapterIn)) {
            throw '-AdapterPath is required for PostFitAction refit-a.'
        }
        $siteEntry = [ordered]@{
            target = $siteObj.tensor
        }
        if (-not [string]::IsNullOrWhiteSpace($RowsPath)) {
            $siteEntry['rowsPath'] = [System.IO.Path]::GetFullPath($RowsPath)
        } else {
            $siteEntry['rows'] = @($rowsObj)
        }
        if ($null -ne $directionVector -and @($directionVector).Count -gt 0) {
            $siteEntry['direction'] = @($directionVector)
        }
        $refitCfg = [ordered]@{
            mode                    = $RefitMethod
            ridge                   = $RefitRidge
            exportDtype             = $ExportDtype
            diagnosticPromptSha256s = @($DiagnosticPromptSha256s)
            sites                   = @($siteEntry)
        }
        if (-not [string]::IsNullOrWhiteSpace($ExpectedInputSha256)) {
            $refitCfg['expectedInputSha256'] = $ExpectedInputSha256
        }
        $refitReq = [ordered]@{
            schemaVersion = 1
            operation     = 'refit-a'
            adapterPath   = $resolvedAdapterIn
            outputPath    = $resolvedAdapterOut
            refitAConfig  = $refitCfg
        }
        $postFitReceipt = Invoke-BonsaiToolsJson -Command 'lora-diff-audit' -Request $refitReq `
            -BonsaiToolsPath $BonsaiToolsPath -PrintRequestOnly:$PrintRequestOnly
    }

    [void](Assert-WithinBudget -Tracker $tracker -Stage 'verify-adapter')
    $verifyPolicy = [ordered]@{
        requireNpuFriendly   = $true
        requireNoGroupedSsm  = $true
    }
    if (-not $PrintRequestOnly -and $null -ne $postFitReceipt -and $postFitReceipt.PSObject.Properties['sha256']) {
        $verifyPolicy['expectedSha256'] = $postFitReceipt.sha256
    }
    $verifyReq = [ordered]@{
        schemaVersion = 1
        operation     = 'verify-adapter'
        adapterPath   = $resolvedAdapterOut
        verifyPolicy  = $verifyPolicy
    }
    $verifyAdapterReceipt = Invoke-BonsaiToolsJson -Command 'lora-diff-audit' -Request $verifyReq `
        -BonsaiToolsPath $BonsaiToolsPath -PrintRequestOnly:$PrintRequestOnly

    if ($IncludeVerifyEditReplay -or -not [string]::IsNullOrWhiteSpace($EditReplayConfigPath)) {
        [void](Assert-WithinBudget -Tracker $tracker -Stage 'verify-edit-replay')
        $editCfg = Read-OptionalJsonFile -Path $EditReplayConfigPath -Label 'EditReplayConfig'
        if ($null -eq $editCfg) {
            $editCfg = [ordered]@{
                diagnosticPromptSha256s = @($DiagnosticPromptSha256s)
                exportDtype             = $ExportDtype
            }
        }
        $candidateSha = if (-not $PrintRequestOnly -and $null -ne $postFitReceipt -and $postFitReceipt.PSObject.Properties['sha256']) {
            $postFitReceipt.sha256
        } else {
            Get-PlaceholderDigest -Seed 'candidate-adapter'
        }
        $candidateBytes = if (-not $PrintRequestOnly -and (Test-Path -LiteralPath $resolvedAdapterOut -PathType Leaf)) {
            (Get-Item -LiteralPath $resolvedAdapterOut).Length
        } else {
            1024
        }
        $replayReq = [ordered]@{
            schemaVersion = 1
            operation     = 'verify-edit-replay'
            baseModel     = 'bonsai-2.5-pq2'
            adapterPath   = if (-not [string]::IsNullOrWhiteSpace($resolvedAdapterIn)) { $resolvedAdapterIn } else { 'C:\External\Artifacts\daisyrose-parent.gguf' }
            editConfig    = $editCfg
            editReplay    = [ordered]@{
                candidatePath   = $resolvedAdapterOut
                candidateSha256 = $candidateSha
                candidateBytes  = $candidateBytes
            }
        }
        $verifyEditReplayReceipt = Invoke-BonsaiToolsJson -Command 'lora-diff-audit' -Request $replayReq `
            -BonsaiToolsPath $BonsaiToolsPath -PrintRequestOnly:$PrintRequestOnly
    }
}

$powerAfter = Get-HostPowerSnapshot
$powerCheck = Test-PowerEligibility -Snapshots @($powerBefore, $powerAfter)
$finalBudget = Assert-WithinBudget -Tracker $tracker -Stage 'summary'

$summary = [ordered]@{
    schemaVersion    = 1
    kind             = 'weight-editing-lp-workflow-receipt'
    printRequestOnly = [bool]$PrintRequestOnly
    solverMode       = $SolverMode
    postFitAction    = $PostFitAction
    splitManifest    = $splitManifest
    budget           = $finalBudget
    power            = [ordered]@{
        before      = $powerBefore
        after       = $powerAfter
        eligibility = $powerCheck
    }
    direction        = $directionReceipt
    fit              = $fitReceipt
    postFit          = $postFitReceipt
    verifyAdapter    = $verifyAdapterReceipt
    verifyEditReplay = $verifyEditReplayReceipt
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
