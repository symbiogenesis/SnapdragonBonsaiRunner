#Requires -Version 7.6

<#
.SYNOPSIS
End-to-end linear-program weight-patch workflow with optional FFN probe capture, split validation, PDLP fitting, LoRA folding/A-refit, and verification.
.DESCRIPTION
Optionally captures FFN activations via `ffn_patch_probe` (`-FfnProbePath`), validates split disjointness
and execution budget, estimates a unit direction via `bonsai-tools weight-patch direction`, solves the
soft-constrained L1 LP via `bonsai-tools weight-patch fit` (defaulting to preconditioned restarted PDLP
with optional null-space preserve ridge), optionally folds the patch into a multi-rank LoRA (`fold-patch`)
or refits A directly (`refit-a`), verifies published GGUF adapters via `verify-adapter` and optional
`verify-edit-replay`, and emits a concise JSON summary receipt.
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
    [string]$RefitRowsPath,
    [ValidateRange(0, 1024)]
    [int]$KeepNumerator = 0,
    [ValidateRange(0, 1024)]
    [int]$KeepDenominator = 0,
    [ValidateRange(0, 65536)]
    [int]$MaxNonzeroPerRank = 0,
    [double]$PreserveDistortionBudget = -1.0,
    [double]$RefitSign = 0.0,
    [double]$RefitScale = -1.0,

    [string]$FfnProbePath,
    [string]$FfnProbeRequestPath,
    [string]$ModelPath,
    [ValidateSet('Bonsai-2.5-PQ2_0', 'Bonsai-2.5-PTQ1_0')]
    [string]$WeightRepresentation = 'Bonsai-2.5-PQ2_0',
    [string]$RuntimeSourceCommit,
    [string]$ProbeSequencesPath,
    [string]$ProbeCaptureOutputPath,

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
    [string]$ExpectedToolsSha256,
    [switch]$PrintRequestOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

Import-Module -Name (Join-Path -Path $PSScriptRoot -ChildPath 'WeightEditing.Common.psm1') -Force -DisableNameChecking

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

function ConvertTo-WeightPatchRows {
    param([object[]]$RawRows)
    $out = [System.Collections.Generic.List[object]]::new()
    foreach ($row in @($RawRows)) {
        if ($null -eq $row) { continue }
        $mapped = [ordered]@{
            sampleId   = [string]$row.sampleId
            groupId    = [string]$row.groupId
            tokenIndex = [uint32]$row.tokenIndex
            split      = [string]$row.split
            label      = [string]$row.label
            activation = @($row.activation)
        }
        if ($row.PSObject.Properties['residual'] -and $null -ne $row.residual) {
            $mapped['residual'] = @($row.residual)
        }
        $out.Add([pscustomobject]$mapped)
    }
    return ,$out.ToArray()
}

function ConvertTo-RefitRows {
    param([object[]]$RawRows)
    $out = [System.Collections.Generic.List[object]]::new()
    foreach ($row in @($RawRows)) {
        if ($null -eq $row) { continue }
        $rawSplit = [string]$row.split
        if ($rawSplit -iin @('holdout', 'held-out', 'heldout')) {
            throw "Split isolation violation: ConvertTo-RefitRows cannot relabel '$rawSplit' row '$($row.sampleId)' into development; supply dedicated development rows or -RefitRowsPath."
        }
        $mappedSplit = if ($rawSplit -ceq 'development') {
            'development'
        } else {
            'fit'
        }
        $inputVec = if ($row.PSObject.Properties['input'] -and $null -ne $row.input) {
            @($row.input)
        } elseif ($row.PSObject.Properties['activation'] -and $null -ne $row.activation) {
            @($row.activation)
        } else {
            @()
        }
        $mapped = [ordered]@{
            sampleId   = [string]$row.sampleId
            groupId    = [string]$row.groupId
            tokenIndex = [uint32]$row.tokenIndex
            split      = $mappedSplit
        }
        if ($row.PSObject.Properties['label'] -and -not [string]::IsNullOrWhiteSpace([string]$row.label)) {
            $mapped['label'] = [string]$row.label
        }
        $mapped['input'] = $inputVec
        $tgtVec = if ($row.PSObject.Properties['targetOutput'] -and $null -ne $row.targetOutput) {
            @($row.targetOutput)
        } elseif ($row.PSObject.Properties['residual'] -and $null -ne $row.residual -and @($row.residual).Count -gt 0) {
            @($row.residual)
        } else {
            $null
        }
        if ($null -ne $tgtVec) {
            $mapped['targetOutput'] = $tgtVec
        }
        $out.Add([pscustomobject]$mapped)
    }
    return ,$out.ToArray()
}

if ($PostFitAction -in @('fold-patch', 'refit-a') -and ($IncludeVerifyEditReplay -or -not [string]::IsNullOrWhiteSpace($EditReplayConfigPath))) {
    throw "-IncludeVerifyEditReplay and -EditReplayConfigPath are not supported with PostFitAction '$PostFitAction' (verify-edit-replay only replays edit-adapter editConfig; use verify-adapter for fold-patch/refit-a)."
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

if (($KeepNumerator -gt 0) -xor ($KeepDenominator -gt 0)) {
    throw '-KeepNumerator and -KeepDenominator must be supplied together.'
}
if ($KeepNumerator -gt 0 -and ($KeepNumerator -gt $KeepDenominator -or $KeepDenominator -gt 1024)) {
    throw "KeepNumerator/KeepDenominator must satisfy 1 <= num <= den <= 1024, got $KeepNumerator/$KeepDenominator."
}

$pinState = @{ tools = $null; probe = $null }
function Get-EffectiveLpTools {
    if ($PrintRequestOnly) {
        return [pscustomobject]@{ PinnedPath = $BonsaiToolsPath; Sha256 = $ExpectedToolsSha256 }
    }
    if ($null -eq $pinState.tools) {
        $pinState.tools = Resolve-PinnedBonsaiToolsExe -BonsaiToolsPath $BonsaiToolsPath -ExpectedSha256 $ExpectedToolsSha256
    }
    return $pinState.tools
}

$ffnProbeReceipt = $null
$probeCaptureObj = $null
$directionReceipt = $null
$fitReceipt = $null
$postFitReceipt = $null
$verifyAdapterReceipt = $null
$verifyEditReplayReceipt = $null

try {
# 1b. Optional ffn_patch_probe capture hook
if (-not [string]::IsNullOrWhiteSpace($FfnProbePath)) {
    $budgetSnap = Assert-WithinBudget -Tracker $tracker -Stage 'ffn-patch-probe'
    $resolvedProbeExe = [System.IO.Path]::GetFullPath($FfnProbePath)
    if (-not $PrintRequestOnly -and -not (Test-Path -LiteralPath $resolvedProbeExe -PathType Leaf)) {
        throw "FfnProbePath executable not found: '$resolvedProbeExe'."
    }

    $probeReq = Read-OptionalJsonFile -Path $FfnProbeRequestPath -Label 'FfnProbeRequest'
    if ($null -eq $probeReq) {
        $resolvedModel = if (-not [string]::IsNullOrWhiteSpace($ModelPath)) {
            $mFull = [System.IO.Path]::GetFullPath($ModelPath)
            if (-not $PrintRequestOnly -and -not (Test-Path -LiteralPath $mFull -PathType Leaf)) {
                throw "ModelPath not found for ffn_patch_probe: '$mFull'."
            }
            $mFull
        } elseif ($PrintRequestOnly) {
            'C:\External\Models\Ternary-Bonsai-2.5-27B-PQ2_0.gguf'
        } else {
            throw '-ModelPath (or -FfnProbeRequestPath) is required when -FfnProbePath is set.'
        }

        $resolvedCommit = if (-not [string]::IsNullOrWhiteSpace($RuntimeSourceCommit)) {
            $c = $RuntimeSourceCommit.ToLowerInvariant()
            if ($c -cnotmatch '^[0-9a-f]{40}$') {
                throw "RuntimeSourceCommit must be 40 lowercase hex chars, got '$RuntimeSourceCommit'."
            }
            $c
        } elseif ($PrintRequestOnly) {
            (Get-PlaceholderDigest -Seed 'prism-commit').Substring(0, 40)
        } else {
            throw '-RuntimeSourceCommit (or -FfnProbeRequestPath) is required when -FfnProbePath is set.'
        }

        $resolvedCaptureOut = if (-not [string]::IsNullOrWhiteSpace($ProbeCaptureOutputPath)) {
            [System.IO.Path]::GetFullPath($ProbeCaptureOutputPath)
        } elseif ($PrintRequestOnly) {
            'C:\External\Captures\ffn-probe-hidden-patch.json'
        } else {
            throw '-ProbeCaptureOutputPath (or -FfnProbeRequestPath) is required when -FfnProbePath is set.'
        }

        $sequences = if (-not [string]::IsNullOrWhiteSpace($ProbeSequencesPath)) {
            @(Read-OptionalJsonFile -Path $ProbeSequencesPath -Label 'ProbeSequences')
        } elseif ($PrintRequestOnly) {
            @(
                [ordered]@{
                    sampleId            = 'template-fit-target-0'
                    groupId             = 'group-fit-target'
                    split               = 'fit'
                    label               = 'target'
                    tokenIds            = @(1, 2, 3, 4)
                    captureTokenIndices = @(3)
                },
                [ordered]@{
                    sampleId            = 'template-fit-preserve-0'
                    groupId             = 'group-fit-preserve'
                    split               = 'fit'
                    label               = 'preserve'
                    tokenIds            = @(5, 6, 7, 8)
                    captureTokenIndices = @(3)
                }
            )
        } else {
            throw '-ProbeSequencesPath (or -FfnProbeRequestPath) is required when -FfnProbePath is set.'
        }

        $remMs = [Math]::Max(1000, [Math]::Min(240000, [int][Math]::Floor($budgetSnap.remainingSeconds * 1000)))
        $deadlineUnixMs = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() + $remMs
        $probeReq = [ordered]@{
            schemaVersion          = 1
            captureKind            = 'hidden-patch'
            modelPath              = $resolvedModel
            adapterPath            = $null
            adapterScaleBits       = '00000000'
            weightRepresentation   = $WeightRepresentation
            layer                  = $Layer
            runtimeSourceCommit    = $resolvedCommit
            absoluteDeadlineUnixMs = $deadlineUnixMs
            capturePath            = $resolvedCaptureOut
            sequences              = $sequences
        }
    }

    if ($PrintRequestOnly) {
        $ffnProbeReceipt = [pscustomobject]@{
            status     = 'dry-run'
            executable = $resolvedProbeExe
            request    = $probeReq
        }
    } else {
        $probeExeToRun = if (Test-MutableCargoTargetPath -Path $resolvedProbeExe) {
            $pinState.probe = Protect-RevisionExecutable -ExecutablePath $resolvedProbeExe
            $pinState.probe.PinnedPath
        } else {
            $resolvedProbeExe
        }
        $probeReqJson = $probeReq | ConvertTo-Json -Depth 32 -Compress
        $tempProbeReqPath = Join-Path -Path ([System.IO.Path]::GetTempPath()) -ChildPath ("ffn_probe_req_" + [Guid]::NewGuid().ToString('N') + ".json")
        [System.IO.File]::WriteAllText($tempProbeReqPath, $probeReqJson, [System.Text.UTF8Encoding]::new($false))
        try {
            $probeStdout = & $probeExeToRun $tempProbeReqPath
            if ($LASTEXITCODE -ne 0) {
                throw "ffn_patch_probe exited with code $LASTEXITCODE."
            }
            $probeOutText = ($probeStdout -join "`n").Trim()
            $ffnProbeReceipt = if (-not [string]::IsNullOrWhiteSpace($probeOutText)) {
                $probeOutText | ConvertFrom-Json -Depth 32
            } else {
                [pscustomobject]@{ status = 'completed'; capturePath = $probeReq.capturePath }
            }
        } finally {
            Remove-Item -LiteralPath $tempProbeReqPath -Force -ErrorAction SilentlyContinue
        }
        $probeCaptureObj = Read-OptionalJsonFile -Path ([string]$probeReq.capturePath) -Label 'FfnProbeCapture'
    }
}

$sourceObj = Read-OptionalJsonFile -Path $SourcePath -Label 'Source'
$rawRowsInput = if (-not [string]::IsNullOrWhiteSpace($RowsPath)) {
    Read-OptionalJsonFile -Path $RowsPath -Label 'Rows'
} elseif ($null -ne $probeCaptureObj) {
    $probeCaptureObj
} else {
    $null
}

$rawRowsList = $null
if ($null -ne $rawRowsInput) {
    if ($rawRowsInput -isnot [System.Array] -and $rawRowsInput.PSObject.Properties['rows']) {
        if ($null -eq $sourceObj -and $rawRowsInput.PSObject.Properties['source'] -and $null -ne $rawRowsInput.source) {
            $sourceObj = $rawRowsInput.source
        }
        $rawRowsList = @($rawRowsInput.rows)
    } else {
        $rawRowsList = @($rawRowsInput)
    }
}

if ($null -eq $sourceObj) {
    if (-not $PrintRequestOnly) {
        throw '-SourcePath (or capture packet with source via -RowsPath / -FfnProbePath) is required when executing live weight-patch fitting.'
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

$rowsObj = $null
if ($null -eq $rawRowsList) {
    if (-not $PrintRequestOnly) {
        throw '-RowsPath (or -FfnProbePath capture) is required when executing live weight-patch fitting.'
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
    $rowsObj = ConvertTo-WeightPatchRows -RawRows $rawRowsList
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
    $directionVector = if ($directionObj -is [System.Array]) { @($directionObj) } else { $directionObj.direction }
    $directionSourceSha256 = if ($directionObj -is [System.Array]) { $null } else { $directionObj.directionSourceSha256 }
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
    $toolsPin = Get-EffectiveLpTools
    $directionReceipt = Invoke-BonsaiToolsJson -Command 'weight-patch' -Request $dirRequest `
        -BonsaiToolsPath $toolsPin.PinnedPath -ExpectedToolsSha256 $toolsPin.Sha256 -PrintRequestOnly:$PrintRequestOnly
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

$toolsPin = Get-EffectiveLpTools
$fitReceipt = Invoke-BonsaiToolsJson -Command 'weight-patch' -Request $fitRequest `
    -BonsaiToolsPath $toolsPin.PinnedPath -ExpectedToolsSha256 $toolsPin.Sha256 -PrintRequestOnly:$PrintRequestOnly

$fitPublished = $PrintRequestOnly -or ($null -ne $fitReceipt -and $fitReceipt.PSObject.Properties['published'] -and $fitReceipt.published -eq $true)

if ($PostFitAction -ne 'none' -and $fitPublished) {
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
        $toolsPin = Get-EffectiveLpTools
        $postFitReceipt = Invoke-BonsaiToolsJson -Command 'lora-diff-audit' -Request $foldReq `
            -BonsaiToolsPath $toolsPin.PinnedPath -ExpectedToolsSha256 $toolsPin.Sha256 -PrintRequestOnly:$PrintRequestOnly
    } elseif ($PostFitAction -eq 'refit-a') {
        if ([string]::IsNullOrWhiteSpace($resolvedAdapterIn)) {
            throw '-AdapterPath is required for PostFitAction refit-a.'
        }
        $siteEntry = [ordered]@{
            target = $siteObj.tensor
        }
        if (-not [string]::IsNullOrWhiteSpace($RefitRowsPath)) {
            $resolvedRefitRows = [System.IO.Path]::GetFullPath($RefitRowsPath)
            if (-not $PrintRequestOnly -and -not (Test-Path -LiteralPath $resolvedRefitRows -PathType Leaf)) {
                throw "RefitRowsPath file not found: '$resolvedRefitRows'."
            }
            $siteEntry['rowsPath'] = $resolvedRefitRows
        } else {
            $mappedRefitRows = if ($null -ne $rawRowsList) {
                ConvertTo-RefitRows -RawRows $rawRowsList
            } else {
                # Dry-run RefitRow template (3 rows: >=2 fit with target & preserve + >=1 development)
                @(
                    [ordered]@{
                        sampleId     = 'template-fit-target-0'
                        groupId      = 'group-fit-target'
                        tokenIndex   = 0
                        split        = 'fit'
                        label        = 'target'
                        input        = @()
                        targetOutput = @()
                    },
                    [ordered]@{
                        sampleId     = 'template-fit-preserve-0'
                        groupId      = 'group-fit-preserve'
                        tokenIndex   = 0
                        split        = 'fit'
                        label        = 'preserve'
                        input        = @()
                        targetOutput = @()
                    },
                    [ordered]@{
                        sampleId     = 'template-dev-target-0'
                        groupId      = 'group-dev-target'
                        tokenIndex   = 0
                        split        = 'development'
                        label        = 'target'
                        input        = @()
                        targetOutput = @()
                    }
                )
            }
            if (-not $PrintRequestOnly) {
                $fitCount = @($mappedRefitRows | Where-Object { $_.split -ceq 'fit' }).Count
                $devCount = @($mappedRefitRows | Where-Object { $_.split -ceq 'development' }).Count
                if ($mappedRefitRows.Count -lt 3 -or $fitCount -lt 2 -or $devCount -lt 1) {
                    throw "PostFitAction refit-a requires >= 3 RefitRows (>= 2 fit, >= 1 development); got total=$($mappedRefitRows.Count), fit=$fitCount, development=$devCount. Supply -RefitRowsPath or include development rows."
                }
            }
            $siteEntry['rows'] = @($mappedRefitRows)
        }

        # Only aligned-lp-fold takes direction from the direction/fit flow; omit for other refit-a methods.
        if ($RefitMethod -ceq 'aligned-lp-fold') {
            if ($null -ne $directionVector -and @($directionVector).Count -gt 0) {
                $siteEntry['direction'] = @($directionVector)
            } elseif (-not $PrintRequestOnly) {
                throw 'aligned-lp-fold requires a unit direction vector.'
            }
            if ($RefitSign -eq 1.0 -or $RefitSign -eq -1.0) {
                $siteEntry['sign'] = $RefitSign
            }
            if ($RefitScale -gt 0.0) {
                $siteEntry['scale'] = $RefitScale
            }
        }

        $refitCfg = [ordered]@{
            mode                    = $RefitMethod
            exportDtype             = $ExportDtype
            diagnosticPromptSha256s = @($DiagnosticPromptSha256s)
            sites                   = @($siteEntry)
        }
        if ($RefitMethod -in @('activation-weighted-ridge', 'cans-neuron-scale')) {
            $refitCfg['ridge'] = $RefitRidge
        }
        if ($KeepNumerator -gt 0 -and $KeepDenominator -gt 0) {
            $refitCfg['keepNumerator'] = $KeepNumerator
            $refitCfg['keepDenominator'] = $KeepDenominator
        }
        if ($MaxNonzeroPerRank -gt 0) {
            $refitCfg['maxNonzeroPerRank'] = $MaxNonzeroPerRank
        }
        if ($RefitMethod -ceq 'activation-weighted-ridge' -and $KeepNumerator -eq 0 -and $MaxNonzeroPerRank -eq 0) {
            $refitCfg['keepNumerator'] = 1
            $refitCfg['keepDenominator'] = 2
        }
        if ($RefitMethod -ceq 'cans-neuron-scale' -and $PreserveDistortionBudget -ge 0.0) {
            $refitCfg['preserveDistortionBudget'] = $PreserveDistortionBudget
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
        $toolsPin = Get-EffectiveLpTools
        $postFitReceipt = Invoke-BonsaiToolsJson -Command 'lora-diff-audit' -Request $refitReq `
            -BonsaiToolsPath $toolsPin.PinnedPath -ExpectedToolsSha256 $toolsPin.Sha256 -PrintRequestOnly:$PrintRequestOnly
    }

    $postFitPublished = $PrintRequestOnly -or ($null -ne $postFitReceipt -and $postFitReceipt.PSObject.Properties['published'] -and $postFitReceipt.published -eq $true)
    if ($postFitPublished) {
        [void](Assert-WithinBudget -Tracker $tracker -Stage 'verify-adapter')
        $verifyPolicy = [ordered]@{
            requireNpuFriendly  = $true
            requireNoGroupedSsm = $true
        }
        if (-not $PrintRequestOnly -and $null -ne $postFitReceipt) {
            $expectedSha = if ($postFitReceipt.PSObject.Properties['sha256'] -and -not [string]::IsNullOrWhiteSpace([string]$postFitReceipt.sha256)) {
                [string]$postFitReceipt.sha256
            } elseif ($postFitReceipt.PSObject.Properties['candidateSha256'] -and -not [string]::IsNullOrWhiteSpace([string]$postFitReceipt.candidateSha256)) {
                [string]$postFitReceipt.candidateSha256
            } else {
                $null
            }
            if ($null -ne $expectedSha) {
                $verifyPolicy['expectedSha256'] = $expectedSha
            }
        }
        $verifyReq = [ordered]@{
            schemaVersion = 1
            operation     = 'verify-adapter'
            adapterPath   = $resolvedAdapterOut
            verifyPolicy  = $verifyPolicy
        }
        $toolsPin = Get-EffectiveLpTools
        $verifyAdapterReceipt = Invoke-BonsaiToolsJson -Command 'lora-diff-audit' -Request $verifyReq `
            -BonsaiToolsPath $toolsPin.PinnedPath -ExpectedToolsSha256 $toolsPin.Sha256 -PrintRequestOnly:$PrintRequestOnly
    }
}
} finally {
    Remove-PinnedExecutable -PinRecord $pinState.probe
    Remove-PinnedExecutable -PinRecord $pinState.tools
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
    ffnProbe         = $ffnProbeReceipt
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
