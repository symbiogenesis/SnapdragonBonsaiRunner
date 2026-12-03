#Requires -Version 7.6

<#
.SYNOPSIS
Unified driver for OrcaBand, MultiRankEdit, ReallocateRanks, RefitA, and SpeechLora adapter sweeps.
.DESCRIPTION
Dispatches pure-Rust adapter edits across `adapter-edit`, `lora-diff-audit` (`edit-adapter`,
`reallocate-ranks`, `refit-a`), and `speech-lora`, enforces split-digest and budget bounds,
and automatically verifies published GGUF adapters via `lora-diff-audit verify-adapter`.
.EXAMPLE
./scripts/weight-editing/Invoke-AdapterSweep.ps1 -Mode MultiRankEdit -PrintRequestOnly -LayerMin 20 -LayerMax 47 -DepthGainStart 0.8 -DepthGainEnd 1.2 -DepthGainCurve cosine
#>
[CmdletBinding()]
[OutputType([string])]
param(
    [Parameter(Mandatory)]
    [ValidateSet('OrcaBand', 'MultiRankEdit', 'ReallocateRanks', 'RefitA', 'SpeechLora')]
    [string]$Mode,

    [ValidateSet('inspect', 'create', 'build', 'prune')]
    [string]$Operation = 'create',

    [string]$AdapterPath,
    [string]$OutputPath,
    [string]$ExpectedInputSha256,

    [ValidateRange(1, 1024)]
    [int]$KeepNumerator = 1,
    [ValidateRange(1, 1024)]
    [int]$KeepDenominator = 1,
    [ValidateSet('a', 'b', 'both')]
    [string]$PruneTarget = 'a',

    [int]$LayerMin = -1,
    [int]$LayerMax = -1,
    [hashtable]$FamilyScales,
    [hashtable]$LayerGains,

    [int]$TargetMaxRank = 0,
    [double]$GlobalGain = -1.0,
    [double]$DepthGainStart = -1.0,
    [double]$DepthGainEnd = -1.0,
    [ValidateSet('linear', 'cosine', 'power')]
    [string]$DepthGainCurve = 'linear',
    [double]$DepthGainExponent = -1.0,

    [string]$OrthogonalizeAgainstRankOnePath,
    [ValidateSet('b', 'a', 'both')]
    [string]$OrthogonalizeSide = 'b',
    [string]$OrthogonalizeAgainstAdapterPath,
    [ValidateSet('b', 'a', 'both')]
    [string]$OrthogonalizeAdapterSide = 'b',
    [double]$AlphaEditNullSpaceRidge = -1.0,

    [switch]$PreserveUnmeasured,
    [switch]$RequireSmaller,
    [long]$MaxPayloadBytes = 67108864,
    [ValidateRange(0, 64)]
    [int]$MinRank = 0,
    [ValidateRange(1, 64)]
    [int]$MaxRank = 32,
    [int[]]$CandidateRanks = @(),
    [double]$ThinkingOffPenaltyWeight = 1.0,
    [string]$SiteSensitivitiesPath,

    [ValidateSet('activation-weighted-ridge', 'aligned-lp-fold', 'cans-neuron-scale')]
    [string]$RefitMethod = 'activation-weighted-ridge',
    [double]$RefitRidge = 0.001,
    [double]$TargetSparsity = -1.0,
    [double]$PreserveDistortionBudget = -1.0,
    [string]$RefitTarget = 'blk.31.ffn_down.weight',
    [string]$RefitRowsPath,

    [ValidateSet('tts', 'asr')]
    [string]$SpeechTarget = 'tts',
    [string]$SpeechProfileName = 'speech-lora-candidate',
    [switch]$SparseA,

    [ValidateSet('f16', 'f32')]
    [string]$ExportDtype = 'f16',

    [string[]]$FitPrompts = @(),
    [string[]]$DevelopmentPrompts = @(),
    [string[]]$HeldoutPrompts = @(),
    [string[]]$DiagnosticPromptSha256s = @(),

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

function Get-DeterministicDigest {
    param([string]$Seed)
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($Seed)
    return [System.Convert]::ToHexString([System.Security.Cryptography.SHA256]::HashData($bytes)).ToLowerInvariant()
}

function Read-JsonPath {
    param([string]$Path, [string]$Label)
    $full = [System.IO.Path]::GetFullPath($Path)
    if (-not (Test-Path -LiteralPath $full -PathType Leaf)) {
        throw "$Label file not found: '$full'."
    }
    return (Get-Content -LiteralPath $full -Raw -Encoding UTF8 | ConvertFrom-Json -Depth 64)
}

$tracker = New-BudgetTracker -BudgetSeconds $BudgetSeconds
$powerBefore = Get-HostPowerSnapshot

if ($FitPrompts.Count -gt 0 -or $DevelopmentPrompts.Count -gt 0 -or $HeldoutPrompts.Count -gt 0) {
    $manifest = New-SplitManifest -Fit $FitPrompts -Development $DevelopmentPrompts -Heldout $HeldoutPrompts
    if ($DiagnosticPromptSha256s.Count -eq 0) {
        $DiagnosticPromptSha256s = @($manifest.fit + $manifest.development)
    }
} elseif ($DiagnosticPromptSha256s.Count -gt 0) {
    [void](Test-SplitDisjointness -FitSha256s $DiagnosticPromptSha256s)
} elseif ($PrintRequestOnly) {
    $manifest = New-SplitManifest -Fit @('sweep-fit-prompt') -Development @('sweep-dev-prompt') -Heldout @('sweep-heldout-prompt')
    $DiagnosticPromptSha256s = @($manifest.fit + $manifest.development)
}

if ($KeepNumerator -gt $KeepDenominator) {
    throw "KeepNumerator ($KeepNumerator) cannot exceed KeepDenominator ($KeepDenominator)."
}
if ($LayerMin -ge 0 -and ($LayerMin -ge 64)) { throw "LayerMin must be in 0..63, got $LayerMin." }
if ($LayerMax -ge 0 -and ($LayerMax -ge 64)) { throw "LayerMax must be in 0..63, got $LayerMax." }
if ($LayerMin -ge 0 -and $LayerMax -ge 0 -and $LayerMin -gt $LayerMax) {
    throw "LayerMin ($LayerMin) cannot exceed LayerMax ($LayerMax)."
}

$resolvedAdapterIn = if (-not [string]::IsNullOrWhiteSpace($AdapterPath)) {
    [System.IO.Path]::GetFullPath($AdapterPath)
} elseif ($PrintRequestOnly) {
    'C:\External\Artifacts\source-adapter.gguf'
} else {
    $null
}

$resolvedOutput = if (-not [string]::IsNullOrWhiteSpace($OutputPath)) {
    [System.IO.Path]::GetFullPath($OutputPath)
} elseif ($PrintRequestOnly) {
    "C:\External\Artifacts\sweep-$($Mode.ToLowerInvariant()).gguf"
} else {
    $null
}

$sweepCommand = $null
$sweepRequest = $null
$expectsPublishedGguf = $false
$verifyNpuStrict = $true

switch ($Mode) {
    'OrcaBand' {
        $orcaOp = if ($Operation -in @('inspect', 'create')) { $Operation } else { 'create' }
        if ([string]::IsNullOrWhiteSpace($resolvedAdapterIn)) {
            throw '-AdapterPath is required for Mode OrcaBand.'
        }
        $sweepCommand = 'adapter-edit'
        $sweepRequest = [ordered]@{
            schemaVersion   = 1
            operation       = $orcaOp
            adapterPath     = $resolvedAdapterIn
            keepNumerator   = $KeepNumerator
            keepDenominator = $KeepDenominator
        }
        if ($orcaOp -eq 'create') {
            if ([string]::IsNullOrWhiteSpace($resolvedOutput)) {
                throw '-OutputPath is required for OrcaBand create.'
            }
            $sweepRequest['outputPath'] = $resolvedOutput
            $expectsPublishedGguf = $true
            $verifyNpuStrict = $false
        }
        if ($LayerMin -ge 0) { $sweepRequest['layerMin'] = $LayerMin }
        if ($LayerMax -ge 0) { $sweepRequest['layerMax'] = $LayerMax }
        if ($null -ne $FamilyScales -and $FamilyScales.Count -gt 0) { $sweepRequest['familyScales'] = $FamilyScales }
        if ($null -ne $LayerGains -and $LayerGains.Count -gt 0) {
            $gainsMap = [ordered]@{}
            foreach ($k in ($LayerGains.Keys | Sort-Object { [int]$_ })) { $gainsMap["$k"] = [double]$LayerGains[$k] }
            $sweepRequest['layerGains'] = $gainsMap
        }
    }

    'MultiRankEdit' {
        if ([string]::IsNullOrWhiteSpace($resolvedAdapterIn)) { throw '-AdapterPath is required for Mode MultiRankEdit.' }
        if ([string]::IsNullOrWhiteSpace($resolvedOutput)) { throw '-OutputPath is required for Mode MultiRankEdit.' }
        if ($DiagnosticPromptSha256s.Count -eq 0) {
            throw 'MultiRankEdit requires -DiagnosticPromptSha256s or -FitPrompts/-DevelopmentPrompts.'
        }
        $editConfig = [ordered]@{
            diagnosticPromptSha256s = @($DiagnosticPromptSha256s)
            exportDtype             = $ExportDtype
        }
        if (-not [string]::IsNullOrWhiteSpace($ExpectedInputSha256)) { $editConfig['expectedInputSha256'] = $ExpectedInputSha256 }
        if ($TargetMaxRank -gt 0) { $editConfig['targetMaxRank'] = $TargetMaxRank }
        if ($KeepNumerator -lt $KeepDenominator) {
            $editConfig['pruneKeepNumerator'] = $KeepNumerator
            $editConfig['pruneKeepDenominator'] = $KeepDenominator
            $editConfig['pruneTarget'] = $PruneTarget
        }
        if ($GlobalGain -gt 0.0) { $editConfig['globalGain'] = $GlobalGain }
        if ($null -ne $FamilyScales -and $FamilyScales.Count -gt 0) { $editConfig['familyScales'] = $FamilyScales }
        if ($LayerMin -ge 0) { $editConfig['layerMin'] = $LayerMin }
        if ($LayerMax -ge 0) { $editConfig['layerMax'] = $LayerMax }
        if ($DepthGainStart -ge 0.0 -or $DepthGainEnd -ge 0.0) {
            if ($DepthGainStart -lt 0.0 -or $DepthGainEnd -lt 0.0) {
                throw 'Both -DepthGainStart and -DepthGainEnd must be provided together.'
            }
            $editConfig['depthGainStart'] = $DepthGainStart
            $editConfig['depthGainEnd'] = $DepthGainEnd
            $editConfig['depthGainCurve'] = $DepthGainCurve
            if ($DepthGainCurve -eq 'power') {
                if ($DepthGainExponent -lt 0.25 -or $DepthGainExponent -gt 8.0) {
                    throw '-DepthGainExponent in 0.25..=8.0 is required when DepthGainCurve is power.'
                }
                $editConfig['depthGainExponent'] = $DepthGainExponent
            }
        }
        if ($null -ne $LayerGains -and $LayerGains.Count -gt 0) {
            $gainsMap = [ordered]@{}
            foreach ($k in ($LayerGains.Keys | Sort-Object { [int]$_ })) { $gainsMap["$k"] = [double]$LayerGains[$k] }
            $editConfig['layerGains'] = $gainsMap
        }
        if (-not [string]::IsNullOrWhiteSpace($OrthogonalizeAgainstRankOnePath)) {
            $editConfig['orthogonalizeAgainstRankOnePath'] = [System.IO.Path]::GetFullPath($OrthogonalizeAgainstRankOnePath)
            $editConfig['orthogonalizeSide'] = $OrthogonalizeSide
        }
        if (-not [string]::IsNullOrWhiteSpace($OrthogonalizeAgainstAdapterPath)) {
            $editConfig['orthogonalizeAgainstAdapterPath'] = [System.IO.Path]::GetFullPath($OrthogonalizeAgainstAdapterPath)
            $editConfig['orthogonalizeAdapterSide'] = $OrthogonalizeAdapterSide
        }
        if ($AlphaEditNullSpaceRidge -ge 0.0) {
            $editConfig['alphaEditNullSpaceRidge'] = $AlphaEditNullSpaceRidge
        }

        $sweepCommand = 'lora-diff-audit'
        $sweepRequest = [ordered]@{
            schemaVersion = 1
            operation     = 'edit-adapter'
            adapterPath   = $resolvedAdapterIn
            outputPath    = $resolvedOutput
            editConfig    = $editConfig
        }
        $expectsPublishedGguf = $true
    }

    'ReallocateRanks' {
        if ([string]::IsNullOrWhiteSpace($resolvedAdapterIn)) { throw '-AdapterPath is required for Mode ReallocateRanks.' }
        if ([string]::IsNullOrWhiteSpace($resolvedOutput)) { throw '-OutputPath is required for Mode ReallocateRanks.' }
        if ($DiagnosticPromptSha256s.Count -eq 0) {
            throw 'ReallocateRanks requires -DiagnosticPromptSha256s or -FitPrompts/-DevelopmentPrompts.'
        }
        $sensitivities = if (-not [string]::IsNullOrWhiteSpace($SiteSensitivitiesPath)) {
            @(Read-JsonPath -Path $SiteSensitivitiesPath -Label 'SiteSensitivities')
        } elseif ($PrintRequestOnly) {
            @(
                [ordered]@{
                    target               = 'blk.31.ffn_down.weight'
                    reasoningKlGap       = 0.12
                    thinkingOffKlPenalty = 0.01
                    softmaxFisherWeight  = 1.0
                }
            )
        } else {
            throw '-SiteSensitivitiesPath is required for Mode ReallocateRanks.'
        }

        $reallocConfig = [ordered]@{
            preserveUnmeasured        = [bool]$PreserveUnmeasured
            requireSmaller            = [bool]$RequireSmaller
            maxPayloadBytes           = $MaxPayloadBytes
            minRank                   = $MinRank
            maxRank                   = $MaxRank
            exportDtype               = $ExportDtype
            diagnosticPromptSha256s   = @($DiagnosticPromptSha256s)
            thinkingOffPenaltyWeight  = $ThinkingOffPenaltyWeight
            siteSensitivities         = $sensitivities
        }
        if (-not [string]::IsNullOrWhiteSpace($ExpectedInputSha256)) { $reallocConfig['expectedInputSha256'] = $ExpectedInputSha256 }
        if ($CandidateRanks.Count -gt 0) { $reallocConfig['candidateRanks'] = @($CandidateRanks) }

        $sweepCommand = 'lora-diff-audit'
        $sweepRequest = [ordered]@{
            schemaVersion    = 1
            operation        = 'reallocate-ranks'
            adapterPath      = $resolvedAdapterIn
            outputPath       = $resolvedOutput
            reallocateConfig = $reallocConfig
        }
        $expectsPublishedGguf = $true
    }

    'RefitA' {
        if ([string]::IsNullOrWhiteSpace($resolvedAdapterIn)) { throw '-AdapterPath is required for Mode RefitA.' }
        if ([string]::IsNullOrWhiteSpace($resolvedOutput)) { throw '-OutputPath is required for Mode RefitA.' }
        if ($DiagnosticPromptSha256s.Count -eq 0) {
            throw 'RefitA requires -DiagnosticPromptSha256s or -FitPrompts/-DevelopmentPrompts.'
        }
        $siteEntry = [ordered]@{
            target = $RefitTarget
        }
        if (-not [string]::IsNullOrWhiteSpace($RefitRowsPath)) {
            $siteEntry['rowsPath'] = [System.IO.Path]::GetFullPath($RefitRowsPath)
        } elseif ($PrintRequestOnly) {
            $siteEntry['rowsPath'] = 'C:\External\Captures\ffn-refit-rows.json'
        } else {
            throw '-RefitRowsPath is required for live Mode RefitA.'
        }
        $refitConfig = [ordered]@{
            mode                    = $RefitMethod
            ridge                   = $RefitRidge
            exportDtype             = $ExportDtype
            diagnosticPromptSha256s = @($DiagnosticPromptSha256s)
            sites                   = @($siteEntry)
        }
        if (-not [string]::IsNullOrWhiteSpace($ExpectedInputSha256)) { $refitConfig['expectedInputSha256'] = $ExpectedInputSha256 }
        if ($KeepNumerator -lt $KeepDenominator) {
            $refitConfig['keepNumerator'] = $KeepNumerator
            $refitConfig['keepDenominator'] = $KeepDenominator
        }
        if ($PreserveDistortionBudget -ge 0.0) {
            $refitConfig['preserveDistortionBudget'] = $PreserveDistortionBudget
        }

        $sweepCommand = 'lora-diff-audit'
        $sweepRequest = [ordered]@{
            schemaVersion = 1
            operation     = 'refit-a'
            adapterPath   = $resolvedAdapterIn
            outputPath    = $resolvedOutput
            refitAConfig  = $refitConfig
        }
        $expectsPublishedGguf = $true
    }

    'SpeechLora' {
        $speechOp = if ($Operation -in @('inspect', 'build', 'prune')) { $Operation } else { 'inspect' }
        $sweepCommand = 'speech-lora'
        $sweepRequest = [ordered]@{
            schemaVersion = 1
            operation     = $speechOp
        }
        if ($speechOp -in @('inspect', 'prune')) {
            if (-not [string]::IsNullOrWhiteSpace($resolvedAdapterIn)) {
                $sweepRequest['artifactPath'] = $resolvedAdapterIn
            } elseif ($PrintRequestOnly) {
                $sweepRequest['artifactPath'] = 'C:\External\Artifacts\speech-lora.json'
            } else {
                throw "-AdapterPath is required for SpeechLora $speechOp."
            }
        }
        if ($speechOp -eq 'build') {
            $sweepRequest['target'] = $SpeechTarget
            $sweepRequest['name'] = $SpeechProfileName
            $sweepRequest['patches'] = @{}
            if (-not [string]::IsNullOrWhiteSpace($resolvedOutput)) {
                $sweepRequest['outputPath'] = $resolvedOutput
            }
        } elseif ($speechOp -eq 'prune') {
            if (-not [string]::IsNullOrWhiteSpace($resolvedOutput)) {
                $sweepRequest['outputPath'] = $resolvedOutput
            }
            $sweepRequest['sparseA'] = [bool]$SparseA
            if ($TargetSparsity -ge 0.0) {
                $sweepRequest['targetSparsity'] = $TargetSparsity
            } else {
                $sweepRequest['keepNumerator'] = $KeepNumerator
                $sweepRequest['keepDenominator'] = $KeepDenominator
            }
        }
    }
}

[void](Assert-WithinBudget -Tracker $tracker -Stage "adapter-sweep-$Mode")
$editReceipt = Invoke-BonsaiToolsJson -Command $sweepCommand -Request $sweepRequest `
    -BonsaiToolsPath $BonsaiToolsPath -PrintRequestOnly:$PrintRequestOnly

$verifyReceipt = $null
if ($expectsPublishedGguf) {
    [void](Assert-WithinBudget -Tracker $tracker -Stage 'verify-adapter')
    $verifyPolicy = [ordered]@{
        requireNpuFriendly  = $verifyNpuStrict
        requireNoGroupedSsm = $verifyNpuStrict
    }
    if (-not $PrintRequestOnly -and $null -ne $editReceipt -and $editReceipt.PSObject.Properties['sha256']) {
        $verifyPolicy['expectedSha256'] = $editReceipt.sha256
    }
    $verifyReq = [ordered]@{
        schemaVersion = 1
        operation     = 'verify-adapter'
        adapterPath   = $resolvedOutput
        verifyPolicy  = $verifyPolicy
    }
    $verifyReceipt = Invoke-BonsaiToolsJson -Command 'lora-diff-audit' -Request $verifyReq `
        -BonsaiToolsPath $BonsaiToolsPath -PrintRequestOnly:$PrintRequestOnly
}

$powerAfter = Get-HostPowerSnapshot
$powerCheck = Test-PowerEligibility -Snapshots @($powerBefore, $powerAfter)
$finalBudget = Assert-WithinBudget -Tracker $tracker -Stage 'summary'

$summary = [ordered]@{
    schemaVersion    = 1
    kind             = 'weight-editing-adapter-sweep-receipt'
    mode             = $Mode
    operation        = $sweepRequest.operation
    printRequestOnly = [bool]$PrintRequestOnly
    budget           = $finalBudget
    power            = [ordered]@{
        before      = $powerBefore
        after       = $powerAfter
        eligibility = $powerCheck
    }
    edit             = $editReceipt
    verifyAdapter    = $verifyReceipt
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
