#Requires -Version 7.6

<#
.SYNOPSIS
Unified driver for OrcaBand, MultiRankEdit, ReallocateRanks, RefitA, and SpeechLora adapter sweeps.
.DESCRIPTION
Dispatches pure-Rust adapter edits across `adapter-edit`, `lora-diff-audit` (`edit-adapter`,
`reallocate-ranks`, `refit-a`), and `speech-lora` (`inspect`, `build`, `prune`, `inspect-gguf`,
`diff-extract`), optionally runs `swift_model_check site-sensitivity` for `ReallocateRanks`,
enforces split-digest and budget bounds, and verifies published GGUF adapters via `lora-diff-audit verify-adapter`.
.EXAMPLE
./scripts/weight-editing/Invoke-AdapterSweep.ps1 -Mode MultiRankEdit -PrintRequestOnly -LayerMin 20 -LayerMax 47 -DepthGainStart 0.8 -DepthGainEnd 1.2 -DepthGainCurve cosine
#>
[CmdletBinding()]
[OutputType([string])]
param(
    [Parameter(Mandatory)]
    [ValidateSet('OrcaBand', 'MultiRankEdit', 'ReallocateRanks', 'RefitA', 'SpeechLora')]
    [string]$Mode,

    [ValidateSet('inspect', 'create', 'build', 'prune', 'inspect-gguf', 'diff-extract')]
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
    [string]$SiteSensitivityCaptureSha256,

    [string]$SwiftModelCheckPath,
    [string]$ModelPath,
    [string]$SiteSensitivityOutputPath,
    [string[]]$ExcludeSites = @(),
    [ValidateSet('auto', 'scalar', 'neon')]
    [string]$Backend = 'auto',
    [ValidateRange(0, 18)]
    [int]$RowWorkers = 0,
    [int[]]$Tokens = @(1, 2, 3, 4),
    [string]$TokensPath,
    [double]$AdapterScale = 1.0,
    [string[]]$SwiftModelCheckArgs = @(),

    [ValidateSet('activation-weighted-ridge', 'aligned-lp-fold', 'cans-neuron-scale')]
    [string]$RefitMethod = 'activation-weighted-ridge',
    [double]$RefitRidge = 0.001,
    [double]$TargetSparsity = -1.0,
    [double]$PreserveDistortionBudget = -1.0,
    [string]$RefitTarget = 'blk.31.ffn_down.weight',
    [string]$RefitRowsPath,
    [string]$RefitCaptureReceiptPath,
    [string]$RefitCaptureReceiptSha256,
    [string]$RefitProducerRequestPath,
    [string]$RefitProducerRequestSha256,
    [ValidateRange(0, 65536)]
    [int]$MaxNonzeroPerRank = 0,
    [string]$DirectionPath,
    [double[]]$DirectionVector = @(),
    [double]$RefitSign = 0.0,
    [double]$RefitScale = -1.0,

    [ValidateSet('tts', 'asr')]
    [string]$SpeechTarget = 'tts',
    [string]$SpeechProfileName = 'speech-lora-candidate',
    [string]$PatchesPath,
    [string]$BaseGgufPath,
    [string]$TunedGgufPath,
    [ValidateRange(1, 256)]
    [int]$Rank = 16,
    [string[]]$SiteFilter = @(),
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
    [string]$ExpectedToolsSha256,
    [switch]$PrintRequestOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

Import-Module -Name (Join-Path -Path $PSScriptRoot -ChildPath 'WeightEditing.Common.psm1') -Force -DisableNameChecking

function Read-JsonPath {
    param([string]$Path, [string]$Label)
    $full = [System.IO.Path]::GetFullPath($Path)
    if (-not (Test-Path -LiteralPath $full -PathType Leaf)) {
        throw "$Label file not found: '$full'."
    }
    return (Get-Content -LiteralPath $full -Raw -Encoding UTF8 | ConvertFrom-Json -Depth 64)
}

function Resolve-ExistingLeafPath {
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

function Resolve-SiteSensitivityTokens {
    param(
        [string]$Path,
        [int[]]$FallbackTokens,
        [switch]$AllowPlaceholder
    )
    if ([string]::IsNullOrWhiteSpace($Path)) {
        $validated = [System.Collections.Generic.List[string]]::new()
        foreach ($tok in @($FallbackTokens)) {
            if ($tok -lt 0) {
                throw "Tokens must be non-negative u32 integers, got '$tok'."
            }
            $validated.Add([string]([uint32]$tok))
        }
        if ($validated.Count -eq 0) {
            throw 'At least one token ID is required for site-sensitivity.'
        }
        return ($validated -join ',')
    }
    $full = [System.IO.Path]::GetFullPath($Path)
    if (-not (Test-Path -LiteralPath $full -PathType Leaf)) {
        if ($AllowPlaceholder) {
            return (Resolve-SiteSensitivityTokens -Path '' -FallbackTokens $FallbackTokens)
        }
        throw "TokensPath file not found: '$full'."
    }
    $rawText = (Get-Content -LiteralPath $full -Raw -Encoding UTF8).Trim()
    if ([string]::IsNullOrWhiteSpace($rawText)) {
        throw "TokensPath '$full' is empty."
    }
    $items = if ($rawText.StartsWith('[')) {
        $parsed = $rawText | ConvertFrom-Json -Depth 16
        if (-not ($parsed -is [System.Array])) {
            throw "TokensPath '$full' JSON must be an integer array."
        }
        @($parsed)
    } else {
        @($rawText -split '[,\s]+' | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
    }
    if ($items.Count -eq 0) {
        throw "TokensPath '$full' contains zero token IDs."
    }
    $validated = [System.Collections.Generic.List[string]]::new()
    foreach ($item in $items) {
        if ($item -is [bool] -or $item -is [double] -or $item -is [decimal] -or $item -is [float]) {
            throw "TokensPath '$full' contains non-integer token '$item'."
        }
        $parsedU32 = [uint32]0
        if (-not [uint32]::TryParse([string]$item, [System.Globalization.NumberStyles]::None, [System.Globalization.CultureInfo]::InvariantCulture, [ref]$parsedU32)) {
            throw "TokensPath '$full' contains invalid u32 token '$item'."
        }
        $validated.Add([string]$parsedU32)
    }
    return ($validated -join ',')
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
    if ($Mode -eq 'SpeechLora') {
        "C:\External\Artifacts\speech-lora-$Operation.json"
    } else {
        "C:\External\Artifacts\sweep-$($Mode.ToLowerInvariant()).gguf"
    }
} else {
    $null
}

$sweepCommand = $null
$sweepRequest = $null
$siteSensitivityReceipt = $null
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
        $sensitivities = $null
        $sensitivityCapture = $null
        $sensitivityCapturePin = $null
        if ($SiteSensitivityCaptureSha256) {
            if (-not $SiteSensitivitiesPath -or -not $ExpectedInputSha256 -or $SwiftModelCheckPath) {
                throw 'Pinned site sensitivity requires an existing -SiteSensitivitiesPath and -ExpectedInputSha256, without a new collector invocation.'
            }
            $sensitivityCapturePin = [ordered]@{
                path = Resolve-ExistingLeafPath -Path $SiteSensitivitiesPath -Label 'SiteSensitivitiesPath' -AllowPlaceholder:$PrintRequestOnly
                expectedSha256 = $SiteSensitivityCaptureSha256
            }
        }
        if (-not [string]::IsNullOrWhiteSpace($SwiftModelCheckPath)) {
            [void](Assert-WithinBudget -Tracker $tracker -Stage 'swift-model-check-site-sensitivity')
            $resolvedSmc = Resolve-ExistingLeafPath -Path $SwiftModelCheckPath -Label 'SwiftModelCheckPath' `
                -TemplateDefault 'C:\External\Tools\swift_model_check.exe' -AllowPlaceholder:$PrintRequestOnly
            $resolvedModel = Resolve-ExistingLeafPath -Path $ModelPath -Label 'ModelPath' `
                -TemplateDefault 'C:\External\Models\Ternary-Bonsai-2.5-27B-PQ2_0.gguf' -AllowPlaceholder:$PrintRequestOnly

            $tempSensCreated = $false
            $sensitivityOut = if (-not [string]::IsNullOrWhiteSpace($SiteSensitivityOutputPath)) {
                [System.IO.Path]::GetFullPath($SiteSensitivityOutputPath)
            } elseif (-not [string]::IsNullOrWhiteSpace($SiteSensitivitiesPath)) {
                [System.IO.Path]::GetFullPath($SiteSensitivitiesPath)
            } elseif ($PrintRequestOnly) {
                'C:\External\Captures\site-sensitivity.json'
            } else {
                $tempSensCreated = $true
                Join-Path -Path ([System.IO.Path]::GetTempPath()) -ChildPath ("site_sens_" + [Guid]::NewGuid().ToString('N') + ".json")
            }

            $smcArgs = if ($SwiftModelCheckArgs.Count -gt 0) {
                @($SwiftModelCheckArgs)
            } else {
                $argList = [System.Collections.Generic.List[string]]::new()
                $argList.Add('--bonsai-2-5')
                $argList.Add('pq2')
                if ($RowWorkers -gt 0) {
                    $argList.Add('--row-workers')
                    $argList.Add("$RowWorkers")
                }
                $argList.Add('--multi-rank-adapter')
                $argList.Add("${resolvedAdapterIn}:${AdapterScale}")
                foreach ($exSite in $ExcludeSites) {
                    if (-not [string]::IsNullOrWhiteSpace($exSite)) {
                        $argList.Add('--multi-rank-adapter-exclude-site')
                        $argList.Add($exSite)
                    }
                }
                $argList.Add('site-sensitivity')
                $argList.Add($resolvedModel)
                $argList.Add($Backend)
                $argList.Add($sensitivityOut)
                $argList.Add((Resolve-SiteSensitivityTokens -Path $TokensPath -FallbackTokens $Tokens -AllowPlaceholder:$PrintRequestOnly))
                $argList.ToArray()
            }

            if ($PrintRequestOnly) {
                $siteSensitivityReceipt = [pscustomobject]@{
                    status     = 'dry-run'
                    executable = $resolvedSmc
                    arguments  = @($smcArgs)
                    outputPath = $sensitivityOut
                }
            } else {
                $smcPin = $null
                try {
                    $smcExe = if (Test-MutableCargoTargetPath -Path $resolvedSmc) {
                        $smcPin = Protect-RevisionExecutable -ExecutablePath $resolvedSmc
                        $smcPin.PinnedPath
                    } else {
                        $resolvedSmc
                    }
                    $smcStdout = & $smcExe @smcArgs
                    if ($LASTEXITCODE -ne 0) {
                        throw "swift_model_check site-sensitivity exited with code $LASTEXITCODE."
                    }
                    $sensitivityCapture = Read-JsonPath -Path $sensitivityOut -Label 'SiteSensitivityOutput'
                    $siteSensitivityReceipt = [pscustomobject]@{
                        status     = 'completed'
                        executable = $smcExe
                        outputPath = $sensitivityOut
                        siteCount  = @($sensitivityCapture.siteSensitivities).Count
                    }
                } finally {
                    Remove-PinnedExecutable -PinRecord $smcPin
                    if ($tempSensCreated) {
                        Remove-Item -LiteralPath $sensitivityOut -Force -ErrorAction SilentlyContinue
                    }
                }
            }
        }

        if ($null -eq $sensitivityCapture -and $null -eq $sensitivityCapturePin) {
            $sensitivities = if (-not [string]::IsNullOrWhiteSpace($SiteSensitivitiesPath)) {
                $loaded = Read-JsonPath -Path $SiteSensitivitiesPath -Label 'SiteSensitivities'
                if ($loaded.PSObject.Properties['expectedInputSha256']) {
                    $sensitivityCapture = $loaded
                } elseif ($loaded -is [System.Array]) { @($loaded) }
                elseif ($loaded.PSObject.Properties['siteSensitivities']) { @($loaded.siteSensitivities) }
                else { @($loaded) }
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
                throw '-SiteSensitivitiesPath or -SwiftModelCheckPath is required for Mode ReallocateRanks.'
            }
        }

        $reallocConfig = [ordered]@{
            preserveUnmeasured       = [bool]$PreserveUnmeasured
            requireSmaller           = [bool]$RequireSmaller
            maxPayloadBytes          = $MaxPayloadBytes
            minRank                  = $MinRank
            maxRank                  = $MaxRank
            thinkingOffPenaltyWeight = $ThinkingOffPenaltyWeight
        }
        if ($PSBoundParameters.ContainsKey('ExportDtype')) {
            $reallocConfig['exportDtype'] = $ExportDtype
        }
        if ($null -ne $sensitivityCapturePin) {
            $reallocConfig['sensitivityCapturePin'] = $sensitivityCapturePin
            if ($PSBoundParameters.ContainsKey('DiagnosticPromptSha256s')) {
                $reallocConfig['diagnosticPromptSha256s'] = @($DiagnosticPromptSha256s)
            }
        } elseif ($null -ne $sensitivityCapture) {
            $reallocConfig['sensitivityCapture'] = $sensitivityCapture
            if ($PSBoundParameters.ContainsKey('DiagnosticPromptSha256s')) {
                $reallocConfig['diagnosticPromptSha256s'] = @($DiagnosticPromptSha256s)
            }
        } else {
            $reallocConfig['siteSensitivities'] = @($sensitivities)
            $reallocConfig['diagnosticPromptSha256s'] = @($DiagnosticPromptSha256s)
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

        $resolvedDirection = @()
        if ($DirectionVector.Count -gt 0) {
            $resolvedDirection = @($DirectionVector)
        } elseif (-not [string]::IsNullOrWhiteSpace($DirectionPath)) {
            $dirObj = Read-JsonPath -Path $DirectionPath -Label 'Direction'
            if ($dirObj -is [System.Array]) {
                $resolvedDirection = @($dirObj)
            } elseif ($dirObj.PSObject.Properties['direction']) {
                $resolvedDirection = @($dirObj.direction)
            } else {
                throw '-DirectionPath JSON must be a numeric array or an object with a direction array.'
            }
        }

        $siteEntry = [ordered]@{
            target = $RefitTarget
        }
        if (-not [string]::IsNullOrWhiteSpace($RefitRowsPath)) {
            $resolvedRows = [System.IO.Path]::GetFullPath($RefitRowsPath)
            if (-not $PrintRequestOnly -and -not (Test-Path -LiteralPath $resolvedRows -PathType Leaf)) {
                throw "RefitRowsPath file not found: '$resolvedRows'."
            }
            $siteEntry['rowsPath'] = $resolvedRows
        } elseif ($PrintRequestOnly) {
            $siteEntry['rowsPath'] = 'C:\External\Captures\ffn-refit-rows.json'
        } else {
            throw '-RefitRowsPath is required for live Mode RefitA.'
        }
        if ($RefitCaptureReceiptPath -or $RefitCaptureReceiptSha256) {
            if (-not $RefitCaptureReceiptPath -or -not $RefitCaptureReceiptSha256 -or -not $ExpectedInputSha256) {
                throw 'Pinned refitting requires -RefitCaptureReceiptPath, -RefitCaptureReceiptSha256 and -ExpectedInputSha256 together.'
            }
            $siteEntry['captureReceipt'] = [ordered]@{
                receiptPath = Resolve-ExistingLeafPath -Path $RefitCaptureReceiptPath -Label 'RefitCaptureReceiptPath' -AllowPlaceholder:$PrintRequestOnly
                expectedSha256 = $RefitCaptureReceiptSha256
            }
        }
        if ($RefitProducerRequestPath -or $RefitProducerRequestSha256) {
            if (-not $RefitProducerRequestPath -or -not $RefitProducerRequestSha256 -or -not $siteEntry['captureReceipt']) {
                throw 'Producer request replay requires -RefitProducerRequestPath, -RefitProducerRequestSha256 and the pinned capture receipt.'
            }
            $siteEntry['captureReceipt']['producerRequest'] = [ordered]@{
                path = Resolve-ExistingLeafPath -Path $RefitProducerRequestPath -Label 'RefitProducerRequestPath' -AllowPlaceholder:$PrintRequestOnly
                expectedSha256 = $RefitProducerRequestSha256
            }
        }

        if ($RefitMethod -ceq 'activation-weighted-ridge' -and $resolvedDirection.Count -gt 0) {
            throw '-DirectionPath / -DirectionVector is not supported with RefitMethod activation-weighted-ridge.'
        }
        if ($RefitMethod -ceq 'aligned-lp-fold') {
            if ($resolvedDirection.Count -gt 0) {
                $siteEntry['direction'] = @($resolvedDirection)
            } elseif (-not $PrintRequestOnly) {
                throw '-DirectionPath or -DirectionVector is required for live RefitMethod aligned-lp-fold.'
            }
            if ($RefitSign -eq 1.0 -or $RefitSign -eq -1.0) {
                $siteEntry['sign'] = $RefitSign
            }
            if ($RefitScale -gt 0.0) {
                $siteEntry['scale'] = $RefitScale
            }
        } elseif ($RefitMethod -ceq 'cans-neuron-scale') {
            if ($resolvedDirection.Count -gt 0) {
                $siteEntry['direction'] = @($resolvedDirection)
            }
            if ($RefitSign -eq 1.0 -or $RefitSign -eq -1.0) {
                $siteEntry['sign'] = $RefitSign
            }
        }

        $refitConfig = [ordered]@{
            mode                    = $RefitMethod
            diagnosticPromptSha256s = @($DiagnosticPromptSha256s)
            sites                   = @($siteEntry)
        }
        if ($PSBoundParameters.ContainsKey('ExportDtype')) {
            $refitConfig['exportDtype'] = $ExportDtype
        }
        if ($RefitMethod -in @('activation-weighted-ridge', 'cans-neuron-scale')) {
            $refitConfig['ridge'] = $RefitRidge
        }
        if (-not [string]::IsNullOrWhiteSpace($ExpectedInputSha256)) { $refitConfig['expectedInputSha256'] = $ExpectedInputSha256 }
        if ($MaxNonzeroPerRank -gt 0) {
            $refitConfig['maxNonzeroPerRank'] = $MaxNonzeroPerRank
        }
        if ($KeepNumerator -lt $KeepDenominator) {
            $refitConfig['keepNumerator'] = $KeepNumerator
            $refitConfig['keepDenominator'] = $KeepDenominator
        } elseif ($RefitMethod -ceq 'activation-weighted-ridge' -and $MaxNonzeroPerRank -le 0) {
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
        $speechOp = if ($Operation -in @('inspect', 'build', 'prune', 'inspect-gguf', 'diff-extract')) { $Operation } else { 'inspect' }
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
            $patchesMap = if (-not [string]::IsNullOrWhiteSpace($PatchesPath)) {
                $loaded = Read-JsonPath -Path $PatchesPath -Label 'Patches'
                if ($loaded.PSObject.Properties['patches']) { $loaded.patches } else { $loaded }
            } elseif ($PrintRequestOnly) {
                $sampleSite = if ($SpeechTarget -ceq 'asr') { 'dec.blocks.0.attn.q.weight' } else { 'talker.blk.0.attn_q.weight' }
                [ordered]@{
                    $sampleSite = [ordered]@{
                        inDim  = 4
                        outDim = 4
                        rank   = 1
                        alpha  = 1.0
                        scale  = 1.0
                        loraA  = [ordered]@{
                            format = 'dense'
                            values = @(0.1, 0.2, 0.3, 0.4)
                        }
                        loraB  = @(0.1, 0.2, 0.3, 0.4)
                    }
                }
            } else {
                throw '-PatchesPath is required for live SpeechLora build.'
            }
            $sweepRequest['target'] = $SpeechTarget
            $sweepRequest['name'] = $SpeechProfileName
            $sweepRequest['patches'] = $patchesMap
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
        } elseif ($speechOp -eq 'inspect-gguf') {
            $ggufSrc = if (-not [string]::IsNullOrWhiteSpace($AdapterPath)) { $AdapterPath } else { $BaseGgufPath }
            $resolvedGguf = Resolve-ExistingLeafPath -Path $ggufSrc -Label 'AdapterPath or BaseGgufPath' `
                -TemplateDefault 'C:\External\Artifacts\speech-adapter.gguf' -AllowPlaceholder:$PrintRequestOnly
            $sweepRequest['ggufPath'] = $resolvedGguf
        } elseif ($speechOp -eq 'diff-extract') {
            $resolvedBaseGguf = Resolve-ExistingLeafPath -Path $BaseGgufPath -Label 'BaseGgufPath' `
                -TemplateDefault 'C:\External\Models\speech-base.gguf' -AllowPlaceholder:$PrintRequestOnly
            $resolvedTunedGguf = Resolve-ExistingLeafPath -Path $TunedGgufPath -Label 'TunedGgufPath' `
                -TemplateDefault 'C:\External\Models\speech-tuned.gguf' -AllowPlaceholder:$PrintRequestOnly
            if ([string]::IsNullOrWhiteSpace($resolvedOutput)) {
                throw '-OutputPath is required for SpeechLora diff-extract.'
            }
            $sweepRequest['target'] = $SpeechTarget
            $sweepRequest['name'] = $SpeechProfileName
            $sweepRequest['baseGgufPath'] = $resolvedBaseGguf
            $sweepRequest['tunedGgufPath'] = $resolvedTunedGguf
            $sweepRequest['outputPath'] = $resolvedOutput
            $sweepRequest['rank'] = $Rank
            if ($SiteFilter.Count -gt 0) {
                $sweepRequest['sites'] = @($SiteFilter)
            }
            if ($KeepNumerator -lt $KeepDenominator) {
                $sweepRequest['keepNumerator'] = $KeepNumerator
                $sweepRequest['keepDenominator'] = $KeepDenominator
            }
            if ($SparseA.IsPresent) {
                $sweepRequest['sparseA'] = $true
            }
        }
    }
}

$pinnedTools = $null
$verifyReceipt = $null
try {
    $effectiveToolsPath = $BonsaiToolsPath
    $effectiveToolsSha256 = $ExpectedToolsSha256
    if (-not $PrintRequestOnly) {
        $pinnedTools = Resolve-PinnedBonsaiToolsExe -BonsaiToolsPath $BonsaiToolsPath -ExpectedSha256 $ExpectedToolsSha256
        $effectiveToolsPath = $pinnedTools.PinnedPath
        $effectiveToolsSha256 = $pinnedTools.Sha256
    }

    [void](Assert-WithinBudget -Tracker $tracker -Stage "adapter-sweep-$Mode")
    $editReceipt = Invoke-BonsaiToolsJson -Command $sweepCommand -Request $sweepRequest `
        -BonsaiToolsPath $effectiveToolsPath -ExpectedToolsSha256 $effectiveToolsSha256 -PrintRequestOnly:$PrintRequestOnly

    $editPublished = $PrintRequestOnly -or ($null -ne $editReceipt -and $editReceipt.PSObject.Properties['published'] -and $editReceipt.published -eq $true)
    if ($expectsPublishedGguf -and $editPublished) {
        [void](Assert-WithinBudget -Tracker $tracker -Stage 'verify-adapter')
        $verifyPolicy = [ordered]@{
            requireNpuFriendly  = $verifyNpuStrict
            requireNoGroupedSsm = $verifyNpuStrict
        }
        if (-not $PrintRequestOnly -and $null -ne $editReceipt) {
            $expectedSha = if ($editReceipt.PSObject.Properties['candidateSha256'] -and -not [string]::IsNullOrWhiteSpace([string]$editReceipt.candidateSha256)) {
                [string]$editReceipt.candidateSha256
            } elseif ($editReceipt.PSObject.Properties['sha256'] -and -not [string]::IsNullOrWhiteSpace([string]$editReceipt.sha256)) {
                [string]$editReceipt.sha256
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
            adapterPath   = $resolvedOutput
            verifyPolicy  = $verifyPolicy
        }
        $verifyReceipt = Invoke-BonsaiToolsJson -Command 'lora-diff-audit' -Request $verifyReq `
            -BonsaiToolsPath $effectiveToolsPath -ExpectedToolsSha256 $effectiveToolsSha256 -PrintRequestOnly:$PrintRequestOnly
    }
} finally {
    Remove-PinnedExecutable -PinRecord $pinnedTools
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
    siteSensitivity  = $siteSensitivityReceipt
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
