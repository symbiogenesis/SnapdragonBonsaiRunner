#Requires -Version 7.6

<#
.SYNOPSIS
Run Bonsai steering capture, extraction, opt-in activation, inspection, planning or comparison.
.DESCRIPTION
Wraps `swift_model_check residual-capture` (`Capture`), `bonsai-tools steering-extract` (`Extract`,
`Activate`, `Inspect`, and `Plan`), and `bonsai-tools teacher-forced-compare` (`Compare`) using
WeightEditing.Common.psm1 budget tracking and host power snapshots, with zero Python.
Activate replays the extraction recipe for the Bonsai base identified by the
capture evidence. Only -ReplaceExisting may override a prior local choice.
For writer captures, declare captureSite in the evidence. Extract and Activate
select the corresponding site mask. The default post-block capture format works
with earlier checkers.
For Compare, supply the matching residual direction file for each arm that
loaded one, including loaded-zero controls. Pin both stdout digests to bind
the settings reported by the checker.
Use a fresh -SummaryOutputPath for each run to preserve the receipt pins.
.EXAMPLE
./scripts/weight-editing/Invoke-SteeringPipeline.ps1 -Operation Extract -Rank 2 -CastGate -PrintRequestOnly
.EXAMPLE
./scripts/weight-editing/Invoke-SteeringPipeline.ps1 -Operation Activate -DataDirectory C:\Bonsai -CaptureEvidencePath C:\Edits\evidence.json -PositiveCapturePaths C:\Edits\target.sb2cap01 -NegativeCapturePaths C:\Edits\contrast.sb2cap01 -PrintRequestOnly
#>
[CmdletBinding()]
[OutputType([string])]
param(
    [ValidateSet('Capture', 'Extract', 'Activate', 'Inspect', 'Plan', 'Compare')]
    [string]$Operation = 'Extract',

    [ValidateRange(1, 4)]
    [int]$Rank = 1,

    [bool]$Biproject = $true,

    [Nullable[double]]$NullSpaceRidge = $null,

    [Nullable[int]]$LayerMin = $null,

    [Nullable[int]]$LayerMax = $null,

    [ValidateRange(1, 15)]
    [int]$SiteMask = 14,

    [ValidateSet('uniform', 'cosine', 'gaussian')]
    [string]$DepthCurve = 'uniform',

    [Nullable[double]]$PeakLayer = $null,

    [Nullable[double]]$Sigma = $null,

    [ValidateRange(0.0, 2.0)]
    [double]$BaseAlpha = 1.0,

    [bool]$Rectified = $true,

    [Nullable[double]]$ThresholdQuantile = $null,

    [switch]$CastGate,

    [Nullable[double]]$CastThresholdQuantile = $null,

    [ValidateRange(0, 1000000)]
    [int]$WithdrawalTokens = 0,

    [bool]$DefaultNormPreserving = $true,

    [string]$OutputPath,

    [string]$ExportV1Path,

    [string[]]$PositiveCapturePaths = @(),

    [string[]]$NegativeCapturePaths = @(),

    [string[]]$PreserveCapturePaths = @(),
    [string]$CaptureEvidencePath,

    [string]$DataDirectory,
    [string]$PrimaryPath,
    [switch]$ReplaceExisting,

    [string]$InspectPath,

    [string]$ExpectedSha256,

    [string]$SwiftModelCheckPath,
    [string]$ExpectedCheckerSha256,
    [string]$ModelPath,
    [ValidateSet('bonsai-2-5-pq2', 'bonsai-2-5-ptq1', 'nariq-2.5bpw', 'nariq-3.0bpw', 'nariq-2.0bpw')]
    [string]$ModelProfile = 'bonsai-2-5-pq2',
    [ValidateSet('auto', 'scalar', 'neon')]
    [string]$Backend = 'auto',
    [ValidateRange(0, 18)]
    [int]$RowWorkers = 0,
    [ValidateSet('post-block', 'attention', 'ffn-down')]
    [string]$CaptureSite = 'post-block',
    [string]$LayerSelection,
    [int[]]$TokenIds = @(),
    [string]$TokenIdsPath,
    [string]$MultiRankAdapterPath,
    [double]$MultiRankAdapterScale = 0.0,
    [switch]$MultiRankAdapterSparseA,
    [string]$ResidualDirectionSpec,

    [string]$CompareRequestPath,
    [string]$SampleId = 'steering-compare-0',
    [ValidateSet('dialogue', 'creative-prose', 'instructions')]
    [string]$Category = 'dialogue',
    [string]$RenderedInputSha256,
    [string]$TokenizerMetadataSha256,
    [string]$TemplateSha256,
    [string]$ReferenceDir,
    [ValidateNotNullOrEmpty()]
    [string]$ReferenceResidualDirectionPath,
    [string]$ReferenceStdoutSha256,
    [string]$ReferenceCheckerSha256,
    [string]$ReferenceSourceCommit,
    [ValidateSet('pq2', 'ptq1')]
    [string]$ReferenceVariant = 'pq2',
    [string]$CandidateDir,
    [ValidateNotNullOrEmpty()]
    [string]$CandidateResidualDirectionPath,
    [string]$CandidateStdoutSha256,
    [string]$CandidateCheckerSha256,
    [string]$CandidateSourceCommit,
    [ValidateSet('pq2', 'ptq1')]
    [string]$CandidateVariant = 'pq2',

    [ValidateRange(1, 900)]
    [int]$BudgetSeconds = 300,

    [Nullable[double]]$FreeMemoryGiB = $null,

    [string]$SummaryOutputPath,

    [string]$BonsaiToolsPath,

    [string]$ExpectedToolsSha256,

    [switch]$PrintRequestOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

Import-Module -Name (Join-Path -Path $PSScriptRoot -ChildPath 'WeightEditing.Common.psm1') -Force -DisableNameChecking

function Assert-FiniteDouble {
    param(
        [double]$Value,
        [string]$Name
    )
    if ([double]::IsNaN($Value) -or [double]::IsInfinity($Value)) {
        throw "$Name must be a finite number."
    }
}

function Get-TemplateDigest {
    param([string]$Seed)
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($Seed)
    return [System.Convert]::ToHexString([System.Security.Cryptography.SHA256]::HashData($bytes)).ToLowerInvariant()
}

function Resolve-HexDigestOrTemplate {
    param(
        [string]$Value,
        [int]$Length,
        [string]$Label,
        [string]$TemplateSeed,
        [switch]$AllowPlaceholder
    )
    if (-not [string]::IsNullOrWhiteSpace($Value)) {
        $lower = $Value.ToLowerInvariant()
        if ($lower -cnotmatch "^[0-9a-f]{$Length}$") {
            throw "$Label must be $Length lowercase hex characters, got '$Value'."
        }
        return $lower
    }
    if ($AllowPlaceholder) {
        return (Get-TemplateDigest -Seed $TemplateSeed).Substring(0, $Length)
    }
    throw "$Label is required in live mode."
}

function Resolve-CapturePathList {
    param(
        [string[]]$Paths,
        [string]$Label,
        [switch]$RequireExisting
    )
    $resolved = [System.Collections.Generic.List[string]]::new()
    foreach ($p in @($Paths)) {
        if ([string]::IsNullOrWhiteSpace($p)) {
            throw "$Label contains an empty path."
        }
        $full = $shellPaths.GetUnresolvedProviderPathFromPSPath($p)
        if ($RequireExisting -and -not (Test-Path -LiteralPath $full -PathType Leaf)) {
            throw "$Label file not found: '$full'."
        }
        $resolved.Add($full)
    }
    return ,$resolved.ToArray()
}

function ConvertTo-SteeringPowerEndpoint {
    param($Snapshot)
    $acStatus = if ($Snapshot.acConnected -eq $true) {
        'connected'
    } elseif ($Snapshot.acConnected -eq $false) {
        'disconnected'
    } else {
        'unknown'
    }
    $out = [ordered]@{
        acStatus = $acStatus
    }
    if ($Snapshot.batterySaver -is [bool]) {
        $out['batterySaver'] = $Snapshot.batterySaver
    }
    if ($null -ne $Snapshot.chargePercent) {
        $out['chargePercent'] = [int]$Snapshot.chargePercent
    }
    return $out
}

function Get-HostFreeMemoryGiB {
    if (Get-Command -Name 'Get-CimInstance' -ErrorAction SilentlyContinue) {
        try {
            $os = Get-CimInstance -ClassName Win32_OperatingSystem -ErrorAction Stop
            if ($null -ne $os -and $null -ne $os.FreePhysicalMemory) {
                return [Math]::Round(([double]$os.FreePhysicalMemory) / 1048576.0, 3)
            }
        } catch {
            # Fall through to error.
        }
    }
    throw 'Unable to determine host free physical memory; supply -FreeMemoryGiB explicitly.'
}

$deadlineTick = [Diagnostics.Stopwatch]::GetTimestamp() + [long]$BudgetSeconds * [Diagnostics.Stopwatch]::Frequency
$tracker = New-BudgetTracker -BudgetSeconds $BudgetSeconds
$powerBefore = Get-HostPowerSnapshot

# PowerShell location can differ from the process working directory after Set-Location.
$shellPaths = $ExecutionContext.SessionState.Path
if ($BonsaiToolsPath) {
    $BonsaiToolsPath = $shellPaths.GetUnresolvedProviderPathFromPSPath($BonsaiToolsPath)
}
if (-not [string]::IsNullOrWhiteSpace($SummaryOutputPath)) {
    $summaryFile = $shellPaths.GetUnresolvedProviderPathFromPSPath($SummaryOutputPath)
    $parentDir = Split-Path -LiteralPath $summaryFile
    if (-not (Test-Path -LiteralPath $parentDir -PathType Container)) {
        throw "SummaryOutputPath parent directory does not exist: '$parentDir'."
    }
    if (Test-Path -LiteralPath $summaryFile) {
        throw "SummaryOutputPath must be a new file: '$summaryFile'."
    }
    foreach ($artifact in $OutputPath, $ExportV1Path) {
        if ($artifact -and $shellPaths.GetUnresolvedProviderPathFromPSPath($artifact) -eq $summaryFile) {
            throw 'SummaryOutputPath must differ from the capture or direction output.'
        }
    }
}
if ($Operation -ne 'Activate' -and ($DataDirectory -or $PrimaryPath -or $ReplaceExisting)) {
    throw '-DataDirectory, -PrimaryPath and -ReplaceExisting apply only to -Operation Activate.'
}
if (($ReferenceResidualDirectionPath -or $CandidateResidualDirectionPath) -and
    ($Operation -ne 'Compare' -or $CompareRequestPath)) {
    throw 'Supply per-arm residual direction paths only for Compare without -CompareRequestPath.'
}
if ($PSBoundParameters.ContainsKey('CaptureSite') -and $Operation -notin 'Capture', 'Extract', 'Activate') {
    throw '-CaptureSite applies only to Capture, Extract or Activate.'
}
if ($null -ne $NullSpaceRidge) {
    Assert-FiniteDouble -Value $NullSpaceRidge -Name 'NullSpaceRidge'
    if ($NullSpaceRidge -le 0.0) {
        throw "NullSpaceRidge must be > 0.0, got $NullSpaceRidge."
    }
}
if ($null -ne $LayerMin -and $LayerMin -lt 0) {
    throw "LayerMin must be >= 0, got $LayerMin."
}
if ($null -ne $LayerMax -and $LayerMax -lt 0) {
    throw "LayerMax must be >= 0, got $LayerMax."
}
if ($null -ne $LayerMin -and $null -ne $LayerMax -and $LayerMin -gt $LayerMax) {
    throw "LayerMin ($LayerMin) cannot exceed LayerMax ($LayerMax)."
}
if ($null -ne $PeakLayer) {
    Assert-FiniteDouble -Value $PeakLayer -Name 'PeakLayer'
}
if ($null -ne $Sigma) {
    Assert-FiniteDouble -Value $Sigma -Name 'Sigma'
    if ($Sigma -le 0.0) {
        throw "Sigma must be > 0.0, got $Sigma."
    }
}
if ($null -ne $ThresholdQuantile) {
    Assert-FiniteDouble -Value $ThresholdQuantile -Name 'ThresholdQuantile'
    if ($ThresholdQuantile -lt 0.5 -or $ThresholdQuantile -gt 1.0) {
        throw "ThresholdQuantile must be in 0.5..1.0, got $ThresholdQuantile."
    }
}
if ($null -ne $CastThresholdQuantile) {
    Assert-FiniteDouble -Value $CastThresholdQuantile -Name 'CastThresholdQuantile'
    if ($CastThresholdQuantile -lt 0.5 -or $CastThresholdQuantile -gt 1.0) {
        throw "CastThresholdQuantile must be in 0.5..1.0, got $CastThresholdQuantile."
    }
}
if (-not [string]::IsNullOrWhiteSpace($ExpectedSha256) -and $ExpectedSha256 -cnotmatch '^[0-9a-f]{64}$') {
    throw "ExpectedSha256 must be 64 lowercase hex characters, got '$ExpectedSha256'."
}

$pinState = @{ tools = $null; smc = $null }
function Get-EffectiveSteeringTools {
    if ($PrintRequestOnly) {
        return [pscustomobject]@{ PinnedPath = $BonsaiToolsPath; Sha256 = $ExpectedToolsSha256 }
    }
    if ($null -eq $pinState.tools) {
        $pinState.tools = Resolve-PinnedBonsaiToolsExe -BonsaiToolsPath $BonsaiToolsPath -ExpectedSha256 $ExpectedToolsSha256
    }
    return $pinState.tools
}

$captureReceipt = $null
$captureInvocation = $null
$captureFailure = $null
$steeringReceipt = $null
$compareReceipt = $null

try {
switch ($Operation) {
    'Capture' {
        [void](Assert-WithinBudget -Tracker $tracker -Stage 'swift-model-check-residual-capture')
        if ($CaptureSite -ne 'post-block' -and $ResidualDirectionSpec) {
            throw 'Writer calibration requires an unsteered capture. Omit -ResidualDirectionSpec.'
        }
        $checkerPin = Resolve-HexDigestOrTemplate -Value $ExpectedCheckerSha256 -Length 64 -Label 'ExpectedCheckerSha256' -TemplateSeed 'capture-checker' -AllowPlaceholder:$PrintRequestOnly
        if ($PrintRequestOnly) {
            $isNariq = $ModelProfile -like 'nariq-*'
            $variant = ($ModelProfile.ToLowerInvariant() -split '-')[-1]
        }
        $resolvedSmc = if (-not [string]::IsNullOrWhiteSpace($SwiftModelCheckPath)) {
            $full = $shellPaths.GetUnresolvedProviderPathFromPSPath($SwiftModelCheckPath)
            if (-not $PrintRequestOnly -and -not (Test-Path -LiteralPath $full -PathType Leaf)) {
                throw "SwiftModelCheckPath not found: '$full'."
            }
            $full
        } elseif ($PrintRequestOnly) {
            'C:\External\Tools\swift_model_check.exe'
        } else {
            throw '-SwiftModelCheckPath is required for -Operation Capture.'
        }

        $resolvedModel = if (-not [string]::IsNullOrWhiteSpace($ModelPath)) {
            $full = $shellPaths.GetUnresolvedProviderPathFromPSPath($ModelPath)
            if (-not $PrintRequestOnly -and -not (Test-Path -LiteralPath $full -PathType Leaf)) {
                throw "ModelPath not found: '$full'."
            }
            $full
        } elseif ($PrintRequestOnly) {
            $lockName = if ($isNariq) { 'nariq-qwen38' } else { 'bonsai-2-5-27b' }
            $lock = Get-Content -LiteralPath (Join-Path $PSScriptRoot "../../config/$lockName.lock.json") -Raw -Encoding utf8 | ConvertFrom-Json
            "C:\External\Models\$($lock.variants.$variant.filename)"
        } else {
            throw '-ModelPath is required for -Operation Capture.'
        }

        $resolvedOutput = if (-not [string]::IsNullOrWhiteSpace($OutputPath)) {
            $shellPaths.GetUnresolvedProviderPathFromPSPath($OutputPath)
        } elseif ($PrintRequestOnly) {
            'C:\External\Captures\residual-capture.sb2cap01'
        } else {
            throw '-OutputPath is required for -Operation Capture.'
        }

        $effectiveTokens = @(if ($TokenIds.Count -gt 0) {
            @($TokenIds)
        } elseif (-not [string]::IsNullOrWhiteSpace($TokenIdsPath)) {
            $tFull = $shellPaths.GetUnresolvedProviderPathFromPSPath($TokenIdsPath)
            if (-not (Test-Path -LiteralPath $tFull -PathType Leaf)) {
                throw "TokenIdsPath not found: '$tFull'."
            }
            @(Get-Content -LiteralPath $tFull -Raw -Encoding UTF8 | ConvertFrom-Json -Depth 16)
        } elseif ($PrintRequestOnly) {
            @(1, 2, 3, 4)
        } else {
            throw '-TokenIds or -TokenIdsPath is required for live -Operation Capture.'
        })
        if ($effectiveTokens.Count -eq 0 -or $effectiveTokens.Count -gt 8192) {
            throw "Capture requires 1..8192 token IDs, got $($effectiveTokens.Count)."
        }

        $effectiveLayers = if (-not [string]::IsNullOrWhiteSpace($LayerSelection)) {
            $LayerSelection.Trim()
        } elseif ($null -ne $LayerMin -and $null -ne $LayerMax) {
            "$LayerMin-$LayerMax"
        } elseif ($null -ne $LayerMin -or $null -ne $LayerMax) {
            throw 'Provide both -LayerMin and -LayerMax or supply -LayerSelection explicitly.'
        } else {
            'all'
        }
        if ($effectiveLayers.Contains('@')) {
            throw 'Select the writer with -CaptureSite and pass only layers to -LayerSelection.'
        }
        if ($CaptureSite -ne 'post-block') {
            $effectiveLayers = "$($CaptureSite.ToLowerInvariant())@$effectiveLayers"
        }

        $request = [ordered]@{
            operation = 'capture'
            checkerPath = $resolvedSmc
            expectedCheckerSha256 = $checkerPin
            modelProfile = $ModelProfile.ToLowerInvariant()
            modelPath = $resolvedModel
            outputPath = $resolvedOutput
            backend = $Backend.ToLowerInvariant()
            rowWorkers = $RowWorkers
            layerSelection = $effectiveLayers
            tokens = @($effectiveTokens)
            adapterScale = $MultiRankAdapterScale
            sparseA = [bool]$MultiRankAdapterSparseA
            deadlineTick = $deadlineTick
            deadlineUnixMs = $tracker.startedUtc.AddSeconds($BudgetSeconds).ToUnixTimeMilliseconds()
        }
        if (-not [string]::IsNullOrWhiteSpace($MultiRankAdapterPath)) {
            $adapterFull = $shellPaths.GetUnresolvedProviderPathFromPSPath($MultiRankAdapterPath)
            if (-not $PrintRequestOnly -and -not (Test-Path -LiteralPath $adapterFull -PathType Leaf)) {
                throw "MultiRankAdapterPath not found: '$adapterFull'."
            }
            $request.adapterPath = $adapterFull
        } elseif ($MultiRankAdapterSparseA -or $MultiRankAdapterScale -ne 0.0) {
            throw 'Adapter scale and sparse execution require -MultiRankAdapterPath.'
        }
        if (-not [string]::IsNullOrWhiteSpace($ResidualDirectionSpec)) {
            $request.residualDirection = $ResidualDirectionSpec
        }

        if ($PrintRequestOnly) {
            # Keep the checker command preview alongside the actual native request.
            $smcArgs = @(
                if ($isNariq) { '--nariq' } else { '--bonsai-2-5' }
                $variant
                if ($RowWorkers -gt 0) {
                    '--row-workers'
                    "$RowWorkers"
                }
                if ($request.Contains('adapterPath')) {
                    '--multi-rank-adapter'
                    "$($request.adapterPath):$($request.adapterScale)"
                    if ($request.sparseA) { '--multi-rank-adapter-sparse-a' }
                }
                if ($request.Contains('residualDirection')) {
                    '--residual-direction'
                    $request.residualDirection
                }
                'residual-capture'
                $request.modelPath
                $request.backend
                $request.outputPath
                $request.layerSelection
                $request.tokens -join ','
            )
            $captureReceipt = [pscustomobject]@{
                status     = 'dry-run'
                command    = 'residual-capture'
                executable = $request.checkerPath
                arguments  = $smcArgs
                outputPath = $request.outputPath
                request    = $request
            }
        } else {
            try {
                if (Test-MutableCargoTargetPath -Path $resolvedSmc) {
                    $pinState.smc = Protect-RevisionExecutable -ExecutablePath $resolvedSmc -ExpectedSha256 $checkerPin
                    $request.checkerPath = $pinState.smc.PinnedPath
                }
                $toolsPin = Get-EffectiveSteeringTools
                $captureResult = Invoke-BonsaiToolsJson -Command 'steering-extract' -Request $request -BonsaiToolsPath $toolsPin.PinnedPath -ExpectedToolsSha256 $toolsPin.Sha256
                $captureReceipt = $captureResult.capture
                $captureInvocation = $captureResult.captureInvocation
            } catch {
                # Collect the ending power observation before propagating the failure.
                $captureFailure = $_
                $captureReceipt = $null
                $captureInvocation = $null
            }
        }
    }

    { $_ -in 'Extract', 'Activate' } {
        $activate = $Operation -eq 'Activate'
        if ($CaptureEvidencePath) {
            $captureEvidence = Get-Content -Raw -Encoding utf8 -LiteralPath $CaptureEvidencePath | ConvertFrom-Json -Depth 16 -NoEnumerate
            if ($null -eq $captureEvidence) {
                throw '-CaptureEvidencePath must contain a capture evidence object.'
            }
            $pinnedSite = if ($captureEvidence.PSObject.Properties['captureSite']) {
                $captureEvidence.captureSite
            } else {
                'post-block'
            }
            if ($PSBoundParameters.ContainsKey('CaptureSite') -and $CaptureSite -ne $pinnedSite) {
                throw '-CaptureSite conflicts with captureEvidence.captureSite.'
            }
            $CaptureSite = $pinnedSite
        } elseif ($CaptureSite -ne 'post-block' -and -not $PrintRequestOnly) {
            throw 'Writer calibration requires -CaptureEvidencePath with captureSite.'
        }
        if ($CaptureSite -ne 'post-block') {
            $writerMask = if ($CaptureSite -eq 'attention') { 6 } else { 8 }
            if ($PSBoundParameters.ContainsKey('SiteMask') -and $SiteMask -ne $writerMask) {
                throw "-CaptureSite $CaptureSite requires -SiteMask $writerMask."
            }
            $SiteMask = $writerMask
        }
        if ($null -ne $ThresholdQuantile -and -not $Rectified) {
            throw '-ThresholdQuantile requires rectified steering.'
        }
        if ($null -ne $CastThresholdQuantile -and -not $CastGate) {
            throw '-CastThresholdQuantile requires -CastGate.'
        }
        if ($activate) {
            if ([string]::IsNullOrWhiteSpace($DataDirectory) -or [string]::IsNullOrWhiteSpace($CaptureEvidencePath)) {
                throw '-Operation Activate requires -DataDirectory and -CaptureEvidencePath.'
            }
            if ($OutputPath -or $ExportV1Path) {
                throw 'Activate owns the bundle output. Omit -OutputPath and -ExportV1Path.'
            }
            if ($PSBoundParameters.ContainsKey('ModelProfile')) {
                throw 'Activate selects the Bonsai base from capture evidence. Omit -ModelProfile.'
            }
        } elseif (-not [string]::IsNullOrWhiteSpace($OutputPath)) {
            $resolvedOutput = $shellPaths.GetUnresolvedProviderPathFromPSPath($OutputPath)
        } elseif ($PrintRequestOnly) {
            $resolvedOutput = 'C:\External\Artifacts\steering-bundle.sb2str02'
        } else {
            throw '-OutputPath is required for -Operation Extract.'
        }

        $posPaths = if ($PositiveCapturePaths.Count -gt 0) {
            Resolve-CapturePathList -Paths $PositiveCapturePaths -Label 'PositiveCapturePaths' -RequireExisting:(-not $PrintRequestOnly)
        } elseif ($PrintRequestOnly) {
            @('C:\External\Captures\positive.sb2cap01')
        } else {
            throw "-PositiveCapturePaths is required for live -Operation $Operation."
        }

        $negPaths = if ($NegativeCapturePaths.Count -gt 0) {
            Resolve-CapturePathList -Paths $NegativeCapturePaths -Label 'NegativeCapturePaths' -RequireExisting:(-not $PrintRequestOnly)
        } elseif ($PrintRequestOnly) {
            @('C:\External\Captures\negative.sb2cap01')
        } else {
            throw "-NegativeCapturePaths is required for live -Operation $Operation."
        }

        $request = [ordered]@{
            schemaVersion         = 1
            positiveCapturePaths  = @($posPaths)
            negativeCapturePaths  = @($negPaths)
            rank                  = $Rank
            biproject             = $Biproject
            siteMask              = $SiteMask
            depthCurve            = $DepthCurve.ToLowerInvariant()
            baseAlpha             = $BaseAlpha
            rectified             = $Rectified
            castGate              = [bool]$CastGate
            withdrawalTokens      = $WithdrawalTokens
            defaultNormPreserving = $DefaultNormPreserving
        }
        if ($CaptureEvidencePath) {
            $request.captureEvidence = $captureEvidence
        }

        if ($PreserveCapturePaths.Count -gt 0) {
            $presPaths = Resolve-CapturePathList -Paths $PreserveCapturePaths -Label 'PreserveCapturePaths' -RequireExisting:(-not $PrintRequestOnly)
            $request['preserveCapturePaths'] = @($presPaths)
        }
        if ($null -ne $NullSpaceRidge) { $request['nullSpaceRidge'] = [double]$NullSpaceRidge }
        if ($null -ne $LayerMin) { $request['layerMin'] = [int]$LayerMin }
        if ($null -ne $LayerMax) { $request['layerMax'] = [int]$LayerMax }
        if ($null -ne $PeakLayer) { $request['peakLayer'] = [double]$PeakLayer }
        if ($null -ne $Sigma) { $request['sigma'] = [double]$Sigma }
        if ($null -ne $ThresholdQuantile) { $request['thresholdQuantile'] = [double]$ThresholdQuantile }
        if ($null -ne $CastThresholdQuantile) { $request['castThresholdQuantile'] = [double]$CastThresholdQuantile }
        if (-not [string]::IsNullOrWhiteSpace($ExportV1Path)) {
            $resolvedV1 = $shellPaths.GetUnresolvedProviderPathFromPSPath($ExportV1Path)
            if ($resolvedV1 -eq $resolvedOutput) {
                throw 'ExportV1Path must differ from OutputPath.'
            }
            $request['exportV1Path'] = $resolvedV1
        }

        if ($activate) {
            $request = [ordered]@{
                schemaVersion   = 1
                operation       = 'activate-steering'
                dataDirectory   = $shellPaths.GetUnresolvedProviderPathFromPSPath($DataDirectory)
                replaceExisting = [bool]$ReplaceExisting
                extract         = $request
            }
            if ($PrimaryPath) { $request.primaryPath = $shellPaths.GetUnresolvedProviderPathFromPSPath($PrimaryPath) }
        } else {
            $request.operation = 'extract'
            $request.outputPath = $resolvedOutput
        }

        [void](Assert-WithinBudget -Tracker $tracker -Stage "steering-extract-$($request.operation)")
        $toolsPin = Get-EffectiveSteeringTools
        $steeringReceipt = Invoke-BonsaiToolsJson -Command 'steering-extract' -Request $request `
            -BonsaiToolsPath $toolsPin.PinnedPath -ExpectedToolsSha256 $toolsPin.Sha256 -PrintRequestOnly:$PrintRequestOnly
    }

    'Inspect' {
        $resolvedInspect = if (-not [string]::IsNullOrWhiteSpace($InspectPath)) {
            $full = $shellPaths.GetUnresolvedProviderPathFromPSPath($InspectPath)
            if (-not $PrintRequestOnly -and -not (Test-Path -LiteralPath $full -PathType Leaf)) {
                throw "InspectPath file not found: '$full'."
            }
            $full
        } elseif ($PrintRequestOnly) {
            'C:\External\Artifacts\steering-bundle.sb2str02'
        } else {
            throw '-InspectPath is required for -Operation Inspect.'
        }

        $request = [ordered]@{
            schemaVersion = 1
            operation     = 'inspect'
            path          = $resolvedInspect
        }
        if (-not [string]::IsNullOrWhiteSpace($ExpectedSha256)) {
            $request['expectedSha256'] = $ExpectedSha256
        }

        [void](Assert-WithinBudget -Tracker $tracker -Stage 'steering-extract-inspect')
        $toolsPin = Get-EffectiveSteeringTools
        $steeringReceipt = Invoke-BonsaiToolsJson -Command 'steering-extract' -Request $request `
            -BonsaiToolsPath $toolsPin.PinnedPath -ExpectedToolsSha256 $toolsPin.Sha256 -PrintRequestOnly:$PrintRequestOnly
    }

    'Plan' {
        if ($BudgetSeconds -gt 300) {
            throw "BudgetSeconds ($BudgetSeconds) cannot exceed 300 for bounded AC X2 steering plan."
        }
        $effectiveFreeMem = if ($null -ne $FreeMemoryGiB) {
            Assert-FiniteDouble -Value $FreeMemoryGiB -Name 'FreeMemoryGiB'
            if ($FreeMemoryGiB -lt 16.0) {
                throw "FreeMemoryGiB ($FreeMemoryGiB) must be >= 16.0 for Bonsai 2.5 PQ2 AC X2 diagnostic."
            }
            [double]$FreeMemoryGiB
        } elseif ($PrintRequestOnly) {
            24.0
        } else {
            $measured = Get-HostFreeMemoryGiB
            if ($measured -lt 16.0) {
                throw "Measured host free memory ($measured GiB) is below 16.0 GiB minimum."
            }
            $measured
        }

        $planPowerBefore = $null
        $planPowerAfter = $null
        if ($PrintRequestOnly) {
            $planPowerBefore = [ordered]@{
                acStatus      = 'connected'
                batterySaver  = $false
                chargePercent = 100
            }
            $planPowerAfter = [ordered]@{
                acStatus      = 'connected'
                batterySaver  = $false
                chargePercent = 100
            }
        } else {
            $planPowerAfterSnap = Get-HostPowerSnapshot
            [void](Test-PowerEligibility -Snapshots @($powerBefore, $planPowerAfterSnap) -ThrowOnIneligible)
            $planPowerBefore = ConvertTo-SteeringPowerEndpoint -Snapshot $powerBefore
            $planPowerAfter = ConvertTo-SteeringPowerEndpoint -Snapshot $planPowerAfterSnap
        }

        $request = [ordered]@{
            schemaVersion = 1
            operation     = 'plan'
            budgetSeconds = $BudgetSeconds
            freeMemoryGiB = $effectiveFreeMem
            powerBefore   = $planPowerBefore
            powerAfter    = $planPowerAfter
            baseAlpha     = $BaseAlpha
        }
        if (-not [string]::IsNullOrWhiteSpace($ExportV1Path)) {
            $request['v1Path'] = $shellPaths.GetUnresolvedProviderPathFromPSPath($ExportV1Path)
        }
        if (-not [string]::IsNullOrWhiteSpace($OutputPath)) {
            $request['v2Path'] = $shellPaths.GetUnresolvedProviderPathFromPSPath($OutputPath)
        }

        [void](Assert-WithinBudget -Tracker $tracker -Stage 'steering-extract-plan')
        $toolsPin = Get-EffectiveSteeringTools
        $steeringReceipt = Invoke-BonsaiToolsJson -Command 'steering-extract' -Request $request `
            -BonsaiToolsPath $toolsPin.PinnedPath -ExpectedToolsSha256 $toolsPin.Sha256 -PrintRequestOnly:$PrintRequestOnly
    }

    'Compare' {
        [void](Assert-WithinBudget -Tracker $tracker -Stage 'teacher-forced-compare')
        if ($ResidualDirectionSpec) {
            throw 'For Compare, supply -ReferenceResidualDirectionPath or -CandidateResidualDirectionPath for each loaded arm.'
        }
        $compareRequest = $null
        if (-not [string]::IsNullOrWhiteSpace($CompareRequestPath)) {
            $cFull = $shellPaths.GetUnresolvedProviderPathFromPSPath($CompareRequestPath)
            if (-not (Test-Path -LiteralPath $cFull -PathType Leaf)) {
                throw "CompareRequestPath file not found: '$cFull'."
            }
            $compareRequest = Get-Content -LiteralPath $cFull -Raw -Encoding UTF8 | ConvertFrom-Json -Depth 64
        } else {
            $effectiveTokens = @(if ($TokenIds.Count -gt 0) {
                @($TokenIds)
            } elseif (-not [string]::IsNullOrWhiteSpace($TokenIdsPath)) {
                $tFull = $shellPaths.GetUnresolvedProviderPathFromPSPath($TokenIdsPath)
                if (-not (Test-Path -LiteralPath $tFull -PathType Leaf)) {
                    throw "TokenIdsPath not found: '$tFull'."
                }
                @(Get-Content -LiteralPath $tFull -Raw -Encoding UTF8 | ConvertFrom-Json -Depth 16)
            } elseif ($PrintRequestOnly) {
                @(1, 2, 3, 4)
            } else {
                throw '-TokenIds or -TokenIdsPath (with 2..16 tokens) is required for live -Operation Compare.'
            })
            if ($effectiveTokens.Count -lt 2 -or $effectiveTokens.Count -gt 16) {
                throw "teacher-forced-compare requires 2..16 tokenIds, got $($effectiveTokens.Count)."
            }

            $resolvedRefDir = if (-not [string]::IsNullOrWhiteSpace($ReferenceDir)) {
                $full = $shellPaths.GetUnresolvedProviderPathFromPSPath($ReferenceDir)
                if (-not $PrintRequestOnly -and -not (Test-Path -LiteralPath $full -PathType Container)) {
                    throw "ReferenceDir directory not found: '$full'."
                }
                $full
            } elseif ($PrintRequestOnly) {
                'C:\External\Captures\compare-reference'
            } else {
                throw '-ReferenceDir is required for live -Operation Compare.'
            }

            $resolvedCandDir = if (-not [string]::IsNullOrWhiteSpace($CandidateDir)) {
                $full = $shellPaths.GetUnresolvedProviderPathFromPSPath($CandidateDir)
                if (-not $PrintRequestOnly -and -not (Test-Path -LiteralPath $full -PathType Container)) {
                    throw "CandidateDir directory not found: '$full'."
                }
                $full
            } elseif ($PrintRequestOnly) {
                'C:\External\Captures\compare-candidate'
            } else {
                throw '-CandidateDir is required for live -Operation Compare.'
            }

            $defaultCheckerSha = if (-not [string]::IsNullOrWhiteSpace($SwiftModelCheckPath) -and (Test-Path -LiteralPath $SwiftModelCheckPath -PathType Leaf)) {
                (Get-FileHash -LiteralPath $SwiftModelCheckPath -Algorithm SHA256).Hash.ToLowerInvariant()
            } else { $null }

            $withSteering = $ReferenceResidualDirectionPath -or $CandidateResidualDirectionPath
            $refStdoutSha = if (-not [string]::IsNullOrWhiteSpace($ReferenceStdoutSha256)) {
                Resolve-HexDigestOrTemplate -Value $ReferenceStdoutSha256 -Length 64 -Label 'ReferenceStdoutSha256' -TemplateSeed 'ref-stdout' -AllowPlaceholder:$PrintRequestOnly
            } elseif (-not $withSteering -and -not $PrintRequestOnly -and (Test-Path -LiteralPath (Join-Path $resolvedRefDir 'stdout.txt') -PathType Leaf)) {
                (Get-FileHash -LiteralPath (Join-Path $resolvedRefDir 'stdout.txt') -Algorithm SHA256).Hash.ToLowerInvariant()
            } else {
                Resolve-HexDigestOrTemplate -Value '' -Length 64 -Label 'ReferenceStdoutSha256' -TemplateSeed 'ref-stdout' -AllowPlaceholder:$PrintRequestOnly
            }

            $candStdoutSha = if (-not [string]::IsNullOrWhiteSpace($CandidateStdoutSha256)) {
                Resolve-HexDigestOrTemplate -Value $CandidateStdoutSha256 -Length 64 -Label 'CandidateStdoutSha256' -TemplateSeed 'cand-stdout' -AllowPlaceholder:$PrintRequestOnly
            } elseif (-not $withSteering -and -not $PrintRequestOnly -and (Test-Path -LiteralPath (Join-Path $resolvedCandDir 'stdout.txt') -PathType Leaf)) {
                (Get-FileHash -LiteralPath (Join-Path $resolvedCandDir 'stdout.txt') -Algorithm SHA256).Hash.ToLowerInvariant()
            } else {
                Resolve-HexDigestOrTemplate -Value '' -Length 64 -Label 'CandidateStdoutSha256' -TemplateSeed 'cand-stdout' -AllowPlaceholder:$PrintRequestOnly
            }

            $refCheckerSha = Resolve-HexDigestOrTemplate -Value $(if ($ReferenceCheckerSha256) { $ReferenceCheckerSha256 } else { $defaultCheckerSha }) `
                -Length 64 -Label 'ReferenceCheckerSha256' -TemplateSeed 'ref-checker' -AllowPlaceholder:$PrintRequestOnly
            $candCheckerSha = Resolve-HexDigestOrTemplate -Value $(if ($CandidateCheckerSha256) { $CandidateCheckerSha256 } else { $defaultCheckerSha }) `
                -Length 64 -Label 'CandidateCheckerSha256' -TemplateSeed 'ref-checker' -AllowPlaceholder:$PrintRequestOnly

            $refCommit = Resolve-HexDigestOrTemplate -Value $ReferenceSourceCommit -Length 40 -Label 'ReferenceSourceCommit' -TemplateSeed 'ref-commit' -AllowPlaceholder:$PrintRequestOnly
            $candCommit = Resolve-HexDigestOrTemplate -Value $CandidateSourceCommit -Length 40 -Label 'CandidateSourceCommit' -TemplateSeed 'ref-commit' -AllowPlaceholder:$PrintRequestOnly

            $renderedDigest = Resolve-HexDigestOrTemplate -Value $RenderedInputSha256 -Length 64 -Label 'RenderedInputSha256' -TemplateSeed 'rendered-input' -AllowPlaceholder:$PrintRequestOnly
            $tokDigest = Resolve-HexDigestOrTemplate -Value $TokenizerMetadataSha256 -Length 64 -Label 'TokenizerMetadataSha256' -TemplateSeed 'tokenizer-metadata' -AllowPlaceholder:$PrintRequestOnly
            $tplDigest = Resolve-HexDigestOrTemplate -Value $TemplateSha256 -Length 64 -Label 'TemplateSha256' -TemplateSeed 'template' -AllowPlaceholder:$PrintRequestOnly

            $compareRequest = [ordered]@{
                schemaVersion           = 1
                sampleId                = $SampleId
                category                = $Category.ToLowerInvariant()
                renderedInputSha256     = $renderedDigest
                tokenizerMetadataSha256 = $tokDigest
                templateSha256          = $tplDigest
                tokenIds                = @($effectiveTokens)
                reference               = [ordered]@{
                    directory         = $resolvedRefDir
                    stdoutSha256      = $refStdoutSha
                    checkerSha256     = $refCheckerSha
                    prismSourceCommit = $refCommit
                    variant           = $ReferenceVariant.ToLowerInvariant()
                }
                candidate               = [ordered]@{
                    directory         = $resolvedCandDir
                    stdoutSha256      = $candStdoutSha
                    checkerSha256     = $candCheckerSha
                    prismSourceCommit = $candCommit
                    variant           = $CandidateVariant.ToLowerInvariant()
                }
            }
            if ($ReferenceResidualDirectionPath) {
                $compareRequest.reference.residualDirectionPath = $shellPaths.GetUnresolvedProviderPathFromPSPath($ReferenceResidualDirectionPath)
            }
            if ($CandidateResidualDirectionPath) {
                $compareRequest.candidate.residualDirectionPath = $shellPaths.GetUnresolvedProviderPathFromPSPath($CandidateResidualDirectionPath)
            }
        }

        $toolsPin = Get-EffectiveSteeringTools
        $compareReceipt = Invoke-BonsaiToolsJson -Command 'teacher-forced-compare' -Request $compareRequest `
            -BonsaiToolsPath $toolsPin.PinnedPath -ExpectedToolsSha256 $toolsPin.Sha256 -PrintRequestOnly:$PrintRequestOnly
    }
}
} finally {
    Remove-PinnedExecutable -PinRecord $pinState.smc
    Remove-PinnedExecutable -PinRecord $pinState.tools
}

$powerAfter = Get-HostPowerSnapshot
$powerCheck = Test-PowerEligibility -Snapshots @($powerBefore, $powerAfter)
$power = [ordered]@{ before = $powerBefore; after = $powerAfter; eligibility = $powerCheck }
try {
    $finalBudget = Assert-WithinBudget -Tracker $tracker -Stage 'summary'
} catch {
    $detail = if ($captureFailure) { $captureFailure.Exception.Message } else { '' }
    throw "$($_.Exception.Message) $detail Power observations $($power | ConvertTo-Json -Compress)"
}

$summary = [ordered]@{
    schemaVersion        = 1
    kind                 = 'weight-editing-steering-pipeline-receipt'
    operation            = $Operation.ToLowerInvariant()
    printRequestOnly     = [bool]$PrintRequestOnly
    budget               = $finalBudget
    power                = $power
    capture              = $captureReceipt
    captureInvocation    = $captureInvocation
    steeringExtract      = $steeringReceipt
    teacherForcedCompare = $compareReceipt
}
if ($captureFailure) {
    $summary.failure = [ordered]@{ stage = 'residual-capture'; message = $captureFailure.Exception.Message }
}

$jsonOut = $summary | ConvertTo-Json -Depth 32
if (-not [string]::IsNullOrWhiteSpace($SummaryOutputPath)) {
    $stream = [System.IO.File]::Open($summaryFile, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write)
    try {
        $bytes = [System.Text.Encoding]::UTF8.GetBytes($jsonOut)
        $stream.Write($bytes, 0, $bytes.Length)
    } finally {
        $stream.Dispose()
    }
}
if ($captureFailure) {
    throw "$($captureFailure.Exception.Message) Power observations $($power | ConvertTo-Json -Compress)"
}
$jsonOut
