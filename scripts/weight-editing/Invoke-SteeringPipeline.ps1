#Requires -Version 7.6

<#
.SYNOPSIS
Pure-Rust surgical steering vector extraction, inspection, and bounded AC X2 planning wrapper.
.DESCRIPTION
Wraps `bonsai-tools steering-extract` across `Extract`, `Inspect`, and `Plan` operations using
WeightEditing.Common.psm1 budget tracking and host power snapshots, with zero Python.
.EXAMPLE
./scripts/weight-editing/Invoke-SteeringPipeline.ps1 -Operation Extract -Rank 2 -CastGate -PrintRequestOnly
#>
[CmdletBinding()]
[OutputType([string])]
param(
    [ValidateSet('Extract', 'Inspect', 'Plan')]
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

    [string]$InspectPath,

    [string]$ExpectedSha256,

    [ValidateRange(1, 900)]
    [int]$BudgetSeconds = 300,

    [Nullable[double]]$FreeMemoryGiB = $null,

    [string]$SummaryOutputPath,

    [string]$BonsaiToolsPath,

    [switch]$PrintRequestOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

Import-Module -Name (Join-Path -Path $PSScriptRoot -ChildPath 'WeightEditing.Common.psm1') -Force

function Assert-FiniteDouble {
    param(
        [double]$Value,
        [string]$Name
    )
    if ([double]::IsNaN($Value) -or [double]::IsInfinity($Value)) {
        throw "$Name must be a finite number."
    }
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
        $full = [System.IO.Path]::GetFullPath($p)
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

$tracker = New-BudgetTracker -BudgetSeconds $BudgetSeconds
$powerBefore = Get-HostPowerSnapshot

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

$request = $null

switch ($Operation) {
    'Extract' {
        $resolvedOutput = if (-not [string]::IsNullOrWhiteSpace($OutputPath)) {
            [System.IO.Path]::GetFullPath($OutputPath)
        } elseif ($PrintRequestOnly) {
            'C:\External\Artifacts\steering-bundle.sb2str02'
        } else {
            throw '-OutputPath is required for -Operation Extract.'
        }

        $posPaths = if ($PositiveCapturePaths.Count -gt 0) {
            Resolve-CapturePathList -Paths $PositiveCapturePaths -Label 'PositiveCapturePaths' -RequireExisting:(-not $PrintRequestOnly)
        } elseif ($PrintRequestOnly) {
            @('C:\External\Captures\positive.sb2cap01')
        } else {
            throw '-PositiveCapturePaths is required for live -Operation Extract.'
        }

        $negPaths = if ($NegativeCapturePaths.Count -gt 0) {
            Resolve-CapturePathList -Paths $NegativeCapturePaths -Label 'NegativeCapturePaths' -RequireExisting:(-not $PrintRequestOnly)
        } elseif ($PrintRequestOnly) {
            @('C:\External\Captures\negative.sb2cap01')
        } else {
            throw '-NegativeCapturePaths is required for live -Operation Extract.'
        }

        $request = [ordered]@{
            schemaVersion         = 1
            operation             = 'extract'
            positiveCapturePaths  = @($posPaths)
            negativeCapturePaths  = @($negPaths)
            rank                  = $Rank
            biproject             = $Biproject
            siteMask              = $SiteMask
            depthCurve            = $DepthCurve
            baseAlpha             = $BaseAlpha
            rectified             = $Rectified
            castGate              = [bool]$CastGate
            withdrawalTokens      = $WithdrawalTokens
            defaultNormPreserving = $DefaultNormPreserving
            outputPath            = $resolvedOutput
        }

        if ($PreserveCapturePaths.Count -gt 0) {
            $presPaths = Resolve-CapturePathList -Paths $PreserveCapturePaths -Label 'PreserveCapturePaths' -RequireExisting:(-not $PrintRequestOnly)
            $request['preserveCapturePaths'] = @($presPaths)
        }
        if ($null -ne $NullSpaceRidge) {
            $request['nullSpaceRidge'] = [double]$NullSpaceRidge
        }
        if ($null -ne $LayerMin) {
            $request['layerMin'] = [int]$LayerMin
        }
        if ($null -ne $LayerMax) {
            $request['layerMax'] = [int]$LayerMax
        }
        if ($null -ne $PeakLayer) {
            $request['peakLayer'] = [double]$PeakLayer
        }
        if ($null -ne $Sigma) {
            $request['sigma'] = [double]$Sigma
        }
        if ($null -ne $ThresholdQuantile) {
            $request['thresholdQuantile'] = [double]$ThresholdQuantile
        }
        if ($null -ne $CastThresholdQuantile) {
            $request['castThresholdQuantile'] = [double]$CastThresholdQuantile
        }
        if (-not [string]::IsNullOrWhiteSpace($ExportV1Path)) {
            $resolvedV1 = [System.IO.Path]::GetFullPath($ExportV1Path)
            if ($resolvedV1 -eq $resolvedOutput) {
                throw 'ExportV1Path must differ from OutputPath.'
            }
            $request['exportV1Path'] = $resolvedV1
        }
    }
    'Inspect' {
        $resolvedInspect = if (-not [string]::IsNullOrWhiteSpace($InspectPath)) {
            $full = [System.IO.Path]::GetFullPath($InspectPath)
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
            $request['v1Path'] = [System.IO.Path]::GetFullPath($ExportV1Path)
        }
        if (-not [string]::IsNullOrWhiteSpace($OutputPath)) {
            $request['v2Path'] = [System.IO.Path]::GetFullPath($OutputPath)
        }
    }
}

[void](Assert-WithinBudget -Tracker $tracker -Stage "steering-extract-$($Operation.ToLowerInvariant())")
$steeringReceipt = Invoke-BonsaiToolsJson -Command 'steering-extract' -Request $request `
    -BonsaiToolsPath $BonsaiToolsPath -PrintRequestOnly:$PrintRequestOnly

$powerAfter = Get-HostPowerSnapshot
$powerCheck = Test-PowerEligibility -Snapshots @($powerBefore, $powerAfter)
$finalBudget = Assert-WithinBudget -Tracker $tracker -Stage 'summary'

$summary = [ordered]@{
    schemaVersion    = 1
    kind             = 'weight-editing-steering-pipeline-receipt'
    operation        = $Operation.ToLowerInvariant()
    printRequestOnly = [bool]$PrintRequestOnly
    budget           = $finalBudget
    power            = [ordered]@{
        before      = $powerBefore
        after       = $powerAfter
        eligibility = $powerCheck
    }
    steeringExtract  = $steeringReceipt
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
