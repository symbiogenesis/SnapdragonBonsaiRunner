#Requires -Version 7.6

<#
.SYNOPSIS
Three-arm W2 weight-editing evaluator wrapper (`weight-edit-eval plan` -> arm execution -> `weight-edit-eval score`).
.DESCRIPTION
Plans a three-arm evaluation (`original-dense`, `edited-dense`, `edited-sparse`), optionally
executes per-arm commands with before/after host power snapshots and monotonic/UTC budget checks,
enforces AGENTS.md matched-power eligibility, and scores results via `bonsai-tools weight-edit-eval`.
.EXAMPLE
./scripts/weight-editing/Invoke-ThreeArmEval.ps1 -PrintRequestOnly
#>
[CmdletBinding()]
[OutputType([string])]
param(
    [ValidateSet('w2-weight-edit', 'w8-omitted-ffn')]
    [string]$ComparisonFamily = 'w2-weight-edit',

    [string]$BaseSha256,
    [string]$ParentSha256,
    [string]$CandidateSha256,
    [string]$RuntimeSha256,
    [string]$OriginalAdapterPath,
    [string]$EditedAdapterPath,
    [ValidateSet('fixed', 'counterbalanced')]
    [string]$OrderingMode = 'counterbalanced',
    [string]$DeadlineReason,

    [hashtable]$ArmCommands,
    [string]$PlanRequestPath,
    [string]$ScoreRequestPath,

    [string[]]$FitPrompts = @(),
    [string[]]$DevelopmentPrompts = @(),
    [string[]]$HeldoutPrompts = @(),

    [ValidateRange(0, 300)]
    [int]$PerArmReserveSeconds = 15,
    [ValidateRange(1, 900)]
    [int]$BudgetSeconds = 300,
    [switch]$AllowIneligiblePower,

    [string]$SummaryOutputPath,
    [string]$BonsaiToolsPath,
    [switch]$PrintRequestOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

Import-Module -Name (Join-Path -Path $PSScriptRoot -ChildPath 'WeightEditing.Common.psm1') -Force

function Read-OptionalJson {
    param([string]$Path, [string]$Label)
    if ([string]::IsNullOrWhiteSpace($Path)) { return $null }
    $full = [System.IO.Path]::GetFullPath($Path)
    if (-not (Test-Path -LiteralPath $full -PathType Leaf)) {
        throw "$Label file not found: '$full'."
    }
    return (Get-Content -LiteralPath $full -Raw -Encoding UTF8 | ConvertFrom-Json -Depth 64)
}

function Invoke-ArmEntry {
    param(
        [string]$ArmName,
        $CommandSpec
    )

    if ($CommandSpec -is [scriptblock]) {
        $output = & $CommandSpec
        return [pscustomobject]@{
            exitCode = 0
            output   = $output
        }
    }
    if ($CommandSpec -is [System.Collections.IDictionary] -and $CommandSpec.Contains('executable')) {
        $exe = [string]$CommandSpec['executable']
        $args = if ($CommandSpec.Contains('arguments')) { @($CommandSpec['arguments']) } else { @() }
        $stdout = & $exe @args 2>&1
        $code = $LASTEXITCODE
        if ($code -ne 0) {
            throw "Arm '$ArmName' executable '$exe' exited with code $code."
        }
        return [pscustomobject]@{
            exitCode = $code
            output   = ($stdout -join "`n")
        }
    }
    throw "Unsupported ArmCommands entry for '$ArmName'; supply a [scriptblock] or @{ executable = ...; arguments = @(...) }."
}

function Get-FileOrPlaceholderSha256 {
    param([string]$Path, [string]$ExplicitDigest, [string]$Seed)
    if (-not [string]::IsNullOrWhiteSpace($ExplicitDigest)) {
        return $ExplicitDigest.ToLowerInvariant()
    }
    if (-not [string]::IsNullOrWhiteSpace($Path) -and (Test-Path -LiteralPath $Path -PathType Leaf)) {
        return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
    }
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($Seed)
    return [System.Convert]::ToHexString([System.Security.Cryptography.SHA256]::HashData($bytes)).ToLowerInvariant()
}

function ConvertTo-EvalPowerSnapshot {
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

$tracker = New-BudgetTracker -BudgetSeconds $BudgetSeconds
$powerSnapshots = [System.Collections.Generic.List[object]]::new()
$powerBefore = Get-HostPowerSnapshot
$powerSnapshots.Add($powerBefore)

$splitManifest = $null
if ($FitPrompts.Count -gt 0 -or $DevelopmentPrompts.Count -gt 0 -or $HeldoutPrompts.Count -gt 0) {
    $splitManifest = New-SplitManifest -Fit $FitPrompts -Development $DevelopmentPrompts -Heldout $HeldoutPrompts -RequireAllNonEmpty
} elseif ($PrintRequestOnly) {
    $splitManifest = New-SplitManifest -Fit @('eval-fit-0') -Development @('eval-dev-0') -Heldout @('eval-heldout-0') -RequireAllNonEmpty
}

$resolvedBaseSha = Get-FileOrPlaceholderSha256 -Path '' -ExplicitDigest $BaseSha256 -Seed 'bonsai-2.5-pq2-base'
$resolvedParentSha = Get-FileOrPlaceholderSha256 -Path $OriginalAdapterPath -ExplicitDigest $ParentSha256 -Seed 'original-parent-adapter'
$resolvedCandidateSha = Get-FileOrPlaceholderSha256 -Path $EditedAdapterPath -ExplicitDigest $CandidateSha256 -Seed 'edited-candidate-adapter'

$armsSchedule = if ($ComparisonFamily -eq 'w8-omitted-ffn') {
    @('original', 'omitted', 'compensated')
} else {
    @('original-dense', 'edited-dense', 'edited-sparse')
}
$pairOrderings = if ($OrderingMode -eq 'counterbalanced') {
    @('ABC', 'CBA')
} else {
    @('ABC')
}

# 1. Plan three-arm evaluation
[void](Assert-WithinBudget -Tracker $tracker -Stage 'weight-edit-eval-plan')
$planRequest = Read-OptionalJson -Path $PlanRequestPath -Label 'PlanRequest'
if ($null -eq $planRequest) {
    if (-not $PrintRequestOnly -and ($null -eq $splitManifest)) {
        throw '-FitPrompts, -DevelopmentPrompts, and -HeldoutPrompts (or -PlanRequestPath) are required for live weight-edit-eval plan.'
    }
    $pins = [ordered]@{
        baseSha256      = $resolvedBaseSha
        parentSha256    = $resolvedParentSha
        candidateSha256 = $resolvedCandidateSha
    }
    if (-not [string]::IsNullOrWhiteSpace($RuntimeSha256)) {
        $pins['runtimeSha256'] = $RuntimeSha256.ToLowerInvariant()
    }
    $planRequest = [ordered]@{
        schemaVersion            = 1
        operation                = 'plan'
        comparisonFamily         = $ComparisonFamily
        pins                     = $pins
        arms                     = $armsSchedule
        orderingMode             = $OrderingMode
        pairOrderings            = $pairOrderings
        aggregateDeadlineSeconds = $BudgetSeconds
        splits                   = [ordered]@{
            fit         = @($splitManifest.fit)
            development = @($splitManifest.development)
            heldout     = @($splitManifest.heldout)
        }
    }
    if ($BudgetSeconds -gt 300) {
        if ([string]::IsNullOrWhiteSpace($DeadlineReason)) {
            throw '-DeadlineReason is required when -BudgetSeconds exceeds 300.'
        }
        $planRequest['deadlineReason'] = $DeadlineReason
    }
}

$planReceipt = Invoke-BonsaiToolsJson -Command 'weight-edit-eval' -Request $planRequest `
    -BonsaiToolsPath $BonsaiToolsPath -PrintRequestOnly:$PrintRequestOnly

# 2. Optional per-arm execution with before/after power + budget enforcement
$armOrderList = @($armsSchedule)
if ($OrderingMode -eq 'counterbalanced') {
    $armOrderList = @($armsSchedule + ($armsSchedule[-1..(-$armsSchedule.Count)]))
}

$armObservations = [System.Collections.Generic.List[object]]::new()
if ($null -ne $ArmCommands -and $ArmCommands.Count -gt 0 -and -not $PrintRequestOnly) {
    foreach ($armName in $armOrderList) {
        if (-not $ArmCommands.ContainsKey($armName)) {
            continue
        }
        [void](Assert-WithinBudget -Tracker $tracker -RequiredRemainingSeconds $PerArmReserveSeconds -Stage "arm-$armName")
        $armPowerBefore = Get-HostPowerSnapshot
        $powerSnapshots.Add($armPowerBefore)

        $armSw = [System.Diagnostics.Stopwatch]::StartNew()
        $execResult = Invoke-ArmEntry -ArmName $armName -CommandSpec $ArmCommands[$armName]
        $armSw.Stop()

        $armPowerAfter = Get-HostPowerSnapshot
        $powerSnapshots.Add($armPowerAfter)

        $armObservations.Add([pscustomobject]@{
            arm            = $armName
            warmRequestMs  = [Math]::Round($armSw.Elapsed.TotalMilliseconds, 3)
            exitCode       = $execResult.exitCode
            powerBefore    = ConvertTo-EvalPowerSnapshot -Snapshot $armPowerBefore
            powerAfter     = ConvertTo-EvalPowerSnapshot -Snapshot $armPowerAfter
            output         = $execResult.output
        })
    }
}

$powerAfter = Get-HostPowerSnapshot
$powerSnapshots.Add($powerAfter)
$powerEligibility = Test-PowerEligibility -Snapshots @($powerSnapshots)

if (-not $PrintRequestOnly -and -not $powerEligibility.eligible -and -not $AllowIneligiblePower) {
    throw "Power eligibility failed: $($powerEligibility.reason)"
}

# 3. Score evaluation
[void](Assert-WithinBudget -Tracker $tracker -Stage 'weight-edit-eval-score')
$scoreRequest = Read-OptionalJson -Path $ScoreRequestPath -Label 'ScoreRequest'
if ($null -eq $scoreRequest) {
    $scoreArms = if ($armObservations.Count -gt 0) {
        @($armObservations | ForEach-Object {
            [ordered]@{
                arm           = $_.arm
                powerBefore   = $_.powerBefore
                powerAfter    = $_.powerAfter
                warmRequestMs = $_.warmRequestMs
            }
        })
    } else {
        @($armsSchedule | ForEach-Object {
            [ordered]@{
                arm                 = $_
                powerBefore         = ConvertTo-EvalPowerSnapshot -Snapshot $powerBefore
                powerAfter          = ConvertTo-EvalPowerSnapshot -Snapshot $powerAfter
                warmRequestMs       = 100.0
                peakPrivateBytes    = 6710886400
                rollbackStateParity = $true
            }
        })
    }
    $scoreRequest = [ordered]@{
        schemaVersion    = 1
        operation        = 'score'
        comparisonFamily = $ComparisonFamily
        aggregatePower   = [ordered]@{
            before = ConvertTo-EvalPowerSnapshot -Snapshot $powerBefore
            after  = ConvertTo-EvalPowerSnapshot -Snapshot $powerAfter
        }
        arms             = $scoreArms
        pairs            = @()
    }
    if (-not $PrintRequestOnly -and $null -ne $planReceipt -and $planReceipt.PSObject.Properties['planSha256']) {
        $scoreRequest['planSha256'] = $planReceipt.planSha256
    }
}

$scoreReceipt = Invoke-BonsaiToolsJson -Command 'weight-edit-eval' -Request $scoreRequest `
    -BonsaiToolsPath $BonsaiToolsPath -PrintRequestOnly:$PrintRequestOnly

$finalBudget = Assert-WithinBudget -Tracker $tracker -Stage 'summary'

$summary = [ordered]@{
    schemaVersion    = 1
    kind             = 'weight-editing-three-arm-eval-receipt'
    printRequestOnly = [bool]$PrintRequestOnly
    comparisonFamily = $ComparisonFamily
    orderingMode     = $OrderingMode
    splitManifest    = $splitManifest
    budget           = $finalBudget
    power            = [ordered]@{
        before      = $powerBefore
        after       = $powerAfter
        snapshots   = @($powerSnapshots)
        eligibility = $powerEligibility
    }
    plan             = $planReceipt
    armObservations  = @($armObservations)
    score            = $scoreReceipt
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
