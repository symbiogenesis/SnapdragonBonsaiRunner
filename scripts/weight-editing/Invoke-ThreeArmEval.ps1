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
    [ValidateSet('bonsai-2.5-pq2', 'bonsai-2.5-ptq1', 'swift-pq2')]
    [string]$BaseModel = 'bonsai-2.5-pq2',

    [string]$OriginalAdapterPath,
    [string]$EditedAdapterPath,
    [ValidateRange(0.0, 2.0)]
    [double]$AdapterScale = 1.0,
    [ValidateSet('original-edited-sparse', 'counterbalanced')]
    [string]$ArmOrder = 'original-edited-sparse',
    [ValidateRange(1, 8192)]
    [int]$MaxCompletionTokens = 512,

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

$tracker = New-BudgetTracker -BudgetSeconds $BudgetSeconds
$powerSnapshots = [System.Collections.Generic.List[object]]::new()
$powerBefore = Get-HostPowerSnapshot
$powerSnapshots.Add($powerBefore)

$splitManifest = $null
if ($FitPrompts.Count -gt 0 -or $DevelopmentPrompts.Count -gt 0 -or $HeldoutPrompts.Count -gt 0) {
    $splitManifest = New-SplitManifest -Fit $FitPrompts -Development $DevelopmentPrompts -Heldout $HeldoutPrompts
} elseif ($PrintRequestOnly) {
    $splitManifest = New-SplitManifest -Fit @('eval-fit-0') -Development @('eval-dev-0') -Heldout @('eval-heldout-0')
}

$resolvedOrig = if (-not [string]::IsNullOrWhiteSpace($OriginalAdapterPath)) {
    [System.IO.Path]::GetFullPath($OriginalAdapterPath)
} elseif ($PrintRequestOnly) {
    'C:\External\Artifacts\original-dense.gguf'
} else {
    $null
}

$resolvedEdited = if (-not [string]::IsNullOrWhiteSpace($EditedAdapterPath)) {
    [System.IO.Path]::GetFullPath($EditedAdapterPath)
} elseif ($PrintRequestOnly) {
    'C:\External\Artifacts\edited-candidate.gguf'
} else {
    $null
}

# 1. Plan three-arm evaluation
[void](Assert-WithinBudget -Tracker $tracker -Stage 'weight-edit-eval-plan')
$planRequest = Read-OptionalJson -Path $PlanRequestPath -Label 'PlanRequest'
if ($null -eq $planRequest) {
    if (-not $PrintRequestOnly -and ([string]::IsNullOrWhiteSpace($resolvedOrig) -or [string]::IsNullOrWhiteSpace($resolvedEdited))) {
        throw '-OriginalAdapterPath and -EditedAdapterPath (or -PlanRequestPath) are required for live three-arm evaluation.'
    }
    $planRequest = [ordered]@{
        schemaVersion       = 1
        operation           = 'plan'
        baseModel           = $BaseModel
        originalAdapterPath = $resolvedOrig
        editedAdapterPath   = $resolvedEdited
        adapterScale        = $AdapterScale
        armOrder            = $ArmOrder
        arms                = @('original-dense', 'edited-dense', 'edited-sparse')
        maxCompletionTokens = $MaxCompletionTokens
        timeBudgetSeconds   = $BudgetSeconds
    }
    if ($null -ne $splitManifest) {
        $planRequest['heldoutPromptSha256s'] = @($splitManifest.heldout)
        $planRequest['excludedPromptSha256s'] = @($splitManifest.fit + $splitManifest.development)
    }
}

$planReceipt = Invoke-BonsaiToolsJson -Command 'weight-edit-eval' -Request $planRequest `
    -BonsaiToolsPath $BonsaiToolsPath -PrintRequestOnly:$PrintRequestOnly

# 2. Optional per-arm execution with before/after power + budget enforcement
$armOrderList = @('original-dense', 'edited-dense', 'edited-sparse')
if ($ArmOrder -eq 'counterbalanced') {
    $armOrderList = @('original-dense', 'edited-dense', 'edited-sparse', 'edited-sparse', 'edited-dense', 'original-dense')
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
            elapsedSeconds = [Math]::Round($armSw.Elapsed.TotalSeconds, 3)
            exitCode       = $execResult.exitCode
            powerBefore    = $armPowerBefore
            powerAfter     = $armPowerAfter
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
    $scoreRequest = [ordered]@{
        schemaVersion       = 1
        operation           = 'score'
        baseModel           = $BaseModel
        originalAdapterPath = $resolvedOrig
        editedAdapterPath   = $resolvedEdited
        adapterScale        = $AdapterScale
        powerEligibility    = $powerEligibility
        armObservations     = @($armObservations)
    }
}

$scoreReceipt = Invoke-BonsaiToolsJson -Command 'weight-edit-eval' -Request $scoreRequest `
    -BonsaiToolsPath $BonsaiToolsPath -PrintRequestOnly:$PrintRequestOnly

$finalBudget = Assert-WithinBudget -Tracker $tracker -Stage 'summary'

$summary = [ordered]@{
    schemaVersion    = 1
    kind             = 'weight-editing-three-arm-eval-receipt'
    printRequestOnly = [bool]$PrintRequestOnly
    baseModel        = $BaseModel
    armOrder         = $ArmOrder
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
