#Requires -Version 7.6

<#
.SYNOPSIS
Three-arm W2/W8 weight-editing evaluator wrapper (`weight-edit-eval execute` or `plan` -> arm execution -> `score`).
.DESCRIPTION
Plans or executes a three-arm evaluation (`original-dense`/`edited-dense`/`edited-sparse` for W2, or
`original`/`omitted`/`compensated` for W8), enforces before/after host power snapshots and monotonic/UTC
budget checks, aggregates counterbalanced repeated-arm runs into one ArmObservation per unique arm,
and scores non-empty paired observations via `bonsai-tools weight-edit-eval`.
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
    [string]$CheckerSha256,
    [string]$CommonAdapterSha256,
    [string]$BaseModelPath,
    [string]$OriginalAdapterPath,
    [string]$EditedAdapterPath,
    [ValidateSet('fixed', 'counterbalanced')]
    [string]$OrderingMode = 'counterbalanced',
    [string]$DeadlineReason,

    [switch]$UseNativeExecute,
    [string]$SwiftModelCheckPath,
    [string]$CompactedFfnPlanPath,
    [string]$FfnCompensationPath,
    [ValidateSet('auto', 'scalar', 'neon')]
    [string]$Backend = 'auto',
    [ValidateRange(0, 18)]
    [int]$RowWorkers = 0,
    [int[]]$Tokens = @(1, 2, 3, 4),
    [string]$EvidenceDir,
    [double]$AdapterScale = 1.0,
    [string]$WeightRepresentation = 'pq2',
    [string]$PromptsPath,
    [hashtable]$ArmRollbackParity,

    [hashtable]$ArmCommands,
    [string]$PlanRequestPath,
    [string]$ScoreRequestPath,
    [string]$ExecuteRequestPath,
    [string]$PairsPath,
    [string]$ArmObservationsPath,
    [string]$AggregatePowerPath,
    [Nullable[bool]]$InfrastructureValid,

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
    [string]$ExpectedToolsSha256,
    [switch]$PrintRequestOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

Import-Module -Name (Join-Path -Path $PSScriptRoot -ChildPath 'WeightEditing.Common.psm1') -Force -DisableNameChecking

function Read-OptionalJson {
    param([string]$Path, [string]$Label)
    if ([string]::IsNullOrWhiteSpace($Path)) { return $null }
    $full = [System.IO.Path]::GetFullPath($Path)
    if (-not (Test-Path -LiteralPath $full -PathType Leaf)) {
        throw "$Label file not found: '$full'."
    }
    return (Get-Content -LiteralPath $full -Raw -Encoding UTF8 | ConvertFrom-Json -Depth 64)
}

function Resolve-ExistingFilePath {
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

function Resolve-PinnedDigest {
    param(
        [string]$ExplicitDigest,
        [string]$FilePath,
        [string]$Seed,
        [string]$DigestLabel,
        [string]$ParamHint,
        [switch]$AllowPlaceholder
    )
    if (-not [string]::IsNullOrWhiteSpace($ExplicitDigest)) {
        $lower = $ExplicitDigest.ToLowerInvariant()
        if ($lower -cnotmatch '^[0-9a-f]{64}$') {
            throw "$DigestLabel must be a 64-character lowercase hex SHA-256 digest."
        }
        return $lower
    }
    if (-not [string]::IsNullOrWhiteSpace($FilePath)) {
        $full = [System.IO.Path]::GetFullPath($FilePath)
        if (Test-Path -LiteralPath $full -PathType Leaf) {
            return (Get-FileHash -LiteralPath $full -Algorithm SHA256).Hash.ToLowerInvariant()
        }
        if (-not $AllowPlaceholder) {
            throw "$DigestLabel file not found: '$full'."
        }
    }
    if ($AllowPlaceholder) {
        $bytes = [System.Text.Encoding]::UTF8.GetBytes($Seed)
        return [System.Convert]::ToHexString([System.Security.Cryptography.SHA256]::HashData($bytes)).ToLowerInvariant()
    }
    throw "$DigestLabel is required in live mode ($ParamHint)."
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

function Try-ParseArmJsonMetrics {
    param([string]$OutputText)
    if ([string]::IsNullOrWhiteSpace($OutputText)) { return $null }
    $lines = @($OutputText -split "`r?`n" | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
    $parsed = [ordered]@{}
    for ($i = $lines.Count - 1; $i -ge 0; $i--) {
        $line = $lines[$i].Trim()
        if (-not $line.StartsWith('{')) { continue }
        try {
            $obj = $line | ConvertFrom-Json -Depth 32
            foreach ($prop in @('graphIdentity', 'coldStartupMs', 'warmRequestMs', 'peakPrivateBytes', 'workingSetBytes', 'factorPayloadBytes', 'ggufBytes', 'rollbackStateParity', 'numericalCheck')) {
                if (-not $parsed.Contains($prop) -and $obj.PSObject.Properties[$prop] -and $null -ne $obj.$prop) {
                    $parsed[$prop] = $obj.$prop
                }
            }
            if (-not $parsed.Contains('graphIdentity') -and $obj.PSObject.Properties['identity'] -and -not [string]::IsNullOrWhiteSpace([string]$obj.identity)) {
                $parsed['graphIdentity'] = [string]$obj.identity
            }
            if (-not $parsed.Contains('warmRequestMs') -and $obj.PSObject.Properties['evaluation_milliseconds'] -and $null -ne $obj.evaluation_milliseconds) {
                $parsed['warmRequestMs'] = [double]$obj.evaluation_milliseconds
            }
        } catch {
            # Ignore non-JSON lines emitted on stdout/stderr.
        }
    }
    if ($parsed.Count -eq 0) { return $null }
    return [pscustomobject]$parsed
}

function Invoke-ArmEntry {
    param(
        [string]$ArmName,
        $CommandSpec
    )

    if ($CommandSpec -is [scriptblock]) {
        $output = & $CommandSpec
        $outText = if ($output -is [System.Array]) { ($output -join "`n") } elseif ($null -ne $output) { [string]$output } else { '' }
        return [pscustomobject]@{
            exitCode = 0
            output   = $output
            metrics  = (Try-ParseArmJsonMetrics -OutputText $outText)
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
        $outText = ($stdout -join "`n")
        return [pscustomobject]@{
            exitCode = $code
            output   = $outText
            metrics  = (Try-ParseArmJsonMetrics -OutputText $outText)
        }
    }
    throw "Unsupported ArmCommands entry for '$ArmName'; supply a [scriptblock] or @{ executable = ...; arguments = @(...) }."
}

function Build-SwiftModelCheckArmSpec {
    param(
        [string]$ArmName,
        [string]$SwiftModelCheckExe,
        [string]$ModelFile,
        [string]$OrigAdapter,
        [string]$EditAdapter,
        [string]$CompactedPlan,
        [string]$FfnComp,
        [string]$RunEvidenceDir,
        [string]$MatvecBackend,
        [int]$Workers,
        [int[]]$TokenIds,
        [double]$Scale,
        [string]$Representation = 'pq2'
    )

    $args = [System.Collections.Generic.List[string]]::new()
    switch ($Representation) {
        { $_ -cin @('pq2', 'PQ2_0', 'Bonsai-2.5-PQ2_0') } {
            $args.Add('--bonsai-2-5')
            $args.Add('pq2')
        }
        { $_ -cin @('ptq1', 'current-repacked-PTQ1_0', 'Bonsai-2.5-PTQ1_0') } {
            $args.Add('--bonsai-2-5')
            $args.Add('ptq1')
        }
        { $_ -cin @('2.5bpw', '3.0bpw', '2.0bpw') } {
            $args.Add('--nariq')
            $args.Add($Representation)
        }
        default {
            throw "Unsupported WeightRepresentation '$Representation'."
        }
    }
    if ($Workers -gt 0) {
        $args.Add('--row-workers')
        $args.Add("$Workers")
    }
    if ($ArmName -cin @('original', 'omitted', 'compensated') -and $OrigAdapter) {
        $args.Add('--multi-rank-adapter')
        $args.Add("${OrigAdapter}:${Scale}")
    }
    switch ($ArmName) {
        'original-dense' {
            $args.Add('--multi-rank-adapter')
            $args.Add("${OrigAdapter}:${Scale}")
        }
        'edited-dense' {
            $args.Add('--multi-rank-adapter')
            $args.Add("${EditAdapter}:${Scale}")
        }
        'edited-sparse' {
            $args.Add('--multi-rank-adapter')
            $args.Add("${EditAdapter}:${Scale}")
            $args.Add('--multi-rank-adapter-sparse-a')
        }
        'original' {
            # Unmodified baseline FFN
        }
        'omitted' {
            if (-not [string]::IsNullOrWhiteSpace($CompactedPlan)) {
                $args.Add('--compacted-ffn-plan')
                $args.Add($CompactedPlan)
            }
        }
        'compensated' {
            if (-not [string]::IsNullOrWhiteSpace($CompactedPlan)) {
                $args.Add('--compacted-ffn-plan')
                $args.Add($CompactedPlan)
            }
            if (-not [string]::IsNullOrWhiteSpace($FfnComp)) {
                $args.Add('--ffn-compensation')
                $args.Add($FfnComp)
            }
        }
    }

    $args.Add('forward')
    $args.Add($ModelFile)
    $args.Add($RunEvidenceDir)
    $args.Add($MatvecBackend)
    $args.Add(($TokenIds -join ','))

    return @{
        executable = $SwiftModelCheckExe
        arguments  = $args.ToArray()
    }
}

$tracker = New-BudgetTracker -BudgetSeconds $BudgetSeconds
$powerSnapshots = [System.Collections.Generic.List[object]]::new()
$powerBefore = Get-HostPowerSnapshot
$powerSnapshots.Add($powerBefore)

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

$splitManifest = $null
if ($FitPrompts.Count -gt 0 -or $DevelopmentPrompts.Count -gt 0 -or $HeldoutPrompts.Count -gt 0) {
    $splitManifest = New-SplitManifest -Fit $FitPrompts -Development $DevelopmentPrompts -Heldout $HeldoutPrompts -RequireAllNonEmpty
} elseif ($PrintRequestOnly) {
    $splitManifest = New-SplitManifest -Fit @('eval-fit-0') -Development @('eval-dev-0') -Heldout @('eval-heldout-0') -RequireAllNonEmpty
}

$needsPlanPins = ($UseNativeExecute -and [string]::IsNullOrWhiteSpace($ExecuteRequestPath)) -or
    (-not $UseNativeExecute -and [string]::IsNullOrWhiteSpace($PlanRequestPath))
$resolvedBaseSha = $null
$resolvedParentSha = $null
$resolvedCandidateSha = $null
$resolvedRuntimeSha = $null

if ($needsPlanPins) {
    if ($UseNativeExecute -and -not $PrintRequestOnly -and
        (-not $BaseSha256 -or -not $ParentSha256 -or -not $CandidateSha256 -or -not $CheckerSha256)) {
        throw 'Supply the reviewed BaseSha256, ParentSha256, CandidateSha256 and CheckerSha256 for native execution.'
    }
    $parentPinPath = if ($ComparisonFamily -eq 'w8-omitted-ffn') { $CompactedFfnPlanPath } else { $OriginalAdapterPath }
    $candidatePinPath = if ($ComparisonFamily -eq 'w8-omitted-ffn') { $FfnCompensationPath } else { $EditedAdapterPath }
    $resolvedBaseSha = Resolve-PinnedDigest -ExplicitDigest $BaseSha256 -FilePath $BaseModelPath `
        -Seed 'bonsai-2.5-pq2-base' -DigestLabel 'pins.baseSha256' `
        -ParamHint 'supply -BaseSha256 or -BaseModelPath' -AllowPlaceholder:$PrintRequestOnly
    $resolvedParentSha = Resolve-PinnedDigest -ExplicitDigest $ParentSha256 -FilePath $parentPinPath `
        -Seed 'original-parent-adapter' -DigestLabel 'pins.parentSha256' `
        -ParamHint 'supply -ParentSha256 or -OriginalAdapterPath' -AllowPlaceholder:$PrintRequestOnly
    $resolvedCandidateSha = Resolve-PinnedDigest -ExplicitDigest $CandidateSha256 -FilePath $candidatePinPath `
        -Seed 'edited-candidate-adapter' -DigestLabel 'pins.candidateSha256' `
        -ParamHint 'supply -CandidateSha256 or -EditedAdapterPath' -AllowPlaceholder:$PrintRequestOnly
    if (-not [string]::IsNullOrWhiteSpace($RuntimeSha256)) {
        $resolvedRuntimeSha = $RuntimeSha256.ToLowerInvariant()
        if ($resolvedRuntimeSha -cnotmatch '^[0-9a-f]{64}$') {
            throw 'RuntimeSha256 must be a 64-character lowercase hex SHA-256 digest.'
        }
    }
}

$resolvedCompactedPlan = if (-not [string]::IsNullOrWhiteSpace($CompactedFfnPlanPath)) {
    Resolve-ExistingFilePath -Path $CompactedFfnPlanPath -Label 'CompactedFfnPlanPath' -TemplateDefault '' -AllowPlaceholder:$PrintRequestOnly
} else { $null }
$resolvedFfnComp = if (-not [string]::IsNullOrWhiteSpace($FfnCompensationPath)) {
    Resolve-ExistingFilePath -Path $FfnCompensationPath -Label 'FfnCompensationPath' -TemplateDefault '' -AllowPlaceholder:$PrintRequestOnly
} else { $null }

$pinState = @{ tools = $null; smc = $null }
function Get-EffectiveEvalTools {
    if ($PrintRequestOnly) {
        return [pscustomobject]@{ PinnedPath = $BonsaiToolsPath; Sha256 = $ExpectedToolsSha256 }
    }
    if ($null -eq $pinState.tools) {
        $pinState.tools = Resolve-PinnedBonsaiToolsExe -BonsaiToolsPath $BonsaiToolsPath -ExpectedSha256 $ExpectedToolsSha256
    }
    return $pinState.tools
}

try {
if ($UseNativeExecute) {
    [void](Assert-WithinBudget -Tracker $tracker -Stage 'weight-edit-eval-execute')
    $executeRequest = Read-OptionalJson -Path $ExecuteRequestPath -Label 'ExecuteRequest'
    $resolvedSmc = if (-not [string]::IsNullOrWhiteSpace($SwiftModelCheckPath) -or $null -eq $executeRequest) {
        Resolve-ExistingFilePath -Path $SwiftModelCheckPath -Label 'SwiftModelCheckPath' `
            -TemplateDefault 'C:\External\Tools\swift_model_check.exe' -AllowPlaceholder:$PrintRequestOnly
    } else { $null }

    if ($null -eq $executeRequest) {
        if (-not $PrintRequestOnly -and ($null -eq $splitManifest)) {
            throw '-FitPrompts, -DevelopmentPrompts, and -HeldoutPrompts (or -ExecuteRequestPath) are required for live weight-edit-eval execute.'
        }
        $pins = [ordered]@{
            baseSha256      = $resolvedBaseSha
            parentSha256    = $resolvedParentSha
            candidateSha256 = $resolvedCandidateSha
            checkerSha256   = Resolve-PinnedDigest -ExplicitDigest $CheckerSha256 -Seed 'prebuilt-checker' -DigestLabel 'pins.checkerSha256' -ParamHint 'supply -CheckerSha256' -AllowPlaceholder:$PrintRequestOnly
        }
        if ($ComparisonFamily -eq 'w8-omitted-ffn' -and $OriginalAdapterPath) {
            $pins['commonAdapterSha256'] = Resolve-PinnedDigest -ExplicitDigest $CommonAdapterSha256 -Seed 'common-adapter' -DigestLabel 'pins.commonAdapterSha256' -ParamHint 'supply -CommonAdapterSha256' -AllowPlaceholder:$PrintRequestOnly
        }
        if (-not [string]::IsNullOrWhiteSpace($resolvedRuntimeSha)) {
            $pins['runtimeSha256'] = $resolvedRuntimeSha
        }
        $executeRequest = [ordered]@{
            schemaVersion            = 1
            operation                = 'execute'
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
            swiftModelCheckPath      = $resolvedSmc
        }
        if ($BudgetSeconds -gt 300) {
            if ([string]::IsNullOrWhiteSpace($DeadlineReason)) {
                throw '-DeadlineReason is required when -BudgetSeconds exceeds 300.'
            }
            $executeRequest['deadlineReason'] = $DeadlineReason
        }
        $executeRequest['modelPath'] = Resolve-ExistingFilePath -Path $BaseModelPath -Label 'BaseModelPath' `
            -TemplateDefault 'C:\External\Models\Ternary-Bonsai-2.5-27B-PQ2_0.gguf' -AllowPlaceholder:$PrintRequestOnly
        $executeRequest['weightRepresentation'] = $WeightRepresentation
        $executeRequest['backend'] = $Backend
        if ($RowWorkers -gt 0) {
            $executeRequest['rowWorkers'] = $RowWorkers
        }
        $resolvedEvidenceDir = if (-not [string]::IsNullOrWhiteSpace($EvidenceDir)) {
            $evFull = [System.IO.Path]::GetFullPath($EvidenceDir)
            if (-not $PrintRequestOnly -and -not (Test-Path -LiteralPath $evFull -PathType Container)) {
                throw "EvidenceDir directory does not exist: '$evFull'."
            }
            $evFull
        } elseif ($PrintRequestOnly) {
            'C:\External\Evidence\weight-edit-eval'
        } else {
            throw '-EvidenceDir is required for live weight-edit-eval execute.'
        }
        $executeRequest['evidenceDirectory'] = $resolvedEvidenceDir
        if ($ComparisonFamily -eq 'w2-weight-edit' -or -not [string]::IsNullOrWhiteSpace($OriginalAdapterPath)) {
            $executeRequest['parentAdapterPath'] = Resolve-ExistingFilePath -Path $OriginalAdapterPath -Label 'OriginalAdapterPath' `
                -TemplateDefault 'C:\External\Artifacts\original-adapter.gguf' -AllowPlaceholder:$PrintRequestOnly
            $executeRequest['adapterScale'] = $AdapterScale
        }
        if ($ComparisonFamily -eq 'w2-weight-edit') {
            $executeRequest['candidateAdapterPath'] = Resolve-ExistingFilePath -Path $EditedAdapterPath -Label 'EditedAdapterPath' `
                -TemplateDefault 'C:\External\Artifacts\edited-adapter.gguf' -AllowPlaceholder:$PrintRequestOnly
        } elseif (-not [string]::IsNullOrWhiteSpace($EditedAdapterPath)) {
            throw '-EditedAdapterPath cannot be specified when ComparisonFamily is w8-omitted-ffn.'
        }
        if ($ComparisonFamily -eq 'w8-omitted-ffn') {
            $executeRequest['compactedFfnPlanPath'] = Resolve-ExistingFilePath -Path $CompactedFfnPlanPath -Label 'CompactedFfnPlanPath' `
                -TemplateDefault 'C:\External\Artifacts\compacted-ffn.json' -AllowPlaceholder:$PrintRequestOnly
            $executeRequest['ffnCompensationPath'] = Resolve-ExistingFilePath -Path $FfnCompensationPath -Label 'FfnCompensationPath' `
                -TemplateDefault 'C:\External\Artifacts\ffn-comp.json' -AllowPlaceholder:$PrintRequestOnly
        } else {
            if ($null -ne $resolvedCompactedPlan) { $executeRequest['compactedFfnPlanPath'] = $resolvedCompactedPlan }
            if ($null -ne $resolvedFfnComp) { $executeRequest['ffnCompensationPath'] = $resolvedFfnComp }
        }
        $execPrompts = if (-not [string]::IsNullOrWhiteSpace($PromptsPath)) {
            @(Read-OptionalJson -Path $PromptsPath -Label 'PromptsPath')
        } elseif ($PrintRequestOnly) {
            @(
                [ordered]@{
                    promptId  = 'template-prompt-0'
                    category  = 'reasoning'
                    groupId   = 'template-group-0'
                    tokenIds  = @($Tokens)
                }
            )
        } else {
            throw '-PromptsPath is required for live weight-edit-eval execute.'
        }
        $executeRequest['prompts'] = $execPrompts
    } else {
        if ($null -ne $resolvedSmc) {
            $executeRequest | Add-Member -NotePropertyName 'swiftModelCheckPath' -NotePropertyValue $resolvedSmc -Force
        }
        if ($null -ne $resolvedCompactedPlan) {
            $executeRequest | Add-Member -NotePropertyName 'compactedFfnPlanPath' -NotePropertyValue $resolvedCompactedPlan -Force
        }
        if ($null -ne $resolvedFfnComp) {
            $executeRequest | Add-Member -NotePropertyName 'ffnCompensationPath' -NotePropertyValue $resolvedFfnComp -Force
        }
    }
    if ($null -ne $ArmRollbackParity -and $ArmRollbackParity.Count -gt 0) {
        if ($executeRequest -is [System.Collections.IDictionary]) {
            $executeRequest['armRollbackParity'] = $ArmRollbackParity
        } else {
            $executeRequest | Add-Member -NotePropertyName 'armRollbackParity' -NotePropertyValue $ArmRollbackParity -Force
        }
    }

    if (-not $PrintRequestOnly -and $null -ne $resolvedSmc -and (Test-MutableCargoTargetPath -Path $resolvedSmc)) {
        $pinState.smc = Protect-RevisionExecutable -ExecutablePath $resolvedSmc -ExpectedSha256 $CheckerSha256
        if ($executeRequest -is [System.Collections.IDictionary]) {
            $executeRequest['swiftModelCheckPath'] = $pinState.smc.PinnedPath
        } else {
            $executeRequest | Add-Member -NotePropertyName 'swiftModelCheckPath' -NotePropertyValue $pinState.smc.PinnedPath -Force
        }
    }

    $toolsPin = Get-EffectiveEvalTools
    $executeReceipt = Invoke-BonsaiToolsJson -Command 'weight-edit-eval' -Request $executeRequest `
        -BonsaiToolsPath $toolsPin.PinnedPath -ExpectedToolsSha256 $toolsPin.Sha256 -PrintRequestOnly:$PrintRequestOnly

    $powerAfter = Get-HostPowerSnapshot
    $powerSnapshots.Add($powerAfter)
    $powerEligibility = Test-PowerEligibility -Snapshots @($powerSnapshots)
    if (-not $PrintRequestOnly -and -not $powerEligibility.eligible -and -not $AllowIneligiblePower) {
        throw "Power eligibility failed: $($powerEligibility.reason)"
    }
    $finalBudget = Assert-WithinBudget -Tracker $tracker -Stage 'summary'

    $summary = [ordered]@{
        schemaVersion    = 1
        kind             = 'weight-editing-three-arm-eval-receipt'
        mode             = 'native-execute'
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
        execute          = $executeReceipt
        plan             = $null
        armObservations  = @()
        score            = $null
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
    return
}

# Fail closed before starting plan/execution if live score inputs are missing or invalid.
$preloadedScoreRequest = Read-OptionalJson -Path $ScoreRequestPath -Label 'ScoreRequest'
$preloadedPairs = $null
if (-not $UseNativeExecute -and -not $PrintRequestOnly) {
    if ($null -ne $preloadedScoreRequest) {
        $seenScoreArms = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::Ordinal)
        foreach ($sa in @($preloadedScoreRequest.arms)) {
            if (-not $seenScoreArms.Add([string]$sa.arm)) {
                throw "ScoreRequest contains duplicate arm observation for '$($sa.arm)'."
            }
        }
        if (@($preloadedScoreRequest.pairs).Count -eq 0) {
            throw 'ScoreRequest must contain at least one paired observation.'
        }
    } else {
        $hasArmSource = ($null -ne $ArmCommands -and $ArmCommands.Count -gt 0) -or
            (-not [string]::IsNullOrWhiteSpace($ArmObservationsPath)) -or
            (-not [string]::IsNullOrWhiteSpace($SwiftModelCheckPath))
        if (-not $hasArmSource) {
            throw 'Live weight-edit-eval score requires real arm observations via -ArmCommands, -SwiftModelCheckPath, -ArmObservationsPath, or -ScoreRequestPath.'
        }
        if ([string]::IsNullOrWhiteSpace($PairsPath)) {
            throw 'Live weight-edit-eval score requires non-empty paired observations via -PairsPath or -ScoreRequestPath.'
        }
        $loadedPairsPre = Read-OptionalJson -Path $PairsPath -Label 'Pairs'
        $rawPairsPre = if ($loadedPairsPre -is [System.Array]) { @($loadedPairsPre) }
            elseif ($loadedPairsPre.PSObject.Properties['pairs']) { @($loadedPairsPre.pairs) }
            else { @($loadedPairsPre) }
        if ($rawPairsPre.Count -eq 0) {
            throw "-PairsPath '$PairsPath' contains zero paired observations."
        }
        $preloadedPairs = $rawPairsPre
    }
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
    if (-not [string]::IsNullOrWhiteSpace($resolvedRuntimeSha)) {
        $pins['runtimeSha256'] = $resolvedRuntimeSha
    }
    if ($CheckerSha256) { $pins['checkerSha256'] = $CheckerSha256 }
    if ($CommonAdapterSha256) { $pins['commonAdapterSha256'] = $CommonAdapterSha256 }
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

$toolsPin = Get-EffectiveEvalTools
$planReceipt = Invoke-BonsaiToolsJson -Command 'weight-edit-eval' -Request $planRequest `
    -BonsaiToolsPath $toolsPin.PinnedPath -ExpectedToolsSha256 $toolsPin.Sha256 -PrintRequestOnly:$PrintRequestOnly

# 2. Per-arm execution with before/after power + budget enforcement
$armOrderList = @($armsSchedule)
if ($OrderingMode -eq 'counterbalanced') {
    $armOrderList = @($armsSchedule + ($armsSchedule[-1..(-$armsSchedule.Count)]))
}

$plannedSwiftArmCommands = [System.Collections.Generic.List[object]]::new()
$effectiveArmCommands = $ArmCommands
$useSwiftModelCheck = ($null -eq $effectiveArmCommands -or $effectiveArmCommands.Count -eq 0) -and -not [string]::IsNullOrWhiteSpace($SwiftModelCheckPath)
$swiftLaunchCtx = $null
if ($useSwiftModelCheck) {
    $resolvedSmc = Resolve-ExistingFilePath -Path $SwiftModelCheckPath -Label 'SwiftModelCheckPath' `
        -TemplateDefault 'C:\External\Tools\swift_model_check.exe' -AllowPlaceholder:$PrintRequestOnly
    $resolvedModel = Resolve-ExistingFilePath -Path $BaseModelPath -Label 'BaseModelPath' `
        -TemplateDefault 'C:\External\Models\Ternary-Bonsai-2.5-27B-PQ2_0.gguf' -AllowPlaceholder:$PrintRequestOnly
    $resolvedOrigAdapter = if ($ComparisonFamily -eq 'w2-weight-edit' -or $OriginalAdapterPath) {
        Resolve-ExistingFilePath -Path $OriginalAdapterPath -Label 'OriginalAdapterPath' `
            -TemplateDefault 'C:\External\Artifacts\original-adapter.gguf' -AllowPlaceholder:$PrintRequestOnly
    } else { '' }
    $resolvedEditAdapter = if ($ComparisonFamily -eq 'w2-weight-edit') {
        Resolve-ExistingFilePath -Path $EditedAdapterPath -Label 'EditedAdapterPath' `
            -TemplateDefault 'C:\External\Artifacts\edited-adapter.gguf' -AllowPlaceholder:$PrintRequestOnly
    } else { '' }

    $baseEvidence = if (-not [string]::IsNullOrWhiteSpace($EvidenceDir)) {
        [System.IO.Path]::GetFullPath($EvidenceDir)
    } elseif ($PrintRequestOnly) {
        'C:\External\Evidence\three-arm'
    } else {
        throw '-EvidenceDir is required when executing arms via -SwiftModelCheckPath.'
    }

    $swiftLaunchCtx = @{
        smc          = $resolvedSmc
        model        = $resolvedModel
        origAdapter  = $resolvedOrigAdapter
        editAdapter  = $resolvedEditAdapter
        baseEvidence = $baseEvidence
    }

    $seqIndex = 0
    foreach ($armName in $armOrderList) {
        $runEvidence = Join-Path -Path $baseEvidence -ChildPath "arm-$armName-r$seqIndex"
        $spec = Build-SwiftModelCheckArmSpec -ArmName $armName -SwiftModelCheckExe $resolvedSmc `
            -ModelFile $resolvedModel -OrigAdapter $resolvedOrigAdapter -EditAdapter $resolvedEditAdapter `
            -CompactedPlan $resolvedCompactedPlan -FfnComp $resolvedFfnComp -RunEvidenceDir $runEvidence `
            -MatvecBackend $Backend -Workers $RowWorkers -TokenIds $Tokens -Scale $AdapterScale `
            -Representation $WeightRepresentation
        $plannedSwiftArmCommands.Add([pscustomobject]@{
            arm        = $armName
            orderIndex = $seqIndex
            executable = $spec.executable
            arguments  = @($spec.arguments)
        })
        $seqIndex++
    }
}

$rawArmExecutions = [System.Collections.Generic.List[object]]::new()
if (($useSwiftModelCheck -or ($null -ne $effectiveArmCommands -and $effectiveArmCommands.Count -gt 0)) -and -not $PrintRequestOnly) {
    if ($useSwiftModelCheck -and (Test-MutableCargoTargetPath -Path $swiftLaunchCtx.smc)) {
        $pinState.smc = Protect-RevisionExecutable -ExecutablePath $swiftLaunchCtx.smc -ExpectedSha256 $CheckerSha256
        $swiftLaunchCtx.smc = $pinState.smc.PinnedPath
    }
    $seqIndex = 0
    foreach ($armName in $armOrderList) {
        $commandSpec = if ($useSwiftModelCheck) {
            $runEvidence = Join-Path -Path $swiftLaunchCtx.baseEvidence -ChildPath "arm-$armName-r$seqIndex"
            if (-not (Test-Path -LiteralPath $runEvidence -PathType Container)) {
                [void](New-Item -Path $runEvidence -ItemType Directory -Force)
            }
            Build-SwiftModelCheckArmSpec -ArmName $armName -SwiftModelCheckExe $swiftLaunchCtx.smc `
                -ModelFile $swiftLaunchCtx.model -OrigAdapter $swiftLaunchCtx.origAdapter -EditAdapter $swiftLaunchCtx.editAdapter `
                -CompactedPlan $resolvedCompactedPlan -FfnComp $resolvedFfnComp -RunEvidenceDir $runEvidence `
                -MatvecBackend $Backend -Workers $RowWorkers -TokenIds $Tokens -Scale $AdapterScale `
                -Representation $WeightRepresentation
        } elseif ($effectiveArmCommands.ContainsKey($armName)) {
            $effectiveArmCommands[$armName]
        } else {
            $null
        }
        if ($null -eq $commandSpec) {
            continue
        }
        [void](Assert-WithinBudget -Tracker $tracker -RequiredRemainingSeconds $PerArmReserveSeconds -Stage "arm-$armName-$seqIndex")
        $armPowerBefore = Get-HostPowerSnapshot
        $powerSnapshots.Add($armPowerBefore)

        $armSw = [System.Diagnostics.Stopwatch]::StartNew()
        $execResult = Invoke-ArmEntry -ArmName $armName -CommandSpec $commandSpec
        $armSw.Stop()

        $armPowerAfter = Get-HostPowerSnapshot
        $powerSnapshots.Add($armPowerAfter)

        $obsItem = [ordered]@{
            arm           = $armName
            orderIndex    = $seqIndex
            warmRequestMs = [Math]::Round($armSw.Elapsed.TotalMilliseconds, 3)
            exitCode      = $execResult.exitCode
            powerBefore   = ConvertTo-EvalPowerSnapshot -Snapshot $armPowerBefore
            powerAfter    = ConvertTo-EvalPowerSnapshot -Snapshot $armPowerAfter
            output        = $execResult.output
        }
        if ($null -ne $execResult.metrics) {
            foreach ($prop in $execResult.metrics.PSObject.Properties) {
                $obsItem[$prop.Name] = $prop.Value
            }
        }
        $rawArmExecutions.Add([pscustomobject]$obsItem)
        $seqIndex++
    }
}

$powerAfter = Get-HostPowerSnapshot
$powerSnapshots.Add($powerAfter)
$powerEligibility = Test-PowerEligibility -Snapshots @($powerSnapshots)

if ($rawArmExecutions.Count -gt 0 -and -not $PrintRequestOnly -and -not $powerEligibility.eligible -and -not $AllowIneligiblePower) {
    throw "Power eligibility failed: $($powerEligibility.reason)"
}

# 3. Aggregate arm observations (1 ArmObservation per unique arm) and score
[void](Assert-WithinBudget -Tracker $tracker -Stage 'weight-edit-eval-score')
$aggregatedArmObservations = @()
if (-not [string]::IsNullOrWhiteSpace($ArmObservationsPath)) {
    $loadedArms = Read-OptionalJson -Path $ArmObservationsPath -Label 'ArmObservations'
    $armList = if ($loadedArms -is [System.Array]) { @($loadedArms) }
        elseif ($loadedArms.PSObject.Properties['arms']) { @($loadedArms.arms) }
        else { @($loadedArms) }
    $aggregatedArmObservations = @(Merge-ArmObservations -Observations $armList -ArmOrder $armsSchedule)
} elseif ($rawArmExecutions.Count -gt 0) {
    $aggregatedArmObservations = @(Merge-ArmObservations -Observations $rawArmExecutions.ToArray() -ArmOrder $armsSchedule)
}

$scoreRequest = $preloadedScoreRequest
if ($null -eq $scoreRequest) {
    if (-not $PrintRequestOnly) {
        if ($aggregatedArmObservations.Count -eq 0) {
            throw 'Live weight-edit-eval score requires real arm observations via -ArmCommands, -SwiftModelCheckPath, -ArmObservationsPath, or -ScoreRequestPath.'
        }
        if ([string]::IsNullOrWhiteSpace($PairsPath)) {
            throw 'Live weight-edit-eval score requires non-empty paired observations via -PairsPath or -ScoreRequestPath.'
        }
    }

    $scoreArms = if ($aggregatedArmObservations.Count -gt 0) {
        $aggregatedArmObservations
    } else {
        # Dry-run template only (-PrintRequestOnly)
        @($armsSchedule | ForEach-Object {
            [ordered]@{
                arm         = $_
                powerBefore = ConvertTo-EvalPowerSnapshot -Snapshot $powerBefore
                powerAfter  = ConvertTo-EvalPowerSnapshot -Snapshot $powerAfter
            }
        })
    }

    $scorePairs = @()
    if ($null -ne $preloadedPairs) {
        $scorePairs = $preloadedPairs
    } elseif (-not [string]::IsNullOrWhiteSpace($PairsPath)) {
        $loadedPairs = Read-OptionalJson -Path $PairsPath -Label 'Pairs'
        $rawPairs = if ($loadedPairs -is [System.Array]) { @($loadedPairs) }
            elseif ($loadedPairs.PSObject.Properties['pairs']) { @($loadedPairs.pairs) }
            else { @($loadedPairs) }
        if ($rawPairs.Count -eq 0) {
            throw "-PairsPath '$PairsPath' contains zero paired observations."
        }
        $scorePairs = $rawPairs
    } elseif ($PrintRequestOnly) {
        $scorePairs = @(
            [ordered]@{
                pairId                   = 'template-pair-0'
                ordering                 = $pairOrderings[0]
                category                 = 'dialogue'
                groupId                  = 'template-group-0'
                baselineArm              = $armsSchedule[0]
                candidateArm             = $armsSchedule[-1]
                baselineComplete         = $true
                candidateComplete        = $true
                rollbackParity           = $true
                numericalTolerancePassed = $true
                rubricRatings            = @(
                    [ordered]@{
                        dimension      = 'adherence'
                        baselineScore  = 4
                        candidateScore = 4
                    }
                )
            }
        )
    }

    $capturePower = Read-OptionalJson -Path $AggregatePowerPath -Label 'CapturedAggregatePower'
    if ($null -eq $capturePower) {
        $capturePower = [ordered]@{ before = @{ acStatus = 'unknown' }; after = @{ acStatus = 'unknown' } }
    }
    $scoreRequest = [ordered]@{
        schemaVersion    = 1
        operation        = 'score'
        comparisonFamily = $ComparisonFamily
        aggregatePower   = $capturePower
        arms             = @($scoreArms)
        pairs            = @($scorePairs)
    }
    if (-not $PrintRequestOnly -and $null -ne $planReceipt -and $planReceipt.PSObject.Properties['planSha256']) {
        $scoreRequest['planSha256'] = $planReceipt.planSha256
        $scoreRequest['frozenPlan'] = $planRequest
    }
    if ($null -ne $InfrastructureValid) { $scoreRequest['infrastructureValid'] = $InfrastructureValid }
}

$toolsPin = Get-EffectiveEvalTools
$scoreReceipt = Invoke-BonsaiToolsJson -Command 'weight-edit-eval' -Request $scoreRequest `
    -BonsaiToolsPath $toolsPin.PinnedPath -ExpectedToolsSha256 $toolsPin.Sha256 -PrintRequestOnly:$PrintRequestOnly

$finalBudget = Assert-WithinBudget -Tracker $tracker -Stage 'summary'

$summary = [ordered]@{
    schemaVersion    = 1
    kind             = 'weight-editing-three-arm-eval-receipt'
    mode             = 'plan-and-score'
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
    swiftArmCommands = @($plannedSwiftArmCommands)
    armExecutions    = @($rawArmExecutions)
    armObservations  = @($aggregatedArmObservations)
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
} finally {
    Remove-PinnedExecutable -PinRecord $pinState.smc
    Remove-PinnedExecutable -PinRecord $pinState.tools
}
