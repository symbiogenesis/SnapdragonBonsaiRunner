#Requires -Version 7.6

<#
.SYNOPSIS
Self-contained verification suite for scripts/weight-editing/*.ps1 and *.psm1.
.DESCRIPTION
Validates PowerShell 7.6+ syntax and #Requires directives via the language parser,
exercises unit tests for WeightEditing.Common.psm1, tests -PrintRequestOnly execution
of all four workflow scripts, and runs tools/ci/check_owned_languages.ps1.
.EXAMPLE
pwsh -NoLogo -NoProfile -File scripts/weight-editing/Test-WeightEditingScripts.ps1
#>
[CmdletBinding()]
param(
    [string]$RepoRoot = (Split-Path -LiteralPath (Split-Path -LiteralPath $PSScriptRoot))
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

$passedCount = 0

function Assert-True {
    param([bool]$Condition, [string]$Message)
    if (-not $Condition) {
        throw "Assertion failed: $Message"
    }
}

function Assert-Throws {
    param([scriptblock]$Action, [string]$ExpectedPattern, [string]$Message)
    $threw = $false
    $caughtMsg = ''
    try {
        & $Action
    } catch {
        $threw = $true
        $caughtMsg = $_.Exception.Message
    }
    if (-not $threw) {
        throw "Expected exception was not thrown: $Message"
    }
    if (-not [string]::IsNullOrWhiteSpace($ExpectedPattern) -and $caughtMsg -notmatch $ExpectedPattern) {
        throw "Exception message '$caughtMsg' did not match '$ExpectedPattern' ($Message)."
    }
}

function Invoke-TestCase {
    param([string]$Name, [scriptblock]$Body)
    & $Body
    $script:passedCount++
    Write-Output "[PASS] $Name"
}

$resolvedRoot = [System.IO.Path]::GetFullPath($RepoRoot)
$scriptsDir = Join-Path -Path $resolvedRoot -ChildPath 'scripts/weight-editing'

# 1. AST parse & #Requires -Version 7.6 check on every .ps1/.psm1 in scripts/weight-editing/
Invoke-TestCase -Name 'AST parse and #Requires -Version 7.6 check' -Body {
    $files = @(Get-ChildItem -LiteralPath $scriptsDir -File | Where-Object { $_.Extension -in @('.ps1', '.psm1') } | Sort-Object Name)
    Assert-True ($files.Count -ge 6) "Expected at least 6 script/module files, found $($files.Count)."
    foreach ($file in $files) {
        $tokens = $null
        $parseErrors = $null
        $ast = [System.Management.Automation.Language.Parser]::ParseFile($file.FullName, [ref]$tokens, [ref]$parseErrors)
        Assert-True ($parseErrors.Count -eq 0) "$($file.Name) had parse errors: $($parseErrors | Out-String)"
        Assert-True ($null -ne $ast.ScriptRequirements) "$($file.Name) is missing #Requires directive."
        Assert-True ($ast.ScriptRequirements.RequiredPSVersion -ge [version]'7.6') "$($file.Name) must require PowerShell >= 7.6."
    }
}

# 2. Import module
Import-Module -Name (Join-Path -Path $scriptsDir -ChildPath 'WeightEditing.Common.psm1') -Force

# 3. Split manifest & disjointness unit tests
Invoke-TestCase -Name 'New-SplitManifest and Test-SplitDisjointness valid splits' -Body {
    $manifest = New-SplitManifest -Fit @('fit-a', 'fit-b') -Development @('dev-a') -Heldout @('heldout-a') -RequireAllNonEmpty
    Assert-True ($manifest.disjoint -eq $true) 'Manifest should report disjoint.'
    Assert-True ($manifest.counts.fit -eq 2) 'Fit count should be 2.'
    Assert-True ($manifest.counts.development -eq 1) 'Dev count should be 1.'
    Assert-True ($manifest.counts.heldout -eq 1) 'Heldout count should be 1.'
    foreach ($d in @($manifest.fit + $manifest.development + $manifest.heldout)) {
        Assert-True ($d -cmatch '^[0-9a-f]{64}$') "Digest '$d' must be canonical lowercase 64-hex."
    }
    $check = Test-SplitDisjointness -Manifest $manifest
    Assert-True ($check.disjoint -eq $true) 'Manifest check should succeed.'
}

Invoke-TestCase -Name 'New-SplitManifest -FromFiles computes file byte digests' -Body {
    $tmpDir = Join-Path -Path ([System.IO.Path]::GetTempPath()) -ChildPath ("wt_split_" + [Guid]::NewGuid().ToString('N'))
    [void](New-Item -Path $tmpDir -ItemType Directory -Force)
    try {
        $f1 = Join-Path $tmpDir 'fit.txt'
        $f2 = Join-Path $tmpDir 'dev.txt'
        $f3 = Join-Path $tmpDir 'hold.txt'
        [System.IO.File]::WriteAllText($f1, 'prompt-fit', [System.Text.UTF8Encoding]::new($false))
        [System.IO.File]::WriteAllText($f2, 'prompt-dev', [System.Text.UTF8Encoding]::new($false))
        [System.IO.File]::WriteAllText($f3, 'prompt-hold', [System.Text.UTF8Encoding]::new($false))
        $mFiles = New-SplitManifest -Fit @($f1) -Development @($f2) -Heldout @($f3) -FromFiles -RequireAllNonEmpty
        $mText = New-SplitManifest -Fit @('prompt-fit') -Development @('prompt-dev') -Heldout @('prompt-hold') -RequireAllNonEmpty
        Assert-True ($mFiles.fit[0] -ceq $mText.fit[0]) 'File digest must match UTF-8 text digest.'
        Assert-True ($mFiles.inventories.heldoutSha256 -ceq $mText.inventories.heldoutSha256) 'Inventory digest must match.'
    } finally {
        Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}

Invoke-TestCase -Name 'Split disjointness fails closed on overlap and uppercase digests' -Body {
    Assert-Throws -Message 'fit/development overlap' -ExpectedPattern 'disjointness violation' -Action {
        [void](New-SplitManifest -Fit @('shared-prompt') -Development @('shared-prompt') -Heldout @('unique-holdout'))
    }
    Assert-Throws -Message 'development/heldout overlap' -ExpectedPattern 'disjointness violation' -Action {
        [void](New-SplitManifest -Fit @('unique-fit') -Development @('shared-dev-hold') -Heldout @('shared-dev-hold'))
    }
    $upper = ('A' * 64)
    Assert-Throws -Message 'uppercase digest rejection' -ExpectedPattern 'noncanonical SHA-256' -Action {
        [void](Test-SplitDisjointness -FitSha256s @($upper))
    }
}

# 4. Power snapshot and eligibility unit tests
Invoke-TestCase -Name 'Get-HostPowerSnapshot returns well-typed snapshot' -Body {
    $snap = Get-HostPowerSnapshot
    Assert-True ($null -ne $snap) 'Snapshot must not be null.'
    Assert-True (($snap.acConnected -is [bool]) -or ($snap.acConnected -ceq 'unknown')) 'acConnected must be bool or unknown.'
    Assert-True (($snap.batterySaver -is [bool]) -or ($snap.batterySaver -ceq 'unknown')) 'batterySaver must be bool or unknown.'
    $parsedTs = [DateTimeOffset]::MinValue
    Assert-True ([DateTimeOffset]::TryParse($snap.timestampUtc, [ref]$parsedTs)) 'timestampUtc must parse as DateTimeOffset.'
}

Invoke-TestCase -Name 'Test-PowerEligibility enforces matched non-unknown power' -Body {
    $ac1 = [pscustomobject]@{ acConnected = $true; batterySaver = $false; chargePercent = 100 }
    $ac2 = [pscustomobject]@{ acConnected = $true; batterySaver = $false; chargePercent = 99 }
    $bat = [pscustomobject]@{ acConnected = $false; batterySaver = $false; chargePercent = 80 }
    $unk = [pscustomobject]@{ acConnected = 'unknown'; batterySaver = 'unknown'; chargePercent = $null }
    $bsOn = [pscustomobject]@{ acConnected = $false; batterySaver = $true; chargePercent = 20 }

    $ok = Test-PowerEligibility -Snapshots @($ac1, $ac2)
    Assert-True ($ok.eligible -eq $true) 'Matched AC snapshots should be eligible.'

    $mismatch = Test-PowerEligibility -Snapshots @($ac1, $bat)
    Assert-True ($mismatch.eligible -eq $false -and $mismatch.mismatched -eq $true) 'AC/battery mismatch must be ineligible.'

    $unknown = Test-PowerEligibility -Snapshots @($ac1, $unk)
    Assert-True ($unknown.eligible -eq $false -and $unknown.unknownPresent -eq $true) 'Unknown snapshot must be ineligible.'

    $bsFlip = Test-PowerEligibility -Snapshots @($bat, $bsOn)
    Assert-True ($bsFlip.eligible -eq $false) 'Battery saver flip must be ineligible.'

    Assert-Throws -Message 'ThrowOnIneligible' -ExpectedPattern 'unknown|changed' -Action {
        [void](Test-PowerEligibility -Snapshots @($unk) -ThrowOnIneligible)
    }
}

# 5. Budget tracker unit tests
Invoke-TestCase -Name 'New-BudgetTracker and Assert-WithinBudget enforce bounds' -Body {
    $tracker = New-BudgetTracker -BudgetSeconds 300 -CeilingSeconds 900
    $check = Assert-WithinBudget -Tracker $tracker -RequiredRemainingSeconds 1 -Stage 'unit-check'
    Assert-True ($check.withinBudget -eq $true) 'Fresh 300s budget should have >= 1s remaining.'

    Assert-Throws -Message 'Exceed ceiling > 900s' -Action {
        [void](New-BudgetTracker -BudgetSeconds 901)
    }
    Assert-Throws -Message 'Insufficient remaining budget' -ExpectedPattern 'Insufficient remaining budget' -Action {
        [void](Assert-WithinBudget -Tracker $tracker -RequiredRemainingSeconds 301 -Stage 'too-big')
    }
    $expired = [pscustomobject]@{
        budgetSeconds         = 1
        ceilingSeconds        = 900
        reserveCleanupSeconds = 0
        startedUtc            = [DateTimeOffset]::UtcNow.AddSeconds(-5)
        stopwatch             = [System.Diagnostics.Stopwatch]::StartNew()
    }
    Assert-Throws -Message 'Expired UTC budget' -ExpectedPattern 'Execution budget exceeded' -Action {
        [void](Assert-WithinBudget -Tracker $expired -Stage 'expired')
    }
}

# 6. Resolve-BonsaiToolsExe & Invoke-BonsaiToolsJson -DryRun
Invoke-TestCase -Name 'Resolve-BonsaiToolsExe fails clearly on missing binary and Invoke-BonsaiToolsJson -DryRun succeeds' -Body {
    Assert-Throws -Message 'Missing explicit path' -ExpectedPattern 'was not found' -Action {
        [void](Resolve-BonsaiToolsExe -BonsaiToolsPath 'C:\NonExistent\bonsai-tools-missing.exe')
    }
    $dry = Invoke-BonsaiToolsJson -Command 'ffn-plan' -Request @{ schemaVersion = 1 } -DryRun
    Assert-True ($dry.status -ceq 'dry-run') 'DryRun status expected.'
    Assert-True ($dry.command -ceq 'ffn-plan') 'DryRun command mismatch.'
}

# 7. -PrintRequestOnly end-to-end checks for all 4 workflow scripts
Invoke-TestCase -Name 'Invoke-LpWeightPatch.ps1 -PrintRequestOnly (PDLP + fold-patch + refit-a)' -Body {
    $lpScript = Join-Path -Path $scriptsDir -ChildPath 'Invoke-LpWeightPatch.ps1'
    $outFold = (& $lpScript -PrintRequestOnly -SolverMode 'pdlp-preconditioned' -NullSpacePreserveRidge 1e-4 `
        -PostFitAction 'fold-patch' -IncludeVerifyEditReplay) | ConvertFrom-Json -Depth 32
    Assert-True ($outFold.printRequestOnly -eq $true) 'Expected printRequestOnly=true.'
    Assert-True ($outFold.fit.request.controls.solverMode -ceq 'pdlp-preconditioned') 'Expected pdlp-preconditioned solverMode.'
    Assert-True ([double]$outFold.fit.request.controls.nullSpacePreserveRidge -eq 1e-4) 'Expected nullSpacePreserveRidge.'
    Assert-True ($outFold.postFit.request.operation -ceq 'fold-patch') 'Expected fold-patch request.'
    Assert-True ($outFold.verifyAdapter.request.operation -ceq 'verify-adapter') 'Expected verify-adapter request.'
    Assert-True ($outFold.verifyEditReplay.request.operation -ceq 'verify-edit-replay') 'Expected verify-edit-replay request.'

    $outRefit = (& $lpScript -PrintRequestOnly -SolverMode 'vanilla-pdhg' -PostFitAction 'refit-a') | ConvertFrom-Json -Depth 32
    Assert-True ($outRefit.fit.request.controls.solverMode -ceq 'vanilla-pdhg') 'Expected vanilla-pdhg solverMode.'
    Assert-True ($outRefit.postFit.request.operation -ceq 'refit-a') 'Expected refit-a request.'
}

Invoke-TestCase -Name 'Invoke-AdapterSweep.ps1 -PrintRequestOnly across all 5 modes' -Body {
    $sweepScript = Join-Path -Path $scriptsDir -ChildPath 'Invoke-AdapterSweep.ps1'

    $orca = (& $sweepScript -Mode OrcaBand -Operation create -LayerMin 20 -LayerMax 47 -KeepNumerator 1 -KeepDenominator 2 `
        -FamilyScales @{ ffn_down = 1.0 } -LayerGains @{ 31 = 1.25 } -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($orca.edit.command -ceq 'adapter-edit') 'OrcaBand should target adapter-edit.'
    Assert-True ($orca.verifyAdapter.request.operation -ceq 'verify-adapter') 'OrcaBand create should include verify-adapter.'

    $mr = (& $sweepScript -Mode MultiRankEdit -TargetMaxRank 16 -DepthGainStart 0.8 -DepthGainEnd 1.2 -DepthGainCurve cosine `
        -AlphaEditNullSpaceRidge 0.01 -OrthogonalizeAgainstRankOnePath 'C:\External\orca.gguf' `
        -LayerGains @{ 31 = 1.1 } -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($mr.edit.request.operation -ceq 'edit-adapter') 'MultiRankEdit should target edit-adapter.'
    Assert-True ($mr.edit.request.editConfig.depthGainCurve -ceq 'cosine') 'DepthGainCurve mismatch.'
    Assert-True ([double]$mr.edit.request.editConfig.layerGains.'31' -eq 1.1) 'MultiRankEdit layerGains mismatch.'

    $realloc = (& $sweepScript -Mode ReallocateRanks -PreserveUnmeasured -RequireSmaller -MaxRank 16 -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($realloc.edit.request.operation -ceq 'reallocate-ranks') 'ReallocateRanks should target reallocate-ranks.'

    $refit = (& $sweepScript -Mode RefitA -RefitMethod aligned-lp-fold -KeepNumerator 1 -KeepDenominator 2 -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($refit.edit.request.operation -ceq 'refit-a') 'RefitA should target refit-a.'
    Assert-True ($refit.edit.request.refitAConfig.sites.Count -eq 1) 'RefitA should include sites array.'

    $speech = (& $sweepScript -Mode SpeechLora -Operation prune -SpeechTarget tts -KeepNumerator 1 -KeepDenominator 2 -SparseA -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($speech.edit.command -ceq 'speech-lora') 'SpeechLora should target speech-lora.'
    Assert-True ($speech.edit.request.operation -ceq 'prune') 'SpeechLora operation mismatch.'
    Assert-True ($speech.edit.request.sparseA -eq $true) 'SpeechLora sparseA expected.'
}

Invoke-TestCase -Name 'Invoke-FfnOmissionPipeline.ps1 -PrintRequestOnly (v1 and v2)' -Body {
    $ffnScript = Join-Path -Path $scriptsDir -ChildPath 'Invoke-FfnOmissionPipeline.ps1'

    $v1 = (& $ffnScript -PlanSchemaVersion 1 -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($v1.ffnPlan.request.schemaVersion -eq 1) 'Expected ffn-plan v1.'
    Assert-True ($v1.calibrationManifest.command -ceq 'calibration-manifest') 'Expected calibration-manifest.'
    Assert-True ($v1.ffnSurrogate.request.schemaVersion -eq 2) 'Expected ffn-surrogate schemaVersion 2.'

    $v2 = (& $ffnScript -PlanSchemaVersion 2 -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($v2.ffnPlan.request.schemaVersion -eq 2) 'Expected ffn-plan v2.'
}

Invoke-TestCase -Name 'Invoke-ThreeArmEval.ps1 -PrintRequestOnly' -Body {
    $evalScript = Join-Path -Path $scriptsDir -ChildPath 'Invoke-ThreeArmEval.ps1'
    $res = (& $evalScript -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($res.plan.command -ceq 'weight-edit-eval') 'Expected weight-edit-eval plan.'
    Assert-True ($res.plan.request.operation -ceq 'plan') 'Expected plan operation.'
    Assert-True ($null -ne $res.plan.request.pins.baseSha256) 'Expected plan pins.baseSha256.'
    Assert-True ($res.plan.request.orderingMode -ceq 'counterbalanced') 'Expected counterbalanced orderingMode.'
    Assert-True ($res.score.command -ceq 'weight-edit-eval') 'Expected weight-edit-eval score.'
    Assert-True ($res.score.request.operation -ceq 'score') 'Expected score operation.'
    Assert-True ($null -ne $res.score.request.aggregatePower) 'Expected score aggregatePower.'
}

Invoke-TestCase -Name 'Invoke-SteeringPipeline.ps1 -PrintRequestOnly across Extract, Inspect, Plan, and invalid inputs' -Body {
    $steerScript = Join-Path -Path $scriptsDir -ChildPath 'Invoke-SteeringPipeline.ps1'

    $ext = (& $steerScript -Operation Extract -Rank 3 -Biproject $true -NullSpaceRidge 0.05 `
        -LayerMin 24 -LayerMax 47 -SiteMask 14 -DepthCurve cosine -PeakLayer 35.5 -BaseAlpha 1.1 `
        -Rectified $true -ThresholdQuantile 0.95 -CastGate -CastThresholdQuantile 0.90 `
        -WithdrawalTokens 16 -DefaultNormPreserving $true `
        -OutputPath 'C:\External\Artifacts\steer.sb2str02' -ExportV1Path 'C:\External\Artifacts\steer.v1.bin' `
        -PositiveCapturePaths @('C:\External\Caps\pos.sb2cap01') `
        -NegativeCapturePaths @('C:\External\Caps\neg.sb2cap01') `
        -PreserveCapturePaths @('C:\External\Caps\pres.sb2cap01') `
        -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($ext.printRequestOnly -eq $true) 'Expected printRequestOnly=true for Extract.'
    Assert-True ($ext.steeringExtract.command -ceq 'steering-extract') 'Expected steering-extract command.'
    Assert-True ($ext.steeringExtract.request.operation -ceq 'extract') 'Expected extract operation.'
    Assert-True ($ext.steeringExtract.request.rank -eq 3) 'Expected rank=3.'
    Assert-True ([double]$ext.steeringExtract.request.nullSpaceRidge -eq 0.05) 'Expected nullSpaceRidge=0.05.'
    Assert-True ($ext.steeringExtract.request.depthCurve -ceq 'cosine') 'Expected cosine depthCurve.'
    Assert-True ($ext.steeringExtract.request.castGate -eq $true) 'Expected castGate=true.'
    Assert-True ($ext.steeringExtract.request.withdrawalTokens -eq 16) 'Expected withdrawalTokens=16.'
    Assert-True ($ext.steeringExtract.request.preserveCapturePaths.Count -eq 1) 'Expected 1 preserveCapturePath.'

    $digest = ('a' * 64)
    $insp = (& $steerScript -Operation Inspect -InspectPath 'C:\External\Artifacts\steer.sb2str02' `
        -ExpectedSha256 $digest -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($insp.steeringExtract.request.operation -ceq 'inspect') 'Expected inspect operation.'
    Assert-True ($insp.steeringExtract.request.expectedSha256 -ceq $digest) 'Expected expectedSha256.'

    $plan = (& $steerScript -Operation Plan -BudgetSeconds 240 -FreeMemoryGiB 24.0 -BaseAlpha 1.0 `
        -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($plan.steeringExtract.request.operation -ceq 'plan') 'Expected plan operation.'
    Assert-True ($plan.steeringExtract.request.budgetSeconds -eq 240) 'Expected budgetSeconds=240.'
    Assert-True ([double]$plan.steeringExtract.request.freeMemoryGiB -eq 24.0) 'Expected freeMemoryGiB=24.0.'
    Assert-True ($plan.steeringExtract.request.powerBefore.acStatus -ceq 'connected') 'Expected connected AC.'

    Assert-Throws -Message 'Plan budget > 300s' -ExpectedPattern 'cannot exceed 300' -Action {
        [void](& $steerScript -Operation Plan -BudgetSeconds 301 -FreeMemoryGiB 24.0 -PrintRequestOnly)
    }
    Assert-Throws -Message 'Plan RAM < 16 GiB' -ExpectedPattern 'must be >= 16\.0' -Action {
        [void](& $steerScript -Operation Plan -BudgetSeconds 240 -FreeMemoryGiB 12.0 -PrintRequestOnly)
    }
    Assert-Throws -Message 'Non-positive NullSpaceRidge' -ExpectedPattern 'must be > 0\.0' -Action {
        [void](& $steerScript -Operation Extract -NullSpaceRidge 0.0 -PrintRequestOnly)
    }
    Assert-Throws -Message 'LayerMin > LayerMax' -ExpectedPattern 'cannot exceed LayerMax' -Action {
        [void](& $steerScript -Operation Extract -LayerMin 40 -LayerMax 20 -PrintRequestOnly)
    }
    Assert-Throws -Message 'ThresholdQuantile out of range' -ExpectedPattern '0\.5\.\.1\.0' -Action {
        [void](& $steerScript -Operation Extract -ThresholdQuantile 0.3 -PrintRequestOnly)
    }
    Assert-Throws -Message 'Rank out of range' -Action {
        [void](& $steerScript -Operation Extract -Rank 5 -PrintRequestOnly)
    }
}

# 8. Language boundary check
Invoke-TestCase -Name 'tools/ci/check_owned_languages.ps1 passes' -Body {
    $langScript = Join-Path -Path $resolvedRoot -ChildPath 'tools/ci/check_owned_languages.ps1'
    $langOutput = & pwsh -NoLogo -NoProfile -File $langScript -Root $resolvedRoot 2>&1
    Assert-True ($LASTEXITCODE -eq 0) "check_owned_languages.ps1 failed (exit $LASTEXITCODE): $langOutput"
}

Write-Output "All $passedCount weight-editing script tests passed."
