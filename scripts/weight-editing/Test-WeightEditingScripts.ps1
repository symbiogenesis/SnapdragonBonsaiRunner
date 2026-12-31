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
.PARAMETER Case
Exact case names to select for a bounded local check; omitted selects the full CI suite.
#>
[CmdletBinding()]
param(
    [string]$RepoRoot = (Split-Path -LiteralPath (Split-Path -LiteralPath $PSScriptRoot)),
    [string[]]$Case = @()
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

$passedCount = 0
$matchedCases = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)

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
    if ($Case.Count -ne 0 -and $Case -cnotcontains $Name) { return }
    if (-not $matchedCases.Add($Name)) { throw "Duplicate weight-editing test name '$Name'." }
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
Import-Module -Name (Join-Path -Path $scriptsDir -ChildPath 'WeightEditing.Common.psm1') -Force -DisableNameChecking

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

    $unknownEndpoint = ConvertTo-WeightEditingPowerSnapshot -Snapshot $unk
    Assert-True ($unknownEndpoint.acStatus -ceq 'unknown' -and $unknownEndpoint.Count -eq 1) 'Unknown power must omit unavailable fields.'
    $batteryEndpoint = ConvertTo-WeightEditingPowerSnapshot -Snapshot $bsOn
    Assert-True ($batteryEndpoint.acStatus -ceq 'disconnected' -and $batteryEndpoint.batterySaver -and $batteryEndpoint.chargePercent -eq 20) 'Preserve observed power.'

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
    $state = @{ tools = $null }
    $preview = Get-WeightEditingToolPin -PinState $state -PrintRequestOnly -BonsaiToolsPath 'missing.exe'
    Assert-True ($preview.PinnedPath -ceq 'missing.exe' -and $null -eq $state.tools) 'Preview must skip executable pinning.'
    $state.tools = [pscustomobject]@{ PinnedPath = 'caller-owned.exe' }
    $cached = Get-WeightEditingToolPin -PinState $state -BonsaiToolsPath 'missing.exe'
    Assert-True ([object]::ReferenceEquals($cached, $state.tools)) 'A later stage must reuse the caller-owned pin.'
}

# 6b. Revision-specific executable pinning, source overwrite isolation, fail-closed SHA-256, and cleanup
Invoke-TestCase -Name 'Protect-RevisionExecutable isolates target/ binaries, survives source overwrite, and Remove-PinnedExecutable cleans up' -Body {
    $tmpRoot = Join-Path -Path ([System.IO.Path]::GetTempPath()) -ChildPath ("wt_pin_" + [Guid]::NewGuid().ToString('N'))
    $targetDir = Join-Path -Path $tmpRoot -ChildPath 'target\release'
    $pinRoot = Join-Path -Path $tmpRoot -ChildPath 'pins'
    [void](New-Item -Path $targetDir -ItemType Directory -Force)
    [void](New-Item -Path $pinRoot -ItemType Directory -Force)
    try {
        $sourceExe = Join-Path -Path $targetDir -ChildPath 'bonsai-tools.exe'
        $originalBytes = [System.Text.Encoding]::UTF8.GetBytes('pinned-bonsai-tools-payload-v1')
        [System.IO.File]::WriteAllBytes($sourceExe, $originalBytes)
        $expectedSha = [System.Convert]::ToHexString([System.Security.Cryptography.SHA256]::HashData($originalBytes)).ToLowerInvariant()

        Assert-True (Test-MutableCargoTargetPath -Path $sourceExe) 'Source inside target/release must be detected as mutable target path.'

        $pin = Protect-RevisionExecutable -ExecutablePath $sourceExe -ExpectedSha256 $expectedSha -Revision 'rev123456789' -PinRoot $pinRoot
        try {
            Assert-True ($pin.CreatedPin -eq $true) 'Expected CreatedPin=true.'
            Assert-True ($pin.Sha256 -ceq $expectedSha) 'Pinned SHA-256 mismatch.'
            Assert-True ($pin.Bytes -eq $originalBytes.Length) 'Pinned byte length mismatch.'
            Assert-True ($pin.Revision -ceq 'rev123456789') 'Pinned revision mismatch.'
            Assert-True ($pin.PinDirectory -like "*Bonsai-PinnedTools-rev123456789-$($expectedSha.Substring(0, 12))-*") 'Unexpected PinDirectory naming.'
            Assert-True (-not (Test-MutableCargoTargetPath -Path $pin.PinnedPath)) 'Pinned binary must reside outside target/.'
            Assert-True (Test-Path -LiteralPath $pin.PinnedPath -PathType Leaf) 'Pinned binary must exist on disk.'
            Assert-True (([System.IO.FileInfo]::new($pin.PinnedPath)).IsReadOnly -eq $true) 'Pinned binary must be marked read-only.'

            # Overwrite the mutable source binary in target/; the pinned copy must retain the original bytes.
            $overwrittenBytes = [System.Text.Encoding]::UTF8.GetBytes('concurrent-cargo-rebuild-overwrote-source-v2')
            [System.IO.File]::WriteAllBytes($sourceExe, $overwrittenBytes)
            $pinnedBytesAfterOverwrite = [System.IO.File]::ReadAllBytes($pin.PinnedPath)
            $pinnedShaAfterOverwrite = [System.Convert]::ToHexString([System.Security.Cryptography.SHA256]::HashData($pinnedBytesAfterOverwrite)).ToLowerInvariant()
            Assert-True ($pinnedBytesAfterOverwrite.Length -eq $originalBytes.Length) 'Pinned byte length changed after source overwrite.'
            Assert-True ($pinnedShaAfterOverwrite -ceq $expectedSha) 'Pinned bytes changed after source overwrite.'

            # Passing the already-pinned path to Resolve-PinnedBonsaiToolsExe reuses it without creating a second pin.
            $reused = Resolve-PinnedBonsaiToolsExe -BonsaiToolsPath $pin.PinnedPath -ExpectedSha256 $expectedSha
            Assert-True ($reused.CreatedPin -eq $false) 'Already-pinned external path must not create another pin.'
            Assert-True ($reused.PinnedPath -ceq $pin.PinnedPath) 'Reused PinnedPath mismatch.'
            Remove-PinnedExecutable -PinRecord $reused
            Assert-True (Test-Path -LiteralPath $pin.PinDirectory -PathType Container) 'Non-owning Remove-PinnedExecutable must not remove caller pin.'
        } finally {
            Remove-PinnedExecutable -PinRecord $pin
        }
        Assert-True (-not (Test-Path -LiteralPath $pin.PinDirectory)) 'Remove-PinnedExecutable must remove temporary pin directory cleanly.'

        # Auto-detected revision: git rev-parse in repo, or unversioned outside git; and ByDirectory cleanup.
        Push-Location -LiteralPath $tmpRoot
        try {
            $unverPin = Protect-RevisionExecutable -ExecutablePath $sourceExe -PinRoot $pinRoot
            try {
                Assert-True ($unverPin.Revision -ceq 'unversioned') "Expected 'unversioned' outside git repo, got '$($unverPin.Revision)'."
                Assert-True (Test-Path -LiteralPath $unverPin.PinnedPath -PathType Leaf) 'Expected pinned file.'
            } finally {
                Remove-PinnedExecutable -PinDirectory $unverPin.PinDirectory -CreatedPin $true
            }
            Assert-True (-not (Test-Path -LiteralPath $unverPin.PinDirectory)) 'ByDirectory Remove-PinnedExecutable must remove read-only pinned file and directory.'
        } finally {
            Pop-Location
        }

        $repoPin = Resolve-PinnedBonsaiToolsExe -BonsaiToolsPath $sourceExe -PinRoot $pinRoot
        try {
            Assert-True ($repoPin.CreatedPin -eq $true) 'Resolve-PinnedBonsaiToolsExe must pin mutable target/ path.'
            Assert-True (-not [string]::IsNullOrWhiteSpace($repoPin.Revision) -and $repoPin.Revision -cne 'unversioned') 'Expected git revision inside repo.'
        } finally {
            Remove-PinnedExecutable -PinRecord $repoPin
        }
        Assert-True (-not (Test-Path -LiteralPath $repoPin.PinDirectory)) 'Cleanup after Resolve-PinnedBonsaiToolsExe failed.'
    } finally {
        Remove-Item -LiteralPath $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}

Invoke-TestCase -Name 'Pinning and Invoke-BonsaiToolsJson fail closed on mismatched ExpectedSha256' -Body {
    $tmpRoot = Join-Path -Path ([System.IO.Path]::GetTempPath()) -ChildPath ("wt_pin_fail_" + [Guid]::NewGuid().ToString('N'))
    $targetDir = Join-Path -Path $tmpRoot -ChildPath 'target\debug'
    $pinRoot = Join-Path -Path $tmpRoot -ChildPath 'pins'
    [void](New-Item -Path $targetDir -ItemType Directory -Force)
    [void](New-Item -Path $pinRoot -ItemType Directory -Force)
    try {
        $fakeExe = Join-Path -Path $targetDir -ChildPath 'bonsai-tools.exe'
        [System.IO.File]::WriteAllBytes($fakeExe, [System.Text.Encoding]::UTF8.GetBytes('not-a-real-pe-binary'))
        $wrongSha = '0' * 64

        Assert-Throws -Message 'Protect-RevisionExecutable rejects mismatched ExpectedSha256' -ExpectedPattern 'SHA-256 mismatch' -Action {
            [void](Protect-RevisionExecutable -ExecutablePath $fakeExe -ExpectedSha256 $wrongSha -PinRoot $pinRoot)
        }
        Assert-True (@(Get-ChildItem -LiteralPath $pinRoot -Force).Count -eq 0) 'Failed pin must not leave directories behind.'

        Assert-Throws -Message 'Invoke-BonsaiToolsJson rejects mismatched ExpectedToolsSha256 before execution' -ExpectedPattern 'SHA-256 mismatch' -Action {
            [void](Invoke-BonsaiToolsJson -Command 'ffn-plan' -Request @{ schemaVersion = 1 } -BonsaiToolsPath $fakeExe -ExpectedToolsSha256 $wrongSha -PinRoot $pinRoot)
        }
        Assert-True (@(Get-ChildItem -LiteralPath $pinRoot -Force).Count -eq 0) 'Failed Invoke-BonsaiToolsJson pin must not leave directories behind.'

        $externalExe = Join-Path -Path $tmpRoot -ChildPath 'external-bonsai-tools.exe'
        [System.IO.File]::WriteAllBytes($externalExe, [System.Text.Encoding]::UTF8.GetBytes('external-binary'))
        Assert-Throws -Message 'Resolve-PinnedBonsaiToolsExe rejects mismatched ExpectedSha256 on external binary' -ExpectedPattern 'SHA-256 mismatch' -Action {
            [void](Resolve-PinnedBonsaiToolsExe -BonsaiToolsPath $externalExe -ExpectedSha256 $wrongSha)
        }

        $dryWithPin = Invoke-BonsaiToolsJson -Command 'ffn-plan' -Request @{ schemaVersion = 1 } -ExpectedToolsSha256 $wrongSha -DryRun
        Assert-True ($dryWithPin.status -ceq 'dry-run') 'DryRun must still succeed without requiring an existing binary.'

        $sweepScript = Join-Path -Path $scriptsDir -ChildPath 'Invoke-AdapterSweep.ps1'
        $drySweep = (& $sweepScript -Mode OrcaBand -Operation inspect -ExpectedToolsSha256 $wrongSha -PrintRequestOnly) | ConvertFrom-Json -Depth 32
        Assert-True ($drySweep.printRequestOnly -eq $true) 'Driver -PrintRequestOnly must succeed without requiring an existing binary.'
    } finally {
        Remove-Item -LiteralPath $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# 7. -PrintRequestOnly end-to-end checks and schema/live-guard tests for all 5 workflow scripts
Invoke-TestCase -Name 'Invoke-LpWeightPatch.ps1 -PrintRequestOnly (PDLP + fold-patch + all 3 refit-a methods + FfnProbePath)' -Body {
    $lpScript = Join-Path -Path $scriptsDir -ChildPath 'Invoke-LpWeightPatch.ps1'
    $outFold = (& $lpScript -PrintRequestOnly -SolverMode 'pdlp-preconditioned' -NullSpacePreserveRidge 1e-4 `
        -PostFitAction 'fold-patch') | ConvertFrom-Json -Depth 32
    Assert-True ($outFold.printRequestOnly -eq $true) 'Expected printRequestOnly=true.'
    Assert-True ($outFold.fit.request.controls.solverMode -ceq 'pdlp-preconditioned') 'Expected pdlp-preconditioned solverMode.'
    Assert-True ([double]$outFold.fit.request.controls.nullSpacePreserveRidge -eq 1e-4) 'Expected nullSpacePreserveRidge.'
    Assert-True ($outFold.postFit.request.operation -ceq 'fold-patch') 'Expected fold-patch request.'
    Assert-True ($outFold.verifyAdapter.request.operation -ceq 'verify-adapter') 'Expected verify-adapter request.'
    Assert-True ($null -eq $outFold.verifyEditReplay) 'Expected verifyEditReplay=null for fold-patch.'

    Assert-Throws -Message 'Reject -IncludeVerifyEditReplay on fold-patch' -ExpectedPattern 'not supported with PostFitAction' -Action {
        [void](& $lpScript -PrintRequestOnly -PostFitAction 'fold-patch' -IncludeVerifyEditReplay)
    }
    Assert-Throws -Message 'Reject -IncludeVerifyEditReplay on refit-a' -ExpectedPattern 'not supported with PostFitAction' -Action {
        [void](& $lpScript -PrintRequestOnly -PostFitAction 'refit-a' -IncludeVerifyEditReplay)
    }

    # activation-weighted-ridge: omits direction, maps RefitRow schema (>= 3 rows with development), passes keepNumerator/keepDenominator
    $outRidge = (& $lpScript -PrintRequestOnly -SolverMode 'vanilla-pdhg' -PostFitAction 'refit-a' `
        -RefitMethod 'activation-weighted-ridge' -FfnProbePath 'C:\External\Tools\ffn_patch_probe.exe') | ConvertFrom-Json -Depth 32
    Assert-True ($outRidge.fit.request.controls.solverMode -ceq 'vanilla-pdhg') 'Expected vanilla-pdhg solverMode.'
    Assert-True ($outRidge.ffnProbe.request.captureKind -ceq 'hidden-patch') 'Expected ffnProbe hidden-patch request.'
    $ridgeCfg = $outRidge.postFit.request.refitAConfig
    Assert-True ($ridgeCfg.mode -ceq 'activation-weighted-ridge') 'Expected activation-weighted-ridge mode.'
    Assert-True ($ridgeCfg.keepNumerator -eq 1 -and $ridgeCfg.keepDenominator -eq 2) 'Expected default keep 1/2.'
    Assert-True ($null -eq $ridgeCfg.sites[0].PSObject.Properties['direction']) 'activation-weighted-ridge must omit direction.'
    Assert-True ($ridgeCfg.sites[0].rows.Count -ge 3) 'Expected >= 3 mapped RefitRows.'
    Assert-True (@($ridgeCfg.sites[0].rows | Where-Object { $_.split -ceq 'development' }).Count -ge 1) 'Expected >= 1 development RefitRow.'
    Assert-True ($null -eq $ridgeCfg.sites[0].rows[0].PSObject.Properties['activation']) 'RefitRow must use input, not activation.'

    # aligned-lp-fold & cans-neuron-scale with temp direction & RefitRowsPath
    $tmpDir = Join-Path -Path ([System.IO.Path]::GetTempPath()) -ChildPath ("wt_lp_" + [Guid]::NewGuid().ToString('N'))
    [void](New-Item -Path $tmpDir -ItemType Directory -Force)
    try {
        $dirFile = Join-Path $tmpDir 'dir.json'
        $refitRowsFile = Join-Path $tmpDir 'refit_rows.json'
        @{ direction = @(1.0, 0.0, 0.0, 0.0); directionSourceSha256 = ('a' * 64) } | ConvertTo-Json | Set-Content -LiteralPath $dirFile -Encoding UTF8
        @(@{ sampleId = 's1'; groupId = 'g1'; tokenIndex = 0; split = 'fit'; label = 'target'; input = @(1.0, 0.0) }) | ConvertTo-Json | Set-Content -LiteralPath $refitRowsFile -Encoding UTF8

        $outAligned = (& $lpScript -PrintRequestOnly -PostFitAction 'refit-a' -RefitMethod 'aligned-lp-fold' `
            -DirectionPath $dirFile -MaxNonzeroPerRank 32) | ConvertFrom-Json -Depth 32
        $alCfg = $outAligned.postFit.request.refitAConfig
        Assert-True ($alCfg.mode -ceq 'aligned-lp-fold') 'Expected aligned-lp-fold mode.'
        Assert-True ($alCfg.maxNonzeroPerRank -eq 32) 'Expected maxNonzeroPerRank=32.'
        Assert-True ($alCfg.sites[0].direction.Count -eq 4) 'aligned-lp-fold must include direction.'

        $outCans = (& $lpScript -PrintRequestOnly -PostFitAction 'refit-a' -RefitMethod 'cans-neuron-scale' `
            -DirectionPath $dirFile -RefitRowsPath $refitRowsFile -PreserveDistortionBudget 0.02) | ConvertFrom-Json -Depth 32
        $cansCfg = $outCans.postFit.request.refitAConfig
        Assert-True ($cansCfg.mode -ceq 'cans-neuron-scale') 'Expected cans-neuron-scale mode.'
        Assert-True ([double]$cansCfg.preserveDistortionBudget -eq 0.02) 'Expected preserveDistortionBudget=0.02.'
        Assert-True ($null -eq $cansCfg.sites[0].PSObject.Properties['direction']) 'cans-neuron-scale should omit direction in Invoke-LpWeightPatch.'
        Assert-True ($cansCfg.sites[0].rowsPath -ceq [System.IO.Path]::GetFullPath($refitRowsFile)) 'Expected RefitRowsPath.'

        # ConvertTo-RefitRows must reject holdout/held-out/heldout rows instead of relabeling them into development.
        foreach ($badSplit in @('holdout', 'held-out', 'heldout')) {
            $badRowsFile = Join-Path $tmpDir "rows_$badSplit.json"
            @(
                @{ sampleId = 's1'; groupId = 'g1'; tokenIndex = 0; split = 'fit'; label = 'target'; activation = @(1.0, 0.0); residual = @(1.0, 0.0) },
                @{ sampleId = 's2'; groupId = 'g2'; tokenIndex = 0; split = 'fit'; label = 'preserve'; activation = @(0.0, 1.0); residual = @(0.0, 0.0) },
                @{ sampleId = 's3'; groupId = 'g3'; tokenIndex = 0; split = $badSplit; label = 'target'; activation = @(0.5, 0.5); residual = @(0.5, 0.5) }
            ) | ConvertTo-Json | Set-Content -LiteralPath $badRowsFile -Encoding UTF8
            Assert-Throws -Message "Reject $badSplit in ConvertTo-RefitRows" -ExpectedPattern 'Split isolation violation' -Action {
                [void](& $lpScript -PrintRequestOnly -RowsPath $badRowsFile -PostFitAction 'refit-a' -RefitMethod 'activation-weighted-ridge')
            }
        }
    } finally {
        Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}

Invoke-TestCase -Name 'Invoke-AdapterSweep.ps1 -PrintRequestOnly across all 5 modes, RefitA methods, SpeechLora ops, and ReallocateRanks site-sensitivity' -Body {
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

    # ReallocateRanks with SwiftModelCheckPath site-sensitivity hook
    $realloc = (& $sweepScript -Mode ReallocateRanks -SwiftModelCheckPath 'C:\External\Tools\swift_model_check.exe' `
        -ModelPath 'C:\External\Models\bonsai25.gguf' -ExcludeSites @('blk.0.attn_q.weight') `
        -PreserveUnmeasured -RequireSmaller -MaxRank 16 -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($realloc.edit.request.operation -ceq 'reallocate-ranks') 'ReallocateRanks should target reallocate-ranks.'
    Assert-True ($realloc.siteSensitivity.status -ceq 'dry-run') 'Expected siteSensitivity dry-run.'
    Assert-True ($realloc.siteSensitivity.arguments -contains 'site-sensitivity') 'Expected site-sensitivity subcommand.'
    $ssIdx = [Array]::IndexOf($realloc.siteSensitivity.arguments, 'site-sensitivity')
    Assert-True ($realloc.siteSensitivity.arguments[$ssIdx + 2] -ceq 'auto') 'Expected backend before output path in site-sensitivity.'
    Assert-True ($realloc.siteSensitivity.arguments -contains '--multi-rank-adapter-exclude-site') 'Expected exclude-site prefix.'
    Assert-True ($realloc.edit.request.reallocateConfig.preserveUnmeasured -eq $true) 'Expected preserveUnmeasured=true.'
    Assert-True ($realloc.edit.request.reallocateConfig.requireSmaller -eq $true) 'Expected requireSmaller=true.'

    # RefitA across all 3 methods
    $refitRidge = (& $sweepScript -Mode RefitA -RefitMethod activation-weighted-ridge -MaxNonzeroPerRank 64 -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($refitRidge.edit.request.refitAConfig.mode -ceq 'activation-weighted-ridge') 'Expected activation-weighted-ridge.'
    Assert-True ($refitRidge.edit.request.refitAConfig.maxNonzeroPerRank -eq 64) 'Expected maxNonzeroPerRank=64.'
    Assert-True ($null -eq $refitRidge.edit.request.refitAConfig.sites[0].PSObject.Properties['direction']) 'activation-weighted-ridge must omit direction.'

    $refitAligned = (& $sweepScript -Mode RefitA -RefitMethod aligned-lp-fold -DirectionVector @(0.6, 0.8) -KeepNumerator 1 -KeepDenominator 2 -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($refitAligned.edit.request.operation -ceq 'refit-a') 'RefitA should target refit-a.'
    Assert-True ($refitAligned.edit.request.refitAConfig.sites[0].direction.Count -eq 2) 'aligned-lp-fold should include direction vector.'

    $refitCans = (& $sweepScript -Mode RefitA -RefitMethod cans-neuron-scale -PreserveDistortionBudget 0.015 -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($refitCans.edit.request.refitAConfig.mode -ceq 'cans-neuron-scale') 'Expected cans-neuron-scale.'
    Assert-True ([double]$refitCans.edit.request.refitAConfig.preserveDistortionBudget -eq 0.015) 'Expected preserveDistortionBudget=0.015.'

    Assert-Throws -Message 'RefitA ridge rejects direction' -ExpectedPattern 'not supported with RefitMethod activation-weighted-ridge' -Action {
        [void](& $sweepScript -Mode RefitA -RefitMethod activation-weighted-ridge -DirectionVector @(1.0, 0.0) -PrintRequestOnly)
    }

    # SpeechLora: prune, build (-PatchesPath), inspect-gguf, diff-extract
    $speechPrune = (& $sweepScript -Mode SpeechLora -Operation prune -SpeechTarget tts -KeepNumerator 1 -KeepDenominator 2 -SparseA -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($speechPrune.edit.command -ceq 'speech-lora') 'SpeechLora should target speech-lora.'
    Assert-True ($speechPrune.edit.request.operation -ceq 'prune') 'SpeechLora operation mismatch.'
    Assert-True ($speechPrune.edit.request.sparseA -eq $true) 'SpeechLora sparseA expected.'

    $tmpDir = Join-Path -Path ([System.IO.Path]::GetTempPath()) -ChildPath ("wt_speech_" + [Guid]::NewGuid().ToString('N'))
    [void](New-Item -Path $tmpDir -ItemType Directory -Force)
    try {
        $patchesFile = Join-Path $tmpDir 'patches.json'
        @{
            'talker.blk.0.attn_q.weight' = @{
                inDim = 2; outDim = 2; rank = 1; alpha = 1.0; scale = 1.0
                loraA = @{ format = 'dense'; values = @(0.5, 0.5) }
                loraB = @(0.5, 0.5)
            }
        } | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $patchesFile -Encoding UTF8

        $speechBuild = (& $sweepScript -Mode SpeechLora -Operation build -SpeechTarget tts -PatchesPath $patchesFile -PrintRequestOnly) | ConvertFrom-Json -Depth 32
        Assert-True ($speechBuild.edit.request.operation -ceq 'build') 'Expected speech-lora build.'
        Assert-True ($null -ne $speechBuild.edit.request.patches.'talker.blk.0.attn_q.weight') 'Expected loaded patch in build.'
    } finally {
        Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
    }

    $speechInspectGguf = (& $sweepScript -Mode SpeechLora -Operation inspect-gguf -SpeechTarget asr -AdapterPath 'C:\External\Artifacts\asr.gguf' -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($speechInspectGguf.edit.request.operation -ceq 'inspect-gguf') 'Expected speech-lora inspect-gguf.'
    Assert-True ($null -eq $speechInspectGguf.edit.request.PSObject.Properties['target']) 'inspect-gguf must not include target.'
    Assert-True ($speechInspectGguf.edit.request.ggufPath -like '*asr.gguf') 'Expected ggufPath.'

    $speechDiff = (& $sweepScript -Mode SpeechLora -Operation diff-extract -SpeechTarget tts -Rank 8 `
        -SiteFilter @('talker.blk.0.attn_q.weight') -KeepNumerator 1 -KeepDenominator 2 -SparseA -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($speechDiff.edit.request.operation -ceq 'diff-extract') 'Expected speech-lora diff-extract.'
    Assert-True (-not [string]::IsNullOrWhiteSpace([string]$speechDiff.edit.request.name)) 'Expected diff-extract name.'
    Assert-True ($speechDiff.edit.request.rank -eq 8) 'Expected diff-extract rank=8.'
    Assert-True ($speechDiff.edit.request.keepNumerator -eq 1 -and $speechDiff.edit.request.keepDenominator -eq 2) 'Expected keep 1/2.'
    Assert-True ($speechDiff.edit.request.sparseA -eq $true) 'Expected sparseA=true.'
    Assert-True ($speechDiff.edit.request.sites[0] -ceq 'talker.blk.0.attn_q.weight') 'Expected sites array.'

    Assert-Throws -Message 'SpeechLora live build requires -PatchesPath' -ExpectedPattern '-PatchesPath is required' -Action {
        [void](& $sweepScript -Mode SpeechLora -Operation build -SpeechTarget tts)
    }

    # ASR dry-run template site name must match dec.blocks.0.attn.q.weight
    $asrBuild = (& $sweepScript -Mode SpeechLora -Operation build -SpeechTarget asr -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($null -ne $asrBuild.edit.request.patches.'dec.blocks.0.attn.q.weight') 'ASR build dry-run must use dec.blocks.0.attn.q.weight.'
    Assert-True ($null -eq $asrBuild.edit.request.patches.PSObject.Properties['dec.blocks.0.attn.q_proj.weight']) 'ASR build dry-run must not use q_proj.'

    # ReallocateRanks -TokensPath parsing (JSON array and CSV u32) and validation
    $tokTmp = Join-Path -Path ([System.IO.Path]::GetTempPath()) -ChildPath ("wt_tok_" + [Guid]::NewGuid().ToString('N'))
    [void](New-Item -Path $tokTmp -ItemType Directory -Force)
    try {
        $tokJson = Join-Path $tokTmp 'tokens.json'
        '[10, 20, 30]' | Set-Content -LiteralPath $tokJson -Encoding UTF8
        $reallocJson = (& $sweepScript -Mode ReallocateRanks -SwiftModelCheckPath 'C:\External\Tools\swift_model_check.exe' `
            -ModelPath 'C:\External\Models\bonsai25.gguf' -TokensPath $tokJson -PrintRequestOnly) | ConvertFrom-Json -Depth 32
        Assert-True ($reallocJson.siteSensitivity.arguments[-1] -ceq '10,20,30') "Expected parsed JSON tokens '10,20,30', got '$($reallocJson.siteSensitivity.arguments[-1])'."

        $tokCsv = Join-Path $tokTmp 'tokens.txt'
        '40, 50, 60' | Set-Content -LiteralPath $tokCsv -Encoding UTF8
        $reallocCsv = (& $sweepScript -Mode ReallocateRanks -SwiftModelCheckPath 'C:\External\Tools\swift_model_check.exe' `
            -ModelPath 'C:\External\Models\bonsai25.gguf' -TokensPath $tokCsv -PrintRequestOnly) | ConvertFrom-Json -Depth 32
        Assert-True ($reallocCsv.siteSensitivity.arguments[-1] -ceq '40,50,60') "Expected parsed CSV tokens '40,50,60', got '$($reallocCsv.siteSensitivity.arguments[-1])'."

        $tokBad = Join-Path $tokTmp 'tokens_bad.json'
        '[1, -2, 3]' | Set-Content -LiteralPath $tokBad -Encoding UTF8
        Assert-Throws -Message 'Reject negative token in TokensPath' -ExpectedPattern 'invalid u32 token' -Action {
            [void](& $sweepScript -Mode ReallocateRanks -SwiftModelCheckPath 'C:\External\Tools\swift_model_check.exe' `
                -ModelPath 'C:\External\Models\bonsai25.gguf' -TokensPath $tokBad -PrintRequestOnly)
        }
    } finally {
        Remove-Item -LiteralPath $tokTmp -Recurse -Force -ErrorAction SilentlyContinue
    }
}

Invoke-TestCase -Name 'Invoke-FfnOmissionPipeline.ps1 explicit v2 splits, ffn-timing, and ffn-group-omission + schema-3 replay' -Body {
    $ffnScript = Join-Path -Path $scriptsDir -ChildPath 'Invoke-FfnOmissionPipeline.ps1'

    $v1 = (& $ffnScript -PlanSchemaVersion 1 -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($v1.ffnPlan.request.schemaVersion -eq 1) 'Expected ffn-plan v1.'
    Assert-True ($v1.calibrationManifest.command -ceq 'calibration-manifest') 'Expected calibration-manifest.'
    Assert-True ($v1.ffnSurrogate.request.operation -ceq 'fit-capture') 'Expected manifest-bound schema-2 fitting.'
    Assert-True ($v1.ffnSurrogate.request.selectedSites[0].recoveryRank -eq $v1.ffnSurrogate.request.controls.rank) 'Fit rank must bind selected site.'
    Assert-True ($v1.ffnSurrogate.request.captureFileSha256 -cmatch '^[0-9a-f]{64}$') 'Expected capture file digest pin.'
    Assert-True ($v1.fitPlan.request.operation -ceq 'plan-fit') 'Expected pre-capture fit-plan identity.'
    Assert-True ($v1.fitPlan.request.controls.method -ceq 'reduced-rank-ridge-v1') 'Expected rank-constrained ridge in the frozen plan.'
    Assert-True ($v1.ffnSurrogate.request.controls.method -ceq $v1.fitPlan.request.controls.method) 'Expected the frozen method at fitting.'
    Assert-True ($v1.ffnSurrogate.request.fitPlanSha256 -cmatch '^[0-9a-f]{64}$') 'Expected reviewed fit-plan digest pin.'
    $reviewed = (& $ffnScript -CalibrationManifestSha256 ('c' * 64) -FitPlanSha256 ('d' * 64) -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($reviewed.ffnSurrogate.request.manifestSha256 -ceq ('c' * 64)) 'Live handoff must preserve the independent manifest pin.'
    Assert-True ($reviewed.ffnSurrogate.request.fitPlanSha256 -ceq ('d' * 64)) 'Live handoff must preserve the independent fit-plan pin.'
    Assert-Throws -Message 'Live W8 requires independent plans' -ExpectedPattern 'independently reviewed -CalibrationManifestSha256 and -FitPlanSha256' -Action {
        [void](& $ffnScript)
    }
    Assert-Throws -Message 'Live W8 requires source-bound helper' -ExpectedPattern 'prebuilt source-bound -BonsaiToolsPath' -Action {
        [void](& $ffnScript -CalibrationManifestSha256 ('c' * 64) -FitPlanSha256 ('d' * 64))
    }
    Assert-Throws -Message 'No hidden live timing before site selection' -ExpectedPattern 'Run FFN attribution separately through native completion' -Action {
        [void](& $ffnScript -CalibrationManifestSha256 ('c' * 64) -FitPlanSha256 ('d' * 64) -SwiftModelCheckPath 'C:\External\Tools\swift_model_check.exe')
    }
    $failureSummary = Join-Path ([IO.Path]::GetTempPath()) ("w8-summary-" + [Guid]::NewGuid().ToString('N') + ".json")
    try {
        Assert-Throws -Message 'Failed source-bound preflight preserves a summary' -ExpectedPattern 'Explicit -BonsaiToolsPath was not found' -Action {
            [void](& $ffnScript -CalibrationManifestSha256 ('c' * 64) -FitPlanSha256 ('d' * 64) `
                -BonsaiToolsPath ($failureSummary + '.missing.exe') -BonsaiToolsSha256 ('e' * 64) -SummaryOutputPath $failureSummary)
        }
        $failed = Get-Content -LiteralPath $failureSummary -Raw | ConvertFrom-Json
        Assert-True ($failed.status -ceq 'failed' -and $failed.failedStage -ceq 'preflight') 'Preflight failure receipt must retain the failing stage.'
        Assert-True (@($failed.completedStages.PSObject.Properties).Count -eq 0) 'Preflight must not claim completed captures.'
        Assert-True ($failed.fitPlanSha256 -ceq ('d' * 64)) 'Failure must retain the original independent fit-plan pin.'
    } finally {
        Remove-Item -LiteralPath $failureSummary -ErrorAction SilentlyContinue
    }

    $storedSha = 'a' * 64
    $stored = (& $ffnScript -SurrogateRequestPath 'C:\External\Captures\stored-ffn.json' `
        -SurrogateCaptureSha256 $storedSha -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($stored.ffnSurrogate.request.captureFileSha256 -ceq $storedSha) 'Stored capture must use independently supplied digest.'
    Assert-True ($stored.ffnSurrogate.request.controls.rank -gt 0) 'Stored capture cannot select its own controls.'
    Assert-Throws -Message 'Stored live captures require a byte pin' -ExpectedPattern '-SurrogateCaptureSha256 must independently pin' -Action {
        [void](& $ffnScript -SurrogateRequestPath 'C:\External\Captures\stored-ffn.json')
    }

    $v2 = (& $ffnScript -PlanSchemaVersion 2 -Require512MiBEnvelope -FitPrompts @('ffn-fit-0', 'ffn-fit-1') -DevelopmentPrompts @('ffn-dev-0') -HeldoutPrompts @('ffn-hold-0') `
        -SwiftModelCheckPath 'C:\External\Tools\swift_model_check.exe' -FfnProbePath 'C:\External\Tools\ffn_patch_probe.exe' `
        -ModelPath 'C:\External\Models\bonsai25.gguf' -AdapterPath 'C:\External\Models\adapter.gguf' -AdapterScaleBits '3f800000' -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($v2.ffnPlan.request.schemaVersion -eq 2) 'Expected ffn-plan v2.'
    Assert-True ($v2.ffnPlan.request.requireMaterialTarget -eq $true) 'The selector must receive the material payload floor.'
    $expectedManifest = New-SplitManifest -Fit @('ffn-fit-0', 'ffn-fit-1') -Development @('ffn-dev-0') -Heldout @('ffn-hold-0') -RequireAllNonEmpty
    Assert-True ($v2.ffnPlan.request.fitPromptSha256s[0] -ceq $expectedManifest.fit[0]) 'v2 plan must use explicit FitPrompts.'
    Assert-True ($v2.ffnTiming.arguments -contains 'ffn-timing') 'Expected ffn-timing dry-run.'
    Assert-True ($v2.ffnProbeCapture.request.captureKind -ceq 'ffn-group-omission') 'Expected ffn-group-omission capture dry-run.'
    Assert-True ($v2.ffnCompensatedReplay.request.captureKind -ceq 'ffn-group-omission') 'Expected schema-3 replay dry-run.'
    foreach ($field in @('adapterPath', 'adapterScaleBits', 'modelPath', 'weightRepresentation', 'layer', 'runtimeSourceCommit')) {
        Assert-True ($v2.ffnCompensatedReplay.request.$field -ceq $v2.ffnProbeCapture.request.$field) "Replay changed capture field $field."
    }
    Assert-True ($v2.ffnCompensatedReplay.request.adapterScaleBits -ceq '3f800000') 'Expected the fitted adapter composition on replay.'
    Assert-True (-not [string]::IsNullOrWhiteSpace([string]$v2.ffnCompensatedReplay.request.patchPath)) 'Schema-3 replay must specify patchPath.'

    Assert-Throws -Message 'Live v2 requires explicit splits' -ExpectedPattern '-FitPrompts, -DevelopmentPrompts, and -HeldoutPrompts are required' -Action {
        [void](& $ffnScript -PlanSchemaVersion 2)
    }
    Assert-Throws -Message 'Live v2 independently pins all sensitivity evidence' -ExpectedPattern 'independently reviewed -SensitivityInputSha256' -Action {
        [void](& $ffnScript -PlanSchemaVersion 2 -FitPrompts @('fit') -DevelopmentPrompts @('dev') -HeldoutPrompts @('held'))
    }
    Assert-Throws -Message 'Geometry-only v1 does not accept a sensitivity evidence identity' -ExpectedPattern 'applies only to schema-2' -Action {
        [void](& $ffnScript -PlanSchemaVersion 1 -SensitivityInputSha256 ('e' * 64) -PrintRequestOnly)
    }
    $pinned = (& $ffnScript -PlanSchemaVersion 2 -SensitivityInputSha256 ('e' * 64) -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($pinned.expectedSelectionInputSha256 -ceq ('e' * 64)) 'Preview preserves the independently held complete sensitivity input pin.'
}

Invoke-TestCase -Name 'Merge-ArmObservations and Invoke-ThreeArmEval.ps1 (zero duplicate arms, no dummy metrics, -UseNativeExecute)' -Body {
    # 1. Counterbalanced aggregation: 6 runs (A, B, C, C, B, A) -> exactly 3 unique arms
    $acSnap = [pscustomobject]@{ acStatus = 'connected'; batterySaver = $false; chargePercent = 100 }
    $sixRuns = @(
        [pscustomobject]@{ arm = 'original-dense'; warmRequestMs = 100.0; peakPrivateBytes = 2000; rollbackStateParity = $true; powerBefore = $acSnap; powerAfter = $acSnap },
        [pscustomobject]@{ arm = 'edited-dense'; warmRequestMs = 95.0; peakPrivateBytes = 2100; rollbackStateParity = $true; powerBefore = $acSnap; powerAfter = $acSnap },
        [pscustomobject]@{ arm = 'edited-sparse'; warmRequestMs = 80.0; peakPrivateBytes = 1900; rollbackStateParity = $true; powerBefore = $acSnap; powerAfter = $acSnap },
        [pscustomobject]@{ arm = 'edited-sparse'; warmRequestMs = 84.0; peakPrivateBytes = 1950; rollbackStateParity = $true; powerBefore = $acSnap; powerAfter = $acSnap },
        [pscustomobject]@{ arm = 'edited-dense'; warmRequestMs = 97.0; peakPrivateBytes = 2050; rollbackStateParity = $false; powerBefore = $acSnap; powerAfter = $acSnap },
        [pscustomobject]@{ arm = 'original-dense'; warmRequestMs = 104.0; peakPrivateBytes = 2020; rollbackStateParity = $true; powerBefore = $acSnap; powerAfter = $acSnap }
    )
    $merged = @(Merge-ArmObservations -Observations $sixRuns -ArmOrder @('original-dense', 'edited-dense', 'edited-sparse'))
    Assert-True ($merged.Count -eq 3) "Expected 3 unique aggregated arms, got $($merged.Count)."
    Assert-True ($merged[0].arm -ceq 'original-dense' -and [double]$merged[0].warmRequestMs -eq 102.0) 'Expected averaged original-dense warmRequestMs=102.0.'
    Assert-True ($merged[1].arm -ceq 'edited-dense' -and $merged[1].rollbackStateParity -eq $false) 'Expected ANDed rollbackStateParity=false when one run fails.'
    Assert-True ($merged[2].arm -ceq 'edited-sparse' -and $merged[2].peakPrivateBytes -eq 1950) 'Expected max peakPrivateBytes=1950.'

    # 1b. Merge-ArmObservations preserves intermediate AC/battery/unknown transitions conservatively
    $batSnap = [pscustomobject]@{ acStatus = 'disconnected'; batterySaver = $false; chargePercent = 99 }
    $unkSnap = [pscustomobject]@{ acStatus = 'unknown'; batterySaver = $false; chargePercent = 98 }
    $midDropRuns = @(
        [pscustomobject]@{ arm = 'original-dense'; warmRequestMs = 100.0; powerBefore = $acSnap; powerAfter = $acSnap },
        [pscustomobject]@{ arm = 'original-dense'; warmRequestMs = 102.0; powerBefore = $batSnap; powerAfter = $acSnap }
    )
    $mergedDrop = @(Merge-ArmObservations -Observations $midDropRuns -ArmOrder @('original-dense'))
    Assert-True ($mergedDrop[0].powerBefore.acStatus -ceq 'connected' -and $mergedDrop[0].powerAfter.acStatus -ceq 'disconnected') 'Merge-ArmObservations must surface intermediate AC/battery drop.'

    $midUnkRuns = @(
        [pscustomobject]@{ arm = 'original-dense'; warmRequestMs = 100.0; powerBefore = $acSnap; powerAfter = $acSnap },
        [pscustomobject]@{ arm = 'original-dense'; warmRequestMs = 102.0; powerBefore = $unkSnap; powerAfter = $acSnap }
    )
    $mergedUnk = @(Merge-ArmObservations -Observations $midUnkRuns -ArmOrder @('original-dense'))
    Assert-True ($mergedUnk[0].powerBefore.acStatus -ceq 'unknown') 'Merge-ArmObservations must surface intermediate unknown snapshot.'

    # 2. Dry-run checks: counterbalanced unique arms, non-empty pairs, no dummy warmRequestMs=100.0
    $evalScript = Join-Path -Path $scriptsDir -ChildPath 'Invoke-ThreeArmEval.ps1'
    $res = (& $evalScript -OrderingMode counterbalanced -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($res.plan.command -ceq 'weight-edit-eval') 'Expected weight-edit-eval plan.'
    Assert-True ($res.plan.request.operation -ceq 'plan') 'Expected plan operation.'
    Assert-True ($null -ne $res.plan.request.pins.baseSha256) 'Expected plan pins.baseSha256.'
    Assert-True ($res.plan.request.orderingMode -ceq 'counterbalanced') 'Expected counterbalanced orderingMode.'
    Assert-True ($res.score.command -ceq 'weight-edit-eval') 'Expected weight-edit-eval score.'
    Assert-True ($res.score.request.operation -ceq 'score') 'Expected score operation.'
    Assert-True ($null -ne $res.score.request.aggregatePower) 'Expected score aggregatePower.'
    Assert-True ($res.score.request.aggregatePower.before.acStatus -ceq 'unknown' -and $res.score.request.aggregatePower.after.acStatus -ceq 'unknown') 'A missing historical power record must stay unknown.'
    Assert-True ($res.score.request.arms.Count -eq 3) "Expected 3 unique arms in score request, got $($res.score.request.arms.Count)."
    $uniqueArmNames = @($res.score.request.arms | ForEach-Object { $_.arm } | Select-Object -Unique)
    Assert-True ($uniqueArmNames.Count -eq 3) 'Expected zero duplicate arm names in score request.'
    Assert-True ($res.score.request.pairs.Count -ge 1) 'Expected non-empty pairs in score request.'
    Assert-True ($null -eq $res.score.request.arms[0].PSObject.Properties['warmRequestMs']) 'Template arm must not inject dummy warmRequestMs=100.0.'

    # 3. Live-mode fail-closed checks (no silent placeholder hashes, no dummy metrics, no empty pairs)
    $hexA = 'a' * 64
    Assert-Throws -Message 'Live mode requires real baseSha256' -ExpectedPattern 'pins\.baseSha256 is required in live mode' -Action {
        [void](& $evalScript -FitPrompts @('f0') -DevelopmentPrompts @('d0') -HeldoutPrompts @('h0'))
    }
    Assert-Throws -Message 'Live mode requires real arm observations / pairs' -ExpectedPattern 'requires real arm observations|requires non-empty paired observations' -Action {
        [void](& $evalScript -FitPrompts @('f0') -DevelopmentPrompts @('d0') -HeldoutPrompts @('h0') `
            -BaseSha256 $hexA -ParentSha256 ('b' * 64) -CandidateSha256 ('c' * 64))
    }

    # 4. -UseNativeExecute dry-run (W2 and W8)
    $execW8 = (& $evalScript -UseNativeExecute -ComparisonFamily w8-omitted-ffn `
        -OriginalAdapterPath 'C:\External\Artifacts\primary.gguf' -CommonAdapterSha256 ('e' * 64) -AdapterScale 0.5 `
        -SwiftModelCheckPath 'C:\External\Tools\swift_model_check.exe' `
        -CompactedFfnPlanPath 'C:\External\Artifacts\compacted-ffn.json' `
        -FfnCompensationPath 'C:\External\Artifacts\ffn-comp.json' -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($execW8.mode -ceq 'native-execute') 'Expected mode=native-execute.'
    Assert-True ($execW8.execute.command -ceq 'weight-edit-eval') 'Expected weight-edit-eval execute.'
    Assert-True ($execW8.execute.request.operation -ceq 'execute') 'Expected execute operation.'
    Assert-True ($execW8.execute.request.swiftModelCheckPath -like '*swift_model_check.exe') 'Expected swiftModelCheckPath.'
    Assert-True ($execW8.execute.request.compactedFfnPlanPath -like '*compacted-ffn.json') 'Expected compactedFfnPlanPath.'
    Assert-True ($execW8.execute.request.ffnCompensationPath -like '*ffn-comp.json') 'Expected ffnCompensationPath.'
    Assert-True ($execW8.execute.request.evidenceDirectory -like '*weight-edit-eval*') 'Expected evidenceDirectory.'
    Assert-True ($execW8.execute.request.prompts.Count -eq 1) 'Expected prompts array.'
    Assert-True ($execW8.execute.request.adapterScale -eq 0.5) 'W8 must retain the frozen common adapter scale.'
    Assert-True ($execW8.execute.request.pins.commonAdapterSha256 -ceq ('e' * 64)) 'W8 must retain the common adapter pin.'
    $w8Commands = (& $evalScript -ComparisonFamily w8-omitted-ffn -OrderingMode fixed `
        -SwiftModelCheckPath 'C:\External\Tools\swift_model_check.exe' -OriginalAdapterPath 'C:\External\Artifacts\primary.gguf' `
        -CommonAdapterSha256 ('e' * 64) -AdapterScale 0.5 -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    foreach ($arm in $w8Commands.swiftArmCommands) {
        $adapterIndex = [Array]::IndexOf($arm.arguments, '--multi-rank-adapter')
        Assert-True ($adapterIndex -ge 0 -and $arm.arguments[$adapterIndex + 1] -ceq 'C:\External\Artifacts\primary.gguf:0.5') 'All three W8 arms must reproduce the frozen common adapter.'
    }

    $execW2 = (& $evalScript -UseNativeExecute -ComparisonFamily w2-weight-edit `
        -SwiftModelCheckPath 'C:\External\Tools\swift_model_check.exe' `
        -ArmRollbackParity @{ 'original-dense' = $true; 'edited-dense' = $true; 'edited-sparse' = $true } `
        -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($execW2.execute.request.candidateAdapterPath -like '*edited-adapter.gguf') 'Expected candidateAdapterPath for W2 execute.'
    Assert-True ($null -eq $execW2.execute.request.PSObject.Properties['editedAdapterPath']) 'Must not emit legacy editedAdapterPath.'
    Assert-True ($execW2.execute.request.armRollbackParity.'edited-sparse' -eq $true) 'Expected forwarded armRollbackParity.'

    # 5. Counterbalanced SwiftModelCheckPath per-invocation evidence dirs and WeightRepresentation forwarding
    $smcPlanW2 = (& $evalScript -ComparisonFamily w2-weight-edit -OrderingMode counterbalanced `
        -WeightRepresentation ptq1 -SwiftModelCheckPath 'C:\External\Tools\swift_model_check.exe' -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($smcPlanW2.swiftArmCommands.Count -eq 6) "Expected 6 scheduled swiftArmCommands in counterbalanced mode, got $($smcPlanW2.swiftArmCommands.Count)."
    $evDirs = @($smcPlanW2.swiftArmCommands | ForEach-Object {
        $fwdIdx = [Array]::IndexOf($_.arguments, 'forward')
        $_.arguments[$fwdIdx + 2]
    })
    Assert-True ((@($evDirs | Select-Object -Unique)).Count -eq 6) 'Each counterbalanced invocation must use a unique arm-<name>-r<idx> evidence directory.'
    Assert-True ($evDirs[0] -like '*arm-original-dense-r0') 'Expected arm-original-dense-r0 on first invocation.'
    Assert-True ($evDirs[5] -like '*arm-original-dense-r5') 'Expected arm-original-dense-r5 on pass-2 invocation.'
    $ptqIdx = [Array]::IndexOf($smcPlanW2.swiftArmCommands[0].arguments, '--bonsai-2-5')
    Assert-True ($ptqIdx -ge 0 -and $smcPlanW2.swiftArmCommands[0].arguments[$ptqIdx + 1] -ceq 'ptq1') 'Expected --bonsai-2-5 ptq1 for W2 WeightRepresentation=ptq1.'
}

Invoke-TestCase -Name 'Invoke-SteeringPipeline.ps1 -PrintRequestOnly across Capture, Extract, Inspect, Plan, Compare, and invalid inputs' -Body {
    $steerScript = Join-Path -Path $scriptsDir -ChildPath 'Invoke-SteeringPipeline.ps1'

    $cap = (& $steerScript -Operation Capture -ModelProfile bonsai-2-5-pq2 -RowWorkers 8 `
        -LayerMin 24 -LayerMax 47 -TokenIds @(1, 2, 3, 4) -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($cap.operation -ceq 'capture') 'Expected operation=capture.'
    Assert-True ($cap.capture.command -ceq 'residual-capture') 'Expected residual-capture command.'
    Assert-True ($cap.capture.arguments -contains 'residual-capture') 'Expected residual-capture arg.'
    Assert-True ($cap.capture.arguments -contains '24-47') 'Expected layer range 24-47.'
    Assert-True ($cap.capture.arguments -contains '1,2,3,4') 'Expected token list 1,2,3,4.'

    $cmp = (& $steerScript -Operation Compare -SampleId 'steer-cmp-1' -Category dialogue -TokenIds @(1, 2, 3, 4) -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($cmp.operation -ceq 'compare') 'Expected operation=compare.'
    Assert-True ($cmp.teacherForcedCompare.command -ceq 'teacher-forced-compare') 'Expected teacher-forced-compare command.'
    Assert-True ($cmp.teacherForcedCompare.request.sampleId -ceq 'steer-cmp-1') 'Expected sampleId.'
    Assert-True ($cmp.teacherForcedCompare.request.tokenIds.Count -eq 4) 'Expected 4 tokenIds.'
    Assert-True ($null -eq $cmp.teacherForcedCompare.request.PSObject.Properties['greedySteps']) 'Compare must omit greedySteps.'

    Assert-Throws -Message 'Compare rejects < 2 tokens' -ExpectedPattern '2\.\.16 tokenIds' -Action {
        [void](& $steerScript -Operation Compare -TokenIds @(1) -PrintRequestOnly)
    }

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

Invoke-TestCase -Name 'Steering receipt paths respect PowerShell location and protect existing evidence' -Body {
    $steerScript = Join-Path -Path $scriptsDir -ChildPath 'Invoke-SteeringPipeline.ps1'
    $name = "steering-$([Guid]::NewGuid().ToString('N')).json"
    $summary = Join-Path -Path ([System.IO.Path]::GetTempPath()) -ChildPath $name
    Push-Location -LiteralPath ([System.IO.Path]::GetTempPath())
    try {
        Assert-Throws -Message 'Summary cannot overwrite artifact' -ExpectedPattern 'must differ' -Action {
            [void](& $steerScript -Operation Capture -OutputPath ".\$name" -SummaryOutputPath $summary -PrintRequestOnly)
        }
        $json = & $steerScript -Operation Extract -PositiveCapturePaths '.\positive.sb2cap01' -OutputPath '.\out.sb2str02' -SummaryOutputPath $name -PrintRequestOnly
        $preview = $json | ConvertFrom-Json -Depth 32
        Assert-True ($preview.steeringExtract.request.outputPath -eq (Join-Path $PWD 'out.sb2str02')) 'Resolve outputs using the current PowerShell location.'
        Assert-True ($preview.steeringExtract.request.positiveCapturePaths[0] -eq (Join-Path $PWD 'positive.sb2cap01')) 'Resolve inputs using the same location.'
        Assert-Throws -Message 'Summary cannot overwrite evidence' -ExpectedPattern 'new file' -Action {
            [void](& $steerScript -Operation Inspect -SummaryOutputPath $summary -PrintRequestOnly)
        }
        Assert-True ([System.IO.File]::ReadAllText($summary) -ceq $json) 'Previous receipt must stay unchanged.'
    } finally {
        Pop-Location
        if (Test-Path -LiteralPath $summary -PathType Leaf) { Remove-Item -LiteralPath $summary -Force }
    }
}

Invoke-TestCase -Name 'Steering capture tool lookup failure records both power observations' -Body {
    $steerScript = Join-Path -Path $scriptsDir -ChildPath 'Invoke-SteeringPipeline.ps1'
    $summary = Join-Path ([System.IO.Path]::GetTempPath()) "steering-failure-$([Guid]::NewGuid().ToString('N')).json"
    try {
        # The missing explicit tools path fails resolution before any native process can start.
        Assert-Throws -Message 'Failed capture must still throw' -ExpectedPattern 'BonsaiToolsPath.*Power observations' -Action {
            [void](& $steerScript -Operation Capture -BonsaiToolsPath "$summary.missing" -SummaryOutputPath $summary `
                -ModelPath $steerScript -SwiftModelCheckPath $steerScript -ExpectedCheckerSha256 ('a' * 64) `
                -TokenIds @(1, 2) -OutputPath "$summary.sb2cap01")
        }
        $failed = Get-Content -LiteralPath $summary -Raw -Encoding utf8 | ConvertFrom-Json -Depth 32
        Assert-True ($failed.failure.stage -ceq 'residual-capture' -and $null -eq $failed.capture -and $null -eq $failed.captureInvocation) 'A failed arm cannot supply capture evidence.'
        Assert-True ($null -ne $failed.power.before.acConnected -and $null -ne $failed.power.after.acConnected) 'Both power observations must be recorded even if unknown.'
    } finally {
        if (Test-Path -LiteralPath $summary -PathType Leaf) { Remove-Item -LiteralPath $summary -Force }
    }
}

Invoke-TestCase -Name 'Steering capture uses matching writer sites, pins and fit masks' -Body {
    $steerScript = Join-Path -Path $scriptsDir -ChildPath 'Invoke-SteeringPipeline.ps1'
    $pin = 'b' * 64
    $cap = (& $steerScript -Operation Capture -ModelProfile bonsai-2-5-ptq1 -CaptureSite FFN-Down -Backend NEON -LayerMin 24 -LayerMax 47 -ExpectedCheckerSha256 $pin -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    $request = $cap.capture.request
    Assert-True ($request.expectedCheckerSha256 -ceq $pin -and $request.backend -ceq 'neon') 'Expected canonical checker and backend identity.'
    Assert-True ($request.layerSelection -ceq 'ffn-down@24-47' -and $cap.capture.arguments -ccontains $request.layerSelection) 'Expected FFN writer at the requested layers.'
    Assert-True ($request.modelPath -like '*-PTQ1_0.gguf' -and $cap.capture.arguments -ccontains 'ptq1') 'Expected PTQ1 preview.'
    $attention = (& $steerScript -Operation Capture -ModelProfile nariq-2.5bpw -CaptureSite attention -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($attention.capture.request.layerSelection -ceq 'attention@all') 'Expected attention at all layers.'
    Assert-True ($attention.capture.request.modelPath -like '*-NariQ-2.5bpw.gguf' -and $attention.capture.arguments -ccontains '--nariq') 'Expected NariQ preview.'
    $legacy = (& $steerScript -Operation Capture -LayerSelection '12,24' -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($legacy.capture.request.layerSelection -ceq '12,24') 'Default post-block capture must work with legacy checkers.'
    foreach ($item in @{site='ffn-down'; mask=8}, @{site='attention'; mask=6}, @{site='post-block'; mask=14}) {
        $fit = (& $steerScript -Operation Extract -CaptureSite $item.site -PrintRequestOnly) | ConvertFrom-Json -Depth 32
        Assert-True ($fit.steeringExtract.request.siteMask -eq $item.mask) "Expected mask $($item.mask) for $($item.site)."
    }
    Assert-Throws -Message 'Capture requires a checker pin before live intake' -ExpectedPattern 'ExpectedCheckerSha256 is required' -Action {
        [void](& $steerScript -Operation Capture)
    }
    Assert-Throws -Message 'Conflicting masks' -ExpectedPattern 'requires -SiteMask 8' -Action {
        [void](& $steerScript -Operation Extract -CaptureSite ffn-down -SiteMask 6 -PrintRequestOnly)
    }
    Assert-Throws -Message 'Conflicting layer and writer arguments' -ExpectedPattern 'only layers' -Action {
        [void](& $steerScript -Operation Capture -CaptureSite attention -LayerSelection 'ffn-down@all' -PrintRequestOnly)
    }
    Assert-Throws -Message 'Writer capture cannot apply a prior direction' -ExpectedPattern 'unsteered' -Action {
        [void](& $steerScript -Operation Capture -CaptureSite attention -ResidualDirectionSpec 'C:\Edits\prior.bin:0.0' -PrintRequestOnly)
    }
    Assert-Throws -Message 'Writer fitting requires evidence' -ExpectedPattern 'CaptureEvidencePath' -Action {
        [void](& $steerScript -Operation Extract -CaptureSite attention)
    }
    Assert-Throws -Message 'Drop no CAST threshold' -ExpectedPattern 'requires -CastGate' -Action {
        [void](& $steerScript -Operation Extract -CastThresholdQuantile 0.9 -PrintRequestOnly)
    }
    Assert-Throws -Message 'Drop no half-space threshold' -ExpectedPattern 'requires rectified' -Action {
        [void](& $steerScript -Operation Extract -ThresholdQuantile 0.9 -Rectified $false -PrintRequestOnly)
    }
}

Invoke-TestCase -Name 'Steering comparison binds each loaded direction including loaded-zero controls' -Body {
    $steerScript = Join-Path -Path $scriptsDir -ChildPath 'Invoke-SteeringPipeline.ps1'
    $direction = 'C:\Edits\candidate.sb2str02'
    $preview = (& $steerScript -Operation Compare -CandidateResidualDirectionPath $direction -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    $pair = $preview.teacherForcedCompare.request
    Assert-True ($pair.candidate.residualDirectionPath -ceq $direction) 'Expected candidate direction path.'
    Assert-True ($null -eq $pair.reference.PSObject.Properties['residualDirectionPath']) 'Unloaded baseline must omit the steering artifact.'
    Assert-True ($pair.reference.checkerSha256 -ceq $pair.candidate.checkerSha256) 'Expected matched checker in preview.'
    $pairArgs = @{
        Operation = 'Compare'
        ReferenceResidualDirectionPath = $direction
        CandidateResidualDirectionPath = $direction
        ReferenceStdoutSha256 = '1' * 64
        CandidateStdoutSha256 = '2' * 64
        ReferenceVariant = 'PQ2'
        CandidateVariant = 'PQ2'
    }
    $loaded = (& $steerScript @pairArgs -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    $pair = $loaded.teacherForcedCompare.request
    Assert-True ($pair.reference.residualDirectionPath -ceq $direction -and $pair.candidate.residualDirectionPath -ceq $direction) 'Both loaded arms require the direction.'
    Assert-True ($pair.reference.stdoutSha256 -ceq ('1' * 64) -and $pair.candidate.stdoutSha256 -ceq ('2' * 64)) 'Expected distinct stdout pins.'
    Assert-True ($pair.reference.variant -ceq 'pq2' -and $pair.candidate.variant -ceq 'pq2') 'Expected canonical variant names.'
    Assert-Throws -Message 'No silent override of comparison request' -ExpectedPattern 'CompareRequestPath' -Action {
        [void](& $steerScript @pairArgs -CompareRequestPath 'C:\Edits\request.json' -PrintRequestOnly)
    }
    Assert-Throws -Message 'Steering comparison needs frozen stdout identities' -ExpectedPattern 'ReferenceStdoutSha256 is required' -Action {
        [void](& $steerScript -Operation Compare -CandidateResidualDirectionPath $direction -ReferenceDir $scriptsDir -CandidateDir $scriptsDir -TokenIds @(1, 2))
    }
}

Invoke-TestCase -Name 'Steering activation replays the pinned extraction recipe only on explicit request' -Body {
    $steerScript = Join-Path -Path $scriptsDir -ChildPath 'Invoke-SteeringPipeline.ps1'
    $evidencePath = [System.IO.Path]::GetTempFileName()
    try {
        $evidence = @{
            modelSha256 = 'a' * 64
            checkerSha256 = 'b' * 64
            graphIdentity = 'fixture'
            captureSite = 'attention'
            backend = 'neon'
            rowWorkers = 4
            positive = @(@{ path = 'C:\Edits\target.json'; sha256 = '1' * 64; promptTokensSha256 = '2' * 64 })
            negative = @(@{ path = 'C:\Edits\contrast.json'; sha256 = '3' * 64; promptTokensSha256 = '4' * 64 })
        }
        [System.IO.File]::WriteAllText($evidencePath, ($evidence | ConvertTo-Json -Depth 8))
        $recipe = @{
            CaptureEvidencePath = $evidencePath
            PositiveCapturePaths = @('C:\Edits\target.sb2cap01')
            NegativeCapturePaths = @('C:\Edits\contrast.sb2cap01')
            Rank = 2
            DepthCurve = 'Cosine'
            CastGate = $true
            WithdrawalTokens = 32
            DefaultNormPreserving = $false
            PrintRequestOnly = $true
        }
        $preview = (& $steerScript -Operation Activate -DataDirectory 'C:\Bonsai' @recipe) | ConvertFrom-Json -Depth 32
        $request = $preview.steeringExtract.request
        Assert-True ($request.operation -ceq 'activate-steering' -and $request.dataDirectory -ceq 'C:\Bonsai') 'Expected activation request.'
        Assert-True ($request.replaceExisting -eq $false -and $null -eq $request.PSObject.Properties['primaryPath']) 'Preserve local choices by default.'
        $nested = $request.extract
        foreach ($field in 'operation', 'outputPath', 'exportV1Path') {
            Assert-True ($null -eq $nested.PSObject.Properties[$field]) "Unexpected $field in internal recipe."
        }
        Assert-True ($nested.captureEvidence.positive[0].promptTokensSha256 -ceq ('2' * 64)) 'Expected original prompt pin.'
        Assert-True ($nested.siteMask -eq 6) 'Expected the attention mask in activation.'
        Assert-Throws -Message 'Wrong writer in capture evidence' -ExpectedPattern 'captureEvidence.captureSite' -Action {
            [void](& $steerScript -Operation Extract -CaptureSite ffn-down @recipe)
        }
        Assert-True ($nested.negativeCapturePaths[0] -ceq 'C:\Edits\contrast.sb2cap01') 'Expected original contrast path.'
        Assert-True ($nested.rank -eq 2 -and $nested.depthCurve -ceq 'cosine' -and $nested.castGate) 'Expected replayed fit options.'
        Assert-True ($nested.withdrawalTokens -eq 32 -and $nested.defaultNormPreserving -eq $false) 'Expected replayed runtime controls.'
        $replace = (& $steerScript -Operation Activate -DataDirectory 'C:\Bonsai' -PrimaryPath 'C:\Edits\primary.gguf' -ReplaceExisting @recipe) | ConvertFrom-Json -Depth 32
        Assert-True ($replace.steeringExtract.request.replaceExisting -and $replace.steeringExtract.request.primaryPath -ceq 'C:\Edits\primary.gguf') 'Expected explicit replacement and primary adapter.'
        Assert-Throws -Message 'Activation cannot use unpinned inputs' -ExpectedPattern 'CaptureEvidencePath' -Action {
            [void](& $steerScript -Operation Activate -DataDirectory 'C:\Bonsai' -PrintRequestOnly)
        }
        Assert-Throws -Message 'Activation cannot direct output' -ExpectedPattern 'owns the bundle' -Action {
            [void](& $steerScript -Operation Activate -DataDirectory 'C:\Bonsai' -OutputPath 'C:\Edits\bad' @recipe)
        }
        Assert-Throws -Message 'Activation cannot override base' -ExpectedPattern 'ModelProfile' -Action {
            [void](& $steerScript -Operation Activate -DataDirectory 'C:\Bonsai' -ModelProfile 'bonsai-2-5-ptq1' @recipe)
        }
        Assert-Throws -Message 'Ordinary extraction cannot activate' -ExpectedPattern 'apply only' -Action {
            [void](& $steerScript -Operation Extract -ReplaceExisting @recipe)
        }
        [System.IO.File]::WriteAllText($evidencePath, 'null')
        Assert-Throws -Message 'Explicit evidence cannot fall back to unbound extraction' -ExpectedPattern 'evidence object' -Action {
            [void](& $steerScript -Operation Extract @recipe)
        }
    } finally {
        Remove-Item -LiteralPath $evidencePath -Force
    }
}

Invoke-TestCase -Name 'Invoke-Zwz2ProjectorScreen.ps1 -PrintRequestOnly across all 8 modes, external staging, UTC format, and budget bounds' -Body {
    $zwz2Script = Join-Path -Path $scriptsDir -ChildPath 'Invoke-Zwz2ProjectorScreen.ps1'

    $pairRaw = (& $zwz2Script -Mode DiscoveryPair -Profile single-image-tiled -AllowanceSeconds 840 -EstimatedTotalSeconds 660 `
        -BudgetReason 'Preview only, two six-request arms.' `
        -Zwz2ServerPath 'C:\External\Build\prism-inference-server.exe' -CandidateSourceBuildTrial -PrintRequestOnly) | Out-String
    $pair = $pairRaw | ConvertFrom-Json -Depth 32
    Assert-True ($pair.printRequestOnly -eq $true) 'Expected printRequestOnly=true for DiscoveryPair.'
    Assert-True ($pair.mode -ceq 'DiscoveryPair') 'Expected Mode=DiscoveryPair.'
    Assert-True ($pairRaw -cmatch '"startedUtc":\s*"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{7}Z"') 'Expected 28-char canonical UTC timestamp ending in Z.'
    Assert-True (-not $pair.stagingDirectory.StartsWith($resolvedRoot, [StringComparison]::OrdinalIgnoreCase)) 'Staging directory must be outside repository root.'
    Assert-True ($pair.discoverBonsai.request.operation -ceq 'discover' -and $pair.discoverBonsai.request.projectorVariant -ceq 'bonsai') 'Expected bonsai discover request.'
    Assert-True ($pair.discoverBonsai.request.estimatedTotalSeconds -eq 330) 'DiscoveryPair should split EstimatedTotalSeconds across arms.'
    Assert-True ($pair.discoverZwz2.request.operation -ceq 'discover' -and $pair.discoverZwz2.request.projectorVariant -ceq 'zwz2') 'Expected zwz2 discover request.'
    Assert-True ($pair.discoverZwz2.request.sourceBuildTrial -eq $true) 'Expected sourceBuildTrial=true with -CandidateSourceBuildTrial.'
    Assert-True ($pair.compareProjector.request.operation -ceq 'compare-projector' -and $pair.compareProjector.request.mode -ceq 'discovery-screen') 'Expected discovery-screen compare-projector request.'
    Assert-True ($pair.compareProjector.request.zwz2.sourceBuildServerSha256 -cmatch '^[0-9a-f]{64}$') 'Expected sourceBuildServerSha256 when Zwz2 arm is a source-build trial.'
    Assert-True ($pair.readiness.request.operation -ceq 'readiness' -and $pair.readiness.request.track -ceq 'zwz2-projector') 'Expected zwz2-projector readiness request.'
    Assert-True ($pair.readiness.request.zwz2DiscoveryReceipt.receiptPath -ceq $pair.compareProjector.request.zwz2.receiptPath) 'Readiness must replay the same donor as CompareDiscovery.'

    $singleBonsai = (& $zwz2Script -Mode DiscoveryBonsai -Profile single-image -AllowanceSeconds 780 -EstimatedTotalSeconds 700 -BudgetReason 'Preview of six untiled requests.' -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($singleBonsai.discoverBonsai.request.profile -ceq 'single-image') 'Expected single-image profile.'
    Assert-True ($singleBonsai.discoverBonsai.request.estimatedTotalSeconds -eq 700) 'Single-arm discovery should preserve full EstimatedTotalSeconds.'

    $singleZwz2 = (& $zwz2Script -Mode DiscoveryZwz2 -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($singleZwz2.discoverZwz2.request.sourceBuildTrial -eq $false) 'Locked server Zwz2 discovery should set sourceBuildTrial=false.'

    Assert-Throws -Message 'Do not assume the historical X2 baseline' -ExpectedPattern '-BonsaiDiscoveryReceiptPath is required' -Action {
        [void](& $zwz2Script -Mode CompareDiscovery -Zwz2DiscoveryReceiptPath 'C:\External\zwz2-discovery.json' -PrintRequestOnly)
    }
    Assert-Throws -Message 'Require the donor receipt' -ExpectedPattern '-Zwz2DiscoveryReceiptPath is required' -Action {
        [void](& $zwz2Script -Mode CompareDiscovery -BonsaiDiscoveryReceiptPath 'C:\External\baseline.json' -PrintRequestOnly)
    }
    $baseline = Join-Path $resolvedRoot 'docs/evidence/zwz2-pq2-x2-tiled-discovery.json'
    $cmpDisc = (& $zwz2Script -Mode CompareDiscovery -BonsaiDiscoveryReceiptPath $baseline -Zwz2DiscoveryReceiptPath 'C:\External\zwz2-discovery.json' -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($cmpDisc.mode -ceq 'CompareDiscovery') 'Expected Mode=CompareDiscovery.'
    Assert-True ($cmpDisc.compareProjector.command -ceq 'zwz2-screen') 'CompareDiscovery must target zwz2-screen.'
    Assert-True ($cmpDisc.compareProjector.request.operation -ceq 'compare-projector' -and $cmpDisc.compareProjector.request.mode -ceq 'discovery-screen') 'Expected discovery-screen compare-projector request.'
    Assert-True (-not $cmpDisc.compareProjector.request.bonsai.receiptPath.StartsWith($resolvedRoot, [StringComparison]::OrdinalIgnoreCase)) 'CompareDiscovery must stage the selected Bonsai receipt outside repo root.'
    Assert-True ($cmpDisc.compareProjector.request.bonsai.receiptSha256 -ceq (Get-FileHash -LiteralPath $baseline).Hash.ToLowerInvariant()) 'Expected the selected Bonsai receipt SHA-256.'
    Assert-True ($cmpDisc.compareProjector.request.zwz2.receiptPath -like '*zwz2-discovery.json') 'Expected ZwZ2 discovery receipt path.'

    $heldout = (& $zwz2Script -Mode HeldoutPair -AdapterMode daisyrose -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($heldout.captureProjector.request.operation -ceq 'capture-projector') 'Expected capture-projector operation.'
    Assert-True ($heldout.captureProjector.request.adapterMode -ceq 'daisyrose') 'Expected adapterMode=daisyrose.'
    Assert-True (-not [string]::IsNullOrWhiteSpace([string]$heldout.captureProjector.request.serverPath)) 'HeldoutPair must emit serverPath.'
    Assert-True ($heldout.captureProjector.request.serverSha256 -cmatch '^[0-9a-f]{64}$') 'HeldoutPair must emit serverSha256.'
    Assert-True (-not [string]::IsNullOrWhiteSpace([string]$heldout.captureProjector.request.daisyRoseAdapterPath)) 'HeldoutPair daisyrose must emit daisyRoseAdapterPath.'
    Assert-True ($heldout.captureProjector.request.bonsaiMmprojPath -like '*6ed5e12bf84b7a63069882c91dd9e9218647d17b*Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf') 'Expected shared Bonsai mmproj cache path.'
    Assert-True ($null -eq $heldout.captureProjector.request.PSObject.Properties['bonsaiServerPath']) 'Non-trial HeldoutPair must omit bonsaiServerPath.'
    Assert-True ($null -eq $heldout.captureProjector.request.PSObject.Properties['zwz2ServerPath']) 'HeldoutPair must not emit legacy zwz2ServerPath.'
    Assert-True ($null -eq $heldout.captureProjector.request.PSObject.Properties['adapterPath']) 'HeldoutPair must not emit legacy adapterPath.'
    Assert-True ($null -eq $heldout.captureProjector.request.PSObject.Properties['zwz2ServerSha256']) 'HeldoutPair must not emit legacy zwz2ServerSha256.'
    Assert-True (-not [string]::IsNullOrWhiteSpace([string]$heldout.captureProjector.request.responsesOutputPath)) 'Expected responsesOutputPath.'
    Assert-True (-not [string]::IsNullOrWhiteSpace([string]$heldout.captureProjector.request.evidenceOutputPath)) 'Expected evidenceOutputPath.'
    Assert-True (-not [string]::IsNullOrWhiteSpace([string]$heldout.captureProjector.request.outputPath)) 'Expected outputPath.'

    $heldoutSplit = (& $zwz2Script -Mode HeldoutPair -SourceBuildTrial -Zwz2ServerPath 'C:\External\Build\zwz2-server.exe' `
        -BonsaiServerPath 'C:\External\Build\bonsai-server.exe' -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($heldoutSplit.captureProjector.request.sourceBuildTrial -eq $true) 'Expected sourceBuildTrial=true.'
    Assert-True ($heldoutSplit.captureProjector.request.serverPath -like '*zwz2-server*prism-inference-server.exe') 'Expected staged ZwZ2 candidate serverPath.'
    Assert-True ($heldoutSplit.captureProjector.request.bonsaiServerPath -like '*bonsai-server*prism-inference-server.exe') 'Expected staged split bonsaiServerPath.'
    Assert-True ($heldoutSplit.captureProjector.request.bonsaiServerSha256 -cmatch '^[0-9a-f]{64}$') 'Expected bonsaiServerSha256.'

    Assert-Throws -Message 'Reject -BonsaiServerPath on non-trial HeldoutPair' -ExpectedPattern '-SourceBuildTrial' -Action {
        [void](& $zwz2Script -Mode HeldoutPair -BonsaiServerPath 'C:\External\Build\bonsai-server.exe' -PrintRequestOnly)
    }

    $saltHex = 'ab' * 32
    $prep = (& $zwz2Script -Mode PrepareReview -CaptureReceiptPath 'C:\External\cap.json' -EvidencePath 'C:\External\ev.json' `
        -ResponsesPath 'C:\External\resp.json' -BlindSalt $saltHex -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($prep.mode -ceq 'PrepareReview') 'Expected Mode=PrepareReview.'
    Assert-True ($prep.prepareProjectorReview.command -ceq 'zwz2-screen') 'PrepareReview must target zwz2-screen.'
    Assert-True ($prep.prepareProjectorReview.request.operation -ceq 'prepare-projector-review') 'Expected prepare-projector-review operation.'
    Assert-True ($prep.prepareProjectorReview.request.captureReceiptPath -like '*cap.json') 'Expected captureReceiptPath.'
    Assert-True ($prep.prepareProjectorReview.request.captureReceiptSha256 -cmatch '^[0-9a-f]{64}$') 'Expected captureReceiptSha256.'
    Assert-True ($prep.prepareProjectorReview.request.evidencePath -like '*ev.json') 'Expected evidencePath.'
    Assert-True ($prep.prepareProjectorReview.request.responsesPath -like '*resp.json') 'Expected responsesPath.'
    Assert-True (-not [string]::IsNullOrWhiteSpace([string]$prep.prepareProjectorReview.request.blindKeyPath)) 'Expected blindKeyPath.'
    Assert-True (-not [string]::IsNullOrWhiteSpace([string]$prep.prepareProjectorReview.request.packetOutputPath)) 'Expected packetOutputPath.'
    Assert-True ($prep.prepareProjectorReview.request.reviewerContextPaths.Count -eq 2) 'Expected 2 reviewerContextPaths.'
    Assert-True ($prep.prepareProjectorReview.request.blindSalt -ceq $saltHex) 'Expected blindSalt.'

    $applyCmp = (& $zwz2Script -Mode ApplyAndCompare -ExpectedAdapterMode daisyrose `
        -CaptureReceiptPath 'C:\External\cap.json' -EvidencePath 'C:\External\ev.json' `
        -BlindKeyPath 'C:\External\key.json' -PacketPath 'C:\External\pkt.json' `
        -PrimaryReviewPath 'C:\External\r1.json' -SecondaryReviewPath 'C:\External\r2.json' `
        -ReviewerContextPaths @('C:\External\ctx1.json', 'C:\External\ctx2.json') -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($applyCmp.mode -ceq 'ApplyAndCompare') 'Expected Mode=ApplyAndCompare.'
    Assert-True ($applyCmp.applyProjectorReview.command -ceq 'zwz2-screen') 'ApplyAndCompare step 1 must target zwz2-screen.'
    Assert-True ($applyCmp.applyProjectorReview.request.operation -ceq 'apply-projector-review') 'Expected apply-projector-review operation.'
    Assert-True ($applyCmp.applyProjectorReview.request.captureReceiptSha256 -cmatch '^[0-9a-f]{64}$') 'Expected apply captureReceiptSha256.'
    Assert-True ($applyCmp.applyProjectorReview.request.evidenceSha256 -cmatch '^[0-9a-f]{64}$') 'Expected apply evidenceSha256.'
    Assert-True ($applyCmp.applyProjectorReview.request.blindKeySha256 -cmatch '^[0-9a-f]{64}$') 'Expected apply blindKeySha256.'
    Assert-True ($applyCmp.applyProjectorReview.request.packetSha256 -cmatch '^[0-9a-f]{64}$') 'Expected apply packetSha256.'
    Assert-True ($applyCmp.applyProjectorReview.request.primaryReviewSha256 -cmatch '^[0-9a-f]{64}$') 'Expected apply primaryReviewSha256.'
    Assert-True ($applyCmp.applyProjectorReview.request.secondaryReviewSha256 -cmatch '^[0-9a-f]{64}$') 'Expected apply secondaryReviewSha256.'
    Assert-True ($applyCmp.applyProjectorReview.request.imageQualifications.Count -eq 2) 'Expected 2 imageQualifications.'
    Assert-True ($applyCmp.applyProjectorReview.request.reviewerContexts.Count -eq 2) 'Expected 2 reviewerContexts.'
    Assert-True (-not [string]::IsNullOrWhiteSpace([string]$applyCmp.applyProjectorReview.request.outputPath)) 'Expected scored evidence outputPath.'
    Assert-True ($applyCmp.compareProjector.command -ceq 'zwz2-screen') 'ApplyAndCompare step 2 must target zwz2-screen.'
    Assert-True ($applyCmp.compareProjector.request.operation -ceq 'compare-projector') 'Expected compare-projector operation.'
    Assert-True ($applyCmp.compareProjector.request.mode -ceq 'heldout-pair') 'Expected heldout-pair mode.'
    Assert-True ($applyCmp.compareProjector.request.expectedAdapterMode -ceq 'daisyrose') 'Expected expectedAdapterMode=daisyrose.'
    Assert-True ($applyCmp.compareProjector.request.scoredEvidencePath -ceq $applyCmp.applyProjectorReview.request.outputPath) 'Expected scoredEvidencePath to match apply outputPath.'
    Assert-True ($applyCmp.compareProjector.request.applyReceiptSha256 -cmatch '^[0-9a-f]{64}$') 'Expected applyReceiptSha256.'

    $ready = (& $zwz2Script -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($ready.mode -ceq 'Readiness' -and $ready.allowanceSeconds -eq 300) 'Default to model-free readiness and five minutes.'
    Assert-Throws -Message 'Live model capture needs an estimate' -ExpectedPattern '-EstimatedTotalSeconds is required' -Action {
        [void](& $zwz2Script -Mode DiscoveryBonsai)
    }
    Assert-True ($ready.readiness.request.u5Alpha.sha256 -cmatch '^[0-9a-f]{64}$') 'Expected U5 Alpha sha256.'
    Assert-True ($ready.readiness.request.u5Bravo.sha256 -cmatch '^[0-9a-f]{64}$') 'Expected U5 Bravo sha256.'

    $readyExt = (& $zwz2Script -Mode Readiness -Track zwz2-projector `
        -BonsaiDiscoveryReceiptPath $baseline -Zwz2DiscoveryReceiptPath 'C:\External\x2-zwz2.json' `
        -X1DiscoveryReceiptPath 'C:\External\x1-disc.json' `
        -X1Zwz2DiscoveryReceiptPath 'C:\External\x1-zwz2.json' `
        -HeldoutProjectorComparePath 'C:\External\none-cmp.json' `
        -HeldoutDaisyroseComparePath 'C:\External\daisy-cmp.json' -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($readyExt.readiness.request.track -ceq 'zwz2-projector') 'Expected readiness track zwz2-projector.'
    Assert-True ($readyExt.readiness.request.discoveryReceipt.receiptPath -like '*discovery-bonsai-receipt.json') 'Expected a staged X2 Bonsai pin.'
    Assert-True ($readyExt.readiness.request.zwz2DiscoveryReceipt.receiptPath -like '*x2-zwz2.json') 'Expected the X2 donor pin.'
    Assert-True ($readyExt.readiness.request.x1Zwz2DiscoveryReceipt.receiptPath -like '*x1-zwz2.json') 'Expected the X1 donor pin.'
    $onlyDonor = (& $zwz2Script -Mode Readiness -Zwz2DiscoveryReceiptPath 'C:\External\donor.json' -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True (-not $onlyDonor.readiness.request.PSObject.Properties['discoveryReceipt']) 'A donor cannot fill the X2 baseline slot.'
    Assert-True ($readyExt.readiness.request.x1DiscoveryReceipt.receiptPath -like '*x1-disc.json') 'Expected x1DiscoveryReceipt.'
    Assert-True ($readyExt.readiness.request.x1DiscoveryReceipt.receiptSha256 -cmatch '^[0-9a-f]{64}$') 'Expected x1DiscoveryReceipt sha256.'
    Assert-True ($readyExt.readiness.request.heldoutProjectorCompare.operation -ceq 'compare-projector' -and $readyExt.readiness.request.heldoutProjectorCompare.mode -ceq 'heldout-pair' -and $readyExt.readiness.request.heldoutProjectorCompare.expectedAdapterMode -ceq 'none') 'Expected heldoutProjectorCompare none payload.'
    Assert-True ($readyExt.readiness.request.heldoutDaisyroseProjectorCompare.operation -ceq 'compare-projector' -and $readyExt.readiness.request.heldoutDaisyroseProjectorCompare.mode -ceq 'heldout-pair' -and $readyExt.readiness.request.heldoutDaisyroseProjectorCompare.expectedAdapterMode -ceq 'daisyrose') 'Expected heldoutDaisyroseProjectorCompare daisyrose payload.'

    $readyDonor = (& $zwz2Script -Mode Readiness -Track zwz2-donor-lora -PrintRequestOnly) | ConvertFrom-Json -Depth 32
    Assert-True ($readyDonor.readiness.request.track -ceq 'zwz2-donor-lora') 'Expected readiness track zwz2-donor-lora.'
    $tokenizer = $readyDonor.readiness.request.tokenizerReceipt
    $pq2Receipt = Join-Path $resolvedRoot 'docs/evidence/zwz2-pq2-tokenizer.json'
    Assert-True ($tokenizer.operation -ceq 'replay-tokenizer' -and $tokenizer.mode -ceq 'pq2') 'Donor readiness must replay the measured PQ2 tokenizer failure.'
    Assert-True ($tokenizer.receiptSha256 -ceq (Get-FileHash -LiteralPath $pq2Receipt -Algorithm SHA256).Hash.ToLowerInvariant()) 'Tokenizer receipt pin drifted.'
    Assert-True (-not $ready.readiness.request.PSObject.Properties['tokenizerReceipt']) 'Projector readiness must remain independent of weight-donor parity.'

    Assert-Throws -Message 'Reject EstimatedTotalSeconds > AllowanceSeconds' -ExpectedPattern 'must be within 1\.\.' -Action {
        [void](& $zwz2Script -AllowanceSeconds 300 -EstimatedTotalSeconds 301 -PrintRequestOnly)
    }
    Assert-Throws -Message 'Reject AllowanceSeconds > 300 without BudgetReason' -ExpectedPattern '-BudgetReason is required' -Action {
        [void](& $zwz2Script -AllowanceSeconds 400 -EstimatedTotalSeconds 300 -PrintRequestOnly)
    }
}

Invoke-TestCase -Name 'ZwZ2 discovery seals optional and extended budget reasons' -Body {
    $screen = Join-Path $scriptsDir 'Invoke-Zwz2ProjectorScreen.ps1'
    foreach ($options in @(@{}, @{ AllowanceSeconds = 301; BudgetReason = 'Extended discovery preview' })) {
        $previewJson = . $screen -Mode DiscoveryBonsai -EstimatedTotalSeconds 240 -PrintRequestOnly @options
        $request = (ConvertFrom-ProjectorReceipt -Json $previewJson).discoverBonsai.request
        # Native discovery echoes budgetReason unchanged. Replay requires exact equality.
        $power = ConvertTo-ObservedPowerSnapshot -Snapshot $null
        $envelope = @{
            Workload = 'Discovery envelope control'
            HelperSha256 = 'ab' * 32
            EstimatedSeconds = $request.estimatedTotalSeconds
            Allowance = $request.timeBudgetSeconds
            Reason = $request.budgetReason
            StartUtc = $request.ownerStartedUtc
            PowerBefore = $power
            PowerAfter = $power
            ExitCode = 0
            ElapsedMsBeforeSeal = 1
            DiscoveryReceipt = @{ budgetReason = $request.budgetReason }
        }
        $sealed = Build-OwnerDiscoveryEnvelope @envelope | ConvertTo-Json -Depth 8 | ConvertFrom-Json -DateKind String
        Assert-True ($sealed.budgetReason -ceq $sealed.discovery.budgetReason) 'The envelope must preserve the native reason.'
        Assert-True ($sealed.budgetReason -ceq [string]$options['BudgetReason']) 'The reason must match the selected allowance.'
    }
    Assert-Throws -Message 'Require a reason beyond five minutes' -ExpectedPattern '-BudgetReason is required' -Action {
        [void](& $screen -Mode DiscoveryBonsai -AllowanceSeconds 301 -EstimatedTotalSeconds 240 -PrintRequestOnly)
    }

    # Exercise the execution adapter with fake helpers and in-memory receipts.
    $pair = ConvertFrom-ProjectorReceipt -Json (. $screen -Mode DiscoveryPair -EstimatedTotalSeconds 241 -PrintRequestOnly)
    $runnerRevision = 'test-revision'
    $stagedTool = @{ path = 'test-tool'; sha256 = 'c' * 64 }
    $samples = [System.Collections.Generic.Queue[int]]::new([int[]]@(99, 98, 97, 96))
    function Get-HostPowerSnapshot {
        return @{ source = 'GetSystemPowerStatus'; acConnected = $true; batterySaver = $false; chargePercent = $samples.Dequeue() }
    }
    function Invoke-StagedZwz2Screen {
        param($ExePath, $StageRoot, $RequestName, $Request)
        $expected = if ($RequestName -ceq 'bonsai') { $pair.discoverBonsai.request } else { $pair.discoverZwz2.request }
        Assert-True (($Request | ConvertTo-Json -Compress) -ceq ($expected | ConvertTo-Json -Compress)) 'Preview and staged discovery requests differ.'
        if ($RequestName -ceq 'zwz2') {
            return @{ exitCode = 1; stderrText = 'test failure'; response = $null }
        }
        return @{ exitCode = 0; response = [pscustomobject]@{ status = 'repeatable-gap'; repeatableGap = $true } }
    }
    function Write-Utf8NoBomJson {
        param($Path, $Data)
        return @{ path = $Path; envelope = $Data }
    }
    $primary = Invoke-ProjectorDiscoveryArm -Variant bonsai -Server @{ path = $lockedServerPath } `
        -RequestName 'bonsai' -EstimatedSeconds 121 -Workload 'test' -ReceiptPath 'baseline'
    $donor = Invoke-ProjectorDiscoveryArm -Variant zwz2 -Server @{
        identity = @{ path = $lockedServerPath; sha256 = $lockedServerSha256 }
        sourceBuildTrial = $false
    } -RequestName 'zwz2' -EstimatedSeconds 121 -Workload 'test' -ReceiptPath 'donor'
    Assert-True ($primary.completed -and $primary.repeatableGap) 'Completed discovery was lost.'
    Assert-True (-not $donor.completed -and $donor.error -ceq 'test failure') 'Failed discovery was lost.'
    Assert-True ($primary.file.envelope.operatorPowerBefore.battery_percent -eq 99 -and $primary.file.envelope.operatorPowerAfter.battery_percent -eq 98) 'Wrong baseline power endpoints.'
    Assert-True ($donor.file.envelope.operatorPowerBefore.battery_percent -eq 97 -and $donor.file.envelope.operatorPowerAfter.battery_percent -eq 96) 'Wrong donor power endpoints.'
}

Invoke-TestCase -Name 'ZwZ2 replay preserves the exact owner timestamp' -Body {
    $null = . (Join-Path $scriptsDir 'Invoke-Zwz2ProjectorScreen.ps1') -Mode Readiness -PrintRequestOnly
    $native = ConvertFrom-ProjectorReceipt -Json '{"ownerClock":{"startedUtc":"2026-12-10T01:41:02.7598100Z"}}'
    $sealed = $native | ConvertTo-Json -Compress | ConvertFrom-Json -DateKind String
    Assert-True ($sealed.ownerClock.startedUtc -ceq '2026-12-10T01:41:02.7598100Z') 'The native UTC timestamp must survive receipt serialization.'
}

# 8. Language boundary check
Invoke-TestCase -Name 'tools/ci/check_owned_languages.ps1 passes' -Body {
    $langScript = Join-Path -Path $resolvedRoot -ChildPath 'tools/ci/check_owned_languages.ps1'
    $langOutput = & pwsh -NoLogo -NoProfile -File $langScript -Root $resolvedRoot 2>&1
    Assert-True ($LASTEXITCODE -eq 0) "check_owned_languages.ps1 failed (exit $LASTEXITCODE): $langOutput"
}

foreach ($name in $Case) {
    if (-not $matchedCases.Contains($name)) { throw "Unknown weight-editing test case '$name'." }
}
Write-Output "All $passedCount selected weight-editing script tests passed."
