#Requires -Version 7.6
<# Admit a prepared checker; recover or prepare helpers under native supervision. #>
[CmdletBinding()]
param(
    [string]$Root = (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent),
    [string]$TargetDirectory = (Join-Path ([IO.Path]::GetTempPath()) 'Bonsai-Push-Sanity-Cargo'),
    [switch]$Prepare,
    [ValidatePattern('^(?:[0-9a-f]{40}|[0-9a-f]{64})$')][string]$PreparationCommit
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$Root = [IO.Path]::GetFullPath($Root)
if ($PreparationCommit -and -not $Prepare) { throw 'A preparation commit requires -Prepare.' }

function Get-PushFileSha256([string]$Path) {
    $stream = [IO.File]::OpenRead($Path)
    try { [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($stream)).ToLowerInvariant() }
    finally { $stream.Dispose() }
}
function Get-PushInputIdentity([string[]]$Objects) {
    [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes(($Objects -join "`n")))).ToLowerInvariant()
}
function Format-PushElapsed([TimeSpan]$Elapsed) {
    '{0:0.0}s' -f $Elapsed.TotalSeconds
}
function Invoke-PushExternal([scriptblock]$Command) {
    $previousNativePref = $PSNativeCommandUseErrorActionPreference
    $PSNativeCommandUseErrorActionPreference = $false
    try {
        & $Command
    } finally {
        $PSNativeCommandUseErrorActionPreference = $previousNativePref
    }
}
function Get-PushCheckerIdentity([string]$Repository, [string]$Commit, [string[]]$Objects, [int]$ToolsIndex) {
    # Child tree identities bind every descendant. The only omitted file is
    # removed from the compiler's source view before synchronization.
    $entries = @(git -C $Repository -c core.quotePath=true ls-tree ("${Commit}:tools/ci"))
    $bound = @($entries.Where({ $_ -cnotmatch '^100644 blob [0-9a-f]{40,64}\tnative-boundary\.runner\.json$' }))
    $inputs = [string[]]$Objects.Clone()
    $inputs[$ToolsIndex] = Get-PushInputIdentity $bound
    Get-PushInputIdentity (@('runner-checker-build-view-v2') + $inputs)
}
function Test-PushHelperReceipt([string]$ReceiptPath, [string]$Image, [string]$SourceIdentity, [string]$SourceTreeIdentity) {
    if (-not (Test-Path -LiteralPath $Image -PathType Leaf) -or -not (Test-Path -LiteralPath $ReceiptPath -PathType Leaf)) { return $false }
    try {
        $receipt = Get-Content -LiteralPath $ReceiptPath -Raw | ConvertFrom-Json -AsHashtable
        if (-not ($receipt -is [Collections.IDictionary] -and
            $receipt.Contains('SchemaVersion') -and $receipt.Contains('SourceIdentity') -and $receipt.Contains('Sha256') -and
            $receipt.SchemaVersion -is [long] -and
            $receipt.SourceIdentity -is [string] -and $receipt.SourceIdentity -cmatch '^[0-9a-f]{64}$' -and
            $receipt.Sha256 -is [string] -and $receipt.Sha256 -cmatch '^[0-9a-f]{64}$')) { return $false }
        if ($SourceTreeIdentity) {
            if ($receipt.SchemaVersion -ne 2 -or $receipt.Count -ne 4 -or
                -not $receipt.Contains('SourceTreeIdentity') -or $receipt.SourceTreeIdentity -isnot [string] -or
                $receipt.SourceTreeIdentity -cnotmatch '^[0-9a-f]{64}$') { return $false }
            $matchesSource = if ($SourceIdentity) { $receipt.SourceIdentity -ceq $SourceIdentity }
                else { $receipt.SourceTreeIdentity -ceq $SourceTreeIdentity }
        } else {
            $matchesSource = $receipt.SchemaVersion -eq 1 -and $receipt.Count -eq 3 -and $receipt.SourceIdentity -ceq $SourceIdentity
        }
        return $matchesSource -and $receipt.Sha256 -ceq (Get-PushFileSha256 $Image)
    } catch { return $false }
}
function Copy-PushVerifiedChecker([string]$Tool, [string]$Copy, [string]$ReceiptPath, [string]$SourceIdentity, [string]$SourceTreeIdentity) {
    Invoke-PushFileRetry { [IO.File]::Copy($Tool, $Copy, $true) }
    if (-not (Test-PushHelperReceipt $ReceiptPath $Copy $SourceIdentity $SourceTreeIdentity)) {
        throw 'Push blocked: checker copy did not pass receipt verification.'
    }
    return $Copy
}
function Get-PushPowerSnapshot([string]$Checker) {
    if ($Checker) {
        try {
            $snapshot = & $Checker push-sanity --power-status
            if ($snapshot) { return $snapshot }
        }
        catch { [Console]::Error.WriteLine("[push-check] Power probe warning: $($_.Exception.Message)") }
    }
    Add-Type -AssemblyName System.Windows.Forms
    $power = [Windows.Forms.SystemInformation]::PowerStatus
    $ac = $power.PowerLineStatus
    $flags = $power.BatteryChargeStatus
    $charge = if ($flags -eq [Windows.Forms.BatteryChargeStatus]::Unknown -or
        ($flags -band [Windows.Forms.BatteryChargeStatus]::NoSystemBattery)) { 'unknown' }
    else { '{0}%' -f [math]::Round(100 * $power.BatteryLifePercent) }
    return "AC=$ac, $charge, Energy Saver=unknown"
}
function Lock-PushSourceCache([string]$Target, [Diagnostics.Stopwatch]$Started) {
    [void][IO.Directory]::CreateDirectory($Target)
    $lockPath = Join-Path $Target '.bonsai-source.lock'
    while ($true) {
        try {
            return [IO.File]::Open($lockPath, [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)
        } catch [IO.IOException] {
            if ($Started.Elapsed.TotalSeconds -ge 270) {
                throw 'Push blocked: timed out waiting for the source cache lock.'
            }
            [Threading.Thread]::Sleep(10)
        }
    }
}
function Remove-PushCacheEntry([IO.FileSystemInfo]$Entry) {
    if ($Entry.Attributes -band [IO.FileAttributes]::ReadOnly) {
        $Entry.Attributes = $Entry.Attributes -band (-bnot [IO.FileAttributes]::ReadOnly)
    }
    if ($Entry -is [IO.DirectoryInfo] -and -not ($Entry.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        $stack = [Collections.Generic.Stack[IO.DirectoryInfo]]::new()
        $dirs = [Collections.Generic.Stack[IO.DirectoryInfo]]::new()
        $stack.Push($Entry)
        while ($stack.Count -gt 0) {
            $dir = $stack.Pop()
            $dirs.Push($dir)
            foreach ($child in $dir.EnumerateFileSystemInfos()) {
                if ($child.Attributes -band [IO.FileAttributes]::ReadOnly) {
                    $child.Attributes = $child.Attributes -band (-bnot [IO.FileAttributes]::ReadOnly)
                }
                if ($child -is [IO.DirectoryInfo] -and -not ($child.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
                    $stack.Push($child)
                } else {
                    $child.Delete()
                }
            }
        }
        while ($dirs.Count -gt 0) {
            $dirs.Pop().Delete()
        }
    } else {
        $Entry.Delete()
    }
}
function Sync-PushSourceTree([string]$Source, [string]$Destination) {
    $srcRoot = [IO.DirectoryInfo]::new($Source)
    if ($srcRoot.Attributes -band [IO.FileAttributes]::ReparsePoint) {
        throw "Push blocked: source tree root '$Source' cannot be a symlink."
    }
    if ([IO.File]::Exists($Destination)) {
        Remove-PushCacheEntry ([IO.FileInfo]::new($Destination))
    } elseif ([IO.Directory]::Exists($Destination)) {
        $dstRootInfo = [IO.DirectoryInfo]::new($Destination)
        if ($dstRootInfo.Attributes -band [IO.FileAttributes]::ReparsePoint) {
            Remove-PushCacheEntry $dstRootInfo
        }
    }
    [void][IO.Directory]::CreateDirectory($Destination)
    $pending = [Collections.Generic.Stack[object[]]]::new()
    $pending.Push(@($srcRoot, [IO.DirectoryInfo]::new($Destination)))
    while ($pending.Count -gt 0) {
        $pair = $pending.Pop()
        $srcDir = [IO.DirectoryInfo]$pair[0]
        $dstDir = [IO.DirectoryInfo]$pair[1]
        $srcMap = [Collections.Generic.Dictionary[string, IO.FileSystemInfo]]::new([StringComparer]::Ordinal)
        foreach ($entry in $srcDir.EnumerateFileSystemInfos()) {
            if ($entry.Attributes -band [IO.FileAttributes]::ReparsePoint) {
                throw "Push blocked: staged source entry '$($entry.FullName)' cannot be a symlink."
            }
            $srcMap[$entry.Name] = $entry
        }
        $kept = [Collections.Generic.Dictionary[string, IO.FileSystemInfo]]::new([StringComparer]::Ordinal)
        foreach ($dstEntry in @($dstDir.EnumerateFileSystemInfos())) {
            [IO.FileSystemInfo]$matched = $null
            if (-not $srcMap.TryGetValue($dstEntry.Name, [ref]$matched) -or
                ($dstEntry.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
                (($dstEntry -is [IO.DirectoryInfo]) -ne ($matched -is [IO.DirectoryInfo]))) {
                Remove-PushCacheEntry $dstEntry
            } else {
                $kept[$dstEntry.Name] = $dstEntry
            }
        }
        foreach ($item in $srcMap.GetEnumerator()) {
            $name = $item.Key
            $srcEntry = $item.Value
            $dstPath = Join-Path $dstDir.FullName $name
            [IO.FileSystemInfo]$dstEntry = $null
            $hasKept = $kept.TryGetValue($name, [ref]$dstEntry)
            if ($srcEntry -is [IO.DirectoryInfo]) {
                if (-not $hasKept) {
                    [void][IO.Directory]::CreateDirectory($dstPath)
                }
                $pending.Push(@($srcEntry, [IO.DirectoryInfo]::new($dstPath)))
            } else {
                $srcFile = [IO.FileInfo]$srcEntry
                $same = $false
                if ($hasKept) {
                    $dstFile = [IO.FileInfo]$dstEntry
                    if ($srcFile.Length -eq $dstFile.Length) {
                        $srcBytes = [IO.File]::ReadAllBytes($srcFile.FullName)
                        $dstBytes = [IO.File]::ReadAllBytes($dstFile.FullName)
                        # PowerShell 7.6 forbids ByRef-like ReadOnlySpan<byte> parameters on MemoryExtensions::SequenceEqual.
                        if ([System.Linq.Enumerable]::SequenceEqual([byte[]]$srcBytes, [byte[]]$dstBytes)) {
                            $same = $true
                        }
                    }
                    if (-not $same -and ($dstFile.Attributes -band [IO.FileAttributes]::ReadOnly)) {
                        $dstFile.Attributes = $dstFile.Attributes -band (-bnot [IO.FileAttributes]::ReadOnly)
                    }
                }
                if (-not $same) {
                    [void]$srcFile.CopyTo($dstPath, $true)
                }
            }
        }
    }
}
function Invoke-PushFileRetry([scriptblock]$Operation, [int]$MaxAttempts = 6, [int]$InitialDelayMs = 20) {
    $delayMs = $InitialDelayMs
    for ($attempt = 1; $attempt -le $MaxAttempts; $attempt++) {
        try {
            & $Operation
            return
        } catch {
            $exception = $_.Exception
            if ($exception -is [Management.Automation.ActionPreferenceStopException] -and $null -ne $exception.ErrorRecord) {
                $exception = $exception.ErrorRecord.Exception
            }
            $transient = ($exception -is [IO.IOException]) -or ($exception -is [UnauthorizedAccessException])
            if (-not $transient -or $attempt -ge $MaxAttempts) { throw }
            [Threading.Thread]::Sleep($delayMs)
            $delayMs = [Math]::Min($delayMs * 2, 320)
        }
    }
}
function Write-PushReceiptAtomic([string]$Path, [hashtable]$Receipt) {
    $directory = [IO.Path]::GetDirectoryName($Path)
    if ($directory) { [void][IO.Directory]::CreateDirectory($directory) }
    $partial = $Path + '.' + [guid]::NewGuid().ToString('N') + '.partial'
    $json = ($Receipt | ConvertTo-Json) + "`n"
    try {
        [IO.File]::WriteAllText($partial, $json, [Text.UTF8Encoding]::new($false))
        Invoke-PushFileRetry { [IO.File]::Move($partial, $Path, $true) }
    } finally {
        if ([IO.File]::Exists($partial)) {
            try { [IO.File]::Delete($partial) } catch { }
        }
    }
}
function Add-PushCargoToPath {
    if (Get-Command cargo.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1) {
        return
    }
    $candidates = [Collections.Generic.List[string]]::new()
    if (-not [string]::IsNullOrWhiteSpace($env:CARGO_HOME) -and [IO.Path]::IsPathFullyQualified($env:CARGO_HOME)) {
        [void]$candidates.Add((Join-Path $env:CARGO_HOME 'bin/cargo.exe'))
    }
    if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE) -and [IO.Path]::IsPathFullyQualified($env:USERPROFILE)) {
        [void]$candidates.Add((Join-Path $env:USERPROFILE '.cargo/bin/cargo.exe'))
    }
    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            $directory = [IO.Path]::GetDirectoryName([IO.Path]::GetFullPath($candidate))
            $current = [Environment]::GetEnvironmentVariable('PATH')
            $env:PATH = if ($current) {
                $directory + [IO.Path]::PathSeparator + $current
            } else {
                $directory
            }
            return
        }
    }
}
function Get-PushReleaseToolchain([string]$RepositoryRoot) {
    $raw = [IO.File]::ReadAllText((Join-Path $RepositoryRoot 'rust-toolchain.toml'))
    $match = [regex]::Match($raw, '(?m)^\s*channel\s*=\s*"(nightly-[0-9]{4}-[0-9]{2}-[0-9]{2})"\s*(?:#.*)?$')
    if (-not $match.Success) { throw 'Release bootstrap requires the repository-pinned dated nightly.' }
    "$($match.Groups[1].Value)-aarch64-pc-windows-msvc"
}
function Invoke-PushHelperPreparation([string]$RepositoryRoot,[string]$SourceRoot,[string]$Commit,[string]$CacheTarget,[string]$ScratchDirectory,[long]$BootstrapMilliseconds) {
    $maintenanceTool = $env:BONSAI_TOOLS_PATH
    if (-not $maintenanceTool -and $env:LOCALAPPDATA) {
        foreach ($relative in @('SnapdragonBonsai/build/maintenance/aarch64-pc-windows-msvc/release/bonsai-tools.exe','SnapdragonBonsai/build/maintenance/release/bonsai-tools.exe')) {
            $candidate = Join-Path $env:LOCALAPPDATA $relative
            if (Test-Path -LiteralPath $candidate -PathType Leaf) { $maintenanceTool = $candidate; break }
        }
    }
    if (-not $maintenanceTool) {
        $command = Get-Command bonsai-tools.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($command) { $maintenanceTool = $command.Source }
    }
    if (-not $maintenanceTool -or -not [IO.Path]::IsPathFullyQualified($maintenanceTool) -or
        [IO.Path]::GetExtension($maintenanceTool) -ine '.exe' -or
        -not (Test-Path -LiteralPath $maintenanceTool -PathType Leaf)) {
        throw 'Push blocked: automatic preparation requires a prebuilt bonsai-tools executable (set BONSAI_TOOLS_PATH or put it in the maintenance cache or PATH).'
    }
    # Reserve 35 seconds for checks and teardown before the 270-second work deadline.
    $timeoutSeconds = [long][Math]::Min(180, [Math]::Floor((235000 - $BootstrapMilliseconds) / 1000))
    if ($timeoutSeconds -lt 1) { throw 'Push blocked: automatic preparation cannot fit in the original push allowance.' }
    $words = @(
        $env:BONSAI_PUSH_PWSH_PATH, '-NoLogo', '-NoProfile', '-NonInteractive', '-File',
        (Join-Path $SourceRoot 'tools/ci/check_push_sanity.ps1'), '-Root', $RepositoryRoot,
        '-TargetDirectory', $CacheTarget, '-Prepare', '-PreparationCommit', $Commit
    ) | ForEach-Object {
        if (-not $_ -or $_.Contains('"') -or $_.IndexOfAny([char[]]"`r`n`0") -ge 0) {
            throw 'Push blocked: unsupported automatic preparation argument.'
        }
        '"' + $_.Replace('%', '%%') + '"'
    }
    # CMD starts packaged PowerShell normally inside the native Job.
    $batch = Join-Path $ScratchDirectory 'prepare.cmd'
    "@echo off`r`nchcp 65001 >nul`r`nset `"ERRORLEVEL=`"`r`n$($words -join ' ') <nul`r`nexit /b %errorlevel%`r`n" | Set-Content -LiteralPath $batch -Encoding utf8NoBOM
    $request = Join-Path $ScratchDirectory 'prepare.json'
    # Independently installed maintenance tools expose this stable request.
    @{
        operation = 'invoke'
        filePath = Join-Path $env:SystemRoot 'System32/cmd.exe'
        arguments = @('/d', '/c', $batch)
        timeoutSeconds = $timeoutSeconds
        buildCommand = $false
    } | ConvertTo-Json -Compress | Set-Content -LiteralPath $request -Encoding utf8NoBOM
    Write-Host "[push-check] Rebuilding push-check helpers (timeout ${timeoutSeconds}s)..."
    $prevNativePref = $PSNativeCommandUseErrorActionPreference
    $PSNativeCommandUseErrorActionPreference = $false
    try {
        $rawResult = & $maintenanceTool release-tool --request $request
        $prepExit = $LASTEXITCODE
    } finally {
        $PSNativeCommandUseErrorActionPreference = $prevNativePref
    }
    if ($prepExit) { throw 'Push blocked: native automatic preparation failed.' }
    $result = $rawResult | ConvertFrom-Json
    if ($result.stdout) { [Console]::Out.Write($result.stdout) }
    if ($result.stderr) { [Console]::Error.Write($result.stderr) }
}
$updates = if (-not $Prepare -and [Console]::IsInputRedirected) { [Console]::In.ReadToEnd() } else { '' }
if (-not $updates.Trim() -and -not $Prepare) { return }
$started = [Diagnostics.Stopwatch]::StartNew()
$savedEnv = [ordered]@{
    PATH = [Environment]::GetEnvironmentVariable('PATH')
    BONSAI_PUSH_PWSH_PATH = $env:BONSAI_PUSH_PWSH_PATH
    BONSAI_PUSH_CARGO_TARGET_DIR = $env:BONSAI_PUSH_CARGO_TARGET_DIR
    BONSAI_PUSH_WRAPPER_POWER = $env:BONSAI_PUSH_WRAPPER_POWER
    CARGO_UNSTABLE_CHECKSUM_FRESHNESS = $env:CARGO_UNSTABLE_CHECKSUM_FRESHNESS
    CARGO_BUILD_FINGERPRINT = $env:CARGO_BUILD_FINGERPRINT
    CARGO_BUILD_BUILD_DIR = $env:CARGO_BUILD_BUILD_DIR
    CARGO_INCREMENTAL = $env:CARGO_INCREMENTAL
    CARGO_PROFILE_DEV_OPT_LEVEL = $env:CARGO_PROFILE_DEV_OPT_LEVEL
    CARGO_PROFILE_DEV_DEBUG = $env:CARGO_PROFILE_DEV_DEBUG
}
$scratch = $null
$scratchTool = $null
$powerBefore = $null
$outerPrimaryFailed = $true
$topLevel = @(Get-PSCallStack).Count -eq 1
$checkerAlreadyReportedFailure = $false
try {
try {
    # Git exports the linked worktree's context to hooks. The immutable tip
    # checks pass their repository explicitly and fixture repos discover theirs.
    foreach ($name in @(git -C $Root rev-parse --local-env-vars)) {
        $value = [Environment]::GetEnvironmentVariable($name, 'Process')
        if ($null -ne $value -and $name -cne 'GIT_NO_REPLACE_OBJECTS') {
            $savedEnv[$name] = $value
            [Environment]::SetEnvironmentVariable($name, [NullString]::Value, 'Process')
        }
    }
    $env:BONSAI_PUSH_PWSH_PATH = [Environment]::ProcessPath
    if ((Test-Path -LiteralPath (Join-Path $Root '.githooks/pre-push') -PathType Leaf) -and (Test-Path -LiteralPath (Join-Path $Root '.git'))) {
        $previousNativePref = $PSNativeCommandUseErrorActionPreference
        $PSNativeCommandUseErrorActionPreference = $false
        try {
            $hooksPath = [string](git -C $Root config --get core.hooksPath 2>$null)
            $hooksExit = $LASTEXITCODE
        } finally {
            $PSNativeCommandUseErrorActionPreference = $previousNativePref
        }
        if ($Prepare -and ($hooksExit -ne 0 -or -not $hooksPath.Trim())) {
            git -C $Root config core.hooksPath .githooks
            $hooksPath = '.githooks'
            $hooksExit = 0
        }
        if ($hooksExit -ne 0 -or $hooksPath.Trim() -cne '.githooks') {
            throw "Push blocked: git config core.hooksPath must be '.githooks' (got '$($hooksPath.Trim())'). Run 'git config core.hooksPath .githooks'."
        }
    }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $target = [IO.Path]::GetFullPath($TargetDirectory)
    $scratch = Join-Path ([IO.Path]::GetTempPath()) ('bonsai-push-bootstrap-' + [guid]::NewGuid().ToString('N'))
    [void][IO.Directory]::CreateDirectory($scratch)
    Add-PushCargoToPath
    $inputs = @('Cargo.toml', 'Cargo.lock', 'rust-toolchain.toml', '.cargo', 'tools/ci', 'src/artifacts', 'src/windows-process', 'src/windows-credentials')
    $revision = if ($PreparationCommit) { $PreparationCommit } else { 'HEAD' }
    $revisions = @($revision) + @($inputs | ForEach-Object { $revision + ':' + $_ })
    $resolved = @(git -C $Root rev-parse @revisions)
    if ($resolved.Count -ne ($inputs.Count + 1) -or @($resolved | Where-Object { $_ -cnotmatch '^(?:[0-9a-f]{40}|[0-9a-f]{64})$' }).Count) { throw 'Push blocked: committed checker input identities are incomplete.' }
    $head = $resolved[0].Trim()
    $objects = @($resolved[1..$inputs.Count])
    $sourceTreeId = Get-PushInputIdentity $objects
    $sourceId = ''
    $tool = Join-Path $target 'aarch64-pc-windows-msvc/debug/bonsai-ci.exe'
    $receiptPath = Join-Path $target 'push-checker.json'
    $recoveryTool = Join-Path $target 'aarch64-pc-windows-msvc/debug/bonsai-push-recovery.exe'
    $recoveryReceiptPath = Join-Path $target 'push-recovery.json'
    $recover = -not $Prepare -and -not (Test-PushHelperReceipt $receiptPath $tool $sourceId $sourceTreeId)
    if ($Prepare -or $recover) {
        $sourceId = Get-PushCheckerIdentity $Root $head $objects ([array]::IndexOf($inputs, 'tools/ci'))
        if ($recover) { $recover = -not (Test-PushHelperReceipt $receiptPath $tool $sourceId $sourceTreeId) }
    }
    $prepareForPush = $false
    if ($Prepare -or $recover) {
        if (-not ($Prepare -and $PreparationCommit)) {
            $powerBefore = Get-PushPowerSnapshot
        }
        [void][IO.Directory]::CreateDirectory($target)
        $recoveryInputs = @('Cargo.toml', 'Cargo.lock', 'rust-toolchain.toml', '.cargo', 'src/windows-process')
        $recoveryObjects = @($recoveryInputs | ForEach-Object { $objects[[array]::IndexOf($inputs, $_)] })
        $recoveryId = Get-PushInputIdentity $recoveryObjects
    }
    # A failed explicit rebuild cannot leave an earlier preparation admitted.
    # Keep its binary for diagnosis/reuse, but publish a receipt only on success.
    if ($Prepare) {
        [IO.File]::Delete($receiptPath)
        [IO.File]::Delete($recoveryReceiptPath)
    }
    if ($recover) {
        [IO.File]::Delete($receiptPath)
        $prepareForPush = -not (Test-PushHelperReceipt $recoveryReceiptPath $recoveryTool $recoveryId)
        if ($prepareForPush) {
            [IO.File]::Delete($recoveryReceiptPath)
        } else {
            Write-Host '[push-check] Rebuilding push-check binary...'
        }
    }
    # A valid checker needs only committed checking policy. Automatic preparation
    # also needs the committed preparation adapter. Its child extracts the full tree.
    $archive = Join-Path $scratch 'policy.zip'
    $policy = Join-Path $scratch 'source'
    $archiveArguments = @('-C', $Root, 'archive', '--format=zip', '-0', "--output=$archive", $head)
    if ((-not $Prepare -and -not $recover) -or $prepareForPush) {
        $archiveArguments += @('--',
            'tools/ci/check_push_snapshot.ps1',
            'tools/ci/check_owned_languages.ps1',
            'tools/ci/check_powershell_syntax.ps1',
            'tools/ci/check_workflow_startup.ps1',
            'tools/ci/check_workflow_syntax.ps1',
            'tools/ci/native_ci_cache.ps1',
            'tools/ci/resolve_cache_host.ps1',
            'tools/ci/test_native_ci_cache.ps1',
            'tools/ci/test_rust_toolchain.ps1',
            'tools/ci/test_tools_cache_inputs.ps1',
            'tools/ci/test_source_checks.ps1',
            'tools/ci/test_support.ps1')
        if ($prepareForPush) {
            $archiveArguments += 'tools/ci/check_push_sanity.ps1'
        }
    }
    git @archiveArguments
    [IO.Compression.ZipFile]::ExtractToDirectory($archive, $policy, $true)
    $checkerCopy = Join-Path $scratch 'bonsai-ci.exe'
    if (-not $Prepare -and -not $recover) {
        $scratchTool = Copy-PushVerifiedChecker $tool $checkerCopy $receiptPath $sourceId $sourceTreeId
        $powerBefore = Get-PushPowerSnapshot $scratchTool
    }
    if ($Prepare -or $recover) {
        if ($prepareForPush) {
            try {
                Invoke-PushHelperPreparation -RepositoryRoot $Root -SourceRoot $policy -Commit $head -CacheTarget $target -ScratchDirectory $scratch -BootstrapMilliseconds ([long]$started.ElapsedMilliseconds)
                if (-not (Test-PushHelperReceipt $recoveryReceiptPath $recoveryTool $recoveryId) -or
                    -not (Test-PushHelperReceipt $receiptPath $tool $sourceId $sourceTreeId)) {
                    throw 'Push blocked: automatic preparation did not produce verified helpers for the original committed source.'
                }
                Write-Host "[push-check] Helpers ready ($(Format-PushElapsed $started.Elapsed))."
            } catch {
                [void][IO.Directory]::CreateDirectory($target)
                [IO.File]::Delete($receiptPath)
                [IO.File]::Delete($recoveryReceiptPath)
                throw
            }
        } else {
            $toolchain = Get-PushReleaseToolchain $policy
            $stableSource = [IO.Path]::TrimEndingDirectorySeparator($target) + '-source'
            $cacheLock = Lock-PushSourceCache $target $started
            try {
                # The runtime verifier still reads the complete outgoing snapshot.
                # A build-time dependency on this file must fail in the build view.
                [IO.File]::Delete((Join-Path $policy 'tools/ci/native-boundary.runner.json'))
                Sync-PushSourceTree $policy $stableSource
                if (Test-Path -LiteralPath (Join-Path $stableSource 'tools/ci/native-boundary.runner.json')) {
                    throw 'Push blocked: the runtime native boundary manifest entered the helper compilation view.'
                }
                if ($Prepare) {
                    $env:CARGO_UNSTABLE_CHECKSUM_FRESHNESS = 'true'
                    $env:CARGO_BUILD_FINGERPRINT = 'content'
                    $env:CARGO_BUILD_BUILD_DIR = $target
                    $env:CARGO_INCREMENTAL = '1'
                    $env:CARGO_PROFILE_DEV_OPT_LEVEL = '0'
                    $env:CARGO_PROFILE_DEV_DEBUG = '0'
                    Push-Location -LiteralPath $stableSource
                    try {
                        # Extra target-only rustc arguments dirty these binary units,
                        # even if their cached output bytes were externally changed.
                        # Dependencies retain their normal fingerprints and cache.
                        $metadata = 'bonsai_push_prepare_' + [guid]::NewGuid().ToString('N')
                        Invoke-PushExternal { cargo "+$toolchain" rustc --quiet --locked --offline --manifest-path (Join-Path $stableSource 'Cargo.toml') --package bonsai-ci --bin bonsai-ci --target aarch64-pc-windows-msvc --target-dir $target -- -C "metadata=$metadata" }
                        if ($LASTEXITCODE) { throw 'Push blocked: bonsai-ci build failed during preparation.' }
                        Invoke-PushExternal { cargo "+$toolchain" rustc --quiet --locked --offline --manifest-path (Join-Path $stableSource 'Cargo.toml') --package bonsai-windows-process --bin bonsai-push-recovery --target aarch64-pc-windows-msvc --target-dir $target -- -C "metadata=$metadata" }
                        if ($LASTEXITCODE) { throw 'Push blocked: bonsai-push-recovery build failed during preparation.' }
                    }
                    finally { Pop-Location }
                    Write-PushReceiptAtomic $recoveryReceiptPath @{ SchemaVersion = 1; SourceIdentity = $recoveryId; Sha256 = (Get-PushFileSha256 $recoveryTool) }
                } else {
                    Invoke-PushExternal { & $recoveryTool --source $stableSource --target-directory $target --toolchain $toolchain --bootstrap-milliseconds $started.ElapsedMilliseconds }
                    if ($LASTEXITCODE) { throw 'Push blocked: bonsai-push-recovery failed.' }
                }
                Write-PushReceiptAtomic $receiptPath @{ SchemaVersion = 2; SourceIdentity = $sourceId; SourceTreeIdentity = $sourceTreeId; Sha256 = (Get-PushFileSha256 $tool) }
                if (-not (Test-PushHelperReceipt $receiptPath $tool $sourceId $sourceTreeId)) {
                    [IO.File]::Delete($receiptPath)
                    throw 'Push blocked: rebuilt checker did not pass receipt verification.'
                }
                if (-not $Prepare) {
                    Write-Host "[push-check] Push-check binary ready ($(Format-PushElapsed $started.Elapsed))."
                }
            } finally {
                if ($null -ne $cacheLock) { $cacheLock.Dispose() }
            }
        }
    }
    if (-not $scratchTool) {
        $scratchTool = Copy-PushVerifiedChecker $tool $checkerCopy $receiptPath $sourceId $sourceTreeId
    }
    if ($Prepare) {
        if (-not $PreparationCommit) {
            Write-Host "[push-check] Helpers ready ($(Format-PushElapsed $started.Elapsed)). Run 'git push' to validate commits."
        }
        $outerPrimaryFailed = $false
        return
    }
    $env:CARGO_UNSTABLE_CHECKSUM_FRESHNESS = 'true'
    $env:CARGO_BUILD_FINGERPRINT = 'content'
    $env:CARGO_BUILD_BUILD_DIR = $target
    $env:CARGO_INCREMENTAL = '1'
    $env:BONSAI_PUSH_CARGO_TARGET_DIR = $target
    $env:BONSAI_PUSH_WRAPPER_POWER = '1'
    $innerPrimaryFailed = $true
    try {
        Invoke-PushExternal { $updates | & $scratchTool push-sanity --root $Root --policy-root $policy --bootstrap-milliseconds $started.ElapsedMilliseconds }
        if ($LASTEXITCODE) {
            $checkerAlreadyReportedFailure = $true
            throw 'Push blocked: source sanity did not pass.'
        }
        $innerPrimaryFailed = $false
    } finally {
        if ((Test-Path -LiteralPath $receiptPath -PathType Leaf) -and -not (Test-PushHelperReceipt $receiptPath $tool $sourceId $sourceTreeId)) {
            try {
                Invoke-PushFileRetry { [IO.File]::Copy($scratchTool, $tool, $true) }
            } catch {
                if (-not $innerPrimaryFailed) { throw }
                [Console]::Error.WriteLine("[push-check] Tool restore warning: $($_.Exception.Message)")
            }
        }
    }
    $outerPrimaryFailed = $false
} finally {
    try {
        $powerAfter = $null
        if ($powerBefore) {
            try { $powerAfter = Get-PushPowerSnapshot $scratchTool }
            catch { [Console]::Error.WriteLine("[push-check] Power reporting warning: $($_.Exception.Message)") }
        }
        if ($scratch) {
            $temporary = [IO.Path]::TrimEndingDirectorySeparator([IO.Path]::GetFullPath([IO.Path]::GetTempPath())) + [IO.Path]::DirectorySeparatorChar
            $absolute = [IO.Path]::GetFullPath($scratch)
            if (-not $absolute.StartsWith($temporary, [StringComparison]::OrdinalIgnoreCase) -or -not [IO.Path]::GetFileName($absolute).StartsWith('bonsai-push-bootstrap-', [StringComparison]::Ordinal)) {
                if (-not $outerPrimaryFailed) { throw 'Push bootstrap cleanup escaped temporary storage.' }
                [Console]::Error.WriteLine('[push-check] Scratch cleanup escaped temporary storage.')
            } elseif (Test-Path -LiteralPath $absolute) {
                try {
                    Invoke-PushFileRetry { Remove-Item -LiteralPath $absolute -Recurse -Force }
                } catch {
                    if (-not $outerPrimaryFailed) { throw }
                    [Console]::Error.WriteLine("[push-check] Scratch cleanup warning: $($_.Exception.Message)")
                }
            }
        }
        if ($powerBefore) {
            if (-not $powerAfter) { $powerAfter = 'AC=unknown, unknown, Energy Saver=unknown' }
            Write-Host "[push-check] Power: $powerBefore -> $powerAfter ($(Format-PushElapsed $started.Elapsed))"
        }
    } finally {
        foreach ($pair in $savedEnv.GetEnumerator()) {
            if ($null -eq $pair.Value) { [Environment]::SetEnvironmentVariable($pair.Key, [NullString]::Value) }
            else { [Environment]::SetEnvironmentVariable($pair.Key, $pair.Value) }
        }
    }
}
} catch {
    if (-not $topLevel) { throw }
    if (-not $checkerAlreadyReportedFailure) {
        [Console]::Error.WriteLine("[push-check] $($_.Exception.Message)")
    }
    exit 1
}
