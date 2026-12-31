#Requires -Version 7.6

<#
.SYNOPSIS
Shared utilities for pure-Rust weight-editing scripts, split hygiene, power checks, and budgets.
.DESCRIPTION
Provides prebuilt bonsai-tools.exe discovery, BOM-free UTF-8 JSON invocation,
Windows AC/battery power snapshots, canonical split-disjointness verification,
and owner-device execution budget tracking without invoking cargo or Python.
#>

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Resolve-RepoRoot {
    [CmdletBinding()]
    [OutputType([string])]
    param(
        [string]$RepoRoot
    )

    if (-not [string]::IsNullOrWhiteSpace($RepoRoot)) {
        return [System.IO.Path]::GetFullPath($RepoRoot)
    }
    return [System.IO.Path]::GetFullPath((Split-Path -LiteralPath (Split-Path -LiteralPath $PSScriptRoot)))
}

function Resolve-BonsaiToolsExe {
    <#
    .SYNOPSIS
    Resolves an already-built bonsai-tools.exe binary without invoking Cargo.
    .DESCRIPTION
    Checks -BonsaiToolsPath, $env:BONSAI_TOOLS_EXE, target/release/bonsai-tools.exe,
    and target/debug/bonsai-tools.exe in order. Fails clearly if no binary is available.
    #>
    [CmdletBinding()]
    [OutputType([string])]
    param(
        [string]$BonsaiToolsPath,
        [string]$RepoRoot
    )

    if (-not [string]::IsNullOrWhiteSpace($BonsaiToolsPath)) {
        $resolvedExplicit = [System.IO.Path]::GetFullPath($BonsaiToolsPath)
        if (-not (Test-Path -LiteralPath $resolvedExplicit -PathType Leaf)) {
            throw "Explicit -BonsaiToolsPath was not found: '$resolvedExplicit'."
        }
        return $resolvedExplicit
    }

    if (-not [string]::IsNullOrWhiteSpace($env:BONSAI_TOOLS_EXE)) {
        $resolvedEnv = [System.IO.Path]::GetFullPath($env:BONSAI_TOOLS_EXE)
        if (-not (Test-Path -LiteralPath $resolvedEnv -PathType Leaf)) {
            throw "BONSAI_TOOLS_EXE points to a missing file: '$resolvedEnv'."
        }
        return $resolvedEnv
    }

    $root = Resolve-RepoRoot -RepoRoot $RepoRoot
    $candidates = @(
        (Join-Path -Path $root -ChildPath 'target/release/bonsai-tools.exe')
        (Join-Path -Path $root -ChildPath 'target/debug/bonsai-tools.exe')
    )
    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            return [System.IO.Path]::GetFullPath($candidate)
        }
    }

    throw ("Prebuilt bonsai-tools.exe was not found (checked -BonsaiToolsPath, BONSAI_TOOLS_EXE, " +
        "'$($candidates[0])', '$($candidates[1])'). Build bonsai-tools offline before starting a trial; " +
        "never compile during a trial.")
}

function Test-MutableCargoTargetPath {
    <#
    .SYNOPSIS
    Returns true when a path resides inside a mutable Cargo target/ directory tree.
    #>
    [CmdletBinding()]
    [OutputType([bool])]
    param(
        [Parameter(Mandatory)]
        [string]$Path
    )

    $full = [System.IO.Path]::GetFullPath($Path)
    $dir = if (Test-Path -LiteralPath $full -PathType Container) {
        $full
    } else {
        [System.IO.Path]::GetDirectoryName($full)
    }
    while (-not [string]::IsNullOrWhiteSpace($dir)) {
        $leaf = [System.IO.Path]::GetFileName($dir)
        if ([string]::Equals($leaf, 'target', [System.StringComparison]::OrdinalIgnoreCase)) {
            return $true
        }
        $parent = [System.IO.Path]::GetDirectoryName($dir)
        if ([string]::IsNullOrWhiteSpace($parent) -or $parent -ceq $dir) {
            break
        }
        $dir = $parent
    }
    return $false
}

function Resolve-ExecutableRevisionLabel {
    [CmdletBinding()]
    [OutputType([string])]
    param(
        [string]$Revision,
        [string]$ExecutablePath
    )

    $raw = if (-not [string]::IsNullOrWhiteSpace($Revision)) {
        $Revision.Trim()
    } else {
        $gitRev = $null
        $gitCmd = Get-Command -Name 'git' -ErrorAction SilentlyContinue
        if ($null -ne $gitCmd) {
            $prevNativePref = $PSNativeCommandUseErrorActionPreference
            $PSNativeCommandUseErrorActionPreference = $false
            try {
                $probeDirs = [System.Collections.Generic.List[string]]::new()
                if (-not [string]::IsNullOrWhiteSpace($ExecutablePath)) {
                    $exeDir = [System.IO.Path]::GetDirectoryName([System.IO.Path]::GetFullPath($ExecutablePath))
                    if (-not [string]::IsNullOrWhiteSpace($exeDir) -and (Test-Path -LiteralPath $exeDir -PathType Container)) {
                        $probeDirs.Add($exeDir)
                    }
                }
                $cwdPath = $ExecutionContext.SessionState.Path.CurrentFileSystemLocation.ProviderPath
                if (-not [string]::IsNullOrWhiteSpace($cwdPath) -and -not ($probeDirs -contains $cwdPath)) {
                    $probeDirs.Add($cwdPath)
                }
                foreach ($dir in $probeDirs) {
                    try {
                        $out = & $gitCmd.Source -C $dir rev-parse --short=12 HEAD 2>$null
                        if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace([string]$out)) {
                            $gitRev = ([string]$out).Trim()
                            break
                        }
                    } catch {
                        # Fall through to next probe directory or 'unversioned'.
                    }
                }
            } finally {
                $PSNativeCommandUseErrorActionPreference = $prevNativePref
            }
        }
        if (-not [string]::IsNullOrWhiteSpace($gitRev)) { $gitRev } else { 'unversioned' }
    }

    $sanitized = [regex]::Replace($raw, '[^A-Za-z0-9._-]', '_')
    if ([string]::IsNullOrWhiteSpace($sanitized)) {
        return 'unversioned'
    }
    return $sanitized
}

function Remove-PinnedExecutable {
    <#
    .SYNOPSIS
    Clears read-only attributes and removes a temporary pin directory created by Protect-RevisionExecutable.
    #>
    [CmdletBinding(DefaultParameterSetName = 'ByRecord')]
    param(
        [Parameter(ParameterSetName = 'ByRecord', Position = 0, ValueFromPipeline)]
        $PinRecord,

        [Parameter(ParameterSetName = 'ByDirectory', Mandatory)]
        [string]$PinDirectory,

        [Parameter(ParameterSetName = 'ByDirectory')]
        [bool]$CreatedPin = $true
    )

    process {
        $dir = $null
        $shouldRemove = $false
        if ($PSCmdlet.ParameterSetName -eq 'ByDirectory') {
            $dir = $PinDirectory
            $shouldRemove = $CreatedPin
        } else {
            if ($null -eq $PinRecord) { return }
            if ($PinRecord -is [System.Collections.IDictionary]) {
                $dir = if ($PinRecord.Contains('PinDirectory')) { [string]$PinRecord['PinDirectory'] } else { $null }
                $shouldRemove = if ($PinRecord.Contains('CreatedPin')) { [bool]$PinRecord['CreatedPin'] } else { $false }
            } else {
                $dir = if ($PinRecord.PSObject.Properties['PinDirectory']) { [string]$PinRecord.PinDirectory } else { $null }
                $shouldRemove = if ($PinRecord.PSObject.Properties['CreatedPin']) { [bool]$PinRecord.CreatedPin } else { $false }
            }
        }

        if (-not $shouldRemove -or [string]::IsNullOrWhiteSpace($dir)) {
            return
        }
        $dirFull = [System.IO.Path]::GetFullPath($dir)
        if (-not (Test-Path -LiteralPath $dirFull -PathType Container)) {
            return
        }

        foreach ($item in @(Get-ChildItem -LiteralPath $dirFull -Recurse -Force -ErrorAction SilentlyContinue)) {
            try {
                $attrs = [System.IO.File]::GetAttributes($item.FullName)
                if (($attrs -band [System.IO.FileAttributes]::ReadOnly) -ne 0) {
                    [System.IO.File]::SetAttributes($item.FullName, ($attrs -band (-bnot [System.IO.FileAttributes]::ReadOnly)))
                }
            } catch {
                # Best-effort attribute clearing before deletion.
            }
        }
        try {
            $dirAttrs = [System.IO.File]::GetAttributes($dirFull)
            if (($dirAttrs -band [System.IO.FileAttributes]::ReadOnly) -ne 0) {
                [System.IO.File]::SetAttributes($dirFull, ($dirAttrs -band (-bnot [System.IO.FileAttributes]::ReadOnly)))
            }
        } catch {
            # Best-effort directory attribute clearing.
        }
        Remove-Item -LiteralPath $dirFull -Recurse -Force -ErrorAction Stop
    }
}

function Protect-RevisionExecutable {
    <#
    .SYNOPSIS
    Pins an executable into a revision- and digest-specific immutable external directory.
    .DESCRIPTION
    Computes SHA-256 and byte length while holding a read-shared lock on the source file,
    validates -ExpectedSha256 if provided (fail closed on mismatch), copies the binary into
    Bonsai-PinnedTools-<revision>-<sha12>-<guid>\<filename> outside any mutable Cargo target/
    directory, re-verifies SHA-256 and byte length, and marks the pinned binary read-only.
    #>
    [CmdletBinding()]
    [OutputType([pscustomobject])]
    param(
        [Parameter(Mandatory)]
        [ValidateNotNullOrEmpty()]
        [string]$ExecutablePath,

        [string]$ExpectedSha256,

        [string]$Revision,

        [string]$PinRoot
    )

    $sourceFull = [System.IO.Path]::GetFullPath($ExecutablePath)
    if (-not (Test-Path -LiteralPath $sourceFull -PathType Leaf)) {
        throw "Executable to pin was not found: '$sourceFull'."
    }

    $expectedLower = $null
    if (-not [string]::IsNullOrWhiteSpace($ExpectedSha256)) {
        $expectedLower = $ExpectedSha256.Trim().ToLowerInvariant()
        if ($expectedLower -cnotmatch '^[0-9a-f]{64}$') {
            throw "ExpectedSha256 must be 64 hexadecimal characters, got '$ExpectedSha256'."
        }
    }

    $effectivePinRoot = if (-not [string]::IsNullOrWhiteSpace($PinRoot)) {
        [System.IO.Path]::GetFullPath($PinRoot)
    } else {
        [System.IO.Path]::GetFullPath([System.IO.Path]::GetTempPath())
    }
    if (Test-MutableCargoTargetPath -Path $effectivePinRoot) {
        throw "PinRoot must be outside any mutable Cargo target/ directory: '$effectivePinRoot'."
    }

    $pinDir = $null
    $sourceStream = [System.IO.File]::Open($sourceFull, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::Read)
    try {
        $sourceBytes = [long]$sourceStream.Length
        $sha256Obj = [System.Security.Cryptography.SHA256]::Create()
        try {
            $hashBytes = $sha256Obj.ComputeHash($sourceStream)
        } finally {
            $sha256Obj.Dispose()
        }
        $actualSha256 = [System.Convert]::ToHexString($hashBytes).ToLowerInvariant()

        if ($null -ne $expectedLower -and $actualSha256 -cne $expectedLower) {
            throw "Executable SHA-256 mismatch for '$sourceFull': expected '$expectedLower', got '$actualSha256'."
        }

        $revLabel = Resolve-ExecutableRevisionLabel -Revision $Revision -ExecutablePath $sourceFull
        $sha12 = $actualSha256.Substring(0, 12)
        $guid = [Guid]::NewGuid().ToString('N')
        $pinDir = Join-Path -Path $effectivePinRoot -ChildPath "Bonsai-PinnedTools-$revLabel-$sha12-$guid"
        $fileName = [System.IO.Path]::GetFileName($sourceFull)
        $pinnedPath = Join-Path -Path $pinDir -ChildPath $fileName

        [void][System.IO.Directory]::CreateDirectory($pinDir)
        $sourceStream.Position = 0
        $destStream = [System.IO.File]::Open($pinnedPath, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
        try {
            $sourceStream.CopyTo($destStream)
            $destStream.Flush($true)
        } finally {
            $destStream.Dispose()
        }
    } catch {
        $sourceStream.Dispose()
        if ($null -ne $pinDir) {
            Remove-PinnedExecutable -PinDirectory $pinDir -CreatedPin $true
        }
        throw
    }
    $sourceStream.Dispose()

    try {
        $verifyStream = [System.IO.File]::Open($pinnedPath, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::Read)
        try {
            $copiedBytes = [long]$verifyStream.Length
            $shaVerify = [System.Security.Cryptography.SHA256]::Create()
            try {
                $copiedHashBytes = $shaVerify.ComputeHash($verifyStream)
            } finally {
                $shaVerify.Dispose()
            }
            $copiedSha256 = [System.Convert]::ToHexString($copiedHashBytes).ToLowerInvariant()
        } finally {
            $verifyStream.Dispose()
        }

        if ($copiedBytes -ne $sourceBytes -or $copiedSha256 -cne $actualSha256) {
            throw "Pinned executable verification failed for '$pinnedPath' (bytes $copiedBytes vs $sourceBytes, sha256 $copiedSha256 vs $actualSha256)."
        }

        $pinnedInfo = [System.IO.FileInfo]::new($pinnedPath)
        $pinnedInfo.IsReadOnly = $true

        return [pscustomobject]@{
            PinnedPath   = $pinnedPath
            SourcePath   = $sourceFull
            Sha256       = $actualSha256
            Bytes        = $sourceBytes
            Revision     = $revLabel
            PinDirectory = $pinDir
            CreatedPin   = $true
        }
    } catch {
        Remove-PinnedExecutable -PinDirectory $pinDir -CreatedPin $true
        throw
    }
}

function Resolve-PinnedBonsaiToolsExe {
    <#
    .SYNOPSIS
    Resolves bonsai-tools.exe and pins mutable Cargo target/ executables to an external revision directory.
    #>
    [CmdletBinding()]
    [OutputType([pscustomobject])]
    param(
        [string]$BonsaiToolsPath,
        [string]$RepoRoot,
        [string]$ExpectedSha256,
        [string]$Revision,
        [string]$PinRoot,
        [switch]$AlwaysPin
    )

    $resolvedExe = Resolve-BonsaiToolsExe -BonsaiToolsPath $BonsaiToolsPath -RepoRoot $RepoRoot
    if ($AlwaysPin -or (Test-MutableCargoTargetPath -Path $resolvedExe)) {
        return (Protect-RevisionExecutable -ExecutablePath $resolvedExe -ExpectedSha256 $ExpectedSha256 -Revision $Revision -PinRoot $PinRoot)
    }

    $expectedLower = $null
    if (-not [string]::IsNullOrWhiteSpace($ExpectedSha256)) {
        $expectedLower = $ExpectedSha256.Trim().ToLowerInvariant()
        if ($expectedLower -cnotmatch '^[0-9a-f]{64}$') {
            throw "ExpectedSha256 must be 64 hexadecimal characters, got '$ExpectedSha256'."
        }
    }

    $stream = [System.IO.File]::Open($resolvedExe, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::Read)
    try {
        $bytesLen = [long]$stream.Length
        $sha256Obj = [System.Security.Cryptography.SHA256]::Create()
        try {
            $hashBytes = $sha256Obj.ComputeHash($stream)
        } finally {
            $sha256Obj.Dispose()
        }
        $actualSha256 = [System.Convert]::ToHexString($hashBytes).ToLowerInvariant()
    } finally {
        $stream.Dispose()
    }

    if ($null -ne $expectedLower -and $actualSha256 -cne $expectedLower) {
        throw "Executable SHA-256 mismatch for '$resolvedExe': expected '$expectedLower', got '$actualSha256'."
    }

    return [pscustomobject]@{
        PinnedPath   = $resolvedExe
        SourcePath   = $resolvedExe
        Sha256       = $actualSha256
        Bytes        = $bytesLen
        Revision     = (Resolve-ExecutableRevisionLabel -Revision $Revision -ExecutablePath $resolvedExe)
        PinDirectory = $null
        CreatedPin   = $false
    }
}

function Get-WeightEditingTemplateSha256 {
    param([string]$Seed)
    return Get-CanonicalSha256HexFromBytes -Bytes ([System.Text.Encoding]::UTF8.GetBytes($Seed))
}

function Read-WeightEditingJson {
    param([string]$Path, [string]$Label, [switch]$Required)
    if (-not $Required -and [string]::IsNullOrWhiteSpace($Path)) { return $null }
    $full = [System.IO.Path]::GetFullPath($Path)
    if (-not (Test-Path -LiteralPath $full -PathType Leaf)) {
        throw "$Label file not found: '$full'."
    }
    return (Get-Content -LiteralPath $full -Raw -Encoding UTF8 | ConvertFrom-Json -Depth 64)
}

function Get-WeightEditingToolPin {
    # The caller owns the pin through cleanup. Previewing a request must never acquire one.
    param(
        [hashtable]$PinState,
        [string]$BonsaiToolsPath,
        [string]$ExpectedToolsSha256,
        [switch]$PrintRequestOnly
    )
    if ($PrintRequestOnly) {
        return [pscustomobject]@{ PinnedPath = $BonsaiToolsPath; Sha256 = $ExpectedToolsSha256 }
    }
    if ($null -eq $PinState.tools) {
        $PinState.tools = Resolve-PinnedBonsaiToolsExe -BonsaiToolsPath $BonsaiToolsPath -ExpectedSha256 $ExpectedToolsSha256
    }
    return $PinState.tools
}

function Resolve-WeightEditingFile {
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

function ConvertTo-WeightEditingPowerSnapshot {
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

function Invoke-BonsaiToolsJson {
    <#
    .SYNOPSIS
    Invokes a bonsai-tools JSON command over BOM-free UTF-8 stdin and parses its JSON output.
    #>
    [CmdletBinding()]
    [OutputType([pscustomobject])]
    param(
        [Parameter(Mandatory)]
        [ValidateNotNullOrEmpty()]
        [string]$Command,

        [Parameter(Mandatory)]
        $Request,

        [string]$BonsaiToolsPath,

        [string]$RepoRoot,

        [string]$ExpectedToolsSha256,

        [string]$PinRoot,

        [string]$Revision,

        [switch]$DryRun,

        [switch]$PrintRequestOnly,

        [ValidateRange(0, 900)]
        [int]$TimeoutSeconds = 0
    )

    $jsonText = if ($Request -is [string]) {
        $parsedCheck = $Request | ConvertFrom-Json -Depth 64
        $parsedCheck | ConvertTo-Json -Depth 32 -Compress
    } else {
        $Request | ConvertTo-Json -Depth 32 -Compress
    }

    if ($DryRun -or $PrintRequestOnly) {
        return [pscustomobject]@{
            status      = 'dry-run'
            command     = $Command
            requestJson = $jsonText
            request     = ($jsonText | ConvertFrom-Json -Depth 64)
        }
    }

    $pinRecord = Resolve-PinnedBonsaiToolsExe -BonsaiToolsPath $BonsaiToolsPath -RepoRoot $RepoRoot `
        -ExpectedSha256 $ExpectedToolsSha256 -Revision $Revision -PinRoot $PinRoot
    try {
        $exePath = $pinRecord.PinnedPath
        $utf8NoBom = [System.Text.UTF8Encoding]::new($false)

        $psi = [System.Diagnostics.ProcessStartInfo]::new()
        $psi.FileName = $exePath
        $psi.Arguments = "$Command --request -"
        $psi.UseShellExecute = $false
        $psi.CreateNoWindow = $true
        $psi.RedirectStandardInput = $true
        $psi.RedirectStandardOutput = $true
        $psi.RedirectStandardError = $true
        $psi.StandardInputEncoding = $utf8NoBom
        $psi.StandardOutputEncoding = $utf8NoBom
        $psi.StandardErrorEncoding = $utf8NoBom

        $process = [System.Diagnostics.Process]::new()
        $process.StartInfo = $psi
        try {
            if (-not $process.Start()) {
                throw "Failed to launch '$exePath $Command --request -'."
            }

            $stdoutTask = $process.StandardOutput.ReadToEndAsync()
            $stderrTask = $process.StandardError.ReadToEndAsync()

            $process.StandardInput.Write($jsonText)
            $process.StandardInput.Flush()
            $process.StandardInput.Close()

            if ($TimeoutSeconds -gt 0) {
                $finished = $process.WaitForExit($TimeoutSeconds * 1000)
                if (-not $finished) {
                    try {
                        $process.Kill($true)
                        [void]$process.WaitForExit(5000)
                    } catch {
                        # Best-effort cleanup after timeout expiration.
                    }
                    throw "bonsai-tools $Command exceeded timeout of ${TimeoutSeconds}s."
                }
            } else {
                $process.WaitForExit()
            }

            $stdoutText = $stdoutTask.GetAwaiter().GetResult()
            $stderrText = $stderrTask.GetAwaiter().GetResult()

            if ($process.ExitCode -ne 0) {
                $detail = if (-not [string]::IsNullOrWhiteSpace($stderrText)) {
                    $stderrText.Trim()
                } elseif (-not [string]::IsNullOrWhiteSpace($stdoutText)) {
                    $stdoutText.Trim()
                } else {
                    "exit code $($process.ExitCode)"
                }
                throw "bonsai-tools $Command failed (exit $($process.ExitCode)): $detail"
            }

            if ([string]::IsNullOrWhiteSpace($stdoutText)) {
                throw "bonsai-tools $Command exited 0 but emitted empty stdout."
            }

            return ($stdoutText | ConvertFrom-Json -Depth 64)
        } finally {
            $process.Dispose()
        }
    } finally {
        Remove-PinnedExecutable -PinRecord $pinRecord
    }
}

function Initialize-PowerNativeType {
    if ('BonsaiWeightEditing.NativePower' -as [type]) {
        return $true
    }
    if (-not $IsWindows) {
        return $false
    }
    $source = @'
using System;
using System.Runtime.InteropServices;

namespace BonsaiWeightEditing {
    [StructLayout(LayoutKind.Sequential)]
    public struct SYSTEM_POWER_STATUS {
        public byte ACLineStatus;
        public byte BatteryFlag;
        public byte BatteryLifePercent;
        public byte SystemStatusFlag;
        public uint BatteryLifeTime;
        public uint BatteryFullLifeTime;
    }

    public static class NativePower {
        [DllImport("kernel32.dll", SetLastError = true)]
        [return: MarshalAs(UnmanagedType.Bool)]
        public static extern bool GetSystemPowerStatus(out SYSTEM_POWER_STATUS status);
    }
}
'@
    try {
        Add-Type -TypeDefinition $source -Language CSharp -ErrorAction Stop
        return ($null -ne ('BonsaiWeightEditing.NativePower' -as [type]))
    } catch {
        return $false
    }
}

function Get-HostPowerSnapshot {
    <#
    .SYNOPSIS
    Captures host AC/battery power state safely without inferring unknown status.
    .DESCRIPTION
    Queries GetSystemPowerStatus on Windows (with CIM fallback) and returns
    acConnected ($true/$false/'unknown'), batterySaver ($true/$false/'unknown'),
    chargePercent (0..100 or $null), and timestampUtc.
    #>
    [CmdletBinding()]
    [OutputType([pscustomobject])]
    param()

    $timestampUtc = [DateTimeOffset]::UtcNow.ToString('o')
    if (Initialize-PowerNativeType) {
        $status = [BonsaiWeightEditing.SYSTEM_POWER_STATUS]::new()
        if ([BonsaiWeightEditing.NativePower]::GetSystemPowerStatus([ref]$status)) {
            $acConnected = switch ([int]$status.ACLineStatus) {
                0 { $false }
                1 { $true }
                default { 'unknown' }
            }
            $batterySaver = if ($acConnected -isnot [bool]) {
                'unknown'
            } else {
                (($status.SystemStatusFlag -band 1) -ne 0)
            }
            $hasBattery = (($status.BatteryFlag -band 128) -eq 0) -and ($status.BatteryFlag -ne 255)
            $chargePercent = if ($hasBattery -and $status.BatteryLifePercent -le 100) {
                [int]$status.BatteryLifePercent
            } else {
                $null
            }
            return [pscustomobject]@{
                acConnected   = $acConnected
                batterySaver  = $batterySaver
                chargePercent = $chargePercent
                timestampUtc  = $timestampUtc
                source        = 'GetSystemPowerStatus'
            }
        }
    }

    if (Get-Command -Name 'Get-CimInstance' -ErrorAction SilentlyContinue) {
        try {
            $batteries = @(Get-CimInstance -ClassName Win32_Battery -ErrorAction Stop)
            if ($batteries.Count -gt 0) {
                $first = $batteries[0]
                $bs = [int]$first.BatteryStatus
                $acConnected = if ($bs -in @(2, 6, 7, 8, 9)) {
                    $true
                } elseif ($bs -in @(1, 3, 4, 5, 11)) {
                    $false
                } else {
                    'unknown'
                }
                $charge = if ($null -ne $first.EstimatedChargeRemaining -and
                    [int]$first.EstimatedChargeRemaining -ge 0 -and
                    [int]$first.EstimatedChargeRemaining -le 100) {
                    [int]$first.EstimatedChargeRemaining
                } else {
                    $null
                }
                return [pscustomobject]@{
                    acConnected   = $acConnected
                    batterySaver  = 'unknown'
                    chargePercent = $charge
                    timestampUtc  = $timestampUtc
                    source        = 'Win32_Battery'
                }
            }
        } catch {
            # Fall through to explicit unknown snapshot.
        }
    }

    return [pscustomobject]@{
        acConnected   = 'unknown'
        batterySaver  = 'unknown'
        chargePercent = $null
        timestampUtc  = $timestampUtc
        source        = 'unavailable'
    }
}

function Test-PowerEligibility {
    <#
    .SYNOPSIS
    Verifies all arm power snapshots have known, matching AC power status.
    #>
    [CmdletBinding()]
    [OutputType([pscustomobject])]
    param(
        [Parameter(Mandatory)]
        [AllowEmptyCollection()]
        [object[]]$Snapshots,

        [switch]$ThrowOnIneligible
    )

    $result = $null
    if ($Snapshots.Count -eq 0) {
        $result = [pscustomobject]@{
            eligible               = $false
            acConnected            = 'unknown'
            batterySaverConsistent = $false
            snapshotCount          = 0
            unknownPresent         = $true
            mismatched             = $false
            reason                 = 'No power snapshots supplied; cannot certify power eligibility.'
        }
    } else {
        $unknownPresent = $false
        $mismatched = $false
        $firstAc = $null
        $bsValues = [System.Collections.Generic.HashSet[bool]]::new()
        $bsUnknown = $false

        foreach ($snap in $Snapshots) {
            if ($null -eq $snap) {
                $unknownPresent = $true
                continue
            }
            $ac = $snap.acConnected
            if ($ac -isnot [bool]) {
                $unknownPresent = $true
                continue
            }
            if ($null -eq $firstAc) {
                $firstAc = [bool]$ac
            } elseif ([bool]$ac -ne $firstAc) {
                $mismatched = $true
            }
            if ($snap.PSObject.Properties['batterySaver'] -and $snap.batterySaver -is [bool]) {
                [void]$bsValues.Add([bool]$snap.batterySaver)
            } else {
                $bsUnknown = $true
            }
        }

        $bsConsistent = (-not $bsUnknown) -and ($bsValues.Count -le 1)
        $bsFlipped = ($bsValues.Count -gt 1)
        $eligible = (-not $unknownPresent) -and (-not $mismatched) -and (-not $bsFlipped)

        $reason = if ($unknownPresent) {
            'At least one power snapshot has unknown AC power status.'
        } elseif ($mismatched) {
            'AC power status changed across snapshots; performance comparison is ineligible.'
        } elseif ($bsFlipped) {
            'Battery saver state changed across snapshots; performance comparison is ineligible.'
        } else {
            "Matched power state across $($Snapshots.Count) snapshots (acConnected=$firstAc)."
        }

        $result = [pscustomobject]@{
            eligible               = $eligible
            acConnected            = if ($unknownPresent -or $mismatched -or $null -eq $firstAc) { 'unknown' } else { $firstAc }
            batterySaverConsistent = $bsConsistent
            snapshotCount          = $Snapshots.Count
            unknownPresent         = $unknownPresent
            mismatched             = $mismatched
            reason                 = $reason
        }
    }

    if ($ThrowOnIneligible -and -not $result.eligible) {
        throw $result.reason
    }
    return $result
}

function Get-CanonicalSha256HexFromBytes {
    [CmdletBinding()]
    [OutputType([string])]
    param(
        [Parameter(Mandatory)]
        [AllowEmptyCollection()]
        [byte[]]$Bytes
    )

    $digestBytes = [System.Security.Cryptography.SHA256]::HashData($Bytes)
    return [System.Convert]::ToHexString($digestBytes).ToLowerInvariant()
}

function Test-CanonicalSha256Hex {
    param(
        [string]$Digest,
        [string]$SplitName
    )

    if ([string]::IsNullOrWhiteSpace($Digest) -or $Digest -cnotmatch '^[0-9a-f]{64}$') {
        throw "Split '$SplitName' contains noncanonical SHA-256 digest '$Digest' (expected 64 lowercase hex chars)."
    }
}

function Test-SplitDisjointness {
    <#
    .SYNOPSIS
    Validates canonical lowercase SHA-256 digests across fit, development, and heldout splits and fails closed on overlap.
    #>
    [CmdletBinding()]
    [OutputType([pscustomobject])]
    param(
        [string[]]$FitSha256s = @(),
        [string[]]$DevelopmentSha256s = @(),
        [string[]]$HeldoutSha256s = @(),
        [object]$Manifest
    )

    if ($null -ne $Manifest) {
        if ($Manifest.PSObject.Properties['fit']) { $FitSha256s = @($Manifest.fit) }
        if ($Manifest.PSObject.Properties['development']) { $DevelopmentSha256s = @($Manifest.development) }
        if ($Manifest.PSObject.Properties['heldout']) { $HeldoutSha256s = @($Manifest.heldout) }
    }

    $sets = [ordered]@{
        fit         = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::Ordinal)
        development = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::Ordinal)
        heldout     = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::Ordinal)
    }

    $inputs = [ordered]@{
        fit         = @($FitSha256s)
        development = @($DevelopmentSha256s)
        heldout     = @($HeldoutSha256s)
    }

    foreach ($splitName in $inputs.Keys) {
        foreach ($digest in $inputs[$splitName]) {
            Test-CanonicalSha256Hex -Digest $digest -SplitName $splitName
            [void]$sets[$splitName].Add($digest)
        }
    }

    $pairs = @(
        @('fit', 'development'),
        @('fit', 'heldout'),
        @('development', 'heldout')
    )
    foreach ($pair in $pairs) {
        $leftName = $pair[0]
        $rightName = $pair[1]
        $overlaps = [System.Collections.Generic.List[string]]::new()
        foreach ($digest in $sets[$leftName]) {
            if ($sets[$rightName].Contains($digest)) {
                $overlaps.Add($digest)
            }
        }
        if ($overlaps.Count -gt 0) {
            $overlaps.Sort([System.StringComparer]::Ordinal)
            throw "Split disjointness violation between '$leftName' and '$rightName': overlapping digest(s) $($overlaps -join ', ')."
        }
    }

    return [pscustomobject]@{
        disjoint         = $true
        fitCount         = $sets['fit'].Count
        developmentCount = $sets['development'].Count
        heldoutCount     = $sets['heldout'].Count
    }
}

function ConvertTo-CanonicalSortedDigests {
    param(
        [string[]]$Items,
        [switch]$FromFiles
    )

    $unique = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::Ordinal)
    foreach ($item in @($Items)) {
        if ($null -eq $item) { continue }
        $bytes = if ($FromFiles) {
            $full = [System.IO.Path]::GetFullPath($item)
            if (-not (Test-Path -LiteralPath $full -PathType Leaf)) {
                throw "Split input file not found: '$full'."
            }
            [System.IO.File]::ReadAllBytes($full)
        } else {
            [System.Text.Encoding]::UTF8.GetBytes($item)
        }
        [void]$unique.Add((Get-CanonicalSha256HexFromBytes -Bytes $bytes))
    }
    $sorted = @($unique)
    [System.Array]::Sort($sorted, [System.StringComparer]::Ordinal)
    return ,$sorted
}

function Get-InventorySha256 {
    param([string[]]$SortedDigests)

    if ($SortedDigests.Count -eq 0) {
        return $null
    }
    $joined = ($SortedDigests -join "`n")
    return (Get-CanonicalSha256HexFromBytes -Bytes ([System.Text.Encoding]::UTF8.GetBytes($joined)))
}

function New-SplitManifest {
    <#
    .SYNOPSIS
    Computes canonical lowercase SHA-256 digests for fit, development, and heldout splits and enforces disjointness.
    #>
    [CmdletBinding()]
    [OutputType([pscustomobject])]
    param(
        [string[]]$Fit = @(),
        [string[]]$Development = @(),
        [string[]]$Heldout = @(),
        [switch]$FromFiles,
        [switch]$RequireAllNonEmpty
    )

    $fitDigests = ConvertTo-CanonicalSortedDigests -Items $Fit -FromFiles:$FromFiles
    $devDigests = ConvertTo-CanonicalSortedDigests -Items $Development -FromFiles:$FromFiles
    $heldoutDigests = ConvertTo-CanonicalSortedDigests -Items $Heldout -FromFiles:$FromFiles

    if ($RequireAllNonEmpty) {
        if ($fitDigests.Count -eq 0 -or $devDigests.Count -eq 0 -or $heldoutDigests.Count -eq 0) {
            throw 'All three splits (fit, development, heldout) must be non-empty when -RequireAllNonEmpty is specified.'
        }
    }

    $check = Test-SplitDisjointness -FitSha256s $fitDigests -DevelopmentSha256s $devDigests -HeldoutSha256s $heldoutDigests

    return [pscustomobject]@{
        schemaVersion = 1
        disjoint      = $check.disjoint
        fit           = $fitDigests
        development   = $devDigests
        heldout       = $heldoutDigests
        counts        = [pscustomobject]@{
            fit         = $fitDigests.Count
            development = $devDigests.Count
            heldout     = $heldoutDigests.Count
        }
        inventories   = [pscustomobject]@{
            fitSha256         = (Get-InventorySha256 -SortedDigests $fitDigests)
            developmentSha256 = (Get-InventorySha256 -SortedDigests $devDigests)
            heldoutSha256     = (Get-InventorySha256 -SortedDigests $heldoutDigests)
        }
    }
}

function New-BudgetTracker {
    <#
    .SYNOPSIS
    Creates a wall-clock execution budget tracker bounded by the 900-second AGENTS.md ceiling.
    #>
    [CmdletBinding()]
    [OutputType([pscustomobject])]
    param(
        [ValidateRange(1, 900)]
        [int]$BudgetSeconds = 300,

        [ValidateRange(1, 900)]
        [int]$CeilingSeconds = 900,

        [ValidateRange(0, 899)]
        [int]$ReserveCleanupSeconds = 0
    )

    if ($BudgetSeconds -gt $CeilingSeconds) {
        throw "BudgetSeconds ($BudgetSeconds) cannot exceed CeilingSeconds ($CeilingSeconds)."
    }
    if ($ReserveCleanupSeconds -ge $BudgetSeconds) {
        throw "ReserveCleanupSeconds ($ReserveCleanupSeconds) must be less than BudgetSeconds ($BudgetSeconds)."
    }

    return [pscustomobject]@{
        budgetSeconds         = $BudgetSeconds
        ceilingSeconds        = $CeilingSeconds
        reserveCleanupSeconds = $ReserveCleanupSeconds
        startedUtc            = [DateTimeOffset]::UtcNow
        stopwatch             = [System.Diagnostics.Stopwatch]::StartNew()
    }
}

function Assert-WithinBudget {
    <#
    .SYNOPSIS
    Checks elapsed monotonic and UTC time against the predeclared budget and fails closed on overrun.
    #>
    [CmdletBinding()]
    [OutputType([pscustomobject])]
    param(
        [Parameter(Mandatory)]
        $Tracker,

        [ValidateRange(0, 900)]
        [double]$RequiredRemainingSeconds = 0,

        [string]$Stage = 'operation'
    )

    if ($null -eq $Tracker -or $null -eq $Tracker.stopwatch -or $null -eq $Tracker.startedUtc) {
        throw 'Invalid budget tracker passed to Assert-WithinBudget.'
    }

    $monoElapsed = $Tracker.stopwatch.Elapsed.TotalSeconds
    $utcElapsed = ([DateTimeOffset]::UtcNow - $Tracker.startedUtc).TotalSeconds
    $elapsed = [Math]::Max($monoElapsed, $utcElapsed)
    $remaining = $Tracker.budgetSeconds - $elapsed

    if ($elapsed -gt $Tracker.ceilingSeconds) {
        throw ("Hard ceiling exceeded during '$Stage': elapsed $([Math]::Round($elapsed, 2))s " +
            "> ceiling $($Tracker.ceilingSeconds)s.")
    }
    if ($elapsed -gt $Tracker.budgetSeconds) {
        throw ("Execution budget exceeded during '$Stage': elapsed $([Math]::Round($elapsed, 2))s " +
            "> budget $($Tracker.budgetSeconds)s.")
    }
    if ($remaining -lt $RequiredRemainingSeconds) {
        throw ("Insufficient remaining budget for '$Stage': remaining $([Math]::Round($remaining, 2))s " +
            "< required $([Math]::Round($RequiredRemainingSeconds, 2))s.")
    }

    return [pscustomobject]@{
        withinBudget     = $true
        stage            = $Stage
        elapsedSeconds   = [Math]::Round($elapsed, 3)
        remainingSeconds = [Math]::Round($remaining, 3)
        budgetSeconds    = $Tracker.budgetSeconds
    }
}

function Merge-ArmObservations {
    <#
    .SYNOPSIS
    Aggregates repeated (e.g. counterbalanced) arm executions into one ArmObservation per unique arm.
    #>
    [CmdletBinding()]
    [OutputType([object[]])]
    param(
        [Parameter(Mandatory)]
        [AllowEmptyCollection()]
        [object[]]$Observations,

        [string[]]$ArmOrder = @()
    )

    $grouped = [ordered]@{}
    foreach ($armName in $ArmOrder) {
        if (-not [string]::IsNullOrWhiteSpace($armName) -and -not $grouped.Contains($armName)) {
            $grouped[$armName] = [System.Collections.Generic.List[object]]::new()
        }
    }

    foreach ($obs in @($Observations)) {
        if ($null -eq $obs) { continue }
        $name = [string]$obs.arm
        if ([string]::IsNullOrWhiteSpace($name)) {
            throw 'Arm observation is missing a non-empty arm name.'
        }
        if (-not $grouped.Contains($name)) {
            $grouped[$name] = [System.Collections.Generic.List[object]]::new()
        }
        $grouped[$name].Add($obs)
    }

    $merged = [System.Collections.Generic.List[object]]::new()
    foreach ($armName in $grouped.Keys) {
        $runs = $grouped[$armName]
        if ($runs.Count -eq 0) { continue }

        $first = $runs[0]
        $last = $runs[$runs.Count - 1]
        $mergedPowerBefore = $first.powerBefore
        $mergedPowerAfter = $last.powerAfter
        $firstAcStatus = [string]$first.powerBefore.acStatus
        $firstBatterySaver = if ($first.powerBefore.PSObject.Properties['batterySaver']) { $first.powerBefore.batterySaver } else { $null }
        $powerTransitionDetected = $false
        foreach ($run in $runs) {
            foreach ($snap in @($run.powerBefore, $run.powerAfter)) {
                if ($null -eq $snap) { continue }
                $snapAcStatus = if ($snap.PSObject.Properties['acStatus'] -and -not [string]::IsNullOrWhiteSpace([string]$snap.acStatus)) {
                    [string]$snap.acStatus
                } else {
                    'unknown'
                }
                $snapBatterySaver = if ($snap.PSObject.Properties['batterySaver']) { $snap.batterySaver } else { $null }
                if ($snapAcStatus -ceq 'unknown') {
                    $unknownSnap = [ordered]@{
                        acStatus = 'unknown'
                    }
                    if ($null -ne $snapBatterySaver) {
                        $unknownSnap['batterySaver'] = $snapBatterySaver
                    }
                    if ($snap.PSObject.Properties['chargePercent'] -and $null -ne $snap.chargePercent) {
                        $unknownSnap['chargePercent'] = $snap.chargePercent
                    }
                    $mergedPowerBefore = [pscustomobject]$unknownSnap
                    $mergedPowerAfter = $last.powerAfter
                    $powerTransitionDetected = $true
                    break
                }
                if ($snapAcStatus -cne $firstAcStatus -or $snapBatterySaver -ne $firstBatterySaver) {
                    $mergedPowerBefore = $first.powerBefore
                    $mergedPowerAfter = $snap
                    $powerTransitionDetected = $true
                    break
                }
            }
            if ($powerTransitionDetected) { break }
        }
        $entry = [ordered]@{
            arm         = $armName
            powerBefore = $mergedPowerBefore
            powerAfter  = $mergedPowerAfter
        }

        $graphId = $null
        $coldList = [System.Collections.Generic.List[double]]::new()
        $warmList = [System.Collections.Generic.List[double]]::new()
        $privList = [System.Collections.Generic.List[long]]::new()
        $wsList = [System.Collections.Generic.List[long]]::new()
        $factorBytes = $null
        $ggufBytes = $null
        $parityValues = [System.Collections.Generic.List[bool]]::new()
        $numericalCheck = $null

        foreach ($run in $runs) {
            if ($null -eq $graphId -and $run.PSObject.Properties['graphIdentity'] -and -not [string]::IsNullOrWhiteSpace([string]$run.graphIdentity)) {
                $graphId = [string]$run.graphIdentity
            }
            if ($run.PSObject.Properties['coldStartupMs'] -and $null -ne $run.coldStartupMs) {
                $coldList.Add([double]$run.coldStartupMs)
            }
            if ($run.PSObject.Properties['warmRequestMs'] -and $null -ne $run.warmRequestMs) {
                $warmList.Add([double]$run.warmRequestMs)
            }
            if ($run.PSObject.Properties['peakPrivateBytes'] -and $null -ne $run.peakPrivateBytes) {
                $privList.Add([long]$run.peakPrivateBytes)
            }
            if ($run.PSObject.Properties['workingSetBytes'] -and $null -ne $run.workingSetBytes) {
                $wsList.Add([long]$run.workingSetBytes)
            }
            if ($null -eq $factorBytes -and $run.PSObject.Properties['factorPayloadBytes'] -and $null -ne $run.factorPayloadBytes) {
                $factorBytes = [long]$run.factorPayloadBytes
            }
            if ($null -eq $ggufBytes -and $run.PSObject.Properties['ggufBytes'] -and $null -ne $run.ggufBytes) {
                $ggufBytes = [long]$run.ggufBytes
            }
            if ($run.PSObject.Properties['rollbackStateParity'] -and $null -ne $run.rollbackStateParity) {
                $parityValues.Add([bool]$run.rollbackStateParity)
            }
            if ($run.PSObject.Properties['numericalCheck'] -and $null -ne $run.numericalCheck) {
                $numericalCheck = $run.numericalCheck
            }
        }

        if ($null -ne $graphId) { $entry['graphIdentity'] = $graphId }
        if ($coldList.Count -gt 0) { $entry['coldStartupMs'] = [Math]::Round($coldList[0], 3) }
        if ($warmList.Count -gt 0) {
            $sumWarm = 0.0
            foreach ($w in $warmList) { $sumWarm += $w }
            $entry['warmRequestMs'] = [Math]::Round(($sumWarm / $warmList.Count), 3)
        }
        if ($privList.Count -gt 0) {
            $maxPriv = $privList[0]
            foreach ($p in $privList) { if ($p -gt $maxPriv) { $maxPriv = $p } }
            $entry['peakPrivateBytes'] = $maxPriv
        }
        if ($wsList.Count -gt 0) {
            $maxWs = $wsList[0]
            foreach ($ws in $wsList) { if ($ws -gt $maxWs) { $maxWs = $ws } }
            $entry['workingSetBytes'] = $maxWs
        }
        if ($null -ne $factorBytes) { $entry['factorPayloadBytes'] = $factorBytes }
        if ($null -ne $ggufBytes) { $entry['ggufBytes'] = $ggufBytes }
        if ($parityValues.Count -gt 0) {
            $allParity = $true
            foreach ($pv in $parityValues) { if (-not $pv) { $allParity = $false; break } }
            $entry['rollbackStateParity'] = $allParity
        }
        if ($null -ne $numericalCheck) { $entry['numericalCheck'] = $numericalCheck }

        $merged.Add([pscustomobject]$entry)
    }

    return $merged.ToArray()
}

Export-ModuleMember -Function @(
    'Get-WeightEditingTemplateSha256',
    'Read-WeightEditingJson',
    'Resolve-WeightEditingFile',
    'ConvertTo-WeightEditingPowerSnapshot',
    'Get-WeightEditingToolPin',
    'Resolve-BonsaiToolsExe',
    'Resolve-PinnedBonsaiToolsExe',
    'Protect-RevisionExecutable',
    'Remove-PinnedExecutable',
    'Test-MutableCargoTargetPath',
    'Invoke-BonsaiToolsJson',
    'Get-HostPowerSnapshot',
    'Test-PowerEligibility',
    'New-SplitManifest',
    'Test-SplitDisjointness',
    'New-BudgetTracker',
    'Assert-WithinBudget',
    'Merge-ArmObservations'
)
