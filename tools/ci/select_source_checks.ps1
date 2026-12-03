#Requires -Version 7.6
<# Select eligible source checks conservatively without a compiler or additional runtime. #>
[CmdletBinding()]
param()
Set-StrictMode -Version Latest
$ErrorActionPreference='Stop'
$eventName=$env:EVENT_NAME; $main=$env:EVENT_REF -ceq 'refs/heads/main'
$eligible=[ordered]@{portable=($eventName -cin @('push','pull_request','workflow_dispatch')); markdown=($eventName -cin @('push','pull_request','workflow_dispatch')); audit=($main -and $eventName -cin @('push','schedule','workflow_dispatch'))}
$selected=[ordered]@{}; foreach ($key in $eligible.Keys) { $selected[$key]=$eligible[$key] }
$reason='Manual checks or weekly fresh-advisory audit.'
if ($env:AUDIT_CANDIDATE) {
    if (-not $main -or $eventName -cne 'workflow_dispatch' -or $env:AUDIT_CANDIDATE -cnotmatch '^[0-9a-f]{40}$' -or $env:AUDIT_CANDIDATE -cmatch '^0+$') {
        throw 'Expected a candidate commit dispatched by the trusted main workflow.'
    }
    $selected.portable=$false
    $selected.markdown=$env:CANDIDATE_MARKDOWN -ceq 'true'
    $selected.audit=$true
    $reason='Selected for the explicit candidate commit.'
} elseif ($eventName -cin @('push','pull_request')) {
    try {
        $base=$env:BASE_SHA; $head=$env:HEAD_SHA
        foreach ($sha in @($base,$head)) { if ($sha -cnotmatch '^[0-9a-fA-F]{40}$' -or $sha -cmatch '^0+$') { throw 'Missing, zero or malformed source range.' } }
        $separator=if ($eventName -ceq 'pull_request') { '...' } else { '..' }
        $start=[Diagnostics.ProcessStartInfo]::new('git'); $start.WorkingDirectory=(Get-Location).ProviderPath; $start.UseShellExecute=$false; $start.RedirectStandardOutput=$true; $start.RedirectStandardError=$true
        foreach ($arg in @('diff','--name-status','--no-renames','-z',($base+$separator+$head),'--')) { $start.ArgumentList.Add($arg) }
        $process=[Diagnostics.Process]::Start($start)
        try {
            $raw=[IO.MemoryStream]::new(); $copy=$process.StandardOutput.BaseStream.CopyToAsync($raw); $errorOutput=$process.StandardError.ReadToEndAsync()
            if (-not $process.WaitForExit(20000)) { $process.Kill($true); throw 'Source range query exceeded 20 seconds.' }
            [void]$copy.GetAwaiter().GetResult(); [void]$errorOutput.GetAwaiter().GetResult(); if ($process.ExitCode) { throw 'Source range query failed.' }
            $changes=@([Text.UTF8Encoding]::new($false,$true).GetString($raw.ToArray()) -split "`0" | Where-Object { $_ })
            if ($changes.Count % 2) { throw 'Malformed changed-path range.' }
            $deleted=$false
            $paths=for ($index=0; $index -lt $changes.Count; $index+=2) {
                $deleted=$deleted -or $changes[$index] -ceq 'D'
                $changes[$index+1]
            }
        } finally { $process.Dispose() }
        $workflow='.github/workflows/source-checks.yml'
        $selected.portable=$eligible.portable -and @($paths | Where-Object { -not ($_.EndsWith('.md',[StringComparison]::Ordinal) -or $_.StartsWith('docs/',[StringComparison]::Ordinal) -or $_ -ceq '.rumdl.toml') }).Count -gt 0
        $selected.markdown=$eligible.markdown -and ($deleted -or @($paths | Where-Object { [IO.Path]::GetExtension($_) -iin @('.md','.markdown') -or [IO.Path]::GetFileName($_) -cin @('.rumdl.toml','.gitignore','.markdownlintignore') -or $_ -ceq $workflow }).Count -gt 0)
        $selected.audit=$eligible.audit -and @($paths | Where-Object { $_ -cin @('Cargo.lock','Cargo.toml','rust-toolchain.toml','config/prism-inference.lock.json',$workflow) -or $_.EndsWith('/Cargo.lock',[StringComparison]::Ordinal) -or $_.EndsWith('/Cargo.toml',[StringComparison]::Ordinal) -or $_.StartsWith('.github/actions/rust-toolchain/',[StringComparison]::Ordinal) }).Count -gt 0
        $reason='Selected from the complete changed-path range.'
    } catch { foreach ($key in $eligible.Keys) { $selected[$key]=$eligible[$key] }; $reason='Unavailable source range: conservatively select every eligible check.' }
}
foreach ($name in $selected.Keys) { $value=$selected[$name].ToString().ToLowerInvariant(); [IO.File]::AppendAllText($env:GITHUB_OUTPUT,"$name=$value`n") }
[IO.File]::AppendAllText($env:GITHUB_STEP_SUMMARY,$reason+"`n")
foreach ($name in $selected.Keys) { [IO.File]::AppendAllText($env:GITHUB_STEP_SUMMARY,"- ${name}: $($selected[$name].ToString().ToLowerInvariant())`n") }
