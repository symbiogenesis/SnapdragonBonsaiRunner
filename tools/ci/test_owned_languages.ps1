#Requires -Version 7.6
param([string]$Case)
. (Join-Path $PSScriptRoot 'test_support.ps1')
. (Join-Path $PSScriptRoot 'check_owned_languages.ps1')
function Invoke-LanguageFixture([scriptblock]$Work) { $scratch=New-CiScratch 'bonsai-language-policy-'; try { & $Work $scratch } finally { Remove-CiScratch $scratch } }
$cases=[ordered]@{
 owned_source_and_bytecode_rejected={ Invoke-LanguageFixture { param($r) foreach ($name in @('tools/a.py','tools/b.PY','scripts/c.pyc','tools/d.pyo','tools/e.pyw')) { Write-CiFixture $r $name 'fixture' }; Assert-CiEqual (Test-OwnedLanguages $r).Count 5 } }
 runtime_setup_and_commands_rejected={ Invoke-LanguageFixture { param($r) Write-CiFixture $r '.github/workflows/control.yml' "steps:`n  - uses: actions/setup-python@fixture`n    shell: python`n    run: python3 -B tools/control.py`n    run: PYTHON3.14 -B tools/control.py`n"; Assert-CiEqual (Test-OwnedLanguages $r).Count 4 } }
 line_diagnostics_preserve_all_line_endings={ Invoke-LanguageFixture { param($r)
    foreach ($ending in @("`n","`r`n","`r")) {
        $source=@('# inert prefix', 'run: PYTHON3.14 -B control.py', '# inert middle', 'shell: python', 'uses: actions/setup-python@fixture') -join $ending
        Write-CiFixture $r 'tools/control.sh' $source
        Assert-CiEqual (Test-OwnedLanguages $r) @(
            'tools/control.sh:2: Python execution/setup is prohibited'
            'tools/control.sh:4: Python execution/setup is prohibited'
            'tools/control.sh:5: Python execution/setup is prohibited'
        )
    }
 } }
 cross_line_candidates_do_not_become_commands={ Invoke-LanguageFixture { param($r)
    Write-CiFixture $r 'tools/control.sh' "run:`n  # inert continuation`nconst VALUE = Command::new(`n  historical = 'python.exe'`n"
    Assert-CiEqual (Test-OwnedLanguages $r) @()
 } }
 powershell_literal_interpreters_rejected={ Invoke-LanguageFixture { param($r)
    $commands=@('python3.14 -B control.py', '& "C:\Tools\Python.EXE" control.py', "& '/opt/bin/python3' control.py", 'py control.py',
        'Start-Process -FilePath "C:\Tools\Python.EXE" -Wait', 'Start-Process PYTHON3 -Wait', 'saps -FilePath:pythonw.exe',
        'Microsoft.PowerShell.Management\Start-Process -FilePath "/opt/bin/python3" -Wait', '$result = & python3 control.py; Write-Output $result')
    Write-CiFixture $r 'tools/control.PS1' ($commands -join "`n")
    Assert-CiEqual (Test-OwnedLanguages $r).Count $commands.Count
 } }
 nested_powershell_commands_preserve_exact_diagnostics={ Invoke-LanguageFixture { param($r)
    Write-CiFixture $r 'tools/nested.ps1' @'
$historical = 'python control.py is inert metadata'
function Invoke-Nested {
    $description = 'Start-Process python.exe is inert metadata'
    & { python3.14 -B control.py }
    $deferred = { Start-Process -FilePath "python.exe" -Wait }
}
'@
    Assert-CiEqual (Test-OwnedLanguages $r) @(
        'tools/nested.ps1:4: Python execution is prohibited'
        'tools/nested.ps1:5: Python execution is prohibited'
    )
 } }
 powershell_provenance_strings_preserved={ Invoke-LanguageFixture { param($r)
    $source=@('# python control.py', '$historical = ''python control.py''', 'Write-Output "Start-Process python.exe"',
        'Start-Process bonsai-tools.exe -ArgumentList "python is historical metadata"', '& "C:\Tools\copy.exe" control.py',
        'Start-Process "/opt/bin/copy.exe" -ArgumentList "python"', '& pwsh -NoProfile -File control.ps1')
    Write-CiFixture $r 'tools/control.ps1' ($source -join "`n")
    Assert-CiEqual (Test-OwnedLanguages $r) @()
 } }
 historical_metadata_and_vendor_sources_preserved={ Invoke-LanguageFixture { param($r) Write-CiFixture $r 'docs/history.md' 'Historical python tools/a.py identity'; Write-CiFixture $r 'tools/schema.rs' 'const HISTORICAL_PATH: &str = "original/export.py";'; Write-CiFixture $r 'third_party/vendor/a.py' 'external source'; Write-CiFixture $r '.worktrees/worker/a.py' 'isolated parallel source'; Assert-CiEqual (Test-OwnedLanguages $r) @() } }
 rust_multiline_runtime_resolution_rejected={ Invoke-LanguageFixture { param($r) Write-CiFixture $r 'tools/runtime.rs' "let executable = startup_process::resolve(`n OsStr::new(`"python.exe`"));`n"; Assert-Ci ((Test-OwnedLanguages $r).Count -gt 0) } }
 rust_string_literals_preserved={ Invoke-LanguageFixture { param($r)
    $source=@(
        'match lower.as_str() {'
        '    "py" | "python" | "py3" => Self::Python,'
        '    _ => Self::Plain,'
        '}'
        'const NAMES: &[&str] = &['
        '    "python",'
        '    "python3.exe",'
        '];'
    ) -join "`n"
    Write-CiFixture $r 'src/syntax.rs' $source
    Assert-CiEqual (Test-OwnedLanguages $r) @()
 } }
 rust_single_line_process_calls_rejected={ Invoke-LanguageFixture { param($r)
    $bad=@(
        'fn spawn() {'
        '    let _ = Command::new("python3");'
        '    let _ = startup_process::resolve("py.exe");'
        '    let _ = tool::resolve("python");'
        '}'
    ) -join "`n"
    $crossLine=@(
        'let x = Command::new('
        '    historical = "python.exe"'
    ) -join "`n"
    Write-CiFixture $r 'tools/spawn.rs' $bad
    Write-CiFixture $r 'tools/inert.rs' $crossLine
    Assert-CiEqual (Test-OwnedLanguages $r) @(
        'tools/spawn.rs:2: Python execution/setup is prohibited'
        'tools/spawn.rs:3: Python execution/setup is prohibited'
        'tools/spawn.rs:4: Python execution/setup is prohibited'
        'tools/spawn.rs: Python runtime process resolution is prohibited'
    )
 } }
 allowed_rust_and_powershell_commands_pass={ Invoke-LanguageFixture { param($r) Write-CiFixture $r 'tools/control.ps1' "#Requires -Version 7.6`n& pwsh -NoProfile -File tools/check.ps1`n"; Write-CiFixture $r '.github/workflows/check.yml' "shell: pwsh`nrun: cargo check --locked`n"; Write-CiFixture $r 'src/main.rs' 'fn main() {}'; Assert-CiEqual (Test-OwnedLanguages $r) @() } }
}
Invoke-CiCases $cases $Case
