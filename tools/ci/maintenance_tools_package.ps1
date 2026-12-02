#Requires -Version 7.6

# Receipt and digest checks run before any downloaded or cached image executes.
$MaintenanceToolImages = [ordered]@{
    Sha256 = 'bonsai-tools.exe'
    NumericSha256 = 'bonsai-reference-numerics.exe'
    ProbeSha256 = 'bonsai-completion-test-probe.exe'
}

function Write-MaintenanceToolsPackage([string]$SourceDirectory, [string]$PackageDirectory, [hashtable]$Identity) {
    [void][IO.Directory]::CreateDirectory($PackageDirectory)
    $receipt = $Identity.Clone()
    foreach ($field in $MaintenanceToolImages.Keys) {
        $name = $MaintenanceToolImages[$field]
        $destination = Join-Path $PackageDirectory $name
        Copy-Item -LiteralPath (Join-Path $SourceDirectory $name) -Destination $destination
        $receipt[$field] = (Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash.ToLowerInvariant()
    }
    $receiptPath = Join-Path $PackageDirectory 'receipt.json'
    $partial = $receiptPath + '.' + [guid]::NewGuid().ToString('N') + '.partial'
    $json = ($receipt | ConvertTo-Json) + "`n"
    try {
        [IO.File]::WriteAllText($partial, $json, [Text.UTF8Encoding]::new($false))
        [IO.File]::Move($partial, $receiptPath, $true)
    } finally {
        if ([IO.File]::Exists($partial)) {
            try { [IO.File]::Delete($partial) } catch { }
        }
    }
}

function Confirm-MaintenanceToolsReceipt([string]$PackageDirectory, [hashtable]$Identity, [string]$Mismatch) {
    $receipt = Get-Content -LiteralPath (Join-Path $PackageDirectory 'receipt.json') -Raw | ConvertFrom-Json
    foreach ($field in $Identity.Keys) {
        if ($receipt.$field -cne $Identity[$field]) { throw $Mismatch }
    }
    foreach ($field in $MaintenanceToolImages.Keys) {
        $image = Join-Path $PackageDirectory $MaintenanceToolImages[$field]
        if ($receipt.$field -cne (Get-FileHash -LiteralPath $image -Algorithm SHA256).Hash.ToLowerInvariant()) { throw $Mismatch }
    }
}

function Use-MaintenanceToolsPackage([string]$PackageDirectory, [hashtable]$Identity, [string]$Mismatch) {
    Confirm-MaintenanceToolsReceipt $PackageDirectory $Identity $Mismatch
    $tool = Join-Path $PackageDirectory $MaintenanceToolImages.Sha256
    $probe = Join-Path $PackageDirectory $MaintenanceToolImages.ProbeSha256
    $numeric = Join-Path $PackageDirectory $MaintenanceToolImages.NumericSha256
    foreach ($image in @($tool, $probe, $numeric)) {
        & $tool artifact --json (@{ operation = 'arm64'; path = $image } | ConvertTo-Json -Compress) | Out-Null
    }
    "BONSAI_TOOLS_PATH=$tool" >> $env:GITHUB_ENV
    "BONSAI_COMPLETION_PROBE_PATH=$probe" >> $env:GITHUB_ENV
    "BONSAI_REFERENCE_NUMERIC_TOOL=$numeric" >> $env:GITHUB_ENV
}
