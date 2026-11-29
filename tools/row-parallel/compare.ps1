#Requires -Version 7.6
[CmdletBinding()]
param([string]$Serial,[string]$Parallel,[string]$Output,[string]$ToolPath=$env:BONSAI_REFERENCE_NUMERIC_TOOL)
. (Join-Path $PSScriptRoot '../native-reference/public_pack_formats.ps1')
function Assert-Row($Condition,[string]$Message) { Assert-Reference $Condition $Message }
function Get-RowControls([string]$Directory,[int]$Workers,[hashtable]$Geometry) { Invoke-ReferencePolicy @{operation='row-controls';directory=$Directory;workers=$Workers;geometry=$Geometry} }
function Invoke-RowComparison([string]$SerialDirectory, [string]$ParallelDirectory, [hashtable]$Geometry, [string]$ReportPath) {
    $request = @{operation='row-compare';serial=$SerialDirectory;parallel=$ParallelDirectory}
    if ($null -ne $Geometry) { $request.geometry = $Geometry }
    if ($ReportPath) { $request.output = $ReportPath }
    Invoke-ReferencePolicy $request
}
if ($MyInvocation.InvocationName -ne '.') {
    $report = Invoke-RowComparison $Serial $Parallel -ReportPath $Output
    $report.Remove('comparisons')
    $report | ConvertTo-Json -Compress
}
