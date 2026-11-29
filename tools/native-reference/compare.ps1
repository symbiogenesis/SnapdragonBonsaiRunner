#Requires -Version 7.6
[CmdletBinding()]
param([string]$Native='', [string]$Rust='', [string]$Backend='',
    [Alias('row-workers')][int]$RowWorkers=1,[Alias('adapter-condition')][string]$AdapterCondition='standard',
    [string]$Output='', [string]$ToolPath='')
. (Join-Path $PSScriptRoot 'public_pack_formats.ps1')
function Get-NativeReferenceComponents([string]$Path,[int]$Position,
    [int[]]$Attention=@(3..63|Where-Object{$_%4 -eq 3}),[int[]]$Recurrent=@(0..63|Where-Object{$_%4 -ne 3}),
    [int]$Layers=64,[int]$Width=1024,[int]$Convolution=30720,[int]$Matrix=786432) {
    return ,(Invoke-ReferencePolicy @{operation='native-components';path=$Path;position=$Position;attention=$Attention;recurrent=$Recurrent;layers=$Layers;width=$Width;convolution=$Convolution;matrix=$Matrix})
}
function Assert-NativeAdapterCondition($Capture,[string]$Condition) { [void](Invoke-ReferencePolicy @{operation='adapter-condition';capture=$Capture;condition=$Condition}) }
function Assert-NativeRustControls([string]$Rust,$Capture,[string]$Backend,[int]$RowWorkers) { return ,@((Invoke-ReferencePolicy @{operation='native-controls';rust=$Rust;capture=$Capture;backend=$Backend;rowWorkers=$RowWorkers})) }
if ($MyInvocation.InvocationName -ne '.') {
    $request = @{operation='native-compare';native=$Native;rust=$Rust;backend=$Backend;rowWorkers=$RowWorkers;adapterCondition=$AdapterCondition}
    if ($Output) { $request.output = $Output }
    $report = Invoke-ReferencePolicy $request
    if($report.status -ceq 'failed'){exit 1};$report | ConvertTo-Json -Depth 64
}
