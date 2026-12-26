[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$TargetDir,
    [string]$OutputDir = (Join-Path $PSScriptRoot '..\..\build\overlay')
)

$ErrorActionPreference = 'Stop'
$manifest = Join-Path $PSScriptRoot '..\..\src\puripuly_heart\voice_input\Cargo.toml'
$worker = 'PuriPulyHeartVoiceInput'
& cargo build --locked --release --manifest-path $manifest --bin $worker --target x86_64-pc-windows-msvc --target-dir $TargetDir
if ($LASTEXITCODE -ne 0) { throw "Voice input worker Cargo build failed: $LASTEXITCODE" }
New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
Copy-Item -LiteralPath (Join-Path $TargetDir "x86_64-pc-windows-msvc\release\$worker.exe") -Destination $OutputDir -Force
