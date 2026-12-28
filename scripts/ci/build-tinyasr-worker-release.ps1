[CmdletBinding()]
param(
    [string]$TargetDir = (Join-Path $PSScriptRoot '..\..\target'),
    [string]$OutputDir = (Join-Path $PSScriptRoot '..\..\build\tinyasr_worker')
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Set-StrictMode -Version Latest
$repoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
$TargetDir = [IO.Path]::GetFullPath($TargetDir)
$OutputDir = [IO.Path]::GetFullPath($OutputDir)
$worker = 'PuriPulyHeartTinyASRWorker'
Push-Location $repoRoot
try {
    & cargo build --manifest-path src/puripuly_heart/tinyasr_worker/Cargo.toml --locked --release --bin $worker --target x86_64-pc-windows-msvc --target-dir $TargetDir
    if ($LASTEXITCODE -ne 0) { throw "TinyASR worker Cargo build failed: $LASTEXITCODE" }
} finally {
    Pop-Location
}

New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
Copy-Item -LiteralPath (Join-Path $TargetDir "x86_64-pc-windows-msvc/release/$worker.exe") -Destination $OutputDir -Force
Write-Host "TinyASR worker staged to $OutputDir"
