[CmdletBinding()]
param(
    [string]$ToolPython = "",
    [string]$BuildRoot = "",
    [string]$PinnedInputRoot = ""
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
if ($PSVersionTable.PSVersion.Major -lt 7 -or [Runtime.InteropServices.RuntimeInformation]::OSArchitecture -ne "X64" -or -not $IsWindows) {
    throw "The Flet development client requires PowerShell 7 on Windows x64."
}

$repoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
if (-not $ToolPython) {
    $ToolPython = Join-Path $repoRoot ".venv\Scripts\python.exe"
}
$ToolPython = [IO.Path]::GetFullPath($ToolPython)
if (-not (Test-Path -LiteralPath $ToolPython -PathType Leaf)) {
    throw "Run uv sync --locked --extra build before building the Flet development client."
}
if (-not $BuildRoot) {
    $checkoutKey = [Convert]::ToHexString(
        [Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes($repoRoot))
    ).Substring(0, 12)
    $BuildRoot = Join-Path ([IO.Path]::GetTempPath()) "pph-flet-$checkoutKey"
}
$BuildRoot = [IO.Path]::GetFullPath($BuildRoot)
if (-not $PinnedInputRoot) {
    $PinnedInputRoot = Join-Path $BuildRoot "inputs"
}
$PinnedInputRoot = [IO.Path]::GetFullPath($PinnedInputRoot)
$versions = (Get-Content -LiteralPath (Join-Path $repoRoot "native\windows_host\upstream-inputs.json") -Raw | ConvertFrom-Json).versions

& (Join-Path $PSScriptRoot "prepare-native-release-inputs.ps1") -PinnedInputRoot $PinnedInputRoot
& (Join-Path $PSHOME "pwsh.exe") -NoProfile -File (Join-Path $PSScriptRoot "build-native-experimental.ps1") `
    -ToolPython $ToolPython -PinnedInputRoot $PinnedInputRoot `
    -PythonEmbedArchive (Join-Path $PinnedInputRoot "python-$($versions.python)-embed-amd64.zip") `
    -BuildRoot $BuildRoot -OutputDir "build\flet-dev\windows" -DevelopmentClient
if ($LASTEXITCODE -ne 0) {
    throw "Flet development client build failed with exit code $LASTEXITCODE."
}
