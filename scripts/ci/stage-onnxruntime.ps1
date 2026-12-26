[CmdletBinding()]
param(
    [string]$OutputDir = "build\onnxruntime",
    [string]$PinnedInputRoot = "build\native-inputs"
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
Set-StrictMode -Version Latest

$repoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$OutputDir = [IO.Path]::GetFullPath($OutputDir, $repoRoot)
$spec = Get-Content -LiteralPath (Join-Path $repoRoot "native\windows_host\upstream-inputs.json") -Raw | ConvertFrom-Json
$release = "onnxruntime-win-x64-$($spec.versions.onnxruntime)"
$pin = $spec.inputs."$release.zip"

function Assert-Pinned {
    param([string]$Path, [long]$Bytes, [string]$Sha256)

    if ((Get-Item -LiteralPath $Path).Length -ne $Bytes -or
        (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -ne $Sha256) {
        throw "Not the pinned ONNX Runtime file: $Path"
    }
}

$archive = Join-Path ([IO.Path]::GetFullPath($PinnedInputRoot, $repoRoot)) "$release.zip"
$id = [Guid]::NewGuid().ToString("N")
$download = "$archive.$id.download"
$work = Join-Path $repoRoot "build\.onnxruntime-$id"
try {
    New-Item -ItemType Directory -Path (Split-Path $archive), $work, $OutputDir -Force | Out-Null
    if (Test-Path -LiteralPath $archive -PathType Leaf) {
        Assert-Pinned $archive $pin.bytes $pin.sha256
    } else {
        Invoke-WebRequest -Uri $pin.url -OutFile $download -TimeoutSec 60
        Assert-Pinned $download $pin.bytes $pin.sha256
        [IO.File]::Move($download, $archive, $true)
    }
    $files = [ordered]@{
        "lib/onnxruntime.dll" = "onnxruntime.dll"
        "LICENSE" = "LICENSE.onnxruntime.txt"
        "ThirdPartyNotices.txt" = "ThirdPartyNotices.onnxruntime.txt"
    }
    $zip = [IO.Compression.ZipFile]::OpenRead($archive)
    try {
        foreach ($name in $files.Keys) {
            [IO.Compression.ZipFileExtensions]::ExtractToFile(
                $zip.GetEntry("$release/$name"), (Join-Path $work $files[$name]))
        }
    } finally {
        $zip.Dispose()
    }
    Assert-Pinned (Join-Path $work "onnxruntime.dll") $pin.dll_bytes $pin.dll_sha256
    foreach ($name in $files.Values) {
        Move-Item -LiteralPath (Join-Path $work $name) -Destination $OutputDir -Force
    }
} finally {
    foreach ($path in @($download, $work)) {
        if (Test-Path -LiteralPath $path) { Remove-Item -LiteralPath $path -Recurse -Force }
    }
}
Write-Host "ONNX Runtime $($spec.versions.onnxruntime) staged to $OutputDir"
