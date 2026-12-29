[CmdletBinding()]
param(
    [string]$TargetDir = (Join-Path $PSScriptRoot '..\..\target'),
    [string]$OutputDir = (Join-Path $PSScriptRoot '..\..\build\transducer_asr_worker'),
    [string]$OrtArchive
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Set-StrictMode -Version Latest
$repoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
$TargetDir = [IO.Path]::GetFullPath($TargetDir)
$OutputDir = [IO.Path]::GetFullPath($OutputDir)
$spec = Get-Content -LiteralPath (Join-Path $repoRoot 'native/windows_host/upstream-inputs.json') -Raw | ConvertFrom-Json
$ortRelease = "onnxruntime-win-x64-$($spec.versions.kanaria_onnxruntime)"
$pin = $spec.inputs."$ortRelease.zip"

function Test-OrtArchive {
    param([string]$Path)
    return (Test-Path -LiteralPath $Path -PathType Leaf) -and
        (Get-Item -LiteralPath $Path).Length -eq $pin.bytes -and
        (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -eq $pin.sha256
}

if (-not $OrtArchive) {
    $cache = Join-Path $repoRoot 'build/native-inputs'
    $OrtArchive = Join-Path $cache "$ortRelease.zip"
    if (-not (Test-OrtArchive $OrtArchive)) {
        New-Item -ItemType Directory -Path $cache -Force | Out-Null
        $download = "$OrtArchive.$([Guid]::NewGuid().ToString('N')).download"
        try {
            Invoke-WebRequest -Uri $pin.url -OutFile $download
            if (-not (Test-OrtArchive $download)) { throw "ONNX Runtime archive integrity mismatch" }
            Move-Item -LiteralPath $download -Destination $OrtArchive -Force
        } finally {
            if (Test-Path -LiteralPath $download) { Remove-Item -LiteralPath $download -Force }
        }
    }
} elseif (-not (Test-OrtArchive $OrtArchive)) {
    throw "ONNX Runtime archive missing or invalid: $OrtArchive"
}

$worker = 'TransducerASRWorker'
Push-Location $repoRoot
try {
    & cargo build --manifest-path src/puripuly_heart/transducer_asr_worker/Cargo.toml --locked --release --bin $worker --target x86_64-pc-windows-msvc --target-dir $TargetDir
    if ($LASTEXITCODE -ne 0) { throw "Transducer ASR worker Cargo build failed: $LASTEXITCODE" }
} finally {
    Pop-Location
}

$zip = [IO.Compression.ZipFile]::OpenRead([IO.Path]::GetFullPath($OrtArchive))
$tempDir = [IO.Directory]::CreateTempSubdirectory('puripuly-transducer-').FullName
try {
    $ort = $zip.GetEntry("$ortRelease/lib/onnxruntime.dll")
    if ($null -eq $ort -or $ort.Length -ne $pin.dll_bytes) { throw 'Invalid ONNX Runtime DLL member' }
    $dll = Join-Path $tempDir 'onnxruntime.dll'
    [IO.Compression.ZipFileExtensions]::ExtractToFile($ort, $dll)
    if ((Get-FileHash -LiteralPath $dll -Algorithm SHA256).Hash -ne $pin.dll_sha256) {
        throw 'ONNX Runtime DLL SHA-256 mismatch'
    }
    foreach ($name in @('LICENSE', 'ThirdPartyNotices.txt')) {
        [IO.Compression.ZipFileExtensions]::ExtractToFile($zip.GetEntry("$ortRelease/$name"), (Join-Path $tempDir $name))
    }
    New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
    Copy-Item -LiteralPath (Join-Path $TargetDir "x86_64-pc-windows-msvc/release/$worker.exe") -Destination $OutputDir -Force
    Copy-Item -Path (Join-Path $tempDir '*') -Destination $OutputDir -Force
} finally {
    $zip.Dispose()
    Remove-Item -LiteralPath $tempDir -Recurse -Force
}
Write-Host "Transducer ASR worker and ONNX Runtime staged to $OutputDir"
