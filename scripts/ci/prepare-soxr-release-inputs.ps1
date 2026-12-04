[CmdletBinding()]
param(
    [Parameter()]
    [string]$OutputRoot = "",

    [Parameter()]
    [string]$PackagedRuntimeRelativeDir = "soxr"
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$SoxrVersion = "1.2.0"
$PinnedSoxrSpecifier = "soxr==$SoxrVersion"
$LibsoxrVersion = "0.1.3"
$LibsoxrSourceUrl = "https://sourceforge.net/projects/soxr/files/soxr-0.1.3-Source.tar.xz/download"
$LibsoxrSourceSha256 = "b111c15fdc8c029989330ff559184198c161100a59312f5dc19ddeb9b5a15889"
if ([string]::IsNullOrWhiteSpace($OutputRoot)) {
    $ReleaseInputsRoot = Join-Path $PWD "build/soxr-release-inputs"
} else {
    $ReleaseInputsRoot = [System.IO.Path]::GetFullPath($OutputRoot)
}
$ManifestPath = Join-Path $ReleaseInputsRoot "manifest.json"
$SourceBundleName = "PuriPulyHeart-soxr-third-party-source-bundle.zip"
$SourceBundlePath = Join-Path $ReleaseInputsRoot $SourceBundleName

function Invoke-External {
    param(
        [Parameter(Mandatory = $true)]
        [string]$FilePath,

        [Parameter()]
        [string[]]$ArgumentList = @(),

        [Parameter()]
        [ValidateRange(0, 2147483)]
        [int]$TimeoutSeconds = 0
    )

    $timer = [System.Diagnostics.Stopwatch]::StartNew()
    $process = $null
    Write-Host "Starting: $FilePath $($ArgumentList -join ' ')"
    try {
        if ($TimeoutSeconds -gt 0) {
            $startInfo = [System.Diagnostics.ProcessStartInfo]::new()
            $startInfo.FileName = $FilePath
            $startInfo.WorkingDirectory = $PWD.Path
            $startInfo.UseShellExecute = $false
            foreach ($argument in $ArgumentList) {
                $startInfo.ArgumentList.Add($argument)
            }
            $process = [System.Diagnostics.Process]::Start($startInfo)
            if (-not $process.WaitForExit($TimeoutSeconds * 1000)) {
                & (Join-Path $env:SystemRoot "System32\taskkill.exe") /PID $process.Id /T /F | Out-Host
                if ($LASTEXITCODE -ne 0 -and -not $process.HasExited) {
                    throw "Could not terminate timed-out command: $FilePath"
                }
                $process.WaitForExit()
                throw "Command timed out after ${TimeoutSeconds}s: $FilePath $($ArgumentList -join ' ')"
            }
            $exitCode = $process.ExitCode
        } else {
            & $FilePath @ArgumentList
            $exitCode = Get-Variable -Name LASTEXITCODE -ValueOnly -ErrorAction SilentlyContinue
            if ($null -eq $exitCode) {
                $exitCode = 0
            }
        }
        if ($exitCode -ne 0) {
            throw "Command failed with exit code ${exitCode}: $FilePath $($ArgumentList -join ' ')"
        }
    } finally {
        if ($null -ne $process) {
            $process.Dispose()
        }
        $timer.Stop()
        Write-Host ("Ended after {0:F3}s: {1}" -f $timer.Elapsed.TotalSeconds, $FilePath)
    }
}

function Resolve-ProjectEnvironmentScriptsPath {
    $projectEnvironment = $env:UV_PROJECT_ENVIRONMENT
    if ([string]::IsNullOrWhiteSpace($projectEnvironment)) {
        $projectEnvironment = ".venv"
    }
    if (-not [System.IO.Path]::IsPathRooted($projectEnvironment)) {
        $projectEnvironment = Join-Path $PWD $projectEnvironment
    }
    return Join-Path $projectEnvironment "Scripts"
}

function Resolve-CommandPath {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Name,

        [Parameter()]
        [string[]]$Fallbacks = @()
    )

    $command = Get-Command $Name -ErrorAction SilentlyContinue
    if ($null -ne $command) {
        return $command.Source
    }

    foreach ($candidate in $Fallbacks) {
        if ([string]::IsNullOrWhiteSpace($candidate)) {
            continue
        }
        if (Test-Path $candidate) {
            return $candidate
        }
    }

    throw "Required command not found on PATH: $Name"
}


function Get-RepoRelativePath {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Path
    )

    $fullPath = [System.IO.Path]::GetFullPath($Path)
    $repoRoot = [System.IO.Path]::GetFullPath($PWD)
    if (-not $repoRoot.EndsWith([System.IO.Path]::DirectorySeparatorChar)) {
        $repoRoot += [System.IO.Path]::DirectorySeparatorChar
    }
    $repoRootUri = [System.Uri]::new($repoRoot)
    $fullPathUri = [System.Uri]::new($fullPath)
    return [System.Uri]::UnescapeDataString($repoRootUri.MakeRelativeUri($fullPathUri).ToString())
}

$projectEnvironmentScripts = Resolve-ProjectEnvironmentScriptsPath
if (Test-Path $projectEnvironmentScripts) {
    $env:PATH = "$projectEnvironmentScripts;$env:PATH"
}

$pythonCommand = Resolve-CommandPath -Name "python" -Fallbacks @(
    (Join-Path $projectEnvironmentScripts "python.exe")
)
$cmakeCommand = Resolve-CommandPath -Name "cmake" -Fallbacks @(
    (Join-Path $projectEnvironmentScripts "cmake.exe"),
    "C:\Program Files\CMake\bin\cmake.exe"
)
$curlCommand = Resolve-CommandPath -Name "curl.exe" -Fallbacks @(
    (Join-Path $env:SystemRoot "System32\curl.exe")
)
$pythonVersion = (& $pythonCommand --version 2>&1).Trim()
$cmakeVersion = ((& $cmakeCommand --version 2>&1) | Select-Object -First 1).Trim()


$pyproject = Get-Content -Path (Join-Path $PWD "pyproject.toml") -Raw -Encoding utf8
if ($pyproject -notmatch [regex]::Escape($PinnedSoxrSpecifier)) {
    throw "pyproject.toml no longer pins $PinnedSoxrSpecifier"
}

$readLockedSources = @'
import json
import sys
import tomllib
from pathlib import Path

lock = tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(json.dumps({
    p["name"]: {"version": p["version"], **p["sdist"]}
    for p in lock["package"] if p["name"] in {"soxr", "zeroconf"}
}))
'@
$lockedSourcesJson = & $pythonCommand -I -c $readLockedSources (Join-Path $PWD "uv.lock")
if ($LASTEXITCODE -ne 0) {
    throw "Could not read the locked soxr and zeroconf source distributions"
}
$lockedSources = $lockedSourcesJson | ConvertFrom-Json -AsHashtable
$soxrSource = $lockedSources["soxr"]
if ($null -eq $soxrSource -or $soxrSource.version -cne $SoxrVersion) {
    throw "uv.lock no longer pins soxr $SoxrVersion"
}
$SoxrSdistUrl = $soxrSource.url
$SoxrSdistSha256 = $soxrSource.hash -creplace '^sha256:', ''
$zeroconfSource = $lockedSources["zeroconf"]
$ZeroconfVersion = $zeroconfSource.version
$ZeroconfSdistUrl = $zeroconfSource.url
$ZeroconfSdistSha256 = $zeroconfSource.hash -creplace '^sha256:', ''


$downloadsDir = Join-Path $ReleaseInputsRoot "downloads"
$soxrExtractRoot = Join-Path $ReleaseInputsRoot "soxr-src"
$libsoxrExtractRoot = Join-Path $ReleaseInputsRoot "libsoxr-src"
$libsoxrBuildDir = Join-Path $ReleaseInputsRoot "libsoxr-build"
$libsoxrInstallDir = Join-Path $ReleaseInputsRoot "libsoxr-install"
$wheelOutputDir = Join-Path $ReleaseInputsRoot "wheel"
$wheelExtractDir = Join-Path $ReleaseInputsRoot "wheel-extract"
$runtimeStageDir = Join-Path $ReleaseInputsRoot "runtime"
$sourceBundleStageDir = Join-Path $ReleaseInputsRoot "source-bundle"

Write-Host "Preparing soxr release inputs in $ReleaseInputsRoot"
Remove-Item -Recurse -Force $ReleaseInputsRoot -ErrorAction SilentlyContinue
foreach ($path in @(
    $downloadsDir,
    $soxrExtractRoot,
    $libsoxrExtractRoot,
    $libsoxrBuildDir,
    $libsoxrInstallDir,
    $wheelOutputDir,
    $wheelExtractDir,
    $runtimeStageDir,
    $sourceBundleStageDir
)) {
    New-Item -ItemType Directory -Path $path -Force | Out-Null
}

$soxrSdistPath = Join-Path $downloadsDir "soxr-$SoxrVersion.tar.gz"
$libsoxrSourcePath = Join-Path $downloadsDir "soxr-$LibsoxrVersion-Source.tar.xz"
$zeroconfSdistPath = Join-Path $downloadsDir "zeroconf-$ZeroconfVersion.tar.gz"

Write-Host "Downloading python-soxr source distribution..."
Invoke-WebRequest -Uri $SoxrSdistUrl -OutFile $soxrSdistPath
$actualSoxrSdistSha256 = (Get-FileHash -LiteralPath $soxrSdistPath -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actualSoxrSdistSha256 -cne $SoxrSdistSha256) {
    throw "Locked soxr source SHA-256 mismatch: expected $SoxrSdistSha256, got $actualSoxrSdistSha256"
}
Write-Host "Downloading python-zeroconf source distribution..."
Invoke-WebRequest -Uri $ZeroconfSdistUrl -OutFile $zeroconfSdistPath
$actualZeroconfSdistSha256 = (Get-FileHash -LiteralPath $zeroconfSdistPath -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actualZeroconfSdistSha256 -cne $ZeroconfSdistSha256) {
    throw "Locked zeroconf source SHA-256 mismatch: expected $ZeroconfSdistSha256, got $actualZeroconfSdistSha256"
}


Write-Host "Extracting python-soxr source distribution..."
Invoke-External -FilePath $pythonCommand -TimeoutSeconds 60 -ArgumentList @(
    "-I", "-m", "tarfile", "--filter", "data", "--extract", $soxrSdistPath, $soxrExtractRoot
)
$soxrSourceRoot = Get-ChildItem -Path $soxrExtractRoot -Directory | Select-Object -First 1
if ($null -eq $soxrSourceRoot) {
    throw "Could not locate extracted python-soxr source directory in $soxrExtractRoot"
}

Write-Host "Downloading libsoxr source archive..."
Invoke-External -FilePath $curlCommand -ArgumentList @(
    "--fail",
    "--location",
    $LibsoxrSourceUrl,
    "-o",
    $libsoxrSourcePath
)
$actualLibsoxrSourceSha256 = (Get-FileHash -LiteralPath $libsoxrSourcePath -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actualLibsoxrSourceSha256 -cne $LibsoxrSourceSha256) {
    throw "libsoxr source SHA-256 mismatch: expected $LibsoxrSourceSha256, got $actualLibsoxrSourceSha256"
}

Write-Host "Extracting libsoxr source archive..."
Invoke-External -FilePath $pythonCommand -TimeoutSeconds 60 -ArgumentList @(
    "-I", "-m", "tarfile", "--filter", "data", "--extract", $libsoxrSourcePath, $libsoxrExtractRoot
)
$libsoxrSourceRoot = Get-ChildItem -Path $libsoxrExtractRoot -Directory | Select-Object -First 1
if ($null -eq $libsoxrSourceRoot) {
    throw "Could not locate extracted libsoxr source directory in $libsoxrExtractRoot"
}

Write-Host "Building shared libsoxr runtime..."
$libsoxrCmakeArguments = @(
    "-DBUILD_SHARED_LIBS=ON",
    "-DBUILD_TESTS=OFF",
    "-DBUILD_EXAMPLES=OFF",
    "-DWITH_OPENMP=OFF",
    "-DWITH_LSR_BINDINGS=OFF",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DCMAKE_POLICY_VERSION_MINIMUM=3.5"
)
Invoke-External -FilePath $cmakeCommand -ArgumentList (@(
    "-S",
    $libsoxrSourceRoot.FullName,
    "-B",
    $libsoxrBuildDir,
    "-DCMAKE_INSTALL_PREFIX=$libsoxrInstallDir"
) + $libsoxrCmakeArguments)

Invoke-External -FilePath $cmakeCommand -ArgumentList @(
    "--build",
    $libsoxrBuildDir,
    "--config",
    "Release"
)
Invoke-External -FilePath $cmakeCommand -ArgumentList @(
    "--install",
    $libsoxrBuildDir,
    "--config",
    "Release"
)

$libsoxrBuiltDllPath = Join-Path $libsoxrInstallDir "bin\soxr.dll"
$libsoxrImportLibPath = Join-Path $libsoxrInstallDir "lib\soxr.lib"
$libsoxrHeaderPath = Join-Path $libsoxrInstallDir "include\soxr.h"
if (-not (Test-Path $libsoxrBuiltDllPath)) {
    throw "Built libsoxr DLL not found: $libsoxrBuiltDllPath"
}
if (-not (Test-Path $libsoxrImportLibPath)) {
    throw "Built libsoxr import library not found: $libsoxrImportLibPath"
}
if (-not (Test-Path $libsoxrHeaderPath)) {
    throw "Installed libsoxr header not found: $libsoxrHeaderPath"
}

Write-Host "Bootstrapping pip into the prepared project environment..."
Invoke-External -FilePath $pythonCommand -ArgumentList @(
    "-m",
    "ensurepip",
    "--upgrade"
)
$pipVersion = ((& $pythonCommand -m pip --version 2>&1) | Out-String).Trim()
$buildBackendVersions = (& $pythonCommand -c "import importlib.metadata as m; print('nanobind=' + m.version('nanobind') + ';scikit-build-core=' + m.version('scikit-build-core'))").Trim()


$nanobindCmakeDir = (& $pythonCommand -c "import pathlib, nanobind; print((pathlib.Path(nanobind.__file__).resolve().parent / 'cmake'))").Trim()
if ([string]::IsNullOrWhiteSpace($nanobindCmakeDir)) {
    throw "Could not resolve nanobind CMake directory from the prepared project environment."
}
$nanobindConfigPath = Join-Path $nanobindCmakeDir "nanobind-config.cmake"
if (-not (Test-Path $nanobindConfigPath)) {
    throw "nanobind-config.cmake not found: $nanobindConfigPath"
}

Write-Host "Building custom system-linked python-soxr source wheel using the prepared project environment (no build isolation)..."
$soxrWheelArguments = @(
    "--no-build-isolation",
    "--no-deps",
    "--config-settings=cmake.define.USE_SYSTEM_LIBSOXR=ON",
    "--config-settings=cmake.define.PYSOXR_STUB_GEN=OFF"
)
Invoke-External -FilePath $pythonCommand -TimeoutSeconds 600 -ArgumentList (@(
    "-u",
    "-m",
    "pip",
    "wheel",
    "--verbose",
    "--wheel-dir",
    $wheelOutputDir,
    "--config-settings=build.verbose=true",
    "--config-settings=cmake.define.CMAKE_PREFIX_PATH=$libsoxrInstallDir",
    "--config-settings=cmake.define.nanobind_DIR=$nanobindCmakeDir",
    "--config-settings=cmake.define.SOXR_LIBRARY=$libsoxrImportLibPath",
    "--config-settings=cmake.define.SOXR_INCLUDE_DIR=$(Split-Path -Parent $libsoxrHeaderPath)"
) + $soxrWheelArguments + @($soxrSourceRoot.FullName))

$wheelPath = Get-ChildItem -Path $wheelOutputDir -Filter "soxr-$SoxrVersion-*.whl" | Select-Object -First 1
if ($null -eq $wheelPath) {
    throw "Custom system-linked soxr wheel was not produced in $wheelOutputDir"
}
Invoke-External -FilePath $pythonCommand -ArgumentList @(
    "-m",
    "puripuly_heart.release_evidence.native_distribution",
    "finalize-soxr-wheel",
    "--wheel",
    $wheelPath.FullName,
    "--dll",
    $libsoxrBuiltDllPath,
    "--output",
    $wheelPath.FullName
)

Write-Host "Extracting wheel contents for runtime staging..."
Invoke-External -FilePath $pythonCommand -ArgumentList @(
    "-c",
    "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])",
    $wheelPath.FullName,
    $wheelExtractDir
)

$stagedSoxrExtensionPath = Join-Path $runtimeStageDir "soxr_ext.pyd"
$stagedSoxrDllPath = Join-Path $runtimeStageDir "soxr.dll"
$wheelExtensionPath = Join-Path $wheelExtractDir "soxr\soxr_ext.pyd"
$wheelDllPath = Join-Path $wheelExtractDir "soxr\soxr.dll"
if (-not (Test-Path $wheelExtensionPath)) {
    throw "Extracted wheel is missing soxr/soxr_ext.pyd: $wheelExtensionPath"
}
if (-not (Test-Path $wheelDllPath)) {
    throw "Extracted wheel is missing soxr/soxr.dll: $wheelDllPath"
}

Copy-Item -Path $wheelExtensionPath -Destination $stagedSoxrExtensionPath -Force
Copy-Item -Path $wheelDllPath -Destination $stagedSoxrDllPath -Force

Copy-Item -Path $soxrSdistPath -Destination (Join-Path $sourceBundleStageDir ([System.IO.Path]::GetFileName($soxrSdistPath))) -Force
Copy-Item -Path $libsoxrSourcePath -Destination (Join-Path $sourceBundleStageDir ([System.IO.Path]::GetFileName($libsoxrSourcePath))) -Force
Copy-Item -Path $zeroconfSdistPath -Destination (Join-Path $sourceBundleStageDir ([System.IO.Path]::GetFileName($zeroconfSdistPath))) -Force

$sourceBundleManifestPath = Join-Path $sourceBundleStageDir "manifest.json"
$sourceBundleManifest = [ordered]@{
    bundle_scope = "redistributable LGPL source inputs for the PuriPuly Heart Windows release"
    soxr_version = $SoxrVersion
    libsoxr_version = $LibsoxrVersion
    zeroconf_version = $ZeroconfVersion
    packaged_runtime_relative_dir = $PackagedRuntimeRelativeDir
    wheel = [ordered]@{
        filename = $wheelPath.Name
        linkage = "system-linked"
    }
    build = [ordered]@{
        python = $pythonVersion
        cmake = $cmakeVersion
        pip = $pipVersion
        backends = $buildBackendVersions
        libsoxr_cmake_arguments = $libsoxrCmakeArguments
        python_soxr_wheel_arguments = $soxrWheelArguments
    }
    sources = @(
        [ordered]@{
            name = "python-soxr"
            filename = [System.IO.Path]::GetFileName($soxrSdistPath)
            url = $SoxrSdistUrl
            sha256 = $SoxrSdistSha256
            license = "LGPL-2.1-or-later"
            modifications = @()
        },
        [ordered]@{
            name = "libsoxr"
            filename = [System.IO.Path]::GetFileName($libsoxrSourcePath)
            url = $LibsoxrSourceUrl
            license = "LGPL-2.1-or-later"
            sha256 = $LibsoxrSourceSha256
            modifications = @()
        },
        [ordered]@{
            name = "python-zeroconf"
            filename = [System.IO.Path]::GetFileName($zeroconfSdistPath)
            url = $ZeroconfSdistUrl
            sha256 = $ZeroconfSdistSha256
            license = "LGPL-2.1-or-later"
            modifications = @()
        }
    )
}
$sourceBundleManifest | ConvertTo-Json -Depth 6 | Set-Content -Path $sourceBundleManifestPath -Encoding utf8

Write-Host "Creating third-party source bundle..."
Compress-Archive -Path (Join-Path $sourceBundleStageDir "*") -DestinationPath $SourceBundlePath -Force

$releaseInputsManifest = [ordered]@{
    soxr_version = $SoxrVersion
    wheel_path = (Get-RepoRelativePath -Path $wheelPath.FullName)
    third_party_source_bundle_path = (Get-RepoRelativePath -Path $SourceBundlePath)
    runtime = [ordered]@{
        packaged_relative_dir = $PackagedRuntimeRelativeDir
        extension_path = (Get-RepoRelativePath -Path $stagedSoxrExtensionPath)
        dll_path = (Get-RepoRelativePath -Path $stagedSoxrDllPath)
    }
}
$releaseInputsManifest | ConvertTo-Json -Depth 6 | Set-Content -Path $ManifestPath -Encoding utf8

Write-Host "Prepared soxr release inputs:"
Write-Host "- Manifest: $ManifestPath"
Write-Host "- Wheel: $($wheelPath.FullName)"
Write-Host "- Runtime DLL: $stagedSoxrDllPath"
Write-Host "- Source bundle: $SourceBundlePath"
