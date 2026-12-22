[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$ToolPython,

    [Parameter(Mandatory = $true)]
    [string]$PinnedInputRoot,

    [Parameter()]
    [string]$SoxrBuildEnvironment = ".venv",

    [Parameter()]
    [string]$BuildRoot = "C:\d177\native-integration",

    [Parameter()]
    [string]$OutputDir = "dist\native\PuriPulyHeart"
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)]
        [string]$FilePath,
        [Parameter()]
        [string[]]$ArgumentList = @(),
        [Parameter()]
        [string]$WorkingDirectory = $PWD
    )
    Push-Location $WorkingDirectory
    $timer = [System.Diagnostics.Stopwatch]::StartNew()
    Write-Host "Starting: $FilePath $($ArgumentList -join ' ')"
    try {
        & $FilePath @ArgumentList
        if ($LASTEXITCODE -ne 0) {
            throw "Command failed with exit code ${LASTEXITCODE}: $FilePath $($ArgumentList -join ' ')"
        }
    } finally {
        Pop-Location
        $timer.Stop()
        Write-Host ("Ended after {0:F3}s: {1}" -f $timer.Elapsed.TotalSeconds, $FilePath)
    }
}

function Resolve-OneFile {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Root,
        [Parameter(Mandatory = $true)]
        [string]$Name
    )
    $direct = Join-Path $Root $Name
    if (Test-Path -LiteralPath $direct -PathType Leaf) {
        return (Get-Item -LiteralPath $direct).FullName
    }
    $matches = @(Get-ChildItem -LiteralPath $Root -Filter $Name -File -Recurse)
    if ($matches.Count -ne 1) {
        throw "Expected exactly one $Name below $Root; found $($matches.Count)"
    }
    return $matches[0].FullName
}

function Copy-Tree {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Source,
        [Parameter(Mandatory = $true)]
        [string]$Destination,
        [string[]]$Exclude = @()
    )
    New-Item -ItemType Directory -Path $Destination -Force | Out-Null
    Get-ChildItem -LiteralPath $Source -Force |
        Where-Object { $_.Name -notin $Exclude } |
        Copy-Item -Destination $Destination -Recurse -Force
}

function Test-PathWithin {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Candidate,
        [Parameter(Mandatory = $true)]
        [string]$Root
    )
    $candidatePath = [System.IO.Path]::GetFullPath($Candidate)
    $rootPath = [System.IO.Path]::GetFullPath($Root).TrimEnd(
        [System.IO.Path]::DirectorySeparatorChar,
        [System.IO.Path]::AltDirectorySeparatorChar
    )
    return $candidatePath.Equals($rootPath, [System.StringComparison]::OrdinalIgnoreCase) -or
        $candidatePath.StartsWith(
            $rootPath + [System.IO.Path]::DirectorySeparatorChar,
            [System.StringComparison]::OrdinalIgnoreCase
        )
}

$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$BuildRoot = [System.IO.Path]::GetFullPath($BuildRoot)
$SoxrBuildEnvironmentPath = if ([System.IO.Path]::IsPathRooted($SoxrBuildEnvironment)) {
    [System.IO.Path]::GetFullPath($SoxrBuildEnvironment)
} else {
    [System.IO.Path]::GetFullPath((Join-Path $repoRoot $SoxrBuildEnvironment))
}
$OutputDir = if ([System.IO.Path]::IsPathRooted($OutputDir)) {
    [System.IO.Path]::GetFullPath($OutputDir)
} else {
    [System.IO.Path]::GetFullPath((Join-Path $repoRoot $OutputDir))
}
$allowedBuildRoot = [System.IO.Path]::GetFullPath("C:\d177\native-integration")
$allowedScratchRoot = [System.IO.Path]::GetFullPath((Join-Path $repoRoot ".tmp\issue-177-native-integration"))
$allowedOutputRoot = [System.IO.Path]::GetFullPath((Join-Path $repoRoot "dist\native"))
if (-not ((Test-PathWithin -Candidate $BuildRoot -Root $allowedBuildRoot) -or (Test-PathWithin -Candidate $BuildRoot -Root $allowedScratchRoot))) {
    throw "BuildRoot must be below $allowedBuildRoot or $allowedScratchRoot"
}
if (-not ((Test-PathWithin -Candidate $OutputDir -Root $allowedOutputRoot) -or (Test-PathWithin -Candidate $OutputDir -Root $allowedBuildRoot))) {
    throw "OutputDir must be below $allowedOutputRoot or $allowedBuildRoot"
}
foreach ($required in @($ToolPython, $PinnedInputRoot, $SoxrBuildEnvironmentPath)) {
    if (-not (Test-Path -LiteralPath $required)) {
        throw "Required native build input not found: $required"
    }
}

Push-Location $repoRoot
try {
    $appVersion = (& $ToolPython (Join-Path $PSScriptRoot "read-project-version.py") | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($appVersion)) {
        throw "Could not read the project version."
    }
} finally {
    Pop-Location
}

$layoutPath = Join-Path $repoRoot "native\windows_host\artifact-layout.json"
$layout = Get-Content -LiteralPath $layoutPath -Raw -Encoding utf8 | ConvertFrom-Json
$llamaRelativeRoot = $layout.llama_runtime_root
$inputSpecPath = Join-Path $repoRoot "native\windows_host\upstream-inputs.json"
$spec = Get-Content -LiteralPath $inputSpecPath -Raw -Encoding utf8 | ConvertFrom-Json
$clientRoot = Join-Path $repoRoot "src\puripuly_heart\client"
$inputIndex = Join-Path $BuildRoot "input-index"
$flutterSdkRoot = Join-Path $BuildRoot "flutter\$($spec.versions.flutter)"
$requirementsPath = Join-Path $BuildRoot "requirements-native.txt"
$requirementsExportPath = Join-Path $BuildRoot "requirements-export.txt"
$soxrRoot = Join-Path $BuildRoot "soxr-release-inputs"
$llamaRoot = Join-Path $BuildRoot (Split-Path -Leaf $llamaRelativeRoot)
$llamaCache = Join-Path $BuildRoot "llama-cache"
$artifactRoot = Join-Path $BuildRoot "artifact"
$evidenceRoot = Join-Path $BuildRoot "evidence"
$overlayTarget = Join-Path $BuildRoot "overlay-target"
$asrTarget = Join-Path $BuildRoot "asr"
$hostBuildRoot = Join-Path $BuildRoot "host-build"
$clientOutput = Join-Path $clientRoot "build\windows\x64\runner\Release"

New-Item -ItemType Directory -Path $BuildRoot -Force | Out-Null
foreach ($transient in @(
    $inputIndex,
    $soxrRoot,
    $llamaRoot,
    $artifactRoot,
    $evidenceRoot
)) {
    Remove-Item -LiteralPath $transient -Recurse -Force -ErrorAction SilentlyContinue
}
New-Item -ItemType Directory -Path $inputIndex, $evidenceRoot -Force | Out-Null
foreach ($property in $spec.inputs.PSObject.Properties) {
    $filename = $property.Name
    $source = Resolve-OneFile -Root $PinnedInputRoot -Name $filename
    $digest = $property.Value.PSObject.Properties["sha256"]
    if ($null -ne $digest -and (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash -ne $digest.Value) {
        throw "Pinned native input SHA-256 mismatch: $filename"
    }
    try {
        New-Item -ItemType HardLink -Path (Join-Path $inputIndex $filename) -Target $source | Out-Null
    } catch {
        Copy-Item -LiteralPath $source -Destination (Join-Path $inputIndex $filename) -Force
    }
}

$previousPythonPath = $env:PYTHONPATH
$env:PYTHONPATH = Join-Path $repoRoot "src"
try {
    $flutterCommand = Join-Path $flutterSdkRoot "bin\flutter.bat"
    if (-not (Test-Path -LiteralPath $flutterSdkRoot -PathType Container)) {
        $unpack = Join-Path $BuildRoot "flutter-unpack"
        Remove-Item -LiteralPath $unpack -Recurse -Force -ErrorAction SilentlyContinue
        Expand-Archive -LiteralPath (Join-Path $inputIndex "flutter_windows_$($spec.versions.flutter)-stable.zip") -DestinationPath $unpack
        New-Item -ItemType Directory -Path (Split-Path -Parent $flutterSdkRoot) -Force | Out-Null
        Move-Item -LiteralPath (Join-Path $unpack "flutter") -Destination $flutterSdkRoot
        Remove-Item -LiteralPath $unpack -Recurse -Force
    }
    if (-not (Test-Path -LiteralPath $flutterCommand -PathType Leaf)) {
        throw "Pinned Flutter SDK is incomplete: $flutterSdkRoot"
    }
    $flutterVersionOutput = (& $flutterCommand --version --machine | Out-String)
    $flutterJsonOffset = $flutterVersionOutput.IndexOf("{")
    if ($flutterJsonOffset -lt 0) {
        throw "Pinned Flutter version output did not contain JSON"
    }
    $flutterVersion = $flutterVersionOutput.Substring($flutterJsonOffset) | ConvertFrom-Json
    if ($flutterVersion.frameworkVersion -ne $spec.versions.flutter -or
        $flutterVersion.frameworkRevision -ne $spec.versions.flutter_framework_revision -or
        $flutterVersion.dartSdkVersion -ne $spec.versions.dart) {
        throw "Pinned Flutter/Dart identity mismatch"
    }
    $flutterVersionOutput.Substring($flutterJsonOffset) |
        Set-Content -LiteralPath (Join-Path $evidenceRoot "flutter-version.json") -Encoding utf8

    $env:PYTHONDONTWRITEBYTECODE = "1"
    $env:PYTHONOPTIMIZE = "0"
    Invoke-Checked -FilePath $flutterCommand -ArgumentList @("pub", "get", "--enforce-lockfile") -WorkingDirectory $clientRoot
    Remove-Item -LiteralPath (Join-Path $clientRoot "build\windows") -Recurse -Force -ErrorAction SilentlyContinue
    Invoke-Checked -FilePath $flutterCommand -ArgumentList @(
        "build", "windows", "--release", "--no-pub", "--build-name", $appVersion, "--build-number", "0"
    ) -WorkingDirectory $clientRoot
    Copy-Tree -Source $clientOutput -Destination $artifactRoot
    Invoke-Checked -FilePath $ToolPython -ArgumentList @(
        "-m", "puripuly_heart.release_evidence.native_distribution", "stage-python-runtime",
        "--package", (Join-Path $inputIndex "python.$($spec.versions.python).nupkg"),
        "--target-root", $artifactRoot,
        "--output", (Join-Path $evidenceRoot "python-runtime.json")
    ) -WorkingDirectory $repoRoot
    New-Item -ItemType Directory -Path (Join-Path $artifactRoot "app"), (Join-Path $artifactRoot "site-packages") | Out-Null

    $uvCommand = (Get-Command uv -ErrorAction Stop).Source
    Invoke-Checked -FilePath $uvCommand -ArgumentList @(
        "export", "--locked", "--no-dev", "--no-emit-project", "--format", "requirements-txt", "--output-file", $requirementsExportPath
    ) -WorkingDirectory $repoRoot
    Invoke-Checked -FilePath $ToolPython -ArgumentList @(
        "-m", "puripuly_heart.release_evidence.native_distribution", "filter-requirements",
        $requirementsExportPath, $requirementsPath, "--output", (Join-Path $evidenceRoot "requirements.json")
    ) -WorkingDirectory $repoRoot
    Invoke-Checked -FilePath $uvCommand -ArgumentList @(
        "--no-config", "pip", "install",
        "--python", $ToolPython,
        "--python-version", $spec.versions.python,
        "--python-platform", "x86_64-pc-windows-msvc",
        "--require-hashes",
        "--no-deps",
        "--no-build",
        "--target", (Join-Path $artifactRoot "site-packages"),
        "--requirements", $requirementsPath
    ) -WorkingDirectory $repoRoot
    Invoke-Checked -FilePath $ToolPython -ArgumentList @(
        "-m", "puripuly_heart.release_evidence.native_distribution",
        "stage-sounddevice-runtime",
        "--site-packages", (Join-Path $artifactRoot "site-packages"),
        "--output", (Join-Path $evidenceRoot "sounddevice-runtime.json")
    ) -WorkingDirectory $repoRoot
    Invoke-Checked -FilePath $ToolPython -ArgumentList @(
        "-m", "puripuly_heart.release_evidence.native_distribution",
        "stage-mecab-runtime",
        "--site-packages", (Join-Path $artifactRoot "site-packages"),
        "--output", (Join-Path $evidenceRoot "mecab-runtime.json")
    ) -WorkingDirectory $repoRoot


    $previousProjectEnvironment = $env:UV_PROJECT_ENVIRONMENT
    $env:UV_PROJECT_ENVIRONMENT = $SoxrBuildEnvironmentPath
    try {
        & (Join-Path $repoRoot "scripts\ci\prepare-soxr-release-inputs.ps1") -OutputRoot $soxrRoot -PackagedRuntimeRelativeDir "site-packages/soxr"
    } finally {
        if ($null -eq $previousProjectEnvironment) {
            Remove-Item Env:UV_PROJECT_ENVIRONMENT -ErrorAction SilentlyContinue
        } else {
            $env:UV_PROJECT_ENVIRONMENT = $previousProjectEnvironment
        }
    }
    $soxrInputs = Get-Content -LiteralPath (Join-Path $soxrRoot "manifest.json") -Raw -Encoding utf8 | ConvertFrom-Json
    $soxrWheel = Resolve-OneFile -Root (Join-Path $soxrRoot "wheel") -Name (Split-Path -Leaf $soxrInputs.wheel_path)
    Invoke-Checked -FilePath $uvCommand -ArgumentList @(
        "pip", "install",
        "--python", $ToolPython,
        "--no-deps",
        "--target", (Join-Path $artifactRoot "site-packages"),
        $soxrWheel
    ) -WorkingDirectory $repoRoot
    Invoke-Checked -FilePath $ToolPython -ArgumentList @(
        "-m", "puripuly_heart.release_evidence.native_distribution", "prune-runtime",
        "--target-root", $artifactRoot,
        "--output", (Join-Path $evidenceRoot "native-packaging-pruning.json")
    ) -WorkingDirectory $repoRoot

    Copy-Tree -Source (Join-Path $repoRoot "src\puripuly_heart") -Destination (Join-Path $artifactRoot "app\puripuly_heart") -Exclude "client"
    Get-ChildItem -LiteralPath (Join-Path $artifactRoot "app") -Directory -Filter "__pycache__" -Recurse | Remove-Item -Recurse -Force
    Get-ChildItem -LiteralPath (Join-Path $artifactRoot "app") -File -Filter "*.pyc" -Recurse | Remove-Item -Force
    Copy-Item -LiteralPath (Join-Path $repoRoot "native\windows_host\product_bootstrap.py") -Destination (Join-Path $artifactRoot "app\product_bootstrap.py") -Force
    foreach ($module in @("_puripuly_native_runtime.py", "sitecustomize.py")) {
        Copy-Item -LiteralPath (Join-Path $repoRoot "native\windows_host\$module") -Destination (Join-Path $artifactRoot "app\$module") -Force
    }
    Copy-Tree -Source (Join-Path $repoRoot "docs\http-extensions\examples") -Destination (Join-Path $artifactRoot "examples\http_extensions")

    Invoke-Checked -FilePath $ToolPython -ArgumentList @(
        "-m", "puripuly_heart.release_evidence.native_distribution",
        "stage-product-metadata",
        "--site-packages", (Join-Path $artifactRoot "site-packages"),
        "--pyproject", (Join-Path $repoRoot "pyproject.toml"),
        "--output", (Join-Path $evidenceRoot "product-metadata.json")
    ) -WorkingDirectory $repoRoot
    $cargoCommand = (Get-Command cargo -ErrorAction Stop).Source
    Invoke-Checked -FilePath $cargoCommand -ArgumentList @(
        "build", "--manifest-path", (Join-Path $repoRoot "native\overlay\Cargo.toml"), "--locked", "--release", "--bin", "PuriPulyHeartOverlay", "--target-dir", $overlayTarget
    ) -WorkingDirectory $repoRoot
    & (Join-Path $PSScriptRoot "build-voice-input-release.ps1") -TargetDir $overlayTarget -OutputDir $artifactRoot
    & (Join-Path $PSScriptRoot "build-asr-worker-release.ps1") -TargetDir $asrTarget -OutputDir $artifactRoot
    & (Join-Path $PSScriptRoot "build-kanaria-asr-worker-release.ps1") `
        -TargetDir (Join-Path $BuildRoot "kanaria-asr") `
        -OutputDir (Join-Path $artifactRoot (Split-Path -Parent $layout.kanaria_worker_executable)) `
        -OrtArchive (Join-Path $inputIndex "onnxruntime-win-x64-$($spec.versions.kanaria_onnxruntime).zip")
    Copy-Item -LiteralPath (Join-Path $overlayTarget "release\PuriPulyHeartOverlay.exe") -Destination $artifactRoot -Force
    Copy-Item -LiteralPath (Join-Path $repoRoot "third_party\openvr\win64\openvr_api.dll") -Destination $artifactRoot -Force
    $cmakeCommand = (Get-Command cmake -ErrorAction Stop).Source
    Invoke-Checked -FilePath $cmakeCommand -ArgumentList @(
        "-S", (Join-Path $repoRoot "native\windows_host\host"),
        "-B", $hostBuildRoot, "-A", "x64", "-DPURIPULY_VERSION=$appVersion"
    ) -WorkingDirectory $repoRoot
    Invoke-Checked -FilePath $cmakeCommand -ArgumentList @(
        "--build", $hostBuildRoot, "--config", "Release"
    ) -WorkingDirectory $repoRoot
    foreach ($executable in @($layout.core_executable, $layout.console_executable)) {
        Copy-Item -LiteralPath (Join-Path $hostBuildRoot "Release\$executable") -Destination $artifactRoot -Force
    }

    Invoke-Checked -FilePath $ToolPython -ArgumentList @(
        "-m", "puripuly_heart.release_evidence.managed_gemma_distribution", "prepare",
        "--repo-root", $repoRoot, "--cache-dir", $llamaCache, "--output-root", $llamaRoot
    ) -WorkingDirectory $repoRoot
    Copy-Tree -Source $llamaRoot -Destination (Join-Path $artifactRoot $llamaRelativeRoot)
    $llamaLicense = Join-Path $artifactRoot "third_party\llama.cpp"
    New-Item -ItemType Directory -Path $llamaLicense -Force | Out-Null
    Copy-Item -LiteralPath (Join-Path $repoRoot "third_party\llama.cpp\LICENSE") -Destination $llamaLicense

    Copy-Tree -Source (Join-Path $soxrRoot "source-bundle") -Destination (Join-Path $artifactRoot "third_party\soxr")
    Copy-Item -LiteralPath (Join-Path $soxrRoot "PuriPulyHeart-soxr-third-party-source-bundle.zip") -Destination (Join-Path $artifactRoot "third_party\soxr") -Force
    Copy-Item -LiteralPath (Join-Path $repoRoot "src\puripuly_heart\data\licenses\COPYING.LGPL-2.1.txt") -Destination (Join-Path $artifactRoot "third_party\soxr") -Force
    Copy-Tree -Source (Join-Path $repoRoot "third_party\noto-sans-cjk") -Destination (Join-Path $artifactRoot "third_party\noto-sans-cjk")
    Copy-Tree -Source (Join-Path $repoRoot "third_party\noto-sans") -Destination (Join-Path $artifactRoot "third_party\noto-sans")

    & (Join-Path $PSScriptRoot "stage-p2p-helper.ps1") -RuntimeRoot $artifactRoot -CacheDir (Join-Path $BuildRoot "p2p-cache")

    Invoke-Checked -FilePath $ToolPython -ArgumentList @(
        "-m", "puripuly_heart.release_evidence.native_distribution", "stage-vc-runtime",
        "--target-root", $artifactRoot, "--cmake-build-dir", $hostBuildRoot, "--layout", $layoutPath,
        "--output", (Join-Path $evidenceRoot "vc-runtime.json")
    ) -WorkingDirectory $repoRoot
    $compilePythonPath = $env:PYTHONPATH
    $compilePythonHome = $env:PYTHONHOME
    try {
        $env:PYTHONHOME = $artifactRoot
        $env:PYTHONPATH = "$(Join-Path $repoRoot 'src');$(Join-Path $artifactRoot 'site-packages')"
        Invoke-Checked -FilePath (Join-Path $artifactRoot "python.exe") -ArgumentList @(
            "-s", "-m", "puripuly_heart.release_evidence.native_distribution", "compile-runtime",
            "--target-root", $artifactRoot, "--layout", $layoutPath,
            "--output", (Join-Path $evidenceRoot "bytecode.json")
        ) -WorkingDirectory $repoRoot
    } finally {
        $env:PYTHONPATH = $compilePythonPath
        if ($null -eq $compilePythonHome) {
            Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
        } else {
            $env:PYTHONHOME = $compilePythonHome
        }
    }
    Invoke-Checked -FilePath $ToolPython -ArgumentList @(
        "-m", "puripuly_heart.release_evidence.native_distribution", "bundle-runtime",
        "--target-root", $artifactRoot, "--layout", $layoutPath,
        "--bytecode", (Join-Path $evidenceRoot "bytecode.json"),
        "--output", (Join-Path $evidenceRoot "bytecode.json")
    ) -WorkingDirectory $repoRoot
    Invoke-Checked -FilePath $ToolPython -ArgumentList @(
        "-m", "puripuly_heart.release_evidence.native_distribution", "manifest",
        "--target-root", $artifactRoot, "--layout", $layoutPath,
        "--output", (Join-Path $artifactRoot "native-artifact-manifest.json")
    ) -WorkingDirectory $repoRoot

    Remove-Item -LiteralPath $OutputDir -Recurse -Force -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
    Copy-Item -Path (Join-Path $artifactRoot "*") -Destination $OutputDir -Recurse -Force
} finally {
    if ($null -eq $previousPythonPath) {
        Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
    } else {
        $env:PYTHONPATH = $previousPythonPath
    }
}

Write-Host "Experimental native artifact: $OutputDir"
Write-Host "Build evidence: $evidenceRoot"
