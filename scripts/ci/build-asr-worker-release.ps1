[CmdletBinding(DefaultParameterSetName = "Release")]
param(
    [Parameter(Mandatory = $true)]
    [string]$TargetDir,
    [Parameter(Mandatory = $true, ParameterSetName = "Release")]
    [string]$OutputDir,
    [Parameter(Mandatory = $true, ParameterSetName = "Test")]
    [switch]$Test,
    [Parameter(ParameterSetName = "Test")]
    [string[]]$CargoArguments = @()
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
if ([string]::IsNullOrWhiteSpace($env:VULKAN_SDK)) { throw "VULKAN_SDK is required" }
foreach ($relative in @("Include\vulkan\vulkan.h", "Lib\vulkan-1.lib", "Bin\glslc.exe")) {
    if (-not (Test-Path -LiteralPath (Join-Path $env:VULKAN_SDK $relative) -PathType Leaf)) {
        throw "Vulkan SDK input is missing: $relative"
    }
}
$compiler = if ($env:ASR_CLANG_CL) { $env:ASR_CLANG_CL } else { "clang-cl.exe" }
$clang = Get-Command $compiler -CommandType Application -ErrorAction SilentlyContinue
if (-not $clang -or $clang.Name -ne "clang-cl.exe") {
    throw "ASR requires LLVM 22.1.8 x64. Add clang-cl.exe to PATH or set ASR_CLANG_CL to its full path."
}
$clangPath = $clang.Source.Replace("\", "/")
$version = & $clangPath --version
if ($LASTEXITCODE -ne 0 -or $version[0] -notmatch '^clang version 22\.1\.8( |$)' -or $version -notcontains "Target: x86_64-pc-windows-msvc") {
    throw "Expected clang-cl 22.1.8 for x86_64-pc-windows-msvc, got $version at $clangPath"
}
$TargetDir = [System.IO.Path]::GetFullPath($TargetDir)
if (-not $Test) { $OutputDir = [System.IO.Path]::GetFullPath($OutputDir) }
$buildId = [Guid]::NewGuid().ToString("N")
New-Item -ItemType Directory -Path $TargetDir -Force | Out-Null
$environment = @{}
$names = @(Get-ChildItem Env: | Where-Object {
    $_.Name -match '^(CMAKE.*|TRANSCRIBE_.*|GGML_.*|(?:(?:HOST|TARGET)_)?(?:CFLAGS.*|CXXFLAGS.*|CPPFLAGS.*|LDFLAGS.*|CC.*|CXX.*|CMAKE.*)|CL|_CL_|LINK|_LINK_|RUSTFLAGS|CARGO_ENCODED_RUSTFLAGS|RUSTC.*|CARGO_BUILD_RUST.*|CARGO_BUILD_TARGET|CARGO_TARGET_.*)$'
} | ForEach-Object { $_.Name })
$names += @("TRANSCRIBE_CMAKE_ARGS", "CMAKE_GENERATOR", "CMAKE_PREFIX_PATH", "RUSTFLAGS")
foreach ($name in ($names | Sort-Object -Unique)) {
    $environment[$name] = [Environment]::GetEnvironmentVariable($name, "Process")
    Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue
}
Push-Location $repoRoot
try {
    $patch = (Join-Path $repoRoot "src/puripuly_heart/asr_worker/cmake/transcribe-patches.cmake").Replace("\", "/")
    $patchHashes = (Get-FileHash -LiteralPath $patch, (Join-Path (Split-Path -Parent $patch) "funasr_language.h")).Hash
    $patchFingerprint = ($patchHashes -join ":").ToLowerInvariant()
    $env:TRANSCRIBE_CMAKE_ARGS = @(
        "-DTRANSCRIBE_USE_SYSTEM_BLAS=OFF"
        "-DTRANSCRIBE_USE_OPENMP=OFF"
        "-DCMAKE_SUPPRESS_REGENERATION=ON"
        "-DCMAKE_PROJECT_transcribe_INCLUDE=`"$patch`""
        "-DPURIPULY_TRANSCRIBE_PATCH_SHA256=$patchFingerprint"
        "-DPURIPULY_CLANG_CL=`"$clangPath`""
    ) -join " "
    $env:CMAKE_PREFIX_PATH = $env:VULKAN_SDK
    $env:RUSTFLAGS = "-C target-cpu=x86-64"
    if ($Test) {
        $profileName = "debug"
        $cargoCommand = @("test")
    } else {
        $profileName = "release"
        $cargoCommand = @("build", "--release", "--bin", "PuriPulyHeartASRWorker")
    }
    & cargo @cargoCommand --manifest-path src/puripuly_heart/asr_worker/Cargo.toml --locked --target x86_64-pc-windows-msvc --target-dir $TargetDir @CargoArguments
    if ($LASTEXITCODE -ne 0) { throw "ASR worker Cargo $($cargoCommand[0]) failed: $LASTEXITCODE" }
    $profileDir = Join-Path $TargetDir "x86_64-pc-windows-msvc\$profileName"
    $sources = Get-Content -LiteralPath (Join-Path $profileDir "asr-worker-runtime-sources.json") -Raw | ConvertFrom-Json
    if ($sources.schema_version -ne 1) { throw "Unsupported ASR runtime source inventory" }
    $files = [ordered]@{}
    if (-not $Test) { $files["PuriPulyHeartASRWorker.exe"] = Join-Path $profileDir "PuriPulyHeartASRWorker.exe" }
    foreach ($property in $sources.files.PSObject.Properties) {
        $source = [string]$property.Value
        if (-not (Test-Path -LiteralPath $source -PathType Leaf)) { throw "Missing current-build runtime: $source" }
        $files[$property.Name] = $source
    }
    foreach ($name in @("transcribe.dll", "ggml.dll", "ggml-base.dll", "ggml-vulkan.dll", "ggml-cpu-x64.dll")) {
        if (-not $files.Contains($name)) { throw "Missing required ASR runtime: $name" }
    }
    $actual = @(Get-ChildItem -LiteralPath $profileDir -Filter "*.dll" -File | ForEach-Object { $_.Name })
    $expected = @($sources.files.PSObject.Properties.Name)
    if (@(Compare-Object $actual $expected).Count -ne 0) { throw "Current-build runtime inventory differs from installed DLLs" }
    $linkManifest = Get-Content -LiteralPath $sources.link_manifest -Raw | ConvertFrom-Json
    if (-not $linkManifest.shared -or -not $linkManifest.backend_dl -or [string]::IsNullOrWhiteSpace($linkManifest.module_dir)) {
        throw "Current-build transcribe manifest does not describe dynamic shared backends"
    }
    if (@(Compare-Object @("cpu", "vulkan") @($linkManifest.backends)).Count -ne 0) {
        throw "ASR runtime must contain only CPU and Vulkan backends"
    }
    $prefix = Split-Path -Parent (Split-Path -Parent $sources.link_manifest)
    $abiHash = (Get-Content -Raw -LiteralPath (Join-Path $prefix "$($linkManifest.include_dir)\transcribe.abihash")).Trim()
    $installManifest = Join-Path $prefix "build\install_manifest.txt"
    $installedDlls = @(Get-Content -LiteralPath $installManifest | Where-Object {
        [IO.Path]::GetExtension($_) -eq ".dll"
    } | ForEach-Object { [IO.Path]::GetFileName($_) } | Sort-Object -Unique)
    if (@(Compare-Object $installedDlls $expected).Count -ne 0) {
        throw "ASR runtime inventory differs from the current CMake installation manifest"
    }
    if ($Test) { return }
    New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
    $oldInventory = Join-Path $OutputDir "asr-worker-runtime.json"
    if (Test-Path -LiteralPath $oldInventory) {
        $old = Get-Content -LiteralPath $oldInventory -Raw | ConvertFrom-Json
        foreach ($entry in $old.files) {
            if ([IO.Path]::GetFileName($entry.path) -ne $entry.path) { throw "Unsafe previous ASR inventory path" }
            Remove-Item -LiteralPath (Join-Path $OutputDir $entry.path) -Force -ErrorAction SilentlyContinue
        }
    }
    $inventory = @()
    foreach ($name in $files.Keys) {
        $source = $files[$name]
        $digest = (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash.ToLowerInvariant()
        $destination = Join-Path $OutputDir $name
        Copy-Item -LiteralPath $source -Destination $destination -Force
        if ((Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash.ToLowerInvariant() -ne $digest) {
            throw "ASR runtime copy hash mismatch: $name"
        }
        $inventory += @{ path = $name; sha256 = $digest }
    }
    $stagedNames = @(Get-ChildItem -LiteralPath $OutputDir -File | Where-Object {
        $_.Name -eq "PuriPulyHeartASRWorker.exe" -or $_.Name -eq "transcribe.dll" -or
        ($_.Name -like "ggml*.dll") -or $files.Contains($_.Name)
    } | ForEach-Object { $_.Name })
    if (@(Compare-Object $stagedNames @($files.Keys)).Count -ne 0) {
        throw "Staged ASR runtime contains stale or missing files"
    }
    $record = [ordered]@{
        schema_version = 1
        build_id = $buildId
        target_dir = $TargetDir
        cpu_selection = "upstream-cpuid"
        engine = [ordered]@{
            version = $linkManifest.version
            commit = $linkManifest.commit
            public_header_hash = $abiHash
            backends = $linkManifest.backends
        }
        files = $inventory
    }
    $record | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $oldInventory -Encoding utf8NoBOM
    Write-Host "ASR worker runtime staged from $TargetDir to $OutputDir"
} finally {
    Pop-Location
    foreach ($name in $environment.Keys) {
        if ($null -eq $environment[$name]) {
            Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue
        } else {
            [Environment]::SetEnvironmentVariable($name, $environment[$name], "Process")
        }
    }
}
