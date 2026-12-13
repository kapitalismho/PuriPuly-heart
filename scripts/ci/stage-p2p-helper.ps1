[CmdletBinding()]
param(
    [string]$RuntimeRoot = "build",
    [string]$CacheDir = "build\p2p-cache",
    [switch]$Verify
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
if ($PSVersionTable.PSVersion.Major -lt 7 -or -not $IsWindows -or
    [Runtime.InteropServices.RuntimeInformation]::OSArchitecture -ne "X64") {
    throw "The packaged P2P helper requires PowerShell 7 on Windows x64."
}

function Invoke-Node {
    param([string]$Executable, [string]$WorkingDirectory, [string[]]$Arguments, [int]$TimeoutSeconds = 15)

    $start = [Diagnostics.ProcessStartInfo]::new($Executable)
    $start.WorkingDirectory = $WorkingDirectory
    $start.UseShellExecute = $false
    $start.RedirectStandardOutput = $true
    $start.Environment.Clear()
    $start.Environment["SystemRoot"] = $env:SystemRoot
    $start.Environment["PATH"] = "$env:SystemRoot\System32"
    foreach ($argument in $Arguments) { $start.ArgumentList.Add($argument) }
    $process = [Diagnostics.Process]::Start($start)
    try {
        $output = $process.StandardOutput.ReadToEndAsync()
        if (-not $process.WaitForExit($TimeoutSeconds * 1000)) {
            $process.Kill($true)
            $process.WaitForExit()
            throw "Packaged Node timed out: $($Arguments[0])"
        }
        if ($process.ExitCode -ne 0) {
            throw "Packaged Node failed with exit code $($process.ExitCode): $($Arguments[0])"
        }
        return $output.GetAwaiter().GetResult().Trim()
    } finally {
        $process.Dispose()
    }
}

function Assert-Sha256 {
    param([string]$Path, [string]$Expected)

    $actual = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash
    if ($actual -ne $Expected) { throw "SHA256 mismatch for ${Path}: $actual (expected $Expected)." }
}

function Read-DependencyLock {
    param([string]$Root)

    $lock = Get-Content -LiteralPath (Join-Path $Root "package-lock.json") -Raw | ConvertFrom-Json -AsHashtable
    if ($lock.lockfileVersion -ne 3) { throw "P2P staging requires an npm v3 dependency lock." }
    foreach ($entry in $lock.packages.GetEnumerator()) {
        if ($entry.Key -eq "") { continue }
        if ($entry.Key -notmatch '^(node_modules/(?:@[\w.-]+/)?[\w.-]+)(?:/node_modules/(?:@[\w.-]+/)?[\w.-]+)*$' -or
            $entry.Key.Split("/") -contains ".." -or
            $entry.Value["resolved"] -notmatch '^https://registry\.npmjs\.org/[^?#]+\.tgz$' -or
            $entry.Value["integrity"] -notmatch '^sha512-[A-Za-z0-9+/]{86}==$') {
            throw "P2P dependency is not locked to an integrity-pinned npm tarball: $($entry.Key)"
        }
    }
    return $lock.packages
}

function Assert-PackagedHelper {
    param([string]$Root)

    $required = @(
        "node.exe", "helper.cjs", "package.json", "package-lock.json", "LICENSE.node.txt",
        "node_modules\udx-native\prebuilds\win32-x64\udx-native.node"
    ) + @($nativeNotices | ForEach-Object { "licenses\$_" })
    foreach ($relative in $required) {
        if (-not (Test-Path -LiteralPath (Join-Path $Root $relative) -PathType Leaf)) {
            throw "Packaged P2P helper is missing $relative."
        }
    }
    foreach ($entry in (Read-DependencyLock $Root).GetEnumerator()) {
        if ($entry.Key -eq "" -or $entry.Value["dev"]) { continue }
        $moduleRoot = Join-Path $Root $entry.Key
        $metadata = Join-Path $moduleRoot "package.json"
        if ($entry.Value["optional"] -and -not (Test-Path -LiteralPath $metadata -PathType Leaf)) { continue }
        $package = Get-Content -LiteralPath $metadata -Raw | ConvertFrom-Json
        if ($package.version -ne $entry.Value.version) { throw "Packaged dependency differs from lock: $($entry.Key)" }
        $license = Join-Path $Root "licenses\LICENSE.$($package.name.Replace('/', '+'))-$($package.version).txt"
        if (-not (Test-Path -LiteralPath $license -PathType Leaf) -and
            -not (Get-ChildItem -LiteralPath $moduleRoot -File | Where-Object Name -Match '^(LICENSE|LICENCE|COPYING)(\.|$)')) {
            throw "Packaged dependency is missing its license: $($entry.Key)"
        }
    }

    $node = Join-Path $Root "node.exe"
    Assert-Sha256 $node $nodeSha256
    [void](Invoke-Node $node $Root @("--check", "helper.cjs"))
    $identity = Invoke-Node $node $Root @(
        "--no-global-search-paths", "-e",
        "for (const name of ['hyperswarm', 'hyperdht', 'dht-rpc', 'udx-native']) require('./node_modules/' + name); console.log(process.version, process.platform, process.arch)"
    )
    if ($identity -ne "$nodeVersion win32 x64") { throw "Unexpected P2P runtime identity: $identity" }
    Write-Host "Verified packaged P2P helper: $identity"
}

$nodeVersion = "v24.23.0"
$archiveRoot = "node-$nodeVersion-win-x64"
$archiveName = "$archiveRoot.zip"
$archiveSha256 = "7f8cb5585b380e593928948c25f94dedea987f5f5a8d51fbbf3b2a1511cc8772"
$nodeSha256 = "1a86b01b32f129527aaf4226c334a8f75a0d318fd021c9f05112f3b8bac08c25"
$nativeNotices = @("LICENSE.libsodium.txt", "NOTICE.holepunch.txt")
$repoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$source = Join-Path $repoRoot "native\p2p"
$RuntimeRoot = [IO.Path]::GetFullPath($RuntimeRoot, $repoRoot)
$destination = Join-Path $RuntimeRoot "p2p"
if ($Verify) {
    Assert-PackagedHelper $destination
    return
}
if ($destination -eq $source -or ((Test-Path -LiteralPath $destination) -and
    -not (Test-Path -LiteralPath (Join-Path $destination "node.exe") -PathType Leaf))) {
    throw "Refusing to replace a non-staged P2P directory: $destination"
}
[void](Read-DependencyLock $source)
$CacheDir = [IO.Path]::GetFullPath($CacheDir, $repoRoot)
New-Item -ItemType Directory -Path $CacheDir, $RuntimeRoot -Force | Out-Null
$id = [Guid]::NewGuid().ToString("N")
$archive = Join-Path $CacheDir $archiveName
$download = "$archive.$id.partial"
$work = Join-Path $RuntimeRoot ".p2p-$id"
$staged = Join-Path $work "payload"
try {
    if (-not (Test-Path -LiteralPath $archive -PathType Leaf)) {
        Invoke-WebRequest "https://nodejs.org/dist/$nodeVersion/$archiveName" -OutFile $download -TimeoutSec 60
        Assert-Sha256 $download $archiveSha256
        [IO.File]::Move($download, $archive, $true)
    } else {
        Assert-Sha256 $archive $archiveSha256
    }
    New-Item -ItemType Directory -Path $staged | Out-Null
    [IO.Compression.ZipFile]::ExtractToDirectory($archive, $work)
    $nodeInput = Join-Path $work $archiveRoot
    $inputExe = Join-Path $nodeInput "node.exe"
    Assert-Sha256 $inputExe $nodeSha256
    foreach ($name in @("helper.cjs", "package.json", "package-lock.json")) {
        Copy-Item -LiteralPath (Join-Path $source $name) -Destination $staged
    }
    Move-Item -LiteralPath (Join-Path $nodeInput "LICENSE") -Destination (Join-Path $staged "LICENSE.node.txt")
    Copy-Item -LiteralPath (Join-Path $repoRoot "third_party\p2p") -Destination (Join-Path $staged "licenses") -Recurse
    Write-Host (Invoke-Node $inputExe $staged @(
        (Join-Path $nodeInput "node_modules\npm\bin\npm-cli.js"), "ci",
        "--omit=dev", "--include=optional", "--os=win32", "--cpu=x64", "--ignore-scripts", "--no-bin-links",
        "--no-audit", "--no-fund", "--no-update-notifier", "--registry=https://registry.npmjs.org/",
        "--userconfig=$(Join-Path $work 'user.npmrc')", "--globalconfig=$(Join-Path $work 'global.npmrc')",
        "--cache=$(Join-Path $CacheDir 'npm')"
    ) -TimeoutSeconds 90)
    $modules = Join-Path $staged "node_modules"
    foreach ($prebuilds in Get-ChildItem -LiteralPath $modules -Recurse -Directory -Filter "prebuilds") {
        Get-ChildItem -LiteralPath $prebuilds.FullName -Directory | Where-Object Name -NE "win32-x64" |
            Remove-Item -Recurse -Force
        Get-ChildItem -LiteralPath $prebuilds.FullName -Recurse -Filter "*.bare" -File | Remove-Item -Force
    }
    Remove-Item -LiteralPath (Join-Path $modules ".package-lock.json") -Force
    Move-Item -LiteralPath $inputExe -Destination $staged
    Assert-PackagedHelper $staged
    if (Test-Path -LiteralPath $destination) { Remove-Item -LiteralPath $destination -Recurse -Force }
    Move-Item -LiteralPath $staged -Destination $destination
    $size = (Get-ChildItem -LiteralPath $destination -File -Recurse -Force | Measure-Object -Property Length -Sum).Sum
    Write-Host "Staged packaged P2P helper: $destination ($size bytes)"
} finally {
    if (Test-Path -LiteralPath $work) { Remove-Item -LiteralPath $work -Recurse -Force }
    if (Test-Path -LiteralPath $download) { Remove-Item -LiteralPath $download -Force }
}
