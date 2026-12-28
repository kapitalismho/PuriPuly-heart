[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$ToolPython,

    [Parameter()]
    [string]$PinnedInputRoot = "build\native-inputs",

    [Parameter()]
    [string]$InnoSetupVersion = "7.1.1",

    [Parameter()]
    [string]$InnoSetupCompiler = "",

    [Parameter()]
    [string]$BuildRoot = "C:\d177\native-integration\release\build",

    [Parameter()]
    [string]$OutputDir = "C:\d177\native-integration\release\dist",

    [Parameter()]
    [string]$InstallerOutputDir = "installer_output\native",

    [Parameter()]
    [switch]$SkipNativeBuild,

    [Parameter()]
    [switch]$VerifyInstallerLifecycle,

    [Parameter()]
    [string]$InstallerSmokeRoot = "",

    [Parameter()]
    [string]$InstallerSmokeInstallDir = "",

    [Parameter()]
    [string]$InstallerSmokeAppId = ""
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
if ($PSVersionTable.PSVersion.Major -lt 7 -or [System.Environment]::OSVersion.Platform -ne "Win32NT") {
    throw "Native releases require PowerShell 7 on Windows x64."
}

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [Parameter()][string[]]$ArgumentList = @(),
        [Parameter()][string]$WorkingDirectory = $repoRoot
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

function Invoke-ReleaseTool {
    param(
        [Parameter(Mandatory = $true)][string]$Module,
        [Parameter()][string[]]$ArgumentList = @()
    )
    Invoke-Checked -FilePath $ToolPython -ArgumentList (@("-m", "scripts.release.$Module") + $ArgumentList)
}

function Copy-Tree {
    param(
        [Parameter(Mandatory = $true)][string]$Source,
        [Parameter(Mandatory = $true)][string]$Destination
    )
    New-Item -ItemType Directory -Path $Destination -Force | Out-Null
    Copy-Item -Path (Join-Path $Source "*") -Destination $Destination -Recurse -Force
}

function Resolve-RepoPath {
    param([Parameter(Mandatory = $true)][string]$Path)
    if ([System.IO.Path]::IsPathRooted($Path)) {
        return [System.IO.Path]::GetFullPath($Path)
    }
    return [System.IO.Path]::GetFullPath((Join-Path $repoRoot $Path))
}

function New-IsolatedStartInfo {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [Parameter(Mandatory = $true)][AllowEmptyCollection()][string[]]$ArgumentList,
        [Parameter(Mandatory = $true)][string]$StateRoot
    )
    $profile = Join-Path $StateRoot "profile"
    foreach ($directory in @($profile, "$profile\localappdata", "$profile\appdata")) {
        New-Item -ItemType Directory -Path $directory -Force | Out-Null
    }
    $startInfo = [System.Diagnostics.ProcessStartInfo]::new()
    $startInfo.FileName = $FilePath
    $startInfo.WorkingDirectory = $StateRoot
    $startInfo.UseShellExecute = $false
    $startInfo.Environment.Clear()
    foreach ($name in @("SystemRoot", "WINDIR", "COMSPEC", "ProgramFiles", "ProgramFiles(x86)")) {
        $value = [Environment]::GetEnvironmentVariable($name)
        if ($value) { $startInfo.Environment[$name] = $value }
    }
    $startInfo.Environment["PATH"] = "$env:SystemRoot\System32"
    $startInfo.Environment["HOME"] = $profile
    $startInfo.Environment["USERPROFILE"] = $profile
    $startInfo.Environment["APPDATA"] = "$profile\appdata"
    $startInfo.Environment["LOCALAPPDATA"] = "$profile\localappdata"
    $startInfo.Environment["TEMP"] = $profile
    $startInfo.Environment["TMP"] = $profile
    $startInfo.Environment["PURIPULY_HEART_SECRETS_PASSPHRASE"] = "native-release-check"
    foreach ($name in @("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")) {
        $startInfo.Environment[$name] = "http://127.0.0.1:9"
    }
    $startInfo.Environment["NO_PROXY"] = "127.0.0.1,localhost"
    foreach ($argument in $ArgumentList) { $startInfo.ArgumentList.Add($argument) }
    return $startInfo
}

function Invoke-IsolatedProcess {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [Parameter(Mandatory = $true)][string[]]$ArgumentList,
        [Parameter(Mandatory = $true)][string]$StateRoot,
        [Parameter()][switch]$AllowFailure,
        [Parameter()][int]$TimeoutSeconds = 30
    )
    $startInfo = New-IsolatedStartInfo -FilePath $FilePath -ArgumentList $ArgumentList -StateRoot $StateRoot
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true
    $startInfo.StandardOutputEncoding = [System.Text.Encoding]::UTF8
    $startInfo.StandardErrorEncoding = [System.Text.Encoding]::UTF8
    $timer = [System.Diagnostics.Stopwatch]::StartNew()
    Write-Host "Starting isolated process: $FilePath $($ArgumentList -join ' ')"
    $process = [System.Diagnostics.Process]::Start($startInfo)
    try {
        $stdout = $process.StandardOutput.ReadToEndAsync()
        $stderr = $process.StandardError.ReadToEndAsync()
        if (-not $process.WaitForExit($TimeoutSeconds * 1000)) {
            $process.Kill($true)
            $process.WaitForExit()
            throw "Isolated process timed out after $TimeoutSeconds seconds: $FilePath $($ArgumentList -join ' ')"
        }
        $result = [pscustomobject]@{
            ExitCode = $process.ExitCode
            Output = $stdout.GetAwaiter().GetResult().Trim()
            Errors = $stderr.GetAwaiter().GetResult().Trim()
        }
        if ($result.ExitCode -ne 0 -and -not $AllowFailure) {
            throw "Isolated process failed: exit $($result.ExitCode)`n$($result.Output)`n$($result.Errors)"
        }
        return $result
    } finally {
        $process.Dispose()
        $timer.Stop()
        Write-Host ("Ended after {0:F3}s: {1}" -f $timer.Elapsed.TotalSeconds, $FilePath)
    }
}

function Invoke-Headless {
    param(
        [Parameter(Mandatory = $true)][string[]]$ArgumentList,
        [Parameter()][string]$RuntimeRoot = $OutputDir,
        [Parameter()][string]$StateRoot = $smokeRoot
    )
    $result = Invoke-IsolatedProcess -FilePath (Join-Path $RuntimeRoot $layout.core_executable) `
        -ArgumentList $ArgumentList -StateRoot $StateRoot
    if ($result.Errors) { Write-Host $result.Errors }
    return $result.Output
}

function Assert-NativeWindowStartup {
    param(
        [Parameter(Mandatory = $true)][string]$RuntimeRoot,
        [Parameter(Mandatory = $true)][string]$StateRoot,
        [Parameter(Mandatory = $true)][string]$Label
    )
    $config = Join-Path $StateRoot "window-startup\settings.json"
    New-Item -ItemType Directory -Path (Split-Path -Parent $config) -Force | Out-Null
    [void](Invoke-Headless -RuntimeRoot $RuntimeRoot -StateRoot $StateRoot `
        -ArgumentList @("--config", $config, "installer-telemetry-preference", "disable"))
    $settings = Get-Content -LiteralPath $config -Raw -Encoding utf8 | ConvertFrom-Json
    $settings.intent.secrets.backend = "encrypted_file"
    $settings | ConvertTo-Json -Depth 100 | Set-Content -LiteralPath $config -Encoding utf8NoBOM
    $status = @{
        FilePath = Join-Path $RuntimeRoot $layout.console_executable
        ArgumentList = @("--config", $config, "app", "status")
        StateRoot = $StateRoot
        AllowFailure = $true
    }
    $startInfo = New-IsolatedStartInfo -FilePath (Join-Path $RuntimeRoot $layout.window_executable) `
        -ArgumentList @("--config", $config) -StateRoot $StateRoot
    $window = [System.Diagnostics.Process]::Start($startInfo)
    try {
        $deadline = [DateTime]::UtcNow.AddSeconds(60)
        while ($true) {
            Start-Sleep -Milliseconds 250
            $window.Refresh()
            if ($window.HasExited) { throw "$Label window exited during startup: $($window.ExitCode)" }
            if ($window.MainWindowHandle -ne 0 -and (Invoke-IsolatedProcess @status).ExitCode -eq 0) { break }
            if ([DateTime]::UtcNow -gt $deadline) { throw "$Label window did not start its core." }
        }
        [void]$window.CloseMainWindow()
        if (-not $window.WaitForExit(15000) -or $window.ExitCode -ne 0) { throw "$Label window did not close." }
        if ((Invoke-IsolatedProcess @status).ExitCode -eq 0) { throw "$Label window left its core running." }
    } finally {
        if (-not $window.HasExited) {
            $window.Kill($true)
            $window.WaitForExit()
        }
        $window.Dispose()
        Remove-Item -LiteralPath (Split-Path -Parent $config) -Recurse -Force -ErrorAction SilentlyContinue
    }
}

function Assert-NativeInstalledRuntime {
    param(
        [Parameter(Mandatory = $true)][string]$RuntimeRoot,
        [Parameter(Mandatory = $true)][string]$StateRoot,
        [Parameter(Mandatory = $true)][string]$Label
    )
    $version = Invoke-Headless -RuntimeRoot $RuntimeRoot -StateRoot $StateRoot -ArgumentList @("--version")
    if ($version -ne $appVersion) { throw "$Label runtime version mismatch: $version" }
    Assert-NativeWindowStartup -RuntimeRoot $RuntimeRoot -StateRoot $StateRoot -Label $Label
    [void](Invoke-IsolatedProcess -FilePath (Join-Path $RuntimeRoot $layout.voice_input_executable) `
        -ArgumentList @("--help") -StateRoot $StateRoot)
    foreach ($key in @("overlay_executable", "asr_worker_executable", "kanaria_worker_executable", "tinyasr_worker_executable")) {
        $worker = Invoke-IsolatedProcess -FilePath (Join-Path $RuntimeRoot $layout.$key) `
            -ArgumentList @("--version") -StateRoot $StateRoot
        if ($worker.Output -ne $appVersion) { throw "$Label version mismatch: $($layout.$key) $($worker.Output)" }
    }
    $ort = Invoke-IsolatedProcess -FilePath (Join-Path $RuntimeRoot $layout.kanaria_worker_executable) `
        -ArgumentList @("--check-ort", (Join-Path $RuntimeRoot $layout.kanaria_ort_dll)) -StateRoot $StateRoot
    if ($ort.Output -ne $kanariaOrtVersion) { throw "$Label Kanaria ONNX Runtime version mismatch: $($ort.Output)" }
    & (Join-Path $PSScriptRoot "stage-p2p-helper.ps1") -RuntimeRoot $RuntimeRoot -Verify
}

function Remove-InstallerLifecycleInstallations {
    param(
        [Parameter(Mandatory = $true)][Guid]$Identity,
        [Parameter(Mandatory = $true)][AllowEmptyCollection()][string[]]$KnownTargets,
        [Parameter(Mandatory = $true)][string]$DefaultDirectoryName,
        [Parameter(Mandatory = $true)][string]$ExpectedHostSha256,
        [Parameter(Mandatory = $true)][string]$StateRoot,
        [Parameter(Mandatory = $true)][string]$WorkspaceRoot
    )
    if ($Identity -eq [Guid]"A1B2C3D4-E5F6-7890-ABCD-EF1234567890" -or
        $DefaultDirectoryName -notmatch '^PuriPuly-native-smoke-[0-9a-f]{32}$' -or
        $ExpectedHostSha256 -notmatch '^[0-9a-fA-F]{64}$') {
        throw "Installer lifecycle cleanup requires its unique alternate identity and candidate hash."
    }
    $registration = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\{$Identity}_is1"
    $targets = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    foreach ($path in $KnownTargets) { [void]$targets.Add([IO.Path]::GetFullPath($path).TrimEnd('\')) }
    $results = [Collections.Generic.List[object]]::new()
    if (Test-Path -LiteralPath $registration) {
        try {
            $registered = [IO.Path]::GetFullPath(
                (Get-ItemProperty -LiteralPath $registration -Name InstallLocation -ErrorAction Stop).InstallLocation
            ).TrimEnd('\')
            if (-not $targets.Contains($registered) -and [IO.Path]::GetFileName($registered) -ne $DefaultDirectoryName) {
                throw "Alternate AppId installation is outside the current run's exact owned targets."
            }
            [void]$targets.Add($registered)
        } catch {
            $results.Add(@{ target = $registration; disposition = "failed"; error = $_.Exception.Message })
        }
    }
    foreach ($target in $targets) {
        try {
            if ([IO.Path]::GetFileName($target) -eq "PuriPulyHeart" -or $target -eq [IO.Path]::GetPathRoot($target) -or
                $target -eq $WorkspaceRoot -or $target.StartsWith("$WorkspaceRoot\", [StringComparison]::OrdinalIgnoreCase) -or
                $WorkspaceRoot.StartsWith("$target\", [StringComparison]::OrdinalIgnoreCase)) {
                throw "Refusing installer lifecycle cleanup at or across the checkout."
            }
            $ancestor = [IO.DirectoryInfo]::new($target)
            while ($null -ne $ancestor) {
                if ($ancestor.Exists -and ($ancestor.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
                    throw "Refusing installer lifecycle cleanup through a reparse point."
                }
                $ancestor = $ancestor.Parent
            }
            $uninstaller = Join-Path $target "unins000.exe"
            $hostPath = Join-Path $target "PuriPulyHeart.exe"
            if (-not (Test-Path -LiteralPath $uninstaller -PathType Leaf)) {
                if (Test-Path -LiteralPath $hostPath) { throw "Owned payload has no uninstaller; retained for explicit recovery." }
                $results.Add(@{ target = $target; disposition = "absent"; error = $null })
                continue
            }
            if (-not (Test-Path -LiteralPath $hostPath -PathType Leaf) -or
                (Get-FileHash -LiteralPath $hostPath -Algorithm SHA256).Hash -ne $ExpectedHostSha256) {
                throw "Refusing lifecycle uninstaller for an unrecognized installed candidate."
            }
            [void](Invoke-IsolatedProcess -FilePath $uninstaller `
                -ArgumentList @("/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART") -StateRoot $StateRoot -TimeoutSeconds 180)
            $deadline = [DateTime]::UtcNow.AddSeconds(15)
            while ((Test-Path -LiteralPath $uninstaller) -and [DateTime]::UtcNow -lt $deadline) { Start-Sleep -Milliseconds 100 }
            if ((Test-Path -LiteralPath $uninstaller) -or (Test-Path -LiteralPath $hostPath)) {
                throw "Owned uninstaller left its executable payload."
            }
            $results.Add(@{ target = $target; disposition = "uninstalled"; error = $null })
        } catch {
            $results.Add(@{ target = $target; disposition = "failed"; error = $_.Exception.Message })
        }
    }
    if (Test-Path -LiteralPath $registration) {
        $results.Add(@{ target = $registration; disposition = "failed"; error = "Alternate AppId registration remains; no registry deletion attempted." })
    }
    return $results.ToArray()
}

function Invoke-InstallerLifecycle {
    $runId = [Guid]::NewGuid().ToString("N")
    $state = if ($InstallerSmokeRoot) { Resolve-RepoPath $InstallerSmokeRoot } else { Join-Path ([IO.Path]::GetTempPath()) "PuriPuly-native-lifecycle-$runId" }
    $install = if ($InstallerSmokeInstallDir) { Resolve-RepoPath $InstallerSmokeInstallDir } else {
        Join-Path ([Environment]::GetFolderPath("LocalApplicationData")) "Programs\PuriPuly-native-lifecycle-$runId"
    }
    $identity = if ($InstallerSmokeAppId) { [Guid]::Parse($InstallerSmokeAppId.Trim("{}")) } else { [Guid]::NewGuid() }
    if ($identity -eq [Guid]"A1B2C3D4-E5F6-7890-ABCD-EF1234567890") {
        throw "Installer lifecycle requires a non-production AppId."
    }
    $child = "puripuly-heart-native-smoke-$runId"
    $appId = "{{$($identity.ToString().ToUpperInvariant())}"
    $registration = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\{$identity}_is1"
    foreach ($path in @($state, $install)) {
        if (Test-Path -LiteralPath $path) { throw "Installer lifecycle refuses preexisting occupancy: $path" }
        if ($path.StartsWith("$repoRoot\", [StringComparison]::OrdinalIgnoreCase) -or $path -eq $repoRoot) {
            throw "Installer lifecycle must remain outside the checkout."
        }
    }
    if ($install -eq $state -or $install.StartsWith("$state\", [StringComparison]::OrdinalIgnoreCase) -or $state.StartsWith("$install\", [StringComparison]::OrdinalIgnoreCase)) {
        throw "Installer lifecycle install and state roots must be disjoint."
    }
    if (Test-Path -LiteralPath $registration) { throw "Installer lifecycle refuses an occupied AppId." }
    New-Item -ItemType Directory -Path $state | Out-Null
    $data = Join-Path $state "profile\localappdata\$child"
    $config = Join-Path $data "settings.json"
    $protectedRoot = Join-Path $state "profile\localappdata\puripuly-heart"
    New-Item -ItemType Directory -Path $protectedRoot -Force | Out-Null
    $sentinel = Join-Path $protectedRoot "synthetic-production.sentinel"
    [IO.File]::WriteAllText($sentinel, $runId)
    $smokeInstaller = Join-Path $state "PuriPulyHeart-Setup-$appVersion.exe"
    $uninstaller = Join-Path $install "unins000.exe"
    $defaultDirectoryName = "PuriPuly-native-smoke-$runId"
    $checkoutTarget = Join-Path $state "synthetic-checkout"
    $temporaryTarget = Join-Path $state "profile\unsafe-install"
    New-Item -ItemType Directory -Path $checkoutTarget | Out-Null
    [IO.File]::WriteAllText((Join-Path $checkoutTarget "pyproject.toml"), "[project]")
    $attemptedTargets = [Collections.Generic.List[string]]::new()
    $expectedHostHash = (Get-FileHash -LiteralPath (Join-Path $OutputDir "PuriPulyHeart.exe") -Algorithm SHA256).Hash
    $primaryFailure = $null
    $cleanupResults = @()
    $lifecyclePassed = $false
    try {
        Invoke-Checked -FilePath $iscc -ArgumentList @(
            "/DMyAppId=$appId", "/DMyAppDataDirName=$child",
            "/DMyAppGroupName=PuriPuly-native-smoke-$runId",
            "/DMyAppDirName=$defaultDirectoryName",
            "/DInstallerSmokeAppDataRoot=$($data.Replace('\', '/'))",
            "/DSkipLocalSttProvisioning=1", "/DSkipPhotoModelProvisioning=1", "/DMyPackagedAppDir=$OutputDir",
            "/DNativeCleanupPlan=$cleanupPlan", "/DLocalASRModelsInclude=$asrModelsInclude", "/O$state", (Join-Path $repoRoot "installer.iss")
        )
        $negativeCases = @(
            @{ name = "checkout"; directory = $checkoutTarget; marker = "Installer smoke build refused an install directory inside a repository checkout" },
            @{ name = "temporary"; directory = $temporaryTarget; marker = "Installer smoke build refused an install directory inside a temporary directory" },
            @{ name = "default"; directory = $null; marker = "Installer smoke build refused the production default install directory" }
        )
        foreach ($case in $negativeCases) {
            $rejectionLog = Join-Path $state "rejected-$($case.name).log"
            $arguments = @("/CURRENTUSER", "/VERYSILENT", "/SUPPRESSMSGBOXES", "/LOG=$rejectionLog")
            if ($case.directory) {
                $attemptedTargets.Add($case.directory)
                $arguments += "/DIR=$($case.directory)"
            }
            $rejection = Invoke-IsolatedProcess -FilePath $smokeInstaller `
                -ArgumentList $arguments -StateRoot $state -AllowFailure -TimeoutSeconds 180
            $rejectionText = Get-Content -LiteralPath $rejectionLog -Raw
            if ($rejection.ExitCode -eq 0 -or $rejectionText -notmatch [regex]::Escape($case.marker)) {
                throw "Installer did not reject the $($case.name) smoke target at its safety boundary."
            }
        }
        $manifest = Get-Content -LiteralPath (Join-Path $OutputDir "native-artifact-manifest.json") -Raw -Encoding utf8 | ConvertFrom-Json
        $repairPaths = @(
            "openvr_api.dll", "onnxruntime.dll", "app\puripuly_heart\data\fonts\NotoSansCJK-Medium.ttc",
            "app\puripuly_heart\data\THIRD_PARTY_NOTICES.txt", "p2p\helper.cjs",
            "p2p\node_modules\udx-native\prebuilds\win32-x64\udx-native.node"
        )
        foreach ($phase in @("installed", "reinstalled")) {
            $log = Join-Path $state "$phase.log"
            if (-not $attemptedTargets.Contains($install)) { $attemptedTargets.Add($install) }
            [void](Invoke-IsolatedProcess -FilePath $smokeInstaller `
                -ArgumentList @("/CURRENTUSER", "/VERYSILENT", "/SUPPRESSMSGBOXES", "/DIR=$install", "/LOG=$log") -StateRoot $state -TimeoutSeconds 180)
            if (-not (Test-Path -LiteralPath $registration)) { throw "Installer did not register the isolated AppId." }
            $logText = Get-Content -LiteralPath $log -Raw
            if ($logText -notmatch [regex]::Escape("Local STT provisioning skipped for isolated installer smoke.") -or
                $logText -match "Local STT provisioning (failed|completed successfully)") {
                throw "Installer lifecycle did not preserve the controlled no-network provisioning boundary."
            }
            foreach ($record in $manifest.inventory) {
                $path = Join-Path $install $record.path
                if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
                    throw "$phase native payload missing: $($record.path)"
                }
                if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $record.sha256) {
                    throw "$phase native payload differs from the artifact: $($record.path)"
                }
            }
            $expected = @($manifest.inventory.path) + @("native-artifact-manifest.json", "unins000.dat", "unins000.exe")
            $present = @(Get-ChildItem -LiteralPath $install -Recurse -File -Force | ForEach-Object {
                [IO.Path]::GetRelativePath($install, $_.FullName).Replace('\', '/')
            })
            $difference = @(Compare-Object $expected $present | ForEach-Object { "$($_.SideIndicator) $($_.InputObject)" })
            if ($difference.Count -ne 0) { throw "$phase files differ from the artifact: $($difference -join ', ')" }
            if ($logText -notmatch "Native legacy cleanup: Removed legacy files: \d+; preserved inaccessible or changed paths: 0\.") {
                throw "$phase cleanup did not complete."
            }
            $settings = Get-Content -LiteralPath $config -Raw -Encoding utf8 | ConvertFrom-Json
            if ($phase -eq "installed") {
                if ($settings.intent.telemetry.enabled -ne $true) { throw "Fresh silent install did not persist telemetry ON." }
            } elseif ($settings.intent.telemetry.enabled -ne $false -or $null -ne $settings.state.telemetry.anonymous_id -or
                $settings.intent.ui.locale -ne "ja" -or [IO.File]::ReadAllText("$data\custom-prompt.md") -ne $runId -or
                [IO.File]::ReadAllText("$data\synthetic-keys.json") -ne $runId) {
                throw "Reinstall failed to preserve telemetry opt-out and unrelated settings/user content."
            }
            Assert-NativeInstalledRuntime -RuntimeRoot $install -StateRoot $state -Label $phase
            if ($phase -eq "installed") {
                $settings.intent.ui.locale = "ja"
                $settings | ConvertTo-Json -Depth 100 | Set-Content -LiteralPath $config -Encoding utf8NoBOM
                [IO.File]::WriteAllText("$data\custom-prompt.md", $runId)
                [IO.File]::WriteAllText("$data\synthetic-keys.json", $runId)
                [void](Invoke-Headless -RuntimeRoot $install -StateRoot $state -ArgumentList @("--config", $config, "installer-telemetry-preference", "disable"))
                $disabled = Get-Content -LiteralPath $config -Raw -Encoding utf8 | ConvertFrom-Json
                if ($disabled.intent.telemetry.enabled -ne $false -or $null -ne $disabled.state.telemetry.anonymous_id) {
                    throw "Telemetry OFF seed failed to clear identity."
                }
                foreach ($relative in $repairPaths) {
                    $path = Join-Path $install $relative
                    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Repair target missing: $relative" }
                    [IO.File]::WriteAllText($path, "synthetic replacement $runId")
                }
            }
        }
        [void](Invoke-IsolatedProcess -FilePath $uninstaller -ArgumentList @("/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART") -StateRoot $state -TimeoutSeconds 180)
        $deadline = [DateTime]::UtcNow.AddSeconds(15)
        while ((Test-Path -LiteralPath $uninstaller) -and [DateTime]::UtcNow -lt $deadline) { Start-Sleep -Milliseconds 100 }
        if ((Test-Path -LiteralPath $install) -or (Test-Path -LiteralPath $data) -or (Test-Path -LiteralPath $registration)) {
            throw "Isolated uninstall left its install, data, or AppId namespace."
        }
        if ([IO.File]::ReadAllText($sentinel) -ne $runId) { throw "Isolated lifecycle changed the protected synthetic production namespace." }
        $lifecyclePassed = $true
    } catch {
        $primaryFailure = $_
    } finally {
        $cleanupResults = @(Remove-InstallerLifecycleInstallations -Identity $identity `
            -KnownTargets @($attemptedTargets) -DefaultDirectoryName $defaultDirectoryName `
            -ExpectedHostSha256 $expectedHostHash -StateRoot $state -WorkspaceRoot $repoRoot)
        $cleanupErrors = @($cleanupResults | Where-Object { $_.disposition -eq "failed" })
        @{
            passed = $lifecyclePassed -and $cleanupErrors.Count -eq 0; app_id = $identity.ToString();
            install_root = $install; data_root = $data; protected_namespace = $protectedRoot; state_root = $state;
            model_provisioning = "skipped"; gui_presentation = "not_observed";
            attempted_targets = @($attemptedTargets); cleanup = $cleanupResults;
            default_directory_name = $defaultDirectoryName; default_target_selector = "Inno DefaultDirName without /DIR";
            primary_failure = if ($primaryFailure) { $primaryFailure.Exception.Message } else { $null }
        } | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $evidenceRoot "installer-lifecycle.json") -Encoding utf8
        Get-ChildItem -LiteralPath $state -Filter "*.log" -File | Copy-Item -Destination $evidenceRoot -Force
        if ($lifecyclePassed -and $cleanupErrors.Count -eq 0) {
            Remove-Item -LiteralPath $state -Recurse -Force
        } else {
            Write-Warning "Installer lifecycle failed; isolated state and logs retained at $state"
        }
    }
    if ($primaryFailure) { throw $primaryFailure }
    if ($cleanupErrors.Count -ne 0) { throw "Installer lifecycle owned cleanup failed; inspect installer-lifecycle.json." }
}

$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$ToolPython = Resolve-RepoPath $ToolPython
$PinnedInputRoot = Resolve-RepoPath $PinnedInputRoot
$BuildRoot = Resolve-RepoPath $BuildRoot
$OutputDir = Resolve-RepoPath $OutputDir
$InstallerOutputDir = Resolve-RepoPath $InstallerOutputDir
$buildArea = "C:\d177\native-integration\"
foreach ($path in @($BuildRoot, $OutputDir)) {
    if (-not $path.StartsWith($buildArea, [StringComparison]::OrdinalIgnoreCase)) {
        throw "BuildRoot and OutputDir must be below ${buildArea}: $path"
    }
}
if ([string]::IsNullOrWhiteSpace($InnoSetupCompiler)) {
    $iscc = @(
        (Join-Path $env:ProgramFiles "Inno Setup 7\ISCC.exe"),
        (Join-Path ${env:ProgramFiles(x86)} "Inno Setup 7\ISCC.exe")
    ) | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
} else {
    $iscc = Resolve-RepoPath $InnoSetupCompiler
}
if ([string]::IsNullOrWhiteSpace($iscc) -or -not (Test-Path -LiteralPath $iscc -PathType Leaf)) {
    throw "ISCC.exe not found: $iscc. Install Inno Setup $InnoSetupVersion or pass -InnoSetupCompiler."
}
$compilerProbe = @"
[Setup]
AppName=PuriPuly compiler identity
AppVersion=1
DefaultDirName={tmp}\PuriPulyCompilerIdentity
Uninstallable=no
Output=no
"@ | & $iscc "/O-" "-" | Out-String
$versionMatch = [regex]::Match($compilerProbe, 'Compiler engine version: Inno Setup (\d+\.\d+\.\d+)')
if ($LASTEXITCODE -ne 0 -or -not $versionMatch.Success) {
    throw "Could not read the Inno Setup compiler engine version."
}
$currentInnoVersion = $versionMatch.Groups[1].Value
if ($currentInnoVersion -ne $InnoSetupVersion) {
    throw "Inno Setup version mismatch: expected $InnoSetupVersion, found $currentInnoVersion"
}

function Build-Installation {
    $clientRoot = Join-Path $repoRoot "src\puripuly_heart\client"
    $flutterSdkRoot = Join-Path $BuildRoot "flutter\$($upstream.versions.flutter)"
    $flutterCommand = Join-Path $flutterSdkRoot "bin\flutter.bat"
    $llamaRoot = Join-Path $BuildRoot (Split-Path -Leaf $layout.llama_runtime_root)
    $cargoCommand = (Get-Command cargo -ErrorAction Stop).Source

    foreach ($path in @($OutputDir, $evidenceRoot, $llamaRoot)) {
        if (Test-Path -LiteralPath $path) { Remove-Item -LiteralPath $path -Recurse -Force }
    }
    New-Item -ItemType Directory -Path $OutputDir, $evidenceRoot -Force | Out-Null

    if (-not (Test-Path -LiteralPath $flutterSdkRoot -PathType Container)) {
        $unpack = Join-Path $BuildRoot "flutter-unpack"
        if (Test-Path -LiteralPath $unpack) { Remove-Item -LiteralPath $unpack -Recurse -Force }
        Expand-Archive -LiteralPath (Join-Path $PinnedInputRoot "flutter_windows_$($upstream.versions.flutter)-stable.zip") -DestinationPath $unpack
        New-Item -ItemType Directory -Path (Split-Path -Parent $flutterSdkRoot) -Force | Out-Null
        Move-Item -LiteralPath (Join-Path $unpack "flutter") -Destination $flutterSdkRoot
        Remove-Item -LiteralPath $unpack -Recurse -Force
    }
    $flutterVersionOutput = (& $flutterCommand --version --machine | Out-String)
    $flutterVersion = $flutterVersionOutput.Substring($flutterVersionOutput.IndexOf("{")) | ConvertFrom-Json
    if ($flutterVersion.frameworkVersion -ne $upstream.versions.flutter -or
        $flutterVersion.frameworkRevision -ne $upstream.versions.flutter_framework_revision -or
        $flutterVersion.dartSdkVersion -ne $upstream.versions.dart) {
        throw "Pinned Flutter/Dart identity mismatch"
    }
    Invoke-Checked -FilePath $flutterCommand -ArgumentList @("pub", "get", "--enforce-lockfile") -WorkingDirectory $clientRoot
    $clientBuild = Join-Path $clientRoot "build\windows"
    if (Test-Path -LiteralPath $clientBuild) { Remove-Item -LiteralPath $clientBuild -Recurse -Force }
    Invoke-Checked -FilePath $flutterCommand -ArgumentList @(
        "build", "windows", "--release", "--no-pub", "--build-name", $appVersion, "--build-number", "0"
    ) -WorkingDirectory $clientRoot
    Copy-Tree -Source (Join-Path $clientBuild "x64\runner\Release") -Destination $OutputDir

    $coreTarget = Join-Path $BuildRoot "core"
    Invoke-Checked -FilePath $cargoCommand -ArgumentList @(
        "build", "--manifest-path", "src/puripuly_heart/core/Cargo.toml", "--locked", "--release",
        "--package", "puripuly-heart-core", "--bins", "--target-dir", $coreTarget
    )
    foreach ($name in @($layout.core_executable, $layout.console_executable)) {
        Copy-Item -LiteralPath (Join-Path $coreTarget "release\$name") -Destination $OutputDir
    }
    & (Join-Path $PSScriptRoot "stage-onnxruntime.ps1") -OutputDir $OutputDir -PinnedInputRoot $PinnedInputRoot

    $overlayTarget = Join-Path $BuildRoot "overlay-target"
    Invoke-Checked -FilePath $cargoCommand -ArgumentList @(
        "build", "--manifest-path", "src/puripuly_heart/overlay/Cargo.toml", "--locked", "--release",
        "--bin", "PuriPulyHeartOverlay", "--target-dir", $overlayTarget
    )
    Copy-Item -LiteralPath (Join-Path $overlayTarget "release\$($layout.overlay_executable)") -Destination $OutputDir
    Copy-Item -LiteralPath (Join-Path $repoRoot "third_party\openvr\win64\openvr_api.dll") -Destination $OutputDir
    & (Join-Path $PSScriptRoot "build-voice-input-release.ps1") -TargetDir $overlayTarget -OutputDir $OutputDir
    & (Join-Path $PSScriptRoot "build-asr-worker-release.ps1") -TargetDir (Join-Path $BuildRoot "asr") -OutputDir $OutputDir
    & (Join-Path $PSScriptRoot "build-kanaria-asr-worker-release.ps1") `
        -TargetDir (Join-Path $BuildRoot "kanaria-asr") `
        -OutputDir (Split-Path -Parent (Join-Path $OutputDir $layout.kanaria_worker_executable)) `
        -OrtArchive (Join-Path $PinnedInputRoot "onnxruntime-win-x64-$($upstream.versions.kanaria_onnxruntime).zip")
    & (Join-Path $PSScriptRoot "build-tinyasr-worker-release.ps1") `
        -TargetDir (Join-Path $BuildRoot "tinyasr-worker") `
        -OutputDir $OutputDir

    Invoke-ReleaseTool managed_gemma_distribution @("prepare", "--cache-dir", $PinnedInputRoot, "--output-root", $llamaRoot)
    Copy-Tree -Source $llamaRoot -Destination (Join-Path $OutputDir $layout.llama_runtime_root)
    & (Join-Path $PSScriptRoot "stage-p2p-helper.ps1") -RuntimeRoot $OutputDir -CacheDir (Join-Path $BuildRoot "p2p-cache")

    Copy-Tree -Source (Join-Path $repoRoot "src\puripuly_heart\data") `
        -Destination (Join-Path $OutputDir "$($layout.application_root)\puripuly_heart\data")
    Copy-Tree -Source (Join-Path $repoRoot "docs\http-extensions\examples") -Destination (Join-Path $OutputDir "examples\http_extensions")
    foreach ($name in @("noto-sans", "noto-sans-cjk")) {
        Copy-Tree -Source (Join-Path $repoRoot "third_party\$name") -Destination (Join-Path $OutputDir "third_party\$name")
    }
    Copy-Item -LiteralPath (Join-Path $repoRoot "LICENSE") -Destination (Join-Path $OutputDir "LICENSE.txt")
    $llamaLicense = Join-Path $OutputDir "third_party\llama.cpp"
    New-Item -ItemType Directory -Path $llamaLicense | Out-Null
    Copy-Item -LiteralPath (Join-Path $repoRoot "third_party\llama.cpp\LICENSE") -Destination $llamaLicense

    Invoke-ReleaseTool native_distribution @(
        "stage-vc-runtime", "--target-root", $OutputDir, "--layout", $layoutPath,
        "--cmake-build-dir", (Join-Path $clientBuild "x64"), "--output", $vcRuntime
    )
}

$previousDontWriteBytecode = $env:PYTHONDONTWRITEBYTECODE
$smokeRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("PuriPuly native release " + [Guid]::NewGuid().ToString("N"))
Push-Location $repoRoot
try {
    $env:PYTHONDONTWRITEBYTECODE = "1"
    $appVersion = (& $ToolPython (Join-Path $PSScriptRoot "read-project-version.py") | Out-String).Trim()
    if ($LASTEXITCODE -ne 0) { throw "The project versions do not agree." }
    $telemetry = if ($env:PURIPULY_HEART_TELEMETRY_BUILD -eq "1") {
        "SENDING release build: the core sends usage statistics where the user agreed."
    } else {
        "LOCAL build: the core never sends usage statistics (PURIPULY_HEART_TELEMETRY_BUILD is not 1)."
    }
    $layoutPath = Join-Path $repoRoot "native\windows_host\artifact-layout.json"
    $layout = Get-Content -LiteralPath $layoutPath -Raw -Encoding utf8 | ConvertFrom-Json
    $upstream = Get-Content -LiteralPath (Join-Path $repoRoot "native\windows_host\upstream-inputs.json") -Raw -Encoding utf8 | ConvertFrom-Json
    $kanariaOrtVersion = $upstream.versions.kanaria_onnxruntime
    $installerPath = Join-Path $InstallerOutputDir "PuriPulyHeart-Setup-$appVersion.exe"
    $cleanupPlan = Join-Path (Split-Path -Parent $OutputDir) "native-installer-cleanup.txt"
    $asrModelsInclude = Join-Path (Split-Path -Parent $OutputDir) "native-asr-models.iss"
    $evidenceRoot = Join-Path $BuildRoot "evidence"
    $vcRuntime = Join-Path $evidenceRoot "vc-runtime.json"
    $telemetryRecord = Join-Path $evidenceRoot "telemetry.txt"
    if (-not $SkipNativeBuild) {
        Write-Host $telemetry
        Invoke-ReleaseTool rust_licenses @("--check")
        & (Join-Path $PSScriptRoot "prepare-native-release-inputs.ps1") -PinnedInputRoot $PinnedInputRoot
        Build-Installation
        Set-Content -LiteralPath $telemetryRecord -Value $telemetry -Encoding utf8NoBOM
    }
    $manifestPath = Join-Path $OutputDir $layout.artifact_manifest
    Invoke-ReleaseTool native_distribution @("manifest", "--target-root", $OutputDir, "--layout", $layoutPath)
    Invoke-ReleaseTool native_distribution @(
        "validate-target", "--target-root", $OutputDir, "--layout", $layoutPath, "--version", $appVersion,
        "--vc-runtime", $vcRuntime, "--output", (Join-Path $evidenceRoot "release-target-validation.json")
    )
    New-Item -ItemType Directory -Path $smokeRoot | Out-Null
    Assert-NativeInstalledRuntime -RuntimeRoot $OutputDir -StateRoot $smokeRoot -Label "packaged"
    Invoke-ReleaseTool native_installer_cleanup @(
        "--shipped-files", (Join-Path $repoRoot "native\windows_host\shipped-files.json"),
        "--native-manifest", $manifestPath, "--output", $cleanupPlan
    )
    $installerData = Join-Path $evidenceRoot "installer-data.json"
    [void](Invoke-Headless -ArgumentList @("write-installer-data", $installerData))
    Invoke-ReleaseTool local_asr_installer @("--installer-data", $installerData, "--output", $asrModelsInclude)
    New-Item -ItemType Directory -Path $InstallerOutputDir -Force | Out-Null
    Invoke-Checked -FilePath $iscc -ArgumentList @(
        "/DMyPackagedAppDir=$OutputDir", "/DNativeCleanupPlan=$cleanupPlan", "/DLocalASRModelsInclude=$asrModelsInclude",
        "/O$InstallerOutputDir", (Join-Path $repoRoot "installer.iss")
    )
    Invoke-ReleaseTool release_identity @("--version", $appVersion, $installerPath)
    if ($VerifyInstallerLifecycle) { Invoke-InstallerLifecycle }
    Write-Host "Installation folder: $OutputDir"
    Write-Host "Native installer: $installerPath"
    Write-Host "Build evidence: $evidenceRoot"
    Get-Content -LiteralPath $telemetryRecord | Write-Host
} finally {
    Pop-Location
    if ($null -eq $previousDontWriteBytecode) {
        Remove-Item Env:PYTHONDONTWRITEBYTECODE -ErrorAction SilentlyContinue
    } else {
        $env:PYTHONDONTWRITEBYTECODE = $previousDontWriteBytecode
    }
    if (Test-Path -LiteralPath $smokeRoot) {
        Remove-Item -LiteralPath $smokeRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}
