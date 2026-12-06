[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$PinnedInputRoot
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
Set-StrictMode -Version Latest

foreach ($absolutePath in @($PinnedInputRoot)) {
    if (-not [System.IO.Path]::IsPathFullyQualified($absolutePath)) {
        throw "Native input preparation requires absolute paths: $absolutePath"
    }
}

$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
$PinnedInputRoot = [System.IO.Path]::GetFullPath($PinnedInputRoot)
$inputSpecPath = Join-Path $repoRoot "native\windows_host\upstream-inputs.json"
$spec = Get-Content -LiteralPath $inputSpecPath -Raw -Encoding utf8 | ConvertFrom-Json
$cacheRoot = Join-Path $PinnedInputRoot "cache"
New-Item -ItemType Directory -Path $PinnedInputRoot, $cacheRoot -Force | Out-Null

function Test-PinnedInput {
    param([string]$Path, [AllowNull()][string]$Sha256)
    return (Test-Path -LiteralPath $Path -PathType Leaf) -and
        (-not $Sha256 -or (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -eq $Sha256)
}

foreach ($property in $spec.inputs.PSObject.Properties) {
    $filename = $property.Name
    $expected = $property.Value
    $digestProperty = $expected.PSObject.Properties["sha256"]
    $sha256 = if ($null -ne $digestProperty) { $digestProperty.Value } else { $null }
    $destination = Join-Path $PinnedInputRoot $filename
    if (Test-PinnedInput -Path $destination -Sha256 $sha256) {
        Write-Host "Using cached native input: $filename"
    } else {
        $temporaryPath = "$destination.$([Guid]::NewGuid().ToString('N')).download"
        try {
            Write-Host "Downloading pinned native input: $filename"
            Invoke-WebRequest -Uri $expected.url -OutFile $temporaryPath -ErrorAction Stop
            if (-not (Test-PinnedInput -Path $temporaryPath -Sha256 $sha256)) {
                throw "Downloaded native input SHA-256 mismatch: $filename"
            }
            Move-Item -LiteralPath $temporaryPath -Destination $destination -Force
        } finally {
            if (Test-Path -LiteralPath $temporaryPath) {
                Remove-Item -LiteralPath $temporaryPath -Force
            }
        }
    }

    $cacheProperty = $expected.PSObject.Properties["cache_path"]
    if ($null -ne $cacheProperty) {
        $cachePath = Join-Path $cacheRoot $cacheProperty.Value
        if (Test-PinnedInput -Path $cachePath -Sha256 $sha256) {
            Write-Host "Using Flet cache input: $($cacheProperty.Value)"
        } else {
            New-Item -ItemType Directory -Path (Split-Path -Parent $cachePath) -Force | Out-Null
            $temporaryPath = "$cachePath.$([Guid]::NewGuid().ToString('N')).download"
            try {
                Copy-Item -LiteralPath $destination -Destination $temporaryPath -Force
                Move-Item -LiteralPath $temporaryPath -Destination $cachePath -Force
            } finally {
                if (Test-Path -LiteralPath $temporaryPath) {
                    Remove-Item -LiteralPath $temporaryPath -Force
                }
            }
        }
    }
}

Write-Host "Prepared pinned native inputs and Flet cache: $PinnedInputRoot"
Write-Output $PinnedInputRoot
