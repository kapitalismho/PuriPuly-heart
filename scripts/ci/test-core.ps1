param(
    [Parameter(Mandatory)]
    [ValidateSet("speech", "output", "online", "rest")]
    [string]$Part,
    [string[]]$CargoArguments = @()
)

$ErrorActionPreference = "Stop"
$parts = @{
    speech = "audio", "conversation", "listening", "local", "recognition", "speech"
    output = "captions", "gemma", "models", "photo", "translate-photo", "translation"
    online = "accounts", "direct", "link", "puri", "relay", "signin", "vrchat"
}
$packages = if ($Part -eq "rest") {
    "--workspace"
    $parts.Values | ForEach-Object { $_ } | ForEach-Object { "--exclude", "puripuly-$_" }
} else {
    $parts[$Part] | ForEach-Object { "--package", "puripuly-$_" }
}
$manifest = Join-Path $PSScriptRoot "..\..\src\puripuly_heart\core\Cargo.toml"
cargo test --locked --profile ci --manifest-path $manifest @packages @CargoArguments
exit $LASTEXITCODE
