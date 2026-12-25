param(
    [Parameter(Mandatory)]
    [ValidateSet("control", "speech", "talk", "output", "online", "rest")]
    [string]$Part,
    [string[]]$CargoArguments = @()
)

$ErrorActionPreference = "Stop"
$parts = @{
    control = "control", "host"
    speech = "audio", "local", "recognition", "speech"
    talk = "conversation", "gemma", "listening", "models", "puri", "translate-photo", "translation"
    output = "captions", "photo"
    online = "accounts", "direct", "link", "relay", "signin"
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
