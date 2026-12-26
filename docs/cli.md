# Command-line control

`puripuly.exe` controls the same app as the Flutter window. Use it to change settings rather than editing a running app's files. In a [source build](verification.md#running-from-source), use the executable beside `PuriPulyHeartCore.exe` in the chosen Cargo profile.

## Address the right instance

The settings path selects the host. Use the same absolute `--config` for the window and each client. Omitting it selects the user's normal settings. A different file alone does **not** isolate credentials, devices or output. See [isolated runs](verification.md#isolated-runs).

For a headless session, with `$cli` pointing to `puripuly.exe` and `$config` to a disposable profile's settings file:

```powershell
& $cli --config $config app start --background
& $cli --config $config app status
& $cli --config $config capabilities
& $cli --config $config app stop
```

For a window you started, go straight to `app status`. Match the instance before changing or stopping it. A missing host is not launched implicitly. `app stop` ends the selected host, not just this client.

## Discover the interface

| Question | Ask |
| --- | --- |
| What syntax does this executable accept? | `--help` or a subcommand's `--help` |
| Which operations, queries and events does the host offer? | `capabilities` |
| Which providers, devices and values are available? | `settings choices` |
| What was saved, at which revision? | `settings current` |
| What is running? | `app status` and the relevant resource's `status` |

Use `query` for a named read and `command` for a mutation. `--file` takes a UTF-8 JSON object. For example, to change only the desktop caption target, put `{"changes":{"overlay.target":"desktop"}}` in `change.json` and take `$revision` from `settings current`:

```powershell
& $cli --config $config settings apply --file .\change.json --expected-revision $revision
```

## Read the result

A successful exit can mean **accepted**, not delivered. With `--no-wait`, keep the operation ID and use `operation status` or `operation wait` on the same host. An authorization challenge may still be pending. Even `applied` doesn't establish what appeared on screen.

Settings can be saved before activation. After `degraded` or cancellation, compare committed intent with the live resource. A stale revision calls for a fresh read, not an unconditional overwrite.

A timeout or lost reply leaves the outcome uncertain. Inspect the operation and its effects before retrying. `command --request-id` deduplicates the same request only while that host retains it. A restart loses that history.

`events follow` and `logs follow` have bounded histories. Resume on the originating instance; refresh state after a gap. `query diagnostics.history` can explain earlier failures. Silence does not establish success.

## Private inputs

Use `secrets set` with a hidden prompt or protected stdin. Use `text submit --stdin` for a Self line and `voice-input interpret --stdin` for classification without execution. Never put secrets or private text in process arguments.

Login and Peer capture require permission. Read `capture terms` before enabling Peer. Probes can contact paid providers. Request conversation events only when authorized; [review logs before sharing](../PRIVACY.md#5-local-information-and-deletion).
