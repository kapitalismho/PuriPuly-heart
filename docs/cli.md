# Command-line control

The CLI controls the same application as the GUI. It can also start a headless host. Use it to change settings rather than editing JSON on disk.

## Entry Point and Host Lifecycle

On Windows use `puripuly.exe`. In a checkout substitute `uv run --locked python -m puripuly_heart.main cli`. For example, to start, inspect and stop a headless host from PowerShell:

```powershell
$config = 'C:\work\puripuly-dev.json'
uv run --locked python -m puripuly_heart.main cli --config $config app start --background
uv run --locked python -m puripuly_heart.main cli --config $config app status
uv run --locked python -m puripuly_heart.main cli --config $config app stop
```

Use the **same `--config`** for the host and every client. Omitting it selects your normal settings, including in the examples below. A separate file does not isolate credentials, models or output. See [isolated verification](verification.md#shared-entrypoints-and-evidence) before running experiments.

| Need | Command and behavior |
| --- | --- |
| Find a host | `app list` shows this user's instances. `app discover` and `app status` address the selected settings identity. Only one host owns it. |
| Start or replace | `app start` runs in the foreground; `--background` survives terminal exit. `app restart --background` replaces the selected host. Other commands do not launch a missing host on `instance_not_found`. |
| Stop | `app stop` waits for process exit, not proof of every cleanup action. `--no-wait` only requests shutdown. Ctrl+C in a client does not stop an independent host. |

### Running the core for a window

A window that draws its own interface starts the core directly, without `cli`:

```powershell
puripuly.exe run-headless --config $config --attended
```

It prints one JSON line. `ready` or `running` carries the `port`, `token` and `instance_id` to connect to; `running` means a host already owns these settings and this process exits. `failed` carries a reason. The window then speaks the [client protocol](../src/puripuly_heart/data/protocol/client.schema.json) on that port, the same one CLI clients use. The core stops when its window leaves, or after 30 seconds if none connects. See [client checks](verification.md#clients) for a ready-made client.

The [Rust core](architecture.md#rust-core) takes the same arguments: `PuriPulyHeartCore.exe run-headless` and `PuriPulyHeartCore.exe cli`. Its line carries no `port` or `token`. The window that started it speaks on its standard input and output, and other clients use a named pipe.

`PuriPulyHeart.exe` opens the window. It starts its own core, or joins one that already runs with the same settings. To open the window from a checkout, see [Windows source GUI](verification.md#shared-entrypoints-and-evidence). Restart source hosts after code changes; installed builds need a rebuilt payload.

## Discover Before Acting

| Question | Source |
| --- | --- |
| What syntax does this client accept? | `puripuly.exe --help` or subcommand help, e.g. `puripuly.exe presets apply --help` |
| What can this running instance do? | `capabilities`: command and query names, argument schemas, secret identifiers and event topics |
| Which values can I select? | `settings choices`: types, available providers, models, extensions and devices |
| What did I save? | `settings current`: committed intent and revision |
| What is working now? | `app status` and the relevant [resource status](#readiness) |

For named operations not covered by a shortcut, use UTF-8 files containing JSON objects:

```powershell
puripuly.exe query <query-name> --file .\query.json
puripuly.exe command <command-name> --file .\arguments.json --no-wait
```

`--arguments '<JSON object>'` is for non-sensitive data only. Unknown names and fields are rejected. Use the dedicated commands for [credentials](#credentials-authorization-and-consent), [manual text](#manual-text) and [voice transcripts](#voice-input). Status queries do not enable capture.

## Settings and Runtime State

Submit only the changes you intend. For example, put `{"changes":{"telemetry.enabled":false}}` in `changes.json` and replace `<revision>` with the current revision:

```powershell
puripuly.exe settings current
puripuly.exe settings apply --file .\changes.json --expected-revision <revision>
```

`--expected-revision` protects against concurrent edits. Settings commit **before** the runtime applies them. A `degraded` result can leave a saved preference and a different active provider. Cancellation does not undo a commit. Retry a failed provider change explicitly; unrelated edits do not retry it.

| Change | How to interpret it |
| --- | --- |
| Translation | Choose a compatible model and connection together from `settings choices`. `translation set on` requests activation, not model preparation. |
| Voice route | `translation.self_voice_route` and `translation.peer_voice_route` choose `asr_llm` (recognition then text translation) or `gemini-4-live-translate` (direct speech translation, requiring `gemini_api_key`). |
| Second Self language | Apply `{"changes":{"languages":{"secondary_source":"en"}}}`. An empty string or the primary language clears it. Read `settings.intent.languages.secondary_source_language` in `settings current`. A provider that cannot use both languages ignores the saved hint. |
| SteamVR compatibility | Apply `{"changes":{"overlay.vr_compatibility_mode":true}}` to resubmit the settled image once. This does not turn captions on. `overlay status` reports `effective_vr_compatibility_mode`, null unless SteamVR captions are ready. |
| Photo translation | Set `photo.enabled`, `photo.route`, and route fields (`photo.base_url`, `photo.model`, `photo.extra_body_json`, `photo.coordinates`, `photo.delete_translated`); store a custom server key with `secrets set photo_api_key`. |
| Presets | `presets inspect` lists slots, `active_slot` and each slot's `active` flag. `presets apply` accepts a slot or alias; `--slot-revision` guards the selected preset separately from the settings revision. `command presets.rename` accepts an optional `slot_revision` for the same purpose. A saved apply makes that slot active. `presets save` stores current settings and makes the slot active. `presets.save` also accepts a complete `configuration`, as the app's preset editor uses it; that stores the edited preset without changing current settings or the active slot, and the result can report `configuration_state: unavailable` with reasons while still saving. Wherever `reasons` lists English text, `problems` lists the same reasons as message identifiers, with what is needed to resolve each. The first launch with no saved presets stores current settings in slot 1. |

### Readiness

| Inspect | What it tells you |
| --- | --- |
| `capture status`, `asr status` | Active inputs and provider state are separate. Capture can be active without a recognizer. `asr status` queries `providers.status`. |
| `models status`, `gpu status` | Installed assets and GPU runtime state. Neither a saved model nor a downloaded file proves recognition. |
| `app status` | `translation_runtime_ready` means a provider is attached. It does not mean translation is enabled or a managed model is prepared. |
| `overlay status`, `osc status` | Local resource state, not remote receipt or physical display. |
| `query photo.status` | Availability distinguishes off, missing connection, exhausted or unknown allowance, and ready. Connected custom routes include `coordinates`; managed `remaining`/`allowance` reflect today's last answer. Use `--arguments '{"refresh":true}'` to query the service again. |

### Independent Component Checks

```powershell
puripuly.exe command recognition.probe --arguments '{"channel":"self"}'
puripuly.exe command translation.probe --arguments '{"channel":"peer"}'
```

Both accept `self` or `peer`; translation defaults to Self. Success establishes a final recognition or translation of synthetic input through that backend. Probes do not enable capture, sign in, install models or publish conversation text. They bypass physical audio and normal delivery. Provider requests may incur charges.

With a custom photo route and `photo.coordinates` set to `auto` for a model without a known convention, `command photo.test_coordinates` sends a synthetic calibration image to that server and saves the coordinate format.

### Recognizing WAV Files

The [Rust core](architecture.md#rust-core) can cut and recognize recordings without a host:

```powershell
.\PuriPulyHeartCore.exe recognize .\speech.wav --channel peer --language en --provider local_gigaam
```

It prints one JSON line per event. `self` cuts speech as Talk does, `peer` as Listen does. `--segments` only cuts; `--whole` recognizes each file as one segment. Local models are taken from your normal installation unless `--models` names another folder. Cloud services hear the file at normal speed, may charge for it and need their key in an environment variable such as `SONIOX_API_KEY`; saved keys are never used. `--help` lists every option. Exit code `1` means the run failed and a `failed` line says why.

### Peer Capture and Audio Tests

`capture set self on` starts Self capture. Read `capture terms` before enabling Peer. Use `capture set peer on --accept-peer-terms` only with explicit user consent. Peer speech never reaches the chatbox.

`audio test on` checks input and voice activity without recognition or translation; `audio test off` ends it. `audio diagnose` compares microphone routes and suggests a separate settings change. The Rust core opens each route the way Talk does, including its fallbacks, and `device` names the microphone and access method that answered. Both pause normal capture and restore still-valid intent. `audio retry` retries an unavailable process target. Finding a device alone does not establish speech input.

### Manual Text

```powershell
puripuly.exe text submit --file .\message.txt
Get-Content -Raw .\message.txt | puripuly.exe text submit --stdin
```

Manual text bypasses recognition and enters Self translation and output. The receipt confirms admission. Follow the same turn in [events](#events-and-privacy) to check what happened next.

### Voice Input

`voice-input set on --hand right` enables gesture input and saves the choice, so the next launch enables it again with the same hand. Without `--hand`, the saved hand is used. `voice-input status` shows session and turn metadata, not transcript text. `voice-input set off` ends the session and saves it as off.

`voice-input interpret --stdin` classifies a transcript of up to 512 characters without executing it. Use stdin, not a generic query or `text submit`. Here `accepted` means classified, not applied. The returned plan can contain private information. Provider access and charges may apply.

### Caption Reading Aids

Apply `{"changes":{"readings.japanese_furigana":true}}`; the other reading aids are `readings.korean_romanization` and `readings.mandarin_pinyin`. Furigana downloads `unidic-lite-1.0.8` if needed: follow it with `models status` and use `models cancel` or `models download` with `--model-id unidic-lite-1.0.8`. Turn furigana off before `models delete`.

### Local Speech Recognition

`asr set --channel self --provider <choice>` selects an available provider for `self`, `peer` or `both`. CPU Auto routes by the configured source language, not detected speech. Unsupported languages do not silently fall back to GPU or cloud. For Japanese, Kanaria and CPU Auto use Self's Word Recognition Hints (`custom_vocabulary`) from the next utterance; Peer does not. Unwritable hints are skipped.

Both channels can share one GPU model. Switching the selected channel to another installed model can keep capture active, but not while the other channel still needs the old model. A rejected switch must not interrupt the working recognizer.

Asset operations do not change provider selection. See `models --help` for download, import, cancellation and deletion. During a batch, `failed_model_ids` on the active activity identifies earlier failures; inspect the terminal result even if a later model succeeded. See the [ASR catalog](../src/puripuly_heart/core/local_asr/local_stt_catalog.py) and [asset registry](../src/puripuly_heart/core/local_asr/local_stt_assets.py) for routing and files.

### Managed Local Translation

Choose the model and backend through settings. `gemma prepare` prepares that selection; `gemma cancel` requests cancellation. Let the operation settle before retrying a conflicting action. Check `models status` for readiness.

## Operation Results and Retries

Mutations normally wait for a terminal result. With `--no-wait`, keep the operation ID. Use `operation status <id>`, `operation wait <id>` or `operation cancel <id>` on the same host. Unsupported cancellation can leave work running.

| Status | Meaning |
| --- | --- |
| `accepted`, `running` | An operation is queued or executing. |
| `applied`, `noop` | The operation completed or needed no change. Downstream effects have their own observations. |
| `degraded` | Runtime application is incomplete; check both committed and effective state. |
| `rejected`, `persistence_failed`, `failed` | Rejection, failed persistence or failed execution. Inspect the cause before retrying. |
| `action_required` | Check `terminal`. A pending authorization challenge is not a final missing prerequisite. |
| `cancelled`, `interrupted` | Work stopped; committed effects may remain. |

`--timeout <seconds>` limits client waiting, not operation lifetime. A timeout or lost reply leaves execution uncertain. Inspect the operation and owner state before retrying. The client never automatically replays a mutation. `command --request-id <id>` deduplicates matching requests while retained; different input with that ID is rejected. Request and operation history reset with the host.

## Credentials, Authorization, and Consent

### Secrets

Use `secrets set <secret-id>` or `secrets verify <secret-id>` with a hidden prompt or `--stdin`, never a secret in process arguments. `secrets presence` reports presence without values. Storage, verification and runtime adoption are different results.

### Authentication and Recovery

`auth status` reports account state. Login requires explicit authorization. For browser login use, for example, `auth login chatgpt --open-browser`. QQ uses hidden prompts or `auth login qq --stdin` with protected `qq_identity` and `credential` fields. For a nonterminal challenge, finish authorization and wait on the same operation.

For pending managed delivery, correct the cause and retry the same source's login. Do not request a replacement key or delete settings or secrets to clear uncertainty. Logout reports local removal and remote revocation separately. Storage-read failure means unknown state. Correct proxy or TLS configuration instead of disabling certificate checks; existing connections may need restarting.

## Events and Privacy

The local endpoint admits only the same Windows user: the Python core uses a loopback port with a token, the Rust core a named pipe. Results are UTF-8 JSON on stdout with `output_version: 1`; errors use stderr. Follow commands emit one JSON event per line.

```powershell
puripuly.exe events follow --topic operation --topic settings
puripuly.exe logs follow --level warning
```

Conversation content requires explicit `--include-transcripts` or `--include-translations` on the matching topic. Buffers are bounded and events have no global ordering. Without `--after` only new events appear. Resume with `--after <sequence> --instance-id <origin>` and refresh state after gaps. CLI logs are sanitized metadata; console and main-file logs can contain conversations. [Redact before sharing](../PRIVACY.md#5-local-information-and-deletion).

## Retained Diagnostics and Delivery Health

`query diagnostics.history` can explain an earlier failure without a prior subscription. Filter by `operation_id` and originating `instance_id` using `capabilities.query_arguments`. History is bounded to the current instance; missing records do not mean success. Its `next_after` cursor is not the event `sequence`.

`query diagnostics.health` reports delivery failures. Queuing a record does not prove persistence or display. See the [diagnostic schema](../src/puripuly_heart/core/diagnostics.py).

## Exit Codes

| Code | Meaning |
| ---: | --- |
| 0 | Successful result, including accepted non-waiting requests and accepted read-only classification |
| 2 | Syntax error; help exits 0 |
| 3 | Invalid input, protocol or transport error, or unavailable instance |
| 4 | Rejection, degradation, failed operation or persistence, unsupported cancellation, or unavailable classification |
| 5 | Action required, possibly a pending OAuth challenge |
| 6 | Cancelled or interrupted |
| 7 | Unknown execution or startup outcome, nonterminal wait or ambiguous host disappearance |
| 130 | Keyboard interrupt |

## Source Map

[Parser](../src/puripuly_heart/cli/main.py) · [command dispatch and exit codes](../src/puripuly_heart/cli/commands.py) · [host](../src/puripuly_heart/cli/host.py) · [transport](../src/puripuly_heart/cli/transport.py) · [client sessions](../src/puripuly_heart/cli/session.py) · [client protocol](../src/puripuly_heart/data/protocol/client.schema.json) · [instance ownership](../src/puripuly_heart/core/control_instance.py) · [control schemas](../src/puripuly_heart/app/services/application_control.py) · [event projection](../src/puripuly_heart/app/services/application_control_events.py) · [control contracts](../tests/app/test_application_control_contract.py) · [architecture](architecture.md)
