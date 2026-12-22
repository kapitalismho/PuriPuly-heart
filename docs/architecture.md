# Architecture

Start with the **last correct result**. If a caption vanishes in the headset, is it missing from the Python scene too, or only from the display? Use the [CLI guide](cli.md) to operate the app and the [verification guide](verification.md) to interpret what you observe.

## System Model

The GUI and [headless host](../src/puripuly_heart/cli/host.py) run the same [Python application](../src/puripuly_heart/composition/application_runtime.py). One instance owns a settings identity. A CLI client can control either kind of host. Only the headless host serves [clients that draw their own interface](#clients).

```mermaid
flowchart LR
    controls["GUI · clients · CLI · OSC controls"] --> app["Python application"]
    app --> turns["Self and Peer turns"]
    turns --> captions["Desktop or SteamVR captions"]
    turns -->|Self only| chatbox["VRChat chatbox"]
    app --> photo["Photo translation"]
    app --> voice["SteamVR voice input"]
    app --> puri["Puri assistant"]
    puri --> relay["Agent Relay"]
    app --> accounts["Managed accounts"]
    accounts --> broker["Broker"]
```

Python decides which results are current and where they go. Native workers handle local inference, gesture input and SteamVR rendering. The [cloud services](../services/README.md) have distinct roles: Broker issues credentials without proxying speech traffic; Relay owns Puri's instructions and model requests; Homepage identifies the app to OpenRouter and returns OpenRouter sign-in to the app. See the [Privacy Policy](../PRIVACY.md) for what leaves the device.

## Runtime Ownership

[GUI intents](../src/puripuly_heart/app/services/ui_application.py), [client commands](../src/puripuly_heart/app/services/client_state/commands.py) and [OSC controls](../src/puripuly_heart/app/services/osc/control_runtime.py) use shared app operations. [Application control](../src/puripuly_heart/app/services/application_control.py) owns accepted work even after a client disconnects. Acceptance is not completion: a successful manual text submission confirms admission, not delivery.

| Symptom | First distinction |
| --- | --- |
| Saved choice has no effect | [Persistence, selection or activation?](#settings-and-credentials) |
| A client shows the wrong thing | [Core state or the client's drawing?](#clients) |
| Microphone text goes to the wrong feature | [Conversation, dictation or command?](#voice-input) |
| Words are split or joined incorrectly | [Recognition event or conversation turn?](#capture-and-recognition) |
| Only one destination is wrong | [Routing, caption state or rendering?](#output-and-context) |
| Old work reappears or a resource stays busy | [Publication or cleanup?](#lifecycle-and-concurrency) |
| Only the installed app fails | [Bundled, user or executable-relative files?](#diagnostics-and-runtime-layout) |

### Clients

The [client protocol schema](../src/puripuly_heart/data/protocol/client.schema.json) is the only definition of what a client can see and do. The [client service](../src/puripuly_heart/app/services/client_state/service.py) turns application state into versioned sections and lists; each [session](../src/puripuly_heart/cli/session.py) sends all of it on connection and then only what changed. A client that misses a version asks for everything again.

| Symptom | Start here |
| --- | --- |
| Every client shows the wrong value | [State sections](../src/puripuly_heart/app/services/client_state/sections.py) |
| An option is missing, blocked or has the wrong reason | [Choices](../src/puripuly_heart/app/services/client_state/choices.py); a client does not decide this |
| An action never finishes | The operation in [application control](../src/puripuly_heart/app/services/application_control.py), then its [client command](../src/puripuly_heart/app/services/client_state/commands.py) |
| Wording is wrong | The core sends an identifier and values; the client looks up the text in the [message catalogs](../src/puripuly_heart/data/i18n/) |

Conversation, Puri chat and live levels reach only clients that ask for them. Credentials go in and never come back. [Presentation rules](../src/puripuly_heart/app/dashboard_notices.py) shared with the desktop GUI live in `app/`, not `ui/`.

## Data Handoffs

**Self** and **Peer** identify the source of a conversation turn. Microphone speech and manual text enter Self; loopback or selected-process audio enters Peer. Manual text bypasses audio capture and recognition.

### Capture and recognition

[Self capture](../src/puripuly_heart/core/runtime/self_capture.py) and [Peer capture](../src/puripuly_heart/core/runtime/peer_channel.py) own audio ordering, timing and segmentation. The [scoped recognizer](../src/puripuly_heart/core/stt/scoped_engine.py) adapts provider events. An audio segment ending does not guarantee that its text has arrived, and a provider's final text need not end a conversation turn.

Microphone and loopback use two native audio libraries in one process, so [every native open and close takes one lock](../src/puripuly_heart/core/audio/native_audio.py). [Level meters](../src/puripuly_heart/app/services/audio_levels.py) read a running capture's own audio and open the device themselves only while capture is off.

For correct words grouped into the wrong utterance, inspect [Self draft merging and closure](../src/puripuly_heart/core/orchestrator/self_translation_channel.py) or [Peer caption grouping](../src/puripuly_heart/core/orchestrator/peer_caption.py). For an input reserved by a test, inspect [audio diagnosis](../src/puripuly_heart/app/services/audio_test.py) instead.

### Voice input

Puri chat's **VOICE** button uses dictation to collect microphone text from ordinary Self recognition. The desktop GUI keeps it in its [chat view](../src/puripuly_heart/ui/views/agent_chat.py); for clients the [core](../src/puripuly_heart/app/services/client_state/chat.py) does.

A SteamVR gesture starts a separate [input session](../src/puripuly_heart/core/voice_input/runtime.py). [Command capture](../src/puripuly_heart/core/voice_input/capture.py) uses the Self microphone configuration but sends its transcript to the [command classifier](../src/puripuly_heart/core/voice_input/decision_owner.py), not the conversation. An accepted [interpretation](cli.md#voice-input) is a plan, not an executed command.

What the user feels or reads after a command comes from one [feedback mapping](../src/puripuly_heart/app/services/voice_feedback.py) over voice-input events and the operation receipt. It drives the private notice line on the SteamVR caption texture (only while SteamVR captions are ready) and optional controller haptics sent to the native input worker. A missing notice with a correct receipt points at the [overlay application](../src/puripuly_heart/app/services/overlay/overlay_application.py); a wrong summary points at the mapping. A newer turn supersedes feedback for an older one.

### Presets

[Application control](../src/puripuly_heart/app/services/application_control.py) owns preset saves, applies and the active pointer; the dashboard deck, Settings > Presets, voice commands and OSC `PuriPuly_Preset` all submit the same operations. Views and clients read a cached [preset presentation](../src/puripuly_heart/app/services/preset_presentation.py) that refreshes after settings commits, credential changes and model asset changes. [Preset readiness](../src/puripuly_heart/app/services/preset_readiness.py) supplies the reasons a slot cannot run. A slot shown as running when it is not means a stale cache; a refused apply that the deck shows as accepted means the receipt was not consulted.

### Local ASR ownership

Each channel owns its recognition session, but stopping Self need not unload a GPU model Peer still uses. The [catalog](../src/puripuly_heart/core/local_asr/local_stt_catalog.py) maps languages to models, the [shared runtime](../src/puripuly_heart/core/runtime/local_asr_provider_runtime.py) manages residency, and the [process adapter](../src/puripuly_heart/app/adapters/asr_worker_process.py) communicates with the worker.

### Translation

[Translation](../src/puripuly_heart/core/orchestrator/translation_turn.py) can start on a Self draft before the source closes. One response may cover just one language or an earlier revision.

With `translation.self_voice_route` or `translation.peer_voice_route` set to `gemini-4-live-translate`, [direct voice wiring](../src/puripuly_heart/app/wiring/wiring_direct_voice.py) feeds captured audio to per-target [direct voice channels](../src/puripuly_heart/core/runtime/direct_voice.py), bypassing recognition and the text provider.

For a wrong prompt or history, inspect [request preparation](../src/puripuly_heart/core/orchestrator/translation_request.py). The [VRChat scene observer](../src/puripuly_heart/core/vrchat_scene_service.py) contributes a participant count, not names or logs. For correct responses grouped incorrectly, inspect [output projection](../src/puripuly_heart/core/orchestrator/translation_output_projection.py).

### Output and context

| Symptom | Decision and owner |
| --- | --- |
| Wrong destination | The [output runtime](../src/puripuly_heart/core/runtime/output.py) tracks delivery separately. Both channels can produce captions; only Self conversation text is eligible for the chatbox, even with the overlay off. |
| Chatbox pages are stale or missing | The [paginator](../src/puripuly_heart/core/osc/chatbox_paginator.py) can replace unsent pages with a newer revision or turn. A local [OSC send](vrchat-osc.md#progressive-self-chatbox-translations) cannot retract an earlier page or confirm game display. |
| A caption expires too early | The [presenter](../src/puripuly_heart/core/overlay/presenter.py) schedules expiry using [caption state](../src/puripuly_heart/core/overlay/state.py). Redrawing a texture does not renew a caption. |
| The scene is correct but pixels are stale or misplaced | Follow the affected [SteamVR](../native/overlay/README.md) or [desktop renderer](../src/puripuly_heart/ui/desktop_overlay.py). For startup, target selection or fallback, use the [overlay application](../src/puripuly_heart/app/services/overlay/overlay_application.py). |

### Captions and reading aids

The [presenter](../src/puripuly_heart/core/overlay/presenter.py) owns turn order, slots and expiry. [SteamVR](../native/overlay/src/turn_motion.rs) and [desktop Flutter](../extensions/puri_scroll/src/flutter/puri_scroll/lib/caption_column.dart) animate locally without new snapshots. The [reading service](../src/puripuly_heart/core/readings/service.py) shares reading aids across views; late readings do not restart motion or extend expiry. For the Japanese dictionary, start at the [reading application](../src/puripuly_heart/app/services/reading_application.py).

### Isolated photo requests

An image offer is not upload consent. The [photo application](../src/puripuly_heart/app/services/photo_application.py) handles consent; the [request lifecycle](../src/puripuly_heart/core/photo/lifecycle.py) controls the authorized image transfer, provider request and current result. For custom servers, the [photo provider](../src/puripuly_heart/app/adapters/photo_provider.py) owns route identity and cached calibration; [coordinate calibration](../src/puripuly_heart/core/photo/coordinates.py) infers known models or sends a synthetic image before the first photo. The [native photo process](../native/overlay/README.md#photo-runtime-boundary) handles VR interaction and pixels. A recovered renderer can show the current result without another upload.

### Agent conversation

The [conversation owner](../src/puripuly_heart/app/services/agent_chat/owner.py) supplies [app context](../src/puripuly_heart/app/services/agent_chat/context.py) to [Agent Relay](../services/agent-relay/README.md) and invokes operations locally. Broker authenticates the installation. Approval permits an attempt; the tool result reports whether it committed. Cancelling a proposal cannot undo a commit. [Credential entry and support upload](../PRIVACY.md#6-puri-assistant-and-voluntary-support-reports) remain separate user actions.

## Settings and Credentials

[Settings](../src/puripuly_heart/app/services/settings/settings_application.py) commit before activation. A failed switch can leave a valid preference and a different running provider.

| First discrepancy | Start here |
| --- | --- |
| Value lost on restart | [Canonical persistence](../src/puripuly_heart/app/services/canonical_settings_persistence.py) |
| Value saved, wrong configuration selected | [Runtime resolution](../src/puripuly_heart/config/runtime_resolution.py) |
| Correct selection, wrong provider running | [Provider activation](../src/puripuly_heart/app/services/provider/provider_runtime_apply.py) |
| Local model missing | Check [installed assets](../src/puripuly_heart/app/services/model_assets.py) before runtime startup. [Recognition](../src/puripuly_heart/core/local_asr/local_stt_runtime_installer.py) and [translation](../src/puripuly_heart/core/local_translation/provisioning.py) provision different runtimes. |

A [secret change](../src/puripuly_heart/app/services/secret_settings_transaction.py) coordinates the [credential store](../src/puripuly_heart/core/storage/secrets.py) with the settings commit. If that commit fails, it attempts to restore the old secret. Rebuilding a connection is distinct from signing out of a [managed account](../src/puripuly_heart/app/services/managed/) or [ChatGPT session](../src/puripuly_heart/core/chatgpt/session.py).

## Lifecycle and Concurrency

**Work can lose permission to publish before it finishes.** For a late result, check the request, turn revision or session generation at publication. For a busy worker or port, follow its owner through [pipeline startup](../src/puripuly_heart/app/wiring/wiring_runtime_pipeline.py) and [shutdown](../src/puripuly_heart/app/adapters/application_runtime_shutdown.py). Shared resources such as the [local translation server](../src/puripuly_heart/core/local_translation/runtime.py) can outlive individual requests.

A core started for a window follows that window. It stops at once when the window says goodbye. If the connection is lost instead, Talk and Listen turn off after 3 seconds and the core stops 30 seconds later. A core started on its own turns Talk and Listen off when an attending window leaves, but keeps running.

## Diagnostics and Runtime Layout

[Diagnostics](../src/puripuly_heart/core/diagnostics.py) separate technical causes from conversation content. Match the operation to [retained failures](cli.md#retained-diagnostics-and-delivery-health) or [current-instance logs](../src/puripuly_heart/app/services/application_runtime_logging.py).

[Runtime layout](../src/puripuly_heart/runtime_layout.py) separates bundled defaults from writable user data. A native worker may look beside its executable rather than in either location.
