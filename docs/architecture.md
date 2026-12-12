# Architecture

Use this map to choose the owner of a change. A symptom often appears downstream of its cause: a missing caption can be a recognition, translation, routing, or rendering problem. The [verification guide](verification.md) follows a result across those boundaries; the [CLI guide](cli.md) exposes them in a running instance.

## System Model

The GUI and [headless host](../src/puripuly_heart/cli/host.py) are two clients of the [same Python application](../src/puripuly_heart/composition/application_runtime.py). GUI, CLI, and OSC submit changes to that application. An accepted operation belongs to the application even if its client disconnects. A new control surface normally adapts an existing operation rather than implementing it again.

Python decides what work is current and where its result belongs. Native workers do inference or rendering. The [cloud services](../services/README.md) sit on a different boundary: Broker establishes managed identity and releases credentials, rather than proxying speech traffic; Relay runs the assistant's model requests. The [Privacy Policy](../PRIVACY.md) describes what leaves the device.

## Runtime Ownership

| To change… | Start with… |
| --- | --- |
| App commands, events, or UI intents | [Application control](../src/puripuly_heart/app/services/application_control.py), [UI boundary](../src/puripuly_heart/app/services/ui_application.py) |
| Runtime assembly, replacement, or teardown | [Pipeline launcher](../src/puripuly_heart/app/wiring/wiring_runtime_pipeline.py), [shutdown adapter](../src/puripuly_heart/app/adapters/application_runtime_shutdown.py) |
| Settings, provider selection, or accounts | [Settings application](../src/puripuly_heart/app/services/settings/settings_application.py), [provider application](../src/puripuly_heart/app/services/provider/provider_runtime_apply.py), [managed-account wiring](../src/puripuly_heart/app/wiring/wiring_managed_account.py), [ChatGPT account](../src/puripuly_heart/app/services/chatgpt_account.py) |
| Model assets | [Model assets](../src/puripuly_heart/app/services/model_assets.py), [ASR provisioning](../src/puripuly_heart/core/local_asr/local_stt_runtime_installer.py), [translation provisioning](../src/puripuly_heart/core/local_translation/provisioning.py) |
| VRChat controls or scene observation | [OSC control](../src/puripuly_heart/app/services/osc/control_runtime.py), [scene service](../src/puripuly_heart/core/vrchat_scene_service.py) |
| Current-instance logs | [Runtime logging service](../src/puripuly_heart/app/services/application_runtime_logging.py) |

## Data Handoffs

Self and Peer name the origin of a turn, not just its destination. Microphone speech and manual text enter Self; loopback or selected-process audio enters Peer. Both paths can produce captions, but only Self conversation output goes to the VRChat chatbox. A wrong destination is therefore a routing question even if recognition and translation were correct.

### Capture and recognition

[Self capture](../src/puripuly_heart/core/runtime/self_capture.py) and [Peer capture](../src/puripuly_heart/core/runtime/peer_channel.py) own audio ordering, timing, and segmentation. The [scoped recognizer](../src/puripuly_heart/core/stt/scoped_engine.py) turns each channel's provider events into a common recognition stream. Use the [audio test/diagnosis owner](../src/puripuly_heart/app/services/audio_test.py) for exclusive access to an input, not the normal capture lifecycle.

### Local ASR ownership

A recognition session belongs to its channel; the resident GPU model can serve both. Stopping Self can therefore retire a session without unloading the model Peer is using. Change model/language selection in the [catalog](../src/puripuly_heart/core/local_asr/local_stt_catalog.py), shared resource lifetime in the [local ASR runtime](../src/puripuly_heart/core/runtime/local_asr_provider_runtime.py), and worker-process communication in the [adapter](../src/puripuly_heart/app/adapters/asr_worker_process.py).

### Translation

The [Self](../src/puripuly_heart/core/orchestrator/self_translation_channel.py) and [Peer](../src/puripuly_heart/core/orchestrator/peer_caption.py) turn owners decide which revision may publish. The [request owner](../src/puripuly_heart/core/orchestrator/translation_request.py) prepares provider input; a successful response can still belong to a retired turn. For a wrong prompt, start at request preparation; for old text appearing after replacement, start at the turn owner. [Provider replacement](../src/puripuly_heart/core/runtime/provider_rebuild.py) and the [managed local server](../src/puripuly_heart/core/local_translation/runtime.py) own capacity beyond any one turn.

### Output and context

The [output runtime](../src/puripuly_heart/core/runtime/output.py) delivers each turn independently to its destinations. [OSC](vrchat-osc.md) controls the game connection. The [scene observer](../src/puripuly_heart/core/vrchat_scene_service.py) contributes sanitized population context to translation.

### Captions and reading aids

The [overlay application](../src/puripuly_heart/app/services/overlay/overlay_application.py) manages renderer sessions. The [presenter](../src/puripuly_heart/core/overlay/presenter.py) owns turn identity, display order and expiry. The first turn starts at the top; a survivor keeps its slot until a new arrival needs the lower slot. [SteamVR](../native/overlay/src/turn_motion.rs) and [desktop Flutter](../extensions/puri_scroll/src/flutter/puri_scroll/lib/caption_column.dart) animate locally without requesting new snapshots.

The [reading service](../src/puripuly_heart/core/readings/service.py) shares local [reading aids](readings.md) across the Dashboard, History and overlays. Captions appear without waiting; late readings do not restart motion or extend expiry. For Japanese dictionary availability, start at the [reading application](../src/puripuly_heart/app/services/reading_application.py) and [model assets](../src/puripuly_heart/app/services/model_assets.py).

### Isolated photo requests

An offered image, an authorized provider request, and a displayed result have different lifetimes. The [photo application](../src/puripuly_heart/app/services/photo_application.py) owns consent and the attempt; the [native photo process](../native/overlay/README.md#photo-runtime-boundary) owns pixels and VR interaction. A recovered renderer can present the current attempt without another upload. For changes to that handoff, follow the [photo lifecycle](../src/puripuly_heart/core/photo/lifecycle.py) rather than the speech-caption path.

### Agent conversation

The [conversation owner](../src/puripuly_heart/app/services/agent_chat/owner.py) projects [application context](../src/puripuly_heart/app/services/agent_chat/context.py) and calls existing app operations. The [Agent Relay](../services/agent-relay/README.md) owns instructions and model requests; Broker supplies installation authentication. They are independent services, and the [chatbot benchmark](../benchmarks/chatbot/README.md) is a development consumer, not an application dependency.

Approval authorizes the application to apply a model's proposal; the tool result establishes whether it committed. Credential entry and support upload use separate user-controlled surfaces. Cancelling a proposal discards pending work; it does not roll back an already committed change. See the [Puri privacy boundary](../PRIVACY.md#6-puri-assistant-and-voluntary-support-reports).

## Settings and Credentials

Three different values can all be correct: what the user saved ([canonical persistence](../src/puripuly_heart/app/services/canonical_settings_persistence.py)), what that intent selects ([resolution](../src/puripuly_heart/config/runtime_resolution.py)), and what the running resource actually managed to start. A failed provider startup can leave a valid saved preference. Diagnose a value lost on restart at persistence, a wrong selection at resolution, and an unavailable resource at its runtime owner.

[Secret storage](../src/puripuly_heart/core/storage/secrets.py), [managed authentication](../src/puripuly_heart/app/services/managed/), and the [ChatGPT session](../src/puripuly_heart/core/chatgpt/session.py) own different state. Rebuilding a provider connection is not signing the account out.

## Lifecycle and Concurrency

Replacement separates two moments: the old owner loses authority to publish, then its already-started work finishes and resources can be released. For a late result, inspect the generation or request identity at publication. For a busy worker, port, or settings path, inspect who still owns its cleanup. [Owned threads](../src/puripuly_heart/core/owned_thread.py), the [task ownership guard](../tests/architecture/test_lifecycle_task_guard.py), and the [dependency checks](../tests/architecture/test_dependency_boundaries.py) cover different parts of that distinction.

## Diagnostics and Runtime Layout

The [diagnostics owner](../src/puripuly_heart/core/diagnostics.py) records technical causes separately from conversation content. Correlate the reported operation with [retained diagnostics](cli.md#retained-diagnostics-and-delivery-health) when an individual stage fails.

For a problem seen only after installation, start with [runtime layout](../src/puripuly_heart/runtime_layout.py): bundled defaults, user-writable data, and resources resolved relative to a native executable can come from different places in a source checkout and a staged build.
