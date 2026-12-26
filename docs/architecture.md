# Architecture

Find the last correct result. If a caption is missing, did the conversation produce the line, did the core put it in the scene, and did the renderer draw it? The [CLI](cli.md) can inspect a running instance; [verification](verification.md) explains where to observe each result.

## Window and core

The [Flutter app](../src/puripuly_heart/client/lib/) draws the Windows interface. The [Rust core](../src/puripuly_heart/core/crates/) runs separately. It can serve the window, CLI and other clients at the same time, or run without a window.

```mermaid
flowchart LR
    window[Flutter window] <--> core[Rust core]
    cli[CLI] <--> core
    controls[VRChat controls] <--> core
    core --> speech[Recognition and translation]
    speech --> core
    core --> desktop[Flutter desktop captions]
    core --> vr[SteamVR captions]
    core -->|Self only| chatbox[VRChat chatbox]
```

The [window connection](../src/puripuly_heart/client/lib/core/) starts a child over standard input and output. One [host](../src/puripuly_heart/core/crates/host/) serves a settings path. Other clients connect through a Windows named pipe for the same user. If the host already exists, the child relays the window's messages to it. Losing that window need not end an independently started host.

## From a decision to the screen

| Symptom | Where the results can diverge |
| --- | --- |
| A command was accepted but nothing happened | [Control](../src/puripuly_heart/core/crates/control/) tracks the operation after the client leaves. Its final result can differ from the initial receipt. |
| A saved choice isn't working | [Settings](../src/puripuly_heart/core/crates/settings/) can persist before a provider, device or model becomes active. Compare saved intent with the running resource. |
| Every client shows a wrong value | Compare the underlying state with the [view](../src/puripuly_heart/core/crates/view/) sent to clients, including choices and reasons. |
| Only one window is wrong | Compare its latest state with the core's. A client that missed a version needs a fresh snapshot. Wording comes from the [catalogs](../src/puripuly_heart/data/i18n/). |

[Messages](../src/puripuly_heart/core/crates/messages/) defines the client and renderer protocols. [Generate](../scripts/protocol/generate.py) the schemas and Dart types together; `--check` detects drift. An incompatible client change needs a new protocol version. [Recordings](../protocol/recordings/) describe observable behavior across that boundary.

## From speech to output

**Self** is the user's speech or typed text. **Peer** is other people's speech or a line received through [Direct Link](../src/puripuly_heart/core/crates/link/). Direct Link shares final Self transcripts, not audio or translations. The receiving app translates them. Its network helper lives in [native/p2p](../native/p2p/).

- **Missing sound:** distinguish [device capture](../src/puripuly_heart/core/crates/audio/) from a [listening session](../src/puripuly_heart/core/crates/listening/) and [recognition](../src/puripuly_heart/core/crates/recognition/). Stopping one channel need not unload a [local model](../src/puripuly_heart/core/crates/local/) still used by the other.
- **Right words, wrong line:** an audio segment, a recognition result and a [conversation turn](../src/puripuly_heart/core/crates/conversation/) can end at different times. A turn can change after [translation](../src/puripuly_heart/core/crates/translation/) starts. [Direct speech translation](../src/puripuly_heart/core/crates/direct/) bypasses the text route; typed text bypasses recognition.
- **Old text reappears:** cancelling work doesn't prevent a late answer. What matters is whether the answer still belongs to the current turn when it arrives. A correction can replace an unsent [chatbox](../src/puripuly_heart/core/crates/vrchat/) page, not one already sent.
- **Right text, wrong pixels:** the [caption scene](../src/puripuly_heart/core/crates/captions/) determines order and expiry. A second [Flutter window](../src/puripuly_heart/client/lib/captions/) or the [SteamVR renderer](../src/puripuly_heart/overlay/README.md) animates it. Redrawing a frame does not renew a line.

## Actions and consent

- **Puri:** [Relay](../services/agent-relay/README.md) requests a model response. The [app](../src/puripuly_heart/core/crates/puri/) presents a proposal and executes approved actions. Approval permits an attempt; it doesn't establish success. Sending a [support report](../PRIVACY.md#6-puri-assistant-and-voluntary-support-reports) is a separate decision.
- **Voice:** dictation in Puri chat is not a SteamVR [voice command](../src/puripuly_heart/core/crates/voice/). The [voice input process](../src/puripuly_heart/voice_input/) handles gestures, controller feedback and the private notice, separately from captions.
- **Photos:** offering an image does not authorize upload. The [photo request](../src/puripuly_heart/core/crates/photo/) and the renderer's presentation have separate lifetimes. Restoring a view need not send the photo again.
- **Accounts:** [Broker](../services/broker/README.md) can issue a credential without the app receiving, saving or activating it. It does not proxy the user's speech or ordinary translation traffic. See [services](../services/README.md) and [privacy](../PRIVACY.md) for what crosses the device boundary.
