# SteamVR overlay

The [core](../core/crates/captions/) decides which lines belong in a scene and when they expire. This executable animates and submits the scene to SteamVR. Desktop captions use [Flutter](../client/lib/captions/) instead. The private voice notice belongs to [voice input](../voice_input/), not the caption scene.

For missing or stale frames, distinguish the scene, the [renderer contract](../core/crates/messages/src/renderer.rs) on standard input and output, and what the compositor shows. Compatibility mode can repeat a settled frame without extending the caption's life. A successful submission does not prove visibility.

## Offline rendering

The [photo request](../core/crates/photo/) controls upload and which response is current. To isolate the pixels, reuse the same image and translated blocks with `PuriPulyHeartOverlay.exe --role photo --offline <job.json>`. The [job](src/photo/offline.rs) needs the segmentation model, ONNX Runtime and rendering fonts. Boxes use original image pixels even when processing a scaled image.

Compare `original.png` with `erased.png` for masking, then `erased.png` with `composite.png` for typesetting. Check the [font catalog](../data/photo-fonts.txt) if a missing or invalid face caused fallback. This exercise needs no provider or headset and says nothing about wrist interaction.

## Build and verification

With the [Windows toolchain](../../../docs/verification.md#running-from-source), build from here using `cargo build --locked --release --bin PuriPulyHeartOverlay`. A short `--target-dir` helps with Windows path limits. For a source run, stage the executable in the repository's `build/overlay/`. The core checks freshness and the [vendored OpenVR runtime](../../../third_party/openvr/README.md).

Verify the fonts the process actually loads: installed data lives under `app/puripuly_heart/data/`, standalone data under `puripuly_heart/data/` beside the executable. For [compositor checks](../../../docs/verification.md#steamvr-without-a-physical-headset), build `--example null_mirror` instead of the binary. Add `--example null_controllers` for virtual hands; keep the DLL beside the probe.
