# Native Overlay

One Windows executable serves SteamVR captions and photo translation. The Flutter app draws [desktop captions](../../docs/architecture.md#captions-and-reading-aids). For **caption text or expiry**, start at the [presenter](../../src/puripuly_heart/core/overlay/presenter.py); for **incorrect motion or stale VR pixels**, start at the [native runtime](src/runtime.rs).

## Compatibility Boundary

The authenticated bridge sends current captions and expiry deadlines. The native runtime animates and submits frames to OpenVR. Smooth motion defaults to Wide Max (3072 pixels wide with corrected texel aspect) and falls back to H2 (1536 pixels wide with square texels) if SteamVR cannot apply the correction. **VR (Compatibility Mode)** can resubmit the settled image once without extending caption lifetime.

The [Rust core](../../docs/architecture.md#rust-core) starts the same executable without a bridge or manifest file. It exchanges one JSON message per line over standard input and output; the shared [renderer messages](../core/crates/messages/src/renderer.rs) define them and [pipe.rs](src/pipe.rs) reads them.

For a wire change, compare the [Python protocol](../../src/puripuly_heart/core/overlay/protocol.py) with the [native bridge](src/bridge.rs). For a startup change, compare the [Python manifest](../../src/puripuly_heart/core/overlay/manifest.py) with the [native manifest](src/manifest.rs). The default caption manifest can run without the compatibility option; explicitly requesting it requires a child that understands it.

## Photo Runtime Boundary

The photo child prepares images and composites translated blocks. The [Python owner](../../src/puripuly_heart/core/photo/lifecycle.py) controls the authorized pull, the provider request, and whether its result is still current. When only pixels are wrong, reuse a known image and translation instead of sending a new request. When the wrist offer or pull is wrong, exercise the live [photo bridge](../../src/puripuly_heart/core/photo/bridge.py) and headset interaction instead.

### Offline Rendering

From a staged overlay directory, render a supplied job with:

```powershell
.\PuriPulyHeartOverlay.exe --role photo --offline C:\work\photo-job.json
```

The [job reader](src/photo/offline.rs) takes the original image, output directory, local segmentation model, ONNX Runtime DLL, translated [blocks](src/photo/state.rs), and an optional `target_language` for the translation, which selects the bundled font face. Boxes use corners in **original image pixels**, even when the working image is scaled. [Windows Setup](../../installer/photo-model.iss) provisions the model for the app; a standalone run needs its own accessible model/runtime paths and rendering fonts.

Bold and rounded blocks need extra faces. Bold uses the [cataloged](../../src/puripuly_heart/data/photo-fonts.txt) file in the bundled `fonts/photo/` or `PURIPULY_PHOTO_FONT_DIR`, used only when its size and SHA-256 match; rounded reuses the bundled UI fonts. A missing face renders the bundled one.

Compare `original.png` with `erased.png` to investigate masking, then `erased.png` with `composite.png` for typesetting. `metadata.json` describes the resulting render. These artifacts let two builds process identical input on a Windows graphics device without a live provider or OpenVR session. For physical presentation, see [image verification](../../docs/verification.md#image-translation).

## Build and Verification

From the repository root on Windows, build the executable with the [pinned Rust toolchain](../../rust-toolchain.toml), Visual Studio C++ tools and Windows SDK. A short target path avoids MSBuild path limits:

```powershell
$target = Join-Path $env:TEMP 'ovt'
cargo build --locked --manifest-path native/overlay/Cargo.toml --release --bin PuriPulyHeartOverlay --target-dir $target
```

For a source launch, stage `$target/release/PuriPulyHeartOverlay.exe` in `build/overlay/`, with the [OpenVR DLL and checksum sidecar](../../third_party/openvr/win64/) beside it. For an isolated renderer, place the five bundled fonts from `src/puripuly_heart/data/fonts/` ([Noto Sans CJK](../../third_party/noto-sans-cjk/README.md) plus [Noto Sans, Arabic, Devanagari and Thai](../../third_party/noto-sans/README.md)) in `puripuly_heart/data/fonts/` relative to its executable. The installed layout uses `app/puripuly_heart/data/fonts/`, which the renderer checks first; a missing file only moves its languages to system fonts. [Release packaging](../../.github/workflows/release-native.yml) assembles the installed layout. Rendered pixels are checked through [offline rendering](#offline-rendering) and the [SteamVR Null Driver](../../docs/verification.md#steamvr-without-a-physical-headset), not by CI.

To identify which contract the staged executable advertises, run `.\PuriPulyHeartOverlay.exe --check-startup-contract` for captions or `.\PuriPulyHeartOverlay.exe --role photo --check-startup-contract` for photos. These queries report capabilities without drawing anything.
