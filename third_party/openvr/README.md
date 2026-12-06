# Vendored OpenVR runtime DLL

This directory vendors the Windows x64 OpenVR client runtime DLL bundled with PuriPuly Heart.

- Upstream pin: `ValveSoftware/openvr@v2.15.6`
- DLL source: `https://raw.githubusercontent.com/ValveSoftware/openvr/v2.15.6/bin/win64/openvr_api.dll`
- LICENSE source: `https://raw.githubusercontent.com/ValveSoftware/openvr/v2.15.6/LICENSE`
- Pinned SHA256: `bab8ac6ef64e68a9ca53315b0014d131088584b2efdfa6db511d67ec03cfcb4a`

The DLL and [checksum sidecar](win64/openvr_api.dll.sha256) travel together. For a startup integrity error, compare the **staged** DLL with the [runtime validator's trusted pin](../../src/puripuly_heart/core/overlay/openvr_vendor.py); finding a system SteamVR installation does not identify the DLL in the app's payload.

The [Windows builder](../../scripts/ci/build-native-experimental.ps1) stages the app-private copy. The [license](LICENSE) and the application's [third-party notices](../../src/puripuly_heart/data/THIRD_PARTY_NOTICES.txt) accompany redistribution.
