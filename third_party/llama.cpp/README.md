# llama.cpp Windows runtime

The [Windows build](../../scripts/ci/build-native-release-artifacts.ps1) stages upstream CPU and Vulkan `llama-server.exe` builds and their libraries. Model weights are separate. For launch and backend selection see [Gemma](../../src/puripuly_heart/core/crates/gemma/).

Compare each upstream archive with its matching pin: [bundled runtimes](../../native/windows_host/upstream-inputs.json) or [on-demand CUDA downloads](../../src/puripuly_heart/core/crates/models/src/catalog.rs). An unpacked DLL or model file is not the archive.

Redistribution includes the [llama.cpp license](LICENSE) and the upstream LLVM OpenMP notice for `libomp.dll`. See the [third-party notices](../../src/puripuly_heart/data/THIRD_PARTY_NOTICES.txt).
