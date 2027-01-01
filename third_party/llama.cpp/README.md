# llama.cpp Windows runtime

The [Windows build](../../scripts/ci/build-native-release-artifacts.ps1) stages `llama-server.exe` and its libraries once, from the upstream Vulkan archive. Model weights are separate. For launch and backend selection see [Gemma](../../src/puripuly_heart/core/crates/gemma/).

`ggml-vulkan.dll` sits alone in `vulkan/`. Only the Vulkan server starts with that working folder, so the CPU server never loads Vulkan. This relies on llama.cpp searching the working folder for backends, which no automatic check covers. After changing the pinned version, confirm in the running app that Gemma translates on Vulkan and that the CPU server has not loaded `ggml-vulkan.dll`.

Compare each upstream archive with its matching pin: [bundled runtimes](../../native/windows_host/upstream-inputs.json) or [on-demand CUDA downloads](../../src/puripuly_heart/core/crates/models/src/catalog.rs). An unpacked DLL or model file is not the archive.

Redistribution includes the [llama.cpp license](LICENSE) and the upstream LLVM OpenMP notice for `libomp.dll`. See the [third-party notices](../../src/puripuly_heart/data/THIRD_PARTY_NOTICES.txt).
