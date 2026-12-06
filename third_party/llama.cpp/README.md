# llama.cpp Windows runtime

The Windows distribution stages the upstream CPU and Vulkan `llama-server.exe` builds and their DLLs. Model weights are provisioned separately. For a missing server, check the [installed runtime layout](../../native/windows_host/artifact-layout.json); for a model-loading or launch issue, start at the [managed runtime](../../src/puripuly_heart/core/local_translation/runtime.py).

The [runtime profile](../../src/puripuly_heart/core/local_translation/runtime_profile.py) records the upstream commit, archive names, sizes and SHA-256 pins used by the build. The release selected here is [ggml-org/llama.cpp b12774](https://github.com/ggml-org/llama.cpp/releases/tag/b12774); compare the archive for the selected backend, not a model or an unpacked DLL, against those pins. The older [b11537 release](https://github.com/ggml-org/llama.cpp/releases/tag/b11537) identifies a previous distribution.

Redistribution includes the [llama.cpp license](LICENSE) and the upstream LLVM OpenMP notice for `libomp.dll`. See the application's [third-party notices](../../src/puripuly_heart/data/THIRD_PARTY_NOTICES.txt).
