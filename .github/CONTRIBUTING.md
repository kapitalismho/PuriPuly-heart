# Contributing to PuriPuly Heart

Start with [Development](../README.md#development) for setup and run commands. Use the [architecture](../docs/architecture.md) for system boundaries and [issues](https://github.com/kapitalismho/PuriPuly-heart/issues) for questions and proposals.

## Making a Change

1. Discuss large or cross-component changes in an issue first.
2. Create a descriptive branch and keep the change focused.
3. Update affected tests and documentation; run the relevant checks.
4. Open a pull request against `dev` with the scope, verification evidence, and known limits.

## PR verification

The [PR workflow](workflows/pr-ci.yml) owns check commands, tool versions, and test selections. The [Flutter client workflow](workflows/flutter-client.yml) does the same for [`src/puripuly_heart/client/`](../src/puripuly_heart/client/): run `flutter analyze` and `flutter test` there with the pinned Flutter version. New tests must belong to a declared selection. Use `--locked` for verification; do not regenerate `uv.lock` during checks.

Test observable behavior with isolated state. External integrations require their own setup. Synthetic checks do not establish real device, model, or installed-product behavior; report what actually ran and any verification gaps.

Maintained repository tools are tracked under [`scripts/ci/`](../scripts/ci/) and [`scripts/release/`](../scripts/release/); reusable ASR benchmarks live under [`benchmarks/asr/`](../benchmarks/asr/README.md). These tool directories do not need ignore-rule allowlists. Put new disposable or personal scripts in ignored `scripts/local/` or `.tmp/`, never credentials in maintained tools. Existing root-level personal scripts remain individually ignored until their ownership is resolved.

Cloud services are sibling projects at [`services/broker/`](../services/broker/README.md) and [`services/agent-relay/`](../services/agent-relay/README.md), outside the Python package. The development-only [`benchmarks/chatbot/`](../benchmarks/chatbot/README.md) owns chatbot measurements. Follow the service guides when preserving ignored Wrangler state and regenerating workspace dependency links after a checkout layout change.

Application-owned translation templates, target-language rules, and language-pair examples live in [`src/puripuly_heart/data/prompts/`](../src/puripuly_heart/data/prompts/). Keep prompt contents and provider/language selection intact during resource-only changes. [`#70`](https://github.com/kapitalismho/PuriPuly-heart/issues/70) remains open for target-language rule contributions. `PURIPULY_HEART_PROMPTS_DIR` still selects an external prompt directory; saved user overrides remain user data, not bundled assets.

Native upgrade cleanup removes old `app/prompts/` defaults only when their size and hash match the packaged resources. Modified or unrecognized old files and root user `prompts/` are preserved; retained files are not implicit runtime fallbacks.

The [HTTP extension guide](../docs/http-extensions/index.md), [schema](../docs/http-extensions/http-extension.schema.json), and [example](../docs/http-extensions/examples/mymemory.json) are grouped under `docs/http-extensions/`. The native build copies that example to the unchanged installed `examples/http_extensions/` location. User extension discovery stays in the user's `http_extensions` directory.

## Client protocol

The [messages crate](../native/core/crates/messages/src/) defines everything a client can see and do, and what the Rust core tells the caption renderer. [`client.schema.json`](../src/puripuly_heart/data/protocol/client.schema.json), [`renderer.schema.json`](../protocol/renderer.schema.json) and the Python and Dart types are generated from it; do not edit them. After changing the crate, regenerate the files and commit them together. This needs the [pinned Rust toolchain](../rust-toolchain.toml):

```powershell
uv run --locked --extra dev python scripts/protocol/generate.py
```

A test fails when the types do not match the schemas; `--check` also compares the schemas with the crate. Raise `PROTOCOL_VERSION` in the crate when an existing client could no longer work with the change. Run the [reference recordings](../docs/verification.md#clients) after changing core behavior, and record again only when the new behavior is intended.

## Native ASR worker builds

Use CMake 3.19 or newer, the Windows Vulkan SDK, and the supported build entry point:

```powershell
$env:VULKAN_SDK = "C:\VulkanSDK\<installed-version>"
pwsh -File scripts/ci/build-asr-worker-release.ps1 -TargetDir build/asr-worker-cargo -OutputDir build/asr_worker
```

This entry point applies the required upstream patches. Review the [Fun-ASR language overlay](../native/asr_worker/cmake/funasr-language.cmake) when changing the transcribe.cpp pin; do not bypass it with a plain Cargo build.

## Kanaria ASR worker builds

The Japanese CPU model runs in a separate worker with its own pinned ONNX Runtime. Build and stage it with:

```powershell
pwsh -File scripts/ci/build-kanaria-asr-worker-release.ps1
```

The script verifies the pinned ONNX Runtime archive and places `PuriPulyHeartKanariaASRWorker.exe` and `onnxruntime.dll` in `build/kanaria_asr_worker/`, where a source checkout looks for them. Install the Japanese model separately through local ASR setup.

## Releases

1. Synchronize versions in `pyproject.toml`, `src/puripuly_heart/__init__.py`, `installer/application-identity.iss`, `native/overlay/Cargo.toml`, `native/voice_input/Cargo.toml`, `native/asr_worker/Cargo.toml`, and `native/kanaria_asr_worker/Cargo.toml`.
2. Create and push a `vMAJOR.MINOR.PATCH` tag for that commit. Pushing the tag does not start a build.
3. In GitHub Actions, open [Native Release](workflows/release-native.yml) and open the **Run workflow** menu. Choose `dev` in the **Branch** dropdown, enter the existing release tag in the `tag` field, and click **Run workflow**. The workflow builds the verified tag commit, not the tip of `dev`, and attaches the Windows installer to a draft release.
4. After the workflow succeeds, review the draft and publish it separately. Never move a published release tag; ship fixes under a new version.
