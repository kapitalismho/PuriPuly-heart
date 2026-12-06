from __future__ import annotations

from pathlib import Path

from puripuly_heart.runtime_layout import current_runtime_layout

SILERO_VAD_VERSION = "6.3"
SILERO_VAD_RESOURCE_RELATIVE_PATH = "data/vad/silero_vad.onnx"
SILERO_VAD_RESOURCE_SHA256 = "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"


def bundled_silero_vad_onnx_path() -> Path:
    model_path = current_runtime_layout().package_resource(SILERO_VAD_RESOURCE_RELATIVE_PATH)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Bundled Silero VAD model missing: {SILERO_VAD_RESOURCE_RELATIVE_PATH}"
        )
    return model_path
