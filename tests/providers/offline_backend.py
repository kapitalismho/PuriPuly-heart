from dataclasses import dataclass, field
from functools import partial

import numpy as np

from puripuly_heart.core.local_asr.local_stt_assets import KANARIA_JAPANESE_MODEL_ID
from puripuly_heart.core.owned_thread import run_owned_thread_call
from puripuly_heart.providers.stt.local_session import LocalOfflineSTTBackend


class StubDecodeError(RuntimeError):
    pass


@dataclass(slots=True)
class OfflineBackendStub(LocalOfflineSTTBackend):
    model_id: str = field(default=KANARIA_JAPANESE_MODEL_ID, init=False)
    provider_id: str = field(default="local_kanaria_ja", init=False)

    def _create_recognizer(self) -> object:
        raise AssertionError("Test did not provide a recognizer")

    async def _load_resource(self) -> object:
        return await run_owned_thread_call(self._create_recognizer)

    def _decode_f32_sync(self, recognizer: object, samples: np.ndarray) -> str:
        stream = recognizer.create_stream()
        stream.accept_waveform(16000, samples)
        recognizer.decode_stream(stream)
        return str(getattr(getattr(stream, "result", None), "text", "")).strip()

    async def _decode_owned(self, samples_f32: np.ndarray) -> str:
        recognizer = await self._ensure_recognizer()
        try:
            return await run_owned_thread_call(
                partial(self._decode_f32_sync, recognizer, samples_f32)
            )
        except Exception as exc:
            self._failed_recognizer = True
            raise StubDecodeError(str(exc)) from exc
