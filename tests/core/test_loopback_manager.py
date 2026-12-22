from __future__ import annotations

import threading
import time
from types import SimpleNamespace

from puripuly_heart.core.audio.loopback_manager import (
    close_loopback_manager,
    open_loopback_manager,
)


def test_concurrent_callers_never_start_or_stop_the_library_together():
    inside = threading.Lock()
    overlaps = []

    def exclusive():
        if not inside.acquire(blocking=False):
            overlaps.append(threading.get_ident())
            return
        time.sleep(0.005)
        inside.release()

    class Manager:
        def __init__(self):
            exclusive()

        def terminate(self):
            exclusive()

    library = SimpleNamespace(PyAudio=Manager)

    def enumerate_devices():
        for _ in range(4):
            close_loopback_manager(open_loopback_manager(library))

    threads = [threading.Thread(target=enumerate_devices) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert overlaps == []
