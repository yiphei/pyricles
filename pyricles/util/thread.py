# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""A shared asyncio event loop running in a background daemon thread.

Synchronous callers submit coroutines to it with
`asyncio.run_coroutine_threadsafe(coro, thread.loop)`.
"""

import asyncio
import threading
from typing import Final

_STARTUP_TIMEOUT_SECONDS: Final = 5.0

loop: asyncio.AbstractEventLoop | None = None
loop_thread: threading.Thread | None = None


def start_event_loop(loop_started: threading.Event) -> None:
    global loop  # noqa: PLW0603
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.call_soon(loop_started.set)
    loop.run_forever()


def setup_async_runtime() -> None:
    global loop_thread  # noqa: PLW0603
    loop_started = threading.Event()
    loop_thread = threading.Thread(
        target=start_event_loop, args=(loop_started,), daemon=True
    )
    loop_thread.start()
    if not loop_started.wait(timeout=_STARTUP_TIMEOUT_SECONDS):
        raise RuntimeError(
            f"async runtime did not start within {_STARTUP_TIMEOUT_SECONDS}s"
        )


def shutdown_async_runtime() -> None:
    global loop, loop_thread  # noqa: PLW0603
    if loop is not None and loop_thread is not None:
        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join()
        loop.close()
    loop = None
    loop_thread = None
