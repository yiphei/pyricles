# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from typing import TYPE_CHECKING, Never

from pyricles.util.undefined import UNDEFINED, Undefinable

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine, Generator

# Child tasks inherit the context, so shields inside them apply to the ancestor.
_current_custom_task: ContextVar[CustomTask[object] | None] = ContextVar(
    "_current_custom_task", default=None
)


# `T` is inferred covariant because no method besides `__init__` takes a `T` argument,
# which lets `_current_custom_task` hold any `CustomTask[T]` as a `CustomTask[object]`.
class CustomTask[T]:
    """A wrapper around asyncio.Task with shield-aware cancellation."""

    def __init__(self, coro: Coroutine[object, Never, T]) -> None:
        self._shield_depth = 0
        self._cancel_requested = False
        self._shield_exit_event = asyncio.Event()
        self._shield_exit_event.set()
        self._coro: Coroutine[object, Never, T] | None = coro
        self._task: asyncio.Task[T] = asyncio.create_task(self._run_with_context(coro))

    # Generic in its own `R` (always `T` in practice): taking a `T` argument here
    # would make `T` invariant.
    async def _run_with_context[R](self, coro: Coroutine[object, Never, R]) -> R:
        token = _current_custom_task.set(self)
        try:
            return await coro
        finally:
            _current_custom_task.reset(token)
            self._coro = None

    def __del__(self) -> None:
        """Close the coroutine if it never ran, avoiding a 'never awaited' warning."""
        if self._coro is not None:
            self._coro.close()

    def _check_same_event_loop(self) -> None:
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            raise RuntimeError(
                "safe_cancel() must be called from within an async context "
                "(i.e., from a running event loop)"
            ) from None

        task_loop = self._task.get_loop()
        if running_loop is not task_loop:
            raise RuntimeError(
                "safe_cancel() must be called from the same event loop that "
                "the task is running on. Cross-thread cancellation is not supported. "
                f"Task loop: {task_loop}, current loop: {running_loop}"
            )

    async def safe_cancel(self) -> Undefinable[T]:  # noqa: C901, PLR0912
        """Cancel the task once it is outside any shield, then await it.

        Returns the task's result if it completed before the cancellation took
        effect, else UNDEFINED. Must be called from the task's event loop, and not
        from within the task itself (which would deadlock).
        """
        self._check_same_event_loop()
        current_task = asyncio.current_task()
        if current_task is None:
            raise RuntimeError("safe_cancel() must be called from within an async task")
        if current_task is self._task:
            raise RuntimeError(
                "Cannot call safe_cancel() from within the same task - "
                "this would deadlock. Use 'return' or 'raise' to exit early instead."
            )
        upstream_cancels: list[asyncio.CancelledError] = []

        if not self.done():
            self._cancel_requested = True

            if self._shield_depth == 0:
                self.cancel()
            else:
                while not self._shield_exit_event.is_set():
                    try:
                        await self._shield_exit_event.wait()
                    except asyncio.CancelledError as e:
                        upstream_cancels.append(e)
                        current_task.uncancel()

        task_was_cancelled = False
        while True:
            try:
                await self
                break
            except asyncio.CancelledError as e:
                current_task_is_cancelling = current_task.cancelling() > 0
                if current_task_is_cancelling:
                    # An upstream cancellation, not the inner task's.
                    upstream_cancels.append(e)
                    current_task.uncancel()
                else:
                    task_was_cancelled = True
                    break

        if upstream_cancels:
            for cancel_error in upstream_cancels:
                msg = cancel_error.args[0] if cancel_error.args else None
                current_task.cancel(msg)
            raise upstream_cancels[0]

        if task_was_cancelled:
            return UNDEFINED

        return self._task.result()

    def _increment_shield(self) -> None:
        self._shield_depth += 1
        self._shield_exit_event.clear()

    def _decrement_shield(self) -> None:
        self._shield_depth -= 1
        if self._shield_depth < 0:
            raise RuntimeError(
                "Shield depth underflow - mismatched increment/decrement"
            )

        if self._shield_depth == 0:
            self._shield_exit_event.set()
            if self._cancel_requested and not self.done():
                self.cancel()

    def cancel(self, msg: str | None = None) -> bool:
        """Cancel the underlying task immediately (does not respect shields)."""
        return self._task.cancel(msg)

    def done(self) -> bool:
        return self._task.done()

    def cancelled(self) -> bool:
        return self._task.cancelled()

    def get_coro(self) -> Coroutine[object, Never, T] | None:
        return self._task.get_coro()

    def add_done_callback(self, fn: Callable[[asyncio.Task[T]], object]) -> None:
        self._task.add_done_callback(fn)

    def __await__(self) -> Generator[object, None, T]:
        return self._task.__await__()


def custom_task[T, **P](
    coro_func: Callable[P, Coroutine[object, Never, T]],
) -> Callable[P, CustomTask[T]]:
    """Make calling the coroutine function schedule it as a CustomTask."""

    @wraps(coro_func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> CustomTask[T]:
        coro = coro_func(*args, **kwargs)
        return CustomTask(coro)

    return wrapper


@contextmanager
def asyncio_cancellation_shield() -> Generator[None]:
    """Defer safe_cancel() on the nearest ancestor CustomTask until the block exits.

    Usable in a CustomTask or any asyncio.Task descended from one. It does NOT stop
    direct .cancel() calls, on the CustomTask or on any intermediate/child task; combine
    with asyncio.shield() to fully protect a specific awaitable.
    """
    ancestor_custom_task = _current_custom_task.get()
    if ancestor_custom_task is None:
        raise RuntimeError(
            "asyncio_cancellation_shield() can only be used from within a CustomTask "
            "or a descendant asyncio.Task of a CustomTask"
        )

    # Callbacks are synchronous and the shield semantics are unclear there.
    if asyncio.current_task() is None:
        raise RuntimeError(
            "asyncio_cancellation_shield() cannot be used from an event loop callback. "
            "It must be called from within an asyncio.Task."
        )

    ancestor_custom_task._increment_shield()  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    try:
        yield
    finally:
        ancestor_custom_task._decrement_shield()  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
