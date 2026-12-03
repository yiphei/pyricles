# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

import asyncio
from typing import TYPE_CHECKING, Final

from pydantic_ai.direct import model_request
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelHTTPError,
    UnexpectedModelBehavior,
)
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
)

from pyricles.llm.config import FLEX_ATTEMPT_TIMEOUT_S, is_flex_requested

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pydantic_ai.models import Model, ModelRequestParameters
    from pydantic_ai.settings import ModelSettings

EMPTY_RESPONSE_CORRECTION: Final = (
    'You returned an empty response ("null" or ""), which is disallowed.'
    " Please try again."
)

# Statuses that mean "not now" rather than "not this request".
TRANSIENT_HTTP_STATUSES: Final = frozenset({429, 502, 503, 529})
# Pauses before each resend of a transiently refused attempt. Long, as the SDK's own
# quick retries have already failed by then.
TRANSIENT_HTTP_BACKOFFS_S: Final = (5.0, 15.0, 45.0, 90.0)


class RetriesExhaustedError(Exception):
    """Every attempt ended empty, timed out, or failed without an HTTP status.

    `failures` holds each attempt's outcome in order: the exception it raised, or None
    for an empty response. `__cause__` is only the last attempt's exception.
    """

    def __init__(self, message: str, failures: Sequence[Exception | None]) -> None:
        super().__init__(message)
        self.failures: tuple[Exception | None, ...] = tuple(failures)


def is_empty_response(response: ModelResponse) -> bool:
    return not any(
        isinstance(part, ToolCallPart)
        or (isinstance(part, TextPart) and part.content.strip())
        for part in response.parts
    )


async def request(
    model: Model,
    messages: Sequence[ModelMessage],
    *,
    settings: ModelSettings | None = None,
    params: ModelRequestParameters | None = None,
    retries: int = 3,
    timeout_s: float = 60.0,
    instrument: bool | None = None,
) -> ModelResponse:
    """One model call, retried on an empty, timed-out or malformed response.

    `timeout_s` bounds a whole attempt, including the OpenAI SDK's own retries of
    transient HTTP failures. An HTTP error in `TRANSIENT_HTTP_STATUSES` is resent
    after a pause, `TRANSIENT_HTTP_BACKOFFS_S` times at most (or after the response's
    `Retry-After`, if longer), without spending `retries`; any other HTTP error
    propagates, as do reasoning-guard failures.

    Settings that ask for the flex tier add `FLEX_ATTEMPT_TIMEOUT_S` to each attempt's
    bound, which `FlexFallbackModel` may spend on flex before resending.

    An empty response is retried with a corrective exchange appended; everything else
    with identical messages, which keeps the prompt-cache prefix.

    `instrument` is passed to `model_request`; set it to False when the caller's own
    tracing already covers the call.
    """
    attempt_timeout_s = timeout_s
    if is_flex_requested(settings):
        attempt_timeout_s += FLEX_ATTEMPT_TIMEOUT_S
    attempt_messages = list(messages)
    failures: list[Exception | None] = []
    transient_backoffs = iter(TRANSIENT_HTTP_BACKOFFS_S)
    attempts_left = retries + 1
    while attempts_left > 0:
        try:
            async with asyncio.timeout(attempt_timeout_s):
                response = await model_request(
                    model,
                    attempt_messages,
                    model_settings=settings,
                    model_request_parameters=params,
                    instrument=instrument,
                )
        except ModelHTTPError as e:
            if e.status_code not in TRANSIENT_HTTP_STATUSES:
                raise
            backoff_s = next(transient_backoffs, None)
            if backoff_s is None:
                raise
            await asyncio.sleep(max(backoff_s, e.retry_after or 0.0))
            continue
        except (TimeoutError, ModelAPIError, UnexpectedModelBehavior) as e:
            attempts_left -= 1
            failures.append(e)
            continue
        attempts_left -= 1
        if not is_empty_response(response):
            return response
        failures.append(None)
        attempt_messages += [
            ModelResponse(parts=[TextPart("null")]),
            ModelRequest.user_text_prompt(EMPTY_RESPONSE_CORRECTION),
        ]
    raise RetriesExhaustedError(
        f"no usable response after {retries + 1} attempts", failures
    ) from (failures[-1] if failures else None)
