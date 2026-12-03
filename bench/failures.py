# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""Telling an external API failure apart from one the run itself is to blame for.

An external API error is a model API failure not caused by the inference arguments we
sent: rate limits, provider outages, dropped connections, a bad key or no credits, a
provider that ignored our settings. Every other exception is ours to act on: a request
whose messages, model slug, settings or provider pins the API judged bad, a model that
answers empty or gets filtered, and every bug in our code.
"""

from typing import TYPE_CHECKING, Final, cast

from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelHTTPError,
    UnexpectedModelBehavior,
)

from pyricles.llm.model import UnrequestedReasoningError
from pyricles.llm.request import RetriesExhaustedError

if TYPE_CHECKING:
    from collections.abc import Iterator

# Statuses by which the API judges the request's arguments: invalid parameters or a
# context too long, an unknown slug or a pinned provider not serving it, a body too
# large, unprocessable input. 403 and 404 are also judged by their body; see
# `_is_external_http_error`.
ARGUMENT_FAULT_STATUSES: Final = frozenset({400, 404, 413, 422})
# OpenRouter answers a moderation or guardrail flag on the input with a 403 whose
# metadata carries these keys; its other 403s (a spent key or workspace budget,
# missing permissions) are about the account.
CONTENT_FLAG_METADATA_KEYS: Final = frozenset({"flagged_input", "reasons"})
# The same flag when only the message text survives (an error inside a 200 body).
CONTENT_FLAG_MESSAGE_MARKER: Final = "flagged"
# OpenRouter answers a request no endpoint may serve with a 404 listing why each was
# excluded; a reason with this suffix is an account setting (e.g. the privacy setting
# that bars free models), not the request's model slug or provider pins.
ACCOUNT_REASON_SUFFIX: Final = "-by-account"


def is_external_api_error(exc: BaseException) -> bool:
    """Whether `exc` ended the run through an external API failure.

    The first model error in `exc` or its explicit `__cause__` chain decides; if there
    is none, the failure is ours. The implicit `__context__` is not followed, so a bug
    raised while handling a 429 still counts as ours. An exception group is external
    only if every member is.
    """
    for link in _iter_chain(exc):
        verdict = _classify(link)
        if verdict is not None:
            return verdict
    return False


def _iter_chain(exc: BaseException) -> Iterator[BaseException]:
    seen: set[int] = set()
    link: BaseException | None = exc
    while link is not None and id(link) not in seen:
        seen.add(id(link))
        yield link
        link = link.__cause__


def _classify(exc: BaseException) -> bool | None:
    """Whether `exc` is external, or None when it is no model error at all."""
    match exc:
        case BaseExceptionGroup():
            return all(is_external_api_error(member) for member in exc.exceptions)
        case ModelHTTPError():
            return _is_external_http_error(exc)
        case ModelAPIError() | UnrequestedReasoningError():
            return True
        case RetriesExhaustedError():
            return all(_is_external_attempt(failure) for failure in exc.failures)
        case _:
            # Raised by the agent itself, e.g. when a model keeps misusing a tool.
            return False if isinstance(exc, UnexpectedModelBehavior) else None


def _is_external_attempt(failure: Exception | None) -> bool:
    """Whether one failed attempt of `request()` was the API's fault. An empty
    response (None), filtered or not, is the model's."""
    # A timeout of `request()`'s own per-attempt bound, a dropped connection, or a
    # provider body that did not parse.
    return isinstance(failure, (TimeoutError, ModelAPIError, UnexpectedModelBehavior))


def _is_external_http_error(exc: ModelHTTPError) -> bool:
    match exc.status_code:
        case 403:
            return not _is_content_flag(exc.body)
        case 404:
            return _is_account_ineligibility(exc.body)
        case status:
            return status not in ARGUMENT_FAULT_STATUSES


def _is_content_flag(body: object) -> bool:
    if isinstance(body, str):
        return CONTENT_FLAG_MESSAGE_MARKER in body.lower()
    return not CONTENT_FLAG_METADATA_KEYS.isdisjoint(_get_metadata(body))


def _is_account_ineligibility(body: object) -> bool:
    reasons = _get_metadata(body).get("ineligibility_reasons")
    if not isinstance(reasons, list) or not reasons:
        return False
    return all(
        isinstance(entry, dict)
        and str(cast("dict[str, object]", entry).get("reason", "")).endswith(
            ACCOUNT_REASON_SUFFIX
        )
        for entry in cast("list[object]", reasons)
    )


def _get_metadata(body: object) -> dict[str, object]:
    if not isinstance(body, dict):
        return {}
    metadata = cast("dict[str, object]", body).get("metadata")
    return cast("dict[str, object]", metadata) if isinstance(metadata, dict) else {}
