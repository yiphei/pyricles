# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

from typing import TYPE_CHECKING

from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan

if TYPE_CHECKING:
    from collections.abc import Mapping

    from opentelemetry.util.types import AttributeValue


def record_on_chat_span(attributes: Mapping[str, AttributeValue]) -> None:
    """Set `attributes` on the current span when it is a model request's `chat` span.

    Without instrumentation the current span is whatever encloses the call, which must
    not be given a request's attributes.
    """
    span = trace.get_current_span()
    if not (isinstance(span, ReadableSpan) and span.is_recording()):
        return
    if (span.attributes or {}).get("gen_ai.operation.name") == "chat":
        span.set_attributes(attributes)
