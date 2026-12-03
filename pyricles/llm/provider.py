# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Final, override

import httpx2
from pydantic_ai.providers.openrouter import OpenRouterProvider

from pyricles.llm.tracing import record_on_chat_span

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from pydantic_ai.profiles import ModelProfile

HTTP_TIMEOUT: Final = httpx2.Timeout(connect=10.0, read=60.0, write=30.0, pool=30.0)


# Logfire's attribute name for a captured request body.
REQUEST_BODY_ATTRIBUTE: Final = "http.request.body.text"


async def record_request_body(request: httpx2.Request) -> None:
    """Record `request`'s body on the `chat` span of the model request sending it.

    The span's `gen_ai.input.messages` is Pydantic AI's view from before the provider's
    mapping, not what the model receives. A resent request shows its final body.
    """
    record_on_chat_span({REQUEST_BODY_ATTRIBUTE: request.content.decode()})


# Merged over the library's profile of every model on the provider; a model's own
# profile, like Gemma's, is merged over that in turn.
DEFAULT_PROFILE: Final[ModelProfile] = {
    # OpenRouter's profile leaves this off, so an agent run sends a system message past
    # the first as a `<system>` block in a user turn, and adds a sentence explaining
    # the tag.
    "supports_inline_system_prompts": True,
    # The library turns this on for open-weight slugs and then inserts a zero-width
    # joiner into every chat-template token (`<|im_start|>`) in a request's content,
    # direct requests included. With it off, the history is sent as written.
    "may_tokenize_special_tokens_in_content": False,
}


class DefaultProfileOpenRouterProvider(OpenRouterProvider):
    @staticmethod
    @override
    def model_profile(model_name: str) -> ModelProfile:
        return (OpenRouterProvider.model_profile(model_name) or {}) | DEFAULT_PROFILE


def create_provider(
    *,
    api_key: str,
    max_connections: int,
    transport: httpx2.AsyncBaseTransport | None = None,
) -> OpenRouterProvider:
    """Build the OpenRouter provider every model of a run shares.

    The provider builds the OpenAI SDK client, keeping the base URL, the missing-key
    check and the attribution headers; we supply only the HTTP client. `transport`
    exists for tests.
    """
    http_client = httpx2.AsyncClient(
        limits=httpx2.Limits(
            max_connections=max_connections,
            max_keepalive_connections=max_connections,
            keepalive_expiry=120.0,
        ),
        timeout=HTTP_TIMEOUT,
        transport=transport,
        event_hooks={"request": [record_request_body]},
    )
    return DefaultProfileOpenRouterProvider(api_key=api_key, http_client=http_client)


@asynccontextmanager
async def open_provider(
    *,
    api_key: str,
    max_connections: int,
    transport: httpx2.AsyncBaseTransport | None = None,
) -> AsyncGenerator[OpenRouterProvider]:
    """`create_provider`, closing its HTTP client on exit."""
    provider = create_provider(
        api_key=api_key, max_connections=max_connections, transport=transport
    )
    try:
        yield provider
    finally:
        await provider.client.close()
