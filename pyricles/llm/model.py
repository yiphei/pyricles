# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

import asyncio
import time
from collections.abc import Callable
from dataclasses import replace
from decimal import Decimal
from functools import cache
from typing import TYPE_CHECKING, Final, cast, override

import httpx2
from pydantic_ai._capability_parts import render_capability_parts
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError
from pydantic_ai.messages import ThinkingPart
from pydantic_ai.models import Model
from pydantic_ai.models.openrouter import OpenRouterModel, OpenRouterModelSettings
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.profiles import InlineDefsJsonSchemaTransformer
from pydantic_ai.settings import merge_model_settings

# Runtime imports, not `TYPE_CHECKING` ones: pydantic evaluates `ModelFactory` when it
# builds the schema of a model with a field of that type.
from pyricles.llm.config import (
    FLEX_ATTEMPT_TIMEOUT_S,
    OpenRouterSlug,
    is_flex_requested,
    is_reasoning_requested,
    reject_banned_setting_keys,
)
from pyricles.llm.provider import HTTP_TIMEOUT
from pyricles.llm.routing import DEFAULT_PROVIDER_ROUTING
from pyricles.llm.tracing import record_on_chat_span

if TYPE_CHECKING:
    from pydantic_ai.messages import ModelMessage, ModelResponse
    from pydantic_ai.models import ModelRequestParameters
    from pydantic_ai.profiles import ModelProfile
    from pydantic_ai.providers.openrouter import OpenRouterProvider
    from pydantic_ai.settings import ModelSettings

# Not in `DEFAULT_SETTINGS`: `ReasoningGuardModel` adds it to each request that takes
# it, and the wrapped model would put it back on the others.
DEFAULT_TEMPERATURE: Final = 0.0
DEFAULT_SETTINGS: Final[OpenRouterModelSettings] = {
    # Not unified `thinking=False`, which would send `{"effort": "none"}`.
    "openrouter_reasoning": {"enabled": False},
    "openrouter_usage": {"include": True},
    # Anthropic's and Google's models cache only what a request marks; the library
    # adds `cache_control` only for their slugs.
    "openrouter_cache_instructions": True,
    "openrouter_cache_messages": True,
    "openrouter_cache_tool_definitions": True,
}

# Pydantic AI gives every `google/` slug its Gemini profile, whose schema transformer
# writes a nullable field as `{"type": T, "nullable": true}`. Gemma's OpenAI-style
# hosts take plain JSON Schema: many ignore `nullable` and return the text "null" for
# a null field. Drop this once Pydantic AI stops resolving Gemma to that transformer.
GEMMA_SLUG_PREFIX: Final = "google/gemma-"
GEMMA_PROFILE: Final[ModelProfile] = {
    "json_schema_transformer": InlineDefsJsonSchemaTransformer
}

# OpenRouter's variant that sorts every eligible endpoint by price, flex ones included;
# `service_tier: "flex"` instead tries flex first even when standard is cheaper. It
# keeps to `openrouter_provider.only`, and a busy (429) flex endpoint falls to the
# next-cheapest. Appended last: of stacked suffixes, the last routing one wins.
PRICE_FLOOR_SUFFIX: Final = ":floor"


class UnrequestedReasoningError(Exception):
    """The response carried reasoning although the request disabled it."""


class ReasoningGuardModel(WrapperModel):
    """Fails any request whose response reasons when reasoning was not requested.

    A wrapper, not a check in `request()`, so helper-prompt Agents get it too.

    It also sends `DEFAULT_TEMPERATURE` where the request takes it. The library drops
    `temperature`, with a UserWarning, from any request it believes reasons. It decides
    that from `openai_reasoning_effort` and `thinking` (both banned here), never from
    `openrouter_reasoning`, so on a model that reasons by default it would drop
    `temperature` even with reasoning off. Hence:
    - With reasoning off, the wrapper sets `thinking=False`, so the library keeps
      `temperature`. The body is unchanged, as `openrouter_reasoning` wins over
      `thinking` there.
    - On an OpenAI reasoning profile with reasoning on, or one that cannot turn
      reasoning off, `temperature` is not added, since the library would only drop it.

    Streaming (`request_stream`) gets none of this.
    """

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        # The direct API passes the caller's settings unmerged and an Agent passes them
        # already merged with ours; merging again is a no-op in the second case.
        merged_settings = merge_model_settings(self.settings, model_settings) or {}
        reject_banned_setting_keys(merged_settings)
        # TypedDicts cannot be narrowed to a subclass at runtime; a key the base type
        # lacks simply reads as absent, which `is_reasoning_requested` handles.
        reasoning_requested = is_reasoning_requested(
            cast(OpenRouterModelSettings, merged_settings)
        )
        if not reasoning_requested:
            model_request_parameters = replace(model_request_parameters, thinking=False)
        can_turn_reasoning_off = self.profile.get(
            "openai_supports_reasoning_effort_none", False
        )
        if not self.profile.get("openai_supports_reasoning", False) or (
            not reasoning_requested and can_turn_reasoning_off
        ):
            # Under `merged_settings`: a temperature the caller set wins.
            merged_settings = merge_model_settings(
                {"temperature": DEFAULT_TEMPERATURE}, merged_settings
            )
        response = await super().request(
            messages, merged_settings, model_request_parameters
        )
        if not reasoning_requested:
            _check_no_reasoning(response)
        return response


class ReportedCostModel(WrapperModel):
    """Puts the cost OpenRouter reports, `upstream_inference_cost`, on
    `response.usage.cost`.

    The library parses it only into `provider_details` and prices the response from
    its own price table, an estimate that lacks some slugs. Not OpenRouter's `cost`
    field: on a bring-your-own-key request that is only OpenRouter's fee.
    """

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        response = await super().request(
            messages, model_settings, model_request_parameters
        )
        cost = get_reported_cost(response)
        if cost is not None:
            response.usage.cost = cost
        return response


def get_reported_cost(response: ModelResponse) -> Decimal | None:
    """The upstream inference cost OpenRouter reported for `response`, if any.

    Read from `provider_details`, not `usage.cost`, which a plain Pydantic AI agent
    fills from its own price table when missing.
    """
    upstream_cost = (response.provider_details or {}).get("upstream_inference_cost")
    # A bool is an int, but `Decimal(str(True))` would raise.
    if not isinstance(upstream_cost, int | float) or isinstance(upstream_cost, bool):
        return None
    # Through `str`: `Decimal(float)` would carry the float's binary noise.
    return Decimal(str(upstream_cost))


def _check_no_reasoning(response: ModelResponse) -> None:
    # A ThinkingPart alone is not evidence: Gemini returns a signature-only one (no
    # text, 0 reasoning tokens) even with reasoning off.
    reasoning_tokens = response.usage.details.get("reasoning_tokens", 0)
    if reasoning_tokens > 0:
        raise UnrequestedReasoningError(
            f"{response.model_name} returned {reasoning_tokens} reasoning tokens"
            " although the request disabled reasoning"
        )
    for part in response.parts:
        if isinstance(part, ThinkingPart) and part.content.strip():
            raise UnrequestedReasoningError(
                f"{response.model_name} returned reasoning text although the request"
                f" disabled reasoning: {part.content[:200]!r}"
            )


class FlexFallbackModel(WrapperModel):
    """Resends a flex-tier request at the standard tier when flex fails or is slow.

    Acts only on a call whose settings ask for flex (`service_tier: "flex"`), which
    `PRICE_FLOOR_SUFFIX` does not; a tier in the wrapped model's own settings is not
    seen. Where a flex endpoint exists OpenRouter never leaves flex by itself: a
    capacity shortage is an error.

    The flex attempt gets `flex_timeout_s` in all, with the read timeout raised to
    match; otherwise the client would cut a slow response at its own read timeout and
    the SDK would start over. Any API error falls back, whatever its status: a request
    that is bad at every tier just fails once more.

    The resend is on the same slug, so under `PRICE_FLOOR_SUFFIX` it may land on a flex
    endpoint again; build the model with `price_floor=False` for a standard-tier one.

    The outcome is recorded as `flex_*` attributes on the request's `chat` span;
    `flex_attempt_s` only on a fallback, as that span then also covers the resend. A
    `deadline` fallback may also be a capacity error whose SDK retries waited out the
    deadline.

    The cost of a flex attempt abandoned at the deadline is not recorded, though the
    provider may still bill it.
    """

    def __init__(
        self,
        wrapped: Model,
        *,
        flex_timeout_s: float = FLEX_ATTEMPT_TIMEOUT_S,
    ) -> None:
        super().__init__(wrapped)
        self.flex_timeout_s: Final = flex_timeout_s

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        if model_settings is None or not is_flex_requested(model_settings):
            return await super().request(
                messages, model_settings, model_request_parameters
            )
        flex_settings = model_settings.copy()
        flex_settings["timeout"] = httpx2.Timeout(
            connect=HTTP_TIMEOUT.connect,
            read=self.flex_timeout_s,
            write=HTTP_TIMEOUT.write,
            pool=HTTP_TIMEOUT.pool,
        )
        flex_start_time = time.perf_counter()
        try:
            async with asyncio.timeout(self.flex_timeout_s):
                response = await super().request(
                    messages, flex_settings, model_request_parameters
                )
        except asyncio.CancelledError:
            record_on_chat_span({"flex_outcome": "cancelled"})
            raise
        except TimeoutError:
            fallback_attributes = {"flex_fallback_reason": "deadline"}
        except ModelAPIError as e:
            is_http = isinstance(e, ModelHTTPError)
            fallback_attributes = {
                "flex_fallback_reason": str(e.status_code) if is_http else "connection",
                "flex_error": str(e),
            }
        else:
            # Any other tier, or none reported: the model has no flex endpoint.
            service_tier = (response.provider_details or {}).get("service_tier")
            record_on_chat_span(
                {"flex_outcome": "flex" if service_tier == "flex" else "standard"}
            )
            return response
        record_on_chat_span(
            {
                "flex_outcome": "fell_back",
                "flex_attempt_s": time.perf_counter() - flex_start_time,
                **fallback_attributes,
            }
        )
        fallback_settings = model_settings.copy()
        del fallback_settings["service_tier"]
        return await super().request(
            messages, fallback_settings, model_request_parameters
        )


# Vendor-namespaced: `gen_ai.provider.name` is the API flavour, which stays
# `openrouter`, and no `gen_ai.*` attribute names a gateway's upstream.
OPENROUTER_PROVIDER_ATTRIBUTE: Final = "openrouter.response.provider"
OPENROUTER_SERVICE_TIER_ATTRIBUTE: Final = "openrouter.response.service_tier"


class ProviderRecordingModel(WrapperModel):
    """Records which upstream provider and tier OpenRouter served a request from.

    Pydantic AI keeps them in `provider_details` but never puts them on the `chat`
    span. Wraps `FlexFallbackModel` so it sees the final response (the resend's, after
    a fallback).
    """

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        response = await super().request(
            messages, model_settings, model_request_parameters
        )
        provider_details = response.provider_details or {}
        attributes = {
            name: value
            for name, value in (
                (
                    OPENROUTER_PROVIDER_ATTRIBUTE,
                    provider_details.get("downstream_provider"),
                ),
                (
                    OPENROUTER_SERVICE_TIER_ATTRIBUTE,
                    provider_details.get("service_tier"),
                ),
            )
            if isinstance(value, str)
        }
        if attributes:
            record_on_chat_span(attributes)
        return response


class UnannotatedOpenRouterModel(OpenRouterModel):
    """An OpenRouter model that sends a history holding lookalike text as written.

    Pydantic AI puts a note of its own next to a user text or tool result holding a
    tag that resembles one of its frames (`<system>`, `<pyai:tool_result>`), and gives
    no setting to stop it. Only an agent run gets the notes; direct requests skip
    that step.
    """

    # Mirrors the library's branch for a judge reading a transcript, which adds no
    # notes but still converts a message a capability pushed into one a model
    # accepts.
    @override
    def _note_lookalike_frames(
        self,
        authored: list[ModelMessage],
        messages: list[ModelMessage],
        *,
        announce: bool,
    ) -> tuple[list[ModelMessage], bool]:
        return render_capability_parts(messages), False


def build_model(
    slug: OpenRouterSlug, provider: OpenRouterProvider, *, price_floor: bool = True
) -> ReasoningGuardModel:
    """An OpenRouter model with our default settings and wrappers.

    `price_floor` sends the slug with `PRICE_FLOOR_SUFFIX`; the routing pin and the
    profile are still looked up by `slug` as given."""
    settings = DEFAULT_SETTINGS.copy()
    routing = DEFAULT_PROVIDER_ROUTING.get(slug)
    if routing is not None:
        settings["openrouter_provider"] = routing
    # A partial profile: the library merges it over the one it resolves for the slug.
    profile = GEMMA_PROFILE if slug.startswith(GEMMA_SLUG_PREFIX) else None
    # The library resolves the profile from the sent name with its `:tag` dropped.
    sent_model_name = f"{slug}{PRICE_FLOOR_SUFFIX}" if price_floor else slug
    return ReasoningGuardModel(
        ReportedCostModel(
            ProviderRecordingModel(
                FlexFallbackModel(
                    UnannotatedOpenRouterModel(
                        sent_model_name,
                        provider=provider,
                        profile=profile,
                        settings=settings,
                    )
                )
            )
        )
    )


type ModelFactory = Callable[[OpenRouterSlug], Model]


def make_model_factory(
    provider: OpenRouterProvider, *, price_floor: bool = True
) -> ModelFactory:
    @cache
    def build(slug: OpenRouterSlug) -> Model:
        return build_model(slug, provider, price_floor=price_floor)

    return build
