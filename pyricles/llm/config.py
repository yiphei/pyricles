# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

from typing import TYPE_CHECKING, Annotated, Final

from pydantic import AfterValidator, Field, StringConstraints
from pydantic_ai.models.openrouter import OpenRouterModelSettings

from pyricles.util.pydantic import DefaultBaseModel

if TYPE_CHECKING:
    from collections.abc import Mapping

type OpenRouterSlug = Annotated[str, StringConstraints(pattern=r"^[^/\s]+/[^/\s]+$")]

# `openrouter_reasoning` silently supersedes the unified `thinking` key, so only it may
# request reasoning. `openai_reasoning_effort` is not an `OpenRouterModelSettings` key,
# but the Agent path accepts untyped `ModelSettings`.
BANNED_SETTING_KEYS: Final = frozenset({"thinking", "openai_reasoning_effort"})

# Bound on a flex-tier attempt before it is resent at the standard tier: twice the
# client's read timeout, as flex is the slower tier.
FLEX_ATTEMPT_TIMEOUT_S: Final = 120.0


def reject_banned_setting_keys(settings: Mapping[str, object]) -> None:
    banned_keys = BANNED_SETTING_KEYS.intersection(settings)
    if banned_keys:
        raise ValueError(
            "use `openrouter_reasoning` to configure reasoning, not"
            f" {sorted(banned_keys)}"
        )


def is_reasoning_requested(settings: OpenRouterModelSettings) -> bool:
    """Mirrors the check in `OpenRouterModel._request_thinks`."""
    # Key access, not `.get`: the library's TypedDict has an unresolved type
    # (`timeout`) that makes its `.get` overloads partially unknown to basedpyright.
    if "openrouter_reasoning" not in settings:
        return False
    reasoning_settings = settings["openrouter_reasoning"]
    return (
        bool(reasoning_settings)
        and reasoning_settings.get("enabled", True)
        and reasoning_settings.get("effort") != "none"
    )


def is_flex_requested(settings: Mapping[str, object] | None) -> bool:
    return settings is not None and settings.get("service_tier") == "flex"


def _validate_settings(settings: OpenRouterModelSettings) -> OpenRouterModelSettings:
    reject_banned_setting_keys(settings)
    return settings


type LLMSettings = Annotated[
    OpenRouterModelSettings, AfterValidator(_validate_settings)
]


class LLMConfig(DefaultBaseModel):
    """A resolved LLM-call config: the run-level one, or an override layered on it."""

    model: OpenRouterSlug
    settings: LLMSettings = Field(default_factory=OpenRouterModelSettings)


class LLMConfigOverride(DefaultBaseModel):
    """A partial config that a node or call layers over the run-level `LLMConfig`.

    Settings merge shallowly: an override of a nested key such as
    `openrouter_reasoning` replaces the base value whole. Base settings the override
    leaves unset are kept even when it switches `model`, so an override onto a model
    that always reasons must set `openrouter_reasoning`.
    """

    model: OpenRouterSlug | None = None
    settings: LLMSettings = Field(default_factory=OpenRouterModelSettings)

    def apply_to(self, base: LLMConfig) -> LLMConfig:
        return LLMConfig(
            model=self.model or base.model, settings=base.settings | self.settings
        )
