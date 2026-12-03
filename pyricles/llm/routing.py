# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""Which upstream providers OpenRouter may route each model slug to."""

from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pydantic_ai.models.openrouter import OpenRouterProviderConfig

    from pyricles.llm.config import OpenRouterSlug

# Left out: Together filled no-argument calls with junk keys, DeepSeek's own endpoint
# rejects the user tools' `anyOf` schema, and GMICloud returned reasoning with
# reasoning disabled.
# Ionstream is listed by its slug rather than its `ionstream/flex` endpoint tag, which
# would also serve standard-tier requests at flex. Its standard endpoint answers 400 to
# a request that mixes strict and non-strict tools; OpenRouter then retries on the next
# provider.
# Rate limits (429) are no reason to leave a provider out, since fallbacks stay on
# within `only`. Sorting by price keeps calls on one provider, which helps prompt-cache
# hits.
_DEEPSEEK_V4_1_FLASH_1017_ROUTING: Final[OpenRouterProviderConfig] = {
    "only": [
        "alibaba",
        "ambient",
        "atlas-cloud",
        "baseten",
        "cloudflare",
        "crusoe",
        "decart",
        "deepinfra",
        "fireworks",
        "inference-net",
        "ionstream",
        "morph",
        "parasail",
        "pareto-inference",
        "particle-ai",
        "pearl-research",
        "primeintellect",
        "relace",
        "sail-research",
        "tenstorrent",
        "wafer",
    ],
    "sort": "price",
}

# Per-slug `openrouter_provider` pins; each replaces the whole value. Unpinned slugs
# drift across upstream providers between calls, breaking prompt-cache hits, but a pin
# whose providers stop serving the slug fails every call with 404. Each provider was
# checked pinned alone, validating every tool call against its schema; a pin also keeps
# a provider that joins the slug later from being used untested.
DEFAULT_PROVIDER_ROUTING: Final[Mapping[OpenRouterSlug, OpenRouterProviderConfig]] = {
    "deepseek/deepseek-v4.1-flash-1017": _DEEPSEEK_V4_1_FLASH_1017_ROUTING,
    # OpenRouter's alias for the newest DeepSeek flash model, 1017 as of 2026-10-20.
    # Re-test the providers when the alias moves.
    "~deepseek/deepseek-flash-latest": _DEEPSEEK_V4_1_FLASH_1017_ROUTING,
    # These return a record the tool schema declares through a `$ref` as an object;
    # the others returned it as a JSON string, which the state refuses.
    "z-ai/glm-5.3-flash": {
        "only": [
            "baseten",
            "coreweave",
            "dekallm",
            "fireworks",
            "friendli",
            "inference-net",
            "modal",
            "morph",
            "reka",
            "sail-research",
            "venice",
            "wafer",
        ],
    },
    # Checked with the Gemma schema profile of `build_model`. Left out: Chutes, Modal,
    # SiliconFlow and Crusoe return the text "null" for a null field; Novita and
    # Parasail returned reasoning with reasoning disabled; DekaLLM answered 503 to every
    # call; SambaNova rate-limited most calls.
    "google/gemma-4-31b-it": {
        "only": [
            "coreweave",
            "deepinfra",
            "friendli",
            "kt",
            "nextbit",
            "primeintellect",
            "venice",
        ],
    },
    # CoreWeave, DeepInfra, Parasail and Venice send nearly every boolean in a state
    # record as a string (`"false"`), which the lax record models coerce.
    "minimax/minimax-m3": {
        "only": [
            "coreweave",
            "deepinfra",
            "gmicloud",
            "minimax",
            "parasail",
            "venice",
        ],
    },
    # GMICloud and Xiaomi send every state record as a JSON string, which the framework
    # decodes. Left out: Cohere answers 400 to any request mixing strict and non-strict
    # tools; Darkbloom rate-limited most calls; Tenstorrent returned garbled tool calls
    # (`truesim`, `update_update_state_network_status`).
    "xiaomi/mimo-v2.6-flash": {
        "only": [
            "deepinfra",
            "gmicloud",
            "makora",
            "venice",
            "xiaomi",
        ],
    },
    "thinkingmachines/inkling-small": {"only": ["deepinfra"]},
    # Checked at reasoning `minimal`: every endpoint answers 400 to reasoning off. Left
    # out: Modal wrote tool calls as broken JSON text (`{"toggle_data"}`) and
    # rate-limited most calls.
    "thinkingmachines/inkling-2-small": {
        "only": [
            "cloudflare",
            "deepinfra",
            "nebius",
            "primeintellect",
            "together",
        ],
    },
    # Checked at reasoning off. Left out: DeepInfra reasons with reasoning off;
    # Darkbloom passes but is several times slower, and as the cheapest endpoint it
    # would take most calls.
    "thinkingmachines/inkling-2-mini": {
        "only": [
            "io-net",
            "primeintellect",
        ],
    },
    # Checked at reasoning off.
    "tencent/hy4-flash": {"only": ["deepinfra", "primalabs", "tencent"]},
    # Left out: Venice returned garbled tool calls (`</parameter`) and unknown tool
    # names; Mancer, Chutes and Tenstorrent cut replies off mid-sentence; Darkbloom
    # wrote tool calls as XML text and returned broken JSON; Cerebras rate-limited too
    # many calls to finish the check.
    "qwen/qwen3.8-27b": {
        "only": [
            "akashml",
            "alibaba",
            "cloudflare",
            "coreweave",
            "deepinfra",
            "dekallm",
            "gmicloud",
            "ionstream",
            "modal",
            "near-ai",
            "nebius",
            "novita",
            "parasail",
            "primeintellect",
            "reka",
            "streamlake",
            "wafer",
        ],
    },
    # CoreWeave, Crusoe, DeepInfra, Io Net and Venice send state records as JSON
    # strings, which the framework decodes. Left out: Nebius returned empty responses
    # ending in an error; BaseTen rate-limited nearly every call.
    "nvidia/nemotron-3.5-super-vl": {
        "only": [
            "coreweave",
            "crusoe",
            "darkbloom",
            "deepinfra",
            "io-net",
            "primeintellect",
            "together",
            "venice",
        ],
    },
}
