# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""The no-framework baseline: one system prompt, every assistant tool on every turn."""

from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Final

from bench.domains.telecom.tools import TRANSFER_TOOL_NAME
from bench.domains.telecom.toolsets import tool_schemas_for
from bench.pydantic_ai_participant import PydanticAIParticipant
from bench.types import Requestor

if TYPE_CHECKING:
    from pydantic_ai.models import Model
    from pydantic_ai.models.openrouter import OpenRouterModelSettings

    from bench.domains.telecom.environment import TelecomEnvironment
    from pyricles.orchestration import ToolSchema

AGENT_NAME: Final = "baseline_assistant"

SYSTEM_PROMPT_PATH: Final = (
    Path(__file__).parent / "data" / "baseline_agent" / "system_prompt.md"
)

# Replaces tau2's description, which allows a transfer whenever "given the policy and
# the available tools, you cannot solve the user's issue". The agent has no tool for
# any phone action, so Haiku read that as covering all of them and transferred instead
# of asking the customer to act.
TRANSFER_TOOL_DESCRIPTION: Final = (
    "Transfer the customer to a human agent, with a summary of their problem and of "
    "what was found and done. Only for the three cases the guide names: a locked SIM "
    "card, a suspended line whose contract has ended, or a line out of data that had "
    "already been refueled the maximum before this call. Never because a fix or a "
    "verification failed, and never for a phone action: the customer runs those at "
    "your request, in a message, and this call is not how a phone action reaches them."
)


@cache
def get_system_prompt() -> str:
    return SYSTEM_PROMPT_PATH.read_text().strip()


@cache
def get_tool_schemas() -> tuple[ToolSchema, ...]:
    return tuple(
        schema.model_copy(update={"description": TRANSFER_TOOL_DESCRIPTION})
        if schema.name == TRANSFER_TOOL_NAME
        else schema
        for schema in tool_schemas_for(Requestor.ASSISTANT)
    )


class BaselineAgent(PydanticAIParticipant):
    """Like the pyricles agent, it does not see the harness's greeting in its history
    (tau2's `LLMAgent` does)."""

    def __init__(
        self,
        *,
        model: Model,
        settings: OpenRouterModelSettings,
        env: TelecomEnvironment,
    ) -> None:
        super().__init__(
            name=AGENT_NAME,
            model=model,
            settings=settings,
            instructions=get_system_prompt(),
            requestor=Requestor.ASSISTANT,
            env=env,
            tool_schemas=get_tool_schemas(),
        )
