# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""The simulated customer: tau2's tool-using user simulator on Pydantic AI."""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final, override

from opentelemetry import trace
from opentelemetry.trace import NoOpTracer
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import TextPart

from bench.domains.telecom.toolsets import ToolDeps
from bench.pydantic_ai_participant import PydanticAIParticipant
from bench.types import USER_AGENTS, Requestor

if TYPE_CHECKING:
    from pydantic_ai import AgentRunResult, RunContext
    from pydantic_ai.capabilities import WrapRunHandler
    from pydantic_ai.messages import ModelResponse
    from pydantic_ai.models import Model, ModelRequestContext
    from pydantic_ai.models.openrouter import OpenRouterModelSettings

    from bench.domains.telecom.environment import TelecomEnvironment
    from bench.types import UserAgentName, UserScenario

AGENT_NAME: Final = "customer"
TURN_SPAN_TAG: Final = "CustomerLLM"
GENERATING_TITLE: Final = "Customer msg: ... (generating)"

GUIDELINES_DIR: Final = Path(__file__).parent / "data" / "user_simulator"


def load_guidelines(user_agent: UserAgentName) -> str:
    return (GUIDELINES_DIR / USER_AGENTS[user_agent].guidelines_file).read_text()


def system_prompt(guidelines: str, scenario: UserScenario) -> str:
    """tau2's `UserSimulator.system_prompt`, without its `<PERSONA_GUIDELINES>`
    placeholder: the tools guidelines have none."""
    return f"{guidelines}\n\n<scenario>\n{scenario}\n</scenario>"


@dataclass
class TitleTurnSpan(AbstractCapability[ToolDeps]):
    """Title the turn's Logfire span with what the customer said, so a trace reads as
    the conversation."""

    @override
    async def wrap_run(
        self, ctx: RunContext[ToolDeps], *, handler: WrapRunHandler
    ) -> AgentRunResult[object]:
        # Untraced, the current span is whatever encloses the turn, not the turn's.
        if isinstance(ctx.tracer, NoOpTracer):
            return await handler()
        span = trace.get_current_span()
        span.set_attribute("logfire.tags", (TURN_SPAN_TAG,))
        span.set_attribute("logfire.msg", GENERATING_TITLE)
        # Upstream types the output as `Any`, since the hook serves agents of any
        # output type.
        result: AgentRunResult[object] = await handler()
        span.set_attribute("logfire.msg", f"Customer msg: {result.output}")
        return result


@dataclass
class DropUndeliveredText(AbstractCapability[ToolDeps]):
    """Drop the words the customer wrote beside a tool call from its history.

    Only the response that ends a turn, the one without tool calls, reaches the agent
    (tau2's rule). Left in the customer's history, words beside a tool call read to it
    as already said, so it would never repeat them to the agent.
    """

    @override
    async def after_model_request(
        self,
        ctx: RunContext[ToolDeps],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        if not response.tool_calls:
            return response
        return replace(
            response,
            parts=[part for part in response.parts if not isinstance(part, TextPart)],
        )


class UserSimulator(PydanticAIParticipant):
    def __init__(
        self,
        *,
        model: Model,
        settings: OpenRouterModelSettings,
        guidelines: str,
        scenario: UserScenario,
        env: TelecomEnvironment,
    ) -> None:
        super().__init__(
            name=AGENT_NAME,
            model=model,
            settings=settings,
            instructions=system_prompt(guidelines, scenario),
            requestor=Requestor.USER,
            env=env,
            capabilities=[TitleTurnSpan(), DropUndeliveredText()],
        )
