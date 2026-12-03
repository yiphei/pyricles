# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""One side of a conversation as a plain Pydantic AI agent, outside any graph."""

from typing import TYPE_CHECKING, Final, override

from pydantic_ai import Agent, UsageLimits, capture_run_messages
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.models.wrapper import WrapperModel

from bench.domains.telecom.toolsets import RecordToolFailures, ToolDeps, build_toolset
from bench.metrics import tally_responses, tally_tool_call_failures
from bench.types import ResponseTally, ToolCallFailureTally, Turn
from pyricles.llm.request import request

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pydantic_ai.capabilities import AbstractCapability
    from pydantic_ai.messages import ModelMessage, ModelResponse
    from pydantic_ai.models import Model, ModelRequestParameters
    from pydantic_ai.models.openrouter import OpenRouterModelSettings
    from pydantic_ai.settings import ModelSettings

    from bench.domains.telecom.environment import TelecomEnvironment
    from bench.types import Requestor
    from pyricles.orchestration import ToolSchema

# A bad tool *name* is answered with a retry prompt that spends this budget (bad
# arguments do not; see `RecordToolFailures`). Generous, so a sloppy model loses the
# task rather than crashing the run.
MAX_TOOL_RETRIES: Final = 10


class RetriedModel(WrapperModel):
    """Sends each request through `request()`, as the pyricles agent does.

    Without it a timed-out or empty response would crash a trial that the pyricles
    agent's retries absorb: on the baseline's side the two would not be comparable,
    and on the customer's a trial would score 0 through no fault of the agent.
    """

    @override
    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        return await request(
            self.wrapped,
            messages,
            settings=model_settings,
            params=model_request_parameters,
            # The agent already traces this model's requests; tracing the inner call
            # too would double every chat span and its cost.
            instrument=False,
        )


class PydanticAIParticipant:
    """A Pydantic AI agent with every tool of one side.

    Its history is from its own perspective: the other side's words are its user
    prompts, and it never sees the other side's tool calls.
    """

    def __init__(
        self,
        *,
        name: str,
        model: Model,
        settings: OpenRouterModelSettings,
        instructions: str,
        requestor: Requestor,
        env: TelecomEnvironment,
        capabilities: Sequence[AbstractCapability[ToolDeps]] = (),
        # Replaces the tool definitions the model sees; see `build_toolset`.
        tool_schemas: Sequence[ToolSchema] | None = None,
    ) -> None:
        self.env = env
        self.history: list[ModelMessage] = []
        # Every turn's messages so far, a turn cut short included; `history` keeps
        # only the turns that finished.
        self._captured_messages: list[ModelMessage] = []
        self.agent = Agent(
            RetriedModel(model),
            name=name,
            deps_type=ToolDeps,
            output_type=str,
            instructions=instructions,
            model_settings=settings,
            toolsets=[build_toolset(requestor, tool_schemas)],
            capabilities=[RecordToolFailures(requestor), *capabilities],
            retries={"tools": MAX_TOOL_RETRIES},
        )

    async def respond(self, text: str, *, max_requests: int) -> Turn:
        deps = ToolDeps(env=self.env)
        # Captured, not read off the result, so a turn that runs out of requests,
        # raises or is cancelled still keeps its messages.
        with capture_run_messages() as messages:
            try:
                result = await self.agent.run(
                    text,
                    deps=deps,
                    message_history=self.history,
                    # Replaces Pydantic AI's own default of 50 requests per run, which
                    # is not a tau2 rule: the simulation's step budget is the only cap.
                    usage_limits=UsageLimits(request_limit=max_requests),
                )
            except UsageLimitExceeded:
                return Turn(text=None, tool_calls=deps.tool_calls)
            finally:
                self._keep_captured(messages)
        self.history = result.all_messages()
        return Turn(text=result.output, tool_calls=deps.tool_calls)

    def _keep_captured(self, captured: Sequence[ModelMessage]) -> None:
        """Keep a turn's captured messages, which include `message_history` and so
        cover every turn so far. A turn cut off before the run seeds them captures
        nothing, and the earlier turns' messages stay as they were."""
        if captured:
            self._captured_messages = list(captured)

    def get_history(self) -> list[ModelMessage]:
        return self._captured_messages

    def get_tally(self) -> ResponseTally:
        return tally_responses(self._captured_messages)

    def get_tool_call_failures(self) -> ToolCallFailureTally:
        """Complete only for an agent: a user's tool reports a failure as a plain
        result, which nothing marks as failed."""
        return tally_tool_call_failures(self._captured_messages)
