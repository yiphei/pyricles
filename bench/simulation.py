# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""One simulated conversation between the agent under test and the user simulator."""

import asyncio
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Final, Protocol

import logfire

from bench.domains.telecom.environment import TelecomEnvironment
from bench.failures import is_external_api_error
from bench.metrics import record_metrics
from bench.types import (
    STOP_TOKENS,
    CaseInputs,
    Message,
    Requestor,
    ResponseTally,
    SimulationConfig,
    SimulationOutput,
    TerminationReason,
    ToolCallFailureTally,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from pydantic_ai.messages import ModelMessage

    from bench.types import AgentHistory, Turn, UserScenario


class Participant(Protocol):
    """The getters cover everything so far, including a turn that was cut short."""

    async def respond(self, text: str, *, max_requests: int) -> Turn: ...

    def get_tally(self) -> ResponseTally: ...


class AgentParticipant(Participant, Protocol):
    def get_tool_call_failures(self) -> ToolCallFailureTally: ...

    def get_history(self) -> AgentHistory: ...


class UserParticipant(Participant, Protocol):
    def get_history(self) -> list[ModelMessage]: ...


# tau2's opening line; the agent does not generate it.
GREETING: Final = "Hi! How can I help you today?"

type AgentFactory = Callable[[TelecomEnvironment], AgentParticipant]
type UserFactory = Callable[[TelecomEnvironment, UserScenario], UserParticipant]


def _turn_step_count(turn: Turn) -> int:
    # tau2 counts a step per message hop: a text message is one, a tool call and its
    # result are one each.
    return 1 + 2 * len(turn.tool_calls)


async def _converse(
    agent: Participant,
    user: Participant,
    messages: list[Message],
    config: SimulationConfig,
) -> TerminationReason:
    messages.append(Message(role=Requestor.ASSISTANT, content=GREETING))
    steps_taken = 1
    errors = 0
    text = GREETING
    speaker, listener = (user, Requestor.USER), (agent, Requestor.ASSISTANT)
    while True:
        participant, role = speaker
        turn = await participant.respond(
            text, max_requests=_max_requests(steps_taken, config)
        )
        messages.append(
            Message(role=role, content=turn.text, tool_calls=turn.tool_calls)
        )
        if turn.text is None:
            return TerminationReason.MAX_STEPS
        steps_taken += _turn_step_count(turn)
        errors += sum(call.error for call in turn.tool_calls)
        # Only the user ends the conversation; its stop token wins over a limit.
        reason = (
            get_stop_reason(turn.text) if role is Requestor.USER else None
        ) or _limit_termination_reason(errors, steps_taken, config)
        if reason is not None:
            return reason
        text = turn.text
        speaker, listener = listener, speaker


def get_stop_reason(text: str) -> TerminationReason | None:
    for token, reason in STOP_TOKENS:
        if token in text:
            return reason
    return None


def _max_requests(steps_taken: int, config: SimulationConfig) -> int:
    """How many model requests a turn may make. Running out of them ends the run as
    MAX_STEPS. Each request produces a tool call (two steps) or the closing text, so
    the remaining steps allow half as many requests."""
    return max(1, (config.max_steps - steps_taken) // 2)


def _limit_termination_reason(
    errors: int, steps_taken: int, config: SimulationConfig
) -> TerminationReason | None:
    if errors >= config.max_errors:
        return TerminationReason.TOO_MANY_ERRORS
    if steps_taken >= config.max_steps:
        return TerminationReason.MAX_STEPS
    return None


def _get_failure_reason(e: Exception) -> TerminationReason:
    if is_external_api_error(e):
        logfire.warn("simulation hit an external API error", _exc_info=e)
        return TerminationReason.EXTERNAL_API_ERROR
    logfire.exception("simulation crashed")
    return TerminationReason.CRASHED


def _get_tally(participant: Participant | None) -> ResponseTally:
    return ResponseTally() if participant is None else participant.get_tally()


async def run_simulation(
    inputs: CaseInputs,
    config: SimulationConfig,
    *,
    agent_factory: AgentFactory,
    user_factory: UserFactory,
) -> SimulationOutput:
    """Never raises: every run is a scored record."""
    started_at = datetime.now(UTC)
    messages: list[Message] = []
    agent: AgentParticipant | None = None
    user: UserParticipant | None = None
    error: str | None = None
    deadline = asyncio.timeout(config.timeout_s)
    try:
        async with deadline:
            env = TelecomEnvironment.create(inputs.initial_state.initialization_actions)
            agent = agent_factory(env)
            user = user_factory(env, inputs.user_scenario)
            reason = await _converse(agent, user, messages, config)
    except TimeoutError:
        reason = TerminationReason.TIMEOUT
    except Exception as e:  # noqa: BLE001 -- a crash is recorded and scores 0
        # The deadline's cancellation can surface wrapped in another exception.
        if deadline.expired():
            logfire.warn("simulation timed out through an exception", _exc_info=e)
            reason = TerminationReason.TIMEOUT
        else:
            reason = _get_failure_reason(e)
            error = f"{type(e).__name__}: {e}"
    output = SimulationOutput(
        messages=messages,
        termination_reason=reason,
        started_at=started_at,
        ended_at=datetime.now(UTC),
        error=error,
        agent_tally=_get_tally(agent),
        customer_tally=_get_tally(user),
        agent_tool_call_failures=(
            ToolCallFailureTally() if agent is None else agent.get_tool_call_failures()
        ),
    )
    output.set_histories(
        agent=[] if agent is None else agent.get_history(),
        customer=[] if user is None else user.get_history(),
    )
    record_metrics(output)
    return output
