# Copyright 2025 Sierra Research
# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0 AND MIT

"""Core types: tau2's task schema (telecom subset), the transcript, run configs."""

import textwrap
from decimal import Decimal
from enum import StrEnum
from typing import TYPE_CHECKING, Final, Literal

from pydantic import AwareDatetime, Field, PrivateAttr
from pydantic_ai.messages import ModelMessage

from pyricles.llm import LLMConfig
from pyricles.message.entries import Entry
from pyricles.util.pydantic import DefaultBaseModel
from pyricles.util.types import JsonValue

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from pydantic_evals import Case, Dataset
    from pydantic_evals.reporting import (
        EvaluationReport,
        ReportCase,
        ReportCaseFailure,
    )


class Requestor(StrEnum):
    """Which side of the conversation acts; tau2's `ToolRequestor` and `env_type`."""

    ASSISTANT = "assistant"
    USER = "user"


class BenchToolCall(DefaultBaseModel):
    id: str
    name: str
    arguments: dict[str, JsonValue]
    requestor: Requestor
    output: str
    error: bool = False
    # False when the environment never ran the call (its arguments failed validation,
    # or an automation canned it), so evaluator replay must skip it.
    executed: bool = True


class Message(DefaultBaseModel):
    """One side's turn in the transcript: its tool calls, then what it said."""

    role: Requestor
    content: str | None = None
    tool_calls: list[BenchToolCall] = Field(default_factory=list[BenchToolCall])


class Turn(DefaultBaseModel):
    """`text` is None when the turn ran out of model requests before saying anything."""

    text: str | None
    tool_calls: list[BenchToolCall] = Field(default_factory=list[BenchToolCall])


class ResponseTally(DefaultBaseModel):
    """One side's responses so far. `bench.metrics.tally_responses` decides which
    ones count."""

    responses: int = 0
    # Sum of OpenRouter's reported cost over the model-made responses that carried one.
    cost: Decimal = Decimal(0)
    # Model-made responses that carried no reported cost, so are not in `cost`.
    uncosted_responses: int = 0
    # Summed over every response, state-update-only ones included. `input_tokens`
    # includes the cached tokens.
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    # Mean system prompt length per model-made response; None when the model made none.
    avg_prompt_chars: float | None = None


class ToolCallFailureTally(DefaultBaseModel):
    """One side's tool calls that failed without ending the run, automated ones
    included. `bench.metrics.tally_tool_call_failures` decides which ones count."""

    # Calls to anything but a state tool: a benchmark tool or an unknown name.
    benchmark: int = 0
    # Calls to the framework's `update_state_<field>` tools.
    state: int = 0


def collect_tool_calls(messages: Iterable[Message]) -> list[BenchToolCall]:
    return [call for message in messages for call in message.tool_calls]


# tau2's task schema (`data_model/tasks.py`), only the fields telecom's base split uses.


class UserInstructions(DefaultBaseModel):
    """tau2's `StructuredUserInstructions`."""

    domain: str
    reason_for_call: str
    known_info: str | None = None
    unknown_info: str | None = None
    task_instructions: str

    def __str__(self) -> str:
        # Byte-for-byte tau2's rendering: the user simulator's prompt must match.
        tab = "\t"
        lines = [
            f"Domain: {self.domain}",
            f"Reason for call:\n{textwrap.indent(self.reason_for_call, tab)}",
        ]
        if self.known_info is not None:
            lines.append(f"Known info:\n{textwrap.indent(self.known_info, tab)}")
        if self.unknown_info is not None:
            lines.append(f"Unknown info:\n{textwrap.indent(self.unknown_info, tab)}")
        lines.append(
            f"Task instructions:\n{textwrap.indent(self.task_instructions, tab)}"
        )
        return "\n".join(lines)


class UserScenario(DefaultBaseModel):
    persona: str | None = None
    instructions: UserInstructions

    def __str__(self) -> str:
        lines: list[str] = []
        if self.persona is not None:
            lines.extend(("Persona:", textwrap.indent(self.persona, "\t")))
        lines.extend(("Instructions:", textwrap.indent(str(self.instructions), "\t")))
        return "\n".join(lines)


class EnvFunctionCall(DefaultBaseModel):
    """A call to any toolkit method, tool or helper, by name."""

    env_type: Requestor
    func_name: str
    arguments: dict[str, JsonValue] = Field(default_factory=dict[str, JsonValue])


class EnvAssertion(EnvFunctionCall):
    """A toolkit method returning a bool, compared with `assert_value`."""

    assert_value: bool = True
    message: str | None = None


class Action(DefaultBaseModel):
    """A tool call the task expects someone to make."""

    action_id: str
    requestor: Requestor
    name: str
    arguments: dict[str, JsonValue] = Field(default_factory=dict[str, JsonValue])
    info: str | None = None
    # None: compare every argument the call made; []: match on the name alone.
    compare_args: list[str] | None = None

    def matches(self, call: BenchToolCall) -> bool:
        """tau2's `Action.compare_with_tool_call`; the requestor is not compared."""
        if self.name != call.name:
            return False
        keys = call.arguments.keys() if self.compare_args is None else self.compare_args
        if not keys:
            return True
        return {k: v for k, v in call.arguments.items() if k in keys} == {
            k: v for k, v in self.arguments.items() if k in keys
        }


class RewardType(StrEnum):
    """The reward components this harness grades. tau2's others (`DB`, `NL_ASSERTION`,
    `COMMUNICATE`) are absent, so a case that needs one fails when it is built, before
    any simulation is paid for."""

    ENV_ASSERTION = "ENV_ASSERTION"
    ACTION = "ACTION"


class EvaluationCriteria(DefaultBaseModel):
    actions: list[Action] = Field(default_factory=list[Action])
    env_assertions: list[EnvAssertion] = Field(default_factory=list[EnvAssertion])
    reward_basis: list[RewardType]


class InitialState(DefaultBaseModel):
    initialization_actions: list[EnvFunctionCall] = Field(
        default_factory=list[EnvFunctionCall]
    )


class CaseInputs(DefaultBaseModel):
    """Per-case inputs of the simulator and evaluator (pydantic-evals InputsT)."""

    user_scenario: UserScenario
    initial_state: InitialState = Field(default_factory=InitialState)
    evaluation_criteria: EvaluationCriteria
    # Set when the customer declines the only fix (the refuel, or paying the overdue
    # bill), after which tau2's policy allows a transfer the case does not require. It
    # covers the whole case, so a transfer made before the customer declines also
    # counts as warranted.
    transfer_optional_but_unrequired: bool = False


class TerminationReason(StrEnum):
    # The user simulator ended it with ###STOP###, ###TRANSFER### or ###OUT-OF-SCOPE###.
    # tau2 records all three as its single `user_stop`; the split is informational.
    USER_STOP = "user_stop"
    USER_TRANSFER = "user_transfer"
    USER_OUT_OF_SCOPE = "user_out_of_scope"
    MAX_STEPS = "max_steps"
    TOO_MANY_ERRORS = "too_many_errors"
    TIMEOUT = "timeout"
    # An exception from a model API that our request did not cause (see
    # `bench.failures`). The score leaves these trials out, and the score that
    # includes them counts them as 0. Not tau2's `infrastructure_error`, which is any
    # exception left after its retries.
    EXTERNAL_API_ERROR = "external_api_error"
    # Any other exception.
    CRASHED = "crashed"


# tau2's tokens, checked in this order; any of them ends the conversation.
STOP_TOKENS: Final = (
    ("###STOP###", TerminationReason.USER_STOP),
    ("###TRANSFER###", TerminationReason.USER_TRANSFER),
    ("###OUT-OF-SCOPE###", TerminationReason.USER_OUT_OF_SCOPE),
)

# The only endings tau2 grades, those of a stop token; every other one scores 0.
GRADED_TERMINATIONS: Final = frozenset(reason for _, reason in STOP_TOKENS)


# The pyricles agent's history is the graph's whole log; the baseline agent's is a
# plain message list.
type AgentHistory = list[Entry] | list[ModelMessage]


class SimulationOutput(DefaultBaseModel):
    """Result of one simulation (pydantic-evals OutputT)."""

    messages: list[Message]
    termination_reason: TerminationReason
    # In UTC. The start is taken before the environment is built, and the end is set
    # however the run ends.
    started_at: AwareDatetime
    ended_at: AwareDatetime
    # The exception text of a CRASHED or EXTERNAL_API_ERROR run.
    error: str | None = None
    # The tallies and histories run up to where the run ended, a turn cut short
    # included; they are empty for a side that was never built.
    agent_tally: ResponseTally = ResponseTally()
    customer_tally: ResponseTally = ResponseTally()
    agent_tool_call_failures: ToolCallFailureTally = ToolCallFailureTally()
    # The histories are private attributes because pydantic-evals puts the output on
    # the trial's span, and Logfire uploads the schema of every field with it, excluded
    # ones too. Saved runs keep them (`bench.run.SavedTrial`).
    _agent_history: AgentHistory = PrivateAttr(default_factory=list[Entry])
    _customer_history: list[ModelMessage] = PrivateAttr(
        default_factory=list[ModelMessage]
    )

    def set_histories(
        self, *, agent: AgentHistory, customer: list[ModelMessage]
    ) -> None:
        self._agent_history = agent
        self._customer_history = customer

    def get_agent_history(self) -> AgentHistory:
        return self._agent_history

    def get_customer_history(self) -> list[ModelMessage]:
        return self._customer_history


type TelecomCase = Case[CaseInputs, SimulationOutput, None]
type TelecomDataset = Dataset[CaseInputs, SimulationOutput, None]
type TelecomReport = EvaluationReport[CaseInputs, SimulationOutput, None]
type GradedTrial = ReportCase[CaseInputs, SimulationOutput, None]
type FailedTrial = ReportCaseFailure[CaseInputs, SimulationOutput, None]
# One trial of a case: graded, or one whose task raised.
type Trial = GradedTrial | FailedTrial


class SimulationConfig(DefaultBaseModel):
    # Higher than tau2's 200 because tau2 charges a batch of parallel tool calls 2 steps
    # while we charge 2 per call. Trials still making progress at 200 need the room to
    # reach a graded ending.
    max_steps: int = 250
    max_errors: int = 10
    # Clears the slowest healthy trial seen (972s). A timeout scores 0 yet measures only
    # provider speed: runaway conversations hit `max_steps` first.
    timeout_s: float = 1100.0


DEFAULT_AGENT_MODEL: Final = "deepseek/deepseek-v4.1-flash-1017"

type UserAgentName = Literal["pyricles_haiku_agent", "pyricles_deepseek_agent"]


class UserAgent(DefaultBaseModel):
    """A customer agent: a model and the simulation guidelines written for it."""

    llm: LLMConfig
    # A file of bench/data/user_simulator/.
    guidelines_file: str


# Both reason, unlike the agent: the customer keeps to its scenario and the simulation
# rules more closely when it does. Haiku needs `medium`, as at `low` it strays from its
# scenario or the rules far more often. DeepSeek behaves the same at `minimal`, `low`
# and `medium`.
USER_AGENTS: Final[Mapping[UserAgentName, UserAgent]] = {
    "pyricles_haiku_agent": UserAgent(
        llm=LLMConfig(
            model="anthropic/claude-haiku-5.5",
            settings={"openrouter_reasoning": {"effort": "medium"}},
        ),
        guidelines_file="simulation_guidelines_tools.md",
    ),
    "pyricles_deepseek_agent": UserAgent(
        llm=LLMConfig(
            model="deepseek/deepseek-v4.1-flash-1017",
            settings={"openrouter_reasoning": {"effort": "low"}},
        ),
        guidelines_file="simulation_guidelines_tools_deepseek.md",
    ),
}
DEFAULT_USER_AGENT: Final[UserAgentName] = "pyricles_deepseek_agent"

# `official`: the benchmark's cases. `pyricles`: this project's cases. `dev`: a sample
# of both.
type CaseSet = Literal["official", "dev", "pyricles"]


class RunConfig(SimulationConfig):
    # The assistant is the no-framework baseline instead of the pyricles agent.
    baseline_ass_agent: bool = False
    # No reasoning, for either agent: `DEFAULT_SETTINGS` turns it off.
    agent_llm: LLMConfig = LLMConfig(model=DEFAULT_AGENT_MODEL)
    user_agent: UserAgentName = DEFAULT_USER_AGENT
    # The customer agent's LLM, unless a flag overrides its model or reasoning.
    user_llm: LLMConfig = Field(
        default_factory=lambda data: USER_AGENTS[data["user_agent"]].llm
    )
    # Both models' calls go to the cheapest endpoint, flex ones included
    # (`PRICE_FLOOR_SUFFIX` in pyricles/llm/model.py).
    price_floor: bool = True
    case_set: CaseSet = "official"
    # Narrows `case_set` to these cases; all of them when unset.
    case_ids: list[str] | None = None
    num_trials: int = 1
    max_concurrency: int = 30
    identifier: str | None = None
    git_branch_name: str | None = None
    # The checkout root's folder name, which need not be unique.
    git_worktree_name: str | None = None
    # The commit the checkout was on; `SavedRun.uncommitted_changes` holds the rest.
    git_commit: str | None = None

    def get_markers(self) -> list[str]:
        """Markers for how the run differs from a default one, which uses the pyricles
        agent on the price floor."""
        return [
            marker
            for marker, is_set in (
                ("baseline", self.baseline_ass_agent),
                ("no-floor", not self.price_floor),
            )
            if is_set
        ]

    def get_run_name(self) -> str:
        parts = [
            # First, ahead of an identifier of any length: Logfire's span title keeps
            # only the first and last 62 characters of a longer name, and a name
            # without a marker reads as a default run.
            *self.get_markers(),
            f"identifier={self.identifier}" if self.identifier else None,
            f"agent={self.agent_llm.model}",
            f"user={self.user_llm.model}",
            f"user_agent={self.user_agent}"
            if self.user_agent != DEFAULT_USER_AGENT
            else None,
            f"num_trials={self.num_trials}",
            f"set={self.case_set}" if self.case_set != "official" else None,
            f"case_ids={self.case_ids}" if self.case_ids else None,
            # Last, the other end the title keeps: these tell runs apart in the trace
            # list.
            f"git_branch={self.git_branch_name}" if self.git_branch_name else None,
            f"git_worktree={self.git_worktree_name}"
            if self.git_worktree_name
            else None,
        ]
        return "Telecom bench: " + ", ".join(part for part in parts if part is not None)
