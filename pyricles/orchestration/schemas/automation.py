# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""Automations: messages the conversation makes itself in a node. They are to messages
what a computed field is to state: declared on the node and made by the runtime.

The messages go into the history as the model's would. Every call, executed or canned,
goes into the node's tool-call log, where computed fields and `ToolCallCondition`s read
it. A canned pair goes to the conversation's `CannedCallRecorder` instead of the
tool's executor. Whether the model may also call an automated tool is set on the task
schema (`TaskSchema.system_only_tool_names`).

A reminder or request args (`AutoModelRequestArgs`) that no model request could take
are a bug in the schema and raise out of the conversation's turn (`Conversation`). A
reminder an automation makes again under a `RefirePolicy` is one more reminder: earlier
ones stay for their own lifetimes.
"""

from abc import abstractmethod
from functools import cached_property
from typing import TYPE_CHECKING, Annotated, Final, Self, override

from pydantic import AfterValidator, Field, SkipValidation, model_validator
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart
from pydantic_ai.models.openrouter import OpenRouterModelSettings

from pyricles.message.parts import PyriclesToolCallPart
from pyricles.message.system_reminder import (
    ReminderLifetime,
    make_system_reminder,
)
from pyricles.orchestration.schemas.condition import (
    AndCondition,
    AutomationCondition,
    AutomationOperand,
    ContextCondition,
    InputCondition,
    NodeEntryCondition,
    OrCondition,
    RefireLeafCondition,
)
from pyricles.orchestration.schemas.function_definition import (
    FunctionDefinition,
)
from pyricles.orchestration.schemas.ids import IdMixin
from pyricles.orchestration.schemas.var_refs import VarRef, VarSource
from pyricles.util.pydantic import DefaultBaseModel
from pyricles.util.types import JsonObject
from pyricles.util.undefined import UNDEFINED, Undefinable, is_defined

if TYPE_CHECKING:
    from pyricles.orchestration.schemas.var_refs import VarRefs

# The settings an automation may set.
UNLOCKED_REQUEST_ARG_NAMES: Final = frozenset({"tool_choice", "parallel_tool_calls"})


def _check_request_args(
    request_args: OpenRouterModelSettings,
) -> OpenRouterModelSettings:
    if not request_args:
        raise ValueError("Automated request args set nothing")
    if locked_arg_names := request_args.keys() - UNLOCKED_REQUEST_ARG_NAMES:
        raise ValueError(
            f"Automated request args {sorted(locked_arg_names)} are not unlocked"
        )
    # Key access, not `.get`: see `is_reasoning_requested`. Forcing a call, `"required"`
    # or a tool list, is not unlocked.
    if "tool_choice" in request_args and request_args["tool_choice"] not in (
        "auto",
        "none",
    ):
        raise ValueError("Automated tool_choice is 'auto' or 'none'")
    return request_args


# Settings for the model request that follows an automated sequence, layered over the
# node's and the run's for that one request. Only unlocked keys are allowed, and at
# least one must be set.
type AutoModelRequestArgs = Annotated[
    OpenRouterModelSettings, AfterValidator(_check_request_args)
]


class AutoToolCall(DefaultBaseModel):
    """One tool call of an automated sequence. With an `output` it is a canned pair:
    the tool never runs, and the output is the call's result everywhere the call is
    seen. Without one, the call is executed as the model's own would be."""

    tool_name: str
    # Not validated here, just as a model's arguments are taken as sent; the tool
    # validates them when the call is executed.
    arguments: SkipValidation[JsonObject]
    # A string, since the model reads every tool result as text.
    output: Undefinable[str] = UNDEFINED

    @property
    def is_canned(self) -> bool:
        return is_defined(self.output)


class _AutoMessageBase(DefaultBaseModel):
    @abstractmethod
    def to_model_message(self) -> ModelMessage:
        """The message, as the history stores it."""


class AutoToolCalls(_AutoMessageBase):
    """Tool calls made at once, in order: the canned ones first, then the executed
    ones, since a canned result cannot follow a result that is still to come."""

    calls: tuple[AutoToolCall, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_order(self) -> Self:
        has_seen_executed_call = False
        for call in self.calls:
            if not call.is_canned:
                has_seen_executed_call = True
            elif has_seen_executed_call:
                raise ValueError(
                    f"The canned call to {call.tool_name!r} follows a call to be "
                    "executed: canned calls must come first"
                )
        return self

    @property
    def has_executed_calls(self) -> bool:
        return any(not call.is_canned for call in self.calls)

    def to_call_parts(self) -> list[PyriclesToolCallPart]:
        """Fresh pyricles tool call ids on every conversion."""
        return [
            PyriclesToolCallPart(call.tool_name, dict(call.arguments))
            for call in self.calls
        ]

    @override
    def to_model_message(self) -> ModelResponse:
        return ModelResponse(parts=self.to_call_parts())


def _strip_non_blank(text: str) -> str:
    if not (stripped := text.strip()):
        raise ValueError("An automated message is blank")
    return stripped


# Limit on the authored length of a reminder or text reply. The text can include
# runtime data, so `pyricles.lint.text_limits` checks the source, not the value.
AUTO_SYSTEM_REMINDER_TEXT_MAX_CHARS: Final = 800
AUTO_TEXT_TEXT_MAX_CHARS: Final = AUTO_SYSTEM_REMINDER_TEXT_MAX_CHARS

# Stripped, as the model's text is stored.
type NonBlankText = Annotated[str, AfterValidator(_strip_non_blank)]


class AutoText(_AutoMessageBase):
    """A reply to the customer. It ends the turn, so it must be the last message of
    its sequence."""

    text: NonBlankText

    @override
    def to_model_message(self) -> ModelResponse:
        return ModelResponse(parts=[TextPart(self.text)])


class AutoSystemReminder(_AutoMessageBase):
    """An instruction to the model, which the customer never sees, shown in the model's
    requests for `lifetime`."""

    text: NonBlankText
    lifetime: ReminderLifetime

    @override
    def to_model_message(self) -> ModelRequest:
        return make_system_reminder(self.text)


type AutoMessage = AutoToolCalls | AutoText | AutoSystemReminder


class AutoMessageSequence(DefaultBaseModel):
    """What one automation makes: messages in order. A text must come last, as it
    ends the turn. Calls to be executed may be followed only by reminders, as nothing
    else can be written before their results arrive. A turn-scoped reminder may not
    be followed by a text, and a sequence ending in a text may not set request args,
    since no model request would follow to take either."""

    messages: tuple[AutoMessage, ...] = Field(min_length=1)
    next_request_args: AutoModelRequestArgs | None = None

    @model_validator(mode="after")
    def _check_shape(self) -> Self:
        for index, message in enumerate(self.messages):
            later_messages = self.messages[index + 1 :]
            match message:
                case AutoText() if later_messages:
                    raise ValueError("Only the last message can be a text")
                case AutoToolCalls() if message.has_executed_calls and not all(
                    isinstance(m, AutoSystemReminder) for m in later_messages
                ):
                    raise ValueError(
                        "Only system reminders can follow calls to be executed"
                    )
                case AutoSystemReminder(lifetime=ReminderLifetime.TURN) if any(
                    isinstance(m, AutoText) for m in later_messages
                ):
                    raise ValueError(
                        "A turn-scoped system reminder comes before a text, which "
                        "ends the turn before any model request can see the reminder"
                    )
                case _:
                    pass
        if self.next_request_args is not None and isinstance(
            self.messages[-1], AutoText
        ):
            raise ValueError(
                "A sequence ending in a text sets request args, but no model request "
                "follows to take them"
            )
        return self

    @property
    def called_tool_names(self) -> frozenset[str]:
        """The tools the sequence calls, canned or executed."""
        return frozenset(
            call.tool_name
            for message in self.messages
            if isinstance(message, AutoToolCalls)
            for call in message.calls
        )


class AutomationDefinition(FunctionDefinition[AutoMessageSequence]):
    """Builds an automated sequence: `func` returns it.

    It runs each time the automation fires. While an arg it requires is unset (a
    field, or a tool that has not succeeded in the visit), the automation does not
    fire, even though its condition holds; an arg whose parameter is annotated
    `Undefinable[...]` reaches `func` as `UNDEFINED` instead. A `func` that raises, or
    that calls a tool `called_tool_names` leaves out, is a bug in the schema: the error
    propagates out of the conversation's turn. A constant sequence is best built once,
    at module level, where its shape is checked as the module loads.
    """

    args: tuple[VarRef, ...] = ()
    # Every tool the sequences name, canned or executed: the schema's checks run on
    # it. Required, as a forgotten declaration would pass every check for nothing.
    called_tool_names: frozenset[str]


class Automation(IdMixin, DefaultBaseModel):
    """A sequence the conversation makes itself in its node. The node is checked as it
    is entered, after a model response's tool calls have all run, and after another
    automated sequence. The automation fires at the first check in the visit where
    `condition` holds, and again at a later check each time a leaf of `condition`
    carrying a `RefirePolicy` has been triggered and `condition` holds. Without such a
    leaf it fires at most once per visit.

    A second automated reply from the same node instance in one turn raises
    (`Conversation`), so a reply automation with a policy must not watch what another
    automation of the node may write in the same turn.

    A `condition` that could hold on the context and input alone must carry
    `NodeEntryCondition`, and is then an entry automation: it may fire as the node is
    entered, when its state and tool calls are still unset, so its computation may
    read those only through parameters that take them unset (`Undefinable[...]`).
    An `OrCondition` may put branches that read state and tool calls beside an entry
    branch, as long as every branch that could hold on entry is marked.
    """

    condition: AutomationCondition
    computation_def: AutomationDefinition

    @model_validator(mode="after")
    def _check_condition(self) -> Self:
        automation_label = self.get_label()
        if _uses_node_entry_condition(self.condition):
            _check_entry_use(self.condition)
            if _reads_state_or_tool_calls(self.computation_def.required_var_refs):
                raise ValueError(
                    f"{automation_label} is an entry automation, but its computation "
                    "requires state or tool calls, which are unset when the node is "
                    "entered. Take each as `Undefinable[...]`, or move what a state or "
                    "tool-call trigger should send into a separate automation with "
                    "only that trigger"
                )
        elif self.condition.could_hold_on_entry():
            raise ValueError(
                f"{automation_label} can hold on the node's context and input alone, "
                "so it would fire on entry: mark it with NodeEntryCondition"
            )
        if own_called_tool_names := (
            frozenset(self.var_refs.get_names(VarSource.TOOL_CALL))
            & self.computation_def.called_tool_names
        ):
            raise ValueError(
                f"{automation_label} reads calls to its own tools "
                f"{sorted(own_called_tool_names)}, so it could never fire before its "
                "own calls"
            )
        return self

    @cached_property
    def refire_leaves(self) -> tuple[RefireLeafCondition, ...]:
        return self.condition.get_refire_leaves()

    def get_label(self) -> str:
        """How error messages name the automation."""
        if called_tool_names := self.computation_def.called_tool_names:
            return f"The automation of {sorted(called_tool_names)}"
        return "The automated message"

    @property
    def var_refs(self) -> VarRefs:
        """What the automation reads, in its computation or its condition."""
        return self.computation_def.var_refs | self.condition.var_refs


def _uses_node_entry_condition(condition: AutomationOperand) -> bool:
    return any(
        isinstance(leaf, NodeEntryCondition) for leaf in condition.get_leaf_conditions()
    )


def _reads_state_or_tool_calls(var_refs: VarRefs) -> bool:
    return bool(
        var_refs.get_names(VarSource.STATE) or var_refs.get_names(VarSource.TOOL_CALL)
    )


def _holds_on_node_entry_alone(condition: AutomationOperand) -> bool:
    return condition.could_hold_with(NodeEntryCondition)


def _check_entry_use(condition: AutomationCondition) -> None:
    """Raise `ValueError` if `condition`, which uses `NodeEntryCondition`, misuses it.

    The check is conservative: `NodeEntryCondition` belongs in a conjunction of
    context and input conditions alone, so a correct but roundabout condition such
    as `AndCondition(NodeEntryCondition(), OrCondition(input, tool_call))` is refused
    in favour of its canonical form,
    `OrCondition(AndCondition(NodeEntryCondition(), input), tool_call)`.
    """
    # A refire leaf anywhere in the condition refires the automation.
    _check_composites(condition, has_refire_leaves=bool(condition.get_refire_leaves()))
    if _reads_state_or_tool_calls(condition.var_refs) and condition.could_hold_with(
        (InputCondition, ContextCondition)
    ):
        raise ValueError(
            "The automation can fire on entry through a branch without "
            "NodeEntryCondition, beside branches that read state or tool calls: add "
            "NodeEntryCondition to every branch that fires on entry"
        )


def _check_composites(condition: AutomationOperand, *, has_refire_leaves: bool) -> None:
    """Raise `ValueError` if a composite in `condition`, checked innermost first, puts
    an entry branch beside a sibling that reads state or tool calls.

    In an `AndCondition`, an entry branch is any branch that uses `NodeEntryCondition`.
    In an `OrCondition`, it is a branch that can hold on `NodeEntryCondition` alone,
    and the check is skipped when the whole condition has a refire policy."""
    match condition:
        case AndCondition():
            is_marked = _uses_node_entry_condition
            misuse_message = (
                "conjoins NodeEntryCondition with a state or tool-call condition: "
                "write each way to fire on entry as its own OrCondition branch, "
                "holding NodeEntryCondition with only context and input conditions"
            )
        case OrCondition():
            is_marked = _holds_on_node_entry_alone
            misuse_message = (
                "has an OrCondition branch that holds on NodeEntryCondition alone "
                "beside state or tool-call branches, with no RefirePolicy: it fires on "
                "entry and never again, so those other branches can never fire it"
            )
        case _:
            return
    for child in condition.conditions:
        _check_composites(child, has_refire_leaves=has_refire_leaves)
    # A refire policy refires the automation after its entry firing, through any
    # branch, so no branch beside one that holds outright is dead.
    if isinstance(condition, OrCondition) and has_refire_leaves:
        return
    for i, child in enumerate(condition.conditions):
        if is_marked(child) and any(
            _reads_state_or_tool_calls(sibling.var_refs)
            for j, sibling in enumerate(condition.conditions)
            if j != i
        ):
            raise ValueError(f"The automation {misuse_message}")
