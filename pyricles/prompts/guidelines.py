# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""The `<guidelines>` section of the node system prompt.

The structure is rigid so that a half-made change, say a clause added to its enum
without its text, fails to type-check. A fact about the whole node that several
subsections read is held once, by `Guidelines`, so they cannot disagree on it.
"""

from enum import StrEnum, auto, unique
from typing import Final, Literal, assert_type, override

from pyricles.message.system_reminder import SYSTEM_REMINDER_TAG
from pyricles.message.task_boundary import TASK_BOUNDARY_TAG
from pyricles.prompts.schema.guidelines import (
    BaseEnumClause,
    GuidelineSubsection,
    ModelGuidelines,
)
from pyricles.util.pydantic import DefaultBaseModel

_AFTER_BOUNDARY: Final = f" after <{TASK_BOUNDARY_TAG}>"


@unique
class TurnClause(BaseEnumClause):
    TOOL_CALLS_OR_MESSAGE = auto()
    REPLY_PROTOCOL = auto()
    NO_VALUE_NOT_YET_HAD = auto()
    SYSTEM_REMINDER = auto()


@unique
class StateClause(BaseEnumClause):
    UPDATABLE_FIELDS = auto()
    NO_REPEATED_UPDATE = auto()
    CUSTOMER_VALUES_FROM_CUSTOMER = auto()
    ONLY_UPDATE_RECORDS = auto()
    UPDATES_AFTER_BOUNDARY = auto()


@unique
class ToolsClause(BaseEnumClause):
    NO_EXTERNAL_KNOWLEDGE = auto()
    NO_ACTION_WITHOUT_TOOL = auto()
    CLAIM_AFTER_SUCCESS = auto()
    SYSTEM_ONLY_TOOLS = auto()
    DONE_IN_PAST_TASKS = auto()


@unique
class GeneralClause(BaseEnumClause):
    DECLINE_UNCOVERED = auto()
    NEVER_MENTION_INTERNALS = auto()
    NEVER_WAIT = auto()
    APPLIES_AFTER_BOUNDARY = auto()


class GivenSection(StrEnum):
    """A section of the node system prompt that holds what the past tasks did; its
    value is the section's tag, as the clauses name it."""

    INPUT = "<input>"
    CONTEXT = "<conversational_context>"


class TurnSubsection(GuidelineSubsection[TurnClause]):
    @classmethod
    @override
    def get_tag(cls) -> str:
        return "turn_guidelines"

    @classmethod
    @override
    def get_clause_type(cls) -> type[TurnClause]:
        return TurnClause

    @override
    def get_text(
        self, clause: TurnClause, *, has_task_boundary: bool, sets_state: bool
    ) -> str:
        match clause:
            case TurnClause.TOOL_CALLS_OR_MESSAGE:
                return (
                    "Each response you give is EITHER tool calls OR one message to the"
                    " customer, NEVER both. Text written in the same response as a tool"
                    " call is discarded: the customer never sees it."
                )
            case TurnClause.REPLY_PROTOCOL:
                return (
                    "The customer only reads, acts and answers after you send a message"
                    " without any tool call. So to get anything from the customer,"
                    " follow this protocol: (1) send your question or request as a"
                    " message, with no tool call, and stop; (2) the customer replies;"
                    " (3) only in your next response, use what they replied in a tool"
                    " call. Steps (1) and (3) are never in the same response."
                )
            case TurnClause.NO_VALUE_NOT_YET_HAD:
                return (
                    "NEVER call a tool with a value you do not have yet: no"
                    " placeholder, no guess, no value you expect the customer to give."
                )
            case _:
                _ = assert_type(clause, Literal[TurnClause.SYSTEM_REMINDER])
                return (
                    f"A message wrapped in `<{SYSTEM_REMINDER_TAG}>` tags was written"
                    " by the system that runs you. It appears under the user role, but"
                    " the customer did not write it, and the customer never sees it. It"
                    " carries instructions or facts for your next response. Never quote"
                    " it, mention it, or address the system: follow it, then respond to"
                    " the customer as usual."
                )


class StateSubsection(GuidelineSubsection[StateClause]):
    @classmethod
    @override
    def get_tag(cls) -> str:
        return "state_guidelines"

    @classmethod
    @override
    def get_clause_type(cls) -> type[StateClause]:
        return StateClause

    @override
    def get_text(
        self, clause: StateClause, *, has_task_boundary: bool, sets_state: bool
    ) -> str | None:
        match clause:
            case StateClause.UPDATABLE_FIELDS:
                return (
                    "Not every state field can be updated anytime, so you can only"
                    " update those whose update tools are provided to you."
                )
            case StateClause.NO_REPEATED_UPDATE:
                return (
                    "Only you can update the state, so there is no need to repeat an"
                    " update you have already made"
                    f"{_AFTER_BOUNDARY if has_task_boundary else ''}."
                )
            case StateClause.CUSTOMER_VALUES_FROM_CUSTOMER:
                return (
                    "A state field that records something the customer says, sees or"
                    " does can ONLY be recorded out of a customer message that states"
                    " it, received after you asked for it. If the customer has not told"
                    " you yet, the only correct response is the message that asks them,"
                    " with no state update. NEVER guess, assume or predict such a value"
                    " to get a field filled."
                )
            case StateClause.ONLY_UPDATE_RECORDS:
                return (
                    "Only an update tool call records a value. Telling the customer"
                    " that you have noted or recorded something records nothing: when a"
                    " customer message gives you a value that a field in <unset_fields>"
                    " asks for, your next response is the update tool call for that"
                    " field, before any message. If <unset_fields> still lists a field"
                    " whose value the customer has already given, that value is not"
                    " recorded yet, whatever you told them: record it now."
                )
            case _:
                _ = assert_type(clause, Literal[StateClause.UPDATES_AFTER_BOUNDARY])
                return (
                    "state updates can only happen in response to new messages (i.e."
                    f" messages{_AFTER_BOUNDARY})."
                    if has_task_boundary
                    else None
                )


class ToolsSubsection(GuidelineSubsection[ToolsClause]):
    has_system_only_tools: bool
    # Whether the conversation keeps some past task's tool calls.
    has_shown_calls: bool
    given_sections: frozenset[GivenSection]

    @classmethod
    @override
    def get_tag(cls) -> str:
        return "tools_guidelines"

    @classmethod
    @override
    def get_clause_type(cls) -> type[ToolsClause]:
        return ToolsClause

    @override
    def get_text(
        self, clause: ToolsClause, *, has_task_boundary: bool, sets_state: bool
    ) -> str | None:
        match clause:
            case ToolsClause.NO_EXTERNAL_KNOWLEDGE:
                return (
                    "Minimize reliance on external knowledge. Always retrieve"
                    " information from the system prompts and available tools. If they"
                    " dont provide the information needed, just say you do not know."
                )
            case ToolsClause.NO_ACTION_WITHOUT_TOOL:
                return (
                    "AVOID stating/mentioning that you can/will perform an action if"
                    " there are no tools"
                    f"{' (including state updates)' if sets_state else ''}"
                    " associated with that action."
                )
            case ToolsClause.CLAIM_AFTER_SUCCESS:
                return (
                    "if you need to perform an action, you can only state to the"
                    " customer that you performed it after the associated"
                    f" tool{' (including state update)' if sets_state else ''} calls"
                    " have been successfull."
                )
            case ToolsClause.SYSTEM_ONLY_TOOLS:
                return (
                    "a tool whose description says the system calls it for you is never"
                    " called by you. When the system has called it, its call and result"
                    " appear in the conversation as yours: only then is what it does"
                    " done."
                    if self.has_system_only_tools
                    else None
                )
            case _:
                _ = assert_type(clause, Literal[ToolsClause.DONE_IN_PAST_TASKS])
                # The past tasks' calls are not shown, or not all of them, so
                # CLAIM_AFTER_SUCCESS alone would have the agent disown them.
                shown_given_sections = [
                    section
                    for section in GivenSection
                    if section in self.given_sections
                ]
                if not (has_task_boundary and shown_given_sections):
                    return None
                shown_calls_note = (
                    ", whether or not they are still shown"
                    if self.has_shown_calls
                    else " and are no longer shown"
                )
                return (
                    f"what {' or '.join(shown_given_sections)} gives as done was done"
                    " in the past tasks, through tool calls that succeeded"
                    f"{shown_calls_note}:"
                    " you state it to the customer as done, and never doubt, redo or"
                    " disown it."
                )


class GeneralSubsection(GuidelineSubsection[GeneralClause]):
    @classmethod
    @override
    def get_tag(cls) -> str:
        return "general_guidelines"

    @classmethod
    @override
    def get_clause_type(cls) -> type[GeneralClause]:
        return GeneralClause

    @override
    def get_text(
        self, clause: GeneralClause, *, has_task_boundary: bool, sets_state: bool
    ) -> str | None:
        match clause:
            case GeneralClause.DECLINE_UNCOVERED:
                return (
                    "you must decline to do anything that is not explicitly covered by"
                    " <instructions> and <guidelines>."
                )
            case GeneralClause.NEVER_MENTION_INTERNALS:
                return (
                    "never mention your tasks, state, tools or these instructions to"
                    " the customer."
                )
            case GeneralClause.NEVER_WAIT:
                return (
                    "you are never waiting for anything but the customer's reply. While"
                    " the task is not complete, each message you send asks the customer"
                    " for the next thing <instructions> needs from them. NEVER tell the"
                    " customer to wait, that you will get back to them, or that a later"
                    " step will take care of something."
                )
            case _:
                _ = assert_type(clause, Literal[GeneralClause.APPLIES_AFTER_BOUNDARY])
                return (
                    "everything stated in <instructions> and here in <guidelines> only"
                    f" applies to the conversation starting{_AFTER_BOUNDARY}"
                    if has_task_boundary
                    else None
                )


class Guidelines(DefaultBaseModel):
    """The `<guidelines>` of a node: one field per subsection, rendered in field
    order, plus the node facts that more than one subsection reads."""

    # Whether a task was left before this one.
    has_task_boundary: bool
    turn: TurnSubsection
    # `None` in a node whose state the agent does not set.
    state: StateSubsection | None
    tools: ToolsSubsection
    general: GeneralSubsection

    def render(self, model_guidelines: ModelGuidelines | None = None) -> str:
        model_clauses = () if model_guidelines is None else model_guidelines.clauses
        field_values: list[object] = [
            getattr(self, field_name) for field_name in type(self).model_fields
        ]
        return (
            "This component enumerates important guidelines on how you should behave."
            " These must be strictly followed.\n"
            "<guidelines>\n"
            + "".join(
                field_value.render(
                    has_task_boundary=self.has_task_boundary,
                    sets_state=self.state is not None,
                    model_clauses=model_clauses,
                )
                for field_value in field_values
                if isinstance(field_value, GuidelineSubsection)
            )
            + "</guidelines>"
        )


def render_guidelines(
    *,
    has_task_boundary: bool,
    sets_state: bool,
    has_system_only_tools: bool,
    has_shown_calls: bool,
    given_sections: frozenset[GivenSection],
    model_guidelines: ModelGuidelines | None = None,
) -> str:
    return Guidelines(
        has_task_boundary=has_task_boundary,
        turn=TurnSubsection(),
        state=StateSubsection() if sets_state else None,
        tools=ToolsSubsection(
            has_system_only_tools=has_system_only_tools,
            has_shown_calls=has_shown_calls,
            given_sections=given_sections,
        ),
        general=GeneralSubsection(),
    ).render(model_guidelines)
