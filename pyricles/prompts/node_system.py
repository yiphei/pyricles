# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""The node system prompt: the agent's instructions for the current node."""

from enum import Enum, auto
from typing import TYPE_CHECKING, Final

from pyricles.message.task_boundary import TASK_BOUNDARY_TAG
from pyricles.prompts.guidelines import GivenSection, render_guidelines

if TYPE_CHECKING:
    from collections.abc import Sequence
    from collections.abc import Set as AbstractSet

    from pyricles.orchestration.context import Context
    from pyricles.orchestration.graph import Graph
    from pyricles.orchestration.node import Node
    from pyricles.orchestration.schemas.input_schema import Input
    from pyricles.orchestration.schemas.prompt_fields import PromptFields
    from pyricles.orchestration.schemas.tool_schema import ToolSchema
    from pyricles.orchestration.state import TaskStateManager
    from pyricles.orchestration.task import Task
    from pyricles.orchestration.task_map import TaskEdge, TaskRef
    from pyricles.prompts.schema.guidelines import ModelGuidelines

_CURRENT_TASK_TAG: Final = "<current_task>"
_TASK_BOUNDARY_SECTION: Final = (
    "The sub-conversation directly pertinent to <current_task> starts after the"
    f" <{TASK_BOUNDARY_TAG}> message. All messages until <{TASK_BOUNDARY_TAG}>"
    " correspond to past tasks, so you may use them as a reference. The past tasks"
    " have fully dealt with them.\n\n"
)


class _StateFillMode(Enum):
    """How the current node's state, if it has one, is filled."""

    NONE = auto()
    SET_BY_AGENT = auto()
    # Computed fields alone: the agent has no update tool.
    READ_ONLY = auto()


def _get_state_fill_mode(
    shown_state_manager: TaskStateManager | None,
) -> _StateFillMode:
    if shown_state_manager is None:
        return _StateFillMode.NONE
    if shown_state_manager.schema.is_computed_only:
        return _StateFillMode.READ_ONLY
    return _StateFillMode.SET_BY_AGENT


def render_node_system_prompt[DepsT](
    *,
    graph: Graph[DepsT],
    model_guidelines: ModelGuidelines | None = None,
) -> str:
    node = graph.current_task_node
    task = node.procedure
    task_schema = task.schema
    # A state of hidden fields alone has nothing to show: the task reads as stateless.
    shown_state_manager = (
        None
        if task.state_manager is None or task.state_manager.schema.is_hidden_only
        else task.state_manager
    )
    state_fill_mode = _get_state_fill_mode(shown_state_manager)
    has_independent_fields = _has_shown_independent_fields(shown_state_manager)
    shown_input = _get_shown_input(task)
    has_automated_tools = bool(task_schema.automated_tool_names)
    has_system_only_tools = bool(task_schema.system_only_tool_names)
    future_tasks = graph.compute_future_tasks()
    has_task_boundary = bool(graph.past_task_refs)
    # Only sources already visited can have calls in the conversation. One not yet
    # visited (a loop's first pass, a branch not taken) is not named, and its tools
    # are not listed.
    visible_tool_calls = graph.visible_tool_calls
    shown_source_description_by_node_schema_id = {
        past_task.node_schema_id: past_task.description
        for past_task in graph.past_task_refs
        if past_task.node_schema_id in visible_tool_calls.source_node_schema_ids
    }
    shown_task_labels = tuple(shown_source_description_by_node_schema_id.values())
    shown_tool_names = frozenset[str]().union(
        *(
            visible_tool_calls.tool_names_by_source_node_schema_id[node_schema_id]
            for node_schema_id in shown_source_description_by_node_schema_id
        )
    )
    current_task_section = (
        _render_input(shown_input, task.shown_input_field_names)
        + _render_state(
            shown_state_manager,
            has_automated_tools=has_automated_tools,
            has_independent_fields=has_independent_fields,
        )
        + _render_previous_visit(
            node.previous_same_node,
            shown_state_manager,
            has_independent_fields=has_independent_fields,
            is_input_shown=shown_input is not None,
        )
        + (_TASK_BOUNDARY_SECTION if has_task_boundary else "")
    )
    current_task_mention = (
        _CURRENT_TASK_TAG if current_task_section else "the current task"
    )
    return (
        f"{graph.resolve_agent_text('agent_role_description')} "
        + _render_goals(
            current_task_mention,
            state_fill_mode,
            has_automated_tools=has_automated_tools,
            has_independent_fields=has_independent_fields,
        )
        + _render_instructions(task_schema.instructions, current_task_mention)
        + "This component captures info about the entire conversation\n"
        + "<conversation_info>\n\n"
        + _render_mission(graph.resolve_agent_text("objective_description"))
        + _render_past_tasks(graph.past_task_refs)
        + _render_past_tools(
            tuple(
                tool_schema
                for tool_schema in visible_tool_calls.source_tool_schemas
                if tool_schema.name in shown_tool_names
            ),
            shown_task_labels,
            current_task_mention,
        )
        + _render_future_tasks(
            node.schema.id,
            future_tasks.edges,
            current_task_mention,
            has_cycle=future_tasks.has_cycle,
        )
        + _render_context(task.context, node.shown_context_field_names)
        + "</conversation_info>\n\n"
        + (
            f"<current_task>\n\n{current_task_section}</current_task>\n\n"
            if current_task_section
            else ""
        )
        + _render_background(graph.resolve_agent_text("background_description"))
        + render_guidelines(
            has_task_boundary=has_task_boundary,
            sets_state=state_fill_mode is _StateFillMode.SET_BY_AGENT,
            has_system_only_tools=has_system_only_tools,
            has_shown_calls=bool(shown_task_labels),
            given_sections=frozenset(
                section
                for section, shown in (
                    (GivenSection.INPUT, shown_input is not None),
                    (
                        GivenSection.CONTEXT,
                        task.context.has_shown_fields(node.shown_context_field_names),
                    ),
                )
                if shown
            ),
            model_guidelines=model_guidelines,
        )
    )


def _has_shown_independent_fields(shown_state_manager: TaskStateManager | None) -> bool:
    """Whether the state shows an independent computed field: one the system sets on
    its own, from nothing the agent does."""
    return shown_state_manager is not None and bool(
        shown_state_manager.schema.independent_computed_field_names
        - shown_state_manager.schema.hidden_field_names
    )


def _render_state_goal(
    state_fill_mode: _StateFillMode,
    *,
    has_automated_tools: bool,
    has_independent_fields: bool,
) -> str:
    if state_fill_mode is _StateFillMode.NONE:
        return ""
    if state_fill_mode is _StateFillMode.SET_BY_AGENT:
        return (
            "- keep the state defined in <state> up to date. The state, not the"
            " conversation, decides whether the task is complete. Record a value with"
            " its update tool once you actually have it, from a tool result or from"
            " what the customer told you, and never before: a field simply stays unset"
            " while you wait for the customer's reply.\n"
        )
    filled_from = (
        "the results of tool calls, those the system makes for you in this task and"
        " those <instructions> tells you to make: you never set it yourself, so make"
        " the tool calls <instructions> calls for, if it calls for any,"
        if has_automated_tools
        else "the results of the tool calls you make in this task: you never set it"
        " yourself, so make the tool calls <instructions> calls for"
    )
    return (
        "- get the state defined in <state> filled. The state, not the conversation,"
        " decides whether the task is complete. It is filled in for you"
        + (", by the system on its own and" if has_independent_fields else "")
        + f" from {filled_from} until <awaited_fields> is empty.\n"
    )


def _render_goals(
    current_task_mention: str,
    state_fill_mode: _StateFillMode,
    *,
    has_automated_tools: bool,
    has_independent_fields: bool,
) -> str:
    current_task_phrase = (
        "the current task <current_task>"
        if current_task_mention == _CURRENT_TASK_TAG
        else "the current task"
    )
    state_goal = _render_state_goal(
        state_fill_mode,
        has_automated_tools=has_automated_tools,
        has_independent_fields=has_independent_fields,
    )
    return (
        "Right now, you are in a conversation with a customer to achieve a specific"
        " mission in <mission>. The mission is split into tasks that you complete one"
        " after the other, and your specific job now is to complete"
        f" {current_task_phrase}. When the task is complete you are handed the next one"
        " automatically. To complete the task successfully, you must do"
        f" {3 if state_goal else 2} things:\n"
        "- execute the instructions in <instructions>. <instructions> describes what"
        " the current task is about and what you are expected to do to complete it."
        " Do only that: other tasks cover the rest of the mission.\n"
        f"{state_goal}"
        "- adhere to the guidelines in <guidelines>. <guidelines> enumerates important"
        " guidelines on how you should behave and these must be strictly followed."
        " Think of these as instructions over <instructions>, or meta-instructions.\n\n"
    )


def _render_instructions(text: str, current_task_mention: str) -> str:
    return (
        f"This component describes the instructions for {current_task_mention}.\n"
        f"<instructions>\n{text}\n</instructions>\n\n"
    )


def _render_mission(objective: str) -> str:
    return (
        "This component describes the mission of the conversation.\n"
        f"<mission>\n{objective}\n</mission>\n\n"
    )


def _render_past_tasks(tasks: tuple[TaskRef, ...]) -> str:
    if not tasks:
        return ""
    node_declarations = "".join(
        f'    {task.node_schema_id}["{task.description}"]\n'
        for task in dict.fromkeys(tasks)
    )
    path = (
        f"    {' --> '.join(str(task.node_schema_id) for task in tasks)}\n"
        if len(tasks) > 1
        else ""
    )
    return (
        "This component enumerates already completed tasks, in the order you completed"
        " them, as a path with Mermaid syntax. A task that appears more than once on"
        " the path was repeated. A task keeps the same id wherever it is shown.\n"
        f"<past_tasks>\ngraph LR\n{node_declarations}{path}</past_tasks>\n\n"
    )


def _join_quoted(labels: Sequence[str]) -> str:
    """`"A"`, `"A" and "B"`, `"A", "B" and "C"`."""
    quoted = [f'"{label}"' for label in labels]
    if len(quoted) == 1:
        return quoted[0]
    return f"{', '.join(quoted[:-1])} and {quoted[-1]}"


def _render_past_tools(
    tool_schemas: tuple[ToolSchema, ...],
    shown_task_labels: tuple[str, ...],
    current_task_mention: str,
) -> str:
    """Definitions of the shown past tasks' tools that the current task lacks (the
    request carries the rest), so the model can read their calls. A listed tool may
    never have been called."""
    if not tool_schemas:
        return ""
    tool_definitions = "".join(
        f'<tool name="{tool_schema.name}">\n'
        f"<description>\n{tool_schema.description}\n</description>\n"
        f"<parameters>\n{tool_schema.parameters}\n</parameters>\n"
        "</tool>\n"
        for tool_schema in tool_schemas
    )
    return (
        "This component describes the tools of the past tasks whose tool calls are"
        f" kept in the conversation ({_join_quoted(shown_task_labels)}), for you to"
        f" read any such calls and their results as a reference. They are NOT tools of"
        f" {current_task_mention}: the tools you can call are only those provided to"
        " you with this request, and a call to a tool listed here is refused. Each"
        " tool is given with its name, its description and the JSON schema of its"
        " arguments.\n"
        f"<past_tools>\n{tool_definitions}</past_tools>\n\n"
    )


_CURRENT_TASK_MARKER: Final = " (this is the current present step)"


def _render_future_tasks(
    current_node_schema_id: int,
    future_edges: tuple[TaskEdge, ...],
    current_task_mention: str,
    *,
    has_cycle: bool,
) -> str:
    """The current node is marked wherever it appears, so each id keeps one label."""
    if not future_edges:
        return ""

    def render_mermaid_node(task: TaskRef) -> str:
        marker = (
            _CURRENT_TASK_MARKER
            if task.node_schema_id == current_node_schema_id
            else ""
        )
        return f'{task.node_schema_id}["{task.description}{marker}"]'

    mermaid_edges = "".join(
        f"    {render_mermaid_node(source)} --> {render_mermaid_node(target)}\n"
        for source, target in future_edges
    )
    shape = "directed graph" if has_cycle else "DAG"
    return (
        "This component enumerates future tasks that will take place after you"
        f" successfully complete {current_task_mention}. The future tasks are"
        f" represented as a {shape} with Mermaid syntax.\n"
        f"<future_tasks>\ngraph TD\n{mermaid_edges}</future_tasks>\n\n"
    )


def _get_shown_input[DepsT](task: Task[DepsT]) -> Input | None:
    if task.input is None or not task.input.has_shown_fields(
        task.shown_input_field_names
    ):
        return None
    return task.input


def _render_context(
    context: Context, selected_field_names: AbstractSet[str] | None
) -> str:
    if not context.has_shown_fields(selected_field_names):
        return ""
    return (
        "This component provides the conversational context. It captures key values"
        " collected during the conversation in the past tasks, and thus prior to this"
        " step. It contains valuable information that help you accomplish the"
        " <instructions>. Both the context data and its JSON schema are provided.\n"
        "<conversational_context>\n"
        f"{_render_data_and_schema(context, selected_field_names)}"
        "</conversational_context>\n\n"
    )


def _render_input(
    node_input: Input | None, selected_field_names: AbstractSet[str] | None
) -> str:
    if node_input is None:
        return ""
    return (
        "This component provides the input to <current_task>: values that were fixed"
        " when the task began and do not change while you carry it out. They are given"
        " to you, not collected by you, and help you accomplish the <instructions>."
        " Both the input data and its JSON schema are provided.\n"
        "<input>\n"
        f"{_render_data_and_schema(node_input, selected_field_names)}"
        "</input>\n\n"
    )


def _render_data_and_schema(
    prompt_fields: PromptFields, selected_field_names: AbstractSet[str] | None
) -> str:
    return (
        f"<data>\n{prompt_fields.dump_data(selected_field_names)}\n</data>\n"
        "<json_schema>\n"
        f"{prompt_fields.build_json_schema(selected_field_names)}\n"
        "</json_schema>\n"
    )


def _render_state(
    shown_state_manager: TaskStateManager | None,
    *,
    has_automated_tools: bool,
    has_independent_fields: bool,
) -> str:
    if shown_state_manager is None:
        return ""
    computed_field_names = (
        shown_state_manager.schema.computation_by_computed_field_name.keys()
    )
    shown_computed_field_names = (
        computed_field_names - shown_state_manager.schema.hidden_field_names
    )
    awaited_field_names = sorted(
        (shown_state_manager.reached_field_names & shown_computed_field_names)
        - shown_state_manager.assigned_field_names
    )
    if shown_state_manager.schema.is_computed_only:
        filled_from = (
            "the results of tool calls, those the system makes for you in this task"
            " and those <instructions> tells you to make:"
            if has_automated_tools
            else "the results of the tool calls you make in this task:"
        )
        return (
            "This component describes the state. <json_schema> contains the state's"
            " JSON schema. <data> shows the current up-to-date state data. Every field"
            " is filled in for you, "
            + ("by the system on its own or " if has_independent_fields else "")
            + f"from {filled_from} you never set them and have no tool to."
            " <awaited_fields> lists the ones still empty, which those tool calls"
            " fill.\n"
            "<state>\n"
            f"<json_schema>\n{shown_state_manager.build_json_schema()}\n</json_schema>\n"
            f"<data>\n{shown_state_manager.dump_data()}\n</data>\n"
            f"<awaited_fields>\n{awaited_field_names}\n</awaited_fields>\n"
            "</state>\n\n"
        )
    unset_field_names = sorted(shown_state_manager.unassigned_updatable_field_names)
    tool_calls_phrase = (
        "tool calls (yours, and those the system makes for you in this task)"
        if has_automated_tools
        else "your tool calls"
    )
    computed_fields_note = (
        (
            " Fields marked readOnly in the schema are filled in for you, from the"
            f" results of {tool_calls_phrase} and from the other fields, or by the"
            " system on its own: you never set them, and <awaited_fields> lists the"
            " ones still empty, which those tool calls, or the system, fill."
            if has_independent_fields
            else " Fields marked readOnly in the schema are filled in for you, from the"
            f" results of {tool_calls_phrase} and from the other fields: you never set"
            " them, and <awaited_fields> lists the ones still empty, which those"
            " tool calls fill."
        )
        if shown_computed_field_names
        else ""
    )
    # Only the fields the agent will have to set count: a later sequence of computed
    # fields alone leaves it nothing further to set, so the paragraph would be untrue.
    later_field_count = len(
        frozenset(shown_state_manager.schema.field_names).difference(
            shown_state_manager.reached_field_names, computed_field_names
        )
    )
    # The number is not shown: a count of the later fields would be read as what
    # remains, and the task may well end before they are all reached.
    later_fields_note = (
        " The state has further fields, shown only once the ones shown now are set:"
        " so the fields shown are not the last ones, you are not told how many"
        " follow, and after each update you read <unset_fields> again for what comes"
        " next. Never tell the customer that what you ask for is the last thing, or"
        " how many more are left: the task simply ends when it is complete."
        if later_field_count
        else ""
    )
    awaited_fields_block = (
        f"<awaited_fields>\n{awaited_field_names}\n</awaited_fields>\n"
        if shown_computed_field_names
        else ""
    )
    return (
        "This component describes the state. <json_schema> contains the state's JSON"
        " schema. <data> shows the current up-to-date state data. <unset_fields> shows"
        f" the {len(unset_field_names)} state fields that you need to set now, each"
        f" with its own update tool.{computed_fields_note}{later_fields_note}\n"
        "<state>\n"
        f"<json_schema>\n{shown_state_manager.build_json_schema()}\n</json_schema>\n"
        f"<data>\n{shown_state_manager.dump_data()}\n</data>\n"
        f"<unset_fields>\n{unset_field_names}\n</unset_fields>\n"
        f"{awaited_fields_block}"
        "</state>\n\n"
    )


def _render_previous_visit[DepsT](
    previous_same_node: Node[Task[DepsT]] | None,
    shown_state_manager: TaskStateManager | None,
    *,
    has_independent_fields: bool,
    is_input_shown: bool,
) -> str:
    """What a repeated task is told about its previous pass.

    A state the agent sets shows nothing of the previous pass: its values are out of
    date, and the agent would copy them if they were shown. The agent is sent back to
    the task's beginning only until this pass has set something.
    """
    if previous_same_node is None:
        return ""
    repeating_sentence = (
        "You have carried out this task before in this conversation and are now"
        f" repeating it: the earlier pass is before <{TASK_BOUNDARY_TAG}>."
    )
    if (
        shown_state_manager is not None
        and not shown_state_manager.schema.is_computed_only
    ):
        # Computed fields do not count as set by the agent, even when one of its
        # tool calls fills them.
        if (
            shown_state_manager.assigned_field_names
            - shown_state_manager.schema.computation_by_computed_field_name.keys()
        ):
            return (
                f"{repeating_sentence} You are partway through this pass: <state> holds"
                " what you have set in it so far, and <unset_fields> what is left.\n\n"
            )
        return (
            f"{repeating_sentence} Start it again from its beginning, as <instructions>"
            " describes. "
            + (
                "<state> started over, and every field you set must be set again"
                if has_independent_fields
                else "<state> started empty, and every field must be set again"
            )
            + f" from what happens after <{TASK_BOUNDARY_TAG}>.\n\n"
        )
    # Both passes run the same task, so the previous state is shown only when this
    # one's is. The input can differ: each pass shows the fields its own visit
    # selected (`Task.shown_input_field_names`), possibly none.
    previous_input = _get_shown_input(previous_same_node.procedure)
    previous_state_manager = (
        None
        if shown_state_manager is None
        else previous_same_node.procedure.state_manager
    )
    if previous_input is None and previous_state_manager is None:
        return f"{repeating_sentence}\n\n"
    input_block = (
        ""
        if previous_input is None
        else "<previous_input>\n"
        "<data>\n"
        f"{previous_input.dump_data(previous_same_node.procedure.shown_input_field_names)}\n"
        "</data>\n"
        "</previous_input>\n\n"
    )
    state_block = (
        ""
        if previous_state_manager is None
        else "<previous_state>\n"
        f"<data>\n{previous_state_manager.dump_data()}\n</data>\n"
        "</previous_state>\n\n"
    )
    refill_sentence = (
        "<state> started over: the system sets some of its fields on its own, and the"
        f" tool calls you make after <{TASK_BOUNDARY_TAG}> fill the others."
        if has_independent_fields
        else "<state> started empty and is filled in again from the tool calls you"
        f" make after <{TASK_BOUNDARY_TAG}>."
    )
    current_input_sentence = (
        "<input> is what applies now"
        if is_input_shown
        else "you are given no input on this pass"
    )
    if previous_input is None:
        framing = (
            " <previous_state> shows the state as it stood when you last completed it."
            f" It is a record of that pass, not the current state: {refill_sentence}"
        )
    elif previous_state_manager is None:
        framing = (
            " <previous_input> shows the input you were given on that pass. It is a"
            f" record of that pass, not the current input: {current_input_sentence}."
        )
    else:
        framing = (
            " <previous_input> shows the input you were given on that pass, and"
            " <previous_state> shows the state as it stood when you last completed it."
            " They are records of that pass, not the current input or state:"
            f" {current_input_sentence}, {refill_sentence}"
        )
    return f"{repeating_sentence}{framing}\n{input_block}{state_block}"


def _render_background(text: str) -> str:
    if not text:
        return ""
    return (
        "This component contains background knowledge and context that you are"
        " expected to know.\n"
        f"<background>\n{text}\n</background>\n\n"
    )
