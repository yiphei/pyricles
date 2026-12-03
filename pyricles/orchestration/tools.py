# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""The tools a task exposes: its own tools plus its state tools, if it has any, each
call handed on to be logged (`tool_calls`).

State tools are generated, one `update_state_<field>` per non-computed state field.
Tools are built with `Tool.from_schema` rather than from a Python signature: for the
state tools that keeps the argument's envelope (`{"<field>": ...}`), which a signature
with a single model-typed parameter would flatten into the model's own schema.
"""

from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final, Protocol, override

from pydantic_ai.exceptions import ModelRetry, ToolFailed
from pydantic_ai.tools import Tool
from pydantic_ai.toolsets import CombinedToolset, FunctionToolset, WrapperToolset

from pyricles.orchestration.schemas.field import build_fields_json_schema
from pyricles.orchestration.schemas.state_tool_names import (
    get_state_field_name,
    get_state_tool_name,
)
from pyricles.orchestration.state import StateUpdateError
from pyricles.orchestration.tool_calls import ToolCallRecord
from pyricles.util.types import parse_json_object

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from collections.abc import Set as AbstractSet

    from pydantic_ai import RunContext
    from pydantic_ai.messages import ToolCallPart, ToolReturnPart
    from pydantic_ai.toolsets import AbstractToolset, ToolsetTool

    from pyricles.orchestration.schemas.root_graph_schema import (
        RootGraphSchema,
    )
    from pyricles.orchestration.schemas.state_schema import StateField
    from pyricles.orchestration.schemas.tool_schema import ToolSchema
    from pyricles.orchestration.state import TaskStateManager
    from pyricles.orchestration.tool_calls import ToolCallRecorder
    from pyricles.util.types import JsonValue


# Sets one state field, by name, from the model's raw value.
type StateUpdater = Callable[[str, object], None]


class _Automated:
    """The `metadata` of a call the conversation makes itself (`ToolManager.handle_call`
    hands it to the toolsets as `RunContext.tool_call_metadata`)."""


AUTOMATED: Final = _Automated()

# Leads the description of a system-only tool, so the model reads it as not its own. It
# does not say the tool was run: a system-only tool need not be automated, and an
# automation need not fire.
SYSTEM_ONLY_NOTE: Final = (
    "Called for you by the system when this task needs it; you never call it."
)


def _add_system_only_note(description: str | None) -> str:
    return f"{SYSTEM_ONLY_NOTE}\n\n{description or ''}".rstrip()


@dataclass
class SystemOnlyToolset[DepsT](WrapperToolset[DepsT]):
    """Shows the system-only tools with `SYSTEM_ONLY_NOTE` leading their descriptions,
    and refuses a call to one unless it is the conversation's own (`AUTOMATED`
    metadata).

    It wraps the recording toolset, so a refused call is recorded nowhere: not in the
    task's log, where a failed call would unsettle a `ToolCallCondition`, nor by the
    tool's executor, which never runs.
    """

    system_only_tool_names: AbstractSet[str]

    @override
    async def get_tools(self, ctx: RunContext[DepsT]) -> dict[str, ToolsetTool[DepsT]]:
        tools = await super().get_tools(ctx)
        return {
            name: replace(
                tool,
                tool_def=replace(
                    tool.tool_def,
                    description=_add_system_only_note(tool.tool_def.description),
                ),
            )
            if name in self.system_only_tool_names
            else tool
            for name, tool in tools.items()
        }

    @override
    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, object],
        ctx: RunContext[DepsT],
        tool: ToolsetTool[DepsT],
    ) -> object:
        if name in self.system_only_tool_names and not isinstance(
            ctx.tool_call_metadata,  # pyright: ignore[reportAny]
            _Automated,
        ):
            raise ToolFailed(
                f"Error: {name} is called for you by the system when this task needs "
                "it; you never call it."
            )
        return await super().call_tool(name, tool_args, ctx, tool)  # pyright: ignore[reportAny]


def decode_json_string_args(tool_args: Mapping[str, object]) -> dict[str, object]:
    """`tool_args`, with each top-level string that decodes to a JSON object replaced
    by that object. Anything else, nested values included, is left as is."""
    decoded_args = dict(tool_args)
    for arg_name, value in tool_args.items():
        if not isinstance(value, str):
            continue
        # Not JSON, or JSON but not an object.
        with suppress(ValueError):
            decoded_args[arg_name] = parse_json_object(value)
    return decoded_args


@dataclass
class JsonStringArgsToolset[DepsT](WrapperToolset[DepsT]):
    """Some models send an object argument as its JSON string, failing validation on
    every retry. No tool here takes a serialized JSON object as a string, so such a
    string is always an object the model stringified; a tool that does need raw JSON
    text breaks this rule.
    """

    @override
    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, object],
        ctx: RunContext[DepsT],
        tool: ToolsetTool[DepsT],
    ) -> object:
        # A new dict: `tool_args` may be the call part's own, in the message history.
        return await super().call_tool(  # pyright: ignore[reportAny]
            name, decode_json_string_args(tool_args), ctx, tool
        )


@dataclass
class RecordingToolset[DepsT](WrapperToolset[DepsT]):
    """Hands each call made through it, as it ends, to `record`; a call that raises is
    recorded as failed and its error re-raised."""

    record: ToolCallRecorder

    @override
    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, object],
        ctx: RunContext[DepsT],
        tool: ToolsetTool[DepsT],
    ) -> object:
        try:
            output: object = await super().call_tool(name, tool_args, ctx, tool)  # pyright: ignore[reportAny]
        except Exception:
            self.record(ToolCallRecord(tool_name=name, arguments=tool_args))
            raise
        self.record(ToolCallRecord(tool_name=name, arguments=tool_args, output=output))
        return output


# Defined at runtime, not only for type checking: pydantic models name it in their
# field annotations, which it resolves even for fields it skips validating.
class ToolExecutor[DepsT](Protocol):
    """Runs one of the graph's tools, given the run context and then the arguments."""

    def __call__(self, ctx: RunContext[DepsT], /, **arguments: JsonValue) -> object: ...


class CannedCallRecorder[DepsT](Protocol):
    """What receives a canned pair (`AutoToolCall`) the conversation is about to make:
    the call and the result that stands for it, which no executor ever sees. It may
    raise to refuse the pair, and is given every pair of a response before any of it
    is made, so a refusal leaves nothing behind."""

    def __call__(
        self, ctx: RunContext[DepsT], call: ToolCallPart, result: ToolReturnPart, /
    ) -> None: ...


def build_state_update_tool[DepsT](
    state_field: StateField, update: StateUpdater
) -> Tool[DepsT]:
    def run(**arguments: JsonValue) -> str:
        try:
            update(state_field.name, arguments.get(state_field.name))
        except StateUpdateError as e:
            # Shown to the model as a retry prompt, spending one of the tool's retries.
            raise ModelRetry(str(e)) from None
        # JSON null, since Pydantic AI would send a `None` result as an empty string.
        return "null"

    tool = Tool[DepsT].from_schema(
        run,
        name=get_state_tool_name(state_field.name),
        description=f"Function to update the `{state_field.name}` field in the state",
        # The field's description is already in the prompt's state schema.
        json_schema=dict(
            build_fields_json_schema([state_field], with_descriptions=False)
        ),
        takes_ctx=False,
    )
    # Strict: every property of the record is required, optional ones included, so the
    # model is shown it must copy the whole value. Strict mode cannot express every
    # type: an untyped array raises when the request is built, but an open-ended
    # mapping (`dict[str, X]`) is silently narrowed to `{}` and a set loses
    # `uniqueItems`.
    tool.strict = True
    return tool


def build_state_update_toolset[DepsT](
    state_fields: Iterable[StateField], update: StateUpdater
) -> FunctionToolset[DepsT]:
    # No max_retries of its own: its tools use the run's, as the graph's tools do.
    return FunctionToolset[DepsT](
        [build_state_update_tool(f, update) for f in state_fields]
    )


def build_schema_toolset[DepsT](
    tool_schemas: Iterable[ToolSchema],
    executor_by_tool_name: Mapping[str, ToolExecutor[DepsT]],
) -> FunctionToolset[DepsT]:
    """Tool definitions bound to what runs them, one call at a time: the executors of
    one toolset may share mutable state."""
    return FunctionToolset[DepsT](
        [
            Tool[DepsT].from_schema(
                executor_by_tool_name[tool_schema.name],
                name=tool_schema.name,
                description=tool_schema.description,
                json_schema=dict(tool_schema.parameters),
                takes_ctx=True,
                sequential=True,
            )
            for tool_schema in tool_schemas
        ]
    )


def build_root_toolset[DepsT](
    schema: RootGraphSchema, executor_by_tool_name: Mapping[str, ToolExecutor[DepsT]]
) -> FunctionToolset[DepsT]:
    if missing_tool_names := schema.tool_names - executor_by_tool_name.keys():
        raise ValueError(f"No executor for tools: {sorted(missing_tool_names)}")
    return build_schema_toolset(schema.tool_schemas, executor_by_tool_name)


def build_task_toolset[DepsT](
    root_toolset: AbstractToolset[DepsT],
    tool_names: AbstractSet[str],
    state_manager: TaskStateManager | None,
    record: ToolCallRecorder,
    *,
    system_only_tool_names: AbstractSet[str] = frozenset(),
) -> AbstractToolset[DepsT]:
    """The task's tools: those of `root_toolset` named in `tool_names`, plus the state
    tools it may use right now. Every call that runs is handed to `record`.

    The state filter is evaluated on every request, so a field that becomes updatable
    after a state update gets its tool on the next request.
    """
    toolsets: list[AbstractToolset[DepsT]] = [
        root_toolset.filtered(lambda _ctx, tool_def: tool_def.name in tool_names)
    ]
    if state_manager is not None:
        state_toolset: FunctionToolset[DepsT] = build_state_update_toolset(
            state_manager.schema.non_computed_fields, state_manager.update
        )
        toolsets.append(
            state_toolset.filtered(
                lambda _ctx, tool_def: (
                    get_state_field_name(tool_def.name)
                    in state_manager.updatable_field_names
                )
            )
        )
    # Decoded outside the recorder, which records the arguments it is handed.
    decoding_toolset: AbstractToolset[DepsT] = JsonStringArgsToolset(
        RecordingToolset(CombinedToolset(toolsets), record=record)
    )
    if not system_only_tool_names:
        return decoding_toolset
    return SystemOnlyToolset(
        decoding_toolset, system_only_tool_names=system_only_tool_names
    )
