# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""Tool definitions are tau2's own `openai_schema` output for the fork's toolkits, so
the models see exactly what an official tau2 run shows them. Arguments reach the
toolkit unvalidated, as in tau2, except that a stringified object argument is decoded
(`JsonStringArgsToolset`).
"""

from dataclasses import dataclass
from enum import Enum
from functools import cache
from typing import TYPE_CHECKING, Final, override

from pydantic import Field, InstanceOf
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import ToolFailed, ToolFailedError
from pydantic_ai.messages import ToolReturn

from bench.domains.common import ToolType, to_json_str
from bench.domains.telecom.environment import TelecomEnvironment
from bench.domains.telecom.utils import TELECOM_DATA_DIR
from bench.types import BenchToolCall, Requestor
from pyricles.orchestration import ToolSchema
from pyricles.orchestration.tools import (
    JsonStringArgsToolset,
    build_schema_toolset,
)
from pyricles.util.pydantic import DefaultBaseModel

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pydantic import ValidationError
    from pydantic_ai import RunContext
    from pydantic_ai.capabilities.abstract import (
        ValidatedToolArgs,
        WrapToolExecuteHandler,
    )
    from pydantic_ai.exceptions import ModelRetry
    from pydantic_ai.messages import ToolCallPart, ToolReturnPart
    from pydantic_ai.tools import ToolDefinition

    from pyricles.orchestration.tools import (
        CannedCallRecorder,
        ToolExecutor,
    )
    from pyricles.util.types import JsonValue

TOOL_SCHEMAS_PATH: Final = TELECOM_DATA_DIR / "tool_schemas.json"


class _PlainFailure(Enum):
    """An enum because Pydantic AI's instrumentation serializes a result's metadata
    into its span, and a bare `object()` sentinel cannot be serialized."""

    PLAIN_FAILURE = "plain_failure"


PLAIN_FAILURE: Final = _PlainFailure.PLAIN_FAILURE


class ToolSchemas(DefaultBaseModel):
    assistant: tuple[ToolSchema, ...]
    user: tuple[ToolSchema, ...]


@cache
def load_tool_schemas() -> ToolSchemas:
    return ToolSchemas.model_validate_json(TOOL_SCHEMAS_PATH.read_text())


def tool_schemas_for(requestor: Requestor) -> tuple[ToolSchema, ...]:
    schemas = load_tool_schemas()
    return schemas.assistant if requestor is Requestor.ASSISTANT else schemas.user


@cache
def tool_names_for(requestor: Requestor) -> frozenset[str]:
    return frozenset(schema.name for schema in tool_schemas_for(requestor))


class ToolDeps(DefaultBaseModel):
    env: InstanceOf[TelecomEnvironment]
    tool_calls: list[BenchToolCall] = Field(default_factory=list[BenchToolCall])


def build_tool_executor(name: str, requestor: Requestor) -> ToolExecutor[ToolDeps]:
    """A failed agent tool records the call, then raises `ToolFailed` so the graph can
    see the failure; `RecordToolFailures` turns it back into the `Error: ...` result
    tau2 shows. A user's tool returns that result directly.
    """

    def run(ctx: RunContext[ToolDeps], **arguments: JsonValue) -> str:
        response = ctx.deps.env.get_response(name, arguments, requestor)
        ctx.deps.tool_calls.append(
            BenchToolCall(
                id=ctx.tool_call_id or "",
                name=name,
                arguments=arguments,
                requestor=requestor,
                output=response.content,
                error=response.error,
            )
        )
        if response.error and requestor is Requestor.ASSISTANT:
            raise ToolFailed(response.content)
        return response.content

    return run


def build_canned_call_recorder(requestor: Requestor) -> CannedCallRecorder[ToolDeps]:
    """Records a graph automation's canned call as never executed: the action is
    graded on the call, and evaluator replay skips it."""

    def record(
        ctx: RunContext[ToolDeps], call: ToolCallPart, result: ToolReturnPart, /
    ) -> None:
        toolkit = ctx.deps.env.get_toolkit(requestor)
        if toolkit.tool_type_by_name()[call.tool_name] is ToolType.WRITE:
            raise ValueError(
                f"{call.tool_name} is a WRITE tool: a canned call to it would leave "
                "the environment without the write"
            )
        ctx.deps.tool_calls.append(
            BenchToolCall(
                id=call.tool_call_id,
                name=call.tool_name,
                arguments=call.args_as_dict(),
                requestor=requestor,
                output=to_json_str(result.content),
                executed=False,
            )
        )

    return record


def tool_executors_for(requestor: Requestor) -> dict[str, ToolExecutor[ToolDeps]]:
    return {
        schema.name: build_tool_executor(schema.name, requestor)
        for schema in tool_schemas_for(requestor)
    }


def build_toolset(
    requestor: Requestor, tool_schemas: Sequence[ToolSchema] | None = None
) -> JsonStringArgsToolset[ToolDeps]:
    """For an agent that runs the tools outside a graph; pair it with that side's
    `RecordToolFailures`. `tool_schemas` replaces only the definitions the model sees.
    """
    if tool_schemas is None:
        tool_schemas = tool_schemas_for(requestor)
    executors = tool_executors_for(requestor)
    if unknown := {schema.name for schema in tool_schemas} - executors.keys():
        raise ValueError(f"Not {requestor.value} tools: {sorted(unknown)}")
    return JsonStringArgsToolset(build_schema_toolset(tool_schemas, executors))


@dataclass
class RecordToolFailures(AbstractCapability[ToolDeps]):
    """Answer unparseable tool arguments with an `Error: ...` result, as tau2 does,
    where Pydantic AI would ask the model to retry and then abort the run. The tools
    skip schema validation, so only arguments that are not valid JSON get here.

    Also answer a failed agent tool (`build_tool_executor`) with its bare text, as tau2
    does, rather than Pydantic AI's `{"error": ...}` wrapping. The result's
    `PLAIN_FAILURE` metadata, which the model is not sent, marks it for the failure
    metrics.

    A failure of any other tool in the same run (the pyricles agent's state tools) is
    left to the normal retry path.
    """

    requestor: Requestor

    @override
    async def wrap_tool_execute(
        self,
        ctx: RunContext[ToolDeps],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: WrapToolExecuteHandler,
    ) -> object:
        try:
            return await handler(args)  # pyright: ignore[reportAny]
        except ToolFailedError as e:
            if tool_def.name not in tool_names_for(self.requestor):
                raise
            return ToolReturn(e.tool_failed.content, metadata=PLAIN_FAILURE)

    @override
    async def on_tool_validate_error(
        self,
        ctx: RunContext[ToolDeps],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: str | dict[str, object],
        error: ValidationError | ModelRetry,
    ) -> dict[str, object]:
        if tool_def.name not in tool_names_for(self.requestor):
            raise error
        output = f"Error: {error}"
        ctx.deps.tool_calls.append(
            BenchToolCall(
                id=call.tool_call_id,
                name=call.tool_name,
                # Only a string can fail validation here (see the docstring).
                arguments={"raw_arguments": str(args)},
                requestor=self.requestor,
                output=output,
                error=True,
                executed=False,
            )
        )
        raise ToolFailed(output)
