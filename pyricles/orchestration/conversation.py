# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""One conversation walking a graph: the model loop for each of the agent's turns.

Each turn, the model is called until it answers with text and no tool calls. As the turn
begins and after each response's tool calls, the node is settled (`_settle`): the
automations that fire add their messages to the history as if the model had sent them,
and a completed node transitions within the same turn, so the model's next request
already carries the new node's prompt, tools and automated messages. A turn
begins by settling because the start node's entry automations cannot run before the
first turn supplies what the tools need.

An automated text ends the turn as the model's own would, except that the node is
still settled after it, so a transition the text completes is made before the customer
replies.

A transition that fails with `EdgeSelectionError`, `InputConstructionError` or
`PromotionError` is a bug in the schema: it is raised out of `respond`, the
conversation stays in the node, and the node's next settle raises it again. An error
raised once the graph has already left the node (`Graph.advance`) breaks the
conversation, which must not be continued.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Final, assert_type, override

import logfire
from pydantic import ConfigDict, Field, PrivateAttr, SkipValidation
from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import ToolFailedError, ToolRetryError
from pydantic_ai.messages import (
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturn,
    ToolReturnPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.tool_manager import ToolManager
from pydantic_ai.usage import RunUsage

from pyricles.llm import LLMConfig, ModelFactory, request
from pyricles.message.history import History
from pyricles.message.parts import (
    PyriclesToolCallPart,
    PyriclesToolReturnPart,
    make_pyricles_return,
    to_pyricles_call,
    to_pyricles_return,
)
from pyricles.message.system_reminder import ReminderLifetime
from pyricles.orchestration.graph import Graph
from pyricles.orchestration.schemas.automation import (
    AutoMessageSequence,
    AutoModelRequestArgs,
    AutoSystemReminder,
    AutoText,
    AutoToolCalls,
)
from pyricles.orchestration.schemas.input_schema import Input
from pyricles.orchestration.schemas.root_graph_schema import RootGraphSchema
from pyricles.orchestration.tools import (
    AUTOMATED,
    CannedCallRecorder,
    ToolExecutor,
    build_root_toolset,
)
from pyricles.prompts.node_system import render_node_system_prompt
from pyricles.prompts.schema.guidelines import ModelGuidelinesBySlug
from pyricles.util.pydantic import ArbitraryDefaultBaseModel

if TYPE_CHECKING:
    from pydantic_ai.messages import ModelResponsePart, ToolReturnContent
    from pydantic_ai.models.openrouter import OpenRouterModelSettings

    from pyricles.orchestration.node import Node
    from pyricles.orchestration.task import Task

# Pydantic AI's per-tool budget: the model requests in a row in which one tool may fail
# before its next failure raises `UnexpectedModelBehavior` and ends the turn. Generous,
# so a stuck model loses the task rather than crashing the run.
MAX_TOOL_RETRIES: Final = 10


@dataclass(slots=True)
class _Turn[DepsT]:
    """State shared by the model requests of one `respond` call."""

    # The turn's deps and retry budgets; each step's own context is made from it.
    ctx: RunContext[DepsT]
    # The current node's tool manager, replaced when a node is entered and when a
    # step is prepared.
    tool_manager: ToolManager[DepsT]
    # The model request the turn is at, or about to make; 1 before the first.
    run_step: int = 1


@dataclass(slots=True)
class _PendingRequest:
    """Reminders and request args that automations queued for the next model request."""

    unseen_reminder_lifetimes: list[ReminderLifetime] = field(
        default_factory=list[ReminderLifetime]
    )
    request_args: AutoModelRequestArgs | None = None

    def add_reminder(self, lifetime: ReminderLifetime) -> None:
        self.unseen_reminder_lifetimes.append(lifetime)

    def set_request_args(self, args: AutoModelRequestArgs) -> None:
        if self.request_args is not None:
            logfire.warn(
                "automated request args replaced",
                replaced=self.request_args,
                args=args,
            )
        self.request_args = args
        logfire.info("automated request args", args=args)

    def drop_request_args(self) -> None:
        self.request_args = None

    def take_request_args(self) -> OpenRouterModelSettings:
        """Hand the pending args to the model request being made, which also sees every
        pending reminder, and clear both."""
        args = self.request_args or {}
        self.unseen_reminder_lifetimes.clear()
        self.request_args = None
        return args

    def check_reply(self, node_label: str) -> None:
        """Raise if a reply made in the node `node_label` leaves something for a
        model request the turn will not make."""
        if ReminderLifetime.TURN in self.unseen_reminder_lifetimes:
            raise RuntimeError(
                f"Node {node_label} automated a turn-scoped system reminder and "
                "a reply before any model request: the reply ends the turn, so no "
                "model request can see the reminder"
            )
        if self.request_args is not None:
            raise RuntimeError(
                f"Node {node_label} automated request args and a reply before "
                "any model request: the reply ends the turn, so no model request can "
                "take the args"
            )

    def check_transition(self, node_label: str) -> None:
        """Raise if the node `node_label`, transitioning, leaves something for a model
        request of its own."""
        if self.unseen_reminder_lifetimes:
            raise RuntimeError(
                f"Node {node_label} transitions with a system reminder no model "
                "request has seen: the reminder ends with the node's visit"
            )
        if self.request_args is not None:
            raise RuntimeError(
                f"Node {node_label} transitions with request args no model "
                "request has taken: the args are for the node's next request"
            )


class Conversation[DepsT](ArbitraryDefaultBaseModel):
    """Generic over the tool executors' dependencies, handed in per turn."""

    # Keeps the original error of a failed setup as the ValidationError's cause.
    model_config = ConfigDict(validation_error_cause=True)

    schema: RootGraphSchema  # pyright: ignore[reportIncompatibleMethodOverride]
    llm: LLMConfig
    # Guideline clauses per model; a node's prompt has those of the model its
    # requests go to.
    model_guidelines_by_slug: ModelGuidelinesBySlug | None = None
    model_factory: ModelFactory
    executor_by_tool_name: SkipValidation[Mapping[str, ToolExecutor[DepsT]]]
    # Receives each canned pair an automation makes, which no executor sees. With
    # `None`, they are kept only in the history and the node's log.
    canned_call_recorder: SkipValidation[CannedCallRecorder[DepsT] | None] = None
    capability: AbstractCapability[DepsT] | None = None
    # The graph's input. It is required exactly when the start node has an input
    # schema, and must then be an instance of that schema.
    input: Input | None = None
    history: History = Field(default_factory=History)
    _graph: Graph[DepsT] = PrivateAttr()
    # Outlives a turn: a visit-scoped reminder made beside an automated reply awaits
    # the next turn's first model request.
    _pending_request: _PendingRequest = PrivateAttr(default_factory=_PendingRequest)

    @override
    def model_post_init(self, context: object, /) -> None:
        super().model_post_init(context)
        # The graph checks that the input fits the schema.
        self._graph = Graph(
            schema=self.schema,
            root_toolset=build_root_toolset(self.schema, self.executor_by_tool_name),
            input=self.input,
        )
        self._on_node_entered()

    @property
    def graph(self) -> Graph[DepsT]:
        return self._graph

    def _on_node_entered(self) -> None:
        node_schema = self.graph.current_task_node.schema
        self.history.enter_node(node_schema.id)
        self._refresh_system_prompt()
        logfire.info(
            "node entered",
            node_schema_id=node_schema.id,
            task=node_schema.procedure.description,
            # Above zero in a loop's later passes, which is how to find them.
            earlier_visits=sum(
                node.schema.id == node_schema.id for node in self.graph.past_task_nodes
            ),
            model=self.resolve_llm().model,
        )

    def resolve_llm(self) -> LLMConfig:
        """The config of the current task's requests: the task's override, if any,
        layered over the run's."""
        llm_override = self.graph.current_task_node.procedure.schema.llm
        return self.llm if llm_override is None else llm_override.apply_to(self.llm)

    def _refresh_system_prompt(self) -> None:
        system_prompt = render_node_system_prompt(
            graph=self.graph,
            model_guidelines=None
            if self.model_guidelines_by_slug is None
            else self.model_guidelines_by_slug.get(self.resolve_llm().model),
        )
        if system_prompt != self.history.system_prompt:
            self.history.set_system_prompt(system_prompt)

    def _build_tool_manager(self) -> ToolManager[DepsT]:
        return ToolManager(
            self.graph.current_task_node.procedure.toolset,
            root_capability=self.capability,
            # The budget of an unknown tool name. A new manager, as on entering a node,
            # starts every count from the turn's context, i.e. from zero.
            default_max_retries=MAX_TOOL_RETRIES,
        )

    async def respond(self, text: str, *, deps: DepsT, max_requests: int) -> str | None:
        """Reply to the user's message, or `None` if `max_requests` ran out first."""
        # Whitespace-only text is kept: stripped, it would be an empty user message.
        self.history.add_user_prompt(text.strip() or text)
        # Left by a turn whose requests ran out: they were for a request never made.
        self._pending_request.drop_request_args()
        # Both live for the turn: the manager's per-step refresh short-circuits on a
        # repeated step number and would keep an earlier turn's `deps`.
        turn = _Turn(
            ctx=RunContext[DepsT](
                deps=deps,
                # Replaced every step by the model the step's node resolves to.
                model=self.model_factory(self.resolve_llm().model),
                usage=RunUsage(),
                # The budget of every tool of the node; a fresh context resets the
                # counts each turn, and a tool's success resets its own.
                max_retries=MAX_TOOL_RETRIES,
            ),
            tool_manager=self._build_tool_manager(),
        )
        # Prepared for step 1, so the loop's first `_prepare_tool_manager` leaves it as
        # it is.
        if (reply := await self._settle(turn)) is not None:
            return reply
        for step in range(1, max_requests + 1):
            turn.run_step = step
            self._refresh_system_prompt()
            # Per step, as the previous step may have transitioned to another node.
            llm = self.resolve_llm()
            await self._prepare_tool_manager(turn)
            settings = llm.settings | self._pending_request.take_request_args()
            response = await request(
                self.model_factory(llm.model),
                self.history.build_node_messages(
                    self.graph.visible_tool_calls.get_tool_name_filter
                ),
                settings=settings,
                # No `tool_choice` allowlist (an automation's args may only turn tools
                # off for a request): an automated tool stays in the definitions for
                # the model to read, and `SystemOnlyToolset` refuses a call to it.
                params=ModelRequestParameters(
                    function_tools=turn.tool_manager.tool_defs
                ),
            )
            response = _prepare_for_storage(response)
            self.history.append(response)
            tool_calls = [
                p for p in response.parts if isinstance(p, PyriclesToolCallPart)
            ]
            if not tool_calls:
                # Never empty: `request()` returns no response without tool calls or
                # non-blank text.
                return response.text or ""
            tool_return_parts = [
                await _execute_tool_call(turn.tool_manager, tool_call)
                for tool_call in tool_calls
            ]
            self.history.add_tool_results(tool_return_parts)
            if (reply := await self._settle(turn)) is not None:
                return reply
        return None

    async def _prepare_tool_manager(self, turn: _Turn[DepsT]) -> None:
        """Prepare `turn`'s tool manager for its step with the current node's model;
        a manager already prepared for the step is left as it is."""
        model = self.model_factory(self.resolve_llm().model)
        turn.tool_manager = await turn.tool_manager.for_run_step(
            replace(turn.ctx, run_step=turn.run_step, model=model)
        )

    async def _settle(self, turn: _Turn[DepsT]) -> str | None:
        """Make the current node's automated sequences whose conditions hold, one at a
        time (a sequence may fill what fires the next), transition while the node can,
        and settle the node entered in turn. Returns the automated reply that ended the
        turn, if one did; `turn` is left with the settled node's tool manager.

        A reply ends the turn but not the settling. A second reply from the same node
        instance raises `RuntimeError` as a bug in the schema; one from a node entered
        since supersedes the first, which is archived in the history, as the customer
        never saw it. A reminder or request args no model request could take raise too
        (`_PendingRequest`).

        The loop ends: transitions are finite, and an automation fires again only if a
        write or a successful call happened since it last fired. Within one settle only
        another automation's calls can supply one, and no automation reads its own calls
        or those of an automation it feeds (`TaskSchema` and `Automation` check this),
        so automations cannot feed each other in a cycle.
        """
        reply: _Reply[DepsT] | None = None
        while True:
            await self._prepare_tool_manager(turn)
            node = self.graph.current_task_node
            task = node.procedure
            if (sequence := task.fire_next_automation()) is not None:
                new_reply = await self._make_sequence(sequence, node, turn)
                if new_reply is not None:
                    if reply is not None:
                        # By identity: a revisit of the node is another instance.
                        if reply.node is node:
                            raise RuntimeError(
                                f"Node {node.schema.label} automated a second reply "
                                "in the turn, which cannot be delivered"
                            )
                        self.history.archive(reply.log_index)
                        logfire.info(
                            "automated reply superseded",
                            superseded=reply.text,
                            text=new_reply.text,
                        )
                    reply = new_reply
                if reply is not None:
                    self._pending_request.check_reply(node.schema.label)
                continue
            if not self.graph.can_advance():
                return None if reply is None else reply.text
            self._pending_request.check_transition(node.schema.label)
            self.graph.advance()
            self._on_node_entered()
            turn.tool_manager = self._build_tool_manager()

    async def _make_sequence(
        self,
        sequence: AutoMessageSequence,
        node: Node[Task[DepsT]],
        turn: _Turn[DepsT],
    ) -> _Reply[DepsT] | None:
        task = node.procedure
        for message in sequence.messages:
            match message:
                case AutoToolCalls():
                    await self._make_tool_calls(message, task, turn)
                case AutoText():
                    log_index = self.history.append(
                        message.to_model_message(), automated=True
                    )
                    logfire.info("automated reply", text=message.text)
                    return _Reply(text=message.text, log_index=log_index, node=node)
                case _:
                    _ = assert_type(message, AutoSystemReminder)
                    self.history.append(
                        message.to_model_message(),
                        automated=True,
                        reminder_lifetime=message.lifetime,
                    )
                    self._pending_request.add_reminder(message.lifetime)
                    logfire.info(
                        "automated system reminder",
                        text=message.text,
                        lifetime=message.lifetime,
                    )
        if (request_args := sequence.next_request_args) is not None:
            self._pending_request.set_request_args(request_args)
        return None

    async def _make_tool_calls(
        self,
        message: AutoToolCalls,
        task: Task[DepsT],
        turn: _Turn[DepsT],
    ) -> None:
        """Append the calls of `message` as one response and their results as one
        request: the canned pairs are recorded, and the other calls executed one at a
        time, in order."""
        call_parts = message.to_call_parts()
        # Each call with its definition and, if canned, the result that stands for it.
        planned_calls = [
            (
                call_part,
                auto_tool_call,
                make_pyricles_return(call_part, auto_tool_call.output)
                if auto_tool_call.is_canned
                else None,
            )
            for call_part, auto_tool_call in zip(call_parts, message.calls, strict=True)
        ]
        # Record every canned pair before appending anything, so a recorder that
        # refuses one by raising leaves the history untouched.
        if self.canned_call_recorder is not None:
            for call_part, _, canned_result in planned_calls:
                if canned_result is not None:
                    self.canned_call_recorder(turn.ctx, call_part, canned_result)
        logfire.info(
            "automated tool calls",
            calls=[
                {
                    "tool_name": auto_tool_call.tool_name,
                    "arguments": auto_tool_call.arguments,
                    "canned": auto_tool_call.is_canned,
                    "output": auto_tool_call.output
                    if auto_tool_call.is_canned
                    else None,
                }
                for auto_tool_call in message.calls
            ],
        )
        self.history.append(ModelResponse(parts=call_parts), automated=True)
        results: list[PyriclesToolReturnPart] = []
        for call_part, auto_tool_call, canned_result in planned_calls:
            if canned_result is None:
                results.append(
                    await _execute_automated_call(turn.tool_manager, call_part, task)
                )
            else:
                task.record_canned_call(auto_tool_call)
                results.append(canned_result)
        self.history.add_tool_results(results, automated=True)


@dataclass(frozen=True, slots=True)
class _Reply[DepsT]:
    """The automated reply a settle will deliver, unless a later node supersedes it."""

    text: str
    log_index: int
    node: Node[Task[DepsT]]


async def _execute_automated_call[DepsT](
    tool_manager: ToolManager[DepsT], call: PyriclesToolCallPart, task: Task[DepsT]
) -> PyriclesToolReturnPart:
    call_count = len(task.tool_calls)
    part = await _execute_tool_call(tool_manager, call, automated=True)
    # Read off the task's log, not the part: a capability may answer a failed call
    # with a plain result, and a call refused before it ran is not in the log at all.
    # Nothing retries an automated call, so the failure is logged.
    calls = task.tool_calls
    if len(calls) == call_count or not calls[-1].succeeded:
        logfire.warn(
            "automated call to {tool_name} failed: {error}",
            tool_name=call.tool_name,
            error=str(part.content),
        )
    return part


def _prepare_for_storage(response: ModelResponse) -> ModelResponse:
    """`response` as the history stores it: each tool call given a pyricles tool
    call id, and its text parts stripped, with any left empty dropped.

    The raw output is still in the request's Logfire trace.
    """
    parts: list[ModelResponsePart] = []
    for part in response.parts:
        if isinstance(part, ToolCallPart):
            parts.append(to_pyricles_call(part))
        elif not isinstance(part, TextPart):
            parts.append(part)
        elif content := part.content.strip():
            parts.append(replace(part, content=content))
    return replace(response, parts=parts)


def _unwrap_tool_return(result: object) -> tuple[ToolReturnContent, object]:
    """The content and metadata of a tool's result, which a tool or a capability may
    hand back wrapped in a `ToolReturn` to attach metadata the model is never sent.

    Raises `TypeError` for a wrapper that also carries content for a separate user
    message or deferred tool names: the conversation has no place for either.
    """
    if not isinstance(result, ToolReturn):
        return result, None
    if result.content is not None or result.tools is not None:
        raise TypeError(
            f"A tool result carries only a return value and metadata: {result!r}"
        )
    # Pydantic AI types both as `Any`.
    return result.return_value, result.metadata  # pyright: ignore[reportAny]


async def _execute_tool_call[DepsT](
    tool_manager: ToolManager[DepsT],
    tool_call: PyriclesToolCallPart,
    *,
    automated: bool = False,
) -> PyriclesToolReturnPart:
    """Run `tool_call`, made by an automation if `automated` and otherwise by the
    model, and return the part that answers it.

    A retry (arguments the tool refuses, or `ModelRetry`) answers only the model's
    call. The model cannot fix an automated call, and may not be allowed to call the
    tool itself, so an automated call gets a plain failed result with the same text.
    """
    with logfire.span(
        "tool call {name}",
        name=tool_call.tool_name,
        arguments=tool_call.args_as_dict(),
        automated=automated,
    ) as span:
        try:
            result = await tool_manager.handle_call(
                tool_call, metadata=AUTOMATED if automated else None
            )
        except ToolRetryError as e:
            retry_part = e.tool_retry
            # Typed wider for the output-validation path; a tool's retry is a result.
            if not isinstance(retry_part, ToolReturnPart):
                raise TypeError(f"A tool retry is not a result: {retry_part!r}") from e
            failed_part, span_attribute_name = retry_part, "retry"
        except ToolFailedError as e:
            failed_part, span_attribute_name = e.tool_failed, "failure"
        else:
            content, metadata = _unwrap_tool_return(result)
            span.set_attribute("result", content)
            return make_pyricles_return(tool_call, content, metadata=metadata)
        span.set_attribute(span_attribute_name, failed_part.content)
        if automated:
            return make_pyricles_return(
                tool_call, failed_part.content, outcome="failed"
            )
        return to_pyricles_return(failed_part, tool_call)
