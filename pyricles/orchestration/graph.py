# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""Where a conversation is in its graph, and what earlier nodes left behind.

When a node transitions, the fields it promotes go into the graph's state, replacing
what an earlier node left; each node entered afterwards takes that state as its
context, on top of the context the graph itself was entered with (empty for the root).

Taking a back edge starts the loop over: the graph's state goes back to what it was
when the edge's target was last entered, so nothing promoted inside the loop outlives
the pass that set it. Only the target's input, which the back edge builds from its
source, carries into the next pass. Once a back edge has been taken `max_traversals`
times it no longer holds, and `MaxTraversalsCondition` holds whenever it otherwise
would, so an exit edge takes over.

Entering a node that holds a graph enters that graph's start node, and so on down to a
task (`current_task_node`). The inner graph is built afresh at every entry, so a
subgraph that an outer loop re-enters starts clean. The trail records every node left,
at any depth, in order, across the whole conversation. A node holding a graph
transitions once that graph is in a complete end node. An end node never transitions,
so its promotions are never applied; the outer node's edges read the inner graph's
state with them laid on top instead.
"""

from collections import Counter
from typing import TYPE_CHECKING, NamedTuple, Never, TypeIs, override

from pydantic import Field, InstanceOf, PrivateAttr, SkipValidation
from pydantic_ai.toolsets import AbstractToolset

from pyricles.orchestration.context import Context
from pyricles.orchestration.node import Node
from pyricles.orchestration.procedure import Procedure
from pyricles.orchestration.schemas.graph_schema import (
    AgentTextName,
    GraphSchema,
)
from pyricles.orchestration.schemas.root_graph_schema import RootGraphSchema
from pyricles.orchestration.schemas.task_schema import TaskSchema
from pyricles.orchestration.state import GraphStateManager
from pyricles.orchestration.task import Task
from pyricles.orchestration.task_map import (
    FutureTasks,
    TaskRef,
    compute_future_tasks,
    get_task_ref,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

    from pyricles.orchestration.schemas.edge_schema import EdgeSchema
    from pyricles.orchestration.schemas.input_schema import Input
    from pyricles.orchestration.schemas.node_schema import NodeSchema
    from pyricles.orchestration.schemas.tool_call_visibility import (
        VisibleToolCalls,
    )


# `Node` is invariant in its procedure, so a node of unknown kind is typed as this
# union rather than as `Node[Procedure]`.
type AnyNode[DepsT] = Node[Task[DepsT]] | Node[Graph[DepsT]]


def is_task_node[DepsT](node: AnyNode[DepsT]) -> TypeIs[Node[Task[DepsT]]]:
    return isinstance(node.procedure, Task)


def is_graph_node[DepsT](node: AnyNode[DepsT]) -> TypeIs[Node[Graph[DepsT]]]:
    return isinstance(node.procedure, Graph)


class EdgeSelectionError(Exception):
    """Exactly one of a node's edges must hold when it transitions; none or several
    did, so the edge conditions have a gap or overlap. The graph is left as it was."""


class InputConstructionError(Exception):
    """The edge a node transitions by could not build its target's input.

    Either its input computation failed (see `InputComputationDefinition`) or a
    computed field of that input that the target's state reads raised. The graph is
    left as it was."""


class _EdgeSelection(NamedTuple):
    spent_edge_schemas: Sequence[EdgeSchema]
    holding_edge_schemas: Sequence[EdgeSchema]


class Graph[DepsT](Procedure[GraphSchema, GraphStateManager]):
    # The root graph's tools (`build_root_toolset`), passed down to every graph: a
    # nested graph defines none of its own.
    root_toolset: InstanceOf[AbstractToolset[DepsT]]
    # Every node left so far, at any depth, in order; shared with the graphs nested in
    # this one. The root graph starts it empty.
    trail: SkipValidation[list[AnyNode[DepsT]]] = Field(
        default_factory=list[AnyNode[DepsT]]
    )
    _current_node: AnyNode[DepsT] = PrivateAttr()
    # The nodes this graph has left, in order; a node schema visited twice appears
    # twice.
    _past_nodes: list[AnyNode[DepsT]] = PrivateAttr(
        default_factory=list[AnyNode[DepsT]]
    )
    _traversal_count_by_edge_id: Counter[int] = PrivateAttr(
        default_factory=Counter[int]
    )

    @override
    def model_post_init(self, validation_context: object, /) -> None:
        super().model_post_init(validation_context)
        self._current_node = self._build_node(self.schema.start_node_schema, self.input)

    @property
    @override
    def label(self) -> str:
        # A root's description is empty: a description names a graph where it is
        # embedded, and a root never is.
        if self.schema.is_root:
            return "The graph"
        return f"Graph {self.schema.label}"

    @override
    def _create_state_manager(self) -> GraphStateManager | None:
        state_schema = self.schema.state_schema
        if state_schema is None:
            return None
        return GraphStateManager(state_schema, self.resolve_var_ref)

    @property
    def current_node(self) -> AnyNode[DepsT]:
        return self._current_node

    @property
    def current_task_node(self) -> Node[Task[DepsT]]:
        """The node of the task the conversation is in: this graph's current node, or
        down through the graph nodes to a task."""
        node = self._current_node
        if is_task_node(node):
            return node
        return node.procedure.current_task_node

    @property
    def active_graphs(self) -> tuple[Graph[DepsT], ...]:
        """This graph and the graphs it is in, down to the current task node's; this
        one first."""
        node = self._current_node
        if is_graph_node(node):
            return (self, *node.procedure.active_graphs)
        return (self,)

    @property
    def past_task_nodes(self) -> tuple[Node[Task[DepsT]], ...]:
        """Every task node left so far in the conversation, at any depth, in order."""
        return tuple(n for n in self.trail if is_task_node(n))

    @property
    def past_task_refs(self) -> tuple[TaskRef, ...]:
        return tuple(get_task_ref(node.schema) for node in self.past_task_nodes)

    @property
    def visible_tool_calls(self) -> VisibleToolCalls:
        """What the current task sees of other nodes' tool calls, as the root's
        schema resolves it."""
        if not isinstance(self.schema, RootGraphSchema):
            raise RuntimeError(  # noqa: TRY004
                f"{self.label} is not the root graph, which resolves tool call "
                "visibility"
            )
        return self.schema.visible_tool_calls_by_task_node_schema_id[
            self.current_task_node.schema.id
        ]

    def resolve_agent_text(self, text_name: AgentTextName) -> str:
        """The agent text `text_name` that applies in the current task: the innermost
        active graph's that sets it. The root sets all three."""
        for graph in reversed(self.active_graphs):
            if (text := graph.schema.get_agent_text(text_name)) is not None:
                return text
        raise RuntimeError(f"No active graph sets {text_name}")

    def _build_node(
        self, node_schema: NodeSchema, node_input: Input | None
    ) -> AnyNode[DepsT]:
        if self._state_manager is None:
            context = self.context
            graph_state_values_on_entry = dict[str, object]()
        else:
            context = Context.from_state_manager(self._state_manager, base=self.context)
            graph_state_values_on_entry = self._state_manager.get_assigned_values()
        procedure_schema = node_schema.procedure
        if isinstance(procedure_schema, TaskSchema):
            return Node(
                schema=node_schema,
                procedure=Task(
                    schema=procedure_schema,
                    root_toolset=self.root_toolset,
                    context=context,
                    input=node_input,
                ),
                graph_state_values_on_entry=graph_state_values_on_entry,
                previous_same_node=self._find_previous_same_node(
                    node_schema, is_task_node
                ),
            )
        return Node(
            schema=node_schema,
            procedure=Graph(
                schema=procedure_schema,
                root_toolset=self.root_toolset,
                context=context,
                input=node_input,
                trail=self.trail,
            ),
            graph_state_values_on_entry=graph_state_values_on_entry,
            previous_same_node=self._find_previous_same_node(
                node_schema, is_graph_node
            ),
        )

    def _find_previous_same_node[NodeT](
        self,
        node_schema: NodeSchema,
        is_kind: Callable[[AnyNode[DepsT]], TypeIs[NodeT]],
    ) -> NodeT | None:
        """The latest node of `node_schema` anywhere in the conversation. Its schema
        fixes its kind; `is_kind` only lets the type say so."""
        return next(
            (
                n
                for n in reversed(self.trail)
                if n.schema.id == node_schema.id and is_kind(n)
            ),
            None,
        )

    def _iter_past_visits(self, node_schema: NodeSchema) -> Iterator[AnyNode[DepsT]]:
        """The visits to `node_schema` this graph left so far, the latest first."""
        return (n for n in reversed(self._past_nodes) if n.schema.id == node_schema.id)

    def get_traversal_count(self, edge_schema: EdgeSchema) -> int:
        return self._traversal_count_by_edge_id[edge_schema.id]

    @override
    def is_complete(self) -> bool:
        node = self._current_node
        return self.schema.is_end_node(node.schema) and node.procedure.is_complete()

    def get_assigned_state_values(self) -> Mapping[str, object]:
        """The graph's state as its current node would leave it: an end node is never
        left by an edge, so what it promotes reaches the enclosing graph only this
        way. Once the graph is complete, the end node promotes as at a transition: a
        promotion function whose required arg is unset raises `PromotionError` rather
        than promoting nothing."""
        # Without state, no node of the graph promotes anything.
        if self._state_manager is None:
            return {}
        node = self._current_node
        promoted_values = node.get_promoted_values(is_transitioning=self.is_complete())
        if not promoted_values:
            return self._state_manager.get_assigned_values()
        return self._state_manager.preview_assigned_values(promoted_values)

    @override
    def get_state_value(self, name: str) -> object:
        values = self.get_assigned_state_values()
        if name in values:
            return values[name]
        return self._get_nonnull_state_manager().get_value(name)

    @override
    def _get_latest_tool_call(self, tool_name: str) -> Never:
        # `GraphSchema` refuses a tool-call read of a node holding a graph.
        raise RuntimeError(
            f"{self.label} makes no tool calls to read {tool_name!r} from"
        )

    @override
    def _get_latest_successful_tool_call(self, tool_name: str) -> Never:
        return self._get_latest_tool_call(tool_name)

    def can_advance(self) -> bool:
        """Whether the current node, or a node of a graph it holds, is complete and
        has outgoing edges. Which edge, if any, it leaves by is settled by
        `advance()`."""
        node = self._current_node
        if is_graph_node(node) and node.procedure.can_advance():
            return True
        return self._select_edges(node) is not None

    def advance(self) -> None:
        """Take the one edge that holds out of the current node and enter its target; a
        node holding a graph that can itself advance advances that graph instead. One
        task node is entered either way.

        The target's input is built first, from the current node as it stands; then the
        graph's state is settled, as the new node takes it as its context when it is
        built. An error up to then leaves every graph unchanged, but one raised while
        the target is built (by an independent `ComputedStateField` or the target's
        shown-fields function) comes after the graph has changed: the conversation
        must not be continued.
        """
        node = self._current_node
        if is_graph_node(node) and node.procedure.can_advance():
            node.procedure.advance()
            return
        selection = self._select_edges(node)
        if selection is None:
            raise RuntimeError(
                f"Node {node.schema.label} cannot advance: it is incomplete, no edge "
                "holds yet, or it is an end node"
            )
        spent_edge_schemas, holding_edge_schemas = selection
        if not holding_edge_schemas:
            raise EdgeSelectionError(
                f"No edge from {node.schema.label} holds; its edges go to "
                + _format_target_labels(
                    self.schema.edge_schemas_by_source_id[node.schema.id]
                )
                + "".join(
                    f"; the edge back to {e.target.label} would go round again but "
                    f"was taken {self.get_traversal_count(e)} times, its max_traversals"
                    for e in spent_edge_schemas
                )
            )
        if len(holding_edge_schemas) > 1:
            raise EdgeSelectionError(
                f"{len(holding_edge_schemas)} edges from {node.schema.label} hold, to "
                f"{_format_target_labels(holding_edge_schemas)}; exactly one must"
            )
        [edge_schema] = holding_edge_schemas
        target_input = _build_target_input(node, edge_schema)
        if edge_schema.id in self.schema.back_edge_ids:
            self._restart_loop_at(edge_schema.target)
        else:
            self._promote(node.get_promoted_values())
        self._traversal_count_by_edge_id[edge_schema.id] += 1
        self.leave_current_node()
        self._current_node = self._build_node(edge_schema.target, target_input)

    def leave_current_node(self) -> None:
        """Record the current node as left, on this graph's past nodes and on the
        trail; a node holding a graph goes on the trail after that graph's own current
        node."""
        node = self._current_node
        if is_graph_node(node):
            node.procedure.leave_current_node()
        self.trail.append(node)
        self._past_nodes.append(node)

    def _select_edges(self, node: AnyNode[DepsT]) -> _EdgeSelection | None:
        """`node`'s spent back edges whose own condition holds and its other edges
        that hold; `None` unless `node` can advance."""
        outgoing_edge_schemas = self.schema.edge_schemas_by_source_id.get(
            node.schema.id
        )
        if outgoing_edge_schemas is None or not node.procedure.is_complete():
            return None
        # A back edge's condition never uses `MaxTraversalsCondition`, so the flag
        # does not matter to it.
        spent_edge_schemas = [
            e
            for e in outgoing_edge_schemas
            if self.is_spent(e) and node.edge_holds(e, max_traversals_reached=False)
        ]
        spent_edge_schema_ids = {e.id for e in spent_edge_schemas}
        holding_edge_schemas = [
            e
            for e in outgoing_edge_schemas
            if e.id not in spent_edge_schema_ids
            and node.edge_holds(e, max_traversals_reached=bool(spent_edge_schemas))
        ]
        # Without a completion condition, the edges say whether the node is done. A
        # spent back edge does not: an exit edge may still be waiting on another field.
        if not node.schema.has_completion_condition and not holding_edge_schemas:
            return None
        return _EdgeSelection(spent_edge_schemas, holding_edge_schemas)

    def is_spent(self, edge_schema: EdgeSchema) -> bool:
        """Whether `edge_schema` is a back edge taken its `max_traversals` times."""
        max_traversals = self.schema.max_traversals_by_back_edge_id.get(edge_schema.id)
        return (
            max_traversals is not None
            and self.get_traversal_count(edge_schema) >= max_traversals
        )

    def _promote(self, promoted_values: Mapping[str, object]) -> None:
        if self._state_manager is None or not promoted_values:
            return
        self._state_manager.assign(promoted_values)

    def _restart_loop_at(self, node_schema: NodeSchema) -> None:
        """Set the graph's state back to what `node_schema`'s last visit was entered
        with, dropping what the loop's nodes promoted since."""
        # Swapped in only once filled: a computed field failing leaves the graph's
        # state as it was.
        state_manager = self._create_state_manager()
        if state_manager is None:
            return
        # A back edge's target lies on every path to its source, so it was left before.
        last_target_visit = next(self._iter_past_visits(node_schema))
        # The computed fields follow from the others again.
        state_manager.assign(
            {
                name: value
                for name, value in last_target_visit.graph_state_values_on_entry.items()
                if name not in state_manager.schema.computation_by_computed_field_name
            }
        )
        self._state_manager = state_manager

    def compute_future_tasks(self) -> FutureTasks:
        """The edges reachable from the current task (`task_map`)."""
        return compute_future_tasks(self)


# `AnyNode` names `Graph` before it exists; resolved here, where it does.
Graph.model_rebuild()


def _build_target_input[DepsT](
    node: AnyNode[DepsT], edge_schema: EdgeSchema
) -> Input | None:
    """The input of `edge_schema`'s target, built from `node`, the edge's source;
    `None` if the target takes none. Raises `InputConstructionError`."""
    input_computation_def = edge_schema.input_computation_def
    input_schema = edge_schema.target.input_schema
    # Both or neither: `EdgeSchema` checks.
    if input_computation_def is None or input_schema is None:
        return None
    kwargs = node.procedure.get_computation_kwargs(input_computation_def)
    if unset_arg_names := input_computation_def.get_unset_required_var_ref_names(
        kwargs
    ):
        raise InputConstructionError(
            f"The {edge_schema.label} could not build its target's input: the args "
            f"{unset_arg_names} it requires are unset"
        )
    try:
        target_input = input_computation_def.func(**kwargs)
        if not isinstance(target_input, input_schema):
            raise TypeError(  # noqa: TRY301
                f"expected an instance of {input_schema.__name__}, got "
                f"{type(target_input).__name__}"
            )
        # The target's state (or its start task's) and its shown-fields functions read
        # these fields when the target is built, after the graph's state has changed.
        # Reading them here makes a computed field that raises fail while the graph is
        # still untouched.
        for name in edge_schema.target.entry_var_ref_input_field_names:
            _ = target_input.get_value(name)
    except Exception as e:
        raise InputConstructionError(
            f"The {edge_schema.label} could not build its target's input"
            + (
                f" from the args {[arg.name for arg in input_computation_def.args]}"
                if input_computation_def.args
                else ""
            )
            + f": {type(e).__name__}: {e}"
        ) from e
    return target_input


def _format_target_labels(edge_schemas: Iterable[EdgeSchema]) -> str:
    return ", ".join(e.target.label for e in edge_schemas)
