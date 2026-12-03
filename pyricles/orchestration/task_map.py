# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""The map of a conversation's tasks in the prompt: the tasks already visited, as a
path, and those ahead, as the edges reachable from the current task. Graphs are
flattened to their tasks."""

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

from pyricles.orchestration.schemas.task_schema import TaskSchema
from pyricles.util.pydantic import DefaultBaseModel

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pyricles.orchestration.graph import Graph
    from pyricles.orchestration.schemas.graph_schema import GraphSchema
    from pyricles.orchestration.schemas.node_schema import NodeSchema


class TaskRef(NamedTuple):
    """A task as the prompt shows it; it keeps its id in every section."""

    node_schema_id: int
    description: str


# One edge of the graph ahead, from source to target.
type TaskEdge = tuple[TaskRef, TaskRef]


class FutureTasks(DefaultBaseModel):
    edges: tuple[TaskEdge, ...]
    # Whether the walk ran into a task already on its path, i.e. a loop lies ahead.
    has_cycle: bool


def compute_future_tasks[DepsT](graph: Graph[DepsT]) -> FutureTasks:
    """Every edge reachable from `graph`'s current task, depth first and in declaration
    order, every graph flattened to its tasks: an edge into a graph node leads to
    its start task, and the end tasks of a nested graph lead on to where its node
    leads. A spent back edge of a graph the conversation is in is skipped; one of
    a graph it would enter afresh, by an outer loop, is not."""
    edges: list[TaskEdge] = []
    # A task is walked once per visit. Where an outer loop would enter its graph
    # afresh, it is walked again with its back edges unspent, even if the pass the
    # conversation is in already has it on the path.
    walked_visits: set[_Visit] = set()
    # Counted per task, not per visit: a task on the path under any instance closes a
    # loop.
    on_path_count_by_node_schema_id: Counter[int] = Counter()
    has_cycle = False

    def walk(task_node_schema: NodeSchema, chain: tuple[_Level[DepsT], ...]) -> None:
        nonlocal has_cycle
        walked_visits.add(_get_visit(task_node_schema, chain))
        on_path_count_by_node_schema_id[task_node_schema.id] += 1
        for target_node_schema, target_chain in _iter_successor_tasks(
            task_node_schema, chain
        ):
            edge = (get_task_ref(task_node_schema), get_task_ref(target_node_schema))
            # The map shows edges, so each is added once, whatever instance it is
            # reached under.
            if edge not in edges:
                edges.append(edge)
            if on_path_count_by_node_schema_id[target_node_schema.id]:
                has_cycle = True
            if _get_visit(target_node_schema, target_chain) not in walked_visits:
                walk(target_node_schema, target_chain)
        on_path_count_by_node_schema_id[task_node_schema.id] -= 1

    walk(graph.current_task_node.schema, _get_active_levels(graph))
    return FutureTasks(edges=tuple(edges), has_cycle=has_cycle)


def _get_active_levels[DepsT](graph: Graph[DepsT]) -> tuple[_Level[DepsT], ...]:
    levels: list[_Level[DepsT]] = []
    holder_node_schema: NodeSchema | None = None
    for active in graph.active_graphs:
        levels.append(
            _Level(
                schema=active.schema,
                graph=active,
                holder_node_schema=holder_node_schema,
            )
        )
        holder_node_schema = active.current_node.schema
    return tuple(levels)


@dataclass(frozen=True)
class _Level[DepsT]:
    """One graph on the way down to a task, for the future walk: its schema, the
    conversation's instance of it if the task is reached through the graph the
    conversation is in, and the node holding it in its parent."""

    schema: GraphSchema
    graph: Graph[DepsT] | None
    holder_node_schema: NodeSchema | None

    @property
    def instance_key(self) -> int | None:
        return None if self.graph is None else id(self.graph)


# A task and the instance key of each graph it is reached through, outermost
# first (`None`: an instance an outer loop would enter afresh).
type _Visit = tuple[int, tuple[int | None, ...]]


def _get_visit[DepsT](
    node_schema: NodeSchema, chain: tuple[_Level[DepsT], ...]
) -> _Visit:
    return node_schema.id, tuple(level.instance_key for level in chain)


def _iter_successor_tasks[DepsT](
    node_schema: NodeSchema, chain: tuple[_Level[DepsT], ...]
) -> Iterator[tuple[NodeSchema, tuple[_Level[DepsT], ...]]]:
    """The tasks `node_schema`, a node of `chain[-1]`'s graph, leads to, each with the
    chain it is reached under: the entry tasks of the targets of its edges, and, if it
    is an end node of a nested graph, what the node holding that graph leads to."""
    level = chain[-1]
    for edge_schema in level.schema.edge_schemas_by_source_id.get(node_schema.id, ()):
        if level.graph is not None and level.graph.is_spent(edge_schema):
            continue
        yield _get_entry_task(edge_schema.target, chain)
    # Only the outermost level, the root's, has no holder.
    if level.schema.is_end_node(node_schema) and level.holder_node_schema is not None:
        yield from _iter_successor_tasks(level.holder_node_schema, chain[:-1])


def _get_entry_task[DepsT](
    node_schema: NodeSchema, chain: tuple[_Level[DepsT], ...]
) -> tuple[NodeSchema, tuple[_Level[DepsT], ...]]:
    """The task entered first when `node_schema`, a node of `chain[-1]`'s graph, is
    entered by an edge: itself, or down through the graphs it holds to their start
    task. A graph entered by an edge is entered afresh, whatever instance of it the
    conversation may be in, so it carries no instance."""
    procedure_schema = node_schema.procedure
    if isinstance(procedure_schema, TaskSchema):
        return node_schema, chain
    return _get_entry_task(
        procedure_schema.start_node_schema,
        (
            *chain,
            _Level(schema=procedure_schema, graph=None, holder_node_schema=node_schema),
        ),
    )


def get_task_ref(node_schema: NodeSchema) -> TaskRef:
    return TaskRef(node_schema.id, node_schema.procedure.description)
