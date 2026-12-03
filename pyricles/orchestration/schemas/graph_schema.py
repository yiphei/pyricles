# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""A graph definition: node schemas and the edges between them.

A conversation starts at the first node and ends at an end node, one without outgoing
edges.

Loops are allowed, each entered at a single node. The edge that closes one is a back
edge: its target lies on every path from the start node to its source. A conversation
may take a back edge only so many times (`EdgeSchema.max_traversals`); then it stops
holding and its source leaves by an exit edge, one whose condition uses
`MaxTraversalsCondition`, which every back edge's source must have.

Edges and tool-call visibilities hold the node schemas themselves, which must be the
very objects in `node_schemas` (a copy shares the id but is refused).

A graph declares its own state (`state_schema`): fields only its nodes' promotions
write, and fields computed from them, the graph's context and its input. Nodes on
alternative branches may promote into the same field.

A node may hold a graph. The conversation enters it at the graph's start node and leaves
it, by the node's edges, once the graph sits in an end node that is complete. The inner
nodes see the enclosing context on top of their graph's own, so a field the inner graph
declares under a name the context already holds must be the same field
(`RootGraphSchema`). A context field the graph reads but no node of it promotes is
required from the enclosing graph. A graph object is held by one node only: node ids key
the conversation's history and the runtime, so a subgraph used at two sites is built
twice.
"""

from collections import Counter
from functools import cached_property, reduce
from typing import TYPE_CHECKING, Final, Literal, Self, override

from pydantic import Field, PrivateAttr, model_validator

from pyricles.orchestration.context import Context
from pyricles.orchestration.schemas.context_analysis import ContextAnalysis
from pyricles.orchestration.schemas.edge_schema import EdgeSchema
from pyricles.orchestration.schemas.node_schema import NodeSchema
from pyricles.orchestration.schemas.procedure_schema import (
    ProcedureSchemaBase,
)
from pyricles.orchestration.schemas.state_schema import (
    ComputedStateField,
    GraphStateSchema,
)
from pyricles.orchestration.schemas.task_schema import TaskSchema
from pyricles.orchestration.schemas.tool_call_visibility import (
    ToolCallVisibility,
)
from pyricles.orchestration.schemas.var_refs import (
    ContextVarRead,
    VarRefs,
    VarSource,
)
from pyricles.util.digraph import Digraph
from pyricles.util.grouping import group_by
from pyricles.util.long_text import LimitedString
from pyricles.util.type_equality import are_same_type

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Container,
        Iterable,
        Iterator,
        Mapping,
        Sequence,
    )

    from pyricles.orchestration.schemas.input_schema import Input
    from pyricles.orchestration.schemas.state_update import (
        PromotionDefinition,
    )

DEFAULT_MAX_TRAVERSALS: Final = 3

type AgentRoleMaxChars = Literal[200]
type ObjectiveMaxChars = Literal[200]
type BackgroundMaxChars = Literal[1500]

type AgentTextName = Literal[
    "agent_role_description", "objective_description", "background_description"
]


class GraphSchema(ProcedureSchemaBase[GraphStateSchema]):
    node_schemas: tuple[NodeSchema, ...] = Field(min_length=1)
    edge_schemas: tuple[EdgeSchema, ...] = ()
    tool_call_visibilities: tuple[ToolCallVisibility, ...] = ()
    # Each inherited from the enclosing graph when unset; a root graph sets all three.
    # The prompt opens with the role, shows the objective as the mission and the
    # background as what the agent is expected to know.
    agent_role_description: LimitedString[AgentRoleMaxChars] | None = None
    objective_description: LimitedString[ObjectiveMaxChars] | None = None
    background_description: LimitedString[BackgroundMaxChars] | None = None
    _external_context_var_reads: tuple[ContextVarRead, ...] = PrivateAttr()

    @model_validator(mode="after")
    def _check_state(self) -> Self:
        for node_schema in self.node_schemas:
            if (promotion_def := node_schema.promotion_def) is not None:
                self._check_promotion_def_fields(node_schema, promotion_def)
        state_schema = self.state_schema
        if state_schema is None:
            return self
        for name in state_schema.field_names:
            if hasattr(Context, name):
                raise ValueError(
                    f"The graph's state field {name!r} is named like an attribute "
                    "of the context"
                )
        if unpromoted_field_names := [
            f.name
            for f in state_schema.non_computed_fields
            if f.name not in self.promoter_node_schemas_by_field_name
        ]:
            raise ValueError(
                f"No node promotes into the graph's state fields "
                f"{unpromoted_field_names}, so they could never be set"
            )
        return self

    def _check_promotion_def_fields(
        self, node_schema: NodeSchema, promotion_def: PromotionDefinition
    ) -> None:
        update_schema = promotion_def.update_schema
        if self.state_schema is None:
            raise ValueError(
                f"{node_schema.promotion_label} builds {update_schema.__name__}, but "
                "the graph declares no state"
            )
        for name, field_type in update_schema.get_field_types().items():
            parent_field = self.state_schema.field_by_name.get(name)
            if parent_field is None:
                raise ValueError(
                    f"{node_schema.promotion_label} builds field {name!r} of "
                    f"{update_schema.__name__}, which the graph's state does not "
                    "declare"
                )
            if isinstance(parent_field, ComputedStateField):
                raise ValueError(  # noqa: TRY004
                    f"{node_schema.promotion_label} builds field {name!r} of "
                    f"{update_schema.__name__}, which the graph's state computes"
                )
            if not are_same_type(field_type, parent_field.type_annotation):
                raise ValueError(
                    f"{node_schema.promotion_label} builds field {name!r} of "
                    f"{update_schema.__name__} of type {field_type!r}, but the "
                    f"graph's field is of type {parent_field.type_annotation!r}; they "
                    "must be the same type (declare it once and use it in both, if "
                    "the two look alike)"
                )

    def _check_unrun_promotion_defs(self) -> None:
        """A deeper graph is checked by its holder's graph."""
        if self.is_root:
            for node_schema in self.end_node_schemas:
                if node_schema.promotion_def is not None:
                    raise ValueError(
                        f"{node_schema.promotion_label} never runs: the node is an end "
                        "node of the root graph, never left by an edge"
                    )
        for node_schema in self.end_node_schemas:
            if (
                not isinstance(node_schema.procedure, GraphSchema)
                or node_schema.promotion_def is not None
            ):
                continue
            for inner_node_schema in node_schema.procedure.end_node_schemas:
                if inner_node_schema.promotion_def is not None:
                    raise ValueError(
                        f"{inner_node_schema.promotion_label} never runs: the graph "
                        f"it ends is held by {node_schema.label}, which has no edges "
                        "and promotes nothing, so nothing reads that graph's state"
                    )

    def _check_promotion_def_args(self) -> None:
        """The function runs as its node transitions by an edge that closes no loop, so
        a state or tool-call arg is guaranteed set by what every such edge guarantees
        with the node's completion; an end node has only its completion. The root
        graph proves that a context arg taken bare is set. Run once the back edges are
        known."""
        for node_schema in self.node_schemas:
            if (promotion_def := node_schema.promotion_def) is None:
                continue
            forward_edge_schemas = [
                e
                for e in self.edge_schemas_by_source_id.get(node_schema.id, ())
                if e.id not in self.back_edge_ids
            ]
            procedure = node_schema.procedure
            guaranteed_var_refs = (
                reduce(
                    lambda a, b: a & b,
                    (
                        procedure.get_guaranteed_var_refs_at_transition(e.condition)
                        for e in forward_edge_schemas
                    ),
                )
                if forward_edge_schemas
                else procedure.get_guaranteed_var_refs_at_transition(None)
            )
            promotion_def.check_arg_claims(
                computation_label=node_schema.promotion_label,
                input_schema=node_schema.input_schema,
                guaranteed_var_refs=guaranteed_var_refs,
            )

    @model_validator(mode="after")
    def _check_structure(self) -> Self:
        if len(self.node_schema_by_id) != len(self.node_schemas):
            raise ValueError("Two nodes share an id")
        for edge_schema in self.edge_schemas:
            for node_schema in (edge_schema.source, edge_schema.target):
                if not self._has_node_schema(node_schema):
                    raise ValueError(
                        f"An edge from {edge_schema.source.label} names a node "
                        f"that is not in the graph: {node_schema.label}"
                    )
        for edge_schemas in self.edge_schemas_by_source_id.values():
            _check_outgoing_edge_schemas(edge_schemas)
        if not self.end_node_schemas:
            raise ValueError(
                "Expected at least one end node (a node without outgoing edges)"
            )
        reachable_node_schema_ids = self.digraph.get_reachable_ids(
            self.start_node_schema.id
        )
        if unreachable_node_schemas := self._get_node_schemas_outside(
            reachable_node_schema_ids
        ):
            raise ValueError(
                "Nodes unreachable from the start node: "
                f"{format_node_labels(unreachable_node_schemas)}"
            )
        reversed_digraph = self.digraph.reverse()
        end_reaching_node_schema_ids = frozenset[int]().union(
            *(reversed_digraph.get_reachable_ids(n.id) for n in self.end_node_schemas)
        )
        if stuck_node_schemas := self._get_node_schemas_outside(
            end_reaching_node_schema_ids
        ):
            raise ValueError(
                "Nodes that cannot reach an end node: "
                f"{format_node_labels(stuck_node_schemas)}"
            )
        self._check_loops()
        self._check_unrun_promotion_defs()
        self._check_promotion_def_args()
        self._external_context_var_reads = (
            self.context_analysis.resolve_context_var_reads()
        )
        self._check_tool_call_visibilities()
        return self

    def _check_tool_call_visibilities(self) -> None:
        """The root checks whether a source can be entered before its viewer, as that
        needs the whole tree (`RootGraphSchema._check_sources_precede_viewers`)."""
        seen_viewer_source_node_schema_id_pairs: set[tuple[int, int]] = set()
        for visibility in self.tool_call_visibilities:
            viewer = visibility.viewer
            for node_schema in (viewer, *visibility.sources):
                if not self._has_node_schema(node_schema):
                    raise ValueError(
                        f"A tool call visibility for {viewer.label} names a node "
                        f"that is not in the graph: {node_schema.label}"
                    )
            for source in visibility.sources:
                if (viewer.id, source.id) in seen_viewer_source_node_schema_id_pairs:
                    raise ValueError(
                        f"Node {viewer.label} sees the tool calls of {source.label} "
                        "more than once"
                    )
                seen_viewer_source_node_schema_id_pairs.add((viewer.id, source.id))
                if not any(
                    task_node_schema.procedure.tool_names
                    for task_node_schema in source.iter_task_node_schemas()
                ):
                    raise ValueError(
                        f"Node {viewer.label} sees the tool calls of {source.label}, "
                        "which offers no tools: its only calls are state updates, "
                        "and those are never shown"
                    )

    def _check_loops(self) -> None:
        """A cycle left once the back edges are removed is a loop that can be entered
        at more than one node, where no edge is the one that closes it."""
        for edge_schema in self.edge_schemas:
            if (
                edge_schema.id not in self.back_edge_ids
                and edge_schema.max_traversals is not None
            ):
                raise ValueError(
                    f"The {edge_schema.label} sets max_traversals but does not close "
                    "a loop"
                )
        if (cycle_node_schema_ids := self._forward_digraph.find_cycle()) is not None:
            raise ValueError(
                "A loop can be entered at more than one node: "
                f"{
                    format_node_labels(
                        self.node_schema_by_id[i] for i in cycle_node_schema_ids
                    )
                }"
            )
        self._check_loop_exits()

    def _check_loop_exits(self) -> None:
        # A dict, not a set, for a deterministic order of the errors.
        back_edge_source_by_node_schema_id = {
            edge_schema.source.id: edge_schema.source
            for edge_schema in self.back_edge_schemas
        }
        for edge_schema in self.edge_schemas:
            if not edge_schema.uses_max_traversals:
                continue
            if edge_schema.id in self.back_edge_ids:
                raise ValueError(
                    f"The edge from {edge_schema.source.label} back to "
                    f"{edge_schema.target.label} closes a loop, so its condition "
                    "cannot use MaxTraversalsCondition"
                )
            if edge_schema.source.id not in back_edge_source_by_node_schema_id:
                raise ValueError(
                    f"The {edge_schema.label} uses MaxTraversalsCondition, but "
                    f"{edge_schema.source.label} has no back edge, so it never holds"
                )
        for source_id, source in back_edge_source_by_node_schema_id.items():
            if not any(
                e.uses_max_traversals for e in self.edge_schemas_by_source_id[source_id]
            ):
                raise ValueError(
                    f"Node {source.label} has a back edge but no edge whose "
                    "condition uses MaxTraversalsCondition, to leave by once the loop "
                    "is spent"
                )

    @property
    @override
    def external_context_var_reads(self) -> tuple[ContextVarRead, ...]:
        """One read per field: the enclosing graph must promote it on every path to the
        graph's node, or on at least one forward path for a read that takes it unset,
        or require it from its own enclosing graph in turn."""
        return self._external_context_var_reads

    @override
    def _get_completion_guaranteed_var_refs(self) -> VarRefs:
        """The fields of the graph's state set whenever it is complete
        (`ContextAnalysis.completion_guaranteed_field_names`). What its end nodes'
        completions require of the fields its nodes promote is not followed."""
        if self.state_schema is None:
            return VarRefs()
        return VarRefs.of(
            VarSource.STATE,
            (
                name
                for name in self.state_schema.field_names
                if name in self.context_analysis.completion_guaranteed_field_names
            ),
        )

    @override
    def _get_input_schema(self) -> type[Input] | None:
        return self.input_schema

    @override
    def _check_tool_call_var_refs(
        self, tool_names: Sequence[str], *, subject_label: str
    ) -> None:
        if tool_names:
            raise ValueError(
                f"{subject_label} reads calls to tools {sorted(set(tool_names))}, "
                "but a node holding a graph makes no tool calls of its own to read"
            )

    @property
    def is_root(self) -> bool:
        return False

    def get_agent_text(self, text_name: AgentTextName) -> str | None:
        return {
            "agent_role_description": self.agent_role_description,
            "objective_description": self.objective_description,
            "background_description": self.background_description,
        }[text_name]

    @property
    @override
    def has_completion_condition(self) -> bool:
        return all(n.has_completion_condition for n in self.end_node_schemas)

    @property
    @override
    def entry_var_ref_input_field_names(self) -> frozenset[str]:
        """Includes the start node's, since the graph's input is the start node's."""
        return (
            self.start_node_schema.procedure.entry_var_ref_input_field_names
            | super().entry_var_ref_input_field_names
        )

    @cached_property
    def promoter_node_schemas_by_field_name(
        self,
    ) -> Mapping[str, tuple[NodeSchema, ...]]:
        return self._group_node_schemas_by_field_name(
            lambda node_schema: node_schema.promoted_field_names
        )

    @cached_property
    def guarantor_node_schemas_by_field_name(
        self,
    ) -> Mapping[str, tuple[NodeSchema, ...]]:
        return self._group_node_schemas_by_field_name(
            lambda node_schema: node_schema.guaranteed_field_names
        )

    def _group_node_schemas_by_field_name(
        self, get_field_names: Callable[[NodeSchema], Iterable[str]]
    ) -> Mapping[str, tuple[NodeSchema, ...]]:
        node_schemas_by_field_name: dict[str, list[NodeSchema]] = {}
        for node_schema in self.node_schemas:
            for name in get_field_names(node_schema):
                node_schemas_by_field_name.setdefault(name, []).append(node_schema)
        return {
            name: tuple(node_schemas)
            for name, node_schemas in node_schemas_by_field_name.items()
        }

    @cached_property
    def context_analysis(self) -> ContextAnalysis:
        return ContextAnalysis(self)

    @property
    def input_schema(self) -> type[Input] | None:
        return self.start_node_schema.input_schema

    @cached_property
    def tool_names(self) -> frozenset[str]:
        """The tools the tasks inside name, at any depth."""
        return frozenset[str]().union(
            *(n.procedure.tool_names for n in self.node_schemas)
        )

    @cached_property
    def node_schema_by_id(self) -> Mapping[int, NodeSchema]:
        return {node_schema.id: node_schema for node_schema in self.node_schemas}

    @property
    def start_node_schema(self) -> NodeSchema:
        return self.node_schemas[0]

    @cached_property
    def end_node_schemas(self) -> tuple[NodeSchema, ...]:
        return tuple(n for n in self.node_schemas if self.is_end_node(n))

    def is_end_node(self, node_schema: NodeSchema) -> bool:
        return node_schema.id not in self.edge_schemas_by_source_id

    @cached_property
    def digraph(self) -> Digraph:
        return Digraph(
            node_ids=tuple(self.node_schema_by_id),
            edges=tuple((e.source.id, e.target.id) for e in self.edge_schemas),
        )

    @cached_property
    def _forward_digraph(self) -> Digraph:
        return self.digraph.without_edges(self._back_edge_node_schema_id_pairs)

    @cached_property
    def edge_schemas_by_source_id(self) -> Mapping[int, tuple[EdgeSchema, ...]]:
        """In declaration order; end nodes have no outgoing edges and are absent."""
        return group_by(self.edge_schemas, lambda edge_schema: edge_schema.source.id)

    @cached_property
    def back_edge_schemas(self) -> tuple[EdgeSchema, ...]:
        """The edges that close a loop (`Digraph.find_back_edges`). Meaningful only
        once every node is known to be reachable."""
        return tuple(
            edge_schema
            for edge_schema in self.edge_schemas
            if (edge_schema.source.id, edge_schema.target.id)
            in self._back_edge_node_schema_id_pairs
        )

    @cached_property
    def _back_edge_node_schema_id_pairs(self) -> frozenset[tuple[int, int]]:
        return frozenset(self.digraph.find_back_edges(self.start_node_schema.id))

    @cached_property
    def back_edge_ids(self) -> frozenset[int]:
        return frozenset(edge_schema.id for edge_schema in self.back_edge_schemas)

    @cached_property
    def max_traversals_by_back_edge_id(self) -> Mapping[int, int]:
        return {
            edge_schema.id: DEFAULT_MAX_TRAVERSALS
            if edge_schema.max_traversals is None
            else edge_schema.max_traversals
            for edge_schema in self.back_edge_schemas
        }

    @cached_property
    def forward_ancestor_node_schema_ids_by_node_schema_id(
        self,
    ) -> Mapping[int, frozenset[int]]:
        """For each node, the nodes it can be reached from over the edges that do not
        close a loop: those a conversation may have left before entering it."""
        reversed_forward_digraph = self._forward_digraph.reverse()
        return {
            node_id: reversed_forward_digraph.get_reachable_ids(node_id) - {node_id}
            for node_id in self.node_schema_by_id
        }

    def _get_node_schemas_outside(
        self, kept_node_schema_ids: Container[int]
    ) -> list[NodeSchema]:
        return [n for n in self.node_schemas if n.id not in kept_node_schema_ids]

    def _has_node_schema(self, node_schema: NodeSchema) -> bool:
        """Whether `node_schema` is the very object in `node_schemas`; a copy shares
        the id but is not."""
        return self.node_schema_by_id.get(node_schema.id) is node_schema

    def iter_graph_schemas(self) -> Iterator[GraphSchema]:
        """This graph and every graph embedded in it, at any depth, depth first."""
        yield self
        for node_schema in self.node_schemas:
            if isinstance(node_schema.procedure, GraphSchema):
                yield from node_schema.procedure.iter_graph_schemas()

    def iter_node_schemas(self) -> Iterator[NodeSchema]:
        """Every node of this graph and of the graphs embedded in it, depth first."""
        for graph_schema in self.iter_graph_schemas():
            yield from graph_schema.node_schemas

    def iter_task_node_schemas(self) -> Iterator[NodeSchema]:
        """Every node holding a task, at any depth, depth first."""
        for node_schema in self.iter_node_schemas():
            if isinstance(node_schema.procedure, TaskSchema):
                yield node_schema

    def iter_task_schemas(self) -> Iterator[TaskSchema]:
        # Its own `isinstance`, which narrows the procedure for the type checker.
        for node_schema in self.iter_node_schemas():
            if isinstance(node_schema.procedure, TaskSchema):
                yield node_schema.procedure


def format_node_labels(node_schemas: Iterable[NodeSchema]) -> str:
    return f"[{', '.join(n.label for n in node_schemas)}]"


def _check_outgoing_edge_schemas(edge_schemas: Sequence[EdgeSchema]) -> None:
    """`edge_schemas`, one node's outgoing edges, must be non-empty."""
    node_schema = edge_schemas[0].source
    if isinstance(node_schema.procedure, GraphSchema) and not (
        node_schema.has_completion_condition
    ):
        raise ValueError(
            f"Node {node_schema.label} holds a graph and has edges, so every end "
            "node of the graph needs a completion condition: the node can leave only "
            "once its graph is complete"
        )
    if not node_schema.has_completion_condition:
        _check_completionless_edge_schemas(node_schema, edge_schemas)
    if len(edge_schemas) > 1 and any(e.condition is None for e in edge_schemas):
        raise ValueError(
            f"Node {node_schema.label} has an unconditional edge beside others; "
            "exactly one of its edges must hold"
        )
    edge_count_by_target_node_schema_id = Counter(e.target.id for e in edge_schemas)
    if repeated_target_label_by_node_schema_id := {
        e.target.id: e.target.label
        for e in edge_schemas
        if edge_count_by_target_node_schema_id[e.target.id] > 1
    }:
        raise ValueError(
            f"Node {node_schema.label} has more than one edge to "
            f"{', '.join(repeated_target_label_by_node_schema_id.values())}; "
            "combine their conditions with an OrCondition"
        )


def _check_completionless_edge_schemas(
    node_schema: NodeSchema, edge_schemas: Sequence[EdgeSchema]
) -> None:
    """An edge that could hold from entry (`could_hold_on_entry`) would transition
    after the node's first tool call, whatever that was. `MaxTraversalsCondition` counts
    as a read of the state: it holds only while a spent back edge's own condition
    does."""
    for edge_schema in edge_schemas:
        if edge_schema.condition is None:
            raise ValueError(
                f"Node {node_schema.label} has no completion condition, so every edge "
                f"from it needs a condition; the edge to {edge_schema.target.label} "
                "has none"
            )
        if edge_schema.condition.could_hold_on_entry():
            raise ValueError(
                f"Node {node_schema.label} has no completion condition, so no edge "
                "from it may have a way to hold that reads only its context and "
                f"input; the edge to {edge_schema.target.label} has one"
            )


# `NodeSchema.procedure`, and the edges and visibilities that hold nodes, name
# `GraphSchema` before it exists; resolved here, where it does.
NodeSchema.model_rebuild()
EdgeSchema.model_rebuild()
ToolCallVisibility.model_rebuild()
