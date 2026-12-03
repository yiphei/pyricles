# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""The root graph. A root is never a node's procedure (`NodeSchema` refuses one); every
graph inside it is a plain `GraphSchema`."""

from collections import Counter
from functools import cached_property
from typing import TYPE_CHECKING, Self, override

from pydantic import model_validator

from pyricles.orchestration.schemas.condition import ToolCallCondition
from pyricles.orchestration.schemas.graph_schema import (
    GraphSchema,
    format_node_labels,
)
from pyricles.orchestration.schemas.procedure_schema import (
    ProcedureDescriptionMaxChars,
)
from pyricles.orchestration.schemas.state_schema import ComputedStateField
from pyricles.orchestration.schemas.state_tool_names import (
    is_state_tool_name,
)
from pyricles.orchestration.schemas.task_schema import TaskSchema
from pyricles.orchestration.schemas.tool_call_visibility import (
    VisibleToolCalls,
)
from pyricles.orchestration.schemas.tool_schema import ToolSchema
from pyricles.util.long_text import LimitedString
from pyricles.util.signature import check_takes_any_kwargs
from pyricles.util.type_equality import are_same_type

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from pyricles.orchestration.schemas.function_definition import (
        FunctionDefinition,
    )
    from pyricles.orchestration.schemas.state_schema import StateField


def _get_field_differences(field: StateField, entry_field: StateField) -> list[str]:
    """How two state fields of the same name differ, worded for an error message."""
    return [
        difference
        for difference, differs in (
            (
                "type",
                not are_same_type(field.type_annotation, entry_field.type_annotation),
            ),
            ("description", field.description != entry_field.description),
            ("visibility", field.is_hidden != entry_field.is_hidden),
            (
                "computation",
                _get_computation_def(field) != _get_computation_def(entry_field),
            ),
        )
        if differs
    ]


def _get_computation_def(field: StateField) -> FunctionDefinition[object] | None:
    """What computes the field; `None` for one a promotion sets."""
    return field.computation_def if isinstance(field, ComputedStateField) else None


class RootGraphSchema(GraphSchema):
    """The graph a conversation runs: the agent texts set, the tools defined, and the
    whole tree checked."""

    # Names a graph where it is embedded; a root never is.
    description: LimitedString[ProcedureDescriptionMaxChars] = ""
    # Each tool defined once. The model sees a task's tools in this order.
    tool_schemas: tuple[ToolSchema, ...] = ()

    @model_validator(mode="after")
    def _check_agent_texts(self) -> Self:
        if unset_text_names := [
            name
            for name in (
                "agent_role_description",
                "objective_description",
                "background_description",
            )
            if self.get_agent_text(name) is None
        ]:
            raise ValueError(f"The root graph must set {unset_text_names}")
        return self

    @property
    @override
    def is_root(self) -> bool:
        return True

    @property
    @override
    def owner_label(self) -> str:
        # Not by its description, which is empty.
        return "The root graph"

    @model_validator(mode="after")
    def _check_tree(self) -> Self:
        node_schema_by_id = {n.id: n for n in self.iter_node_schemas()}
        node_schema_id_counts = Counter(n.id for n in self.iter_node_schemas())
        if repeated_node_schemas := [
            n for i, n in node_schema_by_id.items() if node_schema_id_counts[i] > 1
        ]:
            raise ValueError(
                "Nodes held more than once in the tree, so a subgraph used at two "
                "sites must be built once per site: "
                f"{format_node_labels(repeated_node_schemas)}"
            )
        # A field an embedded graph declares under a name its entry context holds
        # replaces that value for its nodes once set, so the two must be the same
        # field.
        for embedded in self.context_analysis.iter_embedded_graphs():
            if (state_schema := embedded.graph_schema.state_schema) is None:
                continue
            for field in state_schema.fields:
                if (
                    entry_field := embedded.entry_field_by_name.get(field.name)
                ) is None:
                    continue
                if differences := _get_field_differences(field, entry_field):
                    raise ValueError(
                        f"The graph held by {embedded.holder_node_schema.label} "
                        f"declares state field {field.name!r}, which is also in the "
                        "context it is entered with, but with a different "
                        f"{' and '.join(differences)}. The two must be the same "
                        "field, differing only in value: declare the field once "
                        "and use it in both graphs, or rename this one"
                    )
        return self

    @model_validator(mode="after")
    def _check_context_claims(self) -> Self:
        """A whole-tree check (`ContextAnalysis.check_context_claims`): what an
        embedded graph's entry context is proven to hold depends on the graphs around
        it."""
        self.context_analysis.check_context_claims(frozenset())
        for embedded in self.context_analysis.iter_embedded_graphs():
            embedded.graph_schema.context_analysis.check_context_claims(
                embedded.entry_guaranteed_field_names
            )
        return self

    @model_validator(mode="after")
    def _check_shown_context_fields(self) -> Self:
        """A whole-tree check (`ContextAnalysis.check_shown_context_fields`): a field
        in an embedded graph's context may be one a graph around it declares."""
        self.context_analysis.check_shown_context_fields({})
        for embedded in self.context_analysis.iter_embedded_graphs():
            embedded.graph_schema.context_analysis.check_shown_context_fields(
                embedded.entry_field_by_name
            )
        return self

    @model_validator(mode="after")
    def _check_tools(self) -> Self:
        # Executors are keyed by tool name, so a name means one tool across the tree.
        name_counts = Counter(tool_schema.name for tool_schema in self.tool_schemas)
        if duplicate_tool_names := [
            name for name, count in name_counts.items() if count > 1
        ]:
            raise ValueError(
                f"Tools defined more than once: {sorted(duplicate_tool_names)}"
            )
        if clashing_tool_names := {
            name for name in self.tool_schema_by_name if is_state_tool_name(name)
        }:
            raise ValueError(
                f"Tool names clash with state tools: {sorted(clashing_tool_names)}"
            )
        defined_tool_names = frozenset(self.tool_schema_by_name)
        for task_schema in self.iter_task_schemas():
            if undefined_tool_names := task_schema.tool_names - defined_tool_names:
                raise ValueError(
                    f"Node {task_schema.label} names undefined tools: "
                    f"{sorted(undefined_tool_names)}"
                )
        if unused_tool_names := defined_tool_names - self.tool_names:
            raise ValueError(f"Tools no node names: {sorted(unused_tool_names)}")
        self._check_tool_call_conditions()
        return self

    def _check_tool_call_conditions(self) -> None:
        """Every `call_args_check` can take any arguments the model may send the tool:
        whatever keys, and only the required ones. Each parameter it names is one of
        the tool's arguments, so none silently keeps its default. Run once the tool
        names are known to be the tasks' own and defined."""
        leaf_conditions = [
            *(
                leaf
                for task_schema in self.iter_task_schemas()
                for condition in task_schema.iter_conditions()
                for leaf in condition.get_leaf_conditions()
            ),
            *(
                leaf
                for graph_schema in self.iter_graph_schemas()
                for edge_schema in graph_schema.edge_schemas
                for leaf in edge_schema.get_leaf_conditions()
            ),
        ]
        for condition in leaf_conditions:
            if (
                not isinstance(condition, ToolCallCondition)
                or condition.call_args_check is None
            ):
                continue
            tool_schema = self.tool_schema_by_name[condition.tool_name]
            check_takes_any_kwargs(
                condition.call_args_check,
                tool_schema.declared_argument_names,
                tool_schema.required_argument_names,
                name_kind=f"argument of {condition.tool_name!r}",
            )

    @model_validator(mode="after")
    def _check_sources_precede_viewers(self) -> Self:
        """A source can be entered before its viewer on some path: the viewer is
        reachable from it over the declaring graph's edges, back edges included, as
        the history keeps every visit. An embedded graph that an enclosing loop
        re-enters holds every earlier visit of all its nodes, so every declaration
        inside it is live."""
        for graph_schema, re_enterable in self._iter_graph_schemas_with_re_entry():
            if re_enterable:
                continue
            for visibility in graph_schema.tool_call_visibilities:
                for source in visibility.sources:
                    if (
                        visibility.viewer.id
                        not in graph_schema.digraph.get_reachable_ids(source.id)
                    ):
                        raise ValueError(
                            f"Node {visibility.viewer.label} sees the tool calls of "
                            f"{source.label}, which is never entered before it"
                        )
        return self

    def _iter_graph_schemas_with_re_entry(
        self,
    ) -> Iterator[tuple[GraphSchema, bool]]:
        """Every graph of the tree, depth first, with whether a conversation can
        enter it again: an embedded graph can when its holder lies on a loop of its
        graph, or its graph can be entered again."""

        def walk(
            graph_schema: GraphSchema, *, re_enterable: bool
        ) -> Iterator[tuple[GraphSchema, bool]]:
            yield graph_schema, re_enterable
            for node_schema in graph_schema.node_schemas:
                if isinstance(node_schema.procedure, GraphSchema):
                    yield from walk(
                        node_schema.procedure,
                        re_enterable=re_enterable
                        or graph_schema.digraph.is_on_cycle(node_schema.id),
                    )

        return walk(self, re_enterable=False)

    @cached_property
    def tool_schema_by_name(self) -> Mapping[str, ToolSchema]:
        return {tool_schema.name: tool_schema for tool_schema in self.tool_schemas}

    @cached_property
    def visible_tool_calls_by_task_node_schema_id(
        self,
    ) -> Mapping[int, VisibleToolCalls]:
        """What each task node of the tree sees of the tool calls made outside its
        current visit, by its id: its task's flags for its own earlier visits, and
        every graph's declarations, their viewers and sources expanded to the tasks
        they stand for. The source tool definitions are in the root's order, as the
        model sees a task's own tools."""
        task_schema_by_node_schema_id = {
            n.id: n.procedure
            for n in self.iter_node_schemas()
            if isinstance(n.procedure, TaskSchema)
        }
        tool_names_by_source_node_schema_id_by_viewer_node_schema_id: dict[
            int, dict[int, frozenset[str]]
        ] = {viewer_id: {} for viewer_id in task_schema_by_node_schema_id}
        for graph_schema in self.iter_graph_schemas():
            for visibility in graph_schema.tool_call_visibilities:
                tool_names_by_source_node_schema_id = {
                    task_node_schema.id: task_node_schema.procedure.tool_names
                    for source in visibility.sources
                    for task_node_schema in source.iter_task_node_schemas()
                }
                for (
                    viewer_task_node_schema
                ) in visibility.viewer.iter_task_node_schemas():
                    tool_names_by_source_node_schema_id_by_viewer_node_schema_id[
                        viewer_task_node_schema.id
                    ].update(tool_names_by_source_node_schema_id)
        visible_tool_calls_by_node_schema_id: dict[int, VisibleToolCalls] = {}
        for (
            viewer_id,
            tool_names_by_source_node_schema_id,
        ) in tool_names_by_source_node_schema_id_by_viewer_node_schema_id.items():
            task_schema = task_schema_by_node_schema_id[viewer_id]
            shown_tool_names = (
                frozenset[str]().union(*tool_names_by_source_node_schema_id.values())
                - task_schema.tool_names
            )
            visible_tool_calls_by_node_schema_id[viewer_id] = VisibleToolCalls(
                viewer_node_schema_id=viewer_id,
                show_same_node_tool_calls=task_schema.show_same_node_tool_calls,
                show_same_node_state_updates=(task_schema.show_same_node_state_updates),
                tool_names_by_source_node_schema_id=tool_names_by_source_node_schema_id,
                source_tool_schemas=tuple(
                    tool_schema
                    for tool_schema in self.tool_schemas
                    if tool_schema.name in shown_tool_names
                ),
            )
        return visible_tool_calls_by_node_schema_id
