# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, NamedTuple

from pyricles.orchestration.schemas.function_definition import (
    is_never_unset,
)
from pyricles.orchestration.schemas.task_schema import TaskSchema
from pyricles.orchestration.schemas.var_refs import (
    ContextVarRead,
    VarSource,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator, Mapping
    from collections.abc import Set as AbstractSet

    from pyricles.orchestration.schemas.function_definition import (
        FunctionDefinition,
        StrictArgsFunctionDefinition,
    )
    from pyricles.orchestration.schemas.graph_schema import GraphSchema
    from pyricles.orchestration.schemas.node_schema import NodeSchema
    from pyricles.orchestration.schemas.state_schema import (
        StateField,
        StateSchemaBase,
    )


class EmbeddedGraph(NamedTuple):
    """A graph embedded in another, with the node holding it, the fields that can be
    in the context it is entered with, and those proven set there."""

    graph_schema: GraphSchema
    holder_node_schema: NodeSchema
    entry_field_by_name: Mapping[str, StateField]
    entry_guaranteed_field_names: frozenset[str]


@dataclass(frozen=True, eq=False)
class ContextAnalysis:
    """What the nodes of `graph_schema` can count on in their context: which fields
    are promoted before each read of them, and which are proven set."""

    graph_schema: GraphSchema

    def _is_entered_before(
        self, node_schema: NodeSchema, candidate_node_schema_ids: Collection[int]
    ) -> bool:
        """Whether every path from the start node to `node_schema` enters one of
        `candidate_node_schema_ids`, so that what they promote is in its context."""
        return node_schema.id not in self.graph_schema.digraph.get_reachable_ids(
            self.graph_schema.start_node_schema.id, avoid_ids=candidate_node_schema_ids
        )

    def resolve_context_var_reads(self) -> tuple[ContextVarRead, ...]:
        """Return the context reads this graph must get from its enclosing graph.

        A node's read is met within the graph when another node promotes the field on
        every path to it, or, for a read that takes it unset, on at least one forward
        path, one that closes no loop (a back edge sets the state back to what it was
        as the loop was entered). Whether a promoting node assigned the field is not
        checked: if none on the path taken did, the read sees `UNDEFINED`. A read that
        neither this graph nor its enclosing graph can meet raises `ValueError`."""
        external_var_reads = [
            var_read
            for node_schema, var_read in self._iter_node_context_var_reads()
            if not self._is_met_within_graph(node_schema, var_read)
        ]
        # The graph's computed fields read the context the graph is entered with,
        # which no node of it promotes into.
        for var_read in self.graph_schema.get_own_context_var_reads():
            if self.graph_schema.is_root:
                raise ValueError(
                    f"{var_read.subject_label} reads context field "
                    f"{var_read.field_name!r} in a computed field, but it is entered "
                    "with no context"
                )
            external_var_reads.append(var_read)
        return tuple(external_var_reads)

    def _iter_node_context_var_reads(
        self,
    ) -> Iterator[tuple[NodeSchema, ContextVarRead]]:
        """Each context read, with the node in whose context it is made. An edge's
        reads are made in its source node's context."""
        for edge_schema in self.graph_schema.edge_schemas:
            for subject_label, computation in edge_schema.iter_computations():
                for var_read in computation.iter_context_var_reads(subject_label):
                    yield edge_schema.source, var_read
        for node_schema in self.graph_schema.node_schemas:
            for var_read in node_schema.procedure.external_context_var_reads:
                yield node_schema, var_read
            if node_schema.promotion_def is not None:
                for var_read in node_schema.promotion_def.iter_context_var_reads(
                    node_schema.promotion_label
                ):
                    yield node_schema, var_read
            for var_read in node_schema.iter_shown_context_var_reads():
                yield node_schema, var_read

    def _is_met_within_graph(
        self,
        var_reader_node_schema: NodeSchema,
        var_read: ContextVarRead,
    ) -> bool:
        """Whether the graph's own nodes supply the field `var_read` reads, made in
        `var_reader_node_schema`'s context; `False` if the enclosing graph must
        instead. Raises `ValueError` for a read neither can meet."""
        field_name = var_read.field_name
        subject_label = var_read.subject_label
        if (
            state_schema := self.graph_schema.state_schema
        ) is not None and field_name in state_schema.computation_by_computed_field_name:
            return self._is_computed_field_met_within_graph(
                state_schema, var_reader_node_schema, var_read
            )
        if (
            promoter_node_schemas
            := self.graph_schema.promoter_node_schemas_by_field_name.get(field_name)
        ):
            if self._is_promoted_before(
                var_reader_node_schema, field_name, is_required=var_read.is_required
            ):
                return True
            if any(n.id == var_reader_node_schema.id for n in promoter_node_schemas):
                # In an embedded graph, the read finds the enclosing graph's value.
                if self.graph_schema.is_root:
                    raise ValueError(
                        f"{subject_label} reads context field {field_name!r}, which "
                        "its own node promotes and so is never in its context"
                    )
            # A read that takes the field unset may still find it in the
            # enclosing graph's context, if that promotes it on a forward path.
            elif var_read.is_required or self.graph_schema.is_root:
                raise ValueError(
                    f"{subject_label} reads context field {field_name!r}, which "
                    f"{_describe_promotion_gap(var_read)} to it"
                )
        if self.graph_schema.is_root:
            raise ValueError(
                f"{subject_label} reads context field {field_name!r}, which no node "
                "promotes"
            )
        return False

    def _is_computed_field_met_within_graph(
        self,
        state_schema: StateSchemaBase,
        var_reader_node_schema: NodeSchema,
        var_read: ContextVarRead,
    ) -> bool:
        """`_is_met_within_graph` for a computed field of the graph's state, which is
        in a reader's context once every field it requires is. Failing that, a read
        that takes it unset is handed up to the enclosing graph, whose context may hold
        a field of that name."""
        if all(
            self._is_promoted_before(
                var_reader_node_schema, name, is_required=var_read.is_required
            )
            for name in state_schema.required_non_computed_names_by_computed_field_name[
                var_read.field_name
            ]
        ):
            return True
        if var_read.is_required or self.graph_schema.is_root:
            raise ValueError(
                f"{var_read.subject_label} reads context field "
                f"{var_read.field_name!r}, computed from fields of the graph's state "
                f"one of which {_describe_promotion_gap(var_read)} to it"
            )
        return False

    def _is_promoted_before(
        self,
        var_reader_node_schema: NodeSchema,
        field_name: str,
        *,
        is_required: bool,
    ) -> bool:
        """Whether `field_name`, as promoted by the nodes other than
        `var_reader_node_schema`, is in that node's context as the read needs it: on
        every path to it if `is_required`, else on at least one forward path."""
        promoter_node_schema_ids = {
            n.id
            for n in self.graph_schema.promoter_node_schemas_by_field_name[field_name]
            if n.id != var_reader_node_schema.id
        }
        if is_required:
            return self._is_entered_before(
                var_reader_node_schema, promoter_node_schema_ids
            )
        return not self.graph_schema.forward_ancestor_node_schema_ids_by_node_schema_id[
            var_reader_node_schema.id
        ].isdisjoint(promoter_node_schema_ids)

    @cached_property
    def completion_guaranteed_field_names(self) -> frozenset[str]:
        """The fields of the graph's state that are set whenever the graph is
        complete: each field that every end node either writes or finds proven set by
        the nodes entered before it, and each computed field that follows from those
        alone. A complete graph's end node promotes as if at a transition, so what it
        writes is set by the time the node holding the graph transitions."""
        non_computed_field_names = frozenset(
            name
            for name in self.graph_schema.guarantor_node_schemas_by_field_name
            if all(
                name in end_node_schema.guaranteed_field_names
                or self.is_guaranteed_at(end_node_schema, name, frozenset())
                for end_node_schema in self.graph_schema.end_node_schemas
            )
        )
        return non_computed_field_names | {
            name
            for name, requirement in (
                self._guarantee_requirement_by_computed_field_name.items()
            )
            if requirement <= non_computed_field_names
        }

    def is_guaranteed_at(
        self,
        node_schema: NodeSchema,
        field_name: str,
        entry_guaranteed_field_names: AbstractSet[str],
    ) -> bool:
        """Whether `field_name` is set in `node_schema`'s context whenever the node is
        entered: if it is in `entry_guaranteed_field_names` (the fields the graph's
        entry context is proven to hold), if a node of the graph that writes it is
        entered on every path to `node_schema`, or, for a computed field, if it is
        computed from such fields alone
        (`_guarantee_requirement_by_computed_field_name`). Loops do not break this: a
        set field is never unset, and a back edge restores the state the loop's
        target was entered with, which already had the field set.

        A computed field can never be proven set, whatever is promoted before it, if
        it takes an arg as `Undefinable[...]` (a failing computation is then skipped,
        not raised), reads a context field or an input field that admits
        `Undefined`, or reads a computed field that can never be proven set
        itself."""
        if field_name in entry_guaranteed_field_names:
            return True
        requirement = self._guarantee_requirement_by_computed_field_name.get(field_name)
        if requirement is not None:
            # A computed field follows from the graph's own fields, never from a
            # same-named field of the entry context.
            return all(
                self._is_guaranteed_before(node_schema, name) for name in requirement
            )
        return self._is_guaranteed_before(node_schema, field_name)

    def _is_guaranteed_before(self, node_schema: NodeSchema, field_name: str) -> bool:
        """Whether a node other than `node_schema` writing `field_name` whenever it
        promotes is entered on every path to it."""
        guarantor_node_schema_ids = {
            n.id
            for n in self.graph_schema.guarantor_node_schemas_by_field_name.get(
                field_name, ()
            )
            if n.id != node_schema.id
        }
        return bool(guarantor_node_schema_ids) and self._is_entered_before(
            node_schema, guarantor_node_schema_ids
        )

    @cached_property
    def _guarantee_requirement_by_computed_field_name(
        self,
    ) -> Mapping[str, frozenset[str]]:
        """For each computed field of the graph's state that can be proven set
        (`is_guaranteed_at`), the non-computed fields that, once proven set, prove it
        set too. A computed field missing here can never be proven set; one that
        reads no state field is set from the graph's entry."""
        state_schema = self.graph_schema.state_schema
        if state_schema is None:
            return {}
        requirement_by_computed_field_name: dict[str, frozenset[str]] = {}
        for name in state_schema.computed_field_names_in_dependency_order:
            if self._can_be_proven_set(
                state_schema.computation_by_computed_field_name[name],
                state_schema,
                requirement_by_computed_field_name,
            ):
                # With every arg required, what it requires is all it follows from.
                requirement_by_computed_field_name[name] = (
                    state_schema.required_non_computed_names_by_computed_field_name[
                        name
                    ]
                )
        return requirement_by_computed_field_name

    def _can_be_proven_set(
        self,
        computation: FunctionDefinition,
        state_schema: StateSchemaBase,
        requirement_by_computed_field_name: Mapping[str, frozenset[str]],
    ) -> bool:
        """Whether a field computed by `computation` can be proven set, given
        `_guarantee_requirement_by_computed_field_name`'s entries for the computed
        fields before it (the rules are `is_guaranteed_at`'s)."""
        return (
            computation.required_var_refs == computation.var_refs
            and not computation.var_refs.get_names(VarSource.CONTEXT)
            and all(
                is_never_unset(ref, self.graph_schema.input_schema)
                for ref in computation.args
                if ref.source is VarSource.INPUT
            )
            and all(
                name in requirement_by_computed_field_name
                for name in computation.var_refs.get_names(VarSource.STATE)
                if name in state_schema.computation_by_computed_field_name
            )
        )

    def check_context_claims(
        self, entry_guaranteed_field_names: AbstractSet[str]
    ) -> None:
        """Raise `ValueError` unless every context arg that a
        `StrictArgsFunctionDefinition` of the graph takes bare is proven set at the
        node it reads (`is_guaranteed_at`), and none it takes as `Expected[...]` is.
        `entry_guaranteed_field_names` are the context fields proven set when the
        graph is entered."""
        for (
            var_reader_node_schema,
            computation_label,
            definition,
        ) in self._iter_strict_args_definitions():
            for name in definition.bare_context_arg_names:
                if not self.is_guaranteed_at(
                    var_reader_node_schema, name, entry_guaranteed_field_names
                ):
                    raise ValueError(
                        self._describe_unproven_context_arg(
                            computation_label, var_reader_node_schema, name
                        )
                    )
            if guaranteed_names := [
                name
                for name in definition.expected_context_arg_names
                if self.is_guaranteed_at(
                    var_reader_node_schema, name, entry_guaranteed_field_names
                )
            ]:
                raise ValueError(
                    f"{computation_label} takes context fields {guaranteed_names} as "
                    "`Expected[...]`, but each is proven set there. Take it bare; "
                    "a function also used where it is not proven set takes it as "
                    "`Undefinable[...]`, or is split"
                )

    def _iter_strict_args_definitions(
        self,
    ) -> Iterator[tuple[NodeSchema, str, StrictArgsFunctionDefinition]]:
        """Each `StrictArgsFunctionDefinition` of the graph, with the node it reads and
        its label for error messages."""
        for edge_schema in self.graph_schema.edge_schemas:
            if edge_schema.input_computation_def is not None:
                yield (
                    edge_schema.source,
                    edge_schema.input_computation_label,
                    edge_schema.input_computation_def,
                )
        for node_schema in self.graph_schema.node_schemas:
            if node_schema.promotion_def is not None:
                yield (
                    node_schema,
                    node_schema.promotion_label,
                    node_schema.promotion_def,
                )
            if node_schema.shown_context_fields_def is not None:
                yield (
                    node_schema,
                    node_schema.shown_context_fields_label,
                    node_schema.shown_context_fields_def,
                )
            procedure = node_schema.procedure
            if (
                isinstance(procedure, TaskSchema)
                and procedure.shown_input_fields_def is not None
            ):
                yield (
                    node_schema,
                    procedure.shown_input_fields_label,
                    procedure.shown_input_fields_def,
                )

    def _can_be_set_before(
        self, state_schema: StateSchemaBase, node_schema: NodeSchema, field_name: str
    ) -> bool:
        """Whether `field_name`, a field of the graph's state `state_schema`, can be
        set in `node_schema`'s context: whether another node that promotes it is
        entered on at least one forward path to it, or, for a computed field, whether
        that is true of every field its computation requires."""
        required_names = (
            state_schema.required_non_computed_names_by_computed_field_name.get(
                field_name, frozenset({field_name})
            )
        )
        return all(
            self._is_promoted_before(node_schema, name, is_required=False)
            for name in required_names
        )

    def check_shown_context_fields(
        self, entry_field_by_name: Mapping[str, StateField]
    ) -> None:
        """Raise `ValueError` if a node's shown-context-fields function names a field
        the model is never shown: a hidden one of the graph's own state, or of
        `entry_field_by_name`, the fields that can be in the context the graph is
        entered with. `RootGraphSchema` ensures a name means the same field in both.
        """
        state_schema = self.graph_schema.state_schema
        hidden_field_names = frozenset(
            name for name, field in entry_field_by_name.items() if field.is_hidden
        )
        if state_schema is not None:
            hidden_field_names |= state_schema.hidden_field_names
        for node_schema in self.graph_schema.node_schemas:
            definition = node_schema.shown_context_fields_def
            if definition is not None and (
                shown_hidden_field_names := (
                    definition.showable_field_names & hidden_field_names
                )
            ):
                raise ValueError(
                    f"{node_schema.shown_context_fields_label} names hidden context "
                    f"fields {sorted(shown_hidden_field_names)}, which the model is "
                    "never shown"
                )

    def _describe_unproven_context_arg(
        self, computation_label: str, var_reader_node_schema: NodeSchema, name: str
    ) -> str:
        subject = f"{computation_label} requires context field {name!r}, which"
        claim_or_take_unset = (
            "take it as `Expected[...]`, to claim it is set, or as "
            "`Undefinable[...]`, to take it unset"
        )
        state_schema = self.graph_schema.state_schema
        requirement = self._guarantee_requirement_by_computed_field_name.get(name)
        if requirement is not None:
            unproven_requirement = sorted(
                n
                for n in requirement
                if not self._is_guaranteed_before(var_reader_node_schema, n)
            )
            return (
                f"{subject} is computed from fields of the graph's state "
                f"{unproven_requirement} not proven set there: declare them without "
                "`Undefinable` in the promotion of a node on every path to "
                f"{var_reader_node_schema.label}, or {claim_or_take_unset}"
            )
        if (
            state_schema is not None
            and name in state_schema.computation_by_computed_field_name
        ):
            return (
                f"{subject} is a computed field of the graph's state that can never be "
                "proven set (see `ContextAnalysis.is_guaranteed_at`): "
                f"{claim_or_take_unset}"
            )
        if state_schema is not None and name in state_schema.field_by_name:
            return (
                f"{subject} is not proven set there: declare it without `Undefinable` "
                "in the promotion of a node on every path to "
                f"{var_reader_node_schema.label}, or {claim_or_take_unset}"
            )
        return (
            f"{subject} the graph's state does not declare and the context the graph "
            "is entered with is not proven to hold: have an enclosing graph prove it "
            "set at the node holding this one "
            "(`GraphSchema.context_analysis.is_guaranteed_at`), or "
            f"{claim_or_take_unset}"
        )

    def iter_embedded_graphs(
        self,
        outer_field_by_name: Mapping[str, StateField] = {},
        outer_guaranteed_field_names: frozenset[str] = frozenset(),
    ) -> Iterator[EmbeddedGraph]:
        """Every graph embedded in this one, at any depth, depth first.
        `outer_field_by_name` and `outer_guaranteed_field_names` are the fields that
        can be in the context this graph is entered with, and those proven set
        there."""
        state_schema = self.graph_schema.state_schema
        for node_schema in self.graph_schema.node_schemas:
            if isinstance(node_schema.procedure, TaskSchema):
                continue
            entry_field_by_name = dict(outer_field_by_name)
            if state_schema is not None:
                entry_field_by_name |= {
                    f.name: f
                    for f in state_schema.fields
                    if self._can_be_set_before(state_schema, node_schema, f.name)
                }
            entry_guaranteed_field_names = outer_guaranteed_field_names | {
                name
                for name in (
                    *self.graph_schema.guarantor_node_schemas_by_field_name,
                    *self._guarantee_requirement_by_computed_field_name,
                )
                if self.is_guaranteed_at(node_schema, name, frozenset())
            }
            yield EmbeddedGraph(
                graph_schema=node_schema.procedure,
                holder_node_schema=node_schema,
                entry_field_by_name=entry_field_by_name,
                entry_guaranteed_field_names=entry_guaranteed_field_names,
            )
            yield from node_schema.procedure.context_analysis.iter_embedded_graphs(
                entry_field_by_name, entry_guaranteed_field_names
            )


def _describe_promotion_gap(var_read: ContextVarRead) -> str:
    return (
        "is not set on every path"
        if var_read.is_required
        else "is set on no forward path"
    )
