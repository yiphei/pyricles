# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""How a node transitions to the next: edges.

When a node transitions, exactly one of its outgoing edges must hold, whatever their
order. Conditions are functions the schema cannot see into, so that is checked at
transition (`Graph.advance`). The schema refuses only what is sure to break it:

- an unconditional edge beside others;
- a second edge between the same two nodes, whose condition belongs in an
  `OrCondition` with the first;
- from a node without a completion condition, an edge without a condition, or one
  that can hold on the context and the input alone, and so could hold from entry.

Every edge's checks run at transition, so a check must take any value of its fields
without raising. A check whose parameter admits `Undefined` should return `False` on
`UNDEFINED`: an unset field should leave no edge holding, which is an error (or, from a
node without a completion condition, a wait), instead of taking a negated edge. A state
field an edge branches on, or a tool its `ToolCallCondition` names, must be required
by every way the source's completion condition can hold, not by one `OrCondition`
branch only, or the edges may be evaluated before it is set.

A node without a completion condition is done once one of its edges holds: they are
tried each time the node is settled (as it is entered, at the start of a turn, after
its tool calls), and while none holds the node stays. There, an edge that holds on part
of the state, or on `UNDEFINED` it admits, transitions at once and without an error, so
each edge should require every field the node must set before it leaves.

An edge into a node with an input schema builds that node's input with its
`input_computation_def` (`InputComputationDefinition`). A source that holds a graph has
no tool calls of its own to read; its state is the graph's, the fields its nodes
promoted. Such a field is guaranteed set when the edge's condition requires it
(directly, or as an arg of a computed field it requires) or when the graph sets it
whenever it is complete (`ContextAnalysis.completion_guaranteed_field_names`).
"""

from typing import TYPE_CHECKING, Self

from pydantic import Field, model_validator

from pyricles.orchestration.schemas.condition import (
    EdgeCondition,
    LeafCondition,
    MaxTraversalsCondition,
)
from pyricles.orchestration.schemas.ids import IdMixin
from pyricles.orchestration.schemas.input_schema import (
    InputComputationDefinition,
)
from pyricles.orchestration.schemas.node_schema import NodeSchema
from pyricles.util.pydantic import DefaultBaseModel

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pyricles.orchestration.schemas.var_refs import Computation


class EdgeSchema(IdMixin, DefaultBaseModel):
    source: NodeSchema
    target: NodeSchema
    # `None`: always holds, so the edge must be its source's only one.
    condition: EdgeCondition | None = None
    # How many times this edge may be taken in one pass of the graph that holds it; a
    # graph that an outer loop re-enters starts counting again. Only a back edge may
    # set it, and a back edge that leaves it unset gets `DEFAULT_MAX_TRAVERSALS`.
    max_traversals: int | None = Field(default=None, ge=1)
    # Builds the target's input from the source; set exactly when the target has an
    # input schema.
    input_computation_def: InputComputationDefinition | None = None

    @model_validator(mode="after")
    def _check_not_a_self_loop(self) -> Self:
        if self.source.id == self.target.id:
            raise ValueError(f"Node {self.source.label} has an edge to itself")
        return self

    @model_validator(mode="after")
    def _check_input_computation(self) -> Self:
        if self.input_computation_def is None:
            if self.target.input_schema is not None:
                raise ValueError(
                    f"The {self.label} needs an input computation: its target has an "
                    "input schema"
                )
            return self
        if self.target.input_schema is None:
            raise ValueError(
                f"{self.input_computation_label} builds an input its target does not "
                "take"
            )
        return self

    @model_validator(mode="after")
    def _check_var_reads(self) -> Self:
        for subject_label, computation in self.iter_computations():
            self.source.procedure.check_var_refs(
                computation, subject_label=subject_label
            )
        return self

    @model_validator(mode="after")
    def _check_input_computation_args(self) -> Self:
        if self.input_computation_def is not None:
            self.input_computation_def.check_arg_claims(
                computation_label=self.input_computation_label,
                input_schema=self.source.input_schema,
                guaranteed_var_refs=self.source.procedure.get_guaranteed_var_refs_at_transition(
                    self.condition
                ),
            )
        return self

    def iter_computations(self) -> Iterator[tuple[str, Computation]]:
        """Each computation of the edge, which reads its source, with the subject of the
        error messages about its reads."""
        if self.input_computation_def is not None:
            yield self.input_computation_label, self.input_computation_def
        if self.condition is not None:
            yield f"An edge from {self.source.label}", self.condition

    @property
    def label(self) -> str:
        """How error messages name the edge, after "the"."""
        return f"edge from {self.source.label} to {self.target.label}"

    @property
    def input_computation_label(self) -> str:
        return f"The input computation of the {self.label}"

    @property
    def uses_max_traversals(self) -> bool:
        return any(
            isinstance(leaf, MaxTraversalsCondition)
            for leaf in self.get_leaf_conditions()
        )

    def get_leaf_conditions(self) -> tuple[LeafCondition, ...]:
        if self.condition is None:
            return ()
        return self.condition.get_leaf_conditions()
