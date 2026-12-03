# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""A node the conversation is in: one visit to a `NodeSchema`, holding the procedure
that runs there (`Task` or `Graph`).

The node holds what belongs to the visit rather than to the procedure. Whatever its
outgoing edges, input computations and automations read comes from the procedure.
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Self, override

from pydantic import ConfigDict, PrivateAttr, SkipValidation

from pyricles.orchestration.procedure import AnyProcedure
from pyricles.orchestration.schemas.condition import (
    MaxTraversalsCondition,
    evaluate_condition,
)
from pyricles.orchestration.schemas.node_schema import NodeSchema
from pyricles.util.pydantic import DefaultBaseModel

if TYPE_CHECKING:
    from pyricles.orchestration.schemas.edge_schema import EdgeSchema
    from pyricles.orchestration.schemas.state_update import (
        PromotionDefinition,
    )


class PromotionError(Exception):
    """A node's promotion function failed as the node transitioned; see
    `PromotionDefinition`. The graph is left as it was."""


class Node[ProcedureT: AnyProcedure](DefaultBaseModel):
    # Keeps the original error of a failed setup as the ValidationError's cause.
    model_config = ConfigDict(validation_error_cause=True)

    schema: NodeSchema  # pyright: ignore[reportIncompatibleMethodOverride]
    # Not validated: validation would copy a procedure given to an explicitly
    # parametrized node, with fresh state, and the node must hold the caller's.
    procedure: SkipValidation[ProcedureT]
    # The assigned fields of this graph's state when the node was entered, by name. A
    # back edge to the node restores the graph's state to these. The procedure's
    # context is no substitute: it also holds the enclosing graphs' fields, so a name
    # in it may carry an enclosing graph's value rather than this graph's.
    graph_state_values_on_entry: Mapping[str, object] = {}
    # The last earlier node of this schema, at any depth of the conversation; `None`
    # on the schema's first visit. Kept as given: validation may copy a node of
    # another parametrization.
    previous_same_node: SkipValidation[Self | None] = None
    _shown_context_field_names: frozenset[str] | None = PrivateAttr()

    @override
    def model_post_init(self, validation_context: object, /) -> None:
        super().model_post_init(validation_context)
        if self.procedure.schema is not self.schema.procedure:
            raise ValueError(
                f"Node {self.schema.label} was given a procedure of another schema"
            )
        definition = self.schema.shown_context_fields_def
        self._shown_context_field_names = (
            None
            if definition is None
            else self.procedure.run_shown_fields_def(
                definition, computation_label=self.schema.shown_context_fields_label
            )
        )

    @property
    def shown_context_field_names(self) -> frozenset[str] | None:
        """The fields of the context shown for this visit, settled when the node was
        entered. `None` when the schema has no shown-context-fields function, in which
        case every field that is not hidden is shown. A name the context does not hold
        shows nothing."""
        return self._shown_context_field_names

    def edge_holds(
        self, edge_schema: EdgeSchema, *, max_traversals_reached: bool
    ) -> bool:
        """Whether `edge_schema` holds out of the node; its `MaxTraversalsCondition`s
        hold as `max_traversals_reached` says."""
        return edge_schema.condition is None or evaluate_condition(
            edge_schema.condition,
            lambda leaf: (
                max_traversals_reached
                if isinstance(leaf, MaxTraversalsCondition)
                else self.procedure.leaf_holds(leaf)
            ),
        )

    def get_promoted_values(
        self, *, is_transitioning: bool = True
    ) -> dict[str, object]:
        """What the node promotes, keyed by the graph field each value goes into.

        If an arg the promotion function requires is unset, raises `PromotionError`
        when `is_transitioning` and otherwise promotes nothing yet (the case of an end
        node, which no edge leaves, read while its graph is incomplete)."""
        definition = self.schema.promotion_def
        if definition is None:
            return {}
        kwargs = self.procedure.get_computation_kwargs(definition)
        if unset_arg_names := definition.get_unset_required_var_ref_names(kwargs):
            if not is_transitioning:
                return {}
            raise PromotionError(
                f"{self.schema.promotion_label} could not run: the args "
                f"{unset_arg_names} it requires are unset"
            )
        return self._run_promotion_def(definition, kwargs)

    def _run_promotion_def(
        self, definition: PromotionDefinition, kwargs: Mapping[str, object]
    ) -> dict[str, object]:
        try:
            update = definition.func(**kwargs)
            # Its class exactly: a subclass could set fields the graph never checked.
            if type(update) is not definition.update_schema:
                raise TypeError(  # noqa: TRY301
                    f"expected an instance of {definition.update_schema.__name__}, "
                    f"got {type(update).__name__}"
                )
        except Exception as e:
            raise PromotionError(
                f"{self.schema.promotion_label} failed: {type(e).__name__}: {e}"
            ) from e
        return update.get_assigned_values()
