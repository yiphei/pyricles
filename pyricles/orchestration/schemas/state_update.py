# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

from typing import Generic, Self, TypeVar, cast, get_type_hints

from pydantic import PrivateAttr, model_validator

from pyricles.orchestration.schemas.function_definition import (
    TransitionDefinition,
)
from pyricles.util.pydantic import DefaultBaseModel
from pyricles.util.signature import get_return_annotation
from pyricles.util.undefined import (
    drop_undefined,
    is_defined,
    is_defined_type,
)


class StateUpdate(DefaultBaseModel):
    """What a node writes into its graph's state through its promotion function. A
    node declares a subclass whose fields each name a field of the graph's state and
    have that field's type. A field typed `Undefinable[T] = UNDEFINED` may be left
    unset, which keeps the graph's value: a promotion never clears a field. A field
    declared without `Undefined` is written whenever its node promotes, so the graph
    proves it set for the nodes entered after it
    (`ContextAnalysis.is_guaranteed_at`)."""

    @classmethod
    def get_field_types(cls) -> dict[str, object]:
        """Each field's type, as declared but without `Undefined`. An `Annotated` type
        is kept whole, where pydantic's own field info takes its extras off:
        `are_same_type` compares them."""
        # Inherited fields included, which a class's own annotations leave out.
        hints: dict[str, object] = get_type_hints(cls, include_extras=True)
        return {
            name: drop_undefined(field_type)
            for name, field_type in hints.items()
            if name in cls.model_fields
        }

    @classmethod
    def get_guaranteed_field_names(cls) -> frozenset[str]:
        """The fields every instance sets: those whose declared type does not admit
        `Undefined`."""
        hints: dict[str, object] = get_type_hints(cls, include_extras=True)
        return frozenset(
            name for name in cls.model_fields if is_defined_type(hints[name])
        )

    def get_assigned_values(self) -> dict[str, object]:
        values = {
            name: cast("object", getattr(self, name))
            for name in type(self).model_fields
        }
        return {name: value for name, value in values.items() if is_defined(value)}


UpdateT_co = TypeVar(
    "UpdateT_co", bound=StateUpdate, covariant=True, default=StateUpdate
)


class PromotionDefinition(TransitionDefinition[UpdateT_co], Generic[UpdateT_co]):  # noqa: UP046, RUF100
    """A node's promotion: `func` builds what the node promotes into its graph's
    state, an instance of the `StateUpdate` subclass its return is annotated with,
    which must be imported at runtime.

    It runs as the node transitions by an edge that closes no loop, before the graph
    changes; a back edge sets the graph's state back instead. The end node of a graph
    held by a node is never left by an edge; its promotion runs instead each time the
    enclosing graph reads the held graph's state, so it must be a pure function of its
    args. Until that graph is complete, it promotes nothing while an arg it requires
    is unset.

    A required arg unset at transition, a raise, or a return that is not an instance of
    exactly its class fails the transition with `PromotionError`, the graph untouched: a
    bug in the schema, which the model is never told of.
    """

    _update_schema: type[StateUpdate] = PrivateAttr()

    @model_validator(mode="after")
    def _read_update_schema(self) -> Self:
        update_schema = get_return_annotation(self.func)
        if not (
            isinstance(update_schema, type) and issubclass(update_schema, StateUpdate)
        ):
            raise ValueError(  # noqa: TRY004
                "A promotion function's return must be annotated with its StateUpdate "
                f"class, imported at runtime; got {update_schema!r}"
            )
        if not update_schema.model_fields:
            raise ValueError(
                f"{update_schema.__name__} has no fields, so the promotion promotes "
                "nothing"
            )
        self._update_schema = update_schema
        return self

    @property
    def update_schema(self) -> type[StateUpdate]:
        return self._update_schema
