# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""What a node reads of the graph's state: the fields earlier nodes promoted, on top of
the context the graph itself was entered with.

A node keeps its context unchanged for the whole visit: its own promotions never reach
it.
"""

from typing import TYPE_CHECKING, cast, override

from pyricles.orchestration.schemas.field import build_required_model
from pyricles.orchestration.schemas.prompt_fields import PromptFields
from pyricles.util.undefined import UNDEFINED

if TYPE_CHECKING:
    from pyricles.orchestration.state import GraphStateManager


class Context(PromptFields):
    """The assigned fields of a graph's state at one moment; the bare `Context()` is
    the empty context."""

    @classmethod
    def from_state_manager(
        cls, state_manager: GraphStateManager, *, base: Context | None = None
    ) -> Context:
        """The state's assigned fields, in schema order, on top of `base`'s; `base`
        itself if nothing is assigned.

        A field named like one of `base`'s replaces only its value; `base`'s
        declaration of the field is kept. `GraphSchema` refuses a field named like an
        attribute of the model, which it would shadow.
        """
        if base is None:
            base = cls()
        fields = state_manager.assigned_fields
        if not fields:
            return base
        model = type(base)
        if new_fields := [f for f in fields if f.name not in model.model_fields]:
            model = build_required_model(
                "ContextState",
                new_fields,
                base=model,
                hidden_names={f.name for f in new_fields if f.is_hidden},
            )
        return model.model_validate(
            base.get_values()
            | {f.name: state_manager.get_value(f.name) for f in fields}
        )

    @override
    def get_value(self, name: str) -> object:
        """The field's value, `UNDEFINED` if the context does not hold it."""
        # Checked against the fields, so an unassigned field named like an attribute
        # (`dump_data`, `copy`) reads `UNDEFINED` rather than that attribute.
        if name not in type(self).model_fields:
            return UNDEFINED
        return cast("object", getattr(self, name))
