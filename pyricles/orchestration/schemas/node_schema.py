# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""A node schema holds its procedure, a task or a graph, and says what it promotes into
the enclosing graph's state (`promotion_def`).

A promoted value replaces the one the graph's field holds, whichever node set it before.
The node's context holds the earlier value for the whole visit, its own promotion never
reaching it. A function that reads both that value and a field of the node's state needs
the two named differently, as args are distinct by name (`FunctionDefinition.args`). A
function that leaves a field unset leaves the earlier value in place: where that would
be wrong, it must require what it builds the field from.
"""

from typing import TYPE_CHECKING, Self

from pydantic import model_validator

from pyricles.orchestration.schemas.ids import IdMixin
from pyricles.orchestration.schemas.shown_fields import ShownFieldsDefinition
from pyricles.orchestration.schemas.state_update import PromotionDefinition
from pyricles.orchestration.schemas.task_schema import TaskSchema
from pyricles.orchestration.schemas.var_refs import (
    ContextVarRead,
    VarRefs,
    VarSource,
)
from pyricles.util.pydantic import DefaultBaseModel

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pyricles.orchestration.schemas.graph_schema import GraphSchema
    from pyricles.orchestration.schemas.input_schema import Input


class NodeSchema(IdMixin, DefaultBaseModel):
    # Never a root graph. Quoted: `GraphSchema` holds nodes, so its module imports this
    # one, and rebuilds the model once it exists.
    procedure: "TaskSchema | GraphSchema"
    promotion_def: PromotionDefinition | None = None
    # Which fields of the node's context the model is shown in a visit; without one,
    # every field that is not hidden. Only on a node holding a task, which alone has
    # a prompt.
    shown_context_fields_def: ShownFieldsDefinition | None = None

    @model_validator(mode="after")
    def _check_procedure(self) -> Self:
        # Imported here: the root's module imports this one, via the graph schema's.
        from pyricles.orchestration.schemas.root_graph_schema import (  # noqa: PLC0415
            RootGraphSchema,
        )

        if isinstance(self.procedure, RootGraphSchema):
            raise ValueError(  # noqa: TRY004
                f"Node {self.label} holds a root graph; only a plain GraphSchema can "
                "be a node's procedure"
            )
        return self

    @model_validator(mode="after")
    def _check_promotion_def(self) -> Self:
        if self.promotion_def is not None:
            self.procedure.check_var_refs(
                self.promotion_def, subject_label=self.promotion_label
            )
        return self

    @model_validator(mode="after")
    def _check_shown_context_fields(self) -> Self:
        """The root graph proves that a context arg taken bare is set, and the
        enclosing graphs check the names the function may return (`ContextAnalysis`)."""
        definition = self.shown_context_fields_def
        if definition is None:
            return self
        label = self.shown_context_fields_label
        if not isinstance(self.procedure, TaskSchema):
            raise ValueError(  # noqa: TRY004
                f"{label} belongs on the task nodes of the graph the node holds: a "
                "node holding a graph has no prompt of its own"
            )
        self.procedure.check_var_refs(definition, subject_label=label)
        definition.check_arg_claims(
            computation_label=label,
            input_schema=self.input_schema,
            guaranteed_var_refs=VarRefs(),
        )
        return self

    @property
    def label(self) -> str:
        return self.procedure.label

    @property
    def shown_context_fields_label(self) -> str:
        return f"The shown-context-fields function of {self.label}"

    def iter_shown_context_var_reads(self) -> Iterator[ContextVarRead]:
        """The context reads of the node's shown-context-fields function: its args',
        then one of each field it may show, in name order. A field it may show need
        only be in the context on some path, as one that is not there shows nothing."""
        definition = self.shown_context_fields_def
        if definition is None:
            return
        label = self.shown_context_fields_label
        yield from definition.iter_context_var_reads(label)
        for field_name in sorted(definition.showable_field_names):
            yield ContextVarRead(
                field_name=field_name,
                subject_label=f"{label}, to show it,",
                is_required=False,
            )

    @property
    def entry_var_ref_input_field_names(self) -> frozenset[str]:
        """The fields of the node's input read as it is entered, which the edge into
        it reads ahead."""
        field_names = self.procedure.entry_var_ref_input_field_names
        if self.shown_context_fields_def is None:
            return field_names
        return field_names | frozenset(
            self.shown_context_fields_def.var_refs.get_names(VarSource.INPUT)
        )

    @property
    def promotion_label(self) -> str:
        return f"The promotion of {self.label}"

    @property
    def input_schema(self) -> type[Input] | None:
        return self.procedure.input_schema

    @property
    def has_completion_condition(self) -> bool:
        return self.procedure.has_completion_condition

    @property
    def promoted_field_names(self) -> tuple[str, ...]:
        """The graph's fields the node may promote into."""
        if self.promotion_def is None:
            return ()
        return tuple(self.promotion_def.update_schema.model_fields)

    @property
    def guaranteed_field_names(self) -> frozenset[str]:
        """The graph's fields the node writes whenever it promotes: those its
        promotion's class declares without `Undefined`."""
        if self.promotion_def is None:
            return frozenset()
        return self.promotion_def.update_schema.get_guaranteed_field_names()

    def iter_task_node_schemas(self) -> Iterator[NodeSchema]:
        """The task nodes the node stands for: itself when it holds a task, else every
        task node of the graph it holds, at any depth."""
        if isinstance(self.procedure, TaskSchema):
            yield self
        else:
            yield from self.procedure.iter_task_node_schemas()
