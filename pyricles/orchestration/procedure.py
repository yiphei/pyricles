# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""A procedure as it runs: a task (`Task`) or a graph (`Graph`), held by a node.

The schema and the state manager are type parameters since a field redeclared narrower
in a subclass is an invariant override to the type checker.
"""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Literal, assert_type, override

from pydantic import ConfigDict, Field, PrivateAttr

from pyricles.orchestration.context import Context
from pyricles.orchestration.schemas.condition import (
    ContextCondition,
    InputCondition,
    ProcedureLeafCondition,
    RefirePolicy,
    StateCondition,
    ToolCallCondition,
)
from pyricles.orchestration.schemas.graph_schema import GraphSchema
from pyricles.orchestration.schemas.input_schema import Input, check_input
from pyricles.orchestration.schemas.task_schema import TaskSchema
from pyricles.orchestration.schemas.var_refs import Computation, VarRef, VarSource
from pyricles.orchestration.state import GraphStateManager, TaskStateManager
from pyricles.util.pydantic import DefaultBaseModel
from pyricles.util.undefined import UNDEFINED

if TYPE_CHECKING:
    from pyricles.orchestration.schemas.shown_fields import ShownFieldsDefinition
    from pyricles.orchestration.tool_calls import ToolCallRecord


class ShownFieldsError(Exception):
    """A shown-fields function failed as its node was entered; see
    `ShownFieldsDefinition`. Not a `ValueError`, which a model being built would
    report as its own `ValidationError`."""


class Procedure[
    SchemaT: TaskSchema | GraphSchema,
    StateManagerT: TaskStateManager | GraphStateManager,
](DefaultBaseModel, ABC):
    # Keeps the original error of a failed setup as the ValidationError's cause.
    model_config = ConfigDict(validation_error_cause=True)

    schema: SchemaT  # pyright: ignore[reportIncompatibleMethodOverride]
    # The enclosing graph's state as the procedure's node was entered, on top of the
    # context that graph itself was entered with; empty if nothing was promoted yet,
    # and for the root graph.
    context: Context = Field(default_factory=Context)
    # What the procedure was handed on entry, an instance of its schema's input schema;
    # `None` exactly when the schema has none.
    input: Input | None = None
    _state_manager: StateManagerT | None = PrivateAttr()

    @override
    def model_post_init(self, validation_context: object, /) -> None:
        super().model_post_init(validation_context)
        check_input(self.input_schema, self.input, owner_label=self.label)
        self._state_manager = self._create_state_manager()

    @property
    @abstractmethod
    def label(self) -> str:
        """How error messages name the procedure, its kind included."""

    @abstractmethod
    def _create_state_manager(self) -> StateManagerT | None:
        """The manager of the procedure's state; `None` if the schema has no state."""

    @property
    def input_schema(self) -> type[Input] | None:
        return self.schema.input_schema

    @property
    def state_manager(self) -> StateManagerT | None:
        return self._state_manager

    @abstractmethod
    def get_state_value(self, name: str) -> object:
        """The value of `name` in the procedure's state; `UNDEFINED` while unset."""

    def _get_nonnull_state_manager(self) -> StateManagerT:
        if self._state_manager is None:
            # `TaskSchema` and `GraphSchema` refuse a state read of such a procedure.
            raise RuntimeError(f"{self.label} has no state")
        return self._state_manager

    @abstractmethod
    def is_complete(self) -> bool:
        """Whether the procedure is complete; `Graph.can_advance()` decides whether its
        node transitions."""

    @abstractmethod
    def _get_latest_tool_call(self, tool_name: str) -> ToolCallRecord | None:
        """The procedure's latest call to the tool `tool_name` in this visit, if any."""

    @abstractmethod
    def _get_latest_successful_tool_call(self, tool_name: str) -> ToolCallRecord | None:
        """The procedure's latest call to the tool `tool_name` in this visit that
        succeeded, if any."""

    def leaf_holds(self, leaf: ProcedureLeafCondition) -> bool:
        """Whether `leaf` holds; a state, context or input condition never does while
        a field its check requires is unset."""
        if isinstance(leaf, ToolCallCondition):
            return self._holds_on_tool_calls(leaf)
        _ = assert_type(
            leaf,
            StateCondition[RefirePolicy | None] | ContextCondition | InputCondition,
        )
        kwargs = self.get_computation_kwargs_if_required_set(leaf)
        return kwargs is not None and leaf.check(**kwargs)

    def resolve_var_ref(self, ref: VarRef) -> object:
        """What `ref` names of the procedure: a field of its state, context or input,
        or its latest successful call to a tool in this visit; `UNDEFINED` if the
        field is unset or the tool has not succeeded."""
        match ref.source:
            case VarSource.STATE:
                return self.get_state_value(ref.name)
            case VarSource.CONTEXT:
                return self.context.get_value(ref.name)
            case VarSource.INPUT:
                if self.input is None:
                    # `TaskSchema`, `EdgeSchema` and `GraphSchema` refuse an input read
                    # of such a procedure.
                    raise RuntimeError(
                        f"{self.label} has no input to read {ref.name!r} from"
                    )
                return self.input.get_value(ref.name)
            case _:
                _ = assert_type(ref.source, Literal[VarSource.TOOL_CALL])
                call = self._get_latest_successful_tool_call(ref.name)
                return UNDEFINED if call is None else call

    def get_computation_kwargs(self, computation: Computation) -> dict[str, object]:
        """Each read of `computation` resolved by name, unset ones as `UNDEFINED`."""
        return {ref.name: self.resolve_var_ref(ref) for ref in computation.var_refs}

    def get_computation_kwargs_if_required_set(
        self, computation: Computation
    ) -> dict[str, object] | None:
        """`get_computation_kwargs`, or `None` while a read `computation` requires is
        unset."""
        kwargs = self.get_computation_kwargs(computation)
        return None if computation.get_unset_required_var_ref_names(kwargs) else kwargs

    def run_shown_fields_def(
        self, definition: ShownFieldsDefinition, *, computation_label: str
    ) -> frozenset[str]:
        """The field names `definition` shows; `computation_label` names it in the
        messages. Raises `ShownFieldsError` if an arg it requires is unset, or if
        reading its args or running it raises."""
        try:
            kwargs = self.get_computation_kwargs(definition)
            unset_arg_names = definition.get_unset_required_var_ref_names(kwargs)
            if not unset_arg_names:
                return definition.func(**kwargs)
        except Exception as e:
            raise ShownFieldsError(
                f"{computation_label} failed: {type(e).__name__}: {e}"
            ) from e
        raise ShownFieldsError(
            f"{computation_label} could not run: the args {unset_arg_names} it "
            "requires are unset"
        )

    def _holds_on_tool_calls(
        self, condition: ToolCallCondition[RefirePolicy | None]
    ) -> bool:
        call = self._get_latest_tool_call(condition.tool_name)
        # Checked first, so the checks never see a failed call's arguments.
        if call is None or not call.succeeded:
            return False
        return (
            condition.call_args_check is None
            or condition.call_args_check(**call.arguments)
        ) and (
            condition.call_output_check is None
            or condition.call_output_check(call.output)
        )


type AnyProcedure = (
    Procedure[TaskSchema, TaskStateManager] | Procedure[GraphSchema, GraphStateManager]
)
