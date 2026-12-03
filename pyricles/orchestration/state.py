# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""The live state of a graph (`GraphStateManager`), filled in by its nodes' promotions,
or of a task (`TaskStateManager`), filled in by the model's updates and its tool
calls."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast, override

import logfire
from pydantic import BaseModel, ValidationError

from pyricles.orchestration.schemas.field import (
    build_fields_json_schema,
    build_required_model,
)
from pyricles.orchestration.schemas.state_schema import (
    GraphStateSchema,
    StateSchemaBase,
    TaskStateSchema,
)
from pyricles.orchestration.schemas.state_tool_names import (
    get_state_tool_name,
)
from pyricles.orchestration.schemas.var_refs import VarRef, VarSource
from pyricles.orchestration.write_counter import WriteCounter
from pyricles.util.undefined import UNDEFINED, is_undefined

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from collections.abc import Set as AbstractSet

    from pyricles.orchestration.schemas.function_definition import FunctionDefinition
    from pyricles.orchestration.schemas.state_schema import StateField
    from pyricles.orchestration.schemas.var_refs import VarResolver
    from pyricles.orchestration.tool_calls import ToolCallRecord
    from pyricles.util.types import JsonObject


def _make_state_ref(name: str) -> VarRef:
    return VarRef(name=name, source=VarSource.STATE)


def _clean_errors(error: ValidationError) -> str:
    """pydantic's error list without the header naming our internal model."""
    return str(
        error.errors(include_url=False, include_context=False, include_input=False)
    )


class StateUpdateError(Exception):
    """An update the model attempted is not allowed; the message is for the model."""


class ToolCallMismatchError(ValueError):
    """Raised by a computation that reads a tool when the tool's latest call is not
    the one it needs (another record, or another id). The field keeps its value and
    the error is only logged, even when a model update ran the computation: the
    update is not at fault, so it is not rejected."""


class _ComputationError(Exception):
    """A computed field's `func` failed; the message is for the model. Never raised for
    an independent field, whose failure the model can do nothing about."""

    def __init__(
        self, field_name: str, message: str, *, is_tool_call_mismatch: bool = False
    ) -> None:
        super().__init__(message)
        self.field_name = field_name
        # A `ToolCallMismatchError`, which the model cannot fix.
        self.is_tool_call_mismatch = is_tool_call_mismatch


def _warn_not_computed(error: _ComputationError, *, cause: str) -> None:
    logfire.warn(
        "computed field {field_name} not computed on {cause}: {error}",
        field_name=error.field_name,
        cause=cause,
        error=str(error),
        _exc_info=error.__cause__ or error,
    )


@dataclass
class StateManagerBase[SchemaT: StateSchemaBase](ABC):
    """What a graph's state (`GraphStateManager`) and a task's (`TaskStateManager`)
    share: the values and the recomputing of the computed fields. Its validations and
    computations read the owner's context, input and tool calls through
    `resolve_var_ref`.

    `write_counter` counts each field's writes (a committed update or a
    recomputation) and its changes (the writes that left a value `!=` the previous
    one), which an automation's `RefirePolicy` reads.
    """

    schema: SchemaT
    resolve_var_ref: VarResolver = field(repr=False)
    # The input fields the schema reads; read once, as an input never changes.
    _input_value_by_name: dict[str, object] = field(init=False, repr=False)
    state: BaseModel = field(init=False)
    _update_model_by_field_name: dict[str, type[BaseModel]] = field(
        init=False, repr=False
    )
    write_counter: WriteCounter = field(
        init=False, repr=False, default_factory=WriteCounter
    )

    def __post_init__(self) -> None:
        # Read now, so that a computed field of the input that raises fails as the
        # owner is built, not in a later update.
        self._input_value_by_name = {
            name: self.resolve_var_ref(VarRef(name=name, source=VarSource.INPUT))
            for name in self.schema.var_ref_input_field_names
        }
        self._update_model_by_field_name = {
            f.name: build_required_model(get_state_tool_name(f.name), [f])
            for f in self.schema.fields
        }
        self.state = self.schema.build_model()()
        # Compute the fields of the sequences reached from the start. With nothing
        # set yet, only two kinds can be computed: an independent field, whose errors
        # propagate, and one whose state and tool args all admit `Undefined`, whose
        # error is logged and skipped until an update of one of its args retries it.
        initially_reached_field_names = self.reached_field_names
        values, recomputed_field_names, skipped_errors = self._with_recomputed(
            {},
            changed_refs=set(),
            reached_field_names=initially_reached_field_names,
            newly_reached_field_names=initially_reached_field_names,
            updated_field_name=None,
        )
        if recomputed_field_names:
            self._commit(values, written_field_names=recomputed_field_names)
        for error in skipped_errors:
            _warn_not_computed(error, cause="the state being built")

    @property
    def assigned_field_names(self) -> frozenset[str]:
        return frozenset(self.state.model_fields_set)

    @property
    @abstractmethod
    def reached_field_names(self) -> frozenset[str]:
        """The fields whose computations may run now."""

    @property
    def assigned_fields(self) -> tuple[StateField, ...]:
        assigned = self.assigned_field_names
        return tuple(f for f in self.schema.fields if f.name in assigned)

    def get_value(self, name: str) -> object:
        """The field's value, `UNDEFINED` until it is assigned."""
        return cast("object", getattr(self.state, name))

    def _commit(
        self, values: Mapping[str, object], *, written_field_names: Iterable[str]
    ) -> None:
        previous_value_by_name = {
            name: self.get_value(name) for name in written_field_names
        }
        self.state = type(self.state).model_validate(values)
        for name, value in previous_value_by_name.items():
            self.write_counter.record(name, changed=self.get_value(name) != value)

    def get_assigned_values(self) -> dict[str, object]:
        return {f.name: self.get_value(f.name) for f in self.assigned_fields}

    def _validate_field(self, name: str, value: object) -> object:
        validated_model = self._update_model_by_field_name[name].model_validate(
            {name: value}
        )
        return cast("object", getattr(validated_model, name))

    def _resolve_var_ref(
        self, ref: VarRef, state_values: Mapping[str, object]
    ) -> object:
        """What `ref` reads for a function run on `state_values`: a state field from
        them, not from the committed state; anything else as the owner resolves it."""
        match ref.source:
            case VarSource.STATE:
                return state_values.get(ref.name, UNDEFINED)
            case VarSource.INPUT:
                return self._input_value_by_name[ref.name]
            case _:
                # If a computation triggered by a successful call fails, the call
                # still counts as the tool's latest success, so the next event that
                # runs the computation retries with it.
                return self.resolve_var_ref(ref)

    def _get_func_kwargs(
        self, definition: FunctionDefinition, state_values: Mapping[str, object]
    ) -> dict[str, object] | None:
        """The keyword arguments `definition.func` runs on, resolved on
        `state_values`; `None` while a read it requires is unset."""
        kwargs = {
            ref.name: self._resolve_var_ref(ref, state_values)
            for ref in definition.var_refs
        }
        return None if definition.get_unset_required_var_ref_names(kwargs) else kwargs

    def _with_recomputed(
        self,
        values: Mapping[str, object],
        *,
        changed_refs: AbstractSet[VarRef],
        reached_field_names: AbstractSet[str],
        newly_reached_field_names: AbstractSet[str],
        updated_field_name: str | None,
    ) -> tuple[dict[str, object], list[str], list[_ComputationError]]:
        """Return `values` (the assigned values) with the affected computed fields
        recomputed, the names of the fields recomputed, and the errors of the
        computations skipped, which the caller logs once it commits.

        A computed field in `reached_field_names` is recomputed if it is in
        `newly_reached_field_names` or reads something in `changed_refs`. Fields run in
        dependency order; each result is validated as its type and counts as changed
        for the fields after it. Every other computed field keeps its value.

        `updated_field_name` is the field the model just set, or `None` for a tool call
        and while the state is built. A failing independent field raises whatever its
        computation raised. Any other failing computation raises `_ComputationError`,
        unless the error is not the model's to fix: it raised `ToolCallMismatchError`,
        or it reads nothing that follows from `updated_field_name` and either reads a
        tool (directly or through computed fields) or ran on an unset arg it takes as
        `UNDEFINED`. Such a computation is skipped, along with every field computed
        from it, and they all keep their values.
        """
        values = dict(values)
        changed_refs = set(changed_refs)
        # The refs that follow from the model's own update: an error computing from
        # them is the model's to fix.
        model_changed_refs: set[VarRef] = (
            set()
            if updated_field_name is None
            else {_make_state_ref(updated_field_name)}
        )
        failed_refs: set[VarRef] = set()
        recomputed_field_names: list[str] = []
        skipped_errors: list[_ComputationError] = []
        for name in self.schema.computed_field_names_in_dependency_order:
            if name not in reached_field_names:
                continue
            computation = self.schema.computation_by_computed_field_name[name]
            # Context and input args included: they are never in `changed_refs`.
            arg_refs = set(computation.args)
            if name not in newly_reached_field_names and not arg_refs & changed_refs:
                continue
            if arg_refs & failed_refs:
                failed_refs.add(_make_state_ref(name))
                continue
            if (kwargs := self._get_func_kwargs(computation, values)) is None:
                continue
            try:
                values[name] = self._compute(name, computation, kwargs)
            except _ComputationError as e:
                # An unset arg it took (`Undefinable`) is never the update's doing:
                # the model may not even be able to set it until the update stands.
                ran_unset = any(is_undefined(v) for v in kwargs.values())
                if e.is_tool_call_mismatch or (
                    (ran_unset or name in self.schema.tool_derived_field_names)
                    and not arg_refs & model_changed_refs
                ):
                    skipped_errors.append(e)
                    failed_refs.add(_make_state_ref(name))
                    continue
                raise
            recomputed_field_names.append(name)
            changed_refs.add(_make_state_ref(name))
            if arg_refs & model_changed_refs:
                model_changed_refs.add(_make_state_ref(name))
        return values, recomputed_field_names, skipped_errors

    def _compute(
        self,
        name: str,
        computation: FunctionDefinition,
        kwargs: Mapping[str, object],
    ) -> object:
        """Field `name`'s value from `computation`, validated as its type; raises
        `_ComputationError` if it fails (`ComputedStateField` says when)."""
        reads_tool = name in self.schema.tool_derived_field_names
        is_independent = name in self.schema.independent_computed_field_names
        try:
            result = computation.func(**kwargs)
        except ToolCallMismatchError as e:
            if not reads_tool:
                raise
            raise _ComputationError(name, str(e), is_tool_call_mismatch=True) from e
        # pydantic's `ValidationError` included: a message for the model.
        except ValueError as e:
            if is_independent:
                raise
            raise _ComputationError(name, str(e)) from e
        except Exception as e:
            if not reads_tool:
                raise
            raise _ComputationError(
                name, f"`{name}` could not be computed: {type(e).__name__}: {e}"
            ) from e
        try:
            return self._validate_field(name, result)
        except ValidationError as e:
            if not reads_tool:
                raise
            raise _ComputationError(
                name, f"`{name}` got a value of the wrong type: {_clean_errors(e)}"
            ) from e


class GraphStateManager(StateManagerBase[GraphStateSchema]):
    """A graph's state: its non-computed fields are written by its nodes' promotions,
    several at once, and every field is reached from the start."""

    @property
    @override
    def reached_field_names(self) -> frozenset[str]:
        return frozenset(self.schema.field_names)

    def assign(self, values: Mapping[str, object]) -> None:
        """Set several fields at once, as a promotion does, recomputing the computed
        fields that read them, and commit everything together. A value of the wrong
        type, or a failing computation that `_with_recomputed` does not skip, is a bug
        in the schema: it raises and nothing is committed."""
        new_values, recomputed_field_names, skipped_errors = self._with_assigned(values)
        self._commit(new_values, written_field_names=(*values, *recomputed_field_names))
        for error in skipped_errors:
            _warn_not_computed(error, cause="a promotion")

    def preview_assigned_values(
        self, values: Mapping[str, object]
    ) -> dict[str, object]:
        """The assigned fields' values by name, in schema order, as `assign(values)`
        would leave them, nothing committed."""
        new_values, _, _ = self._with_assigned(values)
        return {
            name: new_values[name]
            for name in self.schema.field_names
            if name in new_values
        }

    def _with_assigned(
        self, values: Mapping[str, object]
    ) -> tuple[dict[str, object], list[str], list[_ComputationError]]:
        if computed_field_names := sorted(
            values.keys() & self.schema.computation_by_computed_field_name.keys()
        ):
            raise ValueError(f"Fields {computed_field_names} are computed")
        assigned_values = self.get_assigned_values() | {
            name: self._validate_field(name, value) for name, value in values.items()
        }
        try:
            return self._with_recomputed(
                assigned_values,
                changed_refs={_make_state_ref(name) for name in values},
                reached_field_names=self.reached_field_names,
                newly_reached_field_names=frozenset(),
                updated_field_name=None,
            )
        except _ComputationError as e:
            raise RuntimeError(
                f"Computed field {e.field_name!r} could not be computed: {e}"
            ) from e


class TaskStateManager(StateManagerBase[TaskStateSchema]):
    """A task's state: its non-computed fields are set by the model, one at a time,
    gated by the schema's field sequences and checked by its validations, and its
    computed fields follow the task's tool calls too."""

    @property
    @override
    def reached_field_names(self) -> frozenset[str]:
        return self.schema.get_reached_field_names(self.assigned_field_names)

    @property
    def updatable_field_names(self) -> frozenset[str]:
        return (
            self.reached_field_names
            - self.schema.computation_by_computed_field_name.keys()
        )

    @property
    def unassigned_updatable_field_names(self) -> frozenset[str]:
        return self.updatable_field_names - self.assigned_field_names

    def update(self, name: str, value: object) -> None:
        """Set one field, or raise `StateUpdateError` with a message for the model.

        `value` may be raw JSON data; it is validated as the field's type. Nothing is
        committed on failure. An independent field's failing computation is a bug of
        the schema, which propagates unchanged instead.
        """
        if name not in self.schema.field_names:
            raise KeyError(name)
        if name in self.schema.computation_by_computed_field_name:
            raise StateUpdateError(f"The `{name}` field is computed; it cannot be set.")
        if name not in self.updatable_field_names:
            raise StateUpdateError(
                f"The `{name}` field cannot be updated yet; set "
                f"{sorted(self.unassigned_updatable_field_names)} first."
            )
        try:
            validated_value = self._validate_field(name, value)
        except ValidationError as e:
            raise StateUpdateError(_clean_errors(e)) from None
        assigned_values = self.get_assigned_values() | {name: validated_value}
        non_computed_values = {
            n: v
            for n, v in assigned_values.items()
            if n not in self.schema.computation_by_computed_field_name
        }
        self._check_validations(non_computed_values, updated_field_name=name)
        reached_field_names_after_update = self.schema.get_reached_field_names(
            non_computed_values.keys()
        )
        try:
            values, recomputed_field_names, skipped_errors = self._with_recomputed(
                assigned_values,
                changed_refs={_make_state_ref(name)},
                reached_field_names=reached_field_names_after_update,
                newly_reached_field_names=reached_field_names_after_update
                - self.reached_field_names,
                updated_field_name=name,
            )
        except _ComputationError as e:
            raise StateUpdateError(str(e)) from None
        self._commit(values, written_field_names=(name, *recomputed_field_names))
        # Logged only once committed: a rejected update never happened.
        for error in skipped_errors:
            _warn_not_computed(error, cause="its sequence being reached")

    def handle_tool_call(self, call: ToolCallRecord) -> None:
        """Recompute the computed fields that read `call`'s tool, directly or through
        computed fields, if it succeeded. A failing computation leaves its field, and
        the fields computed from it, as they were, and is only logged: the tool
        already ran, so there is no call to reject.

        The owner records `call` in the log first; raises `RuntimeError` if it did not.
        """
        if not call.succeeded or call.tool_name not in self.schema.var_ref_tool_names:
            return
        tool_ref = VarRef(name=call.tool_name, source=VarSource.TOOL_CALL)
        if self.resolve_var_ref(tool_ref) is not call:
            raise RuntimeError(
                f"The call to {call.tool_name} was not recorded in the tool call log "
                "before the state was told of it"
            )
        # Every computation it runs reads a tool and nothing the model updated, so a
        # failing one is skipped, never raised.
        values, recomputed_field_names, skipped_errors = self._with_recomputed(
            self.get_assigned_values(),
            changed_refs={tool_ref},
            # A call never changes which sequences are reached: only the
            # non-computed fields gate them.
            reached_field_names=self.reached_field_names,
            newly_reached_field_names=frozenset(),
            updated_field_name=None,
        )
        self._commit(values, written_field_names=recomputed_field_names)
        for error in skipped_errors:
            _warn_not_computed(error, cause=f"a call to {call.tool_name}")

    def _check_validations(
        self, non_computed_values: Mapping[str, object], *, updated_field_name: str
    ) -> None:
        for validation in self.schema.get_validations_reading(updated_field_name):
            if (
                kwargs := self._get_func_kwargs(validation, non_computed_values)
            ) is None:
                continue
            try:
                validation.func(**kwargs)
            # pydantic's `ValidationError` included: a message for the model.
            except ValueError as e:
                raise StateUpdateError(str(e)) from None

    def build_json_schema(self) -> JsonObject:
        """The JSON schema of the fields shown to the agent now (those reached and not
        hidden), with the computed ones marked `readOnly`."""
        shown_field_names = self.reached_field_names - self.schema.hidden_field_names
        return build_fields_json_schema(
            (f for f in self.schema.fields if f.name in shown_field_names),
            read_only_names=self.schema.computation_by_computed_field_name.keys(),
        )

    def dump_data(self) -> JsonObject:
        """The assigned fields the agent is shown: every one but the hidden. A promotion
        reads the state through `get_value`, which ignores visibility, so a hidden field
        can still be promoted."""
        return self.state.model_dump(
            mode="json",
            include=set(self.assigned_field_names - self.schema.hidden_field_names),
        )
