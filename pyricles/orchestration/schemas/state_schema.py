# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""A state schema: the typed fields of a graph's state (`GraphStateSchema`), or of a
task's (`TaskStateSchema`), which adds what only the model's own updates need.

At runtime the state is an instance of a pydantic model built from the fields, where
every field starts `UNDEFINED`; in a task, the model sets fields one at a time through
generated `update_state_<field>` tools.
"""

from functools import cached_property
from graphlib import CycleError, TopologicalSorter
from typing import TYPE_CHECKING, Generic, Self, TypeVar, override

from pydantic import BaseModel, Field, TypeAdapter, model_validator
from pydantic.errors import PydanticInvalidForJsonSchema, PydanticSchemaGenerationError

from pyricles.orchestration.schemas.field import (
    SchemaField,
    build_field_info,
    create_field_model,
    holds_hidden_mark,
)
from pyricles.orchestration.schemas.function_definition import FunctionDefinition
from pyricles.orchestration.schemas.text_limits import (
    TYPE_DESCRIPTION_MAX_CHARS,
    check_descriptions,
)
from pyricles.orchestration.schemas.var_refs import VarRef, VarRefs, VarSource
from pyricles.util.json_schema import (
    JsonFormSchema,
    PromptJsonSchema,
    iter_schema_descriptions,
)
from pyricles.util.pydantic import DefaultBaseModel, LaxDefaultBaseModel
from pyricles.util.undefined import UNDEFINED, Defined, Undefined

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping
    from collections.abc import Set as AbstractSet


class ValidationDefinition(FunctionDefinition[None]):
    """A cross-field check: `func` raises `ValueError` with a message for the model
    when its args do not hold together, rejecting the update that set them. It runs
    only on state updates, once every required arg is set."""

    @override
    def _check_arg_sources(self) -> None:
        if self.var_refs.get_names(VarSource.TOOL_CALL):
            raise ValueError("A validation cannot read tool calls")
        if not self.var_refs.get_names(VarSource.STATE):
            raise ValueError("A validation needs at least one state arg")


DefinedFieldT_co = TypeVar(
    "DefinedFieldT_co", bound=Defined, covariant=True, default=object
)


class StateField(SchemaField[DefinedFieldT_co], Generic[DefinedFieldT_co]):  # noqa: UP046, RUF100
    """A field of a task's or a graph's state, of the type given as its type argument:
    `StateField[int](name=..., description=...)`.

    The type must be one `JsonFormSchema` takes: not `Any`, `object`, an `Iterable` or
    a plain class (`pydantic.JsonValue` is the type of free-form data). Nor may it
    admit `Undefined`, which the type checker refuses (`Defined`): `None` is the
    value for nothing.

    A hidden field is never shown to the model: it is left out of the state's JSON
    schema, its data, `<awaited_fields>` and `<previous_state>`, and, in a graph's
    state, out of the context of every node it reaches. A `ValueError` a function
    raises on an update and what an automation emits both reach the model, so neither
    may carry a hidden value or name.
    """

    is_hidden: bool = False

    @model_validator(mode="after")
    def _check_type_hides_nothing(self) -> Self:
        # A hidden mark hides a field of an input or a context; here it would leave the
        # field, or a field of a model its type uses, out of the schema while the data
        # still shows it.
        if holds_hidden_mark(self.type_annotation):
            raise ValueError(
                f"State field {self.name!r} marks hidden in its type; set is_hidden "
                "to hide the field, and mark no field of a model its type uses"
            )
        return self

    @model_validator(mode="after")
    def _check_type_can_be_shown(self) -> Self:
        # Checked here so that a type the prompt cannot show fails the schema, not a
        # prompt. Hidden or not: a promotion may show the field.
        try:
            type_adapter = TypeAdapter[object](self.type_annotation)
            context_schema = type_adapter.json_schema(
                schema_generator=JsonFormSchema, mode="serialization"
            )
        except PydanticSchemaGenerationError as e:
            # Not pydantic's message: it suggests a config the field cannot change.
            raise ValueError(
                f"State field {self.name!r} cannot be shown: pydantic has no schema "
                "for its type"
            ) from e
        except PydanticInvalidForJsonSchema as e:
            raise ValueError(f"State field {self.name!r} cannot be shown: {e}") from e
        # The model sees the type in two schemas: a context's, and the state's own,
        # which the update tool shares.
        state_schema = type_adapter.json_schema(schema_generator=PromptJsonSchema)
        check_descriptions(
            (
                *iter_schema_descriptions(context_schema),
                *iter_schema_descriptions(state_schema),
            ),
            max_chars=TYPE_DESCRIPTION_MAX_CHARS,
            subject_label=f"the type of state field {self.name!r}",
        )
        return self


class ComputedStateField(StateField[DefinedFieldT_co], Generic[DefinedFieldT_co]):  # noqa: UP046, RUF100
    """A field the model reads but never sets: its value is what its `computation_def`
    returns from its node's state, context, input and tool calls, validated as the
    field's type.

    The computation runs once every required arg (`required_var_refs`) is set; an arg
    whose parameter is annotated `Undefinable[...]` is not required, and is passed as
    `UNDEFINED` while unset. It runs when the field's sequence is reached, and again
    whenever one of its state or tool args changes. If it reads a state field or a
    tool, it must be a pure function of its args and must not mutate a tool call's
    output. If it reads neither, it runs once per visit and may read the outside world
    (the clock, say), but it must have no side effects, as it is called again if the
    update that reached its sequence is rejected. A derivation of the input that
    could fail belongs in the edge's `InputComputationDefinition`, which fails the
    transition, not the node.

    A field is independent if nothing the model does can change it: it reads no field
    the model sets and no tool, directly or through computed fields.

    The computation may raise `ValueError` with a message for the model. What happens
    then depends on what ran it:
    - an update the model made to an arg, directly or through computed fields: the
      update is rejected with the message, unless the error is a
      `ToolCallMismatchError`, which is only logged;
    - a tool call: the field, and the fields computed from it, keep their values and
      the error is only logged;
    - the field's sequence being reached, for a field that reads a tool, or one that
      ran on an unset arg and reads nothing the update changed: the update stands,
      the field stays unset and the error is only logged, so the next call to the
      tool retries it;
    - an independent field's computation, wherever it runs: whatever it raises is a
      bug in the schema, never made a rejection.
    A field that reads a tool takes any other exception, and a value of the wrong type,
    the same way, as tool output can be anything; for one that does not, a value of the
    wrong type is a bug in the schema and raises.
    """

    # Pydantic rebuilds the definition as `FunctionDefinition[<the field's type>]`;
    # harmless, as a definition reads no type argument at runtime.
    computation_def: FunctionDefinition[DefinedFieldT_co]


class FieldSeq(DefaultBaseModel):
    """Fields reached together, once the previous sequence's non-computed fields are
    set: its non-computed fields become updatable then, and its computed ones start
    being computed. A sequence without a non-computed field is passed as soon as it is
    reached."""

    field_names: frozenset[str]


class StateSchemaBase(DefaultBaseModel):
    fields: tuple[StateField, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_fields(self) -> Self:
        self._check_field_names()
        self._check_computation_args()
        return self

    def _check_field_names(self) -> None:
        names = self.field_names
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate state field names: {list(names)}")
        # pydantic refuses such a field, but only once a model is built from it.
        if underscored_names := [name for name in names if name.startswith("_")]:
            raise ValueError(
                f"State field names start with an underscore: {underscored_names}"
            )
        # pydantic warns when a field shadows a BaseModel attribute, and the test suite
        # turns warnings into errors.
        if shadowing_names := set(names) & set(dir(BaseModel)):
            raise ValueError(
                f"State field names shadow BaseModel attributes: {shadowing_names}"
            )

    def _check_computation_args(self) -> None:
        for name, computation in self.computation_by_computed_field_name.items():
            if unknown_field_names := set(
                self.find_unknown_field_names(
                    computation.var_refs.get_names(VarSource.STATE)
                )
            ):
                raise ValueError(
                    f"Computed field {name!r} names unknown fields: "
                    f"{unknown_field_names}"
                )
        try:
            _ = self.computed_field_names_in_dependency_order
        except CycleError as e:
            raise ValueError(
                f"Computed fields depend on each other in a cycle: {e.args[1]}"
            ) from None

    @cached_property
    def field_names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.fields)

    @cached_property
    def field_by_name(self) -> Mapping[str, StateField]:
        return {f.name: f for f in self.fields}

    def find_unknown_field_names(self, names: Iterable[str]) -> list[str]:
        return [name for name in names if name not in self.field_names]

    @property
    def non_computed_fields(self) -> tuple[StateField, ...]:
        """The fields set directly: by the model in a task's state, by promotions in a
        graph's."""
        return tuple(f for f in self.fields if not isinstance(f, ComputedStateField))

    @cached_property
    def hidden_field_names(self) -> frozenset[str]:
        return frozenset(f.name for f in self.fields if f.is_hidden)

    @property
    def is_hidden_only(self) -> bool:
        return len(self.hidden_field_names) == len(self.fields)

    @property
    def is_computed_only(self) -> bool:
        return not self.non_computed_fields

    @cached_property
    def computation_by_computed_field_name(self) -> Mapping[str, FunctionDefinition]:
        return {
            f.name: f.computation_def
            for f in self.fields
            if isinstance(f, ComputedStateField)
        }

    @cached_property
    def computed_field_names_in_dependency_order(self) -> tuple[str, ...]:
        """Each after the computed fields it reads; raises `CycleError` if they read
        each other in a cycle."""
        computation_by_computed_field_name = self.computation_by_computed_field_name
        sorter = TopologicalSorter(
            {
                name: [
                    arg_name
                    for arg_name in computation.var_refs.get_names(VarSource.STATE)
                    if arg_name in computation_by_computed_field_name
                ]
                for name, computation in computation_by_computed_field_name.items()
            }
        )
        return tuple(sorter.static_order())

    @cached_property
    def var_ref_tool_names(self) -> frozenset[str]:
        """The tools the computed fields read."""
        return frozenset(
            name
            for computation in self.computation_by_computed_field_name.values()
            for name in computation.var_refs.get_names(VarSource.TOOL_CALL)
        )

    def get_definitions(self) -> tuple[FunctionDefinition, ...]:
        """The functions the schema runs, in the order the owner checks their reads."""
        return tuple(self.computation_by_computed_field_name.values())

    @cached_property
    def var_ref_input_field_names(self) -> frozenset[str]:
        """The fields of the owner's input the schema's functions read."""
        return frozenset(
            name
            for definition in self.get_definitions()
            for name in definition.var_refs.get_names(VarSource.INPUT)
        )

    @cached_property
    def _base_var_refs_by_computed_field_name(self) -> Mapping[str, frozenset[VarRef]]:
        """For each computed field, what it reads that is not itself computed,
        directly or through the computed fields it reads."""
        return self._resolve_through_computed_fields(lambda c: c.var_refs)

    def _resolve_through_computed_fields(
        self, get_var_refs: Callable[[FunctionDefinition], VarRefs]
    ) -> dict[str, frozenset[VarRef]]:
        """For each computed field, the refs `get_var_refs` gives for its computation,
        each computed field among them replaced, recursively, by its own refs."""
        computation_by_computed_field_name = self.computation_by_computed_field_name
        base_refs_by_computed_field_name: dict[str, frozenset[VarRef]] = {}
        for name in self.computed_field_names_in_dependency_order:
            base_refs: set[VarRef] = set()
            for ref in get_var_refs(computation_by_computed_field_name[name]):
                if (
                    ref.source is VarSource.STATE
                    and ref.name in computation_by_computed_field_name
                ):
                    base_refs |= base_refs_by_computed_field_name[ref.name]
                else:
                    base_refs.add(ref)
            base_refs_by_computed_field_name[name] = frozenset(base_refs)
        return base_refs_by_computed_field_name

    @cached_property
    def var_ref_tool_names_by_computed_field_name(self) -> Mapping[str, frozenset[str]]:
        """For each computed field, the tools it reads, directly or through the
        computed fields it reads."""
        return {
            name: frozenset(
                ref.name for ref in refs if ref.source is VarSource.TOOL_CALL
            )
            for name, refs in self._base_var_refs_by_computed_field_name.items()
        }

    def expand_with_computation_args(self, var_refs: VarRefs) -> VarRefs:
        """`var_refs` with, for each computed field among them, the args its
        computation requires, followed through computed fields: one that is set was
        computed from them."""
        computation_by_computed_field_name = self.computation_by_computed_field_name
        # Grows as it is walked, so that a computed field's args are followed too.
        refs = list(var_refs)
        for ref in refs:
            if (
                ref.source is VarSource.STATE
                and ref.name in computation_by_computed_field_name
            ):
                refs.extend(
                    r
                    for r in computation_by_computed_field_name[
                        ref.name
                    ].required_var_refs
                    if r not in refs
                )
        return VarRefs(refs)

    @cached_property
    def required_non_computed_names_by_computed_field_name(
        self,
    ) -> Mapping[str, frozenset[str]]:
        """For each computed field, the non-computed fields its computation requires,
        directly or through the computed fields it requires: it cannot be set until
        they all are."""
        return {
            name: frozenset(ref.name for ref in refs if ref.source is VarSource.STATE)
            for name, refs in self._resolve_through_computed_fields(
                lambda c: c.required_var_refs
            ).items()
        }

    @cached_property
    def independent_computed_field_names(self) -> frozenset[str]:
        """The computed fields that read no field the model sets and no tool, directly
        or through computed fields: nothing the model does can change or fix them."""
        return frozenset(
            name
            for name, refs in self._base_var_refs_by_computed_field_name.items()
            if not any(
                ref.source in (VarSource.STATE, VarSource.TOOL_CALL) for ref in refs
            )
        )

    @cached_property
    def tool_derived_field_names(self) -> frozenset[str]:
        """The computed fields that read a tool, directly or through computed fields."""
        return frozenset(
            name
            for name, tool_names in (
                self.var_ref_tool_names_by_computed_field_name.items()
            )
            if tool_names
        )

    def build_model(self) -> type[BaseModel]:
        """The runtime state model: every field optional, defaulting to `UNDEFINED`."""
        return create_field_model(
            LaxDefaultBaseModel,
            "State",
            {
                f.name: (
                    f.type_annotation | Undefined,
                    build_field_info(f.description, default=UNDEFINED),
                )
                for f in self.fields
            },
        )


class GraphStateSchema(StateSchemaBase):
    """A graph's state: just its fields. Only promotions write the non-computed
    fields, so there are no model updates to gate or check."""


class TaskStateSchema(StateSchemaBase):
    """A task's state: the fields, and what gates and checks the model's updates of
    them."""

    validations: tuple[ValidationDefinition, ...] = ()
    field_seqs: tuple[FieldSeq, ...] = ()

    @model_validator(mode="after")
    def _check_hidden_fields(self) -> Self:
        # A graph's state may hide a field the model never sets: a promotion sets it.
        if hidden_model_set_field_names := [
            f.name for f in self.non_computed_fields if f.is_hidden
        ]:
            raise ValueError(
                f"A task's state hides fields {hidden_model_set_field_names} that the "
                "model sets; only a computed field can be hidden"
            )
        return self

    @model_validator(mode="after")
    def _check_updates(self) -> Self:
        self._check_validation_args()
        if self.field_seqs:
            in_seqs = [name for seq in self.field_seqs for name in seq.field_names]
            if sorted(in_seqs) != sorted(self.field_names):
                raise ValueError(
                    "Field sequences must cover every field exactly once; got "
                    f"{sorted(in_seqs)} for fields {sorted(self.field_names)}"
                )
        return self

    def _check_validation_args(self) -> None:
        computed_field_names = self.computation_by_computed_field_name.keys()
        for validation in self.validations:
            state_arg_names = validation.var_refs.get_names(VarSource.STATE)
            if unknown_field_names := set(
                self.find_unknown_field_names(state_arg_names)
            ):
                raise ValueError(
                    f"Validation names unknown fields: {unknown_field_names}"
                )
            # The model cannot set a computed field, so a rejection naming one would
            # give it nothing to act on.
            if var_ref_computed_field_names := computed_field_names & set(
                state_arg_names
            ):
                raise ValueError(
                    f"Validation reads computed fields "
                    f"{var_ref_computed_field_names}; check their inputs instead"
                )

    @override
    def get_definitions(self) -> tuple[FunctionDefinition, ...]:
        """The validations, then the computations: a validation's bad read is the
        one reported first."""
        return (*self.validations, *super().get_definitions())

    def get_reached_field_names(
        self, assigned_field_names: AbstractSet[str]
    ) -> frozenset[str]:
        """The fields that may be updated, and whose computations may run, once
        `assigned_field_names` are set: those of the sequences reached; every field,
        without sequences."""
        seqs = self.field_seqs
        if not seqs:
            return frozenset(self.field_names)
        computed_names = self.computation_by_computed_field_name.keys()
        reached = 1
        while (
            reached < len(seqs)
            and seqs[reached - 1].field_names - computed_names <= assigned_field_names
        ):
            reached += 1
        return frozenset(name for seq in seqs[:reached] for name in seq.field_names)

    def get_validations_reading(
        self, field_name: str
    ) -> tuple[ValidationDefinition, ...]:
        return tuple(
            v
            for v in self.validations
            if field_name in v.var_refs.get_names(VarSource.STATE)
        )
