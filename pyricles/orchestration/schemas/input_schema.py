# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""A node's input: what it is handed as it is entered, an instance of a class the node
declares.

A node never fills in its input: the edge the conversation arrives by builds it, whole
(`InputComputationDefinition`), and it stays as it is for the visit. The start node has
no such edge on first entry: its input is the graph's own, which the graph's caller
supplies.

The input's class alone says which of its fields the model may see (`FieldMarks`),
whatever the visibility of what the input fn built them from.
"""

from typing import Final, cast, override

from pydantic import ConfigDict
from pydantic.errors import PydanticUserError

from pyricles.orchestration.schemas.field import (
    field_type_holds_hidden_mark,
    holds_hidden_mark,
)
from pyricles.orchestration.schemas.function_definition import (
    TransitionDefinition,
)
from pyricles.orchestration.schemas.prompt_fields import PromptFields
from pyricles.orchestration.schemas.text_limits import (
    TYPE_DESCRIPTION_MAX_CHARS,
    check_descriptions,
)
from pyricles.util.json_schema import iter_schema_descriptions


class Input(PromptFields):
    """A node's input, or a graph's: every field holds a value, and none changes.

    A node declares its input as a subclass: required fields only, each with a
    description (`Field(description=...)`) and a type `JsonFormSchema` takes, and no
    alias, exclusion (`exclude`, `exclude_if`) or change of config. `pydantic.JsonValue`
    is the type of free-form data.

    A field may be hidden (`PromptFields`). The mark goes on the field, never in a
    type. What the model reads must not give a hidden value away either: a function's
    error message, or what an automation emits. An input of hidden fields alone is
    shown as no input.

    A subclass may add computed fields (`@computed_field`), held to the same rules; the
    description is the decorator's `description=`, or else the property's docstring,
    which is then prompt text. An input still needs a non-computed field. Pydantic
    checks nothing of a computed field, so what follows is the author's to keep:
    - It is a pure function of the fields. `cached_property` runs it once, but
      `model_copy(update=...)` copies the cached value along: build an input with its
      constructor.
    - It does not raise. A transition reads the computed fields the target's state
      reads as it builds the input, so one of those that raises is an
      `InputConstructionError`. Any other fails wherever it is first read.
    - It returns its annotated type. Any other value is shown as it is, or fails the
      dump.

    A model nested in a field is not checked: its fields are shown under their own
    names, whatever their aliases.

    Lax, unlike `PromptFields`, so that an input fn may `model_validate` what a tool
    returned as it is: a plain string for an enum field.
    """

    model_config = ConfigDict(strict=False)

    @override
    def get_value(self, name: str) -> object:
        """Raises `KeyError` if the input has no such field."""
        # Checked against the fields, so that a name like `model_config` raises
        # instead of reading the attribute.
        if name not in type(self).get_field_names():
            raise KeyError(name)
        return cast("object", getattr(self, name))


# The limit on the description of an input class's own field. A description inside
# the field's type is held to `TYPE_DESCRIPTION_MAX_CHARS`.
INPUT_FIELD_DESCRIPTION_MAX_CHARS: Final = 400


def _describes_own_field(path: tuple[str, ...]) -> bool:
    """Whether a description at `path` of an input class's JSON schema is that of one
    of the class's own fields, and not one inside a field's type."""
    match path:
        case ("properties", _):
            return True
        case _:
            return False


def check_input_schema(input_schema: type[Input]) -> None:
    """Raise `ValueError` unless `input_schema` meets the rules of `Input`."""
    class_name = input_schema.__name__
    non_computed_fields = input_schema.model_fields
    computed_fields = input_schema.model_computed_fields
    if not non_computed_fields:
        raise ValueError(
            f"Input class {class_name} needs at least one field"
            + (" that is not computed" if computed_fields else "")
        )
    if undescribed_field_names := [
        name for name, f in input_schema.get_field_infos().items() if not f.description
    ]:
        raise ValueError(
            f"Input fields {undescribed_field_names} of {class_name} need a description"
        )
    # The mark counts only on the field itself: inside a type, pydantic may drop the
    # field, part of it, or a field of a model it uses from the schema while the data
    # still shows it, or miss the mark entirely (an alias, a union) and show the field.
    if misplaced_mark_field_names := [
        *(
            name
            for name, f in non_computed_fields.items()
            if field_type_holds_hidden_mark(f)
        ),
        *(
            name
            for name, f in computed_fields.items()
            if holds_hidden_mark(cast("object", f.return_type))
        ),
    ]:
        raise ValueError(
            f"Input fields {misplaced_mark_field_names} of {class_name} mark hidden "
            "inside their type; put it on the field: "
            "Field(json_schema_extra=FieldMarks(is_hidden=True))"
        )
    # Either would show the model data its JSON schema does not describe: an aliased
    # field is built under a name other than the one shown, and the schema lists a
    # field that `exclude_if` sometimes leaves out of the data. `exclude` hides the
    # field from every dump, not only the prompt's, and does not apply to computed
    # fields; use the hidden mark instead.
    if aliased_field_names := [
        *(
            name
            for name, f in non_computed_fields.items()
            if (f.alias, f.validation_alias, f.serialization_alias)
            != (None, None, None)
        ),
        *(name for name, f in computed_fields.items() if f.alias is not None),
    ]:
        raise ValueError(
            f"Input fields {aliased_field_names} of {class_name} cannot have an alias"
        )
    if excluded_field_names := [
        *(
            name
            for name, f in non_computed_fields.items()
            if f.exclude or f.exclude_if is not None
        ),
        *(name for name, f in computed_fields.items() if f.exclude_if is not None),
    ]:
        raise ValueError(
            f"Input fields {excluded_field_names} of {class_name} cannot be excluded"
        )
    # An input that took extra fields, or could change, would not be what its schema
    # says either.
    if input_schema.model_config != Input.model_config:
        raise ValueError(f"Input class {class_name} cannot change the config of Input")
    # Built now, so that a type whose values the prompt may be unable to show fails
    # the schema rather than that prompt.
    try:
        schema = input_schema.build_json_schema()
    except PydanticUserError as e:
        raise ValueError(f"Input class {class_name} cannot be shown: {e}") from e
    descriptions = list(iter_schema_descriptions(schema))
    check_descriptions(
        (d for d in descriptions if _describes_own_field(d[0])),
        max_chars=INPUT_FIELD_DESCRIPTION_MAX_CHARS,
        subject_label=f"input class {class_name}",
    )
    check_descriptions(
        (d for d in descriptions if not _describes_own_field(d[0])),
        max_chars=TYPE_DESCRIPTION_MAX_CHARS,
        subject_label=f"input class {class_name}",
    )


def check_input(
    input_schema: type[Input] | None, given_input: Input | None, *, owner_label: str
) -> None:
    if input_schema is None:
        if given_input is not None:
            raise ValueError(f"{owner_label} takes no input, but was given one")
        return
    if given_input is None:
        raise ValueError(f"{owner_label} needs an input, but was given none")
    if not isinstance(given_input, input_schema):
        raise ValueError(  # noqa: TRY004
            f"{owner_label} was given an input of another class than its input schema"
        )


class InputComputationDefinition(TransitionDefinition[Input]):
    """Builds the input of an edge's target from the node the edge leaves, the source:
    `func` returns an instance of the target's input schema. It runs once, as the
    conversation takes the edge, on the source's own state, context, input and tool
    calls, and its parameters say what an unset arg means to it
    (`TransitionDefinition`). A state or tool-call arg is guaranteed set when every way
    the source's completion can hold requires it, or every way the edge's condition can.

    If a required arg (`required_var_refs`) is unset at transition anyway, the
    transition fails with `InputConstructionError` without running `func`. The edge is
    not held back until the arg is set, as that would make the arg a condition of the
    edge that its `condition` does not show.

    If `func` raises, or returns anything but an instance of the target's input schema,
    the transition fails with `InputConstructionError`: a bug in the schema, which the
    model is never told of. The type checker cannot tell whether `func` builds the
    input of the edge it is wired to.
    """
