# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""Which fields of a node's input, or of its context, the model is shown in a visit
(`ShownFieldsDefinition`). The input's is set on the task
(`TaskSchema.shown_input_fields_def`), the context's on the node
(`NodeSchema.shown_context_fields_def`).

It narrows only what the prompt shows: a field it leaves out is read like any other by
the node's conditions and the functions run on it. A hidden field
(`FieldMarks(is_hidden=True)`) is never shown, so the function may not name one.
"""

from annotationlib import ForwardRef
from typing import (
    TYPE_CHECKING,
    Literal,
    LiteralString,
    Self,
    TypeAliasType,
    cast,
    get_args,
    get_origin,
    override,
)

from pydantic import PrivateAttr, model_validator

from pyricles.orchestration.schemas.function_definition import (
    StrictArgsFunctionDefinition,
)
from pyricles.orchestration.schemas.var_refs import VarRef, VarSource
from pyricles.util.signature import get_return_annotation

if TYPE_CHECKING:
    from collections.abc import Iterator


class ShownFieldsDefinition(StrictArgsFunctionDefinition[frozenset[LiteralString]]):
    """Says which fields the model is shown: `func` returns their names.

    Its return annotation names the fields it may return, as string literals:
    `frozenset[Literal["a", "b"]]`, imported at runtime. The schema holding the
    definition reads the names from the annotation, wherever they sit in it (across a
    union's members, behind a `type` alias), and checks each as it is built. What
    `func` returns is not checked again.

    It runs once, as its node is entered, and its result stands for the whole visit:
    it reads only the node's input and context, which do not change during a visit.
    Each parameter says what an unset arg means to it
    (`StrictArgsFunctionDefinition`). A required arg unset all the same, or a `func`
    that raises, is a bug in the schema (`ShownFieldsError`), which the model is never
    told of.
    """

    args: tuple[VarRef, ...] = ()
    _showable_field_names: frozenset[str] = PrivateAttr()

    @override
    def _check_arg_sources(self) -> None:
        if unsuited_arg_names := [
            arg.name
            for arg in self.args
            if arg.source not in (VarSource.INPUT, VarSource.CONTEXT)
        ]:
            raise ValueError(
                f"A shown-fields function reads only its node's input and context, "
                f"which never change in a visit; got the args {unsuited_arg_names} of "
                "its state or tool calls"
            )

    @model_validator(mode="after")
    def _read_showable_field_names(self) -> Self:
        self._showable_field_names = frozenset(
            _iter_literal_names(get_return_annotation(self.func))
        )
        return self

    @property
    def showable_field_names(self) -> frozenset[str]:
        return self._showable_field_names


def _iter_literal_names(annotation: object) -> Iterator[str]:
    """The string literals `annotation` names, at any depth. Raises `ValueError` for a
    part that could not be resolved: a name imported for type checking only."""
    while isinstance(annotation, TypeAliasType):
        annotation = cast("object", annotation.__value__)
    if isinstance(annotation, ForwardRef | str):
        raise ValueError(  # noqa: TRY004
            "A shown-fields function's return annotation cannot be resolved: import "
            f"what it names at runtime; got {annotation!r}"
        )
    if get_origin(annotation) is Literal:
        # Strings: the type checker holds the return to `frozenset[LiteralString]`.
        names: tuple[str, ...] = get_args(annotation)
        yield from names
        return
    args: tuple[object, ...] = get_args(annotation)
    for arg in args:
        yield from _iter_literal_names(arg)
