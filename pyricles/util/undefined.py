# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

import functools
import operator
import re
from annotationlib import Format, ForwardRef, call_evaluate_function
from types import GenericAlias, UnionType
from typing import (
    TYPE_CHECKING,
    Annotated,
    ClassVar,
    Literal,
    NotRequired,
    Protocol,
    ReadOnly,
    Required,
    TypeAliasType,
    TypeIs,
    TypeVar,
    cast,
    get_args,
    get_origin,
    override,
)

from pydantic_core import core_schema

if TYPE_CHECKING:
    from collections.abc import Callable

    from pydantic import GetJsonSchemaHandler
    from pydantic.json_schema import JsonSchemaValue
    from pydantic_core.core_schema import CoreSchema


def _serialize_undefined_to_none(_value: object) -> None:
    return


# Sentinel class used until PEP 0661 is accepted
class Undefined:
    if TYPE_CHECKING:
        # For the type checker alone, and untrue: `Undefined` has `object`'s
        # `__sizeof__`. Saying it has none is what keeps it out of `Defined`, as no
        # type can be written that excludes another.
        __sizeof__: ClassVar[None]  # pyright: ignore[reportIncompatibleMethodOverride]

    def __bool__(self) -> Literal[False]:
        return False

    @override
    def __repr__(self) -> str:
        return "UNDEFINED"

    def __reduce__(self) -> str:
        return "UNDEFINED"

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source_type: object, handler: object
    ) -> CoreSchema:
        return core_schema.is_instance_schema(
            Undefined,
            serialization=core_schema.plain_serializer_function_ser_schema(
                _serialize_undefined_to_none,
                return_schema=core_schema.none_schema(),
                when_used="json",
            ),
        )

    @classmethod
    def __get_pydantic_json_schema__(
        cls, _core_schema: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        return handler(core_schema.none_schema())


_T = TypeVar("_T")
Undefinable = _T | Undefined
UNDEFINED = Undefined()


class Defined(Protocol):
    """Any type that does not admit `Undefined`: the bound of a type variable that
    must exclude it, such as a state field's. To the type checker, every type but
    `Undefined` has `object`'s `__sizeof__`, so a union holding it fails the bound
    too."""

    def __sizeof__(self) -> int: ...


class _ExpectedMarker:
    """What `Expected[...]` carries, for `is_expected_type` to find."""


# `Expected[T]` is `T` to the type checker. On a parameter, it claims the value is set
# whenever the function runs, though the schema does not guarantee it. See
# `StrictArgsFunctionDefinition` for where it is required and where it is refused.
Expected = Annotated[_T, _ExpectedMarker()]


def is_undefinable_type(field_type: object) -> bool:
    """Whether `field_type` admits `Undefined`: it is `Undefined` or a union holding
    it, seen through `Annotated`, the `TypedDict` key qualifiers and `type` aliases,
    generic ones included.

    An unresolved part (a `ForwardRef` or string, which `Format.FORWARDREF` leaves
    for a name imported only for type checking) counts as not admitting it. If its
    text names `Undefined` or `Undefinable`, there is no telling, so `ValueError`
    is raised."""
    if isinstance(field_type, ForwardRef | str):
        text = _get_unresolved_text(field_type)
        if "Undefin" in text:
            raise ValueError(
                f"Cannot tell whether {text!r} admits Undefined: import `Undefinable` "
                "at runtime and annotate with `Undefinable[...]`"
            )
        return False
    if field_type is Undefined:
        return True
    if (alias_value := _get_alias_value(field_type)) is not None:
        return is_undefinable_type(alias_value)
    origin = get_origin(field_type)
    args: tuple[object, ...] = get_args(field_type)
    if origin in (Annotated, Required, NotRequired, ReadOnly):
        return is_undefinable_type(args[0])
    if origin is UnionType:
        return any(is_undefinable_type(arg) for arg in args)
    return False


def is_defined_type(field_type: object) -> bool:
    return not is_undefinable_type(field_type)


def is_expected_type(field_type: object) -> bool:
    """Whether `field_type` is marked `Expected[...]`, seen through the `TypedDict`
    key qualifiers and `type` aliases, generic ones included.

    An unresolved part (see `is_undefinable_type`) counts as unmarked. If its text
    names `Expected`, there is no telling, so `ValueError` is raised."""
    if isinstance(field_type, ForwardRef | str):
        text = _get_unresolved_text(field_type)
        if re.search(r"\bExpected\b", text):
            raise ValueError(
                f"Cannot tell whether {text!r} is marked Expected: import `Expected` "
                "at runtime and annotate with `Expected[...]`"
            )
        return False
    if (alias_value := _get_alias_value(field_type)) is not None:
        return is_expected_type(alias_value)
    origin = get_origin(field_type)
    args: tuple[object, ...] = get_args(field_type)
    if origin is Annotated:
        return any(isinstance(arg, _ExpectedMarker) for arg in args[1:]) or (
            is_expected_type(args[0])
        )
    if origin in (Required, NotRequired, ReadOnly):
        return is_expected_type(args[0])
    return False


def _get_unresolved_text(field_type: ForwardRef | str) -> str:
    # The resolved string has the names the evaluation did resolve put back in,
    # where the raw argument holds placeholders for them.
    return field_type if isinstance(field_type, str) else field_type.__resolved_str__


def _get_alias_value(field_type: object) -> object | None:
    """The value of `field_type` if it is a `type` alias, with its arguments put in
    if it is a generic one applied; `None` if it is not an alias."""
    if isinstance(field_type, TypeAliasType):
        return call_evaluate_function(field_type.evaluate_value, Format.FORWARDREF)
    origin = get_origin(field_type)
    if not isinstance(origin, TypeAliasType):
        return None
    alias_value: object = call_evaluate_function(
        origin.evaluate_value, Format.FORWARDREF
    )
    # Only these kinds of value carry type parameters that the arguments can fill. Any
    # other is read as is, which can miss only an argument that admits `Undefined`.
    if not isinstance(alias_value, GenericAlias | UnionType):
        return alias_value
    parameters: tuple[object, ...] = alias_value.__parameters__
    if not parameters:
        return alias_value
    # The value may use only some of the alias's type parameters, in any order.
    arg_by_parameter: dict[object, object] = dict(
        zip(origin.__type_params__, get_args(field_type), strict=False)
    )
    return alias_value[tuple(arg_by_parameter.get(p, p) for p in parameters)]


def is_defined[T](value: T | Undefined) -> TypeIs[T]:
    return value is not UNDEFINED


def is_undefined(value: object) -> TypeIs[Undefined]:
    return value is UNDEFINED


def drop_undefined(field_type: object) -> object:
    """`field_type` without `Undefined`, if it is a union holding it: `Undefinable[int]`
    gives `int`, and `int | str | Undefined` gives `int | str`. Any other type,
    including an alias of `Undefinable[...]`, is returned as is."""
    if get_origin(field_type) is not UnionType:
        return field_type
    args: tuple[object, ...] = get_args(field_type)
    members = [arg for arg in args if arg is not Undefined]
    # Types join with `|` at runtime; the type checker types `or_` loosely.
    join = cast("Callable[[object, object], object]", operator.or_)
    return functools.reduce(join, members)
