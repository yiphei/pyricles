# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""Schema fields, and the pydantic models built from them.

A field's `json_schema_extra` holds its `FieldMarks`. Pydantic leaves a hidden field,
one the model never sees, out of the JSON schema, and code that reads the mark
(`is_hidden_field`) leaves it out of the dumped data. The mark goes on the field, not in
its type: inside a type, pydantic would drop the field, or part of it, from the schema
but not from the data, or miss the mark entirely. `holds_hidden_mark` finds such a
misplaced mark so the schemas can refuse it.
"""

from dataclasses import fields as dataclass_fields
from dataclasses import is_dataclass
from typing import (
    TYPE_CHECKING,
    Annotated,
    Generic,
    Literal,
    Protocol,
    Self,
    TypeAliasType,
    TypeVar,
    cast,
    get_args,
    get_origin,
    get_type_hints,
    is_typeddict,
)

from pydantic import BaseModel, Field, create_model, model_validator
from pydantic.fields import ComputedFieldInfo, FieldInfo
from pydantic_core import PydanticOmit, PydanticUndefined

from pyricles.util.json_schema import PromptJsonSchema
from pyricles.util.long_text import LimitedString
from pyricles.util.pydantic import DefaultBaseModel, LaxDefaultBaseModel

if TYPE_CHECKING:
    from collections.abc import Container, Iterable, Mapping

    from pydantic.config import JsonDict
    from typing_extensions import TypeForm

    from pyricles.util.types import JsonObject

    class _CreateModel(Protocol):
        def __call__[M: BaseModel](
            self,
            model_name: str,
            /,
            *,
            __base__: type[M],
            **field_definitions: tuple[object, FieldInfo],
        ) -> type[M]: ...


class FieldMarks(DefaultBaseModel):
    """A field's `json_schema_extra`. Pydantic calls it with the field's JSON schema,
    which it marks `readOnly`, or omits for a hidden field, as `SkipJsonSchema` does.
    Pydantic keeps the instance on the field's info, where the readers find the marks.
    A `json_schema_extra` dict on the field's type is lost, as pydantic does not merge
    a dict with a callable."""

    is_hidden: bool = False
    is_read_only: bool = False

    @model_validator(mode="after")
    def _check_not_hidden_and_read_only(self) -> Self:
        if self.is_hidden and self.is_read_only:
            raise ValueError("A hidden field has no schema to mark readOnly")
        return self

    def __call__(self, schema: JsonDict) -> None:
        if self.is_hidden:
            raise PydanticOmit
        if self.is_read_only:
            schema["readOnly"] = True


def is_hidden_field(field: FieldInfo | ComputedFieldInfo) -> bool:
    json_schema_extra = field.json_schema_extra
    return isinstance(json_schema_extra, FieldMarks) and json_schema_extra.is_hidden


def holds_hidden_mark(
    type_: object, seen_type_ids: frozenset[int] = frozenset()
) -> bool:
    """Whether a hidden mark is anywhere in `type_`, at any depth."""
    # An alias or a model may name itself (`pydantic.JsonValue`, a tree).
    if id(type_) in seen_type_ids:
        return False
    seen_type_ids |= {id(type_)}
    if isinstance(type_, TypeAliasType):
        return holds_hidden_mark(cast("object", type_.__value__), seen_type_ids)
    if isinstance(type_, type):
        # Declared, as `isinstance` leaves the class partly unknown to the type
        # checker.
        cls: type[object] = type_
        if issubclass(cls, BaseModel):
            return any(
                is_hidden_field(f) or field_type_holds_hidden_mark(f, seen_type_ids)
                for f in cls.model_fields.values()
            ) or any(
                is_hidden_field(f)
                or holds_hidden_mark(cast("object", f.return_type), seen_type_ids)
                for f in cls.model_computed_fields.values()
            )
        if is_dataclass(cls) or is_typeddict(cls):
            # A dataclass field's `Field(...)` is its default; a `TypedDict`'s is in
            # its annotation, as a model's is merged into its info.
            hints = cast(
                "Mapping[str, object]", get_type_hints(cls, include_extras=True)
            )
            return any(
                isinstance(f.default, FieldInfo) and is_hidden_field(f.default)
                for f in (dataclass_fields(cls) if is_dataclass(cls) else ())
            ) or any(holds_hidden_mark(hint, seen_type_ids) for hint in hints.values())
    origin = get_origin(type_)
    args = cast("tuple[object, ...]", get_args(type_))
    if origin is Annotated:
        inner, *extras = args
        return any(
            isinstance(extra, FieldMarks)
            or (isinstance(extra, FieldInfo) and is_hidden_field(extra))
            for extra in extras
        ) or holds_hidden_mark(inner, seen_type_ids)
    return (
        isinstance(origin, TypeAliasType) and holds_hidden_mark(origin, seen_type_ids)
    ) or any(holds_hidden_mark(arg, seen_type_ids) for arg in args)


def field_type_holds_hidden_mark(
    field: FieldInfo, seen_type_ids: frozenset[int] = frozenset()
) -> bool:
    """`holds_hidden_mark` for a model field's declared type: pydantic strips a
    top-level `Annotated` into the field's `metadata`, where a bare mark then sits."""
    metadata: list[object] = field.metadata
    return any(isinstance(item, FieldMarks) for item in metadata) or (
        holds_hidden_mark(field.annotation, seen_type_ids)
    )


# Covariant: the model is frozen, so a field of a narrower type stands in wherever one
# of a wider type is expected. `object` by default, so that the bare class, as an
# annotation, takes a field of any type.
FieldT_co = TypeVar("FieldT_co", covariant=True, default=object)


type FieldDescriptionMaxChars = Literal[400]


class SchemaField(DefaultBaseModel, Generic[FieldT_co]):  # noqa: UP046, RUF100
    """A field of type `FieldT_co`, given as the type argument and nowhere else:
    `SchemaField[int](name=..., description=...)`. One built without it is refused.

    A model that holds fields annotates them with the bare class
    (`tuple[SchemaField, ...]`): under a parametrized annotation pydantic rebuilds
    each field as that form, and its type is lost.
    """

    name: str
    description: LimitedString[FieldDescriptionMaxChars]

    @model_validator(mode="after")
    def _check_type_given(self) -> Self:
        metadata = type(self).__pydantic_generic_metadata__
        # A type variable left anywhere in the type is one a generic helper passed on
        # unsolved, which counts as no type either.
        if not metadata["args"] or metadata["parameters"]:
            origin = metadata["origin"] or type(self)
            raise ValueError(
                f"Field {self.name!r} needs its type, as a type argument: "
                f"{origin.__name__}[...](...)"
            )
        return self

    @property
    def type_annotation(self) -> TypeForm[object]:
        type_args: tuple[TypeForm[object], ...] = type(
            self
        ).__pydantic_generic_metadata__["args"]
        (type_annotation,) = type_args
        return type_annotation


def build_field_info(
    description: str | None,
    *,
    default: object = PydanticUndefined,
    is_read_only: bool = False,
    is_hidden: bool = False,
) -> FieldInfo:
    # An unmarked field gets no callable, leaving its schema to pydantic.
    json_schema_extra = (
        FieldMarks(is_hidden=is_hidden, is_read_only=is_read_only)
        if is_hidden or is_read_only
        else None
    )
    # `Field` is typed to return its default's type; at runtime it is a `FieldInfo`.
    if description is None:
        # Not `description=None`: that would erase one an `Annotated` type carries.
        return cast(
            "FieldInfo", Field(default=default, json_schema_extra=json_schema_extra)
        )
    return cast(
        "FieldInfo",
        Field(
            default=default,
            description=description,
            json_schema_extra=json_schema_extra,
        ),
    )


def create_field_model[M: BaseModel](
    base: type[M], name: str, field_definitions: Mapping[str, tuple[object, FieldInfo]]
) -> type[M]:
    # `create_model`'s own overloads reject an unpacked mapping, as its keyword-only
    # parameters would each swallow one of the entries.
    typed_create_model = cast("_CreateModel", create_model)
    return typed_create_model(name, __base__=base, **field_definitions)


def build_required_model[M: BaseModel = LaxDefaultBaseModel](
    name: str,
    fields: Iterable[SchemaField],
    *,
    base: type[M] = LaxDefaultBaseModel,
    with_descriptions: bool = True,
    read_only_names: Container[str] = (),
    hidden_names: Container[str] = (),
) -> type[M]:
    """A subclass of `base` with the fields as required values (no `UNDEFINED`)."""
    return create_field_model(
        base,
        name,
        {
            f.name: (
                f.type_annotation,
                build_field_info(
                    f.description if with_descriptions else None,
                    is_read_only=f.name in read_only_names,
                    is_hidden=f.name in hidden_names,
                ),
            )
            for f in fields
        },
    )


def build_fields_json_schema(
    fields: Iterable[SchemaField],
    *,
    with_descriptions: bool = True,
    read_only_names: Container[str] = (),
) -> JsonObject:
    """The model-facing JSON schema of some fields. `with_descriptions` governs the
    fields' own descriptions; those of the types they reference stay."""
    return build_required_model(
        "State",
        fields,
        with_descriptions=with_descriptions,
        read_only_names=read_only_names,
    ).model_json_schema(schema_generator=PromptJsonSchema)
