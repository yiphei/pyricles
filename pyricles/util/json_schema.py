# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""JSON schemas as the model sees them: pydantic's, without `title` and `default`.

A title only repeats a name the schema already has (its `$defs` key, or the prompt
section it sits in). Dropping defaults is a trade-off: the model no longer sees the
value an omitted field takes, but it may still omit the field, and validation fills
the default in.
"""

from typing import TYPE_CHECKING, ClassVar, Final, override

from pydantic.json_schema import GenerateJsonSchema, JsonRef, JsonSchemaMode

from pyricles.util.long_text import LongText, get_docstring_chars
from pyricles.util.types import is_json_object

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Set as AbstractSet

    from pydantic._internal._core_utils import CoreSchemaOrField
    from pydantic.json_schema import JsonSchemaValue
    from pydantic_core import CoreSchema, core_schema

    from pyricles.util.types import JsonObject, JsonValue

TITLE_AND_DEFAULT_KEYWORDS: Final = frozenset({"title", "default"})

# Only these keywords hold schemas; every other value (`enum`, `const`, `examples`,
# `discriminator`, custom keys) is data and is copied as is. Missing a keyword here
# leaves a stripped keyword in place, whereas walking a data keyword would strip its
# data.
_SCHEMA_MAP_KEYWORDS: Final = frozenset(
    {"properties", "patternProperties", "$defs", "dependentSchemas"}
)
_SUBSCHEMA_KEYWORDS: Final = frozenset(
    {
        "items",
        "additionalProperties",
        "propertyNames",
        "contains",
        "not",
        "if",
        "then",
        "else",
    }
)
_SCHEMA_LIST_KEYWORDS: Final = frozenset({"prefixItems", "anyOf", "allOf", "oneOf"})


def strip_keywords(
    schema: JsonObject, keywords: AbstractSet[str]
) -> dict[str, JsonValue]:
    """The schema without the `keywords`, at every level. Names (a property called
    `title`) are kept."""
    return {
        key: _strip_under(key, value, keywords)
        for key, value in schema.items()
        if key not in keywords
    }


def _strip_under(key: str, value: JsonValue, keywords: AbstractSet[str]) -> JsonValue:
    if key in _SCHEMA_MAP_KEYWORDS and is_json_object(value):
        return {name: _strip_schema(schema, keywords) for name, schema in value.items()}
    if key in _SUBSCHEMA_KEYWORDS:
        return _strip_schema(value, keywords)
    if key in _SCHEMA_LIST_KEYWORDS and isinstance(value, list):
        return [_strip_schema(member, keywords) for member in value]
    return value


def _strip_schema(value: JsonValue, keywords: AbstractSet[str]) -> JsonValue:
    # A schema can also be a boolean (`additionalProperties: false`).
    return strip_keywords(value, keywords) if is_json_object(value) else value


_DEFS_REF_PREFIX: Final = "#/$defs/"


def prune_properties(
    schema: JsonObject, kept_property_names: AbstractSet[str]
) -> dict[str, JsonValue]:
    """The object schema with only the properties `kept_property_names`, required or
    not, and without the `$defs` that only the others referenced, directly or through
    another definition. Keys keep their order."""
    pruned = dict(schema)
    if is_json_object(properties := schema.get("properties")):
        pruned["properties"] = {
            name: member
            for name, member in properties.items()
            if name in kept_property_names
        }
    if isinstance(required := schema.get("required"), list):
        pruned["required"] = [name for name in required if name in kept_property_names]
    if is_json_object(definitions := pruned.pop("$defs", None)):
        referenced_definition_names: set[str] = set()
        pending_schemas: list[JsonObject] = [pruned]
        while pending_schemas:
            for definition_name in _iter_referenced_definition_names(
                pending_schemas.pop()
            ):
                definition = definitions.get(definition_name)
                if definition_name not in referenced_definition_names and (
                    is_json_object(definition)
                ):
                    referenced_definition_names.add(definition_name)
                    pending_schemas.append(definition)
        if referenced_definition_names:
            # Among the first keys, where pydantic puts it.
            pruned = {
                "$defs": {
                    definition_name: definition
                    for definition_name, definition in definitions.items()
                    if definition_name in referenced_definition_names
                },
                **pruned,
            }
    return pruned


def _iter_referenced_definition_names(schema: JsonObject) -> Iterator[str]:
    """The `$defs` names `schema` refers to, at any depth."""
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref.startswith(_DEFS_REF_PREFIX):
        yield ref.removeprefix(_DEFS_REF_PREFIX)
    for _, member in _iter_subschemas(schema):
        if is_json_object(member):
            yield from _iter_referenced_definition_names(member)


def _iter_subschemas(
    schema: JsonObject,
) -> Iterator[tuple[tuple[str, ...], JsonValue]]:
    """The schemas held directly in `schema`, each with its path from it."""
    for key, value in schema.items():
        if key in _SCHEMA_MAP_KEYWORDS and is_json_object(value):
            for name, member in value.items():
                yield (key, name), member
        elif key in _SUBSCHEMA_KEYWORDS:
            yield (key,), value
        elif key in _SCHEMA_LIST_KEYWORDS and isinstance(value, list):
            for index, member in enumerate(value):
                yield (key, str(index)), member


def iter_schema_descriptions(
    schema: JsonObject, path: tuple[str, ...] = ()
) -> Iterator[tuple[tuple[str, ...], str]]:
    """Every `description` keyword of the schema, at any depth, each with the path of
    the schema that holds it. A property named `description` is a name, not the
    keyword, and data (`enum`, `examples`) is not walked."""
    if isinstance(description := schema.get("description"), str):
        yield path, description
    for member_path, member in _iter_subschemas(schema):
        if is_json_object(member):
            yield from iter_schema_descriptions(member, (*path, *member_path))


class PromptJsonSchema(GenerateJsonSchema):
    """Pydantic's JSON schema, without its `stripped_keywords`. The description of a
    class whose docstring states its own length (`long_docstring`) is a `LongText`
    with that length."""

    stripped_keywords: ClassVar[frozenset[str]] = TITLE_AND_DEFAULT_KEYWORDS

    @override
    def generate_inner(self, schema: CoreSchemaOrField) -> JsonSchemaValue:
        json_schema = super().generate_inner(schema)
        cls = schema.get("cls")
        if not isinstance(cls, type) or (chars := get_docstring_chars(cls)) is None:
            return json_schema
        # Once the class is a definition, its schema is the one `$ref` names.
        ref = json_schema.get("$ref")
        class_schema = (
            self.get_schema_from_definitions(JsonRef(ref))
            if isinstance(ref, str)
            else json_schema
        )
        if class_schema is not None and isinstance(
            description := class_schema.get("description"), str
        ):
            class_schema["description"] = LongText(description, chars=chars)
        return json_schema

    @override
    def generate(
        self, schema: CoreSchema, mode: JsonSchemaMode = "validation"
    ) -> JsonSchemaValue:
        return strip_keywords(super().generate(schema, mode), self.stripped_keywords)


class JsonFormSchema(PromptJsonSchema):
    """`PromptJsonSchema` that refuses a type whose values cannot be shown as JSON on
    every dump: one that takes any value (`Any`, `object`) or is iterated lazily
    (`Iterable`). Use `pydantic.JsonValue` for free-form data, and `Sequence` or
    `list` for a series."""

    @override
    def any_schema(self, schema: core_schema.AnySchema) -> JsonSchemaValue:
        return self.handle_invalid_for_json_schema(
            schema, "a type that takes any value"
        )

    @override
    def generator_schema(self, schema: core_schema.GeneratorSchema) -> JsonSchemaValue:
        # Pydantic keeps such a value, a list included, as a one-shot iterator: the
        # first dump would empty it, and every later one show nothing.
        return self.handle_invalid_for_json_schema(
            schema, "a type that is iterated lazily"
        )

    @override
    def json_or_python_schema(
        self, schema: core_schema.JsonOrPythonSchema
    ) -> JsonSchemaValue:
        # The values are Python objects, never JSON text: where the JSON branch takes
        # anything (`JsonValue`), the Python branch says what is let in.
        if schema["json_schema"]["type"] == "any":
            return self.generate_inner(schema["python_schema"])
        return super().json_or_python_schema(schema)
