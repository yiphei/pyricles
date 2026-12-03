# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

from abc import abstractmethod
from typing import TYPE_CHECKING, ClassVar

from pyricles.orchestration.schemas.field import is_hidden_field
from pyricles.util.json_schema import JsonFormSchema, prune_properties
from pyricles.util.pydantic import DefaultBaseModel
from pyricles.util.types import JsonValue

if TYPE_CHECKING:
    from collections.abc import Set as AbstractSet

    from pydantic.fields import ComputedFieldInfo, FieldInfo

    from pyricles.util.types import JsonObject


class _PromptFieldsJsonSchema(JsonFormSchema):
    """`JsonFormSchema` without `readOnly`, which pydantic sets on a computed field:
    the model writes none of the record's fields, so the mark would only single out
    the computed ones."""

    stripped_keywords: ClassVar[frozenset[str]] = JsonFormSchema.stripped_keywords | {
        "readOnly"
    }


class PromptFields(DefaultBaseModel):
    """A frozen record the prompt shows as data and as a JSON schema. Hidden fields are
    left out of both, and if the record's holder selects fields for a visit
    (`ShownFieldsDefinition`), only the selected ones of the rest are shown."""

    @classmethod
    def get_field_infos(cls) -> dict[str, FieldInfo | ComputedFieldInfo]:
        return {**cls.model_fields, **cls.model_computed_fields}

    @classmethod
    def get_field_names(cls) -> tuple[str, ...]:
        return tuple(cls.get_field_infos())

    @classmethod
    def get_hidden_field_names(cls) -> frozenset[str]:
        return frozenset(
            name for name, f in cls.get_field_infos().items() if is_hidden_field(f)
        )

    @abstractmethod
    def get_value(self, name: str) -> object:
        """The field's value, non-computed or computed, hidden or not. Each subclass
        decides what happens for a name the record does not hold."""

    def get_values(self) -> dict[str, object]:
        """Every field, hidden ones included, by name."""
        return {name: self.get_value(name) for name in type(self).get_field_names()}

    @classmethod
    def get_shown_field_names(
        cls, selected_field_names: AbstractSet[str] | None = None
    ) -> frozenset[str]:
        """The fields the model is shown: every one but the hidden, and of those only
        `selected_field_names`, if given. A selected name the record does not hold
        shows nothing."""
        shown_field_names = frozenset(cls.get_field_names()) - (
            cls.get_hidden_field_names()
        )
        if selected_field_names is None:
            return shown_field_names
        return shown_field_names & selected_field_names

    @classmethod
    def has_shown_fields(
        cls, selected_field_names: AbstractSet[str] | None = None
    ) -> bool:
        return bool(cls.get_shown_field_names(selected_field_names))

    def dump_data(
        self, selected_field_names: AbstractSet[str] | None = None
    ) -> JsonObject:
        """The fields the model is shown (`get_shown_field_names`)."""
        return self.model_dump(
            mode="json", include=set(self.get_shown_field_names(selected_field_names))
        )

    @classmethod
    def build_json_schema(
        cls, selected_field_names: AbstractSet[str] | None = None
    ) -> JsonObject:
        """The JSON schema of the fields the model is shown, which describes
        `dump_data` of the same selection.

        Raises `PydanticUserError` if a field's type may not be shown as JSON
        (`JsonFormSchema`).
        """
        # Serialization mode, as only the schema of a dump has the computed fields,
        # those of a model nested in a field included. Not by alias: the dump names
        # every field, nested ones included, by its own name. Pydantic leaves the
        # hidden fields out, and the definitions only they use.
        schema = dict[str, JsonValue](
            cls.model_json_schema(
                by_alias=False,
                schema_generator=_PromptFieldsJsonSchema,
                mode="serialization",
            )
        )
        # The class's docstring: written for whoever reads the code, not the model.
        _ = schema.pop("description", None)
        if selected_field_names is None:
            return schema
        return prune_properties(schema, cls.get_shown_field_names(selected_field_names))
