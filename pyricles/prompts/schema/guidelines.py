# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""The building blocks of the `<guidelines>` section: the subsection and clause enum
bases, and the clauses a model may add.

The clause enums are plain `Enum`s, so clauses of two subsections never compare equal,
as `StrEnum` members with the same value would.

A model clause never rewords or removes a universal one. A subsection-edge clause is
dropped in a node without its subsection, and an anchored clause in a node that does
not render its reference clause.
"""

import inspect
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Mapping
from enum import Enum, StrEnum, auto
from typing import TYPE_CHECKING, Annotated, Final, Self, override

from pydantic import Field, StringConstraints, model_validator

from pyricles.llm.config import OpenRouterSlug
from pyricles.util.pydantic import DefaultBaseModel

if TYPE_CHECKING:
    from collections.abc import Sequence


class BaseEnumClause(Enum):
    pass


# One bullet's text: not empty, on one line, and starting with neither whitespace nor
# a bullet marker of its own; the section adds the marker.
type ClauseText = Annotated[str, StringConstraints(pattern=r"^[^\s-][^\n]*$")]


class InsertionPosition(StrEnum):
    BEFORE = auto()
    AFTER = auto()


# Filled as the subsection classes are defined.
_SUBSECTION_NAMES: Final[dict[type[BaseEnumClause], str]] = {}


def _check_has_subsection(clause_type: type[BaseEnumClause]) -> None:
    """Refuses a clause enum that no subsection has: a model clause that names it
    would never be rendered."""
    if clause_type not in _SUBSECTION_NAMES:
        raise ValueError(f"{clause_type.__name__} is no subsection's clause enum")


class GuidelineSubsection[ClauseT: BaseEnumClause](DefaultBaseModel, ABC):
    """A subsection of `<guidelines>`. Its fields are the facts of the node that it
    alone reads."""

    @classmethod
    @override
    def __pydantic_init_subclass__(cls, **kwargs: object) -> None:
        """Refuses a second subsection class for a clause enum: a model clause names
        its subsection by the enum, so each enum may belong to only one subsection."""
        super().__pydantic_init_subclass__(**kwargs)
        if inspect.isabstract(cls):
            return
        clause_type = cls.get_clause_type()
        if clause_type in _SUBSECTION_NAMES:
            raise TypeError(
                f"{cls.__name__} has the clause enum of"
                f" {_SUBSECTION_NAMES[clause_type]} ({clause_type.__name__}): a"
                " clause enum belongs to only one subsection"
            )
        _SUBSECTION_NAMES[clause_type] = cls.__name__

    @classmethod
    @abstractmethod
    def get_tag(cls) -> str:
        """The name of the tag the subsection is wrapped in."""

    @classmethod
    @abstractmethod
    def get_clause_type(cls) -> type[ClauseT]:
        """The enum of the subsection's clauses, in rendering order."""

    @abstractmethod
    def get_text(
        self, clause: ClauseT, *, has_task_boundary: bool, sets_state: bool
    ) -> str | None:
        """`clause`'s text in this node, without its bullet marker; `None` when the
        clause's condition does not hold. The keyword facts are the ones `Guidelines`
        holds for every subsection."""

    def render(
        self,
        *,
        has_task_boundary: bool,
        sets_state: bool,
        model_clauses: Sequence[ModelClause],
    ) -> str:
        def get_edge_texts(position: InsertionPosition) -> list[str]:
            return [
                model_clause.text
                for model_clause in model_clauses
                if isinstance(model_clause, SubsectionEdgeClause)
                and model_clause.clause_type is self.get_clause_type()
                and model_clause.position is position
            ]

        def get_anchored_texts(
            clause: ClauseT, position: InsertionPosition
        ) -> list[str]:
            return [
                model_clause.text
                for model_clause in model_clauses
                if isinstance(model_clause, AnchoredClause)
                and model_clause.reference is clause
                and model_clause.position is position
            ]

        texts = get_edge_texts(InsertionPosition.BEFORE)
        for clause in self.get_clause_type():
            text = self.get_text(
                clause, has_task_boundary=has_task_boundary, sets_state=sets_state
            )
            if text is not None:
                texts += [
                    *get_anchored_texts(clause, InsertionPosition.BEFORE),
                    text,
                    *get_anchored_texts(clause, InsertionPosition.AFTER),
                ]
        texts += get_edge_texts(InsertionPosition.AFTER)
        bullets = "".join(f"- {text}\n" for text in texts)
        return f"<{self.get_tag()}>\n{bullets}</{self.get_tag()}>\n"


class SubsectionEdgeClause(DefaultBaseModel):
    """A model clause placed first (`BEFORE`) or last (`AFTER`) in the subsection
    whose clauses are `clause_type`'s."""

    clause_type: type[BaseEnumClause]
    position: InsertionPosition
    text: ClauseText

    @model_validator(mode="after")
    def _reject_clause_type_without_subsection(self) -> Self:
        _check_has_subsection(self.clause_type)
        return self


class AnchoredClause(DefaultBaseModel):
    """A model clause placed right before or after a universal clause, in that
    clause's subsection."""

    reference: BaseEnumClause
    position: InsertionPosition
    text: ClauseText

    @model_validator(mode="after")
    def _reject_reference_without_subsection(self) -> Self:
        _check_has_subsection(type(self.reference))
        return self


type ModelClause = SubsectionEdgeClause | AnchoredClause


class ModelGuidelines(DefaultBaseModel):
    """One model's own clauses. A model without any has `None`, never an empty one of
    these."""

    # Subsection-edge clauses at the same edge are rendered in the order given.
    clauses: tuple[ModelClause, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _reject_shared_anchors(self) -> Self:
        anchor_counts = Counter(
            (model_clause.position, model_clause.reference)
            for model_clause in self.clauses
            if isinstance(model_clause, AnchoredClause)
        )
        if shared := [
            f"{position} {reference.name}"
            for (position, reference), count in anchor_counts.items()
            if count > 1
        ]:
            raise ValueError(
                f"several anchored clauses share a place ({', '.join(shared)}): merge"
                " the clauses at each place into one"
            )
        return self

    @model_validator(mode="after")
    def _reject_repeated_texts(self) -> Self:
        text_counts = Counter(model_clause.text for model_clause in self.clauses)
        if repeated := [text for text, count in text_counts.items() if count > 1]:
            raise ValueError(f"several clauses have the same text: {repeated}")
        return self


# Each model's own clauses, by its exact OpenRouter slug; a model with no row has none.
# At least one row: when no model has clauses, use `None`, not an empty mapping.
type ModelGuidelinesBySlug = Annotated[
    Mapping[OpenRouterSlug, ModelGuidelines], Field(min_length=1)
]
