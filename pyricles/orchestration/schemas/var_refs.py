# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""What a computation reads of its node (`VarRefs`). Each procedure schema checks that
its state, input and tool reads are there (`ProcedureSchemaBase.check_var_refs`);
context reads are checked by the enclosing graph."""

from abc import abstractmethod
from enum import StrEnum
from typing import TYPE_CHECKING, Self, override

from pyricles.util.pydantic import DefaultBaseModel
from pyricles.util.undefined import is_undefined

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping


class VarSource(StrEnum):
    STATE = "STATE"
    CONTEXT = "CONTEXT"
    INPUT = "INPUT"
    TOOL_CALL = "TOOL_CALL"


class VarRef(DefaultBaseModel):
    """A reference to a value of a node: a field of its state, context or input, or
    the visit's latest successful call to one of its tools, named by the tool, as a
    `ToolCallRecord`."""

    name: str
    source: VarSource

    # Declared, as refs are kept in sets: pydantic makes a frozen model hashable only
    # at runtime, which the type checker does not see.
    @override
    def __hash__(self) -> int:
        return hash((self.source, self.name))


# Resolves a ref against a node: the value it names, `UNDEFINED` if a field is unset
# or a tool has not succeeded in the visit.
type VarResolver = Callable[[VarRef], object]


class VarRefs(tuple[VarRef, ...]):
    """Refs to values of a node, each once, in order of first occurrence. Combine
    with `|` and `&`: the inherited `+` and slicing return a plain tuple, duplicates
    kept."""

    __slots__ = ()

    def __new__(cls, refs: Iterable[VarRef] = (), /) -> Self:
        return super().__new__(cls, dict.fromkeys(refs))

    @classmethod
    def of(cls, source: VarSource, names: Iterable[str]) -> Self:
        return cls(VarRef(name=name, source=source) for name in names)

    def get_names(self, source: VarSource) -> tuple[str, ...]:
        return tuple(ref.name for ref in self if ref.source is source)

    def __or__(self, other: VarRefs) -> VarRefs:
        return VarRefs((*self, *other))

    def __and__(self, other: VarRefs) -> VarRefs:
        return VarRefs(ref for ref in self if ref in other)


# Adds to refs what is set whenever they are: the args that the computed fields among
# them require, in a task's or a graph's state.
type VarRefsExpander = Callable[[VarRefs], VarRefs]


class Computation(DefaultBaseModel):
    """What is computed from a node's values: a condition or a function definition."""

    @property
    @abstractmethod
    def var_refs(self) -> VarRefs:
        """What it reads of its node."""

    @property
    @abstractmethod
    def required_var_refs(self) -> VarRefs:
        """The refs in `var_refs` that must be set for a function to run, or for a
        condition to hold or its check to be called."""

    def get_unset_required_var_ref_names(
        self, kwargs: Mapping[str, object]
    ) -> list[str]:
        """The reads it requires that are unset among `kwargs`, its reads resolved by
        name."""
        return [
            ref.name for ref in self.required_var_refs if is_undefined(kwargs[ref.name])
        ]

    def iter_context_var_reads(self, subject_label: str) -> Iterator[ContextVarRead]:
        """Its read of each context field; `subject_label` names it or its owner."""
        required_field_names = self.required_var_refs.get_names(VarSource.CONTEXT)
        for name in self.var_refs.get_names(VarSource.CONTEXT):
            yield ContextVarRead(
                field_name=name,
                subject_label=subject_label,
                is_required=name in required_field_names,
            )


class ContextVarRead(DefaultBaseModel):
    """One computation's read of the context field `field_name`. `subject_label` names
    the computation or its owner (a node, an edge) in error messages. A required read
    must be promoted on every path to its node; one whose function accepts it unset
    (`Undefinable[...]`) needs promoting on at least one forward path."""

    field_name: str
    subject_label: str
    is_required: bool
