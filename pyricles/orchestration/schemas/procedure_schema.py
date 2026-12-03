# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

from abc import abstractmethod
from typing import TYPE_CHECKING, Literal, Self

from pydantic import model_validator

from pyricles.orchestration.schemas.ids import IdMixin
from pyricles.orchestration.schemas.state_schema import StateSchemaBase
from pyricles.orchestration.schemas.var_refs import (
    VarRefs,
    VarSource,
)
from pyricles.util.long_text import LimitedString
from pyricles.util.pydantic import DefaultBaseModel

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from pyricles.orchestration.schemas.condition import EdgeCondition
    from pyricles.orchestration.schemas.input_schema import Input
    from pyricles.orchestration.schemas.var_refs import (
        Computation,
        ContextVarRead,
        VarRefsExpander,
    )

type ProcedureDescriptionMaxChars = Literal[200]


class ProcedureSchemaBase[StateSchemaT: StateSchemaBase](IdMixin, DefaultBaseModel):
    """What a task schema and a graph schema share. Their ids come from one counter
    for both kinds; `description` names one in the prompt's task map, `label` in error
    messages.

    Annotate a procedure as `TaskSchema | GraphSchema` rather than with this base,
    which lacks what a task stores and a graph derives (`input_schema`,
    `tool_names`)."""

    description: LimitedString[ProcedureDescriptionMaxChars]
    state_schema: StateSchemaT | None = None

    @property
    def label(self) -> str:
        return repr(self.description)

    @property
    def owner_label(self) -> str:
        """How error messages about a read name the procedure; they do not say which
        of its computations made the read."""
        return f"Node {self.label}"

    @property
    @abstractmethod
    def external_context_var_reads(self) -> tuple[ContextVarRead, ...]:
        """The context reads the procedure cannot meet itself: what the enclosing graph
        must promote, or require in turn."""

    @property
    @abstractmethod
    def has_completion_condition(self) -> bool:
        """Whether the procedure says itself when it is complete."""

    def _iter_computations(self) -> Iterator[Computation]:
        """Each computation of the procedure, in the order its reads are checked."""
        if self.state_schema is not None:
            yield from self.state_schema.get_definitions()

    @model_validator(mode="after")
    def _check_var_reads(self) -> Self:
        """A base validator, so it runs before each schema's own."""
        for computation in self._iter_computations():
            self.check_var_refs(computation, subject_label=self.owner_label)
        return self

    def get_own_context_var_reads(self) -> tuple[ContextVarRead, ...]:
        """The context reads of the procedure's own computations, one per field in
        order of first read: required if any computation requires it, since a read that
        takes it unset is met wherever a required one is (every node reached is
        reached on a forward path)."""
        var_read_by_field_name: dict[str, ContextVarRead] = {}
        for computation in self._iter_computations():
            for var_read in computation.iter_context_var_reads(self.owner_label):
                if (
                    var_read.field_name not in var_read_by_field_name
                    or var_read.is_required
                ):
                    var_read_by_field_name[var_read.field_name] = var_read
        return tuple(var_read_by_field_name.values())

    @abstractmethod
    def _get_input_schema(self) -> type[Input] | None:
        """The procedure's `input_schema`: a task's field but a graph's property, so the
        base cannot declare it."""

    def _check_state_var_refs(
        self, field_names: Sequence[str], *, subject_label: str
    ) -> None:
        if not field_names:
            return
        if self.state_schema is None:
            raise ValueError(
                f"{subject_label} reads state fields {list(field_names)}, but the "
                "node has no state"
            )
        if unknown := self.state_schema.find_unknown_field_names(field_names):
            raise ValueError(f"{subject_label} reads unknown state fields {unknown}")

    def check_var_refs(self, computation: Computation, *, subject_label: str) -> None:
        """Raise `ValueError` if `computation` reads a state field, input field or tool
        call the procedure does not have. The enclosing graph checks context reads
        (`GraphSchema`)."""
        var_refs = computation.var_refs
        self._check_state_var_refs(
            var_refs.get_names(VarSource.STATE), subject_label=subject_label
        )
        self._check_input_var_refs(
            var_refs.get_names(VarSource.INPUT), subject_label=subject_label
        )
        self._check_tool_call_var_refs(
            var_refs.get_names(VarSource.TOOL_CALL), subject_label=subject_label
        )

    def _check_input_var_refs(
        self, field_names: Sequence[str], *, subject_label: str
    ) -> None:
        if not field_names:
            return
        input_schema = self._get_input_schema()
        if input_schema is None:
            raise ValueError(
                f"{subject_label} reads input fields {list(field_names)}, but the "
                "node takes no input"
            )
        input_field_names = input_schema.get_field_names()
        if unknown := [name for name in field_names if name not in input_field_names]:
            raise ValueError(f"{subject_label} reads unknown input fields {unknown}")

    @abstractmethod
    def _check_tool_call_var_refs(
        self, tool_names: Sequence[str], *, subject_label: str
    ) -> None:
        """Raise `ValueError` if a computation may not read calls to `tool_names`."""

    @property
    def entry_var_ref_input_field_names(self) -> frozenset[str]:
        """The fields of the procedure's input its state reads as the procedure is
        entered, which the edge into it reads ahead, so that a computed field that
        raises fails before the graph changes."""
        if self.state_schema is None:
            return frozenset()
        return self.state_schema.var_ref_input_field_names

    def get_guaranteed_var_refs_at_transition(
        self, edge_condition: EdgeCondition | None
    ) -> VarRefs:
        """The procedure's var refs set whenever its node is left by an edge that
        holds on `edge_condition`, or, for `None`, whenever it is complete. Each field
        the condition requires brings the args its computation requires
        (`StateSchemaBase.expand_with_computation_args`)."""
        var_refs = self._get_completion_guaranteed_var_refs()
        if edge_condition is not None:
            var_refs |= edge_condition.get_guaranteed_var_refs_when_held(
                self._var_refs_expander
            )
        return var_refs

    @property
    def _var_refs_expander(self) -> VarRefsExpander | None:
        if self.state_schema is None:
            return None
        return self.state_schema.expand_with_computation_args

    @abstractmethod
    def _get_completion_guaranteed_var_refs(self) -> VarRefs:
        """The procedure's var refs set whenever it is complete."""
