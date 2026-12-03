# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from typing import TYPE_CHECKING, Generic, Self, TypeVar, cast, override

from pydantic import PrivateAttr, model_validator

from pyricles.orchestration.schemas.var_refs import (
    Computation,
    VarRef,
    VarRefs,
    VarSource,
)
from pyricles.util.signature import (
    check_takes_exactly_kwargs,
    get_expected_arg_names,
    get_undefinable_arg_names,
)
from pyricles.util.undefined import is_defined_type

if TYPE_CHECKING:
    from pyricles.orchestration.schemas.input_schema import Input

# Covariant: the model is frozen and `T` is only ever produced (as `func`'s return), so
# a definition returning a narrower type stands in wherever a wider one is expected.
T_co = TypeVar("T_co", covariant=True, default=object)


class FunctionDefinition(Computation, Generic[T_co]):  # noqa: UP046, RUF100
    """A function of source-tagged args, which it receives by name as keyword
    arguments: each of its parameters must take one of them by name, be `**kwargs`, or
    be bound by keyword in a `functools.partial`. It may take no args at all, unless
    its subclass refuses that.

    An arg whose parameter is annotated `Undefinable[...]` may reach `func` unset, as
    `UNDEFINED`; the others are its required reads (`required_var_refs`). `Undefinable`
    must be imported at runtime, since the annotation is read when the definition is
    built; one imported for type checking only is refused. It must also appear by
    name: an alias imported for type checking only, whose name does not mention
    `Undefinable`, silently makes the arg required.
    """

    # Distinct by name across sources, as `func` takes them by name: a state field and
    # an input field read together must be named differently.
    args: tuple[VarRef, ...]
    func: Callable[..., T_co]
    _undefinable_arg_names: frozenset[str] = PrivateAttr()

    @model_validator(mode="after")
    def _check_func(self) -> Self:
        self._check_arg_sources()
        arg_names = [arg.name for arg in self.args]
        check_takes_exactly_kwargs(self.func, arg_names, name_kind="arg")
        self._undefinable_arg_names = get_undefinable_arg_names(
            self.func, arg_names, name_kind="arg"
        )
        return self

    def _check_arg_sources(self) -> None:
        """Raise `ValueError` if the args' sources do not suit the definition; any mix
        does unless a subclass says otherwise."""

    @property
    @override
    def var_refs(self) -> VarRefs:
        """Not cached: pydantic rebuilds a definition held under a parametrized
        annotation from its fields, which would refuse a cached value as an extra
        field."""
        return VarRefs(self.args)

    @property
    @override
    def required_var_refs(self) -> VarRefs:
        """The args `func` needs set to run: those whose parameter does not admit
        `Undefined`."""
        return VarRefs(
            arg for arg in self.args if arg.name not in self._undefinable_arg_names
        )


class StrictArgsFunctionDefinition(FunctionDefinition[T_co], Generic[T_co]):  # noqa: UP046, RUF100
    """A function run on a node whatever is set by then, so each parameter says what
    an unset arg means to it (`check_arg_claims`):

    - `Undefinable[...]`: `func` takes it unset, as `UNDEFINED`. A context arg need
      only be promoted on one forward path to the node.
    - bare: `func` requires it, and the schema settles that it is set: a state or
      tool-call arg must be guaranteed set whenever the function runs (what the owner
      says is guaranteed), a field of the node's input whose type does not admit
      `Undefined` is never unset, and a field of its context must be proven set there
      by the root graph (`bare_context_arg_names`,
      `ContextAnalysis.is_guaranteed_at`).
    - `Expected[...]`: `func` requires it, and the author claims it is set whenever
      the function runs, where nothing settles that: a field of the node's context
      that is promoted on every path to the node but not proven set, or a field of
      its input that admits `Undefined`. It is refused on an arg the schema settles,
      as a bare parameter is on one it does not.

    Unlike a state arg, whether a context arg is settled depends on the site: a field
    can be proven set at one node and not at another. A function shared by two sites
    that differ on this, directly or through a subgraph built at both, must take the
    arg as `Undefinable[...]`, the only form both accept, or be split.
    """

    _expected_arg_names: frozenset[str] = PrivateAttr()

    @model_validator(mode="after")
    def _read_expected_arg_names(self) -> Self:
        self._expected_arg_names = get_expected_arg_names(
            self.func, [arg.name for arg in self.args], name_kind="arg"
        )
        return self

    @property
    def bare_context_arg_names(self) -> tuple[str, ...]:
        """The context args `func` requires bare: the root graph must prove each set
        wherever the function runs."""
        return tuple(
            name
            for name in self.required_var_refs.get_names(VarSource.CONTEXT)
            if name not in self._expected_arg_names
        )

    @property
    def expected_context_arg_names(self) -> tuple[str, ...]:
        """The context args `func` takes as `Expected[...]`: the author's claim, which
        the root graph refuses wherever it proves the field set."""
        return tuple(
            name
            for name in self.var_refs.get_names(VarSource.CONTEXT)
            if name in self._expected_arg_names
        )

    def check_arg_claims(
        self,
        *,
        computation_label: str,
        input_schema: type[Input] | None,
        guaranteed_var_refs: VarRefs,
    ) -> None:
        """Raise `ValueError` unless each arg the function requires is settled as the
        schema is built, or claimed (see the class); a context arg taken bare is
        left to the root graph, which alone can prove it set
        (`ContextAnalysis.check_context_claims`). `guaranteed_var_refs` is what is
        set of the node whenever the function runs."""
        required_arg_refs = self.required_var_refs
        if contradictory_arg_names := [
            ref.name
            for ref in self.args
            if ref.name in self._expected_arg_names and ref not in required_arg_refs
        ]:
            raise ValueError(
                f"{computation_label} takes {contradictory_arg_names} as both "
                "`Expected[...]` and `Undefinable[...]`: it either claims the arg set "
                "or takes it unset"
            )
        settled_arg_refs = [
            ref
            for ref in required_arg_refs
            if ref.source in (VarSource.STATE, VarSource.TOOL_CALL)
            or is_never_unset(ref, input_schema)
        ]
        if redundantly_expected_arg_names := [
            ref.name for ref in settled_arg_refs if ref.name in self._expected_arg_names
        ]:
            raise ValueError(
                f"{computation_label} takes {redundantly_expected_arg_names} as "
                "`Expected[...]`, but each is settled as the schema is built: a field "
                "of its node's state or a call of its tools, which must be "
                "guaranteed set, or a field of its input that is never unset. Take it "
                "bare"
            )
        if unclaimed_arg_names := [
            ref.name
            for ref in required_arg_refs
            if ref not in settled_arg_refs
            and ref.source is not VarSource.CONTEXT
            and ref.name not in self._expected_arg_names
        ]:
            raise ValueError(
                f"{computation_label} must take {unclaimed_arg_names} as "
                "`Undefinable[...]`, to take it unset, or as `Expected[...]`, to claim "
                "it is set: nothing here settles that a field of its node's input "
                "that admits `Undefined` is set"
            )
        if unguaranteed_arg_names := [
            ref.name
            for ref in settled_arg_refs
            if ref.source is not VarSource.INPUT and ref not in guaranteed_var_refs
        ]:
            raise ValueError(
                f"{computation_label} requires {unguaranteed_arg_names} of its "
                "node's state or tool calls, but nothing guarantees them set when it "
                f"runs (see `{type(self).__name__}`), or take it as `Undefinable[...]`"
            )


class TransitionDefinition(StrictArgsFunctionDefinition[T_co], Generic[T_co]):  # noqa: UP046, RUF100
    """A function run once on the source node as it transitions, whatever is set by
    then: an edge's input computation (`InputComputationDefinition`) or a node's
    promotion (`PromotionDefinition`). It reads the source's state, context, input and
    tool calls, each tool as the visit's latest successful call. A state or tool-call
    arg taken bare is guaranteed set if the source's completion or conditions require
    it, or require a computed field whose computation requires it.

    Its args may be of any mix of sources, or none: it runs at transition, not on state
    updates and tool calls, so even a function of the context alone, or of nothing,
    gets to run.
    """


def is_never_unset(ref: VarRef, input_schema: type[Input] | None) -> bool:
    """Whether `ref` is a field of `input_schema` whose type does not admit
    `Undefined`."""
    if ref.source is not VarSource.INPUT or input_schema is None:
        return False
    field_info = input_schema.model_fields.get(ref.name)
    field_type = cast(
        "object",
        input_schema.model_computed_fields[ref.name].return_type
        if field_info is None
        else field_info.annotation,
    )
    return is_defined_type(field_type)
