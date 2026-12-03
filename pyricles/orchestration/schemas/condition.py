# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""Conditions that decide when a node is complete, which edge it takes and when an
automation fires. A condition reads fields of the node's state, input or context, or
the node's calls to a tool.

A field condition's `check` receives its fields' values as keyword arguments, by name,
so each of its parameters must take one of them by name, be `**kwargs`, or be bound
by keyword in a `functools.partial`. While a field is unset the condition does not hold
and `check` is not called, unless `check`'s parameter for it is annotated
`Undefinable[...]`, which takes it as `UNDEFINED`. A node's completion and an edge's
condition may both combine conditions with `AndCondition` and `OrCondition`, nested,
but only an edge's may use `ContextCondition` or `MaxTraversalsCondition`. An
`Automation`'s condition may use any of these except `MaxTraversalsCondition`, and it
alone may use `NodeEntryCondition` and a `RefirePolicy`.
"""

from abc import abstractmethod
from collections.abc import Callable
from enum import StrEnum
from typing import (
    TYPE_CHECKING,
    Annotated,
    ClassVar,
    Generic,
    Self,
    TypeVar,
    overload,
    override,
)

from pydantic import AfterValidator, BaseModel, Field, PrivateAttr, model_validator
from pydantic_core import core_schema

from pyricles.orchestration.schemas.var_refs import Computation, VarRefs, VarSource
from pyricles.util.signature import (
    check_takes_exactly_kwargs,
    get_undefinable_arg_names,
)
from pyricles.util.undefined import is_defined

if TYPE_CHECKING:
    from pydantic import GetCoreSchemaHandler
    from pydantic_core import CoreSchema

    from pyricles.orchestration.schemas.var_refs import VarRefsExpander


def all_defined(**values: object) -> bool:
    return all(is_defined(value) for value in values.values())


class RefirePolicy(StrEnum):
    """When an `Automation` that has already fired in the visit fires again.

    The policy is set on a `StateCondition` or `ToolCallCondition` leaf of the
    automation's condition. That leaf is triggered by a write to a field it reads, or
    a call to the tool it reads, after the automation last fired, as each member below
    specifies. The automation refires once any such leaf is triggered and its whole
    condition holds, even if the triggered leaf does not hold itself. A leaf without a
    policy never triggers a refire.

    Only a successful call to a tool counts, as only a committed update writes a
    field; a computed field is written each time it is recomputed. Changes are compared
    with `!=`: a field's committed value against its previous value, and a call's
    arguments and output against those of the tool's previous successful call.
    """

    # A field the leaf reads was written, even with the value it already had, or the
    # tool it reads was called.
    ON_WRITE = "on_write"
    # A field the leaf reads was written with a different value, or the tool it reads
    # was called with different arguments, or gave a different output, than its
    # previous call.
    ON_CHANGE = "on_change"


def _get_origin_instance_schema(
    cls: type[BaseModel], source: type[BaseModel], handler: GetCoreSchemaHandler
) -> CoreSchema:
    """The core schema of a generic condition class: the bare class's own schema, or,
    for a parametrized class, an instance check against the bare class.

    The type arguments are for the type checker only. Pydantic would otherwise rebuild
    the instance from its fields, by keyword, which the composites refuse, and validate
    a leaf's fields against its type arguments.
    """
    origin = cls.__pydantic_generic_metadata__["origin"]
    if origin is None:
        return handler(source)
    return core_schema.is_instance_schema(origin)


class _BaseCondition(Computation):
    @abstractmethod
    def get_leaf_conditions(self) -> tuple[LeafCondition, ...]:
        """The conditions in this one other than `AndCondition`s and `OrCondition`s,
        depth first."""

    @abstractmethod
    def could_hold_with(
        self, leaf_types: type[LeafCondition] | tuple[type[LeafCondition], ...]
    ) -> bool:
        """Whether the condition could hold with only its leaves of `leaf_types`
        holding, going by its structure: its checks are not run."""

    @abstractmethod
    def get_refire_leaves(self) -> tuple[RefireLeafCondition, ...]:
        """The leaves of the condition that carry a refire policy, depth first."""

    @abstractmethod
    def get_guaranteed_var_refs_when_held(
        self, expand: VarRefsExpander | None = None
    ) -> VarRefs:
        """What is set whenever the condition holds, however it holds: what its leaves
        require, each expanded by `expand` before alternatives are compared."""

    @abstractmethod
    def could_hold_on_entry(self) -> bool:
        """Whether the condition could hold on the node's input and context alone,
        judging by its structure; its checks are not run.

        A known gap: a state condition counts as never holding on entry, but one that
        reads only computed fields that run as the state is built can hold then.
        Closing it takes the state schema, which the condition does not see."""


class LeafCondition(_BaseCondition):
    @override
    def get_leaf_conditions(self) -> tuple[Self]:
        return (self,)

    @override
    def could_hold_with(
        self, leaf_types: type[LeafCondition] | tuple[type[LeafCondition], ...]
    ) -> bool:
        return isinstance(self, leaf_types)

    @override
    def get_refire_leaves(self) -> tuple[RefireLeafCondition, ...]:
        return ()

    @override
    def get_guaranteed_var_refs_when_held(
        self, expand: VarRefsExpander | None = None
    ) -> VarRefs:
        # A leaf holds only once what it requires is set.
        required_var_refs = self.required_var_refs
        return required_var_refs if expand is None else expand(required_var_refs)


# Covariant, as `ConditionT_co` below; `None` by default, so that a leaf built without a
# policy is typed as one that carries none.
RefireT_co = TypeVar(
    "RefireT_co", bound=RefirePolicy | None, covariant=True, default=None
)


class _RefirableCondition(LeafCondition, Generic[RefireT_co]):  # noqa: UP046, RUF100
    """A leaf that may carry a `RefirePolicy` (only in an automation's condition).

    The class is generic in its policy for the type checker only, so that edge and
    completion condition types can take only the leaf without one
    (`StateCondition[None]`). The subclasses' `__init__` overloads pick the type
    argument by whether `refire_policy` is passed. The field itself is not typed by
    the parameter: pydantic would validate it in the bare class against the
    parameter's default, `None`, and refuse any policy.
    """

    refire_policy: RefirePolicy | None = None

    @classmethod
    @override
    def __get_pydantic_core_schema__(
        cls, source: type[BaseModel], handler: GetCoreSchemaHandler, /
    ) -> CoreSchema:
        return _get_origin_instance_schema(cls, source, handler)


class _FieldsCondition(LeafCondition):
    source: ClassVar[VarSource]
    field_names: tuple[str, ...] = Field(min_length=1)
    check: Callable[..., bool]
    _undefinable_field_names: frozenset[str] = PrivateAttr()

    @property
    @override
    def var_refs(self) -> VarRefs:
        return VarRefs.of(self.source, self.field_names)

    @property
    @override
    def required_var_refs(self) -> VarRefs:
        """The fields `check` needs set to be called: those whose parameter does not
        admit `Undefined`."""
        return VarRefs.of(
            self.source,
            (n for n in self.field_names if n not in self._undefinable_field_names),
        )

    @model_validator(mode="after")
    def _check_field_names(self) -> Self:
        name_kind = "condition field"
        check_takes_exactly_kwargs(self.check, self.field_names, name_kind=name_kind)
        self._undefinable_field_names = get_undefinable_arg_names(
            self.check, self.field_names, name_kind=name_kind
        )
        return self


# The generic base first: pydantic takes the class as generic only then.
class StateCondition(_RefirableCondition[RefireT_co], _FieldsCondition):
    """Holds when `check` accepts the named fields' values; by default, once every one
    is set.

    An edge condition should pass its own `check`. Edges are tried once the node is
    complete, and completion need not set the fields an edge reads; from a node without
    a completion condition, they are tried each time the node is settled, from entry on.
    """

    source: ClassVar[VarSource] = VarSource.STATE
    check: Callable[..., bool] = all_defined

    @overload
    def __init__(
        self: StateCondition[None],
        *,
        field_names: tuple[str, ...],
        check: Callable[..., bool] = ...,
    ) -> None: ...
    @overload
    def __init__(
        self: StateCondition[RefirePolicy],
        *,
        field_names: tuple[str, ...],
        check: Callable[..., bool] = ...,
        refire_policy: RefirePolicy,
    ) -> None: ...
    def __init__(self, **data: object) -> None:
        BaseModel.__init__(self, **data)

    @override
    def get_refire_leaves(self) -> tuple[RefireLeafCondition, ...]:
        return () if self.refire_policy is None else (self,)

    @override
    def could_hold_on_entry(self) -> bool:
        return False


class ContextCondition(_FieldsCondition):
    """Holds when `check` accepts the named fields' values in the node's context (unset
    if every node promoting them on the way left them unset).

    The context is taken as the node is entered, so an edge condition never sees what
    its own node promotes: of a field the node overrides, it sees the earlier value.
    Route on the node's own values with a `StateCondition`.
    Every field must be promoted by another node on every path to the node, even one
    that an enclosing `OrCondition` could do without. A field that `check` takes unset
    (`Undefinable[...]`) need only be promoted on at least one path that closes no loop.
    """

    source: ClassVar[VarSource] = VarSource.CONTEXT

    @override
    def could_hold_on_entry(self) -> bool:
        return True


class InputCondition(_FieldsCondition):
    """Holds when `check` accepts the named fields' values in the node's input: on an
    edge, the input of the node it leaves.

    The input never changes after the node is entered, so whether the condition holds
    is settled from then on. A field is `UNDEFINED` only if its type admits it.
    """

    source: ClassVar[VarSource] = VarSource.INPUT

    @override
    def could_hold_on_entry(self) -> bool:
        return True


class ToolCallCondition(_RefirableCondition[RefireT_co]):
    """Holds when the node's latest call to `tool_name` in this visit succeeded (did not
    raise) and both checks accept it; a check left `None` accepts anything. A later
    failed or rejected call makes it stop holding.

    The tool must be one of the node's own. Its arguments reach `call_args_check` as
    the model sent them, unvalidated, so `call_args_check` must take `**kwargs`, take
    every other parameter by name as an argument the tool declares, and give a default
    to each it names that the tool does not require (the graph refuses it otherwise).
    Like any check, it must take wrong-typed values without raising.
    """

    tool_name: str
    call_args_check: Callable[..., bool] | None = None
    # Called with the call's output, what the tool's executor returned.
    call_output_check: Callable[[object], bool] | None = None

    @property
    @override
    def var_refs(self) -> VarRefs:
        return VarRefs.of(VarSource.TOOL_CALL, (self.tool_name,))

    @property
    @override
    def required_var_refs(self) -> VarRefs:
        # It holds only once the call has succeeded.
        return self.var_refs

    @overload
    def __init__(
        self: ToolCallCondition[None],
        *,
        tool_name: str,
        call_args_check: Callable[..., bool] | None = None,
        call_output_check: Callable[[object], bool] | None = None,
    ) -> None: ...
    @overload
    def __init__(
        self: ToolCallCondition[RefirePolicy],
        *,
        tool_name: str,
        call_args_check: Callable[..., bool] | None = None,
        call_output_check: Callable[[object], bool] | None = None,
        refire_policy: RefirePolicy,
    ) -> None: ...
    def __init__(self, **data: object) -> None:
        BaseModel.__init__(self, **data)

    @override
    def get_refire_leaves(self) -> tuple[RefireLeafCondition, ...]:
        return () if self.refire_policy is None else (self,)

    @override
    def could_hold_on_entry(self) -> bool:
        return False


class _ReadlessCondition(LeafCondition):
    """A leaf that reads nothing of the procedure, so its owner settles it: the graph
    (`MaxTraversalsCondition`) or the task (`NodeEntryCondition`)."""

    @property
    @override
    def var_refs(self) -> VarRefs:
        return VarRefs()

    @property
    @override
    def required_var_refs(self) -> VarRefs:
        return VarRefs()


class MaxTraversalsCondition(_ReadlessCondition):
    """Holds when a back edge from the same node holds but has already been taken its
    `max_traversals` times; with several back edges, when any one of them has. The
    graph evaluates it at transition.

    It routes a spent loop to an exit edge: the spent back edge no longer holds, so the
    node's exit edges must between them cover the back edge's condition, or no edge
    holds. A back edge's own condition cannot use it.
    """

    @override
    def could_hold_on_entry(self) -> bool:
        return False


class NodeEntryCondition(_ReadlessCondition):
    """Holds while the node is settled as it is entered, until its automation first
    fires in the visit, and never after. Only an `Automation`'s condition may use it.
    It is the only way to say "on entry": a condition that could hold on the node's
    context and input alone is refused without it (but for the gap noted on
    `could_hold_on_entry`).

    It is refused in an `AndCondition` with a state or tool-call condition. When it
    makes an `OrCondition` hold on entry by itself, beside branches that read the
    node, it needs a `RefirePolicy` somewhere in the condition, or those branches
    could never fire the automation (`Automation` has the rules).
    """

    @override
    def could_hold_on_entry(self) -> bool:
        return True


# Covariant: the model is frozen and `ConditionT_co` is only ever produced (as
# `conditions`), so a combinator of narrower conditions stands in wherever one of wider
# ones is expected.
ConditionT_co = TypeVar("ConditionT_co", bound=_BaseCondition, covariant=True)


class _CompositeCondition(_BaseCondition, Generic[ConditionT_co]):  # noqa: UP046, RUF100
    """Generic in the kinds of conditions it holds, so that a type can keep some
    kinds out of it at any depth (`NodeCompletionCondition`)."""

    conditions: tuple[ConditionT_co, ...]

    @classmethod
    @override
    def __get_pydantic_core_schema__(
        cls, source: type[BaseModel], handler: GetCoreSchemaHandler, /
    ) -> CoreSchema:
        return _get_origin_instance_schema(cls, source, handler)

    @override
    def get_leaf_conditions(self) -> tuple[LeafCondition, ...]:
        return tuple(
            leaf
            for condition in self.conditions
            for leaf in condition.get_leaf_conditions()
        )

    @override
    def get_refire_leaves(self) -> tuple[RefireLeafCondition, ...]:
        return tuple(
            leaf
            for condition in self.conditions
            for leaf in condition.get_refire_leaves()
        )

    @property
    @override
    def var_refs(self) -> VarRefs:
        var_refs = VarRefs()
        for condition in self.conditions:
            var_refs |= condition.var_refs
        return var_refs

    @property
    @override
    def required_var_refs(self) -> VarRefs:
        var_refs = VarRefs()
        for condition in self.conditions:
            var_refs |= condition.required_var_refs
        return var_refs


# Each subclass declares its own `__init__`: pyright synthesizes a keyword-only one for
# a pydantic model that declares none, shadowing a positional one inherited from the
# base. Positional only, so a dict (`model_validate`) cannot build one; two required
# parameters, so fewer than two conditions is a type error (a `TypeError` at runtime).
class AndCondition(_CompositeCondition[ConditionT_co]):
    def __init__(
        self, first: ConditionT_co, second: ConditionT_co, /, *rest: ConditionT_co
    ) -> None:
        super().__init__(conditions=(first, second, *rest))

    @override
    def could_hold_with(
        self, leaf_types: type[LeafCondition] | tuple[type[LeafCondition], ...]
    ) -> bool:
        return all(c.could_hold_with(leaf_types) for c in self.conditions)

    @override
    def get_guaranteed_var_refs_when_held(
        self, expand: VarRefsExpander | None = None
    ) -> VarRefs:
        var_refs = VarRefs()
        for condition in self.conditions:
            var_refs |= condition.get_guaranteed_var_refs_when_held(expand)
        return var_refs

    @override
    def could_hold_on_entry(self) -> bool:
        return all(c.could_hold_on_entry() for c in self.conditions)


class OrCondition(_CompositeCondition[ConditionT_co]):
    def __init__(
        self, first: ConditionT_co, second: ConditionT_co, /, *rest: ConditionT_co
    ) -> None:
        super().__init__(conditions=(first, second, *rest))

    @override
    def could_hold_with(
        self, leaf_types: type[LeafCondition] | tuple[type[LeafCondition], ...]
    ) -> bool:
        return any(c.could_hold_with(leaf_types) for c in self.conditions)

    @override
    def get_guaranteed_var_refs_when_held(
        self, expand: VarRefsExpander | None = None
    ) -> VarRefs:
        # Only what every one of its conditions guarantees: any one may be the one
        # that holds.
        first, *rest = self.conditions
        var_refs = first.get_guaranteed_var_refs_when_held(expand)
        for condition in rest:
            var_refs &= condition.get_guaranteed_var_refs_when_held(expand)
        return var_refs

    @override
    def could_hold_on_entry(self) -> bool:
        return any(c.could_hold_on_entry() for c in self.conditions)


type _ConditionOf[LeafT: LeafCondition] = (
    LeafT | AndCondition[_ConditionOf[LeafT]] | OrCondition[_ConditionOf[LeafT]]
)

# No refire policy at any depth, which only the type checker refuses.
type EdgeCondition = _ConditionOf[
    StateCondition[None]
    | ContextCondition
    | InputCondition
    | ToolCallCondition[None]
    | MaxTraversalsCondition
]

# A leaf that reads the procedure it is checked on: its state, context, input or tool
# calls. The procedure settles it (`Procedure.leaf_holds`).
type ProcedureLeafCondition = (
    StateCondition[RefirePolicy | None]
    | ContextCondition
    | InputCondition
    | ToolCallCondition[RefirePolicy | None]
)


def evaluate_condition[LeafT: LeafCondition](
    condition: _ConditionOf[LeafT], leaf_holds: Callable[[LeafT], bool]
) -> bool:
    match condition:
        case AndCondition():
            return all(evaluate_condition(c, leaf_holds) for c in condition.conditions)
        case OrCondition():
            return any(evaluate_condition(c, leaf_holds) for c in condition.conditions)
        case _:
            return leaf_holds(condition)


def _refuse_completion_holding_on_entry(
    condition: _NodeReadingCompletion,
) -> _NodeReadingCompletion:
    # Such a completion could hold from entry, and hand the node over after its first
    # tool call, whatever that was.
    if condition.could_hold_on_entry():
        raise ValueError(
            "Completion has a way to hold that reads only the node's input, which is "
            "settled as the node is entered: every OrCondition branch needs a state "
            "or tool-call condition, and every AndCondition at least one. Its "
            "structure is what counts, not what its checks return, so write input "
            "conditions that exclude each other as an OrCondition of AndConditions"
        )
    return condition


# No edge-only condition (`ContextCondition`, `MaxTraversalsCondition`) and no refire
# policy, at any depth. The type checker refuses a nested one; nothing does when a
# schema is built.
type _Completion = _ConditionOf[
    StateCondition[None] | InputCondition | ToolCallCondition[None]
]
# A completion that cannot hold on the input alone, as far as a type says: no
# `InputCondition` alone or as an `OrCondition`'s branch, through any depth of
# `OrCondition`s. An `AndCondition` takes any mix, as no type says "at least one state
# or tool-call condition": the validator refuses one made only of input conditions.
type _NodeReadingCompletion = (
    StateCondition[None]
    | ToolCallCondition[None]
    | AndCondition[_Completion]
    | OrCondition[_NodeReadingCompletion]
)
type NodeCompletionCondition = Annotated[
    _NodeReadingCompletion, AfterValidator(_refuse_completion_holding_on_entry)
]

# No `MaxTraversalsCondition`, which is only ever settled at transition, on an edge.
# This type is the only place for `NodeEntryCondition` and a `RefirePolicy`. As with
# `_Completion`, the type checker refuses a nested one out of place; nothing does when
# a schema is built.
type AutomationOperand = _ConditionOf[ProcedureLeafCondition | NodeEntryCondition]

# No `InputCondition` or `ContextCondition` alone, which would fire on entry without
# saying so (`NodeEntryCondition`). An `AndCondition` or `OrCondition` takes any mix, as
# no type tells the ones that fire on entry unmarked from the rest: the automation's
# validator refuses those.
type AutomationCondition = (
    StateCondition[RefirePolicy | None]
    | ToolCallCondition[RefirePolicy | None]
    | NodeEntryCondition
    | AndCondition[AutomationOperand]
    | OrCondition[AutomationOperand]
)


type RefireLeafCondition = (
    StateCondition[RefirePolicy | None] | ToolCallCondition[RefirePolicy | None]
)
