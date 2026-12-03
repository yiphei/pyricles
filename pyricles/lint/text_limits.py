# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""Check how much authored text a graph can put in the messages it builds as a
conversation runs: the errors its functions raise, which the model reads, and the
reminders and texts its automations make.

The check reads the source without running it and counts the characters the author
wrote that can reach the message. A literal counts in full, alternatives (the branches
of an `if`, the values of a table read by a runtime key) count as the longest, and
runtime data counts nothing. A helper that takes the text as a parameter is measured
at each call, with what that call passes.

A text with good reason to be longer states its length where it is written:
`LongText(text, chars=...)` around the whole message, or around the whole
argument of the call that passes it to a helper. `chars` must equal the measured
length of the whole message exactly. A `LongText` around a message within its limit
is an error, and so is a text that cannot be measured, with or without one.

Usage: `python -m pyricles.lint.text_limits [PATH ...]` (default `data`), from the
repository root.
"""

import operator
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, cast

# astroid is annotated but ships no `py.typed`.
import astroid  # pyright: ignore[reportMissingTypeStubs]
from astroid import nodes  # pyright: ignore[reportMissingTypeStubs]

from pyricles.orchestration.schemas.automation import (
    AUTO_SYSTEM_REMINDER_TEXT_MAX_CHARS,
    AUTO_TEXT_TEXT_MAX_CHARS,
    AutoSystemReminder,
    AutoText,
)
from pyricles.orchestration.schemas.text_limits import ERROR_MESSAGE_MAX_CHARS
from pyricles.util.long_text import LongText

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Generator,
        Iterable,
        Iterator,
        Mapping,
        Sequence,
    )

type Target = Literal["error message", "reminder text", "automated text"]
ERROR_MESSAGE: Final = "error message"
REMINDER_TEXT: Final = "reminder text"
AUTOMATED_TEXT: Final = "automated text"

MAX_CHARS_BY_TARGET: Final[Mapping[Target, int]] = {
    ERROR_MESSAGE: ERROR_MESSAGE_MAX_CHARS,
    REMINDER_TEXT: AUTO_SYSTEM_REMINDER_TEXT_MAX_CHARS,
    AUTOMATED_TEXT: AUTO_TEXT_TEXT_MAX_CHARS,
}
# The classes whose `text=` is a message.
TEXT_KEYWORD_SINKS: Final[Mapping[type[AutoSystemReminder | AutoText], Target]] = {
    AutoSystemReminder: REMINDER_TEXT,
    AutoText: AUTOMATED_TEXT,
}
_FRAMEWORK_PACKAGE: Final = AutoSystemReminder.__module__.split(".", maxsplit=1)[0]
OVERRIDE_NAME: Final = LongText.__name__
OVERRIDE_CHARS_KEYWORD: Final = "chars"
FILE_READING_METHOD_NAMES: Final = frozenset(
    {"read", "read_text", "read_bytes", "readline", "readlines"}
)
ELEMENT_KEEPING_CALL_NAMES: Final = frozenset(
    {"enumerate", "sorted", "reversed", "list", "tuple", "set", "frozenset", "iter"}
)

type _Function = nodes.FunctionDef | nodes.Lambda
type _Container = nodes.Dict | nodes.Tuple | nodes.List | nodes.Set
_FUNCTIONS: Final = (nodes.FunctionDef, nodes.Lambda)
_OWN_SCOPES: Final = (nodes.FunctionDef, nodes.Lambda, nodes.ClassDef)
_CONTAINERS: Final = (nodes.Dict, nodes.Tuple, nodes.List, nodes.Set)
_SEQUENCES: Final = (nodes.Tuple, nodes.List)
# How many names in a row a value is followed through: a guard against a cycle.
_MAX_INDIRECTIONS: Final = 10


@dataclass(frozen=True)
class Place:
    path: str
    line: int

    def __str__(self) -> str:
        return f"{self.path}:{self.line}"


@dataclass(frozen=True)
class Measure:
    """How many authored characters a string expression can carry, at most: `chars`,
    plus, for each parameter of the function it is in, `coefs` times what a call
    passes for it."""

    chars: int = 0
    coefs: tuple[tuple[str, int], ...] = ()
    # The place of each `LongText` found while measuring. A `LongText` takes effect
    # only when it wraps the whole message, or the whole argument that passes it on.
    stray_overrides: frozenset[Place] = frozenset()
    # Why some of the text cannot be measured, if any of it cannot.
    blind_spots: frozenset[str] = frozenset()

    def _merge(self, other: Measure, combine: Callable[[int, int], int]) -> Measure:
        coef_by_param = dict(self.coefs)
        for param, coef in other.coefs:
            coef_by_param[param] = combine(coef_by_param.get(param, 0), coef)
        return Measure(
            combine(self.chars, other.chars),
            tuple(sorted((p, c) for p, c in coef_by_param.items() if c)),
            self.stray_overrides | other.stray_overrides,
            self.blind_spots | other.blind_spots,
        )

    def __add__(self, other: Measure) -> Measure:
        return self._merge(other, operator.add)

    def longest(self, other: Measure) -> Measure:
        """An upper bound of either: for alternatives."""
        return self._merge(other, max)

    def times(self, count: int) -> Measure:
        return Measure(
            self.chars * count,
            tuple((p, c * count) for p, c in self.coefs),
            self.stray_overrides,
            self.blind_spots,
        )

    def bind(self, measure_by_param: Mapping[str, Measure]) -> Measure:
        """The measure with each parameter replaced by what a call passes for it; a
        parameter the call leaves out counts as runtime data."""
        bound = Measure(self.chars, (), self.stray_overrides, self.blind_spots)
        for param, coef in self.coefs:
            bound += measure_by_param.get(param, NOTHING).times(coef)
        return bound


NOTHING: Final = Measure()


def _total(measures: Iterable[Measure]) -> Measure:
    total = NOTHING
    for measure in measures:
        total += measure
    return total


def _longest(measures: Iterable[Measure]) -> Measure:
    longest = NOTHING
    for measure in measures:
        longest = longest.longest(measure)
    return longest


@dataclass(frozen=True)
class Site:
    """A message, where it is written: a sink, or a call that passes text to one
    through a helper (`via`, the helper's sink first)."""

    target: Target
    place: Place
    measure: Measure
    # What each `LongText` at the site states for the message's length.
    stated_lengths: frozenset[int] = frozenset()
    via: tuple[str, ...] = ()

    def get_problems(self) -> list[str]:
        problems: list[str] = []
        via = f" (through {' <- '.join(self.via)})" if self.via else ""
        max_chars = MAX_CHARS_BY_TARGET[self.target]
        # Text that cannot be measured has no count to check against the limit or a
        # stated length.
        if self.measure.blind_spots:
            problems.extend(
                f"{self.place}: {self.target} cannot be measured{via}: {blind_spot}. "
                "The text must be measurable from the source."
                for blind_spot in sorted(self.measure.blind_spots)
            )
        elif self.stated_lengths and self.measure.chars <= max_chars:
            problems.append(
                f"{self.place}: {self.target} can carry {self.measure.chars} authored "
                f"characters{via}, within its limit of {max_chars}: it needs no "
                f"{OVERRIDE_NAME}."
            )
        elif self.stated_lengths:
            problems.extend(
                f"{self.place}: {self.target} can carry {self.measure.chars} authored "
                f"characters{via}, but its {OVERRIDE_NAME} states "
                f"{OVERRIDE_CHARS_KEYWORD}={stated_length}."
                for stated_length in sorted(self.stated_lengths - {self.measure.chars})
            )
        elif self.measure.chars > max_chars:
            problems.append(
                f"{self.place}: {self.target} can carry {self.measure.chars} authored "
                f"characters{via}, over its limit of {max_chars}. Shorten it or, "
                "where its length is warranted, state its length: wrap the whole "
                f"text in {OVERRIDE_NAME}(..., {OVERRIDE_CHARS_KEYWORD}=...)."
            )
        problems.extend(
            f"{stray}: this {OVERRIDE_NAME} does not cover the {self.target} at "
            f"{self.place}{via}: it wraps only part of the text, or sits in a helper "
            "whose callers supply the text. Wrap the whole text where it is raised "
            "or made, or the whole argument of the call that passes it on."
            for stray in sorted(self.measure.stray_overrides, key=str)
        )
        return problems


@dataclass(frozen=True)
class _Summary:
    returns: Measure
    sites: tuple[Site, ...]


@dataclass(frozen=True)
class _Callee:
    function: _Function
    # Arguments a `partial` bound ahead of the call, each with the function it was
    # written in.
    bound_args: tuple[tuple[nodes.NodeNG, _Function | None], ...] = ()
    bound_keywords: tuple[tuple[str, nodes.NodeNG, _Function | None], ...] = ()


def _get_const(node: nodes.NodeNG | None) -> object:
    """A literal's value, or `None` if `node` is not one; astroid types it `Any`."""
    return cast("object", node.value) if isinstance(node, nodes.Const) else None


def _get_str(node: nodes.NodeNG | None) -> str | None:
    value = _get_const(node)
    return value if isinstance(value, str) else None


def _get_int(node: nodes.NodeNG | None) -> int | None:
    """A whole number written out, a negative one included (`-1` is an operation)."""
    if isinstance(node, nodes.UnaryOp) and node.op == "-":
        operand = _get_int(node.operand)
        return None if operand is None else -operand
    value = _get_const(node)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _only_nodes(values: Iterable[object]) -> list[nodes.NodeNG]:
    """The nodes in `values`; astroid types a container's members loosely."""
    return [value for value in values if isinstance(value, nodes.NodeNG)]


def _get_items(container: nodes.Dict) -> list[tuple[nodes.NodeNG, nodes.NodeNG]]:
    """A dict literal's entries; one spread from another dict (`**other`) is left
    out, as its key is no node."""
    return [
        (key, value)
        for key, value in container.items
        if isinstance(key, nodes.NodeNG) and isinstance(value, nodes.NodeNG)
    ]


def _get_values_at(
    container: nodes.Dict, key: nodes.NodeNG | None
) -> list[nodes.NodeNG]:
    """The values a dict literal holds under a literal `key`, or all of its values
    if `key` is not a literal."""
    literal_key = _get_const(key)
    return [
        value
        for entry_key, value in _get_items(container)
        if literal_key is None or _get_const(entry_key) == literal_key
    ]


def _get_arguments(call: nodes.Call) -> list[nodes.NodeNG]:
    return [*call.args, *(keyword.value for keyword in call.keywords)]


def _get_children(node: nodes.NodeNG) -> list[nodes.NodeNG]:
    # Through the base class: some node classes leave their own unannotated.
    return list(node.get_children())


def _is_within(node: nodes.NodeNG, function: _Function | None) -> bool:
    if function is None:
        return False
    parent: nodes.NodeNG | None = node
    while parent is not None:
        if parent is function:
            return True
        parent = parent.parent
    return False


def _get_params(function: _Function) -> tuple[list[str], list[str]]:
    """A function's positional parameters, then its keyword-only ones."""
    arguments = function.args
    positional = [*(arguments.posonlyargs or ()), *(arguments.args or ())]
    return (
        [param.name for param in positional],
        [param.name for param in arguments.kwonlyargs or ()],
    )


@dataclass
class Analyzer:
    """The messages written under `paths`, each measured. Names are followed into any
    module of the repository at `root`, which must be on the import path."""

    root: Path
    paths: Sequence[Path]
    _summary_by_function_id: dict[int, _Summary] = field(default_factory=dict)
    _functions_in_progress: set[int] = field(default_factory=set)
    _names_in_progress: set[int] = field(default_factory=set)

    def _is_first_party(self, node: nodes.NodeNG) -> bool:
        """Whether the node is written in the repository's own source: under the
        root, outside the hidden directories (a virtual environment)."""
        file = node.root().file
        if file is None:
            return False
        path = Path(file).resolve()
        if not path.is_relative_to(self.root):
            return False
        return not any(
            part.startswith(".") for part in path.relative_to(self.root).parts
        )

    def _names_first_party_module(self, module_name: str) -> bool:
        """Whether the module is one the check must be able to follow: the
        repository's own, or the framework's."""
        top = module_name.split(".", maxsplit=1)[0]
        return (
            top == _FRAMEWORK_PACKAGE
            or (self.root / top).is_dir()
            or (self.root / f"{top}.py").is_file()
        )

    def _get_place(self, node: nodes.NodeNG) -> Place:
        file = node.root().file
        path = Path(file).resolve() if file is not None else self.root
        return Place(
            str(path.relative_to(self.root))
            if path.is_relative_to(self.root)
            else str(path),
            node.lineno or 0,
        )

    def _follow_import(
        self, statement: nodes.ImportFrom, name: str, seen_modules: frozenset[str]
    ) -> list[nodes.NodeNG]:
        """What `name` stands for in the module `statement` imports it from: its
        definitions there, or the submodule of that name. The statement itself if
        the module cannot be loaded."""
        real_name = statement.real_name(name)
        try:
            module = statement.do_import_module(statement.modname)
        except astroid.AstroidError:
            return [statement]
        if module.name in seen_modules:
            return []
        definitions = self._resolve(
            module.lookup(real_name)[1], real_name, seen_modules | {module.name}
        )
        if definitions:
            return definitions
        try:
            return [statement.do_import_module(f"{module.name}.{real_name}")]
        except astroid.AstroidError:
            return []

    def _resolve(
        self,
        statements: Iterable[nodes.NodeNG],
        name: str,
        seen_modules: frozenset[str] = frozenset(),
    ) -> list[nodes.NodeNG]:
        definitions: list[nodes.NodeNG] = []
        for statement in statements:
            if isinstance(statement, nodes.ImportFrom):
                definitions.extend(self._follow_import(statement, name, seen_modules))
            elif isinstance(statement, nodes.Import):
                try:
                    definitions.append(
                        statement.do_import_module(statement.real_name(name))
                    )
                except astroid.AstroidError:
                    definitions.append(statement)
            else:
                definitions.append(statement)
        return definitions

    def _get_definitions(self, node: nodes.NodeNG) -> list[nodes.NodeNG]:
        """What a name, or an attribute of a module or class, is bound to where it is
        read, imports followed. An import that cannot be followed stands for
        itself."""
        if isinstance(node, nodes.Name):
            return self._resolve(node.lookup(node.name)[1], node.name)
        if isinstance(node, nodes.Attribute):
            return [
                definition
                for owner in self._get_definitions(node.expr)
                if isinstance(owner, (nodes.Module, nodes.ClassDef))
                for definition in self._get_attribute_definitions(owner, node.attrname)
            ]
        return []

    def _get_attribute_definitions(
        self, owner: nodes.Module | nodes.ClassDef, name: str
    ) -> list[nodes.NodeNG]:
        """What `name` is bound to in a module or class; in a package that binds no
        such name, the submodule of that name."""
        statements = _only_nodes(owner.locals.get(name, ()))
        if statements or not isinstance(owner, nodes.Module):
            return self._resolve(statements, name)
        try:
            return [owner.import_module(f"{owner.name}.{name}")]
        except astroid.AstroidError:
            return []

    def _get_defined_name(self, func: nodes.NodeNG) -> str | None:
        """The name a callee was defined under, through an import alias."""
        for definition in self._get_definitions(func):
            if isinstance(definition, (nodes.ClassDef, nodes.FunctionDef)):
                return definition.name
            if isinstance(definition, nodes.ImportFrom) and isinstance(
                func, nodes.Name
            ):
                return definition.real_name(func.name)
        if isinstance(func, nodes.Name):
            return func.name
        return func.attrname if isinstance(func, nodes.Attribute) else None

    def _get_aliased_definitions(
        self, node: nodes.NodeNG, depth: int = 0
    ) -> list[nodes.NodeNG]:
        """`_get_definitions`, following a plain assignment of another name or
        attribute to what that one is bound to: `Reminder = AutoSystemReminder`, or
        `o = orchestration` read as `o.AutoSystemReminder`."""
        if isinstance(node, nodes.Attribute):
            definitions = [
                definition
                for owner in self._get_aliased_definitions(node.expr, depth)
                if isinstance(owner, (nodes.Module, nodes.ClassDef))
                for definition in self._get_attribute_definitions(owner, node.attrname)
            ]
        else:
            definitions = self._get_definitions(node)
        followed: list[nodes.NodeNG] = []
        for definition in definitions:
            value = self._get_assigned_value(definition)
            if (
                isinstance(value, (nodes.Name, nodes.Attribute))
                and depth < _MAX_INDIRECTIONS
            ):
                followed.extend(self._get_aliased_definitions(value, depth + 1))
            else:
                followed.append(definition)
        return followed

    def _find_class[ClassT: type](
        self, func: nodes.NodeNG, classes: Iterable[ClassT]
    ) -> ClassT | None:
        """Which of the framework's `classes` a callee is or subclasses, under its own
        name or another it was assigned to."""
        class_by_qualified_name = {
            f"{cls.__module__}.{cls.__qualname__}": cls for cls in classes
        }
        for definition in self._get_aliased_definitions(func):
            if not isinstance(definition, nodes.ClassDef):
                continue
            for ancestor in (definition, *definition.ancestors()):
                found = class_by_qualified_name.get(ancestor.qname())
                if found is not None:
                    return found
        return None

    def _is_exception_class(self, func: nodes.NodeNG) -> bool:
        return any(
            isinstance(definition, nodes.ClassDef)
            and any(
                ancestor.name == "BaseException"
                for ancestor in (definition, *definition.ancestors())
            )
            for definition in self._get_definitions(func)
        )

    def _get_callee(self, func: nodes.NodeNG, depth: int = 0) -> _Callee | None:
        """The repository's function a call runs, if it can be told: one defined
        with `def`, a `lambda` bound to a name, or either under a `partial`."""
        if isinstance(func, nodes.Lambda):
            return _Callee(func)
        for definition in self._get_definitions(func):
            if not self._is_first_party(definition):
                continue
            if isinstance(definition, nodes.FunctionDef):
                return _Callee(definition)
            value = self._get_assigned_value(definition)
            if isinstance(value, nodes.Lambda):
                return _Callee(value)
            if (
                isinstance(value, nodes.Call)
                and value.args
                and self._get_defined_name(value.func) == "partial"
                and depth < _MAX_INDIRECTIONS
                and (inner := self._get_callee(value.args[0], depth + 1)) is not None
            ):
                written_in = self._get_enclosing_function(value)
                return _Callee(
                    inner.function,
                    (
                        *inner.bound_args,
                        *((arg, written_in) for arg in value.args[1:]),
                    ),
                    (
                        *inner.bound_keywords,
                        *(
                            (keyword.arg, keyword.value, written_in)
                            for keyword in value.keywords
                            if keyword.arg is not None
                        ),
                    ),
                )
        return None

    def _get_enclosing_function(self, node: nodes.NodeNG) -> _Function | None:
        parent = node.parent
        while parent is not None and not isinstance(parent, _FUNCTIONS):
            parent = parent.parent
        return parent

    def _get_assigned_value(self, definition: nodes.NodeNG) -> nodes.NodeNG | None:
        """What a name is assigned, if `definition` binds it alone in a plain
        assignment."""
        if not isinstance(definition, nodes.AssignName):
            return None
        statement = definition.statement()
        if definition.parent is statement and isinstance(
            statement, (nodes.Assign, nodes.AnnAssign)
        ):
            return statement.value
        return None

    def _get_containers(
        self, node: nodes.NodeNG | None, depth: int = 0
    ) -> list[_Container]:
        """The container literals a value is one of: itself, or what the name it is
        read through is assigned."""
        if isinstance(node, _CONTAINERS):
            return [node]
        if (
            not isinstance(node, (nodes.Name, nodes.Attribute))
            or depth > _MAX_INDIRECTIONS
        ):
            return []
        containers: list[_Container] = []
        for definition in self._get_definitions(node):
            if not self._is_first_party(definition):
                return []
            found = self._get_containers(
                self._get_assigned_value(definition), depth + 1
            )
            if not found:
                return []
            containers.extend(found)
        return containers

    def measure(self, node: nodes.NodeNG | None, function: _Function | None) -> Measure:  # noqa: C901, PLR0911, PLR0912 -- one case per kind of expression
        """The measure of an expression read in `function`.

        A parameter of `function` stands for what a call passes for it. A parameter
        read outside any function (`function` is `None`), or from a function nested in
        the one it belongs to, is runtime data."""
        match node:
            case nodes.Const():
                return Measure(len(_get_str(node) or ""))
            case nodes.JoinedStr(values=values):
                return _total(self.measure(v, function) for v in _only_nodes(values))
            case (
                nodes.FormattedValue(value=value)
                | nodes.Starred(value=value)
                | nodes.NamedExpr(value=value)
                | nodes.Await(value=value)
            ):
                return self.measure(value, function)
            case nodes.BinOp():
                return self._measure_operation(node, function)
            case nodes.IfExp(body=body, orelse=orelse):
                return self.measure(body, function).longest(
                    self.measure(orelse, function)
                )
            case nodes.BoolOp(values=values):
                return _longest(self.measure(v, function) for v in _only_nodes(values))
            case nodes.Tuple() | nodes.List() | nodes.Set() | nodes.Dict():
                return self._measure_whole_container(node, function)
            case nodes.Subscript():
                return self._measure_subscript(node, function)
            case (
                nodes.ListComp(elt=elt)
                | nodes.GeneratorExp(elt=elt)
                | nodes.SetComp(elt=elt)
            ):
                return self.measure(elt, function)
            case nodes.DictComp(key=key, value=value):
                return self.measure(key, function) + self.measure(value, function)
            case nodes.Name():
                return self._measure_name(node, function)
            case nodes.Attribute():
                return self._measure_attribute(node, function)
            case nodes.Call():
                return self._measure_call(node, function)
            case _:
                # A comparison, a number, a function: no text.
                return NOTHING

    def _measure_operation(
        self, node: nodes.BinOp, function: _Function | None
    ) -> Measure:
        left, right = (
            self.measure(node.left, function),
            self.measure(node.right, function),
        )
        if node.op == "*":
            for text, count in (
                (left, _get_int(node.right)),
                (right, _get_int(node.left)),
            ):
                if count is not None:
                    return text.times(max(count, 0))
        return left + right

    def _measure_whole_container(
        self, node: _Container, function: _Function | None
    ) -> Measure:
        """All of a container's text, as a `join` over it would include: every member,
        and a dict's keys."""
        if isinstance(node, nodes.Dict):
            members = [member for pair in _get_items(node) for member in pair]
        else:
            members = node.elts
        return _total(self.measure(member, function) for member in _only_nodes(members))

    def _in_own_function(
        self, node: nodes.NodeNG, function: _Function | None
    ) -> _Function | None:
        """`function` if `node` is written inside it, else `None`, since the parameters
        of whatever function `node` is written in are then runtime data."""
        return function if _is_within(node, function) else None

    def _measure_entries(
        self,
        container: _Container,
        function: _Function | None,
        key: nodes.NodeNG | None,
    ) -> Measure:
        """What reading one entry of a container literal can carry: the entry a
        literal `key` names, or else the longest."""
        own_function = self._in_own_function(container, function)
        if isinstance(container, nodes.Dict):
            values = _get_values_at(container, key) or [
                value for _, value in _get_items(container)
            ]
        elif (
            isinstance(container, _SEQUENCES)
            and (index := _get_int(key)) is not None
            and -len(container.elts) <= index < len(container.elts)
        ):
            values = [container.elts[index]]
        else:
            values = container.elts
        return _longest(
            self.measure(value, own_function) for value in _only_nodes(values)
        )

    def _measure_subscript(
        self, node: nodes.Subscript, function: _Function | None
    ) -> Measure:
        containers = self._get_containers(node.value)
        if not containers or isinstance(node.slice, nodes.Slice):
            # A part of a value carries no more than the whole of it.
            return self.measure(node.value, function)
        return _longest(
            self._measure_entries(container, function, node.slice)
            for container in containers
        )

    def _measure_element(
        self, node: nodes.NodeNG, function: _Function | None
    ) -> Measure:
        """What one element of an iterated value can carry: the longest member of a
        container literal, else as much as the whole value."""
        if isinstance(node, nodes.Call):
            name = self._get_defined_name(node.func)
            if name in ELEMENT_KEEPING_CALL_NAMES and node.args:
                return self._measure_element(node.args[0], function)
            if (
                isinstance(node.func, nodes.Attribute)
                and node.func.attrname in {"values", "items", "keys"}
                and (containers := self._get_containers(node.func.expr))
                and all(isinstance(c, nodes.Dict) for c in containers)
            ):
                return _longest(
                    self._measure_dict_element(c, node.func.attrname, function)
                    for c in containers
                    if isinstance(c, nodes.Dict)
                )
        if containers := self._get_containers(node):
            return _longest(
                self._measure_dict_element(c, "keys", function)
                if isinstance(c, nodes.Dict)
                else self._measure_entries(c, function, None)
                for c in containers
            )
        return self.measure(node, function)

    def _measure_dict_element(
        self, container: nodes.Dict, view: str, function: _Function | None
    ) -> Measure:
        """What one element of a dict literal's `view` can carry: a key, a value, or
        an entry of both."""
        own_function = self._in_own_function(container, function)
        return _longest(
            _total(
                self.measure(member, own_function)
                for member, shown in ((key, view != "values"), (value, view != "keys"))
                if shown
            )
            for key, value in _get_items(container)
        )

    def _measure_name(self, node: nodes.Name, function: _Function | None) -> Measure:
        """What a name can hold: the longest of what it is assigned, plus all that is
        added to it (`+=`)."""
        assigned, added = NOTHING, NOTHING
        for definition in self._get_definitions(node):
            if isinstance(definition, (nodes.ImportFrom, nodes.Import)):
                assigned = assigned.longest(self._measure_unresolved_import(definition))
                continue
            if isinstance(definition, nodes.Arguments):
                # astroid resolves a catch-all parameter (`*args`, `**kwargs`) to the
                # function's `Arguments` node.
                assigned = assigned.longest(
                    self._measure_parameter(node.name, definition.parent, function)
                )
                continue
            if (
                not isinstance(definition, nodes.AssignName)
                or not self._is_first_party(definition)
                or id(definition) in self._names_in_progress
            ):
                continue
            # A name assigned in terms of itself: the other assignments carry it.
            self._names_in_progress.add(id(definition))
            try:
                statement = definition.statement()
                if (
                    isinstance(statement, nodes.AugAssign)
                    and definition.parent is statement
                ):
                    added += self.measure(
                        statement.value, self._in_own_function(statement, function)
                    )
                else:
                    assigned = assigned.longest(
                        self._measure_binding(definition, function)
                    )
            finally:
                self._names_in_progress.discard(id(definition))
        return assigned + added

    def _measure_parameter(
        self, name: str, owner: nodes.NodeNG | None, function: _Function | None
    ) -> Measure:
        """A parameter of the function being measured stands for what a call passes;
        one of a function around it is runtime data."""
        if function is not None and owner is function:
            return Measure(coefs=((name, 1),))
        return NOTHING

    def _measure_unresolved_import(
        self, statement: nodes.ImportFrom | nodes.Import
    ) -> Measure:
        """An import that could not be followed: runtime data if it is of another
        package, and a blind spot if it is of the repository's own or of the
        framework."""
        module_names = (
            [statement.modname or ""]
            if isinstance(statement, nodes.ImportFrom)
            else [name for name, _ in statement.names]
        )
        return Measure(
            blind_spots=frozenset(
                f"the import of {module_name} at {self._get_place(statement)} "
                "cannot be followed"
                for module_name in module_names
                if self._names_first_party_module(module_name)
            )
        )

    def _measure_binding(
        self, definition: nodes.AssignName, function: _Function | None
    ) -> Measure:
        parent, statement = definition.parent, definition.statement()
        own_function = self._in_own_function(definition, function)
        if isinstance(parent, nodes.Arguments):
            return self._measure_parameter(definition.name, parent.parent, function)
        if isinstance(parent, nodes.NamedExpr):
            return self.measure(parent.value, own_function)
        if isinstance(statement, (nodes.Assign, nodes.AnnAssign)):
            return self._measure_unpacked(
                definition, statement.value, own_function, of_elements=False
            )
        comprehension = self._get_comprehension(definition)
        if comprehension is not None:
            return self._measure_unpacked(
                definition, comprehension.iter, own_function, of_elements=True
            )
        if isinstance(statement, nodes.For) and self._is_target_of(
            definition, statement.target
        ):
            return self._measure_unpacked(
                definition, statement.iter, own_function, of_elements=True
            )
        # What a `with`, an `except` or a `match` binds: runtime data.
        return NOTHING

    def _get_comprehension(
        self, definition: nodes.AssignName
    ) -> nodes.Comprehension | None:
        parent = definition.parent
        while isinstance(parent, (nodes.Tuple, nodes.List, nodes.Starred)):
            parent = parent.parent
        return parent if isinstance(parent, nodes.Comprehension) else None

    def _is_target_of(self, definition: nodes.AssignName, target: nodes.NodeNG) -> bool:
        return any(
            node is definition for node in target.nodes_of_class(nodes.AssignName)
        )

    def _measure_unpacked(
        self,
        definition: nodes.AssignName,
        value: nodes.NodeNG | None,
        function: _Function | None,
        *,
        of_elements: bool,
    ) -> Measure:
        """What a target gets from `value`, or from each of its elements. When the
        unpacked sequence literals can be seen, the target gets its own member of each;
        otherwise it may get as much as the whole value."""
        if value is None:
            return NOTHING
        whole = (
            self._measure_element(value, function)
            if of_elements
            else self.measure(value, function)
        )
        target = definition.parent
        if not isinstance(target, _SEQUENCES):
            return whole
        rows = self._get_unpacked_rows(value, of_elements=of_elements)
        index = next(i for i, member in enumerate(target.elts) if member is definition)
        if not rows or any(len(row.elts) != len(target.elts) for row in rows):
            return whole
        return _longest(
            self.measure(member, self._in_own_function(row, function))
            for row in rows
            for member in _only_nodes([row.elts[index]])
        )

    def _get_unpacked_rows(
        self, value: nodes.NodeNG, *, of_elements: bool
    ) -> list[nodes.Tuple | nodes.List]:
        """The sequence literals `value` may be or, with `of_elements`, those its
        elements may be; empty unless every candidate is a sequence literal."""
        if isinstance(value, nodes.Subscript) and not of_elements:
            candidates: list[nodes.NodeNG] = []
            for container in self._get_containers(value.value):
                if isinstance(container, nodes.Dict):
                    candidates.extend(_get_values_at(container, value.slice))
                else:
                    candidates.extend(_only_nodes(container.elts))
        elif of_elements:
            candidates = [
                member
                for container in self._get_containers(value)
                if not isinstance(container, nodes.Dict)
                for member in _only_nodes(container.elts)
            ]
        else:
            candidates = [*self._get_containers(value)]
        rows = [c for c in candidates if isinstance(c, _SEQUENCES)]
        return rows if len(rows) == len(candidates) else []

    def _measure_attribute(
        self, node: nodes.Attribute, function: _Function | None
    ) -> Measure:
        """A module's or class's attribute holds what it is assigned; an attribute of
        any other value, as much as the whole value."""
        owners = [
            owner
            for owner in self._get_definitions(node.expr)
            if isinstance(owner, (nodes.Module, nodes.ClassDef))
        ]
        if not owners:
            return self.measure(node.expr, function)
        definitions = self._get_definitions(node)
        if not definitions and any(
            isinstance(owner, nodes.Module) and self._is_first_party(owner)
            for owner in owners
        ):
            # A name the repository's own module does not bind: one of a submodule
            # that cannot be loaded, or one bound out of sight.
            blind_spot = (
                f"{node.as_string()} at {self._get_place(node)} cannot be followed"
            )
            return Measure(blind_spots=frozenset({blind_spot}))
        return _longest(
            self._measure_binding(definition, None)
            for definition in definitions
            if isinstance(definition, nodes.AssignName)
            and self._is_first_party(definition)
        )

    def _is_file_read(self, call: nodes.Call) -> bool:
        func = call.func
        if isinstance(func, nodes.Attribute):
            return func.attrname in FILE_READING_METHOD_NAMES
        return isinstance(func, nodes.Name) and self._get_defined_name(func) == "open"

    def _measure_call(self, call: nodes.Call, function: _Function | None) -> Measure:
        func = call.func
        if self._find_class(func, [LongText]) is not None:
            text = self.measure(call.args[0], function) if call.args else NOTHING
            return text + Measure(stray_overrides=frozenset({self._get_place(call)}))
        if (callee := self._get_callee(func)) is not None:
            returns = self._summarize(callee.function).returns
            return returns.bind(
                self._bind_arguments(callee, call, function, at_site=False)
            )
        if self._is_file_read(call):
            return Measure(
                blind_spots=frozenset({f"it reads a file at {self._get_place(call)}"})
            )
        # A method of a string (`join`, `format`), or a callee out of sight: what
        # goes in may come out.
        receiver = (
            self.measure(func.expr, function)
            if isinstance(func, nodes.Attribute)
            else NOTHING
        )
        return receiver + _total(
            self.measure(argument, function) for argument in _get_arguments(call)
        )

    def _get_override(
        self, node: nodes.NodeNG
    ) -> tuple[nodes.NodeNG | None, int] | None:
        """The text and the stated length of a `LongText(text, chars=N)` call, if
        `node` is one whose length is a whole number written out, or a name of
        one."""
        if (
            not isinstance(node, nodes.Call)
            or self._find_class(node.func, [LongText]) is None
        ):
            return None
        stated = [
            keyword.value
            for keyword in node.keywords
            if keyword.arg == OVERRIDE_CHARS_KEYWORD
        ]
        stated_length = self._get_literal_int(stated[0]) if stated else None
        if stated_length is None:
            return None
        return (node.args[0] if node.args else None), stated_length

    def _get_literal_int(self, node: nodes.NodeNG) -> int | None:
        if (value := _get_int(node)) is not None:
            return value
        values = {
            _get_int(self._get_assigned_value(definition))
            for definition in self._get_definitions(node)
        }
        return values.pop() if len(values) == 1 else None

    def _measure_argument(
        self, node: nodes.NodeNG, function: _Function | None, *, at_site: bool
    ) -> Measure:
        """At a call site, a `LongText` wrapping the whole argument is allowed, so
        the text inside it is what gets measured."""
        if at_site and (override := self._get_override(node)) is not None:
            return self.measure(override[0], function)
        return self.measure(node, function)

    def _iter_passed(
        self,
        callee: _Callee,
        call: nodes.Call,
        function: _Function | None,
        *,
        at_site: bool,
    ) -> Iterator[tuple[str | None, bool, Measure]]:
        """Yield each argument the call passes as (parameter, passed by name, measure).
        The parameter is `None` when the argument matches none by position or name.
        Arguments a `partial` bound come first."""
        positional, keyword_only = _get_params(callee.function)
        passed = [
            *((arg, written_in, False) for arg, written_in in callee.bound_args),
            *((arg, function, at_site) for arg in call.args),
        ]
        for index, (argument, written_in, is_at_site) in enumerate(passed):
            is_for_param = index < len(positional) and not isinstance(
                argument, nodes.Starred
            )
            yield (
                positional[index] if is_for_param else None,
                False,
                self._measure_argument(argument, written_in, at_site=is_at_site),
            )
        named = [
            *(
                (name, value, written_in, False)
                for name, value, written_in in callee.bound_keywords
            ),
            *(
                (keyword.arg, keyword.value, function, at_site)
                for keyword in call.keywords
            ),
        ]
        for name, value, written_in, is_at_site in named:
            yield (
                name if name in positional or name in keyword_only else None,
                True,
                self._measure_argument(value, written_in, at_site=is_at_site),
            )

    def _bind_arguments(
        self,
        callee: _Callee,
        call: nodes.Call,
        function: _Function | None,
        *,
        at_site: bool,
    ) -> dict[str, Measure]:
        """What the call passes for each parameter of the callee; a parameter it
        leaves out takes its default."""
        arguments = callee.function.args
        positional, keyword_only = _get_params(callee.function)
        measure_by_param: dict[str, Measure] = {}
        # Arguments that match no parameter, by position and by name: more than the
        # callee names, or a spread (`*args`, `**kwargs`).
        extra = {False: NOTHING, True: NOTHING}
        for param, is_named, measure in self._iter_passed(
            callee, call, function, at_site=at_site
        ):
            if param is None:
                extra[is_named] += measure
            else:
                measure_by_param[param] = measure
        defaults = dict(
            zip(reversed(positional), reversed(arguments.defaults or ()), strict=False)
        ) | {
            name: default
            for name, default in zip(
                keyword_only, arguments.kw_defaults or (), strict=False
            )
            if default is not None
        }
        for name, default in defaults.items():
            if name not in measure_by_param:
                measure_by_param[name] = self.measure(default, None)
        # A catch-all takes the extra arguments of its kind. Extras no catch-all takes
        # are spread over the parameters, since any of them may receive them.
        spread = NOTHING
        for catch_all, is_named in ((arguments.vararg, False), (arguments.kwarg, True)):
            if catch_all:
                measure_by_param[catch_all] = extra[is_named]
            else:
                spread += extra[is_named]
        for name in (*positional, *keyword_only):
            measure_by_param[name] = measure_by_param.get(name, NOTHING) + spread
        return measure_by_param

    def _get_own_calls(self, scope: nodes.NodeNG) -> Iterator[nodes.Call]:
        """The calls in a scope's own body, skipping the bodies of the functions and
        classes nested in it."""
        for child in _get_children(scope):
            if isinstance(child, _OWN_SCOPES):
                continue
            if isinstance(child, nodes.Call):
                yield child
            yield from self._get_own_calls(child)

    def _get_stated_lengths(self, arguments: Iterable[nodes.NodeNG]) -> frozenset[int]:
        """What the `LongText`s among whole arguments state for the length."""
        return frozenset(
            override[1]
            for argument in arguments
            if (override := self._get_override(argument)) is not None
        )

    def _get_sink_site(
        self,
        target: Target,
        call: nodes.Call,
        texts: Sequence[nodes.NodeNG],
        function: _Function | None,
    ) -> Site:
        return Site(
            target,
            self._get_place(call),
            _total(
                self._measure_argument(text, function, at_site=True) for text in texts
            ),
            self._get_stated_lengths(texts),
        )

    def _get_sites(self, call: nodes.Call, function: _Function | None) -> list[Site]:
        """The messages a call writes: its own if it is a sink, or else those of the
        helper it calls that take their text from what it passes."""
        if self._is_exception_class(call.func):
            return [self._get_sink_site(ERROR_MESSAGE, call, call.args, function)]
        if (sink := self._find_class(call.func, TEXT_KEYWORD_SINKS)) is not None:
            texts = [
                keyword.value for keyword in call.keywords if keyword.arg == "text"
            ]
            return [
                self._get_sink_site(TEXT_KEYWORD_SINKS[sink], call, texts, function)
            ]
        if (site := self._get_unfollowed_sink_site(call)) is not None:
            return [site]
        if (callee := self._get_callee(call.func)) is None:
            return []
        measure_by_param = self._bind_arguments(callee, call, function, at_site=True)
        place = self._get_place(call)
        stated_lengths = self._get_stated_lengths(_get_arguments(call))
        return [
            Site(
                site.target,
                place,
                site.measure.bind(measure_by_param),
                stated_lengths,
                (*site.via, f"{callee.function.name}:{site.place.line}"),
            )
            for site in self._summarize(callee.function).sites
            # A message that takes nothing from its callers is checked where it
            # stands.
            if site.measure.coefs
        ]

    def _get_unfollowed_sink_site(self, call: nodes.Call) -> Site | None:
        """The site of a call to a sink class whose import cannot be followed, if any.

        Only an import of a module the check must be able to follow counts; the call's
        message is then a blind spot."""
        func = call.func
        imported = func
        while isinstance(imported, nodes.Attribute):
            imported = imported.expr
        if not isinstance(imported, nodes.Name):
            return None
        target_by_name: dict[str, Target] = {
            cls.__name__: target for cls, target in TEXT_KEYWORD_SINKS.items()
        }
        for definition in self._get_definitions(imported):
            if not isinstance(definition, (nodes.ImportFrom, nodes.Import)):
                continue
            name = (
                func.attrname
                if isinstance(func, nodes.Attribute)
                else definition.real_name(imported.name)
            )
            if (target := target_by_name.get(name)) is None:
                continue
            measure = self._measure_unresolved_import(definition)
            if measure.blind_spots:
                return Site(target, self._get_place(call), measure)
        return None

    def _summarize(self, function: _Function) -> _Summary:
        key = id(function)
        if key in self._summary_by_function_id:
            return self._summary_by_function_id[key]
        if key in self._functions_in_progress:
            # A function that calls itself: its other paths carry the text.
            return _Summary(NOTHING, ())
        self._functions_in_progress.add(key)
        try:
            if isinstance(function, nodes.FunctionDef):
                returns = _longest(
                    self.measure(statement.value, function)
                    for statement in function.nodes_of_class(
                        nodes.Return, skip_klass=_OWN_SCOPES
                    )
                )
            else:
                returns = self.measure(function.body, function)
            sites = tuple(
                site
                for call in self._get_own_calls(function)
                for site in self._get_sites(call, function)
            )
        finally:
            self._functions_in_progress.discard(key)
        summary = _Summary(returns, sites)
        self._summary_by_function_id[key] = summary
        return summary

    def get_sites(self) -> list[Site]:
        """Every message written under the paths, measured where it is written: at a
        sink, taking its function's parameters as runtime data, and at each call that
        passes text on to one."""
        sites: list[Site] = []
        for path in sorted(self._iter_source_files()):
            module = astroid.MANAGER.ast_from_file(str(path))
            for scope in (module, *module.nodes_of_class(nodes.ClassDef)):
                sites.extend(
                    site
                    for call in self._get_own_calls(scope)
                    for site in self._get_sites(call, None)
                )
            for function in module.nodes_of_class(_FUNCTIONS):
                sites.extend(self._summarize(function).sites)
        return sites

    def _iter_source_files(self) -> Iterator[Path]:
        for path in self.paths:
            if path.is_dir():
                yield from path.rglob("*.py")
            else:
                yield path


@contextmanager
def _on_import_path(root: Path) -> Generator[None]:
    """astroid follows imports along `sys.path`, and caches what it loads."""
    astroid.MANAGER.clear_cache()
    sys.path.insert(0, str(root))
    try:
        yield
    finally:
        sys.path.remove(str(root))
        astroid.MANAGER.clear_cache()


def get_sites(root: Path, paths: Sequence[Path]) -> list[Site]:
    """Every message written under `paths`, measured; `root` is the repository root."""
    root = root.resolve()
    with _on_import_path(root):
        return Analyzer(root, [path.resolve() for path in paths]).get_sites()


def get_problems(sites: Iterable[Site]) -> list[str]:
    """One line per problem, each once, in the order of the files."""
    return sorted({problem for site in sites for problem in site.get_problems()})


def main(argv: Sequence[str], root: Path) -> int:
    paths = [root / argument for argument in argv] or [root / "data"]
    problems = get_problems(get_sites(root, paths))
    for problem in problems:
        print(problem, file=sys.stderr)  # noqa: T201
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], Path.cwd()))
