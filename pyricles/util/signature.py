# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""Checks on a callable's signature, run when a schema holding it is built.

The checked callables are called with keyword arguments only, so each of their
parameters must be one a keyword argument fills: none positional-only, no `*args`.
"""

import inspect
from annotationlib import Format, ForwardRef, get_annotations
from functools import partial
from typing import TYPE_CHECKING, Unpack, cast, get_args, get_origin

from pyricles.util.undefined import is_expected_type, is_undefinable_type

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Sequence


def check_takes_exactly_kwargs(
    func: Callable[..., object], arg_names: Sequence[str], *, name_kind: str
) -> None:
    """Raise `ValueError` unless `arg_names` are distinct and `func` takes exactly them
    as keyword arguments: a parameter it has besides them would never receive an
    argument. The keywords a `functools.partial` binds count as taken."""
    if len(set(arg_names)) != len(arg_names):
        raise ValueError(f"Duplicate {name_kind} names: {list(arg_names)}")
    signature = _get_signature(func)
    _check_binds(signature, arg_names, name_kind=name_kind)
    _check_all_filled(
        signature, [*arg_names, *_get_bound_keywords(func)], name_kind=name_kind
    )


def check_takes_any_kwargs(
    func: Callable[..., object],
    declared_arg_names: Collection[str],
    required_arg_names: Sequence[str],
    *,
    name_kind: str,
) -> None:
    """Raise `ValueError` unless `func` takes `**kwargs` and each of its other
    parameters is taken by keyword, is named in `declared_arg_names`, and has a
    default unless it is in `required_arg_names`. The name check catches typos:
    `**kwargs` would swallow the argument a misspelled parameter was meant to get."""
    signature = _get_signature(func)
    if not any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()
    ):
        raise ValueError(
            f"Function does not take **kwargs, yet any {name_kind} may be sent"
        )
    _check_all_filled(signature, declared_arg_names, name_kind=name_kind)
    _check_binds(signature, required_arg_names, name_kind=name_kind)


def get_undefinable_arg_names(
    func: Callable[..., object], arg_names: Iterable[str], *, name_kind: str
) -> frozenset[str]:
    """The `arg_names` that `func` can take unset, because their parameter admits
    `Undefined` (`is_undefinable_type`). A name is looked up as its own parameter,
    else in `**kwargs`, whose `Unpack[SomeTypedDict]` annotation is read per key. A
    name taken by an unannotated `**kwargs`, or by one whose `TypedDict` lacks it,
    does not admit `Undefined`.

    Annotations are evaluated leaving unresolved what was imported for type checking
    only. Raises `ValueError` when that leaves the answer unknown: an unresolved part
    naming `Undefined` or `Undefinable`, or an unresolved `TypedDict`."""
    return _get_arg_names_annotated_as(
        func, arg_names, is_undefinable_type, name_kind=name_kind
    )


def get_expected_arg_names(
    func: Callable[..., object], arg_names: Iterable[str], *, name_kind: str
) -> frozenset[str]:
    """The `arg_names` whose parameter of `func` is marked `Expected[...]`
    (`is_expected_type`). Annotations are read as in `get_undefinable_arg_names`, and
    `ValueError` is raised in the same cases, with `Expected` in place of `Undefined`
    and `Undefinable`."""
    return _get_arg_names_annotated_as(
        func, arg_names, is_expected_type, name_kind=name_kind
    )


def _get_arg_names_annotated_as(
    func: Callable[..., object],
    arg_names: Iterable[str],
    matches_annotation: Callable[[object], bool],
    *,
    name_kind: str,
) -> frozenset[str]:
    parameters = inspect.signature(func, annotation_format=Format.FORWARDREF).parameters
    kwargs_parameter = next(
        (p for p in parameters.values() if p.kind is inspect.Parameter.VAR_KEYWORD),
        None,
    )
    matching_arg_names: set[str] = set()
    for name in arg_names:
        parameter = parameters.get(name)
        if parameter is not None and parameter is not kwargs_parameter:
            annotation = cast("object", parameter.annotation)
        elif kwargs_parameter is not None:
            annotation = _get_kwargs_annotation(
                kwargs_parameter, name, name_kind=name_kind
            )
        else:
            continue
        try:
            if matches_annotation(annotation):
                matching_arg_names.add(name)
        except ValueError as e:
            raise ValueError(f"The parameter of {name_kind} {name!r}: {e}") from None
    return frozenset(matching_arg_names)


def _get_kwargs_annotation(
    kwargs_parameter: inspect.Parameter, name: str, *, name_kind: str
) -> object:
    """The annotation `kwargs_parameter` (`**kwargs`) gives `name`."""
    annotation = cast("object", kwargs_parameter.annotation)
    if get_origin(annotation) is not Unpack:
        return annotation
    typed_dict = cast("object", get_args(annotation)[0])
    if isinstance(typed_dict, ForwardRef | str):
        # `ValueError`, not `TypeError`: a schema validator raises it, which pydantic
        # reports as a `ValidationError`.
        raise ValueError(  # noqa: TRY004
            f"The parameter of {name_kind} {name!r} is in an `Unpack` of a TypedDict "
            "that cannot be resolved: import it at runtime"
        )
    return get_annotations(typed_dict, format=Format.FORWARDREF).get(
        name, inspect.Parameter.empty
    )


def _get_signature(func: Callable[..., object]) -> inspect.Signature:
    # Annotations stay unevaluated: a check may annotate with names imported only for
    # type checking.
    return inspect.signature(func, annotation_format=Format.STRING)


def _check_binds(
    signature: inspect.Signature, arg_names: Sequence[str], *, name_kind: str
) -> None:
    try:
        _ = signature.bind(**dict.fromkeys(arg_names))
    except TypeError as e:
        raise ValueError(
            f"Function does not accept the {name_kind}s {list(arg_names)}: {e}"
        ) from None


def _check_all_filled(
    signature: inspect.Signature, arg_names: Collection[str], *, name_kind: str
) -> None:
    """Raise `ValueError` unless a call with keyword arguments under `arg_names` can
    reach every parameter but `**kwargs`."""
    by_position_only = {
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.VAR_POSITIONAL,
    }
    if unreachable_parameter_names := [
        p.name
        for p in signature.parameters.values()
        if p.kind in by_position_only
        or (p.kind is not inspect.Parameter.VAR_KEYWORD and p.name not in arg_names)
    ]:
        raise ValueError(
            f"Function parameters {unreachable_parameter_names} take no {name_kind} "
            "by name"
        )


def _get_bound_keywords(func: Callable[..., object]) -> list[str]:
    keywords: list[str] = []
    while isinstance(func, partial):
        keywords.extend(func.keywords)
        func = func.func
    return keywords


def get_return_annotation(func: Callable[..., object]) -> object:
    """`func`'s return annotation, evaluated where its names resolve: a `ForwardRef`
    where one does not (a name imported for type checking only), and
    `inspect.Signature.empty` without one."""
    return cast(
        "object",
        inspect.signature(func, annotation_format=Format.FORWARDREF).return_annotation,
    )
