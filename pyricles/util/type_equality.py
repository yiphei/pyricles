# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

from types import UnionType
from typing import Annotated, Literal, TypeAliasType, cast, get_args, get_origin

from pydantic.fields import FieldInfo


def are_same_type(
    a: object, b: object, seen_id_pairs: frozenset[tuple[int, int]] = frozenset()
) -> bool:
    """Whether `a` and `b` are one type, however each is written: a `type` alias
    stands for its value, a union's members are in any order, and a pydantic `Field`
    among an `Annotated`'s extras is compared by what it sets (Python's `==` tells two
    `Field(...)` apart whatever they hold).

    Things that look alike but are separate objects still compare as different
    types: classes, functions (such as validators), a constraint written two ways
    (`Field(ge=0)`, `Ge(0)`), and a generic alias applied versus its value written
    out. Declare such types once and reuse them.
    """
    while isinstance(a, TypeAliasType):
        a = cast("object", a.__value__)
    while isinstance(b, TypeAliasType):
        b = cast("object", b.__value__)
    # A recursive alias leads back to a pair already being compared.
    id_pair = (id(a), id(b))
    if a == b or id_pair in seen_id_pairs:
        return True
    seen_id_pairs |= {id_pair}
    origin_a, origin_b = get_origin(a), get_origin(b)
    args_a: tuple[object, ...] = get_args(a)
    args_b: tuple[object, ...] = get_args(b)
    # Literals are compared with `==` alone, which ignores member order. Comparing
    # them member by member would equate `Literal[1]` with `Literal[True]`.
    if (
        origin_a is None
        or origin_a != origin_b
        or origin_a is Literal
        or len(args_a) != len(args_b)
    ):
        return False
    if origin_a is Annotated:
        return are_same_type(args_a[0], args_b[0], seen_id_pairs) and all(
            x == y
            or (
                isinstance(x, FieldInfo)
                and isinstance(y, FieldInfo)
                and _are_same_field_info(x, y)
            )
            for x, y in zip(args_a[1:], args_b[1:], strict=True)
        )
    if origin_a is UnionType:
        return all(
            any(are_same_type(x, y, seen_id_pairs) for y in others)
            for members, others in ((args_a, args_b), (args_b, args_a))
            for x in members
        )
    return all(
        are_same_type(x, y, seen_id_pairs) for x, y in zip(args_a, args_b, strict=True)
    )


def _are_same_field_info(a: FieldInfo, b: FieldInfo) -> bool:
    for slot in FieldInfo.__slots__:
        if slot.startswith("_") or slot == "metadata":
            continue
        if cast("object", getattr(a, slot)) != cast("object", getattr(b, slot)):
            return False
    metadata_a: list[object] = a.metadata
    metadata_b: list[object] = b.metadata
    # Pydantic holds some constraints (`pattern`, `decimal_places`) in an object
    # equal only to itself, so these are compared by class and attributes.
    return len(metadata_a) == len(metadata_b) and all(
        x == y
        or (
            type(x) is type(y)
            and (held := cast("object", getattr(x, "__dict__", None))) is not None
            and held == cast("object", getattr(y, "__dict__", None))
        )
        for x, y in zip(metadata_a, metadata_b, strict=True)
    )
