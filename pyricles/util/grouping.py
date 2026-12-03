# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Iterable


def group_by[T, K: Hashable](
    items: Iterable[T], key: Callable[[T], K]
) -> dict[K, tuple[T, ...]]:
    """`items` by their `key`: the keys in order of first appearance, each with its
    items in order."""
    groups: dict[K, list[T]] = {}
    for item in items:
        groups.setdefault(key(item), []).append(item)
    return {group_key: tuple(group) for group_key, group in groups.items()}
