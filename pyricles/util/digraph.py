# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""A directed graph over int node ids. Edges are not checked against `node_ids`."""

from collections import deque
from functools import cached_property
from typing import TYPE_CHECKING

from pyricles.util.pydantic import DefaultBaseModel

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping


class Digraph(DefaultBaseModel):
    # In declaration order, which `find_cycle` walks.
    node_ids: tuple[int, ...]
    # Each `(source, target)`, in declaration order.
    edges: tuple[tuple[int, int], ...]

    @cached_property
    def successor_ids_by_id(self) -> Mapping[int, tuple[int, ...]]:
        """Each node's successors, in edge order; a node without any is absent."""
        successor_ids_by_id: dict[int, list[int]] = {}
        for source_id, target_id in self.edges:
            successor_ids_by_id.setdefault(source_id, []).append(target_id)
        return {
            node_id: tuple(successor_ids)
            for node_id, successor_ids in successor_ids_by_id.items()
        }

    def get_successor_ids(self, node_id: int) -> tuple[int, ...]:
        return self.successor_ids_by_id.get(node_id, ())

    def get_reachable_ids(
        self, start_id: int, *, avoid_ids: Collection[int] = frozenset()
    ) -> frozenset[int]:
        """The ids of the nodes reachable from `start_id` (itself included) without
        entering `avoid_ids`."""
        if start_id in avoid_ids:
            return frozenset()
        reachable_ids = {start_id}
        queue = deque([start_id])
        while queue:
            for node_id in self.get_successor_ids(queue.popleft()):
                if node_id not in reachable_ids and node_id not in avoid_ids:
                    reachable_ids.add(node_id)
                    queue.append(node_id)
        return frozenset(reachable_ids)

    def reverse(self) -> Digraph:
        return Digraph(
            node_ids=self.node_ids,
            edges=tuple((target_id, source_id) for source_id, target_id in self.edges),
        )

    def without_edges(self, edges: Collection[tuple[int, int]]) -> Digraph:
        return Digraph(
            node_ids=self.node_ids,
            edges=tuple(edge for edge in self.edges if edge not in edges),
        )

    def find_back_edges(self, start_id: int) -> tuple[tuple[int, int], ...]:
        """The edges that close a loop, in edge order: those whose target lies on
        every path from `start_id` to their source, so that a walk from `start_id`
        has always been through the target before it takes the edge. Meaningful only
        if every node can be reached from `start_id`."""
        reachable_ids_avoiding_by_target_id = {
            target_id: self.get_reachable_ids(start_id, avoid_ids={target_id})
            for target_id in {target_id for _, target_id in self.edges}
        }
        return tuple(
            (source_id, target_id)
            for source_id, target_id in self.edges
            if source_id not in reachable_ids_avoiding_by_target_id[target_id]
        )

    def find_cycle(self) -> list[int] | None:
        """The ids along one cycle, in order, or `None` if there is none."""
        done_ids: set[int] = set()
        path_ids: list[int] = []

        def walk(node_id: int) -> list[int] | None:
            if node_id in done_ids:
                return None
            if node_id in path_ids:
                return path_ids[path_ids.index(node_id) :]
            path_ids.append(node_id)
            for successor_id in self.get_successor_ids(node_id):
                if (cycle_ids := walk(successor_id)) is not None:
                    return cycle_ids
            _ = path_ids.pop()
            done_ids.add(node_id)
            return None

        for node_id in self.node_ids:
            if (cycle_ids := walk(node_id)) is not None:
                return cycle_ids
        return None

    def is_on_cycle(self, node_id: int) -> bool:
        return any(
            node_id in self.get_reachable_ids(successor_id)
            for successor_id in self.get_successor_ids(node_id)
        )
