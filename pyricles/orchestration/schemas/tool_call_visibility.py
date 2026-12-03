# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""Which nodes see which other nodes' earlier tool calls.

A node's requests keep the tool calls of its own schema and drop every other node's. A
graph may widen that for a viewer node of its own (`ToolCallVisibility`): the calls of
the source nodes it names are kept too, except their state updates. A node holding a
graph, as viewer or source, stands for every task inside it, at any depth. The root
resolves both per task (`VisibleToolCalls`).
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Self

from pydantic import Field, model_validator

from pyricles.orchestration.schemas.node_schema import NodeSchema
from pyricles.orchestration.schemas.state_tool_names import (
    is_state_tool_name,
)
from pyricles.orchestration.schemas.tool_schema import ToolSchema
from pyricles.util.pydantic import DefaultBaseModel

if TYPE_CHECKING:
    from pyricles.message.history import ToolNameFilter


class ToolCallVisibility(DefaultBaseModel):
    """`viewer` sees the earlier tool calls of each of `sources`; all are nodes of the
    declaring graph."""

    viewer: NodeSchema
    sources: tuple[NodeSchema, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_sources(self) -> Self:
        seen_source_node_schema_ids: set[int] = set()
        for source in self.sources:
            if source.id == self.viewer.id:
                raise ValueError(
                    f"Node {self.viewer.label} names itself as a source of tool calls; "
                    "a node's own calls are governed by its tasks' "
                    "show_same_node_* flags"
                )
            if source.id in seen_source_node_schema_ids:
                raise ValueError(
                    f"Node {self.viewer.label} names {source.label} as a source of "
                    "tool calls more than once"
                )
            seen_source_node_schema_ids.add(source.id)
        return self


class VisibleToolCalls(DefaultBaseModel):
    """What one task sees of the tool calls made outside its current visit, its own
    earlier visits' and other nodes', resolved by the root."""

    # The task's node, by the id the history keys nodes by.
    viewer_node_schema_id: int
    # The task's own flags (`TaskSchema`), for its earlier visits.
    show_same_node_tool_calls: bool
    show_same_node_state_updates: bool
    # The tools each source task offers, by the task node's id.
    tool_names_by_source_node_schema_id: Mapping[int, frozenset[str]] = {}
    # The sources' tools the task does not offer itself, in the root's order; its
    # prompt shows them so the model can read calls to tools it cannot make.
    source_tool_schemas: tuple[ToolSchema, ...] = ()

    @property
    def source_node_schema_ids(self) -> frozenset[int]:
        return frozenset(self.tool_names_by_source_node_schema_id)

    def get_tool_name_filter(self, node_schema_id: int) -> ToolNameFilter:
        """The filter for a visit to `node_schema_id` other than the current one: an
        earlier visit of the task itself goes by its flags; a source shows the calls
        to its tools; any other node shows none."""
        if node_schema_id != self.viewer_node_schema_id:
            return self.tool_names_by_source_node_schema_id.get(
                node_schema_id, frozenset()
            ).__contains__
        if self.show_same_node_tool_calls and self.show_same_node_state_updates:
            return None
        return lambda tool_name: (
            self.show_same_node_state_updates
            if is_state_tool_name(tool_name)
            else self.show_same_node_tool_calls
        )
