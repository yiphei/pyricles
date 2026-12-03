# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""A conversation-graph runtime.

A conversation walks a `RootGraphSchema`: a graph of nodes joined by edges that may
branch and loop. Each node holds either a task, with its own instructions, tools and
optional typed state, or another graph. The agent sets a task's state fields, other
than computed ones, through generated `update_state_<field>` tools. Once the task's
completion condition holds, the fields its node promotes go into the graph's state,
and whichever of the node's edges holds picks the next node. A node is entered afresh
on every visit, with the graph's state as its context. A node without a completion
condition transitions as soon as one of its edges holds.

An edge that closes a loop resets the graph's state to what it was when the loop
began. Once it has been taken its maximum number of times it no longer holds, and an
edge whose condition uses `MaxTraversalsCondition` moves the conversation on.

A node may also take an input: typed values fixed when it is entered, which the edge it
is entered by builds from the node being left. The start node's input is the graph's
own.
"""

from pyricles.message.system_reminder import ReminderLifetime
from pyricles.orchestration.context import Context
from pyricles.orchestration.conversation import Conversation
from pyricles.orchestration.graph import (
    AnyNode,
    EdgeSelectionError,
    Graph,
    InputConstructionError,
    is_graph_node,
    is_task_node,
)
from pyricles.orchestration.node import Node, PromotionError
from pyricles.orchestration.procedure import (
    AnyProcedure,
    Procedure,
    ShownFieldsError,
)
from pyricles.orchestration.schemas.automation import (
    Automation,
    AutomationDefinition,
    AutoMessage,
    AutoMessageSequence,
    AutoModelRequestArgs,
    AutoSystemReminder,
    AutoText,
    AutoToolCall,
    AutoToolCalls,
)
from pyricles.orchestration.schemas.condition import (
    AndCondition,
    AutomationCondition,
    ContextCondition,
    InputCondition,
    MaxTraversalsCondition,
    NodeCompletionCondition,
    NodeEntryCondition,
    OrCondition,
    RefirePolicy,
    StateCondition,
    ToolCallCondition,
    all_defined,
)
from pyricles.orchestration.schemas.edge_schema import EdgeSchema
from pyricles.orchestration.schemas.field import FieldMarks
from pyricles.orchestration.schemas.function_definition import FunctionDefinition
from pyricles.orchestration.schemas.graph_schema import GraphSchema
from pyricles.orchestration.schemas.input_schema import (
    Input,
    InputComputationDefinition,
)
from pyricles.orchestration.schemas.node_schema import NodeSchema
from pyricles.orchestration.schemas.root_graph_schema import RootGraphSchema
from pyricles.orchestration.schemas.shown_fields import ShownFieldsDefinition
from pyricles.orchestration.schemas.state_schema import (
    ComputedStateField,
    FieldSeq,
    GraphStateSchema,
    StateField,
    StateSchemaBase,
    TaskStateSchema,
    ValidationDefinition,
)
from pyricles.orchestration.schemas.state_update import (
    PromotionDefinition,
    StateUpdate,
)
from pyricles.orchestration.schemas.task_schema import TaskSchema
from pyricles.orchestration.schemas.tool_call_visibility import (
    ToolCallVisibility,
)
from pyricles.orchestration.schemas.tool_schema import ToolSchema
from pyricles.orchestration.schemas.var_refs import VarRef, VarSource
from pyricles.orchestration.state import (
    GraphStateManager,
    StateManagerBase,
    StateUpdateError,
    TaskStateManager,
    ToolCallMismatchError,
)
from pyricles.orchestration.task import Task
from pyricles.orchestration.tool_calls import ToolCallLog, ToolCallRecord
from pyricles.orchestration.tools import build_root_toolset
from pyricles.util.long_text import LongText, long_docstring

__all__ = [
    "AndCondition",
    "AnyNode",
    "AnyProcedure",
    "AutoMessage",
    "AutoMessageSequence",
    "AutoModelRequestArgs",
    "AutoSystemReminder",
    "AutoText",
    "AutoToolCall",
    "AutoToolCalls",
    "Automation",
    "AutomationCondition",
    "AutomationDefinition",
    "ComputedStateField",
    "Context",
    "ContextCondition",
    "Conversation",
    "EdgeSchema",
    "EdgeSelectionError",
    "FieldMarks",
    "FieldSeq",
    "FunctionDefinition",
    "Graph",
    "GraphSchema",
    "GraphStateManager",
    "GraphStateSchema",
    "Input",
    "InputComputationDefinition",
    "InputCondition",
    "InputConstructionError",
    "LongText",
    "MaxTraversalsCondition",
    "Node",
    "NodeCompletionCondition",
    "NodeEntryCondition",
    "NodeSchema",
    "OrCondition",
    "Procedure",
    "PromotionDefinition",
    "PromotionError",
    "RefirePolicy",
    "ReminderLifetime",
    "RootGraphSchema",
    "ShownFieldsDefinition",
    "ShownFieldsError",
    "StateCondition",
    "StateField",
    "StateManagerBase",
    "StateSchemaBase",
    "StateUpdate",
    "StateUpdateError",
    "Task",
    "TaskSchema",
    "TaskStateManager",
    "TaskStateSchema",
    "ToolCallCondition",
    "ToolCallLog",
    "ToolCallMismatchError",
    "ToolCallRecord",
    "ToolCallVisibility",
    "ToolSchema",
    "ValidationDefinition",
    "VarRef",
    "VarSource",
    "all_defined",
    "build_root_toolset",
    "is_graph_node",
    "is_task_node",
    "long_docstring",
]
