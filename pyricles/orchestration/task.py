# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""A task as it runs (`Task`): one visit to a `TaskSchema`. Its state, tools, tool-call
log and automations are created together as its node is entered; a later visit to the
same schema starts its own."""

from typing import TYPE_CHECKING, assert_type, override

from pydantic import InstanceOf, PrivateAttr
from pydantic_ai.toolsets import AbstractToolset

from pyricles.orchestration.procedure import Procedure
from pyricles.orchestration.schemas.condition import (
    NodeEntryCondition,
    RefirePolicy,
    StateCondition,
    ToolCallCondition,
    evaluate_condition,
)
from pyricles.orchestration.schemas.task_schema import TaskSchema
from pyricles.orchestration.state import TaskStateManager
from pyricles.orchestration.tool_calls import ToolCallLog, ToolCallRecord
from pyricles.orchestration.tools import build_task_toolset

if TYPE_CHECKING:
    from pyricles.orchestration.schemas.automation import (
        Automation,
        AutoMessageSequence,
        AutoToolCall,
    )
    from pyricles.orchestration.schemas.condition import (
        AutomationCondition,
        RefireLeafCondition,
    )


class Task[DepsT](Procedure[TaskSchema, TaskStateManager]):
    # The root graph's tools; the task offers those its schema names.
    root_toolset: InstanceOf[AbstractToolset[DepsT]]
    _toolset: AbstractToolset[DepsT] = PrivateAttr()
    _tool_call_log: ToolCallLog = PrivateAttr(default_factory=ToolCallLog)
    # The automations that fired in this visit, by id, each with its refire count as
    # it last fired. An automation's `NodeEntryCondition` holds until it is in here.
    _refire_count_at_last_firing_by_automation_id: dict[int, int] = PrivateAttr(
        default_factory=dict[int, int]
    )
    _shown_input_field_names: frozenset[str] | None = PrivateAttr()

    @override
    def model_post_init(self, validation_context: object, /) -> None:
        super().model_post_init(validation_context)
        definition = self.schema.shown_input_fields_def
        self._shown_input_field_names = (
            None
            if definition is None
            else self.run_shown_fields_def(
                definition, computation_label=self.schema.shown_input_fields_label
            )
        )
        self._toolset = build_task_toolset(
            self.root_toolset,
            self.schema.tool_names,
            self._state_manager,
            self._record_tool_call,
            system_only_tool_names=self.schema.system_only_tool_names,
        )

    @property
    @override
    def label(self) -> str:
        return f"Task {self.schema.label}"

    @override
    def _create_state_manager(self) -> TaskStateManager | None:
        state_schema = self.schema.state_schema
        if state_schema is None:
            return None
        return TaskStateManager(state_schema, self.resolve_var_ref)

    def _record_tool_call(self, call: ToolCallRecord) -> None:
        self._tool_call_log.record(call)
        # Before the conversation checks whether the node transitions, so completion
        # and edges see the fields computed from the call.
        if self._state_manager is not None:
            self._state_manager.handle_tool_call(call)

    @property
    def shown_input_field_names(self) -> frozenset[str] | None:
        """The input fields shown in this visit, chosen when the task was entered;
        `None` when the schema has no shown-fields function, so every field that is not
        hidden is shown."""
        return self._shown_input_field_names

    @property
    def toolset(self) -> AbstractToolset[DepsT]:
        return self._toolset

    @property
    def tool_calls(self) -> tuple[ToolCallRecord, ...]:
        return self._tool_call_log.calls

    @override
    def get_state_value(self, name: str) -> object:
        return self._get_nonnull_state_manager().get_value(name)

    @override
    def is_complete(self) -> bool:
        condition = self.schema.completion_condition
        return condition is None or evaluate_condition(condition, self.leaf_holds)

    @override
    def _get_latest_tool_call(self, tool_name: str) -> ToolCallRecord | None:
        return self._tool_call_log.get_latest_call(tool_name)

    @override
    def _get_latest_successful_tool_call(self, tool_name: str) -> ToolCallRecord | None:
        return self._tool_call_log.get_latest_successful_call(tool_name)

    def fire_next_automation(self) -> AutoMessageSequence | None:
        """Fire the first automation, in schema order, that is due, and return its
        sequence; `None` if none is due. An automation is due when its condition holds,
        its computation's required args are set, and it has not fired in this visit or
        one of its refire leaves (`RefirePolicy`) was triggered since it last fired. It
        is marked fired whatever becomes of the sequence. A sequence that calls a tool
        the automation does not declare is a bug in the schema and raises: unchecked,
        such a call could trigger the automation's own refire leaf and make it fire
        without end."""
        for automation in self.schema.automations:
            refire_count = self._get_refire_count(automation)
            count_at_last_firing = (
                self._refire_count_at_last_firing_by_automation_id.get(automation.id)
            )
            if (
                count_at_last_firing is not None
                and refire_count <= count_at_last_firing
            ):
                continue
            # Until an automation first fires, the node counts as just entered for it:
            # its entry branch reads only the input and context, which never change in
            # the visit.
            if not self._automation_holds(
                automation.condition, on_node_entry=count_at_last_firing is None
            ):
                continue
            definition = automation.computation_def
            # Skip it without marking it fired, so it can fire once its args are set.
            kwargs = self.get_computation_kwargs_if_required_set(definition)
            if kwargs is None:
                continue
            self._refire_count_at_last_firing_by_automation_id[automation.id] = (
                refire_count
            )
            sequence = definition.func(**kwargs)
            if (
                undeclared_tool_names := sequence.called_tool_names
                - definition.called_tool_names
            ):
                raise ValueError(
                    f"{automation.get_label()} in {self.label} calls tools it does "
                    f"not declare: {sorted(undeclared_tool_names)}"
                )
            return sequence
        return None

    def _automation_holds(
        self, condition: AutomationCondition, *, on_node_entry: bool
    ) -> bool:
        """Whether `condition` holds; its `NodeEntryCondition`s hold as
        `on_node_entry` says."""
        return evaluate_condition(
            condition,
            lambda leaf: (
                on_node_entry
                if isinstance(leaf, NodeEntryCondition)
                else self.leaf_holds(leaf)
            ),
        )

    def _get_refire_count(self, automation: Automation) -> int:
        """The sum of what `automation`'s refire leaves count. Each count only grows, so
        the sum grows exactly when a leaf is triggered."""
        return sum(
            self._get_refire_leaf_count(leaf) for leaf in automation.refire_leaves
        )

    def _get_refire_leaf_count(self, leaf: RefireLeafCondition) -> int:
        """What `leaf`'s policy counts: the writes (or changes) of its fields, summed,
        or the successful calls (or changes) of its tool."""
        match leaf:
            case StateCondition():
                counter = self._get_nonnull_state_manager().write_counter
                names = leaf.field_names
            case _:
                _ = assert_type(leaf, ToolCallCondition[RefirePolicy | None])
                counter = self._tool_call_log.write_counter
                names = (leaf.tool_name,)
        get_count = (
            counter.get_write_count
            if leaf.refire_policy is RefirePolicy.ON_WRITE
            else counter.get_change_count
        )
        return sum(get_count(name) for name in names)

    def record_canned_call(self, auto_tool_call: AutoToolCall) -> None:
        """Log `auto_tool_call`, a canned pair, as a call that succeeded with its
        output, so that computed fields and `ToolCallCondition`s read it as they would
        an executed one."""
        self._record_tool_call(
            ToolCallRecord(
                tool_name=auto_tool_call.tool_name,
                arguments=auto_tool_call.arguments,
                output=auto_tool_call.output,
            )
        )
