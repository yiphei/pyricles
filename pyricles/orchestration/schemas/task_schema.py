# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""A task schema defines one conversational task, with its instructions, input,
state, tools and automations. A node holds one (`NodeSchema`), or a graph of them."""

from functools import cached_property
from graphlib import CycleError, TopologicalSorter
from typing import TYPE_CHECKING, Literal, Self, cast, override

from pydantic import model_validator

from pyricles.llm import LLMConfigOverride
from pyricles.orchestration.schemas.automation import Automation
from pyricles.orchestration.schemas.condition import NodeCompletionCondition
from pyricles.orchestration.schemas.input_schema import (
    Input,
    check_input_schema,
)
from pyricles.orchestration.schemas.procedure_schema import (
    ProcedureSchemaBase,
)
from pyricles.orchestration.schemas.shown_fields import ShownFieldsDefinition
from pyricles.orchestration.schemas.state_schema import TaskStateSchema
from pyricles.orchestration.schemas.var_refs import (
    ContextVarRead,
    VarRefs,
    VarSource,
)
from pyricles.util.long_text import LimitedString

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from pyricles.orchestration.schemas.condition import AutomationCondition
    from pyricles.orchestration.schemas.var_refs import Computation

type InstructionsMaxChars = Literal[1500]


class TaskSchema(ProcedureSchemaBase[TaskStateSchema]):
    instructions: LimitedString[InstructionsMaxChars]
    # Built by the edge its node is entered by (`EdgeSchema.input_computation_def`).
    input_schema: type[Input] | None = None
    # Which fields of the input the model is shown in a visit; without one, every
    # field that is not hidden. The rest of the task reads the input whole.
    shown_input_fields_def: ShownFieldsDefinition | None = None
    # The root graph's tools this task offers, on top of its state tools; the root
    # graph holds their definitions.
    tool_names: frozenset[str] = frozenset()
    # The offered tools the model may not call: it sees their definitions, marked as
    # the system's to call, and a call of its own to one is refused. Only
    # `automations` call them.
    system_only_tool_names: frozenset[str] = frozenset()
    # The message sequences the conversation makes itself while in the task, tried in
    # this order. Each fires once per visit as soon as its condition holds, and again
    # as its refire policies say.
    automations: tuple[Automation, ...] = ()
    # The task is complete once it holds; checked each time the node is settled.
    # Without one, the node transitions once one of its edges holds, so each of them
    # needs a condition (`GraphSchema` checks). On an end node of the root graph it is
    # never acted on: completion only triggers a transition. An end node of an embedded
    # graph needs one when the graph's node has edges. It may read the task's input,
    # but not hold on it alone.
    completion_condition: NodeCompletionCondition | None = None
    # Layered over the conversation's own LLM config for every request made while in
    # this task; the task's values win, and what it leaves unset is inherited.
    llm: LLMConfigOverride | None = None
    # Whether a visit's requests show the task's earlier visits' tool calls (other than
    # state updates) and state updates, with their results; the current visit always
    # shows all of its own. Once either is off, an earlier visit's response with any
    # call loses its text, which never reached the customer.
    show_same_node_tool_calls: bool = True
    show_same_node_state_updates: bool = True

    @model_validator(mode="after")
    def _check_input_schema(self) -> Self:
        if self.input_schema is not None:
            check_input_schema(self.input_schema)
        return self

    @model_validator(mode="after")
    def _check_shown_input_fields(self) -> Self:
        definition = self.shown_input_fields_def
        if definition is None:
            return self
        label = self.shown_input_fields_label
        if self.input_schema is None:
            raise ValueError(f"{label} shows fields of an input the task does not take")
        if unknown_field_names := definition.showable_field_names - set(
            self.input_schema.get_field_names()
        ):
            raise ValueError(
                f"{label} names unknown input fields {sorted(unknown_field_names)}"
            )
        if hidden_field_names := (
            definition.showable_field_names & self.input_schema.get_hidden_field_names()
        ):
            raise ValueError(
                f"{label} names hidden input fields {sorted(hidden_field_names)}, "
                "which the model is never shown"
            )
        definition.check_arg_claims(
            computation_label=label,
            input_schema=self.input_schema,
            guaranteed_var_refs=VarRefs(),
        )
        return self

    @property
    def shown_input_fields_label(self) -> str:
        return f"The shown-input-fields function of {self.label}"

    @override
    def _get_input_schema(self) -> type[Input] | None:
        return self.input_schema

    @property
    @override
    def entry_var_ref_input_field_names(self) -> frozenset[str]:
        """The base's, and the input fields the shown-input-fields function reads,
        which runs as the task is entered too."""
        field_names = super().entry_var_ref_input_field_names
        if self.shown_input_fields_def is None:
            return field_names
        return field_names | frozenset(
            self.shown_input_fields_def.var_refs.get_names(VarSource.INPUT)
        )

    @override
    def _check_tool_call_var_refs(
        self, tool_names: Sequence[str], *, subject_label: str
    ) -> None:
        """Refuses calls to tools the task does not offer, an `update_state_*` tool
        among them: none is in `self.tool_names`."""
        if unknown_tool_names := set(tool_names) - self.tool_names:
            raise ValueError(
                f"{subject_label} reads calls to tools the node does not offer: "
                f"{sorted(unknown_tool_names)}"
            )

    @override
    def _get_completion_guaranteed_var_refs(self) -> VarRefs:
        if self.completion_condition is None:
            return VarRefs()
        return self.completion_condition.get_guaranteed_var_refs_when_held(
            self._var_refs_expander
        )

    @model_validator(mode="after")
    def _check_system_only_tools(self) -> Self:
        if unknown_tool_names := self.system_only_tool_names - self.tool_names:
            raise ValueError(
                f"Task {self.label} marks tools it does not offer as system-only: "
                f"{sorted(unknown_tool_names)}"
            )
        return self

    @model_validator(mode="after")
    def _check_automated_tools(self) -> Self:
        if unknown_tool_names := self.automated_tool_names - self.tool_names:
            raise ValueError(
                f"Automations of {self.label} call tools the node does not offer: "
                f"{sorted(unknown_tool_names)}"
            )
        return self

    def iter_conditions(
        self,
    ) -> Iterator[NodeCompletionCondition | AutomationCondition]:
        if self.completion_condition is not None:
            yield self.completion_condition
        for automation in self.automations:
            yield automation.condition

    @override
    def _iter_computations(self) -> Iterator[Computation]:
        if self.shown_input_fields_def is not None:
            yield self.shown_input_fields_def
        if self.completion_condition is not None:
            yield self.completion_condition
        for automation in self.automations:
            yield automation.condition
            yield automation.computation_def
        yield from super()._iter_computations()

    @cached_property
    def automation_by_id(self) -> Mapping[int, Automation]:
        return {a.id: a for a in self.automations}

    @model_validator(mode="after")
    def _check_automation_ids(self) -> Self:
        # An automation listed twice, or copied with its id: they would share firings.
        if len(self.automation_by_id) != len(self.automations):
            raise ValueError(f"Two automations of {self.label} share an id")
        return self

    @model_validator(mode="after")
    def _check_automation_cycles(self) -> Self:
        """Refuse automations that depend on each other in a cycle: one reads a tool
        another calls, directly or through a computed field. An automation reading its
        own tool through a computed field is a cycle of one; reading it directly is
        refused by the automation itself."""
        var_ref_tool_names_by_computed_field_name: Mapping[str, frozenset[str]] = (
            {}
            if self.state_schema is None
            else self.state_schema.var_ref_tool_names_by_computed_field_name
        )
        # By id: several automations may call the same tool.
        sorter = TopologicalSorter[int]()
        for automation in self.automations:
            var_ref_tool_names = set(automation.var_refs.get_names(VarSource.TOOL_CALL))
            for field_name in automation.var_refs.get_names(VarSource.STATE):
                var_ref_tool_names |= var_ref_tool_names_by_computed_field_name.get(
                    field_name, frozenset()
                )
            sorter.add(
                automation.id,
                *(
                    other_automation.id
                    for other_automation in self.automations
                    if var_ref_tool_names
                    & other_automation.computation_def.called_tool_names
                ),
            )
        try:
            sorter.prepare()
        except CycleError as e:
            # The cycle, as the sorter gives it, repeats its first automation at the
            # end.
            cycle_automation_ids = cast("list[int]", e.args[1])
            raise ValueError(
                f"Automations of {self.label} depend on each other in a cycle: "
                f"{
                    [
                        self.automation_by_id[i].get_label()
                        for i in cycle_automation_ids[:-1]
                    ]
                }"
            ) from None
        return self

    @cached_property
    def automated_tool_names(self) -> frozenset[str]:
        """The tools the conversation calls itself, canned or executed; the model may
        call them too unless they are system-only."""
        return frozenset(
            name
            for a in self.automations
            for name in a.computation_def.called_tool_names
        )

    @property
    @override
    def external_context_var_reads(self) -> tuple[ContextVarRead, ...]:
        return self.get_own_context_var_reads()

    @property
    @override
    def has_completion_condition(self) -> bool:
        return self.completion_condition is not None
