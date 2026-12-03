# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

from collections import Counter
from dataclasses import dataclass, field


@dataclass
class WriteCounter:
    """Per name (a state's field, or a tool-call log's tool), its writes and its
    changes: the writes that left a different value than before. The owner decides
    what counts as a write and as a different value."""

    _write_count_by_name: Counter[str] = field(init=False, default_factory=Counter[str])
    _change_count_by_name: Counter[str] = field(
        init=False, default_factory=Counter[str]
    )

    def record(self, name: str, *, changed: bool) -> None:
        self._write_count_by_name[name] += 1
        if changed:
            self._change_count_by_name[name] += 1

    def get_write_count(self, name: str) -> int:
        return self._write_count_by_name[name]

    def get_change_count(self, name: str) -> int:
        return self._change_count_by_name[name]
