# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

from collections import defaultdict
from itertools import count

from pydantic import BaseModel, PrivateAttr, computed_field

_id_counter_by_owner_cls: defaultdict[type, count[int]] = defaultdict(count)


class IdMixin(BaseModel):
    """Gives each object an id, numbered from 0 in creation order.

    A class that lists `IdMixin` as a direct base owns one counter, shared by its
    subclasses so their ids never collide. Subclasses overriding `model_post_init`
    must call `super()`. A plain `BaseModel` with no config, so it composes with any
    project base.
    """

    _id: int = PrivateAttr()

    def model_post_init(self, context: object, /) -> None:
        super().model_post_init(context)
        owner = next(c for c in type(self).__mro__ if IdMixin in c.__bases__)
        self._id = next(_id_counter_by_owner_cls[owner])

    @computed_field
    @property
    def id(self) -> int:
        return self._id
