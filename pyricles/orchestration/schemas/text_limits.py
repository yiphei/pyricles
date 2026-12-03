# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""The limits, in characters, on the texts a schema declares for the model, and the
checks several schemas share.

A graph is meant to break its logic down into nodes, fields, conditions and the like;
a text long enough to hold that logic itself defeats the breakdown. A text with good
reason to be longer states its own length, to the character (`LongText`,
`long_docstring`).
"""

from typing import TYPE_CHECKING, Final

from pyricles.util.long_text import check_text_length

if TYPE_CHECKING:
    from collections.abc import Iterable

# A description inside the type of a state field or of an input's field: a class's
# docstring, or a `Field(description=...)` of one of its fields.
TYPE_DESCRIPTION_MAX_CHARS: Final = 200
# The authored text of an error a graph's function raises, which the model reads.
ERROR_MESSAGE_MAX_CHARS: Final = 400


def check_descriptions(
    descriptions: Iterable[tuple[tuple[str, ...], str]],
    *,
    max_chars: int,
    subject_label: str,
) -> None:
    """Raise `ValueError` if one of the descriptions of a JSON schema, each given with
    its path in it (`iter_schema_descriptions`), fails `check_text_length`."""
    for path, description in descriptions:
        check_text_length(
            description,
            max_chars=max_chars,
            subject_label=(
                f"The description at {'/'.join(path) or 'the top'} of the JSON "
                f"schema of {subject_label}"
            ),
        )
