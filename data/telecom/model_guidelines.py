# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""Each agent model's own guideline clauses, keyed by its exact OpenRouter slug."""

from typing import Final

from pyricles.prompts.guidelines import GeneralClause
from pyricles.prompts.schema.guidelines import (
    AnchoredClause,
    InsertionPosition,
    ModelGuidelines,
    ModelGuidelinesBySlug,
)

MODEL_GUIDELINES_BY_SLUG: Final[ModelGuidelinesBySlug] = {
    # After a record, Haiku opens most replies with "Thank you, that's recorded". The
    # clause is Haiku's alone: in the shared background it kept another model from
    # recording a number it had just found.
    "anthropic/claude-haiku-5.5": ModelGuidelines(
        clauses=(
            AnchoredClause(
                reference=GeneralClause.NEVER_MENTION_INTERNALS,
                position=InsertionPosition.AFTER,
                text=(
                    "never tell the customer that what they said is recorded or noted."
                ),
            ),
        )
    ),
}
