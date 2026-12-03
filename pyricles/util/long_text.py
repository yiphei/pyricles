# Copyright 2026 Yifei Yan
# SPDX-License-Identifier: Apache-2.0

"""Length limits on text the model reads, and their per-instance override.

A field annotated `LimitedString[<limit>]` holds a text no longer than the limit,
checked as the field is validated. A text that has good reason to be longer states
its own length, in place of the limit and to the character: `LongText` on a string,
or `long_docstring` on a class whose docstring is the text. A text within the limit
may not state one.
"""

from typing import TYPE_CHECKING, Annotated, Final, Self, TypeAliasType, get_args
from weakref import WeakKeyDictionary

from pydantic import ValidationInfo, ValidatorFunctionWrapHandler, WrapValidator

if TYPE_CHECKING:
    from collections.abc import Callable


class LongText(str):
    """A text that states its own length, `chars`. Whatever is made from it (`+`,
    an f-string) is a plain string again, so it wraps the final text.

    It does not check its own length. Where the text is built while a conversation
    runs, its value includes runtime data, so its source is measured instead. `chars`
    is then the length of the whole message the text ends up in, as
    `pyricles.lint.text_limits` counts it: the characters the author wrote, including
    a helper's own."""

    __slots__ = ("chars",)

    chars: int

    def __new__(cls, text: str, *, chars: int) -> Self:
        self = super().__new__(cls, text)
        self.chars = chars
        return self

    def __getnewargs_ex__(self) -> tuple[tuple[str], dict[str, int]]:
        # For copies and pickles, which rebuild it through `__new__`: pydantic
        # deep-copies the JSON schemas that hold one.
        return (str(self),), {"chars": self.chars}


def check_text_length(text: str, *, max_chars: int, subject_label: str) -> None:
    """Raise `ValueError` if `text` is longer than `max_chars`. A `LongText` must
    instead be longer than `max_chars` and exactly as long as it states."""
    if isinstance(text, LongText):
        if len(text) <= max_chars:
            raise ValueError(
                f"{subject_label} has {len(text)} characters, within its limit of "
                f"{max_chars}: it needs no LongText or long_docstring."
            )
        if len(text) != text.chars:
            raise ValueError(
                f"{subject_label} has {len(text)} characters, but the length stated "
                f"for it is {text.chars}."
            )
    elif len(text) > max_chars:
        raise ValueError(
            f"{subject_label} has {len(text)} characters, over its limit of "
            f"{max_chars}. Shorten it or, where its length is warranted, state its "
            "length: LongText(text, chars=...), or "
            "@long_docstring(chars=...) on the class of a docstring."
        )


# `LimitedString[<limit>]`, where the limit is a type alias of a number literal:
# `type InstructionsMaxChars = Literal[1500]`. The type checker sees plain `str`, so a
# text is passed as is; at runtime it is `str` with a validator. Since validation is
# the only check, a text set without it (`model_copy`, `model_construct`) is never
# measured.
if TYPE_CHECKING:
    type LimitedString[MaxCharsT: int] = str
else:

    class LimitedString:
        def __class_getitem__(cls, limit: TypeAliasType) -> object:
            (max_chars,) = get_args(limit.__value__)

            def check_and_keep(
                value: object,
                validate: ValidatorFunctionWrapHandler,
                info: ValidationInfo,
            ) -> str:
                validated: str = validate(value)
                # A strict `str` field turns a `LongText` into a plain string,
                # dropping its stated length, so the value given is kept as it is.
                text = value if isinstance(value, LongText) else validated
                check_text_length(
                    text,
                    max_chars=max_chars,
                    subject_label=info.field_name or "The text",
                )
                return text

            return Annotated[str, WrapValidator(check_and_keep)]


_DOCSTRING_CHARS: Final = WeakKeyDictionary[type, int]()


def long_docstring[ClassT: type](*, chars: int) -> Callable[[ClassT], ClassT]:
    """A class decorator stating the length of the class's docstring, where the
    model reads that docstring as the description of the type: a docstring cannot be
    a `LongText`. The length is that of the docstring with its indentation removed.
    It holds for the class alone: a subclass has its own docstring."""

    def mark(cls: ClassT) -> ClassT:
        _DOCSTRING_CHARS[cls] = chars
        return cls

    return mark


def get_docstring_chars(cls: type) -> int | None:
    return _DOCSTRING_CHARS.get(cls)
