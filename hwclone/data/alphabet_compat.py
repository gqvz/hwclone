"""Character encoding used by the datasets.

Contract (must match ``hwclone.model.alphabet.Alphabet``): ``0 = <pad>``, ``1 = <unk>``,
printable ASCII 32..126 maps to ``2..96`` (``ord(c) - 30``). ``VOCAB_SIZE = 97``.
``get_alphabet()`` returns the model's :class:`Alphabet` when importable, else this internal one.
"""

from __future__ import annotations

PAD = 0
UNK = 1
FIRST_CHAR = 32
LAST_CHAR = 126
VOCAB_SIZE = 2 + (LAST_CHAR - FIRST_CHAR + 1)


class CompatAlphabet:
    pad = PAD
    unk = UNK
    size = VOCAB_SIZE

    def encode(self, text: str) -> list[int]:
        return [
            (ord(c) - FIRST_CHAR + 2) if FIRST_CHAR <= ord(c) <= LAST_CHAR else UNK for c in text
        ]

    def decode(self, ids: list[int]) -> str:
        return "".join(
            chr(i - 2 + FIRST_CHAR) if 2 <= i < VOCAB_SIZE else ("" if i == PAD else "?")
            for i in ids
        )

    def __len__(self) -> int:
        return VOCAB_SIZE


def get_alphabet() -> CompatAlphabet:
    """Return the model agent's ``Alphabet`` if available (it exposes ``encode``), else ours."""
    try:  # pragma: no cover - depends on the model package being present
        from hwclone.model.alphabet import Alphabet

        return Alphabet()
    except Exception:
        return CompatAlphabet()
