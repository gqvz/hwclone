"""Character alphabet for the synthesis model.

Encoding (fixed contract, shared with the data module's compat code):
``0 = <pad>``, ``1 = <unk>``, printable ASCII 32..126 -> 2..96 (``ord(c) - 30``).
"""

from __future__ import annotations

PAD = 0
UNK = 1
_FIRST, _LAST = 32, 126
_OFFSET = 30


class Alphabet:
    """Maps text <-> integer ids. Size is 97 (pad + unk + 95 printable ASCII)."""

    pad_id = PAD
    unk_id = UNK

    @property
    def size(self) -> int:
        return _LAST - _FIRST + 1 + 2

    def encode(self, text: str) -> list[int]:
        return [ord(c) - _OFFSET if _FIRST <= ord(c) <= _LAST else UNK for c in text]

    def decode(self, ids) -> str:
        out = []
        for i in ids:
            i = int(i)
            if i == PAD:
                continue
            out.append("□" if i == UNK or not (2 <= i < self.size) else chr(i + _OFFSET))
        return "".join(out)

    def to_dict(self) -> dict:
        return {"kind": "ascii32-126", "size": self.size, "pad": PAD, "unk": UNK}

    @classmethod
    def from_dict(cls, d: dict) -> Alphabet:
        if d.get("kind") != "ascii32-126":
            raise ValueError(f"unsupported alphabet {d!r}")
        return cls()

    def __len__(self) -> int:
        return self.size
