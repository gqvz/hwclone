"""Line samples from exports and a torch Dataset with padding collate."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from hwclone.data.alphabet_compat import get_alphabet
from hwclone.data.clean import clean_sample
from hwclone.data.lines import assign_text, split_lines
from hwclone.data.normalize import normalize_line
from hwclone.data.offsets import strokes_to_offsets
from hwclone.schema import Export
from hwclone.types import MODES, LineSample

MIN_LINE_POINTS = 8


def build_line_samples(
    exports: Iterable[Export], *, include: Sequence[str] = ("prose", "free")
) -> list[LineSample]:
    """Cut every prose/free sample into normalised, transcribed text lines.

    Prose uses ``prompt.lines`` when it matches the detected line count (D-5), free mode uses the
    typed ``transcript``. Lines without text or with fewer than 8 points are skipped.
    """
    out: list[LineSample] = []
    for exp in exports:
        for session in exp.sessions:
            for sample in session.samples:
                if sample.kind not in include or sample.status != "ok":
                    continue
                if sample.prompt.source_ref == "photo-import":
                    # Photo paths have inferred ordering and may cover only tagged portions.
                    continue
                if sample.kind == "free":
                    text = sample.transcript or ""
                    tl = None
                else:
                    text = sample.prompt.text
                    tl = sample.prompt.lines
                if not text.strip() and not tl:
                    continue
                strokes = clean_sample(sample, session)
                lines = split_lines(strokes)
                texts = assign_text(tl, text, lines)
                for i, (ln, tx) in enumerate(zip(lines, texts, strict=True)):
                    tx = tx.strip()
                    if not tx or sum(len(s) for s in ln) < MIN_LINE_POINTS:
                        continue
                    canon, info = normalize_line(ln)
                    off = strokes_to_offsets(canon)
                    out.append(
                        LineSample(
                            text=tx,
                            offsets=off,
                            mode=session.mode,
                            writer_id=session.writer_id,
                            source="user",
                            sample_id=f"{session.id}/{sample.id}#L{i}",
                            scale_mm=info.scale_mm,
                        )
                    )
    return out


class LineDataset(Dataset):
    """Torch dataset over :class:`LineSample`.

    Items are dicts of unpadded tensors; :meth:`collate` pads a list of them to
    ``{"offsets": (B,T,3) float32, "offset_mask": (B,T) float32 (1 = real),
    "chars": (B,U) long (0 = pad), "char_mask": (B,U) float32, "mode": (B,) long}``.
    ``mode`` indexes :data:`hwclone.types.MODES`. Characters use ``alphabet.encode`` (default:
    the model's Alphabet if importable, else :mod:`hwclone.data.alphabet_compat`).
    """

    def __init__(
        self, samples: Sequence[LineSample], alphabet: Any | None = None, max_len: int | None = None
    ):
        self.samples = [s for s in samples if len(s.offsets) > 0 and s.text]
        self.alphabet = alphabet or get_alphabet()
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        s = self.samples[i]
        off = np.asarray(s.offsets, dtype=np.float32)
        if self.max_len is not None:
            off = off[: self.max_len]
        return {
            "offsets": torch.from_numpy(off.copy()),
            "chars": torch.tensor(self.alphabet.encode(s.text), dtype=torch.long),
            "mode": torch.tensor(MODES.index(s.mode), dtype=torch.long),
        }

    @staticmethod
    def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        b = len(batch)
        t = max(x["offsets"].shape[0] for x in batch)
        u = max(x["chars"].shape[0] for x in batch)
        offsets = torch.zeros(b, t, 3, dtype=torch.float32)
        offset_mask = torch.zeros(b, t, dtype=torch.float32)
        chars = torch.zeros(b, u, dtype=torch.long)
        char_mask = torch.zeros(b, u, dtype=torch.float32)
        mode = torch.zeros(b, dtype=torch.long)
        for i, x in enumerate(batch):
            n, m = x["offsets"].shape[0], x["chars"].shape[0]
            offsets[i, :n] = x["offsets"]
            offset_mask[i, :n] = 1.0
            chars[i, :m] = x["chars"]
            char_mask[i, :m] = 1.0
            mode[i] = x["mode"]
        return {
            "offsets": offsets,
            "offset_mask": offset_mask,
            "chars": chars,
            "char_mask": char_mask,
            "mode": mode,
        }

    def loader(self, batch_size: int = 8, shuffle: bool = True, **kw: Any) -> Any:
        return torch.utils.data.DataLoader(
            self, batch_size=batch_size, shuffle=shuffle, collate_fn=self.collate, **kw
        )
