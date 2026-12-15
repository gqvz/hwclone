"""Small writer-local trajectory and neighbouring ink classifier. Never approves ink."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hwclone.data.gates import is_photo_import
from hwclone.model.bank import resample_stroke
from hwclone.schema import Export, Tag

LABELS = ("0", "θ", "Q", "4", "d", "?")
SHAPE = 68


def features(paths: dict[int, np.ndarray], ids: list[int]) -> np.ndarray:
    """Preserve pen direction and stroke boundaries; surrounding paths exclude the glyph."""
    ink = [paths[i] for i in ids]
    xy = np.concatenate(ink)
    center = (xy.min(0) + xy.max(0)) / 2
    wh = np.maximum(np.ptp(xy, axis=0), 1e-5)
    size = wh.max()
    # Equal slots per path, without interpolating across lifts.
    count = min(2, len(ink))
    trace = np.concatenate([resample_stroke(a, 32 // count) for a in ink[:count]])
    trace = (trace - center) / size
    middle = trace[np.abs(trace[:, 1]) < 0.18]
    crossing = np.any(abs(middle[:, 0]) < 0.22 * wh[0] / size)
    shape = np.r_[trace.ravel(), wh / size, count - 1, float(crossing)]
    grid = np.zeros((4, 10))
    neighbours = [v for i, v in paths.items() if i not in ids]
    if neighbours:
        local = (np.concatenate(neighbours) - center) / size
        bins = np.floor(local + [5, 2]).astype(int)
        x, y = bins.T
        keep = (x >= 0) & (x < 10) & (y >= 0) & (y < 4)
        grid[y[keep], x[keep]] = 0.25
    return np.r_[shape, grid.ravel()].astype(np.float32)


def examples(exports: Iterable[Export], writer: str):
    """No pseudo-label feedback: train only on explicit approvals by this writer."""
    seen = set()
    for export in exports:
        for session in export.sessions:
            if session.writer_id != writer:
                continue
            for sample in session.samples:
                if is_photo_import(sample) or sample.status != "ok" or sample.kind == "diagram":
                    continue
                paths = {s.id: np.asarray(s.points)[:, :2] for s in sample.strokes}
                for tag in sample.tags:
                    key = sample.id, tuple(sorted(tag.stroke_ids))
                    if (
                        tag.attrs.get("review") != "approved"
                        or "auto_verifier" in tag.attrs
                        or len(tag.identity) != 1
                        or len(tag.stroke_ids) > 2
                        or tag.unit_type not in {"word", "char", "symbol"}
                        or key in seen
                    ):
                        continue
                    seen.add(key)
                    label = tag.identity if tag.identity in LABELS else "?"
                    yield features(paths, tag.stroke_ids), label


@dataclass
class ContextModel:
    writer: str
    weights: list[np.ndarray]
    prototypes: np.ndarray
    targets: np.ndarray

    @classmethod
    def fit(cls, rows, writer: str, device: str = "auto") -> ContextModel:
        import torch
        from torch import nn

        from hwclone.model.device import select_device

        rows = list(rows)
        x = np.asarray([a for a, _ in rows], dtype=np.float32)
        y = np.array([LABELS.index(t) for _, t in rows], dtype=np.int64)
        counts = np.bincount(y, minlength=len(LABELS))
        if min(counts[0], counts[1], counts[-1]) < 3:
            raise ValueError("Need at least three approved zeros, thetas and other symbols.")
        target = select_device(device)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            net = nn.Sequential(nn.Linear(x.shape[1], 32), nn.Tanh(), nn.Linear(32, len(LABELS)))
        net.to(target)
        inputs = torch.from_numpy(x).to(target)
        labels = torch.from_numpy(y).to(target)
        weight = torch.tensor(1 / np.sqrt(counts.clip(1)), dtype=torch.float32, device=target)
        opt = torch.optim.AdamW(net.parameters(), lr=0.015)
        for _ in range(160):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(net(inputs), labels, weight)
            loss.backward()
            opt.step()
        return cls(writer, [p.detach().cpu().numpy() for p in net.parameters()], x[:, :SHAPE], y)

    def save(self, path: Path) -> None:
        with path.open("wb") as f:
            np.savez_compressed(
                f, *self.weights, writer=self.writer, x=self.prototypes, y=self.targets, version=1
            )

    @classmethod
    def load(cls, path: Path, writer: str) -> ContextModel:
        with np.load(path, allow_pickle=False) as data:
            if str(data["writer"]) != writer or data["version"] != 1:
                raise ValueError("Wrong writer or incompatible symbol model")
            return cls(writer, [data[f"arr_{i}"] for i in range(4)], data["x"], data["y"])

    def predict(self, x: np.ndarray, *, left: str = "", right: str = "") -> tuple[str, float]:
        a, b, c, d = self.weights
        logits = c @ np.tanh(a @ x + b) + d
        # A function argument may genuinely be zero. Require a visual crossbar too.
        if left.lower() in {"sin", "cos", "tan", "cot", "angle", "∠"} and x[SHAPE - 1]:
            logits[1] += 1.5
        if left.isdecimal() or right.isdecimal():
            logits[0] += 1.0
        prob = np.exp(logits - logits.max())
        best = int(prob.argmax())
        score = float(prob[best] / prob.sum())
        # Reject unfamiliar shapes even when the closed-set softmax is confident.
        refs = self.prototypes[self.targets == best]
        if len(refs) < 3 or np.min(np.linalg.norm(refs - x[:SHAPE], axis=1)) > 1.15:
            return "?", score
        if best == 1 and not x[SHAPE - 1]:
            return "?", score
        return LABELS[best], score


def suggest_symbols(tags: list[Tag], paths: dict[int, np.ndarray], model: ContextModel) -> int:
    """Use immutable line context so corrections cannot cascade."""
    original = [t.attrs.get("ocr_identity", t.identity) for t in tags]
    changes = 0
    for i, tag in enumerate(tags):
        if (
            tag.attrs.get("review") != "pending"
            or tag.attrs.get("recognizer") != "trocr"
            or tag.attrs.get("region") != "math"
            or "correction" in tag.attrs
            or len(tag.identity) != 1
            or len(tag.stroke_ids) > 2
        ):
            continue
        xy = np.concatenate([paths[h] for h in tag.stroke_ids])
        w, h = np.ptp(xy, axis=0)
        if len(xy) < 8 or not 0.18 * h < w < 1.3 * h:
            continue
        label, score = model.predict(
            features(paths, tag.stroke_ids),
            left=original[i - 1] if i else "",
            right=original[i + 1] if i + 1 < len(tags) else "",
        )
        if label == "?" or score < 0.97 or label == tag.identity:
            continue
        # Zero is common and easily over-predicted. Don't erase a recognised digit,
        # named variable or a likely fraction bar in favour of an unmarked oval.
        if label == "0" and (
            tag.identity not in "Oo()−#_" or tag.attrs.get("position") == "fraction-bar"
        ):
            continue
        tag.attrs.update(
            ocr_identity=tag.identity, correction="ink-context-v1", context_score=str(score)
        )
        tag.identity = label
        tag.unit_type = "symbol" if label == "θ" else "word"
        changes += 1
    return changes


def apply_context(export: Export, model: ContextModel) -> int:
    """Reconstruct old OCR rows when necessary; never combine writers or rows."""
    from hwclone.align.regions import ocr_rows

    changes = 0
    for session in export.sessions:
        if session.writer_id != model.writer:
            raise ValueError("Symbol model belongs to another writer")
        for sample in session.samples:
            if (
                sample.status != "ok"
                or sample.kind != "free"
                or sample.reviewed
                or sample.prompt.source_ref != "saber-import"
            ):
                continue
            paths = {s.id: np.asarray(s.points)[:, :2] for s in sample.strokes}
            for group in ocr_rows(sample.tags, paths):
                changes += suggest_symbols(group, paths, model)
    return changes
