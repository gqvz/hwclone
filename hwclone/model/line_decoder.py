"""Writer-specific full-line trajectory interpolation from sparse ink guides."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from hwclone.data.offsets import offsets_to_strokes
from hwclone.model.device import select_device
from hwclone.types import LineSample, PenStroke, Unit


def _guide(paths: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Omit alternate interior points. Keep endpoints, short marks and pen lifts."""
    features, residuals = [], []
    previous = paths[0][0]
    for p in paths:
        mid = np.arange(1, len(p) - 1, 2)
        guide = p.copy()
        guide[mid] = (p[mid - 1] + p[mid + 1]) / 2
        f = np.zeros((len(p), 5), dtype=np.float32)
        f[:, :2] = np.diff(guide, axis=0, prepend=previous[None]).clip(-3, 3)
        f[0, 2] = f[-1, 3] = 1
        f[mid, 4] = 1
        features.append(f)
        residuals.append(p - guide)
        previous = p[-1]
    return np.vstack(features), np.vstack(residuals).astype(np.float32)


class LineDecoder(nn.Module):
    """Temporal convolutions with a pooled line descriptor, trained on verified ink."""

    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv1d(5, 32, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(32, 32, 5, padding=4, dilation=2),
            nn.SiLU(),
        )
        self.head = nn.Sequential(nn.Conv1d(64, 32, 3, padding=1), nn.SiLU(), nn.Conv1d(32, 2, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.local(x.T[None])
        global_style = h.mean(-1, keepdim=True).expand_as(h)
        return self.head(torch.cat([h, global_style], dim=1))[0].T * x[:, 4:5]

    @classmethod
    def fit(cls, lines: list[LineSample], xh: float, path: Path) -> None:
        if not lines:
            raise ValueError("Verify a complete prose page before training the line decoder.")
        device = select_device()
        examples = []
        for line in lines:
            paths = [p * ((line.scale_mm or xh) / xh) for p in offsets_to_strokes(line.offsets)]
            x, y = _guide(paths)
            if x[:, 4].sum() >= 8:
                examples.append((torch.from_numpy(x), torch.from_numpy(y)))
        if not examples:
            raise ValueError("Line training needs longer pen strokes.")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            model = cls().to(device)
            optimizer = torch.optim.Adam(
                model.parameters(), lr=0.004, fused=device.startswith("cuda")
            )
            # Keep small training sets resident. Bound memory for large libraries.
            if device.startswith("cuda") and sum(len(x) for x, _ in examples) < 2_000_000:
                examples = [(x.to(device), y.to(device)) for x, y in examples]
            for i in range(max(160, len(examples))):
                features, target = examples[i % len(examples)]
                loss = nn.functional.smooth_l1_loss(
                    model(features.to(device)), target.to(device), beta=0.05
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            torch.save(model.cpu().state_dict(), path)

    @classmethod
    def load(cls, path: Path) -> LineDecoder:
        model = cls()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return model.eval()

    @torch.inference_mode()
    def decode(self, units: list[Unit], strokes: list[PenStroke], xh: float) -> int:
        groups: dict[str, list[PenStroke]] = {}
        labels = {
            u.id: u.group
            for u in units
            if u.kind == "word" and u.group and u.group.startswith("text")
        }
        for stroke in strokes:
            key = labels.get(stroke.unit_id or "")
            if key and len(stroke.points):
                groups.setdefault(key, []).append(stroke)
        scale = np.array([xh, -xh])
        for row in groups.values():
            x, original = _guide([s.points / scale for s in row])
            predicted = self(torch.from_numpy(x)).numpy()
            # Restrict displacement at sharp corners, retaining all endpoints.
            delta = np.clip(predicted - original, -0.09, 0.09) * scale
            offset = 0
            for s in row:
                end = offset + len(s.points)
                s.points += delta[offset:end]
                offset = end
        return len(groups)
