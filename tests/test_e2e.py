"""Full pipeline on synthetic data: capture JSON to model, bank, layout, realize, outputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[1]


def test_full_pipeline(tmp_path, synthetic_export_path):
    for m in (
        "hwclone.data.dataset", "hwclone.data.stats", "hwclone.align.tags", "hwclone.align.prose",
        "hwclone.model.train", "hwclone.model.bank", "hwclone.model.linestyle",
        "hwclone.layout.engine", "hwclone.layout.parser", "hwclone.realize.realize",
        "hwclone.render.pdf", "hwclone.plotter.gcode", "hwclone.plotter.sim",
    ):  # fmt: skip
        pytest.importorskip(m)
    pytest.importorskip("torch")
    from typer.testing import CliRunner

    from hwclone.cli import app
    from hwclone.data.dataset import build_line_samples
    from hwclone.data.io import load_exports
    from hwclone.model.synthesis import SynthesisConfig, SynthesisModel
    from hwclone.model.train import TrainConfig, train

    exports = load_exports([synthetic_export_path])
    lines = build_line_samples(exports)
    assert lines
    model_dir = tmp_path / "me"
    model = SynthesisModel(SynthesisConfig.tiny())
    cfg = TrainConfig(steps=3, batch_size=2, ckpt_every=3, out_dir=model_dir, log_every=1)
    best = Path(train(model, lines, lines[:2], cfg))
    assert best.exists()
    (model_dir / "synthesis.pt").write_bytes(best.read_bytes())

    runner = CliRunner()
    r = runner.invoke(app, ["train", "bank", str(synthetic_export_path), "--out", str(model_dir)])
    assert r.exit_code == 0, r.output
    for f in ("bank.npz", "linestyle.json", "style_stats.json"):
        assert (model_dir / f).exists()

    doc = ROOT / "examples" / "short.md"
    pdf, gcode = tmp_path / "o.pdf", tmp_path / "o.gcode"
    r = runner.invoke(app, ["render", str(doc), "--pdf", str(pdf), "--model-dir", str(model_dir)])
    assert r.exit_code == 0, r.output
    assert pdf.read_bytes().startswith(b"%PDF")
    r = runner.invoke(
        app,
        ["plot", str(doc), "--gcode", str(gcode), "--model-dir", str(model_dir),
         "--preview", str(tmp_path / "p.svg")],
    )  # fmt: skip
    assert r.exit_code == 0, r.output

    from hwclone.plotter.machine import load_machine
    from hwclone.plotter.sim import simulate

    machine = load_machine(ROOT / "hardware" / "machine.example.toml")
    files = sorted(tmp_path.glob("o*.gcode"))
    assert files
    for f in files:
        res = simulate(f.read_text(), machine)
        assert not res.pen_state_errors
        assert not res.bounds_errors
        assert res.draw_mm > 50
    assert np.isfinite(res.est_time_s)
    assert json.loads(synthetic_export_path.read_text())["sessions"]
