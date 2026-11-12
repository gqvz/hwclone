from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from hwclone.cli import app

runner = CliRunner()
COMMANDS = [
    ["stats"], ["train", "pretrain"], ["train", "finetune"], ["train", "bank"], ["render"],
    ["plot"], ["simulate"], ["send"], ["synth"], ["schema"],
]  # fmt: skip


def test_main_help():
    r = runner.invoke(app, ["--help"])
    assert r.exit_code == 0
    for c in ("stats", "train", "render", "plot", "simulate", "send", "synth", "schema"):
        assert c in r.output


@pytest.mark.parametrize("cmd", COMMANDS, ids=lambda c: " ".join(c))
def test_command_help(cmd):
    r = runner.invoke(app, [*cmd, "--help"])
    assert r.exit_code == 0, r.output


def test_synth_writes_valid_file(tmp_path):
    from hwclone.schema.models import Export

    out = tmp_path / "x" / "s.json"
    r = runner.invoke(
        app, ["synth", "--out", str(out), "--seed", "3", "--prose", "1", "--math", "1",
              "--symbols", "1", "--diagrams", "2", "--free", "1"]
    )  # fmt: skip
    assert r.exit_code == 0, r.output
    Export.model_validate(json.loads(out.read_text()))


def test_errors_are_clean(tmp_path):
    r = runner.invoke(app, ["render", str(tmp_path / "nope.md"), "--pdf", str(tmp_path / "o.pdf")])
    assert r.exit_code != 0
    r = runner.invoke(app, ["render", str(tmp_path / "nope.md")])
    assert r.exit_code != 0 and "error" in r.output.lower()
    r = runner.invoke(app, ["send", str(tmp_path / "nope.gcode"), "--dry-run"])
    assert r.exit_code != 0


def test_schema_command(repo_root):
    pytest.importorskip("hwclone.schema.generate")
    target = repo_root / "shared" / "recording.schema.json"
    before = target.read_text()
    r = runner.invoke(app, ["schema"])
    assert r.exit_code == 0, r.output
    assert json.loads(target.read_text())
    target.write_text(before)


def test_stats_command(synthetic_export_path):
    pytest.importorskip("hwclone.data.stats")
    pytest.importorskip("hwclone.data.coverage")
    r = runner.invoke(app, ["stats", str(synthetic_export_path)])
    assert r.exit_code == 0, r.output
    assert "x_height_mm" in r.output


def test_simulate_and_send_dry_run(tmp_path):
    pytest.importorskip("hwclone.plotter.sim")
    pytest.importorskip("hwclone.plotter.sender")
    g = tmp_path / "t.gcode"
    g.write_text("G21\nG90\nG0 X10 Y10\nG1 X20 Y10 F1000\nG0 X0 Y0\nM2\n")
    r = runner.invoke(app, ["simulate", str(g), "--svg", str(tmp_path / "t.svg")])
    assert r.exit_code in (0, 1), r.output
    r = runner.invoke(app, ["send", str(g), "--dry-run"])
    assert r.exit_code in (0, 1, 2), r.output


def test_render_and_plot(tmp_path, repo_root):
    for m in ("hwclone.layout.engine", "hwclone.realize.realize", "hwclone.render.pdf",
              "hwclone.plotter.gcode"):  # fmt: skip
        pytest.importorskip(m)
    doc = repo_root / "examples" / "short.md"
    r = runner.invoke(app, ["render", str(doc), "--pdf", str(tmp_path / "o.pdf"),
                            "--svg", str(tmp_path / "o.svg")])  # fmt: skip
    assert r.exit_code == 0, r.output
    assert (tmp_path / "o.pdf").read_bytes().startswith(b"%PDF")
    r = runner.invoke(app, ["plot", str(doc), "--gcode", str(tmp_path / "o.gcode")])
    assert r.exit_code == 0, r.output
    assert (tmp_path / "o.gcode").exists()


def test_train_device_flag_and_defaults(tmp_path):
    from hwclone.synth.iam_fake import write_fake_iam

    iam = write_fake_iam(tmp_path / "iam", 6)
    syn = tmp_path / "syn.json"
    assert runner.invoke(app, ["synth", "--out", str(syn)]).exit_code == 0
    pre = tmp_path / "pre"
    r = runner.invoke(
        app,
        ["train", "pretrain", "--iam-root", str(iam), "--out", str(pre), "--steps", "2",
         "--tiny", "--device", "cpu", "--batch-size", "2", "--lr", "1e-3"],
    )  # fmt: skip
    assert r.exit_code == 0, r.output
    assert json.loads((pre / "train_config.json").read_text())["device"] == "cpu"
    me = tmp_path / "me"
    r = runner.invoke(
        app,
        ["train", "finetune", str(syn), "--ckpt", str(pre / "best.pt"), "--out", str(me),
         "--steps", "2", "--device", "cpu", "--batch-size", "2"],
    )  # fmt: skip
    assert r.exit_code == 0, r.output
    bad = runner.invoke(
        app, ["train", "finetune", str(syn), "--ckpt", str(pre / "best.pt"), "--out", str(me),
              "--device", "tpu"]
    )  # fmt: skip
    assert bad.exit_code != 0
    h = runner.invoke(app, ["train", "pretrain", "--help"]).output
    for s in ("60000", "0.0001", "32", "--device"):
        assert s in h
