"""The capture app's TS exporter output must load in the Python pydantic schema."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

CAPTURE = Path(__file__).parents[1] / "capture"

pytestmark = pytest.mark.skipif(
    not (CAPTURE / "node_modules" / "vitest").exists() or shutil.which("npx") is None,
    reason="capture/node_modules missing",
)


def test_ts_export_loads_in_python(tmp_path):
    from hwclone.schema.validate import load_export

    out = tmp_path / "export.json"
    r = subprocess.run(
        ["npx", "vitest", "run", "tests/roundtrip_emit.test.ts"],
        cwd=CAPTURE,
        env={**os.environ, "HWCLONE_ROUNDTRIP_OUT": str(out)},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    exp = load_export(out)
    assert len(exp.sessions) == 1
    kinds = {s.kind for s in exp.sessions[0].samples}
    assert {"prose", "math", "diagram", "free"} <= kinds
    assert any(st.pressure_reported for s in exp.sessions[0].samples for st in s.strokes)
