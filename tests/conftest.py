"""Shared pytest fixtures (cheap, synthetic only)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("OMP_NUM_THREADS", "2")
try:  # pragma: no cover
    import torch

    torch.set_num_threads(2)
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
MATHJAX_OK = (ROOT / "hwclone" / "layout" / "mathjax" / "node_modules").is_dir()


def pytest_collection_modifyitems(config, items):
    if MATHJAX_OK:
        return
    skip = pytest.mark.skip(reason="mathjax node_modules missing")
    for item in items:
        if "node" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def synthetic_export() -> dict:
    from hwclone.synth.export import generate_export

    return generate_export(seed=0, n_prose=3, n_math=1, n_symbols=1, n_diagrams=2, n_free=1)


@pytest.fixture(scope="session")
def synthetic_export_path(tmp_path_factory, synthetic_export) -> Path:
    p = tmp_path_factory.mktemp("exports") / "synthetic.json"
    p.write_text(json.dumps(synthetic_export))
    return p


@pytest.fixture(scope="session")
def fake_iam_root(tmp_path_factory) -> Path:
    from hwclone.synth.iam_fake import write_fake_iam

    return write_fake_iam(tmp_path_factory.mktemp("iam"), n_lines=8, seed=0)
