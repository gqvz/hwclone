"""Data pipeline: exports -> cleaned strokes -> normalised lines -> datasets / statistics."""

from __future__ import annotations

from typing import Any

from .clean import clean_sample, clean_stroke, clean_strokes_by_id
from .coverage import CoverageReport, contexts_for_text, coverage_report
from .iam import IAM_DOWNLOAD_INSTRUCTIONS, load_iam_ondb
from .io import load_exports
from .lines import assign_text, split_lines
from .normalize import (
    NormInfo,
    deslant,
    estimate_baseline_and_xheight,
    estimate_slant,
    normalize_line,
    resample,
)
from .offsets import offsets_to_strokes, strokes_to_offsets
from .stats import compute_style_stats

__all__ = [
    "IAM_DOWNLOAD_INSTRUCTIONS",
    "CoverageReport",
    "LineDataset",
    "NormInfo",
    "assign_text",
    "build_line_samples",
    "clean_sample",
    "clean_stroke",
    "clean_strokes_by_id",
    "compute_style_stats",
    "contexts_for_text",
    "coverage_report",
    "deslant",
    "estimate_baseline_and_xheight",
    "estimate_slant",
    "load_exports",
    "load_iam_ondb",
    "normalize_line",
    "offsets_to_strokes",
    "resample",
    "split_lines",
    "strokes_to_offsets",
]


def __getattr__(name: str) -> Any:  # lazy: dataset.py imports torch
    if name in ("LineDataset", "build_line_samples"):
        from . import dataset

        return getattr(dataset, name)
    raise AttributeError(name)
