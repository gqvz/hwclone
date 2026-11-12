"""Synthetic handwriting and capture-export generators (no humans or hardware needed)."""

from .export import generate_export, write_export
from .hershey import HersheyFont
from .iam_fake import write_fake_iam
from .writer import SyntheticWriter

__all__ = ["HersheyFont", "SyntheticWriter", "generate_export", "write_export", "write_fake_iam"]
