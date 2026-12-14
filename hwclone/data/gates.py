"""Shared v3 recording eligibility rules."""

from __future__ import annotations

from hwclone.schema import Sample, Tag

REVIEWED_SOURCES = {"saber-import", "desktop-capture"}


def is_photo_import(sample: Sample) -> bool:
    return sample.prompt.source_ref == "photo-import"


def requires_review(sample: Sample) -> bool:
    return sample.prompt.source_ref in REVIEWED_SOURCES


def allow_full_sample(sample: Sample) -> bool:
    return not is_photo_import(sample) and (
        not requires_review(sample) or sample.reviewed
    )


def allow_tag(sample: Sample, tag: Tag) -> bool:
    if is_photo_import(sample) or tag.attrs.get("review") == "pending":
        return False
    if requires_review(sample):
        return tag.attrs.get("review") == "approved"
    return True
