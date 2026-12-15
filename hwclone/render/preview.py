"""Antialiased first-page preview for Studio."""

from pathlib import Path

from PIL import Image, ImageDraw

from hwclone.render.common import MARGIN_RGB, RULE_RGB, paper_lines
from hwclone.render.pen import PAPER, footprint
from hwclone.types import InkPage


def render_preview(page: InkPage, path: Path, pen_width_mm: float = 0.45) -> None:
    def rgb(colour):
        return tuple(round(255 * channel) for channel in colour)

    # Draw at triple resolution to resolve tapered tips before downsampling.
    size = round(page.width_mm * 6), round(page.height_mm * 6)
    image = Image.new("RGB", (size[0] * 3, size[1] * 3), rgb(PAPER))
    draw = ImageDraw.Draw(image)
    rows, _, margin = paper_lines(page, "ruled")
    for y in rows:
        draw.line((0, y * 18, image.width, y * 18), fill=rgb(RULE_RGB), width=3)
    if margin is not None:
        draw.line((margin * 18, 0, margin * 18, image.height), fill=rgb(MARGIN_RGB), width=4)
    for stroke in page.strokes:
        mark = footprint(stroke, pen_width_mm)
        if mark is not None:
            points, colour = mark
            draw.polygon((points * 18).ravel().tolist(), fill=rgb(colour))
    image.resize(size, Image.Resampling.LANCZOS).save(path)
