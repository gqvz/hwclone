"""Shared ruled paper raster for Studio previews and simulated scans."""

from PIL import Image, ImageDraw

from hwclone.render.common import MARGIN_RGB, RULE_RGB, paper_lines
from hwclone.render.pen import CENTRE_FILL, INK, PAPER, footprint, pen_core
from hwclone.types import InkPage


def raster_page(
    page: InkPage,
    *,
    ballpoint: bool,
    centre_fill: float = CENTRE_FILL,
    pixels_per_mm: int = 6,
    pen_width_mm: float = 0.45,
    ruled: bool = True,
) -> Image.Image:
    def rgb(colour):
        return tuple(round(255 * channel) for channel in colour)

    # Supersample the taper, then downsample to preview or print resolution.
    size = round(page.width_mm * pixels_per_mm), round(page.height_mm * pixels_per_mm)
    scale = 18
    source = round(page.width_mm * scale), round(page.height_mm * scale)
    image = Image.new("RGB", source, rgb(PAPER))
    draw = ImageDraw.Draw(image)
    rows, _, margin = paper_lines(page, "ruled" if ruled else "plain")
    for y in rows:
        draw.line((0, y * scale, image.width, y * scale), fill=rgb(RULE_RGB), width=3)
    if margin is not None:
        draw.line((margin * scale, 0, margin * scale, image.height), fill=rgb(MARGIN_RGB), width=4)
    for stroke in page.strokes:
        if not ballpoint:
            points = (stroke.points * scale).ravel().tolist()
            if points:
                width = max(1, round(pen_width_mm * scale))
                draw.line(points + points[-2:], fill=rgb(INK), width=width, joint="curve")
                r = (width - 1) / 2
                for x, y in (points[:2], points[-2:]):
                    draw.ellipse((x - r, y - r, x + r, y + r), fill=rgb(INK))
            continue
        mark = footprint(stroke, pen_width_mm)
        if mark is not None:
            outline, colour = mark
            draw.polygon((outline * scale).ravel().tolist(), fill=rgb(colour))
            core = pen_core(stroke, pen_width_mm, colour, centre_fill)
            if core is not None:
                path, thickness, tint = core
                draw.line(
                    (path * scale).ravel().tolist(),
                    fill=rgb(tint),
                    width=max(1, round(thickness * scale)),
                    joint="curve",
                )
    return image.resize(size, Image.Resampling.LANCZOS)
