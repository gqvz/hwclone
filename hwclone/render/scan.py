"""Simulate a page captured by a document camera, after ink and rules are drawn."""

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

from hwclone.render.pen import CENTRE_FILL
from hwclone.render.preview import raster_page
from hwclone.types import InkDocument, Ruling


def _notebook(
    ink: Image.Image, ruling: Ruling, ppm: float, rng: np.random.Generator
) -> Image.Image:
    """Print the exercise-book ruling in the same coordinates as the handwriting."""
    w, h = ink.size
    paper = Image.new("RGB", ink.size, (253, 252, 249))
    draw = ImageDraw.Draw(paper)
    pitch = max(1, ruling.line_spacing_mm) * ppm
    first = ruling.first_line_y_mm * ppm
    top = first - pitch
    margin = (ruling.margin_left_mm - 3) * ppm
    plum = (150, 117, 127)
    weight = max(1, round(ppm * 0.22))
    for y in np.arange(first, h, pitch):
        draw.line((0, y, w, y), (112, 106, 104), weight)
    draw.line((margin, top, margin, h), plum, weight)
    edge = top - 1.15 * ppm
    for y in (top, edge):
        draw.line((0, y, w, y), plum, weight)
    for x in np.arange(0, w, 12 * ppm):
        draw.line((x, top, x, edge), plum, weight)

    # Leave unusually narrow top margins free of printed labels.
    if top >= 12 * ppm and w >= 100 * ppm:
        x0, x1, x2 = 0.685 * w, 0.816 * w, 0.89 * w
        bottom = top - 2.8 * ppm
        height = min(13 * ppm, bottom * 0.74)
        y0 = bottom - height
        draw.rounded_rectangle(
            (x0, y0, x2, bottom), radius=height * 0.21, outline=plum, width=weight
        )
        draw.line((x1, y0, x1, bottom), plum, weight)
        font = ImageFont.load_default(size=round(height * 0.21))
        draw.text((x0 + ppm, y0 + 0.43 * height), "DATE     /      /", plum, font)
        draw.text(((x1 + x2) / 2, y0 + ppm), "PAGE", plum, font, anchor="mt")

    # Suggest ink on the other side without drawing a second set of rules.
    # Only the current sheet supplies the ghost, never another document.
    back = ink.convert("L").transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    back = back.rotate(
        rng.uniform(-1.1, 1.1),
        translate=(round(w * 0.025), round(0.19 * h + pitch * 0.55)),
        resample=Image.Resampling.BILINEAR,
        fillcolor=255,
    ).filter(ImageFilter.GaussianBlur(ppm * 0.25))
    opacity = rng.uniform(0.07, 0.13)
    ghost = back.point(lambda p: 255 - max(0, 247 - p) * opacity)
    paper = ImageChops.multiply(paper, ghost.convert("RGB"))
    return ImageChops.darker(paper, ink)


def _warp(page: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Inverse camera mesh: roll, perspective, barrel distortion and binding curl."""
    w, h = page.size
    roll = rng.uniform(-0.014, 0.014)
    tilt = rng.uniform(-0.035, 0.035)
    curl = rng.uniform(0.012, 0.032)
    bow = rng.uniform(-0.008, 0.008)
    phase = rng.uniform(0, 2 * np.pi)

    def source(x: int, y: int) -> tuple[float, float]:
        u, v = x / w - 0.5, y / h - 0.5
        zoom = 0.969 + tilt * v + 0.041 * (u * u + v * v)
        bend = curl * np.exp(-12 * (u + 0.5))
        ripple = 0.0013 * np.sin(9 * u + 3 * v + phase) + 0.00045 * np.sin(31 * u - 4 * v)
        return (
            w * (0.5 + u * zoom - 0.45 * bend + bow * v * v) - roll * v * h,
            h * (0.5 + v * zoom + bend * (v - 0.16) + bow * (1 - 4 * u * u) + ripple)
            + roll * u * w,
        )

    mesh = []
    step = max(1, w // 48)
    for y in range(0, h, step):
        for x in range(0, w, step):
            x1, y1 = min(x + step, w), min(y + step, h)
            quad = source(x, y) + source(x, y1) + source(x1, y1) + source(x1, y)
            mesh.append(((x, y, x1, y1), quad))
    return page.transform(
        page.size, Image.Transform.MESH, mesh, Image.Resampling.BICUBIC, fillcolor=(87, 76, 60)
    )


def scan_page(ink: Image.Image, seed: int, ruling: Ruling, ppm: float) -> Image.Image:
    """Photograph an ink-only page with uneven light, colour casts and soft focus."""
    rng = np.random.default_rng(seed)
    page = _notebook(ink, ruling, ppm, rng)
    image = _warp(page, rng).filter(ImageFilter.GaussianBlur(ppm * rng.uniform(0.12, 0.17)))
    w, h = image.size
    # Lighting is low frequency; interpolate a small field instead of allocating
    # multiple full-resolution float buffers for each page.
    y, x = np.mgrid[0:1:192j, 0:1:144j]
    # A side-lit notebook: cool daylight on the right, warm diffuse shadow
    # at the spine and a broad, off-axis obstruction near the lower edge.
    light = rng.uniform(0.765, 0.82) + rng.uniform(0.04, 0.11) * (x - 0.5)
    light -= 0.17 * ((x - 0.57) ** 2 + (y - 0.46) ** 2)
    light -= rng.uniform(0.07, 0.14) * np.exp(-x * 28)
    light -= 0.035 * np.exp((x - 1) * 65)
    light -= rng.uniform(0.11, 0.19) * np.exp(
        -((x - rng.uniform(0, 0.45) + 0.32 * (y - 1)) ** 2 / 0.25 + (1.06 - y) ** 2 / 0.18)
    )
    light += rng.normal(0, 0.004, x.shape)
    field = Image.fromarray(light.astype("float32")).resize((w, h), Image.Resampling.BICUBIC)
    pixels = np.array(image)
    # Process in bands to limit peak memory on long documents.
    cast = np.linspace([1.028, 1.0, 0.958], [0.993, 1.0, 1.022], w, dtype=np.float32)
    for top in range(0, h, 192):
        band = pixels[top : top + 192]
        gain = np.asarray(field.crop((0, top, w, top + len(band))))
        grain = rng.standard_normal(gain.shape, dtype=np.float32) * 4.2
        # Lift the black point to retain muted blue-violet ink in the shadows.
        exposure = (band.astype(np.float32) * 0.89 + 30) * gain[:, :, None] * cast + grain[
            :, :, None
        ]
        band[:] = np.clip(exposure, 0, 255)
    return Image.fromarray(pixels)


def render_scan(
    doc: InkDocument,
    path: Path,
    preview: Path,
    *,
    ballpoint: bool,
    centre_fill: float = CENTRE_FILL,
) -> None:
    """Embed each photographed page at its original physical size."""
    pdf = Canvas(str(path), pageCompression=1)
    pdf.setTitle("hwclone · Scanned copy")
    for index, page in enumerate(doc.pages):
        size = page.width_mm * mm, page.height_mm * mm
        pdf.setPageSize(size)
        paper = raster_page(
            page, ballpoint=ballpoint, pixels_per_mm=12, ruled=False, centre_fill=centre_fill
        )
        scan = scan_page(paper, seed=index, ruling=page.ruling or Ruling(), ppm=12)
        jpeg = BytesIO()
        scan.save(jpeg, "JPEG", quality=87, subsampling=2)
        jpeg.seek(0)
        pdf.drawImage(ImageReader(jpeg), 0, 0, *size)
        if index == 0:
            jpeg.seek(0)
            with Image.open(jpeg) as first:
                size_px = first.width // 2, first.height // 2
                first.resize(size_px, Image.Resampling.LANCZOS).save(preview)
        pdf.showPage()
    pdf.save()
