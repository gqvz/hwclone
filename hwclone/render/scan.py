"""Simulate a page captured by a document camera, after ink and rules are drawn."""

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

from hwclone.render.preview import raster_page
from hwclone.types import InkDocument


def _warp(page: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Inverse camera mesh: roll, perspective, barrel distortion and binding curl."""
    w, h = page.size
    roll = rng.uniform(-0.008, 0.008)
    tilt = rng.uniform(-0.014, 0.014)
    curl = rng.uniform(0.005, 0.012)

    def source(x: int, y: int) -> tuple[float, float]:
        u, v = x / w - 0.5, y / h - 0.5
        zoom = 1 + tilt * v + 0.022 * (u * u + v * v)
        bend = curl * np.exp(-10 * (u + 0.5))
        return (
            w * (0.5 + u * zoom - bend) - roll * v * h,
            h * (0.5 + v * zoom + bend * (0.45 + v)) + roll * u * w,
        )

    mesh = []
    step = max(1, w // 24)
    for y in range(0, h, step):
        for x in range(0, w, step):
            x1, y1 = min(x + step, w), min(y + step, h)
            quad = source(x, y) + source(x, y1) + source(x1, y1) + source(x1, y)
            mesh.append(((x, y, x1, y1), quad))
    return page.transform(
        page.size, Image.Transform.MESH, mesh, Image.Resampling.BICUBIC, fillcolor=(209, 207, 200)
    )


def scan_page(page: Image.Image, seed: int) -> Image.Image:
    """Apply soft directional lighting, lens falloff, edge shadows and sensor noise."""
    rng = np.random.default_rng(seed)
    image = _warp(page, rng).filter(ImageFilter.GaussianBlur(page.width / 4200))
    w, h = image.size
    # Lighting is low frequency; interpolate a small field instead of allocating
    # multiple full-resolution float buffers for each page.
    y, x = np.mgrid[0:1:192j, 0:1:144j]
    light = 0.993 + rng.uniform(-0.04, 0.04) * (x - 0.5) - 0.032 * y
    light -= 0.10 * ((x - 0.52) ** 2 + (y - 0.38) ** 2)
    light -= rng.uniform(0.12, 0.22) * np.exp(-x * 34)
    light -= 0.055 * np.exp((x - 1) * 65)
    light -= 0.10 * np.exp(-((x - rng.uniform(0.5, 1)) ** 2 + (1.06 - y) ** 2) / 0.055)
    light += rng.normal(0, 0.0025, x.shape)
    field = Image.fromarray(light.astype("float32")).resize((w, h), Image.Resampling.BICUBIC)
    pixels = np.array(image)
    # Process in bands to limit peak memory on long documents.
    for top in range(0, h, 192):
        band = pixels[top : top + 192]
        gain = np.asarray(field.crop((0, top, w, top + len(band))))
        grain = rng.standard_normal(gain.shape, dtype=np.float32) * 2.8
        exposure = band * gain[:, :, None] + grain[:, :, None]
        band[:] = np.clip(exposure, 0, 255)
    return Image.fromarray(pixels)


def render_scan(doc: InkDocument, path: Path, preview: Path, *, ballpoint: bool) -> None:
    """Embed each photographed page at its original physical size."""
    pdf = Canvas(str(path), pageCompression=1)
    pdf.setTitle("hwclone · Scanned copy")
    for index, page in enumerate(doc.pages):
        size = page.width_mm * mm, page.height_mm * mm
        pdf.setPageSize(size)
        paper = raster_page(page, ballpoint=ballpoint, pixels_per_mm=12)
        scan = scan_page(paper, seed=index)
        jpeg = BytesIO()
        scan.save(jpeg, "JPEG", quality=92, subsampling=0)
        jpeg.seek(0)
        pdf.drawImage(ImageReader(jpeg), 0, 0, *size)
        if index == 0:
            jpeg.seek(0)
            with Image.open(jpeg) as first:
                size_px = first.width // 2, first.height // 2
                first.resize(size_px, Image.Resampling.LANCZOS).save(preview)
        pdf.showPage()
    pdf.save()
