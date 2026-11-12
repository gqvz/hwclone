"""Layout configuration (PLAN §3.6)."""

from __future__ import annotations

from dataclasses import dataclass

from hwclone.types import StyleStats

_PAGES = {"A4": (210.0, 297.0), "A5": (148.0, 210.0), "Letter": (215.9, 279.4)}


@dataclass
class LayoutConfig:
    page: str = "A4"
    width_mm: float = 210.0
    height_mm: float = 297.0
    margins: tuple[float, float, float, float] = (
        20.0,
        20.0,
        20.0,
        25.0,
    )  # top, right, bottom, left
    x_height_mm: float = 2.6
    line_spacing_mm: float = 8.0  # = ruling pitch; every baseline sits on a ruling line
    word_gap_mm: float = 2.2
    ruled: bool = True
    h1_scale: float = 1.4
    h2_scale: float = 1.2  # h2..h6
    heading_gap_lines: int = 1  # blank ruled lines before a heading (not at page top)
    paragraph_gap_lines: int = 0
    figure_pad_mm: float = 2.0  # clearance added to figure height before rounding to ruled lines
    figure_gap_lines: int = 0  # blank lines before/after figures (not at page top)
    plot_size_mm: tuple[float, float] = (90.0, 60.0)
    circuit_unit_mm: float = 6.7  # mm per schemdraw unit (two-terminal part span 3 units = 20 mm)
    label_scale: float = 0.8  # x-height factor for circuit/plot labels
    math_ascent_limit: float = 0.8  # fraction of line spacing math may rise above baseline
    math_descent_limit: float = 0.3

    @classmethod
    def from_stats(cls, stats: StyleStats, **kw) -> LayoutConfig:
        base = dict(
            x_height_mm=stats.x_height_mm,
            line_spacing_mm=stats.line_spacing_mm,
            word_gap_mm=stats.word_gap_mm,
        )
        base.update(kw)
        return cls(**base)

    def __post_init__(self) -> None:
        if self.page in _PAGES and (self.width_mm, self.height_mm) == (210.0, 297.0):
            self.width_mm, self.height_mm = _PAGES[self.page]

    # ---- derived
    @property
    def margin_top(self) -> float:
        return self.margins[0]

    @property
    def margin_right(self) -> float:
        return self.margins[1]

    @property
    def margin_bottom(self) -> float:
        return self.margins[2]

    @property
    def margin_left(self) -> float:
        return self.margins[3]

    @property
    def text_width_mm(self) -> float:
        return self.width_mm - self.margin_left - self.margin_right

    @property
    def first_line_y_mm(self) -> float:
        return self.margin_top + self.line_spacing_mm

    @property
    def lines_per_page(self) -> int:
        usable = self.height_mm - self.margin_bottom - self.first_line_y_mm
        return max(1, int(usable / self.line_spacing_mm + 1e-9) + 1)

    @property
    def em_mm(self) -> float:
        """MathJax em in mm: the TeX font x-height is 0.442 em."""
        return self.x_height_mm / 0.442
