# hwclone.realize / hwclone.render

`PageModel -> InkDocument -> PDF/SVG`. Coordinates per PLAN section 1 (canonical: y up, x-height 1;
page: mm, y down).

## realize

```python
from hwclone.realize import Resources, RealizeConfig, realize

res = Resources.load("runs/me")  # or Resources.default()
doc = realize(page_model, res, RealizeConfig(seed=1, mode="normal", realism=True))
```
Note: `hwclone.realize.realize` is both the submodule and (re-exported) the function; to reach the
module use `importlib.import_module("hwclone.realize.realize")`.

`Resources.load(dir)` reads optional `synthesis.pt`, `bank.npz` | `bank.json`, `linestyle.json`,
`style_stats.json`; anything missing or failing to load falls back to Hershey / no bank / default
line style / default stats. Model imports are lazy.

### Routing
| kind | source chain |
|---|---|
| word | `WordSynth.generate` -> (on exception or garbage: NaN, empty, absurd size) Hershey word |
| symbol | `UnitSource` -> Hershey glyph (ASCII = futural, Greek via `HersheyFont.glyph`) -> procedural (`procedural.SYMBOLS`) -> box + warning. Fallback glyphs are line-styled. |
| component | `UnitSource` -> procedural drawing (line-styled). Unknown id -> box + warning |
| line / curve | `LineStyler.render(path, kind=...)` |

### Fitting
- word/symbol: x-height -> `attrs["x_height_mm"]` (default stats x-height), baseline -> `baseline_y`
  (default `box.y + 0.75 h`), left ink edge -> `box.x`, x-compression if natural width > 1.1 box.w.
  Slant = shear about the baseline by `attrs["slant_rad"]` (set by realism; none when realism=False).
- `fit="box"` (and the junction dot `•` without x_height): ink bbox fills the box, non-uniform scale with
  aspect change limited to 1.25x (glyph then centred in the free axis).
- two-terminal components: canonical (0,0)->`start`, (1,0)->`end`; canonical +y = left of start->end as seen
  on the page (so a horizontal left-to-right part has "up" = page up). If start/end are missing: box left/right
  middle.
- multi-terminal (npn, pnp, nmos, opamp, ground, junction): canonical frames/anchors in
  `procedural.MULTI_TERMINAL`:
  npn/pnp `base (0,.5) collector (.8,1) emitter (.8,0)`; nmos `gate (0,.5) drain (.85,1) source (.85,0)`;
  opamp (frame 1.2x1) `in1 (0,.75)` (inverting, "−", top) `in2 (0,.25)` (non-inverting, "+", bottom) `out (1.2,.5)`; ground `top (.5,1)`; junction `center`.
  With >= 2 anchor names in `attrs["anchors"]`: least-squares similarity (rotation + uniform scale +
  translation, never mirrored) from canonical to target anchors. Otherwise the frame is rotated
  counter-clockwise (as seen on the page) by `attrs["rotation_deg"]` and fitted uniformly, centred, into
  `box` (box = footprint after rotation).
- recorded multi-terminal drawings are stretched to the procedural drawing's bbox so anchors stay valid.

### Speed and pressure
- speed: from canonical `t_s` when all finite (distance / dt, smoothed, clipped 3..400 mm/s); else
  `stats.pen_speed_mm_s` (x0.85 neat, x1.3 rushed unless `per_mode` overrides) x per-stroke lognormal factor
  x curvature slowdown (up to -55 % at 90 degree turns) x start/end ramps (0.4 -> 1 over 1.5 mm).
  `RealizeConfig.speed_from_stats=False` uses the 35 mm/s default instead of learned stats.
- pressure: canonical `p` if finite; else synthesized: no real pressure data (`has_pressure=False`):
  `clip(0.575 - 0.3 (v/v0 - 1), 0.35, 0.8)` (slower = heavier); with `has_pressure`: same around
  `pressure_mean`, clipped to [0.1, 1].
- strokes returned by a LineStyler keep their own speed/pressure if given; missing ones are filled.

### Determinism
One `default_rng(seed)` drives layout realism; every unit gets its own stream from
`SeedSequence([seed, blake2b(f"{page}:{unit.id}")])`, so reordering/adding units does not reshuffle the others.

### Realism (`realism.py`)
`RealismParams.from_stats(stats, mode)`: neat/normal/rushed scale noise by 0.6/1/1.5 unless `stats.per_mode[mode]`
gives explicit values for a field. `apply_layout_realism(page, params, rng)` returns a deep copy: per text line
(group `text*`) an AR(1) baseline walk plus tilt (clipped to +-1.2 mm), word-gap jitter by shifting later words
(never beyond the page's text right edge, gaps >= 0.5 mm), per-word `slant_rad = mean + N(0, std)`, x-height
size jitter (+-3 % clip); math symbols get independent ~0.15 mm misalignment; circuit/plot groups shift as a
whole (0.3 mm) so wires stay attached. `apply_fatigue(strokes, progress, params, rng)`: at progress 1 and
strength 1: size +4 % (about group centroid), +0.06 rad slant, 0.06 mm smooth wobble, 0.25 mm sag, +25 % speed;
all monotone in `progress`. `realize` calls it per unit with progress = unit's rank in the document.

After decoding, `prose_rhythm` measures the actual gaps in each contiguous prose run.
It redistributes that space without moving the line ends, and bends the baseline
gradually across letters using the writer's measured drift. Normal and rushed modes
occasionally use spare gap space for a crossed-out pen start. Neat mode omits these
marks. They are generated pen paths, included in plotter output and counted in
`InkDocument.meta["false_starts"]`, not edits to the text or training samples.
`realism=False` disables the pass.

## render
`render_pdf(doc, path, paper="ruled"|"plain"|"grid", pen_width_mm=0.45, pressure_to_width=True, ink=...)`:
ReportLab vector output, page size from each InkPage, y-flipped (user unit = mm).
Ruled paper: light-blue lines at the page ruling spacing (aligned with `first_line_y_mm`),
red margin line 3 mm left of `margin_left_mm`; grid: 5 mm.

`render_svg(doc, path=None, *, page=0, paper=..., pen_width_mm=..., pressure_to_width=True, ink=...) -> str`:
viewBox in mm, background rect, one filled `<polygon>` per pen stroke by default.

### Shared pen finish

PDF, SVG and the Studio preview use the same `render.pen.footprint` in page millimetres.
The default `BALLPOINT` template simulates an angled elliptical contact patch. The width
depends on direction, pressure and speed. Strokes settle onto the paper and thin out
at lift-off; dots stay round. Edge and colour variation are deterministic. Missing
pressure and speed use nominal values. `pressure_to_width=False` selects uniform
centre lines with round caps instead (SVG `<polyline>`).

[S. Teitel's scanned lecture notes](https://www.pas.rochester.edu/~stte/phy218S19/lectures/lect01.pdf)
served as a visual reference for line weight and texture. The pen settings are
heuristics, not measured tablet tilt or pressure from the scans. No scans enter the
writer bank. The effect changes exported ink only; the plotter follows the original
centre lines and handles physical pen contact separately.
