# hwclone.layout

`layout_document(parse_document(text), LayoutConfig(), metrics=None) -> PageModel` (units in page mm).

- **parser**: ATX headings, paragraphs, list items, `$..$` (`\$` escapes), `$$..$$`, ```circuit / ```plot, `---pagebreak---` / `\newpage`. Bold/em markers are stripped.
- **config**: `LayoutConfig` (A4, margins t/r/b/l 20/20/20/25, x-height 2.6, ruling 8, word gap 2.2); `from_stats(StyleStats)`.
- **text**: `TextMetrics` (hard-coded advance table in x-height units, `from_bank` for learned widths), greedy wrap, overlong words broken with a hyphen. h1 x1.4, h2+ x1.2.
- **math**: Node subprocess `mathjax/render.mjs` (mathjax-full 3, SVG, no font cache), one batch call per document, results cached. Coordinates in em, baseline 0, y down; `em_mm = x_height_mm / 0.442`. Glyph bboxes come from the path outlines. Math alphanumerics map to ASCII/Greek via the Unicode `<font>` decomposition. Multi-glyph `mo` (extensible delimiters, arrows) become one symbol with `fit="box"`; `\sin`/`\text{..}` become word units; rules become `line` units (`fraction-bar`, `vinculum`, `line`). Without node/mathjax: crude linear fallback + `RuntimeWarning`. Install: `cd hwclone/layout/mathjax && npm install`.
- **circuit**: netlist -> schemdraw ladder placement (see module docstring). Q pins are SPICE order `c b e`; `U in+ in- out` maps to anchors `in2 in1 out` (in1 inverting, top). Components: 2-terminal `attrs.start/end`; devices `box`, `rotation_deg` (0), `anchors`. Wires are polylines (`line`/`wire`); junction dots `symbol` `•` (`fit=box`); labels `word`. Raises `CircuitLayoutError`.
- **plot**: whitelist AST evaluator, adaptive sampling, clip/discontinuity splitting, nice ticks, axes with arrowheads (3-point `line` units), optional grid, title and labels. Raises `PlotError`.
- **engine**: baselines on the ruling (`first_line_y = margin_top + line_spacing`); inline math shares the text baseline and tall math reserves extra ruled lines above/below; display math centered; figures centered and rounded up to whole ruled lines; overflow starts a new page. Unit `group`s: `text:line:N`, `math:N`, `circuit:N`, `plot:N`; `order` is global and increasing.
