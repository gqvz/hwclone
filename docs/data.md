# Data pipeline (`hwclone.schema`, `hwclone.data`, `hwclone.align`)

## Pipeline
1. **Load** – `hwclone.schema.load_export(path|dict)` validates a capture export (pydantic; errors name the JSON
   path, e.g. `$.sessions[0].samples[2].strokes[1].pointer_type`). Any 1.x schema version is accepted.
   `hwclone.data.load_exports(paths)` accepts files, directories and globs.
2. **Clean** (`data/clean.py`) – px to mm via `device.px_per_mm`, ms to s, near-duplicate points removed, touch strokes
   with contact size above `palm_rejection.max_contact_px` dropped, taps < 1 mm kept as 1-point dots (i/j dots).
   Pressure is NaN unless `pressure_reported` (D-10).
3. **Lines** (`data/lines.py`) – y-median clustering with a gap of one median stroke height; dots join the line whose
   range contains them, tall strokes go to the line they overlap (a tall stroke touching no line is its own line).
   `assign_text` uses `prompt.lines` when the count matches, else detected word counts, else ink-width proportions.
4. **Normalise** (`data/normalize.py`) – baseline/x-height from the clipped y-density of the ink, slant from the
   length-weighted angle histogram of near-vertical segments, deslant about the baseline, y flipped up, baseline 0,
   x-height 1, x and t start at 0 (`NormInfo` keeps the mm scale/slant/baseline).
5. **Offsets** (`data/offsets.py`) – `(dx, dy, eos)` float32, `eos=1` on the last point of each stroke.
6. **Datasets** (`data/dataset.py`) – `build_line_samples(exports)` for prose/free; `LineDataset.collate` returns
   `offsets (B,T,3)`, `offset_mask`, `chars (B,U)` (0 = pad), `char_mask`, `mode` (index into `types.MODES`);
   masks are float32. Chars use `hwclone.model.alphabet.Alphabet` when importable, else
   `data/alphabet_compat.py` (identical: 0 pad, 1 unk, ASCII 32..126 -> ord-30).
7. **Stats / coverage** – `compute_style_stats` (speed, x-height, slant per word, baseline drift/tilt per line, word
   gap, line spacing, pen lift, pressure, `per_mode`), `coverage_report` (PLAN 2.1 contexts; targets from
   `shared/coverage_targets.json` or a `corpus=`; symbols/components from `shared/vocab.json`).
8. **Align** (`align/`) – `align_heuristic` (word clustering + width table + snapping to pen lifts / speed minima),
   `align_with_model(line, model)` (duck-typed `model.attention(text, offsets) -> (T, U)`), `extract_units`
   (word/char `UnitSample`s), `units_from_tags` (symbols, components, lines from tagged strokes).

`hwclone/data/_synthetic.py` is a tiny parametric writer used only by tests.

## IAM-OnDB
Free for research, registration required (no automatic download).

1. Register at https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database
2. Download `lineStrokes-all.tar.gz` and `ascii-all.tar.gz`.
3. Extract both into one root, giving
   `<root>/lineStrokes/a01/a01-000/a01-000u-01.xml` and `<root>/ascii/a01/a01-000/a01-000u.txt`
   (transcripts follow the `CSR:` marker; line N of the file matches `...-NN.xml`).
4. `load_iam_ondb(root)` yields `LineSample(source="iam")` (y-down input handled, normalised to canonical space);
   unreadable files are skipped with a `UserWarning`.
