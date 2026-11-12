# Synthetic data and CLI

## hwclone.synth
- `hershey.HersheyFont(name="futural")`: single-stroke glyphs in canonical space (y up, baseline 0, x-height 1). Unicode Greek maps onto the `greeks` font; unsupported math symbols return `[]` and `has()` is False.
- `shapes`: procedural math symbols (`×`, `∫`, `√`, `∞`, arrows, ...) and circuit components in px.
- `writer.SyntheticWriter(seed, slant_rad, size_mm, speed_mm_s, jitter, ...)`: Hershey to timed pointer-event strokes (corner-aware speed, 60-120 Hz jitter, wobble, baseline drift, per-glyph jitter, contextual entry/exit flicks, random letter joins, pen-lift gaps). Also `write_math(latex)` (tagged per symbol), wires, components, ground, junctions.
- `export.generate_export(...)` / `write_export(path, ...)`: schema-valid export dict. Passive stylus: `pointer_type="touch"`, pressure 0.5 with `pressure_reported=False`; `real_pressure=True` gives an active pen with varying pressure. Every session carries palm strokes (contact > `max_contact_px`) that data cleaning must drop.
- `iam_fake.write_fake_iam(root, n_lines, seed)`: `lineStrokes/a01/a01-000/a01-000u-01.xml` plus `ascii/a01/a01-000/a01-000u.txt` (OCR: then CSR: sections, 4 lines per form).

## CLI
`uv run hwclone --help` (global `-v/--verbose` shows tracebacks). Commands: `stats`, `train pretrain|finetune|bank`, `render`, `plot`, `simulate`, `send`, `synth`, `schema`.

Typical flow with no real data:
```
hwclone synth --out exports/synthetic.json --sessions 2
hwclone train bank exports/synthetic.json --out runs/me
hwclone render examples/demo.md --pdf out.pdf --svg out.svg --model-dir runs/me
hwclone plot examples/demo.md --gcode out.gcode --preview out.svg
hwclone simulate out.gcode --svg sim.svg
hwclone send out.gcode --port /dev/ttyUSB0      # asks for confirmation; --yes skips, --dry-run validates
```
Multi-page output files: `out.gcode`, `out.p2.gcode`, ... (same for SVG). The model dir holds `synthesis.pt`, `bank.npz`, `linestyle.json`, `style_stats.json`; without `--model-dir` the Hershey fallback and default style are used.
