# Capture app architecture

Vite + TS static app in `capture/`. DOM-independent core, thin UI layer.

| Module | Role |
|---|---|
| `recorder.ts` | `StrokeRecorder`: feeds `PointerInput` (css px, event timeStamp) into strokes; single active pointer, touch palm rejection (width/height > threshold), cancel drops, `pressure_reported` iff pressure range > 0.01, contact maxima |
| `canvas.ts` | `InkCanvas`: HiDPI canvas, ruling, Pointer Events + `getCoalescedEvents()`, smooth quadratic rendering; `view` mode for tagging |
| `coverage.ts` | PLAN 2.1 contexts (`^a`,`ab`,`a$`), counts from stored samples (prose text / free transcript / tags), score = sum missing / sqrt(len) |
| `prompts/*` | prose (Wikipedia x5 parallel + offline bank, cleaning, chunking, 38-char `lines`), math (generator + curated), symbols, diagrams (netlist DSL + graph specs), free; `index.ts` auto-rotation by coverage need |
| `tagging.ts` | hit test, lasso, tag assignment, symbol auto-tag clustering, prefill suggestions (`latexToSuggestions`) |
| `diagramsvg.ts` | reference SVG of the diagram to draw |
| `store.ts` | IndexedDB (`sessions`, `samples`), import merge, `persist()` |
| `export.ts` | build Export, ajv (2020-12) validation against the schema, import parsing |
| `session.ts`, `settings.ts`, `calibrate.ts` | session metadata, localStorage settings, px/mm (card 85.6 mm), ruling geometry |
| `ui/*`, `app.ts` | screens: home/settings, writing, tagging, transcript, progress, calibration |

Data: `src/data/offline_prose.json` (original passages), `src/data/curated_math.json`; `scripts/build-coverage-targets.mjs`
writes `shared/coverage_targets.json`. Types: `src/schema.gen.ts` from the schema; the generator types `points` as
`unknown` tuples, so `src/types.ts` overrides it with `[number,number,number,number]`.
A session stores one canvas geometry; if canvas size/ruling/settings change, a new session (same metadata) is started.
