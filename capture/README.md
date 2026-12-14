# hwclone capture app

Static Vite + TypeScript tablet app for recording handwriting (strokes, timing, contact size) into the
`shared/recording.schema.json` export format. No framework; target: Samsung Android tablet, Chrome, passive stylus.

## Develop
```
cd capture
npm install
npm run gen:types      # ../shared/recording.schema.json -> src/schema.gen.ts (committed)
npm run build:targets  # src/data/offline_prose.json -> ../shared/coverage_targets.json (committed)
npm run dev            # open http://<LAN-ip>:5173 from the tablet
npm test               # vitest (happy-dom + fake-indexeddb)
npx tsc --noEmit
npm run build          # -> dist/ (base './')
```
The build reads `../shared/vocab.json`, `../shared/coverage_targets.json` and the schema, so build from the monorepo.

## Deploy
- **GitHub Pages**: copy `.github-workflow-example.yml` to `.github/workflows/`, enable Pages -> "GitHub Actions".
- **Vercel**: import the repo, set Root Directory `capture`, enable "Include source files outside of the Root Directory"
  (needed for `../shared`); `vercel.json` sets build/output. Or build locally and `vercel deploy dist`.
Use https (Pages/Vercel default) so `navigator.storage.persist()` can be granted.

## Using it
1. Home: fill session metadata (device model, stylus, posture, mode, notes), **Calibrate screen** with a credit card
   (stores `px_per_mm`), then **Start writing**.
2. Choose a prompt mode (auto rotates by coverage need): prose (Wikipedia, offline bank fallback), math, symbols,
   diagrams, free. Copy prose line breaks exactly.
3. **Save & next**: prose saves directly; free asks for a transcript; math/symbols/diagram open the tagging screen
   (tap or lasso strokes, choose identity, Assign; components optionally take two terminal taps). **Skip** stores the
   sample with `status: "skipped"` and no strokes (not counted in coverage).
4. **Export JSON** validates against the schema (ajv) and downloads; **Import JSON** merges a previous export.
   Data lives in IndexedDB; export regularly, the browser may evict storage unless "persistent" is shown.

## Recording tips (passive capacitive stylus)
- Pressure is constant 0.5 (recorded with `pressure_reported=false`); do not try to vary it.
- Rest your hand off the screen, or keep palm rejection on (ignores `touch` contacts wider/taller than 30 px; tune on Home).
- Write at normal size on the ruled lines (default spacing 12 mm).
- Rotating the tablet starts a new session automatically (canvas geometry is per session).
- Unsaved strokes are not persisted; save or skip before closing the tab.

## Capture from paper

On the home screen, choose **Capture from photo** and select a prompt type. Copy the displayed prose, math,
symbols, circuit, or graph onto paper, then choose **Take photo** or **Choose image**. Use dark ink on
plain paper and shoot directly overhead with even lighting. Crop the image to a small group of items and enter
the physical width of the resulting frame in millimeters.

Select **Extract paths**. If the preview paths miss light ink or pick up shadows, go back and adjust the ink
threshold. Tap or lasso the paths for an item and assign its label, just as in tablet capture. Use **Split at tap**
or **Join selected** to correct untagged paths. Saving keeps the assigned paths. The photo itself stays in the
browser for the review and is not included in the JSON export.

Photo samples build the unit bank via `hwclone train bank`. They preserve the shape of the ink with inferred
paths. Use tablet capture for recorded timing and prose synthesis training.

### Send a phone photo to your laptop

Open the capture server on your laptop using its Wi-Fi address. In **Capture from photo**, choose a prompt
and select **Upload from phone**. Scan the QR code on a phone on the same Wi-Fi, then take or choose a photo.
The laptop receives the image automatically. Enter the image width and extract, tag, and save the paths there.
Keep the phone page open for the next prompt. Uploads are held in the local server's memory until retrieved,
and the phone link expires after two hours without activity. This feature uses the Vite server and preview
server. A static deployment supports direct image selection on the device doing the tagging.
