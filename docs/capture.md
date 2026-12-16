# Studio: recording and review

[Launch on Linux](../README.md#linux-studio). Studio uses GPUI with one persistent Python
worker per session, local by default. `HWCLONE_PYTHON` overrides the checkout's `.venv/bin/python`.
For a GPU workstation, see [SSH worker setup](gpu-worker.md).
The library lives in `$XDG_DATA_HOME/hwclone` (default `~/.local/share/hwclone`).
Set `HWCLONE_STUDIO` to a separate directory for testing. Back up `notes/`, including
both `info.json` and `ink.json` in each recording folder.

## Saber

1. Export a note from Saber with its original pen strokes. Choose your writer profile.
2. Select **Import Saber → Choose Saber note** and pick the `.sba`, `.sbn2` or `.sbn`
   file. Studio automatically adds it to the library. Words marked **Auto** are ready
   to use. Open the note from the library if you want to make corrections.
   In SSH mode the selected note goes to the worker host.
3. In **Review**, select a suggestion and use **Focus** to check its strokes. Tap
   strokes to change the group, correct its type and identity, then approve. Remove
   an incorrect group before reassigning its strokes. Re-aligning replaces that
   page's groups with new pending suggestions. The original Saber file stays intact.
4. Approve individual groups for the bank. Only use **Verify full prose** on complete
   text pages with accurate transcripts; this separately enables line training and
   whole-page style statistics. Keep mixed pages, partial transcripts and diagrams
   out of prose training. Saber ink has no reliable stroke timing.
5. In **Generate**, enter Markdown and choose **Build & render**. **Open files** shows
   `source.md`, `model/`, PDF, per-page SVG and a first-page PNG under `output/`.
   Compare a photo visually in the preview. The photo stays in the GUI; legacy
   `photo-import` samples are excluded from the training pipeline.

### Page effects

In **Generate**, set either or both switches before **Build & render**. Both start off.

- **Ballpoint pen** adds tapered strokes, angle-dependent width and ink variation.
  **Centre fill** sets the ink in the middle of the stroke from 0% (dry) to
  100% (solid), default 95%. It applies to the preview, PDF, SVG and scans.
  Turn it off for uniform strokes.
- **Scanned copy** simulates a phone photo of an exercise book in the PDF and
  first-page preview. It adds a date/page box, grey ruling, faint reverse-side
  ink, page curl, uneven colour and light, shadows, grain and soft focus.
  Each page is a raster image at about 305 dpi, so the
  PDF no longer contains editable vector strokes. The individual SVGs keep the
  selected pen style without the camera effects.

The switches only affect output. They reuse the same writer bank. In SSH mode,
update the worker's `hwclone/` directory as well as the desktop client.

### Messiness

In **Generate**, click each control to cycle **Off → Light → Medium → Heavy**.
Off keeps the profile's original rhythm and occasional false starts. The four
controls add effects independently on the next **Build & render**:

- **Corrections** adds crossed-out false starts, zigzags, loops, dense fills,
  corrections above or after a word, caret insertions and partial retracing.
  With suitable tagged letters, an `h` can be written over an `n` or an `o`
  over an `a`. Edits use generated ink; the source and bank stay intact.
- **Drift** varies spacing between lines, the baseline, letter height and slant.
- **Speed** progressively accelerates the writing and joins nearby pen strokes.
- **Ink** varies pressure along strokes and between words. It turns on
  **Ballpoint pen**; switching back to uniform strokes resets Ink to Off.

The line effects skip equations, diagrams and lines containing inline math.
The same document, bank, settings and seed reproduce the same marks.

### Choosing where corrections go

Use these optional, single-word markers in prose. They work with Corrections
off. The source keeps the markup; the page shows only handwriting.

| Source | On paper |
| --- | --- |
| `the {{insert:small}} house` | A caret between “the” and “house”, with “small” above it |
| `{{fix:form\|from}}` | “form” struck through, followed by “from” |
| `{{strike:very}} cold` | A single line through “very” |
| `{{scribble:old}} new` | A varied scribble over “old” |

Keep markers separated from other words by spaces. Punctuation can follow
the closing braces. A marked prose line skips automatic corrections. Unmarked
lines still follow the selected profile and Corrections level. Automatic marks
use seeded placement and space checks, not language understanding. No LLM
is called; an external editor can supply the same markup.

### Contextual OCR

Studio automatically fits a small model to this writer's approved single-character groups
on demand. Start with at least three examples each of `0`, `θ` and other
single-character negatives outside `0 θ Q 4 d`. Include varied equations and
several examples of `Q`, `4` and `d` for those classes. Use one or two pen paths
per group. A new writer without enough examples still gets ordinary OCR.
Review shows `old → new` for pending corrections. Approving a correction makes
it available for the next fit; model suggestions do not train themselves.

The row classifier skips likely large frames and axes before OCR. Fractions,
scripts and mixed mathematical regions get geometry hints. These hints do not
turn an equation into verified prose. Studio uses strict matching and retries
unresolved words on provisioned GPU workers with TrOCR Base. The separate
experimental CLI `--dual` mode uses TrOCR Large. In that mode both Small views must match at 0.60+
and Large at 0.70+. A retry without a detached low edge mark needs 0.80+ on both
Small views as well as the Large check. A removed mark remains in the native
recording. The word bank keeps the top eight automatic examples per spelling
and writing mode, plus all manually approved examples.

For batch use, with a single writer's reviewed and pending recordings:

```bash
hwclone train context reviewed/*.json --writer Ann --out ann.npz
hwclone verify-words incoming/*.json --context-model ann.npz --symbols-only --out suggestions
hwclone verify-words incoming/*.json --context-model ann.npz --dual --out checked
```

`--symbols-only` needs no OCR weights. To use an explicit matching checkpoint
instead of fitting from the Studio library, set `HWCLONE_CONTEXT_MODEL` to its
path on the worker. The model refuses other writer IDs. For offline dual OCR,
cache `microsoft/trocr-large-handwritten` at
`e68501f437cd2587ae5d68ee457964cac824ddee` on that worker first.

### Making new words look like your handwriting

Use **Letters** twice to get lowercase and uppercase practice prompts. Copy each
letter separately with a clear gap and preserve the line breaks. Inspect dots and
crossbars before approving. A supplied line of at least three spaced single ASCII
letters produces `char` suggestions. You can also tag individual letters manually.
Five distinct short lowercase letters (e.g. a, c, e, n, o) give the bank a physical
height reference. For consistent scale, keep page width and calibration consistent.

Studio prefers recorded words. If an English word is missing and every letter has
a reviewed example, Studio assembles it from those letters. It preserves trailing
sentence punctuation. The result count distinguishes recorded words from assembled
ones. **Mixed** means the font supplied only the missing letters, while **font**
counts whole words drawn by the fallback font. Look for **Record:** after rendering
and practice those letters, preserving case. Approximate character cuts from prose
alignment aren't used to assemble words.

### Lettering profiles

In **Generate**, choose a profile before **Build & render**. Each step adds to the previous one:

1. **Letters** (default): recorded words, then individual letter samples.
2. **Groups**: reuse two to four adjacent reviewed characters in their original positions.
3. **Context**: prefer examples with matching neighbors or word boundaries.
4. **Spacing**: estimate gaps from nearby letters and reuse short, joined word tags inside
   longer words. Use **Joins** in the prompt picker. Write each group naturally with
   generous space between groups. Approve the complete group as one `word`; don't
   cut a continuous stroke. For example, a single-stroke `re` can be reused in `remove`.
   For gap learning, tag adjacent but unconnected characters in normal prose separately.
5. **Neural line**: additionally train a small trajectory decoder on verified prose.
   Requires at least one sufficiently detailed verified line. The decoder refines
   interior points across a line while preserving its stroke endpoints and lifts.

The CLI equivalents are `hwclone train bank --lettering letters|clusters|context|rhythm|neural`
(pick one value, with the usual export paths and `--out`). For research, `hwclone
sample-lines TEXT CHECKPOINT PDF` samples a synthesis checkpoint directly, without
the bank or fallback. This expects plain text with explicit line breaks.

## Diagrams

Choose a guide before importing or drawing. Use one path per pen stroke. Matching
uses shape and relative position and can leave ambiguous, split or joined strokes
untagged. Manually group such strokes. For a custom guide, paste the following in
**Text / free** and choose **Custom paths**:

```json
{"paths":[[[0,0],[30,0]],[[30,0],[45,15],[30,30],[15,15],[30,0]]]}
```

Generate accepts a guide name (`Primitives`, `Free body`, `State machine`, `Flowchart`,
`Organic`) or path data with optional labels. Coordinates are in mm, y down. For example:

```drawing
{"paths":[[[0,0],[30,0]],[[30,0],[45,15],[30,30],[15,15],[30,0]]],"labels":[{"text":"A","x":27,"y":10}]}
```

Approved lines and curves inform the drawing style. The document supplies the geometry;
Studio doesn't infer engineering connections or biological structures from freehand ink.

**Insert drawing → SVG** inserts an editable example. Replace it with inline
SVG in a fenced `svg` block, for example:

```svg
<svg viewBox="0 0 200 110">
  <path d="M10 90 H190 M30 100 V5 M30 70 C90 70 65 15 132 15 S165 60 190 60"/>
  <circle cx="132" cy="15" r="3"/>
  <text x="132" y="7" text-anchor="middle">peak</text>
</svg>
```

Paths, basic shapes and transformed groups become single-pen outlines, and
simple text becomes horizontal handwriting. Each move starts a fresh pen
stroke. The geometry is fitted proportionally; CSS styling, fills and font
choices are not reproduced. Expand references and convert complex objects
to paths first. Embedded images, links and scripts are rejected.

## Intuos hardware check

Use **Write & draw → Pointer** to exercise the canvas without a tablet. Keep test
drawings under a separate writer. When the tablet is available:

- Connect it, open **Write & draw**, and choose the pen device. Discovery requires
  read access to the tablet's `/dev/input/event*` node. Check the device ACL if absent.
- Check hover, corners, circles and diagonal lines. The tablet maps to a centered
  area preserving its axis aspect ratio. Adjust px/mm against a measured stroke;
  the ruling is 12 mm. Check physical size again after resizing.
- Vary pressure, lift between strokes and try the eraser if present (undo last
  stroke). Save and inspect `ink.json` for separate strokes, elapsed milliseconds,
  normalized pressure and optional raw tilt. Check focus loss and unplug/reconnect.
- Reopen the recording, review and generate a short document with known words.

Automated device checks use synthetic evdev frames. With the optional local fixture
`out/saber-demo-notes/Metric Spaces Week 1.sba`, run the native import-to-render test:

```bash
cargo test --manifest-path desktop/Cargo.toml -- --include-ignored
```
