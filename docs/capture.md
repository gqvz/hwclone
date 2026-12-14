# Studio: recording and review

[Launch on Linux](../README.md#linux-studio). Studio uses GPUI with a local Python worker,
one JSON request per process. `HWCLONE_PYTHON` overrides the checkout's `.venv/bin/python`.
The library lives in `$XDG_DATA_HOME/hwclone` (default `~/.local/share/hwclone`).
Set `HWCLONE_STUDIO` to a separate directory for testing. Back up `notes/`, including
both `info.json` and `ink.json` in each recording folder.

## Saber

1. Set the writer and writing mode before importing. Pick **Prose**, **Math** or
   **Symbols** for a practice prompt, or supply your own. Write in Saber using the
   same line breaks. Export the native `.sba` with pen strokes. Studio also reads
   direct BSON `.sbn2` and page-based JSON `.sbn` (legacy support tested on fixtures).
2. In **Import Saber**, choose the note. Use `---` on its own line between pages,
   or paste `{"1":["First line","Second line"],"3":["A third page"]}`.
   The latter leaves page 2 unlabelled. Blank entries in a line list can skip lines
   when the list length matches the detected line count. Blank input skips recognition.
   **Local OCR** uses TrOCR for English handwriting; first use downloads weights.
   Supplied text bypasses OCR. No note upload is needed.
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
