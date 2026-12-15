# Native Saber handwriting evaluation

Source: [hankertrix / Uni-Stuff](https://github.com/hankertrix/Uni-Stuff/tree/cfba6f708533aa54cb373612ac62ada563df32a9),
licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The author describes the `.sba` files as their handwritten Saber exports. The local
comparison sheets are modified, individually scaled representations of those paths
and generated renditions under the same licence.

## Writer-specific symbol context

The first experiment used the same frozen 73,292 suggestions as the audit below.
I visually labelled 480 groups, first sampling 240 `0/O/o` predictions and then
retrieving 240 confusing paths by similarity to four marked thetas. This enriched
set deliberately overrepresents similar shapes and **is not a random accuracy
estimate**. The retrieval seeds came from the labelled pool. No evaluation
archive supplied a training path. Archives with zero-based index divisible by
four were withheld from fitting (37 archives, 294 pages, 17,293 tags).

The 108 → 32 → 6 network uses 32 sequential XY samples, normalized width and
height, lift and interior-ink features, and a 4 × 10 grid of nearby ink. It
distinguishes `0`, `θ`, `Q`, `4`, `d` and other. At inference, neighbouring
numbers favour zero and trig functions favour theta only with central ink.
The original OCR context is frozen for the pass. A nearest-template check and
0.97 softmax cutoff suppress unfamiliar and low-confidence guesses. Neither is
a calibrated probability. The 3,686 learned parameters and normalized reference
paths occupy 94,758 bytes for this writer. Training used CPU PyTorch locally;
CUDA is selected automatically where supported. Inference is NumPy on CPU.

* Exploratory ablation on cropped neighbourhoods: shape alone suggested 33
  correct changes, shape plus nearby ink 39 on the 121 withheld cases.
* Full-page replay used 343 training groups (16 additional groups exceeded the
  two-stroke limit). It proposed 213 changes. Of 101 identifiable targeted cases,
  58 matched before and 88 after; 20 ambiguous/other examples were not scored
  as named symbols. It recovered 21/24 thetas, including all eight called `0`,
  and raised zero matches from 48/54 to 51/54. All changes stayed pending.
* A preliminary check caught `6` being changed to `0`. Zero replacements are now
  restricted to `O`, `o` and a small set of punctuation-like confusions. On a
  separate 100 changed groups outside the labelled set and preliminary check,
  I could confirm 91 visually and left nine uncertain. Most were zeros.
* The stacked-fraction detector found 137 candidates when applied to the original
  multi-stroke groups in those archives. All 30 inspected examples (seed 76)
  looked like fractions. This tests structure only, not the numerator text or
  denominator text. Superscript/subscript links are heuristic and unscored.
* Replaying the previous 480 strict English approvals through the new bank limit
  kept 158 examples representing all 99 spellings, with eight rather than 318
  instances of `the`. This is a bank selection rule, not a deletion of ink.
* On the three prose reference pages, Large alone matched 172/203 overlapping
  predictions versus Small's 177/197. Requiring identical line-derived word
  labels and stroke IDs across both checkpoints still left 13 errors in 143
  overlapping alphabetic predictions of length three or more. Both misread
  `that` as `their`. The opt-in dual crop experiment replayed cached Small views
  with fresh Large crops: 14/15 overlapping approvals matched the reference,
  including the same `the` boundary discrepancy described below. Two approvals
  were outside the marked lines. This did not demonstrate an accuracy gain.
  The cached replay lacked alternative crops; detached-punctuation recovery
  was tested separately, not scored in this comparison.

Local benchmark outputs under `out/uni-saber/`: `ink-context.npz`,
`math-labels.json`, `context-final.json`, `theta-final-labeled.png`,
`context-final-check-labeled.png`, `fractions.png`. These are writer-specific
research artifacts under the source licence, not default models for new users.

## Blind annotation audit

For the restored full-run library, sort the recording keys, walk sessions and tags
in storage order and sample without replacement from 73,292 pending tags. Seed 304
selected 100. I transcribed the dark strokes with nearby ink shown in grey before
opening the predictions. Exact case, label and grouping were required; uncertain
readings counted as unconfirmed. This is a visual spot check by the assistant,
not an independently annotated reference set.

| Subset | Exact matches / sampled |
| --- | ---: |
| All pending | 31/100 (Wilson 95% interval 23–41%) |
| Word type (includes digits and variables) | 22/62 |
| Symbol type | 9/38 |
| One / two / three or more characters | 18/64, 4/9, 9/27 |

By course: CY1602 6/28, MA1001 6/13, MA2001 2/5, MA2002 1/2, MA2003 4/10,
MA2006 4/14, MA2024 3/4, MA3001 1/3, MA3002 1/9, MA3006 0/3, MA3010 3/9.
The course samples are too small for rankings. Examples: `increase` and `surface`
matched, `Hz` gained an absent `k`, two bars of `=` were repeatedly read as `−`,
and a fraction was called `relish`. A tag's type is an OCR output, not ground
truth for whether the underlying region is prose, maths or a diagram.

Run `python examples/audit_tags.py LIBRARY_ROOT NEW_DIRECTORY --seed 304`.
Read `blind.png` before `key.json`. Use `--auto` to sample automatic approvals.

### Unattended word verification

Studio runs verification automatically after **Import Saber → Choose Saber note**.
For existing OCR recordings use `hwclone verify-words notes/*/ink.json --out checked`
with a fresh output directory. The command writes standalone checked exports.
Both paths retain the original strokes. Only pending TrOCR words of at least three
ASCII letters on unverified free Saber pages qualify. Re-read just the assigned
strokes, first tightly cropped and then with 80 px extra horizontal and 16 px
extra vertical margins per side. Both readings must match the line-derived
word exactly, including case, with each beam score at least 0.80.
These are correlated readings from one model, not independent probabilities.
Accepted tags carry `auto_verifier`, checkpoint and both scores. New OCR imports
also store `line_score`. Abstentions stay pending and the entire page stays
ineligible for prose training.

On Kratos, the RTX 5070 Ti trained the context model on 343 examples. Replaying
the stored OCR groups from all 147 archives (1,232 pages) took 23.1 seconds on
CPU and produced 924 pending suggestions including 111 thetas. The held-out
subset retained the same 21/24 theta result. Training archives are included in
the overall count, not in that accuracy figure.

On the three marked English pages, TrOCR Base alone had 176/204 exact overlapping
predictions vs Small's 177/197. We keep Small for lines. Retrying only unresolved
words with Base at the same two-view threshold recovered 22/23 exact approvals
vs 14/15 with Small alone, with the same punctuation mismatch. On 27 other
shuffled notes (seed 708), 71 of Base's 150 approvals were outside the original
Small pool. Of those 71, I could visually confirm 68 exactly; three disagreed
on the case of `substituting`. This checks additional approvals for one writer,
not general recognition accuracy.

### Results on the frozen pending pool

On Kratos, scoring the 12,318 eligible tags (24,636 crops, batches of 32 across
recordings) took 439 seconds including reading the files, excluding model loading.
The run saved predictions separately; the original library was not changed.

| Minimum score on both crops | Accepted | Distinct spellings | Exact stroke + label matches on prose references |
| --- | ---: | ---: | ---: |
| No crop check, all tags | 73,292 | — | 177/197 |
| No crop check, eligible words | 12,318 | — | 137/153 |
| 0.60 | 836 | 226 | 21/22 |
| 0.80 | 480 | 99 | 14/15 |

The prose denominator counts predictions touching at least one of the 209
reference words. At 0.80, only 14/209 reference words were recovered exactly.
The lone mismatch is `the` on archive 106 page 3: the manual box includes
stroke 259, apparently a comma after `increases`. OCR selected 260–261.
The table retains the original reference. A higher score alone cannot guarantee
the stroke boundaries.

Separate blind samples excluded the baseline sample and archives 098, 099,
104 and 106. Seed 305 selected 100 of the strict matches: 100 matched visually
(Wilson 95% interval 96–100%), but 71 were `the`, and 318/480 in the pool were
`the`. Seed 306 sampled 100 additional matches with minimum score in [0.60, 0.80):
98 matched visually; `When` and `Significant` differed in case. These checks
measure selected tags from one writer, not accuracy on new writers or all ink.
The strict rule covers 0.65% of pending tags, leaving 72,812 pending.

For a generation check, replay the saved crop scores and add 388 accepted
words from 84 archives outside enrollment, development and holdout to the
222 reviewed tags. With Letters, normal mode and seed 0 on the same 209 words,
whole-word retrieval rose from 67 to 71, with no font substitutions in either
run. Mean nearest-ink distance went from 5.296 to 5.300 (lower is better).
This improves retrieval coverage but shows no improvement in shape fidelity.

### Maths: correcting a repeated error

Two similarly long, nearly horizontal paths aligned vertically but separated
by 20–72% of the first bar's width are candidates for `=`. Skip candidates
with another stroke crossing or stacked nearby in the same detected row.
In 50 random two-bar candidates (seed 412) all looked like equals signs;
32 were tagged `−` and 11 `#`. The importer now changes only those two OCR
suggestions, preserves `ocr_identity`, and keeps the result pending. Replaying
the geometry on stored groups found 241 corrections (185 minus, 56 hash),
including those 43 sampled cases. This rule does not interpret complete equations.

## Scope

All 147 distinct archives were checked against their Git blob hashes and passed
the importer: 1,232 nonempty pages, 352,838 strokes, 5,321,910 points. Most pages
contain maths, calculations or figures. The handwriting experiment below concerns
English prose by one writer. Bulk import did not imply approval for training.

- **Enrollment:** MA2024 tutorial 6, pages 1 and 3. One complete prose transcript,
  plus 216 reviewed character and word tags across those two pages. Studio built a
  local unit bank, line style and statistics. No neural model was fine-tuned.
- **Development:** tutorial 10, page 1. With a supplied transcript, recovering
  sloping rows from pen returns improved the line count from 4 to 10 (10 expected).
  Exact word-to-stroke matches went from 1 to 81 of 84. The remaining discrepancies
  included punctuation. This page was used to develop the splitter.
- **Holdout:** 32 English lines from tutorial 2 page 4, tutorial 7 page 3 and
  tutorial 9 page 3. The 209 reference words were manually transcribed and
  delimited from original ink. Numbers, equations and sentence punctuation were
  excluded. Each renderer received the same text and reviewed enrollment, normal
  mode and seed 0. Both ran bank building, layout and rendering. The baseline
  was the unmodified `a5b766f` checkout.

## Holdout results

| Measure | Original v3 | Updated |
|---|---:|---:|
| Whole-word bank hits | 67 | 67 |
| Words composed from reviewed letters | 0 | 129 |
| Fallback words | 142 | 13 |
| Mean symmetric ink distance, pixels | 5.73 | 5.29 |
| Mean absolute log width/height ratio error | 0.489 | 0.178 |
| Mean absolute stroke-count error per word | 2.58 | 0.80 |
| TrOCR word error rate | 22.49% | 2.39% |
| TrOCR character error rate | 12.05% | 1.01% |

For shape distance each word's bounding box was independently mapped to 290 × 55
pixels, with 2-pixel strokes. The score averages the distance from ink pixels to
the nearest opposite ink pixel in both directions. Lower is closer; 135 of 209
words improved. Aspect error is measured separately before scaling. These scores
do not measure joins across words, page spacing or whether a human would identify
the writer.

For readability, the cached TrOCR Small handwriting model read each generated
line using the Saber line rasterizer. Word and character edit counts were summed
and divided by reference lengths after lowercasing and keeping English letters
and spaces. Layout changed from 38 rendered lines to 37. OCR is a readability
proxy, not a handwriting identity score. These results are specific to this
writer, transcription, seed and selection of passages.

The local run under `out/uni-saber/` contains `source.json`, `inventory.json`,
the isolated Studio library, `holdout-original.pdf`, `holdout-current.pdf`,
`review.pdf`, `review.png`, word-level measurements and `ocr.json`. Source
archives, annotations and generated models stay out of Git.

## Follow-up: why some words still looked typed

The previous renderer switched the entire word to Hershey if even one letter was
unavailable. All 13 such occurrences in the passage involved `B D H I S z`.
The new renderer keeps reviewed letters and substitutes only missing ones in ASCII
alphabetic words. Studio lists these letters after generation. Sentence punctuation
may still be synthetic; counts below concern the alphabetic passage only.

| Same 209 words | Whole font | Mixed | Fully writer-sourced | Stroke-count error | Ink distance | TrOCR word error | TrOCR character error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prior result | 13 | 0 | 196 | 0.804 | 5.294 | 2.39% | 1.01% |
| New renderer, same enrollment | 2 | 11 | 196 | 0.713 | 5.307 | 3.35% | 1.18% |
| Plus six reviewed examples | 0 | 0 | 209 | 0.651 | 5.296 | 2.39% | 1.01% |

The two whole-font cases were standalone `B`s. The six extra examples were
manually selected from MA2024 tutorials 1 and 8, MA3001 CA3 and the MA3006 finals
formula sheet. The passage informed which letters to collect, so this is a targeted
repair on a known text, not a fresh generalization test. On just the 13 affected
words, mean stroke-count error went from 3.31 to 1.85 to 0.85, and ink distance
from 5.38 to 5.60 to 5.15. Across the full passage, stroke counts improved,
but the normalized shape score did not. Tightening gaps according to neighboring
stroke clearance increased error to 5.321 with the extra letters; that experiment
was discarded. See `out/uni-saber/fallback.png` and `holdout-extended.pdf` there.

### Research directions

- [My Text in Your Handwriting](https://doi.org/10.1145/2886099) (2016):
  sample selection and synthesis from an annotated collection. Try selecting
  compatible neighboring examples jointly rather than sampling independently.
- [Generating Handwriting via Decoupled Style Descriptors](https://arxiv.org/abs/2008.11354)
  (2020): separate writer style from character style in stroke generation. A
  learned missing-letter prior would need multi-writer digital ink for validation.
- [BoundInk](https://arxiv.org/abs/2604.02103) (2026 preprint): explicitly model
  boundaries. First collect repeated pairs in natural words, including pen lifts,
  then compare pair spacing, vertical offsets and join rates on unseen words.
  Preserve gaps for writers who print; don't add arbitrary connecting strokes.
- [DiffInk](https://arxiv.org/abs/2509.23624) (2025, revised 2026): generate
  trajectories for a complete line, evaluating content and style separately.
  Its Chinese benchmarks don't establish performance on English Saber notes.

For the next comparison, freeze the bank before selecting another page, and add
blind side-by-side writer-likeness judgments alongside OCR and geometric scores.

## Cumulative lettering experiment

The expanded 222-tag bank above was fixed for the first five rows. All rows use
the same 209 words; these are repeated comparisons on one known passage, not
independent tests of new writers. Shape and style errors are averaged over seeds
0–4, while local TrOCR read the 37 rendered lines for seed 0 only. Lower is better.

| Studio profile | Ink distance | Direction | Turns | Log aspect | Lift count | Word edits | Character error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Letters | 5.432 | .1820 | .1110 | .1763 | .645 | 5 | 1.01% |
| Groups | 5.394 | .1843 | .1101 | .1658 | .649 | 6 | 1.26% |
| Context | 5.382 | .1850 | .1085 | .1665 | .656 | 5 | 1.35% |
| Spacing | 5.349 | .1843 | .1081 | .1689 | .656 | 6 | 0.93% |
| Neural line | 5.339 | .1847 | .1100 | .1680 | .656 | 5 | 0.93% |
| Neural line + re-tagged joins | 5.236 | .1835 | .1094 | .1599 | .527 | 6 | 1.18% |

Groups extracted 157 overlapping runs from adjacent tagged characters. The seed 0
render used 125 groups. Context prioritizes the most matching known neighbors.
Spacing learned from 82 measured gaps with rare pairs pulled towards the writer's
typical spacing. None of the seven short joined words already in the bank occurred
inside longer words in this passage. A separate run therefore re-tagged 16 intact
two-letter strokes from the original training page, including `mo`, `re` and `ve`.
This changed the annotation budget and replaced some whole-word examples.
Compared with Letters, it lowered average shape distance by 3.6%, lift-count
error by 18.2% and log aspect error by 9.3%. Direction error rose slightly
and OCR made one more edit. No profile won every metric, so Letters remains
the default. The joined run reused 65 whole words and assembled 144 without
font fallback at seed 0.

Neural line trains a temporal convolution network for 160 steps on the 14 verified
lines. It predicts alternate interior points from a sparse trajectory and pooled
line features, with corrections capped at 0.09 x-height per axis. It still uses
the bank for content. Separately, direct generation from text with a fresh
Graves network (64 hidden units, two layers, six mixtures, four window components,
150 CPU steps, batch 4, maximum 420 points per training sample, no pretraining)
produced illegible ink. TrOCR had 98.91% character error and 124.88% word error
(insertions can take edit distance above 100%). No validation split was used.
The direct model was not used for any of the bank-guided results.

### Measuring style without OCR

`hwclone compare-style out/uni-saber/holdout-neural.json` accepts a JSON list of
rows ending in `[reference_paths, generated_paths]`. Each path is a sequence of
`[x,y]` points, y-down, in pen order. Use matched words with nonzero width and
height. Each stroke is resampled at about 12 intervals per word height. Compare
arc-length-weighted pen direction (16 circular bins) and absolute turning angle
(8 bins) using total variation distance, then average over words. Lift error is
the absolute difference in within-word pen lifts; aspect error compares log
width/height. The measures describe geometry and motion, not writer identification.
For a control, original v3 with frequent font fallback scored .339 direction
and .150 turns at seed 0. The extra-letter baseline scored .175 and .112.

Local files: `profiles-comparison.pdf`, `joins-comparison.pdf`, `holdout-direct.pdf`,
`holdout-neural.pdf`, `holdout-joins.pdf`, `profiles.json` and `seeds.json` under
`out/uni-saber/`. The side-by-side PDFs scale words individually. Check the
full-page PDFs for spacing and layout.
`blind.pdf` randomizes Letters and Neural line with re-tagged joins per row.
Record A, B or tie before opening `blind-key.txt`. No human ratings have been
collected yet.
