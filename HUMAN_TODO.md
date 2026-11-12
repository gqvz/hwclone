# HUMAN_TODO: what only you can do

Everything software-side runs without you; these are the steps that need a human, a tablet, a GPU or a
soldering iron. Do them in order. Time estimates are for one person; "wall" includes waiting.

## Summary

| # | Step | Hands-on | Wall |
|---|---|---|---|
| 1 | Deploy capture app, set up tablet, calibrate | 1 h | 1 h |
| 2 | Record data (about 36 short sessions) | 12-14 h | 2-3 weeks |
| 3 | Check coverage (repeat with step 2) | 0.2 h | |
| 4 | Register for IAM-OnDB, download | 0.5 h | a few days (approval; unverified) |
| 5 | Pretrain on IAM-OnDB (GPU) | 1 h | 4-8 h (+ setup) |
| 6 | Fine-tune on your data, build bank | 0.5 h | 1 h |
| 7 | Render test PDF, judge, tune | 1-2 h | |
| 8 | Buy plotter parts (about $205 servo / $232 Z) | 1-2 h | 1-4 weeks shipping |
| 9 | Assemble, wire, flash, load settings, home | 12-20 h | two weekends |
| 10 | Calibrate | 3-5 h | |
| 11 | First plot | 1-2 h | |
| | **Total hands-on** | **about 35-50 h** | **about 4-6 weeks elapsed** |

Steps 4-5 can run in parallel with step 2; steps 8-10 can run in parallel with steps 2-7 (do 8 early, shipping is slow).

**Safety.** Never leave the plotter running unattended (stay within reach of the power switch; an
unattended pen-down stall can burn the paper or the pen carriage, and a stuck servo can overheat). Use an enclosed,
fused 24 V supply and never touch the mains side powered. Never connect or disconnect motors with power on
(it kills drivers). See [hardware/README.md](hardware/README.md).

---

## 1. Deploy the capture app and calibrate the tablet

**Goal:** the capture app runs over https on the Samsung tablet, installed to the home screen, with `px_per_mm` calibrated.

1. Push this repo to GitHub, then either:
   * **GitHub Pages:** `mkdir -p .github/workflows && cp capture/.github-workflow-example.yml .github/workflows/capture-pages.yml`, commit, push, then repo Settings, Pages, Source = "GitHub Actions". Wait for the workflow. The site is at `https://<user>.github.io/<repo>/`.
   * **Vercel:** import the repo, Root Directory `capture`, enable "Include source files outside of the Root Directory" (needed for `../shared`). `capture/vercel.json` sets build/output.
2. On the tablet open the URL in Chrome, menu, "Add to Home screen" / "Install app".
3. On the Home screen of the app: fill in device model, stylus, posture, notes. Tap **Calibrate screen**, lay a credit card (85.6 mm wide) on the display and match the on-screen bar to its width. Save.
4. Check that "persistent storage" is shown (https required); otherwise export more often.
5. Do a 2-minute test: write one prose prompt, **Save & next**, then **Export JSON** and open the file on your computer; run `uv run hwclone stats path/to/export.json`.

**Time:** about 1 h. **Done when:** the exported test file loads in `hwclone stats` without errors and shows plausible `x_height_mm` (about 2.5-5 mm).

## 2. Record data

**Goal:** enough varied samples to cover the targets below. Record in **short sessions of 15-20 minutes** (fatigue
changes your handwriting and that corrupts the style); about 36 sessions over 2-3 weeks. Rest your hand off the
screen or keep palm rejection on; write at your normal size on the ruled lines; copy prose line breaks exactly.
Tag math and diagrams **immediately after writing** them (tagging screen: tap or lasso strokes, pick identity, Assign).
The prompt mode "auto" rotates prompts by coverage need, so you mostly just follow it.

Targets (counts from `shared/vocab.json` and `shared/coverage_targets.json`):

| Category | Target | Estimated amount | Time |
|---|---|---|---|
| **Prose** | >= 90 % of the 364 contexts at 3 repetitions | see estimate below: about 120-170 prompts, about 400-500 lines | 3-4.5 h |
| **Symbols** | each of 116 vocab symbols x3 = 348 symbol instances | drills of 4-8 symbols each, biased to what is missing: about 90-110 drills | 2.5-3 h |
| **Math lines** (extra symbol context) | optional but useful: symbols in real equations | about 40 | 1.5 h |
| **Components** | each of 20 components x5 = 100 instances | covered by the circuit diagrams below, plus a few component drills if short | (included) |
| **Diagrams** | about 25 circuits (about 4 components each, gives roughly 100 component instances) + 20 graphs | 45 diagrams | 3-4 h |
| **Free mode** | 10 free-writing pages (your own text, then type the transcript) | 10 | 1-1.5 h |

**Prose estimate (be explicit):** the offline bank has 323 original passages averaging 83 characters (about 2.9
lines at 38 chars) and each touches about 60 of the 364 target contexts. I simulated the app's selection by
greedily picking the passages that add the most missing contexts: 90 % at 3 repetitions was reached after **68
prompts (197 lines)** at best; picking passages in random order needed **about 165 prompts (about 480 lines)**.
The real app scores 5 candidates per prompt (Wikipedia chunks up to 220 characters, longer than the offline bank), which sits between
the two, so plan for **100-170 prompts, roughly 400-500 lines**, and stop when `hwclone stats` says contexts
>= 90 %. The last few percent are rare bigrams (`^k`, `az`, `cy`); do not chase them.

**Mode split across all sessions** (the model takes a writing mode: neat/normal/rushed):

| Mode | Prose | Everything else |
|---|---|---|
| normal | 50 % | 70 % (symbols, math, diagrams, free) |
| neat | 25 % | 20 % |
| rushed | 25 % | 10 % |

Set the mode in session metadata on the Home screen (changing it starts a new session automatically).

**Suggested schedule (about 36 x 20 min):** 12 prose sessions, 5 symbol sessions, 2 math, 10 diagram sessions
(circuits and graphs alternate), 3 free-mode, 4 to top up what `stats` reports missing.

**Backups:** at the end of every day press **Export JSON**, save to `exports/` on your computer, and copy that folder
to a second place (cloud drive or another disk). Browsers can evict IndexedDB. Never delete a tablet session until the
export is backed up.

**Total:** about 12-14 h hands-on (including tagging overhead). **Done when:** step 3 passes.

## 3. Check coverage

```bash
uv run hwclone stats exports/*.json
```

Read the three rows: `contexts`, `symbols`, `components` (coverage %), plus the lists of missing items. The style
statistics block also shows `x_height_mm`, `pen_speed_mm_s`, `word_gap_mm`.

**Time:** minutes, after every few sessions. **Done when:** contexts >= 90 %, symbols and components at (or very close
to) 100 %, and `n_samples` matches what you recorded. Otherwise record the listed missing items and re-run.

## 4. Register for IAM-OnDB

**Goal:** the IAM On-Line Handwriting Database (about 13k handwritten English lines) used to pretrain the model.

1. Register (free, research use): https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database
2. After approval, download `lineStrokes-all.tar.gz` and `ascii-all.tar.gz`.
3. Extract both into one root, e.g. `data/iam/`, so that these exist:
   `data/iam/lineStrokes/a01/a01-000/a01-000u-01.xml` and `data/iam/ascii/a01/a01-000/a01-000u.txt`
   (layout details: [docs/data.md](docs/data.md)).
4. Verify: `uv run python -c "from hwclone.data.iam import load_iam_ondb; import itertools; print(len(list(itertools.islice(load_iam_ondb('data/iam'), 50))))"` prints `50`.

**Time:** 30 min of work; approval wait is out of my control (typically a few days; unverified). Start this now,
in parallel with step 2. **Done when:** the verification command prints 50 without warnings.

## 5. Pretrain on IAM-OnDB

**Goal:** a general handwriting synthesis checkpoint `runs/pre/best.pt`.

GPU is strongly recommended: the full model (hidden 400 x 3 layers) takes about 5 s/step at batch 32 on CPU
(about 3.5 days for 60k steps) versus about 0.15-0.3 s/step on a consumer GPU (about 3-5 h). Rent one if you do
not own one: any cloud GPU provider with a single 16-24 GB card (a T4/L4/3090/4090-class machine) is plenty; a few
dollars for about 5 h. Time-limited free GPU notebooks also work if you save checkpoints.

On the GPU machine: clone the repo, copy `data/iam/`, `uv sync`, then replace the CPU PyTorch with a CUDA build
(the lockfile pins the CPU wheel; match your CUDA version, see https://pytorch.org/get-started/locally/):

```bash
uv pip install --reinstall torch --index-url https://download.pytorch.org/whl/cu124
uv run --no-sync python -c "import torch; print(torch.cuda.is_available())"   # must print True
uv run --no-sync hwclone train pretrain --iam-root data/iam --out runs/pre --device cuda   # defaults: 60000 steps, batch 32, lr 1e-4
```

A plain `uv sync` or `uv run` re-syncs and reverts to the CPU wheel, so keep using `uv run --no-sync` on that machine.

Training logs `val` loss to `runs/pre/metrics.jsonl`; checkpoints (`best.pt`, `last.pt`) are written every 2000 steps,
so a crashed run can be inspected. Copy `runs/pre/best.pt` back to your machine.

CPU-only alternative (overnight, lower quality): `uv run hwclone train pretrain --iam-root data/iam --out runs/pre --steps 20000` (add `--tiny` or see docs/model.md for the 4x faster reduced model).

**Time:** 1 h of setup and babysitting; **4-8 h** training on a GPU. **Done when:** validation NLL stops improving
(roughly -2 to -3 nats/point, per [docs/model.md](docs/model.md)) and `runs/pre/best.pt` exists.

## 6. Fine-tune on your data and build the bank

**Goal:** `runs/me/` with `synthesis.pt`, `bank.npz`/`bank.json`, `linestyle.json`, `style_stats.json`.

```bash
uv run hwclone train finetune exports/*.json --ckpt runs/pre/best.pt --out runs/me --steps 2000   # add --device cuda on a GPU
uv run hwclone train bank     exports/*.json --out runs/me
```

(Quote globs if your shell does not expand them.) Fine-tuning uses only prose and free lines, with LSTM1 + window
frozen; on CPU it takes about 10-30 min for a few hundred lines (a GPU is optional: `--device cuda`).

**Time:** 0.5 h hands-on, about 1 h wall. **Done when:** `runs/me` contains the files above and `train bank` reports
units from tags and prose alignment.

## 7. Render a test PDF and judge quality

```bash
uv run hwclone render examples/demo.md --pdf out/test.pdf --model-dir runs/me --seed 1
uv run hwclone render examples/demo.md --pdf out/neat.pdf --model-dir runs/me --mode neat --bias 1.0
uv run hwclone render examples/demo.md --pdf out/rushed.pdf --model-dir runs/me --mode rushed --bias 0.3
```

Print or zoom in. Judge: letter legibility, slant, baseline drift, word gaps, math symbols (do they look like yours?),
circuit and plot lines. Tune: `--bias` 0.5-1.0 (higher is neater and more repetitive), `--mode`, `--seed`
(different seeds give different "takes"). If words are garbled, fine-tune longer (`--steps 4000`) or pretrain more; if
symbols are wrong, record more of them and re-run `train bank`. Garbled words fall back to Hershey automatically.

**Time:** 1-2 h. **Done when:** you would accept the neat or normal output as a handwritten page.

## 8. Buy the plotter parts

Pick a variant: **A servo** (about **$205**, no pressure variation; needs a servo GRBL fork) or **B Z-axis** (about **$232**,
pressure to depth; stock GRBL). Parts list with prices: [hardware/bom.md](hardware/bom.md) / [hardware/bom.csv](hardware/bom.csv).
Prices are approximate hobby-marketplace USD, excluding shipping/tax. Also needed but not in the BOM: a 3D printer (or print
service) for about 250 g of parts, a multimeter, calipers, hex keys.

**Time:** 1-2 h ordering; **lead time 1-4 weeks** (marketplace shipping). Order early. **Done when:** all parts are on your desk.

## 9. Assemble, wire, flash, home

1. **Mechanics** (6-10 h): print parts, cut 2020 extrusion, build the CoreXY frame and carriage, fit the pen lift:
   [hardware/mechanics.md](hardware/mechanics.md).
2. **Electronics** (3-5 h): Uno + CNC Shield V3 + two TMC2208. **Remove the M2 jumper** (leave only M0 and M1), orient drivers correctly,
   set the driver Vref to about **1.13 V for 0.8 A RMS** with the TMC2208 module's formula (confirm against your module's datasheet; the
   formula and other drivers are in [hardware/electronics.md](hardware/electronics.md)). 24 V supply with 5 A fuse; 5 V buck for the servo.
3. **Firmware** (1-2 h): variant A: compile a spindle-PWM servo GRBL fork (`vankesteren/grbl-servo`) with `COREXY` enabled;
   variant B: stock GRBL 1.1h with `COREXY`. Flash through the Arduino IDE or `avrdude`; see [hardware/firmware.md](hardware/firmware.md).
   The fork's maintenance status is unverified; fallbacks are in that file.
4. **Settings:** `$RST=$`, then load `hardware/grbl_settings_servo.txt` (or `_zaxis.txt`):
   `uv run hwclone send hardware/grbl_settings_servo.txt --port /dev/ttyUSB0`, then check with `$$`.
5. `$X` to clear the alarm, `$H` to home. If an axis moves the wrong way, fix `$3` (direction mask) before anything else.

**Time:** 12-20 h over two weekends. **Done when:** the pen carriage jogs smoothly in all directions, homes to the front-left, and
`$$` matches the settings file.

## 10. Calibrate

Procedure in [hardware/calibration.md](hardware/calibration.md); patterns in `hardware/patterns/` (regenerate with
`uv run python -m hwclone.plotter.patterns hardware/patterns`; use the `zaxis_` files for variant B):

```bash
uv run hwclone send hardware/patterns/lines_100mm.gcode --port /dev/ttyUSB0     # steps/mm ($100/$101)
uv run hwclone send hardware/patterns/servo_sweep.gcode --port /dev/ttyUSB0     # servo pen-up/down S values (zaxis: depth sweep)
uv run hwclone send hardware/patterns/square_150.gcode  --port /dev/ttyUSB0     # squareness: diagonals 212.13 mm
uv run hwclone send hardware/patterns/backlash_comb.gcode --port /dev/ttyUSB0
```

Order: steps/mm, pen height, squareness, backlash, page origin, paper registration. Put the results into your machine TOML (step 11).

**Time:** 3-5 h. **Done when:** a 100 mm line measures 100 +/- 0.2 mm, square diagonals agree within 0.5 mm, and the pen marks reliably.

## 11. Create your machine TOML and make the first plot

```bash
cp hardware/machine.example.toml hardware/machine.mine.toml      # zaxis: hardware/machine.zaxis.toml
# edit: page.origin_mm, pen.servo_s_up / servo_s_down (or z_*), bed size, feed limits
uv run hwclone plot examples/short.md --gcode out/short.gcode --preview out/short_preview.svg \
    --machine hardware/machine.mine.toml --model-dir runs/me
uv run hwclone simulate out/short.gcode --svg out/sim.svg --machine hardware/machine.mine.toml
uv run hwclone send out/short.gcode --dry-run --machine hardware/machine.mine.toml
uv run hwclone send out/short.gcode --port /dev/ttyUSB0 --machine hardware/machine.mine.toml     # real run, stay present
```

Tape A4 against the corner stop, home the machine, check pen-up above paper, then send. `send` simulates first and refuses
on pen-state or bounds errors and asks for confirmation (`--yes` skips). Watch the first minutes closely; stop
with the power switch if anything binds. Then try the full `examples/demo.md` (about 4-5 min of drawing with the fallback font; longer pages take longer).

**Time:** 1-2 h. **Done when:** a legible handwritten page with a circuit and a plot comes off the plotter on paper, inside the margins.
