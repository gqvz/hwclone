# Documentation index

Top level: [README](../README.md) (quickstart, DSL, CLI), [HUMAN_TODO](../HUMAN_TODO.md) (ordered manual steps),
[PLAN](../PLAN.md) (interface contract), [DECISIONS](../DECISIONS.md) (design decisions D-1 to D-57).

## Software modules

| Doc | Contents |
|---|---|
| [capture.md](capture.md) | Capture app module architecture (recorder, canvas, coverage, prompts, tagging, store, export) |
| [data.md](data.md) | Data pipeline: schema loading, cleaning, line splitting, normalisation, stats, coverage, alignment; IAM-OnDB layout and download steps |
| [model.md](model.md) | Synthesis network, training/fine-tuning, unit bank, line style; pretraining hyperparameters and timings |
| [layout.md](layout.md) | Parser, MathJax math layout, circuit and plot layout, page flow |
| [realize_render.md](realize_render.md) | Layout to pen strokes (routing, fitting, speed/pressure, realism) and PDF/SVG rendering |
| [plotter.md](plotter.md) | Machine config, G-code generation, simulator, GRBL sender |
| [synth_cli.md](synth_cli.md) | Synthetic data generator and CLI usage |

## Capture app

| Doc | Contents |
|---|---|
| [../capture/README.md](../capture/README.md) | Develop, deploy (GitHub Pages / Vercel), how to record, tips for passive styli |

## Hardware

| Doc | Contents |
|---|---|
| [../hardware/README.md](../hardware/README.md) | Overview of the two plotter variants, build order, safety |
| [../hardware/mechanics.md](../hardware/mechanics.md) | CoreXY frame, rails, belts, carriage, pen lifts |
| [../hardware/electronics.md](../hardware/electronics.md) | Uno + CNC Shield, TMC2208, Vref, power, endstops, wiring |
| [../hardware/firmware.md](../hardware/firmware.md) | GRBL forks, flashing, pen mapping, fallbacks |
| [../hardware/calibration.md](../hardware/calibration.md) | GRBL `$` settings, steps/mm, calibration procedures |
| [../hardware/bom.md](../hardware/bom.md) | Bill of materials and totals (also `bom.csv`) |
