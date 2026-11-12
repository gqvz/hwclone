# hwclone.plotter

Turns an `InkDocument` (pen strokes in page mm) into GRBL G-code, simulates it, and streams it to an
Arduino running GRBL. Hardware design lives in `hardware/` (start with `hardware/README.md`).

## Modules

| Module | Purpose |
|---|---|
| `machine.py` | `MachineConfig` (+ `BedConfig`, `PageConfig`, `PenConfig`, `FeedConfig`), `load_machine(path)` (TOML), validation (`MachineConfigError`) |
| `gcode.py` | `PlotOptions`, `generate_gcode(doc, machine, opts)`, `generate_all` (one program per page), `BoundsError` |
| `sim.py` | `parse_gcode`, `simulate -> SimResult`, `sim_to_svg`, `sim_to_png` |
| `sender.py` | `GrblSender`, `GrblError`, `GrblAlarm`, code tables |
| `patterns.py` | calibration G-code (`python -m hwclone.plotter.patterns hardware/patterns`) |

## Machine config (TOML)

See `hardware/machine.example.toml` (servo) and `machine.zaxis.toml`. Sections: top-level `accel_mm_s2`;
`[bed] width_mm height_mm`; `[page] origin_mm flip_x flip_y`; `[pen] variant up_gcode down_gcode settle_ms
servo_s_up servo_s_down z_up z_down_min z_down_max z_follow_pressure z_feed`; `[feed] draw_min draw_max
draw_default travel use_g0`. Template fields: `{s}`, `{z}`, `{f}`, `{dwell_s}`.

**Coordinates.** Page mm (y down, origin top-left) -> machine:
`mx = ox +/- x`, `my = oy -/+ y` with `(ox, oy) = page.origin_mm`; default `flip_y = true` (machine y up).
Any point outside `[0, W] x [0, H]` raises `BoundsError` (never clipped silently).

## G-code generation

* Header `G21 G90 G17`, pen up, then per stroke: `G0` travel (or `G1 F<travel>` if `use_g0=false`),
  pen down macro, `G1` segments, pen up macro. A `G4 P<settle_ms/1000>` follows each pen macro (GRBL `P` is in seconds).
  Footer: pen up, `G0 X0 Y0`, `M2`.
* **Feed.** Per segment, the arriving-point speed (mm/s) x 60 x `feed_scale`; a stroke is split into `F` runs
  whenever speed deviates > 25 % from the run mean (run feed = median), clamped to `[draw_min, draw_max]`. No
  speed data -> `draw_default`.
* **Z variant.** Depth from pressure: `z = z_down_min + p * (z_down_max - z_down_min)`, per stroke mean
  pressure (missing -> 0.5), or per point (`G1 X Y Z`) if `z_follow_pressure`. Servo variant ignores pressure.
* **Degenerate strokes.** Zero-length strokes are skipped; strokes < 0.2 mm (and single points) become a dot:
  pen down, 0.1 mm move, pen up. Consecutive duplicate points are dropped.
* **Travel optimisation.** Strokes are grouped by `unit_id` (no id = own group). Inside a group order and
  direction never change. Groups are reordered greedy nearest-neighbour from the origin, then 2-opt segment
  reversal (groups keep their own direction; vectorised, <= `two_opt_passes` passes). Random layouts typically
  cut pen-up travel by > 50 %. Note this changes writing order across units; disable with
  `optimize_travel=False` if you need reading order (e.g. to let ink dry in sequence).
* Comments `; unit <id>` mark units; the header reports naive vs optimised travel.

## Simulator

`simulate(text, machine) -> SimResult(moves, draw_mm, travel_mm, est_time_s, pen_state_errors,
bounds_errors, warnings)`. Pen state: servo variant from `M3 S` (closest of `servo_s_up/down`) and `M5`;
Z variant from Z below `(z_up + z_down_min)/2`. Errors: `G0` with pen down, motion outside the bed, program
ending with pen down. A `G1` with pen up counts as travel (legal). Time uses a trapezoidal profile per segment
with junction speeds `min(v_i, v_j) * (1 + cos(theta))/2` and forward/backward acceleration passes
(simplification of GRBL's junction-deviation planner; typically within ~10 % of real time for handwriting);
rapids run at `feed.travel`; dwells are added. `sim_to_svg`: black pen-down, light red dashed travel, grey bed,
green dashed page outline. `sim_to_png` renders the same with Pillow.

## Sender

```python
with GrblSender("/dev/ttyUSB0") as s:  # or any object with write/readline/in_waiting
    s.wake()
    s.unlock()
    s.home()
    res = s.stream(gcode, progress=lambda sent, acked, total: ...)
    s.wait_idle()
```

* Character counting: the bytes of unacknowledged lines never exceed 127 (buffer 128 minus one); each
  `ok`/`error:n` pops the oldest line. `?` polls every `poll_interval_s`; `status()` parses `<State|MPos|FS|Bf>`.
* `pause()` = `!`, `resume()` = `~`, `abort()` = 0x18 soft reset (stream stops, `StreamResult.aborted`).
  Re-home after an abort mid-move (GRBL alarm 3 semantic).
* `error:n` raises `GrblError(code, meaning)` unless `continue_on_error=True` (collected in
  `StreamResult.errors`); `ALARM:n` raises `GrblAlarm`.
* `dry_run=True`: no port; validates with the simulator and returns the estimated time and errors.
* Single-threaded loop; `pause/resume/abort` are safe from another thread, `status()` is not.

## Tests

`tests/test_plotter_*.py` (FakeGrbl serial emulator with a 128-byte RX buffer in `test_plotter_sender.py`).
`uv run pytest tests/test_plotter_*.py -q`, `uv run ruff check hwclone/plotter tests/test_plotter_*.py`.
