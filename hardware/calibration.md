# Calibration and GRBL settings

## 1. Steps per mm

`steps/mm = motor_steps_per_rev * microsteps / (pulley_teeth * belt_pitch_mm)`

| Axis | Calculation | Result |
|---|---|---|
| X, Y (CoreXY, GT2, 20T) | 200 * 16 / (20 * 2) | **80 steps/mm** (1/8: 40, 1/32: 160) |
| Z (T8 leadscrew, 8 mm lead) | 200 * 16 / 8 | **400 steps/mm** (T8x2: 1600) |

TMC2208 at M0+M1 = 1/16 interpolated: the driver still moves in 1/16 steps from GRBL's point of view,
so use 16 in the formula. In CoreXY mode GRBL's `$100/$101` are per-motor steps/mm (both 80).

## 2. Settings table (files: `grbl_settings_servo.txt`, `grbl_settings_zaxis.txt`)

| `$` | Value | Meaning / reason |
|---|---|---|
| `$0` | 10 | step pulse us (TMC2208 needs > 0.1 us) |
| `$1` | 255 | keep motors energised (no drift on a pen plotter) |
| `$3` | 0 | direction mask: change so +X goes right and +Y away from you (CoreXY: bit0/bit1 swap) |
| `$4` | 0 | enable not inverted (shield EN is active low, A4988/TMC wiring) |
| `$5` | 1 | limit pins inverted: NC switches |
| `$10` | 1 | status report with MPos |
| `$11` | 0.020 | junction deviation: slightly larger than default 0.01 to keep speed through the tiny segments of handwriting |
| `$20` | 1 | soft limits (needs homing) |
| `$21` | 1 | hard limits |
| `$22` | 1 | homing enabled |
| `$23` | 3 | home X and Y toward minimum (bits 0,1); with `HOMING_FORCE_SET_ORIGIN` origin is the switch |
| `$24` / `$25` | 60 / 800 | homing locate / seek mm/min |
| `$26` | 250 | homing debounce ms |
| `$27` | 2 | pull-off mm |
| `$30` / `$31` | 1000 / 0 | S range (servo `M3 S`) |
| `$32` | 0 | laser mode OFF (forks need this; also avoids laser-mode feed handling) |
| `$100-$102` | 80, 80, (80 servo unused / 400 Z) | steps/mm |
| `$110-$112` | 6000, 6000, 600 | max rate mm/min (100 mm/s: far above handwriting speed) |
| `$120-$122` | 800, 800, 100 | acceleration mm/s^2 (raise toward 2000 if quiet and stall-free) |
| `$130-$132` | 230, 320, 5 (servo) / 40 (Z) | max travel mm |

GRBL strips `;` comments, but settings files stay bare for terminals that do not.
`$110/$111` should be >= `feed.travel` in `machine.*.toml` (9000 mm/min exceeds 6000; the sim treats G0 at `feed.travel`; set `$110` = `feed.travel` when you raise it).

## 3. Procedures

Run patterns from `hardware/patterns/` (`hwclone send hardware/patterns/square_150.gcode --port ...`).
Regenerate after editing the machine TOML: `python -m hwclone.plotter.patterns hardware/patterns`.
Use variant prefixes `zaxis_` for variant B.

1. **steps/mm.** Draw `lines_100mm.gcode`. Measure each line with calipers/steel rule:
   `new_$100 = old_$100 * 100 / measured_mm` (X line to `$100`, Y line to `$101`; in CoreXY the 100 mm X/Y lines
   move both motors equally, so also keep `$100 == $101` unless belts differ). Repeat until within 0.2 mm.
   `ruler.gcode` checks linearity along the full travel.
2. **Pen-down height (servo).** `servo_sweep.gcode` draws 11 lines with S from `servo_s_up` to
   `servo_s_down`. The first S that marks consistently is the contact threshold; set `servo_s_down` about
   10 % beyond it (never to the servo's end stop) and `servo_s_up` clear of the paper by ~3 mm. Edit the TOML.
3. **Pen depth (Z).** `zaxis_depth_sweep.gcode` draws 11 lines from `z_down_min` to `z_down_max`. Line width/
   darkness should grow smoothly; set `z_down_min` at the first reliable mark, `z_down_max` before the
   pen tip bends or the spring bottoms out. Set Z0 first with `G10 L20 P1 Z0` at paper contact.
4. **Squareness.** Draw `square_150.gcode`. Measure both diagonals (ideal 212.13 mm). If they differ by
   more than 0.5 mm the machine is skewed: on CoreXY tighten the belt that is looser (equal tension; a pluck
   test gives the same pitch on both) and check the gantry is parallel; the remaining difference can be fixed by
   sliding a frame corner. Also compare sides to 150 mm.
5. **Backlash.** `backlash_comb.gcode`: each tick pair targets the same coordinate from opposite directions. The lateral shift between them is
   backlash (belt slack, loose pulleys, rod play). Tighten belts and set pulleys with thread locker; if
   it remains > 0.3 mm consider MGN12 rails. Software compensation is not available in GRBL.
6. **Pen offset and origin.** The page origin in `machine.*.toml` (`page.origin_mm`) is where the page's top-left lies
   in machine coordinates. Tape a sheet to the bed, jog the pen to the sheet's top-left
   corner, read `MPos` from the status (`?`), and put x, y there. Re-run
   `square_150` and check that the margins are equal. Keep >= 5 mm clear of all bed edges.
7. **Paper registration.** Use a fixed corner stop on the MDF (two printed L-brackets) and magnets;
   always place the sheet against the stop so `page.origin_mm` is valid between sessions. A4: 210 x 297 mm.
   The sim shows the page rectangle (green dashed) on the bed.
