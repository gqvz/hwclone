# Firmware

## 1. Options researched

| Option | Pen lift | Status / notes |
|---|---|---|
| **vankesteren/grbl-servo** (spindle-PWM servo fork) | `M3 S<n>` = servo position, `M5` = off | README says: only works with `$32=0` (laser mode off); the pulse range is set in `servo_control.c`; examples use `M3 S255` (down) / `M5` (up). Maintenance status **not verified** (likely inactive). |
| robottini/grbl-servo; cprezzi/grbl-servo | `M3` down / `M5` up | Forum posts describe a GRBL 0.9i-based fork used with LightBurn and a pen plotter. I could not open the repository to check PWM frequency or last commit, so treat as **unverified**. |
| bdring/Grbl_Pen_Servo (MIT) | **driven by work Z**: Z > 0 pen up, Z <= 0 pen down | Based on standard Grbl (version not stated in the README); `PEN_SERVO_UP`/`PEN_SERVO_DOWN` constants in `spindle_control.c` (defaults 16 / 31, i.e. 8-bit timer compare values); keep both away from the servo end stops. Built for the buildlog.net pen/laser bot. No dates visible in the README, maintenance unverified. |
| svenhb/Plotter-ServoControl | spindle PWM to servo | listed in search results; not evaluated. |
| Stock GRBL 1.1h (gnea/grbl) | Z stepper | most widely used and maintained 8-bit GRBL; the basis of variant B. |

Sources: [vankesteren/grbl-servo](https://github.com/vankesteren/grbl-servo),
[bdring/Grbl_Pen_Servo](https://github.com/bdring/Grbl_Pen_Servo),
[Bart Dring, "Using Grbl's Spindle PWM to Control a Servo"](https://www.buildlog.net/blog/2017/08/using-grbl-s-spindle-pwm-to-control-a-servo/) (could not be fetched, rate-limited),
[Instructables: How to Control a Servo Using GRBL](https://instructables.com/How-to-Control-a-Servo-Using-GRBL),
[svenhb/Plotter-ServoControl](https://github.com/svenhb/Plotter-ServoControl).

**Pick for variant A: a spindle-PWM servo fork (`vankesteren/grbl-servo`, M3/M5 semantics).** It keeps the
G-code simple and matches `machine.example.toml` (`M3 S100` up, `M3 S400` down, tuned by sweep). It
is the only candidate whose documented interface (`M3 S`/`M5`) matches the pen macros; all the forks are
old, so **compile it yourself, change nothing else, and enable `COREXY` in `config.h`.**

**Fallbacks (in order):**
1. *bdring Grbl_Pen_Servo:* use `hardware/machine.zaxis.toml` with `z_down_min = z_down_max = 0`, `z_up = 3`
   and `up_gcode="G0 Z{z}"`, `down_gcode="G1 Z{z} F{f}"`; the servo then behaves like a two-position "Z".
   Run `G10 L2 P0 Z-2` at startup so Z starts pen-up (per its README).
2. *Stock GRBL 1.1h + external servo converter:* a tiny Arduino Nano/ATtiny reads the spindle PWM duty and
   outputs 50 Hz servo pulses. Zero firmware risk, one extra board.
3. *Variant B* (Z stepper) on stock firmware.

Uncertainty: the servo pulse timing (50 vs ~61 Hz from Timer2 at /1024, and the resolution of an 8-bit
compare, roughly 16 steps across 1-2 ms) is a property of each fork; servos tolerate 50-60 Hz. Check on
an oscilloscope or by the S sweep pattern.

## 2. Flashing (Arduino IDE)

1. Install the Arduino IDE (or `arduino-cli`). Download the fork (`git clone`) or gnea/grbl v1.1h.
2. In `grbl/config.h`: uncomment/define `COREXY`; for `$22` homing set `HOMING_FORCE_SET_ORIGIN` so work (0,0) is the front-left switch
   (verify behaviour with `$#` after homing). Variant A: confirm the servo pin in `cpu_map.h` is D11.
3. IDE: *Sketch > Include Library > Add .ZIP Library* and select the `grbl/` folder, open
   `File > Examples > grbl > grblUpload`, choose **Board: Arduino Uno**, the port, and press Upload.
4. CLI alternative (hex built elsewhere):
   `avrdude -v -patmega328p -carduino -P/dev/ttyUSB0 -b115200 -D -U flash:w:grbl.hex:i`
   (use `-b57600` for old-bootloader Nano clones). With arduino-cli:
   `arduino-cli compile -b arduino:avr:uno grbl-src/grblUpload && arduino-cli upload -b arduino:avr:uno -p /dev/ttyUSB0 grbl-src/grblUpload`.
5. Open a terminal at 115200 baud (`screen /dev/ttyUSB0 115200`). Expect `Grbl 1.1h ['$' for help]`.
6. Reset the EEPROM and load settings:
   `$RST=$` (restore defaults), then send `grbl_settings_servo.txt` (or `_zaxis.txt`) line by line, or:
   `hwclone send hardware/grbl_settings_servo.txt --port /dev/ttyUSB0`. Check with `$$`.
7. `$X` to clear the power-up alarm (homing enabled), `$H` to home.

## 3. Pen mapping

| Variant | Pen up | Pen down | Notes |
|---|---|---|---|
| A (servo fork) | `M3 S100` (+ `G4 P0.15`) | `M3 S400` (+ `G4 P0.15`) | S range `0..$30 (=1000)`; the sweep pattern finds the right numbers. `M5` also lifts on most forks. `$32=0` mandatory. |
| B (stock 1.1h) | `G0 Z3` | `G1 Z<depth> F600` with depth in `0 .. -1.5` | `Z0` = pen tip touching paper: jog down, then `G10 L20 P1 Z0`. |

`hwclone.plotter` emits exactly these from `machine.*.toml` templates. Edit `servo_s_up`/`servo_s_down` in the TOML after calibration (patterns/servo_sweep.gcode).
