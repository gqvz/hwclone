# Electronics

Arduino Uno R3 (ATmega328P) + CNC Shield V3 + stepper drivers. GRBL runs on the Uno.

## 1. Driver comparison

| | A4988 | DRV8825 | **TMC2208 (standalone)** |
|---|---|---|---|
| Max microstep | 1/16 | 1/32 | 1/16 pins, **interpolated to 1/256** |
| Noise | loud chopper whine | loud | **near silent (StealthChop)** |
| Current (per phase) | ~1 A without heatsink/2 A with | 1.5 A / 2.2 A | 1.2 A RMS / 2 A peak |
| Motor voltage | 8-35 V | 8.2-45 V | 4.75-36 V |
| Heat | high | high | low |
| Config | Vref pot, MS jumpers | Vref pot, MS jumpers | Vref pot, MS1/MS2 pins (UART optional, unused) |
| Price | $1.5 | $2 | $5 |
| CNC shield gotchas | none | different Vref formula; 1/32 needs the third jumper | see below |

**Pick: TMC2208 in standalone mode.** Handwriting is slow, so microstepping resonance and driver whine are
what you hear; StealthChop removes both, and 256x interpolation smooths the tiny moves. A4988/DRV8825 are
acceptable fallbacks (the settings file is the same, only Vref and jumpers change); DRV8825 is the better
budget choice if noise does not matter. No UART is used (GRBL cannot talk to it).

### TMC2208 on the CNC Shield V3: gotchas

* Footprint is the A4988 pinout; `MS1/MS2` are the first two mode pins, and the third pin (`MS3` on the shield) is
  `PDN_UART` on the TMC2208. **Leave the M2 jumper off** (only M0 and M1 fitted) unless the module datasheet says otherwise. A fitted M2 jumper ties PDN_UART high and disables the standalone-mode power
  down behaviour on some modules (verify against your board's datasheet; this is a known source of "weird current" reports).
* MS1=MS2=high (M0+M1 jumpers fitted) selects **1/16 with interpolation to 1/256**. 1/16 steps/mm: see calibration.md.
* Modules differ in sense resistor (0.11 ohm common, 0.082 on some), so use the module's Vref formula.
* Pin 1 orientation: the EN pin is on the same side as the GND/VIO pins; installing the module backwards destroys it. Check the silkscreen against the shield before power-up.
* Never connect or disconnect motors while powered (hot-plugging kills drivers).
* Some clone modules ship with PDN_UART/`CLK` pads soldered for UART mode; bridge pads per the vendor guide for standalone use.

## 2. Vref

Use a multimeter between the pot wiper (or the Vref pad) and GND, adjust with a ceramic screwdriver, motors disconnected or idle.

| Driver | Formula | Example |
|---|---|---|
| A4988 (Rs = 0.068 ohm, Pololu-style) | `I_max = Vref / (8 * Rs)`, so `Vref = I * 8 * Rs` | 0.8 A: Vref = 0.435 V (Rs = 0.05: 0.32 V; Rs = 0.1: 0.64 V) |
| DRV8825 (Rs = 0.1 ohm) | `I_max = Vref * 2`, so `Vref = I / 2` | 0.8 A: 0.40 V (Rs = 0.05 clones: `I = 4 * Vref`) |
| TMC2208 (Rs = 0.11 ohm) | `I_RMS = Vref * 0.71`, i.e. `I_RMS = Vref / (sqrt(2) * (Rs + 0.02)) * 0.13`; peak = `Vref` | 0.8 A RMS: Vref = 1.13 V |

Run currents: motors are rated 1.5-1.7 A; the plotter load is tiny, so set ~**0.8 A RMS** (cool, quiet).
If you see skipped steps at 800 mm/s^2, raise to 1.0 A. Z pancake motor: its rated current x 0.7.
The TMC2208 formula assumes the datasheet analog-scaling relation; confirm with your module's documentation.

## 3. Power

* **Motor supply: 24 V, 3 A (72 W).** Two motors at 0.8 A RMS draw well below 1 A total from 24 V
  (power is I^2R-limited), the margin covers startup and the Z motor (variant B, 5 A not needed). 24 V
  keeps torque at speed and heats less than 12 V. The shield's 100 uF cap is rated 35 V, so stay <= 24-28 V.
* Fuse the 24 V positive with 5 A.
* **Servo: 5 V from a buck converter (24 V to 5 V, >= 2 A)**, not the Uno regulator. SG90 stall
  peaks 600-700 mA and brown-outs reset the Uno. Common GND between the buck, the shield and the Uno; signal on D11.
* Uno powered by USB. Do not feed 24 V to the Uno barrel jack/VIN (7-12 V only).

## 4. Endstops

Mechanical lever switches, **NC wiring** (wire between signal pin and GND on C and NC contacts):
a cut wire or opened switch reads as triggered, which fails safe. With GRBL's internal pull-ups, an
NC switch reads low normally and high when pressed, so set `$5=1` (invert limit pins). Optionally add a
100 nF cap across each switch against noise (long cables, stepper EMI). Switches at X min and Y min
(origin at the front-left corner), Z top in variant B.

## 5. Pinout (Uno / CNC Shield V3 / GRBL 1.1)

| Function | Uno pin | Shield label | Notes |
|---|---|---|---|
| X STEP / DIR | D2 / D5 | X.STEP / X.DIR | motor A (CoreXY) |
| Y STEP / DIR | D3 / D6 | Y.STEP / Y.DIR | motor B (CoreXY) |
| Z STEP / DIR | D4 / D7 | Z.STEP / Z.DIR | variant B only |
| Enable (all drivers) | D8 | EN | active low, `$4=0` |
| X limit | D9 | X+ | NC switch to GND |
| Y limit | D10 | Y+ | NC switch to GND |
| Z limit | D12 (GRBL 1.1) | SpnEn (Z+ on 0.9) | variant B only; check your fork's `cpu_map.h` |
| **Spindle PWM** | **D11** | **Z+ header on shield** | **servo signal (variant A)** |
| Spindle direction | D13 | SpnDir | unused |
| Feed hold / reset / resume / door | A0 / A1 / A2 / A3 | Abort / Hold / Resume / CoolEn | unused or optional buttons |

Notes: stock GRBL 0.9 used D11 as the Z limit unless variable spindle was enabled (then the Z limit moves
to D12); GRBL 1.1 always puts the spindle PWM on D11 (Timer2) and the Z limit on D12. The servo forks reuse
the spindle PWM output on **D11** and convert the S value to a 50-60 Hz servo pulse in `spindle_control.c`.
Variant A has no Z limit so there is no conflict. Pin assignments should be confirmed in
`grbl/cpu_map.h` of the exact firmware you flash.

## 6. Wiring (ASCII)

```
 24 V PSU ──[5 A fuse]──┬──────────────► CNC Shield  +12-36 V / GND screw terminal
                        │
                        └─► Buck 24→5 V ──► servo red (V+), brown (GND)
 GND (common) ───────────────────────────► shield GND, buck GND, Uno GND (via shield)

 Uno USB ──► PC (hwclone send, 115200 baud)

 Shield X driver ─ NEMA17 A (4 wires: A1 A2 B1 B2, check coil pairs with a multimeter)
 Shield Y driver ─ NEMA17 B
 Shield Z driver ─ pancake NEMA (variant B)

 D11 ───────────► servo orange/yellow (signal)        (variant A)
 D9  ──[NC switch]── GND   (X min)
 D10 ──[NC switch]── GND   (Y min)
 D12 ──[NC switch]── GND   (Z top, variant B)

 Drivers: M0+M1 jumpers fitted, M2 off (TMC2208 standalone, 1/16 interpolated)
```

Rules: connect motors before power, never hot-plug them; keep servo wires away from stepper cables or
add a 470 uF cap across the servo's 5 V; twist the A/B coil pairs.
