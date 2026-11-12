# Bill of materials

Approximate USD (2024-2026 hobby-marketplace prices; shipping/tax excluded). Source types only: generic electronics marketplaces, local hardware store (extrusion, MDF), your own 3D printer. Full list with prices in [`bom.csv`](bom.csv).

| Item | Qty | Unit $ | Total $ | Variant | Notes |
|---|---:|---:|---:|---|---|
| Arduino Uno R3 (or clone) + USB cable | 1 | 11.00 | 11.00 | common | ATmega328P; clones need CH340 driver |
| CNC Shield V3 (GRBL shield) | 1 | 5.00 | 5.00 | common | A4988/DRV8825/TMC2208 footprint |
| TMC2208 stepper driver module (SilentStepStick form) | 2 | 5.00 | 10.00 | common | XY; use a V3.x board with the standard A4988 pinout |
| Heatsinks for drivers | 3 | 0.50 | 1.50 | common | small adhesive type |
| NEMA17 stepper 1.5-1.7 A, 40 mm body, 200 step | 2 | 12.00 | 24.00 | common | X/Y; 1.8 deg, 0.4 N.m class |
| GT2 6 mm belt, 5 m roll | 1 | 8.00 | 8.00 | common | about 3 m used in a 230x320 CoreXY |
| GT2 20T 5 mm bore pulley for 6 mm belt | 2 | 1.50 | 3.00 | common | motor side |
| GT2 20T idler, 3 mm bore (F623, toothed or smooth) | 8 | 0.90 | 7.20 | common | CoreXY idler stack; spares recommended |
| Ground steel rod 8 mm h6, 400 mm | 2 | 7.00 | 14.00 | common | Y rods |
| Ground steel rod 8 mm h6, 300 mm | 2 | 6.00 | 12.00 | common | X rods |
| LM8UU linear bearing (LM8LUU for Y if budget allows) | 12 | 0.90 | 10.80 | common | gantry + carriage |
| 2020 T-slot extrusion, ~3.6 m total (cut to length) | 1 | 22.00 | 22.00 | common | 2x500, 2x440, 4x120 uprights, bed cross bars |
| 2020 corner brackets, T-nuts M5, M5 screws set | 1 | 10.00 | 10.00 | common |  |
| Mechanical limit switch with lever (NC wiring) | 2 | 1.20 | 2.40 | common | X min, Y min |
| PSU 24 V 3 A (72 W) enclosed | 1 | 16.00 | 16.00 | common | 12-36 V rail of the shield; 24 V recommended |
| DC-DC buck 24 V to 5 V, 3 A (fixed 5 V) | 1 | 3.00 | 3.00 | common | servo power; do not use Uno 5 V pin |
| Inline fuse holder + 5 A fuse, DC jack, wire, ferrules | 1 | 9.00 | 9.00 | common |  |
| 3D-printed parts (PETG/PLA, ~250 g) | 1 | 6.00 | 6.00 | common | carriage, rod mounts, motor mounts, idler mounts |
| Fasteners M3/M4/M5 assortment, zip ties, belt clamps | 1 | 12.00 | 12.00 | common |  |
| MDF/plywood bed 6 mm, ~350x450 mm + magnets/clips | 1 | 8.00 | 8.00 | common | paper registration |
| Fineliner pens (0.3-0.5 mm), spares | 3 | 1.50 | 4.50 | common | consumable |
| SG90/MG90S micro servo (MG90S metal gear preferred) | 1 | 3.50 | 3.50 | servo | pen lift |
| Servo arm, pen clamp parts, 1 mm spring wire | 1 | 2.00 | 2.00 | servo |  |
| NEMA17 pancake stepper (20-25 mm body), 0.5-1 A | 1 | 9.00 | 9.00 | zaxis | Z axis |
| T8 lead screw 8 mm lead, 150 mm + brass anti-backlash nut | 1 | 6.00 | 6.00 | zaxis | 400 steps/mm at 1/16 |
| Rod 8 mm 100 mm x2 + LM8UU x2 (Z guide) | 1 | 6.00 | 6.00 | zaxis |  |
| Spring for pen holder, ~0.3 N/mm | 2 | 1.50 | 3.00 | zaxis | depth gives force |
| 5 to 8 mm flexible coupler | 1 | 2.00 | 2.00 | zaxis |  |
| TMC2208 driver for Z | 1 | 5.00 | 5.00 | zaxis |  |
| Z limit switch | 1 | 1.20 | 1.20 | zaxis | top |

## Totals

| Build | Total (USD) |
|---|---:|
| Common parts | 199 |
| **Servo variant** (common + servo) | **205** |
| **Z-axis variant** (common + Z parts) | **232** |

Not included: a 3D printer (printed parts can be ordered from a print service, or replaced by laser-cut/aluminium plates), a multimeter (needed for Vref), calipers, a hex key set.

Upgrade options: MGN12H rails instead of rods (+$50-70), TMC2209 for stall-free sensorless homing (+$3 each, not used here), second Uno-class board is never needed.
