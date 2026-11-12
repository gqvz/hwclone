# Mechanics

## 1. Choosing the XY kinematics

Requirement: 230 x 320 mm writing area, very light tool (pen + servo ~ 40 g), smooth slow strokes
(handwriting is 20-60 mm/s with tiny segments), low noise, cheap, buildable with a hobby tool kit.

| Criterion | Classic Cartesian (moving gantry) | H-bot | **CoreXY** |
|---|---|---|---|
| Motors | 2 (one rides on the gantry) | 2, both fixed | 2, both fixed |
| Moving mass | highest: a motor + cable chain moves | low | low |
| Belt length (230x320) | ~2 x 0.4 m (two short runs) | ~2 x 1.6 m (one long belt) | ~2 x 1.8 m (two belts, ~3.4 m) |
| Racking / twisting | gantry skews if Y rods are driven unevenly (needs 2 motors or a rod linkage) | gantry torques the rail (belt force is off-axis), racking depends on belt tension | belt forces are symmetric and cancel: **no torque on the gantry** |
| Squareness | set by frame | set by belt tension, sensitive | set by belt-pair tension; self-squaring if belts are equal |
| Build difficulty | easiest | easy, but fussy tuning | moderate: belt routing |
| Cost | lowest | low | low (+1 belt, +4 idlers ~ $6) |
| GRBL support | native | `COREXY` define (same kinematics code) | `COREXY` define in `config.h` |

**Pick: CoreXY.** For a pen plotter the carriage is tiny, so the extra belt is cheap, both motors are fixed
(no trailing motor cable, nothing heavy to accelerate), and the symmetric belt forces avoid the H-bot's
gantry torque, which would show up as slightly curved letters when a fast stroke changes direction.
The classic Cartesian layout is easier but puts a 280 g motor on the moving gantry (or needs a second Y
motor and two driver channels), which hurts the acceleration we need for 0.3 mm handwriting segments.
Downside accepted: belt routing must be built carefully and both belt loops tensioned equally, see
[calibration.md](calibration.md). GRBL needs `#define COREXY` at compile time; both firmware variants
are compiled from source anyway ([firmware.md](firmware.md)).

## 2. Frame, guides, drive

| Item | Choice | Justification |
|---|---|---|
| Frame | 2020 aluminium extrusion, outer ~ 500 (Y) x 440 (X) mm | stiff, cheap, adjustable; prints fasten with M5 T-nuts |
| Guides | **8 mm ground rods + LM8UU bearings** (Y rods 400 mm, X rods 300 mm) | light carriage; rods tolerate small parallelism errors (rails bind if misaligned); cost ~$30 vs ~$90 for MGN12H. Hardened rods need a small preload-free fit; use LM8LUU on the Y carriages for stiffness |
| Upgrade | MGN12H rails (2x 400, 2x 300) | stiffer, less play, but the frame must be accurate to ~0.1 mm; worth it only if rod play shows up in the backlash test |
| Motors | 2x NEMA17, 1.5-1.7 A, 40 mm | cheap, available; run at ~0.8 A RMS (plenty for a 40 g carriage) |
| Belts | GT2 **6 mm**, 2 mm pitch | 6 mm is stiffer than 3 mm and standard; 3 mm would also work for this load |
| Pulleys | **20T** 5 mm bore on motors (40 mm/rev), 20T idlers | gives exactly 80 steps/mm at 1/16 microstepping (see calibration.md) |
| Limits | 2 mechanical micro-switches at X min, Y min | cheap and repeatable; NC wiring |

### CoreXY belt path (top view)

```
        idler stack                           idler stack
   ┌───────(I1)──────────────────────────────(I2)───────┐
   │        │   ═══ belt A (upper plane) ═══   │         │
   │   M_A (motor, left rear)             M_B (motor, right rear)
   │        │                                  │         │
   │       (I3)    X-gantry  ┌──[carriage]──┐ (I4)       │
   │        │        ├────────┤  pen        ├────────┤    │
   │        │   Y rod L      └─────────────┘   Y rod R   │
   │       (I5)  ═══ belt B (lower plane) ═══ (I6)       │
   └─────────────────────────────────────────────────────┘
          front (operator)
```

Standard CoreXY: one continuous belt per side, crossing over/under the other in two planes. Motion:
both motors same direction -> X; opposite -> Y (or vice versa; fix with `$3` direction mask).
Carriage position: `x = (a + b)/2`, `y = (a - b)/2` (GRBL does this in firmware with `COREXY`).
Fix both belts with printed clamps at the carriage; tension by moving the idler mounts or the motor plate.

### Stack (side view)

```
 z ↑     pen carriage  ┐
         X rods (2)    │ moving gantry ~ 150 g with rods
         Y carriages   ┘
 ─────  Y rods (fixed in frame) ────────────────  bed ≈ 30 mm below pen
         paper on MDF + magnets / clips
```

## 3. Pen carriage

A printed block rides on the two X rods (4 LM8UU, two per rod, spaced 40 mm), with the pen clamp offset
by a known vector from the belt attachment: `pen offset` is absorbed by the page origin in
`machine.*.toml` (calibration step 5). The pen is a 0.3-0.5 mm fineliner held by a V-groove + clip; the tip
sits ~15 mm below the bottom of the carriage.

### Variant A: servo lift (default)

```
         servo (SG90/MG90S)
        ┌────┐   horn
        │ ○──┼──╮   pushrod 1.5 mm wire
        └────┘  │
   carriage     ▼
  ──────┬───[ pen sleeve ]──────  pen slides in a printed 8 mm sleeve, rests on the paper by gravity
        │        │
        │      pen tip ● ← paper
```

* The servo horn lifts the pen sleeve ~4 mm. Pen down = horn out of the way so the pen **floats** on the
  paper (weight ~12 g); this gives a repeatable light contact. Pen up = horn raised.
* Two PWM positions only, so `pen.pressure` is ignored.
* Powered from a separate 5 V buck converter ([electronics.md](electronics.md)).
* Pros: $4, 20 g, no extra axis, no extra driver. Cons: no pressure, servo jitter (the signal is held).

### Variant B: Z-axis with a spring-loaded pen holder

```
        NEMA17 pancake
        ┌────────┐
        │ motor  │
        └───┬────┘
            ║  T8 leadscrew (8 mm lead: 400 steps/mm at 1/16)
        ┌───╨────┐ nut + slider on two 8 mm rods
        │ slider │
        └───┬────┘
            │   ┌── spring (0.3 N/mm)
         ═══╪═══╪══  pen holder slides in a bushing, spring between slider and holder
            │
          pen tip ● paper
```

* The slider pushes the pen holder **through a spring**: once the tip touches the paper (Z = `z_down_min`),
  every extra mm of slider travel compresses the spring and raises the contact force
  by `k * dz` (0.3 N/mm -> 0.45 N at 1.5 mm). The plotter code maps `pressure` 0..1 to
  `z_down_min .. z_down_max` (default 0 .. -1.5 mm), so depth ~ force ~ line weight for brush-like pens
  or soft fibre tips and pressure-sensitive marker lines.
* Motor: NEMA17 pancake (20-25 mm), 0.5-1 A; 28BYJ-48 is **not** supported by the CNC shield drivers (unipolar,
  ULN2003) and is too weak; a NEMA14 is an equal alternative.
* Z endstop at the top; `$H` homes Z first (up), then X/Y.
* Z moves are slow (600 mm/min plunge); with `settle_ms = 60` a pen-down costs ~0.35 s. A page with
  500 pen lifts costs ~3 minutes more than the servo variant.

Both variants keep the same XY machine; only the pen module and the firmware/settings differ.
Choose B if you want the plotted line weight to follow the recorded pressure (see `docs/plotter.md`).
