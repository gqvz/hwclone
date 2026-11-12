import re
from pathlib import Path

import numpy as np
import pytest

from hwclone.plotter import (
    BoundsError,
    PlotOptions,
    generate_all,
    generate_gcode,
    load_machine,
    simulate,
)
from hwclone.plotter.gcode import _prepare
from hwclone.plotter.machine import MachineConfig, MachineConfigError, machine_from_dict
from hwclone.types import InkDocument, InkPage, PenStroke

HW = Path(__file__).resolve().parents[1] / "hardware"


def line(x0, y0, x1, y1, n=5, speed=None, pressure=None, uid=None):
    pts = np.column_stack([np.linspace(x0, x1, n), np.linspace(y0, y1, n)])
    return PenStroke(
        pts,
        None if pressure is None else np.full(n, pressure) if np.isscalar(pressure) else pressure,
        None if speed is None else np.full(n, speed) if np.isscalar(speed) else speed,
        uid,
    )


def doc_of(strokes, w=210, h=297):
    return InkDocument([InkPage(w, h, strokes)])


@pytest.fixture
def servo():
    return load_machine(HW / "machine.example.toml")


@pytest.fixture
def zax():
    return load_machine(HW / "machine.zaxis.toml")


def random_doc(seed=0, n=60):
    rng = np.random.default_rng(seed)
    strokes = []
    for i in range(n):
        x, y = rng.uniform(5, 200), rng.uniform(5, 290)
        strokes.append(line(x, y, x + 3, y + 1, uid=f"u{i}"))
    return doc_of(strokes)


def test_hardware_tomls_load(servo, zax):
    assert servo.pen.variant == "servo" and zax.pen.variant == "zaxis"
    assert servo.bed.width_mm >= 230 and servo.bed.height_mm >= 320


def test_machine_validation():
    with pytest.raises(MachineConfigError):
        machine_from_dict({"feed": {"draw_min": -1}})
    with pytest.raises(MachineConfigError):
        machine_from_dict({"feed": {"draw_min": 5000, "draw_max": 1000}})
    with pytest.raises(MachineConfigError):
        machine_from_dict({"page": {"origin_mm": [999, 5]}})
    with pytest.raises(MachineConfigError):
        machine_from_dict({"pen": {"variant": "laser"}})
    with pytest.raises(MachineConfigError):
        machine_from_dict({"bogus": 1})
    assert machine_from_dict({}).pen.variant == "servo"


def test_bounds_error(servo):
    d = doc_of([line(10, 10, 250, 10)])  # x = 10+250 > 230 in machine
    with pytest.raises(BoundsError):
        generate_gcode(d, servo)
    d = doc_of([line(10, 10, 10, 400)])
    with pytest.raises(BoundsError):
        generate_gcode(d, servo)


def test_header_footer_and_pen_state(servo):
    d = doc_of([line(10, 10, 50, 10, uid="a"), line(60, 20, 90, 40, uid="b")])
    g = generate_gcode(d, servo)
    lines = [ln for ln in g.splitlines() if not ln.startswith(";")]
    assert lines[:3] == ["G21", "G90", "G17"]
    assert lines[3].startswith("M3 S100")  # pen up first
    assert lines[-2:] == ["G0 X0 Y0", "M2"]
    res = simulate(g, servo)
    assert res.ok, res.errors
    assert res.draw_mm == pytest.approx(40 + np.hypot(30, 20), abs=0.01)
    for mv in res.moves:
        if mv.cmd == "G1" and mv.xy_len > 0:
            assert mv.pen_down  # every drawing G1 has pen down
        if mv.cmd == "G0":
            assert not mv.pen_down and not mv.pen_was_down
    assert not res.moves[-2].pen_down


def test_page_to_machine_mapping(servo):
    g = generate_gcode(doc_of([line(0, 0, 10, 0)]), servo, PlotOptions(optimize_travel=False))
    assert "G0 X10 Y308.5" in g and "G1 X20 Y308.5" in g


def test_settle_dwell(servo):
    g = generate_gcode(doc_of([line(10, 10, 20, 10)]), servo)
    assert g.count("G4 P0.15") >= 3


def test_zero_length_skipped_and_dot(servo):
    zero = PenStroke(np.array([[10.0, 10.0], [10.0, 10.0]]))
    dot = PenStroke(np.array([[20.0, 20.0], [20.05, 20.0]]))
    single = PenStroke(np.array([[30.0, 30.0]]))
    st = _prepare(doc_of([zero, dot, single]), servo, PlotOptions())
    assert len(st) == 2
    for s in st:
        assert len(s.pts) == 2 and np.linalg.norm(s.pts[1] - s.pts[0]) > 0
    g = generate_gcode(doc_of([zero, dot]), servo)
    assert simulate(g, servo).ok


def test_feed_from_speed_clamped(servo):
    slow = line(10, 10, 60, 10, speed=1.0)  # 60 mm/min -> clamp to 600
    fast = line(10, 30, 60, 30, speed=500.0)  # 30000 -> clamp to 4500
    mid = line(10, 50, 60, 50, speed=20.0)  # 1200
    g = generate_gcode(doc_of([slow, fast, mid]), servo, PlotOptions(optimize_travel=False))
    fs = [float(m) for m in re.findall(r"G1 [^\n]*F([\d.]+)", g)]
    assert fs == [600, 4500, 1200]
    g2 = generate_gcode(doc_of([mid]), servo, PlotOptions(feed_scale=0.5))
    assert "F600" in g2


def test_feed_split_on_speed_change(servo):
    sp = np.array([20, 20, 20, 40, 40, 40.0])
    s = line(10, 10, 60, 10, n=6, speed=sp)
    g = generate_gcode(doc_of([s]), servo)
    fs = re.findall(r"G1 [^\n]*F([\d.]+)", g)
    assert fs == ["1200", "2400"]


def test_travel_optimisation_reduces_travel_and_keeps_unit_order(servo):
    rng = np.random.default_rng(3)
    strokes = []
    for i in range(40):  # 3 strokes per unit, in a fixed (scattered) order
        x, y = rng.uniform(5, 200), rng.uniform(5, 290)
        strokes.append(line(x, y, x + 2, y + 2, uid=f"u{i // 3}"))
    d = doc_of(strokes)
    t_opt = simulate(generate_gcode(d, servo), servo).travel_mm
    t_raw = simulate(generate_gcode(d, servo, PlotOptions(optimize_travel=False)), servo).travel_mm
    assert t_opt < t_raw
    # order inside each unit preserved: visit order of the unit's stroke starts == original order
    g = generate_gcode(d, servo)
    res = simulate(g, servo)
    starts = [
        tuple(np.round(m.start[:2], 3))
        for i, m in enumerate(res.moves)
        if m.is_draw and not res.moves[i - 1].is_draw
    ]
    for uid in {s.unit_id for s in strokes}:
        want = [
            tuple(np.round(servo.page_to_machine(*s.points[0]), 3))
            for s in strokes
            if s.unit_id == uid
        ]
        got = [p for p in starts if p in want]
        assert got == want
    # units stay contiguous
    seq = [
        next(
            s.unit_id
            for s in strokes
            if tuple(np.round(servo.page_to_machine(*s.points[0]), 3)) == p
        )
        for p in starts
    ]
    seen = []
    for u in seq:
        if not seen or seen[-1] != u:
            assert u not in seen
            seen.append(u)


def test_stroke_direction_never_reversed(servo):
    d = random_doc(1, 30)
    g = generate_gcode(d, servo)
    res = simulate(g, servo)
    starts = {tuple(np.round(servo.page_to_machine(*s.points[0]), 3)) for s in d.pages[0].strokes}
    ends = {tuple(np.round(servo.page_to_machine(*s.points[-1]), 3)) for s in d.pages[0].strokes}
    first_draw = [m for i, m in enumerate(res.moves) if m.is_draw and not res.moves[i - 1].is_draw]
    for m in first_draw:
        assert tuple(np.round(m.start[:2], 3)) in starts
    assert ends


def test_random_layout_optimisation_gain(servo):
    d = random_doc(0, 80)
    opt = simulate(generate_gcode(d, servo), servo).travel_mm
    raw = simulate(generate_gcode(d, servo, PlotOptions(optimize_travel=False)), servo).travel_mm
    assert opt < 0.6 * raw


def test_zaxis_pressure_depth(zax):
    light = line(10, 10, 30, 10, pressure=0.0)
    heavy = line(10, 30, 30, 30, pressure=1.0)
    g = generate_gcode(doc_of([light, heavy]), zax, PlotOptions(optimize_travel=False))
    assert "G1 Z0 F600" in g and "G1 Z-1.5 F600" in g and "G0 Z3" in g
    mid = line(10, 50, 30, 50, pressure=0.5)
    assert "G1 Z-0.75 F600" in generate_gcode(doc_of([mid]), zax)
    assert simulate(g, zax).ok


def test_zaxis_follow_pressure(zax):
    zax.pen.z_follow_pressure = True
    pr = np.array([0.0, 0.5, 1.0, 0.5, 0.0])
    s = line(10, 10, 50, 10, pressure=pr)
    g = generate_gcode(doc_of([s]), zax)
    zs = [float(z) for z in re.findall(r"G1 X[\d.]+ Y[\d.]+ Z(-?[\d.]+)", g)]
    assert zs == [-0.75, -1.5, -0.75, 0]
    res = simulate(g, zax)
    assert res.ok and res.draw_mm == pytest.approx(40, abs=0.01)


def test_g1_travel_mode(servo):
    servo.feed.use_g0 = False
    g = generate_gcode(doc_of([line(10, 10, 20, 10)]), servo)
    assert f"F{servo.feed.travel:g}" in g and "G0 X" not in g.replace("G0 X0 Y0", "")


def test_multipage():
    m = MachineConfig().validate()
    d = InkDocument([InkPage(210, 297, [line(10, 10, 20, 10)]), InkPage(210, 297, [])])
    out = generate_all(d, m)
    assert len(out) == 2 and "G1 X" in out[0] and "G1 X" not in out[1]
    with pytest.raises(IndexError):
        generate_gcode(d, m, PlotOptions(page=5))


def test_patterns_valid(tmp_path):
    from hwclone.plotter.patterns import write_patterns

    files = write_patterns(tmp_path)
    assert len(files) >= 8
    for f in files:
        assert f.read_text().rstrip().endswith("M2")
