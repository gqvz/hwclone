import numpy as np
import pytest

from hwclone.plotter import parse_gcode, sim_to_png, sim_to_svg, simulate
from hwclone.plotter.machine import MachineConfig, machine_from_dict
from hwclone.plotter.sim import GcodeError


def fast_machine(**kw):
    return machine_from_dict({"accel_mm_s2": 1e6, **kw})


def test_line_time_high_accel():
    m = fast_machine()
    g = "G21\nG90\nM3 S100\nG0 X10 Y10\nM3 S400\nG1 X110 Y10 F1000\nM3 S100\nM2\n"
    r = simulate(g, m)
    assert r.ok
    assert r.draw_mm == pytest.approx(100)
    t = 100 / (1000 / 60) + 10 * 1.0 / 9000 * 60 / 10  # draw + rapid ~ 0.07 s
    assert r.est_time_s == pytest.approx(t, abs=0.1)
    assert 5.9 < r.est_time_s < 6.2


def test_accel_slows_short_moves():
    g = "M3 S400\nG1 X1 F6000\nM3 S400\n"
    slow = simulate(g, machine_from_dict({"accel_mm_s2": 100}))
    fast = simulate(g, machine_from_dict({"accel_mm_s2": 1e6}))
    assert slow.est_time_s > 3 * fast.est_time_s


def test_collinear_segments_do_not_stop():
    m = machine_from_dict({"accel_mm_s2": 500})
    one = simulate("M3 S400\nG1 X100 F3000\n", m).est_time_s
    many = simulate("M3 S400\n" + "\n".join(f"G1 X{i} F3000" for i in range(1, 101)), m).est_time_s
    assert many == pytest.approx(one, rel=0.05)


def test_pen_state_errors_and_bounds():
    m = MachineConfig().validate()
    r = simulate("M3 S400\nG0 X10 Y10\nM3 S100\nM2\n", m)
    assert any("G0 rapid with pen down" in e for e in r.pen_state_errors)
    r = simulate("M3 S100\nG1 X500 F1000\n", m)
    assert r.bounds_errors and not r.ok
    r = simulate("M3 S100\nG1 X10 F1000\nM3 S400\n", m)
    assert any("ends with pen down" in e for e in r.pen_state_errors)
    # drawing move with pen up is just travel
    r = simulate("M3 S100\nG1 X10 F1000\n", m)
    assert r.ok and r.travel_mm == 10 and r.draw_mm == 0


def test_parser_features():
    m = MachineConfig().validate()
    txt = (
        "(comment) G21 G90 ; x\nG92 X5 Y5\nG0 X10 Y10 (inline)\nG91\nG1 X5 F600\nM5\n"
        "$H\nG4 P0.5\nM2\nG1 X1\n"
    )
    mv = parse_gcode(txt, m)
    assert [x.cmd for x in mv] == ["G0", "G1", "M5", "G4", "M2"]
    assert mv[0].end[:2] == (5.0, 5.0)  # G92 X5 Y5 at origin: work 10 -> machine 5
    assert mv[1].end[0] == pytest.approx(mv[0].end[0] + 5)
    assert mv[3].dwell_s == 0.5
    with pytest.raises(GcodeError):
        parse_gcode("G20", m)


def test_zaxis_state():
    m = machine_from_dict({"pen": {"variant": "zaxis"}})
    r = simulate("G0 Z3\nG0 X10 Y10\nG1 Z-1 F600\nG1 X20 F1000\nG0 Z3\nM2\n", m)
    assert r.ok and r.draw_mm == 10
    r = simulate("G0 Z3\nG1 Z-1 F600\nG0 X10\nG0 Z3\n", m)
    assert not r.ok


def test_summary_svg_png(tmp_path):
    m = MachineConfig().validate()
    g = "M3 S100\nG0 X20 Y20\nM3 S400\nG1 X60 Y60 F2000\nG1 X60 Y20\nM3 S100\nG0 X0 Y0\n"
    r = simulate(g, m)
    assert "estimated time" in r.summary()
    svg = sim_to_svg(r, tmp_path / "a.svg")
    assert (tmp_path / "a.svg").read_text() == svg
    assert 'class="draw"' in svg and 'class="travel"' in svg and "stroke-dasharray" in svg
    sim_to_png(r, tmp_path / "a.png", px_per_mm=2)
    from PIL import Image

    im = np.asarray(Image.open(tmp_path / "a.png"))
    assert im.shape[0] > 600 and (im.sum(axis=2) == 0).any()  # black draw pixels


def test_header_infers_zaxis_pen_config(tmp_path):
    from pathlib import Path

    import numpy as np

    from hwclone.plotter.gcode import PlotOptions, generate_gcode
    from hwclone.plotter.machine import load_machine
    from hwclone.plotter.sim import infer_machine, simulate
    from hwclone.types import InkDocument, InkPage, PenStroke

    m = load_machine(Path(__file__).parents[1] / "hardware" / "machine.zaxis.toml")
    st = PenStroke(points=np.array([[20.0, 20.0], [40.0, 25.0]]))
    doc = InkDocument(pages=[InkPage(width_mm=210, height_mm=297, strokes=[st])])
    for comments in (True, False):
        text = generate_gcode(doc, m, PlotOptions(comments=comments))
        assert "; hwclone-machine: variant=zaxis" in text
        inferred = infer_machine(text)
        assert inferred.pen.variant == "zaxis" and inferred.pen.z_up == m.pen.z_up
        r = simulate(text)  # no machine given
        assert r.ok and r.draw_mm > 15
    assert infer_machine("G21\n") is None
