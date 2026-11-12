"""Netlist DSL -> schematic Units, placed with schemdraw (PLAN §4).

Netlist: one part per line or ``;``-separated: ``<Name> <node> <node> [<node>...] [value] [@dir]``.
Component type from the longest vocab ``prefix`` matching the name (R, C, CP, L, D, DZ, LED, V, VAC,
I, B, SW, LP, Q, QP, M, U; ``OA`` is an alias of U).  Node ``gnd``/``0`` is ground.

Pin order: two-terminal parts ``a b`` (V/B: ``+ -``, I: current flows a->b, D/LED: anode cathode);
``Q c b e`` (SPICE), ``M d g s``, ``U in+ in- out``.

Placement ("ladder"): non-ground nodes, ordered by first appearance, become columns on a top rail.
Parts between two non-ground nodes run along the rail (extra parallel parts go on lanes above);
parts to ground drop to a ground rail (parallel ones side by side); multi-terminal devices hang
below the rail between their input and output columns, wired orthogonally.  Geometry is built with
schemdraw (``Drawing(show=False)``) and read back from the drawing's elements.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from hwclone.layout._geom import line_unit, word_unit
from hwclone.layout.config import LayoutConfig
from hwclone.layout.text import TextMetrics
from hwclone.types import Box, Unit

GROUND_NAMES = {"gnd", "0", "ground", "vss"}
DIRS = {"up": (0, 1), "down": (0, -1), "left": (-1, 0), "right": (1, 0)}
BODY = 3.0  # schemdraw length of a two-terminal part
SHUNT_DX = 3.0
BUS_EXT = 1.2
GROUND_LEAD_MM = 3.0
GROUND_MIN_W_MM = 6.0
LANE_DY = 2.6
PIN_ORDER = {  # DSL node order -> vocab anchor names
    "opamp": ["in2", "in1", "out"],  # in+ in- out  (schemdraw: in1 is the inverting input)
    "npn": ["collector", "base", "emitter"],
    "pnp": ["collector", "base", "emitter"],
    "nmos": ["drain", "gate", "source"],
}
_ALIASES = {"OA": "opamp"}


class CircuitLayoutError(ValueError):
    pass


@dataclass
class Part:
    name: str
    cid: str
    nodes: list[str]
    value: str = ""
    hint: str | None = None


@lru_cache(maxsize=1)
def _components() -> dict[str, dict]:
    root = Path(os.environ.get("HWCLONE_SHARED") or Path(__file__).parents[2] / "shared")
    return {c["id"]: c for c in json.loads((root / "vocab.json").read_text())["components"]}


def _prefixes() -> list[tuple[str, str]]:
    pre = [(c["prefix"].upper(), cid) for cid, c in _components().items() if c.get("prefix")]
    pre += list(_ALIASES.items())
    return sorted(pre, key=lambda t: -len(t[0]))


def component_for(name: str) -> str | None:
    up = name.upper()
    for p, cid in _prefixes():
        if cid in ("ground", "junction", "wire"):
            continue
        if up.startswith(p):
            return cid
    return None


def is_ground(node: str) -> bool:
    return node.lower() in GROUND_NAMES


def parse_netlist(src: str) -> list[Part]:
    parts: list[Part] = []
    seen: set[str] = set()
    for lineno, raw in enumerate(src.replace(";", "\n").split("\n"), 1):
        line = raw.split("#", 1)[0].split("//", 1)[0].strip()
        if not line or line.startswith("*"):
            continue
        toks = line.split()
        name = toks[0]
        cid = component_for(name)
        if cid is None:
            raise CircuitLayoutError(f"line {lineno}: unknown component type for {name!r}")
        if name.lower() in seen:
            raise CircuitLayoutError(f"line {lineno}: duplicate component name {name!r}")
        seen.add(name.lower())
        k = _components()[cid]["terminals"]
        rest = toks[1:]
        if len(rest) < k:
            raise CircuitLayoutError(f"line {lineno}: {name} needs {k} nodes, got {len(rest)}")
        nodes, rest = rest[:k], rest[k:]
        hint = None
        vals = []
        for t in rest:
            if t.startswith("@"):
                h = t[1:].lower()
                if h not in DIRS:
                    raise CircuitLayoutError(f"line {lineno}: bad direction {t!r}")
                hint = h
            else:
                vals.append(t)
        if cid == "nmos" and vals and not _looks_like_value(vals[0]) and len(vals) > 1:
            vals = vals[1:]  # optional bulk node
        parts.append(Part(name, cid, nodes, " ".join(vals), hint))
    if not parts:
        raise CircuitLayoutError("empty circuit")
    return parts


def _looks_like_value(tok: str) -> bool:
    return bool(tok) and (tok[0].isdigit() or tok[0] in "+-.")


# ------------------------------------------------------------------------------ schemdraw glue
def _elm(cid: str):
    import schemdraw.elements as elm

    name = _components()[cid]["schemdraw"]
    cls = getattr(elm, name, None)
    if cls is None:
        raise CircuitLayoutError(f"schemdraw has no element {name!r} (component {cid})")
    return cls


@dataclass
class _Probe:
    dx_left: float  # bbox xmin - xy.x
    w: float
    h: float
    dy_center: float  # bbox center y - xy.y
    pins: dict[str, tuple[float, float]]  # anchor -> offset from xy
    side: dict[str, str]


def _probe(cid: str) -> _Probe:
    import schemdraw

    d = schemdraw.Drawing(show=False)
    e = d.add(_elm(cid)())
    bb = e.get_bbox(transform=True)
    xy = e.absanchors["xy"]
    pins = {a: (e.absanchors[a].x - xy.x, e.absanchors[a].y - xy.y) for a in PIN_ORDER[cid]}
    cx = (bb.xmin + bb.xmax) / 2
    side = {a: ("L" if e.absanchors[a].x < cx else "R") for a in pins}
    return _Probe(
        bb.xmin - xy.x,
        bb.xmax - bb.xmin,
        bb.ymax - bb.ymin,
        (bb.ymin + bb.ymax) / 2 - xy.y,
        pins,
        side,
    )


@dataclass
class _Wire:
    pts: list[tuple[float, float]]
    elements: list = field(default_factory=list)


def layout_circuit(
    src: str, cfg: LayoutConfig, metrics: TextMetrics | None = None
) -> tuple[list[Unit], float, float]:  # fmt: skip
    """Return (units, width_mm, height_mm) in local coordinates (origin top-left, y down)."""
    try:
        return _layout(src, cfg, metrics or TextMetrics())
    except CircuitLayoutError:
        raise
    except Exception as e:  # schemdraw / numeric failures
        raise CircuitLayoutError(f"could not lay out circuit: {type(e).__name__}: {e}") from e


def _layout(src: str, cfg: LayoutConfig, metrics: TextMetrics):
    import schemdraw
    import schemdraw.elements as elm

    parts = parse_netlist(src)
    comps = _components()

    # ---- nodes / columns
    nodes: list[str] = []
    for p in parts:
        for n in p.nodes:
            if not is_ground(n) and n not in nodes:
                nodes.append(n)
    col = {n: i for i, n in enumerate(nodes)}
    ncol = len(nodes)

    twoterm = [p for p in parts if comps[p.cid]["terminals"] == 2]
    devices = [p for p in parts if p.cid in PIN_ORDER]
    other = [p for p in parts if p not in twoterm and p not in devices]
    if other:
        raise CircuitLayoutError(f"unsupported component {other[0].name}")

    shunts: dict[str, list[Part]] = {n: [] for n in nodes}
    series: list[Part] = []
    for p in twoterm:
        a, b = p.nodes
        ga, gb = is_ground(a), is_ground(b)
        if ga and gb:
            raise CircuitLayoutError(f"{p.name}: both terminals are ground")
        if a == b:
            raise CircuitLayoutError(f"{p.name}: both terminals on node {a!r}")
        if ga or gb:
            shunts[b if ga else a].append(p)
        else:
            series.append(p)
    nshunt = {n: len(shunts[n]) for n in nodes}

    # ---- device probes, gap assignment
    probes = {p.name: _probe(p.cid) for p in devices}
    pin_nodes: dict[str, list[tuple[str, str]]] = {}  # device -> [(anchor, node)]
    gap_dev: dict[int, list[Part]] = {}
    far_devices: list[Part] = []
    pin_side_needs: dict[str, set[str]] = {n: set() for n in nodes}  # node -> {"L","R"} pin sides
    for p in devices:
        pin_nodes[p.name] = list(zip(PIN_ORDER[p.cid], p.nodes[:3], strict=False))
        pr = probes[p.name]
        lc = [col[n] for a, n in pin_nodes[p.name] if not is_ground(n) and pr.side[a] == "L"]
        rc = [col[n] for a, n in pin_nodes[p.name] if not is_ground(n) and pr.side[a] == "R"]
        a_ = max(lc) if lc else (min(rc) - 1 if rc else ncol - 1)
        b_ = min(rc) if rc else ncol
        if a_ >= b_ or a_ < -1 or (a_ == -1):
            if a_ == -1 and (not lc) and rc and min(rc) == 0:
                pass
            far_devices.append(p)
            continue
        gap_dev.setdefault(a_, []).append(p)
        for a, n in pin_nodes[p.name]:
            if not is_ground(n):
                pin_side_needs[n].add(pr.side[a])

    # bus extents: when a node has shunts, device buses sit beside the shunt column
    right_ext = {n: (BUS_EXT if nshunt[n] and "L" in pin_side_needs[n] else 0.0) for n in nodes}
    left_ext = {n: (BUS_EXT if nshunt[n] and "R" in pin_side_needs[n] else 0.0) for n in nodes}

    # ---- series lanes
    lanes: dict[str, int] = {}
    occupied: list[tuple[int, int, int]] = []
    pair_count: dict[tuple[int, int], int] = {}
    for p in series:
        i, j = sorted((col[p.nodes[0]], col[p.nodes[1]]))
        first_on_rail = j == i + 1 and pair_count.get((i, j), 0) == 0
        pair_count[(i, j)] = pair_count.get((i, j), 0) + 1
        if first_on_rail:
            lanes[p.name] = 0
            continue
        lane = 1
        while any(ln == lane and not (j <= a or i >= b) for a, b, ln in occupied):
            lane += 1
        occupied.append((i, j, lane))
        lanes[p.name] = lane
    max_lane = max(lanes.values(), default=0)

    # ---- column x positions
    rail_gap = {i: 3.0 for i in range(max(ncol - 1, 0))}
    for p in series:
        i, j = sorted((col[p.nodes[0]], col[p.nodes[1]]))
        if lanes[p.name] == 0:
            rail_gap[i] = max(rail_gap[i], BODY + 2.0 + right_ext[nodes[i]] + left_ext[nodes[j]])
    for gi, devs in gap_dev.items():
        need = 2.0 + sum(probes[p.name].w + 1.5 for p in devs)
        if gi in rail_gap:
            rail_gap[gi] = max(rail_gap[gi], need + right_ext[nodes[gi]] + left_ext[nodes[gi + 1]])
    X: dict[str, float] = {}
    R: dict[str, float] = {}
    x = 0.0
    for i, n in enumerate(nodes):
        X[n] = x
        R[n] = x + max(nshunt[n] - 1, 0) * SHUNT_DX
        x = R[n] + rail_gap.get(i, 3.0)
    x_end = R[nodes[-1]] + 3.0 if nodes else 0.0

    dev_h = max([probes[p.name].h for p in devices], default=0.0)
    H = max(4.0 if not devices else 4.5, dev_h + 2.5)
    yg = -H

    drawing = schemdraw.Drawing(show=False)
    comp_elems: list[tuple[Part, object, dict]] = []
    wires: list[_Wire] = []
    ground_x: set[float] = set()
    labels_info: list[tuple[Part, str]] = []  # (part, layout hint)

    def add_wire(*pts) -> None:
        pts = [(float(a), float(b)) for a, b in pts]
        dedup = [pts[0]]
        for q in pts[1:]:
            if abs(q[0] - dedup[-1][0]) > 1e-9 or abs(q[1] - dedup[-1][1]) > 1e-9:
                dedup.append(q)
        if len(dedup) < 2:
            return
        w = _Wire(dedup)
        for a, b in zip(dedup[:-1], dedup[1:], strict=True):
            w.elements.append(drawing.add(elm.Line().at(a).to(b)))
        wires.append(w)

    def orient(p: Part, pa, pb):
        start, end = pa, pb
        if p.cid in ("vsource", "battery"):
            start, end = pb, pa
        if p.hint:
            hv = DIRS[p.hint]
            dot = hv[0] * (end[0] - start[0]) + hv[1] * (end[1] - start[1])
            if dot < -1e-9:
                start, end = end, start
        return start, end

    def add_two_term(p: Part, pa, pb, mode: str) -> None:
        start, end = orient(p, pa, pb)
        e = drawing.add(_elm(p.cid)().at(start).to(end))
        comp_elems.append((p, e, {}))
        labels_info.append((p, mode))

    # ---- series parts
    node_ext_l = {n: X[n] - left_ext[n] for n in nodes}
    node_ext_r = {n: R[n] + right_ext[n] for n in nodes}
    dev_gaps = set(gap_dev)
    for p in series:
        a, b = p.nodes
        (na, nb) = (a, b) if col[a] <= col[b] else (b, a)  # na = left node
        i, j = col[na], col[nb]
        xl, xr = node_ext_r[na], node_ext_l[nb]
        mid = (xl + xr) / 2
        lane = lanes[p.name]
        y = lane * LANE_DY
        p_l, p_r = (mid - BODY / 2, y), (mid + BODY / 2, y)
        pa, pb = (p_l, p_r) if a == na else (p_r, p_l)
        if lane == 0:
            add_wire((xl, 0), p_l)
            add_wire(p_r, (xr, 0))
        else:
            add_wire((xl, 0), (xl, y), p_l)
            add_wire(p_r, (xr, y), (xr, 0))
        crowded = lane > 0 or any(g in dev_gaps for g in range(i, j))
        add_two_term(p, pa, pb, "above" if crowded else "split")

    # ---- shunt parts
    shunt_xs: dict[str, list[float]] = {}
    for n in nodes:
        xs = []
        for k, p in enumerate(shunts[n]):
            xk = X[n] + k * SHUNT_DX
            xs.append(xk)
            top, bot = (xk, -(H - BODY) / 2), (xk, -(H + BODY) / 2)
            node_first = not is_ground(p.nodes[0])
            pa, pb = (top, bot) if node_first else (bot, top)
            add_wire((xk, 0), top)
            add_wire(bot, (xk, yg))
            add_two_term(p, pa, pb, "side")
            ground_x.add(xk)
        shunt_xs[n] = xs

    # ---- devices
    yc = -H / 2
    placed_x: dict[str, float] = {}
    for gi, devs in gap_dev.items():
        total = sum(probes[p.name].w + 1.5 for p in devs) - 1.5
        gl = node_ext_r[nodes[gi]]
        gr = node_ext_l[nodes[gi + 1]] if gi + 1 < ncol else gl + total + 4
        x0 = (gl + gr) / 2 - total / 2
        for p in devs:
            placed_x[p.name] = x0
            x0 += probes[p.name].w + 1.5
    xfar = x_end + 1.0
    for p in far_devices:
        placed_x[p.name] = xfar
        xfar += probes[p.name].w + 3.0
    far_names = {p.name for p in far_devices}

    bus: dict[tuple[str, str], list[float]] = {}  # (node, side) -> [y of connections]
    for p in devices:
        pr = probes[p.name]
        xy = (placed_x[p.name] - pr.dx_left, yc - pr.dy_center)
        e = drawing.add(_elm(p.cid)().right().at(xy))
        comp_elems.append((p, e, {"anchors": True}))
        labels_info.append((p, "device"))
        for k, (anc, n) in enumerate(pin_nodes[p.name]):
            pt = (e.absanchors[anc].x, e.absanchors[anc].y)
            side = pr.side[anc]
            if is_ground(n):
                sx = pt[0] + (-1.0 if side == "L" else 1.0)
                add_wire(pt, (sx, pt[1]), (sx, yg))
                ground_x.add(sx)
                continue
            if side == "L" or (side == "R" and p.name not in far_names):
                bx = node_ext_r[n] if side == "L" else node_ext_l[n]
                add_wire(pt, (bx, pt[1]))
                bus.setdefault((n, f"{bx:.6f}"), []).append(pt[1])
            else:  # far-placed device: go over the top
                lane_y = (max_lane + 1) * LANE_DY + 0.8 + 0.7 * k
                bx = node_ext_l[n]
                add_wire(pt, (pt[0] + 1.0, pt[1]), (pt[0] + 1.0, lane_y), (bx, lane_y), (bx, 0))

    # ---- node rails and buses
    for n in nodes:
        used_rail = bool(shunts[n]) or any(n in p.nodes for p in series)
        xs = list(shunt_xs[n]) + [X[n], R[n]]
        for (nn, bxs), _ys in bus.items():
            if nn == n:
                xs.append(float(bxs))
        if used_rail and max(xs) - min(xs) > 1e-9:
            add_wire((min(xs), 0), (max(xs), 0))
        for (nn, bxs), ys in bus.items():
            if nn != n:
                continue
            top = 0.0 if used_rail else max(ys)
            low = min(ys)
            add_wire((float(bxs), top), (float(bxs), low))

    # ---- ground rail + symbol
    ground_el = None
    if ground_x:
        gx0, gx1 = min(ground_x), max(ground_x)
        if gx1 - gx0 > 1e-9:
            add_wire((gx0, yg), (gx1, yg))
        lead = GROUND_LEAD_MM / cfg.circuit_unit_mm
        gxc = (gx0 + gx1) / 2
        add_wire((gxc, yg), (gxc, yg - lead))
        ground_el = drawing.add(elm.Ground().at((gxc, yg - lead)))

    # ======================================================================= extraction
    s = cfg.circuit_unit_mm
    lab_xh = cfg.x_height_mm * cfg.label_scale

    def P(pt) -> tuple[float, float]:  # schemdraw (y up) -> provisional mm (y down)
        return (float(pt[0]) * s, -float(pt[1]) * s)

    units: list[Unit] = []
    for p, e, meta in comp_elems:
        if meta.get("anchors"):
            bb = e.get_bbox(transform=True)
            tl, br = P((bb.xmin, bb.ymax)), P((bb.xmax, bb.ymin))
            anchors = {a: P((e.absanchors[a].x, e.absanchors[a].y)) for a in PIN_ORDER[p.cid]}
            units.append(
                Unit("", "component", p.cid, Box(tl[0], tl[1], br[0] - tl[0], br[1] - tl[1]),
                     attrs={"rotation_deg": 0.0, "anchors": anchors, "name": p.name, "value": p.value}),  # noqa: E501
            )  # fmt: skip
        else:
            st, en = P(e.start), P(e.end)
            half = 5.5 if p.cid in ("vsource", "isource", "vsource_ac", "battery") else 4.0
            ux, uy = en[0] - st[0], en[1] - st[1]
            n_ = max((ux * ux + uy * uy) ** 0.5, 1e-9)
            nx_, ny_ = -uy / n_ * half, ux / n_ * half
            xs = [st[0] + nx_, st[0] - nx_, en[0] + nx_, en[0] - nx_]
            ys = [st[1] + ny_, st[1] - ny_, en[1] + ny_, en[1] - ny_]
            units.append(
                Unit("", "component", p.cid, Box(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)),  # noqa: E501
                     attrs={"start": st, "end": en, "name": p.name, "value": p.value}),
            )  # fmt: skip
    if ground_el is not None:
        bb = ground_el.get_bbox(transform=True)
        tl, br = P((bb.xmin, bb.ymax)), P((bb.xmax, bb.ymin))
        gp = P(ground_el.absanchors["start"])
        gw, gh = max(br[0] - tl[0], GROUND_MIN_W_MM), max(br[1] - tl[1], 3.5)
        units.append(
            Unit("", "component", "ground", Box(gp[0] - gw / 2, gp[1], gw, gh),
                 attrs={"rotation_deg": 0.0, "anchors": {"top": gp}}),
        )  # fmt: skip

    wire_paths: list[np.ndarray] = []
    for w in wires:
        pts = [P(w.elements[0].start)] + [P(el.end) for el in w.elements]
        wire_paths.append(np.array(pts))
        units.append(line_unit(pts, "wire"))

    # ---- junction dots
    terminals: list[tuple[float, float]] = []
    for u in units:
        if u.kind == "component":
            if "start" in u.attrs:
                terminals += [u.attrs["start"], u.attrs["end"]]
            elif u.identity == "ground":
                terminals.append(u.attrs["anchors"]["top"])
            else:
                terminals += list(u.attrs["anchors"].values())
    for q in _junctions(wire_paths, terminals):
        r = 0.55
        units.append(
            Unit("", "symbol", "•", Box(q[0] - r, q[1] - r, 2 * r, 2 * r), baseline_y=q[1] + r,
                 attrs={"x_height_mm": 2 * r, "fit": "box", "role": "junction"}),
        )  # fmt: skip

    # ---- labels (outside the circuit, then collision pass)
    comps_u = [u for u in units if u.kind == "component" and u.identity != "ground"]
    if comps_u:
        ccx = sum(_center(u)[0] for u in comps_u) / len(comps_u)
        ccy = sum(_center(u)[1] for u in comps_u) / len(comps_u)
    else:
        ccx = ccy = 0.0
    solid = list(units)
    labels: list[Unit] = []
    for p, _mode in labels_info:
        cu = next(u for u in units if u.kind == "component" and u.attrs.get("name") == p.name)
        new = _labels(p, cu, (ccx, ccy), lab_xh, metrics)
        _resolve(new, solid + labels, cu)
        labels.extend(new)
    units.extend(labels)

    # ---- normalize to local frame
    from hwclone.layout._geom import bounds, transform_units

    x0, y0, x1, y1 = bounds(units)
    pad = 1.0
    transform_units(units, 1.0, pad - x0, pad - y0)
    return units, (x1 - x0) + 2 * pad, (y1 - y0) + 2 * pad


def _junctions(
    paths: list[np.ndarray], terminals: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    def key(p) -> tuple[int, int]:
        return (round(float(p[0]) * 1e4), round(float(p[1]) * 1e4))

    ends: dict[tuple[int, int], int] = {}
    pts: dict[tuple[int, int], tuple[float, float]] = {}
    for path in paths:
        for p in (path[0], path[-1]):
            ends[key(p)] = ends.get(key(p), 0) + 1
            pts[key(p)] = (float(p[0]), float(p[1]))
    for t in terminals:
        ends[key(t)] = ends.get(key(t), 0) + 1
        pts[key(t)] = (float(t[0]), float(t[1]))
    out = []
    for k, n_end in ends.items():
        px, py = pts[k]
        thru = 0
        for path in paths:
            for i in range(len(path) - 1):
                a, b = path[i], path[i + 1]
                if _on_open_segment(px, py, a, b) or (
                    0 < i + 1 < len(path) and key(b) == k and i + 1 < len(path) - 1
                ):
                    thru += 1
                    break
        if n_end + 2 * thru >= 3 and n_end >= 1:
            out.append((px, py))
    return out


def _on_open_segment(px: float, py: float, a, b, eps: float = 1e-3) -> bool:
    ax, ay, bx, by = float(a[0]), float(a[1]), float(b[0]), float(b[1])
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 < 1e-12:
        return False
    t = ((px - ax) * dx + (py - ay) * dy) / L2
    if t <= eps or t >= 1 - eps:
        return False
    cx, cy = ax + t * dx, ay + t * dy
    return (cx - px) ** 2 + (cy - py) ** 2 < 1e-6


def _center(u: Unit) -> tuple[float, float]:
    if "start" in u.attrs:
        return (
            (u.attrs["start"][0] + u.attrs["end"][0]) / 2,
            (u.attrs["start"][1] + u.attrs["end"][1]) / 2,
        )
    return (u.box.x + u.box.w / 2, u.box.y + u.box.h / 2)


def _labels(p: Part, cu: Unit, centroid, xh: float, metrics: TextMetrics) -> list[Unit]:
    """Name + value stacked beside the component, on the side facing away from the centroid."""
    texts = [t for t in (p.name, p.value) if t]
    if not texts:
        return []
    widths = [metrics.word_width_mm(t, xh) for t in texts]
    lh = 2.1 * xh + 0.6  # line pitch
    cx, cy = _center(cu)
    b = cu.box
    if "start" in cu.attrs:
        st, en = cu.attrs["start"], cu.attrs["end"]
        horizontal = abs(en[0] - st[0]) >= abs(en[1] - st[1])
    else:
        horizontal = True
    out: list[Unit] = []
    n = len(texts)
    if horizontal:
        up = cy <= centroid[1]
        for k, (t, w) in enumerate(zip(texts, widths, strict=True)):
            # stack upward (first text top-most) or downward
            base = b.y - 1.2 - (n - 1 - k) * lh - 0.6 * xh if up else b.y1 + 1.2 + 1.5 * xh + k * lh
            out.append(word_unit(t, cx - w / 2, base, w, xh))
    else:
        right = cx >= centroid[0]
        top = cy - n * lh / 2
        for k, (t, w) in enumerate(zip(texts, widths, strict=True)):
            x = b.x1 + 1.2 if right else b.x - 1.2 - w
            out.append(word_unit(t, x, top + k * lh + 1.5 * xh, w, xh))
    return out


def _seg_hits_box(a, b, box: Box, m: float) -> bool:
    x0, y0, x1, y1 = box.x - m, box.y - m, box.x1 + m, box.y1 + m
    lo = (min(a[0], b[0]), min(a[1], b[1]))
    hi = (max(a[0], b[0]), max(a[1], b[1]))
    return not (hi[0] < x0 or lo[0] > x1 or hi[1] < y0 or lo[1] > y1)


def _hits(lab: Unit, other: Unit, m: float) -> bool:
    lb = lab.box
    if other.kind == "line" and other.path is not None:
        pts = np.asarray(other.path)
        return any(_seg_hits_box(pts[i], pts[i + 1], lb, m) for i in range(len(pts) - 1))
    o = other.box
    return not (o.x1 + m <= lb.x or lb.x1 + m <= o.x or o.y1 + m <= lb.y or lb.y1 + m <= o.y)


def _resolve(new: list[Unit], others: list[Unit], cu: Unit, margin: float = 1.0) -> None:
    """Nudge the label group outward (away from its component) until clear of everything."""
    if not new:
        return
    cx, cy = _center(cu)
    gx = sum(u.box.x + u.box.w / 2 for u in new) / len(new) - cx
    gy = sum(u.box.y + u.box.h / 2 for u in new) / len(new) - cy
    horizontal_move = abs(gx) > abs(gy)
    sgn = (1 if gx >= 0 else -1) if horizontal_move else (1 if gy >= 0 else -1)
    for _ in range(80):
        if not any(_hits(u, o, margin) for u in new for o in others):
            return
        for u in new:
            d = 0.5 * sgn
            if horizontal_move:
                u.box.x += d
            else:
                u.box.y += d
                u.baseline_y += d
