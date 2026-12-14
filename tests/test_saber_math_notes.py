"""Optional native-ink regression: original Saber demo notes, no OCR or network.

Put the .sba files in out/saber-demo-notes/. Each case identifies a detected
line by index. Gold groups are page-local pen IDs in transcript order;
commas and sentence punctuation are deliberately absent.
"""

from pathlib import Path

import pytest

from hwclone.saber import import_saber

ROOT = Path("out/saber-demo-notes")
METRIC = "Metric Spaces Week 1"
TOPOLOGY = "Topology week 1"

# Line numbers are zero-based. Supplying blank prompts for unrelated lines
# exercises the actual importer, including its line splitter and ID mapping.
CASES = [
    ("Golden ratio", 19, 13, "r² − r − 1 = 0", [
        (71, 72), 73, 74, 75, 76, (77, 78), 79,
    ]),
    (METRIC, 15, 4, "1. d(x,y) = 0 <=> x = y", [
        145, 147, 148, (149, 150), 152, 153, (154, 155), 156,
        (157, 158, 159, 160), (161, 162), (163, 164), 165,
    ]),
    (METRIC, 15, 5, "2. d(x,y) = d(y,x) ∀x,y ∈ X (symmetry)", [
        166, 168, 169, (170, 171), 173, 174, (175, 176), 177, 178, 179,
        (181, 182), 183, (184, 185), (186, 187), 189, (190, 191), (192, 193),
        403, tuple(range(378, 386)), 386,
    ]),
    (METRIC, 15, 6, "3. d(x,z) <= d(x,y) + d(y,z) ∀x,y,z ∈ X", [
        194, 196, 197, (198, 199), (201, 202), 203, (204, 205), 206, 207,
        (208, 209), 211, 212, (213, 214), 215, 216, 217, (219, 220), 221,
        (222, 223), (224, 225), 227, (229, 230, 233), (231, 232), (234, 235),
    ]),
    (METRIC, 15, 10, "Let d(x,y) = min journey length in mins", [
        (312, 313, 314, 315), 316, 317, (318, 319), 321, 322, (323, 324),
        (325, 326, 327, 328), tuple(range(329, 336)), (336, 337, 338, 339),
        (366, 367, 368), (369, 370, 371, 372, 373),
    ]),
    (TOPOLOGY, 18, 2, "20% coursework, 80% exam", [
        (33, 34), (35, 36, 37), (*range(39, 48), 121), (49, 50),
        (51, 52, 53), tuple(range(54, 59)),
    ]),
    (TOPOLOGY, 18, 10, "∀ ε > 0 ∃ δ > 0,", [
        (180, 181), 182, 183, 184, (185, 186), (187, 188), 189, 190,
    ]),
    (TOPOLOGY, 18, 11, "|x - x₀| < δ, |f(x) - f(x₀)| < ε", [
        192, (193, 194), 195, (196, 197, 198), 199, 200, 201, 203,
        (204, 205), 206, (207, 208), 209, 210, (211, 212), 213,
        (214, 215, 216), 217, 218, 219, 220,
    ]),
]


@pytest.mark.parametrize("name,count,index,text,groups", CASES)
def test_native_math(name, count, index, text, groups):
    path = ROOT / f"{name}.sba"
    if not path.exists():
        pytest.skip(f"Missing optional Saber fixture: {path}")
    pytest.importorskip("bson")
    lines = [""] * count
    lines[index] = text
    export, skipped = import_saber(path, lambda _: pytest.fail("OCR"), page_text={1: lines})
    tags = export.sessions[0].samples[0].tags
    assert [tag.stroke_ids for tag in tags] == [
        [g] if isinstance(g, int) else list(g) for g in groups
    ]
    assert skipped == 0
