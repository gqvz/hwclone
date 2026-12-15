"""Draw a seeded blind sample of Studio tags, with predictions in a separate file."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def tile(sample, tag, number):
    ids = set(tag["stroke_ids"])
    paths = {s["id"]: np.asarray(s["points"])[:, :2] for s in sample["strokes"]}
    xy = np.concatenate([paths[i] for i in ids])
    center = (xy.min(0) + xy.max(0)) / 2
    scale = min(160 / max(1, np.ptp(xy[:, 0])), 58 / max(1, np.ptp(xy[:, 1])))
    image = Image.new("RGB", (249, 99), "#f8fafc")
    draw = ImageDraw.Draw(image)
    for i in sorted(paths, key=ids.__contains__):
        points = list(map(tuple, (paths[i] - center) * scale + [125, 50]))
        color = "#112244" if i in ids else "#c1cace"
        if len(points) == 1:
            x, y = points[0]
            draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=color)
        else:
            draw.line(points, fill=color, width=2)
    draw.rectangle((0, 0, 25, 15), "white")
    draw.text((2, 1), str(number), "red")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path, help="Studio root containing notes/")
    parser.add_argument("out", type=Path, help="New output directory")
    parser.add_argument("--seed", type=int, default=304)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--auto", action="store_true", help="Audit auto-approved tags instead")
    args = parser.parse_args()
    candidates = []
    for path in sorted(args.library.glob("notes/*/ink.json")):
        for page, session in enumerate(json.loads(path.read_bytes())["sessions"]):
            for index, tag in enumerate(session["samples"][0]["tags"]):
                attrs = tag["attrs"]
                if args.auto:
                    include = attrs.get("review") == "approved" and "auto_verifier" in attrs
                else:
                    include = attrs.get("review") == "pending"
                if include:
                    candidates.append((path, page, index))
    if not 0 < args.count <= len(candidates):
        parser.error(f"choose a count between 1 and {len(candidates)}")
    selection = defaultdict(list)
    chosen = random.Random(args.seed).sample(candidates, args.count)
    for n, (path, page, index) in enumerate(chosen):
        selection[path].append((n, page, index))
    sheet = Image.new("RGB", (1250, 100 * ((args.count + 4) // 5)), "white")
    key = {}
    for path, rows in selection.items():
        sessions = json.loads(path.read_bytes())["sessions"]
        for n, page, index in rows:
            sample = sessions[page]["samples"][0]
            tag = sample["tags"][index]
            sheet.paste(tile(sample, tag, n), (n % 5 * 250, n // 5 * 100))
            key[n] = dict(note=path.parent.name, sample=sample["id"], tag=tag)
    args.out.mkdir(parents=True)
    sheet.save(args.out / "blind.png")
    (args.out / "key.json").write_text(json.dumps(key, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
