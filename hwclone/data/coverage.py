"""Recording coverage report (PLAN section 2.1; identical rule in the capture app)."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hwclone.data.gates import allow_full_sample, allow_tag, is_photo_import
from hwclone.schema import Export, shared_dir

_WORD = re.compile(r"[A-Za-z]+")
DEFAULT_REPEAT = 3
SYMBOL_REPEAT = 3
COMPONENT_REPEAT = 5


def contexts_for_text(text: str) -> list[str]:
    """Contexts of ``text``: per word ``^w0``, every adjacent pair, ``w[-1]$`` (lower-cased)."""
    out: list[str] = []
    for m in _WORD.finditer(text):
        w = m.group(0).lower()
        out.append("^" + w[0])
        out.extend(w[i] + w[i + 1] for i in range(len(w) - 1))
        out.append(w[-1] + "$")
    return out


def derive_targets(corpus: Iterable[str], repeat_target: int = DEFAULT_REPEAT) -> list[str]:
    """Targets from a prose corpus: contexts seen >= ``repeat_target`` times plus every
    ``^x`` / ``x$`` (a..z) that occurs at least once."""
    cnt: Counter[str] = Counter()
    for t in corpus:
        cnt.update(contexts_for_text(t))
    keep = {c for c, n in cnt.items() if n >= repeat_target}
    keep |= {c for c in cnt if c.startswith("^") or c.endswith("$")}
    return sorted(keep)


@dataclass
class CoverageReport:
    repeat_target: int = DEFAULT_REPEAT
    symbol_repeat_target: int = SYMBOL_REPEAT
    component_repeat_target: int = COMPONENT_REPEAT
    context_targets: dict[str, int] = field(default_factory=dict)
    context_counts: dict[str, int] = field(default_factory=dict)
    symbol_targets: dict[str, int] = field(default_factory=dict)
    symbol_counts: dict[str, int] = field(default_factory=dict)
    component_targets: dict[str, int] = field(default_factory=dict)
    component_counts: dict[str, int] = field(default_factory=dict)
    n_samples: int = 0

    @staticmethod
    def _frac(targets: dict[str, int], counts: dict[str, int]) -> float:
        tot = sum(targets.values())
        return 1.0 if tot == 0 else sum(min(counts.get(k, 0), v) for k, v in targets.items()) / tot

    @staticmethod
    def _missing(targets: dict[str, int], counts: dict[str, int]) -> list[tuple[str, int]]:
        m = [(k, v - counts.get(k, 0)) for k, v in targets.items() if counts.get(k, 0) < v]
        return sorted(m, key=lambda kv: (-kv[1], kv[0]))

    def context_fraction(self) -> float:
        return self._frac(self.context_targets, self.context_counts)

    def symbol_fraction(self) -> float:
        return self._frac(self.symbol_targets, self.symbol_counts)

    def component_fraction(self) -> float:
        return self._frac(self.component_targets, self.component_counts)

    def missing_contexts(self) -> list[tuple[str, int]]:
        return self._missing(self.context_targets, self.context_counts)

    def missing_symbols(self) -> list[tuple[str, int]]:
        return self._missing(self.symbol_targets, self.symbol_counts)

    def missing_components(self) -> list[tuple[str, int]]:
        return self._missing(self.component_targets, self.component_counts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_samples": self.n_samples,
            "contexts": {
                "targets": len(self.context_targets),
                "repeat_target": self.repeat_target,
                "fraction": self.context_fraction(),
                "covered": sum(
                    1 for k, v in self.context_targets.items() if self.context_counts.get(k, 0) >= v
                ),
                "missing": dict(self.missing_contexts()),
            },
            "symbols": {
                "targets": len(self.symbol_targets),
                "repeat_target": self.symbol_repeat_target,
                "fraction": self.symbol_fraction(),
                "counts": dict(self.symbol_counts),
                "missing": dict(self.missing_symbols()),
            },
            "components": {
                "targets": len(self.component_targets),
                "repeat_target": self.component_repeat_target,
                "fraction": self.component_fraction(),
                "counts": dict(self.component_counts),
                "missing": dict(self.missing_components()),
            },
        }

    def to_text(self, top: int = 15) -> str:
        d = self.to_dict()
        rows = [
            ("contexts", d["contexts"], self.missing_contexts()),
            ("symbols", d["symbols"], self.missing_symbols()),
            ("components", d["components"], self.missing_components()),
        ]
        lines = [
            f"Coverage over {self.n_samples} sample(s)",
            f"{'category':<12}{'targets':>8}{'complete':>9}{'repeat':>7}{'coverage':>10}",
        ]
        for name, info, _miss in rows:
            tg = {
                "contexts": self.context_targets,
                "symbols": self.symbol_targets,
                "components": self.component_targets,
            }[name]
            cnt = {
                "contexts": self.context_counts,
                "symbols": self.symbol_counts,
                "components": self.component_counts,
            }[name]
            done = sum(1 for k, v in tg.items() if cnt.get(k, 0) >= v)
            lines.append(
                f"{name:<12}{info['targets']:>8}{done:>9}{info['repeat_target']:>7}"
                f"{100 * info['fraction']:>9.1f}%"
            )
        for name, _info, miss in rows:
            if miss:
                shown = "  ".join(f"{k}({n})" for k, n in miss[:top])
                more = f"  ... +{len(miss) - top} more" if len(miss) > top else ""
                lines.append(f"missing {name}: {shown}{more}")
        return "\n".join(lines)


def _load_targets(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def coverage_report(
    exports: Iterable[Export],
    targets_path: str | Path | None = None,
    *,
    corpus: Iterable[str] | None = None,
) -> CoverageReport:
    """Count recorded contexts / symbols / components and compare with the targets.

    Targets: ``targets_path`` JSON if given (else ``<shared>/coverage_targets.json`` if present,
    else derived from ``corpus``). Symbol and component targets come from ``<shared>/vocab.json``
    (empty if missing). Counted text: prose prompt text, free-mode transcripts (ok samples with
    strokes). Counted symbols/components: tags (for ``symbols`` samples without tags, the prompt's
    symbol list).
    """
    rep = CoverageReport()
    sd = shared_dir()
    tdata = _load_targets(Path(targets_path)) if targets_path else None
    if tdata is None and targets_path is None:
        default = sd / "coverage_targets.json"
        if default.exists():
            tdata = _load_targets(default)
    if tdata is not None:
        rep.repeat_target = int(tdata.get("repeat_target", DEFAULT_REPEAT))
        rep.symbol_repeat_target = int(tdata.get("symbol_repeat_target", SYMBOL_REPEAT))
        rep.component_repeat_target = int(tdata.get("component_repeat_target", COMPONENT_REPEAT))
        rep.context_targets = {c: rep.repeat_target for c in tdata.get("contexts", [])}
    elif corpus is not None:
        rep.context_targets = {c: rep.repeat_target for c in derive_targets(corpus)}
    vocab = _load_targets(sd / "vocab.json") or {}
    rep.symbol_targets = {s["id"]: rep.symbol_repeat_target for s in vocab.get("symbols", [])}
    rep.component_targets = {
        c["id"]: rep.component_repeat_target for c in vocab.get("components", [])
    }

    ctx: Counter[str] = Counter()
    sym: Counter[str] = Counter()
    comp: Counter[str] = Counter()
    for exp in exports:
        for session in exp.sessions:
            for sample in session.samples:
                if sample.status != "ok" or not sample.strokes:
                    continue
                if is_photo_import(sample):
                    continue
                rep.n_samples += 1
                if allow_full_sample(sample) and sample.kind == "prose":
                    ctx.update(contexts_for_text(sample.prompt.text))
                elif allow_full_sample(sample) and sample.kind == "free" and sample.transcript:
                    ctx.update(contexts_for_text(sample.transcript))
                tagged = False
                for tag in sample.tags:
                    if not allow_tag(sample, tag):
                        continue
                    if tag.unit_type == "symbol":
                        sym[tag.identity] += 1
                        tagged = True
                    elif tag.unit_type == "component":
                        comp[tag.identity] += 1
                        tagged = True
                if (
                    allow_full_sample(sample)
                    and sample.kind == "symbols"
                    and not tagged
                    and sample.prompt.symbols
                ):
                    sym.update(sample.prompt.symbols)
    rep.context_counts = dict(ctx)
    rep.symbol_counts = dict(sym)
    rep.component_counts = dict(comp)
    return rep
