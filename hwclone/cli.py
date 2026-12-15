"""hwclone command line interface (typer).

Heavy modules are imported lazily inside each command so ``hwclone --help`` always works.
"""

from __future__ import annotations

import functools
import json
import logging
import shutil
from pathlib import Path
from typing import Annotated, cast

import typer

app = typer.Typer(
    name="hwclone",
    help="Learn your handwriting from tablet recordings; render documents as handwritten "
    "PDF/SVG or pen-plotter G-code.",
    no_args_is_help=True,
    add_completion=False,
)
train_app = typer.Typer(
    help="Train the synthesis model, unit bank and style statistics.", no_args_is_help=True
)
app.add_typer(train_app, name="train")

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MACHINE = REPO_ROOT / "hardware" / "machine.example.toml"
log = logging.getLogger("hwclone")


class _State:
    verbose = False


# ------------------------------------------------------------------------------ helpers
@app.callback()
def _main(
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="Verbose logging and full tracebacks.")
    ] = False,
) -> None:
    _State.verbose = verbose
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )


def _fail(msg: str, code: int = 1) -> typer.Exit:
    typer.secho(f"error: {msg}", fg=typer.colors.RED, err=True)
    return typer.Exit(code)


def _guard(fn):
    """Turn exceptions into one-line error messages (full traceback with --verbose)."""

    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            return fn(*a, **kw)
        except (typer.Exit, typer.Abort, SystemExit):
            raise
        except ImportError as e:
            if _State.verbose:
                raise
            raise _fail(
                f"a required module is unavailable ({e}); run with --verbose for details"
            ) from e
        except FileNotFoundError as e:
            if _State.verbose:
                raise
            raise _fail(f"file not found: {e.filename or e}") from e
        except Exception as e:
            if _State.verbose:
                raise
            raise _fail(f"{type(e).__name__}: {e}") from e

    return wrapper


def _need_files(paths: list[Path], what: str = "input") -> None:
    if not paths:
        raise _fail(f"no {what} files given")


def _load_exports(paths: list[Path]):
    from hwclone.data.io import load_exports

    _need_files(paths, "export")
    exports = load_exports(paths)
    if not exports:
        raise _fail(f"no exports found in: {', '.join(map(str, paths))}")
    typer.echo(
        f"loaded {len(exports)} export file(s), "
        f"{sum(len(s.samples) for e in exports for s in e.sessions)} samples"
    )
    return exports


def _page_path(base: Path, page: int) -> Path:
    """out.ext for page 0, out.p2.ext for page 1, ..."""
    if page == 0:
        return base
    return base.with_name(f"{base.stem}.p{page + 1}{base.suffix}")


def _load_machine(path: Path | None):
    from hwclone.plotter.machine import default_machine, load_machine

    p = path or DEFAULT_MACHINE
    if p.exists():
        return load_machine(p)
    if path is not None:
        raise _fail(f"machine config not found: {path}")
    return default_machine()


def _build_ink(
    doc_path: Path,
    model_dir: Path | None,
    seed: int,
    mode: str,
    bias: float,
    paper: str,
    *,
    resources=None,
    messiness=None,
):
    """Document -> parse -> layout -> realize. Returns (InkDocument, PageModel, Resources)."""
    from hwclone.layout.config import LayoutConfig
    from hwclone.layout.engine import layout_document
    from hwclone.layout.parser import parse_document
    from hwclone.realize.messiness import Messiness
    from hwclone.realize.realize import RealizeConfig, Resources, realize
    from hwclone.types import ModeT

    if not doc_path.exists():
        raise _fail(f"document not found: {doc_path}")
    if model_dir is not None and not model_dir.is_dir():
        raise _fail(f"model directory not found: {model_dir}")
    text = doc_path.read_text(encoding="utf-8")
    if model_dir is not None:
        res = resources if resources is not None else Resources.load(model_dir)
        stats = res.stats
        typer.echo(f"model dir: {model_dir}")
    else:
        res = Resources.default()
        stats = None
        typer.echo("no --model-dir: using the Hershey fallback and default style")
    cfg = LayoutConfig.from_stats(stats) if stats is not None else LayoutConfig()
    if paper != "ruled" and hasattr(cfg, "ruled"):
        cfg.ruled = False
    metrics = None
    if res.units is not None:
        try:
            from hwclone.layout.text import TextMetrics

            metrics = TextMetrics.from_bank(res.units)
        except Exception as e:  # metrics are an optimisation, not required
            log.warning("could not build text metrics from bank: %s", e)
    doc = parse_document(text)
    page_model = layout_document(doc, cfg, metrics)
    typer.echo(f"layout: {len(page_model.pages)} page(s)")
    if mode not in ("neat", "normal", "rushed"):
        raise ValueError("Unknown writing mode")
    ink = realize(
        page_model,
        res,
        RealizeConfig(
            bias=bias, mode=cast(ModeT, mode), seed=seed, messiness=messiness or Messiness()
        ),
    )
    n = sum(len(p.strokes) for p in ink.pages)
    typer.echo(f"realized {n} pen strokes")
    return ink, page_model, res


# ------------------------------------------------------------------------------ Saber import
@app.command("import-saber")
@_guard
def import_saber_command(
    note: Annotated[Path, typer.Argument(help="Saber archive (.sba).")],
    out: Annotated[Path, typer.Option("--out", help="Tagged hwclone JSON export.")],
    writer_id: Annotated[str, typer.Option(help="Writer ID for this recording.")] = "me",
    page_width_mm: Annotated[float, typer.Option(help="Physical page width for scaling.")] = 210.0,
    model: Annotated[
        str | None, typer.Option(help="Local TrOCR checkpoint directory or model ID.")
    ] = None,
    device: Annotated[str, typer.Option(help="OCR device, e.g. cpu or cuda:0.")] = "auto",
    text: Annotated[
        Path | None,
        typer.Option(
            "--text",
            help=(
                "JSON mapping 1-based page numbers to the prompt text, "
                "or to a list of prompt lines."
            ),
        ),
    ] = None,
) -> None:
    """Import a Saber note and tag handwritten English words and symbols.

    With --text, the supplied prompt is aligned directly and no OCR model is loaded.
    """
    from hwclone.saber import TROCR_MODEL, HandwritingOCR, import_saber
    from hwclone.schema import dump_export

    _need_files([note], "Saber note")
    if note.resolve() == out.resolve():
        raise _fail("the output must differ from the original Saber archive")
    page_text: dict[int, str | list[str]] | None = None
    if text is not None:
        _need_files([text], "prompt text")
        try:
            raw = json.loads(text.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise _fail(f"could not read prompt text JSON: {exc}") from exc
        if not isinstance(raw, dict):
            raise _fail("prompt text JSON must be an object keyed by page number")
        page_text = {}
        for key, value in raw.items():
            try:
                page_number = int(key)
            except (TypeError, ValueError) as exc:
                raise _fail(f"prompt text page key is not an integer: {key!r}") from exc
            if page_number < 1:
                raise _fail(f"prompt text page number must be >= 1: {page_number}")
            if not isinstance(value, str) and not (
                isinstance(value, list) and all(isinstance(line, str) for line in value)
            ):
                raise _fail(
                    f"prompt text for page {page_number} must be a string or list of strings"
                )
            page_text[page_number] = value
        typer.echo("Using supplied prompt text; OCR is disabled")
        recognizer = lambda image: ""  # noqa: E731 - never called for a supplied page
    else:
        typer.echo("Loading handwriting OCR (first run downloads the checkpoint)")
        recognizer = HandwritingOCR(model or TROCR_MODEL, device=device)
    export, skipped = import_saber(
        note,
        recognizer,
        writer_id=writer_id,
        page_width_mm=page_width_mm,
        page_text=page_text,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    dump_export(export, out)
    tags = sum(len(sample.tags) for session in export.sessions for sample in session.samples)
    typer.echo(f"wrote {out}: {len(export.sessions)} ink page(s), {tags} suggested tag(s)")
    if skipped:
        typer.echo(f"left {skipped} line(s) untagged because text could not be matched to strokes")


@train_app.command("context")
@_guard
def train_context(
    exports: Annotated[list[Path], typer.Argument(help="Reviewed native ink exports.")],
    writer: Annotated[str, typer.Option(help="Writer to learn from.")],
    out: Annotated[Path, typer.Option("--out", help="Writer-specific .npz model.")],
    device: str = "auto",
) -> None:
    """Fit a tiny contextual symbol classifier to approved pen paths."""
    from hwclone.model.symbol_context import ContextModel, examples
    from hwclone.schema import load_export

    if out.suffix != ".npz":
        raise _fail("choose a .npz model filename")
    rows = examples((load_export(p) for p in exports), writer)
    model = ContextModel.fit(rows, writer, device)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out)
    typer.echo(f"{len(model.targets)} reviewed examples -> {out}")


@app.command("verify-words")
@_guard
def verify_words_command(
    exports: Annotated[list[Path], typer.Argument(help="Saber OCR JSON exports.")],
    out: Annotated[Path, typer.Option("--out", help="New directory for checked copies.")],
    device: Annotated[str, typer.Option(help="OCR device, e.g. cpu or cuda:0.")] = "auto",
    dual: Annotated[bool, typer.Option("--dual", help="Cross-check with TrOCR Large.")] = False,
    context_model: Annotated[Path | None, typer.Option(help="Writer-specific .npz model.")] = None,
    symbols_only: Annotated[bool, typer.Option("--symbols-only", help="Skip English OCR.")] = False,
) -> None:
    """Auto-approve matching word crops in copies of existing OCR exports."""
    from hwclone.model.symbol_context import ContextModel, apply_context
    from hwclone.saber import SECOND_MODEL, HandwritingOCR, verify_words
    from hwclone.schema import dump_export, load_export

    if out.exists():
        raise _fail("choose a new output directory for the checked recordings")
    if symbols_only and (not context_model or dual):
        raise _fail("--symbols-only requires --context-model and excludes --dual")
    ocr = None if symbols_only else HandwritingOCR(device=device)
    second = HandwritingOCR(SECOND_MODEL, device=device) if dual else None
    out.mkdir(parents=True)
    total = 0
    for index, path in enumerate(exports):
        export = load_export(path)
        if context_model:
            model = ContextModel.load(context_model, export.sessions[0].writer_id)
            typer.echo(f"{apply_context(export, model)} contextual symbol suggestions")
        count = verify_words(export, ocr, second) if ocr else 0
        target = out / f"{index:04d}-{path.name}"
        dump_export(export, target)
        typer.echo(f"{path} -> {target}: {count} newly approved")
        total += count
    typer.echo(f"{total} words auto-approved across {len(exports)} recordings")


# ------------------------------------------------------------------------------ stats
@app.command()
@_guard
def stats(
    exports: Annotated[list[Path], typer.Argument(help="Export JSON files (globs ok).")],
    targets: Annotated[
        Path | None,
        typer.Option(help="Coverage targets JSON (default shared/coverage_targets.json)."),
    ] = None,
) -> None:
    """Coverage report and writing-style statistics for recordings."""
    from hwclone.data.coverage import coverage_report
    from hwclone.data.stats import compute_style_stats

    exp = _load_exports(exports)
    rep = coverage_report(exp, targets)
    typer.echo(rep.to_text())
    typer.echo("\nStyle statistics:")
    typer.echo(compute_style_stats(exp).to_json())


# ------------------------------------------------------------------------------ train
def _check_device(device: str) -> None:
    import re

    if not re.fullmatch(r"cpu|mps|cuda(:\d+)?", device):
        raise _fail(f"invalid --device {device!r} (use cpu, cuda, cuda:N or mps)")


@train_app.command("pretrain")
@_guard
def train_pretrain(
    iam_root: Annotated[Path, typer.Option("--iam-root", help="IAM-OnDB root directory.")],
    out: Annotated[Path, typer.Option(help="Output run directory.")],
    steps: Annotated[int, typer.Option(help="Training steps.")] = 60000,
    tiny: Annotated[bool, typer.Option(help="Use the tiny model config (smoke tests).")] = False,
    batch_size: Annotated[int, typer.Option(help="Batch size.")] = 32,
    lr: Annotated[float, typer.Option(help="Learning rate.")] = 1e-4,
    max_lines: Annotated[int | None, typer.Option(help="Use at most N lines.")] = None,
    device: Annotated[str, typer.Option(help="cpu | cuda | cuda:0 | mps.")] = "cpu",
) -> None:
    """Pretrain the synthesis model on IAM-OnDB."""
    from hwclone.data.iam import IAM_DOWNLOAD_INSTRUCTIONS
    from hwclone.model.synthesis import SynthesisConfig
    from hwclone.model.train import TrainConfig, pretrain_iam

    if not iam_root.is_dir():
        typer.echo(IAM_DOWNLOAD_INSTRUCTIONS, err=True)
        raise _fail(f"IAM-OnDB root not found: {iam_root}")
    _check_device(device)
    cfg = TrainConfig(batch_size=batch_size, lr=lr, ckpt_every=max(1, steps // 10), device=device)
    best = pretrain_iam(
        iam_root,
        out,
        steps,
        cfg=cfg,
        model_config=SynthesisConfig.tiny() if tiny else None,
        max_lines=max_lines,
    )
    typer.echo(f"best checkpoint: {best}")


@train_app.command("finetune")
@_guard
def train_finetune(
    exports: Annotated[list[Path], typer.Argument(help="Export JSON files.")],
    ckpt: Annotated[Path, typer.Option(help="Pretrained checkpoint.")],
    out: Annotated[Path, typer.Option(help="Output run/model directory.")],
    steps: Annotated[int, typer.Option(help="Fine-tuning steps.")] = 2000,
    lr: Annotated[float, typer.Option(help="Learning rate.")] = 1e-4,
    freeze_first: Annotated[bool, typer.Option(help="Freeze LSTM1 + window.")] = True,
    batch_size: Annotated[int, typer.Option(help="Batch size.")] = 8,
    device: Annotated[str, typer.Option(help="cpu | cuda | cuda:0 | mps.")] = "cpu",
) -> None:
    """Fine-tune a pretrained checkpoint on your own prose lines."""
    from hwclone.data.dataset import build_line_samples
    from hwclone.model.train import TrainConfig, finetune

    _check_device(device)
    if not ckpt.exists():
        raise _fail(f"checkpoint not found: {ckpt}")
    exp = _load_exports(exports)
    lines = build_line_samples(exp)
    if not lines:
        raise _fail("no usable prose/free lines in the exports")
    typer.echo(f"{len(lines)} lines")
    best = Path(
        finetune(
            ckpt,
            lines,
            out,
            steps,
            lr=lr,
            freeze_first=freeze_first,
            batch_size=batch_size,
            cfg=TrainConfig(batch_size=batch_size, ckpt_every=max(1, steps // 4), device=device),
        )
    )
    out.mkdir(parents=True, exist_ok=True)
    target = out / "synthesis.pt"
    if best.resolve() != target.resolve():
        shutil.copyfile(best, target)
    typer.echo(f"fine-tuned checkpoint: {target}")


@train_app.command("bank")
@_guard
def train_bank(
    exports: Annotated[list[Path], typer.Argument(help="Export JSON files.")],
    out: Annotated[Path, typer.Option(help="Model directory to write into.")],
    lettering: Annotated[
        str, typer.Option(help="letters, clusters, context, rhythm or neural")
    ] = "letters",
) -> None:
    """Build the unit bank, line style and style statistics from recordings."""
    build_recording_bank(exports, out, lettering=lettering)


def build_recording_bank(exports: list[Path], out: Path, *, lettering: str = "letters") -> None:
    from hwclone.align.prose import align_heuristic, extract_units
    from hwclone.align.tags import units_from_tags
    from hwclone.data.dataset import build_line_samples
    from hwclone.data.stats import compute_style_stats
    from hwclone.model.bank import balance_words, build_bank, calibrate_lettering, learn_rhythm
    from hwclone.model.linestyle import fit_line_style

    if lettering not in ("letters", "clusters", "context", "rhythm", "neural"):
        raise ValueError("Unknown lettering profile")
    exp = _load_exports(exports)
    out.mkdir(parents=True, exist_ok=True)
    units = []
    for e in exp:
        for sess in e.sessions:
            for sample in sess.samples:
                if sample.status != "ok" or not sample.tags:
                    continue
                try:
                    units += units_from_tags(sample, sess, clusters=lettering != "letters")
                except Exception as err:
                    log.warning("tags of sample %s skipped: %s", sample.id, err)
    units = balance_words(units)
    n_tag = sum(u.unit_type != "cluster" for u in units)
    n_clusters = len(units) - n_tag
    lines = build_line_samples(exp)
    for line in lines:
        try:
            units += extract_units(line, align_heuristic(line), level="char")
        except Exception as err:
            log.warning("line %r skipped: %s", line.text[:20], err)
    typer.echo(
        f"units: {n_tag} from tags, {n_clusters} clusters, "
        f"{len(units) - n_tag - n_clusters} from prose alignment"
    )
    if not units:
        raise ValueError("no units could be extracted (is the export empty?)")
    measured_height = calibrate_lettering(units)
    bank = build_bank(units, lettering=lettering)
    if lettering in ("rhythm", "neural"):
        learn_rhythm(bank, units, measured_height)
    style = fit_line_style([u for u in units if u.unit_type in ("line", "curve")] or units)
    style.save(out / "linestyle.json")
    st = compute_style_stats(exp)
    if measured_height is not None:
        st.x_height_mm = measured_height
        for mode in st.per_mode.values():
            mode.pop("x_height_mm", None)
    if lettering == "neural":
        from hwclone.model.line_decoder import LineDecoder

        LineDecoder.fit(lines, st.x_height_mm, out / "line_decoder.pt")
    path = bank.save(out / "bank.npz")
    typer.echo(f"bank: {path}")
    st.save(out / "style_stats.json")
    typer.echo(f"wrote linestyle.json and style_stats.json to {out}")


# ------------------------------------------------------------------------------ render / plot
@app.command("compare-style")
@_guard
def compare_style(pairs: Path) -> None:
    """Compare JSON rows ending in reference and generated y-down word paths."""
    from hwclone.data.style_distance import compare_style as measure

    rows = json.loads(pairs.read_text(encoding="utf-8"))
    typer.echo(json.dumps({"words": len(rows), **measure(rows)}, indent=2))


@app.command("sample-lines")
@_guard
def sample_lines(text: Path, checkpoint: Path, pdf: Path, seed: int = 0) -> None:
    """Experimental: generate complete plain-text lines directly from a synthesis checkpoint."""
    from hwclone.model.direct import generate_lines
    from hwclone.model.train import load_checkpoint
    from hwclone.render.pdf import render_pdf

    lines = text.read_text(encoding="utf-8").splitlines()
    if not any(s.strip() for s in lines):
        raise ValueError("Enter text to generate.")
    ink = generate_lines(load_checkpoint(checkpoint), lines, seed)
    pdf.parent.mkdir(parents=True, exist_ok=True)
    render_pdf(ink, pdf, paper="plain")


@app.command()
@_guard
def render(
    doc: Annotated[Path, typer.Argument(help="Markdown document (see docs/synth_cli.md).")],
    pdf: Annotated[Path | None, typer.Option("--pdf", help="Output PDF.")] = None,
    svg: Annotated[
        Path | None, typer.Option("--svg", help="Output SVG (page 1; p2 ... follow).")
    ] = None,
    model_dir: Annotated[Path | None, typer.Option(help="Trained model directory.")] = None,
    paper: Annotated[str, typer.Option(help="ruled | plain | grid")] = "ruled",
    seed: Annotated[int, typer.Option(help="Random seed.")] = 0,
    mode: Annotated[str, typer.Option(help="neat | normal | rushed")] = "normal",
    bias: Annotated[float, typer.Option(help="Sampling bias (higher = neater).")] = 0.6,
) -> None:
    """Render a document as handwriting (PDF and/or SVG)."""
    if paper not in ("ruled", "plain", "grid"):
        raise _fail("--paper must be ruled, plain or grid")
    if mode not in ("neat", "normal", "rushed"):
        raise _fail("--mode must be neat, normal or rushed")
    if pdf is None and svg is None:
        raise _fail("give --pdf and/or --svg")
    from hwclone.render.pdf import render_pdf
    from hwclone.render.svg import render_svg

    ink, _, _ = _build_ink(doc, model_dir, seed, mode, bias, paper)
    if pdf is not None:
        pdf.parent.mkdir(parents=True, exist_ok=True)
        render_pdf(ink, pdf, paper=paper)
        typer.echo(f"wrote {pdf}")
    if svg is not None:
        svg.parent.mkdir(parents=True, exist_ok=True)
        for i in range(len(ink.pages)):
            p = _page_path(svg, i)
            render_svg(ink, p, page=i, paper=paper)
            typer.echo(f"wrote {p}")


@app.command()
@_guard
def plot(
    doc: Annotated[Path, typer.Argument(help="Markdown document.")],
    gcode: Annotated[Path, typer.Option("--gcode", help="Output G-code (one file per page).")],
    preview: Annotated[Path | None, typer.Option(help="Simulator preview SVG (per page).")] = None,
    machine: Annotated[Path | None, typer.Option(help="Machine TOML.")] = None,
    model_dir: Annotated[Path | None, typer.Option(help="Trained model directory.")] = None,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 0,
    mode: Annotated[str, typer.Option(help="neat | normal | rushed")] = "normal",
    bias: Annotated[float, typer.Option(help="Sampling bias.")] = 0.6,
    feed_scale: Annotated[float, typer.Option(help="Feed-rate multiplier.")] = 1.0,
    optimize_travel: Annotated[bool, typer.Option(help="Reorder units to cut travel.")] = True,
) -> None:
    """Render a document to pen-plotter G-code (and an optional simulated preview)."""
    from hwclone.plotter.gcode import BoundsError, PlotOptions, generate_gcode
    from hwclone.plotter.sim import sim_to_svg, simulate

    mach = _load_machine(machine)
    ink, _, _ = _build_ink(doc, model_dir, seed, mode, bias, "ruled")
    gcode.parent.mkdir(parents=True, exist_ok=True)
    for i in range(len(ink.pages)):
        opts = PlotOptions(feed_scale=feed_scale, optimize_travel=optimize_travel, page=i)
        try:
            text = generate_gcode(ink, mach, opts)
        except BoundsError as e:
            raise _fail(f"page {i + 1} does not fit the machine bed: {e}") from e
        p = _page_path(gcode, i)
        p.write_text(text)
        res = simulate(text, mach)
        typer.echo(
            f"wrote {p}: draw {res.draw_mm:.0f} mm, est. {res.est_time_s / 60:.1f} min"
            + ("" if res.ok else f", {len(res.errors)} ERRORS")
        )
        if preview is not None:
            pp = _page_path(preview, i)
            pp.parent.mkdir(parents=True, exist_ok=True)
            sim_to_svg(res, pp)
            typer.echo(f"wrote {pp}")


@app.command()
@_guard
def simulate(
    gcode: Annotated[Path, typer.Argument(help="G-code file.")],
    svg: Annotated[Path | None, typer.Option(help="Write an SVG trace.")] = None,
    png: Annotated[Path | None, typer.Option(help="Write a PNG trace.")] = None,
    machine: Annotated[Path | None, typer.Option(help="Machine TOML.")] = None,
) -> None:
    """Simulate G-code: pen-state/bounds checks, path length and time estimate."""
    from hwclone.plotter.sim import infer_machine, sim_to_png, sim_to_svg
    from hwclone.plotter.sim import simulate as run_sim

    if not gcode.exists():
        raise _fail(f"G-code file not found: {gcode}")
    text = gcode.read_text()
    res = run_sim(text, _load_machine(machine) if machine else infer_machine(text))
    typer.echo(res.summary())
    if svg is not None:
        sim_to_svg(res, svg)
        typer.echo(f"wrote {svg}")
    if png is not None:
        sim_to_png(res, png)
        typer.echo(f"wrote {png}")
    if not res.ok:
        raise typer.Exit(1)


@app.command()
@_guard
def send(
    gcode: Annotated[Path, typer.Argument(help="G-code file.")],
    port: Annotated[str, typer.Option(help="Serial port, e.g. /dev/ttyUSB0.")] = "",
    baud: Annotated[int, typer.Option(help="Baud rate.")] = 115200,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Validate only; send nothing.")
    ] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip the confirmation prompt.")] = False,
    machine: Annotated[Path | None, typer.Option(help="Machine TOML.")] = None,
) -> None:
    """Stream G-code to a GRBL plotter."""
    from hwclone.plotter.sender import GrblSender
    from hwclone.plotter.sim import simulate as run_sim

    if not gcode.exists():
        raise _fail(f"G-code file not found: {gcode}")
    if not dry_run and not port:
        raise _fail("--port is required unless --dry-run")
    from hwclone.plotter.sim import infer_machine

    text = gcode.read_text()
    mach = _load_machine(machine) if machine else (infer_machine(text) or _load_machine(None))
    pre = run_sim(text, mach)
    typer.echo(pre.summary())
    if not pre.ok:
        raise _fail("the program fails simulation; refusing to send")
    if not dry_run and not yes:
        typer.confirm(
            f"Send {gcode.name} (~{pre.est_time_s / 60:.1f} min) to {port}? "
            "Make sure the pen is loaded and the bed is clear.",
            abort=True,
        )
    last = [0]

    def progress(sent: int, acked: int, total: int) -> None:
        pct = int(100 * acked / max(total, 1))
        if pct >= last[0] + 10 or acked == total:
            last[0] = pct
            typer.echo(f"  {acked}/{total} lines ({pct}%)")

    with GrblSender(port or None, baud, dry_run=dry_run, machine=mach, progress=progress) as s:
        if not dry_run:
            typer.echo(f"connected: {s.wake()}")
        result = s.stream(text)
    if result.errors:
        for e in result.errors[:10]:
            typer.secho(f"  {e}", fg=typer.colors.RED, err=True)
        raise _fail("sending finished with errors", 2)
    typer.echo("dry run OK" if dry_run else "done")


# ------------------------------------------------------------------------------ synth / schema
@app.command()
@_guard
def synth(
    out: Annotated[Path, typer.Option(help="Output export JSON.")] = Path("exports/synthetic.json"),
    seed: Annotated[int, typer.Option(help="Random seed.")] = 0,
    sessions: Annotated[int, typer.Option(help="Number of sessions.")] = 1,
    prose: Annotated[int, typer.Option(help="Prose samples per session.")] = 4,
    math: Annotated[int, typer.Option(help="Math samples per session.")] = 2,
    symbols: Annotated[int, typer.Option(help="Symbol drills per session.")] = 2,
    diagrams: Annotated[int, typer.Option(help="Diagram samples per session.")] = 2,
    free: Annotated[int, typer.Option(help="Free-writing samples per session.")] = 1,
    real_pressure: Annotated[bool, typer.Option(help="Simulate a pressure-sensitive pen.")] = False,
    mode: Annotated[
        str | None, typer.Option(help="neat | normal | rushed (default: cycle).")
    ] = None,
) -> None:
    """Generate a synthetic capture export (valid against the recording schema)."""
    from hwclone.synth.export import write_export

    if mode is not None and mode not in ("neat", "normal", "rushed"):
        raise _fail("--mode must be neat, normal or rushed")
    p = write_export(
        out,
        seed=seed,
        n_sessions=sessions,
        n_prose=prose,
        n_math=math,
        n_symbols=symbols,
        n_diagrams=diagrams,
        n_free=free,
        real_pressure=real_pressure,
        mode=mode,
    )
    typer.echo(f"wrote {p} ({p.stat().st_size / 1e6:.2f} MB)")


@app.command()
@_guard
def schema() -> None:
    """Regenerate shared/recording.schema.json from the pydantic models."""
    from hwclone.schema.generate import main as generate

    path = generate()
    typer.echo(f"wrote {path}")


if __name__ == "__main__":
    app()
