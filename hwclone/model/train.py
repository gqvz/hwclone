"""Training, checkpointing, IAM pretraining and personal fine-tuning for SynthesisModel."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from hwclone.model.alphabet import Alphabet
from hwclone.model.synthesis import SynthesisConfig, SynthesisModel
from hwclone.types import MODES, LineSample


@dataclass
class TrainConfig:
    steps: int = 1000
    batch_size: int = 16
    lr: float = 1e-3
    clip: float = 10.0  # global gradient-norm clip (on top of Graves' per-signal clips)
    ckpt_every: int = 200
    out_dir: str | Path = "runs/synth"
    device: str = "cpu"
    max_len: int = 700  # cap on pen points per line (long lines are truncated, see collate)
    val_every: int | None = None  # defaults to ckpt_every
    val_batches: int = 4
    log_every: int = 20
    seed: int = 0
    weight_decay: float = 0.0
    freeze_first: bool = False  # freeze LSTM1 + window (used by finetune)
    bucket_chunk: int = 50  # batches worth of samples sorted together for length bucketing


# --------------------------------------------------------------------------- batching
def _truncate(s: LineSample, max_len: int | None) -> tuple[np.ndarray, str]:
    off = np.asarray(s.offsets, dtype=np.float32)
    text = s.text
    if max_len and len(off) > max_len:
        keep = max(1, math.ceil(len(text) * max_len / len(off)))
        off = off[:max_len].copy()
        off[-1, 2] = 1.0
        text = text[:keep]
    return off, text


def collate_line_samples(
    samples: list[LineSample], alphabet: Alphabet | None = None, *, max_len: int | None = None
) -> dict[str, torch.Tensor]:
    """Pad a list of LineSamples into the PLAN batch dict.

    Keys: offsets (B,T,3) float, offset_mask (B,T), chars (B,U) long (0=pad), char_mask (B,U),
    mode (B,) long.  If ``max_len`` is given, lines longer than that are truncated and their text
    is cut proportionally (keeps attention targets roughly consistent with the ink).
    """
    alphabet = alphabet or Alphabet()
    items = [_truncate(s, max_len) for s in samples]
    B = len(items)
    T = max(len(o) for o, _ in items)
    enc = [alphabet.encode(t) or [alphabet.unk_id] for _, t in items]
    U = max(len(e) for e in enc)
    offsets = torch.zeros(B, T, 3)
    om = torch.zeros(B, T)
    chars = torch.zeros(B, U, dtype=torch.long)
    cm = torch.zeros(B, U)
    for i, ((o, _), e) in enumerate(zip(items, enc, strict=True)):
        offsets[i, : len(o)] = torch.from_numpy(o)
        om[i, : len(o)] = 1
        chars[i, : len(e)] = torch.tensor(e)
        cm[i, : len(e)] = 1
    mode = torch.tensor([MODES.index(s.mode) if s.mode in MODES else 1 for s in samples])
    return {"offsets": offsets, "offset_mask": om, "chars": chars, "char_mask": cm, "mode": mode}


def _bucketed_batches(samples, batch_size, chunk, rng):
    idx = rng.permutation(len(samples))
    span = max(batch_size, batch_size * chunk)
    batches = []
    for i in range(0, len(idx), span):
        part = sorted(idx[i : i + span], key=lambda j: len(samples[j].offsets))
        batches += [part[k : k + batch_size] for k in range(0, len(part), batch_size)]
    order = rng.permutation(len(batches))
    return [batches[k] for k in order]


# --------------------------------------------------------------------------- checkpoints
def save_checkpoint(model: SynthesisModel, path: str | Path, step: int = 0, **extra) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "kind": "synthesis",
            "config": model.cfg.to_dict(),
            "state_dict": model.state_dict(),
            "alphabet": model.alphabet.to_dict(),
            "norm": {
                "mean": model.norm_mean.tolist(),
                "std": model.norm_std.tolist(),
                "set": bool(model.norm_set.item()),
            },
            "step": step,
            **extra,
        },
        path,
    )
    return path


def load_checkpoint(path: str | Path, device: str = "cpu") -> SynthesisModel:
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("kind") != "synthesis":
        raise ValueError(f"{path} is not a synthesis checkpoint")
    model = SynthesisModel(SynthesisConfig.from_dict(ck["config"]))
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    return model


# --------------------------------------------------------------------------- training
@torch.no_grad()
def evaluate(model, samples, cfg: TrainConfig, rng) -> float:
    if not samples:
        return float("nan")
    model.eval()
    alpha = model.alphabet
    batches = _bucketed_batches(samples, cfg.batch_size, 1, rng)[: cfg.val_batches]
    tot = n = 0.0
    for b in batches:
        batch = collate_line_samples([samples[j] for j in b], alpha, max_len=cfg.max_len)
        k = float(batch["offset_mask"].sum())
        tot += float(model.loss(batch)) * k
        n += k
    model.train()
    return tot / max(n, 1.0)


def train(
    model: SynthesisModel,
    train_samples: list[LineSample],
    val_samples: list[LineSample] | None,
    cfg: TrainConfig,
) -> Path:
    """Train ``model``; returns the path of the best checkpoint (``best.pt`` in out_dir).

    Also writes ``last.pt``, ``step_<n>.pt`` every ``ckpt_every`` steps and ``metrics.jsonl``.
    Best = lowest validation loss (or lowest smoothed train loss when no val set).
    """
    if not train_samples:
        raise ValueError("no training samples")
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model.to(cfg.device)
    if not bool(model.norm_set.item()):
        model.set_normalization(train_samples)
    if cfg.freeze_first:
        for mod in (model.lstm1, model.window):
            for p in mod.parameters():
                p.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    val_every = cfg.val_every or cfg.ckpt_every
    model.train()
    best = float("inf")
    best_path = out / "best.pt"
    metrics = (out / "metrics.jsonl").open("a")
    queue: list = []
    ema = None
    t0 = time.time()
    for step in range(1, cfg.steps + 1):
        if not queue:
            queue = _bucketed_batches(train_samples, cfg.batch_size, cfg.bucket_chunk, rng)
        idx = queue.pop()
        batch = collate_line_samples(
            [train_samples[j] for j in idx], model.alphabet, max_len=cfg.max_len
        )
        loss = model.loss(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(params, cfg.clip))
        opt.step()
        lv = loss.item()
        ema = lv if ema is None else 0.95 * ema + 0.05 * lv
        rec = {"step": step, "loss": lv, "ema": ema, "grad_norm": gn, "t": time.time() - t0}
        if step % val_every == 0 or step == cfg.steps:
            vl = evaluate(model, val_samples or [], cfg, rng)
            score = vl if val_samples else ema
            rec["val_loss"] = vl
            if score < best:
                best = score
                save_checkpoint(model, best_path, step, best_score=score)
        if step % cfg.ckpt_every == 0:
            save_checkpoint(model, out / f"step_{step}.pt", step)
        metrics.write(json.dumps(rec) + "\n")
        metrics.flush()
        if step % cfg.log_every == 0 or step == 1 or step == cfg.steps:
            msg = f"step {step}/{cfg.steps} loss {lv:.4f} ema {ema:.4f} gn {gn:.2f}"
            if "val_loss" in rec:
                msg += f" val {rec['val_loss']:.4f}"
            print(msg, flush=True)
    metrics.close()
    save_checkpoint(model, out / "last.pt", cfg.steps)
    if not best_path.exists():
        save_checkpoint(model, best_path, cfg.steps)
    (out / "train_config.json").write_text(json.dumps(asdict(cfg), default=str, indent=2))
    return best_path


def _split(samples, frac, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(samples))
    nv = int(len(samples) * frac) if len(samples) >= 10 else 0
    return [samples[i] for i in idx[nv:]], [samples[i] for i in idx[:nv]]


def pretrain_iam(
    root: str | Path,
    out_dir: str | Path,
    steps: int,
    cfg: TrainConfig | None = None,
    model_config: SynthesisConfig | None = None,
    max_lines: int | None = None,
    val_fraction: float = 0.03,
) -> Path:
    """Pretrain on IAM-OnDB (``hwclone.data.iam.load_iam_ondb``). Returns best checkpoint path."""
    from hwclone.data.iam import load_iam_ondb  # lazy: data module may not exist yet

    samples = []
    for s in load_iam_ondb(Path(root)):
        samples.append(s)
        if max_lines and len(samples) >= max_lines:
            break
    tr, va = _split(samples, val_fraction)
    cfg = cfg or TrainConfig()
    cfg = TrainConfig(**{**asdict(cfg), "steps": steps, "out_dir": out_dir})
    return train(SynthesisModel(model_config or SynthesisConfig()), tr, va, cfg)


def finetune(
    ckpt: str | Path,
    line_samples: list[LineSample],
    out_dir: str | Path,
    steps: int,
    lr: float = 1e-4,
    freeze_first: bool = True,
    batch_size: int = 8,
    cfg: TrainConfig | None = None,
) -> Path:
    """Fine-tune a pretrained checkpoint on the user's lines (low LR). Keeps the pretraining
    normalisation. ``freeze_first`` freezes LSTM1 + attention window. Returns best ckpt path."""
    base = cfg or TrainConfig(batch_size=batch_size, ckpt_every=max(1, steps // 4))
    model = load_checkpoint(ckpt, device=base.device)
    tr, va = _split(line_samples, 0.1)
    cfg = TrainConfig(
        **{
            **asdict(base),
            "steps": steps,
            "out_dir": out_dir,
            "lr": lr,
            "freeze_first": freeze_first,
        }
    )
    return train(model, tr, va, cfg)
