"""Graves (2013) handwriting *synthesis* network (section 5), in PyTorch.

Architecture (per time step t, mode embedding ``m`` concatenated to every LSTM input)::

    LSTM1 : [x_t, w_{t-1}, m]            -> h1
    window: h1 -> (alpha, beta, kappa_inc)  (K Gaussians over character index u)
            kappa_t = kappa_{t-1} + exp(k_hat) / KAPPA_SCALE   (monotone, cumulative)
            phi(t,u) = sum_k alpha_k exp(-beta_k (kappa_k - u)^2)
            w_t = sum_u phi(t,u) onehot(c_u)
    LSTM2..N : [x_t, h_{i-1}, w_t, m]    -> h_i   (skip connections from input and window)
    MDN head : concat(h1..hN) -> eos logit, M x (pi, mu1, mu2, sigma1, sigma2, rho)

The recurrence through the window only needs LSTM1, so LSTM1 + window run in a python
loop over time while LSTM2..N and the output head are fully vectorised over (B, T).

Offsets are standardised (per-axis mean/std of dx, dy, stored in buffers) before entering
the network; the mixture lives in standardised space and `sample` de-standardises.

Gradient clipping (Graves): the gradient flowing back through every LSTM output is clamped to
+-10 and the gradient w.r.t. the raw MDN outputs to +-100 (`_GradClip`).  `train.py` adds a
global-norm clip on top.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from hwclone.model.alphabet import Alphabet
from hwclone.types import MODES, LineSample

KAPPA_SCALE = 25.0  # kappa increment = exp(k_hat)/25: ~25 pen points per character initially
LSTM_GRAD_CLIP = 10.0
OUT_GRAD_CLIP = 100.0
_LOG2PI = math.log(2 * math.pi)


@dataclass
class SynthesisConfig:
    hidden: int = 400
    layers: int = 3
    mixtures: int = 20
    window_k: int = 10
    n_modes: int = 3
    mode_emb: int = 8
    dropout: float = 0.0
    n_chars: int = 97  # Alphabet().size

    @classmethod
    def tiny(cls) -> SynthesisConfig:
        return cls(hidden=16, layers=1, mixtures=2, window_k=2, mode_emb=4)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> SynthesisConfig:
        return cls(**d)


class _GradClip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, limit):
        ctx.limit = limit
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return g.clamp(-ctx.limit, ctx.limit), None


def grad_clip(x: torch.Tensor, limit: float) -> torch.Tensor:
    return _GradClip.apply(x, limit) if x.requires_grad else x


class SynthesisModel(nn.Module):
    def __init__(self, cfg: SynthesisConfig | None = None):
        super().__init__()
        self.cfg = cfg or SynthesisConfig()
        c = self.cfg
        self.alphabet = Alphabet()
        if c.n_chars != self.alphabet.size:
            raise ValueError("n_chars must equal Alphabet().size")
        H, C, M = c.hidden, c.n_chars, c.mode_emb
        self.mode_embedding = nn.Embedding(c.n_modes, M)
        self.lstm1 = nn.LSTMCell(3 + C + M, H)
        self.window = nn.Linear(H, 3 * c.window_k)
        self.upper = nn.ModuleList(
            [nn.LSTM(3 + H + C + M, H, batch_first=True) for _ in range(c.layers - 1)]
        )
        self.drop = nn.Dropout(c.dropout)
        self.head = nn.Linear(H * c.layers, 1 + 6 * c.mixtures)
        self.register_buffer("norm_mean", torch.zeros(2))
        self.register_buffer("norm_std", torch.ones(2))
        self.register_buffer("norm_set", torch.zeros(1))
        with torch.no_grad():
            self.window.bias.zero_()
            # start with sharp-ish mixtures: sigma ~ exp(-0.5) (standardised units)
            self.head.bias.zero_()

    # ------------------------------------------------------------------ normalisation
    @property
    def device(self) -> torch.device:
        return self.norm_mean.device

    def set_normalization(self, samples: list[LineSample]) -> None:
        """Set mean/std of (dx, dy) from training samples (call once before training)."""
        pts = [np.asarray(s.offsets, dtype=np.float64)[:, :2] for s in samples if len(s.offsets)]
        if not pts:
            return
        allp = np.concatenate(pts)
        mean = allp.mean(0)
        std = np.maximum(allp.std(0), 1e-3)
        self.norm_mean.copy_(torch.tensor(mean, dtype=torch.float32))
        self.norm_std.copy_(torch.tensor(std, dtype=torch.float32))
        self.norm_set.fill_(1.0)

    def _norm_offsets(self, off: torch.Tensor) -> torch.Tensor:
        xy = (off[..., :2] - self.norm_mean) / self.norm_std
        return torch.cat([xy, off[..., 2:3]], -1)

    # ------------------------------------------------------------------ window
    def _window(self, h1, kappa, onehot, u):
        """h1 (B,H), kappa (B,K), onehot (B,U,C), u (U,) -> phi (B,U), w (B,C), kappa."""
        K = self.cfg.window_k
        a, b, k = self.window(h1).split(K, dim=-1)
        alpha, beta = torch.exp(a), torch.exp(b)
        kappa = kappa + torch.exp(k) / KAPPA_SCALE
        d = kappa.unsqueeze(-1) - u  # (B,K,U)
        phi = (alpha.unsqueeze(-1) * torch.exp(-beta.unsqueeze(-1) * d * d)).sum(1)  # (B,U)
        w = torch.bmm(phi.unsqueeze(1), onehot).squeeze(1)
        return phi, w, kappa

    # ------------------------------------------------------------------ MDN
    def _split(self, raw: torch.Tensor):
        M = self.cfg.mixtures
        eos = raw[..., 0]
        pi_logit, mu1, mu2, ls1, ls2, rho = raw[..., 1:].split(M, dim=-1)
        ls1 = ls1.clamp(-7.0, 3.0)
        ls2 = ls2.clamp(-7.0, 3.0)
        return eos, pi_logit, mu1, mu2, ls1, ls2, torch.tanh(rho) * 0.999

    # ------------------------------------------------------------------ forward
    def _prep_chars(self, chars, char_mask):
        onehot = F.one_hot(chars, self.cfg.n_chars).float() * char_mask.unsqueeze(-1).float()
        return onehot

    def forward(self, offsets, chars, char_mask, mode):
        """Teacher-forced pass. Returns (raw_mdn (B,T,1+6M), phi (B,T,U))."""
        B, T, _ = offsets.shape
        U = chars.shape[1]
        dev = offsets.device
        x = self._norm_offsets(offsets)
        x = torch.cat([torch.zeros(B, 1, 3, device=dev), x[:, :-1]], 1)
        onehot = self._prep_chars(chars, char_mask)
        u = torch.arange(U, device=dev, dtype=torch.float32)
        m = self.mode_embedding(mode)  # (B,M)
        H = self.cfg.hidden
        h = torch.zeros(B, H, device=dev)
        c = torch.zeros(B, H, device=dev)
        kappa = torch.zeros(B, self.cfg.window_k, device=dev)
        w = torch.zeros(B, self.cfg.n_chars, device=dev)
        h1s, ws, phis = [], [], []
        for t in range(T):
            h, c = self.lstm1(torch.cat([x[:, t], w, m], -1), (h, c))
            h = grad_clip(h, LSTM_GRAD_CLIP)
            phi, w, kappa = self._window(h, kappa, onehot, u)
            h1s.append(h)
            ws.append(w)
            phis.append(phi)
        h1 = self.drop(torch.stack(h1s, 1))
        W = torch.stack(ws, 1)
        PHI = torch.stack(phis, 1)
        mm = m.unsqueeze(1).expand(B, T, m.shape[-1])
        hs = [h1]
        for lstm in self.upper:
            out, _ = lstm(torch.cat([x, hs[-1], W, mm], -1))
            hs.append(self.drop(grad_clip(out, LSTM_GRAD_CLIP)))
        raw = self.head(torch.cat(hs, -1))
        return grad_clip(raw, OUT_GRAD_CLIP), PHI

    def nll(self, offsets, offset_mask, chars, char_mask, mode) -> torch.Tensor:
        """Per-step negative log likelihood (B,T) in standardised space (masked entries = 0)."""
        raw, _ = self(offsets, chars, char_mask, mode)
        eos_l, pi_l, mu1, mu2, ls1, ls2, rho = self._split(raw)
        tgt = self._norm_offsets(offsets)
        x1, x2, e = tgt[..., 0:1], tgt[..., 1:2], tgt[..., 2]
        z1 = (x1 - mu1) / ls1.exp()
        z2 = (x2 - mu2) / ls2.exp()
        om = 1.0 - rho * rho
        Z = z1 * z1 + z2 * z2 - 2.0 * rho * z1 * z2
        logn = -_LOG2PI - ls1 - ls2 - 0.5 * torch.log(om) - Z / (2.0 * om)
        mix = torch.logsumexp(F.log_softmax(pi_l, -1) + logn, -1)
        bce = F.binary_cross_entropy_with_logits(eos_l, e, reduction="none")
        return (-mix + bce) * offset_mask

    def loss(self, batch: dict) -> torch.Tensor:
        """Masked mean NLL per pen point (nats). Batch keys: offsets, offset_mask, chars,
        char_mask, mode (see PLAN 3.3)."""
        dev = self.device
        b = {k: v.to(dev) for k, v in batch.items()}
        nll = self.nll(
            b["offsets"].float(),
            b["offset_mask"].float(),
            b["chars"].long(),
            b["char_mask"].float(),
            b["mode"].long(),
        )
        return nll.sum() / b["offset_mask"].float().sum().clamp(min=1.0)

    # ------------------------------------------------------------------ helpers
    def _encode(self, text: str):
        ids = self.alphabet.encode(text)
        return ids

    @torch.no_grad()
    def attention(
        self, text: str, offsets: np.ndarray, *, mode: str = "normal", normalize: bool = False
    ) -> np.ndarray:
        """Teacher-forced attention weights phi (T, U) float32 for given offsets.

        Raw phi is not normalised (alpha is unconstrained, rows may sum to >1); with
        ``normalize=True`` every row is divided by its sum (rows then sum to 1, or 0 when the
        window has left the text).
        """
        was = self.training
        self.eval()
        try:
            off = torch.as_tensor(np.asarray(offsets, dtype=np.float32), device=self.device)[None]
            ids = torch.tensor([self._encode(text) or [1]], device=self.device)
            cm = torch.ones_like(ids, dtype=torch.float32)
            md = torch.tensor([MODES.index(mode)], device=self.device)
            _, phi = self(off, ids, cm, md)
        finally:
            self.train(was)
        phi = phi[0].cpu().numpy().astype(np.float32)
        if normalize:
            s = phi.sum(1, keepdims=True)
            phi = np.where(s > 1e-12, phi / np.maximum(s, 1e-12), 0.0).astype(np.float32)
        return phi

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def sample(
        self,
        text: str,
        *,
        mode: str = "normal",
        bias: float = 0.5,
        prime: LineSample | None = None,
        max_steps: int | None = None,
        seed: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Generate offsets for ``text``.

        Returns ``(offsets (T,3) float32 canonical units, phi (T,len(text)) float32)``.
        Graves bias: sigma is multiplied by exp(-bias) and pi logits by (1+bias).
        Priming: the network first runs teacher-forced over ``prime.offsets`` with the text
        ``prime.text + " " + text``; only the newly generated part is returned (the pen starts at
        the primer's end, but returned offsets begin with a zero-ish first step relative to it).
        Stopping: Graves' heuristic, attention mass on a virtual position one past the last
        character exceeds that on every real character; else ``max_steps``
        (default ``40*len(text)+50``).
        """
        was = self.training
        self.eval()
        try:
            return self._sample(text, mode, bias, prime, max_steps, seed)
        finally:
            self.train(was)

    def _sample(self, text, mode, bias, prime, max_steps, seed):
        dev = self.device
        rng = np.random.default_rng(seed)
        if max_steps is None:
            max_steps = 40 * len(text) + 50
        prefix = (prime.text + " ") if prime is not None else ""
        full = prefix + text
        ids = self.alphabet.encode(full) or [1]
        Uf = len(ids)
        P = len(prefix)
        onehot = torch.zeros(1, Uf + 1, self.cfg.n_chars, device=dev)  # last row: virtual end
        for i, k in enumerate(ids):
            onehot[0, i, k] = 1.0
        u = torch.arange(Uf + 1, device=dev, dtype=torch.float32)
        m = self.mode_embedding(torch.tensor([MODES.index(mode)], device=dev))
        H, L = self.cfg.hidden, self.cfg.layers
        h = torch.zeros(1, H, device=dev)
        c = torch.zeros(1, H, device=dev)
        kappa = torch.zeros(1, self.cfg.window_k, device=dev)
        w = torch.zeros(1, self.cfg.n_chars, device=dev)
        ups = [None] * (L - 1)

        def step(x, h, c, kappa, w, ups):
            h, c = self.lstm1(torch.cat([x, w, m], -1), (h, c))
            phi, w, kappa = self._window(h, kappa, onehot, u)
            hs = [h]
            new = []
            for i, lstm in enumerate(self.upper):
                out, st = lstm(torch.cat([x, hs[-1], w, m], -1).unsqueeze(1), ups[i])
                hs.append(out[:, 0])
                new.append(st)
            return self.head(torch.cat(hs, -1))[0], phi[0], h, c, kappa, w, new

        x = torch.zeros(1, 3, device=dev)
        if prime is not None and len(prime.offsets):
            po = self._norm_offsets(
                torch.as_tensor(np.asarray(prime.offsets, np.float32), device=dev)
            )
            for t in range(po.shape[0]):
                _, _, h, c, kappa, w, ups = step(x, h, c, kappa, w, ups)
                x = po[t : t + 1]
        out = np.zeros((max_steps, 3), np.float32)
        phis = np.zeros((max_steps, Uf), np.float32)
        mean = self.norm_mean.cpu().numpy().astype(np.float64)
        std = self.norm_std.cpu().numpy().astype(np.float64)
        n = 0
        for t in range(max_steps):
            raw, phi, h, c, kappa, w, ups = step(x, h, c, kappa, w, ups)
            e, pi_l, mu1, mu2, ls1, ls2, rho = (
                v.cpu().numpy().astype(np.float64) for v in self._split(raw)
            )
            logits = pi_l * (1.0 + bias)
            p = np.exp(logits - logits.max())
            p /= p.sum()
            j = rng.choice(len(p), p=p)
            s1, s2 = np.exp(ls1[j] - bias), np.exp(ls2[j] - bias)
            r = rho[j]
            z1, z2 = rng.standard_normal(2)
            g1 = mu1[j] + s1 * z1
            g2 = mu2[j] + s2 * (r * z1 + math.sqrt(1 - r * r) * z2)
            eos = float(rng.random() < 1.0 / (1.0 + math.exp(-float(e))))
            out[t, 0] = g1 * std[0] + mean[0]
            out[t, 1] = g2 * std[1] + mean[1]
            out[t, 2] = eos
            phin = phi.cpu().numpy()
            phis[t] = phin[:Uf]
            n = t + 1
            x = torch.tensor([[g1, g2, eos]], dtype=torch.float32, device=dev)
            if t >= 3 and phin[Uf] > phin[:Uf].max():
                break
        return out[:n], phis[:n, P:]
