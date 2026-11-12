# hwclone.model

Learned handwriting components. Everything runs on CPU; training is practical on GPU only for the
full-size model (`TrainConfig(device="cuda")`).

## Modules
| file | what |
|---|---|
| `alphabet.py` | `Alphabet`: 0=`<pad>`, 1=`<unk>`, printable ASCII 32..126 -> 2..96 (`ord(c)-30`), size 97 |
| `synthesis.py` | Graves 2013 section 5 synthesis net (`SynthesisConfig`, `SynthesisModel`) |
| `train.py` | `TrainConfig`, `collate_line_samples`, `train`, `save/load_checkpoint`, `pretrain_iam`, `finetune` |
| `word_synth.py` | `ModelWordSynth`, `HersheyWordSynth`, `SynthesisFailed`, `looks_plausible` |
| `bank.py` | `UnitBank` (symbols/components/chars), `build_bank` |
| `linestyle.py` | `LineStyle` (`types.LineStyler`), `fit_line_style` |

## Synthesis network
Per step: `LSTM1([x_t, w_{t-1}, m])` -> Gaussian attention window (K components,
`kappa_t = kappa_{t-1} + exp(k)/25`, `phi(t,u)=sum_k alpha_k exp(-beta_k (kappa_k-u)^2)`,
`w_t = phi @ onehot(chars)`) -> `LSTM2..N([x_t, h_{i-1}, w_t, m])` (skip connections from the input and
the window) -> MDN head on `concat(h_1..h_N)`: eos logit + M x (pi, mu1, mu2, log sigma1, log sigma2,
rho). `m` is a learned embedding of the writing mode (`neat|normal|rushed`, index = `types.MODES`)
concatenated to every LSTM input. LSTM1 + window run in a python loop (the window recurrence needs
it); LSTM2..N and the head are vectorised over (B,T).

* Offsets (dx, dy) are standardised with buffers `norm_mean/norm_std` (`set_normalization`, computed
  from the training set once and kept through fine-tuning). The mixture and loss live in standardised
  space (so NLL differs from raw-unit NLL by a constant log-Jacobian). `eos` is not standardised.
* Loss = masked mean over pen points of `-log mixture + BCE(eos)`. Teacher forcing: input is the target
  sequence shifted by one with a zero row prepended.
* Gradient clipping (Graves): gradients through every LSTM output are clamped to +-10, gradient
  w.r.t. raw MDN outputs to +-100 (`_GradClip`), plus a global-norm clip `TrainConfig.clip` (10).
* `sample(text, mode, bias, prime, max_steps, seed)`: Graves bias (`sigma*=exp(-bias)`,
  `pi logits*=(1+bias)`). Priming runs the net teacher-forced over `prime.offsets` with text
  `prime.text + " " + text` and returns only the new ink + `phi` columns of `text`. Stops when attention
  mass on a virtual position one past the last char exceeds all real chars (Graves), else
  `max_steps` (default `40*len+50`). Output offsets are in canonical units, first row relative to the pen
  position at the end of the primer (or 0,0).
* `attention(text, offsets, normalize=False)` -> raw `phi (T,U)`; alpha is unconstrained so raw rows
  may sum to > 1; `normalize=True` makes rows sum to 1 (0 when the window left the text). Used by
  `hwclone.align.align_with_model`.
* Truncation: `max_len` cuts long lines and cuts the text proportionally (`ceil(U*max_len/T)`).

## ModelWordSynth / HersheyWordSynth
Strokes returned are `(N,4)` `[x,y,NaN,NaN]` (no absolute time/pressure from the net; realize derives
speed from `StyleStats`). `ModelWordSynth` shifts ink so min x = 0 and baseline (15th percentile of y)
is at 0, primes with a stored user line of the requested mode (<= 400 points), retries 3 times on
garbage (`looks_plausible`: width within [0.12, 3.0] x n_chars (+1), height <= 6, non-empty/finite)
and raises `SynthesisFailed`. `HersheyWordSynth(jitter=0.03)` lazily imports
`hwclone.synth.hershey.HersheyFont`, adds low-frequency jitter (neat 0.5x / rushed 1.6x + slant).

## UnitBank
`add(UnitSample)`, `has(identity, kind)`, `sample(identity, kind, context=, rng=)`, `identities(kind=None)`,
`save(path)` (`.npz` arrays + `.json` sidecar), `UnitBank.load(path)`, `build_bank(unit_samples)`.
Entries are keyed by `(UnitSample.unit_type, identity)` (exact kind match; no char/symbol aliasing).
Weight = 0.25 + sum of matching context keys (prev/next/mode 2.0, other keys 1.5). `context["mode"]`
matches the stored variant's mode. 30% of draws (if >= 2 variants) blend with a second variant when stroke
counts match (arc-length resample, convex weight 0.25-0.75). Always returns fresh copies with random
affine (scale +-5%, shear +-0.05, rotation +-2 deg) and smooth jitter (0.015 units).

## LineStyle
Parameters: wobble amplitude/correlation length/gamma (PSD ~ (1+(fL)^2)^(-gamma/2), tapered to 0 over
the first/last 2 mm), overshoot mean/std, hook prob/size, break prob per 100 mm + gap (lines > 30 mm
only), speed peak/floor, curvature slowdown. `render` returns `PenStroke`s with `speed` (mm/s) set,
`pressure=None`. `fit_line_style` details are in its docstring. Corr length is an *effective*
1/e autocorrelation length of the residual; overshoot is only fitted when samples carry
`context["ideal_len_mm"]`; otherwise defaults are kept per parameter.

## Commands
```
# IAM-OnDB pretraining (data agent's loader); full-size model
uv run python -c "
from pathlib import Path
from hwclone.model import pretrain_iam, TrainConfig
pretrain_iam(Path('data/iam'), 'runs/pre', steps=60000,
             cfg=TrainConfig(batch_size=32, lr=1e-4, ckpt_every=2000, max_len=700, device='cuda'))"
# fine-tune on own lines (LSTM1 + window frozen, lr 1e-4)
uv run python -c "
from hwclone.model import finetune
# line_samples = hwclone.data.dataset.build_line_samples(exports)
finetune('runs/pre/best.pt', line_samples, 'runs/me', steps=2000, lr=1e-4)"
```
(`hwclone train ...` CLI wraps these.)

## Hyperparameters for real pretraining
Graves: hidden 400 x 3 layers, 20 mixtures, 10 window components (default `SynthesisConfig()`,
3.9M params), batch 32, Adam lr 1e-4 (1e-3 works for the first epochs, then decay), clip 10/100,
~60-100k steps (several epochs of ~12k IAM-OnDB lines). Expect val NLL (standardised space) to fall
to roughly -2..-3 nats/point; use `bias` 0.5-1.0 for generation.

Measured on this CPU (4 threads): ~1.1 s per step at batch 16 x 300 points; IAM lines average ~700
points, so batch 32 is ~5 s/step => ~3.5 days for 60k steps on CPU. On a single consumer GPU
the python loop over time dominates: ~0.15-0.3 s/step => 3-5 hours. A reduced model
(hidden 200, 2 layers, 10 mixtures) is ~4x faster and gives acceptable words on CPU overnight.
Fine-tuning (a few hundred lines, 2000 steps, batch 8) takes ~10-30 minutes on CPU.
Sampling is ~3 ms/step (~0.3 s per 100 pen points).
