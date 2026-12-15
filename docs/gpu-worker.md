# GPU workstation and SSH mode

The GPUI app runs on the Linux client. Set `HWCLONE_SSH` to an SSH destination
to run all library, OCR, training and rendering operations on that machine:

```bash
HWCLONE_SSH=user@workstation desktop/target/debug/hwclone-studio
```

The client needs a working `ssh -oBatchMode=yes user@workstation` connection.
It starts `sh hwclone-gpu/worker.sh` in the remote home directory and keeps one
stdio session open. No extra network listener or forwarded SSH agent is needed.
Unset `HWCLONE_SSH` to use the local library. The header identifies the active host.

The remote library starts separately. Selected Saber archives (up to 64 MiB),
tablet captures, edits and document text go to the host. Photos stay local.
The server retains recordings, models and generated documents in
`~/.local/share/hwclone` by default. The client receives the PDF, SVG pages,
Markdown source and preview under its own `output/`. A disconnected operation
is not replayed automatically; check the library before retrying a save.

**Friends:** use a separate Unix account and SSH key for each person, with
`~/hwclone-gpu/worker.sh` installed under each account. Writer names organize
recordings within an account; everyone using one login can see its entire library.
Each active client has its own worker and GPU allocations. One client per user
is recommended for editing a recording.

## Install on a Linux workstation

Copy `hwclone/` (excluding `node_modules` and `__pycache__`), `shared/` and
`worker.sh` into `~/hwclone-gpu/`. Install an NVIDIA driver, uv and Node/npm.
Use a separate Python environment from the CPU-only project lock:

```bash
cd ~/hwclone-gpu
uv venv --python 3.12 .venv
uv pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0
uv pip install numpy scipy pydantic reportlab schemdraw pyserial typer pillow \
  Hershey-Fonts pymongo transformers==4.57.6 sentencepiece
npm --prefix hwclone/layout/mathjax ci --omit=dev --ignore-scripts
HF_HOME="$PWD/hf" .venv/bin/python -c 'from hwclone.saber import HandwritingOCR; o=HandwritingOCR(device="cuda"); print(o.device,o.dtype,o.batch_size)'
```

The last command downloads the pinned public checkpoint once. To provision
the automatic second pass used on Kratos, also run:

```bash
HF_HOME="$PWD/hf" .venv/bin/python -c 'from hwclone.saber import HandwritingOCR, BASE_MODEL; HandwritingOCR(BASE_MODEL, device="cuda")'
```

Studio uses this checkpoint when cached and there is sufficient GPU memory.
`worker.sh` runs
offline. Do not run the CPU `uv sync` in this GPU environment.

The above wheel was tested on an RTX 5070 Ti. For a GTX 1080 Ti (Pascal, SM 6.1),
use a Pascal-capable wheel instead, e.g. try `torch==2.7.1` from
`https://download.pytorch.org/whl/cu118`. Check `torch.cuda.get_arch_list()` for
`sm_60` or `sm_61` and run the explicit CUDA check above. The 5070 Ti wheel
does not include Pascal. The 1080 Ti configuration has not been hardware tested.

## Runtime

- `HWCLONE_DEVICE=auto` chooses a compatible CUDA device or CPU. Set `cpu`,
  `cuda` or `cuda:0` in the worker environment to override. Explicit unsupported
  CUDA requests fail rather than silently running on CPU.
- TrOCR uses FP16 and batches of 32 on the 5070 Ti, FP32 and 8 on Pascal, and
  FP32 and 1 on CPU. `HWCLONE_OCR_BATCH` overrides the limit (1–64). A CUDA
  out-of-memory error halves the batch and retries down to one line.
- The neural line decoder trains on the selected device and saves portable CPU
  weights. Short line inference, layout, retrieval and PDF/SVG rendering use CPU.
- The worker retains OCR and two recent writer models in memory. Disk cache
  keys include recording contents, writer, lettering profile and device setting.
  A new document does not retrain an unchanged writer. To clear derived models,
  close the workers and remove the library's `cache/` directory. Past render
folders contain their own model snapshots on the worker.

### Measured on the RTX 5070 Ti host

On the 209-word, two-page [Saber experiment](saber-evaluation.md) with 222 tags,
median cached server render times over three runs were 0.616 s (Letters),
0.586 s (Groups), 0.593 s (Context), 0.600 s (Spacing) and 0.637 s (Neural line).
The host reported an i9-14900KS. With an open SSH connection, including the
return trip for about 656 kB of output, the medians were 1.34 s for Letters and
1.82 s for Neural line. The first neural request took 6.29 s, plus 1.62 s for
the initial SSH connection and library listing. Network time will vary.

TrOCR processed the 37 rendered lines in 0.32–0.36 s with warm FP16 batches
of 32, compared with 1.31 s one at a time on the same GPU. The five-page
tutorial 6 import with OCR took 1.82–2.08 s after loading the recognizer;
initialization took another 5.36 s. The small line decoder's 160 training
steps took 0.16–0.17 s on warm CUDA versus 0.29–0.31 s on the host CPU.

To run the native SSH integration test with the sample note present, set
`HWCLONE_TEST_SSH=user@workstation` and run `cargo test --locked --manifest-path
desktop/Cargo.toml -- --include-ignored`. It uses a temporary server library.
