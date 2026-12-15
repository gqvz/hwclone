#!/bin/sh
# One persistent worker per desktop connection. No listening server.
set -eu
umask 077
cd "$(dirname "$0")"
export HF_HOME="${HF_HOME:-$PWD/hf}"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
exec .venv/bin/python -m hwclone.studio --stream --remote
