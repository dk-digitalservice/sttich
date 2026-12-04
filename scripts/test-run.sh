#!/usr/bin/env bash
# Runs a test or helper command on the state of THIS working tree, locally and
# capped in memory and CPU (NixOS or any Linux with Nix and systemd).
#
#   scripts/test-run.sh <command …>     e.g.  scripts/test-run.sh pytest -q
#
# The tests need no GPU, only Python 3.11 and the manylinux wheels. Without
# nix-ld those wheels do not find their runtime libraries, hence: Python 3.11
# and uv from nixpkgs, the wheels' runtime libraries (libstdc++, zlib) via
# LD_LIBRARY_PATH, ffmpeg from nixpkgs on PATH. uv explicitly from nixpkgs: a
# uv under ~/.local/bin is a foreign binary and does not start without nix-ld.
# No GPU extras.
#
# Cap: a systemd user scope with MemoryMax/CPUQuota, plus nice. If it gets too
# much, the scope dies, not the machine (an uncapped mutmut run once made a
# shared server unreachable).
#
# Without Nix, plain `uv sync --extra faster-whisper --extra server` and
# `uv run pytest` work as well.
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"
roots="${XDG_CACHE_HOME:-$HOME/.cache}/sttich-dev"
mkdir -p "$roots"

# Out links are GC roots: a garbage collection does not delete the tools in the
# middle of a run. With multiple outputs nix appends the name: cclib-lib,
# ffmpeg-bin.
nix build -o "$roots/python" nixpkgs#python311
nix build -o "$roots/ffmpeg" nixpkgs#ffmpeg-headless.bin
nix build -o "$roots/cclib" nixpkgs#stdenv.cc.cc.lib
nix build -o "$roots/zlib" nixpkgs#zlib
nix build -o "$roots/uv" nixpkgs#uv

export UV_PYTHON="$roots/python/bin/python3.11"
export UV_PYTHON_DOWNLOADS=never
export LD_LIBRARY_PATH="$roots/cclib-lib/lib:$roots/zlib/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$roots/uv/bin:$roots/ffmpeg-bin/bin:$PATH"

uv sync --frozen -q --extra faster-whisper --extra server

# One malloc arena per thread instead of up to 8*nproc: glibc reserves 64 MB
# of ADDRESS SPACE per arena (man 3 mallopt, M_ARENA_MAX). Under an address
# space limit (`ulimit -v`, as in mutation runs) the threaded server tests
# otherwise fail with "can't start new thread". Measured on
# tests/test_server_concurrency.py, same result and thread count (25):
# VmPeak 2281328 kB without, 711592 kB with MALLOC_ARENA_MAX=2, no speed loss.
# Can be overridden like STTICH_TEST_MEM/STTICH_TEST_CPU; next value would be 8.
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"

exec systemd-run --user --scope --quiet --collect \
  -p MemoryMax="${STTICH_TEST_MEM:-6G}" -p MemorySwapMax=0 \
  -p CPUQuota="${STTICH_TEST_CPU:-400%}" \
  nice -n 15 uv run --frozen --no-sync "$@"
