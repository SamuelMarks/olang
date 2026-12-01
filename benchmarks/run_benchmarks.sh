#!/bin/sh
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# POSIX /bin/sh benchmark runner comparing release-optimized `olang` (-O2 / -O3)
# against the official OCaml 5.5.2 native compiler (`ocamlopt.opt -O2`) and
# surgically updating ONLY the marker-delimited table in `BENCHMARKS.md`.
#
# Usage:
#   ./benchmarks/run_benchmarks.sh [--warmup <N>] [--runs <N>] [--filter <substr>]

set -eu

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH='' cd -- "${SCRIPT_DIR}/.." && pwd)
cd -- "${REPO_ROOT}"

if ! command -v ocamlopt.opt >/dev/null 2>&1; then
    printf '%s\n' "error: 'ocamlopt.opt' (OCaml 5.5.2) is required on PATH." >&2
    exit 1
fi

if ! command -v hyperfine >/dev/null 2>&1; then
    printf '%s\n' "error: 'hyperfine' is required on PATH (e.g. 'cargo install hyperfine' or 'brew install hyperfine')." >&2
    exit 1
fi

printf '%s\n' "==> Building release-optimized olang, libolang_rt.a, and olang-test..."
cargo build --release --locked -p olang-driver -p olang-rt -p olang-test

printf '%s\n' "==> Running benchmark suite and updating table in BENCHMARKS.md..."
exec cargo run --release --locked --quiet -p olang-test -- benchmark \
    --suite-dir "${REPO_ROOT}/benchmarks/suite" \
    --markdown-out "${REPO_ROOT}/BENCHMARKS.md" \
    --work-dir "${REPO_ROOT}/target/benchmarks-work" \
    "$@"
