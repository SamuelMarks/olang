#!/bin/sh
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# POSIX /bin/sh benchmark runner comparing release-optimized `olang` (-O2 / -O3)
# against the official OCaml 5.5.2 native compiler (`ocamlopt.opt -O2`) and
# surgically updating ONLY the marker-delimited table in `BENCHMARKS.md`.
#
# Usage:
#   ./benchmarks/run_benchmarks.sh [--wasm] [--warmup <N>] [--runs <N>] [--filter <substr>]

set -eu

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH='' cd -- "${SCRIPT_DIR}/.." && pwd)
cd -- "${REPO_ROOT}"

WASM_MODE=0
for arg in "$@"; do
    if [ "${arg}" = "--wasm" ]; then
        WASM_MODE=1
    fi
done

if ! command -v ocamlopt.opt >/dev/null 2>&1; then
    printf '%s\n' "error: 'ocamlopt.opt' (OCaml 5.5.2) is required on PATH." >&2
    exit 1
fi

if ! command -v hyperfine >/dev/null 2>&1; then
    printf '%s\n' "error: 'hyperfine' is required on PATH (e.g. 'cargo install hyperfine' or 'brew install hyperfine')." >&2
    exit 1
fi

WORK_DIR="${REPO_ROOT}/target/benchmarks-work"
if [ "${WASM_MODE}" -eq 1 ]; then
    if ! command -v wasmtime >/dev/null 2>&1; then
        if [ -n "${WASMTIME_HOME:-}" ] && [ -x "${WASMTIME_HOME}/bin/wasmtime" ]; then
            PATH="${WASMTIME_HOME}/bin:${PATH}"
            export PATH
        elif [ -n "${HOME:-}" ] && [ -x "${HOME}/.wasmtime/bin/wasmtime" ]; then
            PATH="${HOME}/.wasmtime/bin:${PATH}"
            export PATH
        fi
    fi
    if ! command -v wasmtime >/dev/null 2>&1; then
        printf '%s\n' "error: 'wasmtime' is required for --wasm benchmarks (checked PATH, WASMTIME_HOME/bin, and ~/.wasmtime/bin)." >&2
        exit 1
    fi
    WORK_DIR="${REPO_ROOT}/target/benchmarks-wasm-work"
    printf '%s\n' "==> Building release-optimized olang, olang-test, and WASM libolang_rt.a runtimes..."
    cargo build --release --locked -p olang-driver -p olang-test
    cargo build --release --locked -p olang-rt --target wasm32-wasip1 --target wasm32-wasip1-threads
else
    printf '%s\n' "==> Building release-optimized olang, libolang_rt.a, and olang-test..."
    cargo build --release --locked -p olang-driver -p olang-rt -p olang-test
fi

printf '%s\n' "==> Running benchmark suite and updating table in BENCHMARKS.md..."
exec cargo run --release --locked --quiet -p olang-test -- benchmark \
    --suite-dir "${REPO_ROOT}/benchmarks/suite" \
    --markdown-out "${REPO_ROOT}/BENCHMARKS.md" \
    --work-dir "${WORK_DIR}" \
    "$@"
