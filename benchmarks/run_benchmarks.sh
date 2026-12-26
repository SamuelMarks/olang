#!/bin/sh
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# @file benchmarks/run_benchmarks.sh
# @module olang_benchmark_runner
# @description POSIX /bin/sh benchmark runner comparing release-optimized `olang`
#   (-O2 / -O3) against official OCaml 5.5.2 (`ocamlopt.opt -O2`) and updating
#   ONLY the marker-delimited table in `BENCHMARKS.md`.

set -eu
IFS=' 	
'

ERR_KIND_CLI_USAGE="CliUsage"
ERR_KIND_MISSING_OCAMLOPT="MissingOcamlopt"
ERR_KIND_MISSING_HYPERFINE="MissingHyperfine"
ERR_KIND_MISSING_WASMTIME="MissingWasmtime"
ERR_KIND_BUILD_FAILED="CargoBuildFailed"
ERR_KIND_BENCH_FAILED="BenchmarkRunFailed"

ERR_CODE_CLI_USAGE=2
ERR_CODE_MISSING_OCAMLOPT=10
ERR_CODE_MISSING_HYPERFINE=11
ERR_CODE_MISSING_WASMTIME=12
ERR_CODE_BUILD_FAILED=13
ERR_CODE_BENCH_FAILED=14

# Emits a structured `olang-sh-error[<kind>]: <detail>` diagnostic to stderr and terminates.
#
# @arg $1 exit_code (ExitCodeInt) - Non-zero POSIX process exit status (`2` or `10..14`).
# @arg $2 error_kind (OlangShellErrorKind) - Canonical error variant tag (`ERR_KIND_*`).
# @arg $3 detail (NonEmptyStr) - Actionable diagnostic description.
# @return Terminates the current shell process with status `$1`.
# @error Climbs immediately out of execution with `OlangShellErrorKind` tag `$2`.
die_olang_error() {
    _die_code="$1"
    _die_kind="$2"
    _die_detail="$3"
    printf 'olang-sh-error[%s]: %s\n' "${_die_kind}" "${_die_detail}" >&2
    exit "${_die_code}"
}

# Validates that a CLI flag argument is a non-empty base-10 non-negative integer.
#
# @arg $1 flag_name (FlagNameStr) - CLI flag label (`--warmup` or `--runs`).
# @arg $2 raw_value (RawTokenStr) - Candidate integer string supplied on the CLI.
# @return Returns `0` when `$2` consists exclusively of one or more ASCII digits.
# @error Exits with `ERR_KIND_CLI_USAGE` (`2`) when `$2` is empty or contains non-digits.
validate_uint_arg() {
    _v_flag="$1"
    _v_raw="$2"
    if [ -z "${_v_raw}" ]; then
        die_olang_error "${ERR_CODE_CLI_USAGE}" "${ERR_KIND_CLI_USAGE}" "flag '${_v_flag}' requires a non-empty integer"
    fi
    case "${_v_raw}" in
        *[!0-9]*)
            die_olang_error "${ERR_CODE_CLI_USAGE}" "${ERR_KIND_CLI_USAGE}" "flag '${_v_flag}' expected base-10 integer, got '${_v_raw}'"
            ;;
        *)
            return 0
            ;;
    esac
}

# Validates supported benchmark CLI flags and prints `"wasm"` or `"native"` mode to stdout.
#
# @arg $1 first_flag (OptFlagStr) - Leading CLI token consumed per shift iteration.
# @arg $@ cli_args (ArgList) - Raw CLI arguments forwarded to `run_benchmarks.sh`.
# @stdout `"wasm"` when `--wasm` is present, otherwise `"native"`.
# @return Returns `0` after validating all CLI arguments.
# @error Exits with `ERR_KIND_CLI_USAGE` (`2`) on unknown flags, missing values, or invalid integers.
detect_benchmark_mode() {
    _mode="native"
    while [ "$#" -gt 0 ]; do
        _arg="$1"
        shift
        case "${_arg}" in
            --wasm)
                _mode="wasm"
                ;;
            --warmup | --runs)
                if [ "$#" -eq 0 ]; then
                    die_olang_error "${ERR_CODE_CLI_USAGE}" "${ERR_KIND_CLI_USAGE}" "missing integer value after '${_arg}'"
                fi
                validate_uint_arg "${_arg}" "$1"
                shift
                ;;
            --filter)
                if [ "$#" -eq 0 ] || [ -z "$1" ]; then
                    die_olang_error "${ERR_CODE_CLI_USAGE}" "${ERR_KIND_CLI_USAGE}" "missing non-empty pattern after '--filter'"
                fi
                shift
                ;;
            *)
                die_olang_error "${ERR_CODE_CLI_USAGE}" "${ERR_KIND_CLI_USAGE}" "unexpected benchmark flag '${_arg}'"
                ;;
        esac
    done
    printf '%s\n' "${_mode}"
}

# Verifies that a required external binary is discoverable on `PATH`.
#
# @arg $1 binary_name (ExecutableStem) - Executable command name to locate.
# @arg $2 error_code (ExitCodeInt) - Structured exit code when missing.
# @arg $3 error_kind (OlangShellErrorKind) - Structured `ERR_KIND_*` discriminant.
# @arg $4 hint (NonEmptyStr) - Actionable installation hint.
# @return Returns `0` if `$1` resolves via `command -v`.
# @error Exits with `$2` (`$3`) if `$1` is absent from `PATH`.
require_host_tool() {
    _tool_bin="$1"
    _tool_code="$2"
    _tool_kind="$3"
    _tool_hint="$4"
    if ! command -v "${_tool_bin}" > /dev/null 2>&1; then
        die_olang_error "${_tool_code}" "${_tool_kind}" "${_tool_hint}"
    fi
}

# Ensures `wasmtime` is available on `PATH`, checking `WASMTIME_HOME/bin` and `HOME/.wasmtime/bin`.
#
# @noargs
# @return Returns `0` with `PATH` exported once `wasmtime` is confirmed executable.
# @error Exits with `ERR_KIND_MISSING_WASMTIME` (`12`) if `wasmtime` cannot be found.
ensure_wasmtime_on_path() {
    if ! command -v wasmtime > /dev/null 2>&1; then
        if [ -n "${WASMTIME_HOME:-}" ] && [ -x "${WASMTIME_HOME}/bin/wasmtime" ]; then
            PATH="${WASMTIME_HOME}/bin:${PATH}"
            export PATH
        elif [ -n "${HOME:-}" ] && [ -x "${HOME}/.wasmtime/bin/wasmtime" ]; then
            PATH="${HOME}/.wasmtime/bin:${PATH}"
            export PATH
        fi
    fi
    require_host_tool \
        "wasmtime" \
        "${ERR_CODE_MISSING_WASMTIME}" \
        "${ERR_KIND_MISSING_WASMTIME}" \
        "'wasmtime' is required for --wasm benchmarks (checked PATH, WASMTIME_HOME/bin, and ~/.wasmtime/bin)."
}

# Resolves the canonical repository root directory from `$1` (`$0` script path) or `OLANG_BENCH_REPO_ROOT`.
#
# @arg $1 script_path (FilePathStr) - Path of `benchmarks/run_benchmarks.sh`.
# @stdout Canonical absolute repository root path.
# @return Returns `0` upon printing the resolved repository root.
resolve_repo_root() {
    _script_path="$1"
    if [ -n "${OLANG_BENCH_REPO_ROOT:-}" ]; then
        printf '%s\n' "${OLANG_BENCH_REPO_ROOT}"
        return 0
    fi
    _script_parent=$(dirname -- "${_script_path}")
    _script_dir=$(CDPATH='' cd -- "${_script_parent}" && pwd)
    CDPATH='' cd -- "${_script_dir}/.." && pwd
}

# Builds release-optimized `olang`, `olang-rt`, and `olang-test` artifacts for `$2` (`native` or `wasm`).
#
# @arg $1 cargo_bin (ExecutableStem) - Cargo binary name or path (`cargo`).
# @arg $2 bench_mode (BenchModeEnum) - Validated mode (`"native"` or `"wasm"`).
# @return Returns `0` when all release Cargo builds succeed.
# @error Exits with `ERR_KIND_BUILD_FAILED` (`13`) if any `cargo build` invocation fails.
build_benchmark_binaries() {
    _cargo_bin="$1"
    _bench_mode="$2"
    if [ "${_bench_mode}" = "wasm" ]; then
        printf '%s\n' "==> Building release-optimized olang, olang-test, and WASM libolang_rt.a runtimes..."
        if ! "${_cargo_bin}" build --release --locked -p olang-driver -p olang-test; then
            die_olang_error "${ERR_CODE_BUILD_FAILED}" "${ERR_KIND_BUILD_FAILED}" "cargo build failed for host olang-driver/olang-test"
        fi
        if ! "${_cargo_bin}" build --release --locked -p olang-rt --target wasm32-wasip1 --target wasm32-wasip1-threads; then
            die_olang_error "${ERR_CODE_BUILD_FAILED}" "${ERR_KIND_BUILD_FAILED}" "cargo build failed for WASM libolang_rt.a targets"
        fi
    else
        printf '%s\n' "==> Building release-optimized olang, libolang_rt.a, and olang-test..."
        if ! "${_cargo_bin}" build --release --locked -p olang-driver -p olang-rt -p olang-test; then
            die_olang_error "${ERR_CODE_BUILD_FAILED}" "${ERR_KIND_BUILD_FAILED}" "cargo build failed for native benchmark binaries"
        fi
    fi
}

# Executes `olang-test benchmark` to run workloads and update `BENCHMARKS.md`.
#
# @arg $1 cargo_bin (ExecutableStem) - Cargo binary name or path (`cargo`).
# @arg $2 repo_root (DirPathStr) - Resolved repository root directory.
# @arg $3 work_dir (DirPathStr) - Scratch benchmark working directory.
# @arg $@ forwarded_args (ArgList) - Remaining CLI flags forwarded after the first 3 positional args.
# @return Returns `0` when `olang-test benchmark` completes cleanly.
# @error Exits with `ERR_KIND_BENCH_FAILED` (`14`) if the benchmark suite fails.
run_benchmark_harness() {
    _h_cargo="$1"
    _h_root="$2"
    _h_work="$3"
    shift 3
    printf '%s\n' "==> Running benchmark suite and updating table in BENCHMARKS.md..."
    if ! "${_h_cargo}" run --release --locked --quiet -p olang-test -- benchmark \
        --suite-dir "${_h_root}/benchmarks/suite" \
        --markdown-out "${_h_root}/BENCHMARKS.md" \
        --work-dir "${_h_work}" \
        "$@"; then
        die_olang_error "${ERR_CODE_BENCH_FAILED}" "${ERR_KIND_BENCH_FAILED}" "olang-test benchmark execution failed"
    fi
}

# Orchestrates CLI validation, host tool checks, release builds, and benchmark execution.
#
# @arg $@ cli_args (ArgList) - Command-line flags supplied to `run_benchmarks.sh`.
# @return Returns `0` on full benchmark completion.
# @error Exits via `die_olang_error` on CLI, missing-tool, Cargo build, or benchmark failures.
main() {
    _bench_mode=$(detect_benchmark_mode "$@")
    require_host_tool \
        "ocamlopt.opt" \
        "${ERR_CODE_MISSING_OCAMLOPT}" \
        "${ERR_KIND_MISSING_OCAMLOPT}" \
        "'ocamlopt.opt' (OCaml 5.5.2) is required on PATH."
    require_host_tool \
        "hyperfine" \
        "${ERR_CODE_MISSING_HYPERFINE}" \
        "${ERR_KIND_MISSING_HYPERFINE}" \
        "'hyperfine' is required on PATH (e.g. 'cargo install hyperfine' or 'brew install hyperfine')."

    _repo_root=$(resolve_repo_root "$0")
    CDPATH='' cd -- "${_repo_root}"

    if [ "${_bench_mode}" = "wasm" ]; then
        ensure_wasmtime_on_path
        _work_dir="${_repo_root}/target/benchmarks-wasm-work"
    else
        _work_dir="${_repo_root}/target/benchmarks-work"
    fi

    _cargo_bin="${OLANG_CARGO_BIN:-cargo}"
    build_benchmark_binaries "${_cargo_bin}" "${_bench_mode}"
    run_benchmark_harness "${_cargo_bin}" "${_repo_root}" "${_work_dir}" "$@"
}

if [ "${OLANG_SH_SOURCE_ONLY:-0}" != "1" ]; then
    main "$@"
fi
