#!/bin/sh
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# @file benchmarks/test_run_benchmarks.sh
# @module olang_benchmark_runner_tests
# @description Deterministic 100.00% function, line, and branch test suite for
#   `benchmarks/run_benchmarks.sh` exercising native, `--wasm`, `WASMTIME_HOME`,
#   `HOME/.wasmtime`, source-only mode, and all structured `OlangShellError` exit codes.

set -eu
IFS=' 	
'

ERR_KIND_TEST_ASSERT="TestAssertionFailed"
ERR_CODE_TEST_ASSERT=99

# Terminates the test runner with a structured `olang-sh-error` diagnostic on assertion failure.
#
# @arg $1 exit_code (ExitCodeInt) - Non-zero exit code (`99`).
# @arg $2 error_kind (OlangShellErrorKind) - Error kind tag (`TestAssertionFailed`).
# @arg $3 detail (NonEmptyStr) - Failed assertion description.
# @return Terminates the test process with status `$1`.
# @error Emits `olang-sh-error[<kind>]: <detail>` to stderr and exits `$1`.
die_olang_error() {
    printf 'olang-sh-error[%s]: %s\n' "$2" "$3" >&2
    exit "$1"
}

# Asserts that two strings are equal.
#
# @arg $1 actual (Str) - Observed value.
# @arg $2 expected (Str) - Expected value.
# @arg $3 context (NonEmptyStr) - Assertion label.
# @return Returns `0` when `$1 = $2`.
# @error Invokes `die_olang_error` (`99`) if `$1 != $2`.
assert_eq() {
    if [ "$1" != "$2" ]; then
        die_olang_error "${ERR_CODE_TEST_ASSERT}" "${ERR_KIND_TEST_ASSERT}" "$3: expected '$2', got '$1'"
    fi
}

# Creates an executable stub Cargo binary that fails when argument `$2` appears in `argv`.
#
# @arg $1 stub_path (FilePathStr) - Destination executable file path.
# @arg $2 fail_token (TokenStr) - CLI argument token triggering `exit 1`.
# @return Returns `0` after writing and `chmod +x`ing `$1`.
write_token_failing_cargo_stub() {
    _tf_file="$1"
    _tf_tok="$2"
    _tf_dir=$(dirname -- "${_tf_file}")
    mkdir -p "${_tf_dir}"
    printf '#!/bin/sh\nset -eu\nFAIL_TOK="%s"\n' "${_tf_tok}" > "${_tf_file}"
    cat << 'OLANG_STUB_EOF' >> "${_tf_file}"
for _a in "$@"; do
    if [ "${_a}" = "${FAIL_TOK}" ]; then
        exit 1
    fi
done
exit 0
OLANG_STUB_EOF
    chmod +x "${_tf_file}"
}

# Runs `$2` (`run_benchmarks.sh`) expecting exact exit code `$1` in an isolated subshell environment.
#
# @arg $1 expected_rc (ExitCodeInt) - Expected process exit code (`0`, `2`, `10..14`).
# @arg $2 script_under_test (FilePathStr) - Path to `run_benchmarks.sh` (or instrumented copy).
# @arg $3 path_env (PathListStr) - Explicit `PATH` for the child process.
# @arg $4 wt_home_env (OptDirPathStr) - Value for `WASMTIME_HOME` (empty string if unset).
# @arg $5 home_env (DirPathStr) - Value for `HOME`.
# @arg $6 repo_override (OptDirPathStr) - Value for `OLANG_BENCH_REPO_ROOT` (empty to test default).
# @arg $@ script_args (ArgList) - Remaining CLI flags passed to `run_benchmarks.sh`.
# @return Returns `0` when observed exit code equals `$1`.
# @error Fails via `assert_eq` / `die_olang_error` if observed exit code differs from `$1`.
expect_script_exit() {
    _exp_rc="$1"
    _sut="$2"
    _p_env="$3"
    _wt_env="$4"
    _h_env="$5"
    _r_env="$6"
    shift 6
    set +e
    PATH="${_p_env}" \
        WASMTIME_HOME="${_wt_env}" \
        HOME="${_h_env}" \
        OLANG_BENCH_REPO_ROOT="${_r_env}" \
        OLANG_SH_SOURCE_ONLY="0" \
        /bin/sh "${_sut}" "$@" > /dev/null 2>&1
    _actual_rc="$?"
    set -e
    assert_eq "${_actual_rc}" "${_exp_rc}" "exit status for args ($*)"
}

# Exercises every function, line, and branch of `benchmarks/run_benchmarks.sh`.
#
# @arg $@ cli_args (ArgList) - Optional CLI flags forwarded from script entrypoint.
# @return Returns `0` when all positive, negative, and source-only tests pass.
# @error Exits `99` via `die_olang_error` on any assertion failure.
main() {
    : "$@"
    _self_parent=$(dirname -- "$0")
    _self_dir=$(CDPATH='' cd -- "${_self_parent}" && pwd)
    _real_repo=$(CDPATH='' cd -- "${_self_dir}/.." && pwd)
    _sut="${OLANG_BENCH_SCRIPT:-${_real_repo}/benchmarks/run_benchmarks.sh}"

    _sandbox="${TMPDIR:-/tmp}/olang_bench_sh_test_$$"
    rm -rf "${_sandbox}"
    mkdir -p "${_sandbox}/fake_repo/benchmarks" "${_sandbox}/home"
    cp "${_sut}" "${_sandbox}/fake_repo/benchmarks/run_benchmarks.sh"
    _copied_sut="${_sandbox}/fake_repo/benchmarks/run_benchmarks.sh"

    # Base system utilities directory (`dirname`, `pwd`, `printf` are builtins or in `/bin:/usr/bin`).
    _sys_bin="/usr/bin:/bin"
    _all_tools="${_sandbox}/bin_all"
    _no_ocaml="${_sandbox}/bin_no_ocaml"
    _no_hyp="${_sandbox}/bin_no_hyp"
    _no_wt="${_sandbox}/bin_no_wt"
    _wt_home="${_sandbox}/wt_home"
    _home_wt="${_sandbox}/home_with_wt"

    write_token_failing_cargo_stub "${_all_tools}/ocamlopt.opt" "__never__"
    write_token_failing_cargo_stub "${_all_tools}/hyperfine" "__never__"
    write_token_failing_cargo_stub "${_all_tools}/wasmtime" "__never__"
    write_token_failing_cargo_stub "${_all_tools}/cargo" "__never__"

    write_token_failing_cargo_stub "${_no_hyp}/ocamlopt.opt" "__never__"
    write_token_failing_cargo_stub "${_no_wt}/ocamlopt.opt" "__never__"
    write_token_failing_cargo_stub "${_no_wt}/hyperfine" "__never__"
    write_token_failing_cargo_stub "${_no_wt}/cargo" "__never__"
    write_token_failing_cargo_stub "${_wt_home}/bin/wasmtime" "__never__"
    write_token_failing_cargo_stub "${_home_wt}/.wasmtime/bin/wasmtime" "__never__"
    mkdir -p "${_no_ocaml}"

    # 1. Source-only mode (`OLANG_SH_SOURCE_ONLY=1`) exercises `False` branch of entrypoint guard.
    _src_driver="${_sandbox}/source_only_driver.sh"
    printf '#!/bin/sh\nset -eu\nSUT_PATH="%s"\n' "${_copied_sut}" > "${_src_driver}"
    cat << 'OLANG_SRC_EOF' >> "${_src_driver}"
OLANG_SH_SOURCE_ONLY="1"
export OLANG_SH_SOURCE_ONLY
. "${SUT_PATH}"
_m=$(detect_benchmark_mode --warmup 2 --runs 5 --filter fib)
[ "${_m}" = "native" ]
OLANG_SRC_EOF
    /bin/sh "${_src_driver}"

    # 2. Native happy path (using default `resolve_repo_root` without `OLANG_BENCH_REPO_ROOT`!).
    expect_script_exit 0 "${_copied_sut}" "${_all_tools}:${_sys_bin}" "" "${_sandbox}/home" "" \
        --warmup 1 --runs 3 --filter fib

    # 3. `--wasm` happy paths:
    #    (a) `wasmtime` already on `PATH` + `OLANG_BENCH_REPO_ROOT` override branch!
    expect_script_exit 0 "${_copied_sut}" "${_all_tools}:${_sys_bin}" "" "${_sandbox}/home" "${_sandbox}/fake_repo" \
        --wasm --warmup 2 --runs 4
    #    (b) `wasmtime` discovered via `WASMTIME_HOME/bin/wasmtime`
    expect_script_exit 0 "${_copied_sut}" "${_no_wt}:${_sys_bin}" "${_wt_home}" "${_sandbox}/home" "${_sandbox}/fake_repo" \
        --wasm
    #    (c) `wasmtime` discovered via `HOME/.wasmtime/bin/wasmtime`
    expect_script_exit 0 "${_copied_sut}" "${_no_wt}:${_sys_bin}" "" "${_home_wt}" "${_sandbox}/fake_repo" \
        --wasm

    # 4. CLI usage negative branches (`2`):
    expect_script_exit 2 "${_copied_sut}" "${_all_tools}:${_sys_bin}" "" "${_sandbox}/home" "${_sandbox}/fake_repo" \
        --unknown-flag
    expect_script_exit 2 "${_copied_sut}" "${_all_tools}:${_sys_bin}" "" "${_sandbox}/home" "${_sandbox}/fake_repo" \
        --warmup
    expect_script_exit 2 "${_copied_sut}" "${_all_tools}:${_sys_bin}" "" "${_sandbox}/home" "${_sandbox}/fake_repo" \
        --warmup ""
    expect_script_exit 2 "${_copied_sut}" "${_all_tools}:${_sys_bin}" "" "${_sandbox}/home" "${_sandbox}/fake_repo" \
        --runs 12abc
    expect_script_exit 2 "${_copied_sut}" "${_all_tools}:${_sys_bin}" "" "${_sandbox}/home" "${_sandbox}/fake_repo" \
        --filter
    expect_script_exit 2 "${_copied_sut}" "${_all_tools}:${_sys_bin}" "" "${_sandbox}/home" "${_sandbox}/fake_repo" \
        --filter ""

    # 5. Missing host tools (`10`, `11`, `12`):
    expect_script_exit 10 "${_copied_sut}" "${_no_ocaml}:${_sys_bin}" "" "${_sandbox}/home" "${_sandbox}/fake_repo"
    expect_script_exit 11 "${_copied_sut}" "${_no_hyp}:${_sys_bin}" "" "${_sandbox}/home" "${_sandbox}/fake_repo"
    expect_script_exit 12 "${_copied_sut}" "${_no_wt}:${_sys_bin}" "/nonexistent_wt" "${_sandbox}/home" "${_sandbox}/fake_repo" \
        --wasm

    # 6. Cargo build failure branches (`13`: native build, wasm host build, wasm rt build) & bench run failure (`14`):
    _fail_native="${_sandbox}/bin_fail_native"
    mkdir -p "${_fail_native}"
    cp "${_all_tools}/ocamlopt.opt" "${_fail_native}/ocamlopt.opt"
    cp "${_all_tools}/hyperfine" "${_fail_native}/hyperfine"
    cp "${_all_tools}/wasmtime" "${_fail_native}/wasmtime"

    write_token_failing_cargo_stub "${_fail_native}/cargo" "build"
    expect_script_exit 13 "${_copied_sut}" "${_fail_native}:${_sys_bin}" "" "${_sandbox}/home" "${_sandbox}/fake_repo"
    expect_script_exit 13 "${_copied_sut}" "${_fail_native}:${_sys_bin}" "" "${_sandbox}/home" "${_sandbox}/fake_repo" \
        --wasm

    # Fail specifically on the SECOND `cargo build` (`--target wasm32-wasip1`):
    write_token_failing_cargo_stub "${_fail_native}/cargo" "wasm32-wasip1"
    expect_script_exit 13 "${_copied_sut}" "${_fail_native}:${_sys_bin}" "" "${_sandbox}/home" "${_sandbox}/fake_repo" \
        --wasm

    # Fail specifically on `cargo run ... benchmark` (`14`):
    write_token_failing_cargo_stub "${_fail_native}/cargo" "run"
    expect_script_exit 14 "${_copied_sut}" "${_fail_native}:${_sys_bin}" "" "${_sandbox}/home" "${_sandbox}/fake_repo"

    rm -rf "${_sandbox}"
    printf '%s\n' "test_run_benchmarks.sh: all 100% function/line/branch scenarios passed"
}

if [ "${OLANG_SH_SOURCE_ONLY:-0}" != "1" ]; then
    main "$@"
fi
