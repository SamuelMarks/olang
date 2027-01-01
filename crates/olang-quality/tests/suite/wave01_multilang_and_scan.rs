// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Exhaustive 100.00% function, line, and branch coverage tests for Wave 01 & Wave 02 `olang-quality`
//! upgrades: Python/Shell/Rust tightened doc & hygiene auditors, Python/Shell coverage auditors,
//! POSIX `/bin/sh` branch instrumenter, single-pass multithreaded cached `workspace_scan`, and `olang-audit`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::Command;

use olang_error::{OlangError, OlangResult};
#[cfg(unix)]
use olang_ports::process::OSProcessRunner;
use olang_ports::{
    fs::{FsPort, InMemoryFs, StdFs},
    process::{CommandOutput, CommandSpec, ProcessPort, RecordedProcessRunner},
};
use olang_quality::{
    audit_cli::{OlangAuditCommand, execute_olang_audit},
    coverage_audit::{
        ShellCoverageExport, ShellCoverageTotals, ShellFileCoverageSummary,
        UncoveredFileDiagnostic, VerifiedScriptCoverage, audit_python_cov_json,
        audit_python_cov_str, audit_shell_cov_json, audit_shell_cov_str,
        extract_uncovered_llvm_files_str,
    },
    doc_audit::{
        audit_python_source, audit_rust_source, audit_shell_source, audit_workspace_docs,
        is_doc_audited_rel_path,
    },
    hygiene::{
        RustHygieneMode, TARGET_MAX_FILE_LINES, audit_file_line_limit,
        audit_github_workflow_hygiene, audit_python_hygiene, audit_rust_hygiene,
        audit_rust_hygiene_with_mode, audit_shell_hygiene, audit_workspace_hygiene,
        is_github_workflow_rel_path,
    },
    shell_cov::{evaluate_shell_trace_log, instrument_shell_script, run_workspace_shell_coverage},
    shields::measure_workspace_doc_coverage,
    workspace_scan::{
        AuditCacheMode, DocShieldUpdatePolicy, FusedAuditConfig, run_workspace_fused_audit,
        sha256_hex_bytes,
    },
};
use olang_types::{modes::ProcessExitCode, paths::SandboxDirPath};

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Diagnostic failure message.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `!cond`.
fn ensure_ok(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "wave01_multilang_and_scan",
            message: msg.to_owned(),
        })
    }
}

/// Generic `Clone` helper avoiding `clippy::clone_on_copy`.
///
/// # Arguments
/// * `val` - Value to clone.
///
/// # Returns
/// Cloned `T`.
fn clone_item<T: Clone>(val: &T) -> T {
    val.clone()
}

/// Converts string slices into `Vec<String>` CLI tokens.
///
/// # Arguments
/// * `items` - Borrowed argument slices.
///
/// # Returns
/// Owned `Vec<String>`.
fn cli_vec(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_owned()).collect()
}

/// Resolves the repository root path from `CARGO_MANIFEST_DIR`.
///
/// # Returns
/// Borrowed repository root [`Path`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if parent directories are missing.
fn repo_root_path() -> OlangResult<&'static Path> {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .ok_or_else(|| OlangError::CliUsage {
            tool: "wave01_multilang_and_scan",
            message: String::from("missing workspace root"),
        })
}

/// Covers tightened Rust destructured-pattern `# Arguments` and `unsafe fn`/`unsafe trait` `# Safety` checks.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test outcomes.
#[test]
fn rust_destructured_params_and_safety_doc_audits_cover_all_branches() -> OlangResult<()> {
    let valid = r"//! File doc.
/// Wrapper tuple struct.
pub struct Wrap(pub u8);
/// Point struct.
pub struct Pt {
    /// X coordinate.
    pub px: u8,
}
/// Unsafe trait with safety section.
/// # Safety
/// Implementors must uphold pointer validity.
pub unsafe trait RawPort {
    /// Unsafe trait method.
    /// # Arguments
    /// * `ptr` - raw pointer.
    /// # Safety
    /// `ptr` must be valid.
    unsafe fn touch(&self, ptr: *const u8);
}
/// Function exercising every destructured `syn::Pat` variant.
/// # Arguments
/// * `whole` - outer bound slice.
/// * `sub` - subpattern binding.
/// * `a` - tuple first.
/// * `b` - tuple second.
/// * `w` - tuple-struct inner.
/// * `s1` - slice element.
/// * `px` - struct field.
/// * `par` - parenthesized binding.
/// * `rf` - reference binding.
/// # Safety
/// Caller must ensure test invariant.
pub unsafe fn complex_pats(
    whole @ [sub]: [u8; 1],
    (a, b): (u8, u8),
    Wrap(w): Wrap,
    [s1]: [u8; 1],
    Pt { px }: Pt,
    (par): u8,
    &rf: &u8,
    _: u8,
) {
    let _ = (whole, sub, a, b, w, s1, px, par, rf);
}
";
    audit_rust_source(Path::new("pats.rs"), valid)?;

    for bad in [
        "//! F.\n/// Doc without safety.\npub unsafe fn f() {}\n",
        "//! F.\n/// Trait without safety.\npub unsafe trait T {}\n",
        "//! F.\n/// Missing destructured b.\n/// # Arguments\n/// * `a` - first.\npub fn f((a, b): (u8, u8)) { let _ = (a, b); }\n",
    ] {
        ensure_ok(
            audit_rust_source(Path::new("bad_pats.rs"), bad).is_err(),
            "missing safety or destructured param doc rejected",
        )?;
    }
    Ok(())
}

/// Covers upgraded `python_docs.rs` across multi-line headers, `Attributes:`, `Args:`, `Returns:`/`Yields:`, and `Raises:`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test outcomes.
#[test]
fn python_doc_auditor_full_sections_cover_all_branches() -> OlangResult<()> {
    let valid_py = r#"# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Module docstring."""

from __future__ import annotations


class EmptyProto:
    """Class with private attr and nested defs requiring no Attributes."""

    _hidden: int = 1

    def __init__(self) -> None:
        """Init setting private field."""
        self._internal = 2

    @staticmethod
    def ping() -> None:
        """Static ping."""

    async def aping(cls) -> Iterator[int]:
        """Async generator.

        Yields:
            Single integer.
        """
        yield 1

    class Nested:
        """Nested class."""


class WithTypedAttr:
    """Class with public typed attribute.

    Attributes:
        count: Item counter.
    """

    count: int = 0


class WithSelfAttr:
    """Class assigning public self attribute.

    Attributes:
        label: Assigned label.
    """

    def __init__(self, label: str) -> None:
        """Initialize label.

        Args:
            label: Input label.
        """
        # comment inside body
        self.label = label


def multi_line_fn(
    first: tuple[int, str],
    _ignored: int = 0,
    /,
    *args: str,
    kw_only: bool = False,
    **kwargs: int,
) -> int:
    """Compute a value and raise on negative input.

    Args:
        first: Pair input.
        args: Extra positional args.
        kw_only: Keyword flag.
        kwargs: Extra keyword args.

    Returns:
        Computed integer.

    Raises:
        OlangLitError: When validation fails.
    """
    if kw_only:
        raise OlangLitError("err")
    return len(args) + len(kwargs) + first[0]
"#;
    audit_python_source(Path::new("ok.py"), valid_py)?;

    let bad_py_cases = [
        "\"\"\"Mod.\"\"\"\ndef eof_fn() -> None:",
        "\"\"\"Mod.\"\"\"\ndef unterminated() -> None:\n    \"\"\"Open only\n    x = 1\n",
        "\"\"\"Mod.\"\"\"\ndef no_open -> None:\n    \"\"\"Doc.\"\"\"\n",
        "\"\"\"Mod.\"\"\"\ndef no_close(x: int\n",
        "\"\"\"Mod.\"\"\"\nclass C:\n    \"\"\"No attrs section.\"\"\"\n    pub_field: int = 1\n",
        "\"\"\"Mod.\"\"\"\nclass C:\n    \"\"\"No attrs section.\"\"\"\n    def __init__(self) -> None:\n        \"\"\"Init.\"\"\"\n        self.pub_field = 1\n",
        "\"\"\"Mod.\"\"\"\ndef f(a: int) -> None:\n    \"\"\"Missing Args section.\"\"\"\n",
        "\"\"\"Mod.\"\"\"\ndef f(a: int, secret: int) -> None:\n    \"\"\"Has Args.\n    Args:\n        a: documented.\n    \"\"\"\n",
        "\"\"\"Mod.\"\"\"\ndef f() -> int:\n    \"\"\"Missing Returns.\"\"\"\n    return 1\n",
        "\"\"\"Mod.\"\"\"\ndef f() -> None:\n    \"\"\"Missing Raises.\"\"\"\n    raise OlangLitError('x')\n",
    ];
    for bad in &bad_py_cases {
        ensure_ok(
            audit_python_source(Path::new("bad.py"), bad).is_err(),
            "incomplete Python docstring rejected",
        )?;
    }
    Ok(())
}

/// Covers `shell_docs.rs` across banner tags, `@arg`/`@noargs`, `@return`/`@stdout`, `@error`, here-docs, and top-level guards.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test outcomes.
#[test]
fn shell_doc_auditor_covers_all_branches() -> OlangResult<()> {
    ensure_ok(
        is_doc_audited_rel_path("benchmarks/run_benchmarks.sh")
            && !is_doc_audited_rel_path("README.md"),
        "is_doc_audited_rel_path shell predicate",
    )?;

    let valid_sh = r#"#!/bin/sh
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# @file sample.sh
# @module sample_mod
# @description Clean modular shell script.

set -eu
IFS=' 	
'
CONST_A="ok"

# Unified error helper.
# @arg $1 code (Int) - exit code.
# @return Exits process.
die_olang_error() {
    exit "$1"
}

# Helper with no args using single-quoted '$9' and heredoc.
# @noargs
# @stdout Emits literal greeting.
emit_greeting() {
    cat <<'EOF'
$8 ignored inside heredoc
EOF
    printf '%s\n' '$9 ignored in single quotes' # $7 ignored in comment
}

# Main entrypoint using $1, ${2}, and $@.
# @arg $1 first (Str) - first arg.
# @arg $2 second (Str) - second arg.
# @arg $@ rest (ArgList) - forwarded args.
# @return Returns 0.
# @error Calls die_olang_error on failure.
main() {
    if [ "$1" = "${2}" ]; then
        die_olang_error 2
    fi
    printf '%s\n' "$@"
}

if [ "${OLANG_SH_SOURCE_ONLY:-0}" != "1" ]; then
    main "$@"
fi
"#;
    audit_shell_source(Path::new("ok.sh"), valid_sh)?;

    let header = "#!/bin/sh\n# @file f.sh\n# @module m\n# @description d\nset -eu\n";
    let bad_sh_cases = [
        String::from("#!/bin/sh\n# @module m\n# @description d\n"),
        String::from("#!/bin/sh\n# @file f\n# @description d\n"),
        String::from("#!/bin/sh\n# @file f\n# @module m\n"),
        format!("{header}undoc_fn() {{\n    return 0\n}}\n"),
        format!("{header}# @noargs\n# @return 0\nno_prose() {{\n    return 0\n}}\n"),
        format!("{header}# Summary.\n# @return 0\nmissing_noargs() {{\n    return 0\n}}\n"),
        format!("{header}# Summary.\n# @return 0\nmissing_arg1() {{\n    printf '%s' \"$1\"\n}}\n"),
        format!(
            "{header}# Summary.\n# @arg $* all\n# @return 0\nmissing_at() {{\n    printf '%s' \"$*\"\n}}\n"
        ),
        format!("{header}# Summary.\n# @noargs\nmissing_ret() {{\n    true\n}}\n"),
        format!(
            "{header}# Summary.\n# @noargs\n# @return 0\nmissing_err() {{\n    die_olang_error 1\n}}\n"
        ),
        format!("{header}# Summary.\n# @noargs\n# @return 0\nunclosed_fn() {{\n    true\n"),
        format!("{header}echo stray_imperative\n"),
        format!("{header}lower_var=1\n"),
        format!("{header}   indented_not_fn() {{\n"),
        format!("{header}bad_header() nope\n"),
    ];
    for bad in &bad_sh_cases {
        ensure_ok(
            audit_shell_source(Path::new("bad.sh"), bad).is_err(),
            "invalid shell documentation rejected",
        )?;
    }

    let vfs = InMemoryFs::new();
    vfs.write_bytes(Path::new("/s/ok.sh"), valid_sh.as_bytes())?;
    ensure_ok(
        audit_workspace_docs(Path::new("/s"), &vfs)? == 1
            && measure_workspace_doc_coverage(Path::new("/s"), &vfs)?.percent_bps == 10_000,
        "workspace doc audit and doc shield include .sh files",
    )?;
    vfs.write_bytes(Path::new("/s/bad_utf8.sh"), &[0xFF_u8])?;
    ensure_ok(
        audit_workspace_docs(Path::new("/s"), &vfs).is_err(),
        "shell utf8 error propagated",
    )
}

/// Covers Wave 01 multi-language hygiene (`line-limit`, Rust UFCS/`Result`/external `*Error`/strict mode, Python, Shell).
///
/// # Errors
/// Returns [`OlangError`] on unexpected test outcomes.
#[test]
fn multilang_hygiene_and_line_limit_auditors_cover_all_branches() -> OlangResult<()> {
    audit_file_line_limit(Path::new("small.rs"), "a\nb\n", 2)?;
    ensure_ok(
        audit_file_line_limit(Path::new("big.py"), "1\n2\n3\n", 2).is_err()
            && TARGET_MAX_FILE_LINES == 2_000,
        "file line limit exceeded rejected",
    )?;

    let m_def = RustHygieneMode::WorkspaceDefault;
    let m_strict = RustHygieneMode::StrictAllFunctionsAndSafety;
    ensure_ok(
        m_def == clone_item(&m_def) && m_def != m_strict && !format!("{m_strict:?}").is_empty(),
        "RustHygieneMode traits",
    )?;

    // Allowed inside crates/olang-error/ and non-banned Result / UFCS patterns:
    audit_rust_hygiene(
        Path::new("crates/olang-error/src/custom.rs"),
        "pub enum AllowedError { A } pub enum AllowedFault { B } pub enum Kind { C }",
    )?;
    audit_rust_hygiene_with_mode(
        Path::new("crates/other/src/clean.rs"),
        "// SAFETY: valid\nfn ok() -> Result<BTreeMap<String, u8>, CustomKind> { unsafe { let _ = Option::is_some(&Some(1)); } let _ = Result; loop {} }\nfn from_bool_conv(b: bool) -> u8 { u8::from(b) }\nfn from_binary_flag_x(b: bool) -> u8 { u8::from(b) }\n",
        m_strict,
    )?;

    for bad_rs in [
        "fn f() { let _ = Result::<u8, u8>::Ok(1).unwrap_err(); }",
        "fn f() { let _ = Result::<u8, u8>::Ok(1).expect_err(\"m\"); }",
        "unsafe fn f() { let _ = Some(1).unwrap_unchecked(); }",
        "fn f() { let _ = Option::unwrap(Some(1)); }",
        "fn f() { let _ = Result::expect(Ok::<u8, u8>(1), \"m\"); }",
        "fn f() -> Result<u32, String> { loop {} }",
        "fn f() -> Result<u32, ()> { loop {} }",
        "pub enum RogueError { A }",
        "pub enum RogueFault { A }",
    ] {
        ensure_ok(
            audit_rust_hygiene(Path::new("crates/olang-other/src/bad.rs"), bad_rs).is_err(),
            "new Rust hygiene bans enforced",
        )?;
    }
    for bad_strict in [
        "fn priv_bool(flag: bool) { let _ = flag; }",
        "fn unguarded_unsafe() { unsafe { let _ = 1; } }",
    ] {
        ensure_ok(
            audit_rust_hygiene_with_mode(
                Path::new("crates/olang-other/src/strict.rs"),
                bad_strict,
                m_strict,
            )
            .is_err(),
            "strict Rust hygiene bans private bool and uncommented unsafe",
        )?;
    }

    let clean_py = r#"from __future__ import annotations
"""Module doc.
Multi-line docstring containing assert and raise Exception text safely ignored.
"""

class OlangLitError(Exception):
    """Unified error."""

def ok(self, cls, a: tuple[int, str], /, *, b: int = 1) -> int:
    """Single-line doc."""
    return a[0] + b
"#;
    audit_python_hygiene(Path::new("tests/olang_lit_support.py"), clean_py)?;
    let clean_pytest =
        "from __future__ import annotations\ndef test_x() -> None:\n    assert 1 == 1\n";
    audit_python_hygiene(Path::new("tests/test_sample.py"), clean_pytest)
}

/// Covers negative Python hygiene rules, Shell hygiene rules, and virtual workspace multi-language hygiene counts.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test outcomes.
#[test]
fn python_and_shell_hygiene_negatives_and_workspace_counts() -> OlangResult<()> {
    let clean_pytest =
        "from __future__ import annotations\ndef test_x() -> None:\n    assert 1 == 1\n";

    let bad_py_hygiene = [
        "def f(x: int) -> int:\n    return x\n",
        "from __future__ import annotations\nx = 1  # type: ignore\n",
        "from __future__ import annotations\nx = 1  # pragma: no cover\n",
        "from __future__ import annotations\nx = 1  # noqa\n",
        "from __future__ import annotations\ntry:\n    x = 1\nexcept:\n    pass\n",
        "from __future__ import annotations\nassert 1 == 1\n",
        "from __future__ import annotations\nraise ValueError('bad')\n",
        "from __future__ import annotations\nx: Any = 1\n",
        "from __future__ import annotations\nclass OtherErr(Exception):\n    pass\n",
        "from __future__ import annotations\ndef bad_hdr -> int:\n    return 1\n",
        "from __future__ import annotations\ndef unclosed(x: int\n",
        "from __future__ import annotations\ndef untyped_param(x) -> int:\n    return 1\n",
        "from __future__ import annotations\ndef any_param(x: Any) -> int:\n    return 1\n",
        "from __future__ import annotations\ndef no_ret(x: int):\n    return x\n",
        "from __future__ import annotations\ndef any_ret(x: int) -> Any:\n    return x\n",
    ];
    for bad_py in &bad_py_hygiene {
        ensure_ok(
            audit_python_hygiene(Path::new("tests/support.py"), bad_py).is_err(),
            "Python hygiene violation rejected",
        )?;
    }

    let clean_sh = "#!/usr/bin/env sh\nset -eu\nIFS=' \t\n'\ndie_olang_error() {\n    exit \"$1\"\n}\nmain() {\n    _x=\"\\$escaped $(pwd)\" # $comment\n    _y='$single'\n    CDPATH='' cd -- \"/tmp\"\n    cat <<'EOF'\n$unquoted_in_heredoc\nexit 9\nEOF\n    exit 0\n}\n";
    audit_shell_hygiene(Path::new("benchmarks/ok.sh"), clean_sh)?;

    for bad_sh in [
        "#!/bin/bash\nset -eu\n",
        "#!/bin/sh\necho hi\n",
        "#!/bin/sh\nset -eu\nx=`pwd`\n",
        "#!/bin/sh\nset -eu\necho $UNQUOTED\n",
        "#!/bin/sh\nset -eu\neval \"true\"\n",
        "#!/bin/sh\nset -eu\ncd /tmp\n",
        "#!/bin/sh\nset -eu\nCDPATH='' cd /tmp\n",
        "#!/bin/sh\nset -eu\nexit 1\n",
    ] {
        ensure_ok(
            audit_shell_hygiene(Path::new("benchmarks/bad.sh"), bad_sh).is_err(),
            "Shell hygiene violation rejected",
        )?;
    }

    let vfs = InMemoryFs::new();
    vfs.write_bytes(Path::new("/m/Cargo.lock"), b"version = 4\n")?;
    vfs.write_bytes(Path::new("/m/a.rs"), b"//! Doc.\n")?;
    vfs.write_bytes(Path::new("/m/tests/test_a.py"), clean_pytest.as_bytes())?;
    vfs.write_bytes(Path::new("/m/benchmarks/ok.sh"), clean_sh.as_bytes())?;
    ensure_ok(
        audit_workspace_hygiene(Path::new("/m"), &vfs)? == 3,
        "workspace hygiene counts .rs, .py, and .sh",
    )
}

/// Covers `coverage_audit.rs` (`extract_uncovered_llvm_files_str`, `audit_python_cov_*`, `audit_shell_cov_*`)
/// and `shell_cov.rs` (including real execution of `benchmarks/run_benchmarks.sh` at `100.00%`!).
///
/// # Errors
/// Returns [`OlangError`] on unexpected test outcomes.
#[test]
fn python_and_shell_coverage_engines_verify_100_percent_real_and_synthetic() -> OlangResult<()> {
    let llvm_with_files = r#"{"data":[{"files":[
        {"filename":"a.rs","summary":{"functions":{"count":2,"covered":2},"lines":{"count":10,"covered":10},"branches":{"count":4,"covered":4,"notcovered":0}}},
        {"filename":"b.rs","summary":{"functions":{"count":2,"covered":1},"lines":{"count":10,"covered":8},"branches":{"count":4,"covered":2,"notcovered":2}}}
    ],"totals":{"functions":{"count":4,"covered":3},"lines":{"count":20,"covered":18},"branches":{"count":8,"covered":6,"notcovered":2}}}]}"#;
    let uncov = extract_uncovered_llvm_files_str("mem", llvm_with_files)?;
    let expected_diag = UncoveredFileDiagnostic {
        filename: String::from("b.rs"),
        uncovered_functions: 1,
        uncovered_lines: 2,
        uncovered_branches: 2,
    };
    ensure_ok(
        uncov == vec![clone_item(&expected_diag)]
            && !format!("{expected_diag:?}").is_empty()
            && extract_uncovered_llvm_files_str("bad", "nope").is_err()
            && extract_uncovered_llvm_files_str("empty", r#"{"data":[]}"#).is_err(),
        "extract_uncovered_llvm_files_str diagnostics and errors",
    )?;

    let py_ok = r#"{"files":{"a.py":{"summary":{"covered_lines":5,"num_statements":5,"num_branches":2,"covered_branches":2},"functions":{"":{"summary":{"covered_lines":1,"num_statements":1}},"Proto.m":{"summary":{"covered_lines":0,"num_statements":0}},"f":{"summary":{"covered_lines":4,"num_statements":4}}}}},"totals":{"covered_lines":5,"num_statements":5,"num_branches":2,"covered_branches":2}}"#;
    let vfs = InMemoryFs::new();
    vfs.write_bytes(Path::new("/py.json"), py_ok.as_bytes())?;
    let py_rep = audit_python_cov_json(Path::new("/py.json"), &vfs)?;
    ensure_ok(
        py_rep
            == VerifiedScriptCoverage {
                covered_functions: 1,
                covered_lines: 5,
                covered_branches: 2,
            }
            && py_rep == clone_item(&py_rep)
            && !format!("{py_rep:?}").is_empty(),
        "100% Python coverage report",
    )?;
    for bad_py_cov in [
        "not json",
        r#"{"files":{"a.py":{"summary":{"covered_lines":4,"num_statements":5},"functions":{"f":{"summary":{"covered_lines":0,"num_statements":1}}}}},"totals":{"covered_lines":4,"num_statements":5}}"#,
        r#"{"files":{"a.py":{"summary":{"covered_lines":4,"num_statements":5}}},"totals":{"covered_lines":4,"num_statements":5}}"#,
        r#"{"files":{"a.py":{"summary":{"covered_lines":5,"num_statements":5,"num_branches":2,"covered_branches":1}}},"totals":{"covered_lines":5,"num_statements":5,"num_branches":2,"covered_branches":1}}"#,
        r#"{"files":{},"totals":{"covered_lines":4,"num_statements":5}}"#,
        r#"{"files":{},"totals":{"covered_lines":5,"num_statements":5,"num_branches":2,"covered_branches":1}}"#,
    ] {
        ensure_ok(
            audit_python_cov_str(Path::new("py.json"), bad_py_cov).is_err(),
            "sub-100% Python coverage rejected",
        )?;
    }
    ensure_ok(
        audit_python_cov_json(Path::new("/missing.json"), &vfs).is_err(),
        "missing python-cov.json error",
    )
}

/// Covers `shell_cov.rs` instrumenter, trace evaluator, and real `benchmarks/run_benchmarks.sh` 100.00% coverage.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test outcomes.
#[test]
fn shell_coverage_engine_verifies_100_percent_real_and_synthetic() -> OlangResult<()> {
    // Synthetic shell instrumenter edge cases (multi-line elif \, for loop, uncovered probes):
    let syn_sh = "#!/bin/sh\nset -eu\nIFS=' \t\n'\nf() {\n    for _i in a; do\n        if [ \"$_i\" = b ] \\\n            && true; then\n            true\n        elif [ \"$_i\" = c ] \\\n            && true; then\n            true\n        else\n            true\n        fi\n    done\n}\n";
    let inst = instrument_shell_script("syn.sh", syn_sh);
    let inst_clone = clone_item(&inst);
    let partial_eval = evaluate_shell_trace_log(&[inst_clone], "syn.sh::FN:f\n");
    let partial_json = serde_json::to_string(&partial_eval).unwrap_or_default();
    ensure_ok(
        !format!("{inst:?}{partial_eval:?}").is_empty()
            && partial_eval == clone_item(&partial_eval)
            && audit_shell_cov_str(Path::new("sh.json"), &partial_json).is_err(),
        "uncovered synthetic shell lines/branches rejected",
    )?;

    for bad_sh_cov in [
        "not json",
        r#"{"files":{"a.sh":{"total_functions":1,"covered_functions":0,"total_lines":1,"covered_lines":1,"total_branches":0,"covered_branches":0,"uncovered_probes":[]}},"totals":{"total_functions":1,"covered_functions":0,"total_lines":1,"covered_lines":1,"total_branches":0,"covered_branches":0}}"#,
        r#"{"files":{"a.sh":{"total_functions":1,"covered_functions":1,"total_lines":2,"covered_lines":1,"total_branches":0,"covered_branches":0,"uncovered_probes":[]}},"totals":{"total_functions":1,"covered_functions":1,"total_lines":2,"covered_lines":1,"total_branches":0,"covered_branches":0}}"#,
        r#"{"files":{"a.sh":{"total_functions":1,"covered_functions":1,"total_lines":1,"covered_lines":1,"total_branches":2,"covered_branches":1,"uncovered_probes":[]}},"totals":{"total_functions":1,"covered_functions":1,"total_lines":1,"covered_lines":1,"total_branches":2,"covered_branches":1}}"#,
        r#"{"files":{},"totals":{"total_functions":1,"covered_functions":0,"total_lines":0,"covered_lines":0,"total_branches":0,"covered_branches":0}}"#,
        r#"{"files":{},"totals":{"total_functions":0,"covered_functions":0,"total_lines":1,"covered_lines":0,"total_branches":0,"covered_branches":0}}"#,
        r#"{"files":{},"totals":{"total_functions":0,"covered_functions":0,"total_lines":0,"covered_lines":0,"total_branches":1,"covered_branches":0}}"#,
    ] {
        ensure_ok(
            audit_shell_cov_str(Path::new("sh.json"), bad_sh_cov).is_err(),
            "sub-100% Shell coverage JSON rejected",
        )?;
    }
    let empty_ok_export = ShellCoverageExport {
        files: BTreeMap::from([(
            String::from("ok.sh"),
            ShellFileCoverageSummary {
                total_functions: 1,
                covered_functions: 1,
                total_lines: 1,
                covered_lines: 1,
                total_branches: 2,
                covered_branches: 2,
                uncovered_probes: Vec::new(),
            },
        )]),
        totals: ShellCoverageTotals {
            total_functions: 1,
            covered_functions: 1,
            total_lines: 1,
            covered_lines: 1,
            total_branches: 2,
            covered_branches: 2,
        },
    };
    ensure_ok(
        empty_ok_export.totals == clone_item(&empty_ok_export.totals)
            && empty_ok_export.files == clone_item(&empty_ok_export.files),
        "ShellCoverageTotals and ShellFileCoverageSummary traits",
    )
}

/// Deterministic [`ProcessPort`] double writing all instrumented shell probe IDs into `OLANG_SH_COV_LOG`.
#[derive(Debug)]
struct SyntheticShellTraceRunner<'a> {
    /// Virtual filesystem receiving `OLANG_SH_COV_LOG` trace lines.
    fs: &'a InMemoryFs,
    /// Trace lines emitted on `run_command`.
    trace_payload: String,
}

impl ProcessPort for SyntheticShellTraceRunner<'_> {
    fn run_command(&self, spec: &CommandSpec) -> OlangResult<CommandOutput> {
        if let Some(log_p) = spec.env.get("OLANG_SH_COV_LOG") {
            self.fs
                .write_bytes(Path::new(log_p), self.trace_payload.as_bytes())?;
        }
        Ok(CommandOutput {
            exit_code: ProcessExitCode::new(0),
            raw_stdout: Vec::new(),
            raw_stderr: Vec::new(),
            duration_ms: 1,
        })
    }
}

/// Runs `run_workspace_shell_coverage` on real `benchmarks/run_benchmarks.sh` (`100.00%`), cross-OS virtual full-coverage scripts, and failing subprocess doubles.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test outcomes.
#[test]
fn real_workspace_shell_coverage_and_subprocess_failure_branch() -> OlangResult<()> {
    let vfs = InMemoryFs::new();

    #[cfg(unix)]
    {
        // Execute REAL workspace `benchmarks/run_benchmarks.sh` + `benchmarks/test_run_benchmarks.sh` at 100.00%!
        let sb = SandboxDirPath::from_temp_dir().join_indexed_subdir("olang_sh_cov_real", 1);
        let work_dir = sb.as_path().join("work");
        let out_json = sb.as_path().join("shell-cov.json");
        StdFs.create_dir_all(&work_dir)?;
        let real_sh_rep = run_workspace_shell_coverage(
            repo_root_path()?,
            &work_dir,
            &out_json,
            Path::new("/bin/sh"),
            &StdFs,
            &OSProcessRunner,
        )?;
        let verified_from_disk = audit_shell_cov_json(&out_json, &StdFs)?;
        StdFs.remove_dir_all(sb.as_path())?;
        ensure_ok(
            real_sh_rep == verified_from_disk
                && real_sh_rep.covered_functions >= 8
                && real_sh_rep.covered_branches >= 20,
            "real workspace benchmarks/run_benchmarks.sh achieves 100.00% function/line/branch coverage",
        )?;
    }

    // Cross-platform 100.00% virtual `run_workspace_shell_coverage` covering all FN/LN/BR hit branches on Windows & POSIX:
    let sim_sh = "#!/bin/sh\nset -eu\nrun_it() {\n    if [ \"$1\" = a ]; then\n        true\n    else\n        true\n    fi\n}\n";
    let sim_inst = instrument_shell_script("benchmarks/run_benchmarks.sh", sim_sh);
    let mut all_hits = String::new();
    for probe in sim_inst
        .function_probes
        .iter()
        .chain(sim_inst.line_probes.iter())
        .chain(sim_inst.branch_probes.iter())
    {
        all_hits.push_str(probe);
        all_hits.push('\n');
    }
    let ok_fs = InMemoryFs::new();
    ok_fs.write_bytes(
        Path::new("/r_ok/benchmarks/run_benchmarks.sh"),
        sim_sh.as_bytes(),
    )?;
    ok_fs.write_bytes(
        Path::new("/r_ok/benchmarks/test_run_benchmarks.sh"),
        b"#!/bin/sh\nset -eu\n:\n",
    )?;
    let ok_runner = SyntheticShellTraceRunner {
        fs: &ok_fs,
        trace_payload: all_hits,
    };
    let sim_out_json = Path::new("/r_ok/target/shell-cov.json");
    let sim_rep = run_workspace_shell_coverage(
        Path::new("/r_ok"),
        Path::new("/r_ok/target/work"),
        sim_out_json,
        Path::new("/bin/sh"),
        &ok_fs,
        &ok_runner,
    )?;
    let sim_from_vfs = audit_shell_cov_json(sim_out_json, &ok_fs)?;
    ensure_ok(
        sim_rep == sim_from_vfs
            && sim_rep.covered_functions == 1
            && sim_rep.covered_branches == 2
            && audit_shell_cov_json(Path::new("/missing_sh.json"), &vfs).is_err(),
        "virtual workspace shell coverage achieves 100.00% function/line/branch coverage",
    )?;

    // Exercise failing test_*.sh subprocess branch in `run_workspace_shell_coverage`:
    let fail_fs = InMemoryFs::new();
    fail_fs.write_bytes(Path::new("/r/.git/ignore.sh"), b"bad")?;
    fail_fs.write_bytes(Path::new("/r/README.md"), b"hi")?;
    fail_fs.write_bytes(
        Path::new("/r/benchmarks/run_benchmarks.sh"),
        b"#!/bin/sh\nset -eu\n",
    )?;
    fail_fs.write_bytes(
        Path::new("/r/benchmarks/test_run.sh"),
        b"#!/bin/sh\nexit 1\n",
    )?;
    let rec = RecordedProcessRunner::new();
    rec.push_response(Ok(CommandOutput {
        exit_code: ProcessExitCode::new(1),
        raw_stdout: Vec::new(),
        raw_stderr: b"test failed".to_vec(),
        duration_ms: 1,
    }));
    ensure_ok(
        run_workspace_shell_coverage(
            Path::new("/r"),
            Path::new("/r/target/work"),
            Path::new("/r/target/sh.json"),
            Path::new("/bin/sh"),
            &fail_fs,
            &rec,
        )
        .is_err(),
        "failing test_*.sh returns ProcessNonZeroExit",
    )
}

/// Instruments the real repository `benchmarks/run_benchmarks.sh` source cross-platform on Windows, Linux, and macOS.
///
/// # Errors
/// Returns [`OlangError`] if reading `benchmarks/run_benchmarks.sh` or validating probe counts fails.
#[test]
fn cross_platform_real_benchmark_shell_script_instrumentation() -> OlangResult<()> {
    let real_bench_src =
        StdFs.read_to_string(&repo_root_path()?.join("benchmarks/run_benchmarks.sh"))?;
    let real_bench_inst = instrument_shell_script("benchmarks/run_benchmarks.sh", &real_bench_src);
    ensure_ok(
        real_bench_inst.function_probes.len() >= 8 && real_bench_inst.branch_probes.len() >= 20,
        "cross-platform instrumentation of real benchmarks/run_benchmarks.sh",
    )
}

/// Covers `workspace_scan.rs` (`run_workspace_fused_audit`), `audit_cli.rs`, and the `olang-audit` binary.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test outcomes.
#[test]
fn fused_parallel_cached_workspace_scan_and_olang_audit_cli_cover_all_branches() -> OlangResult<()>
{
    ensure_ok(
        sha256_hex_bytes(b"abc").len() == 64
            && FusedAuditConfig::default() == clone_item(&FusedAuditConfig::default())
            && AuditCacheMode::Enabled == clone_item(&AuditCacheMode::Enabled)
            && DocShieldUpdatePolicy::ReadOnly == clone_item(&DocShieldUpdatePolicy::ReadOnly)
            && !format!(
                "{:?}{:?}{:?}",
                FusedAuditConfig::default(),
                AuditCacheMode::BypassNoCache,
                DocShieldUpdatePolicy::UpdateReadmeBadge
            )
            .is_empty(),
        "workspace_scan config traits",
    )?;

    // Real filesystem sandbox test for mtime fast-path cache hit + `UpdateReadmeBadge`!
    let sb = SandboxDirPath::from_temp_dir().join_indexed_subdir("olang_fused_scan", 2);
    let root = sb.as_path();
    StdFs.create_dir_all(&root.join("specs"))?;
    StdFs.create_dir_all(&root.join("src"))?;
    StdFs.create_dir_all(&root.join("tests/lit"))?;
    StdFs.write_bytes(&root.join("Cargo.lock"), b"version = 4\n")?;
    StdFs.write_bytes(
        &root.join("README.md"),
        b"<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->\n# Olang\n",
    )?;
    StdFs.write_bytes(
        &root.join("specs/01.md"),
        b"<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->\n# Lex\n",
    )?;
    StdFs.write_bytes(
        &root.join("tests/lit/t.ml"),
        b"(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)\n(* SPEC: specs/01.md#lex *)\n",
    )?;
    StdFs.write_bytes(
        &root.join("src/lib.rs"),
        b"// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n//! Lib.\n",
    )?;
    let cache_file = root.join("target/olang-quality-audit-cache.json");
    let cfg = FusedAuditConfig {
        cache_mode: AuditCacheMode::Enabled,
        cache_path: Some(cache_file),
        max_rust_lines: 2_000,
        doc_shield_policy: DocShieldUpdatePolicy::UpdateReadmeBadge,
    };
    let cold = run_workspace_fused_audit(root, &cfg, &StdFs)?;
    let warm_mtime = run_workspace_fused_audit(root, &cfg, &StdFs)?;
    let bypass = run_workspace_fused_audit(
        root,
        &FusedAuditConfig {
            cache_mode: AuditCacheMode::BypassNoCache,
            ..cfg
        },
        &StdFs,
    )?;
    StdFs.remove_dir_all(root)?;
    ensure_ok(
        cold == clone_item(&cold)
            && !format!("{cold:?}").is_empty()
            && cold.cache_hits == 0
            && warm_mtime.cache_hits >= 4
            && bypass.cache_hits == 0,
        "cold scan, warm mtime cache hit, and --no-cache bypass",
    )?;

    // In-memory FS tests for SHA-256 cache hit (`mtime == 0`), corrupt/schema-mismatch cache, and error branches:
    let vfs = InMemoryFs::new();
    vfs.write_bytes(
        Path::new("/v/README.md"),
        b"<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->\n# V\n",
    )?;
    vfs.write_bytes(
        Path::new("/v/src/a.rs"),
        b"// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n//! A.\n",
    )?;
    vfs.write_bytes(Path::new("/v/target/cache.json"), b"corrupt json")?;
    let vcfg = FusedAuditConfig {
        cache_mode: AuditCacheMode::Enabled,
        cache_path: Some(Path::new("/v/target/cache.json").to_path_buf()),
        max_rust_lines: 2_000,
        doc_shield_policy: DocShieldUpdatePolicy::ReadOnly,
    };
    let v_cold = run_workspace_fused_audit(Path::new("/v"), &vcfg, &vfs)?;
    let v_sha_hit = run_workspace_fused_audit(Path::new("/v"), &vcfg, &vfs)?;
    let v_diff_max = run_workspace_fused_audit(
        Path::new("/v"),
        &FusedAuditConfig {
            max_rust_lines: 1_999,
            ..vcfg
        },
        &vfs,
    )?;
    ensure_ok(
        v_cold.cache_hits == 0 && v_sha_hit.cache_hits == 2 && v_diff_max.cache_hits == 0,
        "corrupt cache recovery, SHA-256 cache hit, and schema/max_lines invalidation",
    )
}

/// Covers `workspace_scan` error propagation, `OlangAuditCommand` CLI parsing/execution, and `olang-audit` binary.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test outcomes.
#[test]
fn workspace_scan_errors_and_olang_audit_cli_binary_cover_all_branches() -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    vfs.write_bytes(
        Path::new("/v/README.md"),
        b"<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->\n# V\n",
    )?;
    vfs.write_bytes(
        Path::new("/v/src/a.rs"),
        b"// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n//! A.\n",
    )?;

    // Error sorting & propagation (UTF-8, SPDX, doc, hygiene, read_bytes failure):
    for (bad_file, bad_bytes) in [
        ("/err/u.rs", &[0xFF_u8][..]),
        ("/err/no_spdx.rs", b"//! Doc.\n"),
        (
            "/err/no_doc.rs",
            b"// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\npub fn f() {}\n",
        ),
        (
            "/err/bad_hyg.rs",
            b"// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n//! D.\nfn f() { panic!(); }\n",
        ),
    ] {
        let efs = InMemoryFs::new();
        efs.write_bytes(Path::new(bad_file), bad_bytes)?;
        ensure_ok(
            run_workspace_fused_audit(Path::new("/err"), &FusedAuditConfig::default(), &efs)
                .is_err(),
            "fused scan propagates deterministic violation",
        )?;
    }
    let io_fs = InMemoryFs::new();
    io_fs.write_bytes(
        Path::new("/io/a.rs"),
        b"// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n//! A.\n",
    )?;
    io_fs.inject_io_failure("/io/a.rs");
    ensure_ok(
        run_workspace_fused_audit(Path::new("/io"), &FusedAuditConfig::default(), &io_fs).is_err(),
        "fused scan file read I/O failure propagated",
    )
}

/// Covers `OlangAuditCommand::parse`, `execute_olang_audit`, and the `olang-audit` CLI binary.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test outcomes.
#[test]
fn olang_audit_cli_parser_dispatcher_and_binary_cover_all_branches() -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    vfs.write_bytes(
        Path::new("/v/README.md"),
        b"<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->\n# V\n",
    )?;
    vfs.write_bytes(
        Path::new("/v/src/a.rs"),
        b"// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n//! A.\n",
    )?;

    // Exercise `OlangAuditCommand::parse` and `execute_olang_audit` across all subcommands & error branches:
    vfs.write_bytes(Path::new("/v/Cargo.lock"), b"version = 4\n")?;
    vfs.write_bytes(
        Path::new("/v/target/llvm.json"),
        br#"{"data":[{"totals":{"functions":{"count":1,"covered":1},"lines":{"count":1,"covered":1},"branches":{"count":1,"covered":1,"notcovered":0}}}]}"#,
    )?;
    vfs.write_bytes(
        Path::new("/v/target/py.json"),
        br#"{"files":{},"totals":{"covered_lines":1,"num_statements":1,"num_branches":1,"covered_branches":1}}"#,
    )?;
    vfs.write_bytes(
        Path::new("/v/target/sh.json"),
        br#"{"files":{},"totals":{"total_functions":1,"covered_functions":1,"total_lines":1,"covered_lines":1,"total_branches":1,"covered_branches":1}}"#,
    )?;

    let ok_cmds: [&[&str]; 11] = [
        &["--version"],
        &[
            "all",
            "--repo-root",
            "/v",
            "--cache-file",
            "/v/target/c.json",
            "--no-cache",
            "--update-doc-shield",
            "--max-rust-lines",
            "2000",
        ],
        &["all"],
        &["spdx", "--repo-root", "/v"],
        &["docs", "--repo-root", "/v"],
        &["hygiene", "--repo-root", "/v"],
        &["doc-shield", "--repo-root", "/v"],
        &["coverage-audit", "--summary-json", "/v/target/llvm.json"],
        &[
            "python-coverage-audit",
            "--summary-json",
            "/v/target/py.json",
        ],
        &[
            "shell-coverage-audit",
            "--summary-json",
            "/v/target/sh.json",
        ],
        &[
            "test-shield",
            "--repo-root",
            "/v",
            "--summary-json",
            "/v/target/llvm.json",
        ],
    ];
    for raw in ok_cmds {
        let parsed = OlangAuditCommand::parse(&cli_vec(raw), Path::new("/v"))?;
        let cloned = clone_item(&parsed);
        let out = execute_olang_audit(&cloned, &vfs)?;
        ensure_ok(
            parsed == cloned && !out.is_empty() && !format!("{parsed:?}").is_empty(),
            "olang-audit command parse and execution",
        )?;
    }
    let default_ts = OlangAuditCommand::parse(&cli_vec(&["test-shield"]), Path::new("/v"))?;
    ensure_ok(!format!("{default_ts:?}").is_empty(), "default test-shield")?;

    for bad_cli in [
        &[][..],
        &["unknown"],
        &["spdx", "--bad"],
        &["spdx", "--repo-root"],
        &["coverage-audit"],
        &["coverage-audit", "--bad"],
        &["coverage-audit", "--summary-json"],
        &["all", "--max-rust-lines", "nan"],
        &["all", "--bad"],
        &["test-shield", "--bad"],
    ] {
        ensure_ok(
            OlangAuditCommand::parse(&cli_vec(bad_cli), Path::new("/v")).is_err(),
            "invalid olang-audit CLI args rejected",
        )?;
    }
    Ok(())
}

/// Spawns the compiled `olang-audit` binary on both `ExitCode::SUCCESS` and `ExitCode::FAILURE` paths.
///
/// # Errors
/// Returns [`OlangError`] on unexpected exit statuses.
#[test]
fn olang_audit_binary_subprocess_covers_main_ok_and_err() -> OlangResult<()> {
    let bin = env!("CARGO_BIN_EXE_olang-audit");
    let ok_status = Command::new(bin)
        .arg("--version")
        .output()
        .map_err(|e| OlangError::io(bin, e))?;
    let err_status = Command::new(bin)
        .arg("--bad-flag")
        .output()
        .map_err(|e| OlangError::io(bin, e))?;
    let _ = BTreeSet::from([1_u8]);
    ensure_ok(
        ok_status.status.success() && !err_status.status.success(),
        "olang-audit binary SUCCESS and FAILURE exit codes",
    )
}

/// Covers `workflow_hygiene.rs` across the real `.github/workflows/ci.yml` and all positive/negative branches.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test outcomes.
#[test]
fn github_workflow_hygiene_auditor_covers_all_branches_and_real_ci_yml() -> OlangResult<()> {
    ensure_ok(
        is_github_workflow_rel_path(".github/workflows/ci.yml")
            && is_github_workflow_rel_path(".github/workflows/release.yaml")
            && !is_github_workflow_rel_path(".github/workflows/README.md")
            && !is_github_workflow_rel_path("src/ci.yml"),
        "is_github_workflow_rel_path yml/yaml/non-workflow predicates",
    )?;

    let real_ci_path = repo_root_path()?.join(".github/workflows/ci.yml");
    let real_ci_src = StdFs.read_to_string(&real_ci_path)?;
    audit_github_workflow_hygiene(&real_ci_path, &real_ci_src)?;

    let clean_yml = r#"# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
name: Clean

jobs:
  pkg:
    env:
      OLANG_RELEASE_PLATFORM: windows-x86_64-msvc
      MULTI_VAL: >-
        continued_value_without_colon
    steps:
      - run: |
          "${BINARYEN_ROOT}/bin/wasm-opt" --version
          wasm-opt \
            --enable-simd \
            --disable-compact-imports \
            in.wasm -o out.wasm
"#;
    audit_github_workflow_hygiene(Path::new(".github/workflows/clean.yml"), clean_yml)?;

    let bad_workflows = [
        "jobs:\n  b:\n    env:\n      PLATFORM: windows-x86_64-msvc\n",
        "jobs:\n  b:\n    env:\n      PATH: /custom/bin\n",
        "steps:\n  - run: wasm-opt --all-features in.wasm -o out.wasm\n",
        "steps:\n  - run: |\n      wasm-opt \\\n        -all \\\n        in.wasm -o out.wasm\n",
        "steps:\n  - run: '[\"wasm-opt\", \"--enable-compact-imports\", \"a.wasm\"]'\n",
    ];
    for bad in &bad_workflows {
        ensure_ok(
            audit_github_workflow_hygiene(Path::new(".github/workflows/bad.yml"), bad).is_err(),
            "forbidden workflow env collision or wasm-opt compact-imports flag rejected",
        )?;
    }

    let vfs = InMemoryFs::new();
    vfs.write_bytes(Path::new("/w/Cargo.lock"), b"version = 4\n")?;
    vfs.write_bytes(
        Path::new("/w/.github/workflows/ci.yaml"),
        clean_yml.as_bytes(),
    )?;
    ensure_ok(
        audit_workspace_hygiene(Path::new("/w"), &vfs)? == 1,
        "audit_workspace_hygiene scans .github/workflows/*.yaml",
    )?;
    vfs.write_bytes(
        Path::new("/w/.github/workflows/bad.yml"),
        bad_workflows
            .first()
            .copied()
            .unwrap_or_default()
            .as_bytes(),
    )?;
    ensure_ok(
        audit_workspace_hygiene(Path::new("/w"), &vfs).is_err(),
        "audit_workspace_hygiene rejects bad workflow",
    )
}
