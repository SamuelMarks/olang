// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Branch-closure test suite bringing every module of `olang-quality` to 100.00% function, line,
//! region, and branch coverage.

use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::{
    fs::{FileStatMetadata, FsPort, InMemoryFs},
    process::{CommandOutput, RecordedProcessRunner},
};
use olang_quality::{
    audit_cli::{OlangAuditCommand, execute_olang_audit},
    coverage_audit::extract_uncovered_llvm_files_str,
    doc_audit::{audit_python_source, audit_shell_source},
    hygiene::{
        RustHygieneMode, audit_python_hygiene, audit_rust_hygiene_with_mode, audit_shell_hygiene,
    },
    shell_cov::{evaluate_shell_trace_log, instrument_shell_script, run_workspace_shell_coverage},
    workspace_scan::{
        AuditCacheMode, DocShieldUpdatePolicy, FusedAuditConfig, run_workspace_fused_audit,
    },
};
use olang_types::modes::ProcessExitCode;

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `label` - Failure message label.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
fn assert_cond(cond: bool, label: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "wave01_branch_closure",
            message: label.to_owned(),
        })
    }
}

/// Custom [`FsPort`] wrapper overriding `file_stat` mtime values to test mtime-miss + SHA-256 cache hits.
#[derive(Debug)]
struct CustomStatFs {
    /// Underlying [`InMemoryFs`].
    inner: InMemoryFs,
    /// Simulated `mtime_secs` returned by `file_stat`.
    mtime_secs: i64,
    /// Simulated `mtime_nanos` returned by `file_stat`.
    mtime_nanos: u32,
}

impl FsPort for CustomStatFs {
    fn read_bytes(&self, path: &Path) -> OlangResult<Vec<u8>> {
        self.inner.read_bytes(path)
    }

    fn read_to_string(&self, path: &Path) -> OlangResult<String> {
        self.inner.read_to_string(path)
    }

    fn write_bytes(&self, path: &Path, contents: &[u8]) -> OlangResult<()> {
        self.inner.write_bytes(path, contents)
    }

    fn create_dir_all(&self, path: &Path) -> OlangResult<()> {
        self.inner.create_dir_all(path)
    }

    fn remove_dir_all(&self, path: &Path) -> OlangResult<()> {
        self.inner.remove_dir_all(path)
    }

    fn remove_file(&self, path: &Path) -> OlangResult<()> {
        self.inner.remove_file(path)
    }

    fn list_files_recursive(&self, root: &Path) -> OlangResult<Vec<PathBuf>> {
        self.inner.list_files_recursive(root)
    }

    fn exists(&self, path: &Path) -> bool {
        self.inner.exists(path)
    }

    fn is_executable(&self, path: &Path) -> bool {
        self.inner.is_executable(path)
    }

    fn set_executable(&self, path: &Path) -> OlangResult<()> {
        self.inner.set_executable(path)
    }

    fn file_stat(&self, path: &Path) -> OlangResult<FileStatMetadata> {
        let base = self.inner.file_stat(path)?;
        Ok(FileStatMetadata {
            byte_len: base.byte_len,
            mtime_secs: self.mtime_secs,
            mtime_nanos: self.mtime_nanos,
        })
    }
}

/// Closes remaining branches in `coverage_audit.rs`, `python_docs.rs`, and `python_hygiene.rs`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected audit results.
#[test]
fn close_coverage_and_python_doc_hygiene_branches() -> OlangResult<()> {
    let llvm_files_json = r#"{"data":[{"files":[
        {"filename":"ln.rs","summary":{"functions":{"count":1,"covered":1},"lines":{"count":2,"covered":1},"branches":{"count":1,"covered":1,"notcovered":0}}},
        {"filename":"br.rs","summary":{"functions":{"count":1,"covered":1},"lines":{"count":1,"covered":1},"branches":{"count":2,"covered":1,"notcovered":1}}},
        {"filename":"ok.rs","summary":{"functions":{"count":1,"covered":1},"lines":{"count":1,"covered":1},"branches":{"count":1,"covered":1,"notcovered":0}}}
    ],"totals":{"functions":{"count":3,"covered":3},"lines":{"count":4,"covered":3},"branches":{"count":4,"covered":3,"notcovered":1}}}]}"#;
    let diag = extract_uncovered_llvm_files_str("llvm", llvm_files_json)?;
    assert_cond(diag.len() == 2, "ln_miss and br_miss file extraction")?;

    let py_doc_edge = r#"# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Module doc."""
from __future__ import annotations

class EdgeClass
    :
    """Class doc."""
    : int
    def m(self) -> None:
        """Method doc."""
        self.call()
        self. = 1

async def af(x: tuple[int, (int,)], y: int) -> None:
    """Async fn.

    Args:
        x: Nested tuple param.
        y: Int param.
    """
    return None
"#;
    audit_python_source(Path::new("edge.py"), py_doc_edge)?;
    assert_cond(
        audit_python_source(
            Path::new("no_cls_doc.py"),
            "\"\"\"Mod.\"\"\"\nclass NoDoc:\n",
        )
        .is_err(),
        "EOF class without docstring rejected",
    )?;

    let py_hyg_ok = r"# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
from __future__ import annotations

def cont() ->
    None:
    return None

async def nested(x: tuple[int, (int,)]) -> None:
    return None
";
    audit_python_hygiene(Path::new("ok.py"), py_hyg_ok)?;

    for bad_py in [
        "from __future__ import annotations\ndef f(\n    x:\n    Any\n) -> None:\n    pass\n",
        "from __future__ import annotations\ndef f() -> :\n    pass\n",
        "from __future__ import annotations\ndef f() -> Any:\n    pass\n",
        "from __future__ import annotations\ntry:\n    pass\nexcept :\n    pass\n",
        "from __future__ import annotations\nassert(False)\n",
        "from __future__ import annotations\nx = cast(Any, 1)\n",
        "from __future__ import annotations\nx = typing.Any\n",
    ] {
        assert_cond(
            audit_python_hygiene(Path::new("prod.py"), bad_py).is_err(),
            "python hygiene edge violations rejected",
        )?;
    }
    Ok(())
}

/// Closes remaining branches in `shell_docs.rs`, `shell_hygiene.rs`, and `rust_hygiene.rs`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected audit results.
#[test]
fn close_shell_and_rust_doc_hygiene_branches() -> OlangResult<()> {
    let sh_doc_ok = "#!/bin/sh\n# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n# @file a.sh\n# @module m\n# @description d\nset -eu\n\tERR_V1=1\nIFS=' '\nIFS='\n\t\n'\n#\n# Summary.\n# @arg $2 second (Str) - second.\n# @return 0\ndie_olang_error() {\n    echo \"<<'unclosed\"\n    cat << 'SP_EOF'\n$9\nSP_EOF\n    echo \"${2} ${0} ${1x}\"\n    _end_brace=${\n    _end_dollar=$\n    die_olang_error\n}\n";
    audit_shell_source(Path::new("ok.sh"), sh_doc_ok)?;

    for bad_sh_doc in [
        "#!/bin/sh\n# @file a\n# @module m\n# @description d\n() {\n",
        "#!/bin/sh\n# @file a\n# @module m\n# @description d\nfoo() bar\n",
        "#!/bin/sh\n# @file a\n# @module m\n# @description d\n=1\n",
        "#!/bin/sh\n# @file a\n# @module m\n# @description d\nbad_lower=1\n",
        "#!/bin/sh\n# @file a\n# @module m\n# @description d\n\n# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n# @noargs\n# @return 0\nf() {\n    return 0\n}\n",
    ] {
        assert_cond(
            audit_shell_source(Path::new("bad.sh"), bad_sh_doc).is_err(),
            "shell doc edge cases rejected",
        )?;
    }

    let sh_hyg_ok = "#!/bin/sh\nset -eu\nIFS=' '\nIFS='\n\t\n'\necho '`'\necho \"<<'unclosed\"\ncat << 'SP_EOF'\n$unquoted\nSP_EOF\n";
    audit_shell_hygiene(Path::new("hyg.sh"), sh_hyg_ok)?;

    for ok_rs_tokens in [
        "type T = Result<i32;",
        "type T = Result<i32, u32, u64>;",
        "type T = Result<i32, (u32)>;",
        "type T = Result<i32, [u32; 1]>;",
        "fn f() { let _ = Option : i32; }",
        "fn f() { let _ = Option :+ 1; }",
        "enum {}",
        "unsafe fn g() {}",
        "fn f() { let _ = unsafe(1); }",
    ] {
        audit_rust_hygiene_with_mode(
            Path::new("tok.rs"),
            ok_rs_tokens,
            RustHygieneMode::StrictAllFunctionsAndSafety,
        )?;
    }
    Ok(())
}

/// Closes remaining branches in `shell_cov.rs` across `ShellInstrumenter` and `run_workspace_shell_coverage`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected instrumentation or coverage results.
#[test]
fn close_shell_cov_instrumenter_and_workspace_runner_branches() -> OlangResult<()> {
    let weird_sh = r#"#!/bin/sh
set -eu
set -eu
IFS=' '
IFS='
	
'
else
fi
elif [ 1 = 1 ]; then
fi
if [ 1 = 1 ]
elif [ 2 = 2 ]
if [ 1 = 1 ] \
    && [ 2 = 2 ]; then
elif [ 1 = 1 ] \
    && [ 3 = 3 ]; then
fi
if [ 1 = 1 ] \
    echo no_then
printf '%s %s\n' \
    "part1" \
    "part2"
case "${x}"
case "${x}" in
    if a)
    elif b)
    while c)
    $(cmd)
    k=v)
    ok)
        return 0
        ;;
esac
while true
for x in a; do
    :
done
	indented() {
() {
bad() echo
real_fn() {
    return 0
}
"#;
    let inst = instrument_shell_script("weird.sh", weird_sh);
    let eval = evaluate_shell_trace_log(&[inst], "");
    assert_cond(
        eval.totals.total_functions == 1 && eval.totals.covered_functions == 0,
        "uncovered function probe recorded",
    )?;

    let vfs = InMemoryFs::new();
    vfs.create_dir_all(Path::new("/work_preexisting"))?;
    vfs.write_bytes(
        Path::new("/shrepo/scripts/tool.sh"),
        b"#!/bin/sh\nset -eu\nf() {\n    :\n}\nf\n",
    )?;
    vfs.write_bytes(
        Path::new("/shrepo/scripts/test_tool.sh"),
        b"#!/bin/sh\nset -eu\n:\n",
    )?;
    let runner = RecordedProcessRunner::new();
    runner.push_response(Ok(CommandOutput {
        exit_code: ProcessExitCode::new(0),
        raw_stdout: Vec::new(),
        raw_stderr: Vec::new(),
        duration_ms: 1,
    }));
    // Empty trace log -> fails 100% check after exercising pre-existing work_dir, relative out_json, and non-benchmark script!
    assert_cond(
        run_workspace_shell_coverage(
            Path::new("/shrepo"),
            Path::new("/work_preexisting"),
            Path::new("shell-cov.json"),
            Path::new("/bin/sh"),
            &vfs,
            &runner,
        )
        .is_err(),
        "uncovered non-benchmark shell script fails 100% audit cleanly",
    )
}

/// Closes remaining branches in `spdx.rs`, `workspace_scan.rs`, and `audit_cli.rs`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected scan or CLI outcomes.
#[test]
fn close_workspace_scan_cache_and_audit_cli_error_branches() -> OlangResult<()> {
    // 1. Missing cited spec doc in cached fused scan + hygiene violation + specs non-md file:
    let spec_err_fs = InMemoryFs::new();
    spec_err_fs.write_bytes(
        Path::new("/se/specs/note.txt"),
        b"SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\nnote\n",
    )?;
    spec_err_fs.write_bytes(
        Path::new("/se/tests/lit/a.ml"),
        b"(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)\n(* SPEC: specs/missing.md#x *)\n",
    )?;
    assert_cond(
        run_workspace_fused_audit(Path::new("/se"), &FusedAuditConfig::default(), &spec_err_fs)
            .is_err(),
        "missing spec doc in cached fused scan rejected",
    )?;

    // 2. Cache mtime==0, mtime_secs mismatch, mtime_nanos mismatch, SHA-256 hit & SHA-256 miss with same byte_len,
    //    schema mismatch, specs_fp mismatch, relative cache path, and unchanged README badge:
    let cfs = CustomStatFs {
        inner: InMemoryFs::new(),
        mtime_secs: 100,
        mtime_nanos: 50,
    };
    cfs.write_bytes(
        Path::new("/c/specs/01.md"),
        b"<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->\n# H1\n",
    )?;
    cfs.write_bytes(
        Path::new("/c/README.md"),
        b"<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->\n# R\n",
    )?;
    cfs.write_bytes(
        Path::new("/c/a.rs"),
        b"// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n//! A.\n",
    )?;
    let rel_cfg = FusedAuditConfig {
        cache_mode: AuditCacheMode::Enabled,
        cache_path: Some(PathBuf::from("rel_cache.json")),
        max_rust_lines: 2_000,
        doc_shield_policy: DocShieldUpdatePolicy::UpdateReadmeBadge,
    };
    let r1 = run_workspace_fused_audit(Path::new("/c"), &rel_cfg, &cfs)?;
    // Second run with already-updated README (`updated == original` false branch!) and exact mtime hit:
    let r2 = run_workspace_fused_audit(Path::new("/c"), &rel_cfg, &cfs)?;

    // Same `mtime_secs` (100), different `mtime_nanos` (99), identical content -> SHA-256 cache hit!
    let cfs_nanos = CustomStatFs {
        inner: cfs.inner,
        mtime_secs: 100,
        mtime_nanos: 99,
    };
    let r_sha_hit = run_workspace_fused_audit(Path::new("/c"), &rel_cfg, &cfs_nanos)?;

    // Different `mtime_secs` (200) AND modified content of IDENTICAL byte length (`//! A.` -> `//! B.`) -> SHA-256 miss!
    let cfs_secs = CustomStatFs {
        inner: cfs_nanos.inner,
        mtime_secs: 200,
        mtime_nanos: 99,
    };
    cfs_secs.write_bytes(
        Path::new("/c/a.rs"),
        b"// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n//! B.\n",
    )?;
    let r_sha_miss = run_workspace_fused_audit(Path::new("/c"), &rel_cfg, &cfs_secs)?;

    // `mtime_secs == 0` -> bypasses mtime fast-path, hits SHA-256 fallback!
    let cfs_zero = CustomStatFs {
        inner: cfs_secs.inner,
        mtime_secs: 0,
        mtime_nanos: 0,
    };
    let r_zero_mtime = run_workspace_fused_audit(Path::new("/c"), &rel_cfg, &cfs_zero)?;

    // Modify `specs/01.md` -> invalidates `specs_fingerprint_sha256`!
    cfs_zero.write_bytes(
        Path::new("/c/specs/01.md"),
        b"<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->\n# H2\n",
    )?;
    let r_spec_inv = run_workspace_fused_audit(Path::new("/c"), &rel_cfg, &cfs_zero)?;

    // Schema version mismatch (`schema_version: 0`):
    cfs_zero.write_bytes(
        Path::new("rel_cache.json"),
        br#"{"schema_version":0,"max_rust_lines":2000,"specs_fingerprint_sha256":"x","entries":{}}"#,
    )?;
    let r_schema_inv = run_workspace_fused_audit(Path::new("/c"), &rel_cfg, &cfs_zero)?;
    let r_no_cache_path =
        run_workspace_fused_audit(Path::new("/c"), &FusedAuditConfig::default(), &cfs_zero)?;
    assert_cond(
        r1.cache_hits == 0
            && r2.cache_hits == 2
            && r_sha_hit.cache_hits == 3
            && r_sha_miss.cache_hits == 2
            && r_zero_mtime.cache_hits == 3
            && r_spec_inv.cache_hits == 0
            && r_schema_inv.cache_hits == 0
            && r_no_cache_path.cache_hits == 0,
        "all mtime, SHA-256, specs_fp, and schema cache branches exercised",
    )?;

    close_audit_cli_parse_and_exec_error_regions()
}

/// Exercises every `?` error propagation region in `audit_cli.rs`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test failures.
fn close_audit_cli_parse_and_exec_error_regions() -> OlangResult<()> {
    let root = Path::new("/e");
    let cli = |xs: &[&str]| -> Vec<String> { xs.iter().map(|s| (*s).to_owned()).collect() };
    for bad_parse in [
        &["all", "--repo-root"][..],
        &["all", "--cache-file"],
        &["all", "--max-rust-lines"],
        &["docs", "--bad"],
        &["hygiene", "--bad"],
        &["doc-shield", "--bad"],
        &["python-coverage-audit"],
        &["shell-coverage-audit"],
        &["test-shield", "--repo-root"],
        &["test-shield", "--summary-json"],
    ] {
        assert_cond(
            OlangAuditCommand::parse(&cli(bad_parse), root).is_err(),
            "audit_cli parse error propagation",
        )?;
    }

    let bad_fs = InMemoryFs::new();
    bad_fs.write_bytes(Path::new("/e/bad.rs"), b"fn f() { panic!(); }\n")?;
    for failing_cmd in [
        &["all", "--repo-root", "/e"][..],
        &["spdx", "--repo-root", "/e"],
        &["docs", "--repo-root", "/e"],
        &["hygiene", "--repo-root", "/e"],
        &["doc-shield", "--repo-root", "/e"],
        &["coverage-audit", "--summary-json", "/e/missing.json"],
        &["python-coverage-audit", "--summary-json", "/e/missing.json"],
        &["shell-coverage-audit", "--summary-json", "/e/missing.json"],
        &[
            "test-shield",
            "--repo-root",
            "/e",
            "--summary-json",
            "/e/missing.json",
        ],
    ] {
        let cmd = OlangAuditCommand::parse(&cli(failing_cmd), root)?;
        assert_cond(
            execute_olang_audit(&cmd, &bad_fs).is_err(),
            "audit_cli execution error propagation",
        )?;
    }
    Ok(())
}
