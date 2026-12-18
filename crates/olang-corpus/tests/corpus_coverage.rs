// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPEC: specs/10-artifacts-build-and-platform-tools.md#dune-and-opam-compiler-driver-contract
//! Integration tests achieving 100% function, line, region, and branch coverage for `olang-corpus`.

use std::ffi::OsStr;
use std::path::Path;

use olang_corpus::{
    CorpusManifest, CorpusPackageTarget, Sha256Verified, SpdxVerified, StagedSuite, Unverified,
    classify_license_text, matches_corpus_glob, ocaml_module_name_of_basename, resolve_tar_binary,
    sibling_olang_binary, unit_basename, verify_staged_corpora,
};
use olang_error::{OlangError, OlangResult};
use olang_ports::{
    fs::{FsPort, InMemoryFs, StdFs},
    http::StubArchiveFetcher,
    process::{CommandOutput, RecordedProcessRunner},
};
use olang_types::{modes::ProcessExitCode, provenance::SpdxLicenseId};
use sha2::{Digest, Sha256};

/// Helper runner that injects an [`InMemoryFs`] fault on `/c/demo/upstream` right as `tar` runs.
#[derive(Debug)]
struct FaultAfterTar<'a>(&'a InMemoryFs);

impl olang_ports::process::ProcessPort for FaultAfterTar<'_> {
    /// Injects a virtual filesystem failure on `/c/demo/upstream` and returns a zero exit code.
    ///
    /// # Arguments
    /// * `_spec` - Ignored command specification.
    ///
    /// # Returns
    /// Synthetic exit-0 [`CommandOutput`].
    ///
    /// # Errors
    /// Infallible in this stub implementation.
    fn run_command(&self, _spec: &olang_ports::process::CommandSpec) -> OlangResult<CommandOutput> {
        self.0.inject_io_failure("/c/demo/upstream");
        Ok(CommandOutput {
            exit_code: ProcessExitCode::new(0),
            raw_stdout: Vec::new(),
            raw_stderr: Vec::new(),
            duration_ms: 1,
        })
    }
}

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Failure label.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "corpus_coverage",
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
/// Cloned value.
fn clone_val<T: Clone>(val: &T) -> T {
    val.clone()
}

/// Computes lowercase hex SHA-256 of `bytes`.
///
/// # Arguments
/// * `bytes` - Input byte slice.
///
/// # Returns
/// 64-character lowercase hex digest string.
fn sha256_hex(bytes: &[u8]) -> String {
    let arr: [u8; 32] = Sha256::digest(bytes).into();
    olang_types::provenance::Sha256Digest::from_bytes(arr).to_hex_string()
}

/// Builds a single-suite demo [`CorpusManifest`] with `MIT` + `ISC` allowlist.
///
/// # Arguments
/// * `payload` - Archive payload whose SHA-256 is pinned.
///
/// # Returns
/// Parsed [`CorpusManifest`].
///
/// # Errors
/// Returns [`OlangError`] on parse error.
fn build_demo_manifest(payload: &[u8]) -> OlangResult<CorpusManifest> {
    let hex = sha256_hex(payload);
    let rev = "0123456789abcdef0123456789abcdef01234567";
    let toml_src = format!(
        r#"allowed_spdx = ["MIT", "ISC"]
[[suite]]
name = "demo"
repo = "https://github.com/org/demo"
rev = "{rev}"
sha256 = "{hex}"
expected_spdx = "MIT"
include_globs = ["test/*.ml"]
tags = ["core"]
"#
    );
    CorpusManifest::parse_toml(Path::new("m.toml"), &toml_src)
}

/// Covers `classify_license_text` and `CorpusManifest::parse_toml` (including real `corpus/manifest.toml`).
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn manifest_parser_and_license_classifier_cover_all_branches() -> OlangResult<()> {
    let u = Unverified;
    let s = Sha256Verified;
    let p = SpdxVerified;
    check(
        u == clone_val(&u)
            && s == clone_val(&s)
            && p == clone_val(&p)
            && !format!("{u:?}{s:?}{p:?}").is_empty(),
        "typestate markers",
    )?;

    for (sample, expected) in [
        ("GNU Lesser General Public License", None),
        ("GNU General Public License", None),
        ("Q Public License", None),
        ("Creative Commons Attribution-ShareAlike 4.0", None),
        (
            "Apache License Version 2.0 ... LLVM Exceptions to the Apache 2.0 License",
            Some(SpdxLicenseId::Apache2WithLlvmException),
        ),
        ("Apache License, Version 2.0", Some(SpdxLicenseId::Apache2)),
        ("Apache License Version 1.1", None),
        (
            "This is free and unencumbered software released into the public domain.",
            Some(SpdxLicenseId::Unlicense),
        ),
        (
            "Permission to use, copy, modify, and/or distribute this software without fee is hereby granted",
            Some(SpdxLicenseId::ZeroBsd),
        ),
        (
            "Permission to use, copy, modify, and/or distribute this software without fee is hereby granted with copyright notice",
            Some(SpdxLicenseId::Isc),
        ),
        (
            "Permission to use, copy, modify, and/or distribute this software for any purpose with copyright notice",
            Some(SpdxLicenseId::Isc),
        ),
        (
            "Permission to use, copy, modify, and distribute this software for any purpose with copyright notice",
            Some(SpdxLicenseId::Isc),
        ),
        (
            "Permission is hereby granted, free of charge, to any person",
            Some(SpdxLicenseId::Mit),
        ),
        (
            "Redistributions in binary form ... Neither the name of the author",
            Some(SpdxLicenseId::Bsd3Clause),
        ),
        (
            "Redistributions in binary\nform must reproduce",
            Some(SpdxLicenseId::Bsd2Clause),
        ),
        ("CC0 1.0 Universal", Some(SpdxLicenseId::Cc0_1_0)),
        ("Proprietary All Rights Reserved", None),
    ] {
        check(
            classify_license_text(sample) == expected,
            &format!("classify_license_text: {sample}"),
        )?;
    }

    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .ok_or_else(|| OlangError::CliUsage {
            tool: "corpus_coverage",
            message: String::from("missing root"),
        })?;
    let real_toml = StdFs.read_to_string(&repo_root.join("corpus/manifest.toml"))?;
    let real_manifest =
        CorpusManifest::parse_toml(&repo_root.join("corpus/manifest.toml"), &real_toml)?;
    let empty_manifest = CorpusManifest::parse_toml(
        Path::new("m.toml"),
        r#"allowed_spdx = ["MIT"]
suite = []"#,
    )?;
    check(
        real_manifest.suites.len() == 5
            && real_manifest.suites.iter().all(|s| !s.packages.is_empty())
            && real_manifest == clone_val(&real_manifest)
            && real_manifest != empty_manifest
            && !format!("{real_manifest:?}").is_empty(),
        "real corpus/manifest.toml parsed with multi-module packages",
    )?;
    Ok(())
}

/// Covers `CorpusManifest::parse_toml` validation failures across suites and package targets.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn manifest_parser_rejects_invalid_entries() -> OlangResult<()> {
    let rev = "0123456789abcdef0123456789abcdef01234567";
    let sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    for (name, repo, r, s, spdx) in [
        ("   ", "https://github.com/a/b", rev, sha, "MIT"),
        ("s", "https://github.com/a/b", "bad", sha, "MIT"),
        ("s", "http://insecure.org/a/b", rev, sha, "MIT"),
        ("s", "https://github.com/a/b", rev, "bad", "MIT"),
        ("s", "https://github.com/a/b", rev, sha, "GPL-3.0"),
        ("s", "https://github.com/a/b", rev, sha, "ISC"),
    ] {
        let text = format!(
            r#"allowed_spdx = ["MIT"]
[[suite]]
name = "{name}"
repo = "{repo}"
rev = "{r}"
sha256 = "{s}"
expected_spdx = "{spdx}"
include_globs = []
tags = []"#
        );
        check(
            CorpusManifest::parse_toml(Path::new("bad.toml"), &text).is_err(),
            "invalid suite rejected",
        )?;
    }
    check(
        CorpusManifest::parse_toml(Path::new("b.toml"), "not toml = =").is_err(),
        "bad toml",
    )?;
    check(
        CorpusManifest::parse_toml(
            Path::new("b.toml"),
            "allowed_spdx = [\"LGPL-2.1\"]\nsuite = []",
        )
        .is_err(),
        "bad allowed_spdx",
    )?;
    assert_invalid_package_targets_rejected(rev, sha)
}

/// Verifies all validation failure branches in `CorpusPackageTarget::from_raw`.
///
/// # Arguments
/// * `rev` - Valid 40-char Git SHA hex string.
/// * `sha` - Valid 64-char SHA-256 hex string.
///
/// # Errors
/// Returns an [`OlangError`] if any invalid package definition succeeds.
fn assert_invalid_package_targets_rejected(rev: &str, sha: &str) -> OlangResult<()> {
    for bad_pkg in [
        r#"kind = "multi_file_executable"
name = "   "
units = ["a.ml"]"#,
        r#"kind = "multi_file_executable"
name = "exe"
units = []"#,
        r#"kind = "multi_file_executable"
name = "exe"
units = ["   "]"#,
        r#"kind = "multi_file_executable"
name = "exe"
units = ["a.ml"]
extra_flags = ["   "]"#,
        r#"kind = "wrapped_library_archive"
name = "   "
archive_stem = "lib"
units = ["a.ml"]"#,
        r#"kind = "wrapped_library_archive"
name = "lib"
archive_stem = "   "
units = ["a.ml"]"#,
        r#"kind = "wrapped_library_archive"
name = "lib"
archive_stem = "lib"
open_wrapper = "   "
units = ["a.ml"]"#,
        r#"kind = "wrapped_library_archive"
name = "lib"
archive_stem = "lib"
units = []"#,
        r#"kind = "dune_package"
name = "   "
package_dir = "."
dune_target = "x.cmxa""#,
        r#"kind = "dune_package"
name = "d"
package_dir = "   "
dune_target = "x.cmxa""#,
        r#"kind = "dune_package"
name = "d"
package_dir = "."
dune_target = "   ""#,
    ] {
        let text = format!(
            r#"allowed_spdx = ["MIT"]
[[suite]]
name = "s"
repo = "https://github.com/a/b"
rev = "{rev}"
sha256 = "{sha}"
expected_spdx = "MIT"
include_globs = []
tags = []
[[suite.packages]]
{bad_pkg}
"#
        );
        check(
            CorpusManifest::parse_toml(Path::new("bad_pkg.toml"), &text).is_err(),
            "invalid [[suite.packages]] rejected",
        )?;
    }
    Ok(())
}

/// Covers [`unit_basename`], [`ocaml_module_name_of_basename`], [`CorpusPackageTarget`] rendering, and staging.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn multi_module_package_targets_render_and_stage_all_variants() -> OlangResult<()> {
    check(
        unit_basename("src/core/QCheck.ml") == "QCheck.ml" && unit_basename("main.ml") == "main.ml",
        "unit_basename with and without slash",
    )?;
    for (base, expected) in [
        ("monad_intf.ml", Some(String::from("Monad_intf"))),
        ("QCheck2.mli", Some(String::from("QCheck2"))),
        ("_helper'1.ml", Some(String::from("_helper'1"))),
        ("pagesizestub.c", None),
        (".ml", None),
        ("1bad.ml", None),
        ("test_iarray.54.ml", None),
    ] {
        check(
            ocaml_module_name_of_basename(base) == expected,
            &format!("ocaml_module_name_of_basename({base})"),
        )?;
    }

    let payload = b"PKG_TAR";
    let hex = sha256_hex(payload);
    let rev = "0123456789abcdef0123456789abcdef01234567";
    let toml_src = format!(
        r#"allowed_spdx = ["MIT"]
[[suite]]
name = "pkgdemo"
repo = "https://github.com/org/pkgdemo"
rev = "{rev}"
sha256 = "{hex}"
expected_spdx = "MIT"
include_globs = []
tags = ["packages"]

[[suite.packages]]
kind = "multi_file_executable"
name = "exe-one"
units = ["stub.c", "sub/a.mli", "sub/a.ml"]
extra_flags = ["unix.cmxa", "-O2"]

[[suite.packages]]
kind = "wrapped_library_archive"
name = "lib-wrapped"
archive_stem = "my-archive"
open_wrapper = "My_archive__"
units = ["sub/a.mli", "sub/a.ml", "sub/test.54.ml"]

[[suite.packages]]
kind = "wrapped_library_archive"
name = "lib-unwrapped"
archive_stem = "plain_lib"
units = ["b.ml"]

[[suite.packages]]
kind = "dune_package"
name = "dune-root"
package_dir = "."
dune_target = "src/foo.cmxa"

[[suite.packages]]
kind = "dune_package"
name = "dune-sub"
package_dir = "sub/pkg"
dune_target = "./bar.exe"
"#
    );
    let manifest = CorpusManifest::parse_toml(Path::new("pkg.toml"), &toml_src)?;
    let spec = manifest
        .suites
        .first()
        .ok_or_else(|| OlangError::CliUsage {
            tool: "corpus_coverage",
            message: String::from("missing pkgdemo suite"),
        })?;
    assert_package_target_wrappers_and_staging(&manifest, spec, payload)
}

/// Verifies `CorpusPackageTarget` traits, wrapper rendering, write-fault handling, and staging counts.
///
/// # Arguments
/// * `manifest` - Parsed [`CorpusManifest`] containing 5 package targets.
/// * `spec` - Borrowed [`olang_corpus::CorpusEntrySpec`].
/// * `payload` - Archive bytes matching `spec.expected_sha256`.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
fn assert_package_target_wrappers_and_staging(
    manifest: &CorpusManifest,
    spec: &olang_corpus::CorpusEntrySpec,
    payload: &[u8],
) -> OlangResult<()> {
    for pkg in &spec.packages {
        let cloned: CorpusPackageTarget = clone_val(pkg);
        let wrapper = pkg.render_corptest_wrapper();
        check(
            pkg == &cloned
                && !pkg.target_name().is_empty()
                && pkg.wrapper_filename().ends_with(".corptest")
                && wrapper.contains("# RUN:")
                && !format!("{pkg:?}").is_empty(),
            "CorpusPackageTarget traits and wrapper rendering",
        )?;
    }
    check(
        spec.packages.first() != spec.packages.last(),
        "CorpusPackageTarget ne",
    )?;

    let http = StubArchiveFetcher::new();
    http.register_archive(spec.archive_url.clone(), payload.to_vec());
    let runner = RecordedProcessRunner::new();
    let ok_tar = CommandOutput {
        exit_code: ProcessExitCode::new(0),
        raw_stdout: Vec::new(),
        raw_stderr: Vec::new(),
        duration_ms: 1,
    };

    let fault_fs = InMemoryFs::new();
    fault_fs.write_bytes(
        Path::new("/c/pkgdemo/upstream/LICENSE"),
        b"Permission is hereby granted, free of charge",
    )?;
    fault_fs.inject_io_failure("/c/pkgdemo/pkg_exe_exe_one.corptest");
    runner.push_response(Ok(ok_tar.clone()));
    check(
        spec.fetch(&http)?
            .verify_sha256()?
            .extract_and_verify_spdx(Path::new("/c"), &manifest.allowed_spdx, &fault_fs, &runner)?
            .stage_lit_suite(Path::new("/c"), Path::new("/bin/olang-test"), &fault_fs)
            .is_err(),
        "package corptest write fault propagated",
    )?;

    let ok_fs = InMemoryFs::new();
    ok_fs.write_bytes(
        Path::new("/c/pkgdemo/upstream/LICENSE"),
        b"Permission is hereby granted, free of charge",
    )?;
    runner.push_response(Ok(ok_tar));
    let staged = spec
        .fetch(&http)?
        .verify_sha256()?
        .extract_and_verify_spdx(Path::new("/c"), &manifest.allowed_spdx, &ok_fs, &runner)?
        .stage_lit_suite(Path::new("/c"), Path::new("/bin/olang-test"), &ok_fs)?;
    let wrapped_lib_txt =
        ok_fs.read_to_string(Path::new("/c/pkgdemo/pkg_lib_lib_wrapped.corptest"))?;
    let unwrapped_lib_txt =
        ok_fs.read_to_string(Path::new("/c/pkgdemo/pkg_lib_lib_unwrapped.corptest"))?;
    let dune_sub_txt = ok_fs.read_to_string(Path::new("/c/pkgdemo/pkg_dune_dune_sub.corptest"))?;
    check(
        staged.staged_wrapper_count == 5
            && wrapped_lib_txt.contains("-open My_archive__")
            && wrapped_lib_txt.contains("-no-alias-deps")
            && wrapped_lib_txt.contains("module A = A")
            && !unwrapped_lib_txt.contains("-open ")
            && unwrapped_lib_txt.contains("plain_lib.cmxa")
            && dune_sub_txt.contains("--install-opam-aliases")
            && dune_sub_txt.contains("%suite_upstream/sub/pkg"),
        "all 5 package wrappers staged with expected flags",
    )
}

/// Covers typestate `fetch` -> `verify_sha256` -> `extract_and_verify_spdx` I/O and tar faults.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn typestate_download_and_extraction_faults_cover_all_branches() -> OlangResult<()> {
    let payload = b"FAKE_TAR_PAYLOAD";
    let manifest = build_demo_manifest(payload)?;
    let spec = manifest
        .suites
        .first()
        .ok_or_else(|| OlangError::CliUsage {
            tool: "test",
            message: String::from("missing spec"),
        })?;
    check(
        spec == &clone_val(spec) && !format!("{spec:?}").is_empty(),
        "spec eq/debug",
    )?;

    let empty_http = StubArchiveFetcher::new();
    check(spec.fetch(&empty_http).is_err(), "http miss err")?;

    let corrupt_http = StubArchiveFetcher::new();
    corrupt_http.register_archive(spec.archive_url.clone(), b"CORRUPTED".to_vec());
    let unv_corrupt = spec.fetch(&corrupt_http)?;
    check(
        !format!("{unv_corrupt:?}").is_empty(),
        "DownloadedArchive debug",
    )?;
    check(
        unv_corrupt.verify_sha256().is_err(),
        "sha256 mismatch rejected",
    )?;

    let good_http = StubArchiveFetcher::new();
    good_http.register_archive(spec.archive_url.clone(), payload.to_vec());
    let runner = RecordedProcessRunner::new();

    for bad_path in ["/c/demo/upstream", "/c/demo/archive.tar.gz"] {
        let ffs = InMemoryFs::new();
        ffs.inject_io_failure(bad_path);
        check(
            spec.fetch(&good_http)?
                .verify_sha256()?
                .extract_and_verify_spdx(Path::new("/c"), &manifest.allowed_spdx, &ffs, &runner)
                .is_err(),
            "fs fault during extract",
        )?;
    }

    assert_tar_and_missing_license_faults(spec, &manifest.allowed_spdx, &good_http, &runner)
}

/// Covers `tar` spawn/exit faults, post-extract listing faults, and missing `LICENSE` rejection.
///
/// # Arguments
/// * `spec` - Target [`olang_corpus::CorpusEntrySpec`].
/// * `allowed` - Allowed [`SpdxLicenseId`] slice.
/// * `good_http` - Populated [`StubArchiveFetcher`].
/// * `runner` - [`RecordedProcessRunner`] queue.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
fn assert_tar_and_missing_license_faults(
    spec: &olang_corpus::CorpusEntrySpec,
    allowed: &[SpdxLicenseId],
    good_http: &StubArchiveFetcher,
    runner: &RecordedProcessRunner,
) -> OlangResult<()> {
    let vfs = InMemoryFs::new();
    check(
        spec.fetch(good_http)?
            .verify_sha256()?
            .extract_and_verify_spdx(Path::new("/c"), allowed, &vfs, runner)
            .is_err(),
        "tar spawn err",
    )?;
    for tar_err in [vec![0xFF_u8], b"tar failed".to_vec()] {
        runner.push_response(Ok(CommandOutput {
            exit_code: ProcessExitCode::new(2),
            raw_stdout: Vec::new(),
            raw_stderr: tar_err,
            duration_ms: 1,
        }));
        check(
            spec.fetch(good_http)?
                .verify_sha256()?
                .extract_and_verify_spdx(Path::new("/c"), allowed, &vfs, runner)
                .is_err(),
            "tar non-zero err",
        )?;
    }

    let list_fail_fs = InMemoryFs::new();
    let fault_after_tar = FaultAfterTar(&list_fail_fs);
    check(
        spec.fetch(good_http)?
            .verify_sha256()?
            .extract_and_verify_spdx(Path::new("/c"), allowed, &list_fail_fs, &fault_after_tar)
            .is_err(),
        "list_files_recursive fault after tar",
    )?;

    runner.push_response(Ok(CommandOutput {
        exit_code: ProcessExitCode::new(0),
        raw_stdout: Vec::new(),
        raw_stderr: Vec::new(),
        duration_ms: 1,
    }));
    let no_lic_fs = InMemoryFs::new();
    check(
        spec.fetch(good_http)?
            .verify_sha256()?
            .extract_and_verify_spdx(Path::new("/c"), allowed, &no_lic_fs, runner)
            .is_err(),
        "missing LICENSE file rejected",
    )
}

/// Covers license mismatches, `stage_lit_suite`, and `verify_staged_corpora`.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn license_verification_and_staging_cover_all_branches() -> OlangResult<()> {
    let payload = b"TAR_DATA";
    let manifest = build_demo_manifest(payload)?;
    let spec = manifest
        .suites
        .first()
        .ok_or_else(|| OlangError::CliUsage {
            tool: "test",
            message: String::from("missing spec"),
        })?;
    let http = StubArchiveFetcher::new();
    http.register_archive(spec.archive_url.clone(), payload.to_vec());
    let runner = RecordedProcessRunner::new();
    let ok_tar = CommandOutput {
        exit_code: ProcessExitCode::new(0),
        raw_stdout: Vec::new(),
        raw_stderr: Vec::new(),
        duration_ms: 1,
    };

    let bad_utf8 = [0xFF_u8];
    for bad_lic in [
        bad_utf8.as_slice(),
        b"GNU Lesser General Public License".as_slice(),
        b"Permission to use, copy, modify, and/or distribute this software for any purpose with copyright notice".as_slice(),
    ] {
        let lfs = InMemoryFs::new();
        lfs.write_bytes(Path::new("/c/demo/upstream/000_sub/README.md"), b"nested")?;
        lfs.write_bytes(Path::new("/c/demo/upstream/BBB_NOTES.txt"), b"root non-license")?;
        lfs.write_bytes(Path::new("/c/demo/upstream/LICENSE"), bad_lic)?;
        runner.push_response(Ok(ok_tar.clone()));
        check(
            spec.fetch(&http)?
                .verify_sha256()?
                .extract_and_verify_spdx(Path::new("/c"), &manifest.allowed_spdx, &lfs, &runner)
                .is_err(),
            "bad or mismatched license rejected",
        )?;
    }

    let disallowed_check: &[SpdxLicenseId] = &[SpdxLicenseId::Isc];
    let lfs_not_allowed = InMemoryFs::new();
    lfs_not_allowed.write_bytes(
        Path::new("/c/demo/upstream/COPYING"),
        b"Permission is hereby granted, free of charge",
    )?;
    runner.push_response(Ok(ok_tar));
    check(
        spec.fetch(&http)?
            .verify_sha256()?
            .extract_and_verify_spdx(Path::new("/c"), disallowed_check, &lfs_not_allowed, &runner)
            .is_err(),
        "license not in allowed slice rejected",
    )?;
    Ok(())
}

/// Covers `stage_lit_suite` write faults and `verify_staged_corpora` checks.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn staging_and_provenance_verification_cover_all_branches() -> OlangResult<()> {
    let payload = b"TAR_DATA";
    let hex = sha256_hex(payload);
    let manifest = build_demo_manifest(payload)?;
    let spec = manifest
        .suites
        .first()
        .ok_or_else(|| OlangError::CliUsage {
            tool: "test",
            message: String::from("missing spec"),
        })?;
    let http = StubArchiveFetcher::new();
    http.register_archive(spec.archive_url.clone(), payload.to_vec());
    let runner = RecordedProcessRunner::new();
    let ok_tar = CommandOutput {
        exit_code: ProcessExitCode::new(0),
        raw_stdout: Vec::new(),
        raw_stderr: Vec::new(),
        duration_ms: 1,
    };

    for fail_target in [
        "/c/demo/PROVENANCE.txt",
        "/c/demo/verify_provenance.corptest",
        "/c/demo/lit.local.cfg",
        "/c/demo/run_test_a.corptest",
        "/c/lit.cfg.py",
    ] {
        let sfs = InMemoryFs::new();
        sfs.write_bytes(
            Path::new("/c/demo/upstream/UNLICENSE"),
            b"Permission is hereby granted, free of charge",
        )?;
        sfs.write_bytes(Path::new("/c/demo/upstream/t.ml"), b"let () = ()")?;
        sfs.write_bytes(Path::new("/c/demo/upstream/test/a.ml"), b"let () = ()")?;
        sfs.inject_io_failure(fail_target);
        runner.push_response(Ok(ok_tar.clone()));
        let audited = spec
            .fetch(&http)?
            .verify_sha256()?
            .extract_and_verify_spdx(Path::new("/c"), &manifest.allowed_spdx, &sfs, &runner)?;
        check(!format!("{audited:?}").is_empty(), "AuditedSuite debug")?;
        check(
            audited
                .stage_lit_suite(Path::new("/c"), Path::new("/bin/olang-test"), &sfs)
                .is_err(),
            "stage write fault",
        )?;
    }

    assert_glob_matcher_branches()?;

    let ok_fs = InMemoryFs::new();
    ok_fs.write_bytes(
        Path::new("/c/demo/upstream/LICENSE.md"),
        b"Permission is hereby granted, free of charge",
    )?;
    ok_fs.write_bytes(Path::new("/c/demo/upstream/test/a.ml"), b"let x = 1")?;
    runner.push_response(Ok(ok_tar));
    let staged: StagedSuite = spec
        .fetch(&http)?
        .verify_sha256()?
        .extract_and_verify_spdx(Path::new("/c"), &manifest.allowed_spdx, &ok_fs, &runner)?
        .stage_lit_suite(Path::new("/c"), Path::new("/bin/olang-test"), &ok_fs)?;
    let staged_other = StagedSuite {
        ml_file_count: 99,
        ..staged.clone()
    };
    let wrapper_text = ok_fs.read_to_string(Path::new("/c/demo/run_test_a.corptest"))?;
    let local_cfg_text = ok_fs.read_to_string(Path::new("/c/demo/lit.local.cfg"))?;
    let root_cfg_text = ok_fs.read_to_string(Path::new("/c/lit.cfg.py"))?;
    check(
        staged.ml_file_count == 1
            && staged.staged_wrapper_count == 1
            && staged.suite_dir == Path::new("/c/demo")
            && wrapper_text.contains("diff-oracle --mode compare --olang-bin")
            && local_cfg_text.contains("%suite_upstream")
            && root_cfg_text.contains("\"%olang\"")
            && staged == clone_val(&staged)
            && staged != staged_other
            && !format!("{staged:?}").is_empty(),
        "StagedSuite metadata and LIT wrappers",
    )?;

    assert_provenance_verification(&manifest, &hex, &ok_fs)
}

/// Exercises [`matches_corpus_glob`] across literal, `*`, and `**` positive and negative branches.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected glob matching results.
fn assert_glob_matcher_branches() -> OlangResult<()> {
    for (pat, rel, expected) in [
        ("test/*.ml", "test/a.ml", true),
        ("test/*.ml", "test/sub/a.ml", false),
        ("test/*.ml", "test/a.mli", false),
        ("test/*.ml", "test", false),
        ("test/a*.ml", "test/a.ml", true),
        ("test/a*b.ml", "test/axxxc.ml", false),
        ("test/prefix*", "test/prefix", true),
        ("test/*", "test/", false),
        ("src/**/*.ml", "src/a.ml", true),
        ("src/**/*.ml", "src/deep/sub/b.ml", true),
        ("src/**/*.ml", "src/deep/sub/b.mli", false),
        ("src/**", "src", true),
        ("a/b", "a/b/c", false),
        ("", "", true),
        ("", "a.ml", false),
    ] {
        check(
            matches_corpus_glob(pat, rel) == expected,
            &format!("matches_corpus_glob({pat:?}, {rel:?})"),
        )?;
    }
    Ok(())
}

/// Exercises `verify_staged_corpora` across full, filtered, missing, and mismatched `PROVENANCE.txt` cases.
///
/// # Arguments
/// * `manifest` - Parsed [`CorpusManifest`].
/// * `hex` - Expected 64-character SHA-256 hex digest.
/// * `ok_fs` - Virtual filesystem containing the staged `demo` suite.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
fn assert_provenance_verification(
    manifest: &CorpusManifest,
    hex: &str,
    ok_fs: &InMemoryFs,
) -> OlangResult<()> {
    check(
        verify_staged_corpora(manifest, Path::new("/c"), None, ok_fs)? == 1
            && verify_staged_corpora(manifest, Path::new("/c"), Some("demo"), ok_fs)? == 1
            && verify_staged_corpora(manifest, Path::new("/c"), Some("unknown"), ok_fs).is_err()
            && verify_staged_corpora(manifest, Path::new("/missing"), None, ok_fs).is_err(),
        "verify_staged_corpora positive and filter/missing errors",
    )?;
    for bad_prov in [
        String::from("sha256=wrong\nspdx=MIT\n"),
        format!("sha256={hex}\nspdx=ISC\n"),
    ] {
        ok_fs.write_bytes(Path::new("/c/demo/PROVENANCE.txt"), bad_prov.as_bytes())?;
        check(
            verify_staged_corpora(manifest, Path::new("/c"), None, ok_fs).is_err(),
            "bad provenance rejected",
        )?;
    }
    Ok(())
}

/// Covers portable `resolve_tar_binary` (`PATH`, `SystemRoot\System32`, `/usr/bin`, fallback) and `sibling_olang_binary`.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected discovery results.
#[test]
fn portable_tar_and_sibling_olang_discovery_cover_all_branches() -> OlangResult<()> {
    let empty_fs = InMemoryFs::new();
    check(
        resolve_tar_binary(None, None, &empty_fs) == Path::new("tar"),
        "fallback to bare tar when absent",
    )?;

    let usr_fs = InMemoryFs::new();
    usr_fs.write_bytes(Path::new("/usr/bin/tar"), b"")?;
    check(
        resolve_tar_binary(Some(OsStr::new("/empty/dir")), None, &usr_fs)
            == Path::new("/usr/bin/tar"),
        "discovers /usr/bin/tar after missing PATH dir",
    )?;

    let sys_fs = InMemoryFs::new();
    sys_fs.write_bytes(Path::new("/win/System32/tar.exe"), b"")?;
    check(
        resolve_tar_binary(None, Some(OsStr::new("/win")), &sys_fs)
            == Path::new("/win/System32/tar.exe"),
        "discovers SystemRoot/System32/tar.exe",
    )?;

    let path_fs = InMemoryFs::new();
    path_fs.write_bytes(Path::new("/custom/bin/tar.exe"), b"")?;
    check(
        resolve_tar_binary(
            Some(OsStr::new("/custom/bin")),
            Some(OsStr::new("/win")),
            &path_fs,
        ) == Path::new("/custom/bin/tar.exe"),
        "PATH tar.exe takes precedence over SystemRoot",
    )?;

    check(
        sibling_olang_binary(Path::new("/bin/olang-test")) == Path::new("/bin/olang")
            && sibling_olang_binary(Path::new("/bin/olang-test.opt")) == Path::new("/bin/olang")
            && sibling_olang_binary(Path::new("/bin/olang-test.exe"))
                == Path::new("/bin/olang.exe")
            && sibling_olang_binary(Path::new("/bin/OLANG-TEST.EXE"))
                == Path::new("/bin/olang.exe"),
        "sibling_olang_binary preserves .exe suffix on Windows paths",
    )
}
