// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Integration tests achieving 100% function, line, region, and branch coverage for `olang-mlir`.

use mlir_sys::{MlirLogicalResult, MlirModule};
use olang_error::{OlangError, OlangResult};
use olang_mlir::{
    DialectsRegistered, HLOML_IRDL_SPEC, MeliorBackend, MlirBackendPort, MlirEngine,
    Unregistered, VerifiedMlirText,
};
use olang_types::paths::MlirSourcePath;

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
            tool: "mlir_coverage",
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

/// C-API stub returning `MlirLogicalResult { value: 0 }` (failure) on the first call.
///
/// # Arguments
/// * `_module` - Ignored `MlirModule` handle.
///
/// # Returns
/// Failure `MlirLogicalResult`.
///
/// # Safety
/// Safe to invoke with any `MlirModule` value as the handle is not dereferenced.
const unsafe extern "C" fn always_fail_irdl_loader(_module: MlirModule) -> MlirLogicalResult {
    MlirLogicalResult { value: 0 }
}

/// Fake [`MlirBackendPort`] failing exclusively on `"oml"` registration to cover second `?` region.
#[derive(Debug, Default)]
struct FailOnOmlBackend {
    /// Recorded registered dialects.
    dialects: Vec<String>,
}

impl MlirBackendPort for FailOnOmlBackend {
    fn register_irdl_dialect(&mut self, dialect_name: &str, _irdl_source: &str) -> OlangResult<()> {
        if dialect_name == "oml" {
            return Err(OlangError::MlirIrdlRegistration {
                dialect: String::from("oml"),
                reason: String::from("simulated oml failure"),
            });
        }
        self.dialects.push(dialect_name.to_owned());
        Ok(())
    }

    fn parse_and_verify(
        &self,
        _artifact_name: &str,
        mlir_source: &str,
    ) -> OlangResult<VerifiedMlirText> {
        Ok(VerifiedMlirText::new(mlir_source.to_owned()))
    }

    fn registered_dialects(&self) -> &[String] {
        &self.dialects
    }
}

/// Exercises real `MeliorBackend` IRDL registration, `hloml`/`oml` verification, and error branches.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn melior_engine_registers_dialects_and_verifies_ir() -> OlangResult<()> {
    let u = Unregistered;
    let r = DialectsRegistered;
    check(
        u == clone_val(&u) && r == clone_val(&r) && !format!("{u:?}{r:?}").is_empty(),
        "typestate markers eq/debug",
    )?;

    let vt_a = VerifiedMlirText::new(String::from("module {}"));
    let vt_b = VerifiedMlirText::new(String::from("module { }"));
    check(
        vt_a.as_str() == "module {}"
            && vt_a == clone_val(&vt_a)
            && vt_a != vt_b
            && !format!("{vt_a:?}").is_empty(),
        "VerifiedMlirText",
    )?;

    let default_backend = MeliorBackend::default();
    check(!format!("{default_backend:?}").is_empty(), "MeliorBackend debug/default")?;

    let mut parse_err_backend = MeliorBackend::new();
    check(
        parse_err_backend
            .register_irdl_dialect("broken", "not valid mlir {{{")
            .is_err(),
        "broken irdl rejected",
    )?;

    let mut failing_backend = MeliorBackend::with_irdl_loader(always_fail_irdl_loader);
    let failing_engine = MlirEngine::new(&mut failing_backend);
    check(
        failing_engine.register_olang_dialects().is_err(),
        "c-api 0 status rejected",
    )?;

    let mut fail_oml_backend = FailOnOmlBackend::default();
    let fail_oml_engine = MlirEngine::new(&mut fail_oml_backend);
    check(
        fail_oml_engine.register_olang_dialects().is_err(),
        "second dialect registration err region",
    )?;

    let mut real_backend = MeliorBackend::new();
    let unregistered = MlirEngine::new(&mut real_backend);
    check(!format!("{unregistered:?}").is_empty(), "MlirEngine debug")?;
    let engine = unregistered.register_olang_dialects()?;
    check(
        engine.registered_dialects() == [String::from("hloml"), String::from("oml")],
        "both dialects registered",
    )?;

    let sample_hloml_and_oml = r#"
module {
  func.func @ocaml5_demo(%x: !hloml.int, %ds: !oml.domain_state) -> !oml.value {
    %sum = "hloml.int_add"(%x, %x) : (!hloml.int, !hloml.int) -> !hloml.int
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    %tagged = "oml.tag_int"(%sum) : (!hloml.int) -> !oml.value
    return %tagged : !oml.value
  }
}
"#;
    let path = MlirSourcePath::new("demo.mlir")?;
    let printed = engine.parse_and_verify_module(&path, sample_hloml_and_oml)?;
    check(
        printed.as_str().contains("hloml.int_add") && printed.as_str().contains("oml.tag_int"),
        "roundtrip printed ops",
    )?;
    let printed_stdin = engine.parse_and_verify_stdin(printed.as_str())?;
    check(printed_stdin == printed, "idempotent roundtrip")?;

    let bad_operand_count = r#"
module {
  func.func @bad(%x: !hloml.int) -> !hloml.int {
    %y = "hloml.int_add"(%x) : (!hloml.int) -> !hloml.int
    return %y : !hloml.int
  }
}
"#;
    check(
        engine.parse_and_verify_module(&path, bad_operand_count).is_err(),
        "IRDL verifier rejects wrong arity on module",
    )?;
    check(
        engine.parse_and_verify_stdin("unregistered.op").is_err(),
        "invalid stdin mlir rejected",
    )?;
    check(!HLOML_IRDL_SPEC.is_empty(), "HLOML spec non-empty")?;
    Ok(())
}
