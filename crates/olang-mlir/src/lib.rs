// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Typestate `melior` + LLVM/MLIR 23 IRDL dialect engine for `hloml` and `oml`.
//!
//! Enforces at compile time via [`MlirEngine`] typestates ([`Unregistered`] ->
//! [`DialectsRegistered`]) that no OCaml MLIR module can be parsed or verified
//! until both `hloml` and `oml` IRDL dialects have been registered.

use std::marker::PhantomData;

use melior::{
    Context,
    dialect::DialectRegistry,
    ir::Module,
    utility::register_all_dialects,
};
use mlir_sys::{MlirLogicalResult, MlirModule, mlirLoadIRDLDialects};
use olang_error::{OlangError, OlangResult};
use olang_types::paths::MlirSourcePath;

/// Embedded High-Level OCaml 5 MLIR dialect specification (`dialects/hloml.irdl.mlir`).
pub const HLOML_IRDL_SPEC: &str = include_str!("../../../dialects/hloml.irdl.mlir");

/// Embedded Low-Level OCaml 5 runtime/GC MLIR dialect specification (`dialects/oml.irdl.mlir`).
pub const OML_IRDL_SPEC: &str = include_str!("../../../dialects/oml.irdl.mlir");

/// Typestate marker indicating custom `olang` dialects have not yet been loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unregistered;

/// Typestate marker guaranteeing `hloml` and `oml` IRDL dialects are registered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DialectsRegistered;

/// Canonical pretty-printed text of an MLIR module that passed parsing and IRDL verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedMlirText(String);

impl VerifiedMlirText {
    /// Wraps verified canonical MLIR text.
    ///
    /// # Arguments
    /// * `rendered` - Canonical MLIR text printed by `Operation::to_string`.
    ///
    /// # Returns
    /// [`VerifiedMlirText`] newtype.
    #[must_use]
    pub const fn new(rendered: String) -> Self {
        Self(rendered)
    }

    /// Borrows the canonical MLIR text slice.
    ///
    /// # Returns
    /// Canonical MLIR `&str`.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Abstract MLIR context & IRDL registration backend enabling 100% branch-tested error paths.
pub trait MlirBackendPort: std::fmt::Debug {
    /// Parses an IRDL specification and registers its dialect(s) into the underlying MLIR context.
    ///
    /// # Arguments
    /// * `dialect_name` - Dialect namespace label (`"hloml"` or `"oml"`).
    /// * `irdl_source` - Full `.irdl.mlir` specification source text.
    ///
    /// # Errors
    /// Returns [`OlangError::MlirIrdlRegistration`] if parsing or C-API registration fails.
    fn register_irdl_dialect(&mut self, dialect_name: &str, irdl_source: &str) -> OlangResult<()>;

    /// Parses, verifies, and canonically prints an MLIR module.
    ///
    /// # Arguments
    /// * `artifact_name` - Source filename or `<stdin>` label for diagnostics.
    /// * `mlir_source` - Textual MLIR module to parse and verify.
    ///
    /// # Returns
    /// [`VerifiedMlirText`] containing the canonical roundtrip MLIR output.
    ///
    /// # Errors
    /// Returns [`OlangError::MlirParse`] if parsing or operation verification fails.
    fn parse_and_verify(
        &self,
        artifact_name: &str,
        mlir_source: &str,
    ) -> OlangResult<VerifiedMlirText>;

    /// Returns the ordered list of dynamically registered `olang` dialect names.
    ///
    /// # Returns
    /// Slice of registered dialect identifiers.
    fn registered_dialects(&self) -> &[String];
}

/// Low-level C-API function signature for loading IRDL dialects from an `MlirModule`.
pub type IrdlLoadFn = unsafe extern "C" fn(MlirModule) -> MlirLogicalResult;

/// Production [`MlirBackendPort`] backed by `melior::Context` and LLVM/MLIR 23 C API.
pub struct MeliorBackend {
    /// Owned `melior` MLIR context with upstream dialects loaded.
    context: Context,
    /// Dynamically registered IRDL dialect names.
    dialects: Vec<String>,
    /// Injectable C-API IRDL loader (defaults to `mlir_sys::mlirLoadIRDLDialects`).
    irdl_loader: IrdlLoadFn,
}

impl std::fmt::Debug for MeliorBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MeliorBackend")
            .field("dialects", &self.dialects)
            .finish_non_exhaustive()
    }
}

impl Default for MeliorBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl MeliorBackend {
    /// Initializes a new [`MeliorBackend`] with all standard upstream MLIR dialects loaded.
    ///
    /// # Returns
    /// Ready-to-register [`MeliorBackend`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_irdl_loader(mlirLoadIRDLDialects)
    }

    /// Initializes a [`MeliorBackend`] with a custom IRDL loader function (used for C-API fault testing).
    ///
    /// # Arguments
    /// * `irdl_loader` - C-API function pointer invoked to register parsed IRDL modules.
    ///
    /// # Returns
    /// Configured [`MeliorBackend`].
    #[must_use]
    pub fn with_irdl_loader(irdl_loader: IrdlLoadFn) -> Self {
        let registry = DialectRegistry::new();
        register_all_dialects(&registry);
        let context = Context::new();
        context.append_dialect_registry(&registry);
        context.load_all_available_dialects();
        Self {
            context,
            dialects: Vec::new(),
            irdl_loader,
        }
    }
}

impl MlirBackendPort for MeliorBackend {
    fn register_irdl_dialect(&mut self, dialect_name: &str, irdl_source: &str) -> OlangResult<()> {
        let module = Module::parse(&self.context, irdl_source).ok_or_else(|| {
            OlangError::MlirIrdlRegistration {
                dialect: dialect_name.to_owned(),
                reason: String::from("failed to parse IRDL specification module"),
            }
        })?;
        // SAFETY: `module.to_raw()` is a live, verified `MlirModule` owned by `module` and bound to `self.context`.
        let status = unsafe { (self.irdl_loader)(module.to_raw()) };
        if status.value == 0 {
            return Err(OlangError::MlirIrdlRegistration {
                dialect: dialect_name.to_owned(),
                reason: String::from("mlirLoadIRDLDialects returned logical failure"),
            });
        }
        self.dialects.push(dialect_name.to_owned());
        Ok(())
    }

    fn parse_and_verify(
        &self,
        artifact_name: &str,
        mlir_source: &str,
    ) -> OlangResult<VerifiedMlirText> {
        let module =
            Module::parse(&self.context, mlir_source).ok_or_else(|| OlangError::MlirParse {
                artifact: artifact_name.to_owned(),
                diagnostic: String::from("MLIR parser or IRDL operation verifier rejected module"),
            })?;
        Ok(VerifiedMlirText::new(module.as_operation().to_string()))
    }

    fn registered_dialects(&self) -> &[String] {
        &self.dialects
    }
}

/// Compile-time typestate wrapper around a borrowed [`MlirBackendPort`].
#[derive(Debug)]
pub struct MlirEngine<'a, State> {
    /// Borrowed MLIR backend port implementation.
    backend: &'a mut dyn MlirBackendPort,
    /// Zero-sized typestate marker (`Unregistered` or `DialectsRegistered`).
    _state: PhantomData<State>,
}

impl<'a> MlirEngine<'a, Unregistered> {
    /// Wraps an [`MlirBackendPort`] in the initial [`Unregistered`] typestate.
    ///
    /// # Arguments
    /// * `backend` - Mutable reference to an [`MlirBackendPort`].
    ///
    /// # Returns
    /// [`MlirEngine<'a, Unregistered>`].
    #[must_use]
    pub fn new(backend: &'a mut dyn MlirBackendPort) -> Self {
        Self {
            backend,
            _state: PhantomData,
        }
    }

    /// Dynamically registers both `hloml` and `oml` IRDL dialects and transitions to [`DialectsRegistered`].
    ///
    /// # Returns
    /// Typestate-upgraded [`MlirEngine<'a, DialectsRegistered>`].
    ///
    /// # Errors
    /// Returns [`OlangError::MlirIrdlRegistration`] if either `hloml` or `oml` fails registration.
    pub fn register_olang_dialects(self) -> OlangResult<MlirEngine<'a, DialectsRegistered>> {
        self.backend.register_irdl_dialect("hloml", HLOML_IRDL_SPEC)?;
        self.backend.register_irdl_dialect("oml", OML_IRDL_SPEC)?;
        Ok(MlirEngine {
            backend: self.backend,
            _state: PhantomData,
        })
    }
}

impl MlirEngine<'_, DialectsRegistered> {
    /// Parses, verifies, and roundtrip-prints an MLIR module located at `path`.
    ///
    /// # Arguments
    /// * `path` - Validated [`MlirSourcePath`] label.
    /// * `source` - Textual MLIR module source.
    ///
    /// # Returns
    /// [`VerifiedMlirText`] canonical representation.
    ///
    /// # Errors
    /// Returns [`OlangError::MlirParse`] if syntax or dialect verification fails.
    pub fn parse_and_verify_module(
        &self,
        path: &MlirSourcePath,
        source: &str,
    ) -> OlangResult<VerifiedMlirText> {
        self.backend
            .parse_and_verify(&path.as_path().display().to_string(), source)
    }

    /// Parses, verifies, and roundtrip-prints an MLIR module read from standard input.
    ///
    /// # Arguments
    /// * `source` - Textual MLIR module source from stdin.
    ///
    /// # Returns
    /// [`VerifiedMlirText`] canonical representation.
    ///
    /// # Errors
    /// Returns [`OlangError::MlirParse`] if syntax or dialect verification fails.
    pub fn parse_and_verify_stdin(&self, source: &str) -> OlangResult<VerifiedMlirText> {
        self.backend.parse_and_verify("<stdin>", source)
    }

    /// Returns the list of registered `olang` dialects (`["hloml", "oml"]`).
    ///
    /// # Returns
    /// Slice of dialect names.
    #[must_use]
    pub fn registered_dialects(&self) -> &[String] {
        self.backend.registered_dialects()
    }
}
