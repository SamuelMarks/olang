// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Compiler diagnostic and multi-span ANSI errortrace rendering for [`OlangError`].

use std::fmt::Write as _;
use std::path::Path;

use crate::error_enum::OlangError;
use crate::styles::{DiagnosticColorMode, DiagnosticErrorStyle, TerminalAnsiSupport, TypeDiffStep};

impl OlangError {
    /// Renders a compiler diagnostic honoring `-error-style`, `-color`, and multi-span [`TypeDiffStep`] errortraces.
    ///
    /// # Arguments
    /// * `style` - [`DiagnosticErrorStyle`] (`Contextual` multi-line errortrace vs `Short` single-line).
    /// * `color` - [`DiagnosticColorMode`] (`Auto`, `Always`, or `Never`).
    /// * `terminal` - [`TerminalAnsiSupport`] capability of the output stream.
    /// * `errortrace` - Ordered unification [`TypeDiffStep`] frames (appended when `style` is `Contextual`).
    ///
    /// # Returns
    /// `Some(rendered_diagnostic)` for source-located compiler errors, or `None` for non-diagnostic errors.
    #[must_use]
    pub fn format_styled_diagnostic(
        &self,
        style: DiagnosticErrorStyle,
        color: DiagnosticColorMode,
        terminal: TerminalAnsiSupport,
        errortrace: &[TypeDiffStep],
    ) -> Option<String> {
        let primary = self.format_compiler_diagnostic()?;
        let ansi = color.uses_ansi(terminal);
        let styled_primary = if ansi {
            primary.replacen(": error: ", ": \x1b[1;31merror:\x1b[0m ", 1)
        } else {
            primary
        };
        if style == DiagnosticErrorStyle::Short || errortrace.is_empty() {
            return Some(styled_primary);
        }
        let (trace_tag, note_tag, help_tag) = if ansi {
            (
                "\x1b[1;36mtrace:\x1b[0m",
                "\x1b[1;34mnote:\x1b[0m",
                "\x1b[1;32mhelp:\x1b[0m",
            )
        } else {
            ("trace:", "note:", "help:")
        };
        let mut out = styled_primary;
        for step in errortrace {
            let _ = write!(
                out,
                "\n  = {trace_tag} type '{}' is not compatible with type '{}'",
                step.actual_head, step.expected_head
            );
            if let Some(span) = &step.secondary_span {
                let _ = write!(
                    out,
                    "\n  --> {}:{}:{}: {note_tag} {}",
                    span.file.display(),
                    span.line,
                    span.column,
                    span.label
                );
            }
            if let Some(hint) = &step.suggestion {
                let _ = write!(out, "\n  = {help_tag} {hint}");
            }
        }
        Some(out)
    }

    /// Formats source-location compiler errors as `<file>:<line>:<col>: error: <message>`.
    ///
    /// # Returns
    /// `Some(formatted_line)` for frontend/semantic/lowering diagnostics carrying source coordinates,
    /// or `None` for infrastructure, CLI, oracle, audit, codegen, and runtime errors.
    #[must_use]
    pub fn format_compiler_diagnostic(&self) -> Option<String> {
        match self {
            Self::Preprocess {
                file,
                line,
                message,
            } => Some(fmt_loc_err(file, *line, 1, message)),
            Self::Lexical {
                file,
                line,
                column,
                message,
            } => Some(fmt_loc_err(file, *line, *column, message)),
            Self::Syntax {
                file,
                line,
                column,
                expected,
                found,
            } => Some(fmt_loc_err(
                file,
                *line,
                *column,
                format!("syntax error: expected {expected}, found {found}"),
            )),
            Self::NameResolution { .. }
            | Self::TypeMismatch { .. }
            | Self::GadtScopeEscape { .. }
            | Self::ModuleSignatureMismatch { .. }
            | Self::RecursiveModuleUnsafe { .. }
            | Self::PatternCheck { .. }
            | Self::AstLowering { .. }
            | Self::Io { .. }
            | Self::Utf8 { .. }
            | Self::InvalidDomainValue { .. }
            | Self::IntegerOutOfRange { .. }
            | Self::ProcessSpawn { .. }
            | Self::ProcessTimeout { .. }
            | Self::ProcessNonZeroExit { .. }
            | Self::MlirParse { .. }
            | Self::MlirIrdlRegistration { .. }
            | Self::MlirVerification { .. }
            | Self::DirectiveSyntax { .. }
            | Self::DirectiveMismatch { .. }
            | Self::SymbolDumpMismatch { .. }
            | Self::CmiRoundtripMismatch { .. }
            | Self::OracleCalibrationFailure { .. }
            | Self::OracleComparisonMismatch { .. }
            | Self::ProvenanceViolation { .. }
            | Self::CorpusChecksumMismatch { .. }
            | Self::CorpusDisallowedLicense { .. }
            | Self::ManifestParse { .. }
            | Self::JsonParse { .. }
            | Self::DocCoverageViolation { .. }
            | Self::TestCoverageViolation { .. }
            | Self::CodeHygieneViolation { .. }
            | Self::FileLineLimitExceeded { .. }
            | Self::PythonHygieneViolation { .. }
            | Self::ShellHygieneViolation { .. }
            | Self::ScriptCoverageViolation { .. }
            | Self::DynamicLibraryOp { .. }
            | Self::VmFilesystemOp { .. }
            | Self::VmFunctionalCompare { .. }
            | Self::FiberContinuationAlreadyResumed
            | Self::FuzzGeneration { .. }
            | Self::PhaseNotImplemented { .. }
            | Self::CliUsage { .. }
            | Self::CmiSerialization { .. }
            | Self::MlirPassFailure { .. }
            | Self::LlvmCodegen { .. }
            | Self::NativeLink { .. }
            | Self::RuntimeFault { .. }
            | Self::LlvmDialectBuild { .. }
            | Self::MsvcToolchainDiscovery { .. }
            | Self::PeImageParse { .. }
            | Self::PgoProfile { .. }
            | Self::WasmToolchainDiscovery { .. }
            | Self::WasmBinaryValidation { .. }
            | Self::WasmBindingsGeneration { .. }
            | Self::WasmOptimization { .. }
            | Self::UninterpretedExtension { .. }
            | Self::InconsistentAssumptions { .. }
            | Self::PrivateTypeViolation { .. }
            | Self::InvalidVarianceOrInjectivity { .. }
            | Self::UnboxedAttributeInvalid { .. }
            | Self::CyclicTypeAbbreviation { .. }
            | Self::FormatStringInvalid { .. }
            | Self::ArchivePackaging { .. }
            | Self::BytecodeExecution { .. }
            | Self::ToolGeneration { .. }
            | Self::LspProtocol { .. }
            | Self::BinaryArtifactCodec { .. }
            | Self::DynlinkError { .. }
            | Self::PpxBridgeProtocol { .. }
            | Self::StackOverflowRecovered { .. }
            | Self::FatalAlert { .. }
            | Self::UnsupportedOcamlStandard { .. } => self.format_typing_diagnostic(),
        }
    }

    /// Formats name-resolution, type-mismatch, and downstream semantic diagnostics.
    ///
    /// # Returns
    /// `Some(formatted_line)` for typing/semantic/lowering diagnostics, or `None` otherwise.
    #[must_use]
    fn format_typing_diagnostic(&self) -> Option<String> {
        match self {
            Self::NameResolution {
                file,
                line,
                column,
                symbol,
                namespace,
                reason,
            } => Some(fmt_name_res_err(
                file, *line, *column, namespace, symbol, reason,
            )),
            Self::TypeMismatch {
                file,
                line,
                column,
                expected_ty,
                actual_ty,
                detail,
            } => Some(fmt_type_mismatch(
                file,
                *line,
                *column,
                expected_ty,
                actual_ty,
                detail,
            )),
            Self::Preprocess { .. }
            | Self::Lexical { .. }
            | Self::Syntax { .. }
            | Self::GadtScopeEscape { .. }
            | Self::ModuleSignatureMismatch { .. }
            | Self::RecursiveModuleUnsafe { .. }
            | Self::PatternCheck { .. }
            | Self::AstLowering { .. }
            | Self::Io { .. }
            | Self::Utf8 { .. }
            | Self::InvalidDomainValue { .. }
            | Self::IntegerOutOfRange { .. }
            | Self::ProcessSpawn { .. }
            | Self::ProcessTimeout { .. }
            | Self::ProcessNonZeroExit { .. }
            | Self::MlirParse { .. }
            | Self::MlirIrdlRegistration { .. }
            | Self::MlirVerification { .. }
            | Self::DirectiveSyntax { .. }
            | Self::DirectiveMismatch { .. }
            | Self::SymbolDumpMismatch { .. }
            | Self::CmiRoundtripMismatch { .. }
            | Self::OracleCalibrationFailure { .. }
            | Self::OracleComparisonMismatch { .. }
            | Self::ProvenanceViolation { .. }
            | Self::CorpusChecksumMismatch { .. }
            | Self::CorpusDisallowedLicense { .. }
            | Self::ManifestParse { .. }
            | Self::JsonParse { .. }
            | Self::DocCoverageViolation { .. }
            | Self::TestCoverageViolation { .. }
            | Self::CodeHygieneViolation { .. }
            | Self::FileLineLimitExceeded { .. }
            | Self::PythonHygieneViolation { .. }
            | Self::ShellHygieneViolation { .. }
            | Self::ScriptCoverageViolation { .. }
            | Self::DynamicLibraryOp { .. }
            | Self::VmFilesystemOp { .. }
            | Self::VmFunctionalCompare { .. }
            | Self::FiberContinuationAlreadyResumed
            | Self::FuzzGeneration { .. }
            | Self::PhaseNotImplemented { .. }
            | Self::CliUsage { .. }
            | Self::CmiSerialization { .. }
            | Self::MlirPassFailure { .. }
            | Self::LlvmCodegen { .. }
            | Self::NativeLink { .. }
            | Self::RuntimeFault { .. }
            | Self::LlvmDialectBuild { .. }
            | Self::MsvcToolchainDiscovery { .. }
            | Self::PeImageParse { .. }
            | Self::PgoProfile { .. }
            | Self::WasmToolchainDiscovery { .. }
            | Self::WasmBinaryValidation { .. }
            | Self::WasmBindingsGeneration { .. }
            | Self::WasmOptimization { .. }
            | Self::UninterpretedExtension { .. }
            | Self::InconsistentAssumptions { .. }
            | Self::PrivateTypeViolation { .. }
            | Self::InvalidVarianceOrInjectivity { .. }
            | Self::UnboxedAttributeInvalid { .. }
            | Self::CyclicTypeAbbreviation { .. }
            | Self::FormatStringInvalid { .. }
            | Self::ArchivePackaging { .. }
            | Self::BytecodeExecution { .. }
            | Self::ToolGeneration { .. }
            | Self::LspProtocol { .. }
            | Self::BinaryArtifactCodec { .. }
            | Self::DynlinkError { .. }
            | Self::PpxBridgeProtocol { .. }
            | Self::StackOverflowRecovered { .. }
            | Self::FatalAlert { .. }
            | Self::UnsupportedOcamlStandard { .. } => self.format_sema_diagnostic(),
        }
    }

    /// Formats GADT, module, pattern, soundness, and AST-lowering compiler diagnostics with source coordinates.
    ///
    /// # Returns
    /// `Some(formatted_line)` for advanced semantic/lowering diagnostics, or `None` otherwise.
    #[must_use]
    pub fn format_sema_diagnostic(&self) -> Option<String> {
        match self {
            Self::GadtScopeEscape {
                file,
                line,
                column,
                skolem_name,
            } => Some(fmt_loc_err(
                file,
                *line,
                *column,
                format!("existential/local type '{skolem_name}' would escape its scope"),
            )),
            Self::ModuleSignatureMismatch {
                file,
                line,
                column,
                component,
                reason,
            } => Some(fmt_loc_err(
                file,
                *line,
                *column,
                format!("signature mismatch for '{component}': {reason}"),
            )),
            Self::RecursiveModuleUnsafe { .. }
            | Self::PatternCheck { .. }
            | Self::AstLowering { .. }
            | Self::UninterpretedExtension { .. }
            | Self::PrivateTypeViolation { .. }
            | Self::InvalidVarianceOrInjectivity { .. }
            | Self::UnboxedAttributeInvalid { .. }
            | Self::CyclicTypeAbbreviation { .. }
            | Self::FormatStringInvalid { .. }
            | Self::Preprocess { .. }
            | Self::Lexical { .. }
            | Self::Syntax { .. }
            | Self::NameResolution { .. }
            | Self::TypeMismatch { .. }
            | Self::Io { .. }
            | Self::Utf8 { .. }
            | Self::InvalidDomainValue { .. }
            | Self::IntegerOutOfRange { .. }
            | Self::ProcessSpawn { .. }
            | Self::ProcessTimeout { .. }
            | Self::ProcessNonZeroExit { .. }
            | Self::MlirParse { .. }
            | Self::MlirIrdlRegistration { .. }
            | Self::MlirVerification { .. }
            | Self::DirectiveSyntax { .. }
            | Self::DirectiveMismatch { .. }
            | Self::SymbolDumpMismatch { .. }
            | Self::CmiRoundtripMismatch { .. }
            | Self::OracleCalibrationFailure { .. }
            | Self::OracleComparisonMismatch { .. }
            | Self::ProvenanceViolation { .. }
            | Self::CorpusChecksumMismatch { .. }
            | Self::CorpusDisallowedLicense { .. }
            | Self::ManifestParse { .. }
            | Self::JsonParse { .. }
            | Self::DocCoverageViolation { .. }
            | Self::TestCoverageViolation { .. }
            | Self::CodeHygieneViolation { .. }
            | Self::FileLineLimitExceeded { .. }
            | Self::PythonHygieneViolation { .. }
            | Self::ShellHygieneViolation { .. }
            | Self::ScriptCoverageViolation { .. }
            | Self::DynamicLibraryOp { .. }
            | Self::VmFilesystemOp { .. }
            | Self::VmFunctionalCompare { .. }
            | Self::FiberContinuationAlreadyResumed
            | Self::FuzzGeneration { .. }
            | Self::PhaseNotImplemented { .. }
            | Self::CliUsage { .. }
            | Self::CmiSerialization { .. }
            | Self::MlirPassFailure { .. }
            | Self::LlvmCodegen { .. }
            | Self::NativeLink { .. }
            | Self::RuntimeFault { .. }
            | Self::LlvmDialectBuild { .. }
            | Self::MsvcToolchainDiscovery { .. }
            | Self::PeImageParse { .. }
            | Self::PgoProfile { .. }
            | Self::WasmToolchainDiscovery { .. }
            | Self::WasmBinaryValidation { .. }
            | Self::WasmBindingsGeneration { .. }
            | Self::WasmOptimization { .. }
            | Self::InconsistentAssumptions { .. }
            | Self::ArchivePackaging { .. }
            | Self::BytecodeExecution { .. }
            | Self::ToolGeneration { .. }
            | Self::LspProtocol { .. }
            | Self::BinaryArtifactCodec { .. }
            | Self::DynlinkError { .. }
            | Self::PpxBridgeProtocol { .. }
            | Self::StackOverflowRecovered { .. }
            | Self::FatalAlert { .. }
            | Self::UnsupportedOcamlStandard { .. } => self.format_lowering_diagnostic(),
        }
    }

    /// Formats recursive-module, pattern-matrix, AST-lowering, and soundness diagnostics.
    ///
    /// # Returns
    /// `Some(formatted_line)` for lowering/soundness variants, or `None` otherwise.
    #[must_use]
    fn format_lowering_diagnostic(&self) -> Option<String> {
        match self {
            Self::RecursiveModuleUnsafe {
                file,
                line,
                cycle_summary,
            } => Some(fmt_rec_mod_err(file, *line, cycle_summary)),
            Self::PatternCheck {
                file,
                line,
                column,
                reason,
            } => Some(fmt_loc_err(file, *line, *column, reason)),
            Self::AstLowering {
                phase,
                file,
                line,
                reason,
            } => Some(fmt_lowering_err(file, *line, phase, reason)),
            Self::UninterpretedExtension { .. }
            | Self::PrivateTypeViolation { .. }
            | Self::InvalidVarianceOrInjectivity { .. }
            | Self::UnboxedAttributeInvalid { .. }
            | Self::CyclicTypeAbbreviation { .. }
            | Self::FormatStringInvalid { .. }
            | Self::Preprocess { .. }
            | Self::Lexical { .. }
            | Self::Syntax { .. }
            | Self::NameResolution { .. }
            | Self::TypeMismatch { .. }
            | Self::GadtScopeEscape { .. }
            | Self::ModuleSignatureMismatch { .. }
            | Self::Io { .. }
            | Self::Utf8 { .. }
            | Self::InvalidDomainValue { .. }
            | Self::IntegerOutOfRange { .. }
            | Self::ProcessSpawn { .. }
            | Self::ProcessTimeout { .. }
            | Self::ProcessNonZeroExit { .. }
            | Self::MlirParse { .. }
            | Self::MlirIrdlRegistration { .. }
            | Self::MlirVerification { .. }
            | Self::DirectiveSyntax { .. }
            | Self::DirectiveMismatch { .. }
            | Self::SymbolDumpMismatch { .. }
            | Self::CmiRoundtripMismatch { .. }
            | Self::OracleCalibrationFailure { .. }
            | Self::OracleComparisonMismatch { .. }
            | Self::ProvenanceViolation { .. }
            | Self::CorpusChecksumMismatch { .. }
            | Self::CorpusDisallowedLicense { .. }
            | Self::ManifestParse { .. }
            | Self::JsonParse { .. }
            | Self::DocCoverageViolation { .. }
            | Self::TestCoverageViolation { .. }
            | Self::CodeHygieneViolation { .. }
            | Self::FileLineLimitExceeded { .. }
            | Self::PythonHygieneViolation { .. }
            | Self::ShellHygieneViolation { .. }
            | Self::ScriptCoverageViolation { .. }
            | Self::DynamicLibraryOp { .. }
            | Self::VmFilesystemOp { .. }
            | Self::VmFunctionalCompare { .. }
            | Self::FiberContinuationAlreadyResumed
            | Self::FuzzGeneration { .. }
            | Self::PhaseNotImplemented { .. }
            | Self::CliUsage { .. }
            | Self::CmiSerialization { .. }
            | Self::MlirPassFailure { .. }
            | Self::LlvmCodegen { .. }
            | Self::NativeLink { .. }
            | Self::RuntimeFault { .. }
            | Self::LlvmDialectBuild { .. }
            | Self::MsvcToolchainDiscovery { .. }
            | Self::PeImageParse { .. }
            | Self::PgoProfile { .. }
            | Self::WasmToolchainDiscovery { .. }
            | Self::WasmBinaryValidation { .. }
            | Self::WasmBindingsGeneration { .. }
            | Self::WasmOptimization { .. }
            | Self::InconsistentAssumptions { .. }
            | Self::ArchivePackaging { .. }
            | Self::BytecodeExecution { .. }
            | Self::ToolGeneration { .. }
            | Self::LspProtocol { .. }
            | Self::BinaryArtifactCodec { .. }
            | Self::DynlinkError { .. }
            | Self::PpxBridgeProtocol { .. }
            | Self::StackOverflowRecovered { .. }
            | Self::FatalAlert { .. }
            | Self::UnsupportedOcamlStandard { .. } => self.format_soundness_diagnostic(),
        }
    }

    /// Formats OCaml 5.5 extension, private-type, and variance/injectivity diagnostics.
    ///
    /// # Returns
    /// `Some(formatted_line)` for soundness/format variants, or `None` otherwise.
    #[must_use]
    fn format_soundness_diagnostic(&self) -> Option<String> {
        match self {
            Self::UninterpretedExtension {
                file,
                line,
                column,
                ext_name,
            } => Some(fmt_ext_err(file, *line, *column, ext_name)),
            Self::PrivateTypeViolation {
                file,
                line,
                column,
                type_name,
                reason,
            } => Some(fmt_priv_type_err(file, *line, *column, type_name, reason)),
            Self::UnboxedAttributeInvalid { .. }
            | Self::InvalidVarianceOrInjectivity { .. }
            | Self::CyclicTypeAbbreviation { .. }
            | Self::FormatStringInvalid { .. }
            | Self::Preprocess { .. }
            | Self::Lexical { .. }
            | Self::Syntax { .. }
            | Self::NameResolution { .. }
            | Self::TypeMismatch { .. }
            | Self::GadtScopeEscape { .. }
            | Self::ModuleSignatureMismatch { .. }
            | Self::RecursiveModuleUnsafe { .. }
            | Self::PatternCheck { .. }
            | Self::AstLowering { .. }
            | Self::Io { .. }
            | Self::Utf8 { .. }
            | Self::InvalidDomainValue { .. }
            | Self::IntegerOutOfRange { .. }
            | Self::ProcessSpawn { .. }
            | Self::ProcessTimeout { .. }
            | Self::ProcessNonZeroExit { .. }
            | Self::MlirParse { .. }
            | Self::MlirIrdlRegistration { .. }
            | Self::MlirVerification { .. }
            | Self::DirectiveSyntax { .. }
            | Self::DirectiveMismatch { .. }
            | Self::SymbolDumpMismatch { .. }
            | Self::CmiRoundtripMismatch { .. }
            | Self::OracleCalibrationFailure { .. }
            | Self::OracleComparisonMismatch { .. }
            | Self::ProvenanceViolation { .. }
            | Self::CorpusChecksumMismatch { .. }
            | Self::CorpusDisallowedLicense { .. }
            | Self::ManifestParse { .. }
            | Self::JsonParse { .. }
            | Self::DocCoverageViolation { .. }
            | Self::TestCoverageViolation { .. }
            | Self::CodeHygieneViolation { .. }
            | Self::FileLineLimitExceeded { .. }
            | Self::PythonHygieneViolation { .. }
            | Self::ShellHygieneViolation { .. }
            | Self::ScriptCoverageViolation { .. }
            | Self::DynamicLibraryOp { .. }
            | Self::VmFilesystemOp { .. }
            | Self::VmFunctionalCompare { .. }
            | Self::FiberContinuationAlreadyResumed
            | Self::FuzzGeneration { .. }
            | Self::PhaseNotImplemented { .. }
            | Self::CliUsage { .. }
            | Self::CmiSerialization { .. }
            | Self::MlirPassFailure { .. }
            | Self::LlvmCodegen { .. }
            | Self::NativeLink { .. }
            | Self::RuntimeFault { .. }
            | Self::LlvmDialectBuild { .. }
            | Self::MsvcToolchainDiscovery { .. }
            | Self::PeImageParse { .. }
            | Self::PgoProfile { .. }
            | Self::WasmToolchainDiscovery { .. }
            | Self::WasmBinaryValidation { .. }
            | Self::WasmBindingsGeneration { .. }
            | Self::WasmOptimization { .. }
            | Self::InconsistentAssumptions { .. }
            | Self::ArchivePackaging { .. }
            | Self::BytecodeExecution { .. }
            | Self::ToolGeneration { .. }
            | Self::LspProtocol { .. }
            | Self::BinaryArtifactCodec { .. }
            | Self::DynlinkError { .. }
            | Self::PpxBridgeProtocol { .. }
            | Self::StackOverflowRecovered { .. }
            | Self::FatalAlert { .. }
            | Self::UnsupportedOcamlStandard { .. } => {
                self.format_variance_and_unboxed_diagnostic()
            }
        }
    }

    /// Formats variance/injectivity and unboxed-representation diagnostics.
    ///
    /// # Returns
    /// `Some(formatted_line)` for variance/representation/format variants, or `None` otherwise.
    #[must_use]
    fn format_variance_and_unboxed_diagnostic(&self) -> Option<String> {
        match self {
            Self::InvalidVarianceOrInjectivity {
                file,
                line,
                column,
                type_name,
                reason,
            } => Some(fmt_named_type_err(
                file, *line, *column, "type", type_name, reason,
            )),
            Self::UnboxedAttributeInvalid {
                file,
                line,
                column,
                type_name,
                reason,
            } => Some(fmt_named_type_err(
                file,
                *line,
                *column,
                "unboxed/immediate type",
                type_name,
                reason,
            )),
            Self::CyclicTypeAbbreviation { .. }
            | Self::FormatStringInvalid { .. }
            | Self::Preprocess { .. }
            | Self::Lexical { .. }
            | Self::Syntax { .. }
            | Self::NameResolution { .. }
            | Self::TypeMismatch { .. }
            | Self::GadtScopeEscape { .. }
            | Self::ModuleSignatureMismatch { .. }
            | Self::RecursiveModuleUnsafe { .. }
            | Self::PatternCheck { .. }
            | Self::AstLowering { .. }
            | Self::Io { .. }
            | Self::Utf8 { .. }
            | Self::InvalidDomainValue { .. }
            | Self::IntegerOutOfRange { .. }
            | Self::ProcessSpawn { .. }
            | Self::ProcessTimeout { .. }
            | Self::ProcessNonZeroExit { .. }
            | Self::MlirParse { .. }
            | Self::MlirIrdlRegistration { .. }
            | Self::MlirVerification { .. }
            | Self::DirectiveSyntax { .. }
            | Self::DirectiveMismatch { .. }
            | Self::SymbolDumpMismatch { .. }
            | Self::CmiRoundtripMismatch { .. }
            | Self::OracleCalibrationFailure { .. }
            | Self::OracleComparisonMismatch { .. }
            | Self::ProvenanceViolation { .. }
            | Self::CorpusChecksumMismatch { .. }
            | Self::CorpusDisallowedLicense { .. }
            | Self::ManifestParse { .. }
            | Self::JsonParse { .. }
            | Self::DocCoverageViolation { .. }
            | Self::TestCoverageViolation { .. }
            | Self::CodeHygieneViolation { .. }
            | Self::FileLineLimitExceeded { .. }
            | Self::PythonHygieneViolation { .. }
            | Self::ShellHygieneViolation { .. }
            | Self::ScriptCoverageViolation { .. }
            | Self::DynamicLibraryOp { .. }
            | Self::VmFilesystemOp { .. }
            | Self::VmFunctionalCompare { .. }
            | Self::FiberContinuationAlreadyResumed
            | Self::FuzzGeneration { .. }
            | Self::PhaseNotImplemented { .. }
            | Self::CliUsage { .. }
            | Self::CmiSerialization { .. }
            | Self::MlirPassFailure { .. }
            | Self::LlvmCodegen { .. }
            | Self::NativeLink { .. }
            | Self::RuntimeFault { .. }
            | Self::LlvmDialectBuild { .. }
            | Self::MsvcToolchainDiscovery { .. }
            | Self::PeImageParse { .. }
            | Self::PgoProfile { .. }
            | Self::WasmToolchainDiscovery { .. }
            | Self::WasmBinaryValidation { .. }
            | Self::WasmBindingsGeneration { .. }
            | Self::WasmOptimization { .. }
            | Self::UninterpretedExtension { .. }
            | Self::PrivateTypeViolation { .. }
            | Self::InconsistentAssumptions { .. }
            | Self::ArchivePackaging { .. }
            | Self::BytecodeExecution { .. }
            | Self::ToolGeneration { .. }
            | Self::LspProtocol { .. }
            | Self::BinaryArtifactCodec { .. }
            | Self::DynlinkError { .. }
            | Self::PpxBridgeProtocol { .. }
            | Self::StackOverflowRecovered { .. }
            | Self::FatalAlert { .. }
            | Self::UnsupportedOcamlStandard { .. } => self
                .format_repr_diagnostic()
                .or_else(|| self.format_alert_or_standard_diagnostic()),
        }
    }

    /// Formats cyclic-abbreviation and format6 diagnostics.
    ///
    /// # Returns
    /// `Some(formatted_line)` for cyclic/format variants, or `None` otherwise.
    #[must_use]
    fn format_repr_diagnostic(&self) -> Option<String> {
        match self {
            Self::CyclicTypeAbbreviation {
                file,
                line,
                column,
                cycle_path,
            } => Some(fmt_loc_err(
                file,
                *line,
                *column,
                format!("cyclic type abbreviation: {cycle_path}"),
            )),
            Self::FormatStringInvalid {
                file,
                line,
                column,
                reason,
            } => Some(fmt_loc_err(
                file,
                *line,
                *column,
                format!("invalid format string: {reason}"),
            )),
            Self::FatalAlert { .. }
            | Self::UnsupportedOcamlStandard { .. }
            | Self::InvalidVarianceOrInjectivity { .. }
            | Self::UnboxedAttributeInvalid { .. }
            | Self::Preprocess { .. }
            | Self::Lexical { .. }
            | Self::Syntax { .. }
            | Self::NameResolution { .. }
            | Self::TypeMismatch { .. }
            | Self::GadtScopeEscape { .. }
            | Self::ModuleSignatureMismatch { .. }
            | Self::RecursiveModuleUnsafe { .. }
            | Self::PatternCheck { .. }
            | Self::AstLowering { .. }
            | Self::Io { .. }
            | Self::Utf8 { .. }
            | Self::InvalidDomainValue { .. }
            | Self::IntegerOutOfRange { .. }
            | Self::ProcessSpawn { .. }
            | Self::ProcessTimeout { .. }
            | Self::ProcessNonZeroExit { .. }
            | Self::MlirParse { .. }
            | Self::MlirIrdlRegistration { .. }
            | Self::MlirVerification { .. }
            | Self::DirectiveSyntax { .. }
            | Self::DirectiveMismatch { .. }
            | Self::SymbolDumpMismatch { .. }
            | Self::CmiRoundtripMismatch { .. }
            | Self::OracleCalibrationFailure { .. }
            | Self::OracleComparisonMismatch { .. }
            | Self::ProvenanceViolation { .. }
            | Self::CorpusChecksumMismatch { .. }
            | Self::CorpusDisallowedLicense { .. }
            | Self::ManifestParse { .. }
            | Self::JsonParse { .. }
            | Self::DocCoverageViolation { .. }
            | Self::TestCoverageViolation { .. }
            | Self::CodeHygieneViolation { .. }
            | Self::FileLineLimitExceeded { .. }
            | Self::PythonHygieneViolation { .. }
            | Self::ShellHygieneViolation { .. }
            | Self::ScriptCoverageViolation { .. }
            | Self::DynamicLibraryOp { .. }
            | Self::VmFilesystemOp { .. }
            | Self::VmFunctionalCompare { .. }
            | Self::FiberContinuationAlreadyResumed
            | Self::FuzzGeneration { .. }
            | Self::PhaseNotImplemented { .. }
            | Self::CliUsage { .. }
            | Self::CmiSerialization { .. }
            | Self::MlirPassFailure { .. }
            | Self::LlvmCodegen { .. }
            | Self::NativeLink { .. }
            | Self::RuntimeFault { .. }
            | Self::LlvmDialectBuild { .. }
            | Self::MsvcToolchainDiscovery { .. }
            | Self::PeImageParse { .. }
            | Self::PgoProfile { .. }
            | Self::WasmToolchainDiscovery { .. }
            | Self::WasmBinaryValidation { .. }
            | Self::WasmBindingsGeneration { .. }
            | Self::WasmOptimization { .. }
            | Self::UninterpretedExtension { .. }
            | Self::PrivateTypeViolation { .. }
            | Self::InconsistentAssumptions { .. }
            | Self::ArchivePackaging { .. }
            | Self::BytecodeExecution { .. }
            | Self::ToolGeneration { .. }
            | Self::LspProtocol { .. }
            | Self::BinaryArtifactCodec { .. }
            | Self::DynlinkError { .. }
            | Self::PpxBridgeProtocol { .. }
            | Self::StackOverflowRecovered { .. } => None,
        }
    }

    /// Formats fatal alert and OCaml target-standard era gate diagnostics.
    ///
    /// # Returns
    /// `Some(formatted_line)` for alert/standard variants, or `None` otherwise.
    #[must_use]
    fn format_alert_or_standard_diagnostic(&self) -> Option<String> {
        match self {
            Self::FatalAlert {
                file,
                line,
                column,
                alert_name,
                message,
            } => Some(fmt_alert_err(file, *line, *column, alert_name, message)),
            Self::UnsupportedOcamlStandard {
                file,
                line,
                column,
                feature,
                required_standard,
                active_standard,
            } => Some(fmt_std_err(
                file,
                *line,
                *column,
                feature,
                required_standard,
                active_standard,
            )),
            Self::CyclicTypeAbbreviation { .. }
            | Self::FormatStringInvalid { .. }
            | Self::InvalidVarianceOrInjectivity { .. }
            | Self::UnboxedAttributeInvalid { .. }
            | Self::Preprocess { .. }
            | Self::Lexical { .. }
            | Self::Syntax { .. }
            | Self::NameResolution { .. }
            | Self::TypeMismatch { .. }
            | Self::GadtScopeEscape { .. }
            | Self::ModuleSignatureMismatch { .. }
            | Self::RecursiveModuleUnsafe { .. }
            | Self::PatternCheck { .. }
            | Self::AstLowering { .. }
            | Self::Io { .. }
            | Self::Utf8 { .. }
            | Self::InvalidDomainValue { .. }
            | Self::IntegerOutOfRange { .. }
            | Self::ProcessSpawn { .. }
            | Self::ProcessTimeout { .. }
            | Self::ProcessNonZeroExit { .. }
            | Self::MlirParse { .. }
            | Self::MlirIrdlRegistration { .. }
            | Self::MlirVerification { .. }
            | Self::DirectiveSyntax { .. }
            | Self::DirectiveMismatch { .. }
            | Self::SymbolDumpMismatch { .. }
            | Self::CmiRoundtripMismatch { .. }
            | Self::OracleCalibrationFailure { .. }
            | Self::OracleComparisonMismatch { .. }
            | Self::ProvenanceViolation { .. }
            | Self::CorpusChecksumMismatch { .. }
            | Self::CorpusDisallowedLicense { .. }
            | Self::ManifestParse { .. }
            | Self::JsonParse { .. }
            | Self::DocCoverageViolation { .. }
            | Self::TestCoverageViolation { .. }
            | Self::CodeHygieneViolation { .. }
            | Self::FileLineLimitExceeded { .. }
            | Self::PythonHygieneViolation { .. }
            | Self::ShellHygieneViolation { .. }
            | Self::ScriptCoverageViolation { .. }
            | Self::DynamicLibraryOp { .. }
            | Self::VmFilesystemOp { .. }
            | Self::VmFunctionalCompare { .. }
            | Self::FiberContinuationAlreadyResumed
            | Self::FuzzGeneration { .. }
            | Self::PhaseNotImplemented { .. }
            | Self::CliUsage { .. }
            | Self::CmiSerialization { .. }
            | Self::MlirPassFailure { .. }
            | Self::LlvmCodegen { .. }
            | Self::NativeLink { .. }
            | Self::RuntimeFault { .. }
            | Self::LlvmDialectBuild { .. }
            | Self::MsvcToolchainDiscovery { .. }
            | Self::PeImageParse { .. }
            | Self::PgoProfile { .. }
            | Self::WasmToolchainDiscovery { .. }
            | Self::WasmBinaryValidation { .. }
            | Self::WasmBindingsGeneration { .. }
            | Self::WasmOptimization { .. }
            | Self::UninterpretedExtension { .. }
            | Self::PrivateTypeViolation { .. }
            | Self::InconsistentAssumptions { .. }
            | Self::ArchivePackaging { .. }
            | Self::BytecodeExecution { .. }
            | Self::ToolGeneration { .. }
            | Self::LspProtocol { .. }
            | Self::BinaryArtifactCodec { .. }
            | Self::DynlinkError { .. }
            | Self::PpxBridgeProtocol { .. }
            | Self::StackOverflowRecovered { .. } => None,
        }
    }
}

/// Formats a named-type semantic diagnostic line (`<kind> '<type_name>': <reason>`).
///
/// # Arguments
/// * `file` - Source [`Path`].
/// * `line` - 1-based line number.
/// * `col` - 1-based column number.
/// * `kind` - Type category prefix (`"type"`, `"private type"`, etc.).
/// * `type_name` - Offending type constructor name.
/// * `reason` - Rejection explanation.
///
/// # Returns
/// Formatted diagnostic string.
fn fmt_named_type_err(
    file: &Path,
    line: usize,
    col: usize,
    kind: &str,
    type_name: &str,
    reason: &str,
) -> String {
    fmt_loc_err(file, line, col, format!("{kind} '{type_name}': {reason}"))
}

/// Formats a type-mismatch compiler diagnostic line.
///
/// # Arguments
/// * `file` - Source [`Path`].
/// * `line` - 1-based line number.
/// * `col` - 1-based column number.
/// * `expected_ty` - Expected type expression.
/// * `actual_ty` - Actual inferred type expression.
/// * `detail` - Unification failure detail.
///
/// # Returns
/// Formatted diagnostic string.
fn fmt_type_mismatch(
    file: &Path,
    line: usize,
    col: usize,
    expected_ty: &str,
    actual_ty: &str,
    detail: &str,
) -> String {
    fmt_loc_err(
        file,
        line,
        col,
        format!(
            "expression of type {actual_ty} is not compatible with type {expected_ty} ({detail})"
        ),
    )
}

/// Formats `<file>:<line>:<col>: error: <msg>`.
///
/// # Arguments
/// * `file` - Source [`Path`].
/// * `line` - 1-based line number.
/// * `col` - 1-based column number.
/// * `msg` - Diagnostic message body.
///
/// # Returns
/// Formatted diagnostic string.
fn fmt_loc_err(file: &Path, line: usize, col: usize, msg: impl std::fmt::Display) -> String {
    format!("{}:{line}:{col}: error: {msg}", file.display())
}

/// Formats a name-resolution diagnostic line.
///
/// # Arguments
/// * `file` - Source [`Path`].
/// * `line` - 1-based line number.
/// * `col` - 1-based column number.
/// * `ns` - OCaml namespace label.
/// * `sym` - Unbound or colliding identifier.
/// * `reason` - Failure reason.
///
/// # Returns
/// Formatted diagnostic string.
fn fmt_name_res_err(
    file: &Path,
    line: usize,
    col: usize,
    ns: &str,
    sym: &str,
    reason: &str,
) -> String {
    fmt_loc_err(file, line, col, format!("{reason} ({ns} '{sym}')"))
}

/// Formats an unsafe recursive-module diagnostic line.
///
/// # Arguments
/// * `file` - Source [`Path`].
/// * `line` - 1-based line number.
/// * `cycle` - Cycle summary text.
///
/// # Returns
/// Formatted diagnostic string.
fn fmt_rec_mod_err(file: &Path, line: usize, cycle: &str) -> String {
    fmt_loc_err(
        file,
        line,
        1,
        format!("unsafe recursive definition: {cycle}"),
    )
}

/// Formats an AST-lowering diagnostic line.
///
/// # Arguments
/// * `file` - Source [`Path`].
/// * `line` - 1-based line number.
/// * `phase` - Lowering phase name.
/// * `reason` - Lowering failure reason.
///
/// # Returns
/// Formatted diagnostic string.
fn fmt_lowering_err(file: &Path, line: usize, phase: &str, reason: &str) -> String {
    fmt_loc_err(file, line, 1, format!("lowering ({phase}): {reason}"))
}

/// Formats an uninterpreted PPX extension diagnostic line.
///
/// # Arguments
/// * `file` - Source [`Path`].
/// * `line` - 1-based line number.
/// * `col` - 1-based column number.
/// * `ext` - Extension identifier.
///
/// # Returns
/// Formatted diagnostic string.
fn fmt_ext_err(file: &Path, line: usize, col: usize, ext: &str) -> String {
    fmt_loc_err(file, line, col, format!("uninterpreted extension '{ext}'"))
}

/// Formats a private-type violation diagnostic line.
///
/// # Arguments
/// * `file` - Source [`Path`].
/// * `line` - 1-based line number.
/// * `col` - 1-based column number.
/// * `ty` - Offending type name.
/// * `reason` - Rejection explanation.
///
/// # Returns
/// Formatted diagnostic string.
fn fmt_priv_type_err(file: &Path, line: usize, col: usize, ty: &str, reason: &str) -> String {
    fmt_named_type_err(file, line, col, "private type", ty, reason)
}

/// Formats a fatal-alert diagnostic line.
///
/// # Arguments
/// * `file` - Source [`Path`].
/// * `line` - 1-based line number.
/// * `col` - 1-based column number.
/// * `alert` - Alert category identifier.
/// * `msg` - Alert payload text.
///
/// # Returns
/// Formatted diagnostic string.
fn fmt_alert_err(file: &Path, line: usize, col: usize, alert: &str, msg: &str) -> String {
    fmt_loc_err(file, line, col, format!("alert {alert}: {msg}"))
}

/// Formats an unsupported OCaml target-standard diagnostic line.
///
/// # Arguments
/// * `file` - Source [`Path`].
/// * `line` - 1-based line number.
/// * `col` - 1-based column number.
/// * `feat` - Era-gated language feature name.
/// * `req` - Required OCaml standard token.
/// * `act` - Active OCaml standard token.
///
/// # Returns
/// Formatted diagnostic string.
fn fmt_std_err(file: &Path, line: usize, col: usize, feat: &str, req: &str, act: &str) -> String {
    fmt_loc_err(
        file,
        line,
        col,
        format!("{feat} requires {req} (active target standard: {act})"),
    )
}
