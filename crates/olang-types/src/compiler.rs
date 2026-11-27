// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Validated compiler pipeline modes, target triples, arena node indices, and OCaml 5.5.2 identifiers.

use olang_error::{OlangError, OlangResult};

/// Optimization level selectable on the `olang` and `olang-opt` command lines (`-O0`..`-O3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptimizationLevel {
    /// No optimization; fastest compile time (`-O0`).
    O0,
    /// Local scalar and CFG cleanup optimizations (`-O1`).
    O1,
    /// Standard functor, closure, unboxing, barrier, and LLVM mid-end optimizations (`-O2`).
    O2,
    /// Aggressive cross-function specialization and loop vectorization (`-O3`).
    O3,
}

impl OptimizationLevel {
    /// Parses a CLI optimization flag (`"-O0"`, `"-O1"`, `"-O2"`, or `"-O3"`).
    ///
    /// # Arguments
    /// * `flag` - CLI flag string to validate.
    ///
    /// # Returns
    /// Matching [`OptimizationLevel`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if `flag` is not `-O0`..`-O3`.
    pub fn from_cli_flag(flag: &str) -> OlangResult<Self> {
        match flag {
            "-O0" => Ok(Self::O0),
            "-O1" => Ok(Self::O1),
            "-O2" => Ok(Self::O2),
            "-O3" => Ok(Self::O3),
            other => Err(OlangError::CliUsage {
                tool: "olang",
                message: format!("expected -O0, -O1, -O2, or -O3, got '{other}'"),
            }),
        }
    }

    /// Returns the canonical CLI flag (`"-O0"`..`"-O3"`).
    ///
    /// # Returns
    /// Static CLI flag slice.
    #[must_use]
    pub const fn as_cli_flag(self) -> &'static str {
        match self {
            Self::O0 => "-O0",
            Self::O1 => "-O1",
            Self::O2 => "-O2",
            Self::O3 => "-O3",
        }
    }
}

/// Artifact kind requested from the `olang` top-level compiler driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriverOutputKind {
    /// Normalized source with `#line` directives expanded (`-E`).
    PreprocessedSource,
    /// Lexical token stream dump (`-dump-tokens`).
    TokenDump,
    /// Canonical pretty-printed OCaml AST (`-fdebug-unparse`).
    UnparsedSource,
    /// Serialized `.ocmi` module signature interface (`-emit-cmi`).
    CompiledInterface,
    /// High-level `hloml` MLIR module (`-emit-hloml`).
    HlomlMlir,
    /// Low-level `oml` MLIR module (`-emit-oml`).
    OmlMlir,
    /// Lowered MLIR `llvm` dialect module (`-emit-llvm-dialect`).
    LlvmDialectMlir,
    /// Textual LLVM 23 IR `.ll` module (`-emit-llvm`).
    LlvmIrText,
    /// Target native assembly `.s` text (`-S`).
    NativeAssembly,
    /// Relocatable native object `.o` file (`-c`).
    NativeObject,
    /// Linked standalone native executable (default or `-o <exe>`).
    NativeExecutable,
}

/// Pass pipeline stage selectable in `olang-opt`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptPassPipeline {
    /// Parse, verify IRDL constraints, and roundtrip-print without transforming IR.
    RoundtripOnly,
    /// Canonicalize and fold `hloml` operations (`--hloml-canonicalize`).
    HlomlCanonicalize,
    /// Run high-level functor, closure, unboxing, and effect passes (`--hloml-opt`).
    HlomlOptimize,
    /// Lower `hloml` operations and types into the `oml` runtime dialect (`--convert-hloml-to-oml`).
    ConvertHlomlToOml,
    /// Run write-barrier elimination, young-alloc coalescing, and safepoint pruning (`--oml-opt`).
    OmlOptimize,
    /// Lower `oml` operations to MLIR `llvm` dialect with GC frametables (`--convert-oml-to-llvm`).
    ConvertOmlToLlvm,
    /// Execute the complete `hloml -> oml -> llvm` optimization and lowering pipeline (`--O2`).
    FullO2Pipeline,
}

impl OptPassPipeline {
    /// Parses an `olang-opt` pass pipeline flag.
    ///
    /// # Arguments
    /// * `flag` - CLI pass selection flag.
    ///
    /// # Returns
    /// Matching [`OptPassPipeline`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if `flag` is not a recognized pipeline flag.
    pub fn from_cli_flag(flag: &str) -> OlangResult<Self> {
        match flag {
            "--roundtrip" => Ok(Self::RoundtripOnly),
            "--hloml-canonicalize" => Ok(Self::HlomlCanonicalize),
            "--hloml-opt" => Ok(Self::HlomlOptimize),
            "--convert-hloml-to-oml" => Ok(Self::ConvertHlomlToOml),
            "--oml-opt" => Ok(Self::OmlOptimize),
            "--convert-oml-to-llvm" => Ok(Self::ConvertOmlToLlvm),
            "--O2" => Ok(Self::FullO2Pipeline),
            other => Err(OlangError::CliUsage {
                tool: "olang-opt",
                message: format!("unknown pass pipeline flag '{other}'"),
            }),
        }
    }
}

/// Validated LLVM target triple string (e.g. `"aarch64-apple-darwin"`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TargetTriple(String);

impl TargetTriple {
    /// Validates that `raw` contains at least two `-`-separated non-empty target components and no whitespace.
    ///
    /// # Arguments
    /// * `raw` - Candidate LLVM target triple string.
    ///
    /// # Returns
    /// Validated [`TargetTriple`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `raw` contains whitespace or lacks `-`-separated segments.
    pub fn new(raw: impl Into<String>) -> OlangResult<Self> {
        let owned = raw.into();
        let has_ws = owned.chars().any(char::is_whitespace);
        let mut parts = owned.split('-');
        let valid_segments = match (parts.next(), parts.next()) {
            (Some(arch), Some(vendor_or_os)) => {
                !arch.is_empty() && !vendor_or_os.is_empty() && parts.all(|seg| !seg.is_empty())
            }
            _ => false,
        };
        if has_ws || !valid_segments {
            return Err(OlangError::InvalidDomainValue {
                type_name: "TargetTriple",
                rejected_value: owned,
                constraint: "target triple must have >= 2 non-empty '-' segments and no whitespace",
            });
        }
        Ok(Self(owned))
    }

    /// Borrows the validated target triple string slice.
    ///
    /// # Returns
    /// Target triple `&str`.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Typed index into an expression arena (`AstArena` / `TypedModule`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExprId(u32);

impl ExprId {
    /// Wraps a raw 0-based arena index into an [`ExprId`].
    ///
    /// # Arguments
    /// * `index` - 0-based slot index.
    ///
    /// # Returns
    /// [`ExprId`] handle.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the raw 0-based `u32` slot index.
    ///
    /// # Returns
    /// Underlying `u32` index.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Typed index into a pattern arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PatId(u32);

impl PatId {
    /// Wraps a raw 0-based arena index into a [`PatId`].
    ///
    /// # Arguments
    /// * `index` - 0-based slot index.
    ///
    /// # Returns
    /// [`PatId`] handle.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the raw 0-based `u32` slot index.
    ///
    /// # Returns
    /// Underlying `u32` index.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Typed index into a surface type-expression arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TypeExprId(u32);

impl TypeExprId {
    /// Wraps a raw 0-based arena index into a [`TypeExprId`].
    ///
    /// # Arguments
    /// * `index` - 0-based slot index.
    ///
    /// # Returns
    /// [`TypeExprId`] handle.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the raw 0-based `u32` slot index.
    ///
    /// # Returns
    /// Underlying `u32` index.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Typed index into a module-expression arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ModExprId(u32);

impl ModExprId {
    /// Wraps a raw 0-based arena index into a [`ModExprId`].
    ///
    /// # Arguments
    /// * `index` - 0-based slot index.
    ///
    /// # Returns
    /// [`ModExprId`] handle.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the raw 0-based `u32` slot index.
    ///
    /// # Returns
    /// Underlying `u32` index.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Typed index into a module-type (signature) arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ModTypeId(u32);

impl ModTypeId {
    /// Wraps a raw 0-based arena index into a [`ModTypeId`].
    ///
    /// # Arguments
    /// * `index` - 0-based slot index.
    ///
    /// # Returns
    /// [`ModTypeId`] handle.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the raw 0-based `u32` slot index.
    ///
    /// # Returns
    /// Underlying `u32` index.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Typed index into a class-expression arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ClassExprId(u32);

impl ClassExprId {
    /// Wraps a raw 0-based arena index into a [`ClassExprId`].
    ///
    /// # Arguments
    /// * `index` - 0-based slot index.
    ///
    /// # Returns
    /// [`ClassExprId`] handle.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the raw 0-based `u32` slot index.
    ///
    /// # Returns
    /// Underlying `u32` index.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Typed index into a class-type arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ClassTypeId(u32);

impl ClassTypeId {
    /// Wraps a raw 0-based arena index into a [`ClassTypeId`].
    ///
    /// # Arguments
    /// * `index` - 0-based slot index.
    ///
    /// # Returns
    /// [`ClassTypeId`] handle.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the raw 0-based `u32` slot index.
    ///
    /// # Returns
    /// Underlying `u32` index.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Typed index into a structure-item arena (`.ml` items).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StructItemId(u32);

impl StructItemId {
    /// Wraps a raw 0-based arena index into a [`StructItemId`].
    ///
    /// # Arguments
    /// * `index` - 0-based slot index.
    ///
    /// # Returns
    /// [`StructItemId`] handle.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the raw 0-based `u32` slot index.
    ///
    /// # Returns
    /// Underlying `u32` index.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Typed index into a signature-item arena (`.mli` items).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SigItemId(u32);

impl SigItemId {
    /// Wraps a raw 0-based arena index into a [`SigItemId`].
    ///
    /// # Arguments
    /// * `index` - 0-based slot index.
    ///
    /// # Returns
    /// [`SigItemId`] handle.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the raw 0-based `u32` slot index.
    ///
    /// # Returns
    /// Underlying `u32` index.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Unique resolved symbol identifier assigned by `olang-sema`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SymbolId(u32);

impl SymbolId {
    /// Wraps a raw 0-based symbol index into a [`SymbolId`].
    ///
    /// # Arguments
    /// * `index` - 0-based symbol table index.
    ///
    /// # Returns
    /// [`SymbolId`] handle.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the raw 0-based `u32` symbol index.
    ///
    /// # Returns
    /// Underlying `u32` index.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Inference type-variable identifier inside `TypeArena`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TypeVarId(u32);

impl TypeVarId {
    /// Wraps a raw 0-based unification variable slot into a [`TypeVarId`].
    ///
    /// # Arguments
    /// * `index` - 0-based unification variable index.
    ///
    /// # Returns
    /// [`TypeVarId`] handle.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the raw 0-based `u32` variable index.
    ///
    /// # Returns
    /// Underlying `u32` index.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Rémy Hindley-Milner generalization binding level (`0` = top-level).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TypeLevel(u32);

impl TypeLevel {
    /// Root binding level (`0`).
    pub const ROOT: Self = Self(0);

    /// Wraps a raw binding depth into a [`TypeLevel`].
    ///
    /// # Arguments
    /// * `depth` - Lexical `let`-generalization depth.
    ///
    /// # Returns
    /// [`TypeLevel`] value.
    #[must_use]
    pub const fn new(depth: u32) -> Self {
        Self(depth)
    }

    /// Returns the nested child [`TypeLevel`] (`depth + 1` saturating).
    ///
    /// # Returns
    /// Incremented [`TypeLevel`].
    #[must_use]
    pub const fn next_nested(self) -> Self {
        Self(self.0.saturating_add(1))
    }

    /// Returns the raw integer depth.
    ///
    /// # Returns
    /// Underlying `u32` depth.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Rigid skolem identifier minted for locally abstract `(type a)` and GADT existential witnesses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SkolemId(u32);

impl SkolemId {
    /// Wraps a raw skolem counter into a [`SkolemId`].
    ///
    /// # Arguments
    /// * `index` - Unique 0-based skolem counter.
    ///
    /// # Returns
    /// [`SkolemId`] handle.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the raw `u32` skolem counter.
    ///
    /// # Returns
    /// Underlying `u32` counter.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Generative identity stamp minted for types, exceptions, and generative functor applications.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StampId(u32);

impl StampId {
    /// Wraps a raw generative stamp counter into a [`StampId`].
    ///
    /// # Arguments
    /// * `index` - Unique 0-based stamp counter.
    ///
    /// # Returns
    /// [`StampId`] handle.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Returns the raw `u32` stamp counter.
    ///
    /// # Returns
    /// Underlying `u32` counter.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Reports whether `ch` is a valid OCaml 5.5.2 identifier continuation character.
///
/// # Arguments
/// * `ch` - Unicode scalar character after position 0 of an identifier.
///
/// # Returns
/// `true` if `ch` is alphanumeric (ASCII or UTF-8), `'_'`, or `'\''`.
#[must_use]
pub fn is_ocaml_ident_continue(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_' || ch == '\''
}

/// Reports whether `ch` is a valid OCaml 5.5.2 lowercase identifier initial character (including UTF-8 5.3+).
///
/// # Arguments
/// * `ch` - First Unicode scalar character of a candidate lowercase identifier.
///
/// # Returns
/// `true` if `ch` is `'_'` or a lowercase Unicode/ASCII letter.
#[must_use]
pub const fn is_ocaml_lower_start(ch: char) -> bool {
    ch == '_' || ch.is_lowercase()
}

/// Validated OCaml lowercase identifier (`value`, `type`, `method`, or `instance-variable` name; not bare `"_"`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LowerIdent(String);

impl LowerIdent {
    /// Validates an OCaml lowercase identifier (rejecting empty strings, bare `"_"`, and non-lowercase initials).
    ///
    /// # Arguments
    /// * `raw` - Candidate identifier text.
    ///
    /// # Returns
    /// Validated [`LowerIdent`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `raw` violates OCaml lowercase identifier syntax.
    pub fn new(raw: impl Into<String>) -> OlangResult<Self> {
        let s = raw.into();
        let mut chars = s.chars();
        let valid = chars.next().is_some_and(|first| {
            s != "_" && is_ocaml_lower_start(first) && chars.all(is_ocaml_ident_continue)
        });
        if !valid {
            return Err(OlangError::InvalidDomainValue {
                type_name: "LowerIdent",
                rejected_value: s,
                constraint: "must start with lowercase letter or '_' (not bare '_') followed by ident chars",
            });
        }
        Ok(Self(s))
    }

    /// Borrows the validated identifier slice.
    ///
    /// # Returns
    /// Identifier `&str`.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Validated OCaml uppercase identifier (`Constructor`, `Exception`, `Module`, or `Functor` name).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct UpperIdent(String);

impl UpperIdent {
    /// Validates an OCaml uppercase identifier starting with ASCII `'A'..='Z'`.
    ///
    /// # Arguments
    /// * `raw` - Candidate uppercase identifier text.
    ///
    /// # Returns
    /// Validated [`UpperIdent`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `raw` does not start with `'A'..='Z'` or has invalid chars.
    pub fn new(raw: impl Into<String>) -> OlangResult<Self> {
        let s = raw.into();
        let mut chars = s.chars();
        let valid = chars
            .next()
            .is_some_and(|first| first.is_ascii_uppercase() && chars.all(is_ocaml_ident_continue));
        if !valid {
            return Err(OlangError::InvalidDomainValue {
                type_name: "UpperIdent",
                rejected_value: s,
                constraint: "must start with ASCII 'A'..='Z' followed by identifier characters",
            });
        }
        Ok(Self(s))
    }

    /// Borrows the validated uppercase identifier slice.
    ///
    /// # Returns
    /// Identifier `&str`.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Validated OCaml parameter or labeled-tuple label identifier (without leading `~` or `?` or trailing `:`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LabelIdent(String);

impl LabelIdent {
    /// Validates a parameter or tuple label name using [`LowerIdent`] lexical rules.
    ///
    /// # Arguments
    /// * `raw` - Candidate label name without `~`, `?`, or `:`.
    ///
    /// # Returns
    /// Validated [`LabelIdent`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `raw` is not a valid lowercase label identifier.
    pub fn new(raw: impl Into<String>) -> OlangResult<Self> {
        let s = raw.into();
        if LowerIdent::new(s.clone()).is_err() {
            return Err(OlangError::InvalidDomainValue {
                type_name: "LabelIdent",
                rejected_value: s,
                constraint: "label must obey OCaml lowercase identifier syntax",
            });
        }
        Ok(Self(s))
    }

    /// Borrows the validated label slice.
    ///
    /// # Returns
    /// Label `&str`.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<LowerIdent> for LabelIdent {
    /// Converts a validated [`LowerIdent`] into a [`LabelIdent`] without re-allocating.
    ///
    /// # Arguments
    /// * `ident` - Validated lowercase identifier.
    ///
    /// # Returns
    /// Equivalent [`LabelIdent`].
    fn from(ident: LowerIdent) -> Self {
        Self(ident.0)
    }
}

impl From<LabelIdent> for LowerIdent {
    /// Converts a validated [`LabelIdent`] into a [`LowerIdent`] without re-allocating.
    ///
    /// # Arguments
    /// * `label` - Validated parameter or tuple label.
    ///
    /// # Returns
    /// Equivalent [`LowerIdent`].
    fn from(label: LabelIdent) -> Self {
        Self(label.0)
    }
}

/// Validated polymorphic variant constructor name (without the leading backtick `` ` ``).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PolyVarName(String);

impl PolyVarName {
    /// Validates a polymorphic variant tag identifier (non-empty, starting with alphabetic or `'_'`).
    ///
    /// # Arguments
    /// * `raw` - Tag name following `` ` ``.
    ///
    /// # Returns
    /// Validated [`PolyVarName`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `raw` is empty or contains non-identifier characters.
    pub fn new(raw: impl Into<String>) -> OlangResult<Self> {
        let s = raw.into();
        let mut chars = s.chars();
        let valid = chars.next().is_some_and(|first| {
            (first.is_alphabetic() || first == '_') && chars.all(is_ocaml_ident_continue)
        });
        if !valid {
            return Err(OlangError::InvalidDomainValue {
                type_name: "PolyVarName",
                rejected_value: s,
                constraint: "polymorphic variant tag must start with letter or '_' followed by ident chars",
            });
        }
        Ok(Self(s))
    }

    /// Borrows the validated polymorphic variant tag name.
    ///
    /// # Returns
    /// Tag name `&str`.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Validated OCaml symbolic prefix or infix operator token (e.g. `"|+>"`, `"@@"`, `"!+"`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct OperatorIdent(String);

impl OperatorIdent {
    /// Validates that `raw` is non-empty and consists solely of legal OCaml operator punctuation characters.
    ///
    /// # Arguments
    /// * `raw` - Candidate operator symbol text.
    ///
    /// # Returns
    /// Validated [`OperatorIdent`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `raw` is empty or contains non-operator characters.
    pub fn new(raw: impl Into<String>) -> OlangResult<Self> {
        let s = raw.into();
        let sym_chars = |ch: char| "!$&*+-./:<=>?@^|~%#".contains(ch);
        let is_let_op = (s.starts_with("let") || s.starts_with("and"))
            && s.len() > 3
            && s.chars().skip(3).all(sym_chars);
        let valid = (!s.is_empty() && s.chars().all(sym_chars)) || is_let_op;
        if !valid {
            return Err(OlangError::InvalidDomainValue {
                type_name: "OperatorIdent",
                rejected_value: s,
                constraint: "operator must be non-empty and contain only '!$&*+-./:<=>?@^|~%#'",
            });
        }
        Ok(Self(s))
    }

    /// Borrows the validated operator string slice.
    ///
    /// # Returns
    /// Operator `&str`.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Validated OCaml 5.5 nominal FFI external type tag (`type t = external "tag"`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExternalTypeTag(String);

impl ExternalTypeTag {
    /// Validates that the external type tag string is non-empty after trimming whitespace.
    ///
    /// # Arguments
    /// * `raw` - External type string literal contents.
    ///
    /// # Returns
    /// Validated [`ExternalTypeTag`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `raw` is empty or whitespace-only.
    pub fn new(raw: impl Into<String>) -> OlangResult<Self> {
        let s = raw.into();
        if s.trim().is_empty() {
            return Err(OlangError::InvalidDomainValue {
                type_name: "ExternalTypeTag",
                rejected_value: s,
                constraint: "external nominal type tag must not be empty or whitespace",
            });
        }
        Ok(Self(s))
    }

    /// Borrows the external nominal type tag slice.
    ///
    /// # Returns
    /// Tag `&str`.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Validated OCaml attribute or extension dotted identifier (e.g. `"unboxed"`, `"atomic.loc"`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AttrName(String);

impl AttrName {
    /// Validates a non-empty `.`-separated attribute or extension identifier path.
    ///
    /// # Arguments
    /// * `raw` - Attribute or extension name without `[@`, `[%`, or `]`.
    ///
    /// # Returns
    /// Validated [`AttrName`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if any `.`-separated segment is empty or non-identifier.
    pub fn new(raw: impl Into<String>) -> OlangResult<Self> {
        let s = raw.into();
        let valid = !s.is_empty()
            && s.split('.')
                .all(|seg| !seg.is_empty() && seg.chars().all(is_ocaml_ident_continue));
        if !valid {
            return Err(OlangError::InvalidDomainValue {
                type_name: "AttrName",
                rejected_value: s,
                constraint: "attribute/extension name must have non-empty identifier segments",
            });
        }
        Ok(Self(s))
    }

    /// Borrows the validated attribute or extension name slice.
    ///
    /// # Returns
    /// Attribute name `&str`.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}
