// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Strongly typed MLIR module, function, CFG, `hloml`, `oml`, and `llvm` dialect builders.
//!
//! Provides [`crate::builder::MlirModuleBuilder`], [`crate::builder::FunctionBuilder`],
//! [`crate::builder::HlomlBuilder`], [`crate::builder::OmlBuilder`], and
//! [`crate::builder::LlvmDialectBuilder`] without primitive string obsession, materializing verified
//! `melior` LLVM/MLIR 23 modules via [`crate::MlirBackendPort::build_and_verify_module`].

/// High-Level OCaml 5 (`hloml`) binary/comparison op enums and typed HlomlBuilder constructors.
mod hloml_ops;
/// Hloml effect/concurrency ops, OmlBuilder representation ops, and textual LlvmDialectBuilder ops.
mod oml_and_cf_ops;
/// MLIR operation, basic-block, function, and module AST specs plus FunctionBuilder & MlirModuleBuilder.
mod op_spec;

use std::collections::BTreeMap;

pub use self::hloml_ops::{
    HlomlBuilder, HlomlCmpPred, HlomlFloatBinOp, HlomlIntBinOp, HlomlOpBuilder,
};
pub use self::oml_and_cf_ops::{LlvmDialectBuilder, LlvmIntBinOp, OmlBuilder, OmlOpBuilder};
pub use self::op_spec::{
    BlockSpec, FunctionBuilder, FunctionSpec, MlirModuleBuilder, MlirModuleSpec, OpKind,
};

/// Boolean-free flag attribute avoiding raw `bool` parameters in public builder signatures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttrFlag {
    /// False / disabled (`false`).
    Disabled,
    /// True / enabled (`true`).
    Enabled,
}

impl AttrFlag {
    /// Converts this [`AttrFlag`] into an `i64` immediate (`0` or `1`) for `i1` attributes.
    ///
    /// # Returns
    /// `0` for [`Self::Disabled`], `1` for [`Self::Enabled`].
    #[must_use]
    pub const fn as_bit_i64(self) -> i64 {
        match self {
            Self::Disabled => 0,
            Self::Enabled => 1,
        }
    }
}

/// Symbol visibility on an MLIR `func.func` declaration or definition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SymbolVisibility {
    /// Publicly exported symbol.
    Public,
    /// Module-private internal helper or lifted closure symbol (`sym_visibility = "private"`).
    Private,
}

/// Strongly typed `hloml` dialect types matching `dialects/hloml.irdl.mlir`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HlomlType {
    /// `!hloml.unit`.
    Unit,
    /// `!hloml.bool`.
    Bool,
    /// `!hloml.char`.
    Char,
    /// `!hloml.int` (63-bit OCaml immediate integer).
    Int,
    /// `!hloml.int32`.
    Int32,
    /// `!hloml.int64`.
    Int64,
    /// `!hloml.nativeint`.
    Nativeint,
    /// `!hloml.float`.
    Float,
    /// `!hloml.string`.
    String,
    /// `!hloml.bytes`.
    Bytes,
    /// `!hloml.tuple`.
    Tuple,
    /// `!hloml.record`.
    Record,
    /// `!hloml.adt`.
    Adt,
    /// `!hloml.poly_var`.
    PolyVar,
    /// `!hloml.array`.
    Array,
    /// `!hloml.iarray` (OCaml 5.4+ covariant immutable array).
    Iarray,
    /// `!hloml.float_array`.
    FloatArray,
    /// `!hloml.closure`.
    Closure,
    /// `!hloml.module`.
    Module,
    /// `!hloml.object`.
    Object,
    /// `!hloml.lazy`.
    Lazy,
    /// `!hloml.effect`.
    Effect,
    /// `!hloml.cont_deep`.
    ContDeep,
    /// `!hloml.cont_shallow`.
    ContShallow,
    /// `!hloml.domain`.
    Domain,
    /// `!hloml.atomic`.
    Atomic,
    /// `!hloml.atomic_loc` (OCaml 5.4+ interior atomic record field location).
    AtomicLoc,
    /// `!hloml.dls_key`.
    DlsKey,
    /// `!hloml.val` (uniform polymorphic or heterogeneous slot value).
    Val,
}

impl HlomlType {
    /// Canonical MLIR type syntax string parsed by `melior::ir::Type::parse`.
    ///
    /// # Returns
    /// Static `!hloml.*` type syntax slice.
    #[must_use]
    pub const fn mlir_syntax(self) -> &'static str {
        match self {
            Self::Unit => "!hloml.unit",
            Self::Bool => "!hloml.bool",
            Self::Char => "!hloml.char",
            Self::Int => "!hloml.int",
            Self::Int32 => "!hloml.int32",
            Self::Int64 => "!hloml.int64",
            Self::Nativeint => "!hloml.nativeint",
            Self::Float => "!hloml.float",
            Self::String => "!hloml.string",
            Self::Bytes => "!hloml.bytes",
            Self::Tuple => "!hloml.tuple",
            Self::Record => "!hloml.record",
            Self::Adt => "!hloml.adt",
            Self::PolyVar => "!hloml.poly_var",
            Self::Array => "!hloml.array",
            Self::Iarray => "!hloml.iarray",
            Self::FloatArray => "!hloml.float_array",
            Self::Closure => "!hloml.closure",
            Self::Module => "!hloml.module",
            Self::Object => "!hloml.object",
            Self::Lazy => "!hloml.lazy",
            Self::Effect => "!hloml.effect",
            Self::ContDeep => "!hloml.cont_deep",
            Self::ContShallow => "!hloml.cont_shallow",
            Self::Domain => "!hloml.domain",
            Self::Atomic => "!hloml.atomic",
            Self::AtomicLoc => "!hloml.atomic_loc",
            Self::DlsKey => "!hloml.dls_key",
            Self::Val => "!hloml.val",
        }
    }

    /// Parses a canonical `!hloml.*` type syntax string into [`HlomlType`].
    ///
    /// # Arguments
    /// * `raw` - Trimmed MLIR type string (e.g. `"!hloml.float_array"`).
    ///
    /// # Returns
    /// `Some(HlomlType)` when `raw` names a valid `hloml` dialect type, or `None` otherwise.
    #[must_use]
    pub fn from_mlir_syntax(raw: &str) -> Option<Self> {
        match raw.trim() {
            "!hloml.unit" => Some(Self::Unit),
            "!hloml.bool" => Some(Self::Bool),
            "!hloml.char" => Some(Self::Char),
            "!hloml.int" => Some(Self::Int),
            "!hloml.int32" => Some(Self::Int32),
            "!hloml.int64" => Some(Self::Int64),
            "!hloml.nativeint" => Some(Self::Nativeint),
            "!hloml.float" => Some(Self::Float),
            "!hloml.string" => Some(Self::String),
            "!hloml.bytes" => Some(Self::Bytes),
            "!hloml.tuple" => Some(Self::Tuple),
            "!hloml.record" => Some(Self::Record),
            "!hloml.adt" => Some(Self::Adt),
            "!hloml.poly_var" => Some(Self::PolyVar),
            "!hloml.array" => Some(Self::Array),
            "!hloml.iarray" => Some(Self::Iarray),
            "!hloml.float_array" => Some(Self::FloatArray),
            "!hloml.closure" => Some(Self::Closure),
            "!hloml.module" => Some(Self::Module),
            "!hloml.object" => Some(Self::Object),
            "!hloml.lazy" => Some(Self::Lazy),
            "!hloml.effect" => Some(Self::Effect),
            "!hloml.cont_deep" => Some(Self::ContDeep),
            "!hloml.cont_shallow" => Some(Self::ContShallow),
            "!hloml.domain" => Some(Self::Domain),
            "!hloml.atomic" => Some(Self::Atomic),
            "!hloml.atomic_loc" => Some(Self::AtomicLoc),
            "!hloml.dls_key" => Some(Self::DlsKey),
            "!hloml.val" => Some(Self::Val),
            _ => None,
        }
    }
}

impl std::fmt::Display for HlomlType {
    /// Formats this [`HlomlType`] using its canonical `!hloml.*` MLIR syntax.
    ///
    /// # Arguments
    /// * `f` - Destination [`std::fmt::Formatter`].
    ///
    /// # Errors
    /// Returns [`std::fmt::Error`] if writing to `f` fails.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.mlir_syntax())
    }
}

/// Strongly typed `oml` runtime/GC dialect types matching `dialects/oml.irdl.mlir`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OmlType {
    /// `!oml.value` (uniform 64-bit tagged immediate or block pointer).
    Value,
    /// `!oml.header` (64-bit GC block header).
    Header,
    /// `!oml.domain_state` (`caml_domain_state*`).
    DomainState,
    /// `!oml.fiber` (continuation stack descriptor).
    Fiber,
    /// `!oml.c_ptr` (raw C FFI pointer).
    CPtr,
}

impl OmlType {
    /// Canonical MLIR type syntax string parsed by `melior::ir::Type::parse`.
    ///
    /// # Returns
    /// Static `!oml.*` type syntax slice.
    #[must_use]
    pub const fn mlir_syntax(self) -> &'static str {
        match self {
            Self::Value => "!oml.value",
            Self::Header => "!oml.header",
            Self::DomainState => "!oml.domain_state",
            Self::Fiber => "!oml.fiber",
            Self::CPtr => "!oml.c_ptr",
        }
    }
}

/// Builtin and `llvm` dialect scalar/pointer types used alongside `hloml` and `oml`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BuiltinScalarType {
    /// `i1` boolean predicate.
    I1,
    /// `i8` byte integer.
    I8,
    /// `i32` 32-bit integer.
    I32,
    /// `i64` 64-bit integer.
    I64,
    /// `f64` IEEE-754 binary64 float.
    F64,
    /// `!llvm.ptr` opaque LLVM pointer.
    LlvmPtr,
}

impl BuiltinScalarType {
    /// Canonical MLIR type syntax string parsed by `melior::ir::Type::parse`.
    ///
    /// # Returns
    /// Static builtin/`llvm` type syntax slice.
    #[must_use]
    pub const fn mlir_syntax(self) -> &'static str {
        match self {
            Self::I1 => "i1",
            Self::I8 => "i8",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::F64 => "f64",
            Self::LlvmPtr => "!llvm.ptr",
        }
    }
}

/// Unified MLIR type across `hloml`, `oml`, `builtin`, and `llvm` dialects.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MlirType {
    /// High-level OCaml 5 `hloml` type.
    Hloml(HlomlType),
    /// Low-level OCaml 5 `oml` runtime type.
    Oml(OmlType),
    /// Builtin scalar or `!llvm.ptr` type.
    Builtin(BuiltinScalarType),
}

impl MlirType {
    /// Canonical MLIR type syntax string.
    ///
    /// # Returns
    /// Static MLIR type syntax slice.
    #[must_use]
    pub const fn mlir_syntax(self) -> &'static str {
        match self {
            Self::Hloml(t) => t.mlir_syntax(),
            Self::Oml(t) => t.mlir_syntax(),
            Self::Builtin(t) => t.mlir_syntax(),
        }
    }

    /// Parses a canonical MLIR type syntax token back into [`MlirType`].
    ///
    /// # Arguments
    /// * `raw` - Trimmed MLIR type string (e.g. `"!hloml.int"`, `"!oml.value"`, `"i64"`).
    ///
    /// # Returns
    /// `Some(MlirType)` if `raw` matches a known `hloml`, `oml`, or builtin scalar/pointer type.
    #[must_use]
    pub fn from_mlir_syntax(raw: &str) -> Option<Self> {
        match raw.trim() {
            "i1" => Some(Self::Builtin(BuiltinScalarType::I1)),
            "i8" => Some(Self::Builtin(BuiltinScalarType::I8)),
            "i32" => Some(Self::Builtin(BuiltinScalarType::I32)),
            "i64" => Some(Self::Builtin(BuiltinScalarType::I64)),
            "f64" => Some(Self::Builtin(BuiltinScalarType::F64)),
            "!llvm.ptr" => Some(Self::Builtin(BuiltinScalarType::LlvmPtr)),
            "!oml.value" => Some(Self::Oml(OmlType::Value)),
            "!oml.header" => Some(Self::Oml(OmlType::Header)),
            "!oml.domain_state" => Some(Self::Oml(OmlType::DomainState)),
            "!oml.fiber" => Some(Self::Oml(OmlType::Fiber)),
            "!oml.c_ptr" => Some(Self::Oml(OmlType::CPtr)),
            other => HlomlType::from_mlir_syntax(other).map(Self::Hloml),
        }
    }
}

/// Strongly typed MLIR operation attribute value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MlirAttr {
    /// Boolean flag (`true` or `false` `i1` attribute).
    Flag(AttrFlag),
    /// 8-bit integer attribute.
    I8(i8),
    /// 32-bit integer attribute.
    I32(i32),
    /// 64-bit integer attribute.
    I64(i64),
    /// IEEE-754 `f64` attribute stored losslessly by raw bit pattern (`f64::to_bits`).
    F64Bits(u64),
    /// UTF-8 string attribute.
    Str(String),
    /// Flat symbol reference attribute (`@symbol`).
    SymRef(String),
    /// Dense 64-bit integer array attribute (`array<i64: ...>`).
    DenseI64Array(Vec<i64>),
}

/// Typed basic-block handle within a [`FunctionBuilder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlockId(u32);

impl BlockId {
    /// Entry basic block (`^bb0`) of every defined function.
    pub const ENTRY: Self = Self(0);

    /// Wraps a raw 0-based block index.
    ///
    /// # Arguments
    /// * `raw` - 0-based block slot index.
    ///
    /// # Returns
    /// Typed [`BlockId`].
    #[must_use]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    /// Returns the 0-based block index.
    ///
    /// # Returns
    /// Raw `u32` block index.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Typed SSA value handle pairing its function-scoped slot ID with its static [`MlirType`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SsaVal {
    /// 0-based SSA value slot within the owning [`FunctionSpec`].
    pub id: u32,
    /// Static [`MlirType`] of this SSA value.
    pub ty: MlirType,
}

/// Source file, 1-based `(line, col)` coordinate, and optional `InlinedAt` caller chain attached to MLIR operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MlirOpLocation {
    /// Logical source filename (e.g. `"counter.ml"`).
    pub file: String,
    /// 1-based logical line number (`>= 1`).
    pub line: u32,
    /// 1-based UTF-8 column number (`>= 1`).
    pub col: u32,
    /// Enclosing caller call-site location when this operation was inlined from another function.
    pub inlined_at: Option<Box<Self>>,
}

impl MlirOpLocation {
    /// Constructs a leaf [`MlirOpLocation`] without an inlining caller frame.
    ///
    /// # Arguments
    /// * `file` - Logical source filename.
    /// * `line` - 1-based source line number (`clamped to >= 1`).
    /// * `col` - 1-based source column number (`clamped to >= 1`).
    ///
    /// # Returns
    /// Initialized [`MlirOpLocation`].
    #[must_use]
    pub fn new(file: impl Into<String>, line: u32, col: u32) -> Self {
        Self {
            file: file.into(),
            line: line.max(1),
            col: col.max(1),
            inlined_at: None,
        }
    }

    /// Appends `caller` at the outermost tail of this location's `inlined_at` chain.
    ///
    /// # Arguments
    /// * `caller` - Enclosing call-site [`MlirOpLocation`].
    ///
    /// # Returns
    /// Cloned [`MlirOpLocation`] chaining `self` inside `caller`.
    #[must_use]
    pub fn with_outer_inlined_at(&self, caller: &Self) -> Self {
        let chained_parent = self.inlined_at.as_deref().map_or_else(
            || Box::new(caller.clone()),
            |inner| Box::new(inner.with_outer_inlined_at(caller)),
        );
        Self {
            file: self.file.clone(),
            line: self.line,
            col: self.col,
            inlined_at: Some(chained_parent),
        }
    }
}

/// Classification of an OCaml source variable for DWARF `DIParameterVariable` vs `DILocalVariable`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlirDebugVarKind {
    /// 1-based formal parameter (`DIParameterVariable`, `arg_no >= 1`).
    Parameter {
        /// 1-based DWARF formal parameter ordinal.
        arg_no: u32,
    },
    /// `let`-bound or pattern-bound local variable (`DILocalVariable`).
    Local,
}

/// DWARF variable binding linking an OCaml source identifier to an [`SsaVal`] slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MlirDebugVar {
    /// User-written OCaml variable identifier (e.g. `"acc"`, `"x"`).
    pub name: String,
    /// Bound `SsaVal::id` within the owning [`FunctionSpec`].
    pub ssa_id: u32,
    /// Parameter vs local variable classification.
    pub kind: MlirDebugVarKind,
    /// 1-based declaration line number.
    pub line: u32,
    /// 1-based declaration column number.
    pub col: u32,
}

/// Compiler inlining policy extracted from OCaml `[@inline never]` / `[@ocaml.inline never]` attributes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FunctionInlinePolicy {
    /// Standard cost-model inlining permitted across `hloml`, `.ocmx`, and LLVM passes.
    #[default]
    Default,
    /// Prohibit `.ocmx` snippet extraction, `hloml-opt` helper inlining, and LLVM inlining (`"noinline"`).
    Never,
}

/// Source-location and DWARF local-variable metadata attached to a [`FunctionSpec`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FunctionDebugInfo {
    /// Optional function definition [`MlirOpLocation`].
    pub fn_loc: Option<MlirOpLocation>,
    /// Per-operation `(block_idx, op_idx)` [`MlirOpLocation`] table.
    pub op_locs: BTreeMap<(u32, u32), MlirOpLocation>,
    /// Per-defined-`SsaVal::id` [`MlirOpLocation`] table resilient to CFG block splitting/merging.
    pub ssa_locs: BTreeMap<u32, MlirOpLocation>,
    /// Named OCaml formal parameters and `let`-bound local variables.
    pub variables: Vec<MlirDebugVar>,
    /// Function inlining policy (`Default` vs `Never` from `[@inline never]`).
    pub inline_policy: FunctionInlinePolicy,
}

impl FunctionDebugInfo {
    /// Returns an empty [`FunctionDebugInfo`] suitable for `const` contexts.
    ///
    /// # Returns
    /// Empty [`FunctionDebugInfo`].
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            fn_loc: None,
            op_locs: BTreeMap::new(),
            ssa_locs: BTreeMap::new(),
            variables: Vec::new(),
            inline_policy: FunctionInlinePolicy::Default,
        }
    }
}
