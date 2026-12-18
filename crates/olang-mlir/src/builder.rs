// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Strongly typed MLIR module, function, CFG, `hloml`, `oml`, and `llvm` dialect builders.
//!
//! Provides [`crate::builder::MlirModuleBuilder`], [`crate::builder::FunctionBuilder`],
//! [`crate::builder::HlomlBuilder`], [`crate::builder::OmlBuilder`], and
//! [`crate::builder::LlvmDialectBuilder`] without primitive string obsession, materializing verified
//! `melior` LLVM/MLIR 23 modules via [`crate::MlirBackendPort::build_and_verify_module`].

use std::collections::BTreeMap;

use olang_error::{OlangError, OlangResult};
use olang_types::BoundsCheckMode;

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

/// Binary 63-bit integer operations in `hloml`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HlomlIntBinOp {
    /// `hloml.int_add` (`+`).
    Add,
    /// `hloml.int_sub` (`-`).
    Sub,
    /// `hloml.int_mul` (`*`).
    Mul,
    /// `hloml.int_div` (`/`).
    Div,
    /// `hloml.int_rem` (`mod`).
    Rem,
    /// `hloml.int_and` (`land`).
    And,
    /// `hloml.int_or` (`lor`).
    Or,
    /// `hloml.int_xor` (`lxor`).
    Xor,
    /// `hloml.int_shl` (`lsl`).
    Shl,
    /// `hloml.int_lshr` (`lsr`).
    Lshr,
    /// `hloml.int_ashr` (`asr`).
    Ashr,
}

impl HlomlIntBinOp {
    /// Full MLIR operation name in the `hloml` dialect.
    ///
    /// # Returns
    /// Static operation name.
    #[must_use]
    pub const fn op_name(self) -> &'static str {
        match self {
            Self::Add => "hloml.int_add",
            Self::Sub => "hloml.int_sub",
            Self::Mul => "hloml.int_mul",
            Self::Div => "hloml.int_div",
            Self::Rem => "hloml.int_rem",
            Self::And => "hloml.int_and",
            Self::Or => "hloml.int_or",
            Self::Xor => "hloml.int_xor",
            Self::Shl => "hloml.int_shl",
            Self::Lshr => "hloml.int_lshr",
            Self::Ashr => "hloml.int_ashr",
        }
    }
}

/// Binary IEEE-754 floating-point operations in `hloml`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HlomlFloatBinOp {
    /// `hloml.float_add` (`+.`).
    Add,
    /// `hloml.float_sub` (`-.`).
    Sub,
    /// `hloml.float_mul` (`*.`).
    Mul,
    /// `hloml.float_div` (`/.`).
    Div,
}

impl HlomlFloatBinOp {
    /// Full MLIR operation name in the `hloml` dialect.
    ///
    /// # Returns
    /// Static operation name.
    #[must_use]
    pub const fn op_name(self) -> &'static str {
        match self {
            Self::Add => "hloml.float_add",
            Self::Sub => "hloml.float_sub",
            Self::Mul => "hloml.float_mul",
            Self::Div => "hloml.float_div",
        }
    }
}

/// Comparison predicate attached to `hloml.cmp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HlomlCmpPred {
    /// Structural equality (`=`).
    StructEq,
    /// Structural inequality (`<>`).
    StructNe,
    /// Physical word equality (`==`).
    PhysEq,
    /// Physical word inequality (`!=`).
    PhysNe,
    /// Less-than (`<`).
    Lt,
    /// Less-than-or-equal (`<=`).
    Le,
    /// Greater-than (`>`).
    Gt,
    /// Greater-than-or-equal (`>=`).
    Ge,
}

impl HlomlCmpPred {
    /// Canonical predicate attribute string stored on `hloml.cmp`.
    ///
    /// # Returns
    /// Static predicate identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StructEq => "eq",
            Self::StructNe => "ne",
            Self::PhysEq => "phys_eq",
            Self::PhysNe => "phys_ne",
            Self::Lt => "lt",
            Self::Le => "le",
            Self::Gt => "gt",
            Self::Ge => "ge",
        }
    }
}

/// Binary integer operations in the MLIR `llvm` dialect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LlvmIntBinOp {
    /// `llvm.add`.
    Add,
    /// `llvm.sub`.
    Sub,
    /// `llvm.mul`.
    Mul,
    /// `llvm.sdiv`.
    Sdiv,
    /// `llvm.srem`.
    Srem,
    /// `llvm.and`.
    And,
    /// `llvm.or`.
    Or,
    /// `llvm.xor`.
    Xor,
    /// `llvm.shl`.
    Shl,
    /// `llvm.lshr`.
    Lshr,
    /// `llvm.ashr`.
    Ashr,
}

impl LlvmIntBinOp {
    /// Full MLIR operation name in the `llvm` dialect.
    ///
    /// # Returns
    /// Static `llvm.*` operation name.
    #[must_use]
    pub const fn op_name(self) -> &'static str {
        match self {
            Self::Add => "llvm.add",
            Self::Sub => "llvm.sub",
            Self::Mul => "llvm.mul",
            Self::Sdiv => "llvm.sdiv",
            Self::Srem => "llvm.srem",
            Self::And => "llvm.and",
            Self::Or => "llvm.or",
            Self::Xor => "llvm.xor",
            Self::Shl => "llvm.shl",
            Self::Lshr => "llvm.lshr",
            Self::Ashr => "llvm.ashr",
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

/// Specification of a single MLIR operation inside a [`BlockSpec`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpKind {
    /// Generic or dialect operation built via `OperationBuilder::new`.
    Generic {
        /// Full MLIR operation name (e.g. `"hloml.int_add"`, `"oml.tag_int"`, `"llvm.add"`).
        op_name: String,
        /// Input SSA operand handles.
        operands: Vec<SsaVal>,
        /// Output SSA result handles.
        results: Vec<SsaVal>,
        /// Named operation attributes.
        attrs: Vec<(String, MlirAttr)>,
    },
    /// Unconditional `cf.br ^dest(args...)` terminator.
    CfBr {
        /// Target basic block.
        dest: BlockId,
        /// Block arguments passed to `dest`.
        args: Vec<SsaVal>,
    },
    /// Conditional `cf.cond_br %cond, ^true_dest(...), ^false_dest(...)` terminator.
    CfCondBr {
        /// `i1` condition value.
        cond: SsaVal,
        /// Target block when `cond == 1`.
        true_dest: BlockId,
        /// Arguments forwarded to `true_dest`.
        true_args: Vec<SsaVal>,
        /// Target block when `cond == 0`.
        false_dest: BlockId,
        /// Arguments forwarded to `false_dest`.
        false_args: Vec<SsaVal>,
    },
    /// Multi-way `cf.switch %flag : int_ty, [default: ^default_dest(...), val_i: ^case_i(...)]` terminator.
    CfSwitch {
        /// Signless integer (`i8`, `i32`, or `i64`) selector value.
        flag: SsaVal,
        /// Fallback target block when `flag` matches none of `cases`.
        default_dest: BlockId,
        /// Arguments forwarded to `default_dest`.
        default_args: Vec<SsaVal>,
        /// Ordered `(case_value, dest_block, dest_args)` jump-table arms.
        cases: Vec<(i64, BlockId, Vec<SsaVal>)>,
    },
    /// Direct `func.call @callee(args...)` operation.
    FuncCall {
        /// Callee symbol name (without `@`).
        callee: String,
        /// Call operand SSA values.
        args: Vec<SsaVal>,
        /// Produced result SSA values (`0` or `1` elements).
        results: Vec<SsaVal>,
    },
    /// `func.return` terminator returning zero or more SSA values.
    FuncReturn {
        /// Returned SSA values.
        operands: Vec<SsaVal>,
    },
}

/// Specification of a basic block inside a [`FunctionSpec`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockSpec {
    /// Block parameter SSA values (`(SsaVal)` in order).
    pub args: Vec<SsaVal>,
    /// Ordered operations in this basic block.
    pub ops: Vec<OpKind>,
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

/// Specification of a `func.func` definition or external declaration inside [`MlirModuleSpec`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FunctionSpec {
    /// Function symbol name (without leading `@`).
    pub sym_name: String,
    /// Public vs private symbol visibility.
    pub visibility: SymbolVisibility,
    /// Entry parameter types.
    pub arg_types: Vec<MlirType>,
    /// Function return types.
    pub ret_types: Vec<MlirType>,
    /// Basic blocks (empty for external `func.func private @decl(...)` declarations).
    pub blocks: Vec<BlockSpec>,
    /// Total count of SSA value slots minted inside this function.
    pub num_ssa_vals: u32,
    /// Source-span locations and DWARF variable descriptors.
    pub debug: FunctionDebugInfo,
}

/// Complete typed MLIR module specification materialized by [`crate::MlirBackendPort::build_and_verify_module`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MlirModuleSpec {
    /// Ordered `func.func` declarations and definitions in the module.
    pub functions: Vec<FunctionSpec>,
}

/// Builder for a single `func.func` CFG body supporting [`HlomlBuilder`], [`OmlBuilder`], and [`LlvmDialectBuilder`].
#[derive(Debug)]
pub struct FunctionBuilder {
    /// Underlying [`FunctionSpec`] being populated.
    spec: FunctionSpec,
    /// Currently active basic block receiving emitted operations.
    current_block: BlockId,
    /// Entry parameter [`SsaVal`]s.
    entry_args: Vec<SsaVal>,
    /// Active [`MlirOpLocation`] stamped onto newly emitted operations.
    current_loc: Option<MlirOpLocation>,
}

impl FunctionBuilder {
    /// Creates a new [`FunctionBuilder`] with an initialized entry block (`^bb0`).
    ///
    /// # Arguments
    /// * `sym_name` - Function symbol name without leading `@`.
    /// * `visibility` - [`SymbolVisibility`] (`Public` or `Private`).
    /// * `arg_types` - Slice of parameter [`MlirType`]s.
    /// * `ret_types` - Slice of result [`MlirType`]s.
    ///
    /// # Returns
    /// Initialized [`FunctionBuilder`] positioned at [`BlockId::ENTRY`].
    #[must_use]
    pub fn new(
        sym_name: impl Into<String>,
        visibility: SymbolVisibility,
        arg_types: &[MlirType],
        ret_types: &[MlirType],
    ) -> Self {
        let mut next_id: u32 = 0;
        let mut entry_args = Vec::with_capacity(arg_types.len());
        for &ty in arg_types {
            entry_args.push(SsaVal { id: next_id, ty });
            next_id = next_id.saturating_add(1);
        }
        let entry_block = BlockSpec {
            args: entry_args.clone(),
            ops: Vec::new(),
        };
        Self {
            spec: FunctionSpec {
                sym_name: sym_name.into(),
                visibility,
                arg_types: arg_types.to_vec(),
                ret_types: ret_types.to_vec(),
                blocks: vec![entry_block],
                num_ssa_vals: next_id,
                debug: FunctionDebugInfo::default(),
            },
            current_block: BlockId::ENTRY,
            entry_args,
            current_loc: None,
        }
    }

    /// Reconstructs a [`FunctionBuilder`] from an existing [`FunctionSpec`] and active [`BlockId`].
    ///
    /// # Arguments
    /// * `spec` - Existing [`FunctionSpec`].
    /// * `current_block` - Active [`BlockId`] cursor.
    ///
    /// # Returns
    /// Rehydrated [`FunctionBuilder`].
    #[must_use]
    pub fn from_spec(spec: FunctionSpec, current_block: BlockId) -> Self {
        let entry_args = spec
            .blocks
            .first()
            .map_or_else(Vec::new, |b| b.args.clone());
        let current_loc = spec.debug.fn_loc.clone();
        Self {
            spec,
            current_block,
            entry_args,
            current_loc,
        }
    }

    /// Records the function definition [`MlirOpLocation`] and sets it as the default current op location.
    ///
    /// # Arguments
    /// * `loc` - Function definition [`MlirOpLocation`].
    pub fn set_fn_loc(&mut self, loc: MlirOpLocation) {
        if self.current_loc.is_none() {
            self.current_loc = Some(loc.clone());
        }
        self.spec.debug.fn_loc = Some(loc);
    }

    /// Replaces the active operation [`MlirOpLocation`] cursor and returns the previous cursor.
    ///
    /// # Arguments
    /// * `loc` - New active [`MlirOpLocation`] (or `None`).
    ///
    /// # Returns
    /// Previous `Option<MlirOpLocation>`.
    pub const fn set_current_loc(&mut self, loc: Option<MlirOpLocation>) -> Option<MlirOpLocation> {
        std::mem::replace(&mut self.current_loc, loc)
    }

    /// Borrows the currently active operation [`MlirOpLocation`], if set.
    ///
    /// # Returns
    /// `Option<&MlirOpLocation>`.
    #[must_use]
    pub const fn current_loc(&self) -> Option<&MlirOpLocation> {
        self.current_loc.as_ref()
    }

    /// Appends a DWARF formal-parameter or `let`-local [`MlirDebugVar`] descriptor to this function.
    ///
    /// # Arguments
    /// * `var` - [`MlirDebugVar`] binding metadata.
    pub fn record_debug_var(&mut self, var: MlirDebugVar) {
        self.spec.debug.variables.push(var);
    }

    /// Returns the entry parameter [`SsaVal`]s of this function.
    ///
    /// # Returns
    /// Slice of entry [`SsaVal`]s.
    #[must_use]
    pub fn entry_args(&self) -> &[SsaVal] {
        &self.entry_args
    }

    /// Returns the currently active [`BlockId`].
    ///
    /// # Returns
    /// Active [`BlockId`].
    #[must_use]
    pub const fn current_block(&self) -> BlockId {
        self.current_block
    }

    /// Appends a new basic block with `arg_types` parameters without switching the insertion cursor.
    ///
    /// # Arguments
    /// * `arg_types` - Block parameter [`MlirType`]s.
    ///
    /// # Returns
    /// Pair `(new_block_id, block_arg_values)`.
    pub fn create_block(&mut self, arg_types: &[MlirType]) -> (BlockId, Vec<SsaVal>) {
        let blk_idx = u32::try_from(self.spec.blocks.len()).unwrap_or(u32::MAX);
        let mut args = Vec::with_capacity(arg_types.len());
        for &ty in arg_types {
            args.push(SsaVal {
                id: self.spec.num_ssa_vals,
                ty,
            });
            self.spec.num_ssa_vals = self.spec.num_ssa_vals.saturating_add(1);
        }
        self.spec.blocks.push(BlockSpec {
            args: args.clone(),
            ops: Vec::new(),
        });
        (BlockId::new(blk_idx), args)
    }

    /// Moves the insertion cursor to `block`.
    ///
    /// # Arguments
    /// * `block` - Target [`BlockId`] created in this function.
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `block` does not exist in this function.
    pub fn switch_to_block(&mut self, block: BlockId) -> OlangResult<()> {
        let idx = usize::try_from(block.raw()).unwrap_or(usize::MAX);
        if idx >= self.spec.blocks.len() {
            return Err(OlangError::InvalidDomainValue {
                type_name: "BlockId",
                rejected_value: block.raw().to_string(),
                constraint: "block index out of bounds for FunctionBuilder",
            });
        }
        self.current_block = block;
        Ok(())
    }

    /// Mints a fresh [`SsaVal`] of type `ty`.
    ///
    /// # Arguments
    /// * `ty` - Result [`MlirType`].
    ///
    /// # Returns
    /// Newly minted [`SsaVal`].
    const fn fresh_val(&mut self, ty: MlirType) -> SsaVal {
        let v = SsaVal {
            id: self.spec.num_ssa_vals,
            ty,
        };
        self.spec.num_ssa_vals = self.spec.num_ssa_vals.saturating_add(1);
        v
    }

    /// Appends an [`OpKind`] to the currently active basic block, stamping `self.current_loc` if set.
    ///
    /// # Arguments
    /// * `op` - Operation specification to append.
    pub fn push_raw_op(&mut self, op: OpKind) {
        let b_raw = self.current_block.raw();
        let idx = usize::try_from(b_raw).unwrap_or(0);
        if let Some(blk) = self.spec.blocks.get_mut(idx) {
            if let Some(ref loc) = self.current_loc {
                let op_raw = u32::try_from(blk.ops.len()).unwrap_or(0);
                self.spec.debug.op_locs.insert((b_raw, op_raw), loc.clone());
                match &op {
                    OpKind::Generic { results, .. } | OpKind::FuncCall { results, .. } => {
                        for r in results {
                            self.spec.debug.ssa_locs.insert(r.id, loc.clone());
                        }
                    }
                    OpKind::CfBr { .. }
                    | OpKind::CfCondBr { .. }
                    | OpKind::CfSwitch { .. }
                    | OpKind::FuncReturn { .. } => {}
                }
            }
            blk.ops.push(op);
        }
    }

    /// Emits a single-result dialect operation into the active basic block.
    ///
    /// # Arguments
    /// * `op_name` - Full MLIR operation name.
    /// * `operands` - Input [`SsaVal`]s.
    /// * `attrs` - Named [`MlirAttr`] pairs.
    /// * `res_ty` - Result [`MlirType`].
    ///
    /// # Returns
    /// Produced [`SsaVal`].
    pub fn emit_op1(
        &mut self,
        op_name: &str,
        operands: &[SsaVal],
        attrs: Vec<(String, MlirAttr)>,
        res_ty: MlirType,
    ) -> SsaVal {
        let out = self.fresh_val(res_ty);
        self.push_raw_op(OpKind::Generic {
            op_name: op_name.to_owned(),
            operands: operands.to_vec(),
            results: vec![out],
            attrs,
        });
        out
    }

    /// Emits a zero-result dialect operation into the active basic block.
    ///
    /// # Arguments
    /// * `op_name` - Full MLIR operation name.
    /// * `operands` - Input [`SsaVal`]s.
    /// * `attrs` - Named [`MlirAttr`] pairs.
    pub fn emit_op0(&mut self, op_name: &str, operands: &[SsaVal], attrs: Vec<(String, MlirAttr)>) {
        self.push_raw_op(OpKind::Generic {
            op_name: op_name.to_owned(),
            operands: operands.to_vec(),
            results: Vec::new(),
            attrs,
        });
    }

    /// Emits a multi-result dialect operation into the active basic block.
    ///
    /// # Arguments
    /// * `op_name` - Full MLIR operation name.
    /// * `operands` - Input [`SsaVal`]s.
    /// * `attrs` - Named [`MlirAttr`] pairs.
    /// * `res_tys` - Result [`MlirType`] slice.
    ///
    /// # Returns
    /// Vector of produced [`SsaVal`]s matching `res_tys`.
    pub fn emit_op_multi(
        &mut self,
        op_name: &str,
        operands: &[SsaVal],
        attrs: Vec<(String, MlirAttr)>,
        res_tys: &[MlirType],
    ) -> Vec<SsaVal> {
        let mut outs = Vec::with_capacity(res_tys.len());
        for &ty in res_tys {
            outs.push(self.fresh_val(ty));
        }
        self.push_raw_op(OpKind::Generic {
            op_name: op_name.to_owned(),
            operands: operands.to_vec(),
            results: outs.clone(),
            attrs,
        });
        outs
    }

    /// Emits `arith.constant` producing an `i1` scalar.
    ///
    /// # Arguments
    /// * `flag` - [`AttrFlag`] value (`Disabled` = `false`, `Enabled` = `true`).
    ///
    /// # Returns
    /// `i1` [`SsaVal`].
    pub fn arith_const_i1(&mut self, flag: AttrFlag) -> SsaVal {
        self.emit_op1(
            "arith.constant",
            &[],
            vec![(String::from("value"), MlirAttr::Flag(flag))],
            MlirType::Builtin(BuiltinScalarType::I1),
        )
    }

    /// Emits `arith.constant` producing an `i8` scalar.
    ///
    /// # Arguments
    /// * `val` - Signed 8-bit integer value.
    ///
    /// # Returns
    /// `i8` [`SsaVal`].
    pub fn arith_const_i8(&mut self, val: i8) -> SsaVal {
        self.emit_op1(
            "arith.constant",
            &[],
            vec![(String::from("value"), MlirAttr::I8(val))],
            MlirType::Builtin(BuiltinScalarType::I8),
        )
    }

    /// Emits `arith.constant` producing an `i32` scalar.
    ///
    /// # Arguments
    /// * `val` - Signed 32-bit integer value.
    ///
    /// # Returns
    /// `i32` [`SsaVal`].
    pub fn arith_const_i32(&mut self, val: i32) -> SsaVal {
        self.emit_op1(
            "arith.constant",
            &[],
            vec![(String::from("value"), MlirAttr::I32(val))],
            MlirType::Builtin(BuiltinScalarType::I32),
        )
    }

    /// Emits `arith.constant` producing an `i64` scalar.
    ///
    /// # Arguments
    /// * `val` - Signed 64-bit integer value.
    ///
    /// # Returns
    /// `i64` [`SsaVal`].
    pub fn arith_const_i64(&mut self, val: i64) -> SsaVal {
        self.emit_op1(
            "arith.constant",
            &[],
            vec![(String::from("value"), MlirAttr::I64(val))],
            MlirType::Builtin(BuiltinScalarType::I64),
        )
    }

    /// Emits `arith.constant` producing an `f64` IEEE-754 scalar.
    ///
    /// # Arguments
    /// * `val` - 64-bit floating-point constant.
    ///
    /// # Returns
    /// `f64` [`SsaVal`].
    pub fn arith_const_f64(&mut self, val: f64) -> SsaVal {
        self.emit_op1(
            "arith.constant",
            &[],
            vec![(String::from("value"), MlirAttr::F64Bits(val.to_bits()))],
            MlirType::Builtin(BuiltinScalarType::F64),
        )
    }

    /// Emits an unconditional `cf.br ^dest(args...)` block terminator.
    ///
    /// # Arguments
    /// * `dest` - Target [`BlockId`].
    /// * `args` - Arguments passed to `dest`.
    pub fn cf_br(&mut self, dest: BlockId, args: &[SsaVal]) {
        self.push_raw_op(OpKind::CfBr {
            dest,
            args: args.to_vec(),
        });
    }

    /// Emits a conditional `cf.cond_br` block terminator on an `i1` condition.
    ///
    /// # Arguments
    /// * `cond` - `i1` predicate [`SsaVal`].
    /// * `true_dest` - Target [`BlockId`] when `cond` is `1`.
    /// * `true_args` - Block arguments passed to `true_dest`.
    /// * `false_dest` - Target [`BlockId`] when `cond` is `0`.
    /// * `false_args` - Block arguments passed to `false_dest`.
    pub fn cf_cond_br(
        &mut self,
        cond: SsaVal,
        true_dest: BlockId,
        true_args: &[SsaVal],
        false_dest: BlockId,
        false_args: &[SsaVal],
    ) {
        self.push_raw_op(OpKind::CfCondBr {
            cond,
            true_dest,
            true_args: true_args.to_vec(),
            false_dest,
            false_args: false_args.to_vec(),
        });
    }

    /// Emits a multi-way `cf.switch` block terminator on an integer `flag` value.
    ///
    /// Lowered directly to [`Self::cf_br`] when `cases` is empty.
    ///
    /// # Arguments
    /// * `flag` - Signless integer selector [`SsaVal`] (`i8`, `i32`, or `i64`).
    /// * `default_dest` - Fallback [`BlockId`] when `flag` matches no entry in `cases`.
    /// * `default_args` - Block arguments forwarded to `default_dest`.
    /// * `cases` - Slice of `(case_value, target_block, target_args)` arms.
    pub fn cf_switch(
        &mut self,
        flag: SsaVal,
        default_dest: BlockId,
        default_args: &[SsaVal],
        cases: &[(i64, BlockId, Vec<SsaVal>)],
    ) {
        if cases.is_empty() {
            self.cf_br(default_dest, default_args);
            return;
        }
        self.push_raw_op(OpKind::CfSwitch {
            flag,
            default_dest,
            default_args: default_args.to_vec(),
            cases: cases.to_vec(),
        });
    }

    /// Emits a direct `func.call @callee(args...)` returning a single [`SsaVal`].
    ///
    /// # Arguments
    /// * `callee` - Target function symbol name without `@`.
    /// * `args` - Argument [`SsaVal`]s.
    /// * `ret_ty` - Return [`MlirType`].
    ///
    /// # Returns
    /// Result [`SsaVal`].
    pub fn func_call(&mut self, callee: &str, args: &[SsaVal], ret_ty: MlirType) -> SsaVal {
        let out = self.fresh_val(ret_ty);
        self.push_raw_op(OpKind::FuncCall {
            callee: callee.to_owned(),
            args: args.to_vec(),
            results: vec![out],
        });
        out
    }

    /// Emits a `func.return` terminator returning `operands`.
    ///
    /// # Arguments
    /// * `operands` - Returned [`SsaVal`] slice.
    pub fn func_return(&mut self, operands: &[SsaVal]) {
        self.push_raw_op(OpKind::FuncReturn {
            operands: operands.to_vec(),
        });
    }

    /// Borrows a [`HlomlBuilder`] view over this [`FunctionBuilder`].
    ///
    /// # Returns
    /// [`HlomlBuilder`] bound to `self`.
    pub const fn hloml(&mut self) -> HlomlBuilder<'_> {
        HlomlBuilder { fb: self }
    }

    /// Borrows an [`OmlBuilder`] view over this [`FunctionBuilder`].
    ///
    /// # Returns
    /// [`OmlBuilder`] bound to `self`.
    pub const fn oml(&mut self) -> OmlBuilder<'_> {
        OmlBuilder { fb: self }
    }

    /// Borrows an [`LlvmDialectBuilder`] view over this [`FunctionBuilder`].
    ///
    /// # Returns
    /// [`LlvmDialectBuilder`] bound to `self`.
    pub const fn llvm(&mut self) -> LlvmDialectBuilder<'_> {
        LlvmDialectBuilder { fb: self }
    }

    /// Consumes this [`FunctionBuilder`] and returns the completed [`FunctionSpec`].
    ///
    /// # Returns
    /// Completed [`FunctionSpec`].
    #[must_use]
    pub fn finish(self) -> FunctionSpec {
        self.spec
    }
}

/// Top-level builder accumulating `func.func` declarations and definitions into an [`MlirModuleSpec`].
#[derive(Clone, Debug, Default)]
pub struct MlirModuleBuilder {
    /// Underlying [`MlirModuleSpec`].
    spec: MlirModuleSpec,
}

impl MlirModuleBuilder {
    /// Creates an empty [`MlirModuleBuilder`].
    ///
    /// # Returns
    /// Empty [`MlirModuleBuilder`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            spec: MlirModuleSpec {
                functions: Vec::new(),
            },
        }
    }

    /// Adds an external `func.func private @sym_name(...)` declaration with zero body blocks.
    ///
    /// # Arguments
    /// * `sym_name` - External symbol name without `@`.
    /// * `arg_types` - Parameter [`MlirType`] slice.
    /// * `ret_types` - Result [`MlirType`] slice.
    pub fn declare_external_func(
        &mut self,
        sym_name: impl Into<String>,
        arg_types: &[MlirType],
        ret_types: &[MlirType],
    ) {
        self.spec.functions.push(FunctionSpec {
            sym_name: sym_name.into(),
            visibility: SymbolVisibility::Private,
            arg_types: arg_types.to_vec(),
            ret_types: ret_types.to_vec(),
            blocks: Vec::new(),
            num_ssa_vals: 0,
            debug: FunctionDebugInfo::default(),
        });
    }

    /// Appends a completed [`FunctionSpec`] to the module.
    ///
    /// # Arguments
    /// * `func` - Completed [`FunctionSpec`] from [`FunctionBuilder::finish`].
    pub fn add_function(&mut self, func: FunctionSpec) {
        self.spec.functions.push(func);
    }

    /// Returns the number of [`FunctionSpec`]s currently recorded in this module builder.
    ///
    /// # Returns
    /// Current function count.
    #[must_use]
    pub const fn function_count(&self) -> usize {
        self.spec.functions.len()
    }

    /// Stamps `debug.inline_policy` to `policy` on every [`FunctionSpec`] appended at or after `start_index`.
    ///
    /// # Arguments
    /// * `start_index` - Inclusive starting index obtained from [`Self::function_count`].
    /// * `policy` - [`FunctionInlinePolicy`] to apply.
    pub fn set_inline_policy_from(&mut self, start_index: usize, policy: FunctionInlinePolicy) {
        for f in self.spec.functions.iter_mut().skip(start_index) {
            f.debug.inline_policy = policy;
        }
    }

    /// Consumes this builder and returns the completed [`MlirModuleSpec`].
    ///
    /// # Returns
    /// Completed [`MlirModuleSpec`].
    #[must_use]
    pub fn finish(self) -> MlirModuleSpec {
        self.spec
    }
}

/// Strongly typed High-Level OCaml 5 (`hloml`) dialect operation builder.
#[derive(Debug)]
pub struct HlomlBuilder<'a> {
    /// Underlying [`FunctionBuilder`].
    fb: &'a mut FunctionBuilder,
}

/// Alias for [`HlomlBuilder`] matching `HlomlOpBuilder` naming in Wave `00`/`01` specifications.
pub type HlomlOpBuilder<'a> = HlomlBuilder<'a>;

impl HlomlBuilder<'_> {
    /// Emits `hloml.const_unit` (`() : !hloml.unit`).
    ///
    /// # Returns
    /// `!hloml.unit` [`SsaVal`].
    pub fn const_unit(&mut self) -> SsaVal {
        self.fb.emit_op1(
            "hloml.const_unit",
            &[],
            Vec::new(),
            MlirType::Hloml(HlomlType::Unit),
        )
    }

    /// Emits `arith.constant` + `hloml.const_bool` producing `!hloml.bool`.
    ///
    /// # Arguments
    /// * `flag` - Boolean [`AttrFlag`].
    ///
    /// # Returns
    /// `!hloml.bool` [`SsaVal`].
    pub fn const_bool(&mut self, flag: AttrFlag) -> SsaVal {
        let raw = self.fb.arith_const_i1(flag);
        self.fb.emit_op1(
            "hloml.const_bool",
            &[raw],
            Vec::new(),
            MlirType::Hloml(HlomlType::Bool),
        )
    }

    /// Converts an `!hloml.bool` value into an `i1` predicate for `cf.cond_br` via `hloml.cmp` / `hloml.switch_int` + `arith`.
    ///
    /// Uses `hloml.switch_int` returning `i1` (`0` = `false`, `1` = `true`).
    ///
    /// # Arguments
    /// * `bool_val` - `!hloml.bool` [`SsaVal`].
    ///
    /// # Returns
    /// `i1` [`SsaVal`] suitable for [`FunctionBuilder::cf_cond_br`].
    pub fn bool_to_i1(&mut self, bool_val: SsaVal) -> SsaVal {
        let ensured = self.coerce_to(bool_val, MlirType::Hloml(HlomlType::Bool));
        self.fb.emit_op1(
            "hloml.switch_int",
            &[ensured],
            vec![(String::from("cases"), MlirAttr::DenseI64Array(vec![0, 1]))],
            MlirType::Builtin(BuiltinScalarType::I1),
        )
    }

    /// Emits `arith.constant` + `hloml.const_char` producing `!hloml.char`.
    ///
    /// # Arguments
    /// * `byte` - Unsigned 8-bit character code.
    ///
    /// # Returns
    /// `!hloml.char` [`SsaVal`].
    pub fn const_char(&mut self, byte: u8) -> SsaVal {
        let signed = i8::from_ne_bytes([byte]);
        let raw = self.fb.arith_const_i8(signed);
        self.fb.emit_op1(
            "hloml.const_char",
            &[raw],
            Vec::new(),
            MlirType::Hloml(HlomlType::Char),
        )
    }

    /// Emits `arith.constant` + `hloml.const_int` producing `!hloml.int`.
    ///
    /// # Arguments
    /// * `val` - Signed 63-bit integer constant stored in `i64`.
    ///
    /// # Returns
    /// `!hloml.int` [`SsaVal`].
    pub fn const_int(&mut self, val: i64) -> SsaVal {
        let raw = self.fb.arith_const_i64(val);
        self.fb.emit_op1(
            "hloml.const_int",
            &[raw],
            Vec::new(),
            MlirType::Hloml(HlomlType::Int),
        )
    }

    /// Emits `arith.constant` + `hloml.const_float` producing `!hloml.float`.
    ///
    /// # Arguments
    /// * `val` - IEEE-754 `f64` constant.
    ///
    /// # Returns
    /// `!hloml.float` [`SsaVal`].
    pub fn const_float(&mut self, val: f64) -> SsaVal {
        let raw = self.fb.arith_const_f64(val);
        self.fb.emit_op1(
            "hloml.const_float",
            &[raw],
            Vec::new(),
            MlirType::Hloml(HlomlType::Float),
        )
    }

    /// Emits `hloml.const_string` carrying the string payload attribute.
    ///
    /// # Arguments
    /// * `text` - String literal payload.
    ///
    /// # Returns
    /// `!hloml.string` [`SsaVal`].
    pub fn const_string(&mut self, text: &str) -> SsaVal {
        self.fb.emit_op1(
            "hloml.const_string",
            &[],
            vec![(String::from("value"), MlirAttr::Str(text.to_owned()))],
            MlirType::Hloml(HlomlType::String),
        )
    }

    /// Emits `arith.constant` + `hloml.box_int32` producing `!hloml.int32`.
    ///
    /// # Arguments
    /// * `val` - 32-bit integer value.
    ///
    /// # Returns
    /// `!hloml.int32` [`SsaVal`].
    pub fn box_int32(&mut self, val: i32) -> SsaVal {
        let raw = self.fb.arith_const_i32(val);
        self.fb.emit_op1(
            "hloml.box_int32",
            &[raw],
            Vec::new(),
            MlirType::Hloml(HlomlType::Int32),
        )
    }

    /// Emits `arith.constant` + `hloml.box_int64` producing `!hloml.int64`.
    ///
    /// # Arguments
    /// * `val` - 64-bit integer value.
    ///
    /// # Returns
    /// `!hloml.int64` [`SsaVal`].
    pub fn box_int64(&mut self, val: i64) -> SsaVal {
        let raw = self.fb.arith_const_i64(val);
        self.fb.emit_op1(
            "hloml.box_int64",
            &[raw],
            Vec::new(),
            MlirType::Hloml(HlomlType::Int64),
        )
    }

    /// Emits `arith.constant` + `hloml.box_nativeint` producing `!hloml.nativeint`.
    ///
    /// # Arguments
    /// * `val` - Word-sized integer value.
    ///
    /// # Returns
    /// `!hloml.nativeint` [`SsaVal`].
    pub fn box_nativeint(&mut self, val: i64) -> SsaVal {
        let raw = self.fb.arith_const_i64(val);
        self.fb.emit_op1(
            "hloml.box_nativeint",
            &[raw],
            Vec::new(),
            MlirType::Hloml(HlomlType::Nativeint),
        )
    }

    /// Boxes `val` into uniform `!hloml.val` unless `val` already has type `!hloml.val`.
    ///
    /// # Arguments
    /// * `val` - Source [`SsaVal`].
    ///
    /// # Returns
    /// `!hloml.val` [`SsaVal`].
    pub fn ensure_val(&mut self, val: SsaVal) -> SsaVal {
        if val.ty == MlirType::Hloml(HlomlType::Val) {
            val
        } else {
            self.fb.emit_op1(
                "hloml.box_val",
                &[val],
                Vec::new(),
                MlirType::Hloml(HlomlType::Val),
            )
        }
    }

    /// Coerces `val` to `target` using `hloml.box_val` and/or `hloml.unbox_val` when `val.ty != target`.
    ///
    /// # Arguments
    /// * `val` - Source [`SsaVal`].
    /// * `target` - Desired [`MlirType`].
    ///
    /// # Returns
    /// [`SsaVal`] of type `target`.
    pub fn coerce_to(&mut self, val: SsaVal, target: MlirType) -> SsaVal {
        if val.ty == target {
            return val;
        }
        let boxed = self.ensure_val(val);
        if target == MlirType::Hloml(HlomlType::Val) {
            boxed
        } else {
            self.fb
                .emit_op1("hloml.unbox_val", &[boxed], Vec::new(), target)
        }
    }

    /// Normalizes a slice of variadic operands so all elements share one [`MlirType`] (satisfying IRDL `variadic %any`).
    ///
    /// If all elements already have identical types, returns them unchanged; otherwise boxes each element to `!hloml.val`.
    ///
    /// # Arguments
    /// * `items` - Candidate variadic [`SsaVal`] slice.
    ///
    /// # Returns
    /// Homogeneous [`Vec<SsaVal>`].
    pub fn homogenize_variadic(&mut self, items: &[SsaVal]) -> Vec<SsaVal> {
        let Some(first) = items.first() else {
            return Vec::new();
        };
        let uniform = items.iter().all(|v| v.ty == first.ty);
        if uniform {
            items.to_vec()
        } else {
            items.iter().map(|&v| self.ensure_val(v)).collect()
        }
    }

    /// Emits a binary `!hloml.int` operation (`+`, `-`, `*`, `/`, `mod`, `land`, `lor`, `lxor`, `lsl`, `lsr`, `asr`).
    ///
    /// # Arguments
    /// * `op` - [`HlomlIntBinOp`] selector.
    /// * `lhs` - Left operand (coerced to `!hloml.int` if polymorphic).
    /// * `rhs` - Right operand (coerced to `!hloml.int` if polymorphic).
    ///
    /// # Returns
    /// `!hloml.int` [`SsaVal`].
    pub fn int_binop(&mut self, op: HlomlIntBinOp, lhs: SsaVal, rhs: SsaVal) -> SsaVal {
        let l = self.coerce_to(lhs, MlirType::Hloml(HlomlType::Int));
        let r = self.coerce_to(rhs, MlirType::Hloml(HlomlType::Int));
        self.fb.emit_op1(
            op.op_name(),
            &[l, r],
            Vec::new(),
            MlirType::Hloml(HlomlType::Int),
        )
    }

    /// Emits `hloml.int_neg` (`~-`).
    ///
    /// # Arguments
    /// * `operand` - Operand coerced to `!hloml.int`.
    ///
    /// # Returns
    /// `!hloml.int` [`SsaVal`].
    pub fn int_neg(&mut self, operand: SsaVal) -> SsaVal {
        let v = self.coerce_to(operand, MlirType::Hloml(HlomlType::Int));
        self.fb.emit_op1(
            "hloml.int_neg",
            &[v],
            Vec::new(),
            MlirType::Hloml(HlomlType::Int),
        )
    }

    /// Emits a binary `!hloml.float` operation (`+.`, `-.`, `*.`, `/.`).
    ///
    /// # Arguments
    /// * `op` - [`HlomlFloatBinOp`] selector.
    /// * `lhs` - Left operand coerced to `!hloml.float`.
    /// * `rhs` - Right operand coerced to `!hloml.float`.
    ///
    /// # Returns
    /// `!hloml.float` [`SsaVal`].
    pub fn float_binop(&mut self, op: HlomlFloatBinOp, lhs: SsaVal, rhs: SsaVal) -> SsaVal {
        let l = self.coerce_to(lhs, MlirType::Hloml(HlomlType::Float));
        let r = self.coerce_to(rhs, MlirType::Hloml(HlomlType::Float));
        self.fb.emit_op1(
            op.op_name(),
            &[l, r],
            Vec::new(),
            MlirType::Hloml(HlomlType::Float),
        )
    }

    /// Emits `hloml.float_neg` (`~-.`).
    ///
    /// # Arguments
    /// * `operand` - Operand coerced to `!hloml.float`.
    ///
    /// # Returns
    /// `!hloml.float` [`SsaVal`].
    pub fn float_neg(&mut self, operand: SsaVal) -> SsaVal {
        let v = self.coerce_to(operand, MlirType::Hloml(HlomlType::Float));
        self.fb.emit_op1(
            "hloml.float_neg",
            &[v],
            Vec::new(),
            MlirType::Hloml(HlomlType::Float),
        )
    }

    /// Emits `hloml.cmp` with predicate `pred`, homogenizing `lhs` and `rhs` if needed.
    ///
    /// # Arguments
    /// * `pred` - [`HlomlCmpPred`] comparison relation.
    /// * `lhs` - Left operand.
    /// * `rhs` - Right operand.
    ///
    /// # Returns
    /// `!hloml.bool` [`SsaVal`].
    pub fn cmp(&mut self, pred: HlomlCmpPred, lhs: SsaVal, rhs: SsaVal) -> SsaVal {
        let pair = self.homogenize_variadic(&[lhs, rhs]);
        self.fb.emit_op1(
            "hloml.cmp",
            &pair,
            vec![(
                String::from("predicate"),
                MlirAttr::Str(pred.as_str().to_owned()),
            )],
            MlirType::Hloml(HlomlType::Bool),
        )
    }

    /// Emits `hloml.construct_tuple` from labeled or unlabeled element values.
    ///
    /// # Arguments
    /// * `items` - Ordered tuple element [`SsaVal`]s.
    ///
    /// # Returns
    /// `!hloml.tuple` [`SsaVal`].
    pub fn construct_tuple(&mut self, items: &[SsaVal]) -> SsaVal {
        let args = self.homogenize_variadic(items);
        self.fb.emit_op1(
            "hloml.construct_tuple",
            &args,
            Vec::new(),
            MlirType::Hloml(HlomlType::Tuple),
        )
    }

    /// Emits `hloml.construct_adt` from constructor runtime tag and payload fields.
    ///
    /// # Arguments
    /// * `tag` - `!hloml.int` constructor tag discriminant.
    /// * `fields` - Payload field [`SsaVal`]s.
    ///
    /// # Returns
    /// `!hloml.adt` [`SsaVal`].
    pub fn construct_adt(&mut self, tag: SsaVal, fields: &[SsaVal]) -> SsaVal {
        let t = self.coerce_to(tag, MlirType::Hloml(HlomlType::Int));
        let mut ops = Vec::with_capacity(fields.len().saturating_add(1));
        ops.push(t);
        ops.extend(self.homogenize_variadic(fields));
        self.fb.emit_op1(
            "hloml.construct_adt",
            &ops,
            Vec::new(),
            MlirType::Hloml(HlomlType::Adt),
        )
    }

    /// Emits `hloml.read_tag` extracting the runtime constructor tag from an `!hloml.adt`.
    ///
    /// # Arguments
    /// * `adt` - Variant value (coerced to `!hloml.adt` if uniform).
    ///
    /// # Returns
    /// `!hloml.int` tag [`SsaVal`].
    pub fn read_tag(&mut self, adt: SsaVal) -> SsaVal {
        let a = self.coerce_to(adt, MlirType::Hloml(HlomlType::Adt));
        self.fb.emit_op1(
            "hloml.read_tag",
            &[a],
            Vec::new(),
            MlirType::Hloml(HlomlType::Int),
        )
    }

    /// Emits `hloml.read_exn_tag` extracting the extensible constructor stamp (`oo_id`) from an exception or effect packet.
    ///
    /// # Arguments
    /// * `pkt` - Exception or effect packet value (coerced to `!hloml.adt` if uniform).
    ///
    /// # Returns
    /// `!hloml.int` stamp [`SsaVal`].
    pub fn read_exn_tag(&mut self, pkt: SsaVal) -> SsaVal {
        let a = self.coerce_to(pkt, MlirType::Hloml(HlomlType::Adt));
        self.fb.emit_op1(
            "hloml.read_exn_tag",
            &[a],
            Vec::new(),
            MlirType::Hloml(HlomlType::Int),
        )
    }

    /// Emits `hloml.construct_record` from ordered field values.
    ///
    /// # Arguments
    /// * `fields` - Ordered record slot [`SsaVal`]s.
    ///
    /// # Returns
    /// `!hloml.record` [`SsaVal`].
    pub fn construct_record(&mut self, fields: &[SsaVal]) -> SsaVal {
        let args = self.homogenize_variadic(fields);
        self.fb.emit_op1(
            "hloml.construct_record",
            &args,
            Vec::new(),
            MlirType::Hloml(HlomlType::Record),
        )
    }

    /// Emits `hloml.record_with_update` for `{ base with ... }` functional updates.
    ///
    /// # Arguments
    /// * `base` - Base record [`SsaVal`].
    /// * `slot_indices` - Updated 0-based slot indices recorded in `slots` attribute.
    /// * `updates` - Replacement [`SsaVal`]s corresponding to `slot_indices`.
    ///
    /// # Returns
    /// Updated `!hloml.record` [`SsaVal`].
    pub fn record_with_update(
        &mut self,
        base: SsaVal,
        slot_indices: &[i64],
        updates: &[SsaVal],
    ) -> SsaVal {
        let rec = self.coerce_to(base, MlirType::Hloml(HlomlType::Record));
        let mut ops = Vec::with_capacity(updates.len().saturating_add(1));
        ops.push(rec);
        ops.extend(self.homogenize_variadic(updates));
        self.fb.emit_op1(
            "hloml.record_with_update",
            &ops,
            vec![(
                String::from("slots"),
                MlirAttr::DenseI64Array(slot_indices.to_vec()),
            )],
            MlirType::Hloml(HlomlType::Record),
        )
    }

    /// Emits `hloml.project_field` reading 0-based field `index` from a tuple, record, or ADT payload.
    ///
    /// # Arguments
    /// * `aggregate` - Source tuple, record, or ADT [`SsaVal`].
    /// * `index` - `!hloml.int` slot index.
    /// * `res_ty` - Projected field [`MlirType`].
    ///
    /// # Returns
    /// Projected [`SsaVal`].
    pub fn project_field(&mut self, aggregate: SsaVal, index: SsaVal, res_ty: MlirType) -> SsaVal {
        let idx = self.coerce_to(index, MlirType::Hloml(HlomlType::Int));
        self.fb
            .emit_op1("hloml.project_field", &[aggregate, idx], Vec::new(), res_ty)
    }

    /// Emits `hloml.mutate_field` writing `value` into mutable slot `index` of `aggregate`.
    ///
    /// # Arguments
    /// * `aggregate` - Mutable record or object [`SsaVal`].
    /// * `index` - `!hloml.int` slot index.
    /// * `value` - Assigned [`SsaVal`].
    ///
    /// # Returns
    /// `!hloml.unit` [`SsaVal`].
    pub fn mutate_field(&mut self, aggregate: SsaVal, index: SsaVal, value: SsaVal) -> SsaVal {
        let idx = self.coerce_to(index, MlirType::Hloml(HlomlType::Int));
        self.fb.emit_op1(
            "hloml.mutate_field",
            &[aggregate, idx, value],
            Vec::new(),
            MlirType::Hloml(HlomlType::Unit),
        )
    }

    /// Emits `hloml.poly_var_make` from 31-bit tag hash and optional payload.
    ///
    /// # Arguments
    /// * `hash` - `!hloml.int` 31-bit polymorphic variant hash.
    /// * `payload` - Optional payload [`SsaVal`].
    ///
    /// # Returns
    /// `!hloml.poly_var` [`SsaVal`].
    pub fn poly_var_make(&mut self, hash: SsaVal, payload: Option<SsaVal>) -> SsaVal {
        let h = self.coerce_to(hash, MlirType::Hloml(HlomlType::Int));
        let ops = payload.map_or_else(|| vec![h], |p| vec![h, p]);
        self.fb.emit_op1(
            "hloml.poly_var_make",
            &ops,
            Vec::new(),
            MlirType::Hloml(HlomlType::PolyVar),
        )
    }

    /// Emits `hloml.poly_var_hash` reading the 31-bit constructor hash from `!hloml.poly_var`.
    ///
    /// # Arguments
    /// * `pv` - Polymorphic variant [`SsaVal`].
    ///
    /// # Returns
    /// `!hloml.int` hash [`SsaVal`].
    pub fn poly_var_hash(&mut self, pv: SsaVal) -> SsaVal {
        let p = self.coerce_to(pv, MlirType::Hloml(HlomlType::PolyVar));
        self.fb.emit_op1(
            "hloml.poly_var_hash",
            &[p],
            Vec::new(),
            MlirType::Hloml(HlomlType::Int),
        )
    }

    /// Emits `hloml.construct_array` (`[| ... |]`).
    ///
    /// # Arguments
    /// * `elems` - Element [`SsaVal`] slice.
    ///
    /// # Returns
    /// `!hloml.array` [`SsaVal`].
    pub fn construct_array(&mut self, elems: &[SsaVal]) -> SsaVal {
        let args = self.homogenize_variadic(elems);
        self.fb.emit_op1(
            "hloml.construct_array",
            &args,
            Vec::new(),
            MlirType::Hloml(HlomlType::Array),
        )
    }

    /// Emits `hloml.construct_iarray` (OCaml 5.4+ immutable `iarray`).
    ///
    /// # Arguments
    /// * `elems` - Element [`SsaVal`] slice.
    ///
    /// # Returns
    /// `!hloml.iarray` [`SsaVal`].
    pub fn construct_iarray(&mut self, elems: &[SsaVal]) -> SsaVal {
        let args = self.homogenize_variadic(elems);
        self.fb.emit_op1(
            "hloml.construct_iarray",
            &args,
            Vec::new(),
            MlirType::Hloml(HlomlType::Iarray),
        )
    }

    /// Emits `hloml.construct_float_array` (`floatarray`).
    ///
    /// # Arguments
    /// * `elems` - Float element [`SsaVal`] slice (coerced to `!hloml.float`).
    ///
    /// # Returns
    /// `!hloml.float_array` [`SsaVal`].
    pub fn construct_float_array(&mut self, elems: &[SsaVal]) -> SsaVal {
        let args: Vec<SsaVal> = elems
            .iter()
            .map(|&e| self.coerce_to(e, MlirType::Hloml(HlomlType::Float)))
            .collect();
        self.fb.emit_op1(
            "hloml.construct_float_array",
            &args,
            Vec::new(),
            MlirType::Hloml(HlomlType::FloatArray),
        )
    }

    /// Ensures `container` is one of `!hloml.array`, `!hloml.iarray`, or `!hloml.float_array`.
    ///
    /// # Arguments
    /// * `container` - Candidate sequence [`SsaVal`].
    ///
    /// # Returns
    /// Sequence [`SsaVal`] satisfying `hloml.array_len`/`array_get` constraints.
    fn ensure_any_array(&mut self, container: SsaVal) -> SsaVal {
        if container.ty == MlirType::Hloml(HlomlType::Array)
            || container.ty == MlirType::Hloml(HlomlType::Iarray)
            || container.ty == MlirType::Hloml(HlomlType::FloatArray)
        {
            container
        } else {
            self.coerce_to(container, MlirType::Hloml(HlomlType::Array))
        }
    }

    /// Emits `hloml.array_len` on an `array`, `iarray`, or `float_array`.
    ///
    /// # Arguments
    /// * `container` - Sequence [`SsaVal`].
    ///
    /// # Returns
    /// `!hloml.int` length [`SsaVal`].
    pub fn array_len(&mut self, container: SsaVal) -> SsaVal {
        let seq = self.ensure_any_array(container);
        self.fb.emit_op1(
            "hloml.array_len",
            &[seq],
            Vec::new(),
            MlirType::Hloml(HlomlType::Int),
        )
    }

    /// Emits `hloml.array_get` reading element `index` from `container`.
    ///
    /// # Arguments
    /// * `container` - Sequence [`SsaVal`].
    /// * `index` - `!hloml.int` index [`SsaVal`].
    /// * `elem_ty` - Element [`MlirType`].
    ///
    /// # Returns
    /// Element [`SsaVal`].
    pub fn array_get(&mut self, container: SsaVal, index: SsaVal, elem_ty: MlirType) -> SsaVal {
        let seq = self.ensure_any_array(container);
        let idx = self.coerce_to(index, MlirType::Hloml(HlomlType::Int));
        self.fb
            .emit_op1("hloml.array_get", &[seq, idx], Vec::new(), elem_ty)
    }

    /// Emits `hloml.array_set` writing `value` into mutable `array` or `float_array` at `index`.
    ///
    /// # Arguments
    /// * `container` - Mutable `!hloml.array` or `!hloml.float_array`.
    /// * `index` - `!hloml.int` index.
    /// * `value` - Element [`SsaVal`] to store.
    ///
    /// # Returns
    /// `!hloml.unit` [`SsaVal`].
    pub fn array_set(&mut self, container: SsaVal, index: SsaVal, value: SsaVal) -> SsaVal {
        let seq = if container.ty == MlirType::Hloml(HlomlType::FloatArray) {
            container
        } else {
            self.coerce_to(container, MlirType::Hloml(HlomlType::Array))
        };
        let idx = self.coerce_to(index, MlirType::Hloml(HlomlType::Int));
        self.fb.emit_op1(
            "hloml.array_set",
            &[seq, idx, value],
            Vec::new(),
            MlirType::Hloml(HlomlType::Unit),
        )
    }

    /// Emits `hloml.float_array_alloc` allocating an unboxed `Double_array_tag = 254` float array.
    ///
    /// # Arguments
    /// * `count` - Element count coerced to `!hloml.int`.
    /// * `init` - Initial element value coerced to `!hloml.float`.
    ///
    /// # Returns
    /// `!hloml.float_array` [`SsaVal`].
    pub fn float_array_alloc(&mut self, count: SsaVal, init: SsaVal) -> SsaVal {
        let n = self.coerce_to(count, MlirType::Hloml(HlomlType::Int));
        let f = self.coerce_to(init, MlirType::Hloml(HlomlType::Float));
        self.fb.emit_op1(
            "hloml.float_array_alloc",
            &[n, f],
            Vec::new(),
            MlirType::Hloml(HlomlType::FloatArray),
        )
    }

    /// Emits `hloml.float_array_get` reading an unboxed `!hloml.float` element under `bounds_mode`.
    ///
    /// # Arguments
    /// * `array` - Statically typed float array [`SsaVal`].
    /// * `index` - Element index coerced to `!hloml.int`.
    /// * `bounds_mode` - [`BoundsCheckMode`] policy (`Checked`, `ProvablyInBounds`, or `ExplicitUnsafe`).
    ///
    /// # Returns
    /// `!hloml.float` [`SsaVal`].
    pub fn float_array_get(
        &mut self,
        array: SsaVal,
        index: SsaVal,
        bounds_mode: BoundsCheckMode,
    ) -> SsaVal {
        let idx = self.coerce_to(index, MlirType::Hloml(HlomlType::Int));
        self.fb.emit_op1(
            "hloml.float_array_get",
            &[array, idx],
            vec![(
                String::from("bounds_mode"),
                MlirAttr::Str(bounds_mode.as_attr_str().to_owned()),
            )],
            MlirType::Hloml(HlomlType::Float),
        )
    }

    /// Emits `hloml.float_array_set` storing an unboxed `!hloml.float` element under `bounds_mode`.
    ///
    /// # Arguments
    /// * `array` - Mutable statically typed float array [`SsaVal`].
    /// * `index` - Element index coerced to `!hloml.int`.
    /// * `value` - Float scalar coerced to `!hloml.float`.
    /// * `bounds_mode` - [`BoundsCheckMode`] policy (`Checked`, `ProvablyInBounds`, or `ExplicitUnsafe`).
    ///
    /// # Returns
    /// `!hloml.unit` [`SsaVal`].
    pub fn float_array_set(
        &mut self,
        array: SsaVal,
        index: SsaVal,
        value: SsaVal,
        bounds_mode: BoundsCheckMode,
    ) -> SsaVal {
        let idx = self.coerce_to(index, MlirType::Hloml(HlomlType::Int));
        let val = self.coerce_to(value, MlirType::Hloml(HlomlType::Float));
        self.fb.emit_op1(
            "hloml.float_array_set",
            &[array, idx, val],
            vec![(
                String::from("bounds_mode"),
                MlirAttr::Str(bounds_mode.as_attr_str().to_owned()),
            )],
            MlirType::Hloml(HlomlType::Unit),
        )
    }

    /// Emits `hloml.float_array_len` reading the `wosize` double count of a statically typed float array.
    ///
    /// # Arguments
    /// * `array` - Statically typed float array [`SsaVal`].
    ///
    /// # Returns
    /// `!hloml.int` length [`SsaVal`].
    pub fn float_array_len(&mut self, array: SsaVal) -> SsaVal {
        self.fb.emit_op1(
            "hloml.float_array_len",
            &[array],
            Vec::new(),
            MlirType::Hloml(HlomlType::Int),
        )
    }

    /// Emits `hloml.stack_construct_tuple` allocating a non-escaping tuple on the current stack frame.
    ///
    /// # Arguments
    /// * `items` - Ordered tuple element [`SsaVal`]s.
    ///
    /// # Returns
    /// `!hloml.tuple` [`SsaVal`].
    pub fn stack_construct_tuple(&mut self, items: &[SsaVal]) -> SsaVal {
        let args = self.homogenize_variadic(items);
        self.fb.emit_op1(
            "hloml.stack_construct_tuple",
            &args,
            Vec::new(),
            MlirType::Hloml(HlomlType::Tuple),
        )
    }

    /// Emits `hloml.stack_construct_adt` allocating a non-escaping ADT block on the current stack frame.
    ///
    /// # Arguments
    /// * `tag` - `!hloml.int` constructor tag discriminant.
    /// * `fields` - Ordered payload field [`SsaVal`]s.
    ///
    /// # Returns
    /// `!hloml.adt` [`SsaVal`].
    pub fn stack_construct_adt(&mut self, tag: SsaVal, fields: &[SsaVal]) -> SsaVal {
        let t = self.coerce_to(tag, MlirType::Hloml(HlomlType::Int));
        let mut ops = Vec::with_capacity(fields.len().saturating_add(1));
        ops.push(t);
        ops.extend(self.homogenize_variadic(fields));
        self.fb.emit_op1(
            "hloml.stack_construct_adt",
            &ops,
            Vec::new(),
            MlirType::Hloml(HlomlType::Adt),
        )
    }

    /// Emits `hloml.make_closure` binding `@callee` with `arity` and captured environment `captures`.
    ///
    /// # Arguments
    /// * `callee` - Lifted function symbol name without `@`.
    /// * `arity` - Positive parameter arity.
    /// * `captures` - Captured free-variable [`SsaVal`]s.
    ///
    /// # Returns
    /// `!hloml.closure` [`SsaVal`].
    pub fn make_closure(&mut self, callee: &str, arity: i64, captures: &[SsaVal]) -> SsaVal {
        let env = self.homogenize_variadic(captures);
        self.fb.emit_op1(
            "hloml.make_closure",
            &env,
            vec![
                (String::from("callee"), MlirAttr::SymRef(callee.to_owned())),
                (String::from("arity"), MlirAttr::I64(arity)),
            ],
            MlirType::Hloml(HlomlType::Closure),
        )
    }

    /// Emits `hloml.make_rec_closures` allocating a mutually recursive closure group sharing `captures`.
    ///
    /// # Arguments
    /// * `callees` - Lifted function symbol names for each recursive binding.
    /// * `captures` - Shared captured free-variable [`SsaVal`]s.
    ///
    /// # Returns
    /// One `!hloml.closure` [`SsaVal`] per entry in `callees`.
    pub fn make_rec_closures(&mut self, callees: &[String], captures: &[SsaVal]) -> Vec<SsaVal> {
        let env = self.homogenize_variadic(captures);
        let res_tys = vec![MlirType::Hloml(HlomlType::Closure); callees.len()];
        let joined = callees.join(",");
        self.fb.emit_op_multi(
            "hloml.make_rec_closures",
            &env,
            vec![(String::from("callees"), MlirAttr::Str(joined))],
            &res_tys,
        )
    }

    /// Emits `hloml.apply` applying `callee` to `args` (partial, exact, or over-application).
    ///
    /// # Arguments
    /// * `callee` - Closure [`SsaVal`] (coerced to `!hloml.closure` if uniform).
    /// * `args` - Call-site argument [`SsaVal`]s.
    /// * `res_ty` - Result [`MlirType`].
    ///
    /// # Returns
    /// Application result [`SsaVal`].
    pub fn apply(&mut self, callee: SsaVal, args: &[SsaVal], res_ty: MlirType) -> SsaVal {
        let cl = self.coerce_to(callee, MlirType::Hloml(HlomlType::Closure));
        let mut ops = Vec::with_capacity(args.len().saturating_add(1));
        ops.push(cl);
        ops.extend(self.homogenize_variadic(args));
        self.fb.emit_op1("hloml.apply", &ops, Vec::new(), res_ty)
    }

    /// Emits `hloml.pack_module` packing dynamic structure/functor slots into `!hloml.module`.
    ///
    /// # Arguments
    /// * `components` - Dynamic runtime slot [`SsaVal`]s.
    ///
    /// # Returns
    /// `!hloml.module` [`SsaVal`].
    pub fn pack_module(&mut self, components: &[SsaVal]) -> SsaVal {
        let ops = self.homogenize_variadic(components);
        self.fb.emit_op1(
            "hloml.pack_module",
            &ops,
            Vec::new(),
            MlirType::Hloml(HlomlType::Module),
        )
    }

    /// Emits `hloml.unpack_module` projecting dynamic slot `slot` from `mod_val`.
    ///
    /// # Arguments
    /// * `mod_val` - Module [`SsaVal`].
    /// * `slot` - `!hloml.int` 0-based slot index.
    /// * `res_ty` - Projected component [`MlirType`].
    ///
    /// # Returns
    /// Projected component [`SsaVal`].
    pub fn unpack_module(&mut self, mod_val: SsaVal, slot: SsaVal, res_ty: MlirType) -> SsaVal {
        let m = self.coerce_to(mod_val, MlirType::Hloml(HlomlType::Module));
        let s = self.coerce_to(slot, MlirType::Hloml(HlomlType::Int));
        self.fb
            .emit_op1("hloml.unpack_module", &[m, s], Vec::new(), res_ty)
    }

    /// Emits `hloml.apply_functor` applying `functor_val` to `arg_mod`.
    ///
    /// # Arguments
    /// * `functor_val` - Functor `!hloml.module`.
    /// * `arg_mod` - Argument `!hloml.module`.
    ///
    /// # Returns
    /// Result `!hloml.module` [`SsaVal`].
    pub fn apply_functor(&mut self, functor_val: SsaVal, arg_mod: SsaVal) -> SsaVal {
        let f = self.coerce_to(functor_val, MlirType::Hloml(HlomlType::Module));
        let a = self.coerce_to(arg_mod, MlirType::Hloml(HlomlType::Module));
        self.fb.emit_op1(
            "hloml.apply_functor",
            &[f, a],
            Vec::new(),
            MlirType::Hloml(HlomlType::Module),
        )
    }

    /// Emits `hloml.make_object` allocating an OCaml object from method closures and ivar values.
    ///
    /// # Arguments
    /// * `class_label` - Diagnostic/dispatch class or immediate-object label.
    /// * `fields` - Method closure and instance variable [`SsaVal`]s.
    ///
    /// # Returns
    /// `!hloml.object` [`SsaVal`].
    pub fn make_object(&mut self, class_label: &str, fields: &[SsaVal]) -> SsaVal {
        let ops = self.homogenize_variadic(fields);
        self.fb.emit_op1(
            "hloml.make_object",
            &ops,
            vec![(String::from("class"), MlirAttr::Str(class_label.to_owned()))],
            MlirType::Hloml(HlomlType::Object),
        )
    }

    /// Emits `hloml.make_object` backed by a shared static read-only method dispatch table `@<vtable_sym>`.
    ///
    /// Allocates **only** the `Object_tag (248)` instance block (`[vtable_ptr, oid, payload_fields...]`)
    /// with zero per-instance method closure or vtable tuple allocations.
    ///
    /// # Arguments
    /// * `class_label` - Class or immediate-object label.
    /// * `vtable_sym` - Static global symbol (`"__olang_vtable_<Unit>_<Class>"`).
    /// * `sorted_methods` - Method entries `(code_sym, tag_hash_31, arity)` sorted ascending by `tag_hash_31`.
    /// * `payload_fields` - Instance variable and hidden lexical capture [`SsaVal`]s (`Field(obj, 2..)`).
    ///
    /// # Returns
    /// `!hloml.object` [`SsaVal`].
    pub fn make_object_with_vtable(
        &mut self,
        class_label: &str,
        vtable_sym: &str,
        sorted_methods: &[(String, i64, i64)],
        payload_fields: &[SsaVal],
    ) -> SsaVal {
        let ops = self.homogenize_variadic(payload_fields);
        let callees_csv = sorted_methods
            .iter()
            .map(|(s, _, _)| s.as_str())
            .collect::<Vec<_>>()
            .join(",");
        let hashes: Vec<i64> = sorted_methods.iter().map(|(_, h, _)| *h).collect();
        let arities: Vec<i64> = sorted_methods.iter().map(|(_, _, a)| *a).collect();
        self.fb.emit_op1(
            "hloml.make_object",
            &ops,
            vec![
                (String::from("class"), MlirAttr::Str(class_label.to_owned())),
                (
                    String::from("vtable_sym"),
                    MlirAttr::Str(vtable_sym.to_owned()),
                ),
                (String::from("callees"), MlirAttr::Str(callees_csv)),
                (
                    String::from("vtable_hashes"),
                    MlirAttr::DenseI64Array(hashes),
                ),
                (
                    String::from("vtable_arities"),
                    MlirAttr::DenseI64Array(arities),
                ),
            ],
            MlirType::Hloml(HlomlType::Object),
        )
    }

    /// Emits `hloml.method_lookup` resolving a public method closure by 31-bit tag hash.
    ///
    /// # Arguments
    /// * `receiver` - Object [`SsaVal`].
    /// * `method_tag` - `!hloml.int` 31-bit method name hash.
    ///
    /// # Returns
    /// `!hloml.closure` [`SsaVal`].
    pub fn method_lookup(&mut self, receiver: SsaVal, method_tag: SsaVal) -> SsaVal {
        let obj = self.coerce_to(receiver, MlirType::Hloml(HlomlType::Object));
        let tag = self.coerce_to(method_tag, MlirType::Hloml(HlomlType::Int));
        self.fb.emit_op1(
            "hloml.method_lookup",
            &[obj, tag],
            Vec::new(),
            MlirType::Hloml(HlomlType::Closure),
        )
    }

    /// Emits `hloml.send_method` invoking public method `method_tag` on `receiver`.
    ///
    /// # Arguments
    /// * `receiver` - Object [`SsaVal`].
    /// * `method_tag` - `!hloml.int` 31-bit method name hash.
    /// * `args` - Additional argument [`SsaVal`]s.
    /// * `res_ty` - Return [`MlirType`].
    ///
    /// # Returns
    /// Method return [`SsaVal`].
    pub fn send_method(
        &mut self,
        receiver: SsaVal,
        method_tag: SsaVal,
        args: &[SsaVal],
        res_ty: MlirType,
    ) -> SsaVal {
        let obj = self.coerce_to(receiver, MlirType::Hloml(HlomlType::Object));
        let tag = self.coerce_to(method_tag, MlirType::Hloml(HlomlType::Int));
        let mut ops = Vec::with_capacity(args.len().saturating_add(2));
        ops.push(obj);
        ops.push(tag);
        ops.extend(self.homogenize_variadic(args));
        self.fb
            .emit_op1("hloml.send_method", &ops, Vec::new(), res_ty)
    }

    /// Emits `hloml.clone_object` shallow-copying `source` for `{< ... >}` functional updates.
    ///
    /// # Arguments
    /// * `source` - Object [`SsaVal`].
    ///
    /// # Returns
    /// Cloned `!hloml.object` [`SsaVal`].
    pub fn clone_object(&mut self, source: SsaVal) -> SsaVal {
        let obj = self.coerce_to(source, MlirType::Hloml(HlomlType::Object));
        self.fb.emit_op1(
            "hloml.clone_object",
            &[obj],
            Vec::new(),
            MlirType::Hloml(HlomlType::Object),
        )
    }

    /// Emits `hloml.make_exn` constructing an extensible exception packet.
    ///
    /// # Arguments
    /// * `exn_tag` - Exception constructor identity label.
    /// * `parts` - Exception payload [`SsaVal`]s.
    ///
    /// # Returns
    /// `!hloml.adt` exception packet [`SsaVal`].
    pub fn make_exn(&mut self, exn_tag: &str, parts: &[SsaVal]) -> SsaVal {
        let ops = self.homogenize_variadic(parts);
        self.fb.emit_op1(
            "hloml.make_exn",
            &ops,
            vec![(String::from("exn"), MlirAttr::Str(exn_tag.to_owned()))],
            MlirType::Hloml(HlomlType::Adt),
        )
    }

    /// Emits `hloml.raise` raising `exn_val` and producing a typed unreachable SSA value `res_ty`.
    ///
    /// # Arguments
    /// * `exn_val` - Exception value.
    /// * `res_ty` - Expected result [`MlirType`] at the raise site.
    ///
    /// # Returns
    /// Typed [`SsaVal`] of `res_ty`.
    pub fn raise(&mut self, exn_val: SsaVal, res_ty: MlirType) -> SsaVal {
        self.fb
            .emit_op1("hloml.raise", &[exn_val], Vec::new(), res_ty)
    }

    /// Emits `hloml.direct_call` invoking cross-module uncurried symbol `@callee` directly.
    ///
    /// # Arguments
    /// * `callee` - Uncurried target function symbol (`Unit__fn`).
    /// * `args` - Positional argument [`SsaVal`]s matching `@callee`'s exact arity.
    /// * `res_ty` - Expected result [`MlirType`].
    ///
    /// # Returns
    /// Result [`SsaVal`] of `res_ty`.
    pub fn direct_call(&mut self, callee: &str, args: &[SsaVal], res_ty: MlirType) -> SsaVal {
        self.fb.emit_op1(
            "hloml.direct_call",
            args,
            vec![(String::from("callee"), MlirAttr::SymRef(callee.to_owned()))],
            res_ty,
        )
    }

    /// Emits `hloml.direct_call` targeting an unboxed `@<Unit>__<fn>$unboxed` worker with explicit `unboxed_abi`.
    ///
    /// # Arguments
    /// * `callee` - Public `$unboxed` worker symbol name.
    /// * `args` - Positional argument [`SsaVal`]s.
    /// * `res_ty` - Expected result [`MlirType`].
    /// * `unboxed_abi` - Compact `"p0,p1->ret"` scalar ABI descriptor.
    ///
    /// # Returns
    /// Result [`SsaVal`] of `res_ty`.
    pub fn direct_call_with_unboxed_abi(
        &mut self,
        callee: &str,
        args: &[SsaVal],
        res_ty: MlirType,
        unboxed_abi: &str,
    ) -> SsaVal {
        self.fb.emit_op1(
            "hloml.direct_call",
            args,
            vec![
                (String::from("callee"), MlirAttr::SymRef(callee.to_owned())),
                (
                    String::from("unboxed_abi"),
                    MlirAttr::Str(unboxed_abi.to_owned()),
                ),
            ],
            res_ty,
        )
    }

    /// Emits `hloml.make_lazy` wrapping `thunk` into `!hloml.lazy`.
    ///
    /// # Arguments
    /// * `thunk` - Unit-to-value `!hloml.closure`.
    ///
    /// # Returns
    /// `!hloml.lazy` [`SsaVal`].
    pub fn make_lazy(&mut self, thunk: SsaVal) -> SsaVal {
        let cl = self.coerce_to(thunk, MlirType::Hloml(HlomlType::Closure));
        self.fb.emit_op1(
            "hloml.make_lazy",
            &[cl],
            Vec::new(),
            MlirType::Hloml(HlomlType::Lazy),
        )
    }

    /// Emits `hloml.force_lazy` forcing `lazy_val` (`lazy pat` or `Lazy.force`).
    ///
    /// # Arguments
    /// * `lazy_val` - `!hloml.lazy` [`SsaVal`].
    /// * `res_ty` - Forced payload [`MlirType`].
    ///
    /// # Returns
    /// Forced [`SsaVal`].
    pub fn force_lazy(&mut self, lazy_val: SsaVal, res_ty: MlirType) -> SsaVal {
        let lz = self.coerce_to(lazy_val, MlirType::Hloml(HlomlType::Lazy));
        self.fb
            .emit_op1("hloml.force_lazy", &[lz], Vec::new(), res_ty)
    }

    /// Emits `hloml.effect_new` instantiating an extensible `'a Effect.t` descriptor.
    ///
    /// # Arguments
    /// * `eff_tag` - Effect constructor identity label.
    /// * `payload` - Effect argument [`SsaVal`]s.
    ///
    /// # Returns
    /// `!hloml.effect` [`SsaVal`].
    pub fn effect_new(&mut self, eff_tag: &str, payload: &[SsaVal]) -> SsaVal {
        let ops = self.homogenize_variadic(payload);
        self.fb.emit_op1(
            "hloml.effect_new",
            &ops,
            vec![(String::from("effect"), MlirAttr::Str(eff_tag.to_owned()))],
            MlirType::Hloml(HlomlType::Effect),
        )
    }

    /// Emits `hloml.perform` performing `effect_op`.
    ///
    /// # Arguments
    /// * `effect_op` - `!hloml.effect` [`SsaVal`].
    /// * `res_ty` - Resumed value [`MlirType`].
    ///
    /// # Returns
    /// Resumed [`SsaVal`].
    pub fn perform(&mut self, effect_op: SsaVal, res_ty: MlirType) -> SsaVal {
        let eff = self.coerce_to(effect_op, MlirType::Hloml(HlomlType::Effect));
        self.fb
            .emit_op1("hloml.perform", &[eff], Vec::new(), res_ty)
    }

    /// Emits `hloml.match_with_deep` (`Effect.Deep.match_with` and OCaml 5.3 `match ... with effect ...`).
    ///
    /// # Arguments
    /// * `body` - Body `!hloml.closure`.
    /// * `body_arg` - Argument passed to `body`.
    /// * `ret_handler` - Value return `!hloml.closure`.
    /// * `exn_handler` - Exception `!hloml.closure`.
    /// * `eff_handler` - Effect `!hloml.closure`.
    /// * `res_ty` - Handler result [`MlirType`].
    ///
    /// # Returns
    /// Handler result [`SsaVal`].
    pub fn match_with_deep(
        &mut self,
        body: SsaVal,
        body_arg: SsaVal,
        ret_handler: SsaVal,
        exn_handler: SsaVal,
        eff_handler: SsaVal,
        res_ty: MlirType,
    ) -> SsaVal {
        let b = self.coerce_to(body, MlirType::Hloml(HlomlType::Closure));
        let rh = self.coerce_to(ret_handler, MlirType::Hloml(HlomlType::Closure));
        let xh = self.coerce_to(exn_handler, MlirType::Hloml(HlomlType::Closure));
        let eh = self.coerce_to(eff_handler, MlirType::Hloml(HlomlType::Closure));
        self.fb.emit_op1(
            "hloml.match_with_deep",
            &[b, body_arg, rh, xh, eh],
            Vec::new(),
            res_ty,
        )
    }

    /// Emits `hloml.fiber_shallow` (`Effect.Shallow.fiber`).
    ///
    /// # Arguments
    /// * `body` - Fiber body `!hloml.closure`.
    ///
    /// # Returns
    /// `!hloml.cont_shallow` [`SsaVal`].
    pub fn fiber_shallow(&mut self, body: SsaVal) -> SsaVal {
        let b = self.coerce_to(body, MlirType::Hloml(HlomlType::Closure));
        self.fb.emit_op1(
            "hloml.fiber_shallow",
            &[b],
            Vec::new(),
            MlirType::Hloml(HlomlType::ContShallow),
        )
    }

    /// Emits `hloml.continue_deep` (`Effect.Deep.continue`).
    ///
    /// # Arguments
    /// * `cont` - `!hloml.cont_deep` continuation.
    /// * `resume_val` - Value delivered to the suspended `perform`.
    /// * `res_ty` - Handler return [`MlirType`].
    ///
    /// # Returns
    /// Result [`SsaVal`].
    pub fn continue_deep(&mut self, cont: SsaVal, resume_val: SsaVal, res_ty: MlirType) -> SsaVal {
        let k = self.coerce_to(cont, MlirType::Hloml(HlomlType::ContDeep));
        self.fb
            .emit_op1("hloml.continue_deep", &[k, resume_val], Vec::new(), res_ty)
    }

    /// Emits `hloml.discontinue_deep` (`Effect.Deep.discontinue`).
    ///
    /// # Arguments
    /// * `cont` - `!hloml.cont_deep` continuation.
    /// * `exn_val` - Exception raised inside the suspended fiber.
    /// * `res_ty` - Handler return [`MlirType`].
    ///
    /// # Returns
    /// Result [`SsaVal`].
    pub fn discontinue_deep(&mut self, cont: SsaVal, exn_val: SsaVal, res_ty: MlirType) -> SsaVal {
        let k = self.coerce_to(cont, MlirType::Hloml(HlomlType::ContDeep));
        self.fb
            .emit_op1("hloml.discontinue_deep", &[k, exn_val], Vec::new(), res_ty)
    }

    /// Emits `hloml.continue_with_shallow` (`Effect.Shallow.continue_with`).
    ///
    /// # Arguments
    /// * `cont` - `!hloml.cont_shallow` continuation.
    /// * `resume_val` - Resumed value.
    /// * `ret_handler` - Return `!hloml.closure`.
    /// * `exn_handler` - Exception `!hloml.closure`.
    /// * `eff_handler` - Effect `!hloml.closure`.
    /// * `res_ty` - Result [`MlirType`].
    ///
    /// # Returns
    /// Result [`SsaVal`].
    pub fn continue_with_shallow(
        &mut self,
        cont: SsaVal,
        resume_val: SsaVal,
        ret_handler: SsaVal,
        exn_handler: SsaVal,
        eff_handler: SsaVal,
        res_ty: MlirType,
    ) -> SsaVal {
        let k = self.coerce_to(cont, MlirType::Hloml(HlomlType::ContShallow));
        let rh = self.coerce_to(ret_handler, MlirType::Hloml(HlomlType::Closure));
        let xh = self.coerce_to(exn_handler, MlirType::Hloml(HlomlType::Closure));
        let eh = self.coerce_to(eff_handler, MlirType::Hloml(HlomlType::Closure));
        self.fb.emit_op1(
            "hloml.continue_with_shallow",
            &[k, resume_val, rh, xh, eh],
            Vec::new(),
            res_ty,
        )
    }

    /// Emits `hloml.domain_spawn` (`Domain.spawn`).
    ///
    /// # Arguments
    /// * `entry` - Domain entry `!hloml.closure`.
    ///
    /// # Returns
    /// `!hloml.domain` [`SsaVal`].
    pub fn domain_spawn(&mut self, entry: SsaVal) -> SsaVal {
        let cl = self.coerce_to(entry, MlirType::Hloml(HlomlType::Closure));
        self.fb.emit_op1(
            "hloml.domain_spawn",
            &[cl],
            Vec::new(),
            MlirType::Hloml(HlomlType::Domain),
        )
    }

    /// Emits `hloml.domain_join` (`Domain.join`).
    ///
    /// # Arguments
    /// * `handle` - `!hloml.domain` handle.
    /// * `res_ty` - Joined return [`MlirType`].
    ///
    /// # Returns
    /// Joined [`SsaVal`].
    pub fn domain_join(&mut self, handle: SsaVal, res_ty: MlirType) -> SsaVal {
        let dom = self.coerce_to(handle, MlirType::Hloml(HlomlType::Domain));
        self.fb
            .emit_op1("hloml.domain_join", &[dom], Vec::new(), res_ty)
    }

    /// Emits `hloml.atomic_make` (`Atomic.make`).
    ///
    /// # Arguments
    /// * `initial` - Initial cell value.
    ///
    /// # Returns
    /// `!hloml.atomic` [`SsaVal`].
    pub fn atomic_make(&mut self, initial: SsaVal) -> SsaVal {
        self.fb.emit_op1(
            "hloml.atomic_make",
            &[initial],
            Vec::new(),
            MlirType::Hloml(HlomlType::Atomic),
        )
    }

    /// Emits `hloml.atomic_get` (`Atomic.get`).
    ///
    /// # Arguments
    /// * `cell` - `!hloml.atomic` cell.
    /// * `res_ty` - Loaded value [`MlirType`].
    ///
    /// # Returns
    /// Loaded [`SsaVal`].
    pub fn atomic_get(&mut self, cell: SsaVal, res_ty: MlirType) -> SsaVal {
        let c = self.coerce_to(cell, MlirType::Hloml(HlomlType::Atomic));
        self.fb
            .emit_op1("hloml.atomic_get", &[c], Vec::new(), res_ty)
    }

    /// Emits `hloml.atomic_set` (`Atomic.set`).
    ///
    /// # Arguments
    /// * `cell` - `!hloml.atomic` cell.
    /// * `value` - Value to store.
    ///
    /// # Returns
    /// `!hloml.unit` [`SsaVal`].
    pub fn atomic_set(&mut self, cell: SsaVal, value: SsaVal) -> SsaVal {
        let c = self.coerce_to(cell, MlirType::Hloml(HlomlType::Atomic));
        self.fb.emit_op1(
            "hloml.atomic_set",
            &[c, value],
            Vec::new(),
            MlirType::Hloml(HlomlType::Unit),
        )
    }

    /// Emits `hloml.atomic_exchange` (`Atomic.exchange`).
    ///
    /// # Arguments
    /// * `cell` - `!hloml.atomic` cell.
    /// * `new_val` - Replacement value.
    /// * `res_ty` - Previous value [`MlirType`].
    ///
    /// # Returns
    /// Previous [`SsaVal`].
    pub fn atomic_exchange(&mut self, cell: SsaVal, new_val: SsaVal, res_ty: MlirType) -> SsaVal {
        let c = self.coerce_to(cell, MlirType::Hloml(HlomlType::Atomic));
        self.fb
            .emit_op1("hloml.atomic_exchange", &[c, new_val], Vec::new(), res_ty)
    }

    /// Emits `hloml.atomic_cas` (`Atomic.compare_and_set`).
    ///
    /// # Arguments
    /// * `cell` - `!hloml.atomic` cell.
    /// * `expected` - Expected current value.
    /// * `desired` - Desired new value.
    ///
    /// # Returns
    /// `!hloml.bool` [`SsaVal`].
    pub fn atomic_cas(&mut self, cell: SsaVal, expected: SsaVal, desired: SsaVal) -> SsaVal {
        let c = self.coerce_to(cell, MlirType::Hloml(HlomlType::Atomic));
        self.fb.emit_op1(
            "hloml.atomic_cas",
            &[c, expected, desired],
            Vec::new(),
            MlirType::Hloml(HlomlType::Bool),
        )
    }

    /// Emits `hloml.atomic_fetch_add` (`Atomic.fetch_and_add`).
    ///
    /// # Arguments
    /// * `cell` - `!hloml.atomic` cell.
    /// * `delta` - `!hloml.int` increment.
    ///
    /// # Returns
    /// Previous `!hloml.int` [`SsaVal`].
    pub fn atomic_fetch_add(&mut self, cell: SsaVal, delta: SsaVal) -> SsaVal {
        let c = self.coerce_to(cell, MlirType::Hloml(HlomlType::Atomic));
        let d = self.coerce_to(delta, MlirType::Hloml(HlomlType::Int));
        self.fb.emit_op1(
            "hloml.atomic_fetch_add",
            &[c, d],
            Vec::new(),
            MlirType::Hloml(HlomlType::Int),
        )
    }

    /// Emits `hloml.atomic_field_loc` (`[%atomic.loc r.f]`, OCaml 5.4+).
    ///
    /// # Arguments
    /// * `record` - Record [`SsaVal`].
    /// * `field_index` - `!hloml.int` 0-based `[@atomic]` field index.
    ///
    /// # Returns
    /// `!hloml.atomic_loc` [`SsaVal`].
    pub fn atomic_field_loc(&mut self, record: SsaVal, field_index: SsaVal) -> SsaVal {
        let r = self.coerce_to(record, MlirType::Hloml(HlomlType::Record));
        let idx = self.coerce_to(field_index, MlirType::Hloml(HlomlType::Int));
        self.fb.emit_op1(
            "hloml.atomic_field_loc",
            &[r, idx],
            Vec::new(),
            MlirType::Hloml(HlomlType::AtomicLoc),
        )
    }

    /// Emits `hloml.atomic_loc_get` (`Atomic.Loc.get`).
    ///
    /// # Arguments
    /// * `loc` - `!hloml.atomic_loc` interior location.
    /// * `res_ty` - Loaded value [`MlirType`].
    ///
    /// # Returns
    /// Loaded [`SsaVal`].
    pub fn atomic_loc_get(&mut self, loc: SsaVal, res_ty: MlirType) -> SsaVal {
        let l = self.coerce_to(loc, MlirType::Hloml(HlomlType::AtomicLoc));
        self.fb
            .emit_op1("hloml.atomic_loc_get", &[l], Vec::new(), res_ty)
    }

    /// Emits `hloml.atomic_loc_set` (`Atomic.Loc.set`).
    ///
    /// # Arguments
    /// * `loc` - `!hloml.atomic_loc` interior location.
    /// * `value` - Value to store.
    ///
    /// # Returns
    /// `!hloml.unit` [`SsaVal`].
    pub fn atomic_loc_set(&mut self, loc: SsaVal, value: SsaVal) -> SsaVal {
        let l = self.coerce_to(loc, MlirType::Hloml(HlomlType::AtomicLoc));
        self.fb.emit_op1(
            "hloml.atomic_loc_set",
            &[l, value],
            Vec::new(),
            MlirType::Hloml(HlomlType::Unit),
        )
    }

    /// Emits `hloml.atomic_loc_exchange` (`Atomic.Loc.exchange`).
    ///
    /// # Arguments
    /// * `loc` - `!hloml.atomic_loc` interior location.
    /// * `new_val` - Replacement value.
    /// * `res_ty` - Previous value [`MlirType`].
    ///
    /// # Returns
    /// Previous [`SsaVal`].
    pub fn atomic_loc_exchange(
        &mut self,
        loc: SsaVal,
        new_val: SsaVal,
        res_ty: MlirType,
    ) -> SsaVal {
        let l = self.coerce_to(loc, MlirType::Hloml(HlomlType::AtomicLoc));
        self.fb.emit_op1(
            "hloml.atomic_loc_exchange",
            &[l, new_val],
            Vec::new(),
            res_ty,
        )
    }

    /// Emits `hloml.atomic_loc_cas` (`Atomic.Loc.compare_and_set`).
    ///
    /// # Arguments
    /// * `loc` - `!hloml.atomic_loc` interior location.
    /// * `expected` - Expected current value.
    /// * `desired` - Desired replacement value.
    ///
    /// # Returns
    /// `!hloml.bool` [`SsaVal`].
    pub fn atomic_loc_cas(&mut self, loc: SsaVal, expected: SsaVal, desired: SsaVal) -> SsaVal {
        let l = self.coerce_to(loc, MlirType::Hloml(HlomlType::AtomicLoc));
        self.fb.emit_op1(
            "hloml.atomic_loc_cas",
            &[l, expected, desired],
            Vec::new(),
            MlirType::Hloml(HlomlType::Bool),
        )
    }

    /// Emits `hloml.atomic_loc_faa` (`Atomic.Loc.fetch_and_add`).
    ///
    /// # Arguments
    /// * `loc` - `!hloml.atomic_loc` interior location.
    /// * `delta` - `!hloml.int` increment.
    ///
    /// # Returns
    /// Previous `!hloml.int` [`SsaVal`].
    pub fn atomic_loc_faa(&mut self, loc: SsaVal, delta: SsaVal) -> SsaVal {
        let l = self.coerce_to(loc, MlirType::Hloml(HlomlType::AtomicLoc));
        let d = self.coerce_to(delta, MlirType::Hloml(HlomlType::Int));
        self.fb.emit_op1(
            "hloml.atomic_loc_faa",
            &[l, d],
            Vec::new(),
            MlirType::Hloml(HlomlType::Int),
        )
    }

    /// Emits `hloml.dls_get` (`Domain.DLS.get`).
    ///
    /// # Arguments
    /// * `key` - `!hloml.dls_key`.
    /// * `res_ty` - Value [`MlirType`].
    ///
    /// # Returns
    /// Current domain's slot [`SsaVal`].
    pub fn dls_get(&mut self, key: SsaVal, res_ty: MlirType) -> SsaVal {
        let k = self.coerce_to(key, MlirType::Hloml(HlomlType::DlsKey));
        self.fb.emit_op1("hloml.dls_get", &[k], Vec::new(), res_ty)
    }

    /// Emits `hloml.dls_set` (`Domain.DLS.set`).
    ///
    /// # Arguments
    /// * `key` - `!hloml.dls_key`.
    /// * `value` - Value to store.
    ///
    /// # Returns
    /// `!hloml.unit` [`SsaVal`].
    pub fn dls_set(&mut self, key: SsaVal, value: SsaVal) -> SsaVal {
        let k = self.coerce_to(key, MlirType::Hloml(HlomlType::DlsKey));
        self.fb.emit_op1(
            "hloml.dls_set",
            &[k, value],
            Vec::new(),
            MlirType::Hloml(HlomlType::Unit),
        )
    }

    /// Emits `hloml.switch_int` mapping an immediate `!hloml.int`/`!hloml.bool`/`!hloml.char` against `cases`.
    ///
    /// # Arguments
    /// * `scrutinee` - Immediate scalar (`Int`, `Bool`, or `Char`; coerced to `Int` otherwise).
    /// * `cases` - Case discriminant array stored on `{cases = array<i64: ...>}`.
    ///
    /// # Returns
    /// `i64` case-index [`SsaVal`].
    pub fn switch_int(&mut self, scrutinee: SsaVal, cases: &[i64]) -> SsaVal {
        let imm = if scrutinee.ty == MlirType::Hloml(HlomlType::Int)
            || scrutinee.ty == MlirType::Hloml(HlomlType::Bool)
            || scrutinee.ty == MlirType::Hloml(HlomlType::Char)
        {
            scrutinee
        } else {
            self.coerce_to(scrutinee, MlirType::Hloml(HlomlType::Int))
        };
        self.fb.emit_op1(
            "hloml.switch_int",
            &[imm],
            vec![(
                String::from("cases"),
                MlirAttr::DenseI64Array(cases.to_vec()),
            )],
            MlirType::Builtin(BuiltinScalarType::I64),
        )
    }

    /// Emits `hloml.try_region` evaluating `body` under `handler` (`try ... with`).
    ///
    /// # Arguments
    /// * `body` - Protected body `!hloml.closure`.
    /// * `handler` - Exception handler `!hloml.closure`.
    /// * `res_ty` - Result [`MlirType`].
    ///
    /// # Returns
    /// Result [`SsaVal`].
    pub fn try_region(&mut self, body: SsaVal, handler: SsaVal, res_ty: MlirType) -> SsaVal {
        let b = self.coerce_to(body, MlirType::Hloml(HlomlType::Closure));
        let h = self.coerce_to(handler, MlirType::Hloml(HlomlType::Closure));
        self.fb
            .emit_op1("hloml.try_region", &[b, h], Vec::new(), res_ty)
    }

    /// Emits `hloml.push_try_trap` installing a zero-allocation inline CFG exception trap frame.
    ///
    /// # Returns
    /// `i64` trap token [`SsaVal`].
    pub fn push_try_trap(&mut self) -> SsaVal {
        self.fb.emit_op1(
            "hloml.push_try_trap",
            &[],
            Vec::new(),
            MlirType::Builtin(BuiltinScalarType::I64),
        )
    }

    /// Emits `hloml.try_trap_caught` testing whether `trap_token` resumed via exception unwind.
    ///
    /// # Arguments
    /// * `trap_token` - `i64` token returned by [`Self::push_try_trap`].
    ///
    /// # Returns
    /// `i1` [`SsaVal`] (`true` when unwinding into the handler block, `false` on normal entry).
    pub fn try_trap_caught(&mut self, trap_token: SsaVal) -> SsaVal {
        self.fb.emit_op1(
            "hloml.try_trap_caught",
            &[trap_token],
            Vec::new(),
            MlirType::Builtin(BuiltinScalarType::I1),
        )
    }

    /// Emits `hloml.pop_try_trap` unlinking `trap_token` on normal non-throwing control-flow exit.
    ///
    /// # Arguments
    /// * `trap_token` - `i64` token returned by [`Self::push_try_trap`].
    pub fn pop_try_trap(&mut self, trap_token: SsaVal) {
        self.fb
            .emit_op0("hloml.pop_try_trap", &[trap_token], Vec::new());
    }

    /// Emits `hloml.caught_exn` reading the caught OCaml exception packet at handler entry.
    ///
    /// # Returns
    /// Caught `!hloml.adt` exception [`SsaVal`].
    pub fn caught_exn(&mut self) -> SsaVal {
        self.fb.emit_op1(
            "hloml.caught_exn",
            &[],
            Vec::new(),
            MlirType::Hloml(HlomlType::Adt),
        )
    }

    /// Emits `hloml.external_call` invoking a C FFI `external` primitive.
    ///
    /// # Arguments
    /// * `primitive` - Native C symbol name.
    /// * `noalloc` - [`AttrFlag::Enabled`] when `[@@noalloc]` is attached.
    /// * `args` - Call arguments.
    /// * `res_ty` - Return [`MlirType`].
    ///
    /// # Returns
    /// FFI return [`SsaVal`].
    pub fn external_call(
        &mut self,
        primitive: &str,
        noalloc: AttrFlag,
        args: &[SsaVal],
        res_ty: MlirType,
    ) -> SsaVal {
        let ops = self.homogenize_variadic(args);
        self.fb.emit_op1(
            "hloml.external_call",
            &ops,
            vec![
                (
                    String::from("primitive"),
                    MlirAttr::Str(primitive.to_owned()),
                ),
                (String::from("noalloc"), MlirAttr::Flag(noalloc)),
            ],
            res_ty,
        )
    }
}

/// Strongly typed Low-Level OCaml 5 runtime/GC (`oml`) dialect operation builder.
#[derive(Debug)]
pub struct OmlBuilder<'a> {
    /// Underlying [`FunctionBuilder`].
    fb: &'a mut FunctionBuilder,
}

/// Alias for [`OmlBuilder`] matching `OmlOpBuilder` naming in Wave `00`/`02` specifications.
pub type OmlOpBuilder<'a> = OmlBuilder<'a>;

impl OmlBuilder<'_> {
    /// Emits `oml.tag_int` (`(x << 1) | 1`).
    ///
    /// # Arguments
    /// * `untagged` - Untagged `i64` [`SsaVal`].
    ///
    /// # Returns
    /// `!oml.value` [`SsaVal`].
    pub fn tag_int(&mut self, untagged: SsaVal) -> SsaVal {
        self.fb.emit_op1(
            "oml.tag_int",
            &[untagged],
            Vec::new(),
            MlirType::Oml(OmlType::Value),
        )
    }

    /// Emits `oml.untag_int` (`x >> 1`).
    ///
    /// # Arguments
    /// * `tagged` - `!oml.value` immediate.
    ///
    /// # Returns
    /// Untagged `i64` [`SsaVal`].
    pub fn untag_int(&mut self, tagged: SsaVal) -> SsaVal {
        self.fb.emit_op1(
            "oml.untag_int",
            &[tagged],
            Vec::new(),
            MlirType::Builtin(BuiltinScalarType::I64),
        )
    }

    /// Emits `oml.is_immediate` testing `(val & 1) != 0`.
    ///
    /// # Arguments
    /// * `val` - `!oml.value` operand.
    ///
    /// # Returns
    /// `i1` [`SsaVal`].
    pub fn is_immediate(&mut self, val: SsaVal) -> SsaVal {
        self.fb.emit_op1(
            "oml.is_immediate",
            &[val],
            Vec::new(),
            MlirType::Builtin(BuiltinScalarType::I1),
        )
    }

    /// Emits `oml.is_block` testing `(val & 1) == 0`.
    ///
    /// # Arguments
    /// * `val` - `!oml.value` operand.
    ///
    /// # Returns
    /// `i1` [`SsaVal`].
    pub fn is_block(&mut self, val: SsaVal) -> SsaVal {
        self.fb.emit_op1(
            "oml.is_block",
            &[val],
            Vec::new(),
            MlirType::Builtin(BuiltinScalarType::I1),
        )
    }

    /// Emits `oml.make_header` packing `wosize` and `tag` into `!oml.header`.
    ///
    /// # Arguments
    /// * `wosize` - `i64` word count.
    /// * `tag` - `i64` 8-bit block tag.
    ///
    /// # Returns
    /// `!oml.header` [`SsaVal`].
    pub fn make_header(&mut self, wosize: SsaVal, tag: SsaVal) -> SsaVal {
        self.fb.emit_op1(
            "oml.make_header",
            &[wosize, tag],
            Vec::new(),
            MlirType::Oml(OmlType::Header),
        )
    }

    /// Emits `oml.alloc_small` bump-allocating in `domain`'s minor heap.
    ///
    /// # Arguments
    /// * `domain` - `!oml.domain_state`.
    /// * `header` - `!oml.header`.
    ///
    /// # Returns
    /// `!oml.value` block pointer [`SsaVal`].
    pub fn alloc_small(&mut self, domain: SsaVal, header: SsaVal) -> SsaVal {
        self.fb.emit_op1(
            "oml.alloc_small",
            &[domain, header],
            Vec::new(),
            MlirType::Oml(OmlType::Value),
        )
    }

    /// Emits `oml.alloc_double_array` allocating an unboxed `Double_array_tag = 254` array of `count` elements.
    ///
    /// # Arguments
    /// * `domain` - `!oml.domain_state`.
    /// * `count` - `i64` element count [`SsaVal`].
    ///
    /// # Returns
    /// `!oml.value` array block pointer [`SsaVal`].
    pub fn alloc_double_array(&mut self, domain: SsaVal, count: SsaVal) -> SsaVal {
        self.fb.emit_op1(
            "oml.alloc_double_array",
            &[domain, count],
            Vec::new(),
            MlirType::Oml(OmlType::Value),
        )
    }

    /// Emits `oml.load_field` reading word `index` from `block`.
    ///
    /// # Arguments
    /// * `block` - `!oml.value` heap pointer.
    /// * `index` - `i64` word offset.
    ///
    /// # Returns
    /// `!oml.value` field [`SsaVal`].
    pub fn load_field(&mut self, block: SsaVal, index: SsaVal) -> SsaVal {
        self.fb.emit_op1(
            "oml.load_field",
            &[block, index],
            Vec::new(),
            MlirType::Oml(OmlType::Value),
        )
    }

    /// Emits `oml.store_init` initializing freshly allocated block slot `index` without barrier.
    ///
    /// # Arguments
    /// * `block` - `!oml.value` young block pointer.
    /// * `index` - `i64` word offset.
    /// * `value` - `!oml.value` word to store.
    pub fn store_init(&mut self, block: SsaVal, index: SsaVal, value: SsaVal) {
        self.fb
            .emit_op0("oml.store_init", &[block, index, value], Vec::new());
    }

    /// Emits `oml.caml_modify` generational write-barrier mutation on `block[index]`.
    ///
    /// # Arguments
    /// * `domain` - `!oml.domain_state`.
    /// * `block` - `!oml.value` block pointer.
    /// * `index` - `i64` word offset.
    /// * `value` - `!oml.value` word to store.
    pub fn caml_modify(&mut self, domain: SsaVal, block: SsaVal, index: SsaVal, value: SsaVal) {
        self.fb.emit_op0(
            "oml.caml_modify",
            &[domain, block, index, value],
            Vec::new(),
        );
    }

    /// Emits `oml.poll_safepoint` checking `domain->young_limit` for STW/minor GC.
    ///
    /// # Arguments
    /// * `domain` - `!oml.domain_state`.
    pub fn poll_safepoint(&mut self, domain: SsaVal) {
        self.fb
            .emit_op0("oml.poll_safepoint", &[domain], Vec::new());
    }

    /// Emits `oml.atomic_field_load_acq` (OCaml 5.5.2 Bugfix #1 acquire/seq-cst atomic field load).
    ///
    /// # Arguments
    /// * `block` - `!oml.value` record pointer.
    /// * `field_index` - `i64` slot index.
    ///
    /// # Returns
    /// Loaded `!oml.value` [`SsaVal`].
    pub fn atomic_field_load_acq(&mut self, block: SsaVal, field_index: SsaVal) -> SsaVal {
        self.fb.emit_op1(
            "oml.atomic_field_load_acq",
            &[block, field_index],
            Vec::new(),
            MlirType::Oml(OmlType::Value),
        )
    }

    /// Emits `oml.atomic_field_store_rel` on interior `[@atomic]` field `field_index`.
    ///
    /// # Arguments
    /// * `domain` - `!oml.domain_state`.
    /// * `block` - `!oml.value` record pointer.
    /// * `field_index` - `i64` slot index.
    /// * `desired` - `!oml.value` word to store.
    pub fn atomic_field_store_rel(
        &mut self,
        domain: SsaVal,
        block: SsaVal,
        field_index: SsaVal,
        desired: SsaVal,
    ) {
        self.fb.emit_op0(
            "oml.atomic_field_store_rel",
            &[domain, block, field_index, desired],
            Vec::new(),
        );
    }

    /// Emits `oml.alloc_closure` allocating a `Closure_tag = 247` block.
    ///
    /// # Arguments
    /// * `domain` - `!oml.domain_state`.
    /// * `header` - `!oml.header`.
    /// * `code_ptr` - `!oml.c_ptr` code pointer.
    /// * `arity_info` - `i64` packed arity metadata.
    /// * `env` - Captured `!oml.value` environment slice.
    ///
    /// # Returns
    /// `!oml.value` closure [`SsaVal`].
    pub fn alloc_closure(
        &mut self,
        domain: SsaVal,
        header: SsaVal,
        code_ptr: SsaVal,
        arity_info: SsaVal,
        env: &[SsaVal],
    ) -> SsaVal {
        let mut ops = Vec::with_capacity(env.len().saturating_add(4));
        ops.extend([domain, header, code_ptr, arity_info]);
        ops.extend_from_slice(env);
        self.fb.emit_op1(
            "oml.alloc_closure",
            &ops,
            Vec::new(),
            MlirType::Oml(OmlType::Value),
        )
    }

    /// Emits `oml.apply_closure` invoking `closure` with `args`.
    ///
    /// # Arguments
    /// * `domain` - `!oml.domain_state`.
    /// * `closure` - `!oml.value` closure.
    /// * `args` - `!oml.value` argument slice.
    ///
    /// # Returns
    /// `!oml.value` result [`SsaVal`].
    pub fn apply_closure(&mut self, domain: SsaVal, closure: SsaVal, args: &[SsaVal]) -> SsaVal {
        let mut ops = Vec::with_capacity(args.len().saturating_add(2));
        ops.push(domain);
        ops.push(closure);
        ops.extend_from_slice(args);
        self.fb.emit_op1(
            "oml.apply_closure",
            &ops,
            Vec::new(),
            MlirType::Oml(OmlType::Value),
        )
    }

    /// Emits `oml.direct_call` invoking statically known symbol `@callee`.
    ///
    /// # Arguments
    /// * `domain` - `!oml.domain_state`.
    /// * `callee` - Target symbol name without `@`.
    /// * `args` - `!oml.value` argument slice.
    ///
    /// # Returns
    /// `!oml.value` result [`SsaVal`].
    pub fn direct_call(&mut self, domain: SsaVal, callee: &str, args: &[SsaVal]) -> SsaVal {
        let mut ops = Vec::with_capacity(args.len().saturating_add(1));
        ops.push(domain);
        ops.extend_from_slice(args);
        self.fb.emit_op1(
            "oml.direct_call",
            &ops,
            vec![(String::from("callee"), MlirAttr::SymRef(callee.to_owned()))],
            MlirType::Oml(OmlType::Value),
        )
    }

    /// Emits `oml.push_exn_trap` installing an exception trap frame on `domain`.
    ///
    /// # Arguments
    /// * `domain` - `!oml.domain_state`.
    ///
    /// # Returns
    /// `i64` trap token [`SsaVal`].
    pub fn push_exn_trap(&mut self, domain: SsaVal) -> SsaVal {
        self.fb.emit_op1(
            "oml.push_exn_trap",
            &[domain],
            Vec::new(),
            MlirType::Builtin(BuiltinScalarType::I64),
        )
    }

    /// Emits `oml.pop_exn_trap` popping `trap_token` from `domain`.
    ///
    /// # Arguments
    /// * `domain` - `!oml.domain_state`.
    /// * `trap_token` - `i64` saved trap token.
    pub fn pop_exn_trap(&mut self, domain: SsaVal, trap_token: SsaVal) {
        self.fb
            .emit_op0("oml.pop_exn_trap", &[domain, trap_token], Vec::new());
    }

    /// Emits `oml.push_exn_trap {inline_cfg = true}` for zero-allocation inline CFG `try ... with`.
    ///
    /// # Arguments
    /// * `domain` - `!oml.domain_state`.
    ///
    /// # Returns
    /// `i64` trap token (`even` pointer on normal entry, `1` on exception unwind).
    pub fn push_inline_exn_trap(&mut self, domain: SsaVal) -> SsaVal {
        self.fb.emit_op1(
            "oml.push_exn_trap",
            &[domain],
            vec![(
                String::from("inline_cfg"),
                MlirAttr::Flag(AttrFlag::Enabled),
            )],
            MlirType::Builtin(BuiltinScalarType::I64),
        )
    }

    /// Emits `oml.pop_exn_trap {inline_cfg = true}` unlinking `trap_token` on normal `try` completion.
    ///
    /// # Arguments
    /// * `domain` - `!oml.domain_state`.
    /// * `trap_token` - `i64` saved inline trap token.
    pub fn pop_inline_exn_trap(&mut self, domain: SsaVal, trap_token: SsaVal) {
        self.fb.emit_op0(
            "oml.pop_exn_trap",
            &[domain, trap_token],
            vec![(
                String::from("inline_cfg"),
                MlirAttr::Flag(AttrFlag::Enabled),
            )],
        );
    }

    /// Emits `oml.caught_exn` reading and clearing the domain-rooted caught exception packet.
    ///
    /// # Arguments
    /// * `domain` - `!oml.domain_state`.
    ///
    /// # Returns
    /// `!oml.value` caught exception packet [`SsaVal`].
    pub fn caught_exn(&mut self, domain: SsaVal) -> SsaVal {
        self.fb.emit_op1(
            "oml.caught_exn",
            &[domain],
            Vec::new(),
            MlirType::Oml(OmlType::Value),
        )
    }

    /// Emits `oml.raise_value` unwinding with `exn_val`.
    ///
    /// # Arguments
    /// * `domain` - `!oml.domain_state`.
    /// * `exn_val` - `!oml.value` exception packet.
    ///
    /// # Returns
    /// Unreachable `!oml.value` [`SsaVal`].
    pub fn raise_value(&mut self, domain: SsaVal, exn_val: SsaVal) -> SsaVal {
        self.fb.emit_op1(
            "oml.raise_value",
            &[domain, exn_val],
            Vec::new(),
            MlirType::Oml(OmlType::Value),
        )
    }

    /// Emits `oml.frametable_anchor` anchoring live GC `!oml.value` roots across a safepoint.
    ///
    /// # Arguments
    /// * `live_roots` - Live `!oml.value` SSA roots.
    pub fn frametable_anchor(&mut self, live_roots: &[SsaVal]) {
        self.fb
            .emit_op0("oml.frametable_anchor", live_roots, Vec::new());
    }

    /// Emits `oml.float_array_get` reading an unboxed `f64` scalar from `array` at `index`.
    ///
    /// # Arguments
    /// * `array` - `!oml.value` `Double_array_tag = 254` block pointer.
    /// * `index` - `i64` zero-based element index.
    /// * `bounds_mode` - [`BoundsCheckMode`] policy (`Checked`, `ProvablyInBounds`, or `ExplicitUnsafe`).
    ///
    /// # Returns
    /// Unboxed `f64` [`SsaVal`].
    pub fn float_array_get(
        &mut self,
        array: SsaVal,
        index: SsaVal,
        bounds_mode: BoundsCheckMode,
    ) -> SsaVal {
        self.fb.emit_op1(
            "oml.float_array_get",
            &[array, index],
            vec![(
                String::from("bounds_mode"),
                MlirAttr::Str(bounds_mode.as_attr_str().to_owned()),
            )],
            MlirType::Builtin(BuiltinScalarType::F64),
        )
    }

    /// Emits `oml.float_array_set` storing an unboxed `f64` scalar into `array` at `index` without `caml_modify`.
    ///
    /// # Arguments
    /// * `array` - `!oml.value` `Double_array_tag = 254` block pointer.
    /// * `index` - `i64` zero-based element index.
    /// * `value` - Unboxed `f64` scalar [`SsaVal`].
    /// * `bounds_mode` - [`BoundsCheckMode`] policy (`Checked`, `ProvablyInBounds`, or `ExplicitUnsafe`).
    pub fn float_array_set(
        &mut self,
        array: SsaVal,
        index: SsaVal,
        value: SsaVal,
        bounds_mode: BoundsCheckMode,
    ) {
        self.fb.emit_op0(
            "oml.float_array_set",
            &[array, index, value],
            vec![(
                String::from("bounds_mode"),
                MlirAttr::Str(bounds_mode.as_attr_str().to_owned()),
            )],
        );
    }

    /// Emits `oml.alloc_stack_block` allocating a non-escaping GC-headered block in the stack frame.
    ///
    /// # Arguments
    /// * `header` - `!oml.header` packed block header word.
    ///
    /// # Returns
    /// `!oml.value` pointer to field `0` of the stack-allocated block.
    pub fn alloc_stack_block(&mut self, header: SsaVal) -> SsaVal {
        self.fb.emit_op1(
            "oml.alloc_stack_block",
            &[header],
            Vec::new(),
            MlirType::Oml(OmlType::Value),
        )
    }
}

/// Strongly typed MLIR `llvm` dialect operation builder.
#[derive(Debug)]
pub struct LlvmDialectBuilder<'a> {
    /// Underlying [`FunctionBuilder`].
    fb: &'a mut FunctionBuilder,
}

impl LlvmDialectBuilder<'_> {
    /// Emits `llvm.mlir.constant` producing an `i64` value.
    ///
    /// # Arguments
    /// * `val` - 64-bit integer constant.
    ///
    /// # Returns
    /// `i64` [`SsaVal`].
    pub fn const_i64(&mut self, val: i64) -> SsaVal {
        self.fb.emit_op1(
            "llvm.mlir.constant",
            &[],
            vec![(String::from("value"), MlirAttr::I64(val))],
            MlirType::Builtin(BuiltinScalarType::I64),
        )
    }

    /// Emits `llvm.mlir.zero` producing a null `!llvm.ptr`.
    ///
    /// # Returns
    /// `!llvm.ptr` [`SsaVal`].
    pub fn null_ptr(&mut self) -> SsaVal {
        self.fb.emit_op1(
            "llvm.mlir.zero",
            &[],
            Vec::new(),
            MlirType::Builtin(BuiltinScalarType::LlvmPtr),
        )
    }

    /// Emits a binary `i64` `llvm.*` arithmetic/bitwise instruction (`add`, `sub`, `mul`, `and`, `or`, `shl`, `ashr`, etc.).
    ///
    /// # Arguments
    /// * `op` - [`LlvmIntBinOp`] selector.
    /// * `lhs` - Left `i64` operand.
    /// * `rhs` - Right `i64` operand.
    ///
    /// # Returns
    /// `i64` [`SsaVal`].
    pub fn int_binop(&mut self, op: LlvmIntBinOp, lhs: SsaVal, rhs: SsaVal) -> SsaVal {
        self.fb.emit_op1(
            op.op_name(),
            &[lhs, rhs],
            Vec::new(),
            MlirType::Builtin(BuiltinScalarType::I64),
        )
    }

    /// Emits `llvm.inttoptr` converting `i64` to `!llvm.ptr`.
    ///
    /// # Arguments
    /// * `word` - `i64` integer address.
    ///
    /// # Returns
    /// `!llvm.ptr` [`SsaVal`].
    pub fn inttoptr(&mut self, word: SsaVal) -> SsaVal {
        self.fb.emit_op1(
            "llvm.inttoptr",
            &[word],
            Vec::new(),
            MlirType::Builtin(BuiltinScalarType::LlvmPtr),
        )
    }

    /// Emits `llvm.ptrtoint` converting `!llvm.ptr` to `i64`.
    ///
    /// # Arguments
    /// * `ptr` - `!llvm.ptr` pointer.
    ///
    /// # Returns
    /// `i64` [`SsaVal`].
    pub fn ptrtoint(&mut self, ptr: SsaVal) -> SsaVal {
        self.fb.emit_op1(
            "llvm.ptrtoint",
            &[ptr],
            Vec::new(),
            MlirType::Builtin(BuiltinScalarType::I64),
        )
    }

    /// Emits `llvm.mlir.constant` producing an `i32` value.
    ///
    /// # Arguments
    /// * `val` - 32-bit integer constant.
    ///
    /// # Returns
    /// `i32` [`SsaVal`].
    pub fn const_i32(&mut self, val: i32) -> SsaVal {
        self.fb.emit_op1(
            "llvm.mlir.constant",
            &[],
            vec![(String::from("value"), MlirAttr::I32(val))],
            MlirType::Builtin(BuiltinScalarType::I32),
        )
    }

    /// Emits `llvm.mlir.constant` producing an IEEE-754 `f64` value.
    ///
    /// # Arguments
    /// * `val` - 64-bit floating-point constant.
    ///
    /// # Returns
    /// `f64` [`SsaVal`].
    pub fn const_f64(&mut self, val: f64) -> SsaVal {
        self.fb.emit_op1(
            "llvm.mlir.constant",
            &[],
            vec![(String::from("value"), MlirAttr::F64Bits(val.to_bits()))],
            MlirType::Builtin(BuiltinScalarType::F64),
        )
    }

    /// Emits `llvm.mlir.addressof @sym` producing `!llvm.ptr`.
    ///
    /// # Arguments
    /// * `global_sym` - Module symbol name without `@`.
    ///
    /// # Returns
    /// `!llvm.ptr` [`SsaVal`].
    pub fn addressof(&mut self, global_sym: &str) -> SsaVal {
        self.fb.emit_op1(
            "llvm.mlir.addressof",
            &[],
            vec![(
                String::from("global_name"),
                MlirAttr::SymRef(global_sym.to_owned()),
            )],
            MlirType::Builtin(BuiltinScalarType::LlvmPtr),
        )
    }

    /// Emits `llvm.zext` zero-extending `src` (`i1` / `i8` / `i32`) to `i64`.
    ///
    /// # Arguments
    /// * `src` - Narrow integer [`SsaVal`].
    ///
    /// # Returns
    /// `i64` [`SsaVal`].
    pub fn zext_i64(&mut self, src: SsaVal) -> SsaVal {
        self.fb.emit_op1(
            "llvm.zext",
            &[src],
            Vec::new(),
            MlirType::Builtin(BuiltinScalarType::I64),
        )
    }

    /// Emits `llvm.sext` sign-extending `src` (`i1` / `i8` / `i32`) to `i64`.
    ///
    /// # Arguments
    /// * `src` - Narrow integer [`SsaVal`].
    ///
    /// # Returns
    /// `i64` [`SsaVal`].
    pub fn sext_i64(&mut self, src: SsaVal) -> SsaVal {
        self.fb.emit_op1(
            "llvm.sext",
            &[src],
            Vec::new(),
            MlirType::Builtin(BuiltinScalarType::I64),
        )
    }

    /// Emits `llvm.trunc` truncating `src` (`i64`) to `i32`.
    ///
    /// # Arguments
    /// * `src` - Wide `i64` [`SsaVal`].
    ///
    /// # Returns
    /// `i32` [`SsaVal`].
    pub fn trunc_i32(&mut self, src: SsaVal) -> SsaVal {
        self.fb.emit_op1(
            "llvm.trunc",
            &[src],
            Vec::new(),
            MlirType::Builtin(BuiltinScalarType::I32),
        )
    }
}
