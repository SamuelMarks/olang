// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Strongly typed in-memory MLIR `llvm` dialect builder over `melior` and `mlir-sys` C APIs.
//!
//! Constructs verified `melior::ir::Module` instances directly inside a borrowed
//! [`melior::Context`] (such as [`crate::PersistentMlirSession::context`]) without
//! serializing or re-parsing multi-megabyte textual MLIR strings.

pub use olang_types::compiler::LlvmCallingConv;

pub use olang_error::LlvmBuilderFault;

/// Scalar constants, integer/float ALU, comparisons, atomics, calls, and CFG terminators.
#[cfg(all(feature = "melior-backend", not(target_arch = "wasm32")))]
mod alu_and_cf;
/// Global variables, external declarations, function definitions, GEPs, loads, stores, and pointer casts.
#[cfg(all(feature = "melior-backend", not(target_arch = "wasm32")))]
mod mem_and_globals;

/// LLVM symbol linkage visibility for globals and functions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LlvmLinkage {
    /// Externally visible symbol (`#llvm.linkage<external>`).
    External,
    /// Translation-unit-local symbol (`#llvm.linkage<internal>`).
    Internal,
    /// Assembler-private symbol (`#llvm.linkage<private>`).
    Private,
    /// Deduplicatable weak ODR symbol (`#llvm.linkage<weak_odr>`).
    WeakOdr,
}

/// Mutability qualifier on an `llvm.mlir.global` definition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LlvmGlobalMutability {
    /// Read-only `constant` global placed in `.rodata` / `__TEXT,__const`.
    Constant,
    /// Mutable global placed in `.data`.
    Mutable,
}

/// Configuration bundle for `llvm.mlir.global` byte and word array definitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LlvmGlobalConfig {
    /// Symbol linkage (`external`, `internal`, or `private`).
    pub linkage: LlvmLinkage,
    /// Read-only `constant` vs mutable storage.
    pub mutability: LlvmGlobalMutability,
    /// Byte alignment (`0` omits explicit alignment attribute; typically `8`).
    pub alignment: u64,
}

/// Garbage-collector strategy attribute attached to `llvm.func` definitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LlvmFuncGcStrategy {
    /// Omit `garbageCollector` attribute (for leaf functions or shadow-stack functions without statepoints).
    None,
    /// Attach `garbageCollector = "statepoint-example"` for LLVM stackmap root tracking.
    StatepointExample,
}

/// Execution-frequency hint attached to `llvm.func` definitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LlvmColdness {
    /// Normal hot/default execution frequency.
    Default,
    /// Attach `"cold"` passthrough attribute for out-of-line GC/error slow-path helpers.
    Cold,
}

/// Frame-pointer preservation policy attached to `llvm.func` definitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LlvmFramePointer {
    /// Omit explicit `"frame-pointer"` passthrough attribute.
    None,
    /// Attach `["frame-pointer", "non-leaf"]` passthrough attribute.
    NonLeaf,
    /// Attach `["frame-pointer", "all"]` passthrough attribute.
    All,
}

/// Unwind-table metadata generation mode (`uwtable_kind`) attached to `llvm.func` definitions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LlvmUwTableMode {
    /// Omit explicit `uwtable_kind` attribute.
    #[default]
    None,
    /// Attach `#llvm.uwtableKind<sync>` generating PE `.pdata`/`.xdata` and ELF/Mach-O unwind tables.
    SyncUwTable,
}

/// Configuration bundle for `llvm.func` definitions (`cconv`, `uwtable`, `gc`, `cold`, `"frame-pointer"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LlvmFuncConfig {
    /// Symbol linkage (`external`, `internal`, `private`, or `weak_odr`).
    pub linkage: LlvmLinkage,
    /// Function calling convention (`Ccc`, `TailCc`, `FastCc`, or `Win64Cc`).
    pub call_conv: LlvmCallingConv,
    /// Synchronous unwind-table metadata attachment (`None` or `SyncUwTable`).
    pub uwtable: LlvmUwTableMode,
    /// GC statepoint collector attachment (`None` or `StatepointExample`).
    pub gc_strategy: LlvmFuncGcStrategy,
    /// Interprocedural [`GcLeafStatus`] (`GcLeaf` attaches `"gc-leaf-function"`).
    pub gc_leaf: GcLeafStatus,
    /// Coldness hint (`Cold` attaches `"cold"`).
    pub coldness: LlvmColdness,
    /// Frame-pointer mode (`None`, `NonLeaf`, or `All`).
    pub frame_pointer: LlvmFramePointer,
}

impl Default for LlvmFuncConfig {
    fn default() -> Self {
        Self {
            linkage: LlvmLinkage::External,
            call_conv: LlvmCallingConv::Ccc,
            uwtable: LlvmUwTableMode::None,
            gc_strategy: LlvmFuncGcStrategy::None,
            gc_leaf: GcLeafStatus::MayTriggerGc,
            coldness: LlvmColdness::Default,
            frame_pointer: LlvmFramePointer::None,
        }
    }
}

/// Pointer bounds-guarantee mode for `llvm.getelementptr`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LlvmGepBounds {
    /// Wrapping pointer arithmetic (`noWrapFlags = 0 : i32`).
    Unchecked,
    /// LLVM `inbounds` poison-on-out-of-bounds guarantee (`noWrapFlags = 3 : i32`).
    InBounds,
}

/// Binary IEEE-754 floating-point operations in the MLIR `llvm` dialect.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LlvmFloatBinOp {
    /// `llvm.fadd`.
    Add,
    /// `llvm.fsub`.
    Sub,
    /// `llvm.fmul`.
    Mul,
    /// `llvm.fdiv`.
    Div,
    /// `llvm.frem`.
    Rem,
}

impl LlvmFloatBinOp {
    /// Returns the canonical MLIR `llvm.*` operation name.
    ///
    /// # Returns
    /// Static `llvm.*` operation string.
    #[must_use]
    pub const fn op_name(self) -> &'static str {
        match self {
            Self::Add => "llvm.fadd",
            Self::Sub => "llvm.fsub",
            Self::Mul => "llvm.fmul",
            Self::Div => "llvm.fdiv",
            Self::Rem => "llvm.frem",
        }
    }
}

/// IEEE-754 contraction policy on `llvm.fadd` / `llvm.fsub` / `llvm.fmul` / `llvm.fneg`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FastMathMode {
    /// Strict IEEE-754 rounding (`#llvm.fastmath<none>`).
    Strict,
    /// Enable hardware fused multiply-add contraction (`#llvm.fastmath<contract>`) without `nnan`/`nsz`.
    Contract,
}

/// Integer comparison predicates for `llvm.icmp` matching MLIR `LLVM::ICmpPredicate` codes `0..=9`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LlvmIcmpPred {
    /// Equal (`"eq"`, `0`).
    Eq,
    /// Not equal (`"ne"`, `1`).
    Ne,
    /// Signed less than (`"slt"`, `2`).
    Slt,
    /// Signed less or equal (`"sle"`, `3`).
    Sle,
    /// Signed greater than (`"sgt"`, `4`).
    Sgt,
    /// Signed greater or equal (`"sge"`, `5`).
    Sge,
    /// Unsigned less than (`"ult"`, `6`).
    Ult,
    /// Unsigned less or equal (`"ule"`, `7`).
    Ule,
    /// Unsigned greater than (`"ugt"`, `8`).
    Ugt,
    /// Unsigned greater or equal (`"uge"`, `9`).
    Uge,
}

impl LlvmIcmpPred {
    /// Returns the MLIR `LLVM::ICmpPredicate` integer discriminant (`0..=9`).
    ///
    /// # Returns
    /// Predicate `i64` code.
    #[must_use]
    pub const fn code(self) -> i64 {
        match self {
            Self::Eq => 0,
            Self::Ne => 1,
            Self::Slt => 2,
            Self::Sle => 3,
            Self::Sgt => 4,
            Self::Sge => 5,
            Self::Ult => 6,
            Self::Ule => 7,
            Self::Ugt => 8,
            Self::Uge => 9,
        }
    }
}

/// IEEE-754 floating-point comparison predicates for `llvm.fcmp` matching MLIR `LLVM::FCmpPredicate` codes `0..=15`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LlvmFcmpPred {
    /// Always `false` (`0`).
    False,
    /// Ordered and equal (`"oeq"`, `1`).
    Oeq,
    /// Ordered and greater than (`"ogt"`, `2`).
    Ogt,
    /// Ordered and greater or equal (`"oge"`, `3`).
    Oge,
    /// Ordered and less than (`"olt"`, `4`).
    Olt,
    /// Ordered and less or equal (`"ole"`, `5`).
    Ole,
    /// Ordered and not equal (`"one"`, `6`).
    One,
    /// Ordered (neither operand is NaN, `"ord"`, `7`).
    Ord,
    /// Unordered or equal (`"ueq"`, `8`).
    Ueq,
    /// Unordered or greater than (`"ugt"`, `9`).
    Ugt,
    /// Unordered or greater or equal (`"uge"`, `10`).
    Uge,
    /// Unordered or less than (`"ult"`, `11`).
    Ult,
    /// Unordered or less or equal (`"ule"`, `12`).
    Ule,
    /// Unordered or not equal (`"une"`, `13`).
    Une,
    /// Unordered (either operand is NaN, `"uno"`, `14`).
    Uno,
    /// Always `true` (`15`).
    True,
}

impl LlvmFcmpPred {
    /// Returns the MLIR `LLVM::FCmpPredicate` integer discriminant (`0..=15`).
    ///
    /// # Returns
    /// Predicate `i64` code.
    #[must_use]
    pub const fn code(self) -> i64 {
        match self {
            Self::False => 0,
            Self::Oeq => 1,
            Self::Ogt => 2,
            Self::Oge => 3,
            Self::Olt => 4,
            Self::Ole => 5,
            Self::One => 6,
            Self::Ord => 7,
            Self::Ueq => 8,
            Self::Ugt => 9,
            Self::Uge => 10,
            Self::Ult => 11,
            Self::Ule => 12,
            Self::Une => 13,
            Self::Uno => 14,
            Self::True => 15,
        }
    }
}

/// Atomic read-modify-write binary operation kind for `llvm.atomicrmw`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LlvmAtomicBinOp {
    /// Atomic exchange (`xchg`, `0`).
    Xchg,
    /// Atomic integer addition (`add`, `1`).
    Add,
    /// Atomic integer subtraction (`sub`, `2`).
    Sub,
}

impl LlvmAtomicBinOp {
    /// Returns the MLIR `LLVM::AtomicBinOp` integer discriminant.
    ///
    /// # Returns
    /// `bin_op` `i64` code.
    #[must_use]
    pub const fn code(self) -> i64 {
        match self {
            Self::Xchg => 0,
            Self::Add => 1,
            Self::Sub => 2,
        }
    }
}

/// Memory ordering specifier for `llvm.atomicrmw`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LlvmAtomicOrdering {
    /// Relaxed / monotonic (`monotonic`, `2`).
    Monotonic,
    /// Acquire (`acquire`, `4`).
    Acquire,
    /// Release (`release`, `5`).
    Release,
    /// Acquire-release (`acq_rel`, `6`).
    AcqRel,
    /// Sequentially consistent (`seq_cst`, `7`).
    SeqCst,
}

impl LlvmAtomicOrdering {
    /// Returns the MLIR `LLVM::AtomicOrdering` integer discriminant.
    ///
    /// # Returns
    /// `ordering` `i64` code.
    #[must_use]
    pub const fn code(self) -> i64 {
        match self {
            Self::Monotonic => 2,
            Self::Acquire => 4,
            Self::Release => 5,
            Self::AcqRel => 6,
            Self::SeqCst => 7,
        }
    }
}

/// Tail-call optimization directive attached to `llvm.call`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LlvmTailKind {
    /// Standard call (`#llvm.tailcallkind<none>`).
    None,
    /// Opportunistic sibling tail call (`#llvm.tailcallkind<tail>`).
    Tail,
    /// Guaranteed constant-stack tail call (`#llvm.tailcallkind<musttail>`).
    MustTail,
}

#[cfg(all(feature = "melior-backend", not(target_arch = "wasm32")))]
use melior::{
    Context,
    dialect::llvm::r#type as llvm_type,
    ir::{
        Attribute, AttributeLike as _, Block, BlockLike, Location, Module, Operation,
        RegionLike as _, Type, Value,
        operation::{OperationBuilder, OperationLike as _},
        r#type::IntegerType,
    },
};
#[cfg(all(feature = "melior-backend", not(target_arch = "wasm32")))]
use mlir_sys::{
    MlirOperation, mlirOperationDestroy, mlirOperationRemoveFromParent, mlirOperationVerify,
    mlirStringAttrGetValue,
};
#[cfg(all(feature = "melior-backend", not(target_arch = "wasm32")))]
use olang_error::{OlangError, OlangResult};
use olang_types::GcLeafStatus;
#[cfg(all(feature = "melior-backend", not(target_arch = "wasm32")))]
use std::collections::BTreeSet;

/// Low-level C-API verifier function signature invoked by [`LlvmDialectBuilder::finish_verified_module`].
#[cfg(all(feature = "melior-backend", not(target_arch = "wasm32")))]
pub type LlvmOpVerifyFn = unsafe extern "C" fn(MlirOperation) -> bool;

/// Required LLVM dialect enum attributes pre-parsed once per [`LlvmDialectBuilder`].
#[cfg(all(feature = "melior-backend", not(target_arch = "wasm32")))]
const REQUIRED_LLVM_ATTR_SYNTAXES: [&str; 14] = [
    "#llvm.linkage<external>",
    "#llvm.linkage<internal>",
    "#llvm.linkage<private>",
    "#llvm.linkage<weak_odr>",
    "#llvm.cconv<ccc>",
    "#llvm.cconv<tailcc>",
    "#llvm.cconv<fastcc>",
    "#llvm.cconv<win64cc>",
    "#llvm.uwtableKind<sync>",
    "#llvm.fastmath<none>",
    "#llvm.fastmath<contract>",
    "#llvm.tailcallkind<none>",
    "#llvm.tailcallkind<tail>",
    "#llvm.tailcallkind<musttail>",
];

/// Parses the 14 canonical `#llvm.*` attributes once for `context`.
///
/// # Arguments
/// * `context` - Active [`Context`] with the `llvm` dialect loaded.
///
/// # Returns
/// Fixed 14-element array of parsed [`Attribute`] handles.
///
/// # Errors
/// Returns [`OlangError::LlvmDialectBuild`] if the `llvm` dialect is not loaded in `context`.
#[cfg(all(feature = "melior-backend", not(target_arch = "wasm32")))]
fn parse_cached_llvm_attrs(context: &Context) -> OlangResult<[Attribute<'_>; 14]> {
    let placeholder = Attribute::unit(context);
    let mut out = [placeholder; 14];
    for (slot, syntax) in out.iter_mut().zip(REQUIRED_LLVM_ATTR_SYNTAXES) {
        *slot = Attribute::parse(context, syntax).ok_or_else(|| OlangError::LlvmDialectBuild {
            operation: String::from("LlvmDialectBuilder::new_module"),
            reason: format!("failed to parse LLVM dialect attribute '{syntax}'"),
        })?;
    }
    Ok(out)
}

/// Typed in-memory MLIR `llvm` dialect module, global, function, and instruction builder.
#[cfg(all(feature = "melior-backend", not(target_arch = "wasm32")))]
pub struct LlvmDialectBuilder<'c> {
    /// Borrowed `melior` [`Context`] owning all constructed IR arenas.
    context: &'c Context,
    /// Under-construction MLIR `builtin.module`.
    module: Module<'c>,
    /// Cached `Location::unknown(context)`.
    loc: Location<'c>,
    /// Cached `i1` type.
    ty_i1: Type<'c>,
    /// Cached `i8` type.
    ty_i8: Type<'c>,
    /// Cached `i32` type.
    ty_i32: Type<'c>,
    /// Cached `i64` type.
    ty_i64: Type<'c>,
    /// Cached `f64` type.
    ty_f64: Type<'c>,
    /// Cached `!llvm.ptr` (address space `0`) type.
    ty_ptr: Type<'c>,
    /// Cached `!llvm.ptr<1>` (GC tracked address space `1`) type.
    ty_gc_ptr: Type<'c>,
    /// Cached `!llvm.void` type.
    ty_void: Type<'c>,
    /// Cached `#llvm.linkage<external>` attribute.
    attr_linkage_external: Attribute<'c>,
    /// Cached `#llvm.linkage<internal>` attribute.
    attr_linkage_internal: Attribute<'c>,
    /// Cached `#llvm.linkage<private>` attribute.
    attr_linkage_private: Attribute<'c>,
    /// Cached `#llvm.linkage<weak_odr>` attribute.
    attr_linkage_weak_odr: Attribute<'c>,
    /// Cached `#llvm.cconv<ccc>` attribute.
    attr_cconv_ccc: Attribute<'c>,
    /// Cached `#llvm.cconv<tailcc>` attribute.
    attr_cconv_tailcc: Attribute<'c>,
    /// Cached `#llvm.cconv<fastcc>` attribute.
    attr_cconv_fastcc: Attribute<'c>,
    /// Cached `#llvm.cconv<win64cc>` attribute.
    attr_cconv_win64cc: Attribute<'c>,
    /// Cached `#llvm.uwtableKind<sync>` attribute.
    attr_uwtable_sync: Attribute<'c>,
    /// Cached `#llvm.fastmath<none>` attribute.
    attr_fastmath_none: Attribute<'c>,
    /// Cached `#llvm.fastmath<contract>` attribute.
    attr_fastmath_contract: Attribute<'c>,
    /// Cached `#llvm.tailcallkind<none>` attribute.
    attr_tail_none: Attribute<'c>,
    /// Cached `#llvm.tailcallkind<tail>` attribute.
    attr_tail_tail: Attribute<'c>,
    /// Cached `#llvm.tailcallkind<musttail>` attribute.
    attr_tail_musttail: Attribute<'c>,
    /// Injectable C-API verifier seam (defaults to `mlir_sys::mlirOperationVerify`).
    verifier: LlvmOpVerifyFn,
    /// Optional fault-injection mode for testing `Err` branches.
    fault: LlvmBuilderFault,
}

#[cfg(all(feature = "melior-backend", not(target_arch = "wasm32")))]
impl std::fmt::Debug for LlvmDialectBuilder<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LlvmDialectBuilder")
            .field("fault", &self.fault)
            .finish_non_exhaustive()
    }
}

#[cfg(all(feature = "melior-backend", not(target_arch = "wasm32")))]
impl<'c> LlvmDialectBuilder<'c> {
    /// Creates a new in-memory [`LlvmDialectBuilder`] backed by `context` and `mlirOperationVerify`.
    ///
    /// # Arguments
    /// * `context` - Persistent [`Context`] with the `llvm` dialect loaded.
    ///
    /// # Returns
    /// Initialized [`LlvmDialectBuilder`].
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmDialectBuild`] if `context` does not have the `llvm` dialect loaded.
    pub fn new_module(context: &'c Context) -> OlangResult<Self> {
        Self::with_verifier(context, mlirOperationVerify)
    }

    /// Wraps an already-constructed in-memory [`Module`] so additional globals and functions can be appended.
    ///
    /// # Arguments
    /// * `context` - Persistent [`Context`] owning `module`.
    /// * `module` - Existing [`Module`] bound to `context`.
    ///
    /// # Returns
    /// [`LlvmDialectBuilder`] appending into `module`.
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmDialectBuild`] if `context` does not have the `llvm` dialect loaded.
    pub fn from_existing_module(context: &'c Context, module: Module<'c>) -> OlangResult<Self> {
        Self::with_module_and_verifier(context, module, mlirOperationVerify)
    }

    /// Creates a new [`LlvmDialectBuilder`] with an explicit C-API module verifier function.
    ///
    /// # Arguments
    /// * `context` - Persistent [`Context`] with the `llvm` dialect loaded.
    /// * `verifier` - C-API verifier invoked by [`Self::finish_verified_module`].
    ///
    /// # Returns
    /// Initialized [`LlvmDialectBuilder`].
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmDialectBuild`] if `context` does not have the `llvm` dialect loaded.
    pub fn with_verifier(context: &'c Context, verifier: LlvmOpVerifyFn) -> OlangResult<Self> {
        Self::with_module_and_verifier(context, Module::new(Location::unknown(context)), verifier)
    }

    /// Creates an [`LlvmDialectBuilder`] over an explicit [`Module`] and C-API verifier function.
    ///
    /// # Arguments
    /// * `context` - Persistent [`Context`] with the `llvm` dialect loaded.
    /// * `module` - Target [`Module`] to populate.
    /// * `verifier` - C-API verifier invoked by [`Self::finish_verified_module`].
    ///
    /// # Returns
    /// Initialized [`LlvmDialectBuilder`].
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmDialectBuild`] if `context` does not have the `llvm` dialect loaded.
    fn with_module_and_verifier(
        context: &'c Context,
        module: Module<'c>,
        verifier: LlvmOpVerifyFn,
    ) -> OlangResult<Self> {
        let [
            attr_linkage_external,
            attr_linkage_internal,
            attr_linkage_private,
            attr_linkage_weak_odr,
            attr_cconv_ccc,
            attr_cconv_tailcc,
            attr_cconv_fastcc,
            attr_cconv_win64cc,
            attr_uwtable_sync,
            attr_fastmath_none,
            attr_fastmath_contract,
            attr_tail_none,
            attr_tail_tail,
            attr_tail_musttail,
        ] = parse_cached_llvm_attrs(context)?;
        let loc = Location::unknown(context);
        Ok(Self {
            context,
            module,
            loc,
            ty_i1: IntegerType::new(context, 1).into(),
            ty_i8: IntegerType::new(context, 8).into(),
            ty_i32: IntegerType::new(context, 32).into(),
            ty_i64: IntegerType::new(context, 64).into(),
            ty_f64: Type::float64(context),
            ty_ptr: llvm_type::pointer(context, 0),
            ty_gc_ptr: llvm_type::pointer(context, 1),
            ty_void: llvm_type::void(context),
            attr_linkage_external,
            attr_linkage_internal,
            attr_linkage_private,
            attr_linkage_weak_odr,
            attr_cconv_ccc,
            attr_cconv_tailcc,
            attr_cconv_fastcc,
            attr_cconv_win64cc,
            attr_uwtable_sync,
            attr_fastmath_none,
            attr_fastmath_contract,
            attr_tail_none,
            attr_tail_tail,
            attr_tail_musttail,
            verifier,
            fault: LlvmBuilderFault::None,
        })
    }

    /// Configures deterministic [`LlvmBuilderFault`] injection for unit testing error branches.
    ///
    /// # Arguments
    /// * `fault` - [`LlvmBuilderFault`] mode to activate.
    pub const fn set_fault(&mut self, fault: LlvmBuilderFault) {
        self.fault = fault;
    }

    /// Borrows the underlying `melior` [`Context`].
    ///
    /// # Returns
    /// Shared reference to `self.context`.
    #[must_use]
    pub const fn context(&self) -> &'c Context {
        self.context
    }

    /// Returns the cached `i1` type.
    ///
    /// # Returns
    /// `i1` [`Type`].
    #[must_use]
    pub const fn i1_type(&self) -> Type<'c> {
        self.ty_i1
    }

    /// Returns the cached `i8` type.
    ///
    /// # Returns
    /// `i8` [`Type`].
    #[must_use]
    pub const fn i8_type(&self) -> Type<'c> {
        self.ty_i8
    }

    /// Returns the cached `i32` type.
    ///
    /// # Returns
    /// `i32` [`Type`].
    #[must_use]
    pub const fn i32_type(&self) -> Type<'c> {
        self.ty_i32
    }

    /// Returns the cached `i64` type.
    ///
    /// # Returns
    /// `i64` [`Type`].
    #[must_use]
    pub const fn i64_type(&self) -> Type<'c> {
        self.ty_i64
    }

    /// Returns the cached `f64` type.
    ///
    /// # Returns
    /// `f64` [`Type`].
    #[must_use]
    pub const fn f64_type(&self) -> Type<'c> {
        self.ty_f64
    }

    /// Returns the cached `!llvm.ptr` (address space `0`) opaque pointer type.
    ///
    /// # Returns
    /// `!llvm.ptr` [`Type`].
    #[must_use]
    pub const fn ptr_type(&self) -> Type<'c> {
        self.ty_ptr
    }

    /// Returns the cached `!llvm.ptr<1>` (GC relocateable address space `1`) opaque pointer type.
    ///
    /// # Returns
    /// `!llvm.ptr<1>` [`Type`].
    #[must_use]
    pub const fn gc_ptr_type(&self) -> Type<'c> {
        self.ty_gc_ptr
    }

    /// Returns the cached `!llvm.void` type.
    ///
    /// # Returns
    /// `!llvm.void` [`Type`].
    #[must_use]
    pub const fn void_type(&self) -> Type<'c> {
        self.ty_void
    }

    /// Constructs `!llvm.array<len x elem_ty>`.
    ///
    /// # Arguments
    /// * `elem_ty` - Array element [`Type`].
    /// * `len` - Static element count.
    ///
    /// # Returns
    /// `!llvm.array` [`Type`].
    #[must_use]
    pub fn array_type(&self, elem_ty: Type<'c>, len: u32) -> Type<'c> {
        llvm_type::array(elem_ty, len)
    }

    /// Constructs unpacked literal `!llvm.struct<(fields...)>`.
    ///
    /// # Arguments
    /// * `field_tys` - Ordered struct member [`Type`]s.
    ///
    /// # Returns
    /// `!llvm.struct` [`Type`].
    #[must_use]
    pub fn struct_type(&self, field_tys: &[Type<'c>]) -> Type<'c> {
        llvm_type::r#struct(self.context, field_tys, false)
    }

    /// Resolves a cached `#llvm.linkage<...>` attribute for `linkage`.
    ///
    /// # Arguments
    /// * `linkage` - [`LlvmLinkage`] variant.
    ///
    /// # Returns
    /// Cached [`Attribute`].
    const fn linkage_attr(&self, linkage: LlvmLinkage) -> Attribute<'c> {
        match linkage {
            LlvmLinkage::External => self.attr_linkage_external,
            LlvmLinkage::Internal => self.attr_linkage_internal,
            LlvmLinkage::Private => self.attr_linkage_private,
            LlvmLinkage::WeakOdr => self.attr_linkage_weak_odr,
        }
    }

    /// Collects all top-level symbol names (`sym_name` attributes) present in `self.module`.
    ///
    /// # Returns
    /// Sorted [`BTreeSet`] of top-level global and function symbol names.
    #[must_use]
    pub fn top_level_symbol_names(&self) -> BTreeSet<String> {
        let mut names = BTreeSet::new();
        let mut cur = self.module.body().first_operation();
        while let Some(op) = cur {
            cur = op.next_in_block();
            if let Ok(attr) = op.attribute("sym_name") {
                // SAFETY: Every top-level `sym_name` attribute in MLIR `llvm` / `builtin` modules
                // is an `MlirStringAttr` backed by `sr.length` contiguous bytes in `self.context`.
                let bytes = unsafe {
                    let sr = mlirStringAttrGetValue(attr.to_raw());
                    std::slice::from_raw_parts(sr.data.cast::<u8>(), sr.length)
                };
                let _ = names.insert(String::from_utf8_lossy(bytes).into_owned());
            }
        }
        names
    }

    /// Removes an uninitialized external `llvm.mlir.global` or declaration-only `llvm.func` stub
    /// named `sym_name` if present.
    ///
    /// Used when appending `@olang_global_*` / `@olang_prim_*` `weak_odr` wrapper functions to a
    /// module that previously emitted an external placeholder or function declaration for the same symbol.
    ///
    /// # Arguments
    /// * `sym_name` - Target global or external function symbol name (without `@`).
    pub fn remove_external_global_stub(&self, sym_name: &str) {
        let mut cur = self.module.body().first_operation();
        while let Some(op) = cur {
            cur = op.next_in_block();
            let is_uninit_global =
                op.attribute("global_type").is_ok() && op.attribute("value").is_err();
            let is_extern_func = op.attribute("function_type").is_ok()
                && op.region(0).is_ok_and(|r| r.first_block().is_none());
            if is_uninit_global || is_extern_func {
                let matches_target = op.attribute("sym_name").is_ok_and(|attr| {
                    // SAFETY: `sym_name` on `llvm.mlir.global` / `llvm.func` is an `MlirStringAttr` owned by `self.context`.
                    unsafe {
                        let sr = mlirStringAttrGetValue(attr.to_raw());
                        std::slice::from_raw_parts(sr.data.cast::<u8>(), sr.length)
                            == sym_name.as_bytes()
                    }
                });
                if matches_target {
                    // SAFETY: `op` is a live top-level declaration with zero SSA results,
                    // safe to unlink from `self.module.body()` and destroy after advancing `cur`.
                    unsafe {
                        let raw = op.to_raw();
                        mlirOperationRemoveFromParent(raw);
                        mlirOperationDestroy(raw);
                    }
                }
            }
        }
    }

    /// Resolves a cached `#llvm.cconv<...>` attribute for `call_conv`.
    ///
    /// # Arguments
    /// * `call_conv` - [`LlvmCallingConv`] variant.
    ///
    /// # Returns
    /// Cached [`Attribute`].
    const fn cconv_attr(&self, call_conv: LlvmCallingConv) -> Attribute<'c> {
        match call_conv {
            LlvmCallingConv::Ccc => self.attr_cconv_ccc,
            LlvmCallingConv::TailCc => self.attr_cconv_tailcc,
            LlvmCallingConv::FastCc => self.attr_cconv_fastcc,
            LlvmCallingConv::Win64Cc => self.attr_cconv_win64cc,
        }
    }

    /// Resolves a cached `#llvm.fastmath<...>` attribute for `mode`.
    ///
    /// # Arguments
    /// * `mode` - [`FastMathMode`] variant.
    ///
    /// # Returns
    /// Cached [`Attribute`].
    const fn fastmath_attr(&self, mode: FastMathMode) -> Attribute<'c> {
        match mode {
            FastMathMode::Strict => self.attr_fastmath_none,
            FastMathMode::Contract => self.attr_fastmath_contract,
        }
    }

    /// Resolves a cached `#llvm.tailcallkind<...>` attribute for `tail_kind`.
    ///
    /// # Arguments
    /// * `tail_kind` - [`LlvmTailKind`] variant.
    ///
    /// # Returns
    /// Cached [`Attribute`].
    const fn tail_attr(&self, tail_kind: LlvmTailKind) -> Attribute<'c> {
        match tail_kind {
            LlvmTailKind::None => self.attr_tail_none,
            LlvmTailKind::Tail => self.attr_tail_tail,
            LlvmTailKind::MustTail => self.attr_tail_musttail,
        }
    }

    /// Finalizes `builder` into an [`Operation`], injecting failure when [`LlvmBuilderFault::FailOpBuild`] is set.
    ///
    /// # Arguments
    /// * `op_name` - Diagnostic operation name.
    /// * `builder` - Configured [`OperationBuilder`].
    ///
    /// # Returns
    /// Constructed [`Operation`].
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmDialectBuild`] if `OperationBuilder::build` fails.
    fn build_llvm_op(
        &self,
        op_name: &str,
        builder: OperationBuilder<'c>,
    ) -> OlangResult<Operation<'c>> {
        let builder = if self.fault == LlvmBuilderFault::FailOpBuild {
            OperationBuilder::new("llvm.return", self.loc).enable_result_type_inference()
        } else {
            builder
        };
        builder.build().map_err(|err| OlangError::LlvmDialectBuild {
            operation: op_name.to_owned(),
            reason: err.to_string(),
        })
    }

    /// Builds a top-level operation (`llvm.func` or `llvm.mlir.global`) and appends it to `self.module`.
    ///
    /// # Arguments
    /// * `op_name` - Diagnostic operation name.
    /// * `builder` - Configured [`OperationBuilder`].
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmDialectBuild`] if operation construction fails.
    fn append_module_op(&self, op_name: &str, builder: OperationBuilder<'c>) -> OlangResult<()> {
        self.build_llvm_op(op_name, builder).map(|op| {
            let _ = self.module.body().append_operation(op);
        })
    }

    /// Builds a zero-result instruction and appends it to `block`.
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `op_name` - Diagnostic operation name.
    /// * `builder` - Configured [`OperationBuilder`].
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmDialectBuild`] if operation construction fails.
    fn append_op0(
        &self,
        block: &Block<'c>,
        op_name: &str,
        builder: OperationBuilder<'c>,
    ) -> OlangResult<()> {
        self.build_llvm_op(op_name, builder).map(|op| {
            let _ = block.append_operation(op);
        })
    }

    /// Builds a single-result instruction, appends it to `block`, and returns result `0`.
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `op_name` - Diagnostic operation name.
    /// * `builder` - Configured [`OperationBuilder`].
    ///
    /// # Returns
    /// Resulting SSA [`Value`].
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmDialectBuild`] if operation construction or result extraction fails.
    fn append_op1<'b>(
        &self,
        block: &'b Block<'c>,
        op_name: &str,
        builder: OperationBuilder<'c>,
    ) -> OlangResult<Value<'c, 'b>> {
        let op = self.build_llvm_op(op_name, builder)?;
        let op_ref = block.append_operation(op);
        let idx = if self.fault == LlvmBuilderFault::FailResultExtract {
            usize::MAX
        } else {
            0
        };
        op_ref
            .result(idx)
            .map(Value::from)
            .map_err(|err| OlangError::LlvmDialectBuild {
                operation: op_name.to_owned(),
                reason: err.to_string(),
            })
    }

    /// Consumes this builder, runs `mlirOperationVerify` (via `self.verifier`), and returns the verified [`Module`].
    ///
    /// # Returns
    /// Verified in-memory `melior::ir::Module<'c>`.
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmDialectBuild`] if the assembled MLIR `llvm` module fails verification.
    pub fn finish_verified_module(self) -> OlangResult<Module<'c>> {
        // SAFETY: `self.module.as_operation().to_raw()` is a live, valid `MlirOperation` owned by `self.module`.
        let ok = unsafe { (self.verifier)(self.module.as_operation().to_raw()) };
        if !ok {
            return Err(OlangError::LlvmDialectBuild {
                operation: String::from("builtin.module"),
                reason: String::from("assembled LLVM dialect module failed mlirOperationVerify"),
            });
        }
        Ok(self.module)
    }
}
