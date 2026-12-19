// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Strongly typed in-memory MLIR `llvm` dialect builder over `melior` and `mlir-sys` C APIs.
//!
//! Constructs verified `melior::ir::Module` instances directly inside a borrowed
//! [`melior::Context`] (such as [`crate::PersistentMlirSession::context`]) without
//! serializing or re-parsing multi-megabyte textual MLIR strings.

use olang_types::GcLeafStatus;
pub use olang_types::compiler::LlvmCallingConv;

/// Deterministic fault-injection selector on [`LlvmDialectBuilder`] for 100% branch test coverage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LlvmBuilderFault {
    /// Normal operation with zero injected faults.
    #[default]
    None,
    /// Force `OperationBuilder::build` to return `Err` for operation error-path verification.
    FailOpBuild,
    /// Force `OperationRef::result` extraction to return `Err` via out-of-range result index.
    FailResultExtract,
}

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

/// Native `melior` + `mlir-sys` in-memory `llvm` dialect builder implementation.
#[cfg(all(feature = "melior-backend", not(target_arch = "wasm32")))]
mod melior_llvm_impl {
    use std::collections::BTreeSet;

    use melior::{
        Context,
        dialect::llvm::r#type as llvm_type,
        ir::{
            Attribute, AttributeLike as _, Block, BlockLike, Identifier, Location, Module,
            Operation, Region, RegionLike as _, Type, TypeLike, Value, ValueLike,
            attribute::{
                ArrayAttribute, DenseElementsAttribute, DenseI32ArrayAttribute,
                FlatSymbolRefAttribute, FloatAttribute, IntegerAttribute, StringAttribute,
                TypeAttribute,
            },
            operation::{OperationBuilder, OperationLike as _},
            r#type::{IntegerType, RankedTensorType},
        },
    };
    use mlir_sys::{
        MlirOperation, mlirAttributeGetNull, mlirDenseElementsAttrRawBufferGet,
        mlirOperationDestroy, mlirOperationRemoveFromParent, mlirOperationVerify,
        mlirRankedTensorTypeGet, mlirStringAttrGetValue,
    };
    use olang_error::{OlangError, OlangResult};
    use olang_types::GcLeafStatus;
    use olang_types::compiler::LlvmCallingConv;

    use super::{
        FastMathMode, LlvmAtomicBinOp, LlvmAtomicOrdering, LlvmBuilderFault, LlvmColdness,
        LlvmFcmpPred, LlvmFloatBinOp, LlvmFramePointer, LlvmFuncConfig, LlvmFuncGcStrategy,
        LlvmGepBounds, LlvmGlobalConfig, LlvmGlobalMutability, LlvmIcmpPred, LlvmLinkage,
        LlvmTailKind, LlvmUwTableMode,
    };
    use crate::builder::{AttrFlag, LlvmIntBinOp};

    /// Low-level C-API verifier function signature invoked by [`LlvmDialectBuilder::finish_verified_module`].
    pub type LlvmOpVerifyFn = unsafe extern "C" fn(MlirOperation) -> bool;

    /// Required LLVM dialect enum attributes pre-parsed once per [`LlvmDialectBuilder`].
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
    fn parse_cached_llvm_attrs(context: &Context) -> OlangResult<[Attribute<'_>; 14]> {
        let placeholder = Attribute::unit(context);
        let mut out = [placeholder; 14];
        for (slot, syntax) in out.iter_mut().zip(REQUIRED_LLVM_ATTR_SYNTAXES) {
            *slot =
                Attribute::parse(context, syntax).ok_or_else(|| OlangError::LlvmDialectBuild {
                    operation: String::from("LlvmDialectBuilder::new_module"),
                    reason: format!("failed to parse LLVM dialect attribute '{syntax}'"),
                })?;
        }
        Ok(out)
    }

    /// Typed in-memory MLIR `llvm` dialect module, global, function, and instruction builder.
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

    impl std::fmt::Debug for LlvmDialectBuilder<'_> {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("LlvmDialectBuilder")
                .field("fault", &self.fault)
                .finish_non_exhaustive()
        }
    }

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
            Self::with_module_and_verifier(
                context,
                Module::new(Location::unknown(context)),
                verifier,
            )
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
        fn append_module_op(
            &self,
            op_name: &str,
            builder: OperationBuilder<'c>,
        ) -> OlangResult<()> {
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

        /// Declares an external (bodyless) `llvm.func` symbol in the module.
        ///
        /// # Arguments
        /// * `sym_name` - Unmangled external symbol name (without `@`).
        /// * `param_types` - Ordered parameter [`Type`]s.
        /// * `ret_type` - Return [`Type`], or `None` for `!llvm.void`.
        /// * `gc_leaf` - [`GcLeafStatus`] (`GcLeaf` attaches `passthrough = ["gc-leaf-function"]`).
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if `llvm.func` construction fails.
        pub fn declare_external_func(
            &self,
            sym_name: &str,
            param_types: &[Type<'c>],
            ret_type: Option<Type<'c>>,
            gc_leaf: GcLeafStatus,
        ) -> OlangResult<()> {
            self.declare_external_func_with_cconv(
                sym_name,
                param_types,
                ret_type,
                gc_leaf,
                LlvmCallingConv::Ccc,
            )
        }

        /// Declares an external (bodyless) `llvm.func` symbol with an explicit [`LlvmCallingConv`].
        ///
        /// # Arguments
        /// * `sym_name` - Unmangled external symbol name (without `@`).
        /// * `param_types` - Ordered parameter [`Type`]s.
        /// * `ret_type` - Return [`Type`], or `None` for `!llvm.void`.
        /// * `gc_leaf` - [`GcLeafStatus`] (`GcLeaf` attaches `passthrough = ["gc-leaf-function"]`).
        /// * `call_conv` - Calling convention (`Ccc`, `TailCc`, `FastCc`, or `Win64Cc`).
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if `llvm.func` construction fails.
        pub fn declare_external_func_with_cconv(
            &self,
            sym_name: &str,
            param_types: &[Type<'c>],
            ret_type: Option<Type<'c>>,
            gc_leaf: GcLeafStatus,
            call_conv: LlvmCallingConv,
        ) -> OlangResult<()> {
            let cfg = LlvmFuncConfig {
                linkage: LlvmLinkage::External,
                call_conv,
                uwtable: LlvmUwTableMode::None,
                gc_strategy: LlvmFuncGcStrategy::None,
                gc_leaf,
                coldness: LlvmColdness::Default,
                frame_pointer: LlvmFramePointer::None,
            };
            self.define_func(sym_name, param_types, ret_type, cfg, Region::new())
        }

        /// Declares an external `WebAssembly` imported `llvm.func` attaching `wasm-import-module` and `wasm-import-name`.
        ///
        /// # Arguments
        /// * `sym_name` - Local `llvm.func` symbol name (without `@`).
        /// * `param_types` - Ordered parameter [`Type`]s.
        /// * `ret_type` - Return [`Type`], or `None` for `!llvm.void`.
        /// * `import_module` - `WebAssembly` import module namespace (e.g. `"env"`).
        /// * `import_name` - `WebAssembly` import field name (e.g. `"host_fn"`).
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if `llvm.func` construction fails.
        pub fn declare_external_wasm_import(
            &self,
            sym_name: &str,
            param_types: &[Type<'c>],
            ret_type: Option<Type<'c>>,
            import_module: &str,
            import_name: &str,
        ) -> OlangResult<()> {
            let pairs = [
                ("wasm-import-module", import_module),
                ("wasm-import-name", import_name),
            ];
            self.define_func_with_passthrough(
                sym_name,
                param_types,
                ret_type,
                LlvmFuncConfig::default(),
                &pairs,
                Region::new(),
            )
        }

        /// Defines (or declares when `region` is empty) an `llvm.func` with linkage, GC, cold, and frame-pointer attributes.
        ///
        /// # Arguments
        /// * `sym_name` - Function symbol name (without `@`).
        /// * `param_types` - Ordered parameter [`Type`]s.
        /// * `ret_type` - Return [`Type`], or `None` for `!llvm.void`.
        /// * `config` - [`LlvmFuncConfig`] controlling linkage, `garbageCollector`, `"gc-leaf-function"`, `cold`, and `"frame-pointer"`.
        /// * `region` - Populated CFG body [`Region`] (or empty [`Region`] for external declarations).
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if `llvm.func` construction fails.
        pub fn define_func(
            &self,
            sym_name: &str,
            param_types: &[Type<'c>],
            ret_type: Option<Type<'c>>,
            config: LlvmFuncConfig,
            region: Region<'c>,
        ) -> OlangResult<()> {
            self.define_func_with_passthrough(sym_name, param_types, ret_type, config, &[], region)
        }

        /// Defines (or declares when `region` is empty) an `llvm.func` with extra `[key, value]` passthrough pairs.
        ///
        /// # Arguments
        /// * `sym_name` - Function symbol name (without `@`).
        /// * `param_types` - Ordered parameter [`Type`]s.
        /// * `ret_type` - Return [`Type`], or `None` for `!llvm.void`.
        /// * `config` - [`LlvmFuncConfig`] controlling linkage, calling convention, `uwtable`, and GC attributes.
        /// * `extra_passthrough_pairs` - Additional `[key, value]` string pairs (e.g. `("wasm-export-name", "run")`).
        /// * `region` - Populated CFG body [`Region`] (or empty [`Region`] for external declarations).
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if `llvm.func` construction fails.
        pub fn define_func_with_passthrough(
            &self,
            sym_name: &str,
            param_types: &[Type<'c>],
            ret_type: Option<Type<'c>>,
            config: LlvmFuncConfig,
            extra_passthrough_pairs: &[(&str, &str)],
            region: Region<'c>,
        ) -> OlangResult<()> {
            let ret = ret_type.unwrap_or(self.ty_void);
            let fn_ty = llvm_type::function(ret, param_types, false);
            let unnamed_code = match config.linkage {
                LlvmLinkage::WeakOdr => 2_i64,
                LlvmLinkage::External | LlvmLinkage::Internal | LlvmLinkage::Private => 0_i64,
            };
            let unnamed_i64: Attribute<'c> =
                IntegerAttribute::new(self.ty_i64, unnamed_code).into();
            let zero_i64: Attribute<'c> = IntegerAttribute::new(self.ty_i64, 0).into();
            let mut attrs: Vec<(Identifier<'c>, Attribute<'c>)> = vec![
                (
                    Identifier::new(self.context, "sym_name"),
                    StringAttribute::new(self.context, sym_name).into(),
                ),
                (
                    Identifier::new(self.context, "function_type"),
                    TypeAttribute::new(fn_ty).into(),
                ),
                (
                    Identifier::new(self.context, "linkage"),
                    self.linkage_attr(config.linkage),
                ),
                (
                    Identifier::new(self.context, "CConv"),
                    self.cconv_attr(config.call_conv),
                ),
                (Identifier::new(self.context, "unnamed_addr"), unnamed_i64),
                (Identifier::new(self.context, "visibility_"), zero_i64),
            ];

            match config.uwtable {
                LlvmUwTableMode::None => {}
                LlvmUwTableMode::SyncUwTable => {
                    attrs.push((
                        Identifier::new(self.context, "uwtable_kind"),
                        self.attr_uwtable_sync,
                    ));
                }
            }

            match config.gc_strategy {
                LlvmFuncGcStrategy::None => {}
                LlvmFuncGcStrategy::StatepointExample => {
                    attrs.push((
                        Identifier::new(self.context, "garbageCollector"),
                        StringAttribute::new(self.context, "statepoint-example").into(),
                    ));
                }
            }

            let passthrough = self.collect_func_passthrough_attrs(config, extra_passthrough_pairs);
            if !passthrough.is_empty() {
                attrs.push((
                    Identifier::new(self.context, "passthrough"),
                    ArrayAttribute::new(self.context, &passthrough).into(),
                ));
            }

            self.append_module_op(
                "llvm.func",
                OperationBuilder::new("llvm.func", self.loc)
                    .add_attributes(&attrs)
                    .add_regions([region]),
            )
        }

        /// Collects `passthrough` attributes (`"gc-leaf-function"`, `"cold"`, `"frame-pointer"`, and custom pairs).
        ///
        /// # Arguments
        /// * `config` - [`LlvmFuncConfig`] carrying leaf, coldness, and frame-pointer policies.
        /// * `extra_pairs` - Additional `[key, value]` string pairs.
        ///
        /// # Returns
        /// Ordered `passthrough` [`Attribute`] vector.
        fn collect_func_passthrough_attrs(
            &self,
            config: LlvmFuncConfig,
            extra_pairs: &[(&str, &str)],
        ) -> Vec<Attribute<'c>> {
            let mut passthrough: Vec<Attribute<'c>> = Vec::new();
            match config.gc_leaf {
                GcLeafStatus::GcLeaf => {
                    passthrough.push(StringAttribute::new(self.context, "gc-leaf-function").into());
                }
                GcLeafStatus::MayTriggerGc => {}
            }
            match config.coldness {
                LlvmColdness::Default => {}
                LlvmColdness::Cold => {
                    passthrough.push(StringAttribute::new(self.context, "cold").into());
                }
            }
            match config.frame_pointer {
                LlvmFramePointer::None => {}
                LlvmFramePointer::NonLeaf => {
                    let pair = [
                        StringAttribute::new(self.context, "frame-pointer").into(),
                        StringAttribute::new(self.context, "non-leaf").into(),
                    ];
                    passthrough.push(ArrayAttribute::new(self.context, &pair).into());
                }
                LlvmFramePointer::All => {
                    let pair = [
                        StringAttribute::new(self.context, "frame-pointer").into(),
                        StringAttribute::new(self.context, "all").into(),
                    ];
                    passthrough.push(ArrayAttribute::new(self.context, &pair).into());
                }
            }
            for &(key, val) in extra_pairs {
                let pair = [
                    StringAttribute::new(self.context, key).into(),
                    StringAttribute::new(self.context, val).into(),
                ];
                passthrough.push(ArrayAttribute::new(self.context, &pair).into());
            }
            passthrough
        }

        /// Emits an `llvm.mlir.global` helper shared by byte and `i64` array global builders.
        ///
        /// # Arguments
        /// * `sym_name` - Global symbol name (without `@`).
        /// * `global_type` - `!llvm.array<N x T>` [`Type`].
        /// * `value_attr` - Dense tensor initializer [`Attribute`].
        /// * `config` - [`LlvmGlobalConfig`] linkage, mutability, and alignment.
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if `llvm.mlir.global` construction fails.
        fn emit_dense_global(
            &self,
            sym_name: &str,
            global_type: Type<'c>,
            value_attr: Attribute<'c>,
            config: LlvmGlobalConfig,
        ) -> OlangResult<()> {
            let zero_i32: Attribute<'c> = IntegerAttribute::new(self.ty_i32, 0).into();
            let zero_i64: Attribute<'c> = IntegerAttribute::new(self.ty_i64, 0).into();
            let mut attrs: Vec<(Identifier<'c>, Attribute<'c>)> = vec![
                (
                    Identifier::new(self.context, "sym_name"),
                    StringAttribute::new(self.context, sym_name).into(),
                ),
                (
                    Identifier::new(self.context, "global_type"),
                    TypeAttribute::new(global_type).into(),
                ),
                (
                    Identifier::new(self.context, "linkage"),
                    self.linkage_attr(config.linkage),
                ),
                (Identifier::new(self.context, "addr_space"), zero_i32),
                (Identifier::new(self.context, "unnamed_addr"), zero_i64),
                (Identifier::new(self.context, "visibility_"), zero_i64),
                (Identifier::new(self.context, "value"), value_attr),
            ];
            match config.mutability {
                LlvmGlobalMutability::Constant => {
                    attrs.push((
                        Identifier::new(self.context, "constant"),
                        Attribute::unit(self.context),
                    ));
                }
                LlvmGlobalMutability::Mutable => {}
            }
            if config.alignment > 0 {
                let align_i64 = i64::try_from(config.alignment).unwrap_or(i64::MAX);
                attrs.push((
                    Identifier::new(self.context, "alignment"),
                    IntegerAttribute::new(self.ty_i64, align_i64).into(),
                ));
            }
            self.append_module_op(
                "llvm.mlir.global",
                OperationBuilder::new("llvm.mlir.global", self.loc)
                    .add_attributes(&attrs)
                    .add_regions([Region::new()]),
            )
        }

        /// Emits a scalar `i64` `llvm.mlir.global` initialized with `init_value`.
        ///
        /// # Arguments
        /// * `sym_name` - Global symbol name (without `@`).
        /// * `init_value` - Initial 64-bit integer scalar value.
        /// * `config` - [`LlvmGlobalConfig`] linkage, mutability, and alignment.
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if `llvm.mlir.global` construction fails.
        pub fn define_global_i64(
            &self,
            sym_name: &str,
            init_value: i64,
            config: LlvmGlobalConfig,
        ) -> OlangResult<()> {
            let val_attr: Attribute<'c> = IntegerAttribute::new(self.ty_i64, init_value).into();
            self.emit_dense_global(sym_name, self.ty_i64, val_attr, config)
        }

        /// Emits an uninitialized external `llvm.mlir.global` symbol declaration.
        ///
        /// # Arguments
        /// * `sym_name` - External global symbol name (without `@`).
        /// * `global_type` - Declared global storage [`Type`] (e.g. `i8` or `i64`).
        /// * `mutability` - [`LlvmGlobalMutability`] (`Constant` or `Mutable`).
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if `llvm.mlir.global` construction fails.
        pub fn declare_external_global(
            &self,
            sym_name: &str,
            global_type: Type<'c>,
            mutability: LlvmGlobalMutability,
        ) -> OlangResult<()> {
            let zero_i32: Attribute<'c> = IntegerAttribute::new(self.ty_i32, 0).into();
            let zero_i64: Attribute<'c> = IntegerAttribute::new(self.ty_i64, 0).into();
            let mut attrs: Vec<(Identifier<'c>, Attribute<'c>)> = vec![
                (
                    Identifier::new(self.context, "sym_name"),
                    StringAttribute::new(self.context, sym_name).into(),
                ),
                (
                    Identifier::new(self.context, "global_type"),
                    TypeAttribute::new(global_type).into(),
                ),
                (
                    Identifier::new(self.context, "linkage"),
                    self.attr_linkage_external,
                ),
                (Identifier::new(self.context, "addr_space"), zero_i32),
                (Identifier::new(self.context, "unnamed_addr"), zero_i64),
                (Identifier::new(self.context, "visibility_"), zero_i64),
            ];
            match mutability {
                LlvmGlobalMutability::Constant => {
                    attrs.push((
                        Identifier::new(self.context, "constant"),
                        Attribute::unit(self.context),
                    ));
                }
                LlvmGlobalMutability::Mutable => {}
            }
            self.append_module_op(
                "llvm.mlir.global",
                OperationBuilder::new("llvm.mlir.global", self.loc)
                    .add_attributes(&attrs)
                    .add_regions([Region::new()]),
            )
        }

        /// Emits an `llvm.mlir.global` initialized with raw `[N x i8]` bytes (`dense<...> : tensor<Nxi8>`).
        ///
        /// # Arguments
        /// * `sym_name` - Global symbol name (without `@`).
        /// * `bytes` - Raw byte slice payload.
        /// * `config` - [`LlvmGlobalConfig`] linkage, mutability, and alignment.
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if `llvm.mlir.global` construction fails.
        pub fn emit_global_bytes(
            &self,
            sym_name: &str,
            bytes: &[u8],
            config: LlvmGlobalConfig,
        ) -> OlangResult<()> {
            let array_count = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
            let tensor_dim = i64::try_from(bytes.len()).unwrap_or(i64::MAX);
            let global_ty = llvm_type::array(self.ty_i8, array_count);
            // SAFETY: `self.ty_i8` belongs to `self.context`, `&tensor_dim` has length 1, and `bytes`
            // points to `bytes.len()` contiguous initialized `u8` bytes.
            let dense_attr = unsafe {
                let tensor_ty = mlirRankedTensorTypeGet(
                    1,
                    &raw const tensor_dim,
                    self.ty_i8.to_raw(),
                    mlirAttributeGetNull(),
                );
                Attribute::from_raw(mlirDenseElementsAttrRawBufferGet(
                    tensor_ty,
                    bytes.len(),
                    bytes.as_ptr().cast(),
                ))
            };
            self.emit_dense_global(sym_name, global_ty, dense_attr, config)
        }

        /// Emits an `llvm.mlir.global` initialized with `[N x i64]` words (`dense<...> : tensor<Nxi64>`).
        ///
        /// # Arguments
        /// * `sym_name` - Global symbol name (without `@`).
        /// * `words` - 64-bit word slice payload (e.g. static OCaml block header + immediate fields).
        /// * `config` - [`LlvmGlobalConfig`] linkage, mutability, and alignment.
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if `llvm.mlir.global` construction fails.
        pub fn emit_global_i64_array(
            &self,
            sym_name: &str,
            words: &[i64],
            config: LlvmGlobalConfig,
        ) -> OlangResult<()> {
            let array_count = u32::try_from(words.len()).unwrap_or(u32::MAX);
            let tensor_dim = i64::try_from(words.len()).unwrap_or(i64::MAX);
            let global_ty = llvm_type::array(self.ty_i64, array_count);
            let byte_len = words.len().saturating_mul(size_of::<i64>());
            // SAFETY: `self.ty_i64` belongs to `self.context`, `&tensor_dim` has length 1, and `words`
            // points to `byte_len` contiguous initialized native-endian bytes.
            let dense_attr = unsafe {
                let tensor_ty = mlirRankedTensorTypeGet(
                    1,
                    &raw const tensor_dim,
                    self.ty_i64.to_raw(),
                    mlirAttributeGetNull(),
                );
                Attribute::from_raw(mlirDenseElementsAttrRawBufferGet(
                    tensor_ty,
                    byte_len,
                    words.as_ptr().cast(),
                ))
            };
            self.emit_dense_global(sym_name, global_ty, dense_attr, config)
        }

        /// Emits `llvm.mlir.constant` producing an `i1` boolean scalar.
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `flag` - [`AttrFlag`] value (`Disabled` = `0`, `Enabled` = `1`).
        ///
        /// # Returns
        /// `i1` SSA [`Value`].
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn const_i1<'b>(
            &self,
            block: &'b Block<'c>,
            flag: AttrFlag,
        ) -> OlangResult<Value<'c, 'b>> {
            let val_attr: Attribute<'c> =
                IntegerAttribute::new(self.ty_i1, flag.as_bit_i64()).into();
            self.append_op1(
                block,
                "llvm.mlir.constant",
                OperationBuilder::new("llvm.mlir.constant", self.loc)
                    .add_attributes(&[(Identifier::new(self.context, "value"), val_attr)])
                    .add_results(&[self.ty_i1]),
            )
        }

        /// Emits `llvm.mlir.constant` producing an `i32` integer scalar.
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `val` - 32-bit signed integer immediate.
        ///
        /// # Returns
        /// `i32` SSA [`Value`].
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn const_i32<'b>(&self, block: &'b Block<'c>, val: i32) -> OlangResult<Value<'c, 'b>> {
            let val_attr: Attribute<'c> = IntegerAttribute::new(self.ty_i32, i64::from(val)).into();
            self.append_op1(
                block,
                "llvm.mlir.constant",
                OperationBuilder::new("llvm.mlir.constant", self.loc)
                    .add_attributes(&[(Identifier::new(self.context, "value"), val_attr)])
                    .add_results(&[self.ty_i32]),
            )
        }

        /// Emits `llvm.mlir.constant` producing an `i64` integer scalar.
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `val` - 64-bit signed integer immediate.
        ///
        /// # Returns
        /// `i64` SSA [`Value`].
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn const_i64<'b>(&self, block: &'b Block<'c>, val: i64) -> OlangResult<Value<'c, 'b>> {
            let val_attr: Attribute<'c> = IntegerAttribute::new(self.ty_i64, val).into();
            self.append_op1(
                block,
                "llvm.mlir.constant",
                OperationBuilder::new("llvm.mlir.constant", self.loc)
                    .add_attributes(&[(Identifier::new(self.context, "value"), val_attr)])
                    .add_results(&[self.ty_i64]),
            )
        }

        /// Emits `llvm.mlir.constant` producing an IEEE-754 `f64` scalar.
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `val` - `f64` floating-point immediate.
        ///
        /// # Returns
        /// `f64` SSA [`Value`].
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn const_f64<'b>(&self, block: &'b Block<'c>, val: f64) -> OlangResult<Value<'c, 'b>> {
            let val_attr: Attribute<'c> =
                FloatAttribute::new(self.context, self.ty_f64, val).into();
            self.append_op1(
                block,
                "llvm.mlir.constant",
                OperationBuilder::new("llvm.mlir.constant", self.loc)
                    .add_attributes(&[(Identifier::new(self.context, "value"), val_attr)])
                    .add_results(&[self.ty_f64]),
            )
        }

        /// Emits `llvm.mlir.zero` producing a null pointer of `ptr_ty` (`!llvm.ptr` or `!llvm.ptr<1>`).
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `ptr_ty` - Target pointer [`Type`].
        ///
        /// # Returns
        /// Null pointer SSA [`Value`].
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn null_ptr<'b>(
            &self,
            block: &'b Block<'c>,
            ptr_ty: Type<'c>,
        ) -> OlangResult<Value<'c, 'b>> {
            self.append_op1(
                block,
                "llvm.mlir.zero",
                OperationBuilder::new("llvm.mlir.zero", self.loc).add_results(&[ptr_ty]),
            )
        }

        /// Emits `llvm.mlir.undef` producing an uninitialized SSA value of `val_ty`.
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `val_ty` - Result [`Type`].
        ///
        /// # Returns
        /// `undef` SSA [`Value`].
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn undef_val<'b>(
            &self,
            block: &'b Block<'c>,
            val_ty: Type<'c>,
        ) -> OlangResult<Value<'c, 'b>> {
            self.append_op1(
                block,
                "llvm.mlir.undef",
                OperationBuilder::new("llvm.mlir.undef", self.loc).add_results(&[val_ty]),
            )
        }

        /// Emits `llvm.mlir.addressof @global_name` producing a pointer of `ptr_ty`.
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `global_name` - Referenced `llvm.mlir.global` symbol name (without `@`).
        /// * `ptr_ty` - Resulting pointer [`Type`] (`!llvm.ptr` or `!llvm.ptr<1>`).
        ///
        /// # Returns
        /// Global address SSA [`Value`].
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn addressof_global<'b>(
            &self,
            block: &'b Block<'c>,
            global_name: &str,
            ptr_ty: Type<'c>,
        ) -> OlangResult<Value<'c, 'b>> {
            let sym_attr: Attribute<'c> =
                FlatSymbolRefAttribute::new(self.context, global_name).into();
            self.append_op1(
                block,
                "llvm.mlir.addressof",
                OperationBuilder::new("llvm.mlir.addressof", self.loc)
                    .add_attributes(&[(Identifier::new(self.context, "global_name"), sym_attr)])
                    .add_results(&[ptr_ty]),
            )
        }

        /// Emits `llvm.alloca %count x elem_ty {alignment = ...}` returning `!llvm.ptr`.
        ///
        /// # Arguments
        /// * `block` - Destination entry [`Block`].
        /// * `elem_ty` - Allocated element [`Type`] (e.g. `i64`).
        /// * `count` - Dynamic or constant integer array length [`Value`].
        /// * `alignment` - Byte alignment (`0` omits explicit alignment attribute; typically `8`).
        ///
        /// # Returns
        /// Stack allocation `!llvm.ptr` SSA [`Value`].
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn alloca_array<'b>(
            &self,
            block: &'b Block<'c>,
            elem_ty: Type<'c>,
            count: Value<'c, 'b>,
            alignment: u64,
        ) -> OlangResult<Value<'c, 'b>> {
            let mut attrs: Vec<(Identifier<'c>, Attribute<'c>)> = vec![(
                Identifier::new(self.context, "elem_type"),
                TypeAttribute::new(elem_ty).into(),
            )];
            if alignment > 0 {
                let align_i64 = i64::try_from(alignment).unwrap_or(i64::MAX);
                attrs.push((
                    Identifier::new(self.context, "alignment"),
                    IntegerAttribute::new(self.ty_i64, align_i64).into(),
                ));
            }
            self.append_op1(
                block,
                "llvm.alloca",
                OperationBuilder::new("llvm.alloca", self.loc)
                    .add_operands(&[count])
                    .add_attributes(&attrs)
                    .add_results(&[self.ty_ptr]),
            )
        }

        /// Emits `llvm.getelementptr` over `elem_ty` with dynamic SSA `indices` and `bounds` flags.
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `elem_ty` - Pointee element [`Type`] (`i64` or `f64`).
        /// * `base_ptr` - Base `!llvm.ptr` or `!llvm.ptr<1>` [`Value`].
        /// * `indices` - Dynamic SSA index [`Value`] slice.
        /// * `bounds` - [`LlvmGepBounds`] (`Unchecked` or `InBounds`).
        ///
        /// # Returns
        /// Offset pointer [`Value`] preserving `base_ptr`'s address space.
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        fn gep_elem<'b>(
            &self,
            block: &'b Block<'c>,
            elem_ty: Type<'c>,
            base_ptr: Value<'c, 'b>,
            indices: &[Value<'c, 'b>],
            bounds: LlvmGepBounds,
        ) -> OlangResult<Value<'c, 'b>> {
            let mut operands = Vec::with_capacity(indices.len().saturating_add(1));
            operands.push(base_ptr);
            operands.extend_from_slice(indices);
            let raw_dyn = vec![i32::MIN; indices.len()];
            let nowrap_code: i64 = match bounds {
                LlvmGepBounds::Unchecked => 0,
                LlvmGepBounds::InBounds => 3,
            };
            let attrs: [(Identifier<'c>, Attribute<'c>); 3] = [
                (
                    Identifier::new(self.context, "elem_type"),
                    TypeAttribute::new(elem_ty).into(),
                ),
                (
                    Identifier::new(self.context, "noWrapFlags"),
                    IntegerAttribute::new(self.ty_i32, nowrap_code).into(),
                ),
                (
                    Identifier::new(self.context, "rawConstantIndices"),
                    DenseI32ArrayAttribute::new(self.context, &raw_dyn).into(),
                ),
            ];
            self.append_op1(
                block,
                "llvm.getelementptr",
                OperationBuilder::new("llvm.getelementptr", self.loc)
                    .add_operands(&operands)
                    .add_attributes(&attrs)
                    .add_results(&[base_ptr.r#type()]),
            )
        }

        /// Emits `llvm.getelementptr` with `i64` element stride.
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `base_ptr` - Base `!llvm.ptr` or `!llvm.ptr<1>` [`Value`].
        /// * `indices` - Dynamic SSA index [`Value`] slice.
        /// * `bounds` - [`LlvmGepBounds`] (`Unchecked` or `InBounds`).
        ///
        /// # Returns
        /// Offset pointer [`Value`].
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn gep_i64<'b>(
            &self,
            block: &'b Block<'c>,
            base_ptr: Value<'c, 'b>,
            indices: &[Value<'c, 'b>],
            bounds: LlvmGepBounds,
        ) -> OlangResult<Value<'c, 'b>> {
            self.gep_elem(block, self.ty_i64, base_ptr, indices, bounds)
        }

        /// Emits `llvm.getelementptr` with `f64` element stride for unboxed `Double_array_tag` SIMD access.
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `base_ptr` - Base `!llvm.ptr` or `!llvm.ptr<1>` [`Value`].
        /// * `indices` - Dynamic SSA index [`Value`] slice.
        /// * `bounds` - [`LlvmGepBounds`] (`Unchecked` or `InBounds`).
        ///
        /// # Returns
        /// Offset pointer [`Value`].
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn gep_f64<'b>(
            &self,
            block: &'b Block<'c>,
            base_ptr: Value<'c, 'b>,
            indices: &[Value<'c, 'b>],
            bounds: LlvmGepBounds,
        ) -> OlangResult<Value<'c, 'b>> {
            self.gep_elem(block, self.ty_f64, base_ptr, indices, bounds)
        }

        /// Emits `llvm.load` loading a value of `result_ty` from `ptr` with optional `alignment`.
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `ptr` - Source `!llvm.ptr` or `!llvm.ptr<1>` [`Value`].
        /// * `result_ty` - Loaded value [`Type`].
        /// * `alignment` - Byte alignment (`0` omits explicit alignment attribute; typically `8`).
        ///
        /// # Returns
        /// Loaded SSA [`Value`].
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn load_typed<'b>(
            &self,
            block: &'b Block<'c>,
            ptr: Value<'c, 'b>,
            result_ty: Type<'c>,
            alignment: u64,
        ) -> OlangResult<Value<'c, 'b>> {
            let mut attrs: Vec<(Identifier<'c>, Attribute<'c>)> = Vec::new();
            if alignment > 0 {
                let align_i64 = i64::try_from(alignment).unwrap_or(i64::MAX);
                attrs.push((
                    Identifier::new(self.context, "alignment"),
                    IntegerAttribute::new(self.ty_i64, align_i64).into(),
                ));
            }
            self.append_op1(
                block,
                "llvm.load",
                OperationBuilder::new("llvm.load", self.loc)
                    .add_operands(&[ptr])
                    .add_attributes(&attrs)
                    .add_results(&[result_ty]),
            )
        }

        /// Emits `llvm.store` writing `value` to `ptr` with optional `alignment`.
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `value` - Value [`Value`] to store.
        /// * `ptr` - Destination `!llvm.ptr` or `!llvm.ptr<1>` [`Value`].
        /// * `alignment` - Byte alignment (`0` omits explicit alignment attribute; typically `8`).
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn store_typed<'b>(
            &self,
            block: &'b Block<'c>,
            value: Value<'c, 'b>,
            ptr: Value<'c, 'b>,
            alignment: u64,
        ) -> OlangResult<()> {
            let mut attrs: Vec<(Identifier<'c>, Attribute<'c>)> = Vec::new();
            if alignment > 0 {
                let align_i64 = i64::try_from(alignment).unwrap_or(i64::MAX);
                attrs.push((
                    Identifier::new(self.context, "alignment"),
                    IntegerAttribute::new(self.ty_i64, align_i64).into(),
                ));
            }
            self.append_op0(
                block,
                "llvm.store",
                OperationBuilder::new("llvm.store", self.loc)
                    .add_operands(&[value, ptr])
                    .add_attributes(&attrs),
            )
        }

        /// Emits a single-operand unary cast operation (`inttoptr`, `ptrtoint`, `addrspacecast`, `bitcast`, `sext`, `zext`, `trunc`).
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `op_name` - Canonical `llvm.*` cast operation name.
        /// * `src` - Source operand [`Value`].
        /// * `dst_ty` - Target [`Type`].
        ///
        /// # Returns
        /// Cast SSA [`Value`].
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        fn unary_cast<'b>(
            &self,
            block: &'b Block<'c>,
            op_name: &str,
            src: Value<'c, 'b>,
            dst_ty: Type<'c>,
        ) -> OlangResult<Value<'c, 'b>> {
            self.append_op1(
                block,
                op_name,
                OperationBuilder::new(op_name, self.loc)
                    .add_operands(&[src])
                    .add_results(&[dst_ty]),
            )
        }

        /// Emits `llvm.inttoptr` converting an integer SSA [`Value`] to `ptr_ty`.
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `src` - Integer [`Value`].
        /// * `ptr_ty` - Target `!llvm.ptr` or `!llvm.ptr<1>` [`Type`].
        ///
        /// # Returns
        /// Pointer SSA [`Value`].
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn inttoptr<'b>(
            &self,
            block: &'b Block<'c>,
            src: Value<'c, 'b>,
            ptr_ty: Type<'c>,
        ) -> OlangResult<Value<'c, 'b>> {
            self.unary_cast(block, "llvm.inttoptr", src, ptr_ty)
        }

        /// Emits `llvm.ptrtoint` converting a pointer SSA [`Value`] to `int_ty`.
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `src` - Pointer [`Value`].
        /// * `int_ty` - Target integer [`Type`] (typically `i64`).
        ///
        /// # Returns
        /// Integer SSA [`Value`].
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn ptrtoint<'b>(
            &self,
            block: &'b Block<'c>,
            src: Value<'c, 'b>,
            int_ty: Type<'c>,
        ) -> OlangResult<Value<'c, 'b>> {
            self.unary_cast(block, "llvm.ptrtoint", src, int_ty)
        }

        /// Emits `llvm.addrspacecast` converting between `!llvm.ptr` and `!llvm.ptr<1>`.
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `src` - Source pointer [`Value`].
        /// * `dst_ptr_ty` - Destination address-space pointer [`Type`].
        ///
        /// # Returns
        /// Cast pointer SSA [`Value`].
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn addrspacecast<'b>(
            &self,
            block: &'b Block<'c>,
            src: Value<'c, 'b>,
            dst_ptr_ty: Type<'c>,
        ) -> OlangResult<Value<'c, 'b>> {
            self.unary_cast(block, "llvm.addrspacecast", src, dst_ptr_ty)
        }

        /// Emits `llvm.bitcast` reinterpreting bits of `src` as `dst_ty`.
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `src` - Source [`Value`].
        /// * `dst_ty` - Target same-width [`Type`].
        ///
        /// # Returns
        /// Bitcast SSA [`Value`].
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn bitcast<'b>(
            &self,
            block: &'b Block<'c>,
            src: Value<'c, 'b>,
            dst_ty: Type<'c>,
        ) -> OlangResult<Value<'c, 'b>> {
            self.unary_cast(block, "llvm.bitcast", src, dst_ty)
        }

        /// Emits an integer arithmetic or bitwise binary instruction (`llvm.add`, `llvm.sub`, `llvm.shl`, etc.).
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `op` - [`LlvmIntBinOp`] opcode selector.
        /// * `lhs` - Left integer operand [`Value`].
        /// * `rhs` - Right integer operand [`Value`].
        ///
        /// # Returns
        /// Resulting integer SSA [`Value`].
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn int_binop<'b>(
            &self,
            block: &'b Block<'c>,
            op: LlvmIntBinOp,
            lhs: Value<'c, 'b>,
            rhs: Value<'c, 'b>,
        ) -> OlangResult<Value<'c, 'b>> {
            let name = op.op_name();
            self.append_op1(
                block,
                name,
                OperationBuilder::new(name, self.loc)
                    .add_operands(&[lhs, rhs])
                    .add_results(&[lhs.r#type()]),
            )
        }

        /// Emits an IEEE-754 binary floating-point instruction with [`FastMathMode`] (`Strict` or `Contract`).
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `op` - [`LlvmFloatBinOp`] opcode selector.
        /// * `lhs` - Left `f64` operand [`Value`].
        /// * `rhs` - Right `f64` operand [`Value`].
        /// * `fastmath` - [`FastMathMode`] (`Contract` attaches `#llvm.fastmath<contract>` for hardware FMA).
        ///
        /// # Returns
        /// Resulting `f64` SSA [`Value`].
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn float_binop<'b>(
            &self,
            block: &'b Block<'c>,
            op: LlvmFloatBinOp,
            lhs: Value<'c, 'b>,
            rhs: Value<'c, 'b>,
            fastmath: FastMathMode,
        ) -> OlangResult<Value<'c, 'b>> {
            let name = op.op_name();
            let fm_attr = self.fastmath_attr(fastmath);
            self.append_op1(
                block,
                name,
                OperationBuilder::new(name, self.loc)
                    .add_operands(&[lhs, rhs])
                    .add_attributes(&[(Identifier::new(self.context, "fastmathFlags"), fm_attr)])
                    .add_results(&[lhs.r#type()]),
            )
        }

        /// Emits `llvm.fneg` negating an IEEE-754 floating-point operand.
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `operand` - Input `f64` [`Value`].
        /// * `fastmath` - [`FastMathMode`] (`Strict` or `Contract`).
        ///
        /// # Returns
        /// Negated `f64` SSA [`Value`].
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn fneg<'b>(
            &self,
            block: &'b Block<'c>,
            operand: Value<'c, 'b>,
            fastmath: FastMathMode,
        ) -> OlangResult<Value<'c, 'b>> {
            let fm_attr = self.fastmath_attr(fastmath);
            self.append_op1(
                block,
                "llvm.fneg",
                OperationBuilder::new("llvm.fneg", self.loc)
                    .add_operands(&[operand])
                    .add_attributes(&[(Identifier::new(self.context, "fastmathFlags"), fm_attr)])
                    .add_results(&[operand.r#type()]),
            )
        }

        /// Emits `llvm.icmp` comparing two equal-width integer or pointer SSA values.
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `pred` - [`LlvmIcmpPred`] comparison predicate.
        /// * `lhs` - Left operand [`Value`].
        /// * `rhs` - Right operand [`Value`].
        ///
        /// # Returns
        /// `i1` predicate SSA [`Value`].
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn icmp<'b>(
            &self,
            block: &'b Block<'c>,
            pred: LlvmIcmpPred,
            lhs: Value<'c, 'b>,
            rhs: Value<'c, 'b>,
        ) -> OlangResult<Value<'c, 'b>> {
            let pred_attr: Attribute<'c> = IntegerAttribute::new(self.ty_i64, pred.code()).into();
            self.append_op1(
                block,
                "llvm.icmp",
                OperationBuilder::new("llvm.icmp", self.loc)
                    .add_operands(&[lhs, rhs])
                    .add_attributes(&[(Identifier::new(self.context, "predicate"), pred_attr)])
                    .add_results(&[self.ty_i1]),
            )
        }

        /// Emits `llvm.fcmp` comparing two IEEE-754 floating-point SSA values.
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `pred` - [`LlvmFcmpPred`] comparison predicate.
        /// * `lhs` - Left `f64` operand [`Value`].
        /// * `rhs` - Right `f64` operand [`Value`].
        ///
        /// # Returns
        /// `i1` predicate SSA [`Value`].
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn fcmp<'b>(
            &self,
            block: &'b Block<'c>,
            pred: LlvmFcmpPred,
            lhs: Value<'c, 'b>,
            rhs: Value<'c, 'b>,
        ) -> OlangResult<Value<'c, 'b>> {
            let pred_attr: Attribute<'c> = IntegerAttribute::new(self.ty_i64, pred.code()).into();
            self.append_op1(
                block,
                "llvm.fcmp",
                OperationBuilder::new("llvm.fcmp", self.loc)
                    .add_operands(&[lhs, rhs])
                    .add_attributes(&[
                        (Identifier::new(self.context, "predicate"), pred_attr),
                        (
                            Identifier::new(self.context, "fastmathFlags"),
                            self.attr_fastmath_none,
                        ),
                    ])
                    .add_results(&[self.ty_i1]),
            )
        }

        /// Emits `llvm.sext` sign-extending `src` to wider integer `dst_ty`.
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `src` - Narrow integer [`Value`].
        /// * `dst_ty` - Wider target integer [`Type`].
        ///
        /// # Returns
        /// Sign-extended SSA [`Value`].
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn sext<'b>(
            &self,
            block: &'b Block<'c>,
            src: Value<'c, 'b>,
            dst_ty: Type<'c>,
        ) -> OlangResult<Value<'c, 'b>> {
            self.unary_cast(block, "llvm.sext", src, dst_ty)
        }

        /// Emits `llvm.zext` zero-extending `src` to wider integer `dst_ty`.
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `src` - Narrow integer [`Value`].
        /// * `dst_ty` - Wider target integer [`Type`].
        ///
        /// # Returns
        /// Zero-extended SSA [`Value`].
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn zext<'b>(
            &self,
            block: &'b Block<'c>,
            src: Value<'c, 'b>,
            dst_ty: Type<'c>,
        ) -> OlangResult<Value<'c, 'b>> {
            self.unary_cast(block, "llvm.zext", src, dst_ty)
        }

        /// Emits `llvm.trunc` truncating `src` to narrower integer `dst_ty`.
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `src` - Wide integer [`Value`].
        /// * `dst_ty` - Narrower target integer [`Type`].
        ///
        /// # Returns
        /// Truncated SSA [`Value`].
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn trunc<'b>(
            &self,
            block: &'b Block<'c>,
            src: Value<'c, 'b>,
            dst_ty: Type<'c>,
        ) -> OlangResult<Value<'c, 'b>> {
            self.unary_cast(block, "llvm.trunc", src, dst_ty)
        }

        /// Emits `llvm.atomicrmw` performing `bin_op` on `*ptr` with `val` under `ordering`.
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `bin_op` - [`LlvmAtomicBinOp`] (`Xchg`, `Add`, or `Sub`).
        /// * `ptr` - Target memory pointer [`Value`].
        /// * `val` - Operand [`Value`].
        /// * `ordering` - [`LlvmAtomicOrdering`] memory model specifier.
        ///
        /// # Returns
        /// Previous value loaded atomically from `ptr`.
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn atomicrmw<'b>(
            &self,
            block: &'b Block<'c>,
            bin_op: LlvmAtomicBinOp,
            ptr: Value<'c, 'b>,
            val: Value<'c, 'b>,
            ordering: LlvmAtomicOrdering,
        ) -> OlangResult<Value<'c, 'b>> {
            let op_attr: Attribute<'c> = IntegerAttribute::new(self.ty_i64, bin_op.code()).into();
            let ord_attr: Attribute<'c> =
                IntegerAttribute::new(self.ty_i64, ordering.code()).into();
            self.append_op1(
                block,
                "llvm.atomicrmw",
                OperationBuilder::new("llvm.atomicrmw", self.loc)
                    .add_operands(&[ptr, val])
                    .add_attributes(&[
                        (Identifier::new(self.context, "bin_op"), op_attr),
                        (Identifier::new(self.context, "ordering"), ord_attr),
                    ])
                    .add_results(&[val.r#type()]),
            )
        }

        /// Emits `llvm.atomicrmw add` atomically adding `val` to `*ptr` under `ordering`.
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `ptr` - Target memory pointer [`Value`].
        /// * `val` - Integer delta [`Value`].
        /// * `ordering` - [`LlvmAtomicOrdering`] memory model specifier.
        ///
        /// # Returns
        /// Previous integer value loaded from `ptr`.
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn atomicrmw_add<'b>(
            &self,
            block: &'b Block<'c>,
            ptr: Value<'c, 'b>,
            val: Value<'c, 'b>,
            ordering: LlvmAtomicOrdering,
        ) -> OlangResult<Value<'c, 'b>> {
            self.atomicrmw(block, LlvmAtomicBinOp::Add, ptr, val, ordering)
        }

        /// Emits `llvm.cmpxchg ... seq_cst seq_cst` returning `!llvm.struct<(T, i1)>`.
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `ptr` - Target memory pointer [`Value`].
        /// * `expected` - Expected current [`Value`].
        /// * `desired` - Replacement [`Value`].
        ///
        /// # Returns
        /// `!llvm.struct<(T, i1)>` pair `(loaded_val, succeeded_i1)`.
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn cmpxchg_seqcst<'b>(
            &self,
            block: &'b Block<'c>,
            ptr: Value<'c, 'b>,
            expected: Value<'c, 'b>,
            desired: Value<'c, 'b>,
        ) -> OlangResult<Value<'c, 'b>> {
            let seqcst_code = LlvmAtomicOrdering::SeqCst.code();
            let seqcst_attr: Attribute<'c> = IntegerAttribute::new(self.ty_i64, seqcst_code).into();
            let res_struct_ty = self.struct_type(&[expected.r#type(), self.ty_i1]);
            self.append_op1(
                block,
                "llvm.cmpxchg",
                OperationBuilder::new("llvm.cmpxchg", self.loc)
                    .add_operands(&[ptr, expected, desired])
                    .add_attributes(&[
                        (
                            Identifier::new(self.context, "success_ordering"),
                            seqcst_attr,
                        ),
                        (
                            Identifier::new(self.context, "failure_ordering"),
                            seqcst_attr,
                        ),
                    ])
                    .add_results(&[res_struct_ty]),
            )
        }

        /// Shared `llvm.call` emitter handling `None`/`Some` return values and `tail`/`musttail` attributes.
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `callee_sym` - `Some(sym)` for direct calls or `None` for indirect function-pointer calls.
        /// * `operands` - Call operands (`args` for direct calls; `[fn_ptr, args...]` for indirect calls).
        /// * `ret_ty` - Optional return [`Type`] (`None` for `void`).
        /// * `tail_kind` - [`LlvmTailKind`] (`None`, `Tail`, or `MustTail`).
        /// * `call_conv` - [`LlvmCallingConv`] matching the target callee declaration/definition.
        ///
        /// # Returns
        /// `Some(result_val)` if `ret_ty` is `Some`, or `None` for void calls.
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        fn emit_call_common<'b>(
            &self,
            block: &'b Block<'c>,
            callee_sym: Option<&str>,
            operands: &[Value<'c, 'b>],
            ret_ty: Option<Type<'c>>,
            tail_kind: LlvmTailKind,
            call_conv: LlvmCallingConv,
        ) -> OlangResult<Option<Value<'c, 'b>>> {
            let callee_ops_i32 = i32::try_from(operands.len()).unwrap_or(i32::MAX);
            let mut attrs: Vec<(Identifier<'c>, Attribute<'c>)> = vec![
                (
                    Identifier::new(self.context, "CConv"),
                    self.cconv_attr(call_conv),
                ),
                (
                    Identifier::new(self.context, "TailCallKind"),
                    self.tail_attr(tail_kind),
                ),
                (
                    Identifier::new(self.context, "fastmathFlags"),
                    self.attr_fastmath_none,
                ),
                (
                    Identifier::new(self.context, "op_bundle_sizes"),
                    DenseI32ArrayAttribute::new(self.context, &[]).into(),
                ),
                (
                    Identifier::new(self.context, "operandSegmentSizes"),
                    DenseI32ArrayAttribute::new(self.context, &[callee_ops_i32, 0]).into(),
                ),
            ];
            if let Some(sym) = callee_sym {
                attrs.push((
                    Identifier::new(self.context, "callee"),
                    FlatSymbolRefAttribute::new(self.context, sym).into(),
                ));
            }
            let op_builder = OperationBuilder::new("llvm.call", self.loc)
                .add_operands(operands)
                .add_attributes(&attrs);
            match ret_ty {
                Some(rt) => self
                    .append_op1(block, "llvm.call", op_builder.add_results(&[rt]))
                    .map(Some),
                None => self
                    .append_op0(block, "llvm.call", op_builder)
                    .map(|()| None),
            }
        }

        /// Emits a direct `llvm.call @callee(args...)` with `tail` / `musttail` support.
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `callee` - Direct symbol name (without `@`).
        /// * `args` - Call argument [`Value`] slice.
        /// * `ret_ty` - Return [`Type`], or `None` for `!llvm.void`.
        /// * `tail_kind` - [`LlvmTailKind`] (`None`, `Tail`, or `MustTail`).
        ///
        /// # Returns
        /// `Some(result_val)` if `ret_ty` is `Some`, or `None` for void calls.
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn call_direct<'b>(
            &self,
            block: &'b Block<'c>,
            callee: &str,
            args: &[Value<'c, 'b>],
            ret_ty: Option<Type<'c>>,
            tail_kind: LlvmTailKind,
        ) -> OlangResult<Option<Value<'c, 'b>>> {
            self.call_direct_with_cconv(
                block,
                callee,
                args,
                ret_ty,
                tail_kind,
                LlvmCallingConv::Ccc,
            )
        }

        /// Emits a direct `llvm.call` with an explicit [`LlvmCallingConv`] (`ccc`, `tailcc`, `fastcc`, `win64cc`).
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `callee` - Direct symbol name (without `@`).
        /// * `args` - Call argument [`Value`] slice.
        /// * `ret_ty` - Return [`Type`], or `None` for `!llvm.void`.
        /// * `tail_kind` - [`LlvmTailKind`] (`None`, `Tail`, or `MustTail`).
        /// * `call_conv` - [`LlvmCallingConv`] matching `@callee`.
        ///
        /// # Returns
        /// `Some(result_val)` if `ret_ty` is `Some`, or `None` for void calls.
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn call_direct_with_cconv<'b>(
            &self,
            block: &'b Block<'c>,
            callee: &str,
            args: &[Value<'c, 'b>],
            ret_ty: Option<Type<'c>>,
            tail_kind: LlvmTailKind,
            call_conv: LlvmCallingConv,
        ) -> OlangResult<Option<Value<'c, 'b>>> {
            self.emit_call_common(block, Some(callee), args, ret_ty, tail_kind, call_conv)
        }

        /// Emits an indirect `llvm.call %fn_ptr(args...)` with `tail` / `musttail` support.
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `fn_ptr` - Code pointer `!llvm.ptr` [`Value`].
        /// * `args` - Call argument [`Value`] slice.
        /// * `ret_ty` - Return [`Type`], or `None` for `!llvm.void`.
        /// * `tail_kind` - [`LlvmTailKind`] (`None`, `Tail`, or `MustTail`).
        ///
        /// # Returns
        /// `Some(result_val)` if `ret_ty` is `Some`, or `None` for void calls.
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn call_indirect<'b>(
            &self,
            block: &'b Block<'c>,
            fn_ptr: Value<'c, 'b>,
            args: &[Value<'c, 'b>],
            ret_ty: Option<Type<'c>>,
            tail_kind: LlvmTailKind,
        ) -> OlangResult<Option<Value<'c, 'b>>> {
            self.call_indirect_with_cconv(
                block,
                fn_ptr,
                args,
                ret_ty,
                tail_kind,
                LlvmCallingConv::Ccc,
            )
        }

        /// Emits an indirect `llvm.call %fn_ptr(args...)` with an explicit [`LlvmCallingConv`].
        ///
        /// # Arguments
        /// * `block` - Destination [`Block`].
        /// * `fn_ptr` - Code pointer `!llvm.ptr` [`Value`].
        /// * `args` - Call argument [`Value`] slice.
        /// * `ret_ty` - Return [`Type`], or `None` for `!llvm.void`.
        /// * `tail_kind` - [`LlvmTailKind`] (`None`, `Tail`, or `MustTail`).
        /// * `call_conv` - [`LlvmCallingConv`] matching `%fn_ptr`.
        ///
        /// # Returns
        /// `Some(result_val)` if `ret_ty` is `Some`, or `None` for void calls.
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn call_indirect_with_cconv<'b>(
            &self,
            block: &'b Block<'c>,
            fn_ptr: Value<'c, 'b>,
            args: &[Value<'c, 'b>],
            ret_ty: Option<Type<'c>>,
            tail_kind: LlvmTailKind,
            call_conv: LlvmCallingConv,
        ) -> OlangResult<Option<Value<'c, 'b>>> {
            let mut operands = Vec::with_capacity(args.len().saturating_add(1));
            operands.push(fn_ptr);
            operands.extend_from_slice(args);
            self.emit_call_common(block, None, &operands, ret_ty, tail_kind, call_conv)
        }

        /// Emits an unconditional `llvm.br ^dest(dest_operands...)` terminator.
        ///
        /// # Arguments
        /// * `block` - Terminated [`Block`].
        /// * `dest` - Target successor [`Block`].
        /// * `dest_operands` - Block argument [`Value`]s forwarded to `dest`.
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn br<'b>(
            &self,
            block: &'b Block<'c>,
            dest: &Block<'c>,
            dest_operands: &[Value<'c, 'b>],
        ) -> OlangResult<()> {
            self.append_op0(
                block,
                "llvm.br",
                OperationBuilder::new("llvm.br", self.loc)
                    .add_operands(dest_operands)
                    .add_successors(&[dest]),
            )
        }

        /// Emits a conditional `llvm.cond_br` terminator with optional `branch_weights` (`(true_w, false_w)`).
        ///
        /// # Arguments
        /// * `block` - Terminated [`Block`].
        /// * `cond` - `i1` branch predicate [`Value`].
        /// * `targets` - `(true_dest, false_dest)` successor [`Block`] pair.
        /// * `operands` - `(true_operands, false_operands)` forwarded block argument slices.
        /// * `branch_weights` - Optional `(true_weight, false_weight)` profile weights (e.g. `Some((2000, 1))`).
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn cond_br<'b>(
            &self,
            block: &'b Block<'c>,
            cond: Value<'c, 'b>,
            targets: (&Block<'c>, &Block<'c>),
            operands: (&[Value<'c, 'b>], &[Value<'c, 'b>]),
            branch_weights: Option<(i32, i32)>,
        ) -> OlangResult<()> {
            let succs = <[&Block<'c>; 2]>::from(targets);
            let (true_ops, false_ops) = operands;
            let total = 1_usize
                .saturating_add(true_ops.len())
                .saturating_add(false_ops.len());
            let mut all_ops = Vec::with_capacity(total);
            all_ops.push(cond);
            all_ops.extend_from_slice(true_ops);
            all_ops.extend_from_slice(false_ops);

            let true_len_i32 = i32::try_from(true_ops.len()).unwrap_or(i32::MAX);
            let false_len_i32 = i32::try_from(false_ops.len()).unwrap_or(i32::MAX);
            let mut attrs: Vec<(Identifier<'c>, Attribute<'c>)> = vec![(
                Identifier::new(self.context, "operandSegmentSizes"),
                DenseI32ArrayAttribute::new(self.context, &[1, true_len_i32, false_len_i32]).into(),
            )];
            if let Some(weights) = branch_weights {
                let weight_pair = <[i32; 2]>::from(weights);
                attrs.push((
                    Identifier::new(self.context, "branch_weights"),
                    DenseI32ArrayAttribute::new(self.context, &weight_pair).into(),
                ));
            }

            self.append_op0(
                block,
                "llvm.cond_br",
                OperationBuilder::new("llvm.cond_br", self.loc)
                    .add_operands(&all_ops)
                    .add_attributes(&attrs)
                    .add_successors(&succs),
            )
        }

        /// Emits a multi-way `llvm.switch` jump-table / binary-search terminator on `value`.
        ///
        /// # Arguments
        /// * `block` - Terminated [`Block`].
        /// * `value` - Signless integer selector [`Value`] (e.g. `i64` or `i32`).
        /// * `default_edge` - `(default_dest, default_operands)` fallback target and block arguments.
        /// * `cases` - Slice of `(case_value, case_dest, case_operands)` jump-table arms.
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if attribute or instruction construction fails.
        pub fn switch<'b>(
            &self,
            block: &'b Block<'c>,
            value: Value<'c, 'b>,
            default_edge: (&Block<'c>, &[Value<'c, 'b>]),
            cases: &[(i64, &Block<'c>, &[Value<'c, 'b>])],
        ) -> OlangResult<()> {
            let (def_dest, def_ops) = default_edge;
            let val_ty = value.r#type();
            let mut succs = Vec::with_capacity(cases.len().saturating_add(1));
            succs.push(def_dest);
            let mut all_ops = Vec::new();
            all_ops.push(value);
            all_ops.extend_from_slice(def_ops);

            let mut case_int_attrs = Vec::with_capacity(cases.len());
            let mut case_seg_lens = Vec::with_capacity(cases.len());
            let mut total_case_ops: i32 = 0;
            for &(cv, c_dest, c_ops) in cases {
                succs.push(c_dest);
                let seg_len = i32::try_from(c_ops.len()).unwrap_or(i32::MAX);
                case_seg_lens.push(seg_len);
                total_case_ops = total_case_ops.saturating_add(seg_len);
                all_ops.extend_from_slice(c_ops);
                case_int_attrs.push(IntegerAttribute::new(val_ty, cv).into());
            }

            let def_len_i32 = i32::try_from(def_ops.len()).unwrap_or(i32::MAX);
            let mut attrs: Vec<(Identifier<'c>, Attribute<'c>)> = vec![
                (
                    Identifier::new(self.context, "operandSegmentSizes"),
                    DenseI32ArrayAttribute::new(self.context, &[1, def_len_i32, total_case_ops])
                        .into(),
                ),
                (
                    Identifier::new(self.context, "case_operand_segments"),
                    DenseI32ArrayAttribute::new(self.context, &case_seg_lens).into(),
                ),
            ];
            if !case_int_attrs.is_empty() {
                let dim = u64::try_from(case_int_attrs.len()).unwrap_or(0);
                let tensor_ty: Type<'c> = if self.fault == LlvmBuilderFault::FailOpBuild {
                    val_ty
                } else {
                    RankedTensorType::new(&[dim], val_ty, None).into()
                };
                let dense =
                    DenseElementsAttribute::new(tensor_ty, &case_int_attrs).map_err(|err| {
                        OlangError::LlvmDialectBuild {
                            operation: String::from("llvm.switch"),
                            reason: err.to_string(),
                        }
                    })?;
                attrs.push((Identifier::new(self.context, "case_values"), dense.into()));
            }

            self.append_op0(
                block,
                "llvm.switch",
                OperationBuilder::new("llvm.switch", self.loc)
                    .add_operands(&all_ops)
                    .add_attributes(&attrs)
                    .add_successors(&succs),
            )
        }

        /// Emits `llvm.return %val` returning a non-void SSA [`Value`].
        ///
        /// # Arguments
        /// * `block` - Terminated [`Block`].
        /// * `val` - Returned SSA [`Value`].
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn return_val<'b>(&self, block: &'b Block<'c>, val: Value<'c, 'b>) -> OlangResult<()> {
            self.append_op0(
                block,
                "llvm.return",
                OperationBuilder::new("llvm.return", self.loc).add_operands(&[val]),
            )
        }

        /// Emits `llvm.return` returning void from `!llvm.void` functions.
        ///
        /// # Arguments
        /// * `block` - Terminated [`Block`].
        ///
        /// # Errors
        /// Returns [`OlangError::LlvmDialectBuild`] if instruction construction fails.
        pub fn return_void(&self, block: &Block<'c>) -> OlangResult<()> {
            self.append_op0(
                block,
                "llvm.return",
                OperationBuilder::new("llvm.return", self.loc),
            )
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
                    reason: String::from(
                        "assembled LLVM dialect module failed mlirOperationVerify",
                    ),
                });
            }
            Ok(self.module)
        }
    }
}

#[cfg(all(feature = "melior-backend", not(target_arch = "wasm32")))]
pub use melior_llvm_impl::{LlvmDialectBuilder, LlvmOpVerifyFn};
