// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Bytecode instruction set architecture, `.ocmo` / `.ocma` / executable codec, and verifier.
//!
//! Encodes and decodes deterministic `OLANGBC\x01` binary bytecode modules protected by a
//! 32-byte `SHA-256` payload digest, supporting single compilation units (`.ocmo`/`.cmo`),
//! bytecode archives (`.ocma`/`.cma`), and standalone `#!` shebang executables.

use std::path::Path;

use olang_error::{OlangError, OlangResult};
use sha2::{Digest, Sha256};

/// 8-byte binary magic header identifying a clean-room `olang-bc` v1 artifact.
pub const OLANGBC_MAGIC: &[u8; 8] = b"OLANGBC\x01";

/// Default `#!` interpreter shebang prepended to standalone bytecode executables.
pub const BYTECODE_SHEBANG: &str = "#!/usr/bin/env olangrun\n";

/// Imported `.ocmi` / `.cmi` interface assumption entry `(module_name, sha256_digest)`.
pub type BcAssumption = (String, [u8; 32]);

/// Exported value/function entry `(symbol_name, arity)` (`0` for non-function values).
pub type BcExport = (String, u16);

/// Constant-pool literal entry in a [`BytecodeUnit`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BcConst {
    /// Unit literal `()`.
    Unit,
    /// Boolean literal (`false` or `true`).
    Bool(bool),
    /// 63/64-bit signed immediate integer literal (`42`).
    Int(i64),
    /// IEEE-754 `f64` raw bit representation (`f64::to_bits`).
    FloatBits(u64),
    /// 8-bit character literal.
    Char(u8),
    /// UTF-8 / raw byte string literal (stored losslessly as bytes or symbol text).
    String(String),
    /// Boxed 32-bit signed integer literal (`42l`).
    Int32(i32),
    /// Boxed 64-bit signed integer literal (`42L`).
    Int64(i64),
    /// Boxed target-word signed integer literal (`42n`).
    Nativeint(i64),
}

/// Unary primitive operation executed by [`Instr::UnaryOp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    /// Integer negation (`~-` on `int`, `int32`, `int64`, or `nativeint`).
    NegInt,
    /// Floating-point negation (`~-.`).
    NegFloat,
    /// Boolean logical negation (`not`).
    BoolNot,
}

/// Binary primitive operation executed by [`Instr::BinaryOp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    /// Integer addition (`+`).
    AddInt,
    /// Integer subtraction (`-`).
    SubInt,
    /// Integer multiplication (`*`).
    MulInt,
    /// Integer division (`/`, raising `Division_by_zero` on `0`).
    DivInt,
    /// Integer remainder (`mod`, raising `Division_by_zero` on `0`).
    ModInt,
    /// Bitwise AND (`land`).
    BitAnd,
    /// Bitwise OR (`lor`).
    BitOr,
    /// Bitwise XOR (`lxor`).
    BitXor,
    /// Logical shift left (`lsl`).
    Shl,
    /// Logical shift right (`lsr`).
    Lshr,
    /// Arithmetic shift right (`asr`).
    Ashr,
    /// Floating-point addition (`+.`).
    AddFloat,
    /// Floating-point subtraction (`-.`).
    SubFloat,
    /// Floating-point multiplication (`*.`).
    MulFloat,
    /// Floating-point division (`/.`).
    DivFloat,
    /// Floating-point exponentiation (`**`).
    PowFloat,
    /// String concatenation (`^`).
    ConcatStr,
    /// Structural equality (`=`).
    Eq,
    /// Structural inequality (`<>`).
    Ne,
    /// Structural less-than (`<`).
    Lt,
    /// Structural less-or-equal (`<=`).
    Le,
    /// Structural greater-than (`>`).
    Gt,
    /// Structural greater-or-equal (`>=`).
    Ge,
    /// Physical identity (`==`).
    PhysEq,
    /// Physical non-identity (`!=`).
    PhysNe,
    /// Three-way structural comparison (`compare`, returning `-1`, `0`, or `1`).
    Compare,
}

/// Compiled structural pattern tree evaluated atomically by [`Instr::TryMatch`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BcPattern {
    /// Matches any value without binding (`_`).
    Wildcard,
    /// Binds the matched value to frame local slot `0`.
    Bind(u16),
    /// Matches inner pattern and additionally binds the matched value to local slot.
    Alias(Box<Self>, u16),
    /// Matches an exact scalar/string constant.
    Const(BcConst),
    /// Matches an inclusive scalar interval (`lo .. hi`).
    Interval(BcConst, BcConst),
    /// Matches an `N`-element tuple.
    Tuple(Vec<Self>),
    /// Matches a closed variant, list, canonical built-in exception, or polymorphic-variant tag.
    Variant {
        /// Constructor or `` `Poly `` tag name (`"None"`, `"Some"`, `"[]"`, `"::"`, `` "`Tag" ``).
        tag: String,
        /// Optional payload pattern.
        payload: Option<Box<Self>>,
    },
    /// Matches named fields on a record value.
    Record(Vec<(String, Self)>),
    /// Matches an exact-length array and its elements.
    Array(Vec<Self>),
    /// Disjunctive `left | right` pattern.
    Or(Box<Self>, Box<Self>),
    /// Matches a generative extensible constructor (`exception` or `type +=`) whose runtime
    /// `ExtCtor` descriptor was preloaded into `frame.locals[ctor_slot]`.
    ExtVariant {
        /// Display constructor name (`"E"`, `"Ask"`).
        tag: String,
        /// Frame local slot holding the expected `VmValue::ExtCtor` descriptor.
        ctor_slot: u16,
        /// Optional payload pattern.
        payload: Option<Box<Self>>,
    },
}

/// Verified stack/register VM bytecode instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Instr {
    /// Pushes `constants[idx]` onto the operand stack.
    Const(u32),
    /// Discards the top value on the operand stack.
    Pop,
    /// Duplicates the top value on the operand stack.
    Dup,
    /// Pushes `frame.locals[slot]` onto the operand stack.
    LoadLocal(u16),
    /// Pops top of stack into `frame.locals[slot]`.
    StoreLocal(u16),
    /// Pushes `frame.captures[idx]` from the active closure environment.
    LoadCapture(u16),
    /// Pushes global/module/stdlib symbol named by `constants[name_idx]`.
    LoadGlobal(u32),
    /// Pops top of stack and binds global symbol named by `constants[name_idx]`.
    StoreGlobal(u32),
    /// Pops `capture_count` upvalues and constructs a closure for `functions[func_id]`.
    MakeClosure {
        /// Target [`BcFunction`] index in the enclosing [`BytecodeUnit`].
        func_id: u32,
        /// Number of captured values popped from the operand stack.
        capture_count: u16,
    },
    /// Pops `arg_count` arguments and a callable value, applying curried/direct call semantics.
    Call(u16),
    /// Returns the top value on the operand stack to the caller frame.
    Return,
    /// Jumps unconditionally to instruction index `target_pc`.
    Jump(u32),
    /// Pops a boolean; jumps to `target_pc` when `false`.
    JumpIfFalse(u32),
    /// Applies a [`UnaryOp`] to the top of stack.
    UnaryOp(UnaryOp),
    /// Applies a [`BinaryOp`] to the top two stack operands (`lhs`, `rhs`).
    BinaryOp(BinaryOp),
    /// Pops `count` values and constructs a tuple.
    MakeTuple(u16),
    /// Constructs a nullary variant/constructor named by `constants[tag_idx]`.
    MakeVariantNullary(u32),
    /// Pops one payload value and constructs a unary variant named by `constants[tag_idx]`.
    MakeVariantUnary(u32),
    /// Pops `field_count` `(field_name_str, value)` pairs and allocates a mutable heap record.
    MakeRecord(u16),
    /// Pops base record plus `field_count` `(field_name_str, value)` pairs for `{ base with ... }`.
    UpdateRecord(u16),
    /// Pops a record or module and pushes field named by `constants[field_idx]`.
    GetField(u32),
    /// Pops `new_value` and a record, mutating field `constants[field_idx]` and pushing `()`.
    SetField(u32),
    /// Pops `elem_count` values and allocates a mutable heap array.
    MakeArray(u16),
    /// Pops `(container, index)` and pushes element `container.(index)` / `container.[index]`.
    ArrayGet,
    /// Pops `(container, index, value)`, mutates `container.(index) <- value`, and pushes `()`.
    ArraySet,
    /// Pops `binding_count` `(name_str, value)` pairs and builds a runtime module structure.
    MakeModule(u16),
    /// Pops a runtime module structure and imports its bindings into the active unit global environment.
    OpenModule,
    /// Pops a zero-argument thunk closure and allocates a memoizing `Lazy.t` cell.
    MakeLazy,
    /// Pops a `Lazy.t` cell (or already forced value), forcing and memoizing if needed.
    ForceLazy,
    /// Pops scrutinee; binds matched pattern slots on match or jumps to `fail_pc` on mismatch.
    TryMatch {
        /// Index into [`BcFunction::patterns`].
        pat_idx: u32,
        /// Branch target PC when the pattern fails to match.
        fail_pc: u32,
    },
    /// Installs an exception trap handler jumping to `handler_pc` with the raised value pushed.
    PushTrap(u32),
    /// Removes the topmost exception trap handler upon normal completion of a `try` body.
    PopTrap,
    /// Pops an exception value and unwinds to the nearest enclosing trap or effect handler.
    Raise,
    /// Pops `(body_thunk, retc, exnc, effc)` closures and executes `body_thunk ()` under a deep effect handler.
    HandleEffects,
    /// Pops an algebraic effect value and suspends up to the nearest effect handler.
    PerformEffect,
    /// Pops `arg_count` arguments and a callable, reusing the top frame in `O(1)` stack space when eligible.
    TailCall(u16),
    /// Pops `arg_count` arguments and an object receiver, tail-calling method `constants[method_const]` in `O(1)` stack space.
    TailCallMethod {
        /// Constant-pool string index of the method identifier.
        method_const: u32,
        /// Explicit argument count excluding the implicit `self` receiver.
        arg_count: u16,
    },
    /// Pops `arg_count` arguments and an object receiver, invoking method `constants[method_const]`.
    SendMethod {
        /// Constant-pool string index of the method identifier.
        method_const: u32,
        /// Explicit argument count excluding the implicit `self` receiver.
        arg_count: u16,
    },
    /// Pops `arg_count` arguments, `self` receiver, and `super` method-table object, invoking `constants[method_const]`.
    SuperSendMethod {
        /// Constant-pool string index of the method identifier.
        method_const: u32,
        /// Explicit argument count excluding the implicit `self` receiver.
        arg_count: u16,
    },
    /// Allocates a fresh empty object shell for `class_id` with unique `oid` and empty mutable `fields` record.
    MakeObject(u32),
    /// Pops `(child_obj, parent_obj)` and merges `parent_obj`'s instance fields and methods into `child_obj`.
    MergeParentObject,
    /// Pops `(child_obj, parent_obj)` and pushes a `super` proxy sharing `child_obj.fields` with `parent_obj.methods`.
    MakeSuperView,
    /// Pops `(obj, method_closure)`, inserts `constants[method_const]` into `obj.methods`, and pushes updated `obj`.
    SetObjMethod(u32),
    /// Pops `obj` and pushes instance variable `constants[field_const]` from `obj.fields`.
    GetObjField(u32),
    /// Pops `(obj, value)`, mutates instance variable `constants[field_const]` in `obj.fields`, and pushes `()`.
    SetObjField(u32),
    /// Pops `obj`, pushes `obj.fields[name]` if present, otherwise resolves `constants[name_const]` in globals.
    LoadObjFieldOrGlobal(u32),
    /// Pops `update_count` `(field_name_str, val)` pairs and `obj`, allocating a shallow-cloned object with fresh `oid`.
    CloneObject(u16),
    /// Pops a class constructor/object value; invokes 0-arity class thunks to produce a fresh object instance.
    InstantiateClass,
    /// Mints a fresh generative `ExtCtorId` for tag `constants[tag_const]` and pushes `VmValue::ExtCtor`.
    AllocExtCtor(u32),
    /// Resolves `"ext#<tag>"` in unit/shared globals (or canonical built-in stamp) for `constants[tag_const]`.
    LoadExtCtor(u32),
    /// Pops a `VmValue::Module` and resolves `"ext#<tag>"` inside it (or canonical built-in stamp) for `constants[tag_const]`.
    LoadExtCtorFromModule(u32),
    /// Pops a scoped open-overlay `VmValue::Module` and resolves `"ext#<tag>"` for `constants[tag_const]`.
    LoadScopedExtCtor(u32),
    /// Pops `VmValue::ExtCtor` and constructs a nullary `VmValue::ExtVariant`.
    MakeExtVariantNullary,
    /// Pops `payload` and `VmValue::ExtCtor` and constructs a unary `VmValue::ExtVariant`.
    MakeExtVariantUnary,
    /// Pops `(lhs_mod, rhs_mod)` and pushes a `VmValue::Module` merging `rhs_mod` entries over `lhs_mod`.
    MergeModules,
    /// Pops `keep_count` allowed key strings and a `VmValue::Module`, filtering the module to allowed keys.
    SealModule(u16),
    /// Pops an open-overlay `VmValue::Module` and resolves `constants[name_const]` in overlay -> unit -> shared globals.
    LoadScopedGlobal(u32),
    /// Resolves C `external` primitive `constants[sym_const]` with formal `arity` via builtins, `olang-rt`, or `-dllib`.
    ResolveExternal {
        /// Constant-pool string index of the C primitive symbol.
        sym_const: u32,
        /// Formal OCaml arrow arity of the external declaration.
        arity: u16,
    },
}

/// Compiled function or unit initializer inside a [`BytecodeUnit`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BcFunction {
    /// Human-readable function name (`"__init"`, `"fact"`, `"M.add"`).
    pub name: String,
    /// Expected positional parameter count (`0` for `__init` or unit thunks).
    pub arity: u16,
    /// Verified instruction sequence.
    pub code: Vec<Instr>,
    /// 1-based logical source line number per instruction PC (`line_table.len() == code.len()`).
    pub line_table: Vec<u32>,
    /// Structural pattern table referenced by [`Instr::TryMatch`].
    pub patterns: Vec<BcPattern>,
    /// Debug variable mapping `(local_slot, source_ident)` for live debugger inspection.
    pub local_names: Vec<(u16, String)>,
}

/// Complete compiled bytecode unit (`.ocmo` / `.cmo` payload).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BytecodeUnit {
    /// Capitalized OCaml unit name (`"Demo"`).
    pub unit_name: String,
    /// Originating logical `.ml` source path string (`"demo.ml"`).
    pub source_file: String,
    /// Canonical `.mli` signature text exported by this unit.
    pub canonical_signature: String,
    /// Imported `(module_name, sha256)` interface assumptions.
    pub assumptions: Vec<BcAssumption>,
    /// Exported `(symbol_name, arity)` descriptors.
    pub exports: Vec<BcExport>,
    /// Deduplicated constant pool.
    pub constants: Vec<BcConst>,
    /// Function table (`functions[0]` is always the unit initializer `"__init"`).
    pub functions: Vec<BcFunction>,
}

/// Decoded `OLANGBC\x01` container (`SingleUnit` `.ocmo`/`.cmo`, `Archive` `.ocma`/`.cma`, or `Executable`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BytecodeArtifact {
    /// Single compiled unit (`.ocmo` / `.cmo`).
    SingleUnit(BytecodeUnit),
    /// Multi-unit bytecode library archive (`.ocma` / `.cma`).
    Archive(Vec<BytecodeUnit>),
    /// Linked multi-unit standalone executable (optionally `#!` shebang-prefixed).
    Executable(Vec<BytecodeUnit>),
}

impl UnaryOp {
    /// Encodes a [`UnaryOp`] into its 1-byte wire tag.
    ///
    /// # Returns
    /// Deterministic wire tag byte.
    #[must_use]
    const fn to_tag(self) -> u8 {
        match self {
            Self::NegInt => 0,
            Self::NegFloat => 1,
            Self::BoolNot => 2,
        }
    }

    /// Decodes a [`UnaryOp`] from its 1-byte wire tag.
    ///
    /// # Arguments
    /// * `tag` - Raw wire tag byte.
    /// * `artifact` - Artifact label for error reporting.
    ///
    /// # Returns
    /// Decoded [`UnaryOp`].
    ///
    /// # Errors
    /// Returns [`OlangError::BytecodeExecution`] on unknown tags.
    fn from_tag(tag: u8, artifact: &str) -> OlangResult<Self> {
        match tag {
            0 => Ok(Self::NegInt),
            1 => Ok(Self::NegFloat),
            2 => Ok(Self::BoolNot),
            _ => Err(bc_err(artifact, format!("invalid UnaryOp tag {tag}"))),
        }
    }
}

impl BinaryOp {
    /// Encodes a [`BinaryOp`] into its 1-byte wire tag.
    ///
    /// # Returns
    /// Deterministic wire tag byte.
    #[must_use]
    const fn to_tag(self) -> u8 {
        match self {
            Self::AddInt => 0,
            Self::SubInt => 1,
            Self::MulInt => 2,
            Self::DivInt => 3,
            Self::ModInt => 4,
            Self::BitAnd => 5,
            Self::BitOr => 6,
            Self::BitXor => 7,
            Self::Shl => 8,
            Self::Lshr => 9,
            Self::Ashr => 10,
            Self::AddFloat => 11,
            Self::SubFloat => 12,
            Self::MulFloat => 13,
            Self::DivFloat => 14,
            Self::PowFloat => 15,
            Self::ConcatStr => 16,
            Self::Eq => 17,
            Self::Ne => 18,
            Self::Lt => 19,
            Self::Le => 20,
            Self::Gt => 21,
            Self::Ge => 22,
            Self::PhysEq => 23,
            Self::PhysNe => 24,
            Self::Compare => 25,
        }
    }

    /// Decodes a [`BinaryOp`] from its 1-byte wire tag.
    ///
    /// # Arguments
    /// * `tag` - Raw wire tag byte.
    /// * `artifact` - Artifact label for error reporting.
    ///
    /// # Returns
    /// Decoded [`BinaryOp`].
    ///
    /// # Errors
    /// Returns [`OlangError::BytecodeExecution`] on unknown tags.
    fn from_tag(tag: u8, artifact: &str) -> OlangResult<Self> {
        match tag {
            0 => Ok(Self::AddInt),
            1 => Ok(Self::SubInt),
            2 => Ok(Self::MulInt),
            3 => Ok(Self::DivInt),
            4 => Ok(Self::ModInt),
            5 => Ok(Self::BitAnd),
            6 => Ok(Self::BitOr),
            7 => Ok(Self::BitXor),
            8 => Ok(Self::Shl),
            9 => Ok(Self::Lshr),
            10 => Ok(Self::Ashr),
            11 => Ok(Self::AddFloat),
            12 => Ok(Self::SubFloat),
            13 => Ok(Self::MulFloat),
            14 => Ok(Self::DivFloat),
            15 => Ok(Self::PowFloat),
            16 => Ok(Self::ConcatStr),
            17 => Ok(Self::Eq),
            18 => Ok(Self::Ne),
            19 => Ok(Self::Lt),
            20 => Ok(Self::Le),
            21 => Ok(Self::Gt),
            22 => Ok(Self::Ge),
            23 => Ok(Self::PhysEq),
            24 => Ok(Self::PhysNe),
            25 => Ok(Self::Compare),
            _ => Err(bc_err(artifact, format!("invalid BinaryOp tag {tag}"))),
        }
    }
}

/// Constructs an [`OlangError::BytecodeExecution`] diagnostic.
///
/// # Arguments
/// * `artifact` - Bytecode artifact path or label.
/// * `reason` - Detailed failure message.
///
/// # Returns
/// Populated [`OlangError::BytecodeExecution`].
pub(crate) fn bc_err(artifact: &str, reason: impl Into<String>) -> OlangError {
    OlangError::BytecodeExecution {
        artifact: artifact.to_owned(),
        reason: reason.into(),
    }
}

/// Verifies structural and jump/index safety invariants of a [`BytecodeUnit`].
///
/// # Arguments
/// * `unit` - Candidate [`BytecodeUnit`] to verify.
///
/// # Errors
/// Returns [`OlangError::BytecodeExecution`] if `functions` is empty, line tables mismatch code
/// length, or any constant/function/pattern/jump index is out of bounds.
pub fn verify_unit(unit: &BytecodeUnit) -> OlangResult<()> {
    let label = unit.unit_name.as_str();
    if unit.functions.is_empty() {
        return Err(bc_err(label, "bytecode unit contains zero functions"));
    }
    let const_len = unit.constants.len();
    let func_len = unit.functions.len();
    for func in &unit.functions {
        verify_function(label, func, const_len, func_len)?;
    }
    Ok(())
}

/// Verifies a single [`BcFunction`] inside `unit_label`.
///
/// # Arguments
/// * `unit_label` - Enclosing unit name for diagnostics.
/// * `func` - [`BcFunction`] to verify.
/// * `const_len` - Length of enclosing constant pool.
/// * `func_len` - Length of enclosing function pool.
///
/// # Errors
/// Returns [`OlangError::BytecodeExecution`] on empty code, mismatched line table, or out-of-bounds indices.
fn verify_function(
    unit_label: &str,
    func: &BcFunction,
    const_len: usize,
    func_len: usize,
) -> OlangResult<()> {
    if func.code.is_empty() || func.line_table.len() != func.code.len() {
        return Err(bc_err(
            unit_label,
            format!(
                "function '{}' has invalid code/line_table length",
                func.name
            ),
        ));
    }
    let code_len = func.code.len();
    let pat_len = func.patterns.len();
    for &instr in &func.code {
        verify_instr(unit_label, instr, code_len, const_len, func_len, pat_len)?;
    }
    Ok(())
}

/// Extracts a constant-pool index referenced by `instr`, if `instr` carries one.
///
/// # Arguments
/// * `instr` - Instruction to inspect.
///
/// # Returns
/// `Some(const_idx)` if `instr` indexes `BytecodeUnit::constants`, else `None`.
const fn instr_const_operand(instr: Instr) -> Option<u32> {
    match instr {
        Instr::Const(c)
        | Instr::LoadGlobal(c)
        | Instr::StoreGlobal(c)
        | Instr::MakeVariantNullary(c)
        | Instr::MakeVariantUnary(c)
        | Instr::GetField(c)
        | Instr::SetField(c)
        | Instr::TailCallMethod {
            method_const: c, ..
        }
        | Instr::SendMethod {
            method_const: c, ..
        }
        | Instr::SuperSendMethod {
            method_const: c, ..
        }
        | Instr::SetObjMethod(c)
        | Instr::GetObjField(c)
        | Instr::SetObjField(c)
        | Instr::LoadObjFieldOrGlobal(c)
        | Instr::AllocExtCtor(c)
        | Instr::LoadExtCtor(c)
        | Instr::LoadExtCtorFromModule(c)
        | Instr::LoadScopedExtCtor(c)
        | Instr::LoadScopedGlobal(c)
        | Instr::ResolveExternal { sym_const: c, .. } => Some(c),
        Instr::Pop
        | Instr::Dup
        | Instr::LoadLocal(_)
        | Instr::StoreLocal(_)
        | Instr::LoadCapture(_)
        | Instr::MakeClosure { .. }
        | Instr::Call(_)
        | Instr::TailCall(_)
        | Instr::Return
        | Instr::Jump(_)
        | Instr::JumpIfFalse(_)
        | Instr::UnaryOp(_)
        | Instr::BinaryOp(_)
        | Instr::MakeTuple(_)
        | Instr::MakeRecord(_)
        | Instr::UpdateRecord(_)
        | Instr::MakeArray(_)
        | Instr::ArrayGet
        | Instr::ArraySet
        | Instr::MakeModule(_)
        | Instr::OpenModule
        | Instr::MakeLazy
        | Instr::ForceLazy
        | Instr::TryMatch { .. }
        | Instr::PushTrap(_)
        | Instr::PopTrap
        | Instr::Raise
        | Instr::HandleEffects
        | Instr::PerformEffect
        | Instr::MakeObject(_)
        | Instr::MergeParentObject
        | Instr::MakeSuperView
        | Instr::CloneObject(_)
        | Instr::InstantiateClass
        | Instr::MakeExtVariantNullary
        | Instr::MakeExtVariantUnary
        | Instr::MergeModules
        | Instr::SealModule(_) => None,
    }
}

/// Verifies operand bounds on a single [`Instr`].
///
/// # Arguments
/// * `unit_label` - Enclosing unit name.
/// * `instr` - Instruction under check.
/// * `code_len` - Length of current function's `code`.
/// * `const_len` - Length of unit `constants`.
/// * `func_len` - Length of unit `functions`.
/// * `pat_len` - Length of current function's `patterns`.
///
/// # Errors
/// Returns [`OlangError::BytecodeExecution`] if any index exceeds its target table length.
fn verify_instr(
    unit_label: &str,
    instr: Instr,
    code_len: usize,
    const_len: usize,
    func_len: usize,
    pat_len: usize,
) -> OlangResult<()> {
    let idx_of = |v: u32| usize::try_from(v).unwrap_or(usize::MAX);
    if let Some(c) = instr_const_operand(instr) {
        if idx_of(c) >= const_len {
            return Err(bc_err(
                unit_label,
                format!("constant index {c} out of bounds"),
            ));
        }
        return Ok(());
    }
    if let Instr::MakeClosure { func_id, .. } = instr
        && idx_of(func_id) >= func_len
    {
        return Err(bc_err(
            unit_label,
            format!("function index {func_id} out of bounds"),
        ));
    }
    if let Instr::Jump(pc) | Instr::JumpIfFalse(pc) | Instr::PushTrap(pc) = instr
        && idx_of(pc) >= code_len
    {
        return Err(bc_err(
            unit_label,
            format!("jump target {pc} out of bounds"),
        ));
    }
    if let Instr::TryMatch { pat_idx, fail_pc } = instr
        && (idx_of(pat_idx) >= pat_len || idx_of(fail_pc) >= code_len)
    {
        return Err(bc_err(
            unit_label,
            "TryMatch index or fail_pc out of bounds",
        ));
    }
    Ok(())
}

impl BytecodeUnit {
    /// Encodes this [`BytecodeUnit`] as a standalone `.ocmo`/`.cmo` (`OLANGBC\x01` + `SHA-256`) byte vector.
    ///
    /// # Returns
    /// Deterministic `.ocmo` binary envelope.
    #[must_use]
    pub fn encode_ocmo_bytes(&self) -> Vec<u8> {
        BytecodeArtifact::SingleUnit(self.clone()).encode_bytes()
    }

    /// Decodes and verifies a `.ocmo`/`.cmo` [`BytecodeUnit`] from raw bytes.
    ///
    /// # Arguments
    /// * `path` - Artifact path for error messages.
    /// * `bytes` - Raw `.ocmo`/`.cmo` bytes.
    ///
    /// # Returns
    /// Verified [`BytecodeUnit`].
    ///
    /// # Errors
    /// Returns [`OlangError::BytecodeExecution`] on magic, `SHA-256`, kind, or verification errors.
    pub fn decode_ocmo_bytes(path: &Path, bytes: &[u8]) -> OlangResult<Self> {
        let label = path.display().to_string();
        match BytecodeArtifact::decode_bytes(path, bytes)? {
            BytecodeArtifact::SingleUnit(unit) => Ok(unit),
            BytecodeArtifact::Archive(_) | BytecodeArtifact::Executable(_) => Err(bc_err(
                &label,
                "expected single .ocmo unit, found multi-unit container",
            )),
        }
    }
}

impl BytecodeArtifact {
    /// Computes the outer 32-byte `SHA-256` payload digest from raw encoded `OLANGBC\x01` bytes.
    ///
    /// # Arguments
    /// * `path` - Artifact path for error reporting.
    /// * `bytes` - Raw artifact bytes (with optional leading `#!` line).
    ///
    /// # Returns
    /// 32-byte `SHA-256` digest recorded in the `OLANGBC\x01` header.
    ///
    /// # Errors
    /// Returns [`OlangError::BytecodeExecution`] if the magic header or digest is missing/mismatched.
    pub fn verify_and_extract_digest(path: &Path, bytes: &[u8]) -> OlangResult<[u8; 32]> {
        let label = path.display().to_string();
        let body = strip_optional_shebang_bytes(bytes);
        let Some(magic) = body.get(..8) else {
            return Err(bc_err(&label, "truncated OLANGBC header (< 8 bytes)"));
        };
        if magic != OLANGBC_MAGIC {
            return Err(bc_err(&label, "invalid OLANGBC magic header"));
        }
        let Some(sha_slice) = body.get(8..40) else {
            return Err(bc_err(&label, "truncated OLANGBC SHA-256 digest"));
        };
        let payload = body.get(40..).unwrap_or(&[]);
        let actual: [u8; 32] = Sha256::digest(payload).into();
        if actual.as_slice() != sha_slice {
            return Err(bc_err(
                &label,
                "OLANGBC SHA-256 integrity checksum mismatch",
            ));
        }
        Ok(actual)
    }

    /// Encodes this [`BytecodeArtifact`] into deterministic `OLANGBC\x01` + `SHA-256` bytes.
    ///
    /// [`Self::Executable`] prepends [`BYTECODE_SHEBANG`] (`#!/usr/bin/env olangrun\n`).
    ///
    /// # Returns
    /// Complete binary artifact bytes.
    #[must_use]
    pub fn encode_bytes(&self) -> Vec<u8> {
        let mut payload = Vec::new();
        let prepend_shebang = match self {
            Self::SingleUnit(unit) => {
                payload.push(1_u8);
                encode_unit(&mut payload, unit);
                false
            }
            Self::Archive(units) => {
                payload.push(2_u8);
                write_u32(&mut payload, len_to_u32(units.len()));
                for u in units {
                    encode_unit(&mut payload, u);
                }
                false
            }
            Self::Executable(units) => {
                payload.push(3_u8);
                write_u32(&mut payload, len_to_u32(units.len()));
                for u in units {
                    encode_unit(&mut payload, u);
                }
                true
            }
        };
        let digest = Sha256::digest(&payload);
        let mut out = Vec::new();
        if prepend_shebang {
            out.extend_from_slice(BYTECODE_SHEBANG.as_bytes());
        }
        out.extend_from_slice(OLANGBC_MAGIC);
        out.extend_from_slice(&digest);
        out.extend_from_slice(&payload);
        out
    }

    /// Decodes, `SHA-256`-checks, and instruction-verifies a [`BytecodeArtifact`] from raw bytes.
    ///
    /// # Arguments
    /// * `path` - Artifact path for diagnostics.
    /// * `bytes` - Raw bytes (supporting optional leading `#!` shebang line).
    ///
    /// # Returns
    /// Verified [`BytecodeArtifact`].
    ///
    /// # Errors
    /// Returns [`OlangError::BytecodeExecution`] on corrupted headers, checksum mismatch, or invalid bytecode.
    pub fn decode_bytes(path: &Path, bytes: &[u8]) -> OlangResult<Self> {
        let _ = Self::verify_and_extract_digest(path, bytes)?;
        let label = path.display().to_string();
        let body = strip_optional_shebang_bytes(bytes);
        let payload = body.get(40..).unwrap_or(&[]);
        let mut cur = ByteReader::new(payload, &label);
        let kind = cur.read_u8()?;
        let artifact = match kind {
            1 => {
                let unit = decode_unit(&mut cur)?;
                verify_unit(&unit)?;
                Self::SingleUnit(unit)
            }
            2 | 3 => {
                let count = usize::try_from(cur.read_u32()?).unwrap_or(0);
                let mut units = Vec::with_capacity(count.min(1024));
                for _ in 0..count {
                    let u = decode_unit(&mut cur)?;
                    verify_unit(&u)?;
                    units.push(u);
                }
                if kind == 2 {
                    Self::Archive(units)
                } else {
                    Self::Executable(units)
                }
            }
            _ => return Err(bc_err(&label, format!("unknown OLANGBC kind tag {kind}"))),
        };
        if !cur.is_eof() {
            return Err(bc_err(&label, "trailing unparsed bytes in OLANGBC payload"));
        }
        Ok(artifact)
    }

    /// Consumes this [`BytecodeArtifact`] and returns its ordered list of [`BytecodeUnit`]s.
    ///
    /// # Returns
    /// Vector of contained [`BytecodeUnit`]s in execution/link order.
    #[must_use]
    pub fn into_units(self) -> Vec<BytecodeUnit> {
        match self {
            Self::SingleUnit(u) => vec![u],
            Self::Archive(units) | Self::Executable(units) => units,
        }
    }
}

/// Strips an optional `#!...` first line before `OLANGBC\x01`.
///
/// # Arguments
/// * `bytes` - Input byte slice.
///
/// # Returns
/// Byte slice beginning after the `#!...` newline if present, otherwise `bytes`.
fn strip_optional_shebang_bytes(bytes: &[u8]) -> &[u8] {
    if bytes.starts_with(b"#!")
        && let Some(nl_pos) = bytes.iter().position(|&b| b == b'\n')
    {
        return bytes.get(nl_pos.saturating_add(1)..).unwrap_or(&[]);
    }
    bytes
}

/// Converts a `usize` length into `u32` saturating at `u32::MAX`.
///
/// # Arguments
/// * `len` - Length value.
///
/// # Returns
/// Saturated `u32`.
fn len_to_u32(len: usize) -> u32 {
    u32::try_from(len).unwrap_or(u32::MAX)
}

/// Appends a little-endian `u16` to `buf`.
///
/// # Arguments
/// * `buf` - Destination buffer.
/// * `val` - Value to write.
fn write_u16(buf: &mut Vec<u8>, val: u16) {
    buf.extend_from_slice(&val.to_le_bytes());
}

/// Appends a little-endian `u32` to `buf`.
///
/// # Arguments
/// * `buf` - Destination buffer.
/// * `val` - Value to write.
fn write_u32(buf: &mut Vec<u8>, val: u32) {
    buf.extend_from_slice(&val.to_le_bytes());
}

/// Appends a length-prefixed UTF-8 string to `buf`.
///
/// # Arguments
/// * `buf` - Destination buffer.
/// * `s` - String slice to write.
fn write_str(buf: &mut Vec<u8>, s: &str) {
    write_u32(buf, len_to_u32(s.len()));
    buf.extend_from_slice(s.as_bytes());
}

/// Encodes a [`BytecodeUnit`] into `buf`.
///
/// # Arguments
/// * `buf` - Destination buffer.
/// * `unit` - Unit to serialize.
fn encode_unit(buf: &mut Vec<u8>, unit: &BytecodeUnit) {
    write_str(buf, &unit.unit_name);
    write_str(buf, &unit.source_file);
    write_str(buf, &unit.canonical_signature);
    write_u32(buf, len_to_u32(unit.assumptions.len()));
    for (mname, digest) in &unit.assumptions {
        write_str(buf, mname);
        buf.extend_from_slice(digest);
    }
    write_u32(buf, len_to_u32(unit.exports.len()));
    for (sname, arity) in &unit.exports {
        write_str(buf, sname);
        write_u16(buf, *arity);
    }
    write_u32(buf, len_to_u32(unit.constants.len()));
    for c in &unit.constants {
        encode_const(buf, c);
    }
    write_u32(buf, len_to_u32(unit.functions.len()));
    for f in &unit.functions {
        encode_function(buf, f);
    }
}

/// Encodes a [`BcConst`] into `buf`.
///
/// # Arguments
/// * `buf` - Destination buffer.
/// * `c` - Constant entry.
fn encode_const(buf: &mut Vec<u8>, c: &BcConst) {
    match c {
        BcConst::Unit => buf.push(0),
        BcConst::Bool(b) => {
            buf.push(1);
            buf.push(u8::from(*b));
        }
        BcConst::Int(n) => {
            buf.push(2);
            buf.extend_from_slice(&n.to_le_bytes());
        }
        BcConst::FloatBits(bits) => {
            buf.push(3);
            buf.extend_from_slice(&bits.to_le_bytes());
        }
        BcConst::Char(ch) => {
            buf.push(4);
            buf.push(*ch);
        }
        BcConst::String(s) => {
            buf.push(5);
            write_str(buf, s);
        }
        BcConst::Int32(n) => {
            buf.push(6);
            buf.extend_from_slice(&n.to_le_bytes());
        }
        BcConst::Int64(n) => {
            buf.push(7);
            buf.extend_from_slice(&n.to_le_bytes());
        }
        BcConst::Nativeint(n) => {
            buf.push(8);
            buf.extend_from_slice(&n.to_le_bytes());
        }
    }
}

/// Encodes an optional sub-pattern (`0` for `None`, `1` + encoded pattern for `Some`).
///
/// # Arguments
/// * `buf` - Destination buffer.
/// * `payload` - Optional sub-pattern.
fn encode_opt_pattern(buf: &mut Vec<u8>, payload: Option<&BcPattern>) {
    match payload {
        None => buf.push(0),
        Some(inner) => {
            buf.push(1);
            encode_pattern(buf, inner);
        }
    }
}

/// Encodes a [`BcPattern`] recursively into `buf`.
///
/// # Arguments
/// * `buf` - Destination buffer.
/// * `pat` - Pattern tree.
fn encode_pattern(buf: &mut Vec<u8>, pat: &BcPattern) {
    match pat {
        BcPattern::Wildcard => buf.push(0),
        BcPattern::Bind(slot) => {
            buf.push(1);
            write_u16(buf, *slot);
        }
        BcPattern::Alias(inner, slot) => {
            buf.push(2);
            encode_pattern(buf, inner);
            write_u16(buf, *slot);
        }
        BcPattern::Const(c) => {
            buf.push(3);
            encode_const(buf, c);
        }
        BcPattern::Interval(lo, hi) => {
            buf.push(4);
            encode_const(buf, lo);
            encode_const(buf, hi);
        }
        BcPattern::Tuple(items) => {
            buf.push(5);
            write_u32(buf, len_to_u32(items.len()));
            for p in items {
                encode_pattern(buf, p);
            }
        }
        BcPattern::Variant { tag, payload } => {
            buf.push(6);
            write_str(buf, tag);
            encode_opt_pattern(buf, payload.as_deref());
        }
        BcPattern::Record(fields) => {
            buf.push(7);
            write_u32(buf, len_to_u32(fields.len()));
            for (fname, fpat) in fields {
                write_str(buf, fname);
                encode_pattern(buf, fpat);
            }
        }
        BcPattern::Array(elems) => {
            buf.push(8);
            write_u32(buf, len_to_u32(elems.len()));
            for p in elems {
                encode_pattern(buf, p);
            }
        }
        BcPattern::Or(left, right) => {
            buf.push(9);
            encode_pattern(buf, left);
            encode_pattern(buf, right);
        }
        BcPattern::ExtVariant {
            tag,
            ctor_slot,
            payload,
        } => {
            buf.push(10);
            write_str(buf, tag);
            write_u16(buf, *ctor_slot);
            encode_opt_pattern(buf, payload.as_deref());
        }
    }
}

/// Encodes a [`BcFunction`] into `buf`.
///
/// # Arguments
/// * `buf` - Destination buffer.
/// * `func` - Compiled function.
fn encode_function(buf: &mut Vec<u8>, func: &BcFunction) {
    write_str(buf, &func.name);
    write_u16(buf, func.arity);
    write_u32(buf, len_to_u32(func.code.len()));
    for &instr in &func.code {
        encode_instr(buf, instr);
    }
    write_u32(buf, len_to_u32(func.line_table.len()));
    for &ln in &func.line_table {
        write_u32(buf, ln);
    }
    write_u32(buf, len_to_u32(func.patterns.len()));
    for pat in &func.patterns {
        encode_pattern(buf, pat);
    }
    write_u32(buf, len_to_u32(func.local_names.len()));
    for (slot, name) in &func.local_names {
        write_u16(buf, *slot);
        write_str(buf, name);
    }
}

/// Wire payload shape of an encoded [`Instr`].
#[derive(Clone, Copy)]
enum InstrWire {
    /// Opcode with no immediate operand.
    Op(u8),
    /// Opcode followed by a 1-byte sub-opcode tag.
    OpU8(u8, u8),
    /// Opcode followed by a `u16` little-endian operand.
    OpU16(u8, u16),
    /// Opcode followed by a `u32` little-endian operand.
    OpU32(u8, u32),
    /// Opcode followed by a `u32` and a `u16` little-endian operand.
    OpU32U16(u8, u32, u16),
    /// Opcode followed by two `u32` little-endian operands.
    OpU32U32(u8, u32, u32),
}

/// Maps an [`Instr`] to its wire representation.
///
/// # Arguments
/// * `instr` - Instruction to classify.
///
/// # Returns
/// [`InstrWire`] descriptor.
const fn instr_to_wire(instr: Instr) -> InstrWire {
    match instr {
        Instr::Const(idx) => InstrWire::OpU32(0, idx),
        Instr::Pop => InstrWire::Op(1),
        Instr::Dup => InstrWire::Op(2),
        Instr::LoadLocal(s) => InstrWire::OpU16(3, s),
        Instr::StoreLocal(s) => InstrWire::OpU16(4, s),
        Instr::LoadCapture(s) => InstrWire::OpU16(5, s),
        Instr::LoadGlobal(idx) => InstrWire::OpU32(6, idx),
        Instr::StoreGlobal(idx) => InstrWire::OpU32(7, idx),
        Instr::MakeClosure {
            func_id,
            capture_count,
        } => InstrWire::OpU32U16(8, func_id, capture_count),
        Instr::Call(argc) => InstrWire::OpU16(9, argc),
        Instr::Return => InstrWire::Op(10),
        Instr::Jump(pc) => InstrWire::OpU32(11, pc),
        Instr::JumpIfFalse(pc) => InstrWire::OpU32(12, pc),
        Instr::UnaryOp(op) => InstrWire::OpU8(13, op.to_tag()),
        Instr::BinaryOp(op) => InstrWire::OpU8(14, op.to_tag()),
        Instr::MakeTuple(n) => InstrWire::OpU16(15, n),
        Instr::MakeVariantNullary(idx) => InstrWire::OpU32(16, idx),
        Instr::MakeVariantUnary(idx) => InstrWire::OpU32(17, idx),
        Instr::MakeRecord(n) => InstrWire::OpU16(18, n),
        Instr::UpdateRecord(n) => InstrWire::OpU16(19, n),
        Instr::GetField(idx) => InstrWire::OpU32(20, idx),
        Instr::SetField(idx) => InstrWire::OpU32(21, idx),
        Instr::MakeArray(n) => InstrWire::OpU16(22, n),
        Instr::ArrayGet => InstrWire::Op(23),
        Instr::ArraySet => InstrWire::Op(24),
        Instr::MakeModule(n) => InstrWire::OpU16(25, n),
        Instr::OpenModule => InstrWire::Op(26),
        Instr::MakeLazy => InstrWire::Op(27),
        Instr::ForceLazy => InstrWire::Op(28),
        Instr::TryMatch { pat_idx, fail_pc } => InstrWire::OpU32U32(29, pat_idx, fail_pc),
        Instr::PushTrap(pc) => InstrWire::OpU32(30, pc),
        Instr::PopTrap => InstrWire::Op(31),
        Instr::Raise => InstrWire::Op(32),
        Instr::HandleEffects => InstrWire::Op(33),
        Instr::PerformEffect => InstrWire::Op(34),
        Instr::TailCall(argc) => InstrWire::OpU16(35, argc),
        Instr::TailCallMethod {
            method_const,
            arg_count,
        } => InstrWire::OpU32U16(36, method_const, arg_count),
        Instr::SendMethod {
            method_const,
            arg_count,
        } => InstrWire::OpU32U16(37, method_const, arg_count),
        Instr::SuperSendMethod {
            method_const,
            arg_count,
        } => InstrWire::OpU32U16(38, method_const, arg_count),
        Instr::MakeObject(cid) => InstrWire::OpU32(39, cid),
        Instr::MergeParentObject => InstrWire::Op(40),
        Instr::MakeSuperView => InstrWire::Op(41),
        Instr::SetObjMethod(idx) => InstrWire::OpU32(42, idx),
        Instr::GetObjField(idx) => InstrWire::OpU32(43, idx),
        Instr::SetObjField(idx) => InstrWire::OpU32(44, idx),
        Instr::LoadObjFieldOrGlobal(idx) => InstrWire::OpU32(45, idx),
        Instr::CloneObject(n) => InstrWire::OpU16(46, n),
        Instr::InstantiateClass => InstrWire::Op(47),
        Instr::AllocExtCtor(idx) => InstrWire::OpU32(48, idx),
        Instr::LoadExtCtor(idx) => InstrWire::OpU32(49, idx),
        Instr::LoadExtCtorFromModule(idx) => InstrWire::OpU32(50, idx),
        Instr::LoadScopedExtCtor(idx) => InstrWire::OpU32(51, idx),
        Instr::MakeExtVariantNullary => InstrWire::Op(52),
        Instr::MakeExtVariantUnary => InstrWire::Op(53),
        Instr::MergeModules => InstrWire::Op(54),
        Instr::SealModule(n) => InstrWire::OpU16(55, n),
        Instr::LoadScopedGlobal(idx) => InstrWire::OpU32(56, idx),
        Instr::ResolveExternal { sym_const, arity } => InstrWire::OpU32U16(57, sym_const, arity),
    }
}

/// Encodes a single [`Instr`] into `buf`.
///
/// # Arguments
/// * `buf` - Destination buffer.
/// * `instr` - Instruction to encode.
fn encode_instr(buf: &mut Vec<u8>, instr: Instr) {
    match instr_to_wire(instr) {
        InstrWire::Op(op) => buf.push(op),
        InstrWire::OpU8(op, sub) => {
            buf.push(op);
            buf.push(sub);
        }
        InstrWire::OpU16(op, v) => {
            buf.push(op);
            write_u16(buf, v);
        }
        InstrWire::OpU32(op, v) => {
            buf.push(op);
            write_u32(buf, v);
        }
        InstrWire::OpU32U16(op, a, b) => {
            buf.push(op);
            write_u32(buf, a);
            write_u16(buf, b);
        }
        InstrWire::OpU32U32(op, a, b) => {
            buf.push(op);
            write_u32(buf, a);
            write_u32(buf, b);
        }
    }
}

/// Bounds-checked binary cursor for decoding `OLANGBC\x01` payloads without panicking or slicing.
struct ByteReader<'a> {
    /// Underlying payload slice.
    data: &'a [u8],
    /// Current read offset.
    pos: usize,
    /// Artifact name for error reporting.
    label: &'a str,
}

impl<'a> ByteReader<'a> {
    /// Creates a new [`ByteReader`] positioned at byte `0`.
    ///
    /// # Arguments
    /// * `data` - Payload bytes.
    /// * `label` - Artifact label for diagnostics.
    ///
    /// # Returns
    /// Initialized [`ByteReader`].
    const fn new(data: &'a [u8], label: &'a str) -> Self {
        Self {
            data,
            pos: 0,
            label,
        }
    }

    /// Reports whether all bytes in `data` have been consumed.
    ///
    /// # Returns
    /// `true` at exact end-of-buffer.
    const fn is_eof(&self) -> bool {
        self.pos == self.data.len()
    }

    /// Reads `len` bytes, advancing `pos`.
    ///
    /// # Arguments
    /// * `len` - Byte count to read.
    ///
    /// # Returns
    /// Borrowed sub-slice of length `len`.
    ///
    /// # Errors
    /// Returns [`OlangError::BytecodeExecution`] on unexpected EOF.
    fn read_exact(&mut self, len: usize) -> OlangResult<&'a [u8]> {
        let end = self.pos.saturating_add(len);
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or_else(|| bc_err(self.label, "unexpected EOF in OLANGBC payload"))?;
        self.pos = end;
        Ok(slice)
    }

    /// Reads a single `u8`.
    ///
    /// # Returns
    /// Next byte.
    ///
    /// # Errors
    /// Returns [`OlangError::BytecodeExecution`] on unexpected EOF.
    fn read_u8(&mut self) -> OlangResult<u8> {
        let s = self.read_exact(1)?;
        Ok(s.first().copied().unwrap_or(0))
    }

    /// Reads a little-endian `u16`.
    ///
    /// # Returns
    /// Decoded `u16`.
    ///
    /// # Errors
    /// Returns [`OlangError::BytecodeExecution`] on unexpected EOF.
    fn read_u16(&mut self) -> OlangResult<u16> {
        let s = self.read_exact(2)?;
        let arr: [u8; 2] = s.try_into().unwrap_or([0; 2]);
        Ok(u16::from_le_bytes(arr))
    }

    /// Reads a little-endian `u32`.
    ///
    /// # Returns
    /// Decoded `u32`.
    ///
    /// # Errors
    /// Returns [`OlangError::BytecodeExecution`] on unexpected EOF.
    fn read_u32(&mut self) -> OlangResult<u32> {
        let s = self.read_exact(4)?;
        let arr: [u8; 4] = s.try_into().unwrap_or([0; 4]);
        Ok(u32::from_le_bytes(arr))
    }

    /// Reads a little-endian `i32`.
    ///
    /// # Returns
    /// Decoded `i32`.
    ///
    /// # Errors
    /// Returns [`OlangError::BytecodeExecution`] on unexpected EOF.
    fn read_i32(&mut self) -> OlangResult<i32> {
        let s = self.read_exact(4)?;
        let arr: [u8; 4] = s.try_into().unwrap_or([0; 4]);
        Ok(i32::from_le_bytes(arr))
    }

    /// Reads a little-endian `u64`.
    ///
    /// # Returns
    /// Decoded `u64`.
    ///
    /// # Errors
    /// Returns [`OlangError::BytecodeExecution`] on unexpected EOF.
    fn read_u64(&mut self) -> OlangResult<u64> {
        let s = self.read_exact(8)?;
        let arr: [u8; 8] = s.try_into().unwrap_or([0; 8]);
        Ok(u64::from_le_bytes(arr))
    }

    /// Reads a little-endian `i64`.
    ///
    /// # Returns
    /// Decoded `i64`.
    ///
    /// # Errors
    /// Returns [`OlangError::BytecodeExecution`] on unexpected EOF.
    fn read_i64(&mut self) -> OlangResult<i64> {
        let s = self.read_exact(8)?;
        let arr: [u8; 8] = s.try_into().unwrap_or([0; 8]);
        Ok(i64::from_le_bytes(arr))
    }

    /// Reads a length-prefixed UTF-8 string.
    ///
    /// # Returns
    /// Decoded `String`.
    ///
    /// # Errors
    /// Returns [`OlangError`] on EOF or invalid UTF-8.
    fn read_str(&mut self) -> OlangResult<String> {
        let len = usize::try_from(self.read_u32()?).unwrap_or(0);
        let bytes = self.read_exact(len)?;
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|e| OlangError::utf8_slice(self.label, e))
    }
}

/// Decodes a [`BytecodeUnit`] from `cur`.
///
/// # Arguments
/// * `cur` - Active [`ByteReader`].
///
/// # Returns
/// Decoded [`BytecodeUnit`].
///
/// # Errors
/// Returns [`OlangError`] on malformed data.
fn decode_unit(cur: &mut ByteReader<'_>) -> OlangResult<BytecodeUnit> {
    let unit_name = cur.read_str()?;
    let source_file = cur.read_str()?;
    let canonical_signature = cur.read_str()?;
    let assump_count = usize::try_from(cur.read_u32()?).unwrap_or(0);
    let mut assumptions = Vec::with_capacity(assump_count.min(1024));
    for _ in 0..assump_count {
        let mname = cur.read_str()?;
        let raw_d = cur.read_exact(32)?;
        let digest: [u8; 32] = raw_d.try_into().unwrap_or([0; 32]);
        assumptions.push((mname, digest));
    }
    let exp_count = usize::try_from(cur.read_u32()?).unwrap_or(0);
    let mut exports = Vec::with_capacity(exp_count.min(1024));
    for _ in 0..exp_count {
        exports.push((cur.read_str()?, cur.read_u16()?));
    }
    let const_count = usize::try_from(cur.read_u32()?).unwrap_or(0);
    let mut constants = Vec::with_capacity(const_count.min(4096));
    for _ in 0..const_count {
        constants.push(decode_const(cur)?);
    }
    let fn_count = usize::try_from(cur.read_u32()?).unwrap_or(0);
    let mut functions = Vec::with_capacity(fn_count.min(4096));
    for _ in 0..fn_count {
        functions.push(decode_function(cur)?);
    }
    Ok(BytecodeUnit {
        unit_name,
        source_file,
        canonical_signature,
        assumptions,
        exports,
        constants,
        functions,
    })
}

/// Decodes a [`BcConst`] from `cur`.
///
/// # Arguments
/// * `cur` - Active [`ByteReader`].
///
/// # Returns
/// Decoded [`BcConst`].
///
/// # Errors
/// Returns [`OlangError`] on unknown tag or EOF.
fn decode_const(cur: &mut ByteReader<'_>) -> OlangResult<BcConst> {
    match cur.read_u8()? {
        0 => Ok(BcConst::Unit),
        1 => Ok(BcConst::Bool(cur.read_u8()? != 0)),
        2 => Ok(BcConst::Int(cur.read_i64()?)),
        3 => Ok(BcConst::FloatBits(cur.read_u64()?)),
        4 => Ok(BcConst::Char(cur.read_u8()?)),
        5 => Ok(BcConst::String(cur.read_str()?)),
        6 => Ok(BcConst::Int32(cur.read_i32()?)),
        7 => Ok(BcConst::Int64(cur.read_i64()?)),
        8 => Ok(BcConst::Nativeint(cur.read_i64()?)),
        tag => Err(bc_err(cur.label, format!("invalid BcConst tag {tag}"))),
    }
}

/// Decodes an optional boxed [`BcPattern`] from `cur`.
///
/// # Arguments
/// * `cur` - Active [`ByteReader`].
///
/// # Returns
/// `Ok(None)` when prefix byte is `0`, else `Ok(Some(Box<BcPattern>))`.
///
/// # Errors
/// Returns [`OlangError`] on EOF or malformed inner pattern.
fn decode_opt_pattern(cur: &mut ByteReader<'_>) -> OlangResult<Option<Box<BcPattern>>> {
    if cur.read_u8()? == 0 {
        Ok(None)
    } else {
        Ok(Some(Box::new(decode_pattern(cur)?)))
    }
}

/// Decodes a [`BcPattern`] recursively from `cur`.
///
/// # Arguments
/// * `cur` - Active [`ByteReader`].
///
/// # Returns
/// Decoded [`BcPattern`].
///
/// # Errors
/// Returns [`OlangError`] on unknown tag or EOF.
fn decode_pattern(cur: &mut ByteReader<'_>) -> OlangResult<BcPattern> {
    match cur.read_u8()? {
        0 => Ok(BcPattern::Wildcard),
        1 => Ok(BcPattern::Bind(cur.read_u16()?)),
        2 => {
            let inner = decode_pattern(cur)?;
            Ok(BcPattern::Alias(Box::new(inner), cur.read_u16()?))
        }
        3 => Ok(BcPattern::Const(decode_const(cur)?)),
        4 => Ok(BcPattern::Interval(decode_const(cur)?, decode_const(cur)?)),
        5 => {
            let n = usize::try_from(cur.read_u32()?).unwrap_or(0);
            let mut items = Vec::with_capacity(n.min(256));
            for _ in 0..n {
                items.push(decode_pattern(cur)?);
            }
            Ok(BcPattern::Tuple(items))
        }
        6 => Ok(BcPattern::Variant {
            tag: cur.read_str()?,
            payload: decode_opt_pattern(cur)?,
        }),
        7 => {
            let n = usize::try_from(cur.read_u32()?).unwrap_or(0);
            let mut fields = Vec::with_capacity(n.min(256));
            for _ in 0..n {
                fields.push((cur.read_str()?, decode_pattern(cur)?));
            }
            Ok(BcPattern::Record(fields))
        }
        8 => {
            let n = usize::try_from(cur.read_u32()?).unwrap_or(0);
            let mut elems = Vec::with_capacity(n.min(256));
            for _ in 0..n {
                elems.push(decode_pattern(cur)?);
            }
            Ok(BcPattern::Array(elems))
        }
        9 => {
            let left = decode_pattern(cur)?;
            let right = decode_pattern(cur)?;
            Ok(BcPattern::Or(Box::new(left), Box::new(right)))
        }
        10 => Ok(BcPattern::ExtVariant {
            tag: cur.read_str()?,
            ctor_slot: cur.read_u16()?,
            payload: decode_opt_pattern(cur)?,
        }),
        tag => Err(bc_err(cur.label, format!("invalid BcPattern tag {tag}"))),
    }
}

/// Decodes a [`BcFunction`] from `cur`.
///
/// # Arguments
/// * `cur` - Active [`ByteReader`].
///
/// # Returns
/// Decoded [`BcFunction`].
///
/// # Errors
/// Returns [`OlangError`] on malformed instructions or EOF.
fn decode_function(cur: &mut ByteReader<'_>) -> OlangResult<BcFunction> {
    let name = cur.read_str()?;
    let arity = cur.read_u16()?;
    let code_count = usize::try_from(cur.read_u32()?).unwrap_or(0);
    let mut code = Vec::with_capacity(code_count.min(8192));
    for _ in 0..code_count {
        code.push(decode_instr(cur)?);
    }
    let line_count = usize::try_from(cur.read_u32()?).unwrap_or(0);
    let mut line_table = Vec::with_capacity(line_count.min(8192));
    for _ in 0..line_count {
        line_table.push(cur.read_u32()?);
    }
    let pat_count = usize::try_from(cur.read_u32()?).unwrap_or(0);
    let mut patterns = Vec::with_capacity(pat_count.min(1024));
    for _ in 0..pat_count {
        patterns.push(decode_pattern(cur)?);
    }
    let local_count = usize::try_from(cur.read_u32()?).unwrap_or(0);
    let mut local_names = Vec::with_capacity(local_count.min(1024));
    for _ in 0..local_count {
        local_names.push((cur.read_u16()?, cur.read_str()?));
    }
    Ok(BcFunction {
        name,
        arity,
        code,
        line_table,
        patterns,
        local_names,
    })
}

/// Decodes core v1 opcodes `0..=34` from `cur`.
///
/// # Arguments
/// * `op` - Opcode byte (`<= 34`).
/// * `cur` - Active [`ByteReader`].
///
/// # Returns
/// Decoded [`Instr`].
///
/// # Errors
/// Returns [`OlangError`] on invalid sub-tag or EOF.
fn decode_core_instr(op: u8, cur: &mut ByteReader<'_>) -> OlangResult<Instr> {
    match op {
        0 => Ok(Instr::Const(cur.read_u32()?)),
        1 => Ok(Instr::Pop),
        2 => Ok(Instr::Dup),
        3 => Ok(Instr::LoadLocal(cur.read_u16()?)),
        4 => Ok(Instr::StoreLocal(cur.read_u16()?)),
        5 => Ok(Instr::LoadCapture(cur.read_u16()?)),
        6 => Ok(Instr::LoadGlobal(cur.read_u32()?)),
        7 => Ok(Instr::StoreGlobal(cur.read_u32()?)),
        8 => Ok(Instr::MakeClosure {
            func_id: cur.read_u32()?,
            capture_count: cur.read_u16()?,
        }),
        9 => Ok(Instr::Call(cur.read_u16()?)),
        10 => Ok(Instr::Return),
        11 => Ok(Instr::Jump(cur.read_u32()?)),
        12 => Ok(Instr::JumpIfFalse(cur.read_u32()?)),
        13 => Ok(Instr::UnaryOp(UnaryOp::from_tag(
            cur.read_u8()?,
            cur.label,
        )?)),
        14 => Ok(Instr::BinaryOp(BinaryOp::from_tag(
            cur.read_u8()?,
            cur.label,
        )?)),
        15 => Ok(Instr::MakeTuple(cur.read_u16()?)),
        16 => Ok(Instr::MakeVariantNullary(cur.read_u32()?)),
        17 => Ok(Instr::MakeVariantUnary(cur.read_u32()?)),
        18 => Ok(Instr::MakeRecord(cur.read_u16()?)),
        19 => Ok(Instr::UpdateRecord(cur.read_u16()?)),
        20 => Ok(Instr::GetField(cur.read_u32()?)),
        21 => Ok(Instr::SetField(cur.read_u32()?)),
        22 => Ok(Instr::MakeArray(cur.read_u16()?)),
        23 => Ok(Instr::ArrayGet),
        24 => Ok(Instr::ArraySet),
        25 => Ok(Instr::MakeModule(cur.read_u16()?)),
        26 => Ok(Instr::OpenModule),
        27 => Ok(Instr::MakeLazy),
        28 => Ok(Instr::ForceLazy),
        29 => Ok(Instr::TryMatch {
            pat_idx: cur.read_u32()?,
            fail_pc: cur.read_u32()?,
        }),
        30 => Ok(Instr::PushTrap(cur.read_u32()?)),
        31 => Ok(Instr::PopTrap),
        32 => Ok(Instr::Raise),
        33 => Ok(Instr::HandleEffects),
        _ => Ok(Instr::PerformEffect),
    }
}

/// Decodes extended Phase 4B opcodes `35..=57` from `cur`.
///
/// # Arguments
/// * `op` - Opcode byte (`>= 35`).
/// * `cur` - Active [`ByteReader`].
///
/// # Returns
/// Decoded [`Instr`].
///
/// # Errors
/// Returns [`OlangError`] on unknown opcode byte or EOF.
fn decode_extended_instr(op: u8, cur: &mut ByteReader<'_>) -> OlangResult<Instr> {
    match op {
        35 => Ok(Instr::TailCall(cur.read_u16()?)),
        36 => Ok(Instr::TailCallMethod {
            method_const: cur.read_u32()?,
            arg_count: cur.read_u16()?,
        }),
        37 => Ok(Instr::SendMethod {
            method_const: cur.read_u32()?,
            arg_count: cur.read_u16()?,
        }),
        38 => Ok(Instr::SuperSendMethod {
            method_const: cur.read_u32()?,
            arg_count: cur.read_u16()?,
        }),
        39 => Ok(Instr::MakeObject(cur.read_u32()?)),
        40 => Ok(Instr::MergeParentObject),
        41 => Ok(Instr::MakeSuperView),
        42 => Ok(Instr::SetObjMethod(cur.read_u32()?)),
        43 => Ok(Instr::GetObjField(cur.read_u32()?)),
        44 => Ok(Instr::SetObjField(cur.read_u32()?)),
        45 => Ok(Instr::LoadObjFieldOrGlobal(cur.read_u32()?)),
        46 => Ok(Instr::CloneObject(cur.read_u16()?)),
        47 => Ok(Instr::InstantiateClass),
        48 => Ok(Instr::AllocExtCtor(cur.read_u32()?)),
        49 => Ok(Instr::LoadExtCtor(cur.read_u32()?)),
        50 => Ok(Instr::LoadExtCtorFromModule(cur.read_u32()?)),
        51 => Ok(Instr::LoadScopedExtCtor(cur.read_u32()?)),
        52 => Ok(Instr::MakeExtVariantNullary),
        53 => Ok(Instr::MakeExtVariantUnary),
        54 => Ok(Instr::MergeModules),
        55 => Ok(Instr::SealModule(cur.read_u16()?)),
        56 => Ok(Instr::LoadScopedGlobal(cur.read_u32()?)),
        57 => Ok(Instr::ResolveExternal {
            sym_const: cur.read_u32()?,
            arity: cur.read_u16()?,
        }),
        _ => Err(bc_err(cur.label, format!("invalid opcode byte {op}"))),
    }
}

/// Decodes a single [`Instr`] from `cur`.
///
/// # Arguments
/// * `cur` - Active [`ByteReader`].
///
/// # Returns
/// Decoded [`Instr`].
///
/// # Errors
/// Returns [`OlangError`] on invalid opcode tag or EOF.
fn decode_instr(cur: &mut ByteReader<'_>) -> OlangResult<Instr> {
    let op = cur.read_u8()?;
    if op <= 34 {
        decode_core_instr(op, cur)
    } else {
        decode_extended_instr(op, cur)
    }
}
