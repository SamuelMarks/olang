// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Bytecode instruction set architecture, `.ocmo` / `.ocma` / executable codec, and verifier.
//!
//! Encodes and decodes deterministic `OLANGBC\x01` binary bytecode modules protected by a
//! 32-byte `SHA-256` payload digest, supporting single compilation units (`.ocmo`/`.cmo`),
//! bytecode archives (`.ocma`/`.cma`), and standalone `#!` shebang executables.

/// Binary `OLANGBC\x01` wire serializer and bounds-checked reader for bytecode units.
mod wire_codec;

use std::path::Path;

use olang_error::{OlangError, OlangResult};
use sha2::{Digest, Sha256};

use self::wire_codec::{
    ByteReader, decode_unit, encode_unit, len_to_u32, strip_optional_shebang_bytes, write_u32,
};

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
    pub(super) const fn to_tag(self) -> u8 {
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
    pub(super) fn from_tag(tag: u8, artifact: &str) -> OlangResult<Self> {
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
    pub(super) const fn to_tag(self) -> u8 {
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
    pub(super) fn from_tag(tag: u8, artifact: &str) -> OlangResult<Self> {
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
