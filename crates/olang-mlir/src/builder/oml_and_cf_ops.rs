// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Hloml effect/concurrency ops, OmlBuilder representation ops, and textual LlvmDialectBuilder ops.

use super::hloml_ops::HlomlBuilder;
use super::op_spec::FunctionBuilder;
use super::{AttrFlag, BuiltinScalarType, HlomlType, MlirAttr, MlirType, OmlType, SsaVal};
use olang_types::BoundsCheckMode;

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

impl HlomlBuilder<'_> {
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
    pub(super) fb: &'a mut FunctionBuilder,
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
    pub(super) fb: &'a mut FunctionBuilder,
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
