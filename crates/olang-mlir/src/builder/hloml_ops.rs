// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! High-Level OCaml 5 (`hloml`) binary/comparison op enums and typed HlomlBuilder constructors.

use super::op_spec::FunctionBuilder;
use super::{AttrFlag, BuiltinScalarType, HlomlType, MlirAttr, MlirType, SsaVal};
use olang_types::BoundsCheckMode;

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

/// Strongly typed High-Level OCaml 5 (`hloml`) dialect operation builder.
#[derive(Debug)]
pub struct HlomlBuilder<'a> {
    /// Underlying [`FunctionBuilder`].
    pub(super) fb: &'a mut FunctionBuilder,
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
    pub(super) fn ensure_any_array(&mut self, container: SsaVal) -> SsaVal {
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
}
