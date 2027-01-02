// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Pattern lowering, algebraic effect and exception handlers, constructors, and literal parsers.

use std::collections::BTreeMap;

use olang_error::OlangResult;
use olang_sema::resolve::value_name_key;
use olang_syntax::ast::{BoolLit, Constant, ConstructorHead, MatchArm, MatchRhs, Pattern};
use olang_types::compiler::{ExprId, PatId};

use crate::bytecode::{BcConst, BcPattern, Instr};

use super::{TailPos, UnitCompiler, VarFlavor};

impl UnitCompiler<'_> {
    /// Allocates a [`BcPattern`] in the active function's pattern pool and returns its index.
    ///
    /// # Arguments
    /// * `pat` - Compiled [`BcPattern`].
    ///
    /// # Returns
    /// Index into `patterns`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if the active function stack is empty.
    pub(crate) fn alloc_bc_pattern(&mut self, pat: BcPattern) -> OlangResult<u32> {
        let cur = self.cur()?;
        let idx = u32::try_from(cur.patterns.len()).unwrap_or(u32::MAX);
        cur.patterns.push(pat);
        Ok(idx)
    }

    /// Matches the value on top of the stack against `pat_id`, binding variables in scope or raising `Match_failure`.
    ///
    /// # Arguments
    /// * `pat_id` - Surface [`PatId`].
    ///
    /// # Returns
    /// Ordered `(ident, slot)` pairs bound by `pat_id`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    pub(crate) fn bind_irrefutable_or_checked_pat(
        &mut self,
        pat_id: PatId,
    ) -> OlangResult<Vec<(String, u16)>> {
        if let Some(vname) = self.pattern_single_var_name(pat_id) {
            let slot = self.cur()?.alloc_local(Some(&vname));
            self.cur()?.emit(Instr::StoreLocal(slot));
            self.cur()?
                .bind_in_scope(vname.clone(), slot, VarFlavor::Direct);
            return Ok(vec![(vname, slot)]);
        }
        let mut var_slots = BTreeMap::new();
        let bc_pat = self.lower_pattern(pat_id, &mut var_slots)?;
        let pidx = self.alloc_bc_pattern(bc_pat)?;
        let try_pc = self.cur()?.emit(Instr::TryMatch {
            pat_idx: pidx,
            fail_pc: 0,
        });
        let ok_jmp = self.cur()?.emit(Instr::Jump(0));
        let fail_pc = self.cur()?.next_pc();
        self.cur()?.patch_jump(try_pc, fail_pc);
        self.emit_raise_match_failure()?;
        let done_pc = self.cur()?.next_pc();
        self.cur()?.patch_jump(ok_jmp, done_pc);

        let mut bound = Vec::with_capacity(var_slots.len());
        for (vname, slot) in var_slots {
            self.cur()?
                .bind_in_scope(vname.clone(), slot, VarFlavor::Direct);
            bound.push((vname, slot));
        }
        Ok(bound)
    }

    /// Emits `Match_failure (source_file, line, 1)` construction and [`Instr::Raise`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if the function stack is empty.
    pub(super) fn emit_raise_match_failure(&mut self) -> OlangResult<()> {
        let line = i64::from(self.cur()?.current_line);
        let f_c = self.add_const(BcConst::String(self.source_file.clone()));
        let l_c = self.add_const(BcConst::Int(line));
        let c_c = self.add_const(BcConst::Int(1));
        let tag_c = self.add_str("Match_failure");
        self.cur()?.emit(Instr::Const(f_c));
        self.cur()?.emit(Instr::Const(l_c));
        self.cur()?.emit(Instr::Const(c_c));
        self.cur()?.emit(Instr::MakeTuple(3));
        self.cur()?.emit(Instr::MakeVariantUnary(tag_c));
        self.cur()?.emit(Instr::Raise);
        Ok(())
    }

    /// Lowers a surface [`PatId`] into a [`BcPattern`], sharing local slots across `Or` branches.
    ///
    /// # Arguments
    /// * `pat_id` - Surface pattern handle.
    /// * `var_slots` - Map `var_name -> local_slot` ensuring `p1 | p2` reuses identical slots.
    ///
    /// # Returns
    /// Compiled [`BcPattern`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on AST lookup failure.
    pub(crate) fn lower_pattern(
        &mut self,
        pat_id: PatId,
        var_slots: &mut BTreeMap<String, u16>,
    ) -> OlangResult<BcPattern> {
        let node = self.arena.get(pat_id)?;
        match &node.kind {
            Pattern::Any | Pattern::TypeDispatch(_) | Pattern::Extension { .. } => {
                Ok(BcPattern::Wildcard)
            }
            Pattern::Var(vn) => {
                let name = value_name_key(vn);
                let slot = self.get_or_alloc_pat_slot(&name, var_slots)?;
                Ok(BcPattern::Bind(slot))
            }
            Pattern::Alias { pat, alias } => {
                let inner = self.lower_pattern(*pat, var_slots)?;
                let slot = self.get_or_alloc_pat_slot(alias.as_str(), var_slots)?;
                Ok(BcPattern::Alias(Box::new(inner), slot))
            }
            Pattern::Constant(c) => Ok(BcPattern::Const(lower_constant(c))),
            Pattern::Interval { lo, hi } => {
                Ok(BcPattern::Interval(lower_constant(lo), lower_constant(hi)))
            }
            Pattern::Tuple { items, .. } => {
                let mut subs = Vec::with_capacity(items.len());
                for (_, sub_id) in items {
                    subs.push(self.lower_pattern(*sub_id, var_slots)?);
                }
                Ok(BcPattern::Tuple(subs))
            }
            Pattern::Construct { ctor, arg, .. } => {
                self.lower_ctor_pattern(pat_id, ctor, *arg, var_slots)
            }
            Pattern::PolyVariant { tag, arg } => {
                let payload = match arg {
                    Some(a) => Some(Box::new(self.lower_pattern(*a, var_slots)?)),
                    None => None,
                };
                Ok(BcPattern::Variant {
                    tag: format!("`{}", tag.as_str()),
                    payload,
                })
            }
            Pattern::Record { fields, .. } => {
                let mut rfields = Vec::with_capacity(fields.len());
                for rf in fields {
                    let fname = rf.field.name.as_str().to_owned();
                    let sub = if let Some(sub_id) = rf.pat {
                        self.lower_pattern(sub_id, var_slots)?
                    } else {
                        let slot = self.get_or_alloc_pat_slot(&fname, var_slots)?;
                        BcPattern::Bind(slot)
                    };
                    rfields.push((fname, sub));
                }
                Ok(BcPattern::Record(rfields))
            }
            Pattern::Array { elems, .. } => {
                let mut subs = Vec::with_capacity(elems.len());
                for &eid in elems {
                    subs.push(self.lower_pattern(eid, var_slots)?);
                }
                Ok(BcPattern::Array(subs))
            }
            Pattern::Or { left, right } => {
                let l = self.lower_pattern(*left, var_slots)?;
                let r = self.lower_pattern(*right, var_slots)?;
                Ok(BcPattern::Or(Box::new(l), Box::new(r)))
            }
            Pattern::Constraint { pat, .. }
            | Pattern::Attributed { pat, .. }
            | Pattern::Lazy(pat)
            | Pattern::Exception(pat)
            | Pattern::Open { pat, .. } => self.lower_pattern(*pat, var_slots),
            Pattern::UnpackModule { name, .. } => {
                if let Some(u) = name {
                    let slot = self.get_or_alloc_pat_slot(u.as_str(), var_slots)?;
                    Ok(BcPattern::Bind(slot))
                } else {
                    Ok(BcPattern::Wildcard)
                }
            }
            Pattern::Effect { eff_pat, cont_pat } => {
                let ep = self.lower_pattern(*eff_pat, var_slots)?;
                let cp = self.lower_pattern(*cont_pat, var_slots)?;
                Ok(BcPattern::Tuple(vec![ep, cp]))
            }
        }
    }

    /// Lowers a constructor pattern (`None`, `Some p`, `[]`, `h :: t`, or extensible `Ex p`).
    ///
    /// # Arguments
    /// * `pat_id` - Enclosing constructor pattern [`PatId`] used to query extensible variant types.
    /// * `ctor` - [`ConstructorHead`].
    /// * `arg` - Optional payload [`PatId`].
    /// * `var_slots` - Shared variable slot table.
    ///
    /// # Returns
    /// Compiled [`BcPattern::Variant`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on AST lookup failure.
    fn lower_ctor_pattern(
        &mut self,
        pat_id: PatId,
        ctor: &ConstructorHead<PatId>,
        arg: Option<PatId>,
        var_slots: &mut BTreeMap<String, u16>,
    ) -> OlangResult<BcPattern> {
        match ctor {
            ConstructorHead::Nil => Ok(BcPattern::Variant {
                tag: String::from("[]"),
                payload: None,
            }),
            ConstructorHead::Cons(hd, tl) => {
                let hp = self.lower_pattern(*hd, var_slots)?;
                let tp = self.lower_pattern(*tl, var_slots)?;
                Ok(BcPattern::Variant {
                    tag: String::from("::"),
                    payload: Some(Box::new(BcPattern::Tuple(vec![hp, tp]))),
                })
            }
            ConstructorHead::Named(qid) => {
                if self.is_extensible_ty(self.typed.pat_types.get(&pat_id).copied()) {
                    return self.lower_ext_ctor_pattern(qid, arg, var_slots);
                }
                let payload = match arg {
                    Some(a) => Some(Box::new(self.lower_pattern(a, var_slots)?)),
                    None => None,
                };
                Ok(BcPattern::Variant {
                    tag: qid.name.as_str().to_owned(),
                    payload,
                })
            }
        }
    }

    /// Returns existing or freshly allocated local slot for pattern variable `name`.
    ///
    /// # Arguments
    /// * `name` - Variable identifier.
    /// * `var_slots` - Active pattern variable table.
    ///
    /// # Returns
    /// Local slot index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if the active function stack is empty.
    fn get_or_alloc_pat_slot(
        &mut self,
        name: &str,
        var_slots: &mut BTreeMap<String, u16>,
    ) -> OlangResult<u16> {
        if let Some(&existing) = var_slots.get(name) {
            return Ok(existing);
        }
        let slot = self.cur()?.alloc_local(Some(name));
        var_slots.insert(name.to_owned(), slot);
        Ok(slot)
    }

    /// Compiles `match scrutinee with | arms` (supporting normal, `exception`, and 5.3 `effect` arms).
    ///
    /// # Arguments
    /// * `scrutinee` - Scrutinee [`ExprId`].
    /// * `arms` - Ordered [`MatchArm`] slice.
    /// * `pos` - Syntactic [`TailPos`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    pub(super) fn compile_match(
        &mut self,
        scrutinee: ExprId,
        arms: &[MatchArm],
        pos: TailPos,
    ) -> OlangResult<()> {
        let mut val_arms = Vec::new();
        let mut exn_arms = Vec::new();
        let mut eff_arms = Vec::new();
        for arm in arms {
            let pnode = self.arena.get(arm.pat)?;
            match &pnode.kind {
                Pattern::Exception(inner_p) => {
                    exn_arms.push(MatchArm {
                        pat: *inner_p,
                        guard: arm.guard,
                        rhs: arm.rhs.clone(),
                        span: arm.span,
                    });
                }
                Pattern::Effect { .. } => eff_arms.push(arm.clone()),
                Pattern::Any
                | Pattern::Var(_)
                | Pattern::Alias { .. }
                | Pattern::Constant(_)
                | Pattern::Interval { .. }
                | Pattern::Tuple { .. }
                | Pattern::Construct { .. }
                | Pattern::PolyVariant { .. }
                | Pattern::Record { .. }
                | Pattern::Array { .. }
                | Pattern::Or { .. }
                | Pattern::Constraint { .. }
                | Pattern::TypeDispatch(_)
                | Pattern::Lazy(_)
                | Pattern::UnpackModule { .. }
                | Pattern::Open { .. }
                | Pattern::Attributed { .. }
                | Pattern::Extension { .. } => val_arms.push(arm.clone()),
            }
        }
        if !eff_arms.is_empty() {
            return self.compile_effect_match(scrutinee, &val_arms, &exn_arms, &eff_arms);
        }
        if exn_arms.is_empty() {
            self.compile_expr(scrutinee)?;
            let scrut_slot = self.cur()?.alloc_local(None);
            self.cur()?.emit(Instr::StoreLocal(scrut_slot));
            return self.compile_value_match_arms(scrut_slot, &val_arms, None, pos);
        }
        let trap_pc = self.cur()?.emit(Instr::PushTrap(0));
        self.compile_expr(scrutinee)?;
        self.cur()?.emit(Instr::PopTrap);
        let scrut_slot = self.cur()?.alloc_local(None);
        self.cur()?.emit(Instr::StoreLocal(scrut_slot));
        self.compile_value_match_arms(scrut_slot, &val_arms, None, pos)?;
        let done_jmp = self.cur()?.emit(Instr::Jump(0));
        let exn_pc = self.cur()?.next_pc();
        self.cur()?.patch_jump(trap_pc, exn_pc);
        let exn_slot = self.cur()?.alloc_local(None);
        self.cur()?.emit(Instr::StoreLocal(exn_slot));
        self.compile_value_match_arms(exn_slot, &exn_arms, Some(exn_slot), pos)?;
        let end_pc = self.cur()?.next_pc();
        self.cur()?.patch_jump(done_jmp, end_pc);
        Ok(())
    }

    /// Compiles OCaml 5.3/5.5 `match scrutinee with | val_arms | exception exn_arms | effect eff_arms`.
    ///
    /// Lowers the 4 handler components `(body_thunk, retc, exnc, effc)` and emits [`Instr::HandleEffects`].
    ///
    /// # Arguments
    /// * `scrutinee` - Delimited computation [`ExprId`].
    /// * `val_arms` - Value return arms.
    /// * `exn_arms` - Exception handler arms.
    /// * `eff_arms` - Deep effect handler arms (`effect eff_pat, cont_pat -> rhs`).
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_effect_match(
        &mut self,
        scrutinee: ExprId,
        val_arms: &[MatchArm],
        exn_arms: &[MatchArm],
        eff_arms: &[MatchArm],
    ) -> OlangResult<()> {
        let line = self.cur()?.current_line;
        // 1. body_thunk: fun () -> scrutinee
        let body_fid = self.begin_function("<eff_body>", 1, line);
        let _ = self.cur()?.alloc_local(None);
        self.compile_expr(scrutinee)?;
        self.cur()?.emit(Instr::Return);
        let (_, body_caps) = self.end_function();
        self.emit_closure_creation(body_fid, &body_caps)?;

        // 2. retc: fun v -> match v with val_arms
        let ret_fid = self.begin_function("<eff_retc>", 1, line);
        let v_slot = self.cur()?.alloc_local(None);
        if val_arms.is_empty() {
            self.cur()?.emit(Instr::LoadLocal(v_slot));
        } else {
            self.compile_value_match_arms(v_slot, val_arms, None, TailPos::Tail)?;
        }
        self.cur()?.emit(Instr::Return);
        let (_, ret_caps) = self.end_function();
        self.emit_closure_creation(ret_fid, &ret_caps)?;

        // 3. exnc: fun exn -> match exn with exn_arms | _ -> raise exn
        let exn_fid = self.begin_function("<eff_exnc>", 1, line);
        let e_slot = self.cur()?.alloc_local(None);
        self.compile_value_match_arms(e_slot, exn_arms, Some(e_slot), TailPos::Tail)?;
        self.cur()?.emit(Instr::Return);
        let (_, exn_caps) = self.end_function();
        self.emit_closure_creation(exn_fid, &exn_caps)?;

        // 4. effc: fun eff k -> match (eff, k) with | eff_arm -> Some rhs | _ -> None
        let eff_fid = self.begin_function("<eff_effc>", 2, line);
        let eff_slot = self.cur()?.alloc_local(None);
        let k_slot = self.cur()?.alloc_local(None);
        self.cur()?.emit(Instr::LoadLocal(eff_slot));
        self.cur()?.emit(Instr::LoadLocal(k_slot));
        self.cur()?.emit(Instr::MakeTuple(2));
        let pair_slot = self.cur()?.alloc_local(None);
        self.cur()?.emit(Instr::StoreLocal(pair_slot));
        self.compile_effc_arms(pair_slot, eff_arms)?;
        self.cur()?.emit(Instr::Return);
        let (_, eff_caps) = self.end_function();
        self.emit_closure_creation(eff_fid, &eff_caps)?;

        self.cur()?.emit(Instr::HandleEffects);
        Ok(())
    }

    /// Compiles `effc` arms returning `Some rhs` on match or `None` to forward unhandled effects.
    ///
    /// # Arguments
    /// * `pair_slot` - Local slot holding `(eff_val, cont_val)`.
    /// * `eff_arms` - Effect handler arms.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_effc_arms(&mut self, pair_slot: u16, eff_arms: &[MatchArm]) -> OlangResult<()> {
        let some_idx = self.add_str("Some");
        let none_idx = self.add_str("None");
        let mut end_jumps = Vec::with_capacity(eff_arms.len());
        for arm in eff_arms {
            self.set_span(arm.span);
            let mut var_slots = BTreeMap::new();
            let bc_pat = self.lower_pattern(arm.pat, &mut var_slots)?;
            let pidx = self.alloc_bc_pattern(bc_pat)?;
            self.cur()?.emit(Instr::LoadLocal(pair_slot));
            let fail_jmp = self.cur()?.emit(Instr::TryMatch {
                pat_idx: pidx,
                fail_pc: 0,
            });
            self.cur()?.scopes.push(BTreeMap::new());
            for (vname, slot) in var_slots {
                self.cur()?.bind_in_scope(vname, slot, VarFlavor::Direct);
            }
            let guard_jmp = if let Some(g) = arm.guard {
                self.compile_expr(g)?;
                Some(self.cur()?.emit(Instr::JumpIfFalse(0)))
            } else {
                None
            };
            match &arm.rhs {
                MatchRhs::Expr(rhs_e) => self.compile_expr(*rhs_e)?,
                MatchRhs::RefutationDot => self.emit_raise_match_failure()?,
            }
            self.cur()?.emit(Instr::MakeVariantUnary(some_idx));
            let _ = self.cur()?.scopes.pop();
            end_jumps.push(self.cur()?.emit(Instr::Jump(0)));
            let next_arm_pc = self.cur()?.next_pc();
            self.cur()?.patch_jump(fail_jmp, next_arm_pc);
            if let Some(gj) = guard_jmp {
                self.cur()?.patch_jump(gj, next_arm_pc);
            }
        }
        self.cur()?.emit(Instr::MakeVariantNullary(none_idx));
        let done_pc = self.cur()?.next_pc();
        for j in end_jumps {
            self.cur()?.patch_jump(j, done_pc);
        }
        Ok(())
    }

    /// Compiles `try body with | arms` (supporting pure exception traps and OCaml 5.3+ `effect` arms).
    ///
    /// # Arguments
    /// * `body` - Protected [`ExprId`].
    /// * `arms` - Exception and/or OCaml 5.3+ `effect` [`MatchArm`]s.
    /// * `pos` - Syntactic [`TailPos`] of exception handler arms.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    pub(super) fn compile_try(
        &mut self,
        body: ExprId,
        arms: &[MatchArm],
        pos: TailPos,
    ) -> OlangResult<()> {
        let mut exn_arms = Vec::new();
        let mut eff_arms = Vec::new();
        for arm in arms {
            if self.is_effect_arm_pattern(arm.pat) {
                eff_arms.push(arm.clone());
            } else {
                exn_arms.push(arm.clone());
            }
        }
        if !eff_arms.is_empty() {
            return self.compile_effect_match(body, &[], &exn_arms, &eff_arms);
        }
        let trap_pc = self.cur()?.emit(Instr::PushTrap(0));
        self.compile_expr(body)?;
        self.cur()?.emit(Instr::PopTrap);
        let done_jmp = self.cur()?.emit(Instr::Jump(0));
        let handler_pc = self.cur()?.next_pc();
        self.cur()?.patch_jump(trap_pc, handler_pc);
        let exn_slot = self.cur()?.alloc_local(None);
        self.cur()?.emit(Instr::StoreLocal(exn_slot));
        self.compile_value_match_arms(exn_slot, &exn_arms, Some(exn_slot), pos)?;
        let end_pc = self.cur()?.next_pc();
        self.cur()?.patch_jump(done_jmp, end_pc);
        Ok(())
    }

    /// Compiles sequential value/exception [`MatchArm`]s against `scrut_slot`.
    ///
    /// When `reraise_slot` is `Some(slot)`, re-raises `slot` on fallthrough; otherwise raises `Match_failure`.
    ///
    /// # Arguments
    /// * `scrut_slot` - Local slot holding the scrutinee value.
    /// * `arms` - Match arms to test.
    /// * `reraise_slot` - Optional exception slot to re-raise if no arm matches.
    /// * `pos` - Syntactic [`TailPos`] of each arm RHS.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    pub(super) fn compile_value_match_arms(
        &mut self,
        scrut_slot: u16,
        arms: &[MatchArm],
        reraise_slot: Option<u16>,
        pos: TailPos,
    ) -> OlangResult<()> {
        let mut end_jumps = Vec::with_capacity(arms.len());
        for arm in arms {
            self.set_span(arm.span);
            if self.pattern_contains_lazy(arm.pat) {
                self.cur()?.emit(Instr::LoadLocal(scrut_slot));
                self.cur()?.emit(Instr::ForceLazy);
                self.cur()?.emit(Instr::StoreLocal(scrut_slot));
            }
            let mut var_slots = BTreeMap::new();
            let bc_pat = self.lower_pattern(arm.pat, &mut var_slots)?;
            let pidx = self.alloc_bc_pattern(bc_pat)?;
            self.cur()?.emit(Instr::LoadLocal(scrut_slot));
            let fail_jmp = self.cur()?.emit(Instr::TryMatch {
                pat_idx: pidx,
                fail_pc: 0,
            });
            self.cur()?.scopes.push(BTreeMap::new());
            for (vname, slot) in var_slots {
                self.cur()?.bind_in_scope(vname, slot, VarFlavor::Direct);
            }
            let guard_jmp = if let Some(g) = arm.guard {
                self.compile_expr(g)?;
                Some(self.cur()?.emit(Instr::JumpIfFalse(0)))
            } else {
                None
            };
            match &arm.rhs {
                MatchRhs::Expr(rhs_e) => self.compile_expr_pos(*rhs_e, pos)?,
                MatchRhs::RefutationDot => self.emit_raise_match_failure()?,
            }
            let _ = self.cur()?.scopes.pop();
            end_jumps.push(self.cur()?.emit(Instr::Jump(0)));
            let next_pc = self.cur()?.next_pc();
            self.cur()?.patch_jump(fail_jmp, next_pc);
            if let Some(gj) = guard_jmp {
                self.cur()?.patch_jump(gj, next_pc);
            }
        }
        if let Some(exn_s) = reraise_slot {
            self.cur()?.emit(Instr::LoadLocal(exn_s));
            self.cur()?.emit(Instr::Raise);
        } else {
            self.emit_raise_match_failure()?;
        }
        let done_pc = self.cur()?.next_pc();
        for j in end_jumps {
            self.cur()?.patch_jump(j, done_pc);
        }
        Ok(())
    }

    /// Checks whether `pat_id` is a top-level `lazy p` pattern requiring `ForceLazy`.
    ///
    /// # Arguments
    /// * `pat_id` - Pattern handle.
    ///
    /// # Returns
    /// `true` if `pat_id` is `Pattern::Lazy`.
    fn pattern_contains_lazy(&self, pat_id: PatId) -> bool {
        self.arena
            .get(pat_id)
            .is_ok_and(|n| matches!(n.kind, Pattern::Lazy(_)))
    }

    /// Checks whether `pat_id` is a top-level OCaml 5.3+ `effect eff_pat, cont_pat` arm pattern.
    ///
    /// # Arguments
    /// * `pat_id` - Pattern handle.
    ///
    /// # Returns
    /// `true` if `pat_id` is [`Pattern::Effect`].
    fn is_effect_arm_pattern(&self, pat_id: PatId) -> bool {
        self.arena
            .get(pat_id)
            .is_ok_and(|n| matches!(n.kind, Pattern::Effect { .. }))
    }

    /// Compiles variant or list constructor application (`[]`, `h :: t`, `None`, `Some x`).
    ///
    /// # Arguments
    /// * `expr_id` - Enclosing constructor expression [`ExprId`].
    /// * `ctor` - [`ConstructorHead`].
    /// * `arg` - Optional payload [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    pub(super) fn compile_construct(
        &mut self,
        expr_id: ExprId,
        ctor: &ConstructorHead<ExprId>,
        arg: Option<ExprId>,
    ) -> OlangResult<()> {
        match ctor {
            ConstructorHead::Nil => {
                let idx = self.add_str("[]");
                self.cur()?.emit(Instr::MakeVariantNullary(idx));
            }
            ConstructorHead::Cons(hd, tl) => {
                let idx = self.add_str("::");
                self.compile_expr(*hd)?;
                self.compile_expr(*tl)?;
                self.cur()?.emit(Instr::MakeTuple(2));
                self.cur()?.emit(Instr::MakeVariantUnary(idx));
            }
            ConstructorHead::Named(qid) => {
                if self.is_extensible_ty(self.typed.expr_types.get(&expr_id).copied()) {
                    self.emit_load_ext_ctor_qid(qid)?;
                    if let Some(a) = arg {
                        self.compile_expr(a)?;
                        self.cur()?.emit(Instr::MakeExtVariantUnary);
                    } else {
                        self.cur()?.emit(Instr::MakeExtVariantNullary);
                    }
                    return Ok(());
                }
                let idx = self.add_str(qid.name.as_str());
                if let Some(a) = arg {
                    self.compile_expr(a)?;
                    self.cur()?.emit(Instr::MakeVariantUnary(idx));
                } else {
                    self.cur()?.emit(Instr::MakeVariantNullary(idx));
                }
            }
        }
        Ok(())
    }

    /// Compiles record construction `{ f = v }` or functional update `{ base with f = v }`.
    ///
    /// # Arguments
    /// * `base` - Optional base record [`ExprId`].
    /// * `fields` - Field initializers.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    pub(super) fn compile_record_expr(
        &mut self,
        base: Option<ExprId>,
        fields: &[olang_syntax::ast::RecordExprField],
    ) -> OlangResult<()> {
        if let Some(b) = base {
            self.compile_expr(b)?;
        }
        for rf in fields {
            let fname = rf.field.name.as_str();
            let f_c = self.add_str(fname);
            self.cur()?.emit(Instr::Const(f_c));
            if let Some(val_e) = rf.value {
                self.compile_expr(val_e)?;
            } else {
                self.emit_load_var(fname)?;
            }
        }
        let n = u16::try_from(fields.len()).unwrap_or(u16::MAX);
        if base.is_some() {
            self.cur()?.emit(Instr::UpdateRecord(n));
        } else {
            self.cur()?.emit(Instr::MakeRecord(n));
        }
        Ok(())
    }

    /// Compiles `assert cond` (raising `Assert_failure (file, line, 1)` on `false`).
    ///
    /// # Arguments
    /// * `cond` - Asserted boolean expression.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    pub(super) fn compile_assert(&mut self, cond: ExprId) -> OlangResult<()> {
        self.compile_expr(cond)?;
        let jf = self.cur()?.emit(Instr::JumpIfFalse(0));
        let uc = self.add_const(BcConst::Unit);
        self.cur()?.emit(Instr::Const(uc));
        let jend = self.cur()?.emit(Instr::Jump(0));
        let fail_pc = self.cur()?.next_pc();
        self.cur()?.patch_jump(jf, fail_pc);

        let line = i64::from(self.cur()?.current_line);
        let fc = self.add_const(BcConst::String(self.source_file.clone()));
        let lc = self.add_const(BcConst::Int(line));
        let cc = self.add_const(BcConst::Int(1));
        let tag = self.add_str("Assert_failure");
        self.cur()?.emit(Instr::Const(fc));
        self.cur()?.emit(Instr::Const(lc));
        self.cur()?.emit(Instr::Const(cc));
        self.cur()?.emit(Instr::MakeTuple(3));
        self.cur()?.emit(Instr::MakeVariantUnary(tag));
        self.cur()?.emit(Instr::Raise);

        let end_pc = self.cur()?.next_pc();
        self.cur()?.patch_jump(jend, end_pc);
        Ok(())
    }

    /// Compiles `lazy inner` into a 0-arg thunk wrapped in [`Instr::MakeLazy`].
    ///
    /// # Arguments
    /// * `inner` - Deferred expression.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    pub(super) fn compile_lazy(&mut self, inner: ExprId) -> OlangResult<()> {
        let line = self.cur()?.current_line;
        let fid = self.begin_function("<lazy>", 0, line);
        self.compile_expr(inner)?;
        self.cur()?.emit(Instr::Return);
        let (_, caps) = self.end_function();
        self.emit_closure_creation(fid, &caps)?;
        self.cur()?.emit(Instr::MakeLazy);
        Ok(())
    }
}

/// Converts a surface AST [`Constant`] into a constant-pool [`BcConst`].
///
/// # Arguments
/// * `c` - Surface [`Constant`].
///
/// # Returns
/// Equivalent [`BcConst`].
pub(super) fn lower_constant(c: &Constant) -> BcConst {
    match c {
        Constant::Int(raw, suffix) => match suffix {
            olang_syntax::lexer::IntSuffix::Int32 => BcConst::Int32(parse_ocaml_i32(raw)),
            olang_syntax::lexer::IntSuffix::Int64 => BcConst::Int64(parse_ocaml_i64(raw)),
            olang_syntax::lexer::IntSuffix::NativeInt => BcConst::Nativeint(parse_ocaml_i64(raw)),
            olang_syntax::lexer::IntSuffix::Int63 => BcConst::Int(parse_ocaml_i64(raw)),
        },
        Constant::Float(raw) => BcConst::FloatBits(parse_ocaml_float(raw).to_bits()),
        Constant::Char(b) => BcConst::Char(*b),
        Constant::String(bytes) => BcConst::String(String::from_utf8_lossy(bytes).into_owned()),
        Constant::RawString { body, .. } => BcConst::String(body.clone()),
        Constant::Bool(BoolLit::False) => BcConst::Bool(false),
        Constant::Bool(BoolLit::True) => BcConst::Bool(true),
        Constant::Unit => BcConst::Unit,
    }
}

/// Parses an OCaml decimal, hex (`0x`), octal (`0o`), or binary (`0b`) integer literal into `(is_neg, magnitude_u64)`.
///
/// # Arguments
/// * `raw` - Raw integer token string (possibly prefixed with `-` or `+` and containing `_`).
///
/// # Returns
/// Pair `(is_negative, unsigned_magnitude)`.
fn parse_ocaml_signed_magnitude(raw: &str) -> (bool, u64) {
    let cleaned: String = raw.chars().filter(|&ch| ch != '_').collect();
    let trimmed = cleaned.trim();
    let (neg, digits) = trimmed.strip_prefix('-').map_or_else(
        || (false, trimmed.strip_prefix('+').unwrap_or(trimmed)),
        |rest| (true, rest),
    );
    let (radix, body) = digits
        .strip_prefix("0x")
        .or_else(|| digits.strip_prefix("0X"))
        .map(|h| (16, h))
        .or_else(|| {
            digits
                .strip_prefix("0o")
                .or_else(|| digits.strip_prefix("0O"))
                .map(|o| (8, o))
        })
        .or_else(|| {
            digits
                .strip_prefix("0b")
                .or_else(|| digits.strip_prefix("0B"))
                .map(|b| (2, b))
        })
        .unwrap_or((10, digits));
    let mag = u64::from_str_radix(body, radix).unwrap_or(0);
    (neg, mag)
}

/// Parses an OCaml 64-bit integer literal (`int`, `int64`, `nativeint`) with two's-complement wraparound.
///
/// # Arguments
/// * `raw` - Raw integer literal text.
///
/// # Returns
/// Signed 64-bit integer value.
fn parse_ocaml_i64(raw: &str) -> i64 {
    let (neg, mag) = parse_ocaml_signed_magnitude(raw);
    let val = i64::from_ne_bytes(mag.to_ne_bytes());
    if neg { val.wrapping_neg() } else { val }
}

/// Parses an OCaml 32-bit `int32` literal (`l` suffix) with two's-complement wraparound without `as` casts.
///
/// # Arguments
/// * `raw` - Raw integer literal text.
///
/// # Returns
/// Signed 32-bit integer value.
fn parse_ocaml_i32(raw: &str) -> i32 {
    let (neg, mag) = parse_ocaml_signed_magnitude(raw);
    let lo = u32::try_from(mag & 0xFFFF_FFFF_u64).unwrap_or(0);
    let val = i32::from_ne_bytes(lo.to_ne_bytes());
    if neg { val.wrapping_neg() } else { val }
}

/// Parses an OCaml floating-point literal with `_` separators.
///
/// # Arguments
/// * `raw` - Raw float token string.
///
/// # Returns
/// Parsed `f64` value.
fn parse_ocaml_float(raw: &str) -> f64 {
    let cleaned: String = raw.chars().filter(|&ch| ch != '_').collect();
    cleaned.parse::<f64>().unwrap_or(0.0)
}
