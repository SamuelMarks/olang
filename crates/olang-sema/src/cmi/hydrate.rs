// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! BinarySemSigGraph hydration into TypeArena and LexicalEnv with nominal stamp alignment.

use super::DemandModuleHook;
use super::wire_schema::{
    BinaryClassInfo, BinaryCtorInfo, BinaryCtorPayload, BinaryFieldInfo, BinaryFunctorParam,
    BinaryModuleSigBody, BinaryParamLabel, BinaryPolyTagSpec, BinarySemSig, BinarySemSigGraph,
    BinarySemTypeKind, BinarySigOrderedItem, BinaryStampOrigin, BinaryTy, BinaryTypeDeclInfo,
    BinaryTypeVarState, DestructiveAliasMarker,
};
use crate::resolve::LexicalEnv;
use crate::types::ClassInfo;
use crate::types::CtorInfo;
use crate::types::CtorPayload;
use crate::types::FieldInfo;
use crate::types::ImmediateFlag;
use crate::types::ModuleSigBody;
use crate::types::ObjMethodEntry;
use crate::types::ObjRowId;
use crate::types::ObjRowState;
use crate::types::PolyRowId;
use crate::types::PolyRowState;
use crate::types::PolyTagSpec;
use crate::types::SemFunctorParam;
use crate::types::SemSig;
use crate::types::SemTypeKind;
use crate::types::SigId;
use crate::types::SigModuleEntry;
use crate::types::SigOrderedItem;
use crate::types::SigValueEntry;
use crate::types::Ty;
use crate::types::TypeArena;
use crate::types::TypeDeclInfo;
use crate::types::TypeId;
use crate::types::TypeScheme;
use crate::types::TypeVarState;
use crate::types::WeakFlag;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_syntax::ast::ClosedFlag;
use olang_syntax::ast::ParamLabel;
use olang_syntax::ast::PolyVariantKind;
use olang_types::compiler::ExternalTypeTag;
use olang_types::compiler::LabelIdent;
use olang_types::compiler::StampId;
use olang_types::compiler::TypeLevel;
use olang_types::compiler::TypeVarId;
use olang_types::compiler::UpperIdent;
use olang_types::span::ByteOffset;
use olang_types::span::SourceSpan;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::path::Path;

/// Evaluation state of a `BinaryTy` slot during cycle-checked arena materialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TyHydrateSlot {
    /// Not yet visited.
    Unvisited,
    /// Currently on the active recursion stack.
    Visiting,
    /// Allocated in target [`TypeArena`].
    Ready(TypeId),
}

/// Resolution result for a stamp slot during hydration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StampResolutionKind {
    /// Resolved against an already-loaded external module or reserved `< 100` built-in stamp.
    ReusedLive(StampId),
    /// Minted fresh in the target [`TypeArena`] (local declaration or standalone fallback).
    MintedFresh(StampId),
}

impl StampResolutionKind {
    /// Extracts the underlying [`StampId`].
    ///
    /// # Returns
    /// Resolved [`StampId`].
    pub(super) const fn stamp(self) -> StampId {
        match self {
            Self::ReusedLive(s) | Self::MintedFresh(s) => s,
        }
    }
}

impl BinarySemSigGraph {
    /// Hydrates this [`BinarySemSigGraph`] directly into `(arena, env)` in `O(subgraph_size)`
    /// without re-parsing `.mli` text, returning the hydrated root [`SigId`].
    ///
    /// Resolves external stamps (`"Base.box"`, `"M.Sub.t"`) against `env` so nominal type equality
    /// holds across separate-compilation diamond dependency graphs.
    ///
    /// # Arguments
    /// * `path` - Artifact path for error reporting.
    /// * `arena` - Target [`TypeArena`].
    /// * `env` - Target [`LexicalEnv`] supplying already-loaded external modules.
    ///
    /// # Returns
    /// Hydrated root [`SigId`] in `arena`.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] if any serialized table index is out of bounds.
    pub fn hydrate_into_arena(
        &self,
        path: &Path,
        arena: &mut TypeArena,
        env: &mut LexicalEnv,
    ) -> OlangResult<SigId> {
        let mut no_loader = |_mod_name: &str,
                             _a: &mut TypeArena,
                             _e: &mut LexicalEnv|
         -> OlangResult<()> { Ok(()) };
        self.hydrate_with_demand_hook(path, arena, env, &mut no_loader)
    }

    /// Hydrates this [`BinarySemSigGraph`] into `(arena, env)` and registers `self.unit_name` as a root module in `env`.
    ///
    /// # Arguments
    /// * `path` - Artifact path for error reporting.
    /// * `arena` - Target [`TypeArena`].
    /// * `env` - Target [`LexicalEnv`].
    ///
    /// # Returns
    /// Pair `(module_stamp, root_sig_id)`.
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid binary indices.
    pub fn hydrate_and_register_module(
        &self,
        path: &Path,
        arena: &mut TypeArena,
        env: &mut LexicalEnv,
    ) -> OlangResult<(StampId, SigId)> {
        let sig_id = self.hydrate_into_arena(path, arena, env)?;
        let mstamp = arena.fresh_stamp();
        env.insert_module(&self.unit_name, mstamp, sig_id, None);
        Ok((mstamp, sig_id))
    }

    /// Hydrates `self` into `(arena, env)` invoking `ensure_ext_module` whenever an external module
    /// path's root unit is not yet present in `env`.
    ///
    /// # Arguments
    /// * `path` - Artifact path for diagnostics.
    /// * `arena` - Target [`TypeArena`].
    /// * `env` - Target [`LexicalEnv`].
    /// * `ensure_ext_module` - Callback ensuring a referenced root module name is demand-loaded into `env`.
    ///
    /// # Returns
    /// Hydrated root [`SigId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on demand-load failure or out-of-bounds binary indices.
    pub(super) fn hydrate_with_demand_hook(
        &self,
        path: &Path,
        arena: &mut TypeArena,
        env: &mut LexicalEnv,
        ensure_ext_module: &mut DemandModuleHook<'_>,
    ) -> OlangResult<SigId> {
        let mut stamp_res = Vec::with_capacity(self.stamps.len());
        for entry in &self.stamps {
            stamp_res.push(resolve_or_mint_stamp(
                &entry.origin,
                arena,
                env,
                ensure_ext_module,
            )?);
        }
        let stamp_map: Vec<StampId> = stamp_res.iter().map(|r| r.stamp()).collect();

        let mut var_map = Vec::with_capacity(self.vars.len());
        for vstate in &self.vars {
            let init = match vstate {
                BinaryTypeVarState::Unbound { level, weak } => TypeVarState::Unbound {
                    level: TypeLevel::new(*level),
                    weak: *weak,
                },
                BinaryTypeVarState::Link(_) => TypeVarState::Unbound {
                    level: TypeLevel::ROOT,
                    weak: WeakFlag::Generalizable,
                },
            };
            var_map.push(arena.alloc_var_with_state(init));
        }

        let mut skolem_map = Vec::with_capacity(self.skolems.len());
        for sk in &self.skolems {
            let (_, sk_ty) = arena.fresh_skolem_at_level(
                &sk.name,
                sk.scope_depth,
                TypeLevel::new(sk.level),
                sk.origin,
            );
            skolem_map.push(sk_ty);
        }

        let mut poly_row_map = Vec::with_capacity(self.poly_rows.len());
        for _ in &self.poly_rows {
            poly_row_map.push(arena.alloc_poly_row(PolyRowState {
                kind: PolyVariantKind::Exact,
                tags: BTreeMap::new(),
                gt_tags: BTreeSet::new(),
                row_tail: None,
                link: None,
                level: TypeLevel::ROOT,
            }));
        }

        let mut obj_row_map = Vec::with_capacity(self.obj_rows.len());
        for _ in &self.obj_rows {
            obj_row_map.push(arena.alloc_obj_row(ObjRowState {
                methods: BTreeMap::new(),
                open_flag: ClosedFlag::Closed,
                row_tail: None,
                link: None,
                level: TypeLevel::ROOT,
            }));
        }

        let mut sig_map = Vec::with_capacity(self.sigs.len());
        for _ in &self.sigs {
            sig_map.push(arena.alloc_sig(SemSig::Structure(Box::default())));
        }

        let ctx = HydrateHandles {
            path,
            stamp_map: &stamp_map,
            var_map: &var_map,
            skolem_map: &skolem_map,
            poly_row_map: &poly_row_map,
            obj_row_map: &obj_row_map,
            sig_map: &sig_map,
        };
        let ty_map = self.materialize_all_tys(&ctx, arena)?;
        self.seal_links_rows_and_decls(&ctx, &stamp_res, &ty_map, arena)?;
        self.populate_all_sigs(&ctx, &ty_map, arena, env)?;
        ctx.sig(self.root_sig_idx)
    }

    /// Materializes every [`BinaryTy`] in `self.tys` into `arena` with cycle detection.
    ///
    /// # Arguments
    /// * `ctx` - Pre-allocated [`HydrateHandles`].
    /// * `arena` - Target [`TypeArena`].
    ///
    /// # Returns
    /// Dense `Vec<TypeId>` aligned with `self.tys`.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on out-of-bounds or cyclic direct `Ty` indices.
    pub(super) fn materialize_all_tys(
        &self,
        ctx: &HydrateHandles<'_>,
        arena: &mut TypeArena,
    ) -> OlangResult<Vec<TypeId>> {
        let mut slots = vec![TyHydrateSlot::Unvisited; self.tys.len()];
        let mut out = Vec::with_capacity(self.tys.len());
        for idx in 0..self.tys.len() {
            let idx_u32 = u32::try_from(idx).unwrap_or(u32::MAX);
            out.push(self.materialize_one_ty(idx_u32, ctx, &mut slots, arena)?);
        }
        Ok(out)
    }

    /// Cycle-checked recursive worker materializing `self.tys[idx]` into `arena`.
    ///
    /// # Arguments
    /// * `idx` - Target index in `self.tys`.
    /// * `ctx` - Pre-allocated [`HydrateHandles`].
    /// * `slots` - Memo/cycle table.
    /// * `arena` - Target [`TypeArena`].
    ///
    /// # Returns
    /// Hydrated [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on invalid or cyclic indices.
    pub(super) fn materialize_one_ty(
        &self,
        idx: u32,
        ctx: &HydrateHandles<'_>,
        slots: &mut [TyHydrateSlot],
        arena: &mut TypeArena,
    ) -> OlangResult<TypeId> {
        let pos = usize::try_from(idx).unwrap_or(usize::MAX);
        let Some((state, bty)) = slots.get(pos).copied().zip(self.tys.get(pos)) else {
            return Err(ctx.err(format!("out-of-bounds BinaryTy index {idx}")));
        };
        match state {
            TyHydrateSlot::Ready(tid) => return Ok(tid),
            TyHydrateSlot::Visiting => {
                return Err(ctx.err(format!("cyclic direct BinaryTy index {idx}")));
            }
            TyHydrateSlot::Unvisited => {}
        }
        for s in slots.iter_mut().skip(pos).take(1) {
            *s = TyHydrateSlot::Visiting;
        }
        let tid = match bty {
            BinaryTy::Var(v_idx) => ctx.var_pair(*v_idx)?.1,
            BinaryTy::Prim(p) => arena.alloc(Ty::Prim(*p)),
            BinaryTy::Skolem(sk_idx) => ctx.skolem(*sk_idx)?,
            BinaryTy::PolyVariant(pr_idx) => ctx.poly_row(*pr_idx)?.1,
            BinaryTy::Object(or_idx) => ctx.obj_row(*or_idx)?.1,
            BinaryTy::Tuple(items) => self.materialize_tuple_ty(items, ctx, slots, arena)?,
            BinaryTy::Arrow {
                label,
                domain,
                codomain,
            } => self.materialize_arrow_ty(label, (*domain, *codomain), ctx, slots, arena)?,
            BinaryTy::ModArrow {
                param_name,
                param_stamp_idx,
                sig_idx,
                codomain,
            } => self.materialize_mod_arrow_ty(
                (param_name.as_deref(), *param_stamp_idx, *sig_idx, *codomain),
                ctx,
                slots,
                arena,
            )?,
            BinaryTy::Constr {
                stamp_idx,
                display_name,
                args,
            } => {
                let st = ctx.stamp(*stamp_idx)?;
                let mut hargs = Vec::with_capacity(args.len());
                for &a in args {
                    hargs.push(self.materialize_one_ty(a, ctx, slots, arena)?);
                }
                arena.alloc(Ty::Constr {
                    stamp: st,
                    display_name: display_name.clone(),
                    args: hargs,
                })
            }
            BinaryTy::Poly(sch) => {
                let mut vars = Vec::with_capacity(sch.vars.len());
                for &v in &sch.vars {
                    vars.push(ctx.var_pair(v)?.0);
                }
                let body = self.materialize_one_ty(sch.body_ty_idx, ctx, slots, arena)?;
                arena.alloc(Ty::Poly(TypeScheme { vars, body }))
            }
            BinaryTy::Package {
                sig_name,
                sig_idx,
                constraints,
            } => {
                let sid = ctx.sig(*sig_idx)?;
                let mut hcs = Vec::with_capacity(constraints.len());
                for (cn, cty) in constraints {
                    hcs.push((
                        cn.clone(),
                        self.materialize_one_ty(*cty, ctx, slots, arena)?,
                    ));
                }
                arena.alloc(Ty::Package {
                    sig_name: sig_name.clone(),
                    sig_id: sid,
                    constraints: hcs,
                })
            }
        };
        for s in slots.iter_mut().skip(pos).take(1) {
            *s = TyHydrateSlot::Ready(tid);
        }
        Ok(tid)
    }

    /// Materializes a [`BinaryTy::Tuple`] into `arena`.
    ///
    /// # Arguments
    /// * `items` - Serialized `(optional_label, ty_idx)` element pairs.
    /// * `ctx` - [`HydrateHandles`].
    /// * `slots` - Cycle/memo table.
    /// * `arena` - Target [`TypeArena`].
    ///
    /// # Returns
    /// Hydrated tuple [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid tuple label or child indices.
    pub(super) fn materialize_tuple_ty(
        &self,
        items: &[(Option<String>, u32)],
        ctx: &HydrateHandles<'_>,
        slots: &mut [TyHydrateSlot],
        arena: &mut TypeArena,
    ) -> OlangResult<TypeId> {
        let mut hitems = Vec::with_capacity(items.len());
        for (lbl, sub) in items {
            let hlbl = match lbl {
                Some(s) => Some(
                    LabelIdent::new(s.clone())
                        .map_err(|_| ctx.err(format!("invalid tuple label '{s}'")))?,
                ),
                None => None,
            };
            hitems.push((hlbl, self.materialize_one_ty(*sub, ctx, slots, arena)?));
        }
        Ok(arena.alloc(Ty::Tuple(hitems)))
    }

    /// Materializes a [`BinaryTy::Arrow`] into `arena`.
    ///
    /// # Arguments
    /// * `label` - Serialized [`BinaryParamLabel`].
    /// * `ends` - Pair `(domain_idx, codomain_idx)`.
    /// * `ctx` - [`HydrateHandles`].
    /// * `slots` - Cycle/memo table.
    /// * `arena` - Target [`TypeArena`].
    ///
    /// # Returns
    /// Hydrated arrow [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid label or child indices.
    pub(super) fn materialize_arrow_ty(
        &self,
        label: &BinaryParamLabel,
        ends: (u32, u32),
        ctx: &HydrateHandles<'_>,
        slots: &mut [TyHydrateSlot],
        arena: &mut TypeArena,
    ) -> OlangResult<TypeId> {
        let hlabel = match label {
            BinaryParamLabel::Nolabel => ParamLabel::Nolabel,
            BinaryParamLabel::Labeled(s) => ParamLabel::Labeled(
                LabelIdent::new(s.clone())
                    .map_err(|_| ctx.err(format!("invalid arrow label '{s}'")))?,
            ),
            BinaryParamLabel::Optional(s) => ParamLabel::Optional(
                LabelIdent::new(s.clone())
                    .map_err(|_| ctx.err(format!("invalid optional label '{s}'")))?,
            ),
        };
        let d = self.materialize_one_ty(ends.0, ctx, slots, arena)?;
        let c = self.materialize_one_ty(ends.1, ctx, slots, arena)?;
        Ok(arena.alloc(Ty::Arrow {
            label: hlabel,
            domain: d,
            codomain: c,
        }))
    }

    /// Materializes a [`BinaryTy::ModArrow`] into `arena`.
    ///
    /// # Arguments
    /// * `spec` - Tuple `(param_name, param_stamp_idx, sig_idx, codomain_idx)`.
    /// * `ctx` - [`HydrateHandles`].
    /// * `slots` - Cycle/memo table.
    /// * `arena` - Target [`TypeArena`].
    ///
    /// # Returns
    /// Hydrated modular-arrow [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid identifier or child indices.
    pub(super) fn materialize_mod_arrow_ty(
        &self,
        spec: (Option<&str>, u32, u32, u32),
        ctx: &HydrateHandles<'_>,
        slots: &mut [TyHydrateSlot],
        arena: &mut TypeArena,
    ) -> OlangResult<TypeId> {
        let (param_name, param_stamp_idx, sig_idx, codomain) = spec;
        let pname = match param_name {
            Some(s) => Some(
                UpperIdent::new(s.to_owned())
                    .map_err(|_| ctx.err(format!("invalid ModArrow param '{s}'")))?,
            ),
            None => None,
        };
        let pstamp = ctx.stamp(param_stamp_idx)?;
        let psig = ctx.sig(sig_idx)?;
        let cod = self.materialize_one_ty(codomain, ctx, slots, arena)?;
        Ok(arena.alloc(Ty::ModArrow {
            param_name: pname,
            param_stamp: pstamp,
            sig_id: psig,
            codomain: cod,
        }))
    }

    /// Seals variable links, cyclic rows, `TypeDeclInfo` records, and [`TypeArena`] side-table metadata.
    ///
    /// # Arguments
    /// * `ctx` - Pre-allocated [`HydrateHandles`].
    /// * `stamp_res` - Per-stamp [`StampResolutionKind`] vector.
    /// * `ty_map` - Hydrated [`TypeId`] table.
    /// * `arena` - Target [`TypeArena`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on out-of-bounds binary indices.
    pub(super) fn seal_links_rows_and_decls(
        &self,
        ctx: &HydrateHandles<'_>,
        stamp_res: &[StampResolutionKind],
        ty_map: &[TypeId],
        arena: &mut TypeArena,
    ) -> OlangResult<()> {
        for (idx, vstate) in self.vars.iter().enumerate() {
            if let BinaryTypeVarState::Link(target_idx) = vstate {
                let idx_u32 = u32::try_from(idx).unwrap_or(u32::MAX);
                let var_id = ctx.var_pair(idx_u32)?.0;
                let target_ty = lookup_ty(ctx, ty_map, *target_idx)?;
                arena.set_var_state(var_id, TypeVarState::Link(target_ty))?;
            }
        }
        for (idx, brow) in self.poly_rows.iter().enumerate() {
            let idx_u32 = u32::try_from(idx).unwrap_or(u32::MAX);
            let row_id = ctx.poly_row(idx_u32)?.0;
            let mut tags = BTreeMap::new();
            for (tname, bspec) in &brow.tags {
                let spec = match bspec {
                    BinaryPolyTagSpec::Nullary => PolyTagSpec::Nullary,
                    BinaryPolyTagSpec::Single(p) => {
                        PolyTagSpec::Single(lookup_ty(ctx, ty_map, *p)?)
                    }
                    BinaryPolyTagSpec::Conjunctive {
                        empty_present,
                        payloads,
                    } => {
                        let mut ps = Vec::with_capacity(payloads.len());
                        for &p in payloads {
                            ps.push(lookup_ty(ctx, ty_map, p)?);
                        }
                        PolyTagSpec::Conjunctive {
                            empty_present: *empty_present,
                            payloads: ps,
                        }
                    }
                };
                tags.insert(tname.clone(), spec);
            }
            let row_tail = match brow.row_tail {
                Some(rt) => Some(lookup_ty(ctx, ty_map, rt)?),
                None => None,
            };
            let link = match brow.link {
                Some(l) => Some(ctx.poly_row(l)?.0),
                None => None,
            };
            arena.set_poly_row(
                row_id,
                PolyRowState {
                    kind: brow.kind,
                    tags,
                    gt_tags: brow.gt_tags.iter().cloned().collect(),
                    row_tail,
                    link,
                    level: TypeLevel::new(brow.level),
                },
            )?;
        }
        for (idx, brow) in self.obj_rows.iter().enumerate() {
            let idx_u32 = u32::try_from(idx).unwrap_or(u32::MAX);
            let obj_id = ctx.obj_row(idx_u32)?.0;
            let mut methods = BTreeMap::new();
            for (mname, entry) in &brow.methods {
                methods.insert(
                    mname.clone(),
                    ObjMethodEntry {
                        ty: lookup_ty(ctx, ty_map, entry.ty_idx)?,
                        visibility: entry.visibility,
                    },
                );
            }
            let row_tail = match brow.row_tail {
                Some(rt) => Some(lookup_ty(ctx, ty_map, rt)?),
                None => None,
            };
            let link = match brow.link {
                Some(l) => Some(ctx.obj_row(l)?.0),
                None => None,
            };
            arena.set_obj_row(
                obj_id,
                ObjRowState {
                    methods,
                    open_flag: brow.open_flag,
                    row_tail,
                    link,
                    level: TypeLevel::new(brow.level),
                },
            )?;
        }
        self.register_hydrated_stamp_decls(ctx, stamp_res, ty_map, arena)
    }

    /// Registers `TypeDeclInfo` and per-stamp [`TypeArena`] side-table metadata for freshly minted stamps.
    ///
    /// # Arguments
    /// * `ctx` - Pre-allocated [`HydrateHandles`].
    /// * `stamp_res` - Per-stamp [`StampResolutionKind`] slice.
    /// * `ty_map` - Hydrated [`TypeId`] table.
    /// * `arena` - Target [`TypeArena`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid binary indices or empty external type tag.
    pub(super) fn register_hydrated_stamp_decls(
        &self,
        ctx: &HydrateHandles<'_>,
        stamp_res: &[StampResolutionKind],
        ty_map: &[TypeId],
        arena: &mut TypeArena,
    ) -> OlangResult<()> {
        for (entry, &res) in self.stamps.iter().zip(stamp_res.iter()) {
            let st = res.stamp();
            if matches!(res, StampResolutionKind::ReusedLive(_)) {
                continue;
            }
            if let Some(btd) = &entry.type_decl {
                let decl = hydrate_type_decl(ctx, ty_map, st, btd)?;
                arena.register_type_decl(decl);
            }
            if entry.immediate_flag != ImmediateFlag::Standard {
                arena.set_type_immediate(st, entry.immediate_flag);
            }
            if !entry.type_param_constraints.is_empty() {
                let mut cs = Vec::with_capacity(entry.type_param_constraints.len());
                for &(pidx, bty) in &entry.type_param_constraints {
                    let p_usize = usize::try_from(pidx).unwrap_or(usize::MAX);
                    cs.push((p_usize, lookup_ty(ctx, ty_map, bty)?));
                }
                arena.set_type_param_constraints(st, cs);
            }
            if let Some(vs) = &entry.class_variances {
                arena.set_class_variances(st, vs.clone());
            }
            if entry.destructive_alias == DestructiveAliasMarker::DestructiveAlias {
                arena.mark_destructive_alias(st);
            }
            if let Some(lvl) = entry.local_stamp_level {
                arena.set_local_stamp_level(st, TypeLevel::new(lvl));
            }
        }
        for (st_idx, cname) in &self.private_ext_ctors {
            let st = ctx.stamp(*st_idx)?;
            arena.mark_private_ext_ctor(st, cname.clone());
        }
        Ok(())
    }

    /// Populates all pre-allocated [`SigId`] slots via `arena.replace_sig` and registers submodule stamps in `env`.
    ///
    /// # Arguments
    /// * `ctx` - Pre-allocated [`HydrateHandles`].
    /// * `ty_map` - Hydrated [`TypeId`] table.
    /// * `arena` - Target [`TypeArena`].
    /// * `env` - Target [`LexicalEnv`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on invalid binary indices.
    pub(super) fn populate_all_sigs(
        &self,
        ctx: &HydrateHandles<'_>,
        ty_map: &[TypeId],
        arena: &mut TypeArena,
        env: &mut LexicalEnv,
    ) -> OlangResult<()> {
        for (idx, bsig) in self.sigs.iter().enumerate() {
            let idx_u32 = u32::try_from(idx).unwrap_or(u32::MAX);
            let target_sig_id = ctx.sig(idx_u32)?;
            let sem_sig = match bsig {
                BinarySemSig::Structure(wire_body) => {
                    let hydrated_body = hydrate_sig_body(ctx, ty_map, wire_body, env)?;
                    SemSig::Structure(Box::new(hydrated_body))
                }
                BinarySemSig::Functor {
                    param,
                    result_sig_idx,
                } => {
                    let hparam = match param {
                        BinaryFunctorParam::Unit => SemFunctorParam::Unit,
                        BinaryFunctorParam::Named {
                            name,
                            param_stamp_idx,
                            sig_idx,
                        } => {
                            let uname = match name {
                                Some(s) => Some(UpperIdent::new(s.clone()).map_err(|_| {
                                    ctx.err(format!("invalid functor param '{s}'"))
                                })?),
                                None => None,
                            };
                            let pst = ctx.stamp(*param_stamp_idx)?;
                            let psg = ctx.sig(*sig_idx)?;
                            env.register_module_stamp(pst, psg);
                            SemFunctorParam::Named {
                                name: uname,
                                param_stamp: pst,
                                sig_id: psg,
                            }
                        }
                    };
                    let result = ctx.sig(*result_sig_idx)?;
                    SemSig::Functor {
                        param: hparam,
                        result,
                    }
                }
            };
            arena.replace_sig(target_sig_id, sem_sig)?;
        }
        Ok(())
    }
}

/// Borrowed pre-allocated arena handle tables used while hydrating a [`BinarySemSigGraph`].
pub(super) struct HydrateHandles<'a> {
    /// Artifact path for diagnostics.
    pub(super) path: &'a Path,
    /// Hydrated `StampId` table.
    pub(super) stamp_map: &'a [StampId],
    /// Hydrated `(TypeVarId, TypeId)` table.
    pub(super) var_map: &'a [(TypeVarId, TypeId)],
    /// Hydrated skolem `TypeId` table.
    pub(super) skolem_map: &'a [TypeId],
    /// Hydrated `(PolyRowId, TypeId)` table.
    pub(super) poly_row_map: &'a [(PolyRowId, TypeId)],
    /// Hydrated `(ObjRowId, TypeId)` table.
    pub(super) obj_row_map: &'a [(ObjRowId, TypeId)],
    /// Hydrated `SigId` table.
    pub(super) sig_map: &'a [SigId],
}

impl HydrateHandles<'_> {
    /// Constructs a [`OlangError::CmiSerialization`] diagnostic for `self.path`.
    ///
    /// # Arguments
    /// * `reason` - Diagnostic failure message.
    ///
    /// # Returns
    /// [`OlangError::CmiSerialization`].
    pub(super) fn err(&self, reason: impl Into<String>) -> OlangError {
        OlangError::CmiSerialization {
            path: self.path.to_path_buf(),
            reason: reason.into(),
        }
    }

    /// Looks up `stamp_map[idx]`.
    ///
    /// # Arguments
    /// * `idx` - Stamp index.
    ///
    /// # Returns
    /// Hydrated [`StampId`].
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] if `idx` is out of bounds.
    pub(super) fn stamp(&self, idx: u32) -> OlangResult<StampId> {
        self.stamp_map
            .get(usize::try_from(idx).unwrap_or(usize::MAX))
            .copied()
            .ok_or_else(|| self.err(format!("out-of-bounds stamp index {idx}")))
    }

    /// Looks up `var_map[idx]`.
    ///
    /// # Arguments
    /// * `idx` - Variable index.
    ///
    /// # Returns
    /// Hydrated `(TypeVarId, TypeId)`.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] if `idx` is out of bounds.
    pub(super) fn var_pair(&self, idx: u32) -> OlangResult<(TypeVarId, TypeId)> {
        self.var_map
            .get(usize::try_from(idx).unwrap_or(usize::MAX))
            .copied()
            .ok_or_else(|| self.err(format!("out-of-bounds var index {idx}")))
    }

    /// Looks up `skolem_map[idx]`.
    ///
    /// # Arguments
    /// * `idx` - Skolem index.
    ///
    /// # Returns
    /// Hydrated skolem [`TypeId`].
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] if `idx` is out of bounds.
    pub(super) fn skolem(&self, idx: u32) -> OlangResult<TypeId> {
        self.skolem_map
            .get(usize::try_from(idx).unwrap_or(usize::MAX))
            .copied()
            .ok_or_else(|| self.err(format!("out-of-bounds skolem index {idx}")))
    }

    /// Looks up `poly_row_map[idx]`.
    ///
    /// # Arguments
    /// * `idx` - Polymorphic row index.
    ///
    /// # Returns
    /// Hydrated `(PolyRowId, TypeId)`.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] if `idx` is out of bounds.
    pub(super) fn poly_row(&self, idx: u32) -> OlangResult<(PolyRowId, TypeId)> {
        self.poly_row_map
            .get(usize::try_from(idx).unwrap_or(usize::MAX))
            .copied()
            .ok_or_else(|| self.err(format!("out-of-bounds poly_row index {idx}")))
    }

    /// Looks up `obj_row_map[idx]`.
    ///
    /// # Arguments
    /// * `idx` - Object row index.
    ///
    /// # Returns
    /// Hydrated `(ObjRowId, TypeId)`.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] if `idx` is out of bounds.
    pub(super) fn obj_row(&self, idx: u32) -> OlangResult<(ObjRowId, TypeId)> {
        self.obj_row_map
            .get(usize::try_from(idx).unwrap_or(usize::MAX))
            .copied()
            .ok_or_else(|| self.err(format!("out-of-bounds obj_row index {idx}")))
    }

    /// Looks up `sig_map[idx]`.
    ///
    /// # Arguments
    /// * `idx` - Signature index.
    ///
    /// # Returns
    /// Hydrated [`SigId`].
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] if `idx` is out of bounds.
    pub(super) fn sig(&self, idx: u32) -> OlangResult<SigId> {
        self.sig_map
            .get(usize::try_from(idx).unwrap_or(usize::MAX))
            .copied()
            .ok_or_else(|| self.err(format!("out-of-bounds sig index {idx}")))
    }
}

/// Looks up `ty_map[idx]` with bounds checking.
///
/// # Arguments
/// * `ctx` - [`HydrateHandles`] for diagnostics.
/// * `ty_map` - Hydrated [`TypeId`] slice.
/// * `idx` - Target `u32` index.
///
/// # Returns
/// Hydrated [`TypeId`].
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] if `idx` is out of bounds.
pub(super) fn lookup_ty(
    ctx: &HydrateHandles<'_>,
    ty_map: &[TypeId],
    idx: u32,
) -> OlangResult<TypeId> {
    ty_map
        .get(usize::try_from(idx).unwrap_or(usize::MAX))
        .copied()
        .ok_or_else(|| ctx.err(format!("out-of-bounds ty index {idx}")))
}

/// Walks a dot-separated external `module_path` in `(arena, env)`, demand-loading the root module if absent.
///
/// # Arguments
/// * `module_path` - Non-empty path `["Base"]` or `["M", "Sub"]`.
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `ensure_ext_module` - On-demand root module loader hook.
///
/// # Returns
/// Optional `(module_stamp_opt, target_sig_id)` of the terminal module in `module_path`.
///
/// # Errors
/// Returns [`OlangError`] if demand-loading fails.
pub(super) fn resolve_external_module_sig(
    module_path: &[String],
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    ensure_ext_module: &mut DemandModuleHook<'_>,
) -> OlangResult<Option<(Option<StampId>, SigId)>> {
    let Some(root_name) = module_path.first() else {
        return Ok(None);
    };
    let find_root = |e: &LexicalEnv| -> Option<(Option<StampId>, SigId)> {
        if let Some(&sid) = e.root_module_sigs().get(root_name) {
            return Some((None, sid));
        }
        e.hidden_module_sigs()
            .get(root_name)
            .map(|&(st, sid)| (Some(st), sid))
    };
    let mut current = if let Some(found) = find_root(env) {
        found
    } else {
        ensure_ext_module(root_name, arena, env)?;
        let Some(found) = find_root(env) else {
            return Ok(None);
        };
        found
    };
    for sub in module_path.iter().skip(1) {
        let Ok(SemSig::Structure(body)) = arena.get_sig(current.1) else {
            return Ok(None);
        };
        let Some(mentry) = body.modules.get(sub) else {
            return Ok(None);
        };
        current = (Some(mentry.stamp), mentry.sig_id);
    }
    Ok(Some(current))
}

/// Resolves or mints a [`StampId`] for `origin` during `.ocmi` v2 subgraph hydration.
///
/// # Arguments
/// * `origin` - Serialized [`BinaryStampOrigin`].
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `ensure_ext_module` - On-demand root module loader hook.
///
/// # Returns
/// [`StampResolutionKind`] indicating whether a live stamp was reused or a fresh stamp was minted.
///
/// # Errors
/// Returns [`OlangError`] if demand-loading a dependency module fails.
pub(super) fn resolve_or_mint_stamp(
    origin: &BinaryStampOrigin,
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    ensure_ext_module: &mut DemandModuleHook<'_>,
) -> OlangResult<StampResolutionKind> {
    match origin {
        BinaryStampOrigin::Builtin(raw) => Ok(StampResolutionKind::ReusedLive(StampId::new(*raw))),
        BinaryStampOrigin::Local => Ok(StampResolutionKind::MintedFresh(arena.fresh_stamp())),
        BinaryStampOrigin::ExternalType {
            module_path,
            type_name,
        } => {
            if let Some((_, sig_id)) =
                resolve_external_module_sig(module_path, arena, env, ensure_ext_module)?
                && let Ok(SemSig::Structure(body)) = arena.get_sig(sig_id)
                && let Some(&live_stamp) = body.types.get(type_name)
            {
                return Ok(StampResolutionKind::ReusedLive(live_stamp));
            }
            Ok(StampResolutionKind::MintedFresh(arena.fresh_stamp()))
        }
        BinaryStampOrigin::ExternalModule { module_path } => {
            if let Some((Some(live_mod_stamp), _)) =
                resolve_external_module_sig(module_path, arena, env, ensure_ext_module)?
            {
                return Ok(StampResolutionKind::ReusedLive(live_mod_stamp));
            }
            Ok(StampResolutionKind::MintedFresh(arena.fresh_stamp()))
        }
        BinaryStampOrigin::ExternalClass {
            module_path,
            name,
            kind_tag,
        } => {
            if let Some((_, sig_id)) =
                resolve_external_module_sig(module_path, arena, env, ensure_ext_module)?
                && let Ok(SemSig::Structure(body)) = arena.get_sig(sig_id)
            {
                let cls_opt = if *kind_tag == 0 {
                    body.classes.get(name)
                } else {
                    body.class_types.get(name)
                };
                if let Some(cls) = cls_opt {
                    return Ok(StampResolutionKind::ReusedLive(cls.stamp));
                }
            }
            Ok(StampResolutionKind::MintedFresh(arena.fresh_stamp()))
        }
    }
}

/// Hydrates a [`BinaryFieldInfo`] into a [`FieldInfo`].
///
/// # Arguments
/// * `ctx` - [`HydrateHandles`].
/// * `ty_map` - Hydrated [`TypeId`] table.
/// * `bf` - Serialized [`BinaryFieldInfo`].
///
/// # Returns
/// Hydrated [`FieldInfo`].
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on out-of-bounds indices.
pub(super) fn hydrate_field_info(
    ctx: &HydrateHandles<'_>,
    ty_map: &[TypeId],
    bf: &BinaryFieldInfo,
) -> OlangResult<FieldInfo> {
    let owner_stamp = ctx.stamp(bf.owner_stamp_idx)?;
    let mut type_params = Vec::with_capacity(bf.type_params.len());
    for &tp in &bf.type_params {
        type_params.push(ctx.var_pair(tp)?.0);
    }
    let mut owner_args = Vec::with_capacity(bf.owner_args.len());
    for &oa in &bf.owner_args {
        owner_args.push(lookup_ty(ctx, ty_map, oa)?);
    }
    let field_ty = lookup_ty(ctx, ty_map, bf.field_ty_idx)?;
    Ok(FieldInfo {
        name: bf.name.clone(),
        owner_stamp,
        owner_name: bf.owner_name.clone(),
        type_params,
        owner_args,
        field_ty,
        mutability: bf.mutability,
        atomic: bf.atomic,
        slot_index: usize::try_from(bf.slot_index).unwrap_or(usize::MAX),
    })
}

/// Hydrates a [`BinaryCtorInfo`] into a [`CtorInfo`].
///
/// # Arguments
/// * `ctx` - [`HydrateHandles`].
/// * `ty_map` - Hydrated [`TypeId`] table.
/// * `bc` - Serialized [`BinaryCtorInfo`].
///
/// # Returns
/// Hydrated [`CtorInfo`].
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on out-of-bounds indices.
pub(super) fn hydrate_ctor_info(
    ctx: &HydrateHandles<'_>,
    ty_map: &[TypeId],
    bc: &BinaryCtorInfo,
) -> OlangResult<CtorInfo> {
    let owner_stamp = ctx.stamp(bc.owner_stamp_idx)?;
    let mut universal_vars = Vec::with_capacity(bc.universal_vars.len());
    for &uv in &bc.universal_vars {
        universal_vars.push(ctx.var_pair(uv)?.0);
    }
    let mut existential_vars = Vec::with_capacity(bc.existential_vars.len());
    for (ename, ev) in &bc.existential_vars {
        existential_vars.push((ename.clone(), ctx.var_pair(*ev)?.0));
    }
    let payload = match &bc.payload {
        BinaryCtorPayload::Nullary => CtorPayload::Nullary,
        BinaryCtorPayload::Tuple(ts) => {
            let mut hts = Vec::with_capacity(ts.len());
            for &t in ts {
                hts.push(lookup_ty(ctx, ty_map, t)?);
            }
            CtorPayload::Tuple(hts)
        }
        BinaryCtorPayload::InlineRecord(fs) => {
            let mut hfs = Vec::with_capacity(fs.len());
            for f in fs {
                hfs.push(hydrate_field_info(ctx, ty_map, f)?);
            }
            CtorPayload::InlineRecord(hfs)
        }
    };
    let mut ret_args = Vec::with_capacity(bc.ret_args.len());
    for &ra in &bc.ret_args {
        ret_args.push(lookup_ty(ctx, ty_map, ra)?);
    }
    Ok(CtorInfo {
        name: bc.name.clone(),
        owner_stamp,
        owner_name: bc.owner_name.clone(),
        universal_vars,
        existential_vars,
        payload,
        ret_args,
        gadt_flag: bc.gadt_flag,
        runtime_tag: bc.runtime_tag,
    })
}

/// Hydrates a [`BinaryTypeDeclInfo`] under `stamp` into a [`TypeDeclInfo`].
///
/// # Arguments
/// * `ctx` - [`HydrateHandles`].
/// * `ty_map` - Hydrated [`TypeId`] table.
/// * `stamp` - Target [`StampId`].
/// * `btd` - Serialized [`BinaryTypeDeclInfo`].
///
/// # Returns
/// Hydrated [`TypeDeclInfo`].
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on out-of-bounds indices or invalid external type tags.
pub(super) fn hydrate_type_decl(
    ctx: &HydrateHandles<'_>,
    ty_map: &[TypeId],
    stamp: StampId,
    btd: &BinaryTypeDeclInfo,
) -> OlangResult<TypeDeclInfo> {
    let mut param_vars = Vec::with_capacity(btd.param_vars.len());
    for &pv in &btd.param_vars {
        param_vars.push(ctx.var_pair(pv)?.0);
    }
    let manifest = match btd.manifest {
        Some(m) => Some(lookup_ty(ctx, ty_map, m)?),
        None => None,
    };
    let kind = match &btd.kind {
        BinarySemTypeKind::Abstract => SemTypeKind::Abstract,
        BinarySemTypeKind::Alias(t) => SemTypeKind::Alias(lookup_ty(ctx, ty_map, *t)?),
        BinarySemTypeKind::Variant(cs) => {
            let mut hcs = Vec::with_capacity(cs.len());
            for c in cs {
                hcs.push(hydrate_ctor_info(ctx, ty_map, c)?);
            }
            SemTypeKind::Variant(hcs)
        }
        BinarySemTypeKind::Record(fs) => {
            let mut hfs = Vec::with_capacity(fs.len());
            for f in fs {
                hfs.push(hydrate_field_info(ctx, ty_map, f)?);
            }
            SemTypeKind::Record(hfs)
        }
        BinarySemTypeKind::Open => SemTypeKind::Open,
        BinarySemTypeKind::External(tag) => SemTypeKind::External(
            ExternalTypeTag::new(tag.clone())
                .map_err(|_| ctx.err(format!("invalid external type tag '{tag}'")))?,
        ),
    };
    Ok(TypeDeclInfo {
        stamp,
        display_name: btd.display_name.clone(),
        param_vars,
        variances: btd.variances.clone(),
        injectivities: btd.injectivities.clone(),
        manifest,
        kind,
        private_flag: btd.private_flag,
        unboxed: btd.unboxed,
        local_scope_depth: btd.local_scope_depth,
    })
}

/// Hydrates a [`BinaryClassInfo`] into a [`ClassInfo`].
///
/// # Arguments
/// * `ctx` - [`HydrateHandles`].
/// * `ty_map` - Hydrated [`TypeId`] table.
/// * `bcls` - Serialized [`BinaryClassInfo`].
///
/// # Returns
/// Hydrated [`ClassInfo`].
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on out-of-bounds indices.
pub(super) fn hydrate_class_info(
    ctx: &HydrateHandles<'_>,
    ty_map: &[TypeId],
    bcls: &BinaryClassInfo,
) -> OlangResult<ClassInfo> {
    let stamp = ctx.stamp(bcls.stamp_idx)?;
    let mut type_params = Vec::with_capacity(bcls.type_params.len());
    for &tp in &bcls.type_params {
        type_params.push(ctx.var_pair(tp)?.0);
    }
    let constructor_ty = lookup_ty(ctx, ty_map, bcls.constructor_ty_idx)?;
    let mut public_methods = BTreeMap::new();
    for (m, t) in &bcls.public_methods {
        public_methods.insert(m.clone(), lookup_ty(ctx, ty_map, *t)?);
    }
    let mut private_methods = BTreeMap::new();
    for (m, t) in &bcls.private_methods {
        private_methods.insert(m.clone(), lookup_ty(ctx, ty_map, *t)?);
    }
    let mut inst_vars = BTreeMap::new();
    for (iv, t, mf) in &bcls.inst_vars {
        inst_vars.insert(iv.clone(), (lookup_ty(ctx, ty_map, *t)?, *mf));
    }
    Ok(ClassInfo {
        stamp,
        name: bcls.name.clone(),
        type_params,
        virtual_flag: bcls.virtual_flag,
        constructor_ty,
        public_methods,
        private_methods,
        virtual_members: bcls.virtual_members.iter().cloned().collect(),
        inst_vars,
    })
}

/// Hydrates a [`BinaryModuleSigBody`] into a [`ModuleSigBody`].
///
/// # Arguments
/// * `ctx` - [`HydrateHandles`].
/// * `ty_map` - Hydrated [`TypeId`] table.
/// * `wire_body` - Serialized [`BinaryModuleSigBody`].
/// * `env` - Target [`LexicalEnv`] (for indexing submodule stamps).
///
/// # Returns
/// Hydrated [`ModuleSigBody`].
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on out-of-bounds indices.
pub(super) fn hydrate_sig_body(
    ctx: &HydrateHandles<'_>,
    ty_map: &[TypeId],
    wire_body: &BinaryModuleSigBody,
    env: &mut LexicalEnv,
) -> OlangResult<ModuleSigBody> {
    let mut values = BTreeMap::new();
    for (k, bsch) in &wire_body.values {
        let mut vars = Vec::with_capacity(bsch.vars.len());
        for &v in &bsch.vars {
            vars.push(ctx.var_pair(v)?.0);
        }
        let scheme_body = lookup_ty(ctx, ty_map, bsch.body_ty_idx)?;
        values.insert(
            k.clone(),
            SigValueEntry {
                scheme: TypeScheme {
                    vars,
                    body: scheme_body,
                },
                symbol_id: None,
            },
        );
    }
    let mut types = BTreeMap::new();
    for (k, st_idx) in &wire_body.types {
        types.insert(k.clone(), ctx.stamp(*st_idx)?);
    }
    let mut ctors = BTreeMap::new();
    for (k, bc) in &wire_body.ctors {
        ctors.insert(k.clone(), hydrate_ctor_info(ctx, ty_map, bc)?);
    }
    let mut fields = BTreeMap::new();
    for (k, bf) in &wire_body.fields {
        fields.insert(k.clone(), hydrate_field_info(ctx, ty_map, bf)?);
    }
    let mut modules = BTreeMap::new();
    for (k, mod_stamp_idx, mod_sig_idx) in &wire_body.modules {
        let stamp = ctx.stamp(*mod_stamp_idx)?;
        let sig_id = ctx.sig(*mod_sig_idx)?;
        env.register_module_stamp(stamp, sig_id);
        modules.insert(k.clone(), SigModuleEntry { stamp, sig_id });
    }
    let mut mod_types = BTreeMap::new();
    for (k, sg_idx) in &wire_body.mod_types {
        mod_types.insert(k.clone(), ctx.sig(*sg_idx)?);
    }
    let mut classes = BTreeMap::new();
    for (k, bc) in &wire_body.classes {
        classes.insert(k.clone(), hydrate_class_info(ctx, ty_map, bc)?);
    }
    let mut class_types = BTreeMap::new();
    for (k, bct) in &wire_body.class_types {
        class_types.insert(k.clone(), hydrate_class_info(ctx, ty_map, bct)?);
    }
    let mut out = ModuleSigBody {
        values,
        types,
        ctors,
        fields,
        modules,
        mod_types,
        classes,
        class_types,
        dynamic_slots: wire_body.dynamic_slots.clone(),
        ..ModuleSigBody::default()
    };
    hydrate_sig_body_extras(ctx, ty_map, wire_body, &mut out)?;
    Ok(out)
}

/// Hydrates secondary tables (`ordered_items`, `item_spans`, candidates, `ext_ctors`, `external_decls`, alerts, docs).
///
/// # Arguments
/// * `ctx` - [`HydrateHandles`].
/// * `ty_map` - Hydrated [`TypeId`] table.
/// * `bbody` - Serialized [`BinaryModuleSigBody`].
/// * `out` - Destination [`ModuleSigBody`].
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on out-of-bounds indices.
pub(super) fn hydrate_sig_body_extras(
    ctx: &HydrateHandles<'_>,
    ty_map: &[TypeId],
    bbody: &BinaryModuleSigBody,
    out: &mut ModuleSigBody,
) -> OlangResult<()> {
    let mut ordered_items = Vec::with_capacity(bbody.ordered_items.len());
    for item in &bbody.ordered_items {
        let hitem = match item {
            BinarySigOrderedItem::Type(n, st) => SigOrderedItem::Type(n.clone(), ctx.stamp(*st)?),
            BinarySigOrderedItem::Value(n) => SigOrderedItem::Value(n.clone()),
            BinarySigOrderedItem::Exception(n) => SigOrderedItem::Exception(n.clone()),
            BinarySigOrderedItem::Module(n) => SigOrderedItem::Module(n.clone()),
            BinarySigOrderedItem::ModuleType(n, sid_opt) => {
                let hsid = match sid_opt {
                    Some(s) => Some(ctx.sig(*s)?),
                    None => None,
                };
                SigOrderedItem::ModuleType(n.clone(), hsid)
            }
            BinarySigOrderedItem::Class(n) => SigOrderedItem::Class(n.clone()),
            BinarySigOrderedItem::ClassType(n) => SigOrderedItem::ClassType(n.clone()),
            BinarySigOrderedItem::ModuleAlias(n, target) => {
                out.module_aliases.insert(n.clone(), target.clone());
                SigOrderedItem::ModuleAlias(n.clone(), target.clone())
            }
        };
        ordered_items.push(hitem);
    }
    out.ordered_items = ordered_items;

    for (ns, name, sb, eb) in &bbody.item_spans {
        let s_usize = usize::try_from(*sb).unwrap_or(usize::MAX);
        let e_usize = usize::try_from(*eb).unwrap_or(usize::MAX);
        let span =
            SourceSpan::from_ordered(ByteOffset::new(s_usize), e_usize.saturating_sub(s_usize));
        out.item_spans.insert((*ns, name.clone()), span);
    }
    for (k, bstack) in &bbody.ctor_candidates {
        let mut stack = Vec::with_capacity(bstack.len());
        for bc in bstack {
            stack.push(hydrate_ctor_info(ctx, ty_map, bc)?);
        }
        out.ctor_candidates.insert(k.clone(), stack);
    }
    for (k, bstack) in &bbody.field_candidates {
        let mut stack = Vec::with_capacity(bstack.len());
        for bf in bstack {
            stack.push(hydrate_field_info(ctx, ty_map, bf)?);
        }
        out.field_candidates.insert(k.clone(), stack);
    }
    for bec in &bbody.ext_ctors {
        out.ext_ctors.push(hydrate_ctor_info(ctx, ty_map, bec)?);
    }
    for (k, meta) in &bbody.external_decls {
        out.external_decls.insert(k.clone(), meta.clone());
    }
    for (ns, name, alerts) in &bbody.item_alerts {
        out.item_alerts.insert((*ns, name.clone()), alerts.clone());
    }
    for (ns, name, doc) in &bbody.item_docs {
        out.item_docs.insert((*ns, name.clone()), doc.clone());
    }
    Ok(())
}
