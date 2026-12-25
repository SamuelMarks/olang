// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Reachable semantic signature & TypeArena subgraph collector (`SubgraphCollector`).

use super::wire_schema::{
    BinaryClassInfo, BinaryClassNamespace, BinaryCtorInfo, BinaryCtorPayload, BinaryFieldInfo,
    BinaryFunctorParam, BinaryModuleSigBody, BinaryObjMethodEntry, BinaryObjRowState,
    BinaryParamLabel, BinaryPolyRowState, BinaryPolyTagSpec, BinarySemSig, BinarySemSigGraph,
    BinarySemTypeKind, BinarySigOrderedItem, BinarySkolemEntry, BinaryStampEntry,
    BinaryStampOrigin, BinaryTy, BinaryTypeDeclInfo, BinaryTypeScheme, BinaryTypeVarState,
    ConvertedSigCandidates, DestructiveAliasMarker, SubgraphCollector,
};
use crate::types::ClassInfo;
use crate::types::CtorInfo;
use crate::types::CtorPayload;
use crate::types::FieldInfo;
use crate::types::ModuleSigBody;
use crate::types::ObjRowId;
use crate::types::PolyRowId;
use crate::types::PolyTagSpec;
use crate::types::SemFunctorParam;
use crate::types::SemSig;
use crate::types::SemTypeKind;
use crate::types::SigId;
use crate::types::SigOrderedItem;
use crate::types::Ty;
use crate::types::TypeArena;
use crate::types::TypeDeclInfo;
use crate::types::TypeId;
use crate::types::TypeScheme;
use crate::types::TypeVarState;
use crate::types::WeakFlag;
use olang_error::OlangResult;
use olang_syntax::ast::ParamLabel;
use olang_syntax::ast::Variance;
use olang_types::compiler::StampId;
use olang_types::compiler::TypeLevel;
use olang_types::compiler::TypeVarId;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

impl<'a> SubgraphCollector<'a> {
    /// Initializes a [`SubgraphCollector`] and indexes external vs local stamp ownership.
    ///
    /// # Arguments
    /// * `unit_name` - Capitalized exporting unit name.
    /// * `arena` - Shared [`TypeArena`].
    /// * `root_sig` - Exported unit [`SigId`].
    /// * `external_modules` - Optional map of imported root modules (`name -> SigId`).
    ///
    /// # Returns
    /// Ready-to-run [`SubgraphCollector`].
    pub(super) fn new(
        unit_name: &'a str,
        arena: &'a TypeArena,
        root_sig: SigId,
        external_modules: Option<&BTreeMap<String, SigId>>,
    ) -> Self {
        let mut collector = Self {
            unit_name,
            arena,
            ext_types: BTreeMap::new(),
            ext_mods: BTreeMap::new(),
            ext_classes: BTreeMap::new(),
            local_declared_stamps: BTreeSet::new(),
            local_mod_names: BTreeSet::new(),
            stamp_to_idx: BTreeMap::new(),
            var_to_idx: BTreeMap::new(),
            skolem_to_idx: BTreeMap::new(),
            poly_row_to_idx: BTreeMap::new(),
            obj_row_to_idx: BTreeMap::new(),
            ty_to_idx: BTreeMap::new(),
            sig_to_idx: BTreeMap::new(),
            stamps: Vec::new(),
            vars: Vec::new(),
            skolems: Vec::new(),
            poly_rows: Vec::new(),
            obj_rows: Vec::new(),
            tys: Vec::new(),
            sigs: Vec::new(),
        };
        if let Some(ext_map) = external_modules {
            let mut visited_ext = BTreeSet::new();
            for (mname, &msig) in ext_map {
                if mname != unit_name {
                    collector.index_external_sig(
                        msig,
                        std::slice::from_ref(mname),
                        &mut visited_ext,
                    );
                }
            }
        }
        let mut visited_local = BTreeSet::new();
        collector.index_local_owned_sig(root_sig, &mut visited_local);
        collector
    }

    /// Recursively indexes type, class, and submodule stamps belonging to an external module signature.
    ///
    /// # Arguments
    /// * `sig_id` - External [`SigId`] to inspect.
    /// * `mod_path` - Current module path prefix (`["Base"]`, `["Base", "Sub"]`).
    /// * `visited` - Cycle guard over [`SigId`]s.
    pub(super) fn index_external_sig(
        &mut self,
        sig_id: SigId,
        mod_path: &[String],
        visited: &mut BTreeSet<SigId>,
    ) {
        if !visited.insert(sig_id) {
            return;
        }
        let Ok(sem) = self.arena.get_sig(sig_id) else {
            return;
        };
        if let SemSig::Structure(body) = sem {
            let path_vec = mod_path.to_vec();
            for (tname, &st) in &body.types {
                if st.raw() >= 100 {
                    self.ext_types
                        .entry(st)
                        .or_insert_with(|| (path_vec.clone(), tname.clone()));
                }
            }
            for (cname, cinfo) in &body.classes {
                if cinfo.stamp.raw() >= 100 {
                    self.ext_classes.entry(cinfo.stamp).or_insert_with(|| {
                        (path_vec.clone(), cname.clone(), BinaryClassNamespace::Class)
                    });
                }
            }
            for (ctname, ctinfo) in &body.class_types {
                if ctinfo.stamp.raw() >= 100 {
                    self.ext_classes.entry(ctinfo.stamp).or_insert_with(|| {
                        (
                            path_vec.clone(),
                            ctname.clone(),
                            BinaryClassNamespace::ClassType,
                        )
                    });
                }
            }
            for (sub_name, sub_entry) in &body.modules {
                let mut sub_path = path_vec.clone();
                sub_path.push(sub_name.clone());
                if sub_entry.stamp.raw() >= 100 {
                    self.ext_mods
                        .entry(sub_entry.stamp)
                        .or_insert_with(|| sub_path.clone());
                }
                self.index_external_sig(sub_entry.sig_id, &sub_path, visited);
            }
        }
    }

    /// Pre-scans `sig_id` to record stamps locally owned by the exporting compilation unit.
    ///
    /// # Arguments
    /// * `sig_id` - Local [`SigId`] to scan.
    /// * `visited` - Cycle guard over [`SigId`]s.
    pub(super) fn index_local_owned_sig(&mut self, sig_id: SigId, visited: &mut BTreeSet<SigId>) {
        if !visited.insert(sig_id) {
            return;
        }
        let Ok(sem) = self.arena.get_sig(sig_id) else {
            return;
        };
        match sem {
            SemSig::Structure(body) => {
                for &st in body.types.values() {
                    if st.raw() >= 100 && !self.ext_types.contains_key(&st) {
                        self.local_declared_stamps.insert(st);
                    }
                }
                for (mname, mentry) in &body.modules {
                    self.local_mod_names.insert(mname.clone());
                    if mentry.stamp.raw() >= 100 && !self.ext_mods.contains_key(&mentry.stamp) {
                        self.local_declared_stamps.insert(mentry.stamp);
                    }
                    self.index_local_owned_sig(mentry.sig_id, visited);
                }
                for &mt_sig in body.mod_types.values() {
                    self.index_local_owned_sig(mt_sig, visited);
                }
                for c in body.classes.values() {
                    if c.stamp.raw() >= 100 && !self.ext_classes.contains_key(&c.stamp) {
                        self.local_declared_stamps.insert(c.stamp);
                    }
                }
                for ct in body.class_types.values() {
                    if ct.stamp.raw() >= 100 && !self.ext_classes.contains_key(&ct.stamp) {
                        self.local_declared_stamps.insert(ct.stamp);
                    }
                }
            }
            SemSig::Functor { param, result } => {
                if let SemFunctorParam::Named {
                    name,
                    param_stamp,
                    sig_id: param_sig,
                } = param
                {
                    if let Some(u) = name {
                        self.local_mod_names.insert(u.as_str().to_owned());
                    }
                    self.local_declared_stamps.insert(*param_stamp);
                    self.index_local_owned_sig(*param_sig, visited);
                }
                self.index_local_owned_sig(*result, visited);
            }
        }
    }

    /// Parses a qualified display name (`"Base.box"` or `"M.Sub.t"`) into `(module_path, type_name)`
    /// when it refers to a genuine external module outside `self.unit_name`.
    ///
    /// # Arguments
    /// * `display_name` - Candidate qualified type name.
    ///
    /// # Returns
    /// `Some((module_path, type_name))` if external, otherwise `None`.
    pub(super) fn split_external_qual_type(
        &self,
        display_name: &str,
    ) -> Option<(Vec<String>, String)> {
        if !display_name.contains('.') || display_name.contains('(') || display_name.contains(')') {
            return None;
        }
        let mut parts: Vec<String> = display_name.split('.').map(str::to_owned).collect();
        let type_name = parts.pop()?;
        let root_mod = parts.first()?;
        let starts_upper = root_mod.chars().next().is_some_and(char::is_uppercase);
        if !starts_upper
            || type_name.is_empty()
            || root_mod == self.unit_name
            || self.local_mod_names.contains(root_mod)
        {
            return None;
        }
        Some((parts, type_name))
    }

    /// Classifies the [`BinaryStampOrigin`] of `stamp` using pre-indexed external maps and `hint_name`.
    ///
    /// # Arguments
    /// * `stamp` - Candidate [`StampId`].
    /// * `hint_name` - Optional qualified display name from an enclosing [`Ty::Constr`] / [`CtorInfo`] / [`FieldInfo`].
    ///
    /// # Returns
    /// Resolved [`BinaryStampOrigin`].
    pub(super) fn classify_stamp_origin(
        &self,
        stamp: StampId,
        hint_name: Option<&str>,
    ) -> BinaryStampOrigin {
        if stamp.raw() < 100 {
            return BinaryStampOrigin::Builtin(stamp.raw());
        }
        if let Some((mp, tn)) = self.ext_types.get(&stamp) {
            return BinaryStampOrigin::ExternalType {
                module_path: mp.clone(),
                type_name: tn.clone(),
            };
        }
        if let Some((mp, cn, kind)) = self.ext_classes.get(&stamp) {
            let kind_tag = match kind {
                BinaryClassNamespace::Class => 0,
                BinaryClassNamespace::ClassType => 1,
            };
            return BinaryStampOrigin::ExternalClass {
                module_path: mp.clone(),
                name: cn.clone(),
                kind_tag,
            };
        }
        if let Some(mp) = self.ext_mods.get(&stamp) {
            return BinaryStampOrigin::ExternalModule {
                module_path: mp.clone(),
            };
        }
        if !self.local_declared_stamps.contains(&stamp) {
            let candidate = hint_name.or_else(|| {
                self.arena
                    .get_type_decl(stamp)
                    .map(|d| d.display_name.as_str())
            });
            if let Some(qname) = candidate
                && let Some((module_path, type_name)) = self.split_external_qual_type(qname)
            {
                return BinaryStampOrigin::ExternalType {
                    module_path,
                    type_name,
                };
            }
        }
        BinaryStampOrigin::Local
    }

    /// Interns `stamp` into `self.stamps`, recursively collecting its [`TypeDeclInfo`] and arena metadata.
    ///
    /// # Arguments
    /// * `stamp` - Target [`StampId`].
    /// * `hint_name` - Optional display-name hint for external module detection.
    ///
    /// # Returns
    /// Dense `u32` index into `self.stamps`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if an internal arena handle referenced by `stamp`'s declaration is invalid.
    pub(super) fn intern_stamp(
        &mut self,
        stamp: StampId,
        hint_name: Option<&str>,
    ) -> OlangResult<u32> {
        if let Some(&existing_idx) = self.stamp_to_idx.get(&stamp) {
            if !self.local_declared_stamps.contains(&stamp)
                && let Some(qname) = hint_name
                && let Some((module_path, type_name)) = self.split_external_qual_type(qname)
            {
                let pos = usize::try_from(existing_idx).unwrap_or(usize::MAX);
                for slot in self.stamps.iter_mut().skip(pos).take(1) {
                    if slot.origin == BinaryStampOrigin::Local {
                        slot.origin = BinaryStampOrigin::ExternalType {
                            module_path: module_path.clone(),
                            type_name: type_name.clone(),
                        };
                    }
                }
            }
            return Ok(existing_idx);
        }

        let idx = u32::try_from(self.stamps.len()).unwrap_or(u32::MAX);
        let origin = self.classify_stamp_origin(stamp, hint_name);
        let immediate_flag = self.arena.type_immediate(stamp);
        let class_variances = self.arena.class_variances(stamp).map(<[Variance]>::to_vec);
        let destructive_alias = if self.arena.is_destructive_alias(stamp) {
            DestructiveAliasMarker::DestructiveAlias
        } else {
            DestructiveAliasMarker::Normal
        };
        let local_stamp_level = self.arena.local_stamp_level(stamp).map(TypeLevel::raw);

        self.stamp_to_idx.insert(stamp, idx);
        self.stamps.push(BinaryStampEntry {
            origin,
            type_decl: None,
            immediate_flag,
            type_param_constraints: Vec::new(),
            class_variances,
            destructive_alias,
            local_stamp_level,
        });

        let mut type_decl = if stamp.raw() >= 100 {
            if let Some(decl) = self.arena.get_type_decl(stamp).cloned() {
                Some(self.convert_type_decl(&decl)?)
            } else {
                None
            }
        } else {
            None
        };
        let raw_constraints = self.arena.type_param_constraints(stamp).to_vec();
        let mut constraints = Vec::with_capacity(raw_constraints.len());
        for (pidx, bound_ty) in raw_constraints {
            let pidx_u32 = u32::try_from(pidx).unwrap_or(u32::MAX);
            let bty_idx = self.intern_ty(bound_ty)?;
            constraints.push((pidx_u32, bty_idx));
        }

        let pos = usize::try_from(idx).unwrap_or(usize::MAX);
        for slot in self.stamps.iter_mut().skip(pos).take(1) {
            slot.type_decl = type_decl.take();
            slot.type_param_constraints = std::mem::take(&mut constraints);
        }
        Ok(idx)
    }

    /// Converts a [`TypeDeclInfo`] into [`BinaryTypeDeclInfo`].
    ///
    /// # Arguments
    /// * `decl` - Source [`TypeDeclInfo`].
    ///
    /// # Returns
    /// Serialized [`BinaryTypeDeclInfo`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena handles.
    pub(super) fn convert_type_decl(
        &mut self,
        decl: &TypeDeclInfo,
    ) -> OlangResult<BinaryTypeDeclInfo> {
        let mut param_vars = Vec::with_capacity(decl.param_vars.len());
        for &pv in &decl.param_vars {
            param_vars.push(self.intern_var(pv)?);
        }
        let manifest = match decl.manifest {
            Some(m) => Some(self.intern_ty(m)?),
            None => None,
        };
        let kind = match &decl.kind {
            SemTypeKind::Abstract => BinarySemTypeKind::Abstract,
            SemTypeKind::Alias(t) => BinarySemTypeKind::Alias(self.intern_ty(*t)?),
            SemTypeKind::Variant(ctors) => {
                let mut bctors = Vec::with_capacity(ctors.len());
                for c in ctors {
                    bctors.push(self.convert_ctor_info(c)?);
                }
                BinarySemTypeKind::Variant(bctors)
            }
            SemTypeKind::Record(fields) => {
                let mut bfields = Vec::with_capacity(fields.len());
                for f in fields {
                    bfields.push(self.convert_field_info(f)?);
                }
                BinarySemTypeKind::Record(bfields)
            }
            SemTypeKind::Open => BinarySemTypeKind::Open,
            SemTypeKind::External(tag) => BinarySemTypeKind::External(tag.as_str().to_owned()),
        };
        Ok(BinaryTypeDeclInfo {
            display_name: decl.display_name.clone(),
            param_vars,
            variances: decl.variances.clone(),
            injectivities: decl.injectivities.clone(),
            manifest,
            kind,
            private_flag: decl.private_flag,
            unboxed: decl.unboxed,
            local_scope_depth: decl.local_scope_depth,
        })
    }

    /// Converts a [`CtorInfo`] into [`BinaryCtorInfo`].
    ///
    /// # Arguments
    /// * `c` - Source [`CtorInfo`].
    ///
    /// # Returns
    /// Serialized [`BinaryCtorInfo`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena handles.
    pub(super) fn convert_ctor_info(&mut self, c: &CtorInfo) -> OlangResult<BinaryCtorInfo> {
        let owner_stamp_idx = self.intern_stamp(c.owner_stamp, Some(&c.owner_name))?;
        let mut universal_vars = Vec::with_capacity(c.universal_vars.len());
        for &uv in &c.universal_vars {
            universal_vars.push(self.intern_var(uv)?);
        }
        let mut existential_vars = Vec::with_capacity(c.existential_vars.len());
        for (ename, ev) in &c.existential_vars {
            existential_vars.push((ename.clone(), self.intern_var(*ev)?));
        }
        let payload = match &c.payload {
            CtorPayload::Nullary => BinaryCtorPayload::Nullary,
            CtorPayload::Tuple(tys) => {
                let mut btys = Vec::with_capacity(tys.len());
                for &t in tys {
                    btys.push(self.intern_ty(t)?);
                }
                BinaryCtorPayload::Tuple(btys)
            }
            CtorPayload::InlineRecord(fields) => {
                let mut bfields = Vec::with_capacity(fields.len());
                for f in fields {
                    bfields.push(self.convert_field_info(f)?);
                }
                BinaryCtorPayload::InlineRecord(bfields)
            }
        };
        let mut ret_args = Vec::with_capacity(c.ret_args.len());
        for &r in &c.ret_args {
            ret_args.push(self.intern_ty(r)?);
        }
        Ok(BinaryCtorInfo {
            name: c.name.clone(),
            owner_stamp_idx,
            owner_name: c.owner_name.clone(),
            universal_vars,
            existential_vars,
            payload,
            ret_args,
            gadt_flag: c.gadt_flag,
            runtime_tag: c.runtime_tag,
        })
    }

    /// Converts a [`FieldInfo`] into [`BinaryFieldInfo`].
    ///
    /// # Arguments
    /// * `f` - Source [`FieldInfo`].
    ///
    /// # Returns
    /// Serialized [`BinaryFieldInfo`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena handles.
    pub(super) fn convert_field_info(&mut self, f: &FieldInfo) -> OlangResult<BinaryFieldInfo> {
        let owner_stamp_idx = self.intern_stamp(f.owner_stamp, Some(&f.owner_name))?;
        let mut type_params = Vec::with_capacity(f.type_params.len());
        for &tp in &f.type_params {
            type_params.push(self.intern_var(tp)?);
        }
        let mut owner_args = Vec::with_capacity(f.owner_args.len());
        for &oa in &f.owner_args {
            owner_args.push(self.intern_ty(oa)?);
        }
        let field_ty_idx = self.intern_ty(f.field_ty)?;
        Ok(BinaryFieldInfo {
            name: f.name.clone(),
            owner_stamp_idx,
            owner_name: f.owner_name.clone(),
            type_params,
            owner_args,
            field_ty_idx,
            mutability: f.mutability,
            atomic: f.atomic,
            slot_index: u32::try_from(f.slot_index).unwrap_or(u32::MAX),
        })
    }

    /// Interns a [`TypeVarId`] into `self.vars` with pre-reservation so cyclic variable/row knots terminate.
    ///
    /// # Arguments
    /// * `var` - Target [`TypeVarId`].
    ///
    /// # Returns
    /// Dense `u32` index into `self.vars`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `var` is out of bounds.
    pub(super) fn intern_var(&mut self, var: TypeVarId) -> OlangResult<u32> {
        if let Some(&idx) = self.var_to_idx.get(&var) {
            return Ok(idx);
        }
        let idx = u32::try_from(self.vars.len()).unwrap_or(u32::MAX);
        self.var_to_idx.insert(var, idx);
        self.vars.push(BinaryTypeVarState::Unbound {
            level: TypeLevel::ROOT.raw(),
            weak: WeakFlag::Generalizable,
        });
        let bstate = match self.arena.var_state(var)? {
            TypeVarState::Unbound { level, weak } => BinaryTypeVarState::Unbound {
                level: level.raw(),
                weak,
            },
            TypeVarState::Link(target_ty) => BinaryTypeVarState::Link(self.intern_ty(target_ty)?),
        };
        let pos = usize::try_from(idx).unwrap_or(usize::MAX);
        for slot in self.vars.iter_mut().skip(pos).take(1) {
            *slot = bstate;
        }
        Ok(idx)
    }

    /// Interns a [`PolyRowId`] (following `repr_poly_row` canonicalization) with two-phase cycle memoization.
    ///
    /// # Arguments
    /// * `row_id` - Target [`PolyRowId`].
    ///
    /// # Returns
    /// Dense `u32` index into `self.poly_rows`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `row_id` is out of bounds.
    pub(super) fn intern_poly_row(&mut self, row_id: PolyRowId) -> OlangResult<u32> {
        let (canon_id, row_ref) = self.arena.repr_poly_row(row_id)?;
        if let Some(&idx) = self.poly_row_to_idx.get(&canon_id) {
            return Ok(idx);
        }
        let cloned = row_ref.clone();
        let idx = u32::try_from(self.poly_rows.len()).unwrap_or(u32::MAX);
        self.poly_row_to_idx.insert(canon_id, idx);
        self.poly_rows.push(BinaryPolyRowState {
            kind: cloned.kind,
            tags: Vec::new(),
            gt_tags: Vec::new(),
            row_tail: None,
            link: None,
            level: cloned.level.raw(),
        });

        let mut tags = Vec::with_capacity(cloned.tags.len());
        for (tname, spec) in cloned.tags {
            let bspec = match spec {
                PolyTagSpec::Nullary => BinaryPolyTagSpec::Nullary,
                PolyTagSpec::Single(p) => BinaryPolyTagSpec::Single(self.intern_ty(p)?),
                PolyTagSpec::Conjunctive {
                    empty_present,
                    payloads,
                } => {
                    let mut ps = Vec::with_capacity(payloads.len());
                    for p in payloads {
                        ps.push(self.intern_ty(p)?);
                    }
                    BinaryPolyTagSpec::Conjunctive {
                        empty_present,
                        payloads: ps,
                    }
                }
            };
            tags.push((tname, bspec));
        }
        let row_tail = match cloned.row_tail {
            Some(rt) => Some(self.intern_ty(rt)?),
            None => None,
        };
        let mut gt_tags: Vec<String> = cloned.gt_tags.into_iter().collect();
        let pos = usize::try_from(idx).unwrap_or(usize::MAX);
        for slot in self.poly_rows.iter_mut().skip(pos).take(1) {
            slot.tags = std::mem::take(&mut tags);
            slot.gt_tags = std::mem::take(&mut gt_tags);
            slot.row_tail = row_tail;
        }
        Ok(idx)
    }

    /// Interns an [`ObjRowId`] (following `repr_obj_row` canonicalization) with two-phase cycle memoization.
    ///
    /// # Arguments
    /// * `obj_id` - Target [`ObjRowId`].
    ///
    /// # Returns
    /// Dense `u32` index into `self.obj_rows`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `obj_id` is out of bounds.
    pub(super) fn intern_obj_row(&mut self, obj_id: ObjRowId) -> OlangResult<u32> {
        let (canon_id, row_ref) = self.arena.repr_obj_row(obj_id)?;
        if let Some(&idx) = self.obj_row_to_idx.get(&canon_id) {
            return Ok(idx);
        }
        let cloned = row_ref.clone();
        let idx = u32::try_from(self.obj_rows.len()).unwrap_or(u32::MAX);
        self.obj_row_to_idx.insert(canon_id, idx);
        self.obj_rows.push(BinaryObjRowState {
            methods: Vec::new(),
            open_flag: cloned.open_flag,
            row_tail: None,
            link: None,
            level: cloned.level.raw(),
        });

        let mut methods = Vec::with_capacity(cloned.methods.len());
        for (mname, entry) in cloned.methods {
            let ty_idx = self.intern_ty(entry.ty)?;
            methods.push((
                mname,
                BinaryObjMethodEntry {
                    ty_idx,
                    visibility: entry.visibility,
                },
            ));
        }
        let row_tail = match cloned.row_tail {
            Some(rt) => Some(self.intern_ty(rt)?),
            None => None,
        };
        let pos = usize::try_from(idx).unwrap_or(usize::MAX);
        for slot in self.obj_rows.iter_mut().skip(pos).take(1) {
            slot.methods = std::mem::take(&mut methods);
            slot.row_tail = row_tail;
        }
        Ok(idx)
    }

    /// Converts a [`TypeScheme`] into [`BinaryTypeScheme`].
    ///
    /// # Arguments
    /// * `scheme` - Source [`TypeScheme`].
    ///
    /// # Returns
    /// Serialized [`BinaryTypeScheme`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena handles.
    pub(super) fn convert_scheme(&mut self, scheme: &TypeScheme) -> OlangResult<BinaryTypeScheme> {
        let mut vars = Vec::with_capacity(scheme.vars.len());
        for &v in &scheme.vars {
            vars.push(self.intern_var(v)?);
        }
        let body_ty_idx = self.intern_ty(scheme.body)?;
        Ok(BinaryTypeScheme { vars, body_ty_idx })
    }

    /// Interns a [`TypeId`] into `self.tys` in post-order (children before parents).
    ///
    /// # Arguments
    /// * `ty_id` - Target [`TypeId`].
    ///
    /// # Returns
    /// Dense `u32` index into `self.tys`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `ty_id` is out of bounds.
    pub(super) fn intern_ty(&mut self, ty_id: TypeId) -> OlangResult<u32> {
        if let Some(&idx) = self.ty_to_idx.get(&ty_id) {
            return Ok(idx);
        }
        let node = self.arena.get(ty_id)?.clone();
        let bty = match node {
            Ty::Var(v) => BinaryTy::Var(self.intern_var(v)?),
            Ty::Prim(p) => BinaryTy::Prim(p),
            Ty::Tuple(items) => {
                let mut bitems = Vec::with_capacity(items.len());
                for (lbl, sub_ty) in items {
                    bitems.push((lbl.map(|l| l.as_str().to_owned()), self.intern_ty(sub_ty)?));
                }
                BinaryTy::Tuple(bitems)
            }
            Ty::Arrow {
                label,
                domain,
                codomain,
            } => self.intern_arrow_ty(label, domain, codomain)?,
            Ty::ModArrow {
                param_name,
                param_stamp,
                sig_id,
                codomain,
            } => {
                self.local_declared_stamps.insert(param_stamp);
                if let Some(ref u) = param_name {
                    self.local_mod_names.insert(u.as_str().to_owned());
                }
                let param_stamp_idx = self.intern_stamp(param_stamp, None)?;
                let sig_idx = self.intern_sig(sig_id)?;
                let cod_idx = self.intern_ty(codomain)?;
                BinaryTy::ModArrow {
                    param_name: param_name.map(|u| u.as_str().to_owned()),
                    param_stamp_idx,
                    sig_idx,
                    codomain: cod_idx,
                }
            }
            Ty::Constr {
                stamp,
                display_name,
                args,
            } => {
                let stamp_idx = self.intern_stamp(stamp, Some(&display_name))?;
                let mut bargs = Vec::with_capacity(args.len());
                for a in args {
                    bargs.push(self.intern_ty(a)?);
                }
                BinaryTy::Constr {
                    stamp_idx,
                    display_name,
                    args: bargs,
                }
            }
            Ty::Skolem(sk) => BinaryTy::Skolem(self.intern_skolem(sk)),
            Ty::Poly(scheme) => BinaryTy::Poly(self.convert_scheme(&scheme)?),
            Ty::PolyVariant(pr_id) => BinaryTy::PolyVariant(self.intern_poly_row(pr_id)?),
            Ty::Object(or_id) => BinaryTy::Object(self.intern_obj_row(or_id)?),
            Ty::Package {
                sig_name,
                sig_id,
                constraints,
            } => {
                let sig_idx = self.intern_sig(sig_id)?;
                let mut bcs = Vec::with_capacity(constraints.len());
                for (cname, cty) in constraints {
                    bcs.push((cname, self.intern_ty(cty)?));
                }
                BinaryTy::Package {
                    sig_name,
                    sig_idx,
                    constraints: bcs,
                }
            }
        };
        if let Some(&already) = self.ty_to_idx.get(&ty_id) {
            return Ok(already);
        }
        let idx = u32::try_from(self.tys.len()).unwrap_or(u32::MAX);
        self.ty_to_idx.insert(ty_id, idx);
        self.tys.push(bty);
        Ok(idx)
    }

    /// Converts a [`Ty::Arrow`] triple into a [`BinaryTy::Arrow`].
    ///
    /// # Arguments
    /// * `label` - Source [`ParamLabel`].
    /// * `domain` - Domain [`TypeId`].
    /// * `codomain` - Codomain [`TypeId`].
    ///
    /// # Returns
    /// Interned [`BinaryTy::Arrow`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `domain` or `codomain` is out of bounds.
    pub(super) fn intern_arrow_ty(
        &mut self,
        label: ParamLabel,
        domain: TypeId,
        codomain: TypeId,
    ) -> OlangResult<BinaryTy> {
        let blabel = match label {
            ParamLabel::Nolabel => BinaryParamLabel::Nolabel,
            ParamLabel::Labeled(l) => BinaryParamLabel::Labeled(l.as_str().to_owned()),
            ParamLabel::Optional(l) => BinaryParamLabel::Optional(l.as_str().to_owned()),
        };
        let d_idx = self.intern_ty(domain)?;
        let c_idx = self.intern_ty(codomain)?;
        Ok(BinaryTy::Arrow {
            label: blabel,
            domain: d_idx,
            codomain: c_idx,
        })
    }

    /// Interns a [`crate::types::SkolemInfo`] into `self.skolems`.
    ///
    /// # Arguments
    /// * `sk` - [`crate::types::SkolemInfo`].
    ///
    /// # Returns
    /// Dense `u32` skolem index.
    pub(super) fn intern_skolem(&mut self, sk: crate::types::SkolemInfo) -> u32 {
        if let Some(&existing) = self.skolem_to_idx.get(&sk.id) {
            existing
        } else {
            let next = u32::try_from(self.skolems.len()).unwrap_or(u32::MAX);
            let lvl = self.arena.skolem_level(sk.id).raw();
            self.skolem_to_idx.insert(sk.id, next);
            self.skolems.push(BinarySkolemEntry {
                name: sk.name,
                scope_depth: sk.scope_depth,
                origin: sk.origin,
                level: lvl,
            });
            next
        }
    }

    /// Converts a [`ClassInfo`] into [`BinaryClassInfo`].
    ///
    /// # Arguments
    /// * `info` - Source [`ClassInfo`].
    ///
    /// # Returns
    /// Serialized [`BinaryClassInfo`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena handles.
    pub(super) fn convert_class_info(&mut self, info: &ClassInfo) -> OlangResult<BinaryClassInfo> {
        let stamp_idx = self.intern_stamp(info.stamp, None)?;
        let mut type_params = Vec::with_capacity(info.type_params.len());
        for &tp in &info.type_params {
            type_params.push(self.intern_var(tp)?);
        }
        let constructor_ty_idx = self.intern_ty(info.constructor_ty)?;
        let mut public_methods = Vec::with_capacity(info.public_methods.len());
        for (mname, &mty) in &info.public_methods {
            public_methods.push((mname.clone(), self.intern_ty(mty)?));
        }
        let mut private_methods = Vec::with_capacity(info.private_methods.len());
        for (mname, &mty) in &info.private_methods {
            private_methods.push((mname.clone(), self.intern_ty(mty)?));
        }
        let virtual_members: Vec<String> = info.virtual_members.iter().cloned().collect();
        let mut inst_vars = Vec::with_capacity(info.inst_vars.len());
        for (vname, &(vty, mf)) in &info.inst_vars {
            inst_vars.push((vname.clone(), self.intern_ty(vty)?, mf));
        }
        Ok(BinaryClassInfo {
            stamp_idx,
            name: info.name.clone(),
            type_params,
            virtual_flag: info.virtual_flag,
            constructor_ty_idx,
            public_methods,
            private_methods,
            virtual_members,
            inst_vars,
        })
    }

    /// Converts a [`ModuleSigBody`] into [`BinaryModuleSigBody`].
    ///
    /// # Arguments
    /// * `body` - Source [`ModuleSigBody`].
    ///
    /// # Returns
    /// Serialized [`BinaryModuleSigBody`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena handles.
    pub(super) fn convert_sig_body(
        &mut self,
        body: &ModuleSigBody,
    ) -> OlangResult<BinaryModuleSigBody> {
        let mut values = Vec::with_capacity(body.values.len());
        for (k, v) in &body.values {
            values.push((k.clone(), self.convert_scheme(&v.scheme)?));
        }
        let mut types = Vec::with_capacity(body.types.len());
        for (k, &st) in &body.types {
            types.push((k.clone(), self.intern_stamp(st, None)?));
        }
        let mut ctors = Vec::with_capacity(body.ctors.len());
        for (k, c) in &body.ctors {
            ctors.push((k.clone(), self.convert_ctor_info(c)?));
        }
        let mut fields = Vec::with_capacity(body.fields.len());
        for (k, f) in &body.fields {
            fields.push((k.clone(), self.convert_field_info(f)?));
        }
        let mut modules = Vec::with_capacity(body.modules.len());
        for (k, m) in &body.modules {
            let mod_stamp_idx = self.intern_stamp(m.stamp, None)?;
            let mod_sig_idx = self.intern_sig(m.sig_id)?;
            modules.push((k.clone(), mod_stamp_idx, mod_sig_idx));
        }
        let mut mod_types = Vec::with_capacity(body.mod_types.len());
        for (k, &sid) in &body.mod_types {
            mod_types.push((k.clone(), self.intern_sig(sid)?));
        }
        let mut classes = Vec::with_capacity(body.classes.len());
        for (k, c) in &body.classes {
            classes.push((k.clone(), self.convert_class_info(c)?));
        }
        let mut class_types = Vec::with_capacity(body.class_types.len());
        for (k, ct) in &body.class_types {
            class_types.push((k.clone(), self.convert_class_info(ct)?));
        }
        let ordered_items = self.convert_ordered_items(&body.ordered_items)?;
        let cand = self.convert_sig_candidates(body)?;
        let item_spans = body
            .item_spans
            .iter()
            .map(|((ns, name), sp)| {
                (
                    *ns,
                    name.clone(),
                    u64::try_from(sp.start().get()).unwrap_or(u64::MAX),
                    u64::try_from(sp.end().get()).unwrap_or(u64::MAX),
                )
            })
            .collect();
        let external_decls = body
            .external_decls
            .iter()
            .map(|(k, meta)| (k.clone(), meta.clone()))
            .collect();
        let item_alerts = body
            .item_alerts
            .iter()
            .map(|((ns, name), alerts)| (*ns, name.clone(), alerts.clone()))
            .collect();
        let item_docs = body
            .item_docs
            .iter()
            .map(|((ns, name), doc)| (*ns, name.clone(), doc.clone()))
            .collect();

        Ok(BinaryModuleSigBody {
            values,
            types,
            ctors,
            fields,
            modules,
            mod_types,
            classes,
            class_types,
            ordered_items,
            dynamic_slots: body.dynamic_slots.clone(),
            item_spans,
            ctor_candidates: cand.ctor_candidates,
            field_candidates: cand.field_candidates,
            ext_ctors: cand.ext_ctors,
            external_decls,
            item_alerts,
            item_docs,
        })
    }

    /// Converts constructor candidate stacks, field candidate stacks, and extensible constructors of `body`.
    ///
    /// # Arguments
    /// * `body` - Source [`ModuleSigBody`].
    ///
    /// # Returns
    /// Converted [`ConvertedSigCandidates`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena handles.
    pub(super) fn convert_sig_candidates(
        &mut self,
        body: &ModuleSigBody,
    ) -> OlangResult<ConvertedSigCandidates> {
        let mut ctor_candidates = Vec::with_capacity(body.ctor_candidates.len());
        for (k, stack) in &body.ctor_candidates {
            let mut bstack = Vec::with_capacity(stack.len());
            for c in stack {
                bstack.push(self.convert_ctor_info(c)?);
            }
            ctor_candidates.push((k.clone(), bstack));
        }
        let mut field_candidates = Vec::with_capacity(body.field_candidates.len());
        for (k, stack) in &body.field_candidates {
            let mut bstack = Vec::with_capacity(stack.len());
            for f in stack {
                bstack.push(self.convert_field_info(f)?);
            }
            field_candidates.push((k.clone(), bstack));
        }
        let mut ext_ctors = Vec::with_capacity(body.ext_ctors.len());
        for ec in &body.ext_ctors {
            ext_ctors.push(self.convert_ctor_info(ec)?);
        }
        Ok(ConvertedSigCandidates {
            ctor_candidates,
            field_candidates,
            ext_ctors,
        })
    }

    /// Converts a slice of [`SigOrderedItem`]s into [`BinarySigOrderedItem`]s.
    ///
    /// # Arguments
    /// * `items` - Source [`SigOrderedItem`] slice.
    ///
    /// # Returns
    /// Serialized [`BinarySigOrderedItem`] vector.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena handles.
    pub(super) fn convert_ordered_items(
        &mut self,
        items: &[SigOrderedItem],
    ) -> OlangResult<Vec<BinarySigOrderedItem>> {
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            let bitem = match item {
                SigOrderedItem::Type(name, st) => {
                    BinarySigOrderedItem::Type(name.clone(), self.intern_stamp(*st, None)?)
                }
                SigOrderedItem::Value(name) => BinarySigOrderedItem::Value(name.clone()),
                SigOrderedItem::Exception(name) => BinarySigOrderedItem::Exception(name.clone()),
                SigOrderedItem::Module(name) => BinarySigOrderedItem::Module(name.clone()),
                SigOrderedItem::ModuleType(name, sid_opt) => {
                    let bsid = match sid_opt {
                        Some(sid) => Some(self.intern_sig(*sid)?),
                        None => None,
                    };
                    BinarySigOrderedItem::ModuleType(name.clone(), bsid)
                }
                SigOrderedItem::Class(name) => BinarySigOrderedItem::Class(name.clone()),
                SigOrderedItem::ClassType(name) => BinarySigOrderedItem::ClassType(name.clone()),
                SigOrderedItem::ModuleAlias(name, target) => {
                    BinarySigOrderedItem::ModuleAlias(name.clone(), target.clone())
                }
            };
            out.push(bitem);
        }
        Ok(out)
    }

    /// Interns a [`SigId`] into `self.sigs` with two-phase placeholder insertion for `module rec` cycles.
    ///
    /// # Arguments
    /// * `sig_id` - Target [`SigId`].
    ///
    /// # Returns
    /// Dense `u32` index into `self.sigs`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `sig_id` is out of bounds.
    pub(super) fn intern_sig(&mut self, sig_id: SigId) -> OlangResult<u32> {
        if let Some(&idx) = self.sig_to_idx.get(&sig_id) {
            return Ok(idx);
        }
        let idx = u32::try_from(self.sigs.len()).unwrap_or(u32::MAX);
        self.sig_to_idx.insert(sig_id, idx);
        self.sigs.push(BinarySemSig::Structure(Box::default()));

        let mut bsig = match self.arena.get_sig(sig_id)?.clone() {
            SemSig::Structure(body) => {
                BinarySemSig::Structure(Box::new(self.convert_sig_body(&body)?))
            }
            SemSig::Functor { param, result } => {
                let bparam = match param {
                    SemFunctorParam::Unit => BinaryFunctorParam::Unit,
                    SemFunctorParam::Named {
                        name,
                        param_stamp,
                        sig_id: ps,
                    } => {
                        self.local_declared_stamps.insert(param_stamp);
                        if let Some(ref u) = name {
                            self.local_mod_names.insert(u.as_str().to_owned());
                        }
                        let param_stamp_idx = self.intern_stamp(param_stamp, None)?;
                        let sig_idx = self.intern_sig(ps)?;
                        BinaryFunctorParam::Named {
                            name: name.map(|u| u.as_str().to_owned()),
                            param_stamp_idx,
                            sig_idx,
                        }
                    }
                };
                let result_sig_idx = self.intern_sig(result)?;
                BinarySemSig::Functor {
                    param: bparam,
                    result_sig_idx,
                }
            }
        };
        let pos = usize::try_from(idx).unwrap_or(usize::MAX);
        for slot in self.sigs.iter_mut().skip(pos).take(1) {
            *slot = std::mem::replace(&mut bsig, BinarySemSig::Structure(Box::default()));
        }
        Ok(idx)
    }

    /// Finalizes collection from `root_sig` into a self-contained [`BinarySemSigGraph`].
    ///
    /// # Arguments
    /// * `root_sig` - Root exported [`SigId`].
    ///
    /// # Returns
    /// Complete [`BinarySemSigGraph`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid arena handles.
    pub(super) fn finish(mut self, root_sig: SigId) -> OlangResult<BinarySemSigGraph> {
        let root_sig_idx = self.intern_sig(root_sig)?;
        let mut private_ext_ctors = Vec::new();
        for (owner_st, ctor_name) in self.arena.private_ext_ctors_set() {
            if let Some(&st_idx) = self.stamp_to_idx.get(owner_st) {
                private_ext_ctors.push((st_idx, ctor_name.clone()));
            }
        }
        Ok(BinarySemSigGraph {
            unit_name: self.unit_name.to_owned(),
            root_sig_idx,
            stamps: self.stamps,
            private_ext_ctors,
            vars: self.vars,
            skolems: self.skolems,
            poly_rows: self.poly_rows,
            obj_rows: self.obj_rows,
            tys: self.tys,
            sigs: self.sigs,
        })
    }
}
