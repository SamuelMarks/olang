// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Multi-namespace lexical resolution,constructor/field disambiguation, and path lookup.

use super::{DisambiguationOutcome, LexicalEnv, Namespace, SymbolTable};
use crate::types::ClassInfo;
use crate::types::CtorInfo;
use crate::types::FieldInfo;
use crate::types::SemFunctorParam;
use crate::types::SemSig;
use crate::types::SemTypeKind;
use crate::types::SigId;
use crate::types::TypeArena;
use crate::types::TypeId;
use crate::types::TypeScheme;
use crate::types::builtin_stamps;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_syntax::ast::ModPath;
use olang_syntax::ast::ModTypeName;
use olang_syntax::ast::MutableFlag;
use olang_syntax::ast::QualIdent;
use olang_syntax::ast::ValueName;
use olang_syntax::source_map::SourceMap;
use olang_types::compiler::LowerIdent;
use olang_types::compiler::StampId;
use olang_types::compiler::SymbolId;
use olang_types::compiler::UpperIdent;
use olang_types::span::SourceSpan;
use std::collections::BTreeSet;

impl LexicalEnv {
    /// Looks up a locally abstract rigid `(type a)` binding in scope.
    ///
    /// # Arguments
    /// * `name` - Unqualified lowercase type name.
    ///
    /// # Returns
    /// `Some(TypeId)` if `name` is an active `(type a)` skolem.
    #[must_use]
    pub fn lookup_rigid_type(&self, name: &str) -> Option<TypeId> {
        for frame in self.frames_rev() {
            if let Some(&ty) = frame.rigid_types.get(name) {
                return Some(ty);
            }
        }
        None
    }

    /// Looks up an object instance variable in scope.
    ///
    /// # Arguments
    /// * `name` - Instance variable name.
    ///
    /// # Returns
    /// Optional `(TypeId, MutableFlag, Option<SymbolId>)`.
    #[must_use]
    pub fn lookup_inst_var(&self, name: &str) -> Option<(TypeId, MutableFlag, Option<SymbolId>)> {
        for frame in self.frames_rev() {
            if let Some(entry) = frame.inst_vars.get(name) {
                return Some(*entry);
            }
        }
        None
    }

    /// Resolves an unqualified uppercase module identifier `ident` across lexical frames and `-H` hidden units.
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `ident` - Uppercase module name.
    /// * `source_map` - [`SourceMap`] for diagnostics and `REF` recording.
    /// * `span` - [`SourceSpan`] of the reference.
    /// * `symbols` - [`SymbolTable`] to record module `REF`s.
    ///
    /// # Returns
    /// Triple `(module_stamp, sig_id, formatted_path)`.
    ///
    /// # Errors
    /// Returns [`OlangError::NameResolution`] if `ident` is unbound.
    pub(super) fn resolve_mod_ident(
        &mut self,
        arena: &mut TypeArena,
        ident: &str,
        source_map: &SourceMap,
        span: SourceSpan,
        symbols: &mut SymbolTable,
    ) -> OlangResult<(StampId, SigId, String)> {
        let mut resolved_ident = ident.to_owned();
        let mut alias_oid: Option<u32> = None;
        for frame in self.frames_rev() {
            if frame.modules.contains_key(resolved_ident.as_str()) {
                break;
            }
            if let Some(target) = frame.module_aliases.get(resolved_ident.as_str()) {
                alias_oid = frame
                    .binding_open_ids
                    .get(&(Namespace::Module, resolved_ident.clone()))
                    .copied();
                resolved_ident.clone_from(target);
                break;
            }
        }
        let lookup_key = resolved_ident.as_str();
        let mut found_mod: Option<(StampId, SigId, Option<SymbolId>, Option<u32>)> = None;
        for frame in self.frames_rev() {
            if let Some(&(stamp, sig_id, sym_opt)) = frame.modules.get(lookup_key) {
                let oid = frame
                    .binding_open_ids
                    .get(&(Namespace::Module, lookup_key.to_owned()))
                    .copied()
                    .or(alias_oid);
                found_mod = Some((stamp, sig_id, sym_opt, oid));
                break;
            }
        }
        if let Some((stamp, sig_id, sym_opt, oid_opt)) = found_mod {
            if sym_opt.is_none() && self.preloaded_stdlib_stamps.contains(&stamp) {
                self.check_stdlib_module_era(lookup_key, source_map, span)?;
            }
            if let Some(oid) = oid_opt {
                self.used_open_ids.insert(oid);
            }
            if let Some(sym) = sym_opt {
                symbols.record_ref(source_map.resolve_offset(span.start()), sym);
            } else {
                arena.activate_cmi_module(lookup_key)?;
            }
            return Ok((stamp, sig_id, ident.to_owned()));
        }
        if self.hidden_lookup_enabled
            && let Some(&(stamp, sig_id)) = self.hidden_modules.get(lookup_key)
        {
            arena.activate_cmi_module(lookup_key)?;
            return Ok((stamp, sig_id, ident.to_owned()));
        }
        self.check_stdlib_module_era(lookup_key, source_map, span)?;
        Err(name_err(
            source_map,
            span,
            ident,
            "module",
            "unbound module",
        ))
    }

    /// Resolves an applicative functor path application `func_path(arg_path)` into `(StampId, SigId, display)`.
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `paths` - Pair `(func_path, arg_path)` of applied [`ModPath`]s.
    /// * `source_map` - [`SourceMap`] for diagnostics.
    /// * `span` - [`SourceSpan`] of the application.
    /// * `symbols` - [`SymbolTable`] to record module `REF`s.
    ///
    /// # Returns
    /// Triple `(app_stamp, instantiated_sig_id, formatted_path)`.
    ///
    /// # Errors
    /// Returns [`OlangError`] if the callee is not an applicative functor or argument subsumption fails.
    pub(super) fn resolve_mod_apply(
        &mut self,
        arena: &mut TypeArena,
        paths: (&ModPath, &ModPath),
        source_map: &SourceMap,
        span: SourceSpan,
        symbols: &mut SymbolTable,
    ) -> OlangResult<(StampId, SigId, String)> {
        let (func_path, arg_path) = paths;
        let (f_stamp, f_sig, f_name) =
            self.resolve_mod_path(arena, func_path, source_map, span, symbols)?;
        let (a_stamp, a_sig, a_name) =
            self.resolve_mod_path(arena, arg_path, source_map, span, symbols)?;
        let SemSig::Functor { param, result } = arena.get_sig(f_sig)?.clone() else {
            return Err(name_err(
                source_map,
                span,
                &f_name,
                "module",
                "module path is not an applicative functor",
            ));
        };
        let SemFunctorParam::Named {
            param_stamp,
            sig_id: param_sig,
            ..
        } = param
        else {
            return Err(name_err(
                source_map,
                span,
                &f_name,
                "module",
                "generative functor cannot appear in type path",
            ));
        };
        let app_display = format!("{f_name}({a_name})");
        crate::modules::check_arena_sig_subsumption(arena, a_sig, param_sig, source_map, span)?;
        let app_stamp = arena.applicative_stamp(f_stamp, a_stamp, "$mod");
        let inst_sig = crate::modules::substitute_functor_result_sig(
            arena,
            result,
            &crate::modules::FunctorSubstSpec {
                param_stamp,
                formal_param_sig: Some(param_sig),
                arg_sig: a_sig,
                functor_stamp: f_stamp,
                arg_stamp: a_stamp,
                display_prefix: &app_display,
                applicative: true,
            },
        )?;
        self.register_module_stamp(app_stamp, inst_sig);
        Ok((app_stamp, inst_sig, app_display))
    }

    /// Resolves a structured [`ModPath`] (`M`, `M.N`, or applicative `F(A)`) to `(StampId, SigId, display_prefix)`.
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `path` - Target [`ModPath`].
    /// * `source_map` - [`SourceMap`] for error reporting.
    /// * `span` - [`SourceSpan`] of the reference.
    /// * `symbols` - [`SymbolTable`] to record module `REF`s.
    ///
    /// # Returns
    /// Triple `(module_stamp, sig_id, formatted_path)`.
    ///
    /// # Errors
    /// Returns [`OlangError::NameResolution`] if any module component is unbound or invalid.
    pub fn resolve_mod_path(
        &mut self,
        arena: &mut TypeArena,
        path: &ModPath,
        source_map: &SourceMap,
        span: SourceSpan,
        symbols: &mut SymbolTable,
    ) -> OlangResult<(StampId, SigId, String)> {
        match path {
            ModPath::Ident(u) => {
                self.resolve_mod_ident(arena, u.as_str(), source_map, span, symbols)
            }
            ModPath::Dot(parent, sub) => {
                let (parent_stamp, parent_sig, parent_name) =
                    self.resolve_mod_path(arena, parent, source_map, span, symbols)?;
                if parent_name == "Stdlib" && self.preloaded_stdlib_stamps.contains(&parent_stamp) {
                    self.check_stdlib_module_era(sub.as_str(), source_map, span)?;
                }
                let SemSig::Structure(body) = arena.get_sig(parent_sig)?.clone() else {
                    return Err(name_err(
                        source_map,
                        span,
                        sub.as_str(),
                        "module",
                        "cannot project submodule out of functor",
                    ));
                };
                let Some(entry) = body.modules.get(sub.as_str()) else {
                    return Err(name_err(
                        source_map,
                        span,
                        sub.as_str(),
                        "module",
                        "unbound submodule",
                    ));
                };
                if let Some(alias_root) = body.module_aliases.get(sub.as_str()) {
                    let (a_stamp, a_sig, _) =
                        self.resolve_mod_ident(arena, alias_root, source_map, span, symbols)?;
                    return Ok((a_stamp, a_sig, format!("{parent_name}.{}", sub.as_str())));
                }
                Ok((
                    entry.stamp,
                    entry.sig_id,
                    format!("{parent_name}.{}", sub.as_str()),
                ))
            }
            ModPath::Apply(func_path, arg_path) => {
                self.resolve_mod_apply(arena, (func_path, arg_path), source_map, span, symbols)
            }
        }
    }

    /// Resolves a qualified or unqualified value (`x`, `M.x`, `(+)`).
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `qval` - Qualified [`ValueName`].
    /// * `source_map` - [`SourceMap`] for diagnostics and `REF` recording.
    /// * `span` - Reference [`SourceSpan`].
    /// * `symbols` - [`SymbolTable`].
    ///
    /// # Returns
    /// Resolved [`TypeScheme`].
    ///
    /// # Errors
    /// Returns [`OlangError::NameResolution`] if unbound.
    pub fn resolve_value(
        &mut self,
        arena: &mut TypeArena,
        qval: &QualIdent<ValueName>,
        source_map: &SourceMap,
        span: SourceSpan,
        symbols: &mut SymbolTable,
    ) -> OlangResult<TypeScheme> {
        let key = value_name_key(&qval.name);
        if let Some(mp) = &qval.module_path {
            let (_, sig_id, _) = self.resolve_mod_path(arena, mp, source_map, span, symbols)?;
            let SemSig::Structure(body) = arena.get_sig(sig_id)? else {
                return Err(name_err(
                    source_map,
                    span,
                    &key,
                    "value",
                    "expected structure",
                ));
            };
            let Some(v) = body.values.get(&key) else {
                return Err(name_err(
                    source_map,
                    span,
                    &key,
                    "value",
                    "unbound module value",
                ));
            };
            if let Some(sym) = v.symbol_id {
                symbols.record_ref(source_map.resolve_offset(span.start()), sym);
            }
            return Ok(v.scheme.clone());
        }
        let mut found_val: Option<(TypeScheme, Option<SymbolId>, Option<u32>)> = None;
        for frame in self.frames_rev() {
            if let Some(v) = frame.values.get(&key) {
                let oid = frame
                    .binding_open_ids
                    .get(&(Namespace::Value, key.clone()))
                    .copied();
                found_val = Some((v.scheme.clone(), v.symbol_id, oid));
                break;
            }
        }
        if let Some((scheme, sym_opt, oid_opt)) = found_val {
            if let Some(oid) = oid_opt {
                self.used_open_ids.insert(oid);
            }
            if let Some(sym) = sym_opt {
                symbols.record_ref(source_map.resolve_offset(span.start()), sym);
            }
            return Ok(scheme);
        }
        Err(name_err(source_map, span, &key, "value", "unbound value"))
    }

    /// Resolves a qualified or unqualified type constructor (`int`, `'a list`, `M.t`, `F(A).t`).
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `qtype` - Qualified type [`LowerIdent`].
    /// * `source_map` - [`SourceMap`] for diagnostics.
    /// * `span` - Reference [`SourceSpan`].
    /// * `symbols` - [`SymbolTable`].
    ///
    /// # Returns
    /// Pair `(StampId, display_name)`.
    ///
    /// # Errors
    /// Returns [`OlangError::NameResolution`] if unbound.
    pub fn resolve_type_stamp(
        &mut self,
        arena: &mut TypeArena,
        qtype: &QualIdent<LowerIdent>,
        source_map: &SourceMap,
        span: SourceSpan,
        symbols: &mut SymbolTable,
    ) -> OlangResult<(StampId, String)> {
        let raw = qtype.name.as_str();
        if let Some(mp) = &qtype.module_path {
            let (_, sig_id, mod_disp) =
                self.resolve_mod_path(arena, mp, source_map, span, symbols)?;
            let SemSig::Structure(body) = arena.get_sig(sig_id)? else {
                return Err(name_err(
                    source_map,
                    span,
                    raw,
                    "type",
                    "expected structure",
                ));
            };
            let Some(&stamp) = body.types.get(raw) else {
                return Err(name_err(
                    source_map,
                    span,
                    raw,
                    "type",
                    "unbound module type",
                ));
            };
            let disp = arena
                .get_type_decl(stamp)
                .map_or_else(|| format!("{mod_disp}.{raw}"), |d| d.display_name.clone());
            return Ok((stamp, disp));
        }
        let mut found_ty: Option<(StampId, Option<SymbolId>, Option<u32>)> = None;
        for frame in self.frames_rev() {
            if let Some(&(stamp, sym_opt)) = frame.types.get(raw) {
                let oid = frame
                    .binding_open_ids
                    .get(&(Namespace::Type, raw.to_owned()))
                    .copied();
                found_ty = Some((stamp, sym_opt, oid));
                break;
            }
        }
        if let Some((stamp, sym_opt, oid_opt)) = found_ty {
            if let Some(oid) = oid_opt {
                self.used_open_ids.insert(oid);
            }
            if let Some(sym) = sym_opt {
                symbols.record_ref(source_map.resolve_offset(span.start()), sym);
            }
            let disp = arena
                .get_type_decl(stamp)
                .map_or_else(|| raw.to_owned(), |d| d.display_name.clone());
            return Ok((stamp, disp));
        }
        Err(name_err(
            source_map,
            span,
            raw,
            "type",
            "unbound type constructor",
        ))
    }

    /// Resolves a variant, GADT, or exception constructor (`Some`, `M.Tag`).
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `qctor` - Qualified constructor [`UpperIdent`].
    /// * `source_map` - [`SourceMap`].
    /// * `span` - Reference [`SourceSpan`].
    /// * `symbols` - [`SymbolTable`].
    ///
    /// # Returns
    /// Cloned [`CtorInfo`].
    ///
    /// # Errors
    /// Returns [`OlangError::NameResolution`] if unbound.
    pub fn resolve_ctor(
        &mut self,
        arena: &mut TypeArena,
        qctor: &QualIdent<UpperIdent>,
        source_map: &SourceMap,
        span: SourceSpan,
        symbols: &mut SymbolTable,
    ) -> OlangResult<CtorInfo> {
        self.resolve_ctor_with_expected(arena, qctor, None, source_map, span, symbols)
    }

    /// Resolves a variant, GADT, or exception constructor, supporting type-directed disambiguation via `expected_owner`.
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `qctor` - Qualified or unqualified constructor [`UpperIdent`].
    /// * `expected_owner` - Optional expected variant [`StampId`].
    /// * `source_map` - [`SourceMap`].
    /// * `span` - Reference [`SourceSpan`].
    /// * `symbols` - [`SymbolTable`].
    ///
    /// # Returns
    /// Cloned [`CtorInfo`].
    ///
    /// # Errors
    /// Returns [`OlangError::NameResolution`] if unbound.
    pub fn resolve_ctor_with_expected(
        &mut self,
        arena: &mut TypeArena,
        qctor: &QualIdent<UpperIdent>,
        expected_owner: Option<StampId>,
        source_map: &SourceMap,
        span: SourceSpan,
        symbols: &mut SymbolTable,
    ) -> OlangResult<CtorInfo> {
        let (info, _) = self.resolve_ctor_with_expected_and_diag(
            arena,
            qctor,
            expected_owner,
            source_map,
            span,
            symbols,
        )?;
        Ok(info)
    }

    /// Resolves a module-qualified constructor `mp.raw` with type-directed disambiguation diagnostics.
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `target` - Pair `(module_path, ctor_name)` to resolve.
    /// * `expected_owner` - Optional expected owning variant [`StampId`].
    /// * `loc` - Pair `(source_map, span)` for error reporting.
    /// * `symbols` - [`SymbolTable`] to record module `REF`s.
    ///
    /// # Returns
    /// Pair `(CtorInfo, DisambiguationOutcome)`.
    ///
    /// # Errors
    /// Returns [`OlangError::NameResolution`] if the module path or constructor is unbound.
    pub(super) fn resolve_qualified_ctor_with_diag(
        &mut self,
        arena: &mut TypeArena,
        target: (&ModPath, &str),
        expected_owner: Option<StampId>,
        loc: (&SourceMap, SourceSpan),
        symbols: &mut SymbolTable,
    ) -> OlangResult<(CtorInfo, DisambiguationOutcome)> {
        let (mp, raw) = target;
        let (source_map, span) = loc;
        let (_, sig_id, _) = self.resolve_mod_path(arena, mp, source_map, span, symbols)?;
        let SemSig::Structure(body) = arena.get_sig(sig_id)?.clone() else {
            return Err(name_err(
                source_map,
                span,
                raw,
                "constructor",
                "expected structure",
            ));
        };
        let candidates = body.lookup_ctor_candidates(raw);
        if let Some(owner_stamp) = expected_owner {
            if let Some((idx, found)) = candidates
                .iter()
                .enumerate()
                .find(|(_, c)| c.owner_stamp == owner_stamp)
            {
                let outcome = if idx == 0 {
                    DisambiguationOutcome::Direct
                } else {
                    DisambiguationOutcome::Disambiguated
                };
                return Ok((found.clone(), outcome));
            }
            if body.types.values().any(|&st| st == owner_stamp)
                && let Some(decl) = arena.get_type_decl(owner_stamp)
                && let SemTypeKind::Variant(ctors) = &decl.kind
                && let Some(found) = ctors.iter().find(|c| c.name == raw)
            {
                return Ok((found.clone(), DisambiguationOutcome::Disambiguated));
            }
        }
        if let Some(first) = candidates.first() {
            let outcome = if expected_owner.is_none() && candidates.len() > 1 {
                DisambiguationOutcome::Ambiguous
            } else {
                DisambiguationOutcome::Direct
            };
            return Ok((first.clone(), outcome));
        }
        Err(name_err(
            source_map,
            span,
            raw,
            "constructor",
            "unbound constructor",
        ))
    }

    /// Resolves a constructor across candidate stacks with `W40`/`W41`/`W42` disambiguation diagnostics.
    ///
    /// Supports qualified `M.Foo`, unqualified lexical candidate stacks, and `type +=` extensible
    /// constructors, returning both [`CtorInfo`] and [`DisambiguationOutcome`].
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `qctor` - Qualified or unqualified constructor [`UpperIdent`].
    /// * `expected_owner` - Optional expected owning variant [`StampId`].
    /// * `source_map` - [`SourceMap`].
    /// * `span` - Reference [`SourceSpan`].
    /// * `symbols` - [`SymbolTable`].
    ///
    /// # Returns
    /// Pair `(CtorInfo, DisambiguationOutcome)`.
    ///
    /// # Errors
    /// Returns [`OlangError::NameResolution`] if unbound.
    pub fn resolve_ctor_with_expected_and_diag(
        &mut self,
        arena: &mut TypeArena,
        qctor: &QualIdent<UpperIdent>,
        expected_owner: Option<StampId>,
        source_map: &SourceMap,
        span: SourceSpan,
        symbols: &mut SymbolTable,
    ) -> OlangResult<(CtorInfo, DisambiguationOutcome)> {
        let raw = qctor.name.as_str();
        if let Some(mp) = &qctor.module_path {
            return self.resolve_qualified_ctor_with_diag(
                arena,
                (mp, raw),
                expected_owner,
                (source_map, span),
                symbols,
            );
        }

        let mut lex_candidates: Vec<(CtorInfo, Option<SymbolId>, Option<u32>, usize)> = Vec::new();
        let mut seen_owners = BTreeSet::new();
        for (frame_idx, frame) in self.frames_rev().enumerate() {
            let oid = frame
                .binding_open_ids
                .get(&(Namespace::Constructor, raw.to_owned()))
                .copied();
            if let Some(stack) = frame.ctor_candidates.get(raw) {
                for (info, sym_opt) in stack.iter().rev() {
                    if seen_owners.insert(info.owner_stamp) {
                        lex_candidates.push((info.clone(), *sym_opt, oid, frame_idx));
                    }
                }
            }
            if let Some((info, sym_opt)) = frame.ctors.get(raw)
                && seen_owners.insert(info.owner_stamp)
            {
                lex_candidates.push((info.clone(), *sym_opt, oid, frame_idx));
            }
        }

        if let Some(owner_stamp) = expected_owner {
            if let Some((idx, (info, sym_opt, oid_opt, _))) = lex_candidates
                .iter()
                .enumerate()
                .find(|(_, (c, _, _, _))| c.owner_stamp == owner_stamp)
            {
                if let Some(oid) = *oid_opt {
                    self.used_open_ids.insert(oid);
                }
                if let Some(sym) = *sym_opt {
                    symbols.record_ref(source_map.resolve_offset(span.start()), sym);
                }
                let outcome = if idx == 0 {
                    DisambiguationOutcome::Direct
                } else {
                    DisambiguationOutcome::Disambiguated
                };
                return Ok((info.clone(), outcome));
            }
            if let Some(decl) = arena.get_type_decl(owner_stamp)
                && let SemTypeKind::Variant(ctors) = &decl.kind
                && let Some(found) = ctors.iter().find(|c| c.name == raw)
            {
                return Ok((found.clone(), DisambiguationOutcome::OutOfScope));
            }
        }

        if let Some((first_info, sym_opt, oid_opt, first_frame_idx)) = lex_candidates.first() {
            if let Some(oid) = *oid_opt {
                self.used_open_ids.insert(oid);
            }
            if let Some(sym) = *sym_opt {
                symbols.record_ref(source_map.resolve_offset(span.start()), sym);
            }
            let same_frame_user_count = lex_candidates
                .iter()
                .filter(|(_, s, o, fidx)| *fidx == *first_frame_idx && (s.is_some() || o.is_some()))
                .count();
            let outcome = if expected_owner.is_none() && same_frame_user_count > 1 {
                DisambiguationOutcome::Ambiguous
            } else {
                DisambiguationOutcome::Direct
            };
            return Ok((first_info.clone(), outcome));
        }

        Err(name_err(
            source_map,
            span,
            raw,
            "constructor",
            "unbound constructor",
        ))
    }

    /// Resolves a record field label, supporting type-directed disambiguation via `expected_owner`.
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `qfield` - Qualified or unqualified field [`LowerIdent`].
    /// * `expected_owner` - Optional expected record [`StampId`].
    /// * `source_map` - [`SourceMap`].
    /// * `span` - Reference [`SourceSpan`].
    /// * `symbols` - [`SymbolTable`].
    ///
    /// # Returns
    /// Cloned [`FieldInfo`].
    ///
    /// # Errors
    /// Returns [`OlangError::NameResolution`] if no matching record field exists.
    pub fn resolve_field(
        &mut self,
        arena: &mut TypeArena,
        qfield: &QualIdent<LowerIdent>,
        expected_owner: Option<StampId>,
        source_map: &SourceMap,
        span: SourceSpan,
        symbols: &mut SymbolTable,
    ) -> OlangResult<FieldInfo> {
        let (info, _) =
            self.resolve_field_with_diag(arena, qfield, expected_owner, source_map, span, symbols)?;
        Ok(info)
    }

    /// Resolves a module-qualified record field `mp.raw` with type-directed disambiguation diagnostics.
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `target` - Pair `(module_path, field_name)` to resolve.
    /// * `expected_owner` - Optional expected owning record [`StampId`].
    /// * `loc` - Pair `(source_map, span)` for error reporting.
    /// * `symbols` - [`SymbolTable`] to record module `REF`s.
    ///
    /// # Returns
    /// Pair `(FieldInfo, DisambiguationOutcome)`.
    ///
    /// # Errors
    /// Returns [`OlangError::NameResolution`] if the module path or record field is unbound.
    pub(super) fn resolve_qualified_field_with_diag(
        &mut self,
        arena: &mut TypeArena,
        target: (&ModPath, &str),
        expected_owner: Option<StampId>,
        loc: (&SourceMap, SourceSpan),
        symbols: &mut SymbolTable,
    ) -> OlangResult<(FieldInfo, DisambiguationOutcome)> {
        let (mp, raw) = target;
        let (source_map, span) = loc;
        let (_, sig_id, _) = self.resolve_mod_path(arena, mp, source_map, span, symbols)?;
        let SemSig::Structure(body) = arena.get_sig(sig_id)?.clone() else {
            return Err(name_err(
                source_map,
                span,
                raw,
                "label",
                "expected structure",
            ));
        };
        let candidates = body.lookup_field_candidates(raw);
        if let Some(owner_stamp) = expected_owner {
            if let Some((idx, found)) = candidates
                .iter()
                .enumerate()
                .find(|(_, f)| f.owner_stamp == owner_stamp)
            {
                let outcome = if idx == 0 {
                    DisambiguationOutcome::Direct
                } else {
                    DisambiguationOutcome::Disambiguated
                };
                return Ok((found.clone(), outcome));
            }
            if body.types.values().any(|&st| st == owner_stamp)
                && let Some(decl) = arena.get_type_decl(owner_stamp)
                && let SemTypeKind::Record(fields) = &decl.kind
                && let Some(found) = fields.iter().find(|f| f.name == raw)
            {
                return Ok((found.clone(), DisambiguationOutcome::Disambiguated));
            }
        }
        if let Some(first) = candidates.first() {
            let outcome = if expected_owner.is_none() && candidates.len() > 1 {
                DisambiguationOutcome::Ambiguous
            } else {
                DisambiguationOutcome::Direct
            };
            return Ok((first.clone(), outcome));
        }
        Err(name_err(
            source_map,
            span,
            raw,
            "label",
            "unbound record field",
        ))
    }

    /// Resolves a record field label across candidate stacks with `W40`/`W41`/`W42` disambiguation diagnostics.
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `qfield` - Qualified or unqualified field [`LowerIdent`].
    /// * `expected_owner` - Optional expected owning record [`StampId`].
    /// * `source_map` - [`SourceMap`].
    /// * `span` - Reference [`SourceSpan`].
    /// * `symbols` - [`SymbolTable`].
    ///
    /// # Returns
    /// Pair `(FieldInfo, DisambiguationOutcome)`.
    ///
    /// # Errors
    /// Returns [`OlangError::NameResolution`] if no matching record field exists.
    pub fn resolve_field_with_diag(
        &mut self,
        arena: &mut TypeArena,
        qfield: &QualIdent<LowerIdent>,
        expected_owner: Option<StampId>,
        source_map: &SourceMap,
        span: SourceSpan,
        symbols: &mut SymbolTable,
    ) -> OlangResult<(FieldInfo, DisambiguationOutcome)> {
        let raw = qfield.name.as_str();
        if let Some(mp) = &qfield.module_path {
            return self.resolve_qualified_field_with_diag(
                arena,
                (mp, raw),
                expected_owner,
                (source_map, span),
                symbols,
            );
        }

        let mut lex_candidates: Vec<(FieldInfo, Option<SymbolId>, Option<u32>, usize)> = Vec::new();
        let mut seen_owners = BTreeSet::new();
        for (frame_idx, frame) in self.frames_rev().enumerate() {
            let oid = frame
                .binding_open_ids
                .get(&(Namespace::Label, raw.to_owned()))
                .copied();
            if let Some(stack) = frame.field_candidates.get(raw) {
                for (info, sym_opt) in stack.iter().rev() {
                    if seen_owners.insert(info.owner_stamp) {
                        lex_candidates.push((info.clone(), *sym_opt, oid, frame_idx));
                    }
                }
            }
            if let Some(info) = frame.fields.get(raw)
                && seen_owners.insert(info.owner_stamp)
            {
                lex_candidates.push((info.clone(), None, oid, frame_idx));
            }
        }

        if let Some(owner_stamp) = expected_owner {
            if let Some((idx, (info, sym_opt, oid_opt, _))) = lex_candidates
                .iter()
                .enumerate()
                .find(|(_, (f, _, _, _))| f.owner_stamp == owner_stamp)
            {
                if let Some(oid) = *oid_opt {
                    self.used_open_ids.insert(oid);
                }
                if let Some(sym) = *sym_opt {
                    symbols.record_ref(source_map.resolve_offset(span.start()), sym);
                }
                let outcome = if idx == 0 {
                    DisambiguationOutcome::Direct
                } else {
                    DisambiguationOutcome::Disambiguated
                };
                return Ok((info.clone(), outcome));
            }
            if let Some(decl) = arena.get_type_decl(owner_stamp)
                && let SemTypeKind::Record(fields) = &decl.kind
                && let Some(found) = fields.iter().find(|f| f.name == raw)
            {
                return Ok((found.clone(), DisambiguationOutcome::OutOfScope));
            }
        }

        if let Some((first_info, sym_opt, oid_opt, first_frame_idx)) = lex_candidates.first() {
            if let Some(oid) = *oid_opt {
                self.used_open_ids.insert(oid);
            }
            if let Some(sym) = *sym_opt {
                symbols.record_ref(source_map.resolve_offset(span.start()), sym);
            }
            let same_frame_user_count = lex_candidates
                .iter()
                .filter(|(_, s, o, fidx)| *fidx == *first_frame_idx && (s.is_some() || o.is_some()))
                .count();
            let outcome = if expected_owner.is_none() && same_frame_user_count > 1 {
                DisambiguationOutcome::Ambiguous
            } else {
                DisambiguationOutcome::Direct
            };
            return Ok((first_info.clone(), outcome));
        }

        Err(name_err(
            source_map,
            span,
            raw,
            "label",
            "unbound record field",
        ))
    }

    /// Disambiguates an unannotated multi-field record literal or pattern `{ f1 = ...; f2 = ... }`
    /// by intersecting candidate record [`StampId`]s owning every supplied field label.
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `fields` - Supplied qualified or unqualified record field identifiers.
    /// * `source_map` - [`SourceMap`].
    /// * `span` - Record [`SourceSpan`].
    /// * `symbols` - [`SymbolTable`].
    ///
    /// # Returns
    /// `Ok(Some((owner_stamp, outcome)))` when at least one candidate record owns all `fields`,
    /// or `Ok(None)` when `fields` is empty or no common owner exists.
    ///
    /// # Errors
    /// Returns [`OlangError`] if a qualifying module path on any field is unbound.
    pub fn disambiguate_record_fields(
        &mut self,
        arena: &mut TypeArena,
        fields: &[&QualIdent<LowerIdent>],
        source_map: &SourceMap,
        span: SourceSpan,
        symbols: &mut SymbolTable,
    ) -> OlangResult<Option<(StampId, DisambiguationOutcome)>> {
        let Some(&first_qf) = fields.first() else {
            return Ok(None);
        };
        let all_label_names: BTreeSet<&str> = fields.iter().map(|qf| qf.name.as_str()).collect();
        let first_candidates =
            self.collect_field_owner_candidates(arena, first_qf, source_map, span, symbols)?;
        let Some(&top_first_owner) = first_candidates.first() else {
            return Ok(None);
        };

        let mut per_field_sets: Vec<BTreeSet<StampId>> = Vec::with_capacity(fields.len());
        for &qf in fields {
            let cands =
                self.collect_field_owner_candidates(arena, qf, source_map, span, symbols)?;
            per_field_sets.push(cands.into_iter().collect());
        }

        let mut matching_owners = Vec::new();
        for &cand_stamp in &first_candidates {
            let visible_for_all = per_field_sets.iter().all(|set| set.contains(&cand_stamp));
            if !visible_for_all {
                continue;
            }
            let owns_all = arena.get_type_decl(cand_stamp).is_some_and(|decl| {
                if let SemTypeKind::Record(rfields) = &decl.kind {
                    all_label_names
                        .iter()
                        .all(|req| rfields.iter().any(|rf| rf.name == *req))
                } else {
                    false
                }
            });
            if owns_all {
                matching_owners.push(cand_stamp);
            }
        }

        let Some(&winner) = matching_owners.first() else {
            return Ok(None);
        };
        let outcome = if matching_owners.len() > 1 {
            // Multiple candidate records in scope own all supplied fields (`W41`).
            // Exclude prelude `ref` (`{ contents }`) if a user record simply shadowed `contents`.
            let non_prelude_count = matching_owners
                .iter()
                .filter(|&&st| st != builtin_stamps::REF)
                .count();
            if non_prelude_count > 1 {
                DisambiguationOutcome::Ambiguous
            } else if winner != top_first_owner {
                DisambiguationOutcome::Disambiguated
            } else {
                DisambiguationOutcome::Direct
            }
        } else if winner != top_first_owner {
            DisambiguationOutcome::Disambiguated
        } else {
            DisambiguationOutcome::Direct
        };
        Ok(Some((winner, outcome)))
    }

    /// Collects ordered (newest-first, deduplicated) owning record [`StampId`] candidates for `qfield`.
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `qfield` - Qualified or unqualified field [`LowerIdent`].
    /// * `source_map` - [`SourceMap`].
    /// * `span` - Reference [`SourceSpan`].
    /// * `symbols` - [`SymbolTable`].
    ///
    /// # Returns
    /// Ordered vector of candidate record [`StampId`]s.
    ///
    /// # Errors
    /// Returns [`OlangError`] if `qfield.module_path` fails resolution.
    pub(super) fn collect_field_owner_candidates(
        &mut self,
        arena: &mut TypeArena,
        qfield: &QualIdent<LowerIdent>,
        source_map: &SourceMap,
        span: SourceSpan,
        symbols: &mut SymbolTable,
    ) -> OlangResult<Vec<StampId>> {
        let raw = qfield.name.as_str();
        let mut out = Vec::new();
        let mut seen = BTreeSet::new();
        if let Some(mp) = &qfield.module_path {
            let (_, sig_id, _) = self.resolve_mod_path(arena, mp, source_map, span, symbols)?;
            if let SemSig::Structure(body) = arena.get_sig(sig_id)? {
                for f in body.lookup_field_candidates(raw) {
                    if seen.insert(f.owner_stamp) {
                        out.push(f.owner_stamp);
                    }
                }
            }
            return Ok(out);
        }
        for frame in self.frames_rev() {
            if let Some(stack) = frame.field_candidates.get(raw) {
                for (f, _) in stack.iter().rev() {
                    if seen.insert(f.owner_stamp) {
                        out.push(f.owner_stamp);
                    }
                }
            }
            if let Some(f) = frame.fields.get(raw)
                && seen.insert(f.owner_stamp)
            {
                out.push(f.owner_stamp);
            }
        }
        Ok(out)
    }

    /// Resolves a module-type path (`S` or `M.S`) to its [`SigId`].
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `qmt` - Qualified [`ModTypeName`].
    /// * `source_map` - [`SourceMap`].
    /// * `span` - Reference [`SourceSpan`].
    /// * `symbols` - [`SymbolTable`].
    ///
    /// # Returns
    /// Resolved [`SigId`].
    ///
    /// # Errors
    /// Returns [`OlangError::NameResolution`] if unbound.
    pub fn resolve_mod_type(
        &mut self,
        arena: &mut TypeArena,
        qmt: &QualIdent<ModTypeName>,
        source_map: &SourceMap,
        span: SourceSpan,
        symbols: &mut SymbolTable,
    ) -> OlangResult<SigId> {
        let key = mod_type_name_str(&qmt.name);
        if let Some(mp) = &qmt.module_path {
            let (_, sig_id, _) = self.resolve_mod_path(arena, mp, source_map, span, symbols)?;
            let SemSig::Structure(body) = arena.get_sig(sig_id)? else {
                return Err(name_err(
                    source_map,
                    span,
                    key,
                    "module-type",
                    "expected structure",
                ));
            };
            return body.mod_types.get(key).copied().ok_or_else(|| {
                name_err(source_map, span, key, "module-type", "unbound module type")
            });
        }
        let mut found_mt: Option<(SigId, Option<SymbolId>, Option<u32>)> = None;
        for frame in self.frames_rev() {
            if let Some(&(sig_id, sym_opt)) = frame.mod_types.get(key) {
                let oid = frame
                    .binding_open_ids
                    .get(&(Namespace::ModuleType, key.to_owned()))
                    .copied();
                found_mt = Some((sig_id, sym_opt, oid));
                break;
            }
        }
        if let Some((sig_id, sym_opt, oid_opt)) = found_mt {
            if let Some(oid) = oid_opt {
                self.used_open_ids.insert(oid);
            }
            if let Some(sym) = sym_opt {
                symbols.record_ref(source_map.resolve_offset(span.start()), sym);
            }
            return Ok(sig_id);
        }
        Err(name_err(
            source_map,
            span,
            key,
            "module-type",
            "unbound module type",
        ))
    }

    /// Resolves a class (`for_class_type == false`) or class-type (`for_class_type == true`) path.
    ///
    /// # Arguments
    /// * `arena` - Mutable [`TypeArena`].
    /// * `qcls` - Qualified class [`LowerIdent`].
    /// * `for_class_type` - Whether to search `ClassTypes` first (falling back to `Classes`).
    /// * `source_map` - [`SourceMap`].
    /// * `span` - Reference [`SourceSpan`].
    /// * `symbols` - [`SymbolTable`].
    ///
    /// # Returns
    /// Cloned [`ClassInfo`].
    ///
    /// # Errors
    /// Returns [`OlangError::NameResolution`] if unbound.
    pub(crate) fn resolve_class(
        &mut self,
        arena: &mut TypeArena,
        qcls: &QualIdent<LowerIdent>,
        for_class_type: bool,
        source_map: &SourceMap,
        span: SourceSpan,
        symbols: &mut SymbolTable,
    ) -> OlangResult<ClassInfo> {
        let raw = qcls.name.as_str();
        if let Some(mp) = &qcls.module_path {
            let (_, sig_id, _) = self.resolve_mod_path(arena, mp, source_map, span, symbols)?;
            let SemSig::Structure(body) = arena.get_sig(sig_id)? else {
                return Err(name_err(
                    source_map,
                    span,
                    raw,
                    "class",
                    "expected structure",
                ));
            };
            let found = if for_class_type {
                body.class_types.get(raw).or_else(|| body.classes.get(raw))
            } else {
                body.classes.get(raw)
            };
            return found
                .cloned()
                .ok_or_else(|| name_err(source_map, span, raw, "class", "unbound class"));
        }
        let mut found_cls: Option<(ClassInfo, Option<SymbolId>, Option<u32>)> = None;
        for frame in self.frames_rev() {
            if for_class_type && let Some((info, sym_opt)) = frame.class_types.get(raw) {
                let oid = frame
                    .binding_open_ids
                    .get(&(Namespace::ClassType, raw.to_owned()))
                    .copied();
                found_cls = Some((info.clone(), *sym_opt, oid));
                break;
            }
            if let Some((info, sym_opt)) = frame.classes.get(raw) {
                let oid = frame
                    .binding_open_ids
                    .get(&(Namespace::Class, raw.to_owned()))
                    .copied();
                found_cls = Some((info.clone(), *sym_opt, oid));
                break;
            }
        }
        if let Some((info, sym_opt, oid_opt)) = found_cls {
            if let Some(oid) = oid_opt {
                self.used_open_ids.insert(oid);
            }
            if let Some(sym) = sym_opt {
                symbols.record_ref(source_map.resolve_offset(span.start()), sym);
            }
            return Ok(info);
        }
        Err(name_err(source_map, span, raw, "class", "unbound class"))
    }
}

/// Converts a [`ValueName`] into its canonical string key (`"x"`, `"+"`, `"mod"`).
///
/// # Arguments
/// * `vname` - [`ValueName`] AST node.
///
/// # Returns
/// Canonical lookup key string.
#[must_use]
pub fn value_name_key(vname: &ValueName) -> String {
    match vname {
        ValueName::Ident(id) => id.as_str().to_owned(),
        ValueName::Operator(op) => op.as_str().to_owned(),
        ValueName::KeywordOp(kw) => kw.as_str().to_owned(),
        ValueName::IndexOperator(idx_op) => idx_op.canonical_name(),
    }
}

/// Borrows the identifier slice of a [`ModTypeName`].
///
/// # Arguments
/// * `name` - [`ModTypeName`].
///
/// # Returns
/// Identifier `&str`.
#[must_use]
pub fn mod_type_name_str(name: &ModTypeName) -> &str {
    match name {
        ModTypeName::Upper(u) => u.as_str(),
        ModTypeName::Lower(l) => l.as_str(),
    }
}

/// Constructs a structured [`OlangError::NameResolution`] from `source_map` and `span`.
///
/// # Arguments
/// * `source_map` - [`SourceMap`] for coordinate resolution.
/// * `span` - Offending [`SourceSpan`].
/// * `symbol` - Unbound identifier string.
/// * `namespace` - Namespace tag.
/// * `reason` - Detailed error explanation.
///
/// # Returns
/// Populated [`OlangError::NameResolution`].
#[must_use]
pub fn name_err(
    source_map: &SourceMap,
    span: SourceSpan,
    symbol: &str,
    namespace: &'static str,
    reason: impl Into<String>,
) -> OlangError {
    let loc = source_map.resolve_offset(span.start());
    OlangError::NameResolution {
        file: loc.file,
        line: loc.line.get(),
        column: loc.column.get(),
        symbol: symbol.to_owned(),
        namespace,
        reason: reason.into(),
    }
}
