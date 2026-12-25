// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Binary `.ocmi` v2 wire serializers and bounds-checked deserializers for types, rows, and bodies.

use super::wire_io::{BinReader, BinWriter};
use super::wire_schema::{
    BinaryClassInfo, BinaryModuleSigBody, BinaryObjMethodEntry, BinaryObjRowState,
    BinaryParamLabel, BinaryPolyRowState, BinaryPolyTagSpec, BinarySemTypeKind,
    BinarySigOrderedItem, BinaryStampEntry, BinaryStampOrigin, BinaryTy, BinaryTypeDeclInfo,
    BinaryTypeScheme, DestructiveAliasMarker, decode_injectivity_tag, decode_mutable_tag,
    decode_prim_ty, decode_private_tag, decode_unboxed_tag, decode_variance_tag,
    encode_mutable_tag, encode_prim_ty, encode_private_tag, encode_unboxed_tag, read_binary_ctor,
    read_binary_field, write_binary_ctor, write_binary_field,
};
use crate::types::DynamicSlot;
use crate::types::ExternalAllocMode;
use crate::types::ExternalDeclMeta;
use crate::types::ImmediateFlag;
use olang_error::OlangResult;
use olang_syntax::ast::ClosedFlag;
use olang_syntax::ast::PolyVariantKind;
use olang_syntax::ast::PresenceFlag;
use olang_syntax::ast::VirtualFlag;

/// Reads a [`BinaryStampEntry`] from `r`.
///
/// # Arguments
/// * `r` - Source [`BinReader`].
///
/// # Returns
/// Decoded [`BinaryStampEntry`].
///
/// # Errors
/// Returns [`olang_error::OlangError::CmiSerialization`] on malformed wire bytes.
pub(super) fn read_binary_stamp_entry(r: &mut BinReader<'_>) -> OlangResult<BinaryStampEntry> {
    let origin = match r.read_u8("stamp.origin")? {
        0 => BinaryStampOrigin::Builtin(r.read_u32("stamp.builtin")?),
        1 => BinaryStampOrigin::Local,
        2 => {
            let n = r.read_count("stamp.ext_type_path")?;
            let mut module_path = Vec::with_capacity(n);
            for _ in 0..n {
                module_path.push(r.read_str("stamp.mod_seg")?);
            }
            let type_name = r.read_str("stamp.ext_type_name")?;
            BinaryStampOrigin::ExternalType {
                module_path,
                type_name,
            }
        }
        3 => {
            let n = r.read_count("stamp.ext_mod_path")?;
            let mut module_path = Vec::with_capacity(n);
            for _ in 0..n {
                module_path.push(r.read_str("stamp.mod_seg")?);
            }
            BinaryStampOrigin::ExternalModule { module_path }
        }
        4 => {
            let n = r.read_count("stamp.ext_cls_path")?;
            let mut module_path = Vec::with_capacity(n);
            for _ in 0..n {
                module_path.push(r.read_str("stamp.mod_seg")?);
            }
            let name = r.read_str("stamp.ext_cls_name")?;
            let kind_tag = r.read_u8("stamp.ext_cls_kind")?;
            BinaryStampOrigin::ExternalClass {
                module_path,
                name,
                kind_tag,
            }
        }
        other => return Err(r.err(format!("invalid stamp origin tag {other}"))),
    };
    let type_decl = match r.read_u8("stamp.has_decl")? {
        0 => None,
        1 => Some(read_binary_type_decl(r)?),
        other => return Err(r.err(format!("invalid stamp.has_decl tag {other}"))),
    };
    let immediate_flag = match r.read_u8("stamp.immediate")? {
        0 => ImmediateFlag::Standard,
        1 => ImmediateFlag::Immediate,
        2 => ImmediateFlag::Immediate64,
        other => return Err(r.err(format!("invalid immediate_flag tag {other}"))),
    };
    let c_count = r.read_count("stamp.constraints")?;
    let mut type_param_constraints = Vec::with_capacity(c_count);
    for _ in 0..c_count {
        type_param_constraints.push((r.read_u32("constraint.idx")?, r.read_u32("constraint.ty")?));
    }
    let class_variances = match r.read_u8("stamp.has_cls_var")? {
        0 => None,
        1 => {
            let n = r.read_count("stamp.cls_variances")?;
            let mut vs = Vec::with_capacity(n);
            for _ in 0..n {
                vs.push(decode_variance_tag(r)?);
            }
            Some(vs)
        }
        other => return Err(r.err(format!("invalid has_cls_var tag {other}"))),
    };
    let destructive_alias = match r.read_u8("stamp.destructive")? {
        0 => DestructiveAliasMarker::Normal,
        1 => DestructiveAliasMarker::DestructiveAlias,
        other => return Err(r.err(format!("invalid destructive_alias tag {other}"))),
    };
    let local_stamp_level = r.read_opt_u32("stamp.local_level")?;
    Ok(BinaryStampEntry {
        origin,
        type_decl,
        immediate_flag,
        type_param_constraints,
        class_variances,
        destructive_alias,
        local_stamp_level,
    })
}

/// Reads a [`BinaryTypeDeclInfo`] from `r`.
///
/// # Arguments
/// * `r` - Source [`BinReader`].
///
/// # Returns
/// Decoded [`BinaryTypeDeclInfo`].
///
/// # Errors
/// Returns [`olang_error::OlangError::CmiSerialization`] on malformed wire bytes.
pub(super) fn read_binary_type_decl(r: &mut BinReader<'_>) -> OlangResult<BinaryTypeDeclInfo> {
    let display_name = r.read_str("td.display_name")?;
    let pv_count = r.read_count("td.param_vars")?;
    let mut param_vars = Vec::with_capacity(pv_count);
    for _ in 0..pv_count {
        param_vars.push(r.read_u32("td.pvar")?);
    }
    let v_count = r.read_count("td.variances")?;
    let mut variances = Vec::with_capacity(v_count);
    for _ in 0..v_count {
        variances.push(decode_variance_tag(r)?);
    }
    let inj_count = r.read_count("td.injectivities")?;
    let mut injectivities = Vec::with_capacity(inj_count);
    for _ in 0..inj_count {
        injectivities.push(decode_injectivity_tag(r)?);
    }
    let manifest = r.read_opt_u32("td.manifest")?;
    let kind = match r.read_u8("td.kind")? {
        0 => BinarySemTypeKind::Abstract,
        1 => BinarySemTypeKind::Alias(r.read_u32("td.alias")?),
        2 => {
            let n = r.read_count("td.ctors")?;
            let mut cs = Vec::with_capacity(n);
            for _ in 0..n {
                cs.push(read_binary_ctor(r)?);
            }
            BinarySemTypeKind::Variant(cs)
        }
        3 => {
            let n = r.read_count("td.fields")?;
            let mut fs = Vec::with_capacity(n);
            for _ in 0..n {
                fs.push(read_binary_field(r)?);
            }
            BinarySemTypeKind::Record(fs)
        }
        4 => BinarySemTypeKind::Open,
        5 => BinarySemTypeKind::External(r.read_str("td.external_tag")?),
        other => return Err(r.err(format!("invalid SemTypeKind tag {other}"))),
    };
    let private_flag = decode_private_tag(r)?;
    let unboxed = decode_unboxed_tag(r)?;
    let local_scope_depth = r.read_opt_u32("td.local_scope_depth")?;
    Ok(BinaryTypeDeclInfo {
        display_name,
        param_vars,
        variances,
        injectivities,
        manifest,
        kind,
        private_flag,
        unboxed,
        local_scope_depth,
    })
}

/// Writes a [`BinaryTypeScheme`] into `w`.
///
/// # Arguments
/// * `w` - Destination [`BinWriter`].
/// * `scheme` - [`BinaryTypeScheme`].
pub(super) fn write_binary_scheme(w: &mut BinWriter, scheme: &BinaryTypeScheme) {
    w.put_len(scheme.vars.len());
    for &v in &scheme.vars {
        w.put_u32(v);
    }
    w.put_u32(scheme.body_ty_idx);
}

/// Reads a [`BinaryTypeScheme`] from `r`.
///
/// # Arguments
/// * `r` - Source [`BinReader`].
///
/// # Returns
/// Decoded [`BinaryTypeScheme`].
///
/// # Errors
/// Returns [`olang_error::OlangError::CmiSerialization`] on malformed wire bytes.
pub(super) fn read_binary_scheme(r: &mut BinReader<'_>) -> OlangResult<BinaryTypeScheme> {
    let n = r.read_count("scheme.vars")?;
    let mut vars = Vec::with_capacity(n);
    for _ in 0..n {
        vars.push(r.read_u32("scheme.var")?);
    }
    let body_ty_idx = r.read_u32("scheme.body")?;
    Ok(BinaryTypeScheme { vars, body_ty_idx })
}

/// Writes a [`BinaryTy`] into `w`.
///
/// # Arguments
/// * `w` - Destination [`BinWriter`].
/// * `ty` - [`BinaryTy`] node.
pub(super) fn write_binary_ty(w: &mut BinWriter, ty: &BinaryTy) {
    match ty {
        BinaryTy::Var(v) => {
            w.put_u8(0);
            w.put_u32(*v);
        }
        BinaryTy::Prim(p) => {
            w.put_u8(1);
            w.put_u8(encode_prim_ty(*p));
        }
        BinaryTy::Tuple(items) => {
            w.put_u8(2);
            w.put_len(items.len());
            for (lbl, t) in items {
                w.put_opt_str(lbl.as_deref());
                w.put_u32(*t);
            }
        }
        BinaryTy::Arrow {
            label,
            domain,
            codomain,
        } => write_binary_arrow_ty(w, label, *domain, *codomain),
        BinaryTy::ModArrow {
            param_name,
            param_stamp_idx,
            sig_idx,
            codomain,
        } => {
            w.put_u8(4);
            w.put_opt_str(param_name.as_deref());
            w.put_u32(*param_stamp_idx);
            w.put_u32(*sig_idx);
            w.put_u32(*codomain);
        }
        BinaryTy::Constr {
            stamp_idx,
            display_name,
            args,
        } => {
            w.put_u8(5);
            w.put_u32(*stamp_idx);
            w.put_str(display_name);
            w.put_len(args.len());
            for &a in args {
                w.put_u32(a);
            }
        }
        BinaryTy::Skolem(sk) => {
            w.put_u8(6);
            w.put_u32(*sk);
        }
        BinaryTy::Poly(scheme) => {
            w.put_u8(7);
            write_binary_scheme(w, scheme);
        }
        BinaryTy::PolyVariant(pr) => {
            w.put_u8(8);
            w.put_u32(*pr);
        }
        BinaryTy::Object(or) => {
            w.put_u8(9);
            w.put_u32(*or);
        }
        BinaryTy::Package {
            sig_name,
            sig_idx,
            constraints,
        } => {
            w.put_u8(10);
            w.put_str(sig_name);
            w.put_u32(*sig_idx);
            w.put_len(constraints.len());
            for (cname, cty) in constraints {
                w.put_str(cname);
                w.put_u32(*cty);
            }
        }
    }
}

/// Writes a [`BinaryTy::Arrow`] node into `w`.
///
/// # Arguments
/// * `w` - Destination [`BinWriter`].
/// * `label` - Serialized [`BinaryParamLabel`].
/// * `domain` - Domain type table index.
/// * `codomain` - Codomain type table index.
pub(super) fn write_binary_arrow_ty(
    w: &mut BinWriter,
    label: &BinaryParamLabel,
    domain: u32,
    codomain: u32,
) {
    w.put_u8(3);
    match label {
        BinaryParamLabel::Nolabel => w.put_u8(0),
        BinaryParamLabel::Labeled(s) => {
            w.put_u8(1);
            w.put_str(s);
        }
        BinaryParamLabel::Optional(s) => {
            w.put_u8(2);
            w.put_str(s);
        }
    }
    w.put_u32(domain);
    w.put_u32(codomain);
}

/// Reads a [`BinaryTy`] from `r`.
///
/// # Arguments
/// * `r` - Source [`BinReader`].
///
/// # Returns
/// Decoded [`BinaryTy`].
///
/// # Errors
/// Returns [`olang_error::OlangError::CmiSerialization`] on malformed wire bytes.
pub(super) fn read_binary_ty(r: &mut BinReader<'_>) -> OlangResult<BinaryTy> {
    match r.read_u8("ty.tag")? {
        0 => Ok(BinaryTy::Var(r.read_u32("ty.var")?)),
        1 => Ok(BinaryTy::Prim(decode_prim_ty(r)?)),
        2 => {
            let n = r.read_count("ty.tuple")?;
            let mut items = Vec::with_capacity(n);
            for _ in 0..n {
                items.push((
                    r.read_opt_str("ty.tuple_lbl")?,
                    r.read_u32("ty.tuple_elem")?,
                ));
            }
            Ok(BinaryTy::Tuple(items))
        }
        3 => {
            let label = match r.read_u8("ty.arrow_lbl")? {
                0 => BinaryParamLabel::Nolabel,
                1 => BinaryParamLabel::Labeled(r.read_str("ty.lbl")?),
                2 => BinaryParamLabel::Optional(r.read_str("ty.opt_lbl")?),
                other => return Err(r.err(format!("invalid arrow label tag {other}"))),
            };
            let domain = r.read_u32("ty.domain")?;
            let codomain = r.read_u32("ty.codomain")?;
            Ok(BinaryTy::Arrow {
                label,
                domain,
                codomain,
            })
        }
        4 => Ok(BinaryTy::ModArrow {
            param_name: r.read_opt_str("ty.mod_arrow_name")?,
            param_stamp_idx: r.read_u32("ty.mod_arrow_stamp")?,
            sig_idx: r.read_u32("ty.mod_arrow_sig")?,
            codomain: r.read_u32("ty.mod_arrow_cod")?,
        }),
        5 => {
            let stamp_idx = r.read_u32("ty.constr_stamp")?;
            let display_name = r.read_str("ty.constr_name")?;
            let n = r.read_count("ty.constr_args")?;
            let mut args = Vec::with_capacity(n);
            for _ in 0..n {
                args.push(r.read_u32("ty.constr_arg")?);
            }
            Ok(BinaryTy::Constr {
                stamp_idx,
                display_name,
                args,
            })
        }
        6 => Ok(BinaryTy::Skolem(r.read_u32("ty.skolem")?)),
        7 => Ok(BinaryTy::Poly(read_binary_scheme(r)?)),
        8 => Ok(BinaryTy::PolyVariant(r.read_u32("ty.poly_row")?)),
        9 => Ok(BinaryTy::Object(r.read_u32("ty.obj_row")?)),
        10 => {
            let sig_name = r.read_str("ty.pkg_name")?;
            let sig_idx = r.read_u32("ty.pkg_sig")?;
            let n = r.read_count("ty.pkg_constraints")?;
            let mut constraints = Vec::with_capacity(n);
            for _ in 0..n {
                constraints.push((r.read_str("ty.pkg_cname")?, r.read_u32("ty.pkg_cty")?));
            }
            Ok(BinaryTy::Package {
                sig_name,
                sig_idx,
                constraints,
            })
        }
        other => Err(r.err(format!("invalid BinaryTy tag {other}"))),
    }
}

/// Writes a [`BinaryPolyRowState`] into `w`.
///
/// # Arguments
/// * `w` - Destination [`BinWriter`].
/// * `row` - [`BinaryPolyRowState`].
pub(super) fn write_binary_poly_row(w: &mut BinWriter, row: &BinaryPolyRowState) {
    w.put_u8(match row.kind {
        PolyVariantKind::Exact => 0,
        PolyVariantKind::Open => 1,
        PolyVariantKind::Closed => 2,
    });
    w.put_len(row.tags.len());
    for (tname, spec) in &row.tags {
        w.put_str(tname);
        match spec {
            BinaryPolyTagSpec::Nullary => w.put_u8(0),
            BinaryPolyTagSpec::Single(p) => {
                w.put_u8(1);
                w.put_u32(*p);
            }
            BinaryPolyTagSpec::Conjunctive {
                empty_present,
                payloads,
            } => {
                w.put_u8(2);
                w.put_u8(match empty_present {
                    PresenceFlag::Absent => 0,
                    PresenceFlag::Present => 1,
                });
                w.put_len(payloads.len());
                for &p in payloads {
                    w.put_u32(p);
                }
            }
        }
    }
    w.put_len(row.gt_tags.len());
    for gt in &row.gt_tags {
        w.put_str(gt);
    }
    w.put_opt_u32(row.row_tail);
    w.put_opt_u32(row.link);
    w.put_u32(row.level);
}

/// Reads a [`BinaryPolyRowState`] from `r`.
///
/// # Arguments
/// * `r` - Source [`BinReader`].
///
/// # Returns
/// Decoded [`BinaryPolyRowState`].
///
/// # Errors
/// Returns [`olang_error::OlangError::CmiSerialization`] on malformed wire bytes.
pub(super) fn read_binary_poly_row(r: &mut BinReader<'_>) -> OlangResult<BinaryPolyRowState> {
    let kind = match r.read_u8("prow.kind")? {
        0 => PolyVariantKind::Exact,
        1 => PolyVariantKind::Open,
        2 => PolyVariantKind::Closed,
        other => return Err(r.err(format!("invalid PolyVariantKind tag {other}"))),
    };
    let t_count = r.read_count("prow.tags")?;
    let mut tags = Vec::with_capacity(t_count);
    for _ in 0..t_count {
        let tname = r.read_str("prow.tag_name")?;
        let spec = match r.read_u8("prow.tag_spec")? {
            0 => BinaryPolyTagSpec::Nullary,
            1 => BinaryPolyTagSpec::Single(r.read_u32("prow.single_ty")?),
            2 => {
                let empty_present = match r.read_u8("prow.presence")? {
                    0 => PresenceFlag::Absent,
                    1 => PresenceFlag::Present,
                    other => return Err(r.err(format!("invalid PresenceFlag tag {other}"))),
                };
                let pn = r.read_count("prow.conj_payloads")?;
                let mut payloads = Vec::with_capacity(pn);
                for _ in 0..pn {
                    payloads.push(r.read_u32("prow.conj_ty")?);
                }
                BinaryPolyTagSpec::Conjunctive {
                    empty_present,
                    payloads,
                }
            }
            other => return Err(r.err(format!("invalid PolyTagSpec tag {other}"))),
        };
        tags.push((tname, spec));
    }
    let gt_count = r.read_count("prow.gt_tags")?;
    let mut gt_tags = Vec::with_capacity(gt_count);
    for _ in 0..gt_count {
        gt_tags.push(r.read_str("prow.gt_tag")?);
    }
    let row_tail = r.read_opt_u32("prow.row_tail")?;
    let link = r.read_opt_u32("prow.link")?;
    let level = r.read_u32("prow.level")?;
    Ok(BinaryPolyRowState {
        kind,
        tags,
        gt_tags,
        row_tail,
        link,
        level,
    })
}

/// Writes a [`BinaryObjRowState`] into `w`.
///
/// # Arguments
/// * `w` - Destination [`BinWriter`].
/// * `row` - [`BinaryObjRowState`].
pub(super) fn write_binary_obj_row(w: &mut BinWriter, row: &BinaryObjRowState) {
    w.put_len(row.methods.len());
    for (mname, entry) in &row.methods {
        w.put_str(mname);
        w.put_u32(entry.ty_idx);
        w.put_u8(encode_private_tag(entry.visibility));
    }
    w.put_u8(match row.open_flag {
        ClosedFlag::Closed => 0,
        ClosedFlag::Open => 1,
    });
    w.put_opt_u32(row.row_tail);
    w.put_opt_u32(row.link);
    w.put_u32(row.level);
}

/// Reads a [`BinaryObjRowState`] from `r`.
///
/// # Arguments
/// * `r` - Source [`BinReader`].
///
/// # Returns
/// Decoded [`BinaryObjRowState`].
///
/// # Errors
/// Returns [`olang_error::OlangError::CmiSerialization`] on malformed wire bytes.
pub(super) fn read_binary_obj_row(r: &mut BinReader<'_>) -> OlangResult<BinaryObjRowState> {
    let m_count = r.read_count("orow.methods")?;
    let mut methods = Vec::with_capacity(m_count);
    for _ in 0..m_count {
        let mname = r.read_str("orow.mname")?;
        let ty_idx = r.read_u32("orow.ty")?;
        let visibility = decode_private_tag(r)?;
        methods.push((mname, BinaryObjMethodEntry { ty_idx, visibility }));
    }
    let open_flag = match r.read_u8("orow.open_flag")? {
        0 => ClosedFlag::Closed,
        1 => ClosedFlag::Open,
        other => return Err(r.err(format!("invalid ClosedFlag tag {other}"))),
    };
    let row_tail = r.read_opt_u32("orow.row_tail")?;
    let link = r.read_opt_u32("orow.link")?;
    let level = r.read_u32("orow.level")?;
    Ok(BinaryObjRowState {
        methods,
        open_flag,
        row_tail,
        link,
        level,
    })
}

/// Writes a [`BinaryClassInfo`] into `w`.
///
/// # Arguments
/// * `w` - Destination [`BinWriter`].
/// * `cls` - [`BinaryClassInfo`].
pub(super) fn write_binary_class(w: &mut BinWriter, cls: &BinaryClassInfo) {
    w.put_u32(cls.stamp_idx);
    w.put_str(&cls.name);
    w.put_len(cls.type_params.len());
    for &tp in &cls.type_params {
        w.put_u32(tp);
    }
    w.put_u8(match cls.virtual_flag {
        VirtualFlag::Concrete => 0,
        VirtualFlag::Virtual => 1,
    });
    w.put_u32(cls.constructor_ty_idx);
    w.put_len(cls.public_methods.len());
    for (m, t) in &cls.public_methods {
        w.put_str(m);
        w.put_u32(*t);
    }
    w.put_len(cls.private_methods.len());
    for (m, t) in &cls.private_methods {
        w.put_str(m);
        w.put_u32(*t);
    }
    w.put_len(cls.virtual_members.len());
    for vm in &cls.virtual_members {
        w.put_str(vm);
    }
    w.put_len(cls.inst_vars.len());
    for (iv, t, mf) in &cls.inst_vars {
        w.put_str(iv);
        w.put_u32(*t);
        w.put_u8(encode_mutable_tag(*mf));
    }
}

/// Reads a [`BinaryClassInfo`] from `r`.
///
/// # Arguments
/// * `r` - Source [`BinReader`].
///
/// # Returns
/// Decoded [`BinaryClassInfo`].
///
/// # Errors
/// Returns [`olang_error::OlangError::CmiSerialization`] on malformed wire bytes.
pub(super) fn read_binary_class(r: &mut BinReader<'_>) -> OlangResult<BinaryClassInfo> {
    let stamp_idx = r.read_u32("cls.stamp")?;
    let name = r.read_str("cls.name")?;
    let tp_n = r.read_count("cls.tparams")?;
    let mut type_params = Vec::with_capacity(tp_n);
    for _ in 0..tp_n {
        type_params.push(r.read_u32("cls.tparam")?);
    }
    let virtual_flag = match r.read_u8("cls.virtual")? {
        0 => VirtualFlag::Concrete,
        1 => VirtualFlag::Virtual,
        other => return Err(r.err(format!("invalid VirtualFlag tag {other}"))),
    };
    let constructor_ty_idx = r.read_u32("cls.ctor_ty")?;
    let pub_n = r.read_count("cls.pub_methods")?;
    let mut public_methods = Vec::with_capacity(pub_n);
    for _ in 0..pub_n {
        public_methods.push((r.read_str("cls.pub_m")?, r.read_u32("cls.pub_ty")?));
    }
    let priv_n = r.read_count("cls.priv_methods")?;
    let mut private_methods = Vec::with_capacity(priv_n);
    for _ in 0..priv_n {
        private_methods.push((r.read_str("cls.priv_m")?, r.read_u32("cls.priv_ty")?));
    }
    let vm_n = r.read_count("cls.virt_members")?;
    let mut virtual_members = Vec::with_capacity(vm_n);
    for _ in 0..vm_n {
        virtual_members.push(r.read_str("cls.vm")?);
    }
    let iv_n = r.read_count("cls.inst_vars")?;
    let mut inst_vars = Vec::with_capacity(iv_n);
    for _ in 0..iv_n {
        inst_vars.push((
            r.read_str("cls.iv_name")?,
            r.read_u32("cls.iv_ty")?,
            decode_mutable_tag(r)?,
        ));
    }
    Ok(BinaryClassInfo {
        stamp_idx,
        name,
        type_params,
        virtual_flag,
        constructor_ty_idx,
        public_methods,
        private_methods,
        virtual_members,
        inst_vars,
    })
}

/// Writes a [`BinaryModuleSigBody`] into `w`.
///
/// # Arguments
/// * `w` - Destination [`BinWriter`].
/// * `b` - [`BinaryModuleSigBody`].
pub(super) fn write_binary_sig_body(w: &mut BinWriter, b: &BinaryModuleSigBody) {
    w.put_len(b.values.len());
    for (k, sch) in &b.values {
        w.put_str(k);
        write_binary_scheme(w, sch);
    }
    w.put_len(b.types.len());
    for (k, st) in &b.types {
        w.put_str(k);
        w.put_u32(*st);
    }
    w.put_len(b.ctors.len());
    for (k, c) in &b.ctors {
        w.put_str(k);
        write_binary_ctor(w, c);
    }
    w.put_len(b.fields.len());
    for (k, f) in &b.fields {
        w.put_str(k);
        write_binary_field(w, f);
    }
    w.put_len(b.modules.len());
    for (k, st, sg) in &b.modules {
        w.put_str(k);
        w.put_u32(*st);
        w.put_u32(*sg);
    }
    w.put_len(b.mod_types.len());
    for (k, sg) in &b.mod_types {
        w.put_str(k);
        w.put_u32(*sg);
    }
    w.put_len(b.classes.len());
    for (k, c) in &b.classes {
        w.put_str(k);
        write_binary_class(w, c);
    }
    w.put_len(b.class_types.len());
    for (k, ct) in &b.class_types {
        w.put_str(k);
        write_binary_class(w, ct);
    }
    write_binary_sig_body_extras(w, b);
}

/// Writes the secondary metadata tables of [`BinaryModuleSigBody`] into `w`.
///
/// # Arguments
/// * `w` - Destination [`BinWriter`].
/// * `b` - [`BinaryModuleSigBody`].
pub(super) fn write_binary_sig_body_extras(w: &mut BinWriter, b: &BinaryModuleSigBody) {
    w.put_len(b.ordered_items.len());
    for item in &b.ordered_items {
        match item {
            BinarySigOrderedItem::Type(n, st) => {
                w.put_u8(0);
                w.put_str(n);
                w.put_u32(*st);
            }
            BinarySigOrderedItem::Value(n) => {
                w.put_u8(1);
                w.put_str(n);
            }
            BinarySigOrderedItem::Exception(n) => {
                w.put_u8(2);
                w.put_str(n);
            }
            BinarySigOrderedItem::Module(n) => {
                w.put_u8(3);
                w.put_str(n);
            }
            BinarySigOrderedItem::ModuleType(n, sid) => {
                w.put_u8(4);
                w.put_str(n);
                w.put_opt_u32(*sid);
            }
            BinarySigOrderedItem::Class(n) => {
                w.put_u8(5);
                w.put_str(n);
            }
            BinarySigOrderedItem::ClassType(n) => {
                w.put_u8(6);
                w.put_str(n);
            }
            BinarySigOrderedItem::ModuleAlias(n, target) => {
                w.put_u8(7);
                w.put_str(n);
                w.put_str(target);
            }
        }
    }
    w.put_len(b.dynamic_slots.len());
    for slot in &b.dynamic_slots {
        match slot {
            DynamicSlot::Value(n) => {
                w.put_u8(0);
                w.put_str(n);
            }
            DynamicSlot::Exception(n) => {
                w.put_u8(1);
                w.put_str(n);
            }
            DynamicSlot::Module(n) => {
                w.put_u8(2);
                w.put_str(n);
            }
            DynamicSlot::Class(n) => {
                w.put_u8(3);
                w.put_str(n);
            }
        }
    }
    w.put_len(b.item_spans.len());
    for (ns, name, sb, eb) in &b.item_spans {
        w.put_u8(*ns);
        w.put_str(name);
        w.put_u64(*sb);
        w.put_u64(*eb);
    }
    write_binary_sig_body_candidates_and_attrs(w, b);
}

/// Writes candidate stacks, `ext_ctors`, `external_decls`, `item_alerts`, and `item_docs` into `w`.
///
/// # Arguments
/// * `w` - Destination [`BinWriter`].
/// * `b` - [`BinaryModuleSigBody`].
pub(super) fn write_binary_sig_body_candidates_and_attrs(
    w: &mut BinWriter,
    b: &BinaryModuleSigBody,
) {
    w.put_len(b.ctor_candidates.len());
    for (k, stack) in &b.ctor_candidates {
        w.put_str(k);
        w.put_len(stack.len());
        for c in stack {
            write_binary_ctor(w, c);
        }
    }
    w.put_len(b.field_candidates.len());
    for (k, stack) in &b.field_candidates {
        w.put_str(k);
        w.put_len(stack.len());
        for f in stack {
            write_binary_field(w, f);
        }
    }
    w.put_len(b.ext_ctors.len());
    for ec in &b.ext_ctors {
        write_binary_ctor(w, ec);
    }
    w.put_len(b.external_decls.len());
    for (k, meta) in &b.external_decls {
        w.put_str(k);
        w.put_len(meta.prim_names.len());
        for pn in &meta.prim_names {
            w.put_str(pn);
        }
        w.put_u8(match meta.alloc_mode {
            ExternalAllocMode::MayAllocate => 0,
            ExternalAllocMode::Noalloc => 1,
        });
        w.put_u8(encode_unboxed_tag(meta.unboxed_return));
        w.put_len(meta.unboxed_args.len());
        for &ua in &meta.unboxed_args {
            w.put_u8(encode_unboxed_tag(ua));
        }
    }
    w.put_len(b.item_alerts.len());
    for (ns, name, alerts) in &b.item_alerts {
        w.put_u8(*ns);
        w.put_str(name);
        w.put_len(alerts.len());
        for (an, am) in alerts {
            w.put_str(an);
            w.put_str(am);
        }
    }
    w.put_len(b.item_docs.len());
    for (ns, name, doc) in &b.item_docs {
        w.put_u8(*ns);
        w.put_str(name);
        w.put_str(doc);
    }
}

/// Reads a [`BinaryModuleSigBody`] from `r`.
///
/// # Arguments
/// * `r` - Source [`BinReader`].
///
/// # Returns
/// Decoded [`BinaryModuleSigBody`].
///
/// # Errors
/// Returns [`olang_error::OlangError::CmiSerialization`] on malformed wire bytes.
pub(super) fn read_binary_sig_body(r: &mut BinReader<'_>) -> OlangResult<BinaryModuleSigBody> {
    let val_n = r.read_count("body.values")?;
    let mut values = Vec::with_capacity(val_n);
    for _ in 0..val_n {
        values.push((r.read_str("body.val_k")?, read_binary_scheme(r)?));
    }
    let ty_n = r.read_count("body.types")?;
    let mut types = Vec::with_capacity(ty_n);
    for _ in 0..ty_n {
        types.push((r.read_str("body.ty_k")?, r.read_u32("body.ty_st")?));
    }
    let ctor_n = r.read_count("body.ctors")?;
    let mut ctors = Vec::with_capacity(ctor_n);
    for _ in 0..ctor_n {
        ctors.push((r.read_str("body.ctor_k")?, read_binary_ctor(r)?));
    }
    let fld_n = r.read_count("body.fields")?;
    let mut fields = Vec::with_capacity(fld_n);
    for _ in 0..fld_n {
        fields.push((r.read_str("body.fld_k")?, read_binary_field(r)?));
    }
    let mod_n = r.read_count("body.modules")?;
    let mut modules = Vec::with_capacity(mod_n);
    for _ in 0..mod_n {
        modules.push((
            r.read_str("body.mod_k")?,
            r.read_u32("body.mod_st")?,
            r.read_u32("body.mod_sg")?,
        ));
    }
    let mt_n = r.read_count("body.mod_types")?;
    let mut mod_types = Vec::with_capacity(mt_n);
    for _ in 0..mt_n {
        mod_types.push((r.read_str("body.mt_k")?, r.read_u32("body.mt_sg")?));
    }
    let cls_n = r.read_count("body.classes")?;
    let mut classes = Vec::with_capacity(cls_n);
    for _ in 0..cls_n {
        classes.push((r.read_str("body.cls_k")?, read_binary_class(r)?));
    }
    let ct_n = r.read_count("body.class_types")?;
    let mut class_types = Vec::with_capacity(ct_n);
    for _ in 0..ct_n {
        class_types.push((r.read_str("body.ct_k")?, read_binary_class(r)?));
    }
    let mut body = BinaryModuleSigBody {
        values,
        types,
        ctors,
        fields,
        modules,
        mod_types,
        classes,
        class_types,
        ..BinaryModuleSigBody::default()
    };
    read_binary_sig_body_extras(r, &mut body)?;
    Ok(body)
}

/// Reads secondary metadata tables of [`BinaryModuleSigBody`] from `r`.
///
/// # Arguments
/// * `r` - Source [`BinReader`].
/// * `body` - Partially populated [`BinaryModuleSigBody`].
///
/// # Errors
/// Returns [`olang_error::OlangError::CmiSerialization`] on malformed wire bytes.
pub(super) fn read_binary_sig_body_extras(
    r: &mut BinReader<'_>,
    body: &mut BinaryModuleSigBody,
) -> OlangResult<()> {
    let ord_n = r.read_count("body.ordered_items")?;
    let mut ordered_items = Vec::with_capacity(ord_n);
    for _ in 0..ord_n {
        let item = match r.read_u8("body.ord_tag")? {
            0 => BinarySigOrderedItem::Type(r.read_str("ord.ty")?, r.read_u32("ord.st")?),
            1 => BinarySigOrderedItem::Value(r.read_str("ord.val")?),
            2 => BinarySigOrderedItem::Exception(r.read_str("ord.exn")?),
            3 => BinarySigOrderedItem::Module(r.read_str("ord.mod")?),
            4 => BinarySigOrderedItem::ModuleType(
                r.read_str("ord.mt")?,
                r.read_opt_u32("ord.mt_sid")?,
            ),
            5 => BinarySigOrderedItem::Class(r.read_str("ord.cls")?),
            6 => BinarySigOrderedItem::ClassType(r.read_str("ord.ct")?),
            7 => BinarySigOrderedItem::ModuleAlias(
                r.read_str("ord.ma_name")?,
                r.read_str("ord.ma_target")?,
            ),
            other => return Err(r.err(format!("invalid ordered_item tag {other}"))),
        };
        ordered_items.push(item);
    }
    let dyn_n = r.read_count("body.dynamic_slots")?;
    let mut dynamic_slots = Vec::with_capacity(dyn_n);
    for _ in 0..dyn_n {
        let slot = match r.read_u8("body.dyn_tag")? {
            0 => DynamicSlot::Value(r.read_str("dyn.val")?),
            1 => DynamicSlot::Exception(r.read_str("dyn.exn")?),
            2 => DynamicSlot::Module(r.read_str("dyn.mod")?),
            3 => DynamicSlot::Class(r.read_str("dyn.cls")?),
            other => return Err(r.err(format!("invalid DynamicSlot tag {other}"))),
        };
        dynamic_slots.push(slot);
    }
    let sp_n = r.read_count("body.item_spans")?;
    let mut item_spans = Vec::with_capacity(sp_n);
    for _ in 0..sp_n {
        item_spans.push((
            r.read_u8("sp.ns")?,
            r.read_str("sp.name")?,
            r.read_u64("sp.start")?,
            r.read_u64("sp.end")?,
        ));
    }
    body.ordered_items = ordered_items;
    body.dynamic_slots = dynamic_slots;
    body.item_spans = item_spans;
    read_binary_sig_body_candidates_and_attrs(r, body)
}

/// Reads candidate stacks, `ext_ctors`, `external_decls`, `item_alerts`, and `item_docs` from `r`.
///
/// # Arguments
/// * `r` - Source [`BinReader`].
/// * `body` - Mutable [`BinaryModuleSigBody`].
///
/// # Errors
/// Returns [`olang_error::OlangError::CmiSerialization`] on malformed wire bytes.
pub(super) fn read_binary_sig_body_candidates_and_attrs(
    r: &mut BinReader<'_>,
    body: &mut BinaryModuleSigBody,
) -> OlangResult<()> {
    let cc_n = r.read_count("body.ctor_candidates")?;
    let mut ctor_candidates = Vec::with_capacity(cc_n);
    for _ in 0..cc_n {
        let k = r.read_str("cc.name")?;
        let sn = r.read_count("cc.stack")?;
        let mut stack = Vec::with_capacity(sn);
        for _ in 0..sn {
            stack.push(read_binary_ctor(r)?);
        }
        ctor_candidates.push((k, stack));
    }
    let fc_n = r.read_count("body.field_candidates")?;
    let mut field_candidates = Vec::with_capacity(fc_n);
    for _ in 0..fc_n {
        let k = r.read_str("fc.name")?;
        let sn = r.read_count("fc.stack")?;
        let mut stack = Vec::with_capacity(sn);
        for _ in 0..sn {
            stack.push(read_binary_field(r)?);
        }
        field_candidates.push((k, stack));
    }
    let ec_n = r.read_count("body.ext_ctors")?;
    let mut ext_ctors = Vec::with_capacity(ec_n);
    for _ in 0..ec_n {
        ext_ctors.push(read_binary_ctor(r)?);
    }
    let ext_n = r.read_count("body.external_decls")?;
    let mut external_decls = Vec::with_capacity(ext_n);
    for _ in 0..ext_n {
        let k = r.read_str("ext.name")?;
        let pn = r.read_count("ext.prim_names")?;
        let mut prim_names = Vec::with_capacity(pn);
        for _ in 0..pn {
            prim_names.push(r.read_str("ext.prim")?);
        }
        let alloc_mode = match r.read_u8("ext.alloc_mode")? {
            0 => ExternalAllocMode::MayAllocate,
            1 => ExternalAllocMode::Noalloc,
            other => return Err(r.err(format!("invalid ExternalAllocMode tag {other}"))),
        };
        let unboxed_return = decode_unboxed_tag(r)?;
        let ua_n = r.read_count("ext.unboxed_args")?;
        let mut unboxed_args = Vec::with_capacity(ua_n);
        for _ in 0..ua_n {
            unboxed_args.push(decode_unboxed_tag(r)?);
        }
        external_decls.push((
            k,
            ExternalDeclMeta {
                prim_names,
                alloc_mode,
                unboxed_return,
                unboxed_args,
            },
        ));
    }
    let al_n = r.read_count("body.item_alerts")?;
    let mut item_alerts = Vec::with_capacity(al_n);
    for _ in 0..al_n {
        let ns = r.read_u8("alert.ns")?;
        let name = r.read_str("alert.item")?;
        let an = r.read_count("alert.list")?;
        let mut list = Vec::with_capacity(an);
        for _ in 0..an {
            list.push((r.read_str("alert.k")?, r.read_str("alert.msg")?));
        }
        item_alerts.push((ns, name, list));
    }
    let doc_n = r.read_count("body.item_docs")?;
    let mut item_docs = Vec::with_capacity(doc_n);
    for _ in 0..doc_n {
        item_docs.push((
            r.read_u8("doc.ns")?,
            r.read_str("doc.item")?,
            r.read_str("doc.body")?,
        ));
    }
    body.ctor_candidates = ctor_candidates;
    body.field_candidates = field_candidates;
    body.ext_ctors = ext_ctors;
    body.external_decls = external_decls;
    body.item_alerts = item_alerts;
    body.item_docs = item_docs;
    Ok(())
}
