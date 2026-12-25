// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `.ocmi` / `.ocmt` v2 malformed wire-tag rejection, hydration cycle/OOB guards, and loader tests.

use super::cmi_v2_roundtrip_fixtures::{
    WireBuf, check, expect_decode_err, expect_hydrate_err, minimal_class,
};
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_ports::fs::FsPort;
use olang_ports::fs::InMemoryFs;
use olang_sema::CompiledInterface;
use olang_sema::CompiledTypedArtifact;
use olang_sema::OCMI_MAGIC;
use olang_sema::OCMI_V2_MAGIC;
use olang_sema::OCMT_V2_MAGIC;
use olang_sema::PersistentSigLoader;
use olang_sema::SemaConfig;
use olang_sema::check_implementation;
use olang_sema::check_interface;
use olang_sema::cmi::CmiVisibility;
use olang_sema::cmi::RawCmiEnvelope;
use olang_sema::cmi::decode_binary_cmi_v2;
use olang_sema::cmi::load_include_ocmi_dirs;
use olang_sema::cmi::register_decoded_cmi;
use olang_sema::emit_verified_cmi;
use olang_sema::load_ocmi_module_on_demand;
use olang_sema::resolve::LexicalEnv;
use olang_sema::resolve::Namespace;
use olang_sema::resolve::bootstrap_prelude;
use olang_sema::types::ModuleSigBody;
use olang_sema::types::PrimTy;
use olang_sema::types::SemFunctorParam;
use olang_sema::types::SemSig;
use olang_sema::types::SigModuleEntry;
use olang_sema::types::Ty;
use olang_sema::types::TypeArena;
use olang_types::compiler::ExprId;
use olang_types::compiler::PatId;
use olang_types::span::ByteOffset;
use olang_types::span::SourceSpan;
use std::path::Path;
use std::path::PathBuf;

/// Verifies envelope magic, SHA-256 truncation/mismatch, and legacy `.ocmi` v1 roundtrip/hydration.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
pub(super) fn verify_envelope_and_v1_errors() -> OlangResult<()> {
    expect_decode_err(b"SHORT", "truncated .ocmi header")?;
    expect_decode_err(b"BADMAGIC!\x00\x01\x02", "invalid .ocmi magic")?;

    let mut trunc_sha = OCMI_V2_MAGIC.to_vec();
    trunc_sha.extend_from_slice(&[0_u8; 10]);
    expect_decode_err(&trunc_sha, "truncated .ocmi SHA-256")?;

    let cmi_v1 = CompiledInterface {
        module_name: String::from("LegacyV1"),
        canonical_signature: String::from("val answer : int\n"),
    };
    let dep_digest = [7_u8; 32];
    let v1_bytes = cmi_v1.encode_bytes_with_assumptions(&[(String::from("DepMod"), dep_digest)]);
    let (dec_v1, dec_assumps) =
        CompiledInterface::decode_bytes_with_assumptions(Path::new("v1.ocmi"), &v1_bytes)?;
    check(
        dec_v1 == cmi_v1 && dec_assumps.len() == 1,
        "legacy v1 assumptions roundtrip",
    )?;
    let plain_v1 = cmi_v1.encode_bytes();
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    bootstrap_prelude(&mut arena, &mut env);
    let hydrated_v1 = RawCmiEnvelope::new(Path::new("v1.ocmi"), &plain_v1)
        .verify_checksum()?
        .verify_assumptions(&mut arena)?
        .hydrate(&mut arena, &mut env)?;
    check(
        hydrated_v1.module_name == "LegacyV1" && env.root_module_sigs().contains_key("LegacyV1"),
        "AssumptionsVerifiedCmi::hydrate legacy v1 fallback",
    )?;

    let mut bad_sha = plain_v1;
    for last in bad_sha.iter_mut().rev().take(1) {
        *last = last.wrapping_add(1);
    }
    expect_decode_err(&bad_sha, "SHA-256 integrity checksum mismatch")?;

    let mut v1_trail = WireBuf::new();
    v1_trail.str("V1");
    v1_trail.str("");
    v1_trail.u32(0);
    v1_trail.u8(99);
    expect_decode_err(&v1_trail.frame(OCMI_MAGIC), "unexpected trailing bytes")
}

/// Verifies `.ocmi` v2 and `.ocmt` v2 truncated fields, forged counts, invalid UTF-8, and trailing bytes.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
pub(super) fn verify_v2_and_ocmt_truncation_and_trailing_errors() -> OlangResult<()> {
    let mut v2_trunc_u8 = WireBuf::v2_prefix(0);
    v2_trunc_u8.u32(1);
    v2_trunc_u8.u8(1);
    expect_decode_err(&v2_trunc_u8.frame(OCMI_V2_MAGIC), "truncated binary field")?;

    let mut v2_trunc_u32 = WireBuf::new();
    v2_trunc_u32.u8(0);
    expect_decode_err(&v2_trunc_u32.frame(OCMI_V2_MAGIC), "truncated binary field")?;

    let mut v2_forged = WireBuf::new();
    v2_forged.u32(500);
    expect_decode_err(&v2_forged.frame(OCMI_V2_MAGIC), "exceeds remaining payload")?;

    let mut v2_utf8 = WireBuf::new();
    v2_utf8.u32(2);
    v2_utf8.u8(0xFF);
    v2_utf8.u8(0xFE);
    expect_decode_err(&v2_utf8.frame(OCMI_V2_MAGIC), "invalid UTF-8")?;

    let mut v2_trail = WireBuf::v2_prefix(0);
    v2_trail.zeros(7);
    v2_trail.u32(1);
    v2_trail.empty_struct_sig();
    v2_trail.u8(0xAA);
    expect_decode_err(&v2_trail.frame(OCMI_V2_MAGIC), "unexpected trailing bytes")?;

    let mut ocmt_trail = WireBuf::new();
    ocmt_trail.str("U");
    ocmt_trail.str("u.ml");
    ocmt_trail.str("");
    ocmt_trail.zeros(5);
    ocmt_trail.u8(0xBB);
    check(
        CompiledTypedArtifact::decode_bytes(
            Path::new("trail.ocmt"),
            &ocmt_trail.frame(OCMT_V2_MAGIC),
        )
        .is_err(),
        "trailing bytes in .ocmt v2 must be rejected",
    )
}

/// Exercises invalid wire tags in `read_binary_stamp_entry`, `decode_variance_tag`, and `decode_injectivity_tag`.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
pub(super) fn verify_wire_stamp_and_decl_tag_errors() -> OlangResult<()> {
    let mut bad_origin = WireBuf::v2_prefix(0);
    bad_origin.u32(1);
    bad_origin.u8(9);
    expect_decode_err(
        &bad_origin.frame(OCMI_V2_MAGIC),
        "invalid stamp origin tag 9",
    )?;

    let mut bad_has_decl = WireBuf::v2_prefix(0);
    bad_has_decl.u32(1);
    bad_has_decl.u8(1);
    bad_has_decl.u8(9);
    expect_decode_err(
        &bad_has_decl.frame(OCMI_V2_MAGIC),
        "invalid stamp.has_decl tag 9",
    )?;

    let mut bad_imm = WireBuf::v2_prefix(0);
    bad_imm.u32(1);
    bad_imm.u8(1);
    bad_imm.u8(0);
    bad_imm.u8(9);
    expect_decode_err(
        &bad_imm.frame(OCMI_V2_MAGIC),
        "invalid immediate_flag tag 9",
    )?;

    let mut bad_cls_var = WireBuf::v2_prefix(0);
    bad_cls_var.u32(1);
    bad_cls_var.u8(1);
    bad_cls_var.u8(0);
    bad_cls_var.u8(0);
    bad_cls_var.u32(0);
    bad_cls_var.u8(9);
    expect_decode_err(
        &bad_cls_var.frame(OCMI_V2_MAGIC),
        "invalid has_cls_var tag 9",
    )?;

    let mut bad_destr = WireBuf::v2_prefix(0);
    bad_destr.u32(1);
    bad_destr.u8(1);
    bad_destr.u8(0);
    bad_destr.u8(0);
    bad_destr.u32(0);
    bad_destr.u8(0);
    bad_destr.u8(9);
    expect_decode_err(
        &bad_destr.frame(OCMI_V2_MAGIC),
        "invalid destructive_alias tag 9",
    )?;

    let mut bad_opt_u32 = WireBuf::v2_prefix(0);
    bad_opt_u32.u32(1);
    bad_opt_u32.u8(1);
    bad_opt_u32.u8(0);
    bad_opt_u32.u8(0);
    bad_opt_u32.u32(0);
    bad_opt_u32.u8(0);
    bad_opt_u32.u8(0);
    bad_opt_u32.u8(2);
    expect_decode_err(&bad_opt_u32.frame(OCMI_V2_MAGIC), "invalid option tag 2")?;

    let mut bad_var = WireBuf::v2_prefix(0);
    bad_var.u32(1);
    bad_var.u8(1);
    bad_var.u8(1);
    bad_var.str("t");
    bad_var.u32(0);
    bad_var.u32(1);
    bad_var.u8(9);
    expect_decode_err(&bad_var.frame(OCMI_V2_MAGIC), "invalid variance tag 9")?;

    let mut bad_inj = WireBuf::v2_prefix(0);
    bad_inj.u32(1);
    bad_inj.u8(1);
    bad_inj.u8(1);
    bad_inj.str("t");
    bad_inj.u32(0);
    bad_inj.u32(0);
    bad_inj.u32(1);
    bad_inj.u8(9);
    expect_decode_err(&bad_inj.frame(OCMI_V2_MAGIC), "invalid injectivity tag 9")
}

/// Exercises `SemTypeKind`, `private_flag`, `unboxed_flag`, `mutable_flag`, `atomic`, `ctor.payload`,
/// and `gadt_flag` invalid wire tags inside a `BinaryTypeDeclInfo`.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
pub(super) fn verify_wire_type_decl_ctor_and_field_tags() -> OlangResult<()> {
    let decl_head = |kind_tag: u8| -> WireBuf {
        let mut w = WireBuf::v2_prefix(0);
        w.u32(1);
        w.u8(1);
        w.u8(1);
        w.str("t");
        w.zeros(3);
        w.u8(0);
        w.u8(kind_tag);
        w
    };

    expect_decode_err(
        &decl_head(9).frame(OCMI_V2_MAGIC),
        "invalid SemTypeKind tag 9",
    )?;

    let mut bad_priv = decl_head(0);
    bad_priv.u8(9);
    expect_decode_err(&bad_priv.frame(OCMI_V2_MAGIC), "invalid private_flag tag 9")?;

    let mut bad_unbox = decl_head(0);
    bad_unbox.u8(0);
    bad_unbox.u8(9);
    expect_decode_err(
        &bad_unbox.frame(OCMI_V2_MAGIC),
        "invalid unboxed_flag tag 9",
    )?;

    let mut bad_ctor_pay = decl_head(2);
    bad_ctor_pay.u32(1);
    bad_ctor_pay.str("C");
    bad_ctor_pay.u32(0);
    bad_ctor_pay.str("t");
    bad_ctor_pay.zeros(2);
    bad_ctor_pay.u8(9);
    expect_decode_err(
        &bad_ctor_pay.frame(OCMI_V2_MAGIC),
        "invalid ctor payload tag 9",
    )?;

    let mut bad_gadt = decl_head(2);
    bad_gadt.u32(1);
    bad_gadt.str("C");
    bad_gadt.u32(0);
    bad_gadt.str("t");
    bad_gadt.zeros(2);
    bad_gadt.u8(0);
    bad_gadt.u32(0);
    bad_gadt.u8(9);
    expect_decode_err(&bad_gadt.frame(OCMI_V2_MAGIC), "invalid gadt_flag tag 9")?;

    let mut bad_mut = decl_head(3);
    bad_mut.u32(1);
    bad_mut.str("f");
    bad_mut.u32(0);
    bad_mut.str("t");
    bad_mut.zeros(3);
    bad_mut.u8(9);
    expect_decode_err(&bad_mut.frame(OCMI_V2_MAGIC), "invalid mutable_flag tag 9")?;

    let mut bad_atom = decl_head(3);
    bad_atom.u32(1);
    bad_atom.str("f");
    bad_atom.u32(0);
    bad_atom.str("t");
    bad_atom.zeros(3);
    bad_atom.u8(0);
    bad_atom.u8(9);
    expect_decode_err(&bad_atom.frame(OCMI_V2_MAGIC), "invalid atomic flag 9")
}

/// Exercises invalid wire tags across `vars`, `skolems`, `poly_rows`, and `obj_rows`.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
pub(super) fn verify_wire_var_skolem_and_row_tag_errors() -> OlangResult<()> {
    let mut bad_weak = WireBuf::v2_prefix(0);
    bad_weak.zeros(2);
    bad_weak.u32(1);
    bad_weak.u8(0);
    bad_weak.u32(0);
    bad_weak.u8(9);
    expect_decode_err(&bad_weak.frame(OCMI_V2_MAGIC), "invalid WeakFlag tag 9")?;

    let mut bad_vstate = WireBuf::v2_prefix(0);
    bad_vstate.zeros(2);
    bad_vstate.u32(1);
    bad_vstate.u8(9);
    expect_decode_err(
        &bad_vstate.frame(OCMI_V2_MAGIC),
        "invalid TypeVarState tag 9",
    )?;

    let mut bad_sk = WireBuf::v2_prefix(0);
    bad_sk.zeros(3);
    bad_sk.u32(1);
    bad_sk.str("a");
    bad_sk.u32(0);
    bad_sk.u8(9);
    expect_decode_err(&bad_sk.frame(OCMI_V2_MAGIC), "invalid SkolemOrigin tag 9")?;

    let mut bad_pkind = WireBuf::v2_prefix(0);
    bad_pkind.zeros(4);
    bad_pkind.u32(1);
    bad_pkind.u8(9);
    expect_decode_err(
        &bad_pkind.frame(OCMI_V2_MAGIC),
        "invalid PolyVariantKind tag 9",
    )?;

    let mut bad_pspec = WireBuf::v2_prefix(0);
    bad_pspec.zeros(4);
    bad_pspec.u32(1);
    bad_pspec.u8(0);
    bad_pspec.u32(1);
    bad_pspec.str("A");
    bad_pspec.u8(9);
    expect_decode_err(&bad_pspec.frame(OCMI_V2_MAGIC), "invalid PolyTagSpec tag 9")?;

    let mut bad_pres = WireBuf::v2_prefix(0);
    bad_pres.zeros(4);
    bad_pres.u32(1);
    bad_pres.u8(2);
    bad_pres.u32(1);
    bad_pres.str("A");
    bad_pres.u8(2);
    bad_pres.u8(9);
    expect_decode_err(&bad_pres.frame(OCMI_V2_MAGIC), "invalid PresenceFlag tag 9")?;

    let mut bad_closed = WireBuf::v2_prefix(0);
    bad_closed.zeros(5);
    bad_closed.u32(1);
    bad_closed.u32(0);
    bad_closed.u8(9);
    expect_decode_err(&bad_closed.frame(OCMI_V2_MAGIC), "invalid ClosedFlag tag 9")
}

/// Exercises invalid wire tags inside `read_binary_ty`, `SemSig`, and `FunctorParam`.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
pub(super) fn verify_wire_ty_and_functor_tag_errors() -> OlangResult<()> {
    let mut bad_prim = WireBuf::v2_prefix(0);
    bad_prim.zeros(6);
    bad_prim.u32(1);
    bad_prim.u8(1);
    bad_prim.u8(99);
    expect_decode_err(&bad_prim.frame(OCMI_V2_MAGIC), "invalid PrimTy tag 99")?;

    let mut bad_opt_str = WireBuf::v2_prefix(0);
    bad_opt_str.zeros(6);
    bad_opt_str.u32(1);
    bad_opt_str.u8(2);
    bad_opt_str.u32(1);
    bad_opt_str.u8(2);
    expect_decode_err(&bad_opt_str.frame(OCMI_V2_MAGIC), "invalid option tag 2")?;

    let mut bad_albl = WireBuf::v2_prefix(0);
    bad_albl.zeros(6);
    bad_albl.u32(1);
    bad_albl.u8(3);
    bad_albl.u8(9);
    expect_decode_err(&bad_albl.frame(OCMI_V2_MAGIC), "invalid arrow label tag 9")?;

    let mut bad_bty = WireBuf::v2_prefix(0);
    bad_bty.zeros(6);
    bad_bty.u32(1);
    bad_bty.u8(99);
    expect_decode_err(&bad_bty.frame(OCMI_V2_MAGIC), "invalid BinaryTy tag 99")?;

    let mut bad_semsig = WireBuf::v2_prefix(0);
    bad_semsig.zeros(7);
    bad_semsig.u32(1);
    bad_semsig.u8(9);
    expect_decode_err(&bad_semsig.frame(OCMI_V2_MAGIC), "invalid SemSig tag 9")?;

    let mut bad_fparam = WireBuf::v2_prefix(0);
    bad_fparam.zeros(7);
    bad_fparam.u32(1);
    bad_fparam.u8(1);
    bad_fparam.u8(9);
    expect_decode_err(
        &bad_fparam.frame(OCMI_V2_MAGIC),
        "invalid FunctorParam tag 9",
    )
}

/// Exercises invalid wire tags inside `read_binary_class`, `ordered_items`, `DynamicSlot`, and `ExternalAllocMode`.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
pub(super) fn verify_wire_sig_body_item_tag_errors() -> OlangResult<()> {
    let mut bad_virt = WireBuf::v2_prefix(0);
    bad_virt.zeros(7);
    bad_virt.u32(1);
    bad_virt.u8(0);
    bad_virt.zeros(6);
    bad_virt.u32(1);
    bad_virt.str("c");
    bad_virt.u32(0);
    bad_virt.str("c");
    bad_virt.u32(0);
    bad_virt.u8(9);
    expect_decode_err(&bad_virt.frame(OCMI_V2_MAGIC), "invalid VirtualFlag tag 9")?;

    let mut bad_ord = WireBuf::v2_prefix(0);
    bad_ord.zeros(7);
    bad_ord.u32(1);
    bad_ord.u8(0);
    bad_ord.zeros(8);
    bad_ord.u32(1);
    bad_ord.u8(9);
    expect_decode_err(&bad_ord.frame(OCMI_V2_MAGIC), "invalid ordered_item tag 9")?;

    let mut bad_dyn = WireBuf::v2_prefix(0);
    bad_dyn.zeros(7);
    bad_dyn.u32(1);
    bad_dyn.u8(0);
    bad_dyn.zeros(9);
    bad_dyn.u32(1);
    bad_dyn.u8(9);
    expect_decode_err(&bad_dyn.frame(OCMI_V2_MAGIC), "invalid DynamicSlot tag 9")?;

    let mut bad_alloc = WireBuf::v2_prefix(0);
    bad_alloc.zeros(7);
    bad_alloc.u32(1);
    bad_alloc.u8(0);
    bad_alloc.zeros(14);
    bad_alloc.u32(1);
    bad_alloc.str("ext_fn");
    bad_alloc.u32(0);
    bad_alloc.u8(9);
    expect_decode_err(
        &bad_alloc.frame(OCMI_V2_MAGIC),
        "invalid ExternalAllocMode tag 9",
    )
}

/// Runs the complete `.ocmi` v1, `.ocmi` v2, and `.ocmt` v2 malformed envelope and invalid wire tag suite.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
pub(super) fn wire_v1_v2_and_ocmt_malformed_envelopes_and_tags() -> OlangResult<()> {
    verify_envelope_and_v1_errors()?;
    verify_v2_and_ocmt_truncation_and_trailing_errors()?;
    verify_wire_stamp_and_decl_tag_errors()?;
    verify_wire_type_decl_ctor_and_field_tags()?;
    verify_wire_var_skolem_and_row_tag_errors()?;
    verify_wire_ty_and_functor_tag_errors()?;
    verify_wire_sig_body_item_tag_errors()
}

/// Builds a valid `.ocmi` v2 envelope containing a single `BinaryTy` (written by `write_ty`) and 1 empty sig.
///
/// # Arguments
/// * `write_ty` - Callback appending one serialized `BinaryTy` to `WireBuf`.
///
/// # Returns
/// Framed `OLANGCMI\x02` byte vector.
pub(super) fn single_ty_v2_bytes(write_ty: impl FnOnce(&mut WireBuf)) -> Vec<u8> {
    let mut w = WireBuf::v2_prefix(0);
    w.zeros(6);
    w.u32(1);
    write_ty(&mut w);
    w.u32(1);
    w.empty_struct_sig();
    w.frame(OCMI_V2_MAGIC)
}

/// Verifies cyclic and out-of-bounds `BinaryTy` errors plus invalid tuple, arrow, and `ModArrow` labels.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
pub(super) fn verify_hydration_cycle_and_label_errors() -> OlangResult<()> {
    let cyc = single_ty_v2_bytes(|w| {
        w.u8(2);
        w.u32(1);
        w.opt_str(None);
        w.u32(0);
    });
    expect_hydrate_err(&cyc, "cyclic direct BinaryTy index 0")?;

    let oob_ty = single_ty_v2_bytes(|w| {
        w.u8(2);
        w.u32(1);
        w.opt_str(None);
        w.u32(99);
    });
    expect_hydrate_err(&oob_ty, "out-of-bounds BinaryTy index 99")?;

    let bad_tlbl = single_ty_v2_bytes(|w| {
        w.u8(2);
        w.u32(1);
        w.opt_str(Some("BadUpper"));
        w.u32(0);
    });
    expect_hydrate_err(&bad_tlbl, "invalid tuple label 'BadUpper'")?;

    let bad_arrow_label = single_ty_v2_bytes(|w| {
        w.u8(3);
        w.u8(1);
        w.str("BadUpper");
        w.u32(0);
        w.u32(0);
    });
    expect_hydrate_err(&bad_arrow_label, "invalid arrow label 'BadUpper'")?;

    let bad_optional_label = single_ty_v2_bytes(|w| {
        w.u8(3);
        w.u8(2);
        w.str("BadUpper");
        w.u32(0);
        w.u32(0);
    });
    expect_hydrate_err(&bad_optional_label, "invalid optional label 'BadUpper'")?;

    let bad_mod_arrow = single_ty_v2_bytes(|w| {
        w.u8(4);
        w.opt_str(Some("lower"));
        w.u32(0);
        w.u32(0);
        w.u32(0);
    });
    expect_hydrate_err(&bad_mod_arrow, "invalid ModArrow param 'lower'")
}

/// Verifies out-of-bounds `var`, `stamp`, `skolem`, `poly_row`, `obj_row`, `sig`, and `lookup_ty` handles.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
pub(super) fn verify_hydration_oob_handle_errors() -> OlangResult<()> {
    expect_hydrate_err(
        &single_ty_v2_bytes(|w| {
            w.u8(0);
            w.u32(99);
        }),
        "out-of-bounds var index 99",
    )?;
    expect_hydrate_err(
        &single_ty_v2_bytes(|w| {
            w.u8(5);
            w.u32(99);
            w.str("t");
            w.u32(0);
        }),
        "out-of-bounds stamp index 99",
    )?;
    expect_hydrate_err(
        &single_ty_v2_bytes(|w| {
            w.u8(6);
            w.u32(99);
        }),
        "out-of-bounds skolem index 99",
    )?;
    expect_hydrate_err(
        &single_ty_v2_bytes(|w| {
            w.u8(8);
            w.u32(99);
        }),
        "out-of-bounds poly_row index 99",
    )?;
    expect_hydrate_err(
        &single_ty_v2_bytes(|w| {
            w.u8(9);
            w.u32(99);
        }),
        "out-of-bounds obj_row index 99",
    )?;

    let mut oob_root_sig = WireBuf::v2_prefix(99);
    oob_root_sig.zeros(7);
    oob_root_sig.u32(1);
    oob_root_sig.empty_struct_sig();
    expect_hydrate_err(
        &oob_root_sig.frame(OCMI_V2_MAGIC),
        "out-of-bounds sig index 99",
    )?;

    let mut oob_link_ty = WireBuf::v2_prefix(0);
    oob_link_ty.zeros(2);
    oob_link_ty.u32(1);
    oob_link_ty.u8(1);
    oob_link_ty.u32(99);
    oob_link_ty.zeros(4);
    oob_link_ty.u32(1);
    oob_link_ty.empty_struct_sig();
    expect_hydrate_err(
        &oob_link_ty.frame(OCMI_V2_MAGIC),
        "out-of-bounds ty index 99",
    )
}

/// Verifies invalid functor param, invalid external type tag, and linked `PolyRowState` / `ObjRowState` hydration.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
pub(super) fn verify_hydration_functor_ext_tag_and_linked_rows() -> OlangResult<()> {
    let mut bad_fparam = WireBuf::v2_prefix(0);
    bad_fparam.zeros(7);
    bad_fparam.u32(1);
    bad_fparam.u8(1);
    bad_fparam.u8(1);
    bad_fparam.opt_str(Some("bad_lower"));
    bad_fparam.u32(0);
    bad_fparam.u32(0);
    bad_fparam.u32(0);
    expect_hydrate_err(
        &bad_fparam.frame(OCMI_V2_MAGIC),
        "invalid functor param 'bad_lower'",
    )?;

    let mut bad_ext_tag = WireBuf::v2_prefix(0);
    bad_ext_tag.u32(1);
    bad_ext_tag.u8(1);
    bad_ext_tag.u8(1);
    bad_ext_tag.str("t");
    bad_ext_tag.zeros(3);
    bad_ext_tag.opt_u32(None);
    bad_ext_tag.u8(5);
    bad_ext_tag.str("");
    bad_ext_tag.u8(0);
    bad_ext_tag.u8(0);
    bad_ext_tag.opt_u32(None);
    bad_ext_tag.u8(0);
    bad_ext_tag.u32(0);
    bad_ext_tag.u8(0);
    bad_ext_tag.u8(0);
    bad_ext_tag.opt_u32(None);
    bad_ext_tag.zeros(6);
    bad_ext_tag.u32(1);
    bad_ext_tag.empty_struct_sig();
    expect_hydrate_err(
        &bad_ext_tag.frame(OCMI_V2_MAGIC),
        "invalid external type tag ''",
    )?;

    let mut linked_rows = WireBuf::v2_prefix(0);
    linked_rows.zeros(4);
    linked_rows.u32(2);
    for link in [Some(1_u32), None] {
        linked_rows.u8(1);
        linked_rows.u32(0);
        linked_rows.u32(0);
        linked_rows.opt_u32(Some(0));
        linked_rows.opt_u32(link);
        linked_rows.u32(0);
    }
    linked_rows.u32(2);
    for link in [Some(1_u32), None] {
        linked_rows.u32(0);
        linked_rows.u8(1);
        linked_rows.opt_u32(Some(0));
        linked_rows.opt_u32(link);
        linked_rows.u32(0);
    }
    linked_rows.u32(1);
    linked_rows.u8(1);
    linked_rows.u8(3);
    linked_rows.u32(1);
    linked_rows.empty_struct_sig();
    let (_, _, lr_graph) = decode_binary_cmi_v2(
        Path::new("linked_rows.ocmi"),
        &linked_rows.frame(OCMI_V2_MAGIC),
    )?;
    let Some(g) = lr_graph else {
        return check(false, "expected linked_rows graph");
    };
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    let _ = g.hydrate_into_arena(Path::new("linked_rows.ocmi"), &mut arena, &mut env)?;
    Ok(())
}

/// Appends one bare stamp entry (no `type_decl`, standard flags) with a custom `origin` encoder.
///
/// # Arguments
/// * `w` - Destination `WireBuf`.
/// * `write_origin` - Callback writing the `BinaryStampOrigin` tag and payload.
pub(super) fn push_bare_stamp_origin(w: &mut WireBuf, write_origin: impl FnOnce(&mut WireBuf)) {
    write_origin(w);
    w.u8(0);
    w.u8(0);
    w.u32(0);
    w.u8(0);
    w.u8(0);
    w.opt_u32(None);
}

/// Encodes a `.ocmi` v2 graph containing 17 stamp origins covering the full external resolution matrix.
///
/// # Returns
/// Framed `OLANGCMI\x02` byte vector.
pub(super) fn build_external_matrix_v2_bytes() -> Vec<u8> {
    let mut w = WireBuf::v2_prefix(0);
    w.u32(17);
    push_bare_stamp_origin(&mut w, |b| {
        b.u8(2);
        b.u32(0);
        b.str("t");
    });
    for (mod_path, tname) in [
        (vec!["UnloadedRoot"], "t"),
        (vec!["FuncRoot"], "t"),
        (vec!["FuncRoot", "Sub"], "t"),
        (vec!["StructRoot", "MissingSub"], "t"),
        (vec!["StructRoot"], "missing_ty"),
        (vec!["StructRoot", "InnerSub"], "sub_ty"),
    ] {
        push_bare_stamp_origin(&mut w, |b| {
            b.u8(2);
            b.u32(u32::try_from(mod_path.len()).unwrap_or(0));
            for seg in mod_path {
                b.str(seg);
            }
            b.str(tname);
        });
    }
    for mod_path in [
        vec!["StructRoot"],
        vec!["HiddenRoot"],
        vec!["StructRoot", "InnerSub"],
        vec!["UnloadedMod"],
    ] {
        push_bare_stamp_origin(&mut w, |b| {
            b.u8(3);
            b.u32(u32::try_from(mod_path.len()).unwrap_or(0));
            for seg in mod_path {
                b.str(seg);
            }
        });
    }
    for (root, cname, ktag) in [
        ("UnloadedCls", "c", 0_u8),
        ("FuncRoot", "c", 0_u8),
        ("StructRoot", "live_c", 0_u8),
        ("StructRoot", "missing_c", 0_u8),
        ("StructRoot", "live_ct", 1_u8),
        ("StructRoot", "missing_ct", 1_u8),
    ] {
        push_bare_stamp_origin(&mut w, |b| {
            b.u8(4);
            b.u32(1);
            b.str(root);
            b.str(cname);
            b.u8(ktag);
        });
    }
    w.zeros(6);
    w.u32(1);
    w.empty_struct_sig();
    w.frame(OCMI_V2_MAGIC)
}

/// Exercises every branch of `resolve_external_module_sig` and `resolve_or_mint_stamp` plus OOB/cycle hydration.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
pub(super) fn hydration_oob_cycles_row_links_and_external_resolution_matrix() -> OlangResult<()> {
    verify_hydration_cycle_and_label_errors()?;
    verify_hydration_oob_handle_errors()?;
    verify_hydration_functor_ext_tag_and_linked_rows()?;

    let matrix_bytes = build_external_matrix_v2_bytes();
    let (_, _, dec_opt) = decode_binary_cmi_v2(Path::new("matrix.ocmi"), &matrix_bytes)?;
    let Some(graph) = dec_opt else {
        return check(false, "expected matrix graph");
    };

    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let sub_ty_st = arena.fresh_stamp();
    let mut sub_body = ModuleSigBody::default();
    sub_body.types.insert(String::from("sub_ty"), sub_ty_st);
    let sub_sig = arena.alloc_sig(SemSig::Structure(Box::new(sub_body)));
    let sub_mod_st = arena.fresh_stamp();

    let mut root_body = ModuleSigBody::default();
    root_body.modules.insert(
        String::from("InnerSub"),
        SigModuleEntry {
            stamp: sub_mod_st,
            sig_id: sub_sig,
        },
    );
    root_body.classes.insert(
        String::from("live_c"),
        minimal_class(arena.fresh_stamp(), "live_c", int_ty),
    );
    root_body.class_types.insert(
        String::from("live_ct"),
        minimal_class(arena.fresh_stamp(), "live_ct", int_ty),
    );
    let root_sig = arena.alloc_sig(SemSig::Structure(Box::new(root_body)));
    let root_mod_st = arena.fresh_stamp();
    env.insert_module("StructRoot", root_mod_st, root_sig, None);

    let func_sig = arena.alloc_sig(SemSig::Functor {
        param: SemFunctorParam::Unit,
        result: sub_sig,
    });
    let func_mod_st = arena.fresh_stamp();
    env.insert_module("FuncRoot", func_mod_st, func_sig, None);

    let hid_mod_st = arena.fresh_stamp();
    env.insert_hidden_module("HiddenRoot", hid_mod_st, sub_sig);

    let _ = graph.hydrate_into_arena(Path::new("matrix.ocmi"), &mut arena, &mut env)?;
    Ok(())
}

/// Exercises `PersistentSigLoader` shadowing, duplicate inner `module_name` files, post-index
/// filesystem fallback (`Visible` + `Hidden`), and demand-hook loading.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
pub(super) fn persistent_sig_loader_shadowing_fallback_and_demand_hook() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    let dir1 = PathBuf::from("/inc1");
    let dir2 = PathBuf::from("/inc2");
    let missing_dir = PathBuf::from("/does_not_exist");
    let hid = PathBuf::from("/hid");

    let hid_typed = check_interface(
        Path::new("/hid/hiddenDep.mli"),
        "type box_t = int\n",
        &SemaConfig::default(),
        None,
    )?;
    let (_, hid_bytes) = CompiledInterface::encode_v2_from_typed(&hid_typed)?;
    fs.write_bytes(&hid.join("hiddenDep.ocmi"), &hid_bytes)?;

    let user_cfg = SemaConfig {
        include_dirs: vec![hid.clone()],
        ..SemaConfig::default()
    };
    let consumer_typed = check_interface(
        Path::new("/inc1/consumer.mli"),
        "val use_box : HiddenDep.box_t -> int\n",
        &user_cfg,
        Some(&fs),
    )?;
    let (consumer_cmi, consumer_graph) = CompiledInterface::from_typed_module(&consumer_typed)?;
    let no_assump_bytes = consumer_cmi.encode_v2_with_assumptions(&consumer_graph, &[]);
    fs.write_bytes(&dir1.join("consumer.ocmi"), &no_assump_bytes)?;
    fs.write_bytes(&dir1.join("consumer.cmi"), &no_assump_bytes)?;
    fs.write_bytes(&dir2.join("consumer.ocmi"), &no_assump_bytes)?;
    fs.write_bytes(&hid.join("consumer.ocmi"), &no_assump_bytes)?;

    let shared_typed = check_interface(
        Path::new("/inc1/sharedInner.mli"),
        "val k : int\n",
        &SemaConfig::default(),
        None,
    )?;
    let (_, shared_bytes) = CompiledInterface::encode_v2_from_typed(&shared_typed)?;
    fs.write_bytes(&dir1.join("aliasOne.ocmi"), &shared_bytes)?;
    fs.write_bytes(&dir1.join("aliasTwo.ocmi"), &shared_bytes)?;

    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    bootstrap_prelude(&mut arena, &mut env);
    let loaded_n = load_include_ocmi_dirs(
        &[missing_dir, dir1.clone(), dir2],
        &fs,
        &mut arena,
        &mut env,
    )?;
    check(
        loaded_n >= 3,
        "preloaded consumer + duplicate-name alias files",
    )?;

    let mut loader =
        PersistentSigLoader::new(std::slice::from_ref(&dir1), std::slice::from_ref(&hid), &fs)?;
    let mut demand_arena = TypeArena::new();
    let mut demand_env = LexicalEnv::new();
    bootstrap_prelude(&mut demand_arena, &mut demand_env);
    let c_sig1 = loader.load_module("Consumer", &fs, &mut demand_arena, &mut demand_env)?;
    let c_sig2 = loader.load_module("Consumer", &fs, &mut demand_arena, &mut demand_env)?;
    let cached = load_ocmi_module_on_demand(
        "Consumer",
        std::slice::from_ref(&dir1),
        &fs,
        &mut demand_arena,
        &mut demand_env,
    )?;
    check(
        c_sig1.is_some() && c_sig1 == c_sig2 && cached == c_sig1,
        "demand-hook loaded HiddenDep and memoized Consumer in env",
    )?;

    fs.write_bytes(&dir1.join("lateVis.ocmi"), &shared_bytes)?;
    fs.write_bytes(&hid.join("lateHid.ocmi"), &hid_bytes)?;
    check(
        loader
            .find_artifact("LateVis", &fs)
            .is_some_and(|a| a.visibility == CmiVisibility::Visible)
            && loader
                .find_artifact("LateHid", &fs)
                .is_some_and(|a| a.visibility == CmiVisibility::Hidden)
            && loader.find_artifact("NeverCreated", &fs).is_none(),
        "find_artifact post-index Visible, Hidden, and None fallback",
    )
}

/// Exercises `ChecksumVerifiedCmi::verify_assumptions` conflict detection and `register_decoded_cmi`.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
pub(super) fn typestate_assumptions_conflict_and_register_decoded_cmi() -> OlangResult<()> {
    let shared_typed = check_interface(
        Path::new("/inc1/sharedInner.mli"),
        "val k : int\n",
        &SemaConfig::default(),
        None,
    )?;
    let (shared_cmi, shared_graph) = CompiledInterface::from_typed_module(&shared_typed)?;
    let with_dep =
        shared_cmi.encode_v2_with_assumptions(&shared_graph, &[(String::from("DepA"), [1_u8; 32])]);
    let mut assump_arena = TypeArena::new();
    let _ = RawCmiEnvelope::new(Path::new("s1.ocmi"), &with_dep)
        .verify_checksum()?
        .verify_assumptions(&mut assump_arena)?;

    let conflict_dep =
        shared_cmi.encode_v2_with_assumptions(&shared_graph, &[(String::from("DepA"), [2_u8; 32])]);
    let conflict_res = RawCmiEnvelope::new(Path::new("s2.ocmi"), &conflict_dep)
        .verify_checksum()?
        .verify_assumptions(&mut assump_arena);
    check(
        matches!(
            conflict_res,
            Err(OlangError::InconsistentAssumptions { .. })
        ),
        "conflicting assumption digest must yield InconsistentAssumptions",
    )?;

    let mut self_conflict_arena = TypeArena::new();
    self_conflict_arena.record_cmi_assumption(
        &shared_cmi.module_name,
        &shared_cmi.module_name,
        [0xFF_u8; 32],
        Path::new("pre.ocmi"),
    )?;
    let self_conflict_v2 = RawCmiEnvelope::new(Path::new("s3.ocmi"), &with_dep)
        .verify_checksum()?
        .verify_assumptions(&mut self_conflict_arena);
    let mut conflict_env = LexicalEnv::new();
    let self_conflict_reg = register_decoded_cmi(
        Path::new("reg_conflict.ocmi"),
        &shared_cmi,
        &mut self_conflict_arena,
        &mut conflict_env,
    );
    check(
        self_conflict_v2.is_err() && self_conflict_reg.is_err(),
        "self-digest InconsistentAssumptions on verify_assumptions and register_decoded_cmi",
    )?;

    let mut reg_arena = TypeArena::new();
    let mut reg_env = LexicalEnv::new();
    bootstrap_prelude(&mut reg_arena, &mut reg_env);
    register_decoded_cmi(
        Path::new("reg.ocmi"),
        &shared_cmi,
        &mut reg_arena,
        &mut reg_env,
    )?;
    let _ = emit_verified_cmi(
        &shared_typed,
        Path::new("shared.mli"),
        &SemaConfig::default(),
        None,
    )?;
    check(
        reg_env.root_module_sigs().contains_key("SharedInner"),
        "register_decoded_cmi registered SharedInner",
    )
}

/// Exercises `CompiledTypedArtifact` on `.mli` units, out-of-bounds AST IDs, symbols, `item_docs`, and cursor queries.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
pub(super) fn ocmt_v2_mli_oob_ast_ids_scopes_symbols_and_docstrings() -> OlangResult<()> {
    let mli_typed = check_interface(
        Path::new("/proj/iface.mli"),
        "(** Interface doc *)\nval f : int -> int\n",
        &SemaConfig::default(),
        None,
    )?;
    let mli_ocmt =
        CompiledTypedArtifact::from_typed_module(&mli_typed, Path::new("/proj/iface.mli"));
    let mli_round = CompiledTypedArtifact::decode_bytes(
        Path::new("/proj/iface.ocmt"),
        &mli_ocmt.encode_bytes(),
    )?;
    check(
        mli_round == mli_ocmt && mli_round.expr_types.is_empty() && mli_round.pat_types.is_empty(),
        ".mli CompiledTypedArtifact roundtrip with ast_unit == None",
    )?;

    let ml_src = concat!(
        "(** Top doc *)\n",
        "type local_t = int\n",
        "module Sub = struct\n",
        "  let helper v = match Some v with (Some n as p) -> (match p with Some k -> n + k | None -> 0) | None -> 0\n",
        "end\n",
        "let top_val : local_t = Sub.helper 21\n",
    );
    let mut impl_typed = check_implementation(
        Path::new("/proj/impl.ml"),
        ml_src,
        &SemaConfig::default(),
        None,
    )?;
    let int_ty = impl_typed.arena.alloc(Ty::Prim(PrimTy::Int));
    impl_typed.expr_types.insert(ExprId::new(999_999), int_ty);
    impl_typed.pat_types.insert(PatId::new(999_999), int_ty);
    let _ = impl_typed
        .symbols
        .record_def(Namespace::Value, "synthetic_builtin", None, None);

    impl_typed
        .sig_body
        .item_docs
        .insert((0, String::new()), String::from("Floating unit header"));
    impl_typed.sig_body.item_docs.insert(
        (2, String::from("extra_documented")),
        String::from("Spanned item doc"),
    );
    impl_typed.sig_body.item_spans.insert(
        (2, String::from("extra_documented")),
        SourceSpan::from_ordered(ByteOffset::new(4), 12),
    );
    if let Some(existing_doc) = impl_typed.docstrings.first().cloned() {
        impl_typed.sig_body.item_docs.insert(
            (4, existing_doc.item_name.unwrap_or_default()),
            existing_doc.body,
        );
    }

    let ocmt = CompiledTypedArtifact::from_typed_module(&impl_typed, Path::new("/proj/impl.ml"));
    let decoded =
        CompiledTypedArtifact::decode_bytes(Path::new("/proj/impl.ocmt"), &ocmt.encode_bytes())?;
    check(decoded == ocmt, ".ml CompiledTypedArtifact full roundtrip")?;

    let helper_body_off = u64::try_from(ml_src.find("n + k").unwrap_or(0)).unwrap_or(0);
    check(
        decoded.innermost_scope_at(0).is_none()
            && decoded.innermost_scope_at(helper_body_off).is_some()
            && decoded.innermost_scope_at(999_999).is_none()
            && decoded.innermost_expr_type_at(999_999).is_none()
            && decoded.innermost_pat_type_at(999_999).is_none(),
        "innermost_scope_at / expr_type_at / pat_type_at before, inside, and after spans",
    )?;
    check(
        decoded
            .docstrings
            .iter()
            .any(|d| d.item_name.is_none() && d.body == "Floating unit header")
            && decoded.docstrings.iter().any(|d| {
                d.item_name.as_deref() == Some("extra_documented")
                    && d.start_byte == 4
                    && d.end_byte == 16
            }),
        "floating and spanned item_docs extracted into CompiledTypedArtifact",
    )
}
