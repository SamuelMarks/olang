// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPEC: docs/specs/08-runtime-representation-and-ffi.md
//! Phase 2D 4-stage typestate-verified `OLANGDYN\x02` `Dynlink` policy matrix and host dynamic loader API.

#[cfg(unix)]
use super::p2d_mmap_and_posix_hooks::make_temp_dir;
use super::p2d_mmap_and_posix_hooks::{
    VERIFIED_INIT_RUNS, check, expect_exn, mk_blk, mk_bytes, mk_str, ti,
};
use super::p2d_win32_unix_bridge::{
    build_body_bound_corruption_vectors, patch_desc_len, synthetic_plugin_closure_fn,
    synthetic_plugin_init_fail, synthetic_plugin_init_ok,
};
use olang_error::{DynlinkErrorKind, OlangError, OlangResult};
use olang_ports::dynlib::{
    DynamicLibraryPort, DynlibSymbolVisibility, HostDynamicLibraryAdapter, HostDynlibOps,
    InMemoryDynlinkDouble, LoadedSectionRange, PluginLoadedSections, VirtualDynlibImage,
};
use olang_rt::domain::CamlDomainState;
use olang_rt::ffi::backtrace::{
    BacktraceSiteKind, EncodedBacktraceSite, encode_backtrace_sites_bytes,
    resolve_backtrace_debug_entry,
};
use olang_rt::ffi::unix_ops::dynlink::{
    DynlinkAllowedUnitsPolicy, DynlinkPolicyConfig, DynlinkRegistry, DynlinkSafetyPolicy,
    LegacyUnverifiedPluginPolicy, PLUGIN_BACKTRACE_SITES_SYMBOL, PLUGIN_DESCRIPTOR_SYMBOL,
    PLUGIN_INIT_SYMBOL_V2, ParsedPluginDescriptorV2, PluginFfiSafety, RawPluginPath,
    check_dlclose_status, compute_interface_sha256_tag, current_dynlink_policy,
    decode_plugin_descriptor_v2, decode_string_list_rv, dispatch_dynlink_prim,
    dispatch_dynlink_prim_with_port, encode_dynlink_error_ocaml_rv, encode_plugin_descriptor_v2,
    encode_string_list_bits, extract_dynlink_error_kind, format_caught_exn_summary,
    format_dynlink_error_tag, global_dynlink_registry, global_host_dynlib_adapter,
    host_dynamic_library_ops, load_verified_plugin, raise_dynlink_error,
    read_plugin_descriptor_from_addr, record_plugin_eh_frame_range, register_main_program_unit,
    registered_plugin_eh_frame_ranges, set_dynlink_policy,
};
use olang_rt::ffi::unix_ops::unix_ext::dispatch_unix_ext_prim;
use olang_rt::ffi::{alloc_exn_packet_named, caml_register_named_value, caml_remove_global_root};
use olang_rt::marshal::{MarshalCodeDigest, is_registered_code_pointer};
use olang_rt::value::RuntimeValue;
use std::collections::{BTreeMap, BTreeSet};
#[cfg(unix)]
use std::fs;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicI64, Ordering};

/// Static empty `.llvm_stackmaps` v3 header outliving `Dynlink` section registration across the test process.
static PLUGIN_STATIC_STACKMAP_HDR: [u8; 16] = [3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// Static `.eh_frame` zero-terminator buffer outliving `Dynlink` unwind range registration across the test process.
static PLUGIN_STATIC_EH_DUMMY: [u8; 16] = [0; 16];

/// Static `OLANGBTS` backtrace site table outliving `Dynlink` backtrace registration across the test process.
static PLUGIN_STATIC_BTS_ONCE: OnceLock<Vec<u8>> = OnceLock::new();

/// Static `CamlValue` (`Val_unit == 1`) global root slot outliving `Dynlink` global root registration across GC cycles.
static PLUGIN_STATIC_ROOT_SLOT: AtomicI64 = AtomicI64::new(1);

/// Covers `encode_plugin_descriptor_v2`, `decode_plugin_descriptor_v2`, `read_plugin_descriptor_from_addr`,
/// and every binary corruption rejection branch.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_dynlink_descriptor_codec_and_corruptions() -> OlangResult<()> {
    check(
        PluginFfiSafety::PureSafeOcaml.to_wire_byte() == 0
            && PluginFfiSafety::UsesUnsafeFfi.to_wire_byte() == 1
            && PluginFfiSafety::from_wire_byte(0) == Some(PluginFfiSafety::PureSafeOcaml)
            && PluginFfiSafety::from_wire_byte(1) == Some(PluginFfiSafety::UsesUnsafeFfi)
            && PluginFfiSafety::from_wire_byte(9).is_none()
            && DynlinkSafetyPolicy::from_bool_allow(true)
                == DynlinkSafetyPolicy::AllowUnsafeModules
            && DynlinkSafetyPolicy::from_bool_allow(false)
                == DynlinkSafetyPolicy::ForbidUnsafeModules,
        "PluginFfiSafety & DynlinkSafetyPolicy conversions",
    )?;
    let allow_set = DynlinkAllowedUnitsPolicy::AllowOnly(BTreeSet::from([String::from("Stdlib")]));
    let block_set = DynlinkAllowedUnitsPolicy::Prohibit(BTreeSet::from([String::from("Unix")]));
    check(
        DynlinkAllowedUnitsPolicy::DefaultAvailable.permits_unit("Anything")
            && allow_set.permits_unit("Stdlib")
            && !allow_set.permits_unit("Unix")
            && !block_set.permits_unit("Unix")
            && block_set.permits_unit("Stdlib"),
        "DynlinkAllowedUnitsPolicy::permits_unit",
    )?;

    let p = Path::new("/plugins/codec.cmxs");
    let sha_a = compute_interface_sha256_tag("PluginA", b"v1");
    let sha_std = compute_interface_sha256_tag("Stdlib", b"olang-5.5.2-stdlib");
    let full = ParsedPluginDescriptorV2 {
        ffi_safety: PluginFfiSafety::PureSafeOcaml,
        implements_interfaces: vec![String::from("PluginApi")],
        exported_units: vec![(String::from("PluginA"), sha_a)],
        imported_units: vec![(String::from("Stdlib"), sha_std)],
        stackmap_section: Some(LoadedSectionRange {
            virtual_addr: 0x1000,
            byte_len: 16,
        }),
        eh_frame_section: Some(LoadedSectionRange {
            virtual_addr: 0x2000,
            byte_len: 32,
        }),
        backtrace_sites_section: Some(LoadedSectionRange {
            virtual_addr: 0x3000,
            byte_len: 64,
        }),
        closure_code_table: Some(([0x42; 16], vec![0x4000, 0x4010])),
        global_roots: vec![0x5000],
        initializer_addr: Some(0x6000),
    };
    let enc_full = encode_plugin_descriptor_v2(&full);
    let dec_full = decode_plugin_descriptor_v2(&enc_full, p)?;
    let full_addr = u64::try_from(enc_full.as_ptr().expose_provenance()).unwrap_or(0);
    // SAFETY: `enc_full` is a live `OLANGDYN\x02` byte buffer in memory.
    let dec_from_ptr = unsafe { read_plugin_descriptor_from_addr(full_addr, p) }?;
    check(
        dec_full == full && dec_from_ptr == full && !format!("{dec_full:?}").is_empty(),
        "full OLANGDYN\\x02 round-trip",
    )?;

    let minimal = ParsedPluginDescriptorV2 {
        ffi_safety: PluginFfiSafety::UsesUnsafeFfi,
        implements_interfaces: Vec::new(),
        exported_units: Vec::new(),
        imported_units: Vec::new(),
        stackmap_section: None,
        eh_frame_section: None,
        backtrace_sites_section: None,
        closure_code_table: None,
        global_roots: Vec::new(),
        initializer_addr: None,
    };
    let enc_min = encode_plugin_descriptor_v2(&minimal);
    check(
        decode_plugin_descriptor_v2(&enc_min, p)? == minimal && minimal != full,
        "minimal OLANGDYN\\x02 round-trip",
    )?;
    exercise_descriptor_corruption_cases(&enc_full, &enc_min, p)
}

/// Verifies that every malformed `OLANGDYN\x02` header/body mutation is rejected cleanly without panic.
///
/// # Arguments
/// * `enc_full` - Valid encoded full descriptor.
/// * `enc_min` - Valid encoded minimal descriptor.
/// * `p` - Diagnostic plugin path.
///
/// # Errors
/// Returns [`OlangError`] if any malformed input is accepted.
pub(super) fn exercise_descriptor_corruption_cases(
    enc_full: &[u8],
    enc_min: &[u8],
    p: &Path,
) -> OlangResult<()> {
    check(
        decode_plugin_descriptor_v2(b"short", p).is_err(),
        "short slice",
    )?;
    let mut bad_magic = enc_min.to_vec();
    if let Some(s) = bad_magic.get_mut(..8) {
        s.copy_from_slice(b"BADMAGIC");
    }
    let mut bad_ver = enc_min.to_vec();
    if let Some(b) = bad_ver.get_mut(8) {
        *b = 0x99;
    }
    let mut bad_safety = enc_min.to_vec();
    if let Some(b) = bad_safety.get_mut(9) {
        *b = 7;
    }
    let mut bad_flags = enc_min.to_vec();
    if let Some(s) = bad_flags.get_mut(10..12) {
        s.copy_from_slice(&0x8000_u16.to_le_bytes());
    }
    let mut bad_len = enc_min.to_vec();
    if let Some(s) = bad_len.get_mut(12..16) {
        s.copy_from_slice(&8_u32.to_le_bytes());
    }
    let mut trailing = enc_min.to_vec();
    trailing.push(0xEE);
    let trailing = patch_desc_len(trailing);
    let oversized = vec![0_u8; 16 * 1024 * 1024 + 1];

    for bad in [
        bad_magic.as_slice(),
        bad_ver.as_slice(),
        bad_safety.as_slice(),
        bad_flags.as_slice(),
        bad_len.as_slice(),
        trailing.as_slice(),
        oversized.as_slice(),
        enc_full.get(..20).unwrap_or_default(),
    ] {
        check(
            decode_plugin_descriptor_v2(bad, p).is_err(),
            "corrupted header descriptor rejected",
        )?;
    }
    for body_bad in build_body_bound_corruption_vectors(enc_full) {
        check(
            decode_plugin_descriptor_v2(&body_bad, p).is_err(),
            "corrupted body descriptor rejected",
        )?;
    }

    // SAFETY: Testing `read_plugin_descriptor_from_addr` on null and 16+ byte buffers.
    unsafe {
        check(
            read_plugin_descriptor_from_addr(0, p).is_err()
                && read_plugin_descriptor_from_addr(
                    u64::try_from(bad_magic.as_ptr().expose_provenance()).unwrap_or(0),
                    p,
                )
                .is_err()
                && read_plugin_descriptor_from_addr(
                    u64::try_from(bad_ver.as_ptr().expose_provenance()).unwrap_or(0),
                    p,
                )
                .is_err()
                && read_plugin_descriptor_from_addr(
                    u64::try_from(bad_len.as_ptr().expose_provenance()).unwrap_or(0),
                    p,
                )
                .is_err(),
            "read_plugin_descriptor_from_addr error branches",
        )?;
    }
    Ok(())
}

/// Exercises the 4 phantom typestates (`RawPluginPath` -> `VerifiedPluginHeader` -> `RegisteredPluginSections`
/// -> `InitializedPlugin`), section registration, and all policy/digest/initializer rejection paths.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_dynlink_typestates_and_all_policy_rejections() -> OlangResult<()> {
    let double = InMemoryDynlinkDouble::new();
    let reg = DynlinkRegistry::with_empty_main_units(DynlinkPolicyConfig {
        safety_policy: DynlinkSafetyPolicy::ForbidUnsafeModules,
        legacy_policy: LegacyUnverifiedPluginPolicy::ForbidLegacyWithoutDescriptor,
        allowed_units: DynlinkAllowedUnitsPolicy::DefaultAvailable,
    });
    let std_sha = compute_interface_sha256_tag("Stdlib", b"test");
    reg.register_main_unit("Stdlib", std_sha);
    reg.register_main_unit("Stdlib", std_sha);
    let api_sha = compute_interface_sha256_tag("HostApi", b"v1");
    reg.register_public_interface("HostApi", Some(api_sha));

    // 1. NUL path & missing plugin -> CannotOpenDynamicLibrary.
    check(
        RawPluginPath::new(&double, "bad\0.cmxs", DynlibSymbolVisibility::GlobalPublic)
            .open_and_verify_with_registry(&reg)
            .is_err()
            && RawPluginPath::new(&double, "/no.cmxs", DynlibSymbolVisibility::GlobalPublic)
                .open_and_verify_with_registry(&reg)
                .is_err(),
        "NUL and missing plugin rejected",
    )?;

    // 2. Legacy without descriptor rejected under ForbidLegacyWithoutDescriptor & ForbidUnsafeModules.
    double.register_plugin(
        "/legacy.cmxs",
        VirtualDynlibImage {
            symbols: BTreeMap::new(),
            sections: PluginLoadedSections {
                text: LoadedSectionRange {
                    virtual_addr: 0,
                    byte_len: 0,
                },
                stackmaps: None,
                eh_frame: None,
            },
        },
    );
    check(
        RawPluginPath::new(
            &double,
            "/legacy.cmxs",
            DynlibSymbolVisibility::LocalPrivate,
        )
        .open_and_verify_with_registry(&reg)
        .is_err()
            && double.open_count() == 0,
        "legacy without descriptor rejected & handle closed",
    )?;
    reg.set_policy(DynlinkPolicyConfig {
        safety_policy: DynlinkSafetyPolicy::ForbidUnsafeModules,
        legacy_policy: LegacyUnverifiedPluginPolicy::AllowLegacyWhenUnsafeAllowed,
        allowed_units: DynlinkAllowedUnitsPolicy::DefaultAvailable,
    });
    check(
        RawPluginPath::new(
            &double,
            "/legacy.cmxs",
            DynlibSymbolVisibility::LocalPrivate,
        )
        .open_and_verify_with_registry(&reg)
        .is_err()
            && double.open_count() == 0,
        "legacy under ForbidUnsafeModules rejected & handle closed",
    )?;

    exercise_descriptor_policy_rejections(&double, &reg, std_sha, api_sha)?;
    exercise_full_4_stage_happy_and_failing_init(&double, &reg, std_sha, api_sha)
}

/// Encodes a test `OLANGDYN\x02` descriptor whose initializer points to `fail_init_addr`.
///
/// # Arguments
/// * `safety` - [`PluginFfiSafety`] flag.
/// * `ifaces` - Public interfaces implemented.
/// * `exports` - Exported `(unit, sha256)` pairs.
/// * `imports` - Imported `(unit, sha256)` pairs.
/// * `fail_init_addr` - Trap initializer address proving policy check rejects before Stage 4.
///
/// # Returns
/// Encoded `OLANGDYN\x02` descriptor bytes.
pub(super) fn encode_trap_descriptor(
    safety: PluginFfiSafety,
    ifaces: Vec<String>,
    exports: Vec<(String, [u8; 32])>,
    imports: Vec<(String, [u8; 32])>,
    fail_init_addr: u64,
) -> Vec<u8> {
    encode_plugin_descriptor_v2(&ParsedPluginDescriptorV2 {
        ffi_safety: safety,
        implements_interfaces: ifaces,
        exported_units: exports,
        imported_units: imports,
        stackmap_section: None,
        eh_frame_section: None,
        backtrace_sites_section: None,
        closure_code_table: None,
        global_roots: Vec::new(),
        initializer_addr: Some(fail_init_addr),
    })
}

/// Builds the 7 `(virtual_path, visibility, encoded_descriptor)` policy-rejection test cases.
///
/// # Arguments
/// * `std_sha` - Registered `Stdlib` SHA-256 digest.
/// * `api_sha` - Expected `HostApi` SHA-256 digest.
/// * `faddr` - Trap initializer address proving rejection happens before Stage 4.
///
/// # Returns
/// Vector of `(path, visibility, descriptor_bytes)` cases.
pub(super) fn build_rejection_descriptor_cases(
    std_sha: [u8; 32],
    api_sha: [u8; 32],
    faddr: u64,
) -> Vec<(&'static str, DynlibSymbolVisibility, Vec<u8>)> {
    let wrong_sha = [0xEE_u8; 32];
    let g_pub = DynlibSymbolVisibility::GlobalPublic;
    let l_priv = DynlibSymbolVisibility::LocalPrivate;
    let pure = PluginFfiSafety::PureSafeOcaml;
    vec![
        (
            "/unsafe.cmxs",
            g_pub,
            encode_trap_descriptor(
                PluginFfiSafety::UsesUnsafeFfi,
                vec![],
                vec![],
                vec![],
                faddr,
            ),
        ),
        (
            "/priv_iface1.cmxs",
            l_priv,
            encode_trap_descriptor(pure, vec![String::from("HostApi")], vec![], vec![], faddr),
        ),
        (
            "/priv_iface2.cmxs",
            l_priv,
            encode_trap_descriptor(
                pure,
                vec![],
                vec![(String::from("HostApi"), api_sha)],
                vec![],
                faddr,
            ),
        ),
        (
            "/unavail_imp.cmxs",
            g_pub,
            encode_trap_descriptor(
                pure,
                vec![],
                vec![],
                vec![(String::from("MissingUnit"), std_sha)],
                faddr,
            ),
        ),
        (
            "/bad_imp_sha.cmxs",
            g_pub,
            encode_trap_descriptor(
                pure,
                vec![],
                vec![],
                vec![(String::from("Stdlib"), wrong_sha)],
                faddr,
            ),
        ),
        (
            "/dup_exp_conflict.cmxs",
            l_priv,
            encode_trap_descriptor(
                pure,
                vec![],
                vec![
                    (String::from("DupU"), std_sha),
                    (String::from("DupU"), wrong_sha),
                ],
                vec![],
                faddr,
            ),
        ),
        (
            "/bad_public_iface_sha.cmxs",
            g_pub,
            encode_trap_descriptor(
                pure,
                vec![],
                vec![(String::from("HostApi"), wrong_sha)],
                vec![],
                faddr,
            ),
        ),
    ]
}

/// Registers virtual `OLANGDYN\x02` plugins testing `UnsafeFile`, `PrivateLibraryCannotImplementInterface`,
/// `UnavailableUnit`, `InconsistentImport`, and `InconsistentImplementation` rejections prior to initialization.
///
/// # Arguments
/// * `double` - [`InMemoryDynlinkDouble`].
/// * `reg` - Hermetic [`DynlinkRegistry`].
/// * `std_sha` - Registered `Stdlib` SHA-256 digest.
/// * `api_sha` - Expected `HostApi` SHA-256 digest.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_descriptor_policy_rejections(
    double: &InMemoryDynlinkDouble,
    reg: &DynlinkRegistry,
    std_sha: [u8; 32],
    api_sha: [u8; 32],
) -> OlangResult<()> {
    let fail_fn: extern "C" fn(*mut CamlDomainState) = synthetic_plugin_init_fail;
    // SAFETY: Function pointer and `usize` share identical representation on all targets.
    let faddr =
        u64::try_from(unsafe { ptr::from_ref(&fail_fn).cast::<usize>().read() }).unwrap_or(0);
    let cases = build_rejection_descriptor_cases(std_sha, api_sha, faddr);
    let empty_sec = PluginLoadedSections {
        text: LoadedSectionRange {
            virtual_addr: 0,
            byte_len: 0,
        },
        stackmaps: None,
        eh_frame: None,
    };
    for (vpath, vis, bytes) in &cases {
        let addr = u64::try_from(bytes.as_ptr().expose_provenance()).unwrap_or(0);
        double.register_plugin(
            *vpath,
            VirtualDynlibImage {
                symbols: BTreeMap::from([(String::from(PLUGIN_DESCRIPTOR_SYMBOL), addr)]),
                sections: empty_sec,
            },
        );
        check(
            load_verified_plugin(double, reg, Path::new(vpath), *vis).is_err()
                && double.open_count() == 0,
            vpath,
        )?;
    }
    exercise_prohibited_unit_sandboxing(double, reg, std_sha, faddr)
}

/// Verifies `DynlinkAllowedUnitsPolicy::Prohibit` rejects prohibited exports and imports prior to initialization.
///
/// # Arguments
/// * `double` - [`InMemoryDynlinkDouble`].
/// * `reg` - Hermetic [`DynlinkRegistry`].
/// * `std_sha` - Registered `Stdlib` SHA-256 digest.
/// * `fail_init_addr` - Trap initializer address proving rejection happens before Stage 4.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_prohibited_unit_sandboxing(
    double: &InMemoryDynlinkDouble,
    reg: &DynlinkRegistry,
    std_sha: [u8; 32],
    fail_init_addr: u64,
) -> OlangResult<()> {
    reg.set_policy(DynlinkPolicyConfig {
        safety_policy: DynlinkSafetyPolicy::ForbidUnsafeModules,
        legacy_policy: LegacyUnverifiedPluginPolicy::AllowLegacyWhenUnsafeAllowed,
        allowed_units: DynlinkAllowedUnitsPolicy::Prohibit(BTreeSet::from([
            String::from("BlockedExp"),
            String::from("Stdlib"),
        ])),
    });
    let b_exp = encode_plugin_descriptor_v2(&ParsedPluginDescriptorV2 {
        ffi_safety: PluginFfiSafety::PureSafeOcaml,
        implements_interfaces: Vec::new(),
        exported_units: vec![(String::from("BlockedExp"), std_sha)],
        imported_units: Vec::new(),
        stackmap_section: None,
        eh_frame_section: None,
        backtrace_sites_section: None,
        closure_code_table: None,
        global_roots: Vec::new(),
        initializer_addr: Some(fail_init_addr),
    });
    let b_imp = encode_plugin_descriptor_v2(&ParsedPluginDescriptorV2 {
        ffi_safety: PluginFfiSafety::PureSafeOcaml,
        implements_interfaces: Vec::new(),
        exported_units: Vec::new(),
        imported_units: vec![(String::from("Stdlib"), std_sha)],
        stackmap_section: None,
        eh_frame_section: None,
        backtrace_sites_section: None,
        closure_code_table: None,
        global_roots: Vec::new(),
        initializer_addr: Some(fail_init_addr),
    });
    for (p, buf) in [("/b_exp.cmxs", &b_exp), ("/b_imp.cmxs", &b_imp)] {
        let addr = u64::try_from(buf.as_ptr().expose_provenance()).unwrap_or(0);
        double.register_plugin(
            p,
            VirtualDynlibImage {
                symbols: BTreeMap::from([(String::from(PLUGIN_DESCRIPTOR_SYMBOL), addr)]),
                sections: PluginLoadedSections {
                    text: LoadedSectionRange {
                        virtual_addr: 0,
                        byte_len: 0,
                    },
                    stackmaps: None,
                    eh_frame: None,
                },
            },
        );
        check(
            load_verified_plugin(
                double,
                reg,
                Path::new(p),
                DynlibSymbolVisibility::GlobalPublic,
            )
            .is_err(),
            "prohibited export/import rejected",
        )?;
    }
    reg.set_policy(DynlinkPolicyConfig::default());
    Ok(())
}

/// Exercises a complete 4-stage verified load (stackmaps, `.eh_frame`, `OLANGBTS`, closure table, global roots,
/// initializer execution), duplicate `ModuleAlreadyLoaded` rejection, and failing-initializer rollback.
///
/// # Arguments
/// * `double` - [`InMemoryDynlinkDouble`].
/// * `reg` - Hermetic [`DynlinkRegistry`].
/// * `std_sha` - Registered `Stdlib` SHA-256 digest.
/// * `api_sha` - Expected `HostApi` SHA-256 digest.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_full_4_stage_happy_and_failing_init(
    double: &InMemoryDynlinkDouble,
    reg: &DynlinkRegistry,
    std_sha: [u8; 32],
    api_sha: [u8; 32],
) -> OlangResult<()> {
    let bts_bytes = PLUGIN_STATIC_BTS_ONCE.get_or_init(|| {
        encode_backtrace_sites_bytes(&[EncodedBacktraceSite {
            pc_start: 0x0077_8800,
            pc_span: 32,
            inline_depth: 0,
            kind: BacktraceSiteKind::PhysicalCall,
            filename: String::from("plugin_host_api.ml"),
            defname: String::from("HostApi__run"),
            line: 42,
            start_col: 4,
            end_col: 18,
        }])
    });
    PLUGIN_STATIC_ROOT_SLOT.store(RuntimeValue::UNIT.raw().cast_signed(), Ordering::Release);
    let root_addr =
        u64::try_from(PLUGIN_STATIC_ROOT_SLOT.as_ptr().expose_provenance()).unwrap_or(0);
    let clos_fn: extern "C" fn(*mut CamlDomainState, i64) -> i64 = synthetic_plugin_closure_fn;
    // SAFETY: Extracting code address of `synthetic_plugin_closure_fn`.
    let clos_addr =
        u64::try_from(unsafe { ptr::from_ref(&clos_fn).cast::<usize>().read() }).unwrap_or(0);
    let init_ok: extern "C" fn(*mut CamlDomainState) = synthetic_plugin_init_ok;
    // SAFETY: Extracting code address of `synthetic_plugin_init_ok`.
    let init_ok_addr =
        u64::try_from(unsafe { ptr::from_ref(&init_ok).cast::<usize>().read() }).unwrap_or(0);

    let sm_range = LoadedSectionRange {
        virtual_addr: u64::try_from(PLUGIN_STATIC_STACKMAP_HDR.as_ptr().expose_provenance())
            .unwrap_or(0),
        byte_len: PLUGIN_STATIC_STACKMAP_HDR.len(),
    };
    let eh_range = LoadedSectionRange {
        virtual_addr: u64::try_from(PLUGIN_STATIC_EH_DUMMY.as_ptr().expose_provenance())
            .unwrap_or(0),
        byte_len: PLUGIN_STATIC_EH_DUMMY.len(),
    };
    let bts_range = LoadedSectionRange {
        virtual_addr: u64::try_from(bts_bytes.as_ptr().expose_provenance()).unwrap_or(0),
        byte_len: bts_bytes.len(),
    };
    let code_dig = [0xAB_u8; 16];
    let desc_bytes = encode_plugin_descriptor_v2(&ParsedPluginDescriptorV2 {
        ffi_safety: PluginFfiSafety::PureSafeOcaml,
        implements_interfaces: vec![String::from("HostApi")],
        exported_units: vec![(String::from("HostApi"), api_sha)],
        imported_units: vec![(String::from("Stdlib"), std_sha)],
        stackmap_section: Some(sm_range),
        eh_frame_section: Some(eh_range),
        backtrace_sites_section: Some(bts_range),
        closure_code_table: Some((code_dig, vec![clos_addr])),
        global_roots: vec![root_addr],
        initializer_addr: None,
    });
    let desc_addr = u64::try_from(desc_bytes.as_ptr().expose_provenance()).unwrap_or(0);
    double.register_plugin(
        "/host_api.cmxs",
        VirtualDynlibImage {
            symbols: BTreeMap::from([
                (String::from(PLUGIN_DESCRIPTOR_SYMBOL), desc_addr),
                (String::from(PLUGIN_INIT_SYMBOL_V2), init_ok_addr),
                (
                    String::from(PLUGIN_BACKTRACE_SITES_SYMBOL),
                    bts_range.virtual_addr,
                ),
            ]),
            sections: PluginLoadedSections {
                text: LoadedSectionRange {
                    virtual_addr: clos_addr,
                    byte_len: 16,
                },
                stackmaps: Some(sm_range),
                eh_frame: Some(eh_range),
            },
        },
    );
    let _ = MarshalCodeDigest::new(code_dig);
    let host_res = verify_host_api_4_stage_transitions(double, reg, api_sha, clos_addr, eh_range);
    // SAFETY: Unregistering `PLUGIN_STATIC_ROOT_SLOT` after verifying plugin global-root registration.
    unsafe {
        caml_remove_global_root(PLUGIN_STATIC_ROOT_SLOT.as_ptr());
    }
    host_res?;
    exercise_duplicate_and_failing_plugin_init(double, reg)
}

/// Steps explicitly through `RawPluginPath` -> `VerifiedPluginHeader` -> `RegisteredPluginSections` -> `InitializedPlugin`.
///
/// # Arguments
/// * `double` - [`InMemoryDynlinkDouble`].
/// * `reg` - Hermetic [`DynlinkRegistry`].
/// * `api_sha` - Expected `HostApi` SHA-256 digest.
/// * `clos_addr` - Registered plugin closure address.
/// * `eh_range` - Registered plugin `.eh_frame` range.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn verify_host_api_4_stage_transitions(
    double: &InMemoryDynlinkDouble,
    reg: &DynlinkRegistry,
    api_sha: [u8; 32],
    clos_addr: u64,
    eh_range: LoadedSectionRange,
) -> OlangResult<()> {
    let before_runs = VERIFIED_INIT_RUNS.load(Ordering::SeqCst);
    let stage1 = RawPluginPath::new(
        double,
        "/host_api.cmxs",
        DynlibSymbolVisibility::GlobalPublic,
    );
    check(!format!("{stage1:?}").is_empty(), "PluginLoader Debug")?;
    let stage2 = stage1.open_and_verify_with_registry(reg)?;
    check(
        stage2.handle().raw() != 0
            && stage2.loaded_sections().text.byte_len == 16
            && stage2.descriptor().is_some(),
        "VerifiedPluginHeader accessors",
    )?;
    let stage3 = stage2.register_sections();
    check(
        stage3.handle().raw() != 0,
        "RegisteredPluginSections::handle",
    )?;
    let stage4 = stage3.run_initializers_with_registry(reg)?;
    check(
        VERIFIED_INIT_RUNS.load(Ordering::SeqCst) == before_runs.saturating_add(1)
            && stage4.handle().raw() != 0
            && stage4.loaded_units() == [String::from("HostApi")]
            && decode_string_list_rv(RuntimeValue::from_raw(
                stage4.to_ocaml_unit_list_bits().cast_unsigned(),
            )) == vec![String::from("HostApi")]
            && reg.lookup_unit_digest("HostApi") == Some(api_sha)
            && is_registered_code_pointer(clos_addr)
            && registered_plugin_eh_frame_ranges().contains(&eh_range)
            && resolve_backtrace_debug_entry(0x0077_8804, 0).is_some(),
        "4-stage verified load registered stackmap/eh_frame/OLANGBTS/code_digest/root and ran init",
    )?;
    record_plugin_eh_frame_range(eh_range);
    record_plugin_eh_frame_range(LoadedSectionRange {
        virtual_addr: 0x1000,
        byte_len: 0,
    });
    record_plugin_eh_frame_range(LoadedSectionRange {
        virtual_addr: 0,
        byte_len: 0,
    });
    Ok(())
}

/// Verifies duplicate `GlobalPublic` `ModuleAlreadyLoaded` rejection and failing-initializer unit rollback.
///
/// # Arguments
/// * `double` - [`InMemoryDynlinkDouble`].
/// * `reg` - Hermetic [`DynlinkRegistry`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_duplicate_and_failing_plugin_init(
    double: &InMemoryDynlinkDouble,
    reg: &DynlinkRegistry,
) -> OlangResult<()> {
    check(
        load_verified_plugin(
            double,
            reg,
            Path::new("/host_api.cmxs"),
            DynlibSymbolVisibility::GlobalPublic,
        )
        .is_err(),
        "duplicate GlobalPublic load rejected with ModuleAlreadyLoaded",
    )?;

    // Failing initializer returns `LibraryModuleInitializersFailed` without committing unit.
    let init_fail: extern "C" fn(*mut CamlDomainState) = synthetic_plugin_init_fail;
    // SAFETY: Extracting code address of `synthetic_plugin_init_fail`.
    let init_fail_addr =
        u64::try_from(unsafe { ptr::from_ref(&init_fail).cast::<usize>().read() }).unwrap_or(0);
    let boom_sha = compute_interface_sha256_tag("BoomPlugin", b"v1");
    let boom_desc = encode_plugin_descriptor_v2(&ParsedPluginDescriptorV2 {
        ffi_safety: PluginFfiSafety::PureSafeOcaml,
        implements_interfaces: Vec::new(),
        exported_units: vec![(String::from("BoomPlugin"), boom_sha)],
        imported_units: Vec::new(),
        stackmap_section: None,
        eh_frame_section: None,
        backtrace_sites_section: None,
        closure_code_table: None,
        global_roots: Vec::new(),
        initializer_addr: Some(init_fail_addr),
    });
    double.register_plugin(
        "/boom.cmxs",
        VirtualDynlibImage {
            symbols: BTreeMap::from([(
                String::from(PLUGIN_DESCRIPTOR_SYMBOL),
                u64::try_from(boom_desc.as_ptr().expose_provenance()).unwrap_or(0),
            )]),
            sections: PluginLoadedSections {
                text: LoadedSectionRange {
                    virtual_addr: 0,
                    byte_len: 0,
                },
                stackmaps: None,
                eh_frame: None,
            },
        },
    );
    let boom_res = load_verified_plugin(
        double,
        reg,
        Path::new("/boom.cmxs"),
        DynlibSymbolVisibility::GlobalPublic,
    );
    check(
        boom_res.is_err() && reg.lookup_unit_digest("BoomPlugin").is_none(),
        "failing initializer caught and exported unit rolled back",
    )?;
    exercise_dynlink_section_and_visibility_edges(double, reg)
}

/// Builds the 3 `(main_collision, dup_same_export, private_edge)` encoded `OLANGDYN\x02` descriptors.
///
/// # Arguments
/// * `std_sha` - Registered `Stdlib` SHA-256 digest.
///
/// # Returns
/// Tuple `(main_coll_bytes, dup_same_bytes, priv_edge_bytes)`.
pub(super) fn build_edge_case_plugin_descriptors(std_sha: [u8; 32]) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let main_coll = encode_plugin_descriptor_v2(&ParsedPluginDescriptorV2 {
        ffi_safety: PluginFfiSafety::PureSafeOcaml,
        implements_interfaces: Vec::new(),
        exported_units: vec![(String::from("Stdlib"), std_sha)],
        imported_units: Vec::new(),
        stackmap_section: None,
        eh_frame_section: None,
        backtrace_sites_section: None,
        closure_code_table: None,
        global_roots: Vec::new(),
        initializer_addr: None,
    });
    let dup_sha = compute_interface_sha256_tag("DupSame", b"1");
    let dup_same = encode_plugin_descriptor_v2(&ParsedPluginDescriptorV2 {
        ffi_safety: PluginFfiSafety::PureSafeOcaml,
        implements_interfaces: Vec::new(),
        exported_units: vec![
            (String::from("DupSame"), dup_sha),
            (String::from("DupSame"), dup_sha),
        ],
        imported_units: Vec::new(),
        stackmap_section: Some(LoadedSectionRange {
            virtual_addr: 0,
            byte_len: 8,
        }),
        eh_frame_section: None,
        backtrace_sites_section: Some(LoadedSectionRange {
            virtual_addr: 0x1000,
            byte_len: 8,
        }),
        closure_code_table: None,
        global_roots: vec![0],
        initializer_addr: None,
    });
    let priv_edge = encode_plugin_descriptor_v2(&ParsedPluginDescriptorV2 {
        ffi_safety: PluginFfiSafety::PureSafeOcaml,
        implements_interfaces: Vec::new(),
        exported_units: vec![(String::from("PrivOnly"), dup_sha)],
        imported_units: Vec::new(),
        stackmap_section: Some(LoadedSectionRange {
            virtual_addr: 0x1000,
            byte_len: 8,
        }),
        eh_frame_section: None,
        backtrace_sites_section: Some(LoadedSectionRange {
            virtual_addr: 0,
            byte_len: 32,
        }),
        closure_code_table: None,
        global_roots: Vec::new(),
        initializer_addr: None,
    });
    (main_coll, dup_same, priv_edge)
}

/// Covers duplicate identical exports, `main_digests` collision, and `LocalPrivate` descriptor/section boundary guards.
///
/// # Arguments
/// * `double` - [`InMemoryDynlinkDouble`].
/// * `reg` - Hermetic [`DynlinkRegistry`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_dynlink_section_and_visibility_edges(
    double: &InMemoryDynlinkDouble,
    reg: &DynlinkRegistry,
) -> OlangResult<()> {
    let std_sha = reg.lookup_unit_digest("Stdlib").unwrap_or([0; 32]);
    let (main_coll, dup_same, priv_edge) = build_edge_case_plugin_descriptors(std_sha);
    let zero_text_sec = PluginLoadedSections {
        text: LoadedSectionRange {
            virtual_addr: 0x1000,
            byte_len: 0,
        },
        stackmaps: None,
        eh_frame: None,
    };
    double.register_plugin(
        "/main_coll.cmxs",
        VirtualDynlibImage {
            symbols: BTreeMap::from([(
                String::from(PLUGIN_DESCRIPTOR_SYMBOL),
                u64::try_from(main_coll.as_ptr().expose_provenance()).unwrap_or(0),
            )]),
            sections: zero_text_sec,
        },
    );
    double.register_plugin(
        "/dup_same.cmxs",
        VirtualDynlibImage {
            symbols: BTreeMap::from([
                (
                    String::from(PLUGIN_DESCRIPTOR_SYMBOL),
                    u64::try_from(dup_same.as_ptr().expose_provenance()).unwrap_or(0),
                ),
                (String::from(PLUGIN_BACKTRACE_SITES_SYMBOL), 0),
                (String::from(PLUGIN_INIT_SYMBOL_V2), 0),
            ]),
            sections: zero_text_sec,
        },
    );
    double.register_plugin(
        "/priv_edge.cmxs",
        VirtualDynlibImage {
            symbols: BTreeMap::from([(
                String::from(PLUGIN_DESCRIPTOR_SYMBOL),
                u64::try_from(priv_edge.as_ptr().expose_provenance()).unwrap_or(0),
            )]),
            sections: zero_text_sec,
        },
    );
    check(
        load_verified_plugin(
            double,
            reg,
            Path::new("/main_coll.cmxs"),
            DynlibSymbolVisibility::GlobalPublic,
        )
        .is_err()
            && load_verified_plugin(
                double,
                reg,
                Path::new("/dup_same.cmxs"),
                DynlibSymbolVisibility::GlobalPublic,
            )
            .is_ok()
            && load_verified_plugin(
                double,
                reg,
                Path::new("/priv_edge.cmxs"),
                DynlibSymbolVisibility::LocalPrivate,
            )
            .is_ok(),
        "main_digests collision, duplicate same-SHA export, and LocalPrivate descriptor edges",
    )
}

/// Covers all 11 `DynlinkErrorKind` encoders, FFI primitives, `HostDynamicLibraryAdapter`, and cleanup.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_dynlink_ffi_dispatch_and_host_ops() -> OlangResult<()> {
    let all_kinds = [
        DynlinkErrorKind::UnsafeFile,
        DynlinkErrorKind::NotABytecodeFile(String::from("a.cmxs")),
        DynlinkErrorKind::InconsistentImport(String::from("Stdlib")),
        DynlinkErrorKind::UnavailableUnit(String::from("Unix")),
        DynlinkErrorKind::LinkingError {
            file: String::from("a.cmxs"),
            detail: String::from("sym"),
        },
        DynlinkErrorKind::CorruptedInterface(String::from("a.cmi")),
        DynlinkErrorKind::CannotOpenDynamicLibrary(String::from("dlopen err")),
        DynlinkErrorKind::LibraryModuleInitializersFailed(String::from("Failure")),
        DynlinkErrorKind::InconsistentImplementation(String::from("ModA")),
        DynlinkErrorKind::ModuleAlreadyLoaded(String::from("ModA")),
        DynlinkErrorKind::PrivateLibraryCannotImplementInterface(String::from("Api")),
    ];
    for kind in &all_kinds {
        let _ = encode_dynlink_error_ocaml_rv(kind);
        check(
            !format_dynlink_error_tag(kind).is_empty(),
            "format_dynlink_error_tag",
        )?;
    }
    let non_obj_pkt = RuntimeValue::from_raw(mk_blk(0, &[ti(0)]).cast_unsigned());
    let int_arg_pkt =
        alloc_exn_packet_named("Failure", &[RuntimeValue::from_i64_wrapping(42).raw()]);
    check(
        format_caught_exn_summary(RuntimeValue::UNIT) == "<immediate-exn>"
            && format_caught_exn_summary(alloc_exn_packet_named("Not_found", &[])) == "Not_found"
            && format_caught_exn_summary(non_obj_pkt) == "Exn"
            && format_caught_exn_summary(int_arg_pkt) == "Failure",
        "format_caught_exn_summary immediate, nullary, non-object, and non-string arg",
    )?;
    let non_dyn = OlangError::RuntimeFault {
        subsystem: "dyn",
        reason: String::from("other"),
    };
    let dyn_err = OlangError::DynlinkError {
        plugin_path: PathBuf::from("/p"),
        kind: DynlinkErrorKind::UnsafeFile,
    };
    check(
        matches!(
            extract_dynlink_error_kind(&non_dyn),
            DynlinkErrorKind::CannotOpenDynamicLibrary(_)
        ) && extract_dynlink_error_kind(&dyn_err) == DynlinkErrorKind::UnsafeFile,
        "extract_dynlink_error_kind both arms",
    )?;

    // Test `raise_dynlink_error` both before and after registering `"Dynlink_error"`.
    let _ = expect_exn("raise_dynlink_error Failure fallback", || {
        raise_dynlink_error(&DynlinkErrorKind::UnsafeFile);
    })?;
    let ctor_val = mk_blk(248, &[mk_str("Dynlink.Error"), ti(999)]);
    // SAFETY: Registering extensible exception constructor under `"Dynlink_error"`.
    unsafe {
        let _ = caml_register_named_value(mk_str("Dynlink_error"), ctor_val);
    }
    let _ = expect_exn("raise_dynlink_error structured Dynlink_error", || {
        raise_dynlink_error(&DynlinkErrorKind::InconsistentImport(String::from("Foo")));
    })?;

    exercise_dynlink_prim_dispatch_and_host_loader()
}

/// Exercises `dispatch_dynlink_prim_with_port`, `dispatch_dynlink_prim`, and `host_dynamic_library_ops`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_dynlink_prim_dispatch_and_host_loader() -> OlangResult<()> {
    let double = InMemoryDynlinkDouble::new();
    let reg = DynlinkRegistry::new();
    double.register_plugin(
        "/ok_legacy.cmxs",
        VirtualDynlibImage {
            symbols: BTreeMap::new(),
            sections: PluginLoadedSections {
                text: LoadedSectionRange {
                    virtual_addr: 0,
                    byte_len: 0,
                },
                stackmaps: None,
                eh_frame: None,
            },
        },
    );
    let list_arg = encode_string_list_bits(&[String::from("Stdlib")]);
    for (p, args) in [
        ("caml_dynlink_is_native", vec![ti(0)]),
        (
            "caml_dynlink_load_shared",
            vec![
                mk_str("/ok_legacy.cmxs"),
                RuntimeValue::TRUE.raw().cast_signed(),
            ],
        ),
        (
            "caml_dynlink_load_shared",
            vec![
                mk_str("/ok_legacy.cmxs"),
                RuntimeValue::FALSE.raw().cast_signed(),
            ],
        ),
        ("caml_dynlink_get_main_units", vec![ti(0)]),
        ("caml_dynlink_public_dynamically_loaded_units", vec![ti(0)]),
        (
            "caml_dynlink_allow_unsafe_modules",
            vec![RuntimeValue::FALSE.raw().cast_signed()],
        ),
        ("caml_dynlink_set_allowed_units", vec![list_arg]),
        ("caml_dynlink_prohibit_units", vec![list_arg]),
        ("caml_dynlink_default_available_units", vec![ti(0)]),
        (
            "caml_dynlink_register_main_unit",
            vec![mk_str("CustomMain1"), mk_bytes(&[0x11; 32])],
        ),
        (
            "caml_dynlink_register_main_unit",
            vec![mk_str("CustomMain2"), mk_str("short_salt")],
        ),
    ] {
        check(
            dispatch_dynlink_prim_with_port(p, &args, &double, &reg).is_some(),
            p,
        )?;
    }
    check(
        dispatch_dynlink_prim_with_port("caml_unknown", &[], &double, &reg).is_none(),
        "unknown dynlink prim returns None",
    )?;
    let _ = expect_exn("load_shared NUL path", || {
        let _ = dispatch_dynlink_prim_with_port(
            "caml_dynlink_load_shared",
            &[mk_bytes(b"a\0b"), ti(0)],
            &double,
            &reg,
        );
    })?;
    exercise_global_dynlink_host_loader()
}

/// Exercises `global_dynlink_registry`, `check_dlclose_status`, and `HostDynamicLibraryAdapter`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_global_dynlink_host_loader() -> OlangResult<()> {
    register_main_program_unit(
        "Phase2dUnit",
        compute_interface_sha256_tag("Phase2dUnit", b"1"),
    );
    set_dynlink_policy(DynlinkPolicyConfig::default());
    check(
        current_dynlink_policy() == DynlinkPolicyConfig::default()
            && global_dynlink_registry()
                .lookup_unit_digest("Phase2dUnit")
                .is_some()
            && dispatch_dynlink_prim("caml_dynlink_get_main_units", &[ti(0)]).is_some()
            && dispatch_unix_ext_prim("caml_totally_unknown", &[]).is_none()
            && check_dlclose_status(0).is_ok()
            && check_dlclose_status(-1).is_err(),
        "global dynlink policy, manifest, and check_dlclose_status",
    )?;
    let ops: HostDynlibOps = host_dynamic_library_ops();
    check(
        (ops.raw_open)(Path::new("bad\0path"), DynlibSymbolVisibility::LocalPrivate).is_err()
            && (ops.raw_sections)(olang_types::RawDynlibHandle::new(0)).is_err(),
        "host raw_open NUL path and raw_sections null handle error",
    )?;
    #[cfg(unix)]
    {
        #[cfg(target_vendor = "apple")]
        let sys_lib = Path::new("/usr/lib/libSystem.B.dylib");
        #[cfg(not(target_vendor = "apple"))]
        let sys_lib = Path::new("libc.so.6");
        let adapter = global_host_dynlib_adapter();
        let h = adapter.open_library(sys_lib, DynlibSymbolVisibility::LocalPrivate)?;
        check(
            (ops.raw_symbol)(olang_types::RawDynlibHandle::new(h.raw()), "bad\0sym").is_err()
                && adapter.lookup_symbol(h, "strlen").is_ok()
                && adapter.lookup_symbol(h, "__no_such_sym_999__").is_err()
                && adapter.loaded_sections(h).is_ok(),
            "HostDynamicLibraryAdapter open/symbol/sections",
        )?;
        adapter.close_library(h)?;
        let stage1 = RawPluginPath::new(adapter, sys_lib, DynlibSymbolVisibility::GlobalPublic);
        let stage4 = stage1
            .open_and_verify()?
            .register_sections()
            .run_initializers()?;
        check(
            stage4.loaded_units().is_empty(),
            "live RawPluginPath::open_and_verify & run_initializers",
        )?;
        exercise_live_compiled_c_plugin_sections(adapter)?;
    }
    #[cfg(windows)]
    exercise_live_win32_host_dynlib(&ops)?;
    let _ = HostDynamicLibraryAdapter::with_ops(ops);
    set_dynlink_policy(DynlinkPolicyConfig::default());
    Ok(())
}

/// Exercises `LoadLibraryW`, `GetProcAddress`, `host_raw_sections`, and `FreeLibrary` on Windows.
///
/// # Arguments
/// * `ops` - [`HostDynlibOps`] function table.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[cfg(windows)]
pub(super) fn exercise_live_win32_host_dynlib(ops: &HostDynlibOps) -> OlangResult<()> {
    let sys_lib = Path::new("kernel32.dll");
    let adapter = global_host_dynlib_adapter();
    check(
        adapter
            .open_library(
                Path::new("__no_such_dll_olang_999__.dll"),
                DynlibSymbolVisibility::LocalPrivate,
            )
            .is_err()
            && (ops.raw_close)(olang_types::RawDynlibHandle::new(0)).is_err(),
        "Win32 LoadLibraryW missing DLL and FreeLibrary null handle error",
    )?;
    let h = adapter.open_library(sys_lib, DynlibSymbolVisibility::LocalPrivate)?;
    check(
        (ops.raw_symbol)(olang_types::RawDynlibHandle::new(h.raw()), "bad\0sym").is_err()
            && adapter.lookup_symbol(h, "GetCurrentProcessId").is_ok()
            && adapter.lookup_symbol(h, "__no_such_sym_999__").is_err()
            && adapter.loaded_sections(h).is_ok(),
        "Win32 HostDynamicLibraryAdapter open/symbol/sections",
    )?;
    adapter.close_library(h)?;
    let stage1 = RawPluginPath::new(adapter, sys_lib, DynlibSymbolVisibility::GlobalPublic);
    let stage4 = stage1
        .open_and_verify()?
        .register_sections()
        .run_initializers()?;
    check(
        stage4.loaded_units().is_empty(),
        "Win32 live RawPluginPath::open_and_verify & run_initializers",
    )
}

/// Compiles a tiny 1-function C shared library exporting `__olang_plugin_init` and loads it via
/// [`HostDynamicLibraryAdapter`] to exercise `host_raw_sections` live `.text` image-slide resolution.
///
/// # Arguments
/// * `adapter` - [`HostDynamicLibraryAdapter`].
///
/// # Errors
/// Returns [`OlangError`] on compilation or dynamic loading failure.
#[cfg(unix)]
pub(super) fn exercise_live_compiled_c_plugin_sections(
    adapter: &HostDynamicLibraryAdapter,
) -> OlangResult<()> {
    let dir = make_temp_dir("live_c_plugin")?;
    let c_src = dir.join("mini_plugin.c");
    let so_out = dir.join("mini_plugin.so");
    fs::write(&c_src, "void __olang_plugin_init(void *ds) { (void)ds; }\n").map_err(|source| {
        OlangError::Io {
            path: c_src.clone(),
            source,
        }
    })?;
    let status = std::process::Command::new("cc")
        .args(["-shared", "-fPIC"])
        .arg(&c_src)
        .arg("-o")
        .arg(&so_out)
        .status()
        .map_err(|source| OlangError::Io {
            path: c_src.clone(),
            source,
        })?;
    check(status.success(), "cc -shared mini_plugin.so succeeded")?;
    let h = adapter.open_library(&so_out, DynlibSymbolVisibility::LocalPrivate)?;
    let secs = adapter.loaded_sections(h)?;
    adapter.close_library(h)?;
    check(
        secs.text.byte_len > 0
            && olang_rt::ffi::unix_ops::dynlink::resolve_symbol_text_range(0).byte_len == 0,
        "host_raw_sections and resolve_symbol_text_range resolved all arms",
    )
}

/// Runs the complete Phase 2D 4-stage typestate-verified `OLANGDYN\x02` `Dynlink` suite.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn run_p2d_dynlink_v2_and_host_api_suite() -> OlangResult<()> {
    super::p2d_win32_unix_bridge::verified_dynlink_typestates_policies_and_codecs_are_100_percent_covered()
}
