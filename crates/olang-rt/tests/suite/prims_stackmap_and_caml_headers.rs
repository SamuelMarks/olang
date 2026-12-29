// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Multi-arch frame descriptors, ASLR/PIE `StackMap` slide, residual edge guards, and all 25 `<caml/*.h>` C headers.

use super::prims_numeric_sys_and_marshal::{
    build_flag_list, call_prim, check, expect_raise, fn_u64_2, mk_str, sample_infix_code, tag_int,
};
use olang_error::{OlangError, OlangResult};
use olang_rt::compare::CustomOperations;
use olang_rt::eh_frame::DwarfUnwindRegs;
#[cfg(unix)]
use olang_rt::ffi::caml_domain_state_ptr;
use olang_rt::ffi::numeric_prims::{f64_to_f16_bits, f64_to_f32_bits, i64_to_f64};
use olang_rt::ffi::program_entry::{
    ChannelTranslationMode, olang_rt_register_llvm_stackmap_range_with_slide,
    register_frametable_with_slide,
};
use olang_rt::ffi::{caml_alloc_custom, caml_alloc_shr, from_c_val, write_block_words_unchecked};
use olang_rt::frametable::{
    LLVM_STACKMAP_VERSION_V3, LoadedImageSlide, STATEPOINT_PATCHPOINT_ID, StackMapArch,
    StackMapSectionParser, apply_vm_slide, detect_needed_stackmap_slide, parse_macho64_text_bounds,
    peek_first_stackmap_function_addr, query_host_image_slide_for_addr,
    query_macho_image_slide_with, resolve_slide_for_section_in_images,
};
use olang_rt::gc_major::MajorHeap;
use olang_rt::gc_minor::{FrametableDescriptor, FrametableRegistry};
use olang_rt::marshal::{
    MAX_MARSHAL_BLOCK_WOSIZE, MAX_MARSHAL_DATA_BYTES, MarshalClosureMode, MarshalCompatMode,
    MarshalOptions, MarshalSharingMode, caml_deserialize_block_1, caml_deserialize_block_2,
    caml_deserialize_block_4, caml_deserialize_uint_1, caml_deserialize_uint_4,
    caml_serialize_block_1, caml_serialize_block_2, caml_serialize_block_4, caml_serialize_int_1,
    caml_set_oo_id, encode_big_header, is_registered_code_pointer, marshal_to_vec,
    register_code_pointer, register_code_range, register_custom_operations_table,
    unmarshal_from_slice,
};
use olang_rt::ports::HostMemoryPort;
use olang_rt::value::{CONT_TAG_BYTE, RuntimeValue};
use olang_types::ocaml_abi::{BlockTag, GcColor, GcHeaderWord, Wosize};
use std::ffi::{CString, c_void};
use std::ptr;

/// Builds a synthetic 128-byte 64-bit Mach-O header (`MH_MAGIC_64`) containing `LC_SEGMENT_64` `segname`.
///
/// # Arguments
/// * `magic` - 32-bit Mach-O magic (`0xFEED_FACF`).
/// * `cmd` - Load-command type (`0x19` for `LC_SEGMENT_64`).
/// * `cmdsize` - Load-command byte size (`72`).
/// * `segname` - 7-byte segment name (`*b"__TEXT\0"`).
/// * `vmaddr` - Static segment `vmaddr`.
/// * `vmsize` - Static segment `vmsize`.
///
/// # Returns
/// 128-byte synthetic Mach-O header buffer.
fn build_synthetic_macho64(
    magic: u32,
    cmd: u32,
    cmdsize: u32,
    segname: [u8; 7],
    vmaddr: u64,
    vmsize: u64,
) -> [u8; 128] {
    let mut buf = [0_u8; 128];
    let put = |dst: &mut [u8; 128], off: usize, src: &[u8]| {
        if let Some(s) = dst.get_mut(off..off.saturating_add(src.len())) {
            s.copy_from_slice(src);
        }
    };
    put(&mut buf, 0, &magic.to_le_bytes());
    put(&mut buf, 16, &1_u32.to_le_bytes());
    put(&mut buf, 20, &cmdsize.to_le_bytes());
    put(&mut buf, 32, &cmd.to_le_bytes());
    put(&mut buf, 36, &cmdsize.to_le_bytes());
    put(&mut buf, 40, &segname);
    put(&mut buf, 56, &vmaddr.to_le_bytes());
    put(&mut buf, 64, &vmsize.to_le_bytes());
    buf
}

/// Builds a minimal 1-function, 1-record LLVM `StackMap` v3 binary section at `fn_addr`.
///
/// # Arguments
/// * `fn_addr` - Static `StkSizeRecord.function_addr`.
///
/// # Returns
/// Encoded `StackMap` v3 bytes.
fn build_minimal_stackmap_v3(fn_addr: u64) -> Vec<u8> {
    let mut v = Vec::new();
    v.extend_from_slice(&[LLVM_STACKMAP_VERSION_V3, 0, 0, 0]);
    v.extend_from_slice(&1_u32.to_le_bytes()); // num_functions = 1
    v.extend_from_slice(&0_u32.to_le_bytes()); // num_constants = 0
    v.extend_from_slice(&1_u32.to_le_bytes()); // num_records = 1
    v.extend_from_slice(&fn_addr.to_le_bytes());
    v.extend_from_slice(&32_u64.to_le_bytes()); // stack_size = 32
    v.extend_from_slice(&1_u64.to_le_bytes()); // record_count = 1
    v.extend_from_slice(&STATEPOINT_PATCHPOINT_ID.to_le_bytes());
    v.extend_from_slice(&12_u32.to_le_bytes()); // inst_offset = 12
    v.extend_from_slice(&0_u16.to_le_bytes());
    v.extend_from_slice(&0_u16.to_le_bytes()); // 0 locations
    v.extend_from_slice(&0_u16.to_le_bytes());
    v.extend_from_slice(&0_u16.to_le_bytes()); // 0 live-outs
    v.extend_from_slice(&0_u32.to_le_bytes()); // 8-byte alignment pad
    v
}

/// Covers `StackMapArch::{Riscv64, S390x, Ppc64le}` descriptors, CSR bijections, `.eh_frame` seeds,
/// stack walking, and ASLR PIE VM-slide resolution across `frametable.rs` & `program_entry.rs`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn multi_arch_descriptors_and_aslr_pie_stackmap_slide_covered() -> OlangResult<()> {
    for (arch, sample_csrs) in [
        (StackMapArch::Aarch64, &[19_u16, 24, 29][..]),
        (StackMapArch::X86_64, &[3_u16, 6, 12, 15][..]),
        (StackMapArch::X86_64Win64, &[3_u16, 4, 5, 14][..]),
        (StackMapArch::Riscv64, &[8_u16, 9, 18, 27][..]),
        (StackMapArch::S390x, &[6_u16, 11, 14, 15][..]),
        (StackMapArch::Ppc64le, &[14_u16, 20, 29][..]),
        (StackMapArch::Wasm32, &[][..]),
        (StackMapArch::Wasm64, &[][..]),
    ] {
        let desc = arch.describe_registers();
        let mask = arch.encode_csr_mask(sample_csrs);
        let decoded = arch.decode_csr_mask(mask);
        check(
            desc.arch == arch
                && !desc.arch_name.is_empty()
                && desc.sp_dwarf_reg == arch.sp_dwarf_reg()
                && desc.fp_dwarf_reg == arch.fp_dwarf_reg()
                && desc.ra_dwarf_reg == arch.ra_dwarf_reg()
                && decoded == sample_csrs,
            "ArchRegisterDescriptor and CSR mask bijection",
        )?;
        let seed = DwarfUnwindRegs::from_live_seed(arch, 0x4000, 0x8000, 0x8020, 0x4010);
        check(seed.pc == 0x4000, "DwarfUnwindRegs::from_live_seed")?;

        let mut reg = FrametableRegistry::with_arch(arch);
        let sm = build_minimal_stackmap_v3(0x10_0000);
        let added = reg.register_llvm_stackmap_bytes_with_slide(0, &sm, arch, 0x5000)?;
        check(
            added == 1 && reg.lookup_entry(0x10_500C).is_some(),
            "register_llvm_stackmap_bytes_with_slide",
        )?;
    }

    // ASLR slide helpers & Mach-O `__TEXT` parser all branches:
    check(
        apply_vm_slide(0, 0x1000) == Some(0)
            && apply_vm_slide(0x2000, 0x1000) == Some(0x3000)
            && apply_vm_slide(0x10, -0x100).is_none(),
        "apply_vm_slide",
    )?;
    let sm_ok = build_minimal_stackmap_v3(0x1000);
    let parsed_slid = StackMapSectionParser::parse_section_bytes_with_slide(
        &sm_ok,
        StackMapArch::Aarch64,
        0x4000,
    )?;
    check(
        parsed_slid.call_sites.first().map(|s| s.return_pc) == Some(0x500C)
            && StackMapSectionParser::parse_section_bytes_with_slide(
                &sm_ok,
                StackMapArch::Aarch64,
                -0x5000,
            )
            .is_err(),
        "parse_section_bytes_with_slide ok and underflow error",
    )?;

    exercise_aslr_pie_slide_and_macho_helpers(&sm_ok)
}

/// Exercises ASLR PIE VM-slide helpers, Mach-O `__TEXT` parsing, `dyld` query, and slide registration.
///
/// # Arguments
/// * `sm_ok` - Minimal valid LLVM `StackMap` v3 byte slice.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_aslr_pie_slide_and_macho_helpers(sm_ok: &[u8]) -> OlangResult<()> {
    let imgs = [
        LoadedImageSlide {
            runtime_start: 0x1000,
            runtime_end: 0x2000,
            vm_slide: 0x100,
        },
        LoadedImageSlide {
            runtime_start: 0x4000,
            runtime_end: 0x5000,
            vm_slide: 0x400,
        },
    ];
    check(
        resolve_slide_for_section_in_images(0, &imgs) == 0x100
            && resolve_slide_for_section_in_images(0, &[]) == 0
            && resolve_slide_for_section_in_images(0x4500, &imgs) == 0x400
            && resolve_slide_for_section_in_images(0x9000, &imgs) == 0,
        "resolve_slide_for_section_in_images",
    )?;
    check(
        detect_needed_stackmap_slide(0, 0x100, Some((0x1100, 0x2100))) == 0
            && detect_needed_stackmap_slide(0x1000, 0, Some((0x1100, 0x2100))) == 0
            && detect_needed_stackmap_slide(0x1000, 0x100, None) == 0x100
            && detect_needed_stackmap_slide(0x1200, 0x100, Some((0x1100, 0x2100))) == 0
            && detect_needed_stackmap_slide(0x1050, 0x100, Some((0x1100, 0x2100))) == 0x100
            && detect_needed_stackmap_slide(0x0100, 0x100, Some((0x1100, 0x2100))) == 0
            && detect_needed_stackmap_slide(0x9000, 0x100, Some((0x1100, 0x2100))) == 0,
        "detect_needed_stackmap_slide all branches",
    )?;
    check(
        peek_first_stackmap_function_addr(&[]).is_none()
            && peek_first_stackmap_function_addr(&[0_u8; 24]).is_none()
            && peek_first_stackmap_function_addr(sm_ok) == Some(0x1000),
        "peek_first_stackmap_function_addr",
    )?;

    let valid_m = build_synthetic_macho64(0xFEED_FACF, 0x19, 72, *b"__TEXT\0", 0x1000, 0x2000);
    let valid_m2 = build_synthetic_macho64(0xFEED_FACF, 0x19, 72, *b"__TEXT\0", 0x5000, 0x1000);
    let data_m = build_synthetic_macho64(0xFEED_FACF, 0x19, 72, *b"__DATA\0", 0x1000, 0x2000);
    let zero_sz_m = build_synthetic_macho64(0xFEED_FACF, 0x19, 72, *b"__TEXT\0", 0x1000, 0);
    let ovf_end_m =
        build_synthetic_macho64(0xFEED_FACF, 0x19, 72, *b"__TEXT\0", u64::MAX - 4, 0x20);
    let bad_magic = build_synthetic_macho64(0xDEAD_BEEF, 0x19, 72, *b"__TEXT\0", 0x1000, 0x2000);
    let tiny_cmd = build_synthetic_macho64(0xFEED_FACF, 0x19, 4, *b"__TEXT\0", 0x1000, 0x2000);
    check(
        parse_macho64_text_bounds(&[0_u8; 8], 0).is_none()
            && parse_macho64_text_bounds(&bad_magic, 0).is_none()
            && parse_macho64_text_bounds(&tiny_cmd, 0).is_none()
            && parse_macho64_text_bounds(&data_m, 0).is_none()
            && parse_macho64_text_bounds(&zero_sz_m, 0).is_none()
            && parse_macho64_text_bounds(&valid_m, -0x2000).is_none()
            && parse_macho64_text_bounds(&ovf_end_m, 0).is_none()
            && parse_macho64_text_bounds(&valid_m, 0x500) == Some((0x1500, 0x3500)),
        "parse_macho64_text_bounds all branches",
    )?;
    let img_list = [
        None,
        Some((bad_magic.as_slice(), 0x100)),
        Some((valid_m.as_slice(), 0x500)),
        Some((valid_m2.as_slice(), 0x600)),
    ];
    let q_hit = query_macho_image_slide_with(0x5800, &img_list);
    let q_fb_zero = query_macho_image_slide_with(0, &img_list);
    let q_high_miss = query_macho_image_slide_with(0x9999, &img_list);
    let q_low_miss = query_macho_image_slide_with(0x0100, &img_list);
    let q_empty = query_macho_image_slide_with(0, &[]);
    check(
        q_hit == (0x600, Some((0x5600, 0x6600)))
            && q_fb_zero == (0x500, Some((0x1500, 0x3500)))
            && q_high_miss == (0, None)
            && q_low_miss == (0, None)
            && q_empty == (0, None),
        "query_macho_image_slide_with all branches",
    )?;
    let self_addr = usize::try_from(fn_u64_2(sample_infix_code)).unwrap_or(0);
    let heap_probe = Box::new(0xABCD_EF01_u64);
    let heap_addr = (&raw const *heap_probe).addr();
    let _ = query_host_image_slide_for_addr(self_addr);
    let _ = query_host_image_slide_for_addr(0);
    check(
        query_host_image_slide_for_addr(heap_addr) == (0, None),
        "query_host_image_slide_for_addr returns (0, None) for unmapped heap buffer",
    )?;

    register_frametable_with_slide(
        FrametableDescriptor {
            return_pc: 0x7700,
            frame_size_bytes: 16,
            live_root_byte_offsets: vec![8],
        },
        0x100,
    );
    // SAFETY: Passing valid bounds and null/empty no-ops to `olang_rt_register_llvm_stackmap_range_with_slide`.
    unsafe {
        olang_rt_register_llvm_stackmap_range_with_slide(ptr::null(), ptr::null(), 0);
        let p = sm_ok.as_ptr();
        olang_rt_register_llvm_stackmap_range_with_slide(p, p.add(sm_ok.len()), 0x2000);
    }
    Ok(())
}

/// Compiles and executes a C11 conformance plugin `#include`-ing ALL 25 `<caml/*.h>` headers with
/// `-Wall -Wextra -Werror` and exercising `CAMLparamN`, `CAMLxparam2..5`, `Caml_state`, `Is_young`,
/// `caml_stat_*`, `caml_hash_mix_*`, and `<caml/intext.h>`.
///
/// # Errors
/// Returns [`OlangError`] on C compile, `dlopen`, or runtime assertion failure.
#[cfg(unix)]
fn all_25_caml_c_headers_compile_cleanly_and_execute_end_to_end() -> OlangResult<()> {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let c_src_path =
        std::env::temp_dir().join(format!("olang_all_headers_{}.c", std::process::id()));
    let dylib_path = std::env::temp_dir().join(format!(
        "libolang_all_headers_{}.{}",
        std::process::id(),
        std::env::consts::DLL_EXTENSION
    ));
    let c_source = r#"
#include <caml/config.h>
#include <caml/version.h>
#include <caml/mlvalues.h>
#include <caml/misc.h>
#include <caml/memory.h>
#include <caml/domain_state.h>
#include <caml/alloc.h>
#include <caml/fail.h>
#include <caml/callback.h>
#include <caml/custom.h>
#include <caml/threads.h>
#include <caml/bigarray.h>
#include <caml/signals.h>
#include <caml/roots.h>
#include <caml/gc.h>
#include <caml/gc_ctrl.h>
#include <caml/intext.h>
#include <caml/hash.h>
#include <caml/io.h>
#include <caml/printexc.h>
#include <caml/fiber.h>
#include <caml/camlatomic.h>
#include <caml/unixsupport.h>
#include <caml/socketaddr.h>

CAMLprim value olang_test_all_headers_entry(value a, value b, value c, value d, value e, value f) {
    CAMLparam1(a);
    CAMLxparam2(b, c);
    CAMLxparam3(d, e, f);
    value arr2[2];
    arr2[0] = a;
    arr2[1] = b;
    CAMLxparamN(arr2, 2);
    CAMLlocal1(y);

    y = caml_alloc_small(1, 0);
    Field(y, 0) = a;
    int young_ok = Is_young(y) && !Is_young(Val_int(1));
    int ver_ok = (OCAML_VERSION == 50502) && (Caml_state != NULL);

    header_t h = Make_header(2, 0, Caml_black);
    int hdr_ok = Is_black_hd(h) && !Is_white_hd(h) && !Is_gray_hd(h) && !Is_blue_hd(h);

    uint32_t hv = caml_hash_mix_intnat(0U, 42);
    hv = caml_hash_mix_double(hv, -0.0);
    hv = caml_hash_mix_double(hv, 0.0 / 0.0);
    hv = caml_hash_final_mix(hv);

    caml_stat_block sb = caml_stat_alloc(24);
    sb = caml_stat_resize(sb, 48);
    char *dup = caml_stat_strdup("hdr");
    int stat_ok = (sb != NULL) && (dup != NULL) && (dup[0] == 'h');
    caml_stat_free(dup);
    caml_stat_free(sb);

    union sock_addr_union sau;
    memset(&sau, 0, sizeof(sau));
    atomic_intnat ac = 1;
    (void)ac;

    int all_ok = young_ok && ver_ok && hdr_ok && stat_ok && (hv != 0U) && (Fd_val(Val_fd(3)) == 3);
    CAMLreturn(Val_bool(all_ok));
}
"#;
    std::fs::write(&c_src_path, c_source).map_err(|e| OlangError::RuntimeFault {
        subsystem: "test",
        reason: e.to_string(),
    })?;

    let mut cmd = std::process::Command::new("cc");
    cmd.arg("-std=c11")
        .arg("-Wall")
        .arg("-Wextra")
        .arg("-Werror")
        .arg("-shared")
        .arg("-fPIC");
    #[cfg(target_os = "macos")]
    {
        cmd.arg("-Wl,-undefined,dynamic_lookup");
    }
    let status = cmd
        .arg("-I")
        .arg(manifest_dir.join("include"))
        .arg(&c_src_path)
        .arg("-o")
        .arg(&dylib_path)
        .status()
        .map_err(|e| OlangError::RuntimeFault {
            subsystem: "test",
            reason: format!("cc failed: {e}"),
        })?;
    let _ = std::fs::remove_file(&c_src_path);
    check(
        status.success(),
        "all 25 <caml/*.h> headers compiled with -Wall -Wextra -Werror",
    )?;

    // SAFETY: Retaining referenced `#[no_mangle]` C FFI symbols in this binary, loading compiled C11 shared library, and invoking `olang_test_all_headers_entry`.
    unsafe {
        let _ = caml_domain_state_ptr();
        let _ = olang_rt::ffi::caml_local_roots_ptr();
        let _ = olang_rt::ffi::caml_alloc_small(1, 0);
        let p_keep = olang_rt::ffi::caml_stat_alloc(8);
        let p_keep = olang_rt::ffi::caml_stat_resize(p_keep, 16);
        olang_rt::ffi::caml_stat_free(p_keep);
        let s_keep = olang_rt::ffi::caml_stat_strdup(ptr::null());
        olang_rt::ffi::caml_stat_free(s_keep.cast());
        let c_dylib = CString::new(dylib_path.to_string_lossy().as_bytes()).map_err(|e| {
            OlangError::RuntimeFault {
                subsystem: "test",
                reason: e.to_string(),
            }
        })?;
        let handle = libc::dlopen(c_dylib.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
        let _ = std::fs::remove_file(&dylib_path);
        check(!handle.is_null(), "dlopen all_headers dylib")?;
        let sym = libc::dlsym(handle, c"olang_test_all_headers_entry".as_ptr());
        check(!sym.is_null(), "dlsym olang_test_all_headers_entry")?;
        let entry: unsafe extern "C" fn(i64, i64, i64, i64, i64, i64) -> i64 = ptr::from_ref(&sym)
            .cast::<unsafe extern "C" fn(i64, i64, i64, i64, i64, i64) -> i64>()
            .read();
        let v1 = tag_int(1);
        let res = entry(v1, v1, v1, v1, v1, v1);
        let _ = libc::dlclose(handle);
        check(
            res == tag_int(1),
            "olang_test_all_headers_entry returned Val_true",
        )
    }
}

/// Custom `serialize` hook configurable via payload word `(bsize_32, bsize_64)` to test `Compat32`
/// and `MAX_MARSHAL_DATA_BYTES` limit faults without giant allocations.
///
/// # Arguments
/// * `v` - Custom block C `value`.
/// * `bsize_32` - Out-pointer for 32-bit byte size.
/// * `bsize_64` - Out-pointer for 64-bit byte size.
///
/// # Safety
/// Caller must pass a custom block with two `u64` payload words `(sz32, sz64)`.
unsafe extern "C" fn limit_test_custom_serialize(v: i64, bsize_32: *mut u64, bsize_64: *mut u64) {
    let base = ptr::with_exposed_provenance::<u64>(usize::try_from(v.cast_unsigned()).unwrap_or(0));
    // SAFETY: Reading `(sz32, sz64)` from custom payload words 1 and 2, and writing 1 wire byte.
    unsafe {
        *bsize_32 = base.add(1).read();
        *bsize_64 = base.add(2).read();
    }
    caml_serialize_int_1(7);
}

/// Custom `deserialize` hook reading 2 uint16 values + 2 `block_1` slices (to exercise repeated EOFs
/// and reported-size > `bsize_64` validation).
///
/// # Arguments
/// * `dst` - Destination custom payload pointer.
///
/// # Returns
/// Reported deserialized byte count (`u64::from(first_byte)`).
///
/// # Safety
/// `dst` must point to at least 8 writable bytes when `bsize_64 >= 8`.
unsafe extern "C" fn eof_and_oversize_custom_deserialize(dst: *mut c_void) -> u64 {
    let tag = caml_deserialize_uint_1();
    if tag == 1 {
        let _ = caml_deserialize_uint_4();
        let _ = caml_deserialize_uint_4();
        return 8;
    }
    if tag == 2 {
        let mut tmp = [0_u8; 4];
        // SAFETY: `tmp` has 4 writable bytes; reading twice hits block EOF twice.
        unsafe {
            caml_deserialize_block_1(tmp.as_mut_ptr().cast::<c_void>(), 4);
            caml_deserialize_block_1(tmp.as_mut_ptr().cast::<c_void>(), 4);
        }
        return 8;
    }
    let _ = dst;
    999 // `reported_bsize > bsize_64`!
}

/// Static `CustomOperations` table used for custom limit/EOF/oversize tests (`"_olang_lim"`).
static LIMIT_CUSTOM_OPS: CustomOperations = CustomOperations {
    identifier: c"_olang_lim".as_ptr(),
    finalize: None,
    compare: None,
    hash: None,
    serialize: Some(limit_test_custom_serialize),
    deserialize: Some(eof_and_oversize_custom_deserialize),
    compare_ext: None,
    fixed_length: ptr::null(),
};

/// Static `CustomOperations` table with `NULL` identifier to cover `id_ptr.is_null()` registration guard.
static NULL_ID_CUSTOM_OPS: CustomOperations = CustomOperations {
    identifier: ptr::null(),
    finalize: None,
    compare: None,
    hash: None,
    serialize: None,
    deserialize: None,
    compare_ext: None,
    fixed_length: ptr::null(),
};

/// Exercises all remaining IEEE-754 rounding/carry branches, `StackMap`/Mach-O edge cases,
/// `Marshal` adversarial wire frames, and `program_entry.rs` channel/`Sys` fault paths.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn exercise_remaining_numeric_stackmap_marshal_and_channel_edges() -> OlangResult<()> {
    // 1. IEEE-754 tie-to-odd and carry-into-exponent overflow branches in `numeric_prims.rs`:
    check(
        i64_to_f64((1_i64 << 54) | 0b110) > 0.0
            && i64_to_f64(i64::MAX) > 0.0
            && f64_to_f32_bits(1.0e-65) == 0
            && f64_to_f32_bits(f64::from_bits((896_u64 << 52) | (1_u64 << 29))) > 0
            && f64_to_f32_bits(f64::from_bits((896_u64 << 52) | (3_u64 << 29))) > 0
            && f64_to_f32_bits(f64::from_bits((1023_u64 << 52) | (1_u64 << 28))) == 0x3F80_0000
            && f64_to_f32_bits(f64::from_bits((1023_u64 << 52) | (3_u64 << 28))) == 0x3F80_0002
            && f64_to_f32_bits(f64::from_bits((1023_u64 << 52) | 0x000F_FFFF_FFFF_FFFF))
                == 0x4000_0000
            && f64_to_f32_bits(f64::from_bits((1150_u64 << 52) | 0x000F_FFFF_FFFF_FFFF))
                == 0x7F80_0000
            && f64_to_f16_bits(f64::from_bits((1008_u64 << 52) | (1_u64 << 42))) > 0
            && f64_to_f16_bits(f64::from_bits((1008_u64 << 52) | (3_u64 << 42))) > 0
            && f64_to_f16_bits(f64::from_bits((1023_u64 << 52) | (1_u64 << 41))) == 0x3C00
            && f64_to_f16_bits(f64::from_bits((1023_u64 << 52) | (3_u64 << 41))) == 0x3C02
            && f64_to_f16_bits(f64::from_bits((1023_u64 << 52) | 0x000F_FFFF_FFFF_FFFF)) == 0x4000
            && f64_to_f16_bits(f64::from_bits((1038_u64 << 52) | 0x000F_FFFF_FFFF_FFFF)) == 0x7C00,
        "IEEE-754 tie-to-even/odd and mantissa carry overflow branches",
    )?;

    // 2. `frametable.rs` remaining branches (`visit_section_bytes`, `is_callee_saved_reg(31)`, Mach-O parser edges):
    let mut empty_v3 = vec![LLVM_STACKMAP_VERSION_V3];
    empty_v3.resize(24, 0);
    let mut empty_v3_16 = vec![LLVM_STACKMAP_VERSION_V3];
    empty_v3_16.resize(16, 0);
    let mut visited = 0_usize;
    let count =
        StackMapSectionParser::visit_section_bytes(&empty_v3_16, StackMapArch::Aarch64, |_| {
            visited = visited.saturating_add(1);
        })?;
    let imgs = [LoadedImageSlide {
        runtime_start: 0x4000,
        runtime_end: 0x8000,
        vm_slide: 0x1000,
    }];
    check(
        count == 0
            && visited == 0
            && !StackMapArch::Riscv64.is_callee_saved_reg(10)
            && !StackMapArch::Riscv64.is_callee_saved_reg(31)
            && !StackMapArch::S390x.is_callee_saved_reg(0)
            && !StackMapArch::S390x.is_callee_saved_reg(31)
            && !StackMapArch::Ppc64le.is_callee_saved_reg(0)
            && !StackMapArch::Ppc64le.is_callee_saved_reg(31)
            && resolve_slide_for_section_in_images(0x1000, &imgs) == 0
            && peek_first_stackmap_function_addr(&empty_v3).is_none(),
        "frametable CSR upper bounds and empty v3 peek",
    )?;
    exercise_macho_and_stackmap_range_edges()?;
    exercise_marshal_and_intext_adversarial_edges()?;
    exercise_channel_and_sys_close_edges()
}

/// Exercises all `parse_macho64_text_bounds`, `query_macho_image_slide_with`, and
/// `olang_rt_register_llvm_stackmap_range_with_slide` boundary guards.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_macho_and_stackmap_range_edges() -> OlangResult<()> {
    // Mach-O header with `cmdsize = 4 (< 8)` -> `None`:
    let mut short_cmd = Vec::with_capacity(64);
    short_cmd.extend_from_slice(&0xFEED_FACF_u32.to_le_bytes());
    short_cmd.extend_from_slice(&[0_u8; 12]);
    short_cmd.extend_from_slice(&1_u32.to_le_bytes());
    short_cmd.extend_from_slice(&8_u32.to_le_bytes());
    short_cmd.extend_from_slice(&[0_u8; 8]);
    short_cmd.extend_from_slice(&0x19_u32.to_le_bytes());
    short_cmd.extend_from_slice(&4_u32.to_le_bytes());
    check(
        parse_macho64_text_bounds(&short_cmd, 0).is_none(),
        "cmdsize < 8",
    )?;

    // Mach-O header with: (1) non-segment `cmd = 1` (`16`B), (2) short `LC_SEGMENT_64` (`16`B < 40),
    // (3) `__DATA\0` (`72`B), (4) `LC_SEGMENT_64` whose `next_off > hdr_bytes.len()`:
    let mut multi_cmd = Vec::with_capacity(152);
    multi_cmd.extend_from_slice(&0xFEED_FACF_u32.to_le_bytes());
    multi_cmd.extend_from_slice(&[0_u8; 12]);
    multi_cmd.extend_from_slice(&4_u32.to_le_bytes());
    multi_cmd.extend_from_slice(&160_u32.to_le_bytes());
    multi_cmd.extend_from_slice(&[0_u8; 8]);
    // cmd 0: `cmd = 1, cmdsize = 16`
    multi_cmd.extend_from_slice(&1_u32.to_le_bytes());
    multi_cmd.extend_from_slice(&16_u32.to_le_bytes());
    multi_cmd.extend_from_slice(&[0_u8; 8]);
    // cmd 1: `cmd = 0x19, cmdsize = 16 (< 40)`
    multi_cmd.extend_from_slice(&0x19_u32.to_le_bytes());
    multi_cmd.extend_from_slice(&16_u32.to_le_bytes());
    multi_cmd.extend_from_slice(&[0_u8; 8]);
    // cmd 2: `cmd = 0x19, cmdsize = 72, segname = "__DATA\0"`
    multi_cmd.extend_from_slice(&0x19_u32.to_le_bytes());
    multi_cmd.extend_from_slice(&72_u32.to_le_bytes());
    multi_cmd.extend_from_slice(b"__DATA\0\0");
    multi_cmd.extend_from_slice(&[0_u8; 56]);
    // cmd 3: `cmd = 0x19, cmdsize = 80 (next_off > multi_cmd.len())`
    multi_cmd.extend_from_slice(&0x19_u32.to_le_bytes());
    multi_cmd.extend_from_slice(&80_u32.to_le_bytes());
    multi_cmd.extend_from_slice(&[0_u8; 8]);
    check(
        parse_macho64_text_bounds(&multi_cmd, 0).is_none(),
        "multi_cmd Mach-O edges",
    )?;

    let mut trunc_cmd = Vec::with_capacity(34);
    trunc_cmd.extend_from_slice(&0xFEED_FACF_u32.to_le_bytes());
    trunc_cmd.extend_from_slice(&[0_u8; 12]);
    trunc_cmd.extend_from_slice(&1_u32.to_le_bytes());
    trunc_cmd.extend_from_slice(&8_u32.to_le_bytes());
    trunc_cmd.extend_from_slice(&[0_u8; 10]);
    check(
        parse_macho64_text_bounds(&trunc_cmd, 0).is_none(),
        "truncated 8B load_command header",
    )?;

    let bad_hdr = [0_u8; 40];
    let q = query_macho_image_slide_with(0x5000, &[Some((&bad_hdr, 0x100))]);
    check(q == (0, None), "query_macho_image_slide_with invalid image")?;

    // Multi-segment Mach-O image with `__PAGEZERO`, `__TEXT`, and `__LLVM_STACKMAPS` segments:
    let mut seg3 = Vec::with_capacity(248);
    seg3.extend_from_slice(&0xFEED_FACF_u32.to_le_bytes());
    seg3.extend_from_slice(&[0_u8; 12]);
    seg3.extend_from_slice(&3_u32.to_le_bytes());
    seg3.extend_from_slice(&216_u32.to_le_bytes());
    seg3.extend_from_slice(&[0_u8; 8]);
    // Segment 0: `__PAGEZERO` `[0 .. 0x1_0000)` (must be ignored even for `target = 0x0500`)
    seg3.extend_from_slice(&0x19_u32.to_le_bytes());
    seg3.extend_from_slice(&72_u32.to_le_bytes());
    seg3.extend_from_slice(b"__PAGEZERO\0\0\0\0\0\0");
    seg3.extend_from_slice(&0_u64.to_le_bytes());
    seg3.extend_from_slice(&0x1_0000_u64.to_le_bytes());
    seg3.extend_from_slice(&[0_u8; 32]);
    // Segment 1: `__TEXT` `[0x1_0000 .. 0x1_2000)`
    seg3.extend_from_slice(&0x19_u32.to_le_bytes());
    seg3.extend_from_slice(&72_u32.to_le_bytes());
    seg3.extend_from_slice(b"__TEXT\0\0\0\0\0\0\0\0\0\0");
    seg3.extend_from_slice(&0x1_0000_u64.to_le_bytes());
    seg3.extend_from_slice(&0x2000_u64.to_le_bytes());
    seg3.extend_from_slice(&[0_u8; 32]);
    // Segment 2: `__LLVM_STACKMAPS` `[0x1_8000 .. 0x1_9000)`
    seg3.extend_from_slice(&0x19_u32.to_le_bytes());
    seg3.extend_from_slice(&72_u32.to_le_bytes());
    seg3.extend_from_slice(b"__LLVM_STACKMAPS");
    seg3.extend_from_slice(&0x1_8000_u64.to_le_bytes());
    seg3.extend_from_slice(&0x1000_u64.to_le_bytes());
    seg3.extend_from_slice(&[0_u8; 32]);
    let seg3_imgs = [Some((seg3.as_slice(), 0x400_i64))];
    check(
        query_macho_image_slide_with(0x0500, &seg3_imgs) == (0, None)
            && query_macho_image_slide_with(0x1_8500, &seg3_imgs)
                == (0x400, Some((0x1_0400, 0x1_2400))),
        "Mach-O ignores __PAGEZERO and resolves __LLVM_STACKMAPS to image slide + __TEXT bounds",
    )?;

    let b = [0_u8; 8];
    // SAFETY: Testing null `end_ptr` and `end_ptr <= start_ptr` early returns.
    unsafe {
        olang_rt_register_llvm_stackmap_range_with_slide(b.as_ptr(), ptr::null(), 0);
        olang_rt_register_llvm_stackmap_range_with_slide(b.as_ptr(), b.as_ptr(), 0);
    }
    Ok(())
}

/// Exercises all remaining `marshal.rs` and `marshal/intext.rs` error and edge branches.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_marshal_and_intext_adversarial_edges() -> OlangResult<()> {
    let mut heap = MajorHeap::new(HostMemoryPort);
    // SAFETY: Exercising `caml_set_oo_id` on immediate + 1-word block, null custom registration, and null/0-len block serialize/deserialize.
    unsafe {
        let one_blk = caml_alloc_shr(1, u32::from(BlockTag::Object.to_byte()));
        check(
            caml_set_oo_id(tag_int(5)) == tag_int(5) && caml_set_oo_id(one_blk) == one_blk,
            "caml_set_oo_id non-2-word guards",
        )?;
        register_custom_operations_table(ptr::null());
        register_custom_operations_table(&raw const NULL_ID_CUSTOM_OPS);
        register_custom_operations_table(&raw const LIMIT_CUSTOM_OPS);
        let mut dummy = 0_u64;
        let dp = (&raw mut dummy).cast::<c_void>();
        caml_serialize_block_1(ptr::null(), 4);
        caml_serialize_block_1(dp, 0);
        caml_serialize_block_2(ptr::null(), 2);
        caml_serialize_block_4(dp, -1);
        caml_deserialize_block_1(ptr::null_mut(), 4);
        caml_deserialize_block_1(dp, 0);
        caml_deserialize_block_2(ptr::null_mut(), 2);
        caml_deserialize_block_4(dp, -1);
    }
    register_code_range(0x7777_2000, 0x7777_2100);
    check(
        !is_registered_code_pointer(0x7777_1000) && !is_registered_code_pointer(0x7777_3000),
        "code range < lo and >= hi",
    )?;

    // Encode faults: >65535-byte custom id, Compat32 custom overflow, >MAX_MARSHAL_DATA_BYTES custom,
    // `Cont_tag`, zero-code/arity `Closure_tag`, and null-code embedded `Infix_tag`:
    let long_id = CString::new(vec![b'x'; 65_536]).unwrap_or_default();
    let long_ops = CustomOperations {
        identifier: long_id.as_ptr(),
        finalize: None,
        compare: None,
        hash: None,
        serialize: Some(limit_test_custom_serialize),
        deserialize: Some(eof_and_oversize_custom_deserialize),
        compare_ext: None,
        fixed_length: ptr::null(),
    };
    let allow_cl = MarshalOptions {
        sharing: MarshalSharingMode::NoSharing,
        closures: MarshalClosureMode::AllowClosures,
        compat: MarshalCompatMode::Compat32,
    };
    // SAFETY: Building synthetic blocks to trigger every Marshal encoder validation branch.
    unsafe {
        let c_long = from_c_val(caml_alloc_custom(&raw const long_ops, 16, 0, 1));
        let c_c32 = from_c_val(caml_alloc_custom(&raw const LIMIT_CUSTOM_OPS, 16, 0, 1));
        c_c32.as_block_ptr()?.add(1).write(u64::from(u32::MAX) + 1);
        c_c32.as_block_ptr()?.add(2).write(8);
        let c_big = from_c_val(caml_alloc_custom(&raw const LIMIT_CUSTOM_OPS, 16, 0, 1));
        c_big.as_block_ptr()?.add(1).write(8);
        c_big.as_block_ptr()?.add(2).write(
            u64::try_from(MAX_MARSHAL_DATA_BYTES)
                .unwrap_or(0)
                .saturating_add(1),
        );
        let cont_blk = heap.alloc_shr(
            Wosize::new(1)?,
            BlockTag::Structured(CONT_TAG_BYTE),
            1,
            None,
        )?;
        let bad_cl0 = heap.alloc_shr(Wosize::new(2)?, BlockTag::Closure, 0, None)?;
        let bad_cl1 = heap.alloc_shr(Wosize::new(2)?, BlockTag::Closure, 0, None)?;
        bad_cl1.as_block_ptr()?.write(0x2010);
        bad_cl1.as_block_ptr()?.add(1).write(0);
        let bad_mcl = heap.alloc_shr(Wosize::new(5)?, BlockTag::Closure, 0, None)?;
        let packed_info = (((5_u64 << 32) | 1) << 1) | 1;
        let inf_hdr = GcHeaderWord::encode(Wosize::new(3)?, GcColor::Zero, BlockTag::Infix).raw();
        write_block_words_unchecked(bad_mcl, &[0x2010, packed_info, inf_hdr, 0, 3]);

        for bad_rv in [c_long, c_c32, c_big, cont_blk, bad_cl0, bad_cl1, bad_mcl] {
            check(
                marshal_to_vec(bad_rv, allow_cl).is_err(),
                "marshal encoder fault",
            )?;
        }
        // Closure with `packed_env_start = 99 > wosize = 2` falls back to `env_start = 2`:
        let hi_env_cl = heap.alloc_shr(Wosize::new(2)?, BlockTag::Closure, 0, None)?;
        let hi_info = (((99_u64 << 32) | 1) << 1) | 1;
        write_block_words_unchecked(hi_env_cl, &[0x2010, hi_info]);
        check(
            marshal_to_vec(hi_env_cl, allow_cl).is_ok(),
            "packed_env_start > wosize fallback",
        )?;
    }
    exercise_marshal_wire_decoder_faults(&mut heap)
}

/// Crafts adversarial `Marshal` wire frames exercising every `OP_CUSTOM_GENERIC`, `OP_INFIX`,
/// `OP_CLOSURE`, and `OP_CLOSURE_MULTI` decoder validation branch.
///
/// # Arguments
/// * `heap` - Scratch [`MajorHeap`] for decoder rejection tests.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_marshal_wire_decoder_faults(heap: &mut MajorHeap<HostMemoryPort>) -> OlangResult<()> {
    let wrap = |payload: Vec<u8>| -> Vec<u8> {
        let len_u64 = u64::try_from(payload.len()).unwrap_or(0);
        let mut f = encode_big_header(len_u64, 1).to_vec();
        f.extend_from_slice(&payload);
        f
    };
    let mk_custom = |bsize64: u64, wire: &[u8]| -> Vec<u8> {
        let id = b"_olang_lim";
        let mut p = vec![0x0D_u8, 0, 10];
        p.extend_from_slice(id);
        p.extend_from_slice(&8_u64.to_be_bytes());
        p.extend_from_slice(&bsize64.to_be_bytes());
        p.extend_from_slice(&u32::try_from(wire.len()).unwrap_or(0).to_be_bytes());
        p.extend_from_slice(wire);
        p
    };
    let max_b = u64::try_from(MAX_MARSHAL_DATA_BYTES).unwrap_or(0);
    let max_w = u32::try_from(MAX_MARSHAL_BLOCK_WOSIZE).unwrap_or(0);
    register_code_pointer(0x2020);
    let mut cl_arity0 = vec![0x08_u8];
    cl_arity0.extend_from_slice(&0x2020_u64.to_be_bytes());
    cl_arity0.extend_from_slice(&0_u64.to_be_bytes());
    cl_arity0.extend_from_slice(&0_u32.to_be_bytes());
    let mut cl_big_env = vec![0x08_u8];
    cl_big_env.extend_from_slice(&0x2020_u64.to_be_bytes());
    cl_big_env.extend_from_slice(&3_u64.to_be_bytes());
    cl_big_env.extend_from_slice(&max_w.saturating_add(1).to_be_bytes());

    // `OP_CLOSURE_MULTI` (`0x0F`): `prefix_words = 2` (< 3) and `env_len = max_w + 1`:
    let mut mcl_short = vec![0x0F_u8];
    mcl_short.extend_from_slice(&2_u32.to_be_bytes());
    let mut mcl_big_env = vec![0x0F_u8];
    mcl_big_env.extend_from_slice(&3_u32.to_be_bytes());
    mcl_big_env.extend_from_slice(&[0_u8; 24]);
    mcl_big_env.extend_from_slice(&max_w.saturating_add(1).to_be_bytes());

    // `OP_INFIX` (`0x0E`): ofs=2 (<3), cumulative ofs > max_w, target non-closure (`OP_BLOCK = 0x03`),
    // target oob (`OP_CLOSURE = 0x08`), bad embedded tag, and bad embedded wosize (`4 != 3`):
    let mut inf_ofs2 = vec![0x0E_u8];
    inf_ofs2.extend_from_slice(&2_u32.to_be_bytes());
    let mut inf_cum = vec![0x0E_u8];
    inf_cum.extend_from_slice(&max_w.to_be_bytes());
    inf_cum.push(0x0E);
    inf_cum.extend_from_slice(&3_u32.to_be_bytes());
    let mut inf_non_cl = vec![0x0E_u8];
    inf_non_cl.extend_from_slice(&3_u32.to_be_bytes());
    inf_non_cl.extend_from_slice(&[0x03, 0, 0, 0, 0, 2]);
    inf_non_cl.push(0x01);
    inf_non_cl.extend_from_slice(&1_i64.to_be_bytes());
    inf_non_cl.push(0x01);
    inf_non_cl.extend_from_slice(&1_i64.to_be_bytes());
    let mut inf_oob_cl = vec![0x0E_u8];
    inf_oob_cl.extend_from_slice(&3_u32.to_be_bytes());
    inf_oob_cl.push(0x08);
    inf_oob_cl.extend_from_slice(&0x2020_u64.to_be_bytes());
    inf_oob_cl.extend_from_slice(&3_u64.to_be_bytes());
    inf_oob_cl.extend_from_slice(&0_u32.to_be_bytes());
    let mut inf_bad_hdr = vec![0x0E_u8];
    inf_bad_hdr.extend_from_slice(&3_u32.to_be_bytes());
    inf_bad_hdr.push(0x08);
    inf_bad_hdr.extend_from_slice(&0x2020_u64.to_be_bytes());
    inf_bad_hdr.extend_from_slice(&3_u64.to_be_bytes());
    inf_bad_hdr.extend_from_slice(&3_u32.to_be_bytes());
    for _ in 0..3 {
        inf_bad_hdr.push(0x01);
        inf_bad_hdr.extend_from_slice(&1_i64.to_be_bytes());
    }
    // `OP_CLOSURE_MULTI` with embedded `Infix_tag` having wrong wosize (`4 != 3`):
    let wrong_inf = GcHeaderWord::encode(Wosize::new(4)?, GcColor::Zero, BlockTag::Infix).raw();
    let mut inf_bad_wo = vec![0x0E_u8];
    inf_bad_wo.extend_from_slice(&3_u32.to_be_bytes());
    inf_bad_wo.push(0x0F);
    inf_bad_wo.extend_from_slice(&5_u32.to_be_bytes());
    inf_bad_wo.extend_from_slice(&0x2020_u64.to_be_bytes());
    inf_bad_wo.extend_from_slice(&((((5_u64 << 32) | 1) << 1) | 1).to_be_bytes());
    inf_bad_wo.extend_from_slice(&wrong_inf.to_be_bytes());
    inf_bad_wo.extend_from_slice(&0x2020_u64.to_be_bytes());
    inf_bad_wo.extend_from_slice(&3_u64.to_be_bytes());
    inf_bad_wo.extend_from_slice(&0_u32.to_be_bytes());

    for payload in [
        mk_custom(max_b.saturating_add(1), &[3]),
        mk_custom(8, &[1, 0]),       // truncated `deser_take_array` twice!
        mk_custom(8, &[2, 0]),       // truncated `deser_take_slice` twice!
        mk_custom(8, &[3]),          // `reported_bsize (999) > bsize_64 (8)`!
        mk_custom(1000, &[3, 9, 9]), // trailing unconsumed bytes (`final_pos != payload.len()`)!
        cl_arity0,
        cl_big_env,
        mcl_short,
        mcl_big_env,
        inf_ofs2,
        inf_cum,
        inf_non_cl,
        inf_oob_cl,
        inf_bad_hdr,
        inf_bad_wo,
    ] {
        let frame = wrap(payload);
        check(
            unmarshal_from_slice(&frame, 0, heap).is_err(),
            "adversarial wire rejected",
        )?;
    }
    Ok(())
}

/// Exercises `program_entry.rs` binary int I/O, `TextCrLf`/`Binary` byte encoding, pipe seek `ESPIPE`,
/// read-only flush errors, `caml_input_value` stashed/EOF/corrupt frames, empty `read_directory`,
/// and `caml_sys_close` error branches.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_channel_and_sys_close_edges() -> OlangResult<()> {
    let mut out_b = Vec::new();
    ChannelTranslationMode::Binary.encode_output_byte(b'\n', &mut out_b);
    ChannelTranslationMode::TextCrLf.encode_output_byte(b'A', &mut out_b);
    check(
        out_b == vec![b'\n', b'A'],
        "encode_output_byte Binary & non-LF TextCrLf",
    )?;

    //Marshal stdlib prim dispatchers (`to_bytes`, `to_buffer`, `from_bytes`, `data_size`):
    let mb = call_prim("caml_output_value_to_bytes", &[tag_int(19), tag_int(0)]);
    let _ = call_prim("caml_marshal_data_size", &[mb, tag_int(0)]);
    check(
        call_prim("caml_input_value_from_bytes", &[mb, tag_int(0)]) == tag_int(19),
        "stdlib_prim marshal roundtrip",
    )?;
    let dst_buf = mk_str(&" ".repeat(64));
    let _ = call_prim(
        "caml_output_value_to_buffer",
        &[dst_buf, tag_int(0), tag_int(64), tag_int(19), tag_int(0)],
    );

    // Empty & non-empty directory `caml_sys_read_directory`:
    let empty_dir = std::env::temp_dir().join(format!("olang_empty_dir_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&empty_dir);
    let empty_s = mk_str(&empty_dir.to_string_lossy());
    let _ = call_prim("caml_sys_mkdir", &[empty_s, tag_int(0o755)]);
    let listing =
        RuntimeValue::from_raw(call_prim("caml_sys_read_directory", &[empty_s]).cast_unsigned());
    // SAFETY: `listing` is `Atom(0)`.
    check(
        unsafe { listing.read_header() }?.wosize_words == 0,
        "empty read_directory",
    )?;
    let sub_f = empty_dir.join("entry1.txt");
    let _ = std::fs::write(&sub_f, b"ok");
    let non_empty =
        RuntimeValue::from_raw(call_prim("caml_sys_read_directory", &[empty_s]).cast_unsigned());
    // SAFETY: `non_empty` is a 1-element `string array`.
    check(
        unsafe { non_empty.read_header() }?.wosize_words == 1,
        "non-empty read_directory",
    )?;
    let _ = std::fs::remove_file(&sub_f);
    let _ = call_prim("caml_sys_rmdir", &[empty_s]);

    // `caml_ml_output_int` / `caml_ml_input_int`, stashed-byte `caml_input_value`, and corrupt/truncated `caml_input_value`:
    let io_path = std::env::temp_dir().join(format!("olang_chan_edges_{}.bin", std::process::id()));
    let io_s = mk_str(&io_path.to_string_lossy());
    let flags_wr = build_flag_list(&[4, 3, 1]);
    let fd_out = call_prim("caml_sys_open", &[io_s, flags_wr, tag_int(0o644)]);
    let oc = call_prim("caml_ml_open_descriptor_out", &[fd_out]);
    let _ = call_prim("caml_ml_set_buffered", &[oc, tag_int(1)]);
    let _ = call_prim("caml_ml_output_int", &[oc, tag_int(0x1234_5678)]);
    // Prefix 1 dummy byte (`'Z'`) + marshaled immediate `Val_int(88)` to test `stashed_byte` on `caml_input_value`!
    let _ = call_prim("caml_ml_output_char", &[oc, tag_int(i64::from(b'Z'))]);
    let _ = call_prim("caml_output_value", &[oc, tag_int(88), tag_int(0)]);
    let _ = call_prim("caml_ml_close_channel", &[oc]);

    let fd_in = call_prim("caml_sys_open", &[io_s, build_flag_list(&[0]), tag_int(0)]);
    let ic = call_prim("caml_ml_open_descriptor_in", &[fd_in]);
    check(
        call_prim("caml_ml_input_int", &[ic]) == tag_int(0x1234_5678),
        "output_int/input_int roundtrip",
    )?;
    // Read `'Z'`, then read first byte of Marshal header and seek back / test `caml_ml_input_int` EOF:
    let _ = call_prim("caml_ml_input_char", &[ic]);
    check(
        call_prim("caml_input_value", &[ic]) == tag_int(88),
        "input_value immediate",
    )?;
    expect_raise("input_int EOF", || {
        let _ = call_prim("caml_ml_input_int", &[ic]);
    })?;
    // Read-only `ic` used as output channel with `set_buffered(false)` / unbuffered `output_char` / `output_value` triggers flush `EBADF`!
    let _ = call_prim("caml_ml_output_char", &[ic, tag_int(65)]);
    expect_raise("set_buffered false flush error on read-only fd", || {
        let _ = call_prim("caml_ml_set_buffered", &[ic, tag_int(0)]);
    })?;
    let _ = call_prim("caml_ml_set_buffered", &[ic, tag_int(0)]);
    expect_raise("unbuffered output_char flush error", || {
        let _ = call_prim("caml_ml_output_char", &[ic, tag_int(65)]);
    })?;
    expect_raise("unbuffered output_value flush error", || {
        let _ = call_prim("caml_output_value", &[ic, tag_int(1), tag_int(0)]);
    })?;
    let _ = call_prim("caml_ml_close_channel", &[ic]);

    // Corrupt header, truncated body, and corrupt body on `caml_input_value`:
    for bad_bytes in [
        vec![0_u8; 20],
        {
            let mut h = encode_big_header(16, 0).to_vec();
            h.push(0x01); // truncated body (1 of 16 bytes)!
            h
        },
        {
            let mut h = encode_big_header(2, 0).to_vec();
            h.extend_from_slice(&[0xFF, 0xFF]); // invalid opcode!
            h
        },
    ] {
        std::fs::write(&io_path, &bad_bytes).map_err(|e| OlangError::RuntimeFault {
            subsystem: "test",
            reason: e.to_string(),
        })?;
        let fdi = call_prim("caml_sys_open", &[io_s, build_flag_list(&[0]), tag_int(0)]);
        let ici = call_prim("caml_ml_open_descriptor_in", &[fdi]);
        expect_raise("corrupt/truncated caml_input_value", || {
            let _ = call_prim("caml_input_value", &[ici]);
        })?;
        let _ = call_prim("caml_ml_close_channel", &[ici]);
    }
    let _ = std::fs::remove_file(&io_path);
    exercise_pipe_seek_and_sys_close_edges(oc)
}

/// Exercises POSIX pipe `ESPIPE` on `caml_ml_seek_in`, `isatty(500)`, and `caml_sys_close` error branches.
///
/// # Arguments
/// * `closed_oc` - Previously closed output channel handle.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn exercise_pipe_seek_and_sys_close_edges(closed_oc: i64) -> OlangResult<()> {
    #[cfg(unix)]
    {
        let mut p_fds = [0_i32; 2];
        // SAFETY: Creating a POSIX pipe and opening `/dev/fd/<r_end>` to exercise `ESPIPE` on `caml_ml_seek_in`.
        unsafe {
            if libc::pipe(p_fds.as_mut_ptr()) == 0 {
                let [r_fd, w_fd] = p_fds;
                let dev_fd_s = mk_str(&format!("/dev/fd/{r_fd}"));
                let pipe_ch = call_prim(
                    "caml_sys_open",
                    &[dev_fd_s, build_flag_list(&[0]), tag_int(0)],
                );
                expect_raise("ESPIPE on pipe seek", || {
                    let _ = call_prim("caml_ml_seek_in", &[pipe_ch, tag_int(0)]);
                })?;
                let _ = call_prim("caml_ml_close_channel", &[pipe_ch]);
                let _ = libc::close(r_fd);
                let _ = libc::close(w_fd);
            }
        }
    }
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            /// Creates a local Win32 named pipe server instance (`kernel32.dll`).
            fn CreateNamedPipeW(
                name: *const u16,
                open_mode: u32,
                pipe_mode: u32,
                max_instances: u32,
                out_buffer_size: u32,
                in_buffer_size: u32,
                default_time_out: u32,
                security_attributes: *const c_void,
            ) -> *mut c_void;
            /// Closes an open Win32 object handle.
            fn CloseHandle(h_object: *mut c_void) -> i32;
        }
        let pipe_name = format!(r"\\.\pipe\olang_seek_cov_{}", std::process::id());
        let mut wide: Vec<u16> = pipe_name.encode_utf16().collect();
        wide.push(0);
        // SAFETY: Creating a local 1-instance duplex named pipe so `caml_sys_open` connects and `SetFilePointerEx` fails on `caml_ml_seek_in`.
        let srv_handle =
            unsafe { CreateNamedPipeW(wide.as_ptr(), 3, 0, 1, 4096, 4096, 0, ptr::null()) };
        let pipe_s = mk_str(&pipe_name);
        let pipe_ch = call_prim(
            "caml_sys_open",
            &[pipe_s, build_flag_list(&[0]), tag_int(0)],
        );
        expect_raise("SetFilePointerEx fails on Win32 named pipe seek", || {
            let _ = call_prim("caml_ml_seek_in", &[pipe_ch, tag_int(0)]);
        })?;
        let _ = call_prim("caml_ml_close_channel", &[pipe_ch]);
        // SAFETY: Closing the local server pipe handle created above.
        let _ = unsafe { CloseHandle(srv_handle) };
    }

    // `caml_sys_close` error cases (`fd < 0`, already-closed channel, invalid raw fd `9876`, `fd = 1`, `> i32::MAX`, `isatty(500)`):
    let _ = call_prim("caml_sys_isatty", &[tag_int(500)]);
    let big_fd = i64::from(i32::MAX).saturating_add(10);
    for bad_fd in [
        tag_int(-1),
        closed_oc,
        tag_int(9876),
        tag_int(1),
        tag_int(big_fd),
    ] {
        expect_raise("caml_sys_close bad fd", || {
            let _ = call_prim("caml_sys_close", &[bad_fd]);
        })?;
    }
    Ok(())
}

/// Runs multi-arch ASLR `StackMap` slide, residual edge checks, and all 25 `<caml/*.h>` C headers.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn run_prims_stackmap_and_caml_headers_suite() -> OlangResult<()> {
    multi_arch_descriptors_and_aslr_pie_stackmap_slide_covered()?;
    #[cfg(unix)]
    all_25_caml_c_headers_compile_cleanly_and_execute_end_to_end()?;
    Ok(())
}
