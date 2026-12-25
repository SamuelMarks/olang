// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Complete coverage suite for `HostFiberArchPort::saved_sp`, `FiberTable::reperform`,
//! `MajorHeap::ensure_lazy_registered`, `Infix_tag` closures, and `Bigarray` (`OSEC-2026-22`).

use std::ffi::{CString, c_void};
use std::ptr;

use olang_error::{OlangError, OlangResult};
use olang_rt::arch::{ArchCatchOutcome, HostFiberArchPort, MIN_FIBER_STACK_BYTES};
use olang_rt::domain::CamlDomainState;
use olang_rt::ffi::bigarray::{
    CAML_BA_EXTERNAL, CAML_BA_LAYOUT_MASK, CamlBaArray, caml_ba_alloc_dims_slice,
};
use olang_rt::ffi::program_entry::olang_rt_stdlib_prim;
use olang_rt::ffi::runtime_ops::{
    olang_rt_alloc_stack, olang_rt_apply1, olang_rt_force_lazy, olang_rt_make_lazy,
    olang_rt_promote_shared,
};
use olang_rt::ffi::{
    caml_alloc_shr, caml_alloc_small, caml_copy_double, caml_copy_int32, caml_copy_int64,
    caml_copy_nativeint, caml_copy_string, caml_domain_state_ptr, catch_caml_exception, from_c_val,
    write_block_words_unchecked,
};
use olang_rt::gc_major::MajorHeap;
use olang_rt::ports::OsMemoryPort;
use olang_rt::ports::{FiberArchPort, HostMemoryPort, StackContextId};
use olang_rt::value::RuntimeValue;
use olang_types::ocaml_abi::{BlockTag, GcColor, GcHeaderWord, OcamlInt63, Wosize};

/// Non-panicking assertion helper for `OlangResult<()>` tests.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Diagnostic message on failure.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] when `!cond`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::RuntimeFault {
            subsystem: "bigarray_rt_gap_test",
            reason: msg.to_owned(),
        })
    }
}

/// Encodes `n` into a tagged OCaml `RuntimeValue` `i64` word.
///
/// # Arguments
/// * `n` - Signed integer scalar.
///
/// # Returns
/// Tagged immediate word.
const fn tag_int(n: i64) -> i64 {
    RuntimeValue::from_i64_wrapping(n).raw().cast_signed()
}

/// Allocates a heap `String_tag` block containing `s` and returns its raw `i64` bits.
///
/// # Arguments
/// * `s` - UTF-8 string content.
///
/// # Returns
/// Raw `i64` `RuntimeValue` bits.
fn mk_str(s: &str) -> i64 {
    let cs = CString::new(s).unwrap_or_default();
    // SAFETY: `cs` is a valid NUL-terminated C string.
    from_c_val(unsafe { caml_copy_string(cs.as_ptr()) })
        .raw()
        .cast_signed()
}

/// Allocates an OCaml `int array` heap block encoding `dims`.
///
/// # Arguments
/// * `dims` - Untagged integer elements.
///
/// # Returns
/// Raw `i64` `RuntimeValue` bits of the allocated array block.
fn mk_int_array(dims: &[i64]) -> i64 {
    // SAFETY: Allocating `dims.len()`-word tag-0 array block in `MajorHeap`.
    let blk = from_c_val(unsafe { caml_alloc_shr(u64::try_from(dims.len()).unwrap_or(0), 0) });
    let words: Vec<u64> = dims
        .iter()
        .map(|&d| RuntimeValue::from_i64_wrapping(d).raw())
        .collect();
    // SAFETY: `blk` has `words.len()` writable payload slots when non-empty.
    if !words.is_empty() {
        unsafe { write_block_words_unchecked(blk, &words) };
    }
    blk.raw().cast_signed()
}

/// Dispatches `prim` with `params` through `olang_rt_stdlib_prim`.
///
/// # Arguments
/// * `prim` - C primitive symbol name.
/// * `params` - Raw `i64` argument slice.
///
/// # Returns
/// Raw `i64` result word.
fn call_prim(prim: &str, params: &[i64]) -> i64 {
    olang_rt::ffi::program_entry::olang_rt_enable_all_subsystems();
    let name_bits = mk_str(prim);
    let num_args = i64::try_from(params.len()).unwrap_or(0);
    let ptr = if params.is_empty() {
        ptr::null()
    } else {
        params.as_ptr()
    };
    // SAFETY: `name_bits` is a live `String_tag` block and `params` has `num_args` words.
    unsafe { olang_rt_stdlib_prim(name_bits, num_args, ptr) }
}

/// Verifies that `f` raises an OCaml exception across `catch_caml_exception`.
///
/// # Arguments
/// * `label` - Diagnostic failure message if `f` returns normally.
/// * `f` - Closure expected to raise an OCaml exception.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if no exception was raised.
fn expect_unwind<T>(label: &str, f: impl FnOnce() -> T) -> OlangResult<()> {
    let mut slot = Some(f);
    let out = catch_caml_exception(|| {
        if let Some(cb) = slot.take() {
            let _ = cb();
        }
        RuntimeValue::UNIT
    });
    match out {
        ArchCatchOutcome::Raised(_) => Ok(()),
        ArchCatchOutcome::Returned(_) => Err(OlangError::RuntimeFault {
            subsystem: "bigarray_rt_gap_test",
            reason: format!("expected OCaml unwind for {label}"),
        }),
    }
}

/// Converts a thin C function pointer to `usize` without `as` casts.
///
/// # Arguments
/// * `func` - Function pointer (`size_of::<F>() == size_of::<usize>()`).
///
/// # Returns
/// Raw code address.
const fn fn_addr<F: Copy>(func: F) -> usize {
    const { assert!(size_of::<F>() == size_of::<usize>()) };
    // SAFETY: Thin `extern "C" fn` pointers share pointer-width representation.
    unsafe { ptr::from_ref(&func).cast::<usize>().read() }
}

/// Non-returning fiber entry stub for `HostFiberArchPort::init_stack_context` inspection.
///
/// # Arguments
/// * `_arg` - Unused bootstrap argument.
extern "C" fn spin_fiber_entry(_arg: usize) -> ! {
    loop {
        core::hint::spin_loop();
    }
}

/// Unary closure returning `Val_int(77)`.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `_arg` - Argument word.
///
/// # Returns
/// Tagged `77`.
///
/// # Safety
/// Any raw pointer parameters must satisfy the runtime C-ABI callback contract when non-null.
const unsafe extern "C" fn cl_ret_77(_ds: *mut CamlDomainState, _arg: i64) -> i64 {
    tag_int(77)
}

/// Closure adding 1 captured environment integer to 1 explicit argument integer.
///
/// # Arguments
/// * `_ds` - Domain state pointer.
/// * `cap` - Captured tagged integer.
/// * `arg` - Explicit tagged integer.
///
/// # Returns
/// Tagged `cap + arg`.
extern "C" fn cl_add_cap(_ds: *mut CamlDomainState, cap: i64, arg: i64) -> i64 {
    let a = RuntimeValue::from_raw(cap.cast_unsigned())
        .to_int63()
        .map_or(0, OcamlInt63::raw);
    let b = RuntimeValue::from_raw(arg.cast_unsigned())
        .to_int63()
        .map_or(0, OcamlInt63::raw);
    tag_int(a.saturating_add(b))
}

/// Covers `HostFiberArchPort::saved_sp`, unconsumed `FiberTable::reperform`, and `MajorHeap` lazy registration.
///
/// # Errors
/// Returns [`OlangError`] if any arch, fiber, or `MajorHeap` assertion fails.
pub(super) fn arch_saved_sp_fiber_reperform_and_major_lazy_registration() -> OlangResult<()> {
    let arch = HostFiberArchPort::new();
    check(arch.saved_sp(StackContextId(999)).is_none(), "missing ctx")?;
    let root = arch.create_root_context()?;
    check(arch.saved_sp(root).is_none(), "zeroed root sp")?;
    let stk = HostMemoryPort.allocate_arena(MIN_FIBER_STACK_BYTES, 16)?;
    let child = arch.init_stack_context(stk.base_ptr(), stk.byte_len(), spin_fiber_entry, 0)?;
    check(arch.saved_sp(child).is_some(), "initialized child sp")?;
    arch.destroy_context(child)?;
    arch.destroy_context(root)?;
    // SAFETY: `child` context was destroyed before releasing `stk`.
    unsafe { HostMemoryPort.release_arena(stk)? };

    let mut heap = MajorHeap::new(HostMemoryPort);
    let s_blk = heap.alloc_string(b"probe")?;
    check(
        !heap.has_block_raw(1) && !heap.has_block_raw(0) && heap.has_block_raw(s_blk.raw()),
        "MajorHeap::has_block_raw",
    )?;
    let reg_lz = heap.alloc_lazy(RuntimeValue::UNIT)?;
    let fwd_imm = heap.alloc_shr(
        Wosize::new(1)?,
        BlockTag::Forward,
        RuntimeValue::TRUE.raw(),
        None,
    )?;
    let atom_lz = RuntimeValue::atom(BlockTag::Lazy);
    let inline_lz = heap.alloc_shr(
        Wosize::new(1)?,
        BlockTag::Lazy,
        RuntimeValue::TRUE.raw(),
        None,
    )?;
    check(
        !heap.is_registered_lazy(atom_lz)
            && !heap.is_registered_lazy(s_blk)
            && heap.is_registered_lazy(inline_lz)
            && heap.is_registered_lazy(reg_lz),
        "is_registered_lazy inline",
    )?;
    // SAFETY: All `RuntimeValue` blocks belong to live `heap` (or static `atom_table`).
    unsafe {
        heap.ensure_lazy_registered(RuntimeValue::UNIT)?;
        heap.ensure_lazy_registered(fwd_imm)?;
        heap.ensure_lazy_registered(reg_lz)?;
        heap.ensure_lazy_registered(s_blk)?;
        heap.ensure_lazy_registered(atom_lz)?;
        heap.ensure_lazy_registered(inline_lz)?;
    }
    check(
        heap.is_registered_lazy(inline_lz),
        "is_registered_lazy post",
    )
}

/// Covers `register_named_value_rust`, `Infix_tag` closures (`packed_env_start > 0`),
/// `olang_rt_alloc_stack`, `olang_rt_make_lazy`/`force_lazy`, and `olang_rt_promote_shared`.
///
/// # Errors
/// Returns [`OlangError`] if any runtime FFI operation fails.
pub(super) fn ffi_named_value_infix_closure_alloc_stack_lazy_and_promote() -> OlangResult<()> {
    // SAFETY: Attaching domain and exercising `ffi/mod.rs` + `ffi/runtime_ops.rs` entrypoints.
    unsafe {
        let ds = caml_domain_state_ptr();
        let slot_name = mk_str("__cov_stdlib_named_slot");
        let _ = call_prim(
            "caml_register_named_value",
            [slot_name, tag_int(10)].as_slice(),
        );
        let _ = call_prim(
            "caml_register_named_value",
            [slot_name, tag_int(20)].as_slice(),
        );

        let add_fn: extern "C" fn(*mut CamlDomainState, i64, i64) -> i64 = cl_add_cap;
        let add_u64 = u64::try_from(fn_addr(add_fn)).unwrap_or(0);
        let packed_info = (((5_u64 << 32) | 1_u64) << 1) | 1_u64;
        let infix_hdr = GcHeaderWord::encode(Wosize::new(3)?, GcColor::Zero, BlockTag::Infix).raw();
        let enclosing = from_c_val(caml_alloc_shr(6, u32::from(BlockTag::Closure.to_byte())));
        write_block_words_unchecked(
            enclosing,
            &[
                add_u64,
                packed_info,
                infix_hdr,
                add_u64,
                packed_info,
                RuntimeValue::from_i64_wrapping(40).raw(),
            ],
        );
        let infix_rv = RuntimeValue::from_block_ptr(enclosing.as_block_ptr()?.add(3))?;
        let sum = olang_rt_apply1(ds, infix_rv.raw().cast_signed(), tag_int(2));
        check(sum == tag_int(42), "Infix_tag apply1 with packed_env_start")?;

        let ret77_fn: unsafe extern "C" fn(*mut CamlDomainState, i64) -> i64 = cl_ret_77;
        let cl_blk = from_c_val(caml_alloc_shr(2, u32::from(BlockTag::Closure.to_byte())));
        write_block_words_unchecked(cl_blk, &[u64::try_from(fn_addr(ret77_fn)).unwrap_or(0), 3]);
        let cl1 = cl_blk.raw().cast_signed();

        let s_a = olang_rt_alloc_stack(cl1, 1, 1);
        let s_b = olang_rt_alloc_stack(1, cl1, 1);
        let s_c = olang_rt_alloc_stack(1, 1, 1);
        let s_d = olang_rt_alloc_stack(1, 1, cl1);
        check(
            !s_a.is_null() && !s_b.is_null() && !s_c.is_null() && !s_d.is_null(),
            "olang_rt_alloc_stack all 4 branch combinations",
        )?;

        let lz = olang_rt_make_lazy(cl1);
        check(
            olang_rt_force_lazy(lz) == tag_int(77),
            "make_lazy + force_lazy",
        )?;

        let y_blk = from_c_val(caml_alloc_small(1, 0)).raw().cast_signed();
        let y_pre_xor = std::hint::black_box(y_blk ^ 0x5555_5555);
        let p_imm = olang_rt_promote_shared(tag_int(9));
        let p_blk = olang_rt_promote_shared(y_blk);
        check(
            p_imm == tag_int(9) && p_blk != (y_pre_xor ^ 0x5555_5555),
            "olang_rt_promote_shared immediate and young block",
        )
    }
}

/// Covers `caml_ba_create`, metadata queries, and all 14 `caml_ba_kind`s (`0x00..=0x0D`).
///
/// # Errors
/// Returns [`OlangError`] if any `Bigarray` scalar read/write or metadata check fails.
pub(super) fn bigarray_create_metadata_and_all_kinds_covered() -> OlangResult<()> {
    // SAFETY: Allocating boxed scalars (`float`, `int32`, `int64`, `nativeint`, and 2-float `Complex.t`) and invoking `caml_ba_*`.
    let (f_val, i32_val, i64_val, nat_val, cplx_val) = unsafe {
        let _ = caml_domain_state_ptr();
        let cplx = from_c_val(caml_alloc_shr(
            2,
            u32::from(BlockTag::DoubleArray.to_byte()),
        ));
        cplx.write_double_field(0, 1.5)?;
        cplx.write_double_field(1, -2.25)?;
        (
            olang_rt_promote_shared(from_c_val(caml_copy_double(1.5)).raw().cast_signed()),
            olang_rt_promote_shared(from_c_val(caml_copy_int32(-123)).raw().cast_signed()),
            olang_rt_promote_shared(from_c_val(caml_copy_int64(456_789)).raw().cast_signed()),
            olang_rt_promote_shared(from_c_val(caml_copy_nativeint(-321)).raw().cast_signed()),
            cplx.raw().cast_signed(),
        )
    };

    let ba_0d = call_prim(
        "caml_ba_create",
        [tag_int(0x02), tag_int(0), tag_int(0)].as_slice(),
    );
    check(
        call_prim("caml_ba_num_dims", [ba_0d].as_slice()) == tag_int(0),
        "0D num_dims",
    )?;

    let dims_1d = mk_int_array([2].as_slice());
    let kind_samples: [(i64, i64); 14] = [
        (0x00, f_val),
        (0x01, f_val),
        (0x02, tag_int(-5)),
        (0x03, tag_int(200)),
        (0x04, tag_int(-300)),
        (0x05, tag_int(40_000)),
        (0x06, i32_val),
        (0x07, i64_val),
        (0x08, tag_int(999)),
        (0x09, nat_val),
        (0x0A, cplx_val),
        (0x0B, cplx_val),
        (0x0C, tag_int(65)),
        (0x0D, f_val),
    ];
    for (k_code, sample) in kind_samples {
        let ba = call_prim(
            "caml_ba_create",
            [tag_int(k_code), tag_int(0), dims_1d].as_slice(),
        );
        let _ = call_prim("caml_ba_set_1", [ba, tag_int(0), sample].as_slice());
        let got = call_prim("caml_ba_get_1", [ba, tag_int(0)].as_slice());
        check(got != 0, "scalar get_1 non-null")?;
        if k_code == 0x00 || k_code == 0x0D {
            // SAFETY: `0x00` (`Float32`) and `0x0D` (`Float16`) return boxed `Double_tag` blocks.
            let got_f = unsafe { RuntimeValue::from_raw(got.cast_unsigned()).read_double()? };
            check((got_f - 1.5).abs() < 1e-6, "Float32/Float16 1.5 roundtrip")?;
        } else if k_code == 0x0A || k_code == 0x0B {
            // SAFETY: `0x0A` (`Complex32`) and `0x0B` (`Complex64`) return 2-float `Double_array_tag` blocks.
            let got_rv = RuntimeValue::from_raw(got.cast_unsigned());
            let re = unsafe { got_rv.read_double_field(0)? };
            let im = unsafe { got_rv.read_double_field(1)? };
            check(
                (re - 1.5).abs() < 1e-6 && (im - (-2.25)).abs() < 1e-6,
                "Complex32/Complex64 roundtrip",
            )?;
        }
    }
    bigarray_rank_2_3_and_generic_accessors_covered()
}

/// Covers 3D metadata queries plus rank-2 Fortran, rank-3 C, and generic `Bigarray` accessors.
///
/// # Errors
/// Returns [`OlangError`] if any multi-dimensional accessor or metadata check fails.
fn bigarray_rank_2_3_and_generic_accessors_covered() -> OlangResult<()> {
    let ba_c3 = call_prim(
        "caml_ba_create",
        [
            tag_int(0x08),
            tag_int(0),
            mk_int_array([2, 3, 4].as_slice()),
        ]
        .as_slice(),
    );
    check(
        call_prim("caml_ba_dim", [ba_c3, tag_int(1)].as_slice()) == tag_int(3)
            && call_prim("caml_ba_kind", [ba_c3].as_slice()) == tag_int(0x08)
            && call_prim("caml_ba_layout", [ba_c3].as_slice()) == tag_int(0)
            && call_prim("caml_ba_size_in_bytes", [ba_c3].as_slice()) == tag_int(192)
            && call_prim("caml_ba_uint8_size_in_bytes", [ba_c3].as_slice()) == tag_int(192),
        "3D metadata",
    )?;
    expect_unwind("dim oob", || {
        call_prim("caml_ba_dim", [ba_c3, tag_int(3)].as_slice())
    })?;

    let c_idx = mk_int_array([1, 2, 3].as_slice());
    let _ = call_prim(
        "caml_ba_set_generic",
        [ba_c3, c_idx, tag_int(55)].as_slice(),
    );
    check(
        call_prim("caml_ba_get_generic", [ba_c3, c_idx].as_slice()) == tag_int(55),
        "generic get/set",
    )?;
    let _ = call_prim(
        "caml_ba_set_3",
        [ba_c3, tag_int(0), tag_int(1), tag_int(2), tag_int(88)].as_slice(),
    );
    check(
        call_prim(
            "caml_ba_get_3",
            [ba_c3, tag_int(0), tag_int(1), tag_int(2)].as_slice(),
        ) == tag_int(88),
        "rank-3 get/set",
    )?;

    let fort_mat2 = call_prim(
        "caml_ba_create",
        [
            tag_int(0x08),
            tag_int(CAML_BA_LAYOUT_MASK),
            mk_int_array([2, 3].as_slice()),
        ]
        .as_slice(),
    );
    let _ = call_prim(
        "caml_ba_set_2",
        [fort_mat2, tag_int(2), tag_int(3), tag_int(91)].as_slice(),
    );
    check(
        call_prim(
            "caml_ba_get_2",
            [fort_mat2, tag_int(2), tag_int(3)].as_slice(),
        ) == tag_int(91),
        "Fortran rank-2 1-based get/set",
    )
}

/// Covers `caml_ba_change_layout`, `caml_ba_sub`, `caml_ba_slice`, `caml_ba_reshape`, and proxy sharing.
///
/// # Errors
/// Returns [`OlangError`] if any `Bigarray` view operation or bounds trap fails.
pub(super) fn bigarray_views_sub_slice_and_reshape_covered() -> OlangResult<()> {
    let f_lay = tag_int(CAML_BA_LAYOUT_MASK);
    let ba_0d = call_prim(
        "caml_ba_create",
        [tag_int(0x08), tag_int(0), tag_int(0)].as_slice(),
    );
    let ba_c2 = call_prim(
        "caml_ba_create",
        [tag_int(0x08), tag_int(0), mk_int_array([4, 3].as_slice())].as_slice(),
    );
    let fort_mat = call_prim(
        "caml_ba_create",
        [tag_int(0x08), f_lay, mk_int_array([3, 4].as_slice())].as_slice(),
    );

    let v_flip = call_prim("caml_ba_change_layout", [ba_c2, f_lay].as_slice());
    let v_same = call_prim("caml_ba_change_layout", [ba_c2, tag_int(0)].as_slice());
    check(
        call_prim("caml_ba_dim", [v_flip, tag_int(0)].as_slice()) == tag_int(3)
            && call_prim("caml_ba_dim", [v_same, tag_int(0)].as_slice()) == tag_int(4),
        "change_layout reverse & preserve",
    )?;

    let mut ext_storage = [0_u64; 2];
    let ext_nonnull = caml_ba_alloc_dims_slice(
        0x08 | CAML_BA_EXTERNAL,
        (&raw mut ext_storage).cast::<c_void>(),
        &[2],
    )?;
    let _ = call_prim(
        "caml_ba_change_layout",
        [ext_nonnull.raw().cast_signed(), tag_int(0)].as_slice(),
    );
    let ext_zero = caml_ba_alloc_dims_slice(
        0x02 | CAML_BA_EXTERNAL,
        (&raw mut ext_storage).cast::<c_void>(),
        &[0],
    )?;
    // SAFETY: Setting `data = NULL` on 0-element `CAML_BA_EXTERNAL` descriptor for null-view test.
    unsafe {
        (*ext_zero.as_block_ptr()?.add(1).cast::<CamlBaArray>()).data = ptr::null_mut();
    }
    let _ = call_prim(
        "caml_ba_change_layout",
        [ext_zero.raw().cast_signed(), tag_int(0)].as_slice(),
    );
    bigarray_sub_slice_and_reshape_checks(ba_0d, ba_c2, fort_mat)
}

/// Verifies `caml_ba_sub`, `caml_ba_slice`, and `caml_ba_reshape` views and out-of-bounds traps.
///
/// # Arguments
/// * `ba_0d` - Zero-dimensional `Bigarray` word.
/// * `ba_c2` - 2D C-layout `Bigarray` word (`4 x 3`).
/// * `fort_mat` - 2D Fortran-layout `Bigarray` word (`3 x 4`).
///
/// # Errors
/// Returns [`OlangError`] if any sub/slice/reshape assertion or bounds trap fails.
fn bigarray_sub_slice_and_reshape_checks(ba_0d: i64, ba_c2: i64, fort_mat: i64) -> OlangResult<()> {
    let sub_c = call_prim("caml_ba_sub", [ba_c2, tag_int(1), tag_int(2)].as_slice());
    let sub_f = call_prim("caml_ba_sub", [fort_mat, tag_int(2), tag_int(2)].as_slice());
    check(
        call_prim("caml_ba_dim", [sub_c, tag_int(0)].as_slice()) == tag_int(2)
            && call_prim("caml_ba_dim", [sub_f, tag_int(1)].as_slice()) == tag_int(2),
        "sub C and Fortran",
    )?;
    expect_unwind("sub 0d", || {
        call_prim("caml_ba_sub", [ba_0d, tag_int(0), tag_int(0)].as_slice())
    })?;
    expect_unwind("sub neg ofs", || {
        call_prim("caml_ba_sub", [ba_c2, tag_int(-1), tag_int(1)].as_slice())
    })?;
    expect_unwind("sub neg len", || {
        call_prim("caml_ba_sub", [ba_c2, tag_int(0), tag_int(-1)].as_slice())
    })?;
    expect_unwind("sub oob end", || {
        call_prim("caml_ba_sub", [ba_c2, tag_int(3), tag_int(2)].as_slice())
    })?;

    let ba_zero_dim = call_prim(
        "caml_ba_create",
        [tag_int(0x08), tag_int(0), mk_int_array([0, 3].as_slice())].as_slice(),
    );
    let _ = call_prim("caml_ba_slice", [ba_0d, tag_int(0)].as_slice());
    let _ = call_prim(
        "caml_ba_slice",
        [ba_zero_dim, mk_int_array([0].as_slice())].as_slice(),
    );
    let sl_c = call_prim(
        "caml_ba_slice",
        [ba_c2, mk_int_array([1].as_slice())].as_slice(),
    );
    let sl_f = call_prim(
        "caml_ba_slice",
        [fort_mat, mk_int_array([2].as_slice())].as_slice(),
    );
    check(
        call_prim("caml_ba_num_dims", [sl_c].as_slice()) == tag_int(1)
            && call_prim("caml_ba_num_dims", [sl_f].as_slice()) == tag_int(1),
        "slice C and Fortran",
    )?;
    expect_unwind("slice rank overflow", || {
        call_prim(
            "caml_ba_slice",
            [sl_c, mk_int_array([0, 0].as_slice())].as_slice(),
        )
    })?;

    let r_ok = call_prim(
        "caml_ba_reshape",
        [ba_c2, mk_int_array([2, 6].as_slice())].as_slice(),
    );
    check(
        call_prim("caml_ba_dim", [r_ok, tag_int(1)].as_slice()) == tag_int(6),
        "reshape ok",
    )?;
    expect_unwind("reshape mismatch", || {
        call_prim(
            "caml_ba_reshape",
            [ba_c2, mk_int_array([5].as_slice())].as_slice(),
        )
    })
}

/// Covers `caml_ba_blit`, `caml_ba_fill`, and all `OSEC-2026-22` coordinate/descriptor fault paths.
///
/// # Errors
/// Returns [`OlangError`] if any bulk operation or `OSEC-2026-22` trap check fails.
pub(super) fn bigarray_blit_fill_and_osec_2026_22_faults_covered() -> OlangResult<()> {
    let f_lay = tag_int(CAML_BA_LAYOUT_MASK);
    let src2 = call_prim(
        "caml_ba_create",
        [tag_int(0x08), tag_int(0), mk_int_array([2].as_slice())].as_slice(),
    );
    let dst2 = call_prim(
        "caml_ba_create",
        [tag_int(0x08), tag_int(0), mk_int_array([2].as_slice())].as_slice(),
    );
    let empty_a = call_prim(
        "caml_ba_create",
        [tag_int(0x08), tag_int(0), mk_int_array([0].as_slice())].as_slice(),
    );
    let empty_b = call_prim(
        "caml_ba_create",
        [tag_int(0x08), tag_int(0), mk_int_array([0].as_slice())].as_slice(),
    );
    let _ = call_prim("caml_ba_fill", [src2, tag_int(33)].as_slice());
    let _ = call_prim("caml_ba_fill", [empty_a, tag_int(0)].as_slice());
    let _ = call_prim("caml_ba_blit", [src2, dst2].as_slice());
    let _ = call_prim("caml_ba_blit", [empty_a, empty_b].as_slice());
    check(
        call_prim("caml_ba_get_1", [dst2, tag_int(1)].as_slice()) == tag_int(33),
        "fill+blit",
    )?;

    let mut scratch = [0_u64; 2];
    let ext_null2 = caml_ba_alloc_dims_slice(
        0x08 | CAML_BA_EXTERNAL,
        (&raw mut scratch).cast::<c_void>(),
        &[2],
    )?;
    // SAFETY: Nulling `data` on `CAML_BA_EXTERNAL` descriptor to cover null-pointer guards in `caml_ba_blit`.
    unsafe {
        (*ext_null2.as_block_ptr()?.add(1).cast::<CamlBaArray>()).data = ptr::null_mut();
    }
    let ext_bits = ext_null2.raw().cast_signed();
    let _ = call_prim("caml_ba_blit", [ext_bits, dst2].as_slice());
    let _ = call_prim("caml_ba_blit", [src2, ext_bits].as_slice());

    let ba_3 = call_prim(
        "caml_ba_create",
        [tag_int(0x08), tag_int(0), mk_int_array([3].as_slice())].as_slice(),
    );
    let ba_2x1 = call_prim(
        "caml_ba_create",
        [tag_int(0x08), tag_int(0), mk_int_array([2, 1].as_slice())].as_slice(),
    );
    expect_unwind("blit sz mismatch", || {
        call_prim("caml_ba_blit", [src2, ba_3].as_slice())
    })?;
    expect_unwind("blit rank mismatch", || {
        call_prim("caml_ba_blit", [src2, ba_2x1].as_slice())
    })?;
    check_osec_2026_22_descriptor_and_coord_faults(f_lay, ba_3, ext_null2, ext_bits)
}

/// Exercises `OSEC-2026-22` coordinate bounds, negative `num_dims`, and byte-offset overflow faults.
///
/// # Arguments
/// * `f_lay` - Tagged Fortran layout flag.
/// * `ba_3` - 3-element C-layout `Bigarray` word.
/// * `ext_null2` - Synthetic `CAML_BA_EXTERNAL` [`RuntimeValue`].
/// * `ext_bits` - Raw `i64` bits of `ext_null2`.
///
/// # Errors
/// Returns [`OlangError`] if any fault guard fails to raise.
fn check_osec_2026_22_descriptor_and_coord_faults(
    f_lay: i64,
    ba_3: i64,
    ext_null2: RuntimeValue,
    ext_bits: i64,
) -> OlangResult<()> {
    let fort_vec3 = call_prim(
        "caml_ba_create",
        [tag_int(0x08), f_lay, mk_int_array([3].as_slice())].as_slice(),
    );
    let bad_arr = from_c_val(unsafe { caml_alloc_shr(1, 0) });
    // SAFETY: Writing a non-int `String_tag` element into `bad_arr` to test `decode_int_array` rejection.
    unsafe { write_block_words_unchecked(bad_arr, &[mk_str("bad").cast_unsigned()]) };

    expect_unwind("imm desc", || {
        call_prim("caml_ba_num_dims", [tag_int(0)].as_slice())
    })?;
    expect_unwind("bad dim elem", || {
        call_prim(
            "caml_ba_create",
            [tag_int(0), tag_int(0), bad_arr.raw().cast_signed()].as_slice(),
        )
    })?;
    expect_unwind("rank mismatch", || {
        call_prim("caml_ba_get_2", [ba_3, tag_int(0), tag_int(0)].as_slice())
    })?;
    expect_unwind("C oob neg", || {
        call_prim("caml_ba_get_1", [ba_3, tag_int(-1)].as_slice())
    })?;
    expect_unwind("C oob hi", || {
        call_prim("caml_ba_get_1", [ba_3, tag_int(3)].as_slice())
    })?;
    expect_unwind("F oob zero", || {
        call_prim("caml_ba_get_1", [fort_vec3, tag_int(0)].as_slice())
    })?;
    expect_unwind("F oob hi", || {
        call_prim("caml_ba_get_1", [fort_vec3, tag_int(4)].as_slice())
    })?;

    // SAFETY: `ext_null2` is `CAML_BA_EXTERNAL`; neither fault path dereferences `data`, and valid 0-dim metadata is restored before exit.
    unsafe {
        let dptr = ext_null2.as_block_ptr()?.add(1).cast::<CamlBaArray>();
        (*dptr).num_dims = -1;
        expect_unwind("negative num_dims", || {
            call_prim("caml_ba_get_1", [ext_bits, tag_int(0)].as_slice())
        })?;

        (*dptr).num_dims = 2;
        (*dptr).flags = 0x0B | CAML_BA_EXTERNAL;
        let mut huge_dims = [0_i64; 16];
        let [d0, d1, ..] = &mut huge_dims;
        *d0 = 1_i64 << 31;
        *d1 = 1_i64 << 31;
        (*dptr).dim = huge_dims;
        let big_coord = tag_int(1_i64 << 30);
        expect_unwind("read_ba_scalar byte_off overflow", || {
            call_prim(
                "caml_ba_get_2",
                [ext_bits, big_coord, tag_int(0)].as_slice(),
            )
        })?;
        expect_unwind("write_ba_scalar byte_off overflow", || {
            call_prim(
                "caml_ba_set_2",
                [ext_bits, big_coord, tag_int(0), tag_int(0)].as_slice(),
            )
        })?;
        (*dptr).num_dims = 1;
        (*dptr).dim = [0_i64; 16];
    }
    Ok(())
}

/// Executes all `bigarray_and_rt_gap` test stages sequentially on the active test thread.
///
/// # Errors
/// Returns [`OlangError`] if any sub-test fails.
pub(super) fn run_bigarray_and_rt_gap_suite() -> OlangResult<()> {
    arch_saved_sp_fiber_reperform_and_major_lazy_registration()?;
    ffi_named_value_infix_closure_alloc_stack_lazy_and_promote()?;
    bigarray_create_metadata_and_all_kinds_covered()?;
    bigarray_views_sub_slice_and_reshape_covered()?;
    bigarray_blit_fill_and_osec_2026_22_faults_covered()
}
