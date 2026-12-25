// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! FFI fault traps, compiled C conformance dylibs, uniform closure currying, inline exception traps, and arena pools.

use super::ffi_callbacks_and_bigarray::{
    DetachTestThreadOnDrop, build_test_closure, c_ext1, cl1_addr, fn_ptr_addr, fn_ptr_void,
    sample_cl_add2, sample_cl_gc_mul2, sample_cl_inc, sample_cl_sum3, sample_cl4, sample_cl5,
    sample_cl6, void_ptr_to_fn,
};
use super::services_hash_marshal_events::ensure;
use olang_error::{OlangError, OlangResult};
use olang_rt::arch::{ArchCatchOutcome, olang_rt_arch_setjmp};
use olang_rt::compare::{FloatNanPolicy, StructuralOrdering, compare_values, seeded_hash};
use olang_rt::domain::CamlDomainState;
use olang_rt::ffi::bigarray::{
    CAML_BA_MAX_NUM_DIMS, CamlBaArray, caml_ba_alloc, caml_ba_byte_size,
};
use olang_rt::ffi::runtime_ops::{
    InlineArgBuffer, caml_hash, caml_output_value_to_buffer, caml_output_value_to_bytes,
    caml_runtime_events_user_write, olang_rt_alloc_double_array, olang_rt_apply_n, olang_rt_apply1,
    olang_rt_apply2, olang_rt_apply3, olang_rt_apply4, olang_rt_c_call_gc, olang_rt_domain_join,
    olang_rt_domain_spawn, olang_rt_lookup_method, olang_rt_note_inline_method_cache,
    olang_rt_push_inline_exn_trap, olang_rt_raise, olang_rt_release_inline_exn_trap,
    olang_rt_take_caught_exn, olang_rt_wasm_try_inline,
};
use olang_rt::ffi::{
    caml_alloc_custom, caml_alloc_initialized_string, caml_alloc_shr, caml_alloc_small,
    caml_c_thread_register, caml_c_thread_unregister, caml_copy_double, caml_copy_int32,
    caml_copy_int64, caml_copy_nativeint, caml_copy_string, caml_domain_state_ptr, caml_initialize,
    caml_modify, catch_caml_exception, from_c_val, promote_current_domain_minor, to_c_val,
};
use olang_rt::gc_major::MajorHeap;
use olang_rt::value::RuntimeValue;
use olang_types::ocaml_abi::{BlockTag, Wosize};
#[cfg(unix)]
use std::ffi::CString;
use std::ffi::{c_char, c_void};
use std::ptr;

/// Exercises both `Ordering::Greater` and `Ordering::Less` binary-search branches in `olang_rt_lookup_method`.
///
/// # Errors
/// Returns [`OlangError`] if either vtable binary-search probe fails.
pub(super) fn ffi_vtable_binary_search_both_halves() -> OlangResult<()> {
    let _detach = DetachTestThreadOnDrop;
    // SAFETY: Allocating and querying a 3-method object vtable on attached thread domain.
    unsafe {
        let _ = caml_domain_state_ptr();
        let cl_inc = build_test_closure(cl1_addr(sample_cl_inc), 1, &[]);
        let vt3 = from_c_val(caml_alloc_shr(8, 0));
        let vp3 = vt3.as_block_ptr()?;
        vp3.write(RuntimeValue::from_i64_wrapping(3).raw());
        vp3.add(1).write(RuntimeValue::from_i64_wrapping(0).raw());
        vp3.add(2).write(from_c_val(cl_inc).raw());
        vp3.add(3).write(RuntimeValue::from_i64_wrapping(10).raw());
        vp3.add(4).write(from_c_val(cl_inc).raw());
        vp3.add(5).write(RuntimeValue::from_i64_wrapping(20).raw());
        vp3.add(6).write(from_c_val(cl_inc).raw());
        vp3.add(7).write(RuntimeValue::from_i64_wrapping(30).raw());
        let obj3m = from_c_val(caml_alloc_shr(2, u32::from(BlockTag::Object.to_byte())));
        obj3m.as_block_ptr()?.write(vt3.raw());
        ensure(
            olang_rt_lookup_method(obj3m.raw().cast_signed(), 10, 777)
                == from_c_val(cl_inc).raw().cast_signed()
                && olang_rt_lookup_method(obj3m.raw().cast_signed(), 30, 778)
                    == from_c_val(cl_inc).raw().cast_signed(),
            "3-method vtable binary search both halves",
        )
    }
}

/// Runs `f` inside [`catch_caml_exception`] and verifies that an OCaml exception was raised.
///
/// # Arguments
/// * `msg` - Diagnostic failure message if `f` returns normally.
/// * `f` - Closure expected to unwind via `caml_raise*` / `olang_rt_raise`.
///
/// # Errors
/// Returns [`OlangError::RuntimeFault`] if `f` does not raise an OCaml exception.
fn expect_caml_unwind<T>(msg: &str, f: impl FnOnce() -> T) -> OlangResult<()> {
    let mut opt = Some(f);
    let out = catch_caml_exception(|| {
        if let Some(cb) = opt.take() {
            let _ = cb();
        }
        RuntimeValue::UNIT
    });
    ensure(matches!(out, ArchCatchOutcome::Raised(_)), msg)
}

/// Exercises all error-raising traps across `ffi/{mod,bigarray}.rs`.
///
/// # Errors
/// Returns [`OlangError`] if any invalid FFI input fails to unwind cleanly.
pub(super) fn ffi_alloc_and_bigarray_fault_traps() -> OlangResult<()> {
    let _detach = DetachTestThreadOnDrop;
    // SAFETY: All invalid alloc/bigarray FFI calls run inside `expect_caml_unwind`.
    unsafe {
        let ds = caml_domain_state_ptr();
        let bad_ba_desc = CamlBaArray {
            data: ptr::null_mut(),
            num_dims: 99,
            flags: 0,
            proxy: ptr::null_mut(),
            dim: [0; CAML_BA_MAX_NUM_DIMS],
        };
        let huge_dim = [1_i64 << 60];
        expect_caml_unwind("alloc_small(0)", || caml_alloc_small(0, 0))?;
        expect_caml_unwind("alloc_small(300)", || caml_alloc_small(300, 0))?;
        expect_caml_unwind("init_string(null)", || {
            caml_alloc_initialized_string(4, ptr::null())
        })?;
        expect_caml_unwind("alloc_custom(null)", || {
            caml_alloc_custom(ptr::null(), 8, 0, 0)
        })?;
        expect_caml_unwind("ba_byte_size(null)", || caml_ba_byte_size(ptr::null()))?;
        expect_caml_unwind("ba_byte_size(99)", || {
            caml_ba_byte_size(&raw const bad_ba_desc)
        })?;
        expect_caml_unwind("ba_alloc(-1)", || {
            caml_ba_alloc(0, -1, ptr::null_mut(), ptr::null())
        })?;
        expect_caml_unwind("ba_alloc(huge)", || {
            caml_ba_alloc(0x02, 1, ptr::null_mut(), huge_dim.as_ptr())
        })?;
        expect_caml_unwind("ba_alloc(99)", || {
            caml_ba_alloc(0, 99, ptr::null_mut(), huge_dim.as_ptr())
        })?;
        expect_caml_unwind("ba_alloc(null_dims)", || {
            caml_ba_alloc(0, 2, ptr::null_mut(), ptr::null())
        })?;
        expect_caml_unwind("alloc_double_array(-1)", || {
            olang_rt_alloc_double_array(ds, -1)
        })
    }
}

/// Exercises closure, vtable, `c_call_gc`, domain, `Marshal`, and `Runtime_events` FFI fault traps.
///
/// # Errors
/// Returns [`OlangError`] if any invalid `runtime_ops` FFI input fails to unwind cleanly.
pub(super) fn ffi_invalid_argument_and_fault_traps() -> OlangResult<()> {
    let _detach = DetachTestThreadOnDrop;
    // SAFETY: All invalid FFI calls are executed inside `expect_caml_unwind` traps.
    unsafe {
        let ds = caml_domain_state_ptr();
        let cl_inc = build_test_closure(cl1_addr(sample_cl_inc), 1, &[]);
        let (v1, v_neg) = (
            to_c_val(RuntimeValue::from_i64_wrapping(1)),
            to_c_val(RuntimeValue::from_i64_wrapping(-1)),
        );
        let s1 = caml_copy_string(c"abc".as_ptr());
        let args8 = [7_i64; 8];
        let e1: extern "C" fn(i64) -> i64 = c_ext1;
        let fp6: extern "C" fn(*mut CamlDomainState, i64, i64, i64, i64, i64, i64) -> i64 =
            sample_cl6;
        let (p1, addr6) = (fn_ptr_void(e1), fn_ptr_addr(fp6));

        let empty_vt = from_c_val(caml_alloc_shr(2, 0));
        empty_vt
            .as_block_ptr()?
            .write(RuntimeValue::from_i64_wrapping(0).raw());
        let miss_obj = from_c_val(caml_alloc_shr(2, u32::from(BlockTag::Object.to_byte())));
        miss_obj.as_block_ptr()?.write(empty_vt.raw());

        let cons_bad = caml_alloc_shr(2, 0);
        from_c_val(cons_bad)
            .as_block_ptr()?
            .write(RuntimeValue::from_i64_wrapping(999).raw());
        from_c_val(cons_bad)
            .as_block_ptr()?
            .add(1)
            .write(RuntimeValue::UNIT.raw());

        let dom_ok2 = olang_rt_domain_spawn(from_c_val(cl_inc).raw().cast_signed());
        let _ = olang_rt_domain_join(dom_ok2);

        let cl_1word = from_c_val(caml_alloc_shr(1, u32::from(BlockTag::Closure.to_byte())));
        let cl_null = build_test_closure(0, 1, &[]);
        let cl_zero_ar = build_test_closure(cl1_addr(sample_cl_inc), 1, &[]);
        from_c_val(cl_zero_ar).as_block_ptr()?.add(1).write(0);
        let cl_7w = build_test_closure(addr6, 1, &[RuntimeValue::from_i64_wrapping(1); 6]);
        let _ = olang_rt_apply1(ds, from_c_val(cl_7w).raw().cast_signed(), 3);
        let cl_81w = build_test_closure(addr6, 1, &[RuntimeValue::UNIT; 80]);
        let raw_unw_jh = Box::into_raw(Box::new(std::thread::spawn(|| -> ArchCatchOutcome {
            std::panic::resume_unwind(Box::new(0_u8))
        })));
        let dom_unw = from_c_val(caml_copy_int64(
            i64::try_from(raw_unw_jh.addr()).unwrap_or(0),
        ))
        .raw()
        .cast_signed();

        expect_caml_unwind("lookup_method", || {
            olang_rt_lookup_method(miss_obj.raw().cast_signed(), 999, 999)
        })?;
        expect_caml_unwind("apply1(null_code)", || {
            olang_rt_apply1(ptr::null_mut(), from_c_val(cl_null).raw().cast_signed(), 1)
        })?;
        expect_caml_unwind("apply1(1word)", || {
            olang_rt_apply1(ds, cl_1word.raw().cast_signed(), 1)
        })?;
        expect_caml_unwind("apply1(non_closure)", || {
            olang_rt_apply1(ds, from_c_val(s1).raw().cast_signed(), 1)
        })?;
        expect_caml_unwind("apply1(zero_arity)", || {
            olang_rt_apply1(ds, from_c_val(cl_zero_ar).raw().cast_signed(), 1)
        })?;
        expect_caml_unwind("apply1(81w)", || {
            olang_rt_apply1(ds, from_c_val(cl_81w).raw().cast_signed(), 1)
        })?;
        expect_caml_unwind("apply1(imm)", || olang_rt_apply1(ds, 1, 1))?;
        expect_caml_unwind("apply_n(0)", || olang_rt_apply_n(ds, 1, 0, ptr::null()))?;
        expect_caml_unwind("apply_n(null)", || olang_rt_apply_n(ds, 1, 2, ptr::null()))?;
        expect_caml_unwind("c_call_gc(null0)", || {
            olang_rt_c_call_gc(ds, ptr::null(), 0, ptr::null())
        })?;
        expect_caml_unwind("c_call_gc(null1)", || {
            olang_rt_c_call_gc(ds, ptr::null(), 1, args8.as_ptr())
        })?;
        expect_caml_unwind("c_call_gc(null_args)", || {
            olang_rt_c_call_gc(ds, p1, 1, ptr::null())
        })?;
        expect_caml_unwind("c_call_gc(99)", || {
            olang_rt_c_call_gc(ds, ptr::null(), 99, ptr::null())
        })?;
        expect_caml_unwind("domain_join(twice)", || olang_rt_domain_join(dom_ok2))?;
        expect_caml_unwind("domain_join(unwind)", || olang_rt_domain_join(dom_unw))?;
        expect_caml_unwind("marshal_bad_flag", || {
            caml_output_value_to_bytes(s1, cons_bad)
        })?;
        expect_caml_unwind("marshal_neg_ofs", || {
            caml_output_value_to_buffer(s1, v_neg, v1, s1, to_c_val(RuntimeValue::UNIT))
        })?;
        expect_caml_unwind("events_oob", || {
            caml_runtime_events_user_write(v1, s1, to_c_val(RuntimeValue::from_i64_wrapping(99)))
        })
    }
}

/// Win32 `kernel32.dll` dynamic library loader bindings for `#[cfg(windows)]` conformance `.dll` testing.
#[cfg(windows)]
mod win32_dll {
    use core::ffi::{c_char, c_void};

    unsafe extern "system" {
        /// Loads a Windows `.dll` module by UTF-16 path.
        pub(super) fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        /// Resolves an exported symbol address from a loaded `.dll` module.
        pub(super) fn GetProcAddress(
            h_module: *mut c_void,
            lp_proc_name: *const c_char,
        ) -> *mut c_void;
        /// Unloads a `.dll` module handle so its backing file lock on NTFS is released.
        pub(super) fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
    }
}

/// Compiles the conformance `.c` FFI stubs (`ffi_stubs.c`, `ffi_unboxed.c`, `ffi_alloc.c`) into a temporary shared library.
///
/// # Returns
/// Path to the compiled temporary shared library (`.dylib` / `.so` on POSIX, `.dll` on Windows).
///
/// # Errors
/// Returns [`OlangError`] if locating the workspace root or invoking the host C compiler fails.
fn compile_conformance_c_stubs_dylib() -> OlangResult<std::path::PathBuf> {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .parent()
        .and_then(std::path::Path::parent)
        .ok_or_else(|| OlangError::RuntimeFault {
            subsystem: "test",
            reason: String::from("workspace root"),
        })?;
    let inputs_dir =
        workspace_root.join("tests/conformance/12_stdlib_lazy_weak_ephemeron_ffi/Inputs");
    let dylib_path = std::env::temp_dir().join(format!(
        "libolang_ffi_conformance_{}.{}",
        std::process::id(),
        std::env::consts::DLL_EXTENSION
    ));

    #[cfg(unix)]
    {
        let mut cc_cmd = std::process::Command::new("cc");
        cc_cmd.arg("-shared").arg("-fPIC");
        #[cfg(target_os = "macos")]
        {
            cc_cmd.arg("-Wl,-undefined,dynamic_lookup");
        }
        #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
        {
            cc_cmd.arg("-arch").arg("x86_64");
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            cc_cmd.arg("-arch").arg("arm64");
        }
        let status = cc_cmd
            .arg("-I")
            .arg(manifest_dir.join("include"))
            .arg(inputs_dir.join("ffi_stubs.c"))
            .arg(inputs_dir.join("ffi_unboxed.c"))
            .arg(inputs_dir.join("ffi_alloc.c"))
            .arg("-o")
            .arg(&dylib_path)
            .status()
            .map_err(|e| OlangError::RuntimeFault {
                subsystem: "test",
                reason: format!("cc failed: {e}"),
            })?;
        ensure(status.success(), "cc shared build")?;
    }

    #[cfg(windows)]
    {
        let cur_exe = std::env::current_exe().map_err(|e| OlangError::RuntimeFault {
            subsystem: "test",
            reason: format!("current_exe failed: {e}"),
        })?;
        let exe_import_lib = cur_exe.with_extension("lib");
        let build_dir = std::env::temp_dir().join(format!("olang_ffi_dll_{}", std::process::id()));
        std::fs::create_dir_all(&build_dir).map_err(|e| OlangError::RuntimeFault {
            subsystem: "test",
            reason: format!("create_dir_all failed: {e}"),
        })?;
        let use_cl = std::process::Command::new("cl.exe").output().is_ok();
        let compiler = if use_cl { "cl.exe" } else { "clang-cl.exe" };
        let mut fe_arg = std::ffi::OsString::from("/Fe:");
        fe_arg.push(&dylib_path);
        let mut dll_cmd = std::process::Command::new(compiler);
        dll_cmd.current_dir(&build_dir);
        if !use_cl {
            #[cfg(target_arch = "aarch64")]
            dll_cmd.arg("--target=aarch64-pc-windows-msvc");
            #[cfg(target_arch = "x86_64")]
            dll_cmd.arg("--target=x86_64-pc-windows-msvc");
        }
        let status = dll_cmd
            .arg("/nologo")
            .arg("/LD")
            .arg("/DCAML_DLL")
            .arg("/I")
            .arg(manifest_dir.join("include"))
            .arg(inputs_dir.join("ffi_stubs.c"))
            .arg(inputs_dir.join("ffi_unboxed.c"))
            .arg(inputs_dir.join("ffi_alloc.c"))
            .arg(fe_arg)
            .arg("/link")
            .arg(&exe_import_lib)
            .status()
            .map_err(|e| OlangError::RuntimeFault {
                subsystem: "test",
                reason: format!("{compiler} /LD failed: {e}"),
            })?;
        let _ = std::fs::remove_dir_all(&build_dir);
        ensure(status.success(), "MSVC /LD DLL build")?;
    }

    Ok(dylib_path)
}

/// Compiles and links the conformance `.c` FFI stubs (`ffi_stubs.c`, `ffi_unboxed.c`, `ffi_alloc.c`)
/// against `<caml/*.h>` and executes them end-to-end against `olang-rt` including mid-stub GC callbacks.
///
/// # Errors
/// Returns [`OlangError`] if compiling, loading, symbol lookup, or any conformance C FFI stub invocation fails.
pub(super) fn real_c_conformance_stubs_end_to_end() -> OlangResult<()> {
    unsafe {
        let _ = caml_c_thread_unregister();
    }
    let dylib_path = compile_conformance_c_stubs_dylib()?;
    let _detach = DetachTestThreadOnDrop;

    // SAFETY: Loading and invoking compiled conformance C stubs against in-process `olang-rt`.
    unsafe {
        let _ = caml_domain_state_ptr();
        #[cfg(unix)]
        let (handle, p_affine, p_sum7, p_mix, p_alloc) = {
            let c_path = CString::new(dylib_path.to_string_lossy().as_bytes()).map_err(|e| {
                OlangError::RuntimeFault {
                    subsystem: "test",
                    reason: format!("{e}"),
                }
            })?;
            let h = libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
            ensure(!h.is_null(), "dlopen")?;
            (
                h,
                libc::dlsym(h, c"olang_affine_noalloc".as_ptr()),
                libc::dlsym(h, c"olang_sum7_bytecode".as_ptr()),
                libc::dlsym(h, c"olang_mix_unboxed_bytecode".as_ptr()),
                libc::dlsym(h, c"olang_alloc_and_callback_gc".as_ptr()),
            )
        };

        #[cfg(windows)]
        let (handle, p_affine, p_sum7, p_mix, p_alloc) = {
            let wide_path: Vec<u16> = dylib_path
                .to_string_lossy()
                .encode_utf16()
                .chain(core::iter::once(0))
                .collect();
            let h = win32_dll::LoadLibraryW(wide_path.as_ptr());
            ensure(!h.is_null(), "LoadLibraryW")?;
            (
                h,
                win32_dll::GetProcAddress(h, c"olang_affine_noalloc".as_ptr()),
                win32_dll::GetProcAddress(h, c"olang_sum7_bytecode".as_ptr()),
                win32_dll::GetProcAddress(h, c"olang_mix_unboxed_bytecode".as_ptr()),
                win32_dll::GetProcAddress(h, c"olang_alloc_and_callback_gc".as_ptr()),
            )
        };

        ensure(
            !p_affine.is_null() && !p_sum7.is_null() && !p_mix.is_null() && !p_alloc.is_null(),
            "conformance stub symbol lookup",
        )?;

        let affine_fn: unsafe extern "C" fn(i64, i64) -> i64 = void_ptr_to_fn(p_affine);
        let sum7_bc_fn: unsafe extern "C" fn(*mut i64, i32) -> i64 = void_ptr_to_fn(p_sum7);
        let mix_bc_fn: unsafe extern "C" fn(i64, i64, i64, i64, i64) -> i64 = void_ptr_to_fn(p_mix);
        let alloc_cb_fn: unsafe extern "C" fn(i64, i64) -> i64 = void_ptr_to_fn(p_alloc);

        let v = |n: i64| to_c_val(RuntimeValue::from_i64_wrapping(n));
        let mut argv7 = [v(1), v(2), v(3), v(4), v(5), v(6), v(7)];
        // (2 * 10) - 3 + 7 = 24
        ensure(
            from_c_val(affine_fn(v(10), v(3))).to_int63()?.raw() == 24
                && from_c_val(sum7_bc_fn(argv7.as_mut_ptr(), 7))
                    .to_int63()?
                    .raw()
                    == 140,
            "ffi_stubs",
        )?;

        let mixed = mix_bc_fn(
            caml_copy_double(1.5),
            caml_copy_int32(2),
            caml_copy_int64(3),
            caml_copy_nativeint(4),
            v(5),
        );
        ensure(
            (from_c_val(mixed).read_double()? - 17.0).abs() < f64::EPSILON,
            "ffi_unboxed (1.5*2 + 2 + 3 + 4 + 5 = 17.0)",
        )?;

        let v_cb = build_test_closure(cl1_addr(sample_cl_gc_mul2), 1, &[]);
        let v_seed = caml_alloc_small(2, 0);
        let seed_ptr = from_c_val(v_seed).as_block_ptr()?.cast::<i64>();
        caml_initialize(seed_ptr, v(21));
        caml_initialize(seed_ptr.add(1), v(99));
        let out_tup = from_c_val(alloc_cb_fn(v_seed, v_cb));
        ensure(
            out_tup.read_field(0)?.read_field(0)?.to_int63()?.raw() == 21
                && out_tup.read_field(1)?.to_int63()?.raw() == 42
                && out_tup.read_field(2)?.to_int63()?.raw() == 99,
            "ffi_alloc CAMLparam2 + CAMLlocal3 mid-stub GC promotion",
        )?;

        #[cfg(unix)]
        {
            let _ = libc::dlclose(handle);
        }
        #[cfg(windows)]
        {
            let _ = win32_dll::FreeLibrary(handle);
        }
        let _ = std::fs::remove_file(&dylib_path);
        let _ = ptr::null::<c_char>();
    }
    Ok(())
}

/// Static 2-word `{ last_vtable, cached_closure }` slot exercising `olang_rt_note_inline_method_cache`.
static TEST_IC_SLOT: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0xDEAD_BEEF),
    std::sync::atomic::AtomicU64::new(0xCAFE_BABE),
];

/// Exercises [`InlineArgBuffer`] inline/overflow paths, `try_fast_apply1` across `0..=3` captures,
/// and `olang_rt_apply2` / `olang_rt_apply3` / `olang_rt_apply4`.
///
/// # Errors
/// Returns [`OlangError`] if any closure fast-path or buffer invariant fails.
pub(super) fn inline_arg_buffer_and_fast_apply_arities_cover_all_branches() -> OlangResult<()> {
    let small = InlineArgBuffer::<4>::from_i64_slice(&[10, 20, 30]);
    let mut big = InlineArgBuffer::<4>::from_i64_slice(&[1, 2, 3, 4, 5]);
    let env_src = [100_u64, 200_u64, 300_u64];
    // SAFETY: `env_src` has 3 readable `u64` words.
    let mut env_inl =
        unsafe { InlineArgBuffer::<6>::from_env_and_args(env_src.as_ptr(), 3, &[400]) };
    // SAFETY: `env_src` has 3 readable `u64` words; total `3 + 3 = 6 > 4` exercises `OverflowHeap`.
    let env_ovf =
        unsafe { InlineArgBuffer::<4>::from_env_and_args(env_src.as_ptr(), 3, &[4, 5, 6]) };
    ensure(
        small.as_slice() == [10, 20, 30]
            && big.as_mut_slice().len() == 5
            && env_inl.as_mut_slice() == [100, 200, 300, 400]
            && env_ovf.as_slice() == [100, 200, 300, 4, 5, 6]
            && !format!("{small:?}{big:?}").is_empty(),
        "InlineArgBuffer inline and overflow variants",
    )?;

    // SAFETY: Exercising `olang_rt_apply1..4` across 0, 1, 2, 3, and 4 captures.
    let _detach = DetachTestThreadOnDrop;
    unsafe {
        let ds = caml_domain_state_ptr();
        let u1 = RuntimeValue::from_i64_wrapping(2);
        let fp2: extern "C" fn(*mut CamlDomainState, i64, i64) -> i64 = sample_cl_add2;
        let fp3: extern "C" fn(*mut CamlDomainState, i64, i64, i64) -> i64 = sample_cl_sum3;
        let fp4: extern "C" fn(*mut CamlDomainState, i64, i64, i64, i64) -> i64 = sample_cl4;
        let fp5: extern "C" fn(*mut CamlDomainState, i64, i64, i64, i64, i64) -> i64 = sample_cl5;

        let cl_cap0 = from_c_val(build_test_closure(cl1_addr(sample_cl_inc), 1, &[]))
            .raw()
            .cast_signed();
        let cl_cap1 = from_c_val(build_test_closure(fn_ptr_addr(fp2), 1, &[u1]))
            .raw()
            .cast_signed();
        let cl_cap2 = from_c_val(build_test_closure(fn_ptr_addr(fp3), 1, &[u1, u1]))
            .raw()
            .cast_signed();
        let cl_cap3 = from_c_val(build_test_closure(fn_ptr_addr(fp4), 1, &[u1, u1, u1]))
            .raw()
            .cast_signed();
        let cl_cap4 = from_c_val(build_test_closure(fn_ptr_addr(fp5), 1, &[u1, u1, u1, u1]))
            .raw()
            .cast_signed();
        let cl_ar3 = from_c_val(build_test_closure(fn_ptr_addr(fp3), 3, &[]))
            .raw()
            .cast_signed();
        let cl_ar4 = from_c_val(build_test_closure(fn_ptr_addr(fp4), 4, &[]))
            .raw()
            .cast_signed();
        let cl_ar5 = from_c_val(build_test_closure(fn_ptr_addr(fp5), 5, &[]))
            .raw()
            .cast_signed();

        let v3 = RuntimeValue::from_i64_wrapping(3).raw().cast_signed();
        let r0 = olang_rt_apply1(ds, cl_cap0, v3);
        let r1 = olang_rt_apply1(ds, cl_cap1, v3);
        let r2 = olang_rt_apply1(ds, cl_cap2, v3);
        let r3 = olang_rt_apply1(ds, cl_cap3, v3);
        let r4 = olang_rt_apply1(ds, cl_cap4, v3);
        let cl_null_code = from_c_val(build_test_closure(0, 1, &[]))
            .raw()
            .cast_signed();
        expect_caml_unwind("apply1(0)", || olang_rt_apply1(ds, 0, v3))?;
        expect_caml_unwind("apply1(null_code)", || {
            olang_rt_apply1(ds, cl_null_code, v3)
        })?;
        let p2 = olang_rt_apply2(ds, cl_ar4, v3, v3);
        let p3 = olang_rt_apply3(ds, cl_ar4, v3, v3, v3);
        let sat3 = olang_rt_apply3(ds, cl_ar3, v3, v3, v3);
        let sat4 = olang_rt_apply4(ds, cl_ar4, v3, v3, v3, v3);
        let p4_of_5 = olang_rt_apply4(ds, cl_ar5, v3, v3, v3, v3);
        let sat5 = olang_rt_apply1(ds, p4_of_5, v3);
        let via_p2 = olang_rt_apply2(ds, p2, v3, v3);
        let via_p3 = olang_rt_apply1(ds, p3, v3);
        let mut wide20 = [0_i64; 20];
        wide20.fill(v3);
        expect_caml_unwind("apply_n(20)", || {
            olang_rt_apply_n(ds, cl_ar4, 20, wide20.as_ptr())
        })?;
        ensure(
            r0 != 0
                && r1 != 0
                && r2 != 0
                && r3 != 0
                && r4 != 0
                && sat3 != 0
                && sat5 != 0
                && sat4 == via_p2
                && sat4 == via_p3,
            "fast apply1 0..=4 captures and apply2..4",
        )?;

        TEST_IC_SLOT[0].store(0xDEAD_BEEF, std::sync::atomic::Ordering::Relaxed);
        TEST_IC_SLOT[1].store(0xCAFE_BABE, std::sync::atomic::Ordering::Relaxed);
        let slot_ptr = TEST_IC_SLOT.as_ptr().cast_mut().cast::<u64>();
        olang_rt_note_inline_method_cache(slot_ptr);
        let _ = caml_alloc_small(1, 0);
        promote_current_domain_minor()?;
        ensure(
            TEST_IC_SLOT[0].load(std::sync::atomic::Ordering::Relaxed) == 0
                && TEST_IC_SLOT[1].load(std::sync::atomic::Ordering::Relaxed) == 0,
            "minor GC invalidates registered 2-word inline method cache slots",
        )
    }
}

/// Covers [`olang_rt::ffi::StackFirstBuf`], [`olang_rt::ffi::RetiredMinorArenaPool`],
/// `@olang_rt_caml_{compare,equal,notequal}`, immediate vs. block comparisons, `seeded_hash`
/// zero-budget edges, `Float.nan`, `-0.0 == +0.0`, and structural cycles.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn stack_first_buf_and_host_arena_pool_coverage() -> OlangResult<()> {
    use olang_rt::ffi::{ArenaPoolCapacity, RetiredMinorArenaPool, StackFirstBuf};
    use olang_rt::ports::{HostMemoryPort, OsMemoryPort};

    let mut sbuf = StackFirstBuf::<u64, 2>::new(0);
    ensure(
        sbuf.is_empty() && !sbuf.is_spilled() && sbuf.as_slice().is_empty(),
        "empty StackFirstBuf",
    )?;
    sbuf.push(10);
    sbuf.push(20);
    if let Some(first) = sbuf.as_mut_slice().first_mut() {
        *first = 11;
    }
    ensure(
        !sbuf.is_spilled() && sbuf.len() == 2 && sbuf.as_slice() == [11, 20],
        "inline StackFirstBuf",
    )?;
    sbuf.push(30);
    sbuf.extend_slice(&[40, 50]);
    if let Some(spilled_first) = sbuf.as_mut_slice().first_mut() {
        *spilled_first = 12;
    }
    ensure(
        sbuf.is_spilled()
            && !sbuf.is_empty()
            && sbuf.len() == 5
            && sbuf.as_slice() == [12, 20, 30, 40, 50]
            && !format!("{sbuf:?}").is_empty(),
        "spilled StackFirstBuf",
    )?;

    let pool = RetiredMinorArenaPool::new(ArenaPoolCapacity::new(1));
    let r1 = HostMemoryPort.reserve_arena(16_384, 4096)?;
    let r2 = HostMemoryPort.reserve_arena(16_384, 4096)?;
    // SAFETY: `r1` and `r2` are freshly reserved from `HostMemoryPort`.
    unsafe {
        pool.recycle_or_release(r1, &HostMemoryPort)?;
        pool.recycle_or_release(r2, &HostMemoryPort)?;
        let hit = pool
            .acquire_matching(16_384, 4096)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "test",
                reason: String::from("expected warm HostMemoryPort arena"),
            })?;
        HostMemoryPort.release_arena(hit)
    }
}

/// Covers `@olang_rt_caml_{compare,equal,notequal}`, immediate vs. block comparisons, `seeded_hash`
/// zero-budget edges, `Float.nan`, `-0.0 == +0.0`, and structural cycles.
///
/// # Errors
/// Returns [`OlangError`] on failure.
pub(super) fn fast_immediate_compare_and_seeded_hash_coverage() -> OlangResult<()> {
    use olang_rt::compare::hash_immediate_u30;
    use olang_rt::ffi::runtime_ops::{
        olang_rt_caml_compare, olang_rt_caml_equal, olang_rt_caml_notequal,
    };
    use olang_rt::ports::HostMemoryPort;

    let mut heap = MajorHeap::new(HostMemoryPort);
    let neg_v = RuntimeValue::from_i64_wrapping(-42);
    let pos_v = RuntimeValue::from_i64_wrapping(42);
    let nan_blk = heap.alloc_double(f64::NAN)?;
    let neg_zero = heap.alloc_double(-0.0)?;
    let pos_zero = heap.alloc_double(0.0)?;
    let two = Wosize::new(2)?;
    let tup_a = heap.alloc_shr(two, BlockTag::Structured(0), pos_v.raw(), None)?;
    let tup_b = heap.alloc_shr(two, BlockTag::Structured(0), pos_v.raw(), None)?;
    let cyc_a = heap.alloc_shr(two, BlockTag::Structured(0), pos_v.raw(), None)?;
    let cyc_b = heap.alloc_shr(two, BlockTag::Structured(0), pos_v.raw(), None)?;

    // SAFETY: Initializing tuple fields, structural cycles, and running comparison/hash primitives.
    unsafe {
        let _ = caml_domain_state_ptr();
        tup_a.write_field_init(0, pos_zero)?;
        tup_a.write_field_init(1, neg_v)?;
        tup_b.write_field_init(0, pos_zero)?;
        tup_b.write_field_init(1, pos_v)?;
        cyc_a.write_field_init(1, cyc_a)?;
        cyc_b.write_field_init(1, cyc_b)?;

        ensure(
            compare_values(neg_v, neg_v, FloatNanPolicy::Ieee754)? == StructuralOrdering::Equal
                && compare_values(neg_v, pos_v, FloatNanPolicy::Ieee754)?
                    == StructuralOrdering::Less
                && compare_values(pos_v, neg_v, FloatNanPolicy::Ieee754)?
                    == StructuralOrdering::Greater
                && compare_values(nan_blk, nan_blk, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Equal
                && compare_values(nan_blk, nan_blk, FloatNanPolicy::Ieee754)?
                    == StructuralOrdering::Unordered
                && compare_values(neg_zero, pos_zero, FloatNanPolicy::Ieee754)?
                    == StructuralOrdering::Equal
                && compare_values(tup_a, tup_b, FloatNanPolicy::TotalOrder)?
                    == StructuralOrdering::Less
                && compare_values(cyc_a, cyc_b, FloatNanPolicy::Ieee754)?
                    == StructuralOrdering::Equal,
            "compare_values immediate, NaN, signed zero, shared child, and cycle invariants",
        )?;

        let c_neg = to_c_val(neg_v);
        let c_pos = to_c_val(pos_v);
        let c_nan = to_c_val(nan_blk);
        let c_z = to_c_val(RuntimeValue::from_i64_wrapping(0));
        let c_ten = to_c_val(RuntimeValue::from_i64_wrapping(10));
        ensure(
            olang_rt_caml_compare(c_neg, c_pos) == to_c_val(RuntimeValue::from_i64_wrapping(-1))
                && olang_rt_caml_compare(c_pos, c_pos) == c_z
                && olang_rt_caml_compare(c_pos, c_neg)
                    == to_c_val(RuntimeValue::from_i64_wrapping(1))
                && olang_rt_caml_compare(c_neg, c_nan)
                    == to_c_val(RuntimeValue::from_i64_wrapping(-1))
                && olang_rt_caml_equal(c_pos, c_pos) == to_c_val(RuntimeValue::TRUE)
                && olang_rt_caml_equal(c_neg, c_pos) == to_c_val(RuntimeValue::FALSE)
                && olang_rt_caml_equal(c_nan, c_nan) == to_c_val(RuntimeValue::FALSE)
                && olang_rt_caml_notequal(c_neg, c_pos) == to_c_val(RuntimeValue::TRUE)
                && olang_rt_caml_notequal(c_pos, c_pos) == to_c_val(RuntimeValue::FALSE)
                && olang_rt_caml_notequal(c_nan, c_nan) == to_c_val(RuntimeValue::TRUE),
            "olang_rt_caml_{compare,equal,notequal} fast immediate and block paths",
        )?;

        let h_fast = seeded_hash(10, 100, 7, pos_v)?;
        let h_tup = seeded_hash(10, 100, 7, tup_a)?;
        let zero_meaningful = seeded_hash(0, 100, 7, pos_v)?;
        let zero_total = seeded_hash(10, 0, 7, pos_v)?;
        ensure(
            u32::try_from(h_fast.raw()).unwrap_or(0) == hash_immediate_u30(7, pos_v.raw())
                && h_tup.raw() >= 0
                && zero_meaningful == zero_total
                && caml_hash(c_ten, c_ten, c_z, c_pos)
                    == to_c_val(RuntimeValue::from_i64_wrapping(i64::from(
                        hash_immediate_u30(0, pos_v.raw()),
                    )))
                && caml_hash(c_z, c_ten, c_z, c_pos) == caml_hash(c_ten, c_z, c_z, c_pos),
            "seeded_hash and caml_hash immediate fast path + zero-budget edges",
        )
    }
}

/// Verifies that a foreign thread attaching via `caml_c_thread_register` and exiting **without**
/// calling `caml_c_thread_unregister` detaches automatically via RAII `thread_local!` / `FlsAlloc` teardown.
///
/// # Errors
/// Returns [`OlangError`] if thread spawn, registration, or automatic exit detach fails.
pub(super) fn foreign_thread_auto_detach_on_exit_without_unregister() -> OlangResult<()> {
    unsafe {
        let _ = caml_c_thread_unregister();
    }
    let handle = std::thread::spawn(|| -> i32 {
        // SAFETY: Exercising unattached `unregister -> 0`, `register -> 1`, young allocation, and exit without unregister!
        unsafe {
            let unattached = caml_c_thread_unregister();
            let attached = caml_c_thread_register();
            let blk = caml_alloc_small(2, 0);
            i32::from(unattached == 0 && attached == 1 && blk != 0)
        }
    });
    let status = handle.join().map_err(|_| OlangError::RuntimeFault {
        subsystem: "test",
        reason: String::from("foreign thread panicked"),
    })?;
    ensure(
        status == 1,
        "foreign thread registered and exited cleanly via TLS destructor",
    )?;

    for _wave in 0..4 {
        let mut workers = Vec::with_capacity(6);
        for idx in 0_i64..6 {
            workers.push(std::thread::spawn(move || -> OlangResult<i32> {
                // SAFETY: Concurrent short-lived foreign threads attach, allocate in their minor arenas,
                // optionally promote minor heaps, and exit without explicit `caml_c_thread_unregister()`
                // to stress ABA heap recycling between Win32 `FlsAlloc` and `.CRT$XL*` teardown.
                unsafe {
                    let reg = caml_c_thread_register();
                    let blk = caml_alloc_small(2, 0);
                    let tagged = to_c_val(RuntimeValue::from_i64_wrapping(idx));
                    caml_modify(from_c_val(blk).as_block_ptr()?.cast::<i64>(), tagged);
                    if idx.rem_euclid(2) == 0 {
                        promote_current_domain_minor()?;
                    }
                    Ok(i32::from(
                        reg == 1 && blk != 0 && !caml_domain_state_ptr().is_null(),
                    ))
                }
            }));
        }
        for worker in workers {
            let ok = worker.join().map_err(|_| OlangError::RuntimeFault {
                subsystem: "test",
                reason: String::from("concurrent foreign churn worker panicked"),
            })??;
            ensure(
                ok == 1,
                "concurrent foreign thread ABA exit-teardown churn succeeded",
            )?;
        }
    }
    Ok(())
}

/// Uniform `(ds, clos_ptr, a0..a9)` 10-argument callback reading captured word at `Field(clos, 2)`.
///
/// # Arguments
/// * `_ds` - Executing `*mut CamlDomainState`.
/// * `clos` - Raw uniform `Closure_tag` block word.
/// * `a0` - Tagged integer argument 0.
/// * `a1` - Tagged integer argument 1.
/// * `a2` - Tagged integer argument 2.
/// * `a3` - Tagged integer argument 3.
/// * `a4` - Tagged integer argument 4.
/// * `a5` - Tagged integer argument 5.
/// * `a6` - Tagged integer argument 6.
/// * `a7` - Tagged integer argument 7.
/// * `a8` - Tagged integer argument 8.
/// * `a9` - Tagged integer argument 9.
///
/// # Returns
/// Tagged integer sum of captured slot plus `a0..a9`.
///
/// # Safety
/// `clos` must be a live `Closure_tag` block with a tagged integer at `Field(clos, 2)`.
unsafe extern "C" fn uniform_sum10_entry(
    _ds: *mut CamlDomainState,
    clos: i64,
    a0: i64,
    a1: i64,
    a2: i64,
    a3: i64,
    a4: i64,
    a5: i64,
    a6: i64,
    a7: i64,
    a8: i64,
    a9: i64,
) -> i64 {
    let p = ptr::with_exposed_provenance::<u64>(usize::try_from(clos.cast_unsigned()).unwrap_or(0));
    // SAFETY: `Field(clos, 2)` stores the captured tagged base integer.
    let cap = unsafe { p.add(2).read().cast_signed() >> 1 };
    let args = [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9];
    let mut sum = cap;
    for v in args {
        sum = sum.saturating_add(v >> 1);
    }
    to_c_val(RuntimeValue::from_i64_wrapping(sum))
}

/// Uniform 2-argument curried producer returning an inner uniform 1-argument closure for over-application.
///
/// # Arguments
/// * `_ds` - Executing `*mut CamlDomainState`.
/// * `clos` - Raw uniform `Closure_tag` block word.
/// * `a0` - First tagged integer argument.
/// * `a1` - Second tagged integer argument.
///
/// # Returns
/// Inner uniform arity-1 closure capturing `cap + a0 + a1`.
///
/// # Safety
/// `clos` must be a live uniform `Closure_tag` block with captured integer at `Field(clos, 2)`.
unsafe extern "C" fn uniform_curry2_then_1(
    _ds: *mut CamlDomainState,
    clos: i64,
    a0: i64,
    a1: i64,
) -> i64 {
    let p = ptr::with_exposed_provenance::<u64>(usize::try_from(clos.cast_unsigned()).unwrap_or(0));
    // SAFETY: `Field(clos, 2)` holds captured tagged integer.
    let cap = unsafe { p.add(2).read().cast_signed() >> 1 };
    let acc = cap.saturating_add(a0 >> 1).saturating_add(a1 >> 1);
    mk_uniform_closure_for_test(uniform_unary_leaf_addr(), 1, acc)
}

/// Uniform 1-argument leaf callback adding captured `Field(clos, 2)` to `x`.
///
/// # Arguments
/// * `_ds` - Executing `*mut CamlDomainState`.
/// * `clos` - Raw uniform `Closure_tag` block word.
/// * `x` - Tagged integer argument.
///
/// # Returns
/// Tagged integer sum `cap + x`.
///
/// # Safety
/// `clos` must be a live uniform `Closure_tag` block with captured integer at `Field(clos, 2)`.
unsafe extern "C" fn uniform_unary_leaf(_ds: *mut CamlDomainState, clos: i64, x: i64) -> i64 {
    let p = ptr::with_exposed_provenance::<u64>(usize::try_from(clos.cast_unsigned()).unwrap_or(0));
    // SAFETY: `Field(clos, 2)` holds captured tagged integer.
    let cap = unsafe { p.add(2).read().cast_signed() >> 1 };
    to_c_val(RuntimeValue::from_i64_wrapping(cap.saturating_add(x >> 1)))
}

/// Returns raw `usize` address of [`uniform_unary_leaf`].
///
/// # Returns
/// Code pointer address as `usize`.
fn uniform_unary_leaf_addr() -> usize {
    let f: unsafe extern "C" fn(*mut CamlDomainState, i64, i64) -> i64 = uniform_unary_leaf;
    // SAFETY: Thin `extern "C"` function pointer has `usize` layout.
    unsafe { ptr::from_ref(&f).cast::<usize>().read() }
}

/// Allocates a 1-capture `UNIFORM_CLOS_ABI_TAG_BIT` `Closure_tag` block in `MajorHeap`.
///
/// # Arguments
/// * `code_addr` - Compiled `extern "C"` entrypoint address.
/// * `arity` - Uniform closure parameter arity (`>= 1`).
/// * `captured_int` - Signed integer stored tagged at `Field(clos, 2)`.
///
/// # Returns
/// Raw `i64` closure block word.
fn mk_uniform_closure_for_test(code_addr: usize, arity: u64, captured_int: i64) -> i64 {
    use olang_rt::ffi::runtime_ops::UNIFORM_CLOS_ABI_TAG_BIT;
    use olang_types::ocaml_abi::BlockTag;
    // SAFETY: Allocating 3-word `Closure_tag` block and initializing `[code, closinfo, cap]`.
    unsafe {
        let cl = caml_alloc_shr(3, u32::from(BlockTag::Closure.to_byte()));
        let p = ptr::with_exposed_provenance_mut::<u64>(
            usize::try_from(cl.cast_unsigned()).unwrap_or(0),
        );
        p.write(u64::try_from(code_addr).unwrap_or(0));
        p.add(1).write(UNIFORM_CLOS_ABI_TAG_BIT | (arity << 1) | 1);
        p.add(2)
            .write(RuntimeValue::from_i64_wrapping(captured_int).raw());
        cl
    }
}

/// Exercises Phase 3B.1 `UNIFORM_CLOS_ABI_TAG_BIT` direct closure dispatch, partial currying across
/// `rem_arity = 1..=8` and `> 8` step-curried (`10`-arg closure), and over-application.
///
/// # Errors
/// Returns [`OlangError`] if any uniform closure partial/exact/over-application result mismatches.
pub(super) fn phase_3b1_uniform_closure_partial_currying_and_overapply() -> OlangResult<()> {
    let f10: unsafe extern "C" fn(
        *mut CamlDomainState,
        i64,
        i64,
        i64,
        i64,
        i64,
        i64,
        i64,
        i64,
        i64,
        i64,
        i64,
    ) -> i64 = uniform_sum10_entry;
    let f2_1: unsafe extern "C" fn(*mut CamlDomainState, i64, i64, i64) -> i64 =
        uniform_curry2_then_1;
    // SAFETY: Exercising `olang_rt_apply1..4` and `olang_rt_apply_n` on live uniform closures.
    unsafe {
        let ds = caml_domain_state_ptr();
        let addr10 = ptr::from_ref(&f10).cast::<usize>().read();
        let addr2_1 = ptr::from_ref(&f2_1).cast::<usize>().read();
        let cl10 = mk_uniform_closure_for_test(addr10, 10, 100);
        let ten_args: [i64; 10] =
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map(|n| to_c_val(RuntimeValue::from_i64_wrapping(n)));

        // Exercise every `select_uniform_partial_trampoline(rem_arity)` branch (`rem_arity = 9` -> `> 8` step-curried,
        // and `rem_arity = 8, 7, 6, 5, 4, 3, 2, 1`):
        for first_k in 1..=9_usize {
            let p = olang_rt_apply_n(
                ds,
                cl10,
                i64::try_from(first_k).unwrap_or(1),
                ten_args.as_ptr(),
            );
            let rem = 10_usize.saturating_sub(first_k);
            let tail_ptr = ten_args.as_ptr().add(first_k);
            let out = match rem {
                1 => olang_rt_apply1(ds, p, *tail_ptr),
                2 => olang_rt_apply2(ds, p, *tail_ptr, *tail_ptr.add(1)),
                3 => olang_rt_apply3(ds, p, *tail_ptr, *tail_ptr.add(1), *tail_ptr.add(2)),
                4 => olang_rt_apply4(
                    ds,
                    p,
                    *tail_ptr,
                    *tail_ptr.add(1),
                    *tail_ptr.add(2),
                    *tail_ptr.add(3),
                ),
                _ => olang_rt_apply_n(ds, p, i64::try_from(rem).unwrap_or(1), tail_ptr),
            };
            ensure(
                out == to_c_val(RuntimeValue::from_i64_wrapping(155)),
                "uniform 10-arg closure partial + remainder saturation == 155",
            )?;
        }

        // Exercise uniform over-application (`arity 2` returning uniform `arity 1`, applied to 3 args at once):
        let cl_over = mk_uniform_closure_for_test(addr2_1, 2, 50);
        let over_out = olang_rt_apply3(ds, cl_over, ten_args[0], ten_args[1], ten_args[2]);
        ensure(
            over_out == to_c_val(RuntimeValue::from_i64_wrapping(56)),
            "uniform over-application (50 + 1 + 2 + 3 == 56)",
        )
    }
}

/// Outlined `try` body helper returning `env + 10` normally for `olang_rt_wasm_try_inline`.
///
/// # Arguments
/// * `env_addr` - Exposed provenance address of a stack `u64` word.
///
/// # Returns
/// `*env_addr + 10`.
extern "C" fn wasm_try_inline_ok_body(env_addr: usize) -> u64 {
    // SAFETY: `env_addr` points to a stack `u64` word in `inline_cfg_exn_traps_and_wasm_try_inline_covered`.
    unsafe {
        let _ = caml_domain_state_ptr();
        let base = ptr::with_exposed_provenance::<u64>(env_addr).read();
        base.saturating_add(10)
    }
}

/// Outlined `try` body helper raising its `*env_addr` exception word via `olang_rt_raise`.
///
/// # Arguments
/// * `env_addr` - Exposed provenance address of a stack `i64` exception packet word.
///
/// # Returns
/// Diverges via `olang_rt_raise`.
extern "C" fn wasm_try_inline_raise_body(env_addr: usize) -> u64 {
    // SAFETY: `env_addr` points to a stack `i64` exception word; active trap is installed by `olang_rt_wasm_try_inline`.
    unsafe {
        let ds = caml_domain_state_ptr();
        let exn = ptr::with_exposed_provenance::<i64>(env_addr).read();
        olang_rt_raise(ds, exn)
    }
}

/// Helper exercising `@olang_rt_push_inline_exn_trap` + `@olang_rt_arch_setjmp` across both normal and throwing runs.
///
/// # Arguments
/// * `ds` - Active [`CamlDomainState`] pointer.
/// * `should_raise` - Whether to invoke `olang_rt_raise` inside the inline trap region.
/// * `exn_val` - Exception packet word raised when `should_raise` is `true`.
///
/// # Returns
/// Normal tagged `77` or caught `exn_val`.
///
/// # Safety
/// `ds` must point to the active thread's [`CamlDomainState`].
#[inline(never)]
unsafe fn run_native_inline_setjmp_trial(
    ds: *mut CamlDomainState,
    should_raise: bool,
    exn_val: i64,
) -> i64 {
    // SAFETY: Installing inline trap and calling `olang_rt_arch_setjmp` in the same frame before `olang_rt_raise`.
    unsafe {
        let jmp_ptr = olang_rt_push_inline_exn_trap(ds);
        let sj = olang_rt_arch_setjmp(jmp_ptr);
        if sj != 0 {
            return olang_rt_take_caught_exn(ds);
        }
        if should_raise {
            olang_rt_raise(ds, exn_val);
        }
        olang_rt_release_inline_exn_trap(
            ds,
            i64::try_from(jmp_ptr.expose_provenance()).unwrap_or(0),
        );
        to_c_val(RuntimeValue::from_i64_wrapping(77))
    }
}

/// Exercises native inline `setjmp`/`longjmp` exception traps and `olang_rt_wasm_try_inline`.
///
/// # Errors
/// Returns [`OlangError`] if normal or throwing inline trap outcomes mismatch expectations.
pub(super) fn inline_cfg_exn_traps_and_wasm_try_inline_covered() -> OlangResult<()> {
    // SAFETY: Exercising zero-allocation inline trap FFI entrypoints on the attached test domain.
    unsafe {
        let ds = caml_domain_state_ptr();
        olang_rt_release_inline_exn_trap(ds, 0);
        olang_rt_release_inline_exn_trap(ds, 1);

        let exn_pkt = to_c_val(RuntimeValue::from_i64_wrapping(913));
        let ok_res = run_native_inline_setjmp_trial(ds, false, exn_pkt);
        ensure(
            ok_res == to_c_val(RuntimeValue::from_i64_wrapping(77)),
            "inline setjmp trap normal completion",
        )?;
        let caught_res = run_native_inline_setjmp_trial(ds, true, exn_pkt);
        ensure(
            caught_res == exn_pkt,
            "inline setjmp trap unwinds and recovers caught_exn",
        )?;

        let mut env_word: u64 = 32;
        let mut out_normal: u64 = 0;
        let rc_ok = olang_rt_wasm_try_inline(
            ds,
            wasm_try_inline_ok_body,
            (&raw mut env_word).cast::<c_void>(),
            &raw mut out_normal,
        );
        ensure(
            rc_ok == 0 && out_normal == 42,
            "wasm_try_inline normal out_normal == 42",
        )?;

        let rc_null = olang_rt_wasm_try_inline(
            ds,
            wasm_try_inline_ok_body,
            (&raw mut env_word).cast::<c_void>(),
            ptr::null_mut(),
        );
        ensure(rc_null == 0, "wasm_try_inline normal with null out_normal")?;

        let mut raise_env: i64 = exn_pkt;
        let rc_err = olang_rt_wasm_try_inline(
            ds,
            wasm_try_inline_raise_body,
            (&raw mut raise_env).cast::<c_void>(),
            ptr::null_mut(),
        );
        let taken = olang_rt_take_caught_exn(ds);
        ensure(
            rc_err == 1 && taken == exn_pkt,
            "wasm_try_inline catches exception and populates caught_exn_slot",
        )
    }
}

/// Executes all `ffi_closures_traps_arenas` test stages sequentially on the active test thread.
///
/// # Errors
/// Returns [`OlangError`] if any sub-test fails.
pub(super) fn run_ffi_closures_traps_arenas_suite() -> OlangResult<()> {
    ffi_vtable_binary_search_both_halves()?;
    ffi_alloc_and_bigarray_fault_traps()?;
    ffi_invalid_argument_and_fault_traps()?;
    real_c_conformance_stubs_end_to_end()?;
    inline_arg_buffer_and_fast_apply_arities_cover_all_branches()?;
    stack_first_buf_and_host_arena_pool_coverage()?;
    fast_immediate_compare_and_seeded_hash_coverage()?;
    foreign_thread_auto_detach_on_exit_without_unregister()?;
    phase_3b1_uniform_closure_partial_currying_and_overapply()?;
    inline_cfg_exn_traps_and_wasm_try_inline_covered()
}
