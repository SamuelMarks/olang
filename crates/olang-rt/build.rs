// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Cargo build script for `olang-rt` configuring dynamic `<caml/*.h>` symbol export on Linux and Windows tests.

/// All `<caml/*.h>` `CAMLextern` runtime symbols exported from Windows integration test `.exe` binaries
/// so dynamically loaded `.dll` conformance stubs resolve directly against the in-process runtime.
const CAML_EXTERN_TEST_EXPORTS: [&str; 55] = [
    "caml_acquire_runtime_system",
    "caml_alloc",
    "caml_alloc_custom",
    "caml_alloc_custom_mem",
    "caml_alloc_float_array",
    "caml_alloc_initialized_string",
    "caml_alloc_shr",
    "caml_alloc_small",
    "caml_alloc_some",
    "caml_alloc_string",
    "caml_alloc_tuple",
    "caml_array_bound_error",
    "caml_ba_alloc",
    "caml_ba_byte_size",
    "caml_c_thread_register",
    "caml_c_thread_unregister",
    "caml_callback",
    "caml_callback2",
    "caml_callback2_exn",
    "caml_callback3",
    "caml_callback3_exn",
    "caml_callbackN",
    "caml_callbackN_exn",
    "caml_callback_exn",
    "caml_copy_double",
    "caml_copy_int32",
    "caml_copy_int64",
    "caml_copy_nativeint",
    "caml_copy_string",
    "caml_domain_state_ptr",
    "caml_enter_blocking_section",
    "caml_failwith",
    "caml_initialize",
    "caml_invalid_argument",
    "caml_leave_blocking_section",
    "caml_local_roots_ptr",
    "caml_main",
    "caml_modify",
    "caml_named_value",
    "caml_raise",
    "caml_raise_constant",
    "caml_raise_end_of_file",
    "caml_raise_not_found",
    "caml_raise_out_of_memory",
    "caml_raise_stack_overflow",
    "caml_raise_sys_error",
    "caml_raise_with_arg",
    "caml_raise_with_string",
    "caml_raise_zero_divide",
    "caml_register_custom_operations",
    "caml_register_global_root",
    "caml_release_runtime_system",
    "caml_remove_global_root",
    "caml_startup",
    "caml_string_length",
];

/// Emits `-Wl,--export-dynamic` on Linux and `/EXPORT:<sym>` on Windows for integration test targets
/// so dynamically loaded C FFI conformance plugins resolve in-process `caml_*` runtime entrypoints.
fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    match std::env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("linux") => {
            println!("cargo::rustc-link-arg-tests=-Wl,--export-dynamic");
        }
        Ok("windows") => {
            for sym in CAML_EXTERN_TEST_EXPORTS {
                println!("cargo::rustc-link-arg-tests=/EXPORT:{sym}");
            }
        }
        _ => {}
    }
}
