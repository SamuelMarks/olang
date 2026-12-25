// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Extended clean-room OCaml 5.5.2 `<caml/*.h>` C FFI ABI symbols for `olang-rt`.
//!
//! Exports `CamlResult`, `DomainLockHookCell`, startup hooks, and `caml_alloc_*` tuple/array/final helpers.

use super::{
    AllocTarget, CamlSize, CamlValue, alloc_block_with_fill_or_raise, alloc_exn_packet_with_slot,
    c_str_bytes, caml_copy_string, caml_modify, caml_stat_alloc_noexc, ensure_thread_domain_ptr,
    fiber_engine, from_c_val, memprof, normalize_exn_slot, or_raise_invalid_arg, program_entry,
    raise_named_with_rust_str, raise_raw_bucket_noreturn, to_c_val, with_global_inner,
};
use crate::compare::CustomOperations;
use crate::domain::CamlDomainState;
use crate::value::RuntimeValue;
use olang_types::CAbiBlockTag;
use olang_types::ocaml_abi::{BlockTag, Wosize};
use std::ffi::{c_char, c_uint, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// `caml_callback*_res`, domain lock queries, GC address classification, and `Weak`/`Ephemeron`/`Memprof` C ABI.
mod callbacks_and_roots;
pub use callbacks_and_roots::{
    caml_adjust_gc_speed, caml_alloc_dependent_memory, caml_alloc_shr_noexc,
    caml_alloc_small_dispatch, caml_callback_res, caml_callback2_res, caml_callback3_res,
    caml_callbackN_res, caml_check_urgent_gc, caml_classify_address, caml_darken,
    caml_domain_alone, caml_domain_index, caml_domain_is_holding_lock, caml_domain_lock,
    caml_domain_unlock, caml_ephe_check_data, caml_ephe_check_key, caml_ephe_create,
    caml_ephe_get_data, caml_ephe_get_key, caml_ephe_none_value, caml_ephe_set_data,
    caml_ephe_set_key, caml_ephe_unset_data, caml_ephe_unset_key, caml_final_register,
    caml_final_register_called_without_value, caml_final_release, caml_finish_major_cycle,
    caml_free_dependent_memory, caml_major_collection_slice, caml_memprof_discard,
    caml_memprof_start, caml_memprof_stop, caml_minor_collection, caml_reset_domain_lock,
    caml_startup_exn, caml_stat_strconcat_array, caml_stat_strdup_noexc, caml_weak_blit,
    caml_weak_check, caml_weak_create, caml_weak_get, caml_weak_get_copy, caml_weak_set,
};
/// `<caml/printexc.h>`, `<caml/gc_ctrl.h>`, `<caml/osdeps.h>`, `<caml/unixsupport.h>`, and `<caml/socketaddr.h>` C ABI helpers.
mod unix_support;
pub use unix_support::{
    caml_backtrace_status, caml_copy_string_of_os, caml_copy_string_of_utf16, caml_gc_compaction,
    caml_gc_counters, caml_gc_full_major, caml_gc_get, caml_gc_major, caml_gc_major_slice,
    caml_gc_minor, caml_gc_quick_stat, caml_gc_set, caml_gc_stat, caml_get_current_callstack,
    caml_get_exception_raw_backtrace, caml_record_backtrace, caml_runtime_events_are_active,
    caml_runtime_events_current_timestamp, caml_stat_strdup_os, caml_stat_strdup_to_utf16,
    caml_sys_error, caml_sys_exit, caml_sys_get_argv, caml_sys_getenv, caml_unix_alloc_sockaddr,
    caml_unix_get_sockaddr, caml_win32_maperr, encode_unix_error_variant, uerror, unix_error,
};

/// Address-class constant for tagged immediates (`<caml/address_class.h>` `CAML_ADDR_IMMEDIATE`).
pub const CAML_ADDR_IMMEDIATE: i32 = 0;

/// Address-class constant for minor-nursery blocks (`<caml/address_class.h>` `CAML_ADDR_YOUNG`).
pub const CAML_ADDR_YOUNG: i32 = 1;

/// Address-class constant for major-heap blocks or static atoms (`<caml/address_class.h>` `CAML_ADDR_MAJOR`).
pub const CAML_ADDR_MAJOR: i32 = 2;

/// Address-class constant for foreign unmanaged pointers (`<caml/address_class.h>` `CAML_ADDR_EXTERNAL`).
pub const CAML_ADDR_EXTERNAL: i32 = 3;

/// Portable OS character unit matching `<caml/osdeps.h>` `char_os` (`u16` on Windows, `c_char` on POSIX).
#[cfg(windows)]
pub type CamlCharOs = u16;

/// Portable OS character unit matching `<caml/osdeps.h>` `char_os` (`c_char` on POSIX).
#[cfg(not(windows))]
pub type CamlCharOs = c_char;

/// Portable socket-address length parameter matching `<caml/socketaddr.h>` `socklen_param_type` on Windows.
#[cfg(windows)]
pub type CamlSocklenParam = i32;

/// Portable socket-address length parameter matching `<caml/socketaddr.h>` `socklen_param_type` on POSIX.
#[cfg(unix)]
pub type CamlSocklenParam = libc::socklen_t;

/// Portable socket-address length parameter matching `<caml/socketaddr.h>` `socklen_param_type` on WASI/other targets.
#[cfg(not(any(unix, windows)))]
pub type CamlSocklenParam = u32;

/// Structured value-or-exception outcome matching `<caml/callback.h>` `caml_result`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CamlResult {
    /// Normal OCaml `value` when `is_exception == 0`, or uncaught exception packet when `is_exception != 0`.
    pub data: CamlValue,
    /// `0` on normal return, `1` when `data` holds an uncaught OCaml exception packet.
    pub is_exception: i32,
}

/// Callback hook signature matching `<caml/domain.h>` `caml_domain_lock_hook_fn`.
pub type CamlDomainLockHookFn = unsafe extern "C" fn();

/// Callback element converter passed to [`caml_alloc_array`] (`<caml/alloc.h>`).
pub type CamlArrayElemFn = unsafe extern "C" fn(elem: *const c_char) -> CamlValue;

/// Custom finalizer function passed to [`caml_alloc_final`] (`<caml/alloc.h>`).
pub type CamlAllocFinalFn = unsafe extern "C" fn(val: CamlValue);

/// Registered `@__olang_linked_units_init` callback signature invoked by [`super::caml_startup`] / [`caml_startup_exn`].
pub type OlangLinkedUnitsInitFn = unsafe extern "C" fn(ds: *mut CamlDomainState);

/// C-ABI-transparent atomic function-pointer cell backing `caml_domain_external_{lock,unlock}_hook`.
#[repr(transparent)]
pub struct DomainLockHookCell(
    /// Raw hook function address (`0` when `NULL`).
    AtomicUsize,
);

impl DomainLockHookCell {
    /// Creates a `NULL`-initialized [`DomainLockHookCell`].
    ///
    /// # Returns
    /// Zeroed hook cell.
    #[must_use]
    pub const fn new() -> Self {
        Self(AtomicUsize::new(0))
    }

    /// Atomically installs `hook` (`None` clears to `NULL`) and returns the previous hook address.
    ///
    /// # Arguments
    /// * `hook` - Optional [`CamlDomainLockHookFn`].
    ///
    /// # Returns
    /// Previous raw hook address (`0` if previously `NULL`).
    pub fn store_hook(&self, hook: Option<CamlDomainLockHookFn>) -> usize {
        let addr = hook.map_or(0_usize, |f| {
            const { assert!(size_of::<CamlDomainLockHookFn>() == size_of::<usize>()) };
            // SAFETY: Thin `extern "C" fn` pointer has `usize` layout.
            unsafe { ptr::from_ref(&f).cast::<usize>().read() }
        });
        self.0.swap(addr, Ordering::AcqRel)
    }

    /// Loads the currently installed hook address (`0` when `NULL`).
    ///
    /// # Returns
    /// Raw hook function address.
    #[must_use]
    pub fn load_addr(&self) -> usize {
        self.0.load(Ordering::Acquire)
    }
}

impl Default for DomainLockHookCell {
    fn default() -> Self {
        Self::new()
    }
}

/// Optional external hook invoked whenever a domain acquires its mutator lock (`<caml/domain.h>`).
#[unsafe(no_mangle)]
pub static caml_domain_external_lock_hook: DomainLockHookCell = DomainLockHookCell::new();

/// Optional external hook invoked before a domain releases its mutator lock (`<caml/domain.h>`).
#[unsafe(no_mangle)]
pub static caml_domain_external_unlock_hook: DomainLockHookCell = DomainLockHookCell::new();

/// Registered `@__olang_linked_units_init` function address for `-output-obj` / `-output-complete-obj` C hosts.
static LINKED_UNITS_INIT_HOOK: AtomicUsize = AtomicUsize::new(0);

/// Guard ensuring `@__olang_linked_units_init` runs at most once unless explicitly re-registered.
static LINKED_UNITS_INIT_RAN: AtomicBool = AtomicBool::new(false);

/// Registers (or clears with `None`) the compiled `@__olang_linked_units_init` hook invoked by
/// [`super::caml_startup`], [`super::caml_main`], and [`caml_startup_exn`].
///
/// # Arguments
/// * `hook` - Optional [`OlangLinkedUnitsInitFn`] entrypoint (`None` clears the hook and resets the run flag).
#[unsafe(no_mangle)]
pub extern "C" fn olang_rt_register_linked_units_init(hook: Option<OlangLinkedUnitsInitFn>) {
    let addr = hook.map_or(0_usize, |f| {
        const { assert!(size_of::<OlangLinkedUnitsInitFn>() == size_of::<usize>()) };
        // SAFETY: Thin `extern "C" fn` pointer has `usize` layout.
        unsafe { ptr::from_ref(&f).cast::<usize>().read() }
    });
    LINKED_UNITS_INIT_HOOK.store(addr, Ordering::Release);
    LINKED_UNITS_INIT_RAN.store(false, Ordering::Release);
}

/// Parses optional NUL-terminated `argv`, attaches the calling domain, and runs any registered
/// `@__olang_linked_units_init` hook once.
///
/// # Arguments
/// * `argv` - Optional NUL-pointer-terminated C argument vector (`NULL` preserves current `Sys.argv`).
///
/// # Safety
/// Caller must pass `NULL` or a NUL-pointer-terminated array of valid NUL-terminated C strings.
pub(crate) unsafe fn startup_with_argv_and_hooks(argv: *mut *mut c_char) {
    let ds = ensure_thread_domain_ptr();
    if !argv.is_null() {
        let mut parsed = Vec::new();
        let mut idx = 0_usize;
        loop {
            // SAFETY: Caller guarantees `argv` is NUL-pointer-terminated.
            let entry = unsafe { *argv.add(idx) };
            if entry.is_null() {
                break;
            }
            // SAFETY: Non-null `entry` is a valid NUL-terminated C string.
            let s = String::from_utf8_lossy(unsafe { c_str_bytes(entry) }).into_owned();
            parsed.push(s);
            idx = idx.saturating_add(1);
        }
        program_entry::populate_argv_from_vec(parsed);
    }
    let hook_addr = LINKED_UNITS_INIT_HOOK.load(Ordering::Acquire);
    if hook_addr != 0 && !LINKED_UNITS_INIT_RAN.swap(true, Ordering::AcqRel) {
        const { assert!(size_of::<OlangLinkedUnitsInitFn>() == size_of::<usize>()) };
        // SAFETY: `hook_addr` was stored from a valid `OlangLinkedUnitsInitFn`.
        let init_fn: OlangLinkedUnitsInitFn = unsafe {
            ptr::from_ref(&hook_addr)
                .cast::<OlangLinkedUnitsInitFn>()
                .read()
        };
        // SAFETY: Invoking registered linked-units initializer on active `ds`.
        unsafe { init_fn(ds) };
    }
}

/// Invokes [`caml_domain_external_lock_hook`] when non-null.
pub(crate) fn invoke_domain_external_lock_hook() {
    let addr = caml_domain_external_lock_hook.load_addr();
    if addr != 0 {
        const { assert!(size_of::<CamlDomainLockHookFn>() == size_of::<usize>()) };
        // SAFETY: Non-zero `addr` was installed as a valid `CamlDomainLockHookFn`.
        let f: CamlDomainLockHookFn =
            unsafe { ptr::from_ref(&addr).cast::<CamlDomainLockHookFn>().read() };
        // SAFETY: Invoking installed external domain-lock hook.
        unsafe { f() };
    }
}

/// Invokes [`caml_domain_external_unlock_hook`] when non-null.
pub(crate) fn invoke_domain_external_unlock_hook() {
    let addr = caml_domain_external_unlock_hook.load_addr();
    if addr != 0 {
        const { assert!(size_of::<CamlDomainLockHookFn>() == size_of::<usize>()) };
        // SAFETY: Non-zero `addr` was installed as a valid `CamlDomainLockHookFn`.
        let f: CamlDomainLockHookFn =
            unsafe { ptr::from_ref(&addr).cast::<CamlDomainLockHookFn>().read() };
        // SAFETY: Invoking installed external domain-unlock hook.
        unsafe { f() };
    }
}

/// Returns the canonical zero-sized `Atom(tag)` value (`<caml/mlvalues.h>`).
///
/// # Arguments
/// * `tag` - C `tag_t` (`0..=255`).
///
/// # Returns
/// Canonical zero-word `Atom(tag)` `value`.
///
/// # Safety
/// Safe on any thread; raises `Invalid_argument` across the active trap if `tag > 255`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_atom(tag: c_uint) -> CamlValue {
    let tag_byte = or_raise_invalid_arg(CAbiBlockTag::new(tag)).to_byte();
    to_c_val(RuntimeValue::atom(BlockTag::from_byte(tag_byte)))
}

/// Tests whether OCaml `String_tag` block `s` contains no interior NUL (`'\0'`) byte (`<caml/mlvalues.h>`).
///
/// # Arguments
/// * `s` - Candidate OCaml `String_tag` `value`.
///
/// # Returns
/// `1` if `s` is a valid `String_tag` block with zero interior NUL bytes, `0` otherwise.
///
/// # Safety
/// Caller must pass a valid immediate or live OCaml heap block `value`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_string_is_c_safe(s: CamlValue) -> i32 {
    let rv = from_c_val(s);
    // SAFETY: `string_bytes()` checks `is_block()` and `BlockTag::String` before reading payload bytes.
    unsafe { rv.string_bytes() }.map_or(0, |bytes| i32::from(!bytes.contains(&0)))
}

/// Returns the logical element count of an OCaml uniform or flat float `array` (`<caml/mlvalues.h>`).
///
/// # Arguments
/// * `array` - OCaml array `value`.
///
/// # Returns
/// Element count (`mlsize_t`), or `0` for immediates / zero-word atoms.
///
/// # Safety
/// Caller must pass a valid immediate or live OCaml heap block `value`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_array_length(array: CamlValue) -> CamlSize {
    let rv = from_c_val(array);
    if !rv.is_block() {
        return 0;
    }
    // SAFETY: `rv` was checked `is_block()`.
    unsafe { rv.read_header() }.map_or(0, |h| h.wosize_words)
}

/// Reports whether `array` has header tag `Double_array_tag` (`254`, `<caml/mlvalues.h>`).
///
/// # Arguments
/// * `array` - Candidate OCaml array `value`.
///
/// # Returns
/// `1` when `Tag_val(array) == Double_array_tag`, `0` otherwise.
///
/// # Safety
/// Caller must pass a valid immediate or live OCaml heap block `value`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_is_double_array(array: CamlValue) -> i32 {
    let rv = from_c_val(array);
    // SAFETY: `read_header()` checks `is_block()` before reading `header[-1]`.
    i32::from(unsafe { rv.read_header() }.map(|h| h.tag).ok() == Some(BlockTag::DoubleArray))
}

/// Computes the tagged polymorphic-variant constructor hash `Val_int(hash)` for `tag` (`<caml/mlvalues.h>`).
///
/// # Arguments
/// * `tag` - NUL-terminated variant constructor name (`NULL` hashes `""`).
///
/// # Returns
/// Tagged OCaml `int` `value` matching `` `Tag ``.
///
/// # Safety
/// Caller must pass `NULL` or a valid NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_hash_variant(tag: *const c_char) -> CamlValue {
    // SAFETY: `tag` is `NULL` or NUL-terminated per contract.
    let bytes = unsafe { c_str_bytes(tag) };
    let mut acc: u32 = 0;
    for &b in bytes {
        acc = acc.wrapping_mul(223).wrapping_add(u32::from(b));
    }
    let raw_tagged = (u64::from(acc & 0x7FFF_FFFF) << 1) | 1_u64;
    raw_tagged.cast_signed()
}

/// Looks up the public method closure matching hashed `tag` on `Object_tag` `obj` (`<caml/mlvalues.h>`).
///
/// # Arguments
/// * `obj` - OCaml `Object_tag` (`248`) instance `value`.
/// * `tag` - Tagged polymorphic-variant method hash from [`caml_hash_variant`].
///
/// # Returns
/// Method closure `value`, or `0` (`(value)0`) if `obj`/`tag` is invalid or no method matches.
///
/// # Safety
/// Caller must pass valid OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_get_public_method(obj: CamlValue, tag: CamlValue) -> CamlValue {
    let Ok(tag_i63) = from_c_val(tag).to_int63() else {
        return 0;
    };
    let obj_rv = from_c_val(obj);
    // SAFETY: `read_field(0)` checks `obj_rv.is_block()` and `wosize >= 1`.
    let Ok(vtable) = (unsafe { obj_rv.read_field(0) }) else {
        return 0;
    };
    super::runtime_ops::search_method_table(vtable, tag_i63.raw()).map_or(0, to_c_val)
}

/// Internal helper allocating a `words.len()`-word block with validated C `tag` and writing `words`
/// cleanly while rooting `words` on the stack across potential minor GC.
///
/// # Arguments
/// * `tag` - C `tag_t` (`0..=255`).
/// * `words` - Ordered initial field `CamlValue`s (rooted across allocation via `caml_local_roots` or C stack scan).
///
/// # Returns
/// Newly allocated and initialized `CamlValue`.
fn alloc_initialized_tuple_like(tag: c_uint, words: &[CamlValue]) -> CamlValue {
    let tag_byte = or_raise_invalid_arg(CAbiBlockTag::new(tag)).to_byte();
    let mut raw_roots: Vec<u64> = words.iter().map(|&v| from_c_val(v).raw()).collect();
    let ds = ensure_thread_domain_ptr();
    let slot_ptr: *mut u64 = raw_roots.as_mut_ptr();
    // SAFETY: Linking `raw_roots` into `ds->local_roots` keeps every argument GC-rooted if minor GC runs!
    unsafe {
        let prev = (*ds).local_roots;
        let mut roots_blk = crate::domain::CamlRootsBlock {
            next: prev,
            ntables: 1,
            nitems: i64::try_from(raw_roots.len()).unwrap_or(0),
            tables: [
                crate::domain::AbiPtr64::from_mut_ptr(slot_ptr),
                crate::domain::AbiPtr64::null(),
                crate::domain::AbiPtr64::null(),
                crate::domain::AbiPtr64::null(),
                crate::domain::AbiPtr64::null(),
            ],
        };
        (*ds).local_roots = crate::domain::AbiPtr64::from_mut_ptr(&raw mut roots_blk);
        let blk = alloc_block_with_fill_or_raise(
            raw_roots.len(),
            tag_byte,
            RuntimeValue::UNIT.raw(),
            AllocTarget::YoungPreferred,
            memprof::MemprofAllocSource::Normal,
        );
        (*ds).local_roots = prev;
        let base_ptr = blk
            .as_block_ptr()
            .unwrap_or(ptr::null_mut())
            .cast::<CamlValue>();
        for (idx, &updated_raw) in raw_roots.iter().enumerate() {
            caml_modify(base_ptr.add(idx), updated_raw.cast_signed());
        }
        to_c_val(blk)
    }
}

/// Allocates and initializes a 1-field block `(tag, [a])` (`<caml/alloc.h>`).
///
/// # Arguments
/// * `tag` - Block header tag (`0..=255`).
/// * `a` - Field `0` `value`.
///
/// # Returns
/// Newly allocated 1-word block `value`.
///
/// # Safety
/// `a` is automatically rooted across potential minor GC.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_1(tag: c_uint, a: CamlValue) -> CamlValue {
    alloc_initialized_tuple_like(tag, &[a])
}

/// Allocates and initializes a 2-field block `(tag, [a, b])` (`<caml/alloc.h>`).
///
/// # Arguments
/// * `tag` - Block header tag (`0..=255`).
/// * `a` - Field `0` `value`.
/// * `b` - Field `1` `value`.
///
/// # Returns
/// Newly allocated 2-word block `value`.
///
/// # Safety
/// Arguments are automatically rooted across potential minor GC.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_2(tag: c_uint, a: CamlValue, b: CamlValue) -> CamlValue {
    alloc_initialized_tuple_like(tag, &[a, b])
}

/// Allocates and initializes a 3-field block `(tag, [a, b, c])` (`<caml/alloc.h>`).
///
/// # Arguments
/// * `tag` - Block header tag (`0..=255`).
/// * `a` - Field `0` `value`.
/// * `b` - Field `1` `value`.
/// * `c` - Field `2` `value`.
///
/// # Returns
/// Newly allocated 3-word block `value`.
///
/// # Safety
/// Arguments are automatically rooted across potential minor GC.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_3(
    tag: c_uint,
    a: CamlValue,
    b: CamlValue,
    c: CamlValue,
) -> CamlValue {
    alloc_initialized_tuple_like(tag, &[a, b, c])
}

/// Allocates and initializes a 4-field block `(tag, [a, b, c, d])` (`<caml/alloc.h>`).
///
/// # Arguments
/// * `tag` - Block header tag (`0..=255`).
/// * `a` - Field `0` `value`.
/// * `b` - Field `1` `value`.
/// * `c` - Field `2` `value`.
/// * `d` - Field `3` `value`.
///
/// # Returns
/// Newly allocated 4-word block `value`.
///
/// # Safety
/// Arguments are automatically rooted across potential minor GC.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_4(
    tag: c_uint,
    a: CamlValue,
    b: CamlValue,
    c: CamlValue,
    d: CamlValue,
) -> CamlValue {
    alloc_initialized_tuple_like(tag, &[a, b, c, d])
}

/// Allocates and initializes a 5-field block `(tag, [f0, f1, f2, f3, f4])` (`<caml/alloc.h>`).
///
/// # Arguments
/// * `tag` - Block header tag (`0..=255`).
/// * `f0` - Field `0` `value`.
/// * `f1` - Field `1` `value`.
/// * `f2` - Field `2` `value`.
/// * `f3` - Field `3` `value`.
/// * `f4` - Field `4` `value`.
///
/// # Returns
/// Newly allocated 5-word block `value`.
///
/// # Safety
/// Arguments are automatically rooted across potential minor GC.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_5(
    tag: c_uint,
    f0: CamlValue,
    f1: CamlValue,
    f2: CamlValue,
    f3: CamlValue,
    f4: CamlValue,
) -> CamlValue {
    alloc_initialized_tuple_like(tag, &[f0, f1, f2, f3, f4])
}

/// Allocates and initializes a 6-field block `(tag, [f0, f1, f2, f3, f4, f5])` (`<caml/alloc.h>`).
///
/// # Arguments
/// * `tag` - Block header tag (`0..=255`).
/// * `f0` - Field `0` `value`.
/// * `f1` - Field `1` `value`.
/// * `f2` - Field `2` `value`.
/// * `f3` - Field `3` `value`.
/// * `f4` - Field `4` `value`.
/// * `f5` - Field `5` `value`.
///
/// # Returns
/// Newly allocated 6-word block `value`.
///
/// # Safety
/// Arguments are automatically rooted across potential minor GC.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_6(
    tag: c_uint,
    f0: CamlValue,
    f1: CamlValue,
    f2: CamlValue,
    f3: CamlValue,
    f4: CamlValue,
    f5: CamlValue,
) -> CamlValue {
    alloc_initialized_tuple_like(tag, &[f0, f1, f2, f3, f4, f5])
}

/// Allocates and initializes a 7-field block `(tag, [f0, f1, f2, f3, f4, f5, f6])` (`<caml/alloc.h>`).
///
/// # Arguments
/// * `tag` - Block header tag (`0..=255`).
/// * `f0` - Field `0` `value`.
/// * `f1` - Field `1` `value`.
/// * `f2` - Field `2` `value`.
/// * `f3` - Field `3` `value`.
/// * `f4` - Field `4` `value`.
/// * `f5` - Field `5` `value`.
/// * `f6` - Field `6` `value`.
///
/// # Returns
/// Newly allocated 7-word block `value`.
///
/// # Safety
/// Arguments are automatically rooted across potential minor GC.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_7(
    tag: c_uint,
    f0: CamlValue,
    f1: CamlValue,
    f2: CamlValue,
    f3: CamlValue,
    f4: CamlValue,
    f5: CamlValue,
    f6: CamlValue,
) -> CamlValue {
    alloc_initialized_tuple_like(tag, &[f0, f1, f2, f3, f4, f5, f6])
}

/// Allocates and initializes an 8-field block `(tag, [f0, f1, f2, f3, f4, f5, f6, f7])` (`<caml/alloc.h>`).
///
/// # Arguments
/// * `tag` - Block header tag (`0..=255`).
/// * `f0` - Field `0` `value`.
/// * `f1` - Field `1` `value`.
/// * `f2` - Field `2` `value`.
/// * `f3` - Field `3` `value`.
/// * `f4` - Field `4` `value`.
/// * `f5` - Field `5` `value`.
/// * `f6` - Field `6` `value`.
/// * `f7` - Field `7` `value`.
///
/// # Returns
/// Newly allocated 8-word block `value`.
///
/// # Safety
/// Arguments are automatically rooted across potential minor GC.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_8(
    tag: c_uint,
    f0: CamlValue,
    f1: CamlValue,
    f2: CamlValue,
    f3: CamlValue,
    f4: CamlValue,
    f5: CamlValue,
    f6: CamlValue,
    f7: CamlValue,
) -> CamlValue {
    alloc_initialized_tuple_like(tag, &[f0, f1, f2, f3, f4, f5, f6, f7])
}

/// Allocates and initializes a 9-field block `(tag, [f0, f1, f2, f3, f4, f5, f6, f7, f8])` (`<caml/alloc.h>`).
///
/// # Arguments
/// * `tag` - Block header tag (`0..=255`).
/// * `f0` - Field `0` `value`.
/// * `f1` - Field `1` `value`.
/// * `f2` - Field `2` `value`.
/// * `f3` - Field `3` `value`.
/// * `f4` - Field `4` `value`.
/// * `f5` - Field `5` `value`.
/// * `f6` - Field `6` `value`.
/// * `f7` - Field `7` `value`.
/// * `f8` - Field `8` `value`.
///
/// # Returns
/// Newly allocated 9-word block `value`.
///
/// # Safety
/// Arguments are automatically rooted across potential minor GC.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_9(
    tag: c_uint,
    f0: CamlValue,
    f1: CamlValue,
    f2: CamlValue,
    f3: CamlValue,
    f4: CamlValue,
    f5: CamlValue,
    f6: CamlValue,
    f7: CamlValue,
    f8: CamlValue,
) -> CamlValue {
    alloc_initialized_tuple_like(tag, &[f0, f1, f2, f3, f4, f5, f6, f7, f8])
}

/// Allocates an OCaml array by mapping `funct` across NUL-pointer-terminated `array` (`<caml/alloc.h>`).
///
/// # Arguments
/// * `funct` - Element conversion callback (`NULL` returns `Atom(0)`).
/// * `array` - NUL-pointer-terminated `const char *const *` vector (`NULL` returns `Atom(0)`).
///
/// # Returns
/// Newly allocated OCaml array `value` (`Atom(0)` when empty).
///
/// # Safety
/// Caller must pass `NULL` or a NUL-pointer-terminated array of valid C string pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_array(
    funct: Option<CamlArrayElemFn>,
    array: *const *const c_char,
) -> CamlValue {
    let Some(conv) = funct else {
        return to_c_val(RuntimeValue::atom(BlockTag::Structured(0)));
    };
    if array.is_null() {
        return to_c_val(RuntimeValue::atom(BlockTag::Structured(0)));
    }
    let mut len = 0_usize;
    // SAFETY: Caller guarantees `array` is NUL-pointer-terminated.
    while unsafe { !(*array.add(len)).is_null() } {
        len = len.saturating_add(1);
    }
    if len == 0 {
        return to_c_val(RuntimeValue::atom(BlockTag::Structured(0)));
    }
    let mut elems = vec![RuntimeValue::UNIT.raw(); len];
    let ds = ensure_thread_domain_ptr();
    // SAFETY: Linking `elems` into `ds->local_roots` roots every converted element across subsequent `conv` calls and final array allocation.
    unsafe {
        let prev = (*ds).local_roots;
        let mut roots_blk = crate::domain::CamlRootsBlock {
            next: prev,
            ntables: 1,
            nitems: i64::try_from(len).unwrap_or(0),
            tables: [
                crate::domain::AbiPtr64::from_mut_ptr(elems.as_mut_ptr()),
                crate::domain::AbiPtr64::null(),
                crate::domain::AbiPtr64::null(),
                crate::domain::AbiPtr64::null(),
                crate::domain::AbiPtr64::null(),
            ],
        };
        (*ds).local_roots = crate::domain::AbiPtr64::from_mut_ptr(&raw mut roots_blk);
        for (idx, slot) in elems.iter_mut().enumerate() {
            let elem_c = conv(*array.add(idx));
            *slot = from_c_val(elem_c).raw();
        }
        let arr_blk = alloc_block_with_fill_or_raise(
            len,
            0,
            RuntimeValue::UNIT.raw(),
            AllocTarget::YoungPreferred,
            memprof::MemprofAllocSource::Normal,
        );
        (*ds).local_roots = prev;
        let base_ptr = arr_blk
            .as_block_ptr()
            .unwrap_or(ptr::null_mut())
            .cast::<CamlValue>();
        for (idx, &raw_elem) in elems.iter().enumerate() {
            caml_modify(base_ptr.add(idx), raw_elem.cast_signed());
        }
        to_c_val(arr_blk)
    }
}

/// Allocates an OCaml `string array` from NUL-pointer-terminated `arr` (`<caml/alloc.h>`).
///
/// # Arguments
/// * `arr` - NUL-pointer-terminated `const char *const *` vector (`NULL` returns `[||]`).
///
/// # Returns
/// Newly allocated OCaml `string array` `value`.
///
/// # Safety
/// Caller must pass `NULL` or a NUL-pointer-terminated array of NUL-terminated C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_copy_string_array(arr: *const *const c_char) -> CamlValue {
    // SAFETY: `caml_copy_string` converts each NUL-terminated C string element.
    unsafe { caml_alloc_array(Some(caml_copy_string), arr) }
}

/// Static `<caml/custom.h>` descriptor used for legacy [`caml_alloc_final`] blocks.
static LEGACY_FINAL_CUSTOM_OPS: CustomOperations = CustomOperations {
    identifier: c"_final".as_ptr(),
    finalize: None,
    compare: None,
    hash: None,
    serialize: None,
    deserialize: None,
    compare_ext: None,
    fixed_length: ptr::null(),
};

/// Allocates a legacy finalized `Custom_tag` block of `wosize` total words (`>= 2`, `<caml/alloc.h>`).
///
/// # Arguments
/// * `wosize` - Total block payload word count including the `CustomOperations *` slot (`>= 2`).
/// * `fun` - Optional C finalizer callback invoked on Major GC sweep.
/// * `consumed` - Off-heap resource consumption units for GC pacing.
/// * `max` - Off-heap full-cycle threshold units.
///
/// # Returns
/// Newly allocated `Custom_tag` `value`.
///
/// # Safety
/// Caller must initialize `Data_custom_val(v)` (`wosize - 1` words) without writing OCaml heap pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_final(
    wosize: CamlSize,
    fun: Option<CamlAllocFinalFn>,
    consumed: CamlSize,
    max: CamlSize,
) -> CamlValue {
    let rv = fiber_engine::run_on_domain_c_stack(|| {
        if wosize < 2 {
            raise_named_with_rust_str("Invalid_argument", "caml_alloc_final: wosize < 2");
        }
        let wo = or_raise_invalid_arg(Wosize::new(wosize));
        let ops_word = u64::try_from((&raw const LEGACY_FINAL_CUSTOM_OPS).addr()).unwrap_or(0);
        let _ = ensure_thread_domain_ptr();
        let blk = or_raise_invalid_arg(with_global_inner(|g| {
            g.major_heap.alloc_shr(wo, BlockTag::Custom, ops_word, fun)
        }));
        memprof::maybe_sample_allocation(
            blk,
            wo.words(),
            memprof::MemprofAllocGeneration::SharedMajor,
            memprof::MemprofAllocSource::Custom,
        );
        blk
    });
    // SAFETY: Adjusting GC speed according to `(consumed, max)`.
    unsafe { caml_adjust_gc_speed(consumed, max) };
    to_c_val(rv)
}

/// Folds an OCaml `int list` of zero-based variant constructor tags into a C bitmask (`<caml/alloc.h>`).
///
/// # Arguments
/// * `list` - OCaml list of nullary constructor `Val_int(idx)` values.
/// * `flags` - C lookup table indexed by constructor ordinal `idx`.
///
/// # Returns
/// Bitwise OR of `flags[Int_val(hd)]` across all elements of `list`.
///
/// # Safety
/// Caller must ensure `flags` has entries for every constructor ordinal present in `list`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_convert_flag_list(list: CamlValue, flags: *const i32) -> i32 {
    if flags.is_null() {
        return 0;
    }
    let mut acc: i32 = 0;
    let mut cur = from_c_val(list);
    while cur.is_block() {
        // SAFETY: `read_field` validates `cur` block bounds.
        if let Ok(hd) = unsafe { cur.read_field(0) }
            && let Ok(i63) = hd.to_int63()
            && let Ok(idx) = usize::try_from(i63.raw())
        {
            // SAFETY: Caller guarantees `idx` is in bounds of `flags`.
            acc |= unsafe { *flags.add(idx) };
        }
        // SAFETY: Advancing to list tail at field `1`.
        cur = unsafe { cur.read_field(1) }.unwrap_or(RuntimeValue::EMPTY_LIST);
    }
    acc
}

/// Raises a multi-argument exception `(tag, args[0..nargs])` (`<caml/fail.h>`).
///
/// # Arguments
/// * `tag` - Registered `Object_tag` (`248`) exception constructor `value`.
/// * `nargs` - Number of payload arguments (`<= 0` raises nullary `tag`).
/// * `arg` - Pointer to `nargs` payload `value`s.
///
/// # Safety
/// Must be called inside an active OCaml exception trap with `nargs` readable `value`s at `arg`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_raise_with_args(
    tag: CamlValue,
    nargs: i32,
    arg: *const CamlValue,
) -> ! {
    let slot = normalize_exn_slot(from_c_val(tag));
    let payload: Vec<u64> = match usize::try_from(nargs) {
        Ok(cnt) if cnt > 0 && !arg.is_null() => {
            // SAFETY: Caller guarantees `arg` points to `cnt` readable `CamlValue` words.
            let slice = unsafe { core::slice::from_raw_parts(arg, cnt) };
            slice.iter().map(|&v| from_c_val(v).raw()).collect()
        }
        _ => Vec::new(),
    };
    let bucket = alloc_exn_packet_with_slot(slot, &payload);
    // SAFETY: Unwinding across active `CamlDomainState::exn_handler` trap.
    unsafe { raise_raw_bucket_noreturn(bucket.raw()) }
}

/// Copies `bytes` plus a trailing NUL byte into nullable `dst`, returning `NULL` when `dst` is null.
///
/// # Arguments
/// * `dst` - Nullable `*mut u8` buffer with at least `bytes.len() + 1` writable bytes when non-null.
/// * `bytes` - Source byte slice excluding trailing NUL.
///
/// # Returns
/// `dst.cast::<c_char>()`, or `NULL` when `dst.is_null()`.
///
/// # Safety
/// When non-null, `dst` must point to at least `bytes.len() + 1` writable bytes.
pub const unsafe fn copy_bytes_into_nullable_stat_buf(dst: *mut u8, bytes: &[u8]) -> *mut c_char {
    if dst.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: `dst` has `bytes.len() + 1` writable bytes.
    unsafe {
        if !bytes.is_empty() {
            ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
        }
        dst.add(bytes.len()).write(0);
    }
    dst.cast::<c_char>()
}

/// Allocates and zero-initializes `num * size` off-heap bytes without raising (`<caml/memory.h>`).
///
/// # Arguments
/// * `num` - Element count.
/// * `size` - Byte size per element.
///
/// # Returns
/// Zeroed `*mut c_void`, or `NULL` on multiplication overflow or OOM.
///
/// # Safety
/// Returned non-null pointer must be released with `caml_stat_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_stat_calloc_noexc(num: CamlSize, size: CamlSize) -> *mut c_void {
    let Some(total) = num.checked_mul(size) else {
        return ptr::null_mut();
    };
    // SAFETY: Delegating allocation to `caml_stat_alloc_noexc`.
    let ptr_out = unsafe { caml_stat_alloc_noexc(total) };
    if !ptr_out.is_null() {
        let zero_len = usize::try_from(total).unwrap_or(0).max(1);
        // SAFETY: `caml_stat_alloc_noexc(total)` allocated `zero_len` writable bytes.
        unsafe { ptr::write_bytes(ptr_out.cast::<u8>(), 0, zero_len) };
    }
    ptr_out
}
