// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Extended clean-room OCaml 5.5.2 `<caml/*.h>` C FFI ABI symbols for `olang-rt`.
//!
//! Exports every additional `CAMLextern` entrypoint declared across `<caml/mlvalues.h>`,
//! `<caml/alloc.h>`, `<caml/fail.h>`, `<caml/memory.h>`, `<caml/callback.h>`, `<caml/domain.h>`,
//! `<caml/address_class.h>`, `<caml/minor_gc.h>`, `<caml/major_gc.h>`, `<caml/shared_heap.h>`,
//! `<caml/weak.h>`, `<caml/finalise.h>`, `<caml/memprof.h>`, `<caml/printexc.h>`,
//! `<caml/gc_ctrl.h>`, `<caml/sys.h>`, `<caml/osdeps.h>`, `<caml/winsupport.h>`,
//! `<caml/runtime_events.h>`, `<caml/unixsupport.h>`, and `<caml/socketaddr.h>`.

use std::ffi::{c_char, c_uint, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use olang_types::CAbiBlockTag;
use olang_types::ocaml_abi::{BlockTag, Wosize};

use crate::arch::ArchCatchOutcome;
use crate::compare::CustomOperations;
use crate::domain::{CamlDomainState, DomainExecMode};
use crate::gc_major::MajorSliceMode;
use crate::runtime_events::{is_runtime_events_active_fast, monotonic_now_ns};
use crate::value::{RuntimeValue, ephe_none_sentinel_raw};

use super::{
    AllocTarget, CamlSize, CamlValue, EXCEPTION_RESULT_TAG, active_nursery_spans,
    active_thread_domain_count, alloc_block_with_fill_or_raise, alloc_exn_packet_named,
    alloc_exn_packet_with_slot, c_str_bytes, caml_acquire_runtime_system,
    caml_alloc_initialized_string, caml_callback, caml_callback2, caml_callback3, caml_callbackN,
    caml_copy_string, caml_modify, caml_raise_sys_error, caml_release_runtime_system,
    caml_stat_alloc, caml_stat_alloc_noexc, caml_stat_strdup, catch_caml_exception,
    ensure_thread_domain_ptr, fiber_engine, from_c_val, global_runtime, memprof,
    normalize_exn_slot, or_raise_invalid_arg, program_entry, promote_current_domain_minor,
    raise_named_with_rust_str, raise_raw_bucket_noreturn, signals, tls_get_domain_ctx, to_c_val,
    with_global_inner,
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

/// Duplicates NUL-terminated C string `s` onto the `caml_stat_*` heap without raising (`<caml/memory.h>`).
///
/// # Arguments
/// * `s` - NUL-terminated C string (`NULL` duplicates `""`).
///
/// # Returns
/// Newly allocated NUL-terminated `*mut c_char`, or `NULL` on OOM.
///
/// # Safety
/// Caller must pass `NULL` or a valid NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_stat_strdup_noexc(s: *const c_char) -> *mut c_char {
    // SAFETY: `s` is `NULL` or NUL-terminated per contract.
    let bytes = unsafe { c_str_bytes(s) };
    let total = u64::try_from(bytes.len().saturating_add(1)).unwrap_or(1);
    // SAFETY: Allocating `bytes.len() + 1` off-heap bytes without raising.
    let dst = unsafe { caml_stat_alloc_noexc(total) }.cast::<u8>();
    // SAFETY: `dst` is either `NULL` or has `bytes.len() + 1` writable bytes.
    unsafe { copy_bytes_into_nullable_stat_buf(dst, bytes) }
}

/// Concatenates `nargs` NUL-terminated C strings from `strs` into a newly allocated buffer (`<caml/memory.h>`).
///
/// # Arguments
/// * `nargs` - Number of string pointers in `strs` (`<= 0` returns `""`).
/// * `strs` - Pointer to `nargs` nullable C string pointers.
///
/// # Returns
/// Newly allocated NUL-terminated `*mut c_char` freeable with `caml_stat_free`.
///
/// # Safety
/// Caller must ensure `strs` points to `nargs` readable `const char *` entries when `nargs > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_stat_strconcat_array(
    nargs: i32,
    strs: *const *const c_char,
) -> *mut c_char {
    let count = usize::try_from(nargs).unwrap_or(0);
    if count == 0 || strs.is_null() {
        // SAFETY: Duplicating empty string `""`.
        return unsafe { caml_stat_strdup(c"".as_ptr()) };
    }
    let mut combined = Vec::new();
    for idx in 0..count {
        // SAFETY: `idx < count` and `strs` is non-null.
        let p = unsafe { *strs.add(idx) };
        // SAFETY: Each entry is `NULL` or NUL-terminated.
        combined.extend_from_slice(unsafe { c_str_bytes(p) });
    }
    let total = u64::try_from(combined.len().saturating_add(1)).unwrap_or(1);
    // SAFETY: Allocating `combined.len() + 1` bytes via `caml_stat_alloc`.
    let dst = unsafe { caml_stat_alloc(total) }.cast::<u8>();
    // SAFETY: `dst` is non-null with `combined.len() + 1` writable bytes.
    unsafe { copy_bytes_into_nullable_stat_buf(dst, &combined) }
}

/// Converts an [`ArchCatchOutcome`] into a `<caml/callback.h>` [`CamlResult`].
///
/// # Arguments
/// * `outcome` - Captured [`ArchCatchOutcome`].
///
/// # Returns
/// Structured [`CamlResult`].
const fn outcome_to_caml_result(outcome: ArchCatchOutcome) -> CamlResult {
    match outcome {
        ArchCatchOutcome::Returned(bits) => CamlResult {
            data: bits.cast_signed(),
            is_exception: 0,
        },
        ArchCatchOutcome::Raised(bucket) => CamlResult {
            data: bucket.cast_signed(),
            is_exception: 1,
        },
    }
}

/// Initializes the runtime from `argv` and executes `@__olang_linked_units_init`, catching any
/// uncaught OCaml exception as `Make_exception_result(exn)` (`<caml/callback.h>`).
///
/// # Arguments
/// * `argv` - Optional NUL-pointer-terminated C argument vector.
///
/// # Returns
/// `Val_unit` on normal startup, or `(bucket | 2)` (`Is_exception_result`) on uncaught exception.
///
/// # Safety
/// Caller must pass `NULL` or a NUL-pointer-terminated array of valid NUL-terminated C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_startup_exn(argv: *mut *mut c_char) -> CamlValue {
    program_entry::olang_rt_enable_all_subsystems();
    match catch_caml_exception(|| {
        // SAFETY: Caller upholds `argv` NUL-terminated contract.
        unsafe { startup_with_argv_and_hooks(argv) };
        RuntimeValue::UNIT
    }) {
        ArchCatchOutcome::Returned(bits) => bits.cast_signed(),
        ArchCatchOutcome::Raised(bucket) => bucket.cast_signed() | EXCEPTION_RESULT_TAG,
    }
}

/// Applies `closure` to `arg`, returning a structured [`CamlResult`] (`<caml/callback.h>`).
///
/// # Arguments
/// * `closure` - OCaml `Closure_tag` `value`.
/// * `arg` - Argument `value`.
///
/// # Returns
/// [`CamlResult`] carrying normal return `value` or uncaught exception packet.
///
/// # Safety
/// Caller must pass valid live OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_callback_res(closure: CamlValue, arg: CamlValue) -> CamlResult {
    outcome_to_caml_result(catch_caml_exception(|| {
        // SAFETY: Inside `catch_caml_exception` trap.
        from_c_val(unsafe { caml_callback(closure, arg) })
    }))
}

/// Applies `closure` to `arg1`, `arg2`, returning a structured [`CamlResult`] (`<caml/callback.h>`).
///
/// # Arguments
/// * `closure` - OCaml `Closure_tag` `value`.
/// * `arg1` - First argument.
/// * `arg2` - Second argument.
///
/// # Returns
/// [`CamlResult`] carrying normal return `value` or uncaught exception packet.
///
/// # Safety
/// Caller must pass valid live OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_callback2_res(
    closure: CamlValue,
    arg1: CamlValue,
    arg2: CamlValue,
) -> CamlResult {
    outcome_to_caml_result(catch_caml_exception(|| {
        // SAFETY: Inside `catch_caml_exception` trap.
        from_c_val(unsafe { caml_callback2(closure, arg1, arg2) })
    }))
}

/// Applies `closure` to `arg1`, `arg2`, `arg3`, returning a structured [`CamlResult`] (`<caml/callback.h>`).
///
/// # Arguments
/// * `closure` - OCaml `Closure_tag` `value`.
/// * `arg1` - First argument.
/// * `arg2` - Second argument.
/// * `arg3` - Third argument.
///
/// # Returns
/// [`CamlResult`] carrying normal return `value` or uncaught exception packet.
///
/// # Safety
/// Caller must pass valid live OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_callback3_res(
    closure: CamlValue,
    arg1: CamlValue,
    arg2: CamlValue,
    arg3: CamlValue,
) -> CamlResult {
    outcome_to_caml_result(catch_caml_exception(|| {
        // SAFETY: Inside `catch_caml_exception` trap.
        from_c_val(unsafe { caml_callback3(closure, arg1, arg2, arg3) })
    }))
}

/// Applies `closure` to `narg` arguments in `args`, returning a structured [`CamlResult`] (`<caml/callback.h>`).
///
/// # Arguments
/// * `closure` - OCaml `Closure_tag` `value`.
/// * `narg` - Number of arguments.
/// * `args` - Argument array pointer.
///
/// # Returns
/// [`CamlResult`] carrying normal return `value` or uncaught exception packet.
///
/// # Safety
/// Caller must pass `narg` readable `CamlValue`s at `args`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_callbackN_res(
    closure: CamlValue,
    narg: i32,
    args: *mut CamlValue,
) -> CamlResult {
    outcome_to_caml_result(catch_caml_exception(|| {
        // SAFETY: Inside `catch_caml_exception` trap.
        from_c_val(unsafe { caml_callbackN(closure, narg, args) })
    }))
}

/// Returns the calling domain's dense slot index (`0..Max_domains - 1`), or `-1` if unattached (`<caml/domain.h>`).
///
/// # Returns
/// Dense domain index in `0..127`, or `-1` on unattached foreign C threads.
#[unsafe(no_mangle)]
pub extern "C" fn caml_domain_index() -> i32 {
    let raw = tls_get_domain_ctx();
    if raw.is_null() {
        -1
    } else {
        // SAFETY: `raw` is the calling OS thread's live `ThreadDomainContext`.
        let idx = unsafe { (*raw).state.domain_index };
        i32::try_from(idx).unwrap_or(0)
    }
}

/// Reports whether at most one OS thread domain is currently attached (`<caml/domain.h>`).
///
/// # Returns
/// `1` when single-domain, `0` when multiple domains are attached.
#[unsafe(no_mangle)]
pub extern "C" fn caml_domain_alone() -> i32 {
    i32::from(active_thread_domain_count() <= 1)
}

/// Reports whether the calling OS thread is attached and currently in `Mutator` mode (`<caml/domain.h>`).
///
/// # Returns
/// `1` if holding the mutator domain lock, `0` if unattached or inside a blocking section.
#[unsafe(no_mangle)]
pub extern "C" fn caml_domain_is_holding_lock() -> i32 {
    let raw = tls_get_domain_ctx();
    if raw.is_null() {
        return 0;
    }
    // SAFETY: `raw` is the calling OS thread's live `ThreadDomainContext`.
    let dom = unsafe { (*raw).state.domain_id_typed() };
    i32::from(global_runtime().stw.domain_mode(dom).ok() == Some(DomainExecMode::Mutator))
}

/// Acquires the calling thread's domain runtime lock (`<caml/domain.h>`).
///
/// # Safety
/// Pairs with [`caml_domain_unlock`] / [`caml_release_runtime_system`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_domain_lock() {
    // SAFETY: Delegating to `caml_acquire_runtime_system`.
    unsafe { caml_acquire_runtime_system() };
}

/// Releases the calling thread's domain runtime lock (`<caml/domain.h>`).
///
/// # Safety
/// Caller must not access unrooted OCaml heap blocks until [`caml_domain_lock`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_domain_unlock() {
    // SAFETY: Delegating to `caml_release_runtime_system`.
    unsafe { caml_release_runtime_system() };
}

/// Clears [`caml_domain_external_lock_hook`] and [`caml_domain_external_unlock_hook`] (`<caml/domain.h>`).
#[unsafe(no_mangle)]
pub extern "C" fn caml_reset_domain_lock() {
    let _ = caml_domain_external_lock_hook.store_hook(None);
    let _ = caml_domain_external_unlock_hook.store_hook(None);
}

/// Classifies runtime word `v` into immediate, young nursery, major heap/atom, or external pointer (`<caml/address_class.h>`).
///
/// # Arguments
/// * `v` - Candidate OCaml `value` or foreign pointer word.
///
/// # Returns
/// [`CAML_ADDR_IMMEDIATE`], [`CAML_ADDR_YOUNG`], [`CAML_ADDR_MAJOR`], or [`CAML_ADDR_EXTERNAL`].
#[unsafe(no_mangle)]
pub extern "C" fn caml_classify_address(v: CamlValue) -> i32 {
    let rv = from_c_val(v);
    if rv.is_immediate() {
        return CAML_ADDR_IMMEDIATE;
    }
    if !rv.is_block() {
        return CAML_ADDR_EXTERNAL;
    }
    let addr = usize::try_from(rv.raw()).unwrap_or(0);
    let in_young = {
        let guard = active_nursery_spans()
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.values().any(|&(s, e)| (s..e).contains(&addr))
    };
    if in_young {
        return CAML_ADDR_YOUNG;
    }
    let atom_lo = RuntimeValue::atom(BlockTag::Structured(0)).raw();
    let atom_hi = RuntimeValue::atom(BlockTag::Custom).raw();
    let is_atom = (atom_lo..=atom_hi).contains(&rv.raw()) || rv.raw() == ephe_none_sentinel_raw();
    let in_major = is_atom || with_global_inner(|inner| inner.major_heap.has_block_raw(rv.raw()));
    if in_major {
        CAML_ADDR_MAJOR
    } else {
        CAML_ADDR_EXTERNAL
    }
}

/// Synchronously promotes all live blocks from the calling domain's minor nursery (`<caml/minor_gc.h>`).
///
/// # Safety
/// Caller must ensure live C locals are rooted via `CAMLparam*` / `CAMLlocal*`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_minor_collection() {
    let _ = promote_current_domain_minor();
}

/// Polls pending signals/GC interrupts while keeping `v` rooted across any minor promotion (`<caml/minor_gc.h>`).
///
/// # Arguments
/// * `v` - Live OCaml `value` preserved across GC/signal polling.
///
/// # Returns
/// Updated `v` after any minor promotion.
///
/// # Safety
/// Safe on any attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_check_urgent_gc(v: CamlValue) -> CamlValue {
    let mut slot = from_c_val(v).raw();
    let ds = ensure_thread_domain_ptr();
    // SAFETY: Linking `slot` into `ds->local_roots` across minor promotion and signal delivery.
    unsafe {
        let prev = (*ds).local_roots;
        let mut roots_blk = crate::domain::CamlRootsBlock {
            next: prev,
            ntables: 1,
            nitems: 1,
            tables: [
                crate::domain::AbiPtr64::from_mut_ptr(&raw mut slot),
                crate::domain::AbiPtr64::null(),
                crate::domain::AbiPtr64::null(),
                crate::domain::AbiPtr64::null(),
                crate::domain::AbiPtr64::null(),
            ],
        };
        (*ds).local_roots = crate::domain::AbiPtr64::from_mut_ptr(&raw mut roots_blk);
        let _ = promote_current_domain_minor();
        signals::poll_and_deliver_pending_signals();
        (*ds).local_roots = prev;
    }
    slot.cast_signed()
}

/// Slow-path minor-nursery refill hook (`<caml/minor_gc.h>`).
///
/// # Arguments
/// * `dom_st` - Active `*mut CamlDomainState`.
/// * `wosize` - Requested payload word count.
/// * `flags` - Allocation dispatch flags.
///
/// # Safety
/// Safe on an attached mutator domain with live locals rooted.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_small_dispatch(
    dom_st: *mut CamlDomainState,
    wosize: CamlValue,
    flags: i32,
) {
    let _ = (dom_st, wosize, flags);
    let _ = promote_current_domain_minor();
}

/// Advances the major GC by `howmuch` work units (`<= 0` selects automatic `512`-unit slice, `<caml/major_gc.h>`).
///
/// # Arguments
/// * `howmuch` - Requested work budget (`<= 0` for automatic pacing).
///
/// # Returns
/// Executed work budget (`intnat`).
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_major_collection_slice(howmuch: CamlValue) -> CamlValue {
    let budget = if howmuch <= 0 { 512 } else { howmuch };
    let tagged = to_c_val(RuntimeValue::from_i64_wrapping(budget));
    let _ = program_entry::invoke_stdlib_prim_by_name("caml_gc_major_slice", &[tagged]);
    budget
}

/// Finishes the active major GC cycle (`<caml/major_gc.h>`).
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_finish_major_cycle() {
    let _ =
        program_entry::invoke_stdlib_prim_by_name("caml_gc_major", &[to_c_val(RuntimeValue::UNIT)]);
}

/// Shades/darkens `v` during an active SATB major-marking phase (`<caml/major_gc.h>`).
///
/// # Arguments
/// * `state` - Ignored opaque scanning state (`NULL` allowed).
/// * `v` - Live OCaml `value` to shade.
/// * `ignored` - Optional slot pointer (`NULL` allowed).
///
/// # Safety
/// Caller must pass a valid immediate or live OCaml block `v`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_darken(state: *mut c_void, v: CamlValue, ignored: *mut CamlValue) {
    let _ = (state, ignored);
    super::shade_old_value_if_marking(from_c_val(v));
}

/// Allocates a `wosize`-word block with `tag` in the shared major heap without raising (`<caml/shared_heap.h>`).
///
/// # Arguments
/// * `wosize` - Payload word count (`0` returns `Atom(tag)`).
/// * `tag` - Block header tag (`0..=255`).
///
/// # Returns
/// Allocated major-heap `value`, or `0` (`(value)0`) on invalid tag or invalid `wosize`.
///
/// # Safety
/// Safe on any thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_shr_noexc(wosize: CamlSize, tag: c_uint) -> CamlValue {
    let Ok(valid_tag) = CAbiBlockTag::new(tag) else {
        return 0;
    };
    let bt = BlockTag::from_byte(valid_tag.to_byte());
    if wosize == 0 {
        return to_c_val(RuntimeValue::atom(bt));
    }
    let Ok(wo) = Wosize::new(wosize) else {
        return 0;
    };
    with_global_inner(|g| {
        g.major_heap
            .alloc_shr(wo, bt, RuntimeValue::UNIT.raw(), None)
    })
    .map_or(0, to_c_val)
}

/// Process-wide tracked dependent off-heap memory bytes credited via [`caml_alloc_dependent_memory`].
static DEPENDENT_MEMORY_BYTES: AtomicUsize = AtomicUsize::new(0);

/// Adjusts major-GC pacing proportional to off-heap consumption `res` against `max` (`<caml/shared_heap.h>`).
///
/// # Arguments
/// * `res` - Newly consumed off-heap units/bytes.
/// * `max` - Full-cycle threshold units/bytes.
///
/// # Safety
/// Safe on any thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_adjust_gc_speed(res: CamlSize, max: CamlSize) {
    if res == 0 || max == 0 {
        return;
    }
    let scaled = res.saturating_mul(64).checked_div(max).unwrap_or(0);
    let work_budget = usize::try_from(scaled.clamp(1, 1024)).unwrap_or(64);
    with_global_inner(|g| {
        // SAFETY: Empty root slice for opportunistic non-compacting idle mark/sweep slice.
        let _ = unsafe {
            g.major_heap
                .major_slice(MajorSliceMode::Idle { work_budget }, &[])
        };
    });
}

/// Credits `bsz` bytes of dependent off-heap memory toward major-GC pacing (`<caml/shared_heap.h>`).
///
/// # Arguments
/// * `bsz` - Off-heap byte count allocated by a custom block.
///
/// # Safety
/// Safe on any thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_alloc_dependent_memory(bsz: CamlSize) {
    let add = usize::try_from(bsz).unwrap_or(usize::MAX);
    let _ = DEPENDENT_MEMORY_BYTES.fetch_add(add, Ordering::Relaxed);
    // SAFETY: Pacing major GC against 64 KiB off-heap quantum.
    unsafe { caml_adjust_gc_speed(bsz, 65_536) };
}

/// Debits `bsz` bytes of freed dependent off-heap memory (`<caml/shared_heap.h>`).
///
/// # Arguments
/// * `bsz` - Off-heap byte count released by a custom block finalizer.
///
/// # Safety
/// Safe on any thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_free_dependent_memory(bsz: CamlSize) {
    let sub = usize::try_from(bsz).unwrap_or(0);
    let _ = DEPENDENT_MEMORY_BYTES.try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
        Some(cur.saturating_sub(sub))
    });
}

/// Returns the collision-free `caml_ephe_none` empty-slot sentinel (`<caml/weak.h>`).
///
/// # Returns
/// Raw `caml_ephe_none` `value`.
#[unsafe(no_mangle)]
pub extern "C" fn caml_ephe_none_value() -> CamlValue {
    ephe_none_sentinel_raw().cast_signed()
}

/// Allocates a weak pointer array of `len` slots (`<caml/weak.h>`).
///
/// # Arguments
/// * `len` - Tagged `Val_int(n)` slot count.
///
/// # Returns
/// Weak array `value`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_weak_create(len: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_weak_create", &[len])
}

/// Allocates a `K`-key ephemeron with `num_keys` key slots (`<caml/weak.h>`).
///
/// # Arguments
/// * `num_keys` - Tagged `Val_int(k)` key count.
///
/// # Returns
/// Ephemeron `value`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_ephe_create(num_keys: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_ephemeron_create", &[num_keys])
}

/// Sets or clears slot `n` of weak array `ar` to `el` (`None` / `Some x`, `<caml/weak.h>`).
///
/// # Arguments
/// * `ar` - Weak array `value`.
/// * `n` - Tagged slot index.
/// * `el` - `Val_none` or `Some(v)`.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Caller must pass valid OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_weak_set(ar: CamlValue, n: CamlValue, el: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_weak_set", &[ar, n, el])
}

/// Reads slot `n` of weak array `ar` as `'a option` (`<caml/weak.h>`).
///
/// # Arguments
/// * `ar` - Weak array `value`.
/// * `n` - Tagged slot index.
///
/// # Returns
/// `None` or `Some(v)`.
///
/// # Safety
/// Caller must pass valid OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_weak_get(ar: CamlValue, n: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_weak_get", &[ar, n])
}

/// Reads a shallow copy of slot `n` of weak array `ar` as `'a option` (`<caml/weak.h>`).
///
/// # Arguments
/// * `ar` - Weak array `value`.
/// * `n` - Tagged slot index.
///
/// # Returns
/// `None` or `Some(copy)`.
///
/// # Safety
/// Caller must pass valid OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_weak_get_copy(ar: CamlValue, n: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_weak_get_copy", &[ar, n])
}

/// Checks whether slot `n` of weak array `ar` is inhabited (`<caml/weak.h>`).
///
/// # Arguments
/// * `ar` - Weak array `value`.
/// * `n` - Tagged slot index.
///
/// # Returns
/// `Val_true` or `Val_false`.
///
/// # Safety
/// Caller must pass valid OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_weak_check(ar: CamlValue, n: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_weak_check", &[ar, n])
}

/// Blits `len` weak slots from `ars[ofs..]` into `ard[ofd..]` (`<caml/weak.h>`).
///
/// # Arguments
/// * `ars` - Source weak array.
/// * `ofs` - Tagged source offset.
/// * `ard` - Destination weak array.
/// * `ofd` - Tagged destination offset.
/// * `len` - Tagged slot count.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Caller must pass valid OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_weak_blit(
    ars: CamlValue,
    ofs: CamlValue,
    ard: CamlValue,
    ofd: CamlValue,
    len: CamlValue,
) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_weak_blit", &[ars, ofs, ard, ofd, len])
}

/// Reads key `idx` of `ephe` as `'k option` (`<caml/weak.h>`).
///
/// # Arguments
/// * `ephe` - Ephemeron `value`.
/// * `idx` - Tagged key index.
///
/// # Returns
/// `None` or `Some(k)`.
///
/// # Safety
/// Caller must pass valid OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_ephe_get_key(ephe: CamlValue, idx: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_ephemeron_get_key", &[ephe, idx])
}

/// Stores `k` into key slot `idx` of `ephe` (`<caml/weak.h>`).
///
/// # Arguments
/// * `ephe` - Ephemeron `value`.
/// * `idx` - Tagged key index.
/// * `k` - Key `value`.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Caller must pass valid OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_ephe_set_key(
    ephe: CamlValue,
    idx: CamlValue,
    k: CamlValue,
) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_ephemeron_set_key", &[ephe, idx, k])
}

/// Clears key slot `idx` of `ephe` (`<caml/weak.h>`).
///
/// # Arguments
/// * `ephe` - Ephemeron `value`.
/// * `idx` - Tagged key index.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Caller must pass valid OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_ephe_unset_key(ephe: CamlValue, idx: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_ephemeron_unset_key", &[ephe, idx])
}

/// Tests whether key slot `idx` of `ephe` is live (`<caml/weak.h>`).
///
/// # Arguments
/// * `ephe` - Ephemeron `value`.
/// * `idx` - Tagged key index.
///
/// # Returns
/// `Val_true` or `Val_false`.
///
/// # Safety
/// Caller must pass valid OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_ephe_check_key(ephe: CamlValue, idx: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_ephemeron_check_key", &[ephe, idx])
}

/// Reads the data slot of `ephe` as `'d option` (`<caml/weak.h>`).
///
/// # Arguments
/// * `ephe` - Ephemeron `value`.
///
/// # Returns
/// `None` or `Some(d)`.
///
/// # Safety
/// Caller must pass a valid ephemeron `value`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_ephe_get_data(ephe: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_ephemeron_get_data", &[ephe])
}

/// Stores `d` into the data slot of `ephe` (`<caml/weak.h>`).
///
/// # Arguments
/// * `ephe` - Ephemeron `value`.
/// * `d` - Data `value`.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Caller must pass valid OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_ephe_set_data(ephe: CamlValue, d: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_ephemeron_set_data", &[ephe, d])
}

/// Clears the data slot of `ephe` (`<caml/weak.h>`).
///
/// # Arguments
/// * `ephe` - Ephemeron `value`.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Caller must pass a valid ephemeron `value`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_ephe_unset_data(ephe: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_ephemeron_unset_data", &[ephe])
}

/// Tests whether the data slot of `ephe` is inhabited (`<caml/weak.h>`).
///
/// # Arguments
/// * `ephe` - Ephemeron `value`.
///
/// # Returns
/// `Val_true` or `Val_false`.
///
/// # Safety
/// Caller must pass a valid ephemeron `value`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_ephe_check_data(ephe: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_ephemeron_check_data", &[ephe])
}

/// Registers first-class OCaml finalizer closure `f` on heap block `v` (`<caml/finalise.h>`).
///
/// # Arguments
/// * `f` - Closure `v -> unit`.
/// * `v` - Target heap block `value`.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Caller must pass valid OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_final_register(f: CamlValue, v: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_final_register", &[f, v])
}

/// Registers finalizer-last closure `f : unit -> unit` on heap block `v` (`<caml/finalise.h>`).
///
/// # Arguments
/// * `f` - Closure `unit -> unit`.
/// * `v` - Target heap block `value`.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Caller must pass valid OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_final_register_called_without_value(
    f: CamlValue,
    v: CamlValue,
) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_final_register_called_without_value", &[f, v])
}

/// Signals that pending finalizers may run (`<caml/finalise.h>`).
///
/// # Arguments
/// * `unit` - `Val_unit`.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_final_release(unit: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_final_release", &[unit])
}

/// Starts a `Gc.Memprof` statistical memory-profiling session (`<caml/memprof.h>`).
///
/// # Arguments
/// * `rate` - Boxed `Double_tag` sampling rate `lambda`.
/// * `callstack_size` - Tagged `Val_int(n)` callstack capture depth.
/// * `tracker` - 5-field `Gc.Memprof.tracker` record `value`.
///
/// # Returns
/// `Gc.Memprof.t` session handle `value`.
///
/// # Safety
/// Caller must pass valid OCaml `value`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_memprof_start(
    rate: CamlValue,
    callstack_size: CamlValue,
    tracker: CamlValue,
) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name(
        "caml_memprof_start",
        &[rate, callstack_size, tracker],
    )
}

/// Stops the active `Gc.Memprof` session (`<caml/memprof.h>`).
///
/// # Arguments
/// * `unit` - `Val_unit`.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_memprof_stop(unit: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_memprof_stop", &[unit])
}

/// Discards callbacks for a stopped `Gc.Memprof.t` `profile` (`<caml/memprof.h>`).
///
/// # Arguments
/// * `profile` - Stopped `Gc.Memprof.t` handle `value`.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Caller must pass a valid `Gc.Memprof.t` `value`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_memprof_discard(profile: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_memprof_discard", &[profile])
}

/// Enables or disables exception backtrace recording (`<caml/printexc.h>`).
///
/// # Arguments
/// * `flag` - `Val_bool(b)`.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_record_backtrace(flag: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_record_backtrace", &[flag])
}

/// Queries whether exception backtrace recording is currently enabled (`<caml/printexc.h>`).
///
/// # Arguments
/// * `unit` - `Val_unit`.
///
/// # Returns
/// `Val_true` or `Val_false`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_backtrace_status(unit: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_backtrace_status", &[unit])
}

/// Captures the last raised exception's raw PC backtrace (`<caml/printexc.h>`).
///
/// # Arguments
/// * `unit` - `Val_unit`.
///
/// # Returns
/// `Printexc.raw_backtrace` array `value`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_get_exception_raw_backtrace(unit: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_get_exception_raw_backtrace", &[unit])
}

/// Captures up to `max_frames` native frames of the active callstack (`<caml/printexc.h>`).
///
/// # Arguments
/// * `max_frames` - Tagged `Val_int(n)` maximum depth.
///
/// # Returns
/// `Printexc.raw_backtrace` array `value`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_get_current_callstack(max_frames: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_get_current_callstack", &[max_frames])
}

/// Triggers a synchronous minor GC collection (`<caml/gc_ctrl.h>`).
///
/// # Arguments
/// * `unit` - `Val_unit`.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_gc_minor(unit: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_gc_minor", &[unit])
}

/// Completes a major GC cycle (`<caml/gc_ctrl.h>`).
///
/// # Arguments
/// * `unit` - `Val_unit`.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_gc_major(unit: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_gc_major", &[unit])
}

/// Runs a complete synchronous full major GC cycle (`<caml/gc_ctrl.h>`).
///
/// # Arguments
/// * `unit` - `Val_unit`.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_gc_full_major(unit: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_gc_full_major", &[unit])
}

/// Runs full major GC plus evacuating `BiBOP` slab compaction (`<caml/gc_ctrl.h>`).
///
/// # Arguments
/// * `unit` - `Val_unit`.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_gc_compaction(unit: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_gc_compaction", &[unit])
}

/// Advances the major GC by `work` units (`<caml/gc_ctrl.h>`).
///
/// # Arguments
/// * `work` - Tagged `Val_int(n)` budget.
///
/// # Returns
/// Tagged `Val_int(remaining)` budget.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_gc_major_slice(work: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_gc_major_slice", &[work])
}

/// Returns `(minor_words, promoted_words, major_words)` (`<caml/gc_ctrl.h>`).
///
/// # Arguments
/// * `unit` - `Val_unit`.
///
/// # Returns
/// 3-tuple of boxed `Double_tag` floats.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_gc_counters(unit: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_gc_counters", &[unit])
}

/// Returns an accurate 17-field `Gc.stat` record (`<caml/gc_ctrl.h>`).
///
/// # Arguments
/// * `unit` - `Val_unit`.
///
/// # Returns
/// 17-field `Gc.stat` record `value`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_gc_stat(unit: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_gc_stat", &[unit])
}

/// Returns a cached 17-field `Gc.stat` snapshot without heap traversal (`<caml/gc_ctrl.h>`).
///
/// # Arguments
/// * `unit` - `Val_unit`.
///
/// # Returns
/// 17-field `Gc.stat` record `value`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_gc_quick_stat(unit: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_gc_quick_stat", &[unit])
}

/// Returns the active 11-field `Gc.control` configuration record (`<caml/gc_ctrl.h>`).
///
/// # Arguments
/// * `unit` - `Val_unit`.
///
/// # Returns
/// 11-field `Gc.control` record `value`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_gc_get(unit: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_gc_get", &[unit])
}

/// Applies updated `Gc.control` parameters from `ctrl` (`<caml/gc_ctrl.h>`).
///
/// # Arguments
/// * `ctrl` - 11-field `Gc.control` record `value`.
///
/// # Returns
/// `Val_unit`.
///
/// # Safety
/// Caller must pass a valid 11-field `Gc.control` record `value`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_gc_set(ctrl: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_gc_set", &[ctrl])
}

/// Raises `Sys_error("<arg>: <strerror>")` or `Sys_error("<strerror>")` (`<caml/sys.h>`).
///
/// # Arguments
/// * `arg` - Optional OCaml `String_tag` prefix or `Nothing` (`0`).
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_sys_error(arg: CamlValue) -> ! {
    let os_msg = std::io::Error::last_os_error().to_string();
    let arg_rv = from_c_val(arg);
    // SAFETY: `string_bytes` validates `is_block()` and `BlockTag::String`.
    let full = match unsafe { arg_rv.string_bytes() } {
        Ok(prefix) if !prefix.is_empty() => {
            format!("{}: {os_msg}", String::from_utf8_lossy(prefix))
        }
        _ => os_msg,
    };
    // SAFETY: Allocating diagnostic string and unwinding via `caml_raise_sys_error`.
    unsafe {
        let msg_val = caml_alloc_initialized_string(
            u64::try_from(full.len()).unwrap_or(0),
            full.as_ptr().cast::<c_char>(),
        );
        caml_raise_sys_error(msg_val)
    }
}

/// Raises the runtime `__olang_sys_exit` unwind packet carrying `retcode_v` (`<caml/sys.h>`).
///
/// # Arguments
/// * `retcode_v` - Tagged `Val_int(code)` exit status.
///
/// # Safety
/// Must be called inside an active OCaml exception trap or `@olang_rt_run_main`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_sys_exit(retcode_v: CamlValue) -> ! {
    let pkt = alloc_exn_packet_named("__olang_sys_exit", &[from_c_val(retcode_v).raw()]);
    // SAFETY: Unwinding across active exception trap.
    unsafe { raise_raw_bucket_noreturn(pkt.raw()) }
}

/// Returns `(executable_name, argv_array)` (`<caml/sys.h>`).
///
/// # Arguments
/// * `unit` - `Val_unit`.
///
/// # Returns
/// 2-tuple `(string, string array)` `value`.
///
/// # Safety
/// Safe on an attached mutator domain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_sys_get_argv(unit: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_sys_get_argv", &[unit])
}

/// Looks up environment variable `var_name`, raising `Not_found` when unset (`<caml/sys.h>`).
///
/// # Arguments
/// * `var_name` - OCaml `String_tag` variable name.
///
/// # Returns
/// OCaml `String_tag` environment value.
///
/// # Safety
/// Must be called inside an active OCaml exception trap with valid `var_name`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_sys_getenv(var_name: CamlValue) -> CamlValue {
    program_entry::invoke_stdlib_prim_by_name("caml_sys_getenv", &[var_name])
}

/// Transcodes NUL-terminated UTF-8 string `s` into a `caml_stat_alloc` NUL-terminated UTF-16 buffer (`<caml/winsupport.h>`).
///
/// # Arguments
/// * `s` - NUL-terminated UTF-8 C string (`NULL` encodes `""`).
///
/// # Returns
/// Newly allocated `*mut u16` UTF-16 buffer freeable via `caml_stat_free`.
///
/// # Safety
/// Caller must pass `NULL` or a valid NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_stat_strdup_to_utf16(s: *const c_char) -> *mut u16 {
    // SAFETY: `s` is `NULL` or NUL-terminated.
    let utf8 = String::from_utf8_lossy(unsafe { c_str_bytes(s) });
    let mut units: Vec<u16> = utf8.encode_utf16().collect();
    units.push(0);
    let byte_len = u64::try_from(units.len().saturating_mul(2)).unwrap_or(2);
    // SAFETY: Allocating `units.len() * 2` bytes via `caml_stat_alloc`.
    let dst = unsafe { caml_stat_alloc(byte_len) }.cast::<u16>();
    // SAFETY: `dst` has `units.len()` writable `u16` slots.
    unsafe { ptr::copy_nonoverlapping(units.as_ptr(), dst, units.len()) };
    dst
}

/// Transcodes NUL-terminated UTF-16 buffer `ws` into a freshly allocated UTF-8 OCaml `string` (`<caml/winsupport.h>`).
///
/// # Arguments
/// * `ws` - NUL-terminated UTF-16 pointer (`NULL` returns `""`).
///
/// # Returns
/// Newly allocated OCaml `String_tag` `value`.
///
/// # Safety
/// Caller must pass `NULL` or a NUL-terminated UTF-16 `u16` sequence.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_copy_string_of_utf16(ws: *const u16) -> CamlValue {
    if ws.is_null() {
        // SAFETY: Allocating empty OCaml string `""`.
        return unsafe { caml_alloc_initialized_string(0, ptr::null()) };
    }
    let mut len = 0_usize;
    // SAFETY: Caller guarantees `ws` is NUL-terminated.
    while unsafe { ws.add(len).read_unaligned() != 0 } {
        len = len.saturating_add(1);
    }
    let mut units = Vec::with_capacity(len);
    for idx in 0..len {
        // SAFETY: `idx < len` before trailing `0` code unit.
        units.push(unsafe { ws.add(idx).read_unaligned() });
    }
    let decoded = String::from_utf16_lossy(&units);
    // SAFETY: Copying `decoded` UTF-8 bytes into an OCaml `String_tag` block.
    unsafe {
        caml_alloc_initialized_string(
            u64::try_from(decoded.len()).unwrap_or(0),
            decoded.as_ptr().cast::<c_char>(),
        )
    }
}

/// Maps a Win32 `GetLastError()` code `win_err` to a POSIX-compatible `errno` (`<caml/winsupport.h>`).
///
/// # Arguments
/// * `win_err` - Unsigned 32-bit Win32 system error code.
///
/// # Returns
/// Corresponding POSIX `errno` integer (`0` when `win_err == 0`).
#[unsafe(no_mangle)]
pub const extern "C" fn caml_win32_maperr(win_err: u32) -> i32 {
    match win_err {
        0 => 0,
        2 | 3 => 2,      // ERROR_FILE_NOT_FOUND / PATH_NOT_FOUND -> ENOENT
        5 => 13,         // ERROR_ACCESS_DENIED -> EACCES
        6 => 9,          // ERROR_INVALID_HANDLE -> EBADF
        8 | 14 => 12,    // ERROR_NOT_ENOUGH_MEMORY / OUTOFMEMORY -> ENOMEM
        17 => 18,        // ERROR_NOT_SAME_DEVICE -> EXDEV
        32 | 33 => 16,   // ERROR_SHARING_VIOLATION / LOCK_VIOLATION -> EBUSY
        80 | 183 => 17,  // ERROR_FILE_EXISTS / ALREADY_EXISTS -> EEXIST
        109 | 232 => 32, // ERROR_BROKEN_PIPE / NO_DATA -> EPIPE
        145 => 39,       // ERROR_DIR_NOT_EMPTY -> ENOTEMPTY
        10035 => 11,     // WSAEWOULDBLOCK -> EAGAIN
        10048 => 48,     // WSAEADDRINUSE -> EADDRINUSE
        10060 => 60,     // WSAETIMEDOUT -> ETIMEDOUT
        10061 => 61,     // WSAECONNREFUSED -> ECONNREFUSED
        _ => 22,         // fallback -> EINVAL
    }
}

/// Allocates an OCaml `string` from NUL-terminated OS string `s_os` (`<caml/osdeps.h>`).
///
/// # Arguments
/// * `s_os` - NUL-terminated `*const CamlCharOs` (`NULL` returns `""`).
///
/// # Returns
/// Newly allocated OCaml `String_tag` `value`.
///
/// # Safety
/// Caller must pass `NULL` or a valid NUL-terminated OS string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_copy_string_of_os(s_os: *const CamlCharOs) -> CamlValue {
    #[cfg(windows)]
    {
        // SAFETY: `CamlCharOs` is `u16` on Windows.
        unsafe { caml_copy_string_of_utf16(s_os) }
    }
    #[cfg(not(windows))]
    {
        // SAFETY: `CamlCharOs` is `c_char` on POSIX.
        unsafe { caml_copy_string(s_os) }
    }
}

/// Duplicates NUL-terminated OS string `s_os` onto the `caml_stat_*` allocator (`<caml/osdeps.h>`).
///
/// # Arguments
/// * `s_os` - NUL-terminated `*const CamlCharOs` (`NULL` duplicates `""`).
///
/// # Returns
/// Newly allocated `*mut CamlCharOs` buffer freeable via `caml_stat_free`.
///
/// # Safety
/// Caller must pass `NULL` or a valid NUL-terminated OS string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_stat_strdup_os(s_os: *const CamlCharOs) -> *mut CamlCharOs {
    #[cfg(windows)]
    {
        // SAFETY: Round-tripping UTF-16 `s_os` onto a `caml_stat_alloc` UTF-16 buffer.
        let ocaml_s = unsafe { caml_copy_string_of_utf16(s_os) };
        let rv = from_c_val(ocaml_s);
        let bytes = unsafe { rv.string_bytes() }.unwrap_or(b"");
        let mut nul_utf8 = Vec::with_capacity(bytes.len().saturating_add(1));
        nul_utf8.extend_from_slice(bytes);
        nul_utf8.push(0);
        unsafe { caml_stat_strdup_to_utf16(nul_utf8.as_ptr().cast::<c_char>()) }
    }
    #[cfg(not(windows))]
    {
        // SAFETY: `CamlCharOs` is `c_char` on POSIX.
        unsafe { caml_stat_strdup(s_os) }
    }
}

/// Reports whether `Runtime_events` ring emission is currently active (`<caml/runtime_events.h>`).
///
/// # Returns
/// `1` when active and unpaused, `0` otherwise.
#[unsafe(no_mangle)]
pub extern "C" fn caml_runtime_events_are_active() -> i32 {
    i32::from(is_runtime_events_active_fast())
}

/// Reads the runtime's monotonic nanosecond timestamp (`<caml/runtime_events.h>`).
///
/// # Returns
/// Monotonic nanosecond counter (`u64`).
#[unsafe(no_mangle)]
pub extern "C" fn caml_runtime_events_current_timestamp() -> u64 {
    monotonic_now_ns()
}

/// Table mapping POSIX `errno` codes to `stdlib/unix.ml` `Unix.error` constructor ordinals.
#[cfg(unix)]
const POSIX_UNIX_ERROR_ORDINALS: &[(i32, i64)] = &[
    (libc::E2BIG, 0),
    (libc::EACCES, 1),
    (libc::EAGAIN, 2),
    (libc::EBADF, 3),
    (libc::EBUSY, 4),
    (libc::ECHILD, 5),
    (libc::EDEADLK, 6),
    (libc::EDOM, 7),
    (libc::EEXIST, 8),
    (libc::EFAULT, 9),
    (libc::EFBIG, 10),
    (libc::EINTR, 11),
    (libc::EINVAL, 12),
    (libc::EIO, 13),
    (libc::EISDIR, 14),
    (libc::EMFILE, 15),
    (libc::EMLINK, 16),
    (libc::ENAMETOOLONG, 17),
    (libc::ENFILE, 18),
    (libc::ENODEV, 19),
    (libc::ENOENT, 20),
    (libc::ENOEXEC, 21),
    (libc::ENOLCK, 22),
    (libc::ENOMEM, 23),
    (libc::ENOSPC, 24),
    (libc::ENOSYS, 25),
    (libc::ENOTDIR, 26),
    (libc::ENOTEMPTY, 27),
    (libc::ENOTTY, 28),
    (libc::ENXIO, 29),
    (libc::EPERM, 30),
    (libc::EPIPE, 31),
    (libc::ERANGE, 32),
    (libc::EROFS, 33),
    (libc::ESPIPE, 34),
    (libc::ESRCH, 35),
    (libc::EXDEV, 36),
    (libc::EINPROGRESS, 38),
    (libc::EALREADY, 39),
    (libc::ENOTSOCK, 40),
    (libc::EDESTADDRREQ, 41),
    (libc::EMSGSIZE, 42),
    (libc::EPROTOTYPE, 43),
    (libc::ENOPROTOOPT, 44),
    (libc::EPROTONOSUPPORT, 45),
    (libc::ESOCKTNOSUPPORT, 46),
    (libc::EOPNOTSUPP, 47),
    (libc::EPFNOSUPPORT, 48),
    (libc::EAFNOSUPPORT, 49),
    (libc::EADDRINUSE, 50),
    (libc::EADDRNOTAVAIL, 51),
    (libc::ENETDOWN, 52),
    (libc::ENETUNREACH, 53),
    (libc::ENETRESET, 54),
    (libc::ECONNABORTED, 55),
    (libc::ECONNRESET, 56),
    (libc::ENOBUFS, 57),
    (libc::EISCONN, 58),
    (libc::ENOTCONN, 59),
    (libc::ESHUTDOWN, 60),
    (libc::ETOOMANYREFS, 61),
    (libc::ETIMEDOUT, 62),
    (libc::ECONNREFUSED, 63),
    (libc::EHOSTDOWN, 64),
    (libc::EHOSTUNREACH, 65),
    (libc::ELOOP, 66),
    (libc::EOVERFLOW, 67),
];

/// Encodes a POSIX `errcode` into OCaml `Unix.error` (`stdlib/unix.ml` ordinal `0..=67` or `EUNKNOWNERR(errcode)`).
///
/// # Arguments
/// * `errcode` - POSIX `errno` integer.
///
/// # Returns
/// Tagged `Unix.error` [`RuntimeValue`].
#[must_use]
pub fn encode_unix_error_variant(errcode: i32) -> RuntimeValue {
    #[cfg(unix)]
    let ord_opt = POSIX_UNIX_ERROR_ORDINALS
        .iter()
        .find_map(|&(code, ord)| (code == errcode).then_some(ord));
    #[cfg(not(unix))]
    let ord_opt: Option<i64> = (errcode == 2).then_some(20);
    if let Some(ord) = ord_opt {
        return RuntimeValue::from_i64_wrapping(ord);
    }
    let tagged_code = RuntimeValue::from_i64_wrapping(i64::from(errcode));
    alloc_block_with_fill_or_raise(
        1,
        0,
        tagged_code.raw(),
        AllocTarget::MajorOnly,
        memprof::MemprofAllocSource::Normal,
    )
}

/// Raises `Unix.Unix_error(err, cmdname, cmdarg)` with explicit `errcode` (`<caml/unixsupport.h>`).
///
/// # Arguments
/// * `errcode` - POSIX `errno` integer code.
/// * `cmdname` - NUL-terminated system-call name (`NULL` encodes `""`).
/// * `cmdarg` - Optional OCaml `String_tag` argument or `Nothing` (`0`).
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn unix_error(errcode: i32, cmdname: *const c_char, cmdarg: CamlValue) -> ! {
    let err_rv = encode_unix_error_variant(errcode);
    // SAFETY: `cmdname` is `NULL` or NUL-terminated.
    let cmd_c = unsafe { caml_copy_string(cmdname) };
    let arg_rv = from_c_val(cmdarg);
    // SAFETY: Checking whether `cmdarg` is a valid `String_tag` block (`Nothing == 0` falls back to `""`).
    let arg_c = if unsafe { arg_rv.string_bytes() }.is_ok() {
        cmdarg
    } else {
        // SAFETY: Allocating `""`.
        unsafe { caml_alloc_initialized_string(0, ptr::null()) }
    };
    let pkt = alloc_exn_packet_named(
        "Unix.Unix_error",
        &[
            err_rv.raw(),
            from_c_val(cmd_c).raw(),
            from_c_val(arg_c).raw(),
        ],
    );
    // SAFETY: Unwinding across active exception trap.
    unsafe { raise_raw_bucket_noreturn(pkt.raw()) }
}

/// Raises `Unix.Unix_error` using the thread's current OS `errno` (`<caml/unixsupport.h>`).
///
/// # Arguments
/// * `cmdname` - NUL-terminated system-call name.
/// * `cmdarg` - Optional OCaml `String_tag` argument or `Nothing` (`0`).
///
/// # Safety
/// Must be called inside an active OCaml exception trap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn uerror(cmdname: *const c_char, cmdarg: CamlValue) -> ! {
    let code = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
    // SAFETY: Delegating to `unix_error`.
    unsafe { unix_error(code, cmdname, cmdarg) }
}

/// Encodes an `ADDR_INET(inet_addr, port)` block `rv` into IPv4 or IPv6 POSIX `*saddr` and `*slen`.
///
/// # Arguments
/// * `rv` - Live 2-field `ADDR_INET` block [`RuntimeValue`].
/// * `saddr` - Non-null destination `sock_addr_union *` buffer.
/// * `slen` - Non-null output `*mut CamlSocklenParam`.
///
/// # Safety
/// Caller must guarantee `saddr` has `sizeof(sockaddr_storage)` writable bytes and `slen` is writable.
#[cfg(unix)]
unsafe fn write_inet_sockaddr(rv: RuntimeValue, saddr: *mut c_void, slen: *mut CamlSocklenParam) {
    // SAFETY: Reading `inet_addr` string and `port` integer from `ADDR_INET`.
    let ip_rv = or_raise_invalid_arg(unsafe { rv.read_field(0) });
    let port_rv = or_raise_invalid_arg(unsafe { rv.read_field(1) });
    let ip_bytes = or_raise_invalid_arg(unsafe { ip_rv.string_bytes() });
    let raw_port = or_raise_invalid_arg(port_rv.to_int63()).raw();
    let be_port = u16::try_from(raw_port.clamp(0, 65_535))
        .unwrap_or(0)
        .to_be();
    if let Ok(v4) = <[u8; 4]>::try_from(ip_bytes) {
        // SAFETY: Zeroed `sockaddr_in` is valid POD.
        let mut sin: libc::sockaddr_in = unsafe { core::mem::zeroed() };
        sin.sin_family = libc::sa_family_t::try_from(libc::AF_INET).unwrap_or(2);
        sin.sin_port = be_port;
        sin.sin_addr.s_addr = u32::from_ne_bytes(v4);
        // SAFETY: Writing `sockaddr_in` into `saddr` and its size into `slen`.
        unsafe {
            saddr.cast::<libc::sockaddr_in>().write_unaligned(sin);
            slen.write(CamlSocklenParam::try_from(size_of::<libc::sockaddr_in>()).unwrap_or(0));
        }
    } else if let Ok(v6) = <[u8; 16]>::try_from(ip_bytes) {
        // SAFETY: Zeroed `sockaddr_in6` is valid POD.
        let mut sin6: libc::sockaddr_in6 = unsafe { core::mem::zeroed() };
        sin6.sin6_family = libc::sa_family_t::try_from(libc::AF_INET6).unwrap_or(30);
        sin6.sin6_port = be_port;
        sin6.sin6_addr.s6_addr = v6;
        // SAFETY: Writing `sockaddr_in6` into `saddr` and its size into `slen`.
        unsafe {
            saddr.cast::<libc::sockaddr_in6>().write_unaligned(sin6);
            slen.write(CamlSocklenParam::try_from(size_of::<libc::sockaddr_in6>()).unwrap_or(0));
        }
    } else {
        raise_named_with_rust_str(
            "Invalid_argument",
            "caml_unix_get_sockaddr: inet_addr must be 4 or 16 bytes",
        );
    }
}

/// Decodes OCaml `Unix.sockaddr` `vaddr` into OS `*saddr` and `*slen` (`<caml/socketaddr.h>`).
///
/// # Arguments
/// * `vaddr` - OCaml `ADDR_UNIX(path)` (tag `0`) or `ADDR_INET(inet_addr, port)` (tag `1`) `value`.
/// * `saddr` - Non-null destination `*mut c_void` (`union sock_addr_union *`, >= `sizeof(sockaddr_storage)` bytes).
/// * `slen` - Non-null output `*mut CamlSocklenParam`.
///
/// # Safety
/// Caller must pass valid `vaddr`, writable `sock_addr_union` storage at `saddr`, and writable `slen`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_unix_get_sockaddr(
    vaddr: CamlValue,
    saddr: *mut c_void,
    slen: *mut CamlSocklenParam,
) {
    if saddr.is_null() || slen.is_null() {
        raise_named_with_rust_str("Invalid_argument", "caml_unix_get_sockaddr: null output");
    }
    #[cfg(unix)]
    {
        let rv = from_c_val(vaddr);
        // SAFETY: Validating `vaddr` header tag.
        let hdr = or_raise_invalid_arg(unsafe { rv.read_header() });
        // SAFETY: Zeroing destination `sockaddr_storage` before populating family/address fields.
        unsafe { ptr::write_bytes(saddr.cast::<u8>(), 0, size_of::<libc::sockaddr_storage>()) };
        match hdr.tag.to_byte() {
            0 => {
                // SAFETY: Reading `path` string from `ADDR_UNIX`.
                let path_rv = or_raise_invalid_arg(unsafe { rv.read_field(0) });
                let path_bytes = or_raise_invalid_arg(unsafe { path_rv.string_bytes() });
                // SAFETY: Zeroed `sockaddr_un` is valid POD.
                let mut sun: libc::sockaddr_un = unsafe { core::mem::zeroed() };
                if path_bytes.len() >= sun.sun_path.len() {
                    // SAFETY: Raising `ENAMETOOLONG` across active exception trap.
                    unsafe { unix_error(libc::ENAMETOOLONG, c"get_sockaddr".as_ptr(), 0) };
                }
                sun.sun_family = libc::sa_family_t::try_from(libc::AF_UNIX).unwrap_or(1);
                // SAFETY: `path_bytes.len() < sun.sun_path.len()`.
                unsafe {
                    ptr::copy_nonoverlapping(
                        path_bytes.as_ptr(),
                        sun.sun_path.as_mut_ptr().cast::<u8>(),
                        path_bytes.len(),
                    );
                    saddr.cast::<libc::sockaddr_un>().write_unaligned(sun);
                    slen.write(
                        CamlSocklenParam::try_from(size_of::<libc::sockaddr_un>()).unwrap_or(0),
                    );
                }
            }
            // SAFETY: Delegating `ADDR_INET` decoding to `write_inet_sockaddr`.
            1 => unsafe { write_inet_sockaddr(rv, saddr, slen) },
            _ => raise_named_with_rust_str(
                "Invalid_argument",
                "caml_unix_get_sockaddr: invalid sockaddr tag",
            ),
        }
    }
    #[cfg(not(unix))]
    {
        let _ = vaddr;
        unsafe { slen.write(0) };
    }
}

/// Allocates an OCaml `Unix.sockaddr` from OS `*saddr` of `slen` bytes (`<caml/socketaddr.h>`).
///
/// # Arguments
/// * `saddr` - Non-null `*const c_void` (`const union sock_addr_union *`).
/// * `slen` - Byte length of `*saddr`.
/// * `close_on_error` - Optional file descriptor closed before raising on error (`< 0` if none).
///
/// # Returns
/// Newly allocated `ADDR_UNIX(path)` or `ADDR_INET(inet_addr, port)` `value`.
///
/// # Safety
/// Caller must pass at least `slen` readable bytes at `saddr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn caml_unix_alloc_sockaddr(
    saddr: *const c_void,
    slen: CamlSocklenParam,
    close_on_error: i32,
) -> CamlValue {
    if saddr.is_null() || slen == 0 {
        #[cfg(unix)]
        if close_on_error >= 0 {
            // SAFETY: Closing caller-owned error fd before raising.
            let _ = unsafe { libc::close(close_on_error) };
        }
        #[cfg(not(unix))]
        let _ = close_on_error;
        raise_named_with_rust_str("Invalid_argument", "caml_unix_alloc_sockaddr: empty saddr");
    }
    #[cfg(unix)]
    {
        // SAFETY: Reading `sa_family` from non-null `sockaddr` header.
        let fam = i32::from(unsafe { (*saddr.cast::<libc::sockaddr>()).sa_family });
        if fam == libc::AF_UNIX {
            // SAFETY: `saddr` holds a `sockaddr_un`.
            let sun = unsafe { saddr.cast::<libc::sockaddr_un>().read_unaligned() };
            let raw_path: &[u8] = unsafe {
                core::slice::from_raw_parts(sun.sun_path.as_ptr().cast::<u8>(), sun.sun_path.len())
            };
            let nul_pos = raw_path
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(raw_path.len());
            let path_val = unsafe {
                caml_alloc_initialized_string(
                    u64::try_from(nul_pos).unwrap_or(0),
                    raw_path.as_ptr().cast::<c_char>(),
                )
            };
            return unsafe { caml_alloc_1(0, path_val) };
        }
        if fam == libc::AF_INET {
            // SAFETY: `saddr` holds a `sockaddr_in`.
            let sin = unsafe { saddr.cast::<libc::sockaddr_in>().read_unaligned() };
            let ip_bytes = sin.sin_addr.s_addr.to_ne_bytes();
            let ip_val =
                unsafe { caml_alloc_initialized_string(4, ip_bytes.as_ptr().cast::<c_char>()) };
            let port_val = to_c_val(RuntimeValue::from_i64_wrapping(i64::from(u16::from_be(
                sin.sin_port,
            ))));
            return unsafe { caml_alloc_2(1, ip_val, port_val) };
        }
        if fam == libc::AF_INET6 {
            // SAFETY: `saddr` holds a `sockaddr_in6`.
            let sin6 = unsafe { saddr.cast::<libc::sockaddr_in6>().read_unaligned() };
            let ip_val = unsafe {
                caml_alloc_initialized_string(16, sin6.sin6_addr.s6_addr.as_ptr().cast::<c_char>())
            };
            let port_val = to_c_val(RuntimeValue::from_i64_wrapping(i64::from(u16::from_be(
                sin6.sin6_port,
            ))));
            return unsafe { caml_alloc_2(1, ip_val, port_val) };
        }
        if close_on_error >= 0 {
            let _ = unsafe { libc::close(close_on_error) };
        }
        unsafe { unix_error(libc::EAFNOSUPPORT, c"alloc_sockaddr".as_ptr(), 0) }
    }
    #[cfg(not(unix))]
    {
        raise_named_with_rust_str("Invalid_argument", "caml_unix_alloc_sockaddr: unsupported")
    }
}
