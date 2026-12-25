// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPEC: docs/specs/08-runtime-representation-and-ffi.md
//! Consolidated single-thread C-ABI, FFI, POSIX/Win32 `Unix`, `Dynlink`, signal, GC, fiber,
//! and WebAssembly linear-memory integration test harness for `olang-rt`.

/// Consolidated `olang-rt` FFI, GC, signal, `Unix`, `Dynlink`, and WebAssembly test submodules.
mod suite {
    use olang_error::OlangResult;

    /// `HostFiberArchPort::saved_sp`, `FiberTable::reperform`, `Infix_tag`, and `Bigarray` (`OSEC-2026-22`).
    mod bigarray_and_rt_gap;
    /// Concurrency, GC, `Domain`/`DLS` hooks, `Lazy`/`Weak`/`Ephemeron`, and hardware fiber engine.
    mod concurrency_gc_fiber;
    /// `<caml/*.h>` C FFI allocation, callbacks, `Bigarray`, fibers, and method vtables.
    mod ffi_callbacks_and_bigarray;
    /// FFI fault traps, compiled C conformance dylibs, uniform closure currying, and inline traps.
    mod ffi_closures_traps_arenas;
    /// Multi-domain STW Major GC, finalisers, non-shading ephemerons, and `Obj` primitives.
    mod multidomain_gc_and_memprof;
    /// Statistical `Gc.Memprof` lifecycle, cross-domain fibers, async signals, and backtraces.
    mod multidomain_signals_and_backtraces;
    /// Phase 2A `Lazy` CAS contention, `Weak`/`Ephemeron` guards, simulated compaction, and `Gc.Tweak`.
    mod p2a_major_slice_and_ephemerons;
    /// Phase 2A parallel STW minor GC, promotion OOM rollback, and lock-free `Lazy` typestates.
    mod p2a_parallel_minor_gc;
    /// Phase 2A live Yuasa SATB barriers, deferred multi-domain `Gc.Memprof`, compaction, and stackmaps.
    mod p2a_satb_and_compaction;
    /// Phase 2B dynamic `2 KiB` fibers, `%reperform` migration, `PROT_NONE` `Stack_overflow`, and signals.
    mod p2b_fibers_and_signals;
    /// Phase 2B `<dir>/<pid>.events` mmap `Runtime_events` telemetry and nested C-stack fiber chaining.
    mod p2b_mmap_events_and_nested_c_stacks;
    /// Phase 2D `<caml/*.h>` startup hooks, `caml_callback*_res`, `caml_stat_*`, and all 43 C headers.
    mod p2d_c_abi_hooks_and_headers;
    /// Phase 2D dense domain indices, domain lock hooks, Tag-`0` exception packets, and `caml_alloc_1..9`.
    mod p2d_c_abi_values_and_exceptions;
    /// Phase 2D 4-stage typestate-verified `OLANGDYN\x02` `Dynlink` policy matrix and host loader API.
    mod p2d_dynlink_v2_and_host_api;
    /// Phase 2D `Bigarray` `MappedFile` `munmap` reclamation, port-injected `Unix`, and live POSIX hooks.
    mod p2d_mmap_and_posix_hooks;
    /// Phase 2D live POSIX credentials/timers/sockets, portable `Win32UnixBridge`, and descriptor codecs.
    mod p2d_win32_unix_bridge;
    /// Phase 3A domain-multiplexed `systhreads` and `getprotobynumber`/`getservbyport` coverage.
    mod phase3a_systhreads_and_netdb;
    /// IEEE numeric intrinsics, 64-bit channel/filesystem primitives, `Marshal`, and `compare`.
    mod prims_numeric_sys_and_marshal;
    /// Multi-arch descriptors, ASLR/PIE `StackMap` slide, residual guards, and all 25 `<caml/*.h>` headers.
    mod prims_stackmap_and_caml_headers;
    /// `@olang_program_entry`, `%...` intrinsics, `caml_*` stdlib primitives, and optional subsystems.
    mod program_entry;
    /// Structural `compare`, Murmur3 `seeded_hash`, `Marshal` (`OSEC-2026-23`), and `Runtime_events`.
    mod services_hash_marshal_events;
    /// `olang_rt::ffi::unix_ops` syscalls, numeric formatters, and buffered-channel I/O coverage.
    mod unix_syscalls;
    /// Phase W2 WebAssembly `AbiPtr64<T>`, `WasmPageArenaManager`, `1..=80` arities, and shadow-stack GC.
    mod wasm_arenas_closures_and_shadow_gc;
    /// Phase W2 WebAssembly EH trampolines, `Asyncify`/`WasmFX` schedulers, WASI bridge, and SP hooks.
    mod wasm_eh_schedulers_and_host_bridge;

    /// Executes all global C-ABI, FFI, GC, fiber, signal, `Unix`, `Dynlink`, and WebAssembly suites
    /// sequentially on a single OS thread so `GlobalFfiRuntime` never observes parked `libtest` worker
    /// threads left in `Mutator` state during STW GC handshakes, running `concurrency_gc_fiber` after
    /// all `domain_hooks == None` suites and running `.llvm_stackmaps` registration tails last.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if any FFI subsystem test fails.
    #[test]
    fn rt_ffi_consolidated_suite() -> OlangResult<()> {
        p2a_parallel_minor_gc::run_p2a_parallel_minor_gc_suite()?;
        p2a_major_slice_and_ephemerons::cover_gc_tweak_ramp_slice_modes_and_stat_primitives()?;
        p2a_satb_and_compaction::run_p2a_satb_and_compaction_pre_stackmaps_suite()?;
        p2b_fibers_and_signals::run_p2b_fibers_and_signals_suite()?;
        p2b_mmap_events_and_nested_c_stacks::run_p2b_mmap_events_and_nested_c_stacks_suite()?;
        prims_stackmap_and_caml_headers::exercise_remaining_numeric_stackmap_marshal_and_channel_edges()?;
        phase3a_systhreads_and_netdb::phase3a_multiplexed_systhreads_cover_all_branches()?;
        p2d_mmap_and_posix_hooks::run_p2d_mmap_and_posix_hooks_suite()?;
        p2d_win32_unix_bridge::portable_win32_unix_bridge_is_100_percent_covered()?;
        p2d_dynlink_v2_and_host_api::run_p2d_dynlink_v2_and_host_api_suite()?;
        p2d_c_abi_values_and_exceptions::run_p2d_c_abi_values_and_exceptions_suite()?;
        p2d_c_abi_hooks_and_headers::run_p2d_c_abi_hooks_and_headers_suite()?;
        multidomain_gc_and_memprof::multidomain_major_gc_finalisers_ephemerons_and_obj_primitives(
        )?;
        multidomain_signals_and_backtraces::run_multidomain_signals_and_backtraces_suite()?;
        wasm_arenas_closures_and_shadow_gc::run_wasm_arenas_closures_and_shadow_gc_suite()?;
        wasm_eh_schedulers_and_host_bridge::run_wasm_eh_schedulers_and_host_bridge_suite()?;
        bigarray_and_rt_gap::run_bigarray_and_rt_gap_suite()?;
        unix_syscalls::unix_oo_mod_dynlink_and_format_all_branches_covered()?;
        program_entry::program_entry_and_stdlib_primitives_all_branches_covered()?;
        prims_numeric_sys_and_marshal::run_prims_numeric_sys_and_marshal_suite()?;
        services_hash_marshal_events::run_services_hash_marshal_events_suite()?;
        ffi_callbacks_and_bigarray::run_ffi_callbacks_and_bigarray_suite()?;
        ffi_closures_traps_arenas::run_ffi_closures_traps_arenas_suite()?;
        // SAFETY: Detaching the test thread before `concurrency_gc_fiber` so its `attach_domain_at_deep_stack`
        // anchors `root.stack_top` inside a fresh deep stack frame and unregisters cleanly at Step 8b.
        unsafe {
            let _ = olang_rt::ffi::caml_c_thread_unregister();
        }
        concurrency_gc_fiber::concurrency_gc_and_fiber_engine_full_coverage()?;
        prims_stackmap_and_caml_headers::run_prims_stackmap_and_caml_headers_suite()?;
        p2a_satb_and_compaction::cover_cross_domain_racy_lazy_and_multidomain_stackmaps()
    }
}
