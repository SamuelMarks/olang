// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPEC: specs/08-runtime-representation-and-ffi.md#c-foreign-function-interface
//! Submodules for the cold-PID `rt_bootstrap_suite` harness.

use olang_error::OlangResult;

/// Pre-bootstrap global-root/backtrace draining and residual runtime branch coverage.
mod prebootstrap_and_residual;
/// Single- vs multi-domain `caml_modify` barrier and `Domain`/`DLS` hook dispatch coverage.
mod single_domain_hooks;

/// Executes pre-bootstrap hooks prior to `GlobalFfiRuntime` initialization, followed by single-domain
/// write-barrier and `Domain`/`DLS` hook assertions while `NEXT_THREAD_DOMAIN_ID == 1`, and concludes
/// with multi-domain `StackMap` STW major-GC coverage.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any stage fails.
#[test]
fn rt_bootstrap_and_single_domain_hooks_suite() -> OlangResult<()> {
    prebootstrap_and_residual::cover_prebootstrap_hooks_and_leaf_main()?;
    prebootstrap_and_residual::cover_arch_layouts_scratch_pool_and_blocking_unwind()?;
    prebootstrap_and_residual::cover_trap_pools_and_unwound_blocking_release();
    prebootstrap_and_residual::cover_closure_faults_and_subsystem_dispatchers()?;
    prebootstrap_and_residual::cover_dwarf_exe_candidates_and_os_stack_bounds()?;
    single_domain_hooks::single_domain_barrier_and_domain_hooks_covered()?;
    prebootstrap_and_residual::cover_multidomain_stackmap_major_gc()
}
