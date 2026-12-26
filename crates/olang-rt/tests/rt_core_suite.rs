// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPEC: docs/specs/08-runtime-representation-and-ffi.md
//! Consolidated pure and port-injected runtime integration test harness for `olang-rt`.

/// Pure and port-injected `olang-rt` runtime test submodules.
mod suite {
    use olang_error::OlangResult;

    /// Multicore domain state, STW handshakes, semaphores, and minor-GC root scanning coverage.
    mod domains_and_minor_roots;
    /// `.eh_frame_hdr` binary search, pointer encodings, LEB128 decoders, and DWARF CFA opcodes.
    mod eh_frame_cie_fde_and_opcodes;
    /// Malformed FDE/CIE guards, AAPCS64 Cheney GC root relocation, and Win64 virtual unwind cursor.
    mod eh_frame_unwind_and_win64;
    /// `olang_rt::arch` and `olang_rt::fiber` deep frame and hardware stack switching coverage.
    mod fiber_and_arch;
    /// Cheney write barriers, concurrent `Lazy`/marking/finalisers, and BIBOP slab allocator coverage.
    mod lazy_marking_and_bibop_slabs;
    /// Phase 2C `@__olang_backtrace_sites` codecs, DWARF v4/v5 `.debug_line`, and FP fallback.
    mod p2c_dwarf_v4_v5_line_reader;
    /// Phase 2C `ppc64le` and live silicon hardware CSR relocation across minor/compacting/parallel GC.
    mod p2c_live_csr_gc_relocation;
    /// Phase 2C multi-arch `MachineContext` layouts, Mach-O `__unwind_info`, and Win64 unwinding.
    mod p2c_macho_and_win64_unwind;
    /// Phase 2D `<caml/intext.h>` custom serializer hooks, ASLR code-digest tables, and block codecs.
    mod p2d_marshal_custom_and_code_tables;
    /// Phase 2D `<caml/intext.h>` float/sharing/custom streaming codecs and `OSEC-2026-23` guards.
    mod p2d_marshal_wire_and_osec_guards;
    /// `olang_rt::ports` and `olang_rt::value` coverage suite.
    mod ports_and_value;
    /// `s390x` big-endian ELF64/DWARF/`.eh_frame`/`OLANGBTS` and Windows MSF v7.00 PDB `CodeView` line coverage.
    mod s390x_be_and_pdb_codeview;
    /// C-ABI `.llvm_stackmaps` registration, FP bridging, PE32+ locator, and Win64 CSR relocation.
    mod stackmap_v3_ffi_and_pe_win64;
    /// LLVM `StackMap` v3 parser, fault-injection matrix, and multi-arch Cheney pointer relocation.
    mod stackmap_v3_parser_and_reloc;

    /// Runs the 4 `GlobalFfiRuntime`-touching stackmap and live hardware CSR relocation tests
    /// sequentially on a single OS thread so `libtest` never leaves parked `Mutator` worker threads
    /// across STW `Gc.full_major`, `Gc.compact`, or parallel STW minor GC handshakes.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if any stackmap or live CSR relocation stage fails.
    #[test]
    fn core_live_ffi_stackmap_and_csr_relocation_suite() -> OlangResult<()> {
        p2c_live_csr_gc_relocation::run_p2c_live_ffi_csr_relocation_stages()?;
        stackmap_v3_parser_and_reloc::relocating_stack_walker_promotes_and_sweeps_across_aarch64_and_x86_64()
    }
}
