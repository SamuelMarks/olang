// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `riscv64gc` (`LP64D`), `s390x` (`ELF`), and `powerpc64le` (`ELFv2`) hardware context switching and unwinding bridges.

#[cfg(any(
    target_arch = "riscv64",
    target_arch = "s390x",
    target_arch = "powerpc64"
))]
use super::{ArchCatchOutcome, MachineContext};

/// Naked `riscv64` (`LP64D` psABI) fiber bootstrap trampoline invoking `s1(a0 = s2)` with root `s0 = 0`, `ra = 0`.
///
/// # Safety
/// Must only be jumped to via [`raw_switch_stacks`] with `s1` holding a valid [`FiberEntryFn`](crate::ports::FiberEntryFn)
/// and `sp` pointing to a 16-byte-aligned fiber stack top.
#[cfg(target_arch = "riscv64")]
#[unsafe(naked)]
pub(super) unsafe extern "C" fn host_fiber_entry_trampoline() -> ! {
    core::arch::naked_asm!(
        "mv s0, zero",
        "mv ra, zero",
        "mv a0, s2",
        "jalr ra, s1, 0",
        "ebreak",
    );
}

/// Naked `s390x` (ELF z/Architecture ABI) fiber bootstrap trampoline invoking `%r6(%r2 = %r7)` with `160`-byte save area.
///
/// # Safety
/// Must only be jumped to via [`raw_switch_stacks`] with `%r6` holding a valid [`FiberEntryFn`](crate::ports::FiberEntryFn)
/// and `%r15` biased by `160` bytes below the 16-byte-aligned stack top.
#[cfg(target_arch = "s390x")]
#[unsafe(naked)]
pub(super) unsafe extern "C" fn host_fiber_entry_trampoline() -> ! {
    core::arch::naked_asm!(
        "lghi %r11, 0",
        "lghi %r14, 0",
        "xc 0(8,%r15), 0(%r15)",
        "lgr %r2, %r7",
        "lgr %r1, %r6",
        "basr %r14, %r1",
        ".long 0",
    );
}

/// Naked `powerpc64le` (`ELFv2` ABI) fiber bootstrap trampoline setting `r12 = r14` and invoking `r14(r3 = r15)`.
///
/// # Safety
/// Must only be jumped to via [`raw_switch_stacks`] with `r14` holding a valid [`FiberEntryFn`](crate::ports::FiberEntryFn)
/// and `r1` pointing to a 32-byte-reserved, 16-byte-aligned `ELFv2` minimum stack frame.
#[cfg(target_arch = "powerpc64")]
#[unsafe(naked)]
pub(super) unsafe extern "C" fn host_fiber_entry_trampoline() -> ! {
    core::arch::naked_asm!(
        "li 0, 0",
        "li 31, 0",
        "mtlr 0",
        "std 0, 0(1)",
        "mr 3, 15",
        "mr 12, 14",
        "mtctr 12",
        "bctrl",
        "trap",
    );
}

/// Saves `riscv64` (`LP64D` psABI) `ra`, `sp`, `s0..s11`, and `fs0..fs11` into `*from` and resumes `*to`.
///
/// # Arguments
/// * `from` - Non-null destination [`MachineContext`] receiving the caller's state (`a0`).
/// * `to` - Non-null source [`MachineContext`] to resume (`a1`).
///
/// # Safety
/// Caller must ensure `from` and `to` point to valid disjoint [`MachineContext`] instances backed
/// by live 16-byte-aligned stacks.
#[cfg(target_arch = "riscv64")]
#[unsafe(naked)]
pub unsafe extern "C" fn raw_switch_stacks(from: *mut MachineContext, to: *const MachineContext) {
    core::arch::naked_asm!(
        "sd ra,  0(a0)",
        "sd sp,  8(a0)",
        "sd s0,  16(a0)",
        "sd s1,  24(a0)",
        "sd s2,  32(a0)",
        "sd s3,  40(a0)",
        "sd s4,  48(a0)",
        "sd s5,  56(a0)",
        "sd s6,  64(a0)",
        "sd s7,  72(a0)",
        "sd s8,  80(a0)",
        "sd s9,  88(a0)",
        "sd s10, 96(a0)",
        "sd s11, 104(a0)",
        "fsd fs0,  112(a0)",
        "fsd fs1,  120(a0)",
        "fsd fs2,  128(a0)",
        "fsd fs3,  136(a0)",
        "fsd fs4,  144(a0)",
        "fsd fs5,  152(a0)",
        "fsd fs6,  160(a0)",
        "fsd fs7,  168(a0)",
        "fsd fs8,  176(a0)",
        "fsd fs9,  184(a0)",
        "fsd fs10, 192(a0)",
        "fsd fs11, 200(a0)",
        "la t0, 2f",
        "sd t0, 208(a0)",
        "ld ra,  0(a1)",
        "ld sp,  8(a1)",
        "ld s0,  16(a1)",
        "ld s1,  24(a1)",
        "ld s2,  32(a1)",
        "ld s3,  40(a1)",
        "ld s4,  48(a1)",
        "ld s5,  56(a1)",
        "ld s6,  64(a1)",
        "ld s7,  72(a1)",
        "ld s8,  80(a1)",
        "ld s9,  88(a1)",
        "ld s10, 96(a1)",
        "ld s11, 104(a1)",
        "fld fs0,  112(a1)",
        "fld fs1,  120(a1)",
        "fld fs2,  128(a1)",
        "fld fs3,  136(a1)",
        "fld fs4,  144(a1)",
        "fld fs5,  152(a1)",
        "fld fs6,  160(a1)",
        "fld fs7,  168(a1)",
        "fld fs8,  176(a1)",
        "fld fs9,  184(a1)",
        "fld fs10, 192(a1)",
        "fld fs11, 200(a1)",
        "ld t0, 208(a1)",
        "jr t0",
        "2:",
        "ret",
    );
}

/// Saves `s390x` ELF `%r6..%r15` and `%f8..%f15` into `*from` and resumes `*to`.
///
/// # Arguments
/// * `from` - Non-null destination [`MachineContext`] receiving the caller's state (`%r2`).
/// * `to` - Non-null source [`MachineContext`] to resume (`%r3`).
///
/// # Safety
/// Caller must ensure `from` and `to` point to valid disjoint [`MachineContext`] instances backed
/// by live 16-byte-aligned stacks with `160`-byte register save areas.
#[cfg(target_arch = "s390x")]
#[unsafe(naked)]
pub unsafe extern "C" fn raw_switch_stacks(from: *mut MachineContext, to: *const MachineContext) {
    core::arch::naked_asm!(
        "stmg %r6, %r15, 0(%r2)",
        "std %f8,  80(%r2)",
        "std %f9,  88(%r2)",
        "std %f10, 96(%r2)",
        "std %f11, 104(%r2)",
        "std %f12, 112(%r2)",
        "std %f13, 120(%r2)",
        "std %f14, 128(%r2)",
        "std %f15, 136(%r2)",
        "larl %r1, 2f",
        "stg %r1, 144(%r2)",
        "ld %f8,  80(%r3)",
        "ld %f9,  88(%r3)",
        "ld %f10, 96(%r3)",
        "ld %f11, 104(%r3)",
        "ld %f12, 112(%r3)",
        "ld %f13, 120(%r3)",
        "ld %f14, 128(%r3)",
        "ld %f15, 136(%r3)",
        "lg %r1, 144(%r3)",
        "lmg %r6, %r15, 0(%r3)",
        "br %r1",
        "2:",
        "br %r14",
    );
}

/// Saves `ppc64le` `ELFv2` `r1`, `r2` (`TOC`), `r14..r31`, `f14..f31`, `lr`, and `cr` into `*from` and resumes `*to`.
///
/// # Arguments
/// * `from` - Non-null destination [`MachineContext`] receiving the caller's state (`r3`).
/// * `to` - Non-null source [`MachineContext`] to resume (`r4`).
///
/// # Safety
/// Caller must ensure `from` and `to` point to valid disjoint [`MachineContext`] instances backed
/// by live 16-byte-aligned `ELFv2` stacks.
#[cfg(target_arch = "powerpc64")]
#[unsafe(naked)]
pub unsafe extern "C" fn raw_switch_stacks(from: *mut MachineContext, to: *const MachineContext) {
    core::arch::naked_asm!(
        "std 1,   0(3)",
        "std 2,   8(3)",
        "std 14,  16(3)",
        "std 15,  24(3)",
        "std 16,  32(3)",
        "std 17,  40(3)",
        "std 18,  48(3)",
        "std 19,  56(3)",
        "std 20,  64(3)",
        "std 21,  72(3)",
        "std 22,  80(3)",
        "std 23,  88(3)",
        "std 24,  96(3)",
        "std 25,  104(3)",
        "std 26,  112(3)",
        "std 27,  120(3)",
        "std 28,  128(3)",
        "std 29,  136(3)",
        "std 30,  144(3)",
        "std 31,  152(3)",
        "stfd 14, 160(3)",
        "stfd 15, 168(3)",
        "stfd 16, 176(3)",
        "stfd 17, 184(3)",
        "stfd 18, 192(3)",
        "stfd 19, 200(3)",
        "stfd 20, 208(3)",
        "stfd 21, 216(3)",
        "stfd 22, 224(3)",
        "stfd 23, 232(3)",
        "stfd 24, 240(3)",
        "stfd 25, 248(3)",
        "stfd 26, 256(3)",
        "stfd 27, 264(3)",
        "stfd 28, 272(3)",
        "stfd 29, 280(3)",
        "stfd 30, 288(3)",
        "stfd 31, 296(3)",
        "mflr 0",
        "std 0,   304(3)",
        "mfcr 0",
        "std 0,   312(3)",
        "bcl 20, 31, 1f",
        "1:",
        "mflr 11",
        "addi 11, 11, (2f - 1b)",
        "std 11,  320(3)",
        "ld 2,    8(4)",
        "ld 14,   16(4)",
        "ld 15,   24(4)",
        "ld 16,   32(4)",
        "ld 17,   40(4)",
        "ld 18,   48(4)",
        "ld 19,   56(4)",
        "ld 20,   64(4)",
        "ld 21,   72(4)",
        "ld 22,   80(4)",
        "ld 23,   88(4)",
        "ld 24,   96(4)",
        "ld 25,   104(4)",
        "ld 26,   112(4)",
        "ld 27,   120(4)",
        "ld 28,   128(4)",
        "ld 29,   136(4)",
        "ld 30,   144(4)",
        "ld 31,   152(4)",
        "lfd 14,  160(4)",
        "lfd 15,  168(4)",
        "lfd 16,  176(4)",
        "lfd 17,  184(4)",
        "lfd 18,  192(4)",
        "lfd 19,  200(4)",
        "lfd 20,  208(4)",
        "lfd 21,  216(4)",
        "lfd 22,  224(4)",
        "lfd 23,  232(4)",
        "lfd 24,  240(4)",
        "lfd 25,  248(4)",
        "lfd 26,  256(4)",
        "lfd 27,  264(4)",
        "lfd 28,  272(4)",
        "lfd 29,  280(4)",
        "lfd 30,  288(4)",
        "lfd 31,  296(4)",
        "ld 0,    304(4)",
        "mtlr 0",
        "ld 0,    312(4)",
        "mtcrf 0x38, 0",
        "ld 12,   320(4)",
        "mtctr 12",
        "ld 1,    0(4)",
        "bctr",
        "2:",
        "blr",
    );
}

/// Naked `riscv64` (`LP64D` psABI) `try_call` helper (`16`-byte stack frame).
///
/// # Arguments
/// * `jmp_ctx` - Non-null writable [`MachineContext`] storing the unwind landing pad (`a0`).
/// * `body` - `extern "C"` function invoked with `arg` (`a1`).
/// * `arg` - Opaque word passed to `body` (`a2`).
/// * `out_payload` - Non-null writable `*mut u64` receiving the returned or raised payload word (`a3`).
///
/// # Returns
/// `0` on normal return, or `1` when [`arch_restore_context`] unwinds to `3:`.
///
/// # Safety
/// Caller must ensure `jmp_ctx` and `out_payload` remain valid and pinned until `body` returns or unwinds.
#[cfg(target_arch = "riscv64")]
#[unsafe(naked)]
unsafe extern "C" fn olang_rt_raw_riscv64_try_call(
    jmp_ctx: *mut MachineContext,
    body: extern "C" fn(usize) -> u64,
    arg: usize,
    out_payload: *mut u64,
) -> u64 {
    core::arch::naked_asm!(
        "addi sp, sp, -16",
        "sd a3, 0(sp)",
        "sd ra, 8(sp)",
        "sd ra,  0(a0)",
        "sd sp,  8(a0)",
        "sd s0,  16(a0)",
        "sd s1,  24(a0)",
        "sd s2,  32(a0)",
        "sd s3,  40(a0)",
        "sd s4,  48(a0)",
        "sd s5,  56(a0)",
        "sd s6,  64(a0)",
        "sd s7,  72(a0)",
        "sd s8,  80(a0)",
        "sd s9,  88(a0)",
        "sd s10, 96(a0)",
        "sd s11, 104(a0)",
        "fsd fs0,  112(a0)",
        "fsd fs1,  120(a0)",
        "fsd fs2,  128(a0)",
        "fsd fs3,  136(a0)",
        "fsd fs4,  144(a0)",
        "fsd fs5,  152(a0)",
        "fsd fs6,  160(a0)",
        "fsd fs7,  168(a0)",
        "fsd fs8,  176(a0)",
        "fsd fs9,  184(a0)",
        "fsd fs10, 192(a0)",
        "fsd fs11, 200(a0)",
        "la t0, 3f",
        "sd t0, 208(a0)",
        "mv s1, a0",
        "mv t0, a1",
        "mv a0, a2",
        "jalr ra, t0, 0",
        "ld t1, 0(sp)",
        "sd a0, 0(t1)",
        "li a0, 0",
        "ld s1, 24(s1)",
        "ld ra, 8(sp)",
        "addi sp, sp, 16",
        "ret",
        "3:",
        "ld t1, 0(sp)",
        "sd a1, 0(t1)",
        "ld ra, 8(sp)",
        "addi sp, sp, 16",
        "ret",
    );
}

/// Executes `body(arg)` on `riscv64` while recording an unwind landing pad in `*jmp_ctx`.
///
/// # Arguments
/// * `jmp_ctx` - Non-null writable [`MachineContext`] storing the unwind landing pad.
/// * `body` - `extern "C"` function invoked with `arg`.
/// * `arg` - Opaque word passed to `body`.
///
/// # Returns
/// [`ArchCatchOutcome::Returned`] or [`ArchCatchOutcome::Raised`].
///
/// # Safety
/// Caller must ensure `jmp_ctx` remains valid and pinned until `body` returns or unwinds.
#[cfg(target_arch = "riscv64")]
pub unsafe fn arch_try_call(
    jmp_ctx: *mut MachineContext,
    body: extern "C" fn(usize) -> u64,
    arg: usize,
) -> ArchCatchOutcome {
    let mut payload: u64 = 0;
    // SAFETY: Caller guarantees `jmp_ctx` remains valid until `body` returns or unwinds.
    let status = unsafe { olang_rt_raw_riscv64_try_call(jmp_ctx, body, arg, &raw mut payload) };
    if status == 0 {
        ArchCatchOutcome::Returned(payload)
    } else {
        ArchCatchOutcome::Raised(payload)
    }
}

/// Naked `s390x` ELF `try_call` helper (`176`-byte stack frame preserving the `160`-byte callee register save area).
///
/// # Arguments
/// * `jmp_ctx` - Non-null writable [`MachineContext`] storing the unwind landing pad (`%r2`).
/// * `body` - `extern "C"` function invoked with `arg` (`%r3`).
/// * `arg` - Opaque word passed to `body` (`%r4`).
/// * `out_payload` - Non-null writable `*mut u64` receiving the returned or raised payload word (`%r5`).
///
/// # Returns
/// `0` on normal return, or `1` when [`arch_restore_context`] unwinds to `3:`.
///
/// # Safety
/// Caller must ensure `jmp_ctx` and `out_payload` remain valid and pinned until `body` returns or unwinds.
#[cfg(target_arch = "s390x")]
#[unsafe(naked)]
unsafe extern "C" fn olang_rt_raw_s390x_try_call(
    jmp_ctx: *mut MachineContext,
    body: extern "C" fn(usize) -> u64,
    arg: usize,
    out_payload: *mut u64,
) -> u64 {
    core::arch::naked_asm!(
        "aghi %r15, -176",
        "stg %r5,  160(%r15)",
        "stg %r14, 168(%r15)",
        "stmg %r6, %r15, 0(%r2)",
        "std %f8,  80(%r2)",
        "std %f9,  88(%r2)",
        "std %f10, 96(%r2)",
        "std %f11, 104(%r2)",
        "std %f12, 112(%r2)",
        "std %f13, 120(%r2)",
        "std %f14, 128(%r2)",
        "std %f15, 136(%r2)",
        "larl %r1, 3f",
        "stg %r1, 144(%r2)",
        "lgr %r6, %r2",
        "lgr %r1, %r3",
        "lgr %r2, %r4",
        "basr %r14, %r1",
        "lg %r1, 160(%r15)",
        "stg %r2, 0(%r1)",
        "lghi %r2, 0",
        "lg %r6, 0(%r6)",
        "lg %r14, 168(%r15)",
        "aghi %r15, 176",
        "br %r14",
        "3:",
        "lg %r1, 160(%r15)",
        "stg %r3, 0(%r1)",
        "lg %r14, 168(%r15)",
        "aghi %r15, 176",
        "br %r14",
    );
}

/// Executes `body(arg)` on `s390x` while recording an unwind landing pad in `*jmp_ctx`.
///
/// # Arguments
/// * `jmp_ctx` - Non-null writable [`MachineContext`] storing the unwind landing pad.
/// * `body` - `extern "C"` function invoked with `arg`.
/// * `arg` - Opaque word passed to `body`.
///
/// # Returns
/// [`ArchCatchOutcome::Returned`] or [`ArchCatchOutcome::Raised`].
///
/// # Safety
/// Caller must ensure `jmp_ctx` remains valid and pinned until `body` returns or unwinds.
#[cfg(target_arch = "s390x")]
pub unsafe fn arch_try_call(
    jmp_ctx: *mut MachineContext,
    body: extern "C" fn(usize) -> u64,
    arg: usize,
) -> ArchCatchOutcome {
    let mut payload: u64 = 0;
    // SAFETY: Caller guarantees `jmp_ctx` remains valid until `body` returns or unwinds.
    let status = unsafe { olang_rt_raw_s390x_try_call(jmp_ctx, body, arg, &raw mut payload) };
    if status == 0 {
        ArchCatchOutcome::Returned(payload)
    } else {
        ArchCatchOutcome::Raised(payload)
    }
}

/// Naked `ppc64le` `ELFv2` `try_call` helper (`48`-byte stack frame preserving `r2` TOC at `24(1)`).
///
/// # Arguments
/// * `jmp_ctx` - Non-null writable [`MachineContext`] storing the unwind landing pad (`r3`).
/// * `body` - `extern "C"` function invoked with `arg` (`r4`).
/// * `arg` - Opaque word passed to `body` (`r5`).
/// * `out_payload` - Non-null writable `*mut u64` receiving the returned or raised payload word (`r6`).
///
/// # Returns
/// `0` on normal return, or `1` when [`arch_restore_context`] unwinds to `3:`.
///
/// # Safety
/// Caller must ensure `jmp_ctx` and `out_payload` remain valid and pinned until `body` returns or unwinds.
#[cfg(target_arch = "powerpc64")]
#[unsafe(naked)]
unsafe extern "C" fn olang_rt_raw_ppc64le_try_call(
    jmp_ctx: *mut MachineContext,
    body: extern "C" fn(usize) -> u64,
    arg: usize,
    out_payload: *mut u64,
) -> u64 {
    core::arch::naked_asm!(
        "mflr 0",
        "std 0, 16(1)",
        "stdu 1, -48(1)",
        "std 2, 24(1)",
        "std 6, 32(1)",
        "std 1,   0(3)",
        "std 2,   8(3)",
        "std 14,  16(3)",
        "std 15,  24(3)",
        "std 16,  32(3)",
        "std 17,  40(3)",
        "std 18,  48(3)",
        "std 19,  56(3)",
        "std 20,  64(3)",
        "std 21,  72(3)",
        "std 22,  80(3)",
        "std 23,  88(3)",
        "std 24,  96(3)",
        "std 25,  104(3)",
        "std 26,  112(3)",
        "std 27,  120(3)",
        "std 28,  128(3)",
        "std 29,  136(3)",
        "std 30,  144(3)",
        "std 31,  152(3)",
        "stfd 14, 160(3)",
        "stfd 15, 168(3)",
        "stfd 16, 176(3)",
        "stfd 17, 184(3)",
        "stfd 18, 192(3)",
        "stfd 19, 200(3)",
        "stfd 20, 208(3)",
        "stfd 21, 216(3)",
        "stfd 22, 224(3)",
        "stfd 23, 232(3)",
        "stfd 24, 240(3)",
        "stfd 25, 248(3)",
        "stfd 26, 256(3)",
        "stfd 27, 264(3)",
        "stfd 28, 272(3)",
        "stfd 29, 280(3)",
        "stfd 30, 288(3)",
        "stfd 31, 296(3)",
        "std 0,   304(3)",
        "mfcr 11",
        "std 11,  312(3)",
        "bcl 20, 31, 1f",
        "1:",
        "mflr 11",
        "addi 11, 11, (3f - 1b)",
        "std 11,  320(3)",
        "mr 14, 3",
        "mr 12, 4",
        "mr 3,  5",
        "mtctr 12",
        "bctrl",
        "ld 2,  24(1)",
        "ld 11, 32(1)",
        "std 3, 0(11)",
        "li 3,  0",
        "ld 14, 16(14)",
        "addi 1, 1, 48",
        "ld 0,  16(1)",
        "mtlr 0",
        "blr",
        "3:",
        "ld 11, 32(1)",
        "std 4, 0(11)",
        "addi 1, 1, 48",
        "ld 0,  16(1)",
        "mtlr 0",
        "blr",
    );
}

/// Executes `body(arg)` on `ppc64le` `ELFv2` while recording an unwind landing pad in `*jmp_ctx`.
///
/// # Arguments
/// * `jmp_ctx` - Non-null writable [`MachineContext`] storing the unwind landing pad.
/// * `body` - `extern "C"` function invoked with `arg`.
/// * `arg` - Opaque word passed to `body`.
///
/// # Returns
/// [`ArchCatchOutcome::Returned`] or [`ArchCatchOutcome::Raised`].
///
/// # Safety
/// Caller must ensure `jmp_ctx` remains valid and pinned until `body` returns or unwinds.
#[cfg(target_arch = "powerpc64")]
pub unsafe fn arch_try_call(
    jmp_ctx: *mut MachineContext,
    body: extern "C" fn(usize) -> u64,
    arg: usize,
) -> ArchCatchOutcome {
    let mut payload: u64 = 0;
    // SAFETY: Caller guarantees `jmp_ctx` remains valid until `body` returns or unwinds.
    let status = unsafe { olang_rt_raw_ppc64le_try_call(jmp_ctx, body, arg, &raw mut payload) };
    if status == 0 {
        ArchCatchOutcome::Returned(payload)
    } else {
        ArchCatchOutcome::Raised(payload)
    }
}

/// Saves the caller's `riscv64` (`LP64D`) callee-saved GPRs, FPRs, `sp`, and `ra` into `*jmp_ctx`.
///
/// # Arguments
/// * `jmp_ctx` - Non-null writable [`MachineContext`] (`a0`).
///
/// # Returns
/// `0` on initial entry, or `1` when [`arch_restore_context`] unwinds to this call site.
///
/// # Safety
/// Caller must pass a valid 16-byte-aligned `*mut MachineContext` that remains live until popped or unwound.
#[cfg(target_arch = "riscv64")]
#[cfg_attr(feature = "c-abi", unsafe(no_mangle))]
#[unsafe(naked)]
pub unsafe extern "C" fn olang_rt_arch_setjmp(jmp_ctx: *mut MachineContext) -> i64 {
    core::arch::naked_asm!(
        "sd ra,  0(a0)",
        "sd sp,  8(a0)",
        "sd s0,  16(a0)",
        "sd s1,  24(a0)",
        "sd s2,  32(a0)",
        "sd s3,  40(a0)",
        "sd s4,  48(a0)",
        "sd s5,  56(a0)",
        "sd s6,  64(a0)",
        "sd s7,  72(a0)",
        "sd s8,  80(a0)",
        "sd s9,  88(a0)",
        "sd s10, 96(a0)",
        "sd s11, 104(a0)",
        "fsd fs0,  112(a0)",
        "fsd fs1,  120(a0)",
        "fsd fs2,  128(a0)",
        "fsd fs3,  136(a0)",
        "fsd fs4,  144(a0)",
        "fsd fs5,  152(a0)",
        "fsd fs6,  160(a0)",
        "fsd fs7,  168(a0)",
        "fsd fs8,  176(a0)",
        "fsd fs9,  184(a0)",
        "fsd fs10, 192(a0)",
        "fsd fs11, 200(a0)",
        "sd ra,  208(a0)",
        "li a0, 0",
        "ret",
    );
}

/// Saves the caller's `s390x` callee-saved `%r6..%r15`, `%f8..%f15`, and return `%r14` into `*jmp_ctx`.
///
/// # Arguments
/// * `jmp_ctx` - Non-null writable [`MachineContext`] (`%r2`).
///
/// # Returns
/// `0` on initial entry, or `1` when [`arch_restore_context`] unwinds to this call site.
///
/// # Safety
/// Caller must pass a valid 16-byte-aligned `*mut MachineContext` that remains live until popped or unwound.
#[cfg(target_arch = "s390x")]
#[cfg_attr(feature = "c-abi", unsafe(no_mangle))]
#[unsafe(naked)]
pub unsafe extern "C" fn olang_rt_arch_setjmp(jmp_ctx: *mut MachineContext) -> i64 {
    core::arch::naked_asm!(
        "stmg %r6, %r15, 0(%r2)",
        "std %f8,  80(%r2)",
        "std %f9,  88(%r2)",
        "std %f10, 96(%r2)",
        "std %f11, 104(%r2)",
        "std %f12, 112(%r2)",
        "std %f13, 120(%r2)",
        "std %f14, 128(%r2)",
        "std %f15, 136(%r2)",
        "stg %r14, 144(%r2)",
        "lghi %r2, 0",
        "br %r14",
    );
}

/// Saves the caller's `ppc64le` `ELFv2` callee-saved GPRs, FPRs, `sp`, `toc`, `cr`, and `lr` into `*jmp_ctx`.
///
/// # Arguments
/// * `jmp_ctx` - Non-null writable [`MachineContext`] (`r3`).
///
/// # Returns
/// `0` on initial entry, or `1` when [`arch_restore_context`] unwinds to this call site.
///
/// # Safety
/// Caller must pass a valid 16-byte-aligned `*mut MachineContext` that remains live until popped or unwound.
#[cfg(target_arch = "powerpc64")]
#[cfg_attr(feature = "c-abi", unsafe(no_mangle))]
#[unsafe(naked)]
pub unsafe extern "C" fn olang_rt_arch_setjmp(jmp_ctx: *mut MachineContext) -> i64 {
    core::arch::naked_asm!(
        "mflr 0",
        "mfcr 11",
        "std 1,   0(3)",
        "std 2,   8(3)",
        "std 14,  16(3)",
        "std 15,  24(3)",
        "std 16,  32(3)",
        "std 17,  40(3)",
        "std 18,  48(3)",
        "std 19,  56(3)",
        "std 20,  64(3)",
        "std 21,  72(3)",
        "std 22,  80(3)",
        "std 23,  88(3)",
        "std 24,  96(3)",
        "std 25,  104(3)",
        "std 26,  112(3)",
        "std 27,  120(3)",
        "std 28,  128(3)",
        "std 29,  136(3)",
        "std 30,  144(3)",
        "std 31,  152(3)",
        "stfd 14, 160(3)",
        "stfd 15, 168(3)",
        "stfd 16, 176(3)",
        "stfd 17, 184(3)",
        "stfd 18, 192(3)",
        "stfd 19, 200(3)",
        "stfd 20, 208(3)",
        "stfd 21, 216(3)",
        "stfd 22, 224(3)",
        "stfd 23, 232(3)",
        "stfd 24, 240(3)",
        "stfd 25, 248(3)",
        "stfd 26, 256(3)",
        "stfd 27, 264(3)",
        "stfd 28, 272(3)",
        "stfd 29, 280(3)",
        "stfd 30, 288(3)",
        "stfd 31, 296(3)",
        "std 0,   304(3)",
        "std 11,  312(3)",
        "std 0,   320(3)",
        "li 3,    0",
        "blr",
    );
}

/// Unwinds non-locally on `riscv64` (`LP64D` psABI) to an active [`arch_try_call`] landing pad stored in `*jmp_ctx`.
///
/// # Arguments
/// * `jmp_ctx` - Active [`MachineContext`] initialized by an enclosing [`arch_try_call`].
/// * `raised_payload` - 64-bit exception `value` word delivered as [`ArchCatchOutcome::Raised`].
///
/// # Safety
/// Caller must ensure `jmp_ctx` was populated by a still-live enclosing [`arch_try_call`] frame.
#[cfg(target_arch = "riscv64")]
pub unsafe fn arch_restore_context(jmp_ctx: *const MachineContext, raised_payload: u64) -> ! {
    // SAFETY: Restores `riscv64` callee-saved registers + `sp` saved by `arch_try_call` and jumps to `3f`.
    unsafe {
        core::arch::asm!(
            "ld ra,  0(a0)",
            "ld sp,  8(a0)",
            "ld s0,  16(a0)",
            "ld s1,  24(a0)",
            "ld s2,  32(a0)",
            "ld s3,  40(a0)",
            "ld s4,  48(a0)",
            "ld s5,  56(a0)",
            "ld s6,  64(a0)",
            "ld s7,  72(a0)",
            "ld s8,  80(a0)",
            "ld s9,  88(a0)",
            "ld s10, 96(a0)",
            "ld s11, 104(a0)",
            "fld fs0,  112(a0)",
            "fld fs1,  120(a0)",
            "fld fs2,  128(a0)",
            "fld fs3,  136(a0)",
            "fld fs4,  144(a0)",
            "fld fs5,  152(a0)",
            "fld fs6,  160(a0)",
            "fld fs7,  168(a0)",
            "fld fs8,  176(a0)",
            "fld fs9,  184(a0)",
            "fld fs10, 192(a0)",
            "fld fs11, 200(a0)",
            "ld t0, 208(a0)",
            "li a0, 1",
            "jr t0",
            in("a0") jmp_ctx,
            in("a1") raised_payload,
            options(noreturn),
        );
    }
}

/// Unwinds non-locally on `s390x` ELF to an active [`arch_try_call`] landing pad stored in `*jmp_ctx`.
///
/// # Arguments
/// * `jmp_ctx` - Active [`MachineContext`] initialized by an enclosing [`arch_try_call`].
/// * `raised_payload` - 64-bit exception `value` word delivered as [`ArchCatchOutcome::Raised`].
///
/// # Safety
/// Caller must ensure `jmp_ctx` was populated by a still-live enclosing [`arch_try_call`] frame.
#[cfg(target_arch = "s390x")]
pub unsafe fn arch_restore_context(jmp_ctx: *const MachineContext, raised_payload: u64) -> ! {
    // SAFETY: Restores `s390x` `%f8..%f15` and `%r6..%r15` saved by `arch_try_call` and jumps to `3f`
    // with `%r2 = 1` and `%r3 = raised_payload`.
    unsafe {
        core::arch::asm!(
            "ld %f8,  80(%r2)",
            "ld %f9,  88(%r2)",
            "ld %f10, 96(%r2)",
            "ld %f11, 104(%r2)",
            "ld %f12, 112(%r2)",
            "ld %f13, 120(%r2)",
            "ld %f14, 128(%r2)",
            "ld %f15, 136(%r2)",
            "lg %r1, 144(%r2)",
            "lmg %r6, %r15, 0(%r2)",
            "lghi %r2, 1",
            "br %r1",
            in("r2") jmp_ctx,
            in("r3") raised_payload,
            options(noreturn),
        );
    }
}

/// Unwinds non-locally on `ppc64le` `ELFv2` to an active [`arch_try_call`] landing pad stored in `*jmp_ctx`.
///
/// # Arguments
/// * `jmp_ctx` - Active [`MachineContext`] initialized by an enclosing [`arch_try_call`].
/// * `raised_payload` - 64-bit exception `value` word delivered as [`ArchCatchOutcome::Raised`].
///
/// # Safety
/// Caller must ensure `jmp_ctx` was populated by a still-live enclosing [`arch_try_call`] frame.
#[cfg(target_arch = "powerpc64")]
pub unsafe fn arch_restore_context(jmp_ctx: *const MachineContext, raised_payload: u64) -> ! {
    // SAFETY: Restores `ppc64le` `r1`, `r2` TOC, `r14..r31`, `f14..f31`, `lr`, `cr`, and branches to `3f`
    // with `r3 = 1` and `r4 = raised_payload`.
    unsafe {
        core::arch::asm!(
            "ld 2,    8(3)",
            "ld 14,   16(3)",
            "ld 15,   24(3)",
            "ld 16,   32(3)",
            "ld 17,   40(3)",
            "ld 18,   48(3)",
            "ld 19,   56(3)",
            "ld 20,   64(3)",
            "ld 21,   72(3)",
            "ld 22,   80(3)",
            "ld 23,   88(3)",
            "ld 24,   96(3)",
            "ld 25,   104(3)",
            "ld 26,   112(3)",
            "ld 27,   120(3)",
            "ld 28,   128(3)",
            "ld 29,   136(3)",
            "ld 30,   144(3)",
            "ld 31,   152(3)",
            "lfd 14,  160(3)",
            "lfd 15,  168(3)",
            "lfd 16,  176(3)",
            "lfd 17,  184(3)",
            "lfd 18,  192(3)",
            "lfd 19,  200(3)",
            "lfd 20,  208(3)",
            "lfd 21,  216(3)",
            "lfd 22,  224(3)",
            "lfd 23,  232(3)",
            "lfd 24,  240(3)",
            "lfd 25,  248(3)",
            "lfd 26,  256(3)",
            "lfd 27,  264(3)",
            "lfd 28,  272(3)",
            "lfd 29,  280(3)",
            "lfd 30,  288(3)",
            "lfd 31,  296(3)",
            "ld 0,    304(3)",
            "mtlr 0",
            "ld 0,    312(3)",
            "mtcrf 0x38, 0",
            "ld 12,   320(3)",
            "mtctr 12",
            "ld 1,    0(3)",
            "li 3,    1",
            "bctr",
            in("r3") jmp_ctx,
            in("r4") raised_payload,
            options(noreturn),
        );
    }
}
