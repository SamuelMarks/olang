<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->
# 06 — OCaml 5 Algebraic Effect Handlers & Fibers

## Effect Declarations and Performing Effects

1. `'a Effect.t` is an extensible GADT (`type _ Effect.t += Op : payload -> res Effect.t`) where each extension constructor has generative runtime identity.
2. `Effect.perform (op : 'a Effect.t) : 'a` suspends the current fiber up to the nearest enclosing effect handler stack and transfers `(op, k)` to the handler's `effc` clause.
3. If no enclosing handler matches `op` before reaching the domain's root stack, `Effect.Unhandled` is raised at the `Effect.perform` site.

## Deep and Shallow Handlers

1. `Effect.Deep.match_with f x { retc; exnc; effc }` allocates a fresh child fiber stack, runs `f x` on that fiber, applies `retc` on normal return, `exnc` on uncaught exception, and `effc` when an effect is performed.
2. Deep continuations `('a, 'b) Effect.Deep.continuation` automatically keep the same handler installed around the resumed fiber upon `Effect.Deep.continue k v`.
3. `Effect.Deep.try_with f x { effc }` specializes `match_with` with `retc = Fun.id` and `exnc = raise`.
4. `Effect.Shallow.fiber f` allocates a suspended fiber without running it; `Effect.Shallow.continue_with k v handler` resumes `k` for a single step until the next performed effect or return, requiring an explicit handler on every resumption.
5. Returning `None` from `effc` forwards (reperforms) the effect to the parent fiber while keeping the current fiber chained onto the captured continuation stack.

## One-Shot Linearity and Discontinue

1. OCaml 5 continuations are strictly **one-shot** (affinely linear: resumable at most once).
2. Calling `continue`, `continue_with`, `discontinue`, or `discontinue_with_backtrace` a second time on an already-consumed continuation atomically detects consumption and raises `Effect.Continuation_already_resumed`.
3. `discontinue k exn` resumes the suspended fiber solely to raise `exn` at the suspended `Effect.perform` point, executing any `try ... with` and `Fun.protect ~finally` handlers active inside that fiber stack.

## Fiber Stack Growth and GC Scanning

1. Fiber stacks start small and dynamically grow on stack-overflow checks, preserving frame links to parent fibers.
2. Minor and major garbage collection trace all live OCaml values across the active fiber stack, parent handler stacks, and any reachable unresumed continuation fibers; unreferenced suspended fibers may be collected without resumption.

## Deep Effect Pattern Matching Syntax

1. `match expr with | v -> e_val | exception ex -> e_exn | effect op_pat, k_pat -> e_eff` provides first-class deep effect handling syntax elaborating directly to `Effect.Deep.match_with` (OCaml 5.3+).
2. `try expr with | ex -> e_exn | effect op_pat, k_pat -> e_eff` provides value-passthrough deep effect handling syntax elaborating to `Effect.Deep.match_with` with identity `retc = Fun.id`, exception-clause dispatching/re-raising `exnc`, and forwarding `effc` (OCaml 5.3+).
3. In each `effect op_pat, k_pat -> e_eff` arm, `op_pat` is typed against `'a Effect.t`, `k_pat` is typed against `('a, 'res) Effect.Deep.continuation`, and `e_eff` is typed against the overall `match` or `try` result type `'res`.
4. Effects performed inside `expr` that do not match any `effect` arm in the handler return `None` from the synthesized `effc` dispatcher, automatically forwarding (reperforming) the effect to the enclosing parent fiber.

## Windows TEB Fiber Stack Switching and SEH Unwind

1. On 64-bit Windows (`x86_64-pc-windows-msvc`), fiber context switching MUST save and restore all eight non-volatile general-purpose registers (`rbx`, `rbp`, `rdi`, `rsi`, `r12`..`r15`), `rsp`, resumption `rip`, and all ten 128-bit non-volatile SIMD registers (`xmm6`..`xmm15`), while reserving 32 bytes of 16-byte-aligned caller shadow space and passing the first integer/pointer argument in `rcx`.
2. On Windows ARM64 (`aarch64-pc-windows-msvc`), fiber context switching MUST save and restore `x19`..`x30`, `d8`..`d15`, `sp`, and resumption `pc`, while leaving `x18` untouched as the reserved Windows Thread Environment Block (`TEB`) register.
3. Every fiber stack switch on Windows MUST atomically save and update the current thread's `NT_TIB` / `TEB` stack-extent fields (`StackBase` at offset `0x08`, `StackLimit` at offset `0x10`, and `DeallocationStack` at offset `0x1478`) before modifying the hardware stack pointer so `__chkstk` stack-probe helpers, Win32 system calls, and `ntdll` structured exception unwinding validate stack addresses inside the active fiber stack.

## WebAssembly Continuation Fibers and Native Exception Unwinding

1. On WebAssembly targets (`wasm32-*` and `wasm64-*`), non-local OCaml exception unwinding (`try ... with`, `caml_raise*`, and `caml_callback*_exn`) MUST restore the linear-memory shadow stack pointer (`__stack_pointer`), `CamlDomainState::exn_handler`, and `CamlDomainState::local_roots` deterministically, executing with zero non-throwing overhead under native WebAssembly Exception Handling (`try_table` / `throw` over a single `(param i64)` tag) or via explicit unwind-state restoration when targeting baseline MVP engines.
2. Local one-shot tail-resumptive algebraic effect handlers (`match ... with effect` and local `Effect.Deep.match_with`) fuse into intra-procedural SSA control-flow jumps with zero fiber allocations and zero stack-switching instrumentation.
3. Non-local captured one-shot continuations (`Effect.Deep` and `Effect.Shallow`) on WebAssembly isolate each child fiber's linear-memory shadow stack, `local_roots` chain, `exn_handler`, and saved virtual call-frame state inside a pooled linear-memory fiber segment (`Asyncify` unwind/rewind buffer or `WasmFX` typed continuation handle), ensuring minor and major GC trace all live roots across active, parent, and suspended continuations while enforcing one-shot linearity (`Effect.Continuation_already_resumed`).

## Dynamic 2 KiB Fiber Segments Cross-Domain Migration and Hardware Stack Overflow

1. Newly created effect fibers begin with lightweight `2 KiB` (`256`-word) pooled stack segments respecting `Gc.set { stack_limit }`, switching C FFI calls (`oml.c_call_gc`) onto the domain's dedicated OS C stack (`CamlDomainState::c_stack`) and dynamically chaining or relocating exact StackMap/DWARF-described stack frames on prologue stack-limit checks without conservative integer-range scanning.
2. Inner reperformed continuations (`%reperform` / `effc` returning `None`) are linked into an explicit `FiberParentChain` owned by the outer continuation handle rather than pinned to the originating domain's thread-local fiber table, guaranteeing that unresumed continuation chains and all enclosed GC roots are reclaimed completely during Major GC and that resuming a continuation on a different domain transfers every chained segment and reloads the active `*mut CamlDomainState` from the target domain's TLS before accessing `young_ptr` or `exn_handler`.
3. Every native CPU architecture (`x86_64`, `aarch64`, `riscv64`, `s390x`, and `ppc64le`) records exact callee-saved register root locations (`SavedCsrSlot`) across suspended `MachineContext` frames so minor GC promotion and evacuating `Gc.compact` trace and relocate heap pointers held purely in suspended fiber registers.
4. Hardware stack exhaustion on OS thread stacks or fiber guard pages recovers deterministically as a catchable OCaml `Stack_overflow` exception via per-thread `sigaltstack` + `SA_ONSTACK | SA_SIGINFO` fault classification on POSIX hosts and `AddVectoredExceptionHandler` (`EXCEPTION_STACK_OVERFLOW`) + `_resetstkoflw()` on Windows MSVC hosts.
