// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room OCaml 5.5 bytecode compiler, VM, REPL, and time-travel debugger.
//!
//! Implements `olangc` / `ocamlc`, `olangrun` / `ocamlrun`, `olang-repl` / `ocaml`, and
//! periodic-checkpoint time-travel `olang-debug` / `ocamldebug`.

/// Bytecode instruction set architecture, `OLANGBC\x01` + `SHA-256` binary codec, and verifier.
///
pub mod bytecode;
/// Unified CLI parser and driver for `olangc`/`ocamlc`, `olangrun`/`ocamlrun`, `olang-repl`/`ocaml`, and `olang-debug`/`ocamldebug`.
///
pub mod cli;
/// Fast single-pass typed AST to `OLANGBC\x01` bytecode compiler.
///
pub mod compiler;
/// Periodic-checkpoint + replay time-travel debugger supporting `step`, `next`, `finish`, `goto`, `backstep`, and `reverse_continue`.
///
pub mod debugger;
/// `Arc`-chunked persistent copy-on-write heap, mark-and-sweep GC, IEEE-754 numeric helpers, and structural comparison/hashing.
///
pub mod gc;
/// Stateful incremental OCaml 5.5 interactive toplevel session and `#` directive engine.
///
pub mod repl;
/// Process-cached 80-unit `stdlib.ocma` bytecode archive, `.mli` table, and `olang-rt` C primitive resolver.
///
pub mod stdlib_bc;
/// Runtime execution of extended 80-unit `Stdlib`, container, channel, `Marshal`, `Sys`, `Unix`, and `Domain` builtins.
///
pub(crate) mod stdlib_builtins;
/// Deterministic register/stack virtual machine with 80-unit `Stdlib`, classes/objects, GC, TCO, and deep/shallow algebraic effects.
///
pub mod vm;

pub use bytecode::{
    BYTECODE_SHEBANG, BcAssumption, BcConst, BcExport, BcFunction, BcPattern, BinaryOp,
    BytecodeArtifact, BytecodeUnit, Instr, OLANGBC_MAGIC, UnaryOp, verify_unit,
};
pub use cli::{
    BcArtifactStyle, BcBinAnnotMode, BcCliExecution, BcCommand, BcCompileOptions,
    BcCustomRuntimeMode, BcDebugInfoMode, BcInputSyntax, BcLinkAllMode, BcSourceInput,
    CompileLinkMode, DEFAULT_STDLIB_WHERE, OCAML_STD_VERSION_NUM, OLANG_BC_VERSION,
    execute_bc_command, execute_bc_command_with_tty, execute_bc_from_env_args,
    execute_bc_from_env_args_with_tty, run_interactive_debug_tty, run_interactive_repl_tty,
};
pub use compiler::{
    check_bc_implementation, check_bc_implementation_with_opens, check_bc_interface_with_opens,
    compile_source_to_unit, compile_source_to_unit_with_opens, compile_typed_module,
    compile_typed_slice,
};
pub use debugger::{
    Breakpoint, CHECKPOINT_INTERVAL, DEFAULT_MAX_HISTORY, DebugCommandOutcome, DebugLocation,
    DebugStopReason, TimeTravelDebugger,
};
pub use gc::{
    COW_HEAP_CHUNK_LEN, CowHeap, DEFAULT_GC_THRESHOLD, ExtCtorId, FIRST_GENERATIVE_EXT_CTOR_ID,
    GcControl, GcCycleKind, GcStats, HeapSlot, lossless_i64_to_f64, phys_equal_values,
    seeded_structural_hash, structural_compare, truncate_f64_to_i32, truncate_f64_to_i64,
};
pub use repl::{
    DEFAULT_REPL_PRINT_DEPTH, DEFAULT_REPL_PRINT_LENGTH, ReplOutcome, ReplSession,
    has_toplevel_phrase_terminator, read_interactive_phrase, split_toplevel_phrases,
};
pub use stdlib_bc::{
    STDLIB_80_UNITS, cached_bc_stdlib_sema_env, cached_stdlib_ocma_units, encode_stdlib_ocma_bytes,
    load_verified_stdlib_ocma_units, resolve_standard_c_primitive,
};
pub use vm::{
    BigarrayCell, DEFAULT_VM_FUEL, HeapCell, HeapId, ReplGlobalMirrorMode, ShallowFiberState, Vm,
    VmFfiCallback, VmInChannel, VmIoConfig, VmOutChannel, VmState, VmStatus, VmStepFuel, VmValue,
};
