// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room OCaml 5.5 fast bytecode compiler (`olangc`), portable VM (`olangrun`),
//! interactive toplevel (`olang-repl`), and checkpoint time-travel debugger (`olang-debug`).

/// Bytecode instruction set architecture, `OLANGBC\x01` + `SHA-256` binary codec, and verifier.
pub mod bytecode;
/// Unified CLI parser and driver for `olangc`, `olangrun`, `olang-repl`, and `olang-debug`.
pub mod cli;
/// Fast single-pass typed AST to `OLANGBC\x01` bytecode compiler.
pub mod compiler;
/// Checkpoint-backed time-travel debugger supporting `step`, `backstep`, and `reverse_continue`.
pub mod debugger;
/// Stateful incremental OCaml 5.5 interactive toplevel session and `#` directive engine.
pub mod repl;
/// Deterministic register/stack virtual machine with `Stdlib`, `Printf`, and deep algebraic effects.
pub mod vm;

pub use bytecode::{
    BYTECODE_SHEBANG, BcAssumption, BcConst, BcExport, BcFunction, BcPattern, BinaryOp,
    BytecodeArtifact, BytecodeUnit, Instr, OLANGBC_MAGIC, UnaryOp, verify_unit,
};
pub use cli::{
    BcCliExecution, BcCommand, CompileLinkMode, OLANG_BC_VERSION, execute_bc_command,
    execute_bc_from_env_args,
};
pub use compiler::{
    check_bc_implementation, compile_source_to_unit, compile_typed_module, compile_typed_slice,
};
pub use debugger::{
    Breakpoint, DEFAULT_MAX_HISTORY, DebugCommandOutcome, DebugLocation, DebugStopReason,
    TimeTravelDebugger,
};
pub use repl::{ReplOutcome, ReplSession, split_toplevel_phrases};
pub use vm::{DEFAULT_VM_FUEL, HeapCell, HeapId, Vm, VmState, VmStatus, VmValue};
