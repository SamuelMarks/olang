// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Consolidated `olang-bc` integration, performance, time-travel debugger, REPL, and branch coverage suite.
// SPEC: specs/10-artifacts-build-and-platform-tools.md#10-separate-compilation-artifacts-build-system-cli-piedwarf-platform-tooling

use std::path::{Path, PathBuf};

use olang_bc::{
    BcConst, BcFunction, BcPattern, Breakpoint, BytecodeUnit, Instr, TimeTravelDebugger, Vm,
    VmValue, compile_source_to_unit,
};
use olang_error::{OlangError, OlangResult};
use olang_ports::fs::{FileStatMetadata, FsPort};
use olang_sema::SemaConfig;

/// Core `OLANGBC\x01` + `SHA-256` codec, verifier, sub-5ms compiler, deep effects, debugger, REPL, and CLI binaries.
#[path = "suite/bc_core_vm_and_codec.rs"]
mod bc_core_vm_and_codec;
/// Comprehensive `Printf`, `.mli` coercion, value formatting, REPL/CLI edges, and synthetic stack/call guards.
#[path = "suite/bc_repl_and_value_edges.rs"]
mod bc_repl_and_value_edges;
/// Synthetic AST lowering, `Bytes`/`Lazy` pattern guards, builtin arity/type errors, and continuation fault units.
#[path = "suite/bc_synthetic_fault_guards.rs"]
mod bc_synthetic_fault_guards;
/// Phase 4B CLI flags, warnings, OOP compiler lowering, stdlib C primitive table, and numeric/I/O builtins.
#[path = "suite/p4b_cli_compiler_builtins.rs"]
mod p4b_cli_compiler_builtins;
/// `ocamlc` CLI personas/flags, interactive TTY REPL directives, and 10k-step periodic-checkpoint time-travel debugger.
#[path = "suite/p4b_cli_repl_and_debugger_coverage.rs"]
mod p4b_cli_repl_and_debugger_coverage;
/// Phase 4B GC root scanning, debugger stepping/conditions, REPL printers/directives, and shadowed builtins.
#[path = "suite/p4b_gc_roots_and_repl_splitter.rs"]
mod p4b_gc_roots_and_repl_splitter;
/// Phase 4B VM APIs, structural comparison/hashing, synthetic opcodes, `Effect.Shallow`, and `Atomic.Loc`.
#[path = "suite/p4b_vm_effects_and_atomics.rs"]
mod p4b_vm_effects_and_atomics;
/// Unbounded fuel TCO, COW heap GC & weak arrays, IEEE-754 numerics, classes/objects, `Effect.Shallow`, and verifier.
#[path = "suite/p4b_vm_oop_and_verifier_coverage.rs"]
mod p4b_vm_oop_and_verifier_coverage;

/// Non-panicking test assertion helper returning [`OlangResult`].
///
/// # Arguments
/// * `cond` - Condition expected to be `true`.
/// * `msg` - Failure explanation.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "phase4b_branch_test",
            message: msg.to_owned(),
        })
    }
}

/// Clears all active breakpoints from `dbg`.
///
/// # Arguments
/// * `dbg` - Target [`TimeTravelDebugger`].
fn clear_dbg_bps(dbg: &mut TimeTravelDebugger) {
    let active: Vec<Breakpoint> = dbg.breakpoints().iter().cloned().collect();
    for bp in active {
        let _ = dbg.remove_breakpoint(&bp);
    }
}

/// Evaluates an OCaml 5.5 program snippet in a fresh [`Vm`] and returns `(value, stdout, stderr)`.
///
/// # Arguments
/// * `src` - OCaml 5.5 source string.
///
/// # Returns
/// Tuple `(final_val, stdout, stderr)`.
///
/// # Errors
/// Returns [`OlangError`] on compile or runtime failure.
fn run_snippet(src: &str) -> OlangResult<(VmValue, String, String)> {
    let unit = compile_source_to_unit(Path::new("snippet.ml"), src, &SemaConfig::default(), None)?;
    let mut vm = Vm::new()?;
    let val = vm.eval_unit(unit)?;
    Ok((val, vm.stdout().to_owned(), vm.stderr().to_owned()))
}

/// Failing [`FsPort`] double for exercising error branches on file read/write/list/remove.
#[derive(Debug)]
struct FailingFsDouble {
    /// Whether `list_files_recursive` returns a synthetic unreadable file path instead of failing.
    list_unreadable: bool,
}

impl FsPort for FailingFsDouble {
    fn read_to_string(&self, _path: &Path) -> OlangResult<String> {
        Err(OlangError::CliUsage {
            tool: "fs",
            message: String::from("fail"),
        })
    }

    fn read_bytes(&self, _path: &Path) -> OlangResult<Vec<u8>> {
        Err(OlangError::CliUsage {
            tool: "fs",
            message: String::from("simulated read failure"),
        })
    }

    fn write_bytes(&self, _path: &Path, _bytes: &[u8]) -> OlangResult<()> {
        Err(OlangError::CliUsage {
            tool: "fs",
            message: String::from("simulated write failure"),
        })
    }

    fn exists(&self, path: &Path) -> bool {
        path == Path::new("dir_only")
    }

    fn create_dir_all(&self, _dir: &Path) -> OlangResult<()> {
        Err(OlangError::CliUsage {
            tool: "fs",
            message: String::from("fail"),
        })
    }

    fn remove_file(&self, _path: &Path) -> OlangResult<()> {
        Err(OlangError::CliUsage {
            tool: "fs",
            message: String::from("simulated remove failure"),
        })
    }

    fn remove_dir_all(&self, _dir: &Path) -> OlangResult<()> {
        Err(OlangError::CliUsage {
            tool: "fs",
            message: String::from("fail"),
        })
    }

    fn list_files_recursive(&self, _dir: &Path) -> OlangResult<Vec<PathBuf>> {
        if self.list_unreadable {
            Ok(vec![PathBuf::from("unreadable_ghost.bin")])
        } else {
            Err(OlangError::CliUsage {
                tool: "fs",
                message: String::from("simulated list failure"),
            })
        }
    }

    fn set_executable(&self, _path: &Path) -> OlangResult<()> {
        Err(OlangError::CliUsage {
            tool: "fs",
            message: String::from("fail"),
        })
    }

    fn is_executable(&self, _path: &Path) -> bool {
        false
    }

    fn file_stat(&self, _path: &Path) -> OlangResult<FileStatMetadata> {
        Err(OlangError::CliUsage {
            tool: "fs",
            message: String::from("fail"),
        })
    }
}

/// Non-panicking test assertion helper returning [`OlangResult`].
///
/// # Arguments
/// * `cond` - Condition expected to be `true`.
/// * `msg` - Diagnostic failure message.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
fn ensure(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "phase4b_test",
            message: msg.to_owned(),
        })
    }
}

/// Compiles and runs an OCaml 5.5 source snippet in a fresh default [`Vm`] (`VmStepFuel::Unbounded`).
///
/// # Arguments
/// * `src` - UTF-8 OCaml 5.5 source code.
///
/// # Returns
/// Tuple `(final_value, stdout, stderr, vm)`.
///
/// # Errors
/// Returns [`OlangError`] on compilation or runtime failure.
fn eval_ocaml(src: &str) -> OlangResult<(VmValue, String, String, Vm)> {
    let unit = compile_source_to_unit(Path::new("p4b.ml"), src, &SemaConfig::default(), None)?;
    let mut vm = Vm::new()?;
    let val = vm.eval_unit(unit)?;
    let out = vm.stdout().to_owned();
    let err = vm.stderr().to_owned();
    Ok((val, out, err, vm))
}

/// Helper building a single-function synthetic [`BytecodeUnit`].
///
/// # Arguments
/// * `consts` - Constant pool.
/// * `pats` - Pattern pool.
/// * `code` - Instruction list.
///
/// # Returns
/// [`BytecodeUnit`].
fn make_syn_unit(consts: Vec<BcConst>, pats: Vec<BcPattern>, code: Vec<Instr>) -> BytecodeUnit {
    BytecodeUnit {
        unit_name: String::from("V"),
        source_file: String::from("v.ml"),
        canonical_signature: String::new(),
        assumptions: Vec::new(),
        exports: Vec::new(),
        constants: consts,
        functions: vec![BcFunction {
            name: String::from("__init"),
            arity: 0,
            local_names: Vec::new(),
            patterns: pats,
            line_table: vec![1; code.len()],
            code,
        }],
    }
}
