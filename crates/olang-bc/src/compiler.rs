// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Fast single-pass OCaml 5.5 typed AST to `OLANGBC\x01` bytecode compiler (`olangc`).
//!
//! Lowers [`olang_sema::TypedModule`] units (expressions, `let` / `let rec`, curried closures,
//! ADTs, records, tuples, arrays, pattern matching, `ref` mutation, exceptions, deep algebraic
//! effects, modules, and functors) into verified [`BytecodeUnit`] artifacts in sub-millisecond time.

use std::collections::BTreeMap;
use std::path::Path;

use olang_error::OlangResult;
use olang_ports::fs::FsPort;
use olang_sema::{
    SemaConfig, TypedModule,
    checker::TypeChecker,
    cmi::{format_sig_body_canonical, load_include_ocmi_dirs, module_name_from_path},
    modules::{check_sig_items, check_sig_subsumption, check_struct_items},
    resolve::{LexicalEnv, SymbolTable, bootstrap_prelude, value_name_key},
    types::{PrimTy, SemSig, Ty, TypeArena},
};
use olang_syntax::{
    ast::{
        AstArena, BoolLit, CallArg, ClassField, Constant, ConstructorHead, DirectionFlag, Expr,
        FuncParam, FunctionExpr, LetBinding, LocalDeclItem, MatchArm, MatchRhs, ModExpr, ModPath,
        ModuleBinding, ParamLabel, Pattern, QualIdent, RecFlag, RecModuleBinding, StructItem,
        ValueName,
    },
    parser::{parse_implementation_with_source_map, parse_interface_with_source_map},
    source_map::SourceMap,
};
use olang_types::{
    compiler::{ExprId, ModExprId, PatId, StructItemId, UpperIdent},
    span::{ByteOffset, SourceSpan},
};

use crate::bytecode::{
    BcConst, BcExport, BcFunction, BcPattern, BinaryOp, BytecodeUnit, Instr, UnaryOp, bc_err,
    verify_unit,
};

/// Erased runtime parameter representation (after compile-time `(type a)` removal).
enum RuntimeParam<'a> {
    /// Value parameter (`x`, `~lbl:p`, `?(opt = def)`).
    Val {
        /// Positional, labeled, or optional marker.
        label: &'a ParamLabel,
        /// Optional default value expression.
        default: Option<ExprId>,
        /// Parameter binding pattern.
        pat: PatId,
    },
    /// First-class module parameter `(module M : S)`.
    Module(Option<&'a UpperIdent>),
}

/// Outcome of matching one formal parameter during call-site argument reordering.
enum ArgStepOutcome {
    /// One runtime argument was emitted, advancing to the optional remaining codomain type.
    Emitted(Option<olang_sema::types::TypeId>),
    /// Partial application paused before an unconsumed optional parameter.
    Paused,
}
/// Storage representation of a lexically bound local or captured variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VarFlavor {
    /// Direct value stored in a local or capture slot.
    Direct,
    /// Recursive mutable `{ contents = v }` heap record cell stored in a local or capture slot.
    RecCell,
}

/// Origin of a captured upvalue in an immediately enclosing [`FnBuilder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CaptureOrigin {
    /// Captures local slot `0` of the parent [`FnBuilder`].
    ParentLocal(u16),
    /// Re-captures upvalue index `0` of the parent [`FnBuilder`].
    ParentCapture(u16),
}

/// Per-function compilation state on the active function nesting stack.
struct FnBuilder {
    /// Human-readable function name.
    name: String,
    /// Positional parameter count.
    arity: u16,
    /// Emitted bytecode sequence.
    code: Vec<Instr>,
    /// 1-based source line per emitted instruction.
    line_table: Vec<u32>,
    /// Compiled pattern table for [`Instr::TryMatch`].
    patterns: Vec<BcPattern>,
    /// Next available local variable slot index.
    next_local: u16,
    /// Nested lexical scopes mapping `ident -> (slot, flavor)`.
    scopes: Vec<BTreeMap<String, (u16, VarFlavor)>>,
    /// Ordered upvalues `(ident, origin, flavor)` captured from enclosing functions.
    captures: Vec<(String, CaptureOrigin, VarFlavor)>,
    /// Debug variable table `(slot, ident)`.
    local_names: Vec<(u16, String)>,
    /// Active 1-based source line stamped onto emitted instructions.
    current_line: u32,
}

impl FnBuilder {
    /// Creates a fresh [`FnBuilder`] with one root lexical scope.
    ///
    /// # Arguments
    /// * `name` - Function label.
    /// * `arity` - Parameter count.
    /// * `line` - Initial 1-based source line.
    ///
    /// # Returns
    /// Initialized [`FnBuilder`].
    fn new(name: impl Into<String>, arity: u16, line: u32) -> Self {
        Self {
            name: name.into(),
            arity,
            code: Vec::new(),
            line_table: Vec::new(),
            patterns: Vec::new(),
            next_local: 0,
            scopes: vec![BTreeMap::new()],
            captures: Vec::new(),
            local_names: Vec::new(),
            current_line: line.max(1),
        }
    }

    /// Allocates a fresh local slot and optionally associates a debug variable name.
    ///
    /// # Arguments
    /// * `debug_name` - Optional OCaml variable identifier for live debugger inspection.
    ///
    /// # Returns
    /// Allocated local slot index.
    fn alloc_local(&mut self, debug_name: Option<&str>) -> u16 {
        let slot = self.next_local;
        self.next_local = self.next_local.saturating_add(1);
        if let Some(name) = debug_name {
            self.local_names.push((slot, name.to_owned()));
        }
        slot
    }

    /// Binds `name` in the innermost active lexical scope.
    ///
    /// # Arguments
    /// * `name` - Variable identifier.
    /// * `slot` - Local slot index.
    /// * `flavor` - [`VarFlavor`] (`Direct` vs `RecCell`).
    fn bind_in_scope(&mut self, name: String, slot: u16, flavor: VarFlavor) {
        let _ = self
            .scopes
            .last_mut()
            .map(|top| top.insert(name, (slot, flavor)));
    }

    /// Looks up `name` across all active lexical scopes of this function from innermost to outermost.
    ///
    /// # Arguments
    /// * `name` - Identifier to look up.
    ///
    /// # Returns
    /// `Some((slot, flavor))` if locally bound in this function, else `None`.
    fn lookup_local(&self, name: &str) -> Option<(u16, VarFlavor)> {
        self.scopes
            .iter()
            .rev()
            .find_map(|scope| scope.get(name).copied())
    }

    /// Appends `instr` stamped with `self.current_line` and returns its PC index.
    ///
    /// # Arguments
    /// * `instr` - [`Instr`] to append.
    ///
    /// # Returns
    /// Zero-based PC index of the emitted instruction.
    fn emit(&mut self, instr: Instr) -> u32 {
        let pc = u32::try_from(self.code.len()).unwrap_or(u32::MAX);
        self.code.push(instr);
        self.line_table.push(self.current_line);
        pc
    }

    /// Returns the next instruction PC (`code.len()`).
    ///
    /// # Returns
    /// Next PC as `u32`.
    fn next_pc(&self) -> u32 {
        u32::try_from(self.code.len()).unwrap_or(u32::MAX)
    }

    /// Backpatches a jump/trap placeholder instruction at `patch_pc` with `target_pc`.
    ///
    /// # Arguments
    /// * `patch_pc` - Previously emitted placeholder instruction PC.
    /// * `target_pc` - Resolved branch target PC.
    fn patch_jump(&mut self, patch_pc: u32, target_pc: u32) {
        let idx = usize::try_from(patch_pc).unwrap_or(usize::MAX);
        let _ = self.code.get_mut(idx).map(|slot| {
            if let Instr::TryMatch { pat_idx, .. } = *slot {
                *slot = Instr::TryMatch {
                    pat_idx,
                    fail_pc: target_pc,
                };
            } else if matches!(*slot, Instr::Jump(_)) {
                *slot = Instr::Jump(target_pc);
            } else if matches!(*slot, Instr::PushTrap(_)) {
                *slot = Instr::PushTrap(target_pc);
            } else {
                *slot = Instr::JumpIfFalse(target_pc);
            }
        });
    }

    /// Finalizes this [`FnBuilder`] into a [`BcFunction`].
    ///
    /// # Returns
    /// Completed [`BcFunction`].
    fn finish(self) -> BcFunction {
        BcFunction {
            name: self.name,
            arity: self.arity,
            code: self.code,
            line_table: self.line_table,
            patterns: self.patterns,
            local_names: self.local_names,
        }
    }
}

/// Extended `Stdlib` `.mli` declarations (`Printf`, `Option`, `Result`, `Char`, `Bytes`, `Effect` exns, I/O)
/// registered into `olang-bc`'s semantic environment so standalone bytecode units and REPL phrases
/// typecheck out of the box without requiring external `-I stdlib` flags.
const BC_STDLIB_EXTRA_MLI: &str = r"
val print_string : string -> unit
val print_float : float -> unit
val print_char : char -> unit
val print_newline : unit -> unit
val prerr_string : string -> unit
val prerr_endline : string -> unit
val int_of_string : string -> int
val int_of_string_opt : string -> int option
val string_of_float : float -> string
val string_of_bool : bool -> string
val int_of_char : char -> int
val char_of_int : int -> char
val float_of_int : int -> float
val int_of_float : float -> int
val succ : int -> int
val pred : int -> int
val abs : int -> int
val min : 'a -> 'a -> 'a
val max : 'a -> 'a -> 'a
val invalid_arg : string -> 'a

module Array : sig
  val length : 'a array -> int
  val make : int -> 'a -> 'a array
  val get : 'a array -> int -> 'a
  val set : 'a array -> int -> 'a -> unit
end

module Lazy : sig
  val force : 'a lazy_t -> 'a
end

module Printf : sig
  type ('a, 'b, 'c, 'd, 'e, 'f) format6 =
    (('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list) * string
  type ('a, 'b, 'c, 'd) format4 = ('a, 'b, 'c, 'c, 'c, 'd) format6
  type ('a, 'b, 'c) format = ('a, 'b, 'c, 'c) format4
  val sprintf : ('a, unit, string) format -> 'a
  val printf : ('a, unit, unit) format -> 'a
  val eprintf : ('a, unit, unit) format -> 'a
end

module Format : sig
  val sprintf : ('a, unit, string) Printf.format -> 'a
  val printf : ('a, unit, unit) Printf.format -> 'a
  val eprintf : ('a, unit, unit) Printf.format -> 'a
end

module Option : sig
  val is_none : 'a option -> bool
  val is_some : 'a option -> bool
  val value : 'a option -> default:'a -> 'a
  val get : 'a option -> 'a
  val map : ('a -> 'b) -> 'a option -> 'b option
  val bind : 'a option -> ('a -> 'b option) -> 'b option
end

module Result : sig
  val is_ok : ('a, 'e) result -> bool
  val is_error : ('a, 'e) result -> bool
  val map : ('a -> 'b) -> ('a, 'e) result -> ('b, 'e) result
  val bind : ('a, 'e) result -> ('a -> ('b, 'e) result) -> ('b, 'e) result
end

module Char : sig
  val code : char -> int
  val chr : int -> char
end

module Bytes : sig
  val create : int -> bytes
  val length : bytes -> int
  val get : bytes -> int -> char
  val set : bytes -> int -> char -> unit
  val to_string : bytes -> string
  val of_string : string -> bytes
end

module String : sig
  val length : string -> int
  val get : string -> int -> char
  val sub : string -> int -> int -> string
  val make : int -> char -> string
  val concat : string -> string list -> string
  val trim : string -> string
  val uppercase_ascii : string -> string
  val lowercase_ascii : string -> string
  val equal : string -> string -> bool
  val compare : string -> string -> int
end

module List : sig
  val length : 'a list -> int
  val hd : 'a list -> 'a
  val tl : 'a list -> 'a list
  val rev_append : 'a list -> 'a list -> 'a list
  val rev : 'a list -> 'a list
  val append : 'a list -> 'a list -> 'a list
  val map : ('a -> 'b) -> 'a list -> 'b list
  val mapi : (int -> 'a -> 'b) -> 'a list -> 'b list
  val iter : ('a -> unit) -> 'a list -> unit
  val fold_left : ('acc -> 'a -> 'acc) -> 'acc -> 'a list -> 'acc
  val fold_right : ('a -> 'acc -> 'acc) -> 'a list -> 'acc -> 'acc
  val filter : ('a -> bool) -> 'a list -> 'a list
  val filter_map : ('a -> 'b option) -> 'a list -> 'b list
  val concat : 'a list list -> 'a list
  val flatten : 'a list list -> 'a list
  val nth : 'a list -> int -> 'a
  val nth_opt : 'a list -> int -> 'a option
  val init : int -> (int -> 'a) -> 'a list
  val exists : ('a -> bool) -> 'a list -> bool
  val for_all : ('a -> bool) -> 'a list -> bool
  val mem : 'a -> 'a list -> bool
  val find_opt : ('a -> bool) -> 'a list -> 'a option
  val assoc_opt : 'a -> ('a * 'b) list -> 'b option
end

module Effect : sig
  type 'a t = 'a Effect.t = ..
  exception Unhandled : 'a t -> exn
  exception Continuation_already_resumed
  val perform : 'a t -> 'a
  module Deep : sig
    type ('a, 'b) continuation = ('a, 'b) Effect.Deep.continuation
    type ('a, 'b) effect_handler = ('a, 'b) Effect.Deep.effect_handler = {
      retc : 'a -> 'b;
      exnc : exn -> 'b;
      effc : 'c. 'c Effect.t -> (('c, 'b) continuation -> 'b) option;
    }
    type 'a try_handler = {
      effc : 'c. 'c Effect.t -> (('c, 'a) continuation -> 'a) option;
    }
    val match_with : ('a -> 'b) -> 'a -> ('b, 'c) effect_handler -> 'c
    val try_with : ('a -> 'b) -> 'a -> 'b try_handler -> 'b
    val continue : ('a, 'b) continuation -> 'a -> 'b
    val discontinue : ('a, 'b) continuation -> exn -> 'b
  end
end
";

/// Typechecks an OCaml 5.5 `.ml` unit with `olang-bc`'s full `Stdlib` (`Printf`, `Option`, `Result`, `Bytes`, `Effect`) prelude.
///
/// # Arguments
/// * `file` - Source `.ml` file path.
/// * `raw_source` - UTF-8 OCaml implementation text.
/// * `config` - [`SemaConfig`] (`-I` search directories).
/// * `fs` - Optional [`FsPort`] for `.ocmi` and sibling `.mli` lookup.
///
/// # Returns
/// Elaborated [`TypedModule`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on syntax or semantic errors.
pub fn check_bc_implementation(
    file: &Path,
    raw_source: &str,
    config: &SemaConfig,
    fs: Option<&dyn FsPort>,
) -> OlangResult<TypedModule> {
    let (unit, source_map) = parse_implementation_with_source_map(file, raw_source)?;
    let unit_name = module_name_from_path(file);
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    bootstrap_prelude(&mut arena, &mut env);

    let (extra_iface, extra_sm) =
        parse_interface_with_source_map(Path::new("<bc_stdlib>.mli"), BC_STDLIB_EXTRA_MLI)?;
    let mut extra_syms = SymbolTable::new();
    let extra_body = {
        let mut tc = TypeChecker::new(
            &extra_iface.arena,
            &extra_sm,
            &mut arena,
            &mut env,
            &mut extra_syms,
        );
        check_sig_items(&mut tc, &extra_iface.items)?
    };
    env.open_sig_body(&extra_body);

    if let Some(fs_port) = fs {
        let _ = load_include_ocmi_dirs(&config.include_dirs, fs_port, &mut arena, &mut env)?;
    }
    let external_modules = env.root_module_sigs();

    let mut symbols = SymbolTable::new();
    let (mut sig_body, expr_types, warnings, mut mli_coercion) = {
        let mut tc = TypeChecker::new(&unit.arena, &source_map, &mut arena, &mut env, &mut symbols);
        let body = check_struct_items(&mut tc, &unit.items)?;
        (body, tc.expr_types, tc.warnings, None)
    };
    let impl_sig_id = arena.alloc_sig(SemSig::Structure(Box::new(sig_body.clone())));
    let mut final_sig_id = impl_sig_id;

    let mli_candidate = file.with_extension("mli");
    if let Some(fs_port) = fs
        && !config.include_dirs.is_empty()
        && fs_port.exists(&mli_candidate)
    {
        let mli_src = fs_port.read_to_string(&mli_candidate)?;
        let (mli_unit, mli_map) = parse_interface_with_source_map(&mli_candidate, &mli_src)?;
        let mut mli_syms = SymbolTable::new();
        let mli_body = {
            let mut tc = TypeChecker::new(
                &mli_unit.arena,
                &mli_map,
                &mut arena,
                &mut env,
                &mut mli_syms,
            );
            let b = check_sig_items(&mut tc, &mli_unit.items)?;
            let target_sig = tc.arena.alloc_sig(SemSig::Structure(Box::new(b.clone())));
            let zero_span = SourceSpan::from_ordered(ByteOffset::new(0), 0);
            let coercion = check_sig_subsumption(&mut tc, impl_sig_id, target_sig, zero_span)?;
            mli_coercion = Some(coercion);
            final_sig_id = target_sig;
            b
        };
        sig_body = mli_body;
    }

    Ok(TypedModule {
        unit_name,
        arena,
        unit_sig: final_sig_id,
        sig_body,
        external_modules,
        expr_types,
        mli_coercion,
        symbols,
        warnings,
        ast_unit: Some(unit),
        source_map,
    })
}

/// Parses, type-checks, compiles, and verifies an OCaml 5.5 `.ml` source buffer into a [`BytecodeUnit`].
///
/// # Arguments
/// * `file` - Source `.ml` file path.
/// * `raw_source` - UTF-8 OCaml 5.5 source text (supporting leading `#!` shebang lines).
/// * `config` - [`SemaConfig`] (`-I` include directories).
/// * `fs` - Optional hexagonal [`FsPort`] for loading `.ocmi` interfaces and sibling `.mli` files.
///
/// # Returns
/// Verified [`BytecodeUnit`] ready for VM execution or `.ocmo` serialization.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on syntax, typechecking, lowering, or bytecode verification errors.
pub fn compile_source_to_unit(
    file: &Path,
    raw_source: &str,
    config: &SemaConfig,
    fs: Option<&dyn FsPort>,
) -> OlangResult<BytecodeUnit> {
    let typed = check_bc_implementation(file, raw_source, config, fs)?;
    compile_typed_module(&typed, file)
}

/// Compiles a pre-typechecked [`TypedModule`] into a verified [`BytecodeUnit`].
///
/// # Arguments
/// * `typed` - Decorated [`TypedModule`] produced by `olang-sema`.
/// * `source_path` - Originating `.ml` path.
///
/// # Returns
/// Verified [`BytecodeUnit`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] if `typed` lacks an implementation AST or fails lowering/verification.
pub fn compile_typed_module(typed: &TypedModule, source_path: &Path) -> OlangResult<BytecodeUnit> {
    compile_typed_slice(typed, source_path, 0)
}

/// Compiles top-level items `item_start_idx..` of `typed` into a verified [`BytecodeUnit`].
///
/// Used by [`crate::repl::ReplSession`] to compile only newly entered phrase items while sharing
/// prior static typing history from `typed`.
///
/// # Arguments
/// * `typed` - Decorated [`TypedModule`].
/// * `source_path` - Source path label.
/// * `item_start_idx` - Starting index into `unit.items`.
///
/// # Returns
/// Verified [`BytecodeUnit`] whose `__init` returns the final evaluated phrase value.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on missing implementation AST, lowering error, or verification failure.
pub fn compile_typed_slice(
    typed: &TypedModule,
    source_path: &Path,
    item_start_idx: usize,
) -> OlangResult<BytecodeUnit> {
    let Some(ast_unit) = &typed.ast_unit else {
        return Err(bc_err(
            &source_path.display().to_string(),
            "cannot compile .mli interface without implementation body",
        ));
    };
    let canonical_signature = format_sig_body_canonical(&typed.arena, &typed.sig_body);
    let mut assumptions = typed.arena.cmi_assumptions();
    assumptions.retain(|(m, _)| m != &typed.unit_name);
    let exports = collect_unit_exports(typed);

    let mut compiler = UnitCompiler::new(source_path, typed, &ast_unit.arena, &typed.source_map);
    let items_slice = ast_unit.items.get(item_start_idx..).unwrap_or(&[]);
    compiler.compile_unit_init(items_slice)?;
    let unit = compiler.into_unit(
        typed.unit_name.clone(),
        canonical_signature,
        assumptions,
        exports,
    );
    verify_unit(&unit)?;
    Ok(unit)
}

/// Extracts `(symbol_name, arity)` descriptors from `typed.sig_body.values`.
///
/// # Arguments
/// * `typed` - Typechecked [`TypedModule`].
///
/// # Returns
/// Deterministic sorted vector of [`BcExport`] descriptors.
fn collect_unit_exports(typed: &TypedModule) -> Vec<BcExport> {
    let mut out = Vec::with_capacity(typed.sig_body.values.len());
    for (name, entry) in &typed.sig_body.values {
        let mut arity: u16 = 0;
        let mut cur = typed.arena.peel_aliases_and_links(entry.scheme.body);
        while let Ok(Ty::Arrow { codomain, .. } | Ty::ModArrow { codomain, .. }) =
            typed.arena.get(cur)
        {
            arity = arity.saturating_add(1);
            cur = typed.arena.peel_aliases_and_links(*codomain);
        }
        out.push((name.clone(), arity));
    }
    out
}

/// Destination mode for `struct` / top-level item bindings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StructTarget {
    /// Top-level unit initializer storing bindings into unit globals.
    TopLevelUnit,
    /// Nested `struct ... end` collecting bindings into locals for [`Instr::MakeModule`].
    NestedModule,
}

/// Single-unit AST-to-bytecode lowering context.
struct UnitCompiler<'a> {
    /// Source file path string.
    source_file: String,
    /// Borrowed semantic [`TypedModule`] for labeled/optional call signature inspection.
    typed: &'a TypedModule,
    /// Borrowed surface [`AstArena`].
    arena: &'a AstArena,
    /// Borrowed [`SourceMap`] for 1-based logical line stamping.
    source_map: &'a SourceMap,
    /// Deduplicated constant pool.
    constants: Vec<BcConst>,
    /// Fast string-constant lookup cache (`string -> const_idx`).
    string_pool: BTreeMap<String, u32>,
    /// Completed [`BcFunction`] pool (`Some` once finalized, `None` while still on `fn_stack`).
    functions: Vec<Option<BcFunction>>,
    /// Active nested [`FnBuilder`] stack (`(func_id, builder)`).
    fn_stack: Vec<(u32, FnBuilder)>,
}

impl<'a> UnitCompiler<'a> {
    /// Creates a new [`UnitCompiler`].
    ///
    /// # Arguments
    /// * `source_path` - Originating `.ml` file path.
    /// * `typed` - Elaborated [`TypedModule`].
    /// * `arena` - Surface [`AstArena`].
    /// * `source_map` - Logical [`SourceMap`].
    ///
    /// # Returns
    /// Initialized [`UnitCompiler`].
    fn new(
        source_path: &Path,
        typed: &'a TypedModule,
        arena: &'a AstArena,
        source_map: &'a SourceMap,
    ) -> Self {
        Self {
            source_file: source_path.display().to_string(),
            typed,
            arena,
            source_map,
            constants: Vec::new(),
            string_pool: BTreeMap::new(),
            functions: Vec::new(),
            fn_stack: Vec::new(),
        }
    }

    /// Finalizes into a [`BytecodeUnit`].
    ///
    /// # Arguments
    /// * `unit_name` - Capitalized OCaml unit name.
    /// * `canonical_signature` - Canonical `.mli` signature string.
    /// * `assumptions` - Imported `.ocmi` digest assumptions.
    /// * `exports` - Exported value/arity table.
    ///
    /// # Returns
    /// Assembled [`BytecodeUnit`].
    fn into_unit(
        self,
        unit_name: String,
        canonical_signature: String,
        assumptions: Vec<(String, [u8; 32])>,
        exports: Vec<BcExport>,
    ) -> BytecodeUnit {
        let functions = self.functions.into_iter().flatten().collect();
        BytecodeUnit {
            unit_name,
            source_file: self.source_file,
            canonical_signature,
            assumptions,
            exports,
            constants: self.constants,
            functions,
        }
    }

    /// Reserves a function slot in `self.functions` and pushes a new [`FnBuilder`].
    ///
    /// # Arguments
    /// * `name` - Function name.
    /// * `arity` - Parameter count.
    /// * `line` - Initial 1-based line number.
    ///
    /// # Returns
    /// Reserved `func_id`.
    fn begin_function(&mut self, name: impl Into<String>, arity: u16, line: u32) -> u32 {
        let id = u32::try_from(self.functions.len()).unwrap_or(u32::MAX);
        self.functions.push(None);
        self.fn_stack.push((id, FnBuilder::new(name, arity, line)));
        id
    }

    /// Pops the top [`FnBuilder`], stores it at its reserved `func_id`, and returns its captures.
    ///
    /// # Returns
    /// Pair `(func_id, captures)`.
    fn end_function(&mut self) -> (u32, Vec<(String, CaptureOrigin, VarFlavor)>) {
        self.fn_stack
            .pop()
            .map_or((0, Vec::new()), |(id, builder)| {
                let captures = builder.captures.clone();
                let idx = usize::try_from(id).unwrap_or(usize::MAX);
                let _ = self
                    .functions
                    .get_mut(idx)
                    .map(|slot| *slot = Some(builder.finish()));
                (id, captures)
            })
    }

    /// Returns a mutable reference to the active [`FnBuilder`].
    ///
    /// # Returns
    /// Mutable active [`FnBuilder`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::BytecodeExecution`] if the function stack is empty.
    fn cur(&mut self) -> OlangResult<&mut FnBuilder> {
        self.fn_stack
            .last_mut()
            .map(|(_, b)| b)
            .ok_or(olang_error::OlangError::BytecodeExecution {
                artifact: String::new(),
                reason: String::new(),
            })
    }

    /// Updates `current_line` on the active [`FnBuilder`] from `span`.
    ///
    /// # Arguments
    /// * `span` - AST node [`SourceSpan`].
    fn set_span(&mut self, span: SourceSpan) {
        let loc = self.source_map.resolve_offset(span.start());
        let ln = u32::try_from(loc.line.get()).unwrap_or(1);
        let _ = self
            .fn_stack
            .last_mut()
            .map(|(_, b)| b.current_line = ln.max(1));
    }

    /// Interns a [`BcConst`] into the constant pool and returns its index.
    ///
    /// # Arguments
    /// * `c` - Constant value to intern.
    ///
    /// # Returns
    /// Constant pool index.
    fn add_const(&mut self, c: BcConst) -> u32 {
        if let BcConst::String(s) = &c
            && let Some(&existing) = self.string_pool.get(s)
        {
            return existing;
        }
        if let Some(pos) = self.constants.iter().position(|x| x == &c) {
            return u32::try_from(pos).unwrap_or(u32::MAX);
        }
        let idx = u32::try_from(self.constants.len()).unwrap_or(u32::MAX);
        if let BcConst::String(s) = &c {
            self.string_pool.insert(s.clone(), idx);
        }
        self.constants.push(c);
        idx
    }

    /// Interns a string constant and returns its index.
    ///
    /// # Arguments
    /// * `s` - String literal or symbol name.
    ///
    /// # Returns
    /// Constant pool index.
    fn add_str(&mut self, s: &str) -> u32 {
        self.add_const(BcConst::String(s.to_owned()))
    }

    /// Compiles the root `"__init"` function (`func_id == 0`) over `items`.
    ///
    /// # Arguments
    /// * `items` - Top-level structure item IDs.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on AST lookup or lowering errors.
    fn compile_unit_init(&mut self, items: &[StructItemId]) -> OlangResult<()> {
        let _ = self.begin_function("__init", 0, 1);
        if items.is_empty() {
            let unit_c = self.add_const(BcConst::Unit);
            self.cur()?.emit(Instr::Const(unit_c));
        } else {
            let mut module_bindings = Vec::new();
            for (idx, &item_id) in items.iter().enumerate() {
                if idx > 0 {
                    self.cur()?.emit(Instr::Pop);
                }
                self.compile_struct_item(
                    item_id,
                    StructTarget::TopLevelUnit,
                    &mut module_bindings,
                )?;
            }
        }
        self.cur()?.emit(Instr::Return);
        let _ = self.end_function();
        Ok(())
    }

    /// Resolves an unqualified variable `name` in the active function (local, capture, or global) and pushes its value.
    ///
    /// # Arguments
    /// * `name` - Variable or operator identifier.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if the active function stack is empty.
    fn emit_load_var(&mut self, name: &str) -> OlangResult<()> {
        let contents_idx = self.add_str("contents");
        if let Some((slot, flavor)) = self.cur()?.lookup_local(name) {
            self.cur()?.emit(Instr::LoadLocal(slot));
            if flavor == VarFlavor::RecCell {
                self.cur()?.emit(Instr::GetField(contents_idx));
            }
            return Ok(());
        }
        let depth = self.fn_stack.len();
        if let Some((cap_idx, flavor)) = self.resolve_upvalue(depth.saturating_sub(1), name) {
            self.cur()?.emit(Instr::LoadCapture(cap_idx));
            if flavor == VarFlavor::RecCell {
                self.cur()?.emit(Instr::GetField(contents_idx));
            }
            return Ok(());
        }
        let g_idx = self.add_str(name);
        self.cur()?.emit(Instr::LoadGlobal(g_idx));
        Ok(())
    }

    /// Reports whether `name` is locally bound or captured from an enclosing scope (shadowing stdlib).
    ///
    /// # Arguments
    /// * `name` - Variable or operator key.
    ///
    /// # Returns
    /// `true` if `name` resolves to a local or upvalue in `self.fn_stack`.
    fn is_lexically_bound(&self, name: &str) -> bool {
        self.fn_stack
            .iter()
            .rev()
            .any(|(_, b)| b.lookup_local(name).is_some())
    }

    /// Recursively threads an upvalue capture for `name` into `fn_stack[stack_idx]`.
    ///
    /// # Arguments
    /// * `stack_idx` - Target index in `self.fn_stack`.
    /// * `name` - Identifier to capture.
    ///
    /// # Returns
    /// `Some((capture_index, flavor))` if `name` is defined in an enclosing function.
    fn resolve_upvalue(&mut self, stack_idx: usize, name: &str) -> Option<(u16, VarFlavor)> {
        if stack_idx == 0 {
            return None;
        }
        let cached = self.fn_stack.get(stack_idx).and_then(|(_, cur_b)| {
            cur_b
                .captures
                .iter()
                .position(|(n, _, _)| n == name)
                .and_then(|pos| cur_b.captures.get(pos).map(|(_, _, f)| (pos, *f)))
        });
        if let Some((pos, flavor)) = cached {
            return Some((u16::try_from(pos).unwrap_or(u16::MAX), flavor));
        }
        let parent_idx = stack_idx.saturating_sub(1);
        let parent_local = self
            .fn_stack
            .get(parent_idx)
            .and_then(|(_, pb)| pb.lookup_local(name));
        let (origin, flavor) = if let Some((pslot, pflavor)) = parent_local {
            (CaptureOrigin::ParentLocal(pslot), pflavor)
        } else {
            let (pcap, pflavor) = self.resolve_upvalue(parent_idx, name)?;
            (CaptureOrigin::ParentCapture(pcap), pflavor)
        };
        let cur_b = &mut self.fn_stack.get_mut(stack_idx)?.1;
        let idx = u16::try_from(cur_b.captures.len()).unwrap_or(u16::MAX);
        cur_b.captures.push((name.to_owned(), origin, flavor));
        Some((idx, flavor))
    }

    /// Emits instructions pushing captured values and constructing [`Instr::MakeClosure`] in the parent function.
    ///
    /// # Arguments
    /// * `func_id` - Compiled child function ID.
    /// * `captures` - Capture descriptors returned by [`Self::end_function`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if no parent function is active.
    fn emit_closure_creation(
        &mut self,
        func_id: u32,
        captures: &[(String, CaptureOrigin, VarFlavor)],
    ) -> OlangResult<()> {
        for (_, origin, _) in captures {
            match *origin {
                CaptureOrigin::ParentLocal(slot) => {
                    self.cur()?.emit(Instr::LoadLocal(slot));
                }
                CaptureOrigin::ParentCapture(cidx) => {
                    self.cur()?.emit(Instr::LoadCapture(cidx));
                }
            }
        }
        let capture_count = u16::try_from(captures.len()).unwrap_or(u16::MAX);
        self.cur()?.emit(Instr::MakeClosure {
            func_id,
            capture_count,
        });
        Ok(())
    }

    /// Compiles a single [`StructItemId`], leaving its resulting value (`()` for declarations) on the stack.
    ///
    /// # Arguments
    /// * `item_id` - Structure item handle.
    /// * `target` - [`StructTarget`] (`TopLevelUnit` vs `NestedModule`).
    /// * `mod_exports` - Accumulator of `(export_name, local_slot)` when `target == NestedModule`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on AST or lowering errors.
    fn compile_struct_item(
        &mut self,
        item_id: StructItemId,
        target: StructTarget,
        mod_exports: &mut Vec<(String, u16)>,
    ) -> OlangResult<()> {
        let node = self.arena.get(item_id)?;
        self.set_span(node.span);
        let unit_c = self.add_const(BcConst::Unit);
        match &node.kind {
            StructItem::Eval(expr_id) => {
                self.compile_expr(*expr_id)?;
            }
            StructItem::Value { rec_flag, bindings } => {
                let bound = self.compile_let_group(*rec_flag, bindings)?;
                self.export_struct_bindings(&bound, target, mod_exports)?;
                self.cur()?.emit(Instr::Const(unit_c));
            }
            StructItem::External(ext) => {
                let name = value_name_key(&ext.name);
                let prim = ext.primitives.first().map_or(name.as_str(), String::as_str);
                let p_idx = self.add_str(prim);
                self.cur()?.emit(Instr::LoadGlobal(p_idx));
                let slot = self.cur()?.alloc_local(Some(&name));
                self.cur()?.emit(Instr::StoreLocal(slot));
                self.cur()?
                    .bind_in_scope(name.clone(), slot, VarFlavor::Direct);
                self.export_struct_bindings(&[(name, slot)], target, mod_exports)?;
                self.cur()?.emit(Instr::Const(unit_c));
            }
            StructItem::Module(mb) => {
                self.compile_module_binding(mb, target, mod_exports)?;
                self.cur()?.emit(Instr::Const(unit_c));
            }
            StructItem::RecModule(recs) => {
                self.compile_rec_modules(recs, target, mod_exports)?;
                self.cur()?.emit(Instr::Const(unit_c));
            }
            StructItem::Open { expr, .. } | StructItem::Include(expr) => {
                self.compile_mod_expr(*expr)?;
                self.cur()?.emit(Instr::OpenModule);
                self.cur()?.emit(Instr::Const(unit_c));
            }
            StructItem::Type { .. }
            | StructItem::TypeExt(_)
            | StructItem::Exception(_)
            | StructItem::ModuleType { .. }
            | StructItem::Class(_)
            | StructItem::ClassType(_)
            | StructItem::FloatingAttr(_) => {
                self.cur()?.emit(Instr::Const(unit_c));
            }
            StructItem::Extension { name, .. } => {
                return Err(bc_err(
                    &self.source_file,
                    format!("uninterpreted item extension '[%%{}]'", name.as_str()),
                ));
            }
        }
        Ok(())
    }

    /// Publishes `(name, slot)` bindings to unit globals or records them for [`Instr::MakeModule`].
    ///
    /// # Arguments
    /// * `bound` - Newly bound `(ident, local_slot)` pairs.
    /// * `target` - [`StructTarget`].
    /// * `mod_exports` - Nested module field accumulator.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if the active function stack is empty.
    fn export_struct_bindings(
        &mut self,
        bound: &[(String, u16)],
        target: StructTarget,
        mod_exports: &mut Vec<(String, u16)>,
    ) -> OlangResult<()> {
        for (name, slot) in bound {
            match target {
                StructTarget::TopLevelUnit => {
                    let g_idx = self.add_str(name);
                    self.cur()?.emit(Instr::LoadLocal(*slot));
                    self.cur()?.emit(Instr::StoreGlobal(g_idx));
                }
                StructTarget::NestedModule => {
                    mod_exports.push((name.clone(), *slot));
                }
            }
        }
        Ok(())
    }

    /// Compiles a [`ModuleBinding`] (`module M (P) = me`).
    ///
    /// # Arguments
    /// * `mb` - Surface [`ModuleBinding`].
    /// * `target` - [`StructTarget`].
    /// * `mod_exports` - Nested module accumulator.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_module_binding(
        &mut self,
        mb: &ModuleBinding,
        target: StructTarget,
        mod_exports: &mut Vec<(String, u16)>,
    ) -> OlangResult<()> {
        let label = mb
            .name
            .as_ref()
            .map_or_else(|| String::from("_mod"), |u| u.as_str().to_owned());
        self.compile_functor_chain(&label, &mb.params, mb.expr)?;
        if let Some(u) = &mb.name {
            let mname = u.as_str().to_owned();
            let slot = self.cur()?.alloc_local(Some(&mname));
            self.cur()?.emit(Instr::StoreLocal(slot));
            self.cur()?
                .bind_in_scope(mname.clone(), slot, VarFlavor::Direct);
            self.export_struct_bindings(&[(mname, slot)], target, mod_exports)?;
        } else {
            self.cur()?.emit(Instr::Pop);
        }
        Ok(())
    }

    /// Compiles `module rec A : SA = EA and B : SB = EB`.
    ///
    /// # Arguments
    /// * `recs` - Mutually recursive module bindings.
    /// * `target` - [`StructTarget`].
    /// * `mod_exports` - Nested module accumulator.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_rec_modules(
        &mut self,
        recs: &[RecModuleBinding],
        target: StructTarget,
        mod_exports: &mut Vec<(String, u16)>,
    ) -> OlangResult<()> {
        let contents_idx = self.add_str("contents");
        let unit_c = self.add_const(BcConst::Unit);
        let mut cells = Vec::with_capacity(recs.len());
        for r in recs {
            let mname = r.name.as_str().to_owned();
            let cell_slot = self.cur()?.alloc_local(None);
            self.cur()?.emit(Instr::Const(contents_idx));
            self.cur()?.emit(Instr::Const(unit_c));
            self.cur()?.emit(Instr::MakeRecord(1));
            self.cur()?.emit(Instr::StoreLocal(cell_slot));
            self.cur()?
                .bind_in_scope(mname.clone(), cell_slot, VarFlavor::RecCell);
            cells.push((mname, cell_slot, r.expr));
        }
        let mut direct_bindings = Vec::with_capacity(cells.len());
        for (mname, cell_slot, expr_id) in cells {
            self.cur()?.emit(Instr::LoadLocal(cell_slot));
            self.compile_mod_expr(expr_id)?;
            self.cur()?.emit(Instr::SetField(contents_idx));
            self.cur()?.emit(Instr::Pop);
            self.cur()?.emit(Instr::LoadLocal(cell_slot));
            self.cur()?.emit(Instr::GetField(contents_idx));
            let val_slot = self.cur()?.alloc_local(Some(&mname));
            self.cur()?.emit(Instr::StoreLocal(val_slot));
            self.cur()?
                .bind_in_scope(mname.clone(), val_slot, VarFlavor::Direct);
            direct_bindings.push((mname, val_slot));
        }
        self.export_struct_bindings(&direct_bindings, target, mod_exports)
    }

    /// Wraps `body_me` in zero or more curried functor closures for `params`.
    ///
    /// # Arguments
    /// * `label` - Base functor name.
    /// * `params` - Functor parameter list.
    /// * `body_me` - Innermost [`ModExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_functor_chain(
        &mut self,
        label: &str,
        params: &[olang_syntax::ast::FunctorParam],
        body_me: ModExprId,
    ) -> OlangResult<()> {
        let Some((first, rest)) = params.split_first() else {
            return self.compile_mod_expr(body_me);
        };
        let line = self.cur()?.current_line;
        let fid = self.begin_function(label, 1, line);
        let p_slot = self.cur()?.alloc_local(None);
        if let olang_syntax::ast::FunctorParam::Named {
            name: Some(uname), ..
        } = first
        {
            self.cur()?
                .bind_in_scope(uname.as_str().to_owned(), p_slot, VarFlavor::Direct);
        }
        self.compile_functor_chain(label, rest, body_me)?;
        self.cur()?.emit(Instr::Return);
        let (_, caps) = self.end_function();
        self.emit_closure_creation(fid, &caps)
    }

    /// Compiles a [`ModExprId`] leaving a `VmValue::Module` (or functor `Closure`) on the stack.
    ///
    /// # Arguments
    /// * `me_id` - Module expression handle.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on AST or lowering failure.
    fn compile_mod_expr(&mut self, me_id: ModExprId) -> OlangResult<()> {
        let node = self.arena.get(me_id)?;
        self.set_span(node.span);
        match &node.kind {
            ModExpr::Path(mp) => self.compile_mod_path(mp),
            ModExpr::Struct(items) => {
                self.cur()?.scopes.push(BTreeMap::new());
                let mut exports = Vec::new();
                for &item_id in items {
                    self.compile_struct_item(item_id, StructTarget::NestedModule, &mut exports)?;
                    self.cur()?.emit(Instr::Pop);
                }
                let _ = self.cur()?.scopes.pop();
                for (ename, eslot) in &exports {
                    let k = self.add_str(ename);
                    self.cur()?.emit(Instr::Const(k));
                    self.cur()?.emit(Instr::LoadLocal(*eslot));
                }
                let count = u16::try_from(exports.len()).unwrap_or(u16::MAX);
                self.cur()?.emit(Instr::MakeModule(count));
                Ok(())
            }
            ModExpr::Functor { param, body } => {
                self.compile_functor_chain("functor", std::slice::from_ref(param), *body)
            }
            ModExpr::Apply { functor, arg } => {
                self.compile_mod_expr(*functor)?;
                if let Some(arg_me) = arg {
                    self.compile_mod_expr(*arg_me)?;
                } else {
                    let uc = self.add_const(BcConst::Unit);
                    self.cur()?.emit(Instr::Const(uc));
                }
                self.cur()?.emit(Instr::Call(1));
                Ok(())
            }
            ModExpr::Constraint { expr, .. } => self.compile_mod_expr(*expr),
            ModExpr::Unpack { expr, .. } => self.compile_expr(*expr),
        }
    }

    /// Compiles a [`ModPath`] leaving its module/functor value on the stack.
    ///
    /// # Arguments
    /// * `mp` - Structured [`ModPath`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_mod_path(&mut self, mp: &ModPath) -> OlangResult<()> {
        match mp {
            ModPath::Ident(u) => self.emit_load_var(u.as_str()),
            ModPath::Dot(base, sub) => {
                self.compile_mod_path(base)?;
                let fidx = self.add_str(sub.as_str());
                self.cur()?.emit(Instr::GetField(fidx));
                Ok(())
            }
            ModPath::Apply(func, arg) => {
                self.compile_mod_path(func)?;
                self.compile_mod_path(arg)?;
                self.cur()?.emit(Instr::Call(1));
                Ok(())
            }
        }
    }

    /// Compiles a `let` or `let rec` binding group and binds variables in the current lexical scope.
    ///
    /// # Arguments
    /// * `rec_flag` - [`RecFlag::NonRecursive`] vs [`RecFlag::Recursive`].
    /// * `bindings` - Slice of [`LetBinding`]s.
    ///
    /// # Returns
    /// Ordered `(ident_name, local_slot)` pairs bound by this group.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_let_group(
        &mut self,
        rec_flag: RecFlag,
        bindings: &[LetBinding],
    ) -> OlangResult<Vec<(String, u16)>> {
        match rec_flag {
            RecFlag::NonRecursive => {
                let mut evaluated = Vec::with_capacity(bindings.len());
                for b in bindings {
                    self.set_span(b.span);
                    let hint = self.pattern_single_var_name(b.pat);
                    self.compile_binding_rhs(hint.as_deref(), &b.params, b.expr)?;
                    let tmp = self.cur()?.alloc_local(None);
                    self.cur()?.emit(Instr::StoreLocal(tmp));
                    evaluated.push((b.pat, tmp));
                }
                let mut all_bound = Vec::new();
                for (pat_id, tmp_slot) in evaluated {
                    self.cur()?.emit(Instr::LoadLocal(tmp_slot));
                    let names = self.bind_irrefutable_or_checked_pat(pat_id)?;
                    all_bound.extend(names);
                }
                Ok(all_bound)
            }
            RecFlag::Recursive => self.compile_let_rec_group(bindings),
        }
    }

    /// Compiles a mutually recursive `let rec` binding group using `{ contents = ... }` cells.
    ///
    /// # Arguments
    /// * `bindings` - Mutually recursive [`LetBinding`]s.
    ///
    /// # Returns
    /// Bound `(ident_name, direct_local_slot)` pairs.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_let_rec_group(
        &mut self,
        bindings: &[LetBinding],
    ) -> OlangResult<Vec<(String, u16)>> {
        let contents_idx = self.add_str("contents");
        let unit_c = self.add_const(BcConst::Unit);
        let mut rec_entries = Vec::with_capacity(bindings.len());
        for b in bindings {
            let name = self
                .pattern_single_var_name(b.pat)
                .as_deref()
                .unwrap_or("_rec")
                .to_owned();
            let cell_slot = self.cur()?.alloc_local(None);
            self.cur()?.emit(Instr::Const(contents_idx));
            self.cur()?.emit(Instr::Const(unit_c));
            self.cur()?.emit(Instr::MakeRecord(1));
            self.cur()?.emit(Instr::StoreLocal(cell_slot));
            self.cur()?
                .bind_in_scope(name.clone(), cell_slot, VarFlavor::RecCell);
            rec_entries.push((name, cell_slot, b));
        }
        let mut out = Vec::with_capacity(rec_entries.len());
        for (name, cell_slot, b) in rec_entries {
            self.set_span(b.span);
            self.cur()?.emit(Instr::LoadLocal(cell_slot));
            self.compile_binding_rhs(Some(&name), &b.params, b.expr)?;
            self.cur()?.emit(Instr::SetField(contents_idx));
            self.cur()?.emit(Instr::Pop);
            self.cur()?.emit(Instr::LoadLocal(cell_slot));
            self.cur()?.emit(Instr::GetField(contents_idx));
            let val_slot = self.cur()?.alloc_local(Some(&name));
            self.cur()?.emit(Instr::StoreLocal(val_slot));
            self.cur()?
                .bind_in_scope(name.clone(), val_slot, VarFlavor::Direct);
            out.push((name, val_slot));
        }
        Ok(out)
    }

    /// Extracts a simple variable name if `pat_id` is `Pattern::Var` (or `Pattern::Constraint` around `Var`).
    ///
    /// # Arguments
    /// * `pat_id` - Pattern handle.
    ///
    /// # Returns
    /// `Some(var_name)` for simple variable patterns, else `None`.
    fn pattern_single_var_name(&self, pat_id: PatId) -> Option<String> {
        let node = self.arena.get(pat_id).ok()?;
        match &node.kind {
            Pattern::Var(vn) => Some(value_name_key(vn)),
            Pattern::Constraint { pat, .. } => self.pattern_single_var_name(*pat),
            Pattern::Any
            | Pattern::Alias { .. }
            | Pattern::Constant(_)
            | Pattern::Interval { .. }
            | Pattern::Tuple { .. }
            | Pattern::Construct { .. }
            | Pattern::PolyVariant { .. }
            | Pattern::Record { .. }
            | Pattern::Array { .. }
            | Pattern::Or { .. }
            | Pattern::TypeDispatch(_)
            | Pattern::Lazy(_)
            | Pattern::UnpackModule { .. }
            | Pattern::Exception(_)
            | Pattern::Effect { .. }
            | Pattern::Open { .. } => None,
        }
    }

    /// Compiles a `let` or `fun` parameter list + body expression.
    ///
    /// Erases compile-time `(type a)` parameters so runtime arity matches actual value/module args.
    ///
    /// # Arguments
    /// * `fn_name` - Optional debug function name.
    /// * `params` - Surface [`FuncParam`] slice.
    /// * `body_expr` - Body [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_binding_rhs(
        &mut self,
        fn_name: Option<&str>,
        params: &[FuncParam],
        body_expr: ExprId,
    ) -> OlangResult<()> {
        let runtime_params: Vec<RuntimeParam<'_>> = params
            .iter()
            .filter_map(|p| match p {
                FuncParam::Val {
                    label,
                    default,
                    pat,
                } => Some(RuntimeParam::Val {
                    label,
                    default: *default,
                    pat: *pat,
                }),
                FuncParam::Module { name, .. } => Some(RuntimeParam::Module(name.as_ref())),
                FuncParam::NewType(_) => None,
            })
            .collect();
        if runtime_params.is_empty() {
            return self.compile_expr(body_expr);
        }
        let arity = u16::try_from(runtime_params.len()).unwrap_or(1);
        let line = self.cur()?.current_line;
        let label = fn_name.unwrap_or("<fun>");
        let fid = self.begin_function(label, arity, line);

        let mut param_slots = Vec::with_capacity(runtime_params.len());
        for p in &runtime_params {
            let hint = match p {
                RuntimeParam::Val { pat, .. } => self.pattern_single_var_name(*pat),
                RuntimeParam::Module(name) => name.map(|u| u.as_str().to_owned()),
            };
            let slot = self.cur()?.alloc_local(hint.as_deref());
            param_slots.push((p, slot));
        }
        for (param, slot) in param_slots {
            self.bind_runtime_param(param, slot)?;
        }
        self.compile_expr(body_expr)?;
        self.cur()?.emit(Instr::Return);
        let (_, caps) = self.end_function();
        self.emit_closure_creation(fid, &caps)
    }

    /// Binds one runtime [`RuntimeParam`] stored in `arg_slot` at function entry.
    ///
    /// Handles `?(opt = default_expr)` optional-argument defaulting as well as destructuring patterns.
    ///
    /// # Arguments
    /// * `param` - Runtime [`RuntimeParam`].
    /// * `arg_slot` - Incoming argument slot (`0..arity`).
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn bind_runtime_param(&mut self, param: &RuntimeParam<'_>, arg_slot: u16) -> OlangResult<()> {
        match param {
            RuntimeParam::Val {
                label: ParamLabel::Optional(_),
                default: Some(def_expr),
                pat,
            } => {
                let inner_slot = self.cur()?.alloc_local(None);
                let some_pat = BcPattern::Variant {
                    tag: String::from("Some"),
                    payload: Some(Box::new(BcPattern::Bind(inner_slot))),
                };
                let pidx = self.alloc_bc_pattern(some_pat)?;
                self.cur()?.emit(Instr::LoadLocal(arg_slot));
                let try_pc = self.cur()?.emit(Instr::TryMatch {
                    pat_idx: pidx,
                    fail_pc: 0,
                });
                self.cur()?.emit(Instr::LoadLocal(inner_slot));
                let jmp_done = self.cur()?.emit(Instr::Jump(0));
                let none_pc = self.cur()?.next_pc();
                self.cur()?.patch_jump(try_pc, none_pc);
                self.compile_expr(*def_expr)?;
                let done_pc = self.cur()?.next_pc();
                self.cur()?.patch_jump(jmp_done, done_pc);
                let _ = self.bind_irrefutable_or_checked_pat(*pat)?;
            }
            RuntimeParam::Val { pat, .. } => {
                if let Some(vname) = self.pattern_single_var_name(*pat) {
                    self.cur()?
                        .bind_in_scope(vname, arg_slot, VarFlavor::Direct);
                } else {
                    self.cur()?.emit(Instr::LoadLocal(arg_slot));
                    let _ = self.bind_irrefutable_or_checked_pat(*pat)?;
                }
            }
            RuntimeParam::Module(name) => {
                if let Some(u) = name {
                    self.cur()?
                        .bind_in_scope(u.as_str().to_owned(), arg_slot, VarFlavor::Direct);
                }
            }
        }
        Ok(())
    }

    /// Allocates a [`BcPattern`] in the active function's pattern pool and returns its index.
    ///
    /// # Arguments
    /// * `pat` - Compiled [`BcPattern`].
    ///
    /// # Returns
    /// Index into `patterns`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if the active function stack is empty.
    fn alloc_bc_pattern(&mut self, pat: BcPattern) -> OlangResult<u32> {
        let cur = self.cur()?;
        let idx = u32::try_from(cur.patterns.len()).unwrap_or(u32::MAX);
        cur.patterns.push(pat);
        Ok(idx)
    }

    /// Matches the value on top of the stack against `pat_id`, binding variables in scope or raising `Match_failure`.
    ///
    /// # Arguments
    /// * `pat_id` - Surface [`PatId`].
    ///
    /// # Returns
    /// Ordered `(ident, slot)` pairs bound by `pat_id`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn bind_irrefutable_or_checked_pat(
        &mut self,
        pat_id: PatId,
    ) -> OlangResult<Vec<(String, u16)>> {
        if let Some(vname) = self.pattern_single_var_name(pat_id) {
            let slot = self.cur()?.alloc_local(Some(&vname));
            self.cur()?.emit(Instr::StoreLocal(slot));
            self.cur()?
                .bind_in_scope(vname.clone(), slot, VarFlavor::Direct);
            return Ok(vec![(vname, slot)]);
        }
        let mut var_slots = BTreeMap::new();
        let bc_pat = self.lower_pattern(pat_id, &mut var_slots)?;
        let pidx = self.alloc_bc_pattern(bc_pat)?;
        let try_pc = self.cur()?.emit(Instr::TryMatch {
            pat_idx: pidx,
            fail_pc: 0,
        });
        let ok_jmp = self.cur()?.emit(Instr::Jump(0));
        let fail_pc = self.cur()?.next_pc();
        self.cur()?.patch_jump(try_pc, fail_pc);
        self.emit_raise_match_failure()?;
        let done_pc = self.cur()?.next_pc();
        self.cur()?.patch_jump(ok_jmp, done_pc);

        let mut bound = Vec::with_capacity(var_slots.len());
        for (vname, slot) in var_slots {
            self.cur()?
                .bind_in_scope(vname.clone(), slot, VarFlavor::Direct);
            bound.push((vname, slot));
        }
        Ok(bound)
    }

    /// Emits `Match_failure (source_file, line, 1)` construction and [`Instr::Raise`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if the function stack is empty.
    fn emit_raise_match_failure(&mut self) -> OlangResult<()> {
        let line = i64::from(self.cur()?.current_line);
        let f_c = self.add_const(BcConst::String(self.source_file.clone()));
        let l_c = self.add_const(BcConst::Int(line));
        let c_c = self.add_const(BcConst::Int(1));
        let tag_c = self.add_str("Match_failure");
        self.cur()?.emit(Instr::Const(f_c));
        self.cur()?.emit(Instr::Const(l_c));
        self.cur()?.emit(Instr::Const(c_c));
        self.cur()?.emit(Instr::MakeTuple(3));
        self.cur()?.emit(Instr::MakeVariantUnary(tag_c));
        self.cur()?.emit(Instr::Raise);
        Ok(())
    }

    /// Lowers a surface [`PatId`] into a [`BcPattern`], sharing local slots across `Or` branches.
    ///
    /// # Arguments
    /// * `pat_id` - Surface pattern handle.
    /// * `var_slots` - Map `var_name -> local_slot` ensuring `p1 | p2` reuses identical slots.
    ///
    /// # Returns
    /// Compiled [`BcPattern`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on AST lookup failure.
    fn lower_pattern(
        &mut self,
        pat_id: PatId,
        var_slots: &mut BTreeMap<String, u16>,
    ) -> OlangResult<BcPattern> {
        let node = self.arena.get(pat_id)?;
        match &node.kind {
            Pattern::Any | Pattern::TypeDispatch(_) => Ok(BcPattern::Wildcard),
            Pattern::Var(vn) => {
                let name = value_name_key(vn);
                let slot = self.get_or_alloc_pat_slot(&name, var_slots)?;
                Ok(BcPattern::Bind(slot))
            }
            Pattern::Alias { pat, alias } => {
                let inner = self.lower_pattern(*pat, var_slots)?;
                let slot = self.get_or_alloc_pat_slot(alias.as_str(), var_slots)?;
                Ok(BcPattern::Alias(Box::new(inner), slot))
            }
            Pattern::Constant(c) => Ok(BcPattern::Const(lower_constant(c))),
            Pattern::Interval { lo, hi } => {
                Ok(BcPattern::Interval(lower_constant(lo), lower_constant(hi)))
            }
            Pattern::Tuple { items, .. } => {
                let mut subs = Vec::with_capacity(items.len());
                for (_, sub_id) in items {
                    subs.push(self.lower_pattern(*sub_id, var_slots)?);
                }
                Ok(BcPattern::Tuple(subs))
            }
            Pattern::Construct { ctor, arg, .. } => self.lower_ctor_pattern(ctor, *arg, var_slots),
            Pattern::PolyVariant { tag, arg } => {
                let payload = match arg {
                    Some(a) => Some(Box::new(self.lower_pattern(*a, var_slots)?)),
                    None => None,
                };
                Ok(BcPattern::Variant {
                    tag: format!("`{}", tag.as_str()),
                    payload,
                })
            }
            Pattern::Record { fields, .. } => {
                let mut rfields = Vec::with_capacity(fields.len());
                for rf in fields {
                    let fname = rf.field.name.as_str().to_owned();
                    let sub = if let Some(sub_id) = rf.pat {
                        self.lower_pattern(sub_id, var_slots)?
                    } else {
                        let slot = self.get_or_alloc_pat_slot(&fname, var_slots)?;
                        BcPattern::Bind(slot)
                    };
                    rfields.push((fname, sub));
                }
                Ok(BcPattern::Record(rfields))
            }
            Pattern::Array { elems, .. } => {
                let mut subs = Vec::with_capacity(elems.len());
                for &eid in elems {
                    subs.push(self.lower_pattern(eid, var_slots)?);
                }
                Ok(BcPattern::Array(subs))
            }
            Pattern::Or { left, right } => {
                let l = self.lower_pattern(*left, var_slots)?;
                let r = self.lower_pattern(*right, var_slots)?;
                Ok(BcPattern::Or(Box::new(l), Box::new(r)))
            }
            Pattern::Constraint { pat, .. }
            | Pattern::Lazy(pat)
            | Pattern::Exception(pat)
            | Pattern::Open { pat, .. } => self.lower_pattern(*pat, var_slots),
            Pattern::UnpackModule { name, .. } => {
                if let Some(u) = name {
                    let slot = self.get_or_alloc_pat_slot(u.as_str(), var_slots)?;
                    Ok(BcPattern::Bind(slot))
                } else {
                    Ok(BcPattern::Wildcard)
                }
            }
            Pattern::Effect { eff_pat, cont_pat } => {
                let ep = self.lower_pattern(*eff_pat, var_slots)?;
                let cp = self.lower_pattern(*cont_pat, var_slots)?;
                Ok(BcPattern::Tuple(vec![ep, cp]))
            }
        }
    }

    /// Lowers a constructor pattern (`None`, `Some p`, `[]`, `h :: t`).
    ///
    /// # Arguments
    /// * `ctor` - [`ConstructorHead`].
    /// * `arg` - Optional payload [`PatId`].
    /// * `var_slots` - Shared variable slot table.
    ///
    /// # Returns
    /// Compiled [`BcPattern::Variant`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on AST lookup failure.
    fn lower_ctor_pattern(
        &mut self,
        ctor: &ConstructorHead<PatId>,
        arg: Option<PatId>,
        var_slots: &mut BTreeMap<String, u16>,
    ) -> OlangResult<BcPattern> {
        match ctor {
            ConstructorHead::Nil => Ok(BcPattern::Variant {
                tag: String::from("[]"),
                payload: None,
            }),
            ConstructorHead::Cons(hd, tl) => {
                let hp = self.lower_pattern(*hd, var_slots)?;
                let tp = self.lower_pattern(*tl, var_slots)?;
                Ok(BcPattern::Variant {
                    tag: String::from("::"),
                    payload: Some(Box::new(BcPattern::Tuple(vec![hp, tp]))),
                })
            }
            ConstructorHead::Named(qid) => {
                let payload = match arg {
                    Some(a) => Some(Box::new(self.lower_pattern(a, var_slots)?)),
                    None => None,
                };
                Ok(BcPattern::Variant {
                    tag: qid.name.as_str().to_owned(),
                    payload,
                })
            }
        }
    }

    /// Returns existing or freshly allocated local slot for pattern variable `name`.
    ///
    /// # Arguments
    /// * `name` - Variable identifier.
    /// * `var_slots` - Active pattern variable table.
    ///
    /// # Returns
    /// Local slot index.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if the active function stack is empty.
    fn get_or_alloc_pat_slot(
        &mut self,
        name: &str,
        var_slots: &mut BTreeMap<String, u16>,
    ) -> OlangResult<u16> {
        if let Some(&existing) = var_slots.get(name) {
            return Ok(existing);
        }
        let slot = self.cur()?.alloc_local(Some(name));
        var_slots.insert(name.to_owned(), slot);
        Ok(slot)
    }

    /// Compiles an [`ExprId`] leaving exactly one [`crate::vm::VmValue`] on the operand stack.
    ///
    /// # Arguments
    /// * `expr_id` - Surface expression handle.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on AST lookup or lowering errors.
    fn compile_expr(&mut self, expr_id: ExprId) -> OlangResult<()> {
        let node = self.arena.get(expr_id)?;
        self.set_span(node.span);
        match &node.kind {
            Expr::Ident(qid) => self.compile_ident_expr(qid),
            Expr::Constant(c) => {
                let idx = self.add_const(lower_constant(c));
                self.cur()?.emit(Instr::Const(idx));
                Ok(())
            }
            Expr::Let {
                rec_flag,
                bindings,
                body,
            } => {
                self.cur()?.scopes.push(BTreeMap::new());
                let _ = self.compile_let_group(*rec_flag, bindings)?;
                self.compile_expr(*body)?;
                let _ = self.cur()?.scopes.pop();
                Ok(())
            }
            Expr::LetOp {
                let_op,
                first,
                ands,
                body,
            } => self.compile_let_op(let_op, first, ands, *body),
            Expr::LetLocalItem { item, body } => self.compile_let_local_item(item, *body),
            Expr::Function(fexpr) => self.compile_function_expr(fexpr),
            Expr::Apply { func, args } => self.compile_apply(*func, args),
            Expr::Match { scrutinee, arms } => self.compile_match(*scrutinee, arms),
            Expr::Try { body, arms } => self.compile_try(*body, arms),
            Expr::Tuple(items) => self.compile_tuple_expr(items),
            Expr::Construct { ctor, arg } => self.compile_construct(ctor, *arg),
            Expr::PolyVariant { tag, arg } => self.compile_poly_variant_expr(tag.as_str(), *arg),
            Expr::Record { base, fields } => self.compile_record_expr(*base, fields),
            Expr::Field { base, field } => self.compile_field_get(*base, field.name.as_str()),
            Expr::SetField { base, field, value } => {
                self.compile_field_set(*base, field.name.as_str(), *value)
            }
            Expr::Index {
                base,
                indices,
                assign,
                ..
            } => self.compile_index_expr(*base, indices, *assign),
            Expr::Array { elems, .. } => self.compile_array_expr(elems),
            Expr::IfThenElse {
                cond,
                then_br,
                else_br,
            } => self.compile_if(*cond, *then_br, *else_br),
            Expr::Sequence { first, second } => {
                self.compile_expr(*first)?;
                self.cur()?.emit(Instr::Pop);
                self.compile_expr(*second)
            }
            Expr::While { cond, body } => self.compile_while(*cond, *body),
            Expr::For {
                var,
                start,
                dir,
                finish,
                body,
            } => self.compile_for(var.as_ref(), *start, *dir, *finish, *body),
            Expr::Constraint { expr, .. }
            | Expr::Coerce { expr, .. }
            | Expr::Attributed { expr, .. } => self.compile_expr(*expr),
            Expr::PackModule { expr, .. } => self.compile_mod_expr(*expr),
            Expr::Assert(cond) => self.compile_assert(*cond),
            Expr::Lazy(inner) => self.compile_lazy(*inner),
            Expr::AtomicLoc { base, field } => self.compile_atomic_loc(*base, field.name.as_str()),
            Expr::ImmediateObject(obj_body) => self.compile_immediate_object(obj_body),
            Expr::SendMethod { recv, method_name } => {
                self.compile_field_get(*recv, method_name.as_str())
            }
            Expr::NewInstance(_) | Expr::SetInstVar { .. } | Expr::CloneObject(_) => Err(bc_err(
                &self.source_file,
                "class hierarchy OOP expressions require native lowering",
            )),
            Expr::Extension { name, .. } => Err(bc_err(
                &self.source_file,
                format!("uninterpreted expression extension '[%{}]'", name.as_str()),
            )),
        }
    }

    /// Compiles a tuple expression `(e1, ..., eN)`.
    ///
    /// # Arguments
    /// * `items` - Tuple element slice.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_tuple_expr(
        &mut self,
        items: &[(Option<olang_types::compiler::LabelIdent>, ExprId)],
    ) -> OlangResult<()> {
        for (_, eid) in items {
            self.compile_expr(*eid)?;
        }
        let n = u16::try_from(items.len()).unwrap_or(u16::MAX);
        self.cur()?.emit(Instr::MakeTuple(n));
        Ok(())
    }

    /// Compiles a polymorphic variant `` `Tag `` or `` `Tag arg ``.
    ///
    /// # Arguments
    /// * `tag` - Variant tag identifier.
    /// * `arg` - Optional payload [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_poly_variant_expr(&mut self, tag: &str, arg: Option<ExprId>) -> OlangResult<()> {
        let t_idx = self.add_str(&format!("`{tag}"));
        if let Some(a) = arg {
            self.compile_expr(a)?;
            self.cur()?.emit(Instr::MakeVariantUnary(t_idx));
        } else {
            self.cur()?.emit(Instr::MakeVariantNullary(t_idx));
        }
        Ok(())
    }

    /// Compiles field or method access `base.field` / `recv#method`.
    ///
    /// # Arguments
    /// * `base` - Record or object expression.
    /// * `field_name` - Field or method identifier.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_field_get(&mut self, base: ExprId, field_name: &str) -> OlangResult<()> {
        self.compile_expr(base)?;
        let fidx = self.add_str(field_name);
        self.cur()?.emit(Instr::GetField(fidx));
        Ok(())
    }

    /// Compiles mutable record field assignment `base.field <- value`.
    ///
    /// # Arguments
    /// * `base` - Record expression.
    /// * `field_name` - Field identifier.
    /// * `value` - Assigned value expression.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_field_set(
        &mut self,
        base: ExprId,
        field_name: &str,
        value: ExprId,
    ) -> OlangResult<()> {
        self.compile_expr(base)?;
        self.compile_expr(value)?;
        let fidx = self.add_str(field_name);
        self.cur()?.emit(Instr::SetField(fidx));
        Ok(())
    }

    /// Compiles array literal `[| e1; ...; eN |]`.
    ///
    /// # Arguments
    /// * `elems` - Element expression slice.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_array_expr(&mut self, elems: &[ExprId]) -> OlangResult<()> {
        for &eid in elems {
            self.compile_expr(eid)?;
        }
        let n = u16::try_from(elems.len()).unwrap_or(u16::MAX);
        self.cur()?.emit(Instr::MakeArray(n));
        Ok(())
    }

    /// Compiles OCaml 5.5 `[%atomic.loc base.field]`.
    ///
    /// # Arguments
    /// * `base` - Record expression.
    /// * `field_name` - Atomic field name.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_atomic_loc(&mut self, base: ExprId, field_name: &str) -> OlangResult<()> {
        self.compile_expr(base)?;
        let f_c = self.add_str(field_name);
        self.cur()?.emit(Instr::Const(f_c));
        self.cur()?.emit(Instr::MakeTuple(2));
        Ok(())
    }

    /// Compiles an identifier expression (`x` or `M.N.x`).
    ///
    /// # Arguments
    /// * `qid` - Qualified value identifier.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_ident_expr(&mut self, qid: &QualIdent<ValueName>) -> OlangResult<()> {
        let name = value_name_key(&qid.name);
        if let Some(mp) = &qid.module_path {
            self.compile_mod_path(mp)?;
            let fidx = self.add_str(&name);
            self.cur()?.emit(Instr::GetField(fidx));
            Ok(())
        } else {
            self.emit_load_var(&name)
        }
    }

    /// Compiles `let* p1 = e1 and* p2 = e2 in body` via binding-operator desugaring.
    ///
    /// # Arguments
    /// * `let_op` - Primary binding operator (`"let*"`).
    /// * `first` - First binding clause.
    /// * `ands` - Additional `(and_op, clause)` pairs.
    /// * `body` - Continuation body [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_let_op(
        &mut self,
        let_op: &str,
        first: &olang_syntax::ast::LetOpBinding,
        ands: &[(String, olang_syntax::ast::LetOpBinding)],
        body: ExprId,
    ) -> OlangResult<()> {
        self.emit_load_var(let_op)?;
        self.compile_binding_rhs(None, &first.params, first.expr)?;
        for (and_op, ab) in ands {
            let tmp_lhs = self.cur()?.alloc_local(None);
            self.cur()?.emit(Instr::StoreLocal(tmp_lhs));
            self.emit_load_var(and_op)?;
            self.cur()?.emit(Instr::LoadLocal(tmp_lhs));
            self.compile_binding_rhs(None, &ab.params, ab.expr)?;
            self.cur()?.emit(Instr::Call(2));
        }
        let line = self.cur()?.current_line;
        let fid = self.begin_function("<letop>", 1, line);
        let arg_slot = self.cur()?.alloc_local(None);
        self.cur()?.emit(Instr::LoadLocal(arg_slot));
        if ands.is_empty() {
            let _ = self.bind_irrefutable_or_checked_pat(first.pat)?;
        } else {
            let mut cur_pats = vec![first.pat];
            for (_, ab) in ands {
                cur_pats.push(ab.pat);
            }
            let mut var_slots = BTreeMap::new();
            let mut nested = self.lower_pattern(first.pat, &mut var_slots)?;
            for &p in cur_pats.get(1..).unwrap_or(&[]) {
                let rhs_p = self.lower_pattern(p, &mut var_slots)?;
                nested = BcPattern::Tuple(vec![nested, rhs_p]);
            }
            let pidx = self.alloc_bc_pattern(nested)?;
            let try_pc = self.cur()?.emit(Instr::TryMatch {
                pat_idx: pidx,
                fail_pc: 0,
            });
            let ok_j = self.cur()?.emit(Instr::Jump(0));
            let f_pc = self.cur()?.next_pc();
            self.cur()?.patch_jump(try_pc, f_pc);
            self.emit_raise_match_failure()?;
            let d_pc = self.cur()?.next_pc();
            self.cur()?.patch_jump(ok_j, d_pc);
            for (vname, slot) in var_slots {
                self.cur()?.bind_in_scope(vname, slot, VarFlavor::Direct);
            }
        }
        self.compile_expr(body)?;
        self.cur()?.emit(Instr::Return);
        let (_, caps) = self.end_function();
        self.emit_closure_creation(fid, &caps)?;
        self.cur()?.emit(Instr::Call(2));
        Ok(())
    }

    /// Compiles OCaml 5.5 `let <local_item> in body`.
    ///
    /// # Arguments
    /// * `item` - Local declaration item.
    /// * `body` - Continuation expression.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_let_local_item(&mut self, item: &LocalDeclItem, body: ExprId) -> OlangResult<()> {
        match item {
            LocalDeclItem::Module(mb) => {
                self.cur()?.scopes.push(BTreeMap::new());
                let mut unused = Vec::new();
                self.compile_module_binding(mb, StructTarget::NestedModule, &mut unused)?;
                self.compile_expr(body)?;
                let _ = self.cur()?.scopes.pop();
                Ok(())
            }
            LocalDeclItem::Open { expr, .. } => {
                self.compile_mod_expr(*expr)?;
                self.cur()?.emit(Instr::OpenModule);
                self.compile_expr(body)
            }
            LocalDeclItem::Type { .. }
            | LocalDeclItem::ModuleType { .. }
            | LocalDeclItem::Class(_)
            | LocalDeclItem::ClassType(_)
            | LocalDeclItem::Exception(_) => self.compile_expr(body),
        }
    }

    /// Compiles `fun params -> body` or `function | arms`.
    ///
    /// # Arguments
    /// * `fexpr` - Surface [`FunctionExpr`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_function_expr(&mut self, fexpr: &FunctionExpr) -> OlangResult<()> {
        match fexpr {
            FunctionExpr::Fun { params, body, .. } => self.compile_binding_rhs(None, params, *body),
            FunctionExpr::Cases(arms) => {
                let line = self.cur()?.current_line;
                let fid = self.begin_function("<function>", 1, line);
                let arg_slot = self.cur()?.alloc_local(None);
                self.compile_value_match_arms(arg_slot, arms, None)?;
                self.cur()?.emit(Instr::Return);
                let (_, caps) = self.end_function();
                self.emit_closure_creation(fid, &caps)
            }
        }
    }

    /// Compiles function/operator application `func arg1 ... argN`.
    ///
    /// Specializes short-circuiting `&&` / `||` and unshadowed primitive operators directly to
    /// inline VM instructions while supporting arbitrary higher-order curried calls.
    ///
    /// # Arguments
    /// * `func_id` - Callee [`ExprId`].
    /// * `args` - Non-empty [`CallArg`] slice.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_apply(&mut self, func_id: ExprId, args: &[CallArg]) -> OlangResult<()> {
        let prim_name = self.arena.get(func_id).ok().and_then(|fnode| {
            if let Expr::Ident(qid) = &fnode.kind
                && qid.module_path.is_none()
            {
                Some(value_name_key(&qid.name))
            } else {
                None
            }
        });
        if let Some(op_name) = prim_name
            && !self.is_lexically_bound(&op_name)
            && self.try_compile_prim_apply(&op_name, args)?
        {
            return Ok(());
        }
        self.compile_expr(func_id)?;
        let callee_slot = self.cur()?.alloc_local(None);
        self.cur()?.emit(Instr::StoreLocal(callee_slot));

        let mut eval_args: Vec<(ParamLabel, u16)> = Vec::with_capacity(args.len());
        for arg in args {
            self.compile_expr(arg.expr)?;
            let s = self.cur()?.alloc_local(None);
            self.cur()?.emit(Instr::StoreLocal(s));
            eval_args.push((arg.label.clone(), s));
        }

        self.cur()?.emit(Instr::LoadLocal(callee_slot));
        let pushed_count = self.emit_reordered_call_args(func_id, eval_args)?;
        let arg_count = u16::try_from(pushed_count).unwrap_or(1);
        self.cur()?.emit(Instr::Call(arg_count));
        Ok(())
    }

    /// Pushes evaluated call-site arguments in formal parameter order, inserting `Some` / `None`
    /// for OCaml optional parameters (`?lbl`) according to `func_id`'s inferred [`Ty`].
    ///
    /// # Arguments
    /// * `func_id` - Callee [`ExprId`].
    /// * `remaining` - Evaluated `(ParamLabel, local_slot)` arguments in source order.
    ///
    /// # Returns
    /// Total runtime argument count pushed onto the stack.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if the active function stack is empty.
    fn emit_reordered_call_args(
        &mut self,
        func_id: ExprId,
        mut remaining: Vec<(ParamLabel, u16)>,
    ) -> OlangResult<usize> {
        let had_nolabel = remaining
            .iter()
            .any(|(l, _)| matches!(l, ParamLabel::Nolabel));
        let mut cur_ty = self.typed.expr_types.get(&func_id).copied();
        let mut pushed: usize = 0;
        let some_idx = self.add_str("Some");
        let none_idx = self.add_str("None");

        while !remaining.is_empty() {
            let ArgStepOutcome::Emitted(next) =
                self.step_reordered_arg(cur_ty, &mut remaining, some_idx, none_idx)?
            else {
                break;
            };
            pushed = pushed.saturating_add(1);
            cur_ty = next;
        }
        for (_, slot) in remaining {
            self.cur()?.emit(Instr::LoadLocal(slot));
            pushed = pushed.saturating_add(1);
        }
        if had_nolabel {
            while let Some(t) = cur_ty {
                let p = self.typed.arena.peel_aliases_and_links(t);
                if let Ok(Ty::Arrow {
                    label: ParamLabel::Optional(_),
                    codomain,
                    ..
                }) = self.typed.arena.get(p)
                {
                    let next_cod = *codomain;
                    self.cur()?.emit(Instr::MakeVariantNullary(none_idx));
                    pushed = pushed.saturating_add(1);
                    cur_ty = Some(next_cod);
                } else {
                    break;
                }
            }
        }
        Ok(pushed)
    }

    /// Consumes and emits one argument step in formal parameter order against `cur_ty`.
    ///
    /// # Arguments
    /// * `cur_ty` - Optional active arrow [`olang_sema::types::TypeId`].
    /// * `remaining` - Unconsumed `(ParamLabel, local_slot)` arguments.
    /// * `some_idx` - Constant pool index for `"Some"`.
    /// * `none_idx` - Constant pool index for `"None"`.
    ///
    /// # Returns
    /// `Ok(Some(next_ty))` if one runtime argument was emitted, or `Ok(None)` when partial application pauses.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if the active function stack is empty.
    fn step_reordered_arg(
        &mut self,
        cur_ty: Option<olang_sema::types::TypeId>,
        remaining: &mut Vec<(ParamLabel, u16)>,
        some_idx: u32,
        none_idx: u32,
    ) -> OlangResult<ArgStepOutcome> {
        let peeled = cur_ty.map(|t| self.typed.arena.peel_aliases_and_links(t));
        let ty_node = peeled.and_then(|t| self.typed.arena.get(t).ok().cloned());
        if let Some(Ty::Arrow {
            label: ParamLabel::Optional(opt_lbl),
            codomain,
            ..
        }) = ty_node
        {
            if let Some(pos) = remaining.iter().position(|(l, _)| match l {
                ParamLabel::Labeled(k) | ParamLabel::Optional(k) => k == &opt_lbl,
                ParamLabel::Nolabel => false,
            }) {
                let (lbl, slot) = remaining.remove(pos);
                self.cur()?.emit(Instr::LoadLocal(slot));
                if matches!(lbl, ParamLabel::Labeled(_)) {
                    self.cur()?.emit(Instr::MakeVariantUnary(some_idx));
                }
                return Ok(ArgStepOutcome::Emitted(Some(codomain)));
            }
            if remaining
                .iter()
                .any(|(l, _)| matches!(l, ParamLabel::Nolabel))
            {
                self.cur()?.emit(Instr::MakeVariantNullary(none_idx));
                return Ok(ArgStepOutcome::Emitted(Some(codomain)));
            }
            return Ok(ArgStepOutcome::Paused);
        }
        if let Some(Ty::Arrow {
            label: ParamLabel::Labeled(req_lbl),
            codomain,
            ..
        }) = ty_node
        {
            let pos = remaining
                .iter()
                .position(|(l, _)| matches!(l, ParamLabel::Labeled(k) if k == &req_lbl))
                .unwrap_or(0);
            let (_, slot) = remaining.remove(pos);
            self.cur()?.emit(Instr::LoadLocal(slot));
            return Ok(ArgStepOutcome::Emitted(Some(codomain)));
        }
        if let Some(Ty::Arrow {
            label: ParamLabel::Nolabel,
            codomain,
            ..
        }) = ty_node
        {
            let pos = remaining
                .iter()
                .position(|(l, _)| matches!(l, ParamLabel::Nolabel))
                .unwrap_or(0);
            let (_, slot) = remaining.remove(pos);
            self.cur()?.emit(Instr::LoadLocal(slot));
            return Ok(ArgStepOutcome::Emitted(Some(codomain)));
        }
        let next_cod = if let Some(Ty::ModArrow { codomain, .. }) = ty_node {
            Some(codomain)
        } else {
            None
        };
        let (_, slot) = remaining.remove(0);
        self.cur()?.emit(Instr::LoadLocal(slot));
        Ok(ArgStepOutcome::Emitted(next_cod))
    }

    /// Attempts inline instruction emission for unshadowed unary/binary stdlib operators.
    ///
    /// # Arguments
    /// * `op_name` - Unqualified operator or primitive name.
    /// * `args` - Call arguments.
    ///
    /// # Returns
    /// `Ok(true)` if handled inline, `Ok(false)` to fall back to general [`Instr::Call`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on operand compilation failure.
    fn try_compile_prim_apply(&mut self, op_name: &str, args: &[CallArg]) -> OlangResult<bool> {
        if let [only] = args
            && matches!(only.label, ParamLabel::Nolabel)
        {
            return self.try_compile_unary_prim(op_name, only.expr);
        }
        if let [lhs, rhs] = args
            && matches!(lhs.label, ParamLabel::Nolabel)
            && matches!(rhs.label, ParamLabel::Nolabel)
        {
            return self.try_compile_binary_prim(op_name, lhs.expr, rhs.expr);
        }
        Ok(false)
    }

    /// Attempts inline lowering for unary operators (`~-`, `~-.`, `~+`, `~+.`, `not`, `!`, `ref`, `raise`).
    ///
    /// # Arguments
    /// * `op_name` - Operator name.
    /// * `arg` - Operand [`ExprId`].
    ///
    /// # Returns
    /// `Ok(true)` if lowered inline.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on operand lowering failure.
    fn try_compile_unary_prim(&mut self, op_name: &str, arg: ExprId) -> OlangResult<bool> {
        match op_name {
            "~-" => {
                let is_float = self
                    .typed
                    .expr_types
                    .get(&arg)
                    .map(|&t| self.typed.arena.peel_aliases_and_links(t))
                    .and_then(|p| self.typed.arena.get(p).ok())
                    .is_some_and(|ty| matches!(ty, Ty::Prim(PrimTy::Float)));
                self.compile_expr(arg)?;
                let op = if is_float {
                    UnaryOp::NegFloat
                } else {
                    UnaryOp::NegInt
                };
                self.cur()?.emit(Instr::UnaryOp(op));
            }
            "~-." => {
                self.compile_expr(arg)?;
                self.cur()?.emit(Instr::UnaryOp(UnaryOp::NegFloat));
            }
            "~+" | "~+." => {
                self.compile_expr(arg)?;
            }
            "not" => {
                self.compile_expr(arg)?;
                self.cur()?.emit(Instr::UnaryOp(UnaryOp::BoolNot));
            }
            "!" => {
                let c_idx = self.add_str("contents");
                self.compile_expr(arg)?;
                self.cur()?.emit(Instr::GetField(c_idx));
            }
            "ref" => {
                let c_idx = self.add_str("contents");
                self.cur()?.emit(Instr::Const(c_idx));
                self.compile_expr(arg)?;
                self.cur()?.emit(Instr::MakeRecord(1));
            }
            "raise" | "raise_notrace" => {
                self.compile_expr(arg)?;
                self.cur()?.emit(Instr::Raise);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Attempts inline lowering for short-circuiting `&&` / `||` and binary primitive operators.
    ///
    /// # Arguments
    /// * `op_name` - Binary operator key.
    /// * `lhs` - Left operand [`ExprId`].
    /// * `rhs` - Right operand [`ExprId`].
    ///
    /// # Returns
    /// `Ok(true)` if lowered inline.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on operand lowering failure.
    fn try_compile_binary_prim(
        &mut self,
        op_name: &str,
        lhs: ExprId,
        rhs: ExprId,
    ) -> OlangResult<bool> {
        if op_name == "&&" {
            self.compile_expr(lhs)?;
            let jf = self.cur()?.emit(Instr::JumpIfFalse(0));
            self.compile_expr(rhs)?;
            let jend = self.cur()?.emit(Instr::Jump(0));
            let false_pc = self.cur()?.next_pc();
            self.cur()?.patch_jump(jf, false_pc);
            let fc = self.add_const(BcConst::Bool(false));
            self.cur()?.emit(Instr::Const(fc));
            let end_pc = self.cur()?.next_pc();
            self.cur()?.patch_jump(jend, end_pc);
            return Ok(true);
        }
        if op_name == "||" {
            self.compile_expr(lhs)?;
            let jf = self.cur()?.emit(Instr::JumpIfFalse(0));
            let tc = self.add_const(BcConst::Bool(true));
            self.cur()?.emit(Instr::Const(tc));
            let jend = self.cur()?.emit(Instr::Jump(0));
            let rhs_pc = self.cur()?.next_pc();
            self.cur()?.patch_jump(jf, rhs_pc);
            self.compile_expr(rhs)?;
            let end_pc = self.cur()?.next_pc();
            self.cur()?.patch_jump(jend, end_pc);
            return Ok(true);
        }
        if op_name == ":=" {
            let c_idx = self.add_str("contents");
            self.compile_expr(lhs)?;
            self.compile_expr(rhs)?;
            self.cur()?.emit(Instr::SetField(c_idx));
            return Ok(true);
        }
        if op_name == "|>" {
            self.compile_expr(rhs)?;
            self.compile_expr(lhs)?;
            self.cur()?.emit(Instr::Call(1));
            return Ok(true);
        }
        if op_name == "@@" {
            self.compile_expr(lhs)?;
            self.compile_expr(rhs)?;
            self.cur()?.emit(Instr::Call(1));
            return Ok(true);
        }
        let Some(bop) = map_binary_op(op_name) else {
            return Ok(false);
        };
        self.compile_expr(lhs)?;
        self.compile_expr(rhs)?;
        self.cur()?.emit(Instr::BinaryOp(bop));
        Ok(true)
    }

    /// Compiles `match scrutinee with | arms` (supporting normal, `exception`, and 5.3 `effect` arms).
    ///
    /// # Arguments
    /// * `scrutinee` - Scrutinee [`ExprId`].
    /// * `arms` - Ordered [`MatchArm`] slice.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_match(&mut self, scrutinee: ExprId, arms: &[MatchArm]) -> OlangResult<()> {
        let mut val_arms = Vec::new();
        let mut exn_arms = Vec::new();
        let mut eff_arms = Vec::new();
        for arm in arms {
            let pnode = self.arena.get(arm.pat)?;
            match &pnode.kind {
                Pattern::Exception(inner_p) => {
                    exn_arms.push(MatchArm {
                        pat: *inner_p,
                        guard: arm.guard,
                        rhs: arm.rhs.clone(),
                        span: arm.span,
                    });
                }
                Pattern::Effect { .. } => eff_arms.push(arm.clone()),
                Pattern::Any
                | Pattern::Var(_)
                | Pattern::Alias { .. }
                | Pattern::Constant(_)
                | Pattern::Interval { .. }
                | Pattern::Tuple { .. }
                | Pattern::Construct { .. }
                | Pattern::PolyVariant { .. }
                | Pattern::Record { .. }
                | Pattern::Array { .. }
                | Pattern::Or { .. }
                | Pattern::Constraint { .. }
                | Pattern::TypeDispatch(_)
                | Pattern::Lazy(_)
                | Pattern::UnpackModule { .. }
                | Pattern::Open { .. } => val_arms.push(arm.clone()),
            }
        }
        if !eff_arms.is_empty() {
            return self.compile_effect_match(scrutinee, &val_arms, &exn_arms, &eff_arms);
        }
        if exn_arms.is_empty() {
            self.compile_expr(scrutinee)?;
            let scrut_slot = self.cur()?.alloc_local(None);
            self.cur()?.emit(Instr::StoreLocal(scrut_slot));
            return self.compile_value_match_arms(scrut_slot, &val_arms, None);
        }
        let trap_pc = self.cur()?.emit(Instr::PushTrap(0));
        self.compile_expr(scrutinee)?;
        self.cur()?.emit(Instr::PopTrap);
        let scrut_slot = self.cur()?.alloc_local(None);
        self.cur()?.emit(Instr::StoreLocal(scrut_slot));
        self.compile_value_match_arms(scrut_slot, &val_arms, None)?;
        let done_jmp = self.cur()?.emit(Instr::Jump(0));
        let exn_pc = self.cur()?.next_pc();
        self.cur()?.patch_jump(trap_pc, exn_pc);
        let exn_slot = self.cur()?.alloc_local(None);
        self.cur()?.emit(Instr::StoreLocal(exn_slot));
        self.compile_value_match_arms(exn_slot, &exn_arms, Some(exn_slot))?;
        let end_pc = self.cur()?.next_pc();
        self.cur()?.patch_jump(done_jmp, end_pc);
        Ok(())
    }

    /// Compiles OCaml 5.3/5.5 `match scrutinee with | val_arms | exception exn_arms | effect eff_arms`.
    ///
    /// Lowers the 4 handler components `(body_thunk, retc, exnc, effc)` and emits [`Instr::HandleEffects`].
    ///
    /// # Arguments
    /// * `scrutinee` - Delimited computation [`ExprId`].
    /// * `val_arms` - Value return arms.
    /// * `exn_arms` - Exception handler arms.
    /// * `eff_arms` - Deep effect handler arms (`effect eff_pat, cont_pat -> rhs`).
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_effect_match(
        &mut self,
        scrutinee: ExprId,
        val_arms: &[MatchArm],
        exn_arms: &[MatchArm],
        eff_arms: &[MatchArm],
    ) -> OlangResult<()> {
        let line = self.cur()?.current_line;
        // 1. body_thunk: fun () -> scrutinee
        let body_fid = self.begin_function("<eff_body>", 1, line);
        let _ = self.cur()?.alloc_local(None);
        self.compile_expr(scrutinee)?;
        self.cur()?.emit(Instr::Return);
        let (_, body_caps) = self.end_function();
        self.emit_closure_creation(body_fid, &body_caps)?;

        // 2. retc: fun v -> match v with val_arms
        let ret_fid = self.begin_function("<eff_retc>", 1, line);
        let v_slot = self.cur()?.alloc_local(None);
        if val_arms.is_empty() {
            self.cur()?.emit(Instr::LoadLocal(v_slot));
        } else {
            self.compile_value_match_arms(v_slot, val_arms, None)?;
        }
        self.cur()?.emit(Instr::Return);
        let (_, ret_caps) = self.end_function();
        self.emit_closure_creation(ret_fid, &ret_caps)?;

        // 3. exnc: fun exn -> match exn with exn_arms | _ -> raise exn
        let exn_fid = self.begin_function("<eff_exnc>", 1, line);
        let e_slot = self.cur()?.alloc_local(None);
        self.compile_value_match_arms(e_slot, exn_arms, Some(e_slot))?;
        self.cur()?.emit(Instr::Return);
        let (_, exn_caps) = self.end_function();
        self.emit_closure_creation(exn_fid, &exn_caps)?;

        // 4. effc: fun eff k -> match (eff, k) with | eff_arm -> Some rhs | _ -> None
        let eff_fid = self.begin_function("<eff_effc>", 2, line);
        let eff_slot = self.cur()?.alloc_local(None);
        let k_slot = self.cur()?.alloc_local(None);
        self.cur()?.emit(Instr::LoadLocal(eff_slot));
        self.cur()?.emit(Instr::LoadLocal(k_slot));
        self.cur()?.emit(Instr::MakeTuple(2));
        let pair_slot = self.cur()?.alloc_local(None);
        self.cur()?.emit(Instr::StoreLocal(pair_slot));
        self.compile_effc_arms(pair_slot, eff_arms)?;
        self.cur()?.emit(Instr::Return);
        let (_, eff_caps) = self.end_function();
        self.emit_closure_creation(eff_fid, &eff_caps)?;

        self.cur()?.emit(Instr::HandleEffects);
        Ok(())
    }

    /// Compiles `effc` arms returning `Some rhs` on match or `None` to forward unhandled effects.
    ///
    /// # Arguments
    /// * `pair_slot` - Local slot holding `(eff_val, cont_val)`.
    /// * `eff_arms` - Effect handler arms.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_effc_arms(&mut self, pair_slot: u16, eff_arms: &[MatchArm]) -> OlangResult<()> {
        let some_idx = self.add_str("Some");
        let none_idx = self.add_str("None");
        let mut end_jumps = Vec::with_capacity(eff_arms.len());
        for arm in eff_arms {
            self.set_span(arm.span);
            let mut var_slots = BTreeMap::new();
            let bc_pat = self.lower_pattern(arm.pat, &mut var_slots)?;
            let pidx = self.alloc_bc_pattern(bc_pat)?;
            self.cur()?.emit(Instr::LoadLocal(pair_slot));
            let fail_jmp = self.cur()?.emit(Instr::TryMatch {
                pat_idx: pidx,
                fail_pc: 0,
            });
            self.cur()?.scopes.push(BTreeMap::new());
            for (vname, slot) in var_slots {
                self.cur()?.bind_in_scope(vname, slot, VarFlavor::Direct);
            }
            let guard_jmp = if let Some(g) = arm.guard {
                self.compile_expr(g)?;
                Some(self.cur()?.emit(Instr::JumpIfFalse(0)))
            } else {
                None
            };
            match &arm.rhs {
                MatchRhs::Expr(rhs_e) => self.compile_expr(*rhs_e)?,
                MatchRhs::RefutationDot => self.emit_raise_match_failure()?,
            }
            self.cur()?.emit(Instr::MakeVariantUnary(some_idx));
            let _ = self.cur()?.scopes.pop();
            end_jumps.push(self.cur()?.emit(Instr::Jump(0)));
            let next_arm_pc = self.cur()?.next_pc();
            self.cur()?.patch_jump(fail_jmp, next_arm_pc);
            if let Some(gj) = guard_jmp {
                self.cur()?.patch_jump(gj, next_arm_pc);
            }
        }
        self.cur()?.emit(Instr::MakeVariantNullary(none_idx));
        let done_pc = self.cur()?.next_pc();
        for j in end_jumps {
            self.cur()?.patch_jump(j, done_pc);
        }
        Ok(())
    }

    /// Compiles `try body with | arms`.
    ///
    /// # Arguments
    /// * `body` - Protected [`ExprId`].
    /// * `arms` - Exception [`MatchArm`]s.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_try(&mut self, body: ExprId, arms: &[MatchArm]) -> OlangResult<()> {
        let trap_pc = self.cur()?.emit(Instr::PushTrap(0));
        self.compile_expr(body)?;
        self.cur()?.emit(Instr::PopTrap);
        let done_jmp = self.cur()?.emit(Instr::Jump(0));
        let handler_pc = self.cur()?.next_pc();
        self.cur()?.patch_jump(trap_pc, handler_pc);
        let exn_slot = self.cur()?.alloc_local(None);
        self.cur()?.emit(Instr::StoreLocal(exn_slot));
        self.compile_value_match_arms(exn_slot, arms, Some(exn_slot))?;
        let end_pc = self.cur()?.next_pc();
        self.cur()?.patch_jump(done_jmp, end_pc);
        Ok(())
    }

    /// Compiles sequential value/exception [`MatchArm`]s against `scrut_slot`.
    ///
    /// When `reraise_slot` is `Some(slot)`, re-raises `slot` on fallthrough; otherwise raises `Match_failure`.
    ///
    /// # Arguments
    /// * `scrut_slot` - Local slot holding the scrutinee value.
    /// * `arms` - Match arms to test.
    /// * `reraise_slot` - Optional exception slot to re-raise if no arm matches.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_value_match_arms(
        &mut self,
        scrut_slot: u16,
        arms: &[MatchArm],
        reraise_slot: Option<u16>,
    ) -> OlangResult<()> {
        let mut end_jumps = Vec::with_capacity(arms.len());
        for arm in arms {
            self.set_span(arm.span);
            if self.pattern_contains_lazy(arm.pat) {
                self.cur()?.emit(Instr::LoadLocal(scrut_slot));
                self.cur()?.emit(Instr::ForceLazy);
                self.cur()?.emit(Instr::StoreLocal(scrut_slot));
            }
            let mut var_slots = BTreeMap::new();
            let bc_pat = self.lower_pattern(arm.pat, &mut var_slots)?;
            let pidx = self.alloc_bc_pattern(bc_pat)?;
            self.cur()?.emit(Instr::LoadLocal(scrut_slot));
            let fail_jmp = self.cur()?.emit(Instr::TryMatch {
                pat_idx: pidx,
                fail_pc: 0,
            });
            self.cur()?.scopes.push(BTreeMap::new());
            for (vname, slot) in var_slots {
                self.cur()?.bind_in_scope(vname, slot, VarFlavor::Direct);
            }
            let guard_jmp = if let Some(g) = arm.guard {
                self.compile_expr(g)?;
                Some(self.cur()?.emit(Instr::JumpIfFalse(0)))
            } else {
                None
            };
            match &arm.rhs {
                MatchRhs::Expr(rhs_e) => self.compile_expr(*rhs_e)?,
                MatchRhs::RefutationDot => self.emit_raise_match_failure()?,
            }
            let _ = self.cur()?.scopes.pop();
            end_jumps.push(self.cur()?.emit(Instr::Jump(0)));
            let next_pc = self.cur()?.next_pc();
            self.cur()?.patch_jump(fail_jmp, next_pc);
            if let Some(gj) = guard_jmp {
                self.cur()?.patch_jump(gj, next_pc);
            }
        }
        if let Some(exn_s) = reraise_slot {
            self.cur()?.emit(Instr::LoadLocal(exn_s));
            self.cur()?.emit(Instr::Raise);
        } else {
            self.emit_raise_match_failure()?;
        }
        let done_pc = self.cur()?.next_pc();
        for j in end_jumps {
            self.cur()?.patch_jump(j, done_pc);
        }
        Ok(())
    }

    /// Checks whether `pat_id` is a top-level `lazy p` pattern requiring `ForceLazy`.
    ///
    /// # Arguments
    /// * `pat_id` - Pattern handle.
    ///
    /// # Returns
    /// `true` if `pat_id` is `Pattern::Lazy`.
    fn pattern_contains_lazy(&self, pat_id: PatId) -> bool {
        self.arena
            .get(pat_id)
            .is_ok_and(|n| matches!(n.kind, Pattern::Lazy(_)))
    }

    /// Compiles variant or list constructor application (`[]`, `h :: t`, `None`, `Some x`).
    ///
    /// # Arguments
    /// * `ctor` - [`ConstructorHead`].
    /// * `arg` - Optional payload [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_construct(
        &mut self,
        ctor: &ConstructorHead<ExprId>,
        arg: Option<ExprId>,
    ) -> OlangResult<()> {
        match ctor {
            ConstructorHead::Nil => {
                let idx = self.add_str("[]");
                self.cur()?.emit(Instr::MakeVariantNullary(idx));
            }
            ConstructorHead::Cons(hd, tl) => {
                let idx = self.add_str("::");
                self.compile_expr(*hd)?;
                self.compile_expr(*tl)?;
                self.cur()?.emit(Instr::MakeTuple(2));
                self.cur()?.emit(Instr::MakeVariantUnary(idx));
            }
            ConstructorHead::Named(qid) => {
                let idx = self.add_str(qid.name.as_str());
                if let Some(a) = arg {
                    self.compile_expr(a)?;
                    self.cur()?.emit(Instr::MakeVariantUnary(idx));
                } else {
                    self.cur()?.emit(Instr::MakeVariantNullary(idx));
                }
            }
        }
        Ok(())
    }

    /// Compiles record construction `{ f = v }` or functional update `{ base with f = v }`.
    ///
    /// # Arguments
    /// * `base` - Optional base record [`ExprId`].
    /// * `fields` - Field initializers.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_record_expr(
        &mut self,
        base: Option<ExprId>,
        fields: &[olang_syntax::ast::RecordExprField],
    ) -> OlangResult<()> {
        if let Some(b) = base {
            self.compile_expr(b)?;
        }
        for rf in fields {
            let fname = rf.field.name.as_str();
            let f_c = self.add_str(fname);
            self.cur()?.emit(Instr::Const(f_c));
            if let Some(val_e) = rf.value {
                self.compile_expr(val_e)?;
            } else {
                self.emit_load_var(fname)?;
            }
        }
        let n = u16::try_from(fields.len()).unwrap_or(u16::MAX);
        if base.is_some() {
            self.cur()?.emit(Instr::UpdateRecord(n));
        } else {
            self.cur()?.emit(Instr::MakeRecord(n));
        }
        Ok(())
    }

    /// Compiles `base.(i)` / `base.[i]` indexing and `base.(i) <- v` mutation.
    ///
    /// # Arguments
    /// * `base` - Container expression.
    /// * `indices` - Index expression slice.
    /// * `assign` - Optional assigned value expression.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_index_expr(
        &mut self,
        base: ExprId,
        indices: &[ExprId],
        assign: Option<ExprId>,
    ) -> OlangResult<()> {
        self.compile_expr(base)?;
        for &first_idx in indices.iter().take(1) {
            self.compile_expr(first_idx)?;
        }
        if let Some(rhs) = assign {
            self.compile_expr(rhs)?;
            self.cur()?.emit(Instr::ArraySet);
        } else {
            self.cur()?.emit(Instr::ArrayGet);
        }
        Ok(())
    }

    /// Compiles `if cond then then_br [else else_br]`.
    ///
    /// # Arguments
    /// * `cond` - Condition [`ExprId`].
    /// * `then_br` - `then` branch [`ExprId`].
    /// * `else_br` - Optional `else` branch [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_if(
        &mut self,
        cond: ExprId,
        then_br: ExprId,
        else_br: Option<ExprId>,
    ) -> OlangResult<()> {
        self.compile_expr(cond)?;
        let jf = self.cur()?.emit(Instr::JumpIfFalse(0));
        self.compile_expr(then_br)?;
        let jend = self.cur()?.emit(Instr::Jump(0));
        let else_pc = self.cur()?.next_pc();
        self.cur()?.patch_jump(jf, else_pc);
        if let Some(eb) = else_br {
            self.compile_expr(eb)?;
        } else {
            let uc = self.add_const(BcConst::Unit);
            self.cur()?.emit(Instr::Const(uc));
        }
        let end_pc = self.cur()?.next_pc();
        self.cur()?.patch_jump(jend, end_pc);
        Ok(())
    }

    /// Compiles `while cond do body done`.
    ///
    /// # Arguments
    /// * `cond` - Loop condition [`ExprId`].
    /// * `body` - Loop body [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_while(&mut self, cond: ExprId, body: ExprId) -> OlangResult<()> {
        let loop_pc = self.cur()?.next_pc();
        self.compile_expr(cond)?;
        let jf = self.cur()?.emit(Instr::JumpIfFalse(0));
        self.compile_expr(body)?;
        self.cur()?.emit(Instr::Pop);
        self.cur()?.emit(Instr::Jump(loop_pc));
        let end_pc = self.cur()?.next_pc();
        self.cur()?.patch_jump(jf, end_pc);
        let uc = self.add_const(BcConst::Unit);
        self.cur()?.emit(Instr::Const(uc));
        Ok(())
    }

    /// Compiles `for var = start to|downto finish do body done`.
    ///
    /// # Arguments
    /// * `var` - Optional loop index binder.
    /// * `start` - Start bound [`ExprId`].
    /// * `dir` - [`DirectionFlag`] (`Upto` vs `Downto`).
    /// * `finish` - End bound [`ExprId`].
    /// * `body` - Loop body [`ExprId`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_for(
        &mut self,
        var: Option<&olang_types::compiler::LowerIdent>,
        start: ExprId,
        dir: DirectionFlag,
        finish: ExprId,
        body: ExprId,
    ) -> OlangResult<()> {
        let vname = var.map(olang_types::compiler::LowerIdent::as_str);
        self.compile_expr(start)?;
        let idx_slot = self.cur()?.alloc_local(vname);
        self.cur()?.emit(Instr::StoreLocal(idx_slot));
        self.compile_expr(finish)?;
        let end_slot = self.cur()?.alloc_local(None);
        self.cur()?.emit(Instr::StoreLocal(end_slot));

        self.cur()?.scopes.push(BTreeMap::new());
        if let Some(vn) = vname {
            self.cur()?
                .bind_in_scope(vn.to_owned(), idx_slot, VarFlavor::Direct);
        }
        let loop_pc = self.cur()?.next_pc();
        self.cur()?.emit(Instr::LoadLocal(idx_slot));
        self.cur()?.emit(Instr::LoadLocal(end_slot));
        let cmp_op = match dir {
            DirectionFlag::Upto => BinaryOp::Le,
            DirectionFlag::Downto => BinaryOp::Ge,
        };
        self.cur()?.emit(Instr::BinaryOp(cmp_op));
        let jf = self.cur()?.emit(Instr::JumpIfFalse(0));

        self.compile_expr(body)?;
        self.cur()?.emit(Instr::Pop);

        let one_c = self.add_const(BcConst::Int(1));
        self.cur()?.emit(Instr::LoadLocal(idx_slot));
        self.cur()?.emit(Instr::Const(one_c));
        let step_op = match dir {
            DirectionFlag::Upto => BinaryOp::AddInt,
            DirectionFlag::Downto => BinaryOp::SubInt,
        };
        self.cur()?.emit(Instr::BinaryOp(step_op));
        self.cur()?.emit(Instr::StoreLocal(idx_slot));
        self.cur()?.emit(Instr::Jump(loop_pc));

        let done_pc = self.cur()?.next_pc();
        self.cur()?.patch_jump(jf, done_pc);
        let _ = self.cur()?.scopes.pop();
        let uc = self.add_const(BcConst::Unit);
        self.cur()?.emit(Instr::Const(uc));
        Ok(())
    }

    /// Compiles `assert cond` (raising `Assert_failure (file, line, 1)` on `false`).
    ///
    /// # Arguments
    /// * `cond` - Asserted boolean expression.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_assert(&mut self, cond: ExprId) -> OlangResult<()> {
        self.compile_expr(cond)?;
        let jf = self.cur()?.emit(Instr::JumpIfFalse(0));
        let uc = self.add_const(BcConst::Unit);
        self.cur()?.emit(Instr::Const(uc));
        let jend = self.cur()?.emit(Instr::Jump(0));
        let fail_pc = self.cur()?.next_pc();
        self.cur()?.patch_jump(jf, fail_pc);

        let line = i64::from(self.cur()?.current_line);
        let fc = self.add_const(BcConst::String(self.source_file.clone()));
        let lc = self.add_const(BcConst::Int(line));
        let cc = self.add_const(BcConst::Int(1));
        let tag = self.add_str("Assert_failure");
        self.cur()?.emit(Instr::Const(fc));
        self.cur()?.emit(Instr::Const(lc));
        self.cur()?.emit(Instr::Const(cc));
        self.cur()?.emit(Instr::MakeTuple(3));
        self.cur()?.emit(Instr::MakeVariantUnary(tag));
        self.cur()?.emit(Instr::Raise);

        let end_pc = self.cur()?.next_pc();
        self.cur()?.patch_jump(jend, end_pc);
        Ok(())
    }

    /// Compiles `lazy inner` into a 0-arg thunk wrapped in [`Instr::MakeLazy`].
    ///
    /// # Arguments
    /// * `inner` - Deferred expression.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_lazy(&mut self, inner: ExprId) -> OlangResult<()> {
        let line = self.cur()?.current_line;
        let fid = self.begin_function("<lazy>", 0, line);
        self.compile_expr(inner)?;
        self.cur()?.emit(Instr::Return);
        let (_, caps) = self.end_function();
        self.emit_closure_creation(fid, &caps)?;
        self.cur()?.emit(Instr::MakeLazy);
        Ok(())
    }

    /// Compiles an `object ... end` immediate object as a record of method closures and `val` cells.
    ///
    /// # Arguments
    /// * `obj_body` - Surface [`olang_syntax::ast::ObjectBody`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on lowering failure.
    fn compile_immediate_object(
        &mut self,
        obj_body: &olang_syntax::ast::ObjectBody,
    ) -> OlangResult<()> {
        self.cur()?.scopes.push(BTreeMap::new());
        for field in &obj_body.fields {
            if let ClassField::Val {
                name,
                init: Some(init_e),
                ..
            } = field
            {
                self.compile_expr(*init_e)?;
                let s = self.cur()?.alloc_local(Some(name.as_str()));
                self.cur()?.emit(Instr::StoreLocal(s));
                self.cur()?
                    .bind_in_scope(name.as_str().to_owned(), s, VarFlavor::Direct);
            }
        }
        let mut method_count: u16 = 0;
        for field in &obj_body.fields {
            if let ClassField::Method {
                name,
                params,
                body: Some(mbody),
                ..
            } = field
            {
                let k = self.add_str(name.as_str());
                self.cur()?.emit(Instr::Const(k));
                self.compile_binding_rhs(Some(name.as_str()), params, *mbody)?;
                method_count = method_count.saturating_add(1);
            }
        }
        let _ = self.cur()?.scopes.pop();
        self.cur()?.emit(Instr::MakeRecord(method_count));
        Ok(())
    }
}

/// Maps an OCaml infix operator string to its inline [`BinaryOp`], if direct.
///
/// # Arguments
/// * `op` - Unqualified operator identifier.
///
/// # Returns
/// `Some(BinaryOp)` for direct binary primitives, else `None`.
fn map_binary_op(op: &str) -> Option<BinaryOp> {
    match op {
        "+" => Some(BinaryOp::AddInt),
        "-" => Some(BinaryOp::SubInt),
        "*" => Some(BinaryOp::MulInt),
        "/" => Some(BinaryOp::DivInt),
        "mod" => Some(BinaryOp::ModInt),
        "land" => Some(BinaryOp::BitAnd),
        "lor" => Some(BinaryOp::BitOr),
        "lxor" => Some(BinaryOp::BitXor),
        "lsl" => Some(BinaryOp::Shl),
        "lsr" => Some(BinaryOp::Lshr),
        "asr" => Some(BinaryOp::Ashr),
        "+." => Some(BinaryOp::AddFloat),
        "-." => Some(BinaryOp::SubFloat),
        "*." => Some(BinaryOp::MulFloat),
        "/." => Some(BinaryOp::DivFloat),
        "**" => Some(BinaryOp::PowFloat),
        "^" => Some(BinaryOp::ConcatStr),
        "=" => Some(BinaryOp::Eq),
        "<>" => Some(BinaryOp::Ne),
        "<" => Some(BinaryOp::Lt),
        "<=" => Some(BinaryOp::Le),
        ">" => Some(BinaryOp::Gt),
        ">=" => Some(BinaryOp::Ge),
        "==" => Some(BinaryOp::PhysEq),
        "!=" => Some(BinaryOp::PhysNe),
        "compare" => Some(BinaryOp::Compare),
        _ => None,
    }
}

/// Converts a surface AST [`Constant`] into a constant-pool [`BcConst`].
///
/// # Arguments
/// * `c` - Surface [`Constant`].
///
/// # Returns
/// Equivalent [`BcConst`].
fn lower_constant(c: &Constant) -> BcConst {
    match c {
        Constant::Int(raw, _) => BcConst::Int(parse_ocaml_int(raw)),
        Constant::Float(raw) => BcConst::FloatBits(parse_ocaml_float(raw).to_bits()),
        Constant::Char(b) => BcConst::Char(*b),
        Constant::String(bytes) => BcConst::String(String::from_utf8_lossy(bytes).into_owned()),
        Constant::RawString { body, .. } => BcConst::String(body.clone()),
        Constant::Bool(BoolLit::False) => BcConst::Bool(false),
        Constant::Bool(BoolLit::True) => BcConst::Bool(true),
        Constant::Unit => BcConst::Unit,
    }
}

/// Parses an OCaml decimal, hex (`0x`), octal (`0o`), or binary (`0b`) integer literal with `_` separators.
///
/// # Arguments
/// * `raw` - Raw integer token string (possibly prefixed with `-` or `+`).
///
/// # Returns
/// Parsed `i64` value.
fn parse_ocaml_int(raw: &str) -> i64 {
    let cleaned: String = raw.chars().filter(|&ch| ch != '_').collect();
    let digits = cleaned.as_str();
    let (radix, body) = digits
        .strip_prefix("0x")
        .or_else(|| digits.strip_prefix("0X"))
        .map(|h| (16, h))
        .or_else(|| {
            digits
                .strip_prefix("0o")
                .or_else(|| digits.strip_prefix("0O"))
                .map(|o| (8, o))
        })
        .or_else(|| {
            digits
                .strip_prefix("0b")
                .or_else(|| digits.strip_prefix("0B"))
                .map(|b| (2, b))
        })
        .unwrap_or((10, digits));
    let mag = u64::from_str_radix(body, radix).unwrap_or(0);
    i64::try_from(mag).unwrap_or(i64::MAX)
}

/// Parses an OCaml floating-point literal with `_` separators.
///
/// # Arguments
/// * `raw` - Raw float token string.
///
/// # Returns
/// Parsed `f64` value.
fn parse_ocaml_float(raw: &str) -> f64 {
    let cleaned: String = raw.chars().filter(|&ch| ch != '_').collect();
    cleaned.parse::<f64>().unwrap_or(0.0)
}
