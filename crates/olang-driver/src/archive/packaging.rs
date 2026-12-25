// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Virtual `.mli` overlay filesystem, companion metadata resolvers, `-for-pack` rewriters, and packaging MLIR stubs.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use olang_codegen::{OcmxExportSymbol, OcmxSummary};
use olang_error::{OlangError, OlangResult};
use olang_lower_hloml::sanitize_symbol;
use olang_mlir::builder::{MlirAttr, MlirModuleSpec, OpKind};
use olang_ports::fs::{FileStatMetadata, FsPort};
use olang_sema::cmi::CompiledInterface;
use olang_types::compiler::TargetTriple;

use crate::{
    cli::{OlangDriverArgs, StdlibLinkMode},
    startup::{LinkedUnitSpec, stackmap_symbol_for_triple},
};

/// Read-only [`FsPort`] overlay exposing an in-memory `.mli` signature at `virtual_mli_path`
/// so `olang_sema::check_implementation` enforces `-cmi-file` or `-intf-suffix` conformance.
#[derive(Debug)]
pub struct VirtualMliOverlayFs<'a> {
    /// Backing [`FsPort`] delegate.
    inner: &'a dyn FsPort,
    /// Virtual `<logical_stem>.mli` path intercepted by `exists` and `read_to_string`.
    virtual_mli_path: PathBuf,
    /// Synthesized or loaded `.mli` UTF-8 signature contents.
    virtual_mli_text: String,
}

impl<'a> VirtualMliOverlayFs<'a> {
    /// Creates a [`VirtualMliOverlayFs`] serving `virtual_mli_text` at `virtual_mli_path`.
    ///
    /// # Arguments
    /// * `inner` - Underlying [`FsPort`].
    /// * `virtual_mli_path` - Path matched by `check_implementation`'s sibling `.mli` lookup.
    /// * `virtual_mli_text` - `.mli` signature text.
    ///
    /// # Returns
    /// Configured [`VirtualMliOverlayFs`].
    #[must_use]
    pub const fn new(
        inner: &'a dyn FsPort,
        virtual_mli_path: PathBuf,
        virtual_mli_text: String,
    ) -> Self {
        Self {
            inner,
            virtual_mli_path,
            virtual_mli_text,
        }
    }
}

impl FsPort for VirtualMliOverlayFs<'_> {
    fn read_to_string(&self, path: &Path) -> OlangResult<String> {
        if path == self.virtual_mli_path {
            return Ok(self.virtual_mli_text.clone());
        }
        self.inner.read_to_string(path)
    }

    fn read_bytes(&self, path: &Path) -> OlangResult<Vec<u8>> {
        self.inner.read_bytes(path)
    }

    fn write_bytes(&self, path: &Path, bytes: &[u8]) -> OlangResult<()> {
        self.inner.write_bytes(path, bytes)
    }

    fn remove_file(&self, path: &Path) -> OlangResult<()> {
        self.inner.remove_file(path)
    }

    fn create_dir_all(&self, dir: &Path) -> OlangResult<()> {
        self.inner.create_dir_all(dir)
    }

    fn remove_dir_all(&self, dir: &Path) -> OlangResult<()> {
        self.inner.remove_dir_all(dir)
    }

    fn list_files_recursive(&self, root: &Path) -> OlangResult<Vec<PathBuf>> {
        self.inner.list_files_recursive(root)
    }

    fn exists(&self, path: &Path) -> bool {
        path == self.virtual_mli_path || self.inner.exists(path)
    }

    fn set_executable(&self, path: &Path) -> OlangResult<()> {
        self.inner.set_executable(path)
    }

    fn is_executable(&self, path: &Path) -> bool {
        self.inner.is_executable(path)
    }

    fn file_stat(&self, path: &Path) -> OlangResult<FileStatMetadata> {
        self.inner.file_stat(path)
    }
}

/// Resolves an optional virtual `.mli` `(path, signature_text)` overlay from `-cmi-file` or `-intf-suffix`.
///
/// # Arguments
/// * `logical_ml_path` - Logical `.ml` path passed into `check_implementation`.
/// * `raw_ml_path` - Physical `.ml` input path on `fs`.
/// * `args` - Active [`OlangDriverArgs`].
/// * `intf_prelude` - Implicit `open Stdlib` / `-open <M>` prefix for custom-suffixed `.mli` sources.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// `Ok(Some((virtual_mli_path, mli_text)))` when an overlay is required, or `Ok(None)`.
///
/// # Errors
/// Returns [`OlangError`] if reading or decoding `-cmi-file` or `-intf-suffix` fails.
pub fn resolve_virtual_mli_overlay(
    logical_ml_path: &Path,
    raw_ml_path: &Path,
    args: &OlangDriverArgs,
    intf_prelude: &str,
    fs: &dyn FsPort,
) -> OlangResult<Option<(PathBuf, String)>> {
    let target_mli = logical_ml_path.with_extension("mli");
    if let Some(ref cmi_path) = args.cmi_file {
        let raw_cmi = fs.read_bytes(cmi_path)?;
        let decoded = CompiledInterface::decode_bytes(cmi_path, &raw_cmi)?;
        return Ok(Some((target_mli, decoded.canonical_signature)));
    }
    if let Some(ref sfx) = args.intf_suffix {
        let clean_sfx = sfx.trim_start_matches('.');
        let custom_intf = raw_ml_path.with_extension(clean_sfx);
        if !fs.exists(&target_mli) && fs.exists(&custom_intf) {
            let body = fs.read_to_string(&custom_intf)?;
            let clean_disp = custom_intf.display().to_string().replace('"', "");
            let text = if intf_prelude.is_empty() {
                body
            } else {
                format!("{intf_prelude}# 1 \"{clean_disp}\"\n{body}")
            };
            return Ok(Some((target_mli, text)));
        }
    }
    Ok(None)
}

/// Locates a companion `.ocmx` or `.ocmi` artifact proving that a precompiled `.o`/`.obj` is an OCaml unit
/// rather than a C stub object (`olang -c stubs.c`).
///
/// # Arguments
/// * `obj_path` - Precompiled `.o` or `.obj` path.
/// * `search_dirs` - Additional `-I` and `-H` search directories.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// `Some(metadata_path)` when a companion `.ocmx` or `.ocmi` exists, else `None`.
#[must_use]
pub fn find_companion_ocaml_metadata(
    obj_path: &Path,
    search_dirs: &[PathBuf],
    fs: &dyn FsPort,
) -> Option<PathBuf> {
    let stem = obj_path.file_stem()?.to_string_lossy();
    let lower = stem.to_ascii_lowercase();
    let dot_dir = Path::new(".");
    let parent = obj_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(dot_dir);
    for ext in ["ocmx", "cmx", "ocmi", "cmi"] {
        for cand in [
            obj_path.with_extension(ext),
            parent.join(format!("{lower}.{ext}")),
        ] {
            if fs.exists(&cand) {
                return Some(cand);
            }
        }
    }
    for dir in search_dirs {
        for ext in ["ocmx", "cmx", "ocmi", "cmi"] {
            let cand = dir.join(format!("{lower}.{ext}"));
            if fs.exists(&cand) {
                return Some(cand);
            }
        }
    }
    None
}

/// Resolves the companion native `.o`/`.obj` file for a `.cmx` or `.ocmx` CLI input.
///
/// # Arguments
/// * `unit_meta_path` - Input `.cmx` or `.ocmx` path.
/// * `preferred_obj_ext` - Target object extension (`"o"` or `"obj"`).
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Resolved `.o` or `.obj` [`PathBuf`].
///
/// # Errors
/// Returns [`OlangError::NativeLink`] if no companion `.o`/`.obj` exists on `fs`.
pub fn resolve_compiled_unit_object(
    unit_meta_path: &Path,
    preferred_obj_ext: &str,
    fs: &dyn FsPort,
) -> OlangResult<PathBuf> {
    for ext in [preferred_obj_ext, "o", "obj"] {
        let cand = unit_meta_path.with_extension(ext);
        if fs.exists(&cand) {
            return Ok(cand);
        }
    }
    Err(OlangError::NativeLink {
        executable: unit_meta_path.to_path_buf(),
        reason: format!(
            "missing companion native object (.{preferred_obj_ext}) for '{}'",
            unit_meta_path.display()
        ),
    })
}

/// Locates a `.cmxa` archive file directly at `raw_path` or inside `search_dirs` (`-I` / `-H`).
///
/// # Arguments
/// * `raw_path` - `.cmxa` path from CLI.
/// * `search_dirs` - Ordered `-I` and `-H` directories.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Resolved `.cmxa` [`PathBuf`].
///
/// # Errors
/// Returns [`OlangError::NativeLink`] if the `.cmxa` file cannot be found.
pub fn resolve_user_cmxa_path(
    raw_path: &Path,
    search_dirs: &[PathBuf],
    fs: &dyn FsPort,
) -> OlangResult<PathBuf> {
    if fs.exists(raw_path) {
        return Ok(raw_path.to_path_buf());
    }
    if raw_path.is_relative() {
        for dir in search_dirs {
            let cand = dir.join(raw_path);
            if fs.exists(&cand) {
                return Ok(cand);
            }
        }
    }
    Err(OlangError::NativeLink {
        executable: raw_path.to_path_buf(),
        reason: format!("could not locate library archive '{}'", raw_path.display()),
    })
}

/// Emits platform `StackMap` globals and runtime registration declarations into `out`.
///
/// Supports both ELF `.llvm_stackmaps` (`__LLVM_StackMaps`) and Mach-O
/// `__LLVM_STACKMAPS,__llvm_stackmaps` (`section$start$` / `section$end$`).
///
/// # Arguments
/// * `out` - Destination MLIR `llvm`-dialect module header string.
/// * `stackmap_sym` - Result of [`stackmap_symbol_for_triple`].
/// * `sentinel_sym` - Unique sentinel global symbol name for this stub object.
fn emit_stub_stackmap_decls(out: &mut String, stackmap_sym: &str, sentinel_sym: &str) {
    if stackmap_sym == "__LLVM_StackMaps" {
        let _ = writeln!(
            out,
            "  llvm.mlir.global external constant @{sentinel_sym}(dense<[3, 0]> : tensor<2xi64>) {{addr_space = 0 : i32, alignment = 8 : i64, section = \".llvm_stackmaps\"}} : !llvm.array<2 x i64>"
        );
        let _ = writeln!(
            out,
            "  llvm.mlir.global external constant @{stackmap_sym}() {{addr_space = 0 : i32}} : i8"
        );
        let _ = writeln!(
            out,
            "  llvm.func @olang_rt_register_llvm_stackmaps(!llvm.ptr)"
        );
    } else if stackmap_sym == "_LLVM_StackMaps" {
        let _ = writeln!(
            out,
            "  llvm.mlir.global external constant @{sentinel_sym}(dense<[3, 0]> : tensor<2xi64>) {{addr_space = 0 : i32, alignment = 8 : i64, section = \"__LLVM_STACKMAPS,__llvm_stackmaps\"}} : !llvm.array<2 x i64>"
        );
        let _ = writeln!(
            out,
            "  llvm.mlir.global external constant @\"\\01section$start$__LLVM_STACKMAPS$__llvm_stackmaps\"() {{addr_space = 0 : i32}} : i8"
        );
        let _ = writeln!(
            out,
            "  llvm.mlir.global external constant @\"\\01section$end$__LLVM_STACKMAPS$__llvm_stackmaps\"() {{addr_space = 0 : i32}} : i8"
        );
        let _ = writeln!(
            out,
            "  llvm.func @olang_rt_register_llvm_stackmap_range(!llvm.ptr, !llvm.ptr)"
        );
    }
}

/// Emits platform `StackMap` registration call statements inside a synthetic startup/plugin function.
///
/// # Arguments
/// * `out` - Destination MLIR `llvm`-dialect function body buffer.
/// * `stackmap_sym` - Result of [`stackmap_symbol_for_triple`].
fn emit_stub_stackmap_registration_call(out: &mut String, stackmap_sym: &str) {
    if stackmap_sym == "__LLVM_StackMaps" {
        let _ = writeln!(
            out,
            "    %sm = llvm.mlir.addressof @{stackmap_sym} : !llvm.ptr"
        );
        let _ = writeln!(
            out,
            "    llvm.call @olang_rt_register_llvm_stackmaps(%sm) : (!llvm.ptr) -> ()"
        );
    } else if stackmap_sym == "_LLVM_StackMaps" {
        let _ = writeln!(
            out,
            "    %sm_s = llvm.mlir.addressof @\"\\01section$start$__LLVM_STACKMAPS$__llvm_stackmaps\" : !llvm.ptr"
        );
        let _ = writeln!(
            out,
            "    %sm_e = llvm.mlir.addressof @\"\\01section$end$__LLVM_STACKMAPS$__llvm_stackmaps\" : !llvm.ptr"
        );
        let _ = writeln!(
            out,
            "    llvm.call @olang_rt_register_llvm_stackmap_range(%sm_s, %sm_e) : (!llvm.ptr, !llvm.ptr) -> ()"
        );
    }
}

/// Synthesizes the MLIR `llvm`-dialect entrypoint (`@olang_plugin_init`) for a `-shared` `.cmxs` plugin.
///
/// # Arguments
/// * `linked_units` - Ordered plugin OCaml units to initialize on `dlopen` / `Dynlink.loadfile`.
/// * `triple` - Target [`TargetTriple`].
///
/// # Returns
/// Textual MLIR `llvm`-dialect module source.
#[must_use]
pub fn synthesize_shared_plugin_entry_llvm_mlir(
    linked_units: &[LinkedUnitSpec],
    triple: &TargetTriple,
) -> String {
    let stackmap_sym = stackmap_symbol_for_triple(triple);
    let mut out = String::from("module {\n");
    emit_stub_stackmap_decls(&mut out, stackmap_sym, "__olang_plugin_stackmaps_start");
    let _ = writeln!(out, "  llvm.func @caml_domain_state_ptr() -> !llvm.ptr");
    for u in linked_units {
        let _ = writeln!(out, "  llvm.func @{}__init(!llvm.ptr) -> i64", u.unit_sym);
    }
    let _ = writeln!(out, "  llvm.func @olang_plugin_init() -> i64 {{");
    emit_stub_stackmap_registration_call(&mut out, stackmap_sym);
    let _ = writeln!(
        out,
        "    %ds = llvm.call @caml_domain_state_ptr() : () -> !llvm.ptr"
    );
    for (idx, u) in linked_units.iter().enumerate() {
        let _ = writeln!(
            out,
            "    %u{idx} = llvm.call @{}__init(%ds) : (!llvm.ptr) -> i64",
            u.unit_sym
        );
    }
    let _ = writeln!(out, "    %unit_val = llvm.mlir.constant(1 : i64) : i64");
    let _ = writeln!(out, "    llvm.return %unit_val : i64");
    let _ = writeln!(out, "  }}");
    out.push_str("}\n");
    out
}

/// Synthesizes the C-embeddable MLIR `llvm`-dialect startup module for `-output-obj` / `-output-complete-obj`.
///
/// Emits `@olang_program_entry`, idempotent `@olang_embedded_init() -> i32`, and a `global_ctors`
/// initializer without defining `@main` or colliding with `libolang_rt.a`'s `@caml_startup`.
///
/// # Arguments
/// * `linked_units` - Ordered `stdlib` and user units to initialize.
/// * `stdlib_mode` - Whether `Stdlib.do_at_exit` is linked.
/// * `triple` - Target [`TargetTriple`].
///
/// # Returns
/// Textual MLIR `llvm`-dialect module source.
#[must_use]
pub fn synthesize_embedded_obj_startup_llvm_mlir(
    linked_units: &[LinkedUnitSpec],
    stdlib_mode: StdlibLinkMode,
    triple: &TargetTriple,
) -> String {
    let stackmap_sym = stackmap_symbol_for_triple(triple);
    let has_stdlib = stdlib_mode == StdlibLinkMode::LinkStdlib
        && linked_units.iter().any(|u| u.unit_name == "Stdlib");
    let mut out = String::from("module {\n");
    emit_stub_stackmap_decls(&mut out, stackmap_sym, "__olang_embed_stackmaps_start");
    let _ = writeln!(out, "  llvm.func @olang_rt_run_main(!llvm.ptr) -> i32");
    if has_stdlib {
        let _ = writeln!(out, "  llvm.func @olang_prim_Stdlib_do_at_exit(i64) -> i64");
    }
    for u in linked_units {
        let _ = writeln!(out, "  llvm.func @{}__init(!llvm.ptr) -> i64", u.unit_sym);
    }
    let _ = writeln!(
        out,
        "  llvm.func @olang_program_entry(%ds: !llvm.ptr) -> i64 {{"
    );
    emit_stub_stackmap_registration_call(&mut out, stackmap_sym);
    for (idx, u) in linked_units.iter().enumerate() {
        let _ = writeln!(
            out,
            "    %u{idx} = llvm.call @{}__init(%ds) : (!llvm.ptr) -> i64",
            u.unit_sym
        );
    }
    let _ = writeln!(out, "    %unit_val = llvm.mlir.constant(1 : i64) : i64");
    if has_stdlib {
        let _ = writeln!(
            out,
            "    %fl = llvm.call @olang_prim_Stdlib_do_at_exit(%unit_val) : (i64) -> i64"
        );
    }
    let _ = writeln!(out, "    llvm.return %unit_val : i64");
    let _ = writeln!(out, "  }}");
    let _ = writeln!(out, "  llvm.func @olang_embedded_init() -> i32 {{");
    let _ = writeln!(
        out,
        "    %ep = llvm.mlir.addressof @olang_program_entry : !llvm.ptr"
    );
    let _ = writeln!(
        out,
        "    %rc = llvm.call @olang_rt_run_main(%ep) : (!llvm.ptr) -> i32"
    );
    let _ = writeln!(out, "    llvm.return %rc : i32");
    let _ = writeln!(out, "  }}");
    let _ = writeln!(out, "  llvm.func @__olang_embedded_ctor() {{");
    let _ = writeln!(
        out,
        "    %rc = llvm.call @olang_embedded_init() : () -> i32"
    );
    let _ = writeln!(out, "    llvm.return");
    let _ = writeln!(out, "  }}");
    let _ = writeln!(
        out,
        "  llvm.mlir.global_ctors ctors = [@__olang_embedded_ctor], priorities = [65535 : i32], data = [#llvm.zero]"
    );
    out.push_str("}\n");
    out
}

/// Synthesizes the OCaml wrapper module source `module <Child> = <Child>` for `-pack`.
///
/// # Arguments
/// * `child_units` - Ordered packed child [`LinkedUnitSpec`]s.
///
/// # Returns
/// OCaml `.ml` source string re-exporting every packed child module in topological order.
#[must_use]
pub fn synthesize_packed_module_ml_source(child_units: &[LinkedUnitSpec]) -> String {
    let mut src = String::new();
    for u in child_units {
        let _ = writeln!(src, "module {} = {}", u.unit_name, u.unit_name);
    }
    src
}

/// Injects ordered `@<Child>__init(%ds)` calls into `@<pack_sym>__init` inside textual `llvm`-dialect MLIR.
///
/// Ensures zero-slot side-effecting packed submodules initialize deterministically when `<Pack>` initializes.
///
/// # Arguments
/// * `wrapped_mlir` - Textual MLIR `llvm`-dialect module output from `append_unit_export_wrappers_with_mode`.
/// * `pack_sym` - Sanitized packed module symbol prefix (e.g. `"M"`).
/// * `child_units` - Ordered packed child [`LinkedUnitSpec`]s.
///
/// # Returns
/// Augmented MLIR `llvm`-dialect module text.
#[must_use]
pub fn inject_packed_child_inits_into_mlir(
    wrapped_mlir: &str,
    pack_sym: &str,
    child_units: &[LinkedUnitSpec],
) -> String {
    let mut decls = String::new();
    let mut calls = String::new();
    for (idx, child) in child_units.iter().enumerate() {
        let fn_decl = format!("@{}", child.unit_sym);
        if !wrapped_mlir.contains(&format!("{fn_decl}__init(")) {
            let _ = writeln!(
                decls,
                "  llvm.func @{}__init(!llvm.ptr) -> i64",
                child.unit_sym
            );
        }
        let _ = writeln!(
            calls,
            "    %pack_c{idx} = llvm.call @{}__init(%ds) : (!llvm.ptr) -> i64",
            child.unit_sym
        );
    }
    let with_decls = wrapped_mlir.replacen("module {\n", &format!("module {{\n{decls}"), 1);
    let init_hdr = format!("  llvm.func @{pack_sym}__init(%ds: !llvm.ptr) -> i64 {{\n");
    with_decls.replacen(&init_hdr, &format!("{init_hdr}{calls}"), 1)
}

/// Computes the mangled `-for-pack <pack_prefix>` unit identifier (`<Pack>__<Unit>`).
///
/// Dotted nested `-for-pack` paths (`Outer.Inner`) map each segment separator `.` to `__`
/// (`Outer__Inner__Utils`), matching OCaml native `-for-pack` symbol mangling.
///
/// # Arguments
/// * `pack_prefix` - Validated `-for-pack` module path (e.g. `"Pack"` or `"Outer.Inner"`).
/// * `unit_name` - Raw capitalized compilation unit name (e.g. `"Utils"`).
///
/// # Returns
/// Mangled unit identifier (e.g. `"Pack__Utils"`).
#[must_use]
pub fn mangle_for_pack_unit_name(pack_prefix: &str, unit_name: &str) -> String {
    let clean_prefix = pack_prefix.replace('.', "__");
    format!("{clean_prefix}__{unit_name}")
}

/// Scans `candidate_units` across `include_dirs` to find sibling units compiled with `-for-pack <pack_prefix>`.
///
/// # Arguments
/// * `pack_prefix` - Enclosing `-for-pack` prefix (e.g. `"PackA"`).
/// * `candidate_units` - Referenced external capitalized unit names.
/// * `include_dirs` - Active `-I` and `-H` directories.
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Set of unmangled sibling unit names whose `.ocmx`/`.cmx` records `<PackPrefix>__<Sib>`.
#[must_use]
pub fn discover_packed_siblings_in_dirs(
    pack_prefix: &str,
    candidate_units: &BTreeSet<String>,
    include_dirs: &[PathBuf],
    fs: &dyn FsPort,
) -> BTreeSet<String> {
    let expected_prefix = format!("{}__", pack_prefix.replace('.', "__"));
    let mut siblings = BTreeSet::new();
    for cand in candidate_units {
        let lower = cand.to_ascii_lowercase();
        for dir in include_dirs {
            for fname in [
                format!("{lower}.ocmx"),
                format!("{cand}.ocmx"),
                format!("{lower}.cmx"),
                format!("{cand}.cmx"),
            ] {
                let path = dir.join(fname);
                if fs.exists(&path)
                    && let Ok(sum) = OcmxSummary::read_from_fs(fs, &path)
                    && sum.unit_name.as_str().starts_with(&expected_prefix)
                {
                    let _ = siblings.insert(cand.clone());
                }
            }
        }
    }
    siblings
}

/// Rewrites a single symbol token for `-for-pack` unit mangling and packed sibling slot references.
///
/// # Arguments
/// * `sym` - Candidate MLIR symbol or callee name.
/// * `unit_pair` - `(raw_unit_sym, mangled_unit_sym)` sanitized symbol pair for the current unit.
/// * `sibling_pairs` - `(raw_sib_sym, mangled_sib_sym)` pairs for siblings inside the same pack.
///
/// # Returns
/// `Some(rewritten)` when `sym` matched a unit or sibling prefix, else `None`.
fn try_rewrite_for_pack_symbol(
    sym: &str,
    unit_pair: (&str, &str),
    sibling_pairs: &[(String, String)],
) -> Option<String> {
    let (raw_u, mangled_u) = unit_pair;
    let raw_fn_pfx = format!("{raw_u}__");
    if let Some(rest) = sym.strip_prefix(&raw_fn_pfx) {
        return Some(format!("{mangled_u}__{rest}"));
    }
    let raw_vt_pfx = format!("__olang_vtable_{raw_u}_");
    if let Some(rest) = sym.strip_prefix(&raw_vt_pfx) {
        return Some(format!("__olang_vtable_{mangled_u}_{rest}"));
    }
    for (raw_sib, mangled_sib) in sibling_pairs {
        for kind in ["olang_global_", "olang_prim_"] {
            let pfx = format!("{kind}{raw_sib}_");
            if let Some(rest) = sym.strip_prefix(&pfx) {
                return Some(format!("{kind}{mangled_sib}_{rest}"));
            }
        }
    }
    None
}

/// Rewrites all unit-defined symbols and packed-sibling slot references inside `spec` to `@<Pack>__<Unit>__*`.
///
/// # Arguments
/// * `spec` - Mutable `hloml` or `oml` [`MlirModuleSpec`] to mangle in place.
/// * `raw_unit_name` - Unmangled compilation unit name (e.g. `"Utils"`).
/// * `mangled_unit_name` - Mangled `-for-pack` unit name (e.g. `"Pack__Utils"`).
/// * `sibling_rewrites` - Ordered `(raw_sibling_name, mangled_sibling_name)` pairs.
pub fn rewrite_mlir_spec_for_pack(
    spec: &mut MlirModuleSpec,
    raw_unit_name: &str,
    mangled_unit_name: &str,
    sibling_rewrites: &[(String, String)],
) {
    let raw_u = sanitize_symbol(raw_unit_name);
    let mangled_u = sanitize_symbol(mangled_unit_name);
    let sib_pairs: Vec<(String, String)> = sibling_rewrites
        .iter()
        .map(|(r, m)| (sanitize_symbol(r), sanitize_symbol(m)))
        .collect();
    for func in &mut spec.functions {
        if let Some(new_sym) =
            try_rewrite_for_pack_symbol(&func.sym_name, (&raw_u, &mangled_u), &sib_pairs)
        {
            func.sym_name = new_sym;
        }
        for blk in &mut func.blocks {
            for op in &mut blk.ops {
                match op {
                    OpKind::FuncCall { callee, .. } => {
                        if let Some(nc) =
                            try_rewrite_for_pack_symbol(callee, (&raw_u, &mangled_u), &sib_pairs)
                        {
                            *callee = nc;
                        }
                    }
                    OpKind::Generic { attrs, .. } => {
                        for (attr_name, attr_val) in attrs {
                            if attr_name == "value" {
                                continue;
                            }
                            match attr_val {
                                MlirAttr::Str(s) | MlirAttr::SymRef(s) => {
                                    if let Some(ns) = try_rewrite_for_pack_symbol(
                                        s,
                                        (&raw_u, &mangled_u),
                                        &sib_pairs,
                                    ) {
                                        *s = ns;
                                    }
                                }
                                MlirAttr::Flag(_)
                                | MlirAttr::I8(_)
                                | MlirAttr::I32(_)
                                | MlirAttr::I64(_)
                                | MlirAttr::F64Bits(_)
                                | MlirAttr::DenseI64Array(_) => {}
                            }
                        }
                    }
                    OpKind::CfBr { .. }
                    | OpKind::CfCondBr { .. }
                    | OpKind::CfSwitch { .. }
                    | OpKind::FuncReturn { .. } => {}
                }
            }
        }
    }
}

/// Rewrites [`OcmxExportSymbol`] direct-call symbol names from `<Unit>__*` to `<Pack>__<Unit>__*`.
///
/// # Arguments
/// * `exports` - Mutable [`OcmxExportSymbol`] slice.
/// * `raw_unit_name` - Unmangled unit name (e.g. `"Utils"`).
/// * `mangled_unit_name` - Mangled `-for-pack` unit name (e.g. `"Pack__Utils"`).
pub fn rewrite_ocmx_exports_for_pack(
    exports: &mut [OcmxExportSymbol],
    raw_unit_name: &str,
    mangled_unit_name: &str,
) {
    let raw_u = sanitize_symbol(raw_unit_name);
    let mangled_u = sanitize_symbol(mangled_unit_name);
    let raw_pfx = format!("{raw_u}__");
    for exp in exports {
        if let Some(rest) = exp.direct_entry_symbol.as_str().strip_prefix(&raw_pfx) {
            let fallback = exp.direct_entry_symbol.clone();
            exp.direct_entry_symbol =
                olang_codegen::UncurriedSymbolName::new(format!("{mangled_u}__{rest}"))
                    .unwrap_or(fallback);
        }
    }
}
