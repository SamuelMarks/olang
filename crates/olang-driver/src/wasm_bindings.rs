// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Deterministic `.mjs`, `.d.ts`, and `.wit` `WebAssembly` host bindings generators.
//!
//! Consumes `[@@wasm_export]` and `[@@wasm_import]` descriptors ([`olang_lower_hloml::wasm_ffi::WasmModuleBindingsSpec`])
//! extracted from `TypedModule` units to emit zero-dependency universal ES Modules (`.mjs`),
//! strict `TypeScript` declarations (`.d.ts`), and WASI Preview 2 Component Model (`.wit`) files.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_lower_hloml::wasm_ffi::{
    WasmAbiValueKind, WasmExportSpec, WasmImportSpec, WasmModuleBindingsSpec, WasmParamSpec,
};
use olang_ports::fs::FsPort;
use olang_types::{WasmBindingsMode, compiler::TargetAbiEnv, compiler::TargetTriple};

/// Reserved `JavaScript` / `TypeScript` keywords and local loader identifiers avoided in parameter names.
const JS_RESERVED_WORDS: [&str; 44] = [
    "await",
    "break",
    "case",
    "catch",
    "class",
    "const",
    "continue",
    "debugger",
    "default",
    "delete",
    "do",
    "else",
    "enum",
    "export",
    "extends",
    "false",
    "finally",
    "for",
    "function",
    "if",
    "import",
    "in",
    "instanceof",
    "let",
    "new",
    "null",
    "return",
    "super",
    "switch",
    "this",
    "throw",
    "true",
    "try",
    "typeof",
    "var",
    "void",
    "while",
    "with",
    "yield",
    "config",
    "rawExports",
    "getMemory",
    "rawRes",
    "exports",
];

/// Reserved WASI Preview 2 WIT keywords prefixed when sanitizing kebab-case WIT identifiers.
const WIT_RESERVED_WORDS: [&str; 39] = [
    "use",
    "type",
    "resource",
    "func",
    "record",
    "enum",
    "flags",
    "variant",
    "static",
    "interface",
    "world",
    "import",
    "export",
    "package",
    "include",
    "with",
    "as",
    "from",
    "own",
    "borrow",
    "constructor",
    "tuple",
    "list",
    "option",
    "result",
    "future",
    "stream",
    "bool",
    "u8",
    "u16",
    "u32",
    "u64",
    "s8",
    "s16",
    "s32",
    "s64",
    "f32",
    "f64",
    "string",
];

/// Generated companion host-binding file paths written alongside a `.wasm` binary.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EmittedWasmBindings {
    /// Path to generated `<stem>.mjs` ES Module loader, when emitted.
    pub mjs_path: Option<PathBuf>,
    /// Path to generated `<stem>.d.ts` `TypeScript` declaration file, when emitted.
    pub dts_path: Option<PathBuf>,
    /// Path to generated `<stem>.wit` WASI Preview 2 WIT file, when emitted.
    pub wit_path: Option<PathBuf>,
}

/// Returns the static target-profile label used in [`OlangError::WasmBindingsGeneration`].
///
/// # Arguments
/// * `triple` - Target [`TargetTriple`].
///
/// # Returns
/// Static `WebAssembly` profile string.
#[must_use]
pub fn wasm_profile_label(triple: &TargetTriple) -> &'static str {
    match triple.abi_env() {
        TargetAbiEnv::WasmFreestanding => "wasm32-unknown-unknown",
        TargetAbiEnv::WasiPreview1 => "wasm32-wasip1",
        TargetAbiEnv::WasiPreview1Threads => "wasm32-wasip1-threads",
        TargetAbiEnv::WasiPreview2 => "wasm32-wasip2",
        TargetAbiEnv::PosixSysV
        | TargetAbiEnv::AppleDarwin
        | TargetAbiEnv::WindowsMsvc
        | TargetAbiEnv::WindowsGnu => "native-non-wasm",
    }
}

/// Merges per-unit [`WasmModuleBindingsSpec`] slices into a unified specification, rejecting duplicate exports.
///
/// # Arguments
/// * `unit_specs` - Ordered per-unit [`WasmModuleBindingsSpec`] descriptors.
/// * `artifact_path` - Output `.wasm` or bindings path for error attribution.
/// * `triple` - Target [`TargetTriple`].
///
/// # Returns
/// Unified [`WasmModuleBindingsSpec`] containing deduplicated imports and validated exports.
///
/// # Errors
/// Returns [`OlangError::WasmBindingsGeneration`] if two units export the same `export_name` or
/// import the same `(import_module, import_name)` with conflicting ABI signatures.
pub fn merge_wasm_module_bindings(
    unit_specs: &[WasmModuleBindingsSpec],
    artifact_path: &Path,
    triple: &TargetTriple,
) -> OlangResult<WasmModuleBindingsSpec> {
    let mut merged = WasmModuleBindingsSpec {
        unit_name: unit_specs
            .last()
            .map_or_else(|| String::from("OlangModule"), |u| u.unit_name.clone()),
        exports: Vec::new(),
        imports: Vec::new(),
    };
    let mut seen_exports: BTreeMap<String, String> = BTreeMap::new();
    let mut seen_imports: BTreeMap<(String, String), (Vec<WasmAbiValueKind>, WasmAbiValueKind)> =
        BTreeMap::new();

    for spec in unit_specs {
        for exp in &spec.exports {
            if let Some(prev_unit) =
                seen_exports.insert(exp.export_name.clone(), spec.unit_name.clone())
            {
                return Err(OlangError::WasmBindingsGeneration {
                    artifact: artifact_path.to_path_buf(),
                    target_profile: wasm_profile_label(triple),
                    reason: format!(
                        "duplicate [@@wasm_export \"{}\"] across units '{}' and '{}'",
                        exp.export_name, prev_unit, spec.unit_name
                    ),
                });
            }
            merged.exports.push(exp.clone());
        }
        for imp in &spec.imports {
            let key = (imp.import_module.clone(), imp.import_name.clone());
            let sig = (
                imp.params.iter().map(|p| p.kind).collect::<Vec<_>>(),
                imp.return_kind,
            );
            if let Some(prev_sig) = seen_imports.get(&key) {
                if prev_sig != &sig {
                    return Err(OlangError::WasmBindingsGeneration {
                        artifact: artifact_path.to_path_buf(),
                        target_profile: wasm_profile_label(triple),
                        reason: format!(
                            "conflicting [@@wasm_import \"{}\" \"{}\"] ABI signatures across units",
                            imp.import_module, imp.import_name
                        ),
                    });
                }
            } else {
                seen_imports.insert(key, sig);
                merged.imports.push(imp.clone());
            }
        }
    }
    Ok(merged)
}

/// Checks whether `raw` is a valid unquoted `JavaScript`/`TypeScript` identifier and not reserved.
///
/// # Arguments
/// * `raw` - Candidate identifier string.
///
/// # Returns
/// `true` if `raw` can be used directly as an unquoted JS identifier.
fn is_valid_js_ident(raw: &str) -> bool {
    let mut chars = raw.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    let ok_start = first.is_ascii_alphabetic() || first == '_' || first == '$';
    let ok_rest = chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$');
    ok_start && ok_rest && !JS_RESERVED_WORDS.contains(&raw)
}

/// Formats `name` as an object property / `TypeScript` interface member key (unquoted or JSON-escaped).
///
/// # Arguments
/// * `name` - Property key string.
///
/// # Returns
/// Valid JS/TS property key token.
fn format_js_prop_key(name: &str) -> String {
    if is_valid_js_ident(name) {
        name.to_owned()
    } else {
        format!("\"{}\"", escape_js_string(name))
    }
}

/// Escapes `\`, `"`, and control characters for a double-quoted `JavaScript` string literal.
///
/// # Arguments
/// * `raw` - Input string.
///
/// # Returns
/// Escaped JS string contents without outer quotes.
fn escape_js_string(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}

/// Produces unique, keyword-safe `JavaScript`/`TypeScript` parameter names for `params`.
///
/// # Arguments
/// * `params` - Ordered [`WasmParamSpec`] slice.
///
/// # Returns
/// Deduplicated valid JS parameter identifiers parallel to `params`.
fn sanitize_js_param_names(params: &[WasmParamSpec]) -> Vec<String> {
    let mut used = BTreeSet::new();
    let mut out = Vec::with_capacity(params.len());
    for (idx, p) in params.iter().enumerate() {
        let base = if is_valid_js_ident(&p.name) && !p.name.starts_with('_') {
            p.name.clone()
        } else {
            format!("arg{idx}")
        };
        let mut candidate = base.clone();
        let mut suffix: usize = 1;
        while !used.insert(candidate.clone()) {
            candidate = format!("{base}_{suffix}");
            suffix = suffix.saturating_add(1);
        }
        out.push(candidate);
    }
    out
}

/// Formats the JS expression marshaling a JS argument `ident` into its Wasm C-ABI representation.
///
/// # Arguments
/// * `ident` - Sanitized JS parameter name.
/// * `kind` - Target [`WasmAbiValueKind`].
///
/// # Returns
/// JS expression evaluating to the Wasm parameter value.
fn format_js_to_wasm_arg(ident: &str, kind: WasmAbiValueKind) -> String {
    match kind {
        WasmAbiValueKind::Int63 | WasmAbiValueKind::Int64 | WasmAbiValueKind::TaggedValue => {
            format!("(typeof {ident} === \"bigint\" ? {ident} : BigInt(Math.trunc({ident})))")
        }
        WasmAbiValueKind::Int32 => format!("(Number({ident}) | 0)"),
        WasmAbiValueKind::Float64 => format!("Number({ident})"),
        WasmAbiValueKind::Bool => format!("({ident} ? 1 : 0)"),
        WasmAbiValueKind::String => format!("marshalStringToOcaml({ident})"),
        WasmAbiValueKind::Bytes => format!("marshalBytesToOcaml({ident})"),
        WasmAbiValueKind::Unit => String::from("0"),
    }
}

/// Formats the JS expression unmarshaling a Wasm return `rawRes` into its idiomatic JS value.
///
/// # Arguments
/// * `expr` - Raw Wasm call result expression (`"rawRes"`).
/// * `kind` - [`WasmAbiValueKind`] returned by the Wasm function.
///
/// # Returns
/// JS return statement text.
fn format_wasm_to_js_return(expr: &str, kind: WasmAbiValueKind) -> String {
    match kind {
        WasmAbiValueKind::Unit => String::from("return undefined;"),
        WasmAbiValueKind::Int63 | WasmAbiValueKind::Int64 | WasmAbiValueKind::TaggedValue => {
            format!("return BigInt({expr});")
        }
        WasmAbiValueKind::Int32 => format!("return ({expr} | 0);"),
        WasmAbiValueKind::Float64 => format!("return Number({expr});"),
        WasmAbiValueKind::Bool => format!("return ({expr} !== 0);"),
        WasmAbiValueKind::String => format!("return readOcamlString({expr});"),
        WasmAbiValueKind::Bytes => format!("return readOcamlBytes({expr});"),
    }
}

/// Emits the static runtime marshaling and universal Browser/Node/Deno/Bun/Workers loader preamble into `out`.
///
/// # Arguments
/// * `out` - Output `.mjs` buffer.
/// * `wasm_filename` - Basename of the companion `.wasm` file (`"demo.wasm"`).
fn emit_mjs_preamble(out: &mut String, wasm_filename: &str) {
    let esc_wasm = escape_js_string(wasm_filename);
    out.push_str("// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n");
    out.push_str("/**\n");
    let _ = writeln!(
        out,
        " * Zero-dependency universal ES Module `WebAssembly` bindings for `{esc_wasm}`."
    );
    out.push_str(" *\n");
    out.push_str(
        " * Supports Web Browsers (`fetch` + `instantiateStreaming`), Node.js, Deno, Bun,\n",
    );
    out.push_str(
        " * and Cloudflare Workers with automatic `_initialize()` startup and UTF-8 marshaling.\n",
    );
    out.push_str(" */\n\n");

    out.push_str("const UTF8_ENCODER = new TextEncoder();\n");
    out.push_str("const UTF8_DECODER = new TextDecoder(\"utf-8\");\n\n");

    out.push_str("/**\n");
    out.push_str(" * Default companion `.wasm` filename resolved relative to `import.meta.url`.\n");
    out.push_str(" */\n");
    let _ = writeln!(out, "export const WASM_FILENAME = \"{esc_wasm}\";\n");

    out.push_str("function writeHostStream(fd, text, config) {\n");
    out.push_str("  const custom = fd === 1 ? config.stdout : config.stderr;\n");
    out.push_str("  if (typeof custom === \"function\") {\n");
    out.push_str("    custom(text);\n");
    out.push_str("    return;\n");
    out.push_str("  }\n");
    out.push_str("  const proc = globalThis.process;\n");
    out.push_str("  const stream = fd === 1 ? proc?.stdout : proc?.stderr;\n");
    out.push_str("  if (typeof stream?.write === \"function\") {\n");
    out.push_str("    stream.write(text);\n");
    out.push_str("  } else if (fd === 1) {\n");
    out.push_str("    console.log(text);\n");
    out.push_str("  } else {\n");
    out.push_str("    console.error(text);\n");
    out.push_str("  }\n");
    out.push_str("}\n\n");

    out.push_str("function defaultClockNs(config) {\n");
    out.push_str("  if (typeof config.clockNs === \"function\") {\n");
    out.push_str("    return BigInt(config.clockNs());\n");
    out.push_str("  }\n");
    out.push_str("  const hr = globalThis.process?.hrtime?.bigint;\n");
    out.push_str("  if (typeof hr === \"function\") {\n");
    out.push_str("    return hr.call(globalThis.process.hrtime);\n");
    out.push_str("  }\n");
    out.push_str("  const ms = globalThis.performance?.now?.() ?? Date.now();\n");
    out.push_str("  return BigInt(Math.trunc(ms * 1000000));\n");
    out.push_str("}\n\n");

    out.push_str("let fallbackRngState = 0x9e3779b97f4a7c15n;\n");
    out.push_str("function defaultRandomU64(config) {\n");
    out.push_str("  if (typeof config.randomU64 === \"function\") {\n");
    out.push_str("    return BigInt(config.randomU64());\n");
    out.push_str("  }\n");
    out.push_str("  if (typeof globalThis.crypto?.getRandomValues === \"function\") {\n");
    out.push_str("    const buf = new BigUint64Array(1);\n");
    out.push_str("    globalThis.crypto.getRandomValues(buf);\n");
    out.push_str("    return BigInt.asIntN(64, buf[0]);\n");
    out.push_str("  }\n");
    out.push_str(
        "  fallbackRngState = BigInt.asUintN(64, fallbackRngState + 0x9e3779b97f4a7c15n);\n",
    );
    out.push_str("  return BigInt.asIntN(64, fallbackRngState);\n");
    out.push_str("}\n\n");

    emit_mjs_loader_helper(out);
}

/// Emits the universal `loadWasmPair(source, imports)` helper into `out`.
///
/// # Arguments
/// * `out` - Output `.mjs` buffer.
fn emit_mjs_loader_helper(out: &mut String) {
    out.push_str("async function loadWasmPair(wasmSource, importObject) {\n");
    out.push_str("  const src = wasmSource ?? new URL(`./${WASM_FILENAME}`, import.meta.url);\n");
    out.push_str("  if (src instanceof WebAssembly.Module) {\n");
    out.push_str("    const instance = await WebAssembly.instantiate(src, importObject);\n");
    out.push_str("    return { module: src, instance };\n");
    out.push_str("  }\n");
    out.push_str("  if (src instanceof ArrayBuffer || ArrayBuffer.isView(src)) {\n");
    out.push_str("    const bytes = src instanceof ArrayBuffer ? src : new Uint8Array(src.buffer, src.byteOffset, src.byteLength);\n");
    out.push_str("    return await WebAssembly.instantiate(bytes, importObject);\n");
    out.push_str("  }\n");
    out.push_str(
        "  const urlObj = src instanceof URL ? src : new URL(String(src), import.meta.url);\n",
    );
    out.push_str("  if (urlObj.protocol === \"file:\") {\n");
    out.push_str("    const fsMod = await import(\"node:fs/promises\");\n");
    out.push_str("    const bytes = await fsMod.readFile(urlObj);\n");
    out.push_str("    return await WebAssembly.instantiate(bytes, importObject);\n");
    out.push_str("  }\n");
    out.push_str("  const respPromise = fetch(urlObj);\n");
    out.push_str("  if (typeof WebAssembly.instantiateStreaming === \"function\") {\n");
    out.push_str("    try {\n");
    out.push_str(
        "      return await WebAssembly.instantiateStreaming(respPromise, importObject);\n",
    );
    out.push_str("    } catch (_streamingErr) {\n");
    out.push_str("      const resp = await respPromise;\n");
    out.push_str(
        "      return await WebAssembly.instantiate(await resp.arrayBuffer(), importObject);\n",
    );
    out.push_str("    }\n");
    out.push_str("  }\n");
    out.push_str("  const resp = await respPromise;\n");
    out.push_str(
        "  return await WebAssembly.instantiate(await resp.arrayBuffer(), importObject);\n",
    );
    out.push_str("}\n\n");
}

/// Emits `[@@wasm_import]` adapter entries inside `instantiate(config)` into `out`.
///
/// # Arguments
/// * `out` - Output `.mjs` buffer.
/// * `imports` - Ordered [`WasmImportSpec`] slice.
fn emit_mjs_user_imports(out: &mut String, imports: &[WasmImportSpec]) {
    for imp in imports {
        let mod_esc = escape_js_string(&imp.import_module);
        let name_esc = escape_js_string(&imp.import_name);
        let pnames = sanitize_js_param_names(&imp.params);
        let plist = pnames.join(", ");
        let _ = writeln!(
            out,
            "  importObject[\"{mod_esc}\"] = Object.assign({{}}, importObject[\"{mod_esc}\"]);"
        );
        let _ = writeln!(
            out,
            "  if (typeof importObject[\"{mod_esc}\"][\"{name_esc}\"] !== \"function\") {{"
        );
        let _ = writeln!(
            out,
            "    importObject[\"{mod_esc}\"][\"{name_esc}\"] = ({plist}) => {{"
        );
        let _ = writeln!(
            out,
            "      const fn = config?.imports?.[\"{mod_esc}\"]?.[\"{name_esc}\"];"
        );
        let _ = writeln!(
            out,
            "      if (typeof fn !== \"function\") {{ throw new Error(\"missing WebAssembly import {mod_esc}.{name_esc}\"); }}"
        );
        let js_args: Vec<String> = pnames
            .iter()
            .zip(imp.params.iter())
            .map(|(pn, ps)| match ps.kind {
                WasmAbiValueKind::String => format!("readOcamlString({pn})"),
                WasmAbiValueKind::Bytes => format!("readOcamlBytes({pn})"),
                WasmAbiValueKind::Bool => format!("({pn} !== 0)"),
                WasmAbiValueKind::Int63
                | WasmAbiValueKind::Int32
                | WasmAbiValueKind::Int64
                | WasmAbiValueKind::Float64
                | WasmAbiValueKind::Unit
                | WasmAbiValueKind::TaggedValue => pn.clone(),
            })
            .collect();
        let _ = writeln!(out, "      const hostRes = fn({});", js_args.join(", "));
        if imp.return_kind != WasmAbiValueKind::Unit {
            let ret_expr = format_js_to_wasm_arg("hostRes", imp.return_kind);
            let _ = writeln!(out, "      return {ret_expr};");
        }
        out.push_str("    };\n");
        out.push_str("  }\n");
    }
}

/// Emits `[@@wasm_export]` wrapper closures inside `instantiate(config)` into `out`.
///
/// # Arguments
/// * `out` - Output `.mjs` buffer.
/// * `exports` - Ordered [`WasmExportSpec`] slice.
fn emit_mjs_export_wrappers(out: &mut String, exports: &[WasmExportSpec]) {
    out.push_str("  const wrappedExports = {\n");
    for exp in exports {
        let prop = format_js_prop_key(&exp.export_name);
        let esc_exp = escape_js_string(&exp.export_name);
        let pnames = sanitize_js_param_names(&exp.params);
        let plist = pnames.join(", ");
        let marshaled_args: Vec<String> = pnames
            .iter()
            .zip(exp.params.iter())
            .map(|(pn, ps)| format_js_to_wasm_arg(pn, ps.kind))
            .collect();
        let _ = writeln!(out, "    {prop}({plist}) {{");
        let _ = writeln!(out, "      const targetFn = rawExports[\"{esc_exp}\"];");
        let _ = writeln!(
            out,
            "      if (typeof targetFn !== \"function\") {{ throw new Error(\"missing WebAssembly export {esc_exp}\"); }}"
        );
        let _ = writeln!(
            out,
            "      const rawRes = targetFn({});",
            marshaled_args.join(", ")
        );
        let _ = writeln!(
            out,
            "      {}",
            format_wasm_to_js_return("rawRes", exp.return_kind)
        );
        out.push_str("    },\n");
    }
    out.push_str("  };\n");
}

/// Generates a 100% SPDX-headed, `JSDoc`-documented universal ES Module (`.mjs`) loader for `spec`.
///
/// # Arguments
/// * `spec` - Merged [`WasmModuleBindingsSpec`] describing `[@@wasm_export]` and `[@@wasm_import]` bindings.
/// * `wasm_filename` - Companion `.wasm` filename (`"app.wasm"`).
///
/// # Returns
/// UTF-8 `.mjs` source passing `olang_quality::doc_audit::audit_js_ts_module_source`.
#[must_use]
pub fn generate_esm_mjs_source(spec: &WasmModuleBindingsSpec, wasm_filename: &str) -> String {
    let mut out = String::with_capacity(4096);
    emit_mjs_preamble(&mut out, wasm_filename);

    out.push_str("/**\n");
    out.push_str(" * Instantiates the `olang` `WebAssembly` module, runs `_initialize()`, and wraps exports.\n");
    out.push_str(" *\n");
    out.push_str(" * @param {object} [config] - Optional host I/O, clock, CSPRNG, and custom Wasm source configuration.\n");
    out.push_str(" * @returns {Promise<object>} Initialized `olang` instance, linear memory, and typed OCaml exports.\n");
    out.push_str(" */\n");
    out.push_str("export async function instantiate(config = {}) {\n");
    out.push_str("  let liveExports = null;\n");
    out.push_str("  const getMemory = () => liveExports?.memory ?? config.memory;\n");
    out.push_str("  const marshalBytesToOcaml = (bytesInput) => {\n");
    out.push_str("    const view = bytesInput instanceof Uint8Array ? bytesInput : new Uint8Array(bytesInput);\n");
    out.push_str("    const len = view.byteLength >>> 0;\n");
    out.push_str(
        "    if (len === 0) { return liveExports.olang_wasm_alloc_ocaml_string(0, 0); }\n",
    );
    out.push_str("    const scratch = liveExports.olang_wasm_alloc(len) >>> 0;\n");
    out.push_str("    new Uint8Array(getMemory().buffer, scratch, len).set(view);\n");
    out.push_str("    const val = liveExports.olang_wasm_alloc_ocaml_string(scratch, len);\n");
    out.push_str("    liveExports.olang_wasm_free(scratch, len);\n");
    out.push_str("    return val;\n");
    out.push_str("  };\n");
    out.push_str("  const marshalStringToOcaml = (text) => marshalBytesToOcaml(UTF8_ENCODER.encode(String(text)));\n");
    out.push_str("  const readOcamlBytes = (val) => {\n");
    out.push_str("    const ptr = liveExports.olang_wasm_ocaml_string_ptr(val) >>> 0;\n");
    out.push_str("    const len = liveExports.olang_wasm_ocaml_string_len(val) >>> 0;\n");
    out.push_str("    return len === 0 ? new Uint8Array(0) : new Uint8Array(getMemory().buffer, ptr, len).slice();\n");
    out.push_str("  };\n");
    out.push_str("  const readOcamlString = (val) => {\n");
    out.push_str("    const ptr = liveExports.olang_wasm_ocaml_string_ptr(val) >>> 0;\n");
    out.push_str("    const len = liveExports.olang_wasm_ocaml_string_len(val) >>> 0;\n");
    out.push_str("    return len === 0 ? \"\" : UTF8_DECODER.decode(new Uint8Array(getMemory().buffer, ptr, len));\n");
    out.push_str("  };\n");
    out.push_str("  const importObject = Object.assign({}, config.imports ?? {});\n");
    out.push_str("  importObject.olang_host = Object.assign({\n");
    out.push_str("    olang_host_write(fd, ptr, len) {\n");
    out.push_str("      const n = len >>> 0;\n");
    out.push_str("      if (n === 0) { return 0; }\n");
    out.push_str("      const text = UTF8_DECODER.decode(new Uint8Array(getMemory().buffer, ptr >>> 0, n));\n");
    out.push_str("      writeHostStream(fd | 0, text, config);\n");
    out.push_str("      return n | 0;\n");
    out.push_str("    },\n");
    out.push_str("    olang_host_clock_ns() { return defaultClockNs(config); },\n");
    out.push_str("    olang_host_random_u64() { return defaultRandomU64(config); },\n");
    out.push_str("  }, importObject.olang_host ?? {});\n");

    emit_mjs_user_imports(&mut out, &spec.imports);

    out.push_str("  const loaded = await loadWasmPair(config.wasmSource, importObject);\n");
    out.push_str("  const rawExports = loaded.instance.exports;\n");
    out.push_str("  liveExports = rawExports;\n");
    out.push_str("  if (typeof rawExports._initialize === \"function\") {\n");
    out.push_str("    rawExports._initialize();\n");
    out.push_str("  }\n");

    emit_mjs_export_wrappers(&mut out, &spec.exports);

    out.push_str("  return {\n");
    out.push_str("    module: loaded.module,\n");
    out.push_str("    instance: loaded.instance,\n");
    out.push_str("    memory: rawExports.memory,\n");
    out.push_str("    rawExports,\n");
    out.push_str("    exports: Object.freeze(wrappedExports),\n");
    out.push_str("  };\n");
    out.push_str("}\n");
    out
}

/// Generates a 100% SPDX-headed, `TSDoc`-documented `TypeScript` declaration file (`.d.ts`) for `spec`.
///
/// # Arguments
/// * `spec` - Merged [`WasmModuleBindingsSpec`].
/// * `wasm_filename` - Companion `.wasm` filename (`"app.wasm"`).
///
/// # Returns
/// UTF-8 `.d.ts` source passing `olang_quality::doc_audit::audit_js_ts_module_source`.
#[must_use]
pub fn generate_typescript_dts_source(
    spec: &WasmModuleBindingsSpec,
    wasm_filename: &str,
) -> String {
    let esc_wasm = escape_js_string(wasm_filename);
    let mut out = String::with_capacity(2048);
    out.push_str("// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n");
    out.push_str("/**\n");
    let _ = writeln!(
        out,
        " * Strict `TypeScript` host bindings declarations for `{esc_wasm}`."
    );
    out.push_str(" */\n\n");

    out.push_str("/**\n");
    out.push_str(" * Default companion `.wasm` filename resolved relative to the ES module.\n");
    out.push_str(" */\n");
    let _ = writeln!(
        out,
        "export declare const WASM_FILENAME = \"{esc_wasm}\";\n"
    );

    out.push_str("/**\n");
    out.push_str(" * Host configuration callbacks and custom `WebAssembly` binary source.\n");
    out.push_str(" */\n");
    out.push_str("export interface OlangHostConfig {\n");
    out.push_str("  /** Optional URL, binary buffer, or precompiled `WebAssembly.Module`. */\n");
    out.push_str("  readonly wasmSource?: string | URL | BufferSource | WebAssembly.Module;\n");
    out.push_str("  /** Optional UTF-8 `stdout` (`fd = 1`) sink callback. */\n");
    out.push_str("  readonly stdout?: (chunk: string) => void;\n");
    out.push_str("  /** Optional UTF-8 `stderr` (`fd = 2`) sink callback. */\n");
    out.push_str("  readonly stderr?: (chunk: string) => void;\n");
    out.push_str("  /** Optional monotonic nanosecond clock callback. */\n");
    out.push_str("  readonly clockNs?: () => bigint;\n");
    out.push_str("  /** Optional 64-bit CSPRNG entropy callback. */\n");
    out.push_str("  readonly randomU64?: () => bigint;\n");
    out.push_str(
        "  /** Optional additional `WebAssembly.Imports` namespaces (`[@@wasm_import]`). */\n",
    );
    out.push_str("  readonly imports?: WebAssembly.Imports;\n");
    out.push_str("}\n\n");

    out.push_str("/**\n");
    out.push_str(
        " * Low-level `WebAssembly` instance exports including linear memory and string helpers.\n",
    );
    out.push_str(" */\n");
    out.push_str("export interface OlangRawExports extends WebAssembly.Exports {\n");
    out.push_str("  /** Primary exported `WebAssembly.Memory` linear memory. */\n");
    out.push_str("  readonly memory: WebAssembly.Memory;\n");
    out.push_str(
        "  /** Idempotent reactor startup initializer (`--wasm-exec-model=reactor`). */\n",
    );
    out.push_str("  readonly _initialize?: () => void;\n");
    out.push_str("  /** Allocates a 16-byte-aligned scratch buffer in linear memory. */\n");
    out.push_str("  readonly olang_wasm_alloc?: (byteLen: number) => number;\n");
    out.push_str("  /** Releases a scratch buffer allocated by `olang_wasm_alloc`. */\n");
    out.push_str("  readonly olang_wasm_free?: (ptr: number, byteLen: number) => void;\n");
    out.push_str("  /** Allocates a managed OCaml `String_tag` block copied from `[ptr .. ptr + byteLen)`. */\n");
    out.push_str(
        "  readonly olang_wasm_alloc_ocaml_string?: (ptr: number, byteLen: number) => bigint;\n",
    );
    out.push_str(
        "  /** Returns the linear-memory byte offset of an OCaml `string`/`bytes` value. */\n",
    );
    out.push_str("  readonly olang_wasm_ocaml_string_ptr?: (val: bigint) => number;\n");
    out.push_str("  /** Returns the exact byte length of an OCaml `string`/`bytes` value. */\n");
    out.push_str("  readonly olang_wasm_ocaml_string_len?: (val: bigint) => number;\n");
    out.push_str("}\n\n");

    out.push_str("/**\n");
    out.push_str(" * Marshaled `[@@wasm_export]` OCaml functions exposed to `JavaScript` and `TypeScript`.\n");
    out.push_str(" */\n");
    out.push_str("export interface OlangExports {\n");
    for exp in &spec.exports {
        let prop = format_js_prop_key(&exp.export_name);
        let pnames = sanitize_js_param_names(&exp.params);
        let typed_params: Vec<String> = pnames
            .iter()
            .zip(exp.params.iter())
            .map(|(pn, ps)| format!("{pn}: {}", ps.kind.ts_param_type()))
            .collect();
        let _ = writeln!(
            out,
            "  /** Exported OCaml binding `{}` (`[@@wasm_export \"{}\"]`). */",
            exp.ocaml_name,
            escape_js_string(&exp.export_name)
        );
        let _ = writeln!(
            out,
            "  readonly {prop}: ({}) => {};",
            typed_params.join(", "),
            exp.return_kind.ts_return_type()
        );
    }
    out.push_str("}\n\n");

    out.push_str("/**\n");
    out.push_str(" * Instantiated `olang` `WebAssembly` module handle.\n");
    out.push_str(" */\n");
    out.push_str("export interface OlangInstance<TExports = OlangExports> {\n");
    out.push_str("  /** Compiled `WebAssembly.Module`. */\n");
    out.push_str("  readonly module: WebAssembly.Module;\n");
    out.push_str("  /** Live `WebAssembly.Instance`. */\n");
    out.push_str("  readonly instance: WebAssembly.Instance;\n");
    out.push_str("  /** Exported `WebAssembly.Memory`. */\n");
    out.push_str("  readonly memory: WebAssembly.Memory;\n");
    out.push_str("  /** Unwrapped `WebAssembly` C-ABI exports. */\n");
    out.push_str("  readonly rawExports: OlangRawExports;\n");
    out.push_str("  /** Marshaled OCaml `[@@wasm_export]` functions. */\n");
    out.push_str("  readonly exports: Readonly<TExports>;\n");
    out.push_str("}\n\n");

    out.push_str("/**\n");
    out.push_str(" * Loads, instantiates, and initializes the `olang` `WebAssembly` module.\n");
    out.push_str(" *\n");
    out.push_str(
        " * @param config - Optional host I/O, clock, CSPRNG, and Wasm binary source overrides.\n",
    );
    out.push_str(
        " * @returns Promise resolving to the initialized `OlangInstance<OlangExports>`.\n",
    );
    out.push_str(" */\n");
    out.push_str("export declare function instantiate(\n");
    out.push_str("  config?: OlangHostConfig\n");
    out.push_str("): Promise<OlangInstance<OlangExports>>;\n");
    out
}

/// Sanitizes an arbitrary identifier into a valid WASI Preview 2 kebab-case WIT identifier.
///
/// # Arguments
/// * `raw` - Input identifier (`"my_func"`, `"Demo"`, `"type"`, etc.).
/// * `fallback` - Non-empty fallback stem if `raw` contains no ASCII alphanumeric characters.
///
/// # Returns
/// Valid lowercase kebab-case WIT identifier avoiding reserved WIT keywords.
#[must_use]
pub fn sanitize_wit_ident(raw: &str, fallback: &str) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut cur = String::new();
    for ch in raw.chars() {
        if ch.is_ascii_uppercase() {
            if !cur.is_empty() {
                parts.push(std::mem::take(&mut cur));
            }
            cur.push(ch.to_ascii_lowercase());
        } else if ch.is_ascii_lowercase() || ch.is_ascii_digit() {
            cur.push(ch);
        } else if !cur.is_empty() {
            parts.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        parts.push(cur);
    }
    parts.retain(|seg| !seg.is_empty());
    if parts.is_empty() {
        return fallback.to_owned();
    }
    for seg in &mut parts {
        if seg.as_bytes().first().is_some_and(u8::is_ascii_digit) {
            seg.insert(0, 'x');
        }
    }
    let joined = parts.join("-");
    if WIT_RESERVED_WORDS.contains(&joined.as_str()) {
        format!("fn-{joined}")
    } else {
        joined
    }
}

/// Deduplicates kebab-case WIT parameter identifiers within a single `func(...)` signature.
///
/// # Arguments
/// * `params` - Ordered [`WasmParamSpec`] slice.
///
/// # Returns
/// Ordered `(wit_param_name, wit_type)` pairs.
fn build_wit_params(params: &[WasmParamSpec]) -> Vec<(String, &'static str)> {
    let mut used = BTreeSet::new();
    let mut out = Vec::with_capacity(params.len());
    for (idx, p) in params.iter().enumerate() {
        let wit_ty = p.kind.wit_type().unwrap_or("s32");
        let base = sanitize_wit_ident(&p.name, &format!("arg{idx}"));
        let mut candidate = base.clone();
        let mut suffix: usize = 1;
        while !used.insert(candidate.clone()) {
            candidate = format!("{base}-{suffix}");
            suffix = suffix.saturating_add(1);
        }
        out.push((candidate, wit_ty));
    }
    out
}

/// Emits a single documented WIT `func(...)` signature inside an `interface` block.
///
/// # Arguments
/// * `out` - Output `.wit` buffer.
/// * `wit_fn` - Deduplicated kebab-case WIT function name.
/// * `summary` - Human-readable summary line.
/// * `params` - [`WasmParamSpec`] slice.
/// * `return_kind` - [`WasmAbiValueKind`] return representation.
fn emit_wit_interface_func(
    out: &mut String,
    wit_fn: &str,
    summary: &str,
    params: &[WasmParamSpec],
    return_kind: WasmAbiValueKind,
) {
    let wit_params = build_wit_params(params);
    let _ = writeln!(out, "  /// {summary}");
    for (pname, pty) in &wit_params {
        let _ = writeln!(out, "  /// * `{pname}` - Parameter of WIT type `{pty}`.");
    }
    if let Some(ret_ty) = return_kind.wit_type() {
        let _ = writeln!(out, "  /// Returns `{ret_ty}` result.");
    }
    let sig_params: Vec<String> = wit_params
        .iter()
        .map(|(n, t)| format!("{n}: {t}"))
        .collect();
    if let Some(ret_ty) = return_kind.wit_type() {
        let _ = writeln!(
            out,
            "  {wit_fn}: func({}) -> {ret_ty};",
            sig_params.join(", ")
        );
    } else {
        let _ = writeln!(out, "  {wit_fn}: func({});", sig_params.join(", "));
    }
}

/// Generates a 100% SPDX-headed, `///`-documented WASI Preview 2 `.wit` definition for `spec`.
///
/// # Arguments
/// * `spec` - Merged [`WasmModuleBindingsSpec`].
/// * `stem` - Artifact stem (`"demo"`).
///
/// # Returns
/// UTF-8 `.wit` source passing `olang_quality::doc_audit::audit_wit_source`.
#[must_use]
pub fn generate_wit_source(spec: &WasmModuleBindingsSpec, stem: &str) -> String {
    let pkg_ident = sanitize_wit_ident(stem, "app");
    let world_ident = format!("{pkg_ident}-world");
    let mut out = String::with_capacity(2048);
    out.push_str("// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n");
    let _ = writeln!(
        out,
        "/// WASI Preview 2 Component Model package generated by `olang` for `{}`.",
        spec.unit_name
    );
    let _ = writeln!(out, "package olang:{pkg_ident}@0.1.0;\n");

    let mut import_groups: BTreeMap<String, Vec<&WasmImportSpec>> = BTreeMap::new();
    for imp in &spec.imports {
        let iface = sanitize_wit_ident(&imp.import_module, "host-imports");
        let iface_name = if iface == "exports" || iface == world_ident {
            format!("import-{iface}")
        } else {
            iface
        };
        import_groups.entry(iface_name).or_default().push(imp);
    }

    for (iface_name, group) in &import_groups {
        let _ = writeln!(
            out,
            "/// Imported host interface `{iface_name}` required by `{}`.",
            spec.unit_name
        );
        let _ = writeln!(out, "interface {iface_name} {{");
        let mut used_fns = BTreeSet::new();
        for (idx, imp) in group.iter().enumerate() {
            let base = sanitize_wit_ident(&imp.import_name, &format!("imp{idx}"));
            let mut fn_name = base.clone();
            let mut n: usize = 1;
            while !used_fns.insert(fn_name.clone()) {
                fn_name = format!("{base}-{n}");
                n = n.saturating_add(1);
            }
            let summary = format!(
                "Host import `{}.{}` bound to OCaml `{}`.",
                imp.import_module, imp.import_name, imp.ocaml_name
            );
            emit_wit_interface_func(&mut out, &fn_name, &summary, &imp.params, imp.return_kind);
        }
        out.push_str("}\n\n");
    }

    if !spec.exports.is_empty() {
        let _ = writeln!(
            out,
            "/// Exported `[@@wasm_export]` OCaml functions from `{}`.",
            spec.unit_name
        );
        out.push_str("interface exports {\n");
        let mut used_fns = BTreeSet::new();
        for (idx, exp) in spec.exports.iter().enumerate() {
            let base = sanitize_wit_ident(&exp.export_name, &format!("exp{idx}"));
            let mut fn_name = base.clone();
            let mut n: usize = 1;
            while !used_fns.insert(fn_name.clone()) {
                fn_name = format!("{base}-{n}");
                n = n.saturating_add(1);
            }
            let summary = format!(
                "Exported OCaml function `{}` (`[@@wasm_export \"{}\"]`).",
                exp.ocaml_name, exp.export_name
            );
            emit_wit_interface_func(&mut out, &fn_name, &summary, &exp.params, exp.return_kind);
        }
        out.push_str("}\n\n");
    }

    let _ = writeln!(
        out,
        "/// Component world `{world_ident}` describing the `olang` module boundary."
    );
    let _ = writeln!(out, "world {world_ident} {{");
    for iface_name in import_groups.keys() {
        let _ = writeln!(out, "  import {iface_name};");
    }
    if !spec.exports.is_empty() {
        out.push_str("  export exports;\n");
    }
    out.push_str("}\n");
    out
}

/// Writes requested `.mjs`, `.d.ts`, and `.wit` host bindings alongside `wasm_out` according to `mode`.
///
/// # Arguments
/// * `unit_specs` - Per-unit [`WasmModuleBindingsSpec`] descriptors collected during compilation.
/// * `wasm_out` - Output `.wasm` binary path (`foo/app.wasm` -> `foo/app.{mjs,d.ts,wit}`).
/// * `mode` - Active [`WasmBindingsMode`].
/// * `triple` - Target [`TargetTriple`].
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// [`EmittedWasmBindings`] recording every written companion file path.
///
/// # Errors
/// Returns [`OlangError::WasmBindingsGeneration`] on duplicate/conflicting bindings or [`OlangError::Io`] on write failure.
pub fn emit_wasm_host_bindings(
    unit_specs: &[WasmModuleBindingsSpec],
    wasm_out: &Path,
    mode: WasmBindingsMode,
    triple: &TargetTriple,
    fs: &dyn FsPort,
) -> OlangResult<EmittedWasmBindings> {
    if mode == WasmBindingsMode::Disabled {
        return Ok(EmittedWasmBindings::default());
    }
    let merged = merge_wasm_module_bindings(unit_specs, wasm_out, triple)?;
    let wasm_filename = wasm_out
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("a.wasm");
    let stem = wasm_out
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("app");

    let mut emitted = EmittedWasmBindings::default();
    if mode.emits_esm_ts() {
        let mjs_path = wasm_out.with_extension("mjs");
        let dts_path = wasm_out.with_extension("d.ts");
        let mjs_src = generate_esm_mjs_source(&merged, wasm_filename);
        let dts_src = generate_typescript_dts_source(&merged, wasm_filename);
        fs.write_bytes(&mjs_path, mjs_src.as_bytes())?;
        fs.write_bytes(&dts_path, dts_src.as_bytes())?;
        emitted.mjs_path = Some(mjs_path);
        emitted.dts_path = Some(dts_path);
    }
    if mode.emits_wit() {
        let wit_path = wasm_out.with_extension("wit");
        let wit_src = generate_wit_source(&merged, stem);
        fs.write_bytes(&wit_path, wit_src.as_bytes())?;
        emitted.wit_path = Some(wit_path);
    }
    Ok(emitted)
}
