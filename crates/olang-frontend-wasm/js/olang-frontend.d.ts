// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
/**
 * TypeScript type declarations for the `olang-frontend-wasm` Browser and Node.js ES Module SDK.
 *
 * @module olang-frontend
 */

/**
 * Pure-frontend OCaml 5.5.2 compiler phase identifier accepted by `olang-frontend-wasm`.
 */
export type WasmFrontendPhase =
  | "preprocess"
  | "dump_tokens"
  | "format_unparse"
  | "format_source"
  | "type_and_effect_check"
  | "dump_symbols"
  | "emit_cmi"
  | "complete_at"
  | "hover_at";

/**
 * Embedded 80-unit OCaml 5.5.2 virtual standard library resolution policy.
 */
export type StdlibMode = "embedded_stdlib" | "core_prelude_only";

/**
 * Diagnostic severity classification.
 */
export type WasmDiagnosticSeverity = "warning" | "error";

/**
 * Overall response execution status.
 */
export type WasmResponseStatus = "ok" | "error";

/**
 * Frozen map of all 9 pure-frontend compiler phase identifiers.
 */
export declare const OLANG_FRONTEND_PHASES: Readonly<{
  /** `-E` source normalization and `#line` preprocessing. */
  PREPROCESS: "preprocess";
  /** `-dump-tokens` UTF-8 lexical token dump. */
  DUMP_TOKENS: "dump_tokens";
  /** `-fdebug-unparse` canonical OCaml 5.5.2 AST unparser. */
  FORMAT_UNPARSE: "format_unparse";
  /** `-format` comment-preserving Wadler-Lindig OCaml 5.5.2 source formatter. */
  FORMAT_SOURCE: "format_source";
  /** `-fsyntax-only` full Hindley-Milner, GADT, functor, row, and algebraic effect typechecker. */
  TYPE_AND_EFFECT_CHECK: "type_and_effect_check";
  /** `-fdebug-dump-symbols` resolved `DEF`/`REF` symbol dump. */
  DUMP_SYMBOLS: "dump_symbols";
  /** `-emit-cmi` verified `.ocmi` interface compilation. */
  EMIT_CMI: "emit_cmi";
  /** `-complete-at` error-recovering UTF-16 completion query. */
  COMPLETE_AT: "complete_at";
  /** `-hover-at` error-recovering UTF-16 hover query. */
  HOVER_AT: "hover_at";
}>;

/**
 * Frozen map of embedded OCaml 5.5.2 virtual standard library resolution modes.
 */
export declare const OLANG_STDLIB_MODES: Readonly<{
  /** Expose all 80 embedded OCaml 5.5.2 `stdlib/*.mli` interfaces in memory. */
  EMBEDDED_STDLIB: "embedded_stdlib";
  /** Restrict checking to the core prelude and explicit workspace units (`--no-stdlib`). */
  CORE_PRELUDE_ONLY: "core_prelude_only";
}>;

/**
 * Structured source-coordinate diagnostic emitted during OCaml 5.5.2 compilation.
 */
export interface WasmDiagnostic {
  /** Logical `.ml` or `.mli` source file path. */
  file: string;
  /** 1-based logical line number (`0` for non-source request errors). */
  line: number;
  /** 1-based UTF-8 column number (`0` for non-source request errors). */
  column: number;
  /** Diagnostic severity (`"warning"` or `"error"`). */
  severity: WasmDiagnosticSeverity;
  /** Human-readable diagnostic message. */
  message: string;
}

/**
 * SHA-256-enveloped `OLANGCMI\x01` compiled module interface artifact returned by `compileCmi`.
 */
export interface CompiledCmiArtifact {
  /** Capitalized OCaml module identifier (e.g. `"Math"`). */
  module_name: string;
  /** Canonical lowercase `.ocmi` filename (e.g. `"math.ocmi"`). */
  ocmi_filename: string;
  /** Canonical multi-line OCaml 5.5.2 module signature text. */
  canonical_signature: string;
  /** Lowercase hexadecimal encoding of `ocmi_bytes`. */
  ocmi_hex: string;
  /** Raw `.ocmi` binary payload byte values (`0..=255`). */
  ocmi_bytes: number[];
}

/**
 * Structured IDE completion candidate returned by `completeAt`.
 */
export interface WasmCompletionItem {
  /** Identifier inserted or matched at the cursor (`"map"`, `"fold_left"`). */
  label: string;
  /** LSP 3.17 `CompletionItemKind` numeric code. */
  kind: number;
  /** Inferred OCaml 5.5.2 type scheme or declaration detail. */
  detail: string;
}

/**
 * Structured IDE hover card returned by `hoverAt`.
 */
export interface WasmHoverInfo {
  /** Rendered Markdown hover card (` ```ocaml\n...\n``` `). */
  markdown: string;
  /** Canonical OCaml 5.5.2 inferred type string. */
  inferred_type: string;
  /** 0-based inclusive start line of the hovered span. */
  start_line: number;
  /** 0-based inclusive UTF-16 start character offset of the hovered span. */
  start_character: number;
  /** 0-based exclusive end line of the hovered span. */
  end_line: number;
  /** 0-based exclusive UTF-16 end character offset of the hovered span. */
  end_character: number;
}

/**
 * Per-call options accepted by `OlangFrontend` convenience phase methods.
 */
export interface FrontendPhaseOptions {
  /** Logical `.ml` or `.mli` filename of the primary unit (defaults to `"main.ml"`). */
  filename?: string;
  /** Virtual multi-file workspace (`{ "helper.mli": "val f : int -> int" }`). */
  virtualFiles?: Record<string, string>;
  /** Snake-case alias for `virtualFiles`. */
  virtual_files?: Record<string, string>;
  /** Precompiled `.ocmi` binary payloads (`{ "helper.ocmi": Uint8Array | number[] }`). */
  precompiledCmis?: Record<string, Uint8Array | number[]>;
  /** Snake-case alias for `precompiledCmis`. */
  precompiled_cmis?: Record<string, Uint8Array | number[]>;
  /** Embedded 80-unit OCaml 5.5.2 virtual stdlib mode. */
  stdlibMode?: StdlibMode;
  /** Snake-case alias for `stdlibMode`. */
  stdlib_mode?: StdlibMode;
  /** Shorthand flag selecting `"core_prelude_only"` when `true`. */
  noStdlib?: boolean;
  /** Optional 0-based cursor line index. */
  cursorLine?: number;
  /** Snake-case alias for `cursorLine`. */
  cursor_line?: number;
  /** Optional 0-based UTF-16 code-unit character offset. */
  cursorCharacter?: number;
  /** Snake-case alias for `cursorCharacter`. */
  cursor_character?: number;
}

/**
 * Low-level JSON request payload consumed by `OlangFrontend.runRequest`.
 */
export interface FrontendWasmRequest {
  /** Pure-frontend compiler phase to execute. */
  phase?: WasmFrontendPhase;
  /** Logical `.ml` or `.mli` filename of the primary unit. */
  filename?: string;
  /** UTF-8 OCaml 5.5.2 source code of the primary unit. */
  source: string;
  /** Optional virtual multi-file workspace mapping relative filenames to UTF-8 OCaml sources. */
  virtual_files?: Record<string, string>;
  /** Optional precompiled `.ocmi` binary payloads keyed by `.ocmi` filename. */
  precompiled_cmis?: Record<string, number[]>;
  /** Embedded 80-unit OCaml 5.5.2 virtual stdlib policy. */
  stdlib_mode?: StdlibMode;
  /** Optional 0-based cursor line index for `"complete_at"` and `"hover_at"`. */
  cursor_line?: number;
  /** Optional 0-based UTF-16 code-unit character offset for `"complete_at"` and `"hover_at"`. */
  cursor_character?: number;
}

/**
 * Structured JSON response payload returned by every `OlangFrontend` method.
 */
export interface FrontendWasmResponse {
  /** Execution outcome (`"ok"` or `"error"`). */
  status: WasmResponseStatus;
  /** Executed compiler phase. */
  phase: WasmFrontendPhase;
  /** Capitalized OCaml compilation-unit name (`"Main"`, `"Api"`, etc.). */
  unit_name: string;
  /** Primary textual output for the phase. */
  output: string;
  /** Canonical inferred OCaml 5.5.2 module signature when semantic analysis succeeded. */
  inferred_signature: string | null;
  /** Compiled `.ocmi` artifact for the primary unit when `phase === "emit_cmi"` succeeded. */
  cmi_artifact: CompiledCmiArtifact | null;
  /** Compiled `.ocmi` artifacts for virtual workspace peer units keyed by `.ocmi` filename. */
  workspace_cmis: Record<string, CompiledCmiArtifact>;
  /** Ordered warning and error diagnostics. */
  diagnostics: WasmDiagnostic[];
  /** Ordered completion candidates populated when `phase === "complete_at"`. */
  completions: WasmCompletionItem[];
  /** Structured hover card populated when `phase === "hover_at"` resolved a target. */
  hover: WasmHoverInfo | null;
}

/**
 * Valid WebAssembly module sources accepted by `createOlangFrontend`.
 */
export type OlangWasmSource =
  | WebAssembly.Instance
  | WebAssembly.Module
  | BufferSource
  | Response
  | Promise<Response>;

/**
 * Converts a `CompiledCmiArtifact`'s `ocmi_bytes` number array into a fresh `Uint8Array`.
 *
 * @param artifact - Compiled `.ocmi` artifact descriptor.
 * @returns Binary `OLANGCMI\x01` payload as a `Uint8Array`.
 */
export declare function cmiBytesToUint8Array(artifact: CompiledCmiArtifact): Uint8Array;

/**
 * High-level OCaml 5.5.2 WebAssembly compiler frontend client wrapping `olang_frontend_wasm.wasm`.
 */
export declare class OlangFrontend {
  /**
   * Wraps an instantiated `olang_frontend_wasm.wasm` `WebAssembly.Instance`.
   *
   * @param instance - Instantiated WebAssembly module exporting the `olang_fe_*` ABI.
   */
  constructor(instance: WebAssembly.Instance);

  /**
   * Underlying `WebAssembly.Instance`.
   */
  readonly instance: WebAssembly.Instance;

  /**
   * Returns the compiler frontend version string (`"olang-frontend-wasm 0.0.2"`).
   *
   * @returns Compiler frontend version banner.
   */
  version(): string;

  /**
   * Executes a raw `FrontendWasmRequest` over WebAssembly linear memory.
   *
   * @param request - Structured JSON request payload.
   * @returns Parsed `FrontendWasmResponse`.
   */
  runRequest(request: FrontendWasmRequest): FrontendWasmResponse;

  /**
   * Runs OCaml source preprocessing and `#line` directive normalization (`-E`).
   *
   * @param source - UTF-8 OCaml `.ml` or `.mli` source code.
   * @param options - Optional `filename` and workspace options.
   * @returns `FrontendWasmResponse` with preprocessed `output`.
   */
  preprocess(source: string, options?: FrontendPhaseOptions): FrontendWasmResponse;

  /**
   * Tokenizes OCaml 5.5.2 UTF-8 source text and returns the formatted token stream (`-dump-tokens`).
   *
   * @param source - UTF-8 OCaml `.ml` or `.mli` source code.
   * @param options - Optional `filename` and workspace options.
   * @returns `FrontendWasmResponse` with token dump in `output`.
   */
  tokenize(source: string, options?: FrontendPhaseOptions): FrontendWasmResponse;

  /**
   * Parses and canonically formats OCaml 5.5.2 `.ml` or `.mli` source code (`-fdebug-unparse`).
   *
   * @param source - UTF-8 OCaml `.ml` or `.mli` source code.
   * @param options - Optional `filename` (`"api.mli"` for interface formatting).
   * @returns `FrontendWasmResponse` with formatted OCaml source in `output`.
   */
  format(source: string, options?: FrontendPhaseOptions): FrontendWasmResponse;

  /**
   * Parses and canonically formats OCaml 5.5.2 `.ml` or `.mli` source code while preserving comments (`-format`).
   *
   * @param source - UTF-8 OCaml `.ml` or `.mli` source code.
   * @param options - Optional `filename` (`"api.mli"` for interface formatting).
   * @returns `FrontendWasmResponse` with comment-preserving formatted OCaml source in `output`.
   */
  formatSource(source: string, options?: FrontendPhaseOptions): FrontendWasmResponse;

  /**
   * Runs full OCaml 5.5.2 Hindley-Milner, GADT, functor, row/object, and algebraic effect checking (`-fsyntax-only`).
   *
   * @param source - UTF-8 OCaml `.ml` or `.mli` source code.
   * @param options - Optional `filename`, `virtualFiles`, `precompiledCmis`, and `stdlibMode`.
   * @returns `FrontendWasmResponse` with `inferred_signature` and structured `diagnostics`.
   */
  check(source: string, options?: FrontendPhaseOptions): FrontendWasmResponse;

  /**
   * Runs semantic resolution and returns the `DEF` / `REF` symbol table dump (`-fdebug-dump-symbols`).
   *
   * @param source - UTF-8 OCaml `.ml` or `.mli` source code.
   * @param options - Optional `filename`, `virtualFiles`, `precompiledCmis`, and `stdlibMode`.
   * @returns `FrontendWasmResponse` with `DEF`/`REF` symbol dump in `output`.
   */
  dumpSymbols(source: string, options?: FrontendPhaseOptions): FrontendWasmResponse;

  /**
   * Compiles `.ml` / `.mli` source (and virtual workspace peers) into verified `.ocmi` artifacts (`-emit-cmi`).
   *
   * @param source - UTF-8 OCaml `.ml` or `.mli` source code.
   * @param options - Optional `filename`, `virtualFiles`, `precompiledCmis`, and `stdlibMode`.
   * @returns `FrontendWasmResponse` with `cmi_artifact` and `workspace_cmis`.
   */
  compileCmi(source: string, options?: FrontendPhaseOptions): FrontendWasmResponse;

  /**
   * Computes error-recovering OCaml 5.5.2 completions at 0-based UTF-16 `(line, character)` against the 80-unit `stdlib`.
   *
   * @param source - UTF-8 OCaml `.ml` or `.mli` buffer (including broken buffers like `let y = List.`).
   * @param line - 0-based cursor line index.
   * @param character - 0-based UTF-16 code-unit character offset within `line`.
   * @param options - Optional `filename`, `virtualFiles`, `precompiledCmis`, and `stdlibMode`.
   * @returns `FrontendWasmResponse` with structured `completions` and broken-buffer `diagnostics`.
   */
  completeAt(
    source: string,
    line: number,
    character: number,
    options?: FrontendPhaseOptions,
  ): FrontendWasmResponse;

  /**
   * Computes error-recovering OCaml 5.5.2 hover type and signature info at 0-based UTF-16 `(line, character)`.
   *
   * @param source - UTF-8 OCaml `.ml` or `.mli` buffer.
   * @param line - 0-based cursor line index.
   * @param character - 0-based UTF-16 code-unit character offset within `line`.
   * @param options - Optional `filename`, `virtualFiles`, `precompiledCmis`, and `stdlibMode`.
   * @returns `FrontendWasmResponse` with structured `hover` card and broken-buffer `diagnostics`.
   */
  hoverAt(
    source: string,
    line: number,
    character: number,
    options?: FrontendPhaseOptions,
  ): FrontendWasmResponse;
}

/**
 * Instantiates `olang_frontend_wasm.wasm` and returns a ready `OlangFrontend` SDK client.
 *
 * @param wasmSource - `WebAssembly.Instance`, `WebAssembly.Module`, `BufferSource`, or `fetch` `Response`.
 * @param importObject - Optional WebAssembly host imports object.
 * @returns Initialized `OlangFrontend` client.
 */
export declare function createOlangFrontend(
  wasmSource: OlangWasmSource,
  importObject?: WebAssembly.Imports,
): Promise<OlangFrontend>;
