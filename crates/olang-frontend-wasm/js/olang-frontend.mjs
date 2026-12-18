// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
/**
 * Dependency-free Browser and Node.js ES Module SDK for `olang-frontend-wasm`
 * (clean-room OCaml 5.5.2 compiler frontend compiled to WebAssembly).
 *
 * @module olang-frontend
 */

const UTF8_ENCODER = new TextEncoder();
const UTF8_DECODER = new TextDecoder("utf-8", { fatal: true });

const REQUIRED_WASM_EXPORTS = Object.freeze([
  "memory",
  "olang_fe_alloc",
  "olang_fe_free",
  "olang_fe_run_json_ptr",
  "olang_fe_response_ptr",
  "olang_fe_response_len",
  "olang_fe_version_ptr",
  "olang_fe_version_len",
]);

/**
 * Frozen map of all 9 pure-frontend compiler phase identifiers accepted by `olang-frontend-wasm`.
 */
export const OLANG_FRONTEND_PHASES = Object.freeze({
  PREPROCESS: "preprocess",
  DUMP_TOKENS: "dump_tokens",
  FORMAT_UNPARSE: "format_unparse",
  FORMAT_SOURCE: "format_source",
  TYPE_AND_EFFECT_CHECK: "type_and_effect_check",
  DUMP_SYMBOLS: "dump_symbols",
  EMIT_CMI: "emit_cmi",
  COMPLETE_AT: "complete_at",
  HOVER_AT: "hover_at",
});

/**
 * Frozen map of embedded OCaml 5.5.2 virtual standard library resolution modes.
 */
export const OLANG_STDLIB_MODES = Object.freeze({
  EMBEDDED_STDLIB: "embedded_stdlib",
  CORE_PRELUDE_ONLY: "core_prelude_only",
});

/**
 * Converts a `CompiledCmiArtifact`'s raw `ocmi_bytes` array into a fresh `Uint8Array`.
 *
 * @param {object} artifact - Compiled `.ocmi` artifact returned in `cmi_artifact` or `workspace_cmis`.
 * @returns {Uint8Array} Binary `OLANGCMI\x01` payload bytes.
 */
export function cmiBytesToUint8Array(artifact) {
  if (!artifact || !Array.isArray(artifact.ocmi_bytes)) {
    throw new TypeError("cmiBytesToUint8Array expected a CompiledCmiArtifact with ocmi_bytes");
  }
  return Uint8Array.from(artifact.ocmi_bytes);
}

/**
 * Validates that a `WebAssembly.Instance` exports the complete `olang-frontend-wasm` C ABI.
 *
 * @param {WebAssembly.Instance} instance - Instantiated WebAssembly module instance.
 * @returns {object} Verified `instance.exports` record.
 */
function verifyFrontendExports(instance) {
  if (!instance || typeof instance !== "object" || !instance.exports) {
    throw new TypeError("OlangFrontend requires a valid WebAssembly.Instance");
  }
  const exportsObj = instance.exports;
  for (const name of REQUIRED_WASM_EXPORTS) {
    if (!(name in exportsObj)) {
      throw new Error(`WebAssembly instance is missing required export '${name}'`);
    }
  }
  return exportsObj;
}

/**
 * Builds a normalized `FrontendWasmRequest` object from `(phase, source, options)`.
 *
 * @param {string} phase - Target `OLANG_FRONTEND_PHASES` identifier.
 * @param {string} source - UTF-8 OCaml 5.5.2 `.ml` or `.mli` source code.
 * @param {object} [options] - Optional `filename`, `virtualFiles`, `precompiledCmis`, and `stdlibMode`.
 * @returns {object} Wire-ready `FrontendWasmRequest` JSON payload.
 */
function buildPhaseRequest(phase, source, options = {}) {
  if (typeof source !== "string") {
    throw new TypeError("OCaml source argument must be a UTF-8 string");
  }
  const opts = options ?? {};
  const filename = typeof opts.filename === "string" && opts.filename.length > 0
    ? opts.filename
    : "main.ml";
  const virtualFiles = opts.virtualFiles ?? opts.virtual_files ?? {};
  const rawCmis = opts.precompiledCmis ?? opts.precompiled_cmis ?? {};
  const precompiledCmis = {};
  for (const [key, val] of Object.entries(rawCmis)) {
    precompiledCmis[key] = val instanceof Uint8Array ? Array.from(val) : val;
  }
  const stdlibMode = opts.stdlibMode
    ?? opts.stdlib_mode
    ?? (opts.noStdlib === true
      ? OLANG_STDLIB_MODES.CORE_PRELUDE_ONLY
      : OLANG_STDLIB_MODES.EMBEDDED_STDLIB);
  const req = {
    phase,
    filename,
    source,
    virtual_files: virtualFiles,
    precompiled_cmis: precompiledCmis,
    stdlib_mode: stdlibMode,
  };
  const cursorLine = opts.cursorLine ?? opts.cursor_line;
  const cursorCharacter = opts.cursorCharacter ?? opts.cursor_character;
  if (typeof cursorLine === "number") {
    req.cursor_line = cursorLine;
  }
  if (typeof cursorCharacter === "number") {
    req.cursor_character = cursorCharacter;
  }
  return req;
}

/**
 * High-level wrapper around an instantiated `olang_frontend_wasm.wasm` module providing
 * in-memory OCaml 5.5.2 preprocessing, tokenization, canonical formatting, Hindley-Milner +
 * GADT + algebraic effect typechecking, symbol dumping, and multi-file `.ocmi` compilation.
 */
export class OlangFrontend {
  #instance;
  #exports;

  /**
   * Wraps an already-instantiated `olang_frontend_wasm.wasm` `WebAssembly.Instance`.
   *
   * @param {WebAssembly.Instance} instance - Instantiated `olang-frontend-wasm` module.
   */
  constructor(instance) {
    this.#instance = instance;
    this.#exports = verifyFrontendExports(instance);
  }

  /**
   * Returns the underlying `WebAssembly.Instance`.
   *
   * @returns {WebAssembly.Instance} Underlying WebAssembly instance.
   */
  get instance() {
    return this.#instance;
  }

  /**
   * Reads the static compiler version banner (`"olang-frontend-wasm 0.0.2"`) from linear memory.
   *
   * @returns {string} Compiler frontend version string.
   */
  version() {
    const ptr = this.#exports.olang_fe_version_ptr() >>> 0;
    const len = this.#exports.olang_fe_version_len() >>> 0;
    const view = new Uint8Array(this.#exports.memory.buffer, ptr, len);
    return UTF8_DECODER.decode(view);
  }

  /**
   * Marshals a `FrontendWasmRequest` JSON payload into linear memory, executes the Rust frontend,
   * frees the request slice, and decodes the `FrontendWasmResponse` JSON object.
   *
   * @param {object} request - Structured `FrontendWasmRequest` object.
   * @returns {object} Parsed `FrontendWasmResponse` object.
   */
  runRequest(request) {
    const jsonText = JSON.stringify(request ?? {});
    const reqBytes = UTF8_ENCODER.encode(jsonText);
    const byteLen = reqBytes.byteLength;
    const reqPtr = this.#exports.olang_fe_alloc(byteLen) >>> 0;
    if (reqPtr === 0) {
      throw new Error(`olang_fe_alloc failed to allocate ${byteLen} bytes`);
    }
    try {
      new Uint8Array(this.#exports.memory.buffer, reqPtr, byteLen).set(reqBytes);
      const returnedLen = this.#exports.olang_fe_run_json_ptr(reqPtr, byteLen) >>> 0;
      const respPtr = this.#exports.olang_fe_response_ptr() >>> 0;
      const respLen = this.#exports.olang_fe_response_len() >>> 0;
      const effectiveLen = respLen > 0 ? respLen : returnedLen;
      const respView = new Uint8Array(this.#exports.memory.buffer, respPtr, effectiveLen);
      const respText = UTF8_DECODER.decode(respView);
      return JSON.parse(respText);
    } finally {
      this.#exports.olang_fe_free(reqPtr, byteLen);
    }
  }

  /**
   * Runs OCaml source preprocessing and `# <line> "<file>"` normalization (`-E`).
   *
   * @param {string} source - UTF-8 OCaml `.ml` or `.mli` source text.
   * @param {object} [options] - Optional `filename` and workspace options.
   * @returns {object} `FrontendWasmResponse` containing preprocessed `output`.
   */
  preprocess(source, options = {}) {
    return this.runRequest(
      buildPhaseRequest(OLANG_FRONTEND_PHASES.PREPROCESS, source, options),
    );
  }

  /**
   * Tokenizes OCaml 5.5.2 UTF-8 source text and returns the canonical token stream dump (`-dump-tokens`).
   *
   * @param {string} source - UTF-8 OCaml `.ml` or `.mli` source text.
   * @param {object} [options] - Optional `filename` and workspace options.
   * @returns {object} `FrontendWasmResponse` containing formatted token lines in `output`.
   */
  tokenize(source, options = {}) {
    return this.runRequest(
      buildPhaseRequest(OLANG_FRONTEND_PHASES.DUMP_TOKENS, source, options),
    );
  }

  /**
   * Parses and canonically formats OCaml 5.5.2 `.ml` or `.mli` source code (`-fdebug-unparse`).
   *
   * @param {string} source - UTF-8 OCaml `.ml` or `.mli` source text.
   * @param {object} [options] - Optional `filename` (`"api.mli"` for interface formatting).
   * @returns {object} `FrontendWasmResponse` containing formatted OCaml code in `output`.
   */
  format(source, options = {}) {
    return this.runRequest(
      buildPhaseRequest(OLANG_FRONTEND_PHASES.FORMAT_UNPARSE, source, options),
    );
  }

  /**
   * Parses and canonically formats OCaml 5.5.2 `.ml` or `.mli` source code while preserving comments (`-format`).
   *
   * @param {string} source - UTF-8 OCaml `.ml` or `.mli` source text.
   * @param {object} [options] - Optional `filename` (`"api.mli"` for interface formatting).
   * @returns {object} `FrontendWasmResponse` containing comment-preserving formatted OCaml code in `output`.
   */
  formatSource(source, options = {}) {
    return this.runRequest(
      buildPhaseRequest(OLANG_FRONTEND_PHASES.FORMAT_SOURCE, source, options),
    );
  }

  /**
   * Runs full OCaml 5.5.2 type, GADT, functor, row/object, and algebraic effect checking (`-fsyntax-only`).
   *
   * @param {string} source - UTF-8 OCaml `.ml` or `.mli` source text.
   * @param {object} [options] - Optional `filename`, `virtualFiles`, `precompiledCmis`, and `stdlibMode`.
   * @returns {object} `FrontendWasmResponse` with `inferred_signature` and structured `diagnostics`.
   */
  check(source, options = {}) {
    return this.runRequest(
      buildPhaseRequest(OLANG_FRONTEND_PHASES.TYPE_AND_EFFECT_CHECK, source, options),
    );
  }

  /**
   * Runs semantic analysis and returns the resolved `DEF` / `REF` symbol table (`-fdebug-dump-symbols`).
   *
   * @param {string} source - UTF-8 OCaml `.ml` or `.mli` source text.
   * @param {object} [options] - Optional `filename`, `virtualFiles`, `precompiledCmis`, and `stdlibMode`.
   * @returns {object} `FrontendWasmResponse` containing `DEF`/`REF` symbol dump in `output`.
   */
  dumpSymbols(source, options = {}) {
    return this.runRequest(
      buildPhaseRequest(OLANG_FRONTEND_PHASES.DUMP_SYMBOLS, source, options),
    );
  }

  /**
   * Compiles `.ml` / `.mli` source (and any virtual workspace peer files) into SHA-256-verified `.ocmi` artifacts (`-emit-cmi`).
   *
   * @param {string} source - UTF-8 OCaml `.ml` or `.mli` source text.
   * @param {object} [options] - Optional `filename`, `virtualFiles`, `precompiledCmis`, and `stdlibMode`.
   * @returns {object} `FrontendWasmResponse` with `cmi_artifact` and `workspace_cmis`.
   */
  compileCmi(source, options = {}) {
    return this.runRequest(
      buildPhaseRequest(OLANG_FRONTEND_PHASES.EMIT_CMI, source, options),
    );
  }

  /**
   * Computes error-recovering OCaml 5.5.2 completions at 0-based UTF-16 `(line, character)` against the 80-unit `stdlib`.
   *
   * @param {string} source - UTF-8 OCaml `.ml` or `.mli` buffer (including broken buffers like `let y = List.`).
   * @param {number} line - 0-based cursor line index.
   * @param {number} character - 0-based UTF-16 code-unit character offset within `line`.
   * @param {object} [options] - Optional `filename`, `virtualFiles`, `precompiledCmis`, and `stdlibMode`.
   * @returns {object} `FrontendWasmResponse` with structured `completions` and broken-buffer `diagnostics`.
   */
  completeAt(source, line, character, options = {}) {
    const merged = { ...(options ?? {}), cursorLine: line, cursorCharacter: character };
    return this.runRequest(
      buildPhaseRequest(OLANG_FRONTEND_PHASES.COMPLETE_AT, source, merged),
    );
  }

  /**
   * Computes error-recovering OCaml 5.5.2 hover type and signature info at 0-based UTF-16 `(line, character)`.
   *
   * @param {string} source - UTF-8 OCaml `.ml` or `.mli` buffer.
   * @param {number} line - 0-based cursor line index.
   * @param {number} character - 0-based UTF-16 code-unit character offset within `line`.
   * @param {object} [options] - Optional `filename`, `virtualFiles`, `precompiledCmis`, and `stdlibMode`.
   * @returns {object} `FrontendWasmResponse` with structured `hover` card and broken-buffer `diagnostics`.
   */
  hoverAt(source, line, character, options = {}) {
    const merged = { ...(options ?? {}), cursorLine: line, cursorCharacter: character };
    return this.runRequest(
      buildPhaseRequest(OLANG_FRONTEND_PHASES.HOVER_AT, source, merged),
    );
  }
}

/**
 * Checks whether `candidate` is a Fetch `Response` object or a `Promise` resolving to one.
 *
 * @param {unknown} candidate - Value supplied to `createOlangFrontend`.
 * @returns {boolean} `true` if `candidate` is a `Response` or `Thenable`.
 */
function isResponseOrPromise(candidate) {
  if (!candidate || typeof candidate !== "object") {
    return false;
  }
  if (typeof Response !== "undefined" && candidate instanceof Response) {
    return true;
  }
  return typeof candidate.then === "function" || typeof candidate.arrayBuffer === "function";
}

/**
 * Instantiates `olang_frontend_wasm.wasm` from bytes, a `WebAssembly.Module`, a `WebAssembly.Instance`,
 * or a `fetch()` `Response` / `Promise<Response>` and returns a ready `OlangFrontend` SDK instance.
 *
 * @param {WebAssembly.Instance | WebAssembly.Module | BufferSource | Response | Promise<Response>} wasmSource - WebAssembly binary source.
 * @param {WebAssembly.Imports} [importObject] - Optional WebAssembly host import object.
 * @returns {Promise<OlangFrontend>} Initialized `OlangFrontend` instance.
 */
export async function createOlangFrontend(wasmSource, importObject = {}) {
  if (wasmSource instanceof WebAssembly.Instance) {
    return new OlangFrontend(wasmSource);
  }
  if (wasmSource instanceof WebAssembly.Module) {
    const instance = await WebAssembly.instantiate(wasmSource, importObject);
    return new OlangFrontend(instance);
  }
  if (isResponseOrPromise(wasmSource)) {
    const resolved = await wasmSource;
    if (typeof WebAssembly.instantiateStreaming === "function"
      && typeof Response !== "undefined"
      && resolved instanceof Response) {
      try {
        const streamed = await WebAssembly.instantiateStreaming(resolved.clone(), importObject);
        return new OlangFrontend(streamed.instance);
      } catch {
        const fallbackBytes = await resolved.arrayBuffer();
        const instantiated = await WebAssembly.instantiate(fallbackBytes, importObject);
        return new OlangFrontend(instantiated.instance);
      }
    }
    const buf = await resolved.arrayBuffer();
    const instantiated = await WebAssembly.instantiate(buf, importObject);
    return new OlangFrontend(instantiated.instance);
  }
  const instantiated = await WebAssembly.instantiate(wasmSource, importObject);
  const instance = instantiated instanceof WebAssembly.Instance
    ? instantiated
    : instantiated.instance;
  return new OlangFrontend(instance);
}
