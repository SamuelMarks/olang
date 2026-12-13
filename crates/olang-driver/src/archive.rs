// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Library archive manifests (`.cmxa`), `.ocmt` summaries, `-config` probes, and packaging MLIR stubs.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use olang_codegen::sha256_payload;
use olang_error::{OlangError, OlangResult};
use olang_ports::fs::{FileStatMetadata, FsPort};
use olang_sema::{
    TypedModule,
    cmi::{CompiledInterface, format_sig_body_canonical},
};
use olang_types::compiler::{
    ArtifactNamingConvention, ObjectContainerFormat, TargetAbiEnv, TargetArchFamily, TargetTriple,
};

use crate::{
    cli::{OlangDriverArgs, StdlibLinkMode},
    startup::{LinkedUnitSpec, stackmap_symbol_for_triple},
};

/// 10-byte binary magic header identifying a clean-room `olang` `.cmxa` v1 library manifest.
pub const CMXA_MAGIC: &[u8; 10] = b"OLANGCMXA\x01";

/// 9-byte binary magic header identifying a clean-room `olang` `.ocmt` v1 typed annotation summary.
pub const OCMT_MAGIC: &[u8; 9] = b"OLANGCMT\x01";

/// Per-unit initialization and `.ocmx` digest record stored inside a [`CmxaArchiveManifest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CmxaUnitEntry {
    /// Capitalized OCaml compilation unit name (e.g. `"Foo"`).
    pub unit_name: String,
    /// Startup initialization function symbol (e.g. `"Foo__init"`).
    pub init_symbol: String,
    /// Relative `.ocmx` summary filename alongside the `.cmxa` archive (empty when none).
    pub ocmx_filename: String,
    /// 64-character lowercase hex SHA-256 digest of the `.ocmx` file (empty when none).
    pub ocmx_sha256_hex: String,
}

/// Serialized `<lib>.cmxa` native library archive link manifest paired with `<dir>/lib<stem>.a` (or `.lib`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CmxaArchiveManifest {
    /// Companion static archive filename located in the same directory as the `.cmxa` file.
    pub archive_filename: String,
    /// Ordered OCaml compilation units initialized when linking this library archive.
    pub units: Vec<CmxaUnitEntry>,
    /// Recorded `-ccopt` flags forwarded to downstream native link commands.
    pub ccopts: Vec<String>,
    /// Recorded `-cclib` flags forwarded to downstream native link commands.
    pub cclibs: Vec<String>,
}

/// Appends a `u32` little-endian length-prefixed UTF-8 string into `buf`.
///
/// # Arguments
/// * `buf` - Destination byte vector.
/// * `text` - UTF-8 string slice to serialize.
fn write_lp_str(buf: &mut Vec<u8>, text: &str) {
    let len = u32::try_from(text.len()).unwrap_or(0);
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(text.as_bytes());
}

/// Appends a length-prefixed slice of UTF-8 strings into `buf`.
///
/// # Arguments
/// * `buf` - Destination byte vector.
/// * `items` - String slice to serialize.
fn write_lp_str_vec(buf: &mut Vec<u8>, items: &[String]) {
    let count = u32::try_from(items.len()).unwrap_or(0);
    buf.extend_from_slice(&count.to_le_bytes());
    for item in items {
        write_lp_str(buf, item);
    }
}

/// Reads a `u32` little-endian integer advancing `cursor`.
///
/// # Arguments
/// * `path` - Artifact path for error diagnostics.
/// * `cursor` - Mutable byte slice cursor.
/// * `label` - Field description for truncation diagnostics.
///
/// # Returns
/// Decoded `u32` integer.
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] if fewer than 4 bytes remain.
fn take_u32_le(path: &Path, cursor: &mut &[u8], label: &str) -> OlangResult<u32> {
    let Some((&arr, rest)) = cursor.split_first_chunk::<4>() else {
        return Err(OlangError::CmiSerialization {
            path: path.to_path_buf(),
            reason: format!("truncated u32 field '{label}'"),
        });
    };
    *cursor = rest;
    Ok(u32::from_le_bytes(arr))
}

/// Reads a `u32`-length-prefixed UTF-8 string advancing `cursor`.
///
/// # Arguments
/// * `path` - Artifact path for error diagnostics.
/// * `cursor` - Mutable byte slice cursor.
/// * `label` - Field description for diagnostics.
///
/// # Returns
/// Decoded `String`.
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on truncation or invalid UTF-8.
fn take_lp_str(path: &Path, cursor: &mut &[u8], label: &str) -> OlangResult<String> {
    let len = usize::try_from(take_u32_le(path, cursor, label)?).unwrap_or(usize::MAX);
    let Some((bytes, rest)) = cursor.split_at_checked(len) else {
        return Err(OlangError::CmiSerialization {
            path: path.to_path_buf(),
            reason: format!("truncated string payload for '{label}'"),
        });
    };
    let text = std::str::from_utf8(bytes).map_err(|_| OlangError::CmiSerialization {
        path: path.to_path_buf(),
        reason: format!("invalid UTF-8 in '{label}'"),
    })?;
    *cursor = rest;
    Ok(text.to_owned())
}

/// Reads a `u32`-counted vector of length-prefixed UTF-8 strings advancing `cursor`.
///
/// # Arguments
/// * `path` - Artifact path for error diagnostics.
/// * `cursor` - Mutable byte slice cursor.
/// * `label` - Field description for diagnostics.
///
/// # Returns
/// Decoded `Vec<String>`.
///
/// # Errors
/// Returns [`OlangError::CmiSerialization`] on truncation or invalid UTF-8.
fn take_lp_str_vec(path: &Path, cursor: &mut &[u8], label: &str) -> OlangResult<Vec<String>> {
    let count = usize::try_from(take_u32_le(path, cursor, label)?).unwrap_or(0);
    let mut out = Vec::with_capacity(count.min(256));
    for _ in 0..count {
        out.push(take_lp_str(path, cursor, label)?);
    }
    Ok(out)
}

impl CmxaArchiveManifest {
    /// Derives the companion static archive filename (`lib<stem>.a` or `<stem>.lib`) for `cmxa_path`.
    ///
    /// Strips a leading `"lib"` prefix before formatting POSIX static library filenames so both
    /// `foo.cmxa` and `libfoo.cmxa` map cleanly to `libfoo.a` (or `foo.lib` / `libfoo.lib` on MSVC).
    ///
    /// # Arguments
    /// * `cmxa_path` - Target `.cmxa` manifest output path.
    /// * `naming` - Target [`ArtifactNamingConvention`].
    ///
    /// # Returns
    /// Companion static archive basename.
    #[must_use]
    pub fn companion_static_archive_filename(
        cmxa_path: &Path,
        naming: ArtifactNamingConvention,
    ) -> String {
        let raw_stem = cmxa_path
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("library");
        match naming {
            ArtifactNamingConvention::Posix | ArtifactNamingConvention::Wasm => {
                let base = raw_stem
                    .strip_prefix("lib")
                    .filter(|s| !s.is_empty())
                    .unwrap_or(raw_stem);
                naming.format_static_lib_filename(base)
            }
            ArtifactNamingConvention::WindowsMsvc => naming.format_static_lib_filename(raw_stem),
        }
    }

    /// Serializes this [`CmxaArchiveManifest`] into a SHA-256-protected `OLANGCMXA\x01` binary envelope.
    ///
    /// # Returns
    /// Deterministic `.cmxa` byte vector.
    #[must_use]
    pub fn encode_bytes(&self) -> Vec<u8> {
        let mut payload = Vec::with_capacity(256);
        write_lp_str(&mut payload, &self.archive_filename);
        let ucount = u32::try_from(self.units.len()).unwrap_or(0);
        payload.extend_from_slice(&ucount.to_le_bytes());
        for u in &self.units {
            write_lp_str(&mut payload, &u.unit_name);
            write_lp_str(&mut payload, &u.init_symbol);
            write_lp_str(&mut payload, &u.ocmx_filename);
            write_lp_str(&mut payload, &u.ocmx_sha256_hex);
        }
        write_lp_str_vec(&mut payload, &self.ccopts);
        write_lp_str_vec(&mut payload, &self.cclibs);

        let digest = sha256_payload(&payload);
        let mut out = Vec::with_capacity(
            CMXA_MAGIC
                .len()
                .saturating_add(32)
                .saturating_add(payload.len()),
        );
        out.extend_from_slice(CMXA_MAGIC);
        out.extend_from_slice(digest.as_bytes());
        out.extend_from_slice(&payload);
        out
    }

    /// Decodes and SHA-256-verifies a [`CmxaArchiveManifest`] from raw `.cmxa` bytes.
    ///
    /// # Arguments
    /// * `path` - `.cmxa` path for error diagnostics.
    /// * `raw` - Raw `.cmxa` byte slice.
    ///
    /// # Returns
    /// Verified [`CmxaArchiveManifest`].
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on magic mismatch, SHA-256 failure, truncation, or trailing bytes.
    pub fn decode_bytes(path: &Path, raw: &[u8]) -> OlangResult<Self> {
        let Some((magic, after_magic)) = raw.split_at_checked(CMXA_MAGIC.len()) else {
            return Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from("truncated .cmxa magic header"),
            });
        };
        if magic != CMXA_MAGIC {
            return Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from("invalid .cmxa magic header"),
            });
        }
        let Some((expected_sha, mut cursor)) = after_magic.split_at_checked(32) else {
            return Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from("truncated .cmxa SHA-256 digest"),
            });
        };
        let actual_sha = sha256_payload(cursor);
        if actual_sha.as_bytes() != expected_sha {
            return Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from(".cmxa SHA-256 integrity checksum mismatch"),
            });
        }
        let archive_filename = take_lp_str(path, &mut cursor, "archive_filename")?;
        let ucount = usize::try_from(take_u32_le(path, &mut cursor, "units.len")?).unwrap_or(0);
        let mut units = Vec::with_capacity(ucount.min(256));
        for _ in 0..ucount {
            let unit_name = take_lp_str(path, &mut cursor, "unit_name")?;
            let init_symbol = take_lp_str(path, &mut cursor, "init_symbol")?;
            let ocmx_filename = take_lp_str(path, &mut cursor, "ocmx_filename")?;
            let ocmx_sha256_hex = take_lp_str(path, &mut cursor, "ocmx_sha256_hex")?;
            units.push(CmxaUnitEntry {
                unit_name,
                init_symbol,
                ocmx_filename,
                ocmx_sha256_hex,
            });
        }
        let ccopts = take_lp_str_vec(path, &mut cursor, "ccopts")?;
        let cclibs = take_lp_str_vec(path, &mut cursor, "cclibs")?;
        if !cursor.is_empty() {
            return Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from("unexpected trailing bytes in .cmxa manifest"),
            });
        }
        Ok(Self {
            archive_filename,
            units,
            ccopts,
            cclibs,
        })
    }

    /// Encodes and writes this `.cmxa` manifest to `path` on `fs`.
    ///
    /// # Arguments
    /// * `fs` - [`FsPort`] implementation.
    /// * `path` - Destination `.cmxa` path.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] on write failure.
    pub fn write_to_fs(&self, fs: &dyn FsPort, path: &Path) -> OlangResult<()> {
        fs.write_bytes(path, &self.encode_bytes())
    }

    /// Reads and verifies a `.cmxa` manifest from `path` on `fs`.
    ///
    /// # Arguments
    /// * `fs` - [`FsPort`] implementation.
    /// * `path` - Source `.cmxa` path.
    ///
    /// # Returns
    /// Verified [`CmxaArchiveManifest`].
    ///
    /// # Errors
    /// Returns [`OlangError`] on file read or `.cmxa` decoding failure.
    pub fn read_from_fs(fs: &dyn FsPort, path: &Path) -> OlangResult<Self> {
        let raw = fs.read_bytes(path)?;
        Self::decode_bytes(path, &raw)
    }
}

/// Binary typed-annotation summary written to `<stem>.ocmt` when `-bin-annot` is active.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OcmtSummary {
    /// Capitalized OCaml compilation unit name.
    pub unit_name: String,
    /// Logical source file path string.
    pub source_path: String,
    /// Canonical inferred/checked module signature text.
    pub canonical_signature: String,
    /// Resolved symbol-table dump (`DEF:` / `REF:` typed bindings).
    pub symbol_dump: String,
}

impl OcmtSummary {
    /// Constructs an [`OcmtSummary`] from an elaborated [`TypedModule`] and its `source_path`.
    ///
    /// # Arguments
    /// * `typed` - Elaborated [`TypedModule`].
    /// * `source_path` - Source `.ml` or `.mli` path.
    ///
    /// # Returns
    /// Populated [`OcmtSummary`].
    #[must_use]
    pub fn from_typed_module(typed: &TypedModule, source_path: &Path) -> Self {
        Self {
            unit_name: typed.unit_name.clone(),
            source_path: source_path.display().to_string(),
            canonical_signature: format_sig_body_canonical(&typed.arena, &typed.sig_body),
            symbol_dump: typed.symbols.format_dump(&typed.arena),
        }
    }

    /// Serializes this [`OcmtSummary`] into a SHA-256-protected `OLANGCMT\x01` binary envelope.
    ///
    /// # Returns
    /// Deterministic `.ocmt` byte vector.
    #[must_use]
    pub fn encode_bytes(&self) -> Vec<u8> {
        let mut payload = Vec::with_capacity(256);
        write_lp_str(&mut payload, &self.unit_name);
        write_lp_str(&mut payload, &self.source_path);
        write_lp_str(&mut payload, &self.canonical_signature);
        write_lp_str(&mut payload, &self.symbol_dump);
        let digest = sha256_payload(&payload);
        let mut out = Vec::with_capacity(
            OCMT_MAGIC
                .len()
                .saturating_add(32)
                .saturating_add(payload.len()),
        );
        out.extend_from_slice(OCMT_MAGIC);
        out.extend_from_slice(digest.as_bytes());
        out.extend_from_slice(&payload);
        out
    }

    /// Decodes and SHA-256-verifies an [`OcmtSummary`] from raw `.ocmt` bytes.
    ///
    /// # Arguments
    /// * `path` - `.ocmt` path for diagnostics.
    /// * `raw` - Raw `.ocmt` byte slice.
    ///
    /// # Returns
    /// Verified [`OcmtSummary`].
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on magic/checksum mismatch, truncation, or trailing bytes.
    pub fn decode_bytes(path: &Path, raw: &[u8]) -> OlangResult<Self> {
        let Some((magic, after_magic)) = raw.split_at_checked(OCMT_MAGIC.len()) else {
            return Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from("truncated .ocmt magic header"),
            });
        };
        if magic != OCMT_MAGIC {
            return Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from("invalid .ocmt magic header"),
            });
        }
        let Some((expected_sha, mut cursor)) = after_magic.split_at_checked(32) else {
            return Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from("truncated .ocmt SHA-256 digest"),
            });
        };
        if sha256_payload(cursor).as_bytes() != expected_sha {
            return Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from(".ocmt SHA-256 integrity checksum mismatch"),
            });
        }
        let unit_name = take_lp_str(path, &mut cursor, "unit_name")?;
        let source_path = take_lp_str(path, &mut cursor, "source_path")?;
        let canonical_signature = take_lp_str(path, &mut cursor, "canonical_signature")?;
        let symbol_dump = take_lp_str(path, &mut cursor, "symbol_dump")?;
        if !cursor.is_empty() {
            return Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from("unexpected trailing bytes in .ocmt summary"),
            });
        }
        Ok(Self {
            unit_name,
            source_path,
            canonical_signature,
            symbol_dump,
        })
    }

    /// Writes this [`OcmtSummary`] to `path` on `fs`.
    ///
    /// # Arguments
    /// * `fs` - [`FsPort`] implementation.
    /// * `path` - Destination `.ocmt` path.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] on write failure.
    pub fn write_to_fs(&self, fs: &dyn FsPort, path: &Path) -> OlangResult<()> {
        fs.write_bytes(path, &self.encode_bytes())
    }
}

/// Maps `triple` to its OCaml `-config` `architecture` identifier.
///
/// # Arguments
/// * `triple` - Target [`TargetTriple`].
///
/// # Returns
/// OCaml architecture string (`"arm64"`, `"amd64"`, `"riscv"`, `"wasm32"`, `"wasm64"`, or `"generic"`).
fn ocaml_config_architecture(triple: &TargetTriple) -> &'static str {
    match triple.arch_family() {
        TargetArchFamily::Aarch64 => "arm64",
        TargetArchFamily::X86_64 => "amd64",
        TargetArchFamily::Riscv64 => "riscv",
        TargetArchFamily::Wasm32 => "wasm32",
        TargetArchFamily::Wasm64 => "wasm64",
        TargetArchFamily::Other => "generic",
    }
}

/// Maps `triple` to its OCaml `-config` `system` identifier.
///
/// # Arguments
/// * `triple` - Target [`TargetTriple`].
///
/// # Returns
/// OCaml system label (`"macosx"`, `"linux"`, `"freebsd"`, `"msvc64"`, `"mingw64"`, `"wasi"`, etc.).
fn ocaml_config_system(triple: &TargetTriple) -> &'static str {
    match triple.abi_env() {
        TargetAbiEnv::AppleDarwin => "macosx",
        TargetAbiEnv::WindowsMsvc => "msvc64",
        TargetAbiEnv::WindowsGnu => "mingw64",
        TargetAbiEnv::WasiPreview1
        | TargetAbiEnv::WasiPreview1Threads
        | TargetAbiEnv::WasiPreview2
        | TargetAbiEnv::WasmFreestanding => "wasi",
        TargetAbiEnv::PosixSysV => {
            let lower = triple.as_str().to_ascii_lowercase();
            if lower.contains("freebsd") {
                "freebsd"
            } else if lower.contains("openbsd") {
                "openbsd"
            } else if lower.contains("netbsd") {
                "netbsd"
            } else if lower.contains("dragonfly") {
                "dragonfly"
            } else if lower.contains("solaris") || lower.contains("illumos") {
                "solaris"
            } else {
                "linux"
            }
        }
    }
}

/// Builds the ordered OCaml 5.5.2 `-config` `(key, value)` table for `(stdlib_dir, triple)`.
///
/// # Arguments
/// * `stdlib_dir` - Resolved `stdlib` directory path.
/// * `triple` - Effective [`TargetTriple`].
///
/// # Returns
/// Ordered vector of `(key, value)` pairs.
#[must_use]
pub fn build_ocaml_config_entries(
    stdlib_dir: &Path,
    triple: &TargetTriple,
) -> Vec<(&'static str, String)> {
    let stdlib_str = stdlib_dir.display().to_string();
    let obj_fmt = triple.object_format();
    let (os_type, ext_exe, ext_obj, ext_lib, default_exe) = match obj_fmt {
        ObjectContainerFormat::CoffPe => ("Win32", ".exe", ".obj", ".lib", "a.exe"),
        ObjectContainerFormat::Wasm => ("Unix", ".wasm", ".o", ".a", "a.wasm"),
        ObjectContainerFormat::MachO | ObjectContainerFormat::Elf => {
            ("Unix", "", ".o", ".a", "a.out")
        }
    };
    let ext_dll = match obj_fmt {
        ObjectContainerFormat::MachO => ".dylib",
        ObjectContainerFormat::CoffPe => ".dll",
        ObjectContainerFormat::Elf | ObjectContainerFormat::Wasm => ".so",
    };
    let (word_size, int_size) = if triple.arch_family() == TargetArchFamily::Wasm32 {
        ("32", "31")
    } else {
        ("64", "63")
    };
    let triple_str = triple.as_str().to_owned();
    vec![
        ("version", String::from("5.5.2")),
        ("standard_library_default", stdlib_str.clone()),
        ("standard_library", stdlib_str),
        ("ccomp_type", String::from("cc")),
        ("c_compiler", String::from("cc")),
        (
            "architecture",
            String::from(ocaml_config_architecture(triple)),
        ),
        ("model", String::from("default")),
        ("int_size", String::from(int_size)),
        ("word_size", String::from(word_size)),
        ("system", String::from(ocaml_config_system(triple))),
        ("os_type", String::from(os_type)),
        ("ext_exe", String::from(ext_exe)),
        ("ext_obj", String::from(ext_obj)),
        ("ext_asm", String::from(".s")),
        ("ext_lib", String::from(ext_lib)),
        ("ext_dll", String::from(ext_dll)),
        ("default_executable_name", String::from(default_exe)),
        ("systhread_supported", String::from("true")),
        ("host", triple_str.clone()),
        ("target", triple_str),
        ("flambda", String::from("false")),
        ("safe_string", String::from("true")),
        ("default_safe_string", String::from("true")),
        ("flat_float_array", String::from("true")),
        ("function_sections", String::from("true")),
        ("supports_shared_libraries", String::from("true")),
        ("natdynlink", String::from("true")),
        ("exec_magic_number", String::from("Caml1999X035")),
        ("cmi_magic_number", String::from("Caml1999I035")),
        ("cmo_magic_number", String::from("Caml1999O035")),
        ("cma_magic_number", String::from("Caml1999A035")),
        ("cmx_magic_number", String::from("Caml1999Y035")),
        ("cmxa_magic_number", String::from("Caml1999Z035")),
        ("ast_impl_magic_number", String::from("Caml1999M035")),
        ("ast_intf_magic_number", String::from("Caml1999N035")),
        ("cmxs_magic_number", String::from("Caml1999D035")),
        ("cmt_magic_number", String::from("Caml1999T035")),
    ]
}

/// Formats the complete `-config` key-value output table for `(stdlib_dir, triple)`.
///
/// # Arguments
/// * `stdlib_dir` - Resolved `stdlib` directory path.
/// * `triple` - Effective [`TargetTriple`].
///
/// # Returns
/// Multi-line `key: value\n` string matching `ocamlopt -config`.
#[must_use]
pub fn format_ocaml_config_table(stdlib_dir: &Path, triple: &TargetTriple) -> String {
    let mut out = String::new();
    for (k, v) in build_ocaml_config_entries(stdlib_dir, triple) {
        let _ = writeln!(out, "{k}: {v}");
    }
    out
}

/// Looks up a single `-config-var <key>` value (with trailing `\n`) for `(stdlib_dir, triple)`.
///
/// # Arguments
/// * `key` - Configuration variable name.
/// * `stdlib_dir` - Resolved `stdlib` directory path.
/// * `triple` - Effective [`TargetTriple`].
///
/// # Returns
/// Single-line `<value>\n` string.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `key` is not a known configuration variable.
pub fn lookup_ocaml_config_var(
    key: &str,
    stdlib_dir: &Path,
    triple: &TargetTriple,
) -> OlangResult<String> {
    for (k, v) in build_ocaml_config_entries(stdlib_dir, triple) {
        if k == key {
            return Ok(format!("{v}\n"));
        }
    }
    Err(OlangError::CliUsage {
        tool: "olang",
        message: format!("unknown -config-var key '{key}'"),
    })
}

/// Resolves an `-I` or `-H` directory path, expanding leading `+<subdir>` relative to `stdlib_dir`.
///
/// # Arguments
/// * `raw_dir` - Raw CLI `-I` or `-H` directory path.
/// * `stdlib_dir` - Optional resolved `stdlib` directory path.
///
/// # Returns
/// Expanded [`PathBuf`].
#[must_use]
pub fn resolve_plus_include_dir(raw_dir: &Path, stdlib_dir: Option<&Path>) -> PathBuf {
    let raw_str = raw_dir.to_string_lossy();
    if let Some(sub) = raw_str.strip_prefix('+')
        && let Some(std_dir) = stdlib_dir
    {
        if sub.is_empty() {
            return std_dir.to_path_buf();
        }
        return std_dir.join(sub);
    }
    raw_dir.to_path_buf()
}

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
    for cand in [
        obj_path.with_extension("ocmx"),
        parent.join(format!("{lower}.ocmx")),
        obj_path.with_extension("ocmi"),
        parent.join(format!("{lower}.ocmi")),
    ] {
        if fs.exists(&cand) {
            return Some(cand);
        }
    }
    for dir in search_dirs {
        for ext in ["ocmx", "ocmi"] {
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
    let register_elf_sm = stackmap_sym == "__LLVM_StackMaps";
    let mut out = String::from("module {\n");
    if register_elf_sm {
        let _ = writeln!(
            out,
            "  llvm.mlir.global external constant @__olang_stackmaps_start(dense<[3, 0]> : tensor<2xi64>) {{addr_space = 0 : i32, alignment = 8 : i64, section = \".llvm_stackmaps\"}} : !llvm.array<2 x i64>"
        );
        let _ = writeln!(
            out,
            "  llvm.mlir.global external constant @{stackmap_sym}() {{addr_space = 0 : i32}} : i8"
        );
        let _ = writeln!(
            out,
            "  llvm.func @olang_rt_register_llvm_stackmaps(!llvm.ptr)"
        );
    }
    let _ = writeln!(out, "  llvm.func @caml_domain_state_ptr() -> !llvm.ptr");
    for u in linked_units {
        let _ = writeln!(out, "  llvm.func @{}__init(!llvm.ptr) -> i64", u.unit_sym);
    }
    let _ = writeln!(out, "  llvm.func @olang_plugin_init() -> i64 {{");
    if register_elf_sm {
        let _ = writeln!(
            out,
            "    %sm = llvm.mlir.addressof @{stackmap_sym} : !llvm.ptr"
        );
        let _ = writeln!(
            out,
            "    llvm.call @olang_rt_register_llvm_stackmaps(%sm) : (!llvm.ptr) -> ()"
        );
    }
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
    let register_elf_sm = stackmap_sym == "__LLVM_StackMaps";
    let has_stdlib = stdlib_mode == StdlibLinkMode::LinkStdlib
        && linked_units.iter().any(|u| u.unit_name == "Stdlib");
    let mut out = String::from("module {\n");
    if register_elf_sm {
        let _ = writeln!(
            out,
            "  llvm.mlir.global external constant @__olang_stackmaps_start(dense<[3, 0]> : tensor<2xi64>) {{addr_space = 0 : i32, alignment = 8 : i64, section = \".llvm_stackmaps\"}} : !llvm.array<2 x i64>"
        );
        let _ = writeln!(
            out,
            "  llvm.mlir.global external constant @{stackmap_sym}() {{addr_space = 0 : i32}} : i8"
        );
        let _ = writeln!(
            out,
            "  llvm.func @olang_rt_register_llvm_stackmaps(!llvm.ptr)"
        );
    }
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
    if register_elf_sm {
        let _ = writeln!(
            out,
            "    %sm = llvm.mlir.addressof @{stackmap_sym} : !llvm.ptr"
        );
        let _ = writeln!(
            out,
            "    llvm.call @olang_rt_register_llvm_stackmaps(%sm) : (!llvm.ptr) -> ()"
        );
    }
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

/// Injects ordered `@<Child>__init(%ds)` calls into `@<pack_sym>__init` inside textual `llvm`-dialect MLIR
/// so zero-slot side-effecting packed submodules initialize deterministically when `<Pack>` initializes.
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
