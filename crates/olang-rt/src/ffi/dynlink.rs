// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Typestate-verified `OLANGDYN\x02` `Dynlink` plugin loader, policy engine, and FFI dispatch.
//!
//! Enforces the four-stage compile-time phantom typestate lifecycle (`RawPluginPath` ->
//! `VerifiedPluginHeader` -> `RegisteredPluginSections` -> `InitializedPlugin`) backed by
//! `PluginRawPathState`, `PluginDigestsVerifiedState`, `PluginSectionsRegisteredState`, and
//! `PluginInitializedState`, verifying `@__olang_plugin_descriptor` (`OLANGDYN\x02`) safety
//! policies, allowed-unit sandboxes, public/private visibility rules, and 32-byte SHA-256 import
//! digests **before** executing any plugin module initializer.

use core::marker::PhantomData;
use std::collections::{BTreeMap, BTreeSet};
#[cfg(any(unix, windows))]
use std::ffi::CString;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::{Mutex, OnceLock};

use olang_error::{DynlinkErrorKind, OlangError, OlangResult};
use olang_ports::dynlib::{
    DynamicLibraryPort, DynlibHandle, DynlibSymbolVisibility, HostDynamicLibraryAdapter,
    HostDynlibOps, LoadedSectionRange, PluginLoadedSections,
};
use olang_types::ocaml_abi::BlockTag;
use olang_types::typestates::{
    PluginDigestsVerifiedState, PluginInitializedState, PluginRawPathState,
    PluginSectionsRegisteredState,
};

use crate::marshal::{
    MarshalCodeDigest, register_code_pointer, register_code_range, register_code_table,
};
use crate::value::RuntimeValue;

use super::super::{
    CamlValue, alloc_exn_packet_named, backtrace, caml_named_value, caml_register_global_root,
    catch_caml_exception, or_raise_invalid_arg, program_entry, raise_named_with_rust_str,
    raise_raw_bucket_noreturn,
};
use super::{alloc_str_rv, alloc_tuple_or_adt, build_ocaml_list, urv, ustr_vec};

/// 9-byte binary magic prefix (`b"OLANGDYN\x02"`) of every v2 `@__olang_plugin_descriptor` table.
pub const PLUGIN_DESCRIPTOR_V2_MAGIC: [u8; 9] = *b"OLANGDYN\x02";

/// Unmangled symbol name of the v2 binary plugin descriptor embedded in `.cmxs` shared objects.
pub const PLUGIN_DESCRIPTOR_SYMBOL: &str = "__olang_plugin_descriptor";

/// Unmangled symbol name of the v2 top-level plugin initializer entrypoint.
pub const PLUGIN_INIT_SYMBOL_V2: &str = "__olang_plugin_init";

/// Legacy unmangled symbol name of the top-level plugin initializer entrypoint.
pub const PLUGIN_INIT_SYMBOL_LEGACY: &str = "olang_plugin_init";

/// Unmangled symbol name of the self-delimited `OLANGBTS` backtrace PC site table.
pub const PLUGIN_BACKTRACE_SITES_SYMBOL: &str = "__olang_backtrace_sites";

/// Fixed byte width (`16`) of the self-delimited `OLANGDYN\x02` header prefix.
pub const PLUGIN_DESCRIPTOR_HEADER_BYTES: usize = 16;

/// Upper bound (`16 MiB`) on accepted `@__olang_plugin_descriptor` byte length.
pub const MAX_PLUGIN_DESCRIPTOR_BYTES: usize = 16 * 1024 * 1024;

/// Header presence bit (`1 << 0`) indicating an embedded `.llvm_stackmaps` section range.
const FLAG_HAS_STACKMAP: u16 = 1 << 0;
/// Header presence bit (`1 << 1`) indicating an embedded `.eh_frame` / `.pdata` unwind range.
const FLAG_HAS_EH_FRAME: u16 = 1 << 1;
/// Header presence bit (`1 << 2`) indicating an embedded `OLANGBTS` backtrace sites range.
const FLAG_HAS_BACKTRACE_SITES: u16 = 1 << 2;
/// Header presence bit (`1 << 3`) indicating an embedded `(16B digest, &[u64])` closure code table.
const FLAG_HAS_CLOSURE_CODE_TABLE: u16 = 1 << 3;
/// Header presence bit (`1 << 4`) indicating an explicit 64-bit initializer function pointer.
const FLAG_HAS_INITIALIZER_ADDR: u16 = 1 << 4;
/// Bitmask of all valid `OLANGDYN\x02` header presence bits.
const ALL_KNOWN_SECTION_FLAGS: u16 = FLAG_HAS_STACKMAP
    | FLAG_HAS_EH_FRAME
    | FLAG_HAS_BACKTRACE_SITES
    | FLAG_HAS_CLOSURE_CODE_TABLE
    | FLAG_HAS_INITIALIZER_ADDR;

/// Standard compilation units statically linked into the default main executable manifest.
const BUILTIN_MAIN_UNITS: [&str; 48] = [
    "CamlinternalFormatBasics",
    "Stdlib",
    "Sys",
    "Obj",
    "Array",
    "Bytes",
    "Char",
    "String",
    "List",
    "Option",
    "Result",
    "Either",
    "Bool",
    "Int",
    "Int32",
    "Int64",
    "Nativeint",
    "Float",
    "Complex",
    "Seq",
    "Buffer",
    "Hashtbl",
    "Map",
    "Set",
    "Queue",
    "Stack",
    "Lazy",
    "Printexc",
    "Printf",
    "Format",
    "Scanf",
    "Filename",
    "Arg",
    "Gc",
    "Digest",
    "Random",
    "Atomic",
    "Type",
    "Mutex",
    "Condition",
    "Domain",
    "Effect",
    "Unix",
    "Str",
    "Thread",
    "Event",
    "Dynlink",
    "Bigarray",
];

/// Declares whether a compiled plugin invokes external C FFI primitives (`Dynlink.allow_unsafe_modules`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PluginFfiSafety {
    /// Pure memory-safe OCaml module containing zero external C FFI declarations (`0`).
    PureSafeOcaml,
    /// Module declaring or invoking external C FFI primitives (`1`).
    UsesUnsafeFfi,
}

impl PluginFfiSafety {
    /// Encodes `self` into its wire byte (`0` or `1`) inside `OLANGDYN\x02`.
    ///
    /// # Returns
    /// `0` for [`Self::PureSafeOcaml`] or `1` for [`Self::UsesUnsafeFfi`].
    #[must_use]
    pub const fn to_wire_byte(self) -> u8 {
        match self {
            Self::PureSafeOcaml => 0,
            Self::UsesUnsafeFfi => 1,
        }
    }

    /// Decodes a wire byte (`0` or `1`) into [`PluginFfiSafety`].
    ///
    /// # Arguments
    /// * `raw` - Wire byte at offset `9` of `OLANGDYN\x02`.
    ///
    /// # Returns
    /// `Some(PluginFfiSafety)` for `0` or `1`, or `None` for corrupted bytes.
    #[must_use]
    pub const fn from_wire_byte(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::PureSafeOcaml),
            1 => Some(Self::UsesUnsafeFfi),
            _ => None,
        }
    }
}

/// Host safety policy governing plugins with [`PluginFfiSafety::UsesUnsafeFfi`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DynlinkSafetyPolicy {
    /// Rejects any plugin declaring [`PluginFfiSafety::UsesUnsafeFfi`] with [`DynlinkErrorKind::UnsafeFile`].
    ForbidUnsafeModules,
    /// Permits plugins declaring [`PluginFfiSafety::UsesUnsafeFfi`].
    AllowUnsafeModules,
}

impl DynlinkSafetyPolicy {
    /// Converts a boolean `allow` flag into [`DynlinkSafetyPolicy`].
    ///
    /// # Arguments
    /// * `allow` - `true` for [`Self::AllowUnsafeModules`], `false` for [`Self::ForbidUnsafeModules`].
    ///
    /// # Returns
    /// Corresponding [`DynlinkSafetyPolicy`].
    #[must_use]
    pub const fn from_bool_allow(allow: bool) -> Self {
        if allow {
            Self::AllowUnsafeModules
        } else {
            Self::ForbidUnsafeModules
        }
    }
}

/// Policy governing legacy shared libraries lacking an `@__olang_plugin_descriptor` symbol.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LegacyUnverifiedPluginPolicy {
    /// Rejects any shared object missing `@__olang_plugin_descriptor` with [`DynlinkErrorKind::NotABytecodeFile`].
    ForbidLegacyWithoutDescriptor,
    /// Permits legacy unverified shared objects when [`DynlinkSafetyPolicy::AllowUnsafeModules`] is also active.
    AllowLegacyWhenUnsafeAllowed,
}

/// Sandbox policy restricting which compilation units dynamically loaded plugins may import or export.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DynlinkAllowedUnitsPolicy {
    /// Permits all units currently present in the main executable or prior public `Dynlink.loadfile` loads.
    DefaultAvailable,
    /// Permits only units explicitly listed in the allow-set (`Dynlink.set_allowed_units` / `allow_only`).
    AllowOnly(BTreeSet<String>),
    /// Forbids any unit listed in the prohibit-set (`Dynlink.prohibit`).
    Prohibit(BTreeSet<String>),
}

impl DynlinkAllowedUnitsPolicy {
    /// Tests whether `unit_name` is permitted by this policy.
    ///
    /// # Arguments
    /// * `unit_name` - Capitalized OCaml compilation unit name.
    ///
    /// # Returns
    /// `true` if `unit_name` is allowed, or `false` if prohibited.
    #[must_use]
    pub fn permits_unit(&self, unit_name: &str) -> bool {
        match self {
            Self::DefaultAvailable => true,
            Self::AllowOnly(allowed) => allowed.contains(unit_name),
            Self::Prohibit(blocked) => !blocked.contains(unit_name),
        }
    }
}

/// Combined `Dynlink` verification policy configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DynlinkPolicyConfig {
    /// Whether `UsesUnsafeFfi` plugins are permitted.
    pub safety_policy: DynlinkSafetyPolicy,
    /// Whether legacy shared objects without `@__olang_plugin_descriptor` are permitted.
    pub legacy_policy: LegacyUnverifiedPluginPolicy,
    /// Active compilation-unit sandbox filter.
    pub allowed_units: DynlinkAllowedUnitsPolicy,
}

impl Default for DynlinkPolicyConfig {
    fn default() -> Self {
        Self {
            safety_policy: DynlinkSafetyPolicy::AllowUnsafeModules,
            legacy_policy: LegacyUnverifiedPluginPolicy::AllowLegacyWhenUnsafeAllowed,
            allowed_units: DynlinkAllowedUnitsPolicy::DefaultAvailable,
        }
    }
}

/// Decoded contents of an `@__olang_plugin_descriptor` (`OLANGDYN\x02`) binary metadata table.
#[derive(Clone, Debug)]
pub struct ParsedPluginDescriptorV2 {
    /// Whether the plugin uses unsafe external C FFI primitives.
    pub ffi_safety: PluginFfiSafety,
    /// Public host interfaces explicitly implemented by this plugin.
    pub implements_interfaces: Vec<String>,
    /// Exported `(unit_name, interface_sha256)` compilation units defined by this plugin.
    pub exported_units: Vec<(String, [u8; 32])>,
    /// Imported `(unit_name, expected_interface_sha256)` assumptions required from the host.
    pub imported_units: Vec<(String, [u8; 32])>,
    /// Optional embedded `.llvm_stackmaps` virtual address range.
    pub stackmap_section: Option<LoadedSectionRange>,
    /// Optional embedded `.eh_frame` / `.pdata` unwind virtual address range.
    pub eh_frame_section: Option<LoadedSectionRange>,
    /// Optional embedded `OLANGBTS` backtrace PC site table virtual address range.
    pub backtrace_sites_section: Option<LoadedSectionRange>,
    /// Optional `(16-byte code_digest, fn_addrs)` table for `Marshal.Closures`.
    pub closure_code_table: Option<([u8; 16], Vec<u64>)>,
    /// Runtime virtual addresses of `CamlValue *` global root slots inside the plugin data segment.
    pub global_roots: Vec<u64>,
    /// Optional runtime virtual address of the plugin's top-level module initializer entrypoint.
    pub initializer_addr: Option<u64>,
}

impl PartialEq for ParsedPluginDescriptorV2 {
    fn eq(&self, other: &Self) -> bool {
        encode_plugin_descriptor_v2(self) == encode_plugin_descriptor_v2(other)
    }
}

impl Eq for ParsedPluginDescriptorV2 {}

/// Computes a deterministic 32-byte interface digest for `unit_name` and `version_salt`.
///
/// # Arguments
/// * `unit_name` - Compilation unit name (`"Stdlib"`, `"PluginA"`, etc.).
/// * `version_salt` - Domain/signature salt bytes distinguishing interface revisions.
///
/// # Returns
/// Deterministic 32-byte digest suitable for `@__olang_plugin_descriptor` unit tables.
#[must_use]
pub fn compute_interface_sha256_tag(unit_name: &str, version_salt: &[u8]) -> [u8; 32] {
    let mut lanes: (u64, u64, u64, u64) = (
        0x6A09_E667_F3BC_C908,
        0xBB67_AE85_84CA_A73B,
        0x3C6E_F372_FE94_F82B,
        0xA54F_F53A_5F1D_36F1,
    );
    for (idx, &byte) in unit_name
        .as_bytes()
        .iter()
        .chain(b":".iter())
        .chain(version_salt.iter())
        .enumerate()
    {
        let slot = match idx & 3 {
            0 => &mut lanes.0,
            1 => &mut lanes.1,
            2 => &mut lanes.2,
            _ => &mut lanes.3,
        };
        let mixed = (*slot ^ u64::from(byte)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        *slot = mixed.rotate_left(17).wrapping_add(0xBF58_476D_1CE4_E5B9);
    }
    let lane_arr: [u64; 4] = lanes.into();
    let mut out = [0_u8; 32];
    for (chunk, &word) in out.as_chunks_mut::<8>().0.iter_mut().zip(lane_arr.iter()) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    out
}

/// Appends a length-prefixed UTF-8 string (`u32` LE byte length + UTF-8 bytes) to `buf`.
///
/// # Arguments
/// * `buf` - Destination byte vector.
/// * `text` - UTF-8 string to serialize.
fn push_lp_str(buf: &mut Vec<u8>, text: &str) {
    let raw = text.as_bytes();
    let len_u32 = u32::try_from(raw.len()).unwrap_or(u32::MAX);
    buf.extend_from_slice(&len_u32.to_le_bytes());
    buf.extend_from_slice(raw);
}

/// Appends a `(u64 virtual_addr, u64 byte_len)` [`LoadedSectionRange`] pair to `buf`.
///
/// # Arguments
/// * `buf` - Destination byte vector.
/// * `range` - [`LoadedSectionRange`] to serialize.
fn push_section_range(buf: &mut Vec<u8>, range: LoadedSectionRange) {
    buf.extend_from_slice(&range.virtual_addr.to_le_bytes());
    let len_u64 = u64::try_from(range.byte_len).unwrap_or(u64::MAX);
    buf.extend_from_slice(&len_u64.to_le_bytes());
}

/// Serializes `desc` into a deterministic self-delimited `OLANGDYN\x02` binary byte vector.
///
/// # Arguments
/// * `desc` - [`ParsedPluginDescriptorV2`] specification to encode.
///
/// # Returns
/// Self-delimited `OLANGDYN\x02` binary table ready to embed as `@__olang_plugin_descriptor`.
#[must_use]
pub fn encode_plugin_descriptor_v2(desc: &ParsedPluginDescriptorV2) -> Vec<u8> {
    let mut flags: u16 = 0;
    if desc.stackmap_section.is_some() {
        flags |= FLAG_HAS_STACKMAP;
    }
    if desc.eh_frame_section.is_some() {
        flags |= FLAG_HAS_EH_FRAME;
    }
    if desc.backtrace_sites_section.is_some() {
        flags |= FLAG_HAS_BACKTRACE_SITES;
    }
    if desc.closure_code_table.is_some() {
        flags |= FLAG_HAS_CLOSURE_CODE_TABLE;
    }
    if desc.initializer_addr.is_some() {
        flags |= FLAG_HAS_INITIALIZER_ADDR;
    }
    let mut out = Vec::with_capacity(128);
    out.extend_from_slice(&PLUGIN_DESCRIPTOR_V2_MAGIC);
    out.push(desc.ffi_safety.to_wire_byte());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&0_u32.to_le_bytes());
    let iface_cnt = u32::try_from(desc.implements_interfaces.len()).unwrap_or(0);
    out.extend_from_slice(&iface_cnt.to_le_bytes());
    for iface in &desc.implements_interfaces {
        push_lp_str(&mut out, iface);
    }
    encode_unit_digest_list(&mut out, &desc.exported_units);
    encode_unit_digest_list(&mut out, &desc.imported_units);
    if let Some(sec) = desc.stackmap_section {
        push_section_range(&mut out, sec);
    }
    if let Some(sec) = desc.eh_frame_section {
        push_section_range(&mut out, sec);
    }
    if let Some(sec) = desc.backtrace_sites_section {
        push_section_range(&mut out, sec);
    }
    if let Some((digest, ref addrs)) = desc.closure_code_table {
        out.extend_from_slice(&digest);
        let fn_cnt = u32::try_from(addrs.len()).unwrap_or(0);
        out.extend_from_slice(&fn_cnt.to_le_bytes());
        for &fn_addr in addrs {
            out.extend_from_slice(&fn_addr.to_le_bytes());
        }
    }
    let root_cnt = u32::try_from(desc.global_roots.len()).unwrap_or(0);
    out.extend_from_slice(&root_cnt.to_le_bytes());
    for &root_addr in &desc.global_roots {
        out.extend_from_slice(&root_addr.to_le_bytes());
    }
    if let Some(init_addr) = desc.initializer_addr {
        out.extend_from_slice(&init_addr.to_le_bytes());
    }
    let total_u32 = u32::try_from(out.len()).unwrap_or(u32::MAX);
    let _ = out.splice(12..16, total_u32.to_le_bytes());
    out
}

/// Appends a `(u32 count, [(lp_str, [u8; 32])]...)` unit-digest list into `out`.
///
/// # Arguments
/// * `out` - Destination byte buffer.
/// * `units` - Slice of `(unit_name, sha256)` pairs.
fn encode_unit_digest_list(out: &mut Vec<u8>, units: &[(String, [u8; 32])]) {
    let cnt = u32::try_from(units.len()).unwrap_or(0);
    out.extend_from_slice(&cnt.to_le_bytes());
    for (name, sha) in units {
        push_lp_str(out, name);
        out.extend_from_slice(sha);
    }
}

/// Bounds-checked binary cursor for decoding `OLANGDYN\x02` descriptors without indexing panics.
struct DescriptorReader<'a> {
    /// Source descriptor bytes.
    bytes: &'a [u8],
    /// Current read offset.
    cursor: usize,
    /// Plugin path attached to [`OlangError::DynlinkError`] diagnostics.
    plugin_path: &'a Path,
}

impl<'a> DescriptorReader<'a> {
    /// Builds a [`DynlinkErrorKind::CorruptedInterface`] error at `self.plugin_path`.
    ///
    /// # Arguments
    /// * `reason` - Diagnostic corruption detail.
    ///
    /// # Returns
    /// [`OlangError::DynlinkError`].
    fn corrupted(&self, reason: &str) -> OlangError {
        OlangError::DynlinkError {
            plugin_path: self.plugin_path.to_path_buf(),
            kind: DynlinkErrorKind::CorruptedInterface(format!(
                "{} ({reason})",
                self.plugin_path.display()
            )),
        }
    }

    /// Reads `len` raw bytes advancing `self.cursor`.
    ///
    /// # Arguments
    /// * `len` - Number of bytes to consume.
    ///
    /// # Returns
    /// Borrowed byte subslice of length `len`.
    ///
    /// # Errors
    /// Returns [`OlangError::DynlinkError`] (`CorruptedInterface`) on unexpected EOF.
    fn take_bytes(&mut self, len: usize) -> OlangResult<&'a [u8]> {
        let slice = self
            .bytes
            .get(self.cursor..)
            .and_then(|rest| rest.get(..len))
            .ok_or_else(|| self.corrupted("truncated descriptor payload"))?;
        self.cursor = self.cursor.saturating_add(len);
        Ok(slice)
    }

    /// Reads a little-endian `u16`.
    ///
    /// # Returns
    /// Decoded `u16`.
    ///
    /// # Errors
    /// Returns [`OlangError::DynlinkError`] on truncation.
    fn read_u16(&mut self) -> OlangResult<u16> {
        let raw = self.take_bytes(2)?;
        let mut arr = [0_u8; 2];
        arr.copy_from_slice(raw);
        Ok(u16::from_le_bytes(arr))
    }

    /// Reads a little-endian `u32`.
    ///
    /// # Returns
    /// Decoded `u32`.
    ///
    /// # Errors
    /// Returns [`OlangError::DynlinkError`] on truncation.
    fn read_u32(&mut self) -> OlangResult<u32> {
        let raw = self.take_bytes(4)?;
        let mut arr = [0_u8; 4];
        arr.copy_from_slice(raw);
        Ok(u32::from_le_bytes(arr))
    }

    /// Reads a little-endian `u64`.
    ///
    /// # Returns
    /// Decoded `u64`.
    ///
    /// # Errors
    /// Returns [`OlangError::DynlinkError`] on truncation.
    fn read_u64(&mut self) -> OlangResult<u64> {
        let raw = self.take_bytes(8)?;
        let mut arr = [0_u8; 8];
        arr.copy_from_slice(raw);
        Ok(u64::from_le_bytes(arr))
    }

    /// Reads a non-empty UTF-8 string prefixed by a `u32` byte length.
    ///
    /// # Returns
    /// Decoded `String`.
    ///
    /// # Errors
    /// Returns [`OlangError::DynlinkError`] on truncation, empty unit name, or invalid UTF-8.
    fn read_lp_string(&mut self) -> OlangResult<String> {
        let byte_len = usize::try_from(self.read_u32()?).unwrap_or(usize::MAX);
        let raw = self.take_bytes(byte_len)?;
        if raw.is_empty() {
            return Err(self.corrupted("empty compilation unit name"));
        }
        core::str::from_utf8(raw)
            .map(str::to_owned)
            .map_err(|_| self.corrupted("invalid UTF-8 in unit name"))
    }

    /// Reads a `(u32 count, [(lp_str, [u8; 32])]...)` unit-digest list.
    ///
    /// # Returns
    /// Vector of `(unit_name, sha256)` pairs.
    ///
    /// # Errors
    /// Returns [`OlangError::DynlinkError`] on truncation or malformed strings.
    fn read_unit_digest_list(&mut self) -> OlangResult<Vec<(String, [u8; 32])>> {
        let count = usize::try_from(self.read_u32()?).unwrap_or(0);
        if count > 65_536 {
            return Err(self.corrupted("unit table count exceeds 65536"));
        }
        let mut units = Vec::with_capacity(count);
        for _ in 0..count {
            let name = self.read_lp_string()?;
            let digest_slice = self.take_bytes(32)?;
            let mut sha = [0_u8; 32];
            sha.copy_from_slice(digest_slice);
            units.push((name, sha));
        }
        Ok(units)
    }

    /// Reads an optional [`LoadedSectionRange`] when `flag` is set in `flags`.
    ///
    /// # Arguments
    /// * `flags` - Header presence bitmask.
    /// * `flag` - Specific `FLAG_HAS_*` bit to test.
    ///
    /// # Returns
    /// `Ok(Some(range))` when present, or `Ok(None)` when omitted.
    ///
    /// # Errors
    /// Returns [`OlangError::DynlinkError`] on truncation.
    fn read_optional_section(
        &mut self,
        flags: u16,
        flag: u16,
    ) -> OlangResult<Option<LoadedSectionRange>> {
        if (flags & flag) == 0 {
            return Ok(None);
        }
        let virtual_addr = self.read_u64()?;
        let byte_len = usize::try_from(self.read_u64()?).unwrap_or(usize::MAX);
        Ok(Some(LoadedSectionRange {
            virtual_addr,
            byte_len,
        }))
    }
}

/// Validates and parses an `OLANGDYN\x02` `@__olang_plugin_descriptor` binary slice.
///
/// # Arguments
/// * `bytes` - Raw descriptor byte slice.
/// * `plugin_path` - Filesystem path of the plugin for structured [`OlangError::DynlinkError`] reporting.
///
/// # Returns
/// Validated [`ParsedPluginDescriptorV2`].
///
/// # Errors
/// Returns [`OlangError::DynlinkError`] with [`DynlinkErrorKind::NotABytecodeFile`] on bad magic
/// or [`DynlinkErrorKind::CorruptedInterface`] on bad version, flags, UTF-8, or truncated/trailing bytes.
pub fn decode_plugin_descriptor_v2(
    bytes: &[u8],
    plugin_path: &Path,
) -> OlangResult<ParsedPluginDescriptorV2> {
    if bytes.len() < PLUGIN_DESCRIPTOR_HEADER_BYTES || bytes.len() > MAX_PLUGIN_DESCRIPTOR_BYTES {
        return Err(OlangError::DynlinkError {
            plugin_path: plugin_path.to_path_buf(),
            kind: DynlinkErrorKind::NotABytecodeFile(plugin_path.display().to_string()),
        });
    }
    if bytes.get(..8) != Some(b"OLANGDYN".as_slice()) {
        return Err(OlangError::DynlinkError {
            plugin_path: plugin_path.to_path_buf(),
            kind: DynlinkErrorKind::NotABytecodeFile(plugin_path.display().to_string()),
        });
    }
    if bytes.get(8) != Some(&0x02) {
        return Err(OlangError::DynlinkError {
            plugin_path: plugin_path.to_path_buf(),
            kind: DynlinkErrorKind::CorruptedInterface(format!(
                "{} (unsupported OLANGDYN version)",
                plugin_path.display()
            )),
        });
    }
    let mut rdr = DescriptorReader {
        bytes,
        cursor: 9,
        plugin_path,
    };
    let safety_raw = rdr.take_bytes(1)?.first().copied().unwrap_or(255);
    let ffi_safety = PluginFfiSafety::from_wire_byte(safety_raw)
        .ok_or_else(|| rdr.corrupted("invalid ffi_safety byte"))?;
    let flags = rdr.read_u16()?;
    if (flags & !ALL_KNOWN_SECTION_FLAGS) != 0 {
        return Err(rdr.corrupted("unknown descriptor section flags"));
    }
    let declared_len = usize::try_from(rdr.read_u32()?).unwrap_or(0);
    if declared_len != bytes.len() {
        return Err(rdr.corrupted("declared total_byte_len mismatch"));
    }
    decode_descriptor_body(&mut rdr, ffi_safety, flags)
}

/// Decodes the body of an `OLANGDYN\x02` descriptor after its 16-byte header has been validated.
///
/// # Arguments
/// * `rdr` - Active [`DescriptorReader`] positioned at byte offset `16`.
/// * `ffi_safety` - Decoded [`PluginFfiSafety`].
/// * `flags` - Validated section presence bitmask.
///
/// # Returns
/// Decoded [`ParsedPluginDescriptorV2`].
///
/// # Errors
/// Returns [`OlangError::DynlinkError`] (`CorruptedInterface`) on malformed body records or trailing bytes.
fn decode_descriptor_body(
    rdr: &mut DescriptorReader<'_>,
    ffi_safety: PluginFfiSafety,
    flags: u16,
) -> OlangResult<ParsedPluginDescriptorV2> {
    let iface_count = usize::try_from(rdr.read_u32()?).unwrap_or(0);
    if iface_count > 65_536 {
        return Err(rdr.corrupted("implements_interfaces count exceeds 65536"));
    }
    let mut implements_interfaces = Vec::with_capacity(iface_count);
    for _ in 0..iface_count {
        implements_interfaces.push(rdr.read_lp_string()?);
    }
    let exported_units = rdr.read_unit_digest_list()?;
    let imported_units = rdr.read_unit_digest_list()?;
    let stackmap_section = rdr.read_optional_section(flags, FLAG_HAS_STACKMAP)?;
    let eh_frame_section = rdr.read_optional_section(flags, FLAG_HAS_EH_FRAME)?;
    let backtrace_sites_section = rdr.read_optional_section(flags, FLAG_HAS_BACKTRACE_SITES)?;
    let closure_code_table = if (flags & FLAG_HAS_CLOSURE_CODE_TABLE) != 0 {
        let raw_dig = rdr.take_bytes(16)?;
        let mut dig = [0_u8; 16];
        dig.copy_from_slice(raw_dig);
        let fn_cnt = usize::try_from(rdr.read_u32()?).unwrap_or(0);
        if fn_cnt > 1_048_576 {
            return Err(rdr.corrupted("closure code table count exceeds 1M"));
        }
        let mut fn_addrs = Vec::with_capacity(fn_cnt);
        for _ in 0..fn_cnt {
            fn_addrs.push(rdr.read_u64()?);
        }
        Some((dig, fn_addrs))
    } else {
        None
    };
    let root_cnt = usize::try_from(rdr.read_u32()?).unwrap_or(0);
    if root_cnt > 1_048_576 {
        return Err(rdr.corrupted("global_roots count exceeds 1M"));
    }
    let mut global_roots = Vec::with_capacity(root_cnt);
    for _ in 0..root_cnt {
        global_roots.push(rdr.read_u64()?);
    }
    let initializer_addr = if (flags & FLAG_HAS_INITIALIZER_ADDR) != 0 {
        Some(rdr.read_u64()?)
    } else {
        None
    };
    if rdr.cursor != rdr.bytes.len() {
        return Err(rdr.corrupted("trailing bytes after descriptor payload"));
    }
    Ok(ParsedPluginDescriptorV2 {
        ffi_safety,
        implements_interfaces,
        exported_units,
        imported_units,
        stackmap_section,
        eh_frame_section,
        backtrace_sites_section,
        closure_code_table,
        global_roots,
        initializer_addr,
    })
}

/// Reads and validates a self-delimited `OLANGDYN\x02` descriptor from runtime symbol address `desc_addr`.
///
/// # Arguments
/// * `desc_addr` - Non-zero runtime virtual address of `@__olang_plugin_descriptor`.
/// * `plugin_path` - Filesystem path of the plugin for diagnostics.
///
/// # Returns
/// Validated [`ParsedPluginDescriptorV2`].
///
/// # Errors
/// Returns [`OlangError::DynlinkError`] if `desc_addr` is null, magic/version fails, or length is out of bounds.
///
/// # Safety
/// When non-zero, `desc_addr` must point to at least 16 readable header bytes, and when the
/// `OLANGDYN\x02` magic matches, `total_byte_len` readable static descriptor bytes.
pub unsafe fn read_plugin_descriptor_from_addr(
    desc_addr: u64,
    plugin_path: &Path,
) -> OlangResult<ParsedPluginDescriptorV2> {
    let addr_usize = usize::try_from(desc_addr).unwrap_or(0);
    if addr_usize == 0 {
        return Err(OlangError::DynlinkError {
            plugin_path: plugin_path.to_path_buf(),
            kind: DynlinkErrorKind::NotABytecodeFile(plugin_path.display().to_string()),
        });
    }
    let hdr_ptr = ptr::with_exposed_provenance::<u8>(addr_usize);
    // SAFETY: Caller guarantees non-zero `desc_addr` points to at least 16 readable header bytes.
    let hdr = unsafe { core::slice::from_raw_parts(hdr_ptr, PLUGIN_DESCRIPTOR_HEADER_BYTES) };
    if hdr.get(..8) != Some(b"OLANGDYN".as_slice()) {
        return Err(OlangError::DynlinkError {
            plugin_path: plugin_path.to_path_buf(),
            kind: DynlinkErrorKind::NotABytecodeFile(plugin_path.display().to_string()),
        });
    }
    if hdr.get(8) != Some(&0x02) {
        return Err(OlangError::DynlinkError {
            plugin_path: plugin_path.to_path_buf(),
            kind: DynlinkErrorKind::CorruptedInterface(format!(
                "{} (unsupported OLANGDYN version)",
                plugin_path.display()
            )),
        });
    }
    let mut len_bytes = [0_u8; 4];
    for (dst, &src) in len_bytes.iter_mut().zip(hdr.iter().skip(12)) {
        *dst = src;
    }
    let total_len = usize::try_from(u32::from_le_bytes(len_bytes)).unwrap_or(0);
    if !(PLUGIN_DESCRIPTOR_HEADER_BYTES..=MAX_PLUGIN_DESCRIPTOR_BYTES).contains(&total_len) {
        return Err(OlangError::DynlinkError {
            plugin_path: plugin_path.to_path_buf(),
            kind: DynlinkErrorKind::CorruptedInterface(format!(
                "{} (invalid OLANGDYN total_byte_len {total_len})",
                plugin_path.display()
            )),
        });
    }
    // SAFETY: Validated `OLANGDYN\x02` header guarantees `total_len` readable descriptor bytes.
    let full_slice = unsafe { core::slice::from_raw_parts(hdr_ptr, total_len) };
    decode_plugin_descriptor_v2(full_slice, plugin_path)
}

/// Internal state of [`DynlinkRegistry`].
#[derive(Debug)]
struct DynlinkRegistryInner {
    /// Ordered main-program unit names (`caml_dynlink_get_main_units`).
    main_order: Vec<String>,
    /// Main-program `unit_name -> interface_sha256` map.
    main_digests: BTreeMap<String, [u8; 32]>,
    /// Ordered publicly loaded dynamic unit names (`Dynlink.loadfile`).
    public_order: Vec<String>,
    /// Publicly loaded `unit_name -> interface_sha256` map.
    public_digests: BTreeMap<String, [u8; 32]>,
    /// Pending public host interfaces `unit_name -> Option<expected_sha256>` that private loads cannot implement.
    public_interfaces: BTreeMap<String, Option<[u8; 32]>>,
    /// Active safety, legacy, and unit-sandbox policy.
    policy: DynlinkPolicyConfig,
}

impl Default for DynlinkRegistryInner {
    fn default() -> Self {
        let mut main_order = Vec::with_capacity(BUILTIN_MAIN_UNITS.len());
        let mut main_digests = BTreeMap::new();
        for name in BUILTIN_MAIN_UNITS {
            let owned = String::from(name);
            let sha = compute_interface_sha256_tag(name, b"olang-5.5.2-stdlib");
            main_order.push(owned.clone());
            let _ = main_digests.insert(owned, sha);
        }
        Self {
            main_order,
            main_digests,
            public_order: Vec::new(),
            public_digests: BTreeMap::new(),
            public_interfaces: BTreeMap::new(),
            policy: DynlinkPolicyConfig::default(),
        }
    }
}

/// Thread-safe `Dynlink` unit manifest, interface digest registry, and security policy store.
#[derive(Debug, Default)]
pub struct DynlinkRegistry {
    /// Synchronized manifest and policy state.
    inner: Mutex<DynlinkRegistryInner>,
}

impl DynlinkRegistry {
    /// Constructs a fresh [`DynlinkRegistry`] pre-populated with standard main-program units.
    ///
    /// # Returns
    /// Initialized [`DynlinkRegistry`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Constructs an empty [`DynlinkRegistry`] with zero pre-populated main units for hermetic unit tests.
    ///
    /// # Arguments
    /// * `policy` - Initial [`DynlinkPolicyConfig`].
    ///
    /// # Returns
    /// Hermetic [`DynlinkRegistry`].
    #[must_use]
    pub const fn with_empty_main_units(policy: DynlinkPolicyConfig) -> Self {
        Self {
            inner: Mutex::new(DynlinkRegistryInner {
                main_order: Vec::new(),
                main_digests: BTreeMap::new(),
                public_order: Vec::new(),
                public_digests: BTreeMap::new(),
                public_interfaces: BTreeMap::new(),
                policy,
            }),
        }
    }

    /// Acquires `self.inner` recovering state even if poisoned.
    ///
    /// # Returns
    /// Mutex guard over [`DynlinkRegistryInner`].
    fn lock_inner(&self) -> std::sync::MutexGuard<'_, DynlinkRegistryInner> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Registers or updates a statically linked main-program unit and its 32-byte SHA-256 interface digest.
    ///
    /// # Arguments
    /// * `unit_name` - Capitalized OCaml unit name.
    /// * `interface_sha256` - 32-byte SHA-256 digest of the unit's `.cmi`/`.ocmi` interface.
    pub fn register_main_unit(&self, unit_name: &str, interface_sha256: [u8; 32]) {
        let mut guard = self.lock_inner();
        if !guard.main_digests.contains_key(unit_name) {
            guard.main_order.push(unit_name.to_owned());
        }
        let _ = guard
            .main_digests
            .insert(unit_name.to_owned(), interface_sha256);
    }

    /// Registers a public host plugin interface (`expected_sha256`) that `loadfile_private` must not implement.
    ///
    /// # Arguments
    /// * `interface_unit` - Capitalized public interface unit name.
    /// * `expected_sha256` - Optional expected 32-byte SHA-256 digest for public implementations.
    pub fn register_public_interface(
        &self,
        interface_unit: &str,
        expected_sha256: Option<[u8; 32]>,
    ) {
        let mut guard = self.lock_inner();
        let _ = guard
            .public_interfaces
            .insert(interface_unit.to_owned(), expected_sha256);
    }

    /// Replaces the active [`DynlinkPolicyConfig`].
    ///
    /// # Arguments
    /// * `policy` - New [`DynlinkPolicyConfig`].
    pub fn set_policy(&self, policy: DynlinkPolicyConfig) {
        self.lock_inner().policy = policy;
    }

    /// Queries a snapshot of the active [`DynlinkPolicyConfig`].
    ///
    /// # Returns
    /// Cloned [`DynlinkPolicyConfig`].
    #[must_use]
    pub fn policy(&self) -> DynlinkPolicyConfig {
        self.lock_inner().policy.clone()
    }

    /// Queries the ordered list of main-program compilation unit names.
    ///
    /// # Returns
    /// Ordered `Vec<String>` of statically linked main units.
    #[must_use]
    pub fn main_units(&self) -> Vec<String> {
        self.lock_inner().main_order.clone()
    }

    /// Queries the ordered list of publicly loaded dynamic unit names.
    ///
    /// # Returns
    /// Ordered `Vec<String>` of public dynamically loaded units.
    #[must_use]
    pub fn public_loaded_units(&self) -> Vec<String> {
        self.lock_inner().public_order.clone()
    }

    /// Looks up the registered 32-byte SHA-256 digest for `unit_name` across main and public units.
    ///
    /// # Arguments
    /// * `unit_name` - Capitalized OCaml unit name.
    ///
    /// # Returns
    /// `Some([u8; 32])` when `unit_name` is linked or publicly loaded, else `None`.
    #[must_use]
    pub fn lookup_unit_digest(&self, unit_name: &str) -> Option<[u8; 32]> {
        let guard = self.lock_inner();
        guard
            .main_digests
            .get(unit_name)
            .or_else(|| guard.public_digests.get(unit_name))
            .copied()
    }

    /// Records `exported_units` as publicly loaded after their initializers finish cleanly.
    ///
    /// # Arguments
    /// * `exported_units` - Slice of `(unit_name, sha256)` pairs exported by a public plugin.
    fn commit_public_units(&self, exported_units: &[(String, [u8; 32])]) {
        let mut guard = self.lock_inner();
        for (name, sha) in exported_units {
            if !guard.public_digests.contains_key(name) {
                guard.public_order.push(name.clone());
            }
            let _ = guard.public_digests.insert(name.clone(), *sha);
        }
    }
}

/// Returns the process-wide [`DynlinkRegistry`].
///
/// # Returns
/// Static reference to the global [`DynlinkRegistry`].
#[must_use]
pub fn global_dynlink_registry() -> &'static DynlinkRegistry {
    static REG: OnceLock<DynlinkRegistry> = OnceLock::new();
    REG.get_or_init(DynlinkRegistry::new)
}

/// Registers a statically linked main-program unit and its SHA-256 interface digest in [`global_dynlink_registry`].
///
/// # Arguments
/// * `unit_name` - Capitalized OCaml compilation unit name.
/// * `interface_sha256` - 32-byte SHA-256 interface digest.
pub fn register_main_program_unit(unit_name: &str, interface_sha256: [u8; 32]) {
    global_dynlink_registry().register_main_unit(unit_name, interface_sha256);
}

/// Updates the process-wide [`DynlinkPolicyConfig`] on [`global_dynlink_registry`].
///
/// # Arguments
/// * `policy` - New [`DynlinkPolicyConfig`].
pub fn set_dynlink_policy(policy: DynlinkPolicyConfig) {
    global_dynlink_registry().set_policy(policy);
}

/// Queries the active process-wide [`DynlinkPolicyConfig`] from [`global_dynlink_registry`].
///
/// # Returns
/// Current [`DynlinkPolicyConfig`].
#[must_use]
pub fn current_dynlink_policy() -> DynlinkPolicyConfig {
    global_dynlink_registry().policy()
}

/// Global registry of plugin `.eh_frame` / `.pdata` unwind section bounds registered by Stage 3.
///
/// # Returns
/// Mutex-guarded list of active plugin [`LoadedSectionRange`] unwind tables.
fn plugin_eh_frame_registry() -> &'static Mutex<Vec<LoadedSectionRange>> {
    static EH: OnceLock<Mutex<Vec<LoadedSectionRange>>> = OnceLock::new();
    EH.get_or_init(|| Mutex::new(Vec::new()))
}

/// Records a non-empty `.eh_frame` / `.pdata` [`LoadedSectionRange`] in `plugin_eh_frame_registry`.
///
/// # Arguments
/// * `range` - Validated non-empty `.eh_frame` / `.pdata` range.
pub fn record_plugin_eh_frame_range(range: LoadedSectionRange) {
    if range.virtual_addr == 0 || range.byte_len == 0 {
        return;
    }
    let mut guard = plugin_eh_frame_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !guard.contains(&range) {
        guard.push(range);
    }
}

/// Returns a snapshot of all registered plugin `.eh_frame` / `.pdata` unwind section bounds.
///
/// # Returns
/// Cloned `Vec<LoadedSectionRange>`.
#[must_use]
pub fn registered_plugin_eh_frame_ranges() -> Vec<LoadedSectionRange> {
    plugin_eh_frame_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

/// Verified payload carried across Stages 2..4 of [`PluginLoader`].
#[derive(Debug)]
enum VerifiedPluginPayload {
    /// Verified `OLANGDYN\x02` binary descriptor.
    Descriptor(Box<ParsedPluginDescriptorV2>),
    /// Legacy shared object permitted under [`LegacyUnverifiedPluginPolicy::AllowLegacyWhenUnsafeAllowed`].
    LegacyUnverified,
}

/// Four-stage compile-time phantom typestate `Dynlink` loader parameterized by state `S`.
///
/// Transitions strictly in order:
/// 1. [`RawPluginPath`] (`PluginLoader<PluginRawPathState>`)
/// 2. [`VerifiedPluginHeader`] (`PluginLoader<PluginDigestsVerifiedState>`)
/// 3. [`RegisteredPluginSections`] (`PluginLoader<PluginSectionsRegisteredState>`)
/// 4. [`InitializedPlugin`] (`PluginLoader<PluginInitializedState>`)
pub struct PluginLoader<'a, S> {
    /// Hexagonal [`DynamicLibraryPort`] (`HostDynamicLibraryAdapter` or `InMemoryDynlinkDouble`).
    port: &'a dyn DynamicLibraryPort,
    /// Target `.cmxs` / `.dylib` / `.so` / `.dll` path.
    path: PathBuf,
    /// Public (`RTLD_GLOBAL`) vs private (`RTLD_LOCAL`) symbol binding visibility.
    visibility: DynlibSymbolVisibility,
    /// Active [`DynlibHandle`] populated once opened in Stage 2.
    handle: DynlibHandle,
    /// Mapped `.text`, `.llvm_stackmaps`, and `.eh_frame` bounds discovered in Stage 2.
    sections: PluginLoadedSections,
    /// Verified `OLANGDYN\x02` descriptor or legacy fallback mode.
    payload: VerifiedPluginPayload,
    /// Ordered exported compilation unit names populated on Stage 4 completion.
    loaded_units: Vec<String>,
    /// Zero-sized compile-time phantom typestate marker.
    _state: PhantomData<S>,
}

impl<S> std::fmt::Debug for PluginLoader<'_, S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PluginLoader")
            .field("path", &self.path)
            .field("visibility", &self.visibility)
            .field("handle", &self.handle)
            .field("sections", &self.sections)
            .field("payload", &self.payload)
            .field("loaded_units", &self.loaded_units)
            .finish_non_exhaustive()
    }
}

/// Stage 1 `Dynlink` typestate alias: unverified plugin filesystem path (`TODO_PLAN.md` §0.3 / §8.3).
pub type RawPluginPath<'a> = PluginLoader<'a, PluginRawPathState>;

/// Stage 2 `Dynlink` typestate alias: `@__olang_plugin_descriptor` policies and SHA-256 digests verified.
pub type VerifiedPluginHeader<'a> = PluginLoader<'a, PluginDigestsVerifiedState>;

/// Stage 3 `Dynlink` typestate alias: stackmaps, `.eh_frame`, `OLANGBTS`, closure tables, and global roots registered.
pub type RegisteredPluginSections<'a> = PluginLoader<'a, PluginSectionsRegisteredState>;

/// Stage 4 `Dynlink` typestate alias: top-level OCaml module initializers executed and units committed.
pub type InitializedPlugin<'a> = PluginLoader<'a, PluginInitializedState>;

/// Placeholder empty [`PluginLoadedSections`] prior to Stage 2 `open_library`.
const EMPTY_LOADED_SECTIONS: PluginLoadedSections = PluginLoadedSections {
    text: LoadedSectionRange {
        virtual_addr: 0,
        byte_len: 0,
    },
    stackmaps: None,
    eh_frame: None,
};

impl<'a> RawPluginPath<'a> {
    /// Enters Stage 1 (`PluginRawPathState`) for `path` and `visibility` over `port`.
    ///
    /// # Arguments
    /// * `port` - [`DynamicLibraryPort`] implementation.
    /// * `path` - Filesystem path to the `.cmxs` / shared library.
    /// * `visibility` - [`DynlibSymbolVisibility`] (`GlobalPublic` vs `LocalPrivate`).
    ///
    /// # Returns
    /// Stage 1 [`RawPluginPath`] handle.
    #[must_use]
    pub fn new(
        port: &'a dyn DynamicLibraryPort,
        path: impl Into<PathBuf>,
        visibility: DynlibSymbolVisibility,
    ) -> Self {
        Self {
            port,
            path: path.into(),
            visibility,
            handle: DynlibHandle::new(0),
            sections: EMPTY_LOADED_SECTIONS,
            payload: VerifiedPluginPayload::LegacyUnverified,
            loaded_units: Vec::new(),
            _state: PhantomData,
        }
    }

    /// Opens `self.path` and verifies `@__olang_plugin_descriptor` against [`global_dynlink_registry`].
    ///
    /// # Returns
    /// Stage 2 [`VerifiedPluginHeader`] on policy and SHA-256 digest verification success.
    ///
    /// # Errors
    /// Closes the library handle and returns [`OlangError::DynlinkError`] if opening or verification fails.
    pub fn open_and_verify(self) -> OlangResult<VerifiedPluginHeader<'a>> {
        self.open_and_verify_with_registry(global_dynlink_registry())
    }

    /// Opens `self.path` and verifies `@__olang_plugin_descriptor` against an explicit `registry`.
    ///
    /// # Arguments
    /// * `registry` - Target [`DynlinkRegistry`] providing unit digests and [`DynlinkPolicyConfig`].
    ///
    /// # Returns
    /// Stage 2 [`VerifiedPluginHeader`] on verification success.
    ///
    /// # Errors
    /// Closes the library handle and returns [`OlangError::DynlinkError`] on any policy or digest violation.
    pub fn open_and_verify_with_registry(
        self,
        registry: &DynlinkRegistry,
    ) -> OlangResult<VerifiedPluginHeader<'a>> {
        if self.path.as_os_str().to_string_lossy().contains('\0') {
            return Err(OlangError::DynlinkError {
                plugin_path: self.path,
                kind: DynlinkErrorKind::CannotOpenDynamicLibrary(String::from(
                    "Dynlink: plugin path contains NUL byte",
                )),
            });
        }
        let handle = self.port.open_library(&self.path, self.visibility)?;
        match verify_opened_handle(self.port, handle, &self.path, self.visibility, registry) {
            Ok((sections, payload)) => Ok(PluginLoader {
                port: self.port,
                path: self.path,
                visibility: self.visibility,
                handle,
                sections,
                payload,
                loaded_units: Vec::new(),
                _state: PhantomData,
            }),
            Err(err) => {
                let _ = self.port.close_library(handle);
                Err(err)
            }
        }
    }
}

/// Inspects an opened `handle`, reading and policy-checking `@__olang_plugin_descriptor` (or legacy policy).
///
/// # Arguments
/// * `port` - Active [`DynamicLibraryPort`].
/// * `handle` - Opened [`DynlibHandle`].
/// * `path` - Plugin path for diagnostics.
/// * `visibility` - [`DynlibSymbolVisibility`].
/// * `registry` - [`DynlinkRegistry`] policy and digest manifest.
///
/// # Returns
/// Pair `(PluginLoadedSections, VerifiedPluginPayload)`.
///
/// # Errors
/// Returns [`OlangError::DynlinkError`] if sections, descriptor decoding, or policy verification fails.
fn verify_opened_handle(
    port: &dyn DynamicLibraryPort,
    handle: DynlibHandle,
    path: &Path,
    visibility: DynlibSymbolVisibility,
    registry: &DynlinkRegistry,
) -> OlangResult<(PluginLoadedSections, VerifiedPluginPayload)> {
    let sections = port.loaded_sections(handle)?;
    if let Ok(desc_addr) = port.lookup_symbol(handle, PLUGIN_DESCRIPTOR_SYMBOL) {
        // SAFETY: `desc_addr` was resolved from `@__olang_plugin_descriptor` inside `handle`.
        let parsed = unsafe { read_plugin_descriptor_from_addr(desc_addr, path) }?;
        verify_descriptor_policies(&parsed, visibility, path, registry)?;
        Ok((
            sections,
            VerifiedPluginPayload::Descriptor(Box::new(parsed)),
        ))
    } else {
        let pol = registry.policy();
        if pol.legacy_policy == LegacyUnverifiedPluginPolicy::ForbidLegacyWithoutDescriptor {
            return Err(OlangError::DynlinkError {
                plugin_path: path.to_path_buf(),
                kind: DynlinkErrorKind::NotABytecodeFile(path.display().to_string()),
            });
        }
        if pol.safety_policy == DynlinkSafetyPolicy::ForbidUnsafeModules {
            return Err(OlangError::DynlinkError {
                plugin_path: path.to_path_buf(),
                kind: DynlinkErrorKind::UnsafeFile,
            });
        }
        Ok((sections, VerifiedPluginPayload::LegacyUnverified))
    }
}

/// Enforces all safety, visibility, allowed-unit, duplicate-module, and SHA-256 import policies on `desc`.
///
/// # Arguments
/// * `desc` - Decoded [`ParsedPluginDescriptorV2`].
/// * `visibility` - [`DynlibSymbolVisibility`] (`LocalPrivate` vs `GlobalPublic`).
/// * `path` - Plugin path for [`OlangError::DynlinkError`].
/// * `registry` - [`DynlinkRegistry`] manifest.
///
/// # Errors
/// Returns [`OlangError::DynlinkError`] prior to any section registration or initializer execution.
fn verify_descriptor_policies(
    desc: &ParsedPluginDescriptorV2,
    visibility: DynlibSymbolVisibility,
    path: &Path,
    registry: &DynlinkRegistry,
) -> OlangResult<()> {
    let guard = registry.lock_inner();
    if guard.policy.safety_policy == DynlinkSafetyPolicy::ForbidUnsafeModules
        && desc.ffi_safety == PluginFfiSafety::UsesUnsafeFfi
    {
        drop(guard);
        return Err(OlangError::DynlinkError {
            plugin_path: path.to_path_buf(),
            kind: DynlinkErrorKind::UnsafeFile,
        });
    }
    let vis_res = verify_visibility_and_exports(desc, visibility, path, &guard);
    if let Err(err) = vis_res {
        drop(guard);
        return Err(err);
    }
    let imp_res = verify_imports(desc, path, &guard);
    drop(guard);
    imp_res
}

/// Enforces private-interface prohibitions, allowed-unit filters, and duplicate/conflicting export checks.
///
/// # Arguments
/// * `desc` - Decoded [`ParsedPluginDescriptorV2`].
/// * `visibility` - [`DynlibSymbolVisibility`].
/// * `path` - Plugin path.
/// * `reg` - Locked [`DynlinkRegistryInner`].
///
/// # Errors
/// Returns [`OlangError::DynlinkError`] on policy or duplicate/conflicting export failure.
fn verify_visibility_and_exports(
    desc: &ParsedPluginDescriptorV2,
    visibility: DynlibSymbolVisibility,
    path: &Path,
    reg: &DynlinkRegistryInner,
) -> OlangResult<()> {
    if visibility == DynlibSymbolVisibility::LocalPrivate {
        if let Some(iface) = desc.implements_interfaces.first() {
            return Err(OlangError::DynlinkError {
                plugin_path: path.to_path_buf(),
                kind: DynlinkErrorKind::PrivateLibraryCannotImplementInterface(iface.clone()),
            });
        }
        for (exp_unit, _) in &desc.exported_units {
            if reg.public_interfaces.contains_key(exp_unit) {
                return Err(OlangError::DynlinkError {
                    plugin_path: path.to_path_buf(),
                    kind: DynlinkErrorKind::PrivateLibraryCannotImplementInterface(
                        exp_unit.clone(),
                    ),
                });
            }
        }
    }
    let mut seen_in_plugin: BTreeMap<&str, &[u8; 32]> = BTreeMap::new();
    for (exp_unit, exp_sha) in &desc.exported_units {
        if !reg.policy.allowed_units.permits_unit(exp_unit) {
            return Err(OlangError::DynlinkError {
                plugin_path: path.to_path_buf(),
                kind: DynlinkErrorKind::UnavailableUnit(exp_unit.clone()),
            });
        }
        if let Some(&prev_sha) = seen_in_plugin.get(exp_unit.as_str()) {
            if prev_sha != exp_sha {
                return Err(OlangError::DynlinkError {
                    plugin_path: path.to_path_buf(),
                    kind: DynlinkErrorKind::InconsistentImplementation(exp_unit.clone()),
                });
            }
        } else {
            let _ = seen_in_plugin.insert(exp_unit.as_str(), exp_sha);
        }
        if visibility == DynlibSymbolVisibility::GlobalPublic {
            if reg.main_digests.contains_key(exp_unit) || reg.public_digests.contains_key(exp_unit)
            {
                return Err(OlangError::DynlinkError {
                    plugin_path: path.to_path_buf(),
                    kind: DynlinkErrorKind::ModuleAlreadyLoaded(exp_unit.clone()),
                });
            }
            if let Some(Some(expected_sha)) = reg.public_interfaces.get(exp_unit)
                && expected_sha != exp_sha
            {
                return Err(OlangError::DynlinkError {
                    plugin_path: path.to_path_buf(),
                    kind: DynlinkErrorKind::InconsistentImplementation(exp_unit.clone()),
                });
            }
        }
    }
    Ok(())
}

/// Verifies every imported `(unit_name, sha256)` assumption against `reg.policy.allowed_units` and loaded digests.
///
/// # Arguments
/// * `desc` - Decoded [`ParsedPluginDescriptorV2`].
/// * `path` - Plugin path.
/// * `reg` - Locked [`DynlinkRegistryInner`].
///
/// # Errors
/// Returns [`DynlinkErrorKind::UnavailableUnit`] or [`DynlinkErrorKind::InconsistentImport`] on mismatch.
fn verify_imports(
    desc: &ParsedPluginDescriptorV2,
    path: &Path,
    reg: &DynlinkRegistryInner,
) -> OlangResult<()> {
    for (imp_unit, imp_sha) in &desc.imported_units {
        if !reg.policy.allowed_units.permits_unit(imp_unit) {
            return Err(OlangError::DynlinkError {
                plugin_path: path.to_path_buf(),
                kind: DynlinkErrorKind::UnavailableUnit(imp_unit.clone()),
            });
        }
        let Some(host_sha) = reg
            .main_digests
            .get(imp_unit)
            .or_else(|| reg.public_digests.get(imp_unit))
        else {
            return Err(OlangError::DynlinkError {
                plugin_path: path.to_path_buf(),
                kind: DynlinkErrorKind::UnavailableUnit(imp_unit.clone()),
            });
        };
        if host_sha != imp_sha {
            return Err(OlangError::DynlinkError {
                plugin_path: path.to_path_buf(),
                kind: DynlinkErrorKind::InconsistentImport(imp_unit.clone()),
            });
        }
    }
    Ok(())
}

impl<'a> VerifiedPluginHeader<'a> {
    /// Returns the verified active [`DynlibHandle`].
    ///
    /// # Returns
    /// Active [`DynlibHandle`].
    #[must_use]
    pub const fn handle(&self) -> DynlibHandle {
        self.handle
    }

    /// Returns the mapped [`PluginLoadedSections`] discovered for this plugin.
    ///
    /// # Returns
    /// [`PluginLoadedSections`] metadata.
    #[must_use]
    pub const fn loaded_sections(&self) -> PluginLoadedSections {
        self.sections
    }

    /// Returns the parsed `OLANGDYN\x02` descriptor when present (`None` for legacy fallback loads).
    ///
    /// # Returns
    /// `Some(&ParsedPluginDescriptorV2)` for v2 plugins, or `None` for legacy shared libraries.
    #[must_use]
    pub fn descriptor(&self) -> Option<&ParsedPluginDescriptorV2> {
        match &self.payload {
            VerifiedPluginPayload::Descriptor(desc) => Some(desc.as_ref()),
            VerifiedPluginPayload::LegacyUnverified => None,
        }
    }

    /// Registers stackmaps, `.eh_frame`, `OLANGBTS` backtraces, DWARF image paths, closure code tables,
    /// and global GC roots with `olang-rt`, advancing to Stage 3 ([`RegisteredPluginSections`]).
    ///
    /// # Returns
    /// Stage 3 [`RegisteredPluginSections`] ready to run module initializers.
    #[must_use]
    pub fn register_sections(self) -> RegisteredPluginSections<'a> {
        register_code_and_unwind_sections(&self.sections, self.descriptor());
        register_backtrace_and_dwarf(
            self.port,
            self.handle,
            &self.path,
            &self.sections,
            self.descriptor(),
        );
        if let Some(desc) = self.descriptor() {
            if let Some((dig_bytes, ref fn_addrs)) = desc.closure_code_table {
                register_code_table(MarshalCodeDigest::new(dig_bytes), fn_addrs);
                for &fn_addr in fn_addrs {
                    register_code_pointer(fn_addr);
                }
            }
            for &root_addr in &desc.global_roots {
                let addr_u = usize::try_from(root_addr).unwrap_or(0);
                if addr_u != 0 {
                    let slot_ptr = ptr::with_exposed_provenance_mut::<CamlValue>(addr_u);
                    // SAFETY: Verified descriptor `global_roots` entries point to static `CamlValue` slots.
                    unsafe { caml_register_global_root(slot_ptr) };
                }
            }
        }
        PluginLoader {
            port: self.port,
            path: self.path,
            visibility: self.visibility,
            handle: self.handle,
            sections: self.sections,
            payload: self.payload,
            loaded_units: Vec::new(),
            _state: PhantomData,
        }
    }
}

/// Registers `.text` code ranges, `.llvm_stackmaps`, and `.eh_frame` unwind ranges for a verified plugin.
///
/// # Arguments
/// * `sections` - [`PluginLoadedSections`] reported by the [`DynamicLibraryPort`].
/// * `desc_opt` - Optional [`ParsedPluginDescriptorV2`].
fn register_code_and_unwind_sections(
    sections: &PluginLoadedSections,
    desc_opt: Option<&ParsedPluginDescriptorV2>,
) {
    if sections.text.virtual_addr != 0 && sections.text.byte_len > 0 {
        let end = sections
            .text
            .virtual_addr
            .saturating_add(u64::try_from(sections.text.byte_len).unwrap_or(0));
        register_code_range(sections.text.virtual_addr, end);
    }
    let stackmap_opt = desc_opt
        .and_then(|d| d.stackmap_section)
        .or(sections.stackmaps);
    if let Some(sm) = stackmap_opt {
        let start_u = usize::try_from(sm.virtual_addr).unwrap_or(0);
        if start_u != 0 && sm.byte_len >= 16 {
            let start_ptr = ptr::with_exposed_provenance::<u8>(start_u);
            let end_ptr = ptr::with_exposed_provenance::<u8>(start_u.saturating_add(sm.byte_len));
            // SAFETY: `[start_ptr .. end_ptr)` is a mapped static `.llvm_stackmaps` section inside the plugin.
            unsafe {
                program_entry::olang_rt_register_llvm_stackmap_range(start_ptr, end_ptr);
            }
        }
    }
    let eh_opt = desc_opt
        .and_then(|d| d.eh_frame_section)
        .or(sections.eh_frame);
    if let Some(eh) = eh_opt {
        record_plugin_eh_frame_range(eh);
    }
}

/// Registers `OLANGBTS` backtrace PC sites and DWARF `.debug_line` image paths for a verified plugin.
///
/// # Arguments
/// * `port` - Active [`DynamicLibraryPort`].
/// * `handle` - Active [`DynlibHandle`].
/// * `path` - Plugin filesystem path.
/// * `sections` - [`PluginLoadedSections`].
/// * `desc_opt` - Optional [`ParsedPluginDescriptorV2`].
fn register_backtrace_and_dwarf(
    port: &dyn DynamicLibraryPort,
    handle: DynlibHandle,
    path: &Path,
    sections: &PluginLoadedSections,
    desc_opt: Option<&ParsedPluginDescriptorV2>,
) {
    let bts_addr_opt = desc_opt
        .and_then(|d| d.backtrace_sites_section)
        .and_then(|r| (r.virtual_addr != 0 && r.byte_len >= 16).then_some(r.virtual_addr))
        .or_else(|| {
            port.lookup_symbol(handle, PLUGIN_BACKTRACE_SITES_SYMBOL)
                .ok()
        });
    let bts_u = bts_addr_opt
        .and_then(|a| usize::try_from(a).ok())
        .unwrap_or(0);
    if bts_u != 0 {
        let bts_ptr = ptr::with_exposed_provenance::<u8>(bts_u);
        // SAFETY: `bts_ptr` points to a mapped `@__olang_backtrace_sites` (`OLANGBTS`) table.
        unsafe { backtrace::olang_rt_register_backtrace_sites(bts_ptr) };
    }
    let probe_u64 = if sections.text.virtual_addr != 0 {
        sections.text.virtual_addr
    } else {
        bts_addr_opt
            .or_else(|| port.lookup_symbol(handle, PLUGIN_INIT_SYMBOL_V2).ok())
            .or_else(|| port.lookup_symbol(handle, PLUGIN_INIT_SYMBOL_LEGACY).ok())
            .unwrap_or(0)
    };
    let probe_addr = usize::try_from(probe_u64).unwrap_or(0);
    if probe_addr != 0 {
        let (slide, _) = crate::frametable::query_host_image_slide_for_addr(probe_addr);
        backtrace::global_host_dwarf_port().register_image_path(path.to_path_buf(), slide);
        let _ = backtrace::ingest_dwarf_debug_lines_from_port(backtrace::global_host_dwarf_port());
    }
}

impl<'a> RegisteredPluginSections<'a> {
    /// Returns the active [`DynlibHandle`].
    ///
    /// # Returns
    /// Active [`DynlibHandle`].
    #[must_use]
    pub const fn handle(&self) -> DynlibHandle {
        self.handle
    }

    /// Executes the plugin's top-level initializer against [`global_dynlink_registry`], advancing to [`InitializedPlugin`].
    ///
    /// # Returns
    /// Stage 4 [`InitializedPlugin`] with exported units committed on success.
    ///
    /// # Errors
    /// Returns [`OlangError::DynlinkError`] (`LibraryModuleInitializersFailed`) if the initializer raises an OCaml exception.
    pub fn run_initializers(self) -> OlangResult<InitializedPlugin<'a>> {
        self.run_initializers_with_registry(global_dynlink_registry())
    }

    /// Executes the plugin's top-level initializer and commits public units into `registry`.
    ///
    /// # Arguments
    /// * `registry` - Target [`DynlinkRegistry`].
    ///
    /// # Returns
    /// Stage 4 [`InitializedPlugin`].
    ///
    /// # Errors
    /// Returns [`OlangError::DynlinkError`] (`LibraryModuleInitializersFailed`) if an uncaught OCaml exception escapes.
    pub fn run_initializers_with_registry(
        self,
        registry: &DynlinkRegistry,
    ) -> OlangResult<InitializedPlugin<'a>> {
        let desc_init = match &self.payload {
            VerifiedPluginPayload::Descriptor(d) => d.initializer_addr.filter(|&a| a != 0),
            VerifiedPluginPayload::LegacyUnverified => None,
        };
        let init_addr_opt = desc_init
            .or_else(|| {
                self.port
                    .lookup_symbol(self.handle, PLUGIN_INIT_SYMBOL_V2)
                    .ok()
            })
            .or_else(|| {
                self.port
                    .lookup_symbol(self.handle, PLUGIN_INIT_SYMBOL_LEGACY)
                    .ok()
            });
        let init_u = init_addr_opt
            .and_then(|a| usize::try_from(a).ok())
            .unwrap_or(0);
        if init_u != 0 {
            let sym_ptr = ptr::with_exposed_provenance_mut::<c_void>(init_u);
            let caught = catch_caml_exception(|| {
                // SAFETY: `sym_ptr` was resolved from the verified plugin initializer symbol.
                unsafe { super::invoke_dynlink_init_sym(sym_ptr) };
                RuntimeValue::UNIT
            });
            if let crate::arch::ArchCatchOutcome::Raised(exn_raw) = caught {
                let summary = format_caught_exn_summary(RuntimeValue::from_raw(exn_raw));
                return Err(OlangError::DynlinkError {
                    plugin_path: self.path,
                    kind: DynlinkErrorKind::LibraryModuleInitializersFailed(summary),
                });
            }
        }
        let loaded_units = match &self.payload {
            VerifiedPluginPayload::Descriptor(desc) => {
                if self.visibility == DynlibSymbolVisibility::GlobalPublic {
                    registry.commit_public_units(&desc.exported_units);
                }
                desc.exported_units.iter().map(|(u, _)| u.clone()).collect()
            }
            VerifiedPluginPayload::LegacyUnverified => Vec::new(),
        };
        Ok(PluginLoader {
            port: self.port,
            path: self.path,
            visibility: self.visibility,
            handle: self.handle,
            sections: self.sections,
            payload: self.payload,
            loaded_units,
            _state: PhantomData,
        })
    }
}

impl InitializedPlugin<'_> {
    /// Returns the active [`DynlibHandle`] of the initialized plugin.
    ///
    /// # Returns
    /// Active [`DynlibHandle`].
    #[must_use]
    pub const fn handle(&self) -> DynlibHandle {
        self.handle
    }

    /// Returns the ordered list of compilation unit names exported by this plugin (`&[]` for legacy).
    ///
    /// # Returns
    /// Slice of exported OCaml unit names.
    #[must_use]
    pub fn loaded_units(&self) -> &[String] {
        &self.loaded_units
    }

    /// Allocates an OCaml `string list` of [`Self::loaded_units`] (`Val_int(0)` when empty).
    ///
    /// # Returns
    /// Raw signed `i64` `RuntimeValue` word representing `string list`.
    #[must_use]
    pub fn to_ocaml_unit_list_bits(&self) -> i64 {
        encode_string_list_bits(&self.loaded_units)
    }
}

/// Formats a caught OCaml exception bucket `exn_rv` into a diagnostic string.
///
/// # Arguments
/// * `exn_rv` - Caught OCaml exception [`RuntimeValue`].
///
/// # Returns
/// Human-readable exception summary (e.g. `"Failure(\"boom\")"`).
#[must_use]
pub fn format_caught_exn_summary(exn_rv: RuntimeValue) -> String {
    // SAFETY: `read_header` returns `Err` for immediates without dereferencing.
    let Ok(hdr) = (unsafe { exn_rv.read_header() }) else {
        return String::from("<immediate-exn>");
    };
    let ctor_rv = if hdr.tag == BlockTag::Object {
        exn_rv
    } else {
        // SAFETY: Applied exception packet stores constructor in field `0`.
        unsafe { exn_rv.read_field(0) }.unwrap_or(RuntimeValue::UNIT)
    };
    // SAFETY: Reading constructor name `String_tag` from field `0` of extensible constructor block.
    let ctor_name = unsafe { ctor_rv.read_field(0) }
        .ok()
        .and_then(|s| unsafe { s.string_bytes() }.ok())
        .map_or_else(
            || String::from("Exn"),
            |b| String::from_utf8_lossy(b).into_owned(),
        );
    if hdr.tag != BlockTag::Object && hdr.wosize_words >= 2 {
        // SAFETY: `hdr.wosize_words >= 2` guarantees field `1` is in bounds.
        let arg_rv = unsafe { exn_rv.read_field(1) }.unwrap_or(RuntimeValue::UNIT);
        if let Ok(arg_bytes) = unsafe { arg_rv.string_bytes() } {
            return format!("{ctor_name}({:?})", String::from_utf8_lossy(arg_bytes));
        }
    }
    ctor_name
}

/// Allocates an OCaml `string list` from `items` (`Val_int(0)` for `&[]`).
///
/// # Arguments
/// * `items` - Slice of UTF-8 strings.
///
/// # Returns
/// Raw signed `i64` `RuntimeValue` bits.
#[must_use]
pub fn encode_string_list_bits(items: &[String]) -> i64 {
    let words: Vec<u64> = items
        .iter()
        .map(|s| alloc_str_rv(s.as_bytes()).raw())
        .collect();
    build_ocaml_list(&words).raw().cast_signed()
}

/// Decodes an OCaml `string list` [`RuntimeValue`] into `Vec<String>`.
///
/// # Arguments
/// * `list_rv` - Head [`RuntimeValue`] of the OCaml `string list`.
///
/// # Returns
/// Ordered `Vec<String>`.
#[must_use]
pub fn decode_string_list_rv(mut list_rv: RuntimeValue) -> Vec<String> {
    let mut out = Vec::new();
    while list_rv.is_block() {
        // SAFETY: Cons cell `[hd_str, tl]`.
        let hd = or_raise_invalid_arg(unsafe { list_rv.read_field(0) });
        // SAFETY: `hd` is an OCaml `String_tag` block.
        let bytes = or_raise_invalid_arg(unsafe { hd.string_bytes() });
        out.push(String::from_utf8_lossy(bytes).into_owned());
        // SAFETY: Cons cell `[hd_str, tl]`.
        list_rv = or_raise_invalid_arg(unsafe { list_rv.read_field(1) });
    }
    out
}

/// Encodes [`DynlinkErrorKind`] into its exact OCaml 5.5 `Dynlink.error` variant [`RuntimeValue`].
///
/// Matches `stdlib/dynlink.ml` declaration order:
/// - Immediate `0`: `Unsafe_file`
/// - Block tag `0`: `Not_a_bytecode_file of string`
/// - Block tag `1`: `Inconsistent_import of string`
/// - Block tag `2`: `Unavailable_unit of string`
/// - Block tag `3`: `Linking_error of string * linking_error` (`Undefined_global of string` = tag `0`)
/// - Block tag `4`: `Corrupted_interface of string`
/// - Block tag `5`: `Cannot_open_dynamic_library of exn` (`Sys_error of string`)
/// - Block tag `6`: `Library's_module_initializers_failed of exn` (`Failure of string`)
/// - Block tag `7`: `Inconsistent_implementation of string`
/// - Block tag `8`: `Module_already_loaded of string`
/// - Block tag `9`: `Private_library_cannot_implement_interface of string`
///
/// # Arguments
/// * `kind` - Borrowed [`DynlinkErrorKind`].
///
/// # Returns
/// Heap or immediate [`RuntimeValue`] encoding `Dynlink.error`.
#[must_use]
pub fn encode_dynlink_error_ocaml_rv(kind: &DynlinkErrorKind) -> RuntimeValue {
    match kind {
        DynlinkErrorKind::UnsafeFile => RuntimeValue::from_i64_wrapping(0),
        DynlinkErrorKind::NotABytecodeFile(s) => {
            alloc_tuple_or_adt(0, &[alloc_str_rv(s.as_bytes()).raw()])
        }
        DynlinkErrorKind::InconsistentImport(u) => {
            alloc_tuple_or_adt(1, &[alloc_str_rv(u.as_bytes()).raw()])
        }
        DynlinkErrorKind::UnavailableUnit(u) => {
            alloc_tuple_or_adt(2, &[alloc_str_rv(u.as_bytes()).raw()])
        }
        DynlinkErrorKind::LinkingError { file, detail } => {
            let undef = alloc_tuple_or_adt(0, &[alloc_str_rv(detail.as_bytes()).raw()]);
            alloc_tuple_or_adt(3, &[alloc_str_rv(file.as_bytes()).raw(), undef.raw()])
        }
        DynlinkErrorKind::CorruptedInterface(s) => {
            alloc_tuple_or_adt(4, &[alloc_str_rv(s.as_bytes()).raw()])
        }
        DynlinkErrorKind::CannotOpenDynamicLibrary(msg) => {
            let exn = alloc_exn_packet_named("Sys_error", &[alloc_str_rv(msg.as_bytes()).raw()]);
            alloc_tuple_or_adt(5, &[exn.raw()])
        }
        DynlinkErrorKind::LibraryModuleInitializersFailed(msg) => {
            let exn = alloc_exn_packet_named("Failure", &[alloc_str_rv(msg.as_bytes()).raw()]);
            alloc_tuple_or_adt(6, &[exn.raw()])
        }
        DynlinkErrorKind::InconsistentImplementation(u) => {
            alloc_tuple_or_adt(7, &[alloc_str_rv(u.as_bytes()).raw()])
        }
        DynlinkErrorKind::ModuleAlreadyLoaded(u) => {
            alloc_tuple_or_adt(8, &[alloc_str_rv(u.as_bytes()).raw()])
        }
        DynlinkErrorKind::PrivateLibraryCannotImplementInterface(u) => {
            alloc_tuple_or_adt(9, &[alloc_str_rv(u.as_bytes()).raw()])
        }
    }
}

/// Formats [`DynlinkErrorKind`] into a structured variant tag string for `Failure` FFI fallback.
///
/// # Arguments
/// * `kind` - Borrowed [`DynlinkErrorKind`].
///
/// # Returns
/// Structured string preserving exact variant and unit name (or raw loader message for `CannotOpenDynamicLibrary`).
#[must_use]
pub fn format_dynlink_error_tag(kind: &DynlinkErrorKind) -> String {
    match kind {
        DynlinkErrorKind::CannotOpenDynamicLibrary(msg) => msg.clone(),
        DynlinkErrorKind::NotABytecodeFile(s) => format!("Dynlink_error:NotABytecodeFile({s})"),
        DynlinkErrorKind::InconsistentImport(u) => format!("Dynlink_error:InconsistentImport({u})"),
        DynlinkErrorKind::UnavailableUnit(u) => format!("Dynlink_error:UnavailableUnit({u})"),
        DynlinkErrorKind::UnsafeFile => String::from("Dynlink_error:UnsafeFile"),
        DynlinkErrorKind::LinkingError { file, detail } => {
            format!("Dynlink_error:LinkingError({file},{detail})")
        }
        DynlinkErrorKind::CorruptedInterface(s) => format!("Dynlink_error:CorruptedInterface({s})"),
        DynlinkErrorKind::LibraryModuleInitializersFailed(m) => {
            format!("Dynlink_error:LibraryModuleInitializersFailed({m})")
        }
        DynlinkErrorKind::InconsistentImplementation(u) => {
            format!("Dynlink_error:InconsistentImplementation({u})")
        }
        DynlinkErrorKind::ModuleAlreadyLoaded(u) => {
            format!("Dynlink_error:ModuleAlreadyLoaded({u})")
        }
        DynlinkErrorKind::PrivateLibraryCannotImplementInterface(u) => {
            format!("Dynlink_error:PrivateLibraryCannotImplementInterface({u})")
        }
    }
}

/// Raises [`DynlinkErrorKind`] across the OCaml FFI boundary via registered `"Dynlink_error"` or structured `Failure`.
///
/// # Arguments
/// * `kind` - [`DynlinkErrorKind`] to raise.
pub fn raise_dynlink_error(kind: &DynlinkErrorKind) -> ! {
    // SAFETY: Probing `caml_named_value` with static NUL-terminated `"Dynlink_error"`.
    let named_ptr = unsafe { caml_named_value(c"Dynlink_error".as_ptr()) };
    if !named_ptr.is_null() {
        let payload = encode_dynlink_error_ocaml_rv(kind);
        let pkt = alloc_exn_packet_named("Dynlink_error", &[payload.raw()]);
        // SAFETY: Raising structured `Dynlink.Error(err)` bucket across active OCaml exception frame.
        unsafe { raise_raw_bucket_noreturn(pkt.raw()) }
    }
    let msg = format_dynlink_error_tag(kind);
    raise_named_with_rust_str("Failure", &msg)
}

// ============================================================================
// Cross-platform OS `HostDynlibOps` (`dlopen` on Unix, `LoadLibraryW` on Windows)
// ============================================================================

/// Opens a native shared library on the host OS (`dlopen` on Unix).
///
/// # Arguments
/// * `path` - Filesystem path to the shared library.
/// * `visibility` - [`DynlibSymbolVisibility`].
///
/// # Returns
/// Non-zero `u64` handle on success.
///
/// # Errors
/// Returns `Err(String)` if `path` contains a NUL byte or `dlopen` returns `NULL`.
#[cfg(unix)]
fn host_raw_open(path: &Path, visibility: DynlibSymbolVisibility) -> Result<u64, String> {
    let path_str = path.to_string_lossy();
    let c_path = CString::new(path_str.as_bytes())
        .map_err(|_| String::from("Dynlink: plugin path contains NUL byte"))?;
    let scope = match visibility {
        DynlibSymbolVisibility::LocalPrivate => libc::RTLD_LOCAL,
        DynlibSymbolVisibility::GlobalPublic => libc::RTLD_GLOBAL,
    };
    // SAFETY: `c_path` is a valid NUL-terminated path passed to POSIX `dlopen`.
    let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | scope) };
    if handle.is_null() {
        // SAFETY: `dlerror()` returns `NULL` or a thread-local NUL-terminated diagnostic string.
        let err_ptr = unsafe { libc::dlerror() };
        // SAFETY: `super::super::c_str_bytes` handles `NULL` safely.
        let msg =
            String::from_utf8_lossy(unsafe { super::super::c_str_bytes(err_ptr) }).into_owned();
        return Err(msg);
    }
    Ok(u64::try_from(handle.expose_provenance()).unwrap_or(0))
}

/// Resolves `symbol` inside POSIX `dlopen` handle `raw_handle` via `libc::dlsym`.
///
/// # Arguments
/// * `raw_handle` - Non-zero handle returned by [`host_raw_open`].
/// * `symbol` - Unmangled symbol name.
///
/// # Returns
/// Non-zero symbol virtual address.
///
/// # Errors
/// Returns `Err(String)` if `symbol` contains NUL or is undefined in `raw_handle`.
#[cfg(unix)]
fn host_raw_symbol(raw_handle: u64, symbol: &str) -> Result<u64, String> {
    let c_sym = CString::new(symbol.as_bytes())
        .map_err(|_| String::from("symbol name contains NUL byte"))?;
    let h_ptr =
        ptr::with_exposed_provenance_mut::<c_void>(usize::try_from(raw_handle).unwrap_or(0));
    // SAFETY: `h_ptr` is an active `dlopen` handle managed by `HostDynamicLibraryAdapter`.
    let sym = unsafe { libc::dlsym(h_ptr, c_sym.as_ptr()) };
    if sym.is_null() {
        return Err(format!("undefined symbol '{symbol}'"));
    }
    Ok(u64::try_from(sym.expose_provenance()).unwrap_or(0))
}

/// Resolves the mapped `.text` [`LoadedSectionRange`] enclosing a non-zero plugin symbol address `probe_u`.
///
/// # Arguments
/// * `probe_u` - Non-zero runtime symbol address (`0` or unmapped addresses return an empty range).
///
/// # Returns
/// [`LoadedSectionRange`] covering the enclosing Mach-O / ELF `.text` segment when resolvable.
#[cfg(unix)]
#[must_use]
pub fn resolve_symbol_text_range(probe_u: usize) -> LoadedSectionRange {
    if probe_u != 0 {
        let (_, range_opt) = crate::frametable::query_host_image_slide_for_addr(probe_u);
        let (lo, hi) = range_opt.unwrap_or((0, 0));
        return LoadedSectionRange {
            virtual_addr: lo,
            byte_len: usize::try_from(hi.saturating_sub(lo)).unwrap_or(0),
        };
    }
    LoadedSectionRange {
        virtual_addr: 0,
        byte_len: 0,
    }
}

/// Queries loaded section bounds for POSIX `dlopen` handle `raw_handle`.
///
/// # Arguments
/// * `raw_handle` - Non-zero handle returned by [`host_raw_open`].
///
/// # Returns
/// [`PluginLoadedSections`] derived from the plugin's text segment when discoverable.
///
/// # Errors
/// Returns `Err(String)` if section inspection fails.
#[cfg(unix)]
fn host_raw_sections(raw_handle: u64) -> Result<PluginLoadedSections, String> {
    if raw_handle == 0 {
        return Err(String::from("Dynlink: null dynamic library handle"));
    }
    let probe_sym = host_raw_symbol(raw_handle, PLUGIN_DESCRIPTOR_SYMBOL)
        .or_else(|_| host_raw_symbol(raw_handle, PLUGIN_INIT_SYMBOL_V2))
        .or_else(|_| host_raw_symbol(raw_handle, PLUGIN_INIT_SYMBOL_LEGACY))
        .unwrap_or(0);
    let probe_u = usize::try_from(probe_sym).unwrap_or(0);
    Ok(PluginLoadedSections {
        text: resolve_symbol_text_range(probe_u),
        stackmaps: None,
        eh_frame: None,
    })
}

/// Translates a POSIX `dlclose` status word (`0` = success) into `Result<(), String>`.
///
/// # Arguments
/// * `rc` - Raw `libc::dlclose` status code.
///
/// # Returns
/// `Ok(())` when `rc == 0`.
///
/// # Errors
/// Returns `Err(String)` when `rc != 0`.
pub fn check_dlclose_status(rc: i32) -> Result<(), String> {
    if rc != 0 {
        Err(format!("dlclose failed with status {rc}"))
    } else {
        Ok(())
    }
}

/// Closes POSIX `dlopen` handle `raw_handle` via `libc::dlclose`.
///
/// # Arguments
/// * `raw_handle` - Non-zero handle returned by [`host_raw_open`].
///
/// # Returns
/// `Ok(())` on `dlclose == 0`.
///
/// # Errors
/// Returns `Err(String)` when `dlclose` reports a non-zero status.
#[cfg(unix)]
fn host_raw_close(raw_handle: u64) -> Result<(), String> {
    let h_ptr =
        ptr::with_exposed_provenance_mut::<c_void>(usize::try_from(raw_handle).unwrap_or(0));
    // SAFETY: `h_ptr` is an active `dlopen` handle removed from `HostDynamicLibraryAdapter::open_paths`.
    let rc = unsafe { libc::dlclose(h_ptr) };
    check_dlclose_status(rc)
}

/// Opens a native DLL on Windows via `LoadLibraryW`.
///
/// # Arguments
/// * `path` - Filesystem path to the `.dll` / `.cmxs` library.
/// * `_visibility` - [`DynlibSymbolVisibility`].
///
/// # Returns
/// Non-zero `u64` `HMODULE` handle.
///
/// # Errors
/// Returns `Err(String)` if `path` contains NUL or `LoadLibraryW` fails.
#[cfg(windows)]
fn host_raw_open(path: &Path, _visibility: DynlibSymbolVisibility) -> Result<u64, String> {
    use std::os::windows::ffi::OsStrExt as _;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        /// Win32 `LoadLibraryW` loader entrypoint.
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        /// Win32 `GetLastError` diagnostic code accessor.
        fn GetLastError() -> u32;
    }
    if path.as_os_str().to_string_lossy().contains('\0') {
        return Err(String::from("Dynlink: plugin path contains NUL byte"));
    }
    let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    wide.push(0);
    // SAFETY: `wide` is NUL-terminated UTF-16 passed to Win32 `LoadLibraryW`.
    let h = unsafe { LoadLibraryW(wide.as_ptr()) };
    if h.is_null() {
        // SAFETY: `GetLastError` reads thread-local Win32 error code.
        let code = unsafe { GetLastError() };
        return Err(format!("LoadLibraryW failed (Win32 error {code})"));
    }
    Ok(u64::try_from(h.expose_provenance()).unwrap_or(0))
}

/// Resolves `symbol` inside a Windows `HMODULE` via `GetProcAddress`.
///
/// # Arguments
/// * `raw_handle` - Active `HMODULE` word.
/// * `symbol` - Unmangled exported symbol name.
///
/// # Returns
/// Non-zero virtual address of `symbol`.
///
/// # Errors
/// Returns `Err(String)` if `symbol` contains NUL or is absent.
#[cfg(windows)]
fn host_raw_symbol(raw_handle: u64, symbol: &str) -> Result<u64, String> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        /// Win32 `GetProcAddress` symbol resolver.
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const i8) -> *mut c_void;
    }
    let c_sym = CString::new(symbol.as_bytes())
        .map_err(|_| String::from("symbol name contains NUL byte"))?;
    let h_ptr =
        ptr::with_exposed_provenance_mut::<c_void>(usize::try_from(raw_handle).unwrap_or(0));
    // SAFETY: `h_ptr` is an active `HMODULE` and `c_sym` is NUL-terminated ASCII.
    let proc_ptr = unsafe { GetProcAddress(h_ptr, c_sym.as_ptr().cast::<i8>()) };
    if proc_ptr.is_null() {
        return Err(format!("undefined symbol '{symbol}'"));
    }
    Ok(u64::try_from(proc_ptr.expose_provenance()).unwrap_or(0))
}

/// Queries loaded sections for a Windows `HMODULE`.
///
/// # Arguments
/// * `raw_handle` - Active `HMODULE` word.
///
/// # Returns
/// [`PluginLoadedSections`].
///
/// # Errors
/// Returns `Err(String)` if `raw_handle == 0`.
#[cfg(windows)]
fn host_raw_sections(raw_handle: u64) -> Result<PluginLoadedSections, String> {
    if raw_handle == 0 {
        Err(String::from("Dynlink: null plugin handle"))
    } else {
        Ok(EMPTY_LOADED_SECTIONS)
    }
}

/// Closes a Windows `HMODULE` via `FreeLibrary`.
///
/// # Arguments
/// * `raw_handle` - Active `HMODULE` word.
///
/// # Returns
/// `Ok(())` on `FreeLibrary != 0`.
///
/// # Errors
/// Returns `Err(String)` if `FreeLibrary` returns `0`.
#[cfg(windows)]
fn host_raw_close(raw_handle: u64) -> Result<(), String> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        /// Win32 `FreeLibrary` unloader.
        fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
    }
    let h_ptr =
        ptr::with_exposed_provenance_mut::<c_void>(usize::try_from(raw_handle).unwrap_or(0));
    // SAFETY: `h_ptr` is an active `HMODULE` removed from `HostDynamicLibraryAdapter::open_paths`.
    let ok = unsafe { FreeLibrary(h_ptr) };
    if ok == 0 {
        return Err(String::from("FreeLibrary failed"));
    }
    Ok(())
}

/// Fallback stub [`HostDynlibOps::raw_open`] on non-Unix, non-Windows targets (e.g. WebAssembly).
///
/// # Arguments
/// * `_path` - Requested library path.
/// * `_visibility` - [`DynlibSymbolVisibility`].
///
/// # Returns
/// Never succeeds on targets without an OS dynamic linker.
///
/// # Errors
/// Always returns `Err(String)`.
#[cfg(not(any(unix, windows)))]
fn host_raw_open(_path: &Path, _visibility: DynlibSymbolVisibility) -> Result<u64, String> {
    Err(String::from(
        "Dynlink: native dlopen unsupported on this target",
    ))
}

/// Fallback stub [`HostDynlibOps::raw_symbol`] on non-Unix, non-Windows targets.
///
/// # Arguments
/// * `_raw_handle` - Unused handle word.
/// * `symbol` - Requested symbol name.
///
/// # Returns
/// Never succeeds on targets without an OS dynamic linker.
///
/// # Errors
/// Always returns `Err(String)`.
#[cfg(not(any(unix, windows)))]
fn host_raw_symbol(_raw_handle: u64, symbol: &str) -> Result<u64, String> {
    Err(format!("undefined symbol '{symbol}'"))
}

/// Fallback stub [`HostDynlibOps::raw_sections`] on non-Unix, non-Windows targets.
///
/// # Arguments
/// * `raw_handle` - Handle word (`0` rejected).
///
/// # Returns
/// Empty [`PluginLoadedSections`].
///
/// # Errors
/// Returns `Err(String)` when `raw_handle == 0`.
#[cfg(not(any(unix, windows)))]
fn host_raw_sections(raw_handle: u64) -> Result<PluginLoadedSections, String> {
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    if raw_handle == 0 {
        Err(String::from("Dynlink: null plugin handle"))
    } else {
        Ok(EMPTY_LOADED_SECTIONS)
    }
}

/// Fallback stub [`HostDynlibOps::raw_close`] on non-Unix, non-Windows targets.
///
/// # Arguments
/// * `raw_handle` - Handle word (`0` rejected).
///
/// # Returns
/// `Ok(())` on non-zero handle.
///
/// # Errors
/// Returns `Err(String)` when `raw_handle == 0`.
#[cfg(not(any(unix, windows)))]
fn host_raw_close(raw_handle: u64) -> Result<(), String> {
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    if raw_handle == 0 {
        Err(String::from("Dynlink: null plugin handle"))
    } else {
        Ok(())
    }
}

/// Returns the platform [`HostDynlibOps`] dispatch table (`dlopen` on Unix, `LoadLibraryW` on Windows).
///
/// # Returns
/// [`HostDynlibOps`] wired to the host OS dynamic loader.
#[must_use]
pub fn host_dynamic_library_ops() -> HostDynlibOps {
    HostDynlibOps {
        raw_open: host_raw_open,
        raw_symbol: host_raw_symbol,
        raw_sections: host_raw_sections,
        raw_close: host_raw_close,
    }
}

/// Returns the process-wide [`HostDynamicLibraryAdapter`].
///
/// # Returns
/// Static [`HostDynamicLibraryAdapter`] backed by [`host_dynamic_library_ops`].
#[must_use]
pub fn global_host_dynlib_adapter() -> &'static HostDynamicLibraryAdapter {
    static ADAPTER: OnceLock<HostDynamicLibraryAdapter> = OnceLock::new();
    ADAPTER.get_or_init(|| HostDynamicLibraryAdapter::with_ops(host_dynamic_library_ops()))
}

/// Executes the full 4-stage typestate `Dynlink` pipeline over `port` and `registry`.
///
/// # Arguments
/// * `port` - [`DynamicLibraryPort`] (`global_host_dynlib_adapter()` or `InMemoryDynlinkDouble`).
/// * `registry` - [`DynlinkRegistry`] manifest.
/// * `path` - Target plugin path.
/// * `visibility` - [`DynlibSymbolVisibility`].
///
/// # Returns
/// Stage 4 [`InitializedPlugin`] on verification and initialization success.
///
/// # Errors
/// Returns [`OlangError::DynlinkError`] if any stage fails.
pub fn load_verified_plugin<'a>(
    port: &'a dyn DynamicLibraryPort,
    registry: &DynlinkRegistry,
    path: &Path,
    visibility: DynlibSymbolVisibility,
) -> OlangResult<InitializedPlugin<'a>> {
    RawPluginPath::new(port, path, visibility)
        .open_and_verify_with_registry(registry)?
        .register_sections()
        .run_initializers_with_registry(registry)
}

/// Extracts [`DynlinkErrorKind`] from `err` (mapping unexpected errors into `CannotOpenDynamicLibrary`).
///
/// # Arguments
/// * `err` - Borrowed [`OlangError`].
///
/// # Returns
/// Extracted [`DynlinkErrorKind`].
#[must_use]
pub fn extract_dynlink_error_kind(err: &OlangError) -> DynlinkErrorKind {
    if let OlangError::DynlinkError { kind, .. } = err {
        kind.clone()
    } else {
        DynlinkErrorKind::CannotOpenDynamicLibrary(err.to_string())
    }
}

/// Dispatches `caml_dynlink_*` runtime primitives against `port` and `registry`.
///
/// # Arguments
/// * `prim` - Runtime primitive symbol name.
/// * `params` - Raw signed `i64` OCaml argument slice.
/// * `port` - [`DynamicLibraryPort`].
/// * `registry` - [`DynlinkRegistry`].
///
/// # Returns
/// `Some(result_bits)` when `prim` is a `Dynlink` primitive, or `None`.
pub fn dispatch_dynlink_prim_with_port(
    prim: &str,
    params: &[i64],
    port: &dyn DynamicLibraryPort,
    registry: &DynlinkRegistry,
) -> Option<i64> {
    match prim {
        "caml_dynlink_is_native" => Some(
            RuntimeValue::from_bool(!cfg!(target_family = "wasm"))
                .raw()
                .cast_signed(),
        ),
        "caml_dynlink_load_shared" => {
            let raw_bytes = ustr_vec(params, 0);
            if raw_bytes.contains(&0) {
                raise_dynlink_error(&DynlinkErrorKind::CannotOpenDynamicLibrary(String::from(
                    "Dynlink: plugin path contains NUL byte",
                )));
            }
            let path = PathBuf::from(String::from_utf8_lossy(&raw_bytes).into_owned());
            let vis = if urv(params, 1) == RuntimeValue::FALSE {
                DynlibSymbolVisibility::GlobalPublic
            } else {
                DynlibSymbolVisibility::LocalPrivate
            };
            let loaded = load_verified_plugin(port, registry, &path, vis)
                .unwrap_or_else(|err| raise_dynlink_error(&extract_dynlink_error_kind(&err)));
            Some(loaded.to_ocaml_unit_list_bits())
        }
        "caml_dynlink_get_main_units" => Some(encode_string_list_bits(&registry.main_units())),
        "caml_dynlink_public_dynamically_loaded_units" => {
            Some(encode_string_list_bits(&registry.public_loaded_units()))
        }
        _ => dispatch_dynlink_policy_prim(prim, params, registry),
    }
}

/// Dispatches `caml_dynlink_*` policy and unit-manifest mutation primitives against `registry`.
///
/// # Arguments
/// * `prim` - Runtime primitive symbol name.
/// * `params` - Raw signed `i64` OCaml argument slice.
/// * `registry` - Target [`DynlinkRegistry`].
///
/// # Returns
/// `Some(result_bits)` when matched, or `None`.
fn dispatch_dynlink_policy_prim(
    prim: &str,
    params: &[i64],
    registry: &DynlinkRegistry,
) -> Option<i64> {
    match prim {
        "caml_dynlink_allow_unsafe_modules" => {
            let allow = urv(params, 0) != RuntimeValue::FALSE;
            let mut pol = registry.policy();
            pol.safety_policy = DynlinkSafetyPolicy::from_bool_allow(allow);
            registry.set_policy(pol);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_dynlink_default_available_units" => {
            let mut pol = registry.policy();
            pol.allowed_units = DynlinkAllowedUnitsPolicy::DefaultAvailable;
            registry.set_policy(pol);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_dynlink_set_allowed_units" => {
            let units: BTreeSet<String> =
                decode_string_list_rv(urv(params, 0)).into_iter().collect();
            let mut pol = registry.policy();
            pol.allowed_units = DynlinkAllowedUnitsPolicy::AllowOnly(units);
            registry.set_policy(pol);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_dynlink_prohibit_units" => {
            let units: BTreeSet<String> =
                decode_string_list_rv(urv(params, 0)).into_iter().collect();
            let mut pol = registry.policy();
            pol.allowed_units = DynlinkAllowedUnitsPolicy::Prohibit(units);
            registry.set_policy(pol);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        "caml_dynlink_register_main_unit" => {
            let unit_name = String::from_utf8_lossy(&ustr_vec(params, 0)).into_owned();
            let digest_raw = ustr_vec(params, 1);
            let sha = digest_raw.get(..32).map_or_else(
                || compute_interface_sha256_tag(&unit_name, &digest_raw),
                |exact32| {
                    let mut buf = [0_u8; 32];
                    buf.copy_from_slice(exact32);
                    buf
                },
            );
            registry.register_main_unit(&unit_name, sha);
            Some(RuntimeValue::UNIT.raw().cast_signed())
        }
        _ => None,
    }
}

/// Dispatches `caml_dynlink_*` runtime primitives on the running host using [`global_host_dynlib_adapter`]
/// and [`global_dynlink_registry`].
///
/// # Arguments
/// * `prim` - Runtime primitive symbol name.
/// * `params` - Raw signed `i64` OCaml argument slice.
///
/// # Returns
/// `Some(result_bits)` when `prim` is handled, or `None`.
#[must_use]
pub fn dispatch_dynlink_prim(prim: &str, params: &[i64]) -> Option<i64> {
    dispatch_dynlink_prim_with_port(
        prim,
        params,
        global_host_dynlib_adapter(),
        global_dynlink_registry(),
    )
}
