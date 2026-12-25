// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Typestate-verified `OLANGDYN\x02` `Dynlink` plugin descriptor codec, SHA-256 verification, and policy types.

use olang_error::{DynlinkErrorKind, OlangError, OlangResult};
use olang_ports::dynlib::LoadedSectionRange;
use std::collections::BTreeSet;
use std::path::Path;
use std::ptr;

/// `DynlinkRegistry`, typestate `PluginLoader` verification stages, and `.eh_frame`/DWARF/stackmap registration.
mod loader_and_registry;
pub use loader_and_registry::{
    DynlinkRegistry, InitializedPlugin, PluginLoader, RawPluginPath, RegisteredPluginSections,
    VerifiedPluginHeader, current_dynlink_policy, global_dynlink_registry,
    record_plugin_eh_frame_range, register_main_program_unit, registered_plugin_eh_frame_ranges,
    set_dynlink_policy,
};
/// OCaml `Dynlink.Error` encoding, Unix/Windows/freestanding dynamic library adapters, and `caml_dynlink_*` dispatch.
mod host_adapter;
#[cfg(unix)]
pub use host_adapter::resolve_symbol_text_range;
pub use host_adapter::{
    check_dlclose_status, decode_string_list_rv, dispatch_dynlink_prim,
    dispatch_dynlink_prim_with_port, encode_dynlink_error_ocaml_rv, encode_string_list_bits,
    extract_dynlink_error_kind, format_caught_exn_summary, format_dynlink_error_tag,
    global_host_dynlib_adapter, host_dynamic_library_ops, load_verified_plugin,
    raise_dynlink_error,
};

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
pub(super) const BUILTIN_MAIN_UNITS: [&str; 48] = [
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
