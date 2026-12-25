// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `DynlinkRegistry`, four-stage typestate `PluginLoader`, unit conflict checks, and `.eh_frame`/DWARF registration.

use crate::ffi::{
    CamlValue, backtrace, caml_register_global_root, catch_caml_exception, program_entry,
};
use crate::marshal::{
    MarshalCodeDigest, register_code_pointer, register_code_range, register_code_table,
};
use crate::value::RuntimeValue;
use core::marker::PhantomData;
use olang_error::{DynlinkErrorKind, OlangError, OlangResult};
use olang_ports::dynlib::{
    DynamicLibraryPort, DynlibHandle, DynlibSymbolVisibility, LoadedSectionRange,
    PluginLoadedSections,
};
use olang_types::typestates::{
    PluginDigestsVerifiedState, PluginInitializedState, PluginRawPathState,
    PluginSectionsRegisteredState,
};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::{Mutex, OnceLock};

use super::{
    BUILTIN_MAIN_UNITS, DynlinkPolicyConfig, DynlinkSafetyPolicy, LegacyUnverifiedPluginPolicy,
    PLUGIN_BACKTRACE_SITES_SYMBOL, PLUGIN_DESCRIPTOR_SYMBOL, PLUGIN_INIT_SYMBOL_LEGACY,
    PLUGIN_INIT_SYMBOL_V2, ParsedPluginDescriptorV2, PluginFfiSafety, compute_interface_sha256_tag,
    format_caught_exn_summary, read_plugin_descriptor_from_addr,
};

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
    pub(super) handle: DynlibHandle,
    /// Mapped `.text`, `.llvm_stackmaps`, and `.eh_frame` bounds discovered in Stage 2.
    pub(super) sections: PluginLoadedSections,
    /// Verified `OLANGDYN\x02` descriptor or legacy fallback mode.
    payload: VerifiedPluginPayload,
    /// Ordered exported compilation unit names populated on Stage 4 completion.
    pub(super) loaded_units: Vec<String>,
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
pub(super) const EMPTY_LOADED_SECTIONS: PluginLoadedSections = PluginLoadedSections {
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
                unsafe { crate::ffi::unix_ops::invoke_dynlink_init_sym(sym_ptr) };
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
