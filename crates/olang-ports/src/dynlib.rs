// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Cross-platform dynamic plugin loader port for `Dynlink.loadfile` and `.cmxs` shared objects.
//!
//! Provides `DynamicLibraryPort`, injectable `HostDynamicLibraryAdapter` covering POSIX
//! `dlopen`/`dlsym`/`dlclose` and Windows `LoadLibraryW`/`GetProcAddress`/`FreeLibrary` dispatch,
//! and deterministic `InMemoryDynlinkDouble` exposing `.llvm_stackmaps`, `.eh_frame`, and text ranges.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use olang_error::{DynlinkErrorKind, OlangError, OlangResult};
use olang_types::RawDynlibHandle;

/// Opaque handle representing a loaded native shared plugin (`.cmxs`, `.so`, `.dylib`, or `.dll`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DynlibHandle(u64);

impl DynlibHandle {
    /// Wraps a non-zero 64-bit dynamic-library handle.
    ///
    /// # Arguments
    /// * `raw` - Raw OS or virtual library identifier.
    ///
    /// # Returns
    /// [`DynlibHandle`] wrapper.
    #[must_use]
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// Returns the underlying 64-bit handle word.
    ///
    /// # Returns
    /// Numeric `u64` handle.
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Symbol binding visibility policy replacing raw boolean `is_private` flags (`loadfile` vs `loadfile_private`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DynlibSymbolVisibility {
    /// Private symbol namespace (`RTLD_LOCAL` / isolated private load via `Dynlink.loadfile_private`).
    LocalPrivate,
    /// Public global symbol namespace (`RTLD_GLOBAL` via `Dynlink.loadfile`).
    GlobalPublic,
}

/// Virtual address range `[virtual_addr, virtual_addr + byte_len)` of a mapped plugin section.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadedSectionRange {
    /// Starting runtime virtual address (including PIE/DLL ASLR slide).
    pub virtual_addr: u64,
    /// Section size in bytes.
    pub byte_len: usize,
}

/// Runtime section bounds discovered inside a loaded `.cmxs` shared plugin for GC and unwinding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PluginLoadedSections {
    /// Executable code segment bounds (`.text` / `__TEXT,__text`).
    pub text: LoadedSectionRange,
    /// Optional LLVM statepoint stackmap section (`.llvm_stackmaps` / `__llvm_stackmaps`).
    pub stackmaps: Option<LoadedSectionRange>,
    /// Optional DWARF / PE unwind frame table (`.eh_frame` / `__unwind_info` / `.pdata`).
    pub eh_frame: Option<LoadedSectionRange>,
}

/// Hexagonal port abstracting dynamic library loading, symbol lookup, and GC/unwind section discovery.
pub trait DynamicLibraryPort: Send + Sync {
    /// Opens the shared library at `path` under `visibility`.
    ///
    /// # Arguments
    /// * `path` - Filesystem path to the `.cmxs` / shared object.
    /// * `visibility` - [`DynlibSymbolVisibility`] (`LocalPrivate` vs `GlobalPublic`).
    ///
    /// # Returns
    /// Non-zero [`DynlibHandle`] for symbol and section queries.
    ///
    /// # Errors
    /// Returns [`OlangError::DynlinkError`] (`CannotOpenDynamicLibrary`) if loading fails.
    fn open_library(
        &self,
        path: &Path,
        visibility: DynlibSymbolVisibility,
    ) -> OlangResult<DynlibHandle>;

    /// Resolves exported symbol `symbol` inside `handle` to its runtime virtual address.
    ///
    /// # Arguments
    /// * `handle` - Active [`DynlibHandle`] returned by [`Self::open_library`].
    /// * `symbol` - Unmangled C symbol name (without platform leading `_`).
    ///
    /// # Returns
    /// Non-zero virtual address (`u64`) of `symbol`.
    ///
    /// # Errors
    /// Returns [`OlangError::DynlinkError`] (`LinkingError`) if `handle` is closed or `symbol` is absent.
    fn lookup_symbol(&self, handle: DynlibHandle, symbol: &str) -> OlangResult<u64>;

    /// Queries the loaded `.text`, `.llvm_stackmaps`, and `.eh_frame`/`.pdata` section bounds for `handle`.
    ///
    /// # Arguments
    /// * `handle` - Active [`DynlibHandle`].
    ///
    /// # Returns
    /// [`PluginLoadedSections`] describing the mapped plugin image.
    ///
    /// # Errors
    /// Returns [`OlangError::DynlinkError`] if `handle` is invalid or closed.
    fn loaded_sections(&self, handle: DynlibHandle) -> OlangResult<PluginLoadedSections>;

    /// Unloads `handle` (`dlclose` / `FreeLibrary`).
    ///
    /// # Arguments
    /// * `handle` - Active [`DynlibHandle`] to close.
    ///
    /// # Errors
    /// Returns [`OlangError::DynlinkError`] if `handle` is invalid, already closed, or unload fails.
    fn close_library(&self, handle: DynlibHandle) -> OlangResult<()>;
}

/// Injectable OS dynamic-loader dispatch table keeping [`HostDynamicLibraryAdapter`] 100% testable across all hosts.
#[derive(Clone, Copy, Debug)]
pub struct HostDynlibOps {
    /// Opens `(path, visibility)`, returning `Ok(RawDynlibHandle)` or `Err(OlangError)`.
    pub raw_open:
        fn(path: &Path, visibility: DynlibSymbolVisibility) -> OlangResult<RawDynlibHandle>,
    /// Resolves `(raw_handle, symbol)`, returning `Ok(non_zero_addr)` or `Err(OlangError)`.
    pub raw_symbol: fn(raw_handle: RawDynlibHandle, symbol: &str) -> OlangResult<u64>,
    /// Queries loaded sections for `raw_handle`.
    pub raw_sections: fn(raw_handle: RawDynlibHandle) -> OlangResult<PluginLoadedSections>,
    /// Closes `raw_handle`, returning `Ok(())` or `Err(OlangError)`.
    pub raw_close: fn(raw_handle: RawDynlibHandle) -> OlangResult<()>,
}

/// Extracts a concise OS loader diagnostic message from an [`OlangError`].
///
/// # Arguments
/// * `err` - Error returned by a [`HostDynlibOps`] function pointer.
///
/// # Returns
/// Inner loader reason string for [`OlangError::DynamicLibraryOp`], or formatted error text otherwise.
fn extract_loader_reason(err: OlangError) -> String {
    if let OlangError::DynamicLibraryOp { reason, .. } = err {
        reason
    } else {
        err.to_string()
    }
}

/// Host dynamic-library adapter bridging [`DynamicLibraryPort`] to [`HostDynlibOps`].
#[derive(Debug)]
pub struct HostDynamicLibraryAdapter {
    /// Low-level OS loader function pointers.
    ops: HostDynlibOps,
    /// Active `handle -> path` map used for diagnostic error reporting and double-close detection.
    open_paths: Mutex<BTreeMap<DynlibHandle, PathBuf>>,
}

impl HostDynamicLibraryAdapter {
    /// Constructs a [`HostDynamicLibraryAdapter`] with explicit [`HostDynlibOps`].
    ///
    /// # Arguments
    /// * `ops` - Injectable OS dynamic-loader function pointers.
    ///
    /// # Returns
    /// Configured [`HostDynamicLibraryAdapter`].
    #[must_use]
    pub const fn with_ops(ops: HostDynlibOps) -> Self {
        Self {
            ops,
            open_paths: Mutex::new(BTreeMap::new()),
        }
    }
}

/// Locks `map` recovering inner state even if poisoned.
///
/// # Arguments
/// * `map` - Mutex wrapping open library paths.
///
/// # Returns
/// Guard over the `BTreeMap`.
fn lock_open_paths(
    map: &Mutex<BTreeMap<DynlibHandle, PathBuf>>,
) -> std::sync::MutexGuard<'_, BTreeMap<DynlibHandle, PathBuf>> {
    map.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl DynamicLibraryPort for HostDynamicLibraryAdapter {
    fn open_library(
        &self,
        path: &Path,
        visibility: DynlibSymbolVisibility,
    ) -> OlangResult<DynlibHandle> {
        let raw =
            (self.ops.raw_open)(path, visibility).map_err(|err| OlangError::DynlinkError {
                plugin_path: path.to_path_buf(),
                kind: DynlinkErrorKind::CannotOpenDynamicLibrary(extract_loader_reason(err)),
            })?;
        if raw.is_null() {
            return Err(OlangError::DynlinkError {
                plugin_path: path.to_path_buf(),
                kind: DynlinkErrorKind::CannotOpenDynamicLibrary(String::from(
                    "OS loader returned null library handle",
                )),
            });
        }
        let handle = DynlibHandle::new(raw.raw());
        let _ = lock_open_paths(&self.open_paths).insert(handle, path.to_path_buf());
        Ok(handle)
    }

    fn lookup_symbol(&self, handle: DynlibHandle, symbol: &str) -> OlangResult<u64> {
        let plugin_path = lock_open_paths(&self.open_paths)
            .get(&handle)
            .cloned()
            .ok_or_else(|| closed_handle_err(handle))?;
        let raw_handle = RawDynlibHandle::new(handle.raw());
        let addr =
            (self.ops.raw_symbol)(raw_handle, symbol).map_err(|err| OlangError::DynlinkError {
                plugin_path: plugin_path.clone(),
                kind: DynlinkErrorKind::LinkingError {
                    file: plugin_path.display().to_string(),
                    detail: extract_loader_reason(err),
                },
            })?;
        if addr == 0 {
            return Err(OlangError::DynlinkError {
                plugin_path: plugin_path.clone(),
                kind: DynlinkErrorKind::LinkingError {
                    file: plugin_path.display().to_string(),
                    detail: format!("symbol '{symbol}' resolved to null address"),
                },
            });
        }
        Ok(addr)
    }

    fn loaded_sections(&self, handle: DynlibHandle) -> OlangResult<PluginLoadedSections> {
        let plugin_path = lock_open_paths(&self.open_paths)
            .get(&handle)
            .cloned()
            .ok_or_else(|| closed_handle_err(handle))?;
        let raw_handle = RawDynlibHandle::new(handle.raw());
        (self.ops.raw_sections)(raw_handle).map_err(|err| OlangError::DynlinkError {
            plugin_path: plugin_path.clone(),
            kind: DynlinkErrorKind::LinkingError {
                file: plugin_path.display().to_string(),
                detail: extract_loader_reason(err),
            },
        })
    }

    fn close_library(&self, handle: DynlibHandle) -> OlangResult<()> {
        let plugin_path = lock_open_paths(&self.open_paths)
            .remove(&handle)
            .ok_or_else(|| closed_handle_err(handle))?;
        let raw_handle = RawDynlibHandle::new(handle.raw());
        (self.ops.raw_close)(raw_handle).map_err(|err| OlangError::DynlinkError {
            plugin_path,
            kind: DynlinkErrorKind::CannotOpenDynamicLibrary(extract_loader_reason(err)),
        })
    }
}

/// Builds a standardized [`OlangError::DynlinkError`] when querying an unknown or closed [`DynlibHandle`].
///
/// # Arguments
/// * `handle` - Invalid or already-closed [`DynlibHandle`].
///
/// # Returns
/// [`OlangError::DynlinkError`].
fn closed_handle_err(handle: DynlibHandle) -> OlangError {
    OlangError::DynlinkError {
        plugin_path: PathBuf::from(format!("<closed-handle-{}>", handle.raw())),
        kind: DynlinkErrorKind::CannotOpenDynamicLibrary(format!(
            "invalid or already-closed DynlibHandle({})",
            handle.raw()
        )),
    }
}

/// Registered virtual plugin image inside [`InMemoryDynlinkDouble`].
#[derive(Clone, Debug)]
pub struct VirtualDynlibImage {
    /// Exported `symbol_name -> virtual_address` table.
    pub symbols: BTreeMap<String, u64>,
    /// Mapped code, stackmap, and unwind section bounds.
    pub sections: PluginLoadedSections,
}

/// Internal state of [`InMemoryDynlinkDouble`].
#[derive(Debug, Default)]
struct InMemoryDynlinkState {
    /// Monotonic handle allocator.
    next_handle: u64,
    /// Registered plugin images keyed by filesystem path.
    catalog: BTreeMap<PathBuf, VirtualDynlibImage>,
    /// Active open handles `(path, visibility, image)`.
    active: BTreeMap<DynlibHandle, (PathBuf, DynlibSymbolVisibility, VirtualDynlibImage)>,
}

/// Deterministic in-memory [`DynamicLibraryPort`] test double for `.cmxs` plugin verification tests.
#[derive(Debug, Default)]
pub struct InMemoryDynlinkDouble {
    /// Mutex-protected virtual plugin catalog and open handle map.
    state: Mutex<InMemoryDynlinkState>,
}

impl InMemoryDynlinkDouble {
    /// Constructs an empty [`InMemoryDynlinkDouble`].
    ///
    /// # Returns
    /// Fresh [`InMemoryDynlinkDouble`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a virtual `.cmxs` shared plugin image at `path`.
    ///
    /// # Arguments
    /// * `path` - Virtual plugin path.
    /// * `image` - [`VirtualDynlibImage`] containing symbols and section ranges.
    pub fn register_plugin(&self, path: impl Into<PathBuf>, image: VirtualDynlibImage) {
        let mut guard = self.lock_state();
        let _ = guard.catalog.insert(path.into(), image);
    }

    /// Queries the [`DynlibSymbolVisibility`] under which `handle` was opened, if currently active.
    ///
    /// # Arguments
    /// * `handle` - Active [`DynlibHandle`].
    ///
    /// # Returns
    /// `Some(visibility)` if open, or `None` if closed/unknown.
    #[must_use]
    pub fn visibility_of(&self, handle: DynlibHandle) -> Option<DynlibSymbolVisibility> {
        self.lock_state()
            .active
            .get(&handle)
            .map(|&(_, vis, _)| vis)
    }

    /// Returns the number of currently open dynamic libraries.
    ///
    /// # Returns
    /// Count of open handles.
    #[must_use]
    pub fn open_count(&self) -> usize {
        self.lock_state().active.len()
    }

    /// Acquires `self.state` recovering inner state if poisoned.
    ///
    /// # Returns
    /// Mutex guard over [`InMemoryDynlinkState`].
    fn lock_state(&self) -> std::sync::MutexGuard<'_, InMemoryDynlinkState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl DynamicLibraryPort for InMemoryDynlinkDouble {
    fn open_library(
        &self,
        path: &Path,
        visibility: DynlibSymbolVisibility,
    ) -> OlangResult<DynlibHandle> {
        let mut guard = self.lock_state();
        let image = guard
            .catalog
            .get(path)
            .cloned()
            .ok_or_else(|| OlangError::DynlinkError {
                plugin_path: path.to_path_buf(),
                kind: DynlinkErrorKind::CannotOpenDynamicLibrary(format!(
                    "plugin '{}' not found in catalog",
                    path.display()
                )),
            })?;
        guard.next_handle = guard.next_handle.saturating_add(1);
        let handle = DynlibHandle::new(guard.next_handle);
        let _ = guard
            .active
            .insert(handle, (path.to_path_buf(), visibility, image));
        drop(guard);
        Ok(handle)
    }

    fn lookup_symbol(&self, handle: DynlibHandle, symbol: &str) -> OlangResult<u64> {
        let guard = self.lock_state();
        let (path, sym_addr) = {
            let (path, _, image) = guard
                .active
                .get(&handle)
                .ok_or_else(|| closed_handle_err(handle))?;
            (path.clone(), image.symbols.get(symbol).copied())
        };
        drop(guard);
        sym_addr.ok_or_else(|| OlangError::DynlinkError {
            plugin_path: path.clone(),
            kind: DynlinkErrorKind::LinkingError {
                file: path.display().to_string(),
                detail: format!("undefined plugin symbol '{symbol}'"),
            },
        })
    }

    fn loaded_sections(&self, handle: DynlibHandle) -> OlangResult<PluginLoadedSections> {
        let guard = self.lock_state();
        let sections = guard
            .active
            .get(&handle)
            .map(|(_, _, image)| image.sections)
            .ok_or_else(|| closed_handle_err(handle))?;
        drop(guard);
        Ok(sections)
    }

    fn close_library(&self, handle: DynlibHandle) -> OlangResult<()> {
        let removed = self.lock_state().active.remove(&handle);
        let _ = removed.ok_or_else(|| closed_handle_err(handle))?;
        Ok(())
    }
}
