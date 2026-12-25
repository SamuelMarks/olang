// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Strongly typed representation of all 11 OCaml 5.5 `Dynlink.error` constructors.

use derive_more::Display;

/// Exhaustive strongly typed representation of all 11 OCaml 5.5 `Dynlink.error` constructors.
#[derive(Clone, Debug, PartialEq, Eq, Display)]
pub enum DynlinkErrorKind {
    /// `Dynlink.Not_a_bytecode_file`: target artifact lacks valid bytecode or `.cmxs` plugin magic.
    #[display("not a valid plugin file: {_0}")]
    NotABytecodeFile(String),
    /// `Dynlink.Inconsistent_import`: plugin imported an interface whose SHA-256 digest differs from the host program.
    #[display("inconsistent import of unit '{_0}'")]
    InconsistentImport(String),
    /// `Dynlink.Unavailable_unit`: plugin depends on a compilation unit not linked or prohibited in the host program.
    #[display("unavailable unit '{_0}'")]
    UnavailableUnit(String),
    /// `Dynlink.Unsafe_file`: plugin uses unsafe C FFI primitives while `Dynlink.allow_unsafe_modules false` is active.
    #[display("unsafe plugin file rejected by Dynlink policy")]
    UnsafeFile,
    /// `Dynlink.Linking_error`: dynamic symbol or relocation error while binding the plugin.
    #[display("linking error in '{file}': {detail}")]
    LinkingError {
        /// Plugin file path or archive member name.
        file: String,
        /// Unresolved symbol or relocation diagnostic.
        detail: String,
    },
    /// `Dynlink.Corrupted_interface`: plugin interface descriptor failed checksum or structural decoding.
    #[display("corrupted interface for '{_0}'")]
    CorruptedInterface(String),
    /// `Dynlink.Cannot_open_dynamic_library`: OS loader (`dlopen` / `LoadLibraryW`) failed to map the shared object.
    #[display("cannot open dynamic library: {_0}")]
    CannotOpenDynamicLibrary(String),
    /// `Dynlink.Library's_module_initializers_failed`: plugin top-level initializer raised an uncaught OCaml exception.
    #[display("plugin module initializers failed with: {_0}")]
    LibraryModuleInitializersFailed(String),
    /// `Dynlink.Inconsistent_implementation`: plugin implementation digest conflicted with an already-loaded unit.
    #[display("inconsistent implementation for unit '{_0}'")]
    InconsistentImplementation(String),
    /// `Dynlink.Module_already_loaded`: public plugin defines a unit already present in the host or prior public loads.
    #[display("module '{_0}' is already loaded")]
    ModuleAlreadyLoaded(String),
    /// `Dynlink.Private_library_cannot_implement_interface`: `loadfile_private` attempted to satisfy a pending host interface.
    #[display("private library cannot implement public interface '{_0}'")]
    PrivateLibraryCannotImplementInterface(String),
}
