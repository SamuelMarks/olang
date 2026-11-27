(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Sys] — [olang-rt] process/filesystem
    queries, 64-bit platform constants, signal handlers, and [%opaque] optimization barrier. *)

(** Execution backend classification. *)
type backend_type =
  | Native
  | Bytecode
  | Other of string

(** Disposition installed for an OS signal number. *)
type signal_behavior =
  | Signal_default
  | Signal_ignore
  | Signal_handle of (int -> unit)

(** Pre-release or metadata delimiter inside [ocaml_release_info]. *)
type extra_prefix =
  | Plus
  | Tilde

(** Optional release tag suffix paired with its delimiter. *)
type extra_info = extra_prefix * string

(** Structured semantic version breakdown for OCaml 5.5.2. *)
type ocaml_release_info = {
  major : int;
  minor : int;
  patchlevel : int;
  extra : extra_info option;
}

(** Queries `(executable_name, argv)` from [olang-rt] startup state. *)
external get_argv : unit -> string * string array = "caml_sys_get_argv"

(** Queries `(os_type, word_size, big_endian)` from [olang-rt]. *)
external get_config : unit -> string * int * bool = "caml_sys_get_config"

(** Tests whether [path] exists in the filesystem. *)
external file_exists : string -> bool = "caml_sys_file_exists"

(** Tests whether [path] is an existing directory. *)
external is_directory : string -> bool = "caml_sys_is_directory"

(** Tests whether [path] is an existing regular file. *)
external is_regular_file : string -> bool = "caml_sys_is_regular_file"

(** Unlinks file [path]. *)
external remove : string -> unit = "caml_sys_remove"

(** Atomically renames [old_path] to [new_path]. *)
external rename : string -> string -> unit = "caml_sys_rename"

(** Reads environment variable [name] or raises [Not_found]. *)
external getenv : string -> string = "caml_sys_getenv"

(** Reads environment variable [name] as [Some v] or [None]. *)
external getenv_opt : string -> string option = "caml_sys_unsafe_getenv_opt"

(** Executes shell command [cmd] and returns exit status. *)
external command : string -> int = "caml_sys_system_command"

(** Queries elapsed CPU user+system time in seconds. *)
external time : unit -> float = "caml_sys_time"

(** Changes current working directory to [dir]. *)
external chdir : string -> unit = "caml_sys_chdir"

(** Creates directory [dir] with permissions [perm]. *)
external mkdir : string -> int -> unit = "caml_sys_mkdir"

(** Removes empty directory [dir]. *)
external rmdir : string -> unit = "caml_sys_rmdir"

(** Queries the current working directory. *)
external getcwd : unit -> string = "caml_sys_getcwd"

(** Lists entry names inside directory [dir]. *)
external readdir : string -> string array = "caml_sys_read_directory"

(** Queries runtime variant string. *)
external runtime_variant : unit -> string = "caml_runtime_variant"

(** Queries formatted `OCAMLRUNPARAM` string. *)
external runtime_parameters : unit -> string = "caml_runtime_parameters"

(** Installs signal disposition for [sig_num] and returns previous disposition. *)
external signal : int -> signal_behavior -> signal_behavior = "caml_install_signal_handler"

(** Enables or disables runtime warnings in [olang-rt]. *)
external enable_runtime_warnings : bool -> unit = "caml_ml_enable_runtime_warnings"

(** Queries whether runtime warnings are enabled in [olang-rt]. *)
external runtime_warnings_enabled : unit -> bool = "caml_ml_runtime_warnings_enabled"

(** Optimization barrier returning its input unchanged. *)
external opaque_identity : 'a -> 'a = "%opaque"

(** Unpacks executable name and argument array at module initialization. *)
let executable_name, argv = get_argv ()

(** Unpacks OS type and endianness while pinning 64-bit word geometry (`64` / `63`). *)
let os_type, _rt_ws, big_endian = get_config ()

(** Active execution backend (`Native`). *)
let backend_type : backend_type = Native

(** Interactive REPL flag (`false` for compiled binaries). *)
let interactive : bool ref = ref false

(** [true] on POSIX Unix targets. *)
let unix : bool = os_type = "Unix"

(** [true] on native Win32 targets. *)
let win32 : bool = os_type = "Win32"

(** [true] on Cygwin targets. *)
let cygwin : bool = os_type = "Cygwin"

(** Machine word width in bits (`64`). *)
let word_size : int = 64

(** Tagged OCaml integer width in bits (`63`). *)
let int_size : int = 63

(** Maximum 54-bit header `wosize` (`(1 lsl 54) - 1`). *)
let max_wosize : int = (1 lsl 54) - 1

(** Maximum uniform array length (`max_wosize`). *)
let max_array_length : int = max_wosize

(** Maximum flat floatarray length (`max_wosize`). *)
let max_floatarray_length : int = max_wosize

(** Maximum byte length of a string/bytes payload (`max_wosize * 8 - 1`). *)
let max_string_length : int = (max_wosize * 8) - 1

(** [set_signal sig_num beh] installs [beh] and ignores the old disposition. *)
let set_signal (sig_num : int) (beh : signal_behavior) : unit =
  ignore (signal sig_num beh)

(** Virtual OCaml signal constants (`-1` .. `-28`). *)
let sigabrt : int = -1
let sigalrm : int = -2
let sigfpe : int = -3
let sighup : int = -4
let sigill : int = -5
let sigint : int = -6
let sigkill : int = -7
let sigpipe : int = -8
let sigquit : int = -9
let sigsegv : int = -10
let sigterm : int = -11
let sigusr1 : int = -12
let sigusr2 : int = -13
let sigchld : int = -14
let sigcont : int = -15
let sigstop : int = -16
let sigtstp : int = -17
let sigttin : int = -18
let sigttou : int = -19
let sigvtalrm : int = -20
let sigprof : int = -21
let sigbus : int = -22
let sigpoll : int = -23
let sigsys : int = -24
let sigtrap : int = -25
let sigurg : int = -26
let sigxcpu : int = -27
let sigxfsz : int = -28

(** Raised when `SIGINT` arrives while [catch_break true] is installed. *)
exception Break

(** [catch_break on] installs `Signal_handle (fun _ -> raise Break)` or `Signal_default` on [sigint]. *)
let catch_break (on : bool) : unit =
  if on then
    set_signal sigint (Signal_handle (fun _ -> raise Break))
  else
    set_signal sigint Signal_default

(** OCaml 5.5.2 compatibility version string. *)
let ocaml_version : string = "5.5.2"

(** Release flag (`false` for stable 5.5.2). *)
let development_version : bool = false

(** Structured OCaml 5.5.2 release record. *)
let ocaml_release : ocaml_release_info =
  { major = 5; minor = 5; patchlevel = 2; extra = None }
