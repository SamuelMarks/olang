(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Sys] — process arguments, environment,
    64-bit target architecture constants (`word_size = 64`, `int_size = 63`), signals, and [opaque_identity]. *)

(** Command-line argument vector passed to the current process (`argv.(0)` is the program name). *)
val argv : string array

(** Resolved path of the running executable image. *)
val executable_name : string

(** [file_exists path] tests whether [path] exists in the filesystem.
    @param path Filesystem path to probe.
    @return [true] if [path] exists, [false] otherwise. *)
val file_exists : string -> bool

(** [is_directory path] tests whether [path] designates an existing directory.
    @param path Filesystem path to probe.
    @return [true] if [path] is a directory, [false] if a non-directory.
    @raise Sys_error if [path] does not exist or cannot be stat'd. *)
val is_directory : string -> bool

(** [is_regular_file path] tests whether [path] designates an existing regular file.
    @param path Filesystem path to probe.
    @return [true] if [path] is a regular file, [false] otherwise.
    @raise Sys_error if [path] does not exist or cannot be stat'd. *)
val is_regular_file : string -> bool

(** [remove path] unlinks file [path] from the filesystem.
    @param path File path to remove.
    @raise Sys_error if unlinking fails. *)
val remove : string -> unit

(** [rename old_path new_path] atomically renames [old_path] to [new_path].
    @param old_path Existing path.
    @param new_path Destination path.
    @raise Sys_error if renaming fails. *)
val rename : string -> string -> unit

(** [getenv name] looks up environment variable [name].
    @param name Environment variable key.
    @return Associated string value.
    @raise Not_found if [name] is unset. *)
val getenv : string -> string

(** [getenv_opt name] looks up environment variable [name] without raising.
    @param name Environment variable key.
    @return [Some val_str] if defined, or [None] if unset. *)
val getenv_opt : string -> string option

(** [command cmd] executes shell command [cmd] via the host command interpreter and returns its exit code.
    @param cmd Shell command string.
    @return Process exit status code. *)
val command : string -> int

(** [time ()] returns elapsed CPU user+system time in seconds since process start.
    @return CPU time in seconds. *)
val time : unit -> float

(** [chdir dir] changes the process working directory to [dir].
    @param dir Target directory path. *)
val chdir : string -> unit

(** [mkdir dir perm] creates directory [dir] with POSIX permission mask [perm].
    @param dir New directory path.
    @param perm Octal permission mask (e.g. `0o755`). *)
val mkdir : string -> int -> unit

(** [rmdir dir] removes empty directory [dir].
    @param dir Directory path to remove. *)
val rmdir : string -> unit

(** [getcwd ()] returns the current working directory path of the process.
    @return Absolute working directory string. *)
val getcwd : unit -> string

(** [readdir dir] returns unsorted entry names inside [dir] excluding `"."` and `".."`.
    @param dir Directory path to enumerate.
    @return Array of entry basenames. *)
val readdir : string -> string array

(** Reference set to [true] when running inside an interactive REPL session. *)
val interactive : bool ref

(** Operating-system family identifier (`"Unix"`, `"Win32"`, or `"Cygwin"`). *)
val os_type : string

(** Execution backend classification (`Native` for LLVM/MLIR compiled binaries). *)
type backend_type =
  | Native
  | Bytecode
  | Other of string

(** Active execution backend (`Native`). *)
val backend_type : backend_type

(** [true] iff [os_type = "Unix"]. *)
val unix : bool

(** [true] iff [os_type = "Win32"]. *)
val win32 : bool

(** [true] iff [os_type = "Cygwin"]. *)
val cygwin : bool

(** Machine word width in bits (`64` on 64-bit targets). *)
val word_size : int

(** Tagged OCaml [int] width in bits excluding tag bit (`63` on 64-bit targets). *)
val int_size : int

(** [true] on big-endian targets, [false] on little-endian targets (`x86_64`, `aarch64`). *)
val big_endian : bool

(** Maximum byte length of an OCaml [string] or [bytes] block (`((1 lsl 54) - 1) * 8 - 1`). *)
val max_string_length : int

(** Maximum element count of a uniform OCaml ['a array] (`(1 lsl 54) - 1`). *)
val max_array_length : int

(** Maximum element count of an unboxed [floatarray] (`(1 lsl 54) - 1`). *)
val max_floatarray_length : int

(** [runtime_variant ()] returns the runtime build variant suffix (`""`, `"d"`, or `"i"`). *)
val runtime_variant : unit -> string

(** [runtime_parameters ()] returns formatted `OCAMLRUNPARAM` settings active in [olang-rt]. *)
val runtime_parameters : unit -> string

(** Parameterized callback wrapper preserving parenthesized arrow syntax in `.ocmi` constructors. *)
type 'a fn_arg = 'a

(** Disposition installed for an OS signal number. *)
type signal_behavior =
  | Signal_default
  | Signal_ignore
  | Signal_handle of (int -> unit) fn_arg

(** [signal sig_num behavior] installs [behavior] for [sig_num] and returns the previous disposition.
    @param sig_num Virtual OCaml signal number (`sigint`, `sigterm`, etc.).
    @param behavior Replacement signal disposition.
    @return Previous [signal_behavior]. *)
val signal : int -> signal_behavior -> signal_behavior

(** [set_signal sig_num behavior] installs [behavior] for [sig_num] and discards the prior disposition.
    @param sig_num Virtual OCaml signal number.
    @param behavior Replacement signal disposition. *)
val set_signal : int -> signal_behavior -> unit

(** Virtual OCaml signal number for `SIGABRT` (`-1`). *)
val sigabrt : int
(** Virtual OCaml signal number for `SIGALRM` (`-2`). *)
val sigalrm : int
(** Virtual OCaml signal number for `SIGFPE` (`-3`). *)
val sigfpe : int
(** Virtual OCaml signal number for `SIGHUP` (`-4`). *)
val sighup : int
(** Virtual OCaml signal number for `SIGILL` (`-5`). *)
val sigill : int
(** Virtual OCaml signal number for `SIGINT` (`-6`). *)
val sigint : int
(** Virtual OCaml signal number for `SIGKILL` (`-7`). *)
val sigkill : int
(** Virtual OCaml signal number for `SIGPIPE` (`-8`). *)
val sigpipe : int
(** Virtual OCaml signal number for `SIGQUIT` (`-9`). *)
val sigquit : int
(** Virtual OCaml signal number for `SIGSEGV` (`-10`). *)
val sigsegv : int
(** Virtual OCaml signal number for `SIGTERM` (`-11`). *)
val sigterm : int
(** Virtual OCaml signal number for `SIGUSR1` (`-12`). *)
val sigusr1 : int
(** Virtual OCaml signal number for `SIGUSR2` (`-13`). *)
val sigusr2 : int
(** Virtual OCaml signal number for `SIGCHLD` (`-14`). *)
val sigchld : int
(** Virtual OCaml signal number for `SIGCONT` (`-15`). *)
val sigcont : int
(** Virtual OCaml signal number for `SIGSTOP` (`-16`). *)
val sigstop : int
(** Virtual OCaml signal number for `SIGTSTP` (`-17`). *)
val sigtstp : int
(** Virtual OCaml signal number for `SIGTTIN` (`-18`). *)
val sigttin : int
(** Virtual OCaml signal number for `SIGTTOU` (`-19`). *)
val sigttou : int
(** Virtual OCaml signal number for `SIGVTALRM` (`-20`). *)
val sigvtalrm : int
(** Virtual OCaml signal number for `SIGPROF` (`-21`). *)
val sigprof : int
(** Virtual OCaml signal number for `SIGBUS` (`-22`). *)
val sigbus : int
(** Virtual OCaml signal number for `SIGPOLL` (`-23`). *)
val sigpoll : int
(** Virtual OCaml signal number for `SIGSYS` (`-24`). *)
val sigsys : int
(** Virtual OCaml signal number for `SIGTRAP` (`-25`). *)
val sigtrap : int
(** Virtual OCaml signal number for `SIGURG` (`-26`). *)
val sigurg : int
(** Virtual OCaml signal number for `SIGXCPU` (`-27`). *)
val sigxcpu : int
(** Virtual OCaml signal number for `SIGXFSZ` (`-28`). *)
val sigxfsz : int

(** Raised on interactive `SIGINT` (`Ctrl+C`) when [catch_break true] is active. *)
exception Break

(** [catch_break on] converts `SIGINT` into [Break] when [on = true], or restores default termination.
    @param on Enable flag. *)
val catch_break : bool -> unit

(** Target OCaml language compatibility version (`"5.5.2"`). *)
val ocaml_version : string

(** [true] iff built from a pre-release development snapshot (`false` for `"5.5.2"`). *)
val development_version : bool

(** Pre-release or metadata delimiter (`+` or `~`) inside [ocaml_release_info]. *)
type extra_prefix =
  | Plus
  | Tilde

(** Structured semantic version breakdown for OCaml 5.5.2. *)
type ocaml_release_info = {
  major : int;
  minor : int;
  patchlevel : int;
  extra : (extra_prefix * string) option;
}

(** Structured release descriptor `{ major = 5; minor = 5; patchlevel = 2; extra = None }`. *)
val ocaml_release : ocaml_release_info

(** [enable_runtime_warnings en] enables or silences runtime deprecation/GC warnings. *)
val enable_runtime_warnings : bool -> unit

(** [runtime_warnings_enabled ()] reports whether runtime warnings are currently enabled. *)
val runtime_warnings_enabled : unit -> bool

(** [opaque_identity x] returns [x] unchanged while preventing compiler constant-propagation,
    dead-code elimination, or liveness shortening across the call site.
    @param x Value to shield from static optimization.
    @return Physically identical value [x]. *)
external opaque_identity : 'a -> 'a = "%opaque"
