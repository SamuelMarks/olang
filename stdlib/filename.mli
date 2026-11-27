(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Filename] — portable path manipulation,
    atomic temporary files/directories, and OCaml 5.5.2 [OSEC-2026-24] hardened [quote_command]. *)

(** Re-exported channel open mode flags matching {!Stdlib.open_flag}. *)
type open_flag = Stdlib.open_flag =
  | Open_rdonly
  | Open_wronly
  | Open_append
  | Open_creat
  | Open_trunc
  | Open_excl
  | Open_binary
  | Open_text
  | Open_nonblock

(** Conventional name for the current directory (`"."`). *)
val current_dir_name : string

(** Conventional name for the parent directory (`".."`). *)
val parent_dir_name : string

(** Platform directory separator string (`"/"` on Unix, `""` on Windows). *)
val dir_sep : string

(** [concat dir file] joins [dir] and [file] with [dir_sep] unless [dir] already ends with a separator.
    @param dir Directory prefix path.
    @param file Trailing relative path component.
    @return Combined filesystem path. *)
val concat : string -> string -> string

(** [is_relative path] tests whether [path] is relative rather than rooted at `/` or a drive root.
    @param path Filesystem path to inspect.
    @return [true] if relative, [false] if absolute. *)
val is_relative : string -> bool

(** [is_implicit path] tests whether [path] is relative and lacks an explicit `./` or `../` prefix.
    @param path Filesystem path to inspect.
    @return [true] if implicit, [false] otherwise. *)
val is_implicit : string -> bool

(** [check_suffix name suff] tests whether [name] ends with [suff] (case-insensitively on Win32).
    @param name Filename or path.
    @param suff Candidate suffix.
    @return [true] if [name] ends with [suff]. *)
val check_suffix : string -> string -> bool

(** [chop_suffix name suff] removes trailing suffix [suff] from [name].
    @param name Filename ending with [suff].
    @param suff Suffix to strip.
    @return Prefix of [name] preceding [suff].
    @raise Invalid_argument if [not (check_suffix name suff)]. *)
val chop_suffix : string -> string -> string

(** [chop_suffix_opt ~suffix filename] strips [suffix] from [filename] if present, returning [None] otherwise.
    @param suffix Suffix to strip.
    @param filename Input filename.
    @return [Some stem] if [filename] ends with [suffix], or [None]. *)
val chop_suffix_opt : suffix:string -> string -> string option

(** [extension name] returns the shortest `.ext` suffix of [basename name] (`""` if none or leading dot only).
    @param name Input path or filename.
    @return Extension including its leading `'.'`, or `""`. *)
val extension : string -> string

(** [remove_extension name] strips [extension name] from [name] (returning [name] unchanged if none).
    @param name Input path or filename.
    @return Path without its final extension. *)
val remove_extension : string -> string

(** [chop_extension name] strips [extension name] from [name], raising if [extension name = ""].
    @param name Input path or filename.
    @return Path without its final extension.
    @raise Invalid_argument if [name] has no extension. *)
val chop_extension : string -> string

(** [basename path] extracts the final path component of [path] after directory separators.
    @param path Input path.
    @return Final filename component (or [current_dir_name] when empty). *)
val basename : string -> string

(** [dirname path] extracts the parent directory prefix of [path] before [basename path].
    @param path Input path.
    @return Directory component (or [current_dir_name] when no separator is present). *)
val dirname : string -> string

(** OS null sink device path (`"/dev/null"` on Unix, `"NUL"` on Win32). *)
val null : string

(** [temp_file ?temp_dir prefix suffix] atomically creates a uniquely named empty temporary file
    with mode `0o600` (`Open_creat | Open_excl`) and returns its path.
    @param temp_dir Directory in which to create the file (defaults to [get_temp_dir_name ()]).
    @param prefix Filename prefix.
    @param suffix Filename suffix.
    @return Path to the newly created temporary file. *)
val temp_file : ?temp_dir:string -> string -> string -> string

(** [open_temp_file ?mode ?perms ?temp_dir prefix suffix] atomically creates and opens a unique
    temporary file, returning [(path, oc)].
    @param mode Opening flags (defaults to `[Open_text]`).
    @param perms POSIX permissions (defaults to `0o600`).
    @param temp_dir Parent temporary directory.
    @param prefix Filename prefix.
    @param suffix Filename suffix.
    @return Pair of created file path and open [Stdlib.out_channel]. *)
val open_temp_file :
  ?mode:Stdlib.open_flag list ->
  ?perms:int ->
  ?temp_dir:string ->
  string ->
  string ->
  string * Stdlib.out_channel

(** [temp_dir ?temp_dir ?perms prefix suffix] atomically creates a uniquely named temporary
    directory (default permissions `0o700`) and returns its path.
    @param temp_dir Parent temporary directory.
    @param perms POSIX directory permissions (defaults to `0o700`).
    @param prefix Directory name prefix.
    @param suffix Directory name suffix.
    @return Path to the newly created temporary directory. *)
val temp_dir : ?temp_dir:string -> ?perms:int -> string -> string -> string

(** [get_temp_dir_name ()] returns the active default temporary directory (`TMPDIR` / `TEMP` / `"/tmp"`). *)
val get_temp_dir_name : unit -> string

(** [set_temp_dir_name dir] overrides the default temporary directory used by [temp_file]/[temp_dir]. *)
val set_temp_dir_name : string -> unit

(** [quote arg] quotes a single shell word safely for the host shell (`'...'` on POSIX,
    `CreateProcess`/`cmd.exe`-hardened quoting on Win32; rejects NUL bytes per [OSEC-2026-24]).
    @param arg Command argument string.
    @return Shell-quoted argument string.
    @raise Failure if [arg] contains an embedded NUL byte (or unsafe newline on Win32). *)
val quote : string -> string

(** [quote_command cmd ?stdin ?stdout ?stderr args] constructs a complete shell command string
    invoking [cmd] with [args] and optional stream redirections while enforcing OCaml 5.5.2
    [OSEC-2026-24] escaping of embedded quotes, trailing backslashes, NUL bytes, and shell
    metacharacters under both POSIX `/bin/sh` and Windows `CreateProcess`/`cmd.exe` rules.
    @param cmd Executable path or command name.
    @param stdin Optional input redirection file path.
    @param stdout Optional standard-output redirection file path.
    @param stderr Optional standard-error redirection file path (`2>&1` when equal to [stdout]).
    @param args Command-line arguments passed to [cmd].
    @return Hardened shell command line ready for [Sys.command].
    @raise Failure if [cmd], any redirection path, or any argument contains NUL bytes or
           unquotable Windows `cmd.exe` control/redirection characters (`OSEC-2026-24`). *)
val quote_command :
  string ->
  ?stdin:string ->
  ?stdout:string ->
  ?stderr:string ->
  string list ->
  string
