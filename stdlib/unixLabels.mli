(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 companion system library module: [UnixLabels] — labeled-argument
    POSIX interface over {!Unix} including [termios], user/group/network databases, interval
    timers, typed socket options, process channels, and [OSEC-2026-22]-hardened [map_file]. *)

(** Re-exported POSIX error codes from {!Unix.error}. *)
type error = Unix.error =
  | E2BIG | EACCES | EAGAIN | EBADF | EBUSY | ECHILD | EDEADLK | EDOM | EEXIST
  | EFAULT | EFBIG | EINTR | EINVAL | EIO | EISDIR | EMFILE | EMLINK | ENAMETOOLONG
  | ENFILE | ENODEV | ENOENT | ENOEXEC | ENOLCK | ENOMEM | ENOSPC | ENOSYS | ENOTDIR
  | ENOTEMPTY | ENOTTY | ENXIO | EPERM | EPIPE | ERANGE | EROFS | ESPIPE | ESRCH
  | EXDEV | EWOULDBLOCK | EINPROGRESS | EALREADY | ENOTSOCK | EDESTADDRREQ | EMSGSIZE
  | EPROTOTYPE | ENOPROTOOPT | EPROTONOSUPPORT | ESOCKTNOSUPPORT | EOPNOTSUPP
  | EPFNOSUPPORT | EAFNOSUPPORT | EADDRINUSE | EADDRNOTAVAIL | ENETDOWN | ENETUNREACH
  | ENETRESET | ECONNABORTED | ECONNRESET | ENOBUFS | EISCONN | ENOTCONN | ESHUTDOWN
  | ETOOMANYREFS | ETIMEDOUT | ECONNREFUSED | EHOSTDOWN | EHOSTUNREACH | ELOOP
  | EOVERFLOW | EUNKNOWNERR of int

(** Re-exported {!Unix.Unix_error} exception. *)
exception Unix_error of error * string * string

(** [error_message err] returns a human-readable OS description of [err].
    @param err POSIX error variant to describe.
    @return Human-readable diagnostic message string. *)
val error_message : error -> string

(** [handle_unix_error fn x] evaluates [fn x], printing any uncaught {!Unix_error} to [stderr]
    and exiting with status [2].
    @param fn Function to evaluate.
    @param x Argument passed to [fn].
    @return Result of [fn x] when no {!Unix_error} occurs. *)
val handle_unix_error : ('a -> 'b) -> 'a -> 'b

(** [environment ()] returns a fresh array of ["KEY=VALUE"] bindings from the process environment.
    @return Newly copied array of environment bindings. *)
val environment : unit -> string array

(** [unsafe_environment ()] returns the process environment array without defensive copying.
    @return Process environment ["KEY=VALUE"] array. *)
val unsafe_environment : unit -> string array

(** [getenv name] looks up environment variable [name] or raises [Not_found].
    @param name Environment variable identifier.
    @return Value bound to [name]. *)
val getenv : string -> string

(** [putenv name value] sets [name=value] in the current process environment.
    @param name Non-empty variable name without ['='].
    @param value Value string assigned to [name]. *)
val putenv : string -> string -> unit

(** [unsetenv name] removes environment variable [name] from the current process environment.
    @param name Non-empty variable name without ['=']. *)
val unsetenv : string -> unit

(** Child process status re-exported from {!Unix.process_status}. *)
type process_status = Unix.process_status =
  | WEXITED of int
  | WSIGNALED of int
  | WSTOPPED of int

(** Wait flags re-exported from {!Unix.wait_flag}. *)
type wait_flag = Unix.wait_flag =
  | WNOHANG
  | WUNTRACED

(** [execv ~prog ~args] replaces the current process image with [prog] and [args].
    @param prog Path to the executable file.
    @param args Command-line argument vector.
    @return Never returns on success. *)
val execv : prog:string -> args:string array -> 'a

(** [execve ~prog ~args ~env] replaces the current process image with [prog], [args], and [env].
    @param prog Path to the executable file.
    @param args Command-line argument vector.
    @param env Environment ["KEY=VALUE"] bindings.
    @return Never returns on success. *)
val execve : prog:string -> args:string array -> env:string array -> 'a

(** [execvp ~prog ~args] searches [PATH] for [prog] and replaces the current process image.
    @param prog Executable name or path.
    @param args Command-line argument vector.
    @return Never returns on success. *)
val execvp : prog:string -> args:string array -> 'a

(** [execvpe ~prog ~args ~env] searches [PATH] for [prog] and replaces the process image with [env].
    @param prog Executable name or path.
    @param args Command-line argument vector.
    @param env Environment ["KEY=VALUE"] bindings.
    @return Never returns on success. *)
val execvpe : prog:string -> args:string array -> env:string array -> 'a

(** [fork ()] duplicates the single-domain calling process.
    @return [0] in child, child PID in parent. *)
val fork : unit -> int

(** [wait ()] waits for any child process to terminate.
    @return Pair [(pid, status)] of the reaped child. *)
val wait : unit -> int * process_status

(** [waitpid ~mode pid] waits for child process [pid] with [mode] flags.
    @param mode List of {!wait_flag} modifiers.
    @param pid Target child PID, [0], or [-1].
    @return Pair [(pid, status)]. *)
val waitpid : mode:wait_flag list -> int -> int * process_status

(** [system cmd] executes [cmd] through the host shell and returns its termination status.
    @param cmd Shell command string.
    @return Resulting {!process_status}. *)
val system : string -> process_status

(** [_exit code] terminates immediately with exit status [code].
    @param code Low-order exit status byte.
    @return Never returns. *)
val _exit : int -> 'a

(** [getpid ()] returns the calling process ID.
    @return Current process ID. *)
val getpid : unit -> int

(** [getppid ()] returns the parent process ID.
    @return Parent process ID. *)
val getppid : unit -> int

(** [nice inc] adjusts process scheduling priority by [inc].
    @param inc Priority delta added to the process nice value.
    @return Updated nice value. *)
val nice : int -> int

(** File descriptor type re-exported from {!Unix.file_descr}. *)
type file_descr = Unix.file_descr

(** Standard input descriptor ([0]). *)
val stdin : file_descr

(** Standard output descriptor ([1]). *)
val stdout : file_descr

(** Standard error descriptor ([2]). *)
val stderr : file_descr

(** Open flags re-exported from {!Unix.open_flag}. *)
type open_flag = Unix.open_flag =
  | O_RDONLY | O_WRONLY | O_RDWR | O_NONBLOCK | O_APPEND | O_CREAT | O_TRUNC | O_EXCL
  | O_NOCTTY | O_DSYNC | O_SYNC | O_RSYNC | O_SHARE_DELETE | O_CLOEXEC | O_KEEPEXEC

(** POSIX permission bitmask alias from {!Unix.file_perm}. *)
type file_perm = Unix.file_perm

(** [openfile path ~mode ~perm] opens or creates [path] with labeled [mode] and [perm].
    @param path Filesystem path to open.
    @param mode Access and creation flags.
    @param perm Octal creation permissions.
    @return Newly opened {!file_descr}. *)
val openfile : string -> mode:open_flag list -> perm:file_perm -> file_descr

(** [close fd] closes file descriptor [fd].
    @param fd Open file descriptor. *)
val close : file_descr -> unit

(** [fsync fd] flushes [fd] kernel buffers to stable storage.
    @param fd Open writable file descriptor. *)
val fsync : file_descr -> unit

(** [read fd ~buf ~pos ~len] reads up to [len] bytes into [buf] at [pos].
    @param fd Open readable file descriptor.
    @param buf Destination byte buffer.
    @param pos Starting byte offset in [buf].
    @param len Maximum byte count to read.
    @return Number of bytes read ([0] at EOF). *)
val read : file_descr -> buf:bytes -> pos:int -> len:int -> int

(** [write fd ~buf ~pos ~len] writes [len] bytes from [buf] at [pos], retrying partial writes.
    @param fd Open writable file descriptor.
    @param buf Source byte buffer.
    @param pos Starting byte offset in [buf].
    @param len Number of bytes to write.
    @return Total bytes written. *)
val write : file_descr -> buf:bytes -> pos:int -> len:int -> int

(** [single_write fd ~buf ~pos ~len] performs one un-retried OS write of [buf] slice.
    @param fd Open writable file descriptor.
    @param buf Source byte buffer.
    @param pos Starting byte offset in [buf].
    @param len Maximum bytes to write.
    @return Bytes written by the single OS call. *)
val single_write : file_descr -> buf:bytes -> pos:int -> len:int -> int

(** [write_substring fd ~buf ~pos ~len] writes [len] bytes from string [buf] at [pos].
    @param fd Open writable file descriptor.
    @param buf Source string.
    @param pos Starting byte offset in [buf].
    @param len Number of bytes to write.
    @return Total bytes written. *)
val write_substring : file_descr -> buf:string -> pos:int -> len:int -> int

(** [single_write_substring fd ~buf ~pos ~len] performs one OS write of string [buf] slice.
    @param fd Open writable file descriptor.
    @param buf Source string.
    @param pos Starting byte offset in [buf].
    @param len Maximum bytes to write.
    @return Bytes written by the single OS call. *)
val single_write_substring : file_descr -> buf:string -> pos:int -> len:int -> int

(** [in_channel_of_descr fd] wraps [fd] in a buffered [Stdlib.in_channel].
    @param fd Open readable descriptor.
    @return Buffered input channel. *)
val in_channel_of_descr : file_descr -> Stdlib.in_channel

(** [out_channel_of_descr fd] wraps [fd] in a buffered [Stdlib.out_channel].
    @param fd Open writable descriptor.
    @return Buffered output channel. *)
val out_channel_of_descr : file_descr -> Stdlib.out_channel

(** [descr_of_in_channel ic] extracts the underlying {!file_descr} from [ic].
    @param ic Buffered input channel.
    @return Backing {!file_descr}. *)
val descr_of_in_channel : Stdlib.in_channel -> file_descr

(** [descr_of_out_channel oc] extracts the underlying {!file_descr} from [oc].
    @param oc Buffered output channel.
    @return Backing {!file_descr}. *)
val descr_of_out_channel : Stdlib.out_channel -> file_descr

(** Seek origin re-exported from {!Unix.seek_command}. *)
type seek_command = Unix.seek_command =
  | SEEK_SET | SEEK_CUR | SEEK_END

(** [lseek fd ofs ~mode] seeks [fd] by [ofs] relative to [mode].
    @param fd Open seekable file descriptor.
    @param ofs Signed byte offset.
    @param mode Seek anchor ({!SEEK_SET}, {!SEEK_CUR}, or {!SEEK_END}).
    @return Resulting byte offset from start of file. *)
val lseek : file_descr -> int -> mode:seek_command -> int

(** [truncate path ~len] resizes [path] to [len] bytes.
    @param path File path to resize.
    @param len Target byte length. *)
val truncate : string -> len:int -> unit

(** [ftruncate fd ~len] resizes open file [fd] to [len] bytes.
    @param fd Open writable descriptor.
    @param len Target byte length. *)
val ftruncate : file_descr -> len:int -> unit

(** File kind re-exported from {!Unix.file_kind}. *)
type file_kind = Unix.file_kind =
  | S_REG | S_DIR | S_CHR | S_BLK | S_LNK | S_FIFO | S_SOCK

(** File metadata re-exported from {!Unix.stats}. *)
type stats = Unix.stats = {
  st_dev : int;
  st_ino : int;
  st_kind : file_kind;
  st_perm : file_perm;
  st_nlink : int;
  st_uid : int;
  st_gid : int;
  st_rdev : int;
  st_size : int;
  st_atime : float;
  st_mtime : float;
  st_ctime : float;
}

(** [stat path] queries metadata of [path], following symbolic links.
    @param path Target filesystem path.
    @return Populated {!stats} record. *)
val stat : string -> stats

(** [lstat path] queries metadata of [path] without following trailing symbolic links.
    @param path Target filesystem path.
    @return Populated {!stats} record. *)
val lstat : string -> stats

(** [fstat fd] queries metadata of open descriptor [fd].
    @param fd Open file descriptor.
    @return Populated {!stats} record. *)
val fstat : file_descr -> stats

(** [isatty fd] tests whether [fd] refers to a terminal device.
    @param fd Open file descriptor.
    @return [true] if [fd] is a TTY. *)
val isatty : file_descr -> bool

(** Labeled 64-bit file offset and size operations. *)
module rec LargeFile : sig
  (** [lseek fd ofs ~mode] repositions [fd] using a 64-bit offset [ofs].
      @param fd Open seekable file descriptor.
      @param ofs Signed 64-bit byte offset.
      @param mode Seek anchor ({!SEEK_SET}, {!SEEK_CUR}, or {!SEEK_END}).
      @return Resulting 64-bit byte offset. *)
  val lseek : file_descr -> int64 -> mode:seek_command -> int64

  (** [truncate path ~len] resizes [path] to 64-bit [len].
      @param path File path to resize.
      @param len Target 64-bit byte length. *)
  val truncate : string -> len:int64 -> unit

  (** [ftruncate fd ~len] resizes [fd] to 64-bit [len].
      @param fd Open writable descriptor.
      @param len Target 64-bit byte length. *)
  val ftruncate : file_descr -> len:int64 -> unit

  (** 64-bit metadata record re-exported from {!Unix.LargeFile.stats}. *)
  type stats = Unix.LargeFile.stats = {
    st_dev : int;
    st_ino : int;
    st_kind : file_kind;
    st_perm : file_perm;
    st_nlink : int;
    st_uid : int;
    st_gid : int;
    st_rdev : int;
    st_size : int64;
    st_atime : float;
    st_mtime : float;
    st_ctime : float;
  }

  (** [stat path] returns 64-bit metadata of [path].
      @param path Target filesystem path.
      @return Populated 64-bit {!stats} record. *)
  val stat : string -> stats

  (** [lstat path] returns 64-bit metadata of [path] without following symlinks.
      @param path Target filesystem path.
      @return Populated 64-bit {!stats} record. *)
  val lstat : string -> stats

  (** [fstat fd] returns 64-bit metadata of [fd].
      @param fd Open file descriptor.
      @return Populated 64-bit {!stats} record. *)
  val fstat : file_descr -> stats
end

(** [map_file fd ?pos ~kind ~layout ~shared ~dims] memory-maps [fd] into a [Bigarray.Genarray.t]
    enforcing OCaml 5.5.2 [OSEC-2026-22] checked dimension-product and byte-length overflow
    validation via {!Unix.map_file}.
    @param fd Open file descriptor to map.
    @param pos Starting byte offset inside [fd] (defaults to [0L]).
    @param kind Element scalar GADT kind.
    @param layout Memory layout ([Bigarray.c_layout] or [Bigarray.fortran_layout]).
    @param shared Whether mutations write back to the file ([MAP_SHARED]).
    @param dims Dimension extents (at most one [-1] auto-inferred extent).
    @return Memory-mapped [Bigarray.Genarray.t]. *)
val map_file :
  file_descr ->
  ?pos:int64 ->
  kind:('a, 'b) Bigarray.kind ->
  layout:'c Bigarray.layout ->
  shared:bool ->
  dims:int array ->
  ('a, 'b, 'c) Bigarray.Genarray.t

(** [unlink path] removes directory entry [path].
    @param path Path to unlink. *)
val unlink : string -> unit

(** [rename ~src ~dst] renames [src] to [dst].
    @param src Existing source path.
    @param dst Destination path. *)
val rename : src:string -> dst:string -> unit

(** [link ?follow ~src ~dst] creates hard link [dst] referring to [src].
    @param follow Optional flag controlling whether symlinks in [src] are dereferenced.
    @param src Existing target path.
    @param dst New hard-link path. *)
val link : ?follow:bool -> src:string -> dst:string -> unit

(** [symlink ?to_dir ~src ~dst] creates symbolic link [dst] pointing to [src].
    @param to_dir Optional Win32 hint indicating whether [src] is a directory.
    @param src Symbolic link target string.
    @param dst Path of the symbolic link to create. *)
val symlink : ?to_dir:bool -> src:string -> dst:string -> unit

(** [readlink path] reads the target stored inside symbolic link [path].
    @param path Symbolic link path.
    @return Raw target path string. *)
val readlink : string -> string

(** [realpath path] resolves all symlinks and relative segments of [path].
    @param path Input filesystem path.
    @return Canonicalized absolute path. *)
val realpath : string -> string

(** [has_symlink ()] reports whether symbolic links are supported on the host OS.
    @return [true] when symbolic links are available. *)
val has_symlink : unit -> bool

(** [chmod path ~perm] updates permissions of [path] to [perm].
    @param path Target filesystem path.
    @param perm New octal permission bitmask. *)
val chmod : string -> perm:file_perm -> unit

(** [fchmod fd ~perm] updates permissions of open descriptor [fd] to [perm].
    @param fd Open file descriptor.
    @param perm New octal permission bitmask. *)
val fchmod : file_descr -> perm:file_perm -> unit

(** [chown path ~uid ~gid] updates owner user ID [uid] and group ID [gid] of [path].
    @param path Target filesystem path.
    @param uid New numeric owner user ID.
    @param gid New numeric owner group ID. *)
val chown : string -> uid:int -> gid:int -> unit

(** [fchown fd ~uid ~gid] updates owner user ID [uid] and group ID [gid] of [fd].
    @param fd Open file descriptor.
    @param uid New numeric owner user ID.
    @param gid New numeric owner group ID. *)
val fchown : file_descr -> uid:int -> gid:int -> unit

(** [umask mask] updates the process file-creation mask and returns the previous mask.
    @param mask New octal mask bits to clear on created files.
    @return Previous octal umask. *)
val umask : int -> int

(** Access permissions re-exported from {!Unix.access_permission}. *)
type access_permission = Unix.access_permission =
  | R_OK | W_OK | X_OK | F_OK

(** [access path ~perm] checks access permissions [perm] on [path].
    @param path Target filesystem path.
    @param perm Requested {!access_permission} flags. *)
val access : string -> perm:access_permission list -> unit

(** [dup ?cloexec fd] duplicates [fd].
    @param cloexec Optional close-on-exec flag (defaults to [true]).
    @param fd Existing open file descriptor.
    @return Newly duplicated {!file_descr}. *)
val dup : ?cloexec:bool -> file_descr -> file_descr

(** [dup2 ?cloexec ~src ~dst] duplicates [src] onto descriptor [dst].
    @param cloexec Optional close-on-exec flag (defaults to [true]).
    @param src Source file descriptor.
    @param dst Destination file descriptor. *)
val dup2 : ?cloexec:bool -> src:file_descr -> dst:file_descr -> unit

(** [set_nonblock fd] enables [O_NONBLOCK] on [fd].
    @param fd Open file or socket descriptor. *)
val set_nonblock : file_descr -> unit

(** [clear_nonblock fd] clears [O_NONBLOCK] on [fd].
    @param fd Open file or socket descriptor. *)
val clear_nonblock : file_descr -> unit

(** [set_close_on_exec fd] enables [FD_CLOEXEC] on [fd].
    @param fd Open file descriptor. *)
val set_close_on_exec : file_descr -> unit

(** [clear_close_on_exec fd] clears [FD_CLOEXEC] on [fd].
    @param fd Open file descriptor. *)
val clear_close_on_exec : file_descr -> unit

(** [mkdir path ~perm] creates directory [path] with permissions [perm].
    @param path Directory path to create.
    @param perm Octal permission bitmask. *)
val mkdir : string -> perm:file_perm -> unit

(** [rmdir path] removes empty directory [path].
    @param path Empty directory path. *)
val rmdir : string -> unit

(** [chdir path] changes the current working directory to [path].
    @param path New working directory path. *)
val chdir : string -> unit

(** [getcwd ()] returns the current working directory path.
    @return Current working directory string. *)
val getcwd : unit -> string

(** [chroot path] changes the root directory of the calling process to [path].
    @param path New root directory path. *)
val chroot : string -> unit

(** Directory handle re-exported from {!Unix.dir_handle}. *)
type dir_handle = Unix.dir_handle

(** [opendir path] opens directory stream [path].
    @param path Directory path to enumerate.
    @return Open {!dir_handle}. *)
val opendir : string -> dir_handle

(** [readdir dh] reads the next entry from [dh] or raises [End_of_file].
    @param dh Open {!dir_handle}.
    @return Next entry filename. *)
val readdir : dir_handle -> string

(** [rewinddir dh] rewinds [dh] to the start of the directory.
    @param dh Open {!dir_handle}. *)
val rewinddir : dir_handle -> unit

(** [closedir dh] closes directory handle [dh].
    @param dh Open {!dir_handle} to close. *)
val closedir : dir_handle -> unit

(** [pipe ?cloexec ()] creates an anonymous unidirectional pipe [(read_fd, write_fd)].
    @param cloexec Optional close-on-exec flag (defaults to [true]).
    @return Pair [(read_fd, write_fd)]. *)
val pipe : ?cloexec:bool -> unit -> file_descr * file_descr

(** [mkfifo path ~perm] creates a named FIFO special file at [path].
    @param path Path of the FIFO node.
    @param perm Octal permission bitmask. *)
val mkfifo : string -> perm:file_perm -> unit

(** [create_process ~prog ~args ~stdin ~stdout ~stderr] spawns [prog] directly without a shell.
    @param prog Executable name or path.
    @param args Argument vector passed to [prog].
    @param stdin Descriptor duplicated onto child standard input.
    @param stdout Descriptor duplicated onto child standard output.
    @param stderr Descriptor duplicated onto child standard error.
    @return Child process ID. *)
val create_process :
  prog:string ->
  args:string array ->
  stdin:file_descr ->
  stdout:file_descr ->
  stderr:file_descr ->
  int

(** [create_process_env ~prog ~args ~env ~stdin ~stdout ~stderr] spawns [prog] with explicit [env].
    @param prog Executable name or path.
    @param args Argument vector passed to [prog].
    @param env Explicit ["KEY=VALUE"] environment bindings.
    @param stdin Descriptor duplicated onto child standard input.
    @param stdout Descriptor duplicated onto child standard output.
    @param stderr Descriptor duplicated onto child standard error.
    @return Child process ID. *)
val create_process_env :
  prog:string ->
  args:string array ->
  env:string array ->
  stdin:file_descr ->
  stdout:file_descr ->
  stderr:file_descr ->
  int

(** [open_process_in cmd] runs [cmd] under the host shell and reads its stdout.
    @param cmd Shell command line string.
    @return Input channel reading child stdout. *)
val open_process_in : string -> Stdlib.in_channel

(** [open_process_out cmd] runs [cmd] under the host shell and writes to its stdin.
    @param cmd Shell command line string.
    @return Output channel writing child stdin. *)
val open_process_out : string -> Stdlib.out_channel

(** [open_process cmd] runs [cmd] under the host shell with bidirectional pipes.
    @param cmd Shell command line string.
    @return Pair [(stdout_ic, stdin_oc)]. *)
val open_process : string -> Stdlib.in_channel * Stdlib.out_channel

(** [open_process_full cmd ~env] runs [cmd] under the host shell with [env] and 3 channels.
    @param cmd Shell command line string.
    @param env Explicit ["KEY=VALUE"] environment array.
    @return Triple [(stdout_ic, stdin_oc, stderr_ic)]. *)
val open_process_full :
  string -> env:string array -> Stdlib.in_channel * Stdlib.out_channel * Stdlib.in_channel

(** [open_process_args prog ~args] spawns [prog] directly with bidirectional pipes.
    @param prog Executable name or path.
    @param args Argument vector passed to [prog].
    @return Pair [(stdout_ic, stdin_oc)]. *)
val open_process_args :
  string -> args:string array -> Stdlib.in_channel * Stdlib.out_channel

(** [open_process_args_in prog ~args] spawns [prog] directly and reads its stdout.
    @param prog Executable name or path.
    @param args Argument vector passed to [prog].
    @return Input channel reading child stdout. *)
val open_process_args_in : string -> args:string array -> Stdlib.in_channel

(** [open_process_args_out prog ~args] spawns [prog] directly and writes to its stdin.
    @param prog Executable name or path.
    @param args Argument vector passed to [prog].
    @return Output channel writing child stdin. *)
val open_process_args_out : string -> args:string array -> Stdlib.out_channel

(** [open_process_args_full prog ~args ~env] spawns [prog] directly with [env] and 3 channels.
    @param prog Executable name or path.
    @param args Argument vector passed to [prog].
    @param env Explicit ["KEY=VALUE"] environment array.
    @return Triple [(stdout_ic, stdin_oc, stderr_ic)]. *)
val open_process_args_full :
  string ->
  args:string array ->
  env:string array ->
  Stdlib.in_channel * Stdlib.out_channel * Stdlib.in_channel

(** [process_in_pid ic] returns the child PID associated with [ic].
    @param ic Input channel from {!open_process_in} or {!open_process_args_in}.
    @return Child process ID. *)
val process_in_pid : Stdlib.in_channel -> int

(** [process_out_pid oc] returns the child PID associated with [oc].
    @param oc Output channel from {!open_process_out} or {!open_process_args_out}.
    @return Child process ID. *)
val process_out_pid : Stdlib.out_channel -> int

(** [process_pid (ic, oc)] returns the child PID associated with [(ic, oc)].
    @param channels Pair [(ic, oc)] from {!open_process} or {!open_process_args}.
    @return Child process ID. *)
val process_pid : Stdlib.in_channel * Stdlib.out_channel -> int

(** [process_full_pid (ic, oc, ec)] returns the child PID associated with [(ic, oc, ec)].
    @param channels Triple [(stdout_ic, stdin_oc, stderr_ic)] from [open_process*_full].
    @return Child process ID. *)
val process_full_pid :
  Stdlib.in_channel * Stdlib.out_channel * Stdlib.in_channel -> int

(** [close_process_in ic] closes [ic] and waits for the associated child process.
    @param ic Input channel from {!open_process_in} or {!open_process_args_in}.
    @return Termination {!process_status}. *)
val close_process_in : Stdlib.in_channel -> process_status

(** [close_process_out oc] flushes/closes [oc] and waits for the associated child process.
    @param oc Output channel from {!open_process_out} or {!open_process_args_out}.
    @return Termination {!process_status}. *)
val close_process_out : Stdlib.out_channel -> process_status

(** [close_process (ic, oc)] closes both channels and waits for the child process.
    @param channels Pair [(ic, oc)] from {!open_process} or {!open_process_args}.
    @return Termination {!process_status}. *)
val close_process : Stdlib.in_channel * Stdlib.out_channel -> process_status

(** [close_process_full (ic, oc, ec)] closes all three channels and waits for the child process.
    @param channels Triple [(stdout_ic, stdin_oc, stderr_ic)] from [open_process*_full].
    @return Termination {!process_status}. *)
val close_process_full :
  Stdlib.in_channel * Stdlib.out_channel * Stdlib.in_channel -> process_status

(** [select ~read ~write ~except ~timeout] polls descriptor readiness.
    @param read Descriptors monitored for read readiness.
    @param write Descriptors monitored for write readiness.
    @param except Descriptors monitored for exceptional conditions.
    @param timeout Maximum wait duration in seconds ([< 0.0] unbounded).
    @return Triple [(ready_reads, ready_writes, ready_excepts)]. *)
val select :
  read:file_descr list ->
  write:file_descr list ->
  except:file_descr list ->
  timeout:float ->
  file_descr list * file_descr list * file_descr list

(** Advisory lock commands re-exported from {!Unix.lock_command}. *)
type lock_command = Unix.lock_command =
  | F_ULOCK | F_LOCK | F_TLOCK | F_TEST | F_RLOCK | F_TRLOCK

(** [lockf fd ~mode ~len] applies advisory file lock [mode] over [len] bytes.
    @param fd Open file descriptor.
    @param mode Locking command.
    @param len Byte range length ([0] to EOF). *)
val lockf : file_descr -> mode:lock_command -> len:int -> unit

(** [kill ~pid ~signal] sends [signal] to process [pid].
    @param pid Target process ID.
    @param signal OCaml virtual [Sys.sig*] number. *)
val kill : pid:int -> signal:int -> unit

(** Signal mask commands re-exported from {!Unix.sigprocmask_command}. *)
type sigprocmask_command = Unix.sigprocmask_command =
  | SIG_SETMASK
  | SIG_BLOCK
  | SIG_UNBLOCK

(** [sigprocmask ~mode sigs] modifies the calling thread's blocked signal mask.
    @param mode Mask update mode ({!SIG_SETMASK}, {!SIG_BLOCK}, or {!SIG_UNBLOCK}).
    @param sigs List of OCaml [Sys.sig*] signal numbers.
    @return Previously blocked signal numbers. *)
val sigprocmask : mode:sigprocmask_command -> int list -> int list

(** [sigpending ()] queries blocked signals currently pending delivery.
    @return List of pending OCaml [Sys.sig*] signal numbers. *)
val sigpending : unit -> int list

(** [sigwait sigs] blocks until one of the masked signals in [sigs] arrives.
    @param sigs Non-empty list of blocked OCaml [Sys.sig*] signals.
    @return Delivered OCaml signal number. *)
val sigwait : int list -> int

(** [pause ()] suspends execution until a signal is caught. *)
val pause : unit -> unit

(** [time ()] returns current POSIX epoch time in whole seconds.
    @return Whole seconds since the Unix epoch. *)
val time : unit -> float

(** [gettimeofday ()] returns high-resolution POSIX epoch timestamp.
    @return Fractional seconds since the Unix epoch. *)
val gettimeofday : unit -> float

(** Calendar time breakdown re-exported from {!Unix.tm}. *)
type tm = Unix.tm = {
  tm_sec : int;
  tm_min : int;
  tm_hour : int;
  tm_mday : int;
  tm_mon : int;
  tm_year : int;
  tm_wday : int;
  tm_yday : int;
  tm_isdst : bool;
}

(** [gmtime t] converts epoch timestamp [t] to UTC {!tm}.
    @param t Seconds since the Unix epoch.
    @return UTC calendar breakdown. *)
val gmtime : float -> tm

(** [localtime t] converts epoch timestamp [t] to local-timezone {!tm}.
    @param t Seconds since the Unix epoch.
    @return Local-time calendar breakdown. *)
val localtime : float -> tm

(** [mktime tm] normalizes local-timezone [tm] and returns [(epoch_seconds, normalized_tm)].
    @param tm Local-time calendar breakdown.
    @return Pair [(epoch_seconds, normalized_tm)]. *)
val mktime : tm -> float * tm

(** [alarm secs] schedules [Sys.sigalrm] after [secs] whole seconds ([0] cancels).
    @param secs Delay in whole seconds ([0] disarms).
    @return Remaining seconds on any previously scheduled alarm. *)
val alarm : int -> int

(** [sleep secs] suspends execution for [secs] whole seconds.
    @param secs Sleep duration in whole seconds. *)
val sleep : int -> unit

(** [sleepf secs] suspends execution for fractional [secs] seconds.
    @param secs Sleep duration in fractional seconds. *)
val sleepf : float -> unit

(** [utimes path ~access ~modif] updates access and modification timestamps on [path].
    @param path Target file path.
    @param access New access timestamp in epoch seconds.
    @param modif New modification timestamp in epoch seconds. *)
val utimes : string -> access:float -> modif:float -> unit

(** CPU accounting times re-exported from {!Unix.process_times}. *)
type process_times = Unix.process_times = {
  tms_utime : float;
  tms_stime : float;
  tms_cutime : float;
  tms_cstime : float;
}

(** [times ()] returns cumulative user and system CPU times.
    @return Populated {!process_times} record. *)
val times : unit -> process_times

(** Interval timer selector re-exported from {!Unix.interval_timer}. *)
type interval_timer = Unix.interval_timer =
  | ITIMER_REAL
  | ITIMER_VIRTUAL
  | ITIMER_PROF

(** Interval timer status re-exported from {!Unix.interval_timer_status}. *)
type interval_timer_status = Unix.interval_timer_status = {
  it_interval : float;
  it_value : float;
}

(** [getitimer timer] reads the reload interval and remaining countdown of [timer].
    @param timer Clock domain selector.
    @return Current {!interval_timer_status}. *)
val getitimer : interval_timer -> interval_timer_status

(** [setitimer timer status] arms or disarms [timer] with [status] and returns its previous state.
    @param timer Clock domain selector.
    @param status Desired interval and countdown.
    @return Previous {!interval_timer_status}. *)
val setitimer : interval_timer -> interval_timer_status -> interval_timer_status

(** [getuid ()] returns real user ID.
    @return Real numeric user ID. *)
val getuid : unit -> int

(** [geteuid ()] returns effective user ID.
    @return Effective numeric user ID. *)
val geteuid : unit -> int

(** [setuid uid] sets process user ID to [uid].
    @param uid Target numeric user ID. *)
val setuid : int -> unit

(** [getgid ()] returns real group ID.
    @return Real numeric group ID. *)
val getgid : unit -> int

(** [getegid ()] returns effective group ID.
    @return Effective numeric group ID. *)
val getegid : unit -> int

(** [setgid gid] sets process group ID to [gid].
    @param gid Target numeric group ID. *)
val setgid : int -> unit

(** [getgroups ()] returns supplementary group IDs of the calling process.
    @return Array of numeric group IDs. *)
val getgroups : unit -> int array

(** [initgroups user gid] initializes supplementary groups for [user] and base group [gid].
    @param user Login username.
    @param gid Base numeric group ID. *)
val initgroups : string -> int -> unit

(** [setsid ()] creates a new session with the calling process as leader.
    @return New session ID. *)
val setsid : unit -> int

(** Password database record re-exported from {!Unix.passwd_entry}. *)
type passwd_entry = Unix.passwd_entry = {
  pw_name : string;
  pw_passwd : string;
  pw_uid : int;
  pw_gid : int;
  pw_gecos : string;
  pw_dir : string;
  pw_shell : string;
}

(** Group database record re-exported from {!Unix.group_entry}. *)
type group_entry = Unix.group_entry = {
  gr_name : string;
  gr_passwd : string;
  gr_gid : int;
  gr_mem : string array;
}

(** [getlogin ()] returns the login username associated with the current session.
    @return Login username string. *)
val getlogin : unit -> string

(** [getpwnam name] looks up user password entry [name] or raises [Not_found].
    @param name Login username.
    @return Matching {!passwd_entry}. *)
val getpwnam : string -> passwd_entry

(** [getgrnam name] looks up group entry [name] or raises [Not_found].
    @param name Group name.
    @return Matching {!group_entry}. *)
val getgrnam : string -> group_entry

(** [getpwuid uid] looks up user password entry for numeric [uid] or raises [Not_found].
    @param uid Numeric user ID.
    @return Matching {!passwd_entry}. *)
val getpwuid : int -> passwd_entry

(** [getgrgid gid] looks up group entry for numeric [gid] or raises [Not_found].
    @param gid Numeric group ID.
    @return Matching {!group_entry}. *)
val getgrgid : int -> group_entry

(** Network address type re-exported from {!Unix.inet_addr}. *)
type inet_addr = Unix.inet_addr

(** [inet_addr_of_string s] parses IPv4 or IPv6 literal [s].
    @param s Textual IPv4 or IPv6 address literal.
    @return Parsed {!inet_addr}. *)
val inet_addr_of_string : string -> inet_addr

(** [string_of_inet_addr addr] formats [addr] as canonical IPv4 or IPv6 text.
    @param addr Network address.
    @return Canonical textual address string. *)
val string_of_inet_addr : inet_addr -> string

(** Wildcard IPv4 address ([0.0.0.0]). *)
val inet_addr_any : inet_addr

(** Loopback IPv4 address ([127.0.0.1]). *)
val inet_addr_loopback : inet_addr

(** Wildcard IPv6 address ([::]). *)
val inet6_addr_any : inet_addr

(** Loopback IPv6 address ([::1]). *)
val inet6_addr_loopback : inet_addr

(** [is_inet6_addr addr] reports whether [addr] is an IPv6 address.
    @param addr Network address to inspect.
    @return [true] for IPv6, [false] for IPv4. *)
val is_inet6_addr : inet_addr -> bool

(** Socket domain re-exported from {!Unix.socket_domain}. *)
type socket_domain = Unix.socket_domain =
  | PF_UNIX | PF_INET | PF_INET6

(** Socket type re-exported from {!Unix.socket_type}. *)
type socket_type = Unix.socket_type =
  | SOCK_STREAM | SOCK_DGRAM | SOCK_RAW | SOCK_SEQPACKET

(** Socket address re-exported from {!Unix.sockaddr}. *)
type sockaddr = Unix.sockaddr =
  | ADDR_UNIX of string
  | ADDR_INET of inet_addr * int

(** [socket ?cloexec ~domain ~kind ~protocol] creates an unbound socket endpoint.
    @param cloexec Optional close-on-exec flag (defaults to [true]).
    @param domain Protocol family.
    @param kind Socket communication type.
    @param protocol Transport protocol number ([0] for default).
    @return Newly opened socket {!file_descr}. *)
val socket :
  ?cloexec:bool -> domain:socket_domain -> kind:socket_type -> protocol:int -> file_descr

(** [domain_of_sockaddr sa] derives the {!socket_domain} of [sa].
    @param sa Socket endpoint address.
    @return Matching {!socket_domain}. *)
val domain_of_sockaddr : sockaddr -> socket_domain

(** [socketpair ?cloexec ~domain ~kind ~protocol] creates an anonymous pair of connected sockets.
    @param cloexec Optional close-on-exec flag (defaults to [true]).
    @param domain Protocol family.
    @param kind Socket communication type.
    @param protocol Transport protocol number ([0] for default).
    @return Connected descriptor pair [(fd1, fd2)]. *)
val socketpair :
  ?cloexec:bool ->
  domain:socket_domain ->
  kind:socket_type ->
  protocol:int ->
  file_descr * file_descr

(** [accept ?cloexec sock] accepts a pending connection on passive socket [sock].
    @param cloexec Optional close-on-exec flag (defaults to [true]).
    @param sock Listening socket descriptor.
    @return Pair [(client_fd, peer_addr)]. *)
val accept : ?cloexec:bool -> file_descr -> file_descr * sockaddr

(** [bind sock ~addr] binds local [addr] to [sock].
    @param sock Unbound socket descriptor.
    @param addr Local {!sockaddr}. *)
val bind : file_descr -> addr:sockaddr -> unit

(** [connect sock ~addr] connects [sock] to remote [addr].
    @param sock Socket descriptor.
    @param addr Remote peer {!sockaddr}. *)
val connect : file_descr -> addr:sockaddr -> unit

(** [listen sock ~max] marks [sock] passive with queue limit [max].
    @param sock Bound socket descriptor.
    @param max Maximum pending connection backlog. *)
val listen : file_descr -> max:int -> unit

(** Shutdown direction re-exported from {!Unix.shutdown_command}. *)
type shutdown_command = Unix.shutdown_command =
  | SHUTDOWN_RECEIVE
  | SHUTDOWN_SEND
  | SHUTDOWN_ALL

(** [shutdown sock ~mode] shuts down receive and/or send halves of connected [sock].
    @param sock Connected socket descriptor.
    @param mode Shutdown direction. *)
val shutdown : file_descr -> mode:shutdown_command -> unit

(** [getsockname sock] queries the bound local {!sockaddr} of [sock].
    @param sock Bound socket descriptor.
    @return Local {!sockaddr}. *)
val getsockname : file_descr -> sockaddr

(** [getpeername sock] queries the remote connected peer {!sockaddr} of [sock].
    @param sock Connected socket descriptor.
    @return Peer {!sockaddr}. *)
val getpeername : file_descr -> sockaddr

(** Message flags re-exported from {!Unix.msg_flag}. *)
type msg_flag = Unix.msg_flag =
  | MSG_OOB | MSG_DONTROUTE | MSG_PEEK

(** [recv sock ~buf ~pos ~len ~mode] receives bytes on connected [sock].
    @param sock Connected socket descriptor.
    @param buf Destination byte buffer.
    @param pos Starting byte offset in [buf].
    @param len Maximum bytes to receive.
    @param mode Per-call {!msg_flag} list.
    @return Bytes received. *)
val recv : file_descr -> buf:bytes -> pos:int -> len:int -> mode:msg_flag list -> int

(** [recvfrom sock ~buf ~pos ~len ~mode] receives a datagram and its sender address on [sock].
    @param sock Socket descriptor.
    @param buf Destination byte buffer.
    @param pos Starting byte offset in [buf].
    @param len Maximum bytes to receive.
    @param mode Per-call {!msg_flag} list.
    @return Pair [(bytes_read, sender_addr)]. *)
val recvfrom :
  file_descr -> buf:bytes -> pos:int -> len:int -> mode:msg_flag list -> int * sockaddr

(** [send sock ~buf ~pos ~len ~mode] transmits bytes on connected [sock].
    @param sock Connected socket descriptor.
    @param buf Source byte buffer.
    @param pos Starting byte offset in [buf].
    @param len Number of bytes to send.
    @param mode Per-call {!msg_flag} list.
    @return Bytes sent. *)
val send : file_descr -> buf:bytes -> pos:int -> len:int -> mode:msg_flag list -> int

(** [send_substring sock ~buf ~pos ~len ~mode] transmits a string slice on connected [sock].
    @param sock Connected socket descriptor.
    @param buf Source string.
    @param pos Starting byte offset in [buf].
    @param len Number of bytes to send.
    @param mode Per-call {!msg_flag} list.
    @return Bytes sent. *)
val send_substring :
  file_descr -> buf:string -> pos:int -> len:int -> mode:msg_flag list -> int

(** [sendto sock ~buf ~pos ~len ~mode ~addr] transmits a datagram from [buf] to [addr].
    @param sock Socket descriptor.
    @param buf Source byte buffer.
    @param pos Starting byte offset in [buf].
    @param len Number of bytes to send.
    @param mode Per-call {!msg_flag} list.
    @param addr Destination {!sockaddr}.
    @return Bytes sent. *)
val sendto :
  file_descr ->
  buf:bytes ->
  pos:int ->
  len:int ->
  mode:msg_flag list ->
  addr:sockaddr ->
  int

(** [sendto_substring sock ~buf ~pos ~len ~mode ~addr] transmits string slice [buf] to [addr].
    @param sock Socket descriptor.
    @param buf Source string.
    @param pos Starting byte offset in [buf].
    @param len Number of bytes to send.
    @param mode Per-call {!msg_flag} list.
    @param addr Destination {!sockaddr}.
    @return Bytes sent. *)
val sendto_substring :
  file_descr ->
  buf:string ->
  pos:int ->
  len:int ->
  mode:msg_flag list ->
  addr:sockaddr ->
  int

(** Boolean socket options re-exported from {!Unix.socket_bool_option}. *)
type socket_bool_option = Unix.socket_bool_option =
  | SO_DEBUG
  | SO_BROADCAST
  | SO_REUSEADDR
  | SO_KEEPALIVE
  | SO_DONTROUTE
  | SO_OOBINLINE
  | SO_ACCEPTCONN
  | TCP_NODELAY
  | IPV6_ONLY
  | SO_REUSEPORT

(** Integer socket options re-exported from {!Unix.socket_int_option}. *)
type socket_int_option = Unix.socket_int_option =
  | SO_SNDBUF
  | SO_RCVBUF
  | SO_ERROR
  | SO_TYPE
  | SO_RCVLOWAT
  | SO_SNDLOWAT

(** Optional-integer socket options re-exported from {!Unix.socket_optint_option}. *)
type socket_optint_option = Unix.socket_optint_option =
  | SO_LINGER

(** Floating-point timeout socket options re-exported from {!Unix.socket_float_option}. *)
type socket_float_option = Unix.socket_float_option =
  | SO_RCVTIMEO
  | SO_SNDTIMEO

(** [getsockopt sock opt] queries boolean socket option [opt] on [sock].
    @param sock Socket descriptor.
    @param opt Boolean option selector.
    @return Current boolean setting. *)
val getsockopt : file_descr -> socket_bool_option -> bool

(** [setsockopt sock opt v] updates boolean socket option [opt] to [v] on [sock].
    @param sock Socket descriptor.
    @param opt Boolean option selector.
    @param v Desired boolean value. *)
val setsockopt : file_descr -> socket_bool_option -> bool -> unit

(** [getsockopt_int sock opt] queries integer socket option [opt] on [sock].
    @param sock Socket descriptor.
    @param opt Integer option selector.
    @return Current integer value. *)
val getsockopt_int : file_descr -> socket_int_option -> int

(** [setsockopt_int sock opt v] sets integer socket option [opt] to [v] on [sock].
    @param sock Socket descriptor.
    @param opt Integer option selector.
    @param v Desired integer value. *)
val setsockopt_int : file_descr -> socket_int_option -> int -> unit

(** [getsockopt_optint sock opt] queries optional-integer socket option [opt] on [sock].
    @param sock Socket descriptor.
    @param opt Optional-integer option selector.
    @return [Some value] when active, or [None]. *)
val getsockopt_optint : file_descr -> socket_optint_option -> int option

(** [setsockopt_optint sock opt v] sets optional-integer socket option [opt] to [v] on [sock].
    @param sock Socket descriptor.
    @param opt Optional-integer option selector.
    @param v Desired [int option] setting. *)
val setsockopt_optint : file_descr -> socket_optint_option -> int option -> unit

(** [getsockopt_float sock opt] queries timeout socket option [opt] (in seconds) on [sock].
    @param sock Socket descriptor.
    @param opt Timeout option selector.
    @return Timeout duration in seconds. *)
val getsockopt_float : file_descr -> socket_float_option -> float

(** [setsockopt_float sock opt v] sets timeout socket option [opt] to [v] seconds on [sock].
    @param sock Socket descriptor.
    @param opt Timeout option selector.
    @param v Timeout duration in seconds. *)
val setsockopt_float : file_descr -> socket_float_option -> float -> unit

(** [getsockopt_error sock] reads and clears pending asynchronous [SO_ERROR] on [sock].
    @param sock Socket descriptor.
    @return [Some err] if pending, or [None]. *)
val getsockopt_error : file_descr -> error option

(** Host database record re-exported from {!Unix.host_entry}. *)
type host_entry = Unix.host_entry = {
  h_name : string;
  h_aliases : string array;
  h_addrtype : socket_domain;
  h_addr_list : inet_addr array;
}

(** Protocol database record re-exported from {!Unix.protocol_entry}. *)
type protocol_entry = Unix.protocol_entry = {
  p_name : string;
  p_aliases : string array;
  p_proto : int;
}

(** Service database record re-exported from {!Unix.service_entry}. *)
type service_entry = Unix.service_entry = {
  s_name : string;
  s_aliases : string array;
  s_port : int;
  s_proto : string;
}

(** [gethostname ()] returns the local machine's network host name.
    @return Local host name string. *)
val gethostname : unit -> string

(** [gethostbyname name] resolves host [name] or raises [Not_found].
    @param name Host name or numeric IP string.
    @return Resolved {!host_entry}. *)
val gethostbyname : string -> host_entry

(** [gethostbyaddr addr] reverse-resolves [addr] or raises [Not_found].
    @param addr Network address to reverse-resolve.
    @return Resolved {!host_entry}. *)
val gethostbyaddr : inet_addr -> host_entry

(** [getprotobyname name] looks up protocol [name] or raises [Not_found].
    @param name Protocol name (e.g. ["tcp"]).
    @return Matching {!protocol_entry}. *)
val getprotobyname : string -> protocol_entry

(** [getprotobynumber proto] looks up numeric protocol [proto] or raises [Not_found].
    @param proto Numeric IP protocol identifier.
    @return Matching {!protocol_entry}. *)
val getprotobynumber : int -> protocol_entry

(** [getservbyname name ~protocol] looks up service [name] for [protocol] or raises [Not_found].
    @param name Service name (e.g. ["ssh"]).
    @param protocol Transport protocol name ([""] for any).
    @return Matching {!service_entry}. *)
val getservbyname : string -> protocol:string -> service_entry

(** [getservbyport port ~protocol] looks up service on [port] for [protocol] or raises [Not_found].
    @param port Host-order TCP/UDP port number.
    @param protocol Transport protocol name ([""] for any).
    @return Matching {!service_entry}. *)
val getservbyport : int -> protocol:string -> service_entry

(** Address resolution entry re-exported from {!Unix.addr_info}. *)
type addr_info = Unix.addr_info = {
  ai_family : socket_domain;
  ai_socktype : socket_type;
  ai_protocol : int;
  ai_addr : sockaddr;
  ai_canonname : string;
}

(** Address resolution hint options re-exported from {!Unix.getaddrinfo_option}. *)
type getaddrinfo_option = Unix.getaddrinfo_option =
  | AI_FAMILY of socket_domain
  | AI_SOCKTYPE of socket_type
  | AI_PROTOCOL of int
  | AI_NUMERICHOST
  | AI_CANONNAME
  | AI_PASSIVE

(** [getaddrinfo host service ~mode] resolves [host] and [service] with [mode] hints.
    @param host Host name, IP literal, or [""].
    @param service Service name, port string, or [""].
    @param mode Filtering options from {!getaddrinfo_option}.
    @return List of matching {!addr_info} records. *)
val getaddrinfo : string -> string -> mode:getaddrinfo_option list -> addr_info list

(** Reverse resolution record re-exported from {!Unix.name_info}. *)
type name_info = Unix.name_info = {
  ni_hostname : string;
  ni_service : string;
}

(** Reverse resolution flags re-exported from {!Unix.getnameinfo_option}. *)
type getnameinfo_option = Unix.getnameinfo_option =
  | NI_NOFQDN
  | NI_NUMERICHOST
  | NI_NAMEREQD
  | NI_NUMERICSERV
  | NI_DGRAM

(** [getnameinfo addr ~mode] reverse-resolves [addr] into host and service names.
    @param addr Socket address to reverse-resolve.
    @param mode Formatting flags from {!getnameinfo_option}.
    @return Resolved {!name_info}. *)
val getnameinfo : sockaddr -> mode:getnameinfo_option list -> name_info

(** Terminal [termios] attributes re-exported from {!Unix.terminal_io}. *)
type terminal_io = Unix.terminal_io = {
  mutable c_ignbrk : bool;
  mutable c_brkint : bool;
  mutable c_ignpar : bool;
  mutable c_parmrk : bool;
  mutable c_inpck : bool;
  mutable c_istrip : bool;
  mutable c_inlcr : bool;
  mutable c_igncr : bool;
  mutable c_icrnl : bool;
  mutable c_ixon : bool;
  mutable c_ixoff : bool;
  mutable c_opost : bool;
  mutable c_obaud : int;
  mutable c_ibaud : int;
  mutable c_csize : int;
  mutable c_cstopb : int;
  mutable c_cread : bool;
  mutable c_parenb : bool;
  mutable c_parodd : bool;
  mutable c_hupcl : bool;
  mutable c_clocal : bool;
  mutable c_isig : bool;
  mutable c_icanon : bool;
  mutable c_noflsh : bool;
  mutable c_echo : bool;
  mutable c_echoe : bool;
  mutable c_echok : bool;
  mutable c_echonl : bool;
  mutable c_vintr : char;
  mutable c_vquit : char;
  mutable c_verase : char;
  mutable c_vkill : char;
  mutable c_veof : char;
  mutable c_veol : char;
  mutable c_vmin : int;
  mutable c_vtime : int;
  mutable c_vstart : char;
  mutable c_vstop : char;
}

(** Terminal attribute timing mode re-exported from {!Unix.setattr_when}. *)
type setattr_when = Unix.setattr_when =
  | TCSANOW
  | TCSADRAIN
  | TCSAFLUSH

(** [tcgetattr fd] reads terminal attributes of [fd].
    @param fd Open terminal file descriptor.
    @return Current {!terminal_io} record. *)
val tcgetattr : file_descr -> terminal_io

(** [tcsetattr fd ~mode tio] applies terminal attributes [tio] to [fd] according to [mode].
    @param fd Open terminal file descriptor.
    @param mode Timing mode ({!TCSANOW}, {!TCSADRAIN}, or {!TCSAFLUSH}).
    @param tio Desired {!terminal_io} attributes. *)
val tcsetattr : file_descr -> mode:setattr_when -> terminal_io -> unit

(** [tcsendbreak fd ~duration] transmits a break condition on terminal [fd].
    @param fd Open terminal file descriptor.
    @param duration Break duration ([0] for standard 0.25–0.5 s break). *)
val tcsendbreak : file_descr -> duration:int -> unit

(** [tcdrain fd] waits until all queued output on terminal [fd] is transmitted.
    @param fd Open terminal file descriptor. *)
val tcdrain : file_descr -> unit

(** Terminal flush queue selector re-exported from {!Unix.flush_queue}. *)
type flush_queue = Unix.flush_queue =
  | TCIFLUSH
  | TCOFLUSH
  | TCIOFLUSH

(** [tcflush fd ~mode] discards queued terminal buffers on [fd] selected by [mode].
    @param fd Open terminal file descriptor.
    @param mode Queue selector ({!TCIFLUSH}, {!TCOFLUSH}, or {!TCIOFLUSH}). *)
val tcflush : file_descr -> mode:flush_queue -> unit

(** Terminal flow-control action re-exported from {!Unix.flow_action}. *)
type flow_action = Unix.flow_action =
  | TCOOFF
  | TCOON
  | TCIOFF
  | TCION

(** [tcflow fd ~mode] suspends or resumes transmission/reception on terminal [fd].
    @param fd Open terminal file descriptor.
    @param mode Flow-control action ({!TCOOFF}, {!TCOON}, {!TCIOFF}, or {!TCION}). *)
val tcflow : file_descr -> mode:flow_action -> unit
