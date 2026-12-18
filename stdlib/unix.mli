(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 companion system library module: [Unix] — POSIX file descriptors,
    processes, pipes, sockets, signals, [termios], user/group/network databases, interval
    timers, [stat], [gettimeofday], and [OSEC-2026-22]-hardened [map_file]. *)

(** Portable POSIX/OS error codes carried by {!Unix_error}. *)
type error =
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

(** Raised by [Unix] system calls as [Unix_error (err, syscall_name, arg)]. *)
exception Unix_error of error * string * string

(** [error_message err] returns a human-readable OS description of [err].
    @param err POSIX error variant to describe.
    @return Human-readable diagnostic message string. *)
val error_message : error -> string

(** [handle_unix_error fn x] evaluates [fn x], printing any uncaught {!Unix_error} to [stderr]
    and terminating the process with exit code [2].
    @param fn Function to invoke under {!Unix_error} reporting.
    @param x Argument passed to [fn].
    @return Result of [fn x] when no {!Unix_error} is raised. *)
val handle_unix_error : ('a -> 'b) -> 'a -> 'b

(** [environment ()] returns a fresh array of ["KEY=VALUE"] bindings from the current process environment.
    @return Newly copied array of environment variable bindings. *)
val environment : unit -> string array

(** [unsafe_environment ()] returns the process environment ["KEY=VALUE"] array without defensive copying.
    @return Process environment array. *)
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

(** Termination or stop status reported by {!waitpid} and [close_process*]. *)
type process_status =
  | WEXITED of int
  | WSIGNALED of int
  | WSTOPPED of int

(** Flags modifying {!waitpid} blocking behavior. *)
type wait_flag =
  | WNOHANG
  | WUNTRACED

(** [execv prog args] replaces the current process image with executable [prog] and argument vector [args].
    @param prog Path to the executable file.
    @param args Command-line argument vector (with [args.(0)] conventionally naming the program).
    @return Never returns on success. *)
val execv : string -> string array -> 'a

(** [execve prog args env] replaces the current process image with [prog], [args], and explicit environment [env].
    @param prog Path to the executable file.
    @param args Command-line argument vector.
    @param env Environment ["KEY=VALUE"] bindings for the new image.
    @return Never returns on success. *)
val execve : string -> string array -> string array -> 'a

(** [execvp prog args] searches [PATH] for [prog] and replaces the current process image.
    @param prog Executable name or path.
    @param args Command-line argument vector.
    @return Never returns on success. *)
val execvp : string -> string array -> 'a

(** [execvpe prog args env] searches [PATH] for [prog] and replaces the process image using [env].
    @param prog Executable name or path.
    @param args Command-line argument vector.
    @param env Environment ["KEY=VALUE"] bindings for the new image.
    @return Never returns on success. *)
val execvpe : string -> string array -> string array -> 'a

(** [fork ()] duplicates the single-domain calling process.
    @return [0] in the child process and the child's PID in the parent process. *)
val fork : unit -> int

(** [wait ()] blocks until a child process terminates and returns its PID and status.
    @return Pair [(pid, status)] of the reaped child process. *)
val wait : unit -> int * process_status

(** [waitpid flags pid] waits for child process [pid] ([-1] for any child) with [flags].
    @param flags List of {!wait_flag} modifiers (such as {!WNOHANG}).
    @param pid Target child PID, [0] for process group, or [-1] for any child.
    @return Pair [(pid, status)] ([pid = 0] when {!WNOHANG} finds no ready child). *)
val waitpid : wait_flag list -> int -> int * process_status

(** [system cmd] executes [cmd] through the host shell and returns its termination status.
    @param cmd Shell command string.
    @return Resulting {!process_status} of the shell command. *)
val system : string -> process_status

(** [_exit code] terminates the calling process immediately with status [code] without flushing OCaml channels.
    @param code Low-order process exit status byte.
    @return Never returns. *)
val _exit : int -> 'a

(** [getpid ()] returns the process identifier of the calling process.
    @return Current process ID. *)
val getpid : unit -> int

(** [getppid ()] returns the parent process identifier of the calling process.
    @return Parent process ID. *)
val getppid : unit -> int

(** [nice inc] adjusts the calling process scheduling priority by [inc] and returns the resulting nice value.
    @param inc Priority increment added to the process nice value.
    @return Updated nice value. *)
val nice : int -> int

(** Abstract OS file descriptor handle ([int] on POSIX, [HANDLE] wrapper on Win32). *)
type file_descr

(** Standard input file descriptor ([0]). *)
val stdin : file_descr

(** Standard output file descriptor ([1]). *)
val stdout : file_descr

(** Standard error file descriptor ([2]). *)
val stderr : file_descr

(** Flags controlling file access mode, creation, truncation, and close-on-exec in {!openfile}. *)
type open_flag =
  | O_RDONLY
  | O_WRONLY
  | O_RDWR
  | O_NONBLOCK
  | O_APPEND
  | O_CREAT
  | O_TRUNC
  | O_EXCL
  | O_NOCTTY
  | O_DSYNC
  | O_SYNC
  | O_RSYNC
  | O_SHARE_DELETE
  | O_CLOEXEC
  | O_KEEPEXEC

(** POSIX octal file permission bitmask ([int]). *)
type file_perm = int

(** [openfile path flags perm] opens or creates [path] with [flags] and creation mode [perm].
    @param path Filesystem path to open.
    @param flags Access and creation flags.
    @param perm Octal file permissions applied when {!O_CREAT} creates a new file.
    @return Newly opened {!file_descr}. *)
val openfile : string -> open_flag list -> file_perm -> file_descr

(** [close fd] closes file descriptor [fd].
    @param fd Open file descriptor to close. *)
val close : file_descr -> unit

(** [fsync fd] flushes modified kernel page-cache buffers for [fd] to stable storage.
    @param fd Open writable file descriptor. *)
val fsync : file_descr -> unit

(** [read fd buf pos len] reads up to [len] bytes from [fd] into [buf] starting at [pos].
    @param fd Open readable file descriptor.
    @param buf Destination byte buffer.
    @param pos Starting offset inside [buf].
    @param len Maximum number of bytes to read.
    @return Number of bytes actually read ([0] at end-of-file). *)
val read : file_descr -> bytes -> int -> int -> int

(** [write fd buf pos len] writes [len] bytes from [buf] starting at [pos] to [fd], retrying partial writes.
    @param fd Open writable file descriptor.
    @param buf Source byte buffer.
    @param pos Starting offset inside [buf].
    @param len Number of bytes to write.
    @return Total number of bytes written. *)
val write : file_descr -> bytes -> int -> int -> int

(** [single_write fd buf pos len] performs a single un-retried OS write of up to [len] bytes from [buf] at [pos].
    @param fd Open writable file descriptor.
    @param buf Source byte buffer.
    @param pos Starting offset inside [buf].
    @param len Maximum number of bytes to write in one syscall.
    @return Number of bytes written by the single OS call. *)
val single_write : file_descr -> bytes -> int -> int -> int

(** [write_substring fd str pos len] writes [len] bytes from immutable string [str] at [pos] to [fd].
    @param fd Open writable file descriptor.
    @param str Source string.
    @param pos Starting byte offset inside [str].
    @param len Number of bytes to write.
    @return Total number of bytes written. *)
val write_substring : file_descr -> string -> int -> int -> int

(** [single_write_substring fd str pos len] performs one un-retried OS write of [str] slice at [pos] of length [len].
    @param fd Open writable file descriptor.
    @param str Source string.
    @param pos Starting byte offset inside [str].
    @param len Maximum number of bytes to write.
    @return Number of bytes written by the single OS call. *)
val single_write_substring : file_descr -> string -> int -> int -> int

(** [in_channel_of_descr fd] wraps open descriptor [fd] in a buffered [Stdlib.in_channel].
    @param fd Open readable file or socket descriptor.
    @return Buffered input channel owning [fd]. *)
val in_channel_of_descr : file_descr -> Stdlib.in_channel

(** [out_channel_of_descr fd] wraps open descriptor [fd] in a buffered [Stdlib.out_channel].
    @param fd Open writable file or socket descriptor.
    @return Buffered output channel owning [fd]. *)
val out_channel_of_descr : file_descr -> Stdlib.out_channel

(** [descr_of_in_channel ic] extracts the underlying {!file_descr} backing [ic].
    @param ic Buffered standard input channel.
    @return Underlying OS {!file_descr}. *)
val descr_of_in_channel : Stdlib.in_channel -> file_descr

(** [descr_of_out_channel oc] extracts the underlying {!file_descr} backing [oc].
    @param oc Buffered standard output channel.
    @return Underlying OS {!file_descr}. *)
val descr_of_out_channel : Stdlib.out_channel -> file_descr

(** Anchor origin for {!lseek} and {!LargeFile.lseek}. *)
type seek_command =
  | SEEK_SET
  | SEEK_CUR
  | SEEK_END

(** [lseek fd ofs cmd] repositions the file offset of [fd] by [ofs] relative to [cmd].
    @param fd Open seekable file descriptor.
    @param ofs Signed byte displacement.
    @param cmd Reference origin ({!SEEK_SET}, {!SEEK_CUR}, or {!SEEK_END}).
    @return Resulting byte offset from the beginning of the file. *)
val lseek : file_descr -> int -> seek_command -> int

(** [truncate path len] resizes regular file [path] to exactly [len] bytes.
    @param path Path to the file to resize.
    @param len Target file size in bytes. *)
val truncate : string -> int -> unit

(** [ftruncate fd len] resizes open file [fd] to exactly [len] bytes.
    @param fd Open writable file descriptor.
    @param len Target file size in bytes. *)
val ftruncate : file_descr -> int -> unit

(** Classification of filesystem inode entries in {!stats}. *)
type file_kind =
  | S_REG
  | S_DIR
  | S_CHR
  | S_BLK
  | S_LNK
  | S_FIFO
  | S_SOCK

(** File metadata returned by {!stat}, {!lstat}, and {!fstat}. *)
type stats = {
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

(** [stat path] queries inode metadata of [path], following symbolic links.
    @param path Target filesystem path.
    @return Populated {!stats} record. *)
val stat : string -> stats

(** [lstat path] queries inode metadata of [path] without following a trailing symbolic link.
    @param path Target filesystem path.
    @return Populated {!stats} record for the link or file itself. *)
val lstat : string -> stats

(** [fstat fd] queries inode metadata of open descriptor [fd].
    @param fd Open file descriptor.
    @return Populated {!stats} record. *)
val fstat : file_descr -> stats

(** [isatty fd] tests whether [fd] refers to an interactive terminal device.
    @param fd Open file descriptor.
    @return [true] if [fd] is a TTY, [false] otherwise. *)
val isatty : file_descr -> bool

(** 64-bit file offset and size operations using [int64] byte counts on all platforms. *)
module rec LargeFile : sig
  (** [lseek fd ofs cmd] repositions [fd] using a 64-bit signed offset [ofs].
      @param fd Open seekable file descriptor.
      @param ofs Signed 64-bit byte offset.
      @param cmd Seek origin ({!SEEK_SET}, {!SEEK_CUR}, or {!SEEK_END}).
      @return Resulting 64-bit byte position from start of file. *)
  val lseek : file_descr -> int64 -> seek_command -> int64

  (** [truncate path len] resizes [path] to 64-bit byte length [len].
      @param path Path to the file to resize.
      @param len Target 64-bit byte length. *)
  val truncate : string -> int64 -> unit

  (** [ftruncate fd len] resizes open file [fd] to 64-bit byte length [len].
      @param fd Open writable file descriptor.
      @param len Target 64-bit byte length. *)
  val ftruncate : file_descr -> int64 -> unit

  (** 64-bit file metadata record storing [st_size : int64]. *)
  type stats = {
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

  (** [stat path] queries 64-bit metadata of [path], following symbolic links.
      @param path Target filesystem path.
      @return Populated 64-bit {!stats} record. *)
  val stat : string -> stats

  (** [lstat path] queries 64-bit metadata of [path] without following symbolic links.
      @param path Target filesystem path.
      @return Populated 64-bit {!stats} record. *)
  val lstat : string -> stats

  (** [fstat fd] queries 64-bit metadata of open descriptor [fd].
      @param fd Open file descriptor.
      @return Populated 64-bit {!stats} record. *)
  val fstat : file_descr -> stats
end

(** [map_file fd ?pos kind layout shared dims] memory-maps [fd] into a [Bigarray.Genarray.t]
    while enforcing OCaml 5.5.2 [OSEC-2026-22] checked dimension-product, auto-dimension
    division, and [pos + byte_len] 64-bit overflow validation prior to OS [mmap].
    @param fd Open file descriptor to map.
    @param pos Starting byte offset inside [fd] (defaults to [0L], must be [>= 0L]).
    @param kind Element scalar GADT kind.
    @param layout Memory layout ([Bigarray.c_layout] or [Bigarray.fortran_layout]).
    @param shared Whether mutations write back to the underlying file ([MAP_SHARED]).
    @param dims Dimension extents (at most one [-1] extent inferred from remaining file size).
    @return Memory-mapped [Bigarray.Genarray.t].
    @raise Invalid_argument if rank [> 16], [pos < 0L], dimensions are invalid, or the
           dimension/byte-size product overflows ([OSEC-2026-22]). *)
val map_file :
  file_descr ->
  ?pos:int64 ->
  ('a, 'b) Bigarray.kind ->
  'c Bigarray.layout ->
  bool ->
  int array ->
  ('a, 'b, 'c) Bigarray.Genarray.t

(** [unlink path] removes filesystem directory entry [path].
    @param path Path to unlink. *)
val unlink : string -> unit

(** [rename src dst] atomically renames [src] to [dst].
    @param src Existing source path.
    @param dst Destination path. *)
val rename : string -> string -> unit

(** [link ?follow src dst] creates hard link [dst] referring to existing file [src].
    @param follow Optional flag controlling whether symlinks in [src] are dereferenced.
    @param src Existing target path.
    @param dst New hard-link path. *)
val link : ?follow:bool -> string -> string -> unit

(** [symlink ?to_dir target link_path] creates symbolic link [link_path] pointing to [target].
    @param to_dir Optional Win32 hint indicating whether [target] is a directory.
    @param target Link destination text.
    @param link_path Path of the symbolic link to create. *)
val symlink : ?to_dir:bool -> string -> string -> unit

(** [readlink path] reads the target path stored inside symbolic link [path].
    @param path Symbolic link path.
    @return Raw target string of [path]. *)
val readlink : string -> string

(** [realpath path] resolves all symbolic links and relative segments of [path] to a canonical absolute path.
    @param path Input filesystem path.
    @return Canonicalized absolute path. *)
val realpath : string -> string

(** [has_symlink ()] reports whether the host OS and privilege level support symbolic links.
    @return [true] when symbolic links are supported. *)
val has_symlink : unit -> bool

(** [chmod path perm] updates access permission bits of [path] to [perm].
    @param path Target file or directory path.
    @param perm New octal permission bitmask. *)
val chmod : string -> file_perm -> unit

(** [fchmod fd perm] updates access permission bits of open descriptor [fd] to [perm].
    @param fd Open file descriptor.
    @param perm New octal permission bitmask. *)
val fchmod : file_descr -> file_perm -> unit

(** [chown path uid gid] updates owner user ID [uid] and group ID [gid] of [path].
    @param path Target filesystem path.
    @param uid New numeric owner user ID ([-1] leaves unchanged).
    @param gid New numeric owner group ID ([-1] leaves unchanged). *)
val chown : string -> int -> int -> unit

(** [fchown fd uid gid] updates owner user ID [uid] and group ID [gid] of open descriptor [fd].
    @param fd Open file descriptor.
    @param uid New numeric owner user ID ([-1] leaves unchanged).
    @param gid New numeric owner group ID ([-1] leaves unchanged). *)
val fchown : file_descr -> int -> int -> unit

(** [umask mask] sets the process file-mode creation mask to [mask] and returns the previous mask.
    @param mask New octal creation mask bits to clear on created files.
    @return Previous octal umask value. *)
val umask : int -> int

(** Access permission queries passed to {!access}. *)
type access_permission =
  | R_OK
  | W_OK
  | X_OK
  | F_OK

(** [access path perms] verifies that the calling process has [perms] on [path], raising {!Unix_error} otherwise.
    @param path Target filesystem path.
    @param perms Requested {!access_permission} flags. *)
val access : string -> access_permission list -> unit

(** [dup ?cloexec fd] allocates a new descriptor referring to the same open file description as [fd].
    @param cloexec Optional close-on-exec flag for the new descriptor (defaults to [true]).
    @param fd Existing open file descriptor.
    @return Newly duplicated {!file_descr}. *)
val dup : ?cloexec:bool -> file_descr -> file_descr

(** [dup2 ?cloexec src dst] duplicates [src] onto descriptor slot [dst].
    @param cloexec Optional close-on-exec flag applied to [dst] (defaults to [true]).
    @param src Source file descriptor.
    @param dst Target file descriptor replaced atomically. *)
val dup2 : ?cloexec:bool -> file_descr -> file_descr -> unit

(** [set_nonblock fd] enables non-blocking I/O mode ([O_NONBLOCK]) on [fd].
    @param fd Open file or socket descriptor. *)
val set_nonblock : file_descr -> unit

(** [clear_nonblock fd] restores blocking I/O mode on [fd].
    @param fd Open file or socket descriptor. *)
val clear_nonblock : file_descr -> unit

(** [set_close_on_exec fd] marks [fd] close-on-exec ([FD_CLOEXEC]).
    @param fd Open file descriptor. *)
val set_close_on_exec : file_descr -> unit

(** [clear_close_on_exec fd] clears the close-on-exec ([FD_CLOEXEC]) flag on [fd].
    @param fd Open file descriptor. *)
val clear_close_on_exec : file_descr -> unit

(** [mkdir path perm] creates directory [path] with initial permissions [perm].
    @param path Directory path to create.
    @param perm Octal directory permission bits. *)
val mkdir : string -> file_perm -> unit

(** [rmdir path] removes empty directory [path].
    @param path Empty directory path to remove. *)
val rmdir : string -> unit

(** [chdir path] changes the process working directory to [path].
    @param path New working directory path. *)
val chdir : string -> unit

(** [getcwd ()] returns the absolute pathname of the current working directory.
    @return Current working directory string. *)
val getcwd : unit -> string

(** [chroot path] changes the root directory of the calling process to [path].
    @param path New root directory path (requires superuser privileges). *)
val chroot : string -> unit

(** Opaque handle representing an open directory enumeration stream. *)
type dir_handle

(** [opendir path] opens a directory stream positioned at the first entry of [path].
    @param path Directory path to enumerate.
    @return Open {!dir_handle}. *)
val opendir : string -> dir_handle

(** [readdir dh] reads the next entry name from [dh], raising [End_of_file] at stream end.
    @param dh Open {!dir_handle}.
    @return Next filename entry inside the directory. *)
val readdir : dir_handle -> string

(** [rewinddir dh] resets directory stream [dh] back to its beginning.
    @param dh Open {!dir_handle}. *)
val rewinddir : dir_handle -> unit

(** [closedir dh] closes directory stream [dh] and releases its OS descriptor.
    @param dh Open {!dir_handle} to close. *)
val closedir : dir_handle -> unit

(** [pipe ?cloexec ()] creates an anonymous unidirectional pipe [(read_fd, write_fd)].
    @param cloexec Optional close-on-exec flag applied to both pipe ends (defaults to [true]).
    @return Pair [(read_fd, write_fd)] of open descriptors. *)
val pipe : ?cloexec:bool -> unit -> file_descr * file_descr

(** [mkfifo path perm] creates a named FIFO special file at [path] with permissions [perm].
    @param path Filesystem path for the FIFO node.
    @param perm Octal permission bits. *)
val mkfifo : string -> file_perm -> unit

(** [create_process prog args stdin_fd stdout_fd stderr_fd] spawns executable [prog] directly
    inheriting the current environment with standard streams wired to the supplied descriptors.
    @param prog Executable name or path.
    @param args Argument vector passed to the child process.
    @param stdin_fd Descriptor duplicated onto child standard input ([0]).
    @param stdout_fd Descriptor duplicated onto child standard output ([1]).
    @param stderr_fd Descriptor duplicated onto child standard error ([2]).
    @return Process ID of the spawned child. *)
val create_process :
  string -> string array -> file_descr -> file_descr -> file_descr -> int

(** [create_process_env prog args env stdin_fd stdout_fd stderr_fd] spawns [prog] directly
    with explicit environment [env] and redirected standard descriptors.
    @param prog Executable name or path.
    @param args Argument vector passed to the child process.
    @param env Explicit ["KEY=VALUE"] environment bindings for the child.
    @param stdin_fd Descriptor duplicated onto child standard input ([0]).
    @param stdout_fd Descriptor duplicated onto child standard output ([1]).
    @param stderr_fd Descriptor duplicated onto child standard error ([2]).
    @return Process ID of the spawned child. *)
val create_process_env :
  string -> string array -> string array -> file_descr -> file_descr -> file_descr -> int

(** [open_process_in cmd] runs [cmd] asynchronously under the host shell and reads its standard output.
    @param cmd Shell command line string.
    @return Buffered input channel connected to the child's standard output. *)
val open_process_in : string -> Stdlib.in_channel

(** [open_process_out cmd] runs [cmd] asynchronously under the host shell and writes to its standard input.
    @param cmd Shell command line string.
    @return Buffered output channel connected to the child's standard input. *)
val open_process_out : string -> Stdlib.out_channel

(** [open_process cmd] runs [cmd] under the host shell with bidirectional pipes [(from_child, to_child)].
    @param cmd Shell command line string.
    @return Pair [(ic, oc)] reading child stdout and writing child stdin. *)
val open_process : string -> Stdlib.in_channel * Stdlib.out_channel

(** [open_process_full cmd env] runs [cmd] under the host shell with explicit environment [env]
    and pipes connected to stdout, stdin, and stderr.
    @param cmd Shell command line string.
    @param env Environment ["KEY=VALUE"] array for the child process.
    @return Triple [(stdout_ic, stdin_oc, stderr_ic)] connected to the child. *)
val open_process_full :
  string -> string array -> Stdlib.in_channel * Stdlib.out_channel * Stdlib.in_channel

(** [open_process_args prog args] spawns [prog] directly without a shell and returns [(stdout_ic, stdin_oc)].
    @param prog Executable name or path.
    @param args Argument vector passed to [prog].
    @return Pair [(ic, oc)] reading child stdout and writing child stdin. *)
val open_process_args :
  string -> string array -> Stdlib.in_channel * Stdlib.out_channel

(** [open_process_args_in prog args] spawns [prog] directly without a shell and reads its standard output.
    @param prog Executable name or path.
    @param args Argument vector passed to [prog].
    @return Buffered input channel reading child stdout. *)
val open_process_args_in : string -> string array -> Stdlib.in_channel

(** [open_process_args_out prog args] spawns [prog] directly without a shell and writes to its standard input.
    @param prog Executable name or path.
    @param args Argument vector passed to [prog].
    @return Buffered output channel writing child stdin. *)
val open_process_args_out : string -> string array -> Stdlib.out_channel

(** [open_process_args_full prog args env] spawns [prog] directly with [args] and [env], returning
    pipes for stdout, stdin, and stderr.
    @param prog Executable name or path.
    @param args Argument vector passed to [prog].
    @param env Environment ["KEY=VALUE"] array for the child process.
    @return Triple [(stdout_ic, stdin_oc, stderr_ic)] connected to the child. *)
val open_process_args_full :
  string ->
  string array ->
  string array ->
  Stdlib.in_channel * Stdlib.out_channel * Stdlib.in_channel

(** [process_in_pid ic] returns the child PID associated with a channel opened by {!open_process_in}
    or {!open_process_args_in}.
    @param ic Input channel returned by [open_process*_in].
    @return Child process identifier. *)
val process_in_pid : Stdlib.in_channel -> int

(** [process_out_pid oc] returns the child PID associated with a channel opened by {!open_process_out}
    or {!open_process_args_out}.
    @param oc Output channel returned by [open_process*_out].
    @return Child process identifier. *)
val process_out_pid : Stdlib.out_channel -> int

(** [process_pid (ic, oc)] returns the child PID associated with a channel pair opened by {!open_process}
    or {!open_process_args}.
    @param channels Pair [(ic, oc)] returned by {!open_process} or {!open_process_args}.
    @return Child process identifier. *)
val process_pid : Stdlib.in_channel * Stdlib.out_channel -> int

(** [process_full_pid (ic, oc, ec)] returns the child PID associated with a channel triple opened by
    {!open_process_full} or {!open_process_args_full}.
    @param channels Triple [(stdout_ic, stdin_oc, stderr_ic)] returned by [open_process*_full].
    @return Child process identifier. *)
val process_full_pid :
  Stdlib.in_channel * Stdlib.out_channel * Stdlib.in_channel -> int

(** [close_process_in ic] closes [ic] and waits for the associated child process to terminate.
    @param ic Input channel opened by {!open_process_in} or {!open_process_args_in}.
    @return Termination {!process_status} of the child process. *)
val close_process_in : Stdlib.in_channel -> process_status

(** [close_process_out oc] flushes and closes [oc] and waits for the associated child process.
    @param oc Output channel opened by {!open_process_out} or {!open_process_args_out}.
    @return Termination {!process_status} of the child process. *)
val close_process_out : Stdlib.out_channel -> process_status

(** [close_process (ic, oc)] closes both channels and waits for the associated child process.
    @param channels Pair [(ic, oc)] opened by {!open_process} or {!open_process_args}.
    @return Termination {!process_status} of the child process. *)
val close_process : Stdlib.in_channel * Stdlib.out_channel -> process_status

(** [close_process_full (ic, oc, ec)] closes stdout, stdin, and stderr channels and waits for the child process.
    @param channels Triple [(stdout_ic, stdin_oc, stderr_ic)] opened by {!open_process_full} or {!open_process_args_full}.
    @return Termination {!process_status} of the child process. *)
val close_process_full :
  Stdlib.in_channel * Stdlib.out_channel * Stdlib.in_channel -> process_status

(** [select rfds wfds efds timeout] polls descriptor readiness up to [timeout] seconds ([< 0.0] unbounded).
    @param rfds Descriptors monitored for read readiness.
    @param wfds Descriptors monitored for write readiness.
    @param efds Descriptors monitored for exceptional conditions.
    @param timeout Maximum wait time in seconds ([0.0] non-blocking poll, [< 0.0] infinite).
    @return Triple [(ready_reads, ready_writes, ready_excepts)]. *)
val select :
  file_descr list ->
  file_descr list ->
  file_descr list ->
  float ->
  file_descr list * file_descr list * file_descr list

(** Advisory byte-range locking commands for {!lockf}. *)
type lock_command =
  | F_ULOCK
  | F_LOCK
  | F_TLOCK
  | F_TEST
  | F_RLOCK
  | F_TRLOCK

(** [lockf fd cmd len] applies advisory lock operation [cmd] over [len] bytes from [fd]'s current offset.
    @param fd Open file descriptor.
    @param cmd Locking command ({!F_ULOCK}, {!F_LOCK}, {!F_TLOCK}, {!F_TEST}, {!F_RLOCK}, or {!F_TRLOCK}).
    @param len Byte range extent ([0] locks to end-of-file). *)
val lockf : file_descr -> lock_command -> int -> unit

(** [kill pid sig_num] sends OCaml virtual signal [sig_num] ([Sys.sig*]) to process [pid].
    @param pid Target process ID (or process-group selector).
    @param sig_num OCaml signal number (or [0] to check existence). *)
val kill : int -> int -> unit

(** Thread/domain signal mask update modes for {!sigprocmask}. *)
type sigprocmask_command =
  | SIG_SETMASK
  | SIG_BLOCK
  | SIG_UNBLOCK

(** [sigprocmask cmd sigs] updates the calling thread's blocked signal mask and returns the previous mask.
    @param cmd Mask modification command ({!SIG_SETMASK}, {!SIG_BLOCK}, or {!SIG_UNBLOCK}).
    @param sigs List of OCaml [Sys.sig*] signal numbers.
    @return Previously blocked signal numbers. *)
val sigprocmask : sigprocmask_command -> int list -> int list

(** [sigpending ()] queries blocked signals currently pending delivery.
    @return List of pending OCaml [Sys.sig*] signal numbers. *)
val sigpending : unit -> int list

(** [sigwait sigs] blocks until one of the masked signals in [sigs] becomes pending and consumes it.
    @param sigs Non-empty list of blocked OCaml [Sys.sig*] signals to await.
    @return Delivered OCaml signal number. *)
val sigwait : int list -> int

(** [pause ()] suspends execution of the calling thread until a signal is caught. *)
val pause : unit -> unit

(** [time ()] returns current POSIX epoch time in whole seconds.
    @return Seconds elapsed since 1970-01-01 00:00:00 UTC. *)
val time : unit -> float

(** [gettimeofday ()] returns current POSIX epoch time with sub-microsecond precision.
    @return Fractional seconds elapsed since 1970-01-01 00:00:00 UTC. *)
val gettimeofday : unit -> float

(** Broken-down calendar time record used by {!gmtime}, {!localtime}, and {!mktime}. *)
type tm = {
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

(** [gmtime t] converts epoch timestamp [t] into broken-down UTC calendar fields.
    @param t Seconds since the Unix epoch.
    @return Broken-down UTC {!tm} record. *)
val gmtime : float -> tm

(** [localtime t] converts epoch timestamp [t] into broken-down local-timezone calendar fields.
    @param t Seconds since the Unix epoch.
    @return Broken-down local-time {!tm} record. *)
val localtime : float -> tm

(** [mktime tm] normalizes local-timezone calendar fields [tm] and computes its epoch timestamp.
    @param tm Local-timezone calendar breakdown.
    @return Pair [(epoch_seconds, normalized_tm)]. *)
val mktime : tm -> float * tm

(** [alarm secs] schedules delivery of [Sys.sigalrm] after [secs] seconds ([0] cancels any pending alarm).
    @param secs Delay in whole seconds before [SIGALRM] ([0] disarms the alarm).
    @return Remaining whole seconds on any previously scheduled alarm ([0] if none). *)
val alarm : int -> int

(** [sleep secs] suspends the calling thread for [secs] whole seconds.
    @param secs Non-negative sleep duration in whole seconds. *)
val sleep : int -> unit

(** [sleepf secs] suspends the calling thread for fractional [secs] seconds.
    @param secs Non-negative sleep duration in fractional seconds. *)
val sleepf : float -> unit

(** [utimes path atime mtime] updates access time [atime] and modification time [mtime] on [path]
    (setting both to current wall time when [atime = 0.0 && mtime = 0.0]).
    @param path Target file path.
    @param atime New access timestamp in epoch seconds.
    @param mtime New modification timestamp in epoch seconds. *)
val utimes : string -> float -> float -> unit

(** Cumulative user and system CPU times in seconds for the calling process and waited children. *)
type process_times = {
  tms_utime : float;
  tms_stime : float;
  tms_cutime : float;
  tms_cstime : float;
}

(** [times ()] queries cumulative user and kernel CPU accounting times.
    @return Populated {!process_times} record. *)
val times : unit -> process_times

(** Interval timer clock domain selector for {!getitimer} and {!setitimer}. *)
type interval_timer =
  | ITIMER_REAL
  | ITIMER_VIRTUAL
  | ITIMER_PROF

(** Interval timer period and remaining countdown in fractional seconds. *)
type interval_timer_status = {
  it_interval : float;
  it_value : float;
}

(** [getitimer timer] reads the current reload interval and remaining countdown of [timer].
    @param timer Clock domain ({!ITIMER_REAL}, {!ITIMER_VIRTUAL}, or {!ITIMER_PROF}).
    @return Current {!interval_timer_status} of [timer]. *)
val getitimer : interval_timer -> interval_timer_status

(** [setitimer timer status] arms or disarms [timer] with [status] and returns its previous state.
    @param timer Clock domain ({!ITIMER_REAL}, {!ITIMER_VIRTUAL}, or {!ITIMER_PROF}).
    @param status Desired reload interval and initial countdown ([it_value = 0.0] disarms).
    @return Previous {!interval_timer_status} prior to the update. *)
val setitimer : interval_timer -> interval_timer_status -> interval_timer_status

(** [getuid ()] returns the real user ID of the calling process.
    @return Real numeric user ID. *)
val getuid : unit -> int

(** [geteuid ()] returns the effective user ID of the calling process.
    @return Effective numeric user ID. *)
val geteuid : unit -> int

(** [setuid uid] sets the user ID of the calling process to [uid].
    @param uid Target numeric user ID. *)
val setuid : int -> unit

(** [getgid ()] returns the real group ID of the calling process.
    @return Real numeric group ID. *)
val getgid : unit -> int

(** [getegid ()] returns the effective group ID of the calling process.
    @return Effective numeric group ID. *)
val getegid : unit -> int

(** [setgid gid] sets the group ID of the calling process to [gid].
    @param gid Target numeric group ID. *)
val setgid : int -> unit

(** [getgroups ()] returns the supplementary group IDs of the calling process.
    @return Array of numeric group IDs. *)
val getgroups : unit -> int array

(** [initgroups user gid] initializes the process supplementary group access list for [user]
    including base group [gid].
    @param user Login username whose group memberships are loaded.
    @param gid Additional base numeric group ID included in the group list. *)
val initgroups : string -> int -> unit

(** [setsid ()] creates a new session and process group with the calling process as leader.
    @return New session ID. *)
val setsid : unit -> int

(** User account entry from the system password database ([/etc/passwd]). *)
type passwd_entry = {
  pw_name : string;
  pw_passwd : string;
  pw_uid : int;
  pw_gid : int;
  pw_gecos : string;
  pw_dir : string;
  pw_shell : string;
}

(** Group entry from the system group database ([/etc/group]). *)
type group_entry = {
  gr_name : string;
  gr_passwd : string;
  gr_gid : int;
  gr_mem : string array;
}

(** [getlogin ()] returns the login username associated with the controlling terminal or session.
    @return Login username string. *)
val getlogin : unit -> string

(** [getpwnam name] looks up user password database entry [name], raising [Not_found] if absent.
    @param name Login username to query.
    @return Matching {!passwd_entry}. *)
val getpwnam : string -> passwd_entry

(** [getgrnam name] looks up group database entry [name], raising [Not_found] if absent.
    @param name Group name to query.
    @return Matching {!group_entry}. *)
val getgrnam : string -> group_entry

(** [getpwuid uid] looks up the user password database entry for numeric [uid], raising [Not_found] if absent.
    @param uid Numeric user ID to query.
    @return Matching {!passwd_entry}. *)
val getpwuid : int -> passwd_entry

(** [getgrgid gid] looks up the group database entry for numeric [gid], raising [Not_found] if absent.
    @param gid Numeric group ID to query.
    @return Matching {!group_entry}. *)
val getgrgid : int -> group_entry

(** Abstract IPv4 (4-byte) or IPv6 (16-byte) network address in network byte order. *)
type inet_addr

(** [inet_addr_of_string s] parses dotted-quad IPv4 or colon-hex IPv6 literal [s], raising [Failure] if malformed.
    @param s Textual IPv4 or IPv6 address literal.
    @return Parsed {!inet_addr}. *)
val inet_addr_of_string : string -> inet_addr

(** [string_of_inet_addr addr] formats [addr] in canonical textual IPv4 or IPv6 notation.
    @param addr Network address value.
    @return Canonical textual representation of [addr]. *)
val string_of_inet_addr : inet_addr -> string

(** Wildcard IPv4 address ([0.0.0.0]). *)
val inet_addr_any : inet_addr

(** Loopback IPv4 address ([127.0.0.1]). *)
val inet_addr_loopback : inet_addr

(** Wildcard IPv6 address ([::]). *)
val inet6_addr_any : inet_addr

(** Loopback IPv6 address ([::1]). *)
val inet6_addr_loopback : inet_addr

(** [is_inet6_addr addr] reports whether [addr] is a 128-bit IPv6 address.
    @param addr Network address to inspect.
    @return [true] for IPv6 addresses, [false] for IPv4 addresses. *)
val is_inet6_addr : inet_addr -> bool

(** Socket protocol/address family ({!PF_UNIX}, {!PF_INET}, {!PF_INET6}). *)
type socket_domain =
  | PF_UNIX
  | PF_INET
  | PF_INET6

(** Socket communication semantics ({!SOCK_STREAM}, {!SOCK_DGRAM}, {!SOCK_RAW}, {!SOCK_SEQPACKET}). *)
type socket_type =
  | SOCK_STREAM
  | SOCK_DGRAM
  | SOCK_RAW
  | SOCK_SEQPACKET

(** Socket endpoint address ({!ADDR_UNIX} path or {!ADDR_INET} [(ip, port)]). *)
type sockaddr =
  | ADDR_UNIX of string
  | ADDR_INET of inet_addr * int

(** [socket ?cloexec dom typ proto] creates an unbound socket endpoint.
    @param cloexec Optional close-on-exec flag applied to the socket (defaults to [true]).
    @param dom Protocol family ({!PF_UNIX}, {!PF_INET}, or {!PF_INET6}).
    @param typ Socket communication type.
    @param proto Transport protocol number ([0] selects family default).
    @return Newly created socket {!file_descr}. *)
val socket : ?cloexec:bool -> socket_domain -> socket_type -> int -> file_descr

(** [domain_of_sockaddr sa] derives the {!socket_domain} corresponding to endpoint [sa].
    @param sa Socket endpoint address.
    @return Matching {!socket_domain}. *)
val domain_of_sockaddr : sockaddr -> socket_domain

(** [socketpair ?cloexec dom typ proto] creates an unnamed pair of connected sockets.
    @param cloexec Optional close-on-exec flag applied to both sockets (defaults to [true]).
    @param dom Protocol family (typically {!PF_UNIX}).
    @param typ Socket communication type.
    @param proto Transport protocol number ([0] for default).
    @return Connected descriptor pair [(fd1, fd2)]. *)
val socketpair :
  ?cloexec:bool -> socket_domain -> socket_type -> int -> file_descr * file_descr

(** [accept ?cloexec sock] accepts an incoming connection on listening socket [sock].
    @param cloexec Optional close-on-exec flag applied to the accepted descriptor (defaults to [true]).
    @param sock Passive listening socket descriptor.
    @return Pair [(client_fd, peer_addr)] for the accepted connection. *)
val accept : ?cloexec:bool -> file_descr -> file_descr * sockaddr

(** [bind sock addr] assigns local endpoint address [addr] to [sock].
    @param sock Unbound socket descriptor.
    @param addr Local {!sockaddr} to bind. *)
val bind : file_descr -> sockaddr -> unit

(** [connect sock addr] initiates a connection on [sock] to remote address [addr].
    @param sock Socket descriptor.
    @param addr Remote peer {!sockaddr}. *)
val connect : file_descr -> sockaddr -> unit

(** [listen sock backlog] marks [sock] passive with pending-connection queue limit [backlog].
    @param sock Bound stream/seqpacket socket descriptor.
    @param backlog Maximum pending connection queue length. *)
val listen : file_descr -> int -> unit

(** Half-duplex or full-duplex shutdown direction for {!shutdown}. *)
type shutdown_command =
  | SHUTDOWN_RECEIVE
  | SHUTDOWN_SEND
  | SHUTDOWN_ALL

(** [shutdown sock cmd] disables receive and/or send directions on connected socket [sock].
    @param sock Connected socket descriptor.
    @param cmd Shutdown direction ({!SHUTDOWN_RECEIVE}, {!SHUTDOWN_SEND}, or {!SHUTDOWN_ALL}). *)
val shutdown : file_descr -> shutdown_command -> unit

(** [getsockname sock] returns the local {!sockaddr} currently bound to [sock].
    @param sock Bound socket descriptor.
    @return Local {!sockaddr} of [sock]. *)
val getsockname : file_descr -> sockaddr

(** [getpeername sock] returns the remote peer {!sockaddr} connected to [sock].
    @param sock Connected socket descriptor.
    @return Remote peer {!sockaddr}. *)
val getpeername : file_descr -> sockaddr

(** Per-message transmission/reception flags for {!recv}, {!recvfrom}, {!send}, and {!sendto}. *)
type msg_flag =
  | MSG_OOB
  | MSG_DONTROUTE
  | MSG_PEEK

(** [recv sock buf pos len flags] receives up to [len] bytes from connected socket [sock] into [buf] at [pos].
    @param sock Connected socket descriptor.
    @param buf Destination byte buffer.
    @param pos Starting byte offset inside [buf].
    @param len Maximum number of bytes to receive.
    @param flags Per-call {!msg_flag} modifiers.
    @return Number of bytes received ([0] on orderly peer shutdown). *)
val recv : file_descr -> bytes -> int -> int -> msg_flag list -> int

(** [recvfrom sock buf pos len flags] receives a datagram into [buf] at [pos] and captures its sender address.
    @param sock Socket descriptor.
    @param buf Destination byte buffer.
    @param pos Starting byte offset inside [buf].
    @param len Maximum number of bytes to receive.
    @param flags Per-call {!msg_flag} modifiers.
    @return Pair [(bytes_read, sender_addr)]. *)
val recvfrom : file_descr -> bytes -> int -> int -> msg_flag list -> int * sockaddr

(** [send sock buf pos len flags] transmits [len] bytes from [buf] at [pos] on connected socket [sock].
    @param sock Connected socket descriptor.
    @param buf Source byte buffer.
    @param pos Starting byte offset inside [buf].
    @param len Number of bytes to send.
    @param flags Per-call {!msg_flag} modifiers.
    @return Number of bytes sent. *)
val send : file_descr -> bytes -> int -> int -> msg_flag list -> int

(** [send_substring sock str pos len flags] transmits [len] bytes from string [str] at [pos] on [sock].
    @param sock Connected socket descriptor.
    @param str Source string.
    @param pos Starting byte offset inside [str].
    @param len Number of bytes to send.
    @param flags Per-call {!msg_flag} modifiers.
    @return Number of bytes sent. *)
val send_substring : file_descr -> string -> int -> int -> msg_flag list -> int

(** [sendto sock buf pos len flags dest] transmits a datagram from [buf] at [pos] to [dest].
    @param sock Socket descriptor.
    @param buf Source byte buffer.
    @param pos Starting byte offset inside [buf].
    @param len Number of bytes to send.
    @param flags Per-call {!msg_flag} modifiers.
    @param dest Destination {!sockaddr}.
    @return Number of bytes sent. *)
val sendto : file_descr -> bytes -> int -> int -> msg_flag list -> sockaddr -> int

(** [sendto_substring sock str pos len flags dest] transmits string slice [str] at [pos] of length [len] to [dest].
    @param sock Socket descriptor.
    @param str Source string.
    @param pos Starting byte offset inside [str].
    @param len Number of bytes to send.
    @param flags Per-call {!msg_flag} modifiers.
    @param dest Destination {!sockaddr}.
    @return Number of bytes sent. *)
val sendto_substring : file_descr -> string -> int -> int -> msg_flag list -> sockaddr -> int

(** Boolean socket options queried by {!getsockopt} and mutated by {!setsockopt}. *)
type socket_bool_option =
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

(** Integer-valued socket options queried by {!getsockopt_int} and mutated by {!setsockopt_int}. *)
type socket_int_option =
  | SO_SNDBUF
  | SO_RCVBUF
  | SO_ERROR
  | SO_TYPE
  | SO_RCVLOWAT
  | SO_SNDLOWAT

(** Optional-integer socket options ([int option]) queried by {!getsockopt_optint} and mutated by {!setsockopt_optint}. *)
type socket_optint_option =
  | SO_LINGER

(** Floating-point timeout socket options (in seconds) queried by {!getsockopt_float} and mutated by {!setsockopt_float}. *)
type socket_float_option =
  | SO_RCVTIMEO
  | SO_SNDTIMEO

(** [getsockopt sock opt] queries boolean socket option [opt] on [sock].
    @param sock Socket descriptor.
    @param opt Boolean option selector.
    @return Current boolean setting of [opt]. *)
val getsockopt : file_descr -> socket_bool_option -> bool

(** [setsockopt sock opt v] updates boolean socket option [opt] to [v] on [sock].
    @param sock Socket descriptor.
    @param opt Boolean option selector.
    @param v Desired boolean value. *)
val setsockopt : file_descr -> socket_bool_option -> bool -> unit

(** [getsockopt_int sock opt] queries integer socket option [opt] on [sock].
    @param sock Socket descriptor.
    @param opt Integer option selector.
    @return Current integer value of [opt]. *)
val getsockopt_int : file_descr -> socket_int_option -> int

(** [setsockopt_int sock opt v] sets integer socket option [opt] to [v] on [sock].
    @param sock Socket descriptor.
    @param opt Integer option selector.
    @param v Desired integer value. *)
val setsockopt_int : file_descr -> socket_int_option -> int -> unit

(** [getsockopt_optint sock opt] queries optional-integer socket option [opt] (such as {!SO_LINGER}) on [sock].
    @param sock Socket descriptor.
    @param opt Optional-integer option selector.
    @return [Some value] when enabled, or [None] when disabled. *)
val getsockopt_optint : file_descr -> socket_optint_option -> int option

(** [setsockopt_optint sock opt v] sets optional-integer socket option [opt] to [v] on [sock].
    @param sock Socket descriptor.
    @param opt Optional-integer option selector.
    @param v [Some seconds] to enable, or [None] to disable. *)
val setsockopt_optint : file_descr -> socket_optint_option -> int option -> unit

(** [getsockopt_float sock opt] queries timeout socket option [opt] (in seconds) on [sock].
    @param sock Socket descriptor.
    @param opt Timeout option selector ({!SO_RCVTIMEO} or {!SO_SNDTIMEO}).
    @return Timeout duration in seconds ([0.0] when disabled). *)
val getsockopt_float : file_descr -> socket_float_option -> float

(** [setsockopt_float sock opt v] sets timeout socket option [opt] to [v] seconds on [sock].
    @param sock Socket descriptor.
    @param opt Timeout option selector ({!SO_RCVTIMEO} or {!SO_SNDTIMEO}).
    @param v Timeout duration in seconds ([0.0] disables timeout). *)
val setsockopt_float : file_descr -> socket_float_option -> float -> unit

(** [getsockopt_error sock] extracts and clears any pending asynchronous [SO_ERROR] on [sock].
    @param sock Socket descriptor.
    @return [Some err] if an asynchronous socket error was pending, or [None] if clean. *)
val getsockopt_error : file_descr -> error option

(** Host database record returned by {!gethostbyname} and {!gethostbyaddr}. *)
type host_entry = {
  h_name : string;
  h_aliases : string array;
  h_addrtype : socket_domain;
  h_addr_list : inet_addr array;
}

(** Protocol database record returned by {!getprotobyname} and {!getprotobynumber}. *)
type protocol_entry = {
  p_name : string;
  p_aliases : string array;
  p_proto : int;
}

(** Service database record returned by {!getservbyname} and {!getservbyport}. *)
type service_entry = {
  s_name : string;
  s_aliases : string array;
  s_port : int;
  s_proto : string;
}

(** [gethostname ()] returns the network host name of the local machine.
    @return Local host name string. *)
val gethostname : unit -> string

(** [gethostbyname name] resolves host [name] into a {!host_entry}, raising [Not_found] on lookup failure.
    @param name Host name or numeric IP string.
    @return Resolved {!host_entry}. *)
val gethostbyname : string -> host_entry

(** [gethostbyaddr addr] performs reverse resolution on [addr], raising [Not_found] when unresolvable.
    @param addr IPv4 or IPv6 {!inet_addr} to reverse-resolve.
    @return Resolved {!host_entry}. *)
val gethostbyaddr : inet_addr -> host_entry

(** [getprotobyname name] queries protocol entry [name] (e.g. ["tcp"]), raising [Not_found] if absent.
    @param name Canonical or alias protocol name.
    @return Matching {!protocol_entry}. *)
val getprotobyname : string -> protocol_entry

(** [getprotobynumber proto] queries protocol number [proto] (e.g. [6] for TCP), raising [Not_found] if absent.
    @param proto Numeric IP protocol identifier.
    @return Matching {!protocol_entry}. *)
val getprotobynumber : int -> protocol_entry

(** [getservbyname name proto] looks up network service [name] for transport [proto] ([""] for any),
    raising [Not_found] if absent.
    @param name Service name (e.g. ["ssh"] or ["http"]).
    @param proto Protocol filter (e.g. ["tcp"], ["udp"], or [""]).
    @return Matching {!service_entry} with host-order port number. *)
val getservbyname : string -> string -> service_entry

(** [getservbyport port proto] looks up network service on host-order [port] for transport [proto]
    ([""] for any), raising [Not_found] if absent.
    @param port Host-order TCP/UDP port number.
    @param proto Protocol filter (e.g. ["tcp"], ["udp"], or [""]).
    @return Matching {!service_entry}. *)
val getservbyport : int -> string -> service_entry

(** Protocol-independent address resolution entry returned by {!getaddrinfo}. *)
type addr_info = {
  ai_family : socket_domain;
  ai_socktype : socket_type;
  ai_protocol : int;
  ai_addr : sockaddr;
  ai_canonname : string;
}

(** Resolution filter options passed to {!getaddrinfo}. *)
type getaddrinfo_option =
  | AI_FAMILY of socket_domain
  | AI_SOCKTYPE of socket_type
  | AI_PROTOCOL of int
  | AI_NUMERICHOST
  | AI_CANONNAME
  | AI_PASSIVE

(** [getaddrinfo host service opts] resolves [host] and [service] into matching socket endpoints.
    @param host Host name, numeric IP literal, or [""].
    @param service Service name, decimal port string, or [""].
    @param opts Filtering hints from {!getaddrinfo_option}.
    @return List of resolved {!addr_info} entries ([[]] if unresolvable). *)
val getaddrinfo : string -> string -> getaddrinfo_option list -> addr_info list

(** Reverse name/service resolution result returned by {!getnameinfo}. *)
type name_info = {
  ni_hostname : string;
  ni_service : string;
}

(** Formatting and lookup flags passed to {!getnameinfo}. *)
type getnameinfo_option =
  | NI_NOFQDN
  | NI_NUMERICHOST
  | NI_NAMEREQD
  | NI_NUMERICSERV
  | NI_DGRAM

(** [getnameinfo addr opts] converts socket address [addr] into host and service strings,
    raising [Not_found] on lookup failure.
    @param addr Socket address to reverse-resolve.
    @param opts Formatting flags from {!getnameinfo_option}.
    @return Resolved {!name_info} record. *)
val getnameinfo : sockaddr -> getnameinfo_option list -> name_info

(** POSIX [termios] terminal line-discipline, baud-rate, and control-character configuration
    (38 mutable fields matching OCaml 5.5 [Unix.terminal_io]). *)
type terminal_io = {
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

(** Timing mode controlling when {!tcsetattr} applies new terminal attributes. *)
type setattr_when =
  | TCSANOW
  | TCSADRAIN
  | TCSAFLUSH

(** [tcgetattr fd] reads the current [termios] terminal attributes of [fd].
    @param fd Open terminal file descriptor.
    @return Snapshot {!terminal_io} record. *)
val tcgetattr : file_descr -> terminal_io

(** [tcsetattr fd when_mode tio] applies terminal attributes [tio] to [fd] according to [when_mode].
    @param fd Open terminal file descriptor.
    @param when_mode Timing policy ({!TCSANOW}, {!TCSADRAIN}, or {!TCSAFLUSH}).
    @param tio Desired {!terminal_io} settings. *)
val tcsetattr : file_descr -> setattr_when -> terminal_io -> unit

(** [tcsendbreak fd duration] transmits a continuous stream of zero-valued bits on [fd].
    @param fd Open terminal file descriptor.
    @param duration Break duration ([0] transmits for 0.25–0.5 seconds per POSIX). *)
val tcsendbreak : file_descr -> int -> unit

(** [tcdrain fd] blocks until all output written to terminal [fd] has been transmitted.
    @param fd Open terminal file descriptor. *)
val tcdrain : file_descr -> unit

(** Queue selector for {!tcflush} discarding unread input and/or unwritten output. *)
type flush_queue =
  | TCIFLUSH
  | TCOFLUSH
  | TCIOFLUSH

(** [tcflush fd queue] discards queued terminal data on [fd] selected by [queue].
    @param fd Open terminal file descriptor.
    @param queue Buffer selector ({!TCIFLUSH}, {!TCOFLUSH}, or {!TCIOFLUSH}). *)
val tcflush : file_descr -> flush_queue -> unit

(** Software/hardware flow-control action for {!tcflow}. *)
type flow_action =
  | TCOOFF
  | TCOON
  | TCIOFF
  | TCION

(** [tcflow fd action] suspends or restarts transmission/reception on terminal [fd].
    @param fd Open terminal file descriptor.
    @param action Flow-control command ({!TCOOFF}, {!TCOON}, {!TCIOFF}, or {!TCION}). *)
val tcflow : file_descr -> flow_action -> unit
