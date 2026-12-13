(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 companion system library module: [Unix] — POSIX file descriptors,
    processes, pipes, sockets, signals, [stat], [gettimeofday], and [OSEC-2026-22]-hardened [map_file]. *)

(** Portable POSIX/OS error codes carried by [Unix_error]. *)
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

(** Raised by [Unix] system calls as `Unix_error (err, syscall_name, arg)`. *)
exception Unix_error of error * string * string

(** [error_message err] returns a human-readable OS description of [err]. *)
val error_message : error -> string

(** [handle_unix_error fn x] evaluates [fn x], printing any uncaught [Unix_error] to [stderr]
    and exiting with status `2`. *)
val handle_unix_error : ('a -> 'b) -> 'a -> 'b

(** [environment ()] returns `"KEY=VALUE"` bindings of the current process environment. *)
val environment : unit -> string array

(** [unsafe_environment ()] returns the process environment array without defensive copying. *)
val unsafe_environment : unit -> string array

(** [getenv name] looks up environment variable [name] or raises [Not_found]. *)
val getenv : string -> string

(** [putenv name value] sets `name=value` in the current process environment. *)
val putenv : string -> string -> unit

(** [unsetenv name] removes environment variable [name] from the current process environment. *)
val unsetenv : string -> unit

(** Termination or stop status reported by [waitpid] and [close_process*]. *)
type process_status =
  | WEXITED of int
  | WSIGNALED of int
  | WSTOPPED of int

(** Flags modifying [waitpid] blocking behavior. *)
type wait_flag =
  | WNOHANG
  | WUNTRACED

(** [execv prog args] replaces the current process image with [prog] and argument vector [args]. *)
val execv : string -> string array -> 'a

(** [execve prog args env] replaces the current process image with explicit [env]. *)
val execve : string -> string array -> string array -> 'a

(** [execvp prog args] searches `PATH` for [prog] and replaces the current process image. *)
val execvp : string -> string array -> 'a

(** [execvpe prog args env] searches `PATH` for [prog] and replaces the process image with [env]. *)
val execvpe : string -> string array -> string array -> 'a

(** [fork ()] duplicates the single-domain calling process (`0` in child, child PID in parent). *)
val fork : unit -> int

(** [wait ()] waits for any child process and returns [(pid, status)]. *)
val wait : unit -> int * process_status

(** [waitpid flags pid] waits for child process [pid] (`-1` for any) with [flags]. *)
val waitpid : wait_flag list -> int -> int * process_status

(** [system cmd] executes [cmd] through `/bin/sh -c` and returns its [process_status]. *)
val system : string -> process_status

(** [exit code] flushes standard channels and terminates the process with [code] (`_exit` via [_exit]). *)
val _exit : int -> 'a

(** [getpid ()] returns the process identifier of the calling process. *)
val getpid : unit -> int

(** [getppid ()] returns the parent process identifier of the calling process. *)
val getppid : unit -> int

(** [nice inc] adjusts process scheduling priority by [inc] and returns the new nice value. *)
val nice : int -> int

(** Abstract OS file descriptor handle (`int` on POSIX, `HANDLE` wrapper on Win32). *)
type file_descr = [ `Unix_file_descr of int ]

(** Standard input descriptor (`0`). *)
val stdin : file_descr

(** Standard output descriptor (`1`). *)
val stdout : file_descr

(** Standard error descriptor (`2`). *)
val stderr : file_descr

(** Flags passed to [openfile]. *)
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

(** POSIX octal file permission bitmask (`int`). *)
type file_perm = int

(** [openfile path flags perm] opens or creates [path] and returns its [file_descr]. *)
val openfile : string -> open_flag list -> file_perm -> file_descr

(** [close fd] closes file descriptor [fd]. *)
val close : file_descr -> unit

(** [fsync fd] flushes kernel page-cache buffers for [fd] to stable storage. *)
val fsync : file_descr -> unit

(** [read fd buf pos len] reads up to [len] bytes from [fd] into `buf[pos .. pos + len - 1]`. *)
val read : file_descr -> bytes -> int -> int -> int

(** [write fd buf pos len] writes `buf[pos .. pos + len - 1]` to [fd], retrying partial writes. *)
val write : file_descr -> bytes -> int -> int -> int

(** [single_write fd buf pos len] performs a single un-retried OS write call on [fd]. *)
val single_write : file_descr -> bytes -> int -> int -> int

(** [write_substring fd str pos len] writes `str[pos .. pos + len - 1]` to [fd]. *)
val write_substring : file_descr -> string -> int -> int -> int

(** [single_write_substring fd str pos len] performs one OS write of `str[pos .. pos + len - 1]`. *)
val single_write_substring : file_descr -> string -> int -> int -> int

(** [in_channel_of_descr fd] wraps [fd] in a buffered [Stdlib.in_channel]. *)
val in_channel_of_descr : file_descr -> Stdlib.in_channel

(** [out_channel_of_descr fd] wraps [fd] in a buffered [Stdlib.out_channel]. *)
val out_channel_of_descr : file_descr -> Stdlib.out_channel

(** [descr_of_in_channel ic] extracts the underlying [file_descr] of [ic]. *)
val descr_of_in_channel : Stdlib.in_channel -> file_descr

(** [descr_of_out_channel oc] extracts the underlying [file_descr] of [oc]. *)
val descr_of_out_channel : Stdlib.out_channel -> file_descr

(** Anchor origin for [lseek]. *)
type seek_command = [ `Unix_seek_command of int ] =
  | SEEK_SET
  | SEEK_CUR
  | SEEK_END

(** [lseek fd ofs cmd] repositions [fd] and returns the resulting byte offset. *)
val lseek : file_descr -> int -> seek_command -> int

(** [truncate path len] resizes file [path] to [len] bytes. *)
val truncate : string -> int -> unit

(** [ftruncate fd len] resizes open file [fd] to [len] bytes. *)
val ftruncate : file_descr -> int -> unit

(** Classification of filesystem inode entries. *)
type file_kind = [ `Unix_file_kind of int ] =
  | S_REG
  | S_DIR
  | S_CHR
  | S_BLK
  | S_LNK
  | S_FIFO
  | S_SOCK

(** Metadata returned by [stat], [lstat], and [fstat]. *)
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

(** [stat path] queries metadata of [path] (following symlinks). *)
val stat : string -> stats

(** [lstat path] queries metadata of [path] without following symlinks. *)
val lstat : string -> stats

(** [fstat fd] queries metadata of open descriptor [fd]. *)
val fstat : file_descr -> stats

(** [isatty fd] tests whether [fd] refers to a terminal device. *)
val isatty : file_descr -> bool

(** 64-bit file offset and size operations (`int64` sizes on all platforms). *)
module rec LargeFile : sig
  (** [lseek fd ofs cmd] repositions [fd] using a 64-bit offset. *)
  val lseek : file_descr -> int64 -> seek_command -> int64

  (** [truncate path len] resizes [path] to 64-bit [len]. *)
  val truncate : string -> int64 -> unit

  (** [ftruncate fd len] resizes [fd] to 64-bit [len]. *)
  val ftruncate : file_descr -> int64 -> unit

  (** 64-bit file metadata record (`st_size : int64`). *)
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

  (** [stat path] returns 64-bit metadata of [path]. *)
  val stat : string -> stats

  (** [lstat path] returns 64-bit metadata of [path] without following symlinks. *)
  val lstat : string -> stats

  (** [fstat fd] returns 64-bit metadata of [fd]. *)
  val fstat : file_descr -> stats
end

(** [map_file fd ?pos kind layout shared dims] memory-maps [fd] into a [Bigarray.Genarray.t]
    while enforcing OCaml 5.5.2 [OSEC-2026-22] checked dimension-product, auto-dimension
    division, and `pos + byte_len` 64-bit overflow validation prior to OS `mmap`.
    @param fd Open file descriptor to map.
    @param pos Starting byte offset inside [fd] (defaults to `0L`, must be `>= 0L`).
    @param kind Element scalar kind.
    @param layout Memory layout (`c_layout` or `fortran_layout`).
    @param shared Whether mutations write back to the underlying file (`MAP_SHARED`).
    @param dims Dimension extents (at most one `-1` extent inferred from remaining file size).
    @return Memory-mapped [Bigarray.Genarray.t].
    @raise Invalid_argument if rank `> 16`, `pos < 0L`, dimensions are invalid, or the
           dimension/byte-size product overflows (`OSEC-2026-22`). *)
val map_file :
  file_descr ->
  ?pos:int64 ->
  [ `Ba_kind of 'a * 'b ] ->
  [ `Ba_layout of 'c ] ->
  bool ->
  int array ->
  [ `Ba_genarray of 'a * 'b * 'c ]

(** [unlink path] removes filesystem link [path]. *)
val unlink : string -> unit

(** [rename src dst] renames [src] to [dst]. *)
val rename : string -> string -> unit

(** [link ?follow src dst] creates hard link [dst] pointing to [src]. *)
val link : ?follow:bool -> string -> string -> unit

(** [symlink ?to_dir target link_path] creates symbolic link [link_path] -> [target]. *)
val symlink : ?to_dir:bool -> string -> string -> unit

(** [readlink path] reads the target string of symbolic link [path]. *)
val readlink : string -> string

(** [realpath path] resolves all symbolic links and relative components of [path] to its canonical absolute path. *)
val realpath : string -> string

(** [has_symlink ()] reports whether the host OS supports symbolic links. *)
val has_symlink : unit -> bool

(** [chmod path perm] changes permission bits of [path] to [perm]. *)
val chmod : string -> file_perm -> unit

(** [fchmod fd perm] changes permission bits of open descriptor [fd] to [perm]. *)
val fchmod : file_descr -> file_perm -> unit

(** [chown path uid gid] changes owner and group of [path]. *)
val chown : string -> int -> int -> unit

(** [fchown fd uid gid] changes owner and group of [fd]. *)
val fchown : file_descr -> int -> int -> unit

(** [umask mask] sets the file-creation mask and returns the previous mask. *)
val umask : int -> int

(** Access permission flags passed to [access]. *)
type access_permission =
  | R_OK
  | W_OK
  | X_OK
  | F_OK

(** [access path perms] checks whether the calling process holds [perms] on [path]. *)
val access : string -> access_permission list -> unit

(** [dup ?cloexec fd] duplicates file descriptor [fd]. *)
val dup : ?cloexec:bool -> file_descr -> file_descr

(** [dup2 ?cloexec src dst] duplicates [src] onto descriptor number [dst]. *)
val dup2 : ?cloexec:bool -> file_descr -> file_descr -> unit

(** [set_nonblock fd] enables `O_NONBLOCK` on [fd]. *)
val set_nonblock : file_descr -> unit

(** [clear_nonblock fd] clears `O_NONBLOCK` on [fd]. *)
val clear_nonblock : file_descr -> unit

(** [set_close_on_exec fd] enables `FD_CLOEXEC` on [fd]. *)
val set_close_on_exec : file_descr -> unit

(** [clear_close_on_exec fd] clears `FD_CLOEXEC` on [fd]. *)
val clear_close_on_exec : file_descr -> unit

(** [mkdir path perm] creates directory [path] with permissions [perm]. *)
val mkdir : string -> file_perm -> unit

(** [rmdir path] removes empty directory [path]. *)
val rmdir : string -> unit

(** [chdir path] changes the current working directory to [path]. *)
val chdir : string -> unit

(** [getcwd ()] returns the current working directory path. *)
val getcwd : unit -> string

(** Handle to an open directory stream. *)
type dir_handle

(** [opendir path] opens directory stream [path]. *)
val opendir : string -> dir_handle

(** [readdir dh] reads the next entry from [dh] or raises [End_of_file]. *)
val readdir : dir_handle -> string

(** [rewinddir dh] rewinds directory stream [dh] to the beginning. *)
val rewinddir : dir_handle -> unit

(** [closedir dh] closes directory stream [dh]. *)
val closedir : dir_handle -> unit

(** [pipe ?cloexec ()] creates an anonymous unidirectional pipe `(read_fd, write_fd)`. *)
val pipe : ?cloexec:bool -> unit -> file_descr * file_descr

(** [mkfifo path perm] creates named FIFO special file [path]. *)
val mkfifo : string -> file_perm -> unit

(** [create_process prog args stdin_fd stdout_fd stderr_fd] spawns [prog] directly without a shell. *)
val create_process :
  string -> string array -> file_descr -> file_descr -> file_descr -> int

(** [create_process_env prog args env stdin_fd stdout_fd stderr_fd] spawns [prog] with [env]. *)
val create_process_env :
  string -> string array -> string array -> file_descr -> file_descr -> file_descr -> int

(** [open_process_in cmd] runs [cmd] under `/bin/sh` and returns its stdout channel. *)
val open_process_in : string -> Stdlib.in_channel

(** [open_process_out cmd] runs [cmd] under `/bin/sh` and returns its stdin channel. *)
val open_process_out : string -> Stdlib.out_channel

(** [open_process cmd] runs [cmd] and returns `(from_child, to_child)`. *)
val open_process : string -> Stdlib.in_channel * Stdlib.out_channel

(** [open_process_args_in prog args] spawns [prog] directly and returns its stdout channel. *)
val open_process_args_in : string -> string array -> Stdlib.in_channel

(** [open_process_args_out prog args] spawns [prog] directly and returns its stdin channel. *)
val open_process_args_out : string -> string array -> Stdlib.out_channel

(** [close_process_in ic] closes [ic] and waits for the associated child process. *)
val close_process_in : Stdlib.in_channel -> process_status

(** [close_process_out oc] closes [oc] and waits for the associated child process. *)
val close_process_out : Stdlib.out_channel -> process_status

(** [close_process (ic, oc)] closes both channels and waits for the child process. *)
val close_process : Stdlib.in_channel * Stdlib.out_channel -> process_status

(** [select rfds wfds efds timeout] polls descriptor readiness up to [timeout] seconds (`< 0.0` unbounded). *)
val select :
  file_descr list ->
  file_descr list ->
  file_descr list ->
  float ->
  file_descr list * file_descr list * file_descr list

(** Advisory file-locking commands for [lockf]. *)
type lock_command =
  | F_ULOCK
  | F_LOCK
  | F_TLOCK
  | F_TEST
  | F_RLOCK
  | F_TRLOCK

(** [lockf fd cmd len] applies advisory lock operation [cmd] on [len] bytes from current offset. *)
val lockf : file_descr -> lock_command -> int -> unit

(** [kill pid sig_num] sends OCaml virtual signal [sig_num] to process [pid]. *)
val kill : int -> int -> unit

(** Signal mask manipulation modes for [sigprocmask]. *)
type sigprocmask_command =
  | SIG_SETMASK
  | SIG_BLOCK
  | SIG_UNBLOCK

(** [sigprocmask cmd sigs] updates the thread/domain signal mask and returns the previous mask. *)
val sigprocmask : sigprocmask_command -> int list -> int list

(** [sigpending ()] returns signals currently pending delivery. *)
val sigpending : unit -> int list

(** [pause ()] suspends execution until a signal is delivered. *)
val pause : unit -> unit

(** [time ()] returns current POSIX epoch time in whole seconds. *)
val time : unit -> float

(** [gettimeofday ()] returns current POSIX epoch time with microsecond/nanosecond precision. *)
val gettimeofday : unit -> float

(** Broken-down calendar time record (`gmtime`, `localtime`, `mktime`). *)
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

(** [gmtime t] converts epoch timestamp [t] to UTC [tm]. *)
val gmtime : float -> tm

(** [localtime t] converts epoch timestamp [t] to local-timezone [tm]. *)
val localtime : float -> tm

(** [mktime tm] normalizes local-timezone [tm] and returns `(epoch_seconds, normalized_tm)`. *)
val mktime : tm -> float * tm

(** [sleep secs] suspends the calling thread for [secs] whole seconds. *)
val sleep : int -> unit

(** [sleepf secs] suspends the calling thread for fractional [secs] seconds. *)
val sleepf : float -> unit

(** CPU user/system accounting times for self and waited children. *)
type process_times = {
  tms_utime : float;
  tms_stime : float;
  tms_cutime : float;
  tms_cstime : float;
}

(** [times ()] returns cumulative process CPU times. *)
val times : unit -> process_times

(** [getuid ()] returns real user ID. *)
val getuid : unit -> int

(** [geteuid ()] returns effective user ID. *)
val geteuid : unit -> int

(** [getgid ()] returns real group ID. *)
val getgid : unit -> int

(** [getegid ()] returns effective group ID. *)
val getegid : unit -> int

(** Abstract IPv4 (`4`-byte) or IPv6 (`16`-byte) network address. *)
type inet_addr

(** [inet_addr_of_string s] parses dotted-quad IPv4 or colon-hex IPv6 address [s]. *)
val inet_addr_of_string : string -> inet_addr

(** [string_of_inet_addr addr] formats [addr] in canonical textual notation. *)
val string_of_inet_addr : inet_addr -> string

(** Wildcard IPv4 address (`0.0.0.0`). *)
val inet_addr_any : inet_addr

(** Loopback IPv4 address (`127.0.0.1`). *)
val inet_addr_loopback : inet_addr

(** Wildcard IPv6 address (`::`). *)
val inet6_addr_any : inet_addr

(** Loopback IPv6 address (`::1`). *)
val inet6_addr_loopback : inet_addr

(** [is_inet6_addr addr] reports whether [addr] is a 128-bit IPv6 address. *)
val is_inet6_addr : inet_addr -> bool

(** Socket protocol family (`PF_UNIX`, `PF_INET`, `PF_INET6`). *)
type socket_domain =
  | PF_UNIX
  | PF_INET
  | PF_INET6

(** Socket communication semantics (`SOCK_STREAM`, `SOCK_DGRAM`, `SOCK_RAW`, `SOCK_SEQPACKET`). *)
type socket_type =
  | SOCK_STREAM
  | SOCK_DGRAM
  | SOCK_RAW
  | SOCK_SEQPACKET

(** Socket endpoint address (`ADDR_UNIX path` or `ADDR_INET (ip, port)`). *)
type sockaddr =
  | ADDR_UNIX of string
  | ADDR_INET of inet_addr * int

(** [socket ?cloexec dom typ proto] creates an unbound socket endpoint. *)
val socket : ?cloexec:bool -> socket_domain -> socket_type -> int -> file_descr

(** [domain_of_sockaddr sa] derives the [socket_domain] corresponding to [sa]. *)
val domain_of_sockaddr : sockaddr -> socket_domain

(** [socketpair ?cloexec dom typ proto] creates a connected pair of anonymous sockets. *)
val socketpair :
  ?cloexec:bool -> socket_domain -> socket_type -> int -> file_descr * file_descr

(** [accept ?cloexec sock] accepts a pending connection on listening socket [sock]. *)
val accept : ?cloexec:bool -> file_descr -> file_descr * sockaddr

(** [bind sock addr] binds local address [addr] to [sock]. *)
val bind : file_descr -> sockaddr -> unit

(** [connect sock addr] connects [sock] to remote endpoint [addr]. *)
val connect : file_descr -> sockaddr -> unit

(** [listen sock backlog] marks [sock] passive with queue capacity [backlog]. *)
val listen : file_descr -> int -> unit

(** Half-duplex or full-duplex shutdown direction for [shutdown]. *)
type shutdown_command =
  | SHUTDOWN_RECEIVE
  | SHUTDOWN_SEND
  | SHUTDOWN_ALL

(** [shutdown sock cmd] shuts down receive and/or send halves of connected [sock]. *)
val shutdown : file_descr -> shutdown_command -> unit

(** [getsockname sock] returns the local [sockaddr] bound to [sock]. *)
val getsockname : file_descr -> sockaddr

(** [getpeername sock] returns the remote peer [sockaddr] of connected [sock]. *)
val getpeername : file_descr -> sockaddr

(** Per-message flags passed to [recv], [recvfrom], [send], and [sendto]. *)
type msg_flag =
  | MSG_OOB
  | MSG_DONTROUTE
  | MSG_PEEK

(** [recv sock buf pos len flags] receives up to [len] bytes from connected [sock]. *)
val recv : file_descr -> bytes -> int -> int -> msg_flag list -> int

(** [recvfrom sock buf pos len flags] receives a datagram and sender address from [sock]. *)
val recvfrom : file_descr -> bytes -> int -> int -> msg_flag list -> int * sockaddr

(** [send sock buf pos len flags] sends `buf[pos .. pos + len - 1]` on connected [sock]. *)
val send : file_descr -> bytes -> int -> int -> msg_flag list -> int

(** [send_substring sock str pos len flags] sends `str[pos .. pos + len - 1]` on [sock]. *)
val send_substring : file_descr -> string -> int -> int -> msg_flag list -> int

(** [sendto sock buf pos len flags dest] sends a datagram to [dest]. *)
val sendto : file_descr -> bytes -> int -> int -> msg_flag list -> sockaddr -> int

(** [sendto_substring sock str pos len flags dest] sends string slice datagram to [dest]. *)
val sendto_substring : file_descr -> string -> int -> int -> msg_flag list -> sockaddr -> int

(** Boolean socket options for [getsockopt] / [setsockopt]. *)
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

(** [getsockopt sock opt] queries boolean option [opt] on [sock]. *)
val getsockopt : file_descr -> socket_bool_option -> bool

(** [setsockopt sock opt v] sets boolean option [opt] to [v] on [sock]. *)
val setsockopt : file_descr -> socket_bool_option -> bool -> unit

(** [gethostname ()] returns the local machine's network host name. *)
val gethostname : unit -> string

(** Address resolution entry returned by {!getaddrinfo}. *)
type addr_info = {
  ai_family : socket_domain;
  ai_socktype : socket_type;
  ai_protocol : int;
  ai_addr : sockaddr;
  ai_canonname : string;
}

(** Resolution hint options passed to {!getaddrinfo}. *)
type getaddrinfo_option =
  | AI_FAMILY of socket_domain
  | AI_SOCKTYPE of socket_type
  | AI_PROTOCOL of int
  | AI_NUMERICHOST
  | AI_CANONNAME
  | AI_PASSIVE

(** [getaddrinfo host service opts] resolves [host] and [service] into matching socket endpoints. *)
val getaddrinfo : string -> string -> getaddrinfo_option list -> addr_info list
