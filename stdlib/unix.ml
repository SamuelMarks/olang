(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 companion system library module: [Unix] — POSIX syscall bindings,
    [termios], user/group/network databases, interval timers, typed socket options, domain-safe
    process channels, and [OSEC-2026-22] overflow-hardened [map_file]. *)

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

(** Raised by [Unix] system calls on OS error. *)
exception Unix_error of error * string * string

(** Termination or stop status of a child process. *)
type process_status =
  | WEXITED of int
  | WSIGNALED of int
  | WSTOPPED of int

(** Flags passed to {!waitpid}. *)
type wait_flag =
  | WNOHANG
  | WUNTRACED

(** OS file descriptor ([int] on POSIX, bridged descriptor handle on Win32). *)
type file_descr = int

(** Zero-cost projection from raw integer descriptor to {!file_descr}. *)
external fd_of_int : int -> file_descr = "%identity"

(** Standard input descriptor ([0]). *)
let stdin : file_descr = fd_of_int 0

(** Standard output descriptor ([1]). *)
let stdout : file_descr = fd_of_int 1

(** Standard error descriptor ([2]). *)
let stderr : file_descr = fd_of_int 2

(** Flags passed to {!openfile}. *)
type open_flag =
  | O_RDONLY | O_WRONLY | O_RDWR | O_NONBLOCK | O_APPEND | O_CREAT | O_TRUNC | O_EXCL
  | O_NOCTTY | O_DSYNC | O_SYNC | O_RSYNC | O_SHARE_DELETE | O_CLOEXEC | O_KEEPEXEC

(** POSIX octal permission bitmask. *)
type file_perm = int

(** Anchor origin for {!lseek}. *)
type seek_command =
  | SEEK_SET
  | SEEK_CUR
  | SEEK_END

(** Classification of filesystem inodes. *)
type file_kind =
  | S_REG | S_DIR | S_CHR | S_BLK | S_LNK | S_FIFO | S_SOCK

(** Metadata returned by {!stat}, {!lstat}, and {!fstat}. *)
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

(** Access permission query flags. *)
type access_permission =
  | R_OK | W_OK | X_OK | F_OK

(** Open directory stream handle. *)
type dir_handle

(** Advisory file-locking commands. *)
type lock_command =
  | F_ULOCK | F_LOCK | F_TLOCK | F_TEST | F_RLOCK | F_TRLOCK

(** Signal mask commands. *)
type sigprocmask_command =
  | SIG_SETMASK | SIG_BLOCK | SIG_UNBLOCK

(** Calendar time breakdown. *)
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

(** Process CPU accounting times. *)
type process_times = {
  tms_utime : float;
  tms_stime : float;
  tms_cutime : float;
  tms_cstime : float;
}

(** Interval timer clock domain selector. *)
type interval_timer =
  | ITIMER_REAL
  | ITIMER_VIRTUAL
  | ITIMER_PROF

(** Interval timer reload interval and remaining countdown in fractional seconds. *)
type interval_timer_status = {
  it_interval : float;
  it_value : float;
}

(** User account entry from the password database. *)
type passwd_entry = {
  pw_name : string;
  pw_passwd : string;
  pw_uid : int;
  pw_gid : int;
  pw_gecos : string;
  pw_dir : string;
  pw_shell : string;
}

(** Group entry from the group database. *)
type group_entry = {
  gr_name : string;
  gr_passwd : string;
  gr_gid : int;
  gr_mem : string array;
}

(** Raw 4-byte (IPv4) or 16-byte (IPv6) network byte-order address string. *)
type inet_addr = string

(** Socket protocol families. *)
type socket_domain =
  | PF_UNIX | PF_INET | PF_INET6

(** Socket communication types. *)
type socket_type =
  | SOCK_STREAM | SOCK_DGRAM | SOCK_RAW | SOCK_SEQPACKET

(** Socket endpoint addresses. *)
type sockaddr =
  | ADDR_UNIX of string
  | ADDR_INET of inet_addr * int

(** Half-duplex or full-duplex socket shutdown directions. *)
type shutdown_command =
  | SHUTDOWN_RECEIVE | SHUTDOWN_SEND | SHUTDOWN_ALL

(** Per-message socket flags. *)
type msg_flag =
  | MSG_OOB | MSG_DONTROUTE | MSG_PEEK

(** Boolean socket options. *)
type socket_bool_option =
  | SO_DEBUG | SO_BROADCAST | SO_REUSEADDR | SO_KEEPALIVE | SO_DONTROUTE
  | SO_OOBINLINE | SO_ACCEPTCONN | TCP_NODELAY | IPV6_ONLY | SO_REUSEPORT

(** Integer socket options matching [SOCKOPT_INT_TABLE] ordinals [0..=5] in [olang-rt]. *)
type socket_int_option =
  | SO_SNDBUF
  | SO_RCVBUF
  | SO_ERROR
  | SO_TYPE
  | SO_RCVLOWAT
  | SO_SNDLOWAT

(** Optional-integer socket options ([SO_LINGER]). *)
type socket_optint_option =
  | SO_LINGER

(** Floating-point timeout socket options ([SO_RCVTIMEO], [SO_SNDTIMEO]). *)
type socket_float_option =
  | SO_RCVTIMEO
  | SO_SNDTIMEO

(** Host database entry returned by {!gethostbyname} and {!gethostbyaddr}. *)
type host_entry = {
  h_name : string;
  h_aliases : string array;
  h_addrtype : socket_domain;
  h_addr_list : inet_addr array;
}

(** Protocol database entry returned by {!getprotobyname} and {!getprotobynumber}. *)
type protocol_entry = {
  p_name : string;
  p_aliases : string array;
  p_proto : int;
}

(** Service database entry returned by {!getservbyname} and {!getservbyport}. *)
type service_entry = {
  s_name : string;
  s_aliases : string array;
  s_port : int;
  s_proto : string;
}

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

(** Reverse name/service resolution entry returned by {!getnameinfo}. *)
type name_info = {
  ni_hostname : string;
  ni_service : string;
}

(** Reverse resolution flags passed to {!getnameinfo}. *)
type getnameinfo_option =
  | NI_NOFQDN
  | NI_NUMERICHOST
  | NI_NAMEREQD
  | NI_NUMERICSERV
  | NI_DGRAM

(** Full 38-field POSIX [termios] record matching [OcamlTerminalIoRecord] in [olang-rt]. *)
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

(** Timing mode for {!tcsetattr}. *)
type setattr_when =
  | TCSANOW
  | TCSADRAIN
  | TCSAFLUSH

(** Queue selector for {!tcflush}. *)
type flush_queue =
  | TCIFLUSH
  | TCOFLUSH
  | TCIOFLUSH

(** Flow-control action for {!tcflow}. *)
type flow_action =
  | TCOOFF
  | TCOON
  | TCIOFF
  | TCION

(** ASCII line-feed ([0x0A]). *)
let nl : string = String.make 1 (Char.chr 10)

(** Registers [Unix.Unix_error] with [Callback] at module startup. *)
let () =
  Callback.register_exception "Unix.Unix_error" (Unix_error (E2BIG, "", ""))

(** Formats a POSIX {!error} code into a human-readable string. *)
external error_message : error -> string = "caml_unix_error_message"

(** Returns the raw ["KEY=VALUE"] process environment array. *)
external unsafe_environment : unit -> string array = "caml_unix_environment_unsafe"

(** Updates environment variable [name=value] in the OS environment. *)
external putenv : string -> string -> unit = "caml_unix_putenv"

(** Removes environment variable [name] from the OS environment. *)
external unsetenv : string -> unit = "caml_unix_unsetenv"

(** Replaces the current process image via [execv]. *)
external execv : string -> string array -> 'a = "caml_unix_execv"

(** Replaces the current process image with explicit environment via [execve]. *)
external execve : string -> string array -> string array -> 'a = "caml_unix_execve"

(** Searches [PATH] and replaces the current process image via [execvp]. *)
external execvp : string -> string array -> 'a = "caml_unix_execvp"

(** Searches [PATH] and replaces the current process image with explicit environment via [execvpe]. *)
external execvpe : string -> string array -> string array -> 'a = "caml_unix_execvpe"

(** Duplicates the calling single-domain process via [fork]. *)
external fork : unit -> int = "caml_unix_fork"

(** Waits for any child process via [wait]. *)
external wait : unit -> int * process_status = "caml_unix_wait"

(** Waits for child process [pid] with [wait_flag] options via [waitpid]. *)
external waitpid : wait_flag list -> int -> int * process_status = "caml_unix_waitpid"

(** Terminates the process immediately via [_exit]. *)
external raw_exit : int -> 'a = "caml_unix_exit"

(** Queries the calling process ID. *)
external getpid : unit -> int = "caml_unix_getpid"

(** Queries the parent process ID. *)
external getppid : unit -> int = "caml_unix_getppid"

(** Adjusts process scheduling priority via [nice]. *)
external nice : int -> int = "caml_unix_nice"

(** Opens or creates a file returning its {!file_descr}. *)
external openfile : string -> open_flag list -> file_perm -> file_descr = "caml_unix_open"

(** Closes an open {!file_descr}. *)
external close : file_descr -> unit = "caml_unix_close"

(** Flushes modified file data and metadata for [fd] to stable storage. *)
external fsync : file_descr -> unit = "caml_unix_fsync"

(** Unchecked OS [read] primitive invoked after slice validation. *)
external raw_read : file_descr -> bytes -> int -> int -> int = "caml_unix_read"

(** Unchecked retrying OS [write] primitive invoked after slice validation. *)
external raw_write : file_descr -> bytes -> int -> int -> int = "caml_unix_write"

(** Unchecked single-syscall OS [write] primitive invoked after slice validation. *)
external raw_single_write : file_descr -> bytes -> int -> int -> int = "caml_unix_single_write"

(** Wraps a raw {!file_descr} in a buffered [Stdlib.in_channel]. *)
external in_channel_of_descr : file_descr -> Stdlib.in_channel = "caml_ml_open_descriptor_in"

(** Wraps a raw {!file_descr} in a buffered [Stdlib.out_channel]. *)
external out_channel_of_descr : file_descr -> Stdlib.out_channel = "caml_ml_open_descriptor_out"

(** Extracts the underlying {!file_descr} of a [Stdlib.in_channel]. *)
external descr_of_in_channel : Stdlib.in_channel -> file_descr = "caml_channel_descriptor"

(** Extracts the underlying {!file_descr} of a [Stdlib.out_channel]. *)
external descr_of_out_channel : Stdlib.out_channel -> file_descr = "caml_channel_descriptor"

(** Repositions the byte offset of an open {!file_descr}. *)
external lseek : file_descr -> int -> seek_command -> int = "caml_unix_lseek"

(** Truncates or extends a file by path. *)
external truncate : string -> int -> unit = "caml_unix_truncate"

(** Truncates or extends an open file descriptor. *)
external ftruncate : file_descr -> int -> unit = "caml_unix_ftruncate"

(** Queries file metadata following symlinks. *)
external stat : string -> stats = "caml_unix_stat"

(** Queries file metadata without following trailing symlinks. *)
external lstat : string -> stats = "caml_unix_lstat"

(** Queries metadata of an open file descriptor. *)
external fstat : file_descr -> stats = "caml_unix_fstat"

(** Reports whether [fd] refers to a terminal device. *)
external isatty : file_descr -> bool = "caml_unix_isatty"

(** Unlinks a filesystem directory entry. *)
external unlink : string -> unit = "caml_unix_unlink"

(** Atomically renames a filesystem entry. *)
external rename : string -> string -> unit = "caml_unix_rename"

(** Low-level hard-link primitive taking optional [follow] flag. *)
external raw_link : bool option -> string -> string -> unit = "caml_unix_link"

(** Low-level symbolic-link primitive taking optional [to_dir] hint. *)
external raw_symlink : bool option -> string -> string -> unit = "caml_unix_symlink"

(** Reads the target string of a symbolic link. *)
external readlink : string -> string = "caml_unix_readlink"

(** Resolves canonical absolute path free of symlinks. *)
external realpath : string -> string = "caml_unix_realpath"

(** Reports whether symbolic links are supported on the running host. *)
external has_symlink : unit -> bool = "caml_unix_has_symlink"

(** Changes permission bits of a file by path. *)
external chmod : string -> file_perm -> unit = "caml_unix_chmod"

(** Changes permission bits of an open file descriptor. *)
external fchmod : file_descr -> file_perm -> unit = "caml_unix_fchmod"

(** Changes owner UID and GID of a file by path. *)
external chown : string -> int -> int -> unit = "caml_unix_chown"

(** Changes owner UID and GID of an open file descriptor. *)
external fchown : file_descr -> int -> int -> unit = "caml_unix_fchown"

(** Updates the process file-creation permission mask and returns the previous mask. *)
external umask : int -> int = "caml_unix_umask"

(** Tests real-UID/GID access permissions on a path. *)
external access : string -> access_permission list -> unit = "caml_unix_access"

(** Low-level [dup] primitive with optional [cloexec] flag. *)
external raw_dup : bool option -> file_descr -> file_descr = "caml_unix_dup"

(** Low-level [dup2] primitive with optional [cloexec] flag. *)
external raw_dup2 : bool option -> file_descr -> file_descr -> unit = "caml_unix_dup2"

(** Sets [O_NONBLOCK] on [fd]. *)
external set_nonblock : file_descr -> unit = "caml_unix_set_nonblock"

(** Clears [O_NONBLOCK] on [fd]. *)
external clear_nonblock : file_descr -> unit = "caml_unix_clear_nonblock"

(** Sets [FD_CLOEXEC] on [fd]. *)
external set_close_on_exec : file_descr -> unit = "caml_unix_set_close_on_exec"

(** Clears [FD_CLOEXEC] on [fd]. *)
external clear_close_on_exec : file_descr -> unit = "caml_unix_clear_close_on_exec"

(** Creates a directory with initial permission bits. *)
external mkdir : string -> file_perm -> unit = "caml_unix_mkdir"

(** Removes an empty directory. *)
external rmdir : string -> unit = "caml_unix_rmdir"

(** Changes the current working directory. *)
external chdir : string -> unit = "caml_unix_chdir"

(** Returns the current working directory pathname. *)
external getcwd : unit -> string = "caml_unix_getcwd"

(** Changes the process root directory via [chroot]. *)
external chroot : string -> unit = "caml_unix_chroot"

(** Opens a directory stream for enumeration. *)
external opendir : string -> dir_handle = "caml_unix_opendir"

(** Reads the next entry from an open {!dir_handle}. *)
external readdir : dir_handle -> string = "caml_unix_readdir"

(** Rewinds an open {!dir_handle} to index zero. *)
external rewinddir : dir_handle -> unit = "caml_unix_rewinddir"

(** Closes an open {!dir_handle}. *)
external closedir : dir_handle -> unit = "caml_unix_closedir"

(** Low-level anonymous pipe primitive with optional [cloexec] flag. *)
external raw_pipe : bool option -> unit -> file_descr * file_descr = "caml_unix_pipe"

(** Creates a named FIFO special file. *)
external mkfifo : string -> file_perm -> unit = "caml_unix_mkfifo"

(** Spawns a child process directly inheriting the current environment. *)
external raw_create_process :
  string -> string array -> file_descr -> file_descr -> file_descr -> int
  = "caml_unix_create_process"

(** Spawns a child process directly with an explicit environment array. *)
external raw_create_process_env :
  string -> string array -> string array -> file_descr -> file_descr -> file_descr -> int
  = "caml_unix_create_process_bc" "caml_unix_create_process_native"

(** Multiplexes read/write/exceptional readiness across descriptor lists. *)
external select :
  file_descr list ->
  file_descr list ->
  file_descr list ->
  float ->
  file_descr list * file_descr list * file_descr list = "caml_unix_select"

(** Applies byte-range advisory file locking via [lockf]. *)
external lockf : file_descr -> lock_command -> int -> unit = "caml_unix_lockf"

(** Sends an OCaml virtual signal number to process [pid]. *)
external kill : int -> int -> unit = "caml_unix_kill"

(** Modifies the calling thread's blocked signal mask. *)
external sigprocmask : sigprocmask_command -> int list -> int list = "caml_unix_sigprocmask"

(** Queries signals currently blocked and pending delivery. *)
external sigpending : unit -> int list = "caml_unix_sigpending"

(** Blocks awaiting delivery of any masked signal in the supplied list. *)
external sigwait : int list -> int = "caml_unix_sigwait"

(** Suspends execution until a signal arrives. *)
external pause : unit -> unit = "caml_unix_pause"

(** Returns current POSIX epoch time in whole seconds. *)
external time : unit -> float = "caml_unix_time"

(** Returns current POSIX epoch time with sub-microsecond resolution. *)
external gettimeofday : unit -> float = "caml_unix_gettimeofday"

(** Converts an epoch timestamp into UTC broken-down time. *)
external gmtime : float -> tm = "caml_unix_gmtime"

(** Converts an epoch timestamp into local-timezone broken-down time. *)
external localtime : float -> tm = "caml_unix_localtime"

(** Normalizes local broken-down time into [(epoch_secs, normalized_tm)]. *)
external mktime : tm -> float * tm = "caml_unix_mktime"

(** Schedules [SIGALRM] delivery in whole seconds and returns prior remaining seconds. *)
external alarm : int -> int = "caml_unix_alarm"

(** Sleeps for fractional seconds while releasing the runtime lock. *)
external sleepf : float -> unit = "caml_unix_sleep"

(** Updates access and modification timestamps on a filesystem path. *)
external utimes : string -> float -> float -> unit = "caml_unix_utimes"

(** Queries cumulative user and system CPU times. *)
external times : unit -> process_times = "caml_unix_times"

(** Raw [getitimer] primitive returning [(it_interval, it_value)] boxed float pair. *)
external raw_getitimer : interval_timer -> float * float = "caml_unix_getitimer"

(** Raw [setitimer] primitive updating [timer] and returning prior [(it_interval, it_value)]. *)
external raw_setitimer :
  interval_timer -> interval_timer_status -> float * float = "caml_unix_setitimer"

(** Returns real user ID. *)
external getuid : unit -> int = "caml_unix_getuid"

(** Returns effective user ID. *)
external geteuid : unit -> int = "caml_unix_geteuid"

(** Sets process user ID. *)
external setuid : int -> unit = "caml_unix_setuid"

(** Returns real group ID. *)
external getgid : unit -> int = "caml_unix_getgid"

(** Returns effective group ID. *)
external getegid : unit -> int = "caml_unix_getegid"

(** Sets process group ID. *)
external setgid : int -> unit = "caml_unix_setgid"

(** Queries supplementary group IDs of the calling process. *)
external getgroups : unit -> int array = "caml_unix_getgroups"

(** Initializes supplementary group access list for a user and base GID. *)
external initgroups : string -> int -> unit = "caml_unix_initgroups"

(** Creates a new session and process group via [setsid]. *)
external setsid : unit -> int = "caml_unix_setsid"

(** Returns the login name associated with the current session. *)
external getlogin : unit -> string = "caml_unix_getlogin"

(** Queries password database entry by login name. *)
external getpwnam : string -> passwd_entry = "caml_unix_getpwnam"

(** Queries group database entry by group name. *)
external getgrnam : string -> group_entry = "caml_unix_getgrnam"

(** Queries password database entry by numeric user ID. *)
external getpwuid : int -> passwd_entry = "caml_unix_getpwuid"

(** Queries group database entry by numeric group ID. *)
external getgrgid : int -> group_entry = "caml_unix_getgrgid"

(** Parses dotted-quad IPv4 or colon-hex IPv6 text into an {!inet_addr}. *)
external inet_addr_of_string : string -> inet_addr = "caml_unix_inet_addr_of_string"

(** Formats an {!inet_addr} into canonical IPv4 or IPv6 text. *)
external string_of_inet_addr : inet_addr -> string = "caml_unix_string_of_inet_addr"

(** Low-level socket creation primitive with optional [cloexec] flag. *)
external raw_socket :
  bool option -> socket_domain -> socket_type -> int -> file_descr = "caml_unix_socket"

(** Low-level connected socket-pair creation primitive with optional [cloexec] flag. *)
external raw_socketpair :
  bool option -> socket_domain -> socket_type -> int -> file_descr * file_descr
  = "caml_unix_socketpair"

(** Low-level [accept] primitive with optional [cloexec] flag. *)
external raw_accept : bool option -> file_descr -> file_descr * sockaddr = "caml_unix_accept"

(** Binds a local {!sockaddr} to a socket descriptor. *)
external bind : file_descr -> sockaddr -> unit = "caml_unix_bind"

(** Connects a socket descriptor to a remote {!sockaddr}. *)
external connect : file_descr -> sockaddr -> unit = "caml_unix_connect"

(** Marks a bound socket passive with the specified backlog capacity. *)
external listen : file_descr -> int -> unit = "caml_unix_listen"

(** Shuts down receive and/or send directions on a connected socket. *)
external shutdown : file_descr -> shutdown_command -> unit = "caml_unix_shutdown"

(** Queries the local bound {!sockaddr} of a socket. *)
external getsockname : file_descr -> sockaddr = "caml_unix_getsockname"

(** Queries the remote connected peer {!sockaddr} of a socket. *)
external getpeername : file_descr -> sockaddr = "caml_unix_getpeername"

(** Unchecked [recv] primitive invoked after buffer slice validation. *)
external raw_recv : file_descr -> bytes -> int -> int -> msg_flag list -> int = "caml_unix_recv"

(** Unchecked [recvfrom] primitive invoked after buffer slice validation. *)
external raw_recvfrom :
  file_descr -> bytes -> int -> int -> msg_flag list -> int * sockaddr = "caml_unix_recvfrom"

(** Unchecked [send] primitive invoked after buffer slice validation. *)
external raw_send : file_descr -> bytes -> int -> int -> msg_flag list -> int = "caml_unix_send"

(** Unchecked [sendto] primitive invoked after buffer slice validation. *)
external raw_sendto :
  file_descr -> bytes -> int -> int -> msg_flag list -> sockaddr -> int
  = "caml_unix_sendto" "caml_unix_sendto_native"

(** Queries a boolean socket option. *)
external getsockopt : file_descr -> socket_bool_option -> bool = "caml_unix_getsockopt"

(** Sets a boolean socket option. *)
external setsockopt : file_descr -> socket_bool_option -> bool -> unit = "caml_unix_setsockopt"

(** Queries an integer socket option. *)
external getsockopt_int : file_descr -> socket_int_option -> int = "caml_unix_getsockopt_int"

(** Sets an integer socket option. *)
external setsockopt_int :
  file_descr -> socket_int_option -> int -> unit = "caml_unix_setsockopt_int"

(** Queries an optional-integer socket option ([SO_LINGER]). *)
external getsockopt_optint :
  file_descr -> socket_optint_option -> int option = "caml_unix_getsockopt_optint"

(** Sets an optional-integer socket option ([SO_LINGER]). *)
external setsockopt_optint :
  file_descr -> socket_optint_option -> int option -> unit = "caml_unix_setsockopt_optint"

(** Queries a floating-point timeout socket option in seconds. *)
external getsockopt_float :
  file_descr -> socket_float_option -> float = "caml_unix_getsockopt_float"

(** Sets a floating-point timeout socket option in seconds. *)
external setsockopt_float :
  file_descr -> socket_float_option -> float -> unit = "caml_unix_setsockopt_float"

(** Queries and clears pending asynchronous [SO_ERROR] on a socket. *)
external getsockopt_error : file_descr -> error option = "caml_unix_getsockopt_error"

(** Returns the local machine's network host name. *)
external gethostname : unit -> string = "caml_unix_gethostname"

(** Resolves a host name into a {!host_entry}. *)
external gethostbyname : string -> host_entry = "caml_unix_gethostbyname"

(** Reverse-resolves an {!inet_addr} into a {!host_entry}. *)
external gethostbyaddr : inet_addr -> host_entry = "caml_unix_gethostbyaddr"

(** Looks up a protocol database entry by name. *)
external getprotobyname : string -> protocol_entry = "caml_unix_getprotobyname"

(** Looks up a protocol database entry by numeric protocol ID. *)
external getprotobynumber : int -> protocol_entry = "caml_unix_getprotobynumber"

(** Looks up a service database entry by service name and transport protocol. *)
external getservbyname : string -> string -> service_entry = "caml_unix_getservbyname"

(** Looks up a service database entry by host-order port and transport protocol. *)
external getservbyport : int -> string -> service_entry = "caml_unix_getservbyport"

(** Resolves host and service names into {!addr_info} records. *)
external getaddrinfo :
  string -> string -> getaddrinfo_option list -> addr_info list = "caml_unix_getaddrinfo"

(** Reverse-resolves a {!sockaddr} into host and service strings. *)
external getnameinfo :
  sockaddr -> getnameinfo_option list -> name_info = "caml_unix_getnameinfo"

(** Reads [termios] attributes of terminal descriptor [fd]. *)
external tcgetattr : file_descr -> terminal_io = "caml_unix_tcgetattr"

(** Applies [termios] attributes to terminal descriptor [fd]. *)
external tcsetattr : file_descr -> setattr_when -> terminal_io -> unit = "caml_unix_tcsetattr"

(** Transmits a break pulse on terminal descriptor [fd]. *)
external tcsendbreak : file_descr -> int -> unit = "caml_unix_tcsendbreak"

(** Waits until all queued output on terminal [fd] has been transmitted. *)
external tcdrain : file_descr -> unit = "caml_unix_tcdrain"

(** Flushes unread input and/or untransmitted output on terminal [fd]. *)
external tcflush : file_descr -> flush_queue -> unit = "caml_unix_tcflush"

(** Suspends or resumes transmission or reception on terminal [fd]. *)
external tcflow : file_descr -> flow_action -> unit = "caml_unix_tcflow"

(** Low-level validated [mmap] primitive invoked ONLY after [OSEC-2026-22] overflow checks pass. *)
external raw_map_file :
  file_descr ->
  int64 ->
  ('a, 'b) Bigarray.kind ->
  int ->
  bool ->
  int array ->
  ('a, 'b, 'c) Bigarray.Genarray.t = "caml_unix_map_file_bytecode" "caml_unix_map_file"

(** 64-bit file offset and size operations. *)
module LargeFile = struct
  (** 64-bit file metadata record ([st_size : int64]). *)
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

  (** Repositions [fd] using a 64-bit byte offset. *)
  external lseek : file_descr -> int64 -> seek_command -> int64 = "caml_unix_lseek_64"

  (** Resizes a file by path to a 64-bit byte length. *)
  external truncate : string -> int64 -> unit = "caml_unix_truncate_64"

  (** Resizes an open file descriptor to a 64-bit byte length. *)
  external ftruncate : file_descr -> int64 -> unit = "caml_unix_ftruncate_64"

  (** Queries 64-bit file metadata following symlinks. *)
  external stat : string -> stats = "caml_unix_stat_64"

  (** Queries 64-bit file metadata without following trailing symlinks. *)
  external lstat : string -> stats = "caml_unix_lstat_64"

  (** Queries 64-bit metadata of an open file descriptor. *)
  external fstat : file_descr -> stats = "caml_unix_fstat_64"
end

(** Registers a readable custom exception printer for {!Unix_error}. *)
let () =
  Printexc.register_printer (function
    | Unix_error (err, fn_name, arg) ->
        Some ("Unix.Unix_error(" ^ error_message err ^ ", " ^ fn_name ^ ", " ^ arg ^ ")")
    | _ -> None)

(** [handle_unix_error fn x] prints formatted {!Unix_error} diagnostics to [stderr] and exits [2]. *)
let handle_unix_error (fn : 'a -> 'b) (x : 'a) : 'b =
  try fn x with
  | Unix_error (err, syscall, arg) ->
      let prog = if Array.length Sys.argv > 0 then Sys.argv.(0) else "olang" in
      let prefix = if String.length arg = 0 then "" else " on " ^ arg in
      Out_channel.output_string
        Out_channel.stderr
        (prog ^ ": " ^ syscall ^ " failed" ^ prefix ^ ": " ^ error_message err ^ nl);
      Out_channel.flush Out_channel.stderr;
      raw_exit 2

(** [environment ()] returns a defensive copy of {!unsafe_environment}. *)
let environment () : string array = Array.copy (unsafe_environment ())

(** [getenv name] delegates environment lookup to [Sys.getenv]. *)
let getenv (name : string) : string = Sys.getenv name

(** [_exit code] terminates immediately without flushing user buffers. *)
let _exit (code : int) : 'a = raw_exit code

(** [sleep secs] sleeps for [float_of_int secs] seconds when [secs > 0]. *)
let sleep (secs : int) : unit = if secs > 0 then sleepf (float_of_int secs)

(** [getitimer timer] unpacks the runtime [(it_interval, it_value)] pair into {!interval_timer_status}. *)
let getitimer (timer : interval_timer) : interval_timer_status =
  let it_interval, it_value = raw_getitimer timer in
  { it_interval; it_value }

(** [setitimer timer status] arms/disarms [timer] and unpacks the prior {!interval_timer_status}. *)
let setitimer (timer : interval_timer) (status : interval_timer_status) :
    interval_timer_status =
  let it_interval, it_value = raw_setitimer timer status in
  { it_interval; it_value }

(** Validates slice [[pos .. pos + len)] inside [blen] for descriptor read/write calls. *)
let check_slice (fn_name : string) (blen : int) (pos : int) (len : int) : unit =
  if pos < 0 || len < 0 || pos > blen - len then invalid_arg fn_name

(** [read fd buf pos len] bounds-checks [buf] and reads up to [len] bytes. *)
let read (fd : file_descr) (buf : bytes) (pos : int) (len : int) : int =
  check_slice "Unix.read" (Bytes.length buf) pos len;
  if len = 0 then 0 else raw_read fd buf pos len

(** [write fd buf pos len] bounds-checks [buf] and writes [len] bytes. *)
let write (fd : file_descr) (buf : bytes) (pos : int) (len : int) : int =
  check_slice "Unix.write" (Bytes.length buf) pos len;
  if len = 0 then 0 else raw_write fd buf pos len

(** [single_write fd buf pos len] bounds-checks [buf] and performs one OS write. *)
let single_write (fd : file_descr) (buf : bytes) (pos : int) (len : int) : int =
  check_slice "Unix.single_write" (Bytes.length buf) pos len;
  if len = 0 then 0 else raw_single_write fd buf pos len

(** [write_substring fd str pos len] bounds-checks [str] and writes [len] bytes. *)
let write_substring (fd : file_descr) (str : string) (pos : int) (len : int) : int =
  check_slice "Unix.write_substring" (String.length str) pos len;
  if len = 0 then 0 else raw_write fd (Bytes.unsafe_of_string str) pos len

(** [single_write_substring fd str pos len] performs one OS write of a string slice. *)
let single_write_substring (fd : file_descr) (str : string) (pos : int) (len : int) : int =
  check_slice "Unix.single_write_substring" (String.length str) pos len;
  if len = 0 then 0 else raw_single_write fd (Bytes.unsafe_of_string str) pos len

(** [link ?follow src dst] creates hard link [dst] referring to [src]. *)
let link ?(follow : bool option) (src : string) (dst : string) : unit = raw_link follow src dst

(** [symlink ?to_dir target link_path] creates symbolic link [link_path] pointing to [target]. *)
let symlink ?(to_dir : bool option) (target : string) (link_path : string) : unit =
  raw_symlink to_dir target link_path

(** [dup ?cloexec fd] duplicates file descriptor [fd]. *)
let dup ?(cloexec : bool option) (fd : file_descr) : file_descr = raw_dup cloexec fd

(** [dup2 ?cloexec src dst] duplicates [src] onto descriptor [dst]. *)
let dup2 ?(cloexec : bool option) (src : file_descr) (dst : file_descr) : unit =
  raw_dup2 cloexec src dst

(** [pipe ?cloexec ()] creates an anonymous unidirectional pipe [(read_fd, write_fd)]. *)
let pipe ?(cloexec : bool option) () : file_descr * file_descr = raw_pipe cloexec ()

(** [create_process prog args fd_in fd_out fd_err] spawns [prog] directly inheriting environment. *)
let create_process
    (prog : string)
    (args : string array)
    (fd_in : file_descr)
    (fd_out : file_descr)
    (fd_err : file_descr) : int =
  raw_create_process prog args fd_in fd_out fd_err

(** [create_process_env prog args env fd_in fd_out fd_err] spawns [prog] with explicit [env]. *)
let create_process_env
    (prog : string)
    (args : string array)
    (env : string array)
    (fd_in : file_descr)
    (fd_out : file_descr)
    (fd_err : file_descr) : int =
  raw_create_process_env prog args env fd_in fd_out fd_err

(** Host command interpreter executable (["cmd.exe"] on Win32, ["/bin/sh"] on POSIX). *)
let shell_prog : string = if Sys.win32 then "cmd.exe" else "/bin/sh"

(** Host command interpreter inline-command flag (["/c"] on Win32, ["-c"] on POSIX). *)
let shell_flag : string = if Sys.win32 then "/c" else "-c"

(** Entry in the domain-safe subprocess registry associating opened channels with a child PID. *)
type proc_entry =
  | Proc_in of Stdlib.in_channel * int
  | Proc_out of Stdlib.out_channel * int
  | Proc_io of Stdlib.in_channel * Stdlib.out_channel * int
  | Proc_full of Stdlib.in_channel * Stdlib.out_channel * Stdlib.in_channel * int

(** Mutex synchronizing concurrent multi-domain access to {!proc_entries}. *)
let proc_mtx : Mutex.t = Mutex.create ()

(** Active subprocess table protected by {!proc_mtx}. *)
let proc_entries : proc_entry list ref = ref []

(** Registers [entry] inside {!proc_entries} under {!proc_mtx}. *)
let register_proc_entry (entry : proc_entry) : unit =
  Mutex.protect proc_mtx (fun () -> proc_entries := entry :: !proc_entries)

(** Finds the child PID matching predicate [pred] without removing the entry, or raises [EBADF]. *)
let find_proc_pid (fn_name : string) (pred : proc_entry -> int option) : int =
  Mutex.protect proc_mtx (fun () ->
      let rec scan = function
        | [] -> raise (Unix_error (EBADF, fn_name, ""))
        | hd :: tl -> (
            match pred hd with
            | Some pid -> pid
            | None -> scan tl)
      in
      scan !proc_entries)

(** Atomically extracts and removes the first entry matching [pred], or raises [EBADF]. *)
let take_proc_pid (fn_name : string) (pred : proc_entry -> int option) : int =
  Mutex.protect proc_mtx (fun () ->
      let found = ref (-1) in
      let rec remove_first acc = function
        | [] -> List.rev acc
        | hd :: tl ->
            if !found < 0 then
              match pred hd with
              | Some pid ->
                  found := pid;
                  List.rev_append acc tl
              | None -> remove_first (hd :: acc) tl
            else
              remove_first (hd :: acc) tl
      in
      proc_entries := remove_first [] !proc_entries;
      if !found < 0 then raise (Unix_error (EBADF, fn_name, "")) else !found)

(** Retries [waitpid [] pid] transparently across [EINTR] signal interruptions. *)
let rec waitpid_non_intr (pid : int) : int * process_status =
  try waitpid [] pid with Unix_error (EINTR, _, _) -> waitpid_non_intr pid

(** [system cmd] spawns the host shell on [cmd] and awaits its {!process_status}. *)
let system (cmd : string) : process_status =
  let pid = create_process shell_prog [| shell_prog; shell_flag; cmd |] stdin stdout stderr in
  snd (waitpid_non_intr pid)

(** [open_process_args_in prog args] spawns [prog] directly with stdout piped to a fresh [in_channel]. *)
let open_process_args_in (prog : string) (args : string array) : Stdlib.in_channel =
  let p_read, p_write = pipe ~cloexec:true () in
  match create_process prog args stdin p_write stderr with
  | pid ->
      close p_write;
      let ic = in_channel_of_descr p_read in
      register_proc_entry (Proc_in (ic, pid));
      ic
  | exception exn_val ->
      close p_read;
      close p_write;
      raise exn_val

(** [open_process_args_out prog args] spawns [prog] directly with stdin piped from a fresh [out_channel]. *)
let open_process_args_out (prog : string) (args : string array) : Stdlib.out_channel =
  let p_read, p_write = pipe ~cloexec:true () in
  match create_process prog args p_read stdout stderr with
  | pid ->
      close p_read;
      let oc = out_channel_of_descr p_write in
      register_proc_entry (Proc_out (oc, pid));
      oc
  | exception exn_val ->
      close p_read;
      close p_write;
      raise exn_val

(** [open_process_args prog args] spawns [prog] directly with bidirectional [(stdout_ic, stdin_oc)] pipes. *)
let open_process_args (prog : string) (args : string array) :
    Stdlib.in_channel * Stdlib.out_channel =
  let in_r, in_w = pipe ~cloexec:true () in
  let out_r, out_w =
    try pipe ~cloexec:true () with
    | exn_val ->
        close in_r;
        close in_w;
        raise exn_val
  in
  match create_process prog args out_r in_w stderr with
  | pid ->
      close in_w;
      close out_r;
      let ic = in_channel_of_descr in_r in
      let oc = out_channel_of_descr out_w in
      register_proc_entry (Proc_io (ic, oc, pid));
      (ic, oc)
  | exception exn_val ->
      close in_r;
      close in_w;
      close out_r;
      close out_w;
      raise exn_val

(** [open_process_args_full prog args env] spawns [prog] with [env] and pipes for stdout, stdin, and stderr. *)
let open_process_args_full
    (prog : string)
    (args : string array)
    (env : string array) : Stdlib.in_channel * Stdlib.out_channel * Stdlib.in_channel =
  let in_r, in_w = pipe ~cloexec:true () in
  let out_r, out_w =
    try pipe ~cloexec:true () with
    | exn_val ->
        close in_r;
        close in_w;
        raise exn_val
  in
  let err_r, err_w =
    try pipe ~cloexec:true () with
    | exn_val ->
        close in_r;
        close in_w;
        close out_r;
        close out_w;
        raise exn_val
  in
  match create_process_env prog args env out_r in_w err_w with
  | pid ->
      close in_w;
      close out_r;
      close err_w;
      let ic = in_channel_of_descr in_r in
      let oc = out_channel_of_descr out_w in
      let ec = in_channel_of_descr err_r in
      register_proc_entry (Proc_full (ic, oc, ec, pid));
      (ic, oc, ec)
  | exception exn_val ->
      close in_r;
      close in_w;
      close out_r;
      close out_w;
      close err_r;
      close err_w;
      raise exn_val

(** [open_process_in cmd] runs [cmd] under the host shell via {!open_process_args_in}. *)
let open_process_in (cmd : string) : Stdlib.in_channel =
  open_process_args_in shell_prog [| shell_prog; shell_flag; cmd |]

(** [open_process_out cmd] runs [cmd] under the host shell via {!open_process_args_out}. *)
let open_process_out (cmd : string) : Stdlib.out_channel =
  open_process_args_out shell_prog [| shell_prog; shell_flag; cmd |]

(** [open_process cmd] runs [cmd] under the host shell via {!open_process_args}. *)
let open_process (cmd : string) : Stdlib.in_channel * Stdlib.out_channel =
  open_process_args shell_prog [| shell_prog; shell_flag; cmd |]

(** [open_process_full cmd env] runs [cmd] under the host shell with [env] via {!open_process_args_full}. *)
let open_process_full (cmd : string) (env : string array) :
    Stdlib.in_channel * Stdlib.out_channel * Stdlib.in_channel =
  open_process_args_full shell_prog [| shell_prog; shell_flag; cmd |] env

(** [process_in_pid ic] looks up the child PID associated with [ic]. *)
let process_in_pid (ic : Stdlib.in_channel) : int =
  find_proc_pid "process_in_pid" (function
    | Proc_in (c, pid) when c == ic -> Some pid
    | _ -> None)

(** [process_out_pid oc] looks up the child PID associated with [oc]. *)
let process_out_pid (oc : Stdlib.out_channel) : int =
  find_proc_pid "process_out_pid" (function
    | Proc_out (c, pid) when c == oc -> Some pid
    | _ -> None)

(** [process_pid (ic, oc)] looks up the child PID associated with [(ic, oc)]. *)
let process_pid ((ic, oc) : Stdlib.in_channel * Stdlib.out_channel) : int =
  find_proc_pid "process_pid" (function
    | Proc_io (ci, co, pid) when ci == ic && co == oc -> Some pid
    | _ -> None)

(** [process_full_pid (ic, oc, ec)] looks up the child PID associated with [(ic, oc, ec)]. *)
let process_full_pid
    ((ic, oc, ec) : Stdlib.in_channel * Stdlib.out_channel * Stdlib.in_channel) : int =
  find_proc_pid "process_full_pid" (function
    | Proc_full (ci, co, ce, pid) when ci == ic && co == oc && ce == ec -> Some pid
    | _ -> None)

(** [close_process_in ic] closes [ic] and waits for its child process. *)
let close_process_in (ic : Stdlib.in_channel) : process_status =
  let pid =
    take_proc_pid "close_process_in" (function
      | Proc_in (c, p) when c == ic -> Some p
      | _ -> None)
  in
  In_channel.close ic;
  snd (waitpid_non_intr pid)

(** [close_process_out oc] flushes/closes [oc] and waits for its child process. *)
let close_process_out (oc : Stdlib.out_channel) : process_status =
  let pid =
    take_proc_pid "close_process_out" (function
      | Proc_out (c, p) when c == oc -> Some p
      | _ -> None)
  in
  Out_channel.close_noerr oc;
  snd (waitpid_non_intr pid)

(** [close_process (ic, oc)] closes both channels and waits for their child process. *)
let close_process ((ic, oc) : Stdlib.in_channel * Stdlib.out_channel) : process_status =
  let pid =
    take_proc_pid "close_process" (function
      | Proc_io (ci, co, p) when ci == ic && co == oc -> Some p
      | _ -> None)
  in
  In_channel.close ic;
  Out_channel.close_noerr oc;
  snd (waitpid_non_intr pid)

(** [close_process_full (ic, oc, ec)] closes all three channels and waits for their child process. *)
let close_process_full
    ((ic, oc, ec) : Stdlib.in_channel * Stdlib.out_channel * Stdlib.in_channel) :
    process_status =
  let pid =
    take_proc_pid "close_process_full" (function
      | Proc_full (ci, co, ce, p) when ci == ic && co == oc && ce == ec -> Some p
      | _ -> None)
  in
  In_channel.close ic;
  Out_channel.close_noerr oc;
  In_channel.close ec;
  snd (waitpid_non_intr pid)

(** Wildcard IPv4 address ([0.0.0.0]). *)
let inet_addr_any : inet_addr = inet_addr_of_string "0.0.0.0"

(** Loopback IPv4 address ([127.0.0.1]). *)
let inet_addr_loopback : inet_addr = inet_addr_of_string "127.0.0.1"

(** Wildcard IPv6 address ([::]). *)
let inet6_addr_any : inet_addr = inet_addr_of_string "::"

(** Loopback IPv6 address ([::1]). *)
let inet6_addr_loopback : inet_addr = inet_addr_of_string "::1"

(** [is_inet6_addr addr] tests whether [String.length addr = 16]. *)
let is_inet6_addr (addr : inet_addr) : bool = String.length addr = 16

(** [domain_of_sockaddr sa] returns {!PF_UNIX}, {!PF_INET}, or {!PF_INET6}. *)
let domain_of_sockaddr : sockaddr -> socket_domain = function
  | ADDR_UNIX _ -> PF_UNIX
  | ADDR_INET (ip, _) -> if is_inet6_addr ip then PF_INET6 else PF_INET

(** [socket ?cloexec dom typ proto] creates an unbound socket endpoint. *)
let socket ?(cloexec : bool option) (dom : socket_domain) (typ : socket_type) (proto : int) :
    file_descr =
  raw_socket cloexec dom typ proto

(** [socketpair ?cloexec dom typ proto] creates an anonymous connected socket pair. *)
let socketpair ?(cloexec : bool option) (dom : socket_domain) (typ : socket_type) (proto : int) :
    file_descr * file_descr =
  raw_socketpair cloexec dom typ proto

(** [accept ?cloexec sock] accepts an incoming connection on passive socket [sock]. *)
let accept ?(cloexec : bool option) (sock : file_descr) : file_descr * sockaddr =
  raw_accept cloexec sock

(** [recv sock buf pos len flags] bounds-checks [buf] and receives up to [len] bytes. *)
let recv (sock : file_descr) (buf : bytes) (pos : int) (len : int) (flags : msg_flag list) : int =
  check_slice "Unix.recv" (Bytes.length buf) pos len;
  raw_recv sock buf pos len flags

(** [recvfrom sock buf pos len flags] bounds-checks [buf] and receives a datagram with sender address. *)
let recvfrom
    (sock : file_descr)
    (buf : bytes)
    (pos : int)
    (len : int)
    (flags : msg_flag list) : int * sockaddr =
  check_slice "Unix.recvfrom" (Bytes.length buf) pos len;
  raw_recvfrom sock buf pos len flags

(** [send sock buf pos len flags] bounds-checks [buf] and sends [len] bytes. *)
let send (sock : file_descr) (buf : bytes) (pos : int) (len : int) (flags : msg_flag list) : int =
  check_slice "Unix.send" (Bytes.length buf) pos len;
  raw_send sock buf pos len flags

(** [send_substring sock str pos len flags] bounds-checks [str] and sends [len] bytes. *)
let send_substring
    (sock : file_descr)
    (str : string)
    (pos : int)
    (len : int)
    (flags : msg_flag list) : int =
  check_slice "Unix.send_substring" (String.length str) pos len;
  raw_send sock (Bytes.unsafe_of_string str) pos len flags

(** [sendto sock buf pos len flags dest] bounds-checks [buf] and transmits a datagram to [dest]. *)
let sendto
    (sock : file_descr)
    (buf : bytes)
    (pos : int)
    (len : int)
    (flags : msg_flag list)
    (dest : sockaddr) : int =
  check_slice "Unix.sendto" (Bytes.length buf) pos len;
  raw_sendto sock buf pos len flags dest

(** [sendto_substring sock str pos len flags dest] bounds-checks [str] and transmits a datagram to [dest]. *)
let sendto_substring
    (sock : file_descr)
    (str : string)
    (pos : int)
    (len : int)
    (flags : msg_flag list)
    (dest : sockaddr) : int =
  check_slice "Unix.sendto_substring" (String.length str) pos len;
  raw_sendto sock (Bytes.unsafe_of_string str) pos len flags dest

(** Checked non-negative 64-bit multiplication raising [Invalid_argument] on overflow ([OSEC-2026-22]). *)
let checked_mul_nonneg64 (a : int64) (b : int64) : int64 =
  if Int64.compare a 0L < 0 || Int64.compare b 0L < 0 then
    invalid_arg "Unix.map_file: negative dimension or element size (OSEC-2026-22)";
  if a = 0L || b = 0L then
    0L
  else if Int64.compare a (Int64.div Int64.max_int b) > 0 then
    invalid_arg "Unix.map_file: dimension product overflow (OSEC-2026-22)"
  else
    Int64.mul a b

(** Checked non-negative 64-bit addition raising [Invalid_argument] on overflow ([OSEC-2026-22]). *)
let checked_add_nonneg64 (a : int64) (b : int64) : int64 =
  if Int64.compare a 0L < 0 || Int64.compare b 0L < 0 then
    invalid_arg "Unix.map_file: negative offset or byte length (OSEC-2026-22)";
  if Int64.compare a (Int64.sub Int64.max_int b) > 0 then
    invalid_arg "Unix.map_file: offset + mapping size overflow (OSEC-2026-22)"
  else
    Int64.add a b

(** Maximum 63-bit OCaml [int] representable as [int64] ([(1 lsl 62) - 1]). *)
let max_ocaml_int64 : int64 = Int64.of_int (-1 lsr 1)

(** [map_file fd ?pos kind layout shared dims] enforces OCaml 5.5.2 [OSEC-2026-22] checked
    dimension-product, inferred [-1] extent, and [pos + byte_size] overflow validation before
    delegating to {!raw_map_file}. *)
let map_file
    (fd : file_descr)
    ?(pos : int64 = 0L)
    (kind : ('a, 'b) Bigarray.kind)
    (layout : 'c Bigarray.layout)
    (shared : bool)
    (dims : int array) : ('a, 'b, 'c) Bigarray.Genarray.t =
  let nd = Array.length dims in
  if nd > 16 then
    invalid_arg "Unix.map_file: > 16 dimensions";
  if Int64.compare pos 0L < 0 then
    invalid_arg "Unix.map_file: negative file offset (OSEC-2026-22)";
  let resolved = Array.copy dims in
  let auto_axis = ref (-1) in
  let elt_bytes = Int64.of_int (Bigarray.kind_size_in_bytes kind) in
  let stride_bytes = ref elt_bytes in
  for i = 0 to nd - 1 do
    let d = resolved.(i) in
    if d = -1 then
      if !auto_axis >= 0 then
        invalid_arg "Unix.map_file: more than one -1 auto-dimension"
      else
        auto_axis := i
    else if d < 0 then
      invalid_arg "Unix.map_file: negative dimension (OSEC-2026-22)"
    else
      stride_bytes := checked_mul_nonneg64 !stride_bytes (Int64.of_int d)
  done;
  (if !auto_axis >= 0 then
     let fsize = (LargeFile.fstat fd).LargeFile.st_size in
     if Int64.compare fsize pos < 0 then
       failwith "Unix.map_file: file size smaller than offset (OSEC-2026-22)";
     if !stride_bytes = 0L then
       failwith "Unix.map_file: cannot infer -1 dimension when another dimension is 0";
     let avail = Int64.sub fsize pos in
     let inferred64 = Int64.div avail !stride_bytes in
     if Int64.compare inferred64 0L < 0 || Int64.compare inferred64 max_ocaml_int64 > 0 then
       invalid_arg "Unix.map_file: inferred dimension overflows int (OSEC-2026-22)";
     resolved.(!auto_axis) <- Int64.to_int inferred64;
     stride_bytes := checked_mul_nonneg64 !stride_bytes inferred64);
  if Int64.compare !stride_bytes max_ocaml_int64 > 0 then
    invalid_arg "Unix.map_file: total byte length overflows int (OSEC-2026-22)";
  ignore (checked_add_nonneg64 pos !stride_bytes);
  let lay_flag : type c. c Bigarray.layout -> int = function
    | Bigarray.C_layout -> 0x000
    | Bigarray.Fortran_layout -> 0x100
  in
  raw_map_file fd pos kind (lay_flag layout) shared resolved
