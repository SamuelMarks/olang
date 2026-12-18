(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 companion system library module: [UnixLabels] — labeled-argument
    POSIX adapters delegating directly to {!Unix} (including [termios], user/group/network
    databases, interval timers, typed socket options, and [OSEC-2026-22]-hardened [map_file]). *)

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

(** Re-exported {!Unix.Unix_error} exception constructor. *)
exception Unix_error = Unix.Unix_error

(** Formats a POSIX {!error} code into a human-readable string. *)
let error_message = Unix.error_message

(** Evaluates a function while reporting any uncaught {!Unix_error} to [stderr]. *)
let handle_unix_error = Unix.handle_unix_error

(** Returns a copied ["KEY=VALUE"] array of the current process environment. *)
let environment = Unix.environment

(** Returns the raw ["KEY=VALUE"] process environment array without defensive copying. *)
let unsafe_environment = Unix.unsafe_environment

(** Looks up an environment variable or raises [Not_found]. *)
let getenv = Unix.getenv

(** Sets [name=value] in the current process environment. *)
let putenv = Unix.putenv

(** Removes [name] from the current process environment. *)
let unsetenv = Unix.unsetenv

(** Child process status re-exported from {!Unix.process_status}. *)
type process_status = Unix.process_status =
  | WEXITED of int
  | WSIGNALED of int
  | WSTOPPED of int

(** Wait flags re-exported from {!Unix.wait_flag}. *)
type wait_flag = Unix.wait_flag =
  | WNOHANG
  | WUNTRACED

(** [execv ~prog ~args] delegates to {!Unix.execv}. *)
let execv ~(prog : string) ~(args : string array) : 'a = Unix.execv prog args

(** [execve ~prog ~args ~env] delegates to {!Unix.execve}. *)
let execve ~(prog : string) ~(args : string array) ~(env : string array) : 'a =
  Unix.execve prog args env

(** [execvp ~prog ~args] delegates to {!Unix.execvp}. *)
let execvp ~(prog : string) ~(args : string array) : 'a = Unix.execvp prog args

(** [execvpe ~prog ~args ~env] delegates to {!Unix.execvpe}. *)
let execvpe ~(prog : string) ~(args : string array) ~(env : string array) : 'a =
  Unix.execvpe prog args env

(** Duplicates the calling process via {!Unix.fork}. *)
let fork = Unix.fork

(** Waits for any child process via {!Unix.wait}. *)
let wait = Unix.wait

(** [waitpid ~mode pid] delegates to {!Unix.waitpid}. *)
let waitpid ~(mode : wait_flag list) (pid : int) : int * process_status = Unix.waitpid mode pid

(** Executes a shell command via {!Unix.system}. *)
let system = Unix.system

(** Terminates immediately via {!Unix._exit}. *)
let _exit = Unix._exit

(** Returns the current process ID via {!Unix.getpid}. *)
let getpid = Unix.getpid

(** Returns the parent process ID via {!Unix.getppid}. *)
let getppid = Unix.getppid

(** Adjusts scheduling priority via {!Unix.nice}. *)
let nice = Unix.nice

(** File descriptor type re-exported from {!Unix.file_descr}. *)
type file_descr = Unix.file_descr

(** Standard input descriptor ([0]). *)
let stdin = Unix.stdin

(** Standard output descriptor ([1]). *)
let stdout = Unix.stdout

(** Standard error descriptor ([2]). *)
let stderr = Unix.stderr

(** Open flags re-exported from {!Unix.open_flag}. *)
type open_flag = Unix.open_flag =
  | O_RDONLY | O_WRONLY | O_RDWR | O_NONBLOCK | O_APPEND | O_CREAT | O_TRUNC | O_EXCL
  | O_NOCTTY | O_DSYNC | O_SYNC | O_RSYNC | O_SHARE_DELETE | O_CLOEXEC | O_KEEPEXEC

(** POSIX permission bitmask alias from {!Unix.file_perm}. *)
type file_perm = Unix.file_perm

(** [openfile path ~mode ~perm] delegates to {!Unix.openfile}. *)
let openfile (path : string) ~(mode : open_flag list) ~(perm : file_perm) : file_descr =
  Unix.openfile path mode perm

(** Closes an open descriptor via {!Unix.close}. *)
let close = Unix.close

(** Flushes descriptor buffers to disk via {!Unix.fsync}. *)
let fsync = Unix.fsync

(** [read fd ~buf ~pos ~len] delegates to {!Unix.read}. *)
let read (fd : file_descr) ~(buf : bytes) ~(pos : int) ~(len : int) : int =
  Unix.read fd buf pos len

(** [write fd ~buf ~pos ~len] delegates to {!Unix.write}. *)
let write (fd : file_descr) ~(buf : bytes) ~(pos : int) ~(len : int) : int =
  Unix.write fd buf pos len

(** [single_write fd ~buf ~pos ~len] delegates to {!Unix.single_write}. *)
let single_write (fd : file_descr) ~(buf : bytes) ~(pos : int) ~(len : int) : int =
  Unix.single_write fd buf pos len

(** [write_substring fd ~buf ~pos ~len] delegates to {!Unix.write_substring}. *)
let write_substring (fd : file_descr) ~(buf : string) ~(pos : int) ~(len : int) : int =
  Unix.write_substring fd buf pos len

(** [single_write_substring fd ~buf ~pos ~len] delegates to {!Unix.single_write_substring}. *)
let single_write_substring (fd : file_descr) ~(buf : string) ~(pos : int) ~(len : int) : int =
  Unix.single_write_substring fd buf pos len

(** Wraps a descriptor in an [in_channel] via {!Unix.in_channel_of_descr}. *)
let in_channel_of_descr = Unix.in_channel_of_descr

(** Wraps a descriptor in an [out_channel] via {!Unix.out_channel_of_descr}. *)
let out_channel_of_descr = Unix.out_channel_of_descr

(** Extracts the descriptor of an [in_channel] via {!Unix.descr_of_in_channel}. *)
let descr_of_in_channel = Unix.descr_of_in_channel

(** Extracts the descriptor of an [out_channel] via {!Unix.descr_of_out_channel}. *)
let descr_of_out_channel = Unix.descr_of_out_channel

(** Seek origin re-exported from {!Unix.seek_command}. *)
type seek_command = Unix.seek_command =
  | SEEK_SET | SEEK_CUR | SEEK_END

(** [lseek fd ofs ~mode] delegates to {!Unix.lseek}. *)
let lseek (fd : file_descr) (ofs : int) ~(mode : seek_command) : int = Unix.lseek fd ofs mode

(** [truncate path ~len] delegates to {!Unix.truncate}. *)
let truncate (path : string) ~(len : int) : unit = Unix.truncate path len

(** [ftruncate fd ~len] delegates to {!Unix.ftruncate}. *)
let ftruncate (fd : file_descr) ~(len : int) : unit = Unix.ftruncate fd len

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

(** Queries file metadata via {!Unix.stat}. *)
let stat = Unix.stat

(** Queries file metadata without following symlinks via {!Unix.lstat}. *)
let lstat = Unix.lstat

(** Queries descriptor metadata via {!Unix.fstat}. *)
let fstat = Unix.fstat

(** Tests whether a descriptor is a terminal via {!Unix.isatty}. *)
let isatty = Unix.isatty

(** Labeled 64-bit file offset and metadata submodule. *)
module LargeFile = struct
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

  (** [lseek fd ofs ~mode] delegates to {!Unix.LargeFile.lseek}. *)
  let lseek (fd : file_descr) (ofs : int64) ~(mode : seek_command) : int64 =
    Unix.LargeFile.lseek fd ofs mode

  (** [truncate path ~len] delegates to {!Unix.LargeFile.truncate}. *)
  let truncate (path : string) ~(len : int64) : unit = Unix.LargeFile.truncate path len

  (** [ftruncate fd ~len] delegates to {!Unix.LargeFile.ftruncate}. *)
  let ftruncate (fd : file_descr) ~(len : int64) : unit = Unix.LargeFile.ftruncate fd len

  (** Queries 64-bit file metadata via {!Unix.LargeFile.stat}. *)
  let stat = Unix.LargeFile.stat

  (** Queries 64-bit file metadata without following symlinks via {!Unix.LargeFile.lstat}. *)
  let lstat = Unix.LargeFile.lstat

  (** Queries 64-bit descriptor metadata via {!Unix.LargeFile.fstat}. *)
  let fstat = Unix.LargeFile.fstat
end

(** [map_file fd ?pos ~kind ~layout ~shared ~dims] delegates directly to {!Unix.map_file} ([OSEC-2026-22]). *)
let map_file
    (fd : file_descr)
    ?(pos : int64 option)
    ~(kind : ('a, 'b) Bigarray.kind)
    ~(layout : 'c Bigarray.layout)
    ~(shared : bool)
    ~(dims : int array) : ('a, 'b, 'c) Bigarray.Genarray.t =
  Unix.map_file fd ?pos kind layout shared dims

(** Removes a directory entry via {!Unix.unlink}. *)
let unlink = Unix.unlink

(** [rename ~src ~dst] delegates to {!Unix.rename}. *)
let rename ~(src : string) ~(dst : string) : unit = Unix.rename src dst

(** [link ?follow ~src ~dst] delegates to {!Unix.link}. *)
let link ?(follow : bool option) ~(src : string) ~(dst : string) : unit =
  Unix.link ?follow src dst

(** [symlink ?to_dir ~src ~dst] delegates to {!Unix.symlink}. *)
let symlink ?(to_dir : bool option) ~(src : string) ~(dst : string) : unit =
  Unix.symlink ?to_dir src dst

(** Reads symbolic link target via {!Unix.readlink}. *)
let readlink = Unix.readlink

(** Resolves canonical absolute path via {!Unix.realpath}. *)
let realpath = Unix.realpath

(** Reports host symbolic-link support via {!Unix.has_symlink}. *)
let has_symlink = Unix.has_symlink

(** [chmod path ~perm] delegates to {!Unix.chmod}. *)
let chmod (path : string) ~(perm : file_perm) : unit = Unix.chmod path perm

(** [fchmod fd ~perm] delegates to {!Unix.fchmod}. *)
let fchmod (fd : file_descr) ~(perm : file_perm) : unit = Unix.fchmod fd perm

(** [chown path ~uid ~gid] delegates to {!Unix.chown}. *)
let chown (path : string) ~(uid : int) ~(gid : int) : unit = Unix.chown path uid gid

(** [fchown fd ~uid ~gid] delegates to {!Unix.fchown}. *)
let fchown (fd : file_descr) ~(uid : int) ~(gid : int) : unit = Unix.fchown fd uid gid

(** Updates file-creation mask via {!Unix.umask}. *)
let umask = Unix.umask

(** Access permissions re-exported from {!Unix.access_permission}. *)
type access_permission = Unix.access_permission =
  | R_OK | W_OK | X_OK | F_OK

(** [access path ~perm] delegates to {!Unix.access}. *)
let access (path : string) ~(perm : access_permission list) : unit = Unix.access path perm

(** [dup ?cloexec fd] delegates to {!Unix.dup}. *)
let dup ?(cloexec : bool option) (fd : file_descr) : file_descr = Unix.dup ?cloexec fd

(** [dup2 ?cloexec ~src ~dst] delegates to {!Unix.dup2}. *)
let dup2 ?(cloexec : bool option) ~(src : file_descr) ~(dst : file_descr) : unit =
  Unix.dup2 ?cloexec src dst

(** Enables non-blocking mode via {!Unix.set_nonblock}. *)
let set_nonblock = Unix.set_nonblock

(** Clears non-blocking mode via {!Unix.clear_nonblock}. *)
let clear_nonblock = Unix.clear_nonblock

(** Enables close-on-exec via {!Unix.set_close_on_exec}. *)
let set_close_on_exec = Unix.set_close_on_exec

(** Clears close-on-exec via {!Unix.clear_close_on_exec}. *)
let clear_close_on_exec = Unix.clear_close_on_exec

(** [mkdir path ~perm] delegates to {!Unix.mkdir}. *)
let mkdir (path : string) ~(perm : file_perm) : unit = Unix.mkdir path perm

(** Removes an empty directory via {!Unix.rmdir}. *)
let rmdir = Unix.rmdir

(** Changes current working directory via {!Unix.chdir}. *)
let chdir = Unix.chdir

(** Returns current working directory via {!Unix.getcwd}. *)
let getcwd = Unix.getcwd

(** Changes root directory via {!Unix.chroot}. *)
let chroot = Unix.chroot

(** Directory handle re-exported from {!Unix.dir_handle}. *)
type dir_handle = Unix.dir_handle

(** Opens a directory stream via {!Unix.opendir}. *)
let opendir = Unix.opendir

(** Reads next directory entry via {!Unix.readdir}. *)
let readdir = Unix.readdir

(** Rewinds a directory stream via {!Unix.rewinddir}. *)
let rewinddir = Unix.rewinddir

(** Closes a directory stream via {!Unix.closedir}. *)
let closedir = Unix.closedir

(** [pipe ?cloexec ()] delegates to {!Unix.pipe}. *)
let pipe ?(cloexec : bool option) () : file_descr * file_descr = Unix.pipe ?cloexec ()

(** [mkfifo path ~perm] delegates to {!Unix.mkfifo}. *)
let mkfifo (path : string) ~(perm : file_perm) : unit = Unix.mkfifo path perm

(** [create_process ~prog ~args ~stdin ~stdout ~stderr] delegates to {!Unix.create_process}. *)
let create_process
    ~(prog : string)
    ~(args : string array)
    ~(stdin : file_descr)
    ~(stdout : file_descr)
    ~(stderr : file_descr) : int =
  Unix.create_process prog args stdin stdout stderr

(** [create_process_env ~prog ~args ~env ~stdin ~stdout ~stderr] delegates to {!Unix.create_process_env}. *)
let create_process_env
    ~(prog : string)
    ~(args : string array)
    ~(env : string array)
    ~(stdin : file_descr)
    ~(stdout : file_descr)
    ~(stderr : file_descr) : int =
  Unix.create_process_env prog args env stdin stdout stderr

(** Spawns a shell command reading its stdout via {!Unix.open_process_in}. *)
let open_process_in = Unix.open_process_in

(** Spawns a shell command writing its stdin via {!Unix.open_process_out}. *)
let open_process_out = Unix.open_process_out

(** Spawns a shell command with bidirectional pipes via {!Unix.open_process}. *)
let open_process = Unix.open_process

(** [open_process_full cmd ~env] delegates to {!Unix.open_process_full}. *)
let open_process_full (cmd : string) ~(env : string array) :
    Stdlib.in_channel * Stdlib.out_channel * Stdlib.in_channel =
  Unix.open_process_full cmd env

(** [open_process_args prog ~args] delegates to {!Unix.open_process_args}. *)
let open_process_args (prog : string) ~(args : string array) :
    Stdlib.in_channel * Stdlib.out_channel =
  Unix.open_process_args prog args

(** [open_process_args_in prog ~args] delegates to {!Unix.open_process_args_in}. *)
let open_process_args_in (prog : string) ~(args : string array) : Stdlib.in_channel =
  Unix.open_process_args_in prog args

(** [open_process_args_out prog ~args] delegates to {!Unix.open_process_args_out}. *)
let open_process_args_out (prog : string) ~(args : string array) : Stdlib.out_channel =
  Unix.open_process_args_out prog args

(** [open_process_args_full prog ~args ~env] delegates to {!Unix.open_process_args_full}. *)
let open_process_args_full
    (prog : string)
    ~(args : string array)
    ~(env : string array) : Stdlib.in_channel * Stdlib.out_channel * Stdlib.in_channel =
  Unix.open_process_args_full prog args env

(** Returns child PID for an input process channel via {!Unix.process_in_pid}. *)
let process_in_pid = Unix.process_in_pid

(** Returns child PID for an output process channel via {!Unix.process_out_pid}. *)
let process_out_pid = Unix.process_out_pid

(** Returns child PID for a bidirectional process channel pair via {!Unix.process_pid}. *)
let process_pid = Unix.process_pid

(** Returns child PID for a 3-channel process triple via {!Unix.process_full_pid}. *)
let process_full_pid = Unix.process_full_pid

(** Closes a process input channel and awaits exit status via {!Unix.close_process_in}. *)
let close_process_in = Unix.close_process_in

(** Closes a process output channel and awaits exit status via {!Unix.close_process_out}. *)
let close_process_out = Unix.close_process_out

(** Closes bidirectional process channels and awaits exit status via {!Unix.close_process}. *)
let close_process = Unix.close_process

(** Closes all three process channels and awaits exit status via {!Unix.close_process_full}. *)
let close_process_full = Unix.close_process_full

(** [select ~read ~write ~except ~timeout] delegates to {!Unix.select}. *)
let select
    ~(read : file_descr list)
    ~(write : file_descr list)
    ~(except : file_descr list)
    ~(timeout : float) : file_descr list * file_descr list * file_descr list =
  Unix.select read write except timeout

(** Advisory lock commands re-exported from {!Unix.lock_command}. *)
type lock_command = Unix.lock_command =
  | F_ULOCK | F_LOCK | F_TLOCK | F_TEST | F_RLOCK | F_TRLOCK

(** [lockf fd ~mode ~len] delegates to {!Unix.lockf}. *)
let lockf (fd : file_descr) ~(mode : lock_command) ~(len : int) : unit =
  Unix.lockf fd mode len

(** [kill ~pid ~signal] delegates to {!Unix.kill}. *)
let kill ~(pid : int) ~(signal : int) : unit = Unix.kill pid signal

(** Signal mask commands re-exported from {!Unix.sigprocmask_command}. *)
type sigprocmask_command = Unix.sigprocmask_command =
  | SIG_SETMASK
  | SIG_BLOCK
  | SIG_UNBLOCK

(** [sigprocmask ~mode sigs] delegates to {!Unix.sigprocmask}. *)
let sigprocmask ~(mode : sigprocmask_command) (sigs : int list) : int list =
  Unix.sigprocmask mode sigs

(** Queries pending blocked signals via {!Unix.sigpending}. *)
let sigpending = Unix.sigpending

(** Blocks awaiting a masked signal via {!Unix.sigwait}. *)
let sigwait = Unix.sigwait

(** Suspends execution until signal delivery via {!Unix.pause}. *)
let pause = Unix.pause

(** Returns current epoch time in whole seconds via {!Unix.time}. *)
let time = Unix.time

(** Returns high-resolution epoch time via {!Unix.gettimeofday}. *)
let gettimeofday = Unix.gettimeofday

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

(** Converts epoch seconds to UTC breakdown via {!Unix.gmtime}. *)
let gmtime = Unix.gmtime

(** Converts epoch seconds to local-timezone breakdown via {!Unix.localtime}. *)
let localtime = Unix.localtime

(** Normalizes local-timezone calendar breakdown via {!Unix.mktime}. *)
let mktime = Unix.mktime

(** Schedules [SIGALRM] in whole seconds via {!Unix.alarm}. *)
let alarm = Unix.alarm

(** Sleeps for whole seconds via {!Unix.sleep}. *)
let sleep = Unix.sleep

(** Sleeps for fractional seconds via {!Unix.sleepf}. *)
let sleepf = Unix.sleepf

(** [utimes path ~access ~modif] delegates to {!Unix.utimes}. *)
let utimes (path : string) ~(access : float) ~(modif : float) : unit =
  Unix.utimes path access modif

(** CPU accounting times re-exported from {!Unix.process_times}. *)
type process_times = Unix.process_times = {
  tms_utime : float;
  tms_stime : float;
  tms_cutime : float;
  tms_cstime : float;
}

(** Queries cumulative process CPU times via {!Unix.times}. *)
let times = Unix.times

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

(** Queries an interval timer via {!Unix.getitimer}. *)
let getitimer = Unix.getitimer

(** Arms or disarms an interval timer via {!Unix.setitimer}. *)
let setitimer = Unix.setitimer

(** Returns real user ID via {!Unix.getuid}. *)
let getuid = Unix.getuid

(** Returns effective user ID via {!Unix.geteuid}. *)
let geteuid = Unix.geteuid

(** Sets process user ID via {!Unix.setuid}. *)
let setuid = Unix.setuid

(** Returns real group ID via {!Unix.getgid}. *)
let getgid = Unix.getgid

(** Returns effective group ID via {!Unix.getegid}. *)
let getegid = Unix.getegid

(** Sets process group ID via {!Unix.setgid}. *)
let setgid = Unix.setgid

(** Returns supplementary group IDs via {!Unix.getgroups}. *)
let getgroups = Unix.getgroups

(** Initializes supplementary groups via {!Unix.initgroups}. *)
let initgroups = Unix.initgroups

(** Creates a new session via {!Unix.setsid}. *)
let setsid = Unix.setsid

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

(** Queries session login username via {!Unix.getlogin}. *)
let getlogin = Unix.getlogin

(** Queries password entry by username via {!Unix.getpwnam}. *)
let getpwnam = Unix.getpwnam

(** Queries group entry by group name via {!Unix.getgrnam}. *)
let getgrnam = Unix.getgrnam

(** Queries password entry by user ID via {!Unix.getpwuid}. *)
let getpwuid = Unix.getpwuid

(** Queries group entry by group ID via {!Unix.getgrgid}. *)
let getgrgid = Unix.getgrgid

(** Network address type re-exported from {!Unix.inet_addr}. *)
type inet_addr = Unix.inet_addr

(** Parses textual IPv4/IPv6 literal via {!Unix.inet_addr_of_string}. *)
let inet_addr_of_string = Unix.inet_addr_of_string

(** Formats network address as text via {!Unix.string_of_inet_addr}. *)
let string_of_inet_addr = Unix.string_of_inet_addr

(** Wildcard IPv4 address ([0.0.0.0]). *)
let inet_addr_any = Unix.inet_addr_any

(** Loopback IPv4 address ([127.0.0.1]). *)
let inet_addr_loopback = Unix.inet_addr_loopback

(** Wildcard IPv6 address ([::]). *)
let inet6_addr_any = Unix.inet6_addr_any

(** Loopback IPv6 address ([::1]). *)
let inet6_addr_loopback = Unix.inet6_addr_loopback

(** Tests whether an {!inet_addr} is IPv6 via {!Unix.is_inet6_addr}. *)
let is_inet6_addr = Unix.is_inet6_addr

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

(** [socket ?cloexec ~domain ~kind ~protocol] delegates to {!Unix.socket}. *)
let socket
    ?(cloexec : bool option)
    ~(domain : socket_domain)
    ~(kind : socket_type)
    ~(protocol : int) : file_descr =
  Unix.socket ?cloexec domain kind protocol

(** Derives {!socket_domain} of a {!sockaddr} via {!Unix.domain_of_sockaddr}. *)
let domain_of_sockaddr = Unix.domain_of_sockaddr

(** [socketpair ?cloexec ~domain ~kind ~protocol] delegates to {!Unix.socketpair}. *)
let socketpair
    ?(cloexec : bool option)
    ~(domain : socket_domain)
    ~(kind : socket_type)
    ~(protocol : int) : file_descr * file_descr =
  Unix.socketpair ?cloexec domain kind protocol

(** [accept ?cloexec sock] delegates to {!Unix.accept}. *)
let accept ?(cloexec : bool option) (sock : file_descr) : file_descr * sockaddr =
  Unix.accept ?cloexec sock

(** [bind sock ~addr] delegates to {!Unix.bind}. *)
let bind (sock : file_descr) ~(addr : sockaddr) : unit = Unix.bind sock addr

(** [connect sock ~addr] delegates to {!Unix.connect}. *)
let connect (sock : file_descr) ~(addr : sockaddr) : unit = Unix.connect sock addr

(** [listen sock ~max] delegates to {!Unix.listen}. *)
let listen (sock : file_descr) ~(max : int) : unit = Unix.listen sock max

(** Shutdown direction re-exported from {!Unix.shutdown_command}. *)
type shutdown_command = Unix.shutdown_command =
  | SHUTDOWN_RECEIVE
  | SHUTDOWN_SEND
  | SHUTDOWN_ALL

(** [shutdown sock ~mode] delegates to {!Unix.shutdown}. *)
let shutdown (sock : file_descr) ~(mode : shutdown_command) : unit = Unix.shutdown sock mode

(** Queries bound local socket address via {!Unix.getsockname}. *)
let getsockname = Unix.getsockname

(** Queries connected remote peer address via {!Unix.getpeername}. *)
let getpeername = Unix.getpeername

(** Message flags re-exported from {!Unix.msg_flag}. *)
type msg_flag = Unix.msg_flag =
  | MSG_OOB | MSG_DONTROUTE | MSG_PEEK

(** [recv sock ~buf ~pos ~len ~mode] delegates to {!Unix.recv}. *)
let recv
    (sock : file_descr)
    ~(buf : bytes)
    ~(pos : int)
    ~(len : int)
    ~(mode : msg_flag list) : int =
  Unix.recv sock buf pos len mode

(** [recvfrom sock ~buf ~pos ~len ~mode] delegates to {!Unix.recvfrom}. *)
let recvfrom
    (sock : file_descr)
    ~(buf : bytes)
    ~(pos : int)
    ~(len : int)
    ~(mode : msg_flag list) : int * sockaddr =
  Unix.recvfrom sock buf pos len mode

(** [send sock ~buf ~pos ~len ~mode] delegates to {!Unix.send}. *)
let send
    (sock : file_descr)
    ~(buf : bytes)
    ~(pos : int)
    ~(len : int)
    ~(mode : msg_flag list) : int =
  Unix.send sock buf pos len mode

(** [send_substring sock ~buf ~pos ~len ~mode] delegates to {!Unix.send_substring}. *)
let send_substring
    (sock : file_descr)
    ~(buf : string)
    ~(pos : int)
    ~(len : int)
    ~(mode : msg_flag list) : int =
  Unix.send_substring sock buf pos len mode

(** [sendto sock ~buf ~pos ~len ~mode ~addr] delegates to {!Unix.sendto}. *)
let sendto
    (sock : file_descr)
    ~(buf : bytes)
    ~(pos : int)
    ~(len : int)
    ~(mode : msg_flag list)
    ~(addr : sockaddr) : int =
  Unix.sendto sock buf pos len mode addr

(** [sendto_substring sock ~buf ~pos ~len ~mode ~addr] delegates to {!Unix.sendto_substring}. *)
let sendto_substring
    (sock : file_descr)
    ~(buf : string)
    ~(pos : int)
    ~(len : int)
    ~(mode : msg_flag list)
    ~(addr : sockaddr) : int =
  Unix.sendto_substring sock buf pos len mode addr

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

(** Queries boolean socket option via {!Unix.getsockopt}. *)
let getsockopt = Unix.getsockopt

(** Updates boolean socket option via {!Unix.setsockopt}. *)
let setsockopt = Unix.setsockopt

(** Queries integer socket option via {!Unix.getsockopt_int}. *)
let getsockopt_int = Unix.getsockopt_int

(** Updates integer socket option via {!Unix.setsockopt_int}. *)
let setsockopt_int = Unix.setsockopt_int

(** Queries optional-integer socket option via {!Unix.getsockopt_optint}. *)
let getsockopt_optint = Unix.getsockopt_optint

(** Updates optional-integer socket option via {!Unix.setsockopt_optint}. *)
let setsockopt_optint = Unix.setsockopt_optint

(** Queries floating-point socket option via {!Unix.getsockopt_float}. *)
let getsockopt_float = Unix.getsockopt_float

(** Updates floating-point socket option via {!Unix.setsockopt_float}. *)
let setsockopt_float = Unix.setsockopt_float

(** Queries and clears asynchronous socket error via {!Unix.getsockopt_error}. *)
let getsockopt_error = Unix.getsockopt_error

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

(** Returns local network host name via {!Unix.gethostname}. *)
let gethostname = Unix.gethostname

(** Resolves host name via {!Unix.gethostbyname}. *)
let gethostbyname = Unix.gethostbyname

(** Reverse-resolves network address via {!Unix.gethostbyaddr}. *)
let gethostbyaddr = Unix.gethostbyaddr

(** Queries protocol entry by name via {!Unix.getprotobyname}. *)
let getprotobyname = Unix.getprotobyname

(** Queries protocol entry by number via {!Unix.getprotobynumber}. *)
let getprotobynumber = Unix.getprotobynumber

(** [getservbyname name ~protocol] delegates to {!Unix.getservbyname}. *)
let getservbyname (name : string) ~(protocol : string) : service_entry =
  Unix.getservbyname name protocol

(** [getservbyport port ~protocol] delegates to {!Unix.getservbyport}. *)
let getservbyport (port : int) ~(protocol : string) : service_entry =
  Unix.getservbyport port protocol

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

(** [getaddrinfo host service ~mode] delegates to {!Unix.getaddrinfo}. *)
let getaddrinfo (host : string) (service : string) ~(mode : getaddrinfo_option list) :
    addr_info list =
  Unix.getaddrinfo host service mode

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

(** [getnameinfo addr ~mode] delegates to {!Unix.getnameinfo}. *)
let getnameinfo (addr : sockaddr) ~(mode : getnameinfo_option list) : name_info =
  Unix.getnameinfo addr mode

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

(** Reads terminal attributes via {!Unix.tcgetattr}. *)
let tcgetattr = Unix.tcgetattr

(** [tcsetattr fd ~mode tio] delegates to {!Unix.tcsetattr}. *)
let tcsetattr (fd : file_descr) ~(mode : setattr_when) (tio : terminal_io) : unit =
  Unix.tcsetattr fd mode tio

(** [tcsendbreak fd ~duration] delegates to {!Unix.tcsendbreak}. *)
let tcsendbreak (fd : file_descr) ~(duration : int) : unit =
  Unix.tcsendbreak fd duration

(** Drains queued terminal output via {!Unix.tcdrain}. *)
let tcdrain = Unix.tcdrain

(** Terminal flush queue selector re-exported from {!Unix.flush_queue}. *)
type flush_queue = Unix.flush_queue =
  | TCIFLUSH
  | TCOFLUSH
  | TCIOFLUSH

(** [tcflush fd ~mode] delegates to {!Unix.tcflush}. *)
let tcflush (fd : file_descr) ~(mode : flush_queue) : unit = Unix.tcflush fd mode

(** Terminal flow-control action re-exported from {!Unix.flow_action}. *)
type flow_action = Unix.flow_action =
  | TCOOFF
  | TCOON
  | TCIOFF
  | TCION

(** [tcflow fd ~mode] delegates to {!Unix.tcflow}. *)
let tcflow (fd : file_descr) ~(mode : flow_action) : unit = Unix.tcflow fd mode
