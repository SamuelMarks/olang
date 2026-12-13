(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 companion system library module: [Unix] — POSIX syscall bindings,
    socket/process helpers, and [OSEC-2026-22] overflow-hardened [map_file]. *)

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

(** Raised by [Unix] system calls on OS error. *)
exception Unix_error of error * string * string

(** Termination or stop status of a child process. *)
type process_status =
  | WEXITED of int
  | WSIGNALED of int
  | WSTOPPED of int

(** Flags passed to [waitpid]. *)
type wait_flag =
  | WNOHANG
  | WUNTRACED

(** OS file descriptor (`int` on POSIX). *)
type file_descr = [ `Unix_file_descr of int ]

(** Zero-cost projection from raw integer descriptor to {!file_descr}. *)
external fd_of_int : int -> file_descr = "%identity"

(** Standard descriptors (`0`, `1`, `2`). *)
let stdin : file_descr = fd_of_int 0
let stdout : file_descr = fd_of_int 1
let stderr : file_descr = fd_of_int 2

(** Flags passed to [openfile]. *)
type open_flag =
  | O_RDONLY | O_WRONLY | O_RDWR | O_NONBLOCK | O_APPEND | O_CREAT | O_TRUNC | O_EXCL
  | O_NOCTTY | O_DSYNC | O_SYNC | O_RSYNC | O_SHARE_DELETE | O_CLOEXEC | O_KEEPEXEC

(** POSIX octal permission bitmask. *)
type file_perm = int

(** Anchor origin for [lseek]. *)
type seek_command = [ `Unix_seek_command of int ] =
  | SEEK_SET
  | SEEK_CUR
  | SEEK_END

(** Classification of filesystem inodes. *)
type file_kind = [ `Unix_file_kind of int ] =
  | S_REG | S_DIR | S_CHR | S_BLK | S_LNK | S_FIFO | S_SOCK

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

(** Access permission flags. *)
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

(** Raw 4-byte (IPv4) or 16-byte (IPv6) network byte-order string. *)
type inet_addr = string

(** Socket protocol families. *)
type socket_domain =
  | PF_UNIX | PF_INET | PF_INET6

(** Socket types. *)
type socket_type =
  | SOCK_STREAM | SOCK_DGRAM | SOCK_RAW | SOCK_SEQPACKET

(** Socket endpoint addresses. *)
type sockaddr =
  | ADDR_UNIX of string
  | ADDR_INET of inet_addr * int

(** Shutdown directions. *)
type shutdown_command =
  | SHUTDOWN_RECEIVE | SHUTDOWN_SEND | SHUTDOWN_ALL

(** Socket message flags. *)
type msg_flag =
  | MSG_OOB | MSG_DONTROUTE | MSG_PEEK

(** Boolean socket options. *)
type socket_bool_option =
  | SO_DEBUG | SO_BROADCAST | SO_REUSEADDR | SO_KEEPALIVE | SO_DONTROUTE
  | SO_OOBINLINE | SO_ACCEPTCONN | TCP_NODELAY | IPV6_ONLY | SO_REUSEPORT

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

(** ASCII line-feed (`0x0A`). *)
let nl : string = String.make 1 (Char.chr 10)

(** Registers [Unix.Unix_error] with [Callback] and [Printexc] at startup. *)
let () =
  Callback.register_exception "Unix.Unix_error" (Unix_error (E2BIG, "", ""))

(** Low-level `olang-rt` POSIX C ABI externals. *)
external error_message : error -> string = "caml_unix_error_message"
external unsafe_environment : unit -> string array = "caml_unix_environment_unsafe"
external putenv : string -> string -> unit = "caml_unix_putenv"
external unsetenv : string -> unit = "caml_unix_unsetenv"
external execv : string -> string array -> 'a = "caml_unix_execv"
external execve : string -> string array -> string array -> 'a = "caml_unix_execve"
external execvp : string -> string array -> 'a = "caml_unix_execvp"
external execvpe : string -> string array -> string array -> 'a = "caml_unix_execvpe"
external fork : unit -> int = "caml_unix_fork"
external wait : unit -> int * process_status = "caml_unix_wait"
external waitpid : wait_flag list -> int -> int * process_status = "caml_unix_waitpid"
external raw_exit : int -> 'a = "caml_unix_exit"
external getpid : unit -> int = "caml_unix_getpid"
external getppid : unit -> int = "caml_unix_getppid"
external nice : int -> int = "caml_unix_nice"
external openfile : string -> open_flag list -> file_perm -> file_descr = "caml_unix_open"
external close : file_descr -> unit = "caml_unix_close"
external fsync : file_descr -> unit = "caml_unix_fsync"
external raw_read : file_descr -> bytes -> int -> int -> int = "caml_unix_read"
external raw_write : file_descr -> bytes -> int -> int -> int = "caml_unix_write"
external raw_single_write : file_descr -> bytes -> int -> int -> int = "caml_unix_single_write"
external in_channel_of_descr : file_descr -> Stdlib.in_channel = "caml_ml_open_descriptor_in"
external out_channel_of_descr : file_descr -> Stdlib.out_channel = "caml_ml_open_descriptor_out"
external descr_of_in_channel : Stdlib.in_channel -> file_descr = "caml_channel_descriptor"
external descr_of_out_channel : Stdlib.out_channel -> file_descr = "caml_channel_descriptor"
external lseek : file_descr -> int -> seek_command -> int = "caml_unix_lseek"
external truncate : string -> int -> unit = "caml_unix_truncate"
external ftruncate : file_descr -> int -> unit = "caml_unix_ftruncate"
external stat : string -> stats = "caml_unix_stat"
external lstat : string -> stats = "caml_unix_lstat"
external fstat : file_descr -> stats = "caml_unix_fstat"
external isatty : file_descr -> bool = "caml_unix_isatty"
external unlink : string -> unit = "caml_unix_unlink"
external rename : string -> string -> unit = "caml_unix_rename"
external raw_link : bool option -> string -> string -> unit = "caml_unix_link"
external raw_symlink : bool option -> string -> string -> unit = "caml_unix_symlink"
external readlink : string -> string = "caml_unix_readlink"
external realpath : string -> string = "caml_unix_realpath"
external has_symlink : unit -> bool = "caml_unix_has_symlink"
external chmod : string -> file_perm -> unit = "caml_unix_chmod"
external fchmod : file_descr -> file_perm -> unit = "caml_unix_fchmod"
external chown : string -> int -> int -> unit = "caml_unix_chown"
external fchown : file_descr -> int -> int -> unit = "caml_unix_fchown"
external umask : int -> int = "caml_unix_umask"
external access : string -> access_permission list -> unit = "caml_unix_access"
external raw_dup : bool option -> file_descr -> file_descr = "caml_unix_dup"
external raw_dup2 : bool option -> file_descr -> file_descr -> unit = "caml_unix_dup2"
external set_nonblock : file_descr -> unit = "caml_unix_set_nonblock"
external clear_nonblock : file_descr -> unit = "caml_unix_clear_nonblock"
external set_close_on_exec : file_descr -> unit = "caml_unix_set_close_on_exec"
external clear_close_on_exec : file_descr -> unit = "caml_unix_clear_close_on_exec"
external mkdir : string -> file_perm -> unit = "caml_unix_mkdir"
external rmdir : string -> unit = "caml_unix_rmdir"
external chdir : string -> unit = "caml_unix_chdir"
external getcwd : unit -> string = "caml_unix_getcwd"
external opendir : string -> dir_handle = "caml_unix_opendir"
external readdir : dir_handle -> string = "caml_unix_readdir"
external rewinddir : dir_handle -> unit = "caml_unix_rewinddir"
external closedir : dir_handle -> unit = "caml_unix_closedir"
external raw_pipe : bool option -> unit -> file_descr * file_descr = "caml_unix_pipe"
external mkfifo : string -> file_perm -> unit = "caml_unix_mkfifo"

external raw_create_process :
  string -> string array -> file_descr -> file_descr -> file_descr -> int
  = "caml_unix_create_process"

external raw_create_process_env :
  string -> string array -> string array -> file_descr -> file_descr -> file_descr -> int
  = "caml_unix_create_process_bc" "caml_unix_create_process_native"

external select :
  file_descr list ->
  file_descr list ->
  file_descr list ->
  float ->
  file_descr list * file_descr list * file_descr list = "caml_unix_select"

external lockf : file_descr -> lock_command -> int -> unit = "caml_unix_lockf"
external kill : int -> int -> unit = "caml_unix_kill"

external sigprocmask : sigprocmask_command -> int list -> int list = "caml_unix_sigprocmask"
external sigpending : unit -> int list = "caml_unix_sigpending"
external pause : unit -> unit = "caml_unix_pause"
external time : unit -> float = "caml_unix_time"
external gettimeofday : unit -> float = "caml_unix_gettimeofday"
external gmtime : float -> tm = "caml_unix_gmtime"
external localtime : float -> tm = "caml_unix_localtime"
external mktime : tm -> float * tm = "caml_unix_mktime"
external sleepf : float -> unit = "caml_unix_sleep"
external times : unit -> process_times = "caml_unix_times"
external getuid : unit -> int = "caml_unix_getuid"
external geteuid : unit -> int = "caml_unix_geteuid"
external getgid : unit -> int = "caml_unix_getgid"
external getegid : unit -> int = "caml_unix_getegid"
external inet_addr_of_string : string -> inet_addr = "caml_unix_inet_addr_of_string"
external string_of_inet_addr : inet_addr -> string = "caml_unix_string_of_inet_addr"

external raw_socket :
  bool option -> socket_domain -> socket_type -> int -> file_descr = "caml_unix_socket"

external raw_socketpair :
  bool option -> socket_domain -> socket_type -> int -> file_descr * file_descr
  = "caml_unix_socketpair"

external raw_accept : bool option -> file_descr -> file_descr * sockaddr = "caml_unix_accept"
external bind : file_descr -> sockaddr -> unit = "caml_unix_bind"
external connect : file_descr -> sockaddr -> unit = "caml_unix_connect"
external listen : file_descr -> int -> unit = "caml_unix_listen"
external shutdown : file_descr -> shutdown_command -> unit = "caml_unix_shutdown"
external getsockname : file_descr -> sockaddr = "caml_unix_getsockname"
external getpeername : file_descr -> sockaddr = "caml_unix_getpeername"

external raw_recv : file_descr -> bytes -> int -> int -> msg_flag list -> int = "caml_unix_recv"

external raw_recvfrom :
  file_descr -> bytes -> int -> int -> msg_flag list -> int * sockaddr = "caml_unix_recvfrom"

external raw_send : file_descr -> bytes -> int -> int -> msg_flag list -> int = "caml_unix_send"

external raw_sendto :
  file_descr -> bytes -> int -> int -> msg_flag list -> sockaddr -> int
  = "caml_unix_sendto" "caml_unix_sendto_native"

external getsockopt : file_descr -> socket_bool_option -> bool = "caml_unix_getsockopt"
external setsockopt : file_descr -> socket_bool_option -> bool -> unit = "caml_unix_setsockopt"
external gethostname : unit -> string = "caml_unix_gethostname"
external getaddrinfo : string -> string -> getaddrinfo_option list -> addr_info list = "caml_unix_getaddrinfo"

(** Low-level validated `mmap` primitive invoked ONLY after [OSEC-2026-22] overflow checks pass. *)
external raw_map_file :
  file_descr ->
  int64 ->
  ('a, 'b) Bigarray.kind ->
  'c Bigarray.layout ->
  bool ->
  int array ->
  ('a, 'b, 'c) Bigarray.Genarray.t = "caml_unix_map_file_bytecode" "caml_unix_map_file"

(** 64-bit file offset and size operations. *)
module LargeFile = struct
  (** 64-bit metadata record. *)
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

  external lseek : file_descr -> int64 -> seek_command -> int64 = "caml_unix_lseek_64"
  external truncate : string -> int64 -> unit = "caml_unix_truncate_64"
  external ftruncate : file_descr -> int64 -> unit = "caml_unix_ftruncate_64"
  external stat : string -> stats = "caml_unix_stat_64"
  external lstat : string -> stats = "caml_unix_lstat_64"
  external fstat : file_descr -> stats = "caml_unix_fstat_64"
end

(** Registers a readable custom exception printer for [Unix_error]. *)
let () =
  Printexc.register_printer (function
    | Unix_error (err, fn_name, arg) ->
        Some ("Unix.Unix_error(" ^ error_message err ^ ", " ^ fn_name ^ ", " ^ arg ^ ")")
    | _ -> None)

(** [handle_unix_error fn x] prints formatted [Unix_error] diagnostics to [stderr] and exits `2`. *)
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

(** [environment ()] returns a defensive copy of [unsafe_environment ()]. *)
let environment () : string array = Array.copy (unsafe_environment ())

(** [getenv name] delegates to [Sys.getenv]. *)
let getenv (name : string) : string = Sys.getenv name

(** [_exit code] terminates immediately without flushing user buffers. *)
let _exit (code : int) : 'a = raw_exit code

(** [sleep secs] sleeps for [float_of_int secs] seconds. *)
let sleep (secs : int) : unit = if secs > 0 then sleepf (float_of_int secs)

(** Validates slice `[pos .. pos + len)` inside `blen` for descriptor read/write calls. *)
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

(** [write_substring fd str pos len] writes `str[pos .. pos + len - 1]`. *)
let write_substring (fd : file_descr) (str : string) (pos : int) (len : int) : int =
  check_slice "Unix.write_substring" (String.length str) pos len;
  if len = 0 then 0 else raw_write fd (Bytes.unsafe_of_string str) pos len

(** [single_write_substring fd str pos len] performs one OS write of string slice. *)
let single_write_substring (fd : file_descr) (str : string) (pos : int) (len : int) : int =
  check_slice "Unix.single_write_substring" (String.length str) pos len;
  if len = 0 then 0 else raw_single_write fd (Bytes.unsafe_of_string str) pos len

(** Optional `~cloexec` wrappers. *)
let link ?(follow : bool option) (src : string) (dst : string) : unit = raw_link follow src dst

let symlink ?(to_dir : bool option) (target : string) (link_path : string) : unit =
  raw_symlink to_dir target link_path

let dup ?(cloexec : bool option) (fd : file_descr) : file_descr = raw_dup cloexec fd

let dup2 ?(cloexec : bool option) (src : file_descr) (dst : file_descr) : unit =
  raw_dup2 cloexec src dst

let pipe ?(cloexec : bool option) () : file_descr * file_descr = raw_pipe cloexec ()

(** Process creation & pipe-channel tracking table protected by [proc_mtx]. *)
let create_process
    (prog : string)
    (args : string array)
    (fd_in : file_descr)
    (fd_out : file_descr)
    (fd_err : file_descr) : int =
  raw_create_process prog args fd_in fd_out fd_err

let create_process_env
    (prog : string)
    (args : string array)
    (env : string array)
    (fd_in : file_descr)
    (fd_out : file_descr)
    (fd_err : file_descr) : int =
  raw_create_process_env prog args env fd_in fd_out fd_err

(** Active subprocess table mapping opened descriptor numbers to child PIDs. *)
let proc_mtx : Mutex.t = Mutex.create ()
let proc_pids : (file_descr * int) list ref = ref []

(** Records `(fd, pid)` in [proc_pids]. *)
let register_proc (fd : file_descr) (pid : int) : unit =
  Mutex.protect proc_mtx (fun () -> proc_pids := (fd, pid) :: !proc_pids)

(** Extracts and removes PID associated with [fd] in [proc_pids]. *)
let take_proc_pid (fd : file_descr) : int =
  Mutex.protect proc_mtx (fun () ->
      let found = ref (-1) in
      let rec filter acc = function
        | [] -> List.rev acc
        | (k, p) :: rest ->
            if !found < 0 && k = fd then (
              found := p;
              List.rev_append acc rest)
            else
              filter ((k, p) :: acc) rest
      in
      proc_pids := filter [] !proc_pids;
      if !found < 0 then raise (Unix_error (EBADF, "close_process", "")) else !found)

(** Retries [waitpid [] pid] across `EINTR` interruptions. *)
let rec waitpid_non_intr (pid : int) : int * process_status =
  try waitpid [] pid with Unix_error (EINTR, _, _) -> waitpid_non_intr pid

(** [system cmd] spawns `/bin/sh -c cmd` and awaits its [process_status]. *)
let system (cmd : string) : process_status =
  let sh = if Sys.win32 then "cmd.exe" else "/bin/sh" in
  let flag = if Sys.win32 then "/c" else "-c" in
  let pid = create_process sh [| sh; flag; cmd |] stdin stdout stderr in
  snd (waitpid_non_intr pid)

(** [open_process_args_in prog args] spawns [prog] writing into a pipe read by the parent. *)
let open_process_args_in (prog : string) (args : string array) : Stdlib.in_channel =
  let p_read, p_write = pipe ~cloexec:true () in
  clear_close_on_exec p_write;
  match create_process prog args stdin p_write stderr with
  | pid ->
      close p_write;
      register_proc p_read pid;
      in_channel_of_descr p_read
  | exception exn_val ->
      close p_read;
      close p_write;
      raise exn_val

(** [open_process_args_out prog args] spawns [prog] reading from a pipe written by the parent. *)
let open_process_args_out (prog : string) (args : string array) : Stdlib.out_channel =
  let p_read, p_write = pipe ~cloexec:true () in
  clear_close_on_exec p_read;
  match create_process prog args p_read stdout stderr with
  | pid ->
      close p_read;
      register_proc p_write pid;
      out_channel_of_descr p_write
  | exception exn_val ->
      close p_read;
      close p_write;
      raise exn_val

(** [open_process_in cmd] runs `/bin/sh -c cmd` (or `cmd.exe /c cmd` on Windows) via [open_process_args_in]. *)
let open_process_in (cmd : string) : Stdlib.in_channel =
  let sh = if Sys.win32 then "cmd.exe" else "/bin/sh" in
  let flag = if Sys.win32 then "/c" else "-c" in
  open_process_args_in sh [| sh; flag; cmd |]

(** [open_process_out cmd] runs `/bin/sh -c cmd` (or `cmd.exe /c cmd` on Windows) via [open_process_args_out]. *)
let open_process_out (cmd : string) : Stdlib.out_channel =
  let sh = if Sys.win32 then "cmd.exe" else "/bin/sh" in
  let flag = if Sys.win32 then "/c" else "-c" in
  open_process_args_out sh [| sh; flag; cmd |]

(** [open_process cmd] opens bidirectional `(ic, oc)` pipes to `/bin/sh -c cmd` (or `cmd.exe /c cmd` on Windows). *)
let open_process (cmd : string) : Stdlib.in_channel * Stdlib.out_channel =
  let sh = if Sys.win32 then "cmd.exe" else "/bin/sh" in
  let flag = if Sys.win32 then "/c" else "-c" in
  let in_r, in_w = pipe ~cloexec:true () in
  let out_r, out_w = pipe ~cloexec:true () in
  clear_close_on_exec in_w;
  clear_close_on_exec out_r;
  match create_process sh [| sh; flag; cmd |] out_r in_w stderr with
  | pid ->
      close in_w;
      close out_r;
      register_proc in_r pid;
      (in_channel_of_descr in_r, out_channel_of_descr out_w)
  | exception exn_val ->
      close in_r;
      close in_w;
      close out_r;
      close out_w;
      raise exn_val

(** [close_process_in ic] closes [ic] and waits for its child process. *)
let close_process_in (ic : Stdlib.in_channel) : process_status =
  let pid = take_proc_pid (descr_of_in_channel ic) in
  In_channel.close ic;
  snd (waitpid_non_intr pid)

(** [close_process_out oc] flushes/closes [oc] and waits for its child process. *)
let close_process_out (oc : Stdlib.out_channel) : process_status =
  let pid = take_proc_pid (descr_of_out_channel oc) in
  Out_channel.close_noerr oc;
  snd (waitpid_non_intr pid)

(** [close_process (ic, oc)] closes both channels and waits for their child process. *)
let close_process ((ic, oc) : Stdlib.in_channel * Stdlib.out_channel) : process_status =
  let pid = take_proc_pid (descr_of_in_channel ic) in
  In_channel.close ic;
  Out_channel.close_noerr oc;
  snd (waitpid_non_intr pid)

(** Canonical IPv4/IPv6 wildcard and loopback constants. *)
let inet_addr_any : inet_addr = inet_addr_of_string "0.0.0.0"
let inet_addr_loopback : inet_addr = inet_addr_of_string "127.0.0.1"
let inet6_addr_any : inet_addr = inet_addr_of_string "::"
let inet6_addr_loopback : inet_addr = inet_addr_of_string "::1"

(** [is_inet6_addr addr] tests `String.length addr = 16`. *)
let is_inet6_addr (addr : inet_addr) : bool = String.length addr = 16

(** [domain_of_sockaddr sa] returns [PF_UNIX], [PF_INET], or [PF_INET6]. *)
let domain_of_sockaddr : sockaddr -> socket_domain = function
  | ADDR_UNIX _ -> PF_UNIX
  | ADDR_INET (ip, _) -> if is_inet6_addr ip then PF_INET6 else PF_INET

(** Socket wrappers with optional `~cloexec` and slice bounds validation. *)
let socket ?(cloexec : bool option) (dom : socket_domain) (typ : socket_type) (proto : int) :
    file_descr =
  raw_socket cloexec dom typ proto

let socketpair ?(cloexec : bool option) (dom : socket_domain) (typ : socket_type) (proto : int) :
    file_descr * file_descr =
  raw_socketpair cloexec dom typ proto

let accept ?(cloexec : bool option) (sock : file_descr) : file_descr * sockaddr =
  raw_accept cloexec sock

let recv (sock : file_descr) (buf : bytes) (pos : int) (len : int) (flags : msg_flag list) : int =
  check_slice "Unix.recv" (Bytes.length buf) pos len;
  raw_recv sock buf pos len flags

let recvfrom
    (sock : file_descr)
    (buf : bytes)
    (pos : int)
    (len : int)
    (flags : msg_flag list) : int * sockaddr =
  check_slice "Unix.recvfrom" (Bytes.length buf) pos len;
  raw_recvfrom sock buf pos len flags

let send (sock : file_descr) (buf : bytes) (pos : int) (len : int) (flags : msg_flag list) : int =
  check_slice "Unix.send" (Bytes.length buf) pos len;
  raw_send sock buf pos len flags

let send_substring
    (sock : file_descr)
    (str : string)
    (pos : int)
    (len : int)
    (flags : msg_flag list) : int =
  check_slice "Unix.send_substring" (String.length str) pos len;
  raw_send sock (Bytes.unsafe_of_string str) pos len flags

let sendto
    (sock : file_descr)
    (buf : bytes)
    (pos : int)
    (len : int)
    (flags : msg_flag list)
    (dest : sockaddr) : int =
  check_slice "Unix.sendto" (Bytes.length buf) pos len;
  raw_sendto sock buf pos len flags dest

let sendto_substring
    (sock : file_descr)
    (str : string)
    (pos : int)
    (len : int)
    (flags : msg_flag list)
    (dest : sockaddr) : int =
  check_slice "Unix.sendto_substring" (String.length str) pos len;
  raw_sendto sock (Bytes.unsafe_of_string str) pos len flags dest

(** Checked non-negative 64-bit multiplication raising [Invalid_argument] on overflow (`OSEC-2026-22`). *)
let checked_mul_nonneg64 (a : int64) (b : int64) : int64 =
  if Int64.compare a 0L < 0 || Int64.compare b 0L < 0 then
    invalid_arg "Unix.map_file: negative dimension or element size (OSEC-2026-22)";
  if a = 0L || b = 0L then
    0L
  else if Int64.compare a (Int64.div Int64.max_int b) > 0 then
    invalid_arg "Unix.map_file: dimension product overflow (OSEC-2026-22)"
  else
    Int64.mul a b

(** Checked non-negative 64-bit addition raising [Invalid_argument] on overflow (`OSEC-2026-22`). *)
let checked_add_nonneg64 (a : int64) (b : int64) : int64 =
  if Int64.compare a 0L < 0 || Int64.compare b 0L < 0 then
    invalid_arg "Unix.map_file: negative offset or byte length (OSEC-2026-22)";
  if Int64.compare a (Int64.sub Int64.max_int b) > 0 then
    invalid_arg "Unix.map_file: offset + mapping size overflow (OSEC-2026-22)"
  else
    Int64.add a b

(** Maximum 63-bit OCaml [int] representable as [int64] (`(1 lsl 62) - 1`). *)
let max_ocaml_int64 : int64 = Int64.of_int (-1 lsr 1)

(** [map_file fd ?pos kind layout shared dims] enforces OCaml 5.5.2 [OSEC-2026-22] checked
    dimension-product, inferred `-1` extent, and `pos + byte_size` overflow validation before
    delegating to [raw_map_file]. *)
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
  (* OSEC-2026-22: Verify total byte size fits in 63-bit OCaml int/addressable range and pos + total_bytes cannot wrap. *)
  if Int64.compare !stride_bytes max_ocaml_int64 > 0 then
    invalid_arg "Unix.map_file: total byte length overflows int (OSEC-2026-22)";
  ignore (checked_add_nonneg64 pos !stride_bytes);
  raw_map_file fd pos kind layout shared resolved
