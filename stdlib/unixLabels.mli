(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 companion system library module: [UnixLabels] — labeled-argument
    POSIX interface over [Unix] including [OSEC-2026-22]-hardened [map_file]. *)

(** Re-exported POSIX error codes from [Unix.error]. *)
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

(** Re-exported [Unix.Unix_error] exception. *)
exception Unix_error of error * string * string

(** [error_message err] returns a human-readable OS description of [err]. *)
val error_message : error -> string

(** [handle_unix_error fn x] prints uncaught [Unix_error] diagnostics and exits `2`. *)
val handle_unix_error : ('a -> 'b) -> 'a -> 'b

(** [environment ()] returns `"KEY=VALUE"` bindings of the process environment. *)
val environment : unit -> string array

(** [getenv name] looks up environment variable [name]. *)
val getenv : string -> string

(** [putenv name value] sets `name=value` in the process environment. *)
val putenv : string -> string -> unit

(** Child process status re-exported from [Unix.process_status]. *)
type process_status = Unix.process_status =
  | WEXITED of int
  | WSIGNALED of int
  | WSTOPPED of int

(** Wait flags re-exported from [Unix.wait_flag]. *)
type wait_flag = Unix.wait_flag =
  | WNOHANG
  | WUNTRACED

(** [execv ~prog ~args] replaces the current process image. *)
val execv : prog:string -> args:string array -> 'a

(** [execve ~prog ~args ~env] replaces the current process image with [env]. *)
val execve : prog:string -> args:string array -> env:string array -> 'a

(** [execvp ~prog ~args] searches `PATH` and replaces the current process image. *)
val execvp : prog:string -> args:string array -> 'a

(** [execvpe ~prog ~args ~env] searches `PATH` and replaces the current process image with [env]. *)
val execvpe : prog:string -> args:string array -> env:string array -> 'a

(** [fork ()] duplicates the calling process. *)
val fork : unit -> int

(** [wait ()] waits for any child process. *)
val wait : unit -> int * process_status

(** [waitpid ~mode pid] waits for child process [pid] with [mode] flags. *)
val waitpid : mode:wait_flag list -> int -> int * process_status

(** [system cmd] executes [cmd] through the host shell. *)
val system : string -> process_status

(** [_exit code] terminates immediately with exit status [code]. *)
val _exit : int -> 'a

(** [getpid ()] returns the current process ID. *)
val getpid : unit -> int

(** [getppid ()] returns the parent process ID. *)
val getppid : unit -> int

(** [nice inc] adjusts process scheduling priority. *)
val nice : int -> int

(** File descriptor type re-exported from [Unix.file_descr]. *)
type file_descr = Unix.file_descr

(** Standard input descriptor (`0`). *)
val stdin : file_descr

(** Standard output descriptor (`1`). *)
val stdout : file_descr

(** Standard error descriptor (`2`). *)
val stderr : file_descr

(** Open flags re-exported from [Unix.open_flag]. *)
type open_flag = Unix.open_flag =
  | O_RDONLY | O_WRONLY | O_RDWR | O_NONBLOCK | O_APPEND | O_CREAT | O_TRUNC | O_EXCL
  | O_NOCTTY | O_DSYNC | O_SYNC | O_RSYNC | O_SHARE_DELETE | O_CLOEXEC | O_KEEPEXEC

(** POSIX permission bitmask alias. *)
type file_perm = Unix.file_perm

(** [openfile path ~mode ~perm] opens or creates [path] with labeled [mode] and [perm]. *)
val openfile : string -> mode:open_flag list -> perm:file_perm -> file_descr

(** [close fd] closes [fd]. *)
val close : file_descr -> unit

(** [fsync fd] flushes [fd] kernel buffers to disk. *)
val fsync : file_descr -> unit

(** [read fd ~buf ~pos ~len] reads up to [len] bytes into [buf] at [pos]. *)
val read : file_descr -> buf:bytes -> pos:int -> len:int -> int

(** [write fd ~buf ~pos ~len] writes [len] bytes from [buf] at [pos]. *)
val write : file_descr -> buf:bytes -> pos:int -> len:int -> int

(** [single_write fd ~buf ~pos ~len] performs one OS write of [buf] slice. *)
val single_write : file_descr -> buf:bytes -> pos:int -> len:int -> int

(** [write_substring fd ~buf ~pos ~len] writes [len] bytes from string [buf] at [pos]. *)
val write_substring : file_descr -> buf:string -> pos:int -> len:int -> int

(** [single_write_substring fd ~buf ~pos ~len] performs one OS write of string [buf] slice. *)
val single_write_substring : file_descr -> buf:string -> pos:int -> len:int -> int

(** [in_channel_of_descr fd] wraps [fd] in an [in_channel]. *)
val in_channel_of_descr : file_descr -> Stdlib.in_channel

(** [out_channel_of_descr fd] wraps [fd] in an [out_channel]. *)
val out_channel_of_descr : file_descr -> Stdlib.out_channel

(** [descr_of_in_channel ic] extracts [fd] from [ic]. *)
val descr_of_in_channel : Stdlib.in_channel -> file_descr

(** [descr_of_out_channel oc] extracts [fd] from [oc]. *)
val descr_of_out_channel : Stdlib.out_channel -> file_descr

(** Seek origin re-exported from [Unix.seek_command]. *)
type seek_command = Unix.seek_command =
  | SEEK_SET | SEEK_CUR | SEEK_END

(** [lseek fd ofs ~mode] seeks [fd] according to [mode]. *)
val lseek : file_descr -> int -> mode:seek_command -> int

(** [truncate path ~len] resizes [path] to [len] bytes. *)
val truncate : string -> len:int -> unit

(** [ftruncate fd ~len] resizes [fd] to [len] bytes. *)
val ftruncate : file_descr -> len:int -> unit

(** File kind re-exported from [Unix.file_kind]. *)
type file_kind = Unix.file_kind =
  | S_REG | S_DIR | S_CHR | S_BLK | S_LNK | S_FIFO | S_SOCK

(** File metadata re-exported from [Unix.stats]. *)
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

(** [stat path] queries metadata of [path]. *)
val stat : string -> stats

(** [lstat path] queries metadata of [path] without following symlinks. *)
val lstat : string -> stats

(** [fstat fd] queries metadata of [fd]. *)
val fstat : file_descr -> stats

(** [isatty fd] tests whether [fd] refers to a terminal. *)
val isatty : file_descr -> bool

(** Labeled 64-bit file offset and size operations. *)
module rec LargeFile : sig
  (** [lseek fd ofs ~mode] repositions [fd] using a 64-bit offset. *)
  val lseek : file_descr -> int64 -> mode:seek_command -> int64

  (** [truncate path ~len] resizes [path] to 64-bit [len]. *)
  val truncate : string -> len:int64 -> unit

  (** [ftruncate fd ~len] resizes [fd] to 64-bit [len]. *)
  val ftruncate : file_descr -> len:int64 -> unit

  (** 64-bit metadata record re-exported from [Unix.LargeFile.stats]. *)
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

  (** [stat path] returns 64-bit metadata of [path]. *)
  val stat : string -> stats

  (** [lstat path] returns 64-bit metadata of [path] without following symlinks. *)
  val lstat : string -> stats

  (** [fstat fd] returns 64-bit metadata of [fd]. *)
  val fstat : file_descr -> stats
end

(** [map_file fd ?pos ~kind ~layout ~shared ~dims] memory-maps [fd] into a [Bigarray.Genarray.t]
    enforcing OCaml 5.5.2 [OSEC-2026-22] checked dimension-product and byte-length overflow
    validation via [Unix.map_file]. *)
val map_file :
  file_descr ->
  ?pos:int64 ->
  kind:[ `Ba_kind of 'a * 'b ] ->
  layout:[ `Ba_layout of 'c ] ->
  shared:bool ->
  dims:int array ->
  [ `Ba_genarray of 'a * 'b * 'c ]

(** [unlink path] removes link [path]. *)
val unlink : string -> unit

(** [rename ~src ~dst] renames [src] to [dst]. *)
val rename : src:string -> dst:string -> unit

(** [link ?follow ~src ~dst] creates hard link [dst] -> [src]. *)
val link : ?follow:bool -> src:string -> dst:string -> unit

(** [symlink ?to_dir ~src ~dst] creates symbolic link [dst] -> [src]. *)
val symlink : ?to_dir:bool -> src:string -> dst:string -> unit

(** [readlink path] reads symlink target of [path]. *)
val readlink : string -> string

(** [chmod path ~perm] updates permissions of [path]. *)
val chmod : string -> perm:file_perm -> unit

(** [fchmod fd ~perm] updates permissions of [fd]. *)
val fchmod : file_descr -> perm:file_perm -> unit

(** [chown path ~uid ~gid] updates owner/group of [path]. *)
val chown : string -> uid:int -> gid:int -> unit

(** [fchown fd ~uid ~gid] updates owner/group of [fd]. *)
val fchown : file_descr -> uid:int -> gid:int -> unit

(** Access permissions re-exported from [Unix.access_permission]. *)
type access_permission = Unix.access_permission =
  | R_OK | W_OK | X_OK | F_OK

(** [access path ~perm] checks access permissions [perm] on [path]. *)
val access : string -> perm:access_permission list -> unit

(** [dup ?cloexec fd] duplicates [fd]. *)
val dup : ?cloexec:bool -> file_descr -> file_descr

(** [dup2 ?cloexec ~src ~dst] duplicates [src] onto [dst]. *)
val dup2 : ?cloexec:bool -> src:file_descr -> dst:file_descr -> unit

(** [mkdir path ~perm] creates directory [path] with [perm]. *)
val mkdir : string -> perm:file_perm -> unit

(** [rmdir path] removes empty directory [path]. *)
val rmdir : string -> unit

(** [chdir path] changes current working directory. *)
val chdir : string -> unit

(** [getcwd ()] returns current working directory. *)
val getcwd : unit -> string

(** Directory handle re-exported from [Unix.dir_handle]. *)
type dir_handle = Unix.dir_handle

(** [opendir path] opens directory stream [path]. *)
val opendir : string -> dir_handle

(** [readdir dh] reads next entry from [dh]. *)
val readdir : dir_handle -> string

(** [rewinddir dh] rewinds [dh]. *)
val rewinddir : dir_handle -> unit

(** [closedir dh] closes [dh]. *)
val closedir : dir_handle -> unit

(** [pipe ?cloexec ()] creates an anonymous pipe `(read_fd, write_fd)`. *)
val pipe : ?cloexec:bool -> unit -> file_descr * file_descr

(** [create_process ~prog ~args ~stdin ~stdout ~stderr] spawns [prog] with labeled streams. *)
val create_process :
  prog:string ->
  args:string array ->
  stdin:file_descr ->
  stdout:file_descr ->
  stderr:file_descr ->
  int

(** [create_process_env ~prog ~args ~env ~stdin ~stdout ~stderr] spawns [prog] with [env]. *)
val create_process_env :
  prog:string ->
  args:string array ->
  env:string array ->
  stdin:file_descr ->
  stdout:file_descr ->
  stderr:file_descr ->
  int

(** [select ~read ~write ~except ~timeout] polls descriptor readiness. *)
val select :
  read:file_descr list ->
  write:file_descr list ->
  except:file_descr list ->
  timeout:float ->
  file_descr list * file_descr list * file_descr list

(** Advisory lock commands re-exported from [Unix.lock_command]. *)
type lock_command = Unix.lock_command =
  | F_ULOCK | F_LOCK | F_TLOCK | F_TEST | F_RLOCK | F_TRLOCK

(** [lockf fd ~mode ~len] applies advisory file lock [mode] over [len] bytes. *)
val lockf : file_descr -> mode:lock_command -> len:int -> unit

(** [kill ~pid ~signal] sends [signal] to [pid]. *)
val kill : pid:int -> signal:int -> unit

(** [gettimeofday ()] returns high-resolution epoch timestamp. *)
val gettimeofday : unit -> float

(** [sleepf secs] sleeps for fractional [secs] seconds. *)
val sleepf : float -> unit

(** Network address type re-exported from [Unix.inet_addr]. *)
type inet_addr = Unix.inet_addr

(** [inet_addr_of_string s] parses IPv4/IPv6 string [s]. *)
val inet_addr_of_string : string -> inet_addr

(** [string_of_inet_addr a] formats [a] as text. *)
val string_of_inet_addr : inet_addr -> string

(** Socket domain re-exported from [Unix.socket_domain]. *)
type socket_domain = Unix.socket_domain =
  | PF_UNIX | PF_INET | PF_INET6

(** Socket type re-exported from [Unix.socket_type]. *)
type socket_type = Unix.socket_type =
  | SOCK_STREAM | SOCK_DGRAM | SOCK_RAW | SOCK_SEQPACKET

(** Socket address re-exported from [Unix.sockaddr]. *)
type sockaddr = Unix.sockaddr =
  | ADDR_UNIX of string
  | ADDR_INET of inet_addr * int

(** [socket ?cloexec ~domain ~kind ~protocol] creates an unbound socket. *)
val socket :
  ?cloexec:bool -> domain:socket_domain -> kind:socket_type -> protocol:int -> file_descr

(** [bind sock ~addr] binds local [addr] to [sock]. *)
val bind : file_descr -> addr:sockaddr -> unit

(** [connect sock ~addr] connects [sock] to [addr]. *)
val connect : file_descr -> addr:sockaddr -> unit

(** [listen sock ~max] marks [sock] passive with backlog [max]. *)
val listen : file_descr -> max:int -> unit

(** [accept ?cloexec sock] accepts a connection on [sock]. *)
val accept : ?cloexec:bool -> file_descr -> file_descr * sockaddr

(** Message flags re-exported from [Unix.msg_flag]. *)
type msg_flag = Unix.msg_flag =
  | MSG_OOB | MSG_DONTROUTE | MSG_PEEK

(** [recv sock ~buf ~pos ~len ~mode] receives bytes on [sock]. *)
val recv : file_descr -> buf:bytes -> pos:int -> len:int -> mode:msg_flag list -> int

(** [send sock ~buf ~pos ~len ~mode] sends bytes on [sock]. *)
val send : file_descr -> buf:bytes -> pos:int -> len:int -> mode:msg_flag list -> int

(** [send_substring sock ~buf ~pos ~len ~mode] sends string slice on [sock]. *)
val send_substring :
  file_descr -> buf:string -> pos:int -> len:int -> mode:msg_flag list -> int
