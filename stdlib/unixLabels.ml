(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 companion system library module: [UnixLabels] — labeled-argument
    POSIX adapters delegating directly to [Unix] (including [OSEC-2026-22]-hardened [map_file]). *)

(** Re-exported POSIX error codes. *)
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

(** Re-exported [Unix.Unix_error] exception constructor. *)
exception Unix_error = Unix.Unix_error

(** Re-exported environment and error helpers. *)
let error_message = Unix.error_message
let handle_unix_error = Unix.handle_unix_error
let environment = Unix.environment
let getenv = Unix.getenv
let putenv = Unix.putenv

(** Re-exported process status and wait flag types. *)
type process_status = Unix.process_status =
  | WEXITED of int
  | WSIGNALED of int
  | WSTOPPED of int

type wait_flag = Unix.wait_flag =
  | WNOHANG
  | WUNTRACED

(** Labeled `exec*` and `wait*` adapters. *)
let execv ~(prog : string) ~(args : string array) : 'a = Unix.execv prog args

let execve ~(prog : string) ~(args : string array) ~(env : string array) : 'a =
  Unix.execve prog args env

let execvp ~(prog : string) ~(args : string array) : 'a = Unix.execvp prog args

let execvpe ~(prog : string) ~(args : string array) ~(env : string array) : 'a =
  Unix.execvpe prog args env

let fork = Unix.fork
let wait = Unix.wait
let waitpid ~(mode : wait_flag list) (pid : int) : int * process_status = Unix.waitpid mode pid
let system = Unix.system
let _exit = Unix._exit
let getpid = Unix.getpid
let getppid = Unix.getppid
let nice = Unix.nice

(** Re-exported descriptor types and standard descriptors. *)
type file_descr = Unix.file_descr

let stdin = Unix.stdin
let stdout = Unix.stdout
let stderr = Unix.stderr

type open_flag = Unix.open_flag =
  | O_RDONLY | O_WRONLY | O_RDWR | O_NONBLOCK | O_APPEND | O_CREAT | O_TRUNC | O_EXCL
  | O_NOCTTY | O_DSYNC | O_SYNC | O_RSYNC | O_SHARE_DELETE | O_CLOEXEC | O_KEEPEXEC

type file_perm = Unix.file_perm

(** Labeled descriptor I/O adapters. *)
let openfile (path : string) ~(mode : open_flag list) ~(perm : file_perm) : file_descr =
  Unix.openfile path mode perm

let close = Unix.close
let fsync = Unix.fsync

let read (fd : file_descr) ~(buf : bytes) ~(pos : int) ~(len : int) : int =
  Unix.read fd buf pos len

let write (fd : file_descr) ~(buf : bytes) ~(pos : int) ~(len : int) : int =
  Unix.write fd buf pos len

let single_write (fd : file_descr) ~(buf : bytes) ~(pos : int) ~(len : int) : int =
  Unix.single_write fd buf pos len

let write_substring (fd : file_descr) ~(buf : string) ~(pos : int) ~(len : int) : int =
  Unix.write_substring fd buf pos len

let single_write_substring (fd : file_descr) ~(buf : string) ~(pos : int) ~(len : int) : int =
  Unix.single_write_substring fd buf pos len

let in_channel_of_descr = Unix.in_channel_of_descr
let out_channel_of_descr = Unix.out_channel_of_descr
let descr_of_in_channel = Unix.descr_of_in_channel
let descr_of_out_channel = Unix.descr_of_out_channel

(** Seek and truncation adapters. *)
type seek_command = Unix.seek_command =
  | SEEK_SET | SEEK_CUR | SEEK_END

let lseek (fd : file_descr) (ofs : int) ~(mode : seek_command) : int = Unix.lseek fd ofs mode
let truncate (path : string) ~(len : int) : unit = Unix.truncate path len
let ftruncate (fd : file_descr) ~(len : int) : unit = Unix.ftruncate fd len

(** Metadata types and queries. *)
type file_kind = Unix.file_kind =
  | S_REG | S_DIR | S_CHR | S_BLK | S_LNK | S_FIFO | S_SOCK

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

let stat = Unix.stat
let lstat = Unix.lstat
let fstat = Unix.fstat
let isatty = Unix.isatty

(** Labeled 64-bit file offset and metadata submodule. *)
module LargeFile = struct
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

  let lseek (fd : file_descr) (ofs : int64) ~(mode : seek_command) : int64 =
    Unix.LargeFile.lseek fd ofs mode

  let truncate (path : string) ~(len : int64) : unit = Unix.LargeFile.truncate path len
  let ftruncate (fd : file_descr) ~(len : int64) : unit = Unix.LargeFile.ftruncate fd len
  let stat = Unix.LargeFile.stat
  let lstat = Unix.LargeFile.lstat
  let fstat = Unix.LargeFile.fstat
end

(** [map_file fd ?pos ~kind ~layout ~shared ~dims] delegates directly to [Unix.map_file] (`OSEC-2026-22`). *)
let map_file
    (fd : file_descr)
    ?(pos : int64 option)
    ~(kind : ('a, 'b) Bigarray.kind)
    ~(layout : 'c Bigarray.layout)
    ~(shared : bool)
    ~(dims : int array) : ('a, 'b, 'c) Bigarray.Genarray.t =
  Unix.map_file fd ~pos kind layout shared dims

(** Filesystem, directory, and process adapters. *)
let unlink = Unix.unlink
let rename ~(src : string) ~(dst : string) : unit = Unix.rename src dst

let link ?(follow : bool option) ~(src : string) ~(dst : string) : unit =
  Unix.link ~follow src dst

let symlink ?(to_dir : bool option) ~(src : string) ~(dst : string) : unit =
  Unix.symlink ~to_dir src dst

let readlink = Unix.readlink
let chmod (path : string) ~(perm : file_perm) : unit = Unix.chmod path perm
let fchmod (fd : file_descr) ~(perm : file_perm) : unit = Unix.fchmod fd perm

let chown (path : string) ~(uid : int) ~(gid : int) : unit = Unix.chown path uid gid
let fchown (fd : file_descr) ~(uid : int) ~(gid : int) : unit = Unix.fchown fd uid gid

type access_permission = Unix.access_permission =
  | R_OK | W_OK | X_OK | F_OK

let access (path : string) ~(perm : access_permission list) : unit = Unix.access path perm
let dup ?(cloexec : bool option) (fd : file_descr) : file_descr = Unix.dup ~cloexec fd

let dup2 ?(cloexec : bool option) ~(src : file_descr) ~(dst : file_descr) : unit =
  Unix.dup2 ~cloexec src dst

let mkdir (path : string) ~(perm : file_perm) : unit = Unix.mkdir path perm
let rmdir = Unix.rmdir
let chdir = Unix.chdir
let getcwd = Unix.getcwd

type dir_handle = Unix.dir_handle

let opendir = Unix.opendir
let readdir = Unix.readdir
let rewinddir = Unix.rewinddir
let closedir = Unix.closedir
let pipe ?(cloexec : bool option) () : file_descr * file_descr = Unix.pipe ~cloexec ()

let create_process
    ~(prog : string)
    ~(args : string array)
    ~(stdin : file_descr)
    ~(stdout : file_descr)
    ~(stderr : file_descr) : int =
  Unix.create_process prog args stdin stdout stderr

let create_process_env
    ~(prog : string)
    ~(args : string array)
    ~(env : string array)
    ~(stdin : file_descr)
    ~(stdout : file_descr)
    ~(stderr : file_descr) : int =
  Unix.create_process_env prog args env stdin stdout stderr

let select
    ~(read : file_descr list)
    ~(write : file_descr list)
    ~(except : file_descr list)
    ~(timeout : float) : file_descr list * file_descr list * file_descr list =
  Unix.select read write except timeout

type lock_command = Unix.lock_command =
  | F_ULOCK | F_LOCK | F_TLOCK | F_TEST | F_RLOCK | F_TRLOCK

let lockf (fd : file_descr) ~(mode : lock_command) ~(len : int) : unit =
  Unix.lockf fd mode len

let kill ~(pid : int) ~(signal : int) : unit = Unix.kill pid signal
let gettimeofday = Unix.gettimeofday
let sleepf = Unix.sleepf

(** Networking and socket adapters. *)
type inet_addr = Unix.inet_addr

let inet_addr_of_string = Unix.inet_addr_of_string
let string_of_inet_addr = Unix.string_of_inet_addr

type socket_domain = Unix.socket_domain =
  | PF_UNIX | PF_INET | PF_INET6

type socket_type = Unix.socket_type =
  | SOCK_STREAM | SOCK_DGRAM | SOCK_RAW | SOCK_SEQPACKET

type sockaddr = Unix.sockaddr =
  | ADDR_UNIX of string
  | ADDR_INET of inet_addr * int

let socket
    ?(cloexec : bool option)
    ~(domain : socket_domain)
    ~(kind : socket_type)
    ~(protocol : int) : file_descr =
  Unix.socket ~cloexec domain kind protocol

let bind (sock : file_descr) ~(addr : sockaddr) : unit = Unix.bind sock addr
let connect (sock : file_descr) ~(addr : sockaddr) : unit = Unix.connect sock addr
let listen (sock : file_descr) ~(max : int) : unit = Unix.listen sock max
let accept ?(cloexec : bool option) (sock : file_descr) : file_descr * sockaddr =
  Unix.accept ~cloexec sock

type msg_flag = Unix.msg_flag =
  | MSG_OOB | MSG_DONTROUTE | MSG_PEEK

let recv
    (sock : file_descr)
    ~(buf : bytes)
    ~(pos : int)
    ~(len : int)
    ~(mode : msg_flag list) : int =
  Unix.recv sock buf pos len mode

let send
    (sock : file_descr)
    ~(buf : bytes)
    ~(pos : int)
    ~(len : int)
    ~(mode : msg_flag list) : int =
  Unix.send sock buf pos len mode

let send_substring
    (sock : file_descr)
    ~(buf : string)
    ~(pos : int)
    ~(len : int)
    ~(mode : msg_flag list) : int =
  Unix.send_substring sock buf pos len mode
