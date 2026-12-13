(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Filename] — POSIX/Win32 path algebra,
    `O_EXCL` temporary file/directory creation, and [OSEC-2026-24]-hardened [quote_command]. *)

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

(** ASCII NUL byte (`0x00`). *)
let ch_nul : char = Char.chr 0

(** ASCII line-feed (`0x0A`). *)
let ch_lf : char = Char.chr 10

(** ASCII carriage-return (`0x0D`). *)
let ch_cr : char = Char.chr 13

(** ASCII double-quote (`0x22`). *)
let ch_dquote : char = Char.chr 34

(** ASCII single-quote (`0x27`). *)
let ch_squote : char = Char.chr 39

(** ASCII backslash (`0x5C`). *)
let ch_bslash : char = Char.chr 92

(** Opens an OS descriptor (`flags`, `perm`, `path`). *)
external sys_open : string -> Stdlib.open_flag list -> int -> int = "caml_sys_open"

(** Closes a raw OS file descriptor. *)
external sys_close : int -> unit = "caml_sys_close"

(** Wraps an OS file descriptor into a buffered [Stdlib.out_channel]. *)
external open_fd_out : int -> Stdlib.out_channel = "caml_ml_open_descriptor_out"

(** Formats a hex/decimal integer for temporary filenames. *)
external fmt_int : string -> int -> string = "caml_format_int"

(** Conventional current directory name (`"."`). *)
let current_dir_name : string = "."

(** Conventional parent directory name (`".."`). *)
let parent_dir_name : string = ".."

(** Platform directory separator (`""` on Win32, `"/"` on Unix/Cygwin). *)
let dir_sep : string = if Sys.win32 then String.make 1 ch_bslash else "/"

(** OS null device path (`"NUL"` on Win32, `"/dev/null"` on Unix/Cygwin). *)
let null : string = if Sys.win32 || Sys.cygwin then "NUL" else "/dev/null"

(** Tests whether [c] is a path separator on the active platform. *)
let is_dir_sep (s : string) (i : int) : bool =
  let c = s.[i] in
  if Sys.win32 || Sys.cygwin then
    c = '/' || c = ch_bslash || (i = 1 && c = ':')
  else
    c = '/'

(** [concat dir file] joins [dir] and [file] with [dir_sep] when needed. *)
let concat (dir : string) (file : string) : string =
  let dlen = String.length dir in
  if dlen = 0 || is_dir_sep dir (dlen - 1) then
    dir ^ file
  else
    dir ^ dir_sep ^ file

(** [is_relative path] tests whether [path] lacks a leading root or drive specifier. *)
let is_relative (path : string) : bool =
  let len = String.length path in
  if Sys.win32 || Sys.cygwin then
    not
      ((len >= 1 && (path.[0] = '/' || path.[0] = ch_bslash))
      || (len >= 2 && ((path.[0] >= 'a' && path.[0] <= 'z') || (path.[0] >= 'A' && path.[0] <= 'Z')) && path.[1] = ':'))
  else
    len < 1 || path.[0] <> '/'

(** Checks whether [s] starts with prefix [pref]. *)
let has_prefix (s : string) (pref : string) : bool =
  let slen = String.length s in
  let plen = String.length pref in
  if slen < plen then
    false
  else
    let rec loop i = if i >= plen then true else s.[i] = pref.[i] && loop (i + 1) in
    loop 0

(** [is_implicit path] tests whether [path] is relative and does not start with `./` or `../`. *)
let is_implicit (path : string) : bool =
  is_relative path
  && path <> current_dir_name
  && path <> parent_dir_name
  && not (has_prefix path (current_dir_name ^ "/"))
  && not (has_prefix path (parent_dir_name ^ "/"))
  && not
       ((Sys.win32 || Sys.cygwin)
       && (has_prefix path (current_dir_name ^ dir_sep)
          || has_prefix path (parent_dir_name ^ dir_sep)))

(** Lowercases an ASCII character for Win32 case-insensitive suffix checks. *)
let ascii_lower (c : char) : char =
  if c >= 'A' && c <= 'Z' then Char.chr (Char.code c + 32) else c

(** [check_suffix name suff] checks whether [name] ends with [suff] (and has no dir sep inside [suff] mismatch). *)
let check_suffix (name : string) (suff : string) : bool =
  let nlen = String.length name in
  let slen = String.length suff in
  if nlen < slen then
    false
  else
    let off = nlen - slen in
    let rec loop i =
      if i >= slen then
        true
      else
        let a = name.[off + i] in
        let b = suff.[i] in
        let eq =
          if Sys.win32 || Sys.cygwin then ascii_lower a = ascii_lower b else a = b
        in
        eq && loop (i + 1)
    in
    loop 0

(** [chop_suffix_opt ~suffix filename] strips [suffix] when [check_suffix filename suffix] holds. *)
let chop_suffix_opt ~(suffix : string) (filename : string) : string option =
  if check_suffix filename suffix then
    Some (String.sub filename 0 (String.length filename - String.length suffix))
  else
    None

(** [chop_suffix name suff] strips [suff] or raises [Invalid_argument]. *)
let chop_suffix (name : string) (suff : string) : string =
  match chop_suffix_opt ~suffix:suff name with
  | Some stem -> stem
  | None -> invalid_arg "Filename.chop_suffix"

(** Finds the index of the trailing non-separator character in [path] (`-1` if all separators/empty). *)
let rec trailing_end (path : string) (i : int) : int =
  if i < 0 then -1
  else if is_dir_sep path i then trailing_end path (i - 1)
  else i

(** Finds the index of the last separator at or before [i] (`-1` if none). *)
let rec last_sep_before (path : string) (i : int) : int =
  if i < 0 then -1
  else if is_dir_sep path i then i
  else last_sep_before path (i - 1)

(** [basename path] extracts the final path component of [path]. *)
let basename (path : string) : string =
  let len = String.length path in
  if len = 0 then
    current_dir_name
  else
    let stop = trailing_end path (len - 1) in
    if stop < 0 then
      String.sub path (len - 1) 1
    else
      let sep = last_sep_before path stop in
      String.sub path (sep + 1) (stop - sep)

(** [dirname path] extracts the directory component preceding [basename path]. *)
let dirname (path : string) : string =
  let len = String.length path in
  if len = 0 then
    current_dir_name
  else
    let stop = trailing_end path (len - 1) in
    if stop < 0 then
      String.sub path 0 1
    else
      let sep = last_sep_before path stop in
      if sep < 0 then
        current_dir_name
      else
        let dir_end = trailing_end path sep in
        if dir_end < 0 then
          String.sub path 0 1
        else
          String.sub path 0 (dir_end + 1)

(** Returns the byte length of the trailing `.ext` of [name] (`0` if none or only leading dots). *)
let extension_len (name : string) : int =
  let len = String.length name in
  let rec scan_back i =
    if i <= 0 || is_dir_sep name i then
      0
    else if name.[i] = '.' then
      let rec only_dots_before j =
        if j < 0 || is_dir_sep name j then true
        else if name.[j] = '.' then only_dots_before (j - 1)
        else false
      in
      if only_dots_before (i - 1) then 0 else len - i
    else
      scan_back (i - 1)
  in
  scan_back (len - 1)

(** [extension name] returns the `.ext` suffix of [name] or `""`. *)
let extension (name : string) : string =
  let elen = extension_len name in
  if elen = 0 then "" else String.sub name (String.length name - elen) elen

(** [chop_extension name] removes [extension name] or raises [Invalid_argument]. *)
let chop_extension (name : string) : string =
  let elen = extension_len name in
  if elen = 0 then invalid_arg "Filename.chop_extension";
  String.sub name 0 (String.length name - elen)

(** [remove_extension name] removes [extension name] if non-empty. *)
let remove_extension (name : string) : string =
  let elen = extension_len name in
  if elen = 0 then name else String.sub name 0 (String.length name - elen)

(** Default temporary directory derived from environment (`TMPDIR` / `TEMP` / `"/tmp"` or `"."`). *)
let default_temp_dir : string =
  if Sys.win32 then
    match Sys.getenv_opt "TEMP" with
    | Some d when String.length d > 0 -> d
    | _ -> "."
  else
    match Sys.getenv_opt "TMPDIR" with
    | Some d when String.length d > 0 -> d
    | _ ->
        (match Sys.getenv_opt "TEMP" with
        | Some d when String.length d > 0 -> d
        | _ -> if Sys.file_exists "/tmp" then "/tmp" else ".")

(** Domain-safe reference storing the active temporary directory. *)
let current_temp_dir : string Atomic.t = Atomic.make default_temp_dir

(** [get_temp_dir_name ()] reads [current_temp_dir]. *)
let get_temp_dir_name () : string = Atomic.get current_temp_dir

(** [set_temp_dir_name dir] updates [current_temp_dir]. *)
let set_temp_dir_name (dir : string) : unit = Atomic.set current_temp_dir dir

(** Atomic PRNG state mixing domain/call entropy for collision-resistant `O_EXCL` temp names. *)
let prng_counter : int Atomic.t = Atomic.make 0x243f6a88

(** Generates a 6-hex-digit candidate filename `concat dir (prefix ^ hex6 ^ suffix)`. *)
let temp_file_name (dir : string) (prefix : string) (suffix : string) : string =
  let step = Atomic.fetch_and_add prng_counter 0x9e3779b9 in
  let mixed = ((step lxor (step lsr 16)) * 0x45d9f3b) land 0xFFFFFF in
  concat dir (prefix ^ fmt_int "%06x" mixed ^ suffix)

(** [open_temp_file ?mode ?perms ?temp_dir prefix suffix] retries up to 1000 `O_EXCL` creations. *)
let open_temp_file
    ?(mode : Stdlib.open_flag list = [ Stdlib.Open_text ])
    ?(perms : int = 0o600)
    ?(temp_dir : string option)
    (prefix : string)
    (suffix : string) : string * Stdlib.out_channel =
  let dir =
    match temp_dir with
    | Some d -> d
    | None -> get_temp_dir_name ()
  in
  let flags = Stdlib.Open_wronly :: Stdlib.Open_creat :: Stdlib.Open_excl :: mode in
  let rec try_open attempts =
    let candidate = temp_file_name dir prefix suffix in
    match sys_open candidate flags perms with
    | fd -> (candidate, open_fd_out fd)
    | exception Sys_error e ->
        if attempts >= 1000 then raise (Sys_error e) else try_open (attempts + 1)
  in
  try_open 0

(** [temp_file ?temp_dir prefix suffix] creates an empty `0o600` temporary file and closes its fd. *)
let temp_file ?(temp_dir : string option) (prefix : string) (suffix : string) : string =
  let dir =
    match temp_dir with
    | Some d -> d
    | None -> get_temp_dir_name ()
  in
  let flags = [ Stdlib.Open_wronly; Stdlib.Open_creat; Stdlib.Open_excl; Stdlib.Open_binary ] in
  let rec try_create attempts =
    let candidate = temp_file_name dir prefix suffix in
    match sys_open candidate flags 0o600 with
    | fd ->
        sys_close fd;
        candidate
    | exception Sys_error e ->
        if attempts >= 1000 then raise (Sys_error e) else try_create (attempts + 1)
  in
  try_create 0

(** [temp_dir ?temp_dir ?perms prefix suffix] creates a unique temporary directory via [Sys.mkdir]. *)
let temp_dir
    ?(temp_dir : string option)
    ?(perms : int = 0o700)
    (prefix : string)
    (suffix : string) : string =
  let dir =
    match temp_dir with
    | Some d -> d
    | None -> get_temp_dir_name ()
  in
  let rec try_mkdir attempts =
    let candidate = temp_file_name dir prefix suffix in
    match Sys.mkdir candidate perms with
    | () -> candidate
    | exception Sys_error e ->
        if attempts >= 1000 then raise (Sys_error e) else try_mkdir (attempts + 1)
  in
  try_mkdir 0

(** Rejects embedded NUL bytes (`0x00`) in any command/path/argument (`OSEC-2026-24`). *)
let reject_nul_bytes (ctx : string) (s : string) : unit =
  for i = 0 to String.length s - 1 do
    if s.[i] = ch_nul then
      failwith (ctx ^ ": NUL byte in command or argument (OSEC-2026-24)")
  done

(** POSIX `/bin/sh` single-quoting (`'...'` with `'` -> `'''`). *)
let quote_unix (s : string) : string =
  reject_nul_bytes "Filename.quote" s;
  let len = String.length s in
  let b = Buffer.create (len + 2) in
  Buffer.add_char b ch_squote;
  for i = 0 to len - 1 do
    let c = s.[i] in
    if c = ch_squote then (
      Buffer.add_char b ch_squote;
      Buffer.add_char b ch_bslash;
      Buffer.add_char b ch_squote;
      Buffer.add_char b ch_squote)
    else
      Buffer.add_char b c
  done;
  Buffer.add_char b ch_squote;
  Buffer.contents b

(** Windows `CommandLineToArgvW` / CRT argument quoting (`OSEC-2026-24`):
    doubles `k` backslashes before embedded double-quotes to `2k + 1` backslashes and doubles `k`
    trailing backslashes before the closing double-quote to `2k` backslashes. *)
let quote_win32_crt (s : string) : string =
  reject_nul_bytes "Filename.quote" s;
  let len = String.length s in
  for i = 0 to len - 1 do
    if s.[i] = ch_lf || s.[i] = ch_cr then
      failwith "Filename.quote: newline cannot be safely quoted for cmd.exe (OSEC-2026-24)"
  done;
  let b = Buffer.create (len + 8) in
  Buffer.add_char b ch_dquote;
  let bs_run = ref 0 in
  for i = 0 to len - 1 do
    let c = s.[i] in
    if c = ch_bslash then
      incr bs_run
    else if c = ch_dquote then (
      for _ = 1 to (!bs_run * 2) + 1 do
        Buffer.add_char b ch_bslash
      done;
      bs_run := 0;
      Buffer.add_char b ch_dquote)
    else (
      for _ = 1 to !bs_run do
        Buffer.add_char b ch_bslash
      done;
      bs_run := 0;
      Buffer.add_char b c)
  done;
  for _ = 1 to !bs_run * 2 do
    Buffer.add_char b ch_bslash
  done;
  Buffer.add_char b ch_dquote;
  Buffer.contents b

(** Escapes `cmd.exe` shell metacharacters (`( ) % ! ^ < > & |` and double-quote) with `^` (`OSEC-2026-24`). *)
let escape_cmd_exe_meta (s : string) : string =
  let len = String.length s in
  let b = Buffer.create (len + 8) in
  for i = 0 to len - 1 do
    let c = s.[i] in
    (match c with
    | '(' | ')' | '%' | '!' | '^' | '<' | '>' | '&' | '|' -> Buffer.add_char b '^'
    | _ -> if c = ch_dquote then Buffer.add_char b '^');
    Buffer.add_char b c
  done;
  Buffer.contents b

(** Quotes a redirection target path on Win32 (`OSEC-2026-24`), rejecting embedded double-quote, CR, LF, NUL. *)
let quote_win32_redirection (path : string) : string =
  reject_nul_bytes "Filename.quote_command" path;
  for i = 0 to String.length path - 1 do
    let c = path.[i] in
    if c = ch_dquote || c = ch_lf || c = ch_cr then
      failwith
        "Filename.quote_command: unsafe quote or newline in redirection path (OSEC-2026-24)"
  done;
  let dq = String.make 1 ch_dquote in
  dq ^ path ^ dq

(** [quote arg] quotes a single shell argument according to host OS rules (`OSEC-2026-24`). *)
let quote (arg : string) : string =
  if Sys.win32 then escape_cmd_exe_meta (quote_win32_crt arg) else quote_unix arg

(** [quote_command cmd ?stdin ?stdout ?stderr args] builds an [OSEC-2026-24]-hardened command line. *)
let quote_command
    (cmd : string)
    ?(stdin : string option)
    ?(stdout : string option)
    ?(stderr : string option)
    (args : string list) : string =
  reject_nul_bytes "Filename.quote_command" cmd;
  List.iter (reject_nul_bytes "Filename.quote_command") args;
  if not Sys.win32 then (
    let b = Buffer.create 128 in
    Buffer.add_string b (quote_unix cmd);
    List.iter
      (fun a ->
        Buffer.add_char b ' ';
        Buffer.add_string b (quote_unix a))
      args;
    (match stdin with
    | None -> ()
    | Some f ->
        Buffer.add_string b " <";
        Buffer.add_string b (quote_unix f));
    (match stdout with
    | None -> ()
    | Some f ->
        Buffer.add_string b " >";
        Buffer.add_string b (quote_unix f));
    (match stderr with
    | None -> ()
    | Some err_f ->
        if stderr = stdout then
          Buffer.add_string b " 2>&1"
        else (
          Buffer.add_string b " 2>";
          Buffer.add_string b (quote_unix err_f)));
    Buffer.contents b)
  else (
    (* Windows cmd.exe /c "..." outer envelope with CreateProcess + metacharacter escaping. *)
    let b = Buffer.create 128 in
    Buffer.add_char b ch_dquote;
    Buffer.add_string b (escape_cmd_exe_meta (quote_win32_crt cmd));
    List.iter
      (fun a ->
        Buffer.add_char b ' ';
        Buffer.add_string b (escape_cmd_exe_meta (quote_win32_crt a)))
      args;
    (match stdin with
    | None -> ()
    | Some f ->
        Buffer.add_string b " <";
        Buffer.add_string b (quote_win32_redirection f));
    (match stdout with
    | None -> ()
    | Some f ->
        Buffer.add_string b " >";
        Buffer.add_string b (quote_win32_redirection f));
    (match stderr with
    | None -> ()
    | Some err_f ->
        if stderr = stdout then
          Buffer.add_string b " 2>&1"
        else (
          Buffer.add_string b " 2>";
          Buffer.add_string b (quote_win32_redirection err_f)));
    Buffer.add_char b ch_dquote;
    Buffer.contents b)
