(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [CamlinternalOO] — compiler-internal
    object dispatch tables, 31-bit method tag hashing, multiple-inheritance slot resolution,
    and [{< ... >}] shallow object cloning. *)

(** 31-bit signed hash tag identifying a public method name. *)
type tag = int

(** Zero-based slot index inside a class method dispatch table or object layout. *)
type label = int

(** Opaque method closure entry stored in a class dispatch table. *)
type meth

(** Opaque runtime representation of an OCaml object ([Object_tag = 248]). *)
type obj

(** Association list entry mapping a variable or method name to a slot index. *)
type named_slot = string * int

(** Saved lexical scope frame pushed by {!narrow} and popped by {!widen}. *)
type scope_frame = {
  saved_vars : named_slot list;
  saved_methods : named_slot list;
}

(** Mutable class dispatch table describing object size, method closures, variable offsets, and initializers. *)
type table = {
  mutable size : int;
  mutable meth_slots : meth array;
  mutable by_name : named_slot list;
  mutable by_tag : (tag * label) list;
  mutable vars : named_slot list;
  mutable initializers : (obj -> unit) list;
  mutable hidden_frames : scope_frame list;
}

(** Class table compaction and statistics configuration flags. *)
type params = {
  mutable compact_table : bool;
  mutable copy_parent : bool;
  mutable clean_when_copying : bool;
  mutable retry_count : int;
  mutable bucket_small_size : int;
}

(** Diagnostic counters describing registered classes, methods, and dispatch table slots. *)
type stats = {
  classes : int;
  methods : int;
  inst_vars : int;
}

(** Coerces an arbitrary value to an opaque {!meth} closure word. *)
external as_meth : 'a -> meth = "%identity"

(** Coerces an arbitrary value to an opaque {!obj} word. *)
external as_obj : 'a -> obj = "%identity"

(** Coerces an opaque {!obj} word back to a typed value. *)
external from_obj : obj -> 'a = "%identity"

(** Allocates a runtime [Object_tag = 248] block with [field_count] words, dispatch vector, and fresh OID. *)
external caml_oo_alloc_object : meth array -> int -> obj = "caml_oo_alloc_object"

(** Clones a runtime [Object_tag = 248] block and assigns a fresh monotonically increasing OID in field 1. *)
external caml_oo_clone_object : 'a -> 'a = "caml_oo_clone_object"

(** Returns [true] iff [o] is the unallocated null-self sentinel (`0`). *)
external caml_oo_is_null_self : obj -> bool = "caml_oo_is_null_self"

(** Returns the byte length of [s] without pulling in higher-level string modules. *)
external str_len : string -> int = "caml_ml_string_length"

(** Reads unsigned byte at [idx] in [s] as a [char]. *)
external str_get_char : string -> int -> char = "caml_string_unsafe_get"

(** Converts a [char] to its unsigned byte code [0..255]. *)
external char_code : char -> int = "%identity"

(** Allocates an array of length [n] filled with [init] without depending on [Array]. *)
external caml_make_vect : int -> 'a -> 'a array = "caml_make_vect"

(** Adjustable class-compilation parameters consulted during {!init_class}. *)
let params : params =
  {
    compact_table = true;
    copy_parent = true;
    clean_when_copying = true;
    retry_count = 3;
    bucket_small_size = 16;
  }

(** Global counters accumulated as classes finalize. *)
let class_count : int ref = ref 0

(** Global count of finalized method slots. *)
let method_count : int ref = ref 0

(** Global count of allocated instance-variable slots. *)
let inst_var_count : int ref = ref 0

(** [public_method_label name] computes OCaml's 31-bit variant/method hash `acc = acc * 223 + byte`.
    @param name method identifier string.
    @return signed 31-bit method {!tag}. *)
let public_method_label (name : string) : tag =
  let len = str_len name in
  let mask31 = (1 lsl 31) - 1 in
  let bit30 = 1 lsl 30 in
  let rec loop (i : int) (acc : int) : int =
    if i >= len then
      let masked = acc land mask31 in
      if masked >= bit30 then masked - (mask31 + 1) else masked
    else
      let b = char_code (str_get_char name i) in
      loop (i + 1) (((acc * 223) + b) land mask31)
  in
  loop 0 0

(** Looks up [key] in an association list. *)
let rec assoc_opt (key : string) (xs : named_slot list) : int option =
  match xs with
  | [] -> None
  | (k, v) :: rest -> if k = key then Some v else assoc_opt key rest

(** Appends two lists preserving order. *)
let rec append_list (xs : 'a list) (ys : 'a list) : 'a list =
  match xs with
  | [] -> ys
  | h :: t -> h :: append_list t ys

(** Reverses a list tail-recursively. *)
let rev_list (xs : 'a list) : 'a list =
  let rec loop (acc : 'a list) (rem : 'a list) : 'a list =
    match rem with
    | [] -> acc
    | h :: t -> loop (h :: acc) t
  in
  loop [] xs

(** Dummy uninitialized method trap raising [Failure] if dispatched prior to slot population. *)
let dummy_meth () : meth =
  as_meth (fun (_self : obj) -> failwith "CamlinternalOO: uninitialized method slot")

(** Ensures [table.meth_slots] has capacity for slot [lbl], growing cleanly if needed. *)
let ensure_method_slot (table : table) (lbl : label) : unit =
  let cur_len = Array.length table.meth_slots in
  if lbl >= cur_len then (
    let next_len = if (cur_len * 2) > (lbl + 1) then cur_len * 2 else lbl + 1 in
    let fresh = caml_make_vect next_len (dummy_meth ()) in
    let rec copy_slots (i : int) : unit =
      if i < cur_len then (
        Array.set fresh i (Array.get table.meth_slots i);
        copy_slots (i + 1))
    in
    copy_slots 0;
    table.meth_slots <- fresh)

(** [new_method table] allocates a fresh method dispatch index in [table].
    @param table target class dispatch table.
    @return newly allocated {!label}. *)
let new_method (table : table) : label =
  let lbl = Array.length table.meth_slots in
  ensure_method_slot table lbl;
  lbl

(** [new_variable table name] resolves an existing named slot or allocates the next object field
    (fields [0] and [1] are reserved for the method table pointer and unique object ID).
    @param table target class dispatch table.
    @param name instance-variable identifier (empty string forces a fresh unshared slot).
    @return allocated object field index (`>= 2`). *)
let new_variable (table : table) (name : string) : int =
  match if name = "" then None else assoc_opt name table.vars with
  | Some existing -> existing
  | None ->
      let idx = table.size in
      table.size <- idx + 1;
      inst_var_count := !inst_var_count + 1;
      if name <> "" then table.vars <- (name, idx) :: table.vars;
      idx

(** [get_method_label table name] resolves or registers a method slot for [name].
    @param table target class dispatch table.
    @param name method identifier.
    @return resolved {!label}. *)
let get_method_label (table : table) (name : string) : label =
  match assoc_opt name table.by_name with
  | Some lbl -> lbl
  | None ->
      let lbl = new_method table in
      let tg = public_method_label name in
      table.by_name <- (name, lbl) :: table.by_name;
      table.by_tag <- (tg, lbl) :: table.by_tag;
      lbl

(** [get_method_labels table names] maps {!get_method_label} across [names].
    @param table target class dispatch table.
    @param names array of method names.
    @return array of resolved {!label}s. *)
let get_method_labels (table : table) (names : string array) : label array =
  let n = Array.length names in
  if n = 0 then [||]
  else (
    let out = caml_make_vect n 0 in
    let rec fill (i : int) : unit =
      if i < n then (
        Array.set out i (get_method_label table (Array.get names i));
        fill (i + 1))
    in
    fill 0;
    out)

(** [new_methods_variables table meths vals] allocates labels for [meths] followed by field offsets for [vals].
    @param table target class dispatch table.
    @param meths method identifiers.
    @param vals instance-variable identifiers.
    @return combined index array of length `Array.length meths + Array.length vals`. *)
let new_methods_variables (table : table) (meths : string array) (vals : string array) : label array =
  let nm = Array.length meths in
  let nv = Array.length vals in
  let total = nm + nv in
  if total = 0 then [||]
  else (
    let out = caml_make_vect total 0 in
    let rec fill_m (i : int) : unit =
      if i < nm then (
        Array.set out i (get_method_label table (Array.get meths i));
        fill_m (i + 1))
    in
    let rec fill_v (j : int) : unit =
      if j < nv then (
        Array.set out (nm + j) (new_variable table (Array.get vals j));
        fill_v (j + 1))
    in
    fill_m 0;
    fill_v 0;
    out)

(** [get_variable table name] looks up the field index of [name] in [table], raising [Not_found] if absent.
    @param table target class dispatch table.
    @param name instance-variable identifier.
    @return field index (`>= 2`). *)
let get_variable (table : table) (name : string) : int =
  match assoc_opt name table.vars with
  | Some idx -> idx
  | None -> raise Not_found

(** [get_variables table names] resolves every instance-variable name in [names].
    @param table target class dispatch table.
    @param names array of instance-variable identifiers.
    @return array of corresponding object field indices. *)
let get_variables (table : table) (names : string array) : int array =
  let n = Array.length names in
  if n = 0 then [||]
  else (
    let out = caml_make_vect n 0 in
    let rec fill (i : int) : unit =
      if i < n then (
        Array.set out i (get_variable table (Array.get names i));
        fill (i + 1))
    in
    fill 0;
    out)

(** [add_initializer table init_fn] queues [init_fn] to run during object instantiation.
    @param table target class dispatch table.
    @param init_fn initializer callback accepting [self]. *)
let add_initializer (table : table) (init_fn : obj -> unit) : unit =
  table.initializers <- init_fn :: table.initializers

(** [create_table public_methods] creates a fresh dispatch table with fields [0..1] reserved for
    dispatch pointer and unique object ID, pre-registering all [public_methods].
    @param public_methods public method names exposed on the class.
    @return initialized {!table}. *)
let create_table (public_methods : string array) : table =
  let tbl =
    {
      size = 2;
      meth_slots = [||];
      by_name = [];
      by_tag = [];
      vars = [];
      initializers = [];
      hidden_frames = [];
    }
  in
  let count = Array.length public_methods in
  let rec reg (i : int) : unit =
    if i < count then (
      ignore (get_method_label tbl (Array.get public_methods i));
      reg (i + 1))
  in
  reg 0;
  tbl

(** [init_class table] finalizes [table] and updates global class/method statistics.
    @param table class dispatch table to finalize. *)
let init_class (table : table) : unit =
  class_count := !class_count + 1;
  method_count := !method_count + Array.length table.meth_slots

(** Filters out bindings whose names DO NOT appear in [keep]. *)
let filter_named_in (keep : string array) (entries : named_slot list) : named_slot list =
  let n = Array.length keep in
  let mem_arr (s : string) : bool =
    let rec scan (i : int) : bool =
      if i >= n then false else if Array.get keep i = s then true else scan (i + 1)
    in
    scan 0
  in
  let rec walk (xs : named_slot list) : named_slot list =
    match xs with
    | [] -> []
    | ((k, _) as pair) :: rest -> if mem_arr k then pair :: walk rest else walk rest
  in
  walk entries

(** [narrow table vars virt_meths concr_meths] saves the current variable/method visibility scope
    and restricts private names before evaluating an [inherit] clause.
    @param table active class dispatch table.
    @param vars inherited variable names to keep visible.
    @param virt_meths inherited virtual method names to keep visible.
    @param concr_meths inherited concrete method names to keep visible. *)
let narrow (table : table) (vars : string array) (virt_meths : string array) (concr_meths : string array) : unit =
  let frame = { saved_vars = table.vars; saved_methods = table.by_name } in
  table.hidden_frames <- frame :: table.hidden_frames;
  table.vars <- filter_named_in vars table.vars;
  let kept_virt = filter_named_in virt_meths table.by_name in
  let kept_concr = filter_named_in concr_meths table.by_name in
  table.by_name <- append_list kept_virt kept_concr

(** [widen table] restores the enclosing class variable and method scope saved by {!narrow}.
    @param table active class dispatch table. *)
let widen (table : table) : unit =
  match table.hidden_frames with
  | [] -> ()
  | frame :: rest ->
      table.hidden_frames <- rest;
      table.vars <- append_list table.vars frame.saved_vars;
      table.by_name <- append_list table.by_name frame.saved_methods

(** [inherits table vals virt_meths concr_meths super_data top] executes superclass initialization
    against [table] and returns inherited variable offsets and concrete method closures.
    @param table derived class dispatch table.
    @param vals inherited instance-variable names.
    @param virt_meths inherited virtual method names.
    @param concr_meths inherited concrete method names.
    @param super_data superclass descriptor tuple.
    @param top whether [table] represents the outermost concrete class.
    @return array packing superclass constructor, variable slots, and concrete method closures. *)
let inherits
    (table : table)
    (vals : string array)
    (virt_meths : string array)
    (concr_meths : string array)
    ((super_class_init, _, _, env) :
      (table -> (obj -> 'a) * (table -> obj -> 'b) * 'a * 'c) * 'd * 'e * 'c)
    (top : bool) : obj array =
  narrow table vals virt_meths concr_meths;
  let init_obj, super_init, _, _ = super_class_init table in
  if not top then ignore env;
  let obj_init = super_init table in
  let nv = Array.length vals in
  let nc = Array.length concr_meths in
  let out = caml_make_vect (1 + nv + nc) (as_obj obj_init) in
  let rec copy_v (i : int) : unit =
    if i < nv then (
      Array.set out (1 + i) (as_obj (get_variable table (Array.get vals i)));
      copy_v (i + 1))
  in
  let rec copy_m (j : int) : unit =
    if j < nc then (
      let lbl = get_method_label table (Array.get concr_meths j) in
      Array.set out (1 + nv + j) (as_obj (Array.get table.meth_slots lbl));
      copy_m (j + 1))
  in
  copy_v 0;
  copy_m 0;
  widen table;
  ignore init_obj;
  out

(** [set_method table lbl closure] writes [closure] into method slot [lbl] of [table].
    @param table target class dispatch table.
    @param lbl method slot label.
    @param closure method implementation closure. *)
let set_method (table : table) (lbl : label) (closure : meth) : unit =
  ensure_method_slot table lbl;
  Array.set table.meth_slots lbl closure

(** [get_method table lbl] reads the method closure installed at slot [lbl] of [table].
    @param table target class dispatch table.
    @param lbl method slot label.
    @return installed {!meth} closure. *)
let get_method (table : table) (lbl : label) : meth = Array.get table.meth_slots lbl

(** [set_methods table packed] installs pairs [(lbl, closure)] from alternating entries in [packed].
    @param table target class dispatch table.
    @param packed alternating `[| lbl0; clos0; lbl1; clos1; ... |]` array. *)
let set_methods (table : table) (packed : label array) : unit =
  let len = Array.length packed in
  let rec loop (i : int) : unit =
    if (i + 1) < len then (
      let lbl = Array.get packed i in
      let clos : meth = as_meth (Array.get packed (i + 1)) in
      set_method table lbl clos;
      loop (i + 2))
  in
  loop 0

(** [create_object table] allocates a fresh object of [table] with field 0 = dispatch vector and
    field 1 = fresh unique object ID.
    @param table finalized class dispatch table.
    @return newly allocated {!obj}. *)
let create_object (table : table) : obj = caml_oo_alloc_object table.meth_slots table.size

(** [create_object_opt maybe_self table] reuses [maybe_self] when non-null or allocates a fresh object.
    @param maybe_self existing [self] or null sentinel.
    @param table finalized class dispatch table.
    @return {!obj} instance. *)
let create_object_opt (maybe_self : obj) (table : table) : obj =
  if caml_oo_is_null_self maybe_self then create_object table else maybe_self

(** [run_initializers self table] runs all registered class initializers in declaration order.
    @param self constructed object receiver.
    @param table finalized class dispatch table. *)
let run_initializers (self : obj) (table : table) : unit =
  let ordered = rev_list table.initializers in
  let rec exec (fns : (obj -> unit) list) : unit =
    match fns with
    | [] -> ()
    | f :: rest ->
        f self;
        exec rest
  in
  exec ordered

(** [run_initializers_opt orig_self self table] runs initializers only for the outermost allocation.
    @param orig_self original [maybe_self] sentinel.
    @param self allocated object receiver.
    @param table finalized class dispatch table.
    @return initialized [self]. *)
let run_initializers_opt (orig_self : obj) (self : obj) (table : table) : obj =
  if caml_oo_is_null_self orig_self then run_initializers self table;
  self

(** [create_object_and_run_initializers orig_self table] allocates (if needed) and runs initializers.
    @param orig_self original [maybe_self] sentinel.
    @param table finalized class dispatch table.
    @return allocated and initialized {!obj}. *)
let create_object_and_run_initializers (orig_self : obj) (table : table) : obj =
  if caml_oo_is_null_self orig_self then (
    let self = create_object table in
    run_initializers self table;
    self)
  else orig_self

(** [make_class pub_meths class_init] creates, initializes, and finalizes a top-level class table.
    @param pub_meths array of public method names.
    @param class_init table setup callback returning the object constructor.
    @return quadruple [(ctor, class_init, raw_ctor, ())]. *)
let make_class (pub_meths : string array) (class_init : table -> unit -> 'a) :
    'a * (table -> unit -> 'a) * (obj -> 'a) * unit =
  let table = create_table pub_meths in
  let ctor_builder = class_init table in
  init_class table;
  let ctor = ctor_builder () in
  let raw_ctor (_env : obj) : 'a = ctor in
  (ctor, class_init, raw_ctor, ())

(** [copy o] shallow-clones [o] for [{< ... >}] functional updates and assigns a fresh object ID.
    @param o object receiver to clone.
    @return shallow copy of [o] with a fresh unique ID. *)
let copy (o : (< .. > as 'a)) : 'a = caml_oo_clone_object o

(** [stats ()] returns global object-system counters.
    @return current {!stats} record. *)
let stats () : stats =
  { classes = !class_count; methods = !method_count; inst_vars = !inst_var_count }
