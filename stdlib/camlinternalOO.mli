(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [CamlinternalOO] — compiler-internal
    object system runtime supporting 31-bit method tag hashing, class dispatch table construction,
    multiple-inheritance instance-variable/method slot allocation, object instantiation, and
    [{< ... >}] functional cloning. *)

(** 31-bit signed hash tag identifying a public method name. *)
type tag

(** Zero-based slot index inside a class method dispatch table or object layout. *)
type label

(** Mutable class dispatch table describing object size, method closures, variable offsets, and initializers. *)
type table

(** Opaque method closure entry stored in a class dispatch table. *)
type meth

(** Opaque runtime representation of an OCaml object ([Object_tag = 248]). *)
type obj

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

(** Adjustable class-compilation parameters consulted during {!init_class}. *)
val params : params

(** [public_method_label name] computes the canonical 31-bit polymorphic-variant/method hash tag
    for public method identifier [name].
    @param name ASCII/UTF-8 method identifier string.
    @return 31-bit method {!tag}. *)
val public_method_label : string -> tag

(** [new_method table] allocates a fresh private/anonymous method slot in [table].
    @param table target class dispatch table.
    @return allocated slot {!label}. *)
val new_method : table -> label

(** [new_variable table name] looks up or allocates an instance-variable field index for [name]
    inside [table] (preserving slot sharing under multiple inheritance when [name] is non-empty).
    @param table target class dispatch table.
    @param name instance-variable identifier (or [""] for an unshared slot).
    @return allocated object field index. *)
val new_variable : table -> string -> int

(** [new_methods_variables table meths vals] allocates method labels for [meths] and instance-variable
    offsets for [vals] in a single batch for multiple-inheritance class headers.
    @param table target class dispatch table.
    @param meths array of method names to bind.
    @param vals array of instance-variable names to allocate.
    @return concatenated array of method labels followed by instance-variable field indices. *)
val new_methods_variables : table -> string array -> string array -> label array

(** [get_variable table name] retrieves the previously allocated object field index for [name].
    @param table target class dispatch table.
    @param name instance-variable identifier.
    @return field index in objects of [table]. *)
val get_variable : table -> string -> int

(** [get_variables table names] retrieves the object field indices for every name in [names].
    @param table target class dispatch table.
    @param names array of instance-variable identifiers.
    @return array of corresponding object field indices. *)
val get_variables : table -> string array -> int array

(** [add_initializer table init_fn] appends [init_fn] to the sequential [initializer] queue run
    when instantiating objects of [table].
    @param table target class dispatch table.
    @param init_fn initializer callback receiving [self]. *)
val add_initializer : table -> (obj -> unit) -> unit

(** [create_table public_methods] constructs a fresh class dispatch table pre-populated with
    sorted public method slots for [public_methods].
    @param public_methods array of public method names exposed by the class.
    @return unfinalized {!table}. *)
val create_table : string array -> table

(** [init_class table] finalizes method layout and records class statistics for [table].
    @param table class dispatch table to finalize. *)
val init_class : table -> unit

(** [inherits table vals virt_meths concr_meths super_data top] merges inherited variables and
    methods from a superclass constructor into [table] during multiple inheritance.
    @param table derived class dispatch table.
    @param vals inherited instance-variable names.
    @param virt_meths inherited virtual method names.
    @param concr_meths inherited concrete method names.
    @param super_data superclass builder quadruple [(init_fn, super_init, env_arg, env)].
    @param top [true] when invoked for the outermost concrete class instantiation.
    @return array of inherited bindings exposed to `super`. *)
val inherits :
  table ->
  string array ->
  string array ->
  string array ->
  (table -> (obj -> 'a) * (table -> obj -> 'b) * 'a * 'c) * 'd * 'e * 'c ->
  bool ->
  obj array

(** [make_class pub_meths class_init] builds and memoizes a top-level class descriptor from its
    public method list and table initializer.
    @param pub_meths array of public method names.
    @param class_init callback populating methods and instance variables in the class {!table}.
    @return quadruple [(new_obj, class_init, finalized_table, unit_env)]. *)
val make_class :
  string array ->
  (table -> unit -> 'a) ->
  'a * (table -> unit -> 'a) * (obj -> 'a) * unit

(** [get_method_label table name] resolves or registers the method slot {!label} for [name] in [table].
    @param table class dispatch table.
    @param name method identifier.
    @return method dispatch {!label}. *)
val get_method_label : table -> string -> label

(** [get_method_labels table names] resolves method slot labels for each identifier in [names].
    @param table class dispatch table.
    @param names array of method identifiers.
    @return array of resolved {!label}s. *)
val get_method_labels : table -> string array -> label array

(** [set_method table lbl closure] installs method implementation [closure] at slot [lbl] in [table].
    @param table target class dispatch table.
    @param lbl method slot label obtained from {!get_method_label} or {!new_method}.
    @param closure compiled method implementation accepting [self] as its first argument. *)
val set_method : table -> label -> meth -> unit

(** [get_method table lbl] fetches the method closure currently stored at slot [lbl] in [table].
    @param table target class dispatch table.
    @param lbl method slot label.
    @return installed {!meth} closure. *)
val get_method : table -> label -> meth

(** [set_methods table packed] bulk-installs [(label, closure)] entries encoded in [packed].
    @param table target class dispatch table.
    @param packed alternating or indexed array of method labels. *)
val set_methods : table -> label array -> unit

(** [narrow table vars virt_meths concr_meths] scopes private variables and private virtual
    methods prior to entering an [inherit] clause so unrelated private names remain isolated.
    @param table active class dispatch table.
    @param vars private variable names in the inherited class.
    @param virt_meths private virtual method names.
    @param concr_meths private concrete method names. *)
val narrow : table -> string array -> string array -> string array -> unit

(** [widen table] restores the enclosing class variable and method scope after an [inherit] clause.
    @param table active class dispatch table. *)
val widen : table -> unit

(** [create_object table] allocates a fresh object instance of [table] ([Object_tag = 248]) with
    field [0] pointing to [table]'s dispatch vector and field [1] set to a fresh unique object ID.
    @param table finalized class dispatch table.
    @return newly allocated {!obj}. *)
val create_object : table -> obj

(** [create_object_opt maybe_self table] returns [maybe_self] if non-null (when constructing via
    superclass delegation) or allocates a fresh object of [table] otherwise.
    @param maybe_self existing [self] pointer or null sentinel.
    @param table finalized class dispatch table.
    @return allocated or reused {!obj}. *)
val create_object_opt : obj -> table -> obj

(** [run_initializers self table] executes all registered [initializer] callbacks on [self] in
    declaration order.
    @param self newly constructed object receiver.
    @param table class dispatch table owning the initializer queue. *)
val run_initializers : obj -> table -> unit

(** [run_initializers_opt orig_self self table] runs initializers on [self] iff [orig_self] was the
    outermost allocation sentinel, returning [self].
    @param orig_self allocation sentinel passed to {!create_object_opt}.
    @param self constructed object receiver.
    @param table class dispatch table.
    @return initialized [self] object. *)
val run_initializers_opt : obj -> obj -> table -> obj

(** [create_object_and_run_initializers orig_self table] combines {!create_object_opt} and
    {!run_initializers_opt} in one step.
    @param orig_self allocation sentinel or existing [self].
    @param table finalized class dispatch table.
    @return allocated and initialized {!obj}. *)
val create_object_and_run_initializers : obj -> table -> obj

(** [copy o] shallow-clones object [o] for functional update syntax [{< f = v >}] and assigns a
    fresh monotonically increasing object ID in field [1].
    @param o source object to clone.
    @return shallow copy of [o] with a distinct object ID. *)
val copy : (< .. > as 'a) -> 'a

(** [stats ()] returns global object-system counters recorded across finalized classes.
    @return current {!stats} snapshot. *)
val stats : unit -> stats
