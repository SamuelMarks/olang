// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Expression, pattern, core type, and nominal type/exception/external declaration AST nodes.

use super::{
    ArrayKind, AttrPayload, Attribute, ClassDecl, ClassTypeDecl, ClosedFlag, Constant,
    ConstructorHead, DirectionFlag, IndexBracket, InjectivityFlag, ModPath, ModTypeName,
    ModuleBinding, MutableFlag, ObjectBody, OverrideFlag, ParamLabel, PolyVariantKind,
    PresenceFlag, PrivateFlag, QualIdent, RecFlag, ValueName, Variance,
};
use olang_types::compiler::{
    AttrName, ExprId, ExternalTypeTag, LabelIdent, LowerIdent, ModExprId, ModTypeId, OperatorIdent,
    PatId, PolyVarName, TypeExprId, UpperIdent,
};
use olang_types::span::SourceSpan;

/// First-class module package signature `S with type t1 = ty1 and type t2 = ty2`.
#[derive(Clone, Debug)]
pub struct PackageType {
    /// Target module-type path (`OP`, `M.S`).
    pub path: QualIdent<ModTypeName>,
    /// Associated `with type path = ty` sharing constraints.
    pub constraints: Vec<(QualIdent<LowerIdent>, TypeExprId)>,
}

/// Method or inherited row entry inside an `< ... >` structural object type.
#[derive(Clone, Debug)]
pub enum ObjectTypeField {
    /// Named method signature `m : ty` (where `ty` may be `TypeExpr::Poly`).
    Method {
        /// Public method name.
        name: LowerIdent,
        /// Method type (or polytype scheme).
        ty: TypeExprId,
    },
    /// Inherited object row type expression.
    Inherit(TypeExprId),
}

/// Entry inside a polymorphic variant row type (`[ ... ]`, `[> ... ]`, `[< ... ]`).
#[derive(Clone, Debug)]
pub enum PolyVariantField {
    /// Explicit backtick tag specification (`` `Tag ``, `` `Tag of int ``, `` `Tag of int & string ``).
    Tag {
        /// Backtick tag name without leading `` ` ``.
        name: PolyVarName,
        /// Whether an empty alternative is permitted (`of & int`).
        empty_conjunct: PresenceFlag,
        /// Zero (`nullary`), one, or more `&`-conjoined payload types.
        payloads: Vec<TypeExprId>,
    },
    /// Inherited polymorphic variant type abbreviation (``[ base_event | `Close of string ]``).
    Inherit(TypeExprId),
}

/// Surface OCaml 5.5.2 type expression node (`TypeExprId`).
#[derive(Clone, Debug)]
pub enum TypeExpr {
    /// Wildcard type `_`.
    Any,
    /// Type variable `'a`.
    Var(String),
    /// OCaml 5.4+ unlabeled (`int * string`) or labeled (`x:int * y:string`) product type.
    Tuple(Vec<(Option<LabelIdent>, TypeExprId)>),
    /// Standard, labeled (`x:int -> ...`), or optional (`?x:int -> ...`) function arrow type.
    Arrow {
        /// Parameter label mode.
        label: ParamLabel,
        /// Argument type.
        domain: TypeExprId,
        /// Return type.
        codomain: TypeExprId,
    },
    /// OCaml 5.5 module-dependent function arrow `(module M : S) -> body`.
    ModArrow {
        /// Bound module parameter name (`M`).
        name: UpperIdent,
        /// Expected module signature (`S`).
        sig_ty: ModTypeId,
        /// Dependent codomain type expression (`M.t -> M.u`).
        body: TypeExprId,
    },
    /// Parameterized or nullary nominal type constructor application (`int`, `'a list`, `('a, 'b) eq`).
    Constr {
        /// Prefix type arguments.
        args: Vec<TypeExprId>,
        /// Type constructor path.
        path: QualIdent<LowerIdent>,
    },
    /// Structural object row type (`< m : int; .. >` or `< >`).
    Object {
        /// Method and inherited object fields.
        fields: Vec<ObjectTypeField>,
        /// Closed `< ... >` vs open `< ...; .. >` row indicator.
        open_row: ClosedFlag,
    },
    /// Abbreviated class row type (`#shape`, `'a #node`).
    ClassPath {
        /// Prefix type arguments.
        args: Vec<TypeExprId>,
        /// Target class-type path following `#`.
        path: QualIdent<LowerIdent>,
    },
    /// Recursive/self alias type (`ty as 'self`).
    Alias {
        /// Underlying type expression.
        ty: TypeExprId,
        /// Bound type variable name without leading `'`.
        alias: String,
    },
    /// Universally quantified polytype scheme (`'a 'b. 'a -> 'b`) for fields, methods, and 5.5 poly params.
    Poly {
        /// Quantified type variable names without leading `'`.
        vars: Vec<String>,
        /// Quantified body type expression.
        body: TypeExprId,
    },
    /// Exact, open `[>`, or closed `[<` polymorphic variant type.
    PolyVariant {
        /// Exact, open, or closed delimiter flavor.
        kind: PolyVariantKind,
        /// Tag and inherited type specifications.
        fields: Vec<PolyVariantField>,
        /// Lower-bound required tags after `>` in `[< ... > `A `B ]`.
        gt_tags: Vec<PolyVarName>,
    },
    /// First-class module package type `(module S with type t = int)`.
    Package(PackageType),
    /// Uninterpreted type-level extension node (`[%ext ...]`).
    Extension {
        /// Dotted extension identifier.
        name: AttrName,
        /// Extension payload.
        payload: AttrPayload,
    },
}

/// Single field entry inside a record pattern (`{ key; fallback = p }`).
#[derive(Clone, Debug)]
pub struct RecordPatField {
    /// Qualified or unqualified record field name.
    pub field: QualIdent<LowerIdent>,
    /// Explicit sub-pattern (`Some(p)`), or `None` when punned (`{ key }`).
    pub pat: Option<PatId>,
}

/// Surface OCaml 5.5.2 pattern node (`PatId`).
#[derive(Clone, Debug)]
pub enum Pattern {
    /// Wildcard pattern `_`.
    Any,
    /// Value variable binding (`x` or `( + )`).
    Var(ValueName),
    /// Alias binding (`pat as x`).
    Alias {
        /// Matched sub-pattern.
        pat: PatId,
        /// Bound alias identifier.
        alias: LowerIdent,
    },
    /// Literal constant pattern (`0`, `-7`, `'a'`, `"str"`, `true`, `()`).
    Constant(Constant),
    /// Inclusive scalar range pattern (`'0' .. '9'`, `0 .. 9`).
    Interval {
        /// Lower bound constant.
        lo: Constant,
        /// Upper bound constant.
        hi: Constant,
    },
    /// OCaml 5.4+ unlabeled or labeled tuple pattern (`(a, b)`, `(~x, ~y)`, `(~y, ..)`).
    Tuple {
        /// Ordered `(optional_label, sub_pattern)` components.
        items: Vec<(Option<LabelIdent>, PatId)>,
        /// `Closed` for full tuples or `Open` when terminated by `, ..`.
        closed: ClosedFlag,
    },
    /// Variant constructor pattern (`None`, `Some x`, `Pack (type a) (t, v)`, `h :: t`).
    Construct {
        /// Constructor head (`Named`, `Nil`, or `Cons(hd, tl)`).
        ctor: ConstructorHead<PatId>,
        /// Optional explicit GADT existential binders `(type a b)`.
        type_vars: Vec<LowerIdent>,
        /// Optional constructor argument pattern.
        arg: Option<PatId>,
    },
    /// Polymorphic variant pattern (`` `Alpha ``, `` `Beta n ``).
    PolyVariant {
        /// Tag name without leading `` ` ``.
        tag: PolyVarName,
        /// Optional payload pattern.
        arg: Option<PatId>,
    },
    /// Record destructuring pattern (`{ x; y = p; _ }`).
    Record {
        /// Matched record fields.
        fields: Vec<RecordPatField>,
        /// `Open` when a trailing `; _` wildcard is present.
        closed: ClosedFlag,
    },
    /// Fixed-length array (`[| p1; p2 |]`) or OCaml 5.4 immutable array (`[|: p1; p2 :|]`) pattern.
    Array {
        /// Mutable/inferred vs explicit `iarray` delimiter kind.
        kind: ArrayKind,
        /// Element patterns.
        elems: Vec<PatId>,
    },
    /// Disjunctive or-pattern (`left | right`).
    Or {
        /// Left alternative pattern.
        left: PatId,
        /// Right alternative pattern.
        right: PatId,
    },
    /// Type-annotated pattern (`(p : ty)`, including 5.5 `(f : 'a. 'a -> 'a)`).
    Constraint {
        /// Constrained sub-pattern.
        pat: PatId,
        /// Expected type expression (or polytype scheme).
        ty: TypeExprId,
    },
    /// Polymorphic variant type-abbreviation dispatch pattern (`#base_event`).
    TypeDispatch(QualIdent<LowerIdent>),
    /// Lazy forcing pattern (`lazy p`).
    Lazy(PatId),
    /// First-class module unpacking pattern (`(module M)` or `(module M : S)`).
    UnpackModule {
        /// Bound uppercase module name (`None` for `(module _ : S)`).
        name: Option<UpperIdent>,
        /// Optional package signature annotation.
        sig_ty: Option<PackageType>,
    },
    /// Exception-catching match arm pattern (`exception BadInput n`).
    Exception(PatId),
    /// OCaml 5.3 deep effect-handler match arm pattern (`effect eff_pat, cont_pat`).
    Effect {
        /// Effect operation pattern (`'a Effect.t`).
        eff_pat: PatId,
        /// Deep continuation binder pattern (`('a, 'res) Effect.Deep.continuation`).
        cont_pat: PatId,
    },
    /// Local module-open pattern (`M.(p)`).
    Open {
        /// Opened module path.
        module_path: ModPath,
        /// Inner pattern evaluated with `module_path` in scope.
        pat: PatId,
    },
    /// Postfix attribute-annotated pattern (`(x [@warning "-27"])`, `Ctor p [@attr]`).
    Attributed {
        /// Underlying pattern handle.
        pat: PatId,
        /// Attached `[@...]` attributes.
        attrs: Vec<Attribute>,
    },
    /// Uninterpreted pattern-level extension node (`[%ext ...]`).
    Extension {
        /// Dotted extension identifier.
        name: AttrName,
        /// Extension payload.
        payload: AttrPayload,
    },
}

/// Formal parameter in `fun` or `let f ... =` definitions.
#[derive(Clone, Debug)]
pub enum FuncParam {
    /// Value parameter (`x`, `(x : int)`, `(f : 'a. 'a -> 'a)`, `~lbl:p`, `?(opt = d)`).
    Val {
        /// Positional, `~lbl`, or `?opt` parameter label.
        label: ParamLabel,
        /// Optional default value expression for `?opt` parameters.
        default: Option<ExprId>,
        /// Parameter binder pattern.
        pat: PatId,
    },
    /// Locally abstract type parameter `(type a b)`.
    NewType(Vec<LowerIdent>),
    /// OCaml 5.5 modular-explicit module parameter `(module M : S)` or `(module _ : S)`.
    Module {
        /// Bound uppercase module identifier (`None` for wildcard `_`).
        name: Option<UpperIdent>,
        /// Required parameter module signature.
        sig_ty: ModTypeId,
    },
}

/// Explicit type/coercion annotation on a `let` or `method` binding (`: ty`, `: 'a. ty`, `: type a. ty`, `:> ty`).
#[derive(Clone, Debug)]
pub enum LetTypeConstraint {
    /// Monomorphic or standard polymorphic type annotation (`: ty`).
    Simple(TypeExprId),
    /// Explicit universal scheme (`: 'a 'b. ty`).
    Poly {
        /// Universally quantified type variables.
        vars: Vec<String>,
        /// Body type expression.
        ty: TypeExprId,
    },
    /// Locally abstract GADT recursion annotation (`: type a b. ty`).
    LocallyAbstract {
        /// Locally abstract type constructor names.
        types: Vec<LowerIdent>,
        /// Body type expression.
        ty: TypeExprId,
    },
    /// Upcast coercion on binding (`: t1 :> t2` or `:> t2`).
    Coerce {
        /// Optional ground type before `:>`.
        ground: Option<TypeExprId>,
        /// Target supertype after `:>`.
        target: TypeExprId,
    },
}

/// Single binding inside `let [rec] b1 and b2`.
#[derive(Clone, Debug)]
pub struct LetBinding {
    /// Bound pattern (or function identifier pattern when `params` is non-empty).
    pub pat: PatId,
    /// Desugared or surface formal parameters (`let f p1 p2 = ...`).
    pub params: Vec<FuncParam>,
    /// Optional return/binding type constraint.
    pub ty_constraint: Option<LetTypeConstraint>,
    /// Right-hand side expression.
    pub expr: ExprId,
    /// Attached `[@@...]` / `[@...]` attributes.
    pub attrs: Vec<Attribute>,
    /// Source span of this binding.
    pub span: SourceSpan,
}

/// Single binding clause inside `let* p = e` / `and+ p = e` binding operators.
#[derive(Clone, Debug)]
pub struct LetOpBinding {
    /// Bound pattern.
    pub pat: PatId,
    /// Optional parameters (`let* f x = ...`).
    pub params: Vec<FuncParam>,
    /// Optional type constraint (`: ty`).
    pub ty: Option<TypeExprId>,
    /// Right-hand side monadic/applicative expression.
    pub expr: ExprId,
}

/// Right-hand side of a `match` / `function` / `try` arm (either an expression or GADT refutation `.`).
#[derive(Clone, Debug)]
pub enum MatchRhs {
    /// Standard evaluated branch body expression.
    Expr(ExprId),
    /// Uninhabited GADT refutation clause (`.`).
    RefutationDot,
}

/// Single clause `| pat [when guard] -> rhs` in `match`, `function`, or `try`.
#[derive(Clone, Debug)]
pub struct MatchArm {
    /// Matched pattern (including `exception` and 5.3 `effect` patterns in `match`).
    pub pat: PatId,
    /// Optional boolean `when` guard expression.
    pub guard: Option<ExprId>,
    /// Branch body or `.` refutation marker.
    pub rhs: MatchRhs,
    /// Source span of the arm.
    pub span: SourceSpan,
}

/// Anonymous function flavor (`fun params -> body` vs `function | arms`).
#[derive(Clone, Debug)]
pub enum FunctionExpr {
    /// Multi-parameter `fun p1 p2 [: ret_ty] -> body`.
    Fun {
        /// Non-empty parameter list.
        params: Vec<FuncParam>,
        /// Optional return type annotation before `->`.
        ret_ty: Option<TypeExprId>,
        /// Function body expression.
        body: ExprId,
    },
    /// Unary pattern-matching `function | p1 -> e1 | ...`.
    Cases(Vec<MatchArm>),
}

/// Call-site argument with optional `~lbl:` or `?opt:` label.
#[derive(Clone, Debug)]
pub struct CallArg {
    /// Positional, labeled, or optional call label.
    pub label: ParamLabel,
    /// Argument expression.
    pub expr: ExprId,
}

/// Field initializer inside a record literal (`{ x = 1; y }`).
#[derive(Clone, Debug)]
pub struct RecordExprField {
    /// Qualified or unqualified record field name.
    pub field: QualIdent<LowerIdent>,
    /// Explicit field value (`Some(e)`), or `None` when field-punned (`{ y }`).
    pub value: Option<ExprId>,
}

/// OCaml 5.5 generalized local declaration inside `let <item> in body` (plus `M.(body)`).
#[derive(Clone, Debug)]
pub enum LocalDeclItem {
    /// `let [nonrec] type t = ... in body` (OCaml 5.5+).
    Type {
        /// Recursion mode (`Recursive` default vs `NonRecursive` for `let nonrec type`).
        rec_flag: RecFlag,
        /// Mutually recursive local type declarations.
        decls: Vec<TypeDecl>,
    },
    /// `let module M (X : S) : R = me in body`.
    Module(ModuleBinding),
    /// `let module type S = mt in body` (OCaml 5.5+).
    ModuleType {
        /// Local module-type name.
        name: ModTypeName,
        /// Optional signature definition.
        sig_ty: Option<ModTypeId>,
    },
    /// `let class c = ... in body` (OCaml 5.5+).
    Class(Vec<ClassDecl>),
    /// `let class type ct = ... in body` (OCaml 5.5+).
    ClassType(Vec<ClassTypeDecl>),
    /// `let exception E of ... in body`.
    Exception(ExceptionDecl),
    /// `let open [!] M in body` or `M.(body)`.
    Open {
        /// Fresh vs `!` override open.
        override_flag: OverrideFlag,
        /// Opened module expression.
        expr: ModExprId,
    },
}

/// Surface OCaml 5.5.2 expression node (`ExprId`).
#[derive(Clone, Debug)]
pub enum Expr {
    /// Value or operator identifier (`x`, `List.map`, `( + )`).
    Ident(QualIdent<ValueName>),
    /// Scalar, string, bool, or `()` constant.
    Constant(Constant),
    /// Local `let [rec] b1 and b2 in body`.
    Let {
        /// Non-recursive vs recursive flag.
        rec_flag: RecFlag,
        /// Non-empty binding group.
        bindings: Vec<LetBinding>,
        /// Expression evaluated in the extended scope.
        body: ExprId,
    },
    /// Binding-operator chain `let* x = e1 and+ y = e2 in body`.
    LetOp {
        /// Leading operator token (`let*`, `let+`, etc.).
        let_op: String,
        /// First binding clause.
        first: LetOpBinding,
        /// Additional `and*` / `and+` clauses.
        ands: Vec<(String, LetOpBinding)>,
        /// Continuation body expression.
        body: ExprId,
    },
    /// OCaml 5.5 generalized local item `let type/module/module type/class/class type/exception/open ... in body`.
    LetLocalItem {
        /// Local declaration item.
        item: Box<LocalDeclItem>,
        /// Expression evaluated with the local declaration in scope.
        body: ExprId,
    },
    /// Anonymous `fun ... -> ...` or `function | ...` abstraction.
    Function(FunctionExpr),
    /// Function or operator application `func arg1 ... argN`.
    Apply {
        /// Callee expression.
        func: ExprId,
        /// Non-empty argument list.
        args: Vec<CallArg>,
    },
    /// Pattern-matching `match scrutinee with | ...` (supporting `exception` and 5.3 `effect` arms).
    Match {
        /// Scrutinee expression.
        scrutinee: ExprId,
        /// Ordered match arms.
        arms: Vec<MatchArm>,
    },
    /// Exception handler `try body with | ...`.
    Try {
        /// Protected expression.
        body: ExprId,
        /// Exception handler arms.
        arms: Vec<MatchArm>,
    },
    /// OCaml 5.4+ unlabeled or labeled tuple expression (`(1, 2)`, `(~x:1, ~y:2)`).
    Tuple(Vec<(Option<LabelIdent>, ExprId)>),
    /// Variant or list constructor application (`None`, `Some x`, `[]`, `h :: t`).
    Construct {
        /// Constructor head (`Named`, `Nil`, or `Cons(hd, tl)`).
        ctor: ConstructorHead<ExprId>,
        /// Optional payload expression (inline record `{ ... }` is represented as `Expr::Record`).
        arg: Option<ExprId>,
    },
    /// Polymorphic variant constructor expression (`` `Alpha ``, `` `Beta 42 ``).
    PolyVariant {
        /// Backtick tag name.
        tag: PolyVarName,
        /// Optional payload expression.
        arg: Option<ExprId>,
    },
    /// Record literal `{ f = v }` or functional record update `{ base with f = v }`.
    Record {
        /// Optional base record expression before `with`.
        base: Option<ExprId>,
        /// Field initializers.
        fields: Vec<RecordExprField>,
    },
    /// Record field projection `base.field`.
    Field {
        /// Base record expression.
        base: ExprId,
        /// Projected field path.
        field: QualIdent<LowerIdent>,
    },
    /// Mutable record field mutation `base.field <- value`.
    SetField {
        /// Base record expression.
        base: ExprId,
        /// Mutated field path.
        field: QualIdent<LowerIdent>,
        /// Assigned value expression.
        value: ExprId,
    },
    /// Array/String/Bigarray/custom indexing `base.(i)` / `base.M.%(i1; i2) <- value`.
    Index {
        /// Delimiter style (`()`, `[]`, `{}`).
        bracket: IndexBracket,
        /// Optional module path qualifying the indexing operator (`M` in `base.M.%(i)`).
        op_module_path: Option<ModPath>,
        /// Optional custom dot-operator symbol (e.g. `%` in `a.%(0)`).
        custom_op: Option<OperatorIdent>,
        /// Indexed container expression.
        base: ExprId,
        /// Non-empty index expression list (multi-dimensional for `.{i, j}` or `.%(i1; i2)`).
        indices: Vec<ExprId>,
        /// Optional assigned value when followed by `<- rhs`.
        assign: Option<ExprId>,
    },
    /// OCaml 5.4 interior atomic field location `[%atomic.loc base.field]`.
    AtomicLoc {
        /// Record expression owning the `[@atomic]` field.
        base: ExprId,
        /// Target atomic record field path.
        field: QualIdent<LowerIdent>,
    },
    /// Array `[| e1; e2 |]` or OCaml 5.4 immutable array `[|: e1; e2 :|]` literal.
    Array {
        /// Mutable/inferred vs explicit `iarray` delimiter kind.
        kind: ArrayKind,
        /// Element expressions.
        elems: Vec<ExprId>,
    },
    /// Conditional `if cond then then_br [else else_br]`.
    IfThenElse {
        /// Boolean condition expression.
        cond: ExprId,
        /// `then` branch expression.
        then_br: ExprId,
        /// Optional `else` branch expression.
        else_br: Option<ExprId>,
    },
    /// Imperative sequencing `first; second`.
    Sequence {
        /// First side-effecting expression.
        first: ExprId,
        /// Subsequent expression.
        second: ExprId,
    },
    /// Imperative `while cond do body done` loop.
    While {
        /// Loop continuation condition.
        cond: ExprId,
        /// Loop body expression.
        body: ExprId,
    },
    /// Imperative `for var = start to|downto finish do body done` loop.
    For {
        /// Loop index variable (`None` for `for _ = ...`).
        var: Option<LowerIdent>,
        /// Inclusive start bound expression.
        start: ExprId,
        /// `Upto` (`to`) or `Downto` (`downto`).
        dir: DirectionFlag,
        /// Inclusive end bound expression.
        finish: ExprId,
        /// Loop body expression.
        body: ExprId,
    },
    /// Explicit type annotation `(expr : ty)`.
    Constraint {
        /// Annotated expression.
        expr: ExprId,
        /// Asserted type expression.
        ty: TypeExprId,
    },
    /// Subtyping coercion `(expr :> target)` or `(expr : ground :> target)`.
    Coerce {
        /// Coerced expression.
        expr: ExprId,
        /// Optional explicit ground domain type.
        ground: Option<TypeExprId>,
        /// Target supertype.
        target: TypeExprId,
    },
    /// Object method invocation `recv#method_name`.
    SendMethod {
        /// Receiver object expression.
        recv: ExprId,
        /// Target public/self method identifier.
        method_name: LowerIdent,
    },
    /// Class instantiation `new class_path`.
    NewInstance(QualIdent<LowerIdent>),
    /// Mutable object instance variable assignment `name <- value`.
    SetInstVar {
        /// Instance variable identifier.
        name: LowerIdent,
        /// New value expression.
        value: ExprId,
    },
    /// Functional object shallow copy `{< f1 = e1; f2 = e2 >}`.
    CloneObject(Vec<(LowerIdent, ExprId)>),
    /// Standalone immediate object `object (self) ... end`.
    ImmediateObject(ObjectBody),
    /// First-class module packing `(module M)` or `(module M : S)`.
    PackModule {
        /// Packed module expression.
        expr: ModExprId,
        /// Optional package signature annotation.
        sig_ty: Option<PackageType>,
    },
    /// Runtime assertion `assert expr`.
    Assert(ExprId),
    /// Deferred thunk `lazy expr`.
    Lazy(ExprId),
    /// Uninterpreted syntactic extension node `[%name payload]`.
    Extension {
        /// Dotted extension identifier.
        name: AttrName,
        /// Extension payload.
        payload: AttrPayload,
    },
    /// Postfix attribute-annotated expression `expr [@attr]`.
    Attributed {
        /// Inner expression.
        expr: ExprId,
        /// Attached `[@...]` attribute.
        attr: Attribute,
    },
}

/// Formal type parameter on a `type` or `class` declaration (`'a`, `+'a`, `-!'a`, `_`).
#[derive(Clone, Debug)]
pub struct TypeParam {
    /// Optional type variable name (`None` for anonymous `_`).
    pub name: Option<String>,
    /// Variance marker (`+`, `-`, or invariant).
    pub variance: Variance,
    /// Injectivity marker (`!`).
    pub injectivity: InjectivityFlag,
}

/// Record field declaration `{ [mutable] name : ty [@atomic] }` (used in records and inline records).
#[derive(Clone, Debug)]
pub struct RecordFieldDecl {
    /// Field mutability (`mutable` vs immutable).
    pub mutable_flag: MutableFlag,
    /// Field identifier.
    pub name: LowerIdent,
    /// Field type (may be `TypeExpr::Poly` for higher-rank polymorphic fields).
    pub ty: TypeExprId,
    /// Field attributes (including OCaml 5.4 `[@atomic]`).
    pub attrs: Vec<Attribute>,
}

/// Constructor payload specification in ADTs, GADTs, and exceptions.
#[derive(Clone, Debug)]
pub enum ConstructorArgs {
    /// Positional product arguments (`C` when empty, `C of t1 * t2` when non-empty).
    Tuple(Vec<TypeExprId>),
    /// Inline record payload (`C of { mutable x : int; y : string }`).
    InlineRecord(Vec<RecordFieldDecl>),
}

/// Single variant or GADT constructor declaration (`| C of ...`, `| C : 'a. args -> ret`, or `| C : type a. args -> ret`).
#[derive(Clone, Debug)]
pub struct ConstructorDecl {
    /// Constructor uppercase name.
    pub name: UpperIdent,
    /// Optional explicit GADT `'a 'b.` universal quantifiers after `:`.
    pub vars: Vec<String>,
    /// Optional explicit GADT `type a b.` locally abstract universal quantifiers after `:`.
    pub explicit_type_vars: Vec<LowerIdent>,
    /// Positional tuple or inline record constructor arguments.
    pub args: ConstructorArgs,
    /// Optional GADT return type (`Some(ret_ty)` for `C : ... -> ret_ty` or `C : ret_ty`).
    pub gadt_ret: Option<TypeExprId>,
    /// Attached constructor attributes.
    pub attrs: Vec<Attribute>,
    /// Source span of the constructor declaration.
    pub span: SourceSpan,
}

/// Representation body of a `type` declaration.
#[derive(Clone, Debug)]
pub enum TypeDeclKind {
    /// Abstract or pure type-alias declaration (`type t` or `type t = int`).
    Abstract,
    /// Algebraic or GADT variant declaration (`type t = A | B of int`).
    Variant(Vec<ConstructorDecl>),
    /// Record declaration (`type t = { x : int; mutable y : float [@atomic] }`).
    Record(Vec<RecordFieldDecl>),
    /// Extensible open type (`type t = ..`).
    Open,
    /// OCaml 5.5 nominal FFI external type (`type t = external "name"`).
    External(ExternalTypeTag),
}

/// Complete `type` declaration (`type ('a, 'b) t = manifest = kind constraint 'a = ... [@@unboxed]`).
#[derive(Clone, Debug)]
pub struct TypeDecl {
    /// Type parameters.
    pub params: Vec<TypeParam>,
    /// Declared lowercase type constructor name.
    pub name: LowerIdent,
    /// Optional type equation manifest (`= ty`).
    pub manifest: Option<TypeExprId>,
    /// Public vs `private` representation modifier.
    pub private_flag: PrivateFlag,
    /// Variant, record, open, external, or abstract representation kind.
    pub kind: TypeDeclKind,
    /// Trailing `constraint 'a = ty` clauses.
    pub constraints: Vec<(TypeExprId, TypeExprId)>,
    /// Attached `[@@...]` attributes (such as `[@@unboxed]`).
    pub attrs: Vec<Attribute>,
    /// Source span of this declaration.
    pub span: SourceSpan,
}

/// Extensible type addition (`type _ Effect.t += Ping : int Effect.t` or `type exn += Custom of int`).
#[derive(Clone, Debug)]
pub struct TypeExtension {
    /// Type parameters matching the extended open type.
    pub params: Vec<TypeParam>,
    /// Target extensible type path (`Effect.t`, `exn`).
    pub path: QualIdent<LowerIdent>,
    /// Optional `private` modifier on extension constructors.
    pub private_flag: PrivateFlag,
    /// Newly added constructors.
    pub constructors: Vec<ConstructorDecl>,
    /// Attached `[@@...]` attributes.
    pub attrs: Vec<Attribute>,
    /// Source span of the type extension.
    pub span: SourceSpan,
}

/// Exception declaration body (`exception E of int`, GADT `exception E : ...`, or `exception E = M.E`).
#[derive(Clone, Debug)]
pub enum ExceptionDeclKind {
    /// Generative exception constructor (`exception E of t1 * t2` or `exception E : t -> exn`).
    Constructor {
        /// Tuple or inline-record payload arguments.
        args: ConstructorArgs,
        /// Optional GADT return type (`exn`).
        gadt_ret: Option<TypeExprId>,
    },
    /// Exception alias rebinding (`exception E = M.Other`).
    Rebind(QualIdent<UpperIdent>),
}

/// Standalone `exception` declaration in structure, signature, or `let exception` position.
#[derive(Clone, Debug)]
pub struct ExceptionDecl {
    /// Exception constructor name.
    pub name: UpperIdent,
    /// Generative payload or alias target.
    pub kind: ExceptionDeclKind,
    /// Attached attributes.
    pub attrs: Vec<Attribute>,
    /// Source span of the exception declaration.
    pub span: SourceSpan,
}

/// C FFI `external` primitive declaration (`external f : ty = "c_stub" [@@noalloc]`).
#[derive(Clone, Debug)]
pub struct ExternalDecl {
    /// OCaml value or operator name.
    pub name: ValueName,
    /// Annotated FFI signature (with `[@unboxed]` / `[@untagged]` on parameter/return `TypeExpr`s).
    pub ty: TypeExprId,
    /// Non-empty C symbol name list (1 symbol, or `[bytecode_sym, native_sym]`).
    pub primitives: Vec<String>,
    /// Declaration attributes (such as `[@@noalloc]`).
    pub attrs: Vec<Attribute>,
    /// Source span of the `external` declaration.
    pub span: SourceSpan,
}
