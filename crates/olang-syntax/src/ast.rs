// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Strongly typed arena-allocated surface AST for OCaml 5.5.2 `.ml` and `.mli` units.
//!
//! Recursive syntax subtrees live in `AstArena` pools indexed by validated handles
//! (`ExprId`, `PatId`, `TypeExprId`, `ModExprId`, `ModTypeId`, `ClassExprId`, `ClassTypeId`,
//! `StructItemId`, `SigItemId`) with fallible `AstArena::get` lookups.

use olang_error::{OlangError, OlangResult};
use olang_types::{
    compiler::{
        AttrName, ClassExprId, ClassTypeId, ExprId, ExternalTypeTag, LabelIdent, LowerIdent,
        ModExprId, ModTypeId, OperatorIdent, PatId, PolyVarName, SigItemId, StructItemId,
        TypeExprId, UpperIdent,
    },
    span::SourceSpan,
};

use crate::lexer::{IntSuffix, Keyword};

/// Boolean literal constant (`false` or `true`) avoiding raw `bool` primitive obsession.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoolLit {
    /// OCaml `false` literal.
    False,
    /// OCaml `true` literal.
    True,
}

/// Recursion mode on `let` and `type` declarations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecFlag {
    /// Non-recursive binding (`let x = ...` or `type nonrec t = ...`).
    NonRecursive,
    /// Recursive binding (`let rec f = ...` or default `type t = ...`).
    Recursive,
}

/// Record field or object instance-variable mutability modifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MutableFlag {
    /// Immutable field or instance variable.
    Immutable,
    /// Mutable field (`mutable f : ty` or `val mutable x = e`).
    Mutable,
}

/// Type, method, or type-extension visibility modifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrivateFlag {
    /// Publicly constructible/callable definition.
    Public,
    /// Private type (`private ...`) or private class method (`method private ...`).
    Private,
}

/// Class, class-type, method, or instance-variable virtuality modifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VirtualFlag {
    /// Concrete definition with an implementation.
    Concrete,
    /// Abstract `virtual` class, method, or instance variable.
    Virtual,
}

/// Explicit override bang (`!`) marker on `open!`, `inherit!`, `val!`, or `method!`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverrideFlag {
    /// Standard declaration without `!`.
    Fresh,
    /// Explicit override declaration with `!` (`method!`, `inherit!`, `val!`, `open!`).
    Override,
}

/// Row/pattern openness marker (`..` or `_` wildcard tail).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClosedFlag {
    /// Exact closed tuple pattern, record pattern, or `< ... >` object type.
    Closed,
    /// Open partial pattern (`..` / `_`) or `< ...; .. >` row-polymorphic object type.
    Open,
}

/// Iteration direction in `for` loops (`to` vs `downto`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirectionFlag {
    /// Ascending loop (`to`).
    Upto,
    /// Descending loop (`downto`).
    Downto,
}

/// Type parameter variance annotation (`+` covariant, `-` contravariant, or invariant).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variance {
    /// Unannotated invariant type parameter (`'a`).
    Invariant,
    /// Covariant type parameter (`+'a`).
    Covariant,
    /// Contravariant type parameter (`-'a`).
    Contravariant,
    /// Bivariant phantom type parameter (`+-'a` / `-+'a`, or inferred unused phantom parameter).
    Bivariant,
}

/// Type parameter injectivity annotation (`!` in `!'a` or `+!'a`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InjectivityFlag {
    /// Standard type parameter without `!`.
    NonInjective,
    /// Injective type parameter (`!'a`).
    Injective,
}

/// Surface array literal/pattern delimiter kind (OCaml 5.4 mutable/type-directed `[|...|]` vs immutable `[|:...:|]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArrayKind {
    /// Standard `[| ... |]` literal or pattern (mutable `'a array`, or type-directed `'a iarray` in 5.4+).
    MutableOrInferred,
    /// Explicit immutable array `[|: ... :|]` literal or pattern (OCaml 5.4+).
    ImmutableIarray,
}

/// Polymorphic variant row delimiter kind (`[ ... ]`, `[> ... ]`, `[< ... ]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolyVariantKind {
    /// Exact closed polymorphic variant ``[ `A | `B of int ]``.
    Exact,
    /// Lower-bounded open polymorphic variant ``[> `A | `B of int ]``.
    Open,
    /// Upper-bounded closed polymorphic variant ``[< `A | `B of int > `A ]``.
    Closed,
}

/// Presence of an empty nullary alternative inside a conjunctive polymorphic variant tag (`of & t`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresenceFlag {
    /// Tag requires one of the listed payload types (`of t1 & t2`).
    Absent,
    /// Tag permits both nullary and payload forms (`of & t1`).
    Present,
}

/// Bracket depth of an OCaml attribute (`[@...]`, `[@@...]`, `[@@@...]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttrStyle {
    /// Expression/type/pattern inline attribute (`[@id ...]`).
    ItemAt,
    /// Declaration-attached attribute (`[@@id ...]`).
    DeclAtAt,
    /// Standalone floating structure/signature attribute (`[@@@id ...]`).
    FloatingAtAtAt,
}

/// Delimiter family for indexing syntax (`.()`, `.[]`, `.{}`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexBracket {
    /// Array-style parentheses `.(i)`.
    Paren,
    /// String/Bytes-style brackets `.[i]`.
    Bracket,
    /// Bigarray-style braces `.{i, j}`.
    Brace,
}

/// Label kind on arrow types, function parameters, and call-site arguments.
#[derive(Clone, Debug)]
pub enum ParamLabel {
    /// Unlabeled positional parameter or argument.
    Nolabel,
    /// Mandatory labeled parameter or argument (`~lbl:`).
    Labeled(LabelIdent),
    /// Optional labeled parameter or argument (`?lbl:`).
    Optional(LabelIdent),
}

/// Structured module path supporting projections (`M.N`) and functor applications (`F(A)`).
#[derive(Clone, Debug)]
pub enum ModPath {
    /// Single uppercase module identifier (`M`).
    Ident(UpperIdent),
    /// Nested submodule projection (`P.M`).
    Dot(Box<Self>, UpperIdent),
    /// Applicative functor path application (`F(A)`).
    Apply(Box<Self>, Box<Self>),
}

/// Module-type identifier (OCaml permits both `UPPER` and `lower` module type names).
#[derive(Clone, Debug)]
pub enum ModTypeName {
    /// Uppercase module-type identifier (`SEED`, `MONOID`).
    Upper(UpperIdent),
    /// Lowercase module-type identifier (`s`).
    Lower(LowerIdent),
}

/// Optionally module-qualified identifier (`x` or `M.N.x` or `F(A).t`).
#[derive(Clone, Debug)]
pub struct QualIdent<T> {
    /// Optional leading module path prefix (`M.N` or `F(A)`).
    pub module_path: Option<ModPath>,
    /// Terminal unqualified identifier.
    pub name: T,
}

/// Arity mode of a user-defined OCaml custom indexing operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexOpArity {
    /// Single-index form (`.%()`, `.%[]`, `.%{}`).
    Single,
    /// Semicolon-separated multi-index array form (`.%(;..)`, `.%[;..]`, `.%{;..}`).
    MultiIndex,
}

/// Read vs write mode of a user-defined OCaml custom indexing operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexOpAccess {
    /// Read projection (`.%()`).
    Get,
    /// Mutation assignment (`.%()<-`).
    Set,
}

/// Strongly typed user-defined OCaml custom indexing operator name (`.%()`, `.%[;..]<-`, etc.).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CustomIndexOp {
    /// Optional custom dot-operator symbol (`Some("%")` in `.%()`, `None` in `.()`).
    pub op: Option<OperatorIdent>,
    /// Bracket family (`()`, `[]`, `{}`).
    pub bracket: IndexBracket,
    /// Single-index vs `;..` multi-index array form.
    pub arity: IndexOpArity,
    /// Read vs `<-` assignment form.
    pub access: IndexOpAccess,
}

impl CustomIndexOp {
    /// Formats the canonical OCaml value-namespace operator string (e.g. `".%()"`, `".%[;..]<-"`).
    ///
    /// # Returns
    /// Canonical custom indexing operator identifier without surrounding parentheses.
    #[must_use]
    pub fn canonical_name(&self) -> String {
        let (open_ch, close_ch) = match self.bracket {
            IndexBracket::Paren => ('(', ')'),
            IndexBracket::Bracket => ('[', ']'),
            IndexBracket::Brace => ('{', '}'),
        };
        let op_str = self.op.as_ref().map_or("", OperatorIdent::as_str);
        let arity_str = match self.arity {
            IndexOpArity::Single => "",
            IndexOpArity::MultiIndex => ";..",
        };
        let access_str = match self.access {
            IndexOpAccess::Get => "",
            IndexOpAccess::Set => "<-",
        };
        format!(".{op_str}{open_ch}{arity_str}{close_ch}{access_str}")
    }
}

/// Value-namespace identifier: lowercase identifier or parenthesized symbolic/keyword/indexing operator.
#[derive(Clone, Debug)]
pub enum ValueName {
    /// Standard lowercase value identifier (`x`, `fold_left`, `λ_computed`).
    Ident(LowerIdent),
    /// Parenthesized symbolic operator (`( + )`, `( |+> )`, `( = )`, `( ! )`).
    Operator(OperatorIdent),
    /// Parenthesized infix keyword operator (`( mod )`, `( land )`, `( lor )`, `( lxor )`, `( lsl )`, `( lsr )`, `( asr )`, `( or )`).
    KeywordOp(Keyword),
    /// Parenthesized user-defined indexing operator (`( .%() )`, `( .%[]<- )`, `( .%{;..} )`).
    IndexOperator(CustomIndexOp),
}

/// Constructor head covering named uppercase constructors alongside built-in `[]` and `(::)`.
#[derive(Clone, Debug)]
pub enum ConstructorHead<Id> {
    /// User-defined or stdlib uppercase constructor (`None`, `Some`, `M.Tag`).
    Named(QualIdent<UpperIdent>),
    /// Empty list constructor `[]`.
    Nil,
    /// Infix list cons constructor `head :: tail`.
    Cons(Id, Id),
}

/// Surface literal constant in expression or pattern position.
#[derive(Clone, Debug)]
pub enum Constant {
    /// Integer literal text (including optional leading `-` in patterns) and width suffix.
    Int(String, IntSuffix),
    /// IEEE-754 floating-point literal text (decimal or hex).
    Float(String),
    /// Single 8-bit `char` literal.
    Char(u8),
    /// Double-quoted byte string literal.
    String(Vec<u8>),
    /// Delimited raw string literal `{delim|body|delim}`.
    RawString {
        /// Matching lowercase/underscore delimiter tag (empty for `{|...|}`).
        delim: String,
        /// Uninterpreted raw string contents.
        body: String,
    },
    /// Boolean constant (`true` or `false`).
    Bool(BoolLit),
    /// Unit constant `()`.
    Unit,
}

/// Payload carried inside an attribute (`[@id ...]`) or extension node (`[%id ...]`).
#[derive(Clone, Debug)]
pub enum AttrPayload {
    /// Empty payload (`[@unboxed]`, `[@@noalloc]`).
    Empty,
    /// Single-expression payload (`[@@@warning "-8"]`, `[%ext expr]`).
    Expr(ExprId),
    /// Multi-item or declaration structure payload (`PStr`: `[%ext let x = 1]`, `[%%ext type t = int]`).
    Structure(Vec<StructItemId>),
    /// Signature items payload (`PSig`: `[%ext: val x : int]`).
    Signature(Vec<SigItemId>),
    /// Type payload (`PTyp`: `[%ext: int -> string]`).
    Type(TypeExprId),
    /// Pattern and optional `when` guard payload (`PPat`: `[%ext? Some x when x > 0]`).
    Pattern {
        /// Payload pattern handle.
        pat: PatId,
        /// Optional `when` guard expression handle.
        guard: Option<ExprId>,
    },
}

/// Structured OCaml attribute (`[@...]`, `[@@...]`, or `[@@@...]`).
#[derive(Clone, Debug)]
pub struct Attribute {
    /// Bracket style (`[@`, `[@@`, or `[@@@`).
    pub style: AttrStyle,
    /// Dotted attribute identifier (`unboxed`, `tailcall`, `atomic`).
    pub name: AttrName,
    /// Optional structured payload.
    pub payload: AttrPayload,
    /// Source span of the full attribute bracket.
    pub span: SourceSpan,
}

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

/// Field inside an `object ... end` immediate object or class body.
#[derive(Clone, Debug)]
pub enum ClassField {
    /// Superclass inheritance `inherit [!] class_expr [as super_id]`.
    Inherit {
        /// `Fresh` vs `Override` (`inherit!`).
        override_flag: OverrideFlag,
        /// Inherited class expression.
        class_expr: ClassExprId,
        /// Optional `as super_name` binding.
        alias: Option<LowerIdent>,
    },
    /// Instance variable `val [!] [mutable] [virtual] name [: ty] [= init]`.
    Val {
        /// `Fresh` vs `Override` (`val!`).
        override_flag: OverrideFlag,
        /// `Immutable` vs `Mutable`.
        mutable_flag: MutableFlag,
        /// `Concrete` vs `Virtual`.
        virtual_flag: VirtualFlag,
        /// Instance variable name.
        name: LowerIdent,
        /// Optional type annotation.
        ty: Option<TypeExprId>,
        /// Optional initializer expression (`None` for `val virtual`).
        init: Option<ExprId>,
    },
    /// Method definition `method [!] [private] [virtual] name params [: ty] [= body]`.
    Method {
        /// `Fresh` vs `Override` (`method!`).
        override_flag: OverrideFlag,
        /// `Public` vs `Private`.
        private_flag: PrivateFlag,
        /// `Concrete` vs `Virtual`.
        virtual_flag: VirtualFlag,
        /// Method identifier.
        name: LowerIdent,
        /// Formal parameters (empty for zero-arg methods or `method virtual`).
        params: Vec<FuncParam>,
        /// Optional explicit method/polytype annotation.
        ty: Option<LetTypeConstraint>,
        /// Method body (`None` for `method virtual`).
        body: Option<ExprId>,
    },
    /// Post-allocation `initializer expr` hook.
    Initializer(ExprId),
    /// Type equality `constraint t1 = t2`.
    Constraint(TypeExprId, TypeExprId),
    /// Floating object/class body attribute `[@@@id ...]`.
    FloatingAttr(Attribute),
    /// Uninterpreted class-field extension `[%%id ...]`.
    Extension {
        /// Dotted extension identifier.
        name: AttrName,
        /// Extension payload.
        payload: AttrPayload,
    },
    /// Item-attributed class field (`method m = 1 [@@inline]`).
    Attributed {
        /// Underlying class field.
        field: Box<Self>,
        /// Attached `[@@...]` item attributes.
        attrs: Vec<Attribute>,
    },
}

/// Shared body of `object (self_pat) ... end` in immediate objects and class definitions.
#[derive(Clone, Debug)]
pub struct ObjectBody {
    /// Optional self binder pattern (`(self)` or `(_ : 'self)`).
    pub self_pat: Option<PatId>,
    /// Ordered class/object fields.
    pub fields: Vec<ClassField>,
}

/// Surface class expression node (`ClassExprId`).
#[derive(Clone, Debug)]
pub enum ClassExpr {
    /// Reference to an existing class `[t1, t2] class_path`.
    Path {
        /// Bracketed type arguments (`['a, 'b] c`).
        args: Vec<TypeExprId>,
        /// Qualified class identifier.
        path: QualIdent<LowerIdent>,
    },
    /// Concrete `object ... end` class structure.
    Structure(ObjectBody),
    /// Class abstraction `fun param -> class_expr`.
    Fun {
        /// Formal value parameter.
        param: FuncParam,
        /// Body class expression.
        body: ClassExprId,
    },
    /// Class constructor partial/full application `class_expr arg1 ... argN`.
    Apply {
        /// Target class expression.
        class_expr: ClassExprId,
        /// Applied value arguments.
        args: Vec<CallArg>,
    },
    /// Class-level local binding `let [rec] ... in class_expr`.
    Let {
        /// Recursion mode.
        rec_flag: RecFlag,
        /// Value bindings.
        bindings: Vec<LetBinding>,
        /// Body class expression.
        body: ClassExprId,
    },
    /// Constrained class expression `(class_expr : class_ty)`.
    Constraint {
        /// Underlying class expression.
        class_expr: ClassExprId,
        /// Expected class type.
        class_ty: ClassTypeId,
    },
    /// Uninterpreted class-expression extension `[%id ...]`.
    Extension {
        /// Dotted extension identifier.
        name: AttrName,
        /// Extension payload.
        payload: AttrPayload,
    },
}

/// Specification item inside a `class type ... = object ... end` signature.
#[derive(Clone, Debug)]
pub enum ClassSigField {
    /// Inherited class type `inherit class_type`.
    Inherit(ClassTypeId),
    /// Instance variable specification `val [mutable] [virtual] name : ty`.
    Val {
        /// Mutability modifier.
        mutable_flag: MutableFlag,
        /// Virtuality modifier.
        virtual_flag: VirtualFlag,
        /// Instance variable name.
        name: LowerIdent,
        /// Instance variable type.
        ty: TypeExprId,
    },
    /// Method specification `method [private] [virtual] name : ty`.
    Method {
        /// Visibility modifier.
        private_flag: PrivateFlag,
        /// Virtuality modifier.
        virtual_flag: VirtualFlag,
        /// Method name.
        name: LowerIdent,
        /// Method type or polytype scheme.
        ty: TypeExprId,
    },
    /// Type equality `constraint t1 = t2`.
    Constraint(TypeExprId, TypeExprId),
    /// Floating class-signature attribute `[@@@id ...]`.
    FloatingAttr(Attribute),
    /// Uninterpreted class-signature field extension `[%%id ...]`.
    Extension {
        /// Dotted extension identifier.
        name: AttrName,
        /// Extension payload.
        payload: AttrPayload,
    },
    /// Item-attributed class signature field (`method m : int [@@attr]`).
    Attributed {
        /// Underlying class signature field.
        field: Box<Self>,
        /// Attached `[@@...]` item attributes.
        attrs: Vec<Attribute>,
    },
}

/// Surface class-type expression node (`ClassTypeId`).
#[derive(Clone, Debug)]
pub enum ClassType {
    /// Named class-type path `[t1, t2] ct_path`.
    Path {
        /// Bracketed type arguments.
        args: Vec<TypeExprId>,
        /// Class-type path.
        path: QualIdent<LowerIdent>,
    },
    /// Structural `object [('self_ty)] ... end` class signature.
    Signature {
        /// Optional self-type binder inside `object (...)`.
        self_ty: Option<TypeExprId>,
        /// Ordered class signature fields.
        fields: Vec<ClassSigField>,
    },
    /// Parameterized class constructor signature `[lbl:]domain -> codomain`.
    Arrow {
        /// Optional parameter label.
        label: ParamLabel,
        /// Value parameter domain type.
        domain: TypeExprId,
        /// Resulting class type.
        codomain: ClassTypeId,
    },
    /// Uninterpreted class-type extension `[%id ...]`.
    Extension {
        /// Dotted extension identifier.
        name: AttrName,
        /// Extension payload.
        payload: AttrPayload,
    },
}

/// Single `class [virtual] ['a] name params [: class_ty] = body` declaration.
#[derive(Clone, Debug)]
pub struct ClassDecl {
    /// `Concrete` vs `Virtual`.
    pub virtual_flag: VirtualFlag,
    /// Bracketed `[ 'a, 'b ]` class type parameters.
    pub params: Vec<TypeParam>,
    /// Class name.
    pub name: LowerIdent,
    /// Constructor value parameters.
    pub term_params: Vec<FuncParam>,
    /// Optional `: class_type` signature constraint.
    pub sig_ty: Option<ClassTypeId>,
    /// Class implementation expression.
    pub body: ClassExprId,
    /// Attached attributes.
    pub attrs: Vec<Attribute>,
    /// Source span.
    pub span: SourceSpan,
}

/// Single `class type [virtual] ['a] name = body` (or `.mli` `class ... : body`) declaration.
#[derive(Clone, Debug)]
pub struct ClassTypeDecl {
    /// `Concrete` vs `Virtual`.
    pub virtual_flag: VirtualFlag,
    /// Bracketed `[ 'a, 'b ]` type parameters.
    pub params: Vec<TypeParam>,
    /// Class or class-type name.
    pub name: LowerIdent,
    /// Class-type body.
    pub body: ClassTypeId,
    /// Attached attributes.
    pub attrs: Vec<Attribute>,
    /// Source span.
    pub span: SourceSpan,
}

/// Functor formal parameter: applicative `(X : S)` / `(_ : S)` vs generative `()`.
#[derive(Clone, Debug)]
pub enum FunctorParam {
    /// Generative unit parameter `()`.
    Unit,
    /// Applicative module parameter `(Name : Sig)` or `(_ : Sig)`.
    Named {
        /// Bound uppercase module name (`None` for wildcard `_`).
        name: Option<UpperIdent>,
        /// Parameter module signature.
        sig_ty: ModTypeId,
    },
}

/// Signature refinement clause after `with` (`type t = ...`, `type t := ...`, `module M = ...`, `module M := ...`).
#[derive(Clone, Debug)]
pub enum WithConstraint {
    /// Non-destructive type sharing `with type ('a) path = [private] ty`.
    TypeEq {
        /// Type parameters on the constrained type constructor.
        params: Vec<TypeParam>,
        /// Target type path inside the signature.
        path: QualIdent<LowerIdent>,
        /// Optional `private` modifier.
        private_flag: PrivateFlag,
        /// Equated type expression.
        ty: TypeExprId,
    },
    /// Destructive type substitution `with type ('a) path := ty`.
    TypeSubst {
        /// Type parameters on the substituted type constructor.
        params: Vec<TypeParam>,
        /// Target type path removed from the signature.
        path: QualIdent<LowerIdent>,
        /// Substituted type expression.
        ty: TypeExprId,
    },
    /// Non-destructive module sharing `with module M = Path`.
    ModuleEq {
        /// Target submodule path inside the signature.
        path: ModPath,
        /// Equated module path.
        target: ModPath,
    },
    /// Destructive module substitution `with module M := Path`.
    ModuleSubst {
        /// Target submodule path removed from the signature.
        path: ModPath,
        /// Substituted module path.
        target: ModPath,
    },
    /// Variant/record-re-exporting type sharing `with type ('a) path = manifest = [private] kind`.
    TypeRebind {
        /// Type parameters on the constrained type constructor.
        params: Vec<TypeParam>,
        /// Target type path inside the signature.
        path: QualIdent<LowerIdent>,
        /// Equated manifest type expression (`M.t`).
        manifest: TypeExprId,
        /// Optional `private` modifier on the re-exported representation.
        private_flag: PrivateFlag,
        /// Re-exported variant, record, or open type representation.
        kind: TypeDeclKind,
    },
    /// Non-destructive module-type sharing `with module type S = ModType`.
    ModuleTypeEq {
        /// Target module-type path inside the signature.
        path: QualIdent<ModTypeName>,
        /// Equated module signature.
        sig_ty: ModTypeId,
    },
    /// Destructive module-type substitution `with module type S := ModType`.
    ModuleTypeSubst {
        /// Target module-type path removed from the signature.
        path: QualIdent<ModTypeName>,
        /// Substituted module signature.
        sig_ty: ModTypeId,
    },
}

/// Surface module expression node (`ModExprId`).
#[derive(Clone, Debug)]
pub enum ModExpr {
    /// Module path reference (`Raw`, `M.Sub`).
    Path(ModPath),
    /// Concrete `struct ... end` structure.
    Struct(Vec<StructItemId>),
    /// Functor abstraction `functor (X : S) -> body` or `functor () -> body`.
    Functor {
        /// Applicative or generative parameter.
        param: FunctorParam,
        /// Functor body module expression.
        body: ModExprId,
    },
    /// Functor application `F (A)` (`Some(arg)`) or generative `F ()` (`None`).
    Apply {
        /// Functor module expression.
        functor: ModExprId,
        /// Applied module argument (`None` for generative `()`).
        arg: Option<ModExprId>,
    },
    /// Signature-ascribed module `(expr : sig_ty)`.
    Constraint {
        /// Underlying module expression.
        expr: ModExprId,
        /// Target module signature.
        sig_ty: ModTypeId,
    },
    /// First-class module unpacking `(val expr)` or `(val expr : PackageType)`.
    Unpack {
        /// Core-language expression evaluating to a packed module.
        expr: ExprId,
        /// Optional package type annotation.
        sig_ty: Option<PackageType>,
    },
    /// Uninterpreted module-expression extension `[%id ...]`.
    Extension {
        /// Dotted extension identifier.
        name: AttrName,
        /// Extension payload.
        payload: AttrPayload,
    },
}

/// Surface module-type (signature) node (`ModTypeId`).
#[derive(Clone, Debug)]
pub enum ModType {
    /// Named signature reference (`SEED`, `M.S`).
    Path(QualIdent<ModTypeName>),
    /// Explicit `sig ... end` signature block.
    Sig(Vec<SigItemId>),
    /// Functor signature `functor (X : S) -> R` or `S -> R`.
    Functor {
        /// Functor parameter (`Named` or `Unit`).
        param: FunctorParam,
        /// Result module signature.
        result: ModTypeId,
    },
    /// Refined signature `base with ...`.
    With {
        /// Base module signature.
        base: ModTypeId,
        /// Non-empty `with` constraint list.
        constraints: Vec<WithConstraint>,
    },
    /// Recovered principal signature `module type of mod_expr`.
    ModuleTypeOf(ModExprId),
    /// Module-level alias signature `= ModPath` (in `.mli` `module M = N`).
    Alias(ModPath),
    /// Uninterpreted module-type extension `[%id ...]`.
    Extension {
        /// Dotted extension identifier.
        name: AttrName,
        /// Extension payload.
        payload: AttrPayload,
    },
}

/// Non-recursive module binding `module Name (P1) ... [: Sig] = Expr`.
#[derive(Clone, Debug)]
pub struct ModuleBinding {
    /// Bound uppercase module name (`None` for `module _ = ...`).
    pub name: Option<UpperIdent>,
    /// Shorthand functor parameters before `:` / `=`.
    pub params: Vec<FunctorParam>,
    /// Optional result signature ascription.
    pub sig_ty: Option<ModTypeId>,
    /// Module implementation expression.
    pub expr: ModExprId,
    /// Attached attributes.
    pub attrs: Vec<Attribute>,
    /// Source span.
    pub span: SourceSpan,
}

/// Mutually recursive module binding `Name : Sig = Expr` inside `module rec`.
#[derive(Clone, Debug)]
pub struct RecModuleBinding {
    /// Bound uppercase module name.
    pub name: UpperIdent,
    /// Mandatory explicit module signature.
    pub sig_ty: ModTypeId,
    /// Module implementation expression.
    pub expr: ModExprId,
    /// Attached attributes.
    pub attrs: Vec<Attribute>,
    /// Source span.
    pub span: SourceSpan,
}

/// Top-level or `struct ... end` implementation item (`StructItemId`).
#[derive(Clone, Debug)]
pub enum StructItem {
    /// Top-level evaluated expression (`e` or `;; e`).
    Eval(ExprId),
    /// Value binding `let [rec] b1 and b2`.
    Value {
        /// Recursion mode.
        rec_flag: RecFlag,
        /// Non-empty binding list.
        bindings: Vec<LetBinding>,
    },
    /// C FFI `external` declaration.
    External(ExternalDecl),
    /// Algebraic, record, alias, open, or 5.5 external `type` group.
    Type {
        /// `Recursive` (default) vs `NonRecursive` (`type nonrec`).
        rec_flag: RecFlag,
        /// Mutually recursive type declarations.
        decls: Vec<TypeDecl>,
    },
    /// Extensible type addition (`type _ Effect.t += ...`).
    TypeExt(TypeExtension),
    /// Exception declaration (`exception E ...`).
    Exception(ExceptionDecl),
    /// Non-recursive module or functor definition.
    Module(ModuleBinding),
    /// Mutually recursive module group `module rec A : SA = EA and B : SB = EB`.
    RecModule(Vec<RecModuleBinding>),
    /// Module-type definition `module type S [= Sig]`.
    ModuleType {
        /// Module-type name.
        name: ModTypeName,
        /// Optional signature body (`None` for abstract `module type S`).
        sig_ty: Option<ModTypeId>,
    },
    /// Scope opening `open [!] ModExpr`.
    Open {
        /// `Fresh` vs `Override` (`open!`).
        override_flag: OverrideFlag,
        /// Opened module expression.
        expr: ModExprId,
    },
    /// Structure splicing `include ModExpr`.
    Include(ModExprId),
    /// Class definition group `class ... and ...`.
    Class(Vec<ClassDecl>),
    /// Class-type definition group `class type ... and ...`.
    ClassType(Vec<ClassTypeDecl>),
    /// Floating item attribute `[@@@id ...]`.
    FloatingAttr(Attribute),
    /// Item-level extension `[%%id ...]`.
    Extension {
        /// Extension name.
        name: AttrName,
        /// Extension payload.
        payload: AttrPayload,
    },
}

/// Interface `.mli` or `sig ... end` specification item (`SigItemId`).
#[derive(Clone, Debug)]
pub enum SigItem {
    /// Value specification `val name : ty`.
    Value {
        /// Value or operator identifier.
        name: ValueName,
        /// Specified type scheme.
        ty: TypeExprId,
    },
    /// C FFI `external` specification.
    External(ExternalDecl),
    /// Type specification group `type [nonrec] ...`.
    Type {
        /// `Recursive` vs `NonRecursive`.
        rec_flag: RecFlag,
        /// Type declarations.
        decls: Vec<TypeDecl>,
    },
    /// Extensible type specification `type t += ...`.
    TypeExt(TypeExtension),
    /// Exception specification `exception E ...`.
    Exception(ExceptionDecl),
    /// Submodule or functor specification `module M (X : S) : R` (or `module M = Path`).
    Module {
        /// Module name (`None` for `module _ : S`).
        name: Option<UpperIdent>,
        /// Functor parameters.
        params: Vec<FunctorParam>,
        /// Module signature (or `ModType::Alias` for `= Path`).
        sig_ty: ModTypeId,
    },
    /// Recursive module specification `module rec A : SA and B : SB`.
    RecModule(Vec<(UpperIdent, ModTypeId)>),
    /// Module-type specification `module type S [= Sig]`.
    ModuleType {
        /// Module-type identifier.
        name: ModTypeName,
        /// Optional manifest signature.
        sig_ty: Option<ModTypeId>,
    },
    /// Scope opening `open [!] ModPath`.
    Open {
        /// `Fresh` vs `Override` (`open!`).
        override_flag: OverrideFlag,
        /// Opened module path.
        path: ModPath,
    },
    /// Signature splicing `include ModType`.
    Include(ModTypeId),
    /// Class specification group `class [virtual] ['a] c : ct`.
    Class(Vec<ClassTypeDecl>),
    /// Class-type specification group `class type [virtual] ['a] ct = body`.
    ClassType(Vec<ClassTypeDecl>),
    /// Floating signature attribute `[@@@id ...]`.
    FloatingAttr(Attribute),
    /// Signature-level extension `[%%id ...]`.
    Extension {
        /// Extension name.
        name: AttrName,
        /// Extension payload.
        payload: AttrPayload,
    },
}

/// Arena-stored syntax node pairing a strongly typed payload `T` with its [`SourceSpan`] and attributes.
#[derive(Clone, Debug)]
pub struct AstNode<T> {
    /// Underlying AST node variant.
    pub kind: T,
    /// Half-open byte span in the preprocessed source buffer.
    pub span: SourceSpan,
    /// Attached item/type/pattern attributes (`[@...]`, `[@@...]`).
    pub attrs: Vec<Attribute>,
}

/// Trait implemented by all 9 typed arena index handles enabling fallible [`AstArena::get`] and [`AstArena::alloc`].
pub trait ArenaId: Copy {
    /// AST payload type stored in the corresponding [`AstArena`] pool.
    type Node;

    /// Appends `node` to its pool inside `arena` and returns its typed ID handle.
    ///
    /// # Arguments
    /// * `arena` - Mutable [`AstArena`] owning the target pool.
    /// * `node` - [`AstNode`] to store.
    ///
    /// # Returns
    /// Newly minted typed handle `Self`.
    fn alloc_in(arena: &mut AstArena, node: AstNode<Self::Node>) -> Self;

    /// Resolves `id` inside `arena` without panicking or unchecked indexing.
    ///
    /// # Arguments
    /// * `arena` - Shared [`AstArena`] owning the target pool.
    /// * `id` - Typed handle to look up.
    ///
    /// # Returns
    /// Shared reference to the stored [`AstNode`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `id` is out of bounds for `arena`.
    fn get_in(arena: &AstArena, id: Self) -> OlangResult<&AstNode<Self::Node>>;
}

/// Contiguous vector-backed syntax arena owning all AST nodes for a parsed `.ml` or `.mli` unit.
#[derive(Clone, Debug, Default)]
pub struct AstArena {
    /// Expression node pool (`ExprId`).
    exprs: Vec<AstNode<Expr>>,
    /// Pattern node pool (`PatId`).
    pats: Vec<AstNode<Pattern>>,
    /// Type-expression node pool (`TypeExprId`).
    types: Vec<AstNode<TypeExpr>>,
    /// Module-expression node pool (`ModExprId`).
    mod_exprs: Vec<AstNode<ModExpr>>,
    /// Module-type node pool (`ModTypeId`).
    mod_types: Vec<AstNode<ModType>>,
    /// Class-expression node pool (`ClassExprId`).
    class_exprs: Vec<AstNode<ClassExpr>>,
    /// Class-type node pool (`ClassTypeId`).
    class_types: Vec<AstNode<ClassType>>,
    /// Structure-item node pool (`StructItemId`).
    struct_items: Vec<AstNode<StructItem>>,
    /// Signature-item node pool (`SigItemId`).
    sig_items: Vec<AstNode<SigItem>>,
}

impl AstArena {
    /// Creates an empty [`AstArena`].
    ///
    /// # Returns
    /// Fresh [`AstArena`] with zero allocated nodes.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            exprs: Vec::new(),
            pats: Vec::new(),
            types: Vec::new(),
            mod_exprs: Vec::new(),
            mod_types: Vec::new(),
            class_exprs: Vec::new(),
            class_types: Vec::new(),
            struct_items: Vec::new(),
            sig_items: Vec::new(),
        }
    }

    /// Allocates an unattributed node into its typed pool and returns its handle `I`.
    ///
    /// # Arguments
    /// * `kind` - AST node variant.
    /// * `span` - Source byte span.
    ///
    /// # Returns
    /// Typed arena handle `I`.
    pub fn alloc<I: ArenaId>(&mut self, kind: I::Node, span: SourceSpan) -> I {
        I::alloc_in(
            self,
            AstNode {
                kind,
                span,
                attrs: Vec::new(),
            },
        )
    }

    /// Allocates an attributed node into its typed pool and returns its handle `I`.
    ///
    /// # Arguments
    /// * `kind` - AST node variant.
    /// * `span` - Source byte span.
    /// * `attrs` - Attached attributes (`[@...]` / `[@@...]`).
    ///
    /// # Returns
    /// Typed arena handle `I`.
    pub fn alloc_with_attrs<I: ArenaId>(
        &mut self,
        kind: I::Node,
        span: SourceSpan,
        attrs: Vec<Attribute>,
    ) -> I {
        I::alloc_in(self, AstNode { kind, span, attrs })
    }

    /// Retrieves a borrowed [`AstNode`] by its typed handle `id` without panicking.
    ///
    /// # Arguments
    /// * `id` - Typed arena index (`ExprId`, `PatId`, `TypeExprId`, etc.).
    ///
    /// # Returns
    /// Borrowed [`AstNode`] stored at `id`.
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `id` exceeds the pool length.
    pub fn get<I: ArenaId>(&self, id: I) -> OlangResult<&AstNode<I::Node>> {
        I::get_in(self, id)
    }
}

/// Pushes a node onto `pool` and returns its `u32` slot index.
///
/// # Arguments
/// * `pool` - Target arena vector.
/// * `node` - [`AstNode`] to append.
///
/// # Returns
/// 0-based `u32` slot index of the appended element.
fn push_pool<T>(pool: &mut Vec<AstNode<T>>, node: AstNode<T>) -> u32 {
    let raw = u32::try_from(pool.len()).unwrap_or(u32::MAX);
    pool.push(node);
    raw
}

/// Looks up `raw` inside `pool`, returning [`OlangError::InvalidDomainValue`] when out of bounds.
///
/// # Arguments
/// * `pool` - Target arena slice.
/// * `raw` - Raw `u32` slot index.
/// * `type_name` - Name of the typed ID for error reporting.
///
/// # Returns
/// Reference to the [`AstNode`] at `raw`.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] if `raw` is out of range for `pool`.
fn lookup_pool<'a, T>(
    pool: &'a [AstNode<T>],
    raw: u32,
    type_name: &'static str,
) -> OlangResult<&'a AstNode<T>> {
    let idx = usize::try_from(raw).unwrap_or(usize::MAX);
    pool.get(idx).ok_or_else(|| OlangError::InvalidDomainValue {
        type_name,
        rejected_value: raw.to_string(),
        constraint: "arena node index out of bounds",
    })
}

impl ArenaId for ExprId {
    type Node = Expr;

    fn alloc_in(arena: &mut AstArena, node: AstNode<Self::Node>) -> Self {
        Self::new(push_pool(&mut arena.exprs, node))
    }

    fn get_in(arena: &AstArena, id: Self) -> OlangResult<&AstNode<Self::Node>> {
        lookup_pool(&arena.exprs, id.raw(), "ExprId")
    }
}

impl ArenaId for PatId {
    type Node = Pattern;

    fn alloc_in(arena: &mut AstArena, node: AstNode<Self::Node>) -> Self {
        Self::new(push_pool(&mut arena.pats, node))
    }

    fn get_in(arena: &AstArena, id: Self) -> OlangResult<&AstNode<Self::Node>> {
        lookup_pool(&arena.pats, id.raw(), "PatId")
    }
}

impl ArenaId for TypeExprId {
    type Node = TypeExpr;

    fn alloc_in(arena: &mut AstArena, node: AstNode<Self::Node>) -> Self {
        Self::new(push_pool(&mut arena.types, node))
    }

    fn get_in(arena: &AstArena, id: Self) -> OlangResult<&AstNode<Self::Node>> {
        lookup_pool(&arena.types, id.raw(), "TypeExprId")
    }
}

impl ArenaId for ModExprId {
    type Node = ModExpr;

    fn alloc_in(arena: &mut AstArena, node: AstNode<Self::Node>) -> Self {
        Self::new(push_pool(&mut arena.mod_exprs, node))
    }

    fn get_in(arena: &AstArena, id: Self) -> OlangResult<&AstNode<Self::Node>> {
        lookup_pool(&arena.mod_exprs, id.raw(), "ModExprId")
    }
}

impl ArenaId for ModTypeId {
    type Node = ModType;

    fn alloc_in(arena: &mut AstArena, node: AstNode<Self::Node>) -> Self {
        Self::new(push_pool(&mut arena.mod_types, node))
    }

    fn get_in(arena: &AstArena, id: Self) -> OlangResult<&AstNode<Self::Node>> {
        lookup_pool(&arena.mod_types, id.raw(), "ModTypeId")
    }
}

impl ArenaId for ClassExprId {
    type Node = ClassExpr;

    fn alloc_in(arena: &mut AstArena, node: AstNode<Self::Node>) -> Self {
        Self::new(push_pool(&mut arena.class_exprs, node))
    }

    fn get_in(arena: &AstArena, id: Self) -> OlangResult<&AstNode<Self::Node>> {
        lookup_pool(&arena.class_exprs, id.raw(), "ClassExprId")
    }
}

impl ArenaId for ClassTypeId {
    type Node = ClassType;

    fn alloc_in(arena: &mut AstArena, node: AstNode<Self::Node>) -> Self {
        Self::new(push_pool(&mut arena.class_types, node))
    }

    fn get_in(arena: &AstArena, id: Self) -> OlangResult<&AstNode<Self::Node>> {
        lookup_pool(&arena.class_types, id.raw(), "ClassTypeId")
    }
}

impl ArenaId for StructItemId {
    type Node = StructItem;

    fn alloc_in(arena: &mut AstArena, node: AstNode<Self::Node>) -> Self {
        Self::new(push_pool(&mut arena.struct_items, node))
    }

    fn get_in(arena: &AstArena, id: Self) -> OlangResult<&AstNode<Self::Node>> {
        lookup_pool(&arena.struct_items, id.raw(), "StructItemId")
    }
}

impl ArenaId for SigItemId {
    type Node = SigItem;

    fn alloc_in(arena: &mut AstArena, node: AstNode<Self::Node>) -> Self {
        Self::new(push_pool(&mut arena.sig_items, node))
    }

    fn get_in(arena: &AstArena, id: Self) -> OlangResult<&AstNode<Self::Node>> {
        lookup_pool(&arena.sig_items, id.raw(), "SigItemId")
    }
}

/// Parsed `.ml` implementation compilation unit owning its [`AstArena`] and top-level [`StructItemId`] list.
#[derive(Clone, Debug)]
pub struct ImplementationUnit {
    /// Arena storing all AST nodes in this `.ml` unit.
    pub arena: AstArena,
    /// Ordered top-level structure items.
    pub items: Vec<StructItemId>,
}

/// Parsed `.mli` interface compilation unit owning its [`AstArena`] and top-level [`SigItemId`] list.
#[derive(Clone, Debug)]
pub struct InterfaceUnit {
    /// Arena storing all AST nodes in this `.mli` unit.
    pub arena: AstArena,
    /// Ordered top-level signature items.
    pub items: Vec<SigItemId>,
}
