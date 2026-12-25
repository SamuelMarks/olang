// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Strongly typed arena-allocated surface AST for OCaml 5.5.2 `.ml` and `.mli` units.
//!
//! Recursive syntax subtrees live in `AstArena` pools indexed by validated handles
//! (`ExprId`, `PatId`, `TypeExprId`, `ModExprId`, `ModTypeId`, `ClassExprId`, `ClassTypeId`,
//! `StructItemId`, `SigItemId`) with fallible `AstArena::get` lookups.

/// Core type, pattern, expression, and type/exception/external declaration AST nodes.
pub mod expr_pat_ty;
/// Object, class, module, functor, signature, and structure item AST nodes.
pub mod mod_and_class;

pub use expr_pat_ty::*;
pub use mod_and_class::*;

use olang_error::{OlangError, OlangResult};
use olang_types::compiler::{
    AttrName, ClassExprId, ClassTypeId, ExprId, LabelIdent, LowerIdent, ModExprId, ModTypeId,
    OperatorIdent, PatId, SigItemId, StructItemId, TypeExprId, UpperIdent,
};
use olang_types::span::SourceSpan;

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
