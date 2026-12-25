// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Class, object, module expression, module type, structure item, and signature item AST nodes.

use super::{
    AttrPayload, Attribute, CallArg, ExceptionDecl, ExternalDecl, FuncParam, LetBinding,
    LetTypeConstraint, ModPath, ModTypeName, MutableFlag, OverrideFlag, PackageType, ParamLabel,
    PrivateFlag, QualIdent, RecFlag, TypeDecl, TypeDeclKind, TypeExtension, TypeParam, ValueName,
    VirtualFlag,
};
use olang_types::compiler::{
    AttrName, ClassExprId, ClassTypeId, ExprId, LowerIdent, ModExprId, ModTypeId, PatId, SigItemId,
    StructItemId, TypeExprId, UpperIdent,
};
use olang_types::span::SourceSpan;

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
