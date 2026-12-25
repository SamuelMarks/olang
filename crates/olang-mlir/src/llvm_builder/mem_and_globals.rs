// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Global arrays/bytes, external declarations, function definitions, allocas, GEPs, loads, stores, and pointer casts.

use super::LlvmColdness;
use super::LlvmDialectBuilder;
use super::LlvmFramePointer;
use super::LlvmFuncConfig;
use super::LlvmFuncGcStrategy;
use super::LlvmGepBounds;
use super::LlvmGlobalConfig;
use super::LlvmGlobalMutability;
use super::LlvmLinkage;
use super::LlvmUwTableMode;
use crate::builder::AttrFlag;
use melior::dialect::llvm::r#type as llvm_type;
use melior::ir::Attribute;
use melior::ir::Block;
use melior::ir::Identifier;
use melior::ir::Region;
use melior::ir::Type;
use melior::ir::TypeLike as _;
use melior::ir::Value;
use melior::ir::ValueLike as _;
use melior::ir::attribute::ArrayAttribute;
use melior::ir::attribute::DenseI32ArrayAttribute;
use melior::ir::attribute::FlatSymbolRefAttribute;
use melior::ir::attribute::FloatAttribute;
use melior::ir::attribute::IntegerAttribute;
use melior::ir::attribute::StringAttribute;
use melior::ir::attribute::TypeAttribute;
use melior::ir::operation::OperationBuilder;
use mlir_sys::mlirAttributeGetNull;
use mlir_sys::mlirDenseElementsAttrRawBufferGet;
use mlir_sys::mlirRankedTensorTypeGet;
use olang_error::OlangResult;
use olang_types::GcLeafStatus;
use olang_types::compiler::LlvmCallingConv;

impl<'c> LlvmDialectBuilder<'c> {
    /// Declares an external (bodyless) `llvm.func` symbol in the module.
    ///
    /// # Arguments
    /// * `sym_name` - Unmangled external symbol name (without `@`).
    /// * `param_types` - Ordered parameter [`Type`]s.
    /// * `ret_type` - Return [`Type`], or `None` for `!llvm.void`.
    /// * `gc_leaf` - [`GcLeafStatus`] (`GcLeaf` attaches `passthrough = ["gc-leaf-function"]`).
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::LlvmDialectBuild`] if `llvm.func` construction fails.
    pub fn declare_external_func(
        &self,
        sym_name: &str,
        param_types: &[Type<'c>],
        ret_type: Option<Type<'c>>,
        gc_leaf: GcLeafStatus,
    ) -> OlangResult<()> {
        self.declare_external_func_with_cconv(
            sym_name,
            param_types,
            ret_type,
            gc_leaf,
            LlvmCallingConv::Ccc,
        )
    }

    /// Declares an external (bodyless) `llvm.func` symbol with an explicit [`LlvmCallingConv`].
    ///
    /// # Arguments
    /// * `sym_name` - Unmangled external symbol name (without `@`).
    /// * `param_types` - Ordered parameter [`Type`]s.
    /// * `ret_type` - Return [`Type`], or `None` for `!llvm.void`.
    /// * `gc_leaf` - [`GcLeafStatus`] (`GcLeaf` attaches `passthrough = ["gc-leaf-function"]`).
    /// * `call_conv` - Calling convention (`Ccc`, `TailCc`, `FastCc`, or `Win64Cc`).
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::LlvmDialectBuild`] if `llvm.func` construction fails.
    pub fn declare_external_func_with_cconv(
        &self,
        sym_name: &str,
        param_types: &[Type<'c>],
        ret_type: Option<Type<'c>>,
        gc_leaf: GcLeafStatus,
        call_conv: LlvmCallingConv,
    ) -> OlangResult<()> {
        let cfg = LlvmFuncConfig {
            linkage: LlvmLinkage::External,
            call_conv,
            uwtable: LlvmUwTableMode::None,
            gc_strategy: LlvmFuncGcStrategy::None,
            gc_leaf,
            coldness: LlvmColdness::Default,
            frame_pointer: LlvmFramePointer::None,
        };
        self.define_func(sym_name, param_types, ret_type, cfg, Region::new())
    }

    /// Declares an external `WebAssembly` imported `llvm.func` attaching `wasm-import-module` and `wasm-import-name`.
    ///
    /// # Arguments
    /// * `sym_name` - Local `llvm.func` symbol name (without `@`).
    /// * `param_types` - Ordered parameter [`Type`]s.
    /// * `ret_type` - Return [`Type`], or `None` for `!llvm.void`.
    /// * `import_module` - `WebAssembly` import module namespace (e.g. `"env"`).
    /// * `import_name` - `WebAssembly` import field name (e.g. `"host_fn"`).
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::LlvmDialectBuild`] if `llvm.func` construction fails.
    pub fn declare_external_wasm_import(
        &self,
        sym_name: &str,
        param_types: &[Type<'c>],
        ret_type: Option<Type<'c>>,
        import_module: &str,
        import_name: &str,
    ) -> OlangResult<()> {
        let pairs = [
            ("wasm-import-module", import_module),
            ("wasm-import-name", import_name),
        ];
        self.define_func_with_passthrough(
            sym_name,
            param_types,
            ret_type,
            LlvmFuncConfig::default(),
            &pairs,
            Region::new(),
        )
    }

    /// Defines (or declares when `region` is empty) an `llvm.func` with linkage, GC, cold, and frame-pointer attributes.
    ///
    /// # Arguments
    /// * `sym_name` - Function symbol name (without `@`).
    /// * `param_types` - Ordered parameter [`Type`]s.
    /// * `ret_type` - Return [`Type`], or `None` for `!llvm.void`.
    /// * `config` - [`LlvmFuncConfig`] controlling linkage, `garbageCollector`, `"gc-leaf-function"`, `cold`, and `"frame-pointer"`.
    /// * `region` - Populated CFG body [`Region`] (or empty [`Region`] for external declarations).
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::LlvmDialectBuild`] if `llvm.func` construction fails.
    pub fn define_func(
        &self,
        sym_name: &str,
        param_types: &[Type<'c>],
        ret_type: Option<Type<'c>>,
        config: LlvmFuncConfig,
        region: Region<'c>,
    ) -> OlangResult<()> {
        self.define_func_with_passthrough(sym_name, param_types, ret_type, config, &[], region)
    }

    /// Defines (or declares when `region` is empty) an `llvm.func` with extra `[key, value]` passthrough pairs.
    ///
    /// # Arguments
    /// * `sym_name` - Function symbol name (without `@`).
    /// * `param_types` - Ordered parameter [`Type`]s.
    /// * `ret_type` - Return [`Type`], or `None` for `!llvm.void`.
    /// * `config` - [`LlvmFuncConfig`] controlling linkage, calling convention, `uwtable`, and GC attributes.
    /// * `extra_passthrough_pairs` - Additional `[key, value]` string pairs (e.g. `("wasm-export-name", "run")`).
    /// * `region` - Populated CFG body [`Region`] (or empty [`Region`] for external declarations).
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::LlvmDialectBuild`] if `llvm.func` construction fails.
    pub fn define_func_with_passthrough(
        &self,
        sym_name: &str,
        param_types: &[Type<'c>],
        ret_type: Option<Type<'c>>,
        config: LlvmFuncConfig,
        extra_passthrough_pairs: &[(&str, &str)],
        region: Region<'c>,
    ) -> OlangResult<()> {
        let ret = ret_type.unwrap_or(self.ty_void);
        let fn_ty = llvm_type::function(ret, param_types, false);
        let unnamed_code = match config.linkage {
            LlvmLinkage::WeakOdr => 2_i64,
            LlvmLinkage::External | LlvmLinkage::Internal | LlvmLinkage::Private => 0_i64,
        };
        let unnamed_i64: Attribute<'c> = IntegerAttribute::new(self.ty_i64, unnamed_code).into();
        let zero_i64: Attribute<'c> = IntegerAttribute::new(self.ty_i64, 0).into();
        let mut attrs: Vec<(Identifier<'c>, Attribute<'c>)> = vec![
            (
                Identifier::new(self.context, "sym_name"),
                StringAttribute::new(self.context, sym_name).into(),
            ),
            (
                Identifier::new(self.context, "function_type"),
                TypeAttribute::new(fn_ty).into(),
            ),
            (
                Identifier::new(self.context, "linkage"),
                self.linkage_attr(config.linkage),
            ),
            (
                Identifier::new(self.context, "CConv"),
                self.cconv_attr(config.call_conv),
            ),
            (Identifier::new(self.context, "unnamed_addr"), unnamed_i64),
            (Identifier::new(self.context, "visibility_"), zero_i64),
        ];

        match config.uwtable {
            LlvmUwTableMode::None => {}
            LlvmUwTableMode::SyncUwTable => {
                attrs.push((
                    Identifier::new(self.context, "uwtable_kind"),
                    self.attr_uwtable_sync,
                ));
            }
        }

        match config.gc_strategy {
            LlvmFuncGcStrategy::None => {}
            LlvmFuncGcStrategy::StatepointExample => {
                attrs.push((
                    Identifier::new(self.context, "garbageCollector"),
                    StringAttribute::new(self.context, "statepoint-example").into(),
                ));
            }
        }

        let passthrough = self.collect_func_passthrough_attrs(config, extra_passthrough_pairs);
        if !passthrough.is_empty() {
            attrs.push((
                Identifier::new(self.context, "passthrough"),
                ArrayAttribute::new(self.context, &passthrough).into(),
            ));
        }

        self.append_module_op(
            "llvm.func",
            OperationBuilder::new("llvm.func", self.loc)
                .add_attributes(&attrs)
                .add_regions([region]),
        )
    }

    /// Collects `passthrough` attributes (`"gc-leaf-function"`, `"cold"`, `"frame-pointer"`, and custom pairs).
    ///
    /// # Arguments
    /// * `config` - [`LlvmFuncConfig`] carrying leaf, coldness, and frame-pointer policies.
    /// * `extra_pairs` - Additional `[key, value]` string pairs.
    ///
    /// # Returns
    /// Ordered `passthrough` [`Attribute`] vector.
    pub(super) fn collect_func_passthrough_attrs(
        &self,
        config: LlvmFuncConfig,
        extra_pairs: &[(&str, &str)],
    ) -> Vec<Attribute<'c>> {
        let mut passthrough: Vec<Attribute<'c>> = Vec::new();
        match config.gc_leaf {
            GcLeafStatus::GcLeaf => {
                passthrough.push(StringAttribute::new(self.context, "gc-leaf-function").into());
            }
            GcLeafStatus::MayTriggerGc => {}
        }
        match config.coldness {
            LlvmColdness::Default => {}
            LlvmColdness::Cold => {
                passthrough.push(StringAttribute::new(self.context, "cold").into());
            }
        }
        match config.frame_pointer {
            LlvmFramePointer::None => {}
            LlvmFramePointer::NonLeaf => {
                let pair = [
                    StringAttribute::new(self.context, "frame-pointer").into(),
                    StringAttribute::new(self.context, "non-leaf").into(),
                ];
                passthrough.push(ArrayAttribute::new(self.context, &pair).into());
            }
            LlvmFramePointer::All => {
                let pair = [
                    StringAttribute::new(self.context, "frame-pointer").into(),
                    StringAttribute::new(self.context, "all").into(),
                ];
                passthrough.push(ArrayAttribute::new(self.context, &pair).into());
            }
        }
        for &(key, val) in extra_pairs {
            let pair = [
                StringAttribute::new(self.context, key).into(),
                StringAttribute::new(self.context, val).into(),
            ];
            passthrough.push(ArrayAttribute::new(self.context, &pair).into());
        }
        passthrough
    }

    /// Emits an `llvm.mlir.global` helper shared by byte and `i64` array global builders.
    ///
    /// # Arguments
    /// * `sym_name` - Global symbol name (without `@`).
    /// * `global_type` - `!llvm.array<N x T>` [`Type`].
    /// * `value_attr` - Dense tensor initializer [`Attribute`].
    /// * `config` - [`LlvmGlobalConfig`] linkage, mutability, and alignment.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::LlvmDialectBuild`] if `llvm.mlir.global` construction fails.
    pub(super) fn emit_dense_global(
        &self,
        sym_name: &str,
        global_type: Type<'c>,
        value_attr: Attribute<'c>,
        config: LlvmGlobalConfig,
    ) -> OlangResult<()> {
        let zero_i32: Attribute<'c> = IntegerAttribute::new(self.ty_i32, 0).into();
        let zero_i64: Attribute<'c> = IntegerAttribute::new(self.ty_i64, 0).into();
        let mut attrs: Vec<(Identifier<'c>, Attribute<'c>)> = vec![
            (
                Identifier::new(self.context, "sym_name"),
                StringAttribute::new(self.context, sym_name).into(),
            ),
            (
                Identifier::new(self.context, "global_type"),
                TypeAttribute::new(global_type).into(),
            ),
            (
                Identifier::new(self.context, "linkage"),
                self.linkage_attr(config.linkage),
            ),
            (Identifier::new(self.context, "addr_space"), zero_i32),
            (Identifier::new(self.context, "unnamed_addr"), zero_i64),
            (Identifier::new(self.context, "visibility_"), zero_i64),
            (Identifier::new(self.context, "value"), value_attr),
        ];
        match config.mutability {
            LlvmGlobalMutability::Constant => {
                attrs.push((
                    Identifier::new(self.context, "constant"),
                    Attribute::unit(self.context),
                ));
            }
            LlvmGlobalMutability::Mutable => {}
        }
        if config.alignment > 0 {
            let align_i64 = i64::try_from(config.alignment).unwrap_or(i64::MAX);
            attrs.push((
                Identifier::new(self.context, "alignment"),
                IntegerAttribute::new(self.ty_i64, align_i64).into(),
            ));
        }
        self.append_module_op(
            "llvm.mlir.global",
            OperationBuilder::new("llvm.mlir.global", self.loc)
                .add_attributes(&attrs)
                .add_regions([Region::new()]),
        )
    }

    /// Emits a scalar `i64` `llvm.mlir.global` initialized with `init_value`.
    ///
    /// # Arguments
    /// * `sym_name` - Global symbol name (without `@`).
    /// * `init_value` - Initial 64-bit integer scalar value.
    /// * `config` - [`LlvmGlobalConfig`] linkage, mutability, and alignment.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::LlvmDialectBuild`] if `llvm.mlir.global` construction fails.
    pub fn define_global_i64(
        &self,
        sym_name: &str,
        init_value: i64,
        config: LlvmGlobalConfig,
    ) -> OlangResult<()> {
        let val_attr: Attribute<'c> = IntegerAttribute::new(self.ty_i64, init_value).into();
        self.emit_dense_global(sym_name, self.ty_i64, val_attr, config)
    }

    /// Emits an uninitialized external `llvm.mlir.global` symbol declaration.
    ///
    /// # Arguments
    /// * `sym_name` - External global symbol name (without `@`).
    /// * `global_type` - Declared global storage [`Type`] (e.g. `i8` or `i64`).
    /// * `mutability` - [`LlvmGlobalMutability`] (`Constant` or `Mutable`).
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::LlvmDialectBuild`] if `llvm.mlir.global` construction fails.
    pub fn declare_external_global(
        &self,
        sym_name: &str,
        global_type: Type<'c>,
        mutability: LlvmGlobalMutability,
    ) -> OlangResult<()> {
        let zero_i32: Attribute<'c> = IntegerAttribute::new(self.ty_i32, 0).into();
        let zero_i64: Attribute<'c> = IntegerAttribute::new(self.ty_i64, 0).into();
        let mut attrs: Vec<(Identifier<'c>, Attribute<'c>)> = vec![
            (
                Identifier::new(self.context, "sym_name"),
                StringAttribute::new(self.context, sym_name).into(),
            ),
            (
                Identifier::new(self.context, "global_type"),
                TypeAttribute::new(global_type).into(),
            ),
            (
                Identifier::new(self.context, "linkage"),
                self.attr_linkage_external,
            ),
            (Identifier::new(self.context, "addr_space"), zero_i32),
            (Identifier::new(self.context, "unnamed_addr"), zero_i64),
            (Identifier::new(self.context, "visibility_"), zero_i64),
        ];
        match mutability {
            LlvmGlobalMutability::Constant => {
                attrs.push((
                    Identifier::new(self.context, "constant"),
                    Attribute::unit(self.context),
                ));
            }
            LlvmGlobalMutability::Mutable => {}
        }
        self.append_module_op(
            "llvm.mlir.global",
            OperationBuilder::new("llvm.mlir.global", self.loc)
                .add_attributes(&attrs)
                .add_regions([Region::new()]),
        )
    }

    /// Emits an `llvm.mlir.global` initialized with raw `[N x i8]` bytes (`dense<...> : tensor<Nxi8>`).
    ///
    /// # Arguments
    /// * `sym_name` - Global symbol name (without `@`).
    /// * `bytes` - Raw byte slice payload.
    /// * `config` - [`LlvmGlobalConfig`] linkage, mutability, and alignment.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::LlvmDialectBuild`] if `llvm.mlir.global` construction fails.
    pub fn emit_global_bytes(
        &self,
        sym_name: &str,
        bytes: &[u8],
        config: LlvmGlobalConfig,
    ) -> OlangResult<()> {
        let array_count = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
        let tensor_dim = i64::try_from(bytes.len()).unwrap_or(i64::MAX);
        let global_ty = llvm_type::array(self.ty_i8, array_count);
        // SAFETY: `self.ty_i8` belongs to `self.context`, `&tensor_dim` has length 1, and `bytes`
        // points to `bytes.len()` contiguous initialized `u8` bytes.
        let dense_attr = unsafe {
            let tensor_ty = mlirRankedTensorTypeGet(
                1,
                &raw const tensor_dim,
                self.ty_i8.to_raw(),
                mlirAttributeGetNull(),
            );
            Attribute::from_raw(mlirDenseElementsAttrRawBufferGet(
                tensor_ty,
                bytes.len(),
                bytes.as_ptr().cast(),
            ))
        };
        self.emit_dense_global(sym_name, global_ty, dense_attr, config)
    }

    /// Emits an `llvm.mlir.global` initialized with `[N x i64]` words (`dense<...> : tensor<Nxi64>`).
    ///
    /// # Arguments
    /// * `sym_name` - Global symbol name (without `@`).
    /// * `words` - 64-bit word slice payload (e.g. static OCaml block header + immediate fields).
    /// * `config` - [`LlvmGlobalConfig`] linkage, mutability, and alignment.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::LlvmDialectBuild`] if `llvm.mlir.global` construction fails.
    pub fn emit_global_i64_array(
        &self,
        sym_name: &str,
        words: &[i64],
        config: LlvmGlobalConfig,
    ) -> OlangResult<()> {
        let array_count = u32::try_from(words.len()).unwrap_or(u32::MAX);
        let tensor_dim = i64::try_from(words.len()).unwrap_or(i64::MAX);
        let global_ty = llvm_type::array(self.ty_i64, array_count);
        let byte_len = words.len().saturating_mul(size_of::<i64>());
        // SAFETY: `self.ty_i64` belongs to `self.context`, `&tensor_dim` has length 1, and `words`
        // points to `byte_len` contiguous initialized native-endian bytes.
        let dense_attr = unsafe {
            let tensor_ty = mlirRankedTensorTypeGet(
                1,
                &raw const tensor_dim,
                self.ty_i64.to_raw(),
                mlirAttributeGetNull(),
            );
            Attribute::from_raw(mlirDenseElementsAttrRawBufferGet(
                tensor_ty,
                byte_len,
                words.as_ptr().cast(),
            ))
        };
        self.emit_dense_global(sym_name, global_ty, dense_attr, config)
    }

    /// Emits `llvm.mlir.constant` producing an `i1` boolean scalar.
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `flag` - [`AttrFlag`] value (`Disabled` = `0`, `Enabled` = `1`).
    ///
    /// # Returns
    /// `i1` SSA [`Value`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn const_i1<'b>(&self, block: &'b Block<'c>, flag: AttrFlag) -> OlangResult<Value<'c, 'b>> {
        let val_attr: Attribute<'c> = IntegerAttribute::new(self.ty_i1, flag.as_bit_i64()).into();
        self.append_op1(
            block,
            "llvm.mlir.constant",
            OperationBuilder::new("llvm.mlir.constant", self.loc)
                .add_attributes(&[(Identifier::new(self.context, "value"), val_attr)])
                .add_results(&[self.ty_i1]),
        )
    }

    /// Emits `llvm.mlir.constant` producing an `i32` integer scalar.
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `val` - 32-bit signed integer immediate.
    ///
    /// # Returns
    /// `i32` SSA [`Value`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn const_i32<'b>(&self, block: &'b Block<'c>, val: i32) -> OlangResult<Value<'c, 'b>> {
        let val_attr: Attribute<'c> = IntegerAttribute::new(self.ty_i32, i64::from(val)).into();
        self.append_op1(
            block,
            "llvm.mlir.constant",
            OperationBuilder::new("llvm.mlir.constant", self.loc)
                .add_attributes(&[(Identifier::new(self.context, "value"), val_attr)])
                .add_results(&[self.ty_i32]),
        )
    }

    /// Emits `llvm.mlir.constant` producing an `i64` integer scalar.
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `val` - 64-bit signed integer immediate.
    ///
    /// # Returns
    /// `i64` SSA [`Value`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn const_i64<'b>(&self, block: &'b Block<'c>, val: i64) -> OlangResult<Value<'c, 'b>> {
        let val_attr: Attribute<'c> = IntegerAttribute::new(self.ty_i64, val).into();
        self.append_op1(
            block,
            "llvm.mlir.constant",
            OperationBuilder::new("llvm.mlir.constant", self.loc)
                .add_attributes(&[(Identifier::new(self.context, "value"), val_attr)])
                .add_results(&[self.ty_i64]),
        )
    }

    /// Emits `llvm.mlir.constant` producing an IEEE-754 `f64` scalar.
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `val` - `f64` floating-point immediate.
    ///
    /// # Returns
    /// `f64` SSA [`Value`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn const_f64<'b>(&self, block: &'b Block<'c>, val: f64) -> OlangResult<Value<'c, 'b>> {
        let val_attr: Attribute<'c> = FloatAttribute::new(self.context, self.ty_f64, val).into();
        self.append_op1(
            block,
            "llvm.mlir.constant",
            OperationBuilder::new("llvm.mlir.constant", self.loc)
                .add_attributes(&[(Identifier::new(self.context, "value"), val_attr)])
                .add_results(&[self.ty_f64]),
        )
    }

    /// Emits `llvm.mlir.zero` producing a null pointer of `ptr_ty` (`!llvm.ptr` or `!llvm.ptr<1>`).
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `ptr_ty` - Target pointer [`Type`].
    ///
    /// # Returns
    /// Null pointer SSA [`Value`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn null_ptr<'b>(
        &self,
        block: &'b Block<'c>,
        ptr_ty: Type<'c>,
    ) -> OlangResult<Value<'c, 'b>> {
        self.append_op1(
            block,
            "llvm.mlir.zero",
            OperationBuilder::new("llvm.mlir.zero", self.loc).add_results(&[ptr_ty]),
        )
    }

    /// Emits `llvm.mlir.undef` producing an uninitialized SSA value of `val_ty`.
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `val_ty` - Result [`Type`].
    ///
    /// # Returns
    /// `undef` SSA [`Value`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn undef_val<'b>(
        &self,
        block: &'b Block<'c>,
        val_ty: Type<'c>,
    ) -> OlangResult<Value<'c, 'b>> {
        self.append_op1(
            block,
            "llvm.mlir.undef",
            OperationBuilder::new("llvm.mlir.undef", self.loc).add_results(&[val_ty]),
        )
    }

    /// Emits `llvm.mlir.addressof @global_name` producing a pointer of `ptr_ty`.
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `global_name` - Referenced `llvm.mlir.global` symbol name (without `@`).
    /// * `ptr_ty` - Resulting pointer [`Type`] (`!llvm.ptr` or `!llvm.ptr<1>`).
    ///
    /// # Returns
    /// Global address SSA [`Value`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn addressof_global<'b>(
        &self,
        block: &'b Block<'c>,
        global_name: &str,
        ptr_ty: Type<'c>,
    ) -> OlangResult<Value<'c, 'b>> {
        let sym_attr: Attribute<'c> = FlatSymbolRefAttribute::new(self.context, global_name).into();
        self.append_op1(
            block,
            "llvm.mlir.addressof",
            OperationBuilder::new("llvm.mlir.addressof", self.loc)
                .add_attributes(&[(Identifier::new(self.context, "global_name"), sym_attr)])
                .add_results(&[ptr_ty]),
        )
    }

    /// Emits `llvm.alloca %count x elem_ty {alignment = ...}` returning `!llvm.ptr`.
    ///
    /// # Arguments
    /// * `block` - Destination entry [`Block`].
    /// * `elem_ty` - Allocated element [`Type`] (e.g. `i64`).
    /// * `count` - Dynamic or constant integer array length [`Value`].
    /// * `alignment` - Byte alignment (`0` omits explicit alignment attribute; typically `8`).
    ///
    /// # Returns
    /// Stack allocation `!llvm.ptr` SSA [`Value`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn alloca_array<'b>(
        &self,
        block: &'b Block<'c>,
        elem_ty: Type<'c>,
        count: Value<'c, 'b>,
        alignment: u64,
    ) -> OlangResult<Value<'c, 'b>> {
        let mut attrs: Vec<(Identifier<'c>, Attribute<'c>)> = vec![(
            Identifier::new(self.context, "elem_type"),
            TypeAttribute::new(elem_ty).into(),
        )];
        if alignment > 0 {
            let align_i64 = i64::try_from(alignment).unwrap_or(i64::MAX);
            attrs.push((
                Identifier::new(self.context, "alignment"),
                IntegerAttribute::new(self.ty_i64, align_i64).into(),
            ));
        }
        self.append_op1(
            block,
            "llvm.alloca",
            OperationBuilder::new("llvm.alloca", self.loc)
                .add_operands(&[count])
                .add_attributes(&attrs)
                .add_results(&[self.ty_ptr]),
        )
    }

    /// Emits `llvm.getelementptr` over `elem_ty` with dynamic SSA `indices` and `bounds` flags.
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `elem_ty` - Pointee element [`Type`] (`i64` or `f64`).
    /// * `base_ptr` - Base `!llvm.ptr` or `!llvm.ptr<1>` [`Value`].
    /// * `indices` - Dynamic SSA index [`Value`] slice.
    /// * `bounds` - [`LlvmGepBounds`] (`Unchecked` or `InBounds`).
    ///
    /// # Returns
    /// Offset pointer [`Value`] preserving `base_ptr`'s address space.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub(super) fn gep_elem<'b>(
        &self,
        block: &'b Block<'c>,
        elem_ty: Type<'c>,
        base_ptr: Value<'c, 'b>,
        indices: &[Value<'c, 'b>],
        bounds: LlvmGepBounds,
    ) -> OlangResult<Value<'c, 'b>> {
        let mut operands = Vec::with_capacity(indices.len().saturating_add(1));
        operands.push(base_ptr);
        operands.extend_from_slice(indices);
        let raw_dyn = vec![i32::MIN; indices.len()];
        let nowrap_code: i64 = match bounds {
            LlvmGepBounds::Unchecked => 0,
            LlvmGepBounds::InBounds => 3,
        };
        let attrs: [(Identifier<'c>, Attribute<'c>); 3] = [
            (
                Identifier::new(self.context, "elem_type"),
                TypeAttribute::new(elem_ty).into(),
            ),
            (
                Identifier::new(self.context, "noWrapFlags"),
                IntegerAttribute::new(self.ty_i32, nowrap_code).into(),
            ),
            (
                Identifier::new(self.context, "rawConstantIndices"),
                DenseI32ArrayAttribute::new(self.context, &raw_dyn).into(),
            ),
        ];
        self.append_op1(
            block,
            "llvm.getelementptr",
            OperationBuilder::new("llvm.getelementptr", self.loc)
                .add_operands(&operands)
                .add_attributes(&attrs)
                .add_results(&[base_ptr.r#type()]),
        )
    }

    /// Emits `llvm.getelementptr` with `i64` element stride.
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `base_ptr` - Base `!llvm.ptr` or `!llvm.ptr<1>` [`Value`].
    /// * `indices` - Dynamic SSA index [`Value`] slice.
    /// * `bounds` - [`LlvmGepBounds`] (`Unchecked` or `InBounds`).
    ///
    /// # Returns
    /// Offset pointer [`Value`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn gep_i64<'b>(
        &self,
        block: &'b Block<'c>,
        base_ptr: Value<'c, 'b>,
        indices: &[Value<'c, 'b>],
        bounds: LlvmGepBounds,
    ) -> OlangResult<Value<'c, 'b>> {
        self.gep_elem(block, self.ty_i64, base_ptr, indices, bounds)
    }

    /// Emits `llvm.getelementptr` with `f64` element stride for unboxed `Double_array_tag` SIMD access.
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `base_ptr` - Base `!llvm.ptr` or `!llvm.ptr<1>` [`Value`].
    /// * `indices` - Dynamic SSA index [`Value`] slice.
    /// * `bounds` - [`LlvmGepBounds`] (`Unchecked` or `InBounds`).
    ///
    /// # Returns
    /// Offset pointer [`Value`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn gep_f64<'b>(
        &self,
        block: &'b Block<'c>,
        base_ptr: Value<'c, 'b>,
        indices: &[Value<'c, 'b>],
        bounds: LlvmGepBounds,
    ) -> OlangResult<Value<'c, 'b>> {
        self.gep_elem(block, self.ty_f64, base_ptr, indices, bounds)
    }

    /// Emits `llvm.load` loading a value of `result_ty` from `ptr` with optional `alignment`.
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `ptr` - Source `!llvm.ptr` or `!llvm.ptr<1>` [`Value`].
    /// * `result_ty` - Loaded value [`Type`].
    /// * `alignment` - Byte alignment (`0` omits explicit alignment attribute; typically `8`).
    ///
    /// # Returns
    /// Loaded SSA [`Value`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn load_typed<'b>(
        &self,
        block: &'b Block<'c>,
        ptr: Value<'c, 'b>,
        result_ty: Type<'c>,
        alignment: u64,
    ) -> OlangResult<Value<'c, 'b>> {
        let mut attrs: Vec<(Identifier<'c>, Attribute<'c>)> = Vec::new();
        if alignment > 0 {
            let align_i64 = i64::try_from(alignment).unwrap_or(i64::MAX);
            attrs.push((
                Identifier::new(self.context, "alignment"),
                IntegerAttribute::new(self.ty_i64, align_i64).into(),
            ));
        }
        self.append_op1(
            block,
            "llvm.load",
            OperationBuilder::new("llvm.load", self.loc)
                .add_operands(&[ptr])
                .add_attributes(&attrs)
                .add_results(&[result_ty]),
        )
    }

    /// Emits `llvm.store` writing `value` to `ptr` with optional `alignment`.
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `value` - Value [`Value`] to store.
    /// * `ptr` - Destination `!llvm.ptr` or `!llvm.ptr<1>` [`Value`].
    /// * `alignment` - Byte alignment (`0` omits explicit alignment attribute; typically `8`).
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn store_typed<'b>(
        &self,
        block: &'b Block<'c>,
        value: Value<'c, 'b>,
        ptr: Value<'c, 'b>,
        alignment: u64,
    ) -> OlangResult<()> {
        let mut attrs: Vec<(Identifier<'c>, Attribute<'c>)> = Vec::new();
        if alignment > 0 {
            let align_i64 = i64::try_from(alignment).unwrap_or(i64::MAX);
            attrs.push((
                Identifier::new(self.context, "alignment"),
                IntegerAttribute::new(self.ty_i64, align_i64).into(),
            ));
        }
        self.append_op0(
            block,
            "llvm.store",
            OperationBuilder::new("llvm.store", self.loc)
                .add_operands(&[value, ptr])
                .add_attributes(&attrs),
        )
    }

    /// Emits a single-operand unary cast operation (`inttoptr`, `ptrtoint`, `addrspacecast`, `bitcast`, `sext`, `zext`, `trunc`).
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `op_name` - Canonical `llvm.*` cast operation name.
    /// * `src` - Source operand [`Value`].
    /// * `dst_ty` - Target [`Type`].
    ///
    /// # Returns
    /// Cast SSA [`Value`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub(super) fn unary_cast<'b>(
        &self,
        block: &'b Block<'c>,
        op_name: &str,
        src: Value<'c, 'b>,
        dst_ty: Type<'c>,
    ) -> OlangResult<Value<'c, 'b>> {
        self.append_op1(
            block,
            op_name,
            OperationBuilder::new(op_name, self.loc)
                .add_operands(&[src])
                .add_results(&[dst_ty]),
        )
    }

    /// Emits `llvm.inttoptr` converting an integer SSA [`Value`] to `ptr_ty`.
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `src` - Integer [`Value`].
    /// * `ptr_ty` - Target `!llvm.ptr` or `!llvm.ptr<1>` [`Type`].
    ///
    /// # Returns
    /// Pointer SSA [`Value`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn inttoptr<'b>(
        &self,
        block: &'b Block<'c>,
        src: Value<'c, 'b>,
        ptr_ty: Type<'c>,
    ) -> OlangResult<Value<'c, 'b>> {
        self.unary_cast(block, "llvm.inttoptr", src, ptr_ty)
    }

    /// Emits `llvm.ptrtoint` converting a pointer SSA [`Value`] to `int_ty`.
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `src` - Pointer [`Value`].
    /// * `int_ty` - Target integer [`Type`] (typically `i64`).
    ///
    /// # Returns
    /// Integer SSA [`Value`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn ptrtoint<'b>(
        &self,
        block: &'b Block<'c>,
        src: Value<'c, 'b>,
        int_ty: Type<'c>,
    ) -> OlangResult<Value<'c, 'b>> {
        self.unary_cast(block, "llvm.ptrtoint", src, int_ty)
    }

    /// Emits `llvm.addrspacecast` converting between `!llvm.ptr` and `!llvm.ptr<1>`.
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `src` - Source pointer [`Value`].
    /// * `dst_ptr_ty` - Destination address-space pointer [`Type`].
    ///
    /// # Returns
    /// Cast pointer SSA [`Value`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn addrspacecast<'b>(
        &self,
        block: &'b Block<'c>,
        src: Value<'c, 'b>,
        dst_ptr_ty: Type<'c>,
    ) -> OlangResult<Value<'c, 'b>> {
        self.unary_cast(block, "llvm.addrspacecast", src, dst_ptr_ty)
    }

    /// Emits `llvm.bitcast` reinterpreting bits of `src` as `dst_ty`.
    ///
    /// # Arguments
    /// * `block` - Destination [`Block`].
    /// * `src` - Source [`Value`].
    /// * `dst_ty` - Target same-width [`Type`].
    ///
    /// # Returns
    /// Bitcast SSA [`Value`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::LlvmDialectBuild`] if instruction construction fails.
    pub fn bitcast<'b>(
        &self,
        block: &'b Block<'c>,
        src: Value<'c, 'b>,
        dst_ty: Type<'c>,
    ) -> OlangResult<Value<'c, 'b>> {
        self.unary_cast(block, "llvm.bitcast", src, dst_ty)
    }
}
