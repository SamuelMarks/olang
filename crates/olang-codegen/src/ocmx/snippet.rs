// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Inlinable `hloml` snippet validation, purity classification, and `OcmxSummary` top-level container APIs.

use super::wire_codec::{
    OcmxCursor, decode_opt_level_tag, encode_call_abi_tag, encode_class_layout,
    encode_function_spec, encode_opt_level_tag, encode_purity_tag, encode_unboxed_worker_sig,
    len_u32, map_domain_to_cmi, write_len_str, write_u32_le,
};
use super::{
    ConstantClosureSummary, InlineableFunctionSummary, MAX_FUNCTOR_INLINEABLE_HLOML_OPS,
    MAX_INLINEABLE_HLOML_OPS, OCMX_MAGIC, OcmxExportSymbol, format_unboxed_call_abi_attr,
    sha256_payload,
};
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OpKind;
use olang_ports::fs::FsPort;
use olang_types::compiler::LlvmCallingConv;
use olang_types::compiler::OptimizationLevel;
use olang_types::compiler::TargetTriple;
use olang_types::compiler::UpperIdent;
use olang_types::paths::NonEmptyText;
use std::collections::BTreeSet;
use std::path::Path;

/// Direct-call native ABI convention used by exported `.ocmx` entrypoints.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DirectCallAbi {
    /// Passes `%domain: !llvm.ptr` (`*mut CamlDomainState`) as argument `0` followed by `N` `i64` values under [`LlvmCallingConv::TailCc`].
    #[default]
    PassesDomainStateFirst,
}

impl DirectCallAbi {
    /// Returns the MLIR `llvm`-dialect [`LlvmCallingConv`] used at `@<Unit>__<fn>` definitions and `oml.direct_call` sites.
    ///
    /// # Returns
    /// [`LlvmCallingConv::TailCc`] for [`Self::PassesDomainStateFirst`].
    #[must_use]
    pub const fn llvm_calling_conv(self) -> LlvmCallingConv {
        match self {
            Self::PassesDomainStateFirst => LlvmCallingConv::TailCc,
        }
    }
}

/// Side-effect and algebraic-effect purity classification of an exported `.ocmx` function.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PurityFlag {
    /// Provably free of mutations, exceptions, I/O, and algebraic `Effect.perform` fiber switches.
    PureNoEffects,
    /// May mutate memory, raise exceptions, perform I/O, or suspend fibers.
    #[default]
    MayPerformEffects,
}

/// Cost-bounded (`<= 24` ops, non-recursive) `hloml` function body eligible for cross-module inlining.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InlinableHlomlSnippet {
    /// Verified `hloml` operation count (`1..=MAX_INLINEABLE_HLOML_OPS`).
    pub(super) op_count: u16,
    /// Self-contained `hloml` [`FunctionSpec`] whose intra-unit calls use `hloml.direct_call`.
    pub(super) func_spec: FunctionSpec,
}

impl InlinableHlomlSnippet {
    /// Validates an [`InlinableHlomlSnippet`] from an explicit `op_count` and `func_spec`.
    ///
    /// # Arguments
    /// * `op_count` - Counted `hloml` operations (`1..=24`).
    /// * `func_spec` - Self-contained `hloml` [`FunctionSpec`].
    ///
    /// # Returns
    /// Validated [`InlinableHlomlSnippet`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `op_count == 0`, `op_count > 24`, or `func_spec.blocks.is_empty()`.
    pub fn new(op_count: u16, func_spec: FunctionSpec) -> OlangResult<Self> {
        if op_count == 0 || op_count > MAX_INLINEABLE_HLOML_OPS || func_spec.blocks.is_empty() {
            return Err(OlangError::InvalidDomainValue {
                type_name: "InlinableHlomlSnippet",
                rejected_value: format!("op_count={op_count}, blocks={}", func_spec.blocks.len()),
                constraint: "inlineable hloml snippet must have 1..=24 ops and >= 1 block",
            });
        }
        Ok(Self {
            op_count,
            func_spec,
        })
    }

    /// Attempts to extract a cost-bounded (`<= 24` ops), non-recursive, public-symbol-only
    /// [`InlinableHlomlSnippet`] from `func_spec`.
    ///
    /// Rewrites any intra-unit `OpKind::FuncCall` targeting a `public_syms` function into
    /// `hloml.direct_call` so importing units need no local `func.func` stub declarations.
    ///
    /// # Arguments
    /// * `func_spec` - Candidate optimized `hloml` [`FunctionSpec`].
    /// * `public_syms` - Exported `SymbolVisibility::Public` function symbols in the defining unit.
    ///
    /// # Returns
    /// `Some(InlinableHlomlSnippet)` when eligible for cross-module inlining, else `None`.
    #[must_use]
    pub fn try_from_module_fn(
        func_spec: &FunctionSpec,
        public_syms: &BTreeSet<String>,
    ) -> Option<Self> {
        if func_spec.debug.inline_policy == olang_mlir::builder::FunctionInlinePolicy::Never {
            return None;
        }
        let mut rewritten = func_spec.clone();
        let mut total_ops: u16 = 0;

        for blk in &mut rewritten.blocks {
            for op in &mut blk.ops {
                total_ops = total_ops.saturating_add(1);
                if total_ops > MAX_INLINEABLE_HLOML_OPS
                    || !rewrite_and_validate_snippet_op(&rewritten.sym_name, op, public_syms)
                {
                    return None;
                }
            }
        }
        Self::new(total_ops, rewritten).ok()
    }

    /// Attempts to extract a cost-bounded [`InlinableHlomlSnippet`] supporting multi-block
    /// base-case-guarded tail-recursive functions (`<= 24` ops) and functor body templates (`<= 64` ops).
    ///
    /// # Arguments
    /// * `func_spec` - Candidate optimized `hloml` [`FunctionSpec`].
    /// * `public_syms` - Exported `SymbolVisibility::Public` function symbols in the defining unit.
    ///
    /// # Returns
    /// `Some(InlinableHlomlSnippet)` when eligible for cross-module inlining, else `None`.
    #[must_use]
    pub fn try_from_export_or_functor_fn(
        func_spec: &FunctionSpec,
        public_syms: &BTreeSet<String>,
    ) -> Option<Self> {
        use olang_mlir::builder::{FunctionInlinePolicy, HlomlType};
        if func_spec.debug.inline_policy == FunctionInlinePolicy::Never {
            return None;
        }
        if let Some(non_rec) = Self::try_from_module_fn(func_spec, public_syms) {
            return Some(non_rec);
        }
        let is_functor_template = func_spec.arg_types == [MlirType::Hloml(HlomlType::Module)]
            && func_spec.ret_types == [MlirType::Hloml(HlomlType::Module)];
        let allow_guarded_self_rec =
            func_spec.blocks.len() >= 2 && public_syms.contains(func_spec.sym_name.as_str());
        if !is_functor_template && !allow_guarded_self_rec {
            return None;
        }
        let cap = if is_functor_template {
            MAX_FUNCTOR_INLINEABLE_HLOML_OPS
        } else {
            MAX_INLINEABLE_HLOML_OPS
        };
        let mut rewritten = func_spec.clone();
        let mut total_ops: u16 = 0;
        for blk in &mut rewritten.blocks {
            for op in &mut blk.ops {
                total_ops = total_ops.saturating_add(1);
                if total_ops > cap
                    || !rewrite_and_validate_snippet_op_ext(
                        &rewritten.sym_name,
                        op,
                        public_syms,
                        allow_guarded_self_rec,
                    )
                {
                    return None;
                }
            }
        }
        if total_ops == 0 {
            return None;
        }
        Some(Self {
            op_count: total_ops,
            func_spec: rewritten,
        })
    }

    /// Returns the verified `hloml` operation count (`1..=24` for functions, `1..=64` for functor templates).
    ///
    /// # Returns
    /// Operation count.
    #[must_use]
    pub const fn op_count(&self) -> u16 {
        self.op_count
    }

    /// Borrows the underlying self-contained `hloml` [`FunctionSpec`].
    ///
    /// # Returns
    /// Reference to [`FunctionSpec`].
    #[must_use]
    pub const fn func_spec(&self) -> &FunctionSpec {
        &self.func_spec
    }
}

/// Validates that `op` inside a candidate snippet is non-recursive and references no private symbols,
/// rewriting public `OpKind::FuncCall`s into `hloml.direct_call`.
///
/// # Arguments
/// * `self_sym` - Enclosing function symbol name.
/// * `op` - Mutable [`OpKind`] to inspect and normalize.
/// * `public_syms` - Public symbols exported by the defining compilation unit.
///
/// # Returns
/// `true` iff `op` is safe to inline across compilation units.
pub(super) fn rewrite_and_validate_snippet_op(
    self_sym: &str,
    op: &mut OpKind,
    public_syms: &BTreeSet<String>,
) -> bool {
    rewrite_and_validate_snippet_op_ext(self_sym, op, public_syms, false)
}

/// Validates and normalizes `op` inside a candidate snippet, optionally rewriting guarded self-recursive
/// calls into `hloml.direct_call { callee = @self_sym }`.
///
/// # Arguments
/// * `self_sym` - Enclosing function symbol name.
/// * `op` - Mutable [`OpKind`] to inspect and normalize.
/// * `public_syms` - Public symbols exported by the defining compilation unit.
/// * `allow_self_direct` - Whether guarded self-recursion (`callee == self_sym`) is permitted.
///
/// # Returns
/// `true` iff `op` is safe to inline across compilation units.
pub(super) fn rewrite_and_validate_snippet_op_ext(
    self_sym: &str,
    op: &mut OpKind,
    public_syms: &BTreeSet<String>,
    allow_self_direct: bool,
) -> bool {
    match op {
        OpKind::FuncCall {
            callee,
            args,
            results,
        } => {
            if (!allow_self_direct && callee == self_sym) || !public_syms.contains(callee.as_str())
            {
                return false;
            }
            let Some(&res) = results.first() else {
                return false;
            };
            let sym = callee.clone();
            let operands = args.clone();
            let mut attrs = vec![(String::from("callee"), MlirAttr::SymRef(sym.clone()))];
            if sym.ends_with("$unboxed") {
                attrs.push((
                    String::from("unboxed_abi"),
                    MlirAttr::Str(format_unboxed_call_abi_attr(&operands, res.ty)),
                ));
            }
            *op = OpKind::Generic {
                op_name: String::from("hloml.direct_call"),
                operands,
                results: vec![res],
                attrs,
            };
            true
        }
        OpKind::Generic { op_name, attrs, .. } => {
            if op_name == "hloml.make_rec_closures" {
                return false;
            }
            let is_direct_call = op_name == "hloml.direct_call";
            for (_, attr) in attrs {
                if let MlirAttr::SymRef(target) = attr
                    && ((!allow_self_direct && target == self_sym)
                        || (!is_direct_call && !public_syms.contains(target.as_str())))
                {
                    return false;
                }
            }
            true
        }
        OpKind::CfBr { .. }
        | OpKind::CfCondBr { .. }
        | OpKind::CfSwitch { .. }
        | OpKind::FuncReturn { .. } => true,
    }
}

/// Classifies whether an optimized `hloml` [`FunctionSpec`] is provably [`PurityFlag::PureNoEffects`].
///
/// # Arguments
/// * `func_spec` - Inspected `hloml` [`FunctionSpec`].
///
/// # Returns
/// [`PurityFlag::PureNoEffects`] when free of mutations, raises, effects, and impure calls.
#[must_use]
pub fn classify_hloml_fn_purity(func_spec: &FunctionSpec) -> PurityFlag {
    if func_spec.blocks.is_empty() {
        return PurityFlag::MayPerformEffects;
    }
    for blk in &func_spec.blocks {
        for op in &blk.ops {
            match op {
                OpKind::FuncCall { .. } => return PurityFlag::MayPerformEffects,
                OpKind::Generic { op_name, .. } => {
                    if !matches!(
                        op_name.as_str(),
                        "arith.constant"
                            | "hloml.const_unit"
                            | "hloml.const_bool"
                            | "hloml.const_char"
                            | "hloml.const_int"
                            | "hloml.const_float"
                            | "hloml.const_string"
                            | "hloml.int_neg"
                            | "hloml.int_add"
                            | "hloml.int_sub"
                            | "hloml.int_mul"
                            | "hloml.int_and"
                            | "hloml.int_or"
                            | "hloml.int_xor"
                            | "hloml.int_shl"
                            | "hloml.int_lshr"
                            | "hloml.int_ashr"
                            | "hloml.float_neg"
                            | "hloml.float_add"
                            | "hloml.float_sub"
                            | "hloml.float_mul"
                            | "hloml.float_div"
                            | "hloml.box_int32"
                            | "hloml.box_int64"
                            | "hloml.box_nativeint"
                            | "hloml.cmp"
                            | "hloml.construct_tuple"
                            | "hloml.construct_adt"
                            | "hloml.construct_record"
                            | "hloml.project_field"
                            | "hloml.read_tag"
                            | "hloml.read_exn_tag"
                            | "hloml.poly_var_make"
                            | "hloml.poly_var_hash"
                            | "hloml.make_closure"
                            | "hloml.pack_module"
                            | "hloml.unpack_module"
                            | "hloml.array_len"
                            | "hloml.box_val"
                            | "hloml.unbox_val"
                            | "hloml.switch_int"
                    ) {
                        return PurityFlag::MayPerformEffects;
                    }
                }
                OpKind::CfBr { .. }
                | OpKind::CfCondBr { .. }
                | OpKind::CfSwitch { .. }
                | OpKind::FuncReturn { .. } => {}
            }
        }
    }
    PurityFlag::PureNoEffects
}

/// Complete `.ocmx` cross-module native optimization summary for one OCaml compilation unit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OcmxSummary {
    /// Capitalized OCaml compilation unit name (e.g. `"Counter"`).
    pub unit_name: UpperIdent,
    /// Target triple for which the native object and summary were compiled.
    pub target_triple: TargetTriple,
    /// Optimization level used when compiling the unit.
    pub opt_level: OptimizationLevel,
    /// Exported value arity, ABI, purity, and optional `hloml` snippet table.
    pub exported_symbols: Vec<OcmxExportSymbol>,
    /// Statically allocated constant closures exported by the unit.
    pub constant_closures: Vec<ConstantClosureSummary>,
    /// Small inlineable functions eligible for cross-module inlining.
    pub inlineable_functions: Vec<InlineableFunctionSummary>,
}

impl OcmxSummary {
    /// Constructs an [`OcmxSummary`] from `exported_symbols`, automatically deriving
    /// [`ConstantClosureSummary`] descriptors and [`InlineableFunctionSummary`] entries.
    ///
    /// # Arguments
    /// * `unit_name` - Capitalized OCaml compilation unit name.
    /// * `target_triple` - Target triple.
    /// * `opt_level` - Active [`OptimizationLevel`].
    /// * `exported_symbols` - Exported symbol descriptors.
    ///
    /// # Returns
    /// Complete [`OcmxSummary`] with populated `constant_closures` and `inlineable_functions`.
    #[must_use]
    pub fn from_exports(
        unit_name: UpperIdent,
        target_triple: TargetTriple,
        opt_level: OptimizationLevel,
        exported_symbols: Vec<OcmxExportSymbol>,
    ) -> Self {
        let mut constant_closures = Vec::new();
        let mut inlineable_functions = Vec::new();
        for sym in &exported_symbols {
            let entry_str = sym.direct_entry_symbol.as_str();
            let fb_clos = sym.ocaml_name.clone();
            let clos_sym =
                NonEmptyText::new(format!("__olang_sclos_{entry_str}")).unwrap_or(fb_clos);
            let fb_code = sym.ocaml_name.clone();
            let code_sym = NonEmptyText::new(entry_str).unwrap_or(fb_code);
            constant_closures.push(ConstantClosureSummary {
                closure_symbol: clos_sym,
                code_pointer_symbol: code_sym.clone(),
                arity: sym.arity,
                captured_immediates: Vec::new(),
            });
            if let Some(snip) = &sym.inline_snippet {
                let fb_ir = sym.ocaml_name.clone();
                let ir_body = NonEmptyText::new(format!(
                    "hloml.func @{} ({} blocks, {} ops)",
                    snip.func_spec().sym_name,
                    snip.func_spec().blocks.len(),
                    snip.op_count()
                ))
                .unwrap_or(fb_ir);
                inlineable_functions.push(InlineableFunctionSummary {
                    direct_entry_symbol: code_sym,
                    arity: sym.arity,
                    instruction_cost: u32::from(snip.op_count()),
                    ir_body,
                });
            }
        }
        Self {
            unit_name,
            target_triple,
            opt_level,
            exported_symbols,
            constant_closures,
            inlineable_functions,
        }
    }

    /// Serializes only the inner `.ocmx` payload bytes (excluding `OCMX_MAGIC` and SHA-256 header).
    ///
    /// # Returns
    /// Deterministic little-endian payload byte vector.
    #[must_use]
    pub fn encode_payload_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        write_len_str(&mut buf, self.unit_name.as_str());
        write_len_str(&mut buf, self.target_triple.as_str());
        buf.push(encode_opt_level_tag(self.opt_level));

        write_u32_le(&mut buf, len_u32(self.exported_symbols.len()));
        for sym in &self.exported_symbols {
            write_len_str(&mut buf, sym.ocaml_name.as_str());
            buf.extend_from_slice(&sym.arity.get().to_le_bytes());
            write_len_str(&mut buf, sym.direct_entry_symbol.as_str());
            buf.push(encode_call_abi_tag(sym.call_abi));
            buf.push(encode_purity_tag(sym.purity));
            let mut extras_mask = 0_u8;
            if sym.inline_snippet.is_some() {
                extras_mask |= 1_u8;
            }
            if sym.unboxed_worker.is_some() {
                extras_mask |= 2_u8;
            }
            if sym.class_layout.is_some() {
                extras_mask |= 4_u8;
            }
            buf.push(extras_mask);
            if let Some(snippet) = &sym.inline_snippet {
                buf.extend_from_slice(&snippet.op_count.to_le_bytes());
                encode_function_spec(&mut buf, &snippet.func_spec);
            }
            if let Some(uw) = &sym.unboxed_worker {
                encode_unboxed_worker_sig(&mut buf, uw);
            }
            if let Some(cls) = &sym.class_layout {
                encode_class_layout(&mut buf, cls);
            }
        }

        write_u32_le(&mut buf, len_u32(self.constant_closures.len()));
        for clos in &self.constant_closures {
            write_len_str(&mut buf, clos.closure_symbol.as_str());
            write_len_str(&mut buf, clos.code_pointer_symbol.as_str());
            buf.extend_from_slice(&clos.arity.get().to_le_bytes());
            write_u32_le(&mut buf, len_u32(clos.captured_immediates.len()));
            for &imm in &clos.captured_immediates {
                buf.extend_from_slice(&imm.to_le_bytes());
            }
        }

        write_u32_le(&mut buf, len_u32(self.inlineable_functions.len()));
        for func in &self.inlineable_functions {
            write_len_str(&mut buf, func.direct_entry_symbol.as_str());
            buf.extend_from_slice(&func.arity.get().to_le_bytes());
            write_u32_le(&mut buf, func.instruction_cost);
            write_len_str(&mut buf, func.ir_body.as_str());
        }

        buf
    }

    /// Wraps `payload` in the `[OCMX_MAGIC (9B) | sha256 (32B) | payload]` binary envelope.
    ///
    /// # Arguments
    /// * `payload` - Raw inner `.ocmx` payload bytes.
    ///
    /// # Returns
    /// Complete `.ocmx` envelope bytes.
    #[must_use]
    pub fn wrap_payload_with_header(payload: &[u8]) -> Vec<u8> {
        let digest = sha256_payload(payload);
        let mut out = Vec::with_capacity(
            OCMX_MAGIC
                .len()
                .saturating_add(32)
                .saturating_add(payload.len()),
        );
        out.extend_from_slice(OCMX_MAGIC);
        out.extend_from_slice(digest.as_bytes());
        out.extend_from_slice(payload);
        out
    }

    /// Encodes this [`OcmxSummary`] into deterministic `.ocmx` v1 binary bytes.
    ///
    /// # Returns
    /// Deterministic `.ocmx` envelope byte vector.
    #[must_use]
    pub fn encode_bytes(&self) -> Vec<u8> {
        let payload = self.encode_payload_bytes();
        Self::wrap_payload_with_header(&payload)
    }

    /// Decodes and SHA-256-verifies `.ocmx` binary bytes back into an [`OcmxSummary`].
    ///
    /// # Arguments
    /// * `path` - `.ocmx` artifact path for error reporting.
    /// * `bytes` - Raw `.ocmx` file byte slice.
    ///
    /// # Returns
    /// Validated [`OcmxSummary`].
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on bad magic, truncated input, SHA-256 mismatch,
    /// invalid UTF-8, domain validation failure, or trailing unparsed bytes.
    pub fn decode_bytes(path: &Path, bytes: &[u8]) -> OlangResult<Self> {
        let Some(magic) = bytes.get(..9) else {
            return Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from("truncated .ocmx header (< 9 bytes)"),
            });
        };
        if magic != OCMX_MAGIC {
            return Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from("invalid .ocmx magic header"),
            });
        }
        let Some(expected_sha) = bytes.get(9..41) else {
            return Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from("truncated .ocmx SHA-256 digest"),
            });
        };
        let payload = bytes.get(41..).unwrap_or(&[]);
        let actual_sha = sha256_payload(payload);
        if actual_sha.as_bytes().as_slice() != expected_sha {
            return Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: String::from(".ocmx SHA-256 integrity checksum mismatch"),
            });
        }

        let mut cursor = OcmxCursor {
            path,
            buf: payload,
            pos: 0,
        };

        let unit_raw = cursor.read_str()?;
        let unit_name = UpperIdent::new(unit_raw).map_err(|err| map_domain_to_cmi(path, &err))?;

        let triple_raw = cursor.read_str()?;
        let target_triple =
            TargetTriple::new(triple_raw).map_err(|err| map_domain_to_cmi(path, &err))?;

        let opt_tag = cursor.read_u8()?;
        let opt_level = decode_opt_level_tag(path, opt_tag)?;

        let exported_symbols = cursor.read_exported_symbols()?;
        let constant_closures = cursor.read_constant_closures()?;
        let inlineable_functions = cursor.read_inlineable_functions()?;

        if cursor.pos != payload.len() {
            return Err(OlangError::CmiSerialization {
                path: path.to_path_buf(),
                reason: format!(
                    "trailing {} unparsed bytes in .ocmx payload",
                    payload.len().saturating_sub(cursor.pos)
                ),
            });
        }

        Ok(Self {
            unit_name,
            target_triple,
            opt_level,
            exported_symbols,
            constant_closures,
            inlineable_functions,
        })
    }

    /// Verifies that `decoded` is structurally identical to `self`.
    ///
    /// # Arguments
    /// * `decoded` - Decoded [`OcmxSummary`] candidate to compare against `self`.
    /// * `artifact` - `.ocmx` filename or label for error reporting.
    ///
    /// # Errors
    /// Returns [`OlangError::LlvmCodegen`] if `decoded != *self`.
    pub fn verify_roundtrip_equality(&self, decoded: &Self, artifact: &str) -> OlangResult<()> {
        if self == decoded {
            Ok(())
        } else {
            Err(OlangError::LlvmCodegen {
                target_triple: self.target_triple.as_str().to_owned(),
                artifact: artifact.to_owned(),
                reason: String::from(".ocmx roundtrip structural verification mismatch"),
            })
        }
    }

    /// Decodes `encoded_bytes` and verifies lossless structural equality against `self`.
    ///
    /// # Arguments
    /// * `path` - Logical `.ocmx` artifact path for diagnostic reporting.
    /// * `encoded_bytes` - Serialized `.ocmx` envelope bytes to decode and compare.
    ///
    /// # Errors
    /// Returns [`OlangError::CmiSerialization`] on wire corruption or [`OlangError::LlvmCodegen`] on mismatch.
    pub fn verify_encoded_roundtrip(&self, path: &Path, encoded_bytes: &[u8]) -> OlangResult<()> {
        let decoded = Self::decode_bytes(path, encoded_bytes)?;
        let artifact = path.to_string_lossy();
        self.verify_roundtrip_equality(&decoded, &artifact)
    }

    /// Encodes and writes this [`OcmxSummary`] to `path` via `fs`.
    ///
    /// # Arguments
    /// * `fs` - Hexagonal [`FsPort`] filesystem adapter.
    /// * `path` - Destination `.ocmx` file path.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if writing to `path` fails.
    pub fn write_to_fs(&self, fs: &dyn FsPort, path: &Path) -> OlangResult<()> {
        let bytes = self.encode_bytes();
        fs.write_bytes(path, &bytes)
    }

    /// Reads and validates an [`OcmxSummary`] from `path` via `fs`.
    ///
    /// # Arguments
    /// * `fs` - Hexagonal [`FsPort`] filesystem adapter.
    /// * `path` - Source `.ocmx` file path.
    ///
    /// # Returns
    /// Decoded [`OcmxSummary`].
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] or [`OlangError::CmiSerialization`] on read or decode failure.
    pub fn read_from_fs(fs: &dyn FsPort, path: &Path) -> OlangResult<Self> {
        let bytes = fs.read_bytes(path)?;
        Self::decode_bytes(path, &bytes)
    }
}
