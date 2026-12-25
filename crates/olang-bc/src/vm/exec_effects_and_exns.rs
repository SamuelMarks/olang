// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Exception traps, deep and shallow algebraic effect handlers, continuations, `Lazy`, and `Atomic`.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use olang_error::OlangResult;

use crate::{bytecode::bc_err, gc::phys_equal_values};

use super::{
    CallFrame, CapturedContinuation, EffcStyle, HandlerEntry, HeapCell, HeapId, LazyState,
    PostReturnHook, ShallowFiberState, Vm, VmStatus, VmValue,
    pattern_and_builtins::{extract_int, make_builtin, make_nullary_exn, make_unary_exn, vm_err},
};

/// Action performed when resuming a captured one-shot deep continuation.
pub(super) enum ContResumeAction {
    /// Normal `Effect.Deep.continue` delivering a reply value to the suspended fiber.
    Continue(VmValue),
    /// Exceptional `Effect.Deep.discontinue` raising an exception value inside the suspended fiber.
    Discontinue(VmValue),
}

/// Extracted deep or shallow effect-handler metadata from a [`HandlerEntry`].
enum EffectHandlerKind {
    /// Deep delimited effect handler (`Effect.Deep` / `match ... with effect`).
    Deep {
        /// Frame index of the delimited body thunk.
        frame_depth: usize,
        /// Base operand stack depth.
        stack_depth: usize,
        /// Effect handler closure.
        effc: VmValue,
        /// `effc` calling convention.
        style: EffcStyle,
    },
    /// Shallow single-step effect handler (`Effect.Shallow`).
    Shallow {
        /// Frame index of the shallow fiber root.
        frame_depth: usize,
        /// Base operand stack depth.
        stack_depth: usize,
        /// Consumed `(retc, exnc, effc)` handler triple.
        clauses: (VmValue, VmValue, VmValue),
    },
}

impl HandlerEntry {
    /// Extracts [`EffectHandlerKind`] when `self` is a deep or shallow algebraic effect handler.
    ///
    /// # Returns
    /// `Some(EffectHandlerKind)` for [`Self::Effect`] or [`Self::ShallowEffect`], `None` for [`Self::Exception`].
    fn as_effect_handler(&self) -> Option<EffectHandlerKind> {
        match self {
            Self::Effect {
                frame_depth,
                stack_depth,
                effc,
                style,
                ..
            } => Some(EffectHandlerKind::Deep {
                frame_depth: *frame_depth,
                stack_depth: *stack_depth,
                effc: effc.clone(),
                style: *style,
            }),
            Self::ShallowEffect {
                frame_depth,
                stack_depth,
                retc,
                exnc,
                effc,
            } => Some(EffectHandlerKind::Shallow {
                frame_depth: *frame_depth,
                stack_depth: *stack_depth,
                clauses: (retc.clone(), exnc.clone(), effc.clone()),
            }),
            Self::Exception { .. } => None,
        }
    }

    /// Extracts `retc` when `self` matches the requested deep (`want_shallow == false`) or shallow (`true`) handler kind.
    ///
    /// # Arguments
    /// * `want_shallow` - `true` to match [`Self::ShallowEffect`], `false` to match [`Self::Effect`].
    ///
    /// # Returns
    /// `Some(retc)` on match, `None` otherwise.
    fn effect_retc(&self, want_shallow: bool) -> Option<VmValue> {
        match self {
            Self::Effect { retc, .. } if !want_shallow => Some(retc.clone()),
            Self::ShallowEffect { retc, .. } if want_shallow => Some(retc.clone()),
            Self::Exception { .. } | Self::Effect { .. } | Self::ShallowEffect { .. } => None,
        }
    }
}

impl Vm {
    /// Looks up a mutable captured continuation on `self.state.heap`.
    ///
    /// # Arguments
    /// * `id` - Continuation [`HeapId`].
    ///
    /// # Returns
    /// `Some(&mut CapturedContinuation)` when `id` names a [`HeapCell::Continuation`].
    fn heap_continuation_mut(&mut self, id: HeapId) -> Option<&mut CapturedContinuation> {
        match self.get_heap_mut(id)? {
            HeapCell::Continuation(c) => Some(c),
            HeapCell::Record(_)
            | HeapCell::Array(_)
            | HeapCell::Bytes(_)
            | HeapCell::Lazy(_)
            | HeapCell::ShallowContinuation(_)
            | HeapCell::Bigarray(_)
            | HeapCell::WeakArray(_) => None,
        }
    }

    /// Looks up a mutable shallow continuation state on `self.state.heap`.
    ///
    /// # Arguments
    /// * `id` - Shallow continuation [`HeapId`].
    ///
    /// # Returns
    /// `Some(&mut ShallowFiberState)` when `id` names a [`HeapCell::ShallowContinuation`].
    fn heap_shallow_cont_mut(&mut self, id: HeapId) -> Option<&mut ShallowFiberState> {
        match self.get_heap_mut(id)? {
            HeapCell::ShallowContinuation(s) => Some(s),
            HeapCell::Record(_)
            | HeapCell::Array(_)
            | HeapCell::Bytes(_)
            | HeapCell::Lazy(_)
            | HeapCell::Continuation(_)
            | HeapCell::Bigarray(_)
            | HeapCell::WeakArray(_) => None,
        }
    }

    /// Processes [`PostReturnHook`]s attached to a returning [`CallFrame`].
    ///
    /// # Arguments
    /// * `val` - Returned [`VmValue`].
    /// * `hooks` - Ordered hooks attached to the frame.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on call/effect dispatch errors.
    pub(crate) fn process_post_return_hooks(
        &mut self,
        mut val: VmValue,
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        for (idx, hook) in hooks.iter().enumerate() {
            let tail_hooks = || hooks.get(idx.saturating_add(1)..).unwrap_or(&[]).to_vec();
            match hook {
                PostReturnHook::TraceExit(fname) => {
                    let formatted = self.format_value(&val);
                    let _ = writeln!(self.state.trace_log, "{fname} --> {formatted}");
                }
                PostReturnHook::MemoizeLazy(hid) => {
                    let _ = self.get_heap_mut(*hid).map(|cell| {
                        *cell = HeapCell::Lazy(LazyState::Evaluated(val.clone()));
                    });
                }
                PostReturnHook::CompleteEffectBody => {
                    return self.finish_effect_body(false, val, tail_hooks());
                }
                PostReturnHook::CompleteShallowBody => {
                    return self.finish_effect_body(true, val, tail_hooks());
                }
                PostReturnHook::UnwrapEffectResult {
                    eff_val,
                    cont_id,
                    style,
                } => {
                    if let VmValue::Variant {
                        tag,
                        payload: Some(inner),
                    } = &val
                        && tag == "Some"
                    {
                        match style {
                            EffcStyle::Direct2Arg => val = (**inner).clone(),
                            EffcStyle::OptionContFn => {
                                return self.apply_callable_with_hooks(
                                    (**inner).clone(),
                                    vec![VmValue::Continuation(*cont_id)],
                                    tail_hooks(),
                                );
                            }
                        }
                    } else {
                        return self.perform_effect(eff_val.clone(), Some(*cont_id));
                    }
                }
                PostReturnHook::UnwrapShallowEffectResult {
                    eff_val,
                    cont_id,
                    shallow_clauses,
                } => {
                    return self.unwrap_shallow_effect_result(
                        &val,
                        eff_val.clone(),
                        *cont_id,
                        shallow_clauses,
                        tail_hooks(),
                    );
                }
                PostReturnHook::RunObjectInitializers {
                    self_obj,
                    remaining_inits,
                } => {
                    return self.step_object_initializers(
                        self_obj.clone(),
                        remaining_inits,
                        tail_hooks(),
                    );
                }
                PostReturnHook::ApplyRemaining(extra) => {
                    return self.apply_callable_with_hooks(val, extra.clone(), tail_hooks());
                }
            }
        }
        self.deliver_frame_return_value(val);
        Ok(())
    }

    /// Delivers a final return value when all frame hooks have completed, advancing queued root units if any.
    ///
    /// # Arguments
    /// * `val` - Final returned [`VmValue`].
    fn deliver_frame_return_value(&mut self, val: VmValue) {
        if self.state.frames.is_empty() {
            if let Some(done_idx) = self.state.active_root_unit.take() {
                self.publish_completed_unit(done_idx);
            }
            if let Some(next_idx) = self.state.pending_unit_queue.pop() {
                self.state.active_root_unit = Some(next_idx);
                self.state.frames.push(CallFrame {
                    unit_idx: next_idx,
                    func_id: 0,
                    pc: 0,
                    stack_base: 0,
                    locals: Vec::new(),
                    captures: Vec::new(),
                    post_return: Vec::new(),
                });
                self.state.status = VmStatus::Running;
            } else {
                self.state.status = VmStatus::Halted(val);
            }
        } else {
            self.state.stack.push(val);
        }
    }

    /// Completes a deep (`want_shallow == false`) or shallow (`true`) effect body by popping its handler and applying `retc`.
    ///
    /// # Arguments
    /// * `want_shallow` - `true` for [`HandlerEntry::ShallowEffect`], `false` for [`HandlerEntry::Effect`].
    /// * `val` - Normal return value of the delimited body.
    /// * `remaining` - Outer post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if the matching handler entry is missing.
    fn finish_effect_body(
        &mut self,
        want_shallow: bool,
        val: VmValue,
        remaining: Vec<PostReturnHook>,
    ) -> OlangResult<()> {
        let Some((pos, retc)) = self
            .state
            .handlers
            .iter()
            .enumerate()
            .rev()
            .find_map(|(idx, h)| h.effect_retc(want_shallow).map(|r| (idx, r)))
        else {
            return Err(vm_err("missing effect handler entry"));
        };
        let _ = self.state.handlers.remove(pos);
        self.apply_callable_with_hooks(retc, vec![val], remaining)
    }

    /// Processes the `'b option` returned by an `Effect.Shallow` `effc` handler.
    ///
    /// # Arguments
    /// * `effc_res` - Result returned by `effc eff_val`.
    /// * `eff_val` - Performed algebraic effect value.
    /// * `cont_id` - Captured shallow continuation [`HeapId`].
    /// * `shallow_clauses` - `(retc, exnc, effc)` of the shallow handler.
    /// * `remaining` - Outer post-return hooks from `continue_with`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on dispatch or unhandled effect error.
    fn unwrap_shallow_effect_result(
        &mut self,
        effc_res: &VmValue,
        eff_val: VmValue,
        cont_id: HeapId,
        shallow_clauses: &(VmValue, VmValue, VmValue),
        remaining: Vec<PostReturnHook>,
    ) -> OlangResult<()> {
        if let VmValue::Variant {
            tag,
            payload: Some(inner),
        } = effc_res
            && tag == "Some"
        {
            return self.apply_callable_with_hooks(
                (**inner).clone(),
                vec![VmValue::ShallowCont(cont_id)],
                remaining,
            );
        }
        let _ = shallow_clauses;
        self.perform_effect(eff_val, None)
    }

    /// Steps through remaining `initializer` closures of a newly constructed object, then returns `self_obj`.
    ///
    /// # Arguments
    /// * `self_obj` - Constructed [`VmValue::Object`].
    /// * `remaining_inits` - Remaining `fun self -> unit` closures.
    /// * `outer_hooks` - Outer post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if an initializer faults.
    pub(super) fn step_object_initializers(
        &mut self,
        self_obj: VmValue,
        remaining_inits: &[VmValue],
        outer_hooks: Vec<PostReturnHook>,
    ) -> OlangResult<()> {
        if let Some(first_init) = remaining_inits.first().cloned() {
            let rest = remaining_inits.get(1..).unwrap_or(&[]).to_vec();
            let mut hooks = vec![PostReturnHook::RunObjectInitializers {
                self_obj: self_obj.clone(),
                remaining_inits: rest,
            }];
            hooks.extend(outer_hooks);
            self.apply_callable_with_hooks(first_init, vec![self_obj], hooks)
        } else {
            self.process_post_return_hooks(self_obj, &outer_hooks)
        }
    }

    /// Forces a [`VmValue::Lazy`] thunk on top of the stack (memoizing its result via [`PostReturnHook::MemoizeLazy`]).
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid thunk.
    pub(super) fn exec_force_lazy(&mut self) -> OlangResult<()> {
        let val = self.pop_val()?;
        let VmValue::Lazy(hid) = val else {
            self.state.stack.push(val);
            return Ok(());
        };
        let Some(HeapCell::Lazy(lstate)) = self.get_heap(hid).cloned() else {
            return Err(bc_err("olangrun", "invalid Lazy HeapId"));
        };
        match lstate {
            LazyState::Evaluated(v) => {
                self.state.stack.push(v);
                Ok(())
            }
            LazyState::Unevaluated(thunk) => self.apply_callable_with_hooks(
                thunk,
                Vec::new(),
                vec![PostReturnHook::MemoizeLazy(hid)],
            ),
        }
    }

    /// Raises `Invalid_argument msg`.
    ///
    /// # Arguments
    /// * `msg` - Error string.
    ///
    /// # Errors
    /// Propagates VM dispatch errors.
    pub(crate) fn raise_invalid_arg(&mut self, msg: &str) -> OlangResult<()> {
        self.raise_exception(make_unary_exn(
            "Invalid_argument",
            VmValue::String(msg.to_owned()),
        ))
    }

    /// Unwinds frames and stack to the nearest enclosing [`HandlerEntry`].
    ///
    /// # Arguments
    /// * `exn` - Raised exception [`VmValue`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on handler invocation failure.
    pub(crate) fn raise_exception(&mut self, exn: VmValue) -> OlangResult<()> {
        let Some(top_handler) = self.state.handlers.pop() else {
            self.state.frames.clear();
            self.state.stack.clear();
            self.state.status = VmStatus::UncaughtException(exn);
            return Ok(());
        };
        match top_handler {
            HandlerEntry::Exception {
                frame_depth,
                stack_depth,
                handler_pc,
            } => {
                self.state.frames.truncate(frame_depth);
                self.state.stack.truncate(stack_depth);
                self.state.stack.push(exn);
                let _ = self.state.frames.last_mut().map(|f| f.pc = handler_pc);
                Ok(())
            }
            HandlerEntry::Effect {
                frame_depth,
                stack_depth,
                exnc,
                ..
            } => {
                let outer_hooks = extract_outer_hooks_after_marker(
                    self.state.frames.get(frame_depth),
                    &PostReturnHook::CompleteEffectBody,
                );
                self.state.frames.truncate(frame_depth);
                self.state.stack.truncate(stack_depth);
                self.apply_callable_with_hooks(exnc, vec![exn], outer_hooks)
            }
            HandlerEntry::ShallowEffect {
                frame_depth,
                stack_depth,
                exnc,
                ..
            } => {
                let outer_hooks = extract_outer_hooks_after_marker(
                    self.state.frames.get(frame_depth),
                    &PostReturnHook::CompleteShallowBody,
                );
                self.state.frames.truncate(frame_depth);
                self.state.stack.truncate(stack_depth);
                self.apply_callable_with_hooks(exnc, vec![exn], outer_hooks)
            }
        }
    }

    /// Installs a [`HandlerEntry::Effect`] and invokes `body_thunk ()` under [`PostReturnHook::CompleteEffectBody`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on stack underflow or invalid closure.
    pub(super) fn exec_handle_effects(&mut self) -> OlangResult<()> {
        let effc = self.pop_val()?;
        let exnc = self.pop_val()?;
        let retc = self.pop_val()?;
        let body_thunk = self.pop_val()?;
        self.install_and_run_effect_handler(
            body_thunk,
            VmValue::Unit,
            (retc, exnc, effc),
            EffcStyle::Direct2Arg,
            Vec::new(),
        )
    }

    /// Shared helper installing a deep effect handler for `match ... with effect` and `Effect.Deep.match_with`.
    ///
    /// # Arguments
    /// * `body_fn` - Computation function `'a -> 'b`.
    /// * `body_arg` - Input argument `'a`.
    /// * `clauses` - Triple `(retc, exnc, effc)` of handler closures.
    /// * `style` - [`EffcStyle`] convention of `effc`.
    /// * `outer_hooks` - Inherited post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid callable.
    fn install_and_run_effect_handler(
        &mut self,
        body_fn: VmValue,
        body_arg: VmValue,
        clauses: (VmValue, VmValue, VmValue),
        style: EffcStyle,
        outer_hooks: Vec<PostReturnHook>,
    ) -> OlangResult<()> {
        let (retc, exnc, effc) = clauses;
        let frame_depth = self.state.frames.len();
        let stack_depth = self.state.stack.len();
        self.state.handlers.push(HandlerEntry::Effect {
            frame_depth,
            stack_depth,
            retc,
            exnc,
            effc,
            style,
        });
        let mut hooks = vec![PostReturnHook::CompleteEffectBody];
        hooks.extend(outer_hooks);
        self.apply_callable_with_hooks(body_fn, vec![body_arg], hooks)
    }

    /// Performs an algebraic effect `eff_val`, capturing a deep or shallow continuation up to the nearest effect handler.
    ///
    /// # Arguments
    /// * `eff_val` - Performed effect value.
    /// * `existing_cont` - `Some(cont_id)` when forwarding an unhandled deep effect outward, `None` on initial `perform`.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on continuation capture or handler error.
    pub(super) fn perform_effect(
        &mut self,
        eff_val: VmValue,
        existing_cont: Option<HeapId>,
    ) -> OlangResult<()> {
        let Some((h_pos, kind)) = self
            .state
            .handlers
            .iter()
            .enumerate()
            .rev()
            .find_map(|(idx, h)| h.as_effect_handler().map(|k| (idx, k)))
        else {
            return self.raise_exception(make_unary_exn("Unhandled", eff_val));
        };
        let (frame_depth, stack_depth, effc, style) = match kind {
            EffectHandlerKind::Shallow {
                frame_depth,
                stack_depth,
                clauses,
            } => {
                return self.perform_shallow_effect(
                    h_pos,
                    (frame_depth, stack_depth),
                    clauses,
                    eff_val,
                );
            }
            EffectHandlerKind::Deep {
                frame_depth,
                stack_depth,
                effc,
                style,
            } => (frame_depth, stack_depth, effc, style),
        };

        let mut new_handlers: Vec<HandlerEntry> = self.state.handlers.drain(h_pos..).collect();
        let mut new_frames: Vec<CallFrame> = self.state.frames.drain(frame_depth..).collect();
        for f in &mut new_frames {
            f.stack_base = f.stack_base.saturating_sub(stack_depth);
        }
        let mut new_stack: Vec<VmValue> = self.state.stack.drain(stack_depth..).collect();
        rebase_drained_handlers(&mut new_handlers, frame_depth, stack_depth);

        let cont_id = if let Some(cid) = existing_cont {
            let _ = self.heap_continuation_mut(cid).map(|prev| {
                let f_off = new_frames.len();
                let s_off = new_stack.len();
                for mut pf in prev.frames.drain(..) {
                    pf.stack_base = pf.stack_base.saturating_add(s_off);
                    new_frames.push(pf);
                }
                new_stack.append(&mut prev.stack);
                for mut ph in prev.handlers.drain(..) {
                    shift_handler(&mut ph, f_off, s_off);
                    new_handlers.push(ph);
                }
                prev.frames = new_frames;
                prev.stack = new_stack;
                prev.handlers = new_handlers;
            });
            cid
        } else {
            self.alloc_heap(HeapCell::Continuation(CapturedContinuation {
                resumed: false,
                frames: new_frames,
                stack: new_stack,
                handlers: new_handlers,
            }))
        };

        let call_args = match style {
            EffcStyle::Direct2Arg => vec![eff_val.clone(), VmValue::Continuation(cont_id)],
            EffcStyle::OptionContFn => vec![eff_val.clone()],
        };
        self.apply_callable_with_hooks(
            effc,
            call_args,
            vec![PostReturnHook::UnwrapEffectResult {
                eff_val,
                cont_id,
                style,
            }],
        )
    }

    /// Captures a single-handler shallow fiber up to `handlers[h_pos]` without keeping the shallow handler inside the continuation.
    ///
    /// # Arguments
    /// * `h_pos` - Index of [`HandlerEntry::ShallowEffect`] on `self.state.handlers`.
    /// * `depths` - `(frame_depth, stack_depth)` of the shallow fiber root.
    /// * `clauses` - Consumed `(retc, exnc, effc)` triple.
    /// * `eff_val` - Performed algebraic effect value.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on handler invocation error.
    fn perform_shallow_effect(
        &mut self,
        h_pos: usize,
        depths: (usize, usize),
        clauses: (VmValue, VmValue, VmValue),
        eff_val: VmValue,
    ) -> OlangResult<()> {
        let (frame_depth, stack_depth) = depths;
        let (retc, exnc, effc) = clauses;
        let mut drained_handlers: Vec<HandlerEntry> =
            self.state.handlers.drain(h_pos..).skip(1).collect();
        let mut new_frames: Vec<CallFrame> = self.state.frames.drain(frame_depth..).collect();
        for f in &mut new_frames {
            f.stack_base = f.stack_base.saturating_sub(stack_depth);
        }
        let outer_hooks: Vec<PostReturnHook> = new_frames
            .first_mut()
            .and_then(|root_frame| {
                root_frame
                    .post_return
                    .iter()
                    .position(|hk| matches!(hk, PostReturnHook::CompleteShallowBody))
                    .map(|pos| root_frame.post_return.drain(pos..).skip(1).collect())
            })
            .unwrap_or_default();
        let new_stack: Vec<VmValue> = self.state.stack.drain(stack_depth..).collect();
        rebase_drained_handlers(&mut drained_handlers, frame_depth, stack_depth);
        let cont_id = self.alloc_heap(HeapCell::ShallowContinuation(ShallowFiberState::Suspended(
            CapturedContinuation {
                resumed: false,
                frames: new_frames,
                stack: new_stack,
                handlers: drained_handlers,
            },
        )));
        let mut hooks = vec![PostReturnHook::UnwrapShallowEffectResult {
            eff_val: eff_val.clone(),
            cont_id,
            shallow_clauses: (retc, exnc, effc.clone()),
        }];
        hooks.extend(outer_hooks);
        self.apply_callable_with_hooks(effc, vec![eff_val], hooks)
    }

    /// Extracts `(retc, exnc, effc)` from an `Effect` handler record argument.
    ///
    /// # Arguments
    /// * `arg` - Candidate `VmValue::Record` argument.
    ///
    /// # Returns
    /// Cloned `(retc, exnc, effc)` triple.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `arg` is not a valid handler record containing all 3 fields.
    fn extract_full_effect_handler_record(
        &self,
        arg: Option<&VmValue>,
    ) -> OlangResult<(VmValue, VmValue, VmValue)> {
        let Some(&VmValue::Record(hid)) = arg else {
            return Err(bc_err("olangrun", "expected effect handler record"));
        };
        let Some(((retc, exnc), effc)) = self
            .heap_record(hid)
            .and_then(|m| m.get("retc").zip(m.get("exnc")).zip(m.get("effc")))
        else {
            return Err(vm_err("incomplete effect handler record"));
        };
        Ok((retc.clone(), exnc.clone(), effc.clone()))
    }

    /// Implements `Effect.Shallow.continue_with` (`Ok(val)`) and `Effect.Shallow.discontinue_with` (`Err(exn)`).
    ///
    /// # Arguments
    /// * `args` - `[shallow_cont, val_or_exn, handler_record]`.
    /// * `is_discontinue` - `true` for `discontinue_with`, `false` for `continue_with`.
    /// * `outer_hooks` - Post-return hooks from caller.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid continuation or handler record.
    pub(super) fn invoke_shallow_resume_with(
        &mut self,
        args: &[VmValue],
        is_discontinue: bool,
        outer_hooks: Vec<PostReturnHook>,
    ) -> OlangResult<()> {
        let Some(&VmValue::ShallowCont(cid)) = args.first() else {
            return Err(bc_err(
                "olangrun",
                "Effect.Shallow expected shallow continuation",
            ));
        };
        let payload = args.get(1).cloned().unwrap_or(VmValue::Unit);
        let (retc, exnc, effc) = self.extract_full_effect_handler_record(args.get(2))?;

        let slot = self
            .heap_shallow_cont_mut(cid)
            .ok_or("expected Effect.Shallow.continuation")
            .map_err(vm_err)?;
        let taken_state = std::mem::replace(slot, ShallowFiberState::Consumed);
        match taken_state {
            ShallowFiberState::Consumed => {
                self.raise_exception(make_nullary_exn("Continuation_already_resumed"))
            }
            ShallowFiberState::Unstarted(body_fn) => {
                if is_discontinue {
                    return self.apply_callable_with_hooks(exnc, vec![payload], outer_hooks);
                }
                self.state.handlers.push(HandlerEntry::ShallowEffect {
                    frame_depth: self.state.frames.len(),
                    stack_depth: self.state.stack.len(),
                    retc,
                    exnc,
                    effc,
                });
                let mut hooks = vec![PostReturnHook::CompleteShallowBody];
                hooks.extend(outer_hooks);
                self.apply_callable_with_hooks(body_fn, vec![payload], hooks)
            }
            ShallowFiberState::Suspended(mut captured) => {
                let base_frames = self.state.frames.len();
                let base_stack = self.state.stack.len();
                self.state.handlers.push(HandlerEntry::ShallowEffect {
                    frame_depth: base_frames,
                    stack_depth: base_stack,
                    retc,
                    exnc,
                    effc,
                });
                let _ = captured.frames.first_mut().map(|root_frame| {
                    root_frame
                        .post_return
                        .push(PostReturnHook::CompleteShallowBody);
                    root_frame.post_return.extend(outer_hooks);
                });
                for mut h in captured.handlers {
                    shift_handler(&mut h, base_frames, base_stack);
                    self.state.handlers.push(h);
                }
                self.state.stack.extend(captured.stack);
                for mut f in captured.frames {
                    f.stack_base = f.stack_base.saturating_add(base_stack);
                    self.state.frames.push(f);
                }
                if is_discontinue {
                    self.raise_exception(payload)
                } else {
                    self.state.stack.push(payload);
                    Ok(())
                }
            }
        }
    }

    /// Resumes or discontinues a one-shot delimited continuation `cont_id`.
    ///
    /// Enforces one-shot linearity (`Continuation_already_resumed` on second resume).
    ///
    /// # Arguments
    /// * `cont_id` - Target [`HeapId`] of [`HeapCell::Continuation`].
    /// * `action` - [`ContResumeAction::Continue`] or [`ContResumeAction::Discontinue`].
    /// * `outer_hooks` - Post-return hooks to attach to the resumed root fiber frame.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] if `cont_id` is invalid.
    pub(super) fn resume_continuation(
        &mut self,
        cont_id: HeapId,
        action: ContResumeAction,
        outer_hooks: Vec<PostReturnHook>,
    ) -> OlangResult<()> {
        let cont = self
            .heap_continuation_mut(cont_id)
            .ok_or("expected Effect.Deep.continuation")
            .map_err(vm_err)?;
        let taken = if cont.resumed {
            None
        } else {
            cont.resumed = true;
            Some((
                std::mem::take(&mut cont.frames),
                std::mem::take(&mut cont.stack),
                std::mem::take(&mut cont.handlers),
            ))
        };
        let Some((mut frames, stack, handlers)) = taken else {
            return self.raise_exception(make_nullary_exn("Continuation_already_resumed"));
        };

        let base_frames = self.state.frames.len();
        let base_stack = self.state.stack.len();
        let _ = frames
            .first_mut()
            .map(|root_frame| root_frame.post_return.extend(outer_hooks));
        for mut h in handlers {
            shift_handler(&mut h, base_frames, base_stack);
            self.state.handlers.push(h);
        }
        self.state.stack.extend(stack);
        for mut f in frames {
            f.stack_base = f.stack_base.saturating_add(base_stack);
            self.state.frames.push(f);
        }
        match action {
            ContResumeAction::Continue(reply) => {
                self.state.stack.push(reply);
                Ok(())
            }
            ContResumeAction::Discontinue(exn) => self.raise_exception(exn),
        }
    }

    /// Invokes `Lazy.force` on a lazy cell or already-evaluated value.
    ///
    /// # Arguments
    /// * `args` - `[lazy_val]`.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid lazy cell.
    pub(super) fn invoke_lazy_force_builtin(
        &mut self,
        args: Vec<VmValue>,
        hooks: Vec<PostReturnHook>,
    ) -> OlangResult<()> {
        let v = args.into_iter().next().unwrap_or(VmValue::Unit);
        if let VmValue::Lazy(hid) = v {
            let Some(HeapCell::Lazy(lstate)) = self.get_heap(hid).cloned() else {
                return Err(bc_err("olangrun", "invalid Lazy cell"));
            };
            match lstate {
                LazyState::Evaluated(ev) => self.process_post_return_hooks(ev, &hooks),
                LazyState::Unevaluated(thunk) => {
                    let mut h = vec![PostReturnHook::MemoizeLazy(hid)];
                    h.extend(hooks);
                    self.apply_callable_with_hooks(thunk, Vec::new(), h)
                }
            }
        } else {
            self.process_post_return_hooks(v, &hooks)
        }
    }

    /// Implements `Effect.Deep.match_with f x { retc; exnc; effc }`.
    ///
    /// # Arguments
    /// * `args` - `[f, x, handler_record]`.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on missing handler fields.
    pub(super) fn invoke_effect_match_with(
        &mut self,
        args: &[VmValue],
        hooks: Vec<PostReturnHook>,
    ) -> OlangResult<()> {
        let f = args.first().cloned().unwrap_or(VmValue::Unit);
        let x = args.get(1).cloned().unwrap_or(VmValue::Unit);
        let clauses = self.extract_full_effect_handler_record(args.get(2))?;
        self.install_and_run_effect_handler(f, x, clauses, EffcStyle::OptionContFn, hooks)
    }

    /// Implements `Effect.Deep.try_with f x { effc }`.
    ///
    /// # Arguments
    /// * `args` - `[f, x, handler_record]`.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on missing `effc` field.
    pub(super) fn invoke_effect_try_with(
        &mut self,
        args: &[VmValue],
        hooks: Vec<PostReturnHook>,
    ) -> OlangResult<()> {
        let f = args.first().cloned().unwrap_or(VmValue::Unit);
        let x = args.get(1).cloned().unwrap_or(VmValue::Unit);
        let Some(&VmValue::Record(hid)) = args.get(2) else {
            return Err(bc_err("olangrun", "try_with expected handler record"));
        };
        let effc = self
            .heap_record(hid)
            .and_then(|m| m.get("effc").cloned())
            .ok_or("missing effc")
            .map_err(vm_err)?;
        let retc = make_builtin("%identity", 1);
        let exnc = make_builtin("raise", 1);
        self.install_and_run_effect_handler(
            f,
            x,
            (retc, exnc, effc),
            EffcStyle::OptionContFn,
            hooks,
        )
    }

    /// Executes `ref`, `Atomic`, and OCaml 5.4+ `Atomic.Loc` mutable cell builtins.
    ///
    /// # Arguments
    /// * `name` - Builtin identifier.
    /// * `args` - Exact arguments.
    /// * `hooks` - Post-return hooks.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError`] on invalid target cells or arguments.
    pub(super) fn invoke_ref_and_atomic_cell_builtin(
        &mut self,
        name: &str,
        args: &[VmValue],
        hooks: &[PostReturnHook],
    ) -> OlangResult<()> {
        let res = match name {
            "ref" | "Atomic.make" => {
                let mut m = BTreeMap::new();
                m.insert(
                    String::from("contents"),
                    args.first().cloned().unwrap_or(VmValue::Unit),
                );
                VmValue::Record(self.alloc_heap(HeapCell::Record(m)))
            }
            "!" | "Atomic.get" => {
                let Some((hid, field)) = resolve_atomic_cell_target(args.first()) else {
                    return Err(bc_err("olangrun", "deref expected ref or atomic loc"));
                };
                self.heap_record(hid)
                    .and_then(|m| m.get(&field).cloned())
                    .unwrap_or(VmValue::Unit)
            }
            ":=" | "Atomic.set" => {
                let Some((hid, field)) = resolve_atomic_cell_target(args.first()) else {
                    return Err(bc_err("olangrun", "assign expected ref or atomic loc"));
                };
                let v = args.get(1).cloned().unwrap_or(VmValue::Unit);
                let _ = self.heap_record_mut(hid).map(|m| m.insert(field, v));
                VmValue::Unit
            }
            "Atomic.exchange" => {
                let Some((hid, field)) = resolve_atomic_cell_target(args.first()) else {
                    return Err(bc_err("olangrun", "exchange expected atomic cell"));
                };
                let v = args.get(1).cloned().unwrap_or(VmValue::Unit);
                self.heap_record_mut(hid)
                    .and_then(|m| m.insert(field, v))
                    .unwrap_or(VmValue::Unit)
            }
            "Atomic.compare_and_set" => {
                let Some((hid, field)) = resolve_atomic_cell_target(args.first()) else {
                    return Err(bc_err("olangrun", "compare_and_set expected atomic cell"));
                };
                let seen = args.get(1).cloned().unwrap_or(VmValue::Unit);
                let next = args.get(2).cloned().unwrap_or(VmValue::Unit);
                let cur = self
                    .heap_record(hid)
                    .and_then(|m| m.get(&field).cloned())
                    .unwrap_or(VmValue::Unit);
                let matched = phys_equal_values(&cur, &seen);
                if matched {
                    let _ = self.heap_record_mut(hid).map(|m| m.insert(field, next));
                }
                VmValue::Bool(matched)
            }
            "Atomic.fetch_and_add" => {
                let Some((hid, field)) = resolve_atomic_cell_target(args.first()) else {
                    return Err(bc_err("olangrun", "fetch_and_add expected atomic int cell"));
                };
                let delta = extract_int(args.get(1))?;
                let mut prev = 0_i64;
                let _ = self
                    .heap_record_mut(hid)
                    .and_then(|m| m.get_mut(&field))
                    .map(|slot| {
                        if let VmValue::Int(cur) = slot {
                            prev = *cur;
                            *cur = cur.wrapping_add(delta);
                        }
                    });
                VmValue::Int(prev)
            }
            "incr" | "decr" => {
                let delta: i64 = if name == "incr" { 1 } else { -1 };
                let Some((hid, field)) = resolve_atomic_cell_target(args.first()) else {
                    return Err(bc_err("olangrun", "incr/decr expected int ref"));
                };
                let _ = self
                    .heap_record_mut(hid)
                    .and_then(|m| m.get_mut(&field))
                    .map(|slot| {
                        if let VmValue::Int(cur) = slot {
                            *cur = cur.wrapping_add(delta);
                        }
                    });
                VmValue::Unit
            }
            _ => return self.invoke_seq_builtin(name, args, hooks),
        };
        self.process_post_return_hooks(res, hooks)
    }
}

/// Extracts outer post-return hooks following `marker` on `root_frame`, if present.
///
/// # Arguments
/// * `root_frame` - Delimited handler root [`CallFrame`].
/// * `marker` - Marker hook (`CompleteEffectBody` or `CompleteShallowBody`).
///
/// # Returns
/// Trailing [`PostReturnHook`] vector following `marker`.
fn extract_outer_hooks_after_marker(
    root_frame: Option<&CallFrame>,
    marker: &PostReturnHook,
) -> Vec<PostReturnHook> {
    root_frame
        .and_then(|frame| {
            frame
                .post_return
                .iter()
                .position(|hk| hk == marker)
                .and_then(|pos| frame.post_return.get(pos.saturating_add(1)..))
        })
        .unwrap_or(&[])
        .to_vec()
}

/// Rebases `frame_depth` and `stack_depth` of drained handlers relative to `(frame_base, stack_base)`.
///
/// # Arguments
/// * `handlers` - Captured handler slice.
/// * `frame_base` - Base frame index subtracted from each handler.
/// * `stack_base` - Base stack index subtracted from each handler.
fn rebase_drained_handlers(handlers: &mut [HandlerEntry], frame_base: usize, stack_base: usize) {
    for h in handlers {
        match h {
            HandlerEntry::Exception {
                frame_depth,
                stack_depth,
                ..
            }
            | HandlerEntry::Effect {
                frame_depth,
                stack_depth,
                ..
            }
            | HandlerEntry::ShallowEffect {
                frame_depth,
                stack_depth,
                ..
            } => {
                *frame_depth = frame_depth.saturating_sub(frame_base);
                *stack_depth = stack_depth.saturating_sub(stack_base);
            }
        }
    }
}

/// Shifts frame and stack base offsets inside a [`HandlerEntry`] when splicing a continuation.
///
/// # Arguments
/// * `h` - Mutable [`HandlerEntry`].
/// * `frame_offset` - Added frame index offset.
/// * `stack_offset` - Added stack index offset.
const fn shift_handler(h: &mut HandlerEntry, frame_offset: usize, stack_offset: usize) {
    match h {
        HandlerEntry::Exception {
            frame_depth,
            stack_depth,
            ..
        }
        | HandlerEntry::Effect {
            frame_depth,
            stack_depth,
            ..
        }
        | HandlerEntry::ShallowEffect {
            frame_depth,
            stack_depth,
            ..
        } => {
            *frame_depth = frame_depth.saturating_add(frame_offset);
            *stack_depth = stack_depth.saturating_add(stack_offset);
        }
    }
}

/// Resolves an `Atomic.t` (`VmValue::Record(hid)`) or `[%atomic.loc r.f]` (`(Record(hid), String(f))`) target.
///
/// # Arguments
/// * `target` - First argument passed to a `ref` / `Atomic` / `Atomic.Loc` builtin.
///
/// # Returns
/// `Some((heap_id, field_name))` when `target` is a mutable record cell or field location.
fn resolve_atomic_cell_target(target: Option<&VmValue>) -> Option<(HeapId, String)> {
    match target {
        Some(VmValue::Record(hid)) => Some((*hid, String::from("contents"))),
        Some(VmValue::Tuple(pair)) => match (pair.first(), pair.get(1)) {
            (Some(VmValue::Record(hid)), Some(VmValue::String(fname))) => {
                Some((*hid, fname.clone()))
            }
            _ => None,
        },
        _ => None,
    }
}
