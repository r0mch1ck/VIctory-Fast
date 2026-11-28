use super::*;

impl<'a> Lower<'a> {
    pub(super) fn run(mut self) -> Result<Lowered, Stop> {
        let p = self.x.p;
        self.find_coherent();
        if crate::emit::narrow_barrier_on() {
            self.compute_barrier_modes();
        }
        self.halves_only = self.places_read_as_halves();
        let ray_loops = std::mem::take(&mut self.ray_loops);
        let ray_by_entry: HashMap<usize, usize> = ray_loops
            .iter()
            .enumerate()
            .map(|(idx, rl)| (rl.entry_block, idx))
            .collect();
        self.tlas_root_loads = ray_loops
            .iter()
            .filter_map(|rl| rl.tlas_root_load)
            .collect();
        self.ray_meta_loads.clear();
        self.ray_anyhit_blocks.clear();
        self.ray_anyhit_pass1 = false;
        self.ray_fno_spec_p1.clear();
        self.cand_meta_cache.clear();
        self.ray_meta_owner.clear();
        self.two_pass_post.clear();
        self.committed_meta_cache.clear();
        self.committed_normal_cache.clear();
        self.direct_normal_fetch.clear();
        self.direct_normal_dead.clear();
        self.direct_normal_out.clear();
        self.direct_normal_vals.clear();
        self.mirror_tlas_handles.clear();
        self.cand_ir_cache.clear();
        let mut meta_site_owners: HashMap<Site, Vec<usize>> = HashMap::new();
        let mut ray_skipped_insts: HashSet<Site> = self.dead_lds_writes.clone();
        let mut ray_anyhit_tail: HashMap<usize, usize> = HashMap::new();
        for (idx, rl) in ray_loops.iter().enumerate() {
            for &(site, kind) in &rl.committed_meta_loads {
                meta_site_owners.entry(site).or_default().push(idx);
                self.ray_meta_loads.insert(
                    site,
                    crate::emit::rayquery_lift::RayMetaLoad {
                        loop_idx: rl.rq_group,
                        candidate: false,
                        kind,
                    },
                );
            }
            for sub in &rl.direct_normals {
                if !self.direct_normal_fetch.contains_key(&sub.fetch_site) {
                    self.direct_normal_fetch
                        .insert(sub.fetch_site, (rl.rq_group, sub.negate));
                    for &ds in &sub.dead_fetch_sites {
                        self.direct_normal_dead.insert(ds);
                    }
                    for k in 0..3 {
                        self.direct_normal_out
                            .insert(sub.out_sites[k], (sub.fetch_site, sub.out_vals[k], k));
                    }
                }
            }
            if let crate::emit::rayquery_lift::RayLoopKind::AnyHit(ah) = &rl.kind {
                for &ab in &ah.body_blocks {
                    self.ray_anyhit_blocks.insert(ab, idx);
                }
                for &(site, kind) in &ah.cand_meta_loads {
                    self.ray_meta_loads.insert(
                        site,
                        crate::emit::rayquery_lift::RayMetaLoad {
                            loop_idx: rl.rq_group,
                            candidate: true,
                            kind,
                        },
                    );
                }
                for &ti in &ah.skipped_tail_insts {
                    ray_skipped_insts.insert((ah.tail_block, ti));
                }
                ray_anyhit_tail.insert(ah.tail_block, idx);
            }
        }
        for (site, owners) in &meta_site_owners {
            if owners.len() == 1 {
                self.ray_meta_owner.insert(*site, owners[0]);
            }
        }
        let order = crate::ir::reverse_postorder(&p.blocks);
        for (n, &b) in order.iter().enumerate() {
            self.rpo[b] = n;
        }
        self.idom = crate::ir::idoms(&p.blocks, &order, &self.rpo);
        for (n, &b) in order.iter().enumerate() {
            if self.ray_skipped.contains(&b) {
                continue;
            }
            self.block[b] = Some(if n == 0 {
                self.s.entry
            } else {
                self.s.m.new_block()
            });
        }
        // Loop headers count iterations (`LOOP_LIMIT`), except when explicitly
        // disabled for profiling (`VICTORY_LOOP_LIMIT=0`) or when a natural
        // single-latch loop has a provably monotonic constant-bounded induction
        // variable whose maximum trip count stays within the stage limit.
        if crate::emit::loop_limit_enabled() {
            let stage_limit = self.stage_loop_limit();
            let def_site: HashMap<Value, Site> = p
                .blocks
                .iter()
                .enumerate()
                .flat_map(|(b, blk)| {
                    blk.insts.iter().enumerate().flat_map(move |(i, inst)| {
                        inst.writes.iter().map(move |&(_, w)| (w, (b, i)))
                    })
                })
                .collect();
            for &b in &order {
                if self.ray_skipped.contains(&b) || ray_by_entry.contains_key(&b) {
                    continue;
                }
                let header = p.blocks[b]
                    .preds
                    .iter()
                    .any(|&q| self.block[q].is_some() && self.rpo[b] <= self.rpo[q]);
                if header && !self.is_provably_bounded_loop(b, stage_limit, &def_site) {
                    let blk = self.block[b].expect("reachable");
                    let phi = self.s.m.phi(blk, self.s.t.i32);
                    self.counters.insert(b, (phi, Vec::new()));
                }
            }
        }
        self.cur = self.s.entry;
        self.hoist_lds_inits();
        self.find_sections();
        self.inputs()?;
        // A compute program that reads its group id x may run spread across
        // z (`USER_DISPATCH_SPREAD`). Not a spilled one (the builder's
        // stages, near the root signature's 64 dwords), nor one whose first
        // block is a loop header (its counter sits in the entry block).
        if self.x.native.stage == HwStage::Cs
            && self.user_first() == 0
            && !self.counters.contains_key(&order[0])
            && self.x.io.inputs.iter().any(|&(_, i)| i == Input::GroupId(0))
        {
            self.cs_spread_prologue();
            self.block[order[0]] = Some(self.cur);
        }
        if let Some(mesh) = self.s.mesh {
            self.mesh_prologue(mesh).map_err(|w| unsupported(0, w))?;
            self.block[order[0]] = Some(self.cur);
        } else if self.x.native.stage == HwStage::Cs && crate::spill::is_spilled(self.x.native) {
            self.dispatch_threads_prologue(&order);
        }
        // Pre-allocate EXACTLY ONE `RayQuery` handle per `rq_group` in the function entry block
        // (`ARCH-14`: `TwoPassQ1::Live` removed; all two-pass / mask-split loops extract Pass 1
        // fields early and reuse the single handle, using per-group `alloca i32` slots only when
        // multiple loops share a non-dominated post-loop `committed_meta_loads` block).
        self.ray_queries.clear();
        self.ray_group_early_slots.clear();
        let entry_dxil_blk = self.block[order[0]].expect("entry block");
        let num_groups = ray_loops
            .iter()
            .map(|rl| rl.rq_group + 1)
            .max()
            .unwrap_or(0);
        self.ray_group_entries = vec![HashSet::new(); num_groups];
        self.ray_loop_tlas_load = ray_loops.iter().map(|rl| rl.tlas_load).collect();
        let mut group_tlas: Vec<Option<Option<Site>>> = vec![None; num_groups];
        let mut group_uses_tri_fetch: Vec<bool> = vec![false; num_groups];
        for rl in &ray_loops {
            self.ray_group_entries[rl.rq_group].insert(rl.entry_block);
            group_tlas[rl.rq_group] = Some(match group_tlas[rl.rq_group] {
                None => Some(rl.tlas_load),
                Some(Some(prev)) if prev == rl.tlas_load => Some(prev),
                Some(_) => None,
            });
            let uses_tf = rl.committed_meta_loads.iter().any(|&(_, k)| {
                matches!(
                    k,
                    crate::emit::rayquery_lift::RayMetaKind::TriFetchBasisT
                        | crate::emit::rayquery_lift::RayMetaKind::TriFetchBasisB
                )
            }) || matches!(
                &rl.kind,
                crate::emit::rayquery_lift::RayLoopKind::AnyHit(ah)
                    if ah.cand_meta_loads.iter().any(|&(_, k)| matches!(
                        k,
                        crate::emit::rayquery_lift::RayMetaKind::TriFetchBasisT
                            | crate::emit::rayquery_lift::RayMetaKind::TriFetchBasisB
                    ))
            );
            group_uses_tri_fetch[rl.rq_group] |= uses_tf;
        }
        self.ray_group_tlas_load = group_tlas.into_iter().map(Option::flatten).collect();
        let i32t = self.s.t.i32;
        let zero = self.s.m.i32(0);
        self.ray_group_tlas_slot = (0..num_groups)
            .map(|g| {
                if group_uses_tri_fetch[g] && self.ray_group_tlas_load[g].is_none() {
                    let ptr = self.s.m.alloca(entry_dxil_blk, i32t);
                    self.s.m.store(entry_dxil_blk, ptr, zero);
                    Some(ptr)
                } else {
                    None
                }
            })
            .collect();
        let mut group_flags: Vec<Option<u32>> = vec![None; num_groups];
        let two_pass_enabled = crate::emit::native_rt_two_pass();
        let fbt_split_mask = crate::emit::native_rt_fbt_split_mask();
        let mut loop_two_pass: Vec<bool> = vec![false; ray_loops.len()];
        let mut loop_fbt_mirror: Vec<bool> = vec![false; ray_loops.len()];
        let mut loop_fbt_split: Vec<bool> = vec![false; ray_loops.len()];
        for (idx, rl) in ray_loops.iter().enumerate() {
            let f = crate::emit::rayquery_lift::effective_const_ray_flags(rl).unwrap_or(0);
            group_flags[rl.rq_group] = Some(match group_flags[rl.rq_group] {
                Some(prev) => prev & f,
                None => f,
            });
            loop_two_pass[idx] =
                two_pass_enabled && crate::emit::rayquery_lift::is_two_pass_eligible(rl);
            loop_fbt_mirror[idx] = crate::emit::rayquery_lift::is_front_back_mirror_tlas_eligible(rl);
            loop_fbt_split[idx] =
                !loop_fbt_mirror[idx] && crate::emit::rayquery_lift::is_front_back_mask_split_eligible(rl);
        }
        let mut loop_early_fields: Vec<Option<Vec<crate::emit::rayquery_lift::EarlyQ1Field>>> =
            vec![None; ray_loops.len()];
        let mut group_shared_early_fields: Vec<Vec<crate::emit::rayquery_lift::EarlyQ1Field>> =
            vec![Vec::new(); num_groups];
        let mut group_needs_early_slots: Vec<bool> = vec![false; num_groups];
        for (idx, rl) in ray_loops.iter().enumerate() {
            if !loop_two_pass[idx] && !loop_fbt_split[idx] {
                continue;
            }
            let meta_dwords: Vec<_> = rl
                .committed_meta_loads
                .iter()
                .map(|&(site, kind)| (kind, p.blocks[site.0].insts[site.1].writes.len()))
                .collect();
            let fields = crate::emit::rayquery_lift::collect_early_q1_fields(rl, &meta_dwords);
            let meta_dominated = self.dominates(rl.entry_block, rl.exit_block)
                && rl.committed_meta_loads.iter().all(|&(site, _)| {
                    self.ray_meta_owner.get(&site) == Some(&idx)
                        && self.dominates(rl.exit_block, site.0)
                        && self.no_group_trace_between(rl.rq_group, rl.exit_block, site.0)
                });
            if !meta_dominated && !rl.committed_meta_loads.is_empty() {
                group_needs_early_slots[rl.rq_group] = true;
                for &f in &fields {
                    if !group_shared_early_fields[rl.rq_group].contains(&f) {
                        group_shared_early_fields[rl.rq_group].push(f);
                    }
                }
            }
            loop_early_fields[idx] = Some(fields);
        }
        for g in 0..num_groups {
            if group_needs_early_slots[g] {
                let q2_slot = self.s.m.alloca(entry_dxil_blk, i32t);
                self.s.m.store(entry_dxil_blk, q2_slot, zero);
                let mut fslots = HashMap::with_capacity(group_shared_early_fields[g].len());
                for &f in &group_shared_early_fields[g] {
                    let ptr = self.s.m.alloca(entry_dxil_blk, i32t);
                    self.s.m.store(entry_dxil_blk, ptr, zero);
                    fslots.insert(f, ptr);
                }
                self.ray_group_early_slots.push(Some((q2_slot, fslots)));
            } else {
                self.ray_group_early_slots.push(None);
            }
        }
        let mut group_q2_flags: Vec<u32> = Vec::with_capacity(num_groups);
        for g in 0..num_groups {
            let base_fl = group_flags[g].unwrap_or(0);
            self.ray_queries
                .push(self.s.allocate_ray_query(entry_dxil_blk, base_fl));
            group_q2_flags.push(base_fl);
        }
        let mut pending_anyhits: HashMap<usize, crate::emit::rayquery_lift::PendingAnyHit> =
            HashMap::new();
        for &b in &order {
            if self.ray_skipped.contains(&b) {
                continue;
            }
            self.cur = self.block[b].expect("reachable");
            self.cur_ir = b;
            if let Some(&idx) = ray_by_entry.get(&b) {
                let rl = &ray_loops[idx];
                let offset = p.blocks[b].offset;
                let resolve_ray_input =
                    |this: &mut Self, inp: crate::emit::rayquery_lift::RayInput| -> Result<V, Stop> {
                        match inp {
                            crate::emit::rayquery_lift::RayInput::Const(k) => Ok(this.s.m.i32(k)),
                            crate::emit::rayquery_lift::RayInput::Val(v)
                            | crate::emit::rayquery_lift::RayInput::ShiftedMask(v) => {
                                this.i32_of(v).map_err(|w| unsupported(offset, w))
                            }
                        }
                    };
                let tlas_src = Source::Loaded {
                    load: rl.tlas_load,
                    first: 0,
                };
                // ARCH-13: Mirror-TLAS `FrontBackTrack` indexes the HostHeap twin slot
                // `UMin(tlas_index, raw_views - 1) | raw_views` (`createHandleFromHeap` + `RTAS`).
                let tlas = if loop_fbt_mirror[idx] {
                    self.mirror_tlas_handle(rl.tlas_load)
                        .map_err(|w| unsupported(offset, w))?
                } else {
                    self.handle(rl.tlas_load, &tlas_src, false, (16, 0))
                        .map_err(|w| unsupported(offset, w))?
                };
                let active_ray = if let Some(mask_val) = rl.active_ray_mask {
                    match self.x.st.masks.get(&mask_val).copied() {
                        Some(bm) if bm != Bool::TRUE => {
                            Some(self.boolean(bm, self.cur).map_err(|w| unsupported(offset, w))?)
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some(slot_ptr) = self.ray_group_tlas_slot[rl.rq_group] {
                    let base = self
                        .slot_word(&tlas_src, true)
                        .map_err(|w| unsupported(offset, w))?
                        .unwrap_or_else(|| self.s.m.i32(0));
                    let next = if let Some(act) = active_ray {
                        let prev = self.s.m.load(self.cur, slot_ptr);
                        self.s.m.select(self.cur, act, base, prev)
                    } else {
                        base
                    };
                    self.s.m.store(self.cur, slot_ptr, next);
                }
                let origin = [
                    resolve_ray_input(&mut self, rl.origin[0])?,
                    resolve_ray_input(&mut self, rl.origin[1])?,
                    resolve_ray_input(&mut self, rl.origin[2])?,
                ];
                let t_min = match rl.t_min {
                    Some(inp) => Some(resolve_ray_input(&mut self, inp)?),
                    None => None,
                };
                let dir = [
                    resolve_ray_input(&mut self, rl.dir[0])?,
                    resolve_ray_input(&mut self, rl.dir[1])?,
                    resolve_ray_input(&mut self, rl.dir[2])?,
                ];
                let t_max = resolve_ray_input(&mut self, rl.t_max)?;
                let instance_mask = match rl.instance_mask {
                    crate::emit::rayquery_lift::RayInput::Const(_) => None,
                    crate::emit::rayquery_lift::RayInput::Val(v)
                    | crate::emit::rayquery_lift::RayInput::ShiftedMask(v) => {
                        Some(self.i32_of(v).map_err(|w| unsupported(offset, w))?)
                    }
                };
                let ray_flags = match rl.ray_flags {
                    crate::emit::rayquery_lift::RayInput::Const(_) => None,
                    crate::emit::rayquery_lift::RayInput::Val(v)
                    | crate::emit::rayquery_lift::RayInput::ShiftedMask(v) => {
                        Some(self.i32_of(v).map_err(|w| unsupported(offset, w))?)
                    }
                };
                let init_min_front_t = match rl.kind {
                    crate::emit::rayquery_lift::RayLoopKind::FrontBackTrack { init_min_front_t } => {
                        Some(resolve_ray_input(&mut self, init_min_front_t)?)
                    }
                    _ => None,
                };
                let mut anyhit_inits = Vec::new();
                let mut anyhit_entry_dxil = None;
                let mut fallbacks = HashMap::new();
                if let crate::emit::rayquery_lift::RayLoopKind::AnyHit(ah) = &rl.kind {
                    for sv in &ah.state_vars {
                        anyhit_inits.push(resolve_ray_input(&mut self, sv.init)?);
                    }
                    anyhit_entry_dxil = Some(self.block[ah.entry_block].expect("anyhit entry"));
                    for &(_, ci) in &ah.inputs {
                        if let crate::emit::rayquery_lift::CandidateInput::CopyOf(pre) = ci
                            && !fallbacks.contains_key(&pre)
                            && let Ok(v) = self.i32_of(pre)
                        {
                            fallbacks.insert(pre, v);
                        }
                    }
                }
                for out in &rl.outputs {
                    if let Some(fb) = out.fallback
                        && !fallbacks.contains_key(&fb)
                        && let Ok(v) = self.i32_of(fb)
                    {
                        fallbacks.insert(fb, v);
                    }
                    if let crate::emit::rayquery_lift::RayOutput::CopyOf(pre) = out.output
                        && !fallbacks.contains_key(&pre)
                        && let Ok(v) = self.i32_of(pre)
                    {
                        fallbacks.insert(pre, v);
                    }
                }
                let inputs = crate::emit::rayquery_lift::ResolvedRayInputs {
                    rq: self.ray_queries[rl.rq_group],
                    two_pass_early_fields: loop_early_fields[idx].clone(),
                    tlas,
                    active_ray,
                    origin,
                    t_min,
                    dir,
                    t_max,
                    instance_mask,
                    ray_flags,
                    group_const_flags: group_q2_flags[rl.rq_group],
                    fbt_split_mask: if loop_fbt_split[idx] {
                        fbt_split_mask
                    } else {
                        0
                    },
                    fbt_mirror_tlas: loop_fbt_mirror[idx],
                    init_min_front_t,
                    anyhit_inits,
                    anyhit_entry_dxil,
                    fallbacks,
                };
                let exit_dxil = self.block[rl.exit_block].expect("lifted ray loop exit");
                let emitted = crate::emit::rayquery_lift::emit_ray_loop(
                    &mut self.s,
                    self.cur,
                    exit_dxil,
                    rl,
                    &inputs,
                );
                for (val, dxil_v) in emitted.outs {
                    self.vals.insert(val, Val::I32(dxil_v));
                }
                self.tail[rl.exit_pred] = Some(emitted.tail);
                if let Some((q2_slot, ref fslots)) = self.ray_group_early_slots[rl.rq_group] {
                    let store_blk = emitted.tail;
                    let one = self.s.m.i32(1);
                    let zero = self.s.m.i32(0);
                    if let Some(ref tp) = emitted.two_pass_post {
                        let q2_i = self.s.m.select(store_blk, tp.q2_hit, one, zero);
                        let q2_store = if let Some(act) = active_ray {
                            let prev = self.s.m.load(store_blk, q2_slot);
                            self.s.m.select(store_blk, act, q2_i, prev)
                        } else {
                            q2_i
                        };
                        self.s.m.store(store_blk, q2_slot, q2_store);
                        for (&field, &ptr) in fslots {
                            if let Some(&v) = tp.q1_fields.get(&field) {
                                let v_store = if let Some(act) = active_ray {
                                    let prev = self.s.m.load(store_blk, ptr);
                                    self.s.m.select(store_blk, act, v, prev)
                                } else {
                                    v
                                };
                                self.s.m.store(store_blk, ptr, v_store);
                            }
                        }
                    } else {
                        // Non-two-pass loop sharing the same group: mark `q2_hit = 1` so shared
                        // post-loop metadata queries read directly from `rq`.
                        let q2_store = if let Some(act) = active_ray {
                            let prev = self.s.m.load(store_blk, q2_slot);
                            self.s.m.select(store_blk, act, one, prev)
                        } else {
                            one
                        };
                        self.s.m.store(store_blk, q2_slot, q2_store);
                    }
                }
                if let Some(tp) = emitted.two_pass_post {
                    self.two_pass_post.insert(idx, (rl.exit_block, tp));
                }
                if let crate::emit::rayquery_lift::RayLoopKind::AnyHit(ah) = &rl.kind
                    && let Some(pending) = emitted.pending_anyhit
                {
                    let rq = self.ray_queries[rl.rq_group];
                    // ARCH-12: Lower Pass 1's out-of-loop `Committed*` AnyHit copy immediately
                    // before Pass 2's clean `while (Proceed())` copy lowers in the main loop.
                    if let Some(spec) = &pending.spec {
                        let (p1_tail_blk, p1_next_vals) =
                            self.lower_anyhit_pass1(idx, ah, spec, &ray_skipped_insts)?;
                        self.ray_fno_spec_p1.insert(idx, (p1_tail_blk, p1_next_vals));
                    }
                    // Pass 2 (and non-speculative AnyHit): lazy `Candidate*` inputs, zero `spec_phi`.
                    for &(val_id, ci) in &ah.inputs {
                        if matches!(
                            ci,
                            crate::emit::rayquery_lift::CandidateInput::RayT
                                | crate::emit::rayquery_lift::CandidateInput::Bary(_)
                                | crate::emit::rayquery_lift::CandidateInput::FrontFace
                        ) {
                            let hoist_blk = if matches!(
                                ci,
                                crate::emit::rayquery_lift::CandidateInput::RayT
                            ) {
                                self.anyhit_ray_t_hoist_block(
                                    p,
                                    ah,
                                    val_id,
                                    pending.anyhit_bridge_blk,
                                )
                            } else {
                                pending.anyhit_bridge_blk
                            };
                            self.cand_inputs.insert(val_id, (hoist_blk, rq, ci));
                        }
                    }
                    for &(atom_v, const_b) in &ah.const_lane_atoms {
                        let bv = self.s.m.bool(const_b);
                        self.lane_bits.insert(atom_v, bv);
                    }
                    self.tail[ah.opacity_block] = Some(pending.anyhit_bridge_blk);
                    pending_anyhits.insert(idx, pending);
                }
                continue;
            }
            let preds: Vec<usize> = p.blocks[b]
                .preds
                .iter()
                .copied()
                .filter(|&q| self.block[q].is_some())
                .collect();
            self.exported[b] = !preds.is_empty() && preds.iter().all(|&q| self.exported_out(q));
            for (i, phi) in p.blocks[b].phis.iter().enumerate() {
                let val = match phi.reg {
                    Reg::S(c) if c == EXEC || c == EXEC + 1 => Val::Missing("a lane mask"),
                    _ if self.bad.contains_key(&phi.value) => Val::Missing(self.bad[&phi.value]),
                    Reg::Scc => {
                        let v = self.s.m.phi(self.cur, self.s.t.i1);
                        self.data_phis.push((v, b, i));
                        Val::Bit(v)
                    }
                    _ => {
                        let v = self.s.m.phi(self.cur, self.s.t.i32);
                        self.data_phis.push((v, b, i));
                        Val::I32(v)
                    }
                };
                self.vals.insert(phi.value, val);
            }
            if self.lds_meet.as_ref().is_some_and(|(_, meet)| meet[b].0) {
                self.lds_meeting();
            }
            let mut i = 0;
            while i < p.blocks[b].insts.len() {
                if ray_skipped_insts.contains(&(b, i)) {
                    i += 1;
                    continue;
                }
                self.inst(b, i)?;
                if self
                    .mesh_alloc_plan
                    .as_ref()
                    .is_some_and(|plan| plan.block == b && plan.after_inst == Some(i))
                    && let Some(mesh) = self.s.mesh
                {
                    let plan = self.mesh_alloc_plan.take().unwrap();
                    self.emit_dynamic_mesh_counts(mesh, &plan.expr);
                }
                if let Some(end) = self.sections.get(&b).and_then(|s| s.get(&i)).map(|s| s.end) {
                    for j in i + 1..end {
                        self.section_inst(b, j, i);
                    }
                    i = end;
                    continue;
                }
                i += 1;
            }
            if self
                .mesh_alloc_plan
                .as_ref()
                .is_some_and(|plan| plan.block == b && plan.after_inst.is_none())
                && let Some(mesh) = self.s.mesh
            {
                let plan = self.mesh_alloc_plan.take().unwrap();
                self.emit_dynamic_mesh_counts(mesh, &plan.expr);
            }
            self.mask_ok = self.mask_data == MaskData::Console;
            if self.lds_meet.as_ref().is_some_and(|(_, meet)| meet[b].1) {
                self.lds_meeting();
            }
            self.tail[b] = Some(self.cur);
            if let Some(&loop_idx) = ray_anyhit_tail.get(&b) {
                let crate::emit::rayquery_lift::RayLoopKind::AnyHit(ah) = &ray_loops[loop_idx].kind
                else {
                    unreachable!()
                };
                let pending = pending_anyhits
                    .remove(&loop_idx)
                    .expect("pending anyhit for tail");
                let offset = p.blocks[b].offset;
                let mut accept = match self.x.st.masks.get(&ah.accept_mask).copied() {
                    Some(bm) => self.boolean(bm, self.cur).map_err(|w| unsupported(offset, w))?,
                    None => self
                        .lane_bits
                        .get(&ah.accept_mask)
                        .copied()
                        .ok_or_else(|| unsupported(offset, "any-hit accept mask"))?,
                };
                if ah.accept_invert {
                    let t = self.s.m.bool(true);
                    accept = self.s.m.bin(self.cur, Bin::Xor, accept, t);
                }
                let mut next_vals = Vec::with_capacity(ah.state_vars.len());
                for sv in &ah.state_vars {
                    next_vals.push(self.i32_of(sv.next).map_err(|w| unsupported(offset, w))?);
                }
                let tail_blk = self.cur;
                self.s.m.terminate(
                    tail_blk,
                    Term::CondBr(accept, pending.do_commit_blk, pending.latch_blk),
                );
                if let Some(spec) = &pending.spec
                    && let Some((pt_phi, pt_latch, ct)) = spec.p2_t_track
                {
                    let mut pt_latch_inc = vec![(pt_phi, tail_blk), (ct, pending.do_commit_blk)];
                    if let Some(cb) = pending.cand_check_blk {
                        pt_latch_inc.push((pt_phi, cb));
                    }
                    self.s.m.set_phi(pt_latch, pt_latch_inc);
                }
                let p1_info = pending
                    .spec
                    .as_ref()
                    .and_then(|_| self.ray_fno_spec_p1.remove(&loop_idx));
                for k in 0..ah.state_vars.len() {
                    let back_val = if let Some(cb) = pending.cand_check_blk {
                        self.s.m.set_phi(
                            pending.latch_phis[k],
                            vec![
                                (pending.state_phis[k], cb),
                                (next_vals[k], tail_blk),
                                (next_vals[k], pending.do_commit_blk),
                            ],
                        );
                        pending.latch_phis[k]
                    } else {
                        next_vals[k]
                    };
                    // Guard 3 (State-Var Reset Rule): Pass 2's `state_phis[k]` ALWAYS starts from
                    // `init_vals[k]` on `pending.start_blk` (`p2_trace_blk` when un-fused `fno_spec`).
                    self.s.m.set_phi(
                        pending.state_phis[k],
                        vec![
                            (pending.init_vals[k], pending.start_blk),
                            (back_val, pending.latch_blk),
                        ],
                    );
                    if let Some(spec) = &pending.spec {
                        let (p1_tail_blk, ref p1_next_vals) =
                            *p1_info.as_ref().expect("pass 1 fno_spec info");
                        self.s.m.set_phi(
                            spec.final_state_phis[k],
                            vec![
                                (pending.init_vals[k], spec.p1_check_blk),
                                (p1_next_vals[k], p1_tail_blk),
                                (pending.state_phis[k], spec.p2_exit_blk),
                            ],
                        );
                    }
                }
                continue;
            }
            self.exit(b)?;
        }
        #[cfg(test)]
        let loop_counters = self.counters.len() as u32;
        self.fill_phis()?;
        let user_data = self.user_reads.values().copied().collect();
        self.s.samplers = self.samplers.len() as u32;
        let root_cbvs = self.s.root_cbvs.iter().map(|r| r.0).collect();
        let mut root_srvs: Vec<u8> = self.s.root_srvs.iter().map(|r| r.0).collect();
        if self.needs_heap_buffers && !root_srvs.contains(&crate::emit::shader::SLOT_STRIDES) {
            root_srvs.push(crate::emit::shader::SLOT_STRIDES);
        }
        let root_uavs = self.s.root_uavs.iter().map(|r| r.0).collect();
        let half_views = std::mem::take(&mut self.half_views).into_iter().collect();
        let cmp_samplers = self.s.cmp_samplers;
        let wave_size = self.s.wave_size;
        let has_anyhit_loop = self.has_anyhit_loop;
        #[cfg(test)]
        let lds_dwords = self.s.lds_dwords;
        #[cfg(test)]
        let uses_int64 = self.s.flags & flags::INT64 != 0;
        Ok(Lowered {
            wave_size,
            has_anyhit_loop,
            cmp_samplers,
            root_cbvs,
            root_srvs,
            root_uavs,
            half_views,
            #[cfg(test)]
            nonuniform_handles: self.s.nonuniform_handles,
            #[cfg(test)]
            stride_loads: self.strides.len() as u32,
            #[cfg(test)]
            loop_counters,
            #[cfg(test)]
            wave_ops: self.s.flags & flags::WAVE_OPS != 0,
            #[cfg(test)]
            barrier_modes: self.emitted_barriers,
            #[cfg(test)]
            dynamic_mesh_counts: self.mesh_counts.is_some(),
            #[cfg(test)]
            arcp_fdivs: self.arcp_fdivs,
            #[cfg(test)]
            collapsed_fdivs: self.collapsed_fdivs,
            #[cfg(test)]
            lds_dwords,
            #[cfg(test)]
            uses_int64,
            dxil: self.s.finish(),
            user_data,
            samplers: self.samplers,
        })
    }
}
