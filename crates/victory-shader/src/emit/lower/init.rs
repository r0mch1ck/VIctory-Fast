use super::*;

impl<'a> Lower<'a> {
    pub(super) fn new(x: &'a Parts<'a>, bad: &'a HashMap<Value, Why>) -> Self {
        let p = x.p;
        let mut phi_at = HashMap::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, phi) in block.phis.iter().enumerate() {
                phi_at.insert(phi.value, (b, i));
            }
        }
        let mut s = Shader::new(x.native.stage == HwStage::Ps);
        s.inputs = x.inputs.clone();
        s.outputs = x.outputs.clone();
        let scalar: HashMap<Site, Address> = x.res.scalar.iter().copied().collect();
        let ray_loops = if crate::emit::native_rt_active() {
            crate::emit::rayquery_lift::find_ray_loops(p, x.st, x.res, &scalar)
        } else {
            Vec::new()
        };
        let ray_entries: HashSet<usize> = ray_loops.iter().map(|rl| rl.entry_block).collect();
        let ray_skipped: HashSet<usize> = ray_loops
            .iter()
            .flat_map(|rl| rl.skipped_blocks.iter().copied())
            .collect();
        let dead_lds_writes = dead_bvh_lds_writes(p, &ray_entries, &ray_skipped);
        let dead_bvh_lds = dead_lds_writes.is_some();
        let has_anyhit_loop = ray_loops
            .iter()
            .any(|rl| matches!(rl.kind, crate::emit::rayquery_lift::RayLoopKind::AnyHit(_)))
            || {
                #[cfg(test)]
                {
                    TEST_FORCE_ANYHIT.get()
                }
                #[cfg(not(test))]
                {
                    false
                }
            };
        let insts = || p.blocks.iter().flat_map(|b| &b.insts);
        let live_insts = || {
            p.blocks
                .iter()
                .enumerate()
                .filter(|(b, _)| !ray_entries.contains(b) && !ray_skipped.contains(b))
                .flat_map(|(_, blk)| &blk.insts)
        };
        let writes_uavs = insts().any(|i| {
            matches!(i.fields, Fields::Image { .. } | Fields::Buffer { .. })
                && (i.name().contains("store") || i.name().contains("atomic"))
        });
        let mut console_lanes = false;
        // LDS accesses get a group barrier each (a console wave split in two host waves)
        let mut split_lds = false;
        // with `split_lds`, LDS accesses in lane branches: the blocks every lane runs, and
        // where the host waves meet around those branches (`lds_meetings`)
        let mut lds_meet: Option<(Vec<bool>, Vec<(bool, bool)>)> = None;
        // a console wave64 program in two host waves of 32 (`exchange`)
        let mut exchange: Option<(u32, bool, Vec<bool>)> = None;
        // a console wave64 program lowered to 32-lane host waves
        let mut split_wave = false;
        // a console wave64 program in host waves of 32: the LDS dword of `wave_base`'s counter
        let mut halves: Option<u32> = None;
        if let StageIo::Cs(cs) = x.native.io {
            s.threads = Some(cs.threads);
            s.lds_dwords = if dead_bvh_lds { 0 } else { cs.lds_bytes() / 4 };
            // Code reading other lanes needs the console's wave size and
            // lane order; so do lane masks read as numbers, and LDS shared
            // within one wave, where the console compiler leaves out barriers.
            console_lanes = live_insts().any(|i| {
                let n = i.name();
                n.starts_with("ds_swizzle")
                    || n.contains("permute")
                    || n.starts_with("v_permlane")
                    || n.starts_with("v_mbcnt")
                    || matches!(n, "v_readlane_b32" | "v_writelane_b32")
                    || matches!(&i.fields, Fields::Valu(v) if v.dpp.is_some())
                    || reads_mask_as_data(x.st, i)
            }) || lane_constant_masks(x.st)
                // (a branch the wave takes together asks the wave)
                || !x.st.wide.is_empty();
            let mut wave = if x.native.wave64 { 64 } else { 32 };
            let group = cs.threads.iter().product::<u32>();
            let one_wave = group <= wave;
            // On AMD RDNA, a Wave64 shader with a lifted `AnyHit` loop — or any eligible
            // compute shader under opt-in `VICTORY_RDNA_WAVE32=1|2` — prefers Wave32 via
            // the exact barrier-free paths only (`!crosses` in mode 1, plus `wave_local`
            // idiom under `with_local_waves` in mode 2 / AnyHit); never `split_lds`, LDS
            // exchange, or `LOCAL_ANY`. If exact Wave32 does not apply, keep Wave64 cleanly.
            let lds_safe_w32 = s.lds_dwords == 0
                || group <= 32
                || (crate::emit::rdna_opt_on() && lds_barrier_safe(p, x.st, group));
            let rdna_mode = crate::emit::rdna_wave32();
            let rdna_anyhit_wave32 =
                host_rdna() != 0 && x.native.wave64 && has_anyhit_loop && host_max_wave() != 32;
            let rdna_compute_wave32 = host_rdna() != 0
                && x.native.wave64
                && rdna_mode != 0
                && host_max_wave() != 32
                && lds_safe_w32;
            let rdna_wave32 = rdna_anyhit_wave32 || rdna_compute_wave32;
            let rdna_allow_local = rdna_anyhit_wave32 || (rdna_compute_wave32 && rdna_mode >= 2);
            // A host whose waves are at most 32 lanes (NVIDIA) refuses `WaveSize(64)`. A console
            // wave64 program whose cross-lane code stays inside 32-lane halves – DPP rows,
            // `ds_swizzle`, `v_permlane16` / `v_permlanex16`, which the ISA confines there – runs
            // exactly in waves of 32: the thread relabelling makes each host wave one half of a
            // console wave (lanes 32k..32k+31). Not when it crosses halves (`v_mbcnt`,
            // `v_readlane`, `v_writelane`, `ds_(b)permute`, masks as numbers or lane-constant
            // masks), nor when LDS may be shared within the console wave without barriers (a
            // group over 32 threads with LDS): those still need 64-lane waves.
            if wave == 64
                && (host_max_wave() == 32 || rdna_wave32)
                && (console_lanes || one_wave && s.lds_dwords > 0)
            {
                let crosses = live_insts().any(|i| {
                    let n = i.name();
                    n.starts_with("v_mbcnt")
                        || matches!(n, "v_readlane_b32" | "v_writelane_b32")
                        || n.starts_with("ds_permute")
                        || n.starts_with("ds_bpermute")
                        || reads_mask_as_data(x.st, i)
                }) || lane_constant_masks(x.st)
                    || !x.st.wide.is_empty();
                if !crosses && lds_safe_w32 {
                    wave = 32;
                } else if rdna_wave32 {
                    // Never emit exchange, split_lds barriers, or LOCAL_ANY on RDNA: engage
                    // Wave32 only when `emit` verified `wave_local` and invoked `with_local_waves`.
                    if rdna_allow_local && LOCAL_WAVES.get() && !LOCAL_ANY.get() && lds_safe_w32 {
                        wave = 32;
                        exchange = Some((s.lds_dwords, group <= 32, vec![false; p.blocks.len()]));
                    }
                } else {
                    // (Groups of several console waves too: each console wave is two host
                    // waves, which exchange through their own pair of dwords.)
                    // LDS the console shares within its one wave without barriers: split into
                    // two waves of 32, a group barrier before every LDS access keeps their order
                    // – where every thread of the group gets there (no lane branch around it,
                    // no guard), else a barrier would hang the group
                    let lds = |i: &Inst| {
                        matches!(i.fields, Fields::Ds { .. })
                            && !(i.name().starts_with("ds_swizzle") || i.name().contains("permute"))
                    };
                    if let Some(all) = all_lane_blocks(x.st) {
                        let ok = p.blocks.iter().enumerate().all(|(b, blk)| {
                            blk.insts.iter().all(|inst| {
                                !lds(inst) || all.get(b).copied().unwrap_or(false)
                            })
                        });
                        let mut lds_ok = !(s.lds_dwords > 0 && group > 32) || ok;
                        if !lds_ok && let Some(meet) = lds_meetings(p, x.st, &all) {
                            lds_meet = Some((all.clone(), meet));
                            lds_ok = true;
                        }
                        if !lds_ok {
                            // (the blocks whose LDS accesses not every lane runs: with the
                            // branches around them taken wave-wide they get their barriers)
                            for (b, blk) in p.blocks.iter().enumerate() {
                                if !all.get(b).copied().unwrap_or(false) && blk.insts.iter().any(lds) {
                                    need(b);
                                }
                            }
                        }
                        if lds_ok {
                            wave = 32;
                            split_lds = s.lds_dwords > 0 && group > 32;
                            if crosses {
                                // lanes 32..63 are the other host wave: masks, lane reads and lane
                                // numbers go through two exchange dwords past the program's LDS
                                exchange = Some((s.lds_dwords, group <= 32, all));
                                s.lds_dwords += 2 * group.div_ceil(64);
                            }
                        }
                    }
                }
                // `VICTORY_WAVE_WHY=1`: why a program keeps 64-lane waves (one line per reason)
                if wave == 64 && std::env::var_os("VICTORY_WAVE_WHY").is_some() {
                    let mut why: Vec<&str> = Vec::new();
                    for i in live_insts() {
                        let n = i.name();
                        let r = if n.starts_with("v_mbcnt") {
                            "v_mbcnt"
                        } else if n == "v_readlane_b32" {
                            "v_readlane"
                        } else if n == "v_writelane_b32" {
                            "v_writelane"
                        } else if n.starts_with("ds_permute") || n.starts_with("ds_bpermute") {
                            "ds_(b)permute"
                        } else if reads_mask_as_data(x.st, i) {
                            "mask as data"
                        } else {
                            continue;
                        };
                        if !why.contains(&r) {
                            why.push(r);
                        }
                    }
                    if lane_constant_masks(x.st) {
                        why.push("lane-constant mask");
                    }
                    if s.lds_dwords > 0 && group > 32 {
                        why.push("LDS in a group over 32");
                        match all_lane_blocks(x.st) {
                            None => why.push("an indirect exit"),
                            Some(all) if lds_meetings(p, x.st, &all).is_none() => {
                                why.push("an LDS read and write in one lane-branch region")
                            }
                            Some(_) => {}
                        }
                    }
                    why.sort_unstable();
                    eprintln!("WAVE64-WHY group={group} lds={} [{}]", s.lds_dwords > 0, why.join(", "));
                }
            }
            if wave == 32 && x.native.wave64 && (console_lanes || one_wave && s.lds_dwords > 0) {
                split_wave = true;
                // AMD RDNA assigns consecutive `flattenedThreadIdInGroup` lanes to each
                // Wave32, so no LDS counter + barrier + atomic prologue (`wave_base`) is needed.
                if !(host_rdna() != 0 && crate::emit::rdna_opt_on()) {
                    // console threads go to host waves in the order the waves take them (`wave_base`)
                    halves = Some(s.lds_dwords);
                    s.lds_dwords += 1;
                }
            }
            if console_lanes || one_wave && s.lds_dwords > 0 {
                s.wave_size = Some(wave);
            } else if rdna_wave32 {
                s.wave_size = Some(32);
            }
        }
        // The title's barriers a thread of the group may never reach, which
        // leaves the others waiting on the host: those in blocks some lanes
        // do not run, and all of them in a program with a loop closed by a
        // plain jump (a lane still in it at the iteration limit leaves the
        // program there, `abort_block`).
        let fence_only: HashSet<usize> = if crate::emit::group_sync() == 1
            && insts().any(|i| i.name() == "s_barrier")
        {
            let order = crate::ir::reverse_postorder(&p.blocks);
            let mut place = vec![usize::MAX; p.blocks.len()];
            for (n, &b) in order.iter().enumerate() {
                place[b] = n;
            }
            let back = |from: usize, to: usize| {
                let at = |b: usize| place.get(b).copied().unwrap_or(usize::MAX);
                at(from) != usize::MAX && at(to) <= at(from)
            };
            let cut_short = x
                .st
                .exits
                .iter()
                .enumerate()
                .any(|(b, e)| matches!(*e, LaneExit::Jump(t) if back(b, t)));
            let all = all_lane_blocks(x.st);
            (0..p.blocks.len())
                .filter(|&b| p.blocks[b].insts.iter().any(|i| i.name() == "s_barrier"))
                .filter(|&b| {
                    cut_short
                        || all
                            .as_ref()
                            .is_none_or(|all| !all.get(b).copied().unwrap_or(false))
                })
                .collect()
        } else {
            HashSet::new()
        };
        let mut no_barrier = HashSet::new();
        if let StageIo::Ms(ms) = &x.native.io {
            s.prims = x.prims.clone();
            s.threads = Some([ms.threads, 1, 1]);
            s.lds_dwords = ms.lds_bytes.div_ceil(4);
            s.mesh = Some(crate::emit::shader::Mesh {
                max_vertices: ms.max_vertices,
                max_primitives: ms.max_primitives,
                topology: ms.topology,
            });
            // Barriers order the lanes' LDS accesses; the console's
            // allocation request needs them too, but the host does not. One
            // lane sends that request, and what it dominates (the path for
            // counts out of range) runs in that lane alone, so its barrier
            // would hang the host.
            let order = crate::ir::reverse_postorder(&p.blocks);
            let mut index = vec![usize::MAX; p.blocks.len()];
            for (n, &b) in order.iter().enumerate() {
                index[b] = n;
            }
            let idom = crate::ir::idoms(&p.blocks, &order, &index);
            let alloc: Vec<usize> = (0..p.blocks.len())
                .filter(|&b| {
                    p.blocks[b].insts.iter().any(|i| {
                        i.name() == "s_sendmsg"
                            && matches!(i.fields, Fields::Sopp { imm } if imm & 0xF == GS_ALLOC_REQ)
                    })
                })
                .collect();
            for &b in &order {
                let mut d = b;
                let dominated = loop {
                    if alloc.contains(&d) {
                        break true;
                    }
                    if idom[d] == d || idom[d] == usize::MAX {
                        break false;
                    }
                    d = idom[d];
                };
                if ms.lds_bytes == 0 || dominated {
                    no_barrier.insert(b);
                }
            }
        }
        let entry = s.entry;
        Lower {
            s,
            x,
            bad,
            lane_fail: HashMap::new(),
            vals: HashMap::new(),
            floats: HashMap::new(),
            fp16_halves: HashMap::new(),
            block: vec![None; p.blocks.len()],
            cur: 0,
            body_entry: entry,
            partial_active: None,
            bools: HashMap::new(),
            lane_bits: HashMap::new(),
            phi_at,
            mask_phis: HashMap::new(),
            pending_masks: Vec::new(),
            data_phis: Vec::new(),
            read_phis: HashSet::new(),
            stale: HashSet::new(),
            coherent: HashSet::new(),
            root_copy: None,
            page_there: None,
            ordered: if x.native.stage == HwStage::Ps {
                ordered_section(p)
            } else {
                HashSet::new()
            },
            params: x.res.params.iter().map(|&(v, p, d)| (v, (p, d))).collect(),
            user_data: None,
            user_reads: BTreeMap::new(),
            half_views: Default::default(),
            halves_only: Default::default(),
            samplers: Vec::new(),
            descriptors: x
                .res
                .descriptors
                .iter()
                .map(|d| ((d.site, d.role == Role::Sampler), &d.source))
                .collect(),
            scalar,
            exports: x.io.exports.iter().map(|e| (e.site, e)).collect(),
            interps: {
                let mut m: HashMap<Site, &Interp> = x.io.interps.iter().map(|(s, i)| (*s, i)).collect();
                // A first half whose result is also read as data (an f16 second half keeps
                // the other half of its dst, PS_DeferredTextured): evaluated as the pair it
                // starts. Approximate for those other bits (P0 + i P10 on the console); a
                // first half only the second half reads is gone before lowering.
                // Only in the second translation of a program the first
                // one refused for it ([`with_first_half_pairs`]).
                if FIRST_HALF_PAIRS.get() && std::env::var_os("VICTORY_FIRST_HALF").is_none_or(|v| v != "0") {
                    for (_, i) in &x.io.interps {
                        if let Interp::Interpolated { first, .. } = i {
                            for s in first {
                                m.entry(*s).or_insert(i);
                            }
                        }
                    }
                }
                m
            },
            handles: HashMap::new(),
            strides: HashMap::new(),
            edges: HashMap::new(),
            exported: vec![false; p.blocks.len()],
            rpo: vec![usize::MAX; p.blocks.len()],
            idom: vec![usize::MAX; p.blocks.len()],
            tail: vec![None; p.blocks.len()],
            writes_uavs,
            barrier_modes: HashMap::new(),
            #[cfg(test)]
            emitted_barriers: Vec::new(),
            div_scale_vals: HashSet::new(),
            #[cfg(test)]
            arcp_fdivs: 0,
            #[cfg(test)]
            collapsed_fdivs: 0,
            src0: None,
            console_lanes,
            split_lds,
            lds_meet,
            local: exchange.is_some() && LOCAL_WAVES.get(),
            local_ok: false,
            local_any: LOCAL_ANY.get(),
            uniform: match &exchange {
                Some((_, false, all)) if !LOCAL_WAVES.get() => {
                    lane_uniform(p, x.st, all, split_lds && crate::emit::group_sync() != 0)
                }
                _ => HashSet::new(),
            },
            own_bits: match &exchange {
                Some((_, false, _)) if !LOCAL_WAVES.get() && own_bits_on() => {
                    crate::emit::own_bits::find(p, x.st, std::env::var_os("VICTORY_WAVE_WHY").is_some())
                }
                _ => Default::default(),
            },
            exchange,
            clane: None,
            pair: None,
            split_wave,
            halves,
            wave_base: None,
            needs_heap_buffers: false,
            flat: None,
            mesh_alloc_plan: None,
            mesh_counts: None,
            no_barrier,
            fence_only,
            half_outputs: half_outputs(&x.native.io, &x.outputs),
            mask_data: match x.native.stage {
                HwStage::Cs => MaskData::Console,
                HwStage::Ps | HwStage::Vs => MaskData::Host,
                _ => MaskData::None,
            },
            mask_ok: false,
            ballots: HashMap::new(),
            balloting: HashSet::new(),
            def_block: p
                .blocks
                .iter()
                .enumerate()
                .flat_map(|(b, block)| {
                    block
                        .insts
                        .iter()
                        .flat_map(move |i| i.writes.iter().map(move |w| (w.1, b)))
                        .chain(block.phis.iter().map(move |phi| (phi.value, b)))
                })
                .collect(),
            cur_ir: 0,
            sections: HashMap::new(),
            section_out: HashSet::new(),
            code_table: None,
            counters: HashMap::new(),
            abort: None,
            tlas_root_loads: HashSet::new(),
            ray_meta_loads: HashMap::new(),
            ray_loops,
            ray_entries,
            ray_skipped,
            dead_lds_writes: dead_lds_writes.unwrap_or_default(),
            has_anyhit_loop,
            ray_queries: Vec::new(),
            ray_anyhit_blocks: HashMap::new(),
            ray_anyhit_pass1: false,
            ray_fno_spec_p1: HashMap::new(),
            cand_meta_cache: HashMap::new(),
            ray_group_entries: Vec::new(),
            ray_group_tlas_load: Vec::new(),
            ray_group_tlas_slot: Vec::new(),
            ray_group_early_slots: Vec::new(),
            ray_loop_tlas_load: Vec::new(),
            ray_meta_owner: HashMap::new(),
            two_pass_post: HashMap::new(),
            committed_meta_cache: HashMap::new(),
            committed_normal_cache: HashMap::new(),
            direct_normal_fetch: HashMap::new(),
            direct_normal_dead: HashSet::new(),
            direct_normal_out: HashMap::new(),
            direct_normal_vals: HashMap::new(),
            mirror_tlas_handles: HashMap::new(),
            cand_inputs: HashMap::new(),
            cand_cache: HashMap::new(),
            cand_ir_cache: HashMap::new(),
        }
    }
}
