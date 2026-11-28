impl Batch {
    fn add(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        let end = address + len;
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        if self.ahead.get(&key).is_some_and(|&(from, to)| from <= address && end <= to) {
            return;
        }
        match self.index.get(&key) {
            Some(&at) => {
                let r = &mut self.refreshes[at];
                (r.1, r.2) = (r.1.min(address), r.2.max(end));
            }
            None => {
                self.index.insert(key, self.refreshes.len());
                self.refreshes.push((shadow.clone(), address, end));
            }
        }
    }

    /// Declares a shader write once per unique `(shadow, address, len)` in this
    /// submission, calling `shadow.writing` and recording it for `card_before`.
    fn note_gpu_write(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        if !self.declared_seen.insert((key, address, len)) {
            return;
        }
        shadow.writing(address, len);
        let i = *self.declared_places.entry(key).or_insert_with(|| {
            self.declared.push((shadow.clone(), Vec::new()));
            self.declared.len() - 1
        });
        self.declared[i].1.push((address, address + len));
    }

    /// Before shaders are given a range of `shadow`'s copy: its pending
    /// refresh is done, the others stay pending.
    fn flush_one(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) {
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        // From here on it is refreshed around what the shaders write. (What
        // is in front of all the steps was, up to here.)
        if !self.front && !self.ahead.is_empty() {
            self.ahead.remove(&key);
        }
        if self.index.is_empty() {
            return;
        }
        let Some(at) = self.index.remove(&key) else {
            return;
        };
        let (shadow, from, to) = self.refreshes.swap_remove(at);
        // The last entry took its place.
        if let Some(moved) = self.refreshes.get(at) {
            self.index.insert(std::sync::Arc::as_ptr(&moved.0) as usize, at);
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        if !(crate::watch::light() && shadow.nothing_new(from, to - from)) {
            Self::update(&shadow, from, to);
        }
        #[cfg(feature = "diagnostics")]
        {
            let ns = started.elapsed().as_nanos() as u64;
            SPLIT[6].fetch_add(ns, Ordering::Relaxed);
            SPLIT[9].fetch_add(ns, Ordering::Relaxed);
            SPLIT[10].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Brings `[from, to)` of a copy up to date, timed.
    fn update(shadow: &crate::shadow::Shadow, from: usize, to: usize) {
        let started = std::time::Instant::now();
        let _one = crate::timeline::span("a copy's refresh");
        let copied = shadow.update(from, to - from);
        let us = started.elapsed().as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::range(from, to - from, us, 0);
        PREPARING[0].fetch_add(us, Ordering::Relaxed);
        PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
    }

    /// Parallel-flush variant of [`Batch::update`]: wall time is accounted once
    /// by the caller, avoiding per-span `Instant::now` and `PREPARING[0]` churn.
    fn update_parallel(shadow: &crate::shadow::Shadow, from: usize, to: usize) {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let _one = crate::timeline::span("a copy's refresh");
        let copied = shadow.update(from, to - from);
        #[cfg(feature = "diagnostics")]
        crate::copystat::range(from, to - from, started.elapsed().as_micros() as u64, 0);
        if copied != 0 {
            PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
        }
    }

    /// Whether `staging` is still to be refreshed in this submission (and
    /// notes it refreshed along with its title-memory span).
    fn texture_due<T: TextureSpan>(&mut self, staging: &std::sync::Arc<T>) -> bool {
        let key = std::sync::Arc::as_ptr(staging) as usize;
        if self.textures.contains_key(&key) {
            return false;
        }
        self.textures.insert(key, staging.title_span());
        true
    }

    /// Queues a deferred upload fill and updates the pending source bounding box.
    #[inline]
    fn push_fill(&mut self, dst: usize, src: usize, len: usize) {
        if self.fills.is_empty() {
            self.fills_lo = src;
            self.fills_hi = src.saturating_add(len);
        } else {
            self.fills_lo = self.fills_lo.min(src);
            self.fills_hi = self.fills_hi.max(src.saturating_add(len));
        }
        self.fills.push((dst, src, len));
    }

    /// Flushes queued `fills` only if any fill reads from `[dst, end)`.
    fn fill_overlapping(&mut self, dst: usize, end: usize) {
        if self.fills.is_empty() || dst >= end || self.fills_hi <= dst || self.fills_lo >= end {
            return;
        }
        if self.fills.iter().any(|&(_, src, len)| src < end && src.saturating_add(len) > dst) {
            self.fill();
        }
    }

    /// Before a step that writes a known title range `[dst, end)`: flushes and
    /// invalidates only the pending refreshes, front spans, and textures whose
    /// title memory actually overlaps `[dst, end)`.
    fn title_written_range(&mut self, dst: usize, end: usize) {
        if dst >= end {
            return;
        }
        if !self.due_textures.is_empty()
            && self.due_textures.iter().any(|s| {
                let (at, len) = s.memory();
                at < end && at.saturating_add(len) > dst
            })
        {
            self.check_textures();
        }
        if !self.due.is_empty()
            && self.due.iter().any(|s| {
                let (at, len) = s.memory();
                at < end && at.saturating_add(len) > dst
            })
        {
            self.refresh_textures();
        }
        if !self.textures.is_empty() {
            self.textures.retain(|_, &mut (at, to)| to <= dst || at >= end);
        }
        if !self.refreshes.is_empty() {
            let overlapping: Vec<std::sync::Arc<crate::shadow::Shadow>> = self
                .refreshes
                .iter()
                .filter(|(_, from, to)| *from < end && *to > dst)
                .map(|(shadow, _, _)| shadow.clone())
                .collect();
            for shadow in overlapping {
                self.flush_one(&shadow);
            }
        }
        if !self.ahead_omitted.is_empty() {
            if touches(&self.ahead_omitted, dst, end) {
                self.front_intact = false;
                self.ahead_omitted.clear();
            }
        } else if !self.ahead.is_empty() {
            let before = self.ahead.len();
            self.ahead.retain(|_, &mut (from, to)| to <= dst || from >= end);
            if self.ahead.len() < before {
                self.front_intact = false;
            }
        }
    }

    /// Before a step that writes title memory: pending refreshes are done
    /// first, and textures are checked again after it.
    fn title_written(&mut self) {
        self.check_textures();
        self.flush();
        self.ahead.clear();
        self.ahead_omitted.clear();
        self.front_intact = false;
        self.textures.clear();
    }

    /// Finishes [`Batch::refresh_front`] using the pre-joined [`PreparedFront`]
    /// from the fused `watch::once()` planning pass. Re-validates clean-skipped
    /// spans after `watch::ask_once` so any newly dirtied bucket falls back cleanly
    /// to per-list `Step::Refresh` without ever dropping a write.
    fn refresh_front_prepared(&mut self, mut front: PreparedFront) -> Vec<bool> {
        let planning = crate::timeline::span("refreshes in front: the spans");
        let mut due = Vec::new();
        for staging in front.textures {
            if self.texture_due(&staging) {
                due.push(staging);
            }
        }
        let post_changes = crate::watch::changes();
        let post_port_epoch = crate::port::epoch();
        let changes_stable = post_changes.is_multiple_of(2);
        let mut still_skipped: Vec<(usize, usize, usize)> = Vec::with_capacity(front.skipped.len());
        for s in &front.skipped {
            if s.needs_post_ask_recheck {
                let still_clean = changes_stable
                    && s.verified_changes == post_changes
                    && s.verified_port_epoch == post_port_epoch
                    && s.verified_epoch >= crate::watch::range_write_epoch(s.from, s.to);
                if !still_clean {
                    if s.runs_mask == u64::MAX {
                        front.covered.fill(false);
                    } else {
                        let mut mask = s.runs_mask;
                        while mask != 0 {
                            let idx = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            if let Some(c) = front.covered.get_mut(idx) {
                                *c = false;
                            }
                        }
                    }
                    evict_clean_span(s.shadow_id, s.from, s.to);
                    continue;
                }
            }
            still_skipped.push((s.key, s.from, s.to));
        }
        let all_covered = front.covered.iter().all(|&c| c);
        self.refresh_spans(
            front.spans,
            &still_skipped,
            front.has_title_writes,
            due,
            all_covered,
            planning,
        );
        front.covered
    }

    /// Before the steps of `runs` ([`refresh_front`]), a new part of the
    /// submission beginning at each of `parts`. Returns per-list flags
    /// indicating whether every `Step::Refresh` in that list was covered.
    fn refresh_front(&mut self, runs: &[&HostList], parts: &[usize]) -> Vec<bool> {
        let (front, _, _) = plan_and_join_fronts(runs, parts, wide_textures(), false);
        self.refresh_front_prepared(front)
    }

    /// Filters `spans` down to the indices that may have new writes in the
    /// journal, grouping spans by 64 MiB journal piece (`from >> 26`) so
    /// `JournalScan`'s 1-shard read lock stays hot across consecutive spans,
    /// then orders dirty indices largest-span-first so heavy copies start first.
    fn dirty_span_indices(
        spans: &[(std::sync::Arc<crate::shadow::Shadow>, usize, usize)],
        parallel: bool,
    ) -> Vec<usize> {
        if spans.is_empty() {
            return Vec::new();
        }
        const SORT_MIN: usize = 16;
        let scan_slice = |offset: usize, slice: &[(std::sync::Arc<crate::shadow::Shadow>, usize, usize)]| -> Vec<usize> {
            let mut out = Vec::new();
            let j = crate::watch::journal_read();
            let mut scan = j.scan();
            if slice.len() < SORT_MIN {
                for (i, (shadow, from, to)) in slice.iter().enumerate() {
                    if !shadow.nothing_new_with_scan(&mut scan, *from, *to - *from) {
                        out.push(offset + i);
                    }
                }
            } else {
                thread_local! {
                    static ORDER: std::cell::RefCell<Vec<(usize, u32)>> = const { std::cell::RefCell::new(Vec::new()) };
                }
                ORDER.with_borrow_mut(|order| {
                    order.clear();
                    order.extend(slice.iter().enumerate().map(|(i, &(_, from, _))| (from >> 26, i as u32)));
                    order.sort_unstable_by_key(|&(piece, _)| piece);
                    for &(_, i) in order.iter() {
                        let i = i as usize;
                        let (shadow, from, to) = &slice[i];
                        if !shadow.nothing_new_with_scan(&mut scan, *from, *to - *from) {
                            out.push(offset + i);
                        }
                    }
                });
            }
            out
        };
        let mut dirty = if parallel {
            let workers = crate::shadow::wide_worker_count();
            let chunks = workers.min(spans.len().div_ceil(128)).max(1);
            let chunk_len = spans.len().div_ceil(chunks);
            let buckets: Vec<std::sync::Mutex<Vec<usize>>> =
                (0..chunks).map(|_| std::sync::Mutex::new(Vec::new())).collect();
            crate::shadow::wide_each(chunks, |c| {
                let start = c * chunk_len;
                let end = (start + chunk_len).min(spans.len());
                if start < end {
                    let local = scan_slice(start, &spans[start..end]);
                    if !local.is_empty() {
                        *buckets[c].lock().unwrap_or_else(|e| e.into_inner()) = local;
                    }
                }
            });
            let mut parts: Vec<Vec<usize>> = buckets
                .into_iter()
                .map(|b| b.into_inner().unwrap_or_else(|e| e.into_inner()))
                .collect();
            if parts.len() == 1 {
                parts.pop().unwrap()
            } else {
                let total: usize = parts.iter().map(Vec::len).sum();
                let mut all = Vec::with_capacity(total);
                for p in parts {
                    all.extend(p);
                }
                all
            }
        } else {
            scan_slice(0, spans)
        };
        if dirty.len() > 1 {
            dirty.sort_unstable_by(|&a, &b| {
                spans[b]
                    .2
                    .saturating_sub(spans[b].1)
                    .cmp(&spans[a].2.saturating_sub(spans[a].1))
            });
        }
        dirty
    }

    /// The rest of [`Batch::refresh_front`]: `spans` brought up to date in
    /// front, and the textures `due`.
    fn refresh_spans(
        &mut self,
        spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
        skipped: &[(usize, usize, usize)],
        has_title_writes: bool,
        due: Vec<std::sync::Arc<crate::texture::Staging>>,
        all_covered: bool,
        planning: crate::timeline::Span,
    ) {
        planning.end();
        self.front = true;
        self.front_intact = true;
        // When every list in `runs` is `front_covered`, `run_deferred` skips
        // `Step::Refresh` while `front_intact` holds; store sorted disjoint
        // intervals only when title writes exist so `title_written_range` clears
        // `front_intact` on true overlaps (`CPU-12`) without sorting on pure-read submits.
        self.ahead_omitted.clear();
        if all_covered {
            if has_title_writes && (!spans.is_empty() || !skipped.is_empty()) {
                join_ranges(
                    &mut self.ahead_omitted,
                    spans
                        .iter()
                        .map(|&(_, from, to)| (from, to))
                        .chain(skipped.iter().map(|&(_, from, to)| (from, to))),
                );
            }
        } else {
            self.ahead.reserve(spans.len() + skipped.len());
            for &(key, from, to) in skipped {
                self.ahead.insert(key, (from, to));
            }
            for (shadow, from, to) in &spans {
                self.ahead.insert(std::sync::Arc::as_ptr(shadow) as usize, (*from, *to));
            }
        }
        #[cfg(feature = "diagnostics")]
        {
            FLUSHES[0].fetch_add(1, Ordering::Relaxed);
            FLUSHES[1].fetch_add((spans.len() + skipped.len()) as u64, Ordering::Relaxed);
            FLUSHES[2].fetch_add(skipped.len() as u64, Ordering::Relaxed);
        }
        let _flush = crate::timeline::span("refreshes of copies");
        let started = std::time::Instant::now();
        let tex_before = PREPARING[2].load(Ordering::Relaxed);
        // Filter known-clean spans in piece/shard order first so dirty spans run
        // at 1-span granularity (largest first) across workers and clean flushes
        // never wake the worker pool.
        const FEW: usize = 96;
        let parallel_scan = spans.len() > FEW;
        let dirty = if !spans.is_empty() {
            let _known = crate::timeline::span("refreshes in front: those known to copy nothing");
            let scan_changes = crate::watch::changes();
            let scan_epoch = crate::watch::current_write_epoch();
            let scan_port_epoch = crate::port::epoch();
            let dirty = Self::dirty_span_indices(&spans, parallel_scan);
            if crate::watch::once() && scan_changes.is_multiple_of(2) && crate::watch::changes() == scan_changes {
                let mut is_dirty = vec![false; spans.len()];
                for &idx in &dirty {
                    is_dirty[idx] = true;
                }
                for (i, (shadow, from, to)) in spans.iter().enumerate() {
                    if !is_dirty[i]
                        && !shadow.in_place()
                        && !shadow.writes_pending()
                        && !shadow.written()
                        && !shadow.unwatched()
                    {
                        record_clean_span(shadow.id(), *from, *to, scan_epoch, scan_changes, scan_port_epoch);
                    }
                }
            }
            #[cfg(feature = "diagnostics")]
            {
                FLUSHES[2].fetch_add((spans.len() - dirty.len()) as u64, Ordering::Relaxed);
                if parallel_scan {
                    FLUSHES[3].fetch_add(spans.len() as u64, Ordering::Relaxed);
                } else if !due.is_empty() || !dirty.is_empty() {
                    FLUSHES[3].fetch_add(dirty.len() as u64, Ordering::Relaxed);
                }
            }
            dirty
        } else {
            Vec::new()
        };
        let ahead = dirty.len() > 1 && !crate::watch::once();
        if ahead {
            let ranges: Vec<(usize, usize)> =
                dirty.iter().map(|&idx| &spans[idx]).filter(|r| r.0.asked_ahead()).map(|r| (r.1, r.2)).collect();
            crate::watch::ask_ahead(&ranges);
        }
        if !due.is_empty() || !dirty.is_empty() {
            crate::shadow::wide_each(due.len() + dirty.len(), |i| {
                let Some(di) = i.checked_sub(due.len()) else {
                    due[i].refresh();
                    return;
                };
                let (shadow, from, to) = &spans[dirty[di]];
                Self::update_parallel(shadow, *from, *to);
            });
        }
        if ahead {
            crate::watch::ask_ahead_done();
        }
        // The time counted is the time it took, not the threads' sum.
        let took = started.elapsed().as_micros() as u64;
        let tex_summed = PREPARING[2].load(Ordering::Relaxed).saturating_sub(tex_before);
        PREPARING[2].fetch_sub(tex_summed, Ordering::Relaxed);
        PREPARING[0].fetch_add(took, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        SPLIT[6].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// Before the steps of `runs` ([`ahead_of_writes`]); copies and fills
    /// that `taken` names are not done on the CPU.
    fn refresh_ahead(&mut self, runs: &[&HostList], taken: impl Fn(&HostList, usize) -> bool) {
        let mut copies: ByCopy<std::sync::Arc<crate::shadow::Shadow>> = ByCopy::default();
        let mut touches = Vec::new();
        'steps: for list in runs {
            for (i, step) in list.deferred().copies.iter().enumerate() {
                touches.push(match step {
                    Step::Refresh(shadow, at, len) => {
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        copies.entry(key).or_insert_with(|| shadow.clone());
                        Touch::Refresh(key, *at, *at + *len)
                    }
                    Step::GpuWrite(shadow, ..) => Touch::Write(std::sync::Arc::as_ptr(shadow) as usize),
                    Step::Copy(..) if taken(list, i) => Touch::Nothing,
                    Step::Copy(..) | Step::Run(_) | Step::Placed(_) => break 'steps,
                    _ => Touch::Nothing,
                });
            }
        }
        let due: Vec<_> = written_spans(touches.into_iter())
            .into_iter()
            .filter_map(|(key, from, to)| Some((copies.get(&key)?.clone(), from, to)))
            .collect();
        self.ahead.reserve(due.len());
        for (shadow, from, to) in &due {
            self.ahead.insert(std::sync::Arc::as_ptr(shadow) as usize, (*from, *to));
        }
        #[cfg(feature = "diagnostics")]
        let began = std::time::Instant::now();
        let started = std::time::Instant::now();
        if !due.is_empty() {
            let dirty = Self::dirty_span_indices(&due, due.len() > 512);
            crate::shadow::wide_each(dirty.len(), |di| {
                let (shadow, from, to) = &due[dirty[di]];
                Self::update_parallel(shadow, *from, *to);
            });
        }
        PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            let ns = began.elapsed().as_nanos() as u64;
            SPLIT[6].fetch_add(ns, Ordering::Relaxed);
            SPLIT[9].fetch_add(ns, Ordering::Relaxed);
        }
    }

    /// The fills noted are done.
    fn fill(&mut self) {
        // Below this many the threads cost more than they save.
        const FEW: usize = 96;
        const PART: usize = 64;
        if self.fills.is_empty() {
            return;
        }
        self.fills_lo = usize::MAX;
        self.fills_hi = 0;
        let started = std::time::Instant::now();
        if self.fills.len() < FEW {
            for (dst, src, len) in self.fills.drain(..) {
                copy_mapped(dst as *mut u8, src as *const u8, len, false);
            }
        } else {
            let fills = std::mem::take(&mut self.fills);
            crate::shadow::wide_each(fills.len().div_ceil(PART), move |i| {
                for &(dst, src, len) in fills.iter().skip(i * PART).take(PART) {
                    copy_mapped(dst as *mut u8, src as *const u8, len, false);
                }
            });
        }
        let took = started.elapsed();
        PREPARING[0].fetch_add(took.as_micros() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        SPLIT[7].fetch_add(took.as_nanos() as u64, Ordering::Relaxed);
    }

    /// The textures due are brought up to date.
    fn refresh_textures(&mut self) {
        if self.due.len() < 2 || !wide_textures() {
            self.due.drain(..).for_each(|staging| staging.refresh());
            return;
        }
        let _textures = crate::timeline::span("textures brought up to date");
        // The time counted is the time it took, not the threads' sum.
        let started = std::time::Instant::now();
        let before = PREPARING[2].load(Ordering::Relaxed);
        let due = std::mem::take(&mut self.due);
        crate::shadow::wide_each(due.len(), move |i| due[i].refresh());
        let summed = PREPARING[2].load(Ordering::Relaxed).saturating_sub(before);
        PREPARING[2].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
    }

    /// With [`parallel_refresh`]: checks the textures due ([`Batch::due_textures`])
    /// on the helper threads (`crate::shadow::wide_run`, the submitting
    /// thread among them), all done before it returns. Each check takes
    /// its texture's own lock, the journal's for its asking, the runtime's
    /// mapping lock for reading (shared), and a buffer of its thread's own;
    /// the hashing and detiling run side by side. "textures N ms" counts
    /// the time it took, not the threads' sum.
    fn check_textures(&mut self) {
        if self.due_textures.is_empty() {
            return;
        }
        let due = std::mem::take(&mut self.due_textures);
        PARALLEL_CHECKS[0].fetch_add(1, Ordering::Relaxed);
        PARALLEL_CHECKS[1].fetch_add(due.len() as u64, Ordering::Relaxed);
        if due.len() < 2 {
            for staging in due {
                staging.refresh();
            }
            return;
        }
        let started = std::time::Instant::now();
        let before = PREPARING[2].load(Ordering::Relaxed);
        let jobs: Vec<Box<dyn FnOnce() + Send>> = due
            .into_iter()
            .map(|staging| Box::new(move || staging.refresh()) as Box<dyn FnOnce() + Send>)
            .collect();
        crate::shadow::wide_run(jobs);
        let summed = PREPARING[2].load(Ordering::Relaxed).saturating_sub(before);
        let wall = started.elapsed().as_micros() as u64;
        PREPARING[2].fetch_sub(summed.saturating_sub(wall), Ordering::Relaxed);
        PARALLEL_CHECKS[2].fetch_add(summed, Ordering::Relaxed);
        PARALLEL_CHECKS[3].fetch_add(wall, Ordering::Relaxed);
        let batches = PARALLEL_CHECKS[0].load(Ordering::Relaxed);
        if batches.is_multiple_of(1 << 14) {
            let [b, n, sum, w] = [0, 1, 2, 3].map(|i| PARALLEL_CHECKS[i].load(Ordering::Relaxed));
            tracing::info!(
                "texture checks side by side (VICTORY_PARALLEL_REFRESH) so far: {b} batches, {n} textures; the threads' sum {} ms, the time taken {} ms",
                sum / 1000,
                w / 1000
            );
        }
    }

    fn flush(&mut self) {
        self.check_textures();
        self.refresh_textures();
        self.index.clear();
        if self.refreshes.is_empty() {
            return;
        }
        #[cfg(feature = "diagnostics")]
        let (began, all) = (std::time::Instant::now(), self.refreshes.len());
        let _flush = crate::timeline::span("refreshes of copies");
        self.flush_all();
        #[cfg(feature = "diagnostics")]
        {
            SPLIT[6].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
            FLUSHES[0].fetch_add(1, Ordering::Relaxed);
            FLUSHES[1].fetch_add(all as u64, Ordering::Relaxed);
        }
    }

    fn flush_all(&mut self) {
        // Most of a flush's copies are as they were: they are told so here,
        // from what the submission's asking found, before anything is asked
        // and any thread woken. (Thousands of them, the heap's buffer views
        // once a frame: on the threads, below.)
        const FEW: usize = 512;
        let light = crate::watch::light();
        let refreshes = std::mem::take(&mut self.refreshes);
        let dirty: Option<Vec<usize>> = if light && (refreshes.len() <= FEW || wide_refresh()) {
            let started = std::time::Instant::now();
            let parallel = refreshes.len() > FEW && wide_refresh();
            let dirty = Self::dirty_span_indices(&refreshes, parallel);
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            FLUSHES[2].fetch_add((refreshes.len() - dirty.len()) as u64, Ordering::Relaxed);
            if dirty.is_empty() {
                return;
            }
            Some(dirty)
        } else {
            None
        };
        let count = dirty.as_ref().map_or(refreshes.len(), Vec::len);
        // One write-watch asking for the copies that lie close together,
        // not one per copy.
        let ahead = count > 1 && !crate::watch::once();
        if ahead {
            let started = std::time::Instant::now();
            let ranges: Vec<(usize, usize)> = match &dirty {
                Some(dirty) => dirty
                    .iter()
                    .map(|&idx| &refreshes[idx])
                    .filter(|r| r.0.asked_ahead())
                    .map(|r| (r.1, r.2))
                    .collect(),
                None => refreshes
                    .iter()
                    .filter(|r| r.0.asked_ahead())
                    .map(|r| (r.1, r.2))
                    .collect(),
            };
            crate::watch::ask_ahead(&ranges);
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        if wide_refresh() && count >= 4 {
            // Each copy on its own, several at a time: a copy's refresh
            // writes that copy and reads title memory, nothing of another's.
            // The time counted is the time it took, not the threads' sum.
            let started = std::time::Instant::now();
            #[cfg(feature = "diagnostics")]
            FLUSHES[3].fetch_add(
                if light && refreshes.len() > FEW { refreshes.len() } else { count } as u64,
                Ordering::Relaxed,
            );
            match &dirty {
                Some(dirty) => {
                    crate::shadow::wide_each(dirty.len(), |di| {
                        let (shadow, from, to) = &refreshes[dirty[di]];
                        Self::update_parallel(shadow, *from, *to);
                    });
                }
                None => {
                    crate::shadow::wide_each(refreshes.len(), |i| {
                        let (shadow, from, to) = &refreshes[i];
                        Self::update_parallel(shadow, *from, *to);
                    });
                }
            }
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        } else {
            match dirty {
                Some(dirty) => {
                    for idx in dirty {
                        let (shadow, from, to) = &refreshes[idx];
                        Self::update(shadow, *from, *to);
                    }
                }
                None => {
                    for (shadow, from, to) in refreshes {
                        Self::update(&shadow, from, to);
                    }
                }
            }
        }
        if ahead {
            crate::watch::ask_ahead_done();
        }
    }
}
