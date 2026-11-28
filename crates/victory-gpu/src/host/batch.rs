    use super::{Batch, RamBand, ram_band};
    use std::sync::Arc;

    #[test]
    fn ram_band_tracks_resident_and_commit_pressure() {
        const M: u64 = 1 << 20;
        // The measured local Series S baseline stayed calm (32 GB machine,
        // roughly 11 GB commit limit).
        assert_eq!(
            ram_band(RamBand::Calm, 3857 * M, 7500 * M, 15900 * M, 3962 * M, 32 * 1024 * M, 11 * 1024 * M),
            RamBand::Calm
        );
        // Private commit alone crosses the watch watermark.
        assert_eq!(
            ram_band(RamBand::Calm, 3857 * M, 8200 * M, 15900 * M, 3962 * M, 32 * 1024 * M, 11 * 1024 * M),
            RamBand::Watch
        );
        // The measured Series X commit failure was High.
        assert_eq!(
            ram_band(RamBand::Calm, 4452 * M, 10191 * M, 16047 * M, 154 * M, 32 * 1024 * M, 11 * 1024 * M),
            RamBand::High
        );
    }

    #[test]
    fn ram_band_exits_only_below_lower_watermarks() {
        const M: u64 = 1 << 20;
        assert_eq!(
            ram_band(RamBand::High, 4452 * M, 8900 * M, 16047 * M, 1200 * M, 32 * 1024 * M, 11 * 1024 * M),
            RamBand::Watch,
            "just under the entry mark does not drop straight to calm"
        );
        assert_eq!(
            ram_band(RamBand::Watch, 3857 * M, 6600 * M, 15900 * M, 3962 * M, 32 * 1024 * M, 11 * 1024 * M),
            RamBand::Calm,
            "all lower watermarks met"
        );
    }

    #[test]
    fn ram_band_does_not_toggle_below_the_entry_watermark() {
        const M: u64 = 1 << 20;
        let mut band = RamBand::Calm;
        for private in [7500 * M, 8200 * M, 8200 * M, 8200 * M] {
            band = ram_band(band, 3857 * M, private, 15900 * M, 3962 * M, 32 * 1024 * M, 11 * 1024 * M);
        }
        assert_eq!(band, RamBand::Watch);
        band = ram_band(band, 3857 * M, 7800 * M, 15900 * M, 3962 * M, 32 * 1024 * M, 11 * 1024 * M);
        assert_eq!(band, RamBand::Watch);
    }

    #[test]
    fn a_texture_is_checked_once_per_submission() {
        let mut batch = Batch::default();
        let (a, b) = (Arc::new([0u8; 16]), Arc::new([0u8; 16]));
        // The first list sampling each texture checks it ...
        assert!(batch.texture_due(&a));
        assert!(batch.texture_due(&b));
        // ... later lists of the same submission do not.
        assert!(!batch.texture_due(&a));
        assert!(!batch.texture_due(&a.clone()));
        assert!(!batch.texture_due(&b));
    }

    #[test]
    fn title_writes_make_textures_due_again() {
        let mut batch = Batch::default();
        let a = Arc::new(1u32);
        assert!(batch.texture_due(&a));
        assert!(!batch.texture_due(&a));
        // A copy into title memory or work that may write it may have
        // changed the texture's memory.
        batch.title_written();
        assert!(batch.texture_due(&a));
        assert!(!batch.texture_due(&a));
        // A fresh submission starts over.
        let mut next = Batch::default();
        assert!(next.texture_due(&a));
    }

    /// The hashing a submission does for textures in physical-page memory,
    /// with every list checking the textures it samples (before) and with
    /// each checked once (after). Run with
    /// `cargo test --release -p victory-gpu -- --ignored --nocapture texture_checks`.
    #[test]
    #[ignore = "benchmark"]
    fn texture_checks_per_submission() {
        const TEXTURES: usize = 48;
        const SIZE: usize = 4 << 20;
        const LISTS: usize = 12;
        let textures: Vec<Arc<Vec<u8>>> = (0..TEXTURES)
            .map(|t| Arc::new((0..SIZE).map(|i| (i * 31 + t) as u8).collect()))
            .collect();
        let submit = |dedupe: bool| {
            let mut batch = Batch::default();
            let mut hashed = 0usize;
            let started = std::time::Instant::now();
            for _ in 0..LISTS {
                for t in &textures {
                    if !dedupe || batch.texture_due(t) {
                        std::hint::black_box(blake3::hash(t));
                        hashed += 1;
                    }
                }
            }
            (started.elapsed(), hashed)
        };
        submit(false); // warm up
        let (before, n_before) = submit(false);
        let (after, n_after) = submit(true);
        assert_eq!((n_before, n_after), (TEXTURES * LISTS, TEXTURES));
        println!(
            "{LISTS} lists sampling {TEXTURES} textures of {} MiB: \
             before {n_before} hashes in {before:?}, after {n_after} in {after:?} ({:.1}x)",
            SIZE >> 20,
            before.as_secs_f64() / after.as_secs_f64()
        );
    }

    #[test]
    fn vram_idle_ms_scales_with_pressure() {
        let vram_idle_ms = |memory| super::vram_idle_for(memory, false);
        let keeps = |memory| super::vram_idle_for(memory, true);
        let gib = 1024 * 1024 * 1024;
        assert_eq!(keeps(Some([100, 67, 0, 0])), 600_000);
        assert_eq!(keeps(Some([100, 68, 0, 0])), 30_000);
        assert_eq!(keeps(Some([100, 75, 0, 0])), 2_500);
        assert_eq!(keeps(Some([100, 85, 0, 0])), 1_000);
        assert_eq!(keeps(None), 5_000);
        // Normal (< 75%)
        assert_eq!(vram_idle_ms(Some([10 * gib, 0, 0, 0])), 5_000);
        assert_eq!(vram_idle_ms(Some([10 * gib, 7 * gib, 0, 0])), 5_000);
        assert_eq!(vram_idle_ms(Some([100, 74, 0, 0])), 5_000);
        // Moderate (75%..85%)
        assert_eq!(vram_idle_ms(Some([100, 75, 0, 0])), 2_500);
        assert_eq!(vram_idle_ms(Some([100, 84, 0, 0])), 2_500);
        // High (>= 85%, including over-budget)
        assert_eq!(vram_idle_ms(Some([100, 85, 0, 0])), 1_000);
        assert_eq!(vram_idle_ms(Some([10 * gib, 12 * gib, 0, 0])), 1_000);
        // Missing or zero budget falls back to normal
        assert_eq!(vram_idle_ms(None), 5_000);
        assert_eq!(vram_idle_ms(Some([0, 100, 0, 0])), 5_000);
    }

    #[test]
    fn textures_are_kept_while_the_card_has_room() {
        use super::vram_keep;
        let gib = 1 << 30;
        assert_eq!(vram_keep(100 * gib, 85 * gib).0, 600_000);
        // 86%..90%: idle 5s, enough to come down to 84%.
        assert_eq!(vram_keep(100 * gib, 86 * gib), (5_000, 2 * gib));
        assert_eq!(vram_keep(100 * gib, 89 * gib), (5_000, 5 * gib));
        // >= 90%: short 1.5s, enough to come down to 84%.
        assert_eq!(vram_keep(100 * gib, 90 * gib), (1_500, 6 * gib));
        assert_eq!(vram_keep(100 * gib, 120 * gib), (1_500, 36 * gib));
        assert_eq!(vram_keep(0, 7).0, 5_000);
    }

    #[test]
    fn ram_idle_ms_scales_with_pressure() {
        let ram_idle_ms = |avail| super::ram_idle_for(avail, false);
        assert_eq!(super::ram_idle_for(Some(12 << 30), true), 300_000);
        assert_eq!(super::ram_idle_for(Some((12 << 30) - 1), true), 10_000);
        assert_eq!(super::ram_idle_for(None, true), 10_000);
        let gib = 1024 * 1024 * 1024;
        // Normal (>= 4 GiB)
        assert_eq!(ram_idle_ms(Some(8 * gib)), 10_000);
        assert_eq!(ram_idle_ms(Some(4 * gib)), 10_000);
        // Moderate (2 GiB..4 GiB)
        assert_eq!(ram_idle_ms(Some(4 * gib - 1)), 5_000);
        assert_eq!(ram_idle_ms(Some(2 * gib)), 5_000);
        // High (< 2 GiB)
        assert_eq!(ram_idle_ms(Some(2 * gib - 1)), 2_000);
        assert_eq!(ram_idle_ms(Some(0)), 2_000);
        // Missing falls back to normal
        assert_eq!(ram_idle_ms(None), 10_000);
    }

    #[test]
    fn allocator_pool_caps_trim_under_ram_pressure() {
        const GIB: u64 = 1 << 30;
        // Defaults pair with late_most=512 and honor explicit env overrides.
        assert_eq!(super::resolve_base_allocator_caps(None, None, true), (384, 96));
        assert_eq!(super::resolve_base_allocator_caps(None, None, false), (512, 128));
        assert_eq!(super::resolve_base_allocator_caps(Some("96"), None, true), (96, 48));
        assert_eq!(super::resolve_base_allocator_caps(Some("96"), Some("24"), true), (96, 24));
        assert_eq!(super::resolve_base_allocator_caps(Some("0"), None, true), (0, 0));

        // Calm keeps configured caps.
        assert_eq!(super::allocator_pool_caps(384, 96, 10 * GIB, false, false), (384, 96));
        assert_eq!(super::allocator_pool_caps(512, 128, 15 * GIB, false, false), (512, 128));
        // Watch / >=16 GiB private keeps 2-frame list reuse (<=320) and tiny barrier preludes (<=64).
        assert_eq!(super::allocator_pool_caps(384, 96, 16 * GIB, false, false), (320, 64));
        assert_eq!(super::allocator_pool_caps(512, 128, 8 * GIB, true, false), (320, 64));
        // Critical / >=26 GiB private trims lists to <=128 and preludes to <=32.
        assert_eq!(super::allocator_pool_caps(256, 64, 22 * GIB, false, false), (256, 64));
        assert_eq!(super::allocator_pool_caps(384, 96, 26 * GIB, false, false), (128, 32));
        assert_eq!(super::allocator_pool_caps(512, 128, 8 * GIB, true, true), (128, 32));
        // Respects smaller explicit caps.
        assert_eq!(super::allocator_pool_caps(40, 20, 26 * GIB, false, false), (40, 10));

        // Landed-flight lag shrinks to 0 under high commit so finished allocators recycle immediately.
        assert_eq!(super::land_lag(16, 10 * GIB, false, false), 16);
        assert_eq!(super::land_lag(16, 14 * GIB, false, false), 4);
        assert_eq!(super::land_lag(64, 10 * GIB, true, false), 4);
        assert_eq!(super::land_lag(16, 18 * GIB, false, false), 0);
        assert_eq!(super::land_lag(16, 10 * GIB, false, true), 0);
    }

    #[test]
    fn band_hysteresis_absorbs_transient_commit_dips() {
        const GIB: u64 = 1 << 30;
        let mut h = super::BandHysteresis::new();
        let step = |h: &mut super::BandHysteresis, priv_b: u64, press: bool, crit: bool, t: u64| {
            h.update(priv_b, press, crit, t, 16 * GIB, 14 * GIB, 26 * GIB, 24 * GIB, 2_000)
        };
        assert_eq!(step(&mut h, 10 * GIB, false, false, 0), super::PoolBand::Calm);
        // Transient critical dip (< 2s) clamps only to Watch, never cliffing to High (128, 32).
        assert_eq!(step(&mut h, 10 * GIB, false, true, 1_000), super::PoolBand::Watch);
        assert_eq!(step(&mut h, 10 * GIB, false, true, 2_500), super::PoolBand::Watch);
        // Recovers cleanly when the dip ends.
        assert_eq!(step(&mut h, 10 * GIB, false, false, 2_600), super::PoolBand::Calm);
        // Sustained critical (>= 2s) enters High.
        assert_eq!(step(&mut h, 26 * GIB, false, false, 3_000), super::PoolBand::Watch);
        assert_eq!(step(&mut h, 26 * GIB, false, false, 5_000), super::PoolBand::High);
        // Hysteresis holds High until private drops below 24 GiB.
        assert_eq!(step(&mut h, 25 * GIB, false, false, 5_500), super::PoolBand::High);
        assert_eq!(step(&mut h, 23 * GIB, false, false, 6_000), super::PoolBand::Watch);
        assert_eq!(step(&mut h, 15 * GIB, false, false, 6_500), super::PoolBand::Watch);
        assert_eq!(step(&mut h, 13 * GIB, false, false, 7_000), super::PoolBand::Calm);
    }

    #[test]
    fn retire_lean_defaults_on_and_tracks_async_vram_drain() {
        assert_eq!(super::retire_lean_mode(None), 1);
        assert_eq!(super::retire_lean_mode(Some("1")), 1);
        assert_eq!(super::retire_lean_mode(Some("0")), 0);
        assert_eq!(super::retire_lean_mode(Some("alt")), 2);

        let (tx, rx) = std::sync::mpsc::channel::<()>();
        struct NotifyOnDrop(Option<std::sync::mpsc::Sender<()>>);
        impl Drop for NotifyOnDrop {
            fn drop(&mut self) {
                if let Some(tx) = self.0.take() {
                    let _ = tx.send(());
                }
            }
        }
        let before = super::retired_vram_bytes();
        let tracked = super::TrackedVram::new(NotifyOnDrop(Some(tx)), 4 << 20);
        assert!(super::retired_vram_bytes() >= before + (4 << 20));
        super::drop_async(vec![super::Retired::Vram(tracked)]);
        rx.recv_timeout(std::time::Duration::from_secs(5)).expect("victory-bury dropped payload");
        // Allow TrackedVram::drop to execute fetch_sub right after inner drop.
        for _ in 0..100 {
            if super::retired_vram_bytes() <= before {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(super::retired_vram_bytes() <= before);
    }

    #[test]
    fn frame_pacing_stats_computes_percentiles_and_p1() {
        let mut samples: Vec<f32> = (1..=100).map(|i| i as f32).collect();
        samples.reverse();
        let (avg_ms, avg_fps, p1_fps, p99_ms, p5_fps, max_ms, n) =
            super::frame_pacing_stats(&mut samples).unwrap();
        assert_eq!(n, 100);
        assert!((avg_ms - 50.5).abs() < 1e-4);
        assert!((avg_fps - 1000.0 / 50.5).abs() < 1e-3);
        assert!((p99_ms - 100.0).abs() < 1e-4);
        assert!((p1_fps - 10.0).abs() < 1e-3);
        assert!((p5_fps - 1000.0 / 96.0).abs() < 1e-3);
        assert!((max_ms - 100.0).abs() < 1e-4);
        assert!(super::frame_pacing_stats(&mut []).is_none());
    }

    #[test]
    fn twin_scratch_class_rounds_up_to_power_of_two_with_64k_floor() {
        assert_eq!(super::twin_scratch_class(0), 1 << 16);
        assert_eq!(super::twin_scratch_class(1), 1 << 16);
        assert_eq!(super::twin_scratch_class(1 << 16), 1 << 16);
        assert_eq!(super::twin_scratch_class((1 << 16) + 1), 1 << 17);
        assert_eq!(super::twin_scratch_class(3 << 20), 4 << 20);
        assert_eq!(super::twin_scratch_class(u64::MAX), u64::MAX);
    }

    #[test]
    fn page_fault_delta_handles_normal_and_u32_wraparound() {
        assert_eq!(super::page_fault_delta(100, 100), 0);
        assert_eq!(super::page_fault_delta(100, 250), 150);
        assert_eq!(super::page_fault_delta(u32::MAX - 9, 5), 15);
    }

    #[test]
    fn allocator_slot_meta_enforces_fence_gating_and_spike_retirement() {
        let mut slot = super::AllocatorSlotMeta::new(10);
        // Strictly one recording list at a time on an allocator.
        assert!(!slot.can_share(10));
        assert!(!slot.can_reset(u64::MAX - 1));

        // Closing list 1 allows sequential recording on the same frame epoch.
        slot.on_finish_recording(64, 10);
        assert!(slot.can_share(10));
        assert!(!slot.can_share(11), "new frame epoch must not share old slot");
        assert!(!slot.can_reset(100), "cannot reset while closed list still leases slot");

        // Record list 2 sequentially on the same allocator and submit at fence 42.
        slot.on_share();
        assert_eq!(slot.leases, 2);
        assert!(!slot.can_share(10));
        slot.on_finish_recording(super::ALLOCATOR_SPIKE_WEIGHT, 10);
        slot.on_submitted(42);

        // Detach both leases: still blocked on GPU fence until completed >= 42.
        slot.on_release_lease(false, 10);
        assert!(!slot.can_reset(42));
        slot.on_release_lease(false, 10);
        assert!(!slot.can_reset(41), "D3D12 invariant: must never reset before GPU fence completes");
        assert!(!slot.can_reset(u64::MAX), "device-removed sentinel must never authorize reset");
        assert!(slot.can_reset(42));

        // High-water spike retires after 120 quiet frames (or 30 under RAM pressure).
        assert!(!slot.should_retire_spiked(129, false));
        assert!(slot.should_retire_spiked(130, false));
        assert!(!slot.should_retire_spiked(39, true));
        assert!(slot.should_retire_spiked(40, true));

        // Reset clears per-epoch state and re-arms exclusive recording.
        slot.on_reset(15);
        assert!(slot.recording);
        assert_eq!((slot.leases, slot.hw_fence, slot.epoch_frame, slot.records_since_reset), (1, 0, 15, 1));
    }

    #[test]
    fn upload_ring_state_wraps_on_fence_and_retires_overflow() {
        const SLAB: u64 = 16 << 20;
        let mut ring = super::UploadRingState::new(32 << 20, SLAB);

        // First allocation grows slab 1.
        assert!(matches!(ring.plan_alloc(8 << 20, 256, 0), super::RingAllocPlan::GrowSlab));
        let (_, id1, off1) = ring.push_new_segment(8 << 20, 256);
        assert_eq!(off1, 0);

        // Second 8 MiB fits inside slab 1 with 512-byte alignment.
        match ring.plan_alloc(8 << 20, 512, 0) {
            super::RingAllocPlan::Hit { id, offset, .. } => {
                assert_eq!(id, id1);
                assert_eq!(offset, 8 << 20);
            }
            _ => panic!("expected hit in slab 1"),
        }
        ring.note_submitted(id1, 7);

        // Third 8 MiB seals slab 1 and grows slab 2 (reaching 32 MiB cap).
        assert!(matches!(ring.plan_alloc(8 << 20, 256, 6), super::RingAllocPlan::GrowSlab));
        let (_, id2, _) = ring.push_new_segment(8 << 20, 256);
        ring.note_submitted(id2, 8);

        // Release slab 1's two leases, but fence 7 has NOT completed yet -> must Overflow!
        assert!(!ring.release_lease(id1));
        assert!(ring.release_lease(id1));
        assert!(matches!(ring.plan_alloc(12 << 20, 256, 6), super::RingAllocPlan::Overflow));

        // Once fence 7 completes, slab 1 wraps cleanly with offset 0!
        match ring.plan_alloc(12 << 20, 256, 7) {
            super::RingAllocPlan::Hit { id, offset, .. } => {
                assert_eq!(id, id1);
                assert_eq!(offset, 0);
            }
            _ => panic!("expected fence-completed slab 1 wrap"),
        }

        // Oversized single request (> SLAB) always classifies as immediate-retire Overflow.
        assert!(matches!(ring.plan_alloc(SLAB + 256, 256, 100), super::RingAllocPlan::Overflow));

        // Fetch-buffer 120-quiet-frame shrink check.
        assert!(!super::should_shrink_fetch_buffer(64 << 20, 4 << 20, 10, 129));
        assert!(super::should_shrink_fetch_buffer(64 << 20, 4 << 20, 10, 130));
        assert!(!super::should_shrink_fetch_buffer(64 << 20, 32 << 20, 10, 200));
    }

    #[test]
    fn structural_list_front_preserves_pre_write_and_post_write_spans() {
        let mut backing_a = vec![0u8; 4096];
        let mut backing_b = vec![0u8; 4096];
        let shadow_a = crate::shadow::Shadow::unbacked(0x1_0000, backing_a.as_mut_ptr(), 4096, false);
        let shadow_b = crate::shadow::Shadow::unbacked(0x2_0000, backing_b.as_mut_ptr(), 4096, false);
        let steps = vec![
            super::Step::Refresh(shadow_a.clone(), 0x1_0100, 0x100),
            super::Step::Refresh(shadow_a.clone(), 0x1_0000, 0x80),
            super::Step::GpuWrite(shadow_a.clone(), 0x1_0000, 0x400),
            super::Step::Refresh(shadow_a.clone(), 0x1_0800, 0x200),
            super::Step::Refresh(shadow_b.clone(), 0x2_0200, 0x100),
        ];
        let front = super::fold_structural_front(&steps, false);
        assert!(front.has_post_write_refresh);
        assert_eq!(front.copies.len(), 2);
        let a = &front.copies[0];
        assert!(a.written);
        assert_eq!((a.pre_from, a.pre_to), (0x1_0000, 0x1_0200));
        assert_eq!((a.all_from, a.all_to), (0x1_0000, 0x1_0a00));
        assert!(a.shadow.is_some());
        let b = &front.copies[1];
        assert!(!b.written);
        assert_eq!((b.pre_from, b.pre_to), (0x2_0200, 0x2_0300));
        assert_eq!((b.all_from, b.all_to), (0x2_0200, 0x2_0300));
    }

    #[test]
    fn sweep_worker_tick_is_non_blocking_and_joins_cleanly() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicU64, Ordering};

        let caller_tid = std::thread::current().id();
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let runs = Arc::new(AtomicU64::new(0));
        let worker_tid = Arc::new(std::sync::Mutex::new(None));

        let runs_bg = Arc::clone(&runs);
        let tid_bg = Arc::clone(&worker_tid);
        let worker = super::SweepWorker::spawn("victory-sweep-test", move || {
            *tid_bg.lock().unwrap() = Some(std::thread::current().id());
            let n = runs_bg.fetch_add(1, Ordering::AcqRel) + 1;
            if n == 1 {
                let _ = entered_tx.send(());
                let _ = release_rx.recv_timeout(std::time::Duration::from_secs(5));
            }
        })
        .expect("spawn sweep worker");

        // First tick wakes the background worker without blocking the caller.
        let t0 = std::time::Instant::now();
        let seq1 = worker.tick();
        assert_eq!(seq1, 1);
        assert!(t0.elapsed() < std::time::Duration::from_millis(50));

        // Wait until the worker is blocked inside sweep #1, then issue more ticks
        // and verify they return immediately without blocking on the busy worker.
        entered_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("worker started sweep #1");
        let t1 = std::time::Instant::now();
        let seq2 = worker.tick();
        let seq3 = worker.tick();
        assert_eq!((seq2, seq3), (2, 3));
        assert!(t1.elapsed() < std::time::Duration::from_millis(50));
        assert_eq!(worker.completed(), 0);

        // Release sweep #1; worker coalesces pending ticks (2..=3) and completes seq 3.
        release_tx.send(()).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while worker.completed() < seq3 && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert_eq!(worker.completed(), seq3);
        assert!(runs.load(Ordering::Acquire) >= 2);
        assert_ne!(*worker_tid.lock().unwrap(), Some(caller_tid));

        // Explicit shutdown + drop must join cleanly without hanging.
        worker.shutdown();
    }
