    use super::{Touch, fold_touches, front_spans, join_keys};

    /// Random submissions of lists (refreshes and shaders' writes of a few
    /// copies, new parts now and then): each list folded on its own and the
    /// folds joined in order give what the whole submission's touches give,
    /// span for span, in the same order (renderer port #6's planning).
    #[test]
    fn lists_folded_apart_and_joined_give_the_submissions_spans() {
        let mut seed = 0x9e37_79b9_u64;
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        for _ in 0..3000 {
            let lists = 1 + next(8);
            let copies = 1 + next(6);
            let mut parts = Vec::new();
            let mut whole: Vec<Touch> = Vec::new();
            let mut folds = Vec::new();
            for n in 0..lists {
                if n > 0 && next(4) == 0 {
                    parts.push(n);
                    whole.push(Touch::Part);
                }
                let mut mine: Vec<Touch> = Vec::new();
                for _ in 0..next(12) {
                    let key = 0x1000 * (1 + next(copies));
                    if next(5) == 0 {
                        mine.push(Touch::Write(key));
                        whole.push(Touch::Write(key));
                    } else {
                        let from = next(100);
                        let to = from + 1 + next(50);
                        mine.push(Touch::Refresh(key, from, to));
                        whole.push(Touch::Refresh(key, from, to));
                    }
                }
                folds.push(fold_touches(mine.into_iter()));
            }
            let want = front_spans(whole.into_iter());
            let got = join_keys(folds.iter().map(|f| f.as_slice()), &parts);
            assert_eq!(got, want, "parts {parts:?}");
        }
    }

    #[test]
    fn card_compare_hlsl_compiles_cleanly() {
        let code = super::compile(
            super::CARD_COMPARE,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        )
        .expect("CARD_COMPARE HLSL must compile cleanly for cs_5_1");
        assert!(!code.is_empty());
    }

    #[test]
    fn card_compare_wide_hlsl_compiles_cleanly() {
        let code = super::compile(
            super::CARD_COMPARE_WIDE,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        )
        .expect("CARD_COMPARE_WIDE HLSL must compile cleanly for cs_5_1");
        assert!(!code.is_empty());
    }

    #[test]
    fn coalesce_uav_barriers_default_on_and_opt_out() {
        use std::ffi::OsStr;
        assert!(super::coalesce_uav_barriers_for(None));
        assert!(super::coalesce_uav_barriers_for(Some(OsStr::new("1"))));
        assert!(!super::coalesce_uav_barriers_for(Some(OsStr::new("0"))));
    }

    #[test]
    fn texture_write_state_and_alias_use_step_track_dirty_writes() {
        // Read-only states do not count as writes; write states do.
        assert!(!super::is_texture_write_state(0x40 | 0x80)); // SHADER_RESOURCE
        assert!(!super::is_texture_write_state(0x800)); // COPY_SOURCE
        assert!(!super::is_texture_write_state(0x20)); // DEPTH_READ
        assert!(super::is_texture_write_state(0x4)); // RENDER_TARGET
        assert!(super::is_texture_write_state(0x8)); // UNORDERED_ACCESS
        assert!(super::is_texture_write_state(0x10)); // DEPTH_WRITE
        assert!(super::is_texture_write_state(0x400)); // COPY_DEST
        assert!(super::is_texture_write_state(0x1000)); // RESOLVE_DEST

        // Read before any local write -> defers to prelude, no inline copy.
        let (mut needs_prelude, mut synced) = (false, 0u32);
        assert!(!super::alias_use_step(0, &mut needs_prelude, &mut synced));
        assert!(needs_prelude);
        assert_eq!(synced, 0);
        // Repeated read before any write -> still no inline copy.
        assert!(!super::alias_use_step(0, &mut needs_prelude, &mut synced));
        // Local write occurs (src_writes == 1) -> triggers inline copy once.
        assert!(super::alias_use_step(1, &mut needs_prelude, &mut synced));
        assert_eq!(synced, 1);
        // Repeated read after SRV transition (src_writes still 1) -> no redundant copy.
        assert!(!super::alias_use_step(1, &mut needs_prelude, &mut synced));
        // Second local write (src_writes == 2) -> triggers inline copy again.
        assert!(super::alias_use_step(2, &mut needs_prelude, &mut synced));
        assert_eq!(synced, 2);
    }

    #[test]
    fn batch_compare_groups_merges_disjoint_and_splits_overlaps() {
        // Items: (shadow_key, mode, first_piece, pieces, at)
        let items = [
            (1usize, 2u32, 0u32, 2u32, 0u32),   // shadow 1, pieces 0..2, at 0
            (1, 2, 5, 1, 2),                    // shadow 1, disjoint piece 5, contiguous at 2 -> merges
            (1, 2, 10, 3, 3),                   // shadow 1, disjoint pieces 10..13, at 3 -> merges
            (1, 2, 12, 2, 6),                   // shadow 1, overlaps piece 12 (< 13) -> splits!
            (1, 1, 20, 1, 8),                   // shadow 1, different mode (1 vs 2) -> splits!
            (2, 2, 0, 4, 9),                    // shadow 2 -> splits!
            (2, 2, 8, 2, 14),                   // shadow 2, non-contiguous at (14 != 13) -> splits!
        ];
        assert_eq!(
            super::batch_compare_groups(&items),
            vec![0..3, 3..4, 4..5, 5..6, 6..7]
        );
    }
