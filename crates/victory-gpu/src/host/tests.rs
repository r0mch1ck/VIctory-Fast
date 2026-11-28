mod pending_refresh;

    #[test]
    fn meter_line_is_due_at_one_second() {
        use std::time::Duration;

        assert!(!super::Meter::line_due(Duration::from_millis(999)));
        assert!(super::Meter::line_due(Duration::from_secs(1)));
        assert!(super::Meter::line_due(Duration::from_secs(1) + Duration::from_nanos(1)));
    }

    /// A list of ours is found by its name, with the debug layer's note or not.
    #[cfg(feature = "diagnostics")]
    #[test]
    fn a_list_is_found_by_the_number_in_its_name() {
        assert_eq!(super::list_number("victory host list 7"), Some(7));
        assert_eq!(super::list_number("victory host list 158 (debug layer indirect)"), Some(158));
        assert_eq!(super::list_number("victory host list 7x"), None);
        assert_eq!(super::list_number("victory host list 7 x"), None);
        assert_eq!(super::list_number("another list 7"), None);
        assert_eq!(super::list_number(""), None);
    }

    /// What is there of a range some of whose pages are not: those bytes,
    /// counted, and zeros for the rest, whatever the buffer held.
    #[test]
    fn what_is_there_is_read_and_the_rest_is_zeros() {
        use windows_sys::Win32::System::Memory::*;
        const SIZE: usize = 0x8_0000;
        // SAFETY: a reservation of ours; only committed pages are written.
        unsafe {
            let at = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!at.is_null());
            // 0-0x1_1000 and 0x3_0000-0x4_0000 are there.
            for (from, len) in [(0, 0x1_1000), (0x3_0000, 0x1_0000)] {
                assert!(!VirtualAlloc(at.add(from).cast(), len, MEM_COMMIT, PAGE_READWRITE).is_null());
                at.add(from).write_bytes(0x5a, len);
            }
            // From an address inside a page, as textures are packed.
            let mut out = vec![0x77u8; SIZE - 0x300];
            assert_eq!(super::read_there(at.add(0x300), &mut out), 0x1_1000 - 0x300 + 0x1_0000);
            for (i, &b) in out.iter().enumerate() {
                let from = i + 0x300;
                let there = from < 0x1_1000 || (0x3_0000..0x4_0000).contains(&from);
                assert_eq!(b, if there { 0x5a } else { 0 }, "byte {from:#x}");
            }
            // All there: one read.
            let mut out = vec![0x77u8; 0x1_0000];
            assert_eq!(super::read_there(at.add(0x1000), &mut out), 0x1_0000);
            assert!(out.iter().all(|&b| b == 0x5a));
            // Nothing there.
            let mut out = vec![0x77u8; 0x1_0000];
            assert_eq!(super::read_there(at.add(0x5_0000), &mut out), 0);
            assert!(out.iter().all(|&b| b == 0));
            assert_ne!(VirtualFree(at.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// Zeros for a title destination that went meanwhile are no fault.
    #[test]
    fn zeros_where_nothing_is_are_lost() {
        use windows_sys::Win32::System::Memory::*;
        // SAFETY: a reservation of ours, its first page committed.
        unsafe {
            let at = VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE).is_null());
            at.write_bytes(7, 4096);
            super::zero(at, 4096);
            assert!(std::slice::from_raw_parts(at, 4096).iter().all(|&b| b == 0));
            super::zero(at.add(4096), 4096);
            VirtualFree(at.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn sparse_copies_preserve_islands_and_observe_remaps() {
        use windows_sys::Win32::System::Memory::*;
        const N: usize = 5 << 16;
        // SAFETY: we reserve a private region, commit selected pages inside it,
        // and only directly access the pages while they are writable.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), N, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            let mut expected = vec![0; N];
            for (offset, value) in [(0, 9), (2 << 16, 37), (N - 4096, 85)] {
                let at = base.add(offset);
                assert_eq!(VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), at.cast());
                at.write_bytes(value, 4096);
                expected[offset..offset + 4096].fill(value);
            }
            for remap in [false, true] {
                if remap {
                    let mut old = 0;
                    assert_ne!(VirtualProtect(base.cast(), 4096, PAGE_NOACCESS, &mut old), 0);
                    expected[..4096].fill(0);
                    let at = base.add(1 << 16);
                    assert_eq!(VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), at.cast());
                    at.write_bytes(0xc7, 4096);
                    expected[1 << 16..(1 << 16) + 4096].fill(0xc7);
                }
                let mut out = vec![0xee; N];
                super::copy_mapped(out.as_mut_ptr().add(27), base.add(27), N - 54, false);
                assert_eq!(out[27..N - 27], expected[27..N - 27]);
                assert!(out[..27].iter().chain(&out[N - 27..]).all(|&v| v == 0xee));
            }
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    use super::*;

    #[test]
    fn warp_adapter_accepts_only_software() {
        // This probes DXGI without creating a D3D12 device or running a title.
        // SAFETY: plain DXGI adapter queries.
        let raw = unsafe {
            let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            else {
                return;
            };
            factory.EnumWarpAdapter::<IDXGIAdapter>()
        };
        let Ok(raw) = raw else { return };
        // SAFETY: EnumWarpAdapter returns a DXGI adapter, which implements
        // IDXGIAdapter1; `raw` owns that interface.
        let desc = unsafe { raw.cast::<IDXGIAdapter1>().unwrap().GetDesc1().unwrap() };
        eprintln!(
            "EnumWarpAdapter: vendor={:#x}, flags={:#x}",
            desc.VendorId, desc.Flags
        );
        assert_eq!(
            warp_adapter().is_ok(),
            desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0,
        );
    }

    #[test]
    fn deferred_clear_retains_normal_capacity_and_resets_flags() {
        let mut d = Deferred::default();
        for i in 0..64usize {
            d.copies.push(Step::Copy(i, i, 16));
            d.refreshed.insert((i, i, 16));
            d.textures.insert(i);
            d.bound.insert(i);
        }
        d.has_placed = true;
        d.budget_zeroed = true;
        d.indirect_readable = 0x1234;
        let cap_copies = d.copies.capacity();
        let cap_refreshed = d.refreshed.capacity();
        let cap_textures = d.textures.capacity();
        d.clear();
        assert!(d.copies.is_empty());
        assert!(d.refreshed.is_empty());
        assert!(d.textures.is_empty());
        assert!(d.bound.is_empty());
        assert!(!d.has_placed);
        assert!(!d.budget_zeroed);
        assert_eq!(d.indirect_readable, 0);
        assert!(d.copies.capacity() >= cap_copies);
        assert!(d.refreshed.capacity() >= cap_refreshed);
        assert!(d.textures.capacity() >= cap_textures);
    }

    #[test]
    fn retire_batch_guard_handles_nesting_cleanly() {
        let _outer = RetireBatchGuard::enter();
        {
            let _inner = RetireBatchGuard::enter();
            RETIRE_BATCH.with(|b| assert_eq!(b.borrow().depth, 2));
        }
        RETIRE_BATCH.with(|b| assert_eq!(b.borrow().depth, 1));
        drop(_outer);
        RETIRE_BATCH.with(|b| assert_eq!(b.borrow().depth, 0));
    }

    #[test]
    fn mapped_coalescer_skips_when_idle_and_coalesces_waiters() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicUsize};

        let coalescer = Arc::new(MappedCoalescer::new());
        let flushes = Arc::new(AtomicUsize::new(0));
        // Idle fast-skip: flush never runs.
        assert!(!coalescer.wait(|| true, || -> Result<(), ()> {
            flushes.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }).unwrap());
        assert_eq!(flushes.load(Ordering::Relaxed), 0);

        // Concurrent waiters arriving during flush #1 coalesce into one flush #2.
        let entered_first = Arc::new(std::sync::Barrier::new(2));
        let release_first = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let arrived = Arc::new(AtomicUsize::new(0));
        let all_waiting = Arc::new(AtomicBool::new(false));

        let c1 = coalescer.clone();
        let f1 = flushes.clone();
        let e1 = entered_first.clone();
        let r1 = release_first.clone();
        let t1 = std::thread::spawn(move || {
            c1.wait(|| false, || -> Result<(), ()> {
                f1.fetch_add(1, Ordering::SeqCst);
                e1.wait();
                let mut go = r1.0.lock().unwrap();
                while !*go {
                    go = r1.1.wait(go).unwrap();
                }
                Ok(())
            })
            .unwrap()
        });

        // Wait until t1 is inside flush #1.
        entered_first.wait();

        // Spawn 4 waiters while flush #1 is in flight.
        let mut waiters = Vec::new();
        for _ in 0..4 {
            let cw = coalescer.clone();
            let fw = flushes.clone();
            let aw = arrived.clone();
            let flag = all_waiting.clone();
            waiters.push(std::thread::spawn(move || {
                aw.fetch_add(1, Ordering::SeqCst);
                cw.wait(|| false, || -> Result<(), ()> {
                    assert!(flag.load(Ordering::SeqCst));
                    fw.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                })
                .unwrap()
            }));
        }

        // Wait until all 4 waiters have registered in `requested`.
        loop {
            if coalescer.state.lock().unwrap().requested >= 5 {
                break;
            }
            std::thread::yield_now();
        }
        all_waiting.store(true, Ordering::SeqCst);
        *release_first.0.lock().unwrap() = true;
        release_first.1.notify_all();

        assert!(t1.join().unwrap());
        let leaders: usize = waiters.into_iter().map(|h| usize::from(h.join().unwrap())).sum();
        assert_eq!(leaders, 1, "4 concurrent waiters should coalesce into 1 follow-up flush");
        assert_eq!(flushes.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn trail_defaults_to_diagnostics_and_honors_override() {
        use std::ffi::OsStr;
        assert!(!trail_on_for(None, false));
        assert!(trail_on_for(None, true));
        assert!(trail_on_for(Some(OsStr::new("1")), false));
        assert!(!trail_on_for(Some(OsStr::new("0")), true));
        assert!(!trail_on_for(Some(OsStr::new("0")), false));
    }

    #[test]
    fn process_private_bytes_returns_cached_nonzero_value() {
        let first = process_private_bytes();
        let second = process_private_bytes();
        assert!(first > 0);
        assert_eq!(first, second);
    }
