//! Diagnostics: when each submission began and ended on the card, for the
//! timeline (`crate::timeline`). Lists made ahead, each a timestamp and its
//! way into memory the PC reads, go ahead of and behind every submission
//! while the timeline records.

use std::sync::atomic::{AtomicUsize, Ordering};

use windows::core::Interface;

use super::*;
mod clock;
use clock::{Calibration, Projection};
pub(crate) use clock::{GpuClock, GpuTimes};

/// Submissions stamped (three frames have some hundred and twenty).
const MOST: usize = 1024;
const CHECK_SLOT: usize = 2 * MOST;
const DISABLED: usize = usize::MAX / 2;

struct Stamps {
    /// The first half the lists that go ahead, then those that go behind.
    lists: Vec<ID3D12CommandList>,
    /// The mapping of what they write, a tick count each.
    back: usize,
    /// Keeps it all.
    _kept: (ID3D12CommandAllocator, ID3D12QueryHeap, ID3D12Resource),
    /// The card's ticks and the PC's counter at one moment.
    calibrated: Calibration,
    check_fence: ID3D12Fence,
    // A closed capture with reserved slots needs a marker behind its senders.
    needs_barrier: std::sync::atomic::AtomicBool,
    // The latest marker that could use the private slot. MAX after a failed Signal.
    check_value: Mutex<u64>,
}

// SAFETY: free-threaded objects, and a mapping only read.
unsafe impl Send for Stamps {}
// SAFETY: as above.
unsafe impl Sync for Stamps {}

static STAMPS: OnceLock<Option<Stamps>> = OnceLock::new();
static NEXT: AtomicUsize = AtomicUsize::new(0);

/// Makes the lists, before the recording begins.
pub(crate) fn timeline_ready() {
    let Some(host) = host() else {
        return;
    };
    STAMPS.get_or_init(|| match host.make_stamps() {
        Ok(stamps) => Some(stamps),
        Err(e) => {
            tracing::warn!(error = %e, "the timeline is without the card's times");
            None
        }
    });
    if NEXT.load(Ordering::Relaxed) >= DISABLED {
        timeline_restart();
    }
}

/// The place of the next submission's stamps, if the timeline records.
pub(super) fn take() -> Option<usize> {
    if !crate::timeline::on() || STAMPS.get()?.is_none() {
        return None;
    }
    let at = NEXT.fetch_add(1, Ordering::Relaxed);
    (at < MOST).then_some(at)
}

/// The list that goes ahead of the submission at `at`, and the one behind.
pub(super) fn lists(at: usize) -> Option<(ID3D12CommandList, ID3D12CommandList)> {
    let stamps = STAMPS.get()?.as_ref()?;
    Some((stamps.lists[at].clone(), stamps.lists[MOST + at].clone()))
}

/// By place, from when to when a submission ran on the card, in ticks of
/// the PC's counter. Once the card has run them.
pub(crate) fn timeline_stamps() -> GpuTimes {
    if STAMPS.get().is_none_or(Option::is_none) {
        return GpuTimes::unavailable("timestamp-setup-unavailable");
    }
    let next = NEXT.swap(DISABLED, Ordering::AcqRel);
    if next >= DISABLED {
        // A busy sender may have prevented the previous marker. Retire that
        // capture without presenting its old timestamps as this window's work.
        if let (Some(Some(stamps)), Some(host)) = (STAMPS.get(), host())
            && stamps.needs_barrier.load(Ordering::Acquire)
        {
            let _ = stamps.check(host);
        }
        return GpuTimes::unavailable("previous-validation-unfinished");
    }
    times(next.min(MOST))
}

/// The stamps are used from the first again, for the next timeline.
pub(crate) fn timeline_restart() {
    if let (Some(Some(stamps)), Some(host)) = (STAMPS.get(), host()) {
        // Even with zero reservations, a sender could have read timeline::on
        // and paused before NEXT.fetch_add. It holds this lock across both.
        let Ok(_senders) = host.submitted.try_lock() else {
            NEXT.store(DISABLED, Ordering::Relaxed);
            return;
        };
        let ready = stamps.check_value.try_lock().is_ok_and(|value| {
            // SAFETY: a plain query on the private, live fence.
            let completed = unsafe { stamps.check_fence.GetCompletedValue() };
            !stamps.needs_barrier.load(Ordering::Acquire)
                && *value != u64::MAX
                && completed != u64::MAX
                && completed >= *value
        });
        if !ready {
            NEXT.store(DISABLED, Ordering::Relaxed);
            return;
        }
        // SAFETY: the sender lock excludes new slots, and the ordered marker
        // retired prior reservations before these slots are cleared.
        unsafe { std::ptr::write_bytes(stamps.back as *mut u8, 0, 16 * MOST) };
        NEXT.store(0, Ordering::Release);
    }
}

/// The first `taken` of them.
fn times(taken: usize) -> GpuTimes {
    let (Some(Some(stamps)), Some(host)) = (STAMPS.get(), host()) else {
        return GpuTimes::unavailable("timestamp-setup-unavailable");
    };
    if taken == 0 {
        return GpuTimes {
            spans: Vec::new(),
            clock: GpuClock::NO_SUBMISSIONS,
        };
    }
    stamps.needs_barrier.store(true, Ordering::Release);
    let (projection, clock, marker) = match stamps.check(host) {
        Ok(value) => value,
        Err(reason) => return GpuTimes::unavailable(reason),
    };
    if !matches!(clock, GpuClock::Verified(_)) {
        return GpuTimes {
            spans: Vec::new(),
            clock,
        };
    }
    // SAFETY: the private marker completed behind the submissions. The mapping
    // holds two arrays of MOST query results followed by the marker's result.
    let back = unsafe { std::slice::from_raw_parts(stamps.back as *const u64, CHECK_SLOT) };
    if (0..taken).any(|at| {
        back[at] != 0
            && back[MOST + at] != 0
            && (back[MOST + at] < back[at] || back[MOST + at] > marker)
    }) {
        return GpuTimes::unavailable("query-outside-validation-order");
    }
    let spans = (0..taken)
        .map(|at| match (back[at], back[MOST + at]) {
            (from, to) if from != 0 && to >= from => projection
                .place(from)
                .zip(projection.place(to))
                .unwrap_or((0, 0)),
            _ => (0, 0),
        })
        .collect();
    GpuTimes { spans, clock }
}

fn calibration(queue: &ID3D12CommandQueue) -> windows::core::Result<Calibration> {
    let (mut gpu, mut cpu) = (0, 0);
    let before = crate::timeline::ticks();
    // SAFETY: both output pointers and the queue are live.
    unsafe { queue.GetClockCalibration(&mut gpu, &mut cpu)? };
    Ok(Calibration {
        gpu,
        cpu,
        before,
        after: crate::timeline::ticks(),
    })
}

impl Stamps {
    /// One private command after the capture. A submission lock orders its
    /// enqueue; polling runs without that lock. A timeout retains the resources.
    fn check(&self, host: &Host) -> Result<(Projection, GpuClock, u64), &'static str> {
        let queue = &host.queue;
        let mut last = self.check_value.try_lock().map_err(|_| "validation-busy")?;
        // SAFETY: this lock gives the marker one owner, and its resources live
        // for the process. Check the previous fence before reusing the list.
        let previous = unsafe { self.check_fence.GetCompletedValue() };
        if previous == u64::MAX {
            return Err("validation-device-removed");
        }
        if *last == u64::MAX {
            return Err("validation-signal-failed");
        }
        if previous < *last {
            return Err("previous-validation-unfinished");
        }
        let value = last
            .checked_add(1)
            .filter(|&n| n != u64::MAX)
            .ok_or("validation-fence-exhausted")?;
        let command = [Some(self.lists[CHECK_SLOT].clone())];
        // The title holds this lock from before reserving a timestamp until
        // enqueueing it. Never wait for it or hold it while polling.
        let senders = host
            .submitted
            .try_lock()
            .map_err(|_| "validation-submit-busy")?;
        let started = std::time::Instant::now();
        let sent = crate::timeline::ticks();
        *last = value;
        unsafe {
            queue.ExecuteCommandLists(&command);
            if queue.Signal(&self.check_fence, value).is_err() {
                *last = u64::MAX; // The submitted list may still run. Never reuse it.
                return Err("validation-signal-failed");
            }
        }
        self.needs_barrier.store(false, Ordering::Release);
        drop(senders);
        let completed = loop {
            let completed = unsafe { self.check_fence.GetCompletedValue() };
            if completed == u64::MAX {
                return Err("validation-device-removed");
            }
            if completed >= value {
                break completed;
            }
            let elapsed = started.elapsed();
            if elapsed >= std::time::Duration::from_millis(25) {
                return Err("validation-timeout");
            }
            if elapsed < std::time::Duration::from_micros(200) {
                std::hint::spin_loop();
            } else {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        };
        let done = crate::timeline::ticks();
        let last_calibration = calibration(queue).map_err(|_| "calibration-call-failed")?;
        // SAFETY: the marker's fence completed and the shared mapping includes its slot.
        let raw = unsafe { (self.back as *const u64).add(CHECK_SLOT).read() };
        let gpu_hz =
            unsafe { queue.GetTimestampFrequency() }.map_err(|_| "missing-clock-frequency")?;
        let projection = Projection::new(
            self.calibrated,
            last_calibration,
            crate::timeline::frequency(),
            gpu_hz,
        )?;
        let clock = GpuClock::check(&projection, raw, sent, done, value, completed);
        Ok((projection, clock, raw))
    }
}

impl Host {
    fn make_stamps(&self) -> windows::core::Result<Stamps> {
        let bytes = 8 * (CHECK_SLOT + 1);
        let Some((buffer, back)) = self.shared_buffer(bytes as u64) else {
            return Err(windows::core::Error::from(
                windows::Win32::Foundation::E_OUTOFMEMORY,
            ));
        };
        // SAFETY: plain object creation; a fresh mapping of that size.
        unsafe {
            std::ptr::write_bytes(back, 0, bytes);
            let mut heap: Option<ID3D12QueryHeap> = None;
            self.device.CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC {
                    Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                    Count: (CHECK_SLOT + 1) as u32,
                    NodeMask: 0,
                },
                &mut heap,
            )?;
            let heap = heap.ok_or_else(windows::core::Error::empty)?;
            let allocator: ID3D12CommandAllocator = self
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let mut lists = Vec::with_capacity(CHECK_SLOT + 1);
            for at in 0..=CHECK_SLOT as u32 {
                let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                    0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    &allocator,
                    None,
                )?;
                list.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, at);
                list.ResolveQueryData(
                    &heap,
                    D3D12_QUERY_TYPE_TIMESTAMP,
                    at,
                    1,
                    &buffer,
                    u64::from(at) * 8,
                );
                list.Close()?;
                lists.push(list.cast()?);
            }
            Ok(Stamps {
                lists,
                back: back as usize,
                _kept: (allocator, heap, buffer),
                calibrated: calibration(&self.queue)?,
                check_fence: self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                needs_barrier: std::sync::atomic::AtomicBool::new(false),
                check_value: Mutex::new(0),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What goes ahead of and behind a submission says when it ran, by the
    /// PC's own counter.
    #[test]
    fn a_submissions_times_are_the_pcs() {
        let Some(host) = host() else {
            return;
        };
        timeline_ready();
        let Some((ahead, behind)) = lists(5) else {
            return;
        };
        let sent = crate::timeline::ticks();
        let fence = {
            let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
            *submitted += 1;
            // SAFETY: closed lists; the fence and event are the host's, under
            // its lock.
            unsafe {
                host.queue.ExecuteCommandLists(&[Some(ahead), Some(behind)]);
                host.queue.Signal(&host.fence, *submitted).unwrap();
                host.fence
                    .SetEventOnCompletion(*submitted, host.event)
                    .unwrap();
                assert_eq!(
                    WaitForSingleObject(host.event, 2_500),
                    windows::Win32::Foundation::WAIT_OBJECT_0
                );
                let completed = host.fence.GetCompletedValue();
                assert!(completed >= *submitted && completed != u64::MAX);
            }
            *submitted
        };
        let done = crate::timeline::ticks();
        let times = times(6);
        match times.clock {
            GpuClock::Verified(w) => {
                assert_eq!(times.spans[4], (0, 0), "not run");
                let (from, to) = times.spans[5];
                assert!(
                    from <= to
                        && from.saturating_add(w.tolerance) >= sent
                        && to <= done.saturating_add(w.tolerance),
                    "{sent} {from} {to} {done}"
                );
            }
            GpuClock::Conflict(w) => {
                assert!(w.fence > 0 && w.completed >= w.fence && w.completed != u64::MAX);
                assert!(
                    w.projected < w.sent.saturating_sub(w.tolerance)
                        || w.projected > w.done.saturating_add(w.tolerance)
                );
                assert!(times.spans.is_empty());
            }
            GpuClock::Wide(w) => {
                assert!(w.done - w.sent > w.tolerance);
                assert!(times.spans.is_empty());
            }
            GpuClock::Unavailable(reason) => {
                panic!("validation did not produce a completed query: {reason}")
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let file = std::env::var_os("VICTORY_TEST_GPU_CLOCK_TRACE")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| dir.path().join("clock.json"));
        let verified = matches!(times.clock, GpuClock::Verified(_));
        let reason = times.clock.reason();
        println!("GPU clock {} {:?}", reason, times.clock.witness());
        crate::timeline::write_clock_test(&file, times, sent, done, fence, 5);
        let json = std::fs::read_to_string(&file).unwrap();
        assert!(json.contains("CPU submit through completed Direct fence"));
        assert!(json.contains(reason));
        assert_eq!(
            json.contains(&format!("\"name\":\"submission {fence}\"")),
            verified
        );
        let text = std::fs::read_to_string(file.with_extension("txt")).unwrap();
        assert!(verified || !text.contains("the card, per frame:"));

        // A sender paused after reservation prevents both the marker and reuse.
        let sender = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(super::times(1).clock.reason(), "validation-submit-busy");
        timeline_restart();
        assert!(NEXT.load(Ordering::Relaxed) >= DISABLED);
        drop(sender);
        timeline_restart();
        assert!(
            NEXT.load(Ordering::Relaxed) >= DISABLED,
            "an old fence cannot retire this capture"
        );
        assert_eq!(
            timeline_stamps().clock.reason(),
            "previous-validation-unfinished"
        );
        timeline_restart();
        assert_eq!(NEXT.load(Ordering::Relaxed), 0);
    }
}
