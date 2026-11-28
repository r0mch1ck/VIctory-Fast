//! Opt-in repeated-bind microbenchmark; see `runs/2026-11-28-round3/pso/README.md`.
use std::sync::{Arc, Barrier};
use std::time::Instant;

use super::super::{This, bound, hand_out, pipeline, PIPELINE_IIDS};
use crate::object::{S_OK, slot};

const BATCHES: usize = 2048;
const CALLS_PER_BATCH: usize = 512;
const SERIES: usize = 6;

/// Run only when the performance bench is reserved. Redirect stdout to retain
/// the raw per-batch CSV samples.
#[test]
#[ignore = "benchmark: run only when the performance bench is reserved"]
fn bench_bound_hot_path() {
    // Frozen baseline body from b1c7f60: both implementations use the same
    // production Pipeline objects and run in alternating order.
    fn baseline_bound(this: This) {
        if this.is_null() {
            return;
        }
        let p = pipeline(this);
        if p.bound.swap(true, std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        let frame = crate::frame::current();
        for shader in p.shaders() {
            tracing::info!(pipeline = ?this, frame, stage = shader.stage, size = shader.size, hash = %shader.hash, "first bind");
        }
    }

    fn guest_pipeline() -> This {
        let mut p = std::ptr::null();
        assert_eq!(hand_out(Vec::new(), None, &PIPELINE_IIDS[0], &mut p), S_OK);
        assert!(!p.is_null());
        p
    }

    fn collect(
        bind: fn(This),
        threads: usize,
        shared: bool,
        objects: &[This],
    ) -> Vec<(usize, Vec<u64>)> {
        let start = Arc::new(Barrier::new(threads));
        std::thread::scope(|scope| {
            let mut workers = Vec::with_capacity(threads);
            for worker in 0..threads {
                let start = start.clone();
                let object = objects[if shared { 0 } else { worker }];
                let address = object as usize;
                workers.push(scope.spawn(move || {
                    let object = address as This;
                    let bind = std::hint::black_box(bind);
                    let mut samples = Vec::with_capacity(BATCHES);
                    start.wait();
                    for _ in 0..BATCHES {
                        let before = Instant::now();
                        for _ in 0..CALLS_PER_BATCH {
                            bind(std::hint::black_box(object));
                        }
                        samples.push(before.elapsed().as_nanos() as u64);
                    }
                    (worker, samples)
                }));
            }
            workers.into_iter().map(|w| w.join().unwrap()).collect()
        })
    }

    println!("scenario,threads,implementation,series,worker,batch,elapsed_ns,calls_per_batch");
    for threads in [1usize, 8] {
        for shared in [true, false] {
            let scenario = if shared { "shared_pso" } else { "per_thread_pso" };
            let objects: Vec<This> = (0..if shared { 1 } else { threads })
                .map(|_| guest_pipeline())
                .collect();
            // Warm through production `bound`; timed calls exercise only the
            // already-bound path.
            for &object in &objects {
                bound(object);
            }
            for series in 0..SERIES {
                let order: [(fn(This), &str); 2] = if series % 2 == 0 {
                    [(baseline_bound, "baseline"), (bound, "candidate")]
                } else {
                    [(bound, "candidate"), (baseline_bound, "baseline")]
                };
                for (bind, implementation) in order {
                    for (worker, samples) in collect(bind, threads, shared, &objects) {
                        for (batch, elapsed_ns) in samples.into_iter().enumerate() {
                            println!("{scenario},{threads},{implementation},{series},{worker},{batch},{elapsed_ns},{CALLS_PER_BATCH}");
                        }
                    }
                }
            }
            for object in objects {
                assert_eq!(slot::<extern "system" fn(This) -> u32>(object, 0x10)(object), 0);
            }
        }
    }
}
