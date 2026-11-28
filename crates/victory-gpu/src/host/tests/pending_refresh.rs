use super::super::Batch;
use crate::shadow::Shadow;
use std::sync::Arc;

const BYTES: usize = 8192;

/// The reference contains only identity and range. Writes select all matches
/// from the pre-write order, then remove those identities one at a time.
struct Fixture {
    batch: Batch,
    expected: Vec<(u64, usize, usize)>,
    shadows: Vec<Arc<Shadow>>,
    references: Vec<usize>,
    title: Vec<u8>,
    _staging: Vec<Vec<u8>>,
}

impl Fixture {
    fn new(count: usize) -> Self {
        let title = vec![0x73; BYTES];
        let mut staging = vec![vec![0; BYTES]; count];
        let start = title.as_ptr() as u64;
        let shadows: Vec<_> = staging
            .iter_mut()
            .map(|data| Shadow::unbacked(start, data.as_mut_ptr(), BYTES as u64, false))
            .collect();
        let references = shadows.iter().map(Arc::strong_count).collect();
        Self {
            batch: Batch::default(),
            expected: Vec::new(),
            shadows,
            references,
            title,
            _staging: staging,
        }
    }

    fn add(&mut self, index: usize, offset: usize, len: usize) {
        assert!(offset + len <= self.title.len());
        let from = self.title.as_ptr() as usize + offset;
        let to = from + len;
        let shadow = &self.shadows[index];
        self.batch.add(shadow, from, len);
        let old = self
            .expected
            .iter_mut()
            .find(|entry| entry.0 == shadow.id());
        if let Some((_, start, end)) = old {
            *start = (*start).min(from);
            *end = (*end).max(to);
        } else {
            self.expected.push((shadow.id(), from, to));
        }
    }

    fn write_address(&mut self, from: usize, to: usize) {
        self.batch.title_written_range(from, to);
        if from < to {
            let hits: Vec<_> = self
                .expected
                .iter()
                .filter(|(_, start, end)| *start < to && *end > from)
                .map(|&(id, _, _)| id)
                .collect();
            for id in hits {
                self.remove(id);
            }
        }
    }

    fn write(&mut self, offset: usize, len: usize) {
        let from = self.title.as_ptr() as usize + offset;
        self.write_address(from, from + len);
    }

    fn remove(&mut self, id: u64) {
        if let Some(i) = self.expected.iter().position(|entry| entry.0 == id) {
            self.expected.swap_remove(i);
        }
    }

    fn check(&self) {
        let current: Vec<_> = self
            .batch
            .refreshes
            .iter()
            .map(|(shadow, start, end)| (shadow.id(), *start, *end))
            .collect();
        assert_eq!(current, self.expected);
        assert_eq!(self.batch.index.len(), current.len());
        for (i, (shadow, _, _)) in self.batch.refreshes.iter().enumerate() {
            assert_eq!(
                self.batch.index.get(&(Arc::as_ptr(shadow) as usize)),
                Some(&i)
            );
        }
        for (shadow, baseline) in self.shadows.iter().zip(&self.references) {
            let pending = self
                .batch
                .index
                .contains_key(&(Arc::as_ptr(shadow) as usize));
            assert_eq!(Arc::strong_count(shadow), *baseline + usize::from(pending));
        }
    }
}

#[test]
fn pending_refreshes_follow_the_original_order_across_changes_and_disjoint_writes() {
    let mut f = Fixture::new(260);
    for i in 0..f.shadows.len() {
        f.add(i, 16 * i, 4);
    }
    for i in 0..64 {
        f.write(16 * (i % 8) + 4, 12);
    }
    for _ in 0..32 {
        f.write(16 * 11 + 6, 1);
    }
    let gap = f.title.as_ptr() as usize + 16 * 11 + 6;
    f.batch.front_intact = true;
    f.batch.ahead_omitted.push((gap, gap + 1));
    f.batch.textures.insert(17, (gap, gap + 1));
    f.write_address(gap, gap + 1);
    assert!(!f.batch.front_intact && f.batch.ahead_omitted.is_empty());
    assert!(f.batch.textures.is_empty());
    f.check();

    // Several disjoint writes leave a hole inside the address envelope. Extending
    // an old shadow can cover the whole hole even when both endpoints miss it.
    f.add(5, 16 * 100, 4);
    f.write_address(gap, gap + 1);
    for _ in 0..32 {
        f.write(16 * 120 + 8, 1);
    }
    f.add(200, 16 * 80, 4);
    f.write(16 * 120 + 8, 1);
    f.check();

    // Distinct identities may have the same range. A point matches only a write
    // straddling it; an empty write matches nothing including another point.
    let point = 7000;
    f.add(5, point, 0);
    f.add(200, point, 0);
    for (at, len) in [(point, 0), (point - 1, 1), (point, 1), (point - 1, 2)] {
        f.write(at, len);
        f.check();
    }
    f.write_address(usize::MAX - 1, usize::MAX);
    f.write_address(usize::MAX, usize::MAX);
    f.check();

    let mut state = 0x35af_29cb_u64;
    let mut next = |limit: usize| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 32) as usize % limit
    };
    for _ in 0..512 {
        let index = next(f.shadows.len());
        let at = next(BYTES - 64);
        match next(8) {
            0..=2 => f.add(index, at, next(64)),
            3 => {
                f.batch.flush_one(&f.shadows[index]);
                f.remove(f.shadows[index].id());
            }
            _ => f.write(at, next(64)),
        }
        f.check();
    }
    f.batch.flush();
    f.expected.clear();
    f.add(3, 28, 8);
    f.write(30, 1);
    f.check();
}

#[test]
fn a_proven_refresh_gap_survives_removals_and_expires_on_growth() {
    let mut f = Fixture::new(3);
    let base = f.title.as_ptr() as usize;
    f.add(0, 32, 4);
    f.add(1, 96, 4);
    f.add(2, 144, 4);
    f.write(48, 4);
    let gap = (base + 36, base + 96);
    assert_eq!(f.batch.refresh_gap, gap);

    f.batch.flush_one(&f.shadows[1]);
    f.remove(f.shadows[1].id());
    f.write(60, 2);
    assert_eq!(f.batch.refresh_gap, gap);
    f.add(0, 132, 4);
    assert_eq!(f.batch.refresh_gap, (0, 0));
    f.write(60, 2);
    f.check();

    f.write(60, 2);
    assert_eq!(f.batch.refresh_gap, (0, base + 144));
    f.add(1, 80, 0);
    assert_eq!(f.batch.refresh_gap, (0, 0));
    f.write(79, 2);
    f.check();
    f.write(80, 1);
    f.batch.flush();
    assert_eq!(f.batch.refresh_gap, (0, 0));
}

#[test]
fn overlapping_pending_refreshes_copy_bytes_in_the_pre_write_vector_order() {
    let title: [u8; 12] = [
        0x41, 0x42, 0x43, 0x44, 0xb1, 0xb2, 0xb3, 0xb4, 0xcc, 0xcd, 0xce, 0xcf,
    ];
    let mut observed = [0u8; 4];
    let start = title.as_ptr() as usize;
    // All destinations deliberately coincide: the last sequential refresh is visible.
    let left = Shadow::unbacked(start as u64, observed.as_mut_ptr(), 4, false);
    let middle = Shadow::unbacked((start + 4) as u64, observed.as_mut_ptr(), 4, false);
    let right = Shadow::unbacked((start + 8) as u64, observed.as_mut_ptr(), 4, false);
    let mut batch = Batch::default();
    batch.add(&right, start + 8, 4);
    batch.add(&middle, start + 4, 4);
    batch.add(&left, start, 4);
    batch.title_written_range(start, start + title.len());
    assert_eq!(observed, title[..4]);
    assert!(batch.refreshes.is_empty() && batch.index.is_empty());
}
