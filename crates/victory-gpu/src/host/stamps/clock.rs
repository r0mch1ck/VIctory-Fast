//! Conversion shared by the independent check query and every reported GPU span.

#[derive(Clone, Copy, Debug)]
pub(super) struct Calibration {
    pub(super) gpu: u64,
    pub(super) cpu: u64,
    pub(super) before: u64,
    pub(super) after: u64,
}

pub(super) struct Projection {
    first: Calibration,
    numerator: u64,
    denominator: u64,
    pub(super) tolerance: u64,
}

impl Projection {
    pub(super) fn new(
        first: Calibration,
        last: Calibration,
        cpu_hz: u64,
        gpu_hz: u64,
    ) -> Result<Self, &'static str> {
        if cpu_hz == 0 || gpu_hz == 0 {
            return Err("missing-clock-frequency");
        }
        let tolerance = cpu_hz / 5_000; // 200 microseconds.
        for point in [first, last] {
            if point.before > point.after
                || point.cpu < point.before.saturating_sub(tolerance)
                || point.cpu > point.after.saturating_add(tolerance)
            {
                return Err("calibration-cpu-outside-call");
            }
        }
        let gpu_delta = last
            .gpu
            .checked_sub(first.gpu)
            .ok_or("nonmonotonic-calibration")?;
        let cpu_delta = last
            .cpu
            .checked_sub(first.cpu)
            .ok_or("nonmonotonic-calibration")?;
        let (numerator, denominator) = match (gpu_delta, cpu_delta) {
            (0, _) => (cpu_hz, gpu_hz),
            (_, 0) => return Err("nonmonotonic-calibration"),
            _ => (cpu_delta, gpu_delta),
        };
        Ok(Self {
            first,
            numerator,
            denominator,
            tolerance,
        })
    }

    pub(super) fn place(&self, gpu: u64) -> Option<u64> {
        let delta = u128::from(gpu.abs_diff(self.first.gpu)) * u128::from(self.numerator)
            / u128::from(self.denominator);
        let delta = u64::try_from(delta).ok()?;
        if gpu < self.first.gpu {
            self.first.cpu.checked_sub(delta)
        } else {
            self.first.cpu.checked_add(delta)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ClockWitness {
    pub(crate) sent: u64,
    pub(crate) done: u64,
    pub(crate) projected: u64,
    pub(crate) tolerance: u64,
    pub(crate) fence: u64,
    pub(crate) completed: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GpuClock {
    Verified(ClockWitness),
    Conflict(ClockWitness),
    Wide(ClockWitness),
    Unavailable(&'static str),
}

impl GpuClock {
    pub(crate) const NO_SUBMISSIONS: Self = Self::Unavailable("no-submissions");

    pub(super) fn check(
        projection: &Projection,
        raw: u64,
        sent: u64,
        done: u64,
        fence: u64,
        completed: u64,
    ) -> Self {
        if fence == 0 || completed < fence || completed == u64::MAX || done < sent {
            return Self::Unavailable("validation-fence-unconfirmed");
        }
        if raw == 0 {
            return Self::Unavailable("missing-validation-query");
        }
        let Some(projected) = projection.place(raw) else {
            return Self::Unavailable("clock-projection-overflow");
        };
        let tolerance = projection.tolerance;
        let witness = ClockWitness {
            sent,
            done,
            projected,
            tolerance,
            fence,
            completed,
        };
        if projected < sent.saturating_sub(tolerance) || projected > done.saturating_add(tolerance)
        {
            Self::Conflict(witness)
        } else if done - sent > tolerance {
            Self::Wide(witness)
        } else {
            Self::Verified(witness)
        }
    }

    pub(crate) fn reason(self) -> &'static str {
        match self {
            Self::Verified(_) => "completed-direct-query",
            Self::Conflict(_) => "completed-query-outside-cpu-bracket",
            Self::Wide(_) => "validation-bracket-too-wide",
            Self::Unavailable(reason) => reason,
        }
    }

    pub(crate) fn witness(self) -> Option<ClockWitness> {
        match self {
            Self::Verified(w) | Self::Conflict(w) | Self::Wide(w) => Some(w),
            Self::Unavailable(_) => None,
        }
    }
}

pub(crate) struct GpuTimes {
    pub(crate) spans: Vec<(u64, u64)>,
    pub(crate) clock: GpuClock,
}

impl GpuTimes {
    pub(crate) fn unavailable(reason: &'static str) -> Self {
        Self {
            spans: Vec::new(),
            clock: GpuClock::Unavailable(reason),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair(gpu: u64, cpu: u64) -> Calibration {
        Calibration {
            gpu,
            cpu,
            before: cpu - 1,
            after: cpu + 1,
        }
    }

    #[test]
    fn the_same_projection_certifies_or_rejects_a_completed_query() {
        let map = Projection::new(
            pair(10_000, 10_000),
            pair(20_000, 11_000),
            10_000_000,
            100_000_000,
        )
        .unwrap();
        assert_eq!(map.tolerance, 2_000);
        let check = |gpu, start, end| GpuClock::check(&map, gpu, start, end, 1, 1);
        assert!(matches!(
            check(15_000, 10_300, 10_700),
            GpuClock::Verified(_)
        ));
        assert!(matches!(
            check(35_001, 10_300, 10_500),
            GpuClock::Verified(_)
        ));
        assert!(matches!(
            check(35_010, 10_300, 10_500),
            GpuClock::Conflict(_)
        ));
        assert!(matches!(check(15_000, 8_000, 11_000), GpuClock::Wide(_)));
        assert!(matches!(
            check(90_000, 8_000, 11_000),
            GpuClock::Conflict(_)
        ));
        assert!(matches!(check(0, 10_300, 10_700), GpuClock::Unavailable(_)));
        assert!(matches!(
            GpuClock::check(&map, 15_000, 10_300, 10_700, 3, 2),
            GpuClock::Unavailable(_)
        ));
        assert!(matches!(
            GpuClock::check(&map, 15_000, 10_300, 10_700, 3, u64::MAX),
            GpuClock::Unavailable(_)
        ));
    }

    #[test]
    fn calibration_rejects_bad_domains_and_uses_the_actual_clock_frequencies() {
        let base = pair(u64::MAX - 5_000, u64::MAX - 6_000);
        let map = Projection::new(base, base, 2_000_000, 1_000_000).unwrap();
        assert_eq!(map.tolerance, 400);
        assert_eq!(map.place(base.gpu - 1), Some(base.cpu - 2));
        assert_eq!(map.place(base.gpu + 1), Some(base.cpu + 2));
        assert_eq!(map.place(u64::MAX), None);
        assert!(Projection::new(base, base, 0, 1).is_err());
        assert!(Projection::new(pair(1, 9_000), pair(0, 9_001), 10_000_000, 100_000_000).is_err());
        let bad = Calibration {
            cpu: 25_000,
            ..pair(1, 12_000)
        };
        assert!(Projection::new(bad, bad, 10_000_000, 100_000_000).is_err());
    }

    #[test]
    fn a_verified_clock_keeps_the_gpu_span_in_the_written_trace() {
        let map =
            Projection::new(pair(100, 10_000), pair(200, 11_000), 10_000_000, 1_000_000).unwrap();
        let clock = GpuClock::check(&map, 150, 10_400, 10_600, 1, 1);
        assert!(matches!(clock, GpuClock::Verified(_)));
        let spans = vec![(map.place(140).unwrap(), map.place(160).unwrap())];
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("clock.json");
        crate::timeline::write_clock_test(&file, GpuTimes { spans, clock }, 10_200, 10_800, 9, 0);
        let json = std::fs::read_to_string(&file).unwrap();
        assert!(json.contains("\"status\":\"available\",\"reason\":\"completed-direct-query\""));
        assert!(json.contains("\"name\":\"submission 9\""));
    }
}
