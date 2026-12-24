use std::{cell::Cell, time::Instant};

use brain_protocol::receipt::{Stage, StageTimings};

pub struct StageClock {
    start: Instant,
    last: Cell<Instant>,
    us: [Cell<u32>; Stage::COUNT],
    marked: Cell<u16>,
    twice: Cell<u8>,
}

impl StageClock {
    #[must_use]
    pub fn start() -> Self {
        let now = Instant::now();
        Self {
            start: now,
            last: Cell::new(now),
            us: std::array::from_fn(|_| Cell::new(0)),
            marked: Cell::new(0),
            twice: Cell::new(0),
        }
    }

    pub fn mark(&self, stage: Stage) {
        self.mark_at(stage, Instant::now());
    }

    /// Mark a stage at the time it ended on the worker serving the request.
    /// An end before the previous mark records zero without moving the clock back.
    pub fn mark_at(&self, stage: Stage, now: Instant) {
        let index = stage as usize;
        let bit = 1 << index;
        let marked = self.marked.get();
        if marked & bit != 0 {
            self.twice.set(self.twice.get().saturating_add(1));
            return;
        }
        let previous = self.last.get();
        let now = now.max(previous);
        self.last.set(now);
        let elapsed_us = now.duration_since(self.start).as_micros()
            - previous.duration_since(self.start).as_micros();
        self.us[index].set(u32::try_from(elapsed_us).unwrap_or(u32::MAX));
        self.marked.set(marked | bit);
    }

    #[must_use]
    pub fn finish(self) -> (StageTimings, u64) {
        let marked = self.marked.get();
        let timings = StageTimings::new(std::array::from_fn(|index| {
            (marked & (1 << index) != 0).then(|| u64::from(self.us[index].get()))
        }));
        let total = self.last.get().duration_since(self.start);
        (
            timings,
            u64::try_from(total.as_micros()).unwrap_or(u64::MAX),
        )
    }

    #[must_use]
    pub fn duplicate_marks(&self) -> u8 {
        self.twice.get()
    }
}
