use crate::SpanRecord;
#[cfg(feature = "telemetry")]
use std::{cell::Cell, collections::VecDeque};

pub struct SpanRing {
    #[cfg(feature = "telemetry")]
    records: VecDeque<SpanRecord>,
    #[cfg(feature = "telemetry")]
    capacity: usize,
    #[cfg(feature = "telemetry")]
    dropped: Cell<u64>,
    #[cfg(feature = "telemetry")]
    sampled: Cell<u64>,
}

impl SpanRing {
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        #[cfg(feature = "telemetry")]
        {
            Self {
                records: VecDeque::with_capacity(capacity),
                capacity,
                dropped: Cell::new(0),
                sampled: Cell::new(0),
            }
        }
        #[cfg(not(feature = "telemetry"))]
        {
            let _capacity = capacity;
            Self {}
        }
    }

    #[cfg(feature = "telemetry")]
    pub fn push(&mut self, record: SpanRecord) {
        self.sampled.set(self.sampled.get().saturating_add(1));
        if self.records.len() == self.capacity {
            self.dropped.set(self.dropped.get().saturating_add(1));
        } else {
            self.records.push_back(record);
        }
    }

    #[cfg(not(feature = "telemetry"))]
    #[inline(always)]
    pub fn push(&mut self, _record: SpanRecord) {}

    #[cfg(feature = "telemetry")]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub fn drain_into(&mut self, target: &mut Vec<SpanRecord>) {
        #[cfg(feature = "telemetry")]
        {
            let count = (target.capacity() - target.len()).min(self.records.len());
            target.extend(self.records.drain(..count));
        }
        #[cfg(not(feature = "telemetry"))]
        {
            let _target = target;
        }
    }

    #[must_use]
    pub fn sampled(&self) -> u64 {
        #[cfg(feature = "telemetry")]
        {
            self.sampled.get()
        }
        #[cfg(not(feature = "telemetry"))]
        {
            0
        }
    }

    #[must_use]
    pub fn dropped(&self) -> u64 {
        #[cfg(feature = "telemetry")]
        {
            self.dropped.get()
        }
        #[cfg(not(feature = "telemetry"))]
        {
            0
        }
    }
}
