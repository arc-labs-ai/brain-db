//! Recent diagnostics and ACK clocks owned by one shard.

use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasher, Hash, RandomState};
use std::time::Instant;

use brain_core::derivation_timing::{self, Attempt, Sample, Stage};
use brain_core::MemoryId;
use brain_metadata::settlement_observations::{Observation, Observations};
use brain_metadata::WriteKey;
use brain_protocol::ops::memory::{
    InspectComposeUsage, InspectDerivationStage, InspectDerivationTiming,
};
use brain_storage::SpaceIdentity;
use parking_lot::Mutex;

use super::SlotKey;

type TraceKey = (SlotKey, MemoryId, u64);
type AckKey = (SpaceIdentity, u64, u32);

struct Recent<K, V> {
    hash: RandomState,
    slots: Box<[Option<(K, V)>]>,
}

impl<K: Hash + Eq, V> Recent<K, V> {
    fn new(capacity: usize) -> Self {
        Self {
            hash: RandomState::new(),
            slots: std::iter::repeat_with(|| None).take(capacity).collect(),
        }
    }

    fn slot(&self, key: K) -> usize {
        self.hash.hash_one(key) as usize % self.slots.len()
    }

    fn entry(&mut self, key: K, create: impl FnOnce() -> V) -> &mut V
    where
        K: Copy,
    {
        let i = self.slot(key);
        let slot = &mut self.slots[i];
        if slot.as_ref().is_none_or(|(held, _)| *held != key) {
            *slot = Some((key, create()));
        }
        &mut slot.as_mut().expect("slot populated").1
    }

    fn get_mut(&mut self, key: K) -> Option<&mut V>
    where
        K: Copy,
    {
        let i = self.slot(key);
        self.slots[i]
            .as_mut()
            .filter(|(held, _)| *held == key)
            .map(|(_, value)| value)
    }

    fn get(&self, key: K) -> Option<&V>
    where
        K: Copy,
    {
        self.slots[self.slot(key)]
            .as_ref()
            .filter(|(held, _)| *held == key)
            .map(|(_, value)| value)
    }
}

#[derive(Default)]
struct Trace {
    revision: u64,
    stages: [Option<Sample>; Stage::ALL.len()],
    usage: Option<[u64; 4]>,
    counted_in_cycle: u32,
}

impl Trace {
    fn new(revision: u64) -> Self {
        Self {
            revision,
            ..Self::default()
        }
    }

    fn inspect(&self) -> InspectDerivationTiming {
        InspectDerivationTiming {
            stages: Stage::ALL
                .into_iter()
                .filter_map(|stage| {
                    let sample = self.stages[stage as usize]?;
                    Some(InspectDerivationStage {
                        stage,
                        outcome: sample.outcome,
                        elapsed_ns: sample.elapsed.as_nanos().min(u128::from(u64::MAX)) as u64,
                    })
                })
                .collect(),
            compose_usage: self.usage.map(|[input, cached_input, output, reasoning]| {
                InspectComposeUsage {
                    input,
                    cached_input,
                    output,
                    reasoning,
                }
            }),
        }
    }
}

struct AckClocks {
    pending: HashMap<AckKey, (MemoryId, Instant)>,
    recent: VecDeque<AckKey>,
    limit: usize,
}

impl AckClocks {
    fn new(limit: usize) -> Self {
        Self {
            pending: HashMap::with_capacity(limit),
            recent: VecDeque::with_capacity(limit),
            limit,
        }
    }

    fn note(&mut self, key: AckKey, memory: MemoryId, at: Instant) {
        if self.pending.contains_key(&key) {
            return;
        }
        if self.recent.len() == self.limit {
            let expired = self.recent.pop_front().expect("full ACK history");
            self.pending.remove(&expired);
        }
        self.recent.push_back(key);
        self.pending.insert(key, (memory, at));
    }
}

pub struct DerivationTiming {
    acks: Mutex<AckClocks>,
    traces: Mutex<Recent<(SlotKey, MemoryId), Trace>>,
}

impl DerivationTiming {
    pub fn new(requests_per_shard: usize) -> Self {
        let ack_limit = requests_per_shard.saturating_mul(64).clamp(512, 8192);
        Self {
            acks: Mutex::new(AckClocks::new(ack_limit)),
            traces: Mutex::new(Recent::new(
                requests_per_shard.saturating_mul(8).clamp(128, 1024),
            )),
        }
    }

    pub fn inspect(&self, key: TraceKey) -> Option<InspectDerivationTiming> {
        let (key, memory, revision) = key;
        self.traces
            .lock()
            .get((key, memory))
            .filter(|trace| trace.revision == revision)
            .map(Trace::inspect)
    }

    pub fn pipeline(&self, key: TraceKey, attempt: &Attempt, usage: [u64; 4]) {
        let (key, memory, revision) = key;
        let mut traces = self.traces.lock();
        let trace = traces.entry((key, memory), || Trace::new(revision));
        if trace.revision > revision {
            return;
        }
        if trace.revision < revision {
            *trace = Trace::new(revision);
        }
        for stage in Stage::ALL {
            if !matches!(stage, Stage::EndToEnd | Stage::Consolidation) {
                trace.stages[stage as usize] = None;
            }
        }
        for stage in Stage::PIPELINE {
            trace.stages[stage as usize] = Some(attempt.sample(stage));
        }
        trace.usage = Some(usage);
        trace.counted_in_cycle &= 1 << Stage::EndToEnd as usize;
    }

    pub fn save(&self, key: TraceKey, stage: Stage, sample: Sample) {
        let (key, memory, revision) = key;
        let mut traces = self.traces.lock();
        let trace = traces.entry((key, memory), || Trace::new(revision));
        if trace.revision < revision {
            *trace = Trace::new(revision);
        }
        if trace.revision == revision {
            trace.stages[stage as usize] = Some(sample);
        }
    }

    pub fn consolidation(&self, key: SlotKey, memory: MemoryId, sample: Sample) {
        if let Some(trace) = self.traces.lock().get_mut((key, memory)) {
            trace.stages[Stage::Consolidation as usize] = Some(sample);
        }
    }

    pub fn post_stages(&self, key: TraceKey, cycle: &derivation_timing::Cycle) {
        let (key, memory, revision) = key;
        let mut traces = self.traces.lock();
        if let Some(trace) = traces
            .get_mut((key, memory))
            .filter(|trace| trace.revision == revision)
        {
            for stage in [
                Stage::EntityResolution,
                Stage::StatementIndexing,
                Stage::LexicalPublication,
                Stage::EndToEnd,
            ] {
                let bit = 1 << stage as usize;
                if let Some(sample) =
                    trace.stages[stage as usize].filter(|_| trace.counted_in_cycle & bit == 0)
                {
                    cycle.add(stage, sample);
                    trace.counted_in_cycle |= bit;
                }
            }
        }
    }

    pub fn record(&self, key: TraceKey, stage: Stage, sample: Sample) {
        derivation_timing::record(stage, sample.outcome, sample.elapsed);
        brain_workers::derivation_probe::trace_memory_stage(key.1, stage, sample);
        self.save(key, stage, sample);
    }

    /// Add a publication sample to the source revision held by the open trace.
    pub fn lexical_published(&self, key: SlotKey, memory: MemoryId, sample: Sample) {
        let stage = Stage::LexicalPublication;
        {
            let mut traces = self.traces.lock();
            let Some(trace) = traces.get_mut((key, memory)) else {
                return;
            };
            trace.stages[stage as usize] = Some(sample);
        }
        derivation_timing::record(stage, sample.outcome, sample.elapsed);
        brain_workers::derivation_probe::trace_memory_stage(memory, stage, sample);
    }

    pub fn measured(&self, key: SlotKey, observations: &Observations) {
        for &observation in observations {
            if let Observation::Measured {
                memory,
                source_revision,
                stage,
                sample,
            } = observation
            {
                self.record((key, memory, source_revision), stage, sample);
            }
        }
    }

    pub fn acknowledge(&self, identity: SpaceIdentity, observations: &Observations, at: Instant) {
        for &observation in observations {
            if let Observation::Accepted { write, memory } = observation {
                self.acks.lock().note(ack_key(identity, write), memory, at);
            }
        }
    }

    pub fn settled(
        &self,
        key: SlotKey,
        identity: SpaceIdentity,
        observations: &Observations,
        at: Instant,
    ) {
        for &observation in observations {
            if let Observation::Terminal { write, outcome } = observation {
                let clock = self.acks.lock().pending.remove(&ack_key(identity, write));
                if let Some((memory, ack)) = clock {
                    self.record(
                        (key, memory, write.lsn()),
                        Stage::EndToEnd,
                        Sample {
                            elapsed: at.saturating_duration_since(ack),
                            outcome,
                        },
                    );
                }
            }
        }
    }
}

fn ack_key(identity: SpaceIdentity, write: WriteKey) -> AckKey {
    (identity, write.lsn(), write.member())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_settled_write_consumes_only_its_own_ack_clock_once() {
        use brain_core::derivation_timing::Outcome;
        use brain_core::{NamespaceId, SpaceId};
        use brain_storage::NamespaceUuid;
        use std::time::Duration;
        use uuid::Uuid;

        let timing = DerivationTiming::new(1);
        let space = SpaceId(Uuid::from_bytes([7; 16]));
        let key = SlotKey::new(NamespaceId::from(1_u32), space).unwrap();
        let identity = SpaceIdentity::new(
            NamespaceUuid::from_bytes([8; 16]),
            space,
            Uuid::from_bytes([9; 16]),
        )
        .unwrap();
        let memory = MemoryId::pack(7, 1, 1);
        let write = WriteKey::new(3, 1);
        let ack = Instant::now();
        let mut observations = Observations::new();
        observations.push(Observation::Accepted { write, memory });
        timing.acknowledge(identity, &observations, ack);

        observations.clear();
        observations.push(Observation::Terminal {
            write: WriteKey::new(3, 2),
            outcome: Outcome::Success,
        });
        timing.settled(key, identity, &observations, ack + Duration::from_secs(1));
        assert!(timing.inspect((key, memory, 3)).is_none());

        observations.clear();
        observations.push(Observation::Terminal {
            write,
            outcome: Outcome::Failed,
        });
        timing.settled(key, identity, &observations, ack + Duration::from_secs(2));
        timing.settled(key, identity, &observations, ack + Duration::from_secs(3));
        let view = timing.inspect((key, memory, 3)).unwrap();
        assert_eq!(
            view.stages,
            [InspectDerivationStage {
                stage: Stage::EndToEnd,
                elapsed_ns: 2_000_000_000,
                outcome: Outcome::Failed,
            }]
        );
    }

    #[test]
    fn a_replaced_trace_cannot_be_read_for_another_memory() {
        let mut traces = Recent::new(1);
        traces.entry(1, || "first");
        traces.entry(2, || "second");
        assert_eq!(traces.get(1), None);
        assert_eq!(traces.get(2), Some(&"second"));
    }
}
