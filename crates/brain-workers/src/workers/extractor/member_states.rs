//! The worker's state of each member between its owner's queue row and its
//! commit.
//!
//! A loaded member is prepared by one attempt at a time:
//! [`MemberStates::prepare`] holds it [`MemberState::Preparing`] until that
//! preparation ends, and refuses a second preparation of it meanwhile, so a
//! member reloaded while its preparation still runs stays queued.
//!
//! A member whose detection and composition completed, and which a deferral,
//! a lane that ended or a refused commit left queued, is
//! [`MemberState::Kept`] with its results. Its next preparation resumes from
//! them instead of calling the provider again, provided every input the
//! composition read is unchanged: the derivation key, the source revision,
//! the schema generation, the source context, the ingestion time, the
//! preceding turns and the text. A changed input discards the kept results.
//! Results that arrive while another preparation of the member runs are
//! dropped: that preparation read the member's current inputs.
//!
//! The known properties offered are the one input a resumed member carries
//! rather than matches: it resumes with the offer its composition read, and
//! the lane's offer check rereads the current cells before it commits, as it
//! does for a member composed beside the writes that changed them. A member
//! whose offer has gone stale is composed again there.
//!
//! Kept results hold at most the store's byte budget, charged per entry as
//! the bytes the member's preparation reserves; the oldest leave first, and
//! results larger than the whole budget are not kept.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use brain_core::nodes::assertion_derivation::{
    ComposedAssertions, DerivationAttemptContext, DetectedSpans,
};
use brain_core::MemoryId;
use parking_lot::Mutex;

use super::space_permits::preparation_bytes;
use crate::workers::space_derivation::{ActiveDerivationInput, SpaceDerivationTarget};

type Key = (SpaceDerivationTarget, MemoryId);

type Stages = (
    Arc<DerivationAttemptContext>,
    DetectedSpans,
    ComposedAssertions,
);

/// The completed stage results of one attempt, with the inputs they were
/// produced from.
pub struct KeptComposition {
    attempt: Arc<DerivationAttemptContext>,
    text: Arc<str>,
    findings: DetectedSpans,
    composed: ComposedAssertions,
}

impl KeptComposition {
    pub fn new(
        attempt: Arc<DerivationAttemptContext>,
        text: Arc<str>,
        findings: DetectedSpans,
        composed: ComposedAssertions,
    ) -> Self {
        Self {
            attempt,
            text,
            findings,
            composed,
        }
    }

    /// Whether `input` presents the composition with the inputs these
    /// results were produced from, its offer of known properties aside.
    fn serves(&self, input: &ActiveDerivationInput) -> bool {
        let attempt = input.attempt();
        let kept = self.attempt.as_ref();
        kept.key() == attempt.key()
            && kept.source_revision() == attempt.source_revision()
            && kept.schema_generation_id() == attempt.schema_generation_id()
            && kept.ingested_at() == attempt.ingested_at()
            && kept.source_context() == attempt.source_context()
            && kept.preceding_turns() == attempt.preceding_turns()
            && *self.text == **input.text()
    }

    fn into_stages(self) -> Stages {
        (self.attempt, self.findings, self.composed)
    }
}

/// Kept results with their charge and their place in the eviction order.
struct Kept {
    composition: KeptComposition,
    bytes: u64,
    sequence: u64,
}

/// Where a member stands in the worker between its queue row and its commit.
/// A member with no state is queued with nothing kept.
enum MemberState {
    /// One preparation of the member runs, holding the results kept for it
    /// until that preparation resumes from them.
    Preparing(Option<Kept>),
    /// Finished results of a preparation that was not committed.
    Kept(Kept),
}

pub struct MemberStates {
    budget: u64,
    held: u64,
    next_sequence: u64,
    states: HashMap<Key, MemberState>,
    /// Members holding kept results, in the order they were kept, oldest
    /// first.
    order: BTreeMap<u64, Key>,
}

impl MemberStates {
    pub fn new(budget: u64) -> Self {
        Self {
            budget,
            held: 0,
            next_sequence: 0,
            states: HashMap::new(),
            order: BTreeMap::new(),
        }
    }

    /// Begins the member's one preparation; `None` while another runs. The
    /// member is Preparing until the returned preparation drops.
    pub fn prepare(
        states: &Mutex<Self>,
        target: SpaceDerivationTarget,
        memory: MemoryId,
    ) -> Option<Preparation<'_>> {
        let key = (target, memory);
        let mut locked = states.lock();
        let kept = match locked.states.remove(&key) {
            Some(MemberState::Preparing(kept)) => {
                locked.states.insert(key, MemberState::Preparing(kept));
                return None;
            }
            Some(MemberState::Kept(kept)) => Some(kept),
            None => None,
        };
        locked.states.insert(key, MemberState::Preparing(kept));
        Some(Preparation { states, key })
    }

    /// Keeps the member's finished results, replacing any it held, and drops
    /// the oldest results until the store fits its budget. Results of a
    /// member with a preparation running are dropped.
    pub fn keep(&mut self, target: SpaceDerivationTarget, composition: KeptComposition) {
        let key = (target, composition.attempt.key().memory_id());
        if matches!(self.states.get(&key), Some(MemberState::Preparing(_))) {
            return;
        }
        self.discard(key);
        let bytes = preparation_bytes(composition.text.len());
        if bytes > self.budget {
            return;
        }
        while self.held + bytes > self.budget {
            let Some((_, oldest)) = self.order.first_key_value() else {
                break;
            };
            let oldest = *oldest;
            self.discard(oldest);
        }
        let sequence = self.next_sequence;
        self.next_sequence += 1;
        self.held += bytes;
        self.order.insert(sequence, key);
        self.states.insert(
            key,
            MemberState::Kept(Kept {
                composition,
                bytes,
                sequence,
            }),
        );
    }

    /// Drops every result kept for a space that no longer exists.
    pub fn forget_target(&mut self, target: SpaceDerivationTarget) {
        let keys: Vec<_> = self
            .order
            .values()
            .filter(|(kept, _)| *kept == target)
            .copied()
            .collect();
        for key in keys {
            self.discard(key);
        }
    }

    /// Releases the member's kept results; a Preparing member stays
    /// Preparing with none.
    fn discard(&mut self, key: Key) -> Option<KeptComposition> {
        let kept = match self.states.remove(&key)? {
            MemberState::Kept(kept) => kept,
            MemberState::Preparing(kept) => {
                self.states.insert(key, MemberState::Preparing(None));
                kept?
            }
        };
        self.release(&kept);
        Some(kept.composition)
    }

    fn release(&mut self, kept: &Kept) {
        self.order.remove(&kept.sequence);
        self.held -= kept.bytes;
    }
}

/// A member's preparation: the member is Preparing while this lives.
pub struct Preparation<'a> {
    states: &'a Mutex<MemberStates>,
    key: Key,
}

impl Preparation<'_> {
    /// The results kept for the member, with the attempt that produced them,
    /// when `input` presents the same inputs they were produced from. The
    /// kept results are released either way.
    pub fn resume(&self, input: &ActiveDerivationInput) -> Option<Stages> {
        let mut states = self.states.lock();
        let Some(MemberState::Preparing(kept)) = states.states.get_mut(&self.key) else {
            return None;
        };
        let kept = kept.take()?;
        states.release(&kept);
        kept.composition
            .serves(input)
            .then(|| kept.composition.into_stages())
    }
}

impl Drop for Preparation<'_> {
    /// The preparation ends: results it did not resume from stay kept.
    fn drop(&mut self) {
        let mut states = self.states.lock();
        if let Some(MemberState::Preparing(Some(kept))) = states.states.remove(&self.key) {
            states.states.insert(self.key, MemberState::Kept(kept));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use brain_core::nodes::assertion_derivation::{
        AssertionSchema, ComposeLimits, ComposedAssertions, DerivationAttemptContext,
        DerivationGeneration, DerivationKey, DetectedSpans, DetectionLabel, DetectionLabelGroup,
        DetectionLabelId, LabelGroupKind, SchemaGenerationId, SchemaViewLimits,
    };
    use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId, SubjectId};

    use parking_lot::Mutex;

    use super::{preparation_bytes, KeptComposition, MemberStates, Stages};
    use crate::workers::space_derivation::{ActiveDerivationInput, SpaceDerivationTarget};

    const TEXT: &str = "Alice Johnson met Bob Smith";

    fn target() -> SpaceDerivationTarget {
        SpaceDerivationTarget::new(NamespaceId::from(7), SpaceId::from([0x5A; 16]))
    }

    fn input(slot: u64, source_revision: u64) -> ActiveDerivationInput {
        let key = DerivationKey::new(
            MemoryId::pack(7, slot, 1),
            DerivationGeneration::new(1).unwrap(),
        )
        .unwrap();
        let schema = AssertionSchema::new(
            SchemaGenerationId::from_bytes([1; 32]),
            vec![DetectionLabelGroup {
                key: "fixture_group".into(),
                kind: LabelGroupKind::Entity,
                labels: vec![DetectionLabel {
                    id: DetectionLabelId(0),
                    key: "fixture_label".into(),
                    prompt: "fixture label".into(),
                    entity_type: None,
                }]
                .into_boxed_slice(),
            }]
            .into_boxed_slice(),
            Box::default(),
            SchemaViewLimits {
                max_entries: 8,
                max_text_bytes: 64,
            },
        )
        .unwrap();
        let attempt = DerivationAttemptContext::new(
            key,
            source_revision,
            None,
            brain_core::nodes::IngestedAt::from_commit_clock(0),
            Arc::new(schema),
        )
        .unwrap();
        ActiveDerivationInput::new(
            attempt,
            TEXT.into(),
            "acme".into(),
            SessionId::from(3),
            MemoryKind::Episodic,
            Some(SubjectId::from_bytes([0x5B; 16])),
        )
    }

    fn finished(input: &ActiveDerivationInput) -> KeptComposition {
        let attempt = input.attempt();
        let findings = DetectedSpans::new(
            Vec::new(),
            attempt.schema().detection_labels(),
            input.text(),
            0,
        )
        .unwrap();
        let composed = ComposedAssertions::new(
            Vec::new(),
            ComposeLimits {
                max_candidates: 4,
                max_roles: 8,
            },
        )
        .unwrap();
        KeptComposition::new(
            Arc::new(attempt.clone()),
            Arc::clone(input.text()),
            findings,
            composed,
        )
    }

    fn entry_bytes() -> u64 {
        preparation_bytes(TEXT.len())
    }

    fn states(budget: u64) -> Mutex<MemberStates> {
        Mutex::new(MemberStates::new(budget))
    }

    fn keep(states: &Mutex<MemberStates>, input: &ActiveDerivationInput) {
        states.lock().keep(target(), finished(input));
    }

    /// A preparation of the input's memory that resumes from what was kept.
    fn resume(states: &Mutex<MemberStates>, input: &ActiveDerivationInput) -> Option<Stages> {
        MemberStates::prepare(states, target(), input.memory_id())
            .expect("no other preparation runs")
            .resume(input)
    }

    fn held(states: &Mutex<MemberStates>) -> (usize, u64) {
        let states = states.lock();
        assert_eq!(states.order.len(), states.states.len());
        (states.states.len(), states.held)
    }

    #[test]
    fn kept_results_stay_within_the_budget_and_the_oldest_leave_first() {
        let states = states(2 * entry_bytes());
        for slot in 1..=3 {
            keep(&states, &input(slot, 1));
            assert!(held(&states).1 <= 2 * entry_bytes());
        }
        assert_eq!(held(&states).0, 2);
        assert!(resume(&states, &input(1, 1)).is_none());
        assert!(resume(&states, &input(2, 1)).is_some());
        assert!(resume(&states, &input(3, 1)).is_some());
        assert_eq!(held(&states), (0, 0));
    }

    #[test]
    fn a_result_larger_than_the_whole_budget_is_not_kept() {
        let states = states(entry_bytes() - 1);
        keep(&states, &input(1, 1));
        assert_eq!(held(&states), (0, 0));
    }

    #[test]
    fn a_changed_input_discards_the_kept_result() {
        let states = states(4 * entry_bytes());
        keep(&states, &input(1, 1));
        assert!(resume(&states, &input(1, 2)).is_none());
        assert!(resume(&states, &input(1, 1)).is_none());
        assert_eq!(held(&states), (0, 0));
    }

    #[test]
    fn a_changed_offer_resumes_the_kept_result_with_the_offer_it_read() {
        use brain_core::nodes::{KnownProperties, KnownProperty};

        let cell = |value| {
            KnownProperties::new([
                KnownProperty::new("Acme Corp", "contract price", Some(value)).unwrap(),
            ])
        };
        let offering = |value| {
            let input = input(1, 1);
            ActiveDerivationInput::new(
                input.attempt().clone().with_known_properties(cell(value)),
                Arc::clone(input.text()),
                input.namespace_name().to_owned(),
                input.session_id(),
                input.kind(),
                input.subject(),
            )
        };
        let states = states(4 * entry_bytes());
        keep(&states, &offering("$48,000"));
        let (attempt, _, _) =
            resume(&states, &offering("$45,000")).expect("a changed offer alone keeps the result");
        assert_eq!(attempt.known_properties(), &cell("$48,000"));
        assert_eq!(held(&states), (0, 0));
    }

    #[test]
    fn keeping_a_memory_again_replaces_its_earlier_result() {
        let states = states(4 * entry_bytes());
        keep(&states, &input(1, 1));
        keep(&states, &input(1, 2));
        assert_eq!(held(&states), (1, entry_bytes()));
        assert!(resume(&states, &input(1, 2)).is_some());
    }

    #[test]
    fn a_member_is_prepared_by_one_preparation_at_a_time() {
        let states = states(4 * entry_bytes());
        let memory = input(1, 1).memory_id();
        let running = MemberStates::prepare(&states, target(), memory).expect("first preparation");
        assert!(MemberStates::prepare(&states, target(), memory).is_none());
        let other = input(2, 1).memory_id();
        assert!(MemberStates::prepare(&states, target(), other).is_some());
        drop(running);
        assert!(MemberStates::prepare(&states, target(), memory).is_some());
        assert_eq!(held(&states), (0, 0));
    }

    #[test]
    fn a_preparation_that_did_not_resume_leaves_the_results_kept() {
        let states = states(4 * entry_bytes());
        keep(&states, &input(1, 1));
        drop(MemberStates::prepare(
            &states,
            target(),
            input(1, 1).memory_id(),
        ));
        assert_eq!(held(&states), (1, entry_bytes()));
        assert!(resume(&states, &input(1, 1)).is_some());
    }

    #[test]
    fn results_arriving_while_the_member_is_prepared_again_are_dropped() {
        let states = states(4 * entry_bytes());
        let running = MemberStates::prepare(&states, target(), input(1, 1).memory_id());
        keep(&states, &input(1, 1));
        drop(running);
        assert_eq!(held(&states), (0, 0));
    }
}
