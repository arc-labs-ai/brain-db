//! Finished compositions of members a phase prepared but did not commit.
//!
//! A member whose detection and composition completed, and which a deferral,
//! a phase boundary or a stopped settlement left queued, keeps its results
//! here. The next attempt of the same memory resumes from them instead of
//! calling the provider again, provided every input the composition read is
//! unchanged: the derivation key, the source revision, the schema
//! generation, the source context, the ingestion time, the preceding turns
//! and the text. A changed input discards the kept results.
//!
//! The known properties offered are the one input a resumed member carries
//! rather than matches: it resumes with the offer its composition read, and
//! the lane's offer check rereads the current cells before it commits, as it
//! does for a member composed beside the writes that changed them. A member
//! whose offer has gone stale is composed again there.
//!
//! The store holds at most its byte budget, charged per entry as the bytes
//! the member's preparation reserves; the oldest entries leave first, and an
//! entry larger than the whole budget is not kept.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use brain_core::nodes::assertion_derivation::{
    ComposedAssertions, DerivationAttemptContext, DetectedSpans,
};
use brain_core::MemoryId;

use super::space_permits::preparation_bytes;
use crate::workers::space_derivation::{ActiveDerivationInput, SpaceDerivationTarget};

type Key = (SpaceDerivationTarget, MemoryId);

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

    fn into_stages(
        self,
    ) -> (
        Arc<DerivationAttemptContext>,
        DetectedSpans,
        ComposedAssertions,
    ) {
        (self.attempt, self.findings, self.composed)
    }
}

struct Entry {
    kept: KeptComposition,
    bytes: u64,
    sequence: u64,
}

pub struct KeptCompositions {
    budget: u64,
    held: u64,
    next_sequence: u64,
    entries: HashMap<Key, Entry>,
    /// Keys in the order they were kept, oldest first.
    order: BTreeMap<u64, Key>,
}

impl KeptCompositions {
    pub fn new(budget: u64) -> Self {
        Self {
            budget,
            held: 0,
            next_sequence: 0,
            entries: HashMap::new(),
            order: BTreeMap::new(),
        }
    }

    /// Keeps the memory's finished results, replacing any it held, and drops
    /// the oldest entries until the store fits its budget.
    pub fn keep(&mut self, target: SpaceDerivationTarget, kept: KeptComposition) {
        let key = (target, kept.attempt.key().memory_id());
        self.remove(key);
        let bytes = preparation_bytes(kept.text.len());
        if bytes > self.budget {
            return;
        }
        while self.held + bytes > self.budget {
            let Some((_, oldest)) = self.order.pop_first() else {
                break;
            };
            if let Some(entry) = self.entries.remove(&oldest) {
                self.held -= entry.bytes;
            }
        }
        let sequence = self.next_sequence;
        self.next_sequence += 1;
        self.held += bytes;
        self.order.insert(sequence, key);
        self.entries.insert(
            key,
            Entry {
                kept,
                bytes,
                sequence,
            },
        );
    }

    /// The memory's kept results, with the attempt that produced them, when
    /// `input` presents the same inputs they were produced from. The entry
    /// leaves the store either way.
    pub fn take(
        &mut self,
        target: SpaceDerivationTarget,
        input: &ActiveDerivationInput,
    ) -> Option<(
        Arc<DerivationAttemptContext>,
        DetectedSpans,
        ComposedAssertions,
    )> {
        let kept = self.remove((target, input.memory_id()))?;
        kept.serves(input).then(|| kept.into_stages())
    }

    /// Drops every result kept for a space that no longer exists.
    pub fn forget_target(&mut self, target: SpaceDerivationTarget) {
        let keys: Vec<_> = self
            .entries
            .keys()
            .filter(|(kept, _)| *kept == target)
            .copied()
            .collect();
        for key in keys {
            self.remove(key);
        }
    }

    fn remove(&mut self, key: Key) -> Option<KeptComposition> {
        let entry = self.entries.remove(&key)?;
        self.order.remove(&entry.sequence);
        self.held -= entry.bytes;
        Some(entry.kept)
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

    use super::{preparation_bytes, KeptComposition, KeptCompositions};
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

    #[test]
    fn kept_results_stay_within_the_budget_and_the_oldest_leave_first() {
        let mut kept = KeptCompositions::new(2 * entry_bytes());
        for slot in 1..=3 {
            kept.keep(target(), finished(&input(slot, 1)));
            assert!(kept.held <= 2 * entry_bytes());
        }
        assert_eq!(kept.entries.len(), 2);
        assert!(kept.take(target(), &input(1, 1)).is_none());
        assert!(kept.take(target(), &input(2, 1)).is_some());
        assert!(kept.take(target(), &input(3, 1)).is_some());
        assert_eq!((kept.held, kept.order.len()), (0, 0));
    }

    #[test]
    fn a_result_larger_than_the_whole_budget_is_not_kept() {
        let mut kept = KeptCompositions::new(entry_bytes() - 1);
        kept.keep(target(), finished(&input(1, 1)));
        assert_eq!((kept.entries.len(), kept.held), (0, 0));
    }

    #[test]
    fn a_changed_input_discards_the_kept_result() {
        let mut kept = KeptCompositions::new(4 * entry_bytes());
        kept.keep(target(), finished(&input(1, 1)));
        assert!(kept.take(target(), &input(1, 2)).is_none());
        assert!(kept.take(target(), &input(1, 1)).is_none());
        assert_eq!(kept.held, 0);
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
        let mut kept = KeptCompositions::new(4 * entry_bytes());
        kept.keep(target(), finished(&offering("$48,000")));
        let (attempt, _, _) = kept
            .take(target(), &offering("$45,000"))
            .expect("a changed offer alone keeps the result");
        assert_eq!(attempt.known_properties(), &cell("$48,000"));
        assert_eq!(kept.held, 0);
    }

    #[test]
    fn keeping_a_memory_again_replaces_its_earlier_result() {
        let mut kept = KeptCompositions::new(4 * entry_bytes());
        kept.keep(target(), finished(&input(1, 1)));
        kept.keep(target(), finished(&input(1, 2)));
        assert_eq!((kept.entries.len(), kept.held), (1, entry_bytes()));
        assert!(kept.take(target(), &input(1, 2)).is_some());
    }
}
