use std::cell::Cell;

use brain_core::nodes::statement::INLINE_EVIDENCE_CAP;
use brain_core::{
    ClaimModality, Entity, EntityId, EntityType, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId,
    Polarity, PredicateId, Statement, StatementKind, StatementObject, SubjectRef,
};
use proptest::prelude::*;
use redb::{ReadableTable, WriteTransaction};
use smallvec::SmallVec;

use super::{ReadInstant, RefusalCounts, StepEdge, StepEnd, StepFar, StepOutcome, StepRead};
use crate::entity::types::entity_type_intern;
use crate::schema::predicate::predicate_intern_open;
use crate::tables::entity_mention::{
    fixture_entity_keys, InventoryBudget, LinkEnd, ScopedRecallInventory,
};
use crate::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
use crate::tables::scope::{RowScope, TypeScope};
use crate::tables::statement::{
    object_index_bounds, OpenStatementRows, STATEMENTS_BY_OBJECT_ENTITY_TABLE,
};

const SPACE: [u8; 16] = [0xC3; 16];
const T0: u64 = 1_700_000_000_000_000_000;
const AT: ReadInstant = ReadInstant::at_unix_nanos(T0 + 10);

/// A clinical space. Maria is prescribed apixaban (cited by an admitted and
/// an unadmitted memory); aspirin, superseded by a denial; warfarin, a
/// prescription that ended before the read; heparin, only intended; and
/// ibuprofen, cited only by a memory the reader may not read. Dr Brandt
/// sees five patients, and one memory claims to see Maria.
struct Ward {
    _dir: tempfile::TempDir,
    db: crate::MetadataDb,
    scope: RowScope,
    maria: EntityId,
    brandt: EntityId,
    apixaban: EntityId,
    prescribe: PredicateId,
    intend: PredicateId,
    see: PredicateId,
    admitted: MemoryId,
    withheld: MemoryId,
}

fn put_memory(wtxn: &WriteTransaction, scope: RowScope, id: MemoryId) {
    let memory = MemoryMetadata::new_active(
        id,
        brain_core::NamespaceId::from(scope.namespace_id),
        scope.space_id_bytes.into(),
        brain_core::SessionId::NONE,
        0,
        1,
        None,
        brain_core::TrustTier::Observed,
        brain_core::MemoryKind::Episodic,
        [0; 16],
        0.5,
        0,
        T0,
    );
    wtxn.open_table(MEMORIES_TABLE)
        .unwrap()
        .insert(&id.to_be_bytes(), &memory)
        .unwrap();
    memory_scope_index_put(
        wtxn,
        scope.namespace_id,
        scope.space_id_bytes,
        id.to_be_bytes(),
    )
    .unwrap();
}

fn cite(claim: &mut Statement, memories: &[MemoryId]) {
    let mut entries = SmallVec::new();
    for memory in memories {
        entries.push(EvidenceEntry {
            memory_id: *memory,
            source_group: brain_core::SourceGroup::from_group_id(1),
            confidence_milli: 0,
            timestamp_unix_nanos: 0,
            extractor_id: ExtractorId::from(0),
        });
    }
    claim.evidence = EvidenceRef::Inline(Box::new(entries));
}

fn claim(subject: SubjectRef, predicate: PredicateId, object: EntityId) -> Statement {
    Statement::new_root(
        brain_core::StatementId::new(),
        StatementKind::Fact,
        subject,
        predicate,
        StatementObject::Entity(object),
        brain_core::Polarity::Affirmed,
        brain_core::TrustTier::Observed,
        brain_core::WriterChannel::first_party(1),
        0.9,
        EvidenceRef::default(),
        ExtractorId::from(0),
        T0,
        1,
    )
}

impl Ward {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("m.redb"))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(fixture_entity_keys()))
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let wtxn = db.statement_write_txn().unwrap();
        let namespace_id = crate::namespace::namespace_intern_or_get(&wtxn, "ward", T0)
            .unwrap()
            .raw();
        let scope = RowScope::from_bytes(namespace_id, SPACE);
        crate::registry::space_create(
            &wtxn,
            db.space_keys(),
            namespace_id,
            SPACE,
            "ward".into(),
            T0,
            None,
        )
        .unwrap();
        crate::registry::create_generation_session(&wtxn, scope, 1, T0, None).unwrap();
        let drug = entity_type_intern(
            &wtxn,
            TypeScope::space(namespace_id, SPACE),
            "drug",
            vec![1],
            T0,
        )
        .unwrap();
        let entity = |name: &str, class| {
            let id = EntityId::new();
            let entity = Entity::new_active(
                id,
                class,
                name.to_owned(),
                crate::entity::ops::normalize_name(name),
                T0,
            );
            crate::entity::ops::entity_put_named(
                &wtxn,
                &fixture_entity_keys(),
                scope,
                &entity,
                Some(crate::tables::entity_mention::FIXTURE_SUBJECT),
                brain_core::SessionId(1),
                MemoryId::from_raw(0),
                T0,
            )
            .unwrap();
            id
        };
        let maria = entity("Maria", EntityType::PERSON_ID);
        let brandt = entity("Dr. Lena Brandt", EntityType::PERSON_ID);
        let apixaban = entity("apixaban", drug);
        let aspirin = entity("aspirin", drug);
        let warfarin = entity("warfarin", drug);
        let heparin = entity("heparin", drug);
        let ibuprofen = entity("ibuprofen", drug);
        let open = |base: &str, definition: &str| {
            predicate_intern_open(&wtxn, SPACE, base, definition, 7, T0).unwrap()
        };
        let prescribe = open("prescribe", "order a medicine for a patient");
        let intend = open("intend", "plan to give");
        let see = open("see", "examine a patient");
        let admitted = MemoryId::pack(namespace_id, 1, 1);
        let withheld = MemoryId::pack(namespace_id, 2, 1);
        put_memory(&wtxn, scope, admitted);
        put_memory(&wtxn, scope, withheld);
        let create = |claim: &Statement| {
            crate::statement::crud::statement_create(
                &wtxn,
                scope,
                brain_core::SessionId(1),
                claim,
                T0,
            )
            .unwrap()
        };

        let mut live = claim(SubjectRef::Entity(maria), prescribe, apixaban);
        cite(&mut live, &[admitted, withheld]);
        create(&live);
        let displaced = create(&claim(SubjectRef::Entity(maria), prescribe, aspirin));
        let mut denial = claim(SubjectRef::Entity(maria), prescribe, aspirin);
        denial.polarity = brain_core::Polarity::Denied;
        crate::statement::supersede::statement_supersede(
            &wtxn,
            scope,
            brain_core::SessionId(1),
            displaced,
            &denial,
            T0,
        )
        .unwrap();
        let mut ended = claim(SubjectRef::Entity(maria), prescribe, warfarin);
        ended.valid_to_unix_nanos = Some(T0 + 1);
        create(&ended);
        let mut planned = claim(SubjectRef::Entity(maria), prescribe, heparin);
        planned.modality = ClaimModality::Intended;
        create(&planned);
        let mut hidden = claim(SubjectRef::Entity(maria), prescribe, ibuprofen);
        cite(&mut hidden, &[withheld]);
        create(&hidden);
        let mut only_planned = claim(SubjectRef::Entity(maria), intend, apixaban);
        only_planned.modality = ClaimModality::Intended;
        create(&only_planned);

        for n in 0..4 {
            let patient = entity(&format!("patient {n}"), EntityType::PERSON_ID);
            create(&claim(SubjectRef::Entity(brandt), see, patient));
        }
        create(&claim(SubjectRef::Entity(brandt), see, maria));
        let mut about_memory = claim(SubjectRef::Memory(admitted), see, maria);
        cite(&mut about_memory, &[admitted]);
        create(&about_memory);
        wtxn.commit().unwrap();
        Self {
            _dir: dir,
            db,
            scope,
            maria,
            brandt,
            apixaban,
            prescribe,
            intend,
            see,
            admitted,
            withheld,
        }
    }

    fn step(
        &self,
        entity: EntityId,
        sense: PredicateId,
        end: StepEnd,
        take: u32,
    ) -> (Vec<StepEdge>, StepOutcome) {
        let rtxn = self.db.read_txn().unwrap();
        let withheld = self.withheld;
        let admits = move |memory: &MemoryMetadata| memory.memory_id() != withheld;
        let read = StepRead::new(&rtxn, self.scope, AT, &admits);
        let mut out = Vec::new();
        let outcome = read.edges(entity, sense, end, take, &mut out).unwrap();
        (out, outcome)
    }

    fn store_sightings(&self, sightings: impl IntoIterator<Item = Statement>) {
        let wtxn = self.db.statement_write_txn().unwrap();
        for (occurrence, mut sighting) in sightings.into_iter().enumerate() {
            sighting.kind = StatementKind::Event;
            sighting.event_at_unix_nanos = Some(T0 + occurrence as u64);
            crate::statement::crud::statement_create(
                &wtxn,
                self.scope,
                brain_core::SessionId(1),
                &sighting,
                T0,
            )
            .unwrap();
        }
        wtxn.commit().unwrap();
    }
}

#[test]
fn only_current_affirmed_actual_bound_claims_are_steps() {
    let ward = Ward::new();
    let (edges, outcome) = ward.step(ward.maria, ward.prescribe, StepEnd::Subject, 64);
    let reached: Vec<_> = edges.iter().map(StepEdge::far).collect();
    assert_eq!(
        reached,
        vec![&StepFar::Entity(ward.apixaban)],
        "only the live prescription is a step"
    );
    assert_eq!(
        outcome.refused,
        RefusalCounts {
            superseded: 2,
            denied: 1,
            modality: 1,
            unbound: 0,
            not_admitted: 1,
        },
        "the displaced and the ended prescription, the denial, the plan and the withheld claim"
    );
    assert!(!outcome.more);

    let (edges, outcome) = ward.step(ward.maria, ward.see, StepEnd::Object, 64);
    assert_eq!(
        edges.iter().map(StepEdge::far).collect::<Vec<_>>(),
        vec![&StepFar::Entity(ward.brandt)],
        "who sees Maria is a step back to Dr. Brandt, never to a memory"
    );
    assert_eq!(outcome.refused.unbound, 1);
}

#[test]
fn a_step_carries_only_admitted_evidence_memories() {
    let ward = Ward::new();
    let (edges, _) = ward.step(ward.maria, ward.prescribe, StepEnd::Subject, 64);
    assert_eq!(edges.len(), 1);
    assert_eq!(edges[0].evidence(), &[ward.admitted]);
    assert_eq!(edges[0].sources(), 1, "the withheld memory is not a source");
    assert_eq!(edges[0].predicate(), ward.prescribe);
}

#[test]
fn a_memory_cited_by_many_claims_is_admitted_once_per_step_read() {
    let ward = Ward::new();
    let sources = [ward.admitted, ward.withheld];
    let citations = [&sources[..1], &sources[1..], &sources[..]];
    ward.store_sightings(citations.map(|evidence| {
        let mut sighting = claim(SubjectRef::Entity(ward.maria), ward.see, ward.apixaban);
        cite(&mut sighting, evidence);
        sighting
    }));

    let admissions = Cell::new(0);
    let admits = |memory: &MemoryMetadata| {
        admissions.set(admissions.get() + 1);
        memory.memory_id() != ward.withheld
    };
    let rtxn = ward.db.read_txn().unwrap();
    let read = StepRead::new(&rtxn, ward.scope, AT, &admits);
    let mut edges = Vec::new();
    let take = citations.len() as u32;
    let forward = read
        .edges(ward.maria, ward.see, StepEnd::Subject, take, &mut edges)
        .unwrap();
    let reverse = read
        .edges(ward.apixaban, ward.see, StepEnd::Object, take, &mut edges)
        .unwrap();
    assert_eq!((forward.rows, reverse.rows), (take, take));
    assert_eq!(
        (forward.lookups, reverse.lookups),
        (forward.rows + sources.len() as u32, reverse.rows)
    );
    assert_eq!(admissions.get(), sources.len());
}

proptest! {
    #[test]
    fn a_step_read_with_admission_memo_matches_a_fresh_read_per_claim(
        // Generate up to one claim per inline evidence slot. Each claim can fill its slots.
        sightings in prop::collection::vec(
            (
                prop::collection::vec(any::<bool>(), 0..=INLINE_EVIDENCE_CAP),
                prop_oneof![
                    Just((Polarity::Affirmed, ClaimModality::Actual)),
                    Just((Polarity::Denied, ClaimModality::Actual)),
                    Just((Polarity::Affirmed, ClaimModality::Intended)),
                ],
            ),
            0..=INLINE_EVIDENCE_CAP,
        ),
        admission in any::<[bool; 2]>(),
    ) {
        let ward = Ward::new();
        let sources = [ward.admitted, ward.withheld];
        let take = sightings.len() as u32;
        ward.store_sightings(sightings.into_iter().map(|(citations, (polarity, modality))| {
            let mut sighting = claim(SubjectRef::Entity(ward.maria), ward.see, ward.apixaban);
            let evidence: Vec<_> = citations
                .into_iter()
                .map(|source| sources[usize::from(source)])
                .collect();
            cite(&mut sighting, &evidence);
            sighting.polarity = polarity;
            sighting.modality = modality;
            sighting
        }));

        let admits = |memory: &MemoryMetadata| {
            sources.into_iter().zip(admission).any(|(source, allowed)| {
                allowed && source == memory.memory_id()
            })
        };
        let rtxn = ward.db.read_txn().unwrap();
        let read = StepRead::new(&rtxn, ward.scope, AT, &admits);
        let mut edges = Vec::new();
        let cached = read
            .edges(ward.apixaban, ward.see, StepEnd::Object, take, &mut edges)
            .unwrap();
        prop_assert_eq!(cached.rows, take);
        prop_assert!(!cached.more);

        let claims = rtxn.open_statement_rows().unwrap();
        let memories = rtxn.open_table(MEMORIES_TABLE).unwrap();
        let objects = rtxn.open_table(STATEMENTS_BY_OBJECT_ENTITY_TABLE).unwrap();
        let (lo, hi) = object_index_bounds(ward.scope, ward.apixaban.to_bytes(), Some(ward.see.raw()));
        let mut fresh_edges = Vec::new();
        let mut fresh_refusals = RefusalCounts::default();
        for row in objects.range(lo..=hi).unwrap() {
            let (_, id) = row.unwrap();
            let mut outcome = StepOutcome::default();
            StepRead::new(&rtxn, ward.scope, AT, &admits)
                .read(
                    std::iter::once(Ok(id.value())),
                    (ward.apixaban, ward.see, StepEnd::Object),
                    1,
                    (&claims, &memories),
                    &mut fresh_edges,
                    &mut outcome,
                )
                .unwrap();
            fresh_refusals.add(outcome.refused);
        }
        prop_assert_eq!(edges, fresh_edges);
        prop_assert_eq!(cached.refused, fresh_refusals);
    }
}

#[test]
fn a_step_reads_at_most_its_allowance_and_says_the_range_held_more() {
    let ward = Ward::new();
    let (edges, outcome) = ward.step(ward.brandt, ward.see, StepEnd::Subject, 2);
    assert_eq!(outcome.rows, 2);
    assert_eq!(edges.len(), 2);
    assert!(outcome.more, "Dr. Brandt sees five patients");

    let (edges, outcome) = ward.step(ward.brandt, ward.see, StepEnd::Subject, 5);
    assert_eq!((outcome.rows, edges.len()), (5, 5));
    assert!(!outcome.more);

    let (edges, outcome) = ward.step(ward.brandt, ward.see, StepEnd::Subject, 0);
    assert!(edges.is_empty() && outcome.rows == 0 && outcome.more);
}

#[test]
fn relation_links_and_walk_steps_admit_the_same_claims() {
    let ward = Ward::new();
    let rtxn = ward.db.read_txn().unwrap();
    let keys = fixture_entity_keys();
    let admits_mention = |_: Option<_>, _| true;
    let withheld = ward.withheld;
    let admits_source = move |memory: &MemoryMetadata| memory.memory_id() != withheld;
    let inventory =
        ScopedRecallInventory::new(&rtxn, ward.scope, &keys, &admits_mention, &admits_source);
    for entity in [ward.maria, ward.brandt, ward.apixaban] {
        let senses = [ward.prescribe, ward.intend, ward.see];
        let mut budget = InventoryBudget::new(256, 16_384, 128);
        let links = inventory
            .lookup_relation_links(&senses, entity, AT, &mut budget)
            .unwrap();
        for sense in senses {
            for (end, link) in [
                (StepEnd::Subject, LinkEnd::Subject),
                (StepEnd::Object, LinkEnd::Object),
            ] {
                let (edges, _) = ward.step(entity, sense, end, 64);
                let linked = links
                    .iter()
                    .any(|found| found.predicate() == sense && found.end() == link);
                assert_eq!(
                    linked,
                    !edges.is_empty(),
                    "the join gate links {sense:?} at {link:?} exactly when the walk can step it"
                );
            }
        }
    }
}
