use std::cell::Cell;

use brain_core::nodes::statement::INLINE_EVIDENCE_CAP;
use brain_core::{
    ClaimModality, Entity, EntityId, EntityType, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId,
    Polarity, PredicateId, Statement, StatementKind, StatementObject, SubjectRef,
};
use proptest::prelude::*;
use redb::WriteTransaction;
use smallvec::SmallVec;

use super::{ReadInstant, RefusalCounts, StepEdge, StepEnd, StepFar, StepOutcome, StepRead};
use crate::entity::types::entity_type_intern;
use crate::query_access::{
    ClaimEnd, CursorBudget, CursorItem, EntityBinding, IndexKey, ReadAdmission, ScopedRead,
};
use crate::schema::predicate::predicate_intern_open;
use crate::tables::entity_mention::NameTagKey;
use crate::tables::entity_mention::{
    fixture_entity_keys, InventoryBudget, LinkEnd, ScopedRecallInventory,
};
use crate::tables::memory::{
    memory_scope_index_put, MemoryMetadata, MemoryVersion, MEMORIES_TABLE,
};
use crate::tables::scope::{RowScope, TypeScope};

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
    MemoryVersion::write_head(wtxn, &mut wtxn.open_table(MEMORIES_TABLE).unwrap(), &memory)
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
        let keys = fixture_entity_keys();
        let (maria, brandt, apixaban, prescribe, intend, see, admitted, withheld) = wtxn
            .with_graph_versions(scope, std::convert::identity, |wtxn| {
                let drug = entity_type_intern(
                    wtxn,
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
                        wtxn,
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
                    predicate_intern_open(wtxn, SPACE, base, definition, 7, T0).unwrap()
                };
                let prescribe = open("prescribe", "order a medicine for a patient");
                let intend = open("intend", "plan to give");
                let see = open("see", "examine a patient");
                let admitted = MemoryId::pack(namespace_id, 1, 1);
                let withheld = MemoryId::pack(namespace_id, 2, 1);
                put_memory(wtxn, scope, admitted);
                put_memory(wtxn, scope, withheld);
                let create = |claim: &Statement| {
                    crate::statement::crud::statement_create(
                        wtxn,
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
                    wtxn,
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
                wtxn.stage_statement_publication(
                    scope,
                    brain_storage::wal::Lsn(1),
                    0,
                    T0,
                    Some(&keys),
                )?;
                Ok((
                    maria, brandt, apixaban, prescribe, intend, see, admitted, withheld,
                ))
            })
            .unwrap();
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
        let keys = fixture_entity_keys();
        let admission = ReadAdmission::new(&keys, &|_, _| true, &admits);
        let read = StepRead::new(&rtxn, self.scope, AT, admission).unwrap();
        let mut out = Vec::new();
        let outcome = read.edges(entity, sense, end, take, &mut out).unwrap();
        (out, outcome)
    }

    fn store_sightings(&self, sightings: impl IntoIterator<Item = Statement>) {
        let wtxn = self.db.statement_write_txn().unwrap();
        wtxn.with_statement_versions(|_| {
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
        });
        wtxn.stage_statement_publication(
            self.scope,
            brain_storage::wal::Lsn(2),
            0,
            T0 + 1,
            Some(&fixture_entity_keys()),
        )
        .unwrap();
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
    let keys = fixture_entity_keys();
    let admission = ReadAdmission::new(&keys, &|_, _| true, &admits);
    let read = StepRead::new(&rtxn, ward.scope, AT, admission)
        .unwrap()
        .with_source_cache(sources.len());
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
        (forward.rows + 2 * sources.len() as u32, reverse.rows)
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
        let keys = fixture_entity_keys();
        let admission = ReadAdmission::new(&keys, &|_, _| true, &admits);
        let read = StepRead::new(&rtxn, ward.scope, AT, admission)
            .unwrap()
            .with_source_cache(sources.len());
        let mut edges = Vec::new();
        let cached = read
            .edges(ward.apixaban, ward.see, StepEnd::Object, take, &mut edges)
            .unwrap();
        prop_assert_eq!(cached.rows, take);
        prop_assert!(!cached.more);

        let mut cursor_budget = CursorBudget::new(take as usize, usize::MAX, None);
        let fresh = StepRead::new(&rtxn, ward.scope, AT, admission).unwrap();
        let mut cursor = fresh.read.cursor(
            IndexKey::Endpoint { end: ClaimEnd::Object, entity: ward.apixaban, predicate: Some(ward.see) },
            &mut cursor_budget,
        ).unwrap();
        let mut fresh_edges = Vec::new();
        let mut fresh_refusals = RefusalCounts::default();
        loop {
            match cursor.next(&mut cursor_budget).unwrap() {
                CursorItem::Claim(claim) => {
                    if let Some(reason) = StepRead::edge(&claim, StepEnd::Object, &mut fresh_edges) {
                        fresh_refusals.count(reason);
                    }
                }
                CursorItem::Refused(super::CandidateRefusal::NotAdmitted) => {
                    fresh_refusals.count(super::Refusal::NotAdmitted);
                }
                CursorItem::Exhausted => break,
                _ => unreachable!("every generated primary row matches its posting"),
            }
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

#[test]
fn scoped_access_paths_agree_on_snapshot_visibility() {
    use crate::tables::statement::encode_object;
    use crate::VersionRow;

    let ward = Ward::new();
    let keys = fixture_entity_keys();
    let pin = ward.db.read_txn().unwrap();
    let read_claims = |read: &ScopedRead<'_>, key| {
        let mut grant = CursorBudget::new(64, 512, None);
        let mut cursor = read.cursor(key, &mut grant).unwrap();
        let mut rows = Vec::new();
        loop {
            match cursor.next(&mut grant).unwrap() {
                CursorItem::Claim(claim) => rows.push(claim.id()),
                CursorItem::Refused(_) => {}
                CursorItem::Exhausted => return rows,
                _ => panic!("claim seek did not exhaust"),
            }
        }
    };
    let endpoint = |end, entity, predicate| IndexKey::Endpoint {
        end,
        entity,
        predicate,
    };
    let forward = endpoint(ClaimEnd::Subject, ward.maria, Some(ward.prescribe));
    let reverse = endpoint(ClaimEnd::Object, ward.apixaban, Some(ward.prescribe));
    let admits = |memory: &MemoryMetadata| memory.memory_id() != ward.withheld;
    let admission = ReadAdmission::new(&keys, &|_, _| true, &admits);
    let original =
        ScopedRead::open(&pin, ward.scope, None, Some(AT.unix_nanos()), admission).unwrap();
    let old_id = read_claims(&original, reverse)[0];
    let VersionRow::Statement(id) = old_id.row() else {
        unreachable!()
    };
    assert_eq!(read_claims(&original, IndexKey::Claim(id)), [old_id]);
    assert!(read_claims(&original, forward).contains(&old_id));
    assert!(read_claims(&original, IndexKey::Predicate(ward.prescribe)).contains(&old_id));
    assert!(
        read_claims(&original, endpoint(ClaimEnd::Object, ward.apixaban, None)).contains(&old_id)
    );

    let after = T0 + 20;
    let rewrite = ward.db.statement_write_txn().unwrap();
    rewrite.with_statement_versions(|_| {
        let mut claims = rewrite.open_statement_rows_mut().unwrap();
        let mut row = claims.get(id.to_bytes()).unwrap().unwrap().value();
        row.object_blob = encode_object(&StatementObject::Entity(ward.brandt));
        claims.put_graph_row(&id.to_bytes(), &row).unwrap();
    });
    rewrite
        .stage_statement_publication(
            ward.scope,
            brain_storage::wal::Lsn(2),
            0,
            after,
            Some(&keys),
        )
        .unwrap();
    rewrite.commit().unwrap();

    let fresh = ward.db.read_txn().unwrap();
    let historical = ScopedRead::open(
        &fresh,
        ward.scope,
        Some(T0),
        Some(AT.unix_nanos()),
        admission,
    )
    .unwrap();
    let current =
        ScopedRead::open(&fresh, ward.scope, None, Some(AT.unix_nanos()), admission).unwrap();
    assert_eq!(read_claims(&original, reverse), [old_id]);
    assert_eq!(read_claims(&historical, reverse), [old_id]);
    assert!(read_claims(&current, reverse).is_empty());
    let new_id = read_claims(&current, IndexKey::Claim(id))[0];
    assert_ne!(old_id, new_id);
    assert!(read_claims(&current, forward).contains(&new_id));
    assert_eq!(
        read_claims(
            &current,
            endpoint(ClaimEnd::Object, ward.brandt, Some(ward.prescribe))
        ),
        [new_id]
    );
    let no_sources = ReadAdmission::new(&keys, &|_, _| true, &|_| false);
    let denied = ScopedRead::open(
        &fresh,
        ward.scope,
        Some(T0),
        Some(AT.unix_nanos()),
        no_sources,
    )
    .unwrap();
    assert!(read_claims(&denied, reverse).is_empty());

    let entity_type = EntityType::PERSON_ID;
    let tag = keys
        .name_tag(entity_type, &crate::entity::ops::normalize_name("Maria"))
        .unwrap();
    let binding = IndexKey::Binding(EntityBinding::Name(entity_type, tag));
    let mut grant = CursorBudget::new(16, 128, None);
    let mut cursor = historical.cursor(binding, &mut grant).unwrap();
    let CursorItem::Entity(maria) = cursor.next(&mut grant).unwrap() else {
        panic!("visible name")
    };
    assert_eq!(maria.id().row(), VersionRow::Entity(ward.maria));
    assert!(maria.binding().is_some());
    let mut point = historical
        .cursor(IndexKey::Entity(ward.maria), &mut grant)
        .unwrap();
    let CursorItem::Entity(entity) = point.next(&mut grant).unwrap() else {
        panic!("visible entity")
    };
    assert_eq!(entity.id(), maria.id());
    let no_contributor = ReadAdmission::new(&keys, &|_, _| false, &|_| true);
    let hidden = ScopedRead::open(&fresh, ward.scope, Some(T0), None, no_contributor).unwrap();
    let mut hidden_cursor = hidden.cursor(binding, &mut grant).unwrap();
    assert!(matches!(
        hidden_cursor.next(&mut grant).unwrap(),
        CursorItem::Refused(super::CandidateRefusal::NotAdmitted)
    ));
    let mut clipped = CursorBudget::new(0, 2, None);
    let mut cursor = historical.cursor(binding, &mut clipped).unwrap();
    assert!(matches!(
        cursor.next(&mut clipped).unwrap(),
        CursorItem::Stopped(crate::query_access::CursorStop::Rows)
    ));
}
