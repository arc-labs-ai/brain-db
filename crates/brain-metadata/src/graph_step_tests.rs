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

/// A clinical space. Neria is prescribed apixaban (cited by an admitted and
/// an unadmitted memory); aspirin, superseded by a denial; warfarin, a
/// prescription that ended before the read; heparin, only intended; and
/// ibuprofen, cited only by a memory the reader may not read. Dr Brandt
/// sees five patients, and one memory claims to see Neria.
struct Ward {
    _dir: tempfile::TempDir,
    db: crate::MetadataDb,
    scope: RowScope,
    neria: EntityId,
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
        let (neria, brandt, apixaban, prescribe, intend, see, admitted, withheld) = wtxn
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
                let neria = entity("Neria", EntityType::PERSON_ID);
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

                let mut live = claim(SubjectRef::Entity(neria), prescribe, apixaban);
                cite(&mut live, &[admitted, withheld]);
                create(&live);
                let displaced = create(&claim(SubjectRef::Entity(neria), prescribe, aspirin));
                let mut denial = claim(SubjectRef::Entity(neria), prescribe, aspirin);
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
                let mut ended = claim(SubjectRef::Entity(neria), prescribe, warfarin);
                ended.valid_to_unix_nanos = Some(T0 + 1);
                create(&ended);
                let mut planned = claim(SubjectRef::Entity(neria), prescribe, heparin);
                planned.modality = ClaimModality::Intended;
                create(&planned);
                let mut hidden = claim(SubjectRef::Entity(neria), prescribe, ibuprofen);
                cite(&mut hidden, &[withheld]);
                create(&hidden);
                let mut only_planned = claim(SubjectRef::Entity(neria), intend, apixaban);
                only_planned.modality = ClaimModality::Intended;
                create(&only_planned);

                for n in 0..4 {
                    let patient = entity(&format!("patient {n}"), EntityType::PERSON_ID);
                    create(&claim(SubjectRef::Entity(brandt), see, patient));
                }
                create(&claim(SubjectRef::Entity(brandt), see, neria));
                let mut about_memory = claim(SubjectRef::Memory(admitted), see, neria);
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
                    neria, brandt, apixaban, prescribe, intend, see, admitted, withheld,
                ))
            })
            .unwrap();
        wtxn.commit().unwrap();
        Self {
            _dir: dir,
            db,
            scope,
            neria,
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
    let (edges, outcome) = ward.step(ward.neria, ward.prescribe, StepEnd::Subject, 64);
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

    let (edges, outcome) = ward.step(ward.neria, ward.see, StepEnd::Object, 64);
    assert_eq!(
        edges.iter().map(StepEdge::far).collect::<Vec<_>>(),
        vec![&StepFar::Entity(ward.brandt)],
        "who sees Neria is a step back to Dr. Brandt, never to a memory"
    );
    assert_eq!(outcome.refused.unbound, 1);
}

#[test]
fn a_step_carries_only_admitted_evidence_memories() {
    let ward = Ward::new();
    let (edges, _) = ward.step(ward.neria, ward.prescribe, StepEnd::Subject, 64);
    assert_eq!(edges.len(), 1);
    assert_eq!(edges[0].evidence(), &[ward.admitted]);
    assert_eq!(edges[0].sources(), 1, "the withheld memory is not a source");
    assert_eq!(edges[0].predicate(), ward.prescribe);
}

#[test]
fn history_floor_and_current_custody_are_distinct_from_empty() {
    use crate::query_access::{CitationVisit, ScopedReadError};
    use crate::{
        OverlayVisibility, RecordedSelection, ValidSelection, VersionReclaim, VersionRow,
        VersionStoreError,
    };

    let ward = Ward::new();
    let mut sighting = claim(SubjectRef::Entity(ward.neria), ward.see, ward.apixaban);
    cite(&mut sighting, &[ward.admitted]);
    let id = sighting.id;
    ward.store_sightings([sighting]);

    let pin_txn = ward.db.read_txn().unwrap();
    let keys = fixture_entity_keys();
    let allowed = Cell::new(true);
    let contributor = |_, _| allowed.get();
    let source = |_: &MemoryMetadata| allowed.get();
    let admission = ReadAdmission::new(&keys, &contributor, &source);
    let before = ScopedRead::open(&pin_txn, ward.scope, Some(T0 - 1), None, admission).unwrap();
    let held = ScopedRead::open(&pin_txn, ward.scope, Some(T0 + 1), None, admission).unwrap();
    let current = ScopedRead::open(&pin_txn, ward.scope, None, None, admission).unwrap();
    let published = ScopedRead::open_at(
        &pin_txn,
        ward.scope,
        RecordedSelection::Current(OverlayVisibility::PublishedOnly),
        ValidSelection::Any,
        admission,
    )
    .unwrap();
    assert_ne!(held.identity(), current.identity());
    assert_eq!(held.identity(), &held.identity().clone());
    let mut grant = CursorBudget::new(16, 1024, None);
    assert!(before.source(ward.admitted, &mut grant).unwrap().is_none());
    let pending_id = MemoryId::pack(ward.scope.namespace_id, 3, 1);
    let row = MemoryMetadata::new_active(
        pending_id,
        ward.scope.namespace(),
        ward.scope.space(),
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
    assert!(current.pending_source(&row, &mut grant).unwrap());
    assert!(!published.pending_source(&row, &mut grant).unwrap());
    assert!(!held.pending_source(&row, &mut grant).unwrap());
    assert!(current.source(pending_id, &mut grant).unwrap().is_none());
    let key = IndexKey::Claim(id);
    let CursorItem::Claim(claim) = held.claim(key, id, None, &mut grant).unwrap() else {
        panic!("claim admitted before revocation");
    };
    let expected = held
        .admitted_source_version(ward.admitted, &mut grant)
        .unwrap()
        .unwrap();
    assert_eq!(
        held.reopen_source(expected, &mut grant)
            .unwrap()
            .unwrap()
            .memory_id(),
        ward.admitted
    );
    assert!(matches!(
        held.reopen_source(claim.id(), &mut grant),
        Err(ScopedReadError::WitnessMismatch)
    ));
    assert!(matches!(
        current.visit_citations(&claim, &mut grant, |_, _| Ok(())),
        Err(ScopedReadError::WitnessMismatch)
    ));
    allowed.set(false);
    assert!(held.reopen_source(expected, &mut grant).unwrap().is_none());
    assert!(held
        .visible_version(VersionRow::Memory(ward.admitted), &mut grant)
        .unwrap()
        .is_none());
    assert!(!current.pending_source(&row, &mut grant).unwrap());
    assert_eq!(
        held.visit_citations(&claim, &mut grant, |_, _| panic!("revoked citation"))
            .unwrap(),
        CitationVisit::Denied
    );

    let txn = ward.db.write_txn().unwrap();
    VersionReclaim::through(&txn, ward.scope, T0, usize::MAX).unwrap();
    txn.commit().unwrap();
    let fresh_txn = ward.db.read_txn().unwrap();
    assert!(matches!(
        ScopedRead::open(&fresh_txn, ward.scope, Some(T0 - 1), None, admission),
        Err(ScopedReadError::Version(
            VersionStoreError::BeforeFloor { .. }
        ))
    ));
    assert!(before.source(ward.admitted, &mut grant).unwrap().is_none());

    let mut revoked_keys = fixture_entity_keys();
    revoked_keys.destroy_space();
    let no_key = ScopedRead::open(
        &fresh_txn,
        ward.scope,
        Some(T0 + 1),
        None,
        ReadAdmission::new(&revoked_keys, &|_, _| true, &|_| true),
    )
    .unwrap();
    assert!(no_key
        .reopen_source(expected, &mut grant)
        .unwrap()
        .is_none());
}

proptest! {
    #[test]
    fn citation_order_does_not_choose_entity_identity(
        citations in prop::collection::vec(0..2usize, 0..=INLINE_EVIDENCE_CAP),
        remove_source in any::<bool>(),
        admission in any::<[bool; 2]>(),
        validity in prop_oneof![Just(Polarity::Affirmed), Just(Polarity::Denied)],
    ) {
        use crate::query_access::{CitationVisit, ScopedReadError};
        use crate::VersionRow;
        use std::collections::BTreeSet;

        let ward = Ward::new();
        let missing = ward.withheld;
        let sources = [ward.admitted, ward.withheld];
        let mut observations = Vec::new();
        let mut expected = BTreeSet::new();
        let mut has_missing = false;
        for &slot in &citations {
            if remove_source && sources[slot] == missing {
                has_missing = true;
            } else if admission[slot] {
                expected.insert(sources[slot]);
            }
        }
        let mut ids = Vec::new();
        for evidence in [
            citations.iter().map(|&slot| sources[slot]).collect::<Vec<_>>(),
            citations.iter().rev().map(|&slot| sources[slot]).collect(),
        ] {
            let mut observation = claim(SubjectRef::Entity(ward.neria), ward.see, ward.apixaban);
            cite(&mut observation, &evidence);
            observation.polarity = validity;
            ids.push(observation.id);
            observations.push(observation);
        }
        ward.store_sightings(observations);
        if remove_source {
            let txn = ward.db.write_txn().unwrap();
            txn.open_table(MEMORIES_TABLE).unwrap().remove(missing.to_be_bytes()).unwrap();
            txn.commit().unwrap();
        }
        let txn = ward.db.read_txn().unwrap();
        let keys = fixture_entity_keys();
        let admits = |row: &MemoryMetadata| {
            sources[..2].iter().zip(admission).any(|(&source, allowed)| {
                allowed && source == row.memory_id()
            })
        };
        let historical = ScopedRead::open(&txn, ward.scope, Some(T0 + 1), None,
            ReadAdmission::new(&keys, &|_, _| true, &admits).with_evidence_limit(0)).unwrap();
        let mut budget = CursorBudget::new(16, 2048, None);
        let canonical = historical.canonical_entity(ward.neria, &mut budget).unwrap().unwrap();
        let key = canonical.canonical().key();
        for id in ids {
            match historical.claim(IndexKey::Claim(id), id, None, &mut budget).unwrap() {
                CursorItem::Claim(claim) => {
                    let raw = claim.subject().as_entity().unwrap();
                    prop_assert_eq!(historical.canonical_entity(raw, &mut budget).unwrap().unwrap().canonical().key(), key);
                    prop_assert!(claim.evidence().sample().is_empty());
                    let mut visited = BTreeSet::new();
                    let outcome = historical.visit_citations(&claim, &mut budget, |citation, budget| {
                        assert_eq!(citation.claim(), claim.id());
                        let VersionRow::Memory(source) = citation.source().row() else {
                            panic!("expected a memory source");
                        };
                        assert_eq!(historical.reopen_source(citation.source(), budget)?.unwrap().memory_id(), source);
                        visited.insert(source);
                        Ok(())
                    });
                    if has_missing {
                        prop_assert!(matches!(outcome, Err(ScopedReadError::MissingSource(id)) if id == missing));
                    } else {
                        prop_assert_eq!(outcome.unwrap(), CitationVisit::Exhausted { admitted: expected.len() });
                        prop_assert_eq!(&visited, &expected);
                    }
                    let mut zero = CursorBudget::new(1, 0, None);
                    let stopped = historical.visit_citations(&claim, &mut zero, |_, _| Ok(()));
                    prop_assert!(matches!(stopped, Err(ScopedReadError::Stopped(_))));
                }
                CursorItem::Refused(super::CandidateRefusal::UnavailableSources) => {
                    prop_assert!(has_missing && expected.is_empty());
                }
                CursorItem::Refused(super::CandidateRefusal::NotAdmitted) => {
                    prop_assert!(!has_missing && !citations.is_empty() && expected.is_empty());
                }
                _ => unreachable!("point read over a published claim"),
            }
        }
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
    for entity in [ward.neria, ward.brandt, ward.apixaban] {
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
    let forward = endpoint(ClaimEnd::Subject, ward.neria, Some(ward.prescribe));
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
        .name_tag(
            crate::TagGeneration::FIRST,
            entity_type,
            &crate::entity::ops::normalize_name("Neria"),
        )
        .unwrap();
    let binding = IndexKey::Binding(EntityBinding::Name(entity_type, tag));
    let mut grant = CursorBudget::new(16, 128, None);
    let mut cursor = historical.cursor(binding, &mut grant).unwrap();
    let CursorItem::Entity(neria) = cursor.next(&mut grant).unwrap() else {
        panic!("visible name")
    };
    assert_eq!(neria.id().row(), VersionRow::Entity(ward.neria));
    assert!(neria.binding().is_some());
    let mut point = historical
        .cursor(IndexKey::Entity(ward.neria), &mut grant)
        .unwrap();
    let CursorItem::Entity(entity) = point.next(&mut grant).unwrap() else {
        panic!("visible entity")
    };
    assert_eq!(entity.id(), neria.id());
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

/// The stating index of a pinned read names exactly the claims an entity
/// stated at that pin: a claim whose stating entity changes is found under
/// the new entity in later reads and under none in earlier ones, an entity
/// that stated nothing finds nothing, and a predicate filter narrows the
/// read to that relation.
#[test]
fn a_pinned_read_finds_the_claims_an_entity_stated_whatever_their_ends() {
    use crate::VersionRow;

    let ward = Ward::new();
    let keys = fixture_entity_keys();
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
    let stated_by = |entity, predicate| IndexKey::StatedBy { entity, predicate };
    let admits = |memory: &MemoryMetadata| memory.memory_id() != ward.withheld;
    let admission = ReadAdmission::new(&keys, &|_, _| true, &admits);
    let pin = ward.db.read_txn().unwrap();
    let original =
        ScopedRead::open(&pin, ward.scope, None, Some(AT.unix_nanos()), admission).unwrap();
    let reverse = IndexKey::Endpoint {
        end: ClaimEnd::Object,
        entity: ward.apixaban,
        predicate: Some(ward.prescribe),
    };
    let old_id = read_claims(&original, reverse)[0];
    let VersionRow::Statement(id) = old_id.row() else {
        unreachable!()
    };
    // Dr Brandt stands at neither end of Neria's apixaban prescription.
    for entity in [ward.brandt, ward.neria, ward.apixaban] {
        assert!(read_claims(&original, stated_by(entity, None)).is_empty());
    }

    let after = T0 + 20;
    let rewrite = ward.db.statement_write_txn().unwrap();
    rewrite.with_statement_versions(|_| {
        let mut claims = rewrite.open_statement_rows_mut().unwrap();
        let mut row = claims.get(id.to_bytes()).unwrap().unwrap().value();
        row.stated_by_bytes = Some(ward.brandt.to_bytes());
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
    assert!(read_claims(&historical, stated_by(ward.brandt, None)).is_empty());
    let found = read_claims(&current, stated_by(ward.brandt, None));
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].row(), VersionRow::Statement(id));
    assert_eq!(
        read_claims(&current, stated_by(ward.brandt, Some(ward.prescribe))),
        found
    );
    assert!(read_claims(&current, stated_by(ward.brandt, Some(ward.see))).is_empty());
    assert!(read_claims(&current, stated_by(ward.neria, None)).is_empty());
}
