#![cfg(not(miri))]

use super::tests::{deactivate_memory, fresh_db, mention, seed_memory, test_scope, NOW};
use super::*;
use crate::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
use brain_core::{time::Span, EntityType};
use proptest::prelude::*;
use tempfile::TempDir;

const OTHER_SUBJECT: SubjectId = SubjectId::from_bytes([0xC3; 16]);

#[derive(Debug, Clone)]
struct Citation {
    archived: bool,
    resolved: bool,
    readable: bool,
}

#[derive(Debug)]
struct Spelling {
    text: String,
    subject: Option<SubjectId>,
    sighting: u64,
    citations: Vec<Citation>,
}

fn spelling() -> impl Strategy<Value = Spelling> {
    let citation =
        (any::<bool>(), any::<bool>(), any::<bool>()).prop_map(|(archived, resolved, readable)| {
            Citation {
                archived,
                resolved,
                readable,
            }
        });
    (
        "[aAbBéÉ]{1,4}",
        prop::sample::select(vec![None, Some(FIXTURE_SUBJECT), Some(OTHER_SUBJECT)]),
        0..4u64,
        prop_oneof![Just(Vec::new()), prop::collection::vec(citation, 1..=40)],
    )
        .prop_map(|(text, subject, sighting, citations)| Spelling {
            text,
            subject,
            sighting: NOW + sighting,
            citations,
        })
}

fn store_spelling(
    txn: &WriteTransaction,
    keys: &dyn EntityKeys,
    entity: EntityId,
    sequence: usize,
    spelling: &Spelling,
) {
    let scope = test_scope();
    let first_seen = NOW + sequence as u64;
    let sequence = MentionSequence::from_key_bytes((sequence as u128).to_be_bytes());
    let identity = || MentionIdentity::new(scope, entity, first_seen, sequence, spelling.subject);
    let spelling_aad = MentionAad::stable(scope, entity, spelling.subject, first_seen, sequence);
    let stable = EntityMentionRow::new(
        identity(),
        keys.seal_mention(
            spelling.subject,
            &spelling_aad,
            &MentionPayload::named(&spelling.text).encode(),
        )
        .unwrap(),
    )
    .with_sighting(MentionSighting::arrival(spelling.sighting));

    if spelling.citations.is_empty() {
        txn.open_table(ENTITY_MENTIONS_TABLE)
            .unwrap()
            .insert(&stable.key(), &stable)
            .unwrap();
        txn.open_table(ENTITY_MENTIONS_BY_SUBJECT_TABLE)
            .unwrap()
            .insert(&stable.by_subject_key(), &())
            .unwrap();
    }
    for (index, citation) in spelling.citations.iter().enumerate() {
        let memory = MemoryId::from_raw(index as u128 + 1);
        let source = || MentionCitation::new(memory, SessionId::NONE, first_seen);
        let citation_aad = MentionAad::citation(identity(), source());
        let mut payload = MentionPayload::default();
        if citation.resolved {
            payload = payload.with_resolved_from(Span::new(0, 1).unwrap());
        }
        let aad = if citation.readable {
            &citation_aad
        } else {
            &spelling_aad
        };
        let sealed = keys
            .seal_mention(spelling.subject, aad, &payload.encode())
            .unwrap();
        let row =
            MentionCitationRow::new(&stable, source(), sealed).with_archived(citation.archived);
        put_mention_and_citation(txn, scope, None, &stable, &row).unwrap();
    }
}

proptest! {
    #[test]
    fn canonical_name_read_matches_the_full_render_for_any_mentions(
        spellings in prop::collection::vec(spelling(), 1..=4),
        erase_fixture_subject in any::<bool>(),
        erase_other_subject in any::<bool>(),
    ) {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        seed_memory(&db, 1);
        seed_memory(&db, 2);
        deactivate_memory(&db, 2);
        let mut keys = fixture_entity_keys();
        keys.admit_subject(OTHER_SUBJECT, [0xC3; 32]);
        let txn = db.write_txn().unwrap();
        let id = EntityId::new();
        let missing = EntityId::new();
        let tag = name_tag_of(&keys, crate::TagGeneration::FIRST, EntityType::PERSON_ID, &spellings[0].text).unwrap();
        let identity = EntityMetadata::new_identity(id, test_scope(), EntityType::PERSON_ID, tag);
        txn.open_table(ENTITIES_TABLE)
            .unwrap()
            .insert(&id.to_bytes(), &identity)
            .unwrap();
        for (sequence, spelling) in spellings.iter().enumerate() {
            store_spelling(&txn, &keys, id, sequence, spelling);
        }
        if erase_fixture_subject {
            assert!(keys.destroy_subject(FIXTURE_SUBJECT));
        }
        if erase_other_subject {
            assert!(keys.destroy_subject(OTHER_SUBJECT));
        }
        for id in [id, missing] {
            let expected = entity_get_inside_wtxn(&txn, &keys, id)
                .unwrap()
                .and_then(|entity| entity.canonical_name);
            prop_assert_eq!(
                entity_canonical_name_inside_wtxn(&txn, &keys, id).unwrap(),
                expected,
            );
        }
    }
}

#[test]
fn canonical_name_read_visits_one_citation_per_spelling_when_its_first_live_citation_is_stated() {
    let dir = TempDir::new().unwrap();
    let db = fresh_db(&dir);
    let keys = db.entity_keys(test_scope()).unwrap();
    let keys = &*keys;
    let txn = db.write_txn().unwrap();
    let id = EntityId::new();
    let name = "A. Patel";
    entity_put(
        &txn,
        keys,
        test_scope(),
        id,
        EntityType::PERSON_ID,
        &mention(1, NOW, name),
    )
    .unwrap();
    for memory in 2..=1000 {
        entity_mention_record(&txn, keys, id, &mention(memory, NOW, name)).unwrap();
    }

    let read = walk_canonical_name(&txn, keys, id).unwrap();
    assert_eq!(read.name.as_deref(), Some(name));
    assert_eq!(read.citations_visited, 1);
}
