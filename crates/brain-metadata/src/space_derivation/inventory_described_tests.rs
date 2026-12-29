//! A relation sense joins a cue exactly when a current claim under it holds
//! an end the cue states — a bound entity, or a literal whose every word the
//! cue writes — whatever the claim affirms or how it holds, and the read is
//! one predicate-index range per sense.

use std::collections::BTreeSet;

use brain_core::nodes::statement::StatementValue;
use brain_core::{
    ClaimModality, Entity, EntityId, EvidenceRef, ExtractorId, MemoryId, Polarity, PredicateId,
    Statement, StatementKind, StatementObject, SubjectRef,
};
use proptest::prelude::*;
use redb::ReadableTable;

use super::CueStatement;
use crate::graph_step::ReadInstant;
use crate::schema::predicate::predicate_intern_open;
use crate::tables::entity_mention::{
    fixture_entity_keys, InventoryBudget, LinkEnd, ScopedRecallInventory, StatedText,
};
use crate::tables::memory::MemoryMetadata;
use crate::tables::scope::RowScope;

const SPACE: [u8; 16] = [0xD7; 16];
const T0: u64 = 1_700_000_000_000_000_000;
const AT: ReadInstant = ReadInstant::at_unix_nanos(T0 + 10);
const WORDS: [&str; 4] = ["deadline", "ledger", "migration", "premises"];
const ENTITIES: usize = 3;
const SENSES: usize = 3;
const MODALITIES: [ClaimModality; 4] = [
    ClaimModality::Actual,
    ClaimModality::Desired,
    ClaimModality::Permitted,
    ClaimModality::Scheduled,
];

/// One generated claim: subject entity, sense, object (an entity or a
/// literal of words), denied or affirmed, and its modality.
#[derive(Clone, Debug)]
struct Generated {
    subject: usize,
    sense: usize,
    object: Object,
    denied: bool,
    modality: usize,
}

#[derive(Clone, Debug)]
enum Object {
    Entity(usize),
    Literal(Vec<usize>),
}

fn generated() -> impl Strategy<Value = Generated> {
    let object = prop_oneof![
        (0..ENTITIES).prop_map(Object::Entity),
        proptest::collection::vec(0..WORDS.len(), 1..3).prop_map(Object::Literal),
    ];
    (
        0..ENTITIES,
        0..SENSES,
        object,
        any::<bool>(),
        0..MODALITIES.len(),
    )
        .prop_map(|(subject, sense, object, denied, modality)| Generated {
            subject,
            sense,
            object,
            denied,
            modality,
        })
}

struct Space {
    _dir: tempfile::TempDir,
    db: crate::MetadataDb,
    scope: RowScope,
    entities: Vec<EntityId>,
    senses: Vec<PredicateId>,
    /// Per generated claim, whether the stored claim holds at [`AT`].
    visible: Vec<bool>,
}

fn space(claims: &[Generated]) -> Space {
    let dir = tempfile::tempdir().unwrap();
    let db = crate::MetadataDb::open(dir.path().join("m.redb"))
        .unwrap()
        .with_entity_keys(std::sync::Arc::new(fixture_entity_keys()))
        .with_space_keys(std::sync::Arc::new(
            crate::registry::keys::InMemorySpaceKeys::new(),
        ));
    let wtxn = db.statement_write_txn().unwrap();
    let namespace_id = crate::namespace::namespace_intern_or_get(&wtxn, "stated", T0)
        .unwrap()
        .raw();
    let scope = RowScope::from_bytes(namespace_id, SPACE);
    crate::registry::space_create(
        &wtxn,
        db.space_keys(),
        namespace_id,
        SPACE,
        "stated".into(),
        T0,
        None,
    )
    .unwrap();
    crate::registry::create_generation_session(&wtxn, scope, 1, T0, None).unwrap();
    let party = crate::entity::types::entity_type_intern(
        &wtxn,
        crate::tables::scope::TypeScope::space(namespace_id, SPACE),
        "party",
        vec![1],
        T0,
    )
    .unwrap();
    let keys = fixture_entity_keys();
    let entities = wtxn
        .with_graph_versions(scope, crate::entity::ops::EntityOpError::from, |txn| {
            (0..ENTITIES)
                .map(|n| {
                    let id = EntityId::new();
                    let name = format!("party {n}");
                    let entity = Entity::new_active(
                        id,
                        party,
                        name.clone(),
                        crate::entity::ops::normalize_name(&name),
                        T0,
                    );
                    crate::entity::ops::entity_put_named(
                        txn,
                        &keys,
                        scope,
                        &entity,
                        Some(crate::tables::entity_mention::FIXTURE_SUBJECT),
                        brain_core::SessionId(1),
                        MemoryId::from_raw(0),
                        T0,
                    )?;
                    Ok(id)
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .unwrap();
    let senses: Vec<PredicateId> = (0..SENSES)
        .map(|n| predicate_intern_open(&wtxn, SPACE, &format!("act{n}"), "act", 7, T0).unwrap())
        .collect();
    let stored = wtxn.with_statement_versions(|_| {
        let mut stored = Vec::with_capacity(claims.len());
        for generated in claims {
            let object = match &generated.object {
                Object::Entity(n) => StatementObject::Entity(entities[*n]),
                Object::Literal(words) => StatementObject::Value(StatementValue::Text(
                    words
                        .iter()
                        .map(|word| WORDS[*word])
                        .collect::<Vec<_>>()
                        .join(" "),
                )),
            };
            let mut claim = Statement::new_root(
                brain_core::StatementId::new(),
                StatementKind::Fact,
                SubjectRef::Entity(entities[generated.subject]),
                senses[generated.sense],
                object,
                if generated.denied {
                    Polarity::Denied
                } else {
                    Polarity::Affirmed
                },
                brain_core::TrustTier::Observed,
                brain_core::WriterChannel::first_party(1),
                0.9,
                EvidenceRef::default(),
                ExtractorId::from(0),
                T0,
                1,
            );
            claim.modality = MODALITIES[generated.modality];
            stored.push(
                crate::statement::crud::statement_create(
                    &wtxn,
                    scope,
                    brain_core::SessionId(1),
                    &claim,
                    T0,
                )
                .unwrap(),
            );
        }
        stored
    });
    wtxn.stage_statement_publication(
        scope,
        brain_storage::wal::Lsn(1),
        0,
        T0,
        Some(&fixture_entity_keys()),
    )
    .unwrap();
    wtxn.commit().unwrap();
    let rtxn = db.read_txn().unwrap();
    use crate::tables::statement::OpenStatementRows;
    let visible = {
        let rows = rtxn.open_statement_rows().unwrap();
        stored
            .into_iter()
            .map(|id| {
                let row = rows.get(id.to_bytes()).unwrap().unwrap().value();
                row.is_readable() && row.validity_interval().holds_at(AT.unix_nanos())
            })
            .collect()
    };
    drop(rtxn);
    Space {
        _dir: dir,
        db,
        scope,
        entities,
        senses,
        visible,
    }
}

/// The (sense, end) pairs the rule names: a current claim holding a bound
/// entity at an end, or a literal object whose every word the cue writes.
fn expected(
    claims: &[Generated],
    current: &[bool],
    operands: &BTreeSet<usize>,
    words: &BTreeSet<usize>,
) -> BTreeSet<(usize, LinkEnd)> {
    let mut out = BTreeSet::new();
    for (claim, _) in claims.iter().zip(current).filter(|(_, current)| **current) {
        if operands.contains(&claim.subject) {
            out.insert((claim.sense, LinkEnd::Subject));
            continue;
        }
        let stated = match &claim.object {
            Object::Entity(n) => operands.contains(n),
            Object::Literal(literal) => literal.iter().all(|word| words.contains(word)),
        };
        if stated {
            out.insert((claim.sense, LinkEnd::Object));
        }
    }
    out
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 32, ..ProptestConfig::default() })]

    #[test]
    fn a_sense_joins_exactly_when_a_visible_claim_holds_an_end_the_cue_states(
        claims in proptest::collection::vec(generated(), 0..12),
        operands in proptest::collection::btree_set(0..ENTITIES, 0..2),
        words in proptest::collection::btree_set(0..WORDS.len(), 0..4),
    ) {
        let space = space(&claims);
        let rtxn = space.db.read_txn().unwrap();
        let keys = fixture_entity_keys();
        let admits_mention = |_: Option<_>, _| true;
        let admits_source = |_: &MemoryMetadata| true;
        let inventory =
            ScopedRecallInventory::new(&rtxn, space.scope, &keys, &admits_mention, &admits_source);
        let bound: Vec<EntityId> = operands.iter().map(|n| space.entities[*n]).collect();
        let written: BTreeSet<String> = words.iter().map(|n| WORDS[*n].to_owned()).collect();
        let probes = 16_384;
        let mut budget = InventoryBudget::new(256, probes, 128);

        let links = inventory
            .lookup_stated_links(&space.senses, CueStatement::new(&bound, &written), AT, &mut budget)
            .unwrap();

        let got: BTreeSet<(usize, LinkEnd)> = links
            .iter()
            .map(|link| {
                let sense = space.senses.iter().position(|s| *s == link.predicate()).unwrap();
                (sense, link.end())
            })
            .collect();
        prop_assert_eq!(got, expected(&claims, &space.visible, &operands, &words));
        for (sense, predicate) in space.senses.iter().enumerate() {
            let exact: BTreeSet<String> = claims.iter().zip(&space.visible)
                .filter(|(claim, current)| **current && claim.sense == sense && !operands.contains(&claim.subject))
                .filter_map(|(claim, _)| match &claim.object {
                    Object::Literal(literal) if literal.iter().all(|word| words.contains(word)) => {
                        Some(literal.iter().map(|word| WORDS[*word]).collect::<Vec<_>>().join(" "))
                    }
                    _ => None,
                })
                .collect();
            let actual = links.iter()
                .find(|link| link.predicate() == *predicate && link.end() == LinkEnd::Object)
                .map_or(&StatedText::Absent, |link| link.stated_text());
            let expected = match exact.len() {
                0 => StatedText::Absent,
                1 => StatedText::Exact(exact.first().unwrap().as_str().into()),
                _ => StatedText::Unresolved,
            };
            prop_assert_eq!(actual, &expected);
        }

        // One range per sense, one claim lookup per posting, and at most
        // one admitted entity lookup per claim. The point read opens both
        // the retained entity and its citation.
        let pin = inventory.scoped_read(None).unwrap();
        let class_probes = space.entities.iter().map(|&entity| {
            let mut point = InventoryBudget::new(256, probes, 128);
            assert!(pin.canonical_entity(entity, &mut point).unwrap().is_some());
            probes - point.probes_left()
        }).max().unwrap_or_default();
        let spent = probes - budget.probes_left();
        let limit = SENSES + (1 + class_probes) * claims.len();
        prop_assert!(spent <= limit, "{spent} probes over limit {limit} for {} claims", claims.len());
    }
}
