use super::*;
use brain_core::nodes::assertion::{
    AssertionLiteral, FactType, Modality, Polarity, Predicate as AssertionPredicate, SlotRole,
};
use brain_core::nodes::assertion_derivation::{
    AdmissionDisposition, AdmissionReason, AssertionCandidate, AssertionSetRows, CandidateOutcome,
    CandidatePredicate, CandidateRole, CandidateSlot, CitationRef, ComposeLimits,
    ComposedAssertions, ComposedCandidate, DerivationAttemptContext, DerivationGeneration,
    DerivationKey, DetectedMatch, DetectedSpans, StageState,
};
use brain_core::time::Span;
use brain_protocol::schema::{parse_schema, validator::validate_composed, SchemaItem};
use std::{collections::BTreeMap, sync::Arc};

use crate::assertion_ports::AdmissionInput;
use crate::entity::merge::{merge_entity, MergeActor};
use crate::entity::ops::{entity_identity_get, entity_tombstone};
use crate::entity::types::entity_type_lookup_rtxn;
use crate::relation::types::relation_type_lookup_by_qname;
use crate::schema::apply::apply_schema_definitions;
use crate::schema::declared::{ActiveVocabulary, DeclaredSchemaIds, PredicateMatch};
use crate::schema::predicate::predicate_lookup_by_qname;
use crate::space_schema::{ActiveSchemaSnapshot, SchemaSnapshotLimits, SpaceSchemaDecls};
use crate::system_schema::system_declarations;
use crate::tables::memory_payload::put_text;
use crate::tables::statement::statement_from_metadata;

const OVERLAY: &str = r#"
namespace acme

define label_group employment_entities {
    kind: Entity
    labels: [individual: "individual" -> brain:Person, employer: "employer" -> brain:Organization]
}

define relation_type employed_by {
    from: brain:Person
    to: brain:Organization
    cardinality: many-to-many
}
define predicate works_at {
    kind: Fact
    subject: Entity<brain:Person>
    object: Entity<brain:Organization>
    relation: { relation_type: employed_by from_role: subject to_role: object }
    fact_types: [Relationship]
}
define predicate employs {
    kind: Fact
    subject: Entity<brain:Organization>
    object: Entity<brain:Person>
}
define predicate mentions {
    kind: Fact
    subject: Entity<brain:Organization>
    object: Value<text>
}
define predicate home_city {
    kind: Attribute
    subject: Entity<brain:Person>
    object: Value<text>
}
define predicate likes {
    kind: Fact
    subject: Entity<brain:Person>
    object: Value<text>
}
"#;

fn vocabulary(db: &crate::MetadataDb) -> Arc<ActiveVocabulary> {
    let system = system_declarations().unwrap();
    let overlay = parse_schema(OVERLAY).unwrap();
    let limits = SchemaSnapshotLimits::EMBEDDED;
    let decls = SpaceSchemaDecls::from_schema(
        validate_composed(&overlay, system.schema().as_schema()).unwrap(),
    )
    .unwrap();
    let overlay = decls.to_schema(&overlay.namespace).unwrap();
    let snapshot = ActiveSchemaSnapshot::compose(
        identity(),
        1,
        Arc::clone(system.baseline()),
        Some(&overlay),
        limits,
    )
    .unwrap();
    let txn = db.write_txn().unwrap();
    apply_schema_definitions(
        &txn,
        &validate_composed(&overlay, system.schema().as_schema()).unwrap(),
        scope().space_id_bytes,
        1,
        AT,
    )
    .unwrap();
    txn.open_table(crate::MetadataDb::SPACE_SCHEMA_GENERATION_TABLE)
        .unwrap()
        .insert(
            (),
            (
                snapshot.effective_epoch(),
                *snapshot.generation_id().as_bytes(),
            ),
        )
        .unwrap();
    txn.commit().unwrap();

    let txn = db.read_txn().unwrap();
    let mut entities = BTreeMap::new();
    let mut predicates = BTreeMap::new();
    let mut relations = BTreeMap::new();
    for item in snapshot.declarations() {
        match item {
            SchemaItem::EntityType(decl) => {
                let (_, local) = decl.name.split_once(':').unwrap();
                let id = entity_type_lookup_rtxn(
                    &txn,
                    TypeScope::space(scope().namespace_id, scope().space_id_bytes),
                    local,
                )
                .unwrap()
                .unwrap()
                .id();
                entities.insert(decl.name.clone(), id);
            }
            SchemaItem::Predicate(decl) => {
                let (namespace, local) = decl.name.split_once(':').unwrap();
                let decl_scope = DeclScope::space(namespace, scope().space_id_bytes);
                let id = predicate_lookup_by_qname(&txn, decl_scope, local)
                    .unwrap()
                    .unwrap()
                    .id;
                predicates.insert(decl.name.clone(), id);
            }
            SchemaItem::RelationType(decl) => {
                let (namespace, local) = decl.name.split_once(':').unwrap();
                let decl_scope = DeclScope::space(namespace, scope().space_id_bytes);
                let id = relation_type_lookup_by_qname(&txn, decl_scope, local)
                    .unwrap()
                    .unwrap()
                    .id;
                relations.insert(decl.name.clone(), id);
            }
            _ => {}
        }
    }
    snapshot
        .compile_vocabulary(
            &DeclaredSchemaIds::new(entities, predicates, relations),
            limits.view,
        )
        .unwrap()
}

fn citation(text: &str, quote: &str) -> Span {
    let start = text.find(quote).unwrap();
    Span::new(
        start.try_into().unwrap(),
        (start + quote.len()).try_into().unwrap(),
    )
    .unwrap()
}

struct FixtureExtraction<'a> {
    vocabulary: &'a ActiveVocabulary,
    text: &'a str,
    findings: DetectedSpans,
    candidates: Vec<ComposedCandidate>,
}

impl<'a> FixtureExtraction<'a> {
    fn new(vocabulary: &'a ActiveVocabulary, text: &'a str, names: &[(&str, &str)]) -> Self {
        let labels = vocabulary.detection_labels();
        let matches = names
            .iter()
            .map(|&(name, key)| DetectedMatch {
                label: labels
                    .groups()
                    .iter()
                    .flat_map(|group| &group.labels)
                    .find(|label| &*label.key == key)
                    .unwrap()
                    .id,
                span: citation(text, name),
                score: 0.9,
            })
            .collect();
        Self {
            vocabulary,
            text,
            findings: DetectedSpans::new(matches, labels, text, names.len()).unwrap(),
            candidates: Vec::new(),
        }
    }

    fn candidate(&mut self, fact_type: FactType, surface: &str, values: &[&str]) {
        let span = citation(self.text, surface);
        let predicate = match self.vocabulary.resolve_predicate(surface) {
            PredicateMatch::Declared { definition, .. } => CandidatePredicate::Declared {
                id: definition.id,
                surface: span,
            },
            PredicateMatch::Unresolved => CandidatePredicate::Unresolved { surface: span },
        };
        let roles = values
            .iter()
            .enumerate()
            .map(|(role, quote)| {
                let span = citation(self.text, quote);
                let value = self
                    .findings
                    .as_slice()
                    .iter()
                    .find(|finding| finding.span == span)
                    .map_or(
                        CandidateSlot::Literal {
                            citation: CitationRef::Text(span),
                            value: AssertionLiteral::Text,
                        },
                        |finding| CandidateSlot::SpanId(finding.id),
                    );
                CandidateRole {
                    role: SlotRole::new(role.try_into().unwrap()),
                    value,
                }
            })
            .collect();
        let assertion = AssertionCandidate::new(
            vec![CitationRef::Text(
                Span::new(0, self.text.len().try_into().unwrap()).unwrap(),
            )],
            None,
            predicate,
            fact_type,
            roles,
            Vec::new(),
            Polarity::Affirmed,
            Modality::Actual,
            Vec::new(),
        )
        .unwrap();
        self.candidates.push(ComposedCandidate {
            ordinal: self.candidates.len().try_into().unwrap(),
            outcome: CandidateOutcome::Decoded(assertion),
        });
    }

    fn publish(
        self,
        db: &crate::MetadataDb,
        memory_id: MemoryId,
        lsn: u64,
    ) -> (SpaceDerivationApplied, AssertionSetRows) {
        let txn = db.statement_write_txn().unwrap();
        let keys = keys();
        put_text(&txn, Some(&keys), scope(), memory_id, self.text.as_bytes()).unwrap();
        let source_revision = 1;
        let row = txn
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(memory_id.to_be_bytes())
            .unwrap()
            .unwrap()
            .value();
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(
                memory_id.to_be_bytes(),
                row.with_encoded_at_lsn(source_revision),
            )
            .unwrap();
        let attempt = DerivationAttemptContext::new(
            DerivationKey::new(memory_id, DerivationGeneration::new(1).unwrap()).unwrap(),
            source_revision,
            None,
            Arc::clone(self.vocabulary.schema()),
        )
        .unwrap();
        let compose = ComposedAssertions::new(
            self.candidates,
            ComposeLimits {
                max_candidates: 4,
                max_roles: 8,
            },
        )
        .unwrap();
        let input = AdmissionInput::new(
            identity(),
            NAMESPACE,
            &attempt,
            self.text,
            &self.findings,
            &compose,
        )
        .unwrap();
        let prepared = prepare_assertion_set(&txn, &keys, self.vocabulary, input).unwrap();
        let rows = prepared.rows().clone();
        assert_eq!(
            rows.schema_generation_id(),
            self.vocabulary.schema().schema_generation_id()
        );
        let derivation = SpaceDerivation::new(
            identity(),
            NAMESPACE,
            DerivationOrigin::Extraction { memory_id },
            Some(SUBJECT),
            SessionId(4),
            AT,
            DerivationSettlement::Assertions(prepared),
        )
        .unwrap();
        let applied = commit_space_derivation(txn, &derivation, &keys, Lsn(lsn)).unwrap();
        (applied, rows)
    }
}

fn stored(
    db: &crate::MetadataDb,
    vocabulary: &ActiveVocabulary,
    predicate: &str,
) -> Vec<Statement> {
    let PredicateMatch::Declared { definition, .. } = vocabulary.resolve_predicate(predicate)
    else {
        panic!("expected a declared predicate: {predicate}");
    };
    let txn = db.read_txn().unwrap();
    crate::space_stats::statement_snapshot(&txn)
        .unwrap()
        .iter()
        .unwrap()
        .filter_map(|entry| {
            let (_, row) = entry.unwrap();
            let row = row.value();
            (row.predicate_id == definition.id.raw())
                .then(|| statement_from_metadata(&row).unwrap())
        })
        .collect()
}

fn queued(db: &crate::MetadataDb, id: MemoryId) -> bool {
    db.read_txn()
        .unwrap()
        .open_table(EXTRACTION_QUEUE_TABLE)
        .unwrap()
        .get(&id.to_be_bytes())
        .unwrap()
        .is_some()
}

/// Seeds Alice and Alyss by extraction and merges Alyss into Alice.
fn merged_pair(
    db: &crate::MetadataDb,
    vocabulary: &ActiveVocabulary,
    first: MemoryId,
) -> (EntityId, EntityId) {
    let mut input = FixtureExtraction::new(
        vocabulary,
        "Alice met Alyss",
        &[("Alice", "individual"), ("Alyss", "individual")],
    );
    input.candidate(FactType::Event, "met", &["Alice", "Alyss"]);
    let (seeded, _) = input.publish(db, first, 10);
    let (alice, alyss) = (seeded.entities()[0], seeded.entities()[1]);
    merge_into(db, alice, alyss);
    (alice, alyss)
}

fn merge_into(db: &crate::MetadataDb, survivor: EntityId, merged: EntityId) {
    let wtxn = db.statement_write_txn().unwrap();
    merge_entity(
        &wtxn,
        survivor,
        merged,
        0.9,
        "duplicate".into(),
        MergeActor::Space(scope().space_id_bytes),
        3600,
        AT,
    )
    .unwrap();
    wtxn.commit().unwrap();
}

/// A memory naming a merged entity is extracted onto the survivor: its
/// statements and relations land, and the queue row settles.
#[test]
fn extraction_follows_a_merge_to_the_survivor() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let (alice, alyss) = merged_pair(&db, &vocabulary, first);
    seed_memory(&db, memory(2), Some(SUBJECT));
    let mut input = FixtureExtraction::new(
        &vocabulary,
        "Alyss works_at Acme. Alison arrived.",
        &[
            ("Alyss", "individual"),
            ("Acme", "employer"),
            ("Alison", "individual"),
        ],
    );
    input.candidate(FactType::Relationship, "works_at", &["Alyss", "Acme"]);
    input.candidate(FactType::Event, "arrived", &["Alison"]);
    let (applied, _) = input.publish(&db, memory(2), 11);
    assert_eq!(applied.entities()[0], alice);
    assert_eq!(applied.relations().len(), 1);
    let counts = applied.outcome().receipt().counts();
    assert_eq!((counts.statements, counts.dropped), (1, 0));
    let statements = stored(&db, &vocabulary, "works_at");
    assert_eq!(statements.len(), 1);
    assert_eq!(statements[0].subject, SubjectRef::Entity(alice));
    assert!(!queued(&db, memory(2)));

    let alison = applied.entities()[2];
    merge_into(&db, alison, alice);

    // Explicit requests through a merged tag report its stored redirect.
    for (id, ty) in [(0x45, "brain:Person"), (0x47, "brain:Organization")] {
        let refused = commit(
            &db,
            &request(
                DerivedGraph::new(vec![entity(id, ty, "Alyss")], vec![], vec![]).unwrap(),
                1,
            ),
            12,
        );
        assert!(matches!(
            refused,
            Err(SpaceDerivationError::Entity(EntityOpError::Merged { id, into }))
                if id == alyss && into == alice
        ));
    }

    let reused = commit(
        &db,
        &request(
            DerivedGraph::new(vec![entity(0x48, "brain:Person", "Acme")], vec![], vec![]).unwrap(),
            1,
        ),
        12,
    )
    .unwrap();
    assert_eq!(reused.entities(), &[applied.entities()[1]]);

    seed_memory(&db, memory(3), Some(SUBJECT));
    let mut input =
        FixtureExtraction::new(&vocabulary, "Alyss arrived.", &[("Alyss", "individual")]);
    input.candidate(FactType::Event, "arrived", &["Alyss"]);
    let (followed, _) = input.publish(&db, memory(3), 13);
    assert_eq!(followed.entities(), &[alison]);
    let rtxn = db.read_txn().unwrap();
    for (id, into) in [(alyss, alice), (alice, alison)] {
        assert_eq!(
            entity_identity_get(&rtxn, id)
                .unwrap()
                .unwrap()
                .merged_into(),
            Some(into)
        );
    }
}

/// A redirect to a deleted entity downgrades each affected role and omits
/// its canonical projections. The unaffected statement still applies.
#[test]
fn extraction_drops_what_names_an_entity_merged_into_a_deleted_one() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let (alice, _) = merged_pair(&db, &vocabulary, first);
    {
        let wtxn = db.write_txn().unwrap();
        entity_tombstone(&wtxn, &keys(), alice).unwrap();
        wtxn.commit().unwrap();
    }
    seed_memory(&db, memory(2), Some(SUBJECT));
    let mut input = FixtureExtraction::new(
        &vocabulary,
        "Alyss works_at Acme. Acme employs Alyss. Acme mentions a meeting.",
        &[("Alyss", "individual"), ("Acme", "employer")],
    );
    input.candidate(FactType::Relationship, "works_at", &["Alyss", "Acme"]);
    input.candidate(FactType::State, "employs", &["Acme", "Alyss"]);
    input.candidate(FactType::State, "mentions", &["Acme", "a meeting"]);
    let (applied, rows) = input.publish(&db, memory(2), 11);
    let counts = applied.outcome().receipt().counts();
    assert_eq!(
        (counts.entities, counts.statements, counts.relations),
        (1, 1, 0)
    );
    let StageState::Completed(admission) = rows.receipt().admit() else {
        panic!("expected a completed admission");
    };
    let downgraded: Vec<_> = admission
        .downgrades()
        .iter()
        .map(|row| (row.ordinal, row.role))
        .collect();
    assert_eq!(downgraded, [(0, SlotRole::new(0)), (1, SlotRole::new(1))]);
    for ordinal in [0, 1] {
        assert!(matches!(
            rows.assertions()[ordinal].predicate(),
            AssertionPredicate::Unresolved { .. }
        ));
    }
    assert!(stored(&db, &vocabulary, "works_at").is_empty());
    assert!(stored(&db, &vocabulary, "employs").is_empty());
    assert_eq!(stored(&db, &vocabulary, "mentions").len(), 1);
    assert!(applied.relations().is_empty());
    assert!(!queued(&db, memory(2)));
}

/// A candidate with a disallowed fact type is dropped. A candidate with an
/// undeclared predicate remains cited and unresolved alongside the valid fact.
#[test]
fn extraction_drops_a_statement_of_an_undeclared_kind() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let text =
        "Alice home_city Lisbon. Alice home_city Porto. Alice likes tea. Alice enjoys coffee.";
    let mut input = FixtureExtraction::new(&vocabulary, text, &[("Alice", "individual")]);
    input.candidate(FactType::State, "home_city", &["Alice", "Lisbon"]);
    input.candidate(FactType::Attribute, "home_city", &["Alice", "Porto"]);
    input.candidate(FactType::State, "likes", &["Alice", "tea"]);
    input.candidate(FactType::State, "enjoys", &["Alice", "coffee"]);
    let (applied, rows) = input.publish(&db, first, 10);
    let counts = applied.outcome().receipt().counts();
    assert_eq!((counts.statements, counts.dropped), (2, 1));
    let StageState::Completed(admission) = rows.receipt().admit() else {
        panic!("expected a completed admission");
    };
    assert_eq!(
        admission.outcomes()[0].disposition,
        AdmissionDisposition::Dropped(AdmissionReason::InvalidRoleShape)
    );
    let city = stored(&db, &vocabulary, "home_city");
    assert_eq!(city.len(), 1);
    assert_eq!(
        city[0].object,
        StatementObject::Value(StatementValue::Text("Porto".into()))
    );
    assert_eq!(stored(&db, &vocabulary, "likes").len(), 1);
    assert!(matches!(
        rows.assertions().last().unwrap().predicate(),
        AssertionPredicate::Unresolved { surface } if surface.slice(text).unwrap() == "enjoys"
    ));
    assert!(!queued(&db, first));
}
