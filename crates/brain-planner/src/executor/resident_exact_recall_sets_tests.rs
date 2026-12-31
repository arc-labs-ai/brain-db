use std::collections::HashMap;
use std::time::{Duration, Instant};

use brain_core::{
    EntityId, EntityTypeId, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId, Polarity,
    PredicateId, SessionId, SourceGroup, SpaceId, Statement, StatementId, StatementKind,
    StatementObject, StatementValue, SubjectRef, TrustTier, WriterChannel,
};
use brain_metadata::sets::{RelationSenses, SetReading, SetSpan, SetsReadError};
use brain_metadata::tables::entity_class::ClassTagWriter;
use brain_metadata::tables::entity_mention::{
    InventoryBudget, InventoryLookupError, InventoryMatch,
};
use brain_metadata::{MetadataDb, RecordStamp, RowScope};
use brain_protocol::ops::memory::MAX_OCCURRENCE_QUOTE_BYTES;
use brain_storage::{NamespaceUuid, SpaceIdentity};
use uuid::Uuid;

use super::{
    keeps_narrower, member_grant, quote_of, read_sets, MemberRead, Members, OccurrenceSources,
    RecallSets, RecallSetsError, SetClaim, SetPostings, SetScope,
};
use crate::executor::QueryDeadline;
use crate::plan::recall::{AggregateOperator, AnswerTypeCandidate, RecallSlotInput, SlotInventory};
use crate::query::{BoundQuery, QueryScope, RowPredicateSummary};
use crate::query::{IncompleteReason, PullError, QueryFault, WorkBudget};

const NOW: u64 = 1_700_000_000_000_000_000;
const DAY: u64 = 86_400 * 1_000_000_000;
const ATLAS: EntityId = EntityId::from_bytes([2; 16]);
const ORION: EntityId = EntityId::from_bytes([3; 16]);
const BILLING: EntityId = EntityId::from_bytes([5; 16]);
const LEDGER: EntityId = EntityId::from_bytes([6; 16]);
const BUILD_BOX: EntityId = EntityId::from_bytes([7; 16]);
const OWN: u32 = 11;
const DEPLOY: u32 = 12;
const PATCH: u32 = 13;
const APP: u32 = 40;

/// Two teams, the relation stems "own" and "deployed", and the class
/// "app".
struct Inventory;

impl SlotInventory for Inventory {
    fn standing(
        &self,
        _entity: EntityId,
        _budget: &mut InventoryBudget,
    ) -> Result<brain_metadata::EntityStanding, InventoryLookupError> {
        Ok(brain_metadata::EntityStanding::Confirmed)
    }

    fn subjects(
        &self,
        span: &str,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<EntityId>, InventoryLookupError> {
        budget.probe()?;
        Ok(match span {
            "atlas" => InventoryMatch::Unique(ATLAS),
            "orion" => InventoryMatch::Unique(ORION),
            _ => InventoryMatch::Unknown,
        })
    }

    fn relations(
        &self,
        span: &str,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<PredicateId>, InventoryLookupError> {
        budget.probe()?;
        Ok(match span {
            "own" => InventoryMatch::Unique(PredicateId::from(OWN)),
            "deploy" | "deployed" => InventoryMatch::Unique(PredicateId::from(DEPLOY)),
            _ => InventoryMatch::Unknown,
        })
    }

    fn relation_links(
        &self,
        senses: &[PredicateId],
        _entity: EntityId,
        _at: brain_metadata::ReadInstant,
        budget: &mut InventoryBudget,
    ) -> Result<Vec<crate::plan::recall::RelationLink>, InventoryLookupError> {
        budget.probe()?;
        Ok(senses
            .iter()
            .map(|sense| {
                crate::plan::recall::RelationLink::new(
                    *sense,
                    crate::plan::recall::LinkEnd::Subject,
                    Vec::new(),
                )
            })
            .collect())
    }

    fn answer_types(
        &self,
        span: &str,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<AnswerTypeCandidate>, InventoryLookupError> {
        budget.probe()?;
        Ok(match span {
            "app" => {
                InventoryMatch::Unique(AnswerTypeCandidate::EntityType(EntityTypeId::from(APP)))
            }
            _ => InventoryMatch::Unknown,
        })
    }
}

fn query_scope() -> QueryScope {
    QueryScope::from_authorized(
        SpaceIdentity::new(
            NamespaceUuid::parse_dir_name("00000000-0000-0000-0000-000000000001")
                .expect("valid test namespace"),
            SpaceId(Uuid::from_u128(1)),
            Uuid::from_u128(1),
        )
        .expect("valid test identity"),
    )
}

fn aggregate(cue: &str) -> AggregateOperator {
    let bound = BoundQuery::new(
        query_scope(),
        Some(cue),
        None,
        RowPredicateSummary::Unfiltered,
        10,
        Instant::now() + Duration::from_secs(60),
    )
    .expect("valid bound query");
    let slots = RecallSlotInput::new(
        query_scope(),
        &Inventory,
        cue,
        brain_metadata::ReadInstant::at_unix_nanos(1),
    )
    .resolve(&bound)
    .expect("binding reads no storage");
    AggregateOperator::plan(&slots).expect("the cue binds a holder and a span")
}

fn scope() -> RowScope {
    RowScope::from_bytes(7, [0xA1; 16])
}

fn memory(slot: u64) -> MemoryId {
    MemoryId::pack(7, slot, 1)
}

fn text(value: &str) -> StatementObject {
    StatementObject::Value(StatementValue::Text(value.to_owned()))
}

/// A claim cited by `(memory slot, day)` pairs.
fn claim(
    subject: EntityId,
    predicate: u32,
    object: StatementObject,
    cited: &[(u64, u64)],
) -> Statement {
    let evidence = EvidenceRef::inline(
        cited
            .iter()
            .map(|(slot, day)| EvidenceEntry {
                memory_id: memory(*slot),
                source_group: SourceGroup::from_group_id(1),
                confidence_milli: 900,
                timestamp_unix_nanos: NOW - 30 * DAY + day * DAY,
                extractor_id: ExtractorId::from(0),
            })
            .collect(),
    );
    let mut statement = Statement::new_root(
        StatementId::new(),
        StatementKind::Fact,
        SubjectRef::Entity(subject),
        PredicateId::from(predicate),
        object,
        Polarity::Affirmed,
        TrustTier::Observed,
        WriterChannel::first_party(1),
        0.9,
        evidence,
        ExtractorId::from(0),
        NOW - 30 * DAY,
        1,
    );
    statement.valid_from_unix_nanos = Some(NOW - 30 * DAY);
    statement
}

struct Store {
    _dir: tempfile::TempDir,
    db: MetadataDb,
}

fn store(statements: &[Statement], tags: &[(EntityId, u32)]) -> Store {
    let dir = tempfile::tempdir().expect("temp dir");
    let db = MetadataDb::open(dir.path().join("sets.redb")).expect("open metadata");
    let wtxn = db.statement_write_txn().expect("statement txn");
    for statement in statements {
        brain_metadata::statement::write_statement_rows(&wtxn, scope(), SessionId::NONE, statement)
            .expect("write statement");
    }
    wtxn.commit().expect("commit statements");
    let wtxn = db.write_txn().expect("write txn");
    {
        let mut writer = ClassTagWriter::open(&wtxn).expect("class tag writer");
        for (entity, class) in tags {
            writer
                .tag(scope(), *entity, EntityTypeId::from(*class))
                .expect("tag class");
        }
    }
    wtxn.commit().expect("commit tags");
    Store { _dir: dir, db }
}

/// Memory texts by slot; a slot mapped to `None` is one the reader is refused.
#[derive(Default)]
struct Sources {
    texts: HashMap<MemoryId, Option<String>>,
    opened: usize,
    incomplete: bool,
}

impl Sources {
    fn with(texts: &[(u64, Option<&str>)]) -> Self {
        Self {
            texts: texts
                .iter()
                .map(|(slot, text)| (memory(*slot), text.map(str::to_owned)))
                .collect(),
            opened: 0,
            incomplete: false,
        }
    }
}

struct FixtureSources<'a> {
    txn: &'a redb::ReadTransaction,
    sources: &'a mut Sources,
}

impl OccurrenceSources for FixtureSources<'_> {
    fn claim(
        &self,
        id: StatementId,
        budget: &mut WorkBudget,
    ) -> Result<Option<SetClaim>, PullError> {
        budget.charge(1)?;
        let statement = brain_metadata::statement::statement_get(self.txn, id)
            .map_err(SetsReadError::from)
            .map_err(QueryFault::from)?;
        let Some(statement) = statement else {
            return Ok(None);
        };
        let EvidenceRef::Inline(evidence) = &statement.evidence else {
            panic!("fixture claims use inline evidence");
        };
        let Some(witness) = evidence
            .iter()
            .map(|entry| entry.memory_id)
            .find(|memory| self.sources.texts.get(memory).is_some_and(Option::is_some))
        else {
            return Ok(None);
        };
        if self.sources.incomplete {
            budget.mark_incomplete(IncompleteReason::IncompleteSource);
        }
        Ok(Some(SetClaim {
            statement,
            stamp: RecordStamp::new(NOW, 1, 0),
            witness,
            witness_stamp: RecordStamp::new(NOW, 1, 0),
        }))
    }

    fn said_at(
        &self,
        memory: MemoryId,
        _: &mut WorkBudget,
    ) -> Result<Option<Option<u64>>, PullError> {
        Ok(self
            .sources
            .texts
            .get(&memory)
            .and_then(|text| text.as_ref())
            .map(|_| None))
    }

    fn admitted_text(&mut self, memory: MemoryId) -> Result<Option<String>, RecallSetsError> {
        self.sources.opened += 1;
        Ok(self.sources.texts.get(&memory).cloned().flatten())
    }
}

fn read(store: &Store, cue: &str, deadline: Option<Instant>, sources: &mut Sources) -> RecallSets {
    let rtxn = store.db.read_txn().expect("read txn");
    let deadline = QueryDeadline::new(
        deadline.unwrap_or_else(|| Instant::now() + Duration::from_secs(5)),
        Default::default(),
    );
    read_sets(
        SetScope {
            rtxn: &rtxn,
            scope: scope(),
            query: query_scope(),
            now_unix_nanos: NOW,
        },
        &aggregate(cue),
        &deadline,
        &mut FixtureSources {
            txn: &rtxn,
            sources,
        },
    )
    .expect("sets read")
}

fn values(sets: &RecallSets, holder: EntityId) -> Vec<StatementObject> {
    let mut values: Vec<StatementObject> = sets
        .sets()
        .iter()
        .filter(|set| set.holder() == holder)
        .flat_map(|set| set.members().iter().map(|member| member.value.clone()))
        .collect();
    values.sort_by_key(|value| format!("{value:?}"));
    values
}

/// Atlas owns the billing API, told twice, and the ledger, told twice; Orion
/// owns the search index, told once.
fn owned() -> Vec<Statement> {
    vec![
        claim(ATLAS, OWN, text("billing API"), &[(1, 1), (2, 3)]),
        claim(ATLAS, OWN, text("ledger"), &[(3, 5), (5, 6)]),
        claim(ORION, OWN, text("search index"), &[(4, 2)]),
    ]
}

fn owned_texts() -> Sources {
    Sources::with(&[
        (1, Some("Atlas took over the billing API today.")),
        (
            2,
            Some(
                "Long thread, and most of it is about the migration window, the rollback plan, \
                 the on-call rota and who signs off — but in the end the billing API is Atlas's \
                 again.",
            ),
        ),
        (3, Some("The ledger moves to Atlas.")),
        (4, Some("Orion: we own the search index.")),
        (5, Some("Ledger ownership confirmed for Atlas")),
    ])
}

#[test]
fn distinct_members_precede_citation_budget() {
    let store = store(&owned(), &[]);
    let mut sources = owned_texts();
    let sets = read(&store, "Which apps does Atlas own?", None, &mut sources);

    assert_eq!(sets.sets().len(), 1);
    let set = &sets.sets()[0];
    assert_eq!(set.holder(), ATLAS);
    assert!(matches!(
        set.spans()[0].readings(),
        [SetReading::Relation(_), ..]
    ));
    assert_eq!(
        set.relaxed(),
        &[1],
        "no member is tagged an app, so the class span is dropped and reported"
    );
    assert_eq!(set.total(), 2);
    assert!(!set.stopped());
    assert_eq!(
        values(&sets, ATLAS),
        [text("billing API"), text("ledger")],
        "Orion's app is never Atlas's member"
    );
    for member in set.members() {
        assert_eq!(member.occurrences.len(), 2);
        let quote = sets
            .quote(member.occurrences[0].memory)
            .expect("a member's first occurrence is quoted");
        assert!(quote.as_str().len() <= MAX_OCCURRENCE_QUOTE_BYTES);
    }
    assert!(
        sets.quote(memory(4)).is_none(),
        "Orion's memory is never opened"
    );
    assert_eq!(sources.opened, 2, "one quote per member");
}

#[test]
fn a_claim_told_once_is_not_a_set() {
    let store = store(&owned(), &[]);
    let mut sources = owned_texts();
    let sets = read(&store, "Which apps does Orion own?", None, &mut sources);
    assert!(sets.is_empty());
}

#[test]
fn occurrences_the_reader_is_refused_are_never_listed_counted_or_quoted() {
    let store = store(&owned(), &[]);
    let mut sources = Sources::with(&[
        (1, Some("Atlas took over the billing API today.")),
        (2, Some("The billing API is Atlas's again.")),
        (3, None),
        (5, None),
    ]);
    let sets = read(&store, "Which apps does Atlas own?", None, &mut sources);
    assert_eq!(values(&sets, ATLAS), [text("billing API")]);
    let set = &sets.sets()[0];
    assert_eq!(
        set.total(),
        1,
        "a member the reader is refused is not counted"
    );
    assert!(!set.stopped());
    assert!(sets.quote(memory(3)).is_none());
    assert!(sets.quote(memory(5)).is_none());
}

#[test]
fn a_passed_deadline_returns_no_sets_and_opens_no_memory() {
    let store = store(&owned(), &[]);
    let mut sources = owned_texts();
    let sets = read(
        &store,
        "Which apps does Atlas own?",
        Some(Instant::now()),
        &mut sources,
    );
    assert!(sets.is_empty());
    assert_eq!(sources.opened, 0);
}

#[test]
fn two_holders_holding_one_value_mark_it_shared_and_keep_their_own_values_apart() {
    let store = store(
        &[
            claim(
                ATLAS,
                OWN,
                StatementObject::Entity(BILLING),
                &[(1, 1), (2, 3)],
            ),
            claim(ATLAS, OWN, StatementObject::Entity(LEDGER), &[(3, 5)]),
            claim(
                ORION,
                OWN,
                StatementObject::Entity(BILLING),
                &[(4, 2), (5, 4)],
            ),
        ],
        &[(BILLING, APP), (LEDGER, APP)],
    );
    let mut sources = Sources::with(&[
        (1, Some("Atlas owns billing")),
        (2, Some("Atlas still owns billing")),
        (3, Some("Atlas took the ledger")),
        (4, Some("Orion co-owns billing")),
        (5, Some("Orion co-owns billing too")),
    ]);
    let sets = read(
        &store,
        "Which apps do Atlas and Orion own?",
        None,
        &mut sources,
    );
    let shared = |holder: EntityId, value: EntityId| {
        sets.sets()
            .iter()
            .filter(|set| set.holder() == holder)
            .flat_map(|set| set.members())
            .find(|member| member.value.as_entity() == Some(value))
            .map(|member| member.shared)
    };
    assert_eq!(shared(ATLAS, BILLING), Some(true));
    assert_eq!(shared(ORION, BILLING), Some(true));
    assert_eq!(shared(ATLAS, LEDGER), Some(false));
    assert_eq!(shared(ORION, LEDGER), None);
}

#[test]
fn a_class_span_reads_the_holders_claims_about_entities_of_that_class() {
    let store = store(
        &[
            claim(ATLAS, DEPLOY, StatementObject::Entity(BILLING), &[(1, 1)]),
            claim(ATLAS, OWN, StatementObject::Entity(LEDGER), &[(2, 3)]),
            claim(
                ATLAS,
                PATCH,
                StatementObject::Entity(BUILD_BOX),
                &[(3, 4), (4, 5)],
            ),
            claim(ORION, DEPLOY, StatementObject::Entity(LEDGER), &[(5, 2)]),
        ],
        &[(BILLING, APP), (LEDGER, APP)],
    );
    let mut sources = Sources::with(&[
        (1, Some("Deployed billing")),
        (2, Some("Owns the ledger")),
        (3, Some("Patched the build box")),
        (4, Some("Patched the build box again")),
        (5, Some("Orion deployed the ledger")),
    ]);
    let sets = read(&store, "Which apps did Atlas run?", None, &mut sources);
    assert_eq!(sets.sets().len(), 1);
    assert!(matches!(
        sets.sets()[0].spans()[0].readings(),
        [SetReading::Class(class)] if *class == EntityTypeId::from(APP)
    ));
    assert_eq!(
        values(&sets, ATLAS),
        {
            let mut expected = vec![
                StatementObject::Entity(BILLING),
                StatementObject::Entity(LEDGER),
            ];
            expected.sort_by_key(|value| format!("{value:?}"));
            expected
        },
        "the build box is not an app and Orion's deploy is not Atlas's"
    );
}

/// The apps Atlas deployed: the relation span and the
/// class span conjoin, and a value under the relation outside the class is
/// no member.
#[test]
fn a_relation_span_and_a_class_span_conjoin() {
    let store = store(
        &[
            claim(ATLAS, DEPLOY, StatementObject::Entity(BILLING), &[(1, 1)]),
            claim(ATLAS, DEPLOY, StatementObject::Entity(LEDGER), &[(2, 3)]),
            claim(ATLAS, DEPLOY, StatementObject::Entity(BUILD_BOX), &[(3, 4)]),
        ],
        &[(BILLING, APP), (LEDGER, APP)],
    );
    let mut sources = Sources::with(&[
        (1, Some("Deployed billing")),
        (2, Some("Deployed the ledger")),
        (3, Some("Deployed the build box")),
    ]);
    let sets = read(&store, "Which apps has Atlas deployed?", None, &mut sources);
    let set = &sets.sets()[0];
    assert!(set.relaxed().is_empty());
    assert_eq!(set.total(), 2);
}

/// Records `entity` in the space, open when `open`: found, its identity not
/// yet known.
fn put_entity(store: &Store, entity: EntityId, open: bool) {
    use brain_metadata::tables::entity::{OpenIdentity, ENTITIES_TABLE};
    use redb::ReadableTable as _;
    let name = format!("entity-{}", entity.to_bytes()[0]);
    let wtxn = store.db.write_txn().expect("write txn");
    let entity_type =
        brain_metadata::test_support::fixture_entity_type(&wtxn, scope().namespace_id, "Concept");
    let row = brain_core::Entity::new_active(entity, entity_type, name.clone(), name, 0);
    brain_metadata::entity::ops::entity_put_named(
        &wtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        scope(),
        &row,
        Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
        SessionId::NONE,
        memory(1),
        1,
    )
    .expect("put entity");
    if open {
        let mut table = wtxn.open_table(ENTITIES_TABLE).expect("entities");
        let stored = table
            .get(&entity.to_bytes())
            .expect("entity read")
            .expect("entity row")
            .value();
        table
            .insert(&entity.to_bytes(), stored.opened(OpenIdentity::Described))
            .expect("open entity");
    }
    wtxn.commit().expect("commit entity");
}

#[test]
fn a_set_with_an_open_member_has_unknown_completeness() {
    // Ledger confirmed, open, or a row the reader cannot read: an entity
    // whose row is absent is not known either.
    for ledger in [Some(false), Some(true), None] {
        let open = ledger != Some(false);
        let store = store(
            &[
                claim(ATLAS, DEPLOY, StatementObject::Entity(BILLING), &[(1, 1)]),
                claim(ATLAS, DEPLOY, StatementObject::Entity(LEDGER), &[(2, 3)]),
            ],
            &[(BILLING, APP), (LEDGER, APP)],
        );
        put_entity(&store, BILLING, false);
        if let Some(opened) = ledger {
            put_entity(&store, LEDGER, opened);
        }
        let mut sources = Sources::with(&[
            (1, Some("Deployed billing")),
            (2, Some("Deployed the ledger")),
        ]);
        let sets = read(&store, "Which apps has Atlas deployed?", None, &mut sources);
        let set = &sets.sets()[0];
        assert_eq!(set.total(), 2, "the open member is still listed");
        assert_eq!(
            set.has_open_member(),
            open,
            "an open member leaves the set's completeness unknown"
        );
    }
}

#[test]
fn set_constraint_selection_precedes_optional_set_publication() {
    let members = [BILLING, LEDGER, BUILD_BOX];
    let claims = std::array::from_fn::<_, 3, _>(|index| {
        let slot = index as u64 + 1;
        claim(
            ATLAS,
            DEPLOY,
            StatementObject::Entity(members[index]),
            &[(slot, slot)],
        )
    });
    let tags = [(BILLING, APP), (LEDGER, APP)];
    for strict_members in 0..=tags.len() {
        let store = store(&claims, &tags[..strict_members]);
        let mut sources = Sources::with(&[(1, Some("A")), (2, Some("B")), (3, Some("C"))]);
        let sets = read(&store, "Which apps has Atlas deployed?", None, &mut sources);
        match strict_members {
            0 => {
                let [set] = sets.sets() else {
                    panic!("expected relaxed discovery")
                };
                assert_eq!(set.relaxed(), &[1]);
                assert_eq!(set.total(), 3);
            }
            1 => assert!(
                sets.is_empty(),
                "a strictly matching singleton cannot widen the query"
            ),
            2 => {
                let [set] = sets.sets() else {
                    panic!("expected a strict set")
                };
                assert!(set.relaxed().is_empty());
                assert_eq!(set.total(), 2);
                assert_eq!(
                    values(&sets, ATLAS),
                    [BILLING, LEDGER].map(StatementObject::Entity)
                );
            }
            _ => unreachable!(),
        }
    }
}

#[test]
fn set_constraint_rejects_a_count_from_incomplete_input() {
    let store = store(
        &[claim(
            ATLAS,
            DEPLOY,
            StatementObject::Entity(BILLING),
            &[(1, 1)],
        )],
        &[(BILLING, APP)],
    );
    let txn = store.db.read_txn().unwrap();
    let postings = SetPostings::open(&txn, scope()).unwrap();
    let at = SetScope {
        rtxn: &txn,
        scope: scope(),
        query: query_scope(),
        now_unix_nanos: NOW,
    };
    let aggregate = aggregate("Which apps has Atlas deployed?");
    let query = &aggregate.reads()[0];
    let mut sources = Sources::with(&[(1, Some("A"))]);
    let deadline = QueryDeadline::new(Instant::now() + Duration::from_secs(5), Default::default());
    for incomplete in [false, true] {
        sources.incomplete = incomplete;
        let sources = FixtureSources {
            txn: &txn,
            sources: &mut sources,
        };
        let reader = MemberRead {
            at,
            query,
            store: &postings,
            sources: &sources,
            refused: Default::default(),
        };
        let mut budget = member_grant(&deadline).unwrap();
        let counted = reader.execute(&[0, 1], true, &mut budget);
        if incomplete {
            assert!(budget
                .incomplete()
                .contains(IncompleteReason::IncompleteSource));
            assert!(matches!(counted, Err(RecallSetsError::IncompleteBinding)));
        } else {
            assert!(matches!(counted, Ok(Members::Count(1))));
        }
    }
}

#[test]
fn a_quote_starts_at_the_sentence_that_spells_its_value_and_fits_the_bound() {
    assert_eq!(
        quote_of(
            "We met at noon. Then I won the Chess Open!",
            Some("chess open")
        )
        .as_str(),
        "Then I won the Chess Open!"
    );
    assert_eq!(
        quote_of("Nothing named here.", Some("Chess Open")).as_str(),
        "Nothing named here."
    );
    let long = format!("{} and finally the Chess Open fell to me", "é".repeat(200));
    let quote = quote_of(&long, Some("Chess Open"));
    assert!(quote.as_str().len() <= MAX_OCCURRENCE_QUOTE_BYTES);
    assert!(quote.as_str().contains("Chess Open"), "{}", quote.as_str());
    let prefix = quote_of(&"ü".repeat(200), None);
    assert!(prefix.as_str().len() <= MAX_OCCURRENCE_QUOTE_BYTES);
    assert!(prefix.as_str().chars().all(|ch| ch == 'ü'));
}

#[test]
fn complete_member_totals_survive_payload_paging() {
    use brain_protocol::{
        encoded_len, Capped, ClaimCurrencyWire, ClaimKindWire, ClaimRelationWire, ClaimSources,
        ClaimValueWire, EntityRefWire, HitClaim, MemberEvidenceWire, MemberRoleWire,
        RelationClassWire, SetMemberWire, SetOccurrenceWire, SetReadingKindWire, SetReadingWire,
        SetSpanWire, SetTruncationWire, SetView, Sets,
    };

    let store = store(&owned(), &[]);
    let mut sources = owned_texts();
    let recall = read(&store, "Which apps does Atlas own?", None, &mut sources);
    let set = &recall.sets()[0];
    assert_eq!(set.total(), 2);
    assert!(!set.stopped());
    let holder = EntityRefWire {
        id: set.holder().to_bytes(),
        name: None,
        kind: None,
    };
    let spans = vec![SetSpanWire {
        readings: vec![SetReadingWire {
            label: "owns".into(),
            kind: SetReadingKindWire::Relation,
        }],
        relaxed: false,
        occurrences: None,
    }];
    let members = set
        .members()
        .iter()
        .map(|member| {
            let source = member.occurrences[0].memory;
            let claim = HitClaim {
                holder: Some(holder.clone()),
                subject_text: "Atlas".into(),
                relation: ClaimRelationWire {
                    label: "owns".into(),
                    class: RelationClassWire::Declared,
                },
                value: ClaimValueWire::Literal {
                    text: format!("{:?}", member.value),
                },
                polarity: brain_core::nodes::Polarity::Positive,
                modality: brain_core::nodes::Modality::Actual,
                kind: ClaimKindWire::State,
                currency: ClaimCurrencyWire::Current,
                event_at_unix_nanos: None,
                assertion_times: None,
                sources: ClaimSources::new(0, Capped::new(Vec::new()).unwrap()).unwrap(),
            };
            let occurrences: Vec<_> = member
                .occurrences
                .iter()
                .map(|item| SetOccurrenceWire {
                    memory_id: item.memory.raw(),
                    session_ordinal: None,
                    at_unix_nanos: item.at_unix_nanos,
                })
                .collect();
            let total = occurrences.len() as u32;
            SetMemberWire::new(
                claim,
                MemberRoleWire::Object,
                occurrences,
                total,
                MemberEvidenceWire::Quote {
                    memory_id: source.raw(),
                    text: recall.quote(source).unwrap().clone(),
                },
            )
            .unwrap()
        })
        .collect();
    let skeleton = SetView::new(
        holder.clone(),
        spans.clone(),
        vec![],
        set.total(),
        Some(SetTruncationWire::Budget),
    )
    .unwrap();
    let whole = SetView::new(holder, spans, members, set.total(), None).unwrap();
    let fitted = Sets::fitted(vec![whole], encoded_len(&Sets::new(vec![skeleton])));
    assert_eq!(fitted.len(), 1);
    assert!(fitted[0].members().is_empty());
    assert_eq!(fitted[0].truncation(), Some(SetTruncationWire::Budget));
    assert_eq!(fitted[0].total(), 2);
}

mod exact_projection {
    use std::cell::Cell;
    use std::num::NonZeroUsize;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;

    use super::{
        Duration, Instant, NamespaceUuid, QueryDeadline, QueryScope, RecordStamp, SpaceId,
        SpaceIdentity, Uuid,
    };
    use crate::executor::{
        execute_exact_set, execute_read_page, PageAccessError, PageAccessPhase, PageBinding,
        PageIncomplete, PageOutcome, PageRequest,
    };
    use crate::plan::recall::{SetIntent, SetProjection};
    use crate::query::*;

    use crate::executor::coverage_assembly::{
        execute_coverage, AssembleCoverage, CoverageAccess, CoverageError, CoverageInsufficiency,
        CoverageKey, CoverageLease, CoverageOrderKey, CoverageOutcome, CoverageRequest, Envelope,
        ObligationState, OmissionCount, PageCost, ProofBundle, RankedDelivery, RankedPool,
        RankedPopulation, SourceImage,
    };
    use crate::plan::recall::{
        AnswerCardinality, AnswerDeclaration, RequiredIntent, RequiredProjection,
        SourceRequirement, WitnessMultiplicity,
    };

    const GROUP: Var = Var(0);
    const MEMBER: Var = Var(1);
    const ELIGIBLE: Var = Var(2);
    const TOTAL: Var = Var(3);
    const GRANT: OperatorBudget = OperatorBudget::new(1_024, 100_000, 1_048_576, 1_024);

    #[derive(Clone)]
    struct Entry {
        group: Option<u64>,
        member: Option<i64>,
        recorded: u64,
        citation: u8,
        eligible: bool,
    }

    impl Entry {
        fn new(group: Option<u64>, member: Option<i64>, recorded: u64, citation: u8) -> Self {
            Self {
                group,
                member,
                recorded,
                citation,
                eligible: true,
            }
        }

        fn scalar(&self, var: Var) -> Scalar {
            match var {
                GROUP => self
                    .group
                    .map_or(Scalar::Null(ScalarType::Unsigned), Scalar::Unsigned),
                MEMBER => self
                    .member
                    .map_or(Scalar::Null(ScalarType::Integer), Scalar::Integer),
                ELIGIBLE => Scalar::Bool(self.eligible),
                _ => panic!("unknown fixture field"),
            }
        }
    }

    struct Readings {
        domain: ReadDomain,
        rows: Vec<Vec<Entry>>,
        interrupt: Option<RelationOccurrence>,
    }

    impl RowSource for Readings {
        fn scope(&self) -> QueryScope {
            self.domain.scope()
        }

        fn open<'a>(
            &'a self,
            request: ReadRequest<'a, '_>,
            _: &mut WorkBudget,
        ) -> Result<Box<dyn RowPull + 'a>, PullError> {
            let occurrence = request.source().occurrence();
            let mut rows = self.rows[occurrence.0 as usize].iter();
            let contract = request.contract();
            Ok(Box::new(move |budget: &mut WorkBudget| {
                let Some(entry) = rows.next() else {
                    return Ok(if self.interrupt == Some(occurrence) {
                        RowStep::Stopped(QueryStop::Work)
                    } else {
                        RowStep::Exhausted
                    });
                };
                budget.candidate()?;
                let stamp = RecordStamp::new(entry.recorded, 1, 0);
                let claim = VersionedRow {
                    scope: self.scope(),
                    kind: IdentityType::Claim,
                    id: [1; 16],
                    recorded_from: stamp,
                };
                let citation = VersionedRow {
                    kind: IdentityType::Memory,
                    id: [entry.citation; 16],
                    ..claim
                };
                let mut projected = ProjectedRow::new(contract, budget)?;
                for field in contract.shape().fields() {
                    projected.push(&entry.scalar(field.var()))?;
                }
                projected.witness(
                    Witness::reference(occurrence, claim, citation).unwrap(),
                    budget,
                )?;
                Ok(RowStep::Row(projected.finish(RowIdentity::Stored(claim))?))
            }))
        }
    }

    impl RequiredRowSource for Readings {
        fn read_domain(&self) -> ReadDomain {
            self.domain
        }

        fn validate_witness(&self, _: Witness, budget: &mut WorkBudget) -> Result<(), PullError> {
            budget.charge(1)?;
            Ok(())
        }
    }

    fn domain() -> ReadDomain {
        let scope = QueryScope::from_authorized(
            SpaceIdentity::new(
                NamespaceUuid::allocate(),
                SpaceId(Uuid::from_u128(1)),
                Uuid::from_u128(1),
            )
            .unwrap(),
        );
        ReadDomain::new(
            scope,
            ReadPinIdentity::new(1),
            Some(RecordStamp::new(1_000, 1, 0)),
            Some(17),
        )
    }

    fn deadline() -> QueryDeadline {
        QueryDeadline::new(
            Instant::now() + Duration::from_secs(60),
            Arc::new(AtomicBool::new(false)),
        )
    }

    fn sort(var: Var) -> SortKey {
        SortKey {
            var,
            direction: SortDirection::Ascending,
            nulls: NullOrder::Last,
        }
    }

    fn scan(scope: QueryScope, occurrence: u32, ordered: bool) -> RowPlan {
        let shape = RowShape::new(vec![
            Field::optional(GROUP, ScalarType::Unsigned),
            Field::optional(MEMBER, ScalarType::Integer),
            Field::required(ELIGIBLE, ScalarType::Bool),
        ])
        .unwrap();
        let source = ReadSource::new(
            "declared input",
            RelationOccurrence(occurrence),
            shape,
            if ordered {
                vec![sort(GROUP), sort(MEMBER)]
            } else {
                vec![]
            },
        )
        .unwrap();
        RowPlan::new(scope, RowOperator::Scan(source), vec![]).unwrap()
    }

    fn reading(scope: QueryScope, occurrence: u32, ordered: bool) -> RowPlan {
        let predicate = Expr::And(Box::new([
            Expr::Compare(
                Comparison::Equal,
                Operand::Field(ELIGIBLE),
                Operand::Literal(Scalar::Bool(true)),
            ),
            Expr::Or(Box::new([
                Expr::IsNull(Operand::Field(MEMBER)),
                Expr::Compare(
                    Comparison::Greater,
                    Operand::Field(MEMBER),
                    Operand::Literal(Scalar::Integer(-4)),
                ),
            ])),
        ]));
        RowPlan::new(
            scope,
            RowOperator::Filter(predicate),
            vec![scan(scope, occurrence, ordered)],
        )
        .unwrap()
    }

    fn set_plan(
        domain: ReadDomain,
        inputs: u32,
        group: Vec<Var>,
        projection: SetProjection,
        order: Vec<SortKey>,
    ) -> RowPlan {
        let readings = (0..inputs)
            .map(|index| reading(domain.scope(), index, inputs == 1))
            .collect();
        SetIntent::new(readings, group, vec![MEMBER], projection)
            .unwrap()
            .into_plan(order)
            .unwrap()
    }

    fn exact(plan: &RowPlan, source: Readings) -> crate::executor::ExactSetRows {
        let deadline = deadline();
        let PhysicalPlan::Rows(plan) =
            PhysicalPlan::lower_rows(plan, None, QueryBudget::new(GRANT), deadline.expires_at())
                .unwrap()
        else {
            panic!("expected checked row plan")
        };
        let mut work = WorkBudget::new(
            GRANT.rows() as usize,
            GRANT.candidates() as usize,
            GRANT.bytes() as usize,
            deadline,
        )
        .unwrap();
        execute_exact_set(&plan, source.domain, source, &mut work)
    }

    fn scalar_rows<'a>(rows: impl IntoIterator<Item = &'a PulledRow>, var: Var) -> Vec<Scalar> {
        rows.into_iter()
            .map(|row| row.row().value(var).unwrap().clone())
            .collect()
    }

    fn candidates(size: u8, reverse: bool) -> Vec<Vec<Entry>> {
        let mut first = (0..size)
            .map(|index| {
                Entry::new(
                    Some(u64::from(index % 3)),
                    Some(i64::from(index % 5)),
                    u64::from(index / 2 + 1),
                    index + 1,
                )
            })
            .collect::<Vec<_>>();
        first.push(Entry::new(None, None, 9, 40));
        let mut rejected = Entry::new(Some(2), Some(6), 10, 42);
        rejected.eligible = false;
        first.push(rejected);
        let mut second = first
            .iter()
            .take(usize::from(size / 2))
            .cloned()
            .collect::<Vec<_>>();
        second.push(Entry::new(None, Some(-1), 8, 41));
        if reverse {
            first.reverse();
            second.reverse();
        }
        vec![first, second]
    }

    #[test]
    fn exact_set_reduction_precedes_display_and_requires_exhaustion() {
        let domain = domain();
        let count = SetProjection::Count {
            output: TOTAL,
            present: Some(MEMBER),
        };
        for size in [0, 1, 2, 8, 17, 31] {
            let rows = candidates(size, false);
            let plan = set_plan(domain, 2, vec![], count, vec![]);
            let result = exact(
                &plan,
                Readings {
                    domain,
                    rows: rows.clone(),
                    interrupt: None,
                },
            );
            assert!(matches!(
                result.outcome().status(),
                ReadStatus::ExhaustedExact(_)
            ));
            let expected = u64::from(size.min(5)) + 1;
            assert_eq!(
                scalar_rows(result.rows().iter().take(1), TOTAL),
                [Scalar::Unsigned(expected)]
            );
            let stopped = exact(
                &plan,
                Readings {
                    domain,
                    rows,
                    interrupt: Some(RelationOccurrence(1)),
                },
            );
            assert!(matches!(
                stopped.outcome().status(),
                ReadStatus::Incomplete(_)
            ));
            assert!(stopped.rows().is_empty());
        }
        let conjunction = RowPlan::new(
            domain.scope(),
            RowOperator::Join {
                kind: JoinKind::Inner,
                keys: [GROUP, MEMBER, ELIGIBLE]
                    .map(|var| JoinKey {
                        left: var,
                        right: var,
                    })
                    .into(),
                residual: None,
            },
            vec![
                reading(domain.scope(), 0, true),
                reading(domain.scope(), 1, true),
            ],
        )
        .unwrap();
        let plan = SetIntent::new(vec![conjunction], vec![], vec![MEMBER], count)
            .unwrap()
            .into_plan(vec![])
            .unwrap();
        let interrupted = exact(
            &plan,
            Readings {
                domain,
                rows: vec![vec![], vec![Entry::new(Some(1), Some(2), 3, 4)]],
                interrupt: Some(RelationOccurrence(1)),
            },
        );
        assert!(
            matches!(interrupted.outcome().status(), ReadStatus::Incomplete(_)),
            "{:?}",
            interrupted.outcome().status()
        );
        assert!(interrupted.rows().is_empty());
        for projection in [
            count,
            SetProjection::Min {
                output: TOTAL,
                value: MEMBER,
            },
            SetProjection::Max {
                output: TOTAL,
                value: MEMBER,
            },
        ] {
            let empty = exact(
                &set_plan(domain, 1, vec![], projection, vec![]),
                Readings {
                    domain,
                    rows: vec![vec![]],
                    interrupt: None,
                },
            );
            let scalar = if projection == count {
                Scalar::Unsigned(0)
            } else {
                Scalar::Null(ScalarType::Integer)
            };
            assert_eq!(scalar_rows(empty.rows(), TOTAL), [scalar]);
            let plan = set_plan(domain, 1, vec![GROUP], projection, vec![sort(GROUP)]);
            let empty_groups = exact(
                &plan,
                Readings {
                    domain,
                    rows: vec![vec![]],
                    interrupt: None,
                },
            );
            assert!(empty_groups.rows().is_empty());
            let grouped = exact(
                &plan,
                Readings {
                    domain,
                    rows: vec![vec![
                        Entry::new(Some(0), Some(-3), 7, 2),
                        Entry::new(Some(0), Some(-3), 8, 3),
                        Entry::new(Some(0), Some(2), 9, 4),
                        Entry::new(None, None, 10, 5),
                    ]],
                    interrupt: None,
                },
            );
            assert_eq!(
                scalar_rows(grouped.rows(), GROUP),
                [Scalar::Unsigned(0), Scalar::Null(ScalarType::Unsigned)]
            );
            let first = match projection {
                SetProjection::Count { .. } => Scalar::Unsigned(2),
                SetProjection::Min { .. } => Scalar::Integer(-3),
                SetProjection::Max { .. } => Scalar::Integer(2),
                SetProjection::List => unreachable!(),
            };
            let last = if projection == count {
                Scalar::Unsigned(0)
            } else {
                Scalar::Null(ScalarType::Integer)
            };
            assert_eq!(scalar_rows(grouped.rows(), TOTAL), [first, last]);
        }
    }

    #[test]
    fn typed_members_and_parallel_witnesses_have_stable_order() {
        let domain = domain();
        let plan = set_plan(
            domain,
            2,
            vec![GROUP],
            SetProjection::List,
            vec![sort(GROUP)],
        );
        for size in [0, 1, 3, 9, 17, 31] {
            let project = |permuted| {
                let result = exact(
                    &plan,
                    Readings {
                        domain,
                        rows: candidates(size, permuted),
                        interrupt: None,
                    },
                );
                assert!(matches!(
                    result.outcome().status(),
                    ReadStatus::ExhaustedExact(_)
                ));
                let mut evidence = WorkBudget::new(0, 100_000, 1_048_576, deadline()).unwrap();
                result
                    .rows()
                    .iter()
                    .map(|row| {
                        let mut witnesses = Vec::new();
                        assert!(!row.visit_witnesses(&mut evidence, |witness| {
                            witnesses.push((
                                witness.occurrence().0,
                                witness.row().recorded_from,
                                witness.source().unwrap().id,
                            ));
                        }));
                        (
                            row.row().value(GROUP).unwrap().clone(),
                            row.row().value(MEMBER).unwrap().clone(),
                            witnesses,
                        )
                    })
                    .collect::<Vec<_>>()
            };
            let stable = project(false);
            assert_eq!(stable, project(true));
            assert_eq!(
                stable
                    .iter()
                    .map(|(_, _, proof)| proof.len())
                    .sum::<usize>(),
                usize::from(size + size / 2) + 2
            );
        }
    }

    #[derive(Eq, Hash, Ord, PartialEq, PartialOrd)]
    struct MemberKey(Option<u64>);

    impl CoverageOrderKey for MemberKey {
        fn key_bytes(&self) -> usize {
            0
        }
    }

    struct CurrentCoverage {
        binding: PageBinding,
        revoked: bool,
    }

    impl CoverageAccess<()> for CurrentCoverage {
        fn binding(&mut self, _: &()) -> Result<PageBinding, PageAccessError> {
            Ok(self.binding)
        }

        fn witness(
            &mut self,
            _: &(),
            _: Witness,
            budget: &mut WorkBudget,
        ) -> Result<(), CoverageError> {
            if self.revoked {
                return Err(CoverageError::Access(PageIncomplete::AccessRevoked));
            }
            Ok(budget.charge(1)?)
        }

        fn optional_source(
            &mut self,
            _: &(),
            _: VersionedRow,
            budget: &mut WorkBudget,
        ) -> Result<(), CoverageError> {
            Ok(budget.charge(1)?)
        }
    }

    fn ranked_context(
        _: &(),
        _: PageCost,
        budget: &mut WorkBudget,
    ) -> Result<RankedPool<i64>, QueryStop> {
        let mut ranked = RankedPool::new(RankedPopulation::Windowed, 2);
        for value in [8, 9] {
            ranked.push(Envelope::new(2, 0, budget, || value)?, None, budget)?;
        }
        Ok(ranked)
    }

    type FixtureRanker = fn(&(), PageCost, &mut WorkBudget) -> Result<RankedPool<i64>, QueryStop>;
    type FixtureCoverage = CoverageOutcome<(), MemberKey, (), u8, i64, FixtureRanker>;

    fn projected_proof(
        branch: BranchId,
        row: PulledRow,
        collector: &mut AssembleCoverage<MemberKey, (), u8>,
        budget: &mut WorkBudget,
    ) -> Result<RowConsumption, ReadFailure> {
        let member = match row.row().value(GROUP).unwrap() {
            Scalar::Null(_) => None,
            Scalar::Unsigned(value) => Some(*value),
            _ => panic!("fixture contains an unsigned member or typed null"),
        };
        let mut incidences = Vec::new();
        let mut sources = Vec::new();
        row.visit_required_proof(budget, |witness, budget| {
            let source = witness.source().unwrap();
            incidences.push(witness);
            sources.push(SourceImage::encode(source, 5, budget, || {
                vec![source.id[0]; 5].into_boxed_slice()
            })?);
            Ok(())
        })?;
        let payload = sources[0].version().id[0];
        collector.observe(
            ProofBundle::checked(
                CoverageKey::new(branch, MemberKey(member)),
                (),
                incidences.into_boxed_slice(),
                sources.into_boxed_slice(),
                Envelope::new(3, 0, budget, || payload)?,
                budget,
            )?,
            budget,
        )?;
        Ok(RowConsumption::Continue)
    }

    fn coverage_intent(
        domain: ReadDomain,
        multiplicity: WitnessMultiplicity,
    ) -> Arc<RequiredIntent> {
        Arc::new(
            RequiredIntent::checked(
                RequiredProjection::Claims,
                AnswerCardinality::Set,
                (0..3)
                    .map(|occurrence| {
                        let mut declaration = AnswerDeclaration::rows([GROUP], multiplicity);
                        declaration.sources.push((
                            RelationOccurrence(occurrence),
                            SourceRequirement::CitingSource,
                        ));
                        let plan = RowPlan::new(
                            domain.scope(),
                            RowOperator::Project(Projection {
                                values: Box::new([GROUP]),
                                premise: Box::new([]),
                                evidence: EvidenceProjection::All,
                            }),
                            vec![scan(domain.scope(), occurrence, false)],
                        )
                        .unwrap();
                        (plan, declaration)
                    })
                    .collect(),
            )
            .unwrap(),
        )
    }

    fn coverage_page(
        intent: &Arc<RequiredIntent>,
        binding: PageBinding,
        deadline: &QueryDeadline,
        caps: PageCost,
        rows: Readings,
    ) -> FixtureCoverage {
        let domain = binding.domain();
        execute_coverage(
            (),
            CoverageLease::new(deadline.expires_at(), GRANT, 2),
            CoverageRequest::new(intent, binding, caps, deadline),
            CurrentCoverage {
                binding,
                revoked: false,
            },
            |_, intent, collector, budget| {
                let branches = intent
                    .alternatives()
                    .iter()
                    .enumerate()
                    .map(|(branch, plan)| {
                        RequiredBranch::new(
                            BranchId(branch as u32),
                            plan.contract().occurrences().into(),
                        )
                    })
                    .collect();
                execute_required_rows(
                    ReadDeclaration::new(domain, branches),
                    budget,
                    |_| Ok(rows),
                    |branch, budget| {
                        let plan = PhysicalPlan::lower_rows(
                            &intent.alternatives()[branch.0 as usize],
                            None,
                            QueryBudget::new(GRANT),
                            budget.expires_at(),
                        )
                        .expect("fixture arms lower without an access catalog");
                        let PhysicalPlan::Rows(plan) = plan else {
                            unreachable!()
                        };
                        Ok(plan)
                    },
                    |branch, row, budget| projected_proof(branch, row, collector, budget),
                )
            },
            Some(ranked_context as FixtureRanker),
        )
    }

    fn coverage_rows(domain: ReadDomain, shared: bool, reverse: bool) -> Readings {
        let first = Entry::new(None, Some(4), 1, 2);
        let mut arm = vec![Entry::new(None, Some(4), 2, 6), first.clone(), first];
        if reverse {
            arm.reverse();
        }
        Readings {
            domain,
            rows: vec![
                arm,
                vec![Entry::new(
                    if shared { None } else { Some(2) },
                    Some(4),
                    if shared { 1 } else { 2 },
                    2,
                )],
                vec![],
            ],
            interrupt: None,
        }
    }

    #[test]
    fn proof_pages_cover_required_branches_before_ranked_context() {
        let domain = domain();
        let binding = PageBinding::new(domain, [7; 32], Some([3; 32]), 1);
        let intent = coverage_intent(domain, WitnessMultiplicity::Canonical);
        let time = deadline();
        for (caps, shared, reverse, paged, ranked) in [
            (PageCost::new(4, 1, 17), true, false, false, 2),
            (PageCost::new(3, 1, 15), true, true, false, 1),
            (PageCost::new(2, 1, 13), true, false, false, 0),
            (PageCost::new(4, 2, 22), false, true, false, 2),
            (PageCost::new(2, 1, 12), false, false, true, 1),
            (PageCost::new(1, 1, 10), true, true, true, 0),
        ] {
            let page = coverage_page(
                &intent,
                binding,
                &time,
                caps,
                coverage_rows(domain, shared, reverse),
            );
            let final_page = if paged {
                let CoverageOutcome::Pending { page, next } = page else {
                    panic!("mandatory delivery should be pending")
                };
                assert_eq!(page.pending().bundles(), 1);
                assert_eq!(page.pending().incidences(), 1);
                assert_eq!(page.ranked_delivery(), RankedDelivery::Deferred);
                assert_eq!(next.position().key().branch(), BranchId(0));
                assert_eq!(
                    page.required()
                        .map(|proof| *proof.payload())
                        .collect::<Vec<_>>(),
                    [2]
                );
                next.resume(
                    CoverageRequest::new(&intent, binding, caps, &time),
                    CurrentCoverage {
                        binding,
                        revoked: false,
                    },
                )
            } else {
                page
            };
            let CoverageOutcome::Final(page) = final_page else {
                panic!("expected final mandatory delivery")
            };
            assert_eq!(page.pending().bundles(), 0);
            assert_eq!(page.total().bundles(), 2);
            assert_eq!(page.total().incidences(), 2);
            assert_eq!(page.sources().count(), if shared || paged { 1 } else { 2 });
            assert_eq!(
                page.branch(BranchId(2)),
                Some(ObligationState::ExhaustedEmpty)
            );
            assert_eq!(
                page.branch(BranchId(0)),
                Some(ObligationState::Witnessed {
                    emitted: 1,
                    pending: 0,
                    unmet: 0
                })
            );
            assert_eq!(page.ranked().copied().collect::<Vec<_>>(), [8, 9][..ranked]);
            assert_eq!(
                page.ranked_delivery(),
                RankedDelivery::Delivered {
                    population: RankedPopulation::Windowed,
                    omitted: OmissionCount::Exact(2 - ranked),
                }
            );
        }

        let caps = PageCost::new(4, 2, 9);
        let page = coverage_page(
            &intent,
            binding,
            &time,
            caps,
            coverage_rows(domain, false, false),
        );
        let CoverageOutcome::Insufficient { page, reason } = page else {
            panic!("a short byte cap must stop")
        };
        assert_eq!(
            reason,
            CoverageInsufficiency::ProofTooWide {
                needed: PageCost::new(1, 1, 10)
            }
        );
        assert_eq!(page.pending().bundles(), 2);
        assert_eq!(page.required().count(), 0);

        let caps = PageCost::new(1, 2, 20);
        let page = coverage_page(
            &intent,
            binding,
            &time,
            caps,
            coverage_rows(domain, true, false),
        );
        let CoverageOutcome::Pending { next, .. } = page else {
            panic!("expected continuation")
        };
        assert!(matches!(
            next.resume(
                CoverageRequest::new(&intent, binding, caps, &time),
                CurrentCoverage {
                    binding,
                    revoked: true
                }
            ),
            CoverageOutcome::Incomplete(CoverageError::Access(PageIncomplete::AccessRevoked)),
        ));

        let mut interrupted = coverage_rows(domain, true, false);
        interrupted.interrupt = Some(RelationOccurrence(0));
        let page = coverage_page(&intent, binding, &time, caps, interrupted);
        let CoverageOutcome::Incomplete(CoverageError::RequiredRead {
            outcome,
            omitted: OmissionCount::Unknown,
        }) = page
        else {
            panic!("an interrupted arm cannot finalize coverage")
        };
        assert_eq!(outcome.outstanding().unwrap().1.len(), 3);

        let intent = coverage_intent(
            domain,
            WitnessMultiplicity::Corroborating(NonZeroUsize::new(2).unwrap()),
        );
        let caps = PageCost::new(4, 4, 40);
        let page = coverage_page(
            &intent,
            binding,
            &time,
            caps,
            coverage_rows(domain, false, true),
        );
        let CoverageOutcome::Insufficient {
            page,
            reason: CoverageInsufficiency::UnmetWitnessRequirement,
        } = page
        else {
            panic!("one distinct witness cannot discharge corroboration")
        };
        assert_eq!(page.total().bundles(), 3);
        assert_eq!(page.unmet(), 1);
        assert_eq!(
            page.branch(BranchId(1)),
            Some(ObligationState::Witnessed {
                emitted: 1,
                pending: 0,
                unmet: 1
            })
        );
        assert_eq!(page.ranked_delivery(), RankedDelivery::Deferred);

        let quota = WitnessMultiplicity::Corroborating(NonZeroUsize::new(5).unwrap());
        let intent = coverage_intent(domain, quota);
        let caps = PageCost::new(10, 10, 80);
        for records in [
            vec![19, 24, 14, 17, 11, 16, 15, 13, 12, 14],
            vec![14, 12, 13, 15, 16, 11, 17, 14, 24, 19],
        ] {
            let rows = Readings {
                domain,
                rows: vec![
                    records
                        .into_iter()
                        .map(|record| Entry::new(Some(1), None, u64::from(record), record))
                        .collect(),
                    vec![],
                    vec![],
                ],
                interrupt: None,
            };
            let CoverageOutcome::Final(page) = coverage_page(&intent, binding, &time, caps, rows)
            else {
                panic!("bounded corroboration must use the distinct canonical prefix")
            };
            assert_eq!(
                page.required()
                    .map(|proof| *proof.payload())
                    .collect::<Vec<_>>(),
                [11, 12, 13, 14, 15]
            );
        }
    }

    fn start(
        query: &Arc<RowPlan>,
        domain: ReadDomain,
        binding: PageBinding,
        size: u8,
        page: usize,
        reverse: bool,
        expires: Instant,
    ) -> PageOutcome<()> {
        let request = deadline();
        let request = PageRequest::new(query, binding, NonZeroUsize::new(page).unwrap(), &request);
        execute_read_page(
            (),
            expires,
            request,
            GRANT,
            Readings {
                domain,
                rows: candidates(size, reverse),
                interrupt: None,
            },
            |_, _| Ok(binding),
        )
    }

    #[test]
    fn concatenated_pages_equal_the_one_shot_stable_projection() {
        let domain = domain();
        let binding = PageBinding::new(domain, [7; 32], Some([3; 32]), 1);
        let query = Arc::new(set_plan(
            domain,
            2,
            vec![GROUP],
            SetProjection::List,
            vec![sort(GROUP)],
        ));
        let expires = deadline().expires_at();
        for size in [0, 1, 3, 7, 17, 31] {
            let expected = exact(
                &query,
                Readings {
                    domain,
                    rows: candidates(size, false),
                    interrupt: None,
                },
            );
            for limit in [1, 2, 5, 64] {
                let request_deadline = deadline();
                let mut page = start(&query, domain, binding, size, limit, true, expires);
                let mut projected = Vec::new();
                loop {
                    let (rows, next) = match page {
                        PageOutcome::Pending { page, next } => (page, Some(next)),
                        PageOutcome::Final(page) => (page, None),
                        _ => panic!("stable retained projection should publish"),
                    };
                    projected.extend(scalar_rows(rows.rows(), MEMBER));
                    let Some(next) = next else { break };
                    assert_eq!(rows.rows().len(), limit);
                    page = next.resume(
                        PageRequest::new(
                            &query,
                            binding,
                            NonZeroUsize::new(limit).unwrap(),
                            &request_deadline,
                        ),
                        |_, _| Ok(binding),
                    );
                }
                assert_eq!(projected, scalar_rows(expected.rows(), MEMBER));
            }
        }
    }

    #[test]
    fn proof_display_limits_do_not_shift_a_page_boundary() {
        let domain = domain();
        let binding = PageBinding::new(domain, [7; 32], Some([3; 32]), 1);
        let query = Arc::new(set_plan(
            domain,
            2,
            vec![GROUP],
            SetProjection::List,
            vec![sort(GROUP)],
        ));
        let expires = deadline().expires_at();
        let resume_deadline = deadline();
        let page_request =
            |query, binding| PageRequest::new(query, binding, NonZeroUsize::MIN, &resume_deadline);
        for size in [0, 1, 3, 7, 17, 31] {
            let PageOutcome::Pending { page, next } =
                start(&query, domain, binding, size, 1, false, expires)
            else {
                panic!("first page has a continuation")
            };
            let mut quotes = WorkBudget::new(0, 0, 4_096, deadline()).unwrap();
            assert!(page.rows()[0].visit_witnesses(&mut quotes, |_| panic!("no display work")));
            let (PageOutcome::Pending { page: second, .. } | PageOutcome::Final(second)) =
                next.resume(page_request(&query, binding), |_, _| Ok(binding))
            else {
                panic!("display pressure does not alter read progress")
            };
            let exact = exact(
                &query,
                Readings {
                    domain,
                    rows: candidates(size, true),
                    interrupt: None,
                },
            );
            assert_eq!(
                scalar_rows(second.rows(), MEMBER),
                scalar_rows(exact.rows().iter().skip(1).take(1), MEMBER)
            );
        }
        let altered = Arc::new(set_plan(
            domain,
            2,
            vec![GROUP],
            SetProjection::List,
            vec![sort(MEMBER)],
        ));
        let other_pin = ReadDomain::new(
            domain.scope(),
            ReadPinIdentity::new(2),
            domain.record(),
            domain.valid_at(),
        );
        let changed = [
            (&altered, binding),
            (
                &query,
                PageBinding::new(other_pin, [7; 32], Some([3; 32]), 1),
            ),
            (&query, PageBinding::new(domain, [7; 32], Some([3; 32]), 2)),
            (&query, PageBinding::new(domain, [7; 32], Some([4; 32]), 1)),
        ];
        for (requested, changed_binding) in changed {
            let PageOutcome::Pending { next, .. } =
                start(&query, domain, binding, 7, 1, false, expires)
            else {
                panic!("pending")
            };
            assert!(matches!(
                next.resume(page_request(requested, changed_binding), |_, _| Ok(
                    changed_binding
                )),
                PageOutcome::Incomplete(PageIncomplete::BindingChanged)
            ));
        }
        assert!(matches!(
            start(&query, domain, binding, 7, 1, false, Instant::now()),
            PageOutcome::Incomplete(PageIncomplete::Expired)
        ));
        let PageOutcome::Pending { next, .. } =
            start(&query, domain, binding, 7, 1, false, expires)
        else {
            panic!("pending")
        };
        let checked = Cell::new(false);
        let result = next.resume(page_request(&query, binding), |_, phase| match phase {
            PageAccessPhase::Resume => {
                checked.set(true);
                Ok(binding)
            }
            PageAccessPhase::Publish(rows) => {
                assert!(checked.get());
                assert_eq!(rows.len(), 1);
                Err(PageAccessError::Aborted)
            }
        });
        assert!(matches!(
            result,
            PageOutcome::Incomplete(PageIncomplete::TransactionAborted)
        ));
        let tiny = OperatorBudget::new(GRANT.rows(), GRANT.candidates(), 1, GRANT.fanout());
        assert!(matches!(
            execute_read_page(
                (),
                expires,
                page_request(&query, binding),
                tiny,
                Readings {
                    domain,
                    rows: candidates(7, false),
                    interrupt: None
                },
                |_, _| Ok(binding)
            ),
            PageOutcome::Incomplete(PageIncomplete::Stopped(QueryStop::Frontier))
        ));
    }
}

fn relation_span_of(breadth: usize) -> SetSpan {
    SetSpan::new(vec![SetReading::Relation(
        RelationSenses::new(&[PredicateId::from(OWN)]).unwrap(),
    )])
    .unwrap()
    .with_breadth(breadth)
}

/// A relaxed read gives up the broadest relation spans first: a span whose
/// words name many relations ("is", "have") never displaces one whose words
/// name few, while spans of equal breadth and class spans stay free to drop.
#[test]
fn a_relaxed_read_never_keeps_a_broad_relation_span_over_a_narrow_one() {
    let broad_then_narrow = [relation_span_of(40), relation_span_of(2)];
    assert!(keeps_narrower(&broad_then_narrow, &[0, 1]));
    assert!(keeps_narrower(&broad_then_narrow, &[1]));
    assert!(!keeps_narrower(&broad_then_narrow, &[0]));

    let equal = [relation_span_of(3), relation_span_of(3)];
    assert!(keeps_narrower(&equal, &[0]));
    assert!(keeps_narrower(&equal, &[1]));

    let class = SetSpan::new(vec![SetReading::Class(EntityTypeId::from(APP))]).unwrap();
    let with_class = [relation_span_of(9), class, relation_span_of(1)];
    assert!(keeps_narrower(&with_class, &[1, 2]));
    assert!(keeps_narrower(&with_class, &[2]));
    assert!(!keeps_narrower(&with_class, &[0, 1]));
}

fn listed_member(
    predicate: u32,
    role: super::MemberRole,
    value: EntityId,
    memory: u128,
) -> brain_metadata::sets::ListedMember {
    let statement = StatementId::from_bytes(memory.to_be_bytes());
    brain_metadata::sets::ListedMember {
        statement,
        claims: vec![statement],
        predicate: PredicateId::from(predicate),
        value: StatementObject::Entity(value),
        role,
        kind: StatementKind::Fact,
        modality: brain_core::ClaimModality::Actual,
        currency: super::MemberCurrency::Current,
        event_at_unix_nanos: None,
        occurrences: vec![super::Occurrence {
            memory: MemoryId::from_raw(memory),
            at_unix_nanos: Some(NOW + DAY * memory as u64),
            citations: 1,
        }],
        shared: false,
    }
}

#[test]
fn a_member_listing_is_a_set_of_its_holder_under_the_relations_its_members_hold() {
    use super::{membership_set, MemberListing, MemberRole};

    // Operations: the team owns two services and one build box deploys it.
    let listing = MemberListing::new(
        ATLAS,
        vec![
            listed_member(OWN, MemberRole::Object, BILLING, 1),
            listed_member(OWN, MemberRole::Object, LEDGER, 2),
            listed_member(DEPLOY, MemberRole::Subject, BUILD_BOX, 3),
        ],
        5,
        false,
    );
    let set = membership_set(listing).expect("three members make a set");

    assert_eq!(set.holder(), ATLAS);
    assert_eq!(set.spans().len(), 1);
    assert_eq!(
        set.spans()[0].readings(),
        &[
            SetReading::Relation(RelationSenses::new(&[PredicateId::from(OWN)]).unwrap()),
            SetReading::RelationOf(RelationSenses::new(&[PredicateId::from(DEPLOY)]).unwrap()),
        ]
    );
    assert_eq!(set.members().len(), 3);
    assert_eq!(
        set.total(),
        5,
        "a listing past its bound keeps the count found"
    );
    assert!(!set.stopped());
    assert!(set.relaxed().is_empty());
    assert_eq!(set.occurrence_counts(), &[None]);
    assert_eq!(set.candidate_window(), None);

    // Clinical: a patient's two prescriptions, read where the patient is
    // the subject only.
    const PATIENT: EntityId = EntityId::from_bytes([9; 16]);
    const PRESCRIBED: u32 = 70;
    let clinical = MemberListing::new(
        PATIENT,
        vec![
            listed_member(PRESCRIBED, MemberRole::Object, BILLING, 4),
            listed_member(PRESCRIBED, MemberRole::Object, LEDGER, 5),
        ],
        0,
        false,
    );
    let set = membership_set(clinical).expect("two members make a set");
    assert_eq!(
        set.total(),
        2,
        "the count is never below the listed members"
    );
    assert_eq!(
        set.spans()[0].readings(),
        &[SetReading::Relation(
            RelationSenses::new(&[PredicateId::from(PRESCRIBED)]).unwrap()
        )]
    );
}

#[test]
fn a_listing_below_the_set_shape_is_no_set_and_a_truncated_one_is_stopped() {
    use super::{membership_set, MemberListing, MemberRole};

    let single = MemberListing::new(
        ORION,
        vec![listed_member(PATCH, MemberRole::Object, LEDGER, 6)],
        1,
        false,
    );
    assert!(membership_set(single).is_none());
    assert!(membership_set(MemberListing::new(ORION, Vec::new(), 0, false)).is_none());

    let truncated = MemberListing::new(
        ORION,
        vec![
            listed_member(PATCH, MemberRole::Object, LEDGER, 7),
            listed_member(PATCH, MemberRole::Object, BILLING, 8),
        ],
        2,
        true,
    );
    assert!(membership_set(truncated).expect("two members").stopped());
}

#[test]
fn absorbed_sets_follow_the_planned_sets_and_keep_the_first_quote() {
    use super::{membership_set, MemberListing, MemberRole};

    let set = |holder, memory| {
        membership_set(MemberListing::new(
            holder,
            vec![
                listed_member(OWN, MemberRole::Object, BILLING, memory),
                listed_member(OWN, MemberRole::Object, LEDGER, memory + 1),
            ],
            2,
            false,
        ))
        .expect("two members")
    };
    let shared = MemoryId::from_raw(1);
    let mut planned = RecallSets {
        sets: vec![set(ATLAS, 1)],
        quotes: HashMap::from([(shared, quote_of("planned quote", None))]),
    };
    let members = RecallSets {
        sets: vec![set(ORION, 10)],
        quotes: HashMap::from([
            (shared, quote_of("member quote", None)),
            (MemoryId::from_raw(10), quote_of("orion quote", None)),
        ]),
    };

    planned.absorb(members);

    let holders: Vec<EntityId> = planned.sets().iter().map(|set| set.holder()).collect();
    assert_eq!(holders, vec![ATLAS, ORION]);
    assert_eq!(
        planned.quote(shared),
        Some(&quote_of("planned quote", None))
    );
    assert_eq!(
        planned.quote(MemoryId::from_raw(10)),
        Some(&quote_of("orion quote", None))
    );

    let mut empty = RecallSets::default();
    empty.absorb(RecallSets::default());
    assert!(empty.is_empty());
}
