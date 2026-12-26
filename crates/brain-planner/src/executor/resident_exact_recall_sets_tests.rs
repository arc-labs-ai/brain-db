use std::collections::HashMap;
use std::time::{Duration, Instant};

use brain_core::{
    EntityId, EntityTypeId, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId, Polarity,
    PredicateId, SessionId, SourceGroup, SpaceId, Statement, StatementId, StatementKind,
    StatementObject, StatementValue, SubjectRef, TrustTier, WriterChannel,
};
use brain_metadata::sets::{SetReading, SetsReadError};
use brain_metadata::tables::entity_class::ClassTagWriter;
use brain_metadata::tables::entity_mention::{
    InventoryBudget, InventoryLookupError, InventoryMatch,
};
use brain_metadata::{MetadataDb, RecordStamp, RowScope};
use brain_protocol::ops::memory::MAX_OCCURRENCE_QUOTE_BYTES;
use brain_storage::{NamespaceUuid, SpaceIdentity};
use uuid::Uuid;

use super::{
    quote_of, read_sets, OccurrenceSources, RecallSets, RecallSetsError, SetClaim, SetScope,
};
use crate::executor::QueryDeadline;
use crate::plan::recall::{AggregateOperator, AnswerTypeCandidate, RecallSlotInput, SlotInventory};
use crate::query::{BoundQuery, QueryScope, RowPredicateSummary};
use crate::query::{PullError, QueryFault, WorkBudget};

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
}

impl Sources {
    fn with(texts: &[(u64, Option<&str>)]) -> Self {
        Self {
            texts: texts
                .iter()
                .map(|(slot, text)| (memory(*slot), text.map(str::to_owned)))
                .collect(),
            opened: 0,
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
