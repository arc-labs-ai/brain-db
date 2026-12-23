use std::collections::HashMap;
use std::time::{Duration, Instant};

use brain_core::{
    EntityId, EntityTypeId, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId, Polarity,
    PredicateId, SessionId, SourceGroup, SpaceId, Statement, StatementId, StatementKind,
    StatementObject, StatementValue, SubjectRef, TrustTier, WriterChannel,
};
use brain_metadata::facet::{
    FacetBudget, FacetKey, MemoryOccurredTimes, OccurredTimeError, Truncation,
};
use brain_metadata::tables::entity_class::{
    tag_entity_class, CLASSES_BY_ENTITY_TABLE, ENTITIES_BY_CLASS_TABLE,
};
use brain_metadata::tables::entity_mention::{
    InventoryBudget, InventoryLookupError, InventoryMatch,
};
use brain_metadata::{MetadataDb, RowScope};
use brain_protocol::ops::memory::MAX_OCCURRENCE_QUOTE_BYTES;
use brain_storage::{NamespaceUuid, SpaceIdentity};
use uuid::Uuid;

use super::{
    quote_of, read_facets, FacetScope, OccurrenceSources, RecallFacets, RecallFacetsError,
};
use crate::plan::recall::{AggregateOperator, AnswerTypeCandidate, RecallSlotInput, SlotInventory};
use crate::query::{BoundQuery, QueryScope, RowPredicateSummary};

const NOW: u64 = 1_700_000_000_000_000_000;
const DAY: u64 = 86_400 * 1_000_000_000;
const NATE: EntityId = EntityId::from_bytes([2; 16]);
const JOANNA: EntityId = EntityId::from_bytes([3; 16]);
const CHESS_OPEN: EntityId = EntityId::from_bytes([5; 16]);
const SPRING_CUP: EntityId = EntityId::from_bytes([6; 16]);
const MAX_DOG: EntityId = EntityId::from_bytes([7; 16]);
const WIN: u32 = 11;
const ENTER: u32 = 12;
const FEED: u32 = 13;
const TOURNAMENT: u32 = 40;

/// Two people, the relation stems "won" and "entered", and the class
/// "tournament".
struct Inventory;

impl SlotInventory for Inventory {
    fn subjects(
        &self,
        span: &str,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<EntityId>, InventoryLookupError> {
        budget.probe()?;
        Ok(match span {
            "nate" => InventoryMatch::Unique(NATE),
            "joanna" => InventoryMatch::Unique(JOANNA),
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
            "won" => InventoryMatch::Unique(PredicateId::from(WIN)),
            "entered" => InventoryMatch::Unique(PredicateId::from(ENTER)),
            _ => InventoryMatch::Unknown,
        })
    }

    fn relation_links(
        &self,
        senses: &[PredicateId],
        _entity: EntityId,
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
            "tournament" => InventoryMatch::Unique(AnswerTypeCandidate::EntityType(
                EntityTypeId::from(TOURNAMENT),
            )),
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
    let slots = RecallSlotInput::new(query_scope(), &Inventory, cue)
        .resolve(&bound)
        .expect("binding reads no storage");
    AggregateOperator::plan(&slots).expect("the cue binds a holder and a key")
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
    let db = MetadataDb::open(dir.path().join("facets.redb")).expect("open metadata");
    let wtxn = db.statement_write_txn().expect("statement txn");
    for statement in statements {
        brain_metadata::statement::write_statement_rows(
            &wtxn,
            scope(),
            SessionId::DEFAULT,
            statement,
        )
        .expect("write statement");
    }
    wtxn.commit().expect("commit statements");
    let wtxn = db.write_txn().expect("write txn");
    {
        let mut by_class = wtxn
            .open_table(ENTITIES_BY_CLASS_TABLE)
            .expect("class table");
        let mut by_entity = wtxn
            .open_table(CLASSES_BY_ENTITY_TABLE)
            .expect("entity table");
        for (entity, class) in tags {
            tag_entity_class(
                &mut by_class,
                &mut by_entity,
                scope(),
                *entity,
                EntityTypeId::from(*class),
            )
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

impl MemoryOccurredTimes for Sources {
    fn occurred_at(&mut self, _: MemoryId) -> Result<Option<u64>, OccurredTimeError> {
        Ok(None)
    }
}

impl OccurrenceSources for Sources {
    fn admitted_text(&mut self, memory: MemoryId) -> Result<Option<String>, RecallFacetsError> {
        self.opened += 1;
        Ok(self.texts.get(&memory).cloned().flatten())
    }
}

fn read(
    store: &Store,
    cue: &str,
    budget: FacetBudget,
    deadline: Option<Instant>,
    sources: &mut Sources,
) -> RecallFacets {
    let rtxn = store.db.read_txn().expect("read txn");
    read_facets(
        FacetScope {
            rtxn: &rtxn,
            scope: scope(),
            now_unix_nanos: NOW,
        },
        &aggregate(cue),
        (budget, deadline),
        sources,
    )
    .expect("facets read")
}

fn values(facets: &RecallFacets, holder: EntityId) -> Vec<StatementObject> {
    let mut values: Vec<StatementObject> = facets
        .facets()
        .iter()
        .filter(|facet| facet.holder() == holder)
        .flat_map(|facet| facet.members().iter().map(|member| member.value.clone()))
        .collect();
    values.sort_by_key(|value| format!("{value:?}"));
    values
}

/// Nate won the Chess Open twice and the Regional Cup twice; Joanna won the
/// Spelling Bee once.
fn wins() -> Vec<Statement> {
    vec![
        claim(NATE, WIN, text("Chess Open"), &[(1, 1), (2, 3)]),
        claim(NATE, WIN, text("Regional Cup"), &[(3, 5), (5, 6)]),
        claim(JOANNA, WIN, text("Spelling Bee"), &[(4, 2)]),
    ]
}

fn win_texts() -> Sources {
    Sources::with(&[
        (1, Some("I won the Chess Open today!")),
        (
            2,
            Some(
                "Long story, and I will spare you most of it, but the bus broke down twice, the \
                 venue moved across town, the café ran out of coffee, and still — the Chess Open \
                 is mine again.",
            ),
        ),
        (3, Some("Took the Regional Cup.")),
        (4, Some("Joanna: I won the Spelling Bee!")),
        (5, Some("Regional Cup again, can you believe it")),
    ])
}

#[test]
fn a_bound_holder_and_key_return_only_the_holders_members_with_quoted_occurrences() {
    let store = store(&wins(), &[]);
    let mut sources = win_texts();
    let facets = read(
        &store,
        "Which tournaments has Nate won?",
        FacetBudget::for_request(None),
        None,
        &mut sources,
    );

    assert_eq!(
        facets.facets().len(),
        1,
        "the untagged class facet is empty"
    );
    let facet = &facets.facets()[0];
    assert_eq!(facet.holder(), NATE);
    assert!(matches!(facet.key(), FacetKey::Relation(_)));
    assert_eq!(facet.total(), 2);
    assert!(!facet.truncated());
    assert_eq!(
        values(&facets, NATE),
        [text("Chess Open"), text("Regional Cup")],
        "Joanna's win is never Nate's member"
    );
    for member in facet.members() {
        assert_eq!(member.occurrences.len(), 2);
        assert_eq!(member.occurrence_total, 2);
        for occurrence in &member.occurrences {
            let quote = facets
                .quote(occurrence.memory)
                .expect("a listed occurrence is quoted");
            assert!(quote.as_str().len() <= MAX_OCCURRENCE_QUOTE_BYTES);
        }
    }
    let late = facets.quote(memory(2)).expect("quoted").as_str();
    assert!(late.contains("Chess Open"), "{late}");
    assert!(
        facets.quote(memory(4)).is_none(),
        "Joanna's memory is never opened"
    );
}

#[test]
fn a_claim_told_once_is_not_a_facet() {
    let store = store(&wins(), &[]);
    let mut sources = win_texts();
    let facets = read(
        &store,
        "Which tournaments has Joanna won?",
        FacetBudget::for_request(None),
        None,
        &mut sources,
    );
    assert!(facets.is_empty());
}

#[test]
fn occurrences_the_reader_is_refused_are_never_listed_counted_or_quoted() {
    let store = store(&wins(), &[]);
    let mut sources = Sources::with(&[
        (1, Some("I won the Chess Open today!")),
        (2, Some("The Chess Open is mine again.")),
        (3, None),
        (5, None),
    ]);
    let facets = read(
        &store,
        "Which tournaments has Nate won?",
        FacetBudget::for_request(None),
        None,
        &mut sources,
    );
    assert_eq!(values(&facets, NATE), [text("Chess Open")]);
    let facet = &facets.facets()[0];
    assert_eq!(
        facet.total(),
        1,
        "a member the reader is refused is not counted"
    );
    assert!(!facet.truncated());
    assert!(facets.quote(memory(3)).is_none());
    assert!(facets.quote(memory(5)).is_none());
}

#[test]
fn a_passed_deadline_returns_no_facets_and_opens_no_memory() {
    let store = store(&wins(), &[]);
    let mut sources = win_texts();
    let passed = Instant::now();
    let facets = read(
        &store,
        "Which tournaments has Nate won?",
        FacetBudget::for_request(Some(passed)),
        Some(passed),
        &mut sources,
    );
    assert!(facets.is_empty());
    assert_eq!(sources.opened, 0);
}

#[test]
fn a_spent_row_budget_stops_the_read_and_marks_its_facet_truncated() {
    let store = store(&wins(), &[]);
    let mut sources = win_texts();
    // One cell row, one statement row and one row per citing memory's time
    // for the first member, then one more cell row: the second member's
    // statement is never loaded.
    let facets = read(
        &store,
        "Which tournaments has Nate won?",
        FacetBudget::new(5, 64, None),
        None,
        &mut sources,
    );
    assert_eq!(facets.facets().len(), 1);
    let facet = &facets.facets()[0];
    assert_eq!(facet.members().len(), 1);
    assert_eq!(facet.truncation(), Some(Truncation::Budget));
}

#[test]
fn two_holders_holding_one_value_mark_it_shared_and_keep_their_own_values_apart() {
    let store = store(
        &[
            claim(
                NATE,
                WIN,
                StatementObject::Entity(CHESS_OPEN),
                &[(1, 1), (2, 3)],
            ),
            claim(NATE, WIN, StatementObject::Entity(SPRING_CUP), &[(3, 5)]),
            claim(
                JOANNA,
                WIN,
                StatementObject::Entity(CHESS_OPEN),
                &[(4, 2), (5, 4)],
            ),
        ],
        &[],
    );
    let mut sources = Sources::with(&[
        (1, Some("Nate won the open")),
        (2, Some("Nate won it again")),
        (3, Some("Nate took the spring cup")),
        (4, Some("Joanna won the open")),
        (5, Some("Joanna won the open too")),
    ]);
    let facets = read(
        &store,
        "Which tournaments have Nate and Joanna won?",
        FacetBudget::for_request(None),
        None,
        &mut sources,
    );
    let shared = |holder: EntityId, value: EntityId| {
        facets
            .facets()
            .iter()
            .filter(|facet| facet.holder() == holder)
            .flat_map(|facet| facet.members())
            .find(|member| member.value.as_entity() == Some(value))
            .map(|member| member.shared)
    };
    assert_eq!(shared(NATE, CHESS_OPEN), Some(true));
    assert_eq!(shared(JOANNA, CHESS_OPEN), Some(true));
    assert_eq!(shared(NATE, SPRING_CUP), Some(false));
    assert_eq!(shared(JOANNA, SPRING_CUP), None);
}

#[test]
fn a_class_key_reads_the_holders_claims_about_entities_of_that_class() {
    let store = store(
        &[
            claim(NATE, ENTER, StatementObject::Entity(CHESS_OPEN), &[(1, 1)]),
            claim(NATE, WIN, StatementObject::Entity(SPRING_CUP), &[(2, 3)]),
            claim(
                NATE,
                FEED,
                StatementObject::Entity(MAX_DOG),
                &[(3, 4), (4, 5)],
            ),
            claim(
                JOANNA,
                ENTER,
                StatementObject::Entity(SPRING_CUP),
                &[(5, 2)],
            ),
        ],
        &[(CHESS_OPEN, TOURNAMENT), (SPRING_CUP, TOURNAMENT)],
    );
    let mut sources = Sources::with(&[
        (1, Some("Signed up for the open")),
        (2, Some("Won the spring cup")),
        (3, Some("Fed Max")),
        (4, Some("Fed Max again")),
        (5, Some("Joanna entered the spring cup")),
    ]);
    let facets = read(
        &store,
        "Which tournaments did Nate play?",
        FacetBudget::for_request(None),
        None,
        &mut sources,
    );
    assert_eq!(facets.facets().len(), 1);
    assert_eq!(
        facets.facets()[0].key(),
        &FacetKey::Class(EntityTypeId::from(TOURNAMENT))
    );
    assert_eq!(
        values(&facets, NATE),
        {
            let mut expected = vec![
                StatementObject::Entity(CHESS_OPEN),
                StatementObject::Entity(SPRING_CUP),
            ];
            expected.sort_by_key(|value| format!("{value:?}"));
            expected
        },
        "the dog is not a tournament and Joanna's entry is not Nate's"
    );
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
