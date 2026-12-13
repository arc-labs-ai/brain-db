use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use brain_core::{
    ExtractorId, Memory, MemoryId, MemoryKind, Salience, SessionId, SpaceId, SubjectId,
};
use brain_extractors::framework::extractor::{ExtractionContext, ExtractionStatus, Extractor};
use brain_extractors::{ExtractedItem, ExtractionResult, ExtractorRegistry, LlmExtractor};
use brain_llm::client::{model_id_hash, LlmFuture};
use brain_llm::{FixedResolver, LlmClient, LlmRequest, LlmResponse};
use brain_metadata::{CandidateRefusal, DerivedGraph, DerivedNode, SourceSpan, TimePrecision};
use brain_protocol::schema::ExtractorTarget;
use brain_workers::workers::{plan_space_graph, SpaceDerivationInput, SpaceVocabulary};

#[path = "../../brain-server/tests/support_304/payload.rs"]
mod payload;
use payload::{extraction, QUESTION, TURN};

struct Script {
    reply: String,
    calls: AtomicUsize,
}

impl LlmClient for Script {
    fn complete<'a>(&'a self, request: LlmRequest) -> LlmFuture<'a> {
        assert!(request
            .messages
            .iter()
            .any(|message| message.content.contains(TURN)));
        self.calls.fetch_add(1, Ordering::Relaxed);
        Box::pin(async {
            Ok(LlmResponse {
                truncated: false,
                content: self.reply.clone(),
                tokens_in: 137,
                tokens_out: 89,
                cache_creation_input_tokens: 0,
                cache_read_input_tokens: 0,
                cost_micro_usd: 0,
                model_version: self.model().into(),
            })
        })
    }

    fn model(&self) -> &str {
        "fixture-chat"
    }

    fn model_id_hash(&self) -> u64 {
        model_id_hash(self.model())
    }
}

fn derive(malformed: bool, organized: bool) -> ExtractionResult {
    let scripted = Arc::new(Script {
        reply: extraction(malformed, organized).to_string(),
        calls: AtomicUsize::new(0),
    });
    let extractor = LlmExtractor::build(
        ExtractorId::from(3),
        "brain:llm_predicate".into(),
        ExtractorTarget::EntityOrStatement,
        Arc::new(FixedResolver::new(scripted.clone())),
        scripted.model().into(),
        None,
        "Extract the turn".into(),
        None,
        None,
        0.7,
        Duration::from_secs(60),
        None,
    );
    let registry = ExtractorRegistry::new();
    let context = ExtractionContext {
        memory_namespaces: None,
        declared_entity_types: None,
        candidate_predicates: None,
        declared_kinds: None,
        entity_type_labels: None,
        llm_cache: None,
        schema_version: 1,
        now_unix_nanos: 100,
        registry: &registry,
        prior_tier_items: None,
        extractor_context: None,
    };
    let memory = Memory {
        speaker: None,
        id: MemoryId::pack(0, 1, 0),
        space: SpaceId::derive_from_string("test", "derived"),
        session_id: SessionId(0),
        kind: MemoryKind::Episodic,
        salience: Salience::default(),
        text: Some(TURN.into()),
        created_at_unix_ms: 0,
        last_accessed_at_unix_ms: 0,
        occurred_at_unix_nanos: None,
    };
    let result = futures_lite::future::block_on(extractor.run(&context, &memory));
    assert_eq!(
        result.status,
        ExtractionStatus::Success,
        "{}",
        result.status_reason
    );
    assert_eq!(scripted.calls.load(Ordering::Relaxed), 1);
    result
}

fn plan(result: &ExtractionResult) -> DerivedGraph {
    let input = SpaceDerivationInput::new(
        MemoryId::pack(0, 1, 0),
        TURN.into(),
        "test".into(),
        SessionId(0),
        MemoryKind::Episodic,
        Some(SubjectId::from_bytes([0x34; 16])),
        0,
        None,
    );
    let vocabulary = SpaceVocabulary::default();
    let planned = plan_space_graph(&input, &result.items, &vocabulary).unwrap();
    assert_eq!(planned.dropped(), 0);
    planned.into_graph()
}

#[test]
fn roles_and_entity_identity() {
    let result = derive(false, true);
    let (statement, roles) = result
        .items
        .iter()
        .find_map(|item| match item {
            ExtractedItem::RoleClaim(claim) => Some((&claim.0, claim.1)),
            _ => None,
        })
        .expect("accepted grounded claim");
    assert_eq!(statement.subject_text.as_deref(), Some("Alice"));
    assert_eq!(roles.actor().text(TURN), Some("Alice"));
    assert_eq!(roles.predicate().text(TURN), Some("catalogued"));
    assert_eq!(roles.object().text(TURN), Some("cobalt"));
    assert_eq!(
        roles.place().and_then(|span| span.text(TURN)),
        Some("Paris")
    );
    assert_eq!(
        roles.reporter().and_then(|span| span.text(TURN)),
        Some("Zoë")
    );
    let (time, precision) = roles.time().expect("time role");
    assert_eq!(time.text(TURN), Some("2024"));
    assert_eq!(precision, TimePrecision::Year);
    let graph = plan(&result);
    let claim = graph
        .statements()
        .iter()
        .find(|statement| statement.roles().is_some())
        .expect("planned role claim");
    let DerivedNode::Derived(actor) = claim.subject() else {
        panic!("named actor must become an entity");
    };
    assert_eq!(graph.entities()[usize::from(actor)].spelling(), "Alice");
    assert_eq!(claim.roles(), Some(roles));
    let mut types: Vec<_> = graph
        .entities()
        .iter()
        .filter(|entity| entity.spelling() == "family")
        .map(|entity| entity.entity_type().as_str())
        .collect();
    types.sort_unstable();
    assert_eq!(types, ["brain:Concept", "brain:Organization"]);
}

#[test]
fn question_and_relationship_evidence() {
    let baseline = derive(false, false);
    let organized = derive(false, true);
    let baseline_graph = plan(&baseline);
    let organized_graph = plan(&organized);
    assert_eq!(
        organized_graph.statements().len(),
        baseline_graph.statements().len() + 1
    );
    assert_eq!(organized_graph.relations().len(), 1);
    assert!(baseline_graph.relations().is_empty());
    assert!(organized.items.len() > baseline.items.len());
    assert!(organized.items.iter().any(|item| matches!(
        item,
        ExtractedItem::AnsweredQuestion { text, answer, .. }
            if text == QUESTION && answer.text(TURN) == Some("catalogued cobalt")
    )));
    assert!(organized.items.iter().any(|item| matches!(
        item,
        ExtractedItem::RelationMention(edge) if edge.subject_text == "Alice" && edge.object_text == "family"
    )));
}

#[test]
fn malformed_candidate_keeps_turn() {
    let result = derive(true, true);
    assert_eq!(
        SourceSpan::locate(TURN, "Bob"),
        Err(CandidateRefusal::QuoteAbsent)
    );
    assert!(!result
        .items
        .iter()
        .any(|item| matches!(item, ExtractedItem::RoleClaim(_))));
    assert!(result
        .items
        .iter()
        .any(|item| matches!(item, ExtractedItem::AnsweredQuestion { .. })));
}
