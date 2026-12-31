//! A memory's composition fails when the provider will not serve the call or
//! serves a reply that cannot be read as a composition. A turn that states no
//! fact, a turn whose pro-form stays unplaced after its re-ask, and a reply
//! the model declines or leaves empty each settle the memory, with what was
//! opened, refused or declined on its receipt.

use std::future::pending;
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::nodes::assertion_derivation::{
    AssertionSchema, ComposeDisposition, ComposeFailure, ComposeLimits, ComposeRows,
    DetectionLabel, DetectionLabelGroup, DetectionLabelId, LabelGroupKind, PlacementFailure,
    SchemaGenerationId, SchemaViewLimits,
};
use brain_core::MemoryId;
use brain_llm::client::LlmFuture;
use brain_llm::{LlmClient, LlmError, LlmRequest, LlmResponse};
use futures_lite::future::block_on;
use parking_lot::Mutex;
use serde_json::{json, Value};

use super::LlmComposer;
use crate::framework::assertion_stages::{
    extract_assertions, ComposeStageLimits, ComposeWindowLimits, ComposeWindowsError, DetectInput,
    DetectLimits, ExtractionPlan, MemoryOrigin,
};

/// A provider answering each call with the next scripted reply, and with an
/// empty composition once the script is spent.
struct ScriptedProvider {
    replies: Mutex<Vec<Result<LlmResponse, LlmError>>>,
}

impl ScriptedProvider {
    fn new(replies: Vec<Result<LlmResponse, LlmError>>) -> Self {
        Self {
            replies: Mutex::new(replies),
        }
    }
}

impl LlmClient for ScriptedProvider {
    fn complete<'a>(&'a self, _request: LlmRequest) -> LlmFuture<'a> {
        let mut replies = self.replies.lock();
        let next = if replies.is_empty() {
            Ok(served(r#"{"assertions": []}"#))
        } else {
            replies.remove(0)
        };
        Box::pin(async move { next })
    }

    fn model(&self) -> &str {
        "scripted-model"
    }

    fn model_id_hash(&self) -> u64 {
        brain_llm::client::model_id_hash("scripted-model")
    }
}

struct Resolver(Arc<dyn LlmClient>);

impl brain_llm::LlmCredentialResolver for Resolver {
    fn client_for<'a>(
        &'a self,
        _namespace: &'a str,
        _model: Option<&'a str>,
    ) -> brain_llm::CredentialFuture<'a> {
        Box::pin(async { brain_llm::CredentialOutcome::Missing })
    }

    fn client_for_extraction<'a>(
        &'a self,
        _namespace: &'a str,
        _model: Option<&'a str>,
    ) -> brain_llm::CredentialFuture<'a> {
        Box::pin(async {
            brain_llm::CredentialOutcome::Ready(brain_llm::ResolvedCredential {
                client: self.0.clone(),
                scope: brain_llm::CredentialScope::HOUSE,
            })
        })
    }

    fn can_serve(&self, _: &str, _: Option<&str>) -> Option<bool> {
        Some(true)
    }
}

/// A reply the provider served and billed.
fn served(content: &str) -> LlmResponse {
    LlmResponse {
        truncated: false,
        content: content.into(),
        tokens_in: 40,
        tokens_out: 8,
        cache_creation_input_tokens: 0,
        cache_read_input_tokens: 0,
        cost_micro_usd: 96,
        model_version: "scripted-model".into(),
    }
}

fn schema() -> AssertionSchema {
    let label = |id, key: &str| DetectionLabel {
        id: DetectionLabelId(id),
        key: key.into(),
        prompt: format!("named {key}").into(),
        entity_type: None,
    };
    AssertionSchema::new(
        SchemaGenerationId::from_bytes([9; 32]),
        Box::new([DetectionLabelGroup {
            key: "referents".into(),
            kind: LabelGroupKind::Entity,
            labels: Box::new([
                label(0, "person"),
                label(1, "organization"),
                label(2, "thing"),
            ]),
        }]),
        Box::default(),
        SchemaViewLimits {
            max_entries: 8,
            max_text_bytes: 1024,
        },
    )
    .unwrap()
}

/// Composes `text` through the provider composer over `replies`, returning
/// the composition's receipt rows or its failure.
fn compose(
    text: &str,
    replies: Vec<Result<LlmResponse, LlmError>>,
) -> Result<ComposeRows, ComposeWindowsError> {
    let resolver = Resolver(Arc::new(ScriptedProvider::new(replies)));
    let composer = LlmComposer::new(&resolver, "settlement", None);
    let schema = schema();
    let (findings, composed) = block_on(extract_assertions(
        None,
        DetectInput {
            memory_id: MemoryId::NULL,
            text,
            schema: &schema,
            deadline: Instant::now() + Duration::from_secs(30),
            limits: DetectLimits {
                max_group_windows: 1,
                max_findings: 8,
            },
        },
        &composer,
        MemoryOrigin {
            source: None,
            ingested_at: brain_core::nodes::IngestedAt::from_commit_clock(0),
            known: brain_core::nodes::KnownProperties::none(),
            relations: brain_core::nodes::KnownRelations::none(),
            entities: brain_core::nodes::KnownEntities::none(),
            preceding: brain_core::nodes::PrecedingTurns::none(),
        },
        ExtractionPlan {
            compose: ComposeStageLimits {
                max_document_bytes: 8192,
                candidates: ComposeLimits {
                    max_candidates: 16,
                    max_roles: 32,
                },
            },
            windows: ComposeWindowLimits::for_prompt(4096, 1),
            timeout: Duration::from_secs(30),
        },
        |_| pending(),
    ))
    .unwrap();
    composed.map(|composed| {
        composed
            .value()
            .receipt_rows(findings.value())
            .expect("a settled composition has a receipt")
    })
}

fn decoded(rows: &ComposeRows) -> usize {
    rows.outcomes()
        .iter()
        .filter(|row| matches!(row.outcome, ComposeDisposition::Decoded))
        .count()
}

fn refused(rows: &ComposeRows) -> usize {
    rows.outcomes()
        .iter()
        .filter(|row| !matches!(row.outcome, ComposeDisposition::Decoded))
        .count()
}

/// Turns that ask, thank or greet and state nothing, one per domain.
const NO_FACT_TURNS: [&str; 3] = [
    // Conversation.
    "Thanks! That sounds cute. Can I see a picture?",
    // Ward round.
    "Could you send the latest scan over when you have a moment?",
    // Incident channel.
    "Any update on the rollback? Thanks for jumping on it.",
];

#[test]
fn a_turn_that_states_no_fact_settles_with_no_facts_in_each_domain() {
    for text in NO_FACT_TURNS {
        let rows = compose(text, vec![Ok(served(r#"{"assertions": []}"#))])
            .unwrap_or_else(|error| panic!("{text}: {error:?}"));
        assert_eq!(decoded(&rows), 0, "{text}");
        assert!(rows.window_failures().is_empty(), "{text}");
    }
}

#[test]
fn a_reply_the_model_declines_settles_the_turn_with_no_facts_and_the_window_recorded_declined() {
    let declined = || -> Vec<Result<LlmResponse, LlmError>> {
        vec![
            Err(LlmError::Refused {
                category: None,
                billed: Box::new(served("")),
            }),
            Err(LlmError::EmptyContent {
                reason: "empty completion".into(),
                billed: served(""),
            }),
        ]
    };
    for text in NO_FACT_TURNS {
        for reply in declined() {
            let shown = format!("{reply:?}");
            let rows = compose(text, vec![reply])
                .unwrap_or_else(|error| panic!("{text} / {shown}: {error:?}"));
            assert_eq!(decoded(&rows), 0, "{text} / {shown}");
            assert_eq!(
                rows.window_failures()
                    .iter()
                    .map(|row| (row.window, row.reason))
                    .collect::<Vec<_>>(),
                [(0, ComposeFailure::Declined)],
                "{text} / {shown}"
            );
        }
    }
}

fn fact(quote: &str, roles: Value) -> Value {
    json!({
        "id": null, "quote": quote,
        "predicate": {"base_form": "report", "definition": "state or describe", "symmetric": false},
        "roles": roles, "circumstances": [], "polarity": "positive",
        "modality": "actual", "recurrence": "single", "property": null, "basis": "stated", "links": [],
        "value_time": null, "source": {"who": null, "relayed_by": null},
        "time": {"value": null, "precision": "unknown", "anchor": "unstated", "quote": null, "rule": null},
    })
}

/// A composition whose one fact fills `role` with a pro-form that names
/// nothing, or only its own words when `kind` is given.
fn unplaced(quote: &str, role: &str, words: &str, kind: Option<&str>) -> String {
    let mut filler = json!({"role": role, "quote": words, "description": null, "ref": "pro_form", "identity": "known"});
    if let Some(kind) = kind {
        filler["name"] = json!(words);
        filler["kind"] = json!(kind);
    }
    json!({"assertions": [fact(quote, json!([filler]))]}).to_string()
}

#[test]
fn a_turn_whose_pro_form_stays_unplaced_after_its_reask_settles_with_the_role_recorded_opened() {
    // Ward note and service log: the pro-form stays unplaced on the re-ask.
    for (text, quote, role, words, kind) in [
        (
            "Neria Lopez was admitted on Monday. She reports less pain today.",
            "She reports less pain today",
            "subject",
            "She",
            "person",
        ),
        (
            "payments-api failed its health check. Then it recovered.",
            "Then it recovered",
            "subject",
            "it",
            "thing",
        ),
    ] {
        let first = unplaced(quote, role, words, None);
        let again = unplaced(quote, role, words, Some(kind));
        let rows = compose(text, vec![Ok(served(&first)), Ok(served(&again))])
            .unwrap_or_else(|error| panic!("{text}: {error:?}"));
        assert_eq!(decoded(&rows), 1, "{text}: the fact is kept");
        assert_eq!(refused(&rows), 0, "{text}: nothing is refused");
        let opened: Vec<_> = rows
            .opened()
            .iter()
            .map(|row| {
                assert!(
                    row.opening.path().to_string().ends_with(".roles[0]"),
                    "{text}: {row:?}"
                );
                (
                    row.opening.key(),
                    row.opening.words().map(|words| words.as_str().to_owned()),
                    row.opening.cause(),
                )
            })
            .collect();
        assert_eq!(
            opened,
            [(None, Some(words.to_owned()), PlacementFailure::NoReferent)],
            "{text}: the receipt records the role opened"
        );
        assert!(rows.window_failures().is_empty(), "{text}");
    }
}

#[test]
fn a_reply_that_is_not_a_composition_fails_the_composition_as_invalid_output() {
    let unreadable = || -> Vec<Result<LlmResponse, LlmError>> {
        vec![
            Ok(served("I can't show pictures, but I can describe one.")),
            Ok(served(r#"{"facts": "none"}"#)),
            Ok(served(r#"{"names": []}"#)),
            Err(LlmError::ValidationFailed {
                path: "/assertions".into(),
                reason: "schema violation",
                billed: Box::new(served("")),
            }),
            Err(LlmError::OutputDecodeFailed {
                reason: "not json".into(),
            }),
        ]
    };
    for text in NO_FACT_TURNS {
        for reply in unreadable() {
            let shown = format!("{reply:?}");
            let error = compose(text, vec![reply]).expect_err(&shown);
            assert_eq!(
                error.reason(),
                ComposeFailure::InvalidOutput,
                "{text} / {shown}"
            );
        }
    }
}

#[test]
fn a_call_the_provider_will_not_serve_fails_the_composition_as_a_provider_failure() {
    for text in NO_FACT_TURNS {
        for refusal in [
            LlmError::Auth { provider: "openai" },
            LlmError::QuotaExhausted,
            LlmError::ProviderError {
                status: 400,
                message: "invalid request".into(),
            },
        ] {
            let shown = format!("{refusal:?}");
            let error = compose(text, vec![Err(refusal)]).expect_err(&shown);
            assert_eq!(
                error.reason(),
                ComposeFailure::ProviderRefused,
                "{text} / {shown}"
            );
        }
    }
}
