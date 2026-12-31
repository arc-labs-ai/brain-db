#![cfg(target_os = "linux")]

use std::path::Path;
use std::sync::Arc;

use brain_metadata::api_keys::bits;
use brain_protocol::ops::assertion_read::AdmitReceiptView;
use brain_protocol::ops::memory::{
    MultihopRecallTrace, RecallResponseFrame, RecallTraceCoverageDecision,
    RecallTraceHydrationOutcome, RecallTraceLane, RecallTraceWork, TraceEvidenceId,
};
use brain_protocol::{
    EvidenceRefWire, MemoryInspectRequest, MemoryInspectResponse, RecallRequest, RequestBody,
    ResponseBody, RetrieverNameWire, SchemaScope, SchemaUploadRequest, StatementListRequest,
    MAX_EXCHANGE_TEXT_BYTES,
};
use brain_server::config;
use serde_json::json;

#[path = "support_assertions/compose_wire.rs"]
mod compose_wire;
mod support_derived;
mod support_exchange;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

use support_derived::{memory_bytes, Client, Space, POLL_DEADLINE, POLL_INTERVAL};
use support_exchange::{encode, exchange, hit, request};
use support_extraction_provider::Provider;
use support_harness::{KeywordDispatcher, NamedDetections, ProviderKey, Server};

const SPACE: Space = Space::new("tenant_coverage", "exchanges");
const SUBJECT: &str = "reader";
const SHARED_SESSION: u64 = 11;
const EVENT_SESSION: u64 = 12;
const OTHER_SESSION: u64 = 13;
const EVENT_TIME: u64 = 1_700_000_000_000_000_000;
// The cue names no entity and no relation, so no member claim bounds the
// answer to one memory: every candidate stays in discovery coverage.
const CUE: &str = "summary";
// Names the recorder and the relation: the recorded fact is a member claim,
// so the answer is that claim's one memory, with its fact and event as
// evidence.
const BOUND_CUE: &str = "Iris recorded summary";
const EVENT_TEXT: &str = "Iris recorded amber at 2023-11-14T22:13:20Z.";
const EVENT_TIMESTAMP: &str = "2023-11-14T22:13:20Z";
const NEIGHBOUR_TEXT: &str = "ébauche at dawn.";
const OTHER_TEXT: &str = "Courier reached the depot.";
const PREDICATE: &str = "tenant_coverage:recorded";
const SCHEMA: &str = r#"
namespace tenant_coverage
define entity_type Recorder {}
define label_group recorders {
    kind: Entity
    labels: [recorder: "named recorder" -> Recorder]
}
define predicate recorded {
    kind: Event
    subject: Entity<Recorder>
    object: Value<text>
    aliases: ["record"]
    description: "Capture an item in a record."
}
"#;

async fn boot(data: &Path) -> (Server, Client, Provider) {
    let provider = Provider::scripted(|request| {
        let prompt = compose_wire::fixture_prompt(request)?;
        let assertions = if prompt["utterance"] == EVENT_TEXT {
            vec![json!({
                "id": null, "quote": EVENT_TEXT,
                "predicate": {"base_form": "record", "definition": "Capture an item in a record.", "symmetric": false},
                "roles": [{"role": "subject", "quote": "Iris", "description": null}, {"role": "object", "quote": "amber", "description": null}],
                "circumstances": [], "polarity": "positive", "modality": "actual",
                "recurrence": "single", "property": null, "basis": "stated", "links": [], "value_time": null,
                "time": {"value": EVENT_TIMESTAMP, "precision": "second", "anchor": "explicit UTC timestamp", "quote": EVENT_TIMESTAMP, "rule": null},
                "source": {"who": "unknown creator", "relayed_by": null}
            })]
        } else {
            Vec::new()
        };
        Some(compose_wire::quote_reply(&prompt, assertions))
    })
    .await;
    let embed = KeywordDispatcher::new(
        &[
            ("iris recorded", 0),
            (CUE, 0),
            ("dispatch", 0),
            ("transfer", 0),
            ("courier", 0),
        ],
        [0x64; 16],
    );
    let server = support_harness::start_with_configured_provider(
        data,
        embed,
        ProviderKey {
            namespace: SPACE.namespace,
            provider: "openai",
            base_url: &provider.base_url,
            model: "fixture-chat",
            api_key: "sk-fixture-coverage",
        },
        |spawn| {
            spawn.with_fixture_classifier(Arc::new(NamedDetections {
                label: "named recorder",
                names: &["Iris"],
            }))
        },
    )
    .await;
    let grant = bits::STANDARD_SPACE | bits::SCHEMA_UPLOAD;
    let token = server.mint_with_may_act(
        "svc",
        *uuid::Uuid::now_v7().as_bytes(),
        bits::ACT_AS | grant,
        vec![SPACE.namespace.into()],
    );
    let mut client = Client::connect_with_token(&server, &token).await;
    client.create_space(SPACE, SUBJECT).await;
    let mut schema_authority = SPACE.act_as(SUBJECT).expect("space authority");
    schema_authority.grant = grant;
    let (_, schema) = client
        .call(RequestBody::SchemaUpload(SchemaUploadRequest {
            schema_document: SCHEMA.into(),
            dry_run: false,
            act_as: Some(schema_authority),
            scope: SchemaScope::Space,
        }))
        .await;
    assert!(
        matches!(schema, ResponseBody::SchemaUpload(ref reply) if reply.validation_errors.is_empty()),
        "{schema:?}"
    );
    (server, client, provider)
}

#[tokio::test]
async fn coverage_prefers_new_evidence_to_repeated_exchange() {
    use RecallTraceCoverageDecision::{AddsEvidence, FillsRemainingSlot, RepeatedWindow};
    use RecallTraceHydrationOutcome::{Duplicate, NotVisible, TrimmedForBudget};
    use TraceEvidenceId::{Event, Fact, Memory};

    let data = tempfile::tempdir().expect("isolated generation storage");
    let (server, mut client, _provider) = boot(data.path()).await;

    let first_text = "Dispatch confirmed.";
    let repeat_prefix = "Transfer confirmed. ";
    // The two turns leave one byte, which cannot hold the next turn's first character.
    let repeat_text = format!(
        "{repeat_prefix}{}",
        "~".repeat(MAX_EXCHANGE_TEXT_BYTES - first_text.len() - repeat_prefix.len() - 1)
    );
    let turns = [
        (SHARED_SESSION, first_text, EVENT_TIME),
        (SHARED_SESSION, repeat_text.as_str(), EVENT_TIME),
        (EVENT_SESSION, EVENT_TEXT, EVENT_TIME),
        (OTHER_SESSION, OTHER_TEXT, EVENT_TIME),
    ];
    let mut written = [0; 4];
    for (id, (session, text, created_at)) in written.iter_mut().zip(turns) {
        *id = encode(&mut client, SPACE, SUBJECT, session, text, Some(created_at)).await;
    }
    let [first, repeat, novel, other] = written;
    let (fact, event) = event_evidence(&mut client, novel).await;
    let neighbour = encode(
        &mut client,
        SPACE,
        SUBJECT,
        SHARED_SESSION,
        NEIGHBOUR_TEXT,
        Some(EVENT_TIME - 1),
    )
    .await;
    // Meaning reads see a memory once its embedding lands after the ack.
    client.wait_embedded(SPACE, SUBJECT).await;
    let cutoff = inspect_memory(&mut client, neighbour, false)
        .await
        .artifact
        .record
        .expect("neighbour's persisted record")
        .ingested_at
        .checked_sub(1)
        .expect("neighbour has a positive ingest timestamp");

    let recall = RecallRequest {
        act_as: SPACE.act_as(SUBJECT),
        confidence_threshold: 0.99,
        trace: true,
        ..request(CUE, 3)
    };
    for as_of in [None, Some(cutoff)] {
        for (limit, last_decision) in [(3, RepeatedWindow), (4, FillsRemainingSlot)] {
            let answer = recall_final(
                &mut client,
                RecallRequest {
                    max_results: limit,
                    as_of_record_time_unix_nanos: as_of,
                    ..recall.clone()
                },
            )
            .await;
            let mut novel_in_rank = weighted_ids(&answer);
            assert_eq!(
                novel_in_rank.len(),
                4,
                "record-time bound {as_of:?}, limit {limit}: {novel_in_rank:?}"
            );
            let position = |id| {
                novel_in_rank
                    .iter()
                    .position(|&candidate| candidate == id)
                    .expect("pre-cut weighted candidate")
            };
            assert!(first < repeat);
            assert!(position(first) < position(repeat));
            assert!(position(repeat) < position(other));
            novel_in_rank.retain(|&id| id != repeat);
            let mut expected = novel_in_rank.clone();
            if limit == 4 {
                expected.push(repeat);
            }
            assert_eq!(
                ids(&answer),
                expected,
                "record-time bound {as_of:?}, limit {limit}"
            );

            let trace = answer.trace.as_ref().expect("opt-in RECALL trace");
            let semantic = trace
                .retrievers
                .iter()
                .find(|lane| lane.name == RetrieverNameWire::Semantic)
                .expect("semantic lane");
            let mut tied_ids = [first, repeat, novel, other];
            tied_ids.sort_unstable();
            assert_eq!(
                semantic
                    .candidates
                    .iter()
                    .map(|row| row.item_id)
                    .collect::<Vec<_>>(),
                tied_ids
            );
            assert!(semantic.candidates.iter().all(|row| row.score == 1.0));
            let multihop = multihop(&answer);
            let mut expected_decisions: Vec<_> = novel_in_rank
                .into_iter()
                .map(|id| (id, AddsEvidence))
                .collect();
            expected_decisions.push((repeat, last_decision));
            assert_eq!(
                coverage_decisions(multihop),
                expected_decisions,
                "record-time bound {as_of:?}, limit {limit}"
            );
            assert_evidence(multihop, novel, &[Memory(novel)]);
            assert_evidence(multihop, first, &[Memory(first), Memory(repeat)]);
            assert_evidence(multihop, other, &[Memory(other)]);
            assert_evidence(multihop, repeat, &[]);
            let hydration = multihop.hydration.as_ref().expect("hydration decisions");
            assert!(!hydration.truncated);
            if as_of.is_some() {
                assert!(!hydration.rows.iter().any(|row| {
                    row.window_anchor_id == repeat
                        && matches!(row.outcome, NotVisible | TrimmedForBudget)
                }));
            } else {
                assert!(hydration.rows.iter().any(|row| {
                    row.window_anchor_id == repeat
                        && row.outcome == TrimmedForBudget
                        && row.tokens_used == 0
                }));
            }
            if limit == 3 {
                assert!(hydration
                    .rows
                    .iter()
                    .any(|row| row.window_anchor_id == repeat
                        && row.outcome == Duplicate
                        && row.tokens_used == 0));
            }

            let novel_hit = hit(&answer.memories, novel);
            exchange(novel_hit, &[novel]);
            assert_eq!(novel_hit.session_id, EVENT_SESSION);
            assert_eq!(novel_hit.text, EVENT_TEXT);
            assert_eq!(novel_hit.exchange[0].text, EVENT_TEXT);
            let other_hit = hit(&answer.memories, other);
            exchange(other_hit, &[other]);
            assert_eq!(other_hit.session_id, OTHER_SESSION);
            assert_eq!(other_hit.text, OTHER_TEXT);
            assert_eq!(other_hit.exchange[0].text, OTHER_TEXT);
            assert!(other_hit.claims.is_empty());
            for shared_hit in answer
                .memories
                .iter()
                .filter(|hit| [first, repeat].contains(&hit.memory_id))
            {
                // The repeat's reply has no text allowance left and carries
                // only its metadata, unless the record-time bound hides it.
                if shared_hit.memory_id == repeat && as_of.is_none() {
                    exchange(shared_hit, &[first, repeat, neighbour]);
                    assert_eq!(shared_hit.exchange[2].text, "");
                } else {
                    exchange(shared_hit, &[first, repeat]);
                }
                assert_eq!(shared_hit.session_id, SHARED_SESSION);
                assert_eq!(shared_hit.exchange[0].text, first_text);
                assert_eq!(shared_hit.exchange[1].text, repeat_text);
                assert_eq!(
                    shared_hit.text,
                    if shared_hit.memory_id == first {
                        first_text
                    } else {
                        &repeat_text
                    }
                );
                assert!(shared_hit.claims.is_empty());
            }
            assert_hydration_budget(&answer);
        }
    }

    // A cue binding the recorded fact answers with that claim's one memory,
    // whose coverage evidence is the memory, its fact and its event.
    let bound = recall_final(
        &mut client,
        RecallRequest {
            cue_text: BOUND_CUE.into(),
            max_results: 4,
            ..recall.clone()
        },
    )
    .await;
    assert_eq!(ids(&bound), [novel]);
    assert_evidence(
        multihop(&bound),
        novel,
        &[Memory(novel), Fact(fact), Event(event)],
    );
    let novel_hit = hit(&bound.memories, novel);
    let [claim] = &novel_hit.claims[..] else {
        panic!("one claim on the novel hit: {:?}", novel_hit.claims);
    };
    assert_eq!(
        claim.value,
        brain_protocol::ClaimValueWire::Literal {
            text: "amber".into()
        }
    );
    assert_eq!(claim.subject_text, "Iris");
    assert_eq!(
        claim
            .holder
            .as_ref()
            .and_then(|holder| holder.name.as_deref()),
        Some("Iris")
    );
    assert_eq!(claim.relation.label, "recorded");
    // The event's time is the cited assertion's, not an authored claim time.
    assert_eq!(claim.event_at_unix_nanos, None);
    assert!(claim
        .assertion_times
        .as_ref()
        .expect("the claim's cited assertion times")
        .iter()
        .any(|citation| matches!(
            citation.time,
            brain_core::nodes::ProjectedAssertionTime::Stated { bounds, .. }
            if bounds.start() == brain_core::nodes::AssertionTimeBound::Known(
                brain_core::time::TimePoint::Instant(i128::from(EVENT_TIME)),
            )
        )));
    assert_eq!(claim.polarity, brain_core::nodes::Polarity::Positive);

    let metadata_only = recall_final(
        &mut client,
        RecallRequest {
            max_results: 2,
            session_filter: Some(vec![SHARED_SESSION]),
            include_text: false,
            ..recall.clone()
        },
    )
    .await;
    assert_eq!(weighted_ids(&metadata_only), [first, repeat]);
    assert_eq!(ids(&metadata_only), [first, repeat]);
    exchange(&metadata_only.memories[0], &[first, repeat]);
    exchange(&metadata_only.memories[1], &[first, repeat, neighbour]);
    assert!(
        metadata_only
            .memories
            .iter()
            .all(|hit| hit.text.is_empty()
                && hit.exchange.iter().all(|member| member.text.is_empty()))
    );
    assert_evidence(
        multihop(&metadata_only),
        first,
        &[Memory(first), Memory(repeat)],
    );
    assert_evidence(multihop(&metadata_only), repeat, &[Memory(neighbour)]);
    assert_hydration_budget(&metadata_only);

    let older_context = encode(
        &mut client,
        SPACE,
        SUBJECT,
        EVENT_SESSION,
        "Keep the receipt.",
        Some(EVENT_TIME - 1),
    )
    .await;
    let event_recall = RecallRequest {
        cue_text: BOUND_CUE.into(),
        session_filter: Some(vec![EVENT_SESSION]),
        ..recall
    };
    let unbounded = recall_final(&mut client, event_recall.clone()).await;
    exchange(hit(&unbounded.memories, novel), &[novel, older_context]);
    let bounded = recall_final(
        &mut client,
        RecallRequest {
            age_bound_unix_nanos: Some(EVENT_TIME),
            ..event_recall
        },
    )
    .await;
    assert_eq!(weighted_ids(&bounded), [novel]);
    exchange(hit(&bounded.memories, novel), &[novel]);
    let trace = multihop(&bounded);
    assert_evidence(trace, novel, &[Memory(novel), Fact(fact), Event(event)]);
    assert!(trace.hydration.as_ref().unwrap().rows.iter().any(|row| {
        row.window_anchor_id == novel && row.outcome == NotVisible && row.tokens_used == 0
    }));
    assert_hydration_budget(&bounded);
    drop(client);
    server.stop().await;
}

#[tokio::test]
async fn coverage_keeps_rank_order_over_larger_novel_windows() {
    use RecallTraceCoverageDecision::{AddsEvidence, FillsRemainingSlot, OutsideLimit};
    use RecallTraceHydrationOutcome::Returned;
    use TraceEvidenceId::Memory;

    const CUE: &str = "shipment";
    const REPEAT_CUE: &str = "inventory";
    let data = tempfile::tempdir().expect("isolated generation storage");
    let embed = KeywordDispatcher::new(
        &[
            (CUE, 0),
            ("dispatch", 0),
            ("delivery", 0),
            ("freight", 0),
            (REPEAT_CUE, 1),
            ("stock", 1),
            ("ledger", 1),
        ],
        [0x64; 16],
    );
    let server = support_harness::start_with_real_keystore_with_dispatcher_drain_disabled(
        data.path(),
        embed,
    )
    .await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    client.create_space(SPACE, SUBJECT).await;

    let turns = [
        (21, "Dispatch approved."),
        (21, "A label was printed."),
        (22, "The doors opened."),
        (22, "Delivery completed."),
        (22, "The lights dimmed."),
        (23, "The driver arrived."),
        (23, "Freight unloaded."),
        (23, "The truck departed."),
        (24, "Stock counted."),
        (25, "Ledger updated."),
        (24, "Stock packed."),
        (25, "Ledger reconciled."),
    ];
    let mut written = [0; 12];
    for (id, (session, text)) in written.iter_mut().zip(turns) {
        *id = encode(&mut client, SPACE, SUBJECT, session, text, Some(EVENT_TIME)).await;
    }
    // Meaning reads and exchange links see a memory once its embedding lands.
    client.wait_embedded(SPACE, SUBJECT).await;
    let [short, neighbour, before, long, after, start, last, end, stock, ledger, stock_repeat, ledger_repeat] =
        written;
    let ranked = [short, long, last];
    let windows: [&[u128]; 3] = [
        &[short, neighbour],
        &[before, long, after],
        &[start, last, end],
    ];
    let recall = RecallRequest {
        act_as: SPACE.act_as(SUBJECT),
        confidence_threshold: 0.99,
        trace: true,
        ..request(CUE, 2)
    };

    for limit in [2, 3] {
        let answer = recall_final(
            &mut client,
            RecallRequest {
                max_results: limit,
                ..recall.clone()
            },
        )
        .await;
        assert_eq!(weighted_ids(&answer), ranked);
        assert_eq!(ids(&answer), ranked[..limit as usize]);

        let trace = multihop(&answer);
        assert_eq!(
            coverage_decisions(trace),
            [
                (short, AddsEvidence),
                (long, AddsEvidence),
                (
                    last,
                    if limit == 2 {
                        OutsideLimit
                    } else {
                        AddsEvidence
                    }
                ),
            ]
        );
        let hydration = trace.hydration.as_ref().expect("hydration decisions");
        assert!(!hydration.truncated);
        assert_eq!(
            hydration
                .rows
                .iter()
                .filter(|row| row.outcome == Returned)
                .map(|row| row.window_anchor_id)
                .collect::<Vec<_>>(),
            ranked[..limit as usize]
        );
        for (hit, window) in answer.memories.iter().zip(windows) {
            exchange(hit, window);
            assert_evidence(
                trace,
                hit.memory_id,
                &window.iter().copied().map(Memory).collect::<Vec<_>>(),
            );
        }
        assert_hydration_budget(&answer);
    }

    let fallback = recall_final(
        &mut client,
        RecallRequest {
            cue_text: REPEAT_CUE.into(),
            max_results: 4,
            ..recall
        },
    )
    .await;
    let repeated_ranked = [stock, ledger, stock_repeat, ledger_repeat];
    assert_eq!(weighted_ids(&fallback), repeated_ranked);
    assert_eq!(ids(&fallback), repeated_ranked);
    let trace = multihop(&fallback);
    assert_eq!(
        coverage_decisions(trace),
        [
            (stock, AddsEvidence),
            (ledger, AddsEvidence),
            (stock_repeat, FillsRemainingSlot),
            (ledger_repeat, FillsRemainingSlot),
        ]
    );
    for window in [[stock, stock_repeat], [ledger, ledger_repeat]] {
        exchange(hit(&fallback.memories, window[0]), &window);
        exchange(hit(&fallback.memories, window[1]), &window);
        assert_evidence(trace, window[1], &[]);
    }
    assert_hydration_budget(&fallback);

    drop(client);
    server.stop().await;
}

async fn inspect_memory(
    client: &mut Client,
    memory: u128,
    trace: bool,
) -> Box<MemoryInspectResponse> {
    let (_, response) = client
        .call(RequestBody::MemoryInspect(MemoryInspectRequest {
            limit: None,
            cursors: Default::default(),
            memory_id: memory,
            act_as: SPACE.act_as(SUBJECT),
            trace,
            section_limit: None,
            as_of: None,
            include: Vec::new(),
        }))
        .await;
    let ResponseBody::MemoryInspect(inspected) = response else {
        panic!("MEMORY_INSPECT failed: {response:?}");
    };
    inspected
}

async fn event_evidence(client: &mut Client, memory: u128) -> ([u8; 16], [u8; 16]) {
    let inspected = tokio::time::timeout(POLL_DEADLINE, async {
        loop {
            let inspected = inspect_memory(client, memory, true).await;
            if let Some((view, receipt)) = inspected
                .assertion_inspect
                .as_ref()
                .and_then(|view| view.receipt.as_ref().map(|receipt| (view, receipt)))
            {
                assert!(
                    matches!(receipt.admit, AdmitReceiptView::Completed { .. }),
                    "{receipt:?}"
                );
                assert_eq!(view.assertions().len(), 1, "{receipt:?}");
                return inspected;
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .expect("canonical event extraction settled");

    let list = StatementListRequest {
        subject: [0; 16],
        predicate: PREDICATE.into(),
        kind: 0,
        min_confidence: 0.0,
        time_range_start_unix_nanos: 0,
        time_range_end_unix_nanos: 0,
        only_current: false,
        include_tombstoned: false,
        limit: 10,
        cursor: Vec::new(),
        act_as: SPACE.act_as(SUBJECT),
    };
    let evidence = EvidenceRefWire::Inline(vec![memory_bytes(memory)]);
    let (_, response) = client.call(RequestBody::StatementList(list)).await;
    let ResponseBody::StatementList(list) = response else {
        panic!("STATEMENT_LIST failed: {response:?}");
    };
    let fact = list
        .items
        .iter()
        .find(|fact| fact.evidence == evidence)
        .unwrap_or_else(|| {
            panic!(
                "the admitted event has a canonical statement: inspection={:?}, statements={list:?}",
                inspected.assertion_inspect,
            )
        });
    assert_eq!(fact.event_at_unix_nanos, None);
    assert!(fact.assertion_times.iter().any(|citation| matches!(
        citation.time,
        brain_core::nodes::ProjectedAssertionTime::Stated { bounds, .. }
        if bounds.start() == brain_core::nodes::AssertionTimeBound::Known(
            brain_core::time::TimePoint::Instant(i128::from(EVENT_TIME)),
        )
    )));
    let occurrences = inspected
        .diagnostics
        .expect("inspection diagnostics")
        .occurrences
        .expect("scoped occurrences");
    let [occurrence] = occurrences.rows.as_slice() else {
        panic!("expected one occurrence: {occurrences:?}");
    };
    assert_eq!(occurrence.citation.memory_id, memory);
    assert_eq!(occurrence.citation.span.start(), 0);
    assert_eq!(occurrence.citation.span.end() as usize, EVENT_TEXT.len());
    (
        fact.statement_id,
        occurrence.event_id.expect("canonical event identity"),
    )
}

async fn recall_final(client: &mut Client, request: RecallRequest) -> RecallResponseFrame {
    let cap = request.max_results;
    let (_, response) = client.call(RequestBody::Recall(request)).await;
    let ResponseBody::Recall(answer) = response else {
        panic!("RECALL failed: {response:?}");
    };
    assert!(answer.is_final);
    assert_eq!(answer.cumulative_count as usize, answer.memories.len());
    assert!(answer.cumulative_count <= cap);
    assert!(answer.memories.iter().all(|hit| hit.space_id == SPACE.id()));
    answer
}

fn ids(answer: &RecallResponseFrame) -> Vec<u128> {
    answer.memories.iter().map(|hit| hit.memory_id).collect()
}

fn weighted_ids(answer: &RecallResponseFrame) -> Vec<u128> {
    let mut ranked: Vec<_> = answer
        .trace
        .as_ref()
        .expect("opt-in RECALL trace")
        .diagnostics
        .scores
        .iter()
        .filter_map(|row| Some((row.rank_before_diversity?, row.memory_id)))
        .collect();
    ranked.sort_unstable();
    ranked.into_iter().map(|(_, id)| id).collect()
}

fn multihop(answer: &RecallResponseFrame) -> &MultihopRecallTrace {
    answer
        .trace
        .as_ref()
        .expect("opt-in RECALL trace")
        .diagnostics
        .multihop
        .as_ref()
        .expect("multihop diagnostics")
}

fn coverage_decisions(trace: &MultihopRecallTrace) -> Vec<(u128, RecallTraceCoverageDecision)> {
    let coverage = trace.coverage.as_ref().expect("coverage decisions");
    assert!(!coverage.truncated);
    coverage
        .rows
        .iter()
        .map(|row| (row.memory_id, row.decision))
        .collect()
}

fn assert_evidence(trace: &MultihopRecallTrace, anchor: u128, expected: &[TraceEvidenceId]) {
    let row = trace
        .coverage
        .as_ref()
        .expect("coverage decisions")
        .rows
        .iter()
        .find(|row| row.memory_id == anchor)
        .expect("anchor coverage decision");
    match &row.new_evidence {
        Some(evidence) => {
            assert_eq!(evidence.observed as usize, expected.len());
            assert_eq!(evidence.rows, expected);
        }
        None => assert!(expected.is_empty(), "missing evidence for {anchor:#034x}"),
    }
}

fn assert_hydration_budget(answer: &RecallResponseFrame) {
    let trace = multihop(answer);
    let hydration = trace.hydration.as_ref().expect("hydration decisions");
    let budget = trace
        .lanes
        .as_ref()
        .expect("lane budgets")
        .rows
        .iter()
        .find(|row| row.lane == RecallTraceLane::Hydration && row.work == RecallTraceWork::Tokens)
        .expect("hydration text allowance");
    let mut total = 0;
    for hit in &answer.memories {
        let exchange_bytes = hit
            .exchange
            .iter()
            .map(|member| member.text.len())
            .sum::<usize>();
        assert!(exchange_bytes <= MAX_EXCHANGE_TEXT_BYTES);
        // Hydration charges a claim as its rendered statement plus its
        // subject; the fixture's one extracted statement renders as its quote.
        let fact_bytes = hit
            .claims
            .iter()
            .map(|claim| EVENT_TEXT.len() + claim.subject_text.len())
            .sum::<usize>();
        let bytes = (hit.text.len() + exchange_bytes + fact_bytes) as u64;
        let returned = hydration
            .rows
            .iter()
            .find(|row| {
                row.window_anchor_id == hit.memory_id
                    && row.outcome == RecallTraceHydrationOutcome::Returned
            })
            .expect("hydrated anchor");
        assert_eq!(returned.tokens_used, bytes);
        total += bytes;
    }
    assert_eq!(budget.consumed, total);
    assert!(total <= budget.ceiling);
}
