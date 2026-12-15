#![cfg(target_os = "linux")]

use std::path::Path;

use brain_metadata::api_keys::bits;
use brain_protocol::ops::memory::{
    MatchedStatement, MultihopRecallTrace, RecallResponseFrame, RecallTraceCoverageDecision,
    RecallTraceHydrationOutcome, RecallTraceLane, RecallTraceWork, TraceEvidenceId,
};
use brain_protocol::{
    EvidenceRefWire, MemoryInspectRequest, RecallRequest, RequestBody, ResponseBody,
    RetrieverNameWire, SchemaScope, SchemaUploadRequest, StatementListRequest,
    MAX_EXCHANGE_TEXT_BYTES,
};
use brain_server::config;
use serde_json::json;

mod support_derived;
mod support_exchange;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

use support_derived::{memory_bytes, Client, Space, POLL_DEADLINE, POLL_INTERVAL};
use support_exchange::{encode, exchange, hit, request};
use support_extraction_provider::Provider;
use support_harness::{KeywordDispatcher, ProviderKey, Server};

const SPACE: Space = Space::new("tenant_coverage", "exchanges");
const SUBJECT: &str = "reader";
const SHARED_SESSION: u64 = 11;
const EVENT_SESSION: u64 = 12;
const OTHER_SESSION: u64 = 13;
const EVENT_TIME: u64 = 1_700_000_000_000_000_000;
const CUE: &str = "Iris recorded";
const EVENT_TEXT: &str = "Iris recorded amber.";
const NEIGHBOUR_TEXT: &str = "ébauche at dawn.";
const OTHER_TEXT: &str = "Courier reached the depot.";
const PREDICATE: &str = "tenant_coverage:recorded";

async fn boot(data: &Path) -> (Server, Client, Provider) {
    let provider = Provider::scripted(|request| {
        let messages = request["messages"].as_array()?;
        let turn = messages.iter().rev().find_map(|message| {
            let (_, input) = message["content"]
                .as_str()?
                .rsplit_once("Input text:\n```\n")?;
            input.split_once("\n```").map(|(turn, _)| turn)
        })?;
        (turn == EVENT_TEXT).then(|| {
            json!({
                "version": 1,
                "entities": [{"name": "Iris", "type": "fixture:Person", "confidence": 0.99}],
                "records": [{
                    "local_id": 0, "kind": "occurrence", "turn": "current",
                    "predicate": PREDICATE, "modality": "asserted", "polarity": "affirmed",
                    "reporter": null, "evidence": EVENT_TEXT,
                    "roles": [
                        {"role": "actor", "quote": "Iris", "turn": "current"},
                        {"role": "theme", "quote": "amber", "turn": "current"}
                    ],
                    "time": null, "numbers": [], "questions": [], "plan_status": null, "link": null
                }],
                "statements": [], "relations": [], "questions": []
            })
        })
    })
    .await;
    let embed = KeywordDispatcher::new(
        &[
            ("iris recorded", 0),
            ("dispatch", 0),
            ("transfer", 0),
            ("courier", 0),
        ],
        [0x64; 16],
    );
    let server = support_harness::start_with_real_keystore_and_provider(
        data,
        embed,
        ProviderKey {
            namespace: SPACE.namespace,
            provider: "openai",
            base_url: &provider.base_url,
            model: "fixture-chat",
            api_key: "sk-fixture-coverage",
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
            schema_document: format!(
                "namespace {}\ndefine predicate recorded {{ kind: Event object: Value<text> }}\n",
                SPACE.namespace
            ),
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
        (SHARED_SESSION, NEIGHBOUR_TEXT, EVENT_TIME - 1),
        (EVENT_SESSION, EVENT_TEXT, EVENT_TIME),
        (OTHER_SESSION, OTHER_TEXT, EVENT_TIME),
    ];
    let mut written = [0; 5];
    for (id, (session, text, occurred_at)) in written.iter_mut().zip(turns) {
        *id = encode(
            &mut client,
            SPACE,
            SUBJECT,
            session,
            text,
            Some(occurred_at),
        )
        .await;
    }
    let [first, repeat, neighbour, novel, other] = written;
    let (fact, event) = event_evidence(&mut client, novel).await;

    let recall = RecallRequest {
        act_as: SPACE.act_as(SUBJECT),
        confidence_threshold: 0.99,
        trace: true,
        ..request(CUE, 3)
    };
    for (age_bound, omission) in [(None, TrimmedForBudget), (Some(EVENT_TIME), NotVisible)] {
        for (limit, last_decision) in [(3, RepeatedWindow), (4, FillsRemainingSlot)] {
            let answer = recall_final(
                &mut client,
                RecallRequest {
                    max_results: limit,
                    age_bound_unix_nanos: age_bound,
                    ..recall.clone()
                },
            )
            .await;
            let mut novel_in_rank = weighted_ids(&answer);
            assert_eq!(novel_in_rank.len(), 4);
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
                "age bound {age_bound:?}, limit {limit}"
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
                "age bound {age_bound:?}, limit {limit}"
            );
            assert_evidence(multihop, novel, &[Memory(novel), Fact(fact), Event(event)]);
            assert_evidence(multihop, first, &[Memory(first), Memory(repeat)]);
            assert_evidence(multihop, other, &[Memory(other)]);
            assert_evidence(multihop, repeat, &[]);
            let hydration = multihop.hydration.as_ref().expect("hydration decisions");
            assert!(!hydration.truncated);
            assert!(hydration
                .rows
                .iter()
                .any(|row| row.window_anchor_id == repeat
                    && row.outcome == omission
                    && row.tokens_used == 0));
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
            assert_eq!(
                novel_hit.matched_statements,
                [MatchedStatement {
                    text: "Iris recorded amber".into(),
                    subject: "Iris".into(),
                    event_at_unix_nanos: Some(EVENT_TIME),
                }]
            );
            let other_hit = hit(&answer.memories, other);
            exchange(other_hit, &[other]);
            assert_eq!(other_hit.session_id, OTHER_SESSION);
            assert_eq!(other_hit.text, OTHER_TEXT);
            assert_eq!(other_hit.exchange[0].text, OTHER_TEXT);
            assert!(other_hit.matched_statements.is_empty());
            for shared_hit in answer
                .memories
                .iter()
                .filter(|hit| [first, repeat].contains(&hit.memory_id))
            {
                exchange(shared_hit, &[first, repeat]);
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
                assert!(shared_hit.matched_statements.is_empty());
            }
            assert_hydration_budget(&answer);
        }
    }

    let metadata_only = recall_final(
        &mut client,
        RecallRequest {
            max_results: 2,
            session_filter: Some(vec![SHARED_SESSION]),
            include_text: false,
            ..recall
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

async fn event_evidence(client: &mut Client, memory: u128) -> ([u8; 16], [u8; 16]) {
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
    let fact = tokio::time::timeout(POLL_DEADLINE, async {
        loop {
            let (_, response) = client.call(RequestBody::StatementList(list.clone())).await;
            let ResponseBody::StatementList(list) = response else {
                panic!("STATEMENT_LIST failed: {response:?}");
            };
            if let Some(fact) = list.items.iter().find(|fact| fact.evidence == evidence) {
                assert_eq!(fact.event_at_unix_nanos, EVENT_TIME);
                return fact.statement_id;
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .expect("canonical event fact was published");
    let (_, response) = client
        .call(RequestBody::MemoryInspect(MemoryInspectRequest {
            limit: None,
            cursors: Default::default(),
            memory_id: memory,
            act_as: SPACE.act_as(SUBJECT),
            trace: true,
        }))
        .await;
    let ResponseBody::MemoryInspect(inspected) = response else {
        panic!("MEMORY_INSPECT failed: {response:?}");
    };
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
    (fact, occurrence.event_id.expect("canonical event identity"))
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
        let fact_bytes = hit
            .matched_statements
            .iter()
            .map(|fact| fact.text.len() + fact.subject.len())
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
