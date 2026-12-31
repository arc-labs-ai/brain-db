#![cfg(target_os = "linux")]

use std::path::Path;
use std::sync::Arc;

use brain_core::nodes::assertion_derivation::{
    AdmissionDiagnosticKind, AdmissionDisposition, AdmissionReason, AssertionCandidate,
    AssertionCandidateParts, AssertionId, CandidateLink, CandidateOutcome, CandidateRef,
    CitationRef, ComposeLimits, ComposeReason, ComposedAssertions, ComposedCandidate,
    DerivationAttemptContext, DerivationGeneration, DerivationKey, DetectedSpans, StageState,
};
use brain_core::nodes::{
    AssertionKind, Citation, LinkKind, Modality, Polarity, Recurrence, StructuralSlot,
};
use brain_core::{MemoryId, SubjectId};
use brain_metadata::relation::ops::relations_with_evidence;
use brain_metadata::schema::declared::ActiveVocabulary;
use brain_metadata::space_schema::SchemaSnapshotLimits;
use brain_metadata::statement::list::statements_citing_memory;
use brain_metadata::tables::{entity_mention::EntityKeys, memory::MEMORIES_TABLE};
use brain_metadata::{
    apply_space_derivation_in_txn, bounded_source_documents, commit_space_derivation,
    extraction_queue_enqueue, project_receipt, AdmissionInput, AssertionProjection,
    DerivationOrigin, DerivationSeal, DerivationSettlement, GenerationKeyState, GenerationRootKeys,
    MetadataDb, ReceiptProjection, RowScope, SpaceAssertionTable, SpaceDerivation,
    SpaceDerivationOutcome,
};
use brain_protocol::ops::assertion_read::{
    AdmitReceiptView, AssertionInspectRow, AssertionInspectView, AssertionLinkView,
    AssertionValueView,
};
use brain_protocol::{RequestBody, ResponseBody, SchemaScope, SchemaUploadRequest};
use brain_server::config;
use brain_storage::wal::payload::{SpaceDerivationOrigin, SpaceDerivationPayload};
use brain_storage::wal::{Lsn, WalReader, WalRecordKind};
use brain_storage::SpaceIdentity;
use redb::ReadableTable;
use serde_json::{json, Value};

#[allow(dead_code)]
mod support_assertions;
mod support_derived;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

#[path = "support_assertions/quote_fact.rs"]
mod quote_fixture;

use quote_fixture::quote_fact;
use support_assertions::{
    assert_hidden, assertions, encode, forget_hard, inspect, keystore, quote, seed_retry, settled,
    source_events, wait_for_inspect, Script, SPACE,
};
use support_derived::{active_records, Space};

const SUBJECT: &str = "test-reader";
const OTHER_SPACE: Space = Space::new("assertions", "other");
const VALID: &str = concat!(
    "The pump did not seize; Élan owns Rotor; Élan moved the crate; ",
    "the unit is idle; the gauge is calibrated; ",
    "the report says pressure rose if the valve shut because airflow fell."
);
const INVALID: &str =
    "A sensor reported pressure rose; the alarm sounded; the switch closed; Élan owns Rotor.";
const OTHER: &str = "A sensor outside this space reported vibration.";

fn clause(text: &str, predicate: &str) -> Value {
    quote_fact(text, predicate, "unknown creator")
}

/// A clause whose words `speaker` says: reported content names its reported
/// speaker as its source, so the speaker, not the memory's creator, holds it.
fn reported(text: &str, predicate: &str, speaker: &str) -> Value {
    quote_fact(text, predicate, speaker)
}

fn ownership() -> Value {
    let mut row = clause("Élan owns Rotor", "owns");
    row["roles"] = json!([
        {"role": "owner", "quote": "Élan", "description": null},
        {"role": "holding", "quote": "Rotor", "description": null}
    ]);
    row
}

fn linked_rows(_: &Value) -> Vec<Value> {
    let mut denied = clause("The pump did not seize", "seize");
    denied["id"] = json!("pump-denial");
    denied["polarity"] = json!("negative");
    let mut ownership = ownership();
    ownership["id"] = json!("ownership");
    let mut movement = clause("Élan moved the crate", "move");
    movement["id"] = json!("crate-movement");
    movement["roles"] = json!([
        {"role": "mover", "value": "Élan"},
        {"role": "movement", "quote": "moved", "description": null},
        {"role": "patient", "quote": "the crate", "description": null}
    ]);
    let mut idle = clause("the unit is idle", "idle");
    idle["id"] = json!("unit-idle");
    let mut calibrated = clause("the gauge is calibrated", "calibrated");
    calibrated["id"] = json!("gauge-calibrated");
    let mut parent = clause(
        "the report says pressure rose if the valve shut because airflow fell",
        "says",
    );
    parent["links"] = json!([
        {"relation": "supports", "target": "gauge-calibrated"},
        {"relation": "corrects", "target": "pump-denial"},
        {"relation": "content", "target": "pressure-rise"},
        {"relation": "part_of", "target": "crate-movement"},
        {"relation": "condition", "target": "valve-shut"},
        {"relation": "instead_of", "target": "unit-idle"},
        {"relation": "exception_to", "target": "ownership"},
        {"relation": "reason", "target": "airflow-fall"}
    ]);
    parent["roles"] = json!([{"role": "content", "quote": "pressure rose", "description": null}]);
    let mut rise = reported("pressure rose", "rose", "the report");
    rise["id"] = json!("pressure-rise");
    let mut rows = vec![denied, ownership, movement, idle, calibrated, parent, rise];
    for (id, text, predicate) in [
        ("valve-shut", "the valve shut", "shut"),
        ("airflow-fall", "airflow fell", "fell"),
    ] {
        let mut row = clause(text, predicate);
        row["id"] = json!(id);
        rows.push(row);
    }
    rows
}

fn assert_links(view: &AssertionInspectView, memory: MemoryId) {
    let rows = view.assertions();
    let [denied, _, _, _, _, parent, content, condition, reason] = rows else {
        panic!("expected the complete linked set: {view:?}");
    };
    let key = parent.assertion_id.key();
    assert_eq!(key.memory_id(), memory);
    assert_eq!(view.assertions.total(), 9);
    assert!(view.assertions.next().is_none());
    for (ordinal, row) in (1..).zip(rows) {
        assert_eq!(row.assertion_id, key.assertion_id(ordinal));
        assert_eq!(row.span.slice(VALID).unwrap(), row.text.as_ref());
        assert_eq!(
            row.schema_generation_id,
            view.receipt.as_ref().unwrap().schema_generation_id
        );
        if row != parent {
            assert!(row.links().is_empty());
        }
    }
    assert_eq!(denied.polarity, Polarity::Negative);
    assert_eq!(
        parent.links(),
        [
            (LinkKind::Supports, 5),
            (LinkKind::Corrects, 1),
            (LinkKind::PartOf, 3),
            (LinkKind::InsteadOf, 4),
            (LinkKind::ExceptionTo, 2),
        ]
        .map(|(kind, target)| AssertionLinkView {
            kind,
            target: key.assertion_id(target)
        })
    );
    let [content_role] = parent.roles() else {
        panic!("{parent:?}")
    };
    let mut circumstances = parent
        .circumstances()
        .iter()
        .filter(|role| role.slot != StructuralSlot::Time);
    let (Some(condition_role), Some(reason_role), None) = (
        circumstances.next(),
        circumstances.next(),
        circumstances.next(),
    ) else {
        panic!("{parent:?}")
    };
    // Reported content and a condition are not asserted on their own; the reason
    // given for the report is.
    for (filler, slot, target, text, nested) in [
        (
            content_role,
            StructuralSlot::Content,
            content,
            "pressure rose",
            true,
        ),
        (
            condition_role,
            StructuralSlot::Condition,
            condition,
            "the valve shut",
            true,
        ),
        (
            reason_role,
            StructuralSlot::Reason,
            reason,
            "airflow fell",
            false,
        ),
    ] {
        assert_eq!(filler.slot, slot);
        assert_eq!(
            filler.value,
            AssertionValueView::Assertion(target.assertion_id)
        );
        assert_eq!(filler.citation, Citation::Span(quote(VALID, text)));
        assert_eq!(target.text.as_ref(), text);
        assert_eq!(target.nested, nested, "{text}");
    }
    assert_eq!(reason_role.purpose, Some(false));
    assert_admission(
        view,
        &rows
            .iter()
            .map(|row| AdmissionDisposition::Admitted(row.assertion_id))
            .collect::<Vec<_>>(),
    );
}

fn assert_admission(view: &AssertionInspectView, dispositions: &[AdmissionDisposition]) {
    let AdmitReceiptView::Completed { outcomes, .. } = &view.receipt.as_ref().unwrap().admit else {
        panic!("expected completed admission: {view:?}");
    };
    assert_eq!(outcomes.total() as usize, dispositions.len());
    assert_eq!(outcomes.returned(), outcomes.total());
    for ((ordinal, row), disposition) in (1..).zip(outcomes.rows()).zip(dispositions) {
        assert_eq!((row.ordinal, row.disposition), (ordinal, *disposition));
    }
}

fn assert_projections(
    txn: &redb::ReadTransaction,
    scope: RowScope,
    memory: MemoryId,
    rows: &[AssertionInspectRow],
    counts: (usize, usize, usize),
) -> Vec<AssertionProjection> {
    let (documents, more) = bounded_source_documents(txn, scope, memory, 16).unwrap();
    assert!(!more);
    let expected: Vec<_> = rows
        .iter()
        .filter(|row| !row.nested)
        .map(|row| row.assertion_id)
        .collect();
    let posting_owner = |projection: AssertionProjection| {
        projection
            .time_for_source(txn, memory, |_| true)
            .unwrap()
            .map(|(id, _)| id)
    };
    let documents: Vec<_> = documents
        .into_iter()
        .map(AssertionProjection::Document)
        .collect();
    let mut document_sources: Vec<_> = documents
        .iter()
        .map(|&posting| posting_owner(posting).expect("document posting"))
        .collect();
    document_sources.sort_unstable();
    assert_eq!(document_sources, expected);
    for row in rows {
        assert_eq!(
            posting_owner(AssertionProjection::Occurrence(row.assertion_id)),
            (!row.nested).then_some(row.assertion_id)
        );
    }
    let statements = statements_citing_memory(txn, memory).unwrap();
    let relations = relations_with_evidence(txn, scope, memory).unwrap();
    assert_eq!(
        (
            statements.len(),
            relations.len(),
            source_events(txn, memory).len()
        ),
        counts
    );
    let canonical = statements
        .into_iter()
        .map(AssertionProjection::Statement)
        .chain(relations.into_iter().map(AssertionProjection::Relation));
    for posting in canonical.clone() {
        assert!(expected.contains(&posting_owner(posting).expect("assertion posting")));
    }
    documents
        .into_iter()
        .chain(canonical)
        .chain(expected.into_iter().map(AssertionProjection::Occurrence))
        .collect()
}

fn assert_withdrawn(
    txn: &redb::ReadTransaction,
    scope: RowScope,
    memory: MemoryId,
    postings: &[AssertionProjection],
) {
    assert_projections(txn, scope, memory, &[], (0, 0, 0));
    for &posting in postings {
        assert!(posting
            .time_for_source(txn, memory, |_| true)
            .unwrap()
            .is_none());
    }
}

fn owner<T>(path: &Path, identity: SpaceIdentity, run: impl FnOnce(&dyn EntityKeys) -> T) -> T {
    let namespace = support_derived::namespace_paths(path, SPACE.namespace, None);
    let (_, mut custody, ring) = keystore(path)
        .open_generation_custody_existing(&namespace)
        .unwrap()
        .into_parts();
    let roots = GenerationRootKeys::new(identity, &mut custody, &ring).unwrap();
    let GenerationKeyState::Live(root) = roots.lookup_existing().unwrap() else {
        panic!("live fixture generation");
    };
    run(&roots.entity_keys(root.binding()).unwrap())
}

fn recorded(
    path: &Path,
    identity: SpaceIdentity,
    memory: MemoryId,
    keys: &dyn EntityKeys,
) -> Vec<(Lsn, SpaceDerivation)> {
    let shard = path.join("0");
    let id = std::fs::read(shard.join("shard.uuid"))
        .unwrap()
        .try_into()
        .unwrap();
    WalReader::open(shard.join("wal"), id)
        .unwrap()
        .map(Result::unwrap)
        .filter(|record| record.kind == WalRecordKind::SpaceDerivation)
        .filter_map(|record| {
            let payload = SpaceDerivationPayload::decode(&record.payload).unwrap();
            let entry = payload.entries().iter().find(|entry| {
                entry.origin() == SpaceDerivationOrigin::Extraction { memory_id: memory }
            })?;
            assert_eq!(payload.identity(), identity);
            let row = SpaceDerivation::open(
                identity,
                payload.local_namespace(),
                DerivationOrigin::Extraction { memory_id: memory },
                entry.subject().map(SubjectId::from_bytes),
                entry.stamp(),
                DerivationSeal {
                    bytes: entry.body().as_bytes(),
                    source_text: Some(VALID),
                },
                keys,
            )
            .unwrap();
            Some((record.lsn, row))
        })
        .collect()
}

fn assert_atomic_replay(
    path: &Path,
    baseline: &Path,
    memory: MemoryId,
    view: &AssertionInspectView,
) {
    let (identity, _) = active_records(path, SPACE, None);
    owner(path, identity, |keys| {
        let records = recorded(path, identity, memory, keys);
        let [_, (linked_lsn, linked), (empty_lsn, empty)] = records.as_slice() else {
            panic!("expected initial, linked, and withdrawn generations");
        };
        let db = MetadataDb::open(baseline).unwrap();
        let scope = RowScope::new(memory.namespace(), identity.space());
        let read = db.read_txn().unwrap();
        let source = read
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(memory.to_be_bytes())
            .unwrap()
            .unwrap()
            .value();
        let table = SpaceAssertionTable::for_generation(identity, memory.namespace(), keys);
        let rows = |txn: &redb::ReadTransaction| {
            table
                .read(txn, memory, source.subject(), VALID)
                .unwrap()
                .unwrap()
                .1
        };
        let queue = || {
            let txn = db.write_txn().unwrap();
            extraction_queue_enqueue(&txn, memory, source.ingested_at).unwrap();
            txn.commit().unwrap();
        };
        queue();
        let applied =
            commit_space_derivation(db.statement_write_txn().unwrap(), linked, keys, *linked_lsn)
                .unwrap();
        let populated = db.read_txn().unwrap();
        let linked_rows = rows(&populated);
        assert_eq!(
            linked_rows
                .rows()
                .map(AssertionInspectRow::from)
                .collect::<Vec<_>>(),
            view.assertions()
        );
        assert_eq!(
            &project_receipt(
                linked_rows.schema_generation_id(),
                linked_rows.receipt(),
                &mut CompleteReceipt
            )
            .unwrap(),
            view.receipt.as_ref().unwrap()
        );
        let postings = assert_projections(&populated, scope, memory, view.assertions(), (2, 1, 1));
        assert!(rows(&read).assertions().is_empty());
        assert_projections(&read, scope, memory, &[], (0, 0, 0));
        let repeated =
            commit_space_derivation(db.statement_write_txn().unwrap(), linked, keys, *linked_lsn)
                .unwrap();
        assert_eq!(
            repeated.outcome(),
            &SpaceDerivationOutcome::ExactRepeat(*applied.outcome().receipt())
        );
        assert_eq!(repeated.extraction_receipt(), applied.extraction_receipt());

        queue();
        let pending = db.statement_write_txn().unwrap();
        apply_space_derivation_in_txn(&pending, empty, keys, *empty_lsn).unwrap();
        let during = db.read_txn().unwrap();
        assert_eq!(rows(&during), linked_rows);
        assert_projections(&during, scope, memory, view.assertions(), (2, 1, 1));
        drop(pending);
        assert_eq!(rows(&db.read_txn().unwrap()), linked_rows);
        commit_space_derivation(db.statement_write_txn().unwrap(), empty, keys, *empty_lsn)
            .unwrap();

        let replaced = db.read_txn().unwrap();
        assert!(rows(&replaced).assertions().is_empty());
        assert_withdrawn(&replaced, scope, memory, &postings);
        assert_eq!(rows(&populated), linked_rows);
        assert_projections(&populated, scope, memory, view.assertions(), (2, 1, 1));
    });
}

#[tokio::test]
async fn assertion_links_preserve_scoped_identity_and_order() {
    let script = Script::new().await;
    script.set(VALID, &[], |_| vec![]);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let (server, mut client, mut events) = script.start(path).await;
    let memory = encode(&mut client, VALID, None).await;
    let initial = settled(&mut client, &mut events, memory).await;
    assert_admission(assertions(&initial), &[]);
    let ingested_at = initial.artifact.record.as_ref().unwrap().ingested_at;
    server.stop().await;

    let (_, records) = active_records(path, SPACE, None);
    let baseline = path.join("before-links.redb");
    std::fs::copy(records, &baseline).unwrap();
    script.set(VALID, &[("Élan", "person"), ("Rotor", "item")], linked_rows);
    seed_retry(path, memory, ingested_at);
    let (server, mut client) = script.boot(path).await;
    let linked = wait_for_inspect(&mut client, memory, |response| {
        response
            .assertion_inspect
            .as_ref()
            .is_some_and(|view| view.assertions.total() > 0)
    })
    .await
    .expect("native settlement publishes linked generation");
    let view = assertions(&linked);
    assert_links(view, memory);
    assert_eq!(view.assertions()[0].assertion_id.generation().get(), 2);

    let mut events = support_derived::Subscription::open(&server, SPACE).await;
    let forgotten = encode(&mut client, VALID, None).await;
    let other_view = settled(&mut client, &mut events, forgotten).await;
    assert_links(assertions(&other_view), forgotten);
    client.forget(SPACE, SUBJECT, forgotten.raw()).await;
    assert_hidden(&mut client, SPACE, forgotten).await;
    forget_hard(&mut client, forgotten).await;
    assert_hidden(&mut client, SPACE, forgotten).await;
    assert_eq!(assertions(&inspect(&mut client, memory).await), view);
    server.stop().await;

    let calls = script.calls();
    let (server, mut client) = script.boot(path).await;
    assert_eq!(assertions(&inspect(&mut client, memory).await), view);
    assert_hidden(&mut client, SPACE, forgotten).await;
    assert_eq!(script.calls(), calls);
    server.stop().await;
    let (identity, records) = active_records(path, SPACE, None);
    owner(path, identity, |keys| {
        let db = MetadataDb::open(records).unwrap();
        let txn = db.read_txn().unwrap();
        let scope = RowScope::new(memory.namespace(), identity.space());
        let source = txn
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(memory.to_be_bytes())
            .unwrap()
            .unwrap()
            .value();
        let table = SpaceAssertionTable::for_generation(identity, memory.namespace(), keys);
        assert!(table
            .read(&txn, forgotten, source.subject(), VALID)
            .unwrap()
            .is_none());
        let occurrences: Vec<_> = assertions(&other_view)
            .assertions()
            .iter()
            .map(|row| AssertionProjection::Occurrence(row.assertion_id))
            .collect();
        assert_withdrawn(&txn, scope, forgotten, &occurrences);
        assert_projections(&txn, scope, memory, view.assertions(), (2, 1, 1));
    });

    script.set(VALID, &[], |_| vec![]);
    seed_retry(path, memory, ingested_at);
    let (server, mut client) = script.boot(path).await;
    let replaced = wait_for_inspect(&mut client, memory, |response| {
        response
            .assertion_inspect
            .as_ref()
            .is_some_and(|view| view.assertions.total() == 0)
    })
    .await
    .expect("native settlement replaces the linked generation");
    assert_admission(assertions(&replaced), &[]);
    server.stop().await;
    assert_atomic_replay(path, &baseline, memory, view);
}

fn invalid_rows(_: &Value) -> Vec<Value> {
    let mut parent = clause("A sensor reported pressure rose", "reported");
    parent["links"] = json!([
        {"relation": "supports", "target": "pressure-rise"},
        {"relation": "content", "target": "pressure-rise"},
        {"relation": "supports", "target": "unassigned"}
    ]);
    let mut nested = reported("pressure rose", "rose", "A sensor");
    nested["id"] = json!("pressure-rise");

    let mut missing = ownership();
    missing["links"] = json!([{"relation": "condition", "target": "unassigned"}]);
    let mut self_link = clause("the switch closed", "closed");
    self_link["id"] = json!("switch");
    self_link["links"] = json!([{"relation": "supports", "target": "switch"}]);
    let mut cycle_link = clause("the alarm sounded", "sounded");
    cycle_link["id"] = json!("alarm");
    cycle_link["links"] = json!([
        {"relation": "supports", "target": "pressure-rise"},
        {"relation": "supports", "target": "report"},
        {"relation": "content_of", "target": "report"}
    ]);
    let mut cycle_content = clause("A sensor reported pressure rose", "reported");
    cycle_content["id"] = json!("report");
    cycle_content["roles"] =
        json!([{"role": "content", "quote": "the alarm sounded", "description": null}]);
    cycle_content["links"] = json!([{"relation": "content", "target": "alarm"}]);
    let mut missing_content = clause("A sensor reported pressure rose", "reported");
    missing_content["links"] = json!([{"relation": "content", "target": "not-in-this-response"}]);
    vec![
        parent,
        nested,
        missing,
        self_link,
        cycle_link,
        cycle_content,
        missing_content,
    ]
}

fn assert_scoped_replacement(
    path: &Path,
    memory: MemoryId,
    other: AssertionId,
    view: &AssertionInspectView,
) {
    let (identity, records) = active_records(path, SPACE, None);
    let copy = path.join("scoped-replacement.redb");
    std::fs::copy(records, &copy).unwrap();
    owner(path, identity, |keys| {
        let db = MetadataDb::open(copy).unwrap();
        let scope = RowScope::new(memory.namespace(), identity.space());
        let before = db.read_txn().unwrap();
        let source = before
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(memory.to_be_bytes())
            .unwrap()
            .unwrap()
            .value();
        let postings = assert_projections(&before, scope, memory, view.assertions(), (1, 1, 0));
        let parent = &view.assertions()[0];
        let nested = &view.assertions()[1];
        let key = DerivationKey::new(memory, DerivationGeneration::new(2).unwrap()).unwrap();
        let vocabulary =
            ActiveVocabulary::read_exact(&before, scope, identity, SchemaSnapshotLimits::EMBEDDED)
                .unwrap();
        let attempt = DerivationAttemptContext::new(
            key,
            source.encoded_at_lsn,
            None,
            brain_core::nodes::IngestedAt::from_commit_clock(source.ingested_at),
            Arc::clone(vocabulary.schema()),
        )
        .unwrap();
        let findings =
            DetectedSpans::new(vec![], vocabulary.detection_labels(), INVALID, 8).unwrap();
        let candidates = [
            (1, CandidateRef::Local(nested.assertion_id.ordinal())),
            (3, CandidateRef::Scoped(nested.assertion_id)),
            (4, CandidateRef::Scoped(other)),
        ];
        let composed = ComposedAssertions::new(
            candidates
                .iter()
                .map(|&(ordinal, target)| {
                    let mut candidate = AssertionCandidate::new(AssertionCandidateParts {
                        id: ordinal,
                        text: parent.text.clone(),
                        span: CitationRef::Text(parent.span),
                        kind: AssertionKind::State,
                        predicate: None,
                        roles: vec![],
                        circumstances: vec![],
                        polarity: Polarity::Positive,
                        modality: Modality::Actual,
                        recurrence: Recurrence::Single,
                        property: None,
                        attribution: vec![],
                        links: vec![CandidateLink {
                            kind: LinkKind::Supports,
                            target,
                        }],
                        nested: false,
                        schema_generation: vocabulary.schema().schema_generation_id(),
                    })
                    .unwrap();
                    candidate.cite_reference(
                        target,
                        format!("facts[{}].links[0].target", ordinal - 1)
                            .parse()
                            .unwrap(),
                    );
                    ComposedCandidate {
                        ordinal,
                        outcome: CandidateOutcome::Decoded(candidate),
                    }
                })
                .collect(),
            ComposeLimits {
                max_candidates: 8,
                max_roles: 8,
            },
        )
        .unwrap();
        let txn = db.statement_write_txn().unwrap();
        extraction_queue_enqueue(&txn, memory, source.ingested_at).unwrap();
        let input =
            AdmissionInput::new(identity, scope, &attempt, INVALID, &findings, &composed).unwrap();
        let prepared =
            SpaceDerivation::prepare_assertions(&txn, keys, &vocabulary, input, &|_| None).unwrap();
        assert_eq!(prepared.rows().assertions().len(), candidates.len());
        assert!(prepared
            .rows()
            .assertions()
            .iter()
            .all(|row| row.links().is_empty()));
        let StageState::Completed(receipt) = prepared.rows().receipt().admit() else {
            panic!("the replacement must receipt every refused link");
        };
        assert_eq!(
            receipt
                .outcomes()
                .iter()
                .map(|row| (row.ordinal, row.disposition))
                .collect::<Vec<_>>(),
            candidates.map(|(ordinal, _)| (
                ordinal,
                AdmissionDisposition::Admitted(key.assertion_id(ordinal))
            ))
        );
        assert_eq!(
            receipt
                .diagnostics()
                .iter()
                .map(|row| (row.ordinal, row.kind, row.path.unwrap().to_string()))
                .collect::<Vec<_>>(),
            [1, 3, 4].map(|ordinal| (
                ordinal,
                AdmissionDiagnosticKind::InvalidFactLink,
                format!("facts[{}].links[0].target", ordinal - 1),
            ))
        );
        let table = SpaceAssertionTable::for_generation(identity, memory.namespace(), keys);
        let (previous_lsn, previous) = table
            .read(&before, memory, source.subject(), INVALID)
            .unwrap()
            .unwrap();
        let replacement = {
            let settlement = DerivationSettlement::Assertions(prepared);
            SpaceDerivation::new(
                identity,
                memory.namespace(),
                DerivationOrigin::Extraction { memory_id: memory },
                source.subject(),
                source.session(),
                brain_core::derivation_order::DerivationStamp::new(
                    brain_core::derivation_order::OriginKey::new(
                        settlement.source_revision().unwrap_or(1),
                    )
                    .unwrap(),
                    source.ingested_at,
                )
                .unwrap(),
                settlement,
            )
        }
        .unwrap();
        let lsn = Lsn(previous_lsn.raw() + 1);
        let published = commit_space_derivation(txn, &replacement, keys, lsn).unwrap();
        let repeated =
            commit_space_derivation(db.statement_write_txn().unwrap(), &replacement, keys, lsn)
                .unwrap();
        assert_eq!(
            repeated.outcome(),
            &SpaceDerivationOutcome::ExactRepeat(*published.outcome().receipt())
        );
        assert_eq!(
            repeated.extraction_receipt(),
            published.extraction_receipt()
        );
        let after = db.read_txn().unwrap();
        let (_, current) = table
            .read(&after, memory, source.subject(), INVALID)
            .unwrap()
            .unwrap();
        assert_eq!(current.key(), key);
        assert_eq!(current.assertions().len(), candidates.len());
        assert!(current
            .assertions()
            .iter()
            .all(|row| row.links().is_empty()));
        assert_eq!(Some(current.receipt()), published.extraction_receipt());
        assert!(statements_citing_memory(&after, memory).unwrap().is_empty());
        assert!(relations_with_evidence(&after, scope, memory)
            .unwrap()
            .is_empty());
        for posting in postings {
            assert!(posting
                .time_for_source(&after, memory, |_| true)
                .unwrap()
                .is_none_or(|(assertion_id, _)| assertion_id.key() == key));
        }
        assert_eq!(
            table
                .read(&before, memory, source.subject(), INVALID)
                .unwrap()
                .unwrap()
                .1,
            previous
        );
    });
}

#[tokio::test]
async fn assertion_links_refuse_invalid_targets_without_dropping_evidence() {
    use AdmissionDisposition::Admitted;

    let script = Script::new().await;
    script.set(
        INVALID,
        &[("Élan", "person"), ("Rotor", "item")],
        invalid_rows,
    );
    script.set(OTHER, &[], |_| vec![clause(OTHER, "reported")]);
    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    let memory = encode(&mut client, INVALID, None).await;
    let response = settled(&mut client, &mut events, memory).await;
    let view = assertions(&response);
    let [parent, nested, _, self_link, cycle_link, cycle_content, missing_content] =
        view.assertions()
    else {
        panic!("{view:?}")
    };
    let key = parent.assertion_id.key();
    assert_eq!(key.memory_id(), memory);
    assert_eq!(nested.assertion_id, key.assertion_id(2));
    assert!(nested.nested);
    assert!(!cycle_link.nested);
    assert!(self_link.links().is_empty());
    let [restored] = cycle_content.roles() else {
        panic!("{cycle_content:?}");
    };
    assert_eq!(restored.slot, StructuralSlot::Content);
    assert_eq!(
        restored.value,
        AssertionValueView::Literal("the alarm sounded".into())
    );
    assert_eq!(
        restored.citation,
        Citation::Span(quote(INVALID, "the alarm sounded"))
    );
    assert!(missing_content.roles().is_empty());
    assert_eq!(
        parent.links(),
        [AssertionLinkView {
            kind: LinkKind::Supports,
            target: nested.assertion_id
        }]
    );
    assert_admission(
        view,
        &(1..=7)
            .map(|ordinal| Admitted(key.assertion_id(ordinal)))
            .collect::<Vec<_>>(),
    );
    let receipt = view.receipt.as_ref().unwrap();
    let AdmitReceiptView::Completed { diagnostics, .. } = &receipt.admit else {
        panic!("{receipt:?}")
    };
    let link_diagnostics = diagnostics
        .rows()
        .iter()
        .filter(|row| row.0.kind == AdmissionDiagnosticKind::InvalidFactLink)
        .map(|row| (row.0.ordinal, row.0.path.unwrap().to_string()))
        .collect::<Vec<_>>();
    assert_eq!(
        link_diagnostics,
        [
            (1, "facts[0].links[2].target".into()),
            (3, "facts[2].links[0].target".into()),
            (4, "facts[3].links[0].target".into()),
            (5, "facts[4].links[1].target".into()),
            (5, "facts[4].links[2].target".into()),
            (6, "facts[5].links[0].target".into()),
            (7, "facts[6].links[0].target".into()),
        ]
    );
    assert_eq!(assertions(&inspect(&mut client, memory).await), view);
    client.create_space(OTHER_SPACE, SUBJECT).await;
    let upload = brain_metadata::api_keys::bits::SCHEMA_UPLOAD;
    let token = server.mint_with_may_act(
        "link-schema-fixture",
        *uuid::Uuid::now_v7().as_bytes(),
        brain_metadata::api_keys::bits::ACT_AS | upload,
        vec![OTHER_SPACE.namespace.into()],
    );
    let mut schema_client = support_derived::Client::connect_with_token(&server, &token).await;
    let mut act_as = OTHER_SPACE.act_as(SUBJECT).unwrap();
    act_as.grant = upload;
    let (_, response) = schema_client
        .call(RequestBody::SchemaUpload(SchemaUploadRequest {
            schema_document: include_str!("fixtures/assertion-invariants.brain").into(),
            dry_run: false,
            act_as: Some(act_as),
            scope: SchemaScope::Space,
        }))
        .await;
    let ResponseBody::SchemaUpload(uploaded) = response else {
        panic!("{response:?}")
    };
    assert!(uploaded.validation_errors.is_empty(), "{uploaded:?}");

    let mut other_events = support_derived::Subscription::open(&server, OTHER_SPACE).await;
    let other = client.encode(OTHER_SPACE, SUBJECT, OTHER).await;
    other_events.wait_for_extraction(&[other.memory_id]).await;
    let other_memory = MemoryId::from_raw(other.memory_id);
    let ResponseBody::MemoryInspect(other_response) =
        support_assertions::inspect_in(&mut client, OTHER_SPACE, other_memory).await
    else {
        panic!("the other space must have its own live target");
    };
    let [other_target] = assertions(&other_response).assertions() else {
        panic!("{other_response:?}")
    };
    assert_ne!(other_target.assertion_id.memory_id(), memory);
    assert_hidden(&mut client, SPACE, other_memory).await;
    let other_id = other_target.assertion_id;
    server.stop().await;
    assert_scoped_replacement(dir.path(), memory, other_id, view);
}

#[tokio::test]
async fn a_rejected_fact_does_not_drop_its_reporting_chain_or_hide_its_orphan() {
    const TEXT: &str = "Vem arrived. Lee told Vem the pump stopped. The vendor changed the seal. Vem suspected a leak.";
    let script = Script::new().await;
    script.set(TEXT, &[], |_| {
        let mut report = clause("Lee told Vem the pump stopped", "told");
        report["id"] = json!("report");
        report["roles"] = json!([
            {"role": "recipient", "quote": "Vem", "description": null},
            {"role": "content", "quote": "the pump", "description": null}
        ]);
        report["links"] = json!([
            {"relation": "content", "target": "stoppage"},
            {"relation": "reason", "target": "rejected"},
            {"relation": "whether", "target": "stoppage"}
        ]);
        let mut stoppage = reported("the pump stopped", "stopped", "Lee");
        stoppage["id"] = json!("stoppage");
        stoppage["links"] = json!([
            {"relation": "content_of", "target": "report"},
            {"relation": "supports", "target": "rejected"}
        ]);
        let mut rejected = clause("The vendor changed the missing valve", "changed");
        rejected["id"] = json!("rejected");
        let mut orphan = clause("Vem suspected a leak", "suspected");
        orphan["links"] = json!([{"relation": "content_of", "target": "rejected"}]);
        vec![report, stoppage, rejected, orphan]
    });
    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    let memory = encode(&mut client, TEXT, None).await;
    let response = settled(&mut client, &mut events, memory).await;
    let view = assertions(&response);
    let [report, stoppage, orphan] = view.assertions() else {
        panic!("{view:?}");
    };
    assert!(!report.nested);
    assert!(stoppage.nested);
    assert!(!orphan.nested);
    assert_eq!(
        report
            .roles()
            .iter()
            .filter(|filler| {
                filler.slot == StructuralSlot::Content
                    && filler.value == AssertionValueView::Assertion(stoppage.assertion_id)
            })
            .count(),
        2
    );
    let inside = TEXT.find("Vem the pump").unwrap() as u32;
    assert!(report.roles().iter().any(|filler| {
        filler.slot == StructuralSlot::Recipient
            && matches!(filler.citation, Citation::Span(span) if span.start() == inside)
    }));
    assert!(stoppage.links().is_empty());
    assert_admission(
        view,
        &[
            AdmissionDisposition::Admitted(report.assertion_id),
            AdmissionDisposition::Admitted(stoppage.assertion_id),
            AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(
                ComposeReason::QuoteNotFound,
            )),
            AdmissionDisposition::Admitted(orphan.assertion_id),
        ],
    );
    let AdmitReceiptView::Completed { diagnostics, .. } = &view.receipt.as_ref().unwrap().admit
    else {
        panic!("{view:?}");
    };
    assert_eq!(
        diagnostics
            .rows()
            .iter()
            .filter(|row| row.0.kind == AdmissionDiagnosticKind::InvalidFactLink)
            .map(|row| (row.0.ordinal, row.0.path.unwrap().to_string()))
            .collect::<Vec<_>>(),
        [
            (1, "facts[0].links[1].target".into()),
            (2, "facts[1].links[1].target".into()),
            (4, "facts[3].links[0].target".into()),
        ]
    );
    server.stop().await;
}

struct CompleteReceipt;

impl ReceiptProjection for CompleteReceipt {
    type Rows<T> = brain_protocol::ops::assertion_read::InspectPage<T>;
    type Error = brain_protocol::ops::assertion_read::AssertionReadError;

    fn counted<T, U: serde::Serialize>(
        &mut self,
        _collection: brain_protocol::ops::assertion_read::InspectCollection,
        rows: &[T],
        total: u32,
        project: impl FnMut(&T) -> U,
    ) -> Result<Self::Rows<U>, Self::Error> {
        Self::Rows::new(rows.iter().map(project).collect(), total, None)
    }
}
