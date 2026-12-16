#![cfg(target_os = "linux")]

use std::path::Path;

use brain_core::nodes::assertion_derivation::{
    AdmissionDiagnostic, AdmissionDiagnosticKind, AdmissionDisposition, AdmissionReason,
    ComposeReason,
};
use brain_core::nodes::relation::GenericRelationSlot;
use brain_core::nodes::{
    AssertionKind, Citation, CreatedAt, PredicateResolution, SourceContext, SourceContextParts,
    StructuralSlot, Zone,
};
use brain_core::time::{CivilDateTime, TimePoint, TimePrecision};
use brain_core::{EntityId, MemoryId};
use brain_metadata::entity::ops::OPEN_ASSERTION_ENTITY_TYPE;
use brain_metadata::relation::ops::{
    relation_get, relation_list_from, relations_with_evidence, RelationListFilter,
};
use brain_metadata::statement::list::statements_citing_memory;
use brain_metadata::tables::memory::MEMORIES_TABLE;
use brain_metadata::{
    bounded_source_documents, read_derived_search_document, AssertionProjection,
    GenerationKeyState, GenerationRootKeys, MetadataDb, RowScope,
};
use brain_protocol::ops::assertion_read::{
    AdmissionDiagnosticView, AdmitReceiptView, AssertionFallbackView, AssertionInspectRow,
    AssertionValueView, ComposeReceiptView, CreatedAtView,
};
use brain_server::config;
use brain_storage::SpaceIdentity;
use redb::{ReadTransaction, ReadableTable};
use serde_json::{json, Value};

#[allow(dead_code)]
mod support_assertions;
mod support_derived;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

use support_assertions::{
    assertions, candidate, declared_candidate, encode, entity_finding, keystore, literal, quote,
    relations_from, settled, Script, SPACE,
};
use support_derived::{active_records, namespace_paths};

const PART_OF: &str = "assertions:part_of";
const PART_OF_ALIAS: &str = "is a constituent of";

fn clause(source: &str, text: &str, base: &str) -> Value {
    let mut row = candidate(source, base, AssertionKind::State);
    row["text"] = json!(text);
    row["span"] = json!(quote(source, text));
    row
}

#[tokio::test]
async fn admission_preserves_three_fallback_levels() {
    const DECLARED: &str = "Rotor R4 is a constituent of Pump P7.";
    const OPEN: &str = "Module K9 relayed Alert A6 to Dock D2 during calibration.";
    const RESIDUAL: &str = "Beacon B3 — remarkable resilience!";
    const TEXT: &str = concat!(
        "Rotor R4 is a constituent of Pump P7. ",
        "Module K9 relayed Alert A6 to Dock D2 during calibration. ",
        "Beacon B3 — remarkable resilience!"
    );
    const SENSE: &str = "pass a signal to another endpoint";

    let script = Script::new().await;
    script.set(
        TEXT,
        &[
            ("Rotor R4", "item"),
            ("Pump P7", "item"),
            ("Module K9", "thing"),
            ("Alert A6", "thing"),
            ("Dock D2", "thing"),
            ("Beacon B3", "thing"),
        ],
        |prompt| {
            let mut declared = declared_candidate(
                prompt,
                PART_OF,
                PART_OF_ALIAS,
                AssertionKind::State,
                &[
                    ("part", entity_finding(prompt, "Rotor R4")),
                    ("whole", entity_finding(prompt, "Pump P7")),
                ],
            );
            declared["text"] = json!(DECLARED);
            declared["span"] = json!(quote(TEXT, DECLARED));

            let mut open = clause(TEXT, OPEN, "relayed");
            open["kind"] = json!("event");
            open["predicate"]["base_form"] = json!("relay");
            open["predicate"]["definition"] = json!(SENSE);
            open["roles"] = json!([
                {"slot": "subject", "value": entity_finding(prompt, "Module K9")},
                {"slot": "object", "value": entity_finding(prompt, "Alert A6")},
                {"slot": "recipient", "value": entity_finding(prompt, "Dock D2")}
            ]);
            open["circumstances"] = json!([
                {"slot": "condition", "value": literal(TEXT, "during calibration")}
            ]);

            let mut residual = clause(TEXT, RESIDUAL, "resilience");
            residual["predicate"] = Value::Null;
            residual["roles"] = json!([
                {"slot": "subject", "value": entity_finding(prompt, "Beacon B3")}
            ]);
            vec![declared, open, residual]
        },
    );
    let created_at = CreatedAt::new(
        TimePoint::Civil(CivilDateTime::new(2026, 4, 9, 12, 10, 0, 0).unwrap()),
        TimePrecision::Minute,
        Some(Zone::Floating),
    )
    .unwrap();
    let context = SourceContext::new(
        SourceContextParts {
            created_at: Some(created_at.clone()),
            creator: None,
            submitter: None,
            audience: vec![],
            source: None,
            attachments: vec![],
            lang: None,
            region: None,
            segments: vec![],
        },
        TEXT,
    )
    .unwrap();

    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    let memory = encode(&mut client, TEXT, Some(context)).await;
    let inspected = settled(&mut client, &mut events, memory).await;
    let view = assertions(&inspected);
    let [declared, open, residual] = view.assertions() else {
        panic!("expected all three fallback levels: {view:?}");
    };
    let receipt = view.receipt.as_ref().unwrap();
    assert_eq!(view.assertions.total(), 3);
    for (row, expected) in [(declared, DECLARED), (open, OPEN), (residual, RESIDUAL)] {
        assert_eq!(row.schema_generation_id, receipt.schema_generation_id);
        assert_eq!(
            row.assertion_id.generation(),
            declared.assertion_id.generation()
        );
        assert_eq!(row.text.as_ref(), expected);
        assert_eq!(row.span, quote(TEXT, expected));
    }

    assert_eq!(declared.fallback, AssertionFallbackView::Declared);
    assert!(matches!(
        declared.predicate.as_ref().unwrap().resolution,
        PredicateResolution::Declared(_)
    ));
    let [part, whole] = declared.roles() else {
        panic!("expected the two declared fillers: {declared:?}");
    };
    assert_eq!(
        (part.slot, part.schema_role.as_deref()),
        (StructuralSlot::Subject, Some("part"))
    );
    assert_eq!(
        (whole.slot, whole.schema_role.as_deref()),
        (StructuralSlot::Object, Some("whole"))
    );
    let rotor = client.extracted_entity(SPACE, "Rotor R4").await.0;
    let pump = client.extracted_entity(SPACE, "Pump P7").await.0;
    let edges = relations_from(&mut client, rotor, PART_OF).await;
    let [edge] = edges.as_slice() else {
        panic!("expected one declared edge: {edges:?}");
    };
    assert_eq!(edge.identity.relation_type, PART_OF);
    assert_eq!((edge.from_entity, edge.to_entity), (rotor, pump));

    assert_eq!(open.fallback, AssertionFallbackView::Open);
    let predicate = open.predicate.as_ref().unwrap();
    assert_eq!(predicate.resolution, PredicateResolution::Open);
    assert_eq!(predicate.base_form.as_ref(), "relay");
    assert_eq!(predicate.definition.as_ref(), SENSE);
    assert_eq!(predicate.text, None);
    assert_eq!(predicate.span, None);
    assert_eq!(open.roles().len(), 3);
    let mut endpoints = Vec::new();
    for (role, (slot, name)) in open.roles().iter().zip([
        (StructuralSlot::Subject, "Module K9"),
        (StructuralSlot::Object, "Alert A6"),
        (StructuralSlot::Recipient, "Dock D2"),
    ]) {
        let (id, type_id) = client.extracted_entity(SPACE, name).await;
        assert_eq!(type_id, OPEN_ASSERTION_ENTITY_TYPE.raw(), "{name}");
        let id = EntityId::from_bytes(id);
        assert_eq!(role.slot, slot);
        assert_eq!(role.schema_role, None);
        assert_eq!(role.citation, Citation::Span(quote(TEXT, name)));
        assert_eq!(
            role.value,
            AssertionValueView::Entity {
                id,
                text: Some(name.into())
            }
        );
        endpoints.push(id);
    }
    let condition = open
        .circumstances()
        .iter()
        .find(|field| field.slot == StructuralSlot::Condition)
        .expect("literal condition");
    assert_eq!(condition.slot, StructuralSlot::Condition);
    assert_eq!(
        condition.citation,
        Citation::Span(quote(TEXT, "during calibration"))
    );
    assert_eq!(
        condition.value,
        AssertionValueView::Literal("during calibration".into())
    );

    assert_eq!(
        residual.fallback,
        AssertionFallbackView::Unstructured {
            created_at: Some(CreatedAtView::from(&created_at)),
        }
    );
    assert_eq!(residual.predicate, None);
    assert!(residual.circumstances().is_empty());
    let [about, content] = residual.roles() else {
        panic!("expected about and content: {residual:?}");
    };
    assert_eq!(about.slot, StructuralSlot::About);
    let (beacon, type_id) = client.extracted_entity(SPACE, "Beacon B3").await;
    assert_eq!(type_id, OPEN_ASSERTION_ENTITY_TYPE.raw());
    let beacon = EntityId::from_bytes(beacon);
    assert_eq!(
        about.value,
        AssertionValueView::Entity {
            id: beacon,
            text: Some("Beacon B3".into())
        }
    );
    assert_eq!(about.citation, Citation::Span(quote(TEXT, "Beacon B3")));
    assert_eq!(content.slot, StructuralSlot::Content);
    assert_eq!(content.citation, Citation::Span(residual.span));
    assert_eq!(content.value, AssertionValueView::Literal(RESIDUAL.into()));
    let resolved = client.resolve(SPACE, "remarkable resilience", 0).await;
    assert!(resolved.candidate_ids.is_empty(), "{resolved:?}");
    assert_eq!(resolved.resolved_entity, [0; 16]);
    server.stop().await;

    let (identity, records) = active_records(dir.path(), SPACE, None);
    let db = MetadataDb::open(records).unwrap();
    let txn = db.read_txn().unwrap();
    let scope = RowScope::new(memory.namespace(), identity.space());
    let filter = RelationListFilter {
        relation_type: None,
        current_only: true,
        limit: 0,
    };
    let mut linked = Vec::new();
    for edge in relation_list_from(&txn, scope, endpoints[0], &filter).unwrap() {
        let label = edge
            .open_label
            .as_ref()
            .expect("an open sense labels its edges");
        assert_eq!(edge.from_entity, endpoints[0]);
        assert_eq!(label.text, predicate.base_form.as_ref());
        assert_eq!(label.definition, predicate.definition.as_ref());
        assert_eq!(
            AssertionProjection::Relation(edge.id)
                .sources(&txn, &edge.evidence, 8)
                .unwrap(),
            vec![(memory, open.assertion_id)]
        );
        linked.push((label.role.as_ref().unwrap().slot(), edge.to_entity));
    }
    assert_eq!(linked.len(), 2);
    assert!(linked.contains(&(GenericRelationSlot::Object, endpoints[1])));
    assert!(linked.contains(&(GenericRelationSlot::Recipient, endpoints[2])));
    // The declared edge and the open assertion's two labelled relations.
    assert_eq!(
        relations_with_evidence(&txn, scope, memory).unwrap().len(),
        3
    );
    // The declared fact and the open fact each project a statement.
    assert_eq!(statements_citing_memory(&txn, memory).unwrap().len(), 2);
    assert_search_document(dir.path(), identity, &txn, memory, TEXT, residual);
}

fn assert_search_document(
    path: &Path,
    identity: SpaceIdentity,
    txn: &ReadTransaction,
    memory: MemoryId,
    source: &str,
    row: &AssertionInspectRow,
) {
    let namespaces = namespace_paths(path, SPACE.namespace, None);
    let sources = keystore(path);
    let (_, mut custody, ring) = sources
        .open_generation_custody_existing(&namespaces)
        .unwrap()
        .into_parts();
    let roots = GenerationRootKeys::new(identity, &mut custody, &ring).unwrap();
    let GenerationKeyState::Live(root) = roots.lookup_existing().unwrap() else {
        panic!("fixture generation must be live");
    };
    let keys = roots.entity_keys(root.binding()).unwrap();
    let subject = txn
        .open_table(MEMORIES_TABLE)
        .unwrap()
        .get(memory.to_be_bytes())
        .unwrap()
        .unwrap()
        .value()
        .subject();
    let scope = RowScope::new(memory.namespace(), identity.space());
    let (ids, more) = bounded_source_documents(txn, scope, memory, 8).unwrap();
    assert!(!more);
    let mut matching = ids.into_iter().filter(|id| {
        AssertionProjection::Document(*id)
            .time_for_source(txn, memory, |_| true)
            .unwrap()
            .is_some_and(|(id, _)| id == row.assertion_id)
    });
    let id = matching
        .next()
        .expect("unstructured assertion's search document");
    assert!(matching.next().is_none());
    let document = read_derived_search_document(txn, identity, scope, memory, id, subject, &keys)
        .unwrap()
        .unwrap();
    assert_eq!(document.text(), row.text.as_ref());
    assert_eq!(document.span().text(source), Some(row.text.as_ref()));
    assert!(document.facts().is_empty());
}

#[tokio::test]
async fn fallback_uses_typed_diagnostics() {
    const TEXT: &str = "Rotor R4 is a constituent of Pump P7 and Frame F2; report uncertainty.";

    let script = Script::new().await;
    script.set(
        TEXT,
        &[
            ("Rotor R4", "item"),
            ("Pump P7", "item"),
            ("Frame F2", "item"),
        ],
        |prompt| {
            let part = entity_finding(prompt, "Rotor R4");
            let whole = entity_finding(prompt, "Pump P7");
            let declared = |whole: Value| {
                declared_candidate(
                    prompt,
                    PART_OF,
                    PART_OF_ALIAS,
                    AssertionKind::State,
                    &[("part", part.clone()), ("whole", whole)],
                )
            };

            let wrong_value = declared(literal(TEXT, "uncertainty"));
            let mut duplicate_whole = declared(whole.clone());
            duplicate_whole["roles"]
                .as_array_mut()
                .unwrap()
                .push(json!({
                    "slot": "object", "value": entity_finding(prompt, "Frame F2")
                }));
            let mut residual = declared(whole.clone());
            residual["predicate"] = Value::Null;
            let mut invalid_evidence = declared(whole.clone());
            invalid_evidence["text"] = json!("Rotor R4 is a constituent of Beacon B3");
            let mut invalid_source = declared(whole.clone());
            invalid_source["attribution"] = json!([{"agent": {"literal": ""}}]);
            let mut invalid_predicate = declared(whole);
            invalid_predicate["predicate"]["base_form"] = json!("");
            vec![
                wrong_value,
                duplicate_whole,
                residual,
                invalid_evidence,
                invalid_source,
                invalid_predicate,
            ]
        },
    );

    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    let memory = encode(&mut client, TEXT, None).await;
    let inspected = settled(&mut client, &mut events, memory).await;
    let view = assertions(&inspected);
    let [wrong_value, duplicate_whole, residual] = view.assertions() else {
        panic!("expected only the three safely retained rows: {view:?}");
    };
    let receipt = view.receipt.as_ref().unwrap();
    for row in [wrong_value, duplicate_whole] {
        assert_eq!(row.fallback, AssertionFallbackView::Open);
        assert_eq!(
            row.predicate.as_ref().unwrap().resolution,
            PredicateResolution::Open
        );
        assert!(row.roles().iter().all(|role| role.schema_role.is_none()));
    }
    assert_eq!(
        wrong_value.roles()[1].value,
        AssertionValueView::Literal("uncertainty".into())
    );
    assert_eq!(
        duplicate_whole
            .roles()
            .iter()
            .filter(|role| role.slot == StructuralSlot::Object)
            .count(),
        2
    );
    assert_eq!(
        residual.fallback,
        AssertionFallbackView::Unstructured { created_at: None }
    );
    assert_eq!(residual.predicate, None);

    let ComposeReceiptView::Completed {
        outcomes: compose, ..
    } = &receipt.compose
    else {
        panic!("expected the compose dispositions: {receipt:?}");
    };
    let AdmitReceiptView::Completed {
        outcomes,
        diagnostics,
        downgrades,
    } = &receipt.admit
    else {
        panic!("expected the admission dispositions: {receipt:?}");
    };
    assert_eq!(compose.total(), 6);
    assert_eq!(outcomes.total(), 6);
    let expected = [
        (
            None,
            AdmissionDisposition::Admitted(wrong_value.assertion_id),
        ),
        (
            None,
            AdmissionDisposition::Admitted(duplicate_whole.assertion_id),
        ),
        (None, AdmissionDisposition::Admitted(residual.assertion_id)),
        (
            Some(ComposeReason::QuoteNotFound),
            AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(
                ComposeReason::QuoteNotFound,
            )),
        ),
        (
            Some(ComposeReason::InvalidSource),
            AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(
                ComposeReason::InvalidSource,
            )),
        ),
        (
            Some(ComposeReason::InvalidPredicate),
            AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(
                ComposeReason::InvalidPredicate,
            )),
        ),
    ];
    assert_eq!(compose.rows().len(), expected.len());
    assert_eq!(outcomes.rows().len(), expected.len());
    for (ordinal, ((compose, admit), (compose_result, admit_result))) in
        (1..).zip(compose.rows().iter().zip(outcomes.rows()).zip(expected))
    {
        assert_eq!(compose.ordinal, ordinal);
        assert_eq!(admit.ordinal, ordinal);
        assert_eq!(
            compose.outcome.refusal().map(|refusal| refusal.reason()),
            compose_result
        );
        assert_eq!(admit.disposition, admit_result);
    }
    assert_eq!(
        diagnostics.rows(),
        &[
            AdmissionDiagnosticView(AdmissionDiagnostic {
                ordinal: 1,
                kind: AdmissionDiagnosticKind::DeclaredValueMismatch,
                path: None,
            }),
            AdmissionDiagnosticView(AdmissionDiagnostic {
                ordinal: 2,
                kind: AdmissionDiagnosticKind::DeclaredRoleMismatch,
                path: None,
            }),
        ]
    );
    assert!(downgrades.rows().is_empty());
    server.stop().await;

    let (identity, records) = active_records(dir.path(), SPACE, None);
    let db = MetadataDb::open(records).unwrap();
    let txn = db.read_txn().unwrap();
    let scope = RowScope::new(memory.namespace(), identity.space());
    // A declaration that does not fit projects nothing under its type: every
    // relation the open fallbacks project is a labelled `related_to`.
    for id in relations_with_evidence(&txn, scope, memory).unwrap() {
        let relation = relation_get(&txn, id).unwrap().unwrap();
        assert!(relation.open_label.is_some(), "{relation:?}");
    }
}
