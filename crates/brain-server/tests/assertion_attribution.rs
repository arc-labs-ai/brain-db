#![cfg(target_os = "linux")]

use brain_core::nodes::{
    AttributionAgent, AttributionBasis, AudienceMember, Citation, Polarity, SegmentSource, Source,
    SourceContext, SourceContextParts, SourceIdentity, StructuralSlot,
};
use brain_metadata::{bounded_source_documents, AssertionProjection, MetadataDb, RowScope};
use brain_protocol::ops::assertion_read::{
    AssertionInspectRow, AssertionValueView, AttributionView, QuestionView,
};
use brain_server::config;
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
use support_assertions::{assertions, encode, quote, settled, Script, SPACE};

const CREATOR: &str = "Amina";
const SUBMITTER: &str = "Ivo";
const PRIMARY_AUDIENCE: &str = "Mei";
const SECONDARY_AUDIENCE: &str = "Noor";

fn identity(name: &str) -> SourceIdentity {
    SourceIdentity::new(name.into()).unwrap()
}

fn forwarded_source(text: &str, segment: Option<SegmentSource>) -> SourceContext {
    SourceContext::new(
        SourceContextParts {
            created_at: None,
            creator: Some(identity(CREATOR)),
            submitter: Some(identity(SUBMITTER)),
            audience: vec![
                AudienceMember {
                    agent: identity(SECONDARY_AUDIENCE),
                    primary: false,
                },
                AudienceMember {
                    agent: identity(PRIMARY_AUDIENCE),
                    primary: true,
                },
            ],
            source: Some(Source {
                id: Some("maintenance-log-83".into()),
                title: None,
                part_of: None,
            }),
            attachments: vec![],
            lang: Some("en".into()),
            region: None,
            segments: segment.into_iter().collect(),
        },
        text,
    )
    .unwrap()
}

#[tokio::test]
async fn attribution_preserves_origin_to_creator_order() {
    const TEXT: &str =
        "Sofia saw the válvula fail. The maintenance log recorded it, Mei relayed it, and Amina wrote it down.";
    let script = Script::new().await;
    script.set(TEXT, &[], |_| {
        let mut claim = quote_fact(TEXT, "fail", "Sofia");
        claim["source"]["relayed_by"] = json!(["maintenance log", PRIMARY_AUDIENCE, CREATOR]);
        let mut inference = claim.clone();
        inference["basis"] = json!("inferred");
        vec![claim, inference]
    });
    let context = forwarded_source(
        TEXT,
        Some(SegmentSource::new(
            quote(TEXT, "Sofia saw the válvula fail"),
            None,
            Some(identity("Sofia")),
        )),
    );

    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    let memory = encode(&mut client, TEXT, Some(context.clone())).await;
    let inspected = settled(&mut client, &mut events, memory).await;
    assert_eq!(
        inspected
            .source_context
            .as_ref()
            .unwrap()
            .validate(TEXT)
            .unwrap(),
        context
    );
    let [claim, inference] = assertions(&inspected).assertions() else {
        panic!(
            "expected a stated and inferred claim: {:?}",
            assertions(&inspected)
        );
    };
    for (row, basis) in [
        (claim, AttributionBasis::Stated),
        (inference, AttributionBasis::Inferred),
    ] {
        assert_cited_text(row, TEXT, TEXT);
        let expected = [
            (AttributionAgent::SegmentCreator, basis, "Sofia"),
            (
                AttributionAgent::Literal("maintenance log".into()),
                AttributionBasis::Reported,
                "maintenance log",
            ),
            (
                AttributionAgent::Audience,
                AttributionBasis::Reported,
                PRIMARY_AUDIENCE,
            ),
            (
                AttributionAgent::Creator,
                AttributionBasis::Reported,
                CREATOR,
            ),
        ]
        .map(|(agent, basis, text)| AttributionView {
            agent,
            basis,
            span: Some(quote(TEXT, text)),
        });
        assert_eq!(row.attribution(), expected.as_slice());
    }
    server.stop().await;
}

const QUESTIONS: &str =
    "I did not ask you whether the bypass opened. I asked you which valve did not close.";
const WHETHER_PARENT: &str = "I did not ask you whether the bypass opened";
const WHETHER_CONTENT: &str = "the bypass opened";
const WHICH_PARENT: &str = "I asked you which valve did not close";
const WHICH_CONTENT: &str = "which valve did not close";

fn question_parent(text: &str, predicate: &str, target: &str, relation: &str) -> Value {
    let mut row = quote_fact(text, predicate, CREATOR);
    row["roles"] = json!([
        {"role": "subject", "value": CREATOR},
        {"role": "recipient", "value": PRIMARY_AUDIENCE}
    ]);
    row["links"] = json!([{"relation": relation, "target": target}]);
    row
}

#[tokio::test]
async fn questions_remain_nested() {
    let script = Script::new().await;
    script.set(QUESTIONS, &[], |_| {
        let mut whether = question_parent(WHETHER_PARENT, "ask", "bypass-open", "whether");
        whether["polarity"] = json!("negative");
        let mut opened = quote_fact(WHETHER_CONTENT, "opened", CREATOR);
        opened["id"] = json!("bypass-open");
        opened["roles"] = json!([{"role": "subject", "quote": "the bypass", "description": null}]);

        let which = question_parent(WHICH_PARENT, "asked", "valve-close", "which_subject");
        let mut closed = quote_fact(WHICH_CONTENT, "close", CREATOR);
        closed["id"] = json!("valve-close");
        closed["polarity"] = json!("negative");
        vec![whether, opened, which, closed]
    });
    let context = forwarded_source(QUESTIONS, None);
    let dir = tempfile::tempdir().unwrap();
    let (server, mut client, mut events) = script.start(dir.path()).await;
    let memory = encode(&mut client, QUESTIONS, Some(context.clone())).await;
    let inspected = settled(&mut client, &mut events, memory).await;
    assert_eq!(
        inspected
            .source_context
            .as_ref()
            .unwrap()
            .validate(QUESTIONS)
            .unwrap(),
        context
    );
    let creator = client.extracted_entity(SPACE, CREATOR).await.0;
    let recipient = client.extracted_entity(SPACE, PRIMARY_AUDIENCE).await.0;
    assert_ne!(creator, recipient);

    let view = assertions(&inspected);
    let [whether, opened, which, closed] = view.assertions() else {
        panic!("expected both question parents and their propositions: {view:?}");
    };
    assert!(view.assertions.next().is_none());
    for (row, text, polarity, nested) in [
        (whether, WHETHER_PARENT, Polarity::Negative, false),
        (opened, WHETHER_CONTENT, Polarity::Positive, true),
        (which, WHICH_PARENT, Polarity::Positive, false),
        (closed, WHICH_CONTENT, Polarity::Negative, true),
    ] {
        assert_cited_text(row, QUESTIONS, text);
        assert_eq!((row.polarity, row.nested), (polarity, nested), "{text}");
    }
    let [bypass] = opened.roles() else {
        panic!("expected the cited bypass subject: {opened:?}");
    };
    assert_eq!(bypass.slot, StructuralSlot::Subject);
    assert_eq!(
        bypass.value,
        AssertionValueView::Literal("the bypass".into())
    );
    assert_eq!(
        bypass.citation,
        Citation::Span(quote(QUESTIONS, "the bypass"))
    );
    assert!(closed
        .roles()
        .iter()
        .all(|role| role.slot != StructuralSlot::Subject));

    for (parent, proposition, question) in [
        (whether, opened, QuestionView::Whether),
        (which, closed, QuestionView::Which(StructuralSlot::Subject)),
    ] {
        let content = parent
            .roles()
            .iter()
            .find(|role| role.slot == StructuralSlot::Content)
            .unwrap();
        assert_eq!(content.question, Some(question));
        assert_eq!(
            content.value,
            AssertionValueView::Assertion(proposition.assertion_id)
        );
        assert_eq!(content.citation, Citation::Span(proposition.span));

        for (slot, citation, agent) in [
            (StructuralSlot::Subject, Citation::Creator, creator),
            (
                StructuralSlot::Recipient,
                Citation::PrimaryAudience,
                recipient,
            ),
        ] {
            let role = parent
                .roles()
                .iter()
                .find(|role| role.slot == slot)
                .unwrap();
            assert_eq!(role.citation, citation);
            assert!(
                matches!(role.value, AssertionValueView::Entity { id, .. } if id.to_bytes() == agent),
                "{role:?}"
            );
        }
    }
    server.stop().await;

    let (space, records) = support_derived::active_records(dir.path(), SPACE, None);
    let db = MetadataDb::open(records).unwrap();
    let txn = db.read_txn().unwrap();
    let scope = RowScope::new(memory.namespace(), space.space());
    let (documents, more) = bounded_source_documents(&txn, scope, memory, 8).unwrap();
    assert!(!more);
    let mut document_assertions = documents
        .into_iter()
        .map(|document| {
            AssertionProjection::Document(document)
                .time_for_source(&txn, memory, |_| true)
                .unwrap()
                .expect("a document must identify its assertion")
                .0
                .ordinal()
        })
        .collect::<Vec<_>>();
    document_assertions.sort_unstable();
    assert_eq!(
        document_assertions,
        [whether.assertion_id.ordinal(), which.assertion_id.ordinal()]
    );
    for row in view.assertions() {
        let occurrence = AssertionProjection::Occurrence(row.assertion_id)
            .time_for_source(&txn, memory, |_| true)
            .unwrap();
        assert_eq!(
            occurrence.map(|(id, _)| id),
            (!row.nested).then_some(row.assertion_id),
            "{}",
            row.text
        );
    }
}

fn assert_cited_text(row: &AssertionInspectRow, source: &str, expected: &str) {
    assert_eq!(row.text.as_ref(), expected);
    assert_eq!(row.span, quote(source, expected));
    assert_eq!(row.span.slice(source).unwrap(), expected);
}
