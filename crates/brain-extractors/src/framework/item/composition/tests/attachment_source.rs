use brain_core::nodes::assertion_derivation::{CandidateAttribution, CandidateAttributionAgent};
use brain_core::nodes::Attachment;

use super::*;

/// One fact by the composer, held by `who` and quoting `quote`.
fn held_fact(quote: &str, who: &str) -> Value {
    let mut row = fact(quote);
    row["predicate"] = json!({"base_form": "show", "definition": "depict", "symmetric": false});
    row["source"] = json!({"who": who, "relayed_by": null});
    row
}

/// Composes `text` written by Nate with `descriptions` attached, over the
/// memory's derivation text; returns the composition and that text.
fn compose_shared(
    text: &str,
    descriptions: &[&str],
    document: Value,
) -> (ComposedAssertions, String) {
    let schema = AssertionSchema::new(
        SchemaGenerationId::from_bytes([9; 32]),
        Box::default(),
        Box::default(),
        SchemaViewLimits {
            max_entries: 8,
            max_text_bytes: 512,
        },
    )
    .unwrap();
    let source = SourceContext::new(
        SourceContextParts {
            created_at: None,
            creator: Some(
                brain_core::nodes::source_context::SourceIdentity::new("Nate".into()).unwrap(),
            ),
            submitter: None,
            audience: Vec::new(),
            source: None,
            attachments: descriptions
                .iter()
                .map(|text| Attachment {
                    text: (*text).into(),
                    media_type: "image/jpeg".into(),
                })
                .collect(),
            lang: None,
            region: None,
            segments: Vec::new(),
        },
        text,
    )
    .unwrap();
    let derived = source.derivation_text(text).into_owned();
    let deadline = Instant::now() + Duration::from_secs(30);
    let findings = DetectInput {
        memory_id: MemoryId::NULL,
        text: &derived,
        schema: &schema,
        deadline,
        limits: DetectLimits {
            max_group_windows: 1,
            max_findings: 1,
        },
    }
    .complete(Vec::new())
    .unwrap();
    let input = ComposeInput::new(
        &derived,
        crate::framework::assertion_stages::MemoryOrigin {
            source: Some(&source),
            ingested_at: brain_core::nodes::IngestedAt::from_commit_clock(0),
            known: brain_core::nodes::KnownProperties::none(),
            preceding: brain_core::nodes::PrecedingTurns::none(),
        },
        &findings,
        &schema,
        deadline,
        ComposeStageLimits {
            max_document_bytes: 8192,
            candidates: ComposeLimits {
                max_candidates: 32,
                max_roles: 100,
            },
        },
    )
    .unwrap();
    let composed = decode(input, &document.to_string()).unwrap().into_value();
    (composed, derived)
}

fn only_fact(output: &ComposedAssertions) -> &AssertionCandidateParts {
    assert!(rejections(output).is_empty(), "{:?}", rejections(output));
    let [row] = output.as_slice() else {
        panic!("one fact expected")
    };
    let CandidateOutcome::Decoded(candidate) = &row.outcome else {
        panic!("decoded fact expected")
    };
    candidate.parts()
}

fn quoted<'t>(parts: &AssertionCandidateParts, text: &'t str) -> &'t str {
    let CitationRef::Text(span) = parts.span else {
        panic!("text citation expected")
    };
    span.slice(text).unwrap()
}

fn shared_by_creator() -> Vec<CandidateAttribution> {
    vec![CandidateAttribution {
        agent: CandidateAttributionAgent::Source(CandidateSourceRole::Creator),
        basis: AttributionBasis::Shared,
        span: None,
    }]
}

#[test]
fn a_fact_shown_only_in_a_photo_caption_is_extracted_as_shared_by_the_author() {
    let text = "Look what I got!";
    let (output, derived) = compose_shared(
        text,
        &["a photo of a red bicycle"],
        json!({"assertions": [held_fact("a red bicycle", "Nate")]}),
    );
    let parts = only_fact(&output);
    assert_eq!(quoted(parts, &derived), "a red bicycle");
    let CitationRef::Text(span) = parts.span else {
        panic!()
    };
    assert!(span.start() as usize > text.len());
    assert_eq!(parts.attribution, shared_by_creator());
}

#[test]
fn an_attachment_fact_is_shared_whoever_the_composer_names_as_its_speaker() {
    let (output, _) = compose_shared(
        "Results attached.",
        &["MRI report: partial tear of the left ACL"],
        json!({"assertions": [held_fact("partial tear of the left ACL", "radiologist")]}),
    );
    assert_eq!(only_fact(&output).attribution, shared_by_creator());
}

#[test]
fn the_authors_own_words_beside_a_caption_stay_stated() {
    let text = "I bought a bike today.";
    let (output, derived) = compose_shared(
        text,
        &["a photo of a red bicycle"],
        json!({"assertions": [held_fact("I bought a bike today", "Nate")]}),
    );
    let parts = only_fact(&output);
    assert_eq!(quoted(parts, &derived), "I bought a bike today");
    assert!(parts
        .attribution
        .iter()
        .all(|step| step.basis == AttributionBasis::Stated));
}

#[test]
fn a_memory_without_attachments_composes_over_its_stored_text_alone() {
    let text = "I bought a bike today.";
    let (output, derived) = compose_shared(
        text,
        &[],
        json!({"assertions": [held_fact("I bought a bike today", "Nate")]}),
    );
    assert_eq!(derived, text);
    let parts = only_fact(&output);
    assert_eq!(quoted(parts, &derived), "I bought a bike today");
    assert!(parts
        .attribution
        .iter()
        .all(|step| step.basis == AttributionBasis::Stated));
}
