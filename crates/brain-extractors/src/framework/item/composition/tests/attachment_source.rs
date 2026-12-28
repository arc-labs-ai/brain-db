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

/// Composes the author's `text` with `descriptions` attached, over the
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
                brain_core::nodes::source_context::SourceIdentity::new("author".into()).unwrap(),
            ),
            submitter: None,
            audience: Vec::new(),
            source: None,
            attachments: descriptions
                .iter()
                .enumerate()
                .map(|(index, text)| Attachment {
                    text: (*text).into(),
                    media_type: ["image/jpeg", "text/plain", "audio/ogg"][index % 3].into(),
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
            relations: brain_core::nodes::KnownRelations::none(),
            entities: brain_core::nodes::KnownEntities::none(),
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
        &["a sketch of a red bicycle"],
        json!({"assertions": [held_fact("a red bicycle", "author")]}),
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
        &["a sketch of a red bicycle"],
        json!({"assertions": [held_fact("I bought a bike today", "author")]}),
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
        json!({"assertions": [held_fact("I bought a bike today", "author")]}),
    );
    assert_eq!(derived, text);
    let parts = only_fact(&output);
    assert_eq!(quoted(parts, &derived), "I bought a bike today");
    assert!(parts
        .attribution
        .iter()
        .all(|step| step.basis == AttributionBasis::Stated));
}

#[test]
fn a_composed_fact_requires_one_source_fragment() {
    let (unsupported, _) = compose_shared(
        "Calibration ledger",
        &["  "],
        json!({"assertions": [held_fact("Qevora inspected a rotor", "author")]}),
    );
    assert_eq!(rejections(&unsupported), [ComposeReason::QuoteNotFound]);
    assert_eq!(unsupported.as_slice().len(), 1);

    for (count, predicate, definition, who, timing) in [
        (1, "verify", "check a reading", "AUTHOR", None),
        (
            2,
            "calibrate",
            "adjust a reference instrument",
            " author ",
            Some(("1968-02-03", "day")),
        ),
        (
            3,
            "archive",
            "file a reference reading",
            "Qevora",
            Some(("1967-04", "month")),
        ),
        (
            5,
            "record",
            "log an instrument reading",
            "desk operator",
            Some(("1966-05-01/1966-05-04", "unknown_within_range")),
        ),
    ] {
        let text = format!("record α{count} by {who}");
        let date = timing.map_or("date unresolved", |(value, _)| value);
        let descriptions: Vec<_> = (0..count)
            .map(|index| format!("reading β{index} {} {date}", "λ".repeat(index + 1)))
            .collect();
        let supplied: Vec<_> = descriptions.iter().map(String::as_str).collect();
        let across_record = format!("{text}\n\n{}", supplied[0]);
        let kept_quote = supplied[count - 1];
        let proposal = |quote: &str| {
            let mut row = held_fact(quote, who);
            row["predicate"] =
                json!({"base_form": predicate, "definition": definition, "symmetric": false});
            if let Some((value, precision)) = timing {
                row["time"] = json!({"value": value, "precision": precision, "anchor": null, "quote": value, "rule": null});
            }
            row
        };
        let mut proposals = vec![proposal(&across_record)];
        if let [first, second, ..] = supplied.as_slice() {
            proposals.push(proposal(&format!("{first} {second}")));
        }
        let rejected_count = proposals.len();
        proposals.push(proposal(kept_quote));
        let (output, derived) = compose_shared(&text, &supplied, json!({"assertions": proposals}));
        assert_eq!(output.as_slice().len(), rejected_count + 1);
        assert_eq!(
            rejections(&output),
            vec![ComposeReason::MalformedCitation; rejected_count],
            "{count} attachments"
        );
        for (index, rejected) in output.as_slice()[..rejected_count].iter().enumerate() {
            let CandidateOutcome::Rejected(refusal) = &rejected.outcome else {
                panic!("the synthetic quotation must be refused");
            };
            assert_eq!(refusal.path().to_string(), format!("facts[{index}].quote"));
        }
        let CandidateOutcome::Decoded(candidate) = &output.as_slice()[rejected_count].outcome
        else {
            panic!("the single-fragment fact must survive");
        };
        assert_eq!(quoted(candidate.parts(), &derived), kept_quote);
        assert_eq!(candidate.parts().attribution, shared_by_creator());
        assert_eq!(
            time_of(&output, rejected_count).value(),
            timing.map(|(value, _)| value)
        );
    }
}
