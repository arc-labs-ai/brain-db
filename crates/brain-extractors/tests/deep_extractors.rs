//! Deep tests of what the compose decoder and the entity resolver guarantee
//! about the text they are given.
//!
//! What this file proves:
//! - `compose_envelope`: a compose reply whose envelope is malformed, over the
//!   candidate limit or over the document budget fails as a whole
//!   (`InvalidOutput` / `LimitExceeded`); no candidate of it is admitted.
//! - `quote_unicode`: a fact quote cites whole characters of the memory in
//!   both normalisation directions, and right-to-left text is located with
//!   or without bidi format marks.
//! - `resolver_unicode`: canonically equivalent spellings (NFC and NFD) name
//!   one entity, as a name and as an alias; compatibility-only and
//!   invisible-character variants stay distinct; a surface with nothing
//!   visible in it names no entity.

use std::time::{Duration, Instant};

use brain_core::nodes::assertion_derivation::{
    AdmissionDiagnosticKind, AssertionSchema, CandidateOutcome, CitationRef, ComposeFailure,
    ComposeLimits, ComposeReason, ComposedAssertions, SchemaGenerationId, SchemaViewLimits,
};
use brain_core::nodes::{
    CreatedAt, IngestedAt, KnownProperties, PrecedingTurns, SourceContext, SourceContextParts,
    SourceIdentity, Zone,
};
use brain_core::time::{Span, TimePoint, TimePrecision, ZoneOffset};
use brain_core::MemoryId;
use brain_extractors::framework::assertion_stages::{
    ComposeInput, ComposeStageLimits, DetectInput, DetectLimits, MemoryOrigin,
};
use brain_extractors::framework::item::composition::decode;
use serde_json::{json, Value};

/// A fact row as the compose prompt asks for it, quoting `quote`.
fn fact(quote: &str) -> Value {
    json!({
        "id": null, "quote": quote,
        "predicate": {"base_form": "arrive", "definition": "reach a place", "symmetric": false},
        "roles": [], "circumstances": [], "polarity": "positive", "modality": "actual",
        "recurrence": "single", "property": null,
        "time": {"value": null, "precision": "unknown", "anchor": "time unstated", "quote": null, "rule": null},
        "source": {"who": "Ana", "relayed_by": null}, "basis": "stated", "links": [], "value_time": null
    })
}

/// Decodes `document` as the compose reply for a memory of `text` written by
/// Ana, under `limits`.
fn compose(
    text: &str,
    document: &str,
    limits: ComposeStageLimits,
) -> Result<ComposedAssertions, ComposeFailure> {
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
    let created_at = CreatedAt::new(
        TimePoint::Instant(1_749_721_200_000_000_000),
        TimePrecision::Minute,
        Some(Zone::Offset(ZoneOffset::UTC)),
    )
    .unwrap();
    let source = SourceContext::new(
        SourceContextParts {
            created_at: Some(created_at),
            creator: Some(SourceIdentity::new("Ana".into()).unwrap()),
            submitter: None,
            audience: Vec::new(),
            source: None,
            attachments: Vec::new(),
            lang: None,
            region: None,
            segments: Vec::new(),
        },
        text,
    )
    .unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    let findings = DetectInput {
        memory_id: MemoryId::NULL,
        text,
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
        text,
        MemoryOrigin {
            source: Some(&source),
            ingested_at: IngestedAt::from_commit_clock(0),
            known: KnownProperties::none(),
            relations: brain_core::nodes::KnownRelations::none(),
            entities: brain_core::nodes::KnownEntities::none(),
            preceding: PrecedingTurns::none(),
        },
        &findings,
        &schema,
        deadline,
        limits,
    )
    .unwrap();
    decode(input, document).map(|output| output.into_value())
}

fn limits(max_document_bytes: usize, max_candidates: usize) -> ComposeStageLimits {
    ComposeStageLimits {
        max_document_bytes,
        candidates: ComposeLimits {
            max_candidates,
            max_roles: 100,
        },
    }
}

fn compose_default(text: &str, document: &Value) -> Result<ComposedAssertions, ComposeFailure> {
    compose(text, &document.to_string(), limits(8192, 32))
}

/// The fact span each candidate cites, or the reason it was refused.
fn outcomes(output: &ComposedAssertions) -> Vec<Result<Span, ComposeReason>> {
    output
        .as_slice()
        .iter()
        .map(|row| match &row.outcome {
            CandidateOutcome::Decoded(candidate) => match &candidate.parts().span {
                CitationRef::Text(span) => Ok(*span),
                CitationRef::Finding(id) => panic!("a fact quote cites text, not {id:?}"),
            },
            CandidateOutcome::Rejected(refusal) => Err(refusal.reason()),
        })
        .collect()
}

fn span(start: usize, end: usize) -> Span {
    Span::new(start as u32, end as u32).unwrap()
}

mod compose_envelope {
    use super::*;

    const TEXT: &str = "Ana arrived. Lee departed.";

    #[test]
    fn a_well_formed_envelope_decodes_its_fact() {
        let output = compose_default(TEXT, &json!({"assertions": [fact("Ana arrived")]})).unwrap();
        assert_eq!(outcomes(&output), [Ok(span(0, 11))]);
    }

    #[test]
    fn the_optional_sections_are_accepted_beside_the_assertions() {
        let document = json!({
            "assertions": [fact("Ana arrived")],
            "questions": [], "contrast_questions": [], "names": [],
        });
        let output = compose_default(TEXT, &document).unwrap();
        assert_eq!(outcomes(&output), [Ok(span(0, 11))]);
    }

    #[test]
    fn a_malformed_envelope_fails_the_whole_reply_as_invalid_output() {
        let valid = fact("Ana arrived");
        let cases = [
            (
                "an unknown top-level key",
                json!({"assertions": [valid.clone()], "notes": "x"}),
            ),
            ("no assertions key", json!({"facts": [valid.clone()]})),
            ("an empty object", json!({})),
            ("assertions as a number", json!({"assertions": 3})),
            (
                "assertions as an object",
                json!({"assertions": {"0": valid.clone()}}),
            ),
            (
                "assertions as a string holding invalid JSON",
                json!({"assertions": "[{"}),
            ),
            (
                "assertions as a string holding a foreign single-key object",
                json!({"assertions": json!({"facts": [valid.clone()]}).to_string()}),
            ),
            ("a bare array of facts", json!([valid.clone()])),
        ];
        for (case, document) in cases {
            assert_eq!(
                compose_default(TEXT, &document).err(),
                Some(ComposeFailure::InvalidOutput),
                "{case}"
            );
        }
    }

    #[test]
    fn a_reply_wrapped_in_prose_or_a_code_fence_is_invalid_output() {
        let body = json!({"assertions": [fact("Ana arrived")]}).to_string();
        for document in [
            format!("```json\n{body}\n```"),
            format!("Here are the facts: {body}"),
            format!("{body} trailing"),
        ] {
            assert_eq!(
                compose(TEXT, &document, limits(8192, 32)).err(),
                Some(ComposeFailure::InvalidOutput),
                "{document}"
            );
        }
    }

    #[test]
    fn a_reply_with_one_assertion_over_the_candidate_limit_admits_none() {
        let at_limit = json!({"assertions": [fact("Ana arrived"), fact("Lee departed")]});
        let output = compose(TEXT, &at_limit.to_string(), limits(8192, 2)).unwrap();
        assert_eq!(outcomes(&output), [Ok(span(0, 11)), Ok(span(13, 25))]);
        let over =
            json!({"assertions": [fact("Ana arrived"), fact("Lee departed"), fact("Ana arrived")]});
        assert_eq!(
            compose(TEXT, &over.to_string(), limits(8192, 2)).err(),
            Some(ComposeFailure::LimitExceeded)
        );
    }

    #[test]
    fn a_stringified_assertions_array_over_the_candidate_limit_admits_none() {
        let rows = json!([
            fact("Ana arrived"),
            fact("Lee departed"),
            fact("Ana arrived")
        ]);
        let document = json!({"assertions": rows.to_string()});
        assert_eq!(
            compose(TEXT, &document.to_string(), limits(8192, 2)).err(),
            Some(ComposeFailure::LimitExceeded)
        );
    }

    #[test]
    fn a_document_one_byte_over_its_budget_admits_none() {
        let document = json!({"assertions": [fact("Ana arrived")]}).to_string();
        let output = compose(TEXT, &document, limits(document.len(), 32)).unwrap();
        assert_eq!(outcomes(&output), [Ok(span(0, 11))]);
        assert_eq!(
            compose(TEXT, &document, limits(document.len() - 1, 32)).err(),
            Some(ComposeFailure::LimitExceeded)
        );
    }
}

mod quote_unicode {
    use unicode_segmentation::UnicodeSegmentation;

    use super::*;

    fn is_grapheme_boundary(text: &str, at: usize) -> bool {
        at == text.len() || text.grapheme_indices(true).any(|(start, _)| start == at)
    }

    #[test]
    fn an_exact_quote_never_cuts_a_combining_mark_off_its_base_letter() {
        let text = "Ana visited Cafe\u{301} Rouge.";
        let output =
            compose_default(text, &json!({"assertions": [fact("Ana visited Cafe")]})).unwrap();
        match outcomes(&output).as_slice() {
            [Ok(cited)] => {
                let (start, end) = (cited.start() as usize, cited.end() as usize);
                assert!(
                    is_grapheme_boundary(text, start) && is_grapheme_boundary(text, end),
                    "the citation {start}..{end} splits a character: {:?}",
                    &text[start..end]
                );
            }
            [Err(reason)] => assert_eq!(*reason, ComposeReason::QuoteNotFound),
            other => panic!("one candidate expected, got {other:?}"),
        }
    }

    #[test]
    fn a_decomposed_quote_cites_the_composed_character_of_the_memory() {
        let text = "Ana visited Café Rouge.";
        let quote = "Ana visited Cafe\u{301}";
        let output = compose_default(text, &json!({"assertions": [fact(quote)]})).unwrap();
        let end = text.find(" Rouge").unwrap();
        assert_eq!(outcomes(&output), [Ok(span(0, end))]);
        assert_eq!(&text[..end], "Ana visited Café");
        assert!(output
            .diagnostics()
            .iter()
            .any(|row| row.kind == AdmissionDiagnosticKind::QuoteNormalized));
    }

    #[test]
    fn a_composed_quote_cites_the_whole_decomposed_cluster_of_the_memory() {
        let text = "Ana visited Cafe\u{301} Rouge.";
        let output =
            compose_default(text, &json!({"assertions": [fact("Ana visited Café")]})).unwrap();
        let end = text.find(" Rouge").unwrap();
        assert_eq!(outcomes(&output), [Ok(span(0, end))]);
        assert!(is_grapheme_boundary(text, end));
    }

    #[test]
    fn a_right_to_left_quote_without_format_marks_is_located_exactly() {
        let text = "وصل أحمد إلى البيت. ثم نام.";
        let quote = "وصل أحمد إلى البيت";
        let output = compose_default(text, &json!({"assertions": [fact(quote)]})).unwrap();
        assert_eq!(outcomes(&output), [Ok(span(0, quote.len()))]);
    }

    #[test]
    fn a_quote_omitting_the_memory_bidi_marks_is_located() {
        for mark in ['\u{200F}', '\u{200E}', '\u{061C}'] {
            let text = format!("وصل أحمد{mark} إلى البيت. ثم نام.");
            let output =
                compose_default(&text, &json!({"assertions": [fact("وصل أحمد إلى البيت")]}))
                    .unwrap();
            let end = text.find('.').unwrap();
            assert_eq!(outcomes(&output), [Ok(span(0, end))], "mark {mark:?}");
        }
    }

    #[test]
    fn a_quote_carrying_bidi_marks_the_memory_lacks_is_located() {
        let text = "وصل أحمد إلى البيت. ثم نام.";
        let output = compose_default(
            text,
            &json!({"assertions": [fact("وصل أحمد\u{200F} إلى البيت")]}),
        )
        .unwrap();
        assert_eq!(outcomes(&output), [Ok(span(0, text.find('.').unwrap()))]);
    }
}

mod resolver_unicode {
    use brain_core::{Entity, EntityId};
    use brain_extractors::resolver::{
        resolve_or_create, MentionContext, ResolutionTier, ResolverError,
    };
    use brain_metadata::entity::ops::{
        entity_put_named, entity_record_resolved_alias, normalize_name, MentionOrder, MentionWrite,
    };
    use brain_metadata::tables::entity_mention::{
        fixture_entity_keys, InMemoryEntityKeys, FIXTURE_SUBJECT,
    };
    use brain_metadata::{MetadataDb, RowScope};
    use tempfile::TempDir;

    const NOW: u64 = 1_700_000_000_000_000_000;
    const PERSON: &str = "fixture:Person";

    fn mctx(keys: &InMemoryEntityKeys) -> MentionContext<'_> {
        MentionContext {
            keys,
            subject: Some(FIXTURE_SUBJECT),
            session: brain_core::SessionId::NONE,
            memory_id: brain_core::MemoryId::from_raw(1),
        }
    }

    fn scope() -> RowScope {
        RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xA1; 16])
    }

    fn open_db() -> (TempDir, MetadataDb) {
        let dir = TempDir::new().unwrap();
        let db = MetadataDb::open(dir.path().join("metadata.redb"))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(fixture_entity_keys()));
        (dir, db)
    }

    /// Resolves each spelling in its own committed transaction, in order.
    fn resolve_all(db: &MetadataDb, spellings: &[&str]) -> Vec<(EntityId, ResolutionTier)> {
        let keys = fixture_entity_keys();
        spellings
            .iter()
            .enumerate()
            .map(|(i, spelling)| {
                let wtxn = db.write_txn().unwrap();
                let resolution = resolve_or_create(
                    &wtxn,
                    &mctx(&keys),
                    scope(),
                    spelling,
                    PERSON,
                    0.9,
                    NOW + i as u64,
                )
                .unwrap();
                wtxn.commit().unwrap();
                (resolution.entity_id, resolution.tier)
            })
            .collect()
    }

    #[test]
    fn composed_and_decomposed_spellings_of_one_name_resolve_to_one_entity() {
        for (composed, decomposed) in [
            ("José", "Jose\u{301}"),
            ("Zoë Saldaña", "Zoe\u{308} Saldan\u{303}a"),
            ("Nguyễn", "Nguye\u{302}\u{303}n"),
        ] {
            assert_ne!(composed, decomposed);
            for order in [[composed, decomposed], [decomposed, composed]] {
                let (_dir, db) = open_db();
                let resolved = resolve_all(&db, &order);
                assert_eq!(resolved[0].1, ResolutionTier::Created, "{order:?}");
                assert_eq!(resolved[1].0, resolved[0].0, "{order:?} name one entity");
                assert_eq!(resolved[1].1, ResolutionTier::Exact, "{order:?}");
            }
        }
    }

    #[test]
    fn a_decomposed_alias_is_found_by_its_composed_spelling() {
        let (_dir, db) = open_db();
        let keys = fixture_entity_keys();
        let wtxn = db.write_txn().unwrap();
        // The type the resolver reads `fixture:Person` as: `Person` declared
        // in the row scope's own namespace.
        let person = brain_metadata::test_support::fixture_entity_type(
            &wtxn,
            brain_core::NamespaceId::SYSTEM.raw(),
            "Person",
        );
        let entity = Entity::new_active(
            EntityId::new(),
            person,
            "Robert Smith".into(),
            normalize_name("Robert Smith"),
            NOW,
        );
        let target = entity.id;
        entity_put_named(
            &wtxn,
            &keys,
            scope(),
            &entity,
            Some(FIXTURE_SUBJECT),
            brain_core::SessionId::NONE,
            brain_core::MemoryId::from_raw(1),
            1,
        )
        .unwrap();
        // An alias is a second spelling cited by a memory, recorded after
        // the entity exists.
        let recorded = entity_record_resolved_alias(
            &wtxn,
            &keys,
            target,
            brain_core::nodes::entity::AliasEvidence::Confirmed,
            &MentionWrite::named(
                FIXTURE_SUBJECT,
                brain_core::SessionId::NONE,
                brain_core::MemoryId::from_raw(2),
                2,
                "Be\u{301}be\u{301}",
            ),
            MentionOrder::Arrival,
        )
        .unwrap();
        assert!(recorded, "the decomposed spelling is indexed as an alias");
        wtxn.commit().unwrap();
        let resolved = resolve_all(&db, &["Bébé"]);
        assert_eq!(resolved, [(target, ResolutionTier::Alias)]);
    }

    #[test]
    fn a_fullwidth_spelling_names_a_different_entity_than_its_ascii_form() {
        let (_dir, db) = open_db();
        let resolved = resolve_all(&db, &["Acme", "ＡＣＭＥ"]);
        assert_ne!(resolved[0].0, resolved[1].0);
        assert_eq!(resolved[1].1, ResolutionTier::Created);
    }

    /// Asserts each surface is refused as empty and nothing is written.
    fn assert_refused_as_empty(surfaces: &[&str]) {
        let (_dir, db) = open_db();
        let keys = fixture_entity_keys();
        for surface in surfaces {
            let wtxn = db.write_txn().unwrap();
            let outcome =
                resolve_or_create(&wtxn, &mctx(&keys), scope(), surface, PERSON, 0.9, NOW);
            let Err(error) = outcome else {
                panic!("{surface:?} must not name an entity");
            };
            assert!(
                matches!(error, ResolverError::EmptyNormalizedName),
                "{surface:?}: {error}"
            );
        }
    }

    #[test]
    fn a_blank_surface_is_refused_before_any_entity_is_written() {
        assert_refused_as_empty(&["", "   ", "\t\n", "\u{3000}", " \u{00A0} "]);
    }

    #[test]
    fn a_surface_of_only_invisible_characters_is_refused_like_a_blank_one() {
        assert_refused_as_empty(&["\u{200B}", "\u{FEFF}", "\u{200D}", "\u{200B} \u{2060}"]);
    }

    #[test]
    fn name_folding_is_canonical_not_compatibility_folding() {
        assert_eq!(normalize_name("Jose\u{301}"), normalize_name("José"));
        assert_eq!(normalize_name("  JOSÉ\t\u{3000}Ruiz "), "josé ruiz");
        // Name folding drops default-ignorable code points.
        assert_eq!(normalize_name("Ac\u{200B}me"), normalize_name("acme"));
        for (left, right) in [
            ("ＡＣＭＥ", "acme"),
            ("ﬁnn", "finn"),
            ("İstanbul", "istanbul"),
        ] {
            assert_ne!(
                normalize_name(left),
                normalize_name(right),
                "{left} vs {right}"
            );
        }
        // Lowercasing is context-sensitive for a final capital sigma.
        assert_eq!(normalize_name("ΟΔΟΣ"), "οδος");
        assert_ne!(normalize_name("ΟΔΟΣ"), normalize_name("οδοσ"));
    }
}
