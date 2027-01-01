use brain_core::nodes::{Modality, Polarity};
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::ops::memory::{ExtractionCandidateDisposition, ExtractionCandidateView};
use brain_protocol::{
    encoded_len, AnswerShapeWire, Capped, ClaimCurrencyWire, ClaimKindWire, ClaimRelationWire,
    ClaimSourceWire, ClaimSources, ClaimValueWire, EntityRefWire, EvidenceBoundError, HitClaim,
    HitClaims, MatchedQuestion, MatchedQuestionSourceWire, MemberEvidenceWire, MemberRoleWire,
    MemoryKindWire, MemoryResult, OccurrenceQuote, PropertyCardinalityWire, RecallResponseFrame,
    RelationClassWire, RetrieverNameWire, SetMemberWire, SetOccurrenceWire, SetOccurrencesWire,
    SetReadingKindWire, SetReadingWire, SetSpanWire, SetTruncationWire, SetView, Sets,
    ShapeDispositionWire, MAX_HIT_CLAIMS, MAX_OCCURRENCE_QUOTE_BYTES,
};
use brain_protocol::{Known, MemoryLifecycleWire, MemoryPipelineWire, UnknownReason};
use brain_protocol::{
    PathAnchorWire, PathCompletionWire, PathDirectionWire, PathEdgeWire, PathMemoryWire,
    PathStopWire, PathView, Paths,
};
use ciborium::Value;

fn hit(memory_id: u128) -> MemoryResult {
    MemoryResult {
        attachments: Vec::new(),
        speaker: None,
        memory_id,
        text: "Velk keeps two ferrets.".into(),
        similarity_score: 0.5,
        confidence: 0.5,
        salience_now: 0.5,
        kind: MemoryKindWire::Episodic,
        space_id: [0x22; 16],
        session_id: 1,
        session_ordinal: None,
        lifecycle: MemoryLifecycleWire::Current,
        counts: Known::Unknown {
            reason: UnknownReason::Unavailable,
        },
        pipeline: MemoryPipelineWire::Unknown {
            reason: UnknownReason::Unavailable,
        },
        ingested_at: 1_700_000_000_000_000_000,
        edges: None,
        contributing_retrievers: vec![RetrieverNameWire::Lexical],
        claims: HitClaims::default(),
        matched_question: None,
        exchange: Vec::new(),
        fused_score: 0.0,
        rerank_score: None,
        salience_initial: 0.5,
        lsn: 1,
        flags: 0x1,
        consolidated_at_unix_nanos: None,
        created_at: None,
        promoted_assertion: None,
        edges_out_count: 0,
        edges_in_count: 0,
        graph: None,
    }
}

fn frame(memories: Vec<MemoryResult>, sets: Sets) -> RecallResponseFrame {
    RecallResponseFrame {
        event_result: None,
        checked_answer: None,
        shape: AnswerShapeWire::Passages,
        shape_disposition: ShapeDispositionWire::NotDeclared,
        empty_reason: None,
        emptied_by_state: None,
        cell: None,
        claims: Vec::new(),
        claims_next_cursor: Vec::new(),
        evidence_complete: true,
        relevance: brain_protocol::ops::memory::RecallRelevanceWire::Unjudged,
        premise: None,
        is_final: true,
        cumulative_count: memories.len() as u32,
        memories,
        sets,
        paths: Default::default(),
        estimated_remaining: None,
        trace: None,
        settled_through_lsn: 0,
        accepted_write_lsn: 0,
        degraded: None,
    }
}

fn decode_frame(bytes: &[u8]) -> RecallResponseFrame {
    match ResponseBody::decode(Opcode::RecallResp, bytes).expect("recall frame decodes") {
        ResponseBody::Recall(frame) => frame,
        other => panic!("expected a recall response, got {other:?}"),
    }
}

fn decode_error(bytes: &[u8]) -> String {
    ResponseBody::decode(Opcode::RecallResp, bytes)
        .expect_err("frame is refused")
        .to_string()
}

fn encode_value(value: &Value) -> Vec<u8> {
    let mut bytes = Vec::new();
    ciborium::into_writer(value, &mut bytes).expect("write CBOR");
    bytes
}

fn entity(byte: u8, name: &str, kind: &str) -> EntityRefWire {
    EntityRefWire {
        id: [byte; 16],
        name: Some(name.into()),
        kind: Some(kind.into()),
    }
}

fn sources(count: u32, memory_ids: &[u128]) -> ClaimSources {
    ClaimSources::new(
        count,
        Capped::first_of(memory_ids.iter().map(|&memory_id| ClaimSourceWire {
            memory_id,
            session_ordinal: Some(4),
        })),
    )
    .expect("sources match their count")
}

fn holding_claim() -> HitClaim {
    HitClaim {
        holder: Some(entity(0x01, "Velk", "person")),
        subject_text: "Velk".into(),
        relation: ClaimRelationWire {
            label: "holds".into(),
            class: RelationClassWire::Holding,
        },
        value: ClaimValueWire::Entity {
            entity: entity(0x02, "ferrets", "thing"),
            classes: Capped::new(vec!["ferret".into(), "pet".into()]).unwrap(),
        },
        polarity: Polarity::Positive,
        modality: Modality::Actual,
        kind: ClaimKindWire::State,
        event_at_unix_nanos: None,
        assertion_times: None,
        currency: ClaimCurrencyWire::Current,
        sources: sources(5, &[7, 8, 9]),
    }
}

fn claim_of_every_value() -> Vec<HitClaim> {
    let base = holding_claim();
    vec![
        base.clone(),
        HitClaim {
            holder: None,
            relation: ClaimRelationWire {
                label: "favorite genre".into(),
                class: RelationClassWire::Property(PropertyCardinalityWire::One),
            },
            value: ClaimValueWire::Literal {
                text: "drama".into(),
            },
            polarity: Polarity::Negative,
            currency: ClaimCurrencyWire::Superseded,
            sources: sources(1, &[7]),
            ..base.clone()
        },
        HitClaim {
            relation: ClaimRelationWire {
                label: "weighs".into(),
                class: RelationClassWire::Property(PropertyCardinalityWire::Many),
            },
            value: ClaimValueWire::Quantity {
                value: "2.5".into(),
                high: Some("3".into()),
                unit: Some("kg".into()),
            },
            modality: Modality::Intended,
            currency: ClaimCurrencyWire::Ended,
            ..base.clone()
        },
        HitClaim {
            relation: ClaimRelationWire {
                label: "won".into(),
                class: RelationClassWire::Declared,
            },
            value: ClaimValueWire::Time {
                stated: serde_json::from_str("\"2026-12-21\"").expect("stated time"),
            },
            kind: ClaimKindWire::Event,
            event_at_unix_nanos: None,
            assertion_times: Some(Capped::first_of([cited_month()])),
            currency: ClaimCurrencyWire::Contested,
            sources: sources(1, &[7 << 16]),
            ..base
        },
    ]
}

fn cited_month() -> brain_protocol::ops::statement::CitedAssertionTime {
    use brain_core::nodes::{
        assertion_derivation::{DerivationGeneration, DerivationKey},
        AssertionTimeAnchor, AssertionTimeAxis, AssertionTimeBound, AssertionTimeBounds,
        ProjectedAssertionTime,
    };
    use brain_core::time::{CivilDateTime, Span, TimePoint, TimePrecision};

    let date = |month| {
        AssertionTimeBound::Known(TimePoint::Civil(
            CivilDateTime::new(2040, month, 1, 0, 0, 0, 0).unwrap(),
        ))
    };
    brain_protocol::ops::statement::CitedAssertionTime {
        assertion_id: DerivationKey::new(
            brain_core::MemoryId::from_raw(7 << 16),
            DerivationGeneration::new(1).unwrap(),
        )
        .unwrap()
        .assertion_id(1),
        citation: Span::new(1, 4).unwrap(),
        time: ProjectedAssertionTime::Stated {
            axis: AssertionTimeAxis::Occurred,
            bounds: AssertionTimeBounds::new(date(1), date(2)).unwrap(),
            precision: TimePrecision::Month,
            approximate: false,
            anchor: AssertionTimeAnchor::Absolute,
        },
        recorded_at_unix_nanos: 6,
    }
}

fn occurrence(memory_id: u128) -> SetOccurrenceWire {
    SetOccurrenceWire {
        memory_id,
        session_ordinal: Some(2),
        at_unix_nanos: Some(1_700_000_000_000_000_000),
    }
}

fn member(occurrences: usize) -> SetMemberWire {
    SetMemberWire::new(
        holding_claim(),
        MemberRoleWire::Object,
        (0..occurrences as u128).map(occurrence).collect(),
        u32::try_from(occurrences).unwrap(),
        MemberEvidenceWire::Quote {
            memory_id: 0,
            text: OccurrenceQuote::new("The clinic stocks the infusion pump.".into()).unwrap(),
        },
    )
    .expect("a member quoting its first occurrence")
}

fn spans() -> Vec<SetSpanWire> {
    vec![
        SetSpanWire {
            readings: vec![SetReadingWire {
                label: "stocks".into(),
                kind: SetReadingKindWire::Relation,
            }],
            relaxed: false,
            occurrences: None,
        },
        SetSpanWire {
            readings: vec![SetReadingWire {
                label: "device".into(),
                kind: SetReadingKindWire::Class,
            }],
            relaxed: true,
            occurrences: None,
        },
    ]
}

fn set_of(
    members: usize,
    occurrences_each: usize,
    total: u32,
    truncation: Option<SetTruncationWire>,
) -> SetView {
    SetView::new(
        entity(0x01, "Clinic", "organization"),
        spans(),
        (0..members).map(|_| member(occurrences_each)).collect(),
        total,
        truncation,
    )
    .expect("set total agrees with its members")
}

/// Replaces `key` in the CBOR map at `path` (a chain of map keys and array
/// indices) with `value`.
fn put(payload: &mut Value, path: &[&str], key: &str, value: Value) {
    let mut node = payload;
    for step in path {
        node = match step.parse::<usize>() {
            Ok(index) => &mut node.as_array_mut().expect("array")[index],
            Err(_) => {
                &mut node
                    .as_map_mut()
                    .expect("map")
                    .iter_mut()
                    .find(|(name, _)| name.as_text() == Some(step))
                    .expect("key on path")
                    .1
            }
        };
    }
    let entry = node
        .as_map_mut()
        .expect("map")
        .iter_mut()
        .find(|(name, _)| name.as_text() == Some(key))
        .expect("key to replace");
    entry.1 = value;
}

/// The CBOR value at `path` (a chain of map keys and array indices).
fn at(payload: &Value, path: &[&str]) -> Value {
    let mut node = payload;
    for step in path {
        node = match step.parse::<usize>() {
            Ok(index) => &node.as_array().expect("array")[index],
            Err(_) => {
                &node
                    .as_map()
                    .expect("map")
                    .iter()
                    .find(|(name, _)| name.as_text() == Some(step))
                    .expect("key on path")
                    .1
            }
        };
    }
    node.clone()
}

fn payload(frame: RecallResponseFrame) -> Value {
    let bytes = ResponseBody::Recall(frame).encode();
    ciborium::from_reader(bytes.as_slice()).expect("read CBOR frame")
}

#[test]
fn recall_round_trips_claims_of_every_value_kind_and_a_hit_without_claims() {
    let expected = frame(
        vec![
            MemoryResult {
                contributing_retrievers: vec![
                    RetrieverNameWire::Lexical,
                    RetrieverNameWire::Statement,
                ],
                matched_question: Some(MatchedQuestion {
                    ordinal: 3,
                    source: MatchedQuestionSourceWire::Hyde,
                    text: "What pets does Velk have?".into(),
                    answer_range: brain_protocol::ops::memory::InspectTextRangeWire {
                        start: 0,
                        end: 22,
                    },
                }),
                claims: HitClaims::new(claim_of_every_value()).unwrap(),
                ..hit(7)
            },
            hit(8),
        ],
        Sets::default(),
    );
    let bytes = ResponseBody::Recall(expected.clone()).encode();

    assert_eq!(decode_frame(&bytes), expected);
}

#[test]
fn recall_round_trips_sets_and_omits_an_empty_set_list() {
    let sets = Sets::new(vec![
        set_of(3, 8, 3, None),
        set_of(2, 4, 40, Some(SetTruncationWire::Budget)),
        set_of(1, 1, 7, Some(SetTruncationWire::Deadline)),
    ]);
    let expected = frame(vec![hit(7)], sets);
    let bytes = ResponseBody::Recall(expected.clone()).encode();
    assert_eq!(decode_frame(&bytes), expected);

    let without = payload(frame(vec![hit(7)], Sets::default()));
    assert!(
        without
            .as_map()
            .unwrap()
            .iter()
            .all(|(key, _)| key.as_text() != Some("sets")),
        "an empty set list is omitted from the wire"
    );
    assert!(decode_frame(&encode_value(&without)).sets.is_empty());
}

#[test]
fn a_set_lists_any_number_of_members_and_occurrences_the_frame_carries() {
    let large = Sets::new(vec![set_of(200, 40, 200, None); 12]);
    let expected = frame(vec![hit(7)], large);
    let bytes = ResponseBody::Recall(expected.clone()).encode();
    assert_eq!(decode_frame(&bytes), expected);
}

#[test]
fn a_spans_occurrence_counts_round_trip_and_are_omitted_when_absent() {
    let counts = SetOccurrencesWire {
        occurrences: 3,
        open_ended: 1,
        possibly_restated: 1,
    };
    let mut counted = spans();
    counted[0].occurrences = Some(counts);
    let set = SetView::new(
        entity(0x01, "Clinic", "organization"),
        counted,
        vec![member(1)],
        1,
        None,
    )
    .unwrap();
    let expected = frame(vec![hit(7)], Sets::new(vec![set]));
    let bytes = ResponseBody::Recall(expected.clone()).encode();
    let decoded = decode_frame(&bytes);
    assert_eq!(decoded, expected);
    let occurrences: Vec<_> = decoded.sets[0]
        .spans()
        .iter()
        .map(|span| span.occurrences)
        .collect();
    assert_eq!(occurrences, vec![Some(counts), None]);
    let wire = payload(expected);
    let field = |map: &Value, name: &str| {
        map.as_map()
            .unwrap()
            .iter()
            .find(|(key, _)| key.as_text() == Some(name))
            .map(|(_, value)| value.clone())
    };
    let sets = field(&wire, "sets").unwrap();
    let spans = field(&sets.as_array().unwrap()[0], "spans").unwrap();
    let spans = spans.as_array().unwrap();
    assert!(field(&spans[0], "occurrences").is_some());
    assert!(
        field(&spans[1], "occurrences").is_none(),
        "absent counts are omitted"
    );
}

#[test]
fn recall_rejects_an_omitted_claims_key() {
    let mut payload = payload(frame(vec![hit(7)], Sets::default()));
    let hit_map = payload
        .as_map_mut()
        .unwrap()
        .iter_mut()
        .find(|(key, _)| key.as_text() == Some("memories"))
        .unwrap()
        .1
        .as_array_mut()
        .unwrap()[0]
        .as_map_mut()
        .unwrap();
    let index = hit_map
        .iter()
        .position(|(key, _)| key.as_text() == Some("claims"))
        .expect("claims key before omission");
    hit_map.remove(index);

    let error = decode_error(&encode_value(&payload));
    assert!(error.contains("claims"), "{error}");
}

#[test]
fn recall_refuses_a_hit_with_more_claims_than_the_cap() {
    let mut payload = payload(frame(
        vec![MemoryResult {
            claims: HitClaims::new(vec![holding_claim()]).unwrap(),
            ..hit(7)
        }],
        Sets::default(),
    ));
    let one = at(&payload, &["memories", "0", "claims", "0"]);
    put(
        &mut payload,
        &["memories", "0"],
        "claims",
        Value::Array(vec![one; MAX_HIT_CLAIMS + 1]),
    );

    let error = decode_error(&encode_value(&payload));
    assert!(error.contains("at most 6"), "{error}");
    assert_eq!(
        HitClaims::new(vec![holding_claim(); MAX_HIT_CLAIMS + 1]),
        Err(EvidenceBoundError::TooMany {
            limit: MAX_HIT_CLAIMS,
            count: MAX_HIT_CLAIMS + 1
        })
    );
}

#[test]
fn claim_sources_list_exactly_the_first_three_of_their_count() {
    assert_eq!(sources(9, &[1, 2, 3]).count(), 9);
    for (count, listed) in [
        (5_u32, &[1_u128, 2][..]),
        (1, &[]),
        (0, &[1]),
        (2, &[1, 2, 3]),
    ] {
        let first = Capped::first_of(listed.iter().map(|&memory_id| ClaimSourceWire {
            memory_id,
            session_ordinal: None,
        }));
        assert_eq!(
            ClaimSources::new(count, first),
            Err(EvidenceBoundError::SourcesMismatch {
                count,
                listed: listed.len()
            })
        );
    }

    let mut payload = payload(frame(
        vec![MemoryResult {
            claims: HitClaims::new(vec![holding_claim()]).unwrap(),
            ..hit(7)
        }],
        Sets::default(),
    ));
    put(
        &mut payload,
        &["memories", "0", "claims", "0", "sources"],
        "count",
        Value::Integer(2.into()),
    );
    let error = decode_error(&encode_value(&payload));
    assert!(error.contains("listed sources"), "{error}");
}

#[test]
fn a_set_total_must_cover_its_members_and_match_when_untruncated() {
    let members = || vec![member(1)];
    let holder = || entity(0x01, "Clinic", "organization");
    let budget = Some(SetTruncationWire::Budget);
    assert!(SetView::new(holder(), spans(), members(), 1, None).is_ok());
    assert!(SetView::new(holder(), spans(), members(), 9, budget).is_ok());
    for (total, truncation) in [(2, None), (0, None), (0, budget)] {
        assert_eq!(
            SetView::new(holder(), spans(), members(), total, truncation),
            Err(EvidenceBoundError::SetTotal {
                total,
                members: 1,
                truncated: truncation.is_some()
            })
        );
    }

    let mut payload = payload(frame(vec![hit(7)], Sets::new(vec![set_of(2, 1, 2, None)])));
    put(
        &mut payload,
        &["sets", "0"],
        "total",
        Value::Integer(3.into()),
    );
    let error = decode_error(&encode_value(&payload));
    assert!(error.contains("set total"), "{error}");
}

#[test]
fn a_member_counts_at_least_the_occurrences_it_lists_and_quotes_one_of_them() {
    let quote = |memory_id| MemberEvidenceWire::Quote {
        memory_id,
        text: OccurrenceQuote::new("stocked".into()).unwrap(),
    };
    let listed = || vec![occurrence(1), occurrence(2)];
    assert!(SetMemberWire::new(
        holding_claim(),
        MemberRoleWire::Subject,
        listed(),
        9,
        quote(2)
    )
    .is_ok());
    assert!(SetMemberWire::new(
        holding_claim(),
        MemberRoleWire::Object,
        listed(),
        2,
        MemberEvidenceWire::Hit { rank: 0 }
    )
    .is_ok());
    assert_eq!(
        SetMemberWire::new(
            holding_claim(),
            MemberRoleWire::Object,
            listed(),
            1,
            quote(1)
        ),
        Err(EvidenceBoundError::OccurrenceTotal {
            total: 1,
            listed: 2
        })
    );
    assert_eq!(
        SetMemberWire::new(
            holding_claim(),
            MemberRoleWire::Object,
            listed(),
            2,
            quote(3)
        ),
        Err(EvidenceBoundError::QuoteSource)
    );

    let mut payload = payload(frame(vec![hit(7)], Sets::new(vec![set_of(1, 2, 1, None)])));
    put(
        &mut payload,
        &["sets", "0", "members", "0"],
        "occurrence_total",
        Value::Integer(1.into()),
    );
    let error = decode_error(&encode_value(&payload));
    assert!(error.contains("occurrence total"), "{error}");
}

#[test]
fn an_occurrence_quote_is_at_most_160_bytes() {
    let long = "é".repeat(MAX_OCCURRENCE_QUOTE_BYTES);
    assert_eq!(
        OccurrenceQuote::new(long.clone()),
        Err(EvidenceBoundError::QuoteTooLong { bytes: long.len() })
    );
    let clipped = OccurrenceQuote::clipped(&long);
    assert_eq!(clipped.as_str().len(), MAX_OCCURRENCE_QUOTE_BYTES);
    assert_eq!(OccurrenceQuote::clipped("short").as_str(), "short");

    let mut payload = payload(frame(vec![hit(7)], Sets::new(vec![set_of(1, 1, 1, None)])));
    put(
        &mut payload,
        &["sets", "0", "members", "0", "evidence", "quote"],
        "text",
        Value::Text("x".repeat(MAX_OCCURRENCE_QUOTE_BYTES + 1)),
    );
    let error = decode_error(&encode_value(&payload));
    assert!(error.contains("quote"), "{error}");
}

#[test]
fn retriever_numeric_values_are_stable() {
    for (variant, expected_bytes) in [
        (RetrieverNameWire::Semantic, &[0x00][..]),
        (RetrieverNameWire::Lexical, &[0x01]),
        (RetrieverNameWire::Graph, &[0x02]),
        (RetrieverNameWire::Statement, &[0x03]),
    ] {
        let mut bytes = Vec::new();
        ciborium::into_writer(&variant, &mut bytes).expect("encode retriever");
        assert_eq!(bytes, expected_bytes, "wire value for {variant:?}");

        let decoded: RetrieverNameWire =
            ciborium::from_reader(bytes.as_slice()).expect("decode retriever");
        assert_eq!(decoded, variant);
    }
}

#[test]
fn retriever_decode_refuses_unknown_discriminants() {
    for bytes in [[0x18, 0xfe], [0x18, 0xff]] {
        assert!(ciborium::from_reader::<RetrieverNameWire, _>(&bytes[..]).is_err());
    }
}

fn path_edge(from: EntityRefWire, to: ClaimValueWire, memory_id: u128) -> PathEdgeWire {
    PathEdgeWire {
        evidence: brain_protocol::ops::memory::PathEdgeEvidenceWire::Claim {
            statement_id: [0x5a; 16],
        },
        relation: ClaimRelationWire {
            label: "prescribes".into(),
            class: RelationClassWire::Sense,
        },
        direction: PathDirectionWire::Forward,
        from,
        to,
        memories: Capped::new(vec![PathMemoryWire {
            memory_id,
            quote: Some(OccurrenceQuote::clipped(
                "Dr. Lena Brandt prescribes apixaban.",
            )),
        }])
        .unwrap(),
    }
}

fn chain_paths() -> Paths {
    let neria = entity(1, "Neria", "person");
    let brandt = entity(2, "Dr. Lena Brandt", "person");
    let anchor = PathAnchorWire {
        entity: neria.clone(),
        operand: 0,
        ambiguous: false,
    };
    let seen = path_edge(
        neria,
        ClaimValueWire::Entity {
            entity: brandt.clone(),
            classes: Capped::default(),
        },
        7,
    );
    let prescribes = path_edge(
        brandt,
        ClaimValueWire::Entity {
            entity: entity(3, "apixaban", "drug"),
            classes: Capped::default(),
        },
        8,
    );
    let complete = PathView::new(
        anchor.clone(),
        Capped::new(vec![seen.clone(), prescribes]).unwrap(),
        PathCompletionWire::Complete,
        0.4,
        0,
    )
    .unwrap();
    let partial = PathView::new(
        anchor,
        Capped::new(vec![seen]).unwrap(),
        PathCompletionWire::Partial {
            reached: 1,
            of: 2,
            stop: PathStopWire::NoEdge,
        },
        0.6,
        1,
    )
    .unwrap();
    Paths::new(Capped::new(vec![complete, partial]).unwrap()).unwrap()
}

#[test]
fn a_recall_evidence_id_refuses_anything_but_a_16_byte_string() {
    let mut expected = frame(
        vec![MemoryResult {
            claims: HitClaims::new(vec![holding_claim()]).unwrap(),
            ..hit(7)
        }],
        Sets::default(),
    );
    expected.paths = chain_paths();
    let bytes = ResponseBody::Recall(expected.clone()).encode();
    assert_eq!(decode_frame(&bytes), expected);
    let wire = payload(expected);

    let malformed_ids = || {
        [
            (
                "array of 16 integers",
                Value::Array(vec![Value::Integer(1.into()); 16]),
            ),
            ("15-byte string", Value::Bytes(vec![1; 15])),
            ("17-byte string", Value::Bytes(vec![1; 17])),
        ]
    };
    let cases: [(&str, &[&str], &str); 3] = [
        (
            "claim holder id",
            &["memories", "0", "claims", "0", "holder"],
            "id",
        ),
        (
            "path edge from id",
            &["paths", "0", "edges", "0", "from"],
            "id",
        ),
        (
            "path edge claim statement id",
            &["paths", "0", "edges", "0", "evidence", "claim"],
            "statement_id",
        ),
    ];
    for (case, path, key) in cases {
        let mut tampered = wire.clone();
        let id = at(&wire, &[path, &[key]].concat());
        assert_eq!(id.as_bytes().map(Vec::len), Some(16), "{case}");
        put(&mut tampered, path, key, id);
        assert_eq!(encode_value(&tampered), bytes, "{case}");

        for (shape, replacement) in malformed_ids() {
            put(&mut tampered, path, key, replacement);
            let tampered_bytes = encode_value(&tampered);
            assert!(
                ResponseBody::decode(Opcode::RecallResp, &tampered_bytes).is_err(),
                "{case} accepted {shape}"
            );
            let error = decode_error(&tampered_bytes);
            assert!(
                error.contains("16-byte CBOR byte string"),
                "{case} with {shape}: {error}"
            );
        }
    }

    let candidate = ExtractionCandidateView {
        candidate_id: [1; 16],
        disposition: ExtractionCandidateDisposition::Applied,
    };
    let mut bytes = Vec::new();
    ciborium::into_writer(&candidate, &mut bytes).expect("encode extraction candidate");
    let decoded: ExtractionCandidateView =
        ciborium::from_reader(bytes.as_slice()).expect("decode extraction candidate");
    assert_eq!(decoded, candidate);
    let mut wire: Value = ciborium::from_reader(bytes.as_slice()).expect("read candidate CBOR");
    let id = at(&wire, &["candidate_id"]);
    assert_eq!(id.as_bytes().map(Vec::len), Some(16), "candidate_id");
    put(&mut wire, &[], "candidate_id", id);
    assert_eq!(encode_value(&wire), bytes, "candidate_id");
    for (shape, replacement) in malformed_ids() {
        put(&mut wire, &[], "candidate_id", replacement);
        assert!(
            ciborium::from_reader::<ExtractionCandidateView, _>(encode_value(&wire).as_slice())
                .is_err(),
            "candidate_id accepted {shape}"
        );
    }
}

#[test]
fn recall_paths_round_trip_and_are_omitted_when_empty() {
    let mut expected = frame(vec![hit(7)], Sets::default());
    expected.paths = chain_paths();
    assert_eq!(
        expected.paths[0].answer(),
        Some(&ClaimValueWire::Entity {
            entity: entity(3, "apixaban", "drug"),
            classes: Capped::default(),
        }),
        "a complete path answers with its last edge's far end"
    );
    assert_eq!(
        expected.paths[1].answer(),
        None,
        "a partial path answers nothing"
    );
    let bytes = ResponseBody::Recall(expected.clone()).encode();
    assert_eq!(decode_frame(&bytes), expected);

    let without = payload(frame(vec![hit(7)], Sets::default()));
    assert!(
        without
            .as_map()
            .unwrap()
            .iter()
            .all(|(key, _)| key.as_text() != Some("paths")),
        "an empty path list is omitted from the wire"
    );
    assert!(decode_frame(&encode_value(&without)).paths.is_empty());
}

#[test]
fn a_path_whose_completion_disagrees_with_its_edges_is_refused() {
    let paths = chain_paths();
    let edges = paths[0].edges().to_vec();
    let anchor = paths[0].anchor().clone();
    let partial_claiming_more = PathView::new(
        anchor.clone(),
        Capped::new(edges.clone()).unwrap(),
        PathCompletionWire::Partial {
            reached: 1,
            of: 3,
            stop: PathStopWire::Deadline,
        },
        0.1,
        0,
    );
    assert_eq!(partial_claiming_more, Err(EvidenceBoundError::PathShape));
    let complete_without_edges = PathView::new(
        anchor,
        Capped::default(),
        PathCompletionWire::Complete,
        0.1,
        0,
    );
    assert_eq!(complete_without_edges, Err(EvidenceBoundError::PathShape));
    let partial_first = Paths::new(Capped::new(vec![paths[1].clone(), paths[0].clone()]).unwrap());
    assert_eq!(partial_first, Err(EvidenceBoundError::PathShape));

    let mut tampered = payload({
        let mut frame = frame(vec![hit(7)], Sets::default());
        frame.paths = chain_paths();
        frame
    });
    let paths_value = tampered
        .as_map_mut()
        .unwrap()
        .iter_mut()
        .find(|(key, _)| key.as_text() == Some("paths"))
        .unwrap();
    let first = &mut paths_value.1.as_array_mut().unwrap()[0];
    first
        .as_map_mut()
        .unwrap()
        .retain(|(key, _)| key.as_text() != Some("answer"));
    assert!(
        ResponseBody::decode(Opcode::RecallResp, &encode_value(&tampered)).is_err(),
        "a complete path without its answer is refused on decode"
    );
}

/// A generated set: its member count, each member's occurrence count and
/// quoted occurrence (or a page hit), and whether the deadline cut it.
fn generated_set(members: Vec<(usize, Option<usize>)>, unlisted: u32, deadline: bool) -> SetView {
    let listed: Vec<SetMemberWire> = members
        .iter()
        .enumerate()
        .map(|(index, (occurrences, quoted))| {
            let base = (index as u128) << 16;
            let evidence = match quoted {
                Some(at) => MemberEvidenceWire::Quote {
                    memory_id: base + (*at % occurrences) as u128,
                    text: OccurrenceQuote::new("quoted".into()).unwrap(),
                },
                None => MemberEvidenceWire::Hit { rank: 0 },
            };
            SetMemberWire::new(
                holding_claim(),
                MemberRoleWire::Object,
                (0..*occurrences as u128)
                    .map(|o| occurrence(base + o))
                    .collect(),
                *occurrences as u32,
                evidence,
            )
            .unwrap()
        })
        .collect();
    let total = listed.len() as u32 + if deadline { unlisted } else { 0 };
    SetView::new(
        entity(0x01, "Clinic", "organization"),
        spans(),
        listed,
        total,
        deadline.then_some(SetTruncationWire::Deadline),
    )
    .unwrap()
}

/// A budget too small for any set's reservation, 0 included, yields the
/// empty listing, which the frame omits from the wire: the response encodes
/// exactly as one that read no sets.
#[test]
fn a_budget_below_every_set_reservation_yields_sets_absent_from_the_wire() {
    let sets = vec![generated_set(vec![(2, Some(0))], 1, false)];
    for budget in [0, 1, 2] {
        let fitted = Sets::fitted(sets.clone(), budget);
        assert!(fitted.is_empty(), "budget {budget} kept a set");
        assert_eq!(
            ResponseBody::Recall(frame(vec![hit(7)], fitted)).encode(),
            ResponseBody::Recall(frame(vec![hit(7)], Sets::default())).encode(),
        );
    }
    assert!(Sets::fitted(Vec::new(), 0).is_empty());
}

/// A payload limit with room for the listing alone, but not its `sets` key,
/// still lists a short prefix, keeps the frame within the limit and reports
/// the listing cut.
#[test]
fn a_frame_fitted_at_the_exact_listing_budget_charges_the_sets_key() {
    let sets = vec![generated_set(vec![(2, Some(0)); 6], 0, false)];
    let open = encoded_len(&frame(vec![hit(7)], Sets::default()));
    let limit = open + encoded_len(&Sets::new(sets.clone()));
    let mut fitted = frame(vec![hit(7)], Sets::default());
    assert_eq!(
        fitted.fit_sets(sets.clone(), limit).short_holders(),
        &[[0x01; 16]]
    );
    assert!(encoded_len(&fitted) <= limit);
    assert_eq!(fitted.sets.len(), 1);
    assert!(encoded_len(&fitted.sets) < encoded_len(&Sets::new(sets)));
    assert_eq!(fitted.sets[0].truncation(), Some(SetTruncationWire::Budget));
    let bytes = ResponseBody::Recall(fitted.clone()).encode();
    assert_eq!(decode_frame(&bytes).sets, fitted.sets);
}

/// Whether `set` lists every member it counts, each with every occurrence.
fn listed_in_full(set: &SetView) -> bool {
    set.truncation().is_none()
        && set.members().len() as u32 == set.total()
        && set
            .members()
            .iter()
            .all(|member| member.occurrences().len() as u32 == member.occurrence_total())
}

fn generated_sets() -> impl proptest::strategy::Strategy<Value = Vec<SetView>> {
    use proptest::prelude::*;
    prop::collection::vec(
        (
            prop::collection::vec((1usize..8, prop::option::of(0usize..8)), 0..12),
            0u32..5,
            any::<bool>(),
        )
            .prop_map(|(members, unlisted, deadline)| generated_set(members, unlisted, deadline)),
        0..5,
    )
}

proptest::proptest! {
    #![proptest_config(proptest::prelude::ProptestConfig::with_cases(256))]

    /// Fitting never exceeds the budget (the empty listing is omitted from
    /// the wire and costs nothing), keeps a prefix of the sets, each
    /// set's total and a prefix of its members and their occurrences, keeps
    /// every member's quote among its listed occurrences, and marks a set
    /// exactly when its listing is short.
    #[test]
    fn fitted_sets_stay_within_the_budget_and_mark_exactly_what_they_cut(
        sets in generated_sets(),
        budget in 0usize..6_000,
    ) {
        let fitted = Sets::fitted(sets.clone(), budget);
        proptest::prop_assert!(fitted.is_empty() || encoded_len(&fitted) <= budget);
        proptest::prop_assert!(fitted.len() <= sets.len());
        for (kept, whole) in fitted.iter().zip(&sets) {
            proptest::prop_assert_eq!(kept.holder(), whole.holder());
            proptest::prop_assert_eq!(kept.spans(), whole.spans());
            proptest::prop_assert_eq!(kept.total(), whole.total());
            proptest::prop_assert!(kept.members().len() <= whole.members().len());
            let mut complete = kept.members().len() as u32 == kept.total();
            for (member, original) in kept.members().iter().zip(whole.members()) {
                proptest::prop_assert_eq!(member.claim(), original.claim());
                proptest::prop_assert_eq!(member.occurrence_total(), original.occurrence_total());
                proptest::prop_assert_eq!(member.evidence(), original.evidence());
                let listed = member.occurrences();
                proptest::prop_assert!(!listed.is_empty());
                proptest::prop_assert_eq!(listed, &original.occurrences()[..listed.len()]);
                complete &= listed.len() as u32 == member.occurrence_total();
            }
            let expected = match whole.truncation() {
                Some(SetTruncationWire::Deadline) => Some(SetTruncationWire::Deadline),
                _ if complete => None,
                _ => Some(SetTruncationWire::Budget),
            };
            proptest::prop_assert_eq!(kept.truncation(), expected);
        }
        // Decoding re-checks every count and quote the fitting kept.
        let bytes = ResponseBody::Recall(frame(vec![hit(7)], fitted.clone())).encode();
        proptest::prop_assert_eq!(decode_frame(&bytes).sets, fitted);
    }

    /// A frame fitted to a payload limit stays within it, its `sets` key
    /// included, a limit that holds the whole frame keeps every set, and
    /// the fit names, in order, exactly the sets given that the listing
    /// dropped or lists short of the members and occurrences they count.
    #[test]
    fn a_frame_fitted_to_its_payload_limit_stays_within_it(
        sets in generated_sets(),
        room in 0usize..6_000,
    ) {
        let whole = frame(vec![hit(7)], Sets::new(sets.clone()));
        let mut fitted = frame(vec![hit(7)], Sets::default());
        let given_in_full = sets.iter().all(listed_in_full);
        let fit = fitted.fit_sets(sets.clone(), encoded_len(&whole));
        proptest::prop_assert_eq!(fit.is_whole(), given_in_full);
        proptest::prop_assert_eq!(&fitted, &whole);
        let limit = encoded_len(&frame(vec![hit(7)], Sets::default())) + room;
        let fit = fitted.fit_sets(sets.clone(), limit);
        proptest::prop_assert!(encoded_len(&fitted) <= limit);
        let short: Vec<[u8; 16]> = sets
            .iter()
            .enumerate()
            .filter(|(index, _)| fitted.sets.get(*index).is_none_or(|kept| !listed_in_full(kept)))
            .map(|(_, set)| set.holder().id)
            .collect();
        proptest::prop_assert_eq!(fit.short_holders(), short.as_slice());
        proptest::prop_assert_eq!(
            fit.is_whole(),
            given_in_full && fitted.sets == Sets::new(sets)
        );
    }

    /// A budget the sets fit within changes nothing.
    #[test]
    fn sets_within_their_budget_are_kept_whole(sets in generated_sets()) {
        let whole = Sets::new(sets.clone());
        proptest::prop_assert_eq!(Sets::fitted(sets, encoded_len(&whole)), whole);
    }
}
