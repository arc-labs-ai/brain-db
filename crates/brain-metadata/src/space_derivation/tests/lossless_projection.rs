use super::liveness::{citation, vocabulary, FixtureExtraction};
use super::*;
use crate::relation::{
    seek_assertion_edges, AssertionEdgeEnd, AssertionEdgePrefix, AssertionEdgeSeek,
};
use crate::space_occurrence::OccurrenceProjection;
use crate::tables::relation::relation_from_metadata;
use brain_core::nodes::assertion_derivation::{
    CandidateRole, CandidateSlot, CitationRef, ProposedTime, ProposedTimeUse,
};
use brain_core::nodes::{
    AnchorRelation, AssertionTime, AssertionTimeAnchor, AssertionTimeAxis, AssertionTimeBound,
    AssertionTimeBounds, CreatedAt, Modality, ProjectedAssertionTime, ReferenceBasis,
    SourceContext, SourceContextParts, StructuralSlot, Value, Zone,
};
use brain_core::time::{TimePoint, TimePrecision, ZoneOffset};
use std::collections::BTreeSet;

const DAY_NS: i128 = 86_400_000_000_000;
const TIME_CASES: [(Option<&str>, TimePrecision, i128, i128); 6] = [
    (Some("1970-01-01"), TimePrecision::Day, 0, 1),
    (Some("1970-02-02/1970-02-08"), TimePrecision::Week, 32, 39),
    (Some("1970-03"), TimePrecision::Month, 59, 90),
    (Some("1971"), TimePrecision::Year, 365, 730),
    (
        Some("1970-04-10/1970-04-19"),
        TimePrecision::UnknownWithinRange,
        99,
        109,
    ),
    (None, TimePrecision::Unknown, 0, 0),
];
const ROLES: [StructuralSlot; 7] = [
    StructuralSlot::Subject,
    StructuralSlot::Object,
    StructuralSlot::Recipient,
    StructuralSlot::Participant,
    StructuralSlot::Origin,
    StructuralSlot::Destination,
    StructuralSlot::Location,
];
const NAMES: [(&str, &str); 7] = [
    ("Unit Alfa", "thing"),
    ("Unit Bravo", "thing"),
    ("Unit Charlie", "thing"),
    ("Unit Delta", "thing"),
    ("Unit Echo", "thing"),
    ("Unit Foxtrot", "thing"),
    ("Unit Golf", "thing"),
];
const MODALITIES: [Modality; 6] = [
    Modality::Actual,
    Modality::Intended,
    Modality::Expected,
    Modality::Counterfactual,
    Modality::Possible,
    Modality::Asked,
];

#[test]
fn written_role_pairs_and_intervals_survive_projection() {
    for (case, (date, precision, start, end)) in TIME_CASES.into_iter().enumerate() {
        let (_dir, db, first) = fixture();
        let schema = vocabulary(&db);
        let arity = case + 2;
        let mut expected_relations = 0;
        for repetition in 0..=case + 1 {
            let source_id = if repetition == 0 {
                first
            } else {
                let id = memory(repetition as u64 + 1);
                seed_memory(&db, id, Some(SUBJECT));
                id
            };
            let relative = repetition % 2 == 1;
            let created = TimePoint::Instant((end + 1) * DAY_NS);
            let polarity = if repetition % 2 == 0 {
                brain_core::nodes::Polarity::Positive
            } else {
                brain_core::nodes::Polarity::Negative
            };
            let modality = MODALITIES[(case + repetition) % MODALITIES.len()];
            let names = NAMES[..arity]
                .iter()
                .map(|(name, _)| *name)
                .collect::<Vec<_>>();
            let text = format!(
                "{} transmits at {}",
                names.join(" "),
                date.unwrap_or("an unspecified date")
            );
            let mut input =
                FixtureExtraction::new(&schema, &text, &NAMES[..arity]).with_modality(modality);
            if relative {
                input = input.with_source(
                    SourceContext::new(
                        SourceContextParts {
                            created_at: Some(
                                CreatedAt::new(created, TimePrecision::Nanos, None).unwrap(),
                            ),
                            creator: None,
                            submitter: None,
                            audience: Vec::new(),
                            source: None,
                            attachments: Vec::new(),
                            lang: None,
                            region: None,
                            segments: Vec::new(),
                        },
                        &text,
                    )
                    .unwrap(),
                );
            }
            input.with_polarity(polarity);
            let roles = (0..arity.min(ROLES.len() - 1))
                .rev()
                .map(|slot| input.slot_role(ROLES[slot], names[(slot + repetition) % arity]))
                .collect();
            let mut circumstances: Vec<_> = date
                .map(|date| {
                    let span = citation(&text, date);
                    let mut time = AssertionTime::new(
                        Some(date.into()),
                        Some(span),
                        Some(date.into()),
                        precision,
                        Zone::Offset(ZoneOffset::UTC),
                        false,
                        None,
                    )
                    .unwrap();
                    let usage = if relative {
                        time = time
                            .with_explanation(
                                format!("{precision:?}").into(),
                                None,
                                Some(ReferenceBasis::SaidAt),
                            )
                            .unwrap();
                        ProposedTimeUse::CreatedAt {
                            relation: AnchorRelation::Before,
                            offset: None,
                        }
                    } else {
                        ProposedTimeUse::Standalone
                    };
                    CandidateRole::Slot {
                        slot: StructuralSlot::Time,
                        value: CandidateSlot::Time(Box::new(
                            ProposedTime::new(time, usage, Some(CitationRef::Text(span))).unwrap(),
                        )),
                    }
                })
                .into_iter()
                .collect();
            if arity == ROLES.len() {
                let slot = arity - 1;
                circumstances
                    .push(input.slot_role(ROLES[slot], names[(slot + repetition) % arity]));
            }
            let kind = if repetition % 3 == 2 {
                AssertionKind::State
            } else {
                AssertionKind::Event
            };
            input.push(kind, "transmits", roles, circumstances, None);
            let (applied, log) = input.publish(&db, source_id, 10 + repetition as u64);
            let txn = db.read_txn().unwrap();
            let assertion = log.rows().next().unwrap();
            let id = assertion.id();
            let axis = match kind {
                AssertionKind::Event => AssertionTimeAxis::Occurred,
                AssertionKind::State => AssertionTimeAxis::Valid,
            };
            let expected_time = if date.is_some() {
                let point = |day: i128| AssertionTimeBound::Known(TimePoint::Instant(day * DAY_NS));
                ProjectedAssertionTime::Stated {
                    axis,
                    bounds: AssertionTimeBounds::new(point(start), point(end)).unwrap(),
                    precision,
                    approximate: false,
                    anchor: if relative {
                        AssertionTimeAnchor::SourceCreated(Some(created))
                    } else {
                        AssertionTimeAnchor::Absolute
                    },
                }
            } else {
                ProjectedAssertionTime::Unknown { axis }
            };
            // The write log supplies the bound identities. Expected directed
            // pairs are computed from the independent input slot ordering.
            let entity = |slot| {
                assertion
                    .assertion()
                    .roles()
                    .iter()
                    .map(|role| (role.slot(), role.filler()))
                    .chain(
                        assertion
                            .assertion()
                            .circumstances()
                            .iter()
                            .map(|item| (item.slot(), item.filler())),
                    )
                    .find_map(|(stored, filler)| match &filler.value {
                        Value::Entity { id, .. } if stored == slot => Some(*id),
                        _ => None,
                    })
                    .unwrap()
            };
            let bindings: Vec<_> = ROLES[..arity]
                .iter()
                .copied()
                .map(|slot| (slot as u8, entity(slot)))
                .collect();
            let mut expected_pairs = BTreeSet::new();
            for (index, &(left, from)) in bindings.iter().enumerate() {
                for &(right, to) in &bindings[index + 1..] {
                    expected_pairs.insert((left, from, right, to));
                }
            }
            let hub = OccurrenceProjection::participants(&txn, scope(), id)
                .unwrap()
                .unwrap();
            assert_eq!(hub.time, expected_time, "occurrence {case}/{repetition}");
            assert_eq!(
                hub.rows
                    .iter()
                    .map(|row| (row.slot.unwrap() as u8, row.entity))
                    .collect::<BTreeSet<_>>(),
                bindings.iter().copied().collect(),
            );
            let relations = txn.open_table(RELATION_METADATA_TABLE).unwrap();
            for &relation_id in applied.relations() {
                let relation = relation_from_metadata(
                    relation_id,
                    &relations
                        .get(relation_id.to_bytes())
                        .unwrap()
                        .unwrap()
                        .value(),
                );
                let label = relation.open_label.as_ref().unwrap();
                let from = label.source_role.as_ref().unwrap().slot();
                let to = label.role.as_ref().unwrap().slot();
                assert!(expected_pairs.remove(&(
                    from.structural_slot() as u8,
                    relation.from_entity,
                    to.structural_slot() as u8,
                    relation.to_entity
                )));
                assert_eq!(
                    brain_protocol::ops::relation::relation_polarity(relation.polarity),
                    polarity
                );
                assert_eq!(
                    brain_protocol::ops::relation::typed_relation_qualification(
                        relation.polarity,
                        relation.modality
                    )
                    .modality,
                    modality
                );
                let origins = crate::AssertionProjection::Relation(relation_id)
                    .cited_times(&txn, [source_id], 1)
                    .unwrap();
                assert_eq!(origins[0].assertion, id);
                assert_eq!(origins[0].citation, assertion.assertion().span());
                assert_eq!(origins[0].time, expected_time);
                let matches = seek_assertion_edges(
                    &txn,
                    scope(),
                    Some(AssertionEdgeSeek::new(
                        AssertionEdgeEnd::From,
                        relation.from_entity,
                        AssertionEdgePrefix::Role(label.predicate.unwrap(), from),
                    )),
                )
                .unwrap()
                .collect::<Result<Vec<_>, _>>()
                .unwrap();
                assert!(matches.contains(&relation_id));
            }
            assert!(
                expected_pairs.is_empty(),
                "case {case}/{repetition}: {expected_pairs:?}"
            );
            expected_relations += arity * (arity - 1) / 2;
            assert_eq!(
                seek_assertion_edges(&txn, scope(), None).unwrap().count(),
                expected_relations
            );
            for &statement in applied
                .search_documents()
                .iter()
                .flat_map(|doc| doc.facts())
            {
                let times = crate::AssertionProjection::Statement(statement)
                    .cited_times(&txn, [source_id], 1)
                    .unwrap();
                assert_eq!(
                    times[0].time, expected_time,
                    "statement {case}/{repetition}"
                );
            }
            let subject = entity(StructuralSlot::Subject);
            let page = OccurrenceProjection::lookup_role(
                &txn,
                scope(),
                subject,
                StructuralSlot::Subject,
                usize::MAX,
                usize::MAX,
            )
            .unwrap();
            assert!(page
                .rows
                .iter()
                .any(|(occurrence, row)| *occurrence == id && row.entity == subject));
            assert!(page
                .rows
                .iter()
                .all(|(_, row)| row.slot == Some(StructuralSlot::Subject)));
        }
    }
}
