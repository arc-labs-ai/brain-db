use super::{
    fact_path, AdmissionDiagnostic, AdmissionDiagnosticKind, CandidateCitation, CandidateOutcome,
    CandidateRef, CandidateRole, CandidateSlot, ComposeFailure, ComposeInput, ComposeReason,
    ComposedCandidate, Links, Target, ValidationPath, WireLink, MAX_SLOT_DOWNGRADES,
};
use brain_core::nodes::assertion_derivation::{AssertionCandidate, CandidateLink, FactField};
use brain_core::nodes::{LinkKind, Question, StructuralSlot};
use std::collections::HashMap;

pub const QUANTITY_SUBSET: &str = "subset_of";

pub fn bind(
    input: ComposeInput<'_>,
    candidates: &mut [ComposedCandidate],
    identities: &HashMap<Box<str>, Option<u32>>,
    pending: Vec<(usize, Vec<WireLink>)>,
    diagnostics: &mut Vec<AdmissionDiagnostic>,
) -> Result<(), ComposeFailure> {
    for (index, links) in pending {
        let mut bound = Vec::new();
        let path = fact_path(index as u32).field(Links);
        for (link_index, link) in links.into_iter().enumerate() {
            let CandidateOutcome::Decoded(source) = &candidates[index].outcome else {
                break;
            };
            let field = path
                .item(link_index)
                .map_err(|_| ComposeFailure::LimitExceeded)?;
            let target_path = field.field(Target);
            let target = match identities.get(link.target.as_ref()) {
                Some(Some(id)) => Ok(CandidateRef::Local(*id)),
                Some(None) => Err(AdmissionDiagnosticKind::AmbiguousFactLink),
                None => input
                    .prior_id(&link.target)
                    .map(CandidateRef::Carried)
                    .ok_or(AdmissionDiagnosticKind::MissingFactLink),
            };
            let relation = Relation::parse(&link.relation);
            let diagnostic = |kind, path| AdmissionDiagnostic {
                ordinal: index as u32 + 1,
                kind,
                path: Some(path),
            };
            match (relation, target) {
                (Some(Relation::QuantitySubset), _) => continue,
                (None, _) => diagnostics.push(diagnostic(
                    AdmissionDiagnosticKind::InvalidFactLink,
                    field.field(FactField::Relation),
                )),
                (Some(Relation::Link(kind)), Ok(target)) => {
                    let link = CandidateLink { kind, target };
                    if !bound.contains(&link) {
                        bound.push(link);
                        let CandidateOutcome::Decoded(source) = &mut candidates[index].outcome
                        else {
                            unreachable!("decoded link source")
                        };
                        source.cite_reference(target, target_path);
                    }
                }
                (
                    Some(Relation::Proposition {
                        slot,
                        question,
                        inverse,
                    }),
                    Ok(target),
                ) => {
                    let Some((target_candidate, target_index)) = resolve(input, candidates, target)
                    else {
                        candidates[index].outcome = CandidateOutcome::Rejected(
                            target_path.refuse(ComposeReason::InvalidReference),
                        );
                        break;
                    };
                    let (parent, child, reference, citation) = if inverse {
                        let Some(parent) = target_index else {
                            candidates[index].outcome = CandidateOutcome::Rejected(
                                target_path.refuse(ComposeReason::InvalidReference),
                            );
                            break;
                        };
                        (
                            parent,
                            Some(index),
                            CandidateRef::Local(source.id()),
                            source.parts().span,
                        )
                    } else {
                        (index, target_index, target, target_candidate.parts().span)
                    };
                    let value = CandidateSlot::Assertion {
                        target: reference,
                        citation: CandidateCitation::Quote(citation),
                    };
                    let field = match slot {
                        StructuralSlot::Content => CandidateRole::Content { value, question },
                        StructuralSlot::Reason => CandidateRole::Reason {
                            value,
                            purpose: Some(false),
                        },
                        _ => CandidateRole::Slot { slot, value },
                    };
                    if let Some(child) = child {
                        if let CandidateOutcome::Decoded(child) = &mut candidates[child].outcome {
                            child.mark_nested();
                        }
                    }
                    let CandidateOutcome::Decoded(parent) = &mut candidates[parent].outcome else {
                        unreachable!("decoded proposition parent")
                    };
                    match parent.bind_proposition(field) {
                        Ok(()) => parent.cite_reference(reference, target_path),
                        Err(reason) => {
                            candidates[index].outcome =
                                CandidateOutcome::Rejected(target_path.refuse(reason));
                            break;
                        }
                    }
                }
                (Some(Relation::Proposition { .. }), Err(kind)) => {
                    diagnostics.push(diagnostic(kind, target_path));
                    candidates[index].outcome = CandidateOutcome::Rejected(
                        target_path.refuse(ComposeReason::InvalidReference),
                    );
                    break;
                }
                (Some(Relation::Link(_)), Err(kind)) => {
                    diagnostics.push(diagnostic(kind, target_path))
                }
            }
            if diagnostics.len() > MAX_SLOT_DOWNGRADES {
                return Err(ComposeFailure::LimitExceeded);
            }
        }
        if let CandidateOutcome::Decoded(candidate) = &mut candidates[index].outcome {
            if let Err(reason) = candidate.replace_links(bound) {
                candidates[index].outcome = CandidateOutcome::Rejected(path.refuse(reason));
            }
        }
    }
    if diagnostics.len() > MAX_SLOT_DOWNGRADES {
        return Err(ComposeFailure::LimitExceeded);
    }
    Ok(())
}

fn resolve<'a>(
    input: ComposeInput<'a>,
    candidates: &'a [ComposedCandidate],
    target: CandidateRef,
) -> Option<(&'a AssertionCandidate, Option<usize>)> {
    let (row, index) = match target {
        CandidateRef::Local(id) => {
            let index = (id - 1) as usize;
            (candidates.get(index), Some(index))
        }
        CandidateRef::Carried(id) => (
            input
                .followup()
                .and_then(|followup| followup.prior.iter().find(|row| row.ordinal == id)),
            None,
        ),
        CandidateRef::Scoped(_) => (None, None),
    };
    match &row?.outcome {
        CandidateOutcome::Decoded(candidate) => Some((candidate, index)),
        CandidateOutcome::Rejected(_) => None,
    }
}

enum Relation {
    Link(LinkKind),
    QuantitySubset,
    Proposition {
        slot: StructuralSlot,
        question: Option<Question>,
        inverse: bool,
    },
}

macro_rules! offered_relations {
    ($($label:tt => $relation:expr),+ $(,)?) => {
        fn parse(label: &str) -> Option<Self> {
            match label {
                $($label => Some($relation),)+
                "within_content_of" => Self::parse("content_of"),
                _ => None,
            }
        }

        #[cfg(test)]
        const OFFERED: &[&str] = &[$($label,)+];
    };
}

impl Relation {
    offered_relations! {
        "corrects" => Self::Link(LinkKind::Corrects),
        "exception_to" => Self::Link(LinkKind::ExceptionTo),
        "instead_of" => Self::Link(LinkKind::InsteadOf),
        "part_of" => Self::Link(LinkKind::PartOf),
        "supports" => Self::Link(LinkKind::Supports),
        QUANTITY_SUBSET => Self::QuantitySubset,
        "content" => Self::proposition(StructuralSlot::Content, None, false),
        "content_of" => Self::proposition(StructuralSlot::Content, None, true),
        "condition" => Self::proposition(StructuralSlot::Condition, None, false),
        "reason" => Self::proposition(StructuralSlot::Reason, None, false),
        "whether" => Self::proposition(StructuralSlot::Content, Some(Question::Whether), false),
        "which_subject" => Self::which(StructuralSlot::Subject),
        "which_object" => Self::which(StructuralSlot::Object),
        "which_recipient" => Self::which(StructuralSlot::Recipient),
        "which_participant" => Self::which(StructuralSlot::Participant),
        "which_content" => Self::which(StructuralSlot::Content),
        "which_origin" => Self::which(StructuralSlot::Origin),
        "which_destination" => Self::which(StructuralSlot::Destination),
        "which_location" => Self::which(StructuralSlot::Location),
        "which_time" => Self::which(StructuralSlot::Time),
        "which_reason" => Self::which(StructuralSlot::Reason),
        "which_manner" => Self::which(StructuralSlot::Manner),
        "which_condition" => Self::which(StructuralSlot::Condition),
        "which_quantity" => Self::which(StructuralSlot::Quantity),
    }

    fn proposition(slot: StructuralSlot, question: Option<Question>, inverse: bool) -> Self {
        Self::Proposition {
            slot,
            question,
            inverse,
        }
    }

    fn which(slot: StructuralSlot) -> Self {
        Self::proposition(StructuralSlot::Content, Some(Question::Which(slot)), false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framework::item::composition::{response_schema, schema_validation};
    use serde_json::json;

    #[test]
    fn compose_link_schema_exposes_each_decodable_relation_once() {
        let relation_schema = &response_schema()["$defs"]["link"]["properties"]["relation"];
        let mut labels: Vec<_> = relation_schema["enum"]
            .as_array()
            .unwrap()
            .iter()
            .map(|label| label.as_str().unwrap())
            .collect();
        let mut offered = Relation::OFFERED.to_vec();
        labels.sort_unstable();
        offered.sort_unstable();
        assert_eq!(labels, offered);
        for label in labels {
            assert!(Relation::parse(label).is_some(), "{label}");
        }
    }

    #[test]
    fn compose_link_shape_leaves_relation_labels_to_the_binder() {
        let schema = &response_schema()["$defs"]["link"];
        let path = fact_path(0).field(Links).item(0).unwrap();
        for label in ["within_content_of", "correction"] {
            let mut value = json!({"relation": label, "target": "parent"});
            schema_validation::check(schema, &mut value, path, false, &mut None).unwrap();
        }
        assert!(matches!(
            Relation::parse("within_content_of"),
            Some(Relation::Proposition {
                slot: StructuralSlot::Content,
                question: None,
                inverse: true,
            })
        ));
        assert!(Relation::parse("correction").is_none());
    }
}
