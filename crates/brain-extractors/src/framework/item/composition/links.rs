use super::{
    compose_failure, fact_path, AdmissionDiagnostic, AdmissionDiagnosticKind, CandidateCitation,
    CandidateOutcome, CandidateRef, CandidateRole, CandidateSlot, ComposeFailure, ComposeInput,
    ComposedCandidate, FactFieldPath, Links, Target, ValidationPath, WireLink, MAX_SLOT_DOWNGRADES,
};
use brain_core::nodes::assertion_derivation::{
    AssertionCandidate, CandidateLink, FactField, FactLinkKind,
};
use brain_core::nodes::{LinkKind, Polarity, Question, StructuralSlot};
use std::collections::HashMap;

pub const QUANTITY_SUBSET: &str = "subset_of";

pub fn bind(
    input: ComposeInput<'_>,
    candidates: &mut [ComposedCandidate],
    identities: &HashMap<Box<str>, Option<u32>>,
    pending: Vec<(usize, Vec<WireLink>)>,
    diagnostics: &mut Vec<AdmissionDiagnostic>,
) -> Result<(), ComposeFailure> {
    let mut propositions = Vec::new();
    let mut replaced = Vec::new();
    for (index, links) in pending {
        let mut bound = Vec::new();
        let path = fact_path(index as u32)
            .field(Links)
            .map_err(compose_failure)?;
        if let CandidateOutcome::Decoded(source) = &mut candidates[index].outcome {
            let affirmed = source.parts().polarity == Polarity::Positive;
            for (link_index, link) in links.into_iter().enumerate() {
                let field = path.item(link_index).map_err(compose_failure)?;
                let target_path = field.field(Target).map_err(compose_failure)?;
                let target = match identities.get(link.target.as_ref()) {
                    Some(Some(id)) => Some(CandidateRef::Local(*id)),
                    Some(None) => None,
                    None => input.prior_id(&link.target).map(CandidateRef::Carried),
                }
                .filter(|target| *target != CandidateRef::Local(index as u32 + 1));
                let relation = Relation::parse(&link.relation);
                let diagnostic = |path| AdmissionDiagnostic {
                    ordinal: index as u32 + 1,
                    kind: AdmissionDiagnosticKind::InvalidFactLink,
                    path: Some(path),
                };
                match (relation, target) {
                    (Some(Relation::QuantitySubset), _) => {}
                    (None, _) => diagnostics.push(diagnostic(
                        field.field(FactField::Relation).unwrap_or(field),
                    )),
                    (Some(Relation::Link(kind)), Some(target)) => {
                        if let (true, true, CandidateRef::Local(id)) =
                            (affirmed, kind.replaces_target(), target)
                        {
                            replaced.push(id as usize - 1);
                        }
                        let link = CandidateLink { kind, target };
                        if !bound.contains(&link) {
                            bound.push(link);
                        }
                        source.cite_fact_link(FactLinkKind::Ordinary, target, target_path);
                    }
                    (
                        Some(Relation::Proposition {
                            slot,
                            question,
                            inverse,
                        }),
                        Some(target),
                    ) => {
                        propositions.push(PropositionLink {
                            index,
                            target,
                            slot,
                            question,
                            inverse,
                            path: target_path,
                        });
                    }
                    (Some(_), None) => diagnostics.push(diagnostic(target_path)),
                }
            }
            if let Err(reason) = source.replace_links(bound) {
                candidates[index].outcome = CandidateOutcome::Rejected(path.refuse(reason));
            }
        }
    }

    deny_replaced_values(candidates, replaced, diagnostics);
    for link in propositions {
        if link.bind(input, candidates).is_none() {
            diagnostics.push(AdmissionDiagnostic {
                ordinal: link.index as u32 + 1,
                kind: AdmissionDiagnosticKind::InvalidFactLink,
                path: Some(link.path),
            });
        }
    }
    if diagnostics.len() > MAX_SLOT_DOWNGRADES {
        return Err(ComposeFailure::LimitExceeded);
    }
    Ok(())
}

/// A fact another affirmed fact of the memory replaces or corrects is the
/// value its subject does not hold: it is kept denied, never as a value held
/// beside the one that replaces it. A replaced fact composed as affirmed is
/// receipted with `replaced_value_denied` at its polarity.
fn deny_replaced_values(
    candidates: &mut [ComposedCandidate],
    mut replaced: Vec<usize>,
    diagnostics: &mut Vec<AdmissionDiagnostic>,
) {
    replaced.sort_unstable();
    replaced.dedup();
    for index in replaced {
        let Some(CandidateOutcome::Decoded(target)) =
            candidates.get_mut(index).map(|row| &mut row.outcome)
        else {
            continue;
        };
        if target.deny() {
            diagnostics.push(AdmissionDiagnostic {
                ordinal: index as u32 + 1,
                kind: AdmissionDiagnosticKind::ReplacedValueDenied,
                path: Some({
                    let fact = fact_path(index as u32);
                    fact.field(FactField::Polarity).unwrap_or(fact)
                }),
            });
        }
    }
}

#[derive(Clone, Copy)]
struct PropositionLink {
    index: usize,
    target: CandidateRef,
    slot: StructuralSlot,
    question: Option<Question>,
    inverse: bool,
    path: FactFieldPath,
}

impl PropositionLink {
    fn bind(self, input: ComposeInput<'_>, candidates: &mut [ComposedCandidate]) -> Option<()> {
        let Self {
            index,
            target,
            slot,
            question,
            inverse,
            path,
        } = self;
        let (target_candidate, target_index) = resolve(input, candidates, target)?;
        let CandidateOutcome::Decoded(source) = &candidates[index].outcome else {
            return None;
        };
        let (parent, child, reference, citation) = if inverse {
            let Some(parent) = target_index else {
                let CandidateRef::Carried(parent) = target else {
                    return None;
                };
                let CandidateOutcome::Decoded(source) = &mut candidates[index].outcome else {
                    return None;
                };
                source.cite_carried_parent(parent, path);
                return Some(());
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
        let CandidateOutcome::Decoded(parent) = &mut candidates[parent].outcome else {
            return None;
        };
        parent.bind_proposition(field).ok()?;
        if inverse {
            parent.cite_inverse_proposition(reference, path);
        } else {
            parent.cite_fact_link(FactLinkKind::Proposition, reference, path);
        }
        if let Some(child) = child.filter(|_| slot.suspends_assertion()) {
            if let CandidateOutcome::Decoded(child) = &mut candidates[child].outcome {
                child.mark_nested();
            }
        }
        Some(())
    }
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
        // protocol-token: link and slot names of Brain's compose output schema
        "corrects" => Self::Link(LinkKind::Corrects),
        "exception_to" => Self::Link(LinkKind::ExceptionTo),
        "instead_of" => Self::Link(LinkKind::InsteadOf),
        "part_of" => Self::Link(LinkKind::PartOf),
        // protocol-token: link and slot names of Brain's compose output schema
        "supports" => Self::Link(LinkKind::Supports),
        QUANTITY_SUBSET => Self::QuantitySubset,
        // protocol-token: link and slot names of Brain's compose output schema
        "content" => Self::proposition(StructuralSlot::Content, None, false),
        "content_of" => Self::proposition(StructuralSlot::Content, None, true),
        // protocol-token: link and slot names of Brain's compose output schema
        "condition" => Self::proposition(StructuralSlot::Condition, None, false),
        // protocol-token: link and slot names of Brain's compose output schema
        "reason" => Self::proposition(StructuralSlot::Reason, None, false),
        // protocol-token: link and slot names of Brain's compose output schema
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
        let path = fact_path(0).field(Links).unwrap().item(0).unwrap();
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
