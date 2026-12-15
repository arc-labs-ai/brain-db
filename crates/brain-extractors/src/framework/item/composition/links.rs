use super::{
    fact_path, AdmissionDiagnostic, AdmissionDiagnosticKind, CandidateCitation, CandidateOutcome,
    CandidateRef, CandidateRole, CandidateSlot, ComposeFailure, ComposeInput, ComposeReason,
    ComposedCandidate, Links, Target, ValidationPath, WireLink, MAX_SLOT_DOWNGRADES,
};
use brain_core::nodes::assertion_derivation::{AssertionCandidate, CandidateLink, FactField};
use brain_core::nodes::{LinkKind, Question, StructuralSlot};
use std::collections::HashMap;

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
            if link.relation.as_ref() == "subset_of" {
                continue;
            }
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
    Proposition {
        slot: StructuralSlot,
        question: Option<Question>,
        inverse: bool,
    },
}

impl Relation {
    fn parse(label: &str) -> Option<Self> {
        use StructuralSlot::*;
        let link = match label {
            "corrects" => LinkKind::Corrects,
            "exception_to" => LinkKind::ExceptionTo,
            "instead_of" => LinkKind::InsteadOf,
            "part_of" => LinkKind::PartOf,
            "supports" => LinkKind::Supports,
            _ => {
                let (slot, question, inverse) = match label {
                    "content" => (Content, None, false),
                    "content_of" | "within_content_of" => (Content, None, true),
                    "condition" => (Condition, None, false),
                    "reason" => (Reason, None, false),
                    "whether" => (Content, Some(Question::Whether), false),
                    _ => {
                        let asked = match label.strip_prefix("which_")? {
                            "subject" => Subject,
                            "object" => Object,
                            "recipient" => Recipient,
                            "participant" => Participant,
                            "content" => Content,
                            "origin" => Origin,
                            "destination" => Destination,
                            "location" => Location,
                            "time" => Time,
                            "reason" => Reason,
                            "manner" => Manner,
                            "condition" => Condition,
                            "quantity" => Quantity,
                            _ => return None,
                        };
                        (Content, Some(Question::Which(asked)), false)
                    }
                };
                return Some(Self::Proposition {
                    slot,
                    question,
                    inverse,
                });
            }
        };
        Some(Self::Link(link))
    }
}
