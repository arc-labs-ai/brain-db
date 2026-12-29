//! A fact of any compose window, the whole-memory follow-up included, is
//! refused at admission by the same rules as a fact of the first window: it
//! is dropped with its reason and path in that window's response, and the
//! memory's other facts commit.

use super::liveness::{vocabulary, FixtureExtraction};
use super::*;
use brain_core::nodes::assertion_derivation::{
    AdmissionDisposition, AdmissionReason, CandidateRole, ComposeDisposition, ComposeReason,
    FactField, FactFieldPath, FactPathSegment, StageState,
};
use brain_core::nodes::StructuralSlot;

/// One memory: a fact the first window composes about a named subject, and a
/// noun phrase the follow-up composes joining the subject to a part that
/// names no referent.
struct Followup {
    text: &'static str,
    subject: (&'static str, &'static str),
    place: (&'static str, &'static str),
    event: &'static str,
    part: &'static str,
}

const DOMAINS: [Followup; 3] = [
    Followup {
        text: "Kai Moreno visited Ward 3; the patient's left knee is swollen.",
        subject: ("Kai Moreno", "person"),
        place: ("Ward 3", "place"),
        event: "visited",
        part: "left knee",
    },
    Followup {
        text: "Sensor T-12 moved to Warehouse B; the sensor's cooling fan is loud.",
        subject: ("Sensor T-12", "thing"),
        place: ("Warehouse B", "place"),
        event: "moved",
        part: "cooling fan",
    },
    Followup {
        text: "Novum Ltd opened Lisbon Office; the firm's lease clause is void.",
        subject: ("Novum Ltd", "organization"),
        place: ("Lisbon Office", "place"),
        event: "opened",
        part: "lease clause",
    },
];

fn slot(input: &FixtureExtraction<'_>, slot: StructuralSlot, quote: &str) -> CandidateRole {
    input.slot_role(slot, quote)
}

#[test]
fn a_noun_phrase_refused_in_the_followup_window_drops_alone_and_the_memory_commits() {
    for domain in &DOMAINS {
        let (_dir, db, first) = fixture();
        let schema = vocabulary(&db);
        let mut input =
            FixtureExtraction::new(&schema, domain.text, &[domain.subject, domain.place]);
        let roles = vec![
            slot(&input, StructuralSlot::Subject, domain.subject.0),
            slot(&input, StructuralSlot::Object, domain.place.0),
        ];
        input.push(AssertionKind::Event, domain.event, roles, Vec::new(), None);
        input.in_compose_window(1);
        let roles = vec![
            slot(&input, StructuralSlot::Subject, domain.subject.0),
            slot(&input, StructuralSlot::Object, domain.part),
        ];
        input.push_association(roles);
        input.as_noun_phrase(&[(domain.subject.0, true), (domain.part, false)]);
        let followup = MAX_DERIVATION_CANDIDATES as u32 + 1;

        let (applied, rows) = input.publish(&db, first, 10);

        let StageState::Completed(admission) = rows.receipt().admit() else {
            panic!("{}: expected a completed admission", domain.event);
        };
        let mut outcomes: Vec<_> = admission
            .outcomes()
            .iter()
            .map(|row| (row.ordinal, row.disposition))
            .collect();
        outcomes.sort_unstable_by_key(|(ordinal, _)| *ordinal);
        assert!(
            matches!(outcomes[0], (1, AdmissionDisposition::Admitted(_))),
            "{}: {outcomes:?}",
            domain.event
        );
        assert_eq!(
            outcomes[1],
            (
                followup,
                AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(
                    ComposeReason::NounPhraseDecomposition
                ))
            ),
            "{}",
            domain.event
        );
        let StageState::Completed(compose) = rows.receipt().compose() else {
            panic!("{}: expected a completed compose stage", domain.event);
        };
        let refused = compose
            .outcomes()
            .iter()
            .find(|row| row.ordinal == followup)
            .unwrap();
        let ComposeDisposition::Refused(refusal) = &refused.outcome else {
            panic!("{}: {refused:?}", domain.event);
        };
        assert_eq!(
            refusal.path(),
            FactFieldPath::new(0, &[FactPathSegment::Field(FactField::Quote)]).unwrap(),
            "{}: the path addresses the fact in the follow-up's own response",
            domain.event
        );
        assert_eq!(rows.assertions().len(), 1, "{}", domain.event);
        assert_eq!(applied.into_documents().len(), 1, "{}", domain.event);
    }
}
