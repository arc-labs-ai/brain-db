//! Live lexical words follow the facts that currently evidence the memory.

use super::*;

#[derive(Clone, Copy, Debug)]
enum Withdrawal {
    Retract,
    Tombstone,
    Void,
}

impl Withdrawal {
    async fn apply(self, owner: &DocumentOwner, fixture: &Fixture, id: [u8; 16]) {
        let reason = brain_core::TombstoneReason::UserRequest.as_u8();
        let body = match self {
            Self::Retract => {
                owner.retract(fixture, id).await;
                return;
            }
            Self::Tombstone => {
                RequestBody::StatementTombstone(brain_protocol::StatementTombstoneRequest {
                    statement_id: id,
                    reason,
                    reason_message: "entered in error".into(),
                    act_as: None,
                })
            }
            Self::Void => RequestBody::StatementVoid(brain_protocol::StatementVoidRequest {
                statement_id: id,
                reason_message: "never true".into(),
                act_as: None,
            }),
        };
        let caller = owner.caller(fixture);
        let reply = owner.written(owner.owner.clone().edit(caller, body)).await;
        assert!(
            matches!(
                (self, &reply),
                (Self::Tombstone, ResponseBody::StatementTombstone(_))
                    | (Self::Void, ResponseBody::StatementVoid(_))
            ),
            "withdrawal answers with its receipt: {reply:?}"
        );
    }
}

#[test]
fn voiding_a_fact_removes_its_relation_word_from_its_cited_memory() {
    let fixture = Fixture::with_space_schema(&schema());
    run_on_shard(move || async move {
        let owner = encoded(&fixture).await;
        let subject = owner.entity(&fixture, ":Person", "Subject One").await;
        let cited = [fixture.memory(1)];
        let fact = owner
            .claim(&fixture, subject, "affect", "object", &cited)
            .await;
        owner
            .assert_matches_rebuild(
                &fixture,
                &BTreeMap::from([("affect".to_owned(), cited.to_vec())]),
                "assertion",
            )
            .await;
        Withdrawal::Void.apply(&owner, &fixture, fact).await;
        owner
            .assert_matches_rebuild(
                &fixture,
                &BTreeMap::from([("affect".to_owned(), Vec::new())]),
                "void",
            )
            .await;
        owner.stop().await;
    });
}

#[test]
fn a_shared_relation_word_survives_withdrawal_of_one_fact_from_the_same_memory() {
    let fixture = Fixture::with_space_schema(&schema());
    run_on_shard(move || async move {
        let owner = encoded(&fixture).await;
        let first = owner.entity(&fixture, ":Person", "Subject One").await;
        let second = owner.entity(&fixture, ":Person", "Subject Two").await;
        let cited = [fixture.memory(1)];
        let first = owner
            .claim(&fixture, first, "govern", "first", &cited)
            .await;
        let second = owner
            .claim(&fixture, second, "govern", "second", &cited)
            .await;
        Withdrawal::Retract.apply(&owner, &fixture, first).await;
        owner
            .assert_matches_rebuild(
                &fixture,
                &BTreeMap::from([("govern".to_owned(), cited.to_vec())]),
                "first withdrawal",
            )
            .await;
        Withdrawal::Tombstone.apply(&owner, &fixture, second).await;
        owner
            .assert_matches_rebuild(
                &fixture,
                &BTreeMap::from([("govern".to_owned(), Vec::new())]),
                "last withdrawal",
            )
            .await;
        owner.stop().await;
    });
}

#[test]
fn superseding_a_fact_moves_its_relation_word_to_the_replacements_cited_memories() {
    let fixture = Fixture::with_space_schema(&schema());
    run_on_shard(move || async move {
        let owner = encoded(&fixture).await;
        let subject = owner.entity(&fixture, ":Person", "Subject One").await;
        let old = owner
            .claim(
                &fixture,
                subject,
                "observe",
                "original",
                &[fixture.memory(1)],
            )
            .await;
        let replacement_memories = vec![fixture.memory(2), fixture.memory(4)];
        owner
            .supersede(
                &fixture,
                old,
                subject,
                "observe",
                "replacement",
                &replacement_memories,
            )
            .await;
        owner
            .assert_matches_rebuild(
                &fixture,
                &BTreeMap::from([("observe".to_owned(), replacement_memories)]),
                "supersession across disjoint evidence",
            )
            .await;
        owner.stop().await;
    });
}

#[derive(Clone, Debug)]
enum Edit {
    Assert {
        predicate: usize,
        evidence: u8,
    },
    Supersede {
        target: Index,
        evidence: u8,
    },
    Withdraw {
        target: Index,
        withdrawal: Withdrawal,
    },
}

fn edit() -> impl Strategy<Value = Edit> {
    let evidence = 1_u8..(1 << MEMORIES);
    prop_oneof![
        (0..PREDICATES.len(), evidence.clone()).prop_map(|(predicate, evidence)| Edit::Assert {
            predicate,
            evidence
        }),
        (any::<Index>(), evidence)
            .prop_map(|(target, evidence)| Edit::Supersede { target, evidence }),
        (
            any::<Index>(),
            prop_oneof![
                Just(Withdrawal::Retract),
                Just(Withdrawal::Tombstone),
                Just(Withdrawal::Void),
            ],
        )
            .prop_map(|(target, withdrawal)| Edit::Withdraw { target, withdrawal }),
    ]
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Currency {
    Live,
    SupersededBy([u8; 16]),
    Withdrawn,
}

struct Claim {
    id: [u8; 16],
    subject: [u8; 16],
    predicate: usize,
    evidence: u8,
    currency: Currency,
}

impl Claim {
    async fn assert(
        owner: &DocumentOwner,
        fixture: &Fixture,
        ordinal: usize,
        predicate: usize,
        evidence: u8,
    ) -> Self {
        let subject = owner
            .entity(fixture, ":Person", &format!("Subject {ordinal}"))
            .await;
        let id = owner
            .claim(
                fixture,
                subject,
                PREDICATES[predicate],
                &format!("object {ordinal}"),
                &memories_of(fixture, evidence),
            )
            .await;
        Self {
            id,
            subject,
            predicate,
            evidence,
            currency: Currency::Live,
        }
    }

    async fn supersede(
        &mut self,
        owner: &DocumentOwner,
        fixture: &Fixture,
        ordinal: usize,
        evidence: u8,
    ) -> Self {
        let id = owner
            .supersede(
                fixture,
                self.id,
                self.subject,
                PREDICATES[self.predicate],
                &format!("object {ordinal}"),
                &memories_of(fixture, evidence),
            )
            .await;
        self.currency = Currency::SupersededBy(id);
        Self {
            id,
            subject: self.subject,
            predicate: self.predicate,
            evidence,
            currency: Currency::Live,
        }
    }
}

fn live_holders(fixture: &Fixture, claims: &[Claim]) -> BTreeMap<String, Vec<MemoryId>> {
    PREDICATES
        .iter()
        .enumerate()
        .map(|(predicate, word)| {
            let mask = claims
                .iter()
                .filter(|claim| claim.predicate == predicate && claim.currency == Currency::Live)
                .fold(0, |mask, claim| mask | claim.evidence);
            ((*word).to_owned(), memories_of(fixture, mask))
        })
        .collect()
}

proptest! {
    // Each generated sequence opens its own resident space.
    #![proptest_config(ProptestConfig::with_cases(16))]

    #[test]
    fn live_documents_and_holders_match_a_rebuild_after_fact_lifecycle_edits(
        edits in proptest::collection::vec(edit(), 1..=8),
        target in any::<Index>(),
        predicate in 0..PREDICATES.len(),
        evidence in 1_u8..(1 << MEMORIES) - 1,
    ) {
        let fixture = Fixture::with_space_schema(&schema());
        run_on_shard(move || async move {
            let owner = encoded(&fixture).await;
            // Exercise revival on every generated run, then vary the remaining history.
            let prefix = [
                Edit::Assert { predicate, evidence },
                Edit::Supersede {
                    target,
                    evidence: ((1 << MEMORIES) - 1) ^ evidence,
                },
                Edit::Withdraw { target, withdrawal: Withdrawal::Void },
            ];
            let mut claims: Vec<Claim> = Vec::new();
            for (ordinal, edit) in prefix.iter().chain(&edits).enumerate() {
                let live: Vec<_> = claims.iter().enumerate()
                    .filter_map(|(index, claim)| (claim.currency == Currency::Live).then_some(index))
                    .collect();
                match *edit {
                    Edit::Assert { predicate, evidence } => {
                        claims.push(Claim::assert(&owner, &fixture, ordinal, predicate, evidence).await);
                    }
                    Edit::Supersede { ref target, evidence } if !live.is_empty() => {
                        let replacement = claims[live[target.index(live.len())]]
                            .supersede(&owner, &fixture, ordinal, evidence).await;
                        claims.push(replacement);
                    }
                    Edit::Withdraw { ref target, withdrawal } if !live.is_empty() => {
                        let claim = &mut claims[live[target.index(live.len())]];
                        let id = claim.id;
                        withdrawal.apply(&owner, &fixture, id).await;
                        claim.currency = Currency::Withdrawn;
                        if matches!(withdrawal, Withdrawal::Void) {
                            for displaced in &mut claims {
                                if displaced.currency == Currency::SupersededBy(id) {
                                    displaced.currency = Currency::Live;
                                }
                            }
                        }
                    }
                    Edit::Supersede { .. } | Edit::Withdraw { .. } => continue,
                }
                owner.assert_matches_rebuild(
                    &fixture,
                    &live_holders(&fixture, &claims),
                    &format!("edit {ordinal} of {edits:?}"),
                ).await;
            }
            owner.stop().await;
        });
    }
}
