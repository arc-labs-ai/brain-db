//! Edges of the memory-document rebuild an edit causes: a tombstone, a
//! repeated retraction, and a withdrawal citing a forgotten memory.

use brain_protocol::{ForgetMode, ForgetRequest};

use super::*;

impl DocumentOwner {
    /// The caller of a write under `operation`, with every permission a
    /// claim correction needs.
    fn correcting_caller(fixture: &Fixture, operation: u64) -> RequestCaller {
        RequestCaller::from_scope(
            fixture.first.space(),
            [7; 16],
            [8; 16],
            NAMESPACE.into(),
            brain_metadata::api_keys::bits::FULL | brain_metadata::api_keys::bits::RESOLVE,
        )
        .delegated(Some(SubjectId::from_bytes([9; 16])))
        .with_operation_key(u128::from(operation).to_be_bytes())
    }

    /// Tombstone the fact `id` for a caller's reason.
    async fn tombstone(&self, fixture: &Fixture, id: [u8; 16]) {
        let body = RequestBody::StatementTombstone(brain_protocol::StatementTombstoneRequest {
            statement_id: id,
            reason: brain_core::TombstoneReason::UserRequest.as_u8(),
            reason_message: "entered in error".into(),
            act_as: None,
        });
        let caller = Self::correcting_caller(fixture, *self.lsn.borrow() + 1);
        let answer = self.written(self.owner.clone().edit(caller, body)).await;
        assert!(
            matches!(answer, ResponseBody::StatementTombstone(_)),
            "{answer:?}"
        );
    }

    /// Soft-forget `memory`.
    async fn forget(&self, fixture: &Fixture, memory: MemoryId) {
        let caller = Self::correcting_caller(fixture, *self.lsn.borrow() + 1);
        let operation = brain_ops::NativeSingleOperation::prepare(
            &caller,
            RequestBody::Forget(ForgetRequest {
                memory_id: memory.raw(),
                mode: ForgetMode::Soft,
                txn_id: None,
                act_as: None,
            }),
        )
        .unwrap();
        let answer = self
            .written(self.owner.clone().single_operation(caller, operation))
            .await;
        assert!(
            matches!(answer, ResponseBody::Forget(ref forgotten) if !forgotten.was_already_forgotten),
            "{answer:?}"
        );
    }
}

fn retraction(id: [u8; 16]) -> RequestBody {
    RequestBody::StatementRetract(brain_protocol::StatementRetractRequest {
        statement_id: id,
        reason: brain_core::TombstoneReason::UserRequest.as_u8(),
        reason_message: "withdrawn".into(),
        act_as: None,
    })
}

#[test]
fn a_tombstoned_fact_takes_its_relation_word_out_of_its_cited_memory_documents() {
    let fixture = Fixture::with_space_schema(&schema());
    run_on_shard(move || async move {
        let owner = encoded(&fixture).await;
        let subject = owner.entity(&fixture, ":Person", "Subject One").await;
        let fact = owner
            .claim(
                &fixture,
                subject,
                "govern",
                "first object",
                &memories_of(&fixture, 0b0110),
            )
            .await;

        owner.tombstone(&fixture, fact).await;
        owner
            .assert_matches_rebuild(
                &fixture,
                &BTreeMap::from([("govern".to_owned(), Vec::new())]),
                "tombstoning the fact memories 2 and 3 evidenced",
            )
            .await;
        owner.stop().await;
    });
}

#[test]
fn a_retraction_repeated_under_its_request_id_answers_as_before_and_publishes_no_document() {
    let fixture = Fixture::with_space_schema(&schema());
    run_on_shard(move || async move {
        let owner = encoded(&fixture).await;
        let subject = owner.entity(&fixture, ":Person", "Subject One").await;
        let fact = owner
            .claim(
                &fixture,
                subject,
                "affect",
                "first object",
                &[fixture.memory(1)],
            )
            .await;
        let operation = *owner.lsn.borrow() + 1;
        let first = owner
            .written(owner.owner.clone().edit(
                DocumentOwner::correcting_caller(&fixture, operation),
                retraction(fact),
            ))
            .await;

        let repeated = owner
            .owner
            .clone()
            .edit(
                DocumentOwner::correcting_caller(&fixture, operation),
                retraction(fact),
            )
            .await
            .unwrap();
        assert_eq!(
            format!("{repeated:?}"),
            format!("{first:?}"),
            "a repeat answers what the retraction answered"
        );
        assert!(
            owner.memory_ops.is_empty(),
            "a repeat changes no memory document"
        );
        owner
            .assert_matches_rebuild(
                &fixture,
                &BTreeMap::from([("affect".to_owned(), Vec::new())]),
                "repeating the retraction",
            )
            .await;
        owner.stop().await;
    });
}

/// A forget drops the forgotten memory's evidence from the fact, so the
/// later withdrawal rebuilds only the memory still citing it.
#[test]
fn withdrawing_a_fact_whose_cited_memory_was_forgotten_leaves_that_memory_out_of_the_index() {
    let fixture = Fixture::with_space_schema(&schema());
    run_on_shard(move || async move {
        let owner = encoded(&fixture).await;
        let subject = owner.entity(&fixture, ":Person", "Subject One").await;
        let fact = owner
            .claim(
                &fixture,
                subject,
                "observe",
                "first object",
                &memories_of(&fixture, 0b0011),
            )
            .await;
        owner.forget(&fixture, fixture.memory(1)).await;
        assert!(
            !owner.live.borrow().contains_key(&fixture.memory(1)),
            "a forgotten memory has no document"
        );
        owner
            .assert_matches_rebuild(
                &fixture,
                &BTreeMap::from([("observe".to_owned(), vec![fixture.memory(2)])]),
                "forgetting one of the fact's two memories",
            )
            .await;

        owner.retract(&fixture, fact).await;
        assert!(
            !owner.live.borrow().contains_key(&fixture.memory(1)),
            "a withdrawal citing a forgotten memory leaves it out of the index"
        );
        owner
            .assert_matches_rebuild(
                &fixture,
                &BTreeMap::from([("observe".to_owned(), Vec::new())]),
                "retracting a fact one of whose memories was forgotten",
            )
            .await;
        owner.stop().await;
    });
}
