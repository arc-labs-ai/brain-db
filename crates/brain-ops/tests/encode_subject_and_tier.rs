//! Which subject and which tier an ENCODE stamps onto the memory row.
//!
//! Both come from the credential and the path, never from the request. §12a:
//! "a tier is **never settable upward by the writer**. A self-declared tier is
//! the first thing an attacker would set." §3c asks the same of a subject,
//! and names the three rules this file asserts:
//!
//! - "**A first-party write names itself.** A non-delegated credential
//!   writing a claim *is* the party asserting it, and its identity is
//!   namespace-stable and application-supplied."
//! - **A delegated write names the end user its selector names.** `act_as`
//!   carries a subject, and the row is filed under the id derived from it
//!   inside that `(namespace, space)` — the identity whose data key seals it
//!   and whose erasure destroys it. A selector naming no end user leaves the
//!   row with no subject and nothing per-subject to erase.
//! - "**The knowledge-base subject is not a default.** … An all-zero subject
//!   is refused rather than accepted as 'unset'."
//!
//! §12a settles the delegated tier: "A hosted deployment writes through
//! `ACT_AS`, where the content originated in an end-user channel — so
//! delegated `ENCODE` is `OBSERVED` by construction."
//!
//! These cases assert the subject and tier selected by native ENCODE preparation.

#![cfg(target_os = "linux")]

use std::sync::Arc;

use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::api_keys::bits;
use brain_metadata::tables::entity_mention::{SubjectId, FIXTURE_SUBJECT};
use brain_metadata::tables::memory::MemorySubject;
use brain_ops::handlers::encode::{PreparedNativeEncode, ValidatedNativeEncode};
use brain_ops::test_support::run_in_glommio;
use brain_ops::RequestCaller;
use brain_protocol::EncodeRequest;

#[allow(dead_code)]
mod published_space {
    include!("support/published_space.rs");
}

use published_space::{PublishedSpace, NAMESPACE_NAME};

const SPACE: &str = "encode";

struct ZeroDispatcher;

impl Dispatcher for ZeroDispatcher {
    fn embed<'a>(&'a self, _t: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move { Ok([0.0; VECTOR_DIM]) })
    }
    fn embed_batch<'a>(&'a self, t: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move { Ok(vec![[0.0; VECTOR_DIM]; t.len()]) })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0xAB; 16]
    }
}

fn build_fixture() -> PublishedSpace {
    PublishedSpace::new(Arc::new(ZeroDispatcher), &[SPACE])
}

fn caller(fix: &PublishedSpace, subject: SubjectId) -> RequestCaller {
    RequestCaller::from_scope(
        fix.space(SPACE),
        [0x66; 16],
        subject.to_bytes(),
        NAMESPACE_NAME.into(),
        bits::FULL,
    )
    .with_space_string(SPACE.into())
}

fn encode_req(request_id: [u8; 16], text: &str) -> EncodeRequest {
    EncodeRequest {
        text: text.into(),
        session_id: 42,
        request_id,
        txn_id: None,
        occurred_at_unix_nanos: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: true,
    }
}

async fn prepare_as(
    fix: &PublishedSpace,
    caller: RequestCaller,
    rid: u8,
    text: &str,
) -> PreparedNativeEncode {
    let space = fix.space(SPACE);
    let ctx = fix.context_for(space);
    ValidatedNativeEncode::new(encode_req([rid; 16], text), &caller, &ctx.planner_ctx)
        .unwrap()
        .select(ctx, fix.namespace(), fix.read(space).identity())
        .await
        .expect("encode preparation must succeed")
}

/// §3c: "A first-party write names itself." The row carries the credential's
/// own identity, so destroying that subject's data key reaches exactly the
/// memories it wrote — and §12a puts a first-party key at `ASSERTED`, because
/// the tenant vouched for the content.
#[test]
fn a_first_party_encode_files_the_memory_under_its_own_credential_identity() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let prepared = prepare_as(
            &fix,
            caller(&fix, FIXTURE_SUBJECT),
            1,
            "a first-party memory",
        )
        .await;
        assert_eq!(
            prepared.subject().map(MemorySubject::subject),
            Some(FIXTURE_SUBJECT),
            "a first-party write names itself, so the row carries the credential's own subject"
        );
        assert_eq!(
            prepared.tier(),
            brain_core::TrustTier::Asserted,
            "a first-party key asserting explicitly is ASSERTED (§12a's ceiling table)"
        );
    })
}

/// Two first-party credentials produce two memories under two subjects, so
/// one subject's erasure reaches its own memories and not the other's.
#[test]
fn a_second_writers_encode_is_filed_under_a_different_subject() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let second = caller(&fix, SubjectId::from_bytes([0xB2; 16]));

        let first = prepare_as(&fix, caller(&fix, FIXTURE_SUBJECT), 2, "alice's memory").await;
        let other = prepare_as(&fix, second, 3, "bob's memory").await;

        assert_eq!(
            first.subject().map(MemorySubject::subject),
            Some(FIXTURE_SUBJECT)
        );
        assert_eq!(
            other.subject().map(MemorySubject::subject),
            Some(SubjectId::from_bytes([0xB2; 16]))
        );
        assert_ne!(
            first.subject().map(MemorySubject::subject),
            other.subject().map(MemorySubject::subject),
            "two credentials' memories under one subject puts both beyond the reach of either \
             erasure"
        );
    })
}

/// A delegated selector that names no end user leaves the row with no
/// subject — and §12a: "delegated `ENCODE` is `OBSERVED` by construction",
/// because a channel that recorded what was said has not vouched for it.
///
/// The memory is still written. What is refused is the attribution, and with
/// it the typed-graph half of its extraction: there is no identity to seal a
/// spelling under, and filing every end user's spellings under the delegating
/// credential would put one identity on all of them.
#[test]
fn a_delegated_encode_naming_no_subject_files_none_and_is_observed() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let prepared = prepare_as(
            &fix,
            caller(&fix, FIXTURE_SUBJECT).delegated(None),
            4,
            "a delegated memory",
        )
        .await;
        assert_eq!(
            prepared.subject().map(MemorySubject::subject),
            None,
            "a delegation that names no end user must carry no subject rather than the \
             delegating credential's"
        );
        assert_eq!(
            prepared.tier(),
            brain_core::TrustTier::Observed,
            "a delegated ENCODE is OBSERVED by construction (§12a)"
        );
    })
}

/// A delegated write names the end user its selector names, and the row is
/// filed under that end user.
///
/// This is what a hosted deployment buys with the subject: every tenant is
/// multiplexed over one service principal, so without it the only identity on
/// the row would be the gateway's — one subject for every end user of every
/// tenant, which is an identity no erasure may destroy and therefore an
/// erasure that can never run.
#[test]
fn a_delegated_encode_naming_a_subject_files_the_memory_under_that_subject() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let caller = caller(&fix, FIXTURE_SUBJECT);
        let subject =
            SubjectId::derive_from_string(NAMESPACE_NAME, caller.space_id, "end-user-42").unwrap();
        let prepared = prepare_as(
            &fix,
            caller.delegated(Some(subject)),
            6,
            "an end user's memory",
        )
        .await;
        assert_eq!(
            prepared.subject().map(MemorySubject::subject),
            Some(subject),
            "the row belongs to the end user the selector named"
        );
        assert_ne!(
            prepared.subject().map(MemorySubject::subject),
            Some(FIXTURE_SUBJECT),
            "and never to the service principal that carried it"
        );
        assert_eq!(
            prepared.tier(),
            brain_core::TrustTier::Observed,
            "naming a subject is a data-partitioning claim and raises no tier"
        );
    })
}

/// Two end users under one service principal are two subjects, so one end
/// user's erasure destroys that end user's memories and leaves the other's.
#[test]
fn two_delegated_end_users_are_filed_under_two_subjects() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let space_id = fix.space(SPACE);
        let subject = move |name: &str| {
            SubjectId::derive_from_string(NAMESPACE_NAME, space_id, name)
                .expect("a printable-ASCII subject")
        };

        let alice = prepare_as(
            &fix,
            caller(&fix, FIXTURE_SUBJECT).delegated(Some(subject("alice"))),
            7,
            "alice said this",
        )
        .await;
        let bob = prepare_as(
            &fix,
            caller(&fix, FIXTURE_SUBJECT).delegated(Some(subject("bob"))),
            8,
            "bob said this",
        )
        .await;

        assert_eq!(
            alice.subject().map(MemorySubject::subject),
            Some(subject("alice"))
        );
        assert_eq!(
            bob.subject().map(MemorySubject::subject),
            Some(subject("bob"))
        );
        assert_ne!(
            alice.subject().map(MemorySubject::subject),
            bob.subject().map(MemorySubject::subject),
            "two end users' memories under one subject puts both beyond the reach of either \
             erasure"
        );
    })
}

/// §3c: "An all-zero subject is refused rather than accepted as 'unset'."
///
/// A credential bound to no user carries the all-zero id, which names the
/// knowledge base — no contributing end user, reached by no erasure. The row
/// therefore names no subject rather than naming the knowledge base, so
/// nothing a machine credential writes becomes content no erasure can
/// destroy.
#[test]
fn a_credential_bound_to_no_user_names_no_subject_rather_than_the_knowledge_base() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let machine = caller(&fix, SubjectId::KNOWLEDGE_BASE);
        let prepared = prepare_as(&fix, machine, 5, "a machine credential's memory").await;
        assert_eq!(
            prepared.subject().map(MemorySubject::subject),
            None,
            "the all-zero credential identity is the knowledge-base subject and must not be \
             carried onto a memory row"
        );
        assert_ne!(
            prepared.subject().map(MemorySubject::subject),
            Some(SubjectId::KNOWLEDGE_BASE),
            "a row filed under the knowledge-base subject is content no erasure reaches"
        );
    })
}
