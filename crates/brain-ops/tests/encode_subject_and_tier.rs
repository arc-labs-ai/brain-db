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
//! Read through the real dispatcher, so what is asserted is the row the write
//! path produced and not a value a fixture handed it.

#![cfg(target_os = "linux")]

use redb::ReadableTable;
use std::sync::Arc;

use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::{IndexParams, SharedHnsw};
use brain_metadata::tables::entity_mention::{SubjectId, FIXTURE_SUBJECT};
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::MetadataDb;
use brain_ops::test_support::{run_in_glommio, single_body};
use brain_ops::{dispatch, OpsContext, RequestCaller};
use brain_planner::SharedMetadataDb;
use brain_protocol::envelope::request::{EncodeRequest, RequestBody};
use brain_protocol::envelope::response::ResponseBody;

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

struct Fixture {
    ctx: OpsContext,
    _tempdir: tempfile::TempDir,
}

fn build_fixture() -> Fixture {
    let tempdir = tempfile::tempdir().unwrap();
    let metadata: SharedMetadataDb =
        Arc::new(MetadataDb::open(tempdir.path().join("metadata.redb")).unwrap());
    let (shared, hnsw_writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
    let executor = brain_ops::test_support::keyed_executor_for_tests(
        Arc::new(ZeroDispatcher) as Arc<dyn Dispatcher>,
        shared,
        hnsw_writer,
        metadata.clone(),
        tempdir.path(),
    );
    Fixture {
        ctx: brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor),
        _tempdir: tempdir,
    }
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

/// Dispatch one ENCODE as `caller` and return the stored row.
async fn encode_as(fix: &Fixture, caller: RequestCaller, rid: u8, text: &str) -> MemoryMetadata {
    let outcome = dispatch(
        RequestBody::Encode(encode_req([rid; 16], text)),
        caller,
        &fix.ctx,
    )
    .await
    .expect("encode must succeed");
    let memory_id = match single_body(outcome) {
        ResponseBody::Encode(r) => r.memory_id,
        other => panic!("expected an Encode response, got {other:?}"),
    };
    let store = brain_ops::test_support::default_tenant_store(&fix.ctx);
    let rtxn = store.read_txn().unwrap();
    let t = rtxn.open_table(MEMORIES_TABLE).unwrap();
    let guard = t
        .get(&brain_core::MemoryId::from(memory_id).to_be_bytes())
        .unwrap()
        .expect("the committed memory row");
    guard.value()
}

/// §3c: "A first-party write names itself." The row carries the credential's
/// own identity, so destroying that subject's data key reaches exactly the
/// memories it wrote — and §12a puts a first-party key at `ASSERTED`, because
/// the tenant vouched for the content.
#[test]
fn a_first_party_encode_files_the_memory_under_its_own_credential_identity() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let row = encode_as(&fix, RequestCaller::for_tests(), 1, "a first-party memory").await;
        assert_eq!(
            row.subject(),
            Some(FIXTURE_SUBJECT),
            "a first-party write names itself, so the row carries the credential's own subject"
        );
        assert_eq!(
            row.tier().unwrap(),
            brain_core::TrustTier::Asserted,
            "a first-party key asserting explicitly is ASSERTED (§12a's ceiling table)"
        );
    })
}

/// Two first-party credentials produce two memories under two subjects, so
/// one subject's erasure reaches its own memories and not the other's.
///
/// This is the property the missing column cost: with no subject on the row
/// there was one identity for every writer, and an erasure either reached all
/// of them or none.
#[test]
fn a_second_writers_encode_is_filed_under_a_different_subject() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let mut second = RequestCaller::for_tests();
        second.user_id = [0xB2; 16];

        let first = encode_as(&fix, RequestCaller::for_tests(), 2, "alice's memory").await;
        let other = encode_as(&fix, second, 3, "bob's memory").await;

        assert_eq!(first.subject(), Some(FIXTURE_SUBJECT));
        assert_eq!(other.subject(), Some(SubjectId::from_bytes([0xB2; 16])));
        assert_ne!(
            first.subject(),
            other.subject(),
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
        let row = encode_as(
            &fix,
            RequestCaller::for_tests().delegated(None),
            4,
            "a delegated memory",
        )
        .await;
        assert_eq!(
            row.subject(),
            None,
            "a delegation that names no end user must carry no subject rather than the \
             delegating credential's"
        );
        assert_eq!(
            row.tier().unwrap(),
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
        let caller = RequestCaller::for_tests();
        let subject =
            SubjectId::derive_from_string("acme", caller.space_id, "end-user-42").unwrap();
        let row = encode_as(
            &fix,
            caller.delegated(Some(subject)),
            6,
            "an end user's memory",
        )
        .await;
        assert_eq!(
            row.subject(),
            Some(subject),
            "the row belongs to the end user the selector named"
        );
        assert_ne!(
            row.subject(),
            Some(FIXTURE_SUBJECT),
            "and never to the service principal that carried it"
        );
        assert_eq!(
            row.tier().unwrap(),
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
        let space_id = RequestCaller::for_tests().space_id;
        let subject = move |name: &str| {
            SubjectId::derive_from_string("acme", space_id, name)
                .expect("a printable-ASCII subject")
        };

        let alice = encode_as(
            &fix,
            RequestCaller::for_tests().delegated(Some(subject("alice"))),
            7,
            "alice said this",
        )
        .await;
        let bob = encode_as(
            &fix,
            RequestCaller::for_tests().delegated(Some(subject("bob"))),
            8,
            "bob said this",
        )
        .await;

        assert_eq!(alice.subject(), Some(subject("alice")));
        assert_eq!(bob.subject(), Some(subject("bob")));
        assert_ne!(
            alice.subject(),
            bob.subject(),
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
        let mut machine = RequestCaller::for_tests();
        machine.user_id = [0u8; 16];
        let row = encode_as(&fix, machine, 5, "a machine credential's memory").await;
        assert_eq!(
            row.subject(),
            None,
            "the all-zero credential identity is the knowledge-base subject and must not be \
             carried onto a memory row"
        );
        assert_ne!(
            row.subject(),
            Some(SubjectId::KNOWLEDGE_BASE),
            "a row filed under the knowledge-base subject is content no erasure reaches"
        );
    })
}
