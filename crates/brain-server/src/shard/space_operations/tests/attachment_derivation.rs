//! A memory's attachment descriptions are derivation input: the composer
//! reads them after the stored text, their bytes count toward the memory's
//! resident charge, and facts citing them commit and read back.

use brain_core::nodes::{Attachment, SourceContext, SourceContextParts};
use brain_workers::workers::{DerivationMemberOutcome, SpaceDerivationPort as _};

use super::super::adapters::SpaceDerivationAdapter;
use super::derivation::target;
use super::*;

const SAID: &str = "Look at this.";
const CAPTION: &str = "Acme Corporation end Springfield.";

/// Write `slot`'s memory as `SAID` by Nate with a photo described `CAPTION`.
async fn encode_with_caption(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    drain: &flume::Receiver<WalAppendMessage>,
    slot: u64,
    lsn: u64,
) {
    let identity = fixture.first;
    let caller = fixture.caller(identity, Some(SubjectId::from_bytes([9; 16])));
    let request = RequestId::from([slot as u8; 16]);
    let source = SourceContext::new(
        SourceContextParts {
            created_at: None,
            creator: Some(
                brain_core::nodes::source_context::SourceIdentity::new("Nate".into()).unwrap(),
            ),
            submitter: None,
            audience: Vec::new(),
            source: None,
            attachments: vec![Attachment {
                text: CAPTION.into(),
                media_type: "image/jpeg".into(),
            }],
            lang: None,
            region: None,
            segments: Vec::new(),
        },
        SAID,
    )
    .unwrap();
    let write = Write::single(
        WriteId::from_request(request, identity.space()),
        identity.space(),
        Phase::UpsertMemory {
            source_context: Some(source),
            id: fixture.memory(slot),
            text: SAID.into(),
            vector: Some(Box::new(VECTOR)),
            kind: MemoryKind::Episodic,
            salience: Salience::default(),
            session_id: SessionId::NONE,
            subject: MemorySubject::for_scope(
                fixture.namespace,
                identity.space(),
                caller.mention_subject(),
            )
            .unwrap(),
            tier: caller.trust_tier(),
            ingested_at: 100,
            arena_slot: slot,
            embedding_model_fp: [1; 16],
            content_hash: None,
            deduplicate: false,
        },
    )
    .with_namespace(fixture.namespace)
    .with_request_hash([11; 32]);
    let intent =
        SpaceEncodeIntent::new(identity, fixture.stores.catalog(), request, write).unwrap();
    let write = glommio::spawn_local(owner.clone().persist_encode(caller, intent));
    deliver(drain.recv_async().await.unwrap(), owner, Lsn(lsn));
    write.await.unwrap();
}

#[test]
fn a_caption_is_derivation_input_and_its_facts_commit_and_read_back() {
    let fixture = Fixture::with_assertion_schema();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        encode_with_caption(&fixture, &owner, &drain, 1, 2).await;
        let first = target(&fixture, fixture.first);
        let memory = fixture.memory(1);

        let input = queued_input(&owner, first, memory).await;
        let active = input.active().unwrap();
        let derived = format!("{SAID}\n\n{CAPTION}");
        assert_eq!(&**active.text(), derived.as_str());
        assert_eq!(
            active.text().len(),
            SAID.len() + 2 + CAPTION.len(),
            "the resident charge reads the caption's bytes with the stored text"
        );

        let member = AssertionFixture::ORGANIZATION.member(&input);
        let adapter = SpaceDerivationAdapter::new(owner.clone());
        let commit = glommio::spawn_local(async move {
            adapter
                .commit_batch(
                    first,
                    vec![member],
                    brain_workers::workers::CommitGate::default(),
                )
                .await
        });
        deliver(drain.recv_async().await.unwrap(), &owner, Lsn(3));
        let outcomes = commit.await.unwrap();
        let [DerivationMemberOutcome::Committed(settled)] = outcomes.as_slice() else {
            panic!("a fact citing the caption commits: {outcomes:?}");
        };
        assert_eq!(settled.counts().statements, 1);

        let caller = fixture.caller(fixture.first, Some(SubjectId::from_bytes([9; 16])));
        let inspected = owner
            .clone()
            .inspect(
                caller,
                brain_protocol::MemoryInspectRequest {
                    limit: None,
                    cursors: Default::default(),
                    trace: true,
                    memory_id: memory.raw(),
                    section_limit: None,
                    as_of: None,
                    include: Vec::new(),
                    act_as: None,
                },
            )
            .await
            .unwrap();
        assert_eq!(inspected.text, SAID, "the stored text stays the utterance");
        let assertions = inspected
            .assertion_inspect
            .expect("the committed set reads back against the derivation text");
        assert_eq!(assertions.assertions().len(), 1);
    });
}
