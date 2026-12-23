#![cfg(target_os = "linux")]

//! What a memory's attachments are described as is part of what the memory
//! says: recall finds the memory by a word only its attachment's description
//! holds, returns the description with the memory and with its exchange turn,
//! and embeds the memory's meaning with it. A memory without attachments is
//! searched, returned and embedded as its text alone.

mod support_derived;
mod support_harness;

use brain_core::nodes::source_context::SourceIdentity;
use brain_core::nodes::{Attachment, SourceContext, SourceContextParts};
use brain_protocol::ops::assertion_read::AttachmentView;
use brain_protocol::{
    EncodeRequest, ExtractionMode, MemoryResult, RecallRequest, RequestBody, ResponseBody,
    RetrieverNameWire,
};
use brain_server::config;
use support_derived::{Client, Space};
use support_harness::KeywordDispatcher;

const SPACE: Space = Space::new("tenant_attachment", "dialogue");
const SUBJECT: &str = "reader";
const SESSION: u64 = 7;
const SHOWN: &str = "Check it out!";
const CAPTION: &str = "man with purple hair";
const MEDIA: &str = "image/jpeg";
const BEFORE: &str = "We went hiking yesterday";
const AFTER: &str = "Love that colour";

async fn say(client: &mut Client, speaker: &str, text: &str, attachments: &[(&str, &str)]) -> u128 {
    let source = SourceContext::new(
        SourceContextParts {
            created_at: None,
            creator: Some(SourceIdentity::new(speaker.into()).unwrap()),
            submitter: None,
            audience: Vec::new(),
            source: None,
            attachments: attachments
                .iter()
                .map(|(text, media_type)| Attachment {
                    text: (*text).into(),
                    media_type: (*media_type).into(),
                })
                .collect(),
            lang: None,
            region: None,
            segments: Vec::new(),
        },
        text,
    )
    .unwrap();
    let (_, response) = client
        .call(RequestBody::Encode(EncodeRequest {
            text: text.into(),
            session_id: SESSION,
            txn_id: None,
            source_context: Some((&source).into()),
            act_as: SPACE.act_as(SUBJECT),
            wait: brain_protocol::WaitMode::Ack,
            allow_duplicates: true,
        }))
        .await;
    let ResponseBody::Encode(response) = response else {
        panic!("ENCODE failed: {response:?}");
    };
    response.memory_id
}

async fn recall(client: &mut Client, cue: &str) -> Vec<MemoryResult> {
    let (_, response) = client
        .call(RequestBody::Recall(RecallRequest {
            cue_text: cue.into(),
            subject_name: String::new(),
            max_results: 10,
            confidence_threshold: 0.0,
            session_filter: None,
            age_bound_unix_nanos: None,
            as_of_record_time_unix_nanos: None,
            kinds: Vec::new(),
            speaker: None,
            entity: None,
            state: brain_protocol::ops::memory::MemoryListStateWire::Current,
            salience_floor: 0.0,
            include_edges: false,
            include_graph: false,
            include_text: true,
            txn_id: None,
            trace: false,
            act_as: SPACE.act_as(SUBJECT),
            scope: Default::default(),
            want: None,
            resolved_cell: None,
            claims_cursor: Vec::new(),
            event_operator: None,
            time_window: None,
        }))
        .await;
    let ResponseBody::Recall(response) = response else {
        panic!("RECALL failed: {response:?}");
    };
    response.memories
}

fn hit(hits: &[MemoryResult], id: u128) -> &MemoryResult {
    hits.iter()
        .find(|hit| hit.memory_id == id)
        .unwrap_or_else(|| panic!("memory {id} was not recalled: {hits:?}"))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_memory_is_found_by_its_attachment_description_and_returned_with_it() {
    let data = tempfile::tempdir().expect("isolated storage");
    // No keyword axes: every text embeds on its own hashed axis, so only the
    // lexical lane can bring a memory back for a cue that is not its text.
    let dispatcher = KeywordDispatcher::new(&[], [0x5a; 16]);
    let server =
        support_harness::start_with_real_keystore_with_dispatcher(data.path(), dispatcher.clone())
            .await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    client
        .create_space_extracting(SPACE, SUBJECT, ExtractionMode::Disabled)
        .await;

    let before = say(&mut client, "Nate", BEFORE, &[]).await;
    let shown = say(
        &mut client,
        "Nate",
        SHOWN,
        &[(CAPTION, MEDIA), ("   ", MEDIA)],
    )
    .await;
    let after = say(&mut client, "Joanna", AFTER, &[]).await;
    let described = vec![
        AttachmentView {
            text: CAPTION.into(),
            media_type: MEDIA.into(),
        },
        AttachmentView {
            text: "   ".into(),
            media_type: MEDIA.into(),
        },
    ];

    let hits = recall(&mut client, "purple").await;
    let found = hit(&hits, shown);
    assert!(
        found
            .contributing_retrievers
            .contains(&RetrieverNameWire::Lexical),
        "the description's word matches lexically: {found:?}"
    );
    assert_eq!(found.text, SHOWN, "the stored text is unchanged");
    assert_eq!(found.attachments, described);
    assert!(
        hits.iter().all(|other| other.memory_id == shown),
        "no other memory holds the word: {hits:?}"
    );
    for member in &found.exchange {
        if member.memory_id == shown {
            assert!(member.matched);
            assert_eq!(member.attachments, described);
        } else {
            assert!(member.attachments.is_empty(), "{member:?}");
        }
    }
    assert_eq!(
        found
            .exchange
            .iter()
            .map(|member| member.memory_id)
            .collect::<Vec<_>>(),
        [before, shown, after],
        "the exchange holds the attached turn between its neighbours"
    );

    let hits = recall(&mut client, "hiking").await;
    let plain = hit(&hits, before);
    assert!(plain.attachments.is_empty());
    let wire = ciborium::Value::serialized(plain).expect("hit serializes");
    let fields = wire.as_map().expect("a hit is a map");
    assert!(
        fields
            .iter()
            .all(|(name, _)| name.as_text() != Some("attachments")),
        "a memory without attachments carries no attachments field: {wire:?}"
    );
    let wire = ciborium::Value::serialized(found).expect("hit serializes");
    assert!(
        wire.as_map()
            .expect("a hit is a map")
            .iter()
            .any(|(name, _)| name.as_text() == Some("attachments")),
        "a memory with attachments carries them: {wire:?}"
    );
    let shown_member = plain
        .exchange
        .iter()
        .find(|member| member.memory_id == shown)
        .expect("the attached turn follows in the exchange");
    assert_eq!(shown_member.attachments, described);
    hit(&recall(&mut client, "colour").await, after);

    client.wait_embedded(SPACE, SUBJECT).await;
    let embedded = dispatcher.embedded();
    assert!(
        embedded.contains(&format!("Nate: {SHOWN}\n{CAPTION}")),
        "the meaning embeds with the description, blank ones skipped: {embedded:?}"
    );
    assert!(
        embedded.contains(&format!("Nate: {BEFORE}")),
        "a memory without attachments embeds as before: {embedded:?}"
    );

    drop(client);
    server.stop().await;
}
