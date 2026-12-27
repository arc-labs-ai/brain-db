#![cfg(target_os = "linux")]

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use brain_core::nodes::source_context::SourceIdentity;
use brain_metadata::tables::memory::{
    MemoryMetadata, MemorySubject, MemoryVersion, MEMORIES_TABLE,
};
use brain_metadata::{RecordStamp, RowScope, VersionRead, VersionWriter};
use brain_protocol::ops::memory::MAX_EXCHANGE_TEXT_BYTES;
use brain_protocol::{EncodeRequest, MemoryKindWire, RequestBody, ResponseBody};
use brain_server::config;
use redb::ReadableTable;

mod receipt_support;
mod support_derived;
mod support_exchange;
mod support_harness;

use support_derived::{active_records, Client, Space};
use support_exchange::{
    boot, clear_exchange_links, connect, encode, exchange, hit, recall, request, turn, SESSION,
    SPACE, SUBJECT,
};

static FIXTURE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
const SPEAKER: &str = "Álice Quinn";

#[tokio::test]
async fn exchange_admission_and_replay_preserve_scope_and_order() {
    let _fixture = FIXTURE.lock().await;
    let data = tempfile::tempdir().expect("isolated exchange data");
    let (server, mut client) = boot(data.path()).await;
    client.create_space(SPACE, SUBJECT).await;
    let other = Space::new(SPACE.namespace, "other");
    client.create_space(other, SUBJECT).await;
    drop(client);
    server.stop().await;
    let (_, records) = active_records(data.path(), SPACE, None);
    let before = data.path().join("before-turns.redb");
    std::fs::copy(&records, &before).expect("snapshot empty generation");

    let (server, mut client) = boot(data.path()).await;
    let first = turn(&mut client, "antecedent conversation").await;
    encode(
        &mut client,
        other,
        SUBJECT,
        SESSION,
        "foreign generation",
        None,
    )
    .await;
    let middle = turn(&mut client, "anchor conversation").await;
    encode(
        &mut client,
        SPACE,
        "other-reader",
        SESSION,
        "foreign subject",
        None,
    )
    .await;
    encode(
        &mut client,
        SPACE,
        SUBJECT,
        SESSION + 1,
        "foreign session",
        None,
    )
    .await;
    let last = turn(&mut client, "reply conversation").await;

    // A different custody subject in the same session interrupts adjacency.
    let expected = [first, middle];
    exchange(
        &hit_for(&mut client, "anchor conversation", middle).await,
        &expected,
    );
    exchange(
        &hit_for(&mut client, "reply conversation", last).await,
        &[last],
    );
    drop(client);
    server.stop().await;

    assert_stored_links(data.path(), middle, [Some(first), None]);
    assert_stored_links(data.path(), last, [None, None]);

    std::fs::copy(&before, &records).expect("restore empty generation for WAL replay");
    for _ in 0..2 {
        let (server, mut client) = boot(data.path()).await;
        exchange(
            &hit_for(&mut client, "anchor conversation", middle).await,
            &expected,
        );
        exchange(
            &hit_for(&mut client, "reply conversation", last).await,
            &[last],
        );
        drop(client);
        server.stop().await;
        assert_stored_links(data.path(), middle, [Some(first), None]);
        assert_stored_links(data.path(), last, [None, None]);
    }
}

async fn hit_for(client: &mut Client, cue: &str, id: u128) -> brain_protocol::MemoryResult {
    let mut hits = recall(client, request(cue, 10)).await;
    let index = hits
        .iter()
        .position(|hit| hit.memory_id == id)
        .expect("ranked source");
    hits.remove(index)
}

#[tokio::test]
async fn forgotten_exchange_member_is_absent_live_and_after_replay() {
    let _fixture = FIXTURE.lock().await;
    let data = tempfile::tempdir().expect("isolated exchange data");
    let (server, mut client) = boot(data.path()).await;
    client.create_space(SPACE, SUBJECT).await;
    let first = turn(&mut client, "conversation antecedent").await;
    let anchor = turn(&mut client, "conversation anchor").await;
    let next = turn(&mut client, "conversation reply").await;
    exchange(
        &hit_for(&mut client, "conversation anchor", anchor).await,
        &[first, anchor, next],
    );
    drop(client);
    server.stop().await;

    let (_, records) = active_records(data.path(), SPACE, None);
    let before = data.path().join("before-forget.redb");
    std::fs::copy(&records, &before).expect("snapshot exchange before FORGET");
    let (server, mut client) = boot(data.path()).await;
    client.forget(SPACE, SUBJECT, first).await;
    assert_forgotten(&mut client, first, anchor, next).await;
    drop(client);
    server.stop().await;
    assert_stored_links(data.path(), anchor, [None, Some(next)]);

    std::fs::copy(&before, &records).expect("restore pre-FORGET generation for WAL replay");
    let (server, mut client) = boot(data.path()).await;
    assert_forgotten(&mut client, first, anchor, next).await;
    drop(client);
    server.stop().await;
    assert_stored_links(data.path(), anchor, [None, Some(next)]);
}

async fn assert_forgotten(client: &mut Client, forgotten: u128, anchor: u128, next: u128) {
    let hits = recall(client, request("conversation", 10)).await;
    assert!(hits.iter().all(|hit| hit.memory_id != forgotten
        && hit
            .exchange
            .iter()
            .all(|member| member.memory_id != forgotten)));
    exchange(hit(&hits, anchor), &[anchor, next]);
    exchange(hit(&hits, next), &[anchor, next]);
}

fn assert_stored_links(data: &std::path::Path, anchor: u128, expected: [Option<u128>; 2]) {
    let (_, records) = active_records(data, SPACE, None);
    let db = brain_metadata::MetadataDb::open(records).expect("read stopped generation");
    let txn = db.read_txn().expect("read exchange links");
    let table = txn.open_table(MEMORIES_TABLE).expect("open memory rows");
    let anchor = table
        .get(support_derived::memory_bytes(anchor))
        .expect("read anchor")
        .expect("live anchor");
    assert_eq!(
        anchor.value().exchange_neighbours(),
        expected.map(|id| id.map(brain_core::MemoryId::from_raw))
    );
}

static LOOKUPS: Mutex<BTreeMap<u64, usize>> = Mutex::new(BTreeMap::new());

struct ExchangeLookups;

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for ExchangeLookups {
    fn on_event(&self, event: &tracing::Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
        if event.metadata().target() == "brain_planner::exchange_lookup" {
            event.record(&mut ExchangeLookups);
        }
    }
}

impl tracing::field::Visit for ExchangeLookups {
    fn record_debug(&mut self, _: &tracing::field::Field, _: &dyn std::fmt::Debug) {}

    fn record_u64(&mut self, field: &tracing::field::Field, slot: u64) {
        if field.name() == "anchor_slot" {
            let mut lookups = LOOKUPS.lock().expect("lookup counts");
            *lookups.entry(slot).or_default() += 1;
        }
    }
}

fn take_lookups() -> BTreeMap<u64, usize> {
    std::mem::take(&mut *LOOKUPS.lock().expect("lookup counts"))
}

#[tokio::test]
async fn exchange_hydration_preserves_rank_count_and_lookup_budget() {
    let _fixture = FIXTURE.lock().await;
    use tracing_subscriber::prelude::*;

    tracing::subscriber::set_global_default(tracing_subscriber::registry().with(ExchangeLookups))
        .expect("install lookup counter");

    for corpus_size in [8, 80] {
        let data = tempfile::tempdir().expect("isolated exchange data");
        let (server, mut client) = boot(data.path()).await;
        client.create_space(SPACE, SUBJECT).await;
        let text = "é".repeat(MAX_EXCHANGE_TEXT_BYTES / 2);
        let mut written = Vec::new();
        for n in 0..corpus_size {
            written.push(turn(&mut client, &format!("quasar {n} {text}")).await);
        }
        // The lexical lane merges the committed text index with the postings
        // of writes past its frontier, ranking each side by its own score, so
        // tied hits order by where that frontier stands. Both recalls compared
        // below run after a restart, over one fully indexed corpus.
        drop(client);
        server.stop().await;
        let (server, mut client) = boot(data.path()).await;
        let req = request("quasar", 4);
        take_lookups();
        let hydrated = recall(&mut client, req.clone()).await;
        let mut lookups = take_lookups();
        assert_eq!(hydrated.len(), 4);
        for h in &hydrated {
            let slot = brain_core::MemoryId::from_raw(h.memory_id).slot();
            let count = lookups.remove(&slot).expect("lookups for ranked anchor");
            assert!(count <= 2, "{count} lookups for anchor slot {slot}");
            let index = written
                .iter()
                .position(|id| *id == h.memory_id)
                .expect("encoded hit");
            exchange(
                h,
                &written[index.saturating_sub(1)..=(index + 1).min(written.len() - 1)],
            );
            assert_eq!(
                h.exchange
                    .iter()
                    .map(|member| member.text.len())
                    .sum::<usize>(),
                MAX_EXCHANGE_TEXT_BYTES
            );
        }
        // Selection reads candidates in rank order only until the answer is
        // full, so an anchor it skipped as a repeated window ranks between
        // returned hits.
        let slots = hydrated
            .iter()
            .map(|h| brain_core::MemoryId::from_raw(h.memory_id).slot());
        let ranked = slots.clone().min().expect("hits")..=slots.max().expect("hits");
        assert!(
            lookups
                .iter()
                .all(|(slot, count)| *count <= 2 && ranked.contains(slot)),
            "lookups were issued past the returned hits {ranked:?}: {lookups:?}"
        );
        drop(client);
        server.stop().await;

        clear_exchange_links(data.path());
        let (server, mut client) = boot(data.path()).await;
        let baseline = recall(&mut client, req).await;
        assert!(take_lookups().is_empty());
        let ids = |hits: &[brain_protocol::MemoryResult]| {
            hits.iter().map(|h| h.memory_id).collect::<Vec<_>>()
        };
        let ranks = |hits: &[brain_protocol::MemoryResult]| {
            hits.iter()
                .map(|h| {
                    (
                        brain_core::MemoryId::from_raw(h.memory_id).slot(),
                        h.similarity_score,
                        h.fused_score,
                        h.contributing_retrievers.clone(),
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(
            ids(&hydrated),
            ids(&baseline),
            "ordered ids at {corpus_size} turns: {:?} vs {:?}",
            ranks(&hydrated),
            ranks(&baseline)
        );
        drop(client);
        server.stop().await;
    }
}

#[tokio::test]
async fn exchange_materialization_makes_no_model_calls() {
    let _fixture = FIXTURE.lock().await;
    let data = tempfile::tempdir().expect("isolated exchange data");
    let model = support_harness::KeywordDispatcher::new(&[("conversation", 1)], [7; 16]);
    let server = support_harness::start_with_real_keystore_with_dispatcher_drain_disabled(
        data.path(),
        model.clone(),
    )
    .await;
    let mut client = connect(&server).await;
    client.create_space(SPACE, SUBJECT).await;
    // Each memory's embedding follows its acknowledgement; count calls once it lands.
    encode(&mut client, SPACE, SUBJECT, 0, "conversation control", None).await;
    client.wait_embedded(SPACE, SUBJECT).await;
    let control_calls = model.calls_matching(|_| true);
    let first = turn(&mut client, "conversation start").await;
    client.wait_embedded(SPACE, SUBJECT).await;
    assert_eq!(model.calls_matching(|_| true), 2 * control_calls);
    let second = turn(&mut client, "conversation finish").await;
    client.wait_embedded(SPACE, SUBJECT).await;
    assert_eq!(model.calls_matching(|_| true), 3 * control_calls);
    exchange(
        &hit_for(&mut client, "conversation finish", second).await,
        &[first, second],
    );
    drop(client);
    server.stop().await;
}

#[tokio::test]
async fn recall_without_session_ordinal_returns_matched_singleton() {
    let _fixture = FIXTURE.lock().await;
    let data = tempfile::tempdir().expect("isolated exchange data");
    let (server, mut client) = boot(data.path()).await;
    client.create_space(SPACE, SUBJECT).await;
    turn(&mut client, "conversation previous").await;
    let id = encode(
        &mut client,
        SPACE,
        SUBJECT,
        0,
        "conversation singleton",
        None,
    )
    .await;
    let other = encode(
        &mut client,
        SPACE,
        SUBJECT,
        0,
        "conversation other unnumbered",
        None,
    )
    .await;
    turn(&mut client, "conversation next").await;
    exchange(
        &hit_for(&mut client, "conversation singleton", id).await,
        &[id],
    );
    exchange(
        &hit_for(&mut client, "conversation other unnumbered", other).await,
        &[other],
    );
    drop(client);
    server.stop().await;
}

#[tokio::test]
async fn exchange_omits_neighbours_outside_explicit_filters() {
    let _fixture = FIXTURE.lock().await;
    let data = tempfile::tempdir().expect("isolated exchange data");
    let (server, mut client) = boot(data.path()).await;
    client.create_space(SPACE, SUBJECT).await;
    let now = u64::try_from(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("Unix time")
            .as_nanos(),
    )
    .expect("nanoseconds fit u64");
    let earlier = encode(
        &mut client,
        SPACE,
        SUBJECT,
        SESSION,
        "conversation previous",
        Some(now - 10_000_000_000),
    )
    .await;
    let anchor = encode(
        &mut client,
        SPACE,
        SUBJECT,
        SESSION,
        "conversation anchor",
        Some(now),
    )
    .await;
    exchange(
        &hit_for(&mut client, "conversation anchor", anchor).await,
        &[earlier, anchor],
    );
    drop(client);
    server.stop().await;

    set_neighbour_filter_fixture(data.path(), earlier);
    let (server, mut client) = boot(data.path()).await;
    exchange(
        &hit_for(&mut client, "conversation anchor", anchor).await,
        &[earlier, anchor],
    );
    let mut kind = request("conversation anchor", 10);
    kind.kinds = vec![MemoryKindWire::Episodic];
    exchange(hit(&recall(&mut client, kind).await, anchor), &[anchor]);

    let mut salience = request("conversation anchor", 10);
    salience.salience_floor = 0.25;
    exchange(hit(&recall(&mut client, salience).await, anchor), &[anchor]);
    drop(client);
    server.stop().await;
}

fn set_neighbour_filter_fixture(data: &std::path::Path, neighbour: u128) {
    // Native ENCODE creates episodic rows at a fixed initial salience.
    let (_, records) = active_records(data, SPACE, None);
    let db = brain_metadata::MetadataDb::open(records).expect("open stopped generation");
    let txn = db.write_txn().expect("begin fixture write");
    {
        let mut table = txn.open_table(MEMORIES_TABLE).expect("open memory rows");
        let key = support_derived::memory_bytes(neighbour);
        let source = table
            .get(key)
            .expect("read neighbour")
            .expect("encoded neighbour")
            .value();
        let subject =
            MemorySubject::for_scope(source.namespace(), source.space_id(), source.subject())
                .expect("valid source subject");
        let mut replacement = MemoryMetadata::new_active(
            source.memory_id(),
            source.namespace(),
            source.space_id(),
            source.session(),
            source.slot_id,
            source.slot_version,
            subject,
            source.tier().expect("valid source tier"),
            brain_core::MemoryKind::Semantic,
            source.embedding_model_fp,
            0.1,
            source.text_size,
            source.ingested_at,
        )
        .with_sealed_source_context(source.sealed_source_context().to_vec())
        .with_encoded_at_lsn(source.encoded_at_lsn);
        replacement.set_session_ordinal(source.session_ordinal().expect("numbered turn"));
        replacement.set_exchange(source.exchange());
        let scope = RowScope::new(source.namespace(), source.space_id());
        let read = db.read_txn().expect("read fixture publication");
        let current = VersionRead::open(&read, scope, None)
            .unwrap()
            .record()
            .expect("encoded fixture publication");
        let (lsn, ordinal) = current.wal_order();
        let record = RecordStamp::new(current.recorded_at(), lsn, ordinal + 1);
        table
            .insert(key, &replacement)
            .expect("write filter fixture");
        MemoryVersion::publish(
            &mut VersionWriter::open(&txn, scope).unwrap(),
            record,
            &replacement,
        )
        .expect("publish filter fixture");
    }
    txn.commit().expect("commit filter fixture");
}

#[tokio::test]
async fn encode_speaker_round_trips_and_replays() {
    let _fixture = FIXTURE.lock().await;
    let data = tempfile::tempdir().expect("isolated speaker data");
    let (server, mut client) = boot(data.path()).await;
    client.create_space(SPACE, SUBJECT).await;
    drop(client);
    server.stop().await;
    let (_, records) = active_records(data.path(), SPACE, None);
    let before = data.path().join("before-speaker.redb");
    std::fs::copy(&records, &before).expect("snapshot empty generation");

    let (server, mut client) = boot(data.path()).await;
    let (_, response) = client.call(RequestBody::Encode(speaker_request())).await;
    let ResponseBody::Encode(response) = response else {
        panic!("ENCODE failed: {response:?}");
    };
    let authored = response.memory_id;
    let anonymous = turn(&mut client, "conversation reply").await;
    assert_speakers(&mut client, authored, anonymous).await;
    drop(client);
    server.stop().await;

    std::fs::copy(&before, &records).expect("restore empty generation for WAL replay");
    let (server, mut client) = boot(data.path()).await;
    assert_speakers(&mut client, authored, anonymous).await;
    drop(client);
    server.stop().await;
}

#[tokio::test]
async fn speaker_field_does_not_change_text_statistics() {
    use brain_protocol::RetrieverNameWire;

    let _fixture = FIXTURE.lock().await;
    let data = tempfile::tempdir().expect("isolated speaker data");
    let (server, mut client) = boot(data.path()).await;
    client.create_space(SPACE, SUBJECT).await;
    let (_, response) = client.call(RequestBody::Encode(speaker_request())).await;
    let ResponseBody::Encode(response) = response else {
        panic!("ENCODE failed: {response:?}");
    };
    let authored = response.memory_id;
    let anonymous = turn(&mut client, "conversation reply").await;

    let (_, response) = client
        .call(RequestBody::Recall(brain_protocol::RecallRequest {
            trace: true,
            ..request("conversation", 10)
        }))
        .await;
    let ResponseBody::Recall(response) = response else {
        panic!("RECALL failed: {response:?}");
    };
    let fusion = response.trace.expect("trace").fusion.expect("fusion");
    let lexical_score = |id| {
        fusion
            .items
            .iter()
            .find(|item| item.memory_id == id)
            .expect("fused memory")
            .lane_scores
            .iter()
            .find(|(lane, _)| *lane == RetrieverNameWire::Lexical)
            .expect("lexical score")
            .1
    };
    assert_eq!(lexical_score(authored), lexical_score(anonymous));
    assert_eq!(
        hit_for(&mut client, "Who is ÁLICE Quinn?", authored)
            .await
            .speaker
            .as_deref(),
        Some(SPEAKER)
    );
    server.stop().await;
}

async fn assert_speakers(client: &mut Client, authored: u128, anonymous: u128) {
    let result = hit_for(client, "álice quinn", authored).await;
    assert_eq!(result.text, "conversation anchor");
    assert_eq!(result.speaker.as_deref(), Some(SPEAKER));
    exchange(&result, &[authored, anonymous]);
    assert_eq!(result.exchange[0].speaker.as_deref(), Some(SPEAKER));
    assert_eq!(result.exchange[1].speaker, None);
    let result = hit_for(client, "conversation reply", anonymous).await;
    assert_eq!(result.speaker, None);
}

fn speaker_request() -> EncodeRequest {
    let speaker = SourceIdentity::new(SPEAKER.into()).expect("valid speaker");
    let source_context = brain_core::nodes::SourceContext::new(
        brain_core::nodes::SourceContextParts {
            created_at: None,
            creator: Some(speaker),
            submitter: None,
            audience: Vec::new(),
            source: None,
            attachments: Vec::new(),
            lang: None,
            region: None,
            segments: Vec::new(),
        },
        "conversation anchor",
    )
    .expect("valid source context");
    EncodeRequest {
        source_context: Some((&source_context).into()),
        text: "conversation anchor".into(),
        session_id: SESSION,
        txn_id: None,
        act_as: SPACE.act_as(SUBJECT),
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    }
}

#[tokio::test]
async fn encode_refuses_invalid_creators() {
    use brain_protocol::envelope::RequestEnvelope;
    use brain_protocol::{ErrorCodeWire, Opcode};
    use ciborium::Value;

    let _fixture = FIXTURE.lock().await;
    let data = tempfile::tempdir().expect("isolated speaker data");
    let server = support_harness::start_with_real_keystore_drain_disabled(data.path()).await;
    let mut client = receipt_support::connect(&server).await;
    receipt_support::create_space(&mut client).await;
    for (stream_id, speaker) in
        [3, 5, 7]
            .into_iter()
            .zip(["é".repeat(129), "alice\nbob".into(), " ".into()])
    {
        let request = EncodeRequest {
            act_as: None,
            ..speaker_request()
        };
        let mut body = Value::serialized(&request).expect("encode fixture body");
        let (_, source_context) = body
            .as_map_mut()
            .expect("ENCODE body map")
            .iter_mut()
            .find(|(key, _)| key.as_text() == Some("source_context"))
            .expect("source context field");
        *source_context = Value::Map(vec![(Value::Text("creator".into()), Value::Text(speaker))]);

        let mut payload = Vec::new();
        RequestEnvelope::default()
            .encode_into(&mut payload)
            .expect("request envelope");
        ciborium::into_writer(&body, &mut payload).expect("encode invalid speaker body");
        let (_, response) =
            receipt_support::raw_call(&mut client, stream_id, Opcode::EncodeReq, payload).await;
        let ResponseBody::Error(error) = response else {
            panic!("invalid creator accepted: {response:?}");
        };
        assert_eq!(error.code, ErrorCodeWire::MalformedPayload, "{error:?}");
        assert!(
            error.message.contains("source identity name"),
            "the refusal names the source identity rule: {error:?}"
        );
    }
    let recall = RequestBody::Recall(brain_protocol::RecallRequest {
        act_as: None,
        ..request("conversation anchor", 10)
    });
    let (_, response) =
        receipt_support::call(&mut client, 9, recall, RequestEnvelope::default()).await;
    let ResponseBody::Recall(response) = response else {
        panic!("RECALL failed: {response:?}");
    };
    assert!(response.is_final);
    assert!(response.memories.is_empty());
    drop(client);
    server.stop().await;
}

#[tokio::test]
async fn recall_untraced_shape_unchanged() {
    let _fixture = FIXTURE.lock().await;
    let data = tempfile::tempdir().expect("isolated recall data");
    let (server, mut client) = boot(data.path()).await;
    client.create_space(SPACE, SUBJECT).await;
    turn(&mut client, "conversation anchor").await;
    for traced in [false, true] {
        let mut request = request("conversation anchor", 10);
        request.trace = traced;
        let (_, response) = client
            .call(brain_protocol::RequestBody::Recall(request))
            .await;
        let brain_protocol::ResponseBody::Recall(response) = response else {
            panic!("RECALL failed: {response:?}");
        };
        if let Some(trace) = &response.trace {
            assert_eq!(
                trace.occurrence,
                brain_protocol::RecallTraceOccurrence::default()
            );
        }
        let bytes = brain_protocol::ResponseBody::Recall(response).encode();
        let wire: ciborium::Value = ciborium::from_reader(bytes.as_slice()).expect("read CBOR");
        let trace = wire
            .as_map()
            .expect("recall map")
            .iter()
            .find(|(key, _)| key.as_text() == Some("trace"));
        assert_eq!(trace.is_some(), traced);
        if let Some((_, trace)) = trace {
            let fields = trace.as_map().expect("trace map");
            assert!(fields
                .iter()
                .any(|(key, _)| key.as_text() == Some("occurrence")));
            let diagnostics = fields
                .iter()
                .find(|(key, _)| key.as_text() == Some("diagnostics"))
                .expect("graph diagnostics")
                .1
                .as_map()
                .expect("diagnostics map");
            assert!(diagnostics
                .iter()
                .any(|(key, _)| key.as_text() == Some("graph_seed_ids")));
        }
    }
    drop(client);
    server.stop().await;
}
