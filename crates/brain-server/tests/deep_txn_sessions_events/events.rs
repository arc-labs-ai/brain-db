//! SUBSCRIBE: the settlement journal and the live business feed, read with
//! bounded waits and held to the space's own replay from position 0.

use std::collections::BTreeSet;
use std::time::Duration;

use brain_protocol::*;

use crate::fixture::{
    abort, assert_contiguous, begin, business_of, commit, cursor_of, encode, forget, get, journal,
    journal_of, link, naming, no_filter, session_delete, subscribe_req, txn_id, write, Feed,
    Marker, Node, Seen, OTHER, SPACE, SUBJECT,
};
use crate::support_derived::{declare_fixture_vocabulary, Client, Space};
use crate::support_harness::{self, Server};

pub const JOURNAL_CURSOR: &str = "journal-cursor";

/// How long a space's accepted writes may take to settle on a loaded host.
const SETTLE_DEADLINE: Duration = Duration::from_secs(120);

/// Wait, bounded by [`SETTLE_DEADLINE`], until every accepted write of
/// `space` has settled.
async fn settle(client: &mut Client, space: Space) {
    let started = tokio::time::Instant::now();
    loop {
        let status = client.space_status(space, SUBJECT).await;
        if status.settled {
            return;
        }
        assert!(
            started.elapsed() < SETTLE_DEADLINE,
            "{space:?} writes did not settle within {SETTLE_DEADLINE:?}: {status:?}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// ENTITY_UPDATE to `name`: an applied edit that publishes one
/// `EntityUpdated` business event. An explicit ENTITY_CREATE publishes none
/// (06_streaming.md lists the events a write publishes).
async fn update_entity(client: &mut Client, entity: [u8; 16], name: &str) {
    match client
        .call_admitted(RequestBody::EntityUpdate(EntityUpdateRequest {
            entity_id: entity,
            canonical_name: name.into(),
            aliases: Vec::new(),
            attributes_blob: Vec::new(),
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await
    {
        (_, ResponseBody::EntityUpdate(_)) => {}
        (_, response) => panic!("ENTITY_UPDATE {name}: {response:?}"),
    }
}

/// Every Accepted lifecycle event, as `(memory, write_lsn, member)`.
fn accepted(events: &[SubscriptionJournalEvent]) -> Vec<(Option<u128>, u64, u32)> {
    events
        .iter()
        .filter_map(|event| match event {
            SubscriptionJournalEvent::Lifecycle(event)
                if event.state == LifecycleState::Accepted =>
            {
                Some((event.memory_id, event.write_lsn, event.member))
            }
            _ => None,
        })
        .collect()
}

/// Every Forgotten event, as `(memory, mode)`.
fn forgotten(events: &[SubscriptionJournalEvent]) -> Vec<(u128, ForgetMode)> {
    events
        .iter()
        .filter_map(|event| match event {
            SubscriptionJournalEvent::Forgotten(event) => Some((event.memory_id, event.mode)),
            _ => None,
        })
        .collect()
}

fn rendered(events: &[SubscriptionJournalEvent]) -> Vec<String> {
    events.iter().map(|event| format!("{event:?}")).collect()
}

/// No lifecycle transition of one write attempt is journalled twice.
fn assert_no_repeated_transition(events: &[SubscriptionJournalEvent]) {
    let mut seen = BTreeSet::new();
    for event in events {
        if let SubscriptionJournalEvent::Lifecycle(event) = event {
            let key = (
                event.write_lsn,
                event.member,
                event.attempt,
                format!("{:?}", event.state),
            );
            assert!(
                seen.insert(key),
                "a transition is journalled twice: {event:?}"
            );
        }
    }
}

mod resume {
    use super::*;

    /// The resume scenario: three writes, read from position 0 once settled.
    /// Writes the generation, the last position read and every event seen.
    pub async fn read_history(server: &Server) -> Marker {
        let mut client = Client::connect(server, &[SPACE.namespace]).await;
        for text in [
            "The harbour crane lifts ten tonnes.",
            "The harbour pilot boards at the buoy.",
            "The harbour fees rose in May.",
        ] {
            write(&mut client, SPACE, 0, text).await;
        }
        let events = journal(server, SPACE).await;
        assert!(!events.is_empty(), "three settled writes are journalled");
        assert_contiguous(&events);
        let last = cursor_of(events.last().expect("one event"));
        let mut marker = Marker::default();
        marker.put("generation", uuid::Uuid::from_bytes(last.generation));
        marker.put("position", last.position);
        for event in rendered(&events) {
            marker.put("event", event);
        }
        marker
    }

    /// Resume from the cursor the marker names, write two more memories,
    /// and hold the resumed stream and a fresh replay from 0 to what was
    /// read before the stop.
    async fn assert_resumes_exactly(node: &Node, before: &Marker) {
        let cursor = SubscriptionCursor {
            generation: *uuid::Uuid::parse_str(before.one("generation"))
                .expect("generation")
                .as_bytes(),
            position: before.one("position").parse().expect("position"),
        };
        let mut resumed = Feed::open(
            node.server(),
            subscribe_req(SPACE, no_filter(), false, Some(cursor)),
        )
        .await
        .expect("a cursor read before the stop resumes after it");
        let mut client = node.client().await;
        for text in ["The harbour opens at dawn.", "The harbour closes at dusk."] {
            write(&mut client, SPACE, 0, text).await;
        }
        settle(&mut client, SPACE).await;
        let resumed = journal_of(&resumed.drain().await);
        assert!(!resumed.is_empty(), "the two new writes are delivered");
        assert_eq!(
            cursor_of(&resumed[0]).position,
            cursor.position + 1,
            "the stream resumes at exactly the next position"
        );
        assert_contiguous(&resumed);
        for event in &resumed {
            assert_eq!(cursor_of(event).generation, cursor.generation, "{event:?}");
        }

        let full = journal(node.server(), SPACE).await;
        assert_contiguous(&full);
        assert_no_repeated_transition(&full);
        let split = full
            .iter()
            .position(|event| cursor_of(event).position > cursor.position)
            .expect("the replay holds the new writes");
        assert_eq!(
            rendered(&full[..split]),
            before.all("event"),
            "the positions read before the stop name the same events after it"
        );
        assert_eq!(
            rendered(&full[split..]),
            rendered(&resumed),
            "the resumed stream is exactly the replay's suffix"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_cursor_resumes_at_exactly_the_next_position_after_a_clean_restart() {
        let mut node = Node::start().await;
        let before = read_history(node.server()).await;
        node.reopen_clean().await;
        assert_resumes_exactly(&node, &before).await;
        node.finish().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_cursor_resumes_at_exactly_the_next_position_after_a_kill() {
        let mut node = Node::start().await;
        let before = node.killed_after(JOURNAL_CURSOR).await;
        assert_resumes_exactly(&node, &before).await;
        node.finish().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_cursor_at_the_tail_delivers_only_later_events_and_one_past_it_is_refused() {
        let node = Node::start().await;
        let before = read_history(node.server()).await;
        let tail = SubscriptionCursor {
            generation: *uuid::Uuid::parse_str(before.one("generation"))
                .expect("generation")
                .as_bytes(),
            position: before.one("position").parse().expect("position"),
        };
        let past = SubscriptionCursor {
            position: tail.position + 1,
            ..tail
        };
        let error = Feed::open(
            node.server(),
            subscribe_req(SPACE, no_filter(), false, Some(past)),
        )
        .await
        .err()
        .expect("a cursor past the tail is refused");
        assert_eq!(error.code, ErrorCodeWire::InvalidArgument, "{error:?}");

        let mut at_tail = Feed::open(
            node.server(),
            subscribe_req(SPACE, no_filter(), false, Some(tail)),
        )
        .await
        .expect("a cursor at the tail opens");
        assert!(
            at_tail.next(Duration::from_secs(1)).await.is_none(),
            "nothing at or before the tail is delivered again"
        );
        let mut client = node.client().await;
        write(&mut client, SPACE, 0, "The harbour dredging starts.").await;
        settle(&mut client, SPACE).await;
        let later = journal_of(&at_tail.drain().await);
        assert!(!later.is_empty());
        assert_eq!(cursor_of(&later[0]).position, tail.position + 1);
        assert_contiguous(&later);
        node.finish().await;
    }
}

/// The killed child's half of the resume test.
pub async fn journal_cursor_scenario(server: &Server) -> Marker {
    resume::read_history(server).await
}

mod filters {
    use super::*;

    /// A subscriber naming a filter either is refused at open, or receives
    /// no journal event of a memory the filter excludes.
    async fn assert_excludes(
        node: &Node,
        filter: SubscriptionFilter,
        excluded: impl std::future::Future<Output = Vec<u128>>,
    ) {
        let opened = Feed::open(node.server(), subscribe_req(SPACE, filter, true, None)).await;
        let mut feed = match opened {
            Ok(feed) => feed,
            Err(error) => {
                assert_eq!(error.code, ErrorCodeWire::InvalidArgument, "{error:?}");
                return;
            }
        };
        let excluded = excluded.await;
        settle(&mut node.client().await, SPACE).await;
        let events = journal_of(&feed.drain().await);
        for memory in excluded {
            assert!(
                naming(&events, memory).is_empty(),
                "the filter excludes memory {memory}, yet its journal arrived: {:?}",
                naming(&events, memory)
            );
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_session_filter_keeps_other_sessions_out_of_the_journal() {
        let node = Node::start().await;
        let mut filter = no_filter();
        filter.session_filter = Some(vec![7]);
        assert_excludes(&node, filter, async {
            let mut client = node.client().await;
            write(&mut client, SPACE, 7, "The choir rehearses Thursdays.").await;
            vec![
                write(&mut client, SPACE, 8, "The choir tours in August.")
                    .await
                    .memory_id,
            ]
        })
        .await;
        node.finish().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_kinds_filter_keeps_other_kinds_out_of_the_journal() {
        let node = Node::start().await;
        let mut filter = no_filter();
        filter.kinds = Some(vec![MemoryKindWire::Semantic]);
        assert_excludes(&node, filter, async {
            let mut client = node.client().await;
            let written = write(&mut client, SPACE, 0, "The bus left at nine today.").await;
            let row = get(&mut client, SPACE, written.memory_id)
                .await
                .expect("MEMORY_GET");
            if row.memory.kind == MemoryKindWire::Semantic as u8 {
                Vec::new()
            } else {
                vec![written.memory_id]
            }
        })
        .await;
        node.finish().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_similarity_filter_keeps_unrelated_memories_out_of_the_journal() {
        let dispatcher = support_harness::KeywordDispatcher::new(
            &[("lighthouse", 0), ("orchard", 1)],
            [0x5E; 16],
        );
        let node = Node::start_with(dispatcher).await;
        let mut client = node.client().await;
        let reference = write(&mut client, SPACE, 0, "The lighthouse keeper logs ships.").await;
        client.wait_embedded(SPACE, SUBJECT).await;
        let mut filter = no_filter();
        filter.similar_to = Some(SimilarityFilter {
            reference_memory_id: reference.memory_id,
            threshold: 0.9,
        });
        let opened = Feed::open(node.server(), subscribe_req(SPACE, filter, false, None)).await;
        if let Ok(mut feed) = opened {
            write(&mut client, SPACE, 0, "The lighthouse lamp is new.").await;
            let unrelated = write(&mut client, SPACE, 0, "The orchard ripens late.").await;
            settle(&mut client, SPACE).await;
            let events = journal_of(&feed.drain().await);
            assert!(
                naming(&events, unrelated.memory_id).is_empty(),
                "a memory at cosine 0 to the reference reached a 0.9 filter: {events:?}"
            );
        }
        node.finish().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_empty_kinds_list_filters_nothing_like_an_empty_memory_id_list() {
        let node = Node::start().await;
        let types = declare_fixture_vocabulary(node.server(), SPACE, SUBJECT).await;
        let mut reference = Feed::open(
            node.server(),
            subscribe_req(SPACE, no_filter(), false, None),
        )
        .await
        .expect("an unfiltered feed opens");
        let mut empty = no_filter();
        empty.kinds = Some(Vec::new());
        empty.memory_ids = Some(Vec::new());
        let mut emptied = Feed::open(node.server(), subscribe_req(SPACE, empty, false, None))
            .await
            .expect("a feed with empty lists opens");
        let mut client = node.client().await;
        let entity = client
            .create_entity(SPACE, SUBJECT, types.person, "Ada Byron")
            .await;
        for name in ["Ada Lovelace", "Augusta Ada King"] {
            update_entity(&mut client, entity, name).await;
        }
        let created = |seen: &[Seen]| {
            business_of(seen)
                .into_iter()
                .filter(|event| event.event_type == EventType::EntityUpdated)
                .count()
        };
        assert_eq!(created(&reference.drain().await), 2, "the unfiltered feed");
        assert_eq!(
            created(&emptied.drain().await),
            2,
            "empty lists filter nothing"
        );
        node.finish().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_memory_filter_after_a_hard_forget_sees_only_the_forget_and_no_history_names_it() {
        let node = Node::start().await;
        let mut client = node.client().await;
        let erased = write(&mut client, SPACE, 0, "The safe code is in the drawer.").await;
        let kept = write(&mut client, SPACE, 0, "The safe is behind the painting.").await;
        settle(&mut client, SPACE).await;
        forget(&mut client, SPACE, erased.memory_id, ForgetMode::Hard, None)
            .await
            .expect("hard FORGET");
        settle(&mut client, SPACE).await;

        let mut filter = no_filter();
        filter.memory_ids = Some(vec![erased.memory_id]);
        let mut only = Feed::open(node.server(), subscribe_req(SPACE, filter, true, None))
            .await
            .expect("a memory-filtered history feed opens");
        let seen = only.drain().await;
        let events = journal_of(&seen);
        assert_eq!(
            forgotten(&events),
            [(erased.memory_id, ForgetMode::Hard)],
            "the erased memory's feed holds its forget: {events:?}"
        );
        assert!(
            accepted(&events).is_empty(),
            "an erased memory's original write no longer names it: {events:?}"
        );

        let full = Feed::open(node.server(), subscribe_req(SPACE, no_filter(), true, None))
            .await
            .expect("a history feed opens")
            .drain()
            .await;
        for frame in &full {
            if let Seen::Event(event) = frame {
                assert!(
                    event.text.is_empty(),
                    "no journal frame carries memory text: {event:?}"
                );
            }
        }
        let full = journal_of(&full);
        let erased_write: Vec<_> = full
            .iter()
            .filter_map(|event| match event {
                SubscriptionJournalEvent::Lifecycle(event) if event.write_lsn == erased.lsn => {
                    Some(event)
                }
                _ => None,
            })
            .collect();
        assert!(!erased_write.is_empty(), "the erased write's history stays");
        let naming_erased: Vec<_> = erased_write
            .iter()
            .filter(|event| event.memory_id.is_some())
            .collect();
        assert!(
            naming_erased.is_empty(),
            "the erased write's history no longer names its memory: {naming_erased:?}"
        );
        assert!(
            accepted(&full).contains(&(Some(kept.memory_id), kept.lsn, 0)),
            "the kept write's history still names it"
        );
        node.finish().await;
    }
}

mod isolation {
    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn another_space_on_the_same_shard_never_reaches_a_subscriber() {
        // No other node of this binary runs while the two spaces settle.
        let node = Node::start_alone().await;
        node.create(OTHER).await;
        let mut unfiltered =
            Feed::open(node.server(), subscribe_req(SPACE, no_filter(), true, None))
                .await
                .expect("a history feed opens");
        let mut toward_other = no_filter();
        toward_other.spaces = Some(vec![OTHER.id()]);
        let refused = Feed::open(
            node.server(),
            subscribe_req(SPACE, toward_other, true, None),
        )
        .await
        .err()
        .expect("a filter naming another space is refused at open");
        assert_eq!(refused.code, ErrorCodeWire::PermissionDenied, "{refused:?}");

        let mut client = node.client().await;
        let own = write(&mut client, SPACE, 0, "The ledger closes Friday.").await;
        let mut other = Vec::new();
        for text in ["The annex roof leaks.", "The annex door sticks."] {
            other.push(write(&mut client, OTHER, 0, text).await.memory_id);
        }
        forget(&mut client, OTHER, other[0], ForgetMode::Soft, None)
            .await
            .expect("FORGET in the other space");
        let mut other_client = Client::connect(node.server(), &[OTHER.namespace]).await;
        let replaced = match other_client
            .call_admitted(RequestBody::MemorySupersede(MemorySupersedeRequest {
                memory_id: other[1],
                text: "The annex door is fixed.".into(),
                session_id: 0,
                source_context: Some(support_harness::creator_context(
                    SUBJECT,
                    "The annex door is fixed.",
                )),
                act_as: OTHER.act_as(SUBJECT),
            }))
            .await
        {
            (_, ResponseBody::MemorySupersede(answer)) => answer.memory_id,
            (_, response) => panic!("MEMORY_SUPERSEDE in the other space: {response:?}"),
        };
        other.push(replaced);
        settle(&mut client, SPACE).await;
        settle(&mut client, OTHER).await;

        let unfiltered = journal_of(&unfiltered.drain().await);
        for memory in &other {
            assert!(
                naming(&unfiltered, *memory).is_empty(),
                "the other space's memory {memory} reached this space's feed"
            );
        }
        assert_eq!(
            accepted(&unfiltered),
            [(Some(own.memory_id), own.lsn, 0)],
            "the unfiltered feed holds exactly this space's one write"
        );
        assert!(forgotten(&unfiltered).is_empty());
        node.finish().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_deleted_space_ends_its_stream_and_refuses_its_old_generation_cursor() {
        let node = Node::start().await;
        let mut client = node.client().await;
        write(&mut client, SPACE, 0, "The pier is closed for repairs.").await;
        let events = journal(node.server(), SPACE).await;
        let old = cursor_of(events.last().expect("one event"));
        let mut live = Feed::open(
            node.server(),
            subscribe_req(SPACE, no_filter(), false, Some(old)),
        )
        .await
        .expect("a live feed opens");

        match client
            .call_admitted(RequestBody::SpaceDelete(SpaceDeleteRequest {
                act_as: SPACE.act_as(SUBJECT),
            }))
            .await
        {
            (_, ResponseBody::SpaceDelete(_)) => {}
            (_, response) => panic!("SPACE_DELETE: {response:?}"),
        }
        let mut ending = Vec::new();
        while let Some(frame) = live.next(Duration::from_secs(5)).await {
            let last = matches!(frame, Seen::Refused(_) | Seen::Ended);
            ending.push(frame);
            if last {
                break;
            }
        }
        let refusals: Vec<_> = ending
            .iter()
            .filter(|frame| matches!(frame, Seen::Refused(_)))
            .collect();
        assert_eq!(
            refusals.len(),
            1,
            "one error frame ends the stream: {ending:?}"
        );
        if let Seen::Refused(error) = refusals[0] {
            assert_eq!(error.code, ErrorCodeWire::InvalidArgument, "{error:?}");
        }
        assert!(
            matches!(ending.last(), Some(Seen::Refused(_))),
            "nothing follows the error frame: {ending:?}"
        );
        assert!(live.next(Duration::from_secs(1)).await.is_none());

        node.create(SPACE).await;
        let fresh = write(&mut client, SPACE, 0, "The pier reopens in May.").await;
        let error = Feed::open(
            node.server(),
            subscribe_req(SPACE, no_filter(), false, Some(old)),
        )
        .await
        .err()
        .expect("a cursor of the deleted generation is refused");
        assert_eq!(error.code, ErrorCodeWire::InvalidArgument, "{error:?}");
        let successor = journal(node.server(), SPACE).await;
        assert_ne!(
            cursor_of(&successor[0]).generation,
            old.generation,
            "the recreated space journals under a new generation"
        );
        assert_eq!(
            accepted(&successor),
            [(Some(fresh.memory_id), fresh.lsn, 0)]
        );
        node.finish().await;
    }
}

mod transitions {
    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_commit_journals_each_member_once_at_its_log_position_and_an_abort_journals_nothing()
    {
        let node = Node::start().await;
        let mut client = node.client().await;
        let target = write(&mut client, SPACE, 0, "The warehouse lease is signed.").await;
        settle(&mut client, SPACE).await;
        let mut feed = Feed::open(
            node.server(),
            subscribe_req(SPACE, no_filter(), false, None),
        )
        .await
        .expect("a live feed opens");

        let txn = txn_id();
        begin(&mut client, txn).await.expect("TXN_BEGIN");
        let mut members = Vec::new();
        for text in [
            "The warehouse holds pallets.",
            "The warehouse opens at seven.",
            "The warehouse has two docks.",
        ] {
            members.push(
                encode(&mut client, SPACE, 0, text, Some(txn))
                    .await
                    .expect("buffered ENCODE")
                    .memory_id,
            );
        }
        forget(
            &mut client,
            SPACE,
            target.memory_id,
            ForgetMode::Soft,
            Some(txn),
        )
        .await
        .expect("buffered FORGET");
        link(&mut client, members[0], members[1], Some(txn))
            .await
            .expect("buffered LINK");
        assert!(
            feed.next(Duration::from_secs(1)).await.is_none(),
            "nothing is journalled before the commit"
        );
        let committed = commit(&mut client, txn).await.expect("TXN_COMMIT");
        assert_eq!(committed.operations_applied, 5);
        settle(&mut client, SPACE).await;
        let events = journal_of(&feed.drain().await);

        let lsn = get(&mut client, SPACE, members[0])
            .await
            .expect("a committed member")
            .lsn;
        let mut member_slots = BTreeSet::new();
        for memory in &members {
            let named: Vec<_> = accepted(&events)
                .into_iter()
                .filter(|(named, _, _)| *named == Some(*memory))
                .collect();
            assert_eq!(
                named.len(),
                1,
                "one Accepted for member {memory}: {events:?}"
            );
            let (_, write_lsn, member) = named[0];
            assert_eq!(write_lsn, lsn, "every member shares the commit's position");
            assert!(member_slots.insert(member), "member index {member} repeats");
            assert_eq!(
                get(&mut client, SPACE, *memory).await.expect("member").lsn,
                lsn
            );
        }
        assert_eq!(
            forgotten(&events),
            [(target.memory_id, ForgetMode::Soft)],
            "one Forgotten for the FORGET member"
        );

        let aborted = txn_id();
        begin(&mut client, aborted).await.expect("TXN_BEGIN");
        let mut discarded = Vec::new();
        for text in ["The warehouse sells crates.", "The warehouse rents vans."] {
            discarded.push(
                encode(&mut client, SPACE, 0, text, Some(aborted))
                    .await
                    .expect("buffered ENCODE")
                    .memory_id,
            );
        }
        abort(&mut client, aborted).await.expect("TXN_ABORT");
        assert!(
            feed.next(Duration::from_secs(1)).await.is_none(),
            "an abort journals nothing"
        );
        let replay = journal(node.server(), SPACE).await;
        for memory in discarded {
            assert!(naming(&replay, memory).is_empty(), "{memory} was aborted");
        }
        node.finish().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_session_delete_journals_one_soft_forget_per_memory_of_that_session_only() {
        let node = Node::start().await;
        let mut client = node.client().await;
        let mut doomed = Vec::new();
        for text in [
            "The rota starts at six.",
            "The rota swaps on Sunday.",
            "The rota has four names.",
        ] {
            doomed.push(write(&mut client, SPACE, 7, text).await.memory_id);
        }
        let mut spared = Vec::new();
        for text in ["The menu changes weekly.", "The menu lists soup."] {
            spared.push(write(&mut client, SPACE, 8, text).await.memory_id);
        }
        settle(&mut client, SPACE).await;
        let mut feed = Feed::open(
            node.server(),
            subscribe_req(SPACE, no_filter(), false, None),
        )
        .await
        .expect("a live feed opens");
        let deleted = session_delete(&mut client, 7, false).await;
        assert_eq!(deleted.memories_forgotten, 3, "{deleted:?}");
        let events = journal_of(&feed.drain().await);
        let mut seen = forgotten(&events);
        seen.sort_unstable_by_key(|(memory, _)| *memory);
        let mut expected: Vec<_> = doomed
            .iter()
            .map(|memory| (*memory, ForgetMode::Soft))
            .collect();
        expected.sort_unstable_by_key(|(memory, _)| *memory);
        assert_eq!(seen, expected, "one soft forget per memory of the session");
        for memory in spared {
            assert!(
                naming(&events, memory).is_empty(),
                "{memory} is in session 8"
            );
        }
        node.finish().await;
    }
}

mod lag {
    use super::*;

    /// The concurrent burst can outrun DEFAULT_SUBSCRIPTION_BROADCAST_CAPACITY
    /// while the subscriber holds its reads. The connection has a 256-frame
    /// outgoing queue plus socket buffering. PEER_STALL_WINDOW limits stalled writes.
    const UPDATES: usize = ENTITIES * UPDATES_PER_ENTITY;
    /// Each writer edits a separate entity.
    const ENTITIES: usize = 64;
    /// Each rename adds a mention, and each entity holds at most 256 mentions.
    const UPDATES_PER_ENTITY: usize = 32;
    /// The EntityUpdated event carries the canonical name, limited by ENTITY_NAME_MAX_BYTES.
    const NAME_BYTES: usize = 256;

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_slow_consumer_of_the_business_feed_is_told_what_it_missed() {
        let node = Node::start().await;
        let types = declare_fixture_vocabulary(node.server(), SPACE, SUBJECT).await;
        let socket = tokio::net::TcpSocket::new_v4().expect("socket");
        socket
            .set_recv_buffer_size(4096)
            .expect("shrink the receive buffer");
        let mut stream = socket
            .connect(node.server().data_plane_addr)
            .await
            .expect("connect the slow subscriber");
        crate::fixture::handshake(node.server(), &mut stream).await;
        let mut slow = Feed::open_on(stream, subscribe_req(SPACE, no_filter(), false, None))
            .await
            .expect("the slow feed opens");

        let mut client = node.client().await;
        let mut writers = Vec::with_capacity(ENTITIES);
        for entity in 0..ENTITIES {
            let id = client
                .create_entity(
                    SPACE,
                    SUBJECT,
                    types.concept,
                    &format!("Concept {entity:02}"),
                )
                .await;
            writers.push((node.client().await, id));
        }

        let padding = "x".repeat(NAME_BYTES - "Concept 00 000 ".len());
        let mut burst = tokio::task::JoinSet::new();
        for (entity, (mut writer, id)) in writers.into_iter().enumerate() {
            let padding = padding.clone();
            burst.spawn(tracing::Instrument::in_current_span(async move {
                for update in 0..UPDATES_PER_ENTITY {
                    let name = format!("Concept {entity:02} {update:03} {padding}");
                    update_entity(&mut writer, id, &name).await;
                }
            }));
        }
        while let Some(result) = burst.join_next().await {
            result.expect("entity writer completes");
        }
        let seen = slow.drain().await;
        let created = business_of(&seen)
            .into_iter()
            .filter(|event| event.event_type == EventType::EntityUpdated)
            .count();
        let signalled = seen.iter().any(|frame| match frame {
            Seen::Event(event) => matches!(
                event.journal.as_deref(),
                Some(SubscriptionJournalEvent::LiveLagged(_))
            ),
            Seen::Refused(_) => true,
            Seen::Ended => false,
        });
        assert!(
            created == UPDATES || signalled,
            "{created} of {UPDATES} entity events arrived and nothing said the rest were lost"
        );
        node.finish().await;
    }
}
