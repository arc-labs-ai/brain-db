//! A live-lag notice carries the journal position the subscription has consumed through:
//! the cursor of the last journal entry it read, delivered or filtered out, or its opening
//! position before it has read any. A client resuming from the notice's cursor misses no
//! journal entry and receives none twice.

use std::collections::HashSet;

use brain_metadata::{
    apply_transition, initialize_settlement, read_events, OperationKey, ProgressChange, Stage,
    Transition, WriteKey,
};
use redb::ReadableDatabase;

use super::slot_reclaim_tests::test_hub;
use super::*;

const GENERATION: [u8; 16] = [9; 16];
const STREAM: u32 = 7;

pub fn space() -> SpaceId {
    SpaceId::from([5; 16])
}

/// A settlement journal of `writes` accepted writes, each owing one extraction.
pub struct InMemoryJournal(redb::Database);

impl InMemoryJournal {
    pub fn with_writes(writes: u64) -> Self {
        let db = redb::Database::builder()
            .create_with_backend(redb::backends::InMemoryBackend::new())
            .unwrap();
        let txn = db.begin_write().unwrap();
        initialize_settlement(&txn).unwrap();
        for lsn in 1..=writes {
            let write = WriteKey::new(lsn, 0);
            apply_transition(
                &txn,
                Transition::new(
                    OperationKey::wal_member(write),
                    write,
                    ProgressChange::Accept {
                        obligations: vec![Obligation::new(Stage::Extraction, [2; 16], 5)],
                    },
                ),
            )
            .unwrap();
        }
        txn.commit().unwrap();
        Self(db)
    }

    fn last_position(&self) -> u64 {
        let (_, items) = read_events(&self.0.begin_read().unwrap(), 0, usize::MAX)
            .unwrap()
            .into_parts();
        items.last().map_or(0, |item| item.position())
    }
}

impl SubscriptionJournal for InMemoryJournal {
    fn space(&self) -> SpaceId {
        space()
    }

    async fn read_events(
        &self,
        after: u64,
        limit: usize,
        _filter: &ParsedFilter,
    ) -> Result<SubscriptionJournalPage, brain_ops::OpError> {
        SubscriptionJournalPage::read_journal(&self.0.begin_read().unwrap(), after, limit)
    }
}

fn cursor(position: u64) -> SubscriptionCursor {
    SubscriptionCursor {
        generation: GENERATION,
        position,
    }
}

/// Delivers `journal` from `opening` through `filter` until the subscription has consumed
/// `through`, then reports a live gap of 5 events. Returns the journal cursors delivered
/// before the notice and the notice.
async fn notice_after(
    journal: InMemoryJournal,
    opening: u64,
    through: u64,
    filter: ParsedFilter,
) -> (Vec<SubscriptionCursor>, LiveLaggedEvent) {
    let (hub, tx) = test_hub();
    let business = LiveFeed(hub.subscribe_shard(0).unwrap());
    let hints = hub.journal_hints[0].subscribe();
    let registry = SubscriptionRegistry::new(hub, 1, crate::connection::ConnectionTasks::new());
    let slot = registry.reserve(STREAM, space()).unwrap();
    let (frame_tx, frame_rx) = flume::unbounded();
    let delivery = Delivery {
        live_revocation: LiveRevocation::for_active_key(),
        owner: journal,
        slot,
        frame_tx,
        filter,
        business,
        hints,
        position: opening,
        generation: GENERATION,
        page_limit: 2,
        metrics: SubscriptionMetrics::default(),
    };
    let task = tokio::spawn(delivery.run(None));
    while opening != through
        && registry.inner.lock().streams[&STREAM].final_cursor != Some(cursor(through))
    {
        tokio::task::yield_now().await;
    }
    tx.send(ShardFeedItem::Missed(5)).unwrap();

    let mut delivered = Vec::new();
    loop {
        let frame = frame_rx.recv_async().await.unwrap();
        let (frame, _) = Frame::decode(frame.bytes()).unwrap();
        let ResponseBody::SubscribeEvent(event) =
            ResponseBody::decode(Opcode::SubscribeEvent, &frame.payload).unwrap()
        else {
            panic!("expected a subscription event");
        };
        match event.journal.map(|journal| *journal) {
            Some(SubscriptionJournalEvent::LiveLagged(notice)) => {
                task.abort();
                return (delivered, notice);
            }
            Some(SubscriptionJournalEvent::Lifecycle(entry)) => delivered.push(entry.cursor),
            other => panic!("unexpected frame {other:?}"),
        }
    }
}

#[tokio::test]
async fn a_live_lag_notice_resumes_after_the_last_journal_entry_delivered() {
    let journal = InMemoryJournal::with_writes(3);
    let last = journal.last_position();
    assert!(last >= 3, "each accepted write journals an entry");
    let (delivered, notice) = notice_after(journal, 0, last, ParsedFilter::default()).await;
    assert_eq!(delivered.last(), Some(&cursor(last)), "{delivered:?}");
    assert_eq!(notice.cursor, cursor(last));
    assert_eq!(notice.missed, 5);
}

#[tokio::test]
async fn a_live_lag_notice_resumes_after_journal_entries_its_filter_skipped() {
    let journal = InMemoryJournal::with_writes(3);
    let last = journal.last_position();
    let filter = ParsedFilter {
        memory_ids: Some(HashSet::from([MemoryId::from(77_u128)])),
        ..ParsedFilter::default()
    };
    let (delivered, notice) = notice_after(journal, 0, last, filter).await;
    assert!(delivered.is_empty(), "{delivered:?}");
    assert_eq!(notice.cursor, cursor(last));
}

#[tokio::test]
async fn a_live_lag_notice_before_any_journal_entry_resumes_at_the_opening_position() {
    let journal = InMemoryJournal::with_writes(2);
    let opening = journal.last_position();
    let (delivered, notice) =
        notice_after(journal, opening, opening, ParsedFilter::default()).await;
    assert!(delivered.is_empty(), "{delivered:?}");
    assert_eq!(notice.cursor, cursor(opening));
}
