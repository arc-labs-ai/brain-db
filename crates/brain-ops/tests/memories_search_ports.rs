use std::{num::NonZeroUsize, ops::ControlFlow, sync::Arc};

use brain_core::{EntityId, MemoryKind, SessionId, SpaceId};
use brain_embed::Dispatcher;
use brain_metadata::tables::lexical_postings::{
    ensure_lexical_key, insert_speaker, insert_terms, MemoryCandidateReader,
};
use brain_metadata::tables::{
    entity_mention::{mentions_of_memory_bounds, ENTITY_MENTIONS_BY_MEMORY_TABLE},
    memory::{
        space_timeline_key, walk_memory_timeline, MemoryTimelineEnd,
        MEMORIES_BY_SPACE_TIMELINE_TABLE,
    },
};
use brain_metadata::{PublishedSpaceRecords, RowScope};
use brain_ops::index::text_indexer::memory::memory_candidate_query;

#[allow(dead_code)]
mod published_space {
    include!("support/published_space.rs");
}

use published_space::{MemorySeed, PublishedSpace};

struct UnusedDispatcher;

impl Dispatcher for UnusedDispatcher {
    fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
        panic!("candidate lookup must not embed text")
    }

    fn embed_batch<'a>(&'a self, _: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        panic!("candidate lookup must not embed text")
    }

    fn query_prefix(&self) -> &str {
        ""
    }

    fn fingerprint(&self) -> [u8; 16] {
        [0; 16]
    }
}

#[test]
fn memories_search_ports_count_sparse_candidates() {
    let fixture = PublishedSpace::for_reasoning(Arc::new(UnusedDispatcher), &["candidates"]);
    let space = fixture.space("candidates");
    let scope = RowScope::new(fixture.namespace(), space);
    let other_space = SpaceId::derive_from_string("fixture", "foreign");
    let foreign_scope = RowScope::new(fixture.namespace(), other_space);
    let entity = EntityId::from_bytes([7; 16]);
    let mut ids = Vec::new();
    let keys = fixture.read_keys(space).as_ref();

    for size in [10, 24] {
        let start = ids.len();
        for _ in start..size {
            ids.push(fixture.seed_record(
                space,
                MemorySeed {
                    text: "quiet archive",
                    kind: MemoryKind::Episodic,
                    session: SessionId::default(),
                    vector: None,
                    subject_keyed: false,
                    file_text: false,
                },
            ));
        }
        let db = fixture.reasoning_db(space);
        let txn = db.write_txn().unwrap();
        let key = ensure_lexical_key(&txn, Some(keys), scope.namespace_id, space).unwrap();
        {
            let mut timeline = txn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE).unwrap();
            for (position, &id) in ids.iter().enumerate().skip(start) {
                insert_terms(&txn, id, &[key.digest("quiet"), key.digest("archive")]).unwrap();
                let key = space_timeline_key(
                    scope.namespace_id,
                    scope.space_id_bytes,
                    position as u64 + 1,
                    0,
                    id.to_be_bytes(),
                );
                timeline.insert(key.as_slice(), ()).unwrap();
            }
        }
        if start == 0 {
            let ada = brain_core::nodes::SourceIdentity::new("Ada Lovelace".into()).unwrap();
            let ada = key.speaker(&ada);
            for id in [ids[0], ids[3]] {
                insert_speaker(&txn, keys, scope.namespace_id, space, id, &ada).unwrap();
            }
            let mut evidence = txn.open_table(ENTITY_MENTIONS_BY_MEMORY_TABLE).unwrap();
            for (owner, memory) in [(foreign_scope, ids[0]), (scope, ids[1]), (scope, ids[3])] {
                let (mut key, _) = mentions_of_memory_bounds(owner, memory);
                key.3 = entity.to_bytes();
                evidence.insert(key, ()).unwrap();
            }
        }
        txn.commit().unwrap();

        let snapshot = db.read_txn().unwrap();
        let identity = PublishedSpaceRecords::read_snapshot_owner(&snapshot)
            .unwrap()
            .unwrap();
        // A literal matches a creator name under its folded spelling (case and
        // spacing), with the words of the name kept as written.
        let query = memory_candidate_query(Some("ADA  lovelace"), None, Some(entity)).unwrap();
        let candidates =
            MemoryCandidateReader::open(&snapshot, identity, scope, Some(keys), &query).unwrap();

        let mut rejects = Vec::new();
        let page = walk_memory_timeline(
            &snapshot,
            scope,
            false,
            None,
            NonZeroUsize::new(3).unwrap(),
            |_, row| {
                let id = row.memory_id();
                assert!(!candidates.matches(id).unwrap());
                rejects.push(id);
                Ok(ControlFlow::Continue(()))
            },
        )
        .unwrap();
        assert_eq!(page.end(), MemoryTimelineEnd::VisitBudget);
        assert_eq!(page.visited(), 3, "fixture size {size}");
        assert_eq!(rejects, ids[..3]);

        let resumed = walk_memory_timeline(
            &snapshot,
            scope,
            false,
            Some(page.last_processed_key().expect("budget stop resumes")),
            NonZeroUsize::MIN,
            |_, row| {
                assert_eq!(row.memory_id(), ids[3]);
                assert!(candidates.matches(row.memory_id()).unwrap());
                Ok(ControlFlow::Break(()))
            },
        )
        .unwrap();
        assert_eq!(resumed.end(), MemoryTimelineEnd::VisitorStopped);

        let literal = memory_candidate_query(Some("Ada Lovelace"), None, None).unwrap();
        let only_literal =
            MemoryCandidateReader::open(&snapshot, identity, scope, Some(keys), &literal).unwrap();
        assert!(only_literal.matches(ids[0]).unwrap());
        assert!(!only_literal.matches(ids[1]).unwrap());

        let recall = memory_candidate_query(None, Some("Ada Lovelace"), Some(entity)).unwrap();
        let recall =
            MemoryCandidateReader::open(&snapshot, identity, scope, Some(keys), &recall).unwrap();
        assert!(recall.matches(ids[3]).unwrap());
        assert!(!recall.matches(ids[0]).unwrap());
        assert!(!recall.matches(ids[1]).unwrap());

        let body = memory_candidate_query(Some("Quiet ARCHIVE"), None, Some(entity)).unwrap();
        let body =
            MemoryCandidateReader::open(&snapshot, identity, scope, Some(keys), &body).unwrap();
        assert!(body.matches(ids[1]).unwrap());
        assert!(!body.matches(ids[0]).unwrap());
    }
}
