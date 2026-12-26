//! MEMORY_SPEAKERS: one page of the distinct speakers of the caller's
//! current memories, read from the speaker registry of the caller's exact
//! generation. The read never opens a memory.

use brain_metadata::{
    speaker_page, LexicalPostingsError, RowScope, SpeakerCursor, SubjectDataKeys,
};
use brain_protocol::{
    MemorySpeakersRequest, MemorySpeakersResponse, MEMORY_SPEAKERS_MAX_LIMIT,
    MEMORY_SPEAKERS_MAX_SCAN,
};

use crate::error::OpError;

/// Answer one MEMORY_SPEAKERS page from `txn`, opening each listed name
/// under the space payload ring `keys` holds.
///
/// # Errors
/// `InvalidField` naming `limit` outside `1..=MEMORY_SPEAKERS_MAX_LIMIT`, or
/// naming `cursor` for anything but empty or a cursor this read issued;
/// `NamespaceStorageUnavailable` when the snapshot or a sealed name cannot
/// be read.
pub fn memory_speakers_in(
    txn: &redb::ReadTransaction,
    scope: RowScope,
    keys: &dyn SubjectDataKeys,
    request: MemorySpeakersRequest,
) -> Result<MemorySpeakersResponse, OpError> {
    if request.limit == 0 || request.limit > MEMORY_SPEAKERS_MAX_LIMIT {
        return Err(OpError::InvalidField {
            field: "limit".into(),
            expected: Some(format!("1..={MEMORY_SPEAKERS_MAX_LIMIT}")),
            actual: Some(request.limit.to_string()),
            reason: format!("limit must be in 1..={MEMORY_SPEAKERS_MAX_LIMIT}"),
        });
    }
    let after = if request.cursor.is_empty() {
        None
    } else {
        Some(
            SpeakerCursor::from_wire(&request.cursor).ok_or_else(|| OpError::InvalidField {
                field: "cursor".into(),
                expected: Some("empty, or the next_cursor of the page before".into()),
                actual: Some(format!("{} bytes", request.cursor.len())),
                reason: "cursor is not a speaker page cursor".into(),
            })?,
        )
    };
    let page = speaker_page(
        txn,
        Some(keys),
        scope,
        after,
        request.limit as usize,
        MEMORY_SPEAKERS_MAX_SCAN,
    )
    .map_err(speaker_read_error)?;
    let (speakers, next) = page.into_parts();
    Ok(MemorySpeakersResponse {
        speakers,
        next_cursor: next.map(SpeakerCursor::to_wire).unwrap_or_default(),
    })
}

fn speaker_read_error(error: LexicalPostingsError) -> OpError {
    OpError::NamespaceStorageUnavailable {
        detail: format!("speaker registry: {error}"),
    }
}

#[cfg(test)]
mod tests {
    use brain_core::nodes::SourceIdentity;
    use brain_core::{MemoryId, NamespaceId, SpaceId};
    use brain_metadata::tables::entity_mention::{fixture_entity_keys, InMemoryEntityKeys};
    use brain_metadata::tables::lexical_postings::{
        ensure_lexical_key, insert_speaker, insert_terms, remove_memory,
    };
    use redb::ReadableDatabase;

    use super::*;

    const NAMES: [&str; 5] = ["Ada", "Grace", "Hedy", "Katherine", "Radia"];

    fn scope() -> RowScope {
        RowScope::new(NamespaceId::from(7u32), SpaceId::from([7; 16]))
    }

    fn memory(slot: u64) -> MemoryId {
        MemoryId::pack(scope().namespace_id, slot, 1)
    }

    fn speakers_db(keys: &InMemoryEntityKeys) -> (tempfile::TempDir, redb::Database) {
        let dir = tempfile::tempdir().unwrap();
        let db = redb::Database::create(dir.path().join("records.redb")).unwrap();
        let scope = scope();
        let txn = db.begin_write().unwrap();
        let key = ensure_lexical_key(&txn, Some(keys), scope.namespace_id, scope.space()).unwrap();
        for (slot, name) in (1..).zip(NAMES) {
            let creator = SourceIdentity::new(name.into()).unwrap();
            insert_terms(&txn, memory(slot), &[key.digest("note")]).unwrap();
            insert_speaker(
                &txn,
                keys,
                scope.namespace_id,
                scope.space(),
                memory(slot),
                &key.speaker(&creator),
            )
            .unwrap();
        }
        txn.commit().unwrap();
        (dir, db)
    }

    fn request(limit: u32, cursor: Vec<u8>) -> MemorySpeakersRequest {
        MemorySpeakersRequest {
            limit,
            cursor,
            act_as: None,
        }
    }

    fn page(
        db: &redb::Database,
        keys: &InMemoryEntityKeys,
        request: MemorySpeakersRequest,
    ) -> Result<MemorySpeakersResponse, OpError> {
        let txn = db.begin_read().unwrap();
        memory_speakers_in(&txn, scope(), keys, request)
    }

    fn refused_field(result: Result<MemorySpeakersResponse, OpError>) -> String {
        match result {
            Err(OpError::InvalidField { field, .. }) => field,
            other => panic!("expected InvalidField, got {other:?}"),
        }
    }

    #[test]
    fn memory_speakers_pages_every_current_speaker_once() {
        let keys = fixture_entity_keys();
        let (_dir, db) = speakers_db(&keys);
        let mut listed = Vec::new();
        let mut cursor = Vec::new();
        loop {
            let response = page(&db, &keys, request(2, cursor)).unwrap();
            assert!(response.speakers.len() <= 2);
            listed.extend(response.speakers);
            if response.next_cursor.is_empty() {
                break;
            }
            cursor = response.next_cursor;
        }
        listed.sort();
        assert_eq!(listed, NAMES);

        let txn = db.begin_write().unwrap();
        remove_memory(&txn, memory(2)).unwrap();
        txn.commit().unwrap();
        let mut listed = page(&db, &keys, request(100, Vec::new())).unwrap().speakers;
        listed.sort();
        assert_eq!(listed, ["Ada", "Hedy", "Katherine", "Radia"]);
    }

    #[test]
    fn memory_speakers_refuses_a_limit_outside_its_bounds_and_a_foreign_cursor() {
        let keys = fixture_entity_keys();
        let (_dir, db) = speakers_db(&keys);
        for limit in [0, MEMORY_SPEAKERS_MAX_LIMIT + 1] {
            assert_eq!(
                refused_field(page(&db, &keys, request(limit, Vec::new()))),
                "limit"
            );
        }
        for cursor in [vec![1], vec![1; 31], vec![1; 33]] {
            assert_eq!(
                refused_field(page(&db, &keys, request(10, cursor))),
                "cursor"
            );
        }
        let full = page(&db, &keys, request(MEMORY_SPEAKERS_MAX_LIMIT, Vec::new())).unwrap();
        assert_eq!(full.speakers.len(), NAMES.len());
        assert!(full.next_cursor.is_empty());
    }

    #[test]
    fn memory_speakers_of_a_space_without_speakers_is_an_empty_page() {
        let keys = fixture_entity_keys();
        let dir = tempfile::tempdir().unwrap();
        let db = redb::Database::create(dir.path().join("records.redb")).unwrap();
        let response = page(&db, &keys, request(10, Vec::new())).unwrap();
        assert!(response.speakers.is_empty());
        assert!(response.next_cursor.is_empty());
    }
}
