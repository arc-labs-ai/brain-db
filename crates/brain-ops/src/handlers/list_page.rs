//! The page contract of the cursor-paged registry lists — SESSION_LIST,
//! SPACE_LIST, ENTITY_TYPE_LIST and EXTRACTOR_LIST: a `limit` in
//! `1..=max`, and an opaque cursor that is empty on the first page and
//! otherwise the `next_cursor` of the page before.
//!
//! A cursor is a position inside the caller's own `(namespace, space)`
//! rows, never an authority: one minted for another tenant only positions
//! inside the caller's rows.

use std::collections::{BTreeMap, BTreeSet};

use brain_core::SpaceId;
use brain_metadata::SessionCursor;
use brain_protocol::SPACE_LIST_MAX_SPACES;

use crate::error::OpError;
use crate::handlers::limits::{
    check_byte_len, check_printable, LIST_NAME_CURSOR_MAX_BYTES, SPACE_STRING_MAX_BYTES,
};

/// The page size `limit` asks for.
///
/// # Errors
/// `InvalidField` naming `limit` outside `1..=max`.
pub fn page_limit(limit: u32, max: u32) -> Result<usize, OpError> {
    if limit == 0 || limit > max {
        return Err(OpError::InvalidField {
            field: "limit".into(),
            expected: Some(format!("1..={max}")),
            actual: Some(limit.to_string()),
            reason: format!("limit must be in 1..={max}"),
        });
    }
    Ok(limit as usize)
}

/// Where a SESSION_LIST page resumes: `None` on the first page.
///
/// # Errors
/// `InvalidField` naming `cursor` for anything but empty or 16 bytes.
pub fn session_cursor(cursor: &[u8]) -> Result<Option<SessionCursor>, OpError> {
    if cursor.is_empty() {
        return Ok(None);
    }
    SessionCursor::from_wire(cursor)
        .map(Some)
        .ok_or_else(|| refused(cursor, "a session list cursor"))
}

/// The space id a SPACE_LIST page resumes after: `None` on the first page.
///
/// # Errors
/// `InvalidField` naming `cursor` for anything but empty or a non-nil
/// 16-byte space id.
pub fn space_cursor(cursor: &[u8]) -> Result<Option<SpaceId>, OpError> {
    if cursor.is_empty() {
        return Ok(None);
    }
    let space: [u8; 16] = cursor
        .try_into()
        .map_err(|_| refused(cursor, "a space list cursor"))?;
    if space == [0; 16] {
        return Err(refused(cursor, "a space list cursor"));
    }
    Ok(Some(SpaceId::from(space)))
}

/// The spaces a SPACE_LIST request names in `spaces`: one to
/// [`SPACE_LIST_MAX_SPACES`] distinct strings, each one `act_as.space`
/// accepts.
#[derive(Debug, PartialEq, Eq)]
pub struct SpaceFilter(BTreeSet<String>);

impl SpaceFilter {
    /// The filter `spaces` asks for: `None` when it names no space, which
    /// lists every space.
    ///
    /// # Errors
    /// `InvalidField` naming `spaces` for more than
    /// [`SPACE_LIST_MAX_SPACES`] strings, a string named twice, or a string
    /// `act_as.space` refuses (blank, a control character, longer than
    /// [`SPACE_STRING_MAX_BYTES`]).
    pub fn parse(spaces: Vec<String>) -> Result<Option<Self>, OpError> {
        if spaces.is_empty() {
            return Ok(None);
        }
        if spaces.len() > SPACE_LIST_MAX_SPACES {
            return Err(OpError::InvalidField {
                field: "spaces".into(),
                expected: Some(format!("at most {SPACE_LIST_MAX_SPACES} space strings")),
                actual: Some(spaces.len().to_string()),
                reason: format!("spaces names more than {SPACE_LIST_MAX_SPACES} spaces"),
            });
        }
        let mut named = BTreeSet::new();
        for space in spaces {
            check_byte_len("spaces", space.len(), SPACE_STRING_MAX_BYTES)?;
            check_printable("spaces", &space)?;
            if named.contains(&space) {
                return Err(OpError::InvalidField {
                    field: "spaces".into(),
                    expected: Some("distinct space strings".into()),
                    actual: Some(space),
                    reason: "spaces names a space twice".into(),
                });
            }
            named.insert(space);
        }
        Ok(Some(Self(named)))
    }

    /// Whether the filter names `space`.
    #[must_use]
    pub fn contains(&self, space: &str) -> bool {
        self.0.contains(space)
    }

    /// The named spaces in `namespace`, keyed and ordered by the storage id
    /// each string derives there.
    #[must_use]
    pub fn by_id(&self, namespace: &str) -> BTreeMap<SpaceId, &str> {
        self.0
            .iter()
            .map(|space| {
                (
                    SpaceId::derive_from_string(namespace, space),
                    space.as_str(),
                )
            })
            .collect()
    }
}

/// The name an ENTITY_TYPE_LIST or EXTRACTOR_LIST page resumes after:
/// `None` on the first page.
///
/// # Errors
/// `InvalidField` naming `cursor` for bytes that are not UTF-8 or longer
/// than [`LIST_NAME_CURSOR_MAX_BYTES`].
pub fn name_cursor(cursor: &[u8]) -> Result<Option<&str>, OpError> {
    if cursor.is_empty() {
        return Ok(None);
    }
    if cursor.len() > LIST_NAME_CURSOR_MAX_BYTES {
        return Err(refused(cursor, "a name list cursor"));
    }
    std::str::from_utf8(cursor)
        .map(Some)
        .map_err(|_| refused(cursor, "a name list cursor"))
}

fn refused(cursor: &[u8], what: &str) -> OpError {
    OpError::InvalidField {
        field: "cursor".into(),
        expected: Some("empty, or the next_cursor of the page before".into()),
        actual: Some(format!("{} bytes", cursor.len())),
        reason: format!("cursor is not {what}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(error: OpError) -> String {
        match error {
            OpError::InvalidField { field, .. } => field,
            other => panic!("expected InvalidField, got {other:?}"),
        }
    }

    #[test]
    fn a_limit_outside_one_to_max_is_refused_naming_limit() {
        for limit in [0, 1001, u32::MAX] {
            assert_eq!(field(page_limit(limit, 1000).unwrap_err()), "limit");
        }
        assert_eq!(page_limit(1, 1000).unwrap(), 1);
        assert_eq!(page_limit(1000, 1000).unwrap(), 1000);
    }

    #[test]
    fn a_space_filter_names_one_to_max_distinct_spaces_in_id_order() {
        assert_eq!(SpaceFilter::parse(Vec::new()).unwrap(), None);
        let names: Vec<String> = (0..SPACE_LIST_MAX_SPACES)
            .map(|index| format!("space-{index}"))
            .collect();
        let filter = SpaceFilter::parse(names.clone())
            .unwrap()
            .expect("a filter");
        assert!(filter.contains("space-0") && !filter.contains("space-x"));
        let by_id = filter.by_id("acme");
        assert_eq!(by_id.len(), SPACE_LIST_MAX_SPACES);
        for (id, name) in &by_id {
            assert_eq!(*id, SpaceId::derive_from_string("acme", name));
        }

        let mut over = names;
        over.push("one-more".into());
        let blank = vec![" ".to_owned()];
        let control = vec!["a\u{7}b".to_owned()];
        let long = vec!["s".repeat(SPACE_STRING_MAX_BYTES + 1)];
        let twice = vec!["same".to_owned(), "other".to_owned(), "same".to_owned()];
        for refused in [over, blank, control, long, twice] {
            assert_eq!(field(SpaceFilter::parse(refused).unwrap_err()), "spaces");
        }
    }

    #[test]
    fn a_cursor_that_does_not_decode_is_refused_naming_cursor() {
        assert_eq!(session_cursor(&[]).unwrap(), None);
        assert!(session_cursor(&[0; 16]).unwrap().is_some());
        for bytes in [vec![0; 15], vec![0; 17]] {
            assert_eq!(field(session_cursor(&bytes).unwrap_err()), "cursor");
        }
        assert_eq!(space_cursor(&[]).unwrap(), None);
        assert_eq!(
            space_cursor(&[7; 16]).unwrap(),
            Some(SpaceId::from([7; 16]))
        );
        for bytes in [vec![0; 16], vec![7; 15], vec![7; 17]] {
            assert_eq!(field(space_cursor(&bytes).unwrap_err()), "cursor");
        }
        assert_eq!(name_cursor(&[]).unwrap(), None);
        assert_eq!(name_cursor(b"acme:x").unwrap(), Some("acme:x"));
        let long = vec![b'a'; LIST_NAME_CURSOR_MAX_BYTES + 1];
        for bytes in [vec![0xFF, 0xFE], long] {
            assert_eq!(field(name_cursor(&bytes).unwrap_err()), "cursor");
        }
    }
}
