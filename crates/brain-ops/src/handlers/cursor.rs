//! Opaque continuation tokens and page limits for list reads in id order.
//!
//! A cursor names the row a page ended on: the next page resumes strictly
//! after it in the same deterministic id order the single-frame path
//! already returns. The token is opaque to clients — it carries the
//! owning `(namespace, space)` scope so a cursor minted for one tenant is
//! rejected if replayed against another.
//!
//! Callers supply candidates in ascending id order. Stable ids give
//! gap-free pages when the candidate set is unchanged between requests.

use brain_metadata::RowScope;

use crate::error::OpError;

/// Encoded length: `namespace_id(4) + space_id(16) + last_id(16)`.
const CURSOR_LEN: usize = 4 + 16 + 16;

/// Payload headroom for the fixed fields of `MemoryListResponseFrame` and
/// `EntityListResponseFrame` and for per-row CBOR framing (map headers, field
/// names, and length prefixes) omitted from the caller's `size_of` estimate.
const RESPONSE_ENVELOPE_RESERVE_BYTES: usize = brain_protocol::MAX_PAYLOAD_BYTES / 4;

/// Estimated byte budget a list response page can fill before it stops.
const RESPONSE_PAGE_MAX_BYTES: usize =
    brain_protocol::MAX_PAYLOAD_BYTES - RESPONSE_ENVELOPE_RESERVE_BYTES;

/// Row and estimated encoded-byte limits for one page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageBudget {
    max_rows: usize,
    max_bytes: usize,
}

impl PageBudget {
    /// Use the given row limit and cap estimated bytes at `RESPONSE_PAGE_MAX_BYTES`.
    #[must_use]
    pub fn for_response(max_rows: usize) -> Self {
        Self {
            max_rows,
            max_bytes: RESPONSE_PAGE_MAX_BYTES,
        }
    }

    /// Start admitting rows for a single page.
    #[must_use]
    pub fn start(self) -> PageFill {
        PageFill {
            max_rows: self.max_rows,
            rows: 0,
            remaining_bytes: Some(self.max_bytes),
        }
    }
}

/// Admission state for one page.
pub struct PageFill {
    max_rows: usize,
    rows: usize,
    remaining_bytes: Option<usize>,
}

impl PageFill {
    /// Admit a row only if the full encoded row fits, including on an empty page.
    #[must_use]
    pub fn admit_bounded(&mut self, row_bytes: usize) -> bool {
        self.remaining_bytes
            .is_some_and(|remaining| row_bytes <= remaining)
            && self.admit(row_bytes)
    }

    /// Admit a row if it fits. With a positive row limit, an oversized
    /// first row is admitted alone. Stop filling the page on refusal.
    #[must_use]
    pub fn admit(&mut self, row_bytes: usize) -> bool {
        if self.rows == self.max_rows {
            return false;
        }

        let remaining_bytes = self
            .remaining_bytes
            .and_then(|remaining| remaining.checked_sub(row_bytes));
        if remaining_bytes.is_none() && self.rows != 0 {
            return false;
        }

        self.rows += 1;
        self.remaining_bytes = remaining_bytes;
        true
    }
}

/// Check the opaque token's fixed shape before the owning registry verifies it.
pub fn event_cursor<const LEN: usize>(bytes: Option<&[u8]>) -> Result<Option<&[u8; LEN]>, OpError> {
    bytes
        .map(|bytes| {
            bytes
                .try_into()
                .map_err(|_| OpError::InvalidRequest("event cursor is invalid or stale".into()))
        })
        .transpose()
}

/// Encode an opaque continuation token: resume strictly after `last_id`
/// within `scope`.
#[must_use]
pub fn encode(scope: RowScope, last_id: [u8; 16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(CURSOR_LEN);
    out.extend_from_slice(&scope.namespace_id.to_le_bytes());
    out.extend_from_slice(&scope.space_id_bytes);
    out.extend_from_slice(&last_id);
    out
}

/// Decode a continuation token minted by [`encode`], verifying it names
/// the caller's own `scope`. Returns the id to resume strictly after.
///
/// Rejects a truncated, over-long, or out-of-tenant cursor
/// with [`OpError::InvalidRequest`] — never panics on client input.
pub fn decode(scope: RowScope, cursor: &[u8]) -> Result<[u8; 16], OpError> {
    if cursor.len() != CURSOR_LEN {
        return Err(OpError::InvalidRequest("malformed cursor".into()));
    }
    let mut ns = [0u8; 4];
    ns.copy_from_slice(&cursor[..4]);
    let namespace_id = u32::from_le_bytes(ns);
    let mut space = [0u8; 16];
    space.copy_from_slice(&cursor[4..20]);
    if namespace_id != scope.namespace_id || space != scope.space_id_bytes {
        return Err(OpError::InvalidRequest(
            "cursor does not belong to the caller's tenant".into(),
        ));
    }
    let mut id = [0u8; 16];
    id.copy_from_slice(&cursor[20..36]);
    Ok(id)
}

/// Decode the optional request cursor: `None` when empty (first page),
/// otherwise the id to resume strictly after.
pub fn decode_opt(scope: RowScope, cursor: &[u8]) -> Result<Option<[u8; 16]>, OpError> {
    if cursor.is_empty() {
        Ok(None)
    } else {
        decode(scope, cursor).map(Some)
    }
}

/// Slice one page out of a fully-materialized candidate set.
///
/// `items` MUST already be sorted ascending by the key `id_of` returns.
/// Drops everything up to and including `resume_after`, keeps the first
/// `limit` of what remains, and returns the token for the next page —
/// empty when this page is the last.
pub fn paginate<T>(
    scope: RowScope,
    items: Vec<T>,
    resume_after: Option<[u8; 16]>,
    limit: usize,
    id_of: impl Fn(&T) -> [u8; 16],
) -> (Vec<T>, Vec<u8>) {
    paginate_within(
        scope,
        items,
        resume_after,
        PageBudget {
            max_rows: limit,
            max_bytes: usize::MAX,
        },
        id_of,
        |_| 0,
    )
}

/// Keep a prefix of the sorted rows after `resume_after` within the budget.
/// `size_of` supplies each row's estimated encoded size. With a positive row
/// limit, an oversized first row is returned alone, with a cursor after it
/// if more rows remain. The caller's encode-size guard still refuses a frame
/// over `brain_protocol::MAX_PAYLOAD_BYTES`.
pub fn paginate_within<T>(
    scope: RowScope,
    mut items: Vec<T>,
    resume_after: Option<[u8; 16]>,
    budget: PageBudget,
    id_of: impl Fn(&T) -> [u8; 16],
    size_of: impl Fn(&T) -> usize,
) -> (Vec<T>, Vec<u8>) {
    if let Some(after) = resume_after {
        items.retain(|it| id_of(it) > after);
    }
    let mut fill = budget.start();
    for item in items.iter().take(budget.max_rows) {
        if !fill.admit(size_of(item)) || fill.remaining_bytes.is_none() {
            break;
        }
    }
    let rows = fill.rows;
    let has_more = items.len() > rows;
    items.truncate(rows);
    let next = if has_more {
        items
            .last()
            .map(|last| encode(scope, id_of(last)))
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    (items, next)
}

/// Encoded length of a keyed cursor: `namespace_id(4) + space_id(16) +
/// sort key(4) + last_id(16)`.
const KEYED_CURSOR_LEN: usize = CURSOR_LEN + 4;

/// Encode a continuation token for a listing ordered by `(sort key, id)`:
/// resume strictly after `last` within `scope`.
#[must_use]
pub fn encode_keyed(scope: RowScope, last: (u32, [u8; 16])) -> Vec<u8> {
    let mut out = Vec::with_capacity(KEYED_CURSOR_LEN);
    out.extend_from_slice(&scope.namespace_id.to_le_bytes());
    out.extend_from_slice(&scope.space_id_bytes);
    out.extend_from_slice(&last.0.to_be_bytes());
    out.extend_from_slice(&last.1);
    out
}

/// Decode the optional keyed request cursor: `None` when empty (first
/// page), otherwise the `(sort key, id)` to resume strictly after.
///
/// Rejects a truncated, over-long, or out-of-tenant cursor with
/// [`OpError::InvalidRequest`].
pub fn decode_keyed_opt(
    scope: RowScope,
    cursor: &[u8],
) -> Result<Option<(u32, [u8; 16])>, OpError> {
    if cursor.is_empty() {
        return Ok(None);
    }
    if cursor.len() != KEYED_CURSOR_LEN {
        return Err(OpError::InvalidRequest("malformed cursor".into()));
    }
    let (scoped, key) = cursor.split_at(4 + 16);
    let mut id_cursor = scoped.to_vec();
    id_cursor.extend_from_slice(&key[4..]);
    let id = decode(scope, &id_cursor)?;
    let mut sort = [0u8; 4];
    sort.copy_from_slice(&key[..4]);
    Ok(Some((u32::from_be_bytes(sort), id)))
}

/// Keep a prefix of `items`, already sorted by `key_of`, within the budget;
/// the token names the last kept row's key when rows remain past it,
/// whether on this candidate list (`more_beyond` false) or beyond it.
pub fn paginate_keyed<T>(
    scope: RowScope,
    mut items: Vec<T>,
    more_beyond: bool,
    budget: PageBudget,
    key_of: impl Fn(&T) -> (u32, [u8; 16]),
    size_of: impl Fn(&T) -> usize,
) -> (Vec<T>, Vec<u8>) {
    let mut fill = budget.start();
    for item in items.iter().take(budget.max_rows) {
        if !fill.admit(size_of(item)) || fill.remaining_bytes.is_none() {
            break;
        }
    }
    let rows = fill.rows;
    let has_more = more_beyond || items.len() > rows;
    items.truncate(rows);
    let next = if has_more {
        items
            .last()
            .map(|last| encode_keyed(scope, key_of(last)))
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    (items, next)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scope() -> RowScope {
        RowScope::from_bytes(7, [0xAB; 16])
    }

    fn id(n: u8) -> [u8; 16] {
        [n; 16]
    }

    #[test]
    fn page_fill_refuses_at_row_cap() {
        let mut fill = PageBudget::for_response(2).start();
        assert!(fill.admit(1));
        assert!(fill.admit(1));
        assert!(!fill.admit(0));
        assert!(!PageBudget::for_response(0).start().admit(0));
    }

    #[test]
    fn page_fill_refuses_overflowing_row_without_charging_it() {
        let mut fill = PageBudget {
            max_rows: 3,
            max_bytes: 10,
        }
        .start();
        assert!(fill.admit(6));
        assert!(!fill.admit(5));
        assert!(fill.admit(4));
        assert!(!fill.admit(1));
    }

    #[test]
    fn page_fill_admits_oversized_first_row_alone() {
        let mut fill = PageBudget::for_response(2).start();
        assert!(fill.admit(usize::MAX));
        assert!(!fill.admit(0));
    }

    #[test]
    fn page_fill_admits_all_rows_with_unlimited_budget() {
        let mut fill = PageBudget {
            max_rows: usize::MAX,
            max_bytes: usize::MAX,
        }
        .start();
        for row_bytes in [1, 1024, 4096] {
            assert!(fill.admit(row_bytes));
        }
    }

    #[test]
    fn round_trips_within_scope() {
        let s = scope();
        let token = encode(s, id(9));
        assert_eq!(decode(s, &token).unwrap(), id(9));
    }

    #[test]
    fn rejects_wrong_tenant() {
        let token = encode(scope(), id(3));
        let other = RowScope::from_bytes(8, [0xAB; 16]);
        assert!(decode(other, &token).is_err());
        let other_space = RowScope::from_bytes(7, [0xCD; 16]);
        assert!(decode(other_space, &token).is_err());
    }

    #[test]
    fn rejects_malformed() {
        let s = scope();
        assert!(decode(s, &[]).is_err());
        assert!(decode(s, &[1, 2, 3]).is_err());
        let token = encode(s, id(1));
        assert!(decode(s, &token[..token.len() - 1]).is_err());
        let mut over = encode(s, id(1));
        over.push(0);
        assert!(decode(s, &over).is_err());
    }

    #[test]
    fn decode_opt_empty_is_first_page() {
        assert_eq!(decode_opt(scope(), &[]).unwrap(), None);
    }

    #[test]
    fn paginate_walks_without_overlap_or_gap() {
        let s = scope();
        let all: Vec<[u8; 16]> = (1u8..=7).map(id).collect();
        let mut seen = Vec::new();
        let mut cursor: Option<[u8; 16]> = None;
        loop {
            let (page, next) = paginate(s, all.clone(), cursor, 3, |x| *x);
            seen.extend(page.iter().copied());
            if next.is_empty() {
                break;
            }
            cursor = Some(decode(s, &next).unwrap());
        }
        assert_eq!(seen, all);
    }

    #[test]
    fn paginate_last_page_has_empty_cursor() {
        let s = scope();
        let all: Vec<[u8; 16]> = (1u8..=3).map(id).collect();
        let (page, next) = paginate(s, all.clone(), None, 3, |x| *x);
        assert_eq!(page, all);
        assert!(next.is_empty());
    }

    #[test]
    fn paginate_exact_multiple_final_page_empty() {
        let s = scope();
        let all: Vec<[u8; 16]> = (1u8..=6).map(id).collect();
        // First page of 3 → more remain.
        let (p1, n1) = paginate(s, all.clone(), None, 3, |x| *x);
        assert_eq!(p1.len(), 3);
        assert!(!n1.is_empty());
        let after = decode(s, &n1).unwrap();
        // Second page of 3 → exactly exhausts, so no next cursor.
        let (p2, n2) = paginate(s, all, Some(after), 3, |x| *x);
        assert_eq!(p2.len(), 3);
        assert!(n2.is_empty());
    }

    #[test]
    fn byte_budget_pages_resume_without_overlap_or_gap() {
        const MIB: usize = 1024 * 1024;
        for count in [20u8, 100] {
            let all: Vec<_> = (1..=count).map(id).collect();
            let mut seen = Vec::new();
            let mut resume_after = None;
            for expected in all.chunks(12) {
                let sized = std::cell::Cell::new(0);
                let (page, next) = paginate_within(
                    scope(),
                    all.clone(),
                    resume_after,
                    PageBudget {
                        max_rows: 100,
                        max_bytes: 12 * MIB,
                    },
                    |row| *row,
                    |_| {
                        sized.set(sized.get() + 1);
                        MIB
                    },
                );
                assert_eq!(page.as_slice(), expected);
                seen.extend(page);
                if seen.len() < all.len() {
                    assert_eq!(sized.get(), 13);
                    resume_after = Some(decode(scope(), &next).unwrap());
                    assert_eq!(resume_after, expected.last().copied());
                } else {
                    assert_eq!(sized.get(), expected.len());
                    assert!(next.is_empty());
                }
            }
            assert_eq!(seen, all);
        }
    }

    #[test]
    fn oversized_first_row_is_returned_alone() {
        let (page, next) = paginate_within(
            scope(),
            vec![id(1), id(2)],
            None,
            PageBudget::for_response(2),
            |row| *row,
            |row| usize::from(*row == id(1)) * brain_protocol::MAX_PAYLOAD_BYTES,
        );
        assert_eq!(page, vec![id(1)]);
        assert_eq!(decode(scope(), &next).unwrap(), id(1));
    }

    #[test]
    fn unlimited_byte_budget_matches_row_only_pagination() {
        let all = vec![id(1), id(2), id(3), id(4)];
        let after = Some(id(1));
        for limit in [0, 2, 3, 4] {
            let (expected_page, expected_cursor) = match limit {
                0 => (vec![], vec![]),
                2 => (vec![id(2), id(3)], encode(scope(), id(3))),
                _ => (vec![id(2), id(3), id(4)], vec![]),
            };
            let expected = (expected_page, expected_cursor);
            assert_eq!(
                paginate(scope(), all.clone(), after, limit, |row| *row),
                expected
            );
            assert_eq!(
                paginate_within(
                    scope(),
                    all.clone(),
                    after,
                    PageBudget {
                        max_rows: limit,
                        max_bytes: usize::MAX,
                    },
                    |row| *row,
                    |_| 1024,
                ),
                expected,
            );
        }
    }
}
