//! How much of a derivation receipt is stored. A receipt is stored in the
//! same record as the assertions it admitted, and that record has a fixed
//! byte cap, so every open-ended part of a receipt is bounded by a cap taken
//! from the record cap: the words a refusal or an opened role keeps, and the
//! rows a receipt lists of its refusal details, opened roles and admission
//! diagnostics. A row past a cap is counted in its collection's total, never
//! stored.
//!
//! Every bound below follows from the record cap, the receipt's share of it,
//! the protocol's per-derivation caps and the stored width of each receipt
//! row. The record cap and the receipt's share are the two policies.

use std::ops::Deref;

use super::{
    DerivationError, MAX_COMPOSE_WINDOWS, MAX_DERIVATION_CANDIDATES, MAX_DETECTED_SPANS,
    MAX_FACT_PATH_BYTES, MAX_SLOT_DOWNGRADES,
};

/// The largest stored derivation record, in bytes, so one record never
/// monopolises a group-commit batch. A policy.
pub const MAX_DERIVATION_RECORD_BYTES: usize = 256 * 1024;

/// The most bytes of a record a receipt takes: three quarters, so the
/// assertions a derivation admitted always keep at least a quarter of their
/// record whatever the receipt holds. A policy: the assertions have no
/// widest encoding short of the record cap, so their share is chosen, not
/// derived.
pub const MAX_RECEIPT_BYTES: usize = MAX_DERIVATION_RECORD_BYTES - MAX_DERIVATION_RECORD_BYTES / 4;

/// The longest words a refusal or opening record keeps, in bytes: the most
/// one stored length byte states.
pub const MAX_REFUSED_WORDS: usize = u8::MAX as usize;

/// The stored bytes of each receipt row at its widest, as the assertion-set
/// codec writes it. A word field is a length byte and at most
/// [`MAX_REFUSED_WORDS`] bytes; a fact path a length byte and at most
/// [`MAX_FACT_PATH_BYTES`]; a count or a collection total four bytes.
mod widest {
    use super::{MAX_FACT_PATH_BYTES, MAX_REFUSED_WORDS};

    const WORDS: usize = 1 + MAX_REFUSED_WORDS;
    const PATH: usize = 1 + MAX_FACT_PATH_BYTES;
    const ORDINAL: usize = 4;
    pub const COUNT: usize = 4;
    pub const TOTAL: usize = 4;

    /// Label, span start and end, score.
    pub const FINDING: usize = 2 + 4 + 4 + 4;
    /// One used or unused finding ID.
    pub const FINDING_ID: usize = 4;
    /// Ordinal, disposition tag, reason, path, withheld fact (tag, relation,
    /// subject) and a role detail (tag, relation, slot, label, words, cause),
    /// the wider of the two details.
    pub const LISTED_REFUSAL: usize = ORDINAL + 1 + 1 + PATH + (1 + 2 * WORDS) + (4 + 2 * WORDS);
    /// A refusal past the listed ones: its words are empty fields.
    pub const UNLISTED_REFUSAL: usize = ORDINAL + 1 + 1 + PATH + 1 + (4 + 2);
    /// Ordinal, path, slot, label, key, words, placement cause.
    pub const OPENED: usize = ORDINAL + PATH + 3 + WORDS + 1;
    /// Ordinal, disposition tag, admission reason, compose reason.
    pub const ADMIT_OUTCOME: usize = ORDINAL + 1 + 1 + 1;
    /// Ordinal, slot, filler, reason.
    pub const DOWNGRADE: usize = ORDINAL + 1 + 2 + 1;
    /// Ordinal, kind, path.
    pub const DIAGNOSTIC: usize = ORDINAL + 1 + PATH;
    /// Window, span start and end, failure.
    pub const WINDOW_FAILURE: usize = 4 + 4 + 4 + 1;
}

/// The bytes of the largest receipt that lists no row: every finding
/// detected, every candidate composed and refused without words, every
/// downgrade and every window failure, and the empty listed collections.
const UNLISTED_RECEIPT_BYTES: usize = {
    use widest::{COUNT, TOTAL};
    let detection = 1 + COUNT + MAX_DETECTED_SPANS * widest::FINDING;
    let finding_ids = 2 * COUNT + MAX_DETECTED_SPANS * widest::FINDING_ID;
    let outcomes = COUNT + MAX_DERIVATION_CANDIDATES * widest::UNLISTED_REFUSAL;
    let opened = COUNT + TOTAL;
    let admitted = COUNT + MAX_DERIVATION_CANDIDATES * widest::ADMIT_OUTCOME;
    let downgrades = COUNT + MAX_SLOT_DOWNGRADES * widest::DOWNGRADE;
    let diagnostics = COUNT + TOTAL;
    let windows = COUNT + (MAX_COMPOSE_WINDOWS + 1) * widest::WINDOW_FAILURE;
    detection + finding_ids + outcomes + opened + admitted + downgrades + diagnostics + windows
};

/// The bytes one more listed row adds to each listed collection at once: a
/// refusal that keeps its words instead of one that does not, an opened role
/// and an admission diagnostic, each at its widest.
const LISTED_ROW_BYTES: usize =
    widest::LISTED_REFUSAL - widest::UNLISTED_REFUSAL + widest::OPENED + widest::DIAGNOSTIC;

/// Rows a receipt lists of each open-ended collection: refusals that keep
/// their words, opened roles and admission diagnostics. As many as the
/// receipt's share of the record holds once every unlisted row is stored at
/// its widest. A reader is shown at most this many rows of one collection;
/// rows past it are counted in the collection's total.
pub const MAX_RECEIPT_LISTED_ROWS: usize =
    (MAX_RECEIPT_BYTES - UNLISTED_RECEIPT_BYTES) / LISTED_ROW_BYTES;

/// The bytes of the largest receipt the caps allow: every finding detected,
/// every candidate composed and refused with the first
/// [`MAX_RECEIPT_LISTED_ROWS`] keeping their words, every listed collection
/// full, every downgrade and every window failure, each row at its widest.
pub const WORST_CASE_RECEIPT_BYTES: usize =
    UNLISTED_RECEIPT_BYTES + MAX_RECEIPT_LISTED_ROWS * LISTED_ROW_BYTES;

// A receipt lists at least one row of each collection, never more refusals
// than candidates, and fits its share of the record.
const _: () = assert!(MAX_RECEIPT_LISTED_ROWS > 0);
const _: () = assert!(MAX_RECEIPT_LISTED_ROWS <= MAX_DERIVATION_CANDIDATES);
const _: () = assert!(WORST_CASE_RECEIPT_BYTES <= MAX_RECEIPT_BYTES);

/// One receipt collection: at most [`MAX_RECEIPT_LISTED_ROWS`] rows in their
/// receipt order, and the exact count of every row the collection had.
///
/// - 3 opened roles → 3 rows, total 3.
/// - 4097 opened roles → the first [`MAX_RECEIPT_LISTED_ROWS`] rows, total 4097.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Listed<T> {
    rows: Box<[T]>,
    total: u32,
}

impl<T> Default for Listed<T> {
    fn default() -> Self {
        Self {
            rows: Box::default(),
            total: 0,
        }
    }
}

impl<T> Listed<T> {
    /// The first [`MAX_RECEIPT_LISTED_ROWS`] of `rows`, counting all of them.
    ///
    /// # Errors
    ///
    /// [`DerivationError::Limit`] for more rows than a count can hold.
    pub fn keep(mut rows: Vec<T>, collection: &'static str) -> Result<Self, DerivationError> {
        let total = u32::try_from(rows.len()).map_err(|_| DerivationError::Limit {
            rows: collection,
            count: rows.len(),
            limit: u32::MAX as usize,
        })?;
        rows.truncate(MAX_RECEIPT_LISTED_ROWS);
        Ok(Self {
            rows: rows.into_boxed_slice(),
            total,
        })
    }

    /// `rows` and `total` exactly as a receipt stored them.
    ///
    /// # Errors
    ///
    /// [`DerivationError::Limit`] above [`MAX_RECEIPT_LISTED_ROWS`] rows, and
    /// [`DerivationError::ListedTotal`] when `total` disagrees with them: it
    /// is below the rows, or above them while they leave room for more.
    pub fn stored(
        rows: Vec<T>,
        total: u32,
        collection: &'static str,
    ) -> Result<Self, DerivationError> {
        if rows.len() > MAX_RECEIPT_LISTED_ROWS {
            return Err(DerivationError::Limit {
                rows: collection,
                count: rows.len(),
                limit: MAX_RECEIPT_LISTED_ROWS,
            });
        }
        let listed = rows.len() as u32;
        if total < listed || (total > listed && rows.len() < MAX_RECEIPT_LISTED_ROWS) {
            return Err(DerivationError::ListedTotal(collection));
        }
        Ok(Self {
            rows: rows.into_boxed_slice(),
            total,
        })
    }

    /// Every row the collection had, listed or not.
    #[must_use]
    pub const fn total(&self) -> u32 {
        self.total
    }

    /// The listed rows.
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.rows
    }
}

impl<T> Deref for Listed<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        &self.rows
    }
}

impl<'a, T> IntoIterator for &'a Listed<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.rows.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_collection_lists_up_to_its_cap_and_counts_every_row() {
        for count in [
            0,
            3,
            MAX_RECEIPT_LISTED_ROWS,
            MAX_RECEIPT_LISTED_ROWS + 1,
            4097,
        ] {
            let listed = Listed::keep((0..count).collect::<Vec<_>>(), "rows").unwrap();
            assert_eq!(listed.total() as usize, count);
            assert_eq!(listed.len(), count.min(MAX_RECEIPT_LISTED_ROWS));
            assert!(listed.iter().copied().eq(0..listed.len()));
            assert_eq!(
                Listed::stored(listed.to_vec(), listed.total(), "rows").unwrap(),
                listed
            );
        }
    }

    #[test]
    fn a_stored_total_disagreeing_with_its_rows_is_refused() {
        let full: Vec<_> = (0..MAX_RECEIPT_LISTED_ROWS).collect();
        assert_eq!(
            Listed::stored(vec![1, 2], 1, "rows"),
            Err(DerivationError::ListedTotal("rows"))
        );
        assert_eq!(
            Listed::stored(vec![1, 2], 3, "rows"),
            Err(DerivationError::ListedTotal("rows"))
        );
        assert!(Listed::stored(full.clone(), 9000, "rows").is_ok());
        let mut over = full;
        over.push(0);
        assert!(matches!(
            Listed::stored(over, 9000, "rows"),
            Err(DerivationError::Limit { .. })
        ));
    }
}
