use brain_core::nodes::assertion_derivation::{DerivationGeneration, SchemaGenerationId};
use brain_metadata::{ReceiptProjection, RowScope};
use brain_protocol::ops::assertion_read::{
    InspectCollection, InspectCursor, InspectCursors, InspectPage, ASSERTION_INSPECT_MAX_ROWS,
};
use brain_protocol::ops::memory::trace_encoded_len;
use brain_protocol::MemoryInspectRequest;
use brain_storage::{wal::Lsn, SpaceIdentity};
use serde::{Deserialize, Serialize};

use super::inspect_storage;
use crate::error::OpError;

/// Startup-validated maximum for every inspect row collection.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(try_from = "u16", into = "u16")]
pub struct InspectPageLimit(u16);

impl InspectPageLimit {
    pub fn new(rows: u16) -> Result<Self, &'static str> {
        if (1..=ASSERTION_INSPECT_MAX_ROWS as u16).contains(&rows) {
            return Ok(Self(rows));
        }
        Err("memory inspect page maximum must be between 1 and 64")
    }
}

impl Default for InspectPageLimit {
    fn default() -> Self {
        Self(ASSERTION_INSPECT_MAX_ROWS as u16)
    }
}

impl TryFrom<u16> for InspectPageLimit {
    type Error = &'static str;

    fn try_from(rows: u16) -> Result<Self, Self::Error> {
        Self::new(rows)
    }
}

impl From<InspectPageLimit> for u16 {
    fn from(limit: InspectPageLimit) -> Self {
        limit.0
    }
}

/// Paging controls apply only to traced reads.
pub struct InspectPageRequest {
    limit: usize,
    cursors: Option<Box<InspectCursors>>,
}

impl InspectPageRequest {
    pub fn resolve(
        request: MemoryInspectRequest,
        maximum: InspectPageLimit,
    ) -> Result<Option<Self>, OpError> {
        if !request.trace {
            if request.limit.is_some()
                || request
                    .cursors
                    .as_ref()
                    .is_some_and(|cursors| !cursors.is_empty())
            {
                return Err(OpError::InvalidField {
                    field: "trace".into(),
                    expected: Some("true when paging".into()),
                    actual: Some("false".into()),
                    reason: "memory inspection paging requires trace".into(),
                });
            }
            return Ok(None);
        }
        let limit = request.limit.unwrap_or(u32::from(maximum.0));
        if limit == 0 {
            return Err(OpError::InvalidField {
                field: "limit".into(),
                expected: Some("positive row count".into()),
                actual: Some("0".into()),
                reason: "memory inspection limit must be positive".into(),
            });
        }
        Ok(Some(Self {
            limit: limit.min(u32::from(maximum.0)) as usize,
            cursors: request.cursors,
        }))
    }

    fn cursors(&self) -> impl Iterator<Item = (InspectCollection, InspectCursor)> + '_ {
        self.cursors
            .as_deref()
            .into_iter()
            .flat_map(InspectCursors::iter)
    }

    pub fn bind(
        self,
        scope: RowScope,
        identity: SpaceIdentity,
        memory: brain_core::MemoryId,
    ) -> Result<InspectScope, OpError> {
        let mut hash = blake3::Hasher::new_derive_key("brain memory inspect owner v1");
        hash.update(identity.namespace().as_bytes());
        hash.update(&scope.namespace_id.to_be_bytes());
        hash.update(&scope.space_id_bytes);
        hash.update(&memory.to_be_bytes());
        let owner = fingerprint(hash);
        for (collection, cursor) in self.cursors() {
            if cursor.collection() != collection || !cursor.belongs_to(owner) {
                return Err(OpError::InvalidInspectCursor { collection });
            }
        }
        Ok(InspectScope {
            owner,
            generation: *identity.generation().as_bytes(),
            request: self,
        })
    }
}

fn fingerprint(hash: blake3::Hasher) -> [u8; 16] {
    hash.finalize().as_bytes()[..16]
        .try_into()
        .expect("fixed fingerprint size")
}

pub enum InspectPublication {
    Active(Lsn, DerivationGeneration),
    Failed(Lsn, DerivationGeneration),
}

pub struct InspectScope {
    owner: [u8; 16],
    generation: [u8; 16],
    request: InspectPageRequest,
}

impl InspectScope {
    pub fn open(
        self,
        source_revision: u64,
        publication: InspectPublication,
        schema: SchemaGenerationId,
    ) -> Result<InspectPages, OpError> {
        let (kind, lsn, generation) = match publication {
            InspectPublication::Active(lsn, generation) => (1, lsn, generation),
            InspectPublication::Failed(lsn, generation) => (2, lsn, generation),
        };
        let mut hash = blake3::Hasher::new_derive_key("brain memory inspect snapshot v1");
        hash.update(&self.generation);
        hash.update(&source_revision.to_be_bytes());
        hash.update(&[kind]);
        hash.update(&lsn.raw().to_be_bytes());
        hash.update(&generation.get().to_be_bytes());
        hash.update(schema.as_bytes());
        let snapshot = fingerprint(hash);
        let mut starts = [None; InspectCollection::ALL.len()];
        for (collection, cursor) in self.request.cursors() {
            if !cursor.resumes(snapshot) {
                return Err(OpError::StaleInspectCursor { collection });
            }
            starts[collection as usize] = Some(usize::from(cursor.position()));
        }
        Ok(InspectPages {
            owner: self.owner,
            snapshot,
            starts,
            limit: self.request.limit,
        })
    }

    pub fn check_unpublished(self) -> Result<(), OpError> {
        if let Some((collection, _)) = self.request.cursors().next() {
            return Err(OpError::StaleInspectCursor { collection });
        }
        Ok(())
    }
}

/// Each receipt collection has its own allowance inside the shared trace budget.
const RECEIPT_ROW_BYTES: usize = 2 * 1024;

pub struct InspectPages {
    owner: [u8; 16],
    snapshot: [u8; 16],
    starts: [Option<usize>; InspectCollection::ALL.len()],
    limit: usize,
}

impl InspectPages {
    /// Pages `rows`, every one of which the collection holds.
    pub fn page<T: Serialize>(
        &mut self,
        collection: InspectCollection,
        rows: impl ExactSizeIterator<Item = T>,
        remaining: usize,
    ) -> Result<InspectPage<T>, OpError> {
        let total = rows.len() as u32;
        self.page_counted(collection, rows, total, remaining)
    }

    /// Pages the listed `rows` of a collection that holds `total` rows; the
    /// page reports `total` and a cursor reaches only listed rows.
    fn page_counted<T: Serialize>(
        &mut self,
        collection: InspectCollection,
        rows: impl ExactSizeIterator<Item = T>,
        total: u32,
        mut remaining: usize,
    ) -> Result<InspectPage<T>, OpError> {
        let listed = rows.len();
        let start = match self.starts[collection as usize].take() {
            Some(start) if start < listed => start,
            Some(_) => return Err(OpError::InvalidInspectCursor { collection }),
            None => 0,
        };
        let max_rows = self.limit.min(listed - start);
        let mut output = Vec::with_capacity(max_rows);
        for row in rows.skip(start).take(max_rows) {
            let Some(after) = remaining.checked_sub(trace_encoded_len(&row)) else {
                if output.is_empty() {
                    return Err(OpError::InspectRowTooLarge { collection });
                }
                break;
            };
            remaining = after;
            output.push(row);
        }
        let end = start + output.len();
        let next = if end < listed {
            let position = u16::try_from(end).map_err(inspect_storage)?;
            Some(
                InspectCursor::new(collection, position, self.owner, self.snapshot)
                    .map_err(inspect_storage)?,
            )
        } else {
            None
        };
        InspectPage::new(output, total, next).map_err(inspect_storage)
    }

    pub fn finish(self) -> Result<(), OpError> {
        if let Some(collection) = InspectCollection::ALL
            .into_iter()
            .find(|collection| self.starts[*collection as usize].is_some())
        {
            return Err(OpError::InvalidInspectCursor { collection });
        }
        Ok(())
    }
}

impl ReceiptProjection for InspectPages {
    type Rows<T> = InspectPage<T>;
    type Error = OpError;

    /// Pages the listed rows and reports every row the receipt counted.
    fn counted<T, U: Serialize>(
        &mut self,
        collection: InspectCollection,
        rows: &[T],
        total: u32,
        project: impl FnMut(&T) -> U,
    ) -> Result<InspectPage<U>, OpError> {
        self.page_counted(
            collection,
            rows.iter().map(project),
            total,
            RECEIPT_ROW_BYTES,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pages(limit: usize) -> InspectPages {
        InspectPages {
            owner: [1; 16],
            snapshot: [2; 16],
            starts: [None; InspectCollection::ALL.len()],
            limit,
        }
    }

    #[test]
    fn inspect_page_byte_limit_leaves_the_first_unreturned_row_for_the_next_page() {
        let collection = InspectCollection::Assertions;
        let rows = ["first", "second", "third"];
        let mut pager = pages(64);
        let allowance = trace_encoded_len(&rows[0]);
        let first = pager.page(collection, rows.into_iter(), allowance).unwrap();
        assert_eq!(first.rows(), &["first"]);
        assert_eq!(first.total(), 3);
        let cursor = first.next().unwrap();
        assert_eq!(cursor.position(), 1);
        pager.starts[collection as usize] = Some(usize::from(cursor.position()));
        let rest = pager.page(collection, rows.into_iter(), 64).unwrap();
        assert_eq!(rest.rows(), &["second", "third"]);
        assert_eq!(rest.total(), 3);
        assert_eq!(rest.next(), None);
    }

    #[test]
    fn listed_receipt_rows_page_to_the_listed_cap_and_report_every_counted_row() {
        use brain_core::nodes::assertion_derivation::MAX_RECEIPT_LISTED_ROWS;

        let collection = InspectCollection::AdmitDiagnostics;
        let counted = MAX_RECEIPT_LISTED_ROWS as u32 + 8;
        let listed = brain_core::nodes::assertion_derivation::Listed::keep(
            (0..counted).collect(),
            "admission diagnostics",
        )
        .unwrap();
        let mut seen = Vec::new();
        let mut cursor = None;
        loop {
            let mut pager = pages(10);
            pager.starts[collection as usize] =
                cursor.map(|c: InspectCursor| usize::from(c.position()));
            let page = pager.listed(collection, &listed, |row| *row).unwrap();
            assert_eq!(page.total(), counted);
            assert!(page.rows().len() <= 10);
            seen.extend_from_slice(page.rows());
            cursor = page.next();
            if cursor.is_none() {
                break;
            }
        }
        assert_eq!(
            seen,
            (0..MAX_RECEIPT_LISTED_ROWS as u32).collect::<Vec<_>>()
        );
    }

    #[test]
    fn inspect_page_refuses_an_oversize_first_row_instead_of_issuing_a_cursor() {
        let collection = InspectCollection::Assertions;
        let row = "oversize";
        let allowance = trace_encoded_len(&row) - 1;
        assert!(matches!(
            pages(64).page(collection, [row].into_iter(), allowance),
            Err(OpError::InspectRowTooLarge {
                collection: InspectCollection::Assertions
            })
        ));
    }

    #[test]
    fn failed_receipt_findings_continue_with_the_same_publication() {
        use brain_core::nodes::assertion_derivation::{
            ComposeFailure, DerivationReceipt, DetectFindings, DetectedSpan, DetectionLabelId,
            SpanId, StageState,
        };
        use brain_core::time::Span;
        use brain_protocol::ops::assertion_read::{ComposeReceiptView, DetectReceiptView};

        let schema = SchemaGenerationId::from_bytes([3; 32]);
        let generation = DerivationGeneration::new(1).unwrap();
        let span = Span::new(0, 1).unwrap();
        let receipt = DerivationReceipt::new(
            StageState::Completed(
                DetectFindings::new(
                    (0..3)
                        .map(|id| DetectedSpan {
                            id: SpanId(id),
                            label: DetectionLabelId(id as u16),
                            span,
                            score: 1.0,
                        })
                        .collect(),
                )
                .unwrap(),
            ),
            StageState::Failed(ComposeFailure::InvalidOutput),
            StageState::NotRun,
        )
        .unwrap();
        let bound = |cursors| InspectScope {
            owner: [5; 16],
            generation: [7; 16],
            request: InspectPageRequest {
                limit: 2,
                cursors: Some(Box::new(cursors)),
            },
        };
        let mut first = bound(InspectCursors::default())
            .open(1, InspectPublication::Failed(Lsn(2), generation), schema)
            .unwrap();
        let first = brain_metadata::project_receipt(schema, &receipt, &mut first).unwrap();
        assert!(matches!(
            first.compose,
            ComposeReceiptView::Failed(ComposeFailure::InvalidOutput)
        ));
        let DetectReceiptView::Completed { findings } = first.detect else {
            panic!("failed composition retains successful detection");
        };
        assert_eq!(findings.total(), 3);
        assert_eq!(
            findings.rows().iter().map(|row| row.id).collect::<Vec<_>>(),
            [0, 1]
        );

        let resume = InspectCursors {
            detect_findings: findings.next(),
            ..Default::default()
        };
        let mut last = bound(resume)
            .open(1, InspectPublication::Failed(Lsn(2), generation), schema)
            .unwrap();
        let last = brain_metadata::project_receipt(schema, &receipt, &mut last).unwrap();
        let DetectReceiptView::Completed { findings } = last.detect else {
            panic!("failed composition retains successful detection");
        };
        assert_eq!(findings.total(), 3);
        assert_eq!(findings.rows()[0].id, 2);
        assert_eq!(findings.next(), None);
        assert!(matches!(
            bound(resume).open(1, InspectPublication::Active(Lsn(2), generation), schema),
            Err(OpError::StaleInspectCursor {
                collection: InspectCollection::DetectFindings
            })
        ));
    }

    #[test]
    fn inspect_page_clamps_extended_limits_to_the_configured_maximum() {
        let request = MemoryInspectRequest {
            memory_id: 0,
            section_limit: None,
            as_of: None,
            include: Vec::new(),
            act_as: None,
            trace: true,
            limit: Some(u32::MAX),
            cursors: Default::default(),
        };
        let limit: InspectPageLimit = serde_json::from_str("3").unwrap();
        assert!(serde_json::from_str::<InspectPageLimit>("0").is_err());
        assert!(serde_json::from_str::<InspectPageLimit>("65").is_err());
        let request = InspectPageRequest::resolve(request, limit)
            .unwrap()
            .unwrap();
        let first = pages(request.limit)
            .page(InspectCollection::Assertions, 0..10, 64)
            .unwrap();
        assert_eq!(first.rows(), &[0, 1, 2]);
        assert_eq!(first.next().unwrap().position(), 3);
    }
}
