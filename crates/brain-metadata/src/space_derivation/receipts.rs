//! Receipt rows belong to the same committed assertion set as their admitted IDs.

use brain_core::nodes::assertion_derivation::{
    AdmissionDiagnostic, AdmissionDisposition, AdmissionReason, AdmitReceiptRow, AdmitRows,
    AssertionSetRows, ComposeDisposition, ComposeRefusal, ComposedAssertions, DerivationError,
    DerivationReceipt, DetectedSpans, Listed, SchemaGenerationId, SlotDowngrade, StageState,
};
use brain_protocol::ops::assertion_read::{
    AdmissionDiagnosticView, AdmitReceiptRowView, AdmitReceiptView, AssertionReadError,
    ComposeReceiptRowView, ComposeReceiptView, DerivationReceiptView, DetectReceiptView,
    DetectedSpanView, InspectCollection, OpenedRoleView, ReceiptRows, SlotDowngradeView,
    DERIVATION_RECEIPT_MAX_ROWS,
};

/// Completes the receipt; `refused` holds the compose refusals admission
/// confirmed for decoded rows, which the compose stage reports as refused.
pub fn complete_admission(
    findings: &DetectedSpans,
    composed: &ComposedAssertions,
    refused: &[(u32, ComposeRefusal)],
    mut outcomes: Vec<AdmitReceiptRow>,
    downgrades: Vec<SlotDowngrade>,
    mut diagnostics: Vec<AdmissionDiagnostic>,
) -> Result<DerivationReceipt, DerivationError> {
    let compose = composed.receipt_rows_refusing(findings, refused)?;
    outcomes.extend(compose.outcomes().iter().filter_map(|row| {
        let ComposeDisposition::Refused(refusal) = &row.outcome else {
            return None;
        };
        Some(AdmitReceiptRow {
            ordinal: row.ordinal,
            disposition: AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(
                refusal.reason(),
            )),
        })
    }));
    diagnostics.extend(composed.diagnostics().iter().filter(|diagnostic| {
        diagnostic.kind.is_repair()
            || outcomes.iter().any(|row| {
                row.ordinal == diagnostic.ordinal
                    && matches!(row.disposition, AdmissionDisposition::Admitted(_))
            })
    }));
    let admit = AdmitRows::new(outcomes, downgrades, diagnostics)?;
    DerivationReceipt::new(
        findings.clone().into_receipt(),
        StageState::Completed(compose),
        StageState::Completed(admit),
    )
}

/// Project each stage from the settled set using the caller's read limit.
pub fn project_derivation_receipt(
    rows: &AssertionSetRows,
    limit: usize,
) -> Result<DerivationReceiptView, AssertionReadError> {
    project_stage_receipt(rows.schema_generation_id(), rows.receipt(), limit)
}

pub fn project_stage_receipt(
    schema_generation_id: SchemaGenerationId,
    receipt: &DerivationReceipt,
    limit: usize,
) -> Result<DerivationReceiptView, AssertionReadError> {
    project_receipt(schema_generation_id, receipt, &mut ReceiptPrefix(limit))
}

/// Collection selection for a projection of one decoded receipt.
///
/// Every collection reaches [`Self::counted`] with the number of rows the receipt
/// counted, which for a collection listed only in part exceeds the listed rows.
pub trait ReceiptProjection {
    type Rows<T>;
    type Error;

    /// The projection of `rows`, the listed rows of a collection holding `total` rows.
    fn counted<T, U: serde::Serialize>(
        &mut self,
        collection: InspectCollection,
        rows: &[T],
        total: u32,
        project: impl FnMut(&T) -> U,
    ) -> Result<Self::Rows<U>, Self::Error>;

    /// The projection of a collection the receipt lists whole.
    fn rows<T, U: serde::Serialize>(
        &mut self,
        collection: InspectCollection,
        rows: &[T],
        project: impl FnMut(&T) -> U,
    ) -> Result<Self::Rows<U>, Self::Error> {
        let total = u32::try_from(rows.len()).unwrap_or(u32::MAX);
        self.counted(collection, rows, total, project)
    }

    /// The projection of a collection the receipt lists only in part; its total is
    /// [`Listed::total`], counting the rows past the listed ones.
    fn listed<T, U: serde::Serialize>(
        &mut self,
        collection: InspectCollection,
        rows: &Listed<T>,
        project: impl FnMut(&T) -> U,
    ) -> Result<Self::Rows<U>, Self::Error> {
        self.counted(collection, rows.as_slice(), rows.total(), project)
    }
}

pub type ProjectedReceipt<P> = DerivationReceiptView<
    DetectReceiptView<<P as ReceiptProjection>::Rows<DetectedSpanView>>,
    ComposeReceiptView<
        <P as ReceiptProjection>::Rows<u32>,
        <P as ReceiptProjection>::Rows<ComposeReceiptRowView>,
    >,
    AdmitReceiptView<
        <P as ReceiptProjection>::Rows<AdmitReceiptRowView>,
        <P as ReceiptProjection>::Rows<SlotDowngradeView>,
        <P as ReceiptProjection>::Rows<AdmissionDiagnosticView>,
    >,
>;

pub fn project_receipt<P: ReceiptProjection>(
    schema_generation_id: SchemaGenerationId,
    receipt: &DerivationReceipt,
    projection: &mut P,
) -> Result<ProjectedReceipt<P>, P::Error> {
    use InspectCollection::*;

    let detect = match receipt.detect() {
        StageState::NotRun => DetectReceiptView::NotRun,
        StageState::Failed(reason) => DetectReceiptView::Failed(*reason),
        StageState::Completed(findings) => DetectReceiptView::Completed {
            findings: projection.rows(DetectFindings, findings.as_slice(), |row| {
                DetectedSpanView {
                    id: row.id.0,
                    label: row.label.0,
                    span: row.span,
                    score: row.score,
                }
            })?,
        },
    };
    let compose = match receipt.compose() {
        StageState::NotRun => ComposeReceiptView::NotRun,
        StageState::Failed(reason) => ComposeReceiptView::Failed(*reason),
        StageState::Completed(rows) => ComposeReceiptView::Completed {
            used: projection.rows(ComposeUsed, rows.used(), |id| id.0)?,
            unused: projection.rows(ComposeUnused, rows.unused(), |id| id.0)?,
            outcomes: projection.rows(ComposeOutcomes, rows.outcomes(), |row| {
                ComposeReceiptRowView {
                    ordinal: row.ordinal,
                    outcome: row.outcome.clone(),
                    time_path: None,
                }
            })?,
            opened: ReceiptRows::<OpenedRoleView>::opened(
                rows.opened(),
                DERIVATION_RECEIPT_MAX_ROWS,
            ),
        },
    };
    let admit = match receipt.admit() {
        StageState::NotRun => AdmitReceiptView::NotRun,
        StageState::Failed(reason) => AdmitReceiptView::Failed(*reason),
        StageState::Completed(rows) => AdmitReceiptView::Completed {
            outcomes: projection.rows(AdmitOutcomes, rows.outcomes(), |row| {
                AdmitReceiptRowView {
                    ordinal: row.ordinal,
                    disposition: row.disposition,
                }
            })?,
            downgrades: projection.rows(AdmitDowngrades, rows.downgrades(), |row| {
                SlotDowngradeView {
                    ordinal: row.ordinal,
                    slot: row.slot,
                    filler: row.filler,
                    reason: row.reason,
                }
            })?,
            diagnostics: projection.listed(AdmitDiagnostics, rows.diagnostics(), |row| {
                AdmissionDiagnosticView(*row)
            })?,
        },
    };
    Ok(DerivationReceiptView {
        schema_generation_id,
        detect,
        compose,
        admit,
    })
}

struct ReceiptPrefix(usize);

impl ReceiptProjection for ReceiptPrefix {
    type Rows<T> = ReceiptRows<T>;
    type Error = AssertionReadError;

    fn counted<T, U: serde::Serialize>(
        &mut self,
        _collection: InspectCollection,
        rows: &[T],
        total: u32,
        project: impl FnMut(&T) -> U,
    ) -> Result<ReceiptRows<U>, AssertionReadError> {
        let returned = rows.iter().take(self.0.min(DERIVATION_RECEIPT_MAX_ROWS));
        ReceiptRows::new(returned.map(project).collect(), total)
    }
}

#[cfg(test)]
mod tests {
    use brain_core::nodes::assertion_derivation::MAX_RECEIPT_LISTED_ROWS;

    use super::*;

    #[test]
    fn listed_receipt_rows_stop_at_the_listed_cap_and_report_every_counted_row() {
        let counted = MAX_RECEIPT_LISTED_ROWS as u32 + 8;
        let listed = Listed::keep((0..counted).collect(), "admission diagnostics").unwrap();
        let rows = ReceiptPrefix(usize::MAX)
            .listed(InspectCollection::AdmitDiagnostics, &listed, |row| *row)
            .unwrap();
        assert_eq!(rows.total(), counted);
        assert_eq!(
            rows.rows(),
            (0..MAX_RECEIPT_LISTED_ROWS as u32).collect::<Vec<_>>()
        );
    }
}
