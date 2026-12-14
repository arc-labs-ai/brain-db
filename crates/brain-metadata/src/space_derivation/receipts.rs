//! Receipt rows belong to the same committed assertion set as their admitted IDs.

use brain_core::nodes::assertion_derivation::{
    AdmissionDiagnostic, AdmissionDisposition, AdmissionReason, AdmitReceiptRow, AdmitRows,
    AssertionSetRows, ComposeDisposition, ComposeReason, ComposedAssertions, DerivationError,
    DerivationReceipt, DetectedSpans, SchemaGenerationId, SlotDowngrade, StageState,
};
use brain_protocol::ops::assertion_read::{
    AdmissionDiagnosticView, AdmitReceiptRowView, AdmitReceiptView, AssertionReadError,
    ComposeReceiptRowView, ComposeReceiptView, DerivationReceiptView, DetectReceiptView,
    DetectedSpanView, ReceiptRows, SlotDowngradeView, DERIVATION_RECEIPT_MAX_ROWS,
};

pub fn complete_admission(
    findings: &DetectedSpans,
    composed: &ComposedAssertions,
    mut outcomes: Vec<AdmitReceiptRow>,
    downgrades: Vec<SlotDowngrade>,
    diagnostics: Vec<AdmissionDiagnostic>,
) -> Result<DerivationReceipt, DerivationError> {
    let compose = composed.receipt_rows(findings)?;
    outcomes.extend(compose.outcomes().iter().filter_map(|row| {
        let ComposeDisposition::Rejected(reason) = row.outcome else {
            return None;
        };
        Some(AdmitReceiptRow {
            ordinal: row.ordinal,
            disposition: AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(reason)),
        })
    }));
    let admit = AdmitRows::new(outcomes, downgrades, diagnostics)?;
    DerivationReceipt::new(
        StageState::Completed(findings.clone().into_findings()),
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
    let detect = match receipt.detect() {
        StageState::NotRun => DetectReceiptView::NotRun,
        StageState::Failed(reason) => DetectReceiptView::Failed(*reason),
        StageState::Completed(findings) => DetectReceiptView::Completed {
            findings: project_rows(findings.as_slice(), limit, |row| DetectedSpanView {
                id: row.id.0,
                label: row.label.0,
                span: row.span,
                score: row.score,
            })?,
        },
    };
    let compose = match receipt.compose() {
        StageState::NotRun => ComposeReceiptView::NotRun,
        StageState::Failed(reason) => ComposeReceiptView::Failed(*reason),
        StageState::Completed(rows) => ComposeReceiptView::Completed {
            used: project_rows(rows.used(), limit, |id| id.0)?,
            unused: project_rows(rows.unused(), limit, |id| id.0)?,
            outcomes: project_rows(rows.outcomes(), limit, |row| {
                let (outcome, time_path) = match row.outcome {
                    ComposeDisposition::Rejected(ComposeReason::MalformedTimeAt(path)) => (
                        ComposeDisposition::Rejected(ComposeReason::MalformedTime),
                        Some(path),
                    ),
                    outcome => (outcome, None),
                };
                ComposeReceiptRowView {
                    ordinal: row.ordinal,
                    outcome,
                    time_path,
                }
            })?,
        },
    };
    let admit = match receipt.admit() {
        StageState::NotRun => AdmitReceiptView::NotRun,
        StageState::Failed(reason) => AdmitReceiptView::Failed(*reason),
        StageState::Completed(rows) => AdmitReceiptView::Completed {
            outcomes: project_rows(rows.outcomes(), limit, |row| AdmitReceiptRowView {
                ordinal: row.ordinal,
                disposition: match row.disposition {
                    AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(
                        ComposeReason::MalformedTimeAt(_),
                    )) => AdmissionDisposition::Dropped(AdmissionReason::ComposeRejected(
                        ComposeReason::MalformedTime,
                    )),
                    disposition => disposition,
                },
            })?,
            downgrades: project_rows(rows.downgrades(), limit, |row| SlotDowngradeView {
                ordinal: row.ordinal,
                slot: row.slot,
                filler: row.filler,
                reason: row.reason,
            })?,
            diagnostics: project_rows(rows.diagnostics(), limit, |row| {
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

fn project_rows<T, U>(
    rows: &[T],
    limit: usize,
    project: impl FnMut(&T) -> U,
) -> Result<ReceiptRows<U>, AssertionReadError> {
    let returned = rows.iter().take(limit.min(DERIVATION_RECEIPT_MAX_ROWS));
    ReceiptRows::new(returned.map(project).collect(), rows.len() as u32)
}
