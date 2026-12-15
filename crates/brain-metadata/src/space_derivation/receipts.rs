//! Receipt rows belong to the same committed assertion set as their admitted IDs.

use brain_core::nodes::assertion_derivation::{
    AdmissionDiagnostic, AdmissionDisposition, AdmissionReason, AdmitReceiptRow, AdmitRows,
    AssertionSetRows, ComposeDisposition, ComposedAssertions, DerivationError, DerivationReceipt,
    DetectedSpans, SchemaGenerationId, SlotDowngrade, StageState,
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
    mut diagnostics: Vec<AdmissionDiagnostic>,
) -> Result<DerivationReceipt, DerivationError> {
    let compose = composed.receipt_rows(findings)?;
    outcomes.extend(compose.outcomes().iter().filter_map(|row| {
        let ComposeDisposition::Refused(refusal) = row.outcome else {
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
            outcomes: project_rows(rows.outcomes(), limit, |row| ComposeReceiptRowView {
                ordinal: row.ordinal,
                outcome: row.outcome,
                time_path: None,
            })?,
        },
    };
    let admit = match receipt.admit() {
        StageState::NotRun => AdmitReceiptView::NotRun,
        StageState::Failed(reason) => AdmitReceiptView::Failed(*reason),
        StageState::Completed(rows) => AdmitReceiptView::Completed {
            outcomes: project_rows(rows.outcomes(), limit, |row| AdmitReceiptRowView {
                ordinal: row.ordinal,
                disposition: row.disposition,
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
