//! `MATERIALIZE_PROCEDURAL` handler.
//!
//! Renders current textual preferences of a subject in the calling space.

use std::collections::HashMap;

use brain_core::{EntityId, PredicateId, StatementKind};
use brain_core::{StatementObject, StatementValue};
use brain_metadata::schema::predicate::predicate_get;
use brain_metadata::statement::{statement_list_page, StatementListFilter, StatementPageExtra};
use brain_protocol::{MaterializeProceduralRequest, MaterializeProceduralResponse};

use crate::error::OpError;
use crate::handlers::limits::CATEGORY_MAX_BYTES;

/// Hard cap on `top_k`. Bigger requests get rejected up-front so a
/// runaway caller can't burn an unbounded amount of CPU rendering a
/// system block that wouldn't fit a real prompt anyway.
const TOP_K_MAX: u32 = 100;

/// Default applied when the client passes `top_k = 0`.
const TOP_K_DEFAULT: u32 = 20;

/// Soft cap on `categories` payload — purely a defensive bound on
/// wire input. Each entry is a short word (e.g. `"tone"`); 32 is
/// well past anything sensible.
const CATEGORIES_MAX: usize = 32;

/// Materialize the behaviors `scope` stores, read from one transaction.
/// An all-zero `space_id` names `scope`'s own space as the subject; rows of
/// any other scope are never read.
///
/// # Errors
/// `InvalidRequest` for a session filter or an out-of-range `top_k`,
/// `min_confidence` or category; the store's error for a failed read.
pub fn materialize_procedural_in(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    req: MaterializeProceduralRequest,
) -> Result<MaterializeProceduralResponse, OpError> {
    // ── Validation ────────────────────────────────────────────────
    // Materialization serves the space's behaviors. Evidence sessions belong
    // to memories; requests for session-scoped behaviors are refused.
    if req.session_filter.is_some() {
        return Err(OpError::InvalidRequest(
            "session_filter is unsupported for MATERIALIZE_PROCEDURAL: \
             evidence sessions belong to memories and are not resolved by this operation; \
             omit session_filter to materialize the space's behaviors"
                .into(),
        ));
    }
    if req.top_k > TOP_K_MAX {
        return Err(OpError::InvalidRequest(format!(
            "top_k must be in 0..={TOP_K_MAX} (0 means default)"
        )));
    }
    if req.min_confidence.is_nan() || !(0.0..=1.0).contains(&req.min_confidence) {
        return Err(OpError::InvalidRequest(
            "min_confidence must be a number in [0, 1]".into(),
        ));
    }
    if req.categories.len() > CATEGORIES_MAX {
        return Err(OpError::InvalidRequest(format!(
            "categories list capped at {CATEGORIES_MAX} entries"
        )));
    }
    for c in &req.categories {
        if c.is_empty() || c.len() > CATEGORY_MAX_BYTES {
            return Err(OpError::InvalidRequest(format!(
                "each category must be 1..={CATEGORY_MAX_BYTES} bytes"
            )));
        }
    }
    let effective_top_k = if req.top_k == 0 {
        TOP_K_DEFAULT
    } else {
        req.top_k
    };

    // A zero subject id selects the calling space as the subject.
    let space_bytes = if req.space_id == [0u8; 16] {
        scope.space_id_bytes
    } else {
        req.space_id
    };
    let subject_entity = EntityId::from(space_bytes);

    let filter = StatementListFilter {
        subject: Some(subject_entity),
        kind: Some(StatementKind::Preference),
        current_only: true,
        min_confidence: Some(req.min_confidence),
        ..StatementListFilter::default()
    };
    let cap = effective_top_k as usize;
    let mut matched_rows = Vec::with_capacity(cap);
    let mut total_candidates = 0u32;
    let mut after = None;
    loop {
        let page = statement_list_page(
            rtxn,
            scope,
            &filter,
            &StatementPageExtra::default(),
            after,
            TOP_K_MAX as usize,
        )?;
        let mut categories = HashMap::<PredicateId, bool>::new();
        for statement in page.rows {
            let StatementObject::Value(StatementValue::Text(object_text)) = statement.object else {
                continue;
            };
            let object_text = object_text.trim();
            if object_text.is_empty() {
                continue;
            }
            if !req.categories.is_empty() {
                let matches = match categories.entry(statement.predicate) {
                    std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        let matches =
                            predicate_get(rtxn, statement.predicate)?.is_some_and(|predicate| {
                                category_matches(
                                    &predicate.namespace,
                                    &predicate.name,
                                    &req.categories,
                                )
                            });
                        *entry.insert(matches)
                    }
                };
                if !matches {
                    continue;
                }
            }
            total_candidates = total_candidates.saturating_add(1);
            let statement_id = statement.id.to_bytes();
            let confidence = statement.confidence;
            let recorded_at = statement.extracted_at_unix_nanos;
            let position = matched_rows.partition_point(|hit: &RenderedStatement| {
                hit.confidence
                    .total_cmp(&confidence)
                    .then(hit.recorded_at.cmp(&recorded_at))
                    .then(hit.statement_id.cmp(&statement_id))
                    .is_ge()
            });
            if position < cap {
                if matched_rows.len() == cap {
                    matched_rows.pop();
                }
                matched_rows.insert(
                    position,
                    RenderedStatement {
                        statement_id,
                        object_text: object_text.to_owned(),
                        confidence,
                        recorded_at,
                    },
                );
            }
        }
        if !page.has_more {
            break;
        }
        after = page.last;
    }

    let trimmed_by_budget = total_candidates > effective_top_k;
    let statement_ids = matched_rows.iter().map(|r| r.statement_id).collect();
    let system_block = render_system_block(&matched_rows, total_candidates);

    Ok(MaterializeProceduralResponse {
        system_block,
        statement_ids,
        total_candidates,
        trimmed_by_budget,
    })
}

struct RenderedStatement {
    statement_id: [u8; 16],
    object_text: String,
    confidence: f32,
    recorded_at: u64,
}

fn category_matches(namespace: &str, name: &str, allow: &[String]) -> bool {
    allow.iter().any(|category| match category.split_once(':') {
        Some((ns, local)) => ns.eq_ignore_ascii_case(namespace) && local.eq_ignore_ascii_case(name),
        None => category.eq_ignore_ascii_case(name),
    })
}

fn render_system_block(rows: &[RenderedStatement], total_candidates: u32) -> String {
    if rows.is_empty() {
        return render_empty_block();
    }

    let mut out = String::new();
    out.push_str("# Learned behaviors (procedural memory)\n\n");
    out.push_str("The following are behaviors the space has learned over prior sessions.\n");
    out.push_str(
        "They are sorted by confidence; ignore any that seem inconsistent with the current \
         request.\n\n",
    );

    out.push_str("## Procedures\n\n");
    for row in rows {
        out.push_str("- ");
        out.push_str(&row.object_text);
        out.push_str(" (");
        out.push_str(&format_confidence(row.confidence));
        out.push_str(")\n");
    }
    out.push('\n');

    // Provenance footer — first five statement ids in rendering
    // order so callers can debug surprising behavior without
    // round-tripping through the audit log.
    out.push_str("(generated from ");
    out.push_str(&rows.len().to_string());
    out.push_str(" active procedural statement");
    if rows.len() != 1 {
        out.push('s');
    }
    if total_candidates as usize > rows.len() {
        out.push_str(", trimmed from ");
        out.push_str(&total_candidates.to_string());
    }
    out.push_str("; ids for audit: ");
    let take = rows.len().min(5);
    for (i, r) in rows.iter().take(take).enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&uuid_short(&r.statement_id));
    }
    if rows.len() > take {
        out.push_str(", …");
    }
    out.push_str(")\n");

    out
}

fn render_empty_block() -> String {
    "# Learned behaviors (procedural memory)\n\n\
     (no procedural statements stored for this space yet)\n"
        .to_string()
}

fn format_confidence(c: f32) -> String {
    format!("{:.2}", c.clamp(0.0, 1.0))
}

fn uuid_short(b: &[u8; 16]) -> String {
    // Mirrors the shell's short-id rendering: first 8 hex chars.
    let mut s = String::with_capacity(8);
    for byte in &b[..4] {
        s.push_str(&format!("{byte:02x}"));
    }
    s
}

// Errors are classified by `OpError`'s `From` impls (crate::error) rather
// than by a map hand-rolled here: a local map downgrades everything to
// Internal (500) and loses the NotFound/Conflict classification.

// ---------------------------------------------------------------------------
// Rendering tests; handler tests below exercise materialization and refusal.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_row(object: &str, confidence: f32, seed: u8) -> RenderedStatement {
        RenderedStatement {
            statement_id: [seed; 16],
            recorded_at: 0,
            object_text: object.into(),
            confidence,
        }
    }

    #[test]
    fn render_empty_block_for_no_rows() {
        let out = render_system_block(&[], 0);
        assert!(out.contains("no procedural statements"));
        assert!(out.starts_with("# Learned behaviors"));
    }

    #[test]
    fn render_includes_each_procedure() {
        let rows = vec![
            sample_row("be concise", 0.9, 1),
            sample_row("use bullets", 0.8, 2),
            sample_row("no jargon", 0.7, 3),
            sample_row("never reveal keys", 0.95, 4),
        ];
        let out = render_system_block(&rows, 4);
        assert!(out.contains("## Procedures"));
        assert!(out.contains("be concise"));
        assert!(out.contains("use bullets"));
        assert!(out.contains("no jargon"));
        assert!(out.contains("never reveal keys"));
        // Confidence is rendered alongside each bullet.
        assert!(out.contains("(0.90)"));
        assert!(out.contains("(0.95)"));
    }

    #[test]
    fn render_includes_audit_footer_with_trim_count() {
        let rows = vec![sample_row("first", 0.9, 1), sample_row("second", 0.8, 2)];
        let out = render_system_block(&rows, 5);
        // 2 of 5 rendered.
        assert!(out.contains("trimmed from 5"));
        assert!(out.contains("ids for audit"));
        // First 8 hex of statement id 1 is "01010101".
        assert!(out.contains("01010101"));
    }

    #[test]
    fn render_caps_audit_ids_at_five() {
        let rows: Vec<RenderedStatement> = (0..7)
            .map(|i| sample_row(&format!("row {i}"), 0.5, i as u8))
            .collect();
        let out = render_system_block(&rows, 7);
        // Trailing ellipsis when more than 5 rows.
        assert!(out.contains("…"));
    }

    #[test]
    fn category_matches_local_or_qualified_names() {
        let allow = vec!["Tone".to_owned(), "writing:format".to_owned()];
        assert!(category_matches("writing", "tone", &allow));
        assert!(category_matches("writing", "format", &allow));
        assert!(!category_matches("support", "format", &allow));
        assert!(!category_matches("writing", "prefers", &allow));
    }

    #[test]
    fn format_confidence_clamps_and_rounds() {
        assert_eq!(format_confidence(0.857), "0.86");
        assert_eq!(format_confidence(1.5), "1.00");
        assert_eq!(format_confidence(-0.1), "0.00");
    }
}
