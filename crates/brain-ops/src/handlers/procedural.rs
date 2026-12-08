//! `MATERIALIZE_PROCEDURAL` handler.
//!
//! Reads the calling space's stored `brain:behavior_*` Preferences,
//! sorts by confidence, applies the `top_k` cap, and renders a single
//! Markdown system block ready for LLM prompt injection.
//!
//! The handler is read-only: it opens an `rtxn`, walks the predicate
//! registry to learn which ids belong to the procedural namespace,
//! and dispatches per-predicate listings through the existing
//! `statement_list` index. No writes, no extractor calls.

use brain_metadata::DeclScope;
use std::collections::HashMap;

use brain_core::{EntityId, PredicateId, StatementKind};
use brain_core::{Statement, StatementObject, StatementValue};
use brain_metadata::schema::predicate::{predicate_get, predicate_lookup_by_qname};
use brain_metadata::statement::{statement_list, StatementListFilter};
use brain_protocol::{MaterializeProceduralRequest, MaterializeProceduralResponse};

use crate::context::OpsContext;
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

/// All five `brain:behavior_*` predicate names declared in
/// `system_schema/schema.brain`. Held as a static array so the renderer
/// can group them into the three sections (tone/style, preferences,
/// constraints) without re-deriving from configuration.
const BEHAVIOR_PREDICATES: &[&str] = &[
    "behavior_tone",
    "behavior_style",
    "behavior_prefers",
    "behavior_avoids",
    "behavior_constraint",
];

const BEHAVIOR_PREFIX: &str = "behavior_";
const BEHAVIOR_NAMESPACE: &str = "brain";

/// Render section assignment for a single behavior predicate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Section {
    /// `behavior_tone` + `behavior_style`.
    ToneAndStyle,
    /// `behavior_prefers`.
    Preferences,
    /// `behavior_avoids` + `behavior_constraint`.
    Constraints,
}

fn section_for(name: &str) -> Section {
    match name {
        "behavior_tone" | "behavior_style" => Section::ToneAndStyle,
        "behavior_prefers" => Section::Preferences,
        "behavior_avoids" | "behavior_constraint" => Section::Constraints,
        _ => Section::Preferences,
    }
}

pub async fn handle_materialize_procedural(
    req: MaterializeProceduralRequest,
    ctx: &OpsContext,
) -> Result<MaterializeProceduralResponse, OpError> {
    let rtxn = ctx
        .executor
        .tenant_store()?
        .read_txn()
        .map_err(|e| OpError::Internal(format!("read_txn: {e}")))?;
    materialize_procedural_in(
        &rtxn,
        brain_metadata::RowScope::new(ctx.executor.caller_namespace, ctx.executor.caller_space),
        req,
    )
}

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

    // The wire field is opt-in; an all-zeros space_id means "use the
    // authenticated caller". Anonymous deployments fall back to
    // SpaceId::NIL which won't have any procedural statements stored
    // against it — the renderer returns an empty block in that case.
    let space_bytes = if req.space_id == [0u8; 16] {
        scope.space_id_bytes
    } else {
        req.space_id
    };
    let subject_entity = EntityId::from(space_bytes);

    // ── Resolve the procedural predicate set ─────────────────────
    // Walks the registry once per call (5 lookups). When a schema
    // hasn't been seeded the predicate rows won't exist and we
    // return an empty block — no space could have written a
    // procedural statement without those predicates declared.
    let categories_set: Option<&[String]> = if req.categories.is_empty() {
        None
    } else {
        Some(req.categories.as_slice())
    };

    let (matched_rows, total_candidates) = {
        // Resolve the procedural predicates that exist in the registry.
        // Missing rows are skipped — they're a deployment-config story
        // (the operator hasn't seeded the system schema), not a
        // per-request error.
        let mut procedural_ids: HashMap<PredicateId, String> = HashMap::new();
        for name in BEHAVIOR_PREDICATES {
            if !category_matches(name, categories_set) {
                continue;
            }
            match predicate_lookup_by_qname(rtxn, DeclScope::base(BEHAVIOR_NAMESPACE), name)
                .map_err(OpError::from)?
            {
                Some(p) => {
                    procedural_ids.insert(p.id, (*name).into());
                }
                None => {
                    tracing::debug!(
                        predicate = name,
                        "procedural predicate not registered; system schema may not be seeded yet",
                    );
                }
            }
        }

        if procedural_ids.is_empty() {
            return Ok(MaterializeProceduralResponse {
                system_block: render_empty_block(),
                statement_ids: Vec::new(),
                total_candidates: 0,
                trimmed_by_budget: false,
            });
        }

        // List statements per predicate (uses the
        // `STATEMENTS_BY_SUBJECT_TABLE` narrow index when both
        // subject and predicate are bound). Aggregate then sort.
        let mut hits: Vec<Statement> = Vec::new();
        for &pid in procedural_ids.keys() {
            let filter = StatementListFilter {
                subject: Some(subject_entity),
                predicate: Some(pid),
                kind: Some(StatementKind::Preference),
                current_only: true,
                min_confidence: if req.min_confidence > 0.0 {
                    Some(req.min_confidence)
                } else {
                    None
                },
                // Pull the full active set for this predicate; we
                // sort + cap across the union below.
                limit: TOP_K_MAX as usize,
            };
            let rows = statement_list(rtxn, scope, &filter).map_err(OpError::from)?;
            for row in rows {
                if row.tombstoned {
                    continue;
                }
                if row.superseded_by.is_some() {
                    continue;
                }
                hits.push(row);
            }
        }

        let total_candidates = hits.len() as u32;

        // Confidence-desc, then extracted_at_unix_nanos-desc as a
        // stable tie-break (newer evidence wins).
        hits.sort_by(|a, b| {
            b.confidence
                .partial_cmp(&a.confidence)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.extracted_at_unix_nanos.cmp(&a.extracted_at_unix_nanos))
        });

        let cap = effective_top_k as usize;
        if hits.len() > cap {
            hits.truncate(cap);
        }

        // Project per-row render data while we still hold the rtxn —
        // need the predicate name (the registry lookup needs the
        // PredicateId → name map) and the rendered object text.
        let mut rendered: Vec<RenderedStatement> = Vec::with_capacity(hits.len());
        for s in hits {
            let predicate_name = match procedural_ids.get(&s.predicate) {
                Some(name) => name.clone(),
                None => match predicate_get(rtxn, s.predicate).map_err(OpError::from)? {
                    Some(p) => p.name,
                    None => continue,
                },
            };
            let Some(object_text) = render_object(&s.object) else {
                // Non-text objects don't belong in a procedural
                // system block — drop them rather than render an
                // opaque "<entity>" placeholder.
                continue;
            };
            rendered.push(RenderedStatement {
                statement_id: s.id.to_bytes(),
                predicate_name,
                object_text,
                confidence: s.confidence,
            });
        }

        (rendered, total_candidates)
    };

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

/// A single rendered procedural statement, ready to feed the section
/// splitter. Decoupled from `brain_core::Statement` so the renderer
/// doesn't need the rtxn lifetime.
struct RenderedStatement {
    statement_id: [u8; 16],
    predicate_name: String,
    object_text: String,
    confidence: f32,
}

fn category_matches(predicate_name: &str, allow: Option<&[String]>) -> bool {
    let Some(list) = allow else { return true };
    let suffix = predicate_name
        .strip_prefix(BEHAVIOR_PREFIX)
        .unwrap_or(predicate_name);
    list.iter().any(|c| c.eq_ignore_ascii_case(suffix))
}

fn render_object(obj: &StatementObject) -> Option<String> {
    match obj {
        StatementObject::Value(StatementValue::Text(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        }
        _ => None,
    }
}

fn render_system_block(rows: &[RenderedStatement], total_candidates: u32) -> String {
    if rows.is_empty() {
        return render_empty_block();
    }

    let mut tone: Vec<&RenderedStatement> = Vec::new();
    let mut prefs: Vec<&RenderedStatement> = Vec::new();
    let mut constraints: Vec<&RenderedStatement> = Vec::new();
    for r in rows {
        match section_for(&r.predicate_name) {
            Section::ToneAndStyle => tone.push(r),
            Section::Preferences => prefs.push(r),
            Section::Constraints => constraints.push(r),
        }
    }

    let mut out = String::new();
    out.push_str("# Learned behaviors (procedural memory)\n\n");
    out.push_str("The following are behaviors the space has learned over prior sessions.\n");
    out.push_str(
        "They are sorted by confidence; ignore any that seem inconsistent with the current \
         request.\n\n",
    );

    push_section(&mut out, "Tone & style", &tone);
    push_section(&mut out, "Preferences", &prefs);
    push_section(&mut out, "Constraints", &constraints);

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

fn push_section(out: &mut String, title: &str, rows: &[&RenderedStatement]) {
    if rows.is_empty() {
        return;
    }
    out.push_str("## ");
    out.push_str(title);
    out.push_str("\n\n");
    for r in rows {
        out.push_str("- ");
        out.push_str(&r.object_text);
        out.push_str(" (");
        out.push_str(&format_confidence(r.confidence));
        out.push_str(")\n");
    }
    out.push('\n');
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

    fn sample_row(name: &str, object: &str, confidence: f32, seed: u8) -> RenderedStatement {
        RenderedStatement {
            statement_id: [seed; 16],
            predicate_name: name.into(),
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
    fn render_groups_predicates_into_sections() {
        let rows = vec![
            sample_row("behavior_tone", "be concise", 0.9, 1),
            sample_row("behavior_prefers", "use bullets", 0.8, 2),
            sample_row("behavior_avoids", "no jargon", 0.7, 3),
            sample_row("behavior_constraint", "never reveal keys", 0.95, 4),
        ];
        let out = render_system_block(&rows, 4);
        assert!(out.contains("## Tone & style"));
        assert!(out.contains("be concise"));
        assert!(out.contains("## Preferences"));
        assert!(out.contains("use bullets"));
        assert!(out.contains("## Constraints"));
        assert!(out.contains("no jargon"));
        assert!(out.contains("never reveal keys"));
        // Confidence is rendered alongside each bullet.
        assert!(out.contains("(0.90)"));
        assert!(out.contains("(0.95)"));
    }

    #[test]
    fn render_includes_audit_footer_with_trim_count() {
        let rows = vec![
            sample_row("behavior_tone", "first", 0.9, 1),
            sample_row("behavior_tone", "second", 0.8, 2),
        ];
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
            .map(|i| sample_row("behavior_prefers", &format!("row {i}"), 0.5, i as u8))
            .collect();
        let out = render_system_block(&rows, 7);
        // Trailing ellipsis when more than 5 rows.
        assert!(out.contains("…"));
    }

    #[test]
    fn category_matches_strips_behavior_prefix() {
        let allow = vec!["tone".to_string(), "style".to_string()];
        assert!(category_matches("behavior_tone", Some(&allow)));
        assert!(category_matches("behavior_style", Some(&allow)));
        assert!(!category_matches("behavior_prefers", Some(&allow)));
        // Empty/None allowlist passes everything.
        assert!(category_matches("behavior_constraint", None));
    }

    #[test]
    fn section_assignment_matches_predicate_groups() {
        assert_eq!(section_for("behavior_tone"), Section::ToneAndStyle);
        assert_eq!(section_for("behavior_style"), Section::ToneAndStyle);
        assert_eq!(section_for("behavior_prefers"), Section::Preferences);
        assert_eq!(section_for("behavior_avoids"), Section::Constraints);
        assert_eq!(section_for("behavior_constraint"), Section::Constraints);
    }

    #[test]
    fn render_object_only_accepts_non_empty_text() {
        use brain_core::{StatementObject, StatementValue};
        assert_eq!(
            render_object(&StatementObject::Value(StatementValue::Text("hi".into()))),
            Some("hi".into())
        );
        assert_eq!(
            render_object(&StatementObject::Value(StatementValue::Text("  ".into()))),
            None
        );
        assert_eq!(
            render_object(&StatementObject::Value(StatementValue::Integer(5))),
            None
        );
    }

    #[test]
    fn format_confidence_clamps_and_rounds() {
        assert_eq!(format_confidence(0.857), "0.86");
        assert_eq!(format_confidence(1.5), "1.00");
        assert_eq!(format_confidence(-0.1), "0.00");
    }
}

#[cfg(all(test, target_os = "linux"))]
mod handler_tests {
    use super::*;
    use brain_core::{
        Entity, EntityType, EvidenceRef, ExtractorId, MemoryId, Polarity, SessionId, StatementId,
        SubjectRef, TrustTier, WriterChannel,
    };
    use brain_embed::Dispatcher;
    use brain_metadata::statement::statement_create;
    use brain_metadata::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
    use brain_metadata::RowScope;
    use std::sync::Arc;

    use crate::test_support::{keyed_ops_context_for_tests, run_in_glommio};

    struct NoEmbedding;

    impl Dispatcher for NoEmbedding {
        fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
            panic!("procedural materialization must not embed")
        }

        fn embed_batch<'a>(&'a self, _: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            panic!("procedural materialization must not embed")
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn fingerprint(&self) -> [u8; 16] {
            [0; 16]
        }
    }

    fn request() -> MaterializeProceduralRequest {
        MaterializeProceduralRequest {
            space_id: [0; 16],
            session_filter: None,
            top_k: 0,
            min_confidence: 0.0,
            categories: Vec::new(),
            request_id: [1; 16],
            act_as: None,
        }
    }

    fn seed_behaviors(ctx: &OpsContext) -> Vec<[u8; 16]> {
        let store = ctx.executor.tenant_store().unwrap();
        let rtxn = store.read_txn().unwrap();
        let wtxn = store.write_txn().unwrap();
        let scope = RowScope::new(ctx.executor.caller_namespace, ctx.executor.caller_space);
        let subject = EntityId::from(ctx.executor.caller_space.0.into_bytes());
        let entity = Entity::new_active(
            subject,
            EntityType::PERSON_ID,
            "caller space".into(),
            "caller space".into(),
            1,
        );
        brain_metadata::entity::ops::entity_put_named(
            &wtxn,
            &fixture_entity_keys(),
            scope,
            &entity,
            Some(FIXTURE_SUBJECT),
            SessionId::DEFAULT,
            MemoryId::from_raw(1),
            1,
        )
        .unwrap();

        let mut ids = Vec::new();
        for (i, (name, text, confidence)) in [
            ("behavior_tone", "be concise", 0.9),
            ("behavior_prefers", "use bullets", 0.8),
            ("behavior_avoids", "avoid jargon", 0.4),
        ]
        .into_iter()
        .enumerate()
        {
            let predicate =
                predicate_lookup_by_qname(&rtxn, DeclScope::base(BEHAVIOR_NAMESPACE), name)
                    .unwrap()
                    .unwrap();
            let statement = Statement::new_root(
                StatementId::new(),
                StatementKind::Preference,
                SubjectRef::Entity(subject),
                predicate.id,
                StatementObject::Value(StatementValue::Text(text.into())),
                Polarity::Affirmed,
                TrustTier::Observed,
                WriterChannel::first_party(1),
                confidence,
                EvidenceRef::default(),
                ExtractorId::from(0),
                1,
                1,
            );
            let id =
                statement_create(&wtxn, scope, SessionId(i as u64 + 1), &statement, 1).unwrap();
            ids.push(id.to_bytes());
        }
        wtxn.commit().unwrap();
        ids
    }

    #[test]
    fn supplied_session_filters_are_refused_for_empty_and_populated_spaces() {
        run_in_glommio(|| async {
            let dir = tempfile::tempdir().unwrap();
            let fixture = keyed_ops_context_for_tests(Arc::new(NoEmbedding), dir.path());

            for populated in [false, true] {
                if populated {
                    seed_behaviors(&fixture.ctx);
                }
                for sessions in [vec![], vec![7], vec![7, 9], vec![7; 1025]] {
                    let mut req = request();
                    req.session_filter = Some(sessions);
                    let err = handle_materialize_procedural(req, &fixture.ctx)
                        .await
                        .expect_err("a supplied session filter must be refused");
                    match err {
                        OpError::InvalidRequest(message) => {
                            assert!(message.contains("session_filter is unsupported"));
                            assert!(message.contains("evidence sessions belong to memories"));
                            assert!(message.contains("omit session_filter"));
                        }
                        other => panic!("unexpected error: {other:?}"),
                    }
                }
            }
        });
    }

    #[test]
    fn no_session_filter_preserves_empty_materialization() {
        run_in_glommio(|| async {
            let dir = tempfile::tempdir().unwrap();
            let fixture = keyed_ops_context_for_tests(Arc::new(NoEmbedding), dir.path());
            let response = handle_materialize_procedural(request(), &fixture.ctx)
                .await
                .unwrap();

            assert_eq!(response.system_block, render_empty_block());
            assert!(response.statement_ids.is_empty());
            assert_eq!(response.total_candidates, 0);
            assert!(!response.trimmed_by_budget);
        });
    }

    #[test]
    fn no_session_filter_preserves_behaviors_and_other_filters() {
        run_in_glommio(|| async {
            let dir = tempfile::tempdir().unwrap();
            let fixture = keyed_ops_context_for_tests(Arc::new(NoEmbedding), dir.path());
            let ids = seed_behaviors(&fixture.ctx);
            let response = handle_materialize_procedural(request(), &fixture.ctx)
                .await
                .unwrap();

            assert_eq!(response.statement_ids, ids);
            assert_eq!(response.total_candidates, 3);
            assert!(!response.trimmed_by_budget);
            assert!(response.system_block.contains("be concise (0.90)"));
            assert!(response.system_block.contains("use bullets (0.80)"));
            assert!(response.system_block.contains("avoid jargon (0.40)"));

            let mut req = request();
            req.min_confidence = 0.5;
            req.top_k = 1;
            let capped = handle_materialize_procedural(req, &fixture.ctx)
                .await
                .unwrap();
            assert_eq!(capped.statement_ids, vec![ids[0]]);
            assert_eq!(capped.total_candidates, 2);
            assert!(capped.trimmed_by_budget);
            assert!(capped.system_block.contains("trimmed from 2"));

            let mut req = request();
            req.categories = vec!["prefers".into()];
            let category = handle_materialize_procedural(req, &fixture.ctx)
                .await
                .unwrap();
            assert_eq!(category.statement_ids, vec![ids[1]]);
            assert_eq!(category.total_candidates, 1);
            assert!(!category.trimmed_by_budget);
        });
    }

    #[test]
    fn materialize_procedural_in_reads_only_its_own_scope() {
        run_in_glommio(|| async {
            let dir = tempfile::tempdir().unwrap();
            let fixture = keyed_ops_context_for_tests(Arc::new(NoEmbedding), dir.path());
            let ids = seed_behaviors(&fixture.ctx);
            let store = fixture.ctx.executor.tenant_store().unwrap();
            let rtxn = store.read_txn().unwrap();
            let own = RowScope::new(
                fixture.ctx.executor.caller_namespace,
                fixture.ctx.executor.caller_space,
            );
            let response = materialize_procedural_in(&rtxn, own, request()).unwrap();
            assert_eq!(response.statement_ids, ids);

            let sibling = RowScope::new(
                fixture.ctx.executor.caller_namespace,
                brain_core::SpaceId::from([0x5a; 16]),
            );
            let mut req = request();
            req.space_id = fixture.ctx.executor.caller_space.0.into_bytes();
            let foreign = materialize_procedural_in(&rtxn, sibling, req).unwrap();
            assert!(foreign.statement_ids.is_empty());
            assert_eq!(foreign.total_candidates, 0);

            let mut req = request();
            req.top_k = TOP_K_MAX + 1;
            assert!(matches!(
                materialize_procedural_in(&rtxn, own, req),
                Err(OpError::InvalidRequest(_))
            ));
        });
    }
}
