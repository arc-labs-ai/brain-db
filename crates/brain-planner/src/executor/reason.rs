//! `execute_reason` — evidence-traversal executor for the REASON
//! cognitive operation.
//!
//! Steps:
//!
//! 1. **Base resolution.** `ByMemoryId(id)` → base = `{id}` with
//!    `base_similarity = 1.0`. `ByText(t)` → embed + ANN search
//!    against the index; each hit's score is its `base_similarity`.
//! 2. **Two outward BFS traversals.** From the base set, walk along
//!    `supports_traversal.edge_kinds` (Supports + DerivedFrom by
//!    default) for supporting evidence; walk along
//!    `contradicts_traversal.edge_kinds` (Contradicts) for
//!    contradicting evidence. Each traversal uses parent pointers
//!    to reconstruct `edge_path`.
//! 3. **Scoring.** `score = base_similarity × decay(distance)`,
//!    `decay(d) = 1 / (1 + d)`. Edge-weight is pinned at 1.0 in v1
//!    (same gap as PLAN — per-edge weights aren't plumbed through
//!    `EvidenceItem` yet).
//! 4. **Confidence floor + trim.** Drop items below
//!    `plan.confidence_threshold`; trim to `aggregation.max_supporting`
//!    / `max_contradicting`.
//! 5. **Aggregate.** `confidence = (sum_s - sum_c) / (sum_s + sum_c)`;
//!    `0` when the denominator is `0`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::time::Instant;

use brain_core::{EdgeKind, MemoryId, Statement, StatementId};
use brain_embed::VECTOR_DIM;
use brain_metadata::schema::predicate::predicate_get;
use brain_metadata::statement::statement_get;
use brain_metadata::tables::edge::list_memory_edges_from;
use brain_metadata::tables::statement::{STATEMENTS_BY_EVIDENCE_TABLE, STATEMENTS_TABLE};
use brain_metadata::RowScope;
use brain_metadata::TextReader;
use brain_protocol::envelope::request::ObservationInput;

use super::path::memory_allowed;
use crate::plan::common::SessionScope;
use crate::plan::reason::ReasonPlan;
use crate::vsa::{cosine_to_centroid, semantic_centroid, Codebook};

use super::analogical::{self, EvidenceTriple};
use super::context::ExecutorContext;
use super::error::ExecError;
use super::result::{
    DerivedInference, EvidenceItem, InferenceKind, InferenceStep, InferenceStream,
    InferenceStreamTerminal, ReasonResult, ReasonStatus, ReasonTrace, ReasonTraceBase,
    ReasonTraceCandidate, ReasonTraceCentroid, ReasonTraceEdgeCandidate, ReasonTraceScoreBreakdown,
    ReasonTraceTrim, ReasonTraceWalk,
};
use super::stance;
use futures_lite::future::block_on;

/// Absolute-confidence shift (post-nudge vs. evidence-only) above
/// which a step is tagged `InferenceKind::AnalogicalInference` instead
/// of `EvidenceAccumulation`. `0.01` is comfortably above float noise
/// (`1e-6`) and requires the analogical-fit nudge to have actually
/// moved the aggregate, not just touched one item at the margin.
const ANALOGICAL_TAG_THRESHOLD: f32 = 0.01;

const BASE_RECALL_EF: usize = 32;

/// Run the evidence-traversal executor and project its result into a
/// stream of `InferenceStep` frames followed by a terminal summary.
///
/// **Honest scope (v1):** the algorithm aggregates supporting +
/// contradicting evidence into a single inference step — one (claim,
/// supporting, contradicting, confidence) tuple per ReasonRequest.
/// The stream therefore always has length 1 (or 0 when the base set
/// is empty); the multi-frame framing is in place so future passes
/// that split walks per traversal can emit a step per pass without
/// changing the wire contract.
///
/// `trace` mirrors RECALL's `trace_detail` convention: `false` (the
/// default) is the fast path with zero extra per-item capture; `true`
/// additionally populates [`InferenceStreamTerminal::trace`] (and, via
/// `execute_reason`, [`ReasonResult::trace`]) with the full per-stage
/// detail described on [`ReasonTrace`].
pub async fn execute_reason_stream(
    plan: ReasonPlan,
    ctx: &ExecutorContext,
    trace: bool,
) -> Result<InferenceStream, ExecError> {
    let result = execute_reason(plan, ctx, trace).await?;
    let confidence = result.confidence;
    let status = result.status;
    let trace_out = result.trace;
    let inference_kind = result.inference_kind;
    let mut steps: Vec<InferenceStep> = Vec::new();
    if !result.base_memories.is_empty() {
        steps.push(InferenceStep {
            step_index: 0,
            claim: result.claim,
            base_memories: result.base_memories.clone(),
            supporting: result.supporting,
            contradicting: result.contradicting,
            confidence,
            inference_kind,
        });
        // Claims drawn outward from the typed graph, one step each, after
        // the aggregate verdict on the observation.
        for (i, d) in result.derived.into_iter().enumerate() {
            steps.push(InferenceStep {
                step_index: u32::try_from(i + 1).unwrap_or(u32::MAX),
                claim: Some(d.claim),
                base_memories: result.base_memories.clone(),
                supporting: d.supporting,
                contradicting: d.contradicting,
                confidence: d.confidence,
                inference_kind: d.inference_kind,
            });
        }
    }
    let steps_emitted = u32::try_from(steps.len()).unwrap_or(u32::MAX);
    Ok(InferenceStream {
        steps,
        terminal: InferenceStreamTerminal {
            status,
            confidence,
            steps_emitted,
            trace: trace_out,
        },
    })
}

pub async fn execute_reason(
    plan: ReasonPlan,
    ctx: &ExecutorContext,
    trace: bool,
) -> Result<ReasonResult, ExecError> {
    // 1. Base resolution.
    let (base_scores, base_memories, mut base_trace) = resolve_base(&plan, ctx, trace)?;
    if base_scores.is_empty() {
        return Ok(ReasonResult {
            base_memories,
            supporting: Vec::new(),
            contradicting: Vec::new(),
            confidence: 0.0,
            status: ReasonStatus::Complete,
            trace: trace.then_some(ReasonTrace {
                base: base_trace,
                ..ReasonTrace::default()
            }),
            inference_kind: InferenceKind::EvidenceAccumulation,
            claim: observation_claim(&plan.observation),
            derived: Vec::new(),
        });
    }

    // Consensus direction across the base set. The outward walk uses
    // this to damp evidence whose memory text drifts away from the
    // topic — it can only quiet noise, never amplify past the
    // un-aligned baseline. `None` when the base is a singleton, when
    // any required text row is missing, or when an embed errors;
    // walk_outward then proceeds with neutral alignment (factor = 1).
    let (base_centroid, centroid_trace) =
        build_base_centroid(&plan.observation, &base_scores, ctx, trace);

    let started = Instant::now();
    let wall_ms = u64::from(plan.budget_wall_time_ms);
    let max_inferences = plan.max_inferences as usize;

    // 2. Two outward BFS traversals. Each returns a Vec<EvidenceItem>.
    let supports_kinds: HashSet<EdgeKind> =
        plan.supports_traversal.edge_kinds.iter().copied().collect();
    let contradicts_kinds: HashSet<EdgeKind> = plan
        .contradicts_traversal
        .edge_kinds
        .iter()
        .copied()
        .collect();

    // Direct-similarity items at distance 0.
    //
    // `ByMemoryId`: the observation memory itself is the (only) base item
    // and trivially supports itself.
    //
    // `ByText`: the base set is the observation's ANN neighbourhood, and
    // similarity is not agreement — a newer "the blocker is fixed" record
    // is as close to "X is blocked" as the record that says so. Each hit
    // is classified against the observation (`stance::stance_pass`):
    // supporting hits stay supporting, opposing hits become contradicting
    // evidence, and whichever side is older than the newest opposing
    // record is damped. Off-topic hits and hits whose agreement could not
    // be established — either text asserting no readable state, which is
    // every observation the English cue lexicons cannot read — count
    // towards neither sum, so such an observation aggregates to
    // confidence `0.0` rather than to its ANN similarity. Both
    // populations are reported separately on the trace: an empty
    // aggregate means "the stance could not be read" or "nothing on this
    // topic exists", and only the trace tells a caller which.
    let now = now_unix_nanos();
    let scope = RowScope::new(ctx.caller_namespace, ctx.caller_space);
    let observation_profile = observation_profile(&plan.observation, ctx)?;
    let mut stance_contradicting: Vec<EvidenceItem> = Vec::new();
    let mut direct_supporting: Vec<EvidenceItem> = Vec::new();
    let mut direct_trace: Vec<ReasonTraceScoreBreakdown> = Vec::new();
    match &plan.observation {
        ObservationInput::ByMemoryId(_) => {
            for (&id, &sim) in &base_scores {
                push_direct(
                    &mut direct_supporting,
                    &mut direct_trace,
                    id,
                    sim,
                    1.0,
                    trace,
                );
            }
        }
        ObservationInput::ByText(_) => {
            let ranked: Vec<(MemoryId, f32)> = base_memories
                .iter()
                .filter_map(|id| base_scores.get(id).map(|s| (*id, *s)))
                .collect();
            let store = ctx.tenant_store()?;
            let rtxn = store
                .read_txn()
                .map_err(|e| ExecError::MetadataReadFailed(e.to_string()))?;
            let rows = scoped_evidence::Rows::new(&rtxn, ctx, &plan.session_scope);
            let pass = scoped_evidence::stance_pass(
                &rows,
                &rtxn,
                store.subject_keys(),
                scope,
                &observation_profile,
                &ranked,
                now,
            )
            .map_err(|e| ExecError::MetadataReadFailed(e.to_string()))?;
            if trace {
                base_trace.undetermined = pass.undetermined;
                base_trace.unrelated = pass.unrelated;
            }
            for item in pass.supporting {
                let sim = base_scores
                    .get(&item.memory_id)
                    .copied()
                    .unwrap_or(item.score);
                let damp = if sim > 0.0 { item.score / sim } else { 1.0 };
                push_direct(
                    &mut direct_supporting,
                    &mut direct_trace,
                    item.memory_id,
                    sim,
                    damp,
                    trace,
                );
            }
            for item in pass.contradicting {
                let sim = base_scores
                    .get(&item.memory_id)
                    .copied()
                    .unwrap_or(item.score);
                let damp = if sim > 0.0 { item.score / sim } else { 1.0 };
                push_direct(
                    &mut stance_contradicting,
                    &mut direct_trace,
                    item.memory_id,
                    sim,
                    damp,
                    trace,
                );
            }
        }
    }

    // The outward walks start from the base memories that actually
    // support the observation: for `ByText` a Supports edge out of a
    // refuting memory supports the refutation, not the observation.
    let walk_base: HashMap<MemoryId, f32> = match &plan.observation {
        ObservationInput::ByMemoryId(_) => base_scores.clone(),
        ObservationInput::ByText(_) => direct_supporting
            .iter()
            .filter_map(|e| base_scores.get(&e.memory_id).map(|s| (e.memory_id, *s)))
            .collect(),
    };

    let (mut supporting, supports_walk_trace, mut scoring_trace) = walk_outward(
        &walk_base,
        &supports_kinds,
        plan.supports_traversal.max_depth,
        max_inferences,
        ctx,
        started,
        wall_ms,
        base_centroid.as_ref(),
        &plan.session_scope,
        trace,
    )?;

    supporting.extend(direct_supporting);
    if trace {
        scoring_trace.extend(direct_trace);
    }

    let (mut contradicting, contradicts_walk_trace, contradicting_scoring_trace) = walk_outward(
        &walk_base,
        &contradicts_kinds,
        plan.contradicts_traversal.max_depth,
        max_inferences,
        ctx,
        started,
        wall_ms,
        base_centroid.as_ref(),
        &plan.session_scope,
        trace,
    )?;
    if trace {
        scoring_trace.extend(contradicting_scoring_trace);
    }
    for item in stance_contradicting {
        if !contradicting.iter().any(|e| e.memory_id == item.memory_id) {
            contradicting.push(item);
        }
    }

    // 3+4. Apply confidence floor + trim.
    let floor = plan.confidence_threshold;
    let (mut supporting, supports_trim_trace) =
        filter_and_trim(supporting, floor, plan.aggregation.max_supporting, trace);
    let (mut contradicting, contradicts_trim_trace) = filter_and_trim(
        contradicting,
        floor,
        plan.aggregation.max_contradicting,
        trace,
    );

    // Evidence-only confidence — computed on the pre-nudge scores that
    // `filter_and_trim` just floored/capped against. Used only below
    // to decide the "which kind wins" tag; the analogical-fit pass
    // that follows can only re-rank these same survivors, never
    // resurrect anything the floor already cut.
    let confidence_evidence_only =
        aggregate_confidence(&plan.observation, &supporting, &contradicting);

    // VSA analogical-inference nudge (bounded re-rank only — see
    // `executor::analogical`). One fresh, deterministically seeded
    // `Codebook` per call, dropped at the end of this function; never
    // a shared/global mutable singleton.
    let analogical_store = ctx.tenant_store()?;
    let analogical_keys = analogical_store.entity_keys().ok();
    let analogical_rtxn = analogical_store.read_txn().ok();
    let observation_triple: Option<EvidenceTriple> = analogical_rtxn
        .as_ref()
        .zip(analogical_keys)
        .and_then(|(rtxn, keys)| match &plan.observation {
            ObservationInput::ByMemoryId(raw) => resolve_statement_triple(
                rtxn,
                keys,
                scope,
                MemoryId::from(*raw),
                &plan.session_scope,
            ),
            // No natural memory id to bridge to a statement for a
            // ByText observation; analogical fit stays neutral for
            // every item in this call (handled by `analogical_fit`'s
            // None-either-side fallback).
            ObservationInput::ByText(_) => None,
        });
    if let (Some(rtxn), Some(keys)) = (&analogical_rtxn, analogical_keys) {
        let mut codebook = Codebook::new(analogical::ANALOGICAL_CODEBOOK_SEED);
        apply_analogical_fit(
            &mut supporting,
            rtxn,
            keys,
            scope,
            &plan.session_scope,
            observation_triple.as_ref(),
            &mut codebook,
            &mut scoring_trace,
            trace,
        );
        apply_analogical_fit(
            &mut contradicting,
            rtxn,
            keys,
            scope,
            &plan.session_scope,
            observation_triple.as_ref(),
            &mut codebook,
            &mut scoring_trace,
            trace,
        );
    }

    // Sort by (possibly nudged) score descending for a deterministic
    // result order.
    supporting.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    contradicting.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // 5. Aggregate.
    let confidence = aggregate_confidence(&plan.observation, &supporting, &contradicting);

    // Which kind wins: tag the step `AnalogicalInference` only when the
    // nudge moved the aggregate confidence materially away from its
    // evidence-only baseline; otherwise it's the plain evidence-
    // accumulation walk (today's only other reachable value —
    // `CausalExplanation` is reserved for a future executor path).
    let inference_kind = if (confidence - confidence_evidence_only).abs() > ANALOGICAL_TAG_THRESHOLD
    {
        InferenceKind::AnalogicalInference
    } else {
        InferenceKind::EvidenceAccumulation
    };

    // Status: if the wall-clock or inference budget was exceeded mid-walk
    // it's already encoded in `walk_outward`'s early-return. We use a
    // conservative default of Complete here; future precision is fine.
    let status = ReasonStatus::Complete;

    let reason_trace = trace.then_some(ReasonTrace {
        base: base_trace,
        supports_walk: supports_walk_trace,
        contradicts_walk: contradicts_walk_trace,
        supports_trim: supports_trim_trace,
        contradicts_trim: contradicts_trim_trace,
        scoring: scoring_trace,
        centroid: centroid_trace,
    });

    // Claims drawn outward from the typed graph around the evidence. The
    // aggregate step above spends one of `max_inferences`.
    let derived = if started.elapsed().as_millis() as u64 > wall_ms {
        Vec::new()
    } else {
        derive_inferences(
            ctx,
            scope,
            &plan.session_scope,
            &observation_profile,
            &supporting,
            &contradicting,
            now,
            max_inferences.saturating_sub(1),
        )?
    };

    Ok(ReasonResult {
        base_memories,
        supporting,
        contradicting,
        confidence,
        status,
        trace: reason_trace,
        inference_kind,
        claim: observation_claim(&plan.observation),
        derived,
    })
}

/// `balance = (sum_s - sum_c) / (sum_s + sum_c)` (`0` when both are
/// empty). A `ByText` verdict is only as certain as its strongest
/// evidence — an uncontested 0.7-cosine neighbour is not proof — so the
/// balance is scaled by the best item score. `ByMemoryId` keeps the
/// plain balance (the observation memory is itself a stored record at
/// score 1.0).
///
/// Base hits the stance pass could not adjudicate reach neither list, so
/// they move the balance in neither direction; a `ByText` observation
/// with no readable state therefore scores `0.0` — undetermined — however
/// close its ANN neighbourhood is.
fn aggregate_confidence(
    observation: &ObservationInput,
    supporting: &[EvidenceItem],
    contradicting: &[EvidenceItem],
) -> f32 {
    let sum_s: f32 = supporting.iter().map(|e| e.score).sum();
    let sum_c: f32 = contradicting.iter().map(|e| e.score).sum();
    if sum_s + sum_c <= 0.0 {
        return 0.0;
    }
    let balance = (sum_s - sum_c) / (sum_s + sum_c);
    match observation {
        ObservationInput::ByText(_) => {
            let strength = supporting
                .iter()
                .chain(contradicting.iter())
                .map(|e| e.score)
                .fold(0.0_f32, f32::max)
                .clamp(0.0, 1.0);
            balance * strength
        }
        ObservationInput::ByMemoryId(_) => balance,
    }
}

/// The claim the aggregate step evaluates: the observation text for
/// `ByText`, `None` for `ByMemoryId`.
fn observation_claim(observation: &ObservationInput) -> Option<String> {
    match observation {
        ObservationInput::ByText(t) => Some(t.clone()),
        ObservationInput::ByMemoryId(_) => None,
    }
}

/// Stance profile of the observation: its own text for `ByText`, the
/// stored memory text for `ByMemoryId`.
///
/// A memory with no text gives an empty profile. A memory whose text exists
/// and **cannot be opened** refuses the REASON: reasoning on an empty profile
/// would answer about an observation the engine could not read, and an erased
/// subject's memory would silently become an observation with no content.
fn observation_profile(
    observation: &ObservationInput,
    ctx: &ExecutorContext,
) -> Result<stance::Profile, ExecError> {
    match observation {
        ObservationInput::ByText(t) => Ok(stance::Profile::of(t)),
        ObservationInput::ByMemoryId(raw) => {
            let store = ctx.tenant_store()?;
            let rtxn = store
                .read_txn()
                .map_err(|e| ExecError::MetadataReadFailed(e.to_string()))?;
            let texts =
                brain_metadata::TextReader::open(&rtxn, store.subject_keys(), ctx.caller_scope())
                    .map_err(|e| ExecError::MetadataReadFailed(e.to_string()))?;
            let text = stance::memory_text(&texts, MemoryId::from(*raw))
                .map_err(|e| ExecError::MetadataReadFailed(e.to_string()))?
                .unwrap_or_default();
            Ok(stance::Profile::of(&text))
        }
    }
}

/// Push one distance-0 evidence item (score = `sim × damp`) plus its
/// score breakdown. `damp` is the stance pass's recency / supersession
/// multiplier, recorded as the breakdown's `weight_product` (no edges are
/// traversed at distance 0, so that slot is otherwise always `1.0`).
fn push_direct(
    out: &mut Vec<EvidenceItem>,
    scoring_trace: &mut Vec<ReasonTraceScoreBreakdown>,
    id: MemoryId,
    sim: f32,
    damp: f32,
    trace: bool,
) {
    let score = sim * damp;
    out.push(EvidenceItem {
        memory_id: id,
        score,
        edge_path: Vec::new(),
        edge_weights: Vec::new(),
        distance: 0,
    });
    if trace {
        scoring_trace.push(ReasonTraceScoreBreakdown {
            memory_id: id,
            base_similarity: sim,
            decay: 1.0,
            weight_product: damp,
            alignment: 1.0,
            analogical_fit: 1.0,
            final_score: score,
        });
    }
}

/// Draw up to `max_claims` claims outward from the statements of the
/// final supporting + contradicting evidence (see `stance::derive_claims`).
///
/// A store or transaction this call cannot obtain yields no derived claims,
/// as before. A seed memory whose text exists and **cannot be opened**
/// refuses: a dropped seed would quietly shrink the claim set over exactly
/// the memories a destroyed key covers.
#[allow(clippy::too_many_arguments)]
fn derive_inferences(
    ctx: &ExecutorContext,
    scope: RowScope,
    sessions: &SessionScope,
    observation: &stance::Profile,
    supporting: &[EvidenceItem],
    contradicting: &[EvidenceItem],
    now: u64,
    max_claims: usize,
) -> Result<Vec<DerivedInference>, ExecError> {
    if max_claims == 0 {
        return Ok(Vec::new());
    }
    let Ok(store) = ctx.tenant_store() else {
        return Ok(Vec::new());
    };
    let Ok(rtxn) = store.read_txn() else {
        return Ok(Vec::new());
    };
    let Ok(entity_keys) = store.entity_keys() else {
        return Ok(Vec::new());
    };
    let texts = brain_metadata::TextReader::open(&rtxn, store.subject_keys(), scope)
        .map_err(|e| ExecError::MetadataReadFailed(e.to_string()))?;
    let mut seeds: Vec<MemoryId> = Vec::new();
    let mut stanced: Vec<stance::StancedItem> = Vec::new();
    for item in supporting.iter().chain(contradicting.iter()) {
        if seeds.contains(&item.memory_id) || !memory_allowed(&rtxn, ctx, item.memory_id, sessions)?
        {
            continue;
        }
        seeds.push(item.memory_id);
        let opened = stance::memory_text(&texts, item.memory_id)
            .map_err(|e| ExecError::MetadataReadFailed(e.to_string()))?;
        let (Some(text), Some(time)) = (opened, stance::memory_time(&rtxn, scope, item.memory_id))
        else {
            continue;
        };
        let profile = stance::Profile::of(&text);
        stanced.push(stance::StancedItem {
            memory_id: item.memory_id,
            score: item.score,
            stance: stance::Stance::Undetermined,
            time,
            polarity: profile.polarity,
            tokens: profile.tokens,
        });
    }
    let sources = stance::ClaimSources {
        observation,
        seed_memories: &seeds,
        stanced: &stanced,
        now,
        max_claims,
    };
    let to_items = |v: Vec<(MemoryId, f32)>| -> Vec<EvidenceItem> {
        v.into_iter()
            .map(|(memory_id, score)| EvidenceItem {
                memory_id,
                score,
                edge_path: Vec::new(),
                edge_weights: Vec::new(),
                distance: 0,
            })
            .collect()
    };
    let rows = scoped_evidence::Rows::new(&rtxn, ctx, sessions);
    let out: Vec<DerivedInference> =
        scoped_evidence::derive_claims(&rows, &rtxn, entity_keys, scope, &sources)
            .into_iter()
            .map(|c| DerivedInference {
                claim: c.claim,
                supporting: to_items(c.supporting),
                contradicting: to_items(c.contradicting),
                confidence: c.confidence,
                inference_kind: InferenceKind::EvidenceAccumulation,
            })
            .collect();
    Ok(out)
}

fn now_unix_nanos() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Base resolution.
// ---------------------------------------------------------------------------

/// `(base_scores, base_memory_ids, base_trace)` — the base-similarity
/// map, the same ids in ANN-rank order, and the full-detail candidate
/// trace (empty unless `resolve_base` was called with `trace = true`).
type ResolveBaseResult =
    Result<(HashMap<MemoryId, f32>, Vec<MemoryId>, ReasonTraceBase), ExecError>;

fn resolve_base(plan: &ReasonPlan, ctx: &ExecutorContext, trace: bool) -> ResolveBaseResult {
    let store = ctx.tenant_store()?;
    let rtxn = store
        .read_txn()
        .map_err(|e| ExecError::MetadataReadFailed(e.to_string()))?;
    match &plan.observation {
        ObservationInput::ByMemoryId(raw) => {
            let id = MemoryId::from(*raw);
            // A tombstoned seed returns an empty base. The downstream
            // BFS short-circuits to an empty result set, matching
            // `search_active`'s silent-filter for ByText seeds.
            if ctx.index.is_tombstoned(id) {
                return Ok((HashMap::new(), Vec::new(), ReasonTraceBase::default()));
            }
            // Tenant wall: a foreign-tenant seed id would let REASON aggregate
            // over another tenant's subgraph. Out-of-scope (or missing) → empty
            // base, indistinguishable from tombstoned (leaks nothing).
            if !memory_allowed(&rtxn, ctx, id, &plan.session_scope)? {
                return Ok((HashMap::new(), Vec::new(), ReasonTraceBase::default()));
            }
            let mut map = HashMap::with_capacity(1);
            map.insert(id, 1.0_f32);
            let base_trace = if trace {
                let texts = fetch_trace_texts(&[id], ctx)?;
                ReasonTraceBase {
                    candidates: vec![ReasonTraceCandidate {
                        memory_id: id,
                        text: texts.get(&id).cloned(),
                        score: 1.0,
                    }],
                    undetermined: Vec::new(),
                    unrelated: Vec::new(),
                }
            } else {
                ReasonTraceBase::default()
            };
            Ok((map, vec![id], base_trace))
        }
        ObservationInput::ByText(text) => {
            // Caller-supplied observation text — query side of BGE
            // asymmetric retrieval.
            let vector = block_on(ctx.embedder.embed_query(text))?;
            let k = plan
                .aggregation
                .max_supporting
                .saturating_add(plan.aggregation.max_contradicting)
                .max(1);
            let mut hits = Vec::new();
            for hit in ctx.index.search_active(&vector, k, Some(BASE_RECALL_EF)) {
                if memory_allowed(&rtxn, ctx, hit.0, &plan.session_scope)? {
                    hits.push(hit);
                }
            }
            let base_trace = if trace {
                let ids: Vec<MemoryId> = hits.iter().map(|(id, _)| *id).collect();
                let texts = fetch_trace_texts(&ids, ctx)?;
                ReasonTraceBase {
                    candidates: hits
                        .iter()
                        .map(|(id, score)| ReasonTraceCandidate {
                            memory_id: *id,
                            text: texts.get(id).cloned(),
                            score: *score,
                        })
                        .collect(),
                    undetermined: Vec::new(),
                    unrelated: Vec::new(),
                }
            } else {
                ReasonTraceBase::default()
            };
            let order: Vec<MemoryId> = hits.iter().map(|(id, _)| *id).collect();
            let map: HashMap<MemoryId, f32> = hits.into_iter().collect();
            Ok((map, order, base_trace))
        }
    }
}

/// Batched text lookup for the full-detail base-candidate trace. Only called
/// when `trace = true`.
///
/// A memory with no text row is absent from the map; a text that exists and
/// **cannot be opened** is a refusal. The two were one answer while text was
/// plaintext, and conflating them now would let a trace report "no text" for a
/// memory whose subject key was destroyed — a sealed class reading as an empty
/// one, which is how a seal comes to cover less than it claims.
fn fetch_trace_texts(
    ids: &[MemoryId],
    ctx: &ExecutorContext,
) -> Result<HashMap<MemoryId, String>, ExecError> {
    let mut out = HashMap::with_capacity(ids.len());
    let store = ctx.tenant_store()?;
    let rtxn = store
        .read_txn()
        .map_err(|e| ExecError::MetadataReadFailed(e.to_string()))?;
    let texts = TextReader::open(&rtxn, store.subject_keys(), ctx.caller_scope())
        .map_err(|e| ExecError::MetadataReadFailed(e.to_string()))?;
    for id in ids {
        if let Some(s) = texts
            .get_string(*id)
            .map_err(|e| ExecError::MetadataReadFailed(e.to_string()))?
        {
            if !s.is_empty() {
                out.insert(*id, s);
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Outward BFS along a fixed edge-kind set.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct Crumb {
    parent: Option<MemoryId>,
    edge: Option<EdgeKind>,
    edge_weight: f32,
    depth: usize,
    base_similarity: f32,
}

#[allow(clippy::too_many_arguments)]
fn walk_outward(
    base: &HashMap<MemoryId, f32>,
    edge_kinds: &HashSet<EdgeKind>,
    max_depth: usize,
    max_inferences: usize,
    ctx: &ExecutorContext,
    started: Instant,
    wall_ms: u64,
    base_centroid: Option<&[f32; VECTOR_DIM]>,
    sessions: &SessionScope,
    trace: bool,
) -> Result<
    (
        Vec<EvidenceItem>,
        ReasonTraceWalk,
        Vec<ReasonTraceScoreBreakdown>,
    ),
    ExecError,
> {
    let mut walk_trace = ReasonTraceWalk::default();
    let mut scoring_trace: Vec<ReasonTraceScoreBreakdown> = Vec::new();

    if edge_kinds.is_empty() || max_depth == 0 {
        return Ok((Vec::new(), walk_trace, scoring_trace));
    }

    let rtxn = ctx
        .tenant_store()?
        .read_txn()
        .map_err(|e| ExecError::MetadataReadFailed(e.to_string()))?;
    let mut visited: HashMap<MemoryId, Crumb> = HashMap::new();
    let mut queue: VecDeque<MemoryId> = VecDeque::new();

    for (&id, &sim) in base {
        visited.insert(
            id,
            Crumb {
                parent: None,
                edge: None,
                edge_weight: 1.0,
                depth: 0,
                base_similarity: sim,
            },
        );
        queue.push_back(id);
    }

    let mut evidence: Vec<EvidenceItem> = Vec::new();

    'outer: while let Some(node) = queue.pop_front() {
        if started.elapsed().as_millis() as u64 > wall_ms {
            break;
        }
        if evidence.len() >= max_inferences {
            break;
        }
        let crumb = visited[&node];
        if crumb.depth >= max_depth {
            continue;
        }
        let candidate_depth = crumb.depth + 1;

        let raw_edges = list_memory_edges_from(&rtxn, node, None, 0)
            .map_err(|e| ExecError::MetadataReadFailed(e.to_string()))?;

        let mut neighbours: Vec<(EdgeKind, MemoryId, f32)> =
            Vec::with_capacity(raw_edges.rows.len());
        for (k, t, data) in raw_edges.rows {
            if trace {
                walk_trace.considered.push(ReasonTraceEdgeCandidate {
                    memory_id: t,
                    edge_kind: k,
                    depth: candidate_depth,
                    from_memory_id: node,
                    raw_score: data.weight,
                });
            }
            if edge_kinds.contains(&k) {
                neighbours.push((k, t, data.weight));
            } else if trace {
                walk_trace
                    .dropped_by_edge_kind
                    .push(ReasonTraceEdgeCandidate {
                        memory_id: t,
                        edge_kind: k,
                        depth: candidate_depth,
                        from_memory_id: node,
                        raw_score: data.weight,
                    });
            }
        }

        // Drop committed tombstoned memories from REASON traversals.
        // In-flight tombstones are applied after pending links are added.
        if trace {
            let mut kept = Vec::with_capacity(neighbours.len());
            for (k, t, w) in neighbours {
                if ctx.index.is_tombstoned(t) {
                    walk_trace
                        .dropped_by_tombstone
                        .push(ReasonTraceEdgeCandidate {
                            memory_id: t,
                            edge_kind: k,
                            depth: candidate_depth,
                            from_memory_id: node,
                            raw_score: w,
                        });
                } else {
                    kept.push((k, t, w));
                }
            }
            neighbours = kept;
        } else {
            neighbours.retain(|(_, t, _)| !ctx.index.is_tombstoned(*t));
        }

        if let Some(snap) = &ctx.txn {
            for (src, kind, tgt, w) in &snap.pending_links {
                if *src == node && edge_kinds.contains(kind) {
                    neighbours.push((*kind, *tgt, *w));
                }
            }
            neighbours.retain(|(k, t, _)| !snap.pending_unlinks.contains(&(node, *k, *t)));
            neighbours.retain(|(_, t, _)| !snap.tombstoned.contains(t));
        }

        for (kind, next, weight) in neighbours {
            if !memory_allowed(&rtxn, ctx, next, sessions)? {
                continue;
            }
            if visited.contains_key(&next) {
                if trace {
                    walk_trace
                        .dropped_by_visited
                        .push(ReasonTraceEdgeCandidate {
                            memory_id: next,
                            edge_kind: kind,
                            depth: candidate_depth,
                            from_memory_id: node,
                            raw_score: weight,
                        });
                }
                continue;
            }
            let new_depth = crumb.depth + 1;
            visited.insert(
                next,
                Crumb {
                    parent: Some(node),
                    edge: Some(kind),
                    edge_weight: weight,
                    depth: new_depth,
                    base_similarity: crumb.base_similarity,
                },
            );
            queue.push_back(next);

            // Build the EvidenceItem now (parent chain is complete
            // through `visited`).
            let (edge_path, edge_weights) = reconstruct_path(next, &visited);
            #[allow(clippy::cast_precision_loss)]
            let decay = 1.0_f32 / (1.0 + new_depth as f32);
            // evidence_strength =
            // base_similarity × ∏ edge.weight × decay(distance)
            // × topic_alignment_factor.
            // We take abs() on weights so Contradicts paths with
            // negative weights still produce well-defined positive
            // scores; the sign is captured by classification (supports
            // vs contradicts) at a higher level. The topic alignment
            // damps evidence whose memory text drifts away from the
            // base set — its range is [0, 1] so an aligned candidate
            // sees no boost, only a mis-aligned one gets quieted.
            let weight_product: f32 = edge_weights
                .iter()
                .map(|w| w.abs())
                .product::<f32>()
                .max(0.0);
            let alignment = topic_alignment_factor(next, base_centroid, &rtxn, ctx)?;
            let score = crumb.base_similarity * decay * weight_product * alignment;
            if trace {
                scoring_trace.push(ReasonTraceScoreBreakdown {
                    memory_id: next,
                    base_similarity: crumb.base_similarity,
                    decay,
                    weight_product,
                    alignment,
                    analogical_fit: 1.0,
                    final_score: score,
                });
            }
            evidence.push(EvidenceItem {
                memory_id: next,
                score,
                edge_path,
                edge_weights,
                distance: new_depth,
            });

            if evidence.len() >= max_inferences {
                break 'outer;
            }
        }
    }

    Ok((evidence, walk_trace, scoring_trace))
}

fn reconstruct_path(
    end: MemoryId,
    visited: &HashMap<MemoryId, Crumb>,
) -> (Vec<EdgeKind>, Vec<f32>) {
    let mut path: Vec<EdgeKind> = Vec::new();
    let mut weights: Vec<f32> = Vec::new();
    let mut cur = end;
    while let Some(c) = visited.get(&cur) {
        match (c.edge, c.parent) {
            (Some(e), Some(p)) => {
                path.push(e);
                weights.push(c.edge_weight);
                cur = p;
            }
            _ => break,
        }
    }
    path.reverse();
    weights.reverse();
    (path, weights)
}

/// Drop items below `floor`, sort by score descending, then truncate to
/// `max`. `trace` gates the two `ReasonTraceTrim` drop lists: `false`
/// keeps this a plain filter/sort/truncate with no extra collection.
fn filter_and_trim(
    items: Vec<EvidenceItem>,
    floor: f32,
    max: usize,
    trace: bool,
) -> (Vec<EvidenceItem>, ReasonTraceTrim) {
    let mut trim = ReasonTraceTrim::default();
    let mut filtered: Vec<EvidenceItem> = Vec::with_capacity(items.len());
    for item in items {
        if item.score >= floor {
            filtered.push(item);
        } else if trace {
            trim.dropped_by_confidence
                .push((item.memory_id, item.score));
        }
    }
    filtered.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if filtered.len() > max {
        if trace {
            trim.dropped_by_trim_cap = filtered[max..]
                .iter()
                .map(|e| (e.memory_id, e.score))
                .collect();
        }
        filtered.truncate(max);
    }
    (filtered, trim)
}

// ---------------------------------------------------------------------------
// VSA analogical-inference nudge. Runs strictly after `filter_and_trim`
// (see the call site in `execute_reason`) so it can only re-rank
// survivors — a confidence-floor drop can never be un-dropped by a
// favourable analogical fit. See `executor::analogical` for the triple
// resolution and the bounded-multiplier math.
// ---------------------------------------------------------------------------

/// Multiply each item's `score` by its analogical-fit factor against
/// `observation_triple`, in place. `scoring_trace` is best-effort
/// updated to match (keyed by `memory_id`, same assumption the rest of
/// `ReasonTrace::scoring` already makes) so the nudge is inspectable
/// in trace mode; a lookup miss there (item wasn't captured in the
/// trace, e.g. `trace = false`) is silently skipped.
#[allow(clippy::too_many_arguments)]
fn apply_analogical_fit(
    items: &mut [EvidenceItem],
    rtxn: &redb::ReadTransaction,
    keys: &dyn brain_metadata::EntityKeys,
    scope: RowScope,
    sessions: &SessionScope,
    observation_triple: Option<&EvidenceTriple>,
    codebook: &mut Codebook,
    scoring_trace: &mut [ReasonTraceScoreBreakdown],
    trace: bool,
) {
    for item in items.iter_mut() {
        let candidate_triple =
            resolve_statement_triple(rtxn, keys, scope, item.memory_id, sessions);
        let fit =
            analogical::analogical_fit(observation_triple, candidate_triple.as_ref(), codebook);
        item.score *= fit;
        if trace {
            if let Some(entry) = scoring_trace
                .iter_mut()
                .find(|e| e.memory_id == item.memory_id)
            {
                entry.analogical_fit = fit;
                entry.final_score = entry.base_similarity
                    * entry.decay
                    * entry.weight_product
                    * entry.alignment
                    * fit;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Topic-alignment heuristic. Bundles the base memories' embeddings
// into a single direction (sum + L2 normalize, the HRR bundling
// algebra applied in the 1024-dim embedding space) and damps evidence
// whose own embedding drifts away from that direction. Multiplicative
// factor in [0, 1] — aligned candidates score at the unmodified
// baseline; orthogonal/opposite candidates get quieted.
// ---------------------------------------------------------------------------

/// Build the consensus direction across a base set by re-embedding
/// each member's stored text. Returns `None` when:
///
/// - the set is a singleton (centroid would equal the only input —
///   the damper degenerates to a self-cosine and provides no signal),
/// - the observation is `ByText` (we already represent the user's
///   intent through `base_similarity`; layering it twice would
///   double-count rather than add a new axis),
/// - any required text row is missing,
/// - or the embedder errors / the sum is zero-norm.
fn build_base_centroid(
    observation: &ObservationInput,
    base: &HashMap<MemoryId, f32>,
    ctx: &ExecutorContext,
    trace: bool,
) -> (Option<[f32; VECTOR_DIM]>, ReasonTraceCentroid) {
    let mut out = ReasonTraceCentroid::default();
    // Small helper so every early-return path stamps the trace's
    // `skipped_reason` (only when `trace` is set — the `&str` itself is
    // free, `.to_string()` is the only allocation and it's gated).
    macro_rules! skip {
        ($reason:expr) => {{
            if trace {
                out.skipped_reason = Some($reason.to_string());
            }
            return (None, out);
        }};
    }

    if base.len() < 2 {
        skip!("singleton_base");
    }
    if matches!(observation, ObservationInput::ByText(_)) {
        skip!("by_text_observation");
    }

    let store = match ctx.tenant_store() {
        Ok(store) => store,
        Err(e) => {
            tracing::debug!(error = %e, "REASON base-centroid: namespace store unavailable; skipping");
            skip!(format!("namespace_store_unavailable: {e}"));
        }
    };
    let rtxn = match store.read_txn() {
        Ok(t) => t,
        Err(e) => {
            tracing::debug!(error = %e, "REASON base-centroid: read txn failed; skipping");
            skip!(format!("read_txn_failed: {e}"));
        }
    };
    let texts = match TextReader::open(&rtxn, store.subject_keys(), ctx.caller_scope()) {
        Ok(t) => t,
        Err(e) => {
            tracing::debug!(error = %e, "REASON base-centroid: texts table open failed; skipping");
            skip!(format!("table_open_failed: {e}"));
        }
    };

    let mut vectors: Vec<[f32; VECTOR_DIM]> = Vec::with_capacity(base.len());
    for id in base.keys() {
        // A text that exists and does not open is a named skip, never a
        // silent `continue`: a destroyed subject key must not read as a
        // memory that happened to carry no text.
        let opened = match texts.get_string(*id) {
            Ok(r) => r,
            Err(e) => {
                tracing::debug!(?id, error = %e, "REASON base-centroid: text unreadable; skipping");
                skip!(format!("text_unreadable: {e}"));
            }
        };
        let text = match opened {
            Some(ref s) if !s.is_empty() => s.as_str(),
            _ => continue,
        };
        match block_on(ctx.embedder.embed(text)) {
            Ok(v) => vectors.push(v),
            Err(e) => {
                tracing::debug!(?id, error = %e, "REASON base-centroid: embed failed; skipping member");
            }
        }
    }
    if vectors.len() < 2 {
        skip!("missing_text_rows");
    }
    let refs: Vec<&[f32; VECTOR_DIM]> = vectors.iter().collect();
    match semantic_centroid::<VECTOR_DIM>(&refs) {
        Ok(c) => {
            out.computed = true;
            (Some(c), out)
        }
        Err(e) => {
            tracing::debug!(error = ?e, "REASON base-centroid: bundle failed; skipping");
            skip!(format!("bundle_failed: {e:?}"));
        }
    }
}

/// Multiplicative factor in `[0, 1]` that quiets evidence whose
/// memory text drifts away from the base set's consensus direction.
/// Returns `1.0` (no damp) when no centroid is provided, when the
/// memory has no text row, or when the embedder declines — keeping the
/// existing scoring intact whenever VSA can't add signal.
///
/// A text that exists and **cannot be opened** is a refusal, not a neutral
/// factor: scoring an erased subject's memory as topically average is a
/// silent answer about data no key reaches.
///
/// The cosine is remapped from `[-1, 1]` to `[0, 1]` so an opposing
/// vector zeros the contribution rather than flipping its sign.
///
/// Takes the BFS-scoped read txn rather than acquiring a fresh one —
/// `walk_outward` already holds the metadata mutex for the lifetime
/// of the traversal and `parking_lot::Mutex` is non-reentrant.
fn topic_alignment_factor(
    memory_id: MemoryId,
    base_centroid: Option<&[f32; VECTOR_DIM]>,
    rtxn: &redb::ReadTransaction,
    ctx: &ExecutorContext,
) -> Result<f32, ExecError> {
    let Some(centroid) = base_centroid else {
        return Ok(1.0);
    };
    let store = ctx.tenant_store()?;
    let texts = TextReader::open(rtxn, store.subject_keys(), ctx.caller_scope())
        .map_err(|e| ExecError::MetadataReadFailed(e.to_string()))?;
    let opened = texts
        .get_string(memory_id)
        .map_err(|e| ExecError::MetadataReadFailed(e.to_string()))?;
    let text = match opened {
        Some(ref s) if !s.is_empty() => s.as_str(),
        _ => return Ok(1.0),
    };
    let Ok(vector) = block_on(ctx.embedder.embed(text)) else {
        return Ok(1.0);
    };
    let cos = cosine_to_centroid(&vector, centroid);
    Ok((1.0 + cos) / 2.0)
}

// ---------------------------------------------------------------------------
// Tests live in `crates/brain-planner/tests/reason_executor.rs`.
// ---------------------------------------------------------------------------

/// Statements are scoped by their own stored session, independently of the
/// sessions of the memories cited as evidence. Session zero is ordinary membership.
fn statement_allowed(
    rtxn: &redb::ReadTransaction,
    scope: RowScope,
    id: StatementId,
    sessions: &SessionScope,
) -> bool {
    let Ok(table) = rtxn.open_table(STATEMENTS_TABLE) else {
        return false;
    };
    let Ok(Some(row)) = table.get(id.to_bytes()) else {
        return false;
    };
    let row = row.value();
    row.namespace_id == scope.namespace_id
        && row.space_id_bytes == scope.space_id_bytes
        && sessions.contains(row.session_id.into())
}

fn resolve_statement_triple(
    rtxn: &redb::ReadTransaction,
    keys: &dyn brain_metadata::EntityKeys,
    scope: RowScope,
    memory_id: MemoryId,
    sessions: &SessionScope,
) -> Option<EvidenceTriple> {
    let evidence_table = rtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE).ok()?;
    let mid = memory_id.to_be_bytes();
    let lo = (scope.namespace_id, scope.space_id_bytes, mid, [0u8; 16]);
    let hi = (scope.namespace_id, scope.space_id_bytes, mid, [0xFFu8; 16]);
    let Ok(range) = evidence_table.range(lo..=hi) else {
        return None;
    };

    let mut best: Option<Statement> = None;
    for entry in range {
        let Ok((k, _v)) = entry else { continue };
        let (_ns, _space, _mem, sid_bytes) = k.value();
        let sid = StatementId::from_bytes(sid_bytes);
        let Ok(Some(stmt)) = statement_get(rtxn, sid) else {
            continue;
        };
        if stmt.tombstoned || !statement_allowed(rtxn, scope, stmt.id, sessions) {
            continue;
        }
        match &best {
            Some(b) if b.confidence >= stmt.confidence => {}
            _ => best = Some(stmt),
        }
    }
    let stmt = best?;
    let subject = render_scoped_subject(rtxn, keys, &stmt.subject, sessions)?;
    let predicate = predicate_get(rtxn, stmt.predicate)
        .ok()
        .flatten()?
        .canonical();
    let object = render_scoped_object(rtxn, keys, &stmt.object, sessions)?;
    Some(EvidenceTriple {
        subject,
        predicate,
        object,
    })
}

/// Session-scoped statement and memory reads for stance and derived claims.
mod scoped_evidence {
    use super::*;
    use brain_core::{StatementObject, SubjectRef};
    use brain_metadata::statement::{
        read_evidence_ids, statement_list, statements_contesting, StatementListFilter,
    };
    use brain_metadata::tables::memory::MEMORIES_TABLE;
    use brain_metadata::MemoryPayloadError;
    use stance::{
        classify, memory_text, salient_tokens, ClaimSources, Polarity, Profile, Stance, StancePass,
        StancedItem, OLDER_CONTRADICTION_FACTOR, STALE_FACTOR,
    };

    const OUTWARD_STATEMENTS_PER_SUBJECT: usize = 64;
    const OUTWARD_MAX_SUBJECTS: usize = 16;

    pub struct Rows<'a> {
        rtxn: &'a redb::ReadTransaction,
        ctx: &'a ExecutorContext,
        sessions: &'a SessionScope,
    }

    impl<'a> Rows<'a> {
        pub fn new(
            rtxn: &'a redb::ReadTransaction,
            ctx: &'a ExecutorContext,
            sessions: &'a SessionScope,
        ) -> Self {
            Self {
                rtxn,
                ctx,
                sessions,
            }
        }

        fn memory(&self, id: MemoryId) -> bool {
            memory_allowed(self.rtxn, self.ctx, id, self.sessions).unwrap_or(false)
        }

        fn statement(&self, scope: RowScope, id: StatementId) -> bool {
            statement_allowed(self.rtxn, scope, id, self.sessions)
        }
    }

    fn memory_time(
        rows: &Rows<'_>,
        rtxn: &redb::ReadTransaction,
        scope: RowScope,
        id: MemoryId,
    ) -> Option<u64> {
        if !rows.memory(id) {
            return None;
        }
        let table = rtxn.open_table(MEMORIES_TABLE).ok()?;
        let guard = table.get(id.to_be_bytes()).ok()??;
        let row = guard.value();
        if row.namespace_id != scope.namespace_id || row.space_id_bytes != scope.space_id_bytes {
            return None;
        }
        Some(
            row.occurred_at_unix_nanos
                .filter(|t| *t > 0)
                .unwrap_or(row.created_at_unix_nanos),
        )
    }

    fn statements_for_memory(
        rows: &Rows<'_>,
        rtxn: &redb::ReadTransaction,
        scope: RowScope,
        memory: MemoryId,
    ) -> Vec<Statement> {
        let Ok(table) = rtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE) else {
            return Vec::new();
        };
        let mid = memory.to_be_bytes();
        let lo = (scope.namespace_id, scope.space_id_bytes, mid, [0u8; 16]);
        let hi = (scope.namespace_id, scope.space_id_bytes, mid, [0xFFu8; 16]);
        let Ok(range) = table.range(lo..=hi) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for entry in range {
            let Ok((k, _)) = entry else { continue };
            let (_, _, _, sid) = k.value();
            if let Ok(Some(stmt)) = statement_get(rtxn, StatementId::from_bytes(sid)) {
                if !stmt.tombstoned && rows.statement(scope, stmt.id) {
                    out.push(stmt);
                }
            }
        }
        out
    }

    fn evidence_memories(
        rows: &Rows<'_>,
        rtxn: &redb::ReadTransaction,
        scope: RowScope,
        stmt: &Statement,
    ) -> Vec<MemoryId> {
        read_evidence_ids(rtxn, scope, &stmt.evidence)
            .unwrap_or_default()
            .into_iter()
            .filter(|m| memory_time(rows, rtxn, scope, *m).is_some())
            .collect()
    }

    fn statement_is_closed(stmt: &Statement, now: u64) -> bool {
        stmt.superseded_by.is_some() || stmt.valid_to_unix_nanos.is_some_and(|t| t > 0 && t <= now)
    }

    fn conflicting_fact_memories(
        rows: &Rows<'_>,
        rtxn: &redb::ReadTransaction,
        scope: RowScope,
        stmt: &Statement,
    ) -> Vec<MemoryId> {
        let SubjectRef::Entity(subject) = stmt.subject else {
            return Vec::new();
        };
        let Ok(rivals) = statements_contesting(rtxn, scope, subject, stmt.predicate) else {
            return Vec::new();
        };
        rivals
            .iter()
            .filter(|r| rows.statement(scope, r.id) && r.id != stmt.id && r.object != stmt.object)
            .flat_map(|r| evidence_memories(rows, rtxn, scope, r))
            .collect()
    }

    pub fn stance_pass(
        rows: &Rows<'_>,
        rtxn: &redb::ReadTransaction,
        keys: Option<&dyn brain_metadata::SubjectDataKeys>,
        scope: RowScope,
        observation: &Profile,
        base: &[(MemoryId, f32)],
        now: u64,
    ) -> Result<StancePass, MemoryPayloadError> {
        let texts = TextReader::open(rtxn, keys, scope)?;
        let mut items: Vec<StancedItem> = Vec::with_capacity(base.len());
        for &(id, sim) in base {
            if !rows.memory(id) {
                continue;
            }
            let Some(text) = memory_text(&texts, id)? else {
                continue;
            };
            let Some(time) = memory_time(rows, rtxn, scope, id) else {
                continue;
            };
            let profile = Profile::of(&text);
            let stance = classify(observation, &text, sim);
            items.push(StancedItem {
                memory_id: id,
                score: sim.clamp(0.0, 1.0),
                stance,
                time,
                polarity: profile.polarity,
                tokens: profile.tokens,
            });
        }

        let mut extra_contra: Vec<StancedItem> = Vec::new();
        let known: HashSet<MemoryId> = items.iter().map(|i| i.memory_id).collect();
        for item in items.iter_mut().filter(|i| i.stance == Stance::Supports) {
            let mut stale = false;
            for stmt in statements_for_memory(rows, rtxn, scope, item.memory_id) {
                if statement_is_closed(&stmt, now) {
                    stale = true;
                }
                for rival in conflicting_fact_memories(rows, rtxn, scope, &stmt) {
                    let Some(t) = memory_time(rows, rtxn, scope, rival) else {
                        continue;
                    };
                    if t <= item.time {
                        continue;
                    }
                    stale = true;
                    if !known.contains(&rival) && !extra_contra.iter().any(|c| c.memory_id == rival)
                    {
                        let tokens = memory_text(&texts, rival)?
                            .map(|t| salient_tokens(&t))
                            .unwrap_or_default();
                        extra_contra.push(StancedItem {
                            memory_id: rival,
                            score: item.score * stmt.confidence.clamp(0.0, 1.0),
                            stance: Stance::Contradicts,
                            time: t,
                            polarity: Polarity::Neutral,
                            tokens,
                        });
                    }
                }
            }
            if stale {
                item.score *= STALE_FACTOR;
            }
        }

        let mut supporting: Vec<StancedItem> = Vec::new();
        let mut contradicting: Vec<StancedItem> = extra_contra;
        let mut undetermined: Vec<MemoryId> = Vec::new();
        let mut unrelated: Vec<MemoryId> = Vec::new();
        for item in items {
            match item.stance {
                Stance::Supports => supporting.push(item),
                Stance::Contradicts => contradicting.push(item),
                Stance::Undetermined => undetermined.push(item.memory_id),
                Stance::Unrelated => unrelated.push(item.memory_id),
            }
        }

        let newest_support = supporting.iter().map(|i| i.time).max();
        let newest_contra = contradicting.iter().map(|i| i.time).max();
        if let Some(nc) = newest_contra {
            for s in supporting.iter_mut().filter(|s| s.time < nc) {
                s.score *= STALE_FACTOR;
            }
        }
        if let Some(ns) = newest_support {
            for c in contradicting.iter_mut().filter(|c| c.time < ns) {
                c.score *= STALE_FACTOR;
            }
        }
        Ok(StancePass {
            supporting,
            contradicting,
            undetermined,
            unrelated,
        })
    }

    #[derive(Clone, Debug)]
    pub struct DerivedClaim {
        pub claim: String,
        pub supporting: Vec<(MemoryId, f32)>,
        pub contradicting: Vec<(MemoryId, f32)>,
        pub confidence: f32,
        relevance: usize,
    }

    fn predicate_words(rtxn: &redb::ReadTransaction, stmt: &Statement) -> Option<String> {
        let p = predicate_get(rtxn, stmt.predicate).ok().flatten()?;
        Some(p.name.replace(['_', '-'], " "))
    }

    fn render_claim(
        rtxn: &redb::ReadTransaction,
        keys: &dyn brain_metadata::EntityKeys,
        stmt: &Statement,
        sessions: &SessionScope,
    ) -> Option<String> {
        if matches!(
            stmt.object,
            StatementObject::Memory(_) | StatementObject::Statement(_)
        ) {
            return None;
        }
        let subject = render_scoped_subject(rtxn, keys, &stmt.subject, sessions)?;
        let predicate = predicate_words(rtxn, stmt)?;
        let object = render_scoped_object(rtxn, keys, &stmt.object, sessions)?;
        Some(format!("{subject} {predicate} {object}"))
    }

    pub fn derive_claims(
        rows: &Rows<'_>,
        rtxn: &redb::ReadTransaction,
        keys: &dyn brain_metadata::EntityKeys,
        scope: RowScope,
        src: &ClaimSources<'_>,
    ) -> Vec<DerivedClaim> {
        if src.max_claims == 0 || src.seed_memories.is_empty() {
            return Vec::new();
        }

        let mut statements: Vec<Statement> = Vec::new();
        let mut seen: HashSet<StatementId> = HashSet::new();
        let mut subjects: Vec<brain_core::EntityId> = Vec::new();
        for &m in src.seed_memories {
            for stmt in statements_for_memory(rows, rtxn, scope, m) {
                if let SubjectRef::Entity(e) = stmt.subject {
                    if !subjects.contains(&e) {
                        subjects.push(e);
                    }
                }
                if seen.insert(stmt.id) {
                    statements.push(stmt);
                }
            }
        }
        for subject in subjects.into_iter().take(OUTWARD_MAX_SUBJECTS) {
            let filter = StatementListFilter {
                subject: Some(subject),
                current_only: true,
                limit: OUTWARD_STATEMENTS_PER_SUBJECT,
                ..StatementListFilter::default()
            };
            for stmt in statement_list(rtxn, scope, &filter).unwrap_or_default() {
                if !stmt.tombstoned && rows.statement(scope, stmt.id) && seen.insert(stmt.id) {
                    statements.push(stmt);
                }
            }
        }

        let mut by_claim: HashMap<String, DerivedClaim> = HashMap::new();
        for stmt in &statements {
            let Some(claim) = render_claim(rtxn, keys, stmt, rows.sessions) else {
                continue;
            };
            let claim_profile = Profile::of(&claim);
            if !claim_profile.tokens.is_empty() && claim_profile.tokens == src.observation.tokens {
                continue;
            }
            let relevance = src
                .observation
                .tokens
                .intersection(&claim_profile.tokens)
                .count();
            if relevance == 0 {
                continue;
            }
            let evidence = evidence_memories(rows, rtxn, scope, stmt);
            if evidence.is_empty() {
                continue;
            }
            let newest_evidence = evidence
                .iter()
                .filter_map(|m| memory_time(rows, rtxn, scope, *m))
                .max()
                .unwrap_or(0);

            let mut contradicting: Vec<(MemoryId, f32)> = Vec::new();
            let mut newer_contra = false;
            let mut older_contra = false;
            for rival in conflicting_fact_memories(rows, rtxn, scope, stmt) {
                let t = memory_time(rows, rtxn, scope, rival).unwrap_or(0);
                if t > newest_evidence {
                    newer_contra = true;
                } else {
                    older_contra = true;
                }
                contradicting.push((rival, stmt.confidence));
            }
            if claim_profile.polarity != Polarity::Neutral {
                for item in src.stanced {
                    if evidence.contains(&item.memory_id)
                        || !matches!(
                            (claim_profile.polarity, item.polarity),
                            (Polarity::Negative, Polarity::Resolved)
                                | (Polarity::Resolved, Polarity::Negative)
                        )
                        || (claim_profile.tokens.is_empty()
                            || claim_profile.tokens.intersection(&item.tokens).count()
                                < claim_profile.tokens.len().min(2))
                    {
                        continue;
                    }
                    if item.time > newest_evidence {
                        newer_contra = true;
                    } else {
                        older_contra = true;
                    }
                    contradicting.push((item.memory_id, item.score));
                }
            }

            let mut confidence = stmt.confidence.clamp(0.0, 1.0);
            if statement_is_closed(stmt, src.now) || newer_contra {
                confidence *= STALE_FACTOR;
            } else if older_contra {
                confidence *= OLDER_CONTRADICTION_FACTOR;
            }

            let entry = by_claim
                .entry(claim.to_lowercase())
                .or_insert_with(|| DerivedClaim {
                    claim: claim.clone(),
                    supporting: Vec::new(),
                    contradicting: Vec::new(),
                    confidence,
                    relevance,
                });
            entry.confidence = entry.confidence.max(confidence);
            for m in evidence {
                if !entry.supporting.iter().any(|(id, _)| *id == m) {
                    entry.supporting.push((m, stmt.confidence));
                }
            }
            for (m, w) in contradicting {
                if !entry.contradicting.iter().any(|(id, _)| *id == m)
                    && !entry.supporting.iter().any(|(id, _)| *id == m)
                {
                    entry.contradicting.push((m, w));
                }
            }
        }

        let mut claims: Vec<DerivedClaim> = by_claim.into_values().collect();
        claims.sort_by(|a, b| {
            b.relevance
                .cmp(&a.relevance)
                .then(
                    b.confidence
                        .partial_cmp(&a.confidence)
                        .unwrap_or(std::cmp::Ordering::Equal),
                )
                .then_with(|| a.claim.cmp(&b.claim))
        });
        claims.truncate(src.max_claims);
        claims
    }
}

/// Entity identities are structure; their names come only from admitted,
/// live, readable mention evidence. An identity without such a mention is unnamed.
fn render_scoped_entity(
    rtxn: &redb::ReadTransaction,
    keys: &dyn brain_metadata::EntityKeys,
    id: brain_core::EntityId,
    sessions: &SessionScope,
) -> Option<String> {
    use brain_metadata::entity::ops::{
        entity_identity_get, entity_mentions, rendered_name_from, MentionResidency,
    };
    let identity = entity_identity_get(rtxn, id).ok()??;
    let mentions: Vec<_> = entity_mentions(rtxn, id)
        .ok()?
        .into_iter()
        .filter(|mention| sessions.contains(mention.session_id.into()))
        .collect();
    rendered_name_from(identity.scope(), keys, &mentions, MentionResidency::Live)
        .map(|name| name.canonical_name)
}

fn render_scoped_subject(
    rtxn: &redb::ReadTransaction,
    keys: &dyn brain_metadata::EntityKeys,
    subject: &brain_core::SubjectRef,
    sessions: &SessionScope,
) -> Option<String> {
    match subject {
        brain_core::SubjectRef::Entity(id) => render_scoped_entity(rtxn, keys, *id, sessions),
        brain_core::SubjectRef::Memory(_) | brain_core::SubjectRef::Pending(_) => None,
    }
}

fn render_scoped_object(
    rtxn: &redb::ReadTransaction,
    keys: &dyn brain_metadata::EntityKeys,
    object: &brain_core::StatementObject,
    sessions: &SessionScope,
) -> Option<String> {
    match object {
        brain_core::StatementObject::Entity(id) => render_scoped_entity(rtxn, keys, *id, sessions),
        _ => analogical::render_object(rtxn, keys, object),
    }
}

#[cfg(test)]
mod session_scope_tests {
    use super::super::path::{fixture, Fixture};
    use super::*;
    use brain_core::{
        EntityId, EntityType, EvidenceEntry, EvidenceRef, ExtractorId, SessionId, StatementKind,
        StatementObject, StatementValue, SubjectRef,
    };
    use brain_metadata::entity::ops::{entity_put, MentionWrite};
    use brain_protocol::envelope::request::ReasonRequest;

    #[test]
    fn stance_rivals_require_both_statement_and_memory_session_membership() {
        use brain_metadata::tables::contradiction::{
            contest_index_key, contradiction_outcome, ContradictionAudit,
            STATEMENT_CONTRADICTION_AUDIT_TABLE,
        };
        for (rival_memory_session, rival_statement_session) in [(7, 8), (8, 7)] {
            let f = fixture(&[7, rival_memory_session], &[]);
            let entity = name(&f, 7, "OAuth login flow");
            let seed = statement(&f, entity, 0, 7, 0.9, "Acme");
            let rival = statement(&f, entity, 1, rival_statement_session, 0.9, "Stripe");
            let store = f.ctx.tenant_store().unwrap();
            let wtxn = store.write_txn().unwrap();
            let predicate = predicate_get_or_create(&wtxn);
            wtxn.open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)
                .unwrap()
                .insert(
                    contest_index_key(f.ctx.caller_scope(), entity, predicate),
                    ContradictionAudit {
                        audit_id_bytes: [1; 16],
                        subject_bytes: entity.to_bytes(),
                        predicate_id: predicate.raw(),
                        contradicting_statement_ids: vec![seed.to_bytes(), rival.to_bytes()],
                        detected_at_unix_nanos: 1,
                        resolved_at_unix_nanos: None,
                        outcome: contradiction_outcome::PENDING,
                    },
                )
                .unwrap();
            wtxn.commit().unwrap();
            let rtxn = store.read_txn().unwrap();
            let observation = stance::Profile::of("OAuth login flow is blocked");
            let base = [(f.ids[0], 1.0)];
            let unscoped = stance::stance_pass(
                &rtxn,
                store.subject_keys(),
                f.ctx.caller_scope(),
                &observation,
                &base,
                now_unix_nanos(),
            )
            .unwrap();
            assert_eq!(unscoped.contradicting.len(), 1);
            let sessions = SessionScope(vec![7.into()]);
            let rows = scoped_evidence::Rows::new(&rtxn, &f.ctx, &sessions);
            let scoped = scoped_evidence::stance_pass(
                &rows,
                &rtxn,
                store.subject_keys(),
                f.ctx.caller_scope(),
                &observation,
                &base,
                now_unix_nanos(),
            )
            .unwrap();
            assert!(scoped.contradicting.is_empty());
            assert_eq!(scoped.supporting[0].score, 1.0);
        }
    }

    #[test]
    fn reason_pending_evidence_and_pending_seed_use_snapshot_session() {
        block_on(async {
            use crate::executor::context::{PendingMemorySnapshot, TxnSnapshot};
            let mut f = fixture(&[7], &[]);
            let pending = MemoryId::from(100u128);
            let mut snap = TxnSnapshot::default();
            snap.pending_memories.insert(
                pending,
                PendingMemorySnapshot {
                    vector: [0.0; VECTOR_DIM],
                    salience: 0.5,
                    kind: brain_core::MemoryKind::Episodic,
                    session_id: SessionId(8),
                    created_at_unix_nanos: 1,
                },
            );
            snap.pending_links
                .push((f.ids[0], EdgeKind::Supports, pending, 1.0));
            f.ctx = f.ctx.with_txn(std::sync::Arc::new(snap));
            let unscoped = execute_reason(plan(&f, None), &f.ctx, false).await.unwrap();
            assert!(unscoped.supporting.iter().any(|e| e.memory_id == pending));
            let scoped = execute_reason(plan(&f, Some(vec![7])), &f.ctx, false)
                .await
                .unwrap();
            assert!(scoped.supporting.iter().all(|e| e.memory_id != pending));
            let mut p = plan(&f, Some(vec![8]));
            p.observation = ObservationInput::ByMemoryId(pending.raw());
            assert_eq!(
                execute_reason(p.clone(), &f.ctx, false)
                    .await
                    .unwrap()
                    .base_memories,
                vec![pending]
            );
            p.session_scope = SessionScope(vec![7.into()]);
            assert!(execute_reason(p, &f.ctx, false)
                .await
                .unwrap()
                .base_memories
                .is_empty());
        });
    }

    #[test]
    fn derived_claims_filter_cited_memory_sessions_independently_of_statement_sessions() {
        block_on(async {
            let f = fixture(&[7, 8], &[]);
            let entity = name(&f, 7, "OAuth login flow");
            statement(&f, entity, 0, 7, 0.9, "Acme");
            statement(&f, entity, 1, 7, 0.9, "Stripe");
            let unscoped = execute_reason(plan(&f, None), &f.ctx, false).await.unwrap();
            assert!(unscoped.derived.iter().any(|d| d.claim.contains("Stripe")));
            let scoped = execute_reason(plan(&f, Some(vec![7])), &f.ctx, false)
                .await
                .unwrap();
            assert!(scoped.derived.iter().any(|d| d.claim.contains("Acme")));
            assert!(scoped.derived.iter().all(|d| !d.claim.contains("Stripe")));
            assert!(scoped
                .derived
                .iter()
                .flat_map(|d| d.supporting.iter().chain(d.contradicting.iter()))
                .all(|e| e.memory_id != f.ids[1]));
        });
    }

    fn plan(f: &Fixture, filter: Option<Vec<u64>>) -> ReasonPlan {
        crate::planner::reason::plan_reason_inner(
            &ReasonRequest {
                observation: ObservationInput::ByMemoryId(f.ids[0].raw()),
                depth: 3,
                confidence_threshold: 0.0,
                session_filter: filter,
                max_inferences: 5,
                budget_wall_time_ms: 10_000,
                request_id: None,
                txn_id: None,
                act_as: None,
                trace: false,
            },
            &crate::context::PlannerContext::default(),
        )
        .unwrap()
    }

    fn name(f: &Fixture, session: u64, spelling: &str) -> EntityId {
        let store = f.ctx.tenant_store().unwrap();
        let wtxn = store.write_txn().unwrap();
        let id = EntityId::new();
        entity_put(
            &wtxn,
            store.entity_keys().unwrap(),
            f.ctx.caller_scope(),
            id,
            EntityType::PERSON_ID,
            &MentionWrite::named(
                brain_metadata::tables::entity_mention::FIXTURE_SUBJECT,
                SessionId(session),
                f.ids[0],
                1,
                spelling,
            ),
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn statement(
        f: &Fixture,
        subject: EntityId,
        memory: usize,
        session: u64,
        confidence: f32,
        object: &str,
    ) -> StatementId {
        let store = f.ctx.tenant_store().unwrap();
        let wtxn = store.write_txn().unwrap();
        let predicate = predicate_get_or_create(&wtxn);
        let evidence = EvidenceRef::inline_from_slice(&[EvidenceEntry::from_parts(
            f.ids[memory],
            brain_core::SourceGroup::from_group_id(1),
            confidence,
            1,
            ExtractorId::from(0),
        )]);
        let stmt = Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(subject),
            predicate,
            StatementObject::Value(StatementValue::Text(object.into())),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Asserted,
            brain_core::WriterChannel::first_party(1),
            confidence,
            evidence,
            ExtractorId::from(0),
            1,
            1,
        );
        let id = brain_metadata::statement::statement_create(
            &wtxn,
            f.ctx.caller_scope(),
            SessionId(session),
            &stmt,
            1,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn predicate_get_or_create(wtxn: &redb::WriteTransaction) -> brain_core::PredicateId {
        brain_metadata::schema::predicate::predicate_intern(
            wtxn,
            brain_metadata::DeclScope::base("test"),
            "works_at",
            Some(StatementKind::Fact),
            2,
            1,
            "",
            false,
            1,
        )
        .unwrap()
    }

    #[test]
    fn reason_scopes_both_walks_and_keeps_sessionless_edges() {
        block_on(async {
            let f = fixture(
                &[7, 7, 8, 7, 8],
                &[
                    (0, EdgeKind::Supports, 1),
                    (0, EdgeKind::Supports, 2),
                    (0, EdgeKind::Contradicts, 3),
                    (0, EdgeKind::Contradicts, 4),
                ],
            );
            let scoped = execute_reason(plan(&f, Some(vec![7])), &f.ctx, true)
                .await
                .unwrap();
            assert_eq!(scoped.base_memories, vec![f.ids[0]]);
            assert_eq!(
                scoped
                    .supporting
                    .iter()
                    .map(|e| e.memory_id)
                    .collect::<HashSet<_>>(),
                [f.ids[0], f.ids[1]].into_iter().collect::<HashSet<_>>()
            );
            assert_eq!(
                scoped
                    .contradicting
                    .iter()
                    .map(|e| e.memory_id)
                    .collect::<Vec<_>>(),
                vec![f.ids[3]]
            );
            let unscoped = execute_reason(plan(&f, None), &f.ctx, false).await.unwrap();
            assert_eq!(unscoped.supporting.len(), 3);
            assert_eq!(unscoped.contradicting.len(), 2);
            let empty = execute_reason(plan(&f, Some(vec![])), &f.ctx, false)
                .await
                .unwrap();
            assert_eq!(empty.supporting.len(), unscoped.supporting.len());
            assert_eq!(empty.contradicting.len(), unscoped.contradicting.len());
            assert_eq!(empty.confidence, unscoped.confidence);
        });
    }

    #[test]
    fn reason_memory_id_seed_and_unknown_session_are_scoped() {
        block_on(async {
            let f = fixture(&[7, 8], &[(0, EdgeKind::Supports, 1)]);
            for sessions in [vec![8], vec![99]] {
                let p = plan(&f, Some(sessions));
                assert!(p.base_recall.is_none());
                let result = execute_reason(p, &f.ctx, true).await.unwrap();
                assert!(result.base_memories.is_empty());
                assert!(result.supporting.is_empty());
                assert!(result.contradicting.is_empty());
                assert!(result.derived.is_empty());
            }
        });
    }

    #[test]
    fn reason_text_base_is_scoped_before_stance_and_trace() {
        block_on(async {
            let f = fixture(&[7, 8], &[]);
            for (filter, expected) in [(None, 2), (Some(vec![7]), 1), (Some(vec![99]), 0)] {
                let mut p = plan(&f, filter);
                p.observation = ObservationInput::ByText("OAuth login flow is blocked".into());
                let result = execute_reason(p, &f.ctx, true).await.unwrap();
                assert_eq!(result.base_memories.len(), expected);
                assert_eq!(result.supporting.len(), expected);
                assert_eq!(result.trace.unwrap().base.candidates.len(), expected);
            }
        });
    }

    #[test]
    fn analogical_resolution_filters_statement_session_before_best_confidence() {
        let f = fixture(&[7], &[]);
        let entity = name(&f, 7, "Alice");
        statement(&f, entity, 0, 7, 0.5, "admitted");
        statement(&f, entity, 0, 8, 0.9, "excluded");
        let store = f.ctx.tenant_store().unwrap();
        let rtxn = store.read_txn().unwrap();
        let resolve = |sessions| {
            resolve_statement_triple(
                &rtxn,
                store.entity_keys().unwrap(),
                f.ctx.caller_scope(),
                f.ids[0],
                &SessionScope(sessions),
            )
        };
        assert_eq!(resolve(vec![]).unwrap().object, "excluded");
        assert_eq!(resolve(vec![7.into()]).unwrap().object, "admitted");
        assert!(resolve(vec![99.into()]).is_none());
    }

    #[test]
    fn statement_backed_reason_keeps_foreign_statements_out_of_analogical_scores_and_claims() {
        block_on(async {
            let f = fixture(&[7, 7], &[(0, EdgeKind::Supports, 1)]);
            let entity = name(&f, 7, "OAuth login flow");
            statement(&f, entity, 0, 7, 0.9, "Acme");
            statement(&f, entity, 1, 8, 0.9, "Stripe");
            let result = execute_reason(plan(&f, Some(vec![7])), &f.ctx, true)
                .await
                .unwrap();
            let candidate = result
                .trace
                .unwrap()
                .scoring
                .into_iter()
                .find(|e| e.memory_id == f.ids[1])
                .unwrap();
            assert_eq!(candidate.analogical_fit, 1.0);
            assert!(result.derived.iter().all(|d| !d.claim.contains("Stripe")));
            assert!(result.derived.iter().any(|d| d.claim.contains("Acme")));
            let unscoped = execute_reason(plan(&f, None), &f.ctx, true).await.unwrap();
            assert!(unscoped.derived.iter().any(|d| d.claim.contains("Stripe")));
            let p = plan(&f, Some(vec![7]));
            let store = f.ctx.tenant_store().unwrap();
            let rtxn = store.read_txn().unwrap();
            let keys = store.entity_keys().unwrap();
            let obs = resolve_statement_triple(
                &rtxn,
                keys,
                f.ctx.caller_scope(),
                f.ids[0],
                &SessionScope::default(),
            )
            .unwrap();
            let cand = resolve_statement_triple(
                &rtxn,
                keys,
                f.ctx.caller_scope(),
                f.ids[1],
                &SessionScope::default(),
            )
            .unwrap();
            let expected = analogical::analogical_fit(
                Some(&obs),
                Some(&cand),
                &mut Codebook::new(analogical::ANALOGICAL_CODEBOOK_SEED),
            );
            assert_eq!(
                unscoped
                    .trace
                    .unwrap()
                    .scoring
                    .iter()
                    .find(|e| e.memory_id == f.ids[1])
                    .unwrap()
                    .analogical_fit,
                expected
            );
            assert!(p.base_recall.is_none());
        });
    }

    #[test]
    fn mention_sessions_scope_names_without_scoping_identity() {
        let f = fixture(&[7], &[]);
        let entity = name(&f, 8, "Outside name");
        let store = f.ctx.tenant_store().unwrap();
        let wtxn = store.write_txn().unwrap();
        brain_metadata::entity::ops::entity_mention_record(
            &wtxn,
            store.entity_keys().unwrap(),
            entity,
            &MentionWrite::named(
                brain_metadata::tables::entity_mention::FIXTURE_SUBJECT,
                SessionId(7),
                f.ids[0],
                2,
                "Inside name",
            ),
        )
        .unwrap();
        wtxn.commit().unwrap();
        let rtxn = store.read_txn().unwrap();
        let keys = store.entity_keys().unwrap();
        assert!(
            brain_metadata::entity::ops::entity_identity_get(&rtxn, entity)
                .unwrap()
                .is_some()
        );
        assert_eq!(
            render_scoped_entity(&rtxn, keys, entity, &SessionScope::default()).as_deref(),
            Some("Outside name")
        );
        assert_eq!(
            render_scoped_entity(&rtxn, keys, entity, &SessionScope(vec![7.into()])).as_deref(),
            Some("Inside name")
        );
        assert!(
            render_scoped_entity(&rtxn, keys, entity, &SessionScope(vec![99.into()])).is_none()
        );
    }
}
