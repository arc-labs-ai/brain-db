//! §9a's erasure and §8's legal hold, as admin operations. Four routes:
//! `POST /v1/erasure`, and `GET` / `POST` / `DELETE /v1/legal-holds`.
//!
//! This is deliberately not a wire request. An erasure is an operator action
//! against a subject, not something a data-plane key asks for, and the admin
//! listener's operator secret is the `ADMIN` gate §8 requires of a hold. The
//! listener is loopback in the shipped config.
//!
//! The order is the guarantee: hold, then phase 1, then the receipt. The hold
//! is consulted across every space the namespace holds the subject in before
//! anything is appended, because the key half of phase 1 is namespace-scoped.
//!
//! A hold refuses the whole request and nothing is applied. A hold that arrives
//! mid-run is too late; the affected live store is swept and the hold is
//! reported as too late. The receipt carries the full not-reached column.
//! `phase2_deadline_hours` is required and never defaulted. `set_by` is
//! attribution supplied by the operator, not authentication.
//!
//! The row store and keystore live on the shard executor, so this handler
//! reaches them through [`SubjectEraser`]. A deployment without one answers
//! `503 Service Unavailable` rather than reporting success.

use std::fmt::Write as _;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use brain_http::body::{read_to_bytes, ResponseBody, MAX_BODY_BYTES};
use brain_metadata::erasure_receipt::{
    EndpointRetention, ErasureCounts, ReceiptDraft, ReceiptKind, SignedReceipt,
};
use brain_metadata::legal_hold::{HoldScope, LegalHold};
use brain_metadata::{LiveStoreReport, Phase1Report, SubjectId};
use bytes::Bytes;
use http::{Request, Response, StatusCode};
use hyper::body::{Body, Incoming};
use serde::{Deserialize, Serialize};
use tracing::warn;

use crate::admin::util::{json_response, text_response};
use crate::admin::AdminState;

/// What the erasure and legal-hold operations need from the shard that owns
/// the row store and the keystore.
pub trait SubjectEraser: Send + Sync {
    /// Every space the namespace registry names as holding this subject. An
    /// empty answer means the namespace holds no row for it.
    ///
    /// # Errors
    /// [`EraseError::UnknownNamespace`] for a namespace this engine does not
    /// hold; [`EraseError::Failed`] when the registry cannot be read.
    fn spaces_holding(
        &self,
        namespace: &str,
        subject: SubjectId,
    ) -> Result<Vec<[u8; 16]>, EraseError>;

    /// The holds covering this subject in one space, broadest first. Empty
    /// means the scope is not held.
    ///
    /// # Errors
    /// [`EraseError::Failed`] when the hold table cannot be read. An erasure
    /// whose holds cannot be read is one that does not know whether it is
    /// permitted, so the caller refuses rather than proceeding.
    fn holds_covering(
        &self,
        namespace: &str,
        space: [u8; 16],
        subject: SubjectId,
    ) -> Result<Vec<LegalHold>, EraseError>;

    /// §9a phase 1 in one space: record the destruction, confirm its
    /// write-once replica, destroy the keys, then sweep the live store.
    ///
    /// The key half is namespace-scoped, so the first call that succeeds
    /// destroys the subject's key for every space in the namespace.
    ///
    /// # Errors
    /// [`EraseError::Held`] when this space's own gate refused on a hold and
    /// nothing was recorded, destroyed or swept; [`EraseError::Failed`]
    /// otherwise.
    fn phase1(
        &self,
        namespace: &str,
        space: [u8; 16],
        subject: SubjectId,
        at_unix_ms: u64,
    ) -> Result<Phase1Report, EraseError>;

    /// The live-store half alone, against a destruction that has already
    /// happened. The resume path, and the path a space whose hold arrived
    /// after the record is swept through.
    ///
    /// It consults no hold: a recorded destruction is the licence, and a hold
    /// that arrives after it has nothing left to preserve.
    ///
    /// # Errors
    /// [`EraseError::Failed`] when no destruction licenses the sweep, or the
    /// store refused it.
    fn phase1_live_store(
        &self,
        namespace: &str,
        space: [u8; 16],
        subject: SubjectId,
    ) -> Result<LiveStoreReport, EraseError>;

    /// Append the receipt to this namespace's chain and return it signed.
    ///
    /// # Errors
    /// [`EraseError::Failed`] when the chain cannot be appended to. The keys
    /// are already destroyed at this point, so the guarantee holds and the
    /// report does not — which the caller reports rather than answering with
    /// a success.
    fn emit_receipt(
        &self,
        namespace: &str,
        draft: ReceiptDraft,
    ) -> Result<SignedReceipt, EraseError>;

    /// Place a hold, reporting whether it was newly placed. An existing hold
    /// keeps its original setter and instant.
    ///
    /// # Errors
    /// [`EraseError::Failed`] when the hold cannot be written.
    fn hold_set(
        &self,
        namespace: &str,
        space: [u8; 16],
        covers: HoldScope,
        set_by: &str,
        reason: &str,
        at_unix_ms: u64,
    ) -> Result<bool, EraseError>;

    /// Release a hold, reporting whether one was present. Releasing an absent
    /// hold is `Ok(false)`: nothing filed here is the truth.
    ///
    /// # Errors
    /// [`EraseError::Failed`] when the hold cannot be removed.
    fn hold_release(
        &self,
        namespace: &str,
        space: [u8; 16],
        covers: HoldScope,
    ) -> Result<bool, EraseError>;

    /// Every hold in a space, broadest first.
    ///
    /// # Errors
    /// [`EraseError::Failed`] when the hold table cannot be read.
    fn holds_in_space(
        &self,
        namespace: &str,
        space: [u8; 16],
    ) -> Result<Vec<LegalHold>, EraseError>;

    /// What phase 2 of the phase 1 receipt `completes_seq` must reach: the
    /// spaces that receipt names, the shard holding them, and the completion
    /// already appended for it, if any.
    fn phase2_target(
        &self,
        namespace: &str,
        completes_seq: u64,
    ) -> Result<Phase2Target, EraseError>;

    /// Phase 1 receipts with no completion yet, as `(namespace, seq)`,
    /// oldest first and at most `limit` of them: what the phase 2 driver
    /// completes without an operator.
    ///
    /// # Errors
    /// [`EraseError::Failed`] when a registry or receipt chain cannot be read.
    fn phase2_outstanding(&self, limit: usize) -> Result<Vec<(String, u64)>, EraseError>;
}

/// See [`SubjectEraser::phase2_target`].
pub struct Phase2Target {
    /// Index of the namespace's shard in the admin plane's shard list.
    pub shard_index: usize,
    pub namespace_id: brain_core::NamespaceId,
    /// The phase 1 receipt phase 2 completes.
    pub phase1: brain_metadata::erasure_receipt::ErasureReceipt,
    /// The completion already on the chain, when phase 2 has run.
    pub completed: Option<SignedReceipt>,
}

/// Why an erasure or a hold operation could not proceed.
#[derive(Debug)]
pub enum EraseError {
    Held(LegalHold),
    UnknownNamespace,
    Failed { stage: &'static str, detail: String },
}

impl std::fmt::Display for EraseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Held(hold) => write!(f, "{hold}"),
            Self::UnknownNamespace => f.write_str("unknown namespace"),
            Self::Failed { stage, detail } => write!(f, "{stage}: {detail}"),
        }
    }
}
impl std::error::Error for EraseError {}

#[derive(Debug, Deserialize)]
struct EraseBody {
    namespace: String,
    subject_hex: String,
    phase2_deadline_hours: u64,
    #[serde(default)]
    endpoints: Option<Vec<EndpointBody>>,
}
#[derive(Debug, Deserialize)]
struct EndpointBody {
    endpoint: String,
    retention: String,
    #[serde(default)]
    trains_on_prompts: bool,
}

#[derive(Debug, Deserialize)]
struct HoldBody {
    namespace: String,
    space_hex: String,
    #[serde(default)]
    subject_hex: Option<String>,
    set_by: String,
    reason: String,
}

#[derive(Debug, Serialize)]
struct HoldView {
    space_hex: String,
    covers: String,
    set_by: String,
    set_at_unix_ms: u64,
    reason: String,
}
#[derive(Debug, Serialize)]
struct RefusedReply {
    error: &'static str,
    detail: &'static str,
    holds: Vec<HoldView>,
}
#[derive(Debug, Serialize)]
struct EraseReply {
    namespace: String,
    subject_hex: String,
    spaces: Vec<String>,
    receipt_seq: u64,
    keys_destroyed: u64,
    mentions_removed: u64,
    entity_rows_orphaned: u64,
    relation_rows_removed: u64,
    relation_rows_unattributed: u64,
    memory_rows_unnamed: u64,
    statement_rows_unnamed: u64,
    properties_dropped: u64,
    citations_dropped: u64,
    dedup_entries_dropped: u64,
    aids_dropped: u64,
    not_reached_count: u32,
    receipt: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    holds_arrived_too_late: Vec<HoldView>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    errors: Vec<String>,
}
#[derive(Debug, Serialize)]
struct HoldsReply {
    holds: Vec<HoldView>,
}
#[derive(Debug, Serialize)]
struct HoldSetReply {
    placed: bool,
    detail: &'static str,
}
#[derive(Debug, Serialize)]
struct HoldReleaseReply {
    released: bool,
}

impl HoldView {
    fn of(hold: &LegalHold) -> Self {
        let covers = match hold.covers {
            HoldScope::Space => "the whole space".to_owned(),
            HoldScope::Subject(subject) => format!("subject {}", hex32(&subject.to_bytes())),
        };
        Self {
            space_hex: hex32(&hold.space_id_bytes),
            covers,
            set_by: hold.set_by.clone(),
            set_at_unix_ms: hold.set_at_unix_ms,
            reason: hold.reason.clone(),
        }
    }
}

/// `POST /v1/erasure` — the operator's erasure request: hold, then phase 1,
/// then the receipt, in that order.
///
/// The hold is consulted across **every** space the namespace holds the
/// subject in before anything is appended. A hold refuses the whole request
/// and nothing is applied; the response names every hold, its scope and who
/// set it. A hold found after the first space's destruction is **too late**:
/// that space is swept through the live-store half anyway and the hold is
/// reported in `holds_arrived_too_late` with the response at `207`.
///
/// The reply carries the receipt's rendered text, not only the counts,
/// because the receipt is where the not-reached column travels and a response
/// naming only what was destroyed would be a false assurance.
pub async fn erase(
    req: Request<Incoming>,
    state: Arc<AdminState>,
) -> brain_http::Result<Response<ResponseBody>> {
    let Some(eraser) = state.subject_eraser.as_deref() else {
        return Ok(unavailable());
    };
    let body = match read_bounded_body(req.into_body()).await {
        Ok(b) => b,
        Err(e) => return Ok(map_body_error(e)),
    };
    let parsed: EraseBody = match serde_json::from_slice(&body) { Ok(v) => v, Err(_) => return Ok(text_response(StatusCode::BAD_REQUEST, "invalid JSON body: expected namespace, subject_hex, phase2_deadline_hours and optional endpoints\n")) };
    let subject_bytes = match parse_16(&parsed.subject_hex) {
        Ok(v) => v,
        Err(e) => return Ok(text_response(StatusCode::BAD_REQUEST, &e)),
    };
    if subject_bytes == [0; 16] {
        return Ok(text_response(StatusCode::BAD_REQUEST, "the all-zero subject names the knowledge base, which has no contributing end user and which no erasure reaches\n"));
    }
    if parsed.phase2_deadline_hours == 0 {
        return Ok(text_response(
            StatusCode::BAD_REQUEST,
            "phase2_deadline_hours of zero is a deadline that cannot be met\n",
        ));
    }
    let subject = SubjectId::from_bytes(subject_bytes);
    let spaces = match eraser.spaces_holding(&parsed.namespace, subject) {
        Ok(v) => v,
        Err(EraseError::UnknownNamespace) => {
            return Ok(text_response(StatusCode::NOT_FOUND, "unknown namespace\n"))
        }
        Err(e) => {
            return Ok(text_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("{e}\n"),
            ))
        }
    };
    if spaces.is_empty() {
        return Ok(text_response(
            StatusCode::NOT_FOUND,
            "no row for this subject in this namespace\n",
        ));
    }
    let mut all_holds = Vec::new();
    // This runs over every space before the first phase 1 because the key half
    // is namespace-scoped and destroys the key for the whole namespace.
    for space in &spaces {
        match eraser.holds_covering(&parsed.namespace, *space, subject) {
            Ok(mut holds) => all_holds.append(&mut holds),
            Err(e) => {
                return Ok(text_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    &format!("{e}\n"),
                ))
            }
        }
    }
    if !all_holds.is_empty() {
        return refused(all_holds);
    }

    let now = now_unix_ms();
    let mut counts = ErasureCounts::default();
    let mut destroyed_key_ids = Vec::new();
    let mut destruction_seqs = Vec::new();
    let mut covered = Vec::new();
    let mut late = Vec::new();
    let mut errors = Vec::new();
    let mut any_destroyed = false;
    for space in spaces {
        match eraser.phase1(&parsed.namespace, space, subject, now) {
            Ok(report) => {
                destroyed_key_ids.extend(
                    report
                        .destruction
                        .key_ids()
                        .into_iter()
                        .map(|id| *id.as_bytes()),
                );
                destruction_seqs.push(report.destruction.data_key.record.record.seq);
                destruction_seqs.extend(
                    report
                        .destruction
                        .row_keys
                        .iter()
                        .map(|r| r.record.record.seq),
                );
                counts.keys_destroyed += report.destruction.keys_destroyed() as u64;
                fold(&mut counts, &report.live_store);
                covered.push(space);
                any_destroyed = true;
            }
            Err(EraseError::Held(hold)) if !any_destroyed => return refused(vec![hold]),
            Err(EraseError::Held(hold)) => {
                // The key is already gone namespace-wide; refusing would leave residue with nothing left for the hold to preserve.
                warn!(space = %hex32(&space), "legal hold arrived too late for erasure");
                late.push(HoldView::of(&hold));
                match eraser.phase1_live_store(&parsed.namespace, space, subject) {
                    Ok(report) => fold(&mut counts, &report),
                    Err(e) => errors.push(format!("space {} live-store sweep: {e}", hex32(&space))),
                }
            }
            Err(e) => errors.push(format!("space {}: {e}", hex32(&space))),
        }
    }
    if !any_destroyed {
        return Ok(text_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!(
                "erasure destroyed no key in any space; errors: {}\n",
                errors.join("; ")
            ),
        ));
    }
    let endpoints_stated = parsed.endpoints.is_some();
    let endpoints = parsed
        .endpoints
        .unwrap_or_default()
        .into_iter()
        .map(|e| EndpointRetention {
            endpoint: e.endpoint,
            retention: e.retention,
            trains_on_prompts: e.trains_on_prompts,
        })
        .collect();
    let draft = ReceiptDraft {
        kind: ReceiptKind::Phase1,
        namespace: parsed.namespace.clone(),
        subject_bytes,
        spaces: covered.clone(),
        destroyed_key_ids,
        destruction_seqs,
        counts,
        issued_at_unix_ms: now,
        phase2_deadline_unix_ms: now
            .saturating_add(parsed.phase2_deadline_hours.saturating_mul(3_600_000)),
        endpoints,
        endpoints_stated,
    };
    let signed = match eraser.emit_receipt(&parsed.namespace, draft) {
        Ok(v) => v,
        Err(e) => {
            return Ok(text_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("keys are destroyed and the receipt could not be recorded: {e}\n"),
            ))
        }
    };
    let reply = EraseReply {
        namespace: parsed.namespace,
        subject_hex: hex32(&subject_bytes),
        spaces: covered.iter().map(hex32).collect(),
        receipt_seq: signed.receipt.seq,
        keys_destroyed: counts.keys_destroyed,
        mentions_removed: counts.mentions_removed,
        entity_rows_orphaned: counts.entity_rows_orphaned,
        relation_rows_removed: counts.relation_rows_removed,
        relation_rows_unattributed: counts.relation_rows_unattributed,
        memory_rows_unnamed: counts.memory_rows_unnamed,
        statement_rows_unnamed: counts.statement_rows_unnamed,
        properties_dropped: counts.properties_dropped,
        citations_dropped: counts.citations_dropped,
        dedup_entries_dropped: counts.dedup_entries_dropped,
        aids_dropped: counts.aids_dropped,
        not_reached_count: signed.receipt.not_reached_count,
        receipt: signed.receipt.render(),
        holds_arrived_too_late: late,
        errors,
    };
    let status = if reply.holds_arrived_too_late.is_empty() && reply.errors.is_empty() {
        StatusCode::OK
    } else {
        StatusCode::MULTI_STATUS
    };
    Ok(json_response(
        status,
        serde_json::to_string(&reply).unwrap_or_else(|_| "{}".into()),
    ))
}

#[derive(Debug, Deserialize)]
struct Phase2Body {
    namespace: String,
    completes_seq: u64,
}

/// `POST /v1/erasure/phase2` — §9a phase 2 for one phase 1 receipt: every
/// space that receipt reached has its derived structures dropped (its
/// `graph.hnsw`, its RAM graph and resident view, its vector pools), to be
/// rebuilt from the rows that remain, and only then is the completion
/// receipt appended — so the completion claims nothing that has not
/// happened. Idempotent: a receipt already completed answers with its
/// completion.
pub async fn phase2(
    req: Request<Incoming>,
    state: Arc<AdminState>,
) -> brain_http::Result<Response<ResponseBody>> {
    let Some(eraser) = state.subject_eraser.as_deref() else {
        return Ok(unavailable());
    };
    let body = match read_bounded_body(req.into_body()).await {
        Ok(b) => b,
        Err(e) => return Ok(map_body_error(e)),
    };
    let Ok(parsed) = serde_json::from_slice::<Phase2Body>(&body) else {
        return Ok(text_response(
            StatusCode::BAD_REQUEST,
            "invalid JSON body: expected namespace and completes_seq\n",
        ));
    };
    let shards = state.shards.clone();
    let drop = move |shard: usize, namespace: brain_core::NamespaceId, space: [u8; 16]| {
        let shards = shards.clone();
        Box::pin(async move {
            match shards.get(shard) {
                Some(handle) => handle
                    .drop_space_derived(namespace, space)
                    .await
                    .map_err(|e| e.to_string()),
                None => Err("the namespace's shard is not running".to_owned()),
            }
        }) as DropFuture
    };
    let signed = match complete_phase2(eraser, &drop, &parsed.namespace, parsed.completes_seq).await
    {
        Ok(signed) => signed,
        Err(Phase2Failure::UnknownNamespace) => {
            return Ok(text_response(StatusCode::NOT_FOUND, "unknown namespace\n"))
        }
        Err(Phase2Failure::Refused(e)) => {
            return Ok(text_response(StatusCode::CONFLICT, &format!("{e}\n")))
        }
        Err(Phase2Failure::Failed(message)) => {
            return Ok(text_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("{message}\n"),
            ))
        }
    };
    let body = serde_json::json!({
        "namespace": parsed.namespace,
        "completes_seq": parsed.completes_seq,
        "receipt_seq": signed.receipt.seq,
        "spaces": signed.receipt.spaces.iter().map(hex32).collect::<Vec<_>>(),
        "receipt": signed.receipt.render(),
    });
    Ok(json_response(StatusCode::OK, format!("{body}\n")))
}

/// What dropping one space's derived structures returns.
pub type DropFuture =
    std::pin::Pin<Box<dyn std::future::Future<Output = Result<(), String>> + Send>>;

/// Why phase 2 of one receipt did not complete.
#[derive(Debug)]
pub enum Phase2Failure {
    UnknownNamespace,
    /// The receipt is not one phase 2 can complete.
    Refused(EraseError),
    Failed(String),
}

/// §9a phase 2 for one phase 1 receipt, shared by the admin route and the
/// background driver: every space the receipt reached has its derived
/// structures dropped through `drop` (shard index, namespace, space), and
/// only then is the completion appended, so it claims nothing that has not
/// happened. A receipt already completed answers with its completion.
///
/// # Errors
/// See [`Phase2Failure`].
pub async fn complete_phase2(
    eraser: &dyn SubjectEraser,
    drop: &(dyn Fn(usize, brain_core::NamespaceId, [u8; 16]) -> DropFuture + Sync),
    namespace: &str,
    completes_seq: u64,
) -> Result<SignedReceipt, Phase2Failure> {
    let target = match eraser.phase2_target(namespace, completes_seq) {
        Ok(target) => target,
        Err(EraseError::UnknownNamespace) => return Err(Phase2Failure::UnknownNamespace),
        Err(e) => return Err(Phase2Failure::Refused(e)),
    };
    if let Some(done) = target.completed {
        return Ok(done);
    }
    for space in &target.phase1.spaces {
        drop(target.shard_index, target.namespace_id, *space)
            .await
            .map_err(|e| {
                Phase2Failure::Failed(format!(
                    "space {}: derived structures not dropped: {e}",
                    hex32(space)
                ))
            })?;
    }
    let draft = ReceiptDraft {
        kind: ReceiptKind::Phase2Completion { completes_seq },
        namespace: namespace.to_owned(),
        subject_bytes: target.phase1.subject_bytes,
        spaces: target.phase1.spaces.clone(),
        destroyed_key_ids: Vec::new(),
        destruction_seqs: Vec::new(),
        counts: ErasureCounts::default(),
        issued_at_unix_ms: now_unix_ms(),
        phase2_deadline_unix_ms: target.phase1.phase2_deadline_unix_ms,
        endpoints: Vec::new(),
        endpoints_stated: false,
    };
    eraser.emit_receipt(namespace, draft).map_err(|e| {
        Phase2Failure::Failed(format!(
            "derived structures dropped; the completion was not recorded: {e}"
        ))
    })
}

/// Receipts one driver pass completes at most: a pass rebuilds the graphs of
/// every space it reaches, so it stays bounded.
const PHASE2_PER_PASS: usize = 8;

/// One pass of the phase 2 driver: complete the oldest outstanding phase 1
/// receipts, up to [`PHASE2_PER_PASS`]. Returns how many completed. A receipt
/// that fails is logged and left for the next pass.
pub async fn drive_phase2_once(
    eraser: &dyn SubjectEraser,
    drop: &(dyn Fn(usize, brain_core::NamespaceId, [u8; 16]) -> DropFuture + Sync),
) -> usize {
    let outstanding = match eraser.phase2_outstanding(PHASE2_PER_PASS) {
        Ok(outstanding) => outstanding,
        Err(e) => {
            warn!(error = %e, "erasure phase 2 driver: outstanding receipts unreadable");
            return 0;
        }
    };
    let mut completed = 0;
    for (namespace, seq) in outstanding {
        match complete_phase2(eraser, drop, &namespace, seq).await {
            Ok(_) => completed += 1,
            Err(e) => warn!(%namespace, seq, error = ?e, "erasure phase 2 driver: not completed"),
        }
    }
    completed
}

/// Run the phase 2 driver every `every` until shutdown, so a phase 1
/// receipt's completion does not wait for an operator.
pub fn spawn_phase2_driver(
    state: Arc<AdminState>,
    mut signal: crate::connection::ShutdownSignal,
    every: std::time::Duration,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let Some(eraser) = state.subject_eraser.clone() else {
            return;
        };
        let shards = state.shards.clone();
        let drop = move |shard: usize, namespace: brain_core::NamespaceId, space: [u8; 16]| {
            let shards = shards.clone();
            Box::pin(async move {
                match shards.get(shard) {
                    Some(handle) => handle
                        .drop_space_derived(namespace, space)
                        .await
                        .map_err(|e| e.to_string()),
                    None => Err("the namespace's shard is not running".to_owned()),
                }
            }) as DropFuture
        };
        loop {
            tokio::select! {
                () = tokio::time::sleep(every) => {}
                () = signal.recv() => return,
            }
            drive_phase2_once(eraser.as_ref(), &drop).await;
        }
    })
}

/// `GET /v1/legal-holds?namespace=&space=` — every hold in one space,
/// broadest first. Both parameters are required: a hold is scoped to a
/// `(namespace, space)` and there is no listing across spaces.
pub async fn holds_list(
    req: Request<Incoming>,
    state: Arc<AdminState>,
) -> brain_http::Result<Response<ResponseBody>> {
    let Some(eraser) = state.subject_eraser.as_deref() else {
        return Ok(unavailable());
    };
    let query = req.uri().query().unwrap_or("");
    let namespace = match query_param(query, "namespace") {
        Some(v) if !v.is_empty() => v,
        _ => {
            return Ok(text_response(
                StatusCode::BAD_REQUEST,
                "missing or malformed namespace\n",
            ))
        }
    };
    let space = match query_param(query, "space").and_then(|v| parse_16(&v).ok()) {
        Some(v) if v != [0; 16] => v,
        _ => {
            return Ok(text_response(
                StatusCode::BAD_REQUEST,
                "missing or malformed space\n",
            ))
        }
    };
    match eraser.holds_in_space(&namespace, space) {
        Ok(holds) => Ok(json_response(
            StatusCode::OK,
            serde_json::to_string(&HoldsReply {
                holds: holds.iter().map(HoldView::of).collect(),
            })
            .unwrap_or_else(|_| "{}".into()),
        )),
        Err(e) => Ok(text_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("{e}\n"),
        )),
    }
}

/// `POST /v1/legal-holds` — place a hold on a space, or on one
/// `(space, subject)`.
///
/// `set_by` and `reason` are both required: §8 records who set a hold and
/// when, and a hold with no named obligation records neither of the things it
/// exists to carry. `set_by` is attribution and not authentication — the
/// admin secret authorises and names nobody.
///
/// An existing hold is left as it stands and answers `200` rather than
/// `201`: the attribution that matters is the first setter's.
pub async fn hold_set(
    req: Request<Incoming>,
    state: Arc<AdminState>,
) -> brain_http::Result<Response<ResponseBody>> {
    let Some(eraser) = state.subject_eraser.as_deref() else {
        return Ok(unavailable());
    };
    let body = match read_bounded_body(req.into_body()).await {
        Ok(b) => b,
        Err(e) => return Ok(map_body_error(e)),
    };
    let parsed: HoldBody = match serde_json::from_slice(&body) { Ok(v) => v, Err(_) => return Ok(text_response(StatusCode::BAD_REQUEST, "invalid JSON body: expected namespace, space_hex, optional subject_hex, set_by and reason\n")) };
    if parsed.set_by.is_empty() || parsed.reason.is_empty() {
        return Ok(text_response(StatusCode::BAD_REQUEST, "a hold with no setter or no obligation records neither of the two things §8 requires of it\n"));
    }
    let space = match parse_16(&parsed.space_hex) {
        Ok(v) if v != [0; 16] => v,
        _ => {
            return Ok(text_response(
                StatusCode::BAD_REQUEST,
                "missing or malformed space_hex\n",
            ))
        }
    };
    let covers = match parsed.subject_hex.as_deref() {
        None => HoldScope::Space,
        Some(value) => match parse_16(value) {
            Ok(v) if v != [0; 16] => HoldScope::Subject(SubjectId::from_bytes(v)),
            _ => {
                return Ok(text_response(
                    StatusCode::BAD_REQUEST,
                    "the all-zero subject names the knowledge base, which no erasure reaches\n",
                ))
            }
        },
    };
    match eraser.hold_set(
        &parsed.namespace,
        space,
        covers,
        &parsed.set_by,
        &parsed.reason,
        now_unix_ms(),
    ) {
        Ok(true) => Ok(json_response(
            StatusCode::CREATED,
            serde_json::to_string(&HoldSetReply {
                placed: true,
                detail: "hold placed",
            })
            .unwrap(),
        )),
        Ok(false) => Ok(json_response(
            StatusCode::OK,
            serde_json::to_string(&HoldSetReply {
                placed: false,
                detail: "a hold already covers this scope; its original setter and instant stand",
            })
            .unwrap(),
        )),
        Err(e) => Ok(text_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("{e}\n"),
        )),
    }
}

/// `DELETE /v1/legal-holds?namespace=&space=&subject=` — release a hold.
/// Omitting `subject` releases the space-wide hold.
///
/// Releasing an absent hold is `200 {"released":false}`, not a `404`:
/// nothing filed here is the truth.
pub async fn hold_release(
    req: Request<Incoming>,
    state: Arc<AdminState>,
) -> brain_http::Result<Response<ResponseBody>> {
    let Some(eraser) = state.subject_eraser.as_deref() else {
        return Ok(unavailable());
    };
    let query = req.uri().query().unwrap_or("");
    let namespace = match query_param(query, "namespace") {
        Some(v) if !v.is_empty() => v,
        _ => {
            return Ok(text_response(
                StatusCode::BAD_REQUEST,
                "missing or malformed namespace\n",
            ))
        }
    };
    let space = match query_param(query, "space").and_then(|v| parse_16(&v).ok()) {
        Some(v) if v != [0; 16] => v,
        _ => {
            return Ok(text_response(
                StatusCode::BAD_REQUEST,
                "missing or malformed space\n",
            ))
        }
    };
    let covers = match query_param(query, "subject") {
        None => HoldScope::Space,
        Some(v) => match parse_16(&v) {
            Ok(v) if v != [0; 16] => HoldScope::Subject(SubjectId::from_bytes(v)),
            _ => {
                return Ok(text_response(
                    StatusCode::BAD_REQUEST,
                    "malformed subject\n",
                ))
            }
        },
    };
    match eraser.hold_release(&namespace, space, covers) {
        Ok(released) => Ok(json_response(
            StatusCode::OK,
            serde_json::to_string(&HoldReleaseReply { released }).unwrap(),
        )),
        Err(e) => Ok(text_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("{e}\n"),
        )),
    }
}

fn refused(holds: Vec<LegalHold>) -> brain_http::Result<Response<ResponseBody>> {
    let body = RefusedReply { error: "legal_hold", detail: "a legal hold covers this subject: the erasure is refused, not queued, and nothing was applied", holds: holds.iter().map(HoldView::of).collect() };
    Ok(json_response(
        StatusCode::CONFLICT,
        serde_json::to_string(&body).unwrap_or_else(|_| "{}".into()),
    ))
}

fn fold(counts: &mut ErasureCounts, live: &LiveStoreReport) {
    counts.mentions_removed += live.entity.mentions_removed as u64;
    counts.relation_rows_removed += live.entity.relations_removed as u64;
    counts.entity_rows_orphaned += live.entity.orphaned.len() as u64;
    counts.relation_rows_unattributed += live.rows_unattributed as u64;
    counts.memory_rows_unnamed += live.memories_unnamed as u64;
    counts.statement_rows_unnamed += live.statements_unnamed as u64;
    counts.properties_dropped += live.properties_dropped as u64;
    counts.citations_dropped += live.citations_dropped as u64;
    counts.dedup_entries_dropped += live.dedup_entries_dropped as u64;
    counts.aids_dropped += live.aids_dropped as u64;
}

async fn read_bounded_body<B>(body: B) -> brain_http::Result<Bytes>
where
    B: Body<Data = Bytes>,
    B::Error: Into<brain_http::Error>,
{
    read_to_bytes(body, MAX_BODY_BYTES).await
}
fn map_body_error(e: brain_http::Error) -> Response<ResponseBody> {
    match e {
        brain_http::Error::BodyTooLarge { limit, .. } => text_response(
            StatusCode::PAYLOAD_TOO_LARGE,
            &format!("request body exceeds {limit} bytes\n"),
        ),
        _ => text_response(StatusCode::BAD_REQUEST, "failed to read request body\n"),
    }
}
fn query_param(query: &str, name: &str) -> Option<String> {
    query
        .split('&')
        .filter(|part| !part.is_empty())
        .find_map(|kv| kv.strip_prefix(name)?.strip_prefix('='))
        .map(ToOwned::to_owned)
}
fn parse_16(s: &str) -> Result<[u8; 16], String> {
    if s.len() != 32 {
        return Err(format!("expected 32 hex chars, got {}\n", s.len()));
    }
    let mut out = [0u8; 16];
    for (i, byte) in out.iter_mut().enumerate() {
        let hi = hex_nibble(s.as_bytes()[i * 2])?;
        let lo = hex_nibble(s.as_bytes()[i * 2 + 1])?;
        *byte = (hi << 4) | lo;
    }
    Ok(out)
}
fn hex_nibble(c: u8) -> Result<u8, String> {
    match c {
        b'0'..=b'9' => Ok(c - b'0'),
        b'a'..=b'f' => Ok(c - b'a' + 10),
        b'A'..=b'F' => Ok(c - b'A' + 10),
        other => Err(format!("invalid hex character: {:?}\n", other as char)),
    }
}
fn hex32(bytes: &[u8; 16]) -> String {
    let mut out = String::with_capacity(32);
    for byte in bytes {
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}
/// What every erasure and hold route answers when no driver is wired: the
/// deployment cannot record a destruction, so it does not offer the
/// guarantee. Never a success and never a soft delete.
fn unavailable() -> Response<ResponseBody> {
    let body = r#"{"error":"unavailable","detail":"no erasure driver is wired: this deployment cannot record a destruction, and an erasure it cannot honour must not be offered"}"#;
    json_response(StatusCode::SERVICE_UNAVAILABLE, format!("{body}\n"))
}
fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A receipt chain in memory: one phase 1 receipt, completed when its
    /// completion is emitted.
    struct OneReceipt {
        phase1: brain_metadata::erasure_receipt::ErasureReceipt,
        completion: parking_lot::Mutex<Option<SignedReceipt>>,
    }

    impl SubjectEraser for OneReceipt {
        fn spaces_holding(&self, _: &str, _: SubjectId) -> Result<Vec<[u8; 16]>, EraseError> {
            unreachable!()
        }
        fn holds_covering(
            &self,
            _: &str,
            _: [u8; 16],
            _: SubjectId,
        ) -> Result<Vec<LegalHold>, EraseError> {
            unreachable!()
        }
        fn phase1(
            &self,
            _: &str,
            _: [u8; 16],
            _: SubjectId,
            _: u64,
        ) -> Result<Phase1Report, EraseError> {
            unreachable!()
        }
        fn phase1_live_store(
            &self,
            _: &str,
            _: [u8; 16],
            _: SubjectId,
        ) -> Result<LiveStoreReport, EraseError> {
            unreachable!()
        }
        fn emit_receipt(&self, _: &str, draft: ReceiptDraft) -> Result<SignedReceipt, EraseError> {
            let mut receipt = self.phase1.clone();
            receipt.seq = self.phase1.seq + 1;
            receipt.kind = draft.kind;
            let signed = SignedReceipt {
                receipt,
                signature: [0; brain_crypto::SIGNATURE_LEN],
            };
            *self.completion.lock() = Some(signed.clone());
            Ok(signed)
        }
        fn hold_set(
            &self,
            _: &str,
            _: [u8; 16],
            _: HoldScope,
            _: &str,
            _: &str,
            _: u64,
        ) -> Result<bool, EraseError> {
            unreachable!()
        }
        fn hold_release(&self, _: &str, _: [u8; 16], _: HoldScope) -> Result<bool, EraseError> {
            unreachable!()
        }
        fn holds_in_space(&self, _: &str, _: [u8; 16]) -> Result<Vec<LegalHold>, EraseError> {
            unreachable!()
        }
        fn phase2_target(&self, _: &str, completes_seq: u64) -> Result<Phase2Target, EraseError> {
            assert_eq!(completes_seq, self.phase1.seq);
            Ok(Phase2Target {
                shard_index: 0,
                namespace_id: brain_core::NamespaceId::from(1),
                phase1: self.phase1.clone(),
                completed: self.completion.lock().clone(),
            })
        }
        fn phase2_outstanding(&self, _: usize) -> Result<Vec<(String, u64)>, EraseError> {
            Ok(if self.completion.lock().is_some() {
                Vec::new()
            } else {
                vec![("acme".into(), self.phase1.seq)]
            })
        }
    }

    /// The driver completes an outstanding phase 1 receipt with no operator:
    /// every space it reached is dropped first, then the completion is
    /// recorded, and a completed receipt is not driven again.
    #[test]
    fn the_phase2_driver_completes_an_outstanding_receipt_without_an_operator() {
        let eraser = OneReceipt {
            phase1: brain_metadata::erasure_receipt::ErasureReceipt {
                seq: 7,
                prev: [0; 32],
                kind: ReceiptKind::Phase1,
                namespace: "acme".into(),
                subject_bytes: [9; 16],
                spaces: vec![[1; 16], [2; 16]],
                destroyed_key_ids: Vec::new(),
                destruction_seqs: Vec::new(),
                counts: ErasureCounts::default(),
                issued_at_unix_ms: 0,
                phase2_deadline_unix_ms: 0,
                not_reached_count: 0,
                not_reached_digest: [0; 32],
                endpoints: Vec::new(),
                endpoints_stated: false,
                verifier: [0; 32],
            },
            completion: parking_lot::Mutex::new(None),
        };
        let dropped: Arc<parking_lot::Mutex<Vec<[u8; 16]>>> = Arc::default();
        let seen = dropped.clone();
        let drop = move |_: usize, _: brain_core::NamespaceId, space: [u8; 16]| {
            seen.lock().push(space);
            Box::pin(async { Ok(()) }) as DropFuture
        };
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        assert_eq!(rt.block_on(drive_phase2_once(&eraser, &drop)), 1);
        assert_eq!(*dropped.lock(), vec![[1; 16], [2; 16]]);
        let completion = eraser
            .completion
            .lock()
            .clone()
            .expect("completion recorded");
        assert_eq!(
            completion.receipt.kind,
            ReceiptKind::Phase2Completion { completes_seq: 7 }
        );
        assert_eq!(rt.block_on(drive_phase2_once(&eraser, &drop)), 0);
        assert_eq!(
            dropped.lock().len(),
            2,
            "a completed receipt is not driven again"
        );
    }
    #[test]
    fn a_hold_view_names_the_scope_the_setter_and_the_instant() {
        let h = LegalHold {
            namespace_id: 1,
            space_id_bytes: [1; 16],
            covers: HoldScope::Subject(SubjectId::from_bytes([2; 16])),
            set_by: "operator".into(),
            set_at_unix_ms: 7,
            reason: "litigation".into(),
        };
        let v = HoldView::of(&h);
        assert_eq!(v.covers, format!("subject {}", hex32(&[2; 16])));
        assert_eq!(v.set_by, "operator");
        assert_eq!(v.set_at_unix_ms, 7);
    }
    #[test]
    fn a_space_wide_hold_view_says_so() {
        let h = LegalHold {
            namespace_id: 1,
            space_id_bytes: [1; 16],
            covers: HoldScope::Space,
            set_by: "operator".into(),
            set_at_unix_ms: 7,
            reason: "litigation".into(),
        };
        assert_eq!(HoldView::of(&h).covers, "the whole space");
    }
    #[test]
    fn a_refused_reply_names_every_hold_and_says_nothing_was_applied() {
        let h = |n| LegalHold {
            namespace_id: 1,
            space_id_bytes: [n; 16],
            covers: HoldScope::Space,
            set_by: "op".into(),
            set_at_unix_ms: 1,
            reason: "refused".into(),
        };
        let json = serde_json::to_string(&RefusedReply {
            error: "legal_hold",
            detail: "refused",
            holds: vec![HoldView::of(&h(1)), HoldView::of(&h(2))],
        })
        .unwrap();
        assert!(json.contains("010101") && json.contains("020202") && json.contains("refused"));
    }
    #[test]
    fn an_erase_reply_carries_the_not_reached_count_and_the_receipt_text() {
        let r = EraseReply {
            namespace: "n".into(),
            subject_hex: "01".into(),
            spaces: vec![],
            receipt_seq: 1,
            keys_destroyed: 1,
            mentions_removed: 0,
            entity_rows_orphaned: 0,
            relation_rows_removed: 0,
            relation_rows_unattributed: 0,
            memory_rows_unnamed: 0,
            statement_rows_unnamed: 0,
            properties_dropped: 0,
            citations_dropped: 0,
            dedup_entries_dropped: 0,
            aids_dropped: 0,
            not_reached_count: brain_metadata::erasure_receipt::NOT_REACHED.len() as u32,
            receipt: "receipt".into(),
            holds_arrived_too_late: vec![],
            errors: vec![],
        };
        let json = serde_json::to_string(&r).unwrap();
        assert!(json.contains("receipt") && json.contains("not_reached_count"));
    }
    #[test]
    fn a_folded_report_sums_the_memory_rows_it_unnamed() {
        let mut c = ErasureCounts::default();
        let a = LiveStoreReport {
            memories_unnamed: 2,
            ..LiveStoreReport::default()
        };
        let b = LiveStoreReport {
            memories_unnamed: 3,
            ..LiveStoreReport::default()
        };
        fold(&mut c, &a);
        fold(&mut c, &b);
        assert_eq!(c.memory_rows_unnamed, 5);
    }
    #[test]
    fn a_folded_report_sums_the_statement_rows_it_unnamed() {
        let mut c = ErasureCounts::default();
        let a = LiveStoreReport {
            statements_unnamed: 4,
            ..LiveStoreReport::default()
        };
        let b = LiveStoreReport {
            statements_unnamed: 1,
            ..LiveStoreReport::default()
        };
        fold(&mut c, &a);
        fold(&mut c, &b);
        assert_eq!(c.statement_rows_unnamed, 5);
    }
}
