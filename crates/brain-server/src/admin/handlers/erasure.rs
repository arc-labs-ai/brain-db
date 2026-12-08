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
use std::future::Future;
use std::pin::Pin;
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

use crate::admin::util::{error_response, json_response};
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
    /// The store driver attempts live memory, HyPE and orphaned-entity
    /// tombstones before the future resolves. Eviction failures are logged
    /// and counted without failing phase 1; vectors remain until index rebuild.
    ///
    /// # Errors
    /// [`EraseError::Held`] when this space's own gate refused on a hold and
    /// nothing was recorded, destroyed or swept; [`EraseError::Failed`]
    /// otherwise.
    fn phase1<'a>(
        &'a self,
        namespace: &'a str,
        space: [u8; 16],
        subject: SubjectId,
        at_unix_ms: u64,
    ) -> Pin<Box<dyn Future<Output = Result<Phase1Report, EraseError>> + Send + 'a>>;

    /// The live-store half alone, against a destruction that has already
    /// happened. The resume path, and the path a space whose hold arrived
    /// after the record is swept through.
    ///
    /// It consults no hold: a recorded destruction is the licence, and a hold
    /// that arrives after it has nothing left to preserve.
    /// The future waits for the live-store sweep and attempts index eviction
    /// before returning.
    ///
    /// # Errors
    /// [`EraseError::Failed`] when no destruction licenses the sweep, or the
    /// store refused it.
    fn phase1_live_store<'a>(
        &'a self,
        namespace: &'a str,
        space: [u8; 16],
        subject: SubjectId,
    ) -> Pin<Box<dyn Future<Output = Result<LiveStoreReport, EraseError>> + Send + 'a>>;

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
    /// [`EraseError::SpaceRetiring`] when the space is being deleted, or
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
}

/// Why an erasure or a hold operation could not proceed.
#[derive(Debug)]
pub enum EraseError {
    Held(LegalHold),
    UnknownNamespace,
    /// The space is being deleted, so no hold can be placed on it.
    SpaceRetiring,
    Failed {
        stage: &'static str,
        detail: String,
    },
}

impl std::fmt::Display for EraseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Held(hold) => write!(f, "{hold}"),
            Self::UnknownNamespace => f.write_str("unknown namespace"),
            Self::SpaceRetiring => f.write_str("space is being deleted"),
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

const HOLD_SET_BY_MAX_BYTES: usize = 256;
const HOLD_REASON_MAX_BYTES: usize = 4096;

#[derive(Debug, Deserialize)]
struct HoldBody {
    namespace: String,
    space_hex: String,
    #[serde(default)]
    subject_hex: Option<String>,
    set_by: String,
    reason: String,
}

#[derive(Debug)]
enum HoldBodyRefused {
    Malformed,
    SetByTooLong { max: usize },
    ReasonTooLong { max: usize },
    MissingSetterOrReason,
}

impl HoldBodyRefused {
    fn into_response(self) -> Response<ResponseBody> {
        let message = match self {
            Self::Malformed => {
                "invalid JSON body: expected namespace, space_hex, optional subject_hex, \
                 set_by and reason\n"
                    .to_owned()
            }
            Self::SetByTooLong { max } => format!("set_by must be at most {max} bytes\n"),
            Self::ReasonTooLong { max } => format!("reason must be at most {max} bytes\n"),
            Self::MissingSetterOrReason => {
                "a hold with no setter or no obligation records neither of the two things §8 \
                 requires of it\n"
                    .to_owned()
            }
        };
        error_response(StatusCode::BAD_REQUEST, &message)
    }
}

impl HoldBody {
    fn parse(body: &[u8]) -> Result<Self, HoldBodyRefused> {
        let parsed: Self = serde_json::from_slice(body).map_err(|_| HoldBodyRefused::Malformed)?;
        if parsed.set_by.len() > HOLD_SET_BY_MAX_BYTES {
            return Err(HoldBodyRefused::SetByTooLong {
                max: HOLD_SET_BY_MAX_BYTES,
            });
        }
        if parsed.reason.len() > HOLD_REASON_MAX_BYTES {
            return Err(HoldBodyRefused::ReasonTooLong {
                max: HOLD_REASON_MAX_BYTES,
            });
        }
        if parsed.set_by.is_empty() || parsed.reason.is_empty() {
            return Err(HoldBodyRefused::MissingSetterOrReason);
        }
        Ok(parsed)
    }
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
struct HoldConflictReply {
    error: &'static str,
    detail: &'static str,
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
    let parsed: EraseBody = match serde_json::from_slice(&body) { Ok(v) => v, Err(_) => return Ok(error_response(StatusCode::BAD_REQUEST, "invalid JSON body: expected namespace, subject_hex, phase2_deadline_hours and optional endpoints\n")) };
    let subject_bytes = match parse_16(&parsed.subject_hex) {
        Ok(v) => v,
        Err(e) => return Ok(error_response(StatusCode::BAD_REQUEST, &e)),
    };
    if subject_bytes == [0; 16] {
        return Ok(error_response(StatusCode::BAD_REQUEST, "the all-zero subject names the knowledge base, which has no contributing end user and which no erasure reaches\n"));
    }
    if parsed.phase2_deadline_hours == 0 {
        return Ok(error_response(
            StatusCode::BAD_REQUEST,
            "phase2_deadline_hours of zero is a deadline that cannot be met\n",
        ));
    }
    let subject = SubjectId::from_bytes(subject_bytes);
    let spaces = match eraser.spaces_holding(&parsed.namespace, subject) {
        Ok(v) => v,
        Err(EraseError::UnknownNamespace) => {
            return Ok(error_response(StatusCode::NOT_FOUND, "unknown namespace\n"))
        }
        Err(e) => {
            return Ok(error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("{e}\n"),
            ))
        }
    };
    if spaces.is_empty() {
        return Ok(error_response(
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
                return Ok(error_response(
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
        match eraser.phase1(&parsed.namespace, space, subject, now).await {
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
                match eraser
                    .phase1_live_store(&parsed.namespace, space, subject)
                    .await
                {
                    Ok(report) => fold(&mut counts, &report),
                    Err(e) => errors.push(format!("space {} live-store sweep: {e}", hex32(&space))),
                }
            }
            Err(e) => errors.push(format!("space {}: {e}", hex32(&space))),
        }
    }
    if !any_destroyed {
        return Ok(error_response(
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
            return Ok(error_response(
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

/// `GET /v1/legal-holds?namespace=&space=` — every hold in one space,
/// broadest first. Both parameters are required: a hold is scoped to a
/// `(namespace, space)` and there is no listing across spaces.
/// An unknown namespace returns 404.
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
            return Ok(error_response(
                StatusCode::BAD_REQUEST,
                "missing or malformed namespace\n",
            ))
        }
    };
    let space = match query_param(query, "space").and_then(|v| parse_16(&v).ok()) {
        Some(v) if v != [0; 16] => v,
        _ => {
            return Ok(error_response(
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
        Err(e) => Ok(map_hold_error(e)),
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
/// Empty fields, a setter over 256 bytes, or a reason over 4096 bytes
/// return 400. An unknown namespace returns 404. A space that is being
/// deleted returns 409 `space_retiring` with nothing written.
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
    let parsed = match HoldBody::parse(&body) {
        Ok(parsed) => parsed,
        Err(failure) => return Ok(failure.into_response()),
    };
    let space = match parse_16(&parsed.space_hex) {
        Ok(v) if v != [0; 16] => v,
        _ => {
            return Ok(error_response(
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
                return Ok(error_response(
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
        Err(e) => Ok(map_hold_error(e)),
    }
}

/// `DELETE /v1/legal-holds?namespace=&space=&subject=` — release a hold.
/// Omitting `subject` releases the space-wide hold.
///
/// Releasing an absent hold in a known namespace returns `200 {"released":false}`.
/// An unknown namespace returns 404.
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
            return Ok(error_response(
                StatusCode::BAD_REQUEST,
                "missing or malformed namespace\n",
            ))
        }
    };
    let space = match query_param(query, "space").and_then(|v| parse_16(&v).ok()) {
        Some(v) if v != [0; 16] => v,
        _ => {
            return Ok(error_response(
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
                return Ok(error_response(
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
        Err(e) => Ok(map_hold_error(e)),
    }
}

fn map_hold_error(error: EraseError) -> Response<ResponseBody> {
    match error {
        EraseError::UnknownNamespace => {
            error_response(StatusCode::NOT_FOUND, "unknown namespace\n")
        }
        EraseError::SpaceRetiring => json_response(
            StatusCode::CONFLICT,
            serde_json::to_string(&HoldConflictReply {
                error: "space_retiring",
                detail: "the space is being deleted: no hold can be placed on it, and nothing \
                         was written",
            })
            .unwrap_or_else(|_| "{}".into()),
        ),
        error => error_response(StatusCode::INTERNAL_SERVER_ERROR, &format!("{error}\n")),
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
        brain_http::Error::BodyTooLarge { limit, .. } => error_response(
            StatusCode::PAYLOAD_TOO_LARGE,
            &format!("request body exceeds {limit} bytes\n"),
        ),
        _ => error_response(StatusCode::BAD_REQUEST, "failed to read request body\n"),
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
    error_response(
        StatusCode::SERVICE_UNAVAILABLE,
        "no erasure driver is wired: this deployment cannot record a destruction, \
         and an erasure it cannot honour must not be offered",
    )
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

    fn hold_body_json(set_by: &str, reason: &str) -> Vec<u8> {
        serde_json::to_vec(&serde_json::json!({
            "namespace": "example",
            "space_hex": hex32(&[1; 16]),
            "set_by": set_by,
            "reason": reason,
        }))
        .unwrap()
    }

    #[test]
    fn hold_set_by_accepts_256_bytes_and_rejects_257() {
        let at_cap = "é".repeat(128);
        assert!(HoldBody::parse(&hold_body_json(&at_cap, "litigation")).is_ok());
        let over_cap = format!("{at_cap}x");
        let error = HoldBody::parse(&hold_body_json(&over_cap, "litigation")).unwrap_err();
        assert!(matches!(error, HoldBodyRefused::SetByTooLong { max: 256 }));
    }

    #[test]
    fn hold_reason_accepts_4096_bytes_and_rejects_4097() {
        let at_cap = "é".repeat(2048);
        assert!(HoldBody::parse(&hold_body_json("operator", &at_cap)).is_ok());
        let over_cap = format!("{at_cap}x");
        let error = HoldBody::parse(&hold_body_json("operator", &over_cap)).unwrap_err();
        assert!(matches!(
            error,
            HoldBodyRefused::ReasonTooLong { max: 4096 }
        ));
    }

    #[test]
    fn hold_body_rejects_invalid_json_and_empty_fields() {
        assert!(matches!(
            HoldBody::parse(b"{"),
            Err(HoldBodyRefused::Malformed)
        ));
        assert!(matches!(
            HoldBody::parse(&hold_body_json("", "litigation")),
            Err(HoldBodyRefused::MissingSetterOrReason)
        ));
        assert!(matches!(
            HoldBody::parse(&hold_body_json("operator", "")),
            Err(HoldBodyRefused::MissingSetterOrReason)
        ));
    }

    #[tokio::test]
    async fn hold_body_refused_renders_400_with_same_text() {
        let cases = [
            (
                HoldBodyRefused::Malformed,
                "invalid JSON body: expected namespace, space_hex, optional subject_hex, \
                 set_by and reason",
            ),
            (
                HoldBodyRefused::SetByTooLong { max: 256 },
                "set_by must be at most 256 bytes",
            ),
            (
                HoldBodyRefused::ReasonTooLong { max: 4096 },
                "reason must be at most 4096 bytes",
            ),
            (
                HoldBodyRefused::MissingSetterOrReason,
                "a hold with no setter or no obligation records neither of the two things §8 \
                 requires of it",
            ),
        ];
        for (failure, expected) in cases {
            let response = failure.into_response();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            let body = read_to_bytes(response.into_body(), MAX_BODY_BYTES)
                .await
                .unwrap();
            let expected_body = format!(
                "{{\"type\":\"about:blank\",\"title\":\"Bad Request\",\"status\":400,\
                 \"detail\":\"{expected}\"}}\n"
            );
            assert_eq!(body.as_ref(), expected_body.as_bytes());
        }
    }

    #[test]
    fn hold_errors_map_unknown_namespace_to_404_and_failed_to_500() {
        assert_eq!(
            map_hold_error(EraseError::UnknownNamespace).status(),
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            map_hold_error(EraseError::Failed {
                stage: "store",
                detail: "write failed".into(),
            })
            .status(),
            StatusCode::INTERNAL_SERVER_ERROR
        );
    }

    #[tokio::test]
    async fn a_hold_on_a_retiring_space_answers_409_space_retiring() {
        let response = map_hold_error(EraseError::SpaceRetiring);
        assert_eq!(response.status(), StatusCode::CONFLICT);
        let body = read_to_bytes(response.into_body(), MAX_BODY_BYTES)
            .await
            .unwrap();
        let reply: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(reply["error"], "space_retiring");
        assert_eq!(
            reply["detail"],
            "the space is being deleted: no hold can be placed on it, and nothing was written"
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
