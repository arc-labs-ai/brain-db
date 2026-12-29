//! §9a's erasure and §8's legal hold, as admin operations. Four routes:
//! `POST /v1/erasure`, and `GET` / `POST` / `DELETE /v1/legal-holds`.
//!
//! This is deliberately not a wire request. An erasure is an operator action
//! against a subject, not something a data-plane key asks for, and the admin
//! listener's operator secret is the `ADMIN` gate §8 requires of a hold. The
//! listener is loopback in the shipped config.
//!
//! The order is the guarantee: hold, then each space's erasure, then the
//! receipt. The hold is consulted across every active space of the namespace
//! before anything is erased, so a hold refuses the whole request and nothing
//! is applied. Each space's erasure runs in that space's generation and its
//! lane consults the hold again: a hold that arrives mid-run preserves the
//! space it covers, which is reported and left out of the receipt. The
//! receipt carries the full not-reached column. A space reaches the receipt
//! after its subject sweep and durable retirement of its derived IVF files.
//! `phase2_deadline_hours` is required and never defaulted. `set_by` is
//! attribution supplied by the operator, not authentication.
//!
//! The generations and their key custody live on the shard executor, so this
//! handler reaches them through [`SubjectEraser`]. A deployment without one answers
//! `503 Service Unavailable` rather than reporting success.

use std::fmt::Write as _;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use brain_http::body::{read_to_bytes, ResponseBody, MAX_BODY_BYTES};
use brain_http::problem::RequestProblem;
use brain_metadata::erasure_receipt::{
    EndpointRetention, ErasureCounts, ReceiptDraft, ReceiptKind, ReceiptSubject, SignedReceipt,
};
use brain_metadata::legal_hold::{HoldScope, LegalHold};
use brain_metadata::SubjectId;
use bytes::Bytes;
use http::{Request, Response, StatusCode};
use hyper::body::{Body, Incoming};
use serde::{
    de::{value::StrDeserializer, IgnoredAny},
    Deserialize, Deserializer, Serialize,
};
use serde_json::Value;
use tracing::warn;

use crate::admin::router::OperatorRequestId;
use crate::admin::util::{error_response, json_response};
use crate::admin::AdminState;
use crate::shard::SpaceSubjectEraseOutcome;

/// What the erasure and legal-hold operations need from the shard that owns
/// the row store and the keystore.
pub trait SubjectEraser: Send + Sync {
    /// The namespace's active spaces, before deriving space-scoped subject ids.
    fn active_spaces(&self, namespace: &str) -> Result<Vec<[u8; 16]>, EraseError>;

    /// Active spaces that may hold this subject, restricted to the given
    /// space when the id was derived for that space.
    ///
    /// # Errors
    /// [`EraseError::UnknownNamespace`] for a namespace this engine does not
    /// hold; [`EraseError::Failed`] when the placements cannot be read.
    fn spaces_holding(
        &self,
        namespace: &str,
        subject: SubjectId,
        space: Option<[u8; 16]>,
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

    /// Erase the subject from one space's generation: destroy its payload
    /// key and every wrapping beneath it with signed records, then remove its
    /// memories and their attributions. A repeat destroys nothing more.
    ///
    /// [`SpaceSubjectEraseOutcome::NotFound`] when the space is no longer
    /// held, as after a delete that raced the erasure.
    ///
    /// # Errors
    /// [`EraseError::Held`] when a hold covers the subject in the space and
    /// nothing was changed; [`EraseError::Failed`] otherwise.
    fn erase_in_space<'a>(
        &'a self,
        namespace: &'a str,
        space: [u8; 16],
        subject: SubjectId,
    ) -> Pin<Box<dyn Future<Output = Result<SpaceSubjectEraseOutcome, EraseError>> + Send + 'a>>;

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

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EraseBody {
    namespace: String,
    subject: EraseSubject,
    phase2_deadline_hours: u64,
    #[serde(default)]
    endpoints: Option<Vec<EndpointBody>>,
}
impl EraseBody {
    const NAMESPACE_FIELD: &str = "namespace";
    const SUBJECT_FIELD: &str = "subject";
    const DEADLINE_FIELD: &str = "phase2_deadline_hours";
    const ENDPOINTS_FIELD: &str = "endpoints";

    fn parse(body: &[u8]) -> Result<Self, RequestProblem<'static>> {
        if let Some(b'{') = body
            .iter()
            .copied()
            .find(|byte| !byte.is_ascii_whitespace())
        {
            if let Ok(parsed) = serde_json::from_slice(body) {
                return Ok(parsed);
            }
        }

        Err(EraseBodyDiagnosis::refusal(body))
    }
}

#[derive(Deserialize)]
struct EraseBodyDiagnosis {
    #[serde(default, deserialize_with = "present_value")]
    namespace: Option<Value>,
    subject: Option<Value>,
    #[serde(default, deserialize_with = "present_value")]
    phase2_deadline_hours: Option<Value>,
    endpoints: Option<Value>,
    #[serde(flatten)]
    unknown: serde_json::Map<String, Value>,
}

#[derive(Deserialize)]
#[serde(field_identifier, rename_all = "snake_case")]
enum UnknownEraseField {
    SubjectHex,
    #[serde(other)]
    Other,
}

#[derive(Deserialize)]
struct EraseSubjectDiagnosis {
    #[serde(default, deserialize_with = "present_value")]
    name: Option<Value>,
    #[serde(default, deserialize_with = "present_value")]
    hex: Option<Value>,
    #[serde(flatten)]
    unknown: serde_json::Map<String, Value>,
}

fn present_value<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<Value>, D::Error> {
    Value::deserialize(deserializer).map(Some)
}

impl EraseBodyDiagnosis {
    fn refusal(body: &[u8]) -> RequestProblem<'static> {
        let object = match serde_json::from_slice::<Value>(body) {
            Ok(object @ Value::Object(_)) => object,
            Ok(_) => return invalid_field("body", "must be a JSON object"),
            Err(_)
                if std::str::from_utf8(body).is_ok()
                    && serde_json::from_slice::<IgnoredAny>(body).is_ok() =>
            {
                return invalid_field("body", "contains an unsupported JSON value");
            }
            Err(_) => return RequestProblem::Malformed,
        };
        match Self::deserialize(object) {
            Ok(fields) => fields.problem(),
            Err(_) => invalid_field("body", "contains an unsupported JSON value"),
        }
    }

    fn problem(self) -> RequestProblem<'static> {
        if let Some((field, _)) = self.unknown.into_iter().next() {
            let identifier = StrDeserializer::<serde::de::value::Error>::new(&field);
            let message = if let Ok(UnknownEraseField::SubjectHex) =
                UnknownEraseField::deserialize(identifier)
            {
                "use subject.hex instead"
            } else {
                "is not a field of this request"
            };
            return RequestProblem::ValidationFailed {
                field: field.into(),
                code: "unknown",
                message,
            };
        }
        match self.namespace {
            None => return required_field(EraseBody::NAMESPACE_FIELD),
            Some(value) if !value.is_string() => {
                return invalid_field(EraseBody::NAMESPACE_FIELD, "must be a string");
            }
            Some(_) => {}
        }
        match self.phase2_deadline_hours {
            None => return required_field(EraseBody::DEADLINE_FIELD),
            Some(value) if value.as_u64().is_some_and(|hours| hours > 0) => {}
            Some(_) => return invalid_deadline(),
        }
        if let Err(problem) = EraseSubjectDiagnosis::validate(self.subject) {
            return problem;
        }
        if self
            .endpoints
            .is_some_and(|endpoints| Vec::<EndpointBody>::deserialize(endpoints).is_err())
        {
            return invalid_field(
                EraseBody::ENDPOINTS_FIELD,
                "must be an array of endpoint objects or null",
            );
        }
        invalid_field("body", "contains duplicate fields")
    }
}

impl EraseSubjectDiagnosis {
    fn validate(subject: Option<Value>) -> Result<(), RequestProblem<'static>> {
        let Some(object @ Value::Object(_)) = subject else {
            return Err(invalid_selector());
        };
        let subject = Self::deserialize(object).map_err(|_| invalid_selector())?;
        let (field, value) = match (subject.name, subject.hex) {
            (Some(name), None) if subject.unknown.is_empty() => (EraseSubject::NAME_FIELD, name),
            (None, Some(hex)) if subject.unknown.is_empty() => (EraseSubject::HEX_FIELD, hex),
            _ => return Err(invalid_selector()),
        };
        if !value.is_string() {
            return Err(invalid_field(field, "must be a string"));
        }
        Ok(())
    }
}

fn invalid_field(field: &'static str, message: &'static str) -> RequestProblem<'static> {
    RequestProblem::ValidationFailed {
        field: field.into(),
        code: "invalid",
        message,
    }
}

fn required_field(field: &'static str) -> RequestProblem<'static> {
    RequestProblem::ValidationFailed {
        field: field.into(),
        code: "required",
        message: "is required",
    }
}

fn invalid_selector() -> RequestProblem<'static> {
    invalid_field(
        EraseBody::SUBJECT_FIELD,
        "must contain exactly one of name or hex",
    )
}

fn invalid_deadline() -> RequestProblem<'static> {
    invalid_field(
        EraseBody::DEADLINE_FIELD,
        "must be a positive unsigned 64-bit integer",
    )
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum EraseSubject {
    Name(String),
    Hex(String),
}

enum SubjectSelector {
    Name(String),
    Id(SubjectId),
}

impl EraseSubject {
    const NAME_FIELD: &str = "subject.name";
    const HEX_FIELD: &str = "subject.hex";

    fn validate(self) -> Result<SubjectSelector, RequestProblem<'static>> {
        match self {
            Self::Name(name) => {
                SubjectId::validate_name(&name).map_err(|_| {
                    invalid_field(
                        Self::NAME_FIELD,
                        "must contain 1 to 256 printable ASCII bytes with no spaces",
                    )
                })?;
                Ok(SubjectSelector::Name(name))
            }
            Self::Hex(hex) => {
                let bytes = parse_16(&hex).map_err(|_| {
                    invalid_field(
                        Self::HEX_FIELD,
                        "must contain exactly 32 hexadecimal characters",
                    )
                })?;
                if bytes == [0; 16] {
                    return Err(invalid_field(
                        Self::HEX_FIELD,
                        "must identify a nonzero subject",
                    ));
                }
                Ok(SubjectSelector::Id(SubjectId::from_bytes(bytes)))
            }
        }
    }
}

impl SubjectSelector {
    fn resolve(
        self,
        eraser: &dyn SubjectEraser,
        namespace: &str,
    ) -> Result<Vec<([u8; 16], SubjectId)>, EraseError> {
        match self {
            // A raw id consults every active space: no index names the spaces
            // a subject has rows in. Each extra space costs a hold consult and
            // a destruction record for a key it never held, and a hold in an
            // unrelated space refuses the erasure.
            Self::Id(id) => Ok(eraser
                .spaces_holding(namespace, id, None)?
                .into_iter()
                .map(|space| (space, id))
                .collect()),
            Self::Name(name) => {
                let mut subjects = Vec::new();
                for space in eraser.active_spaces(namespace)? {
                    let id = SubjectId::derive_from_string(namespace, space.into(), &name)
                        .map_err(|error| EraseError::Failed {
                            stage: "subject derivation",
                            detail: error.to_string(),
                        })?;
                    if eraser
                        .spaces_holding(namespace, id, Some(space))?
                        .contains(&space)
                    {
                        subjects.push((space, id));
                    }
                }
                Ok(subjects)
            }
        }
    }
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
    subjects: Vec<ErasedSubjectView>,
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
    /// Holds placed after the erasure began. The spaces they cover were not
    /// erased and are absent from `spaces` and the receipt.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    holds_arrived_mid_run: Vec<HoldView>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    errors: Vec<String>,
}
#[derive(Debug, Serialize)]
struct ErasedSubjectView {
    space: String,
    subject_id: String,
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

/// `POST /v1/erasure` — the operator's erasure request: hold, then each
/// active space's erasure, then the receipt, in that order.
///
/// The body names the subject with exactly one of two selectors:
/// - `subject: {"name": ...}` is validated, derived once per active space with
///   `SubjectId::derive_from_string`, and erased in each space under that
///   space's own id. The name is never logged, written to the WAL, stored in
///   the receipt, or echoed in a reply or refusal; only the derived ids
///   travel past intake.
/// - `subject: {"hex": ...}` is one raw 16-byte id, applied unchanged in every
///   active space. The all-zero id is refused.
///
/// Both forms, neither form, or any other key is refused with `422`. The
/// reply's `subjects` lists the `{space, subject_id}` pairs that were erased.
///
/// The hold is consulted across **every** active space of the namespace
/// before anything is erased. A hold refuses the whole request and nothing is
/// applied; the response names every hold, its scope and who set it. A hold
/// that arrives after the first space was erased preserves the space it
/// covers: that space is left out of `subjects`, `spaces` and the receipt,
/// and the hold is reported in `holds_arrived_mid_run` with the response at
/// `207`. A space
/// deleted during the run is left out with nothing to erase.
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
    let (parts, body) = req.into_parts();
    let path = parts.uri.path();
    let request_id = parts
        .extensions
        .get::<OperatorRequestId>()
        .expect("the operator gate correlates erasure requests")
        .as_str();
    let body = match read_bounded_body(body).await {
        Ok(b) => b,
        Err(e @ brain_http::Error::BodyTooLarge { .. }) => return Ok(map_body_error(e)),
        Err(_) => return Ok(RequestProblem::Malformed.response(path, request_id)),
    };
    Ok(erase_body(body, eraser, path, request_id).await)
}

async fn erase_body(
    body: Bytes,
    eraser: &dyn SubjectEraser,
    path: &str,
    request_id: &str,
) -> Response<ResponseBody> {
    let parsed = match EraseBody::parse(&body) {
        Ok(parsed) => parsed,
        Err(problem) => return problem.response(path, request_id),
    };
    drop(body);
    let selector = match parsed.subject.validate() {
        Ok(selector) => selector,
        Err(problem) => return problem.response(path, request_id),
    };
    if parsed.phase2_deadline_hours == 0 {
        return invalid_deadline().response(path, request_id);
    }
    let subjects = match selector.resolve(eraser, &parsed.namespace) {
        Ok(v) => v,
        Err(EraseError::UnknownNamespace) => {
            return error_response(StatusCode::NOT_FOUND, "unknown namespace\n")
        }
        Err(e) => return error_response(StatusCode::INTERNAL_SERVER_ERROR, &format!("{e}\n")),
    };
    if subjects.is_empty() {
        return error_response(
            StatusCode::NOT_FOUND,
            "this namespace has no active space\n",
        );
    }
    let mut all_holds = Vec::new();
    // Every space is consulted before the first erasure, so a hold anywhere
    // refuses the request with nothing applied.
    for &(space, subject) in &subjects {
        match eraser.holds_covering(&parsed.namespace, space, subject) {
            Ok(mut holds) => all_holds.append(&mut holds),
            Err(e) => return error_response(StatusCode::INTERNAL_SERVER_ERROR, &format!("{e}\n")),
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
    for (space, subject) in subjects {
        match eraser
            .erase_in_space(&parsed.namespace, space, subject)
            .await
        {
            Ok(SpaceSubjectEraseOutcome::Erased(erasure)) => {
                let data_key = erasure.data_key();
                destroyed_key_ids.push(data_key.key_id());
                destruction_seqs.push(data_key.seq());
                add_counts(&mut counts, &erasure.counts());
                covered.push(ReceiptSubject::new(space, subject.to_bytes()));
            }
            Ok(SpaceSubjectEraseOutcome::NotFound) => {}
            Err(EraseError::Held(hold)) if covered.is_empty() => return refused(vec![hold]),
            Err(EraseError::Held(hold)) => {
                warn!(space = %hex32(&space), "legal hold arrived mid-run; space preserved");
                late.push(HoldView::of(&hold));
            }
            Err(e) => errors.push(format!("space {}: {e}", hex32(&space))),
        }
    }
    if covered.is_empty() {
        if errors.is_empty() {
            return error_response(
                StatusCode::NOT_FOUND,
                "every space of this namespace was deleted during the erasure\n",
            );
        }
        return error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("erasure reached no space; errors: {}\n", errors.join("; ")),
        );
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
        subjects: covered,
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
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("keys are destroyed and the receipt could not be recorded: {e}\n"),
            )
        }
    };
    let reply = EraseReply {
        namespace: parsed.namespace,
        subjects: signed
            .receipt
            .subjects
            .iter()
            .map(|subject| ErasedSubjectView {
                space: hex32(&subject.space()),
                subject_id: hex32(&subject.subject_id()),
            })
            .collect(),
        spaces: signed
            .receipt
            .subjects
            .iter()
            .map(|subject| hex32(&subject.space()))
            .collect(),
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
        holds_arrived_mid_run: late,
        errors,
    };
    let status = if reply.holds_arrived_mid_run.is_empty() && reply.errors.is_empty() {
        StatusCode::OK
    } else {
        StatusCode::MULTI_STATUS
    };
    match serde_json::to_string(&reply) {
        Ok(body) => json_response(status, body),
        Err(error) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("erasure reply could not be rendered: {error}"),
        ),
    }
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

fn refused(holds: Vec<LegalHold>) -> Response<ResponseBody> {
    let body = RefusedReply { error: "legal_hold", detail: "a legal hold covers this subject: the erasure is refused, not queued, and nothing was applied", holds: holds.iter().map(HoldView::of).collect() };
    match serde_json::to_string(&body) {
        Ok(body) => json_response(StatusCode::CONFLICT, body),
        Err(error) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("hold refusal could not be rendered: {error}"),
        ),
    }
}

/// Add one space's erasure counts to the request's total.
fn add_counts(total: &mut ErasureCounts, space: &ErasureCounts) {
    total.keys_destroyed += space.keys_destroyed;
    total.mentions_removed += space.mentions_removed;
    total.entity_rows_orphaned += space.entity_rows_orphaned;
    total.relation_rows_removed += space.relation_rows_removed;
    total.relation_rows_unattributed += space.relation_rows_unattributed;
    total.memory_rows_unnamed += space.memory_rows_unnamed;
    total.statement_rows_unnamed += space.statement_rows_unnamed;
    total.properties_dropped += space.properties_dropped;
    total.citations_dropped += space.citations_dropped;
    total.dedup_entries_dropped += space.dedup_entries_dropped;
    total.aids_dropped += space.aids_dropped;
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
    mod erasure_hold_during_run;
    use super::*;

    use brain_storage::wal::payload::SpaceSubjectErasePayload;
    use serde_json::json;
    use tracing::instrument::WithSubscriber;

    use crate::admin::subject_eraser::tests::{Fixture, NAMESPACE};

    const NAME: &str = "erasure-private-name-canary@example.test";

    #[derive(Clone, Default)]
    struct TraceCapture(Arc<std::sync::Mutex<Vec<u8>>>);

    impl std::io::Write for TraceCapture {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn erasure_test_body(fields: Value) -> Value {
        let mut body = json!({
            "namespace": NAMESPACE,
            "phase2_deadline_hours": 24,
        });
        body.as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        body
    }

    async fn erasure_with_trace(fixture: &Fixture, body: Value) -> (StatusCode, Bytes, Vec<u8>) {
        let input = Bytes::from(serde_json::to_vec(&body).unwrap());
        let capture = TraceCapture::default();
        let writer = capture.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::TRACE)
            .with_ansi(false)
            .with_writer(move || writer.clone())
            .finish();
        let response = async {
            tracing::trace!("erasure test capture active");
            erase_body(input, fixture.eraser(), "/v1/erasure", "test-request").await
        }
        .with_subscriber(subscriber)
        .await;
        let status = response.status();
        let body = read_to_bytes(response.into_body(), MAX_BODY_BYTES)
            .await
            .unwrap();
        let log = capture.0.lock().unwrap().clone();
        assert!(String::from_utf8_lossy(&log).contains("erasure test capture active"));
        (status, body, log)
    }

    fn assert_absent(bytes: &[u8], name: &str) {
        assert!(!bytes
            .windows(name.len())
            .any(|window| window == name.as_bytes()));
    }

    #[tokio::test]
    async fn erasure_by_name_reaches_each_space_under_its_own_id() {
        let fixture = Fixture::spawn();
        let first = fixture.create("first").await;
        let second = fixture.create("second").await;
        let first_id = SubjectId::derive_from_string(NAMESPACE, first.into(), NAME).unwrap();
        let second_id = SubjectId::derive_from_string(NAMESPACE, second.into(), NAME).unwrap();
        assert_ne!(first_id, second_id);
        fixture.seed("first", first_id).await;
        fixture.seed("second", second_id).await;

        let (status, body, _) = erasure_with_trace(
            &fixture,
            erasure_test_body(json!({"subject": {"name": NAME}})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
        let reply: Value = serde_json::from_slice(&body).unwrap();
        let mut actual = fixture.first_receipt().receipt.subjects;
        let mut expected = vec![
            ReceiptSubject::new(first, first_id.to_bytes()),
            ReceiptSubject::new(second, second_id.to_bytes()),
        ];
        actual.sort_unstable_by_key(|subject| subject.space());
        expected.sort_unstable_by_key(|subject| subject.space());
        assert_eq!(actual, expected);
        assert_eq!(reply["subjects"].as_array().unwrap().len(), 2);
        let mut wal: Vec<_> = fixture
            .erasure_records()
            .iter()
            .map(|record| {
                let payload = SpaceSubjectErasePayload::from_wal_record(record).unwrap();
                ReceiptSubject::new(
                    payload.identity().space().into(),
                    payload.subject().to_bytes(),
                )
            })
            .collect();
        wal.sort_unstable_by_key(|subject| subject.space());
        assert_eq!(wal, expected);
        for (space, id) in [(first, first_id), (second, second_id)] {
            assert!(!fixture.erase(space, id).await.key_was_live());
        }
        fixture.join().await;
    }

    #[tokio::test]
    async fn erasure_name_is_never_persisted_or_logged() {
        let fixture = Fixture::spawn();
        let space = fixture.create("privacy").await;
        let id = SubjectId::derive_from_string(NAMESPACE, space.into(), NAME).unwrap();
        fixture.seed("privacy", id).await;

        let (status, body, log) = erasure_with_trace(
            &fixture,
            erasure_test_body(json!({"subject": {"name": NAME}})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
        assert_absent(&body, NAME);
        assert_absent(&log, NAME);
        assert_eq!(
            fixture.first_receipt().receipt.subjects,
            [ReceiptSubject::new(space, id.to_bytes())]
        );
        let receipt_bytes = std::fs::read(fixture.receipt_path()).unwrap();
        assert!(receipt_bytes
            .windows(16)
            .any(|window| window == id.to_bytes()));
        assert_absent(&receipt_bytes, NAME);
        let records = fixture.erasure_records();
        assert_eq!(records.len(), 1);
        assert_absent(&records[0].encode(), NAME);
        fixture.join().await;
    }

    #[tokio::test]
    async fn erasure_by_hex_uses_the_supplied_id() {
        let fixture = Fixture::spawn();
        let space = fixture.create("hex").await;
        let id = SubjectId::from_bytes([0x42; 16]);
        fixture.seed("hex", id).await;

        let (status, body, _) = erasure_with_trace(
            &fixture,
            erasure_test_body(json!({"subject": {"hex": hex32(&id.to_bytes())}})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
        assert_eq!(
            fixture.first_receipt().receipt.subjects,
            [ReceiptSubject::new(space, id.to_bytes())]
        );
        assert!(!fixture.erase(space, id).await.key_was_live());
        fixture.join().await;
    }

    #[tokio::test]
    async fn erasure_refuses_invalid_subject() {
        let fixture = Fixture::spawn();
        let space = fixture.create("validation").await;
        let subject = SubjectId::derive_from_string(NAMESPACE, space.into(), NAME).unwrap();
        fixture.seed("validation", subject).await;
        for hours in [9_007_199_254_740_993, u64::MAX] {
            let body = format!(
                r#"{{"namespace":"{NAMESPACE}","subject":{{"name":"{NAME}"}},"phase2_deadline_hours":{hours}}}"#
            );
            assert_eq!(
                EraseBody::parse(body.as_bytes())
                    .map(|body| body.phase2_deadline_hours)
                    .expect("valid wide deadline"),
                hours
            );
        }
        let too_long = NAME.repeat(SubjectId::MAX_NAME_BYTES / NAME.len() + 1);
        for (fields, field, code) in [
            (json!({"subject": {"name": ""}}), "subject.name", "invalid"),
            (
                json!({"subject": {"name": too_long}}),
                "subject.name",
                "invalid",
            ),
            (
                json!({"subject": {"name": format!("{NAME} é")}}),
                "subject.name",
                "invalid",
            ),
            (
                json!({"subject": {"hex": "invalid"}}),
                "subject.hex",
                "invalid",
            ),
            (
                json!({"subject": {"hex": "z".repeat(32)}}),
                "subject.hex",
                "invalid",
            ),
            (
                json!({"subject": {"hex": "0".repeat(32)}}),
                "subject.hex",
                "invalid",
            ),
            (
                json!({"subject": {"name": NAME, "hex": "1".repeat(32)}}),
                "subject",
                "invalid",
            ),
            (json!({"subject": {}}), "subject", "invalid"),
            (json!({"subject": null}), "subject", "invalid"),
            (
                json!({"subject": {"name": null}}),
                "subject.name",
                "invalid",
            ),
            (
                json!({"subject_hex": "1".repeat(32)}),
                "subject_hex",
                "unknown",
            ),
            (
                json!({"subject": {"name": NAME}, "subject_hex": "1".repeat(32)}),
                "subject_hex",
                "unknown",
            ),
            (json!({}), "subject", "invalid"),
            (
                json!({"subject": {"name": NAME}, "phase2_deadline_hours": 0}),
                "phase2_deadline_hours",
                "invalid",
            ),
            (json!({"subject": {"name": NAME}}), "namespace", "required"),
            (
                json!({"subject": {"name": NAME}}),
                "phase2_deadline_hours",
                "required",
            ),
            (
                json!({"subject": {"name": NAME}, "extra\"\\\n": NAME, "later": 1}),
                "extra\"\\\n",
                "unknown",
            ),
        ] {
            let mut body = erasure_test_body(fields);
            if code == "required" {
                assert!(body.as_object_mut().unwrap().remove(field).is_some());
            }
            let (status, body, log) = erasure_with_trace(&fixture, body).await;
            assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
            let problem: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(problem["status"], 422);
            assert_eq!(problem["code"], "validation.failed");
            assert_eq!(problem["instance"], "/v1/erasure");
            assert_eq!(problem["trace_id"], "test-request");
            let errors = problem["errors"].as_array().unwrap();
            assert_eq!(errors.len(), 1);
            assert_eq!(errors[0]["field"], field);
            assert_eq!(errors[0]["code"], code);
            match (code, field) {
                ("required", _) => assert_eq!(errors[0]["message"], "is required"),
                ("unknown", "subject_hex") => {
                    assert_eq!(errors[0]["message"], "use subject.hex instead");
                }
                ("unknown", _) => {
                    assert_eq!(errors[0]["message"], "is not a field of this request");
                }
                _ => {}
            }
            assert_absent(&body, NAME);
            assert_absent(&log, NAME);
        }
        assert!(fixture.erasure_records().is_empty());
        assert!(!fixture.receipt_path().try_exists().unwrap());
        fixture.join().await;
    }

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
            subjects: vec![],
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
            holds_arrived_mid_run: vec![],
            errors: vec![],
        };
        let json = serde_json::to_string(&r).unwrap();
        assert!(json.contains("receipt") && json.contains("not_reached_count"));
    }
    #[test]
    fn added_counts_sum_every_column_across_spaces() {
        let space = ErasureCounts {
            keys_destroyed: 1,
            mentions_removed: 2,
            entity_rows_orphaned: 3,
            relation_rows_removed: 4,
            relation_rows_unattributed: 5,
            memory_rows_unnamed: 6,
            statement_rows_unnamed: 7,
            properties_dropped: 8,
            citations_dropped: 9,
            dedup_entries_dropped: 10,
            aids_dropped: 11,
        };
        let mut total = ErasureCounts::default();
        add_counts(&mut total, &space);
        add_counts(&mut total, &space);
        assert_eq!(
            total,
            ErasureCounts {
                keys_destroyed: 2,
                mentions_removed: 4,
                entity_rows_orphaned: 6,
                relation_rows_removed: 8,
                relation_rows_unattributed: 10,
                memory_rows_unnamed: 12,
                statement_rows_unnamed: 14,
                properties_dropped: 16,
                citations_dropped: 18,
                dedup_entries_dropped: 20,
                aids_dropped: 22,
            }
        );
    }
}
