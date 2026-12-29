//! `POST /v1/admin/namespaces/{namespace}/custody/re-anchor` accepts
//! `{"replica": "spaces"|"registry-spaces"|"entity", "attest_head": <u64>}`.
//! The operator attests the keystore's recorded head. The new log starts with
//! a signed attestation record, and the 200 response says "attested, not proven".
//! The response also reports `quarantine` (`lifted` | `held` | `none`) and
//! `held_replayed`. A `held` result means another replica is still lost or the
//! lift failed and was logged. A present replica in a quarantined namespace
//! retries the lift. That response contains only `namespace`, `replica`,
//! `quarantine`, and `held_replayed`. A present replica in a healthy namespace
//! returns a conflict.
//!
//! - 400 `custody.invalid_body` for an invalid request body.
//! - 404 `custody.route_unknown`, `custody.namespace_unknown`, or `custody.keystore_absent`.
//! - 409 `custody.replica_present` or `custody.attestation_mismatch` with `applied_through` on mismatch.
//! - 500 `custody.reanchor_failed` for a re-anchor fault.
//! - 503 `custody.unavailable` when no driver is wired.

use std::sync::Arc;

use brain_http::body::{read_to_bytes, ResponseBody, MAX_BODY_BYTES};
use brain_http::problem::problem_with;
use brain_storage::namespace_catalog::NamespaceUuid;
use http::{Request, Response, StatusCode};
use hyper::body::Incoming;
use serde::Deserialize;
use serde_json::json;

use crate::admin::util::json_response;
use crate::shard::keys::CustodyReplica;

/// Recovers a missing replica or retries a quarantined namespace's lift.
pub trait CustodyReanchor: Send + Sync {
    /// Re-anchor or retry the lift using blocking keystore and replica I/O.
    fn reanchor(
        &self,
        namespace: NamespaceUuid,
        replica: CustodyReplica,
        attest_head: u64,
    ) -> Result<ReanchorOutcome, ReanchorError>;
}

/// The outcome of a fresh re-anchor or a retried quarantine lift.
pub enum ReanchorOutcome {
    Reanchored {
        attested_head: u64,
        first_seq: u64,
        records_lost: u64,
        pending_carried: u64,
        quarantine: crate::shard::quarantine::LiftOutcome,
    },
    QuarantineHeld,
    QuarantineLifted {
        held_replayed: u64,
    },
}

/// A refusal or fault from the custody re-anchor operation.
#[derive(Debug, thiserror::Error)]
pub enum ReanchorError {
    /// The namespace is unknown.
    #[error("unknown namespace")]
    UnknownNamespace,
    /// The selected replica has no keystore.
    #[error("the selected replica has no keystore")]
    KeystoreAbsent,
    /// The selected replica already exists.
    #[error("the selected replica already exists")]
    ReplicaPresent,
    /// The attested head differs from the keystore’s recorded head.
    #[error("attested head {attested} does not match the keystore head {applied_through}")]
    AttestationMismatch { attested: u64, applied_through: u64 },
    /// An operational fault prevented the re-anchor.
    #[error("custody re-anchor failed: {0}")]
    Failed(String),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReanchorBody {
    replica: String,
    attest_head: u64,
}

/// Validate a custody re-anchor request and return its outcome or an HTTP problem.
pub async fn reanchor_with(
    req: Request<Incoming>,
    driver: Option<Arc<dyn CustodyReanchor>>,
) -> brain_http::Result<Response<ResponseBody>> {
    let namespace = req
        .uri()
        .path()
        .strip_prefix("/v1/admin/namespaces/")
        .and_then(|tail| tail.strip_suffix("/custody/re-anchor"))
        .and_then(NamespaceUuid::parse_dir_name);
    let Some(namespace) = namespace else {
        return Ok(problem_with(
            StatusCode::NOT_FOUND,
            "unknown custody route",
            &[("code", "custody.route_unknown")],
        ));
    };

    let body = match read_to_bytes(req.into_body(), MAX_BODY_BYTES).await {
        Ok(body) => body,
        Err(brain_http::Error::BodyTooLarge { limit, .. }) => {
            return Ok(invalid_body(&format!("request body exceeds {limit} bytes")));
        }
        Err(_) => return Ok(invalid_body("failed to read request body")),
    };
    if body
        .iter()
        .copied()
        .find(|byte| !byte.is_ascii_whitespace())
        != Some(b'{')
    {
        return Ok(invalid_body("expected a JSON object"));
    }
    let Ok(ReanchorBody {
        replica,
        attest_head,
    }) = serde_json::from_slice(&body)
    else {
        return Ok(invalid_body(
            "expected a JSON object with replica and an unsigned 64-bit attest_head",
        ));
    };
    let Some(replica) = CustodyReplica::parse(&replica) else {
        return Ok(invalid_body(
            "replica must be spaces, registry-spaces, or entity",
        ));
    };
    let Some(driver) = driver else {
        return Ok(problem_with(
            StatusCode::SERVICE_UNAVAILABLE,
            "custody re-anchor is unavailable",
            &[("code", "custody.unavailable")],
        ));
    };

    let span = tracing::Span::current();
    let result = tokio::task::spawn_blocking(move || {
        span.in_scope(|| driver.reanchor(namespace, replica, attest_head))
    })
    .await;
    let outcome = match result {
        Ok(Ok(outcome)) => outcome,
        Ok(Err(error)) => return Ok(reanchor_problem(namespace, replica, error)),
        Err(error) => {
            return Ok(reanchor_problem(
                namespace,
                replica,
                ReanchorError::Failed(error.to_string()),
            ));
        }
    };

    let body = match outcome {
        ReanchorOutcome::Reanchored {
            attested_head,
            first_seq,
            records_lost,
            pending_carried,
            quarantine,
        } => json!({
            "namespace": namespace.to_string(),
            "replica": replica.as_str(),
            "attested_head": attested_head,
            "first_seq": first_seq,
            "records_lost": records_lost,
            "pending_carried": pending_carried,
            "quarantine": quarantine.as_str(),
            "held_replayed": quarantine.held_replayed(),
            "assurance": "attested, not proven",
        }),
        ReanchorOutcome::QuarantineHeld => json!({
            "namespace": namespace.to_string(),
            "replica": replica.as_str(),
            "quarantine": "held",
            "held_replayed": 0,
        }),
        ReanchorOutcome::QuarantineLifted { held_replayed } => json!({
            "namespace": namespace.to_string(),
            "replica": replica.as_str(),
            "quarantine": "lifted",
            "held_replayed": held_replayed,
        }),
    };
    Ok(json_response(StatusCode::OK, body.to_string()))
}

fn invalid_body(detail: &str) -> Response<ResponseBody> {
    problem_with(
        StatusCode::BAD_REQUEST,
        detail,
        &[("code", "custody.invalid_body")],
    )
}

fn reanchor_problem(
    namespace: NamespaceUuid,
    replica: CustodyReplica,
    error: ReanchorError,
) -> Response<ResponseBody> {
    let (status, code) = match error {
        ReanchorError::UnknownNamespace => (StatusCode::NOT_FOUND, "custody.namespace_unknown"),
        ReanchorError::KeystoreAbsent => (StatusCode::NOT_FOUND, "custody.keystore_absent"),
        ReanchorError::ReplicaPresent => (StatusCode::CONFLICT, "custody.replica_present"),
        ReanchorError::AttestationMismatch {
            applied_through, ..
        } => {
            return problem_with(
                StatusCode::CONFLICT,
                &error.to_string(),
                &[
                    ("code", "custody.attestation_mismatch"),
                    ("applied_through", &applied_through.to_string()),
                ],
            );
        }
        ReanchorError::Failed(_) => {
            tracing::warn!(
                namespace = %namespace,
                replica = replica.as_str(),
                error = %error,
                "custody re-anchor failed"
            );
            (StatusCode::INTERNAL_SERVER_ERROR, "custody.reanchor_failed")
        }
    };
    problem_with(status, &error.to_string(), &[("code", code)])
}
