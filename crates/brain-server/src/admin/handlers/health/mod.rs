//! Liveness and readiness reports and their HTTP responses.

pub mod healthz;
pub mod readyz;

use brain_http::body::{full, ResponseBody};
use http::{header, Method, Response, StatusCode};
use serde::Serialize;
use time::{format_description::well_known::Rfc3339, OffsetDateTime};

use crate::shard::ShardHandle;

struct Readiness {
    total: usize,
    alive: usize,
}

impl Readiness {
    fn of(shards: &[ShardHandle]) -> Self {
        Self::new(
            shards.len(),
            shards.iter().filter(|shard| shard.is_alive()).count(),
        )
    }

    fn new(total: usize, alive: usize) -> Self {
        Self { total, alive }
    }

    fn is_ready(&self) -> bool {
        self.total > 0 && self.alive == self.total
    }

    fn cause(&self) -> Option<String> {
        if self.is_ready() {
            None
        } else if self.total == 0 {
            Some("no shards".to_string())
        } else {
            let Self { total, alive } = self;
            Some(format!("{alive} of {total} shards are serving"))
        }
    }
}

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "lowercase")]
enum HealthStatus {
    Pass,
    Fail,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct HealthCheck {
    component_type: &'static str,
    observed_value: usize,
    observed_unit: &'static str,
    status: HealthStatus,
    time: String,
}

#[derive(Serialize)]
struct HealthChecks {
    #[serde(rename = "shards:alive")]
    shards_alive: [HealthCheck; 1],
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct HealthReport {
    status: HealthStatus,
    description: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    checks: Option<HealthChecks>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output: Option<String>,
    version: &'static str,
    release_id: &'static str,
    service_id: &'static str,
}

impl HealthReport {
    fn liveness() -> Self {
        Self::new(HealthStatus::Pass, "brain-server liveness", None, None)
    }

    fn readiness(readiness: &Readiness, now: OffsetDateTime) -> Self {
        let status = if readiness.is_ready() {
            HealthStatus::Pass
        } else {
            HealthStatus::Fail
        };
        let checks = HealthChecks {
            shards_alive: [HealthCheck {
                component_type: "component",
                observed_value: readiness.alive,
                observed_unit: "shards",
                status,
                time: now.format(&Rfc3339).expect("UTC timestamp fits RFC3339"),
            }],
        };
        Self::new(
            status,
            "brain-server readiness",
            Some(checks),
            readiness.cause(),
        )
    }

    fn new(
        status: HealthStatus,
        description: &'static str,
        checks: Option<HealthChecks>,
        output: Option<String>,
    ) -> Self {
        Self {
            status,
            description,
            checks,
            output,
            version: env!("CARGO_PKG_VERSION_MAJOR"),
            release_id: env!("CARGO_PKG_VERSION"),
            service_id: "brain-server",
        }
    }

    fn into_response(self, method: &Method) -> Response<ResponseBody> {
        let status = match self.status {
            HealthStatus::Pass => StatusCode::OK,
            HealthStatus::Fail => StatusCode::SERVICE_UNAVAILABLE,
        };
        let body = if *method == Method::HEAD {
            Vec::new()
        } else {
            serde_json::to_vec(&self).expect("health payload is serializable")
        };
        Response::builder()
            .status(status)
            .header(header::CONTENT_TYPE, "application/health+json")
            .header(header::CACHE_CONTROL, "no-store")
            .body(full(body))
            .expect("static response always builds")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readiness_requires_at_least_one_shard_and_all_shards_alive() {
        let empty = Readiness::new(0, 0);
        assert!(!empty.is_ready());
        assert_eq!(empty.cause().as_deref(), Some("no shards"));

        let all_alive = Readiness::new(4, 4);
        assert!(all_alive.is_ready());
        assert_eq!(all_alive.cause(), None);

        let some_dead = Readiness::new(4, 3);
        assert!(!some_dead.is_ready());
        assert_eq!(
            some_dead.cause().as_deref(),
            Some("3 of 4 shards are serving")
        );
    }

    #[test]
    fn liveness_serializes_service_metadata() {
        let body = serde_json::to_value(HealthReport::liveness()).unwrap();

        assert_eq!(body["status"], "pass");
        assert_eq!(body["releaseId"], env!("CARGO_PKG_VERSION"));
        assert_eq!(body["version"], env!("CARGO_PKG_VERSION_MAJOR"));
        assert_eq!(body["serviceId"], "brain-server");
        assert_eq!(body["description"], "brain-server liveness");
        assert!(body.get("checks").is_none());
        assert!(body.get("output").is_none());
    }

    #[test]
    fn passing_readiness_serializes_shard_check() {
        let now = OffsetDateTime::from_unix_timestamp(0).unwrap();
        let report = HealthReport::readiness(&Readiness::new(4, 4), now);
        let body = serde_json::to_value(report).unwrap();

        assert_eq!(body["status"], "pass");
        let check = &body["checks"]["shards:alive"][0];
        assert_eq!(check["componentType"], "component");
        assert_eq!(check["observedValue"], 4);
        assert_eq!(check["observedUnit"], "shards");
        assert_eq!(check["status"], "pass");
        assert_eq!(check["time"], "1970-01-01T00:00:00Z");
        assert!(body.get("output").is_none());
    }

    #[test]
    fn failing_readiness_serializes_cause() {
        let now = OffsetDateTime::from_unix_timestamp(0).unwrap();
        let report = HealthReport::readiness(&Readiness::new(4, 3), now);
        let body = serde_json::to_value(report).unwrap();

        assert_eq!(body["status"], "fail");
        assert_eq!(body["checks"]["shards:alive"][0]["status"], "fail");
        assert_eq!(body["output"], "3 of 4 shards are serving");
    }
}
