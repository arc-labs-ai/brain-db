//! `GET` and `HEAD /readyz` readiness probe.
//!
//! Reports `200 OK` when at least one shard exists and every shard is
//! serving. Reports `503 Service Unavailable` with a cause otherwise.

use std::sync::Arc;

use brain_http::body::ResponseBody;
use http::{Request, Response};
use hyper::body::Incoming;
use time::OffsetDateTime;

use super::{HealthReport, Readiness};
use crate::admin::AdminState;

pub async fn handle(
    req: Request<Incoming>,
    state: Arc<AdminState>,
) -> brain_http::Result<Response<ResponseBody>> {
    Ok(
        HealthReport::readiness(&Readiness::of(&state.shards), OffsetDateTime::now_utc())
            .into_response(req.method()),
    )
}
