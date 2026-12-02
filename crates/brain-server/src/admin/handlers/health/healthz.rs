//! `GET` and `HEAD /healthz` liveness probe.
//!
//! Replies with `200 OK` and reports liveness independently of shard state.

use brain_http::body::ResponseBody;
use http::{Request, Response};
use hyper::body::Incoming;

use super::HealthReport;

pub async fn handle(req: Request<Incoming>) -> brain_http::Result<Response<ResponseBody>> {
    Ok(HealthReport::liveness().into_response(req.method()))
}
