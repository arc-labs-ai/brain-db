use std::sync::Arc;

use brain_http::body::ResponseBody;
use http::{Request, Response, StatusCode};
use http_body_util::{BodyExt, Limited};
use hyper::body::Incoming;
use serde::Deserialize;

use crate::admin::{
    util::{error_response, json_response},
    AdminState,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Update {
    counters: Option<bool>,
    tracing: Option<bool>,
    sample_ppm: Option<u32>,
    slow_threshold_us: Option<u32>,
}

pub async fn put(
    req: Request<Incoming>,
    state: Arc<AdminState>,
) -> brain_http::Result<Response<ResponseBody>> {
    let body = match Limited::new(req.into_body(), 4096).collect().await {
        Ok(body) => body.to_bytes(),
        Err(error) => return Ok(error_response(StatusCode::BAD_REQUEST, &error.to_string())),
    };
    let update: Update = match serde_json::from_slice(&body) {
        Ok(update) => update,
        Err(error) => return Ok(error_response(StatusCode::BAD_REQUEST, &error.to_string())),
    };
    if update.sample_ppm.is_some_and(|ppm| ppm > 1_000_000) {
        return Ok(error_response(
            StatusCode::BAD_REQUEST,
            "sample_ppm must be at most 1000000",
        ));
    }
    let switches = state.telemetry_switches();
    if let Some(enabled) = update.counters {
        switches.set_counters(enabled);
    }
    if let Some(enabled) = update.tracing {
        switches.set_tracing(enabled);
    }
    if let Some(ppm) = update.sample_ppm {
        switches.set_sample_ppm(ppm);
    }
    if let Some(threshold) = update.slow_threshold_us {
        switches.set_slow_threshold_us(threshold);
    }
    Ok(json_response(
        StatusCode::OK,
        serde_json::json!({
            "counters": switches.counters_enabled(),
            "tracing": switches.tracing_enabled(),
        })
        .to_string(),
    ))
}
