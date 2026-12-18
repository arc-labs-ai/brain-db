//! Project native request diagnostics and export shard-owned spans.

#[cfg(feature = "telemetry")]
use std::{sync::Arc, time::Duration};

#[cfg(feature = "telemetry")]
use brain_protocol::receipt::Stage;
use brain_protocol::ServerRequestId;
#[cfg(feature = "telemetry")]
use brain_telemetry::SpanRecord;
#[cfg(feature = "telemetry")]
use serde_json::{json, Value};

#[cfg(feature = "telemetry")]
use crate::{config::TracingConfig, connection::ShutdownSignal, shard::ShardHandle};
#[cfg(feature = "telemetry")]
use brain_server::bootstrap::tracing::{
    request_span_id, BRAIN_SERVICE_NAME, BRAIN_SERVICE_REVISION, BRAIN_SERVICE_VERSION,
};
#[cfg(feature = "telemetry")]
use brain_server::bootstrap::TraceExportHealth;

/// Attributes opted-in recall diagnostics to the request admitted by dispatch.
pub fn prepare_recall_trace(
    recall: brain_ops::handlers::recall::ResidentRecall,
    request: ServerRequestId,
) -> brain_ops::handlers::recall::ResidentRecall {
    recall.with_trace_identity(env!("BRAIN_BUILD_COMMIT"), request)
}

#[cfg(feature = "telemetry")]
const DRAIN_CAPACITY: usize = 256;
#[cfg(feature = "telemetry")]
const BATCH_WINDOW: Duration = Duration::from_millis(100);

#[cfg(feature = "telemetry")]
pub async fn export(
    shards: Arc<Vec<ShardHandle>>,
    config: TracingConfig,
    shutdown: ShutdownSignal,
) {
    let endpoint = if config.endpoint.is_empty() {
        "http://localhost:4318/v1/traces"
    } else {
        &config.endpoint
    };
    let client = match reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
    {
        Ok(client) => client,
        Err(error) => {
            tracing::warn!(%error, "request trace exporter unavailable");
            return;
        }
    };
    let health = Arc::new(TraceExportHealth::new("request_traces"));
    let mut drains = tokio::task::JoinSet::new();
    for shard in shards.iter().cloned() {
        let client = client.clone();
        let endpoint = endpoint.to_owned();
        let shutdown = shutdown.clone();
        let health = Arc::clone(&health);
        drains.spawn(tracing::Instrument::in_current_span(async move {
            export_shard(shard, client, &endpoint, &health, shutdown).await;
        }));
    }
    while let Some(outcome) = drains.join_next().await {
        if let Err(error) = outcome {
            tracing::error!(%error, "request trace drain failed");
        }
    }
}

#[cfg(feature = "telemetry")]
async fn export_shard(
    shard: ShardHandle,
    client: reqwest::Client,
    endpoint: &str,
    health: &TraceExportHealth,
    mut shutdown: ShutdownSignal,
) {
    let mut buffer = Vec::with_capacity(DRAIN_CAPACITY);
    let mut retry = false;
    loop {
        let deadline = if retry {
            tokio::time::Instant::now() + BATCH_WINDOW
        } else {
            let first = tokio::select! {
                _ = shutdown.recv() => return,
                result = shard.wait_for_spans() => match result {
                    Ok(first) => first,
                    Err(_) => return,
                },
            };
            tokio::time::Instant::from_std(first + BATCH_WINDOW)
        };
        tokio::select! {
            _ = shutdown.recv() => return,
            _ = tokio::time::sleep_until(deadline) => {}
        }
        let drained = tokio::select! {
            _ = shutdown.recv() => return,
            result = tokio::time::timeout(Duration::from_millis(250), shard.drain_spans(buffer)) => result,
        };
        buffer = match drained {
            Ok(Ok(buffer)) => buffer,
            Ok(Err(error)) => {
                tracing::debug!(%error, shard = shard.shard_id(), "span drain unavailable");
                return;
            }
            Err(error) => {
                tracing::debug!(%error, shard = shard.shard_id(), "span drain timed out");
                buffer = Vec::with_capacity(DRAIN_CAPACITY);
                retry = true;
                continue;
            }
        };
        retry = false;
        if buffer.is_empty() {
            continue;
        }
        let spans: Vec<_> = buffer.drain(..).flat_map(wire_spans).collect();
        let batch = wire_batch(&spans);
        let result = client
            .post(endpoint)
            .json(&batch)
            .send()
            .await
            .and_then(reqwest::Response::error_for_status);
        match result {
            Ok(_) => health.succeeded(),
            Err(error) => {
                let metrics = crate::metrics::otel::global();
                metrics.export_errors.inc();
                metrics.spans_dropped.add(spans.len() as u64);
                health.failed(&error, spans.len() as u64);
            }
        }
    }
}

#[cfg(feature = "telemetry")]
fn wire_batch(spans: &[Value]) -> Value {
    json!({
        "resourceSpans": [{
            "resource": {"attributes": [
                {"key": "service.name", "value": {"stringValue": BRAIN_SERVICE_NAME}},
                {"key": "service.version", "value": {"stringValue": BRAIN_SERVICE_VERSION}},
                {"key": "vcs.revision", "value": {"stringValue": BRAIN_SERVICE_REVISION}},
            ]},
            "scopeSpans": [{"scope": {"name": "brain.request"}, "spans": spans}],
        }],
    })
}

#[cfg(feature = "telemetry")]
fn wire_spans(record: SpanRecord) -> Vec<Value> {
    let trace_id = hex(&record.trace_id());
    let root_span_id = request_span_id(record.server_request_id()).to_string();
    let operation = match brain_protocol::Opcode::from_u16(record.op()) {
        Ok(brain_protocol::Opcode::EncodeReq) => "encode".to_owned(),
        Ok(brain_protocol::Opcode::RecallReq) => "recall".to_owned(),
        _ => format!("{:04x}", record.op()),
    };
    let attributes = json!([
        {"key": "brain.server_request_id", "value": {"stringValue": record.server_request_id().to_string()}},
        {"key": "brain.operation", "value": {"stringValue": operation}},
    ]);
    let mut root = json!({
        "traceId": trace_id,
        "spanId": root_span_id,
        "name": operation,
        "kind": 2,
        "startTimeUnixNano": record.start_unix_ns().to_string(),
        "endTimeUnixNano": record.start_unix_ns().saturating_add(record.total_us().saturating_mul(1000)).to_string(),
        "attributes": attributes,
    });
    if let Some(parent) = record.parent_span_id() {
        root["parentSpanId"] = json!(hex(&parent));
    }
    let mut spans = Vec::with_capacity(Stage::COUNT + 1);
    spans.push(root);
    let mut start = record.start_unix_ns();
    for (stage, duration) in Stage::ALL.into_iter().zip(record.stages_us()) {
        let Some(us) = duration else {
            continue;
        };
        let end = start.saturating_add(us.saturating_mul(1000));
        spans.push(json!({
            "traceId": trace_id,
            "spanId": hex(&record.span_id(Some(stage))),
            "parentSpanId": root_span_id,
            "name": Stage::LABELS[stage as usize],
            "kind": 1,
            "startTimeUnixNano": start.to_string(),
            "endTimeUnixNano": end.to_string(),
            "attributes": attributes,
        }));
        start = end;
    }
    spans
}

#[cfg(feature = "telemetry")]
fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut result = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(&mut result, "{byte:02x}").expect("formatting into String is infallible");
    }
    result
}

#[cfg(all(test, feature = "telemetry"))]
mod tests {
    use super::*;

    #[test]
    fn native_otlp_batch_carries_service_and_build_identity() {
        let batch = wire_batch(&[]);
        let attributes = &batch["resourceSpans"][0]["resource"]["attributes"];
        assert_eq!(
            attributes,
            &json!([
                {"key": "service.name", "value": {"stringValue": "brain-server"}},
                {"key": "service.version", "value": {"stringValue": env!("CARGO_PKG_VERSION")}},
                {"key": "vcs.revision", "value": {"stringValue": env!("BRAIN_BUILD_COMMIT")}},
            ])
        );
    }
}
