//! OpenTelemetry tracing — OTLP exporter pipeline.
//!
//! Returns a `Layer` that `bootstrap::logging` composes into the
//! global subscriber. The layer is wired to an OTLP/HTTP exporter
//! sending to the collector at `tracing.endpoint`, or to
//! [`DEFAULT_OTLP_ENDPOINT`] when that is empty. No tracer is
//! installed at all when `enabled = false` or the resolved sampler is
//! `always_off`; the substrate then runs with spans unrecorded.
//!
//! Native request spans adopt the wire parent. The shard exporter owns
//! receipt-backed request roots and their timing stages.

#![cfg(target_os = "linux")]

use brain_protocol::envelope::ServerRequestId;
use opentelemetry::trace::{SpanContext, SpanId, SpanKind, TraceContextExt, TraceFlags, TraceId};
use opentelemetry::{Context, KeyValue};
use opentelemetry_otlp::WithExportConfig;
use opentelemetry_sdk::trace as sdk_trace;
use opentelemetry_sdk::trace::{Sampler, TracerProvider};
use opentelemetry_sdk::Resource;
use opentelemetry_semantic_conventions::resource::{SERVICE_NAME, SERVICE_VERSION};
use tracing_opentelemetry::{OpenTelemetryLayer, OtelData};
use tracing_subscriber::registry::{LookupSpan, Registry};

use crate::config::TracingConfig;

pub const BRAIN_SERVICE_NAME: &str = "brain-server";
pub const BRAIN_SERVICE_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const BRAIN_SERVICE_REVISION: &str = crate::GIT_COMMIT;

pub fn request_span_id(request: ServerRequestId) -> SpanId {
    let mut input = [0; 17];
    input[..16].copy_from_slice(&request.0.to_be_bytes());
    let bytes = *blake3::hash(&input)
        .as_bytes()
        .first_chunk::<8>()
        .expect("hash is 32 bytes");
    SpanId::from_bytes(if bytes == [0; 8] {
        1u64.to_be_bytes()
    } else {
        bytes
    })
}

pub struct RequestSpan {
    trace_id: TraceId,
    span_id: SpanId,
    receipt_owned: bool,
}

impl RequestSpan {
    pub fn ids(&self) -> (TraceId, SpanId) {
        (self.trace_id, self.span_id)
    }

    pub fn receipt_owned(&self) -> bool {
        self.receipt_owned
    }
}

pub fn request_span(
    request: ServerRequestId,
    opcode: brain_protocol::Opcode,
    wire_context: Option<&brain_protocol::envelope::TraceContext>,
    receipt_owned: bool,
) -> tracing::Span {
    let parent = wire_context.and_then(|wire| {
        let (trace_id, span_id, sampled) = wire.parent()?;
        // Invalid optional vendor state does not invalidate the wire parent.
        let state = wire
            .tracestate
            .as_deref()
            .map_or_else(opentelemetry::trace::TraceState::default, |value| {
                value.parse().unwrap_or_default()
            });
        Some(SpanContext::new(
            TraceId::from_bytes(trace_id),
            SpanId::from_bytes(span_id),
            if sampled {
                TraceFlags::SAMPLED
            } else {
                TraceFlags::NOT_SAMPLED
            },
            true,
            state,
        ))
    });
    let trace_id = parent.as_ref().map_or_else(
        || TraceId::from_bytes(request.0.to_be_bytes()),
        SpanContext::trace_id,
    );
    let span_id = request_span_id(request);
    let span = tracing::info_span!("client.request", brain.operation = opcode.as_u16());
    span.with_subscriber(|(id, dispatch)| {
        let Some(span) = dispatch
            .downcast_ref::<Registry>()
            .and_then(|registry| registry.span(id))
        else {
            return;
        };
        let mut extensions = span.extensions_mut();
        if let Some(otel) = extensions.get_mut::<OtelData>() {
            otel.parent_cx = parent.map_or_else(Context::new, |parent| {
                Context::new().with_remote_span_context(parent)
            });
            otel.builder.trace_id = Some(trace_id);
            otel.builder.span_id = Some(span_id);
            otel.builder.span_kind = Some(SpanKind::Server);
            otel.builder.sampling_result = None;
        }
        extensions.insert(RequestSpan {
            trace_id,
            span_id,
            receipt_owned,
        });
    });
    span
}

/// Default OTLP/HTTP endpoint per OTel convention.
pub const DEFAULT_OTLP_ENDPOINT: &str = "http://localhost:4318/v1/traces";

/// Builder result: the `Layer` to install plus the `TracerProvider`
/// the caller keeps alive so its background batch processor stays
/// running. Drop the provider to flush + stop the exporter.
pub struct BuiltTracing {
    pub layer: OpenTelemetryLayer<tracing_subscriber::Registry, sdk_trace::Tracer>,
    pub provider: TracerProvider,
}

/// Build an OpenTelemetry pipeline from `[monitoring.tracing]` config. Returns
/// `None` when tracing is disabled or the resolved sampler is
/// `always_off`.
///
/// # Errors
///
/// Returns `Err` if the OTLP exporter cannot construct its HTTP
/// client (typically a TLS / cert issue) or the endpoint URL is
/// malformed.
pub fn build(cfg: &TracingConfig) -> Result<Option<BuiltTracing>, String> {
    if !cfg.enabled {
        return Ok(None);
    }
    let sampler = resolve_sampler(&cfg.sampler, cfg.sample_ratio);
    if matches!(sampler, Sampler::AlwaysOff) {
        return Ok(None);
    }

    let endpoint = if cfg.endpoint.is_empty() {
        DEFAULT_OTLP_ENDPOINT.to_string()
    } else {
        cfg.endpoint.clone()
    };

    let exporter_builder = opentelemetry_otlp::new_exporter()
        .http()
        .with_endpoint(endpoint);

    let resource = Resource::new(vec![
        KeyValue::new(SERVICE_NAME, BRAIN_SERVICE_NAME),
        KeyValue::new(SERVICE_VERSION, BRAIN_SERVICE_VERSION),
        KeyValue::new("vcs.revision", BRAIN_SERVICE_REVISION),
    ]);

    let trace_config = sdk_trace::Config::default()
        .with_sampler(sampler)
        .with_resource(resource);

    let provider = opentelemetry_otlp::new_pipeline()
        .tracing()
        .with_exporter(exporter_builder)
        .with_trace_config(trace_config)
        .install_batch(opentelemetry_sdk::runtime::Tokio)
        .map_err(|e| format!("OTLP pipeline install failed: {e}"))?;

    let tracer = opentelemetry::trace::TracerProvider::tracer(&provider, "brain");
    let layer = tracing_opentelemetry::layer().with_tracer(tracer);

    install_error_handler();

    Ok(Some(BuiltTracing { layer, provider }))
}

/// Feed the trace-pipeline self-metrics from OpenTelemetry's process-global
/// error handler. The batch processor reports a full export buffer as
/// `TraceError::Other` (a "send failed" on the internal channel) and an
/// export failure/timeout as `ExportFailed` / `ExportTimedOut`; we map the
/// former to dropped spans and the latter to export errors. The handler is a
/// process singleton, so this is only meaningfully installed once — a second
/// `build()` (config reload) just re-points it at the same global counters.
fn install_error_handler() {
    use opentelemetry::global::Error as OtelError;
    use opentelemetry::trace::TraceError;

    let metrics = crate::metrics::otel::global().clone();
    let health = super::TraceExportHealth::new("opentelemetry");
    let _ = opentelemetry::global::set_error_handler(move |err| {
        let dropped = match &err {
            OtelError::Trace(TraceError::ExportFailed(_) | TraceError::ExportTimedOut(_)) => {
                metrics.export_errors.inc();
                0
            }
            OtelError::Trace(TraceError::Other(_)) => {
                metrics.spans_dropped.inc();
                1
            }
            _ => 0,
        };
        health.failed(&err, dropped);
    });
}

/// Resolve the sampler.
fn resolve_sampler(name: &str, ratio: f64) -> Sampler {
    match name.to_ascii_lowercase().as_str() {
        "always_on" => Sampler::AlwaysOn,
        "" | "always_off" => Sampler::AlwaysOff,
        // protocol-token: trace sampler config value
        "ratio" => Sampler::TraceIdRatioBased(ratio.clamp(0.0, 1.0)),
        "parent_based" => {
            Sampler::ParentBased(Box::new(Sampler::TraceIdRatioBased(ratio.clamp(0.0, 1.0))))
        }
        // Unknown sampler — fail-closed: don't sample, log a warning
        // at install time "no-trace fallback".
        other => {
            tracing::warn!(
                sampler = other,
                "unknown tracing.sampler; falling back to always_off",
            );
            Sampler::AlwaysOff
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_sampler_handles_known() {
        assert!(matches!(
            resolve_sampler("always_on", 0.0),
            Sampler::AlwaysOn
        ));
        assert!(matches!(
            resolve_sampler("always_off", 0.0),
            Sampler::AlwaysOff
        ));
        assert!(matches!(
            resolve_sampler("ratio", 0.5),
            Sampler::TraceIdRatioBased(_)
        ));
        assert!(matches!(
            resolve_sampler("parent_based", 0.1),
            Sampler::ParentBased(_)
        ));
    }

    #[test]
    fn resolve_sampler_unknown_is_off() {
        assert!(matches!(
            resolve_sampler("nonsense", 0.0),
            Sampler::AlwaysOff
        ));
    }

    #[test]
    fn ratio_is_clamped() {
        assert!(matches!(
            resolve_sampler("ratio", 1.5),
            Sampler::TraceIdRatioBased(_)
        ));
        assert!(matches!(
            resolve_sampler("ratio", -0.5),
            Sampler::TraceIdRatioBased(_)
        ));
    }
}
