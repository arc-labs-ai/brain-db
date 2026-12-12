use std::fmt as std_fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use opentelemetry::trace::{SpanId, TraceContextExt, TraceId};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Subscriber};
use tracing_opentelemetry::OtelData;
use tracing_subscriber::fmt::format::{
    DefaultFields, Format, FormatEvent, Full, Json, JsonFields, Writer,
};
use tracing_subscriber::fmt::{self, FmtContext, MakeWriter};
use tracing_subscriber::layer::{Context, Layer};
use tracing_subscriber::registry::{LookupSpan, SpanRef};

use crate::bootstrap::tracing::RequestSpan;

use super::LogFormat;

#[derive(Default)]
pub struct FormatSelection(AtomicBool);

impl FormatSelection {
    pub fn get(&self) -> LogFormat {
        if self.0.load(Ordering::Relaxed) {
            LogFormat::Json
        } else {
            LogFormat::Compact
        }
    }

    pub fn set(&self, format: LogFormat) {
        self.0.store(format == LogFormat::Json, Ordering::Relaxed);
    }
}

type JsonOutput<S, W> = fmt::Layer<S, JsonFields, CorrelatedJson, W>;

pub struct CorrelatedJson(Format<Json>);

impl<S> FormatEvent<S, JsonFields> for CorrelatedJson
where
    S: Subscriber + for<'lookup> LookupSpan<'lookup>,
{
    fn format_event(
        &self,
        ctx: &FmtContext<'_, S, JsonFields>,
        mut writer: Writer<'_>,
        event: &Event<'_>,
    ) -> std_fmt::Result {
        let Some(span) = ctx.event_scope().and_then(|mut scope| scope.next()) else {
            return self.0.format_event(ctx, writer, event);
        };
        let (trace_id, span_id) = event_ids(span);

        let mut line = String::new();
        self.0.format_event(ctx, Writer::new(&mut line), event)?;
        let json = line.strip_suffix("}\n").ok_or(std_fmt::Error)?;
        writeln!(
            writer,
            "{json},\"trace_id\":\"{trace_id}\",\"span_id\":\"{span_id}\"}}"
        )
    }
}

struct LocalTrace(TraceId);

fn event_ids<S>(span: SpanRef<'_, S>) -> (TraceId, SpanId)
where
    S: for<'lookup> LookupSpan<'lookup>,
{
    {
        let extensions = span.extensions();
        if let Some(request) = extensions.get::<RequestSpan>() {
            return request.ids();
        }
        if let Some(otel) = extensions.get::<OtelData>() {
            let parent = otel.parent_cx.span();
            let parent = parent.span_context();
            let trace_id = if parent.is_valid() {
                Some(parent.trace_id())
            } else {
                otel.builder.trace_id
            };
            if let (Some(trace_id), Some(span_id)) = (trace_id, otel.builder.span_id) {
                return (trace_id, span_id);
            }
        }
    }

    let span_id = SpanId::from_bytes(span.id().into_u64().to_be_bytes());
    let mut ancestors = span.scope().skip(1);
    let mut root = span;
    for ancestor in &mut ancestors {
        if let Some(request) = ancestor.extensions().get::<RequestSpan>() {
            return (request.ids().0, span_id);
        }
        root = ancestor;
    }
    let mut extensions = root.extensions_mut();
    let trace_id = match extensions.get_mut::<LocalTrace>() {
        Some(trace) => trace.0,
        None => {
            let trace_id = TraceId::from_bytes(*uuid::Uuid::new_v4().as_bytes());
            extensions.insert(LocalTrace(trace_id));
            trace_id
        }
    };
    (trace_id, span_id)
}

pub fn json_output<S>() -> JsonOutput<S, fn() -> std::io::Stdout>
where
    S: Subscriber + for<'lookup> LookupSpan<'lookup>,
{
    fmt::layer().json().event_format(CorrelatedJson(
        fmt::format().json().with_target(true).with_span_list(true),
    ))
}

/// Maintains both sets of span fields for the lifetime of every output span.
pub struct Formatter<S, W> {
    compact: fmt::Layer<S, DefaultFields, Format<Full>, W>,
    json: JsonOutput<S, W>,
    selection: Arc<FormatSelection>,
}

impl<S, W> Formatter<S, W>
where
    S: Subscriber + for<'lookup> LookupSpan<'lookup>,
    W: for<'writer> MakeWriter<'writer> + Clone + 'static,
{
    pub fn new(selection: Arc<FormatSelection>, writer: W) -> Self {
        Self {
            compact: fmt::layer().with_target(true).with_writer(writer.clone()),
            json: json_output().with_writer(writer),
            selection,
        }
    }
}

impl<S, W> Layer<S> for Formatter<S, W>
where
    S: Subscriber + for<'lookup> LookupSpan<'lookup>,
    W: for<'writer> MakeWriter<'writer> + 'static,
{
    fn on_new_span(&self, attrs: &Attributes<'_>, id: &Id, ctx: Context<'_, S>) {
        self.compact.on_new_span(attrs, id, ctx.clone());
        self.json.on_new_span(attrs, id, ctx);
    }

    fn on_record(&self, id: &Id, values: &Record<'_>, ctx: Context<'_, S>) {
        self.compact.on_record(id, values, ctx.clone());
        self.json.on_record(id, values, ctx);
    }

    fn on_close(&self, id: Id, ctx: Context<'_, S>) {
        if let Some(span) = ctx.span(&id) {
            let mut extensions = span.extensions_mut();
            if extensions
                .get_mut::<RequestSpan>()
                .is_some_and(|request| request.receipt_owned())
            {
                // The receipt exporter owns this root's OTLP record.
                drop(extensions.remove::<OtelData>());
            }
        }
    }

    fn on_event(&self, event: &Event<'_>, ctx: Context<'_, S>) {
        match self.selection.get() {
            LogFormat::Compact => self.compact.on_event(event, ctx),
            LogFormat::Json => self.json.on_event(event, ctx),
        }
    }
}
