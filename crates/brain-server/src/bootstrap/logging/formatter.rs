use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Subscriber};
use tracing_subscriber::fmt::format::{DefaultFields, Format, Full, Json, JsonFields};
use tracing_subscriber::fmt::{self, MakeWriter};
use tracing_subscriber::layer::{Context, Layer};
use tracing_subscriber::registry::LookupSpan;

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

type JsonOutput<S, W> = fmt::Layer<S, JsonFields, Format<Json>, W>;

pub fn json_output<S>() -> JsonOutput<S, fn() -> std::io::Stdout>
where
    S: Subscriber + for<'lookup> LookupSpan<'lookup>,
{
    fmt::layer().with_target(true).json().with_span_list(true)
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

    fn on_event(&self, event: &Event<'_>, ctx: Context<'_, S>) {
        match self.selection.get() {
            LogFormat::Compact => self.compact.on_event(event, ctx),
            LogFormat::Json => self.json.on_event(event, ctx),
        }
    }
}
