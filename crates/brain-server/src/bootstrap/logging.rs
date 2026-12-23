//! Tracing subscriber installation and live log settings.
//!
//! Startup installs a compact/info subscriber before loading configuration.
//! The log filter and formatter selection update in place. OpenTelemetry
//! attaches separately once Tokio is running, and shard error history has
//! its own filter.
//!
//! Log levels use EnvFilter directives such as "info,brain_server=debug".
//! BRAIN__MONITORING__LOGGING__LEVEL overrides TOML. RUST_LOG is ignored.

#![cfg(target_os = "linux")]

mod formatter;

use std::str::FromStr;
use std::sync::Arc;

use opentelemetry_sdk::trace::TracerProvider;
use parking_lot::Mutex;
use tracing::{info, Level, Subscriber};
use tracing_opentelemetry::OpenTelemetryLayer;
use tracing_subscriber::filter::{filter_fn, ParseError};
use tracing_subscriber::fmt::MakeWriter;
use tracing_subscriber::layer::SubscriberExt as _;
use tracing_subscriber::util::SubscriberInitExt as _;
use tracing_subscriber::{reload, EnvFilter, Layer, Registry};

use crate::config::{LoggingConfig, TracingConfig};

use self::formatter::{FormatSelection, Formatter};
use super::recent_errors::{RecentErrorLayer, RecentErrors};
use super::tracing as otel;

type OtelLayer = OpenTelemetryLayer<Registry, opentelemetry_sdk::trace::Tracer>;
type OtelSlot = reload::Layer<Option<OtelLayer>, Registry>;
type OutputLayer = Box<dyn Layer<Registry> + Send + Sync>;

/// The two supported log output formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogFormat {
    Compact,
    Json,
}

impl LogFormat {
    /// Resolve startup config, falling back to compact for an unknown format.
    #[must_use]
    fn parse_startup(value: &str) -> (Self, Option<&'static str>) {
        if value.is_empty() {
            return (Self::Compact, None);
        }
        match value.parse() {
            Ok(format) => (format, None),
            Err(_) => (
                Self::Compact,
                Some("unrecognised logging.format (allowed: compact, json). Using compact"),
            ),
        }
    }

    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Compact => "compact",
            Self::Json => "json",
        }
    }
}

#[derive(Debug, thiserror::Error)]
#[error("log format must be compact or json")]
pub struct InvalidLogFormat;

impl FromStr for LogFormat {
    type Err = InvalidLogFormat;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        // protocol-token: log format config value
        if value.eq_ignore_ascii_case("compact") {
            Ok(Self::Compact)
        // protocol-token: log format config value
        } else if value.eq_ignore_ascii_case("json") {
            Ok(Self::Json)
        } else {
            Err(InvalidLogFormat)
        }
    }
}

const STARTUP_LEVEL: &str = "info";
/// Defaults for third-party targets without an explicit directive.
const THIRD_PARTY_DIRECTIVES: &str = "hnsw_rs=warn";

#[derive(Debug, thiserror::Error)]
pub enum LogLevelError {
    #[error("log level directives are empty")]
    Empty,
    #[error("invalid log level directive: {0}")]
    Parse(#[from] ParseError),
}

#[derive(Debug, thiserror::Error)]
pub enum LoggingUpdateError {
    #[error(transparent)]
    InvalidLevel(#[from] LogLevelError),
    #[error("logging subscriber is unavailable: {0}")]
    SubscriberUnavailable(#[from] reload::Error),
}

fn build_filter(level: &str) -> Result<EnvFilter, LogLevelError> {
    if level
        .split(',')
        .all(|directive| directive.trim().is_empty())
    {
        return Err(LogLevelError::Empty);
    }
    Ok(EnvFilter::try_new(format!(
        "{THIRD_PARTY_DIRECTIVES},{level}"
    ))?)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EffectiveLogging {
    level: String,
    format: LogFormat,
}

impl EffectiveLogging {
    #[must_use]
    pub fn level(&self) -> &str {
        &self.level
    }

    #[must_use]
    pub fn format(&self) -> LogFormat {
        self.format
    }
}

/// Runtime controls for the independently installed logging and tracing layers.
#[derive(Clone)]
pub struct LoggingHandle {
    otel: reload::Handle<Option<OtelLayer>, Registry>,
    filter: reload::Handle<EnvFilter, Registry>,
    selection: Arc<FormatSelection>,
    level: Arc<Mutex<String>>,
    recent_errors: Arc<RecentErrors>,
}

fn subscriber_with_writer<W>(writer: W) -> (impl Subscriber + Send + Sync, LoggingHandle)
where
    W: for<'writer> MakeWriter<'writer> + Clone + Send + Sync + 'static,
{
    let (otel_slot, otel) = OtelSlot::new(None);
    let (filter_slot, filter) =
        reload::Layer::new(build_filter(STARTUP_LEVEL).expect("startup log level is valid"));
    let selection = Arc::new(FormatSelection::default());
    let recent_errors = Arc::new(RecentErrors::default());
    // Receipt-backed roots close in the formatter before the SDK exporter.
    let output: Vec<OutputLayer> = vec![
        Box::new(Formatter::new(selection.clone(), writer)),
        Box::new(otel_slot),
    ];
    let subscriber = Registry::default()
        .with(output.with_filter(filter_slot))
        .with(
            RecentErrorLayer::new(recent_errors.clone()).with_filter(filter_fn(|metadata| {
                RecentErrorLayer::is_shard_span(metadata)
                    || (metadata.is_event() && *metadata.level() == Level::ERROR)
            })),
        );
    let handle = LoggingHandle {
        otel,
        filter,
        selection,
        level: Arc::new(Mutex::new(STARTUP_LEVEL.into())),
        recent_errors,
    };
    (subscriber, handle)
}

/// Install the process subscriber before config is loaded.
#[must_use = "reconfigure the returned handle after loading config"]
pub fn init_pre_config() -> LoggingHandle {
    let (subscriber, handle) = subscriber_with_writer(std::io::stdout);
    let _ = subscriber.try_init();
    handle
}

#[cfg(test)]
pub fn isolated_for_test() -> (tracing::Dispatch, LoggingHandle) {
    let (subscriber, handle) = subscriber_with_writer(std::io::sink);
    (tracing::Dispatch::new(subscriber), handle)
}

impl LoggingHandle {
    /// Apply configured logging before starting the Tokio runtime.
    pub fn reconfigure(&self, logging: &LoggingConfig) {
        let (format, warning) = LogFormat::parse_startup(&logging.format);
        if let Some(message) = warning {
            tracing::warn!("{message}");
        }
        let filter = match build_filter(&logging.level) {
            Ok(filter) => Some((logging.level.as_str(), filter)),
            Err(_) => {
                tracing::warn!("invalid log level at startup, retaining current level");
                None
            }
        };
        let applied = self.apply_prepared(filter, Some(format)).is_ok();
        let effective = self.log_settings();
        info!(
            format = effective.format().as_str(),
            level = effective.level(),
            output = %logging.output,
            applied,
            "logging subscriber reconfigured from config"
        );
    }

    #[must_use]
    pub fn log_settings(&self) -> EffectiveLogging {
        let level = self.level.lock();
        EffectiveLogging {
            level: level.clone(),
            format: self.selection.get(),
        }
    }

    #[must_use]
    pub fn recent_errors(&self) -> Arc<RecentErrors> {
        self.recent_errors.clone()
    }

    /// Apply settings to log output after validating every supplied directive.
    pub fn apply_live(
        &self,
        level: Option<&str>,
        format: Option<LogFormat>,
    ) -> Result<(), LoggingUpdateError> {
        let filter = level
            .map(|level| build_filter(level).map(|filter| (level, filter)))
            .transpose()?;
        self.apply_prepared(filter, format)
    }

    fn apply_prepared(
        &self,
        filter: Option<(&str, EnvFilter)>,
        format: Option<LogFormat>,
    ) -> Result<(), LoggingUpdateError> {
        let mut effective_level = self.level.lock();
        let changed_filter = filter.filter(|(level, _)| *level != effective_level.as_str());
        let changed_format = format.filter(|format| *format != self.selection.get());
        if let Some((level, filter)) = changed_filter {
            self.filter.reload(filter)?;
            level.clone_into(&mut effective_level);
        } else if changed_format.is_some() {
            self.filter.with_current(|_| ())?;
        }
        if let Some(format) = changed_format {
            self.selection.set(format);
        }
        Ok(())
    }

    /// Attach the OTLP exporter from within a running Tokio runtime.
    #[must_use = "drop the returned TracerProvider on shutdown to flush spans"]
    pub fn attach_otel(&self, tracing_cfg: &TracingConfig) -> Option<TracerProvider> {
        let built = match otel::build(tracing_cfg) {
            Ok(Some(built)) => built,
            Ok(None) => return None,
            Err(error) => {
                tracing::warn!(%error, "OTel layer build failed");
                return None;
            }
        };
        if self.otel.reload(Some(built.layer)).is_err() {
            tracing::warn!("OTel attachment failed because the subscriber is unavailable");
            return None;
        }
        info!(endpoint = %tracing_cfg.endpoint, "OpenTelemetry trace exporter attached");
        Some(built.provider)
    }
}

#[cfg(test)]
mod capture {
    use std::cell::RefCell;
    use std::io::{self, Write};
    use std::sync::OnceLock;
    use tracing_subscriber::filter::LevelFilter;
    use tracing_subscriber::prelude::*;

    use super::formatter::json_output;

    static SUBSCRIBER: OnceLock<()> = OnceLock::new();

    thread_local! {
        static BUFFER: RefCell<Option<Vec<u8>>> = const { RefCell::new(None) };
    }

    pub struct CaptureWriter;

    impl Write for CaptureWriter {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            BUFFER.with_borrow_mut(|buffer| {
                if let Some(buffer) = buffer {
                    buffer.extend_from_slice(bytes);
                }
            });
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    pub fn capture_output(emit: impl FnOnce()) -> String {
        BUFFER.with_borrow_mut(|buffer| *buffer = Some(Vec::new()));
        emit();
        let bytes = BUFFER.with_borrow_mut(|buffer| buffer.take().expect("capture buffer"));
        String::from_utf8(bytes).expect("UTF-8 log")
    }

    /// Captures this thread's INFO-and-above events emitted by emit.
    pub fn capture_json(emit: impl FnOnce()) -> Vec<serde_json::Value> {
        SUBSCRIBER.get_or_init(|| {
            let subscriber = tracing_subscriber::registry()
                .with(json_output().with_writer(|| CaptureWriter))
                .with(LevelFilter::INFO);
            tracing::subscriber::set_global_default(subscriber)
                .expect("capture_json installs the test process's only global subscriber");
        });

        capture_output(emit)
            .lines()
            .map(|line| serde_json::from_str(line).expect("JSON log line"))
            .collect()
    }
}

#[cfg(test)]
pub use capture::capture_json;

#[cfg(test)]
mod tests {
    use super::capture::{capture_output, CaptureWriter};
    use super::*;

    #[test]
    fn native_request_log_has_matching_trace_and_span_ids() {
        use brain_protocol::envelope::{ServerRequestId, TraceContext};

        let request = ServerRequestId(42);
        let context = TraceContext {
            traceparent: *b"00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01",
            tracestate: None,
        };
        let events = capture_json(|| {
            otel::request_span(
                request,
                brain_protocol::Opcode::EncodeReq,
                Some(&context),
                true,
            )
            .in_scope(|| tracing::info!("native request log"));
        });
        assert_eq!(events.len(), 1);
        assert_eq!(events[0]["trace_id"], "0af7651916cd43dd8448eb211c80319c");
        assert_eq!(
            events[0]["span_id"],
            otel::request_span_id(request).to_string()
        );
    }

    #[test]
    fn stable_json_encodes_lists_as_strings_and_optional_numbers_when_present() {
        let events = capture_json(|| {
            let worker_names = ["checkpoint", "compaction"];
            tracing::info!(
                worker_names = %worker_names.join(","),
                cores = Some(15_u64),
                available_memory_bytes = None::<u64>,
                "structured fields"
            );
        });
        let fields = &events[0]["fields"];
        assert_eq!(fields["worker_names"], "checkpoint,compaction");
        assert_eq!(fields["cores"], 15);
        assert!(fields.get("available_memory_bytes").is_none());
    }

    #[test]
    fn boot_format_falls_back_to_compact() {
        assert_eq!(
            LogFormat::parse_startup("compact"),
            (LogFormat::Compact, None)
        );
        assert_eq!(LogFormat::parse_startup(""), (LogFormat::Compact, None));
        assert_eq!(LogFormat::parse_startup("JSON"), (LogFormat::Json, None));
        let (format, warning) = LogFormat::parse_startup("yaml");
        assert_eq!(format, LogFormat::Compact);
        assert!(warning.is_some());
    }

    #[test]
    fn third_party_noise_is_filtered_unless_explicitly_enabled() {
        for (level, hnsw_info_enabled) in [("info", false), ("info,hnsw_rs=info", true)] {
            let subscriber = Registry::default().with(build_filter(level).unwrap());
            tracing::subscriber::with_default(subscriber, || {
                assert!(tracing::enabled!(target: "brain_server", tracing::Level::INFO));
                assert!(tracing::enabled!(target: "hnsw_rs::hnsw", tracing::Level::WARN));
                assert_eq!(
                    tracing::enabled!(target: "hnsw_rs::hnsw", tracing::Level::INFO),
                    hnsw_info_enabled,
                );
            });
        }
    }

    #[test]
    fn an_active_span_survives_round_trips_between_formats() {
        let (subscriber, handle) = subscriber_with_writer(|| CaptureWriter);
        let output = capture_output(|| {
            tracing::subscriber::with_default(subscriber, || {
                let span =
                    tracing::info_span!("live_span", shard_id = 2, changed = tracing::field::Empty);
                let _guard = span.enter();
                info!("before");
                handle.apply_live(None, Some(LogFormat::Json)).unwrap();
                span.record("changed", 7);
                info!("during");
                handle.apply_live(None, Some(LogFormat::Compact)).unwrap();
                info!("after");
            });
        });
        let lines: Vec<_> = output.lines().collect();
        assert_eq!(lines.len(), 3);
        assert!(lines[0].contains("live_span") && lines[0].contains("before"));
        let json: serde_json::Value = serde_json::from_str(lines[1]).unwrap();
        assert_eq!(json["fields"]["message"], "during");
        assert_eq!(json["span"]["name"], "live_span");
        assert_eq!(json["span"]["shard_id"], 2);
        assert_eq!(json["span"]["changed"], 7);
        assert!(lines[2].contains("live_span") && lines[2].contains("after"));
        assert!(lines[2].contains("changed"));
    }

    #[test]
    fn invalid_settings_leave_filter_and_format_unchanged() {
        let (subscriber, handle) = subscriber_with_writer(|| CaptureWriter);
        let original = handle.log_settings();
        let output = capture_output(|| {
            tracing::subscriber::with_default(subscriber, || {
                assert!(matches!(
                    handle.apply_live(Some("off,brain_server=invalid"), Some(LogFormat::Json)),
                    Err(LoggingUpdateError::InvalidLevel(_))
                ));
                assert!(matches!(
                    handle.apply_live(Some(""), Some(LogFormat::Json)),
                    Err(LoggingUpdateError::InvalidLevel(_))
                ));
                assert!("yaml".parse::<LogFormat>().is_err());
                info!("still compact");
            });
        });
        assert_eq!(handle.log_settings(), original);
        assert!(output.contains("still compact"));
        assert!(serde_json::from_str::<serde_json::Value>(output.trim()).is_err());
    }

    #[test]
    fn recent_errors_remain_bounded_with_output_off() {
        use tracing::callsite::{DefaultCallsite, Identifier};
        use tracing::field::FieldSet;
        use tracing::metadata::Kind;
        use tracing::{Metadata, Span};

        const SHARD_MODULE: &str = "brain_server::shard";
        static CALLSITE: DefaultCallsite = DefaultCallsite::new(&META);
        static META: Metadata<'static> = Metadata::new(
            "shard",
            SHARD_MODULE,
            Level::INFO,
            None,
            None,
            Some(SHARD_MODULE),
            FieldSet::new(&["shard_id"], Identifier(&CALLSITE)),
            Kind::SPAN,
        );
        let (subscriber, handle) = subscriber_with_writer(|| CaptureWriter);
        let recent = handle.recent_errors();
        recent.configure(2).unwrap();
        let output = capture_output(|| {
            tracing::subscriber::with_default(subscriber, || {
                CALLSITE.register();
                let shard = Span::new(&META, &META.fields().value_set_all(&[Some(&0_u64)]));
                shard.in_scope(|| {
                    let entered_before_reload = tracing::info_span!("child");
                    entered_before_reload.in_scope(|| {
                        handle.apply_live(Some("off"), None).unwrap();
                        for _ in 0..40 {
                            tracing::error!(payload = "excluded", "shard error");
                        }
                    });
                });
            });
        });
        assert!(output.is_empty());
        let errors = recent.snapshot(0).unwrap();
        assert_eq!(errors.len(), 32);
        assert!(!serde_json::to_string(&errors).unwrap().contains("excluded"));
        assert!(recent.snapshot(1).unwrap().is_empty());
    }

    #[test]
    fn log_updates_preserve_the_attached_otel_exporter() {
        use opentelemetry::trace::TracerProvider as _;
        use opentelemetry_sdk::export::trace::{ExportResult, SpanData, SpanExporter};
        use std::future::Future;
        use std::pin::Pin;

        #[derive(Debug)]
        struct Exporter(Arc<Mutex<Vec<String>>>);

        impl SpanExporter for Exporter {
            fn export(
                &mut self,
                batch: Vec<SpanData>,
            ) -> Pin<Box<dyn Future<Output = ExportResult> + Send + 'static>> {
                self.0
                    .lock()
                    .extend(batch.into_iter().map(|span| span.name.into_owned()));
                Box::pin(async { Ok(()) })
            }
        }

        let exported = Arc::new(Mutex::new(Vec::new()));
        let provider = TracerProvider::builder()
            .with_simple_exporter(Exporter(exported.clone()))
            .build();
        let (dispatch, handle) = isolated_for_test();
        handle
            .otel
            .reload(Some(
                tracing_opentelemetry::layer().with_tracer(provider.tracer("test")),
            ))
            .unwrap();
        tracing::dispatcher::with_default(&dispatch, || {
            tracing::debug_span!("below_startup_filter").in_scope(|| {});
            let active = tracing::info_span!("before_filter_change");
            let _guard = active.enter();
            handle
                .apply_live(Some("warn"), Some(LogFormat::Json))
                .unwrap();
            tracing::info_span!("below_updated_filter").in_scope(|| {});
            tracing::warn_span!("after_filter_change").in_scope(|| {});
        });
        assert_eq!(
            *exported.lock(),
            ["after_filter_change", "before_filter_change"]
        );
    }
}
