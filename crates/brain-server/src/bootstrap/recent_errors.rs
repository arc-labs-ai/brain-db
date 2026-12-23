//! Bounded per-shard error callsites for administrative diagnostics.

use std::collections::VecDeque;
use std::sync::{Arc, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use brain_core::ShardId;
use parking_lot::Mutex;
use serde::Serialize;
use tracing::dispatcher::{Dispatch, WeakDispatch};
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id};
use tracing::{Event, Level, Metadata, Subscriber};
use tracing_subscriber::layer::{Context, Layer};
use tracing_subscriber::registry::{LookupSpan, Registry, Scope};

const SHARD_MODULE: &str = "brain_server::shard";
const HISTORY_LIMIT: usize = 32;

/// A recorded error callsite. Only static tracing metadata and time are retained.
#[derive(Clone, Debug, Serialize)]
pub struct RecentError {
    timestamp_unix_ms: u64,
    target: &'static str,
    module_path: Option<&'static str>,
    line: Option<u32>,
}

impl RecentError {
    fn new(metadata: &'static Metadata<'static>) -> Self {
        let timestamp_unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |time| {
                u64::try_from(time.as_millis()).unwrap_or(u64::MAX)
            });
        Self {
            timestamp_unix_ms,
            target: metadata.target(),
            module_path: metadata.module_path(),
            line: metadata.line(),
        }
    }
}

/// A failure to initialize the per-shard error histories.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ConfigureRecentErrorsError {
    #[error("invalid shard count for recent errors: {0}")]
    InvalidShardCount(usize),
    #[error("recent error histories have already been configured")]
    AlreadyConfigured,
}

/// Error histories indexed by the configured shard IDs.
#[derive(Default)]
pub struct RecentErrors {
    shards: OnceLock<Box<[Mutex<VecDeque<RecentError>>]>>,
}

impl RecentErrors {
    /// Initialize the shard slots once. Each deque allocates on its first error.
    pub fn configure(&self, shard_count: usize) -> Result<(), ConfigureRecentErrorsError> {
        if !(1..=usize::from(ShardId::MAX) + 1).contains(&shard_count) {
            return Err(ConfigureRecentErrorsError::InvalidShardCount(shard_count));
        }
        let mut configured_here = false;
        self.shards.get_or_init(|| {
            configured_here = true;
            (0..shard_count)
                .map(|_| Mutex::new(VecDeque::new()))
                .collect()
        });
        if configured_here {
            Ok(())
        } else {
            Err(ConfigureRecentErrorsError::AlreadyConfigured)
        }
    }

    /// Return errors in recording order, oldest first. Unknown shards return `None`.
    #[must_use]
    pub fn snapshot(&self, shard_id: ShardId) -> Option<Vec<RecentError>> {
        let history = self.history(shard_id)?;
        Some(history.lock().iter().cloned().collect())
    }

    fn history(&self, shard_id: ShardId) -> Option<&Mutex<VecDeque<RecentError>>> {
        self.shards.get()?.get(usize::from(shard_id))
    }

    fn record(&self, shard_id: ShardId, metadata: &'static Metadata<'static>) {
        let Some(history) = self.history(shard_id) else {
            return;
        };
        let mut errors = history.lock();
        if errors.capacity() == 0 {
            errors.reserve_exact(HISTORY_LIMIT);
        }
        if errors.len() == HISTORY_LIMIT {
            errors.pop_front();
        }
        errors.push_back(RecentError::new(metadata));
    }
}

/// Records ERROR callsites from the actual shard scope of each event.
pub struct RecentErrorLayer {
    recent: Arc<RecentErrors>,
    dispatch: OnceLock<WeakDispatch>,
}

impl RecentErrorLayer {
    #[must_use]
    pub fn new(recent: Arc<RecentErrors>) -> Self {
        Self {
            recent,
            dispatch: OnceLock::new(),
        }
    }

    /// Identify the shard span declared by the executor.
    #[must_use]
    pub fn is_shard_span(metadata: &Metadata<'_>) -> bool {
        metadata.is_span()
            && metadata.name() == "shard" // protocol-token: Brain's tracing span name
            && metadata.target() == SHARD_MODULE
            && metadata.module_path() == Some(SHARD_MODULE)
    }

    fn shard_in_scope<'a, S: LookupSpan<'a>>(mut scope: Scope<'a, S>) -> Option<ShardId> {
        let shard = scope.find(|span| Self::is_shard_span(span.metadata()))?;
        let extensions = shard.extensions();
        extensions.get::<ShardScope>().map(|scope| scope.0)
    }

    fn shard_for_filtered_parent(&self, parent: &Id) -> Option<ShardId> {
        // The capture filter may hide a parent kept by another layer.
        // Walk that registered span's real ancestry directly.
        let dispatch = self.dispatch.get()?.upgrade()?;
        let registry = dispatch.downcast_ref::<Registry>()?;
        let span = registry.span(parent)?;
        Self::shard_in_scope(span.scope())
    }
}

#[derive(Default)]
struct ShardIdVisitor(Option<ShardId>);

impl Visit for ShardIdVisitor {
    fn record_u64(&mut self, field: &Field, value: u64) {
        if field.name() == "shard_id" {
            self.0 = ShardId::try_from(value).ok();
        }
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        if field.name() == "shard_id" {
            self.0 = ShardId::try_from(value).ok();
        }
    }

    fn record_debug(&mut self, _: &Field, _: &dyn std::fmt::Debug) {}
}

struct ShardScope(ShardId);

impl<S> Layer<S> for RecentErrorLayer
where
    S: Subscriber + for<'lookup> LookupSpan<'lookup>,
{
    fn on_register_dispatch(&self, dispatch: &Dispatch) {
        let _ = self.dispatch.set(dispatch.downgrade());
    }

    fn on_new_span(&self, attrs: &Attributes<'_>, id: &Id, ctx: Context<'_, S>) {
        if !Self::is_shard_span(attrs.metadata()) {
            return;
        }
        let mut shard_id = ShardIdVisitor::default();
        attrs.record(&mut shard_id);
        if let (Some(shard_id), Some(span)) = (shard_id.0, ctx.span(id)) {
            span.extensions_mut().insert(ShardScope(shard_id));
        }
    }

    fn on_event(&self, event: &Event<'_>, ctx: Context<'_, S>) {
        let metadata = event.metadata();
        if *metadata.level() != Level::ERROR {
            return;
        }
        let current;
        let parent = if event.is_contextual() {
            current = ctx.current_span();
            current.id()
        } else {
            event.parent()
        };
        let Some(parent) = parent else {
            return;
        };
        let shard_id = match ctx.span_scope(parent) {
            Some(scope) => Self::shard_in_scope(scope),
            None => self.shard_for_filtered_parent(parent),
        };
        if let Some(shard_id) = shard_id {
            self.recent.record(shard_id, metadata);
        }
    }
}

#[cfg(test)]
mod tests {
    use tracing::callsite::{DefaultCallsite, Identifier};
    use tracing::field::FieldSet;
    use tracing::metadata::Kind;
    use tracing::{Span, Value};
    use tracing_subscriber::filter::{filter_fn, LevelFilter};
    use tracing_subscriber::prelude::*;

    use super::*;

    fn shard_span(shard_id: &dyn Value) -> Span {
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
        CALLSITE.register();
        Span::new(&META, &META.fields().value_set_all(&[Some(shard_id)]))
    }

    fn with_history(test: impl FnOnce(&RecentErrors)) {
        let history = Arc::new(RecentErrors::default());
        history.configure(2).unwrap();
        let subscriber =
            tracing_subscriber::registry().with(RecentErrorLayer::new(history.clone()));
        tracing::subscriber::with_default(subscriber, || test(&history));
    }

    #[test]
    fn configures_empty_shards_once() {
        let history = RecentErrors::default();
        assert!(history.snapshot(0).is_none());
        assert_eq!(
            history.configure(0),
            Err(ConfigureRecentErrorsError::InvalidShardCount(0))
        );
        let excess_shards = usize::from(ShardId::MAX) + 2;
        assert_eq!(
            history.configure(excess_shards),
            Err(ConfigureRecentErrorsError::InvalidShardCount(excess_shards))
        );
        history.configure(2).unwrap();
        assert!(history.snapshot(0).unwrap().is_empty());
        assert!(history.snapshot(1).unwrap().is_empty());
        assert!(history.snapshot(2).is_none());
        assert_eq!(history.history(0).unwrap().lock().capacity(), 0);
        assert_eq!(
            history.configure(1),
            Err(ConfigureRecentErrorsError::AlreadyConfigured)
        );
        assert!(history.snapshot(1).unwrap().is_empty());
    }

    #[test]
    fn evicts_the_oldest_errors_per_shard() {
        with_history(|history| {
            shard_span(&1_u64).in_scope(|| tracing::error!(target: "other", "other shard"));
            shard_span(&0_u64).in_scope(|| {
                tracing::error!(target: "first", "first");
                for _ in 0..HISTORY_LIMIT - 1 {
                    tracing::error!(target: "middle", "middle");
                }
                tracing::error!(target: "last", "last");
            });
            let shard = history.snapshot(0).unwrap();
            assert_eq!(shard.len(), HISTORY_LIMIT);
            assert_eq!(shard.first().unwrap().target, "middle");
            assert_eq!(shard.last().unwrap().target, "last");
            let other = history.snapshot(1).unwrap();
            assert_eq!(other.len(), 1);
            assert_eq!(other[0].target, "other");
        });
    }

    #[test]
    fn records_only_static_metadata_from_contextual_and_explicit_ancestry() {
        with_history(|history| {
            let contextual = shard_span(&0_u64);
            let explicit = shard_span(&1_i64);
            let explicit_child = tracing::info_span!(parent: &explicit, "child");
            let line = contextual.in_scope(|| {
                let line = tracing::info_span!("child").in_scope(|| {
                    let line = line!() + 1;
                    tracing::error!(
                        target: "contextual",
                        shard_id = 1,
                        key = "payload-value",
                        "message-value"
                    );
                    line
                });
                tracing::error!(target: "explicit", parent: &explicit_child, "explicit message");
                tracing::warn!(target: "warn", "non-error");
                line
            });

            let contextual_errors = history.snapshot(0).unwrap();
            assert_eq!(contextual_errors.len(), 1);
            let timestamp = contextual_errors[0].timestamp_unix_ms;
            assert!(timestamp > 0);
            assert_eq!(
                serde_json::to_value(&contextual_errors[0]).unwrap(),
                serde_json::json!({
                    "timestamp_unix_ms": timestamp,
                    "target": "contextual",
                    "module_path": module_path!(),
                    "line": line,
                })
            );
            let explicit_errors = history.snapshot(1).unwrap();
            assert_eq!(explicit_errors.len(), 1);
            assert_eq!(explicit_errors[0].target, "explicit");
        });
    }

    #[test]
    fn follows_parents_kept_by_another_layer() {
        let history = Arc::new(RecentErrors::default());
        history.configure(2).unwrap();
        let subscriber = tracing_subscriber::registry()
            .with(
                tracing_subscriber::fmt::layer()
                    .with_writer(std::io::sink)
                    .with_filter(LevelFilter::DEBUG),
            )
            .with(
                RecentErrorLayer::new(history.clone()).with_filter(filter_fn(|metadata| {
                    RecentErrorLayer::is_shard_span(metadata)
                        || (metadata.is_event() && *metadata.level() == Level::ERROR)
                })),
            );
        tracing::subscriber::with_default(subscriber, || {
            let explicit = shard_span(&1_u64);
            let child = tracing::debug_span!(parent: &explicit, "explicit child");
            assert!(!child.is_disabled());
            shard_span(&0_u64).in_scope(|| {
                tracing::error!(target: "explicit", parent: &child, "payload");
                child.in_scope(|| tracing::error!(target: "contextual", "payload"));
            });
        });
        assert!(history.snapshot(0).unwrap().is_empty());
        let errors = history.snapshot(1).unwrap();
        assert_eq!(errors.len(), 2);
        assert_eq!(errors[0].target, "explicit");
        assert_eq!(errors[1].target, "contextual");
    }

    #[test]
    fn ignores_errors_without_a_valid_shard_scope() {
        with_history(|history| {
            tracing::error!(shard_id = 0, "unscoped");
            tracing::info_span!(target: SHARD_MODULE, "shard", shard_id = 0_u64)
                .in_scope(|| tracing::error!("untrusted span"));
            shard_span(&2_u64).in_scope(|| tracing::error!("not a configured shard"));
            shard_span(&u64::MAX).in_scope(|| tracing::error!("not a representable shard"));
            shard_span(&-1_i64).in_scope(|| tracing::error!("negative id"));
            shard_span(&"0").in_scope(|| tracing::error!("non-numeric id"));
            shard_span(&0_u64).in_scope(|| {
                tracing::error!(parent: None, "explicit root");
            });
            assert!(history.snapshot(0).unwrap().is_empty());
            assert!(history.snapshot(1).unwrap().is_empty());
        });
    }
}
