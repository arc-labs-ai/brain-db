//! Top-level Prometheus body assembler.
//!
//! [`format()`] is the single entry point. Walks the supplied
//! [`Snapshot`] and produces the full `/metrics` body in a stable
//! order so dashboards / regex-based smoke tests stay deterministic.
//!
//! `Snapshot` is constructed by `admin::AdminState::metrics_snapshot`.
//! The indirection keeps `metrics::*` from depending on `admin::*`,
//! which matters for integration tests that mount metrics but not
//! admin (e.g. dispatch / connection / subscribe).

use std::fmt::Write as _;
use std::sync::atomic::Ordering;
use std::time::Instant;

use tracing::warn;

use super::exposition::{emit_header, emit_histogram, emit_info, emit_scalar};
use super::process::ProcessSnapshot;
use super::request::RequestMetrics;
use crate::config::Config;
use crate::connection::ConnectionMetrics;
use crate::shard::{RegistrySample, ShardHandle};

/// Compile-time build identifiers exposed via `brain_build_info`.
#[derive(Clone, Copy, Debug)]
pub struct BuildInfo {
    pub version: &'static str,
    pub git_commit: &'static str,
}

/// Loose-reference snapshot of everything the exposition reads.
/// Built by callers (e.g. `admin::AdminState::metrics_snapshot`) and
/// handed to [`format()`]. Borrows everything to avoid clones on the
/// scrape path.
pub struct Snapshot<'a> {
    pub build_info: BuildInfo,
    pub started_at: Instant,
    pub started_at_unix_secs: u64,
    pub shards: &'a [ShardHandle],
    pub connections: &'a ConnectionMetrics,
    pub request_metrics: &'a RequestMetrics,
    pub telemetry_switches: &'a brain_telemetry::TelemetrySwitches,
    /// Read-only borrow of the loaded config, surfaces as
    /// `brain_config_info` labels.
    pub config: &'a Config,
}

/// Render the full `/metrics` body. Async because per-shard
/// scheduler snapshots are awaited via the same flume request-channel
/// the rest of the admin layer uses.
pub async fn format(snap: &Snapshot<'_>) -> String {
    let mut s = String::with_capacity(4096);

    emit_build_info(&mut s, snap.build_info);
    emit_config_info(&mut s, snap.config);
    emit_up(&mut s);
    emit_shards_total(&mut s, snap.shards);
    emit_derivation_admission(&mut s);
    emit_provider_limiters(&mut s);
    emit_derivation_timing(&mut s);
    emit_connection_basic(&mut s, snap.connections);
    emit_process_uptime(&mut s, snap.started_at, snap.started_at_unix_secs);
    emit_process_resource(&mut s);
    emit_worker_counters(&mut s, snap.shards).await;
    emit_storage_gauges(&mut s, snap.shards).await;
    emit_extraction_queue_gauges(&mut s, snap.shards).await;
    emit_space_registry_metrics(&mut s, snap.shards).await;
    #[cfg(feature = "telemetry")]
    {
        emit_header(
            &mut s,
            "brain_telemetry_enabled",
            "Runtime telemetry switches.",
            "gauge",
        );
        for (name, enabled) in [
            ("counters", snap.telemetry_switches.counters_enabled()),
            ("tracing", snap.telemetry_switches.tracing_enabled()),
        ] {
            let _result = writeln!(
                s,
                "brain_telemetry_enabled{{switch=\"{name}\"}} {}",
                u8::from(enabled)
            );
        }
        emit_shard_telemetry(&mut s, snap.shards, snap.request_metrics).await;
    }
    emit_auto_edge_metrics(&mut s, snap.shards);
    emit_extractor_metrics(&mut s, snap.shards);
    snap.request_metrics.expose_extraction_worker(&mut s);
    emit_temporal_edge_metrics(&mut s, snap.shards);
    emit_causal_edge_metrics(&mut s, snap.shards);
    emit_space_consolidation_metrics(&mut s, snap.shards);
    emit_cue_cache_metrics(&mut s, snap.shards);
    emit_confidence_sweep_metrics(&mut s, snap.shards);
    emit_llm_cache_sweep_metrics(&mut s, snap.shards);
    emit_retriever_metrics(&mut s, snap.shards);
    emit_query_metrics(&mut s, snap.shards);
    emit_read_degrade_metrics(&mut s);
    emit_writer_metrics(&mut s, snap.shards);
    emit_tracing_metrics(&mut s);

    s
}

/// OpenTelemetry trace-pipeline self-metrics. Process-global (the OTel
/// error handler is a singleton), so this reads the shared counters
/// directly rather than from the per-server `Snapshot`.
fn emit_tracing_metrics(out: &mut String) {
    let m = super::otel::global();
    emit_header(
        out,
        "brain_tracing_spans_dropped_total",
        "Spans dropped because the OTLP export buffer was full.",
        "counter",
    );
    let _ = writeln!(
        out,
        "brain_tracing_spans_dropped_total {}",
        m.spans_dropped.get()
    );

    emit_header(
        out,
        "brain_tracing_export_errors_total",
        "OTLP export attempts that failed or timed out.",
        "counter",
    );
    let _ = writeln!(
        out,
        "brain_tracing_export_errors_total {}",
        m.export_errors.get()
    );
}

fn emit_build_info(out: &mut String, info: BuildInfo) {
    emit_header(out, "brain_build_info", "Build information.", "gauge");
    let labels = format!(
        "{{version=\"{v}\",git_commit=\"{g}\"}}",
        v = info.version,
        g = info.git_commit,
    );
    emit_info(out, "brain_build_info", &labels);
}

/// `brain_config_info`. Value is always 1; the
/// information rides in labels. Cardinality stays bounded because
/// every label value is a config knob, not user input.
fn emit_config_info(out: &mut String, cfg: &Config) {
    emit_header(
        out,
        "brain_config_info",
        "Loaded config — knobs that affect runtime behaviour.",
        "gauge",
    );
    let labels = format!(
        "{{shard_count=\"{sc}\",arena_capacity_bytes=\"{arena}\",hnsw_m=\"{m}\",embedder_model=\"{em}\"}}",
        sc = cfg.storage.shards(),
        arena = cfg.shard.arena_capacity_bytes,
        m = cfg.hnsw.m,
        em = cfg.embedder.model(),
    );
    emit_info(out, "brain_config_info", &labels);
}

fn emit_up(out: &mut String) {
    emit_header(
        out,
        "brain_up",
        "Server liveness; 1 if accepting requests.",
        "gauge",
    );
    let _ = writeln!(out, "brain_up 1");
}

fn emit_shards_total(out: &mut String, shards: &[ShardHandle]) {
    emit_header(
        out,
        "brain_shards_total",
        "Number of configured shards.",
        "gauge",
    );
    let _ = writeln!(out, "brain_shards_total {}", shards.len());
}

/// Where derivation records' ordered commits spend their time, one series
/// per commit stage, and the memories those records held.
fn emit_derivation_commit_stages(out: &mut String) {
    use brain_core::derivation_timing::{self, CommitStage, COMMIT_BUCKETS_US};

    const COMMIT: &str = "brain_derivation_commit_stage_seconds";
    emit_header(
        out,
        COMMIT,
        "Time one derivation record's ordered commit spent in each stage, in seconds.",
        "histogram",
    );
    for stage in CommitStage::ALL {
        let label = stage.label();
        let (bins, sum) = derivation_timing::commit_histogram(stage);
        let mut count = 0;
        for (bound, bin) in COMMIT_BUCKETS_US.into_iter().zip(bins) {
            count += bin;
            let seconds = bound as f64 / 1_000_000.0;
            let _ = writeln!(
                out,
                "{COMMIT}_bucket{{stage=\"{label}\",le=\"{seconds}\"}} {count}"
            );
        }
        count += bins[COMMIT_BUCKETS_US.len()];
        let _ = writeln!(
            out,
            "{COMMIT}_bucket{{stage=\"{label}\",le=\"+Inf\"}} {count}"
        );
        let _ = writeln!(out, "{COMMIT}_count{{stage=\"{label}\"}} {count}");
        let _ = writeln!(out, "{COMMIT}_sum{{stage=\"{label}\"}} {sum}");
    }
    emit_header(
        out,
        "brain_derivation_commit_members_total",
        "Memories in the derivation records whose commit stages were timed.",
        "counter",
    );
    emit_scalar(
        out,
        "brain_derivation_commit_members_total",
        derivation_timing::commit_members(),
    );
}

/// How prepared derivation results resolved their identities: results per
/// path other than the exact name, and non-exact resolutions per result.
fn emit_derivation_identity_paths(out: &mut String) {
    use brain_core::derivation_timing::{self, IdentityPath, IDENTITY_PATH_BUCKETS};

    const PATHS: &str = "brain_derivation_identity_path_results_total";
    emit_header(
        out,
        PATHS,
        "Prepared derivation results with at least one identity resolved by the path, other than the exact name.",
        "counter",
    );
    for path in IdentityPath::ALL {
        let _ = writeln!(
            out,
            "{PATHS}{{path=\"{}\"}} {}",
            path.label(),
            derivation_timing::identity_path_results(path)
        );
    }
    emit_header(
        out,
        "brain_derivation_identity_order_sensitive_results_total",
        "Prepared derivation results with any identity resolution other than the exact name, partial-name misses included.",
        "counter",
    );
    emit_scalar(
        out,
        "brain_derivation_identity_order_sensitive_results_total",
        derivation_timing::identity_order_sensitive_results(),
    );
    const NON_EXACT: &str = "brain_derivation_identity_non_exact_resolutions";
    emit_header(
        out,
        NON_EXACT,
        "Identity resolutions per prepared derivation result that decided an entity other than by its exact name.",
        "histogram",
    );
    let (bins, sum) = derivation_timing::identity_non_exact_histogram();
    let mut count = 0;
    for (bound, bin) in IDENTITY_PATH_BUCKETS.into_iter().zip(bins) {
        count += bin;
        let _ = writeln!(out, "{NON_EXACT}_bucket{{le=\"{bound}\"}} {count}");
    }
    count += bins[IDENTITY_PATH_BUCKETS.len()];
    let _ = writeln!(out, "{NON_EXACT}_bucket{{le=\"+Inf\"}} {count}");
    let _ = writeln!(out, "{NON_EXACT}_count {count}");
    let _ = writeln!(out, "{NON_EXACT}_sum {sum}");
}

/// How derivation results reached their commits so far: WAL data syncs,
/// derivation group commits, and results held back for a later group.
fn emit_commit_counts(out: &mut String) {
    use brain_core::commit_counts::{self, HeldBack};

    emit_header(out, "brain_wal_syncs_total", "WAL data syncs.", "counter");
    emit_scalar(
        out,
        "brain_wal_syncs_total",
        brain_storage::wal::wal_syncs(),
    );
    emit_header(
        out,
        "brain_derivation_group_commits_total",
        "Derivation group commits: records whose members applied in one metadata transaction.",
        "counter",
    );
    emit_scalar(
        out,
        "brain_derivation_group_commits_total",
        commit_counts::group_commits(),
    );
    const HELD: &str = "brain_derivation_group_held_back_total";
    emit_header(
        out,
        HELD,
        "Prepared derivation results a commit group held back for a later group, by cause.",
        "counter",
    );
    for cause in HeldBack::ALL {
        let _ = writeln!(
            out,
            "{HELD}{{cause=\"{}\"}} {}",
            cause.label(),
            commit_counts::held_back_results(cause)
        );
    }
}

fn emit_derivation_timing(out: &mut String) {
    use brain_core::derivation_timing::{self, InFlight, Outcome, Stage, BUCKETS_MS};

    const LATENCY: &str = "brain_derivation_stage_duration_seconds";
    emit_header(
        out,
        LATENCY,
        "Write-time derivation stage latency in seconds.",
        "histogram",
    );
    for stage in Stage::ALL {
        let stage_label = stage.label();
        for outcome in Outcome::ALL {
            let outcome_label = outcome.label();
            let (bins, sum) = derivation_timing::histogram(stage, outcome);
            let mut count = 0;
            for (bound, bin) in BUCKETS_MS.into_iter().zip(bins) {
                count += bin;
                let seconds = bound as f64 / 1_000.0;
                let _ = writeln!(out, "{LATENCY}_bucket{{stage=\"{stage_label}\",outcome=\"{outcome_label}\",le=\"{seconds}\"}} {count}");
            }
            count += bins[BUCKETS_MS.len()];
            let _ = writeln!(out, "{LATENCY}_bucket{{stage=\"{stage_label}\",outcome=\"{outcome_label}\",le=\"+Inf\"}} {count}");
            let _ = writeln!(
                out,
                "{LATENCY}_count{{stage=\"{stage_label}\",outcome=\"{outcome_label}\"}} {count}"
            );
            let _ = writeln!(
                out,
                "{LATENCY}_sum{{stage=\"{stage_label}\",outcome=\"{outcome_label}\"}} {sum}"
            );
        }
    }
    emit_derivation_commit_stages(out);
    emit_derivation_identity_paths(out);
    emit_commit_counts(out);
    const IN_FLIGHT: &str = "brain_derivation_in_flight";
    emit_header(
        out,
        IN_FLIGHT,
        "Active compose calls and occupied extraction window slots.",
        "gauge",
    );
    for (label, value) in [("compose", InFlight::Compose), ("window", InFlight::Window)] {
        let _ = writeln!(out, "{IN_FLIGHT}{{kind=\"{label}\"}} {}", value.count());
    }
    emit_header(
        out,
        "brain_classifier_grouped_queue_depth",
        "Grouped detection requests waiting for a classifier lane.",
        "gauge",
    );
    emit_scalar(
        out,
        "brain_classifier_grouped_queue_depth",
        brain_workers::grouped_queue_depth(),
    );
    let (safety_net, throttles) = derivation_timing::counters();
    emit_header(
        out,
        "brain_derivation_safety_net_runs_total",
        "Targeted follow-up compose calls.",
        "counter",
    );
    emit_scalar(out, "brain_derivation_safety_net_runs_total", safety_net);
    const UNCITED: &str = "brain_derivation_offer_uncited_overlap_total";
    emit_header(
        out,
        UNCITED,
        "Memories committed stating or denying an offered cell's value outside the cell after one more composition.",
        "counter",
    );
    for outcome in derivation_timing::UncitedRestatement::ALL {
        let _ = writeln!(
            out,
            "{UNCITED}{{outcome=\"{}\"}} {}",
            outcome.label(),
            derivation_timing::uncited_restatements(outcome)
        );
    }
    const MISFILED: &str = "brain_derivation_misfiled_object_total";
    emit_header(
        out,
        MISFILED,
        "Memories composed again for filing a party or place as an action's object while a thing its words name filled no role.",
        "counter",
    );
    for outcome in derivation_timing::MisfiledObject::ALL {
        let _ = writeln!(
            out,
            "{MISFILED}{{outcome=\"{}\"}} {}",
            outcome.label(),
            derivation_timing::misfiled_objects(outcome)
        );
    }
    const REPAIRED: &str = "brain_derivation_binding_repairs_total";
    emit_header(
        out,
        REPAIRED,
        "Composed bindings corrected before filing: a non-agent holder of an agent dropped.",
        "counter",
    );
    for repair in derivation_timing::BindingRepair::ALL {
        let _ = writeln!(
            out,
            "{REPAIRED}{{repair=\"{}\"}} {}",
            repair.label(),
            derivation_timing::binding_repairs(repair)
        );
    }
    const REFUSED: &str = "brain_derivation_claims_refused_total";
    emit_header(
        out,
        REFUSED,
        "Extracted facts committed with no claim, by the projection check that refused them.",
        "counter",
    );
    for check in derivation_timing::ClaimRefusal::ALL {
        let _ = writeln!(
            out,
            "{REFUSED}{{check=\"{}\"}} {}",
            check.label(),
            derivation_timing::claims_refused_total(check)
        );
    }
    const UNRESOLVED: &str = "brain_derivation_unresolved_pro_forms_total";
    emit_header(
        out,
        UNRESOLVED,
        "Pro-form roles a first composition left naming nothing: re-asked, then resolved, dropped or refusing their fact in the committed composition.",
        "counter",
    );
    for outcome in derivation_timing::UnresolvedProForm::ALL {
        let _ = writeln!(
            out,
            "{UNRESOLVED}{{outcome=\"{}\"}} {}",
            outcome.label(),
            derivation_timing::unresolved_pro_forms(outcome)
        );
    }
    const CITED: &str = "brain_derivation_known_entity_citations_total";
    emit_header(
        out,
        CITED,
        "Roles citing one of the space's known entities, per decoded composition: filed under the entity or dropped.",
        "counter",
    );
    for outcome in derivation_timing::KnownEntityCitation::ALL {
        let _ = writeln!(
            out,
            "{CITED}{{outcome=\"{}\"}} {}",
            outcome.label(),
            derivation_timing::known_entity_citations(outcome)
        );
    }
    emit_header(
        out,
        "brain_llm_provider_throttles_total",
        "Rate-limit responses from completion providers.",
        "counter",
    );
    emit_scalar(out, "brain_llm_provider_throttles_total", throttles);
}

/// Each provider key's adaptive call window, summed per dialect and model.
///
/// Keys are credentials, so they are never a label: one series per
/// (provider, model) adds up every key serving it.
fn emit_provider_limiters(out: &mut String) {
    use std::collections::BTreeMap;

    #[derive(Default)]
    struct Sum {
        keys: u64,
        window: u64,
        in_flight: u64,
        waiting: u64,
        throttles: [u64; 5],
        paused_ms: u64,
        overloaded: u64,
    }

    let mut sums: BTreeMap<(&'static str, String), Sum> = BTreeMap::new();
    for summary in brain_llm::providers::pool::global().limiter_summaries() {
        let sum = sums
            .entry((summary.label.provider, summary.label.model.to_string()))
            .or_default();
        sum.keys += 1;
        sum.window += u64::from(summary.limit.window);
        sum.in_flight += u64::from(summary.limit.in_flight);
        sum.waiting += summary.waiting as u64;
        for (total, count) in sum.throttles.iter_mut().zip(summary.limit.throttles) {
            *total += count;
        }
        sum.paused_ms += summary.limit.paused_ms;
        sum.overloaded += summary.overloaded;
    }
    type Series = (&'static str, &'static str, fn(&Sum) -> u64);
    let gauges: [Series; 5] = [
        (
            "brain_llm_provider_keys",
            "Provider keys with a call window.",
            |sum| sum.keys,
        ),
        (
            "brain_llm_provider_window_calls",
            "Calls the provider keys' adaptive windows admit at once.",
            |sum| sum.window,
        ),
        (
            "brain_llm_provider_window_in_flight",
            "Calls the provider keys hold right now.",
            |sum| sum.in_flight,
        ),
        (
            "brain_llm_provider_window_waiting",
            "Calls queued for a slot in a provider key's window.",
            |sum| sum.waiting,
        ),
        (
            "brain_llm_provider_paused_ms_total",
            "Milliseconds provider keys were paused by a provider's retry-after.",
            |sum| sum.paused_ms,
        ),
    ];
    for (name, help, read) in gauges {
        let kind = if name.ends_with("_total") {
            "counter"
        } else {
            "gauge"
        };
        emit_header(out, name, help, kind);
        for ((provider, model), sum) in &sums {
            let _ = writeln!(
                out,
                "{name}{{provider=\"{provider}\",model=\"{}\"}} {}",
                escape_label(model),
                read(sum)
            );
        }
    }
    emit_header(
        out,
        "brain_llm_provider_refusals_total",
        "Capacity refusals from providers, by kind: rate, ramp, overloaded, spend_cap, refused.",
        "counter",
    );
    for ((provider, model), sum) in &sums {
        for throttle in brain_llm::providers::limiter::Throttle::ALL {
            let _ = writeln!(
                out,
                "brain_llm_provider_refusals_total{{provider=\"{provider}\",model=\"{}\",kind=\"{}\"}} {}",
                escape_label(model),
                throttle.as_str(),
                sum.throttles[throttle.index()]
            );
        }
    }
    emit_header(
        out,
        "brain_llm_provider_overloaded_total",
        "Calls refused before sending because a provider key's window could not admit them in time.",
        "counter",
    );
    for ((provider, model), sum) in &sums {
        let _ = writeln!(
            out,
            "brain_llm_provider_overloaded_total{{provider=\"{provider}\",model=\"{}\"}} {}",
            escape_label(model),
            sum.overloaded
        );
    }
}

/// What provider calls are holding right now, and the most they ever held.
///
/// Process-global, with no shard label: shards are share-nothing for data but
/// face one provider over one connection pool, so this pressure belongs to the
/// process.
///
/// `peak_bytes` is the operative number. Derivation admission is bounded by a
/// hand-chosen count today, which cannot use a large machine and says nothing
/// about what a call costs on a small one — a long text with a big response
/// schema and a one-liner are not the same load at the same count. Sizing a
/// memory budget to replace that bound needs the footprint measured first,
/// and this is that measurement.
fn emit_derivation_admission(out: &mut String) {
    let meter = brain_llm::inflight::global();
    emit_header(
        out,
        "brain_llm_calls_in_flight",
        "Provider calls currently outstanding.",
        "gauge",
    );
    let _ = writeln!(out, "brain_llm_calls_in_flight {}", meter.llm().holds());
    emit_header(
        out,
        "brain_llm_bytes_in_flight",
        "Request payload bytes currently outstanding across provider calls.",
        "gauge",
    );
    let _ = writeln!(out, "brain_llm_bytes_in_flight {}", meter.llm().bytes());
    emit_header(
        out,
        "brain_llm_peak_calls_in_flight",
        "Most provider calls ever outstanding at once, since start.",
        "gauge",
    );
    let _ = writeln!(
        out,
        "brain_llm_peak_calls_in_flight {}",
        meter.llm().peak_holds()
    );
    let admission = brain_llm::admission::global();
    emit_header(
        out,
        "brain_derivation_admission_budget_bytes",
        "Bytes derivation may hold at once, across BOTH in-flight provider payloads and prepared context.",
        "gauge",
    );
    let _ = writeln!(
        out,
        "brain_derivation_admission_budget_bytes {}",
        admission.budget_bytes()
    );
    emit_header(
        out,
        "brain_derivation_admission_available_bytes",
        "Budget still admittable right now; sustained zero means derivation is waiting on memory.",
        "gauge",
    );
    let _ = writeln!(
        out,
        "brain_derivation_admission_available_bytes {}",
        admission.available_bytes()
    );
    emit_header(
        out,
        "brain_llm_peak_bytes_in_flight",
        "Most request payload bytes ever outstanding at once, since start.",
        "gauge",
    );
    let _ = writeln!(
        out,
        "brain_llm_peak_bytes_in_flight {}",
        meter.llm().peak_bytes()
    );

    // Prep occupancy, metered apart from provider payloads because the
    // remedies differ: payload pressure is relieved by narrowing LLM
    // fan-out, prep pressure by narrowing the batch or the neighbour
    // fan-out that feeds it. They are admitted against ONE budget, so
    // the combined gauge below is the figure that budget actually
    // bounds — neither pool alone tells an operator how close
    // derivation is to parking.
    emit_header(
        out,
        "brain_derivation_prep_holds_in_flight",
        "Prepared-context reservations currently outstanding.",
        "gauge",
    );
    let _ = writeln!(
        out,
        "brain_derivation_prep_holds_in_flight {}",
        meter.prep().holds()
    );
    emit_header(
        out,
        "brain_derivation_prep_bytes_in_flight",
        "Bytes of prepared context (neighbour texts, candidate embeddings) currently held.",
        "gauge",
    );
    let _ = writeln!(
        out,
        "brain_derivation_prep_bytes_in_flight {}",
        meter.prep().bytes()
    );
    emit_header(
        out,
        "brain_derivation_prep_peak_bytes_in_flight",
        "Most prepared-context bytes ever held at once, since start.",
        "gauge",
    );
    let _ = writeln!(
        out,
        "brain_derivation_prep_peak_bytes_in_flight {}",
        meter.prep().peak_bytes()
    );
    emit_header(
        out,
        "brain_derivation_bytes_in_flight",
        "Payload plus prepared-context bytes held together; this is what the admission budget bounds.",
        "gauge",
    );
    let _ = writeln!(out, "brain_derivation_bytes_in_flight {}", meter.bytes());
}

fn emit_connection_basic(out: &mut String, connections: &ConnectionMetrics) {
    emit_header(
        out,
        "brain_connections_active",
        "Currently in-flight client connections.",
        "gauge",
    );
    let _ = writeln!(
        out,
        "brain_connections_active {}",
        connections.active.load(Ordering::Relaxed),
    );

    emit_header(
        out,
        "brain_connections_total",
        "Total accepted client connections since startup.",
        "counter",
    );
    let _ = writeln!(
        out,
        "brain_connections_total {}",
        connections.total.load(Ordering::Relaxed),
    );

    emit_header(
        out,
        "brain_connections_rejected_total",
        "Connections shed at accept time by the admission gate (global or per-IP cap).",
        "counter",
    );
    let _ = writeln!(
        out,
        "brain_connections_rejected_total {}",
        connections.rejected.load(Ordering::Relaxed),
    );

    // Connection-extended families: `brain_frame_size_bytes` histogram is
    // still deferred.
    emit_header(
        out,
        "brain_connections_closed_total",
        "Connections closed by reason.",
        "counter",
    );
    for (i, reason) in crate::connection::CLOSE_REASONS.iter().enumerate() {
        let labels = format!("{{reason=\"{reason}\"}}");
        let v = connections.closed_by_reason[i].load(Ordering::Relaxed);
        let _ = writeln!(out, "brain_connections_closed_total{labels} {v}");
    }

    emit_header(
        out,
        "brain_frame_send_total",
        "Total outbound frames since startup.",
        "counter",
    );
    let _ = writeln!(
        out,
        "brain_frame_send_total {}",
        connections.frame_send_total.load(Ordering::Relaxed),
    );

    emit_header(
        out,
        "brain_frame_recv_total",
        "Total inbound frames since startup.",
        "counter",
    );
    let _ = writeln!(
        out,
        "brain_frame_recv_total {}",
        connections.frame_recv_total.load(Ordering::Relaxed),
    );

    // Frame size histograms (raw-mode; `_sum` is the true byte
    // total).
    emit_header(
        out,
        "brain_frame_size_bytes",
        "Per-frame wire size in bytes (header + payload), by direction.",
        "histogram",
    );
    emit_histogram(
        out,
        "brain_frame_size_bytes",
        "direction=\"send\"",
        &connections.frame_send_bytes,
    );
    emit_histogram(
        out,
        "brain_frame_size_bytes",
        "direction=\"recv\"",
        &connections.frame_recv_bytes,
    );
}

/// `/proc/self`-derived resource metrics.
/// Sampled fresh on every scrape; missing fields are skipped so a
/// `/proc` access failure doesn't pollute dashboards with zeros.
fn emit_process_resource(out: &mut String) {
    let snap = ProcessSnapshot::capture();

    if let Some(secs) = snap.cpu_seconds {
        emit_header(
            out,
            "process_cpu_seconds_total",
            "Total process CPU time (user + system).",
            "counter",
        );
        // Sub-second precision: write as decimal.
        let _ = writeln!(out, "process_cpu_seconds_total {secs}");
    }
    if let Some(bytes) = snap.memory_resident_bytes {
        emit_header(
            out,
            "process_memory_resident_bytes",
            "Resident set size (RSS) of the process.",
            "gauge",
        );
        emit_scalar(out, "process_memory_resident_bytes", bytes);
    }
    if let Some(bytes) = snap.memory_virtual_bytes {
        emit_header(
            out,
            "process_memory_virtual_bytes",
            "Virtual memory size of the process.",
            "gauge",
        );
        emit_scalar(out, "process_memory_virtual_bytes", bytes);
    }
    if let Some(count) = snap.open_fds {
        emit_header(out, "process_open_fds", "Open file descriptors.", "gauge");
        emit_scalar(out, "process_open_fds", count);
    }
}

fn emit_process_uptime(out: &mut String, started_at: Instant, started_at_unix_secs: u64) {
    let uptime_secs = started_at.elapsed().as_secs();
    emit_header(
        out,
        "process_uptime_seconds",
        "Process uptime since admin server start.",
        "counter",
    );
    emit_scalar(out, "process_uptime_seconds", uptime_secs);

    emit_header(
        out,
        "process_start_time_seconds",
        "Unix timestamp of process start (seconds).",
        "gauge",
    );
    emit_scalar(out, "process_start_time_seconds", started_at_unix_secs);
}

async fn emit_worker_counters(out: &mut String, shards: &[ShardHandle]) {
    emit_header(
        out,
        "brain_worker_cycles_total",
        "Worker cycles completed.",
        "counter",
    );
    emit_header(
        out,
        "brain_worker_processed_total",
        "Items processed by the worker.",
        "counter",
    );
    emit_header(
        out,
        "brain_worker_errors_total",
        "Worker cycle errors.",
        "counter",
    );
    emit_header(
        out,
        "brain_worker_last_run_unixtime",
        "Unix-time of the worker's last attempted cycle (success, error, or caught panic).",
        "gauge",
    );
    emit_header(
        out,
        "brain_worker_panics_total",
        "Worker cycles that panicked (a subset of errors_total). Nonzero is worth alerting on.",
        "counter",
    );
    emit_header(
        out,
        "brain_worker_pending_work",
        "Worker's last-observed estimate of outstanding work items.",
        "gauge",
    );
    emit_header(
        out,
        "brain_worker_cycle_duration_ms",
        "Duration of the worker's most recent successful cycle, in milliseconds.",
        "gauge",
    );

    for shard in shards.iter() {
        let shard_id = shard.shard_id();
        match shard.scheduler_snapshot().await {
            Ok(snapshot) => {
                let mut workers = snapshot;
                workers.sort_by_key(|(name, _, _)| *name);
                for (name, _kind, snap) in workers {
                    let _ = writeln!(
                        out,
                        "brain_worker_cycles_total{{shard=\"{shard_id}\",worker=\"{name}\"}} {}",
                        snap.cycles_total
                    );
                    let _ = writeln!(
                        out,
                        "brain_worker_processed_total{{shard=\"{shard_id}\",worker=\"{name}\"}} {}",
                        snap.processed_total
                    );
                    let _ = writeln!(
                        out,
                        "brain_worker_errors_total{{shard=\"{shard_id}\",worker=\"{name}\"}} {}",
                        snap.errors_total
                    );
                    let _ = writeln!(
                        out,
                        "brain_worker_last_run_unixtime{{shard=\"{shard_id}\",worker=\"{name}\"}} {}",
                        snap.last_run_unix_secs
                    );
                    let _ = writeln!(
                        out,
                        "brain_worker_panics_total{{shard=\"{shard_id}\",worker=\"{name}\"}} {}",
                        snap.panics_total
                    );
                    let _ = writeln!(
                        out,
                        "brain_worker_pending_work{{shard=\"{shard_id}\",worker=\"{name}\"}} {}",
                        snap.pending_work_estimate
                    );
                    let _ = writeln!(
                        out,
                        "brain_worker_cycle_duration_ms{{shard=\"{shard_id}\",worker=\"{name}\"}} {}",
                        snap.last_cycle_duration_ms
                    );
                }
            }
            Err(e) => {
                warn!(shard_id, error = %e, "scheduler_snapshot failed");
            }
        }
    }
}

/// Per-shard storage-footprint gauges. Sampled per-shard via
/// [`ShardHandle::storage_stats`], which stats the WAL directory and
/// `metadata.redb`. Operators watch these for "approaching capacity".
async fn emit_storage_gauges(out: &mut String, shards: &[ShardHandle]) {
    emit_header(
        out,
        "brain_wal_size_bytes",
        "Total bytes across the shard's WAL segment files.",
        "gauge",
    );
    emit_header(
        out,
        "brain_wal_segments",
        "Number of WAL segment files on disk.",
        "gauge",
    );
    emit_header(
        out,
        "brain_metadata_size_bytes",
        "Byte size of the shard's metadata.redb file.",
        "gauge",
    );
    for shard in shards.iter() {
        let shard_id = shard.shard_id();
        match shard.storage_stats().await {
            Ok(st) => {
                let _ = writeln!(
                    out,
                    "brain_wal_size_bytes{{shard=\"{shard_id}\"}} {}",
                    st.wal_size_bytes
                );
                let _ = writeln!(
                    out,
                    "brain_wal_segments{{shard=\"{shard_id}\"}} {}",
                    st.wal_segments
                );
                let _ = writeln!(
                    out,
                    "brain_metadata_size_bytes{{shard=\"{shard_id}\"}} {}",
                    st.metadata_size_bytes
                );
            }
            Err(e) => {
                warn!(shard_id, error = %e, "storage_stats failed");
            }
        }
    }
}

/// Per-shard derivation backlog — the durable extraction queue, which
/// is where writes wait to become statements, entities and relations.
///
/// Separate family from `brain_extractor_*`: those are worker counters
/// that vanish when the worker is off, while the queue is a table on
/// disk that keeps growing exactly then. Depth is the leading indicator
/// (writes arrive far faster than derivation drains); age says how far
/// a workspace has already drifted from its own data.
///
/// A shard whose metadata read failed emits no rows rather than zeros —
/// `absent()` is a legible gap, a fabricated `0` is a silent all-clear.
async fn emit_extraction_queue_gauges(out: &mut String, shards: &[ShardHandle]) {
    emit_header(
        out,
        "brain_extraction_catch_up_pending",
        "Memories awaiting a complete detection and derivation after a detection failure.",
        "gauge",
    );
    emit_header(
        out,
        "brain_extraction_queue_depth",
        "Memories durably queued for derivation, awaiting the extractor worker.",
        "gauge",
    );
    emit_header(
        out,
        "brain_extraction_queue_oldest_age_seconds",
        "Seconds the oldest memory in the derivation queue has been waiting.",
        "gauge",
    );
    for shard in shards.iter() {
        let shard_id = shard.shard_id();
        match shard.extraction_backlog().await {
            Ok(Some(backlog)) => {
                if let Some(pending) = backlog.catch_up_pending {
                    let _ = writeln!(
                        out,
                        "brain_extraction_catch_up_pending{{shard=\"{shard_id}\"}} {pending}"
                    );
                }
                let _ = writeln!(
                    out,
                    "brain_extraction_queue_depth{{shard=\"{shard_id}\"}} {}",
                    backlog.depth
                );
                let _ = writeln!(
                    out,
                    "brain_extraction_queue_oldest_age_seconds{{shard=\"{shard_id}\"}} {}",
                    backlog.oldest_age_secs
                );
            }
            Ok(None) => {
                warn!(
                    shard_id,
                    "extraction backlog unavailable; emitting no series"
                );
            }
            Err(e) => {
                warn!(shard_id, error = %e, "extraction_backlog failed");
            }
        }
    }
}

/// Per-shard space registry families: slots by state, the residency
/// ledger's reserved bytes, the deepest write lane, the registry's counters
/// and its lane and retirement timings. Labels are `shard` plus a bounded
/// enum (`state`, `cause`, `outcome`); no series names a space.
///
/// A shard that does not answer emits no rows rather than zeros.
async fn emit_space_registry_metrics(out: &mut String, shards: &[ShardHandle]) {
    let mut samples = Vec::with_capacity(shards.len());
    for shard in shards {
        let shard_id = shard.shard_id();
        match shard.space_registry_sample().await {
            Ok(sample) => samples.push((shard_id, sample)),
            Err(e) => warn!(shard_id, error = %e, "space_registry_sample failed"),
        }
    }
    render_space_registry_metrics(out, &samples);
}

fn render_space_registry_metrics(
    out: &mut String,
    samples: &[(brain_core::ShardId, RegistrySample)],
) {
    emit_header(
        out,
        "brain_space_slots",
        "Space registry slots by state.",
        "gauge",
    );
    for (shard_id, sample) in samples {
        for (state, count) in sample.slots() {
            let _ = writeln!(
                out,
                "brain_space_slots{{shard=\"{shard_id}\",state=\"{state}\"}} {count}"
            );
        }
    }

    emit_header(
        out,
        "brain_space_resident_reserved_bytes",
        "Bytes the space residency ledger holds for resident and draining spaces.",
        "gauge",
    );
    for (shard_id, sample) in samples {
        let _ = writeln!(
            out,
            "brain_space_resident_reserved_bytes{{shard=\"{shard_id}\"}} {}",
            sample.reserved_bytes()
        );
    }

    emit_header(
        out,
        "brain_space_footprint_bytes",
        "Heap bytes the resident spaces' published structures hold, by structure.",
        "gauge",
    );
    for (shard_id, sample) in samples {
        for (structure, bytes) in sample.footprint().bytes() {
            let _ = writeln!(
                out,
                "brain_space_footprint_bytes{{shard=\"{shard_id}\",structure=\"{structure}\"}} {bytes}"
            );
        }
    }

    emit_header(
        out,
        "brain_space_memories",
        "Active memories the resident spaces' warm memory indexes hold.",
        "gauge",
    );
    for (shard_id, sample) in samples {
        let _ = writeln!(
            out,
            "brain_space_memories{{shard=\"{shard_id}\"}} {}",
            sample.footprint().memories()
        );
    }

    emit_header(
        out,
        "brain_space_memories_unmeasured_spaces",
        "Resident spaces whose memory index is not warm, so their memories are not counted.",
        "gauge",
    );
    for (shard_id, sample) in samples {
        let _ = writeln!(
            out,
            "brain_space_memories_unmeasured_spaces{{shard=\"{shard_id}\"}} {}",
            sample.footprint().unmeasured_spaces()
        );
    }

    emit_header(
        out,
        "brain_space_write_queue_depth_max",
        "Admitted, unanswered jobs on the shard's deepest space write lane.",
        "gauge",
    );
    for (shard_id, sample) in samples {
        let _ = writeln!(
            out,
            "brain_space_write_queue_depth_max{{shard=\"{shard_id}\"}} {}",
            sample.max_lane_depth()
        );
    }

    emit_header(
        out,
        "brain_space_cold_opens_total",
        "Spaces opened from cold into the registry.",
        "counter",
    );
    for (shard_id, sample) in samples {
        let _ = writeln!(
            out,
            "brain_space_cold_opens_total{{shard=\"{shard_id}\"}} {}",
            sample.cold_opens()
        );
    }

    emit_header(
        out,
        "brain_space_cold_open_seconds",
        "Time spent on successful physical space opens in seconds.",
        "histogram",
    );
    for (shard_id, sample) in samples {
        let inner = format!("shard=\"{shard_id}\"");
        emit_worker_histogram(
            out,
            "brain_space_cold_open_seconds",
            &inner,
            sample.cold_open(),
        );
    }

    type CounterGetter = fn(&RegistrySample) -> u64;
    let counters: [(&str, &str, CounterGetter); 5] = [
        (
            "brain_space_eviction_skipped_busy_total",
            "Busy space examinations skipped by the eviction sweep.",
            RegistrySample::eviction_skipped_busy,
        ),
        (
            "brain_space_reads_total",
            "Successful published-generation acquisitions for reads.",
            RegistrySample::reads,
        ),
        (
            "brain_space_read_reopen_total",
            "Read acquisitions that opened or waited for a generation.",
            RegistrySample::read_reopens,
        ),
        (
            "brain_space_replay_retired_skipped_total",
            "WAL records skipped at startup because their generation was retired.",
            RegistrySample::replay_retired_skipped,
        ),
        (
            "brain_space_lexical_changes_abandoned_total",
            "Statement-index changes abandoned after their last refused attempt; the space's \
             statement index lags its records for them until a rebuild.",
            RegistrySample::lexical_changes_abandoned,
        ),
    ];
    for (name, help, get) in counters {
        emit_header(out, name, help, "counter");
        for (shard_id, sample) in samples {
            writeln!(out, "{name}{{shard=\"{shard_id}\"}} {}", get(sample))
                .expect("writing metrics to a String cannot fail");
        }
    }

    emit_header(
        out,
        "brain_space_evictions_total",
        "Idle spaces evicted from the registry to make room.",
        "counter",
    );
    for (shard_id, sample) in samples {
        let _ = writeln!(
            out,
            "brain_space_evictions_total{{shard=\"{shard_id}\"}} {}",
            sample.evictions()
        );
    }

    emit_header(
        out,
        "brain_space_slot_faults_total",
        "Space slots faulted until restart replays them.",
        "counter",
    );
    for (shard_id, sample) in samples {
        let _ = writeln!(
            out,
            "brain_space_slot_faults_total{{shard=\"{shard_id}\"}} {}",
            sample.slot_faults()
        );
    }

    emit_header(
        out,
        "brain_space_write_backpressure_total",
        "Space operations refused with backpressure, by job class (foreground: client requests; background: derived work) and cause.",
        "counter",
    );
    for (shard_id, sample) in samples {
        for (class, cause, count) in sample.backpressure().into_iter().flatten() {
            let _ = writeln!(
                out,
                "brain_space_write_backpressure_total{{shard=\"{shard_id}\",class=\"{class}\",cause=\"{cause}\"}} {count}"
            );
        }
    }

    emit_header(
        out,
        "brain_space_retirements_total",
        "Space retirements by SPACE_DELETE, by how they ended.",
        "counter",
    );
    for (shard_id, sample) in samples {
        for (outcome, count) in sample.retirements() {
            let _ = writeln!(
                out,
                "brain_space_retirements_total{{shard=\"{shard_id}\",outcome=\"{outcome}\"}} {count}"
            );
        }
    }

    emit_header(
        out,
        "brain_space_write_wait_seconds",
        "Seconds a space write lane job waited between admission and its start.",
        "histogram",
    );
    for (shard_id, sample) in samples {
        let inner = format!("shard=\"{shard_id}\"");
        emit_worker_histogram(
            out,
            "brain_space_write_wait_seconds",
            &inner,
            sample.write_wait(),
        );
    }

    emit_header(
        out,
        "brain_space_write_service_seconds",
        "Seconds a space write lane job ran, from its start to its answer.",
        "histogram",
    );
    for (shard_id, sample) in samples {
        let inner = format!("shard=\"{shard_id}\"");
        emit_worker_histogram(
            out,
            "brain_space_write_service_seconds",
            &inner,
            sample.write_service(),
        );
    }

    emit_header(
        out,
        "brain_space_write_append_seconds",
        "Seconds of one space write lane WAL append, fsync included.",
        "histogram",
    );
    for (shard_id, sample) in samples {
        let inner = format!("shard=\"{shard_id}\"");
        emit_worker_histogram(
            out,
            "brain_space_write_append_seconds",
            &inner,
            sample.write_append(),
        );
    }

    emit_header(
        out,
        "brain_space_retire_seconds",
        "Seconds from a SPACE_DELETE's durable record to its space leaving the registry.",
        "histogram",
    );
    for (shard_id, sample) in samples {
        let inner = format!("shard=\"{shard_id}\"");
        emit_worker_histogram(out, "brain_space_retire_seconds", &inner, sample.retire());
    }
}

/// Per-shard AutoEdgeWorker metric family. Reads through
/// the metric handle attached to each `ShardHandle`. Shards with the
/// worker disabled emit no rows for that shard (no `0` placeholder —
/// PromQL distinguishes `absent()` from `0`).
fn emit_auto_edge_metrics(out: &mut String, shards: &[ShardHandle]) {
    emit_header(
        out,
        "brain_auto_edge_drops_total",
        "Encode-side enqueues dropped because the auto-edge channel was full.",
        "counter",
    );
    for shard in shards {
        if let Some(m) = shard.auto_edge_metrics() {
            let labels = format!("{{shard=\"{}\"}}", shard.shard_id());
            let _ = writeln!(
                out,
                "brain_auto_edge_drops_total{labels} {}",
                m.snapshot().drops_total
            );
        }
    }

    emit_header(
        out,
        "brain_auto_edge_edges_written_total",
        "Logical SimilarTo edges persisted by the AutoEdgeWorker.",
        "counter",
    );
    for shard in shards {
        if let Some(m) = shard.auto_edge_metrics() {
            let labels = format!("{{shard=\"{}\"}}", shard.shard_id());
            let _ = writeln!(
                out,
                "brain_auto_edge_edges_written_total{labels} {}",
                m.snapshot().edges_written_total
            );
        }
    }

    emit_header(
        out,
        "brain_auto_edge_cycle_duration_seconds",
        "Wall-clock duration of one AutoEdgeWorker cycle.",
        "histogram",
    );
    for shard in shards {
        if let Some(m) = shard.auto_edge_metrics() {
            let inner = format!("shard=\"{}\"", shard.shard_id());
            emit_worker_histogram(
                out,
                "brain_auto_edge_cycle_duration_seconds",
                &inner,
                &m.snapshot().cycle_duration_seconds,
            );
        }
    }

    emit_header(
        out,
        "brain_auto_edge_neighbours_found_per_cycle",
        "Above-threshold neighbours collected per AutoEdgeWorker cycle.",
        "histogram",
    );
    for shard in shards {
        if let Some(m) = shard.auto_edge_metrics() {
            let inner = format!("shard=\"{}\"", shard.shard_id());
            emit_worker_histogram(
                out,
                "brain_auto_edge_neighbours_found_per_cycle",
                &inner,
                &m.snapshot().neighbours_found_per_cycle,
            );
        }
    }
}

/// Per-shard TemporalEdgeWorker metric family. Mirrors the
/// AutoEdge emitter's shape.
fn emit_temporal_edge_metrics(out: &mut String, shards: &[ShardHandle]) {
    emit_header(
        out,
        "brain_temporal_edge_drops_total",
        "Encode-side enqueues dropped because the temporal-edge channel was full.",
        "counter",
    );
    for shard in shards {
        if let Some(m) = shard.temporal_edge_metrics() {
            let labels = format!("{{shard=\"{}\"}}", shard.shard_id());
            let _ = writeln!(
                out,
                "brain_temporal_edge_drops_total{labels} {}",
                m.snapshot().drops_total
            );
        }
    }

    emit_header(
        out,
        "brain_temporal_edge_edges_written_total",
        "Logical FollowedBy edges persisted by the TemporalEdgeWorker.",
        "counter",
    );
    for shard in shards {
        if let Some(m) = shard.temporal_edge_metrics() {
            let labels = format!("{{shard=\"{}\"}}", shard.shard_id());
            let _ = writeln!(
                out,
                "brain_temporal_edge_edges_written_total{labels} {}",
                m.snapshot().edges_written_total
            );
        }
    }

    emit_header(
        out,
        "brain_temporal_edge_skipped_total",
        "TemporalEdgeWorker enqueues that produced no edge, broken out by reason.",
        "counter",
    );
    for shard in shards {
        if let Some(m) = shard.temporal_edge_metrics() {
            let snap = m.snapshot();
            for (reason, value) in [
                ("no_prev", snap.skipped_no_prev),
                ("out_of_order", snap.skipped_out_of_order),
                ("tombstoned", snap.skipped_tombstoned),
                ("cross_session", snap.skipped_cross_session),
                ("window_exceeded", snap.skipped_window_exceeded),
            ] {
                let labels = format!("{{shard=\"{}\",reason=\"{reason}\"}}", shard.shard_id());
                let _ = writeln!(out, "brain_temporal_edge_skipped_total{labels} {value}");
            }
        }
    }

    emit_header(
        out,
        "brain_temporal_edge_cycle_duration_seconds",
        "Wall-clock duration of one TemporalEdgeWorker cycle.",
        "histogram",
    );
    for shard in shards {
        if let Some(m) = shard.temporal_edge_metrics() {
            let inner = format!("shard=\"{}\"", shard.shard_id());
            emit_worker_histogram(
                out,
                "brain_temporal_edge_cycle_duration_seconds",
                &inner,
                &m.snapshot().cycle_duration_seconds,
            );
        }
    }

    emit_header(
        out,
        "brain_temporal_edge_gap_seconds",
        "Observed predecessor→memory gap distribution for FollowedBy edges.",
        "histogram",
    );
    for shard in shards {
        if let Some(m) = shard.temporal_edge_metrics() {
            let inner = format!("shard=\"{}\"", shard.shard_id());
            emit_worker_histogram(
                out,
                "brain_temporal_edge_gap_seconds",
                &inner,
                &m.snapshot().gap_seconds,
            );
        }
    }
}

/// Per-shard CausalEdgeWorker metric family. Mirrors the
/// temporal-edge emitter; adds a `predicate_whitelist_resolved` gauge
/// for operator triage on no-schema deployments where the worker
/// runs but never finds a causal predicate.
/// The space consolidation worker's failed attempts and given-up clusters,
/// by reason.
fn emit_space_consolidation_metrics(out: &mut String, shards: &[ShardHandle]) {
    use brain_workers::workers::space_consolidation::ConsolidationFailure;

    let snapshots: Vec<_> = shards
        .iter()
        .map(|shard| {
            (
                shard.shard_id(),
                shard.space_consolidation_metrics().snapshot(),
            )
        })
        .collect();
    emit_header(
        out,
        "brain_space_consolidation_failures_total",
        "Space consolidation attempts that wrote nothing, by reason.",
        "counter",
    );
    for (shard, snap) in &snapshots {
        for reason in ConsolidationFailure::ALL {
            let _ = writeln!(
                out,
                "brain_space_consolidation_failures_total{{shard=\"{shard}\",reason=\"{}\"}} {}",
                reason.as_str(),
                snap.failures(reason),
            );
        }
    }
    emit_header(
        out,
        "brain_space_consolidation_abandoned_total",
        "Consolidation clusters given up after repeated persistent failures, by the last reason; \
         their memories left the queue unconsolidated.",
        "counter",
    );
    for (shard, snap) in &snapshots {
        for reason in ConsolidationFailure::ALL {
            let _ = writeln!(
                out,
                "brain_space_consolidation_abandoned_total{{shard=\"{shard}\",reason=\"{}\"}} {}",
                reason.as_str(),
                snap.abandoned(reason),
            );
        }
    }
}

fn emit_causal_edge_metrics(out: &mut String, shards: &[ShardHandle]) {
    emit_header(
        out,
        "brain_causal_edge_drops_total",
        "Extractor-side enqueues dropped because the causal-edge channel was full.",
        "counter",
    );
    for shard in shards {
        if let Some(m) = shard.causal_edge_metrics() {
            let labels = format!("{{shard=\"{}\"}}", shard.shard_id());
            let _ = writeln!(
                out,
                "brain_causal_edge_drops_total{labels} {}",
                m.snapshot().drops_total
            );
        }
    }

    emit_header(
        out,
        "brain_causal_edge_edges_written_total",
        "Logical Caused edges persisted by the CausalEdgeWorker.",
        "counter",
    );
    for shard in shards {
        if let Some(m) = shard.causal_edge_metrics() {
            let labels = format!("{{shard=\"{}\"}}", shard.shard_id());
            let _ = writeln!(
                out,
                "brain_causal_edge_edges_written_total{labels} {}",
                m.snapshot().edges_written_total
            );
        }
    }

    emit_header(
        out,
        "brain_causal_edge_skipped_total",
        "CausalEdgeWorker enqueues that produced no edge, broken out by reason.",
        "counter",
    );
    for shard in shards {
        if let Some(m) = shard.causal_edge_metrics() {
            let snap = m.snapshot();
            for (reason, value) in [
                ("non_causal_predicate", snap.skipped_non_causal_predicate),
                ("low_confidence", snap.skipped_low_confidence),
                ("no_evidence", snap.skipped_no_evidence),
                ("object_not_entity", snap.skipped_object_not_entity),
                ("no_related_statement", snap.skipped_no_related_statement),
                ("statement_missing", snap.skipped_statement_missing),
            ] {
                let labels = format!("{{shard=\"{}\",reason=\"{reason}\"}}", shard.shard_id());
                let _ = writeln!(out, "brain_causal_edge_skipped_total{labels} {value}");
            }
        }
    }

    emit_header(
        out,
        "brain_causal_edge_predicate_whitelist_resolved",
        "Count of causal predicates actually resolved against the active schema on this shard. \
         0 means the worker has no causal vocabulary and every drained enqueue no-ops.",
        "gauge",
    );
    for shard in shards {
        if let Some(m) = shard.causal_edge_metrics() {
            let labels = format!("{{shard=\"{}\"}}", shard.shard_id());
            let _ = writeln!(
                out,
                "brain_causal_edge_predicate_whitelist_resolved{labels} {}",
                m.snapshot().predicate_whitelist_resolved
            );
        }
    }

    emit_header(
        out,
        "brain_causal_edge_cycle_duration_seconds",
        "Wall-clock duration of one CausalEdgeWorker cycle.",
        "histogram",
    );
    for shard in shards {
        if let Some(m) = shard.causal_edge_metrics() {
            let inner = format!("shard=\"{}\"", shard.shard_id());
            emit_worker_histogram(
                out,
                "brain_causal_edge_cycle_duration_seconds",
                &inner,
                &m.snapshot().cycle_duration_seconds,
            );
        }
    }
}

/// Per-shard ConfidenceSweepWorker metric family. The handle is wired on
/// every shard (no `Option` dispatch like the channel-driven workers), so a
/// family sitting at zero means the sweep found no drift to write or the
/// operator disabled the worker — not that the shard is missing.
///
/// `last_avg_drift` is the lever for the sweep's own cost: a drift that stays
/// high while `rows_updated_total` climbs is evidence the sweep is chasing
/// confidence it cannot converge on.
fn emit_confidence_sweep_metrics(out: &mut String, shards: &[ShardHandle]) {
    emit_header(
        out,
        "brain_confidence_sweep_cycles_total",
        "ConfidenceSweepWorker cycles executed (one per tick).",
        "counter",
    );
    for shard in shards {
        let snap = shard.confidence_sweep_metrics().snapshot();
        let labels = format!("{{shard=\"{}\"}}", shard.shard_id());
        let _ = writeln!(
            out,
            "brain_confidence_sweep_cycles_total{labels} {}",
            snap.cycles_total
        );
    }

    emit_header(
        out,
        "brain_confidence_sweep_rows_swept_total",
        "Active statements visited by the confidence sweep's read scan.",
        "counter",
    );
    for shard in shards {
        let snap = shard.confidence_sweep_metrics().snapshot();
        let labels = format!("{{shard=\"{}\"}}", shard.shard_id());
        let _ = writeln!(
            out,
            "brain_confidence_sweep_rows_swept_total{labels} {}",
            snap.rows_swept_total
        );
    }

    emit_header(
        out,
        "brain_confidence_sweep_rows_updated_total",
        "Statements whose recomputed confidence was written back.",
        "counter",
    );
    for shard in shards {
        let snap = shard.confidence_sweep_metrics().snapshot();
        let labels = format!("{{shard=\"{}\"}}", shard.shard_id());
        let _ = writeln!(
            out,
            "brain_confidence_sweep_rows_updated_total{labels} {}",
            snap.rows_updated_total
        );
    }

    emit_header(
        out,
        "brain_confidence_sweep_last_avg_drift",
        "Mean absolute confidence change applied on the most recent cycle. 0 when the last cycle wrote nothing.",
        "gauge",
    );
    for shard in shards {
        let snap = shard.confidence_sweep_metrics().snapshot();
        let labels = format!("{{shard=\"{}\"}}", shard.shard_id());
        let _ = writeln!(
            out,
            "brain_confidence_sweep_last_avg_drift{labels} {}",
            snap.last_avg_drift
        );
    }

    emit_header(
        out,
        "brain_confidence_sweep_cycle_duration_seconds",
        "Wall-clock duration of one ConfidenceSweepWorker cycle.",
        "histogram",
    );
    for shard in shards {
        let snap = shard.confidence_sweep_metrics().snapshot();
        let inner = format!("shard=\"{}\"", shard.shard_id());
        emit_worker_histogram(
            out,
            "brain_confidence_sweep_cycle_duration_seconds",
            &inner,
            &snap.duration_seconds,
        );
    }
}

/// Per-shard LLM extractor-cache sweeper metric family. The sweeper is
/// registered only on a shard that opened an LLM cache and has the worker
/// enabled, so `sweeps_total` standing still is a sweeper that is not running
/// and `rows_removed_total` standing still under a rising `sweeps_total` is a
/// cache with nothing expired. Same `Option` dispatch as the channel-driven
/// workers: a handle with no family emits no rows.
fn emit_llm_cache_sweep_metrics(out: &mut String, shards: &[ShardHandle]) {
    emit_header(
        out,
        "brain_llm_cache_sweeps_total",
        "LlmCacheSweeper ticks executed, whether or not rows expired.",
        "counter",
    );
    for shard in shards {
        if let Some(m) = shard.llm_cache_sweep_metrics() {
            let labels = format!("{{shard=\"{}\"}}", shard.shard_id());
            let _ = writeln!(
                out,
                "brain_llm_cache_sweeps_total{labels} {}",
                m.snapshot().sweeps_total
            );
        }
    }

    emit_header(
        out,
        "brain_llm_cache_rows_removed_total",
        "Expired extractor-response rows deleted from the per-shard LLM cache.",
        "counter",
    );
    for shard in shards {
        if let Some(m) = shard.llm_cache_sweep_metrics() {
            let labels = format!("{{shard=\"{}\"}}", shard.shard_id());
            let _ = writeln!(
                out,
                "brain_llm_cache_rows_removed_total{labels} {}",
                m.snapshot().rows_removed_total
            );
        }
    }

    emit_header(
        out,
        "brain_llm_cache_sweep_duration_seconds",
        "Wall-clock duration of one LlmCacheSweeper tick.",
        "histogram",
    );
    for shard in shards {
        if let Some(m) = shard.llm_cache_sweep_metrics() {
            let inner = format!("shard=\"{}\"", shard.shard_id());
            emit_worker_histogram(
                out,
                "brain_llm_cache_sweep_duration_seconds",
                &inner,
                &m.snapshot().sweep_duration_seconds,
            );
        }
    }
}

/// Per-shard read-path retriever metric family. Labeled by
/// `retriever = semantic | lexical | graph` (a bounded enum — no
/// unbounded cardinality). Same dispatch shape as
/// [`emit_confidence_sweep_metrics`]; recorded by the RECALL handler
/// after each `execute`.
fn emit_retriever_metrics(out: &mut String, shards: &[ShardHandle]) {
    emit_header(
        out,
        "brain_retriever_invocations_total",
        "Times each retriever lane was invoked while serving a recall.",
        "counter",
    );
    for shard in shards {
        let snap = shard.retriever_metrics().snapshot();
        for (idx, retriever) in brain_ops::RETRIEVER_LABELS.iter().enumerate() {
            let labels = format!(
                "{{shard=\"{}\",retriever=\"{retriever}\"}}",
                shard.shard_id()
            );
            let _ = writeln!(
                out,
                "brain_retriever_invocations_total{labels} {}",
                snap.invocations_total[idx]
            );
        }
    }

    emit_header(
        out,
        "brain_retriever_candidates_total",
        "Candidates each retriever lane returned across served recalls.",
        "counter",
    );
    for shard in shards {
        let snap = shard.retriever_metrics().snapshot();
        for (idx, retriever) in brain_ops::RETRIEVER_LABELS.iter().enumerate() {
            let labels = format!(
                "{{shard=\"{}\",retriever=\"{retriever}\"}}",
                shard.shard_id()
            );
            let _ = writeln!(
                out,
                "brain_retriever_candidates_total{labels} {}",
                snap.candidates_total[idx]
            );
        }
    }

    emit_header(
        out,
        "brain_retriever_latency_ms",
        "Per-retriever lane wall-clock latency histogram (milliseconds).",
        "histogram",
    );
    for shard in shards {
        let snap = shard.retriever_metrics().snapshot();
        for (idx, retriever) in brain_ops::RETRIEVER_LABELS.iter().enumerate() {
            let inner = format!("shard=\"{}\",retriever=\"{retriever}\"", shard.shard_id());
            emit_worker_histogram(
                out,
                "brain_retriever_latency_ms",
                &inner,
                &snap.latency_ms[idx],
            );
        }
    }
}

/// Per-shard write-path metric family, labeled by `phase` — the
/// [`brain_ops::Phase`] tag the writer already carries, so the label
/// set is bounded by the phase enum rather than by anything a client
/// sends. A phase only appears once the shard has submitted one: the
/// writer's counters are keyed by a map that grows on first sight.
fn emit_writer_metrics(out: &mut String, shards: &[ShardHandle]) {
    // One snapshot per shard for the whole family: the writer's
    // counters sit behind tag-keyed maps, so re-snapshotting per
    // section would re-lock and re-allocate on every scrape, and the
    // sections would disagree about which write they saw last.
    let snaps: Vec<(brain_core::ShardId, brain_ops::WriterMetricsSnapshot)> = shards
        .iter()
        .map(|s| (s.shard_id(), s.writer_metrics().snapshot()))
        .collect();

    emit_header(
        out,
        "brain_writer_submit_total",
        "Phases submitted through the unified write path, by outcome.",
        "counter",
    );
    for (shard_id, snap) in &snaps {
        for phase in &snap.by_phase {
            for (outcome, count) in [
                ("ok", phase.submit_ok),
                ("err", phase.submit_err),
                ("conflict", phase.submit_conflict),
            ] {
                let _ = writeln!(
                    out,
                    "brain_writer_submit_total{{shard=\"{}\",phase=\"{}\",outcome=\"{outcome}\"}} {count}",
                    *shard_id,
                    phase.phase,
                );
            }
        }
    }

    emit_header(
        out,
        "brain_writer_wal_skip_total",
        "Phases elided from the WAL append because they map to no WAL payload (durability via redb only).",
        "counter",
    );
    for (shard_id, snap) in &snaps {
        for phase in &snap.by_phase {
            let _ = writeln!(
                out,
                "brain_writer_wal_skip_total{{shard=\"{}\",phase=\"{}\"}} {}",
                *shard_id, phase.phase, phase.wal_skip,
            );
        }
    }

    emit_header(
        out,
        "brain_writer_apply_errors_total",
        "Phase apply failures, by phase and error kind.",
        "counter",
    );
    for (shard_id, snap) in &snaps {
        for err in &snap.apply_errors {
            let _ = writeln!(
                out,
                "brain_writer_apply_errors_total{{shard=\"{}\",phase=\"{}\",error=\"{}\"}} {}",
                *shard_id, err.phase, err.error, err.count,
            );
        }
    }

    emit_header(
        out,
        "brain_writer_idempotency_total",
        "Idempotency-cache lookups on the write path, by outcome.",
        "counter",
    );
    for (shard_id, snap) in &snaps {
        for (outcome, count) in [
            ("hit", snap.idempotency_hit),
            ("miss", snap.idempotency_miss),
            ("conflict", snap.idempotency_conflict),
        ] {
            let _ = writeln!(
                out,
                "brain_writer_idempotency_total{{shard=\"{}\",outcome=\"{outcome}\"}} {count}",
                *shard_id,
            );
        }
    }

    emit_header(
        out,
        "brain_writer_submit_duration_seconds",
        "End-to-end submit duration observed once per phase in the write.",
        "histogram",
    );
    for (shard_id, snap) in &snaps {
        for phase in &snap.by_phase {
            let inner = format!("shard=\"{shard_id}\",phase=\"{}\"", phase.phase);
            emit_worker_histogram(
                out,
                "brain_writer_submit_duration_seconds",
                &inner,
                &phase.submit_duration_seconds,
            );
        }
    }
}

/// Per-shard end-to-end RECALL (query) metric family. `outcome_total`
/// is labeled by `outcome = single | many | none` (a bounded enum).
/// Same dispatch shape as [`emit_confidence_sweep_metrics`].
fn emit_query_metrics(out: &mut String, shards: &[ShardHandle]) {
    emit_header(out, "brain_query_total", "Recalls served.", "counter");
    for shard in shards {
        let snap = shard.query_metrics().snapshot();
        let labels = format!("{{shard=\"{}\"}}", shard.shard_id());
        let _ = writeln!(out, "brain_query_total{labels} {}", snap.total);
    }

    emit_header(
        out,
        "brain_query_outcome_total",
        "Served recalls by answer shape (single / many / none).",
        "counter",
    );
    for shard in shards {
        let snap = shard.query_metrics().snapshot();
        for (idx, outcome) in brain_ops::QUERY_OUTCOME_LABELS.iter().enumerate() {
            let labels = format!("{{shard=\"{}\",outcome=\"{outcome}\"}}", shard.shard_id());
            let _ = writeln!(
                out,
                "brain_query_outcome_total{labels} {}",
                snap.outcome_total[idx]
            );
        }
    }

    emit_header(
        out,
        "brain_query_embed_hedge_total",
        "Recall query-cue embeds by what their hedge did (not_sent / primary_won / hedge_won / \
         both_failed).",
        "counter",
    );
    for shard in shards {
        let snap = shard.query_metrics().snapshot();
        for (idx, outcome) in brain_ops::HEDGE_OUTCOME_LABELS.iter().enumerate() {
            let labels = format!("{{shard=\"{}\",outcome=\"{outcome}\"}}", shard.shard_id());
            let _ = writeln!(
                out,
                "brain_query_embed_hedge_total{labels} {}",
                snap.embed_hedge_total[idx]
            );
        }
    }

    emit_header(
        out,
        "brain_query_latency_ms",
        "End-to-end recall latency histogram (milliseconds).",
        "histogram",
    );
    for shard in shards {
        let snap = shard.query_metrics().snapshot();
        let inner = format!("shard=\"{}\"", shard.shard_id());
        emit_worker_histogram(out, "brain_query_latency_ms", &inner, &snap.latency_ms);
    }

    emit_header(
        out,
        "brain_query_fusion_k",
        "Effective adaptive fusion-k the engine fused at, per served recall (histogram).",
        "histogram",
    );
    for shard in shards {
        let snap = shard.query_metrics().snapshot();
        let inner = format!("shard=\"{}\"", shard.shard_id());
        emit_worker_histogram(out, "brain_query_fusion_k", &inner, &snap.fusion_k);
    }
}

/// The process's embedding cue cache, by who each vector was billed to. Every
/// shard holds the same cache, so it is read once, from the first shard. No
/// series carries a namespace.
fn emit_cue_cache_metrics(out: &mut String, shards: &[ShardHandle]) {
    let stats = shards
        .first()
        .map(|shard| shard.cue_cache().stats())
        .unwrap_or_default();
    write_cue_cache_metrics(out, &stats);
}

fn write_cue_cache_metrics(out: &mut String, stats: &brain_embed::CueStats) {
    use brain_embed::CueBilling;
    emit_header(
        out,
        "brain_embed_cue_cache_hits_total",
        "Single-text embeds answered from the cue cache, by who the vector was billed to.",
        "counter",
    );
    for billing in CueBilling::ALL {
        let label = billing.as_str();
        let _ = writeln!(
            out,
            "brain_embed_cue_cache_hits_total{{billing=\"{label}\"}} {}",
            stats.of(billing).hits
        );
    }
    emit_header(
        out,
        "brain_embed_cue_cache_misses_total",
        "Single-text embeds the cue cache sent to the provider, failed calls included; each is a billed call.",
        "counter",
    );
    for billing in CueBilling::ALL {
        let label = billing.as_str();
        let _ = writeln!(
            out,
            "brain_embed_cue_cache_misses_total{{billing=\"{label}\"}} {}",
            stats.of(billing).misses
        );
    }
    emit_header(
        out,
        "brain_embed_cue_cache_evictions_total",
        "Cue cache rows displaced by its byte budget, by the billing of the displaced row.",
        "counter",
    );
    for billing in CueBilling::ALL {
        let label = billing.as_str();
        let _ = writeln!(
            out,
            "brain_embed_cue_cache_evictions_total{{billing=\"{label}\"}} {}",
            stats.of(billing).evictions
        );
    }
    emit_header(
        out,
        "brain_embed_cue_cache_entries",
        "Cue cache rows resident now.",
        "gauge",
    );
    for billing in CueBilling::ALL {
        let label = billing.as_str();
        let _ = writeln!(
            out,
            "brain_embed_cue_cache_entries{{billing=\"{label}\"}} {}",
            stats.of(billing).entries
        );
    }
}

/// Rows the read paths served in degraded form, labeled by
/// `reason`. Process-global rather than per-shard: the projections that
/// record it hold no shard handle, so there is no `shard` label to carry.
/// Same read-a-global shape as [`emit_derivation_admission`].
fn emit_read_degrade_metrics(out: &mut String) {
    let snap = brain_ops::metrics::read_degrade::global().snapshot();
    emit_header(
        out,
        "brain_read_degraded_rows_total",
        "Rows a read path returned with a part it could not resolve, by reason.",
        "counter",
    );
    for (idx, reason) in brain_ops::metrics::read_degrade::READ_DEGRADE_REASON_LABELS
        .iter()
        .enumerate()
    {
        let _ = writeln!(
            out,
            "brain_read_degraded_rows_total{{reason=\"{reason}\"}} {}",
            snap.rows_total[idx]
        );
    }
}

/// Per-shard ExtractorWorker metric family. Same dispatch
/// shape as [`emit_auto_edge_metrics`].
fn emit_extractor_metrics(out: &mut String, shards: &[ShardHandle]) {
    emit_header(
        out,
        "brain_extractor_drops_total",
        "Extractor wakeup hints dropped because the extractor channel was full.",
        "counter",
    );
    for shard in shards {
        if let Some(m) = shard.extractor_metrics() {
            let labels = format!("{{shard=\"{}\"}}", shard.shard_id());
            let _ = writeln!(
                out,
                "brain_extractor_drops_total{labels} {}",
                m.snapshot().drops_total
            );
        }
    }

    emit_header(
        out,
        "brain_extractor_hints_sent_total",
        "Extractor wakeup hints delivered to the extractor channel.",
        "counter",
    );
    for shard in shards {
        if let Some(m) = shard.extractor_metrics() {
            let labels = format!("{{shard=\"{}\"}}", shard.shard_id());
            let _ = writeln!(
                out,
                "brain_extractor_hints_sent_total{labels} {}",
                m.snapshot().hints_sent_total
            );
        }
    }

    emit_header(
        out,
        "brain_extractor_apply_dropped_total",
        "Real extracted items the apply pass could not persist, by reason. Any nonzero value is signal loss.",
        "counter",
    );
    for shard in shards {
        if let Some(m) = shard.extractor_metrics() {
            let snap = m.snapshot();
            for (reason, count) in snap.apply_dropped_total {
                let labels = format!(
                    "{{shard=\"{}\",reason=\"{}\"}}",
                    shard.shard_id(),
                    escape_label(&reason)
                );
                let _ = writeln!(out, "brain_extractor_apply_dropped_total{labels} {count}",);
            }
        }
    }

    emit_header(
        out,
        "brain_extractor_predicate_consolidated_total",
        "Open-vocab predicate surface forms folded onto an existing near-synonym predicate id by embedding consolidation.",
        "counter",
    );
    for shard in shards {
        if let Some(m) = shard.extractor_metrics() {
            let snap = m.snapshot();
            let labels = format!("{{shard=\"{}\"}}", shard.shard_id());
            let _ = writeln!(
                out,
                "brain_extractor_predicate_consolidated_total{labels} {}",
                snap.predicate_consolidated_total
            );
        }
    }

    emit_header(
        out,
        "brain_extractor_items_written_total",
        "Typed-graph rows persisted by the extractor worker, by item kind.",
        "counter",
    );
    for shard in shards {
        if let Some(m) = shard.extractor_metrics() {
            let snap = m.snapshot();
            for (i, label) in brain_ops::ITEM_KIND_LABELS.iter().enumerate() {
                let labels = format!("{{shard=\"{}\",item_kind=\"{label}\"}}", shard.shard_id());
                let _ = writeln!(
                    out,
                    "brain_extractor_items_written_total{labels} {}",
                    snap.items_written_total[i]
                );
            }
        }
    }

    emit_header(
        out,
        "brain_extractor_llm_micro_usd_spent_total",
        "LLM-tier spend reported by extractors, in dollar-micro-units (1e-6 USD).",
        "counter",
    );
    for shard in shards {
        if let Some(m) = shard.extractor_metrics() {
            let labels = format!("{{shard=\"{}\"}}", shard.shard_id());
            let _ = writeln!(
                out,
                "brain_extractor_llm_micro_usd_spent_total{labels} {}",
                m.snapshot().llm_micro_usd_spent_total
            );
        }
    }

    emit_header(
        out,
        "brain_extractor_cycle_duration_seconds",
        "Wall-clock duration of one ExtractorWorker cycle.",
        "histogram",
    );
    for shard in shards {
        if let Some(m) = shard.extractor_metrics() {
            let inner = format!("shard=\"{}\"", shard.shard_id());
            emit_worker_histogram(
                out,
                "brain_extractor_cycle_duration_seconds",
                &inner,
                &m.snapshot().cycle_duration_seconds,
            );
        }
    }

    emit_header(
        out,
        "brain_extractor_tier_runs_total",
        "Per-tier outcome for each memory the extractor processed.",
        "counter",
    );
    for shard in shards {
        if let Some(m) = shard.extractor_metrics() {
            let snap = m.snapshot();
            for (tier_idx, tier) in brain_ops::TIER_LABELS.iter().enumerate() {
                for (status_idx, status) in brain_ops::TIER_STATUS_LABELS.iter().enumerate() {
                    let labels = format!(
                        "{{shard=\"{}\",tier=\"{tier}\",status=\"{status}\"}}",
                        shard.shard_id()
                    );
                    let idx = tier_idx * brain_ops::TIER_STATUS_LABELS.len() + status_idx;
                    let _ = writeln!(
                        out,
                        "brain_extractor_tier_runs_total{labels} {}",
                        snap.tier_runs_total[idx]
                    );
                }
            }
        }
    }

    emit_header(
        out,
        "brain_extractor_resolver_outcome_total",
        "How each entity mention resolved: the lookup tier that matched it, `create` for a new entity, or `known` for an entity the space already held.",
        "counter",
    );
    for shard in shards {
        if let Some(m) = shard.extractor_metrics() {
            let snap = m.snapshot();
            for (i, tier) in brain_ops::RESOLVER_OUTCOME_LABELS.iter().enumerate() {
                let labels = format!("{{shard=\"{}\",tier=\"{tier}\"}}", shard.shard_id());
                let _ = writeln!(
                    out,
                    "brain_extractor_resolver_outcome_total{labels} {}",
                    snap.resolver_outcome_total[i]
                );
            }
        }
    }
}

/// Render a `WorkerHistogramSnapshot` in Prometheus text format with
/// the supplied label prefix. Mirrors `Histogram::expose` but reads
/// from the brain-ops snapshot type (the worker-side histogram lives
/// outside `brain-server` to keep the dependency edge correct).
fn emit_worker_histogram(
    out: &mut String,
    name: &str,
    label_prefix: &str,
    snap: &brain_ops::WorkerHistogramSnapshot,
) {
    for bucket in &snap.buckets {
        let le = match bucket.le {
            Some(v) => format!("{v}"),
            None => "+Inf".to_string(),
        };
        let labels = if label_prefix.is_empty() {
            format!("{{le=\"{le}\"}}")
        } else {
            format!("{{{label_prefix},le=\"{le}\"}}")
        };
        let _ = writeln!(out, "{name}_bucket{labels} {}", bucket.cumulative_count);
    }
    let bare_label = if label_prefix.is_empty() {
        String::new()
    } else {
        format!("{{{label_prefix}}}")
    };
    let _ = writeln!(out, "{name}_sum{bare_label} {}", snap.sum);
    let _ = writeln!(out, "{name}_count{bare_label} {}", snap.count);
}

/// Escape a Prometheus label value. Only `\\`, `"`, and `\n` need
/// escaping per the text-format spec; the predicate qnames the
/// extractor emits are colon-namespaced ASCII in practice but we
/// defend against the corner cases regardless.
fn escape_label(value: &str) -> String {
    let mut s = String::with_capacity(value.len());
    for c in value.chars() {
        match c {
            '\\' => s.push_str("\\\\"),
            '"' => s.push_str("\\\""),
            '\n' => s.push_str("\\n"),
            other => s.push(other),
        }
    }
    s
}

#[cfg(feature = "telemetry")]
async fn emit_shard_telemetry(
    out: &mut String,
    shards: &[ShardHandle],
    request_metrics: &RequestMetrics,
) {
    use brain_protocol::receipt::Stage;
    use brain_telemetry::{RecorderSnapshot, ResourceMetrics, ResourceShard, Structure, Work};

    ResourceMetrics::write_headers(out).expect("writing to a String succeeds");
    if let Some(shard) = shards.first() {
        ResourceMetrics::write_memory(
            out,
            ResourceShard::Global,
            Structure::Caches,
            shard.cue_cache().resident_row_bytes(),
        )
        .expect("writing to a String succeeds");
    }

    emit_header(
        out,
        "brain_requests_total",
        "Completed shard operations.",
        "counter",
    );
    emit_header(
        out,
        "brain_operation_duration_seconds",
        "End-to-end shard operation duration.",
        "histogram",
    );
    emit_header(
        out,
        "brain_stage_duration_seconds",
        "Operation stage duration.",
        "histogram",
    );
    emit_header(
        out,
        "brain_trace_context_malformed_total",
        "Malformed incoming trace context.",
        "counter",
    );
    let _result = writeln!(
        out,
        "brain_trace_context_malformed_total {}",
        request_metrics.malformed_trace_contexts()
    );
    for (opcode, count) in request_metrics
        .ingress_refusals()
        .filter(|(_, count)| *count != 0)
    {
        let op = operation_label(opcode);
        let _result = writeln!(
            out,
            "brain_requests_total{{shard=\"none\",op=\"{op}\",outcome=\"refused\"}} {count}"
        );
    }
    emit_header(
        out,
        "brain_trace_spans_sampled_total",
        "Request spans selected for export.",
        "counter",
    );
    emit_header(
        out,
        "brain_trace_spans_dropped_total",
        "Request spans dropped by the shard ring.",
        "counter",
    );
    emit_header(
        out,
        "brain_receipt_store_entries",
        "Committed receipt store entries.",
        "gauge",
    );
    emit_header(
        out,
        "brain_receipt_store_evicted_total",
        "Receipt store entries evicted.",
        "counter",
    );
    emit_header(
        out,
        "brain_storage_io_bytes_total",
        "Successful storage backend I/O bytes.",
        "counter",
    );
    let mut buffer = RecorderSnapshot::new();
    for shard in shards {
        let shard_id = shard.shard_id();
        buffer = match tokio::time::timeout(
            std::time::Duration::from_millis(250),
            shard.telemetry_snapshot(buffer),
        )
        .await
        {
            Ok(Ok(snapshot)) => {
                let _result = writeln!(
                    out,
                    "brain_trace_spans_sampled_total{{shard=\"{shard_id}\"}} {}",
                    snapshot.spans_sampled
                );
                let _result = writeln!(
                    out,
                    "brain_trace_spans_dropped_total{{shard=\"{shard_id}\"}} {}",
                    snapshot.spans_dropped
                );
                let _result = writeln!(
                    out,
                    "brain_receipt_store_entries{{shard=\"{shard_id}\"}} {}",
                    snapshot.receipt_entries
                );
                let _result = writeln!(
                    out,
                    "brain_receipt_store_evicted_total{{shard=\"{shard_id}\"}} {}",
                    snapshot.receipt_evictions
                );
                for (direction, bytes) in [
                    ("read", snapshot.metadata_io.read_bytes),
                    ("write", snapshot.metadata_io.written_bytes),
                ] {
                    let _result = writeln!(out, "brain_storage_io_bytes_total{{shard=\"{shard_id}\",store=\"metadata\",direction=\"{direction}\"}} {bytes}");
                }
                let resource_shard = ResourceShard::Shard(usize::from(shard_id));
                ResourceMetrics::write_busy(
                    out,
                    resource_shard,
                    Work::Foreground,
                    snapshot.resources.foreground,
                )
                .expect("writing to a String succeeds");
                if let Some(worker) = snapshot.resources.worker {
                    ResourceMetrics::write_busy(out, resource_shard, Work::Worker, worker)
                        .expect("writing to a String succeeds");
                }
                ResourceMetrics::write_memory(
                    out,
                    resource_shard,
                    Structure::Reserved,
                    snapshot.resources.reserved,
                )
                .expect("writing to a String succeeds");
                ResourceMetrics::write_memory(
                    out,
                    resource_shard,
                    Structure::Receipts,
                    snapshot.resources.pending_receipts,
                )
                .expect("writing to a String succeeds");
                ResourceMetrics::write_memory(
                    out,
                    resource_shard,
                    Structure::WalBuffers,
                    snapshot.resources.wal_buffers,
                )
                .expect("writing to a String succeeds");
                snapshot.recording
            }
            Ok(Err(error)) => {
                tracing::debug!(shard_id, %error, "telemetry snapshot unavailable");
                buffer = RecorderSnapshot::new();
                continue;
            }
            Err(error) => {
                request_metrics.record_scrape_timeout();
                tracing::debug!(shard_id, %error, "telemetry snapshot timed out");
                buffer = RecorderSnapshot::new();
                continue;
            }
        };
        for (opcode, counts) in buffer.operations() {
            let op = operation_label(usize::from(opcode.as_u16()));
            for (outcome, count) in ["ok", "refused", "failed"]
                .into_iter()
                .zip(counts.outcomes())
            {
                if *count != 0 {
                    let _result = writeln!(out, "brain_requests_total{{shard=\"{shard_id}\",op=\"{op}\",outcome=\"{outcome}\"}} {count}");
                }
            }
            let duration = counts.duration();
            let total: u64 = duration.buckets().iter().sum();
            if total != 0 {
                let labels = format!("shard=\"{shard_id}\",op=\"{op}\"");
                let mut cumulative = 0;
                for (index, count) in duration.buckets().iter().enumerate().take(31) {
                    cumulative += count;
                    let bound_seconds = ((1u64 << (index + 1)) - 1) as f64 / 1_000_000.0;
                    let _result = writeln!(out, "brain_operation_duration_seconds_bucket{{{labels},le=\"{bound_seconds}\"}} {cumulative}");
                }
                let _result = writeln!(
                    out,
                    "brain_operation_duration_seconds_bucket{{{labels},le=\"+Inf\"}} {total}"
                );
                let _result = writeln!(
                    out,
                    "brain_operation_duration_seconds_count{{{labels}}} {total}"
                );
                let seconds = duration.sum_us() as f64 / 1_000_000.0;
                let _result = writeln!(
                    out,
                    "brain_operation_duration_seconds_sum{{{labels}}} {seconds}"
                );
            }
            for (stage, histogram) in Stage::LABELS.into_iter().zip(counts.stages()) {
                let total: u64 = histogram.buckets().iter().sum();
                if total == 0 {
                    continue;
                }
                let labels = format!("shard=\"{shard_id}\",op=\"{op}\",stage=\"{stage}\"");
                let mut cumulative = 0;
                for (index, count) in histogram.buckets().iter().enumerate().take(31) {
                    cumulative += count;
                    let bound_seconds = ((1u64 << (index + 1)) - 1) as f64 / 1_000_000.0;
                    let _result = writeln!(out, "brain_stage_duration_seconds_bucket{{{labels},le=\"{bound_seconds}\"}} {cumulative}");
                }
                let _result = writeln!(
                    out,
                    "brain_stage_duration_seconds_bucket{{{labels},le=\"+Inf\"}} {total}"
                );
                let _result = writeln!(
                    out,
                    "brain_stage_duration_seconds_count{{{labels}}} {total}"
                );
                let seconds = histogram.sum_us() as f64 / 1_000_000.0;
                let _result = writeln!(
                    out,
                    "brain_stage_duration_seconds_sum{{{labels}}} {seconds}"
                );
            }
        }
    }
    emit_header(
        out,
        "brain_scrape_shard_timeouts_total",
        "Shard scrape timeouts.",
        "counter",
    );
    let _result = writeln!(
        out,
        "brain_scrape_shard_timeouts_total {}",
        request_metrics.scrape_timeouts()
    );
}

#[cfg(feature = "telemetry")]
fn operation_label(opcode: usize) -> String {
    match opcode {
        0x0020 => "encode".to_owned(),
        0x0021 => "recall".to_owned(),
        512 => "unknown".to_owned(),
        _ => format!("{opcode:04x}"),
    }
}

/// Per-shard ack-path stage latency, labeled by
/// `stage = wal_append | redb_commit | hnsw_insert | tantivy_index`.
/// This is the family that attributes synchronous write latency to a
/// stage; the end-to-end `brain_request_duration_ms` only says a write
/// was slow, not where. Every stage is emitted on every scrape even at
/// zero observations, so a stage that stops running is visible as a
/// flat count rather than as a vanished series.
#[cfg(test)]
fn emit_write_stage_metrics(out: &mut String, shards: &[ShardHandle]) {
    emit_header(
        out,
        "brain_writer_stage_duration_ms",
        "Per-stage wall-clock latency of the synchronous write (ack) path, in milliseconds.",
        "histogram",
    );
    for shard in shards {
        let snap = shard.writer_metrics().snapshot();
        for (idx, stage) in brain_ops::WRITE_STAGE_LABELS.iter().enumerate() {
            let inner = format!("shard=\"{}\",stage=\"{stage}\"", shard.shard_id());
            emit_worker_histogram(
                out,
                "brain_writer_stage_duration_ms",
                &inner,
                &snap.stages.latency_ms[idx],
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shard::test_support::{detached_handle, ShardInbox};
    use brain_ops::{SubmitOutcome, WriteStage};
    use std::time::Duration;

    /// Build a handle whose writer family already carries one of
    /// everything the ack path records, so the exposition has real
    /// numbers to render rather than an all-zero skeleton.
    fn shard_with_recorded_write() -> (ShardHandle, ShardInbox) {
        let (handle, inbox) = detached_handle(0);
        let m = handle.writer_metrics();
        m.record_idempotency(brain_ops::IdempotencyOutcome::Miss);
        m.record_submit(
            brain_ops::write::WritePhase::UpsertMemory,
            SubmitOutcome::Ok,
            Duration::from_millis(3),
        );
        m.record_wal_skip(brain_ops::write::WritePhase::UpdateEntity);
        m.record_apply_error("link", "not_found");
        m.stages()
            .record(WriteStage::WalAppend, Duration::from_micros(400));
        m.stages()
            .record(WriteStage::RedbCommit, Duration::from_micros(1_500));
        m.stages()
            .record(WriteStage::HnswInsert, Duration::from_micros(120));
        m.stages()
            .record(WriteStage::TantivyIndex, Duration::from_micros(3));
        m.stages()
            .record(WriteStage::RedbApply, Duration::from_micros(3_400));
        // The inbox rides back out so the request channel stays
        // connected for as long as the handle under test lives.
        (handle, inbox)
    }

    #[test]
    fn write_backpressure_is_labelled_by_job_class_and_cause() {
        use brain_ops::BackpressureCause;

        let sample = RegistrySample::with_refusals(
            &[BackpressureCause::QueueFull],
            &[
                BackpressureCause::QueueFull,
                BackpressureCause::QueueDeadline,
            ],
        );
        let mut out = String::new();
        render_space_registry_metrics(&mut out, &[(3, sample)]);
        let series: Vec<&str> = out
            .lines()
            .filter(|line| line.starts_with("brain_space_write_backpressure_total{"))
            .collect();
        assert_eq!(series.len(), 10, "every class with every cause");
        for line in [
            "brain_space_write_backpressure_total{shard=\"3\",class=\"foreground\",cause=\"queue_full\"} 1",
            "brain_space_write_backpressure_total{shard=\"3\",class=\"foreground\",cause=\"queue_deadline\"} 0",
            "brain_space_write_backpressure_total{shard=\"3\",class=\"background\",cause=\"queue_full\"} 1",
            "brain_space_write_backpressure_total{shard=\"3\",class=\"background\",cause=\"queue_deadline\"} 1",
            "brain_space_write_backpressure_total{shard=\"3\",class=\"background\",cause=\"residency_full\"} 0",
        ] {
            assert!(series.contains(&line), "missing {line} in {series:#?}");
        }
    }

    #[test]
    fn confidence_sweep_family_renders_every_recorded_value() {
        let (handle, _inbox) = detached_handle(0);
        let m = handle.confidence_sweep_metrics();
        m.inc_cycles();
        m.add_rows_swept(9);
        m.add_rows_updated(4);
        m.set_last_avg_drift(0.25);
        m.observe_duration(0.002);
        let shards = vec![handle];
        let mut out = String::new();
        emit_confidence_sweep_metrics(&mut out, &shards);

        for line in [
            "brain_confidence_sweep_cycles_total{shard=\"0\"} 1",
            "brain_confidence_sweep_rows_swept_total{shard=\"0\"} 9",
            "brain_confidence_sweep_rows_updated_total{shard=\"0\"} 4",
            "brain_confidence_sweep_last_avg_drift{shard=\"0\"} 0.25",
            "brain_confidence_sweep_cycle_duration_seconds_sum{shard=\"0\"} 0.002",
            "brain_confidence_sweep_cycle_duration_seconds_count{shard=\"0\"} 1",
        ] {
            assert!(
                out.lines().any(|actual| actual == line),
                "missing {line} in:\n{out}"
            );
        }
    }

    #[test]
    fn an_llm_cache_handle_without_the_family_emits_only_headers() {
        let (handle, _inbox) = detached_handle(0);
        let shards = vec![handle];
        let mut out = String::new();
        emit_llm_cache_sweep_metrics(&mut out, &shards);

        for header in [
            "# HELP brain_llm_cache_sweeps_total LlmCacheSweeper ticks executed, whether or not rows expired.",
            "# TYPE brain_llm_cache_sweeps_total counter",
            "# HELP brain_llm_cache_rows_removed_total Expired extractor-response rows deleted from the per-shard LLM cache.",
            "# TYPE brain_llm_cache_rows_removed_total counter",
            "# HELP brain_llm_cache_sweep_duration_seconds Wall-clock duration of one LlmCacheSweeper tick.",
            "# TYPE brain_llm_cache_sweep_duration_seconds histogram",
        ] {
            assert!(
                out.lines().any(|line| line == header),
                "missing {header} in:\n{out}"
            );
        }
        assert!(!out.contains("brain_llm_cache_sweeps_total{"));
        assert!(out
            .lines()
            .all(|line| line.is_empty() || line.starts_with('#')));
    }

    #[test]
    fn writer_family_exposes_every_recorded_axis() {
        let (handle, _rx) = shard_with_recorded_write();
        let shards = vec![handle];
        let mut out = String::new();
        emit_writer_metrics(&mut out, &shards);

        for header in [
            "# HELP brain_writer_submit_total",
            "# TYPE brain_writer_submit_total counter",
            "# TYPE brain_writer_wal_skip_total counter",
            "# TYPE brain_writer_apply_errors_total counter",
            "# TYPE brain_writer_idempotency_total counter",
            "# TYPE brain_writer_submit_duration_seconds histogram",
        ] {
            assert!(out.contains(header), "missing {header} in:\n{out}");
        }

        assert!(out.contains(
            "brain_writer_submit_total{shard=\"0\",phase=\"upsert_memory\",outcome=\"ok\"} 1"
        ));
        assert!(out.contains(
            "brain_writer_submit_total{shard=\"0\",phase=\"upsert_memory\",outcome=\"err\"} 0"
        ));
        assert!(out.contains("brain_writer_wal_skip_total{shard=\"0\",phase=\"update_entity\"} 1"));
        assert!(out.contains(
            "brain_writer_apply_errors_total{shard=\"0\",phase=\"link\",error=\"not_found\"} 1"
        ));
        assert!(out.contains("brain_writer_idempotency_total{shard=\"0\",outcome=\"miss\"} 1"));
        assert!(out.contains(
            "brain_writer_submit_duration_seconds_count{shard=\"0\",phase=\"upsert_memory\"} 1"
        ));
    }

    /// Every degradation reason has to reach the scrape, or an operator
    /// cannot tell which kind of corruption they are looking at.
    /// One series per billing kind and nothing else: a namespace label would
    /// publish which tenants embed and how often.
    #[test]
    fn cue_cache_families_are_labelled_by_billing_only() {
        struct Byo;
        impl brain_embed::Dispatcher for Byo {
            fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
                Box::pin(async { Ok([0.0; brain_embed::VECTOR_DIM]) })
            }
            fn embed_batch<'a>(
                &'a self,
                texts: &'a [&'a str],
            ) -> brain_embed::EmbedBatchFuture<'a> {
                Box::pin(async move { Ok(vec![[0.0; brain_embed::VECTOR_DIM]; texts.len()]) })
            }
            fn query_prefix(&self) -> &str {
                ""
            }
            fn credential_identity(&self) -> Option<[u8; 16]> {
                Some([1; 16])
            }
            fn fingerprint(&self) -> [u8; 16] {
                [0; 16]
            }
        }
        let cache = brain_embed::CueCache::new(
            4 * brain_embed::ENTRY_BYTES as u64,
            std::num::NonZeroUsize::MIN,
        )
        .unwrap();
        let byo: std::sync::Arc<dyn brain_embed::Dispatcher> = std::sync::Arc::new(Byo);
        let test_space = [7; 16];
        let tenant = cache.scoped("acme", test_space, &byo);
        futures_lite::future::block_on(tenant.embed_query("cue")).unwrap();
        futures_lite::future::block_on(tenant.embed_query("cue")).unwrap();

        let mut out = String::new();
        write_cue_cache_metrics(&mut out, &cache.stats());
        for needle in [
            "# TYPE brain_embed_cue_cache_hits_total counter",
            "# TYPE brain_embed_cue_cache_entries gauge",
            "brain_embed_cue_cache_hits_total{billing=\"byo\"} 1",
            "brain_embed_cue_cache_misses_total{billing=\"byo\"} 1",
            "brain_embed_cue_cache_entries{billing=\"byo\"} 1",
            "brain_embed_cue_cache_hits_total{billing=\"operator\"} 0",
            "brain_embed_cue_cache_evictions_total{billing=\"operator\"} 0",
        ] {
            assert!(out.contains(needle), "missing {needle} in:\n{out}");
        }
        assert!(
            !out.contains("acme"),
            "no series may name a namespace:\n{out}"
        );
        assert!(!out.contains("namespace"), "{out}");

        // No shard spawned: every series is present at zero.
        let mut empty = String::new();
        emit_cue_cache_metrics(&mut empty, &[]);
        assert!(empty.contains("brain_embed_cue_cache_misses_total{billing=\"operator\"} 0"));
    }

    #[test]
    fn read_degrade_family_exposes_every_reason() {
        use brain_ops::metrics::read_degrade::{global, ReadDegradeReason};

        global().inc(ReadDegradeReason::PredicateQnameMissing);
        global().inc(ReadDegradeReason::RelationTypeQnameMissing);
        global().inc(ReadDegradeReason::EvidenceOverflowMissing);

        let mut out = String::new();
        emit_read_degrade_metrics(&mut out);

        assert!(out.contains("# HELP brain_read_degraded_rows_total"));
        assert!(out.contains("# TYPE brain_read_degraded_rows_total counter"));
        for reason in brain_ops::metrics::read_degrade::READ_DEGRADE_REASON_LABELS {
            let needle = format!("brain_read_degraded_rows_total{{reason=\"{reason}\"}} ");
            assert!(out.contains(&needle), "missing {needle} in:\n{out}");
        }
    }

    #[test]
    fn derivation_metrics_expose_only_bounded_stage_and_outcome_labels() {
        use brain_core::derivation_timing::{Outcome, Stage};
        let mut out = String::new();
        emit_derivation_timing(&mut out);
        let counts: Vec<_> = out
            .lines()
            .filter(|line| line.starts_with("brain_derivation_stage_duration_seconds_count{"))
            .collect();
        assert_eq!(counts.len(), Stage::ALL.len() * Outcome::ALL.len());
        for stage in Stage::ALL {
            for outcome in Outcome::ALL {
                let series = format!(
                    "{{stage=\"{}\",outcome=\"{}\"}}",
                    stage.label(),
                    outcome.label()
                );
                assert_eq!(
                    counts.iter().filter(|line| line.contains(&series)).count(),
                    1
                );
            }
        }
        assert!(out.contains("stage=\"compose\",outcome=\"deadline\",le=\"0.001\""));
        assert!(out.contains("stage=\"compose\",outcome=\"deadline\",le=\"300\""));
    }

    #[test]
    fn derivation_commit_metrics_expose_one_series_per_commit_stage() {
        use brain_core::derivation_timing::CommitStage;
        let mut out = String::new();
        emit_derivation_timing(&mut out);
        assert_eq!(
            out.matches("# TYPE brain_derivation_commit_stage_seconds histogram")
                .count(),
            1
        );
        for stage in CommitStage::ALL {
            let series = format!(
                "brain_derivation_commit_stage_seconds_count{{stage=\"{}\"}} ",
                stage.label()
            );
            assert_eq!(out.matches(&series).count(), 1, "{series}");
        }
        assert!(out.contains("stage=\"redb_commit\",le=\"0.00005\""));
        assert!(out.contains("stage=\"redb_commit\",le=\"5\""));
        assert!(out.contains("# TYPE brain_derivation_commit_members_total counter"));
    }

    #[test]
    fn write_stage_family_exposes_one_series_per_stage() {
        let (handle, _rx) = shard_with_recorded_write();
        let shards = vec![handle];
        let mut out = String::new();
        emit_write_stage_metrics(&mut out, &shards);

        assert!(out.contains(
            "# HELP brain_writer_stage_duration_ms Per-stage wall-clock latency of the synchronous write (ack) path, in milliseconds."
        ));
        assert!(out.contains("# TYPE brain_writer_stage_duration_ms histogram"));
        // Exactly one header pair for the whole family — Prometheus
        // rejects a repeated HELP line for the same metric name.
        assert_eq!(
            out.matches("# TYPE brain_writer_stage_duration_ms").count(),
            1
        );

        for stage in brain_ops::WRITE_STAGE_LABELS {
            assert!(
                out.contains(&format!(
                    "brain_writer_stage_duration_ms_count{{shard=\"0\",stage=\"{stage}\"}} 1"
                )),
                "stage {stage} missing a count line in:\n{out}"
            );
            assert!(
                out.contains(&format!(
                    "brain_writer_stage_duration_ms_bucket{{shard=\"0\",stage=\"{stage}\",le=\"+Inf\"}} 1"
                )),
                "stage {stage} missing its +Inf bucket in:\n{out}"
            );
        }

        // Observations are milliseconds: a 1.5 ms redb commit must
        // render as 1.5, not 0.0015 or 1500.
        assert!(
            out.contains(
                "brain_writer_stage_duration_ms_sum{shard=\"0\",stage=\"redb_commit\"} 1.5"
            ),
            "redb_commit sum not in milliseconds:\n{out}"
        );
    }

    #[test]
    fn write_stage_series_are_emitted_before_any_write_lands() {
        let (handle, _inbox) = detached_handle(0);
        let shards = vec![handle];
        let mut out = String::new();
        emit_write_stage_metrics(&mut out, &shards);
        for stage in brain_ops::WRITE_STAGE_LABELS {
            assert!(out.contains(&format!(
                "brain_writer_stage_duration_ms_count{{shard=\"0\",stage=\"{stage}\"}} 0"
            )));
        }
    }
}
