//! Cache outcomes and measured space work for a recall trace.

use brain_storage::frames::Tip;
use serde::ser::SerializeStruct;
use serde::{Serialize, Serializer};
use thiserror::Error;

use crate::cache::tier::Lookup;

use super::scan_plan::{Coverage, Strategy};

/// What the read path did for one space.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SpaceRead {
    pub space: [u8; 16],
    /// What the space held when the read began.
    #[serde(serialize_with = "serialize_tip")]
    pub tip: Tip,
    /// What the resident index covered, and so what had to be scanned.
    /// `tip_unavailable` refuses both a coverage claim and a published tip.
    pub coverage: &'static str,
    pub strategy: &'static str,
    pub frames_opened: u64,
    pub rows_scored: u64,
    pub rows_dropped_dead: u64,
    pub hits: u64,
    pub micros: u64,
}

impl From<SpaceRead> for brain_protocol::envelope::response::RecallTraceSpaceRead {
    fn from(read: SpaceRead) -> Self {
        use brain_protocol::envelope::response::{
            RecallTraceCoverage as CoverageWire, RecallTraceReadStrategy as StrategyWire,
            RecallTraceSpaceTip,
        };
        let scanned = matches!(read.strategy, "rescore" | "codes_then_rescore");
        Self {
            space: read.space,
            tip: (read.coverage != "tip_unavailable").then_some(RecallTraceSpaceTip {
                frames: read.tip.frames,
                rows: read.tip.rows,
            }),
            coverage: match read.coverage {
                "empty" => CoverageWire::Empty,
                "covered" => CoverageWire::Covered,
                "behind" => CoverageWire::Behind,
                "diverged" => CoverageWire::Diverged,
                _ => CoverageWire::Unknown,
            },
            strategy: match read.strategy {
                "rescore" => StrategyWire::Rescore,
                "codes_then_rescore" => StrategyWire::CodesThenRescore,
                "resident_hnsw" => StrategyWire::ResidentHnsw,
                "shared_hnsw" => StrategyWire::SharedHnsw,
                "mixed" => StrategyWire::Mixed,
                _ => StrategyWire::Unknown,
            },
            frames_opened: scanned.then_some(read.frames_opened),
            rows_scored: scanned.then_some(read.rows_scored),
            rows_dropped_dead: scanned.then_some(read.rows_dropped_dead),
            hits: read.hits,
            latency_micros: read.micros,
        }
    }
}

thread_local! {
    static ACTIVE_READ: std::cell::RefCell<Option<std::sync::Arc<parking_lot::Mutex<ReadTrace>>>> =
        const { std::cell::RefCell::new(None) };
}

struct ReadScope(Option<std::sync::Arc<parking_lot::Mutex<ReadTrace>>>);

impl Drop for ReadScope {
    fn drop(&mut self) {
        ACTIVE_READ.with(|active| *active.borrow_mut() = self.0.take());
    }
}

/// Collects only while this request is being polled. Suspended and cancelled
/// requests leave no collector installed on the executor thread.
pub(crate) async fn capture<F: std::future::Future>(
    enabled: bool,
    future: F,
) -> (
    F::Output,
    Vec<brain_protocol::envelope::response::RecallTraceSpaceRead>,
) {
    if !enabled {
        return (future.await, Vec::new());
    }
    let trace = std::sync::Arc::new(parking_lot::Mutex::new(ReadTrace::cold(0)));
    let mut future = std::pin::pin!(future);
    let output = std::future::poll_fn(|cx| {
        let previous = ACTIVE_READ.with(|active| active.replace(Some(trace.clone())));
        let _scope = ReadScope(previous);
        std::future::Future::poll(future.as_mut(), cx)
    })
    .await;
    let spaces = std::mem::take(&mut trace.lock().spaces);
    (output, spaces.into_iter().map(Into::into).collect())
}

/// No trace snapshot, timer or allocation is needed without a collector.
pub(crate) fn enabled() -> bool {
    ACTIVE_READ.with(|active| active.borrow().is_some())
}

/// Repeated scans of a space accumulate work in its first-read position.
pub(crate) fn record_space(read: SpaceRead) {
    ACTIVE_READ.with(|active| {
        let active = active.borrow();
        let Some(trace) = active.as_ref() else { return };
        let mut trace = trace.lock();
        if let Some(first) = trace
            .spaces
            .iter_mut()
            .find(|first| first.space == read.space)
        {
            if first.strategy != read.strategy {
                first.strategy = "mixed";
            }
            first.frames_opened = first.frames_opened.saturating_add(read.frames_opened);
            first.rows_scored = first.rows_scored.saturating_add(read.rows_scored);
            first.rows_dropped_dead = first
                .rows_dropped_dead
                .saturating_add(read.rows_dropped_dead);
            first.hits = first.hits.saturating_add(read.hits);
            first.micros = first.micros.saturating_add(read.micros);
        } else {
            trace.record_space(read);
        }
    });
}

/// What the read path did overall.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ReadTrace {
    /// Which tier answered: "answered", "vector_only" or "cold". An answered
    /// read performs neither embedding nor search.
    pub cache: &'static str,
    /// Nonzero only when the cue reached the provider.
    pub embed_micros: u64,
    pub spaces: Vec<SpaceRead>,
    pub fused: u64,
    pub returned: u64,
    pub total_micros: u64,
}

impl ReadTrace {
    /// Starts a provider-backed read with no recorded search work.
    #[must_use]
    pub fn cold(embed_micros: u64) -> Self {
        Self {
            cache: "cold",
            embed_micros,
            spaces: Vec::new(),
            fused: 0,
            returned: 0,
            total_micros: 0,
        }
    }

    /// Cache hits discard provider timing because their cue was not embedded.
    /// Fusion, returned counts and elapsed time are filled by the caller.
    #[must_use]
    pub fn from_lookup(lookup: &Lookup, embed_micros: u64) -> Self {
        match lookup {
            Lookup::Answered { .. } => Self {
                cache: "answered",
                ..Self::cold(0)
            },
            Lookup::VectorOnly { .. } => Self {
                cache: "vector_only",
                ..Self::cold(0)
            },
            Lookup::Cold => Self::cold(embed_micros),
        }
    }

    /// Records completed space work in read order. Supply one record per space.
    pub fn record_space(&mut self, read: SpaceRead) {
        self.spaces.push(read);
    }

    /// Frames opened and rows scored across every space. Counts saturate.
    #[must_use]
    pub fn totals(&self) -> (u64, u64) {
        self.spaces.iter().fold((0_u64, 0_u64), |totals, read| {
            (
                totals.0.saturating_add(read.frames_opened),
                totals.1.saturating_add(read.rows_scored),
            )
        })
    }

    /// Stage shares in hundredths of a percent of total elapsed time.
    ///
    /// Shares sum to 10_000; the rounding remainder belongs to `other`.
    /// Zero elapsed time and stage timers exceeding elapsed time refuse shares.
    pub fn shares(&self) -> Result<Shares, SharesError> {
        let scan_micros = self.scan_micros();
        if self.total_micros == 0 {
            return Err(SharesError::ZeroElapsedTime);
        }
        if u128::from(self.embed_micros).saturating_add(scan_micros) > u128::from(self.total_micros)
        {
            return Err(SharesError::OverlappingTimers {
                embed_micros: self.embed_micros,
                scan_micros,
                total_micros: self.total_micros,
            });
        }
        let share =
            |micros: u128| (micros.saturating_mul(10_000) / u128::from(self.total_micros)) as u32;
        let embed = share(u128::from(self.embed_micros));
        let scan = share(scan_micros);
        Ok(Shares {
            embed,
            scan,
            other: 10_000_u32.saturating_sub(embed.saturating_add(scan)),
        })
    }

    /// One line for a log, naming stages in descending elapsed-time order.
    /// Equal costs retain embed, scan, other order.
    /// Unavailable shares report their refusal alongside unmodified timers.
    #[must_use]
    pub fn summary(&self) -> String {
        let shares = self.shares();
        let scan_micros = self.scan_micros();
        let other_micros = u128::from(self.total_micros)
            .saturating_sub(u128::from(self.embed_micros))
            .saturating_sub(scan_micros);
        let mut stages = [
            (
                "embed",
                u128::from(self.embed_micros),
                shares.as_ref().ok().map(Shares::embed),
            ),
            ("scan", scan_micros, shares.as_ref().ok().map(Shares::scan)),
            (
                "other",
                other_micros,
                shares.as_ref().ok().map(Shares::other),
            ),
        ];
        stages.sort_by_key(|stage| std::cmp::Reverse(stage.1));
        let stages = stages
            .into_iter()
            .map(|(stage, micros, share)| match share {
                Some(share) => format!("{stage}={micros}us({}.{:02}%)", share / 100, share % 100),
                None => format!("{stage}={micros}us"),
            })
            .collect::<Vec<_>>()
            .join(" ");
        let shares_status = match shares {
            Ok(_) => String::new(),
            Err(error) => format!(" shares_unavailable=\"{error}\""),
        };
        let (frames, rows) = self.totals();
        format!(
            "{stages} cache={} frames_opened={frames} rows_scored={rows} \
             fused={} returned={} total={}us{shares_status}",
            self.cache, self.fused, self.returned, self.total_micros,
        )
    }

    #[must_use]
    fn scan_micros(&self) -> u128 {
        self.spaces.iter().fold(0_u128, |micros, read| {
            micros.saturating_add(u128::from(read.micros))
        })
    }
}

/// Stage shares in hundredths of a percent, summing to 10_000.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Shares {
    embed: u32,
    scan: u32,
    other: u32,
}

impl Shares {
    #[must_use]
    pub fn embed(&self) -> u32 {
        self.embed
    }

    #[must_use]
    pub fn scan(&self) -> u32 {
        self.scan
    }

    #[must_use]
    pub fn other(&self) -> u32 {
        self.other
    }
}

/// Refusals to attribute elapsed time to non-overlapping stage shares.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum SharesError {
    #[error("elapsed time is zero")]
    ZeroElapsedTime,
    #[error(
        "stage timers exceed elapsed time: embed={embed_micros}us \
         scan={scan_micros}us total={total_micros}us"
    )]
    OverlappingTimers {
        embed_micros: u64,
        scan_micros: u128,
        total_micros: u64,
    },
}

/// Stable trace labels for every resident coverage outcome.
#[must_use]
pub fn coverage_name(coverage: &Coverage) -> &'static str {
    match coverage {
        Coverage::Empty => "empty",
        Coverage::Covered => "covered",
        Coverage::Behind { .. } => "behind",
        Coverage::Diverged => "diverged",
    }
}

/// Stable trace labels for every space search strategy.
/// Exact plans rescore every row's pointer; code plans rescore a shortlist.
#[must_use]
pub fn strategy_name(strategy: Strategy) -> &'static str {
    match strategy {
        Strategy::ExactScan { .. } => "rescore",
        Strategy::CodesThenRescore { .. } => "codes_then_rescore",
    }
}

fn serialize_tip<S: Serializer>(tip: &Tip, serializer: S) -> Result<S::Ok, S::Error> {
    let mut fields = serializer.serialize_struct("Tip", 2)?;
    fields.serialize_field("frames", &tip.frames)?;
    fields.serialize_field("rows", &tip.rows)?;
    fields.end()
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::VECTOR_DIM;

    use super::super::space_scan::ScanReport;

    fn space_read(space: u8, frames: u64, rows: u64, micros: u64) -> SpaceRead {
        let report = ScanReport {
            absent_segment_rows: Vec::new(),
            rows_retried_after_reclamation: 0,
            frames_opened: frames,
            frames_refused: 0,
            rows_absent: 0,
            rows_scored: rows,
            rows_dropped_dead: 2,
        };
        SpaceRead {
            space: [space; 16],
            tip: Tip {
                sequence: 0,
                frames,
                rows,
            },
            coverage: coverage_name(&Coverage::Behind {
                tail_frames: frames,
                tail_rows: rows,
            }),
            strategy: strategy_name(Strategy::ExactScan { frames }),
            frames_opened: report.frames_opened,
            rows_scored: report.rows_scored,
            rows_dropped_dead: report.rows_dropped_dead,
            hits: 3,
            micros,
        }
    }

    #[test]
    fn answered_lookup_never_claims_an_embed_or_search() {
        let trace = ReadTrace::from_lookup(&Lookup::Answered { ids: vec![7, 9] }, 900);
        assert_eq!(trace.cache, "answered");
        assert_eq!(trace.embed_micros, 0);
        assert_eq!(trace.spaces, Vec::<SpaceRead>::new());
        assert_eq!(trace.totals(), (0, 0));
        assert_eq!((trace.fused, trace.returned, trace.total_micros), (0, 0, 0));
    }

    #[test]
    fn vector_lookup_never_claims_an_embed() {
        let lookup = Lookup::VectorOnly {
            vector: Box::new([0.0; VECTOR_DIM]),
        };
        let trace = ReadTrace::from_lookup(&lookup, 900);
        assert_eq!(trace.cache, "vector_only");
        assert_eq!(trace.embed_micros, 0);
        assert_eq!(trace.spaces, Vec::<SpaceRead>::new());
        assert_eq!(trace.totals(), (0, 0));
    }

    #[test]
    fn cold_reads_retain_provider_time() {
        let trace = ReadTrace::cold(913);
        assert_eq!(trace.cache, "cold");
        assert_eq!(trace.embed_micros, 913);
        assert_eq!(trace.spaces, Vec::<SpaceRead>::new());
        assert_eq!((trace.fused, trace.returned, trace.total_micros), (0, 0, 0));
        assert_eq!(ReadTrace::from_lookup(&Lookup::Cold, 913), trace);
        assert_eq!(ReadTrace::cold(0).embed_micros, 0);
    }

    #[test]
    fn every_coverage_variant_has_its_own_stable_name() {
        assert_eq!(coverage_name(&Coverage::Empty), "empty");
        assert_eq!(coverage_name(&Coverage::Covered), "covered");
        assert_eq!(
            coverage_name(&Coverage::Behind {
                tail_frames: 3,
                tail_rows: 17
            }),
            "behind",
        );
        assert_eq!(coverage_name(&Coverage::Diverged), "diverged");
    }

    #[test]
    fn every_strategy_variant_has_its_own_stable_name() {
        assert_eq!(strategy_name(Strategy::ExactScan { frames: 4 }), "rescore",);
        assert_eq!(
            strategy_name(Strategy::CodesThenRescore { shortlist: 20 }),
            "codes_then_rescore",
        );
    }

    #[test]
    fn records_retain_space_work_and_totals_span_all_spaces() {
        let mut trace = ReadTrace::cold(0);
        assert_eq!(trace.totals(), (0, 0));
        let first = space_read(1, 2, 300, 11);
        let second = space_read(2, 4, 800, 22);
        let third = space_read(3, 1, 20, 33);
        trace.record_space(first.clone());
        trace.record_space(second.clone());
        trace.record_space(third.clone());
        assert_eq!(trace.spaces, vec![first, second, third]);
        assert_eq!(trace.totals(), (7, 1_120));
    }

    #[test]
    fn totals_saturate_instead_of_wrapping() {
        let mut trace = ReadTrace::cold(0);
        trace.record_space(space_read(1, u64::MAX, u64::MAX, 0));
        trace.record_space(space_read(2, 4, 80, 0));
        assert_eq!(trace.totals(), (u64::MAX, u64::MAX));
    }

    #[test]
    fn shares_show_ninety_percent_provider_time_and_sum_to_one_hundred_percent() {
        let mut trace = ReadTrace::cold(900);
        trace.total_micros = 1_000;
        trace.record_space(space_read(1, 2, 300, 30));
        trace.record_space(space_read(2, 1, 80, 50));
        let shares = trace.shares().unwrap();
        assert_eq!(
            shares,
            Shares {
                embed: 9_000,
                scan: 800,
                other: 200,
            }
        );
        assert_eq!(shares.embed() + shares.scan() + shares.other(), 10_000);
    }

    #[test]
    fn rounding_remainder_belongs_to_other() {
        let mut trace = ReadTrace::cold(1);
        trace.total_micros = 3;
        trace.record_space(space_read(1, 1, 1, 2));
        assert_eq!(
            trace.shares(),
            Ok(Shares {
                embed: 3_333,
                scan: 6_666,
                other: 1,
            })
        );
    }

    #[test]
    fn zero_elapsed_time_refuses_shares() {
        let mut trace = ReadTrace::cold(900);
        trace.record_space(space_read(1, 1, 20, 80));
        assert_eq!(trace.shares(), Err(SharesError::ZeroElapsedTime));
        assert_eq!(
            ReadTrace::cold(0).shares(),
            Err(SharesError::ZeroElapsedTime)
        );
    }

    #[test]
    fn overlapping_timers_refuse_shares_with_the_measured_costs() {
        let mut trace = ReadTrace::cold(900);
        trace.total_micros = 1_000;
        trace.record_space(space_read(1, 1, 20, 300));
        assert_eq!(
            trace.shares(),
            Err(SharesError::OverlappingTimers {
                embed_micros: 900,
                scan_micros: 300,
                total_micros: 1_000,
            })
        );
    }

    #[test]
    fn maximum_timers_preserve_scan_cost_and_refuse_overlap() {
        let mut trace = ReadTrace::cold(u64::MAX);
        trace.total_micros = u64::MAX;
        trace.record_space(space_read(1, 1, 20, u64::MAX));
        trace.record_space(space_read(2, 1, 20, u64::MAX));
        let scan_micros = u128::from(u64::MAX).saturating_mul(2);
        assert_eq!(trace.scan_micros(), scan_micros);
        assert_eq!(
            trace.shares(),
            Err(SharesError::OverlappingTimers {
                embed_micros: u64::MAX,
                scan_micros,
                total_micros: u64::MAX,
            })
        );
        trace.embed_micros = 0;
        assert_eq!(
            trace.shares(),
            Err(SharesError::OverlappingTimers {
                embed_micros: 0,
                scan_micros,
                total_micros: u64::MAX,
            })
        );
        trace.total_micros = 1;
        assert_eq!(
            trace.shares(),
            Err(SharesError::OverlappingTimers {
                embed_micros: 0,
                scan_micros,
                total_micros: 1,
            })
        );
    }

    #[test]
    fn maximum_non_overlapping_timers_have_a_complete_share_set() {
        let mut trace = ReadTrace::cold(u64::MAX.saturating_sub(1));
        trace.total_micros = u64::MAX;
        trace.record_space(space_read(1, 1, 20, 1));
        assert_eq!(
            trace.shares(),
            Ok(Shares {
                embed: 9_999,
                scan: 0,
                other: 1,
            })
        );
    }

    #[test]
    fn overlap_smaller_than_percentage_rounding_still_refuses_shares() {
        let mut trace = ReadTrace::cold(10_000);
        trace.total_micros = 10_001;
        trace.record_space(space_read(1, 1, 20, 2));
        assert_eq!(
            trace.shares(),
            Err(SharesError::OverlappingTimers {
                embed_micros: 10_000,
                scan_micros: 2,
                total_micros: 10_001,
            })
        );
    }

    #[test]
    fn positive_elapsed_time_without_measured_stages_belongs_to_other() {
        let mut trace = ReadTrace::cold(0);
        trace.total_micros = 25;
        assert_eq!(
            trace.shares(),
            Ok(Shares {
                embed: 0,
                scan: 0,
                other: 10_000,
            })
        );
    }

    #[test]
    fn cold_summary_names_the_dominant_stage_first() {
        let mut trace = ReadTrace::cold(900);
        trace.total_micros = 1_000;
        trace.record_space(space_read(1, 2, 300, 80));
        trace.fused = 7;
        trace.returned = 3;
        assert_eq!(
            trace.summary(),
            "embed=900us(90.00%) scan=80us(8.00%) other=20us(2.00%) cache=cold \
             frames_opened=2 rows_scored=300 fused=7 returned=3 total=1000us",
        );
        trace.embed_micros = 80;
        trace.spaces[0].micros = 900;
        assert_eq!(
            trace.summary(),
            "scan=900us(90.00%) embed=80us(8.00%) other=20us(2.00%) cache=cold \
             frames_opened=2 rows_scored=300 fused=7 returned=3 total=1000us",
        );
    }

    #[test]
    fn summary_orders_by_elapsed_time_and_handles_empty_and_overlapping_reads() {
        let mut trace = ReadTrace::cold(1);
        trace.total_micros = u64::MAX;
        trace.record_space(space_read(1, 1, 1, 2));
        let summary = trace.summary();
        assert!(summary.starts_with("other="));
        assert!(summary.find("scan=2us").unwrap() < summary.find("embed=1us").unwrap());
        assert!(!summary.contains('\n'));
        trace.total_micros = 1;
        assert_eq!(
            trace.summary(),
            "scan=2us embed=1us other=0us cache=cold frames_opened=1 rows_scored=1 \
             fused=0 returned=0 total=1us shares_unavailable=\"stage timers exceed \
             elapsed time: embed=1us scan=2us total=1us\"",
        );
        assert_eq!(
            ReadTrace::cold(0).summary(),
            "embed=0us scan=0us other=0us cache=cold frames_opened=0 rows_scored=0 \
             fused=0 returned=0 total=0us shares_unavailable=\"elapsed time is zero\"",
        );
    }

    #[test]
    fn serialization_carries_the_tip_and_measured_space_work() {
        let mut trace = ReadTrace::cold(900);
        trace.total_micros = 1_000;
        trace.fused = 7;
        trace.returned = 3;
        trace.record_space(space_read(4, 2, 300, 80));
        assert_eq!(
            serde_json::to_value(&trace).unwrap(),
            serde_json::json!({
                "cache": "cold",
                "embed_micros": 900,
                "spaces": [{
                    "space": ([4_u8; 16]),
                    "tip": { "frames": 2, "rows": 300 },
                    "coverage": "behind",
                    "strategy": "rescore",
                    "frames_opened": 2,
                    "rows_scored": 300,
                    "rows_dropped_dead": 2,
                    "hits": 3,
                    "micros": 80,
                }],
                "fused": 7,
                "returned": 3,
                "total_micros": 1_000,
            })
        );
        assert_eq!(
            serde_json::to_value(trace.shares().unwrap()).unwrap(),
            serde_json::json!({
                "embed": 9_000, "scan": 800, "other": 200,
            })
        );
    }
    #[test]
    fn capture_is_scoped_to_each_poll_and_restores_nested_reads() {
        use std::future::Future;
        use std::task::{Context, Poll, Waker};
        let outer = async {
            assert!(enabled());
            record_space(space_read(1, 2, 30, 10));
            let (_, inner) = capture(true, async {
                record_space(space_read(2, 3, 40, 20));
            })
            .await;
            assert_eq!(inner[0].space, [2; 16]);
            assert!(enabled());
            record_space(space_read(1, 1, 20, 5));
            std::future::pending::<()>().await;
        };
        let mut future = Box::pin(capture(true, outer));
        let mut cx = Context::from_waker(Waker::noop());
        assert!(matches!(future.as_mut().poll(&mut cx), Poll::Pending));
        assert!(
            !enabled(),
            "a suspended recall must not collect another request's scans"
        );
        drop(future);
        assert!(!enabled());
    }

    #[test]
    fn repeated_scans_keep_one_section_and_accumulate_reported_work() {
        let (_, spaces) = futures_lite::future::block_on(capture(true, async {
            record_space(space_read(1, 2, 30, 10));
            record_space(space_read(1, 3, 40, 20));
        }));
        assert_eq!(spaces.len(), 1);
        assert_eq!(spaces[0].frames_opened, Some(5));
        assert_eq!(spaces[0].rows_scored, Some(70));
        assert_eq!(spaces[0].latency_micros, 30);
    }

    #[test]
    fn disabled_capture_never_installs_a_collector() {
        let (_, spaces) = futures_lite::future::block_on(capture(false, async {
            assert!(!enabled());
        }));
        assert!(spaces.is_empty());
        assert_eq!(spaces.capacity(), 0);
    }

    #[test]
    fn unavailable_tip_and_graph_counters_refuse_measurements() {
        let mut read = space_read(1, 2, 30, 10);
        read.coverage = "tip_unavailable";
        read.strategy = "shared_hnsw";
        let wire = brain_protocol::envelope::response::RecallTraceSpaceRead::from(read);
        assert!(wire.tip.is_none());
        assert!(wire.frames_opened.is_none());
        assert!(wire.rows_scored.is_none());
        assert!(wire.rows_dropped_dead.is_none());
    }
}
