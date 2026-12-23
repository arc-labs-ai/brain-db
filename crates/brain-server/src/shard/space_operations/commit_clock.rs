//! Where one derivation record's ordered commit spends its time.
//!
//! A record is timed from the extractor's submit through staging, the WAL,
//! the metadata apply and the lexical publication. Each part is a
//! [`CommitStage`]; a record that commits adds each part it reached once to
//! the process's commit-stage histograms and emits one DEBUG summary. A
//! record answered without a commit is not timed.

use std::time::{Duration, Instant};

use brain_core::derivation_timing::{CommitStage, CommitTimings};

/// The parts of one derivation record's commit timed so far.
pub struct CommitClock {
    timings: CommitTimings,
    members: usize,
    staged_at: Instant,
    durable_at: Option<Instant>,
}

impl CommitClock {
    /// A record of `members` memories whose staging just ended, with the
    /// parts `timings` collected up to here.
    #[must_use]
    pub fn staged(timings: CommitTimings, members: usize) -> Self {
        Self {
            timings,
            members,
            staged_at: Instant::now(),
            durable_at: None,
        }
    }

    /// The record became durable at `at`. Only the first call counts.
    pub fn durable(&mut self, at: Instant) {
        if self.durable_at.is_none() {
            self.durable_at = Some(at);
            self.timings.add(
                CommitStage::Wal,
                at.saturating_duration_since(self.staged_at),
            );
        }
    }

    /// Runs the record's apply, collecting every stage timed inside it on
    /// this thread. The wait since the record became durable is its apply
    /// wait.
    pub fn apply<T>(&mut self, work: impl FnOnce() -> T) -> T {
        let started = Instant::now();
        if let Some(durable_at) = self.durable_at {
            self.timings.add(
                CommitStage::ApplyWait,
                started.saturating_duration_since(durable_at),
            );
        }
        let result = self.timings.collect(work);
        self.timings.add(CommitStage::Apply, started.elapsed());
        result
    }

    /// The record's lexical publication took `elapsed`.
    pub fn published(&mut self, elapsed: Duration) {
        self.timings.add(CommitStage::LexicalPublication, elapsed);
    }

    /// The record committed: record every timed part and emit its summary.
    pub fn settle(self) {
        self.timings.record(self.members);
        self.log();
    }

    fn log(&self) {
        let us = |stage| {
            self.timings
                .get(stage)
                .map(|elapsed: Duration| elapsed.as_micros().min(u128::from(u64::MAX)) as u64)
        };
        tracing::debug!(
            members = self.members,
            lane_wait_us = us(CommitStage::LaneWait),
            staging_us = us(CommitStage::Staging),
            stage_reads_us = us(CommitStage::StageReads),
            entity_resolution_us = us(CommitStage::EntityResolution),
            question_entities_us = us(CommitStage::QuestionEntities),
            check_apply_us = us(CommitStage::CheckApply),
            seal_us = us(CommitStage::Seal),
            wal_us = us(CommitStage::Wal),
            apply_wait_us = us(CommitStage::ApplyWait),
            apply_us = us(CommitStage::Apply),
            member_apply_us = us(CommitStage::MemberApply),
            statement_indexing_us = us(CommitStage::StatementIndexing),
            memory_links_us = us(CommitStage::MemoryLinks),
            history_us = us(CommitStage::History),
            redb_commit_us = us(CommitStage::RedbCommit),
            hype_us = us(CommitStage::Hype),
            backlog_us = us(CommitStage::Backlog),
            lexical_publication_us = us(CommitStage::LexicalPublication),
            "derivation record committed",
        );
    }
}
