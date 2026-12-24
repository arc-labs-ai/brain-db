//! Why a consolidation attempt failed, how many attempts each cluster has
//! failed, and the counters operators read.
//!
//! A cluster whose summary fails for a [persistent](ConsolidationFailure::is_persistent)
//! reason is attempted at most [`MAX_CLUSTER_ATTEMPTS`] times; the worker
//! then gives it up and settles its memories unconsolidated. A transient
//! failure is retried after the space's fault backoff and never gives a
//! cluster up.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

use brain_core::MemoryId;

use crate::workers::SpaceDerivationTarget;

/// The most failed attempts a cluster takes for persistent reasons before it
/// is given up.
pub const MAX_CLUSTER_ATTEMPTS: u32 = 3;

/// The most clusters whose failed attempts one worker remembers.
pub const CLUSTER_ATTEMPTS_CAPACITY: usize = 256;

/// Why one consolidation attempt wrote nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConsolidationFailure {
    /// The provider refused the summary request as made (a `4xx` that is not
    /// a throttle or an authentication failure).
    ProviderRejected,
    /// The provider rejected the namespace's credential.
    CredentialRejected,
    /// The provider's rate limit or quota held the request back.
    ProviderThrottled,
    /// The provider could not be reached, timed out or failed on its side.
    ProviderUnavailable,
    /// The reply's body was not the shape the provider's API defines.
    MalformedReply,
    /// The reply reached the output-token budget before the summary ended.
    Truncated,
    /// The reply carried no summary text: blank, filtered or refused.
    EmptyReply,
    /// The summary is not storable as a consolidated memory.
    InvalidSummary,
    /// The summary's embedding could not be made.
    Embedding,
    /// The space's owner refused or could not serve a load or a commit.
    Owner,
}

impl ConsolidationFailure {
    /// Every reason, in metric order.
    pub const ALL: [Self; 10] = [
        Self::ProviderRejected,
        Self::CredentialRejected,
        Self::ProviderThrottled,
        Self::ProviderUnavailable,
        Self::MalformedReply,
        Self::Truncated,
        Self::EmptyReply,
        Self::InvalidSummary,
        Self::Embedding,
        Self::Owner,
    ];

    /// The reason's metric label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ProviderRejected => "provider_rejected",
            Self::CredentialRejected => "credential_rejected",
            Self::ProviderThrottled => "provider_throttled",
            Self::ProviderUnavailable => "provider_unavailable",
            Self::MalformedReply => "malformed_reply",
            Self::Truncated => "truncated",
            Self::EmptyReply => "empty_reply",
            Self::InvalidSummary => "invalid_summary",
            Self::Embedding => "embedding",
            Self::Owner => "owner",
        }
    }

    /// Whether the same request fails the same way on retry: the cluster's
    /// attempts count toward giving it up. A transient reason only defers the
    /// space.
    pub const fn is_persistent(self) -> bool {
        matches!(
            self,
            Self::ProviderRejected
                | Self::MalformedReply
                | Self::Truncated
                | Self::EmptyReply
                | Self::InvalidSummary
        )
    }

    /// Whether the provider deferred the request through throttling or unavailability.
    pub const fn is_transient_provider(self) -> bool {
        matches!(self, Self::ProviderThrottled | Self::ProviderUnavailable)
    }

    const fn index(self) -> usize {
        match self {
            Self::ProviderRejected => 0,
            Self::CredentialRejected => 1,
            Self::ProviderThrottled => 2,
            Self::ProviderUnavailable => 3,
            Self::MalformedReply => 4,
            Self::Truncated => 5,
            Self::EmptyReply => 6,
            Self::InvalidSummary => 7,
            Self::Embedding => 8,
            Self::Owner => 9,
        }
    }
}

impl std::fmt::Display for ConsolidationFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

const REASONS: usize = ConsolidationFailure::ALL.len();

/// One shard's consolidation failure counters, shared with the metrics
/// endpoint and the admin snapshot.
#[derive(Debug, Default)]
pub struct ConsolidationMetrics {
    failures: [AtomicU64; REASONS],
    abandoned: [AtomicU64; REASONS],
    /// The last failure's reason index plus one; zero before any failure.
    last_reason: AtomicU8,
    last_at_unix_secs: AtomicU64,
}

impl ConsolidationMetrics {
    pub fn new() -> Self {
        Self::default()
    }

    /// Counts one failed attempt at `at_unix_secs`.
    pub fn record_failure(&self, failure: ConsolidationFailure, at_unix_secs: u64) {
        self.failures[failure.index()].fetch_add(1, Ordering::Relaxed);
        self.last_at_unix_secs
            .store(at_unix_secs, Ordering::Relaxed);
        let code = u8::try_from(failure.index() + 1).unwrap_or(u8::MAX);
        self.last_reason.store(code, Ordering::Relaxed);
    }

    /// Counts one cluster given up after its last failure.
    pub fn record_abandoned(&self, failure: ConsolidationFailure) {
        self.abandoned[failure.index()].fetch_add(1, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> ConsolidationMetricsSnapshot {
        let mut snapshot = ConsolidationMetricsSnapshot::default();
        for reason in ConsolidationFailure::ALL {
            snapshot.failures[reason.index()] =
                self.failures[reason.index()].load(Ordering::Relaxed);
            snapshot.abandoned[reason.index()] =
                self.abandoned[reason.index()].load(Ordering::Relaxed);
        }
        let code = usize::from(self.last_reason.load(Ordering::Relaxed));
        snapshot.last_failure = code
            .checked_sub(1)
            .and_then(|index| ConsolidationFailure::ALL.get(index).copied())
            .map(|reason| (reason, self.last_at_unix_secs.load(Ordering::Relaxed)));
        snapshot
    }
}

/// The counters at one instant.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConsolidationMetricsSnapshot {
    failures: [u64; REASONS],
    abandoned: [u64; REASONS],
    last_failure: Option<(ConsolidationFailure, u64)>,
}

impl ConsolidationMetricsSnapshot {
    /// Failed attempts with `reason`.
    pub fn failures(&self, reason: ConsolidationFailure) -> u64 {
        self.failures[reason.index()]
    }

    /// Clusters given up after failing with `reason`.
    pub fn abandoned(&self, reason: ConsolidationFailure) -> u64 {
        self.abandoned[reason.index()]
    }

    /// Failed attempts for every reason.
    pub fn total_failures(&self) -> u64 {
        self.failures.iter().sum()
    }

    /// The last failure's reason and when it happened, in Unix seconds.
    pub fn last_failure(&self) -> Option<(ConsolidationFailure, u64)> {
        self.last_failure
    }
}

/// Failed attempts per cluster, for persistent reasons only. A cluster is
/// one space's set of sources, whatever generation planned it. Holds at most
/// [`CLUSTER_ATTEMPTS_CAPACITY`] clusters, forgetting the oldest first.
#[derive(Default)]
pub struct ClusterAttempts {
    entries: VecDeque<(SpaceDerivationTarget, Vec<MemoryId>, u32)>,
}

impl ClusterAttempts {
    /// Records one more failed attempt of `sources` in `target` and answers
    /// the cluster's count.
    pub fn fail(&mut self, target: SpaceDerivationTarget, sources: &[MemoryId]) -> u32 {
        let attempts = match self.position(target, sources) {
            Some(index) => self.entries.remove(index).map_or(0, |(_, _, n)| n),
            None => 0,
        }
        .saturating_add(1);
        self.entries.push_back((target, sources.to_vec(), attempts));
        if self.entries.len() > CLUSTER_ATTEMPTS_CAPACITY {
            self.entries.pop_front();
        }
        attempts
    }

    /// Forgets the cluster's attempts.
    pub fn forget(&mut self, target: SpaceDerivationTarget, sources: &[MemoryId]) {
        if let Some(index) = self.position(target, sources) {
            self.entries.remove(index);
        }
    }

    fn position(&self, target: SpaceDerivationTarget, sources: &[MemoryId]) -> Option<usize> {
        self.entries
            .iter()
            .position(|(t, s, _)| *t == target && s.as_slice() == sources)
    }
}
