//! The space summary of a generation leaving residency: its registry row,
//! recorded in the namespace control store so SPACE_LIST reads the space
//! without opening it. See `brain_metadata::SpaceSummaries`.

use brain_core::NamespaceId;
use brain_metadata::{SpaceSummaries, SpaceSummary};
use brain_planner::executor::context::NamespaceStores;
use brain_planner::executor::ResidentSpaceRecords;

/// Where a closing generation records its summary.
pub struct ClosingSummary {
    stores: NamespaceStores,
    namespace: NamespaceId,
}

impl ClosingSummary {
    pub fn new(stores: NamespaceStores, namespace: NamespaceId) -> Self {
        Self { stores, namespace }
    }

    /// Record the registry row of `records`, and the stamp of its oldest
    /// retained history entry, as its space's summary. The caller owns
    /// `records` alone, so no write can follow the reads here. A failure leaves the space without a summary, and SPACE_LIST
    /// reads it from its records. Blocking pool only.
    pub fn record(&self, records: &ResidentSpaceRecords) {
        let identity = records.identity();
        let recorded = records
            .try_read(identity)
            .map_err(|error| error.to_string())
            .and_then(|read| {
                let row = read.registry_read().map_err(|error| error.to_string())?;
                let oldest = read
                    .oldest_history_stamp()
                    .map_err(|error| error.to_string())?;
                Ok((row, oldest))
            })
            .and_then(|(row, oldest)| {
                row.map(|row| (row, oldest))
                    .ok_or_else(|| "the generation has no registry row".to_owned())
            })
            .and_then(|(row, oldest)| {
                let control = self
                    .stores
                    .get(self.namespace)
                    .map_err(|error| error.to_string())?;
                let summary = SpaceSummary::new(
                    row.space_string,
                    row.created_at_unix_nanos,
                    row.last_active_unix_nanos,
                    row.memory_count,
                    row.session_count,
                    oldest,
                );
                SpaceSummaries::new(control.db())
                    .record(&[(identity, summary)])
                    .map_err(|error| error.to_string())
            });
        if let Err(error) = recorded {
            tracing::warn!(
                error = %error,
                space_id = %identity.space().0,
                "space summary was not recorded; listing reads the space from its records"
            );
        }
    }
}
