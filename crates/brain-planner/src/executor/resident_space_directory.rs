//! Shard-local blocking ownership of budgeted exact-generation records files.
//! Callers retain authentication, current placement and custody authority.

use std::collections::HashMap;

use brain_storage::SpaceIdentity;

use super::{
    ClosedSpaceRecords, DrainingSpaceRecords, ResidentSpaceRecords, ResidentSpaceRecordsError,
    ResidentSpaceUse, SpaceStoreAdmission, SpaceStoreAdmissionClass, SpaceStoreBudget,
    SpaceStoreBudgetError, SpaceStoreCapacity, SpaceStoreCharge, SpaceStoreCloseAttempt,
    SpaceStoreOpenAttempt,
};

pub enum ResidentSpaceAdmission {
    /// Submit exactly one owned cold-open job; keep this token through cleanup.
    Start(SpaceStoreOpenAttempt),
    /// An existing job owns this exact generation. No second open is admitted.
    JoinPending,
    Use(ResidentSpaceUse),
}

#[derive(Debug, thiserror::Error)]
pub enum ResidentSpaceDirectoryError {
    #[error(transparent)]
    Budget(#[from] SpaceStoreBudgetError),
    #[error(transparent)]
    Records(#[from] ResidentSpaceRecordsError),
    #[error("completed resident belongs to another generation")]
    WrongGeneration,
    #[error("space generation is not draining")]
    NotDraining,
}

/// Refusal retains the supplied file owner for return to its job or explicit
/// blocking cleanup. The directory does not consume or install that owner.
pub struct RefusedSpaceOpen {
    error: Box<ResidentSpaceDirectoryError>,
    resident: Box<ResidentSpaceRecords>,
}

impl RefusedSpaceOpen {
    pub fn into_parts(self) -> (ResidentSpaceDirectoryError, ResidentSpaceRecords) {
        (*self.error, *self.resident)
    }
}

/// A refused cleanup returns its continuation untouched. A failed cleanup
/// returns its error/remaining owner and leaves the opening fully charged.
pub enum FailedSpaceOpenCleanup<F, E> {
    Refused {
        error: SpaceStoreBudgetError,
        cleanup: F,
    },
    Cleanup(E),
}

pub enum ResidentSpaceClose {
    Pending,
    Closed(ClosedSpaceRecords),
}

enum Entry {
    Opening,
    Resident(ResidentSpaceRecords),
    Draining {
        records: DrainingSpaceRecords,
        attempt: SpaceStoreCloseAttempt,
    },
}

/// One owner per exact generation within an incoming bounded budget. All
/// methods, cleanup continuations and drops run on the owning blocking worker.
/// Drain this owner before shutdown; dropping it does not revoke accepted uses.
pub struct ResidentSpaceDirectory {
    entries: HashMap<SpaceIdentity, Entry>,
    budget: SpaceStoreBudget,
}

impl ResidentSpaceDirectory {
    /// Existing reservations cannot be adopted without their resource owners;
    /// refusal returns the incoming ledger unchanged.
    // The refusal hands back the caller's own ledger: the `Err` is a returned
    // resource, not a description of a failure.
    #[allow(clippy::result_large_err)]
    pub fn new(budget: SpaceStoreBudget) -> Result<Self, SpaceStoreBudget> {
        if budget.reserved() != SpaceStoreCapacity::default() {
            return Err(budget);
        }
        Ok(Self {
            entries: HashMap::new(),
            budget,
        })
    }

    #[must_use]
    pub fn reserved(&self) -> SpaceStoreCapacity {
        self.budget.reserved()
    }

    pub fn acquire(
        &mut self,
        identity: SpaceIdentity,
        class: SpaceStoreAdmissionClass,
        charge: SpaceStoreCharge,
    ) -> Result<ResidentSpaceAdmission, ResidentSpaceDirectoryError> {
        match self.budget.admit(identity, class, charge)? {
            SpaceStoreAdmission::Start(attempt) => {
                self.entries.insert(identity, Entry::Opening);
                Ok(ResidentSpaceAdmission::Start(attempt))
            }
            SpaceStoreAdmission::Opening => Ok(ResidentSpaceAdmission::JoinPending),
            SpaceStoreAdmission::Resident => {
                let Some(Entry::Resident(records)) = self.entries.get(&identity) else {
                    unreachable!("resident ledger entry owns its records")
                };
                Ok(ResidentSpaceAdmission::Use(records.try_acquire(identity)?))
            }
        }
    }

    /// Keep the job token on both success and refusal. Duplicate, stale and
    /// foreign completions never release a charge or silently drop a file.
    pub fn complete_open(
        &mut self,
        attempt: &SpaceStoreOpenAttempt,
        resident: ResidentSpaceRecords,
    ) -> Result<(), RefusedSpaceOpen> {
        let validation = self
            .budget
            .validate_open_attempt(attempt)
            .map_err(Into::into)
            .and_then(|()| {
                if resident.identity() == attempt.identity() {
                    Ok(())
                } else {
                    Err(ResidentSpaceDirectoryError::WrongGeneration)
                }
            });
        if let Err(error) = validation {
            return Err(RefusedSpaceOpen {
                error: Box::new(error),
                resident: Box::new(resident),
            });
        }
        self.budget
            .mark_resident(attempt)
            .expect("validated opening has exclusive directory ownership");
        let previous = self
            .entries
            .insert(attempt.identity(), Entry::Resident(resident));
        debug_assert!(matches!(previous, Some(Entry::Opening)));
        Ok(())
    }

    /// Run the failed job's remaining resource cleanup while its full opening
    /// reservation is held. Only successful cleanup releases that reservation.
    /// On error the caller retains the token and any returned remaining owner.
    pub fn cleanup_failed_open<F, E>(
        &mut self,
        attempt: &SpaceStoreOpenAttempt,
        cleanup: F,
    ) -> Result<(), FailedSpaceOpenCleanup<F, E>>
    where
        F: FnOnce() -> Result<(), E>,
    {
        if let Err(error) = self.budget.validate_open_attempt(attempt) {
            return Err(FailedSpaceOpenCleanup::Refused { error, cleanup });
        }
        cleanup().map_err(FailedSpaceOpenCleanup::Cleanup)?;
        self.budget
            .finish_failed_open_cleanup(attempt)
            .expect("cleanup retains exclusive opening ownership");
        let previous = self.entries.remove(&attempt.identity());
        debug_assert!(matches!(previous, Some(Entry::Opening)));
        Ok(())
    }

    pub fn begin_close(
        &mut self,
        identity: SpaceIdentity,
    ) -> Result<(), ResidentSpaceDirectoryError> {
        let attempt = self.budget.begin_close(identity)?;
        let Some(Entry::Resident(records)) = self.entries.remove(&identity) else {
            unreachable!("resident ledger entry owns its records")
        };
        self.entries.insert(
            identity,
            Entry::Draining {
                records: records.begin_close(),
                attempt,
            },
        );
        Ok(())
    }

    /// The directory keeps a pending draining owner. Release its budget only
    /// after the resident owner has dropped the database and returned Closed.
    pub fn poll_close(
        &mut self,
        identity: SpaceIdentity,
    ) -> Result<ResidentSpaceClose, ResidentSpaceDirectoryError> {
        if !matches!(self.entries.get(&identity), Some(Entry::Draining { .. })) {
            return Err(ResidentSpaceDirectoryError::NotDraining);
        }
        let Some(Entry::Draining { records, attempt }) = self.entries.remove(&identity) else {
            unreachable!("checked draining entry remains present")
        };
        match records.try_close() {
            Err(records) => {
                self.entries
                    .insert(identity, Entry::Draining { records, attempt });
                Ok(ResidentSpaceClose::Pending)
            }
            Ok(closed) => {
                self.budget
                    .finish_close(&attempt)
                    .expect("directory owns the exact close attempt");
                Ok(ResidentSpaceClose::Closed(closed))
            }
        }
    }
}
