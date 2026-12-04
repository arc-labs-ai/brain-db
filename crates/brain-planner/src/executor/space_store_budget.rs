//! Shard-local admission and resource accounting for exact space generations.

use std::collections::{
    hash_map::{Entry as MapEntry, OccupiedEntry},
    HashMap,
};
use std::sync::Arc;

use brain_storage::SpaceIdentity;

/// Limits or measured reservations within one shard's space-store envelope.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SpaceStoreCapacity {
    entries: u64,
    cold_opens: u64,
    cache_bytes: u64,
    file_descriptors: u64,
}

impl SpaceStoreCapacity {
    #[must_use]
    pub const fn new(
        entries: u64,
        cold_opens: u64,
        cache_bytes: u64,
        file_descriptors: u64,
    ) -> Self {
        Self {
            entries,
            cold_opens,
            cache_bytes,
            file_descriptors,
        }
    }

    #[must_use]
    pub const fn entries(self) -> u64 {
        self.entries
    }

    #[must_use]
    pub const fn cold_opens(self) -> u64 {
        self.cold_opens
    }

    #[must_use]
    pub const fn cache_bytes(self) -> u64 {
        self.cache_bytes
    }

    #[must_use]
    pub const fn file_descriptors(self) -> u64 {
        self.file_descriptors
    }

    fn fits_within(self, limit: Self) -> bool {
        self.entries <= limit.entries
            && self.cold_opens <= limit.cold_opens
            && self.cache_bytes <= limit.cache_bytes
            && self.file_descriptors <= limit.file_descriptors
    }

    fn add_within(self, charge: Self, limit: Self) -> Result<Self, SpaceStoreBudgetError> {
        use SpaceStoreResource::{CacheBytes, ColdOpens, Entries, FileDescriptors};

        fn add(
            used: u64,
            charge: u64,
            limit: u64,
            resource: SpaceStoreResource,
        ) -> Result<u64, SpaceStoreBudgetError> {
            used.checked_add(charge)
                .filter(|value| *value <= limit)
                .ok_or(SpaceStoreBudgetError::Exhausted(resource))
        }

        Ok(Self::new(
            add(self.entries, charge.entries, limit.entries, Entries)?,
            add(
                self.cold_opens,
                charge.cold_opens,
                limit.cold_opens,
                ColdOpens,
            )?,
            add(
                self.cache_bytes,
                charge.cache_bytes,
                limit.cache_bytes,
                CacheBytes,
            )?,
            add(
                self.file_descriptors,
                charge.file_descriptors,
                limit.file_descriptors,
                FileDescriptors,
            )?,
        ))
    }

    fn subtract(self, charge: Self) -> Self {
        Self::new(
            self.entries - charge.entries,
            self.cold_opens - charge.cold_opens,
            self.cache_bytes - charge.cache_bytes,
            self.file_descriptors - charge.file_descriptors,
        )
    }
}

/// Maximum cache bytes and descriptors reserved for the lifetime of one entry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpaceStoreCharge {
    cache_bytes: u64,
    file_descriptors: u64,
}

impl SpaceStoreCharge {
    pub fn new(cache_bytes: u64, file_descriptors: u64) -> Result<Self, SpaceStoreBudgetError> {
        if cache_bytes == 0 || file_descriptors == 0 {
            return Err(SpaceStoreBudgetError::InvalidCharge);
        }
        Ok(Self {
            cache_bytes,
            file_descriptors,
        })
    }

    fn opening(self) -> SpaceStoreCapacity {
        SpaceStoreCapacity::new(1, 1, self.cache_bytes, self.file_descriptors)
    }

    fn remaining(self) -> SpaceStoreCapacity {
        SpaceStoreCapacity::new(1, 0, self.cache_bytes, self.file_descriptors)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpaceStoreAdmissionClass {
    Ordinary,
    Recovery,
}

#[derive(Debug)]
pub enum SpaceStoreAdmission {
    /// The caller owns submission of the only cold open for this entry.
    Start(SpaceStoreOpenAttempt),
    Opening,
    Resident,
}

/// Correlates a completion with an opening in this ledger.
#[derive(Debug)]
pub struct SpaceStoreOpenAttempt(Attempt);

impl SpaceStoreOpenAttempt {
    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.0.identity
    }
}

/// Correlates a completion with a closing in this ledger.
#[derive(Debug)]
pub struct SpaceStoreCloseAttempt(Attempt);

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum SpaceStoreResource {
    #[error("entry")]
    Entries,
    #[error("cold-open slot")]
    ColdOpens,
    #[error("cache byte")]
    CacheBytes,
    #[error("file descriptor")]
    FileDescriptors,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum SpaceStoreBudgetError {
    #[error("invalid space-store capacity or recovery reserve")]
    InvalidCapacity,
    #[error("space stores require a nonzero cache and descriptor reservation")]
    InvalidCharge,
    #[error("space-store {0} budget exhausted")]
    Exhausted(SpaceStoreResource),
    #[error("space store is closing")]
    Closing,
    #[error("space store is not resident")]
    NotResident,
    #[error("space-store completion does not match the outstanding attempt")]
    StaleAttempt,
    #[error("space-store attempt identifiers exhausted")]
    AttemptExhausted,
}

#[derive(Debug)]
struct Attempt {
    owner: Arc<()>,
    identity: SpaceIdentity,
    sequence: u64,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Phase {
    Opening,
    Resident,
    Closing,
}

struct Entry {
    phase: Phase,
    class: SpaceStoreAdmissionClass,
    charge: SpaceStoreCharge,
    sequence: u64,
}

/// Owns the charges throughout opening, residency and closing. Callers own
/// the actual store, its leases and the proof that cleanup has completed.
pub struct SpaceStoreBudget {
    owner: Arc<()>,
    entries: HashMap<SpaceIdentity, Entry>,
    sequence: u64,
    total_limit: SpaceStoreCapacity,
    ordinary_limit: SpaceStoreCapacity,
    total: SpaceStoreCapacity,
    ordinary: SpaceStoreCapacity,
}

impl SpaceStoreBudget {
    /// Ordinary entries cannot use the configured recovery reserve. Recovery
    /// claims can use any unoccupied capacity within the total envelope.
    pub fn new(
        total: SpaceStoreCapacity,
        recovery_reserve: SpaceStoreCapacity,
    ) -> Result<Self, SpaceStoreBudgetError> {
        if !SpaceStoreCapacity::new(1, 1, 1, 1).fits_within(total)
            || total.cold_opens > total.entries
            || !recovery_reserve.fits_within(total)
        {
            return Err(SpaceStoreBudgetError::InvalidCapacity);
        }
        Ok(Self {
            owner: Arc::new(()),
            entries: HashMap::new(),
            sequence: 0,
            total_limit: total,
            ordinary_limit: total.subtract(recovery_reserve),
            total: SpaceStoreCapacity::default(),
            ordinary: SpaceStoreCapacity::default(),
        })
    }

    #[must_use]
    pub const fn reserved(&self) -> SpaceStoreCapacity {
        self.total
    }

    /// Check completion ownership without consuming capacity or changing phase.
    pub fn validate_open_attempt(
        &self,
        attempt: &SpaceStoreOpenAttempt,
    ) -> Result<(), SpaceStoreBudgetError> {
        self.validate_attempt(&attempt.0, Phase::Opening)
    }

    pub fn admit(
        &mut self,
        identity: SpaceIdentity,
        class: SpaceStoreAdmissionClass,
        charge: SpaceStoreCharge,
    ) -> Result<SpaceStoreAdmission, SpaceStoreBudgetError> {
        if let Some(entry) = self.entries.get(&identity) {
            return match entry.phase {
                Phase::Opening => Ok(SpaceStoreAdmission::Opening),
                Phase::Resident => Ok(SpaceStoreAdmission::Resident),
                Phase::Closing => Err(SpaceStoreBudgetError::Closing),
            };
        }
        let total = self.total.add_within(charge.opening(), self.total_limit)?;
        let ordinary = if class == SpaceStoreAdmissionClass::Ordinary {
            self.ordinary
                .add_within(charge.opening(), self.ordinary_limit)?
        } else {
            self.ordinary
        };
        let sequence = self
            .sequence
            .checked_add(1)
            .ok_or(SpaceStoreBudgetError::AttemptExhausted)?;
        let attempt = Attempt {
            owner: self.owner.clone(),
            identity,
            sequence,
        };
        self.entries.insert(
            identity,
            Entry {
                phase: Phase::Opening,
                class,
                charge,
                sequence,
            },
        );
        self.sequence = sequence;
        self.total = total;
        self.ordinary = ordinary;
        Ok(SpaceStoreAdmission::Start(SpaceStoreOpenAttempt(attempt)))
    }

    /// Release the cold-open slot after the store is installed as resident.
    pub fn mark_resident(
        &mut self,
        attempt: &SpaceStoreOpenAttempt,
    ) -> Result<(), SpaceStoreBudgetError> {
        let entry = self.matching_entry(&attempt.0, Phase::Opening)?.into_mut();
        entry.phase = Phase::Resident;
        let class = entry.class;
        self.release(class, SpaceStoreCapacity::new(0, 1, 0, 0));
        Ok(())
    }

    /// Remove a failed opening only after its resources have been cleaned up.
    pub fn finish_failed_open_cleanup(
        &mut self,
        attempt: &SpaceStoreOpenAttempt,
    ) -> Result<(), SpaceStoreBudgetError> {
        let entry = self.matching_entry(&attempt.0, Phase::Opening)?.remove();
        self.release(entry.class, entry.charge.opening());
        Ok(())
    }

    /// Mark a resident entry unavailable while its owner closes the store.
    pub fn begin_close(
        &mut self,
        identity: SpaceIdentity,
    ) -> Result<SpaceStoreCloseAttempt, SpaceStoreBudgetError> {
        let entry = self
            .entries
            .get_mut(&identity)
            .ok_or(SpaceStoreBudgetError::NotResident)?;
        match entry.phase {
            Phase::Opening => return Err(SpaceStoreBudgetError::NotResident),
            Phase::Closing => return Err(SpaceStoreBudgetError::Closing),
            Phase::Resident => entry.phase = Phase::Closing,
        }
        Ok(SpaceStoreCloseAttempt(Attempt {
            owner: self.owner.clone(),
            identity,
            sequence: entry.sequence,
        }))
    }

    /// Release the remaining charge only after the matching store has closed.
    pub fn finish_close(
        &mut self,
        attempt: &SpaceStoreCloseAttempt,
    ) -> Result<(), SpaceStoreBudgetError> {
        let entry = self.matching_entry(&attempt.0, Phase::Closing)?.remove();
        self.release(entry.class, entry.charge.remaining());
        Ok(())
    }

    fn matching_entry(
        &mut self,
        attempt: &Attempt,
        phase: Phase,
    ) -> Result<OccupiedEntry<'_, SpaceIdentity, Entry>, SpaceStoreBudgetError> {
        self.validate_attempt(attempt, phase)?;
        match self.entries.entry(attempt.identity) {
            MapEntry::Occupied(entry) => Ok(entry),
            MapEntry::Vacant(_) => unreachable!("validated entry remains present"),
        }
    }

    fn validate_attempt(
        &self,
        attempt: &Attempt,
        phase: Phase,
    ) -> Result<(), SpaceStoreBudgetError> {
        if !Arc::ptr_eq(&attempt.owner, &self.owner) {
            return Err(SpaceStoreBudgetError::StaleAttempt);
        }
        match self.entries.get(&attempt.identity) {
            Some(entry) if entry.phase == phase && entry.sequence == attempt.sequence => Ok(()),
            _ => Err(SpaceStoreBudgetError::StaleAttempt),
        }
    }

    fn release(&mut self, class: SpaceStoreAdmissionClass, charge: SpaceStoreCapacity) {
        self.total = self.total.subtract(charge);
        if class == SpaceStoreAdmissionClass::Ordinary {
            self.ordinary = self.ordinary.subtract(charge);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::SpaceId;
    use brain_storage::NamespaceUuid;
    use uuid::Uuid;

    use SpaceStoreAdmission::{Opening, Resident, Start};
    use SpaceStoreAdmissionClass::{Ordinary, Recovery};
    use SpaceStoreBudgetError::{
        AttemptExhausted, Closing, Exhausted, InvalidCapacity, InvalidCharge, StaleAttempt,
    };
    use SpaceStoreResource::{CacheBytes, ColdOpens, Entries, FileDescriptors};

    fn identity(namespace: u8, space: u8, generation: u8) -> SpaceIdentity {
        SpaceIdentity::new(
            NamespaceUuid::from_bytes([namespace; 16]),
            SpaceId(Uuid::from_bytes([space; 16])),
            Uuid::from_bytes([generation; 16]),
        )
        .unwrap()
    }

    fn space(index: u8) -> SpaceIdentity {
        identity(1, index, 1)
    }

    fn capacity(entries: u64, opens: u64, bytes: u64, fds: u64) -> SpaceStoreCapacity {
        SpaceStoreCapacity::new(entries, opens, bytes, fds)
    }

    fn ledger(limit: SpaceStoreCapacity) -> SpaceStoreBudget {
        SpaceStoreBudget::new(limit, SpaceStoreCapacity::default()).unwrap()
    }

    fn charge(bytes: u64, fds: u64) -> SpaceStoreCharge {
        SpaceStoreCharge::new(bytes, fds).unwrap()
    }

    fn start(
        budget: &mut SpaceStoreBudget,
        id: SpaceIdentity,
        class: SpaceStoreAdmissionClass,
        charge: SpaceStoreCharge,
    ) -> SpaceStoreOpenAttempt {
        let Start(attempt) = budget.admit(id, class, charge).unwrap() else {
            panic!("expected a new cold open");
        };
        attempt
    }

    #[test]
    fn validates_limits_and_nonzero_charges() {
        for (total, reserve) in [
            (capacity(0, 1, 40, 8), capacity(0, 0, 0, 0)),
            (capacity(1, 2, 40, 8), capacity(0, 0, 0, 0)),
            (capacity(2, 1, 40, 8), capacity(1, 1, 41, 1)),
            (capacity(2, 1, 40, 8), capacity(3, 1, 5, 1)),
        ] {
            assert_eq!(
                SpaceStoreBudget::new(total, reserve).err(),
                Some(InvalidCapacity)
            );
        }
        assert_eq!(SpaceStoreCharge::new(0, 1), Err(InvalidCharge));
        assert_eq!(SpaceStoreCharge::new(1, 0), Err(InvalidCharge));
    }

    #[test]
    fn coalesces_only_the_exact_namespace_space_and_generation() {
        let mut budget = ledger(capacity(4, 4, 40, 8));
        let id = identity(1, 1, 1);
        let attempt = start(&mut budget, id, Ordinary, charge(10, 2));
        assert!(matches!(
            budget.admit(id, Recovery, charge(u64::MAX, 2)),
            Ok(Opening)
        ));
        assert_eq!(budget.reserved(), capacity(1, 1, 10, 2));
        budget.mark_resident(&attempt).unwrap();
        assert!(matches!(
            budget.admit(id, Ordinary, charge(20, 5)),
            Ok(Resident)
        ));
        assert_eq!(budget.reserved(), capacity(1, 0, 10, 2));
        for distinct in [identity(2, 1, 1), identity(1, 2, 1), identity(1, 1, 2)] {
            start(&mut budget, distinct, Ordinary, charge(10, 2));
        }
        assert_eq!(budget.reserved(), capacity(4, 3, 40, 8));
    }

    #[test]
    fn open_and_entry_bounds_hold_through_residency() {
        let mut budget = ledger(capacity(2, 1, 40, 8));
        let first = start(&mut budget, space(1), Ordinary, charge(10, 2));
        assert_eq!(
            budget.admit(space(2), Ordinary, charge(10, 2)).err(),
            Some(Exhausted(ColdOpens))
        );
        assert_eq!(budget.reserved(), capacity(1, 1, 10, 2));
        budget.mark_resident(&first).unwrap();
        let second = start(&mut budget, space(2), Ordinary, charge(10, 2));
        budget.mark_resident(&second).unwrap();
        assert_eq!(
            budget.admit(space(3), Ordinary, charge(10, 2)).err(),
            Some(Exhausted(Entries))
        );
        assert_eq!(budget.reserved(), capacity(2, 0, 20, 4));
    }

    #[test]
    fn byte_and_descriptor_overflow_leaves_every_balance_intact() {
        for (initial, request, resource) in [
            (charge(u64::MAX, 1), charge(1, 1), CacheBytes),
            (charge(1, u64::MAX), charge(1, 1), FileDescriptors),
        ] {
            let mut budget = ledger(capacity(3, 3, u64::MAX, u64::MAX));
            let attempt = start(&mut budget, space(1), Ordinary, initial);
            let before = budget.reserved();
            assert_eq!(
                budget.admit(space(2), Ordinary, request).err(),
                Some(Exhausted(resource))
            );
            assert_eq!(budget.reserved(), before);
            budget.finish_failed_open_cleanup(&attempt).unwrap();
            assert_eq!(budget.reserved(), capacity(0, 0, 0, 0));
        }
    }

    #[test]
    fn ordinary_admission_cannot_consume_any_recovery_dimension() {
        let total = capacity(4, 3, 60, 12);
        for (reserve, resource) in [
            (capacity(3, 0, 0, 0), Entries),
            (capacity(0, 2, 0, 0), ColdOpens),
            (capacity(0, 0, 45, 0), CacheBytes),
            (capacity(0, 0, 0, 9), FileDescriptors),
        ] {
            let mut budget = SpaceStoreBudget::new(total, reserve).unwrap();
            start(&mut budget, space(1), Ordinary, charge(10, 2));
            assert_eq!(
                budget.admit(space(2), Ordinary, charge(10, 2)).err(),
                Some(Exhausted(resource))
            );
            assert_eq!(budget.reserved(), capacity(1, 1, 10, 2));
            start(&mut budget, space(2), Recovery, charge(10, 2));
            assert_eq!(budget.reserved(), capacity(2, 2, 20, 4));
        }
    }

    #[test]
    fn recovery_and_ordinary_still_share_the_hard_total() {
        let mut budget =
            SpaceStoreBudget::new(capacity(3, 3, 30, 6), capacity(1, 1, 10, 2)).unwrap();
        let recovery = start(&mut budget, space(1), Recovery, charge(20, 4));
        start(&mut budget, space(2), Ordinary, charge(10, 2));
        assert_eq!(
            budget.admit(space(3), Recovery, charge(1, 1)).err(),
            Some(Exhausted(CacheBytes))
        );
        assert_eq!(
            budget.admit(space(3), Ordinary, charge(1, 1)).err(),
            Some(Exhausted(CacheBytes))
        );
        assert_eq!(budget.reserved(), capacity(2, 2, 30, 6));
        budget.finish_failed_open_cleanup(&recovery).unwrap();
        start(&mut budget, space(3), Ordinary, charge(10, 2));
        start(&mut budget, space(4), Recovery, charge(10, 2));
        assert_eq!(budget.reserved(), capacity(3, 3, 30, 6));
    }

    #[test]
    fn failed_open_retains_its_charge_until_confirmed_cleanup() {
        let mut budget = ledger(capacity(2, 1, 10, 2));
        let failed = start(&mut budget, space(1), Ordinary, charge(10, 2));
        assert!(matches!(
            budget.admit(space(1), Ordinary, charge(10, 2)),
            Ok(Opening)
        ));
        assert_eq!(
            budget.admit(space(2), Ordinary, charge(10, 2)).err(),
            Some(Exhausted(ColdOpens))
        );
        assert_eq!(budget.reserved(), capacity(1, 1, 10, 2));
        budget.finish_failed_open_cleanup(&failed).unwrap();
        let newer = start(&mut budget, space(1), Ordinary, charge(10, 2));
        assert_eq!(budget.mark_resident(&failed), Err(StaleAttempt));
        assert_eq!(
            budget.finish_failed_open_cleanup(&failed),
            Err(StaleAttempt)
        );
        assert_eq!(budget.reserved(), capacity(1, 1, 10, 2));
        budget.mark_resident(&newer).unwrap();
    }

    #[test]
    fn closing_keeps_same_identity_unavailable_and_all_remaining_charges() {
        let mut budget = ledger(capacity(2, 2, 10, 2));
        let id = space(1);
        let opened = start(&mut budget, id, Ordinary, charge(10, 2));
        budget.mark_resident(&opened).unwrap();
        let closing = budget.begin_close(id).unwrap();
        assert_eq!(
            budget.admit(id, Recovery, charge(10, 2)).err(),
            Some(Closing)
        );
        assert_eq!(budget.begin_close(id).err(), Some(Closing));
        assert_eq!(
            budget.admit(space(2), Ordinary, charge(1, 1)).err(),
            Some(Exhausted(CacheBytes))
        );
        assert_eq!(budget.reserved(), capacity(1, 0, 10, 2));
        budget.finish_close(&closing).unwrap();
        let reopened = start(&mut budget, id, Ordinary, charge(5, 1));
        budget.mark_resident(&reopened).unwrap();
        let newest_close = budget.begin_close(id).unwrap();
        assert_eq!(budget.finish_close(&closing), Err(StaleAttempt));
        assert_eq!(
            budget.finish_failed_open_cleanup(&opened),
            Err(StaleAttempt)
        );
        assert_eq!(budget.reserved(), capacity(1, 0, 5, 1));
        budget.finish_close(&newest_close).unwrap();
        assert_eq!(budget.reserved(), capacity(0, 0, 0, 0));
    }

    #[test]
    fn matching_identity_and_sequence_from_another_ledger_are_stale() {
        let mut first = ledger(capacity(1, 1, 10, 2));
        let mut second = ledger(capacity(1, 1, 10, 2));
        let id = space(1);
        let foreign = start(&mut first, id, Ordinary, charge(10, 2));
        let local = start(&mut second, id, Ordinary, charge(10, 2));
        assert_eq!(foreign.identity(), id);
        assert_eq!(first.validate_open_attempt(&foreign), Ok(()));
        assert_eq!(second.validate_open_attempt(&foreign), Err(StaleAttempt));
        assert_eq!(second.reserved(), capacity(1, 1, 10, 2));
        assert_eq!(second.mark_resident(&foreign), Err(StaleAttempt));
        assert_eq!(
            second.finish_failed_open_cleanup(&foreign),
            Err(StaleAttempt)
        );
        first.mark_resident(&foreign).unwrap();
        assert_eq!(first.validate_open_attempt(&foreign), Err(StaleAttempt));
        second.mark_resident(&local).unwrap();
        let foreign_close = first.begin_close(id).unwrap();
        let local_close = second.begin_close(id).unwrap();
        assert_eq!(second.finish_close(&foreign_close), Err(StaleAttempt));
        assert_eq!(second.reserved(), capacity(1, 0, 10, 2));
        second.finish_close(&local_close).unwrap();
    }

    #[test]
    fn exhausted_attempt_counter_never_reuses_identity_or_blocks_close() {
        let mut budget = ledger(capacity(2, 2, 20, 4));
        budget.sequence = u64::MAX - 1;
        let opened = start(&mut budget, space(1), Ordinary, charge(10, 2));
        assert_eq!(
            budget.admit(space(2), Ordinary, charge(10, 2)).err(),
            Some(AttemptExhausted)
        );
        assert_eq!(budget.reserved(), capacity(1, 1, 10, 2));
        budget.mark_resident(&opened).unwrap();
        let closing = budget.begin_close(space(1)).unwrap();
        budget.finish_close(&closing).unwrap();
        assert_eq!(budget.reserved(), capacity(0, 0, 0, 0));
    }
}
