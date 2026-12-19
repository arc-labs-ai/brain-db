//! A namespace whose key custody is lost is quarantined: every operation on it
//! refuses with the permanent lost-custody error, shard-wide sweeps skip it,
//! and its WAL records are held in LSN order, unapplied and never discarded,
//! until an operator re-anchor lets the running shard replay them and lift
//! the quarantine. One tenant's custody fault never stops the shard.

use std::collections::{btree_map, BTreeMap};
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use brain_core::NamespaceId;
use brain_metadata::MetadataDbError;
use brain_planner::executor::context::StoreGate;
use brain_storage::wal::{DecodeOutcome, WalRecord};
use brain_storage::{NamespaceCatalog, NamespacePaths, NamespaceUuid};
use parking_lot::{Mutex, RwLock};
use tracing::{info, warn};

use super::keys::{KeystoreKeySources, NamespaceKeystoreError};

pub const HOLD_FILE: &str = "custody-hold.wal";
const HOLD_STAGING: &str = "custody-hold.wal.staging";

#[derive(Debug, thiserror::Error)]
pub enum QuarantineError {
    #[error("quarantine.hold_io: {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("quarantine.hold_unreadable: {path} at byte {offset}: {reason}")]
    Unreadable {
        path: PathBuf,
        offset: usize,
        reason: String,
    },
    #[error("quarantine.hold_conflict: {path}: lsn {lsn} is held with different bytes")]
    Conflict { path: PathBuf, lsn: u64 },
    #[error("quarantine.custody: {0}")]
    Custody(#[from] super::keys::NamespaceKeystoreError),
}

pub struct HeldRecords;

impl HeldRecords {
    pub fn path(namespace: &NamespacePaths) -> PathBuf {
        namespace.root().join(HOLD_FILE)
    }

    pub fn exists(namespace: &NamespacePaths) -> Result<bool, QuarantineError> {
        let path = Self::path(namespace);
        match fs::symlink_metadata(&path) {
            Ok(_) => Ok(true),
            Err(source) if source.kind() == io::ErrorKind::NotFound => Ok(false),
            Err(source) => Err(hold_io(&path, source)),
        }
    }

    pub fn load(namespace: &NamespacePaths) -> Result<BTreeMap<u64, WalRecord>, QuarantineError> {
        let path = Self::path(namespace);
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(source) if source.kind() == io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
            Err(source) => return Err(hold_io(&path, source)),
        };
        let mut records = BTreeMap::new();
        let mut offset = 0;
        while offset < bytes.len() {
            let unreadable = |reason| QuarantineError::Unreadable {
                path: path.clone(),
                offset,
                reason,
            };
            let (record, consumed) = match WalRecord::decode_one(&bytes[offset..]) {
                Ok(DecodeOutcome::Record { record, consumed }) => (record, consumed),
                Ok(DecodeOutcome::Truncated) => return Err(unreadable("truncated record".into())),
                Err(error) => return Err(unreadable(error.to_string())),
            };
            let lsn = record.lsn.raw();
            if records
                .last_key_value()
                .is_some_and(|(&last, _)| lsn <= last)
            {
                return Err(unreadable(format!("LSN {lsn} is not strictly ascending")));
            }
            records.insert(lsn, record);
            offset += consumed;
        }
        Ok(records)
    }

    pub fn persist(
        namespace: &NamespacePaths,
        records: &BTreeMap<u64, WalRecord>,
    ) -> Result<(), QuarantineError> {
        let mut bytes = Vec::new();
        for record in records.values() {
            record.encode_into(&mut bytes);
        }
        write_hold(namespace, &bytes)
    }

    pub fn merge(
        into: &mut BTreeMap<u64, WalRecord>,
        record: WalRecord,
        path: &Path,
    ) -> Result<(), QuarantineError> {
        let lsn = record.lsn.raw();
        match into.entry(lsn) {
            btree_map::Entry::Vacant(slot) => {
                slot.insert(record);
            }
            btree_map::Entry::Occupied(slot) => {
                if slot.get().encode() != record.encode() {
                    return Err(QuarantineError::Conflict {
                        path: path.to_owned(),
                        lsn,
                    });
                }
            }
        }
        Ok(())
    }

    pub fn remove(namespace: &NamespacePaths) -> Result<(), QuarantineError> {
        let path = Self::path(namespace);
        match fs::remove_file(&path) {
            Ok(()) => {}
            Err(source) if source.kind() == io::ErrorKind::NotFound => {}
            Err(source) => return Err(hold_io(&path, source)),
        }
        sync_directory(namespace.root())
    }
}

fn hold_io(path: &Path, source: io::Error) -> QuarantineError {
    QuarantineError::Io {
        path: path.to_owned(),
        source,
    }
}

fn sync_directory(path: &Path) -> Result<(), QuarantineError> {
    fs::File::open(path)
        .and_then(|directory| directory.sync_all())
        .map_err(|source| hold_io(path, source))
}

fn write_hold(namespace: &NamespacePaths, bytes: &[u8]) -> Result<(), QuarantineError> {
    let staging = namespace.root().join(HOLD_STAGING);
    let path = HeldRecords::path(namespace);
    let mut file = fs::File::create(&staging).map_err(|source| hold_io(&staging, source))?;
    file.write_all(bytes)
        .and_then(|()| file.sync_all())
        .map_err(|source| hold_io(&staging, source))?;
    fs::rename(&staging, &path).map_err(|source| hold_io(&path, source))?;
    sync_directory(namespace.root())
}

#[derive(Clone, Debug)]
enum Cause {
    Lost(String),
    HoldOnly,
    HoldUnreadable(String),
}

impl Cause {
    fn as_str(&self) -> &'static str {
        match self {
            Self::Lost(_) => "custody_lost",
            Self::HoldOnly => "hold_pending",
            Self::HoldUnreadable(_) => "hold_unreadable",
        }
    }

    fn reason(&self) -> &str {
        match self {
            Self::Lost(detail) | Self::HoldUnreadable(detail) => detail,
            Self::HoldOnly => "",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Held,
    Lifting,
}

struct Entry {
    address: NamespaceUuid,
    cause: Cause,
    held: u64,
    phase: Phase,
}

pub struct Quarantine {
    any: AtomicBool,
    entries: RwLock<BTreeMap<NamespaceId, Entry>>,
    pending: Mutex<BTreeMap<NamespaceUuid, Vec<WalRecord>>>,
}

impl Quarantine {
    pub fn assess(catalog: &NamespaceCatalog, custody: Option<&KeystoreKeySources>) -> Self {
        let Some(custody) = custody else {
            return Self::empty();
        };
        let mut entries = BTreeMap::new();
        for (&id, entry) in catalog.snapshot().iter() {
            let paths = NamespacePaths::at(catalog.shard_root(), entry.uuid);
            if !paths.root().is_dir() {
                continue;
            }
            let lost = match custody.check_custody(&paths) {
                Ok(()) => None,
                Err(error @ NamespaceKeystoreError::ReplicaLost { .. }) => {
                    Some(Cause::Lost(error.to_string()))
                }
                // A pending hold still quarantines the namespace to preserve WAL order.
                Err(_) => None,
            };
            let (cause, held) = match HeldRecords::load(&paths) {
                Ok(records) if !records.is_empty() => {
                    (lost.or(Some(Cause::HoldOnly)), records.len() as u64)
                }
                Ok(_) => (lost, 0),
                Err(error) => (Some(Cause::HoldUnreadable(error.to_string())), 0),
            };
            if let Some(cause) = cause {
                entries.insert(
                    id,
                    Entry {
                        address: entry.uuid,
                        cause,
                        held,
                        phase: Phase::Held,
                    },
                );
            }
        }
        Self {
            any: AtomicBool::new(!entries.is_empty()),
            entries: RwLock::new(entries),
            pending: Mutex::new(BTreeMap::new()),
        }
    }

    pub fn empty() -> Self {
        Self {
            any: AtomicBool::new(false),
            entries: RwLock::new(BTreeMap::new()),
            pending: Mutex::new(BTreeMap::new()),
        }
    }

    pub fn holds(&self, address: NamespaceUuid) -> bool {
        self.any.load(Ordering::Acquire)
            && self
                .entries
                .read()
                .values()
                .any(|entry| entry.address == address)
    }

    pub fn hold(&self, address: NamespaceUuid, record: &WalRecord) {
        self.pending
            .lock()
            .entry(address)
            .or_default()
            .push(record.clone());
    }

    /// An unreadable hold keeps its bytes; records held after it are appended in LSN order and the namespace stays quarantined until an operator repairs the hold.
    pub fn persist_holds(&self, catalog: &NamespaceCatalog) -> Result<u64, QuarantineError> {
        let mut pending = self.pending.lock();
        let mut total = 0;
        while let Some(mut batch) = pending.first_entry() {
            let address = *batch.key();
            let paths = NamespacePaths::at(catalog.shard_root(), address);
            let path = HeldRecords::path(&paths);
            let records = batch.get_mut();
            let (held, unreadable) = match HeldRecords::load(&paths) {
                Ok(mut merged) => {
                    for record in records.iter().cloned() {
                        HeldRecords::merge(&mut merged, record, &path)?;
                    }
                    HeldRecords::persist(&paths, &merged)?;
                    (merged.len() as u64, None)
                }
                Err(QuarantineError::Unreadable { reason, .. }) => {
                    let mut bytes = fs::read(&path).map_err(|source| hold_io(&path, source))?;
                    records.sort_by_key(|record| record.lsn.raw());
                    for record in records.iter() {
                        record.encode_into(&mut bytes);
                    }
                    write_hold(&paths, &bytes)?;
                    (records.len() as u64, Some(reason))
                }
                Err(error) => return Err(error),
            };
            let mut entries = self.entries.write();
            total +=
                if let Some(entry) = entries.values_mut().find(|entry| entry.address == address) {
                    if let Some(reason) = unreadable {
                        entry.cause = Cause::HoldUnreadable(reason);
                        entry.held += held;
                    } else {
                        entry.held = held;
                    }
                    self.any.store(true, Ordering::Release);
                    entry.held
                } else {
                    held
                };
            batch.remove();
        }
        Ok(total)
    }

    pub fn intact_holds(&self) -> Vec<(NamespaceId, NamespaceUuid)> {
        self.entries
            .read()
            .iter()
            .filter(|(_, entry)| matches!(entry.cause, Cause::HoldOnly))
            .map(|(&id, entry)| (id, entry.address))
            .collect()
    }

    pub fn begin_lift(&self, namespace: NamespaceId) -> Result<LiftTicket, LiftRefusal> {
        let mut entries = self.entries.write();
        let entry = entries
            .get_mut(&namespace)
            .ok_or(LiftRefusal::NotQuarantined)?;
        if entry.phase == Phase::Lifting {
            return Err(LiftRefusal::InProgress);
        }
        if matches!(entry.cause, Cause::HoldUnreadable(_)) {
            return Err(LiftRefusal::HoldUnreadable);
        }
        entry.phase = Phase::Lifting;
        self.any.store(true, Ordering::Release);
        Ok(LiftTicket {
            namespace,
            address: entry.address,
            held: entry.held,
        })
    }

    pub fn abort_lift(&self, ticket: LiftTicket, reason: &str) {
        {
            let mut entries = self.entries.write();
            if let Some(entry) = entries.get_mut(&ticket.namespace) {
                entry.phase = Phase::Held;
                self.any.store(true, Ordering::Release);
            }
        }
        warn!(target: "brain_server::shard", namespace = %ticket.address, held_records = ticket.held, reason, "namespace quarantine lift failed; the namespace stays quarantined");
    }

    pub fn finish_lift(&self, ticket: LiftTicket, held_replayed: u64) -> LiftOutcome {
        {
            let mut entries = self.entries.write();
            entries.remove(&ticket.namespace);
            self.any.store(!entries.is_empty(), Ordering::Release);
        }
        info!(target: "brain_server::shard", namespace = %ticket.address, held_replayed, "namespace quarantine lifted: custody restored and held WAL records replayed in order");
        LiftOutcome::Lifted { held_replayed }
    }

    pub fn report(&self) -> QuarantineReport {
        QuarantineReport {
            namespaces: self
                .entries
                .read()
                .values()
                .map(|entry| {
                    (
                        entry.address,
                        entry.held,
                        entry.cause.as_str(),
                        entry.cause.reason().to_owned(),
                    )
                })
                .collect(),
        }
    }
}

pub struct LiftTicket {
    namespace: NamespaceId,
    address: NamespaceUuid,
    held: u64,
}

impl LiftTicket {
    pub fn namespace(&self) -> NamespaceId {
        self.namespace
    }

    pub fn address(&self) -> NamespaceUuid {
        self.address
    }

    pub fn held(&self) -> u64 {
        self.held
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LiftRefusal {
    NotQuarantined,
    InProgress,
    HoldUnreadable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LiftOutcome {
    Lifted { held_replayed: u64 },
    Held,
    NotQuarantined,
}

impl LiftOutcome {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Lifted { .. } => "lifted",
            Self::Held => "held",
            Self::NotQuarantined => "none",
        }
    }

    pub fn held_replayed(&self) -> u64 {
        match *self {
            Self::Lifted { held_replayed } => held_replayed,
            Self::Held | Self::NotQuarantined => 0,
        }
    }
}

impl StoreGate for Quarantine {
    fn refusal(&self, namespace: NamespaceId) -> Option<MetadataDbError> {
        if !self.any.load(Ordering::Acquire) {
            return None;
        }
        self.entries.read().get(&namespace).map(|entry| {
            let address = entry.address;
            let cause = entry.cause.as_str();
            let held = entry.held;
            MetadataDbError::KeyCustodyLost {
                namespace: address.to_string(),
                detail: format!("keystore.quarantined: namespace {address}: key custody is lost ({cause}); {held} WAL records are held; every operation refuses until POST /v1/admin/namespaces/{address}/custody/re-anchor lifts the quarantine"),
            }
        })
    }

    fn enter(&self, namespace: NamespaceId, address: NamespaceUuid, detail: &str) {
        let mut entries = self.entries.write();
        if let btree_map::Entry::Vacant(slot) = entries.entry(namespace) {
            slot.insert(Entry {
                address,
                cause: Cause::Lost(detail.to_owned()),
                held: 0,
                phase: Phase::Held,
            });
            self.any.store(true, Ordering::Release);
            drop(entries);
            warn!(target: "brain_server::shard", namespace = %address, held_records = 0u64, cause = "custody_lost", reason = %detail, "namespace quarantined: key custody is lost; its operations are refused and its WAL records are held until an operator re-anchor");
        }
    }
}

pub struct QuarantineReport {
    namespaces: Vec<(NamespaceUuid, u64, &'static str, String)>,
}

impl QuarantineReport {
    pub fn log(&self) {
        for (address, held_records, cause, reason) in &self.namespaces {
            warn!(target: "brain_server::shard", namespace = %address, held_records, cause, reason = %reason, "namespace quarantined: key custody is lost; its operations are refused and its WAL records are held until an operator re-anchor");
        }
    }
}
