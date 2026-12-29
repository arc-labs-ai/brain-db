use std::collections::{HashMap, HashSet};
use std::num::NonZeroUsize;
use std::sync::{Arc, OnceLock, Weak};
use std::time::{Duration, Instant};

use brain_core::{nodes::EventDistinctKey, MemoryId, StatementId, SubjectId};
use brain_crypto::{GenerationBindingId, KeystoreError, KEK_LEN};
use brain_metadata::query_access::{ReadAdmission, RetainedReadPin, ScopedRead};
use brain_metadata::space_stats::statement_snapshot;
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::tables::statement::StatementMetadata;
use brain_metadata::{
    EventPosting, EventTimeSource, GenerationKeyError, GenerationReadKeys, RowScope,
};
use brain_ops::handlers::txn::{TxnAuthority, TxnId, TxnStore};
use brain_ops::RequestCaller;
use brain_planner::executor::{
    PageBinding, PinnedRecordsSnapshot, QueryDeadline, RecallReadPolicy, ResidentRecallRead,
};
use brain_planner::query::{QueryScope, ReadDomain};
use zeroize::Zeroizing;

use super::{
    unavailable, JobClass, LaneWork, NamespaceCustody, OpError, Ordering, PublishedRead,
    ResidentSpaceRecords, SlotKey, SlotRead, SpaceIdentity, SpaceReadCapacity, SpaceRegistry,
};
use crate::network::auth::AuthStore;
use parking_lot::Mutex;
use redb::ReadableTable;

const MAX_LEASES: usize = 32;
const CURSOR_FORMAT: u8 = 1;
const CURSOR_DOMAIN: &[u8] = b"brain-db:event-cursor";
const POSITION_LEN: usize = 1 + 16 + 8;
const CURSOR_LEN: usize = POSITION_LEN + blake3::OUT_LEN;

type LeaseId = [u8; 16];
type CursorSecret = Zeroizing<[u8; KEK_LEN]>;
static CURSOR_SECRET: OnceLock<Result<CursorSecret, brain_crypto::CryptoError>> = OnceLock::new();

/// An opaque continuation for one completed page of a retained view.
pub struct EventCursor([u8; CURSOR_LEN]);

impl EventCursor {
    pub const ENCODED_LEN: usize = CURSOR_LEN;

    pub fn into_bytes(self) -> [u8; CURSOR_LEN] {
        self.0
    }

    fn issue(secret: &CursorSecret, id: LeaseId, sequence: u64) -> Self {
        let mut bytes = [0; CURSOR_LEN];
        let (position, tag) = bytes.split_at_mut(POSITION_LEN);
        position[0] = CURSOR_FORMAT;
        position[1..17].copy_from_slice(&id);
        position[17..].copy_from_slice(&sequence.to_be_bytes());
        tag.copy_from_slice(Self::mac(secret, position).as_bytes());
        Self(bytes)
    }

    fn open(secret: &CursorSecret, bytes: &[u8]) -> Result<(LeaseId, u64), OpError> {
        let bytes = <&[u8; CURSOR_LEN]>::try_from(bytes).map_err(|_| invalid_cursor())?;
        let (position, tag) = bytes.split_at(POSITION_LEN);
        if Self::mac(secret, position).ne(tag) || position[0] != CURSOR_FORMAT {
            return Err(invalid_cursor());
        }
        let id = position[1..17].try_into().expect("fixed lease ID length");
        let sequence =
            u64::from_be_bytes(position[17..].try_into().expect("fixed sequence length"));
        Ok((id, sequence))
    }

    fn mac(secret: &CursorSecret, position: &[u8]) -> blake3::Hash {
        let mut input = [0; CURSOR_DOMAIN.len() + POSITION_LEN];
        input[..CURSOR_DOMAIN.len()].copy_from_slice(CURSOR_DOMAIN);
        input[CURSOR_DOMAIN.len()..].copy_from_slice(position);
        blake3::keyed_hash(secret, &input)
    }
}

fn invalid_cursor() -> OpError {
    OpError::InvalidRequest("event cursor is invalid or stale".into())
}

fn custody_error(error: GenerationKeyError) -> OpError {
    match error {
        GenerationKeyError::Custody(
            KeystoreError::KeyDestroyed { .. } | KeystoreError::SpaceKeyDestroyed { .. },
        ) => OpError::Unauthorized("event page key custody has been revoked".into()),
        other => unavailable(other),
    }
}

#[derive(Eq, PartialEq)]
struct Principal {
    org: [u8; 16],
    user: [u8; 16],
    subject: Option<SubjectId>,
    permissions: u32,
    delegated: bool,
}

struct EventTransaction {
    id: TxnId,
    authority: TxnAuthority,
    store: Arc<TxnStore>,
}

/// The effective caller and normalized operation authorized to use a view.
pub struct EventCursorBinding {
    key: SlotKey,
    principal: Principal,
    authorization_generation: [u8; 32],
    auth_store: Arc<AuthStore>,
    operation_digest: [u8; 32],
    transaction: Option<EventTransaction>,
}

impl EventCursorBinding {
    pub fn new(
        key: SlotKey,
        caller: &RequestCaller,
        auth_store: Arc<AuthStore>,
        authorization_generation: [u8; 32],
        operation_digest: [u8; 32],
    ) -> Result<Self, OpError> {
        caller.require(brain_metadata::api_keys::bits::RECALL, "RECALL")?;
        if caller.space_id != key.space() {
            return Err(OpError::Unauthorized("event scope has changed".into()));
        }
        Ok(Self {
            key,
            principal: Principal {
                org: caller.org_id,
                user: caller.user_id,
                subject: caller.mention_subject(),
                permissions: caller.permissions,
                delegated: caller.delegated,
            },
            authorization_generation,
            auth_store,
            operation_digest,
            transaction: None,
        })
    }

    pub fn with_transaction(
        mut self,
        id: TxnId,
        authority: TxnAuthority,
        store: Arc<TxnStore>,
    ) -> Self {
        self.transaction = Some(EventTransaction {
            id,
            authority,
            store,
        });
        self
    }

    fn same_authority(&self, other: &Self) -> bool {
        self.key == other.key
            && self.principal == other.principal
            && self.authorization_generation == other.authorization_generation
            && Arc::ptr_eq(&self.auth_store, &other.auth_store)
            && match (&self.transaction, &other.transaction) {
                (None, None) => true,
                (Some(a), Some(b)) => {
                    a.id == b.id && a.authority == b.authority && Arc::ptr_eq(&a.store, &b.store)
                }
                _ => false,
            }
    }

    fn page_binding(&self, domain: ReadDomain, lease: LeaseId) -> PageBinding {
        let transaction = self.transaction.as_ref().map(|transaction| {
            let mut identity = [0; 32];
            identity[..16].copy_from_slice(&transaction.id);
            identity[16..].copy_from_slice(&transaction.authority.connection_id());
            identity
        });
        PageBinding::new(
            domain,
            self.authorization_generation,
            transaction,
            u128::from_be_bytes(lease),
        )
    }

    fn require_current(&self) -> Result<(), OpError> {
        if self
            .auth_store
            .is_key_active(&self.authorization_generation)
            .map_err(unavailable)?
        {
            Ok(())
        } else {
            Err(OpError::Unauthorized(
                "event page authorization has been revoked".into(),
            ))
        }
    }

    fn overlay(&self, identity: SpaceIdentity) -> Result<HashSet<MemoryId>, OpError> {
        let Some(transaction) = &self.transaction else {
            return Ok(HashSet::new());
        };
        if transaction.authority.identity() != identity
            || transaction.authority.namespace() != self.key.namespace()
            || transaction.authority.space() != self.key.space()
            || transaction.authority.subject() != self.principal.subject
        {
            return Err(OpError::TxnNotFound);
        }
        transaction
            .store
            .with_scoped_buffer(transaction.id, &transaction.authority, |buffer| {
                Ok(buffer.tombstoned.clone())
            })
    }
}

#[derive(Clone)]
struct PageGeneration {
    identity: SpaceIdentity,
    records: Weak<ResidentSpaceRecords>,
    binding: GenerationBindingId,
}

impl PageGeneration {
    fn new(published: &PublishedRead) -> Self {
        Self {
            identity: published.identity(),
            records: Arc::downgrade(published.records()),
            binding: published.binding(),
        }
    }

    fn is_records(&self, records: &Arc<ResidentSpaceRecords>) -> bool {
        self.identity == records.identity()
            && std::ptr::eq(self.records.as_ptr(), Arc::as_ptr(records))
    }
}

struct Page {
    snapshot: PinnedRecordsSnapshot,
    pin: RetainedReadPin,
    read_at: u64,
    page_binding: PageBinding,
    read: SlotRead,
    generation: PageGeneration,
    binding: EventCursorBinding,
    overlay: HashSet<MemoryId>,
    sequence: u64,
    last: Option<EventDistinctKey>,
}

/// The admitted page in flight. Dropping it ends the lease.
pub struct EventPageLease {
    page: Box<Page>,
    custody: NamespaceCustody,
    seat: Seat,
}

/// A checked-out page whose execution passed the current authorization checks.
pub struct ExecutedEventPage(EventPageLease);

/// A page reads candidates in pinned order and verifies them in current scope.
pub struct EventPageRead<'a> {
    pinned: ResidentRecallRead<'a>,
    binding: PageBinding,
    current: &'a redb::ReadTransaction,
    memories: redb::ReadOnlyTable<[u8; 16], MemoryMetadata>,
    facts: redb::ReadOnlyTable<[u8; 16], StatementMetadata>,
    scope: RowScope,
    keys: &'a GenerationReadKeys,
    after: Option<&'a EventDistinctKey>,
    pinned_overlay: &'a HashSet<MemoryId>,
    current_overlay: &'a HashSet<MemoryId>,
}

impl<'a> EventPageRead<'a> {
    pub fn pinned(&self) -> &ResidentRecallRead<'a> {
        &self.pinned
    }

    pub fn binding(&self) -> PageBinding {
        self.binding
    }

    pub fn after(&self) -> Option<&'a EventDistinctKey> {
        self.after
    }

    /// Verify the fact and its witness against current tombstones, scope and key custody.
    /// A transaction's pinned forgets exclude their sources from every page.
    pub fn witness_visible(&self, fact: StatementId, source: MemoryId) -> Result<bool, OpError> {
        if self.pinned_overlay.contains(&source) {
            return Ok(false);
        }
        let fact = self.facts.get(fact.to_bytes()).map_err(unavailable)?;
        let fact = fact.ok_or_else(invalid_cursor)?.value();
        if fact.scope() != self.scope || !fact.is_current() {
            return Err(invalid_cursor());
        }
        self.source_visible(source)
    }

    pub fn posting_visible(
        &self,
        posting: &EventPosting,
        time: Option<EventTimeSource>,
    ) -> Result<bool, OpError> {
        if !self.witness_visible(posting.fact_id(), posting.witness().memory())? {
            return Ok(false);
        }
        if !posting
            .is_current(self.current, time)
            .map_err(unavailable)?
        {
            return Err(invalid_cursor());
        }
        if let Some(time) = time {
            for source in time.memories().into_iter().flatten() {
                if !self.source_visible(source)? {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    fn source_visible(&self, source: MemoryId) -> Result<bool, OpError> {
        if self.pinned_overlay.contains(&source) {
            return Ok(false);
        }
        if self.current_overlay.contains(&source) {
            return Err(invalid_cursor());
        }
        let memory = self
            .memories
            .get(source.to_be_bytes())
            .map_err(unavailable)?;
        let row = memory.ok_or_else(invalid_cursor)?.value();
        if RowScope::new(row.namespace(), row.space_id()) != self.scope || !row.is_active() {
            return Err(invalid_cursor());
        }
        self.keys
            .payload_key(row.subject())
            .map_err(custody_error)?;
        Ok(true)
    }
}

impl EventPageLease {
    /// Blocking pool only. Validate every candidate against current records and keys.
    pub fn with_view<T>(
        self,
        deadline: &QueryDeadline,
        execute: impl FnOnce(EventPageRead<'_>) -> Result<T, OpError>,
    ) -> Result<(ExecutedEventPage, T), OpError> {
        let page = &self.page;
        self.seat.require_running()?;
        page.binding.require_current()?;
        let overlay = page.binding.overlay(page.generation.identity)?;
        if self.custody.faulted().is_some() {
            return Err(unavailable("event page key custody needs reconciliation"));
        }
        let keys = self
            .custody
            .read_keys(
                page.generation.identity,
                page.generation.binding,
                NonZeroUsize::MIN,
            )
            .map_err(custody_error)?;
        let result = page.read.records().with_scoped_snapshot(
            OpError::RecallRecords,
            |current, scope| {
                let phase = page.snapshot.phase();
                let policy =
                    RecallReadPolicy::new(&keys, &|_, _| true, &|_| true, deadline, page.read_at);
                let pinned = ResidentRecallRead::resume(&phase, &page.pin, policy, &page.overlay)
                    .map_err(OpError::RecallRecords)?;
                let domain = ReadDomain::scoped(
                    QueryScope::from_authorized(phase.identity()),
                    pinned.scoped(),
                );
                if domain != page.page_binding.domain() {
                    return Err(invalid_cursor());
                }
                execute(EventPageRead {
                    pinned,
                    binding: page.page_binding,
                    current,
                    memories: current.open_table(MEMORIES_TABLE).map_err(unavailable)?,
                    facts: statement_snapshot(current).map_err(unavailable)?,
                    scope,
                    keys: &keys,
                    after: page.last.as_ref(),
                    pinned_overlay: &page.overlay,
                    current_overlay: &overlay,
                })
            },
        )?;
        page.binding.require_current()?;
        if page.binding.overlay(page.generation.identity)? != overlay {
            return Err(invalid_cursor());
        }
        self.seat.require_running()?;
        Ok((ExecutedEventPage(self), result))
    }
}

enum Entry {
    Opening,
    Running(PageGeneration),
    Idle { until: Instant, page: Box<Page> },
    Withdrawn,
}

#[derive(Default)]
struct Leases {
    entries: HashMap<LeaseId, Entry>,
    expiry_running: bool,
}

impl Leases {
    fn prune(&mut self, now: Instant) -> Option<Instant> {
        let mut next = None;
        self.entries.retain(|_, entry| match entry {
            Entry::Idle { until, .. } if *until <= now => false,
            Entry::Idle { until, .. } => {
                next = Some(next.map_or(*until, |at: Instant| at.min(*until)));
                true
            }
            _ => true,
        });
        next
    }
}

pub struct EventPages {
    secret: &'static CursorSecret,
    capacity: usize,
    /// How long a parked page is held for its cursor before it is dropped.
    idle_lease: Duration,
    leases: Mutex<Leases>,
}

struct Seat {
    owner: Arc<EventPages>,
    id: LeaseId,
}

impl Seat {
    fn require_running(&self) -> Result<(), OpError> {
        if matches!(
            self.owner.leases.lock().entries.get(&self.id),
            Some(Entry::Running(_))
        ) {
            Ok(())
        } else {
            Err(invalid_cursor())
        }
    }
}

impl Drop for Seat {
    fn drop(&mut self) {
        let mut leases = self.owner.leases.lock();
        if !matches!(leases.entries.get(&self.id), Some(Entry::Idle { .. })) {
            leases.entries.remove(&self.id);
        }
    }
}

impl EventPages {
    /// Running and parked pages share at most 32 leases and leave one
    /// read permit for ordinary reads. Parked leases last for `idle_lease`.
    pub fn new(read_capacity: SpaceReadCapacity, idle_lease: Duration) -> Result<Self, OpError> {
        let secret = CURSOR_SECRET
            .get_or_init(brain_crypto::generate_kek)
            .as_ref()
            .map_err(|error| OpError::Internal(format!("event cursor key setup: {error}")))?;
        Ok(Self {
            secret,
            capacity: MAX_LEASES.min(read_capacity.get().saturating_sub(1)),
            idle_lease,
            leases: Mutex::default(),
        })
    }

    fn reserve(self: &Arc<Self>) -> Result<Seat, OpError> {
        let id = *uuid::Uuid::new_v4().as_bytes();
        let mut leases = self.leases.lock();
        leases.prune(Instant::now());
        if leases.entries.len() >= self.capacity {
            return Err(OpError::Overloaded(
                "event page leases are at capacity".into(),
            ));
        }
        let std::collections::hash_map::Entry::Vacant(entry) = leases.entries.entry(id) else {
            return Err(OpError::Internal(
                "event page lease identifier collision".into(),
            ));
        };
        entry.insert(Entry::Opening);
        Ok(Seat {
            owner: Arc::clone(self),
            id,
        })
    }

    fn claim(
        self: &Arc<Self>,
        (id, sequence): (LeaseId, u64),
        binding: &EventCursorBinding,
    ) -> Result<(Seat, Box<Page>), OpError> {
        let mut leases = self.leases.lock();
        let Some(entry @ Entry::Idle { .. }) = leases.entries.get_mut(&id) else {
            return Err(invalid_cursor());
        };
        let Entry::Idle { until, page } = entry else {
            unreachable!()
        };
        if *until <= Instant::now() {
            leases.entries.remove(&id);
            return Err(invalid_cursor());
        }
        if page.sequence != sequence || !page.binding.same_authority(binding) {
            return Err(invalid_cursor());
        }
        if page.binding.operation_digest != binding.operation_digest {
            leases.entries.remove(&id);
            return Err(invalid_cursor());
        }
        let running = Entry::Running(page.generation.clone());
        let Entry::Idle { page, .. } = std::mem::replace(entry, running) else {
            unreachable!("the lease was idle under the map lock");
        };
        Ok((
            Seat {
                owner: Arc::clone(self),
                id,
            },
            page,
        ))
    }

    fn park(self: &Arc<Self>, seat: &Seat, page: Box<Page>) -> Result<EventCursor, OpError> {
        let mut leases = self.leases.lock();
        let Some(entry @ Entry::Running(_)) = leases.entries.get_mut(&seat.id) else {
            return Err(invalid_cursor());
        };
        let cursor = EventCursor::issue(self.secret, seat.id, page.sequence);
        *entry = Entry::Idle {
            until: Instant::now() + self.idle_lease,
            page,
        };
        if !leases.expiry_running {
            leases.expiry_running = true;
            let owner = Arc::downgrade(self);
            glommio::spawn_local(Self::expire(owner)).detach();
        }
        Ok(cursor)
    }

    async fn expire(owner: Weak<Self>) {
        loop {
            let Some(pages) = owner.upgrade() else {
                return;
            };
            let next = brain_blocking::spawn(move || {
                let mut leases = pages.leases.lock();
                let next = leases.prune(Instant::now());
                leases.expiry_running = next.is_some();
                next
            })
            .await;
            let Some(next) = next else {
                return;
            };
            glommio::timer::sleep(next.saturating_duration_since(Instant::now())).await;
        }
    }

    pub fn withdraw(&self, published: &PublishedRead) {
        self.invalidate(|generation| generation.is_records(published.records()));
    }

    pub fn close(&self) {
        self.invalidate(|_| true);
    }

    fn invalidate(&self, matches: impl Fn(&PageGeneration) -> bool) {
        self.leases.lock().entries.retain(|_, entry| match entry {
            Entry::Idle { page, .. } => !matches(&page.generation),
            Entry::Running(generation) if matches(generation) => {
                *entry = Entry::Withdrawn;
                true
            }
            _ => true,
        });
    }
}

impl<J: LaneWork> SpaceRegistry<J> {
    pub async fn begin_event_page(
        self: &Arc<Self>,
        binding: EventCursorBinding,
        open_until: Instant,
        deadline: &QueryDeadline,
    ) -> Result<EventPageLease, OpError> {
        deadline.check().map_err(OpError::RecallInterrupted)?;
        let pages = Arc::clone(&self.event_pages);
        let span = tracing::Span::current();
        let (seat, binding) = brain_blocking::spawn(move || {
            span.in_scope(|| {
                binding.require_current()?;
                Ok::<_, OpError>((pages.reserve()?, binding))
            })
        })
        .await?;
        let (published, read) = self
            .acquire_read(
                binding.key,
                JobClass::Background,
                open_until,
                Some(deadline),
            )
            .await?;
        let generation = PageGeneration::new(&published);
        let custody = {
            let _publication = self.publication.lock();
            let custody = self.event_custody(binding.key, &generation)?;
            self.event_pages
                .leases
                .lock()
                .entries
                .insert(seat.id, Entry::Running(generation.clone()));
            custody
        };
        drop(published);
        let span = tracing::Span::current();
        let lease = brain_blocking::spawn(move || {
            span.in_scope(|| {
                seat.require_running()?;
                let overlay = binding.overlay(generation.identity)?;
                let snapshot = read
                    .records()
                    .pin_snapshot()
                    .map_err(OpError::RecallRecords)?;
                let read_at = super::super::now_unix_nanos()?;
                let (pin, domain) = {
                    let phase = snapshot.phase();
                    let admission = ReadAdmission::new(read.keys(), &|_, _| true, &|_| true)
                        .excluding(Some(&overlay));
                    let scoped = ScopedRead::open(
                        phase.transaction(),
                        phase.scope(),
                        None,
                        Some(read_at),
                        admission,
                    )
                    .map_err(|error| OpError::RecallRecords(error.into()))?;
                    let domain =
                        ReadDomain::scoped(QueryScope::from_authorized(phase.identity()), &scoped);
                    (scoped.retain_pin(), domain)
                };
                let page_binding = binding
                    .page_binding(domain, seat.id)
                    .with_expiry(Instant::now() + seat.owner.idle_lease);
                Ok::<_, OpError>(EventPageLease {
                    page: Box::new(Page {
                        snapshot,
                        pin,
                        read_at,
                        page_binding,
                        read,
                        generation,
                        binding,
                        overlay,
                        sequence: 0,
                        last: None,
                    }),
                    custody,
                    seat,
                })
            })
        })
        .await?;
        deadline.check().map_err(OpError::RecallInterrupted)?;
        Ok(lease)
    }

    pub async fn resume_event_page(
        &self,
        cursor: &[u8],
        binding: EventCursorBinding,
        deadline: &QueryDeadline,
    ) -> Result<EventPageLease, OpError> {
        let position = EventCursor::open(self.event_pages.secret, cursor)?;
        deadline.check().map_err(OpError::RecallInterrupted)?;
        let pages = Arc::clone(&self.event_pages);
        let span = tracing::Span::current();
        let (seat, page) = brain_blocking::spawn(move || {
            span.in_scope(|| {
                let (seat, page) = pages.claim(position, &binding)?;
                page.binding.require_current()?;
                Ok::<_, OpError>((seat, page))
            })
        })
        .await?;
        let custody = self.event_custody(page.binding.key, &page.generation)?;
        let lease = EventPageLease {
            page,
            custody,
            seat,
        };
        deadline.check().map_err(OpError::RecallInterrupted)?;
        Ok(lease)
    }

    /// Retain the view only when a complete page has established a next position.
    pub fn release_event_page(
        &self,
        page: ExecutedEventPage,
        last: Option<EventDistinctKey>,
    ) -> Result<Option<EventCursor>, OpError> {
        let ExecutedEventPage(mut lease) = page;
        let _publication = self.publication.lock();
        if !Arc::ptr_eq(&lease.seat.owner, &self.event_pages) {
            return Err(invalid_cursor());
        }
        self.event_custody(lease.page.binding.key, &lease.page.generation)?;
        let Some(last) = last else {
            return Ok(None);
        };
        if lease.page.last.as_ref().is_some_and(|after| &last <= after) {
            return Err(invalid_cursor());
        }
        lease.page.sequence = lease
            .page
            .sequence
            .checked_add(1)
            .ok_or_else(invalid_cursor)?;
        lease.page.last = Some(last);
        let EventPageLease { page, seat, .. } = lease;
        self.event_pages.park(&seat, page).map(Some)
    }

    fn event_custody(
        &self,
        key: SlotKey,
        generation: &PageGeneration,
    ) -> Result<NamespaceCustody, OpError> {
        if self.closing.load(Ordering::SeqCst) {
            return Err(invalid_cursor());
        }
        self.source.stores().check_admission(key.namespace())?;
        self.slots
            .lock()
            .get(&key)
            .and_then(|slot| {
                slot.with_ready(|ready| {
                    generation
                        .is_records(ready.records())
                        .then(|| ready.custody().clone())
                })
                .flatten()
            })
            .ok_or_else(invalid_cursor)
    }
}
