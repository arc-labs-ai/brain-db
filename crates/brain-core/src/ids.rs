//! Identifier types for every record Brain stores.
//!
//! Three flavors:
//!
//! - **`MemoryId`** — a packed `u128` naming the tenant that owns a memory,
//!   the arena slot that holds it, and that slot's generation. Stale references
//!   to reclaimed slots are detected by the generation; the id does not name
//!   where the memory is stored.
//! - **UUIDv7** (16 bytes) for first-class records that need globally
//!   unique IDs with time-ordering: `SpaceId`, `RequestId`, `TxnId`,
//!   `EntityId`, `StatementId`, `RelationId`, `AuditId`, `MergeId`,
//!   `EvidenceOverflowId`.
//! - **u32 interned** for registry entries that are user-declared and
//!   table-local: `EntityTypeId`, `RelationTypeId`, `PredicateId`,
//!   `ExtractorId`. Small integers because typical deployments have
//!   tens-to-hundreds of each, not millions — and small keys keep
//!   secondary indexes compact.
//!
//! Other tiny aliases live here too: `ShardId` (`u16`), `SessionId`
//! (`u64`), `SlotIndex` (`u64`), `SlotVersion` (`u32`).

use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// Runtime shard identifier. 16 bits → up to 65,536 shards per cluster,
/// numbered from 0.
pub type ShardId = u16;

/// Slot index within a shard's arena. Storage type is `u64`; the value
/// space is bounded to 48 bits because that's how many bits `MemoryId`
/// can carry.
pub type SlotIndex = u64;

/// Slot version, bumped on reclamation.
pub type SlotVersion = u32;

/// Maximum representable slot index: `(1 << 48) - 1`.
pub const MAX_SLOT_INDEX: u64 = (1u64 << 48) - 1;

/// Externally-supplied space identifier.
///
/// Brain treats this as opaque bytes. Most clients use UUIDv7.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct SpaceId(pub Uuid);

impl SpaceId {
    /// All-zero "anonymous / unauthenticated" space. Stable across
    /// calls — unlike [`Self::new`] which mints a fresh v7 UUID
    /// every time. Use this for:
    /// - Test fixtures that don't authenticate a connection
    /// - Server-side workers (consolidation, decay) acting without
    ///   a per-request caller
    /// - The dispatch shortcut that compares "is this an anonymous
    ///   request?" (so it knows whether to skip the per-request ctx
    ///   clone)
    pub const NIL: Self = Self(Uuid::nil());

    #[must_use]
    pub fn new() -> Self {
        Self(Uuid::now_v7())
    }

    /// Deterministically derive the 16-byte storage `SpaceId` from a
    /// wire-supplied structured space string, scoped to a namespace.
    ///
    /// `SpaceId = UUIDv5(UUIDv5(BRAIN_ROOT_NAMESPACE_UUID, namespace), space_string)`.
    ///
    /// The seed folds the namespace, so the same space string under two
    /// different namespaces resolves to disjoint ids — isolation holds at
    /// the id level, not only at the row-scope prefix. The derivation is
    /// **frozen**: changing [`BRAIN_ROOT_NAMESPACE_UUID`] or the folding
    /// scheme re-keys every existing space, so it is pinned by a golden
    /// test.
    #[must_use]
    pub fn derive_from_string(namespace: &str, space_string: &str) -> Self {
        let ns_uuid = Uuid::new_v5(&BRAIN_ROOT_NAMESPACE_UUID, namespace.as_bytes());
        Self(Uuid::new_v5(&ns_uuid, space_string.as_bytes()))
    }
}

/// Root namespace UUID for the `space_id` derivation. Any random,
/// fixed UUID works — it only needs to be stable forever, because it
/// seeds [`SpaceId::derive_from_string`] and changing it re-keys every
/// space in every deployment. Pinned by a golden test; do not edit.
pub const BRAIN_ROOT_NAMESPACE_UUID: Uuid = Uuid::from_bytes([
    0x6b, 0x72, 0x61, 0x69, 0x6e, 0x2d, 0x73, 0x70, 0x61, 0x63, 0x65, 0x2d, 0x72, 0x6f, 0x6f, 0x74,
]);

/// `Default::default()` returns [`SpaceId::NIL`] — the stable
/// anonymous sentinel, NOT a fresh UUID. Code that wanted a fresh
/// space id should call [`Self::new`] explicitly.
impl Default for SpaceId {
    fn default() -> Self {
        Self::NIL
    }
}

/// Client-supplied session (conversation) identifier. Space-scoped
/// — two spaces can both have `SessionId(1)` and they are unrelated.
/// `SessionId(0)` is [`SessionId::NONE`]: the row belongs to no session.
#[derive(
    Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize,
)]
pub struct SessionId(pub u64);

impl SessionId {
    /// No session. A memory written without a session carries it; it is
    /// never a registry row, never listed or counted as a session, and a
    /// session filter naming it selects the sessionless rows.
    pub const NONE: Self = Self(0);

    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Client-supplied UUIDv7 used for write-side idempotency.
///
/// Idempotency entries are retained for a 24-hour TTL.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct RequestId(pub Uuid);

impl RequestId {
    #[must_use]
    pub fn new() -> Self {
        Self(Uuid::now_v7())
    }
}

impl Default for RequestId {
    fn default() -> Self {
        Self::new()
    }
}

/// Transaction identifier. 16 bytes; UUIDv7 recommended.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct TxnId(pub Uuid);

impl TxnId {
    #[must_use]
    pub fn new() -> Self {
        Self(Uuid::now_v7())
    }
}

impl Default for TxnId {
    fn default() -> Self {
        Self::new()
    }
}

/// Tenant-owned, version-stamped reference to a stored memory.
///
/// On-the-wire layout (big-endian):
/// - bytes `0..4`   — `namespace` (`u32`)
/// - bytes `4..10`  — `slot`      (`u48`)
/// - bytes `10..14` — `version`   (`u32`)
/// - bytes `14..16` — reserved    (must be zero in v1)
///
/// Internal storage is `u128` in big-endian-equivalent bit ordering so
/// `to_be_bytes` / `from_be_bytes` round-trip the spec's wire layout
/// directly.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct MemoryId(u128);

impl MemoryId {
    /// The reserved "null" `MemoryId`. Used as a
    /// sentinel for "no memory"; never returned by an operation.
    pub const NULL: Self = Self(0);

    /// Pack a `(namespace, slot, version)` triple into a `MemoryId`.
    ///
    /// `slot` is masked to 48 bits; supplying a
    /// larger value silently truncates. Callers should ensure
    /// `slot <= MAX_SLOT_INDEX`.
    #[must_use]
    pub const fn pack(namespace: u32, slot: SlotIndex, version: SlotVersion) -> Self {
        let slot_48 = slot & MAX_SLOT_INDEX;
        // Layout (high → low):
        //   namespace: bits  96..128
        //   slot     : bits  48..96
        //   version  : bits  16..48
        //   reserved : bits   0..16   (zero)
        let raw =
            ((namespace as u128) << 96) | ((slot_48 as u128) << 48) | ((version as u128) << 16);
        Self(raw)
    }

    #[must_use]
    pub const fn namespace(self) -> NamespaceId {
        NamespaceId((self.0 >> 96) as u32)
    }

    #[must_use]
    pub const fn slot(self) -> SlotIndex {
        ((self.0 >> 48) as u64) & MAX_SLOT_INDEX
    }

    #[must_use]
    pub const fn version(self) -> SlotVersion {
        (self.0 >> 16) as SlotVersion
    }

    /// The 16-bit reserved field. Must be zero in v1; future versions
    /// may use it.
    #[must_use]
    pub const fn reserved(self) -> u16 {
        self.0 as u16
    }

    #[must_use]
    pub const fn raw(self) -> u128 {
        self.0
    }

    #[must_use]
    pub const fn from_raw(raw: u128) -> Self {
        Self(raw)
    }

    /// On-the-wire bytes, big-endian.
    #[must_use]
    pub const fn to_be_bytes(self) -> [u8; 16] {
        self.0.to_be_bytes()
    }

    /// Inverse of [`Self::to_be_bytes`].
    #[must_use]
    pub const fn from_be_bytes(bytes: [u8; 16]) -> Self {
        Self(u128::from_be_bytes(bytes))
    }

    /// Whether this is the null sentinel (`Self::NULL`).
    /// No operation ever returns a null `MemoryId`.
    #[must_use]
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }
}

// ---------------------------------------------------------------------------
// Primitive-representation conversions.
//
// These are placed here (rather than in `brain-protocol`'s `convert` module)
// so the orphan rules cooperate: `MemoryId` / `SessionId` / `SpaceId` / etc.
// are local to brain-core, and the "wire-domain" aliases in brain-protocol
// (`WireMemoryId = u128`, `WireUuid = [u8; 16]`, `WireSessionId = u64`)
// are just type aliases for primitives — so impls written here against the
// primitives apply transparently in brain-protocol.
// ---------------------------------------------------------------------------

impl From<MemoryId> for u128 {
    #[inline]
    fn from(id: MemoryId) -> Self {
        id.raw()
    }
}

impl From<u128> for MemoryId {
    #[inline]
    fn from(raw: u128) -> Self {
        MemoryId::from_raw(raw)
    }
}

impl From<SessionId> for u64 {
    #[inline]
    fn from(c: SessionId) -> Self {
        c.0
    }
}

impl From<u64> for SessionId {
    #[inline]
    fn from(raw: u64) -> Self {
        SessionId(raw)
    }
}

impl From<SpaceId> for [u8; 16] {
    #[inline]
    fn from(id: SpaceId) -> Self {
        *id.0.as_bytes()
    }
}

impl From<[u8; 16]> for SpaceId {
    #[inline]
    fn from(bytes: [u8; 16]) -> Self {
        SpaceId(Uuid::from_bytes(bytes))
    }
}

impl From<RequestId> for [u8; 16] {
    #[inline]
    fn from(id: RequestId) -> Self {
        *id.0.as_bytes()
    }
}

impl From<[u8; 16]> for RequestId {
    #[inline]
    fn from(bytes: [u8; 16]) -> Self {
        RequestId(Uuid::from_bytes(bytes))
    }
}

impl From<TxnId> for [u8; 16] {
    #[inline]
    fn from(id: TxnId) -> Self {
        *id.0.as_bytes()
    }
}

impl From<[u8; 16]> for TxnId {
    #[inline]
    fn from(bytes: [u8; 16]) -> Self {
        TxnId(Uuid::from_bytes(bytes))
    }
}

// ---------------------------------------------------------------------------
// Graph identifiers — UUIDv7-backed.
// ---------------------------------------------------------------------------

macro_rules! uuid_id {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(
            Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize,
        )]
        pub struct $name(pub Uuid);

        impl $name {
            #[must_use]
            pub fn new() -> Self {
                Self(Uuid::now_v7())
            }

            #[must_use]
            pub const fn from_uuid(u: Uuid) -> Self {
                Self(u)
            }

            #[must_use]
            pub const fn to_bytes(self) -> [u8; 16] {
                *self.0.as_bytes()
            }

            #[must_use]
            pub const fn from_bytes(b: [u8; 16]) -> Self {
                Self(Uuid::from_bytes(b))
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl From<$name> for [u8; 16] {
            #[inline]
            fn from(id: $name) -> Self {
                id.to_bytes()
            }
        }

        impl From<[u8; 16]> for $name {
            #[inline]
            fn from(b: [u8; 16]) -> Self {
                Self::from_bytes(b)
            }
        }
    };
}

uuid_id! {
    /// Canonical entity identifier. UUIDv7; immutable across
    /// renames and attribute updates.
    EntityId
}

uuid_id! {
    /// Statement identifier. UUIDv7. A new `StatementId` is
    /// minted on every supersession; the chain is traversed via
    /// `chain_root` in `statement_chain`.
    StatementId
}

uuid_id! {
    /// Relation identifier. UUIDv7. A new `RelationId` is
    /// minted on every supersession.
    RelationId
}

uuid_id! {
    /// Audit record identifier. UUIDv7 because audits are
    /// append-only and time-ordered traversal is the dominant query
    /// shape.
    AuditId
}

uuid_id! {
    /// Entity-merge record identifier — one row per merge in the merge log.
    MergeId
}

uuid_id! {
    /// Evidence overflow row identifier. Points to a
    /// `Vec<MemoryId>` blob when a statement's inline evidence list
    /// outgrows the inline cap (8 by default).
    EvidenceOverflowId
}

// ---------------------------------------------------------------------------
// Graph identifiers — u32-interned.
// ---------------------------------------------------------------------------

macro_rules! u32_id {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(
            Clone,
            Copy,
            Debug,
            Default,
            Eq,
            Hash,
            Ord,
            PartialEq,
            PartialOrd,
            Serialize,
            Deserialize,
        )]
        pub struct $name(pub u32);

        impl $name {
            #[must_use]
            pub const fn raw(self) -> u32 {
                self.0
            }
        }

        impl From<$name> for u32 {
            #[inline]
            fn from(id: $name) -> Self {
                id.0
            }
        }

        impl From<u32> for $name {
            #[inline]
            fn from(raw: u32) -> Self {
                Self(raw)
            }
        }
    };
}

u32_id! {
    /// Interned entity-type identifier. Stable within a
    /// deployment; assigned at schema upload.
    EntityTypeId
}

u32_id! {
    /// Interned relation-type identifier.
    RelationTypeId
}

u32_id! {
    /// Interned predicate identifier. A predicate is a
    /// namespaced string (e.g. `acme:managed_by`); the namespace+name
    /// pair is the primary key in the `predicates` table.
    PredicateId
}

u32_id! {
    /// Extractor identifier. Assigned at schema upload.
    ExtractorId
}

u32_id! {
    /// Interned namespace (tenant) identifier — the company-level data
    /// boundary. Every memory, entity, statement, and relation is owned
    /// by exactly one namespace; combined with the owning `SpaceId` it
    /// forms the `(namespace, space)` scope key under which all data is
    /// isolated. Distinct from the *schema* namespace prefix on a type
    /// name (`acme:Person`): a row owned by namespace `acme` may still
    /// reference a shared `brain:`-namespace type. The reserved system
    /// namespace `brain` is [`NamespaceId::SYSTEM`].
    NamespaceId
}

impl NamespaceId {
    /// The always-present `brain` system namespace. Reserved at id `0`;
    /// user namespaces are interned starting at `1`.
    pub const SYSTEM: NamespaceId = NamespaceId(0);

    /// Whether this is the reserved system namespace.
    #[must_use]
    pub const fn is_system(self) -> bool {
        self.0 == Self::SYSTEM.0
    }
}

/// A subject — the end user, agent or service account a row belongs to.
///
/// Namespace-scoped, and the id comes from the application: the engine never
/// mints one. Subject is a column rather than part of a row id, because an
/// application may reassign a row's subject while an id must never change —
/// which is why a reassignment re-keys the row rather than only rewriting it.
///
/// This is the identity a data key is derived for, the identity a mention is
/// payload under, and the identity an erasure destroys. A row that carries no
/// subject carries no erasable content.
///
/// A first-party credential IS its own subject and its id is the credential's
/// user identity. A delegated write names an end user as a string, and
/// [`SubjectId::derive_from_string`] turns that string into the id this type
/// holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SubjectId([u8; 16]);

impl SubjectId {
    /// The knowledge-base subject: content with no contributing end user.
    ///
    /// A knowledge-base row is curated, is readable by every key in the
    /// namespace, and no erasure reaches it — so it is deliberately outside the
    /// per-subject key tree rather than a subject with an empty id.
    pub const KNOWLEDGE_BASE: Self = Self([0u8; 16]);

    #[must_use]
    pub const fn from_bytes(b: [u8; 16]) -> Self {
        Self(b)
    }

    #[must_use]
    pub const fn to_bytes(self) -> [u8; 16] {
        self.0
    }

    /// Whether this names the knowledge base rather than an end user.
    #[must_use]
    pub fn is_knowledge_base(self) -> bool {
        self == Self::KNOWLEDGE_BASE
    }

    /// The longest subject string a caller may name, in bytes.
    ///
    /// The id derived from it is fixed-width, so length past an identifier's
    /// buys nothing. A longer value is refused, never truncated: a truncated
    /// subject names a different end user, and the rows sealed under it would
    /// be unreachable under the name the caller used and unerasable by it.
    pub const MAX_NAME_BYTES: usize = 256;

    /// What a subject string must be before an id is derived from it.
    ///
    /// Printable ASCII, non-empty, and within [`Self::MAX_NAME_BYTES`]. The
    /// value is matched byte for byte and is never trimmed, truncated or
    /// case-folded, so anything that does not already satisfy this is refused
    /// rather than reshaped — a subject that does not survive unchanged is a
    /// different subject, with a different data key and a different erasure.
    ///
    /// # Errors
    /// [`SubjectNameError`] naming which of the three rules the string broke.
    pub fn validate_name(name: &str) -> Result<(), SubjectNameError> {
        if name.is_empty() {
            return Err(SubjectNameError::Empty);
        }
        if name.len() > Self::MAX_NAME_BYTES {
            return Err(SubjectNameError::TooLong {
                len: name.len(),
                max: Self::MAX_NAME_BYTES,
            });
        }
        if let Some(offset) = name.bytes().position(|b| !b.is_ascii_graphic()) {
            return Err(SubjectNameError::NotPrintableAscii { offset });
        }
        Ok(())
    }

    /// Derive the subject id an application's subject string names, inside one
    /// `(namespace, space)`.
    ///
    /// `SubjectId = UUIDv5(UUIDv5(UUIDv5(BRAIN_ROOT_SUBJECT_UUID, namespace), space_id), name)`.
    ///
    /// The scope is folded into the seed, so one tenant's subject string can
    /// never produce another tenant's subject id and the same string in two
    /// spaces names two subjects with two data keys. The space is the resolved
    /// 16-byte id rather than the selector string, because a delegated op may
    /// select the credential's key-bound space, which has no string.
    ///
    /// Derived rather than minted so the id is reproducible from the string the
    /// caller keeps sending; the **data key** beneath it is stored random, which
    /// is what makes it destroyable.
    ///
    /// The derivation never yields [`Self::KNOWLEDGE_BASE`]: a UUIDv5 pins the
    /// version nibble and the variant bits, so bytes 6 and 8 are non-zero for
    /// every input. No application string can therefore file rows under the
    /// subject no erasure reaches.
    ///
    /// The derivation is **frozen**: changing it re-keys every subject in every
    /// deployment and orphans their data keys. Pinned by a golden test.
    ///
    /// # Errors
    /// [`SubjectNameError`] when `name` is not a subject string
    /// ([`Self::validate_name`]).
    pub fn derive_from_string(
        namespace: &str,
        space: SpaceId,
        name: &str,
    ) -> Result<Self, SubjectNameError> {
        Self::validate_name(name)?;
        let ns_uuid = Uuid::new_v5(&BRAIN_ROOT_SUBJECT_UUID, namespace.as_bytes());
        let scope_uuid = Uuid::new_v5(&ns_uuid, space.0.as_bytes());
        Ok(Self(*Uuid::new_v5(&scope_uuid, name.as_bytes()).as_bytes()))
    }
}

/// Why a subject string names no subject.
///
/// Each variant is a refusal and never a correction: the engine does not
/// reshape a subject to fit, because the reshaped value names a different end
/// user than the caller meant and seals rows that caller can never erase.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SubjectNameError {
    /// The empty string names no end user. A request that means "no subject"
    /// omits the field; it does not send it empty.
    #[error("a subject must name an end user; the empty string names none")]
    Empty,
    /// Longer than [`SubjectId::MAX_NAME_BYTES`].
    #[error(
        "a subject is at most {max} bytes and this one is {len}: refused rather than truncated, \
         because a truncated subject names a different end user"
    )]
    TooLong { len: usize, max: usize },
    /// Carries a byte outside `0x21..=0x7E`.
    #[error(
        "a subject must be printable ASCII (0x21..=0x7E), with no spaces and no control \
         characters; the byte at offset {offset} is not. Encode anything else — a subject is \
         matched byte for byte, so it is not reshaped to fit"
    )]
    NotPrintableAscii { offset: usize },
}

/// Root namespace UUID for the `subject_id` derivation. Any random, fixed
/// UUID works — it only needs to be stable forever, because it seeds
/// [`SubjectId::derive_from_string`] and changing it re-keys every subject in
/// every deployment. Distinct from [`BRAIN_ROOT_NAMESPACE_UUID`] so the
/// subject tree and the space tree are domain-separated and no subject id can
/// be made to equal a space id. Pinned by a golden test; do not edit.
pub const BRAIN_ROOT_SUBJECT_UUID: Uuid = Uuid::from_bytes([
    0x62, 0x72, 0x61, 0x69, 0x6e, 0x2d, 0x73, 0x75, 0x62, 0x6a, 0x65, 0x63, 0x74, 0x2d, 0x72, 0x74,
]);

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// A fixed namespace and space name derive a fixed 16-byte identity.
    #[test]
    fn derive_space_id_is_frozen_golden() {
        // The root constant is itself pinned — it seeds every derivation.
        assert_eq!(
            *BRAIN_ROOT_NAMESPACE_UUID.as_bytes(),
            [
                0x6b, 0x72, 0x61, 0x69, 0x6e, 0x2d, 0x73, 0x70, 0x61, 0x63, 0x65, 0x2d, 0x72, 0x6f,
                0x6f, 0x74,
            ],
        );
        let got = SpaceId::derive_from_string("acme", "support-bot:user123");
        assert_eq!(
            *got.0.as_bytes(),
            [
                0x11, 0x90, 0x61, 0xcc, 0xb6, 0xdb, 0x5c, 0xde, 0x8e, 0xdd, 0x0c, 0xef, 0xa3, 0x34,
                0x52, 0xeb,
            ],
            "space_id derivation drifted: {got:?}",
        );
    }

    /// Two namespaces with an identical space string MUST resolve to
    /// disjoint ids — the seed folds the namespace, so isolation holds at
    /// the id level and not only at the row-scope prefix.
    #[test]
    fn same_space_string_diverges_across_namespaces() {
        let a = SpaceId::derive_from_string("nsA", "u1");
        let b = SpaceId::derive_from_string("nsB", "u1");
        assert_ne!(
            a, b,
            "equal space strings must not collide across namespaces"
        );
        // Determinism: the same inputs always reproduce the same id.
        assert_eq!(a, SpaceId::derive_from_string("nsA", "u1"));
        // A real non-empty string never collides with the NIL sentinel.
        assert_ne!(a, SpaceId::NIL);
    }

    /// GOLDEN: the `subject_id` derivation is frozen. A fixed
    /// `(namespace, space, name)` maps to a fixed 16 bytes forever —
    /// changing it re-keys every subject in every deployment and orphans
    /// the data key each one's rows are sealed under, which is an erasure
    /// nobody asked for. If it fails, the derivation changed; do not "fix"
    /// it by editing the expected bytes.
    #[test]
    fn derive_subject_id_is_frozen_golden() {
        assert_eq!(
            *BRAIN_ROOT_SUBJECT_UUID.as_bytes(),
            [
                0x62, 0x72, 0x61, 0x69, 0x6e, 0x2d, 0x73, 0x75, 0x62, 0x6a, 0x65, 0x63, 0x74, 0x2d,
                0x72, 0x74,
            ],
        );
        let space = SpaceId::derive_from_string("acme", "support-bot:user123");
        let got = SubjectId::derive_from_string("acme", space, "user-42").unwrap();
        assert_eq!(
            got.to_bytes(),
            [
                0x31, 0x31, 0x9c, 0x87, 0xe0, 0x5e, 0x5e, 0xd5, 0x93, 0x5a, 0x9b, 0x14, 0xcc, 0xb2,
                0x44, 0x05,
            ],
            "subject_id derivation drifted: {got:?}",
        );
    }

    /// One subject string names one subject inside one scope, and nothing
    /// outside it. Two spaces, or two namespaces, hold two subjects with two
    /// data keys — so erasing one end user never touches the other tenant's.
    #[test]
    fn a_subject_string_is_scoped_to_its_namespace_and_space() {
        let here = SpaceId::derive_from_string("acme", "prod");
        let there = SpaceId::derive_from_string("acme", "staging");
        let d = |ns, sp| SubjectId::derive_from_string(ns, sp, "u1").unwrap();

        assert_eq!(d("acme", here), d("acme", here), "the id is reproducible");
        assert_ne!(
            d("acme", here),
            d("acme", there),
            "one string in two spaces must name two subjects"
        );
        assert_ne!(
            d("acme", here),
            d("globex", here),
            "one string in two namespaces must name two subjects"
        );
    }

    /// The subject tree and the space tree are domain-separated: no subject
    /// string can be made to produce a space's id, nor the reverse.
    #[test]
    fn a_subject_id_never_equals_a_space_id() {
        let space = SpaceId::derive_from_string("acme", "prod");
        let subject = SubjectId::derive_from_string("acme", space, "prod").unwrap();
        assert_ne!(subject.to_bytes(), *space.0.as_bytes());
        assert_ne!(
            subject.to_bytes(),
            *SpaceId::derive_from_string("acme", "u1").0.as_bytes()
        );
    }

    /// A subject is refused, never reshaped: the reshaped value names a
    /// different end user, whose rows the caller could not then reach or
    /// erase.
    #[test]
    fn a_string_that_is_not_a_subject_is_refused_rather_than_coerced() {
        let space = SpaceId::derive_from_string("acme", "prod");
        assert_eq!(
            SubjectId::derive_from_string("acme", space, ""),
            Err(SubjectNameError::Empty),
        );
        assert_eq!(
            SubjectId::derive_from_string("acme", space, "user 42"),
            Err(SubjectNameError::NotPrintableAscii { offset: 4 }),
            "a space is not printable ASCII"
        );
        assert_eq!(
            SubjectId::derive_from_string("acme", space, "user\n42"),
            Err(SubjectNameError::NotPrintableAscii { offset: 4 }),
        );
        let long = "u".repeat(SubjectId::MAX_NAME_BYTES + 1);
        assert_eq!(
            SubjectId::derive_from_string("acme", space, &long),
            Err(SubjectNameError::TooLong {
                len: SubjectId::MAX_NAME_BYTES + 1,
                max: SubjectId::MAX_NAME_BYTES,
            }),
        );
        assert!(
            SubjectId::derive_from_string("acme", space, &"u".repeat(SubjectId::MAX_NAME_BYTES))
                .is_ok(),
            "the bound itself is admitted"
        );
    }

    proptest! {
        /// No application string derives the knowledge-base subject. That id
        /// means "no contributing end user" and no erasure reaches it, so a
        /// derivation that could produce it would let a tenant file rows
        /// permanently beyond erasure by choosing a subject string.
        ///
        /// It is impossible rather than refused: a UUIDv5 pins the version
        /// nibble of byte 6 and the variant bits of byte 8, so neither byte is
        /// ever zero.
        #[test]
        fn no_subject_string_derives_the_knowledge_base_subject(
            ns in "[a-z]{1,8}",
            space in "[a-z0-9:-]{1,24}",
            name in "[!-~]{1,64}",
        ) {
            let id = SubjectId::derive_from_string(
                &ns,
                SpaceId::derive_from_string(&ns, &space),
                &name,
            )
            .unwrap();
            prop_assert!(!id.is_knowledge_base());
            let b = id.to_bytes();
            prop_assert_eq!(b[6] & 0xF0, 0x50, "the UUIDv5 version nibble is pinned");
            prop_assert_eq!(b[8] & 0xC0, 0x80, "the UUID variant bits are pinned");
        }
    }

    #[test]
    fn pack_unpack_roundtrip() {
        let id = MemoryId::pack(7, 0x1234_5678, 42);
        assert_eq!(id.namespace(), NamespaceId::from(7));
        assert_eq!(id.slot(), 0x1234_5678);
        assert_eq!(id.version(), 42);
        assert_eq!(id.reserved(), 0);
    }

    #[test]
    fn namespace_and_version_use_full_widths() {
        // NamespaceId is u32; SlotVersion is u32. Pack at the limits and
        // verify nothing wraps or collides with adjacent fields.
        let id = MemoryId::pack(u32::MAX, 0, u32::MAX);
        assert_eq!(id.namespace(), NamespaceId::from(u32::MAX));
        assert_eq!(id.slot(), 0);
        assert_eq!(id.version(), u32::MAX);
        assert_eq!(id.reserved(), 0);
    }

    #[test]
    fn slot_truncates_to_48_bits() {
        // Anything past 2^48 - 1 is masked.
        let id = MemoryId::pack(0, u64::MAX, 0);
        assert_eq!(id.slot(), MAX_SLOT_INDEX);
    }

    #[test]
    fn distinct_components_produce_distinct_ids() {
        let a = MemoryId::pack(0, 1, 0);
        let b = MemoryId::pack(0, 2, 0);
        let c = MemoryId::pack(1, 1, 0);
        let d = MemoryId::pack(0, 1, 1);
        assert_ne!(a, b);
        assert_ne!(a, c);
        assert_ne!(a, d);
    }

    #[test]
    fn null_is_zero() {
        assert!(MemoryId::NULL.is_null());
        assert_eq!(MemoryId::NULL.raw(), 0);
    }

    /// Clients hold a `MemoryId` as opaque bytes, so the layout is fixed:
    /// bytes 0..4 = namespace, bytes 4..10 = slot (BE u48),
    /// bytes 10..14 = version, bytes 14..16 = zero.
    #[test]
    fn byte_layout_is_fixed() {
        // namespace = 0x0102_0304, slot = 0x0506_0708_090A, version = 0x0B0C_0D0E
        let id = MemoryId::pack(0x0102_0304, 0x0506_0708_090A, 0x0B0C_0D0E);
        let bytes = id.to_be_bytes();
        assert_eq!(
            bytes,
            [
                0x01, 0x02, 0x03, 0x04, // namespace
                0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, // slot (u48)
                0x0B, 0x0C, 0x0D, 0x0E, // version
                0x00, 0x00, // reserved
            ]
        );
        // Round-trip through bytes.
        assert_eq!(MemoryId::from_be_bytes(bytes), id);
    }

    #[test]
    fn session_id_default_is_zero() {
        assert_eq!(SessionId::default(), SessionId::NONE);
        assert_eq!(SessionId::NONE.raw(), 0);
    }

    proptest! {
        #[test]
        fn pack_unpack_arbitrary(
            namespace in 0u32..=u32::MAX,
            slot in 0u64..=MAX_SLOT_INDEX,
            version in 0u32..=u32::MAX,
        ) {
            let id = MemoryId::pack(namespace, slot, version);
            prop_assert_eq!(id.namespace(), NamespaceId::from(namespace));
            prop_assert_eq!(id.slot(), slot);
            prop_assert_eq!(id.version(), version);
            prop_assert_eq!(id.reserved(), 0);
        }

        #[test]
        fn byte_round_trip_arbitrary(
            namespace in 0u32..=u32::MAX,
            slot in 0u64..=MAX_SLOT_INDEX,
            version in 0u32..=u32::MAX,
        ) {
            let id = MemoryId::pack(namespace, slot, version);
            prop_assert_eq!(MemoryId::from_be_bytes(id.to_be_bytes()), id);
        }
    }

    /// A namespace id wider than 16 bits keeps every bit through packing and
    /// the wire bytes, and never spills into the slot or version fields.
    #[test]
    fn a_namespace_above_sixteen_bits_survives_pack_and_bytes() {
        let id = MemoryId::pack(65_536, 0, 0);
        assert_eq!(id.namespace(), NamespaceId::from(65_536));
        assert_eq!(id.slot(), 0);
        assert_eq!(id.version(), 0);
        assert_eq!(id.reserved(), 0);
        assert_eq!(MemoryId::from_be_bytes(id.to_be_bytes()), id);
    }

    #[test]
    fn graph_uuid_round_trip_through_bytes() {
        let id = EntityId::new();
        let bytes = id.to_bytes();
        let back = EntityId::from_bytes(bytes);
        assert_eq!(id, back);
    }

    #[test]
    fn graph_u32_round_trip() {
        let id = EntityTypeId::from(42);
        assert_eq!(id.raw(), 42);
        let back: u32 = id.into();
        assert_eq!(back, 42);
    }

    #[test]
    fn graph_default_uuid_ids_are_unique() {
        let a = StatementId::new();
        let b = StatementId::new();
        assert_ne!(a, b);
    }

    /// The knowledge base is not a subject with an empty id: it names content
    /// with no contributing end user, which no erasure reaches.
    #[test]
    fn the_knowledge_base_subject_is_recognisable() {
        assert!(SubjectId::KNOWLEDGE_BASE.is_knowledge_base());
        assert!(!SubjectId::from_bytes([1; 16]).is_knowledge_base());
    }

    /// A subject id comes from the application, so it must survive the round
    /// trip the engine stores it through byte for byte.
    #[test]
    fn a_subject_id_round_trips_its_bytes() {
        let b = [7u8; 16];
        assert_eq!(SubjectId::from_bytes(b).to_bytes(), b);
    }

    /// Ordering is total, because the keystore and the mention index both key
    /// on subject and a partial order would leave rows unreachable.
    #[test]
    fn subject_ids_are_totally_ordered() {
        let mut v = [
            SubjectId::from_bytes([3; 16]),
            SubjectId::from_bytes([1; 16]),
            SubjectId::from_bytes([2; 16]),
        ];
        v.sort_unstable();
        assert_eq!(v[0], SubjectId::from_bytes([1; 16]));
        assert_eq!(v[2], SubjectId::from_bytes([3; 16]));
    }

    #[test]
    fn graph_default_u32_ids_are_zero() {
        assert_eq!(PredicateId::default().raw(), 0);
        assert_eq!(ExtractorId::default().raw(), 0);
    }
}
