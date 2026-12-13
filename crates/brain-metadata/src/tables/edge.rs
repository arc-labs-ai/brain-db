//! Unified edge storage — one forward table plus one reverse table,
//! keyed by `(NodeRef from, EdgeKindRef kind, NodeRef to, disambiguator)`.
//!
//! ## One keyspace for every edge
//!
//! Both endpoints are keyed as [`NodeRef`] and the label as
//! [`EdgeKindRef`], so every edge in Brain — substrate
//! (`Memory → Memory`), mention (`Memory → Entity`) and typed
//! (`Entity → Entity`) — lives in the same redb pair. Graph traversal
//! is one BFS; recovery, the change feed, and the FORGET cascade work
//! over one structure.
//!
//! ## Two physical tables, one logical relation
//!
//! - [`EDGES_TABLE`]         keyed by `(from, kind, to, disambiguator)`
//!   → [`EdgeData`].
//! - [`EDGES_REVERSE_TABLE`] keyed by `(to, kind, from, disambiguator)`
//!   → [`EdgeData`].
//!
//! The reverse table duplicates [`EdgeData`] rather than storing `()`
//! so an incoming-edge scan is a single contiguous range read — no
//! per-hit point lookup back into the forward table.
//!
//! ## Symmetric builtin edges
//!
//! `EdgeKind::is_symmetric()` triggers auto-mirroring: a logical
//! symmetric edge `A↔B` (asymmetric kinds excluded) writes four
//! physical rows — `(A, K, B)` + `(B, K, A)` forward, each mirrored
//! into the reverse table. Self-edges (`A == A`) skip the mirror
//! because the row is its own reverse. **Auto-mirroring only applies
//! to substrate `Builtin` kinds**; typed-relation symmetry is a
//! sidecar property handled at the `relation_ops` layer (it walks the
//! canonicalised endpoint pair), not at the edge table.
//!
//! ## `EdgeKey` layout
//!
//! ```text
//!   from        NodeRef        17 bytes
//!   kind        EdgeKindRef    1..5 bytes
//!   to          NodeRef        17 bytes
//!   disambig    [u8; 16]       16 bytes  (RelationId for Typed; zeros otherwise)
//!
//!   total:                     51..55 bytes
//! ```
//!
//! The disambiguator is required because multiple typed relations of
//! the same type between the same `(from, to)` pair would otherwise
//! collide on the key. For `Builtin` and `Mentions` it's always
//! `[0; 16]`; for `Typed(RelationTypeId)` it's the `RelationId`. This
//! keeps the prefix scan `EDGES_TABLE[(from, *, *)]` and
//! `EDGES_TABLE[(from, Typed(rt_id), *)]` cheap while preserving
//! per-relation identity for typed edges.

use brain_core::{EdgeKind, EdgeKindRef, EdgeKindRefError, MemoryId, NodeRef, NodeRefError};
use redb::{ReadOnlyTable, ReadTransaction, ReadableTable, StorageError, Table, TableDefinition};

use super::{memory::MemoryMetadata, scope::RowScope};

/// The reason a memory endpoint cannot be linked.
#[derive(Clone, Copy, Debug, thiserror::Error)]
pub enum EndpointRefusal {
    #[error("edge endpoint does not exist")]
    NotFound,
    #[error("edge endpoint belongs to another tenant")]
    Foreign,
    #[error("edge endpoint is forgotten")]
    Forgotten,
}

/// A memory endpoint must be owned by the caller and live.
pub fn require_live_owned_endpoint(
    memories: &impl ReadableTable<[u8; 16], MemoryMetadata>,
    caller: RowScope,
    id: MemoryId,
) -> Result<Result<(), EndpointRefusal>, StorageError> {
    Ok(
        match memories.get(id.to_be_bytes())?.map(|guard| guard.value()) {
            None => Err(EndpointRefusal::NotFound),
            Some(row) if !caller.owns(row.namespace_id, row.space_id_bytes) => {
                Err(EndpointRefusal::Foreign)
            }
            Some(row) if row.is_tombstoned() => Err(EndpointRefusal::Forgotten),
            Some(_) => Ok(()),
        },
    )
}

// ---------------------------------------------------------------------------
// Tables.
// ---------------------------------------------------------------------------

pub const EDGES_TABLE: TableDefinition<'static, &[u8], EdgeData> = TableDefinition::new("edges");

pub const EDGES_REVERSE_TABLE: TableDefinition<'static, &[u8], EdgeData> =
    TableDefinition::new("edges_reverse");

// ---------------------------------------------------------------------------
// origin / derived_by byte mappings.
// ---------------------------------------------------------------------------

/// `EdgeData::origin` byte values. Mirrors `brain_core::EdgeOrigin`.
pub mod origin {
    pub const EXPLICIT: u8 = 0;
    pub const AUTO_DERIVED: u8 = 1;
}

/// `EdgeData::derived_by` byte values.
pub mod derived_by {
    pub const CLIENT: u8 = 0;
    pub const CONSOLIDATION_WORKER: u8 = 1;
    pub const SIMILARITY_WORKER: u8 = 2;
    /// TemporalEdgeWorker — writes `FollowedBy` edges keyed on
    /// `(space_id, session_id, created_at)` adjacency.
    pub const TEMPORAL_WORKER: u8 = 3;
    /// CausalEdgeWorker — writes `Caused` edges from extractor-
    /// derived causal statements.
    pub const CAUSAL_WORKER: u8 = 4;
    /// ExtractorWorker — writes `Mentions` edges from a memory to each
    /// entity its text resolved to.
    pub const EXTRACTOR_WORKER: u8 = 5;
    // 6..=255 reserved for future workers.
}

// ---------------------------------------------------------------------------
// EdgeData (value).
// ---------------------------------------------------------------------------

/// Per-edge metadata stored in both the forward and reverse tables.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct EdgeData {
    pub weight: f32,
    pub origin: u8,
    pub derived_by: u8,
    pub created_at_unix_nanos: u64,
    pub annotation: Option<String>,
}

impl EdgeData {
    #[must_use]
    pub fn new(weight: f32, origin: u8, derived_by: u8, created_at_unix_nanos: u64) -> Self {
        Self {
            weight,
            origin,
            derived_by,
            created_at_unix_nanos,
            annotation: None,
        }
    }
}

impl redb::Value for EdgeData {
    type SelfType<'a> = EdgeData;
    type AsBytes<'a> = Vec<u8>;

    fn fixed_width() -> Option<usize> {
        None
    }

    fn from_bytes<'a>(data: &'a [u8]) -> Self::SelfType<'a>
    where
        Self: 'a,
    {
        let mut buf = rkyv::util::AlignedVec::<16>::with_capacity(data.len());
        buf.extend_from_slice(data);
        rkyv::from_bytes::<EdgeData, rkyv::rancor::Error>(&buf)
            .expect("EdgeData bytes failed rkyv validation; redb file is corrupt")
    }

    fn as_bytes<'a, 'b: 'a>(value: &'a Self::SelfType<'b>) -> Self::AsBytes<'a>
    where
        Self: 'a,
        Self: 'b,
    {
        rkyv::to_bytes::<rkyv::rancor::Error>(value)
            .expect("EdgeData is rkyv-serializable")
            .into_vec()
    }

    fn type_name() -> redb::TypeName {
        redb::TypeName::new("brain_metadata::EdgeData")
    }
}

// ---------------------------------------------------------------------------
// EdgeKey (variable-length key encoded inline).
// ---------------------------------------------------------------------------

/// Composite key for the unified edge tables. Encoded into a flat byte
/// buffer because redb's `TableDefinition` requires a sized key type;
/// callers serialise via [`EdgeKey::encode`] and parse back via
/// [`EdgeKey::decode`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct EdgeKey {
    pub from: NodeRef,
    pub kind: EdgeKindRef,
    pub to: NodeRef,
    /// Per-relation discriminator for `Typed` edges (carries the
    /// `RelationId.to_bytes()`). `[0; 16]` for `Builtin` and
    /// `Mentions` — those edge kinds are unique within `(from, kind,
    /// to)` already.
    pub disambiguator: [u8; 16],
}

const DISAMBIGUATOR_LEN: usize = 16;
const ZERO_DISAMBIGUATOR: [u8; DISAMBIGUATOR_LEN] = [0u8; DISAMBIGUATOR_LEN];

impl EdgeKey {
    /// Encoded byte length: 17 (from) + kind_len + 17 (to) + 16
    /// (disambiguator).
    #[must_use]
    pub fn encoded_len(&self) -> usize {
        NodeRef::BYTES + self.kind.encoded_len() + NodeRef::BYTES + DISAMBIGUATOR_LEN
    }

    /// Encode this key into a fresh byte buffer.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.encoded_len());
        out.extend_from_slice(&self.from.to_bytes());
        self.kind.encode_into(&mut out);
        out.extend_from_slice(&self.to.to_bytes());
        out.extend_from_slice(&self.disambiguator);
        out
    }

    /// Decode an `EdgeKey` from its byte representation. Strict —
    /// trailing bytes after the disambiguator are an error.
    pub fn decode(bytes: &[u8]) -> Result<Self, EdgeKeyError> {
        if bytes.len() < NodeRef::BYTES {
            return Err(EdgeKeyError::Short(bytes.len()));
        }
        let mut from_bytes = [0u8; NodeRef::BYTES];
        from_bytes.copy_from_slice(&bytes[..NodeRef::BYTES]);
        let from = NodeRef::from_bytes(from_bytes).map_err(EdgeKeyError::BadNodeRef)?;

        let kind_slice = &bytes[NodeRef::BYTES..];
        let (kind, kind_len) =
            EdgeKindRef::decode_from(kind_slice).map_err(EdgeKeyError::BadEdgeKind)?;

        let to_offset = NodeRef::BYTES + kind_len;
        if bytes.len() < to_offset + NodeRef::BYTES + DISAMBIGUATOR_LEN {
            return Err(EdgeKeyError::Short(bytes.len()));
        }
        let mut to_bytes = [0u8; NodeRef::BYTES];
        to_bytes.copy_from_slice(&bytes[to_offset..to_offset + NodeRef::BYTES]);
        let to = NodeRef::from_bytes(to_bytes).map_err(EdgeKeyError::BadNodeRef)?;

        let disamb_offset = to_offset + NodeRef::BYTES;
        let mut disambiguator = [0u8; DISAMBIGUATOR_LEN];
        disambiguator.copy_from_slice(&bytes[disamb_offset..disamb_offset + DISAMBIGUATOR_LEN]);

        if bytes.len() != disamb_offset + DISAMBIGUATOR_LEN {
            return Err(EdgeKeyError::Trailing(
                bytes.len() - (disamb_offset + DISAMBIGUATOR_LEN),
            ));
        }
        Ok(EdgeKey {
            from,
            kind,
            to,
            disambiguator,
        })
    }

    /// Prefix bytes for a scan of every edge anchored at `from` —
    /// just `from.to_bytes()`. The scan's upper bound is constructed
    /// by appending a 0xFF-saturated tail.
    #[must_use]
    pub fn from_prefix(from: NodeRef) -> [u8; NodeRef::BYTES] {
        from.to_bytes()
    }

    /// Prefix bytes for a scan of every edge `(from, kind, *, *)` —
    /// `from.to_bytes() || kind.encode()`.
    #[must_use]
    pub fn from_kind_prefix(from: NodeRef, kind: EdgeKindRef) -> Vec<u8> {
        let mut out = Vec::with_capacity(NodeRef::BYTES + kind.encoded_len());
        out.extend_from_slice(&from.to_bytes());
        kind.encode_into(&mut out);
        out
    }
}

/// The forward and reverse index keys for one logical edge row.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EdgeKeyPair {
    forward: EdgeKey,
    reverse: EdgeKey,
}

/// Return the reverse-index key paired with one forward key.
#[must_use]
pub fn reverse_index_key(forward: EdgeKey) -> EdgeKey {
    EdgeKey {
        from: forward.to,
        kind: forward.kind,
        to: forward.from,
        disambiguator: forward.disambiguator,
    }
}

impl EdgeKeyPair {
    #[must_use]
    pub fn forward(self) -> EdgeKey {
        self.forward
    }

    #[must_use]
    pub fn reverse(self) -> EdgeKey {
        self.reverse
    }
}

/// Expand one logical edge into its canonical row and optional symmetric
/// mirror, with the paired reverse-index key for each row.
pub fn link_key_pairs(
    from: NodeRef,
    kind: EdgeKindRef,
    to: NodeRef,
    disambiguator: [u8; DISAMBIGUATOR_LEN],
) -> impl Iterator<Item = EdgeKeyPair> {
    let primary = EdgeKeyPair {
        forward: EdgeKey {
            from,
            kind,
            to,
            disambiguator,
        },
        reverse: reverse_index_key(EdgeKey {
            from,
            kind,
            to,
            disambiguator,
        }),
    };
    let mirror = (symmetric_auto_mirror(kind) && from != to).then_some(EdgeKeyPair {
        forward: EdgeKey {
            from: to,
            kind,
            to: from,
            disambiguator,
        },
        reverse: reverse_index_key(EdgeKey {
            from: to,
            kind,
            to: from,
            disambiguator,
        }),
    });
    [Some(primary), mirror].into_iter().flatten()
}

/// Construct the persisted value used by native client LINK operations.
#[must_use]
pub fn client_edge_data(weight: f32, origin: u8, timestamp_ns: u64) -> EdgeData {
    EdgeData::new(weight, origin, derived_by::CLIENT, timestamp_ns)
}

#[derive(thiserror::Error, Debug, Clone, PartialEq, Eq)]
pub enum EdgeKeyError {
    #[error("short read: {0} bytes")]
    Short(usize),
    #[error("trailing {0} byte(s) after disambiguator")]
    Trailing(usize),
    #[error("NodeRef decode: {0}")]
    BadNodeRef(NodeRefError),
    #[error("EdgeKindRef decode: {0}")]
    BadEdgeKind(EdgeKindRefError),
}

// ---------------------------------------------------------------------------
// EdgeOpError.
// ---------------------------------------------------------------------------

#[derive(thiserror::Error, Debug)]
pub enum EdgeOpError {
    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),
    #[error("edge key decode error: {0}")]
    KeyDecode(#[from] EdgeKeyError),
}

// ---------------------------------------------------------------------------
// Disambiguator helpers.
// ---------------------------------------------------------------------------

/// Return the disambiguator a caller MUST use for `kind`. For typed
/// relations the caller supplies the `RelationId.to_bytes()` directly
/// to [`link`] / [`unlink`]; for everything else this returns the
/// canonical zero discriminator.
#[must_use]
pub fn zero_disambiguator() -> [u8; DISAMBIGUATOR_LEN] {
    ZERO_DISAMBIGUATOR
}

// ---------------------------------------------------------------------------
// LINK / UNLINK helpers.
// ---------------------------------------------------------------------------

/// Insert `(from, kind, to)` into both tables. For symmetric `Builtin`
/// kinds with `from != to`, also writes the mirror `(to, kind, from)`
/// plus its reverse. The `disambiguator` is the per-key tie-breaker;
/// callers for typed relations pass `RelationId.to_bytes()`, all
/// others pass `zero_disambiguator()`.
pub fn link(
    edges: &mut Table<'_, &[u8], EdgeData>,
    edges_reverse: &mut Table<'_, &[u8], EdgeData>,
    from: NodeRef,
    kind: EdgeKindRef,
    to: NodeRef,
    disambiguator: [u8; DISAMBIGUATOR_LEN],
    data: &EdgeData,
) -> Result<(), EdgeOpError> {
    for pair in link_key_pairs(from, kind, to, disambiguator) {
        edges.insert(pair.forward.encode().as_slice(), data)?;
        edges_reverse.insert(pair.reverse.encode().as_slice(), data)?;
    }
    Ok(())
}

/// Remove the canonical `(from, kind, to)` row from both tables (and
/// the mirror if `Builtin` symmetric). Returns `true` iff the canonical
/// forward row was present.
pub fn unlink(
    edges: &mut Table<'_, &[u8], EdgeData>,
    edges_reverse: &mut Table<'_, &[u8], EdgeData>,
    from: NodeRef,
    kind: EdgeKindRef,
    to: NodeRef,
    disambiguator: [u8; DISAMBIGUATOR_LEN],
) -> Result<bool, EdgeOpError> {
    let mut removed = false;
    for (index, pair) in link_key_pairs(from, kind, to, disambiguator).enumerate() {
        if index == 0 {
            removed = edges.remove(pair.forward.encode().as_slice())?.is_some();
        } else {
            let _ = edges.remove(pair.forward.encode().as_slice())?;
        }
        let _ = edges_reverse.remove(pair.reverse.encode().as_slice())?;
    }
    Ok(removed)
}

/// Auto-mirroring only applies to substrate builtin kinds. Typed
/// relations express symmetry via canonical-pair ordering at the
/// `relation_ops` layer; mention edges are intrinsically directional.
fn symmetric_auto_mirror(kind: EdgeKindRef) -> bool {
    matches!(kind, EdgeKindRef::Builtin(k) if k.is_symmetric())
}

// ---------------------------------------------------------------------------
// Point lookup.
// ---------------------------------------------------------------------------

/// Fetch a specific edge row from the forward table.
pub fn edge_get(
    rtxn: &ReadTransaction,
    from: NodeRef,
    kind: EdgeKindRef,
    to: NodeRef,
    disambiguator: [u8; DISAMBIGUATOR_LEN],
) -> Result<Option<EdgeData>, EdgeOpError> {
    let t = rtxn.open_table(EDGES_TABLE)?;
    let key = EdgeKey {
        from,
        kind,
        to,
        disambiguator,
    }
    .encode();
    let row = t.get(key.as_slice())?.map(|g| g.value());
    Ok(row)
}

// ---------------------------------------------------------------------------
// Range scans.
// ---------------------------------------------------------------------------

/// One row returned by [`walk_outgoing`] / [`walk_incoming`]:
/// `(kind, other-end-node, disambiguator, edge-data)`.
pub type EdgeRow = (EdgeKindRef, NodeRef, [u8; DISAMBIGUATOR_LEN], EdgeData);

/// All edges anchored at `from`. With `kind_filter = Some(k)`, only
/// rows whose `EdgeKindRef` equals `k`. The returned vector is sorted
/// in `(kind, to, disambiguator)` byte-lexicographic order.
pub fn walk_outgoing(
    rtxn: &ReadTransaction,
    from: NodeRef,
    kind_filter: Option<EdgeKindRef>,
) -> Result<Vec<EdgeRow>, EdgeOpError> {
    let t = rtxn.open_table(EDGES_TABLE)?;
    range_scan(&t, from, kind_filter)
}

/// All edges anchored at `to`. Same shape as [`walk_outgoing`] but
/// reads from the reverse table. The second tuple element is the
/// **source** node.
pub fn walk_incoming(
    rtxn: &ReadTransaction,
    to: NodeRef,
    kind_filter: Option<EdgeKindRef>,
) -> Result<Vec<EdgeRow>, EdgeOpError> {
    let t = rtxn.open_table(EDGES_REVERSE_TABLE)?;
    range_scan(&t, to, kind_filter)
}

/// Inclusive `(lower_prefix, upper)` byte bounds for a scan of every
/// edge anchored at `anchor`, optionally narrowed to a single `kind`.
///
/// The lower bound is the raw anchor (or anchor+kind) prefix; the upper
/// bound saturates the remaining `(to, disambiguator)` suffix with
/// `0xFF` so an inclusive range covers every row under the prefix.
/// Exposed so a keyset-paginated walk can seek strictly past a resume
/// key (`Bound::Excluded(after_key)`) while keeping the same upper
/// bound — see `relation::ops::list_directional_page`.
#[must_use]
pub fn range_bounds(anchor: NodeRef, kind_filter: Option<EdgeKindRef>) -> (Vec<u8>, Vec<u8>) {
    match kind_filter {
        Some(k) => {
            let prefix = EdgeKey::from_kind_prefix(anchor, k);
            let mut hi = prefix.clone();
            // Pad to the maximum key length with 0xFF so the inclusive
            // upper bound covers every (to, disambiguator) suffix.
            hi.extend_from_slice(&[0xFF; NodeRef::BYTES + DISAMBIGUATOR_LEN]);
            (prefix, hi)
        }
        None => {
            let prefix = EdgeKey::from_prefix(anchor).to_vec();
            let mut hi = prefix.clone();
            hi.extend_from_slice(
                &[0xFF; EdgeKindRef::MAX_BYTES + NodeRef::BYTES + DISAMBIGUATOR_LEN],
            );
            (prefix, hi)
        }
    }
}

fn range_scan(
    table: &ReadOnlyTable<&'static [u8], EdgeData>,
    anchor: NodeRef,
    kind_filter: Option<EdgeKindRef>,
) -> Result<Vec<EdgeRow>, EdgeOpError> {
    let (lo, hi) = range_bounds(anchor, kind_filter);

    let mut out = Vec::new();
    for entry in table.range(lo.as_slice()..=hi.as_slice())? {
        let (k, v) = entry?;
        let key = EdgeKey::decode(k.value())?;
        if key.from != anchor {
            // Defensive: range bounds should already exclude this.
            continue;
        }
        if let Some(want) = kind_filter {
            if key.kind != want {
                continue;
            }
        }
        out.push((key.kind, key.to, key.disambiguator, v.value()));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Memory-only edge convenience.
// ---------------------------------------------------------------------------

/// One capped memory-edge read.
///
/// The cap belongs to the read rather than to whatever trims the result
/// afterwards: a hub memory's edge list is the one part of an inspection view
/// that scales with the graph, and materialising all of it only to drop most
/// of it pays the full peak allocation for a bounded answer.
pub struct MemoryEdgePage {
    /// The edges that fit, in edge-index scan order (`(kind, other_endpoint,
    /// disambiguator)` byte order) — stable across calls, but not a ranking,
    /// so which edges fit is arbitrary with respect to weight or age.
    pub rows: Vec<(EdgeKind, MemoryId, EdgeData)>,
    /// Every edge the memory-only filter admitted, including the ones past
    /// the cap that `rows` does not carry. A caller tells a partial page from
    /// a complete one with `total > rows.len() as u64`; there is deliberately
    /// no second flag that could disagree with this one.
    pub total: u64,
}

/// Scan one anchor's edges, counting every admitted row but materialising
/// only the first `limit` of them. `limit == 0` means "no cap".
///
/// The scan runs to the end of the anchor's range whatever the cap, because
/// that is what makes `total` the real count; past the cap it decodes keys
/// only, so the per-row [`EdgeData`] — and the heap-allocated annotation
/// inside it — is never built for an edge the caller will not see.
fn memory_edge_page(
    table: &ReadOnlyTable<&'static [u8], EdgeData>,
    anchor: NodeRef,
    kind_filter: Option<EdgeKindRef>,
    limit: usize,
) -> Result<MemoryEdgePage, EdgeOpError> {
    memory_edge_page_checked(
        table,
        anchor,
        kind_filter,
        limit,
        std::convert::identity,
        || Ok(()),
    )
}

fn memory_edge_page_checked<E>(
    table: &ReadOnlyTable<&'static [u8], EdgeData>,
    anchor: NodeRef,
    kind_filter: Option<EdgeKindRef>,
    limit: usize,
    map_error: impl Fn(EdgeOpError) -> E,
    mut admit_entry: impl FnMut() -> Result<(), E>,
) -> Result<MemoryEdgePage, E> {
    let (lo, hi) = range_bounds(anchor, kind_filter);
    let mut rows = Vec::new();
    let mut total = 0u64;
    let storage_error = |error| map_error(EdgeOpError::from(error));
    let range = table
        .range(lo.as_slice()..=hi.as_slice())
        .map_err(storage_error)?;
    for entry in range {
        admit_entry()?;
        let (k, v) = entry.map_err(storage_error)?;
        let key = EdgeKey::decode(k.value()).map_err(|error| map_error(error.into()))?;
        // Defensive: range bounds should already exclude this.
        if key.from != anchor {
            continue;
        }
        if let Some(want) = kind_filter {
            if key.kind != want {
                continue;
            }
        }
        // Non-builtin kinds and non-memory neighbours are not part of the
        // memory-anchored view, so they are neither returned nor counted —
        // `total` has to mean what `rows` would hold with no cap.
        let (EdgeKindRef::Builtin(ek), NodeRef::Memory(m)) = (key.kind, key.to) else {
            continue;
        };
        total += 1;
        if limit == 0 || rows.len() < limit {
            rows.push((ek, m, v.value()));
        }
    }
    Ok(MemoryEdgePage { rows, total })
}

/// Visit memory-to-memory built-in edge identities in index order, outgoing
/// first and then incoming. A self-edge appears in both directions.
/// Checkpoints run before decoding the first candidate and every 64 candidates
/// thereafter in each index, including candidates the walk would filter out.
pub fn visit_memory_incident_edges<E>(
    txn: &ReadTransaction,
    id: MemoryId,
    map_error: impl Fn(EdgeOpError) -> E,
    checkpoint: impl FnMut() -> Result<(), E>,
    visit: impl FnMut(bool, EdgeKind, MemoryId, [u8; DISAMBIGUATOR_LEN]) -> Result<(), E>,
) -> Result<(), E> {
    visit_memory_incident_edges_bounded(txn, id, map_error, checkpoint, usize::MAX, visit)
        .map(|_| ())
}

/// Visit at most `limit` index entries, including entries with other endpoint types.
/// Returns the number visited and whether another entry was available.
pub fn visit_memory_incident_edges_bounded<E>(
    txn: &ReadTransaction,
    id: MemoryId,
    map_error: impl Fn(EdgeOpError) -> E,
    mut checkpoint: impl FnMut() -> Result<(), E>,
    limit: usize,
    mut visit: impl FnMut(bool, EdgeKind, MemoryId, [u8; DISAMBIGUATOR_LEN]) -> Result<(), E>,
) -> Result<(usize, bool), E> {
    const CHECKPOINT_INTERVAL: usize = 64;

    let mut visited = 0;
    let anchor = NodeRef::Memory(id);
    let (lo, hi) = range_bounds(anchor, None);
    let edge_error = |error| map_error(EdgeOpError::from(error));
    for (incoming, definition) in [(false, EDGES_TABLE), (true, EDGES_REVERSE_TABLE)] {
        let table = txn
            .open_table(definition)
            .map_err(|error| map_error(EdgeOpError::from(error)))?;
        let range = table
            .range(lo.as_slice()..=hi.as_slice())
            .map_err(edge_error)?;
        for (index, entry) in range.enumerate() {
            let (key, _) = entry.map_err(edge_error)?;
            if visited == limit {
                return Ok((visited, true));
            }
            visited += 1;
            if index % CHECKPOINT_INTERVAL == 0 {
                checkpoint()?;
            }
            let key = EdgeKey::decode(key.value()).map_err(|error| map_error(error.into()))?;
            if let (true, EdgeKindRef::Builtin(kind), NodeRef::Memory(peer)) =
                (key.from == anchor, key.kind, key.to)
            {
                visit(incoming, kind, peer, key.disambiguator)?;
            }
        }
    }
    Ok((visited, false))
}

/// Memory-only outgoing walk. Returns up to `limit` `(EdgeKind, MemoryId,
/// EdgeData)` triples for the Memory↔Memory `Builtin` edges anchored at
/// `from`, alongside the count of every such edge. Non-builtin kinds and
/// non-memory neighbours are filtered out — graph retrievers that don't know
/// about entities or typed relations rely on this to keep returning the
/// memory-anchored view. `limit == 0` means "no cap".
pub fn list_memory_edges_from(
    rtxn: &ReadTransaction,
    from: MemoryId,
    kind: Option<EdgeKind>,
    limit: usize,
) -> Result<MemoryEdgePage, EdgeOpError> {
    let filter = kind.map(EdgeKindRef::Builtin);
    let table = rtxn.open_table(EDGES_TABLE)?;
    memory_edge_page(&table, NodeRef::Memory(from), filter, limit)
}

/// Outgoing memory-edge page with admission before decoding each index entry.
/// Admission includes entries that the page filters out.
pub fn list_memory_edges_from_checked<E>(
    rtxn: &ReadTransaction,
    from: MemoryId,
    kind: Option<EdgeKind>,
    limit: usize,
    map_error: impl Fn(EdgeOpError) -> E,
    admit_entry: impl FnMut() -> Result<(), E>,
) -> Result<MemoryEdgePage, E> {
    let filter = kind.map(EdgeKindRef::Builtin);
    let table = rtxn
        .open_table(EDGES_TABLE)
        .map_err(|error| map_error(error.into()))?;
    memory_edge_page_checked(
        &table,
        NodeRef::Memory(from),
        filter,
        limit,
        map_error,
        admit_entry,
    )
}

/// Incoming memory-edge page with admission before decoding each index entry.
pub fn list_memory_edges_to_checked<E>(
    rtxn: &ReadTransaction,
    to: MemoryId,
    kind: Option<EdgeKind>,
    limit: usize,
    map_error: impl Fn(EdgeOpError) -> E,
    admit_entry: impl FnMut() -> Result<(), E>,
) -> Result<MemoryEdgePage, E> {
    let filter = kind.map(EdgeKindRef::Builtin);
    let table = rtxn
        .open_table(EDGES_REVERSE_TABLE)
        .map_err(|error| map_error(error.into()))?;
    memory_edge_page_checked(
        &table,
        NodeRef::Memory(to),
        filter,
        limit,
        map_error,
        admit_entry,
    )
}

/// Substrate-only incoming walk; mirror of [`list_memory_edges_from`].
/// `limit == 0` means "no cap".
pub fn list_memory_edges_to(
    rtxn: &ReadTransaction,
    to: MemoryId,
    kind: Option<EdgeKind>,
    limit: usize,
) -> Result<MemoryEdgePage, EdgeOpError> {
    let filter = kind.map(EdgeKindRef::Builtin);
    let table = rtxn.open_table(EDGES_REVERSE_TABLE)?;
    memory_edge_page(&table, NodeRef::Memory(to), filter, limit)
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use brain_core::{
        ids::{EntityId, RelationId, RelationTypeId},
        EdgeKind, MemoryId,
    };
    use proptest::prelude::*;
    use redb::{Database, ReadableDatabase, ReadableTable};

    fn mid(slot: u64) -> MemoryId {
        MemoryId::pack(1, slot, 1)
    }

    fn eid(byte: u8) -> EntityId {
        let mut b = [0u8; 16];
        b[15] = byte;
        EntityId::from_bytes(b)
    }

    fn rid(byte: u8) -> RelationId {
        let mut b = [0u8; 16];
        b[15] = byte;
        RelationId::from_bytes(b)
    }

    fn fresh_db(dir: &tempfile::TempDir) -> Database {
        Database::create(dir.path().join("test.redb")).unwrap()
    }

    fn data(weight: f32) -> EdgeData {
        EdgeData::new(
            weight,
            origin::EXPLICIT,
            derived_by::CLIENT,
            1_700_000_000_000_000_000,
        )
    }

    fn mem_node(slot: u64) -> NodeRef {
        NodeRef::Memory(mid(slot))
    }

    fn ent_node(byte: u8) -> NodeRef {
        NodeRef::Entity(eid(byte))
    }

    // ----- EdgeKey codec ------------------------------------------------

    #[test]
    fn edge_key_roundtrip_builtin_memory_memory() {
        let key = EdgeKey {
            from: mem_node(1),
            kind: EdgeKindRef::Builtin(EdgeKind::Caused),
            to: mem_node(2),
            disambiguator: zero_disambiguator(),
        };
        let bytes = key.encode();
        assert_eq!(bytes.len(), 17 + 2 + 17 + 16);
        let back = EdgeKey::decode(&bytes).unwrap();
        assert_eq!(back, key);
    }

    #[test]
    fn edge_key_roundtrip_mentions_memory_entity() {
        let key = EdgeKey {
            from: mem_node(1),
            kind: EdgeKindRef::Mentions,
            to: ent_node(0xAA),
            disambiguator: zero_disambiguator(),
        };
        let bytes = key.encode();
        assert_eq!(bytes.len(), 17 + 1 + 17 + 16);
        assert_eq!(EdgeKey::decode(&bytes).unwrap(), key);
    }

    #[test]
    fn edge_key_roundtrip_typed_entity_entity() {
        let rel = rid(0x42);
        let key = EdgeKey {
            from: ent_node(0xAA),
            kind: EdgeKindRef::Typed(RelationTypeId::from(7)),
            to: ent_node(0xBB),
            disambiguator: rel.to_bytes(),
        };
        let bytes = key.encode();
        assert_eq!(bytes.len(), 17 + 5 + 17 + 16);
        assert_eq!(EdgeKey::decode(&bytes).unwrap(), key);
    }

    #[test]
    fn edge_key_decode_rejects_trailing_bytes() {
        let key = EdgeKey {
            from: mem_node(1),
            kind: EdgeKindRef::Builtin(EdgeKind::Caused),
            to: mem_node(2),
            disambiguator: zero_disambiguator(),
        };
        let mut bytes = key.encode();
        bytes.push(0);
        match EdgeKey::decode(&bytes) {
            Err(EdgeKeyError::Trailing(1)) => {}
            other => panic!("expected Trailing(1), got {other:?}"),
        }
    }

    // ----- Link + walk_outgoing -----------------------------------------

    #[test]
    fn link_memory_memory_then_walk_outgoing() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let d = data(0.7);
        let (a, b) = (mid(1), mid(2));

        let wtxn = db.begin_write().unwrap();
        {
            let mut e = wtxn.open_table(EDGES_TABLE).unwrap();
            let mut r = wtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
            link(
                &mut e,
                &mut r,
                NodeRef::Memory(a),
                EdgeKindRef::Builtin(EdgeKind::Caused),
                NodeRef::Memory(b),
                zero_disambiguator(),
                &d,
            )
            .unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let outs = walk_outgoing(&rtxn, NodeRef::Memory(a), None).unwrap();
        assert_eq!(outs.len(), 1);
        assert_eq!(outs[0].0, EdgeKindRef::Builtin(EdgeKind::Caused));
        assert_eq!(outs[0].1, NodeRef::Memory(b));
        assert_eq!(outs[0].3, d);
    }

    #[test]
    fn symmetric_builtin_writes_four_rows() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let d = data(0.9);
        let (a, b) = (mid(10), mid(20));

        let wtxn = db.begin_write().unwrap();
        {
            let mut e = wtxn.open_table(EDGES_TABLE).unwrap();
            let mut r = wtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
            link(
                &mut e,
                &mut r,
                NodeRef::Memory(a),
                EdgeKindRef::Builtin(EdgeKind::SimilarTo),
                NodeRef::Memory(b),
                zero_disambiguator(),
                &d,
            )
            .unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let e = rtxn.open_table(EDGES_TABLE).unwrap();
        let r = rtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
        assert_eq!(e.iter().unwrap().count(), 2, "fwd: (A,B) + mirror (B,A)");
        assert_eq!(r.iter().unwrap().count(), 2, "rev: same pair, swapped");
    }

    #[test]
    fn symmetric_self_loop_writes_one_pair() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let d = data(0.9);
        let a = mid(42);

        let wtxn = db.begin_write().unwrap();
        {
            let mut e = wtxn.open_table(EDGES_TABLE).unwrap();
            let mut r = wtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
            link(
                &mut e,
                &mut r,
                NodeRef::Memory(a),
                EdgeKindRef::Builtin(EdgeKind::SimilarTo),
                NodeRef::Memory(a),
                zero_disambiguator(),
                &d,
            )
            .unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let e = rtxn.open_table(EDGES_TABLE).unwrap();
        let r = rtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
        assert_eq!(e.iter().unwrap().count(), 1);
        assert_eq!(r.iter().unwrap().count(), 1);
    }

    #[test]
    fn asymmetric_builtin_writes_one_pair() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let d = data(1.0);
        let (a, b) = (mid(1), mid(2));

        let wtxn = db.begin_write().unwrap();
        {
            let mut e = wtxn.open_table(EDGES_TABLE).unwrap();
            let mut r = wtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
            link(
                &mut e,
                &mut r,
                NodeRef::Memory(a),
                EdgeKindRef::Builtin(EdgeKind::Caused),
                NodeRef::Memory(b),
                zero_disambiguator(),
                &d,
            )
            .unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let e = rtxn.open_table(EDGES_TABLE).unwrap();
        let r = rtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
        assert_eq!(e.iter().unwrap().count(), 1);
        assert_eq!(r.iter().unwrap().count(), 1);
    }

    #[test]
    fn typed_edge_does_not_auto_mirror() {
        // Typed edges express symmetry at the sidecar level (via
        // canonical-pair ordering at write time). The edge table must
        // never auto-mirror them — that would double-count the row in
        // walk_outgoing / walk_incoming.
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let d = data(0.8);
        let (a, b) = (eid(0xAA), eid(0xBB));
        let rel = rid(0x55);

        let wtxn = db.begin_write().unwrap();
        {
            let mut e = wtxn.open_table(EDGES_TABLE).unwrap();
            let mut r = wtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
            link(
                &mut e,
                &mut r,
                NodeRef::Entity(a),
                EdgeKindRef::Typed(RelationTypeId::from(3)),
                NodeRef::Entity(b),
                rel.to_bytes(),
                &d,
            )
            .unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let e = rtxn.open_table(EDGES_TABLE).unwrap();
        assert_eq!(e.iter().unwrap().count(), 1, "no mirror");
    }

    #[test]
    fn memory_entity_edge_roundtrips() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let d = data(1.0);
        let (m, e) = (mid(7), eid(0x33));

        let wtxn = db.begin_write().unwrap();
        {
            let mut et = wtxn.open_table(EDGES_TABLE).unwrap();
            let mut rt = wtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
            link(
                &mut et,
                &mut rt,
                NodeRef::Memory(m),
                EdgeKindRef::Mentions,
                NodeRef::Entity(e),
                zero_disambiguator(),
                &d,
            )
            .unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let outs = walk_outgoing(&rtxn, NodeRef::Memory(m), None).unwrap();
        assert_eq!(outs.len(), 1);
        assert_eq!(outs[0].0, EdgeKindRef::Mentions);
        assert_eq!(outs[0].1, NodeRef::Entity(e));

        let ins = walk_incoming(&rtxn, NodeRef::Entity(e), None).unwrap();
        assert_eq!(ins.len(), 1);
        assert_eq!(ins[0].1, NodeRef::Memory(m));
    }

    #[test]
    fn entity_entity_typed_edge_roundtrips() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let d = data(0.95);
        let (a, b) = (eid(0xAA), eid(0xBB));
        let rt = RelationTypeId::from(11);
        let rel = rid(0x77);

        let wtxn = db.begin_write().unwrap();
        {
            let mut et = wtxn.open_table(EDGES_TABLE).unwrap();
            let mut rev = wtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
            link(
                &mut et,
                &mut rev,
                NodeRef::Entity(a),
                EdgeKindRef::Typed(rt),
                NodeRef::Entity(b),
                rel.to_bytes(),
                &d,
            )
            .unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let got = edge_get(
            &rtxn,
            NodeRef::Entity(a),
            EdgeKindRef::Typed(rt),
            NodeRef::Entity(b),
            rel.to_bytes(),
        )
        .unwrap()
        .unwrap();
        assert_eq!(got, d);
    }

    #[test]
    fn prefix_scan_sort_substrate_first() {
        // walk_outgoing must return Builtin (tag 0) edges before
        // Mentions (tag 1) before Typed (tag 2) when no kind filter
        // is supplied.
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let d = data(1.0);
        let a = mid(1);
        let other_mem = mid(2);
        let other_ent = eid(0xAA);
        let rt = RelationTypeId::from(5);
        let rel = rid(0x10);

        let wtxn = db.begin_write().unwrap();
        {
            let mut e = wtxn.open_table(EDGES_TABLE).unwrap();
            let mut r = wtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
            // Insert in deliberately scrambled order — table sort
            // will reorder.
            link(
                &mut e,
                &mut r,
                NodeRef::Memory(a),
                EdgeKindRef::Typed(rt),
                NodeRef::Entity(other_ent),
                rel.to_bytes(),
                &d,
            )
            .unwrap();
            link(
                &mut e,
                &mut r,
                NodeRef::Memory(a),
                EdgeKindRef::Mentions,
                NodeRef::Entity(other_ent),
                zero_disambiguator(),
                &d,
            )
            .unwrap();
            link(
                &mut e,
                &mut r,
                NodeRef::Memory(a),
                EdgeKindRef::Builtin(EdgeKind::Caused),
                NodeRef::Memory(other_mem),
                zero_disambiguator(),
                &d,
            )
            .unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let outs = walk_outgoing(&rtxn, NodeRef::Memory(a), None).unwrap();
        assert_eq!(outs.len(), 3);
        assert!(matches!(outs[0].0, EdgeKindRef::Builtin(EdgeKind::Caused)));
        assert!(matches!(outs[1].0, EdgeKindRef::Mentions));
        assert!(matches!(outs[2].0, EdgeKindRef::Typed(_)));
    }

    #[test]
    fn walk_outgoing_kind_filter_typed_returns_only_typed() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let d = data(1.0);
        let a = eid(0xAA);
        let b = eid(0xBB);
        let c = eid(0xCC);
        let rt = RelationTypeId::from(9);
        let rel1 = rid(0x01);
        let rel2 = rid(0x02);

        let wtxn = db.begin_write().unwrap();
        {
            let mut e = wtxn.open_table(EDGES_TABLE).unwrap();
            let mut r = wtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
            // Two typed edges of the same type, different targets +
            // different relation ids (so the disambiguator differs).
            link(
                &mut e,
                &mut r,
                NodeRef::Entity(a),
                EdgeKindRef::Typed(rt),
                NodeRef::Entity(b),
                rel1.to_bytes(),
                &d,
            )
            .unwrap();
            link(
                &mut e,
                &mut r,
                NodeRef::Entity(a),
                EdgeKindRef::Typed(rt),
                NodeRef::Entity(c),
                rel2.to_bytes(),
                &d,
            )
            .unwrap();
            // One typed edge of a different type.
            link(
                &mut e,
                &mut r,
                NodeRef::Entity(a),
                EdgeKindRef::Typed(RelationTypeId::from(99)),
                NodeRef::Entity(b),
                rid(0x99).to_bytes(),
                &d,
            )
            .unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let outs = walk_outgoing(&rtxn, NodeRef::Entity(a), Some(EdgeKindRef::Typed(rt))).unwrap();
        assert_eq!(outs.len(), 2);
        for (kind, _, _, _) in &outs {
            assert_eq!(*kind, EdgeKindRef::Typed(rt));
        }
    }

    #[test]
    fn unlink_returns_false_when_absent() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let (a, b) = (mid(1), mid(2));

        let wtxn = db.begin_write().unwrap();
        let removed = {
            let mut e = wtxn.open_table(EDGES_TABLE).unwrap();
            let mut r = wtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
            unlink(
                &mut e,
                &mut r,
                NodeRef::Memory(a),
                EdgeKindRef::Builtin(EdgeKind::Caused),
                NodeRef::Memory(b),
                zero_disambiguator(),
            )
            .unwrap()
        };
        wtxn.commit().unwrap();
        assert!(!removed);
    }

    #[test]
    fn unlink_first_true_second_false() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let d = data(1.0);
        let (a, b) = (mid(1), mid(2));

        let wtxn = db.begin_write().unwrap();
        {
            let mut e = wtxn.open_table(EDGES_TABLE).unwrap();
            let mut r = wtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
            link(
                &mut e,
                &mut r,
                NodeRef::Memory(a),
                EdgeKindRef::Builtin(EdgeKind::Caused),
                NodeRef::Memory(b),
                zero_disambiguator(),
                &d,
            )
            .unwrap();
        }
        wtxn.commit().unwrap();

        let wtxn = db.begin_write().unwrap();
        let first = {
            let mut e = wtxn.open_table(EDGES_TABLE).unwrap();
            let mut r = wtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
            unlink(
                &mut e,
                &mut r,
                NodeRef::Memory(a),
                EdgeKindRef::Builtin(EdgeKind::Caused),
                NodeRef::Memory(b),
                zero_disambiguator(),
            )
            .unwrap()
        };
        wtxn.commit().unwrap();
        assert!(first);

        let wtxn = db.begin_write().unwrap();
        let second = {
            let mut e = wtxn.open_table(EDGES_TABLE).unwrap();
            let mut r = wtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
            unlink(
                &mut e,
                &mut r,
                NodeRef::Memory(a),
                EdgeKindRef::Builtin(EdgeKind::Caused),
                NodeRef::Memory(b),
                zero_disambiguator(),
            )
            .unwrap()
        };
        wtxn.commit().unwrap();
        assert!(!second);
    }

    #[test]
    fn list_memory_edges_from_filters_non_memory_neighbours() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let d = data(1.0);
        let a = mid(1);
        let b = mid(2);
        let e = eid(0xAA);

        let wtxn = db.begin_write().unwrap();
        {
            let mut et = wtxn.open_table(EDGES_TABLE).unwrap();
            let mut rt = wtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
            link(
                &mut et,
                &mut rt,
                NodeRef::Memory(a),
                EdgeKindRef::Builtin(EdgeKind::Caused),
                NodeRef::Memory(b),
                zero_disambiguator(),
                &d,
            )
            .unwrap();
            link(
                &mut et,
                &mut rt,
                NodeRef::Memory(a),
                EdgeKindRef::Mentions,
                NodeRef::Entity(e),
                zero_disambiguator(),
                &d,
            )
            .unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let page = list_memory_edges_from(&rtxn, a, None, 1).unwrap();
        assert_eq!(page.rows.len(), 1);
        assert_eq!(page.total, 1);
        assert_eq!(page.rows[0].0, EdgeKind::Caused);
        assert_eq!(page.rows[0].1, b);
    }

    #[test]
    fn memory_edge_pages_cap_rows_but_count_admitted_edges() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let d = data(1.0);
        let a = mid(10);
        let peers = [mid(11), mid(12), mid(13)];
        let entity = eid(0xBB);
        let wtxn = db.begin_write().unwrap();
        {
            let mut et = wtxn.open_table(EDGES_TABLE).unwrap();
            let mut rt = wtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
            for peer in peers {
                link(
                    &mut et,
                    &mut rt,
                    NodeRef::Memory(a),
                    EdgeKindRef::Builtin(EdgeKind::Caused),
                    NodeRef::Memory(peer),
                    zero_disambiguator(),
                    &d,
                )
                .unwrap();
            }
            link(
                &mut et,
                &mut rt,
                NodeRef::Memory(a),
                EdgeKindRef::Mentions,
                NodeRef::Entity(entity),
                zero_disambiguator(),
                &d,
            )
            .unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let capped = list_memory_edges_from(&rtxn, a, None, 2).unwrap();
        assert_eq!(capped.rows.len(), 2);
        assert_eq!(capped.total, 3);
        let uncapped = list_memory_edges_from(&rtxn, a, None, 0).unwrap();
        assert_eq!(uncapped.rows.len(), 3);
        assert_eq!(uncapped.total, 3);
    }

    #[test]
    fn checked_outgoing_page_admits_each_raw_entry() {
        for size in [130, 260] {
            let dir = tempfile::tempdir().unwrap();
            let db = fresh_db(&dir);
            let d = data(1.0);
            let anchor = mid(1);
            let wtxn = db.begin_write().unwrap();
            {
                let mut et = wtxn.open_table(EDGES_TABLE).unwrap();
                let mut rt = wtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
                let peers = (2..).map(|slot| NodeRef::Memory(mid(slot))).take(size / 2);
                let entities = (0..size / 2).map(|byte| NodeRef::Entity(eid(byte as u8)));
                for peer in peers.chain(entities) {
                    link(
                        &mut et,
                        &mut rt,
                        NodeRef::Memory(anchor),
                        EdgeKindRef::Builtin(EdgeKind::Caused),
                        peer,
                        zero_disambiguator(),
                        &d,
                    )
                    .unwrap();
                }
            }
            wtxn.commit().unwrap();

            let rtxn = db.begin_read().unwrap();
            let mut admissions = 0;
            let page = list_memory_edges_from_checked(
                &rtxn,
                anchor,
                None,
                1,
                |_| "edge error",
                || {
                    admissions += 1;
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(admissions, size);
            assert_eq!(page.rows.len(), 1);
            assert_eq!(page.total, (size / 2) as u64);

            let mut admissions = 0;
            let result = list_memory_edges_from_checked(
                &rtxn,
                anchor,
                None,
                1,
                |_| "edge error",
                || {
                    admissions += 1;
                    if admissions == 3 {
                        return Err("interrupted");
                    }
                    Ok(())
                },
            );
            assert_eq!(admissions, 3);
            assert!(matches!(result, Err("interrupted")));
        }
    }

    #[test]
    fn checked_incoming_page_admits_each_raw_entry() {
        for size in [130, 260] {
            let dir = tempfile::tempdir().unwrap();
            let db = fresh_db(&dir);
            let d = data(1.0);
            let anchor = mid(1);
            let wtxn = db.begin_write().unwrap();
            {
                let mut et = wtxn.open_table(EDGES_TABLE).unwrap();
                let mut rt = wtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
                let peers = (2..).map(|slot| NodeRef::Memory(mid(slot))).take(size / 2);
                let entities = (0..size / 2).map(|byte| NodeRef::Entity(eid(byte as u8)));
                for peer in peers.chain(entities) {
                    link(
                        &mut et,
                        &mut rt,
                        peer,
                        EdgeKindRef::Builtin(EdgeKind::Caused),
                        NodeRef::Memory(anchor),
                        zero_disambiguator(),
                        &d,
                    )
                    .unwrap();
                }
            }
            wtxn.commit().unwrap();

            let rtxn = db.begin_read().unwrap();
            let mut admissions = 0;
            let page = list_memory_edges_to_checked(
                &rtxn,
                anchor,
                None,
                1,
                |_| "edge error",
                || {
                    admissions += 1;
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(admissions, size);
            assert_eq!(page.rows.len(), 1);
            assert_eq!(page.total, (size / 2) as u64);

            let mut admissions = 0;
            let result = list_memory_edges_to_checked(
                &rtxn,
                anchor,
                None,
                1,
                |_| "edge error",
                || {
                    admissions += 1;
                    if admissions == 3 {
                        return Err("interrupted");
                    }
                    Ok(())
                },
            );
            assert_eq!(admissions, 3);
            assert!(matches!(result, Err("interrupted")));
        }
    }

    #[test]
    fn incoming_memory_edge_pages_have_the_same_cap_and_total() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let d = data(1.0);
        let target = mid(20);
        let sources = [mid(21), mid(22), mid(23)];
        let wtxn = db.begin_write().unwrap();
        {
            let mut et = wtxn.open_table(EDGES_TABLE).unwrap();
            let mut rt = wtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
            for source in sources {
                link(
                    &mut et,
                    &mut rt,
                    NodeRef::Memory(source),
                    EdgeKindRef::Builtin(EdgeKind::Caused),
                    NodeRef::Memory(target),
                    zero_disambiguator(),
                    &d,
                )
                .unwrap();
            }
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let capped = list_memory_edges_to(&rtxn, target, None, 2).unwrap();
        assert_eq!(capped.rows.len(), 2);
        assert_eq!(capped.total, 3);
        let uncapped = list_memory_edges_to(&rtxn, target, None, 0).unwrap();
        assert_eq!(uncapped.rows.len(), 3);
        assert_eq!(uncapped.total, 3);
    }

    // -----------------------------------------------------------------
    // proptest helpers.
    // -----------------------------------------------------------------

    fn arb_node_ref() -> impl Strategy<Value = NodeRef> {
        prop_oneof![
            proptest::array::uniform16(any::<u8>())
                .prop_map(|b| NodeRef::Memory(MemoryId::from_be_bytes(b))),
            proptest::array::uniform16(any::<u8>())
                .prop_map(|b| NodeRef::Entity(EntityId::from_bytes(b))),
        ]
    }

    fn builtin_from_u8(b: u8) -> EdgeKind {
        match b % 8 {
            0 => EdgeKind::Caused,
            1 => EdgeKind::FollowedBy,
            2 => EdgeKind::DerivedFrom,
            3 => EdgeKind::SimilarTo,
            4 => EdgeKind::Contradicts,
            5 => EdgeKind::Supports,
            6 => EdgeKind::References,
            _ => EdgeKind::PartOf,
        }
    }

    fn arb_edge_kind_ref() -> impl Strategy<Value = EdgeKindRef> {
        prop_oneof![
            (0u8..8).prop_map(|b| EdgeKindRef::Builtin(builtin_from_u8(b))),
            Just(EdgeKindRef::Mentions),
            any::<u32>().prop_map(|n| EdgeKindRef::Typed(RelationTypeId::from(n))),
        ]
    }

    proptest! {
        #[test]
        fn edge_key_codec_roundtrip(
            from_tag in 0u8..=1,
            from_id in proptest::array::uniform16(any::<u8>()),
            kind_tag in 0u8..=2,
            kind_byte in 0u8..=7,
            type_raw in any::<u32>(),
            to_tag in 0u8..=1,
            to_id in proptest::array::uniform16(any::<u8>()),
            disamb in proptest::array::uniform16(any::<u8>()),
        ) {
            let from = match from_tag {
                0 => NodeRef::Memory(MemoryId::from_be_bytes(from_id)),
                _ => NodeRef::Entity(EntityId::from_bytes(from_id)),
            };
            let to = match to_tag {
                0 => NodeRef::Memory(MemoryId::from_be_bytes(to_id)),
                _ => NodeRef::Entity(EntityId::from_bytes(to_id)),
            };
            let kind = match kind_tag {
                0 => EdgeKindRef::Builtin(builtin_from_u8(kind_byte)),
                1 => EdgeKindRef::Mentions,
                _ => EdgeKindRef::Typed(RelationTypeId::from(type_raw)),
            };
            let key = EdgeKey { from, kind, to, disambiguator: disamb };
            let bytes = key.encode();
            prop_assert_eq!(EdgeKey::decode(&bytes).unwrap(), key);
        }

        /// A `Vec<EdgeKey>` sorted by the encoded byte representation
        /// must match the natural `(from, kind, to, disambiguator)`
        /// tuple ordering after decoding. This is the contract the
        /// unified edge table relies on for prefix scans — if it
        /// breaks, `walk_outgoing` will surface duplicates or miss
        /// rows because the redb range iteration is byte-ordered.
        #[test]
        fn encoded_byte_order_matches_natural_tuple_order(
            keys in proptest::collection::vec(
                (arb_node_ref(), arb_edge_kind_ref(), arb_node_ref(), proptest::array::uniform16(any::<u8>())),
                50..80,
            ),
        ) {
            // Build EdgeKeys and sort by their encoded bytes.
            let mut by_bytes: Vec<(Vec<u8>, EdgeKey)> = keys
                .into_iter()
                .map(|(from, kind, to, disamb)| {
                    let k = EdgeKey { from, kind, to, disambiguator: disamb };
                    (k.encode(), k)
                })
                .collect();
            by_bytes.sort_by(|a, b| a.0.cmp(&b.0));

            // Each adjacent pair: the bytewise order must imply the
            // natural tuple order (from, kind, to, disambiguator).
            for win in by_bytes.windows(2) {
                let a = &win[0].1;
                let b = &win[1].1;
                let natural = (a.from, a.kind, a.to, a.disambiguator)
                    .cmp(&(b.from, b.kind, b.to, b.disambiguator));
                // bytewise sort yielded `a` before `b`, so `a <= b`.
                prop_assert!(
                    natural != std::cmp::Ordering::Greater,
                    "bytewise sort placed {a:?} before {b:?} but natural cmp says {natural:?}",
                );
            }
        }
    }

    // -----------------------------------------------------------------
    // Symmetric BFS invariants — link → walk_outgoing ↔ walk_incoming.
    // -----------------------------------------------------------------

    proptest! {
        #![proptest_config(ProptestConfig { cases: 24, .. ProptestConfig::default() })]

        /// For any edge `(a, k, b, d)`: after `link`, `walk_outgoing(a)`
        /// surfaces `(k, b, d)` *and* `walk_incoming(b)` surfaces
        /// `(k, a, d)`. The two tables stay in sync.
        #[test]
        fn walk_outgoing_in_sync_with_walk_incoming(
            from in arb_node_ref(),
            to in arb_node_ref(),
            kind in arb_edge_kind_ref(),
            disamb in proptest::array::uniform16(any::<u8>()),
            weight in 0.0f32..=1.0,
        ) {
            // Asymmetric self-edges of symmetric Builtin kinds collapse
            // into 1 row; skip the equality case so the assertion is
            // unambiguous for the (a != b) regime.
            prop_assume!(from != to);

            // Typed edges require a non-zero disambiguator in practice
            // (the RelationId carries identity); a zero disamb is still
            // legal for the table, so we keep arbitrary disambs.
            let _ = disamb;

            let dir = tempfile::tempdir().unwrap();
            let db = fresh_db(&dir);
            let d = EdgeData::new(weight, origin::EXPLICIT, derived_by::CLIENT, 1);

            let wtxn = db.begin_write().unwrap();
            {
                let mut e = wtxn.open_table(EDGES_TABLE).unwrap();
                let mut r = wtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
                link(&mut e, &mut r, from, kind, to, disamb, &d).unwrap();
            }
            wtxn.commit().unwrap();

            let rtxn = db.begin_read().unwrap();
            let outs = walk_outgoing(&rtxn, from, None).unwrap();
            let ins = walk_incoming(&rtxn, to, None).unwrap();

            prop_assert!(
                outs.iter().any(|(k, n, ds, _)| *k == kind && *n == to && *ds == disamb),
                "walk_outgoing({from:?}) missing ({kind:?}, {to:?})",
            );
            prop_assert!(
                ins.iter().any(|(k, n, ds, _)| *k == kind && *n == from && *ds == disamb),
                "walk_incoming({to:?}) missing ({kind:?}, {from:?})",
            );
        }

        /// `link → unlink` returns the table to its initial (empty)
        /// state for both forward and reverse. Holds for every kind
        /// including symmetric Builtin where the mirror row is also
        /// removed.
        #[test]
        fn link_then_unlink_is_identity(
            from in arb_node_ref(),
            to in arb_node_ref(),
            kind in arb_edge_kind_ref(),
            disamb in proptest::array::uniform16(any::<u8>()),
        ) {
            let dir = tempfile::tempdir().unwrap();
            let db = fresh_db(&dir);
            let d = data(0.5);

            let wtxn = db.begin_write().unwrap();
            {
                let mut e = wtxn.open_table(EDGES_TABLE).unwrap();
                let mut r = wtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
                link(&mut e, &mut r, from, kind, to, disamb, &d).unwrap();
                let removed = unlink(&mut e, &mut r, from, kind, to, disamb).unwrap();
                prop_assert!(removed, "unlink should return true after a matching link");
            }
            wtxn.commit().unwrap();

            let rtxn = db.begin_read().unwrap();
            let e = rtxn.open_table(EDGES_TABLE).unwrap();
            let r = rtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
            prop_assert_eq!(e.iter().unwrap().count(), 0);
            prop_assert_eq!(r.iter().unwrap().count(), 0);
        }
    }

    /// Symmetric Builtin (`SimilarTo`, `Contradicts`) auto-mirror:
    /// inserting `(a, k, b)` with `a != b` produces a 4-row pattern —
    /// forward `(a→b)` + forward mirror `(b→a)` plus the two reverse
    /// rows. Both `walk_outgoing(a)` and `walk_outgoing(b)` must see
    /// the kind, and both `walk_incoming(a)` and `walk_incoming(b)`
    /// must see it as well. This is the contract the SimilarTo
    /// retriever relies on.
    #[test]
    fn symmetric_builtin_auto_mirror_4_row_pattern() {
        for k in [EdgeKind::SimilarTo, EdgeKind::Contradicts] {
            let dir = tempfile::tempdir().unwrap();
            let db = fresh_db(&dir);
            let d = data(0.7);
            let (a, b) = (mem_node(1), mem_node(2));

            let wtxn = db.begin_write().unwrap();
            {
                let mut e = wtxn.open_table(EDGES_TABLE).unwrap();
                let mut r = wtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
                link(
                    &mut e,
                    &mut r,
                    a,
                    EdgeKindRef::Builtin(k),
                    b,
                    zero_disambiguator(),
                    &d,
                )
                .unwrap();
            }
            wtxn.commit().unwrap();

            let rtxn = db.begin_read().unwrap();
            let e = rtxn.open_table(EDGES_TABLE).unwrap();
            let r = rtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
            assert_eq!(e.iter().unwrap().count(), 2, "{k:?}: forward (a,b)+(b,a)");
            assert_eq!(r.iter().unwrap().count(), 2, "{k:?}: reverse mirrors");

            let outs_a = walk_outgoing(&rtxn, a, None).unwrap();
            let outs_b = walk_outgoing(&rtxn, b, None).unwrap();
            let ins_a = walk_incoming(&rtxn, a, None).unwrap();
            let ins_b = walk_incoming(&rtxn, b, None).unwrap();

            assert!(
                outs_a.iter().any(|(_, n, _, _)| *n == b),
                "{k:?}: walk_outgoing(a) ⊇ {{({k:?}, b)}}"
            );
            assert!(
                outs_b.iter().any(|(_, n, _, _)| *n == a),
                "{k:?}: walk_outgoing(b) ⊇ {{({k:?}, a)}}"
            );
            assert!(
                ins_a.iter().any(|(_, n, _, _)| *n == b),
                "{k:?}: walk_incoming(a) ⊇ {{({k:?}, b)}}"
            );
            assert!(
                ins_b.iter().any(|(_, n, _, _)| *n == a),
                "{k:?}: walk_incoming(b) ⊇ {{({k:?}, a)}}"
            );
        }
    }

    /// Self-edge `(a, k, a)` for a symmetric Builtin must produce
    /// exactly 1 forward row + 1 reverse row — auto-mirror is
    /// suppressed because the row is its own mirror.
    #[test]
    fn symmetric_self_loop_writes_one_forward_one_reverse() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let d = data(0.9);
        let a = mem_node(42);

        let wtxn = db.begin_write().unwrap();
        {
            let mut e = wtxn.open_table(EDGES_TABLE).unwrap();
            let mut r = wtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
            link(
                &mut e,
                &mut r,
                a,
                EdgeKindRef::Builtin(EdgeKind::SimilarTo),
                a,
                zero_disambiguator(),
                &d,
            )
            .unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let e = rtxn.open_table(EDGES_TABLE).unwrap();
        let r = rtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
        assert_eq!(e.iter().unwrap().count(), 1);
        assert_eq!(r.iter().unwrap().count(), 1);

        let outs = walk_outgoing(&rtxn, a, None).unwrap();
        let ins = walk_incoming(&rtxn, a, None).unwrap();
        assert_eq!(outs.len(), 1);
        assert_eq!(ins.len(), 1);
        assert_eq!(outs[0].1, a);
        assert_eq!(ins[0].1, a);
    }

    /// Mention edges are intrinsically directional (memory → entity).
    /// `link` must NOT auto-mirror them — doing so would invent an
    /// `(entity, Mentions, memory)` row that flips the semantics
    /// ("an entity mentions a memory") and would corrupt the
    /// extractor pipeline's `walk_incoming(Entity)` view of "which
    /// memories mention me".
    #[test]
    fn mention_edge_is_asymmetric_no_auto_mirror() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let d = data(0.9);
        let memory = mem_node(1);
        let entity = ent_node(0xAA);

        let wtxn = db.begin_write().unwrap();
        {
            let mut e = wtxn.open_table(EDGES_TABLE).unwrap();
            let mut r = wtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
            link(
                &mut e,
                &mut r,
                memory,
                EdgeKindRef::Mentions,
                entity,
                zero_disambiguator(),
                &d,
            )
            .unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let e = rtxn.open_table(EDGES_TABLE).unwrap();
        let r = rtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
        // Exactly one forward + one reverse row. A symmetric kind
        // would have produced two forward + two reverse rows.
        assert_eq!(e.iter().unwrap().count(), 1, "no auto-mirror forward");
        assert_eq!(r.iter().unwrap().count(), 1, "no auto-mirror reverse");

        // walk_outgoing(memory) sees the entity.
        let outs_m = walk_outgoing(&rtxn, memory, None).unwrap();
        assert_eq!(outs_m.len(), 1);
        assert_eq!(outs_m[0].1, entity);
        // walk_outgoing(entity) sees nothing — the mention does not
        // flow back from the entity side.
        let outs_e = walk_outgoing(&rtxn, entity, None).unwrap();
        assert!(outs_e.is_empty(), "entity should have no outgoing Mention");
        // walk_incoming(entity) sees the memory (reverse index).
        let ins_e = walk_incoming(&rtxn, entity, None).unwrap();
        assert_eq!(ins_e.len(), 1);
        assert_eq!(ins_e[0].1, memory);
        // walk_incoming(memory) sees nothing — no one mentions a memory.
        let ins_m = walk_incoming(&rtxn, memory, None).unwrap();
        assert!(
            ins_m.is_empty(),
            "memory should have no incoming Mention edges from auto-mirror"
        );
    }

    /// All eight `Builtin` kinds round-trip codec-only (no DB).
    /// Catches a future `EdgeKind` renumbering / bit-pattern bug
    /// even when the higher-level link/walk tests don't exercise
    /// every kind.
    #[test]
    fn all_builtin_kinds_roundtrip_through_codec() {
        for k in [
            EdgeKind::Caused,
            EdgeKind::FollowedBy,
            EdgeKind::DerivedFrom,
            EdgeKind::SimilarTo,
            EdgeKind::Contradicts,
            EdgeKind::Supports,
            EdgeKind::References,
            EdgeKind::PartOf,
        ] {
            for disamb in [zero_disambiguator(), [0xFFu8; 16], {
                let mut b = [0u8; 16];
                b[0] = 0xAB;
                b[15] = 0xCD;
                b
            }] {
                let key = EdgeKey {
                    from: mem_node(1),
                    kind: EdgeKindRef::Builtin(k),
                    to: mem_node(2),
                    disambiguator: disamb,
                };
                let bytes = key.encode();
                assert_eq!(EdgeKey::decode(&bytes).unwrap(), key, "{k:?}/{disamb:?}");
            }
        }
    }
}
