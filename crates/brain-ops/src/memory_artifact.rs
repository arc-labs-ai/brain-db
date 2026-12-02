//! Durable per-memory write-artifact bundle.
//!
//! A memory's write produces derived artifacts across several stages — the
//! embedding vector (sync), the stored metadata row (sync), the typed-graph
//! rows (async extractor), the derived `SimilarTo` / `FollowedBy` edges
//! (async auto_edge / temporal_edge), the analyzed lexical terms (async
//! text-indexer), and the hypothetical questions (async HyPE). Only the
//! vector's *embedding* and the graph/edge *rows* survive in their native
//! tables; the analyzed terms and the HyPE question text are otherwise
//! discarded once indexed/embedded. This module keeps a friendly,
//! denormalized copy of that set in one redb table (`MEMORY_ARTIFACTS`,
//! value = JSON of [`EncodeStageArtifact`]) so `MEMORY_INSPECT` can show any
//! memory's full write story later, not just the one just written via the
//! live ENCODE trace.
//!
//! ## The embedding is not in the bundle
//!
//! The one stage output the bundle does *not* carry is the embedding. The
//! vector's home is `MEMORY_VECTORS_TABLE` — a **sealed payload** whose
//! plaintext is a flat little-endian `f32` run, read by id — and that is
//! where every consumer resolves it from ([`get_artifact_vector`], and
//! `MEMORY_INSPECT` when it assembles the view for a reader). Keeping a
//! second copy inside the bundle would mean the ack path serialising 1024
//! floats into JSON on every write, which cost more than the rest of the
//! bundle put together and bought no reader anything.
//!
//! ## A vector that will not open is not a vector that is absent
//!
//! The embedding is sealed under the same key as the memory's text, so a
//! destroyed subject key makes it unreadable — which is §9a's guarantee, not
//! a fault. Every reader here therefore answers in three states, never two:
//! `Ok(Some(v))`, `Ok(None)` for a memory with no stored vector, and `Err`
//! for a row that is present and will not open. Collapsing the last two is
//! how a sealed class comes to read as an absent one, and the callers that
//! can only return an `Option` log the downgrade rather than swallowing it.
//!
//! ## Incremental population, no lost update
//!
//! The bundle is built up by several producers at different times:
//! - **sync** (apply, on the ack txn): the record + analyzed terms,
//!   piggybacked on the memory-row write so it costs no extra transaction on
//!   the ack path.
//! - **async** (background workers, off the ack path): the extractor merges
//!   the graph, `auto_edge` / `temporal_edge` merge the derived edges, HyPE
//!   merges the generated questions.
//!
//! Every async producer uses [`merge_memory_artifact`] — a read-modify-write
//! inside a single redb write txn. redb's exclusive write lock serializes
//! concurrent producers on the shard, so a later merge never clobbers an
//! earlier one's fields; each touches only its own portion of the bundle. The
//! extractor and the two edge workers additionally share one field (`graph`)
//! rather than each getting their own — see [`merge_edge_links`] for how they
//! avoid clobbering each other there. The sync producer is the exception: it
//! writes the row outright, because it runs under a freshly reserved memory id
//! where no bundle can exist yet (see [`put_sync_artifact`]).

use brain_core::MemoryId;
use brain_metadata::tables::memory_payload::{self, MemoryKeying};
use brain_metadata::{MetadataDb, SubjectDataKeys};
use brain_protocol::envelope::response::{
    EncodeGraphEdge, EncodeGraphNode, EncodeStageArtifact, EncodeStageGraph,
    EncodeStageKeywordField, EncodeStageRecord,
};
use redb::{ReadTransaction, WriteTransaction};

use crate::apply::{RedbFault, StorageFault};

/// Failures while persisting or reading a memory's durable artifact bundle.
///
/// Each redb-backed variant carries the value redb returned rather than its
/// rendered text, so a caller can classify the failure for retry through
/// [`RedbFault`] instead of parsing a message. `context` names the table and
/// the operation that produced it ("open memory_artifacts", "vector write"),
/// which is what an operator reads in a log.
#[derive(Debug, thiserror::Error)]
pub enum ArtifactError {
    #[error("{context}: {source}")]
    Table {
        context: &'static str,
        #[source]
        source: redb::TableError,
    },
    #[error("{context}: {source}")]
    Storage {
        context: &'static str,
        #[source]
        source: redb::StorageError,
    },
    #[error("{context}: {source}")]
    Transaction {
        context: &'static str,
        #[source]
        source: redb::TransactionError,
    },
    #[error("{context}: {source}")]
    Commit {
        context: &'static str,
        #[source]
        source: redb::CommitError,
    },
    #[error("{context}: {source}")]
    Serialize {
        context: &'static str,
        #[source]
        source: serde_json::Error,
    },
    #[error("graph enrichment: {0}")]
    Enrichment(String),
    /// The bundle could not be sealed or opened. Coarse by design (**I5**): a
    /// destroyed subject key, a tampered row and a payload bound to another
    /// row are one value to a caller.
    #[error("artifact payload: {0}")]
    Payload(String),
}

impl RedbFault for ArtifactError {
    fn storage_fault(&self) -> StorageFault {
        match self {
            Self::Table { source, .. } => source.storage_fault(),
            Self::Storage { source, .. } => source.storage_fault(),
            Self::Transaction { source, .. } => source.storage_fault(),
            Self::Commit { source, .. } => source.storage_fault(),
            // This bundle is owned by the engine; a value that cannot be
            // serialized fails identically on every attempt and indicates a
            // deterministic implementation defect.
            Self::Serialize { .. } => StorageFault::Misuse,
            // The enrichment reader's taxonomy is not visible here, so an
            // unclassified failure remains retryable rather than abandoning
            // durable work on a potentially transient cause.
            Self::Enrichment(_) => StorageFault::Transient,
            // A key that is absent or destroyed answers the same way on every
            // retry, and a retry that eventually "succeeded" would mean the
            // payload landed in the clear. Misuse, so the work is abandoned
            // rather than looped.
            Self::Payload(_) => StorageFault::Misuse,
        }
    }
}

/// Edge kinds the extractor stage owns. It always recomputes the *full*
/// current committed entity/statement/relation graph on every call (via
/// [`crate::handlers::graph_enrichment::fetch_enrichment_for`]), so its merge fully
/// replaces edges of these kinds — but must leave edges of every other kind
/// (the `auto_edge` / `temporal_edge` derived edges, which share the same
/// bundle field) untouched.
const EXTRACTOR_EDGE_KINDS: [&str; 2] = ["statement", "relation"];

/// Read-modify-write one memory's artifact bundle inside `wtxn`. Reads the
/// current bundle (default when absent), applies `f`, writes it back. Commits
/// atomically with whatever else the caller's txn is doing; concurrent
/// producers are serialized by redb's write lock, so no field is lost.
///
/// The embedding is NOT part of the stored bundle. `MEMORY_VECTORS_TABLE`
/// holds it, [`get_artifact_vector`] reads it from there, and the wire type's
/// `vector` field is hydrated at read time. `f` may set that field — it is the
/// same struct the wire uses — so this clears it before writing rather than
/// persisting a copy that no reader would ever consult. A caller that wants to
/// store an embedding wants [`put_sync_artifact`].
pub fn merge_memory_artifact<F>(
    wtxn: &WriteTransaction,
    keys: Option<&dyn SubjectDataKeys>,
    memory_id: [u8; 16],
    f: F,
) -> Result<(), ArtifactError>
where
    F: FnOnce(&mut EncodeStageArtifact),
{
    let id = MemoryId::from_be_bytes(memory_id);
    // The whole bundle is opened and re-sealed, because a ciphertext has no
    // field to rewrite in place. A bundle that exists and does not open
    // refuses the merge rather than being replaced by one built from a
    // default — a destroyed subject key must not look like a memory that had
    // produced no artifacts.
    let opened = memory_payload::open_artifacts_in_write(wtxn, keys, id)
        .map_err(|e| ArtifactError::Payload(e.to_string()))?;
    let mut bundle: EncodeStageArtifact = opened
        .and_then(|b| serde_json::from_slice::<EncodeStageArtifact>(&b).ok())
        .unwrap_or_default();
    f(&mut bundle);
    // Structural, not documented-and-hoped-for: whatever `f` did, the stored
    // bundle carries no embedding. A vector set here would be silently
    // unreadable, which is a far worse failure than refusing to keep it.
    bundle.vector.clear();
    prune_dangling_edges(&mut bundle);
    let json = serde_json::to_string(&bundle).map_err(|source| ArtifactError::Serialize {
        context: "artifact serialize",
        source,
    })?;
    memory_payload::put_artifacts_self_scoped(wtxn, keys, id, json.as_bytes())
        .map_err(|e| ArtifactError::Payload(e.to_string()))?;
    Ok(())
}

/// Delete a memory's artifact bundle, stored vector, and vector pointer in
/// the caller's transaction (FORGET cascade). Missing entries are no-ops.
///
/// Removing the pointer leaves the row's sealed vector bytes in its frame
/// until compaction rewrites it. Erasure guarantees key destruction, not
/// overwriting those bytes.
pub fn delete_memory_artifact(
    wtxn: &WriteTransaction,
    memory_id: [u8; 16],
) -> Result<(), ArtifactError> {
    let id = MemoryId::from_be_bytes(memory_id);
    memory_payload::remove_artifacts(wtxn, id)
        .map_err(|e| ArtifactError::Payload(e.to_string()))?;
    memory_payload::remove_vector(wtxn, id).map_err(|e| ArtifactError::Payload(e.to_string()))?;
    brain_metadata::memory_vector_pointer_remove(wtxn, id)
        .map_err(|e| ArtifactError::Payload(e.to_string()))?;
    Ok(())
}

/// Encode an embedding as the flat little-endian `f32` byte run the
/// `memory_vectors` table stores.
fn vector_to_le_bytes(vector: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vector.len() * 4);
    for f in vector {
        bytes.extend_from_slice(&f.to_le_bytes());
    }
    bytes
}

/// Seal and store one memory's embedding.
///
/// `MEMORY_VECTORS_TABLE` is the embedding's only durable home, resolved by
/// [`get_artifact_vector`] with a single point lookup, open and decode. The
/// artifact bundle does not carry one, so this is the function that makes a
/// memory's vector readable; writing the field on the bundle instead stores
/// something no reader consults.
///
/// The key comes from `keying`, which the caller read off the memory row:
/// the row's subject column is what decides whether the vector is sealed
/// under a subject data key or under the space-level payload key, and a
/// writer that chose for itself would be choosing which erasure reaches the
/// embedding.
///
/// # Errors
/// [`ArtifactError::Payload`] when the vector cannot be sealed — an absent or
/// destroyed key. A vector that cannot be sealed is refused, never written in
/// the clear.
pub fn put_memory_vector(
    wtxn: &WriteTransaction,
    keys: Option<&dyn SubjectDataKeys>,
    keying: &MemoryKeying,
    memory_id: [u8; 16],
    vector: &[f32],
) -> Result<(), ArtifactError> {
    memory_payload::put_vector_keyed(
        wtxn,
        keys,
        keying,
        MemoryId::from_be_bytes(memory_id),
        &vector_to_le_bytes(vector),
    )
    .map_err(|e| ArtifactError::Payload(e.to_string()))
}

/// Write the **sync** stage outputs inside the apply write txn: the embedding
/// into the by-id vector table, and the record + analyzed keyword terms into
/// the artifact bundle. Called from
/// [`crate::apply::memory::apply_upsert_memory`] so both commit atomically
/// with the memory row at zero extra transaction cost on the ack path. The
/// async producers fill the rest of the bundle (graph / hype) later via
/// [`merge_memory_artifact`].
///
/// This is the ack path, so it does the minimum redb work that preserves the
/// information: one insert per table, no read of either.
pub fn put_sync_artifact(
    wtxn: &WriteTransaction,
    keys: Option<&dyn SubjectDataKeys>,
    keying: &MemoryKeying,
    memory_id: [u8; 16],
    vector: Vec<f32>,
    record: EncodeStageRecord,
    keyword_fields: Vec<EncodeStageKeywordField>,
) -> Result<(), ArtifactError> {
    put_memory_vector(wtxn, keys, keying, memory_id, &vector)?;
    // Written whole rather than merged. Every producer of a `UpsertMemory`
    // phase reserves a fresh memory id first, so at apply time this id has no
    // bundle and no async producer has run against it — a read-modify-write
    // here would read `None` and merge nothing, on every single write.
    let bundle = EncodeStageArtifact {
        record: Some(record),
        keyword_fields,
        ..Default::default()
    };
    let json = serde_json::to_string(&bundle).map_err(|source| ArtifactError::Serialize {
        context: "artifact serialize",
        source,
    })?;
    memory_payload::put_artifacts_keyed(
        wtxn,
        keys,
        keying,
        MemoryId::from_be_bytes(memory_id),
        json.as_bytes(),
    )
    .map_err(|e| ArtifactError::Payload(e.to_string()))?;
    Ok(())
}

/// Analyze `text` into the exact lexical terms the `memory_text` index will
/// match on, using the same [`build_analyzer`](brain_index::build_analyzer)
/// the shard registers on that index — so the inspection view shows the real
/// analyzed tokens (lowercased, stemmed), not a re-tokenized approximation.
/// Deduplicated in first-seen order. Empty text yields no field.
#[must_use]
pub fn analyze_memory_keywords(text: &str) -> Vec<EncodeStageKeywordField> {
    use tantivy::tokenizer::TokenStream;

    let mut analyzer = brain_index::build_analyzer();
    let mut stream = analyzer.token_stream(text);
    let mut seen = std::collections::HashSet::new();
    let mut terms: Vec<String> = Vec::new();
    while stream.advance() {
        let t = &stream.token().text;
        if seen.insert(t.clone()) {
            terms.push(t.clone());
        }
    }
    if terms.is_empty() {
        return Vec::new();
    }
    vec![EncodeStageKeywordField {
        field: "memory_text".to_string(),
        terms,
    }]
}

/// Merge the generated hypothetical questions produced by the HyPE worker.
/// Opens its own write txn (HyPE runs off the ack path).
pub fn merge_hype_questions(
    metadata: &MetadataDb,
    memory_id: MemoryId,
    questions: Vec<String>,
) -> Result<(), ArtifactError> {
    let wtxn = metadata
        .write_txn()
        .map_err(|source| ArtifactError::Transaction {
            context: "hype merge write_txn",
            source,
        })?;
    merge_memory_artifact(
        &wtxn,
        metadata.subject_keys(),
        memory_id.to_be_bytes(),
        |bundle| {
            bundle.hype_questions = questions;
        },
    )?;
    wtxn.commit().map_err(|source| ArtifactError::Commit {
        context: "hype merge commit",
        source,
    })?;
    Ok(())
}

/// Assemble the typed-graph portion of the bundle by reading back the
/// committed graph for `memory_id`, then merge it in. Called by the extractor
/// worker **after** its graph commit, so the read sees the entities /
/// statements / relations it just wrote. Uses the same enrichment resolver
/// RECALL uses, so the content is real (canonical names, predicates,
/// confidences) rather than raw counts. Derives the memory's `(namespace,
/// space)` scope from its own row so the enrichment stays tenant-scoped.
///
/// Best-effort: a read or merge failure returns `Err` for the caller to log,
/// never blocks the durable graph write (which already committed).
///
/// Returns the number of graph edges skipped because an entity endpoint did
/// not resolve to a node — they are never persisted against the nil id; the
/// caller counts them.
pub fn merge_graph_from_committed(
    metadata: &MetadataDb,
    memory_id: MemoryId,
) -> Result<usize, ArtifactError> {
    let (graph, unresolved) = {
        let rtxn = metadata
            .read_txn()
            .map_err(|source| ArtifactError::Transaction {
                context: "graph merge read_txn",
                source,
            })?;
        let Some(scope) = memory_scope(&rtxn, memory_id)? else {
            // Memory row gone (e.g. hard-forgotten between commit and merge):
            // nothing to enrich, and the bundle was purged with the row.
            return Ok(0);
        };
        let keys = metadata
            .entity_keys()
            .map_err(|e| ArtifactError::Enrichment(e.to_string()))?;
        let enr = crate::handlers::graph_enrichment::fetch_enrichment_for(
            &[memory_id],
            scope,
            None,
            &rtxn,
            keys,
        )
        .map_err(|e| ArtifactError::Enrichment(e.to_string()))?;
        enrichment_to_graph_counted(enr.into_iter().next())
    };

    let wtxn = metadata
        .write_txn()
        .map_err(|source| ArtifactError::Transaction {
            context: "graph merge write_txn",
            source,
        })?;
    merge_memory_artifact(
        &wtxn,
        metadata.subject_keys(),
        memory_id.to_be_bytes(),
        |bundle| {
            let existing = bundle.graph.take().unwrap_or_default();
            bundle.graph = Some(replace_owned_edges(
                existing,
                &EXTRACTOR_EDGE_KINDS,
                graph.nodes,
                graph.edges,
            ));
        },
    )?;
    wtxn.commit().map_err(|source| ArtifactError::Commit {
        context: "graph merge commit",
        source,
    })?;
    Ok(unresolved)
}

/// Merge derived memory↔memory edges (`SimilarTo` from `auto_edge`,
/// `FollowedBy` from `temporal_edge`) into the bundle's shared `graph`
/// field, resolving each linked memory's text into a `"memory"`-kind
/// [`EncodeGraphNode`] so the bundle is self-contained (matching how
/// [`merge_graph_from_committed`] resolves canonical entity names inline
/// rather than deferring to a later read-time enrichment call). `memory_id`
/// is the memory this bundle belongs to (the source for `auto_edge`, the
/// successor for `temporal_edge`); `links` are `(from, to, weight)`
/// triples oriented to match the real edge direction the cycle wrote, and
/// `edge_kind` is `"similar_to"` or `"followed_by"`.
///
/// Unlike `merge_graph_from_committed` (which recomputes and replaces the
/// *entire* entity/statement/relation graph on every call, since it always
/// re-reads the full committed set), an `auto_edge`/`temporal_edge` cycle
/// only ever sees one cycle's worth of new links — a memory's out-edge
/// budget accumulates across many cycles — so this merge **appends**
/// rather than replaces, deduping on `(source, target, kind)` so a retried
/// cycle (or a repeated merge call for the same edge) doesn't grow the
/// bundle without bound. Edges of every other kind are always left
/// untouched.
///
/// Best-effort like its siblings: opens its own read+write txn pair (these
/// workers run off the ack path); a failure here never blocks the edge
/// write itself, which already committed via `submit(Write)`. A no-op
/// (`Ok(())`, no txn opened) when `links` is empty.
pub fn merge_edge_links(
    metadata: &MetadataDb,
    memory_id: MemoryId,
    edge_kind: &str,
    links: &[(MemoryId, MemoryId, f32)],
) -> Result<(), ArtifactError> {
    if links.is_empty() {
        return Ok(());
    }

    let (nodes, edges) = {
        let rtxn = metadata
            .read_txn()
            .map_err(|source| ArtifactError::Transaction {
                context: "edge merge read_txn",
                source,
            })?;
        // Self-scoped, like `merge_graph_from_committed`: an edge cycle runs
        // post-commit across every namespace store and holds no caller scope,
        // so the memory row is the authority on the scope its text is sealed
        // under. A memory this store does not own is a `NoRow` refusal, which
        // is what makes "try each store until one succeeds" correct.
        let Some(scope) = memory_scope(&rtxn, memory_id)? else {
            return Ok(());
        };
        let texts = brain_metadata::TextReader::open(&rtxn, metadata.subject_keys(), scope)
            .map_err(|e| ArtifactError::Payload(e.to_string()))?;

        let mut seen: std::collections::HashSet<[u8; 16]> = std::collections::HashSet::new();
        let mut nodes = Vec::new();
        for (from, to, _weight) in links {
            for id in [*from, *to] {
                let key = id.to_be_bytes();
                if seen.insert(key) {
                    // A node whose text does not open refuses the merge: a
                    // blank display name would put an erased subject's node
                    // in the bundle looking like a memory with no text.
                    let name = texts
                        .get_string(id)
                        .map_err(|e| ArtifactError::Payload(e.to_string()))?
                        .map(|s| memory_text_preview(&s));
                    nodes.push(EncodeGraphNode {
                        id: key,
                        name,
                        kind: "memory".to_string(),
                        type_qname: String::new(),
                    });
                }
            }
        }
        let edges: Vec<EncodeGraphEdge> = links
            .iter()
            .map(|(from, to, weight)| EncodeGraphEdge {
                source: from.to_be_bytes(),
                target: to.to_be_bytes(),
                predicate: edge_kind.to_string(),
                kind: edge_kind.to_string(),
                confidence: *weight,
                // A derived similarity / adjacency edge records no event.
                event_at_unix_nanos: None,
            })
            .collect();
        (nodes, edges)
    };

    let wtxn = metadata
        .write_txn()
        .map_err(|source| ArtifactError::Transaction {
            context: "edge merge write_txn",
            source,
        })?;
    merge_memory_artifact(
        &wtxn,
        metadata.subject_keys(),
        memory_id.to_be_bytes(),
        |bundle| {
            let existing = bundle.graph.take().unwrap_or_default();
            bundle.graph = Some(append_owned_edges(existing, nodes, edges));
        },
    )?;
    wtxn.commit().map_err(|source| ArtifactError::Commit {
        context: "edge merge commit",
        source,
    })?;
    Ok(())
}

/// Replace every edge whose `kind` is in `owned_kinds` with `new_edges`,
/// leaving edges of every other kind untouched. Nodes are unioned, deduped
/// by id (first write wins — a node's display name shouldn't change
/// depending on which producer happened to add it first).
fn replace_owned_edges(
    mut graph: EncodeStageGraph,
    owned_kinds: &[&str],
    new_nodes: Vec<EncodeGraphNode>,
    new_edges: Vec<EncodeGraphEdge>,
) -> EncodeStageGraph {
    graph
        .edges
        .retain(|e| !owned_kinds.contains(&e.kind.as_str()));
    for node in new_nodes {
        if !graph.nodes.iter().any(|n| n.id == node.id) {
            graph.nodes.push(node);
        }
    }
    graph.edges.extend(new_edges);
    graph
}

/// Append `new_edges` to `graph`, deduping against edges already present
/// with the same `(source, target, kind)` triple. Never removes anything —
/// safe to call incrementally across many worker cycles. Nodes are unioned,
/// deduped by id.
fn append_owned_edges(
    mut graph: EncodeStageGraph,
    new_nodes: Vec<EncodeGraphNode>,
    new_edges: Vec<EncodeGraphEdge>,
) -> EncodeStageGraph {
    for node in new_nodes {
        if !graph.nodes.iter().any(|n| n.id == node.id) {
            graph.nodes.push(node);
        }
    }
    for edge in new_edges {
        let dup = graph
            .edges
            .iter()
            .any(|e| e.source == edge.source && e.target == edge.target && e.kind == edge.kind);
        if !dup {
            graph.edges.push(edge);
        }
    }
    graph
}

/// Truncate a memory's text to a short preview for a graph-node label — the
/// bundle need not carry the linked memory's entire (possibly long) text,
/// just enough to identify it in a renderer. Truncates on a char boundary.
fn memory_text_preview(text: &str) -> String {
    const MAX_PREVIEW_CHARS: usize = 160;
    if text.chars().count() <= MAX_PREVIEW_CHARS {
        return text.to_string();
    }
    let mut preview: String = text.chars().take(MAX_PREVIEW_CHARS).collect();
    preview.push('…');
    preview
}

/// Read a memory's durable write-artifact bundle, if one exists. Used by the
/// traced ENCODE path to fold the durable keyword terms + HyPE questions + the
/// settled graph back into the live trace, so `trace = true` returns the same
/// complete picture `MEMORY_INSPECT` would (at the cost of waiting for the
/// async producers — the caller polls this until the bundle is complete).
pub fn read_memory_artifact(
    metadata: &MetadataDb,
    scope: brain_metadata::RowScope,
    memory_id: MemoryId,
) -> Result<Option<EncodeStageArtifact>, ArtifactError> {
    let rtxn = metadata
        .read_txn()
        .map_err(|source| ArtifactError::Transaction {
            context: "artifact read_txn",
            source,
        })?;
    let artifacts = brain_metadata::ArtifactReader::open(&rtxn, metadata.subject_keys(), scope)
        .map_err(|e| ArtifactError::Payload(e.to_string()))?;
    Ok(artifacts
        .get(memory_id)
        .map_err(|e| ArtifactError::Payload(e.to_string()))?
        .and_then(|b| serde_json::from_slice::<EncodeStageArtifact>(&b).ok()))
}

/// Whether this memory's bundle still holds extractor-owned graph edges
/// (`statement` / `relation`).
///
/// Exists for one caller: the extractor's post-commit merge gate. That gate
/// skips the merge when extraction produced nothing, which is right for a
/// memory that never had a graph — but wrong for a RE-extraction, where the
/// bundle holds the PREVIOUS run's edges and "produced nothing" is exactly
/// the case that must clear them. Without this check a memory whose
/// re-extraction fails keeps serving its stale graph to `MEMORY_INSPECT`
/// forever, and re-running extraction can never repair it.
///
/// Read-only and cheap: one point lookup on the bundle, taken only on the
/// zero-count path, so the common "nothing extracted, nothing there before"
/// case still costs no write txn.
#[must_use]
pub fn artifact_holds_extractor_graph(metadata: &MetadataDb, memory_id: MemoryId) -> bool {
    // Self-scoped, like `merge_graph_from_committed`: the gate runs
    // post-commit inside the extractor, which holds no caller scope, and the
    // memory row is the authority on the scope its bundle is sealed under.
    let scope = match metadata.read_txn() {
        Ok(rtxn) => match memory_scope(&rtxn, memory_id) {
            Ok(Some(s)) => s,
            _ => return false,
        },
        Err(_) => return false,
    };
    match read_memory_artifact(metadata, scope, memory_id) {
        Ok(Some(bundle)) => bundle.graph.is_some_and(|g| {
            g.edges
                .iter()
                .any(|e| EXTRACTOR_EDGE_KINDS.contains(&e.kind.as_str()))
        }),
        // Absent bundle → nothing to clear. A read error is reported as
        // "nothing there": the merge is best-effort and the caller logs, so
        // guessing `true` would only add a doomed write txn.
        _ => false,
    }
}

/// Read one memory's stored write-time embedding by id, under a
/// caller-provided read txn.
///
/// This is the LIVE by-id vector store, written on the ENCODE ack path by
/// [`put_sync_artifact`] — unlike the memory-mapped arena (populated only by
/// WAL recovery on shard restart, and whose per-vector accessor has no
/// production caller), it is present for a memory encoded in the current run.
/// Consumers needing a memory's vector by id (single-space brute-force
/// recall, consolidation clustering, rebuild sources) must resolve it here,
/// not from the arena.
///
/// Three answers, not two. `Ok(None)` means this memory has **no stored
/// vector** — no memory row, or a row that never produced one. An `Err` means
/// a vector row is **there and did not open**, which is what §9a's guarantee
/// looks like from a reader: the subject's key is gone. A caller that maps the
/// second onto the first makes a sealed embedding indistinguishable from an
/// absent one.
///
/// # Errors
/// [`ArtifactError::Payload`] when the stored vector will not open, or opens
/// to something that is not `VECTOR_DIM` little-endian `f32`s — which, after a
/// successful AEAD open, is storage corruption and not a key problem.
pub fn get_artifact_vector(
    rtxn: &ReadTransaction,
    keys: Option<&dyn SubjectDataKeys>,
    memory_id: [u8; 16],
) -> Result<Option<[f32; brain_embed::VECTOR_DIM]>, ArtifactError> {
    use brain_metadata::tables::memory::MEMORIES_TABLE;
    let memories = rtxn
        .open_table(MEMORIES_TABLE)
        .map_err(|source| ArtifactError::Table {
            context: "open memories",
            source,
        })?;
    let Some(row) = memories
        .get(&memory_id)
        .map_err(|source| ArtifactError::Storage {
            context: "memory row read",
            source,
        })?
    else {
        // No memory row: the vector row dies with it, so there is nothing
        // here to be unreadable.
        return Ok(None);
    };
    get_artifact_vector_of_row(rtxn, keys, &row.value())
}

/// Decode an opened vector payload: `VECTOR_DIM` little-endian `f32`s.
///
/// Split out from the readers so a lane that resolves many vectors under one
/// read transaction can hold ONE [`brain_metadata::VectorReader`] open and
/// decode through this, instead of paying three redb table opens per
/// candidate. The single-space scan resolves up to
/// `SPACE_BRUTEFORCE_MAX` vectors per query, so that difference is on the
/// hottest read path there is.
///
/// # Errors
/// [`ArtifactError::Payload`] when the opened bytes are not `VECTOR_DIM`
/// little-endian `f32`s — which, after a successful AEAD open, is storage
/// corruption and not a key problem.
pub fn decode_vector(bytes: &[u8]) -> Result<[f32; brain_embed::VECTOR_DIM], ArtifactError> {
    if bytes.len() != brain_embed::VECTOR_DIM * 4 {
        return Err(ArtifactError::Payload(format!(
            "stored vector is {} bytes, not {}",
            bytes.len(),
            brain_embed::VECTOR_DIM * 4
        )));
    }
    let mut v = [0.0_f32; brain_embed::VECTOR_DIM];
    for (slot, chunk) in v.iter_mut().zip(bytes.as_chunks::<4>().0.iter()) {
        *slot = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    Ok(v)
}

/// [`get_artifact_vector`] against a memory row the caller already holds.
///
/// For a sweep that walks `MEMORIES_TABLE` — an index rebuild, a
/// consolidation pass — which has the row in hand and would otherwise pay a
/// second point lookup for it. The keying comes from the row's own scope,
/// which is what the associated data binds.
///
/// # Errors
/// As [`get_artifact_vector`].
pub fn get_artifact_vector_of_row(
    rtxn: &ReadTransaction,
    keys: Option<&dyn SubjectDataKeys>,
    row: &brain_metadata::tables::memory::MemoryMetadata,
) -> Result<Option<[f32; brain_embed::VECTOR_DIM]>, ArtifactError> {
    let scope = brain_metadata::RowScope::from_bytes(row.namespace_id, row.space_id_bytes);
    let reader = brain_metadata::VectorReader::open(rtxn, keys, scope)
        .map_err(|e| ArtifactError::Payload(e.to_string()))?;
    let Some(bytes) = reader
        .get_of_row(row)
        .map_err(|e| ArtifactError::Payload(e.to_string()))?
    else {
        return Ok(None);
    };
    decode_vector(&bytes).map(Some)
}

/// Read a memory's `(namespace, space)` scope from its metadata row.
/// `None` when the row is absent (forgotten / never existed).
fn memory_scope(
    rtxn: &redb::ReadTransaction,
    memory_id: MemoryId,
) -> Result<Option<brain_metadata::RowScope>, ArtifactError> {
    use brain_metadata::tables::memory::MEMORIES_TABLE;
    let table = rtxn
        .open_table(MEMORIES_TABLE)
        .map_err(|source| ArtifactError::Table {
            context: "open memories",
            source,
        })?;
    Ok(table
        .get(&memory_id.to_be_bytes())
        .map_err(|source| ArtifactError::Storage {
            context: "memory read",
            source,
        })?
        .map(|g| {
            let m = g.value();
            brain_metadata::RowScope::from_bytes(m.namespace_id, m.space_id_bytes)
        }))
}

/// Deterministic synthetic node id for a literal-object statement edge:
/// `blake3("encode_graph_literal:" || source_entity_id || predicate ||
/// literal_text)` truncated to the leading 16 bytes. The same fact —
/// same subject, predicate, and literal text — always hashes to the same
/// id, so inspecting the same write's graph twice (or the same literal
/// value appearing on more than one statement in one write) converges on
/// one node rather than minting a fresh one each time.
///
/// Shared by both graph renderers — the live ENCODE trace
/// (`encode_artifacts_to_graph`) and the durable bundle
/// ([`enrichment_to_graph`]) — so one fact carries one literal node id no
/// matter which path surfaced it.
pub(crate) fn literal_node_id(source: &[u8; 16], predicate: &str, literal_text: &str) -> [u8; 16] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"encode_graph_literal:");
    hasher.update(source);
    hasher.update(b"\0");
    hasher.update(predicate.as_bytes());
    hasher.update(b"\0");
    hasher.update(literal_text.as_bytes());
    let digest = hasher.finalize();
    let mut id = [0u8; 16];
    id.copy_from_slice(&digest.as_bytes()[..16]);
    id
}

/// Convert one memory's [`GraphEnrichment`](brain_protocol::envelope::response::GraphEnrichment)
/// into the bundle's [`EncodeStageGraph`]. Entities become nodes (they carry
/// ids); statement objects and relation endpoints are matched back to those
/// node ids by canonical name so edges reference real nodes when possible. A
/// statement object the enrichment didn't surface as an entity is a literal
/// value (e.g. "favorite color is **blue**") — it gets a synthetic
/// `"literal"` node (deduped by id within this call) carrying the real text,
/// so the bundle's edge points at a real node instead of the all-zero
/// placeholder.
///
/// An edge whose entity endpoint does not resolve to a node (a statement
/// subject beyond the entity cap; a relation endpoint that is not an entity
/// this memory mentions — the enrichment walks ALL relations incident to a
/// mentioned entity, including ones another memory wrote, e.g. the space
/// self-entity's `works_at`) is SKIPPED, never emitted against the nil id:
/// a persisted edge to `00000000-…` is a dangling edge no reader can render.
/// Drop graph edges whose endpoints are not nodes of the bundle.
///
/// Enforced HERE, at the single write boundary, rather than in each producer:
/// every path that touches a bundle goes through `merge_memory_artifact`, so
/// the invariant "a persisted edge names two nodes of this bundle" holds no
/// matter which worker wrote last — and an old bundle is repaired the next
/// time anything touches it.
///
/// The producers already skip an edge they cannot resolve. What they cannot do
/// is fix a bundle written before they learned to: `merge_graph_from_committed`
/// only runs when extraction produced something, and extraction produces
/// nothing when a tier is down (no LLM key, say), so a re-extract of an
/// already-extracted memory leaves the old edges in place. On a real corpus
/// that surfaced in MEMORY_INSPECT as
/// `00000000-0000-0000-0000-000000000000 -brain:works_at-> Priya Sharma`:
/// a relation that reads correctly from the typed-graph tables and is
/// unrenderable here, because the reader has no node to name.
fn prune_dangling_edges(bundle: &mut EncodeStageArtifact) {
    let Some(graph) = bundle.graph.as_mut() else {
        return;
    };
    let known: std::collections::HashSet<[u8; 16]> = graph.nodes.iter().map(|n| n.id).collect();
    graph
        .edges
        .retain(|e| known.contains(&e.source) && known.contains(&e.target));
}

#[cfg(test)]
pub(crate) fn enrichment_to_graph(
    enr: Option<brain_protocol::envelope::response::GraphEnrichment>,
) -> EncodeStageGraph {
    enrichment_to_graph_counted(enr).0
}

/// [`enrichment_to_graph`] plus the number of edges skipped because an
/// entity endpoint did not resolve to a node.
pub(crate) fn enrichment_to_graph_counted(
    enr: Option<brain_protocol::envelope::response::GraphEnrichment>,
) -> (EncodeStageGraph, usize) {
    let Some(enr) = enr else {
        return (EncodeStageGraph::default(), 0);
    };
    let mut unresolved = 0usize;

    let mut nodes: Vec<EncodeGraphNode> = enr
        .entities
        .iter()
        .map(|e| EncodeGraphNode {
            id: e.id,
            name: e.name.clone(),
            kind: "entity".to_string(),
            type_qname: e.type_qname.clone(),
        })
        .collect();

    // Canonical-name → node id, for wiring edge endpoints back to nodes. Only
    // named entities are keyed: an unnamed one has no name to be found by, and
    // keying it under a stand-in would wire every unnamed endpoint to it.
    let id_by_name: std::collections::HashMap<&str, [u8; 16]> = enr
        .entities
        .iter()
        .filter_map(|e| e.name.as_deref().map(|name| (name, e.id)))
        .collect();
    let lookup = |name: Option<&str>| -> Option<[u8; 16]> { id_by_name.get(name?).copied() };

    let mut seen_literals: std::collections::HashSet<[u8; 16]> = std::collections::HashSet::new();
    let mut edges: Vec<EncodeGraphEdge> = Vec::new();
    // Statements (subject → object via predicate); a non-entity object is a
    // literal value and gets its own synthetic node.
    for s in &enr.statements {
        let Some(source) = lookup(s.subject_name.as_deref()) else {
            unresolved += 1;
            continue;
        };
        // Entity-ness comes from the statement, never from the label. A
        // literal whose text happens to equal an entity's canonical name is
        // still a literal: matching by name drew `clone_status =
        // "trello-clone-v7"` as an edge INTO the trello-clone-v7 entity,
        // showing a self-referential link the store never held. It also
        // picked arbitrarily between same-named entities.
        //
        // An entity object whose node is not in this enrichment gets one
        // minted from the id + label, rather than being left to dangle and
        // swept away by `prune_dangling_edges` — a rendering gap must not
        // silently delete a statement the store holds.
        // No name fallback: `None` means "not an entity", and falling back
        // to a name match would reinstate the exact bug — a literal whose
        // text equals an entity's name would resolve to that entity again.
        // There is no older-peer case to protect: this enrichment is built
        // in-process by `fetch_enrichment_for`, not read off the wire.
        let entity_target = s.object_entity_id;
        if let Some(id) = entity_target {
            if !nodes.iter().any(|n| n.id == id) {
                nodes.push(EncodeGraphNode {
                    id,
                    name: s.object_label.clone(),
                    kind: "entity".to_string(),
                    type_qname: String::new(),
                });
            }
        }
        let target = match entity_target {
            Some(id) => id,
            None => {
                // A literal always carries its label; one without is a
                // statement this enrichment cannot render.
                let Some(label) = s.object_label.as_deref() else {
                    unresolved += 1;
                    continue;
                };
                let lit_id = literal_node_id(&source, &s.predicate, label);
                if seen_literals.insert(lit_id) {
                    nodes.push(EncodeGraphNode {
                        id: lit_id,
                        name: s.object_label.clone(),
                        kind: "literal".to_string(),
                        type_qname: String::new(),
                    });
                }
                lit_id
            }
        };
        edges.push(EncodeGraphEdge {
            source,
            target,
            predicate: s.predicate.clone(),
            kind: "statement".to_string(),
            confidence: s.confidence,
            event_at_unix_nanos: s.event_at_unix_nanos,
        });
    }
    // Typed relations (from → to via relation-type predicate).
    for r in &enr.relations {
        let (Some(source), Some(target)) =
            (lookup(r.from_name.as_deref()), lookup(r.to_name.as_deref()))
        else {
            unresolved += 1;
            continue;
        };
        edges.push(EncodeGraphEdge {
            source,
            target,
            predicate: r.predicate.clone(),
            kind: "relation".to_string(),
            confidence: 1.0,
            // A typed relation row carries no event time of its own.
            event_at_unix_nanos: None,
        });
    }

    (EncodeStageGraph { nodes, edges }, unresolved)
}

/// Build the sync [`EncodeStageRecord`] from the fields in hand at apply time.
/// `lsn` is left `0` here — the durable log position isn't assigned until the
/// WAL append inside `submit`, and the live ENCODE trace carries the real lsn
/// on its `persist` stage. The record's other fields are authoritative.
#[must_use]
pub fn sync_record(
    memory_id: [u8; 16],
    kind_byte: u8,
    salience: f32,
    created_at_unix_nanos: u64,
    occurred_at_unix_nanos: u64,
    vector_dim: u32,
    text_len: u32,
) -> EncodeStageRecord {
    EncodeStageRecord {
        // The parameter is the redb key (big-endian bytes); the wire carries
        // the id itself.
        memory_id: u128::from_be_bytes(memory_id),
        kind: kind_byte,
        salience,
        created_at_unix_nanos,
        occurred_at_unix_nanos,
        vector_dim,
        text_len,
        lsn: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_metadata::tables::memory_artifacts::MEMORY_ARTIFACTS_TABLE;
    use brain_protocol::envelope::response::{
        EncodeStageArtifact, EnrichedEntity, EnrichedRelation, EnrichedStatement, GraphEnrichment,
    };
    use tempfile::TempDir;

    fn open_db() -> (TempDir, MetadataDb) {
        let dir = TempDir::new().unwrap();
        let db = MetadataDb::open(dir.path().join("meta.redb"))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(fixture_keys()));
        (dir, db)
    }

    fn fixture_keys() -> brain_metadata::InMemoryEntityKeys {
        brain_metadata::tables::entity_mention::fixture_entity_keys()
    }

    /// The memory row a bundle belongs to.
    ///
    /// A bundle is a payload under the memory's own subject's data key, so
    /// there is no bundle without a row to name that subject. Every fixture
    /// here therefore writes one first — which is the write path's own rule,
    /// not a test convenience.
    fn seed_row(wtxn: &WriteTransaction, id: [u8; 16], subject: Option<brain_metadata::SubjectId>) {
        use brain_metadata::tables::memory::{MemoryMetadata, MemorySubject, MEMORIES_TABLE};
        let mid = MemoryId::from_be_bytes(id);
        let row = MemoryMetadata::new_active(
            mid,
            brain_core::NamespaceId::SYSTEM,
            brain_core::SpaceId::from([0u8; 16]),
            brain_core::SessionId::from(0),
            mid.slot(),
            mid.version(),
            subject.map(|s| MemorySubject::new(s).expect("not the knowledge base")),
            brain_core::TrustTier::Observed,
            brain_core::MemoryKind::Episodic,
            [0u8; 16],
            0.5,
            0,
            1_000,
        );
        wtxn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(&id, row)
            .unwrap();
    }

    /// `seed_row` under the fixture subject, so the bundle is really sealed.
    fn seed_sealed_row(wtxn: &WriteTransaction, id: [u8; 16]) {
        seed_row(
            wtxn,
            id,
            Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
        );
    }

    fn keying_for(wtxn: &WriteTransaction, id: [u8; 16]) -> brain_metadata::MemoryKeying {
        brain_metadata::tables::memory_payload::keying_of_row_in_write(
            wtxn,
            MemoryId::from_be_bytes(id),
        )
        .unwrap()
    }

    fn read_bundle(db: &MetadataDb, id: [u8; 16]) -> Option<EncodeStageArtifact> {
        let rtxn = db.read_txn().unwrap();
        brain_metadata::ArtifactReader::open(
            &rtxn,
            db.subject_keys(),
            brain_metadata::RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0u8; 16]),
        )
        .unwrap()
        .get(MemoryId::from_be_bytes(id))
        .unwrap()
        .and_then(|b| serde_json::from_slice::<EncodeStageArtifact>(&b).ok())
    }

    /// The fail-open audit, artifact merge.
    ///
    /// `merge_memory_artifact` read the stored bundle with
    /// `.and_then(|g| serde_json::from_str(..).ok()).unwrap_or_default()`.
    /// With the bundle sealed, a destroyed subject key would have produced an
    /// `Err` the `.ok()` swallowed, the merge would have started from
    /// `EncodeStageArtifact::default()`, and the next write would have
    /// REPLACED an erased subject's ciphertext with a fresh bundle under a
    /// key that no longer exists — losing the only record that the row was
    /// ever sealed.
    #[test]
    fn a_bundle_that_does_not_open_refuses_the_merge_instead_of_starting_from_default() {
        let (_dir, mut db) = open_db();
        let id = [0x4Du8; 16];

        {
            let wtxn = db.write_txn().unwrap();
            seed_sealed_row(&wtxn, id);
            put_sync_artifact(
                &wtxn,
                Some(&fixture_keys()),
                &keying_for(&wtxn, id),
                id,
                vec![0.1],
                sync_record(id, 1, 0.5, 100, 0, 1, 4),
                vec![],
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        assert!(
            read_bundle(&db, id).is_some(),
            "a live key reads the bundle"
        );

        let mut erased = fixture_keys();
        erased.destroy_subject(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT);
        db.set_entity_keys(std::sync::Arc::new(erased));

        let erased_keys = {
            let mut k = fixture_keys();
            k.destroy_subject(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT);
            k
        };
        let wtxn = db.write_txn().unwrap();
        let err = merge_memory_artifact(&wtxn, Some(&erased_keys), id, |b| {
            b.hype_questions = vec!["this must not land".into()];
        })
        .expect_err("a bundle that will not open must refuse the merge");
        assert!(
            matches!(err, ArtifactError::Payload(_)),
            "the refusal is the payload's, not a storage fault: {err}"
        );
        drop(wtxn);

        // And nothing was overwritten: the ciphertext is still there, so the
        // row is still provably sealed under a destroyed key.
        let rtxn = db.read_txn().unwrap();
        assert!(
            matches!(
                rtxn.open_table(MEMORY_ARTIFACTS_TABLE)
                    .unwrap()
                    .get(&id)
                    .unwrap()
                    .expect("the row survives")
                    .value(),
                brain_metadata::MemoryPayload::Subject(_)
            ),
            "a refused merge leaves the original ciphertext in place"
        );
    }

    /// And the read side refuses too, rather than answering `Ok(None)` —
    /// which is the answer a memory that produced no bundle gives, and the
    /// one `MEMORY_INSPECT` renders as an empty-artifact success.
    #[test]
    fn read_memory_artifact_refuses_a_bundle_that_does_not_open() {
        let (_dir, mut db) = open_db();
        let id = [0x4Eu8; 16];
        let mid = MemoryId::from_be_bytes(id);
        let scope =
            brain_metadata::RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0u8; 16]);

        {
            let wtxn = db.write_txn().unwrap();
            seed_sealed_row(&wtxn, id);
            put_sync_artifact(
                &wtxn,
                Some(&fixture_keys()),
                &keying_for(&wtxn, id),
                id,
                vec![0.1],
                sync_record(id, 1, 0.5, 100, 0, 1, 4),
                vec![],
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        assert!(read_memory_artifact(&db, scope, mid).unwrap().is_some());

        let mut erased = fixture_keys();
        erased.destroy_subject(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT);
        db.set_entity_keys(std::sync::Arc::new(erased));

        let err = read_memory_artifact(&db, scope, mid)
            .expect_err("an unreadable bundle must refuse, not read as absent");
        assert!(matches!(err, ArtifactError::Payload(_)), "{err}");
    }

    /// The sync write splits its outputs between the two tables: the record
    /// and analyzed terms into the bundle, the embedding into the vector
    /// table — and the bundle carries no second copy of the embedding.
    #[test]
    fn sync_write_splits_vector_from_bundle() {
        let (_dir, db) = open_db();
        let id = [7u8; 16];
        let record = sync_record(id, 1, 0.5, 100, 0, brain_embed::VECTOR_DIM as u32, 12);
        let keywords = analyze_memory_keywords("The Quick Brown Fox");

        let mut vector = vec![0.0f32; brain_embed::VECTOR_DIM];
        vector[0] = 0.1;
        vector[1] = 0.2;
        vector[2] = 0.3;

        let wtxn = db.write_txn().unwrap();
        seed_sealed_row(&wtxn, id);
        put_sync_artifact(
            &wtxn,
            Some(&fixture_keys()),
            &keying_for(&wtxn, id),
            id,
            vector.clone(),
            record,
            keywords,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let b = read_bundle(&db, id).expect("bundle present");
        assert!(
            b.vector.is_empty(),
            "the bundle must not carry a copy of the embedding"
        );
        assert_eq!(b.record.as_ref().unwrap().kind, 1);
        assert_eq!(b.record.as_ref().unwrap().text_len, 12);
        assert_eq!(b.keyword_fields.len(), 1);
        assert!(!b.keyword_fields[0].terms.is_empty());

        // Every float survives, bit for bit, where readers look for it.
        let rtxn = db.read_txn().unwrap();
        let got = get_artifact_vector(&rtxn, db.subject_keys(), id)
            .expect("the vector opens")
            .expect("vector resolves");
        assert_eq!(got.as_slice(), vector.as_slice());
    }

    #[test]
    fn get_artifact_vector_opens_the_sealed_row_and_delete_clears_vector_and_pointer() {
        use brain_metadata::tables::memory_vector::MEMORY_VECTORS_TABLE;
        let (_dir, db) = open_db();
        let id = [9u8; 16];
        let mut vector = vec![0.0f32; brain_embed::VECTOR_DIM];
        vector[0] = 0.5;
        vector[brain_embed::VECTOR_DIM - 1] = -0.25;
        let record = sync_record(id, 0, 1.0, 1, 0, brain_embed::VECTOR_DIM as u32, 4);

        let wtxn = db.write_txn().unwrap();
        seed_sealed_row(&wtxn, id);
        put_sync_artifact(
            &wtxn,
            Some(&fixture_keys()),
            &keying_for(&wtxn, id),
            id,
            vector.clone(),
            record,
            Vec::new(),
        )
        .unwrap();
        let pointer =
            brain_metadata::VectorPointer::new(2, 4096, 0, brain_metadata::SealedUnder::Subject)
                .unwrap();
        brain_metadata::memory_vector_pointer_put(&wtxn, MemoryId::from_be_bytes(id), pointer)
            .unwrap();
        wtxn.commit().unwrap();

        // The stored row is a SEAL, not the little-endian run: the run is
        // the plaintext, and the plaintext is what has to be VECTOR_DIM * 4
        // bytes wide.
        {
            let rtxn = db.read_txn().unwrap();
            let vt = rtxn.open_table(MEMORY_VECTORS_TABLE).unwrap();
            let stored = vt.get(&id).unwrap().expect("vector row present").value();
            assert!(matches!(stored, brain_metadata::MemoryPayload::Subject(_)));
            assert_eq!(
                brain_metadata::memory_vector_pointer_get(&rtxn, MemoryId::from_be_bytes(id))
                    .unwrap(),
                Some(pointer),
            );
        }
        // ...and it opens to the exact floats that went in.
        {
            let rtxn = db.read_txn().unwrap();
            let v = get_artifact_vector(&rtxn, db.subject_keys(), id)
                .expect("the vector opens")
                .expect("vector resolves");
            assert!((v[0] - 0.5).abs() < f32::EPSILON);
            assert!((v[brain_embed::VECTOR_DIM - 1] + 0.25).abs() < f32::EPSILON);
        }
        // Deletion clears the bundle, stored vector, and vector pointer.
        let wtxn = db.write_txn().unwrap();
        delete_memory_artifact(&wtxn, id).unwrap();
        wtxn.commit().unwrap();
        {
            let rtxn = db.read_txn().unwrap();
            assert!(
                get_artifact_vector(&rtxn, db.subject_keys(), id)
                    .expect("the read does not fault")
                    .is_none(),
                "vector gone after delete"
            );
            let vt = rtxn.open_table(MEMORY_VECTORS_TABLE).unwrap();
            assert!(vt.get(&id).unwrap().is_none(), "row removed");
            assert!(
                brain_metadata::memory_vector_pointer_get(&rtxn, MemoryId::from_be_bytes(id))
                    .unwrap()
                    .is_none(),
                "vector pointer removed",
            );
        }
    }

    /// A vector that opens to something which is not the expected width is
    /// not an embedding — and it is not an ABSENT embedding either.
    ///
    /// This used to assert `None`, which put storage corruption and "this
    /// memory has no vector" in one answer. With the row sealed, the three
    /// states are distinct and the corrupt one is an `Err`: the AEAD opened,
    /// so the key is fine and what is wrong is the content.
    #[test]
    fn a_wrong_width_vector_is_an_error_and_not_an_absent_one() {
        let (_dir, db) = open_db();
        let id = [11u8; 16];

        let wtxn = db.write_txn().unwrap();
        seed_sealed_row(&wtxn, id);
        brain_metadata::tables::memory_payload::put_vector_self_scoped(
            &wtxn,
            Some(&fixture_keys()),
            MemoryId::from_be_bytes(id),
            &[0u8; 8],
        )
        .unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let err = get_artifact_vector(&rtxn, db.subject_keys(), id)
            .expect_err("a vector of the wrong width is reported, not read as absent");
        assert!(matches!(err, ArtifactError::Payload(_)), "{err}");
    }

    /// After a subject's key is destroyed, that memory's **vector** is
    /// unreadable — §14's ghost-vector row, closed.
    ///
    /// Asserted as the refusal from the reader, and separately as the row
    /// still being there: what is gone is the key, which is what reaches a
    /// snapshot and a backup without rewriting them.
    #[test]
    fn after_a_subjects_key_is_destroyed_that_memorys_vector_is_unreadable() {
        use brain_metadata::tables::memory_vector::MEMORY_VECTORS_TABLE;
        let (_dir, mut db) = open_db();
        let id = [0x5Eu8; 16];
        let mut vector = vec![0.0f32; brain_embed::VECTOR_DIM];
        vector[3] = 0.75;

        {
            let wtxn = db.write_txn().unwrap();
            seed_sealed_row(&wtxn, id);
            put_sync_artifact(
                &wtxn,
                Some(&fixture_keys()),
                &keying_for(&wtxn, id),
                id,
                vector.clone(),
                sync_record(id, 1, 0.5, 100, 0, brain_embed::VECTOR_DIM as u32, 4),
                vec![],
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        {
            let rtxn = db.read_txn().unwrap();
            assert_eq!(
                get_artifact_vector(&rtxn, db.subject_keys(), id)
                    .unwrap()
                    .unwrap()
                    .as_slice(),
                vector.as_slice(),
                "a live key reads its own subject's embedding"
            );
        }

        let mut erased = fixture_keys();
        erased.destroy_subject(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT);
        db.set_entity_keys(std::sync::Arc::new(erased));

        let rtxn = db.read_txn().unwrap();
        let err = get_artifact_vector(&rtxn, db.subject_keys(), id)
            .expect_err("a destroyed subject key must make that memory's vector unreadable");
        assert!(matches!(err, ArtifactError::Payload(_)), "{err}");
        assert!(
            rtxn.open_table(MEMORY_VECTORS_TABLE)
                .unwrap()
                .get(&id)
                .unwrap()
                .is_some(),
            "the row survives as ciphertext; it is the key that is gone"
        );
    }

    /// A memory's **vector** does not open as that memory's **text**, even
    /// though both are under one key and bound to one row id: the payload
    /// class is in the associated data.
    #[test]
    fn a_memorys_vector_does_not_open_as_its_text() {
        use brain_metadata::tables::memory_vector::MEMORY_VECTORS_TABLE;
        use brain_metadata::tables::text::TEXTS_TABLE;
        let (_dir, db) = open_db();
        let id = [0x5Fu8; 16];
        let mid = MemoryId::from_be_bytes(id);

        let wtxn = db.write_txn().unwrap();
        seed_sealed_row(&wtxn, id);
        let keying = keying_for(&wtxn, id);
        brain_metadata::tables::memory_payload::put_vector_keyed(
            &wtxn,
            Some(&fixture_keys()),
            &keying,
            mid,
            &[7u8; brain_embed::VECTOR_DIM * 4],
        )
        .unwrap();
        wtxn.commit().unwrap();

        // Move the vector's ciphertext onto the same memory's TEXT row.
        let stored = {
            let rtxn = db.read_txn().unwrap();
            rtxn.open_table(MEMORY_VECTORS_TABLE)
                .unwrap()
                .get(&id)
                .unwrap()
                .unwrap()
                .value()
        };
        let wtxn = db.write_txn().unwrap();
        wtxn.open_table(TEXTS_TABLE)
            .unwrap()
            .insert(&id, stored)
            .unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let got = brain_metadata::TextReader::open(
            &rtxn,
            db.subject_keys(),
            brain_metadata::RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0u8; 16]),
        )
        .unwrap()
        .get(mid);
        assert_eq!(
            got,
            Err(brain_metadata::MemoryPayloadError::Unreadable),
            "the payload class is in the binding, so a vector cannot be read as a text"
        );
    }

    #[test]
    fn later_merge_preserves_earlier_fields() {
        // The incremental design: a graph merge must not clobber the sync
        // record an earlier producer wrote, nor the embedding in its own
        // table.
        let (_dir, db) = open_db();
        let id = [9u8; 16];
        let record = sync_record(id, 0, 0.5, 1, 0, brain_embed::VECTOR_DIM as u32, 4);
        let mut vector = vec![0.0f32; brain_embed::VECTOR_DIM];
        vector[5] = 1.5;

        let wtxn = db.write_txn().unwrap();
        seed_sealed_row(&wtxn, id);
        put_sync_artifact(
            &wtxn,
            Some(&fixture_keys()),
            &keying_for(&wtxn, id),
            id,
            vector.clone(),
            record,
            Vec::new(),
        )
        .unwrap();
        wtxn.commit().unwrap();

        let wtxn = db.write_txn().unwrap();
        merge_memory_artifact(&wtxn, Some(&fixture_keys()), id, |bundle| {
            bundle.hype_questions = vec!["who?".to_string()];
        })
        .unwrap();
        wtxn.commit().unwrap();

        let b = read_bundle(&db, id).expect("bundle present");
        assert!(b.record.is_some(), "sync record survived the merge");
        assert_eq!(b.hype_questions, vec!["who?".to_string()]);

        let rtxn = db.read_txn().unwrap();
        let got = get_artifact_vector(&rtxn, db.subject_keys(), id)
            .expect("the vector opens")
            .expect("vector resolves");
        assert_eq!(got.as_slice(), vector.as_slice());
    }

    #[test]
    fn delete_removes_the_bundle_without_a_vector_pointer() {
        let (_dir, db) = open_db();
        let id = [3u8; 16];
        let record = sync_record(id, 0, 0.5, 1, 0, 1, 1);

        let wtxn = db.write_txn().unwrap();
        seed_sealed_row(&wtxn, id);
        put_sync_artifact(
            &wtxn,
            Some(&fixture_keys()),
            &keying_for(&wtxn, id),
            id,
            vec![1.0],
            record,
            Vec::new(),
        )
        .unwrap();
        wtxn.commit().unwrap();
        assert!(read_bundle(&db, id).is_some());
        {
            let rtxn = db.read_txn().unwrap();
            assert!(
                brain_metadata::memory_vector_pointer_get(&rtxn, MemoryId::from_be_bytes(id))
                    .unwrap()
                    .is_none(),
            );
        }

        let wtxn = db.write_txn().unwrap();
        delete_memory_artifact(&wtxn, id).unwrap();
        wtxn.commit().unwrap();
        assert!(read_bundle(&db, id).is_none(), "bundle purged");
        {
            let rtxn = db.read_txn().unwrap();
            assert!(
                brain_metadata::memory_vector_pointer_get(&rtxn, MemoryId::from_be_bytes(id))
                    .unwrap()
                    .is_none(),
            );
        }

        // Deleting an absent bundle is a no-op success (FORGET leniency).
        let wtxn = db.write_txn().unwrap();
        delete_memory_artifact(&wtxn, id).unwrap();
        wtxn.commit().unwrap();
    }

    #[test]
    fn keyword_analysis_dedups_and_skips_empty() {
        assert!(analyze_memory_keywords("   ").is_empty());
        let fields = analyze_memory_keywords("fox fox FOX");
        assert_eq!(fields.len(), 1);
        // The shared analyzer lowercases, so all three collapse to one term.
        assert_eq!(fields[0].terms.len(), 1, "duplicate terms deduped");
    }

    /// A memory and its text. The row comes first because a text is a payload
    /// under the memory's own subject's data key, and the row is the only
    /// thing that names that subject — so a text with no row is unreadable by
    /// construction, not merely untidy.
    fn put_text(db: &MetadataDb, id: [u8; 16], text: &str) {
        let wtxn = db.write_txn().unwrap();
        seed_sealed_row(&wtxn, id);
        brain_metadata::tables::memory_payload::put_text_self_scoped(
            &wtxn,
            Some(&fixture_keys()),
            MemoryId::from_be_bytes(id),
            text.as_bytes(),
        )
        .unwrap();
        wtxn.commit().unwrap();
    }

    #[test]
    fn merge_edge_links_writes_real_target_and_weight_not_just_a_count() {
        let (_dir, db) = open_db();
        let source = [1u8; 16];
        let target = [2u8; 16];
        put_text(&db, source, "Priya works at Stripe.");
        put_text(&db, target, "Priya joined Stripe last year.");

        let links = vec![(
            MemoryId::from_be_bytes(source),
            MemoryId::from_be_bytes(target),
            0.91_f32,
        )];
        merge_edge_links(&db, MemoryId::from_be_bytes(source), "similar_to", &links).unwrap();

        let b = read_bundle(&db, source).expect("bundle present");
        let graph = b.graph.expect("graph populated");
        assert_eq!(graph.nodes.len(), 2, "both endpoints resolved as nodes");
        let target_node = graph
            .nodes
            .iter()
            .find(|n| n.id == target)
            .expect("target node present");
        assert_eq!(target_node.kind, "memory");
        assert_eq!(
            target_node.name.as_deref(),
            Some("Priya joined Stripe last year.")
        );

        assert_eq!(graph.edges.len(), 1);
        let edge = &graph.edges[0];
        assert_eq!(edge.source, source);
        assert_eq!(edge.target, target);
        assert_eq!(edge.kind, "similar_to");
        assert!(
            (edge.confidence - 0.91).abs() < 1e-6,
            "real similarity weight carried, not a bare count"
        );
    }

    #[test]
    fn merge_edge_links_accumulates_across_cycles_and_dedups_retries() {
        let (_dir, db) = open_db();
        let source = [3u8; 16];
        let n1 = [4u8; 16];
        let n2 = [5u8; 16];
        put_text(&db, source, "s");
        put_text(&db, n1, "n1");
        put_text(&db, n2, "n2");
        let id = MemoryId::from_be_bytes;

        // Cycle 1: one neighbour.
        merge_edge_links(&db, id(source), "similar_to", &[(id(source), id(n1), 0.9)]).unwrap();
        // Cycle 2: a different neighbour — must accumulate, not replace.
        merge_edge_links(&db, id(source), "similar_to", &[(id(source), id(n2), 0.86)]).unwrap();
        // A retry of cycle 1 (e.g. worker restart) must not duplicate.
        merge_edge_links(&db, id(source), "similar_to", &[(id(source), id(n1), 0.9)]).unwrap();

        let b = read_bundle(&db, source).expect("bundle present");
        let graph = b.graph.expect("graph populated");
        assert_eq!(graph.edges.len(), 2, "accumulated, deduped on retry");
        assert_eq!(graph.nodes.len(), 3, "source + two neighbours, deduped");
    }

    #[test]
    fn edge_merge_and_graph_merge_never_clobber_each_other() {
        // Simulates the extractor writing statement/relation edges into the
        // shared `graph` field, then auto_edge merging similar_to edges into
        // the SAME bundle — neither producer's edges may disappear.
        let (_dir, db) = open_db();
        let mid = [6u8; 16];
        let other = [7u8; 16];
        put_text(&db, mid, "m");
        put_text(&db, other, "o");

        // Extractor-shaped write: goes through the same replace-only-owned-
        // kinds path `merge_graph_from_committed` uses.
        let wtxn = db.write_txn().unwrap();
        seed_sealed_row(&wtxn, mid);
        merge_memory_artifact(&wtxn, Some(&fixture_keys()), mid, |bundle| {
            let existing = bundle.graph.take().unwrap_or_default();
            bundle.graph = Some(replace_owned_edges(
                existing,
                &EXTRACTOR_EDGE_KINDS,
                // BOTH endpoints are nodes. A real producer never emits an
                // edge naming a node it does not also add — `enrichment_to_
                // graph_counted` takes its endpoints from the entity set (or
                // a synthetic literal node it pushes), and `merge_edge_links`
                // adds a node per endpoint. The write boundary now enforces
                // that, so a fixture that skipped the source node was
                // asserting on a shape no producer emits.
                vec![
                    EncodeGraphNode {
                        id: mid,
                        name: Some("m".to_string()),
                        kind: "memory".to_string(),
                        type_qname: String::new(),
                    },
                    EncodeGraphNode {
                        id: other,
                        name: Some("Acme Corp".to_string()),
                        kind: "entity".to_string(),
                        type_qname: "brain:Org".to_string(),
                    },
                ],
                vec![EncodeGraphEdge {
                    source: mid,
                    target: other,
                    predicate: "brain:worksAt".to_string(),
                    kind: "statement".to_string(),
                    confidence: 0.8,
                    event_at_unix_nanos: None,
                }],
            ));
        })
        .unwrap();
        wtxn.commit().unwrap();

        // auto_edge merges a similar_to edge into the same bundle.
        merge_edge_links(
            &db,
            MemoryId::from_be_bytes(mid),
            "similar_to",
            &[(
                MemoryId::from_be_bytes(mid),
                MemoryId::from_be_bytes(other),
                0.95,
            )],
        )
        .unwrap();

        let b = read_bundle(&db, mid).expect("bundle present");
        let graph = b.graph.expect("graph populated");
        let kinds: std::collections::HashSet<&str> =
            graph.edges.iter().map(|e| e.kind.as_str()).collect();
        assert!(
            kinds.contains("statement"),
            "extractor's edge survived auto_edge's merge"
        );
        assert!(
            kinds.contains("similar_to"),
            "auto_edge's edge is present alongside the extractor's"
        );
        assert_eq!(graph.edges.len(), 2);

        // Re-running the extractor merge (recomputing its full current
        // graph) must not drop the similar_to edge auto_edge added.
        let wtxn = db.write_txn().unwrap();
        seed_sealed_row(&wtxn, mid);
        merge_memory_artifact(&wtxn, Some(&fixture_keys()), mid, |bundle| {
            let existing = bundle.graph.take().unwrap_or_default();
            bundle.graph = Some(replace_owned_edges(
                existing,
                &EXTRACTOR_EDGE_KINDS,
                vec![EncodeGraphNode {
                    id: other,
                    name: Some("Acme Corp".to_string()),
                    kind: "entity".to_string(),
                    type_qname: "brain:Org".to_string(),
                }],
                vec![EncodeGraphEdge {
                    source: mid,
                    target: other,
                    predicate: "brain:worksAt".to_string(),
                    kind: "statement".to_string(),
                    confidence: 0.8,
                    event_at_unix_nanos: None,
                }],
            ));
        })
        .unwrap();
        wtxn.commit().unwrap();

        let b = read_bundle(&db, mid).expect("bundle present");
        let graph = b.graph.expect("graph populated");
        let kinds: std::collections::HashSet<&str> =
            graph.edges.iter().map(|e| e.kind.as_str()).collect();
        assert!(
            kinds.contains("similar_to"),
            "auto_edge's edge survives a re-run of the extractor's replace-own-kind merge"
        );
        assert_eq!(graph.edges.len(), 2, "no duplicate statement edge either");
    }

    fn priya_id() -> [u8; 16] {
        [1u8; 16]
    }

    /// "Priya's favorite color is blue." — the object is a literal with no
    /// same-named entity in the enrichment.
    fn literal_object_enrichment() -> GraphEnrichment {
        GraphEnrichment {
            entities: vec![EnrichedEntity {
                id: priya_id(),
                name: Some("Priya".into()),
                type_qname: "brain:person".into(),
            }],
            statements: vec![EnrichedStatement {
                object_entity_id: None,
                id: [2u8; 16],
                subject_name: Some("Priya".into()),
                predicate: "favorite_color".into(),
                object_label: Some("blue".into()),
                confidence: 0.9,
                event_at_unix_nanos: None,
            }],
            relations: Vec::new(),
        }
    }

    /// The live failure: `clone_status = "trello-clone-v7"` is a TEXT value
    /// whose content equals the subject entity's own name.
    fn literal_colliding_with_entity_name() -> GraphEnrichment {
        GraphEnrichment {
            entities: vec![EnrichedEntity {
                id: priya_id(),
                name: Some("trello-clone-v7".into()),
                type_qname: "CloneEnv".into(),
            }],
            statements: vec![EnrichedStatement {
                id: [3u8; 16],
                subject_name: Some("trello-clone-v7".into()),
                predicate: "mirror:clone_status".into(),
                // Stored as Value(Text(...)) — hence no entity id.
                object_label: Some("trello-clone-v7".into()),
                object_entity_id: None,
                confidence: 0.92,
                event_at_unix_nanos: None,
            }],
            relations: Vec::new(),
        }
    }

    #[test]
    fn a_literal_whose_text_matches_an_entity_name_is_not_drawn_as_an_edge_to_it() {
        // Matching the object by NAME invented a self-referential edge for a
        // plain text value, so MEMORY_INSPECT showed a link the store never
        // held. Entity-ness now comes from the statement's object id.
        let graph = enrichment_to_graph(Some(literal_colliding_with_entity_name()));

        let edge = &graph.edges[0];
        assert_ne!(
            edge.target, edge.source,
            "a text value must not resolve to the subject entity"
        );
        let target = graph
            .nodes
            .iter()
            .find(|n| n.id == edge.target)
            .expect("target node present");
        assert_eq!(target.kind, "literal");
        assert_eq!(target.name.as_deref(), Some("trello-clone-v7"));
    }

    #[test]
    fn an_entity_object_is_wired_by_id_not_by_label() {
        // The converse: a real entity object must still produce an entity
        // edge — and by id, so two entities sharing a canonical name cannot
        // be confused for one another.
        let other = [9u8; 16];
        let enr = GraphEnrichment {
            entities: vec![
                EnrichedEntity {
                    id: priya_id(),
                    name: Some("Priya".into()),
                    type_qname: "brain:person".into(),
                },
                EnrichedEntity {
                    id: other,
                    name: Some("Acme".into()),
                    type_qname: "brain:organization".into(),
                },
            ],
            statements: vec![EnrichedStatement {
                id: [4u8; 16],
                subject_name: Some("Priya".into()),
                predicate: "works_at".into(),
                object_label: Some("Acme".into()),
                object_entity_id: Some(other),
                confidence: 0.9,
                event_at_unix_nanos: None,
            }],
            relations: Vec::new(),
        };
        let graph = enrichment_to_graph(Some(enr));
        assert_eq!(graph.edges[0].target, other);
        assert!(
            graph.nodes.iter().all(|n| n.kind != "literal"),
            "an entity object must not synthesize a literal node"
        );
    }

    #[test]
    fn an_entity_object_missing_from_the_enrichment_still_renders() {
        // The edge must not be left dangling for `prune_dangling_edges` to
        // sweep away — a rendering gap must never delete a stored statement.
        let absent = [7u8; 16];
        let enr = GraphEnrichment {
            entities: vec![EnrichedEntity {
                id: priya_id(),
                name: Some("Priya".into()),
                type_qname: "brain:person".into(),
            }],
            statements: vec![EnrichedStatement {
                id: [5u8; 16],
                subject_name: Some("Priya".into()),
                predicate: "works_at".into(),
                object_label: Some("Offstage Ltd".into()),
                object_entity_id: Some(absent),
                confidence: 0.9,
                event_at_unix_nanos: None,
            }],
            relations: Vec::new(),
        };
        let graph = enrichment_to_graph(Some(enr));
        assert_eq!(graph.edges.len(), 1);
        let target = graph
            .nodes
            .iter()
            .find(|n| n.id == absent)
            .expect("a node must be minted for the off-enrichment entity");
        assert_eq!(target.kind, "entity");
        assert_eq!(target.name.as_deref(), Some("Offstage Ltd"));
    }

    #[test]
    fn literal_statement_object_renders_as_literal_node() {
        let graph = enrichment_to_graph(Some(literal_object_enrichment()));

        let literal_node = graph
            .nodes
            .iter()
            .find(|n| n.kind == "literal")
            .expect("a literal node must be synthesized for the literal-object statement");
        assert_eq!(literal_node.name.as_deref(), Some("blue"));
        assert_eq!(literal_node.type_qname, "");
        assert_ne!(
            literal_node.id, [0u8; 16],
            "must not be the zero placeholder"
        );

        let edge = &graph.edges[0];
        assert_eq!(edge.kind, "statement");
        assert_eq!(edge.source, priya_id());
        assert_eq!(
            edge.target, literal_node.id,
            "edge target must point at the synthetic literal node, not the zero id"
        );
        assert_eq!(
            graph.nodes.len(),
            2,
            "one entity node plus one literal node"
        );
    }

    #[test]
    fn literal_node_id_is_deterministic() {
        let first = enrichment_to_graph(Some(literal_object_enrichment()));
        let second = enrichment_to_graph(Some(literal_object_enrichment()));
        let id_of = |g: &EncodeStageGraph| {
            g.nodes
                .iter()
                .find(|n| n.kind == "literal")
                .expect("literal node")
                .id
        };
        assert_eq!(
            id_of(&first),
            id_of(&second),
            "the same fact rendered twice must synthesize the same literal node id"
        );
    }

    #[test]
    fn repeated_literal_value_dedupes_to_one_node() {
        let mut enr = literal_object_enrichment();
        enr.statements.push(enr.statements[0].clone());
        let graph = enrichment_to_graph(Some(enr));

        let literal_nodes: Vec<_> = graph.nodes.iter().filter(|n| n.kind == "literal").collect();
        assert_eq!(
            literal_nodes.len(),
            1,
            "duplicate literal facts dedupe to one node"
        );
        assert_eq!(
            graph.edges.len(),
            2,
            "both statement edges are still emitted"
        );
        assert_eq!(graph.edges[0].target, graph.edges[1].target);
    }

    #[test]
    fn entity_statement_object_resolves_to_real_entity_node() {
        // A value object that DOES have a same-named entity (the "senior
        // engineer" role case) resolves to that entity, not a fresh literal.
        let enr = GraphEnrichment {
            entities: vec![
                EnrichedEntity {
                    id: priya_id(),
                    name: Some("Priya".into()),
                    type_qname: "brain:person".into(),
                },
                EnrichedEntity {
                    id: [3u8; 16],
                    name: Some("senior engineer".into()),
                    type_qname: "brain:role".into(),
                },
            ],
            statements: vec![EnrichedStatement {
                // This fixture models an ENTITY object, so it carries that
                // object's id. Leaving it `None` would describe a literal.
                object_entity_id: Some([3u8; 16]),
                id: [2u8; 16],
                subject_name: Some("Priya".into()),
                predicate: "role".into(),
                object_label: Some("senior engineer".into()),
                confidence: 0.95,
                event_at_unix_nanos: None,
            }],
            relations: Vec::new(),
        };
        let graph = enrichment_to_graph(Some(enr));

        assert!(
            graph.nodes.iter().all(|n| n.kind != "literal"),
            "an entity-object statement must not synthesize a literal node"
        );
        assert_eq!(graph.edges[0].target, [3u8; 16]);
        assert_eq!(graph.nodes.len(), 2, "no duplicate node minted");
    }

    #[test]
    fn relation_with_unresolved_endpoint_is_skipped_never_nil() {
        // "Northwind" is mentioned; the relation's other endpoint (e.g. the
        // space self-entity, written by ANOTHER memory) is not a node here.
        let enr = GraphEnrichment {
            entities: vec![EnrichedEntity {
                id: [4u8; 16],
                name: Some("Northwind".into()),
                type_qname: "Organization".into(),
            }],
            statements: vec![EnrichedStatement {
                object_entity_id: None,
                id: [5u8; 16],
                subject_name: Some("someone beyond the entity cap".into()),
                predicate: "brain:role".into(),
                object_label: Some("lead".into()),
                confidence: 0.9,
                event_at_unix_nanos: None,
            }],
            relations: vec![
                EnrichedRelation {
                    from_name: Some("space:da6ce18abcb75e7bacc022e44956b287".into()),
                    predicate: "brain:works_at".into(),
                    to_name: Some("Northwind".into()),
                },
                EnrichedRelation {
                    from_name: Some("Northwind".into()),
                    predicate: "brain:joined".into(),
                    to_name: Some("Nobody Mentioned".into()),
                },
            ],
        };
        let (graph, unresolved) = enrichment_to_graph_counted(Some(enr));
        assert_eq!(unresolved, 3, "two relations + one statement skipped");
        assert!(graph.edges.is_empty(), "{:?}", graph.edges);
        assert!(
            graph
                .edges
                .iter()
                .all(|e| e.source != [0u8; 16] && e.target != [0u8; 16]),
            "no edge may point at the nil id"
        );
    }

    #[test]
    fn relation_with_both_endpoints_mentioned_is_kept() {
        let enr = GraphEnrichment {
            entities: vec![
                EnrichedEntity {
                    id: priya_id(),
                    name: Some("Priya".into()),
                    type_qname: "brain:person".into(),
                },
                EnrichedEntity {
                    id: [4u8; 16],
                    name: Some("Northwind".into()),
                    type_qname: "Organization".into(),
                },
            ],
            statements: Vec::new(),
            relations: vec![EnrichedRelation {
                from_name: Some("Priya".into()),
                predicate: "brain:works_at".into(),
                to_name: Some("Northwind".into()),
            }],
        };
        let (graph, unresolved) = enrichment_to_graph_counted(Some(enr));
        assert_eq!(unresolved, 0);
        assert_eq!(graph.edges.len(), 1);
        assert_eq!(graph.edges[0].source, priya_id());
        assert_eq!(graph.edges[0].target, [4u8; 16]);
    }

    #[test]
    fn merge_edge_links_no_op_on_empty_links() {
        let (_dir, db) = open_db();
        let mid = [8u8; 16];
        merge_edge_links(&db, MemoryId::from_be_bytes(mid), "similar_to", &[]).unwrap();
        // No `MEMORY_ARTIFACTS` write txn was ever opened for an empty link
        // set, so the table itself doesn't exist yet — distinct from "table
        // exists but bundle absent" (which `read_bundle` would return `None`
        // for). Both mean "nothing was written," which is the contract here.
        let rtxn = db.read_txn().unwrap();
        assert!(
            rtxn.open_table(MEMORY_ARTIFACTS_TABLE).is_err(),
            "empty link set must not create the artifacts table"
        );
    }

    /// A bundle must never keep an edge naming a node it does not hold.
    ///
    /// Captured from a real corpus: MEMORY_INSPECT served
    /// `00000000-…-000000000000 -brain:works_at-> Priya Sharma`. The relation
    /// itself was intact in the typed-graph tables; only this snapshot was
    /// wrong, and no reader could render it.
    #[test]
    fn dangling_edges_are_dropped_when_the_bundle_is_written() {
        let (_dir, db) = open_db();
        let id = [9u8; 16];
        let priya = [1u8; 16];
        let updates = [2u8; 16];
        let nil = [0u8; 16];

        let node = |i: [u8; 16], name: &str| EncodeGraphNode {
            id: i,
            name: Some(name.to_string()),
            kind: "entity".to_string(),
            type_qname: String::new(),
        };
        let edge = |s: [u8; 16], t: [u8; 16], p: &str| EncodeGraphEdge {
            source: s,
            target: t,
            predicate: p.to_string(),
            kind: "relation".to_string(),
            confidence: 1.0,
            event_at_unix_nanos: None,
        };

        let wtxn = db.write_txn().unwrap();
        seed_sealed_row(&wtxn, id);
        merge_memory_artifact(&wtxn, Some(&fixture_keys()), id, |b| {
            b.graph = Some(EncodeStageGraph {
                nodes: vec![node(priya, "Priya Sharma"), node(updates, "async updates")],
                edges: vec![
                    edge(priya, updates, "brain:prefers"),
                    edge(priya, nil, "brain:works_at"),
                    edge(nil, priya, "brain:reports_to"),
                ],
            });
        })
        .unwrap();
        wtxn.commit().unwrap();

        let g = read_bundle(&db, id).unwrap().graph.unwrap();
        assert_eq!(
            g.edges
                .iter()
                .map(|e| e.predicate.as_str())
                .collect::<Vec<_>>(),
            vec!["brain:prefers"],
            "only the edge whose endpoints are both nodes survives"
        );
        // The nodes are untouched: pruning is about edges, not about
        // forgetting what the memory mentioned.
        assert_eq!(g.nodes.len(), 2);
    }

    /// The repair is retroactive: a bundle written before the invariant
    /// existed is cleaned the next time anything touches it, which is what
    /// makes this fix reach memories nobody will ever re-extract.
    #[test]
    fn an_already_stale_bundle_is_repaired_by_an_unrelated_write() {
        let (_dir, db) = open_db();
        let id = [11u8; 16];
        let a = [3u8; 16];
        let nil = [0u8; 16];

        // Simulate the old writer: put a dangling edge in directly. The row
        // names no subject, so the bundle's legal variant is the unattributed
        // one — which is what makes writing it straight into the table a
        // faithful stand-in for a producer that predates the seal.
        let wtxn = db.write_txn().unwrap();
        seed_row(&wtxn, id, None);
        let keying = keying_for(&wtxn, id);
        {
            let mut table = wtxn.open_table(MEMORY_ARTIFACTS_TABLE).unwrap();
            let bundle = EncodeStageArtifact {
                graph: Some(EncodeStageGraph {
                    nodes: vec![EncodeGraphNode {
                        id: a,
                        name: Some("A".into()),
                        kind: "entity".into(),
                        type_qname: String::new(),
                    }],
                    edges: vec![EncodeGraphEdge {
                        source: a,
                        target: nil,
                        predicate: "brain:works_at".into(),
                        kind: "relation".into(),
                        confidence: 1.0,
                        event_at_unix_nanos: None,
                    }],
                }),
                ..Default::default()
            };
            let json = serde_json::to_string(&bundle).unwrap();
            // The row names no subject, so the bundle seals under the
            // space-level payload key. Written through `seal` rather than as
            // a plaintext value, because there is no plaintext variant.
            table
                .insert(
                    &id,
                    brain_metadata::tables::memory_payload::seal(
                        Some(&fixture_keys()),
                        &keying,
                        brain_metadata::MemoryPayloadClass::Artifacts,
                        json.as_bytes(),
                    )
                    .unwrap(),
                )
                .unwrap();
        }
        wtxn.commit().unwrap();
        assert_eq!(read_bundle(&db, id).unwrap().graph.unwrap().edges.len(), 1);

        // Any later write — here one that only sets HyPE — repairs it.
        let wtxn = db.write_txn().unwrap();
        merge_memory_artifact(&wtxn, Some(&fixture_keys()), id, |b| {
            b.hype_questions = vec!["what does A do?".into()];
        })
        .unwrap();
        wtxn.commit().unwrap();

        let after = read_bundle(&db, id).unwrap();
        assert!(after.graph.unwrap().edges.is_empty(), "stale edge pruned");
        assert_eq!(after.hype_questions.len(), 1, "the actual write landed");
    }

    #[test]
    fn a_bundle_with_no_graph_is_left_alone() {
        let (_dir, db) = open_db();
        let id = [13u8; 16];
        let wtxn = db.write_txn().unwrap();
        seed_sealed_row(&wtxn, id);
        merge_memory_artifact(&wtxn, Some(&fixture_keys()), id, |b| {
            b.hype_questions = vec!["q".into()];
        })
        .unwrap();
        wtxn.commit().unwrap();
        assert!(read_bundle(&db, id).unwrap().graph.is_none());
    }

    // ── stale-graph detection (the extractor's merge gate) ──────────────

    fn edge_of_kind(kind: &str) -> EncodeGraphEdge {
        EncodeGraphEdge {
            source: [1u8; 16],
            target: [2u8; 16],
            predicate: "brain:prefers".to_string(),
            kind: kind.to_string(),
            confidence: 1.0,
            event_at_unix_nanos: None,
        }
    }

    /// The two endpoints `edge_of_kind` references. They must be present:
    /// `merge_memory_artifact` prunes edges whose endpoints aren't nodes, so
    /// a fixture that omits them stores an empty edge list and every
    /// assertion below would pass or fail for the wrong reason.
    fn edge_endpoints() -> Vec<EncodeGraphNode> {
        [[1u8; 16], [2u8; 16]]
            .into_iter()
            .map(|id| EncodeGraphNode {
                id,
                name: Some("n".to_string()),
                kind: "entity".to_string(),
                type_qname: String::new(),
            })
            .collect()
    }

    #[test]
    fn no_bundle_means_nothing_stale_to_clear() {
        let (_dir, db) = open_db();
        assert!(!artifact_holds_extractor_graph(
            &db,
            MemoryId::from_be_bytes([3u8; 16])
        ));
    }

    #[test]
    fn a_bundle_with_no_graph_holds_nothing_stale() {
        let (_dir, db) = open_db();
        let id = [4u8; 16];
        let wtxn = db.write_txn().unwrap();
        seed_sealed_row(&wtxn, id);
        put_sync_artifact(
            &wtxn,
            Some(&fixture_keys()),
            &keying_for(&wtxn, id),
            id,
            vec![0.1],
            sync_record(id, 1, 0.5, 100, 0, 1, 4),
            vec![],
        )
        .unwrap();
        wtxn.commit().unwrap();
        assert!(!artifact_holds_extractor_graph(
            &db,
            MemoryId::from_be_bytes(id)
        ));
    }

    #[test]
    fn statement_and_relation_edges_are_the_extractor_owned_ones() {
        for kind in EXTRACTOR_EDGE_KINDS {
            let (_dir, db) = open_db();
            let id = [5u8; 16];
            let wtxn = db.write_txn().unwrap();
            seed_sealed_row(&wtxn, id);
            merge_memory_artifact(&wtxn, Some(&fixture_keys()), id, |b| {
                b.graph = Some(EncodeStageGraph {
                    nodes: edge_endpoints(),
                    edges: vec![edge_of_kind(kind)],
                });
            })
            .unwrap();
            wtxn.commit().unwrap();
            assert!(
                artifact_holds_extractor_graph(&db, MemoryId::from_be_bytes(id)),
                "{kind} edges must count as extractor-owned"
            );
        }
    }

    #[test]
    fn memory_to_memory_edges_are_not_stale_extraction() {
        // `similar_to` / `followed_by` are written by the auto-edge and
        // temporal workers, not the extractor. A memory carrying only those
        // has nothing for a re-extraction to clear, so the gate must still
        // skip the write txn — otherwise every derived-edge memory pays for
        // a no-op merge on every failed extraction cycle.
        let (_dir, db) = open_db();
        let id = [6u8; 16];
        let wtxn = db.write_txn().unwrap();
        seed_sealed_row(&wtxn, id);
        merge_memory_artifact(&wtxn, Some(&fixture_keys()), id, |b| {
            b.graph = Some(EncodeStageGraph {
                nodes: edge_endpoints(),
                edges: vec![edge_of_kind("similar_to"), edge_of_kind("followed_by")],
            });
        })
        .unwrap();
        wtxn.commit().unwrap();
        assert!(!artifact_holds_extractor_graph(
            &db,
            MemoryId::from_be_bytes(id)
        ));
    }

    #[test]
    fn an_empty_merge_clears_stale_extractor_edges_but_keeps_derived_ones() {
        // The behaviour the gate fix depends on: re-merging with an empty
        // committed graph removes the extractor's edges and leaves the
        // memory↔memory edges alone.
        let (_dir, db) = open_db();
        let id = [8u8; 16];
        let wtxn = db.write_txn().unwrap();
        seed_sealed_row(&wtxn, id);
        merge_memory_artifact(&wtxn, Some(&fixture_keys()), id, |b| {
            b.graph = Some(EncodeStageGraph {
                nodes: edge_endpoints(),
                edges: vec![
                    edge_of_kind("statement"),
                    edge_of_kind("relation"),
                    edge_of_kind("similar_to"),
                ],
            });
        })
        .unwrap();
        wtxn.commit().unwrap();

        let wtxn = db.write_txn().unwrap();
        seed_sealed_row(&wtxn, id);
        merge_memory_artifact(&wtxn, Some(&fixture_keys()), id, |b| {
            let existing = b.graph.take().unwrap_or_default();
            b.graph = Some(replace_owned_edges(
                existing,
                &EXTRACTOR_EDGE_KINDS,
                vec![],
                vec![],
            ));
        })
        .unwrap();
        wtxn.commit().unwrap();

        let g = read_bundle(&db, id).unwrap().graph.unwrap();
        let kinds: Vec<&str> = g.edges.iter().map(|e| e.kind.as_str()).collect();
        assert_eq!(kinds, vec!["similar_to"]);
        assert!(!artifact_holds_extractor_graph(
            &db,
            MemoryId::from_be_bytes(id)
        ));
    }

    #[test]
    fn artifact_errors_preserve_fault_kind_and_context() {
        let cases = [
            (
                ArtifactError::Storage {
                    context: "artifact read",
                    source: redb::StorageError::Corrupted("x".into()),
                },
                StorageFault::Corrupted,
            ),
            (
                ArtifactError::Storage {
                    context: "vector write",
                    source: redb::StorageError::ValueTooLarge(1 << 32),
                },
                StorageFault::ValueTooLarge,
            ),
            (
                ArtifactError::Table {
                    context: "open memory_artifacts",
                    source: redb::TableError::TableDoesNotExist("T".into()),
                },
                StorageFault::Misuse,
            ),
            (
                ArtifactError::Storage {
                    context: "artifact remove",
                    source: redb::StorageError::DatabaseClosed,
                },
                StorageFault::Transient,
            ),
        ];
        for (error, expected) in cases {
            assert_eq!(error.storage_fault(), expected);
        }

        let serialize = ArtifactError::Serialize {
            context: "artifact serialize",
            source: serde_json::from_str::<String>("{").unwrap_err(),
        };
        assert_eq!(serialize.storage_fault(), StorageFault::Misuse);
        assert!(serialize.to_string().contains("artifact serialize"));

        let enrichment = ArtifactError::Enrichment("reader failed".into());
        assert_eq!(enrichment.storage_fault(), StorageFault::Transient);
    }
}
