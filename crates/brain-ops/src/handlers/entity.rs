//! Exact-space entity reads and entity-create request validation.

use redb::ReadableTable;
use std::collections::{HashMap, HashSet};

use brain_core::{Entity, EntityAttributes, EntityId, EntityTypeId};
use brain_metadata::entity::duplicates::merge_proposal_counterparts;
use brain_metadata::entity::ops::{
    entity_get, entity_get_resolved_with_chain, entity_identity_get, entity_list_page,
    entity_lookup_by_alias, entity_lookup_by_name_tag, resolve_survivor, EntityListFilter,
    EntityListKey, EntityOpError,
};
use brain_metadata::entity::trigram::{
    candidates_for_query, extract_trigrams, jaccard, trigrams_of_entity,
};
use brain_metadata::tables::entity_mention::EntityKeys;
use brain_protocol::{
    EntityCreateRequest, EntityGetRequest, EntityGetResponse, EntityListItem, EntityListRequest,
    EntityListResponseFrame, EntityResolveRequest, EntityResolveResponse, EntityTypeListItem,
    EntityTypeListRequest, EntityTypeListResponseFrame, EntityView, ResolutionOutcomeWire,
    WireUuid, ENTITY_TYPE_LIST_MAX_LIMIT, ENTITY_TYPE_LIST_MAX_SCAN, MAX_DUPLICATE_CANDIDATES,
};

use crate::error::OpError;
use crate::handlers::cursor::{self, PageBudget};
use crate::handlers::limits::{
    check_byte_len, ENTITY_NAME_MAX_BYTES, NAME_PREFIX_MAX_BYTES, RESOLUTION_CONTEXT_MAX_BYTES,
};
use crate::handlers::list_page::{name_cursor, page_limit};

/// Resolver tier-3 (embedding) tunables: search the entity HNSW for the top-5
/// nearest and resolve to a unique candidate whose cosine clears 0.78.
const EMBEDDING_TOP_K: usize = 5;
const EMBEDDING_THRESHOLD: f32 = 0.78;
/// The nearest entity vectors one tier-3 resolve reads: four per answer
/// slot, so hits outside the scope, the type hint or the name band still
/// leave room for in-band ones. Hits beyond this many are not read.
pub const ENTITY_RESOLVE_VECTOR_HITS: usize = EMBEDDING_TOP_K * 4;
/// Maximum number of resolution context characters consumed by tier-3 embedding.
const RESOLUTION_CONTEXT_EMBED_CHARS: usize = 100;

/// Lexical corroboration floor for a tier-3 embedding hit. Raw name embeddings
/// are noisy — two unrelated short names ("Zelda", "Alice") sit close enough in
/// the embedding space to clear the cosine floor, which would silently alias distinct
/// entities. Neither signal alone is trusted: an embedding hit only resolves if
/// the candidate also shares this much trigram-Jaccard with the matched entity's
/// name/aliases. That admits misspellings and variants (moderate overlap on both
/// axes) while rejecting semantically-near-but-lexically-disjoint names (which
/// score ~0 here and fall through to NotFound). The floor sits
/// well below tier-2's standalone 0.85 bar because it is corroboration, not a
/// standalone match.
const EMBEDDING_LEXICAL_CORROBORATION: f32 = 0.3;

/// Whether `id`'s primary row belongs to `scope`. The brain-core [`Entity`]
/// returned by `entity_get` drops the scope (brain-core has no slot for it),
/// so the tenant wall is enforced here by re-reading the row's
/// `namespace_id` / `space_id_bytes` from [`ENTITIES_TABLE`]. Returns `false`
/// (deny) on a missing row or any read error — fail-closed.
fn entity_id_in_scope(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    id: EntityId,
) -> bool {
    use brain_metadata::tables::entity::{EntityMetadata, ENTITIES_TABLE};
    let Ok(t) = rtxn.open_table(ENTITIES_TABLE) else {
        return false;
    };
    let row: Option<EntityMetadata> = t.get(&id.to_bytes()).ok().flatten().map(|g| g.value());
    row.is_some_and(|m| {
        m.namespace_id == scope.namespace_id && m.space_id_bytes == scope.space_id_bytes
    })
}

/// The names and kinds of the entities one read's rows point at, read in the
/// read's own snapshot so a caption always agrees with the row beside it.
///
/// A merged entity is captioned as its survivor. An entity that is gone,
/// tombstoned or outside the read's scope gets an empty caption, so one
/// dangling endpoint never denies the rows beside it. Each distinct entity
/// is read once per resolver; a resolver lives for one page, so it holds at
/// most two entries per row of the page.
pub struct EntityCaptions<'k> {
    keys: &'k dyn EntityKeys,
    scope: brain_metadata::RowScope,
    read: HashMap<EntityId, brain_protocol::EntityCaptionWire>,
}

impl<'k> EntityCaptions<'k> {
    /// A resolver for the entities of `scope`, opening names with `keys`.
    #[must_use]
    pub fn new(keys: &'k dyn EntityKeys, scope: brain_metadata::RowScope) -> Self {
        Self {
            keys,
            scope,
            read: HashMap::new(),
        }
    }

    /// The caption of entity `id` as `rtxn` sees it.
    ///
    /// # Errors
    /// A storage or key failure reading the entity's rows.
    pub fn caption(
        &mut self,
        rtxn: &redb::ReadTransaction,
        id: EntityId,
    ) -> Result<brain_protocol::EntityCaptionWire, OpError> {
        if let Some(caption) = self.read.get(&id) {
            return Ok(caption.clone());
        }
        let caption = self.read_caption(rtxn, id)?;
        self.read.insert(id, caption.clone());
        Ok(caption)
    }

    fn read_caption(
        &self,
        rtxn: &redb::ReadTransaction,
        id: EntityId,
    ) -> Result<brain_protocol::EntityCaptionWire, OpError> {
        let survivor = match resolve_survivor(rtxn, self.keys, id) {
            Ok(survivor) => survivor,
            Err(EntityOpError::NotFound(_) | EntityOpError::Tombstoned(_)) => {
                return Ok(brain_protocol::EntityCaptionWire::default())
            }
            Err(error) => return Err(OpError::from(error)),
        };
        if !entity_id_in_scope(rtxn, self.scope, survivor) {
            return Ok(brain_protocol::EntityCaptionWire::default());
        }
        let entity = entity_get(rtxn, self.keys, survivor).map_err(OpError::from)?;
        Ok(entity.map_or_else(Default::default, |entity| {
            brain_protocol::EntityCaptionWire {
                name: entity.canonical_name,
                kind: entity.kind.map(String::from),
            }
        }))
    }
}

/// Read an entity's `(namespace_id, space_id_bytes, entity_type_id)` in a
/// single lookup against a caller-provided read txn. Used by the resolver's
/// tier-3 scope+type filter so it can screen many HNSW hits under one txn
/// (rather than opening one per hit). Returns `None` on a missing row or read
/// error — the caller treats that as fail-closed and drops the candidate.
fn entity_scope_and_type(
    rtxn: &redb::ReadTransaction,
    id: EntityId,
) -> Option<(u32, [u8; 16], u32)> {
    use brain_metadata::tables::entity::{EntityMetadata, ENTITIES_TABLE};
    let t = rtxn.open_table(ENTITIES_TABLE).ok()?;
    let m: EntityMetadata = t.get(&id.to_bytes()).ok().flatten().map(|g| g.value())?;
    Some((m.namespace_id, m.space_id_bytes, m.entity_type_id))
}

/// The request-shape checks of an ENTITY_CREATE, made before any store is
/// read: a non-empty canonical name within its byte cap and an attribute
/// blob within its byte cap. The aliases are bounded by the space-derived
/// entity they become (`brain_metadata::space_derivation::DerivedEntity::with_aliases`).
///
/// # Errors
/// `InvalidRequest` or `InvalidField` naming the offending field.
pub fn validate_entity_create_request(req: &EntityCreateRequest) -> Result<(), OpError> {
    check_entity_name("canonical_name", &req.canonical_name)?;
    check_byte_len(
        "attributes_blob",
        req.attributes_blob.len(),
        EntityAttributes::MAX_BYTES,
    )
}

fn check_entity_name(field: &str, value: &str) -> Result<(), OpError> {
    if value.trim().is_empty() {
        return Err(OpError::InvalidRequest(format!(
            "{field} must be non-empty"
        )));
    }
    check_byte_len(field, value.len(), ENTITY_NAME_MAX_BYTES)
}

/// ENTITY_GET of one store's read transaction, walled to `scope`.
///
/// A merged entity's id answers with the surviving entity (multi-hop chains
/// collapsed), plus the redirect hops walked to reach it. The name comes from
/// the surviving entity's earliest readable mention; an entity with none is
/// returned unnamed. The surviving entity's merge proposals answer as
/// `duplicate_candidates` ([`duplicate_candidates_of`]).
///
/// # Errors
/// NotFound for an absent id and for an id whose row belongs to another
/// `(namespace, space)`: the caller cannot tell the two apart.
pub fn entity_get_in(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    keys: &dyn EntityKeys,
    req: EntityGetRequest,
) -> Result<EntityGetResponse, OpError> {
    let id = EntityId::from(req.entity_id);
    let not_found = || OpError::NotFound {
        what: "entity",
        detail: format!("{id:?}"),
    };
    let (entity, chain) = entity_get_resolved_with_chain(rtxn, keys, id)
        .map_err(OpError::from)?
        .ok_or_else(not_found)?;
    if !entity_id_in_scope(rtxn, scope, id) {
        return Err(not_found());
    }
    let duplicate_candidates = duplicate_candidates_of(rtxn, scope, entity.id)?;
    Ok(EntityGetResponse {
        entity: entity_to_view(&entity),
        resolved_from: chain.into_iter().map(|e| e.to_bytes()).collect(),
        duplicate_candidates,
    })
}

/// The entities a merge proposal pairs with `entity`, on either side, that
/// are live and in `scope`; at most [`MAX_DUPLICATE_CANDIDATES`]. Reads at
/// most that many proposal rows per side and one identity row per id,
/// whatever the size of the space.
fn duplicate_candidates_of(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    entity: EntityId,
) -> Result<Vec<WireUuid>, OpError> {
    let paired = merge_proposal_counterparts(rtxn, entity, MAX_DUPLICATE_CANDIDATES)
        .map_err(|e| OpError::Internal(format!("merge proposals: {e}")))?;
    let mut out = Vec::with_capacity(paired.len());
    for id in paired {
        if id == entity {
            continue;
        }
        let Some(row) = entity_identity_get(rtxn, id)? else {
            continue;
        };
        if row.scope() == scope && row.merged_into().is_none() && !row.is_tombstoned() {
            out.push(id.to_bytes());
        }
    }
    Ok(out)
}
/// ENTITY_LIST of one store's read transaction: one keyset page of
/// `scope`'s entities, of one type or (type filter `0`) of every type, in
/// ascending `(type, id)` order.
///
/// # Errors
/// InvalidRequest for a name prefix over its cap, a limit outside
/// `1..=1000`, or a cursor minted for another scope.
pub fn entity_list_in(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    keys: &dyn EntityKeys,
    req: EntityListRequest,
) -> Result<EntityListResponseFrame, OpError> {
    check_byte_len("name_prefix", req.name_prefix.len(), NAME_PREFIX_MAX_BYTES)?;
    if req.limit == 0 || req.limit > 1000 {
        return Err(OpError::InvalidRequest("limit must be in 1..=1000".into()));
    }
    let after = cursor::decode_keyed_opt(scope, &req.cursor)?.map(|(type_id, id)| EntityListKey {
        type_id: EntityTypeId(type_id),
        id,
    });
    let limit = req.limit as usize;
    let type_id = (req.entity_type_id != 0).then_some(EntityTypeId(req.entity_type_id));
    let kind = if req.kind.is_empty() {
        None
    } else {
        Some(brain_core::EntityKind::of_label(&req.kind).ok_or_else(|| {
            OpError::InvalidRequest(format!(
                "kind must be a label key of 1..={} bytes",
                brain_core::EntityKind::MAX_BYTES
            ))
        })?)
    };
    let filter = EntityListFilter {
        kind,
        include_tombstoned: req.include_tombstoned,
        include_merged: req.include_merged,
        mention_count_min: req.mention_count_min,
        name_prefix_norm: if req.name_prefix.is_empty() {
            None
        } else {
            Some(brain_metadata::entity::ops::normalize_name(
                &req.name_prefix,
            ))
        },
    };

    // Keyset page directly off the (scope, type) index: the walk applies
    // every wire filter and resumes strictly past the cursor key, so a page
    // costs one page — not the scope's entities re-scanned per request.
    let page = entity_list_page(rtxn, keys, scope, type_id, &filter, after, limit)
        .map_err(OpError::from)?;
    let (rows, next_cursor) = cursor::paginate_keyed(
        scope,
        page.rows,
        page.has_more,
        PageBudget::for_response(limit),
        |entity| (entity.entity_type.raw(), entity.id.to_bytes()),
        entity_list_item_size,
    );

    let items: Vec<EntityListItem> = rows
        .iter()
        .map(|e| EntityListItem {
            entity: entity_to_view(e),
        })
        .collect();
    let cumulative_count = items.len() as u32;
    let frame = EntityListResponseFrame {
        items,
        next_cursor,
        cumulative_count,
        is_final: true,
    };
    Ok(frame)
}

fn entity_list_item_size(entity: &Entity) -> usize {
    const FIXED_BYTES: usize = 512;
    const ALIAS_HEADER_BYTES: usize = 5;
    // EntityView encodes the attribute blob as a CBOR array of integers, up to two bytes per byte.
    FIXED_BYTES
        + entity.canonical_name.as_ref().map_or(0, String::len)
        + entity.normalized_name.as_ref().map_or(0, String::len)
        + entity
            .aliases
            .iter()
            .map(|alias| ALIAS_HEADER_BYTES + alias.len())
            .sum::<usize>()
        + 2 * entity.attributes.as_bytes().len()
}

// ---------------------------------------------------------------------------
// ENTITY_RESOLVE — tiers 1 (exact/alias), 2 (trigram fuzzy), 3 (embedding
// HNSW tie-break), and 5 (create fallback under allow_create). Tier 4 (LLM
// disambiguation) is the extraction resolver's, not this wire path's.
// ---------------------------------------------------------------------------
//
// Wire ENTITY_RESOLVE returns the wire outcome surface (Resolved | Ambiguous |
// Created | NotFound). It is read-only except tier 5, which mints a new entity
// via a Phase::UpsertEntity write when allow_create is set and no tier matched.
// The extractor pipeline runs its own resolve-or-create primitive
// (resolve_or_create_with_deps) separately.

fn live_resolve_candidate(
    rtxn: &redb::ReadTransaction,
    keys: &dyn EntityKeys,
    id: EntityId,
) -> Result<Option<EntityId>, OpError> {
    match resolve_survivor(rtxn, keys, id) {
        Ok(survivor) => Ok(Some(survivor)),
        Err(EntityOpError::NotFound(_) | EntityOpError::Tombstoned(_)) => Ok(None),
        Err(error) => Err(OpError::from(error)),
    }
}

fn distinct_survivors(
    rtxn: &redb::ReadTransaction,
    keys: &dyn EntityKeys,
    candidates: Vec<EntityId>,
) -> Result<Vec<EntityId>, OpError> {
    let mut seen = HashSet::new();
    let mut survivors = Vec::new();
    for id in candidates {
        if let Some(survivor) = live_resolve_candidate(rtxn, keys, id)? {
            if seen.insert(survivor) {
                survivors.push(survivor);
            }
        }
    }
    Ok(survivors)
}

/// ENTITY_RESOLVE of one store's read transaction, walled to `scope`: the
/// exact tiers (identity tag, then alias) and, under a type hint, the trigram
/// tier. Only live survivors of `scope` are answered; an entity of another
/// `(namespace, space)` is never a candidate.
///
/// A candidate no lexical tier matches answers NotFound. The embedding tier
/// needs the candidate's embedding and the create fallback writes, so
/// neither is reached from here; [`EntityVectorResolve`] continues a
/// type-hinted resolve with the embedding tier.
///
/// # Errors
/// InvalidRequest for an empty or oversized candidate name or an oversized
/// resolution context; Internal for a store read that fails.
pub fn entity_resolve_in(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    keys: &dyn EntityKeys,
    req: EntityResolveRequest,
) -> Result<EntityResolveResponse, OpError> {
    validate_entity_resolve_request(&req)?;
    Ok(resolve_by_name(rtxn, scope, keys, &req)?.unwrap_or_else(resolve_not_found))
}

/// The embedding tier of one ENTITY_RESOLVE that names an entity type.
///
/// It runs only after the lexical tiers answered NotFound
/// ([`Self::runs_after`]): the caller embeds [`Self::embed_text`], searches
/// the scope's entity vectors of the same embedding model for at most
/// [`ENTITY_RESOLVE_VECTOR_HITS`] nearest, and decides with
/// [`Self::resolve_in`]. A resolve without a type hint is decided by the
/// exact tiers alone and has no embedding tier.
#[derive(Clone, Debug)]
pub struct EntityVectorResolve {
    request: EntityResolveRequest,
}

impl EntityVectorResolve {
    /// The embedding tier of `request`, or `None` when it names no entity
    /// type.
    #[must_use]
    pub fn of(request: EntityResolveRequest) -> Option<Self> {
        (request.entity_type_hint != 0).then_some(Self { request })
    }

    /// Whether `lexical`, the lexical tiers' answer to the same request,
    /// leaves the decision to the embedding tier: only a NotFound does.
    #[must_use]
    pub fn runs_after(&self, lexical: &EntityResolveResponse) -> bool {
        lexical.outcome == ResolutionOutcomeWire::NotFound
    }

    /// The text to embed: the candidate name, then at most the first 100
    /// characters of the resolution context.
    #[must_use]
    pub fn embed_text(&self) -> std::borrow::Cow<'_, str> {
        resolution_embed_text(&self.request)
    }

    /// The embedding tier's answer over `hits`, the `(entity, cosine)`
    /// nearest neighbours of [`Self::embed_text`] among `scope`'s entity
    /// vectors; see [`entity_resolve_by_vector_in`].
    ///
    /// # Errors
    /// As [`entity_resolve_by_vector_in`].
    pub fn resolve_in(
        &self,
        rtxn: &redb::ReadTransaction,
        scope: brain_metadata::RowScope,
        keys: &dyn EntityKeys,
        hits: &[(EntityId, f32)],
    ) -> Result<EntityResolveResponse, OpError> {
        entity_resolve_by_vector_in(rtxn, scope, keys, &self.request, hits)
    }
}

/// Tier 3 of an ENTITY_RESOLVE over one store's read transaction, walled to
/// `scope`, given `hits`: the `(entity, cosine)` nearest neighbours of the
/// request's embedding among stored vectors of the same embedding model.
///
/// The namespace tier-3 rule decides: only the
/// [`ENTITY_RESOLVE_VECTOR_HITS`] highest-scoring hits are read; a hit counts
/// when its cosine is at least 0.78, its entity belongs to `scope`, has the
/// hinted type and a readable name, and that name or an alias shares enough
/// trigrams with the candidate; merged hits count as their survivor. One
/// counted entity is Resolved at tier 3, several (at most five) are
/// Ambiguous, none is NotFound. A request without a type hint is NotFound:
/// the exact tiers alone decide it.
///
/// # Errors
/// InvalidRequest for an empty or oversized candidate name or an oversized
/// resolution context; Internal for a store read that fails.
pub fn entity_resolve_by_vector_in(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    keys: &dyn EntityKeys,
    req: &EntityResolveRequest,
    hits: &[(EntityId, f32)],
) -> Result<EntityResolveResponse, OpError> {
    validate_entity_resolve_request(req)?;
    if req.entity_type_hint == 0 {
        return Ok(resolve_not_found());
    }
    Ok(resolve_by_vector(rtxn, scope, keys, req, hits)?.unwrap_or_else(resolve_not_found))
}

fn validate_entity_resolve_request(req: &EntityResolveRequest) -> Result<(), OpError> {
    check_byte_len(
        "resolution_context",
        req.resolution_context.len(),
        RESOLUTION_CONTEXT_MAX_BYTES,
    )?;
    if req.candidate_name.trim().is_empty() {
        return Err(OpError::InvalidRequest(
            "candidate_name must be non-empty".into(),
        ));
    }
    check_byte_len(
        "candidate_name",
        req.candidate_name.len(),
        ENTITY_NAME_MAX_BYTES,
    )
}

fn resolve_not_found() -> EntityResolveResponse {
    EntityResolveResponse {
        outcome: ResolutionOutcomeWire::NotFound,
        tier: 0,
        confidence: 0.0,
        resolved_entity: [0; 16],
        candidate_ids: Vec::new(),
        audit_id: [0; 16],
        short_form: false,
    }
}

/// The lexical tiers over the candidate as written, then, when they name
/// nothing, over the candidate without its leading common words
/// ([`without_leading_common_words`]): "the patient" for an entity named
/// "Patient". A remainder that is an exact name or alias resolves at tier 2;
/// any looser match of the remainder only lists its entities as candidates.
/// Without a type hint the answer is always decided here; with one, `None`
/// means no tier matched.
fn resolve_by_name(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    keys: &dyn EntityKeys,
    req: &EntityResolveRequest,
) -> Result<Option<EntityResolveResponse>, OpError> {
    let found = resolve_surface(rtxn, scope, keys, req)?;
    if found
        .as_ref()
        .is_some_and(|answer| answer.outcome != ResolutionOutcomeWire::NotFound)
    {
        return Ok(found);
    }
    let Some(rest) = without_leading_common_words(rtxn, keys, scope, &req.candidate_name)? else {
        return Ok(found);
    };
    let stripped = EntityResolveRequest {
        candidate_name: rest.to_owned(),
        ..req.clone()
    };
    Ok(match resolve_surface(rtxn, scope, keys, &stripped)? {
        Some(answer) if answer.outcome == ResolutionOutcomeWire::Resolved && answer.tier == 1 => {
            Some(EntityResolveResponse {
                tier: 2,
                confidence: STRIPPED_SURFACE_CONFIDENCE,
                ..answer
            })
        }
        Some(answer) if answer.outcome == ResolutionOutcomeWire::Resolved => {
            Some(EntityResolveResponse {
                outcome: ResolutionOutcomeWire::Ambiguous,
                tier: 2,
                candidate_ids: vec![answer.resolved_entity],
                resolved_entity: [0; 16],
                ..answer
            })
        }
        Some(answer) if answer.outcome == ResolutionOutcomeWire::Ambiguous => {
            Some(EntityResolveResponse { tier: 2, ..answer })
        }
        _ => found,
    })
}

/// The candidate without its leading words that the space's memories use too
/// widely to tell any apart: a word held by at least half of the indexed
/// memories, where the Robertson–Spärck Jones relevance weight is not
/// positive ([`brain_metadata::tables::lexical_postings::CorpusStats::discriminates`]).
/// Such words are found from the space's own document frequencies, in any
/// language the analyzer splits into words. The last word is always kept.
/// `None` when no leading word is one, or the space has no readable lexical
/// index.
fn without_leading_common_words<'a>(
    rtxn: &redb::ReadTransaction,
    keys: &dyn EntityKeys,
    scope: brain_metadata::RowScope,
    candidate: &'a str,
) -> Result<Option<&'a str>, OpError> {
    use brain_metadata::{LexicalAnalyzer, LexicalPostingsError, PostingsReader};
    use brain_planner::executor::ProcessLexicalAnalyzer;

    let words: Vec<&str> = candidate.split_whitespace().collect();
    if words.len() < 2 {
        return Ok(None);
    }
    let storage =
        |error: LexicalPostingsError| OpError::Internal(format!("lexical index: {error}"));
    let key = match brain_metadata::lexical_key(rtxn, Some(keys), scope.namespace_id, scope.space())
    {
        Ok(key) => key,
        Err(LexicalPostingsError::Storage(cause)) => {
            return Err(storage(LexicalPostingsError::Storage(cause)))
        }
        Err(_) => return Ok(None),
    };
    let postings = PostingsReader::open(rtxn).map_err(storage)?;
    let corpus = postings.corpus(rtxn).map_err(storage)?.stats();
    if corpus.documents() == 0 {
        return Ok(None);
    }
    let mut first = words.len() - 1;
    for (index, word) in words[..first].iter().enumerate() {
        let mut terms = Vec::new();
        ProcessLexicalAnalyzer.terms(word, &mut terms);
        let mut common = !terms.is_empty();
        for term in &terms {
            let frequency = postings
                .document_frequency(&key.digest(term))
                .map_err(storage)?;
            common &= frequency > 0 && !corpus.discriminates(frequency);
        }
        if !common {
            first = index;
            break;
        }
    }
    if first == 0 {
        return Ok(None);
    }
    // Each word is a slice of `candidate`; the rest starts where its first kept word does.
    let start = words[first].as_ptr() as usize - candidate.as_ptr() as usize;
    Ok(Some(&candidate[start..]))
}

/// The lexical tiers over the candidate as written.
fn resolve_surface(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    keys: &dyn EntityKeys,
    req: &EntityResolveRequest,
) -> Result<Option<EntityResolveResponse>, OpError> {
    // No type hint → cross-type EXACT resolve across every declared entity
    // type. This is the grounded-read default: a caller asking about "Alice"
    // shouldn't have to know her entity type. One exact hit → resolved;
    // several distinct hits → ambiguous; none → not found. The fuzzy tier
    // (trigram) needs a specific type, so the no-hint path stays exact-only
    // — precise and fast.
    //
    // Aliases count as exact. An alias is a declared alternate name, so
    // matching one is the same kind of statement as matching a canonical
    // name, and the reason a caller is spared the type applies to both: the
    // name they know a thing by may well be the alias. Canonical is tried
    // first and wins outright, so an entity whose CANONICAL name is the cue
    // is never shadowed by another entity that merely lists it as an alias.
    if req.entity_type_hint == 0 {
        let canonical_hits = brain_metadata::entity_resolve_canonical_all_types(
            rtxn,
            keys,
            scope,
            &req.candidate_name,
        )
        .map_err(OpError::from)?;
        let mut ids = distinct_survivors(rtxn, keys, canonical_hits)?;
        if ids.is_empty() {
            let alias_hits = brain_metadata::entity_resolve_alias_all_types(
                rtxn,
                keys,
                scope,
                &req.candidate_name,
            )
            .map_err(OpError::from)?;
            ids = distinct_survivors(rtxn, keys, alias_hits)?;
        }
        if ids.is_empty() {
            return resolve_short_form(rtxn, keys, scope, None, &req.candidate_name)
                .map(|found| Some(found.unwrap_or_else(resolve_not_found)));
        }
        return Ok(Some(match ids.as_slice() {
            [id] => EntityResolveResponse {
                outcome: ResolutionOutcomeWire::Resolved,
                tier: 1,
                confidence: 1.0,
                resolved_entity: id.to_bytes(),
                candidate_ids: Vec::new(),
                audit_id: [0; 16],
                short_form: false,
            },
            [] => resolve_not_found(),
            many => EntityResolveResponse {
                outcome: ResolutionOutcomeWire::Ambiguous,
                tier: 1,
                confidence: 1.0,
                resolved_entity: [0; 16],
                candidate_ids: many.iter().map(|id| id.to_bytes()).collect(),
                audit_id: [0; 16],
                short_form: false,
            },
        }));
    }
    let type_id = EntityTypeId(req.entity_type_hint);
    let candidate_norm = brain_metadata::entity::ops::normalize_name(&req.candidate_name);

    // Tier 1: exact identity-tag match — the keyed digest of
    // `(type, normalised name)`, which is where the uniqueness constraint
    // lives now that the row carries no name.
    let exact_hit = entity_lookup_by_name_tag(rtxn, keys, scope, type_id, &req.candidate_name)
        .map_err(OpError::from)?;
    let exact_survivor = match exact_hit {
        Some(id) => live_resolve_candidate(rtxn, keys, id)?,
        None => None,
    };
    if let Some(eid) = exact_survivor {
        return Ok(Some(EntityResolveResponse {
            outcome: ResolutionOutcomeWire::Resolved,
            tier: 1,
            confidence: 1.0,
            resolved_entity: eid.to_bytes(),
            candidate_ids: Vec::new(),
            audit_id: [0; 16],
            short_form: false,
        }));
    }

    // Tier 1b: alias match.
    let alias_hits = entity_lookup_by_alias(rtxn, keys, scope, type_id, &req.candidate_name)
        .map_err(OpError::from)?;
    let alias_hits = distinct_survivors(rtxn, keys, alias_hits)?;
    if alias_hits.len() == 1 {
        return Ok(Some(EntityResolveResponse {
            outcome: ResolutionOutcomeWire::Resolved,
            tier: 1,
            confidence: 1.0,
            resolved_entity: alias_hits[0].to_bytes(),
            candidate_ids: Vec::new(),
            audit_id: [0; 16],
            short_form: false,
        }));
    }

    // Tier 2: a short form of exactly one entity's name, then a trigram
    // fuzzy match.
    if let Some(found) = resolve_short_form(rtxn, keys, scope, Some(type_id), &req.candidate_name)?
    {
        return Ok(Some(found));
    }
    let candidate_trigrams = extract_trigrams(&candidate_norm);
    let trigram_candidates = candidates_for_query(rtxn, scope, type_id, &candidate_norm)
        .map_err(|e| OpError::Internal(format!("trigram lookup: {e}")))?;

    let mut best_scores = HashMap::<EntityId, f32>::new();
    for cand_id in trigram_candidates {
        if let Some(cand_entity) = entity_get(rtxn, keys, cand_id).map_err(OpError::from)? {
            let cand_trigrams = trigrams_of_entity(&cand_entity);
            let score = jaccard(&candidate_trigrams, &cand_trigrams);
            if score >= 0.85 {
                if let Some(survivor) = live_resolve_candidate(rtxn, keys, cand_id)? {
                    best_scores
                        .entry(survivor)
                        .and_modify(|best| *best = best.max(score))
                        .or_insert(score);
                }
            }
        }
    }
    let mut scored: Vec<_> = best_scores.into_iter().collect();
    scored.sort_unstable_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| a.0.to_bytes().cmp(&b.0.to_bytes()))
    });

    Ok(match scored.as_slice() {
        [] => None,
        [(id, conf)] => Some(EntityResolveResponse {
            outcome: ResolutionOutcomeWire::Resolved,
            tier: 2,
            confidence: *conf,
            resolved_entity: id.to_bytes(),
            candidate_ids: Vec::new(),
            audit_id: [0; 16],
            short_form: false,
        }),
        many => Some(EntityResolveResponse {
            outcome: ResolutionOutcomeWire::Ambiguous,
            tier: 2,
            confidence: many[0].1,
            resolved_entity: [0; 16],
            candidate_ids: many.iter().map(|(id, _)| id.to_bytes()).collect(),
            audit_id: [0; 16],
            short_form: false,
        }),
    })
}

/// Confidence of a short form that keeps every word of the name it
/// shortens; a short form reports this times the share of the name's words
/// it keeps, so it always ranks below an exact name or alias (`1.0`).
const SHORT_FORM_CONFIDENCE: f32 = 0.9;

/// Confidence of a candidate that names an entity exactly once its leading
/// common words are set aside ("the patient" for "Patient").
const STRIPPED_SURFACE_CONFIDENCE: f32 = 0.9;

/// Tier 2's short-form rule: a candidate whose tokens are a strict subset of
/// exactly one live entity's name or alias, keeping a word written as a name,
/// resolves to it, flagged as a short form at [`SHORT_FORM_CONFIDENCE`] times
/// the share of the closest spelling's words it keeps ("Acme" of "Acme
/// Corp": 0.45); otherwise the entities that extend it are listed as
/// ambiguous short-form candidates; `None` when none does.
fn resolve_short_form(
    rtxn: &redb::ReadTransaction,
    keys: &dyn EntityKeys,
    scope: brain_metadata::RowScope,
    entity_type: Option<EntityTypeId>,
    candidate: &str,
) -> Result<Option<EntityResolveResponse>, OpError> {
    use brain_metadata::entity::ops::{entity_resolve_short_form, ShortFormMatch};
    Ok(
        match entity_resolve_short_form(rtxn, keys, scope, entity_type, candidate)
            .map_err(OpError::from)?
        {
            ShortFormMatch::None => None,
            ShortFormMatch::Unique { entity, share } => Some(EntityResolveResponse {
                outcome: ResolutionOutcomeWire::Resolved,
                tier: 2,
                confidence: SHORT_FORM_CONFIDENCE * share.fraction(),
                resolved_entity: entity.to_bytes(),
                candidate_ids: Vec::new(),
                audit_id: [0; 16],
                short_form: true,
            }),
            ShortFormMatch::Candidates(ids) => Some(EntityResolveResponse {
                outcome: ResolutionOutcomeWire::Ambiguous,
                tier: 2,
                confidence: SHORT_FORM_CONFIDENCE,
                resolved_entity: [0; 16],
                candidate_ids: ids.iter().map(|id| id.to_bytes()).collect(),
                audit_id: [0; 16],
                short_form: true,
            }),
        },
    )
}

/// The text tier 3 embeds: the candidate name, then a space and at most the
/// first [`RESOLUTION_CONTEXT_EMBED_CHARS`] characters of the resolution
/// context when there is one.
fn resolution_embed_text(req: &EntityResolveRequest) -> std::borrow::Cow<'_, str> {
    if req.resolution_context.is_empty() {
        return std::borrow::Cow::Borrowed(req.candidate_name.as_str());
    }
    let context = req.resolution_context.as_str();
    let end = context
        .char_indices()
        .nth(RESOLUTION_CONTEXT_EMBED_CHARS)
        .map_or(context.len(), |(offset, _)| offset);
    std::borrow::Cow::Owned(format!("{} {}", req.candidate_name, &context[..end]))
}

/// The tier-3 decision over the `(entity, cosine)` hits of the candidate's embedding.
///
/// The [`ENTITY_RESOLVE_VECTOR_HITS`] highest-scoring hits at or above
/// `EMBEDDING_THRESHOLD` are read in score order. A hit counts only when its
/// row belongs to `scope` and to the type hint (`0` accepts any type), its
/// name is readable, the candidate shares at least
/// `EMBEDDING_LEXICAL_CORROBORATION` trigram-Jaccard with that name and its
/// aliases, and it is live; a merged hit counts as its survivor, once. A
/// missing row drops the hit. One counted entity is Resolved at tier 3; two to
/// `EMBEDDING_TOP_K` are Ambiguous with the best score as confidence; none is
/// `None`.
fn resolve_by_vector(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    keys: &dyn EntityKeys,
    req: &EntityResolveRequest,
    hits: &[(EntityId, f32)],
) -> Result<Option<EntityResolveResponse>, OpError> {
    let mut ranked: Vec<(EntityId, f32)> = hits
        .iter()
        .copied()
        .filter(|(_, score)| *score >= EMBEDDING_THRESHOLD)
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked.truncate(ENTITY_RESOLVE_VECTOR_HITS);

    let type_hint = req.entity_type_hint;
    let candidate_trigrams = extract_trigrams(&normalize_name(&req.candidate_name));
    let mut in_band: Vec<(EntityId, f32)> = Vec::with_capacity(EMBEDDING_TOP_K);
    for (id, score) in ranked {
        let Some((ns, space, ty)) = entity_scope_and_type(rtxn, id) else {
            continue;
        };
        let scope_ok = ns == scope.namespace_id && space == scope.space_id_bytes;
        let type_ok = type_hint == 0 || ty == type_hint;
        if !(scope_ok && type_ok) {
            continue;
        }
        // An embedding hit alone aliases unrelated short names: the
        // candidate must also share trigrams with the entity's readable
        // name and aliases.
        let Some(cand_entity) = entity_get(rtxn, keys, id).map_err(OpError::from)? else {
            continue;
        };
        if cand_entity.canonical_name.is_none() {
            continue;
        }
        let cand_trigrams = trigrams_of_entity(&cand_entity);
        if jaccard(&candidate_trigrams, &cand_trigrams) < EMBEDDING_LEXICAL_CORROBORATION {
            continue;
        }
        let Some(survivor) = live_resolve_candidate(rtxn, keys, id)? else {
            continue;
        };
        if in_band.iter().any(|(id, _)| *id == survivor) {
            continue;
        }
        in_band.push((survivor, score));
        if in_band.len() == EMBEDDING_TOP_K {
            break;
        }
    }

    Ok(match in_band.as_slice() {
        [] => None,
        [(id, score)] => Some(EntityResolveResponse {
            outcome: ResolutionOutcomeWire::Resolved,
            tier: 3,
            confidence: *score,
            resolved_entity: id.to_bytes(),
            candidate_ids: Vec::new(),
            audit_id: [0; 16],
            short_form: false,
        }),
        many => Some(EntityResolveResponse {
            outcome: ResolutionOutcomeWire::Ambiguous,
            tier: 3,
            confidence: many[0].1,
            resolved_entity: [0; 16],
            candidate_ids: many.iter().map(|(id, _)| id.to_bytes()).collect(),
            audit_id: [0; 16],
            short_form: false,
        }),
    })
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Normalize per `brain-metadata::entity::ops::normalize_name`. Inlined
/// here to avoid threading the metadata crate into the wire types.
fn normalize_name(s: &str) -> String {
    brain_metadata::entity::ops::normalize_name(s)
}

fn entity_to_view(e: &Entity) -> EntityView {
    let merged_into = e.merged_into.map(|id| id.to_bytes()).unwrap_or([0u8; 16]);
    EntityView {
        entity_id: e.id.to_bytes(),
        entity_type_id: e.entity_type.raw(),
        kind: e.kind.clone().map(String::from),
        canonical_name: e.canonical_name.clone(),
        normalized_name: e.normalized_name.clone(),
        aliases: e.aliases.clone(),
        attributes_blob: e.attributes.as_bytes().to_vec(),
        mention_count: e.mention_count,
        created_at_unix_nanos: e.created_at_unix_nanos,
        updated_at_unix_nanos: e.updated_at_unix_nanos,
        merged_into,
        embedding_version: e.embedding_version,
        flags: e.flags,
    }
}

// Entity error classification lives in `OpError`'s `From<EntityOpError>`
// impl (crate::error) — handlers use `OpError::from`.

/// ENTITY_TYPE_LIST of one store's read transaction: one page of the entity
/// types of `scope` in name order, each with its id and qualified name. A
/// type is declared when the active schema document of `namespace_name`
/// names it.
///
/// # Errors
/// `InvalidField` naming `limit` outside `1..=ENTITY_TYPE_LIST_MAX_LIMIT` or
/// naming a `cursor` that is not a type name; Internal when the type
/// registry does not read.
pub fn entity_type_list_in(
    rtxn: &redb::ReadTransaction,
    scope: brain_metadata::RowScope,
    namespace_name: &str,
    req: EntityTypeListRequest,
) -> Result<EntityTypeListResponseFrame, OpError> {
    let limit = page_limit(req.limit, ENTITY_TYPE_LIST_MAX_LIMIT)?;
    let after = name_cursor(&req.cursor)?;
    let type_scope = brain_metadata::TypeScope::space(scope.namespace_id, scope.space_id_bytes);
    let (rows, next) = brain_metadata::entity_type_list_scoped(
        rtxn,
        type_scope,
        after,
        limit,
        ENTITY_TYPE_LIST_MAX_SCAN,
    )
    .map_err(|e| OpError::Internal(format!("entity_type_list: {e}")))?
    .into_parts();

    // Declared means "named by the active schema document", which is the
    // only thing that distinguishes a type an operator can promote or drop
    // from one a single sentence produced. An empty attribute blob does not
    // say it: a declared type with no attributes has one too.
    let declared =
        brain_metadata::declared_entity_type_names(rtxn, namespace_name).unwrap_or_default();

    let mut qnames = brain_metadata::EntityTypeQnames::new();
    let items: Vec<EntityTypeListItem> = rows
        .into_iter()
        .map(|r| EntityTypeListItem {
            type_qname: qnames.resolve(rtxn, r.entity_type_id),
            declared: declared.contains(&r.name),
            entity_type_id: r.entity_type_id,
            created_at_unix_nanos: r.created_at_unix_nanos,
        })
        .collect();
    Ok(EntityTypeListResponseFrame {
        items,
        next_cursor: next.map(String::into_bytes).unwrap_or_default(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::{EntityType, MemoryId, NamespaceId, SessionId};
    use brain_metadata::entity::ops::{entity_put, MentionWrite};
    use brain_metadata::tables::entity_mention::{
        fixture_entity_keys, AttributeIntent, MentionPayload, FIXTURE_SUBJECT,
    };
    use brain_metadata::{MetadataDb, RowScope};

    /// A fresh store whose system namespace declares the fixture entity
    /// types, so `Person` is [`EntityType::PERSON_ID`].
    fn fixture_store(dir: &tempfile::TempDir) -> MetadataDb {
        brain_metadata::test_support::open_fixture_store(
            dir.path().join("metadata.redb"),
            NamespaceId::SYSTEM.raw(),
        )
    }

    #[test]
    fn resolve_enforces_resolution_context_byte_cap() {
        let dir = tempfile::tempdir().unwrap();
        let store = fixture_store(&dir);
        let keys = fixture_entity_keys();
        let scope = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xAB; 16]);
        let rtxn = store.read_txn().unwrap();
        let at_cap = "é".repeat(RESOLUTION_CONTEXT_MAX_BYTES / 2);
        let request = |resolution_context| EntityResolveRequest {
            candidate_name: "Unknown candidate".into(),
            resolution_context,
            entity_type_hint: 0,
            allow_create: false,
            act_as: None,
        };

        let response = entity_resolve_in(&rtxn, scope, &keys, request(at_cap.clone())).unwrap();
        assert!(matches!(response.outcome, ResolutionOutcomeWire::NotFound));

        let err = entity_resolve_in(&rtxn, scope, &keys, request(at_cap + "x")).unwrap_err();
        assert!(matches!(
            err,
            OpError::InvalidField { field, .. } if field == "resolution_context"
        ));
    }

    #[test]
    fn list_enforces_name_prefix_byte_cap() {
        let dir = tempfile::tempdir().unwrap();
        let store = fixture_store(&dir);
        let keys = fixture_entity_keys();
        let scope = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xAB; 16]);
        let rtxn = store.read_txn().unwrap();
        let at_cap = "é".repeat(NAME_PREFIX_MAX_BYTES / 2);
        let request = |name_prefix| EntityListRequest {
            entity_type_id: EntityType::PERSON_ID.raw(),
            name_prefix,
            kind: String::new(),
            mention_count_min: 0,
            include_tombstoned: false,
            include_merged: false,
            limit: 1,
            cursor: Vec::new(),
            act_as: None,
        };

        let response = entity_list_in(&rtxn, scope, &keys, request(at_cap.clone())).unwrap();
        assert!(response.items.is_empty());

        let err = entity_list_in(&rtxn, scope, &keys, request(at_cap + "x")).unwrap_err();
        assert!(matches!(
            err,
            OpError::InvalidField { field, .. } if field == "name_prefix"
        ));
    }

    #[test]
    fn list_keeps_only_entities_of_the_asked_kind() {
        let dir = tempfile::tempdir().unwrap();
        let store = fixture_store(&dir);
        let keys = fixture_entity_keys();
        let scope = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xAB; 16]);
        // A chat participant, a clinic, a depot and an entity with no labelled evidence.
        let seeded = [
            ("Imani", Some("person")),
            ("Northside Clinic", Some("organization")),
            ("Depot 7", Some("place")),
            ("the blue folder", None),
        ];
        let mut ids = Vec::new();
        {
            let wtxn = store.write_txn().unwrap();
            for (name, kind) in seeded {
                let id = EntityId::new();
                let mention = MentionWrite {
                    subject: Some(FIXTURE_SUBJECT),
                    session: SessionId::NONE,
                    memory_id: MemoryId::from_raw(1),
                    recorded_at_unix_nanos: 1,
                    payload: MentionPayload::new(name, AttributeIntent::Set(Vec::new())),
                };
                let kind = kind.and_then(brain_core::EntityKind::new);
                brain_metadata::entity::ops::put_assertion_entity(
                    &wtxn,
                    &keys,
                    scope,
                    id,
                    EntityType::PERSON_ID,
                    kind.as_ref(),
                    &mention,
                )
                .unwrap();
                ids.push(id.to_bytes());
            }
            wtxn.commit().unwrap();
        }
        let rtxn = store.read_txn().unwrap();
        let list = |kind: &str| {
            entity_list_in(
                &rtxn,
                scope,
                &keys,
                EntityListRequest {
                    entity_type_id: 0,
                    name_prefix: String::new(),
                    kind: kind.into(),
                    mention_count_min: 0,
                    include_tombstoned: false,
                    include_merged: false,
                    limit: 100,
                    cursor: Vec::new(),
                    act_as: None,
                },
            )
            .map(|frame| {
                frame
                    .items
                    .iter()
                    .map(|item| item.entity.entity_id)
                    .collect::<Vec<_>>()
            })
        };
        assert_eq!(list("person").unwrap(), vec![ids[0]]);
        // A label key with its schema namespace names the same kind.
        assert_eq!(list("brain:place").unwrap(), vec![ids[2]]);
        assert_eq!(list("").unwrap().len(), 4);
        assert!(list("vehicle").unwrap().is_empty());
        assert!(matches!(
            list(&"k".repeat(65)),
            Err(OpError::InvalidRequest(_))
        ));
    }

    #[test]
    fn list_cuts_large_attribute_pages_and_resumes_without_gaps() {
        let dir = tempfile::tempdir().unwrap();
        let store = fixture_store(&dir);
        let keys = fixture_entity_keys();
        let scope = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xAB; 16]);
        let entity_type = EntityType::PERSON_ID;
        let mut expected = Vec::new();
        {
            let wtxn = store.write_txn().unwrap();
            for n in 0..140 {
                let id = EntityId::new();
                let mention = MentionWrite {
                    subject: Some(FIXTURE_SUBJECT),
                    session: SessionId::NONE,
                    memory_id: MemoryId::from_raw(1),
                    recorded_at_unix_nanos: 1,
                    payload: MentionPayload::new(
                        format!("Person {n}"),
                        AttributeIntent::Set(vec![u8::MAX; EntityAttributes::MAX_BYTES]),
                    ),
                };
                entity_put(&wtxn, &keys, scope, id, entity_type, &mention).unwrap();
                expected.push(id.to_bytes());
            }
            wtxn.commit().unwrap();
        }
        expected.sort_unstable();
        let rtxn = store.read_txn().unwrap();

        let mut cursor = Vec::new();
        let mut seen = Vec::new();
        loop {
            let request = EntityListRequest {
                entity_type_id: entity_type.raw(),
                name_prefix: String::new(),
                kind: String::new(),
                mention_count_min: 0,
                include_tombstoned: false,
                include_merged: false,
                limit: 1000,
                cursor,
                act_as: None,
            };
            let response = entity_list_in(&rtxn, scope, &keys, request).unwrap();
            if seen.is_empty() {
                assert!(!response.next_cursor.is_empty());
            }
            assert!(!response.items.is_empty());
            assert_eq!(response.cumulative_count as usize, response.items.len());
            for item in &response.items {
                assert_eq!(
                    item.entity.attributes_blob.len(),
                    EntityAttributes::MAX_BYTES
                );
                seen.push(item.entity.entity_id);
            }
            assert!(expected.starts_with(&seen));
            cursor = response.next_cursor.clone();
            let encoded = brain_protocol::ResponseBody::EntityList(response).encode();
            assert!(encoded.len() <= brain_protocol::MAX_PAYLOAD_BYTES);
            if cursor.is_empty() {
                break;
            }
        }
        assert_eq!(seen, expected);
    }

    #[test]
    fn list_without_a_type_filter_pages_every_kind_of_entity_once() {
        let dir = tempfile::tempdir().unwrap();
        let store = fixture_store(&dir);
        let keys = fixture_entity_keys();
        let scope = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xAB; 16]);
        let other = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xCD; 16]);
        let named = |spelling: &str| MentionWrite {
            subject: Some(FIXTURE_SUBJECT),
            session: SessionId::NONE,
            memory_id: MemoryId::from_raw(1),
            recorded_at_unix_nanos: 1,
            payload: MentionPayload::new(spelling.to_owned(), AttributeIntent::Set(Vec::new())),
        };
        // Ticket, clinical, contract and sensor names under their detection
        // kinds, one declared-type entity, and a foreign space's entity.
        let open = [
            ("payments-api", Some("thing")),
            ("Dr. Imani", Some("person")),
            ("Novum Ltd", Some("organization")),
            ("Lake Kivu", Some("place")),
            ("pump P-7 housing", None),
        ];
        let mut expected = Vec::new();
        {
            let wtxn = store.write_txn().unwrap();
            for (spelling, kind) in open {
                let id = EntityId::new();
                let kind = kind.and_then(brain_core::EntityKind::new);
                brain_metadata::entity::ops::put_assertion_entity(
                    &wtxn,
                    &keys,
                    scope,
                    id,
                    brain_metadata::entity::ops::OPEN_ASSERTION_ENTITY_TYPE,
                    kind.as_ref(),
                    &named(spelling),
                )
                .unwrap();
                expected.push((0, id.to_bytes(), kind.map(String::from)));
            }
            let declared = EntityId::new();
            entity_put(
                &wtxn,
                &keys,
                scope,
                declared,
                EntityType::PERSON_ID,
                &named("Ana Lima"),
            )
            .unwrap();
            expected.push((EntityType::PERSON_ID.raw(), declared.to_bytes(), None));
            entity_put(
                &wtxn,
                &keys,
                other,
                EntityId::new(),
                EntityType::PERSON_ID,
                &named("Foreign"),
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        expected.sort_unstable();
        let rtxn = store.read_txn().unwrap();

        let mut cursor = Vec::new();
        let mut seen = Vec::new();
        let mut pages = 0;
        loop {
            let request = EntityListRequest {
                entity_type_id: 0,
                name_prefix: String::new(),
                kind: String::new(),
                mention_count_min: 0,
                include_tombstoned: false,
                include_merged: false,
                limit: 2,
                cursor,
                act_as: None,
            };
            let response = entity_list_in(&rtxn, scope, &keys, request).unwrap();
            pages += 1;
            assert!(response.items.len() <= 2);
            seen.extend(response.items.into_iter().map(|item| {
                (
                    item.entity.entity_type_id,
                    item.entity.entity_id,
                    item.entity.kind,
                )
            }));
            cursor = response.next_cursor;
            if cursor.is_empty() {
                break;
            }
        }
        assert_eq!(seen, expected);
        assert_eq!(pages, 3);

        let foreign = cursor::encode_keyed(other, (0, [0; 16]));
        let request = EntityListRequest {
            entity_type_id: 0,
            name_prefix: String::new(),
            kind: String::new(),
            mention_count_min: 0,
            include_tombstoned: false,
            include_merged: false,
            limit: 2,
            cursor: foreign,
            act_as: None,
        };
        assert!(matches!(
            entity_list_in(&rtxn, scope, &keys, request),
            Err(OpError::InvalidRequest(_))
        ));
    }

    /// A name at the cap is accepted; one byte past it is refused as a
    /// client-actionable error. The bound matches the one `ENTITY_RESOLVE`
    /// already enforces on `candidate_name`, so every stored name stays
    /// resolvable by name.
    #[test]
    fn canonical_name_cap_is_enforced_at_the_boundary() {
        let at_cap = "x".repeat(ENTITY_NAME_MAX_BYTES);
        assert!(check_entity_name("canonical_name", &at_cap).is_ok());

        let over = "x".repeat(ENTITY_NAME_MAX_BYTES + 1);
        let err = check_entity_name("canonical_name", &over).expect_err("over-cap name must fail");
        let OpError::InvalidField { field, .. } = err else {
            panic!("an over-cap name must name the offending field");
        };
        assert_eq!(field, "canonical_name");
    }

    /// An empty or whitespace-only name is refused before the length check.
    #[test]
    fn blank_canonical_name_is_refused() {
        assert!(matches!(
            check_entity_name("canonical_name", "   "),
            Err(OpError::InvalidRequest(_))
        ));
    }

    #[test]
    fn create_request_shape_leaves_aliases_to_the_space_bounds() {
        let req = EntityCreateRequest {
            entity_type_id: EntityType::PERSON_ID.raw(),
            canonical_name: "Priya Patel".into(),
            aliases: vec!["Priya".into(), "P. Patel".into()],
            attributes_blob: Vec::new(),
            session_id: 0,
            act_as: None,
        };
        assert!(validate_entity_create_request(&req).is_ok());
    }

    #[test]
    fn resolve_tier3_rule_accepts_any_type_without_a_hint() {
        let dir = tempfile::tempdir().unwrap();
        let db = fixture_store(&dir);
        let keys = fixture_entity_keys();
        let scope = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xAB; 16]);
        let id = EntityId::new();
        let wtxn = db.write_txn().unwrap();
        entity_put(
            &wtxn,
            &keys,
            scope,
            id,
            EntityType::PERSON_ID,
            &MentionWrite::named(
                FIXTURE_SUBJECT,
                SessionId::NONE,
                MemoryId::from_raw(1),
                1,
                "Priya Patel",
            ),
        )
        .unwrap();
        wtxn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        let request = |entity_type_hint| EntityResolveRequest {
            candidate_name: "Priya Patell".into(),
            resolution_context: String::new(),
            entity_type_hint,
            allow_create: false,
            act_as: None,
        };

        // The namespace path's rule: no hint accepts the entity of any type.
        let answer = resolve_by_vector(&rtxn, scope, &keys, &request(0), &[(id, 0.9)])
            .unwrap()
            .expect("an in-band hit of any type counts without a hint");
        assert_eq!(answer.outcome, ResolutionOutcomeWire::Resolved);
        assert_eq!(answer.tier, 3);

        // Without a hint the exact tiers alone decide a resolve.
        let answer =
            entity_resolve_by_vector_in(&rtxn, scope, &keys, &request(0), &[(id, 0.9)]).unwrap();
        assert_eq!(answer.outcome, ResolutionOutcomeWire::NotFound);
        let person = EntityType::PERSON_ID.raw();
        let answer =
            entity_resolve_by_vector_in(&rtxn, scope, &keys, &request(person), &[(id, 0.9)])
                .unwrap();
        assert_eq!(answer.resolved_entity, id.to_bytes());
        let error = entity_resolve_by_vector_in(
            &rtxn,
            scope,
            &keys,
            &EntityResolveRequest {
                candidate_name: " ".into(),
                ..request(person)
            },
            &[(id, 0.9)],
        )
        .unwrap_err();
        assert!(matches!(error, OpError::InvalidRequest(_)), "{error:?}");
    }

    #[test]
    fn get_reports_live_in_scope_duplicate_candidates_from_both_sides() {
        use brain_metadata::entity::duplicates::{merge_proposal_put, MergeProposal, ProposalRule};
        use brain_metadata::entity::ops::entity_tombstone;

        let dir = tempfile::tempdir().unwrap();
        let db = fixture_store(&dir);
        let keys = fixture_entity_keys();
        let scope = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xAB; 16]);
        let other_space = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xCD; 16]);
        let wtxn = db.write_txn().unwrap();
        let put = |scope, name: &str| {
            let id = EntityId::new();
            entity_put(
                &wtxn,
                &keys,
                scope,
                id,
                EntityType::PERSON_ID,
                &MentionWrite::named(
                    FIXTURE_SUBJECT,
                    SessionId::NONE,
                    MemoryId::from_raw(1),
                    1,
                    name,
                ),
            )
            .unwrap();
            id
        };
        let propose = |new_entity, candidate| {
            let proposal = MergeProposal {
                candidate,
                score: 6_000,
                rule: ProposalRule::Extraction,
                at_unix_nanos: 1,
            };
            merge_proposal_put(&wtxn, new_entity, proposal).unwrap();
        };
        let nair = put(scope, "Priya Nair");
        let priya = put(scope, "Priya");
        let gone = put(scope, "P. Nair");
        let foreign = put(other_space, "Priya N.");
        let solo = put(scope, "Priya S.");
        propose(priya, nair);
        propose(priya, solo);
        propose(priya, gone);
        propose(priya, foreign);
        entity_tombstone(&wtxn, &keys, gone).unwrap();
        let proposers: Vec<EntityId> = (0..MAX_DUPLICATE_CANDIDATES)
            .map(|i| put(scope, &format!("Nair {i}")))
            .collect();
        for proposer in &proposers {
            propose(*proposer, nair);
        }
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let get = |id: EntityId| {
            let req = EntityGetRequest {
                entity_id: id.to_bytes(),
                act_as: None,
            };
            entity_get_in(&rtxn, scope, &keys, req)
                .unwrap()
                .duplicate_candidates
        };
        let mut of_priya = get(priya);
        of_priya.sort_unstable();
        let mut expected = vec![nair.to_bytes(), solo.to_bytes()];
        expected.sort_unstable();
        assert_eq!(
            of_priya, expected,
            "a tombstoned or out-of-space candidate is never reported"
        );
        assert_eq!(
            get(solo),
            vec![priya.to_bytes()],
            "the proposing side is reported for the candidate"
        );
        let of_nair = get(nair);
        assert_eq!(of_nair.len(), MAX_DUPLICATE_CANDIDATES, "capped");
        assert!(of_nair.iter().all(|id| {
            *id == priya.to_bytes() || proposers.iter().any(|p| p.to_bytes() == *id)
        }));
        assert_eq!(get(proposers[0]), vec![nair.to_bytes()]);
    }

    /// Puts each `(spellings, type)` as one entity of `scope`: the first
    /// spelling names it, the rest are its aliases.
    fn put_named(
        db: &MetadataDb,
        scope: RowScope,
        entities: &[(&[&str], EntityTypeId)],
    ) -> Vec<EntityId> {
        use brain_metadata::entity::ops::{entity_mention_record, put_assertion_entity};
        let keys = fixture_entity_keys();
        let wtxn = db.write_txn().unwrap();
        let mention = |spelling: &str| {
            MentionWrite::named(
                FIXTURE_SUBJECT,
                SessionId::NONE,
                MemoryId::from_raw(1),
                1,
                spelling,
            )
        };
        let ids = entities
            .iter()
            .map(|(spellings, entity_type)| {
                let id = EntityId::new();
                if entity_type.raw() == 0 {
                    put_assertion_entity(
                        &wtxn,
                        &keys,
                        scope,
                        id,
                        *entity_type,
                        None,
                        &mention(spellings[0]),
                    )
                    .unwrap();
                } else {
                    entity_put(
                        &wtxn,
                        &keys,
                        scope,
                        id,
                        *entity_type,
                        &mention(spellings[0]),
                    )
                    .unwrap();
                }
                for alias in &spellings[1..] {
                    entity_mention_record(&wtxn, &keys, id, &mention(alias)).unwrap();
                }
                id
            })
            .collect();
        wtxn.commit().unwrap();
        ids
    }

    fn resolve(
        db: &MetadataDb,
        scope: RowScope,
        name: &str,
        entity_type_hint: u32,
    ) -> EntityResolveResponse {
        let rtxn = db.read_txn().unwrap();
        entity_resolve_in(
            &rtxn,
            scope,
            &fixture_entity_keys(),
            EntityResolveRequest {
                candidate_name: name.into(),
                resolution_context: String::new(),
                entity_type_hint,
                allow_create: false,
                act_as: None,
            },
        )
        .unwrap()
    }

    #[test]
    fn a_short_form_resolves_to_the_one_entity_whose_name_it_shortens_in_any_domain() {
        let dir = tempfile::tempdir().unwrap();
        let db = fixture_store(&dir);
        let scope = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xAB; 16]);
        let open = EntityTypeId(0);
        let ids = put_named(
            &db,
            scope,
            &[
                (&["Acme Corp"], open),
                (&["Maria Chen"], open),
                (&["Sensor T-12"], open),
                (&["Robert Smith", "Bob Smith"], open),
                (&["Hôpital Saint Louis"], open),
            ],
        );
        for (surface, expected) in [
            ("Acme", ids[0]),
            ("maria", ids[1]),
            ("CHEN", ids[1]),
            ("T-12", ids[2]),
            ("Bob", ids[3]),
            ("hôpital louis", ids[4]),
        ] {
            let answer = resolve(&db, scope, surface, 0);
            assert_eq!(answer.outcome, ResolutionOutcomeWire::Resolved, "{surface}");
            assert_eq!(answer.resolved_entity, expected.to_bytes(), "{surface}");
            assert_eq!(answer.tier, 2, "{surface}");
        }
        // An exact name keeps tier 1; a surface that adds a token, or shares
        // only part of one, names nothing.
        assert_eq!(resolve(&db, scope, "Maria Chen", 0).tier, 1);
        for surface in ["Acme Corp Ltd", "Mari", "Acme Inc"] {
            assert_eq!(
                resolve(&db, scope, surface, 0).outcome,
                ResolutionOutcomeWire::NotFound,
                "{surface}"
            );
        }
    }

    #[test]
    fn a_short_form_says_so_and_is_as_confident_as_the_share_of_the_name_it_keeps() {
        let dir = tempfile::tempdir().unwrap();
        let db = fixture_store(&dir);
        let scope = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xAB; 16]);
        let open = EntityTypeId(0);
        put_named(
            &db,
            scope,
            &[
                (&["Acme Corp"], open),
                (&["Maria Chen"], open),
                (&["Hôpital Saint Louis"], open),
                (&["Robert Smith", "Bob Smith"], open),
            ],
        );
        for (surface, kept) in [
            ("Acme", 0.5),
            ("Maria", 0.5),
            ("hôpital louis", 2.0 / 3.0),
            ("Hôpital", 1.0 / 3.0),
            ("Bob", 0.5),
        ] {
            let answer = resolve(&db, scope, surface, 0);
            assert_eq!(answer.outcome, ResolutionOutcomeWire::Resolved, "{surface}");
            assert!(answer.short_form, "{surface}");
            assert!(
                (answer.confidence - 0.9 * kept).abs() < 1e-6,
                "{surface}: {}",
                answer.confidence
            );
        }
        // An exact name or alias is no short form and outranks every one.
        for surface in ["Acme Corp", "Bob Smith"] {
            let answer = resolve(&db, scope, surface, 0);
            assert_eq!(answer.outcome, ResolutionOutcomeWire::Resolved, "{surface}");
            assert!(!answer.short_form, "{surface}");
            assert!((answer.confidence - 1.0).abs() < f32::EPSILON, "{surface}");
        }
    }

    #[test]
    fn a_short_form_of_several_entities_returns_them_as_candidates() {
        let dir = tempfile::tempdir().unwrap();
        let db = fixture_store(&dir);
        let scope = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xAB; 16]);
        let open = EntityTypeId(0);
        let ids = put_named(
            &db,
            scope,
            &[
                (&["Maria Chen"], open),
                (&["Maria Lopez"], open),
                (&["payments-api"], open),
                (&["Warehouse B"], open),
                (&["Warehouse C"], open),
            ],
        );
        for (surface, expected) in [("Maria", [ids[0], ids[1]]), ("warehouse", [ids[3], ids[4]])] {
            let answer = resolve(&db, scope, surface, 0);
            assert_eq!(
                answer.outcome,
                ResolutionOutcomeWire::Ambiguous,
                "{surface}"
            );
            assert_eq!(answer.resolved_entity, [0; 16], "{surface}");
            let mut expected = expected.map(|id| id.to_bytes()).to_vec();
            expected.sort_unstable();
            assert_eq!(answer.candidate_ids, expected, "{surface}");
        }
        // Another space's entities are never candidates.
        let other = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xCD; 16]);
        assert_eq!(
            resolve(&db, other, "Maria", 0).outcome,
            ResolutionOutcomeWire::NotFound
        );
    }

    #[test]
    fn a_typed_short_form_resolves_within_its_hinted_type() {
        let dir = tempfile::tempdir().unwrap();
        let db = fixture_store(&dir);
        let scope = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xAB; 16]);
        let ids = put_named(&db, scope, &[(&["Priya Patel"], EntityType::PERSON_ID)]);
        let answer = resolve(&db, scope, "Priya", EntityType::PERSON_ID.raw());
        assert_eq!(answer.outcome, ResolutionOutcomeWire::Resolved);
        assert_eq!(answer.resolved_entity, ids[0].to_bytes());
        assert_eq!(answer.tier, 2);
    }

    #[test]
    fn a_generic_word_alone_lists_the_longer_name_as_a_candidate_in_any_domain() {
        let dir = tempfile::tempdir().unwrap();
        let db = fixture_store(&dir);
        let scope = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xAB; 16]);
        let open = EntityTypeId(0);
        // Logistics, operations and clinical names whose short forms are a
        // common word, beside names whose short forms are proper names.
        let ids = put_named(
            &db,
            scope,
            &[
                (&["warehouse B"], open),
                (&["payments-api on-call rotation"], open),
                (&["cardiology ward 3"], open),
                (&["Acme Corp"], open),
                (&["Sensor T-12"], open),
            ],
        );
        for (surface, expected) in [
            ("warehouse", ids[0]),
            ("Warehouse", ids[0]),
            ("rotation", ids[1]),
            ("on-call rotation", ids[1]),
            ("ward", ids[2]),
        ] {
            let answer = resolve(&db, scope, surface, 0);
            assert_eq!(
                answer.outcome,
                ResolutionOutcomeWire::Ambiguous,
                "{surface}"
            );
            assert_eq!(answer.resolved_entity, [0; 16], "{surface}");
            assert_eq!(answer.candidate_ids, vec![expected.to_bytes()], "{surface}");
        }
        // A short form keeping a word written as a name still names its entity.
        for (surface, expected) in [
            ("B", ids[0]),
            ("ward 3", ids[2]),
            ("Acme", ids[3]),
            ("T-12", ids[4]),
        ] {
            let answer = resolve(&db, scope, surface, 0);
            assert_eq!(answer.outcome, ResolutionOutcomeWire::Resolved, "{surface}");
            assert_eq!(answer.resolved_entity, expected.to_bytes(), "{surface}");
        }
    }

    /// Files each text as one memory of `scope`'s lexical index.
    fn index_texts(db: &MetadataDb, scope: RowScope, texts: &[&str]) {
        use brain_metadata::LexicalAnalyzer;
        use brain_planner::executor::ProcessLexicalAnalyzer;
        let wtxn = db.write_txn().unwrap();
        let key = brain_metadata::ensure_lexical_key(
            &wtxn,
            Some(&fixture_entity_keys()),
            scope.namespace_id,
            scope.space(),
        )
        .unwrap();
        for (slot, text) in (1..).zip(texts) {
            let mut terms = Vec::new();
            ProcessLexicalAnalyzer.terms(text, &mut terms);
            let digests: Vec<_> = terms.iter().map(|term| key.digest(term)).collect();
            brain_metadata::insert_terms(&wtxn, MemoryId::from_raw(slot), &digests).unwrap();
        }
        wtxn.commit().unwrap();
    }

    #[test]
    fn leading_words_most_memories_use_are_set_aside_before_resolving_in_any_language() {
        let dir = tempfile::tempdir().unwrap();
        let db = fixture_store(&dir);
        let scope = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xAB; 16]);
        let open = EntityTypeId(0);
        // Clinical notes, lease notes in Spanish, and sensor logs: "the" and
        // "el" are each in half of the memories; every other word is rarer.
        index_texts(
            &db,
            scope,
            &[
                "The patient reports chest pain since Tuesday.",
                "The sensor in warehouse B read 37.5 C at 14:02.",
                "El inquilino pagó la renta de marzo.",
                "El contrato vence en abril.",
            ],
        );
        let ids = put_named(
            &db,
            scope,
            &[
                (&["Patient"], open),
                (&["inquilino"], open),
                (&["Sensor T-12"], open),
                (&["Maria Chen"], open),
            ],
        );
        for (surface, expected) in [("the patient", ids[0]), ("El inquilino", ids[1])] {
            let answer = resolve(&db, scope, surface, 0);
            assert_eq!(answer.outcome, ResolutionOutcomeWire::Resolved, "{surface}");
            assert_eq!(answer.resolved_entity, expected.to_bytes(), "{surface}");
            assert_eq!(answer.tier, 2, "{surface}");
        }
        // The rest is only a short form: its entity is a candidate, not a match.
        let answer = resolve(&db, scope, "the sensor", 0);
        assert_eq!(answer.outcome, ResolutionOutcomeWire::Ambiguous);
        assert_eq!(answer.candidate_ids, vec![ids[2].to_bytes()]);
        // A rare or unseen leading word is part of the name: nothing is set aside.
        for surface in ["John Chen", "pagó inquilino"] {
            let answer = resolve(&db, scope, surface, 0);
            assert_ne!(answer.outcome, ResolutionOutcomeWire::Resolved, "{surface}");
        }
        // A space without a lexical index sets nothing aside.
        let other = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xCD; 16]);
        put_named(&db, other, &[(&["Patient"], open)]);
        assert_eq!(
            resolve(&db, other, "the patient", 0).outcome,
            ResolutionOutcomeWire::NotFound
        );
    }
}
