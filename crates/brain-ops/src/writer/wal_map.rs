//! `Phase → WalPayload` mapping for the unified write path.
//!
//! WAL framing for submit(Write). A phase that maps to a
//! [`WalPayload`] gets WAL durability automatically.
//!
//! ## The ENCODE record's payloads are sealed HERE
//!
//! `UpsertMemory` seals the memory's text and its embedding before the record
//! is built, under the key the memory's subject column names: that subject's
//! data key, or the space-level payload key for a memory that names no
//! contributing end user. The binding is the row's own
//! `space : memory : subject` plus the class's purpose tag — the same binding
//! the row store uses — so replay copies the ciphertext into the row store
//! instead of re-sealing it, and a destroyed subject key reaches the log as
//! well as the store.
//!
//! A write whose payloads cannot be sealed is refused before WAL append.
//!
//! ## Scope
//!
//! Substrate phases with direct typed-payload counterparts:
//! - UpsertMemory → WalPayload::Encode
//! - Link / Unlink → WalPayload::Link / Unlink
//! - UpdateKind / UpdateSession → matching payloads
//! - UpsertRelation / Supersede(Relation) / Tombstone(Relation) → the
//!   first-class relation payloads
//!
//! Multi-phase wrapping in TxnBegin/TxnCommit is handled by the
//! caller (`submit::wal_append_for_write`) — this module just maps
//! each phase to its payload.
//!
//! The entity, statement, schema and registry phases (UpsertEntity /
//! UpdateEntity / RenameEntity / MergeEntities / UnmergeEntities /
//! Tombstone(Entity) / UpsertStatement / Supersede(Statement) /
//! Tombstone(Statement) / UpsertSchema / SpaceCreate / SpaceDelete) are WAL-durable via
//! `WalPayload::PhaseBody`, which carries the rkyv-encoded phase body;
//! recovery decodes and re-applies it.
//!
//! Five phases have no WAL replay: merge proposal approvals and rejections,
//! conflict resolutions, statement voids, and statement retiering. Their
//! durability comes from the metadata commit's fsync.

use brain_core::{EdgeOrigin, NodeRef};
use brain_metadata::recovery::phase_bodies::{
    encode_entity_create, encode_entity_merge, encode_entity_rename, encode_entity_tombstone,
    encode_entity_unmerge, encode_entity_update, encode_schema_update, encode_space_create,
    encode_space_delete, encode_statement_create, encode_statement_supersede,
    encode_statement_tombstone, EntityCreateBody, EntityMergeBody, EntityRenameBody,
    EntityTombstoneBody, EntityUnmergeBody, EntityUpdateBody, MentionBody, SchemaDropTargetBody,
    SchemaUpdateBody, SpaceCreateBody, SpaceDeleteBody, StatementCreateBody,
    StatementSupersedeBody, StatementTombstoneBody,
};
use brain_metadata::tables::entity::EntityMetadata;
use brain_metadata::tables::entity_mention::AttributeIntent;
use brain_metadata::tables::memory_source::{seal_encode_source, MemorySourceError};
use brain_metadata::tables::statement::{metadata_from_statement, EvidenceEntryRow};
use brain_metadata::{MemoryPayloadError, RowScope, SubjectDataKeys};
use brain_protocol::ops::memory::MemorySourceWire;
use brain_storage::wal::kinds::WalRecordKind;
use brain_storage::wal::payload::{
    EncodePayload, LinkPayload, PhaseBodyRecord, RelationLinkPayload, RelationSupersedePayload,
    RelationTombstonePayload, SpaceEncodePayload, SpaceEncodePayloadError, UnlinkPayload,
    UpdateKindPayload, UpdateSessionPayload, WalPayload,
};

use crate::upsert_phase::{
    mention_from_upsert_phase, statement_from_upsert_phase, NO_CITING_MEMORY,
};
use crate::write::{
    Phase, SpaceEncodeIntent, SupersedeReplacement, SupersedeTarget, TombstoneTarget, Write,
};

/// Why a phase was refused before any WAL record was built for it.
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum WalMapError {
    #[error("could not seal ENCODE payloads: {0}")]
    EncodeSeal(#[from] MemoryPayloadError),

    /// A relation's properties could not be sealed, so the relation is not
    /// written.
    #[error("{0}")]
    RelationProperties(#[from] brain_metadata::tables::relation::RelationPropertyError),

    /// A supersede whose target and replacement are different kinds of row.
    /// The valid pairs are relation with relation and statement with
    /// statement; a caller that built any other pair has a bug, and the write
    /// is refused rather than logged as redb-only.
    #[error("supersede pairs a {target} target with a {replacement} replacement")]
    MismatchedSupersede {
        target: &'static str,
        replacement: &'static str,
    },
}

/// Seal memory payloads and relation properties before any WAL append.
///
/// # Errors
/// Returns an error if sealing fails or a supersede pairs different row kinds.
pub fn phase_to_wal_payload(
    phase: &Phase,
    write: &Write,
    keys: Option<&dyn brain_metadata::tables::entity_mention::EntityKeys>,
) -> Result<Option<WalPayload>, WalMapError> {
    use brain_metadata::recovery::relation::encode_properties;
    use brain_metadata::tables::relation::{
        seal_relation_properties, RelationAttribution, RelationPropertyError,
    };

    if let Some(body) = encode_memory_body(
        phase,
        write,
        keys.map(|keys| keys as &dyn SubjectDataKeys),
        [0; 32],
    ) {
        return Ok(Some(WalPayload::Encode(body?)));
    }

    let scope = brain_metadata::RowScope::new(write.namespace, write.space_id);
    Ok(match phase {
        Phase::Supersede {
            target: SupersedeTarget::Relation(old_id),
            replacement: SupersedeReplacement::Relation(new_rel),
            subject,
            ..
        } => {
            // A knowledge-space relation belongs to the tenant: whoever wrote
            // it, it names no end user and seals under the space-level key.
            let attribution = match (subject, keys) {
                (_, Some(keys)) if scope.is_knowledge_space() => {
                    RelationAttribution::Tenant { keys }
                }
                (Some(subject), Some(keys)) => RelationAttribution::Subject {
                    subject: *subject,
                    keys,
                },
                (Some(_), None) if !new_rel.properties_blob.is_empty() => {
                    return Err(RelationPropertyError::Key(
                        brain_metadata::tables::entity_mention::MentionKeyError::NoSubjectKey,
                    )
                    .into());
                }
                _ => RelationAttribution::Unattributed,
            };
            // Seal before append: an unattributed relation is refused without
            // its properties reaching the log.
            let sealed_properties = seal_relation_properties(
                scope,
                new_rel.id,
                new_rel.extracted_at_unix_nanos,
                &new_rel.properties_blob,
                &attribution,
            )?;
            Some(WalPayload::RelationSupersede(RelationSupersedePayload {
                old_relation_id: *old_id,
                new: RelationLinkPayload {
                    relation_id: new_rel.id,
                    from: NodeRef::Entity(new_rel.from_entity),
                    to: NodeRef::Entity(new_rel.to_entity),
                    relation_type_id: new_rel.relation_type,
                    chain_root: new_rel.chain_root,
                    confidence: new_rel.confidence,
                    polarity: new_rel.polarity,
                    modality: new_rel.modality,
                    valid_from_unix_nanos: new_rel.valid_from_unix_nanos,
                    valid_to_unix_nanos: new_rel.valid_to_unix_nanos,
                    supersedes: new_rel.supersedes,
                    evidence: new_rel.evidence.clone(),
                    extractor_id: new_rel.extractor_id.raw(),
                    is_symmetric: new_rel.is_symmetric,
                    sealed_properties: encode_properties(sealed_properties.as_ref()),
                    // The attribution's subject, not the phase's: a knowledge-space
                    // row names no end user, and replay refuses a space seal that
                    // arrives with one.
                    subject: attribution
                        .subject()
                        .map(brain_metadata::tables::entity_mention::SubjectId::to_bytes),
                    extracted_at_unix_nanos: new_rel.extracted_at_unix_nanos,
                    space_id: write.space_id,
                    namespace_id: write.namespace,
                    // Explicit RELATION_SUPERSEDE carries no session on the
                    // phase; the replacement lands in the default session.
                    session_id: brain_core::SessionId::DEFAULT,
                    relation_type_intern_hint: None,
                },
            }))
        }

        Phase::Supersede {
            target: SupersedeTarget::Relation(_),
            replacement: SupersedeReplacement::Statement(_),
            ..
        } => {
            return Err(WalMapError::MismatchedSupersede {
                target: "relation",
                replacement: "statement",
            })
        }
        Phase::Supersede {
            target: SupersedeTarget::Statement(_),
            replacement: SupersedeReplacement::Relation(_),
            ..
        } => {
            return Err(WalMapError::MismatchedSupersede {
                target: "statement",
                replacement: "relation",
            })
        }

        // Relation create rides the first-class RelationLink payload (the
        // edge row + sidecar + evidence index rebuild atomically on
        // recovery). `relation_type_id` is the placeholder on the
        // schemaless path; recovery re-resolves it via the intern hint.
        Phase::UpsertRelation {
            id,
            ty,
            session,
            from,
            to,
            confidence,
            polarity,
            modality,
            evidence_memories,
            is_symmetric,
            extractor,
            properties_blob,
            subject,
            extracted_at_unix_nanos,
            valid_from_unix_nanos,
            valid_to_unix_nanos,
            relation_type_intern_hint,
            ..
        } => {
            // A knowledge-space relation belongs to the tenant: whoever wrote
            // it, it names no end user and seals under the space-level key.
            let attribution = match (subject, keys) {
                (_, Some(keys)) if scope.is_knowledge_space() => {
                    RelationAttribution::Tenant { keys }
                }
                (Some(subject), Some(keys)) => RelationAttribution::Subject {
                    subject: *subject,
                    keys,
                },
                (Some(_), None) if !properties_blob.is_empty() => {
                    return Err(RelationPropertyError::Key(
                        brain_metadata::tables::entity_mention::MentionKeyError::NoSubjectKey,
                    )
                    .into());
                }
                _ => RelationAttribution::Unattributed,
            };
            // Seal before append: an unattributed relation is refused without
            // its properties reaching the log.
            let sealed_properties = seal_relation_properties(
                scope,
                *id,
                *extracted_at_unix_nanos,
                properties_blob,
                &attribution,
            )?;
            Some(WalPayload::RelationLink(RelationLinkPayload {
                relation_id: *id,
                from: NodeRef::Entity(*from),
                to: NodeRef::Entity(*to),
                relation_type_id: *ty,
                chain_root: *id,
                confidence: *confidence,
                polarity: *polarity,
                modality: *modality,
                valid_from_unix_nanos: *valid_from_unix_nanos,
                valid_to_unix_nanos: *valid_to_unix_nanos,
                supersedes: None,
                evidence: evidence_memories.clone(),
                extractor_id: extractor.raw(),
                is_symmetric: *is_symmetric,
                sealed_properties: encode_properties(sealed_properties.as_ref()),
                // The attribution's subject, not the phase's: a knowledge-space
                // row names no end user, and replay refuses a space seal that
                // arrives with one.
                subject: attribution
                    .subject()
                    .map(brain_metadata::tables::entity_mention::SubjectId::to_bytes),
                extracted_at_unix_nanos: *extracted_at_unix_nanos,
                space_id: write.space_id,
                namespace_id: write.namespace,
                session_id: *session,
                relation_type_intern_hint: relation_type_intern_hint.clone(),
            }))
        }

        _ => non_relation_phase_to_wal_payload(phase, write, keys),
    })
}

/// Map a phase to its WAL payload, if one exists.
///
/// `None` means "this phase is not WAL-logged by the unified path
/// today" — either because the payload type doesn't exist yet, or
/// because the phase has no wire-replay semantic (auto-derived edges,
/// audit stamping, slot reclamation).
///
/// Returns owned `WalPayload` — the caller wraps in a `WalRecord` for
/// the WAL sink.
#[must_use]
/// The WAL form of a mention: the four plaintext columns a `FORGET` and an
/// erasure enumerate on, plus the spelling a replay re-seals.
/// The overflow entries a statement phase obliges replay to write.
///
/// Empty for inline evidence, which is the common case and the only one the
/// wire can produce. **Where the row is allocated matters:** the live path
/// writes it in a transaction of its own, BEFORE `statement_create`, and that
/// step journals nothing — so a crash between the two orphans the row and a
/// statement row's presence is no evidence that the row it cites exists.
/// Carrying the entries here is what lets replay write the row under the id
/// `meta` already pins, which keeps the citation from dangling and makes a
/// second replay an overwrite rather than an orphan.
fn overflow_rows(evidence: &crate::write::EvidenceRefPhase) -> Vec<EvidenceEntryRow> {
    match evidence {
        crate::write::EvidenceRefPhase::Inline(_) => Vec::new(),
        crate::write::EvidenceRefPhase::Overflow { entries, .. } => {
            entries.iter().map(EvidenceEntryRow::from_entry).collect()
        }
    }
}

/// [`overflow_rows`] for a fully-built statement, as a `Supersede`
/// replacement carries one.
fn overflow_rows_of(evidence: &brain_core::EvidenceRef) -> Vec<EvidenceEntryRow> {
    match evidence {
        brain_core::EvidenceRef::Inline(_) => Vec::new(),
        // A replacement citing an overflow row carries no entries on this
        // path, so the record would oblige replay to write a row it has no
        // entries for. Nothing builds one: a `Supersede` replacement is
        // assembled from a committed row by a caller that resolves overflow
        // evidence to inline form first.
        brain_core::EvidenceRef::Overflow(_) => Vec::new(),
    }
}

fn mention_body(m: &brain_metadata::entity::ops::MentionWrite) -> MentionBody {
    MentionBody {
        subject: m
            .subject
            .unwrap_or(brain_core::SubjectId::KNOWLEDGE_BASE)
            .to_bytes(),
        session_id: m.session.raw(),
        memory_id: m.memory_id.to_be_bytes(),
        recorded_at_unix_nanos: m.recorded_at_unix_nanos,
        spelling: m.payload.spelling().to_owned(),
        attributes_blob: match m.payload.attribute_intent() {
            AttributeIntent::Set(bytes) => bytes.clone(),
            AttributeIntent::Unchanged => Vec::new(),
        },
    }
}

/// Failure to build the sealed record before WAL admission.
#[derive(Debug, thiserror::Error)]
pub enum SpaceEncodeWalError {
    #[error("expected one ENCODE memory upsert")]
    ExpectedMemoryUpsert,
    #[error("deduplicated ENCODE requires its content digest")]
    MissingContentDigest,
    #[error(transparent)]
    Seal(#[from] MemoryPayloadError),
    #[error(transparent)]
    Source(#[from] MemorySourceError),
    #[error(transparent)]
    Payload(#[from] SpaceEncodePayloadError),
}

/// Seal ENCODE with the payload keys held by the selected generation owner.
pub fn space_encode_to_wal_payload(
    intent: &SpaceEncodeIntent,
    keys: &dyn SubjectDataKeys,
) -> Result<SpaceEncodePayload, SpaceEncodeWalError> {
    let write = intent.write();
    let [phase @ Phase::UpsertMemory {
        deduplicate,
        content_hash,
        subject,
        ..
    }] = write.phases.as_slice()
    else {
        return Err(SpaceEncodeWalError::ExpectedMemoryUpsert);
    };
    if *deduplicate && content_hash.is_none() {
        return Err(SpaceEncodeWalError::MissingContentDigest);
    }
    let sealed_source = intent
        .source()
        .map(|source| {
            seal_encode_source(
                Some(keys),
                RowScope::new(write.namespace, write.space_id),
                intent.memory_id(),
                *subject,
                &MemorySourceWire {
                    client_request_id: source.client_request_id().cloned(),
                    key_id: Some(*source.key_id().as_bytes()),
                },
            )
        })
        .transpose()?;
    let body = encode_memory_body(phase, write, Some(keys), *intent.request_hash())
        .ok_or(SpaceEncodeWalError::ExpectedMemoryUpsert)??;
    let request = intent.request_key();
    let payload = SpaceEncodePayload::new(request.identity(), request.request_id(), body)?;
    match sealed_source {
        Some(source) => Ok(payload.with_sealed_source(source)?),
        None => Ok(payload),
    }
}

fn encode_memory_body(
    phase: &Phase,
    write: &Write,
    keys: Option<&dyn SubjectDataKeys>,
    request_hash: [u8; 32],
) -> Option<Result<EncodePayload, MemoryPayloadError>> {
    let Phase::UpsertMemory {
        id,
        text,
        source_context,
        vector,
        kind,
        salience,
        session_id,
        subject,
        tier,
        embedding_model_fp,
        content_hash,
        deduplicate,
        ingested_at,
        ..
    } = phase
    else {
        return None;
    };
    let scope = RowScope::new(write.namespace, write.space_id);
    Some(
        brain_metadata::recovery::memory::seal_encode_payloads(
            keys,
            scope,
            *id,
            *subject,
            text,
            vector.as_deref().map_or(&[][..], |vector| &vector[..]),
        )
        .and_then(|sealed| {
            let sealed_source_context =
                brain_metadata::recovery::memory::seal_encode_source_context(
                    keys,
                    scope,
                    *id,
                    *subject,
                    source_context.as_ref(),
                )?;
            Ok(EncodePayload {
                sealed_source_context,
                memory_id: *id,
                // The body carries the writer correlation ID.
                request_id: brain_core::RequestId(write.write_id.as_uuid()),
                space_id: write.space_id,
                namespace_id: write.namespace,
                session_id: *session_id,
                kind: *kind,
                salience_initial: salience.raw(),
                embedding_model_fp: *embedding_model_fp,
                sealed_text: sealed.sealed_text,
                text_len: sealed.text_len,
                sealed_vector: sealed.sealed_vector,
                vector_dims: sealed.vector_dims,
                // Inline edges aren't part of Phase::UpsertMemory — they
                // ride as separate Phase::Link records in the same write
                // (wrapped in TxnBegin/Commit).
                edges: Vec::new(),
                request_hash,
                response_payload: Vec::new(),
                deduplicate: *deduplicate,
                created_at_unix_nanos: *ingested_at,
                // Pinned, not re-derived at replay: which end user contributed
                // this memory and at what tier it was written exist nowhere but
                // this record (I3).
                subject: subject.map(brain_metadata::tables::memory::MemorySubject::to_bytes),
                tier: brain_metadata::statement::resolve::tier_to_byte(*tier),
                content_hash: *content_hash,
            })
        }),
    )
}

/// `keys` computes the name tag an entity-create body carries — a keyed
/// digest of `(type, normalised name)` under the space key. It is `Some`
/// whenever a phase of this write answered [`Phase::needs_entity_keys`], and
/// the writer refuses such a write before reaching here if the space has no
/// key source, so a `None` against an entity-create phase cannot occur.
fn non_relation_phase_to_wal_payload(
    phase: &Phase,
    write: &Write,
    keys: Option<&dyn brain_metadata::tables::entity_mention::EntityKeys>,
) -> Option<WalPayload> {
    // The WAL body carries the fully-stamped metadata row so recovery
    // re-persists it byte-identically; the row's `(namespace, space)`
    // scope therefore must be stamped here from the same `Write` the
    // live apply path uses. A mutation body carries the same scope as the
    // tenant that issued it, which is what recovery checks the target row
    // against before touching it.
    let scope = brain_metadata::RowScope::new(write.namespace, write.space_id);
    match phase {
        Phase::Link {
            from,
            to,
            kind,
            weight,
            origin,
            ..
        } => Some(WalPayload::Link(LinkPayload {
            source: *from,
            target: *to,
            edge_kind: *kind,
            weight: *weight,
            origin: edge_origin_from_byte(*origin),
            space_id: write.space_id,
            namespace_id: write.namespace,
        })),

        Phase::Unlink { from, to, kind, .. } => Some(WalPayload::Unlink(UnlinkPayload {
            source: *from,
            target: *to,
            edge_kind: *kind,
            // Substrate UNLINK predates the per-edge sequence number;
            // the field is reserved (zero means "any matching edge").
            edge_seq: 0,
            space_id: write.space_id,
            namespace_id: write.namespace,
        })),

        Phase::Tombstone {
            target,
            reason,
            at_unix_nanos,
        } => match target {
            // Entity tombstone rides the PhaseBody envelope: recovery
            // replays it through `entity_tombstone`, the same helper the
            // live apply path calls.
            TombstoneTarget::Entity(id) => {
                let body = encode_entity_tombstone(&EntityTombstoneBody {
                    id: id.to_bytes(),
                    namespace_id: scope.namespace_id,
                    space_id: scope.space_id_bytes,
                    at_unix_nanos: *at_unix_nanos,
                });
                Some(WalPayload::PhaseBody(PhaseBodyRecord::new(
                    WalRecordKind::EntityTombstone,
                    write.space_id,
                    body,
                )))
            }
            // Statement tombstone rides the PhaseBody envelope: recovery
            // replays it through `statement_tombstone`.
            TombstoneTarget::Statement(id) => {
                let body = encode_statement_tombstone(&StatementTombstoneBody {
                    id: id.to_bytes(),
                    namespace_id: scope.namespace_id,
                    space_id: scope.space_id_bytes,
                    reason: *reason,
                    at_unix_nanos: *at_unix_nanos,
                });
                Some(WalPayload::PhaseBody(PhaseBodyRecord::new(
                    WalRecordKind::StatementTombstone,
                    write.space_id,
                    body,
                )))
            }
            // Relation tombstone rides the first-class RelationTombstone
            // payload. The reason byte isn't carried — neither the live
            // apply nor recovery uses a relation tombstone reason today.
            TombstoneTarget::Relation(id) => {
                Some(WalPayload::RelationTombstone(RelationTombstonePayload {
                    relation_id: *id,
                    reason: String::new(),
                    at_unix_nanos: *at_unix_nanos,
                    space_id: write.space_id,
                    namespace_id: write.namespace,
                }))
            }
        },

        Phase::UpdateKind { id, new_kind } => Some(WalPayload::UpdateKind(UpdateKindPayload {
            memory_id: *id,
            new_kind: *new_kind,
        })),

        Phase::UpdateSession { id, new_session_id } => {
            Some(WalPayload::UpdateSession(UpdateSessionPayload {
                memory_id: *id,
                new_session_id: *new_session_id,
            }))
        }

        // Opaque-body phases — durability rides on the redb commit; wire
        // replay flows through the post-commit typed-graph-event burst.
        // No standalone WAL body today.
        // Entity create rides the PhaseBody envelope: the body is the
        // full entity row, replayed via `entity_put` (the same helper the
        // live apply path calls). Built through `entity_from_upsert_phase`
        // so the WAL row matches what apply persists.
        Phase::UpsertEntity { ty, .. } => {
            // The body carries the identity row AND the mention that created
            // it, because the row holds no name: a replay that carried only
            // the row could rebuild the id and the tag but could never
            // re-seal the spelling.
            let (id, mention) = mention_from_upsert_phase(phase)?;
            let tag =
                brain_metadata::entity::ops::name_tag_of(keys?, *ty, &mention.payload.spelling)
                    .ok()?;
            let body = encode_entity_create(&EntityCreateBody {
                row: EntityMetadata::new_identity(id, scope, *ty, tag),
                mention: mention_body(&mention),
            });
            Some(WalPayload::PhaseBody(PhaseBodyRecord::new(
                WalRecordKind::EntityCreate,
                write.space_id,
                body,
            )))
        }

        // Statement create rides the PhaseBody envelope. The body carries
        // the statement row built from the phase's predicate plus the
        // schemaless intern hint; recovery re-resolves the predicate when
        // the hint is present (see phase_bodies::StatementCreateBody).
        Phase::UpsertStatement {
            session,
            predicate,
            predicate_intern_hint,
            evidence,
            ..
        } => {
            let s = statement_from_upsert_phase(phase, *predicate)?;
            // Stamp the per-utterance session on the WAL body row so
            // recovery replays the statement into the right session.
            let mut meta = metadata_from_statement(&s, scope);
            meta.session_id = session.raw();
            let body = encode_statement_create(&StatementCreateBody {
                meta,
                predicate_intern_hint: predicate_intern_hint.clone(),
                evidence_overflow: overflow_rows(evidence),
            });
            Some(WalPayload::PhaseBody(PhaseBodyRecord::new(
                WalRecordKind::StatementCreate,
                write.space_id,
                body,
            )))
        }

        // Statement supersession rides the PhaseBody envelope; the new
        // statement is fully built (predicate resolved) so its row is
        // carried inline. (Relation supersession is WAL-mapped by its own
        // first-class RelationSupersede arm below.)
        Phase::Supersede {
            target: SupersedeTarget::Statement(old_id),
            replacement: SupersedeReplacement::Statement(new_statement),
            at_unix_nanos,
            ..
        } => {
            let new = metadata_from_statement(new_statement.as_ref(), scope);
            let body = encode_statement_supersede(&StatementSupersedeBody {
                old_id: old_id.to_bytes(),
                new,
                at_unix_nanos: *at_unix_nanos,
                evidence_overflow: overflow_rows_of(&new_statement.evidence),
            });
            Some(WalPayload::PhaseBody(PhaseBodyRecord::new(
                WalRecordKind::StatementSupersede,
                write.space_id,
                body,
            )))
        }

        // Entity full-row update rides the PhaseBody envelope; recovery
        // re-reads the current row and applies the new canonical / aliases
        // / attributes via `entity_update`.
        Phase::UpdateEntity {
            id,
            subject,
            session,
            spelling,
            attributes_blob,
            at_unix_nanos,
        } => {
            let body = encode_entity_update(&EntityUpdateBody {
                id: id.to_bytes(),
                namespace_id: scope.namespace_id,
                space_id: scope.space_id_bytes,
                mention: MentionBody {
                    subject: subject
                        .unwrap_or(brain_core::SubjectId::KNOWLEDGE_BASE)
                        .to_bytes(),
                    session_id: session.raw(),
                    memory_id: NO_CITING_MEMORY.to_be_bytes(),
                    recorded_at_unix_nanos: *at_unix_nanos,
                    spelling: spelling.clone(),
                    attributes_blob: attributes_blob.clone(),
                },
            });
            Some(WalPayload::PhaseBody(PhaseBodyRecord::new(
                WalRecordKind::EntityUpdate,
                write.space_id,
                body,
            )))
        }

        // Entity rename rides the PhaseBody envelope; recovery applies it
        // via `entity_rename`, which promotes this mention's spelling to the
        // identity tag and leaves the old tag behind as an alias tag.
        Phase::RenameEntity {
            id,
            subject,
            session,
            new_spelling,
            at_unix_nanos,
        } => {
            let body = encode_entity_rename(&EntityRenameBody {
                id: id.to_bytes(),
                namespace_id: scope.namespace_id,
                space_id: scope.space_id_bytes,
                mention: MentionBody {
                    subject: subject
                        .unwrap_or(brain_core::SubjectId::KNOWLEDGE_BASE)
                        .to_bytes(),
                    session_id: session.raw(),
                    memory_id: NO_CITING_MEMORY.to_be_bytes(),
                    recorded_at_unix_nanos: *at_unix_nanos,
                    spelling: new_spelling.clone(),
                    attributes_blob: Vec::new(),
                },
            });
            Some(WalPayload::PhaseBody(PhaseBodyRecord::new(
                WalRecordKind::EntityRename,
                write.space_id,
                body,
            )))
        }

        // Entity merge rides the PhaseBody envelope; recovery replays it
        // via `merge_entity` (guarded by `merged_into` for re-replay).
        Phase::MergeEntities {
            source,
            target,
            retain_aliases,
            retain_attributes,
            at_unix_nanos,
            confidence,
            reason,
            actor,
            grace_seconds,
        } => {
            let (actor_kind, actor_space) = match actor {
                brain_metadata::entity::merge::MergeActor::System => (0u8, [0u8; 16]),
                brain_metadata::entity::merge::MergeActor::Space(bytes) => (1u8, *bytes),
            };
            let body = encode_entity_merge(&EntityMergeBody {
                source: source.to_bytes(),
                target: target.to_bytes(),
                namespace_id: scope.namespace_id,
                space_id: scope.space_id_bytes,
                retain_aliases: *retain_aliases,
                retain_attributes: *retain_attributes,
                at_unix_nanos: *at_unix_nanos,
                confidence: *confidence,
                reason: reason.clone(),
                actor_kind,
                actor_space,
                grace_seconds: *grace_seconds,
            });
            Some(WalPayload::PhaseBody(PhaseBodyRecord::new(
                WalRecordKind::EntityMerge,
                write.space_id,
                body,
            )))
        }

        // Schema upload rides the PhaseBody envelope; recovery re-parses
        // the DSL blob + re-uploads. namespace+version are carried so
        // recovery can skip an already-applied version on re-replay.
        Phase::UpsertSchema {
            namespace,
            version,
            space,
            blob,
            created_at_unix_nanos,
            replace_all,
            drops,
            ..
        } => {
            let body = encode_schema_update(&SchemaUpdateBody {
                namespace: namespace.clone(),
                version: *version,
                // Copied verbatim from the phase, like every other field
                // here. The scope is what makes an overlay an overlay, so
                // recording it is the whole reason the body carries a space:
                // replay re-applies at `SchemaUpdateBody.space`, and a body
                // that dropped it would re-declare a space's private types at
                // the namespace base on the next restart — visible to every
                // sibling space, which is the one thing the overlay exists to
                // prevent.
                space: *space,
                blob: blob.clone(),
                created_at_unix_nanos: *created_at_unix_nanos,
                replace_all: *replace_all,
                drops: drops
                    .iter()
                    .map(|(kind, name)| SchemaDropTargetBody {
                        kind: *kind,
                        name: name.clone(),
                    })
                    .collect(),
            });
            Some(WalPayload::PhaseBody(PhaseBodyRecord::new(
                WalRecordKind::SchemaUpdate,
                write.space_id,
                body,
            )))
        }

        // Entity unmerge rides the PhaseBody envelope; recovery reverses
        // the merge via `unmerge_entity` (guarded by `merged_into`).
        Phase::UnmergeEntities {
            merged,
            actor,
            at_unix_nanos,
        } => {
            let (actor_kind, actor_space) = match actor {
                brain_metadata::entity::merge::MergeActor::System => (0u8, [0u8; 16]),
                brain_metadata::entity::merge::MergeActor::Space(bytes) => (1u8, *bytes),
            };
            let body = encode_entity_unmerge(&EntityUnmergeBody {
                merged: merged.to_bytes(),
                namespace_id: scope.namespace_id,
                space_id: scope.space_id_bytes,
                actor_kind,
                actor_space,
                at_unix_nanos: *at_unix_nanos,
            });
            Some(WalPayload::PhaseBody(PhaseBodyRecord::new(
                WalRecordKind::EntityUnmerge,
                write.space_id,
                body,
            )))
        }

        // Merge proposal decisions resolve at apply and use the redb commit for durability.
        Phase::UpsertMemory { .. }
        | Phase::UpsertRelation { .. }
        | Phase::Supersede { .. }
        | Phase::ApproveMerge { .. }
        | Phase::RejectMerge { .. } => None,

        // Registry phases ride the PhaseBody envelope; recovery replays each
        // through the same idempotent `brain_metadata::registry` helper the
        // live apply path calls. The body carries the `(namespace, space)`
        // scope explicitly (recovery decodes the body, not the Write).
        Phase::SpaceCreate {
            created_at_unix_nanos,
            space_string,
            metadata,
        } => {
            let body = encode_space_create(&SpaceCreateBody {
                namespace_id: write.namespace.raw(),
                space_id: write.space_id.into(),
                space_string: space_string.clone(),
                created_at_unix_nanos: *created_at_unix_nanos,
                metadata: metadata.clone(),
            });
            Some(WalPayload::PhaseBody(PhaseBodyRecord::new(
                WalRecordKind::SpaceCreate,
                write.space_id,
                body,
            )))
        }

        Phase::SpaceDelete { .. } => {
            let body = encode_space_delete(&SpaceDeleteBody {
                namespace_id: write.namespace.raw(),
                space_id: write.space_id.into(),
            });
            Some(WalPayload::PhaseBody(PhaseBodyRecord::new(
                WalRecordKind::SpaceDelete,
                write.space_id,
                body,
            )))
        }

        // Claim currency changes have no WAL replay.
        Phase::ResolveConflict { .. }
        | Phase::VoidStatement { .. }
        | Phase::RetierStatement { .. } => None,
    }
}

/// Map the byte form of `Phase::Link.origin` to the WAL's typed
/// `EdgeOrigin`. The byte values match
/// `brain_metadata::tables::edge::origin::{EXPLICIT, AUTO_DERIVED}`.
fn edge_origin_from_byte(byte: u8) -> EdgeOrigin {
    use brain_metadata::tables::edge::origin;
    match byte {
        origin::AUTO_DERIVED => EdgeOrigin::AutoDerived,
        _ => EdgeOrigin::Explicit,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::nodes::assertion::{Modality, Polarity};
    use brain_core::nodes::source_context::SourceIdentity;
    use brain_core::nodes::{
        Attachment, AudienceMember, CreatedAt, Source, SourceContext, SourceContextParts,
    };
    use brain_core::time::{CivilDateTime, TimePoint, TimePrecision};
    use brain_metadata::tables::memory::MemoryMetadata;

    /// The key source these tests compute name tags under. Fixed, not
    /// random, so a tag in one assertion matches a tag in the next.
    fn test_keys() -> brain_metadata::tables::entity_mention::InMemoryEntityKeys {
        brain_metadata::tables::entity_mention::fixture_entity_keys()
    }
    use brain_core::{
        EdgeKind, EdgeKindRef, EntityAttributes, EntityId, EntityTypeId, MemoryId, MemoryKind,
        Salience, SessionId, SpaceId,
    };
    use brain_metadata::tables::edge::zero_disambiguator;

    use crate::write::{Phase, Write, WriteId};

    fn write_for(phase: Phase) -> Write {
        Write::single(WriteId::new(), SpaceId::default(), phase)
    }

    /// A tenant that is neither default half: a non-system namespace and a
    /// non-base space. A record stamped with a default stands out against
    /// it, which a fixture built on the defaults cannot show.
    const TENANT_NAMESPACE: u32 = 0x4321;
    const TENANT_SPACE: [u8; 16] = [0x3C; 16];

    fn write_as_tenant(phase: Phase) -> Write {
        Write::single(WriteId::new(), SpaceId::from(TENANT_SPACE), phase)
            .with_namespace(brain_core::NamespaceId::from(TENANT_NAMESPACE))
    }

    fn with_space_encode_intent(
        content_hash: Option<[u8; 32]>,
        test: impl FnOnce(SpaceEncodeIntent),
    ) {
        let root = tempfile::tempdir().unwrap();
        let namespace = brain_core::NamespaceId::from(TENANT_NAMESPACE);
        let catalog = brain_storage::NamespaceCatalog::reconcile(
            root.path(),
            &[(0, "brain".into()), (TENANT_NAMESPACE, "tenant".into())],
        )
        .unwrap();
        let space = SpaceId::from(TENANT_SPACE);
        let generation = uuid::Uuid::from_bytes([7; 16]);
        let identity = brain_storage::SpaceIdentity::new(
            catalog.lookup(namespace).unwrap().uuid(),
            space,
            generation,
        )
        .unwrap();
        test(space_encode_intent(identity, &catalog, content_hash));
    }

    fn space_encode_intent(
        identity: brain_storage::SpaceIdentity,
        catalog: &brain_storage::NamespaceCatalog,
        content_hash: Option<[u8; 32]>,
    ) -> SpaceEncodeIntent {
        let namespace = brain_core::NamespaceId::from(TENANT_NAMESPACE);
        let space = identity.space();
        let request = brain_core::RequestId::from([5; 16]);
        let source_context = SourceContext::new(
            SourceContextParts {
                created_at: Some(
                    CreatedAt::new(
                        TimePoint::Civil(CivilDateTime::new(2022, 11, 11, 0, 6, 0, 0).unwrap()),
                        TimePrecision::Minute,
                        None,
                    )
                    .unwrap(),
                ),
                creator: Some(SourceIdentity::new("Nate".into()).unwrap()),
                submitter: None,
                audience: vec![AudienceMember {
                    agent: SourceIdentity::new("Joanna".into()).unwrap(),
                    primary: true,
                }],
                source: Some(Source {
                    id: Some("conv-42".into()),
                    title: None,
                    part_of: None,
                }),
                attachments: vec![Attachment {
                    text: "Beach".into(),
                    media_type: "image/png".into(),
                }],
                lang: Some("en-US".into()),
                region: None,
                segments: Vec::new(),
            },
            "",
        )
        .unwrap();
        let phase = Phase::UpsertMemory {
            source_context: Some(source_context),
            id: MemoryId::pack(TENANT_NAMESPACE, 11, 1),
            text: "the space owns this memory".into(),
            vector: Some(Box::new([0.125; brain_embed::VECTOR_DIM])),
            kind: MemoryKind::Episodic,
            salience: Salience::default(),
            session_id: SessionId(9),
            subject: None,
            tier: brain_core::TrustTier::Observed,
            embedding_model_fp: [6; 16],
            content_hash,
            deduplicate: true,
            ingested_at: 19,
            arena_slot: 11,
        };
        let write = Write::single(WriteId::from_request(request, space), space, phase)
            .with_namespace(namespace)
            .with_request_hash([8; 32]);
        SpaceEncodeIntent::new(identity, catalog, request, write).unwrap()
    }

    #[test]
    fn space_encode_payload_preserves_scope_and_both_request_ids() {
        with_space_encode_intent(Some([3; 32]), |intent| {
            let keys = test_keys();
            let payload = space_encode_to_wal_payload(&intent, &keys).unwrap();
            let decoded = SpaceEncodePayload::decode(&payload.encode_to_bytes()).unwrap();
            let request = intent.request_key();
            assert!(decoded.sealed_source().is_empty());
            assert_eq!(decoded.identity(), request.identity());
            assert_eq!(decoded.native_request_id(), request.request_id());
            let body = decoded
                .body_for(request.identity(), intent.namespace())
                .unwrap();
            assert_eq!(
                body.request_id,
                brain_core::RequestId(intent.write().write_id.as_uuid())
            );
            assert_ne!(body.request_id, decoded.native_request_id());
            assert_eq!(body.memory_id, intent.memory_id());
            assert_eq!(&body.request_hash, intent.request_hash());
            let row = MemoryMetadata::new_active(
                body.memory_id,
                body.namespace_id,
                body.space_id,
                body.session_id,
                body.memory_id.slot(),
                body.memory_id.version(),
                None,
                brain_core::TrustTier::Observed,
                body.kind,
                body.embedding_model_fp,
                body.salience_initial,
                body.text_len,
                body.created_at_unix_nanos,
            )
            .with_sealed_source_context(body.sealed_source_context.clone());
            let [Phase::UpsertMemory {
                source_context,
                ingested_at,
                text,
                ..
            }] = intent.write().phases.as_slice()
            else {
                panic!("expected a single memory upsert");
            };
            assert_eq!(decoded.wal_record().timestamp_ns, *ingested_at);
            assert_eq!(row.ingested_at, *ingested_at);
            assert_eq!(
                row.open_source_context(Some(&keys), text).unwrap().as_ref(),
                source_context.as_ref(),
            );
            assert_eq!(body.content_hash, Some([3; 32]));
            assert!(body.edges.is_empty());
            assert!(body.response_payload.is_empty());
            assert!(!body.sealed_text.is_empty());
            assert!(!body.sealed_vector.is_empty());
        });
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn memories_source_write_attaches() {
        use brain_crypto::{generate_kek, GenerationKeystore, KeyRing, LogSigner, MemoryReplica};
        use brain_metadata::api_keys::KeyId;
        use brain_metadata::tables::memory_source::{get_memory_source, MEMORY_SOURCE_TABLE};
        use brain_metadata::{
            GenerationKeyState, GenerationRootKeys, MetadataDb, PublishedSpaceRecords,
            SpacePlacements, SpaceProvisionOutcome, SpacePublicationContinuation,
            StagedSpaceRegistration,
        };
        use brain_storage::{wal::Lsn, NamespaceCatalog, SpaceGenerationPaths};
        use redb::ReadableTableMetadata;
        use std::num::{NonZeroU64, NonZeroUsize};
        use std::sync::Arc;

        let root = tempfile::tempdir().unwrap();
        let namespace = brain_core::NamespaceId::from(TENANT_NAMESPACE);
        let space = SpaceId::from(TENANT_SPACE);
        let catalog = NamespaceCatalog::reconcile(
            root.path(),
            &[(0, "brain".into()), (TENANT_NAMESPACE, "tenant".into())],
        )
        .unwrap();
        let paths = catalog.lookup(namespace).unwrap();
        std::fs::create_dir_all(paths.root()).unwrap();
        let control = MetadataDb::open(paths.metadata_db()).unwrap();
        let limit = NonZeroU64::MIN;
        let cache = NonZeroUsize::new(1024 * 1024).unwrap();
        SpacePlacements::new(control.db(), paths.uuid(), limit)
            .unwrap()
            .initialize()
            .unwrap();
        let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
        let signer = LogSigner::generate().unwrap();
        let mut custody = GenerationKeystore::create(
            &root.path().join("custody"),
            Arc::new(MemoryReplica::new()),
            signer.verifier(),
        )
        .unwrap();
        let active = {
            let mut publication = SpacePublicationContinuation::new(
                &control,
                &catalog,
                namespace,
                &mut custody,
                &ring,
                cache,
                limit,
            )
            .unwrap();
            let registration = StagedSpaceRegistration::new(
                paths.uuid(),
                space,
                [4; 16],
                19,
                "tenant".into(),
                None,
            )
            .unwrap();
            let SpaceProvisionOutcome::Published(receipt) =
                publication.provision_first(registration).unwrap()
            else {
                panic!("fixture must publish its generation");
            };
            publication
                .active_after_publication(receipt)
                .unwrap()
                .placement()
        };
        let identity = active.intent().identity();
        let generation = SpaceGenerationPaths::new(root.path(), &paths, identity).unwrap();
        let GenerationKeyState::Live(snapshot) =
            GenerationRootKeys::new(identity, &mut custody, &ring)
                .unwrap()
                .lookup_existing()
                .unwrap()
        else {
            panic!("published fixture must have a live root");
        };
        let (db, pin) = PublishedSpaceRecords::pin(&generation, active, snapshot)
            .unwrap()
            .open_for_replay(cache)
            .unwrap();

        let client_request_id = "caller-id".to_owned().try_into().unwrap();
        let key_id = KeyId::derive(&[0x47; 32]);
        let intent = space_encode_intent(identity, &catalog, Some([3; 32])).with_source(
            crate::write::EncodeSource::new(Some(client_request_id), key_id),
        );
        let mut unavailable_keys = test_keys();
        unavailable_keys.destroy_space();
        assert!(matches!(
            space_encode_to_wal_payload(&intent, &unavailable_keys),
            Err(SpaceEncodeWalError::Source(MemorySourceError::Payload(
                MemoryPayloadError::NoSpaceKey
            )))
        ));

        let keys = test_keys();
        let payload = space_encode_to_wal_payload(&intent, &keys).unwrap();
        let record = SpaceEncodePayload::decode(&payload.encode_to_bytes()).unwrap();
        pin.commit_space_encode_with_keys(&db, namespace, active, Lsn(42), &record, &keys)
            .unwrap();
        let read = db.read_txn().unwrap();
        let scope = RowScope::new(namespace, space);
        assert_eq!(
            get_memory_source(&read, Some(&keys), scope, intent.memory_id()).unwrap(),
            Some(MemorySourceWire {
                client_request_id: Some("caller-id".to_owned().try_into().unwrap()),
                key_id: Some(*key_id.as_bytes()),
            })
        );
        assert_eq!(
            read.open_table(MEMORY_SOURCE_TABLE).unwrap().len().unwrap(),
            1
        );
    }

    #[test]
    fn space_encode_payload_refuses_unavailable_keys_and_dedup_digest() {
        with_space_encode_intent(Some([3; 32]), |intent| {
            let mut keys = test_keys();
            keys.destroy_space();
            assert!(matches!(
                space_encode_to_wal_payload(&intent, &keys),
                Err(SpaceEncodeWalError::Seal(MemoryPayloadError::NoSpaceKey))
            ));
        });
        with_space_encode_intent(None, |intent| {
            assert!(matches!(
                space_encode_to_wal_payload(&intent, &test_keys()),
                Err(SpaceEncodeWalError::MissingContentDigest)
            ));
        });
    }

    /// Every memory and edge mutation carries the `(namespace, space)` of
    /// the write that issued it. Recovery compares that pair against the row
    /// the record names, so a record stamped with a default scope would
    /// reach rows no tenant owns — and, for the write's own tenant, none of
    /// its own.
    #[test]
    fn memory_and_edge_records_carry_the_writes_tenant() {
        let id = MemoryId::pack(0, 11, 0);
        let other = MemoryId::pack(0, 12, 0);
        let expected = (
            brain_core::NamespaceId::from(TENANT_NAMESPACE),
            SpaceId::from(TENANT_SPACE),
        );

        let link = Phase::Link {
            from: brain_core::NodeRef::Memory(id),
            to: brain_core::NodeRef::Memory(other),
            kind: EdgeKindRef::Builtin(EdgeKind::Caused),
            weight: 1.0,
            origin: 0,
            derived_by: 0,
            disambiguator: zero_disambiguator(),
            created_at_unix_nanos: 3,
        };
        let w = write_as_tenant(link.clone());
        let WalPayload::Link(p) = phase_to_wal_payload(&link, &w, Some(&test_keys()))
            .unwrap()
            .unwrap()
        else {
            panic!("expected Link payload")
        };
        assert_eq!((p.namespace_id, p.space_id), expected, "link scope");

        let unlink = Phase::Unlink {
            from: brain_core::NodeRef::Memory(id),
            to: brain_core::NodeRef::Memory(other),
            kind: EdgeKindRef::Builtin(EdgeKind::Caused),
            disambiguator: zero_disambiguator(),
        };
        let w = write_as_tenant(unlink.clone());
        let WalPayload::Unlink(p) = phase_to_wal_payload(&unlink, &w, Some(&test_keys()))
            .unwrap()
            .unwrap()
        else {
            panic!("expected Unlink payload")
        };
        assert_eq!((p.namespace_id, p.space_id), expected, "unlink scope");

        let encode = Phase::UpsertMemory {
            source_context: None,
            id,
            text: "t".into(),
            vector: Some(Box::new([0.0; brain_core::VECTOR_DIM])),
            kind: MemoryKind::Episodic,
            salience: Salience::default(),
            session_id: SessionId::DEFAULT,
            ingested_at: 4,
            arena_slot: 11,
            embedding_model_fp: [0; 16],
            content_hash: None,
            deduplicate: false,
            subject: None,
            tier: brain_core::TrustTier::Observed,
        };
        let w = write_as_tenant(encode.clone());
        let WalPayload::Encode(p) = phase_to_wal_payload(&encode, &w, Some(&test_keys()))
            .unwrap()
            .unwrap()
        else {
            panic!("expected Encode payload")
        };
        assert_eq!((p.namespace_id, p.space_id), expected, "encode scope");
    }

    #[test]
    fn upsert_entity_maps_to_graph_entity_create() {
        let phase = Phase::UpsertEntity {
            id: EntityId::new(),
            ty: EntityTypeId::from(1),
            subject: Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            session: SessionId::DEFAULT,
            canonical: "Priya Patel".into(),
            attributes: EntityAttributes::default(),
            created_at_unix_nanos: 1_700_000_000_000,
        };
        let w = write_for(phase.clone());
        let WalPayload::PhaseBody(rec) = phase_to_wal_payload(&phase, &w, Some(&test_keys()))
            .unwrap()
            .expect("should map")
        else {
            panic!("expected PhaseBody payload")
        };
        assert_eq!(rec.kind, WalRecordKind::EntityCreate);
        assert!(!rec.body.is_empty());
    }

    #[test]
    fn tombstone_entity_maps_to_graph_entity_tombstone() {
        let phase = Phase::Tombstone {
            target: TombstoneTarget::Entity(EntityId::new()),
            reason: 0,
            at_unix_nanos: 1_700_000_000_000,
        };
        let w = write_for(phase.clone());
        let WalPayload::PhaseBody(rec) = phase_to_wal_payload(&phase, &w, Some(&test_keys()))
            .unwrap()
            .expect("should map")
        else {
            panic!("expected PhaseBody payload")
        };
        assert_eq!(rec.kind, WalRecordKind::EntityTombstone);
    }

    #[test]
    fn update_entity_maps_to_graph_entity_update() {
        let phase = Phase::UpdateEntity {
            id: EntityId::new(),
            subject: Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            session: SessionId::DEFAULT,
            spelling: "New Name".into(),
            attributes_blob: vec![],
            at_unix_nanos: 1_700_000_000_000,
        };
        let w = write_for(phase.clone());
        let WalPayload::PhaseBody(rec) = phase_to_wal_payload(&phase, &w, Some(&test_keys()))
            .unwrap()
            .expect("should map")
        else {
            panic!("expected PhaseBody payload")
        };
        assert_eq!(rec.kind, WalRecordKind::EntityUpdate);
    }

    #[test]
    fn rename_entity_maps_to_graph_entity_rename() {
        let phase = Phase::RenameEntity {
            id: EntityId::new(),
            subject: Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            session: SessionId::DEFAULT,
            new_spelling: "New Canonical".into(),
            at_unix_nanos: 1_700_000_000_000,
        };
        let w = write_for(phase.clone());
        let WalPayload::PhaseBody(rec) = phase_to_wal_payload(&phase, &w, Some(&test_keys()))
            .unwrap()
            .expect("should map")
        else {
            panic!("expected PhaseBody payload")
        };
        assert_eq!(rec.kind, WalRecordKind::EntityRename);
    }

    #[test]
    fn merge_entities_maps_to_graph_entity_merge() {
        let phase = Phase::MergeEntities {
            source: EntityId::new(),
            target: EntityId::new(),
            retain_aliases: true,
            retain_attributes: true,
            at_unix_nanos: 1_700_000_000_000,
            confidence: 0.9,
            reason: "dup".into(),
            actor: brain_metadata::entity::merge::MergeActor::System,
            grace_seconds: 0,
        };
        let w = write_for(phase.clone());
        let WalPayload::PhaseBody(rec) = phase_to_wal_payload(&phase, &w, Some(&test_keys()))
            .unwrap()
            .expect("should map")
        else {
            panic!("expected PhaseBody payload")
        };
        assert_eq!(rec.kind, WalRecordKind::EntityMerge);
    }

    #[test]
    fn upsert_schema_maps_to_graph_schema_update() {
        let phase = Phase::UpsertSchema {
            namespace: "acme".into(),
            version: 1,
            space: brain_metadata::tables::scope::SPACE_BASE,
            blob: b"namespace acme".to_vec(),
            declared_predicates: vec![],
            declared_relation_types: vec![],
            declared_entity_types: vec![],
            created_at_unix_nanos: 1_700_000_000_000,
            replace_all: false,
            drops: vec![],
        };
        let w = write_for(phase.clone());
        let WalPayload::PhaseBody(rec) = phase_to_wal_payload(&phase, &w, Some(&test_keys()))
            .unwrap()
            .expect("should map")
        else {
            panic!("expected PhaseBody payload")
        };
        assert_eq!(rec.kind, WalRecordKind::SchemaUpdate);
    }

    #[test]
    fn unmerge_entities_maps_to_graph_entity_unmerge() {
        let phase = Phase::UnmergeEntities {
            merged: EntityId::new(),
            actor: brain_metadata::entity::merge::MergeActor::System,
            at_unix_nanos: 1_700_000_000_000,
        };
        let w = write_for(phase.clone());
        let WalPayload::PhaseBody(rec) = phase_to_wal_payload(&phase, &w, Some(&test_keys()))
            .unwrap()
            .expect("should map")
        else {
            panic!("expected PhaseBody payload")
        };
        assert_eq!(rec.kind, WalRecordKind::EntityUnmerge);
    }

    #[test]
    fn a_supersede_pairing_a_relation_with_a_statement_is_refused() {
        use brain_core::{
            ExtractorId, PredicateId, Relation, RelationId, RelationTypeId, Statement, StatementId,
            StatementKind, StatementObject, StatementValue, SubjectRef,
        };
        let relation = Relation::new_root(
            RelationId::new(),
            RelationTypeId::from(7),
            EntityId::new(),
            EntityId::new(),
            0.9,
            vec![],
            ExtractorId::from(0),
            1_700_000_000_000,
            false,
        );
        let statement = Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(EntityId::new()),
            PredicateId::from(0),
            StatementObject::Value(StatementValue::Text("blue".into())),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Asserted,
            brain_core::WriterChannel::first_party(1),
            0.9,
            brain_core::EvidenceRef::Inline(Box::default()),
            ExtractorId::from(0),
            1_700_000_000_000,
            1,
        );
        let relation_over_statement = Phase::Supersede {
            target: SupersedeTarget::Relation(RelationId::new()),
            replacement: SupersedeReplacement::Statement(Box::new(statement)),
            subject: Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            at_unix_nanos: 1_700_000_000_001,
        };
        let statement_over_relation = Phase::Supersede {
            target: SupersedeTarget::Statement(StatementId::new()),
            replacement: SupersedeReplacement::Relation(Box::new(relation)),
            subject: Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            at_unix_nanos: 1_700_000_000_001,
        };

        let w = write_for(relation_over_statement.clone());
        assert_eq!(
            phase_to_wal_payload(&relation_over_statement, &w, Some(&test_keys())),
            Err(WalMapError::MismatchedSupersede {
                target: "relation",
                replacement: "statement",
            })
        );
        let w = write_for(statement_over_relation.clone());
        assert_eq!(
            phase_to_wal_payload(&statement_over_relation, &w, Some(&test_keys())),
            Err(WalMapError::MismatchedSupersede {
                target: "statement",
                replacement: "relation",
            })
        );
    }

    #[test]
    fn upsert_statement_maps_to_graph_statement_create() {
        use brain_core::{
            ExtractorId, PredicateId, StatementId, StatementKind, StatementObject, StatementValue,
            SubjectRef,
        };
        let phase = Phase::UpsertStatement {
            id: StatementId::new(),
            kind: StatementKind::Fact,
            session: SessionId::DEFAULT,
            subject: SubjectRef::Entity(EntityId::new()),
            predicate: PredicateId::from(0),
            object: StatementObject::Value(StatementValue::Text("blue".into())),
            polarity: brain_core::Polarity::Affirmed,
            tier: brain_core::TrustTier::Asserted,
            writer: brain_core::WriterChannel::first_party(1),
            asserted_by: Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            confidence: 0.9,
            evidence: crate::write::EvidenceRefPhase::Inline(vec![]),
            valid_from_unix_nanos: None,
            valid_to_unix_nanos: None,
            extractor: ExtractorId::from(0),
            extracted_at_unix_nanos: 1_700_000_000_000,
            schema_version: 1,
            predicate_intern_hint: Some(("brain".into(), "likes".into())),
        };
        let w = write_for(phase.clone());
        let WalPayload::PhaseBody(rec) = phase_to_wal_payload(&phase, &w, Some(&test_keys()))
            .unwrap()
            .expect("should map")
        else {
            panic!("expected PhaseBody payload")
        };
        assert_eq!(rec.kind, WalRecordKind::StatementCreate);
        assert!(!rec.body.is_empty());
        // Recovery rebuilds the row from this body, so the asserting subject
        // has to be in it.
        let body = brain_metadata::recovery::phase_bodies::decode_statement_create(&rec.body)
            .expect("the body decodes");
        assert_eq!(
            body.meta.asserted_by_bytes,
            Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT.to_bytes())
        );
    }

    #[test]
    fn tombstone_statement_maps_to_graph_statement_tombstone() {
        let phase = Phase::Tombstone {
            target: TombstoneTarget::Statement(brain_core::StatementId::new()),
            reason: 0,
            at_unix_nanos: 1_700_000_000_000,
        };
        let w = write_for(phase.clone());
        let WalPayload::PhaseBody(rec) = phase_to_wal_payload(&phase, &w, Some(&test_keys()))
            .unwrap()
            .expect("should map")
        else {
            panic!("expected PhaseBody payload")
        };
        assert_eq!(rec.kind, WalRecordKind::StatementTombstone);
    }

    #[test]
    fn upsert_relation_maps_to_relation_link_with_hint() {
        use brain_core::{ExtractorId, RelationId, RelationTypeId};
        let id = RelationId::new();
        let from = EntityId::new();
        let phase = Phase::UpsertRelation {
            id,
            ty: RelationTypeId::from(0),
            subject: Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            session: SessionId::DEFAULT,
            from,
            to: EntityId::new(),
            polarity: Polarity::Denied,
            modality: Modality::Hypothetical,
            confidence: 0.9,
            evidence_memories: vec![],
            is_symmetric: true,
            extractor: ExtractorId::from(0),
            extracted_at_unix_nanos: 1_700_000_000_000,
            properties_blob: b"since=2024-03-01".to_vec(),
            valid_from_unix_nanos: None,
            valid_to_unix_nanos: None,
            relation_type_intern_hint: Some(("app".into(), "works_with".into())),
        };
        let w = write_for(phase.clone());
        let WalPayload::RelationLink(rl) = phase_to_wal_payload(&phase, &w, Some(&test_keys()))
            .unwrap()
            .expect("should map")
        else {
            panic!("expected RelationLink payload")
        };
        assert!(!rl.sealed_properties.is_empty());
        assert!(!rl
            .sealed_properties
            .windows(b"since=2024-03-01".len())
            .any(|w| w == b"since=2024-03-01"));
        assert_eq!(
            rl.subject,
            Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT.to_bytes())
        );
        assert_eq!(rl.extracted_at_unix_nanos, 1_700_000_000_000);
        let mut unattributed = phase.clone();
        if let Phase::UpsertRelation { subject, .. } = &mut unattributed {
            *subject = None;
        }
        assert_eq!(
            phase_to_wal_payload(&unattributed, &w, Some(&test_keys())),
            Err(WalMapError::RelationProperties(
                brain_metadata::tables::relation::RelationPropertyError::Unattributed
            ))
        );
        assert!(phase_to_wal_payload(&phase, &w, None).is_err());
        let mut destroyed = test_keys();
        assert!(destroyed.destroy_subject(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT));
        assert!(phase_to_wal_payload(&phase, &w, Some(&destroyed)).is_err());
        if let Phase::UpsertRelation {
            properties_blob, ..
        } = &mut unattributed
        {
            properties_blob.clear();
        }
        assert!(phase_to_wal_payload(&unattributed, &w, None)
            .unwrap()
            .is_some());
        assert_eq!(rl.relation_id, id);
        assert_eq!(rl.from, NodeRef::Entity(from));
        assert_eq!(rl.polarity, Polarity::Denied);
        assert_eq!(rl.modality, Modality::Hypothetical);
        assert!(rl.is_symmetric);
        assert!(rl.relation_type_intern_hint.is_some());
    }

    #[test]
    fn tombstone_relation_maps_to_relation_tombstone() {
        let phase = Phase::Tombstone {
            target: TombstoneTarget::Relation(brain_core::RelationId::new()),
            reason: 0,
            at_unix_nanos: 1_700_000_000_000,
        };
        let w = write_for(phase.clone());
        let WalPayload::RelationTombstone(rt) =
            phase_to_wal_payload(&phase, &w, Some(&test_keys()))
                .unwrap()
                .expect("should map")
        else {
            panic!("expected RelationTombstone payload")
        };
        assert_eq!(rt.at_unix_nanos, 1_700_000_000_000);
    }

    #[test]
    fn supersede_relation_maps_to_relation_supersede() {
        use brain_core::{ExtractorId, Relation, RelationId, RelationTypeId};
        let old_id = RelationId::new();
        let new_id = RelationId::new();
        let new_rel = Relation {
            id: new_id,
            relation_type: RelationTypeId::from(7),
            from_entity: EntityId::new(),
            to_entity: EntityId::new(),
            open_label: None,
            properties_blob: vec![],
            confidence: 0.9,
            polarity: Polarity::Affirmed,
            modality: Modality::Permitted,
            evidence: vec![],
            extractor_id: ExtractorId::from(0),
            extracted_at_unix_nanos: 1_700_000_000_000,
            asserted_by: None,
            valid_from_unix_nanos: None,
            valid_to_unix_nanos: None,
            version: 2,
            superseded_by: None,
            supersedes: Some(old_id),
            chain_root: old_id,
            tombstoned: false,
            tombstoned_at_unix_nanos: None,
            is_symmetric: false,
        };
        let phase = Phase::Supersede {
            target: SupersedeTarget::Relation(old_id),
            replacement: SupersedeReplacement::Relation(Box::new(new_rel)),
            subject: Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            at_unix_nanos: 1_700_000_000_001,
        };
        let w = write_for(phase.clone());
        let WalPayload::RelationSupersede(rs) =
            phase_to_wal_payload(&phase, &w, Some(&test_keys()))
                .unwrap()
                .expect("should map")
        else {
            panic!("expected RelationSupersede payload")
        };
        assert_eq!(rs.old_relation_id, old_id);
        assert_eq!(rs.new.relation_id, new_id);
        assert_eq!(rs.new.polarity, Polarity::Affirmed);
        assert_eq!(rs.new.modality, Modality::Permitted);
        assert_eq!(
            rs.new.subject,
            Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT.to_bytes())
        );
        assert!(phase.needs_entity_keys(false));
        let mut with_properties = phase.clone();
        if let Phase::Supersede {
            replacement: SupersedeReplacement::Relation(r),
            ..
        } = &mut with_properties
        {
            r.properties_blob = b"since=2024-03-01".to_vec();
        }
        let WalPayload::RelationSupersede(sealed) =
            phase_to_wal_payload(&with_properties, &w, Some(&test_keys()))
                .unwrap()
                .expect("should map")
        else {
            panic!("expected RelationSupersede payload")
        };
        assert_eq!(sealed.new.subject, rs.new.subject);
        assert!(!sealed.new.sealed_properties.is_empty());
        assert!(!sealed
            .new
            .sealed_properties
            .windows(b"since=2024-03-01".len())
            .any(|w| w == b"since=2024-03-01"));
        assert_eq!(
            phase_to_wal_payload(&with_properties, &w, None),
            Err(WalMapError::RelationProperties(
                brain_metadata::tables::relation::RelationPropertyError::Key(
                    brain_metadata::tables::entity_mention::MentionKeyError::NoSubjectKey,
                )
            ))
        );
        let mut destroyed = test_keys();
        assert!(destroyed.destroy_subject(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT));
        assert!(phase_to_wal_payload(&with_properties, &w, Some(&destroyed)).is_err());
        let mut unattributed = with_properties.clone();
        if let Phase::Supersede { subject, .. } = &mut unattributed {
            *subject = None;
        }
        assert!(!unattributed.needs_entity_keys(false));
        assert_eq!(
            phase_to_wal_payload(&unattributed, &w, Some(&test_keys())),
            Err(WalMapError::RelationProperties(
                brain_metadata::tables::relation::RelationPropertyError::Unattributed
            ))
        );
        if let Phase::Supersede {
            replacement: SupersedeReplacement::Relation(r),
            ..
        } = &mut unattributed
        {
            r.properties_blob.clear();
        }
        assert!(phase_to_wal_payload(&unattributed, &w, None)
            .unwrap()
            .is_some());
    }

    /// A knowledge-space relation belongs to the tenant. A key minted for that
    /// space can still carry a user id, and the write must neither be refused
    /// for it nor record it: replay refuses a space-sealed row that arrives
    /// naming a subject.
    #[test]
    fn a_knowledge_space_relation_maps_with_no_subject_whoever_wrote_it() {
        use brain_core::{ExtractorId, Relation, RelationId, RelationTypeId};
        use brain_metadata::tables::entity_mention::FIXTURE_SUBJECT;
        let namespace = 7_u32;
        let space = SpaceId::from(brain_metadata::knowledge_space(namespace));
        let write_in_knowledge = |phase: &Phase| {
            Write::single(WriteId::new(), space, phase.clone())
                .with_namespace(brain_core::NamespaceId::from(namespace))
        };
        for subject in [None, Some(FIXTURE_SUBJECT)] {
            let create = Phase::UpsertRelation {
                id: RelationId::new(),
                ty: RelationTypeId::from(0),
                subject,
                session: SessionId::DEFAULT,
                from: EntityId::new(),
                to: EntityId::new(),
                polarity: Polarity::Affirmed,
                modality: Modality::Actual,
                confidence: 0.9,
                evidence_memories: vec![],
                is_symmetric: false,
                extractor: ExtractorId::from(0),
                extracted_at_unix_nanos: 1_700_000_000_000,
                properties_blob: b"since=2024-03-01".to_vec(),
                valid_from_unix_nanos: None,
                valid_to_unix_nanos: None,
                relation_type_intern_hint: None,
            };
            assert!(create.needs_entity_keys(true), "keys must be resolved");
            let WalPayload::RelationLink(link) =
                phase_to_wal_payload(&create, &write_in_knowledge(&create), Some(&test_keys()))
                    .expect("a knowledge-space relation is not refused for the user id")
                    .expect("should map")
            else {
                panic!("expected RelationLink payload")
            };
            assert_eq!(link.subject, None);
            assert!(!link.sealed_properties.is_empty());

            let mut replacement = Relation::new_root(
                RelationId::new(),
                RelationTypeId::from(0),
                EntityId::new(),
                EntityId::new(),
                0.8,
                vec![],
                ExtractorId::from(0),
                1_700_000_000_001,
                false,
            );
            replacement.properties_blob = b"since=2024-03-01".to_vec();
            let supersede = Phase::Supersede {
                target: SupersedeTarget::Relation(RelationId::new()),
                replacement: SupersedeReplacement::Relation(Box::new(replacement)),
                subject,
                at_unix_nanos: 1_700_000_000_002,
            };
            assert!(supersede.needs_entity_keys(true));
            let WalPayload::RelationSupersede(sup) = phase_to_wal_payload(
                &supersede,
                &write_in_knowledge(&supersede),
                Some(&test_keys()),
            )
            .expect("a knowledge-space supersede is not refused for the user id")
            .expect("should map") else {
                panic!("expected RelationSupersede payload")
            };
            assert_eq!(sup.new.subject, None);
            assert!(!sup.new.sealed_properties.is_empty());
        }
    }

    #[test]
    fn link_maps_to_link_payload() {
        let phase = Phase::Link {
            from: NodeRef::Memory(MemoryId::pack(0, 1, 0)),
            to: NodeRef::Memory(MemoryId::pack(0, 2, 0)),
            kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
            weight: 0.42,
            origin: 0,
            derived_by: 0,
            disambiguator: zero_disambiguator(),
            created_at_unix_nanos: 1_700_000_000_000,
        };
        let w = write_for(phase.clone());
        let payload = phase_to_wal_payload(&phase, &w, Some(&test_keys()))
            .unwrap()
            .expect("link should map");
        let WalPayload::Link(lp) = payload else {
            panic!("expected Link payload")
        };
        assert_eq!(lp.source, NodeRef::Memory(MemoryId::pack(0, 1, 0)));
        assert_eq!(lp.target, NodeRef::Memory(MemoryId::pack(0, 2, 0)));
        assert_eq!(lp.edge_kind, EdgeKindRef::Builtin(EdgeKind::SimilarTo));
        assert_eq!(lp.weight, 0.42);
        assert_eq!(lp.origin, EdgeOrigin::Explicit);
    }

    /// A LINK and an UNLINK each record the space the write ran under, so
    /// subscribe-replay routes the edge event to the same space-scoped
    /// subscribers the live publish reached.
    #[test]
    fn link_and_unlink_record_the_space_the_write_ran_under() {
        let space = SpaceId::from([0x3C; 16]);
        assert_ne!(
            space,
            SpaceId::default(),
            "the default space is a real space, not a wildcard"
        );
        let link = Phase::Link {
            from: NodeRef::Memory(MemoryId::pack(0, 1, 0)),
            to: NodeRef::Memory(MemoryId::pack(0, 2, 0)),
            kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
            weight: 0.42,
            origin: 0,
            derived_by: 0,
            disambiguator: zero_disambiguator(),
            created_at_unix_nanos: 1_700_000_000_000,
        };
        let w = Write::single(WriteId::new(), space, link.clone());
        let WalPayload::Link(lp) = phase_to_wal_payload(&link, &w, Some(&test_keys()))
            .unwrap()
            .unwrap()
        else {
            panic!("expected Link payload")
        };
        assert_eq!(lp.space_id, space);

        let unlink = Phase::Unlink {
            from: NodeRef::Memory(MemoryId::pack(0, 1, 0)),
            to: NodeRef::Memory(MemoryId::pack(0, 2, 0)),
            kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
            disambiguator: zero_disambiguator(),
        };
        let w = Write::single(WriteId::new(), space, unlink.clone());
        let WalPayload::Unlink(up) = phase_to_wal_payload(&unlink, &w, Some(&test_keys()))
            .unwrap()
            .unwrap()
        else {
            panic!("expected Unlink payload")
        };
        assert_eq!(up.space_id, space);
    }

    #[test]
    fn link_auto_derived_origin_propagates() {
        use brain_metadata::tables::edge::origin;
        let phase = Phase::Link {
            from: NodeRef::Memory(MemoryId::pack(0, 1, 0)),
            to: NodeRef::Memory(MemoryId::pack(0, 2, 0)),
            kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
            weight: 0.5,
            origin: origin::AUTO_DERIVED,
            derived_by: 0,
            disambiguator: zero_disambiguator(),
            created_at_unix_nanos: 0,
        };
        let w = write_for(phase.clone());
        let WalPayload::Link(lp) = phase_to_wal_payload(&phase, &w, Some(&test_keys()))
            .unwrap()
            .unwrap()
        else {
            panic!()
        };
        assert_eq!(lp.origin, EdgeOrigin::AutoDerived);
    }

    #[test]
    fn unlink_maps_to_unlink_payload() {
        let phase = Phase::Unlink {
            from: NodeRef::Memory(MemoryId::pack(0, 1, 0)),
            to: NodeRef::Memory(MemoryId::pack(0, 2, 0)),
            kind: EdgeKindRef::Builtin(EdgeKind::SimilarTo),
            disambiguator: zero_disambiguator(),
        };
        let w = write_for(phase.clone());
        let WalPayload::Unlink(up) = phase_to_wal_payload(&phase, &w, Some(&test_keys()))
            .unwrap()
            .unwrap()
        else {
            panic!()
        };
        assert_eq!(up.source, NodeRef::Memory(MemoryId::pack(0, 1, 0)));
        assert_eq!(up.target, NodeRef::Memory(MemoryId::pack(0, 2, 0)));
    }

    #[test]
    fn update_kind_maps_through() {
        let phase = Phase::UpdateKind {
            id: MemoryId::pack(0, 1, 0),
            new_kind: MemoryKind::Semantic,
        };
        let w = write_for(phase.clone());
        let WalPayload::UpdateKind(p) = phase_to_wal_payload(&phase, &w, Some(&test_keys()))
            .unwrap()
            .unwrap()
        else {
            panic!()
        };
        assert_eq!(p.memory_id, MemoryId::pack(0, 1, 0));
        assert_eq!(p.new_kind, MemoryKind::Semantic);
    }

    #[test]
    fn update_session_maps_through() {
        let phase = Phase::UpdateSession {
            id: MemoryId::pack(0, 1, 0),
            new_session_id: SessionId(42),
        };
        let w = write_for(phase.clone());
        let WalPayload::UpdateSession(p) = phase_to_wal_payload(&phase, &w, Some(&test_keys()))
            .unwrap()
            .unwrap()
        else {
            panic!()
        };
        assert_eq!(p.memory_id, MemoryId::pack(0, 1, 0));
        assert_eq!(p.new_session_id, SessionId(42));
    }

    #[test]
    fn upsert_memory_maps_to_encode_payload() {
        let id = MemoryId::pack(0, 1, 0);
        let ingested_at = 1_700_000_000_000;
        let phase = Phase::UpsertMemory {
            source_context: None,
            id,
            text: "hello".into(),
            vector: Some(Box::new([0.5_f32; brain_embed::VECTOR_DIM])),
            kind: MemoryKind::Episodic,
            salience: Salience::new(0.7),
            session_id: SessionId(3),
            ingested_at,
            arena_slot: 7,
            embedding_model_fp: [0xCC; 16],
            content_hash: Some([0xDD; 32]),
            deduplicate: true,
            subject: None,
            tier: brain_core::TrustTier::Observed,
        };
        let w = write_for(phase.clone());
        let WalPayload::Encode(ep) = phase_to_wal_payload(&phase, &w, Some(&test_keys()))
            .unwrap()
            .unwrap()
        else {
            panic!("expected Encode payload")
        };
        assert_eq!(ep.memory_id, id);
        assert_eq!(ep.created_at_unix_nanos, ingested_at);
        assert_eq!(ep.session_id, SessionId(3));
        assert_eq!(ep.kind, MemoryKind::Episodic);
        assert!((ep.salience_initial - 0.7).abs() < 1e-6);
        assert_eq!(ep.embedding_model_fp, [0xCC; 16]);
        assert!(
            !ep.sealed_text.is_empty(),
            "the encode path seals the text before the record is built",
        );
        assert_ne!(
            ep.sealed_text.as_slice(),
            b"hello".as_slice(),
            "and what rides the record is the ciphertext, not the text",
        );
        assert_eq!(ep.text_len, 5, "the plaintext length rides beside the seal");
        assert!(!ep.sealed_vector.is_empty());
        assert_eq!(
            ep.vector_dims as usize,
            brain_embed::VECTOR_DIM,
            "the embedding's dimension rides beside its seal, which replay \
             cannot read off a ciphertext",
        );
        assert_eq!(
            ep.content_hash,
            Some([0xDD; 32]),
            "the dedup preimage is pinned, because replay can no longer \
             compute one from a sealed text",
        );
        assert!(
            ep.edges.is_empty(),
            "unified path puts edges in their own phases"
        );
        assert!(ep.deduplicate);
        assert!(ep.sealed_source_context.is_empty());
    }

    #[test]
    fn an_encode_with_no_key_source_refuses_wal_mapping() {
        let phase = Phase::UpsertMemory {
            source_context: None,
            id: MemoryId::pack(0, 2, 0),
            text: "hello".into(),
            vector: Some(Box::new([0.5_f32; brain_embed::VECTOR_DIM])),
            kind: MemoryKind::Episodic,
            salience: Salience::new(0.7),
            session_id: SessionId(3),
            ingested_at: 1_700_000_000_000,
            arena_slot: 2,
            embedding_model_fp: [0xCC; 16],
            content_hash: None,
            deduplicate: false,
            subject: None,
            tier: brain_core::TrustTier::Observed,
        };
        let w = write_for(phase.clone());
        assert_eq!(
            phase_to_wal_payload(&phase, &w, None),
            Err(WalMapError::EncodeSeal(MemoryPayloadError::NoSpaceKey)),
        );
    }

    #[test]
    fn phases_without_mapping_return_none() {
        // RejectMerge — resolves a merge proposal at apply time; needs a
        // handler-side pre-resolution before it can be WAL-mapped.
        let phase = Phase::RejectMerge {
            proposal_id: brain_core::MergeId::new(),
            at_unix_nanos: 1_700_000_000_000,
        };
        let w = write_for(phase.clone());
        assert!(phase_to_wal_payload(&phase, &w, Some(&test_keys()))
            .unwrap()
            .is_none());
    }
}
