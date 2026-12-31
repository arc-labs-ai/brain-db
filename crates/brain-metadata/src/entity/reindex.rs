//! Re-keying a space's entity name tags from one name-tag MAC key to
//! another — the index half of a space-key rotation
//! ([`super::rotation`]).
//!
//! A rotation changes the name-tag MAC key, so every stored tag becomes
//! incomputable at once and the uniqueness index stops matching. The
//! preimages are the entity mentions, so the re-key re-derives every tag
//! from them. What it rewrites, per entity row in the space:
//!
//! - the identity tag, re-derived from the row's **earliest surviving
//!   mention** — the same spelling a read renders the entity by;
//! - every alias tag, re-derived from every other surviving spelling;
//! - the row's own `name_tag` field, so it stays a digest under the key
//!   the space is actually on.
//!
//! Stated spellings ([`super::stated_aliases`]) keep their spelling sealed
//! as a mention's is, so the re-key moves each under its new tag; a row
//! whose subject was erased is dropped.
//!
//! Keyed tags derived from words rather than from mentions are re-keyed
//! from the words kept sealed beside them ([`super::key_words`]): every
//! description key, every open-reference key, and the identity tag of an
//! open entity (its name or its description, scoped to its anchor) and of
//! a speaker's group (its speaker and description). An open entity's
//! identity therefore never drifts to the words it is displayed by, and a
//! rotation leaves no key under the old tag key.
//!
//! A row with no surviving mention has no preimage: every subject that
//! named it has been erased, so it can never be named again. It is
//! marked `ORPHANED` and handed to collection rather than carried
//! forward under a tag nothing can compute.
//!
//! ## The identity tag follows the mentions, not the rename
//!
//! A rename moves the identity tag to the renamed spelling and demotes
//! the displaced one to an alias, while a read keeps rendering the
//! entity by its earliest surviving mention. A reindex re-derives from
//! that mention, so a rotation **inverts** a renamed row: the earliest
//! spelling becomes the identity tag again and the renamed one survives
//! as an alias. Both still resolve to the same entity id, which is what
//! resolution guarantees; which of the two is the identity key is not.

use crate::space_stats::GraphRowTable;
use brain_crypto::{NameTagMacKey, SealedSecret};
use redb::{ReadableTable, WriteTransaction};

use brain_core::{EntityId, EntityTypeId};

use super::ops::{
    entity_identity_get_inside_wtxn, entity_mention_views_inside_wtxn, entity_mentions_inside_wtxn,
    kind_qualified_name, normalize_name, rendered_name_from, EntityOpError, MentionResidency,
};
use super::rotation::TagSnapshot;
use super::wtxn_rows::mark_orphaned;
use crate::tables::entity::{
    flags, put_alias_binding, put_name_binding, remove_name_binding, track_alias_binding,
    ByNameTagKey, EntityMetadata, ENTITIES_TABLE, ENTITY_ALIAS_TAGS_TABLE,
    ENTITY_BY_NAME_TAG_TABLE, ENTITY_BY_TYPE_TABLE,
};
use crate::tables::entity_mention::{
    citations_for_mention_bounds, name_tag_with, MentionKeyError, MentionPayload, NameTag,
    NameTagKey, RowAad, SubjectDataKeys, SubjectId, TagGeneration, ENTITY_MENTION_CITATIONS_TABLE,
};
use crate::tables::scope::RowScope;
use zeroize::Zeroizing;

/// What a re-key did, for the operator's record of the rotation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RekeyedTags {
    /// Entity rows whose tags were rewritten.
    pub rewritten: usize,
    /// The rows found with no surviving mention. Marked `ORPHANED` and left
    /// for collection: no key can name them again.
    pub collected: Vec<EntityId>,
    /// The rows whose stored identity tag was not the tag of their earliest
    /// surviving mention — a rename, or an erasure that moved which mention
    /// is earliest. Each is re-keyed from the mention.
    pub drifted: Vec<EntityId>,
}

/// Rewrite every name tag in `scope` from `old` to `new`, in the caller's
/// transaction, opening mentions through `mentions`. The transaction must
/// already record the generation `new` keys ([`super::rotation::TagSnapshot`]),
/// so every tag computed in it is computed under that generation.
///
/// # Errors
/// [`EntityOpError::DuplicateNameTag`] when two rows would land on one
/// identity tag — two rows whose earliest surviving mention is now the same
/// name, which is a merge and not a rotation; storage and key errors.
/// Either way the caller's transaction must not commit.
pub fn rekey_space_tags(
    wtxn: &WriteTransaction,
    scope: RowScope,
    mentions: &dyn SubjectDataKeys,
    old: &NameTagMacKey,
    new: &NameTagMacKey,
) -> Result<RekeyedTags, EntityOpError> {
    let mut outcome = RekeyedTags::default();
    let ids = ids_in_scope(wtxn, scope)?;
    let generation = wtxn.tag_generation(scope)?;
    let under_new = Rekeyed {
        mac: new,
        generation,
        subjects: mentions,
    };
    super::stated_aliases::rekey_space_stated_aliases(wtxn, &under_new, scope)?;
    let kept = super::key_words::rekey_space_key_words(wtxn, &under_new, scope)?;

    for id in ids {
        let Some(row) = entity_identity_get_inside_wtxn(wtxn, id)? else {
            continue;
        };
        // A knowledge-base entity and an already-orphaned row carry
        // no tag: nothing is keyed under the MAC, so nothing moves.
        if !row.has_name_tag() {
            continue;
        }

        let mentions = entity_mentions_inside_wtxn(wtxn, id)?;
        let mut spellings = Vec::with_capacity(mentions.len());
        for mention in &mentions {
            let stable_plain =
                match under_new.open_mention(mention.subject(), &mention.aad(), mention.sealed()) {
                    Ok(plain) => plain,
                    Err(MentionKeyError::NoSubjectKey) => continue,
                    Err(error) => return Err(error.into()),
                };
            let stable_payload = MentionPayload::decode(&stable_plain)
                .map_err(|_| EntityOpError::MentionIndexCorrupt)?;
            if stable_payload.spelling().is_empty() {
                return Err(EntityOpError::MentionIndexCorrupt);
            }
            verify_citation_payloads(wtxn, &under_new, mention)?;
            spellings.push(stable_payload.spelling);
        }
        let views = entity_mention_views_inside_wtxn(wtxn, &under_new, id)?;
        let Some(name) =
            rendered_name_from(scope, &under_new, &views, MentionResidency::LiveOrArchived)
        else {
            mark_orphaned(wtxn, &under_new, id)?;
            outcome.collected.push(id);
            continue;
        };

        let entity_type = row.entity_type();
        // A declared individual keyed by its kind-qualified spelling
        // keeps that key, so it never claims the plain tag an entity of
        // another kind holds.
        // An entity identified by kept words keeps the identity they
        // derive.
        let canonical = match kept.get(&id) {
            Some(preimage) => preimage.clone(),
            None => {
                let plain = normalize_name(&name.canonical_name);
                row.kind
                    .iter()
                    .chain(row.kind_evidence().iter().map(|evidence| &evidence.kind))
                    .map(|kind| kind_qualified_name(&plain, kind))
                    .find(|qualified| {
                        name_tag_with(old.as_bytes(), entity_type, qualified) == row.name_tag
                    })
                    .unwrap_or(plain)
            }
        };
        let new_tag = under_new.name_tag(generation, entity_type, &canonical)?;
        if name_tag_with(old.as_bytes(), entity_type, &canonical) != row.name_tag {
            outcome.drifted.push(id);
        }

        drop_tags_of(wtxn, &row)?;
        super::subject_names::unindex_subject_names(wtxn, scope, id)?;
        // A tombstoned or merged row resolves through no index — its
        // resolver entries were torn down when it stopped resolving —
        // so the reindex re-keys the row and reinstates nothing.
        let resolving = row.flags & (flags::TOMBSTONED | flags::MERGED) == 0;
        if resolving {
            claim_tag(wtxn, &row, new_tag)?;
        }

        {
            let mut next = row.clone();
            next.name_tag = new_tag;
            let mut t = wtxn.open_table(ENTITIES_TABLE)?;
            t.put_graph_row(wtxn, &next.entity_id_bytes, &next)?;
        }

        if resolving {
            for spelling in spellings {
                // An open entity's spellings name it only once
                // confirmed; a speaker's group's spellings never do.
                if !row.names_by_spelling() {
                    continue;
                }
                let alias =
                    under_new.name_tag(generation, entity_type, &normalize_name(&spelling))?;
                if alias != new_tag {
                    put_alias_binding(
                        wtxn,
                        (
                            scope.namespace_id,
                            scope.space_id_bytes,
                            row.entity_type_id,
                            alias,
                            row.entity_id_bytes,
                        ),
                    )?;
                }
                super::subject_names::index_subject_name(wtxn, &under_new, scope, id, &spelling)?;
            }
        }

        outcome.rewritten += 1;
    }
    Ok(outcome)
}

/// Validate every citation's authenticated attributes before the reindex
/// changes any resolver rows for this entity.
fn verify_citation_payloads(
    wtxn: &WriteTransaction,
    keys: &dyn crate::tables::entity_mention::EntityKeys,
    stable: &crate::tables::entity_mention::EntityMentionRow,
) -> Result<(), EntityOpError> {
    let citations = wtxn.open_table(ENTITY_MENTION_CITATIONS_TABLE)?;
    let (lo, hi) = citations_for_mention_bounds(stable.key());
    for entry in citations.range(lo..=hi)? {
        let (key, value) = entry?;
        let citation = value.value();
        if citation.key() != key.value()
            || citation.scope() != stable.scope()
            || citation.stable_key() != stable.key()
        {
            return Err(EntityOpError::MentionIndexCorrupt);
        }
        let aad = citation.aad(stable)?;
        let plain = keys.open_mention(stable.subject(), &aad, citation.sealed_attributes())?;
        let payload =
            MentionPayload::decode(&plain).map_err(|_| EntityOpError::MentionIndexCorrupt)?;
        if !payload.spelling().is_empty() {
            return Err(EntityOpError::MentionIndexCorrupt);
        }
    }
    Ok(())
}

/// Every entity id in one scope, from the by-`(scope, type)` listing
/// index — which carries tombstoned and merged rows too, because their
/// `name_tag` field is keyed under the space key just the same.
fn ids_in_scope(wtxn: &WriteTransaction, scope: RowScope) -> Result<Vec<EntityId>, EntityOpError> {
    let t = wtxn.open_table(ENTITY_BY_TYPE_TABLE)?;
    let lo = (scope.namespace_id, scope.space_id_bytes, 0u32, [0x00u8; 16]);
    let hi = (
        scope.namespace_id,
        scope.space_id_bytes,
        u32::MAX,
        [0xFFu8; 16],
    );
    let mut out = Vec::new();
    for entry in t.range(lo..=hi)? {
        let (k, _) = entry?;
        out.push(EntityId::from(k.value().3));
    }
    Ok(out)
}

/// Drop one row's tag entries: its identity tag, by the tag the row
/// stores, and every alias tag that names it.
///
/// The trigrams and the vector are left alone — they are derived name
/// structure at space scope, not keyed under the MAC, so a rotation does
/// not touch them.
fn drop_tags_of(wtxn: &WriteTransaction, row: &EntityMetadata) -> Result<(), EntityOpError> {
    let scope = row.scope();
    {
        let mut t = wtxn.open_table(ENTITY_BY_NAME_TAG_TABLE)?;
        remove_name_binding(
            wtxn,
            &mut t,
            (
                scope.namespace_id,
                scope.space_id_bytes,
                row.entity_type_id,
                row.name_tag,
            ),
        )?;
    }
    let mut t = wtxn.open_table(ENTITY_ALIAS_TAGS_TABLE)?;
    let lo = (
        scope.namespace_id,
        scope.space_id_bytes,
        row.entity_type_id,
        [0x00u8; 32],
        [0x00u8; 16],
    );
    let hi = (
        scope.namespace_id,
        scope.space_id_bytes,
        row.entity_type_id,
        [0xFFu8; 32],
        [0xFFu8; 16],
    );
    for entry in t.extract_if(lo..=hi, |key, _| key.4 == row.entity_id_bytes)? {
        let (key, _) = entry?;
        track_alias_binding(wtxn, key.value(), false)?;
    }
    Ok(())
}

/// Put one row's identity tag in the uniqueness index under the new key.
///
/// The index is single-valued per `(scope, type)`, so a tag another row
/// already claimed is a refusal: two rows whose earliest surviving
/// mention is the same name cannot both hold the identity key, and
/// deciding which one does is a merge, not a rotation.
fn claim_tag(
    wtxn: &WriteTransaction,
    row: &EntityMetadata,
    new_tag: NameTag,
) -> Result<(), EntityOpError> {
    let scope = row.scope();
    let key: ByNameTagKey = (
        scope.namespace_id,
        scope.space_id_bytes,
        row.entity_type_id,
        new_tag,
    );
    let mut t = wtxn.open_table(ENTITY_BY_NAME_TAG_TABLE)?;
    if let Some(bytes) = t.get(&key)?.map(|g| g.value()) {
        if bytes != row.entity_id_bytes {
            return Err(EntityOpError::DuplicateNameTag {
                type_id: row.entity_type(),
                existing: EntityId::from(bytes),
            });
        }
    }
    put_name_binding(wtxn, &mut t, key, row.entity_id_bytes)?;
    Ok(())
}

/// The space's mentions, read under the staged MAC key the keystore has
/// not activated yet.
///
/// Every tag-writing path takes one key source, so the re-key hands it
/// one: the subject data keys it was given, and a name tag computed under
/// the rotation's **new** MAC key — the same construction the stored tags
/// have, under the generation the space is about to be on, and no other.
struct Rekeyed<'a> {
    mac: &'a NameTagMacKey,
    generation: TagGeneration,
    subjects: &'a dyn SubjectDataKeys,
}

impl NameTagKey for Rekeyed<'_> {
    fn name_tag(
        &self,
        generation: TagGeneration,
        entity_type: EntityTypeId,
        normalized_name: &str,
    ) -> Result<NameTag, MentionKeyError> {
        if generation != self.generation {
            return Err(MentionKeyError::TagGenerationUnavailable {
                generation: generation.get(),
            });
        }
        Ok(name_tag_with(
            self.mac.as_bytes(),
            entity_type,
            normalized_name,
        ))
    }
}

impl SubjectDataKeys for Rekeyed<'_> {
    fn holds_subject(&self, subject: SubjectId) -> bool {
        self.subjects.holds_subject(subject)
    }

    fn seal_subject_payload(
        &self,
        subject: SubjectId,
        aad: &RowAad,
        plaintext: &[u8],
    ) -> Result<SealedSecret, MentionKeyError> {
        self.subjects.seal_subject_payload(subject, aad, plaintext)
    }

    fn open_subject_payload(
        &self,
        subject: SubjectId,
        aad: &RowAad,
        sealed: &SealedSecret,
    ) -> Result<Zeroizing<Vec<u8>>, MentionKeyError> {
        self.subjects.open_subject_payload(subject, aad, sealed)
    }

    fn holds_space_payload_key(&self) -> bool {
        self.subjects.holds_space_payload_key()
    }

    fn seal_space_payload(
        &self,
        aad: &RowAad,
        plaintext: &[u8],
    ) -> Result<SealedSecret, MentionKeyError> {
        self.subjects.seal_space_payload(aad, plaintext)
    }

    fn open_space_payload(
        &self,
        aad: &RowAad,
        sealed: &SealedSecret,
    ) -> Result<Zeroizing<Vec<u8>>, MentionKeyError> {
        self.subjects.open_space_payload(aad, sealed)
    }
}
