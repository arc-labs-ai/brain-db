use brain_core::{EntityId, MemoryId, SessionId};
use redb::{ReadableTable, StorageError};

use super::cursor::{Candidate, CandidateRefusal};
use super::{
    archive_table, CursorItem, EntityBinding, IndexKey, ReadBudget, ScopedRead, ScopedReadError,
};
use crate::entity::{
    ops::{fold_name, normalize_name, MERGE_REDIRECT_MAX_HOPS},
    subject_names::subject_name_tag_normalized,
};
use crate::tables::entity::{EntityMetadata, EntityVersion};
use crate::tables::entity_mention::{
    citations_for_mention_bounds, mentions_of_entity_bounds, EntityMentionRow, MentionKeyError,
    MentionPayload, ENTITY_MENTIONS_TABLE, ENTITY_MENTION_CITATIONS_TABLE,
};
use crate::{VersionDisposition, VersionId, VersionRow, VersionStoreError};

pub struct VisibleEntity {
    id: VersionId,
    row: EntityMetadata,
    binding: Option<VersionId>,
}

impl VisibleEntity {
    #[must_use]
    pub const fn id(&self) -> VersionId {
        self.id
    }

    #[must_use]
    pub const fn row(&self) -> &EntityMetadata {
        &self.row
    }

    #[must_use]
    pub const fn binding(&self) -> Option<VersionId> {
        self.binding
    }
}

impl ScopedRead<'_> {
    pub fn entity_candidates(
        &self,
        key: IndexKey,
    ) -> Result<impl Iterator<Item = Result<Candidate, StorageError>> + '_, ScopedReadError> {
        let range = match key {
            IndexKey::Entities => Some(self.memory.versions.entity_candidates(None)?),
            IndexKey::Binding(binding) => {
                Some(self.memory.versions.entity_candidates(Some(binding))?)
            }
            _ => None,
        };
        Ok(range
            .into_iter()
            .flatten()
            .map(|entry| entry.map(Candidate::Entity)))
    }

    pub fn entity(
        &self,
        key: IndexKey,
        candidate: VersionRow,
        budget: &mut impl ReadBudget,
    ) -> Result<CursorItem, ScopedReadError> {
        let (entity, binding) = match (key, candidate) {
            (IndexKey::Entity(_) | IndexKey::Entities, VersionRow::Entity(id)) => (id, None),
            (
                IndexKey::Binding(binding),
                VersionRow::EntityName { entity, .. }
                | VersionRow::Alias { entity, .. }
                | VersionRow::SubjectName { entity, .. },
            ) => (entity, Some(binding)),
            _ => return Ok(CursorItem::Refused(CandidateRefusal::DifferentVersion)),
        };
        let binding_id = if binding.is_some() {
            budget.lookup()?;
            let Some(image) = self.memory.versions.visible(candidate, self.valid_at)? else {
                return Ok(CursorItem::Refused(CandidateRefusal::Invisible));
            };
            Some(image.header().id())
        } else {
            None
        };
        let Some((id, row)) = self.entity_image(entity, budget)? else {
            return Ok(CursorItem::Refused(CandidateRefusal::Invisible));
        };
        match binding {
            Some(EntityBinding::Name(kind, tag))
                if row.entity_type() != kind || row.name_tag != tag =>
            {
                return Ok(CursorItem::Refused(CandidateRefusal::DifferentVersion));
            }
            Some(EntityBinding::Alias(kind, _)) if row.entity_type() != kind => {
                return Ok(CursorItem::Refused(CandidateRefusal::DifferentVersion));
            }
            _ => {}
        }
        if matches!(key, IndexKey::Entities) && row.merged_into().is_some() {
            return Ok(CursorItem::Refused(CandidateRefusal::DifferentVersion));
        }
        if !self.entity_source(&row, binding, budget)? {
            return Ok(CursorItem::Refused(CandidateRefusal::NotAdmitted));
        }
        let Some((id, row)) = self.canonical_entity(id, row, budget)? else {
            return Ok(CursorItem::Refused(CandidateRefusal::Invisible));
        };
        Ok(CursorItem::Entity(VisibleEntity {
            id,
            row,
            binding: binding_id,
        }))
    }

    fn entity_image(
        &self,
        id: EntityId,
        budget: &mut impl ReadBudget,
    ) -> Result<Option<(VersionId, EntityMetadata)>, ScopedReadError> {
        budget.lookup()?;
        let Some(current) = self.entities.get(id.to_bytes())? else {
            return Ok(None);
        };
        let bytes = current.value();
        let current_grant = budget.reserve_scratch(bytes.len().saturating_mul(2))?;
        let current = decode_archive::<EntityMetadata>(bytes)?;
        if current.entity_id() != id || current.scope() != self.scope || current.is_orphaned() {
            return Ok(None);
        }
        drop(current);
        drop(current_grant);
        budget.lookup()?;
        let Some(image) = self
            .memory
            .versions
            .visible(VersionRow::Entity(id), self.valid_at)?
        else {
            return Ok(None);
        };
        budget.retain_bytes(image.payload().len().saturating_mul(2))?;
        Ok(Some((image.header().id(), EntityVersion::open(&image)?)))
    }

    fn canonical_entity(
        &self,
        mut id: VersionId,
        mut row: EntityMetadata,
        budget: &mut impl ReadBudget,
    ) -> Result<Option<(VersionId, EntityMetadata)>, ScopedReadError> {
        for _ in 0..=MERGE_REDIRECT_MAX_HOPS {
            let Some(target) = row.merged_into() else {
                return Ok(Some((id, row)));
            };
            budget.lookup()?;
            let redirect = self
                .memory
                .versions
                .visible(VersionRow::EntityRedirect(row.entity_id()), self.valid_at)?;
            if !redirect.is_some_and(|image| {
                image.header().disposition()
                    == (VersionDisposition::Superseded {
                        by: VersionRow::Entity(target),
                    })
            }) {
                return Err(VersionStoreError::Corrupt("entity and redirect disagree").into());
            }
            let Some(next) = self.entity_image(target, budget)? else {
                return Ok(None);
            };
            (id, row) = next;
        }
        Err(VersionStoreError::Corrupt("entity redirect depth exceeded").into())
    }

    fn entity_source(
        &self,
        entity: &EntityMetadata,
        binding: Option<EntityBinding>,
        budget: &mut impl ReadBudget,
    ) -> Result<bool, ScopedReadError> {
        let mentions = self.txn.open_table(archive_table(&ENTITY_MENTIONS_TABLE))?;
        let citations = self.txn.open_table(ENTITY_MENTION_CITATIONS_TABLE)?;
        let (lo, hi) = mentions_of_entity_bounds(self.scope, entity.entity_id());
        budget.charge()?;
        let mut spellings = mentions.range(lo..=hi)?;
        loop {
            budget.charge()?;
            let Some((key, spelling)) = spellings.next().transpose()? else {
                return Ok(binding.is_none()
                    && self.scope.is_knowledge_space()
                    && !entity.has_name_tag()
                    && self.admission.holds_key(None)
                    && (self.admission.contributor)(None, SessionId::NONE));
            };
            let bytes = spelling.value();
            // The aligned archive, decoded ciphertext, opened spelling and its
            // decoded payload are scoped to a single mention.
            let _spelling_grant = budget.reserve_scratch(bytes.len().saturating_mul(4))?;
            let spelling = decode_archive::<EntityMentionRow>(bytes)?;
            let subject = spelling.subject();
            if spelling.key() != key.value() || !self.admission.holds_key(subject) {
                continue;
            }
            let opened =
                self.admission
                    .keys
                    .open_mention(subject, &spelling.aad(), spelling.sealed());
            let payload = match opened {
                Ok(bytes) => MentionPayload::decode(&bytes)?,
                Err(MentionKeyError::NoSubjectKey | MentionKeyError::NoSpaceKey) => continue,
                Err(error) => return Err(error.into()),
            };
            let matches = match binding {
                None => true,
                Some(EntityBinding::Name(kind, tag) | EntityBinding::Alias(kind, tag)) => {
                    let Some(keys) = self.admission.names else {
                        return Ok(false);
                    };
                    keys.name_tag(kind, &normalize_name(payload.spelling()))? == tag
                }
                Some(EntityBinding::SubjectName(tag)) => {
                    let Some(keys) = self.admission.names else {
                        return Ok(false);
                    };
                    subject_name_tag_normalized(keys, &fold_name(payload.spelling()))? == Some(tag)
                }
            };
            if !matches {
                continue;
            }
            let (lo, hi) = citations_for_mention_bounds(spelling.key());
            budget.charge()?;
            let mut entries = citations.range(lo..=hi)?;
            loop {
                budget.charge()?;
                let Some((key, citation)) = entries.next().transpose()? else {
                    break;
                };
                let citation = citation.value();
                if citation.key() != key.value()
                    || citation.is_archived()
                    || self
                        .recorded_at
                        .is_some_and(|cutoff| citation.recorded_at_unix_nanos() > cutoff)
                    || !(self.admission.contributor)(subject, citation.session())
                {
                    continue;
                }
                let source = citation.memory_id();
                if source == MemoryId::from_raw(0)
                    || self
                        .source(source, budget)?
                        .is_some_and(|memory| memory.subject() == subject)
                {
                    return Ok(true);
                }
            }
        }
    }
}

fn decode_archive<T>(bytes: &[u8]) -> Result<T, VersionStoreError>
where
    T: rkyv::Archive,
    for<'a> T::Archived: rkyv::bytecheck::CheckBytes<rkyv::api::high::HighValidator<'a, rkyv::rancor::Error>>
        + rkyv::Deserialize<T, rkyv::api::high::HighDeserializer<rkyv::rancor::Error>>,
{
    let mut aligned = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len());
    aligned.extend_from_slice(bytes);
    rkyv::from_bytes::<T, rkyv::rancor::Error>(&aligned)
        .map_err(|error| crate::snapshot::version_storage_error(error).into())
}
