use std::mem::size_of;

use brain_core::{
    MemoryId, PredicateId, Statement, StatementId, StatementObject, SubjectId, SubjectRef,
};
use redb::StorageError;
use smallvec::SmallVec;

use super::cursor::{Candidate, CandidateRefusal};
use super::{
    ClaimEnd, CursorItem, IndexKey, ReadBudget, ScopedRead, ScopedReadError, SourceAdmission,
};
use crate::tables::entity_mention::MentionKeyError;
use crate::tables::statement::{
    decode_object, statement_from_metadata, subject_from_bytes, StatementMetadata,
    StatementVersion, StatementVersionError,
};
use crate::{RecordStamp, VersionId, VersionRow};

/// A bounded sample and the distinct count of admitted source memories.
pub struct ClaimEvidence {
    count: u32,
    sample: SmallVec<[MemoryId; brain_core::INLINE_EVIDENCE_CAP]>,
}

impl ClaimEvidence {
    #[must_use]
    pub const fn count(&self) -> u32 {
        self.count
    }

    #[must_use]
    pub fn sample(&self) -> &[MemoryId] {
        &self.sample
    }
}

pub struct VisibleClaim {
    id: VersionId,
    version: StatementVersion,
    subject: SubjectRef,
    object: StatementObject,
    evidence: ClaimEvidence,
}

impl VisibleClaim {
    #[must_use]
    pub const fn id(&self) -> VersionId {
        self.id
    }

    #[must_use]
    pub const fn row(&self) -> &StatementMetadata {
        self.version.row()
    }

    #[must_use]
    pub const fn subject(&self) -> &SubjectRef {
        &self.subject
    }

    #[must_use]
    pub const fn object(&self) -> &StatementObject {
        &self.object
    }

    pub fn statement(&self) -> Result<Statement, ScopedReadError> {
        statement_from_metadata(self.row())
            .ok_or(crate::VersionStoreError::Corrupt("invalid statement image").into())
    }

    pub fn cites(&self, memory: MemoryId) -> bool {
        self.version.sources().any(|id| id == memory)
    }

    #[must_use]
    pub const fn evidence(&self) -> &ClaimEvidence {
        &self.evidence
    }
}

impl ScopedRead<'_> {
    pub fn claim_candidates(
        &self,
        key: IndexKey,
    ) -> Result<impl Iterator<Item = Result<Candidate, StorageError>> + '_, ScopedReadError> {
        let range = self.claim_postings.seek(self.scope, key)?;
        Ok(range.into_iter().flatten().map(|entry| {
            let (key, _) = entry?;
            let (_, _, _, _, id, (time, lsn, ordinal)) = key.value();
            Ok(Candidate::Claim(
                StatementId::from_bytes(id),
                Some(RecordStamp::new(time, lsn, ordinal)),
            ))
        }))
    }

    pub fn claim(
        &self,
        key: IndexKey,
        statement: StatementId,
        posted: Option<RecordStamp>,
        budget: &mut impl ReadBudget,
    ) -> Result<CursorItem, ScopedReadError> {
        self.select_claim(key, statement, posted, self.valid_at, false, budget)
    }

    /// A citation can describe a claim whose business validity has since ended.
    pub fn recorded_claim(
        &self,
        key: IndexKey,
        statement: StatementId,
        posted: Option<RecordStamp>,
        budget: &mut impl ReadBudget,
    ) -> Result<CursorItem, ScopedReadError> {
        self.select_claim(key, statement, posted, None, false, budget)
    }

    /// Ranking may weigh recorded withdrawals without presenting them as facts.
    pub fn claim_state(
        &self,
        key: IndexKey,
        statement: StatementId,
        posted: Option<RecordStamp>,
        budget: &mut impl ReadBudget,
    ) -> Result<CursorItem, ScopedReadError> {
        self.select_claim(key, statement, posted, None, true, budget)
    }

    fn select_claim(
        &self,
        key: IndexKey,
        statement: StatementId,
        posted: Option<RecordStamp>,
        valid_at: Option<u64>,
        inspect: bool,
        budget: &mut impl ReadBudget,
    ) -> Result<CursorItem, ScopedReadError> {
        use CandidateRefusal::{DifferentVersion, Invisible, NotAdmitted};

        budget.lookup()?;
        let row = VersionRow::Statement(statement);
        let versions = &self.memory.versions;
        let image = if inspect {
            let Some(image) = versions.image(row)? else {
                return Ok(CursorItem::Refused(DifferentVersion));
            };
            if posted.is_some_and(|stamp| image.header().id().recorded_from() != stamp) {
                return Ok(CursorItem::Refused(DifferentVersion));
            }
            image
        } else {
            match versions.select(row, posted, valid_at)? {
                crate::snapshot::VersionSelection::Visible(image) => image,
                crate::snapshot::VersionSelection::Invisible => {
                    return Ok(CursorItem::Refused(Invisible));
                }
                crate::snapshot::VersionSelection::Different => {
                    return Ok(CursorItem::Refused(DifferentVersion));
                }
            }
        };

        // The aligned archive, ciphertext, plaintext, decoded image and decoded
        // object may each occupy up to one archive-sized buffer.
        budget.retain_bytes(image.payload().len().saturating_mul(5))?;
        let version = match StatementVersion::open(&image, self.admission.keys) {
            Ok(version) => version,
            Err(StatementVersionError::Key(
                MentionKeyError::NoSubjectKey | MentionKeyError::NoSpaceKey,
            )) => return Ok(CursorItem::Refused(NotAdmitted)),
            Err(error) => return Err(error.into()),
        };
        let row = version.row();
        let subject = subject_from_bytes(row.subject_entity_bytes, row.subject_kind).ok_or(
            crate::VersionStoreError::Corrupt("invalid statement subject"),
        )?;
        let object = decode_object(&row.object_blob).ok_or(crate::VersionStoreError::Corrupt(
            "invalid statement object",
        ))?;
        let predicate = PredicateId::from(row.predicate_id);
        let matches = match key {
            IndexKey::Claim(id) => id == statement,
            IndexKey::Claims => true,
            IndexKey::Source(memory) => {
                let mut cited = false;
                for id in version.sources() {
                    budget.charge()?;
                    if id == memory {
                        cited = true;
                        break;
                    }
                }
                cited
                    && matches!(
                        self.source_admission(memory, budget)?,
                        SourceAdmission::Admitted
                    )
            }
            IndexKey::Predicate(sense) => sense == predicate,
            IndexKey::Endpoint {
                end,
                entity,
                predicate: sense,
            } => {
                sense.is_none_or(|sense| sense == predicate)
                    && match end {
                        ClaimEnd::Subject => subject.as_entity() == Some(entity),
                        ClaimEnd::Object => object.as_entity() == Some(entity),
                    }
            }
            _ => false,
        };
        if !matches {
            return Ok(CursorItem::Refused(DifferentVersion));
        }
        let contributor = row.asserted_by_bytes.map(SubjectId::from_bytes);
        if !(self.admission.contributor)(contributor, row.session()) {
            return Ok(CursorItem::Refused(NotAdmitted));
        }
        let evidence = match self.claim_evidence(&version, budget)? {
            Ok(evidence) => evidence,
            Err(refusal) => return Ok(CursorItem::Refused(refusal)),
        };
        Ok(CursorItem::Claim(VisibleClaim {
            id: image.header().id(),
            version,
            subject,
            object,
            evidence,
        }))
    }

    fn claim_evidence(
        &self,
        version: &StatementVersion,
        budget: &mut impl ReadBudget,
    ) -> Result<Result<ClaimEvidence, CandidateRefusal>, ScopedReadError> {
        let mut evidence = ClaimEvidence {
            count: 0,
            sample: SmallVec::new(),
        };
        let count = version
            .row()
            .evidence_inline
            .len()
            .saturating_add(version.overflow().map_or(0, |row| row.memory_ids.len()));
        let sample_capacity = count.min(self.admission.evidence_limit);
        if sample_capacity > brain_core::INLINE_EVIDENCE_CAP {
            budget.retain_bytes(sample_capacity.saturating_mul(size_of::<MemoryId>()))?;
            evidence.sample = SmallVec::with_capacity(sample_capacity);
        }

        // One ordinal per citation preserves first-seen evidence order after deduplication.
        let _distinct = if count > brain_core::INLINE_EVIDENCE_CAP {
            Some(budget.reserve_scratch(count.saturating_mul(size_of::<(MemoryId, usize)>()))?)
        } else {
            None
        };
        let mut cited =
            SmallVec::<[(MemoryId, usize); brain_core::INLINE_EVIDENCE_CAP]>::with_capacity(count);
        for (ordinal, memory) in version.sources().enumerate() {
            budget.charge()?;
            cited.push((memory, ordinal));
        }
        if count > 1 {
            // Both in-place sorts are charged one row per binary level.
            let sort_work = count.saturating_mul((count - 1).ilog2() as usize + 1);
            budget.charge_many(sort_work)?;
            cited.sort_unstable_by_key(|&(memory, ordinal)| (memory.to_be_bytes(), ordinal));
            cited.dedup_by_key(|entry| entry.0);
            budget.charge_many(sort_work)?;
            cited.sort_unstable_by_key(|entry| entry.1);
        }
        let (mut denied, mut excluded) = (false, false);
        for (memory, _) in cited {
            budget.evidence_candidate()?;
            match self.source_admission(memory, budget)? {
                SourceAdmission::Admitted => {
                    evidence.count = evidence.count.saturating_add(1);
                    if evidence.sample.len() < self.admission.evidence_limit {
                        evidence.sample.push(memory);
                    }
                }
                SourceAdmission::Unavailable => {}
                SourceAdmission::Excluded => excluded = true,
                SourceAdmission::Denied => denied = true,
            }
        }
        Ok(if count == 0 || evidence.count > 0 {
            Ok(evidence)
        } else if excluded || !denied {
            Err(CandidateRefusal::UnavailableSources)
        } else {
            Err(CandidateRefusal::NotAdmitted)
        })
    }
}
