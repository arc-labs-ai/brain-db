use std::collections::HashSet;

use brain_core::{
    MemoryId, PredicateId, Statement, StatementId, StatementObject, SubjectId, SubjectRef,
};
use redb::StorageError;
use smallvec::SmallVec;

use super::cursor::{Candidate, CandidateRefusal};
use super::{ClaimEnd, CursorBudget, CursorItem, IndexKey, ScopedRead, ScopedReadError};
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
        budget: &mut CursorBudget,
    ) -> Result<CursorItem, ScopedReadError> {
        self.select_claim(key, statement, posted, self.valid_at, false, budget)
    }

    /// A citation can describe a claim whose business validity has since ended.
    pub fn recorded_claim(
        &self,
        key: IndexKey,
        statement: StatementId,
        posted: Option<RecordStamp>,
        budget: &mut CursorBudget,
    ) -> Result<CursorItem, ScopedReadError> {
        self.select_claim(key, statement, posted, None, false, budget)
    }

    /// Ranking may weigh recorded withdrawals without presenting them as facts.
    pub fn claim_state(
        &self,
        key: IndexKey,
        statement: StatementId,
        posted: Option<RecordStamp>,
        budget: &mut CursorBudget,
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
        budget: &mut CursorBudget,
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
                    return Ok(CursorItem::Refused(Invisible))
                }
                crate::snapshot::VersionSelection::Different => {
                    return Ok(CursorItem::Refused(DifferentVersion))
                }
            }
        };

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
                version.sources().any(|id| id == memory) && self.admits_source(memory, budget)?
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
        let Some(evidence) = self.claim_evidence(&version, budget)? else {
            return Ok(CursorItem::Refused(NotAdmitted));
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
        budget: &mut CursorBudget,
    ) -> Result<Option<ClaimEvidence>, ScopedReadError> {
        let mut evidence = ClaimEvidence {
            count: 0,
            sample: SmallVec::new(),
        };
        let mut distinct_inline = SmallVec::<[MemoryId; brain_core::INLINE_EVIDENCE_CAP]>::new();
        let mut distinct_overflow = version.overflow().map(|_| HashSet::new());
        let mut has_citations = false;
        for memory in version.sources() {
            budget.charge()?;
            has_citations = true;
            let fresh = if let Some(distinct) = &mut distinct_overflow {
                distinct.insert(memory)
            } else if distinct_inline.contains(&memory) {
                false
            } else {
                distinct_inline.push(memory);
                true
            };
            if !fresh {
                continue;
            }
            if self.admits_source(memory, budget)? {
                evidence.count = evidence.count.saturating_add(1);
                if evidence.sample.len() < self.admission.evidence_limit {
                    evidence.sample.push(memory);
                }
            }
        }
        Ok((!has_citations || evidence.count > 0).then_some(evidence))
    }
}
