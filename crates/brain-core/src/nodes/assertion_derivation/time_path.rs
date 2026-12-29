use super::CandidateRef;
use crate::nodes::{AnchorOffset, AnchorRelation};

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ProposedTimeUse {
    Standalone,
    CreatedAt {
        relation: AnchorRelation,
        offset: Option<AnchorOffset>,
    },
    Assertion {
        target: CandidateRef,
        relation: AnchorRelation,
        offset: Option<AnchorOffset>,
    },
}

impl ProposedTimeUse {
    #[must_use]
    pub const fn target(&self) -> Option<CandidateRef> {
        match self {
            Self::Assertion { target, .. } => Some(*target),
            Self::Standalone | Self::CreatedAt { .. } => None,
        }
    }

    pub fn remap_reference(&mut self, map: impl FnOnce(CandidateRef) -> CandidateRef) {
        if let Self::Assertion { target, .. } = self {
            *target = map(*target);
        }
    }
}
