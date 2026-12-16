//! The writes one lane turn runs together.
//!
//! A space's lane hands its driver every write queued behind the one it
//! starts that may share its turn. Those writes are staged in admission
//! order under one hold of the space's writer, their records are submitted
//! to the log in one batch, and they are applied in LSN order, which is
//! their admission order. A group whose writes may share a turn also shares
//! the write pipeline with the groups still in flight ahead of it, as long
//! as none of its writes names their requests or content.
//!
//! Only native ENCODEs and their content probes share a turn, and only when
//! no two of them name the same request or the same content: staging each
//! one reads the space without the effects of the writes staged ahead of it,
//! so a request receipt or a content binding one of them would find must not
//! be pending in the same turn. Every other write takes a turn of its own.

use brain_core::RequestId;
use brain_ops::OpError;

use super::registry::LaneWork;
use super::writes::SlotWrite;

/// What decides whether two writes may share a lane turn: the request each
/// one answers and the content each one binds by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TurnFacts {
    request_id: RequestId,
    content_hash: [u8; 32],
}

impl TurnFacts {
    pub fn new(request_id: RequestId, content_hash: [u8; 32]) -> Self {
        Self {
            request_id,
            content_hash,
        }
    }

    /// Whether staging one of the two could read the other's pending
    /// effect.
    pub fn overlaps(&self, other: &Self) -> bool {
        self.request_id == other.request_id || self.content_hash == other.content_hash
    }
}

/// Writes that run in one lane turn, in admission order; never empty.
pub struct WriteGroup {
    writes: Vec<SlotWrite>,
    /// Each write's turn facts; `None` for a write that runs alone.
    facts: Vec<Option<TurnFacts>>,
}

impl WriteGroup {
    pub fn of(write: SlotWrite) -> Self {
        let facts = write.turn_facts();
        Self {
            writes: vec![write],
            facts: vec![facts],
        }
    }

    /// Whether `next`, queued right behind this group, may share its turn.
    pub fn admits(&self, next: &Self) -> bool {
        let [Some(candidate)] = next.facts.as_slice() else {
            return false;
        };
        self.facts.iter().all(|member| {
            member
                .as_ref()
                .is_some_and(|member| !member.overlaps(candidate))
        })
    }

    /// Every write's turn facts when each of them may share a turn; `None`
    /// when one of them runs alone.
    pub fn turn_facts(&self) -> Option<Vec<TurnFacts>> {
        self.facts.iter().copied().collect()
    }

    /// Take `next` into this group's turn, behind every write in it.
    pub fn absorb(&mut self, next: Self) {
        self.writes.extend(next.writes);
        self.facts.extend(next.facts);
    }

    /// Bytes the group's writes keep in memory until they are answered.
    pub fn admission_bytes(&self) -> u64 {
        self.writes.iter().map(SlotWrite::admission_bytes).sum()
    }

    pub fn into_writes(self) -> Vec<SlotWrite> {
        self.writes
    }

    /// Answer every write with `refusal`: backpressure is repeated as is,
    /// any other refusal reaches the writes behind the first as an internal
    /// error carrying its text.
    pub fn refuse(self, refusal: OpError) {
        let mut writes = self.writes.into_iter();
        let Some(first) = writes.next() else {
            return;
        };
        for write in writes {
            write.refuse(repeated(&refusal));
        }
        first.refuse(refusal);
    }

    /// Answer every write with a refusal `refusal` makes.
    pub fn refuse_each(self, refusal: impl Fn() -> OpError) {
        for write in self.writes {
            write.refuse(refusal());
        }
    }
}

fn repeated(refusal: &OpError) -> OpError {
    match refusal {
        OpError::SpaceWriteBackpressure {
            cause,
            retry_after_ms,
        } => OpError::SpaceWriteBackpressure {
            cause: *cause,
            retry_after_ms: *retry_after_ms,
        },
        other => OpError::Internal(other.to_string()),
    }
}
