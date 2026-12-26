//! Unified write model.
//!
//! Every mutation in Brain — encode, forget, link, entity create,
//! statement supersede, extractor outcome, slot reclaim — is a
//! [`Write`] composed of one or more [`Phase`]s. The writer applies
//! all phases of a write against one redb `WriteTransaction`, in one
//! WAL append envelope, with one event burst.
//!
//! Outside an explicit transaction every wire request is a one-phase
//! (or small-N-phase) write. `TXN_COMMIT` buffers phases across many
//! wire calls and submits them as one [`Write`].
//!
//! This model draws no line between "substrate" and "typed-graph"
//! writes: there is a write, with phases, going through one writer
//! queue.

pub mod id;
pub mod phase;
mod space_encode;
pub mod transaction;

pub use id::{AllocatedId, IdKind, WriteId};
pub use phase::{
    EvidenceRefPhase, Phase, PhaseAck, SupersedeReplacement, SupersedeReplacementId,
    SupersedeTarget, TombstoneTarget, WritePhase,
};
pub use space_encode::{
    EncodeSource, SpaceEncodeIntent, SpaceEncodeIntentError, SpaceEncodeRequestKey,
};
pub use transaction::{PendingStage, Write, WriteAck};
