//! The per-(namespace, space) owner registry: each resident space generation
//! is owned by its own slot, and writes to a space are serialised through that
//! slot's lane while reads go straight to its published generation.

mod hints;
mod metrics;
mod residency;
mod slot;
mod write_lane;

use brain_core::{NamespaceId, SpaceId};
use brain_ops::OpError;

#[expect(unused_imports)]
pub use hints::{HintObservation, HintSnapshot, HintStores, SpaceWorkHints};
#[expect(unused_imports)]
pub use metrics::{RegistryMetrics, RegistryReport, ReportPhase, SlotCensus};
#[expect(unused_imports)]
pub use residency::{Drain, Evictable, RegistryBounds, Residency};
#[expect(unused_imports)]
pub use slot::{
    OpenTicket, OpenTurn, OpenWait, PublishedRead, ReadySlot, SlotFault, SlotKind, SlotPhase,
    SlotRead, SlotReadError, SlotState, SpaceSlot,
};
#[expect(unused_imports)]
pub use write_lane::{Backpressure, JobClass, LaneAdmission, LaneLoad, LaneWork, WriteLane};

/// The space a slot owns: a tenant namespace and a named space in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SlotKey {
    namespace: NamespaceId,
    space: SpaceId,
}

#[cfg_attr(not(test), expect(dead_code))]
impl SlotKey {
    /// Refuses the system namespace, which holds no tenant data, and the nil
    /// space, which names no space.
    pub fn new(namespace: NamespaceId, space: SpaceId) -> Result<Self, OpError> {
        if namespace.is_system() {
            return Err(OpError::InvalidRequest(
                "the system namespace holds no spaces".into(),
            ));
        }
        if space == SpaceId::NIL {
            return Err(OpError::InvalidRequest("a space must be named".into()));
        }
        Ok(Self { namespace, space })
    }

    pub fn namespace(self) -> NamespaceId {
        self.namespace
    }

    pub fn space(self) -> SpaceId {
        self.space
    }
}
