use brain_core::nodes::assertion_derivation::{
    ComposeFailure, ComposeReason, ComposeRefusal, FactField, FactFieldPath, FactPathSegment,
};

pub fn fact_path(ordinal: u32) -> FactFieldPath {
    FactFieldPath::new(ordinal, &[]).expect("bounded compose ordinal")
}

/// A location a whole compose response cannot address: past a bound it is
/// over the limit, otherwise the response does not fit the compose schema.
pub fn compose_failure(refusal: ComposeRefusal) -> ComposeFailure {
    match refusal.reason() {
        ComposeReason::LimitExceeded => ComposeFailure::LimitExceeded,
        _ => ComposeFailure::InvalidOutput,
    }
}

/// Builds locations inside one compose fact. A location the compose schema
/// cannot hold is refused as `InvalidSchema` at its parent, so no provider
/// output can name a field a fact path cannot carry.
pub trait ValidationPath {
    fn field(self, field: FactField) -> Result<Self, ComposeRefusal>
    where
        Self: Sized;
    fn item(self, index: usize) -> Result<Self, ComposeRefusal>
    where
        Self: Sized;
    fn refuse(self, reason: ComposeReason) -> ComposeRefusal;
    /// Refuses `reason` at `field`, or at this location when `field` cannot
    /// sit under it.
    fn refuse_at(self, field: FactField, reason: ComposeReason) -> ComposeRefusal;
}

impl ValidationPath for FactFieldPath {
    fn field(self, field: FactField) -> Result<Self, ComposeRefusal> {
        self.child(FactPathSegment::Field(field))
            .map_err(|_| self.refuse(ComposeReason::InvalidSchema))
    }

    fn item(self, index: usize) -> Result<Self, ComposeRefusal> {
        let index = u16::try_from(index).map_err(|_| self.refuse(ComposeReason::LimitExceeded))?;
        self.child(FactPathSegment::Index(index))
            .map_err(|_| self.refuse(ComposeReason::InvalidSchema))
    }

    fn refuse(self, reason: ComposeReason) -> ComposeRefusal {
        ComposeRefusal::new(reason, self)
    }

    fn refuse_at(self, field: FactField, reason: ComposeReason) -> ComposeRefusal {
        self.field(field).unwrap_or(self).refuse(reason)
    }
}
