use brain_core::nodes::assertion_derivation::{
    ComposeReason, ComposeRefusal, FactField, FactFieldPath, FactPathSegment,
};

pub fn fact_path(ordinal: u32) -> FactFieldPath {
    FactFieldPath::new(ordinal, &[]).expect("bounded compose ordinal")
}

pub trait ValidationPath {
    fn field(self, field: FactField) -> Self;
    fn item(self, index: usize) -> Result<Self, ComposeRefusal>
    where
        Self: Sized;
    fn refuse(self, reason: ComposeReason) -> ComposeRefusal;
}

impl ValidationPath for FactFieldPath {
    fn field(self, field: FactField) -> Self {
        self.child(FactPathSegment::Field(field))
            .expect("compose field")
    }

    fn item(self, index: usize) -> Result<Self, ComposeRefusal> {
        let index = u16::try_from(index).map_err(|_| self.refuse(ComposeReason::LimitExceeded))?;
        Ok(self
            .child(FactPathSegment::Index(index))
            .expect("compose array"))
    }

    fn refuse(self, reason: ComposeReason) -> ComposeRefusal {
        ComposeRefusal::new(reason, self)
    }
}
