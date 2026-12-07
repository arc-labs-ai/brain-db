use std::ops::Deref;

/// Stores a value inline with at least 128-byte alignment and no heap allocation.
#[repr(align(128))]
pub struct Padded<T>(T);

impl<T> Padded<T> {
    /// Wraps a value without allocating.
    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    pub const fn new(value: T) -> Self {
        Self(value)
    }
}

impl<T: Default> Default for Padded<T> {
    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T> Deref for Padded<T> {
    type Target = T;

    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Counter, ENABLED};
    use std::mem::{align_of, size_of};

    #[test]
    fn padded_is_128_aligned() {
        assert_eq!(align_of::<Padded<Counter>>(), 128);
        assert_eq!(*Padded::new(7_u64), 7);
        assert_eq!(Padded::<Counter>::default().get(), 0);
        if !ENABLED {
            assert_eq!(size_of::<Padded<Counter>>(), 0);
        }
    }
}
