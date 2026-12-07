use std::marker::PhantomData;

#[cfg(feature = "enabled")]
use super::counter::Counter;

/// A fixed label set whose values map to dense indices in declaration order.
pub trait Labels: Copy + Send + Sync + 'static {
    /// Exported label names in index order.
    const NAMES: &'static [&'static str];

    /// Returns the index of this value's unique entry in `NAMES` without allocating.
    fn index(self) -> usize;
}

/// Defines a label enum with static names and declaration-order indices.
#[macro_export]
macro_rules! label_enum {
    ($vis:vis enum $name:ident { $($variant:ident => $label:literal),+ $(,)? }) => {
        #[doc = "A fixed set of metric label values."]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        $vis enum $name {
            $(#[doc = $label] $variant),+
        }

        impl $crate::Labels for $name {
            const NAMES: &'static [&'static str] = &[$($label),+];

            #[inline(always)]
            fn index(self) -> usize {
                self as usize
            }
        }

        impl $name {
            /// All label values in index order.
            pub const ALL: [Self; <Self as $crate::Labels>::NAMES.len()] = [$(Self::$variant),+];
        }
    };
}

/// Independent counters indexed by a fixed label set.
///
/// Enabled builds allocate one counter per label at construction. Disabled builds
/// store no counters.
///
/// A manual `Labels` implementation must return an in-range index for each
/// value. Enabled reads and writes panic if an implementation violates that bound.
pub struct CounterVec<L: Labels> {
    #[cfg(feature = "enabled")]
    counters: Box<[Counter]>,
    labels: PhantomData<L>,
}

impl<L: Labels> CounterVec<L> {
    /// Creates a zeroed counter for each label when telemetry is enabled.
    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    pub fn new() -> Self {
        Self {
            #[cfg(feature = "enabled")]
            counters: (0..L::NAMES.len()).map(|_| Counter::new()).collect(),
            labels: PhantomData,
        }
    }

    /// Adds to one label without allocating.
    #[cfg(feature = "enabled")]
    #[inline]
    pub fn add(&self, label: L, amount: u64) {
        self.counters[label.index()].add(amount);
    }

    /// Discards the increment in a disabled build.
    #[cfg(not(feature = "enabled"))]
    #[inline(always)]
    pub fn add(&self, _label: L, _amount: u64) {}

    /// Increments one label without allocating.
    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    pub fn inc(&self, label: L) {
        self.add(label, 1);
    }

    /// Loads one label's count without allocating.
    #[cfg(feature = "enabled")]
    #[inline]
    pub fn get(&self, label: L) -> u64 {
        self.counters[label.index()].get()
    }

    /// Returns zero in a disabled build.
    #[cfg(not(feature = "enabled"))]
    #[inline(always)]
    pub fn get(&self, _label: L) -> u64 {
        0
    }

    /// Reads counts lazily in label order without allocating.
    ///
    /// Counts are read independently and can reflect concurrent increments.
    #[cfg(feature = "enabled")]
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (&'static str, u64)> + '_ {
        L::NAMES
            .iter()
            .copied()
            .zip(self.counters.iter().map(Counter::get))
    }

    /// Returns an empty iterator in a disabled build.
    #[cfg(not(feature = "enabled"))]
    #[inline(always)]
    pub fn iter(&self) -> impl Iterator<Item = (&'static str, u64)> + '_ {
        std::iter::empty()
    }
}

impl<L: Labels> Default for CounterVec<L> {
    /// Creates a zeroed counter vector.
    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    label_enum! {
        enum Outcome {
            Accepted => "accepted",
            Refused => "refused",
        }
    }

    #[test]
    fn label_enum_indexes_densely() {
        assert_eq!(Outcome::ALL, [Outcome::Accepted, Outcome::Refused]);
        assert_eq!(Outcome::NAMES, ["accepted", "refused"]);
        for (index, label) in Outcome::ALL.into_iter().enumerate() {
            assert_eq!(label.index(), index);
        }
    }

    #[test]
    fn counter_vec_counts_per_label() {
        let counters = CounterVec::<Outcome>::new();
        assert_eq!(counters.get(Outcome::Accepted), 0);
        assert_eq!(counters.get(Outcome::Refused), 0);
        let initial_count = counters.iter().count();
        counters.add(Outcome::Refused, 2);
        counters.inc(Outcome::Accepted);
        counters.inc(Outcome::Refused);

        if cfg!(feature = "enabled") {
            assert_eq!(initial_count, Outcome::NAMES.len());
            assert_eq!(counters.get(Outcome::Accepted), 1);
            assert_eq!(counters.get(Outcome::Refused), 3);
            assert_eq!(
                counters.iter().collect::<Vec<_>>(),
                [("accepted", 1), ("refused", 3)]
            );
        } else {
            assert_eq!(initial_count, 0);
            assert_eq!(counters.get(Outcome::Accepted), 0);
            assert_eq!(counters.get(Outcome::Refused), 0);
            assert_eq!(counters.iter().next(), None);
            assert_eq!(std::mem::size_of_val(&counters), 0);
        }
    }
}
