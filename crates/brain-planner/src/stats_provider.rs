//! Precision of statistics read from one space snapshot.

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Precision {
    Exact(u64),
    Estimated(u64),
    Unknown,
}

impl Precision {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Exact(_) => "exact",
            Self::Estimated(_) => "estimated",
            Self::Unknown => "unknown",
        }
    }

    #[must_use]
    pub const fn value(self) -> Option<u64> {
        match self {
            Self::Exact(value) | Self::Estimated(value) => Some(value),
            Self::Unknown => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StatsDimension {
    Rows,
    LexicalPostings,
}

pub trait StatsProvider {
    fn precision(&self, dimension: StatsDimension) -> Precision;
}

/// Cardinalities and their precision for RECALL planning diagnostics.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RecallEstimates {
    rows: Precision,
    lexical_postings: Precision,
}

impl RecallEstimates {
    #[must_use]
    pub fn read(provider: &impl StatsProvider) -> Self {
        Self {
            rows: provider.precision(StatsDimension::Rows),
            lexical_postings: provider.precision(StatsDimension::LexicalPostings),
        }
    }

    #[must_use]
    pub const fn rows(&self) -> Precision {
        self.rows
    }

    #[must_use]
    pub const fn lexical_postings(&self) -> Precision {
        self.lexical_postings
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeStats {
        rows: Precision,
        lexical_postings: Precision,
    }

    impl StatsProvider for FakeStats {
        fn precision(&self, dimension: StatsDimension) -> Precision {
            match dimension {
                StatsDimension::Rows => self.rows,
                StatsDimension::LexicalPostings => self.lexical_postings,
            }
        }
    }

    #[test]
    fn stats_provider_preserves_exact_and_estimated() {
        let estimates = RecallEstimates::read(&FakeStats {
            rows: Precision::Exact(0),
            lexical_postings: Precision::Estimated(0),
        });

        assert_eq!(estimates.rows().label(), "exact");
        assert_eq!(estimates.rows().value(), Some(0));
        assert_eq!(estimates.lexical_postings().label(), "estimated");
        assert_eq!(estimates.lexical_postings().value(), Some(0));
    }

    #[test]
    fn stats_provider_preserves_unknown() {
        let estimates = RecallEstimates::read(&FakeStats {
            rows: Precision::Unknown,
            lexical_postings: Precision::Unknown,
        });

        assert_eq!(estimates.rows().label(), "unknown");
        assert_eq!(estimates.rows().value(), None);
        assert_eq!(estimates.lexical_postings().label(), "unknown");
        assert_eq!(estimates.lexical_postings().value(), None);
    }
}
