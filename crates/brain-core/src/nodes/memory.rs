//! Memory and salience types.

use serde::{Deserialize, Serialize};

use crate::ids::{MemoryId, SessionId, SpaceId};

use super::default_assertion::{IngestedAt, SourceContext};

/// Three durable kinds. The kind sets the memory's salience half-life.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum MemoryKind {
    /// Default. 30-day salience half-life. Created by clients via `ENCODE`.
    Episodic,
    /// 365-day salience half-life. Created by clients via `ENCODE` with
    /// `kind=semantic`.
    Semantic,
    /// 90-day salience half-life. Created only by the consolidation
    /// worker; direct `ENCODE` of this kind is refused.
    Consolidated,
}

/// A salience score in `[0.0, 1.0]`. Higher = more important.
///
/// The decay worker reduces salience over time on the kind's half-life,
/// down to a floor. Retrieval reads salience as a filter threshold — the
/// minimum a memory hit must clear to stay in the candidate set — never as
/// a term in the ranking score.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(try_from = "SalienceRepr")]
pub struct Salience(f32);

#[derive(Deserialize)]
#[serde(rename = "Salience")]
struct SalienceRepr(f32);

impl From<SalienceRepr> for Salience {
    fn from(value: SalienceRepr) -> Self {
        Self::new(value.0)
    }
}

impl Salience {
    /// Construct a salience score, clamping to `[0.0, 1.0]` and treating NaN as zero.
    #[must_use]
    pub fn new(value: f32) -> Self {
        Self(if value.is_nan() {
            0.0
        } else {
            value.clamp(0.0, 1.0)
        })
    }

    #[must_use]
    pub const fn raw(self) -> f32 {
        self.0
    }
}

impl Default for Salience {
    fn default() -> Self {
        Self(0.5)
    }
}

/// A stored memory, as returned by recall and other read operations.
///
/// This is the "fully hydrated" view.
#[derive(Clone, Debug)]
pub struct Memory {
    pub id: MemoryId,
    pub space: SpaceId,
    pub session_id: SessionId,
    pub kind: MemoryKind,
    pub salience: Salience,
    pub text: Option<String>,
    /// Brain's timestamp for the accepted write.
    pub ingested_at: IngestedAt,
    pub last_accessed_at_unix_ms: u64,
    /// Provenance supplied alongside the utterance, including its creation time when known.
    pub source_context: Option<SourceContext>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn salience_clamps_out_of_range_values_to_unit_interval() {
        assert_eq!(Salience::new(2.0).raw(), 1.0);
        assert_eq!(Salience::new(-1.0).raw(), 0.0);
        assert_eq!(Salience::new(0.5).raw(), 0.5);
    }
}
