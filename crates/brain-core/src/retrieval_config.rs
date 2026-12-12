//! Process-global retrieval tuning, sourced from deploy config.
//!
//! A handful of deploy-time retrieval toggles (occupancy-scaled `ef_search`
//! and the lexical stemming language) are read deep in the read path — inside
//! the semantic retriever and lexical analyzer — neither of which carries the
//! server's parsed config.
//!
//! These are process-global deploy knobs — they never vary per request or per
//! shard — so they live here as a read-only [`RetrievalTuning`] installed once
//! at server boot from the `[retrieval]` TOML section and read at the call
//! sites. Callers that never install it (unit tests, non-server tools) get
//! [`RetrievalTuning::default`]: every gate off, English stemming.

use std::sync::OnceLock;

/// Deploy-time retrieval tuning. Read-only after [`install`](RetrievalTuning::install).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetrievalTuning {
    /// Scale `ef_search` by index occupancy on the memory probe. Default `false`.
    pub ef_occupancy_scaling: bool,
    /// Stemming language for the lexical lane's word tokens, by Snowball
    /// language name, or `"none"` to index words in their lowercased surface
    /// form. Read by the tantivy analyzer, which applies it on both the index
    /// and the query side; any name that is not a supported language stems
    /// nothing. Unsegmented scripts are tokenised as character bigrams and are
    /// never stemmed, whatever this is set to. Default `"english"`.
    pub lexical_language: String,
    /// The memory lexical lane scoring parameters.
    pub bm25: Bm25Config,
}

impl Default for RetrievalTuning {
    fn default() -> Self {
        Self {
            ef_occupancy_scaling: false,
            lexical_language: "english".to_string(),
            bm25: Bm25Config::default(),
        }
    }
}

static RETRIEVAL_TUNING: OnceLock<RetrievalTuning> = OnceLock::new();

impl RetrievalTuning {
    /// Install the process-wide tuning from parsed deploy config. First call
    /// wins (the server calls it once at boot); later calls are ignored, so a
    /// stray second install can never mutate live tuning. Returns whether this
    /// call was the one that installed the value.
    pub fn install(self) -> bool {
        RETRIEVAL_TUNING.set(self).is_ok()
    }

    /// The active tuning, or defaults if none was installed (tests / non-server
    /// callers).
    #[must_use]
    pub fn active() -> &'static RetrievalTuning {
        RETRIEVAL_TUNING.get_or_init(RetrievalTuning::default)
    }
}

/// Validated BM25 tuning for memory recall.
#[derive(Clone, Copy, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(try_from = "Bm25Parameters")]
pub struct Bm25Config {
    k1: f64,
    b: f64,
}

// Both settings are finite, so equality is reflexive.
impl Eq for Bm25Config {}

impl Bm25Config {
    /// Construct tuning with finite nonnegative saturation and a length
    /// normalization weight between zero and one.
    pub fn new(k1: f64, b: f64) -> Result<Self, &'static str> {
        if !k1.is_finite() || k1 < 0.0 {
            return Err("BM25 k1 must be finite and nonnegative");
        }
        if !(0.0..=1.0).contains(&b) {
            return Err("BM25 b must be between zero and one");
        }
        Ok(Self { k1, b })
    }

    /// Term frequency saturation.
    pub const fn k1(self) -> f64 {
        self.k1
    }

    /// Document length normalization weight.
    pub const fn b(self) -> f64 {
        self.b
    }
}

impl Default for Bm25Config {
    fn default() -> Self {
        Self { k1: 1.2, b: 0.75 }
    }
}

#[derive(serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Bm25Parameters {
    k1: f64,
    b: f64,
}

impl Default for Bm25Parameters {
    fn default() -> Self {
        let Bm25Config { k1, b } = Bm25Config::default();
        Self { k1, b }
    }
}

impl TryFrom<Bm25Parameters> for Bm25Config {
    type Error = &'static str;

    fn try_from(params: Bm25Parameters) -> Result<Self, Self::Error> {
        Self::new(params.k1, params.b)
    }
}
