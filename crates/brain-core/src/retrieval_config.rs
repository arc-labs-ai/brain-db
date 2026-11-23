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
}

impl Default for RetrievalTuning {
    fn default() -> Self {
        Self {
            ef_occupancy_scaling: false,
            lexical_language: "english".to_string(),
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
