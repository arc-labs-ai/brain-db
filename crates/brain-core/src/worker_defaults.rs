//! The shipped defaults of configurable background-work knobs: the value a
//! deployment runs with when its config omits the key. Each is owned here
//! once; the workers re-export it under their own names, and the server
//! config reads it on every host, including hosts that do not build the
//! workers.

/// Default cosine floor for the resolver's embedding tier: a surface form
/// whose top embedding neighbour scores at or above it is accepted as an
/// alias of that entity, subject to the digit-run guard and the
/// disambiguator's verdict when one is wired. The live value is
/// `[extractors.resolver] embed_threshold`.
pub const EMBED_RESOLVE_THRESHOLD: f32 = 0.78;

/// Writes after which the text indexer group-commits a space.
pub const TEXT_INDEX_COMMIT_N: usize = 256;
/// Milliseconds after which the text indexer group-commits a space, whichever
/// of this and [`TEXT_INDEX_COMMIT_N`] comes first. A statement publication
/// whose caller waits for it to be searchable commits its space at once.
pub const TEXT_INDEX_COMMIT_MS: u64 = 1000;

/// Ambiguity-resolver tick, in seconds. A proposal's confidence shifts as the
/// entity index absorbs new aliases and paraphrases, which happens over hours.
pub const AMBIGUITY_RESOLVER_INTERVAL_SECS: u64 = 3600;
/// Confidence-sweep tick, in seconds.
pub const CONFIDENCE_SWEEP_INTERVAL_SECS: u64 = 3600;
/// LLM response-cache sweep tick, in seconds.
pub const LLM_CACHE_SWEEP_INTERVAL_SECS: u64 = 3600;

/// How long a retracted statement stays restorable before reclamation, in
/// seconds: 30 days, the retract handler's `will_zero_at` promise.
pub const STATEMENT_RECLAIM_GRACE_SECONDS: u64 = 30 * 24 * 60 * 60;
/// Statement-reclaim cadence, in seconds: once a day.
pub const STATEMENT_RECLAIM_PERIOD_SECONDS: u64 = 86_400;
/// Supersession-sweeper cadence, in seconds: once a day, like the other
/// physical-reclamation passes.
pub const SUPERSESSION_PERIOD_SECONDS: u64 = 86_400;

/// Cosine floor for auto-derived `SimilarTo` edges: the near-duplicate
/// boundary, so an edge means "these say the same thing". The live value is
/// `[workers.auto_edge] similarity_threshold`.
pub const AUTO_EDGE_SIMILARITY_THRESHOLD: f32 = 0.85;

/// Largest gap, in seconds, between two memories for the later to be linked
/// `FollowedBy` the earlier: one conversational sitting with its pauses.
pub const TEMPORAL_EDGE_WINDOW_SECONDS: u64 = 1800;
/// Lowest weight a temporal edge is written with.
pub const TEMPORAL_EDGE_WEIGHT_MIN: f32 = 0.1;
/// Cosine floor below which two memories in one window are not linked.
pub const TEMPORAL_EDGE_TOPICAL_THRESHOLD: f32 = 0.4;

/// Statement confidence below which the causal worker derives no edge.
pub const CAUSAL_MIN_CONFIDENCE: f32 = 0.6;
/// Effect-side memories linked per causal statement.
pub const CAUSAL_MAX_EFFECT_MEMORIES: usize = 3;
/// Cause-side memories linked per related statement.
pub const CAUSAL_MAX_CAUSE_MEMORIES: usize = 3;
/// Related statements walked back from a causal statement's object entity.
pub const CAUSAL_MAX_RELATED_STATEMENTS: usize = 5;
