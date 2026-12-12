//! Entity resolver used by the extractor pipeline worker.
//!
//! The extractor framework emits `EntityMention { entity_type_qname,
//! text, ... }` records before any persistence happens. The resolver
//! turns each surface form into a stable `EntityId` by walking a
//! gauntlet of lookups.
//!
//! A Person surface first has any leading greeting or vocative stripped
//! ("Hey Mel" → "Mel"); the cleaned form is what flows through the whole
//! gauntlet, so a freshly minted entity also gets the clean canonical
//! name. The steps below run in order; each names the
//! [`ResolutionTier`] it reports.
//!
//! 1. **Exact** (`Exact`) — the normalized form in the
//!    `(entity_type_id, normalized_name)` canonical-name index.
//! 2. **Alias** (`Alias`) — the same normalized form in the alias
//!    index. It tries candidates in ascending `EntityId` order.
//! 3. **Cross-type exact** (`Exact`) — the same normalized name under a
//!    DIFFERENT entity type, taken only when EXACTLY ONE such entity
//!    exists. Two differently-typed entities sharing a normalized name
//!    are a genuine homograph and fall through.
//! 4. **Trigram fuzzy** (`Alias`) — trigram-overlap candidates from
//!    `entity_trigrams`, found by a search capped at
//!    [`TrigramBounds::DEFAULT`] (entities matching at least half the
//!    query's trigrams), scored by Jaccard. A best score at or above
//!    [`DEFAULT_FUZZY_THRESHOLD`] adds the surface form as an alias and
//!    returns that entity.
//! 5. **Token-containment coref** (`Alias`) — a surface whose normalized
//!    tokens are a strict subset of EXACTLY ONE candidate's canonical
//!    name ("Niraj" → "Niraj Georgian"). Skipped when the trigram search
//!    hit a cap, since a capped set cannot prove "exactly one".
//! 6. **Diminutive coref** (`Alias`, Person only) — a single-token
//!    surface of at least `MIN_DIMINUTIVE_LEN` chars that is a strict
//!    prefix of EXACTLY ONE candidate's first name ("Mel" → "Melanie").
//!    Skipped, like step 5, when the trigram search hit a cap.
//! 7. **Retroactive nickname absorption** (`Alias`, Person only) — the
//!    mirror of step 6, for when the nickname was stored first: a fuller
//!    name aliases onto the pre-existing single-token nickname it
//!    extends, found by an exact name-tag lookup of each prefix of the
//!    fuller name's first token, unless that nickname is already bound to
//!    a different fuller form.
//! 8. **Embedding HNSW** (`Embedding`) — only when the caller wires an
//!    entity HNSW and an embedder. The surface form is embedded and the
//!    HNSW asked for the top-K nearest entities, `type_id`-filtered. A
//!    top score at or above [`EmbeddingDeps::embed_threshold`] aliases
//!    the surface form onto that entity, which catches paraphrases
//!    trigrams miss ("Stripe Inc." vs "Stripe Payments").
//! 9. **Disambiguation** (`Disambiguated`) — a second opinion on the
//!    embedding tier's candidate, consulted in BOTH directions: on an
//!    at-or-above-threshold hit, because a high cosine alone does not
//!    prove identity ("Japan" vs "Tokyo", both Places), and on a
//!    candidate in the ambiguous band
//!    `[PARTIAL_MATCH_FLOOR, embed_threshold)`. `Confirmed` aliases and
//!    returns; `Rejected` mints a distinct entity and enqueues no merge
//!    proposal. `Uncertain` or `Skipped` keeps the cosine as the sole
//!    arbiter: above threshold it still aliases (reported as
//!    `Embedding`), in the ambiguous band it falls through to create.
//!    The backend is a [`brain_llm::LlmClient`], and the LLM is never
//!    called inside the write txn — see [`Disambiguation`].
//! 10. **Create** (`Created`) — mint a fresh UUIDv7 EntityId, intern the
//!     type if needed, embed the canonical name (when an HNSW is wired),
//!     write the entity row + the durable vector row, and STAGE the HNSW
//!     insert in a [`StagedEntityVectors`] the caller flushes after its
//!     write txn commits. Staged vectors stay visible to the embedding
//!     tier for the rest of the pass, so two paraphrases inside one
//!     memory still collapse onto one entity. A candidate left in the
//!     ambiguous band also enqueues a `Pending` merge proposal here.
//!
//! Merged candidates resolve to their live survivor. Tombstoned candidates
//! are skipped.
//!
//! Every tier that resolves to an existing entity records the pass's memory
//! as a citation of it, so an entity's mention count is the number of
//! distinct memories that named it, however each spelled it. A repeat in the
//! same memory updates that memory's citation and adds nothing.
//!
//! Steps 4 through 6 only ever consider the trigram candidate set, step 7
//! only the name-tag hits for its prefixes, and every string-matching step plus the embedding auto-alias refuses to
//! merge across differing digit runs: `eval-0916` and `eval-0917`,
//! `run 41` and `run 42` are distinct however close they look.
//!
//! [`ResolutionTier::Fuzzy`] is never produced — the trigram tier adds
//! an alias and reports `Alias`.
//!
//! Determinism comes from the lookup contract: given the same DB state
//! and the same surface form, the resolver always returns the same
//! EntityId. Creates use UUIDv7 (time + random), so two independent
//! resolves of the same brand-new surface form against the same DB
//! produce different ids only if both miss every earlier step — which
//! is the intended split-brain semantics for two simultaneous
//! extractions.
//!
//! The embedding threshold defaults to [`EMBED_RESOLVE_THRESHOLD`]
//! (0.78 cosine), carried on [`EmbeddingDeps::embed_threshold`]; the
//! shard ferries `[extractors.resolver] embed_threshold` there. Callers
//! with no HNSW or no embedder pass `None` for either, and steps 8 and 9
//! are skipped entirely.

use std::collections::HashSet;
use std::sync::Arc;

use brain_core::resolution::trigrams;
use brain_core::MergeId;
use brain_core::{EntityId, EntityTypeId, MemoryId, SessionId};
use brain_embed::Dispatcher;
use brain_index::entity_hnsw::EntityHnswIndex;
use brain_index::VECTOR_DIM;
use brain_metadata::entity::ops::{
    entity_get_inside_wtxn, entity_identity_get_inside_wtxn, entity_mention_record, entity_put,
    entity_resolve_canonical_all_types_wtxn, entity_vector_put, name_tag_of, normalize_name,
    EntityOpError, MentionWrite, MERGE_REDIRECT_MAX_HOPS,
};
use brain_metadata::entity::review::{enqueue_merge_proposal, MergeReviewError};
use brain_metadata::entity::trigram::{
    bounded_candidates_wtxn, TrigramBounds, TrigramCandidates, TrigramOpError,
};
use brain_metadata::entity::types::{entity_type_intern, entity_type_lookup, EntityTypeOpError};
use brain_metadata::tables::entity::{
    EntityMetadata, ENTITIES_TABLE, ENTITY_ALIAS_TAGS_TABLE, ENTITY_BY_NAME_TAG_TABLE,
};
use brain_metadata::tables::entity_mention::{EntityKeys, SubjectId};
use brain_metadata::tables::merge_review_queue::proposal_tier;
use brain_metadata::RowScope;
use futures_lite::future::block_on;
use parking_lot::RwLock;
use redb::{ReadableTable, WriteTransaction};

/// Read-side projection of one candidate entity, snapshotted from
/// storage and handed to the disambiguator so it can build a useful
/// prompt. The disambiguator matches on `entity_id`.
#[derive(Debug, Clone)]
pub struct LlmCandidateView {
    pub entity_id: EntityId,
    pub canonical_name: String,
    pub aliases: Vec<String>,
    pub entity_type_name: String,
}

/// Jaccard floor for the trigram fuzzy tier. A best candidate scoring
/// below this is a near-miss and is skipped; at or above it, the surface
/// form is added as an alias of that entity.
///
/// Trigram Jaccard is a stricter signal than HNSW cosine on short names:
/// 3-byte windows on a 5-character name yield only 3 trigrams, and one
/// transposition halves the score.
pub const DEFAULT_FUZZY_THRESHOLD: f32 = 0.75;

/// Default cosine floor for the embedding tier. A surface form whose top
/// embedding-HNSW neighbour scores at or above this is accepted as an
/// alias of that entity, subject to the digit-run guard and to the
/// disambiguator's verdict when one is wired.
///
/// This is only the default: the live value is
/// [`EmbeddingDeps::embed_threshold`], which the shard fills from
/// `[extractors.resolver] embed_threshold`.
pub const EMBED_RESOLVE_THRESHOLD: f32 = 0.78;

/// Floor of the ambiguous partial-match band. A surface form whose top
/// embedding-HNSW neighbour scores in
/// `[PARTIAL_MATCH_FLOOR, embed_threshold)` is "close but not
/// confident": it is never auto-aliased. A wired disambiguator decides
/// it; without one, or on an uncertain verdict, the resolver mints a
/// fresh entity and enqueues a `Pending` `MergeReviewProposal` so the
/// ambiguity-resolver worker can re-check the pair as the entity HNSW
/// grows.
///
/// A top score below this floor is not a candidate at all — no alias,
/// no proposal. With the default threshold the band is `[0.7, 0.78)`.
pub const PARTIAL_MATCH_FLOOR: f32 = 0.7;

/// Top-K asked of the entity HNSW during an embedding probe. Each hit
/// costs an `entity_get` for the type-filter pass.
const EMBED_RESOLVE_TOP_K: usize = 8;

/// Minimum length (in characters) of a single-token Person surface for
/// the diminutive / prefix coref tier to treat it as a nickname. Below
/// this ("Al", "Jo", "Ed") the shared prefix is too weak a signal — many
/// distinct names share a 2-character stem — so the resolver declines and
/// mints rather than risk merging distinct people.
const MIN_DIMINUTIVE_LEN: usize = 3;

/// Small closed set of leading greeting / vocative interjections stripped
/// from a Person surface before resolution. These are domain-general
/// English discourse markers that essentially never begin a real person
/// name — NOT a per-name list. Kept deliberately tight: words that could
/// plausibly begin a name ("well", "so", "man") are excluded.
const GREETING_TOKENS: &[&str] = &[
    "hey", "hi", "hiya", "heya", "hello", "hullo", "yo", "thanks", "thx", "thankyou", "yeah",
    "yea", "yep", "yup", "yes", "wow", "oh", "ohh", "ooh", "hmm", "hm", "uh", "um", "er", "ah",
    "please", "dear",
];

/// Timeout for the LLM disambiguation confirm call. The call is
/// `.await`-ed off the shard reactor — in the worker's plan step, before
/// any write txn opens — so it bounds one memory's own extraction
/// latency and never freezes the shard. A hung provider degrades to the
/// merge/create fallback. See `ask_if_same_entity`.
const DISAMBIGUATOR_LLM_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// Outcome of one resolve attempt. The worker uses the tier to bump
/// per-tier counters on the pipeline audit row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolutionTier {
    /// A canonical-name hit, under the hinted type or — when exactly one
    /// match exists — under another.
    Exact,
    /// An alias-index hit, or any tier that resolved by ADDING an alias:
    /// trigram fuzzy, token containment, and both nickname tiers all
    /// report this.
    Alias,
    /// Never produced. The trigram fuzzy tier aliases the surface form
    /// and reports [`Self::Alias`]; nothing constructs this variant.
    Fuzzy,
    /// The embedding probe cleared the auto-alias threshold and no
    /// disambiguator contradicted it.
    Embedding,
    /// A second-opinion check confirmed the embedding tier's candidate as
    /// the same entity, so the surface form was aliased onto the existing
    /// entity instead of minting a new one. Reported for a confirmation
    /// of an above-threshold hit as well as of an ambiguous-band one.
    Disambiguated,
    /// Every lookup missed; a fresh entity was minted.
    Created,
}

/// Successful resolution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Resolution {
    pub entity_id: EntityId,
    pub tier: ResolutionTier,
    /// The resolver's confidence in this match, in `[0.0, 1.0]`. The
    /// deterministic identity tiers — exact, alias, the coref tiers, and
    /// created — carry `1.0`; the score-based tiers surface their real
    /// match score: trigram Jaccard for the fuzzy tier, cosine for the
    /// embedding tier, and the disambiguator's own confidence for a
    /// confirmed match. Consumed by the per-mention resolution audit so a
    /// logged derivation records how strong the match was, not just which
    /// tier fired.
    pub confidence: f32,
}

/// Errors the resolver can surface to the worker. Most are storage-level;
/// `EmptyNormalizedName` is the only logical one — extractors that emit
/// pure whitespace are dropped at the worker layer, not stored.
#[derive(thiserror::Error, Debug)]
pub enum ResolverError {
    #[error("surface form normalises to empty string")]
    EmptyNormalizedName,

    #[error("entity op: {0}")]
    EntityOp(#[from] EntityOpError),

    #[error("entity_type op: {0}")]
    EntityTypeOp(#[from] EntityTypeOpError),

    #[error("trigram op: {0}")]
    TrigramOp(#[from] TrigramOpError),

    #[error("merge-review queue: {0}")]
    MergeReview(#[from] MergeReviewError),

    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),

    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),
}

/// The subject whose memory the resolver is reading, and the keys that
/// open what that subject wrote.
///
/// An entity row carries no name. Every spelling lives on a per-subject
/// mention sealed under that subject's data key, so a resolver pass can
/// neither read a candidate's name nor attach a surface form to one
/// without both halves of this. The subject is the one whose memory
/// supplied the surface form: a spelling the resolver files is that
/// subject's statement about the entity, and erasing that subject takes
/// it with them.
pub struct MentionContext<'a> {
    /// Name-tag MAC key for the space, plus the subject data keys that
    /// open and seal a mention.
    pub keys: &'a dyn EntityKeys,
    /// The subject whose memory supplied every surface form in this pass.
    ///
    /// `None` when the pass runs over a memory in the namespace's
    /// reserved knowledge space: that memory names no contributing end
    /// user, so neither does any mention it produces, and each seals
    /// under the space-level payload key instead.
    pub subject: Option<SubjectId>,
    /// The session the memory was written in.
    pub session: SessionId,
    /// The memory that cited the entity. A `FORGET` of it archives every
    /// mention this pass records.
    pub memory_id: MemoryId,
}

impl std::fmt::Debug for MentionContext<'_> {
    /// Prints shape only: a `Debug` that rendered `keys` would put key
    /// material in any log line that formats the context.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MentionContext")
            .field("subject", &self.subject)
            .field("session", &self.session)
            .field("memory_id", &self.memory_id)
            .finish_non_exhaustive()
    }
}

impl MentionContext<'_> {
    /// The mention this subject's use of `spelling` amounts to.
    #[must_use]
    pub fn mention(&self, spelling: &str, recorded_at_unix_nanos: u64) -> MentionWrite {
        MentionWrite {
            subject: self.subject,
            session: self.session,
            memory_id: self.memory_id,
            recorded_at_unix_nanos,
            payload: brain_metadata::tables::entity_mention::MentionPayload::named(spelling),
        }
    }
}

/// Map `"brain:Person"` style qnames to a bare type name. Returns the
/// whole input if the colon is absent.
fn qname_to_type_name(qname: &str) -> &str {
    qname.split_once(':').map(|(_, n)| n).unwrap_or(qname)
}

/// The type a coined entity falls back to when the extractor proposed a
/// name the schema could never declare.
///
/// `Concept` is the system schema's generic: "a thing worth knowing about,
/// with nothing more specific established". Deliberately a real built-in
/// rather than a sentinel, so the entity stays queryable and the row stays
/// indistinguishable from any other Concept.
const UNTYPED_FALLBACK: &str = "Concept";

/// Whether a coined type name is one the schema DSL could have declared:
/// `ASCII_ALPHA ~ (ASCII_ALPHANUMERIC | "_")*`, matching `identifier` in
/// `grammar.pest`.
///
/// # Why auto-discovery is held to the DECLARED grammar
///
/// A type coined from one sentence is still a row in the tenant's registry
/// from then on, and the only way it ever stops being noise is to be
/// promoted into a real `define entity_type` in a schema document. A name
/// that cannot be written in the DSL can never be promoted, so it is
/// permanent sediment — and it is not hypothetical. This shipped:
///
/// ```text
/// entity "Amara Okafor"  entity_type_id=9  type_qname="acme:"
/// ```
///
/// `qname_to_type_name` returns `""` for both an empty qname (no `:`, so
/// the whole empty string falls through) and one ending in `:`. Nothing
/// checked it, `entity_type_intern` happily allocated an id for the empty
/// name, and a Person who should have resolved to the built-in
/// `brain:Person` was diverted into a nameless type that no schema upload
/// can ever name, drop, or override.
fn is_declarable_type_name(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// True when the entity-type qname denotes a Person. Person is the only
/// type the greeting-strip and diminutive-coref guards touch: both are
/// person-name phenomena, and widening them risks mangling legitimate
/// org / product names ("Hello Fresh" the company, "Goog" → "Google").
fn surface_type_is_person(entity_type_qname: &str) -> bool {
    qname_to_type_name(entity_type_qname).eq_ignore_ascii_case("person")
}

/// Strip leading greeting / vocative tokens from `surface`, returning the
/// remainder when at least one was removed and something non-empty is
/// left. Returns `None` when the surface carries no leading greeting — so a
/// bare "Hey" (no following name) or a plain "Mel" is never altered, and
/// the caller keeps the original surface.
///
/// Extractors routinely tag conversational vocatives ("Hey Mel", "Thanks
/// Mel", "Yeah Mel") as standalone Person surfaces; each would otherwise
/// mint a distinct entity and fragment Mel's facts. Case-insensitive;
/// trailing punctuation on the greeting token ("Hey,") is tolerated; the
/// surviving name tokens keep their original casing.
///
/// ```
/// use brain_extractors::resolver::strip_leading_vocative;
/// assert_eq!(strip_leading_vocative("Hey Mel").as_deref(), Some("Mel"));
/// assert_eq!(strip_leading_vocative("Thanks Mel").as_deref(), Some("Mel"));
/// assert_eq!(strip_leading_vocative("Mel"), None);
/// ```
#[must_use]
pub fn strip_leading_vocative(surface: &str) -> Option<String> {
    let mut tokens: Vec<&str> = surface.split_whitespace().collect();
    let mut stripped = false;
    // Never reduce below one token: a greeting with no trailing name is not
    // a name at all, so leave it for the ordinary (empty-name) rejection.
    while tokens.len() >= 2 {
        let head_clean: String = tokens[0]
            .trim_matches(|c: char| !c.is_alphanumeric())
            .to_lowercase();
        // Two-word "thank you <name>".
        if head_clean == "thank"
            && tokens.len() >= 3
            && tokens[1]
                .trim_matches(|c: char| !c.is_alphanumeric())
                .eq_ignore_ascii_case("you")
        {
            tokens.drain(0..2);
            stripped = true;
            continue;
        }
        if GREETING_TOKENS.contains(&head_clean.as_str()) {
            tokens.remove(0);
            stripped = true;
            continue;
        }
        break;
    }
    if stripped && !tokens.is_empty() {
        Some(tokens.join(" "))
    } else {
        None
    }
}

/// True when `surface` is, in its entirety, a date or relative-time phrase
/// — "Last Friday", "Last Fri", "yesterday", "next week", "3 days ago",
/// "in 2 weeks", "January 2026", "January 5, 2026", "2026", an ISO date, a
/// numeral-and-marker date ("2024年5月3日", "2024년 5월") — and therefore
/// names no entity. The extractor tiers call this to drop
/// temporal spans the LLM / classifier occasionally tag as Person / entity
/// surfaces; such a span belongs in the graph as an Event statement, never
/// as a node of its own.
///
/// Conservative on the axis that matters: it never rejects a BARE weekday
/// or month name ("Friday", "Sun", "May"), any of which can legitimately be
/// a person name. It rejects only forms that are unambiguously temporal — a
/// deictic, a relative lead ("last / this / next / …") before a weekday or
/// period, an explicit offset ("N units ago", "in N units"), or a calendar
/// date — one that pins a year, or one whose numerals carry their own date
/// markers.
///
/// ```
/// use brain_extractors::resolver::is_temporal_expression_surface;
/// assert!(is_temporal_expression_surface("Last Friday"));
/// assert!(is_temporal_expression_surface("yesterday"));
/// assert!(is_temporal_expression_surface("January 2026"));
/// assert!(is_temporal_expression_surface("2024年5月3日"));
/// assert!(is_temporal_expression_surface("2024년 5월"));
/// assert!(!is_temporal_expression_surface("Melanie"));
/// assert!(!is_temporal_expression_surface("Friday")); // could be a name
/// assert!(!is_temporal_expression_surface("January")); // could be a name
/// ```
#[must_use]
pub fn is_temporal_expression_surface(surface: &str) -> bool {
    let lowered = surface.trim().to_lowercase();
    if lowered.is_empty() {
        return false;
    }
    const DEICTIC: &[&str] = &["yesterday", "today", "tomorrow", "tonight", "tonite"];
    const WEEKDAY: &[&str] = &[
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "mon",
        "tue",
        "tues",
        "wed",
        "weds",
        "thu",
        "thur",
        "thurs",
        "fri",
        "sat",
        "sun",
    ];
    const PERIOD: &[&str] = &["week", "weekend", "month", "year", "quarter"];
    const RELATIVE_LEAD: &[&str] = &[
        "last", "this", "next", "past", "coming", "previous", "upcoming",
    ];
    // Full calendar dates — "January 2026", "January 5, 2026", "8 May 2023",
    // "2020-01-15", a bare "2026", and the numeral-and-marker forms
    // ("2024年5月3日", "2024년 5월", "5月3日"). Delegated to the pattern tier's
    // date recognizers, the one authority on what parses as a date here,
    // rather than re-deriving the forms token-wise (the comma in
    // "January 5, 2026" alone defeats whitespace splitting, and a marked date
    // carries no spaces at all). Whole-surface anchored there, so a year
    // embedded in a name ("Room 2026") still passes.
    if crate::pattern::temporal::is_full_date_surface(&lowered) {
        return true;
    }
    // Match ergonomics on `&[&str]` bind `one`/`unit`/… as `&&str`. `contains`
    // takes `&&str` directly; the `is_*` helpers take `&str` and get it via the
    // `&&str` -> `&str` deref coercion at the argument position.
    let tokens: Vec<&str> = lowered.split_whitespace().collect();
    match tokens.as_slice() {
        [one] => DEICTIC.contains(one) || is_iso_date_token(one),
        [lead, rest] => {
            RELATIVE_LEAD.contains(lead) && (WEEKDAY.contains(rest) || PERIOD.contains(rest))
        }
        [count, unit, "ago"] => count.chars().all(|c| c.is_ascii_digit()) && is_time_unit(unit),
        ["in", count, unit] => count.chars().all(|c| c.is_ascii_digit()) && is_time_unit(unit),
        _ => false,
    }
}

/// A single date/time counting unit, plural tolerated ("day", "weeks").
fn is_time_unit(tok: &str) -> bool {
    matches!(
        tok.strip_suffix('s').unwrap_or(tok),
        "day" | "week" | "weekend" | "month" | "year" | "hour" | "minute" | "quarter" | "decade"
    )
}

/// Whole-token ISO date test (`YYYY-MM-DD`), digits-and-hyphens only.
fn is_iso_date_token(tok: &str) -> bool {
    let b = tok.as_bytes();
    b.len() == 10
        && b[4] == b'-'
        && b[7] == b'-'
        && b[..4].iter().all(u8::is_ascii_digit)
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[8..10].iter().all(u8::is_ascii_digit)
}

/// Look up (or auto-intern) the [`EntityTypeId`] for `qname`. New
/// types get an empty schema blob — they're flagged as `ImplicitFromWrite`
/// from the registry's standpoint (the bootstrap seeds Person at id=1
/// so the common case never enters intern).
fn resolve_entity_type(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space: [u8; 16],
    qname: &str,
    now_unix_nanos: u64,
) -> Result<EntityTypeId, ResolverError> {
    let proposed = qname_to_type_name(qname);
    // Auto-discovery is held to the same grammar as a declaration: a coined
    // type the DSL could not express is one no operator can ever promote,
    // drop or override, so it is dropped in favour of the generic built-in
    // rather than interned. The ENTITY survives either way — losing a
    // mention over its extractor's bad type label would be the worse trade,
    // and a rejection here cannot be an error: the caller propagates with
    // `?`, so one malformed mention would take every entity on the memory
    // with it.
    let name = if is_declarable_type_name(proposed) {
        proposed
    } else {
        tracing::warn!(
            target: "brain_extractors::resolver",
            qname,
            fallback = UNTYPED_FALLBACK,
            "extractor proposed an entity type the schema could not declare; \
             using the generic built-in instead of coining it",
        );
        UNTYPED_FALLBACK
    };
    // Resolve within the caller's tenant first, falling back to the shared
    // built-ins. A type minted here belongs to the caller's namespace, not
    // to everyone: two tenants whose corpora both coin `Builder` get two
    // rows, and neither can make the other's schema upload fail.
    //
    // READ THROUGH THE OVERLAY, WRITE TO THE BASE. The lookup passes the
    // writing space, so a space that deliberately declared `Builder` gets
    // ITS row — an overlay would be pointless if the write path ignored
    // it. The intern below deliberately does NOT: a type coined here was
    // never declared by anyone, it is a side effect of one sentence, and
    // spaces are not always applications. A tenant that gives every
    // end-user their own space (which is how a consumer product isolates
    // users, since the wire has no user dimension) would otherwise mint a
    // private copy of every incidental type per user, and the registry
    // would grow with the user table instead of with the domain.
    //
    // So auto-discovery lands at SPACE_BASE, exactly where it landed
    // before spaces entered this key, and only a deliberate SCHEMA_UPLOAD
    // can create an overlay row.
    if let Some(def) = entity_type_lookup(
        wtxn,
        brain_metadata::TypeScope::space(namespace_id, space),
        name,
    )? {
        return Ok(def.id());
    }
    Ok(entity_type_intern(
        wtxn,
        brain_metadata::TypeScope::base(namespace_id),
        name,
        Vec::new(),
        now_unix_nanos,
    )?)
}

/// Resolve a candidate to its live identity within the current write transaction.
fn live_candidate(
    wtxn: &WriteTransaction,
    candidate: EntityId,
) -> Result<Option<EntityId>, ResolverError> {
    let mut id = candidate;
    for _ in 0..=MERGE_REDIRECT_MAX_HOPS {
        let Some(row) = entity_identity_get_inside_wtxn(wtxn, id)? else {
            return Ok(None);
        };
        if row.is_tombstoned() {
            return Ok(None);
        }
        match row.merged_into() {
            Some(survivor) => id = survivor,
            None => return Ok(Some(id)),
        }
    }
    Err(EntityOpError::MergeRedirectCycle(candidate).into())
}

/// Fetch the trigram set for every spelling `entity_id`'s surviving
/// mentions carry. Returns an empty set when the entity has no row, and
/// when it has no readable mention: an unnamed entity has no spelling to
/// score, so it is not fuzzy-matchable.
fn trigram_set_for_entity(
    wtxn: &WriteTransaction,
    ctx: &MentionContext<'_>,
    entity_id: EntityId,
) -> Result<HashSet<[u8; 3]>, ResolverError> {
    let Some(e) = entity_get_inside_wtxn(wtxn, ctx.keys, entity_id)? else {
        return Ok(HashSet::new());
    };
    let Some(name) = e.canonical_name.as_deref() else {
        return Ok(HashSet::new());
    };
    let mut out = trigrams::extract_trigrams(&normalize_name(name));
    for alias in &e.aliases {
        out.extend(trigrams::extract_trigrams(&normalize_name(alias)));
    }
    Ok(out)
}

/// Wtxn-friendly mirror of `entity_lookup_by_name_tag`. The public op
/// takes a `ReadTransaction`; we resolve inside the caller's write txn so
/// the resolve + downstream writes commit atomically.
///
/// The lookup is over the name **tag** — a keyed digest of `(type,
/// normalised name)` under the space key — because an entity row holds no
/// name. The tag is what makes a canonical name unique within
/// `(space, entity type)` across every subject in the space.
fn lookup_name_tag_wtxn(
    wtxn: &WriteTransaction,
    ctx: &MentionContext<'_>,
    scope: RowScope,
    type_id: EntityTypeId,
    candidate: &str,
) -> Result<Option<EntityId>, ResolverError> {
    let tag = name_tag_of(ctx.keys, type_id, candidate)?;
    let t = wtxn.open_table(ENTITY_BY_NAME_TAG_TABLE)?;
    let bytes: Option<[u8; 16]> = t
        .get(&(scope.namespace_id, scope.space_id_bytes, type_id.raw(), tag))?
        .map(|g| g.value());
    Ok(bytes.map(EntityId::from))
}

/// Wtxn-friendly mirror of `entity_lookup_by_alias`, over the alias
/// **tag** index: a spelling that normalises away from an entity's
/// identity tag is filed under its own keyed digest, so an alias is
/// matched the same exact way a canonical name is.
fn lookup_alias_tag_wtxn(
    wtxn: &WriteTransaction,
    ctx: &MentionContext<'_>,
    scope: RowScope,
    type_id: EntityTypeId,
    candidate: &str,
) -> Result<Vec<EntityId>, ResolverError> {
    let tag = name_tag_of(ctx.keys, type_id, candidate)?;
    let t = wtxn.open_table(ENTITY_ALIAS_TAGS_TABLE)?;
    let lo = (
        scope.namespace_id,
        scope.space_id_bytes,
        type_id.raw(),
        tag,
        [0u8; 16],
    );
    let hi = (
        scope.namespace_id,
        scope.space_id_bytes,
        type_id.raw(),
        tag,
        [0xFFu8; 16],
    );
    let mut out = Vec::new();
    for entry in t.range(lo..=hi)? {
        let (k, _) = entry?;
        let (k_ns, k_space, k_type, k_tag, k_id) = k.value();
        if k_ns == scope.namespace_id
            && k_space == scope.space_id_bytes
            && k_type == type_id.raw()
            && k_tag == tag
        {
            out.push(EntityId::from(k_id));
        }
    }
    Ok(out)
}

/// Tier-4 candidates for `normalized` under `(scope, type_id)`, inside the
/// caller's write transaction and within [`TrigramBounds::DEFAULT`]: the
/// read count is capped whatever the size of the space.
fn trigram_candidates_wtxn(
    wtxn: &WriteTransaction,
    scope: RowScope,
    type_id: EntityTypeId,
    normalized: &str,
) -> Result<TrigramCandidates, ResolverError> {
    Ok(bounded_candidates_wtxn(
        wtxn,
        scope,
        type_id,
        normalized,
        TrigramBounds::DEFAULT,
    )?)
}

/// Live single-token nicknames under `(scope, type_id)` that strictly
/// prefix `first_token`: one exact name-tag lookup per prefix of at least
/// [`MIN_DIMINUTIVE_LEN`] characters, so the reads grow with the name, not
/// with the space. Each entry is the candidate and its live identity.
fn nickname_candidates_wtxn(
    wtxn: &WriteTransaction,
    ctx: &MentionContext<'_>,
    scope: RowScope,
    type_id: EntityTypeId,
    first_token: &str,
) -> Result<Vec<(EntityId, EntityId)>, ResolverError> {
    let mut out = Vec::new();
    for (chars, (end, _)) in first_token.char_indices().enumerate() {
        if chars < MIN_DIMINUTIVE_LEN {
            continue;
        }
        let prefix = &first_token[..end];
        let Some(candidate) = lookup_name_tag_wtxn(wtxn, ctx, scope, type_id, prefix)? else {
            continue;
        };
        if let Some(id) = live_candidate(wtxn, candidate)? {
            out.push((candidate, id));
        }
    }
    Ok(out)
}

/// Embedding-tier handles bundled together. Callers wire both or
/// neither: an HNSW without an embedder can't be queried, and an
/// embedder without an HNSW has nowhere to send the vector. `None` makes
/// the resolver skip the embedding and disambiguation steps cleanly; the
/// string-matching tiers and create still run.
#[derive(Clone)]
pub struct EmbeddingDeps {
    pub hnsw: Arc<RwLock<EntityHnswIndex>>,
    pub embedder: Arc<dyn Dispatcher>,
    /// Cosine floor for embedding-tier auto-aliasing. Surface forms whose
    /// top neighbour scores at or above this are aliased onto that
    /// entity; scores in `[PARTIAL_MATCH_FLOOR, embed_threshold)` go to
    /// the disambiguator, and otherwise to the merge-review queue.
    /// Defaults to [`EMBED_RESOLVE_THRESHOLD`] — the shard ferries
    /// `[extractors.resolver] embed_threshold` here.
    pub embed_threshold: f32,
}

impl std::fmt::Debug for EmbeddingDeps {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EmbeddingDeps").finish_non_exhaustive()
    }
}

/// Entity-HNSW insertions produced by one resolver pass, held back until
/// that pass's write transaction commits.
///
/// The entity HNSW is in-RAM and NOT transactional, and `hnsw_rs` has no
/// point removal — an insert made while a write txn is open can never be
/// taken back if that txn rolls back, leaving a vector that points at an
/// entity id redb never kept. Rollback is a live path, not a theoretical
/// one: the extractor's two-phase disambiguation discards its plan pass
/// whenever an ambiguous candidate needs an LLM verdict, and any error
/// out of an apply body drops the txn too. So create stages here and the
/// caller flushes with [`flush_into_hnsw`](Self::flush_into_hnsw) after
/// `commit()` returns; a rolled-back pass just drops the staging area.
///
/// Staging is per-pass and must never be shared between passes — that is
/// exactly what makes "drop it" a correct rollback.
///
/// Within a pass the staged vectors stay visible to the embedding tier
/// (see `tier_embedding`), so two paraphrases inside one memory still
/// collapse onto a single entity.
///
/// ```no_run
/// # use brain_extractors::resolver::{
/// #     resolve_or_create_with_deps, Disambiguation, EmbeddingDeps, MentionContext,
/// #     StagedEntityVectors,
/// # };
/// # use brain_metadata::RowScope;
/// # fn demo(
/// #     wtxn: redb::WriteTransaction,
/// #     mention: &MentionContext<'_>,
/// #     scope: RowScope,
/// #     deps: &EmbeddingDeps,
/// #     now: u64,
/// # ) {
/// let mut staged = StagedEntityVectors::new();
/// let res = resolve_or_create_with_deps(
///     &wtxn,
///     mention,
///     scope,
///     "Stripe Payments",
///     "brain:Organization",
///     0.9,
///     now,
///     Some(deps),
///     &mut staged,
///     &mut Disambiguation::Off,
/// );
/// if wtxn.commit().is_ok() {
///     // Durable now — safe to publish the vectors to the in-RAM index.
///     staged.flush_into_hnsw(deps);
/// }
/// # let _ = res;
/// # }
/// ```
#[derive(Debug, Default)]
pub struct StagedEntityVectors(Vec<(EntityId, [f32; VECTOR_DIM])>);

impl StagedEntityVectors {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Publish every staged vector into the entity HNSW. Call ONLY once
    /// the transaction that wrote the corresponding entity rows has
    /// committed. Returns the number of points actually inserted.
    ///
    /// Consumes `self` so a staging area cannot be flushed twice, and
    /// skips ids the index already carries, so an entity can never end up
    /// with two points (the `(id, vector)` pair is also idempotent — the
    /// same entity staged twice inserts once).
    pub fn flush_into_hnsw(self, deps: &EmbeddingDeps) -> usize {
        if self.0.is_empty() {
            return 0;
        }
        let mut hnsw = deps.hnsw.write();
        let mut inserted = 0usize;
        for (entity_id, vector) in self.0 {
            if hnsw.contains(entity_id) {
                continue;
            }
            match hnsw.insert(entity_id, &vector) {
                Ok(()) => inserted += 1,
                Err(e) => tracing::warn!(
                    target: "brain_extractors::resolver",
                    ?entity_id,
                    error = %e,
                    "entity-HNSW insert failed; entity is durable but unreachable via tier-3b until a rebuild",
                ),
            }
        }
        inserted
    }

    fn stage(&mut self, entity_id: EntityId, vector: [f32; VECTOR_DIM]) {
        self.0.push((entity_id, vector));
    }

    /// Cosine-score every staged vector against `query` and return the
    /// best `k`, descending. Brute force is right here: a staging area
    /// holds the handful of entities one memory minted, and an exact scan
    /// avoids the approximate index entirely for them.
    fn probe(&self, query: &[f32; VECTOR_DIM], k: usize) -> Vec<(EntityId, f32)> {
        let mut scored: Vec<(EntityId, f32)> = self
            .0
            .iter()
            .map(|(id, v)| (*id, cosine(query, v)))
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(k);
        scored
    }
}

/// Cosine similarity of two equal-length vectors. The embedder returns
/// L2-normalised output so this is usually just the dot product, but the
/// normalisation is cheap and keeps the score honest for any dispatcher.
fn cosine(a: &[f32; VECTOR_DIM], b: &[f32; VECTOR_DIM]) -> f32 {
    let mut dot = 0.0_f32;
    let mut na = 0.0_f32;
    let mut nb = 0.0_f32;
    for i in 0..VECTOR_DIM {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

/// Per-shard handle to a disambiguator capable of distinguishing
/// near-duplicate entities at resolution time.
///
/// The resolver asks it whether a surface form is the same entity as the
/// embedding tier's candidate, a different one, or genuinely unclear. It
/// is consulted on an at-or-above-threshold hit as well as on a candidate
/// in the ambiguous band `[PARTIAL_MATCH_FLOOR, embed_threshold)`, and
/// the verdict decides whether to alias onto the candidate, mint a fresh
/// entity, or fall back to the merge-proposal flow.
///
/// The backend is LLM-driven: the disambiguator owns a credential
/// resolver and issues one yes/no/uncertain prompt per candidate, billed
/// to the namespace whose memory raised the ambiguity. The prompt is a
/// single-candidate question answered in a one-line grammar
/// (`YES <conf>` / `NO` / `UNCERTAIN`) — see [`Self::confirm`].
pub struct EntityDisambiguator {
    resolver: Arc<dyn brain_llm::LlmCredentialResolver>,
    /// Confidence floor for accepting a [`MatchVerdict::Confirmed`].
    /// Below this, the resolver treats the verdict as
    /// [`MatchVerdict::Uncertain`] and falls through to Create.
    pub min_confidence: f32,
}

/// Floor for accepting a confirmed match. The only value production uses:
/// the shard constructs the disambiguator with [`EntityDisambiguator::new`]
/// and no config knob overrides it.
pub const DEFAULT_DISAMBIGUATOR_MIN_CONFIDENCE: f32 = 0.85;

impl EntityDisambiguator {
    /// Construct from a credential resolver.
    ///
    /// The disambiguator carries no model of its own: the call bills to the
    /// namespace whose entities are being disambiguated, so the model is the
    /// one that namespace registered a key for.
    ///
    /// The default [`min_confidence`](Self::min_confidence) is
    /// [`DEFAULT_DISAMBIGUATOR_MIN_CONFIDENCE`]; use
    /// [`with_min_confidence`](Self::with_min_confidence) to tighten or
    /// loosen.
    #[must_use]
    pub fn new(resolver: Arc<dyn brain_llm::LlmCredentialResolver>) -> Self {
        Self {
            resolver,
            min_confidence: DEFAULT_DISAMBIGUATOR_MIN_CONFIDENCE,
        }
    }

    /// Override the confidence floor. Returns `self` for builder-style
    /// configuration at construction time.
    ///
    /// No production call site: every shard-built disambiguator keeps
    /// [`DEFAULT_DISAMBIGUATOR_MIN_CONFIDENCE`].
    #[must_use]
    pub fn with_min_confidence(mut self, min_confidence: f32) -> Self {
        self.min_confidence = min_confidence;
        self
    }

    /// Ask the LLM whether `surface_form` refers to the same real-world
    /// entity as `view`. This is `.await`-ed OFF the shard reactor by the
    /// extractor worker — in the disambiguation *plan* step, before any
    /// write transaction is open — so it never parks the shard core.
    /// The [`MatchVerdict`] on the returned
    /// [`DisambiguationOutcome`] is stashed in a [`PrecomputedVerdicts`] map
    /// the apply step consults synchronously; its `cost_micro_usd` goes to the
    /// worker's spend accounting. Any soft failure (transport error,
    /// unparseable reply) degrades to [`MatchVerdict::Skipped`], which the
    /// resolver treats as "fall through to the no-disambiguator path" — and
    /// still carries whatever the provider charged for the attempt.
    pub async fn confirm(
        &self,
        namespace: &str,
        view: &LlmCandidateView,
        surface_form: &str,
    ) -> DisambiguationOutcome {
        let candidate = view.entity_id;
        let (verdict, cost_micro_usd) =
            match ask_if_same_entity(self, namespace, view, surface_form).await {
                Ok((SameEntityReply::Yes(confidence), cost)) => {
                    let verdict = if confidence >= self.min_confidence {
                        MatchVerdict::Confirmed {
                            entity: candidate,
                            confidence,
                        }
                    } else {
                        MatchVerdict::Uncertain
                    };
                    (verdict, cost)
                }
                Ok((SameEntityReply::No, cost)) => (MatchVerdict::Rejected, cost),
                Ok((SameEntityReply::Uncertain, cost)) => (MatchVerdict::Uncertain, cost),
                Err((reason, cost)) => (MatchVerdict::Skipped { reason }, cost),
            };
        DisambiguationOutcome {
            verdict,
            cost_micro_usd,
        }
    }
}

impl std::fmt::Debug for EntityDisambiguator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EntityDisambiguator")
            .field("min_confidence", &self.min_confidence)
            .finish_non_exhaustive()
    }
}

/// What the disambiguator concluded about a single ambiguous-band
/// candidate. The resolver's question is a binary one — "is this
/// candidate the same entity as the surface form?" — and the four
/// variants spell out how the resolver should act on the answer.
#[derive(Debug, Clone, PartialEq)]
pub enum MatchVerdict {
    /// The surface form refers to the same entity as the candidate.
    /// The resolver aliases the surface form onto `entity` and skips
    /// the merge-proposal enqueue (no ambiguity left to review).
    Confirmed { entity: EntityId, confidence: f32 },
    /// The candidate is a different entity. The resolver mints a fresh
    /// entity and skips the merge-proposal enqueue — the two are
    /// confirmed distinct, no review needed.
    Rejected,
    /// The disambiguator declined to commit either way. The cosine stays
    /// the sole arbiter: an at-or-above-threshold candidate is still
    /// aliased (reported as [`ResolutionTier::Embedding`]), while an
    /// ambiguous-band one mints a fresh entity and enqueues a Pending
    /// merge proposal for the ambiguity-resolver worker.
    Uncertain,
    /// The disambiguator was not invoked — either no backend was wired
    /// or a soft failure occurred while preparing the candidate view.
    /// Treated identically to [`Uncertain`](Self::Uncertain); carries a
    /// short reason for log correlation.
    Skipped { reason: String },
}

/// A disambiguation verdict and what asking for it cost.
///
/// The cost rides with the verdict because every other model-backed stage on
/// the write path reports its spend, and a judgement whose provider charge is
/// invisible to accounting is one nobody can reconcile against an invoice.
///
/// It is non-zero even when the verdict is [`MatchVerdict::Skipped`]: a
/// provider that billed a completion we could not parse still charged for it,
/// and that is exactly the spend this field exists to keep.
#[derive(Debug, Clone)]
pub struct DisambiguationOutcome {
    pub verdict: MatchVerdict,
    /// Provider spend for this one judgement, in dollar micro-units (1e-6 USD).
    ///
    /// The extractor worker folds it into the `llm_spend` ledger under
    /// `(namespace, ENTITY_DISAMBIGUATION)`. That ledger is one of Brain's two
    /// durable spend stores — see [`brain_llm::pricing`] for how it and the
    /// extraction audit rows combine into a total.
    pub cost_micro_usd: u64,
}

/// One ambiguous-band candidate discovered during the disambiguation
/// *plan* pass. The worker awaits an LLM verdict for each of these
/// off the reactor, then re-runs resolution with the verdicts in hand.
#[derive(Debug, Clone)]
pub struct PendingVerdict {
    /// Normalized surface form — the map key the apply pass looks up.
    pub norm_surface: String,
    /// Raw surface form — fed to the LLM prompt verbatim.
    pub raw_surface: String,
    /// The candidate entity the embedding tier proposed.
    pub candidate: EntityId,
    /// Snapshot of the candidate for the LLM prompt.
    pub view: LlmCandidateView,
}

/// Disambiguation verdicts computed off-reactor and consulted
/// synchronously by the apply pass. Keyed by `(normalized surface,
/// candidate)` — the exact pair the resolver's embedding tier lands on.
#[derive(Debug, Default)]
pub struct PrecomputedVerdicts(std::collections::HashMap<(String, EntityId), MatchVerdict>);

impl PrecomputedVerdicts {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record the verdict for one `(normalized surface, candidate)` pair.
    pub fn insert(&mut self, norm_surface: String, candidate: EntityId, verdict: MatchVerdict) {
        self.0.insert((norm_surface, candidate), verdict);
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Look up the verdict for a pair. A miss means the apply pass landed
    /// a candidate the plan pass did not — the registry shifted between
    /// snapshots — so degrade to the no-disambiguator path rather than
    /// ever blocking on the LLM inside the write txn.
    fn get(&self, norm_surface: &str, candidate: EntityId) -> MatchVerdict {
        self.0
            .get(&(norm_surface.to_string(), candidate))
            .cloned()
            .unwrap_or_else(|| MatchVerdict::Skipped {
                reason: "no precomputed verdict (plan/apply divergence)".to_string(),
            })
    }
}

/// How `resolve_or_create_with_deps` obtains a verdict when the embedding
/// tier lands an ambiguous-band candidate. The LLM is never called from
/// inside the write txn; it is called off-reactor between the two passes.
pub enum Disambiguation<'a> {
    /// No disambiguator wired — the cosine threshold is the sole arbiter.
    Off,
    /// Plan pass: record each ambiguous candidate for later async
    /// resolution and take the no-disambiguator path for now.
    Collect(&'a mut Vec<PendingVerdict>),
    /// Apply pass: consult the precomputed verdicts; a miss degrades to
    /// the no-disambiguator path.
    Replay(&'a PrecomputedVerdicts),
}

/// Resolve the disambiguation verdict for an ambiguous-band candidate
/// WITHOUT ever calling the LLM inline: `Off` skips, `Collect` records
/// the candidate (reading its view from the txn) and skips, `Replay`
/// looks up the precomputed verdict.
fn resolve_verdict(
    mode: &mut Disambiguation<'_>,
    candidate: EntityId,
    surface_form: &str,
    wtxn: &WriteTransaction,
    ctx: &MentionContext<'_>,
    entity_type_qname: &str,
) -> MatchVerdict {
    match mode {
        Disambiguation::Off => MatchVerdict::Skipped {
            reason: "no disambiguator wired".to_string(),
        },
        Disambiguation::Replay(verdicts) => verdicts.get(&normalize_name(surface_form), candidate),
        Disambiguation::Collect(out) => {
            match read_candidate_view(wtxn, ctx, candidate, entity_type_qname) {
                Ok(Some(view)) => {
                    out.push(PendingVerdict {
                        norm_surface: normalize_name(surface_form),
                        raw_surface: surface_form.to_string(),
                        candidate,
                        view,
                    });
                    MatchVerdict::Skipped {
                        reason: "deferred to async disambiguation".to_string(),
                    }
                }
                Ok(None) => MatchVerdict::Skipped {
                    reason: format!("candidate entity {candidate:?} not found"),
                },
                Err(e) => MatchVerdict::Skipped {
                    reason: format!("read candidate view: {e}"),
                },
            }
        }
    }
}

fn record_resolved_mention(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    entity_id: EntityId,
    mention: &MentionWrite,
) -> Result<(), EntityOpError> {
    match entity_mention_record(wtxn, keys, entity_id, mention) {
        Err(EntityOpError::MentionCap { entity, max }) => {
            tracing::debug!(
                target: "brain_extractors::resolver",
                entity_id = %entity.0.simple(),
                max,
                "resolved entity mention skipped at capacity",
            );
            Ok(())
        }
        result => result,
    }
}

/// Resolve `surface_form` against the entity registry without the
/// embedding tier or the disambiguator. Equivalent to
/// [`resolve_or_create_with_deps`] called with both dep slots `None`.
pub fn resolve_or_create(
    wtxn: &WriteTransaction,
    ctx: &MentionContext<'_>,
    scope: RowScope,
    surface_form: &str,
    entity_type_qname: &str,
    confidence: f32,
    now_unix_nanos: u64,
) -> Result<Resolution, ResolverError> {
    // No embedding deps means create has nothing to embed, so this
    // staging area always comes back empty and there is nothing to flush.
    let mut staged = StagedEntityVectors::new();
    let res = resolve_or_create_with_deps(
        wtxn,
        ctx,
        scope,
        surface_form,
        entity_type_qname,
        confidence,
        now_unix_nanos,
        None,
        &mut staged,
        &mut Disambiguation::Off,
    );
    debug_assert!(staged.is_empty(), "invariant: no embed deps, no staging");
    res
}

/// Resolve `surface_form` against the entity registry, creating a new
/// entity if no tier matched. The caller drives the txn; all reads +
/// writes happen inside it so the resolver's outcome is atomic with
/// downstream writes (mention edges, statement creation).
///
/// When `embed_deps` is `Some`, the resolver consults the entity
/// HNSW between the trigram-fuzzy tier and the create tier, and stages
/// the canonical-name embedding of every newly-minted entity in
/// `staged` so the next resolve of a paraphrase can short-circuit at the
/// embedding tier. The caller MUST call
/// [`StagedEntityVectors::flush_into_hnsw`] once — and only once — the
/// txn has committed; a rolled-back pass drops its staging area instead
/// (the HNSW cannot un-insert). Failures inside the embedding path
/// (embedder errors, HNSW lock contention) degrade gracefully: the
/// resolver logs at `warn` and falls through to the next tier, never
/// aborts the txn.
///
/// When the embedding probe lands a candidate in the ambiguous band, the
/// `disambiguation` mode decides the verdict WITHOUT calling the LLM
/// inline: [`Disambiguation::Off`] takes the cosine-only path;
/// [`Disambiguation::Collect`] records the candidate for the worker to
/// resolve off-reactor, then takes the cosine-only path; and
/// [`Disambiguation::Replay`] consults a [`PrecomputedVerdicts`] map. A
/// [`MatchVerdict::Confirmed`] aliases onto the existing entity; a
/// [`MatchVerdict::Rejected`] mints a fresh entity with no merge
/// proposal (the two are confirmed distinct); the other verdicts fall
/// through to the existing Create + enqueue-merge-proposal flow.
// Each argument is a distinct, non-bundleable concern (txn, tenant scope,
// surface form, type, confidence, clock, embedding deps, disambiguation mode);
// folding them into a params struct would obscure the call sites, not clarify.
#[allow(clippy::too_many_arguments)]
pub fn resolve_or_create_with_deps(
    wtxn: &WriteTransaction,
    ctx: &MentionContext<'_>,
    scope: RowScope,
    surface_form: &str,
    entity_type_qname: &str,
    _confidence: f32,
    now_unix_nanos: u64,
    embed_deps: Option<&EmbeddingDeps>,
    staged: &mut StagedEntityVectors,
    disambiguation: &mut Disambiguation<'_>,
) -> Result<Resolution, ResolverError> {
    // Greeting / vocative phantom guard (Person only). "Hey Mel", "Thanks
    // Mel", "Yeah Mel" arrive as standalone Person surfaces; each would mint
    // a distinct entity that fragments Mel's facts. Strip the leading
    // greeting so they resolve to the bare name and its existing entity.
    // Person-gated because stripping a leading word from a non-person name is
    // unsafe (the company "Hello Fresh" must stay intact). The cleaned form
    // then flows through the whole gauntlet, so a freshly-minted entity also
    // gets the clean canonical name ("Mel", not "Hey Mel").
    let stripped = if surface_type_is_person(entity_type_qname) {
        strip_leading_vocative(surface_form)
    } else {
        None
    };
    let surface_form: &str = stripped.as_deref().unwrap_or(surface_form);

    let normalized = normalize_name(surface_form);
    if normalized.is_empty() {
        return Err(ResolverError::EmptyNormalizedName);
    }
    let type_id = resolve_entity_type(
        wtxn,
        scope.namespace_id,
        scope.space_id_bytes,
        entity_type_qname,
        now_unix_nanos,
    )?;

    // Tier 1 — exact identity-tag lookup.
    if let Some(candidate) = lookup_name_tag_wtxn(wtxn, ctx, scope, type_id, &normalized)? {
        if let Some(id) = live_candidate(wtxn, candidate)? {
            record_resolved_mention(
                wtxn,
                ctx.keys,
                id,
                &ctx.mention(surface_form, now_unix_nanos),
            )?;
            return Ok(Resolution {
                entity_id: id,
                tier: ResolutionTier::Exact,
                confidence: 1.0,
            });
        }
    }

    // Tier 2 — alias lookup in ascending EntityId order.
    for candidate in lookup_alias_tag_wtxn(wtxn, ctx, scope, type_id, &normalized)? {
        if let Some(id) = live_candidate(wtxn, candidate)? {
            record_resolved_mention(
                wtxn,
                ctx.keys,
                id,
                &ctx.mention(surface_form, now_unix_nanos),
            )?;
            return Ok(Resolution {
                entity_id: id,
                tier: ResolutionTier::Alias,
                confidence: 1.0,
            });
        }
    }

    // Tier 1b — cross-type exact canonical. Every tier above is scoped to the
    // hinted `type_id`, but the pattern and LLM extractor tiers routinely assign
    // DIFFERENT type ids to the SAME referent (e.g. "Atlas" under one type and
    // "The Atlas" — normalized to the same `atlas` key — under another). Without
    // a cross-type check the referent fragments into two nodes and its relations
    // split across them, which silently breaks multi-hop traversal even though
    // every individual fact was extracted. An EXACT normalized-name match under a
    // different type is the same referent at very high precision, so reuse it.
    // Guard: only when EXACTLY ONE cross-type entity matches — a normalized name
    // shared by two different-typed entities is a genuine homograph ("Apple" the
    // company vs the fruit), so fall through to mint rather than conflate them.
    'cross_type: {
        let mut matched = None;
        for candidate in
            entity_resolve_canonical_all_types_wtxn(wtxn, ctx.keys, scope, surface_form)?
        {
            if let Some(id) = live_candidate(wtxn, candidate)? {
                if matched.is_some_and(|other| other != id) {
                    break 'cross_type;
                }
                matched = Some(id);
            }
        }
        if let Some(id) = matched {
            record_resolved_mention(
                wtxn,
                ctx.keys,
                id,
                &ctx.mention(surface_form, now_unix_nanos),
            )?;
            return Ok(Resolution {
                entity_id: id,
                tier: ResolutionTier::Exact,
                confidence: 1.0,
            });
        }
    }

    // Tier 3a — trigram fuzzy lookup. A candidate above
    // `DEFAULT_FUZZY_THRESHOLD` is returned as the match, and the surface
    // form is recorded when the mention cap allows it.
    let found = trigram_candidates_wtxn(wtxn, scope, type_id, &normalized)?;
    // Tiers 3a' and 3a'' merge only onto EXACTLY ONE matching candidate,
    // which a search that skipped a stop-trigram or dropped qualifiers past
    // the cap cannot prove: they abstain on an incomplete candidate set.
    let candidates_complete = found.stop_trigrams() == 0 && !found.truncated();
    // Numbers in a name are identifiers: `eval-0916` and `eval-0917`,
    // `env-v1` and `env-v2` are distinct however close their trigrams. No
    // string tier below may merge across differing digit runs.
    let mut candidates = Vec::with_capacity(found.candidates().len());
    for &(candidate, _) in found.candidates() {
        if rendered_digit_runs_compatible(wtxn, ctx, candidate, &normalized)? {
            if let Some(id) = live_candidate(wtxn, candidate)? {
                candidates.push((candidate, id));
            }
        }
    }
    let q_tokens: Vec<&str> = normalized.split_whitespace().collect();
    if !candidates.is_empty() {
        let query_tgs = trigrams::extract_trigrams(&normalized);
        if !query_tgs.is_empty() {
            let mut best: Option<(EntityId, f32)> = None;
            for &(candidate, cid) in &candidates {
                let cid_tgs = trigram_set_for_entity(wtxn, ctx, candidate)?;
                if cid_tgs.is_empty() {
                    continue;
                }
                let score = trigrams::jaccard(&query_tgs, &cid_tgs);
                if score < DEFAULT_FUZZY_THRESHOLD {
                    continue;
                }
                match best {
                    Some((_, bs)) if bs >= score => {}
                    _ => best = Some((cid, score)),
                }
            }
            if let Some((cid, score)) = best {
                record_resolved_mention(
                    wtxn,
                    ctx.keys,
                    cid,
                    &ctx.mention(surface_form, now_unix_nanos),
                )?;
                return Ok(Resolution {
                    entity_id: cid,
                    tier: ResolutionTier::Alias,
                    confidence: score,
                });
            }
        }

        // Tier 3a' — partial-name (token-subset) coref. A short reference
        // ("Niraj") whose normalized tokens are a STRICT subset of an
        // existing same-type entity's canonical name ("Niraj Georgian") is
        // the same entity. Jaccard misses this — the longer name dilutes the
        // trigram overlap below the fuzzy floor — yet in a personal-knowledge
        // graph first-name / short references are the dominant coref case, and
        // missing them mints duplicate person nodes that fragment every
        // relation across name variants (Niraj's reports_to lands on one node,
        // his family_of on another), which is what breaks multi-hop reads.
        // Token containment is far stricter than cosine (no "Tokyo"≈"Japan"
        // risk), so it's safe where the embedding tier is deliberately
        // conservative. Merge ONLY when EXACTLY ONE candidate contains the
        // surface tokens — "John" with both "John Smith" and "John Doe" is
        // genuinely ambiguous, so fall through to create rather than guess.
        if candidates_complete && !q_tokens.is_empty() {
            let mut containment: Option<EntityId> = None;
            let mut ambiguous = false;
            for &(candidate, cid) in &candidates {
                let Some(cn) = read_entity_rendered_name(wtxn, ctx, candidate)? else {
                    continue;
                };
                let c_norm = normalize_name(&cn);
                let c_tokens: Vec<&str> = c_norm.split_whitespace().collect();
                // Strict superset: candidate carries every query token and at
                // least one more (so "Niraj" → "Niraj Georgian", never the
                // reverse, which would alias a full name onto a bare first).
                if c_tokens.len() > q_tokens.len()
                    && q_tokens.iter().all(|qt| c_tokens.contains(qt))
                {
                    if containment.is_some_and(|id| id != cid) {
                        ambiguous = true;
                        break;
                    }
                    containment = Some(cid);
                }
            }
            if !ambiguous {
                if let Some(cid) = containment {
                    record_resolved_mention(
                        wtxn,
                        ctx.keys,
                        cid,
                        &ctx.mention(surface_form, now_unix_nanos),
                    )?;
                    return Ok(Resolution {
                        entity_id: cid,
                        tier: ResolutionTier::Alias,
                        confidence: 1.0,
                    });
                }
            }
        }

        // Tier 3a'' — diminutive / prefix coref (Person only). A nickname
        // such as "Mel" → "Melanie" or "Caro" → "Caroline" is a strict PREFIX
        // of a longer first name, not a token subset, so tier-3a' misses it,
        // and the trigram Jaccard of a 3-char query against a 7-char name sits
        // far below the fuzzy floor. In a personal-knowledge graph nicknames
        // are a dominant coref case; missing them fragments a person's facts
        // across "Mel" / "Melanie" nodes so a query for one can't see the
        // other's memories.
        //
        // Deliberately narrow so it can never merge two DISTINCT people:
        //   * Person type only — a diminutive is a person-name phenomenon; org
        //     / product prefixes ("Goog" → "Google") stay separate.
        //   * single-token query of >= MIN_DIMINUTIVE_LEN chars — a bare
        //     first-name reference, never a phrase.
        //   * strict prefix of the FIRST token of EXACTLY ONE same-(scope,type)
        //     candidate. Two matches ("Sam" → {Samuel, Samantha}) are
        //     ambiguous, so the resolver abstains and mints rather than guess.
        //     The candidate set is already scope- and type-filtered, so this
        //     only ever unifies within one tenant's own graph.
        //
        // No embedding floor is applied: short-nickname embeddings are
        // unreliable, and the exactly-one-in-scope prefix is a stricter
        // identity signal than cosine here — the same reasoning tier-3a'
        // already relies on for token containment.
        if candidates_complete
            && surface_type_is_person(entity_type_qname)
            && q_tokens.len() == 1
            && normalized.chars().count() >= MIN_DIMINUTIVE_LEN
        {
            let query = q_tokens[0];
            let mut prefix_of: Option<EntityId> = None;
            let mut ambiguous = false;
            for &(candidate, cid) in &candidates {
                let Some(cn) = read_entity_rendered_name(wtxn, ctx, candidate)? else {
                    continue;
                };
                let c_norm = normalize_name(&cn);
                let Some(c_first) = c_norm.split_whitespace().next() else {
                    continue;
                };
                // Strict prefix: the candidate's first name carries the query
                // as a leading substring AND is strictly longer ("mel" →
                // "melanie", never "mel" → "mel", which tiers 1 / 3a' handle).
                if c_first != query && c_first.starts_with(query) {
                    if prefix_of.is_some_and(|id| id != cid) {
                        ambiguous = true;
                        break;
                    }
                    prefix_of = Some(cid);
                }
            }
            if !ambiguous {
                if let Some(cid) = prefix_of {
                    record_resolved_mention(
                        wtxn,
                        ctx.keys,
                        cid,
                        &ctx.mention(surface_form, now_unix_nanos),
                    )?;
                    return Ok(Resolution {
                        entity_id: cid,
                        tier: ResolutionTier::Alias,
                        confidence: 1.0,
                    });
                }
            }
        }
    }

    // Tier 3a''' — retroactive nickname absorption (Person only). The
    // mirror of tier 3a''. Tier 3a'' merges a NEW nickname onto an
    // EXISTING full name; it can only fire when the full name arrived
    // first. When the ORDER is reversed — "Mel" mentioned before
    // "Melanie" — "Mel" mints its own node and the later "Melanie" node
    // never absorbs it, so the person fragments across two entities.
    // Here, when a fuller name arrives, we look for the pre-existing
    // single-token nickname it extends and alias the fuller surface onto
    // THAT node, collapsing both to one entity. Same `entity_add_alias`
    // mechanism as every other coref tier — no new storage path.
    //
    // Deliberately narrow so it can never merge two DISTINCT people:
    //   * Person type only.
    //   * the nickname is found by an exact name-tag lookup of each prefix
    //     of the new name's first token, never by a scan.
    //   * the nickname candidate is a SINGLE token, >= MIN_DIMINUTIVE_LEN
    //     chars, and a STRICT prefix of the new name's FIRST token
    //     ("mel" -> "melanie", never equal).
    //   * EXACTLY ONE such nickname candidate — two ("mel" AND "mela"
    //     both prefixing "melanie") is ambiguous, so abstain and mint.
    //   * the nickname node must not already be BOUND to a different
    //     fuller form. Once "Mel" has absorbed "Melanie", a later
    //     "Melissa" must NOT also fold in — that would put two distinct
    //     people behind one nickname. The first fuller to arrive claims
    //     the nickname; distinct later fullers stay separate. (This is
    //     the residual over-merge boundary: the FIRST fuller always
    //     wins the bare nickname even if a later, equally-plausible
    //     fuller would have been just as valid — an unavoidable cost of
    //     resolving the nickname the moment its first fuller appears.)
    if surface_type_is_person(entity_type_qname) {
        if let Some(&q_first) = q_tokens.first() {
            let mut nickname: Option<(EntityId, String)> = None;
            let mut ambiguous = false;
            for (candidate, cid) in nickname_candidates_wtxn(wtxn, ctx, scope, type_id, q_first)? {
                if !rendered_digit_runs_compatible(wtxn, ctx, candidate, &normalized)? {
                    continue;
                }
                let Some(cn) = read_entity_rendered_name(wtxn, ctx, candidate)? else {
                    continue;
                };
                let c_norm = normalize_name(&cn);
                let mut c_toks = c_norm.split_whitespace();
                // Single-token candidate only: a phrase ("Mel Gibson") is
                // a full name, not a bare nickname, so it never absorbs.
                let (Some(c_only), None) = (c_toks.next(), c_toks.next()) else {
                    continue;
                };
                if c_only.chars().count() < MIN_DIMINUTIVE_LEN {
                    continue;
                }
                // Strict prefix of the new name's first token.
                if c_only != q_first && q_first.starts_with(c_only) {
                    if nickname.is_some() {
                        ambiguous = true;
                        break;
                    }
                    nickname = Some((cid, c_only.to_string()));
                }
            }
            if !ambiguous {
                if let Some((cid, nick_tok)) = nickname {
                    if nickname_entity_free_for_fuller(wtxn, ctx, cid, &nick_tok, q_first)? {
                        record_resolved_mention(
                            wtxn,
                            ctx.keys,
                            cid,
                            &ctx.mention(surface_form, now_unix_nanos),
                        )?;
                        return Ok(Resolution {
                            entity_id: cid,
                            tier: ResolutionTier::Alias,
                            confidence: 1.0,
                        });
                    }
                }
            }
        }
    }

    // Tier 3b — embedding HNSW. The trigram tier above misses
    // paraphrases ("Stripe Inc." vs "Stripe Payments"); a semantic
    // similarity probe catches those without growing the alias index
    // pre-emptively.
    //
    // The probe also surfaces "close but not confident" candidates in
    // the `[PARTIAL_MATCH_FLOOR, EMBED_RESOLVE_THRESHOLD)` band. Those
    // do NOT auto-alias — they're queued for the ambiguity-resolver
    // worker, which re-checks them as the HNSW grows.
    let mut partial_match: Option<(EntityId, f32)> = None;
    if let Some(deps) = embed_deps {
        match tier_embedding(deps, staged, scope, type_id, surface_form, wtxn) {
            Ok(EmbeddingProbe::AutoAlias { entity_id, .. })
                if !rendered_digit_runs_compatible(wtxn, ctx, entity_id, &normalized)? =>
            {
                // A close vector across differing identifiers ("run 41" vs
                // "run 42") is not the same entity — mint a distinct one.
                tracing::debug!(
                    target: "brain_extractors::resolver",
                    ?entity_id,
                    "embedding auto-alias skipped: digit runs differ",
                );
            }
            Ok(EmbeddingProbe::AutoAlias { entity_id, score }) => 'auto_alias: {
                let Some(entity_id) = live_candidate(wtxn, entity_id)? else {
                    break 'auto_alias;
                };
                // A high cosine alone is not proof of identity: two
                // distinct same-type entities ("Japan" vs "Tokyo", both
                // Places) can sit above the auto-alias threshold and the
                // tier is type-scoped, so the type filter never separates
                // them. When a disambiguator is wired, get a second
                // opinion before merging; only an explicit rejection
                // blocks the alias, so genuine paraphrases ("Stripe Inc."
                // vs "Stripe Payments") — confirmed or merely uncertain —
                // still merge as before. With no disambiguator, the
                // cosine threshold remains the sole arbiter.
                match resolve_verdict(
                    disambiguation,
                    entity_id,
                    surface_form,
                    wtxn,
                    ctx,
                    entity_type_qname,
                ) {
                    MatchVerdict::Rejected => {
                        // Confirmed distinct despite the high cosine.
                        // Fall through to Create without enqueuing a
                        // merge proposal — there is nothing to review.
                        tracing::debug!(
                            target: "brain_extractors::resolver",
                            ?entity_id,
                            "high-cosine auto-alias rejected by disambiguator; minting a distinct entity",
                        );
                    }
                    MatchVerdict::Confirmed { entity, confidence } => {
                        if let Some(entity) = live_candidate(wtxn, entity)? {
                            record_resolved_mention(
                                wtxn,
                                ctx.keys,
                                entity,
                                &ctx.mention(surface_form, now_unix_nanos),
                            )?;
                            tracing::debug!(
                                target: "brain_extractors::resolver",
                                ?entity,
                                confidence,
                                "high-cosine auto-alias confirmed by disambiguator",
                            );
                            return Ok(Resolution {
                                entity_id: entity,
                                tier: ResolutionTier::Disambiguated,
                                confidence,
                            });
                        }
                    }
                    // No disambiguator, or it declined to commit either
                    // way (Uncertain / Skipped). The cosine already
                    // cleared the auto-alias threshold, so preserve the
                    // pre-disambiguator behaviour and merge.
                    MatchVerdict::Uncertain | MatchVerdict::Skipped { .. } => {
                        record_resolved_mention(
                            wtxn,
                            ctx.keys,
                            entity_id,
                            &ctx.mention(surface_form, now_unix_nanos),
                        )?;
                        return Ok(Resolution {
                            entity_id,
                            tier: ResolutionTier::Embedding,
                            confidence: score,
                        });
                    }
                }
            }
            Ok(EmbeddingProbe::PartialMatch { entity_id, score }) => {
                partial_match = live_candidate(wtxn, entity_id)?.map(|id| (id, score));
            }
            Ok(EmbeddingProbe::None) => {}
            Err(reason) => {
                tracing::warn!(
                    target: "brain_extractors::resolver",
                    reason,
                    "tier-3 embedding probe failed; falling through to create",
                );
            }
        }
    }

    // Disambiguation step — second opinion on the partial match.
    //
    // The embedding tier just landed a candidate in the ambiguous
    // band. Ask the disambiguator whether it's actually the same
    // entity: a confirmed match aliases and returns; an explicit
    // rejection lets us skip the (now-unnecessary) merge proposal;
    // uncertainty falls through to the existing Create + enqueue path.
    if let Some((candidate, _score)) = partial_match {
        match resolve_verdict(
            disambiguation,
            candidate,
            surface_form,
            wtxn,
            ctx,
            entity_type_qname,
        ) {
            MatchVerdict::Confirmed { entity, confidence } => {
                if let Some(entity) = live_candidate(wtxn, entity)? {
                    record_resolved_mention(
                        wtxn,
                        ctx.keys,
                        entity,
                        &ctx.mention(surface_form, now_unix_nanos),
                    )?;
                    tracing::debug!(
                        target: "brain_extractors::resolver",
                        ?entity,
                        confidence,
                        "partial match confirmed by disambiguator",
                    );
                    return Ok(Resolution {
                        entity_id: entity,
                        tier: ResolutionTier::Disambiguated,
                        confidence,
                    });
                } else {
                    partial_match = None;
                }
            }
            MatchVerdict::Rejected => {
                // Confirmed distinct: drop the partial match so the
                // Create branch below doesn't enqueue a merge proposal
                // for a pair the disambiguator already ruled apart.
                partial_match = None;
            }
            MatchVerdict::Uncertain => {
                // Existing behaviour: Create + enqueue merge proposal.
            }
            MatchVerdict::Skipped { reason } => {
                tracing::warn!(
                    target: "brain_extractors::resolver",
                    %reason,
                    "disambiguator skipped; falling through to create",
                );
            }
        }
    }

    // Tier 4 — create. UUIDv7 makes the new id roughly time-ordered;
    // re-running this branch with the same surface form produces a
    // different id because the previous one is still around for
    // tiers 1/2 to short-circuit.
    //
    // Reaching create means tiers 1/2/3a (and 3b when wired) all
    // missed. Without the embedding tier the gauntlet cannot catch
    // paraphrases the trigram tier misses ("Stripe Inc." vs "Stripe
    // Payments"), so a missing embedding tier here is the prime cause
    // of one real-world entity splitting into many duplicate nodes.
    // Warn so an operator can correlate a creeping entity-cardinality
    // blowup with an absent embedding tier instead of chasing it blind.
    if embed_deps.is_none() {
        tracing::warn!(
            target: "brain_extractors::resolver",
            "resolver fell through to create with no embedding tier wired; paraphrases the trigram tier misses will over-split into duplicate entities",
        );
    }
    let new_id = EntityId::new();
    // An entity is created BY a mention: the identity row carries the
    // name tag, and the spelling itself is sealed onto the mention under
    // the subject's data key. There is no nameless create and no create
    // without a contributing subject, so the mention this pass carries is
    // the entity's first and — until another subject names it — only name.
    entity_put(
        wtxn,
        ctx.keys,
        scope,
        new_id,
        type_id,
        &ctx.mention(surface_form, now_unix_nanos),
    )?;

    // Minting a new node is normal much of the time, but it is also the
    // exact event that grows entity cardinality. Record it at debug so a
    // suspected over-split can be reconstructed from logs — which entity
    // ids were minted, and how many collapse onto the same real-world
    // thing once aliased.
    tracing::debug!(
        target: "brain_extractors::resolver",
        entity_id = ?new_id,
        "all resolver tiers missed; created a new entity",
    );

    // Feed the entity to tier-3b so the next paraphrase can match it:
    // the durable vector row goes into `wtxn` (committing or rolling back
    // with the entity row it describes), the in-RAM HNSW insert is staged
    // for the caller to flush after commit. Failures here are non-fatal:
    // the entity row is durable; the worst case is a near-miss future
    // resolve until the next boot rebuild.
    //
    // Staged in EVERY disambiguation mode. The HNSW cannot un-insert, so
    // an inline insert would outlive any rollback — the two-phase
    // disambiguation's discarded plan pass, or an error out of the apply
    // body — and point at an entity id no committed txn ever wrote.
    if let Some(deps) = embed_deps {
        if let Err(reason) = stage_entity_vector(wtxn, deps, staged, new_id, surface_form) {
            tracing::warn!(
                target: "brain_extractors::resolver",
                entity_id = ?new_id,
                reason,
                "tier-4 entity-vector staging failed; entity is durable but unreachable via tier-3b until a rebuild",
            );
        }
    }

    // Tier 3b near-miss: the embedding probe spotted a candidate in
    // the partial-match band. Enqueue a `Pending` merge proposal so
    // the ambiguity-resolver worker can re-check the pair after the
    // HNSW absorbs more aliases / paraphrases. The new entity has
    // already been written above — the worker will merge the new
    // entity into the candidate if the recomputed cosine clears the
    // auto-apply threshold.
    if let Some((candidate, score)) = partial_match {
        let proposal_id = MergeId::new();
        enqueue_merge_proposal(
            wtxn,
            scope,
            proposal_id,
            new_id,
            candidate,
            score,
            proposal_tier::EMBEDDING,
            now_unix_nanos,
        )?;
    }

    Ok(Resolution {
        entity_id: new_id,
        tier: ResolutionTier::Created,
        confidence: 1.0,
    })
}

/// Outcome of one embedding probe.
#[derive(Debug, Clone, Copy, PartialEq)]
enum EmbeddingProbe {
    /// Top neighbour cleared [`EMBED_RESOLVE_THRESHOLD`]; the resolver
    /// auto-aliases the surface form to this entity.
    AutoAlias { entity_id: EntityId, score: f32 },
    /// Top neighbour scored in
    /// `[PARTIAL_MATCH_FLOOR, EMBED_RESOLVE_THRESHOLD)`; the resolver
    /// mints a fresh entity AND enqueues a `Pending` proposal.
    PartialMatch { entity_id: EntityId, score: f32 },
    /// No neighbour above the floor — the probe contributes nothing.
    None,
}

/// The embedding tier: embed the surface form, ask the HNSW (plus the
/// pass-local staging area) for the top-K nearest entities, type-filter,
/// classify the top score against the auto-alias / partial-match / drop
/// thresholds.
///
/// - `score >= EMBED_RESOLVE_THRESHOLD` → [`EmbeddingProbe::AutoAlias`].
/// - `PARTIAL_MATCH_FLOOR <= score < EMBED_RESOLVE_THRESHOLD`
///   → [`EmbeddingProbe::PartialMatch`].
/// - `score < PARTIAL_MATCH_FLOOR` or no candidate → [`EmbeddingProbe::None`].
/// - `Err(reason)` for transient backend failures (embedder, HNSW lock).
fn tier_embedding(
    deps: &EmbeddingDeps,
    staged: &StagedEntityVectors,
    scope: RowScope,
    type_id: EntityTypeId,
    surface_form: &str,
    wtxn: &WriteTransaction,
) -> Result<EmbeddingProbe, String> {
    let threshold = deps.embed_threshold;
    let vector =
        block_on(deps.embedder.embed(surface_form)).map_err(|e| format!("embedder failed: {e}"))?;
    // Over-fetch: the per-shard entity HNSW mixes tenants + types, and the
    // scope+type filter below runs AFTER the search. Fetching only
    // EMBED_RESOLVE_TOP_K would let a same-tenant alias ranked just past the
    // top-k be starved out by foreign/wrong-type neighbours (→ a missed alias
    // → entity fragmentation). Pull a wider pool so the filter has same-scope
    // candidates to keep. Bounded by the entity HNSW's ef_search (64).
    let pool = EMBED_RESOLVE_TOP_K * 4;
    let mut hits = {
        let hnsw = deps.hnsw.read();
        if hnsw.is_empty() {
            Vec::new()
        } else {
            hnsw.search(&vector, pool)
                .map_err(|e| format!("hnsw search failed: {e}"))?
        }
    };
    // Entities minted earlier in THIS pass aren't in the index yet — their
    // insert is held back until the txn commits — but their rows are in
    // `wtxn`, so they're legitimate candidates for a later surface in the
    // same memory. Scan them alongside the index hits and re-sort.
    if !staged.is_empty() {
        hits.extend(staged.probe(&vector, pool));
        hits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut seen = HashSet::with_capacity(hits.len());
        hits.retain(|(id, _)| seen.insert(*id));
        hits.truncate(pool);
    }
    if hits.is_empty() {
        return Ok(EmbeddingProbe::None);
    }
    // Filter by (scope, entity_type). The entity HNSW is a single
    // per-shard index shared across every tenant + space + type, so a
    // probe can surface a neighbour belonging to a foreign
    // `(namespace, space)` or a different type. The tenant wall is
    // unconditional: a candidate from another scope is dropped before
    // the threshold check so `acme/chatbot`'s "John" can never resolve
    // onto `globex`'s or `acme/research`'s "John". The type filter is
    // the same honesty guard as before (a Person lookup must not alias
    // onto an Organization neighbour).
    let typed_hits: Vec<(EntityId, f32)> = hits
        .into_iter()
        .filter_map(|(eid, score)| match read_entity_type_and_scope(wtxn, eid) {
            Ok(Some((t, s))) if t == type_id && s == scope => Some((eid, score)),
            _ => None,
        })
        .collect();
    if typed_hits.is_empty() {
        return Ok(EmbeddingProbe::None);
    }
    let (best_id, best_score) = typed_hits[0];
    if best_score >= threshold {
        return Ok(EmbeddingProbe::AutoAlias {
            entity_id: best_id,
            score: best_score,
        });
    }
    if best_score >= PARTIAL_MATCH_FLOOR {
        return Ok(EmbeddingProbe::PartialMatch {
            entity_id: best_id,
            score: best_score,
        });
    }
    Ok(EmbeddingProbe::None)
}

/// Read the `entity_type_id` + `(namespace, space)` scope for `id`
/// inside an existing write txn. Lighter than `entity_get_inside_wtxn`
/// (no aliases, no blob decoding) — the embedding tier only needs the
/// type + scope filter to drop foreign-type and foreign-tenant HNSW hits.
fn read_entity_type_and_scope(
    wtxn: &WriteTransaction,
    id: EntityId,
) -> Result<Option<(EntityTypeId, RowScope)>, ResolverError> {
    let t = wtxn.open_table(ENTITIES_TABLE)?;
    let row: Option<EntityMetadata> = t.get(&id.to_bytes())?.map(|g| g.value());
    Ok(row.map(|m| {
        (
            EntityTypeId::from(m.entity_type_id),
            RowScope::from_bytes(m.namespace_id, m.space_id_bytes),
        )
    }))
}

/// Read just the `canonical_name` for `id` inside an existing write txn.
/// Used by the partial-name coref tier to compare token sets.
/// Whether two normalized names carry the same digit runs (in order). Names
/// whose numbers differ — including one numbered and one not — are distinct
/// identifiers and must never be auto-merged; over-splitting is recoverable
/// (the ambiguity workers can merge later), a false merge silently corrupts
/// every fact attached to both.
fn digit_runs_compatible(a: &str, b: &str) -> bool {
    fn runs(s: &str) -> Vec<&str> {
        s.split(|c: char| !c.is_ascii_digit())
            .filter(|r| !r.is_empty())
            .collect()
    }
    runs(a) == runs(b)
}

/// The name a read would render `id` as: its earliest surviving mention.
/// `Ok(None)` when there is no row, and when the row is **unnamed** — every
/// mention archived or sealed under a destroyed key. No string tier
/// distinguishes the two: either way there is no spelling to compare.
fn read_entity_rendered_name(
    wtxn: &WriteTransaction,
    ctx: &MentionContext<'_>,
    id: EntityId,
) -> Result<Option<String>, ResolverError> {
    Ok(entity_get_inside_wtxn(wtxn, ctx.keys, id)?.and_then(|e| e.canonical_name))
}

/// Whether `id`'s rendered name carries the same digit runs as `normalized`.
/// An unnamed candidate is **not** compatible: with no spelling there is
/// nothing to show its identifiers agree, and a false merge is the
/// unrecoverable direction (see [`digit_runs_compatible`]).
fn rendered_digit_runs_compatible(
    wtxn: &WriteTransaction,
    ctx: &MentionContext<'_>,
    id: EntityId,
    normalized: &str,
) -> Result<bool, ResolverError> {
    Ok(read_entity_rendered_name(wtxn, ctx, id)?
        .is_some_and(|name| digit_runs_compatible(normalized, &normalize_name(&name))))
}

/// True when the single-token nickname entity `cid` is still FREE to bind
/// to the fuller first name `new_first` — i.e. it does not already carry a
/// DIFFERENT fuller form (in its canonical name or aliases).
///
/// Used by the retroactive nickname tier to stop a nickname that has
/// already absorbed one fuller name from absorbing a second, distinct one:
/// once "Mel" holds the alias "Melanie", a later "Melissa" must not fold in,
/// or two different people end up behind one nickname. A stored form equal to
/// `new_first` (an idempotent re-merge of the same fuller) does not count as a
/// conflicting bind, so re-resolving "Melanie" onto "Mel" stays a no-op merge.
fn nickname_entity_free_for_fuller(
    wtxn: &WriteTransaction,
    ctx: &MentionContext<'_>,
    cid: EntityId,
    nick_tok: &str,
    new_first: &str,
) -> Result<bool, ResolverError> {
    let Some(e) = entity_get_inside_wtxn(wtxn, ctx.keys, cid)? else {
        return Ok(true);
    };
    let mut names = Vec::with_capacity(1 + e.aliases.len());
    names.extend(e.canonical_name);
    names.extend(e.aliases);
    for name in names {
        let norm = normalize_name(&name);
        let Some(first) = norm.split_whitespace().next() else {
            continue;
        };
        // A fuller form of the nickname whose first token strictly extends the
        // nickname and differs from the incoming one — the nickname is taken.
        if first != nick_tok
            && first != new_first
            && first.starts_with(nick_tok)
            && first.chars().count() > nick_tok.chars().count()
        {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Embed the entity's canonical name, persist the vector in `wtxn`, and
/// stage the HNSW insert for post-commit publication. Best-effort:
/// returns `Err(reason)` so the caller can decide whether to log or
/// proceed. The resolver logs at `warn` and proceeds (the entity row
/// still lands; the embedding tier is merely unreachable for paraphrases
/// of this entity until a future HNSW rebuild).
fn stage_entity_vector(
    wtxn: &redb::WriteTransaction,
    deps: &EmbeddingDeps,
    staged: &mut StagedEntityVectors,
    entity_id: EntityId,
    canonical_name: &str,
) -> Result<(), String> {
    let vector: [f32; VECTOR_DIM] = block_on(deps.embedder.embed(canonical_name))
        .map_err(|e| format!("embedder failed: {e}"))?;
    // The stored vector is the durability hook for restart: on next boot
    // the entity HNSW rebuilds from these rows without re-embedding. It
    // is written INSIDE `wtxn`, so it lands exactly when the entity row
    // does. A failure here is non-fatal — log + still stage, so the
    // entity is resolvable for the rest of this process; on restart the
    // absent row drops back to the re-embed fallback.
    if let Err(e) = entity_vector_put(wtxn, entity_id, &vector) {
        tracing::warn!(
            target: "brain_extractors::resolver",
            entity_id = ?entity_id,
            error = %e,
            "entity_vector_put failed; HNSW will reseed via re-embed on next restart",
        );
    }
    staged.stage(entity_id, vector);
    Ok(())
}

/// Three-way reply to the "is this the same entity?" question. Mirrors
/// [`MatchVerdict`] minus the [`Skipped`](MatchVerdict::Skipped) case,
/// which represents preparation failure rather than a backend opinion.
#[derive(Debug, Clone, PartialEq)]
enum SameEntityReply {
    Yes(f32),
    No,
    Uncertain,
}

/// Send the candidate view + surface form to the LLM backend and parse
/// the reply. `.await`-ed off the shard reactor by the worker's
/// disambiguation *plan* step, before any write txn is open — so it
/// never parks the shard core. Any soft failure (transport error,
/// unparseable reply) surfaces as `Err`, which the caller maps to
/// [`MatchVerdict::Skipped`] (the no-disambiguator fallback).
async fn ask_if_same_entity(
    disambiguator: &EntityDisambiguator,
    namespace: &str,
    view: &LlmCandidateView,
    surface_form: &str,
) -> Result<(SameEntityReply, u64), (String, u64)> {
    use brain_llm::{CredentialOutcome, LlmMessage, LlmRequest, LlmRole};

    // Bill the judgement to the namespace whose entities are being
    // disambiguated. A namespace with no provider key degrades to the
    // no-disambiguator path rather than failing the write: the cosine-only
    // resolution is a correct, if blunter, answer.
    let credential = match disambiguator.resolver.client_for(namespace, None).await {
        CredentialOutcome::Ready(c) => c,
        CredentialOutcome::Missing => {
            return Err((disambiguator.resolver.missing_reason(namespace), 0));
        }
        CredentialOutcome::Unavailable => {
            return Err((
                format!("llm credential for namespace {namespace} unavailable"),
                0,
            ));
        }
    };
    let client = credential.client;

    let system = build_confirm_system_prompt();
    let user = build_confirm_user_prompt(view, surface_form);
    let req = LlmRequest {
        model: client.model().to_string(),
        system_blocks: vec![brain_llm::types::SystemBlock::cached(system)],
        messages: vec![LlmMessage {
            role: LlmRole::User,
            content: user,
        }],
        response_schema: None,
        temperature: 0.0,
        max_tokens: 64,
        // Off the reactor now, so this bounds only this memory's own
        // extraction latency (not a shard-wide freeze); a natural value
        // is fine. A slow/hung provider still degrades to the
        // merge/create fallback via the `Err` path.
        timeout: DISAMBIGUATOR_LLM_TIMEOUT,
    };
    // A transport failure that nonetheless reached a billed completion carries
    // its usage on the error; everything else bills nothing.
    let resp = client.complete(req).await.map_err(|e| {
        (
            format!("llm transport: {e}"),
            e.billed_usage().map_or(0, |b| b.cost_micro_usd),
        )
    })?;
    let cost_micro_usd = resp.cost_micro_usd;
    parse_confirm_reply(&resp.content)
        .map(|reply| (reply, cost_micro_usd))
        .ok_or_else(|| {
            (
                format!(
                    "unparseable disambiguator reply ({} bytes)",
                    resp.content.len()
                ),
                cost_micro_usd,
            )
        })
}

fn build_confirm_system_prompt() -> String {
    // Cacheable: stable across calls in a session. Anthropic prompt
    // caching keys on byte-identical blocks — any drift wipes the
    // cache, so the wording is fixed.
    "You decide whether a candidate surface name refers to the same \
real-world entity as a known entity record. Reply with EXACTLY ONE of: \
`YES <confidence>` where confidence is a decimal in [0.0, 1.0] when the \
candidate is the same entity; `NO` when the candidate is a different \
entity; or `UNCERTAIN` when you cannot tell from the given information. \
Do not explain. Do not add any other text. Reply on a single line."
        .to_owned()
}

fn build_confirm_user_prompt(view: &LlmCandidateView, surface_form: &str) -> String {
    let mut out = String::new();
    out.push_str("Surface form: ");
    out.push_str(surface_form);
    out.push_str("\nKnown entity:\n  Canonical name: ");
    out.push_str(&view.canonical_name);
    out.push_str("\n  Type: ");
    out.push_str(&view.entity_type_name);
    if !view.aliases.is_empty() {
        out.push_str("\n  Aliases: ");
        out.push_str(&view.aliases.join(", "));
    }
    out.push_str("\n\nReply with one of: YES <confidence>, NO, UNCERTAIN.\n");
    out
}

fn parse_confirm_reply(content: &str) -> Option<SameEntityReply> {
    let line = content.trim().lines().next()?.trim();
    if line.eq_ignore_ascii_case("NO") {
        return Some(SameEntityReply::No);
    }
    if line.eq_ignore_ascii_case("UNCERTAIN") {
        return Some(SameEntityReply::Uncertain);
    }
    let mut parts = line.split_whitespace();
    if !parts.next()?.eq_ignore_ascii_case("YES") {
        return None;
    }
    let conf: f32 = parts.next()?.parse().ok()?;
    if (0.0..=1.0).contains(&conf) {
        Some(SameEntityReply::Yes(conf))
    } else {
        None
    }
}

/// Snapshot the spellings `id`'s surviving mentions carry, from the live
/// write transaction. Returns `Ok(None)` when the row doesn't exist, and
/// when the entity is unnamed — there is nothing to put in a prompt, so
/// the caller turns both into [`MatchVerdict::Skipped`] rather than
/// asking an LLM about a nameless candidate.
fn read_candidate_view(
    wtxn: &WriteTransaction,
    ctx: &MentionContext<'_>,
    id: EntityId,
    entity_type_qname: &str,
) -> Result<Option<LlmCandidateView>, ResolverError> {
    let Some(e) = entity_get_inside_wtxn(wtxn, ctx.keys, id)? else {
        return Ok(None);
    };
    let Some(canonical_name) = e.canonical_name else {
        return Ok(None);
    };
    Ok(Some(LlmCandidateView {
        entity_id: id,
        canonical_name,
        aliases: e.aliases,
        entity_type_name: qname_to_type_name(entity_type_qname).to_string(),
    }))
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;

    /// The key source these tests name entities under: a fixed name-tag key,
    /// so a tag computed in one transaction matches one computed in the next,
    /// plus the fixture subject's data key.
    fn tkeys() -> brain_metadata::tables::entity_mention::InMemoryEntityKeys {
        brain_metadata::tables::entity_mention::fixture_entity_keys()
    }

    /// The subject every surface form in these tests is attributed to. An
    /// entity row holds no name: every spelling is a mention sealed under one
    /// subject's data key, so a pass names a subject or records nothing.
    fn mctx(k: &brain_metadata::tables::entity_mention::InMemoryEntityKeys) -> MentionContext<'_> {
        MentionContext {
            keys: k,
            subject: Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            session: brain_core::SessionId::DEFAULT,
            memory_id: brain_core::MemoryId::from_raw(1),
        }
    }

    use brain_core::EntityType;
    use brain_metadata::entity::ops::entity_get;
    use brain_metadata::MetadataDb;
    use tempfile::TempDir;

    const NOW: u64 = 1_700_000_000_000_000_000;

    /// Fixed `(namespace, space)` scope for resolver unit tests. The
    /// system namespace + a stable space are enough to exercise the
    /// scoped gauntlet; cross-scope distinctness is proven at the
    /// brain-ops handler layer (`typed_graph_namespace_isolation.rs`).
    fn test_scope() -> RowScope {
        RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xA1; 16])
    }

    fn db(dir: &TempDir) -> MetadataDb {
        MetadataDb::open(dir.path().join("metadata.redb")).expect("open")
    }

    fn named_person(wtxn: &WriteTransaction, ctx: &MentionContext<'_>, name: &str) -> EntityId {
        let id = EntityId::new();
        entity_put(
            wtxn,
            ctx.keys,
            test_scope(),
            id,
            EntityType::PERSON_ID,
            &ctx.mention(name, NOW),
        )
        .unwrap();
        id
    }

    fn merge_people(
        wtxn: &brain_metadata::StatementWriteTransaction,
        merged: EntityId,
        survivor: EntityId,
    ) {
        use brain_metadata::entity::merge::{merge_entity, MergeActor};

        merge_entity(
            wtxn,
            survivor,
            merged,
            1.0,
            "duplicate".into(),
            MergeActor::Space(test_scope().space_id_bytes),
            60,
            NOW + 1,
        )
        .unwrap();
    }

    #[test]
    fn merged_cross_type_exact_match_records_mention_on_survivor() {
        let dir = TempDir::new().unwrap();
        let db = db(&dir);
        let wtxn = db.statement_write_txn().unwrap();
        let keys = tkeys();
        let ctx = mctx(&keys);
        let merged = named_person(&wtxn, &ctx, "P. Patel");
        let survivor = named_person(&wtxn, &ctx, "Priya Patel");
        merge_people(&wtxn, merged, survivor);

        let result = resolve_or_create(
            &wtxn,
            &ctx,
            test_scope(),
            "P. Patel",
            "brain:Organization",
            1.0,
            NOW + 2,
        )
        .unwrap();

        assert_eq!(result.entity_id, survivor);
        assert_eq!(result.tier, ResolutionTier::Exact);
        let rendered = entity_get_inside_wtxn(&wtxn, &keys, survivor)
            .unwrap()
            .unwrap();
        assert!(rendered.has_alias("P. Patel"));
    }

    /// Every memory that resolves a name to an existing entity cites it,
    /// whichever tier matched, and a memory repeating the name cites it
    /// once: three memories give a mention count of three.
    #[test]
    fn resolved_entity_counts_each_citing_memory_once() {
        use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};

        let dir = TempDir::new().unwrap();
        let db = db(&dir);
        let keys = tkeys();
        let scope = test_scope();
        let wtxn = db.write_txn().unwrap();
        {
            let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
            for memory in 1..=3 {
                let id = brain_core::MemoryId::from_raw(memory);
                let row = MemoryMetadata::new_active(
                    id,
                    scope.namespace(),
                    scope.space(),
                    brain_core::SessionId::DEFAULT,
                    0,
                    0,
                    None,
                    brain_core::TrustTier::Observed,
                    brain_core::MemoryKind::Episodic,
                    [0; 16],
                    0.5,
                    0,
                    NOW,
                );
                memories.insert(&id.to_be_bytes(), &row).unwrap();
            }
        }
        let mut resolved = Vec::new();
        for (memory, spelling) in [
            (1, "A. Johnson"),
            (1, "A. Johnson"),
            (2, "A. Johnson"),
            (3, "a.  johnson"),
        ] {
            let ctx = MentionContext {
                memory_id: brain_core::MemoryId::from_raw(memory),
                ..mctx(&keys)
            };
            let resolution = resolve_or_create(
                &wtxn,
                &ctx,
                scope,
                spelling,
                "brain:Person",
                1.0,
                NOW + memory as u64,
            )
            .unwrap();
            resolved.push(resolution.entity_id);
        }
        wtxn.commit().unwrap();

        assert!(resolved.iter().all(|id| *id == resolved[0]));
        let entity = entity_get(&db.read_txn().unwrap(), &keys, resolved[0])
            .unwrap()
            .unwrap();
        assert_eq!(entity.mention_count, 3);
    }

    #[test]
    fn mention_cap_keeps_resolved_entity_without_recording_new_spelling() {
        use brain_metadata::entity::ops::{entity_mentions, MAX_ENTITY_MENTIONS};

        let dir = TempDir::new().unwrap();
        let db = db(&dir);
        let keys = tkeys();
        let ctx = mctx(&keys);
        let wtxn = db.statement_write_txn().unwrap();
        let source = named_person(&wtxn, &ctx, "P. Patel");
        let survivor = named_person(&wtxn, &ctx, "Priya Patel");
        for n in 1..MAX_ENTITY_MENTIONS {
            let spelling = format!("Alias {n}");
            entity_mention_record(
                &wtxn,
                &keys,
                survivor,
                &ctx.mention(&spelling, NOW + n as u64),
            )
            .unwrap();
        }
        merge_people(&wtxn, source, survivor);
        wtxn.commit().unwrap();

        let mentions_before = entity_mentions(&db.read_txn().unwrap(), survivor).unwrap();
        assert_eq!(mentions_before.len(), MAX_ENTITY_MENTIONS);

        let wtxn = db.write_txn().unwrap();
        let result = resolve_or_create(
            &wtxn,
            &ctx,
            test_scope(),
            "P. Patel",
            "brain:Person",
            1.0,
            NOW + MAX_ENTITY_MENTIONS as u64,
        )
        .unwrap();
        assert_eq!(result.entity_id, survivor);
        assert_eq!(result.tier, ResolutionTier::Exact);
        wtxn.commit().unwrap();

        assert_eq!(
            entity_mentions(&db.read_txn().unwrap(), survivor).unwrap(),
            mentions_before
        );
    }

    #[test]
    fn exact_match_redirecting_to_tombstone_falls_through_to_alias() {
        use brain_metadata::entity::ops::entity_tombstone;

        let dir = TempDir::new().unwrap();
        let db = db(&dir);
        let wtxn = db.statement_write_txn().unwrap();
        let keys = tkeys();
        let ctx = mctx(&keys);
        let merged = named_person(&wtxn, &ctx, "Priya");
        let deleted = named_person(&wtxn, &ctx, "Priya Patel");
        let live = named_person(&wtxn, &ctx, "Priya Shah");
        entity_mention_record(&wtxn, &keys, live, &ctx.mention("Priya", NOW + 1)).unwrap();
        merge_people(&wtxn, merged, deleted);
        entity_tombstone(&wtxn, &keys, deleted).unwrap();

        let result = resolve_or_create(
            &wtxn,
            &ctx,
            test_scope(),
            "Priya",
            "brain:Person",
            1.0,
            NOW + 2,
        )
        .unwrap();

        assert_eq!(result.entity_id, live);
        assert_eq!(result.tier, ResolutionTier::Alias);
    }

    #[test]
    fn exact_match_follows_merge_chain_and_refuses_overlong_chain() {
        use brain_metadata::entity::ops::entity_mentions_inside_wtxn;

        for unrelated_count in [0, 32] {
            let dir = TempDir::new().unwrap();
            let db = db(&dir);
            let wtxn = db.statement_write_txn().unwrap();
            let keys = tkeys();
            let ctx = mctx(&keys);
            for n in 0..unrelated_count {
                named_person(&wtxn, &ctx, &format!("Unrelated {n}"));
            }

            let source = named_person(&wtxn, &ctx, "Priya");
            let intermediate = named_person(&wtxn, &ctx, "P. Patel");
            let mut survivor = named_person(&wtxn, &ctx, "Priya Patel");
            merge_people(&wtxn, source, intermediate);
            merge_people(&wtxn, intermediate, survivor);

            let resolve = || {
                resolve_or_create(
                    &wtxn,
                    &ctx,
                    test_scope(),
                    "Priya",
                    "brain:Person",
                    1.0,
                    NOW + 2,
                )
            };
            assert_eq!(resolve().unwrap().entity_id, survivor);

            for hop in 2..MERGE_REDIRECT_MAX_HOPS {
                let next = named_person(&wtxn, &ctx, &format!("Chain {hop}"));
                merge_people(&wtxn, survivor, next);
                survivor = next;
            }
            assert_eq!(resolve().unwrap().entity_id, survivor);

            // A merge refuses a chain past the hop cap, so the over-long
            // chain a damaged store could hold is written directly.
            let beyond = named_person(&wtxn, &ctx, "Beyond the redirect limit");
            {
                use brain_metadata::tables::entity::flags;
                let mut t = wtxn.open_table(ENTITIES_TABLE).unwrap();
                let mut row = t.get(&survivor.to_bytes()).unwrap().unwrap().value();
                row.merged_into_bytes = Some(beyond.to_bytes());
                row.flags |= flags::MERGED;
                t.insert(&survivor.to_bytes(), &row).unwrap();
            }
            assert!(matches!(
                resolve(),
                Err(ResolverError::EntityOp(EntityOpError::MergeRedirectCycle(id))) if id == source
            ));
            assert_eq!(entity_mentions_inside_wtxn(&wtxn, beyond).unwrap().len(), 1);
        }
    }

    #[test]
    fn digit_runs_must_match_to_merge() {
        assert!(digit_runs_compatible("stripe inc", "stripe payments"));
        assert!(digit_runs_compatible("eval 0917", "eval-0917 run"));
        assert!(!digit_runs_compatible("eval 0916", "eval 0917"));
        assert!(!digit_runs_compatible(
            "linear sandbox 8004",
            "linear sandbox 8003"
        ));
        assert!(!digit_runs_compatible(
            "linear sandbox",
            "linear sandbox 8004"
        ));
        assert!(!digit_runs_compatible("env v1", "env v2"));
    }

    #[test]
    fn fuzzy_tier_never_merges_names_that_differ_only_in_digits() {
        let dir = TempDir::new().unwrap();
        let db = db(&dir);
        let wtxn = db.write_txn().unwrap();
        let first = resolve_or_create(
            &wtxn,
            &mctx(&tkeys()),
            test_scope(),
            "linear-sandbox-8003",
            "brain:Concept",
            0.9,
            1,
        )
        .unwrap();
        let second = resolve_or_create(
            &wtxn,
            &mctx(&tkeys()),
            test_scope(),
            "linear-sandbox-8004",
            "brain:Concept",
            0.9,
            2,
        )
        .unwrap();
        assert_ne!(
            first.entity_id, second.entity_id,
            "distinct identifiers must not merge"
        );
        assert_eq!(second.tier, ResolutionTier::Created);
        // A real near-duplicate (no digits involved) still merges.
        let a = resolve_or_create(
            &wtxn,
            &mctx(&tkeys()),
            test_scope(),
            "Northwind Labs",
            "brain:Organization",
            0.9,
            3,
        )
        .unwrap();
        let b = resolve_or_create(
            &wtxn,
            &mctx(&tkeys()),
            test_scope(),
            "Northwind Labs.",
            "brain:Organization",
            0.9,
            4,
        )
        .unwrap();
        assert_eq!(a.entity_id, b.entity_id);
    }

    #[test]
    fn tier_exact_returns_existing_entity_by_canonical_name() {
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        let existing = brain_core::Entity::new_active(
            EntityId::new(),
            EntityType::PERSON_ID,
            "Priya Patel".into(),
            normalize_name("Priya Patel"),
            NOW,
        );
        let existing_id = existing.id;
        {
            let wtxn = d.write_txn().unwrap();
            brain_metadata::entity::ops::entity_put_named(
                &wtxn,
                &tkeys(),
                test_scope(),
                &existing,
                Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
                brain_core::SessionId::DEFAULT,
                brain_core::MemoryId::from_raw(1),
                1,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        let wtxn = d.write_txn().unwrap();
        let res = resolve_or_create(
            &wtxn,
            &mctx(&tkeys()),
            test_scope(),
            "Priya Patel",
            "brain:Person",
            0.9,
            NOW,
        )
        .unwrap();
        assert_eq!(res.entity_id, existing_id);
        assert_eq!(res.tier, ResolutionTier::Exact);
        wtxn.commit().unwrap();
    }

    #[test]
    fn tier_alias_returns_existing_entity_via_alias() {
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        let mut existing = brain_core::Entity::new_active(
            EntityId::new(),
            EntityType::PERSON_ID,
            "Priya Patel".into(),
            normalize_name("Priya Patel"),
            NOW,
        );
        existing.aliases.push("Priya".into());
        let id = existing.id;
        {
            let wtxn = d.write_txn().unwrap();
            brain_metadata::entity::ops::entity_put_named(
                &wtxn,
                &tkeys(),
                test_scope(),
                &existing,
                Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
                brain_core::SessionId::DEFAULT,
                brain_core::MemoryId::from_raw(1),
                1,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        let wtxn = d.write_txn().unwrap();
        let res = resolve_or_create(
            &wtxn,
            &mctx(&tkeys()),
            test_scope(),
            "priya",
            "brain:Person",
            0.7,
            NOW,
        )
        .unwrap();
        assert_eq!(res.entity_id, id);
        assert_eq!(res.tier, ResolutionTier::Alias);
        wtxn.commit().unwrap();
    }

    #[test]
    fn tier_partial_name_subset_resolves_to_full_entity() {
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        let full = brain_core::Entity::new_active(
            EntityId::new(),
            EntityType::PERSON_ID,
            "Niraj Georgian".into(),
            normalize_name("Niraj Georgian"),
            NOW,
        );
        let full_id = full.id;
        {
            let wtxn = d.write_txn().unwrap();
            brain_metadata::entity::ops::entity_put_named(
                &wtxn,
                &tkeys(),
                test_scope(),
                &full,
                Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
                brain_core::SessionId::DEFAULT,
                brain_core::MemoryId::from_raw(1),
                1,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        // A bare first-name reference must coref onto the full-name entity
        // (token subset) instead of minting a duplicate person node.
        let wtxn = d.write_txn().unwrap();
        let res = resolve_or_create(
            &wtxn,
            &mctx(&tkeys()),
            test_scope(),
            "Niraj",
            "brain:Person",
            0.8,
            NOW + 1,
        )
        .unwrap();
        assert_eq!(
            res.entity_id, full_id,
            "Niraj should coref to Niraj Georgian"
        );
        assert_eq!(res.tier, ResolutionTier::Alias);
        wtxn.commit().unwrap();
    }

    #[test]
    fn tier_partial_name_ambiguous_does_not_merge() {
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        for name in ["Niraj Georgian", "Niraj Patel"] {
            let e = brain_core::Entity::new_active(
                EntityId::new(),
                EntityType::PERSON_ID,
                name.into(),
                normalize_name(name),
                NOW,
            );
            let wtxn = d.write_txn().unwrap();
            brain_metadata::entity::ops::entity_put_named(
                &wtxn,
                &tkeys(),
                test_scope(),
                &e,
                Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
                brain_core::SessionId::DEFAULT,
                brain_core::MemoryId::from_raw(1),
                1,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        // "Niraj" is a subset of TWO distinct people → ambiguous → must not
        // guess; mint a fresh entity instead of mis-merging.
        let wtxn = d.write_txn().unwrap();
        let res = resolve_or_create(
            &wtxn,
            &mctx(&tkeys()),
            test_scope(),
            "Niraj",
            "brain:Person",
            0.8,
            NOW + 1,
        )
        .unwrap();
        assert_eq!(
            res.tier,
            ResolutionTier::Created,
            "ambiguous partial name must not merge"
        );
        wtxn.commit().unwrap();
    }

    #[test]
    fn tier_diminutive_prefix_resolves_to_full_first_name() {
        // A nickname ("Mel") that is a strict prefix of exactly one same-scope
        // Person's first name ("Melanie") must coref onto that entity — not
        // mint a duplicate that would hide Mel's facts from a Melanie query.
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        let full = brain_core::Entity::new_active(
            EntityId::new(),
            EntityType::PERSON_ID,
            "Melanie".into(),
            normalize_name("Melanie"),
            NOW,
        );
        let full_id = full.id;
        {
            let wtxn = d.write_txn().unwrap();
            brain_metadata::entity::ops::entity_put_named(
                &wtxn,
                &tkeys(),
                test_scope(),
                &full,
                Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
                brain_core::SessionId::DEFAULT,
                brain_core::MemoryId::from_raw(1),
                1,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        let wtxn = d.write_txn().unwrap();
        let res = resolve_or_create(
            &wtxn,
            &mctx(&tkeys()),
            test_scope(),
            "Mel",
            "brain:Person",
            0.8,
            NOW + 1,
        )
        .unwrap();
        assert_eq!(res.entity_id, full_id, "Mel should coref to Melanie");
        assert_eq!(res.tier, ResolutionTier::Alias);
        wtxn.commit().unwrap();
    }

    #[test]
    fn tier_diminutive_prefix_ambiguous_does_not_merge() {
        // "Mel" is a prefix of TWO distinct people ("Melanie", "Melissa") →
        // ambiguous → must mint rather than merge onto the wrong person. This
        // is the guard that keeps the nickname tier from over-merging.
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        for name in ["Melanie", "Melissa"] {
            let e = brain_core::Entity::new_active(
                EntityId::new(),
                EntityType::PERSON_ID,
                name.into(),
                normalize_name(name),
                NOW,
            );
            let wtxn = d.write_txn().unwrap();
            brain_metadata::entity::ops::entity_put_named(
                &wtxn,
                &tkeys(),
                test_scope(),
                &e,
                Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
                brain_core::SessionId::DEFAULT,
                brain_core::MemoryId::from_raw(1),
                1,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        let wtxn = d.write_txn().unwrap();
        let res = resolve_or_create(
            &wtxn,
            &mctx(&tkeys()),
            test_scope(),
            "Mel",
            "brain:Person",
            0.8,
            NOW + 1,
        )
        .unwrap();
        assert_eq!(
            res.tier,
            ResolutionTier::Created,
            "ambiguous diminutive prefix must not merge"
        );
        wtxn.commit().unwrap();
    }

    #[test]
    fn tier_diminutive_prefix_never_merges_distinct_full_names() {
        // Two distinct FULL names sharing no prefix must never collapse: "Mel"
        // resolving must not touch "Caroline". Belt-and-suspenders regression
        // against the nickname tier reaching beyond a genuine prefix.
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        let caroline = brain_core::Entity::new_active(
            EntityId::new(),
            EntityType::PERSON_ID,
            "Caroline".into(),
            normalize_name("Caroline"),
            NOW,
        );
        let caroline_id = caroline.id;
        {
            let wtxn = d.write_txn().unwrap();
            brain_metadata::entity::ops::entity_put_named(
                &wtxn,
                &tkeys(),
                test_scope(),
                &caroline,
                Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
                brain_core::SessionId::DEFAULT,
                brain_core::MemoryId::from_raw(1),
                1,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        let wtxn = d.write_txn().unwrap();
        let res = resolve_or_create(
            &wtxn,
            &mctx(&tkeys()),
            test_scope(),
            "Mel",
            "brain:Person",
            0.8,
            NOW + 1,
        )
        .unwrap();
        assert_ne!(
            res.entity_id, caroline_id,
            "Mel must not merge onto Caroline"
        );
        assert_eq!(res.tier, ResolutionTier::Created);
        wtxn.commit().unwrap();
    }

    #[test]
    fn retroactive_nickname_then_full_name_unifies() {
        // Ordering mirror of the diminutive tier: the NICKNAME is minted first
        // ("Mel"), then the FULLER name arrives ("Melanie"). Tier 3a'' can't
        // fire (no full name existed when "Mel" was created); the retroactive
        // tier must fold "Melanie" onto the pre-existing "Mel" node so the two
        // don't fragment.
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        let mel_id = {
            let wtxn = d.write_txn().unwrap();
            let res = resolve_or_create(
                &wtxn,
                &mctx(&tkeys()),
                test_scope(),
                "Mel",
                "brain:Person",
                0.8,
                NOW,
            )
            .unwrap();
            assert_eq!(res.tier, ResolutionTier::Created);
            wtxn.commit().unwrap();
            res.entity_id
        };
        let wtxn = d.write_txn().unwrap();
        let res = resolve_or_create(
            &wtxn,
            &mctx(&tkeys()),
            test_scope(),
            "Melanie",
            "brain:Person",
            0.8,
            NOW + 1,
        )
        .unwrap();
        assert_eq!(
            res.entity_id, mel_id,
            "Melanie should retroactively absorb the earlier Mel node"
        );
        assert_eq!(res.tier, ResolutionTier::Alias);
        wtxn.commit().unwrap();
        // "Melanie" is now an alias of the unified node → re-resolve hits tier 2.
        let rtxn = d.read_txn().unwrap();
        let got = entity_get(&rtxn, &tkeys(), mel_id).unwrap().unwrap();
        assert!(
            got.aliases.iter().any(|a| a == "Melanie"),
            "retroactive merge should alias the fuller surface; got {:?}",
            got.aliases
        );
    }

    #[test]
    fn retroactive_nickname_ambiguous_second_fuller_not_merged() {
        // "Mel" created, then "Melanie" folds onto it. A LATER, equally-valid
        // fuller "Melissa" must NOT also fold in — that would put two distinct
        // people behind one nickname. The freeze guard keeps them apart: the
        // first fuller claims the nickname; distinct later fullers stay their
        // own node.
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        let mel_id = {
            let wtxn = d.write_txn().unwrap();
            let res = resolve_or_create(
                &wtxn,
                &mctx(&tkeys()),
                test_scope(),
                "Mel",
                "brain:Person",
                0.8,
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
            res.entity_id
        };
        let melanie_id = {
            let wtxn = d.write_txn().unwrap();
            let res = resolve_or_create(
                &wtxn,
                &mctx(&tkeys()),
                test_scope(),
                "Melanie",
                "brain:Person",
                0.8,
                NOW + 1,
            )
            .unwrap();
            assert_eq!(res.entity_id, mel_id, "Melanie claims the Mel nickname");
            wtxn.commit().unwrap();
            res.entity_id
        };
        let wtxn = d.write_txn().unwrap();
        let melissa = resolve_or_create(
            &wtxn,
            &mctx(&tkeys()),
            test_scope(),
            "Melissa",
            "brain:Person",
            0.8,
            NOW + 2,
        )
        .unwrap();
        assert_eq!(
            melissa.tier,
            ResolutionTier::Created,
            "second fuller must not fold into an already-claimed nickname"
        );
        assert_ne!(
            melissa.entity_id, melanie_id,
            "Melissa and Melanie are distinct people, must not share a node"
        );
        wtxn.commit().unwrap();
    }

    #[test]
    fn retroactive_two_prefix_nicknames_do_not_merge() {
        // Two single-token nicknames both prefix the new name ("mel" AND
        // "mela" both prefix "melanie"). Which one owns "Melanie" is
        // ambiguous, so the retroactive tier abstains and mints.
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        // Seed the two nicknames directly: resolving "Mela" after "Mel" would
        // itself fold them together, so plant them as distinct nodes to set up
        // the two-candidate ambiguity the tier must decline.
        for nick in ["Mel", "Mela"] {
            let e = brain_core::Entity::new_active(
                EntityId::new(),
                EntityType::PERSON_ID,
                nick.into(),
                normalize_name(nick),
                NOW,
            );
            let wtxn = d.write_txn().unwrap();
            brain_metadata::entity::ops::entity_put_named(
                &wtxn,
                &tkeys(),
                test_scope(),
                &e,
                Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
                brain_core::SessionId::DEFAULT,
                brain_core::MemoryId::from_raw(1),
                1,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        let wtxn = d.write_txn().unwrap();
        let res = resolve_or_create(
            &wtxn,
            &mctx(&tkeys()),
            test_scope(),
            "Melanie",
            "brain:Person",
            0.8,
            NOW + 1,
        )
        .unwrap();
        assert_eq!(
            res.tier,
            ResolutionTier::Created,
            "two candidate nicknames is ambiguous; must not guess"
        );
        wtxn.commit().unwrap();
    }

    #[test]
    fn retroactive_never_merges_multi_token_full_name() {
        // A pre-existing MULTI-token full name ("Mel Gibson") shares its first
        // token with the newcomer "Melanie" but is a real full name, not a
        // bare nickname. The single-token guard keeps them distinct — the
        // retroactive tier only absorbs bare nicknames.
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        let gibson_id = {
            let wtxn = d.write_txn().unwrap();
            let res = resolve_or_create(
                &wtxn,
                &mctx(&tkeys()),
                test_scope(),
                "Mel Gibson",
                "brain:Person",
                0.8,
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
            res.entity_id
        };
        let wtxn = d.write_txn().unwrap();
        let res = resolve_or_create(
            &wtxn,
            &mctx(&tkeys()),
            test_scope(),
            "Melanie",
            "brain:Person",
            0.8,
            NOW + 1,
        )
        .unwrap();
        assert_ne!(
            res.entity_id, gibson_id,
            "Melanie must not absorb the multi-token full name Mel Gibson"
        );
        assert_eq!(res.tier, ResolutionTier::Created);
        wtxn.commit().unwrap();
    }

    #[test]
    fn retroactive_never_merges_two_distinct_full_first_names() {
        // Two distinct single-token full names that merely share a stem
        // ("Melanie" and "Melissa", neither a prefix of the other) must never
        // collapse via the retroactive tier.
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        let melanie_id = {
            let wtxn = d.write_txn().unwrap();
            let res = resolve_or_create(
                &wtxn,
                &mctx(&tkeys()),
                test_scope(),
                "Melanie",
                "brain:Person",
                0.8,
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
            res.entity_id
        };
        let wtxn = d.write_txn().unwrap();
        let res = resolve_or_create(
            &wtxn,
            &mctx(&tkeys()),
            test_scope(),
            "Melissa",
            "brain:Person",
            0.8,
            NOW + 1,
        )
        .unwrap();
        assert_ne!(
            res.entity_id, melanie_id,
            "Melissa and Melanie share a stem but neither is a prefix of the other"
        );
        assert_eq!(res.tier, ResolutionTier::Created);
        wtxn.commit().unwrap();
    }

    #[test]
    fn greeting_prefixed_surface_resolves_to_existing_person() {
        // "Hey Mel" must strip the vocative and resolve to the existing "Mel"
        // entity (tier-1 exact after the strip), not mint a "Hey Mel" node.
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        let mel = brain_core::Entity::new_active(
            EntityId::new(),
            EntityType::PERSON_ID,
            "Mel".into(),
            normalize_name("Mel"),
            NOW,
        );
        let mel_id = mel.id;
        {
            let wtxn = d.write_txn().unwrap();
            brain_metadata::entity::ops::entity_put_named(
                &wtxn,
                &tkeys(),
                test_scope(),
                &mel,
                Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
                brain_core::SessionId::DEFAULT,
                brain_core::MemoryId::from_raw(1),
                1,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        for surface in ["Hey Mel", "Thanks Mel", "Yeah Mel", "Wow Mel"] {
            let wtxn = d.write_txn().unwrap();
            let res = resolve_or_create(
                &wtxn,
                &mctx(&tkeys()),
                test_scope(),
                surface,
                "brain:Person",
                0.8,
                NOW + 1,
            )
            .unwrap();
            assert_eq!(res.entity_id, mel_id, "{surface} should resolve to Mel");
            assert_eq!(res.tier, ResolutionTier::Exact);
            wtxn.commit().unwrap();
        }
    }

    #[test]
    fn greeting_strip_is_person_gated() {
        // A non-Person surface keeps its leading word: the company "Hello
        // Fresh" must not be mangled into "Fresh". Resolve under a non-Person
        // type and confirm the created canonical name is intact.
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        let wtxn = d.write_txn().unwrap();
        let res = resolve_or_create(
            &wtxn,
            &mctx(&tkeys()),
            test_scope(),
            "Hello Fresh",
            "brain:Organization",
            0.8,
            NOW,
        )
        .unwrap();
        assert_eq!(res.tier, ResolutionTier::Created);
        wtxn.commit().unwrap();
        let rtxn = d.read_txn().unwrap();
        let got = entity_get(&rtxn, &tkeys(), res.entity_id).unwrap().unwrap();
        assert_eq!(got.canonical_name.as_deref(), Some("Hello Fresh"));
    }

    // ----- Pure-logic surface normalization -------------------------------

    #[test]
    fn strip_leading_vocative_removes_greetings() {
        assert_eq!(strip_leading_vocative("Hey Mel").as_deref(), Some("Mel"));
        assert_eq!(strip_leading_vocative("Thanks Mel").as_deref(), Some("Mel"));
        assert_eq!(strip_leading_vocative("Yeah Mel").as_deref(), Some("Mel"));
        assert_eq!(strip_leading_vocative("Wow Mel").as_deref(), Some("Mel"));
        assert_eq!(strip_leading_vocative("Hey, Mel").as_deref(), Some("Mel"));
        assert_eq!(strip_leading_vocative("oh hey Mel").as_deref(), Some("Mel"));
        assert_eq!(
            strip_leading_vocative("thank you Mel").as_deref(),
            Some("Mel"),
        );
        // Multi-token names survive the strip whole.
        assert_eq!(
            strip_leading_vocative("Hey Mary Jane").as_deref(),
            Some("Mary Jane"),
        );
    }

    #[test]
    fn strip_leading_vocative_leaves_plain_names_untouched() {
        // No leading greeting → None (caller keeps the original surface).
        assert_eq!(strip_leading_vocative("Mel"), None);
        assert_eq!(strip_leading_vocative("Melanie Cross"), None);
        // A bare greeting with no trailing name is not reduced to empty.
        assert_eq!(strip_leading_vocative("Hey"), None);
        assert_eq!(strip_leading_vocative("thank you"), None);
    }

    #[test]
    fn is_temporal_expression_surface_rejects_relative_dates() {
        for t in [
            "Last Friday",
            "last fri",
            "Next Monday",
            "this weekend",
            "next week",
            "yesterday",
            "Today",
            "tomorrow",
            "3 days ago",
            "in 2 weeks",
            "2020-01-15",
            // Full calendar dates: the forms that must not slip through and
            // become orphan Event-typed entity nodes.
            "January 2026",
            "january 2026",
            "Jan 2026",
            "January 5, 2026",
            "January 5 2026",
            "5 January 2026",
            "8 May, 2023",
            "2026",
            "  January 2026  ",
        ] {
            assert!(
                is_temporal_expression_surface(t),
                "{t} should be a temporal expression"
            );
        }
    }

    #[test]
    fn is_temporal_expression_surface_keeps_names() {
        // Bare weekday / month names can be people — never reject them; and
        // real names are obviously not temporal.
        for t in [
            "Friday",
            "Sun",
            "May",
            "June",
            // A bare month name stays eligible: it can be a person or a
            // product. Only a month paired with a year is a date.
            "January",
            "Jan",
            "Melanie",
            "Mel",
            "Last Name",
            "next door",
        ] {
            assert!(
                !is_temporal_expression_surface(t),
                "{t} must not be treated as temporal"
            );
        }
    }

    #[test]
    fn is_temporal_expression_surface_does_not_over_match_names_containing_dates() {
        // The date recognizers are whole-surface anchored, so a year or month
        // merely embedded in a longer name is not a date — these are genuine
        // entities and must survive the guard.
        for t in [
            "Room 2026",
            "Project 2026",
            "Apollo 1969",
            "2026 Roadmap",
            "Q1 2026",
            "Diego",
            "billing team",
            "Stripe",
            "May Fourth Movement",
            "January Jones",
        ] {
            assert!(
                !is_temporal_expression_surface(t),
                "{t} must not be treated as temporal"
            );
        }
    }

    #[test]
    fn tier_fuzzy_matches_close_surface_form_and_adds_alias() {
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        // Two entities to make the candidate set non-trivial.
        let target = brain_core::Entity::new_active(
            EntityId::new(),
            EntityType::PERSON_ID,
            "Priya Patel".into(),
            normalize_name("Priya Patel"),
            NOW,
        );
        let other = brain_core::Entity::new_active(
            EntityId::new(),
            EntityType::PERSON_ID,
            "Aleksandar Kovacevic".into(),
            normalize_name("Aleksandar Kovacevic"),
            NOW,
        );
        let target_id = target.id;
        {
            let wtxn = d.write_txn().unwrap();
            brain_metadata::entity::ops::entity_put_named(
                &wtxn,
                &tkeys(),
                test_scope(),
                &target,
                Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
                brain_core::SessionId::DEFAULT,
                brain_core::MemoryId::from_raw(1),
                1,
            )
            .unwrap();
            brain_metadata::entity::ops::entity_put_named(
                &wtxn,
                &tkeys(),
                test_scope(),
                &other,
                Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
                brain_core::SessionId::DEFAULT,
                brain_core::MemoryId::from_raw(1),
                1,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        // Tier-3 fuzzy: typo'd surface form should resolve to target.
        let wtxn = d.write_txn().unwrap();
        let res = resolve_or_create(
            &wtxn,
            &mctx(&tkeys()),
            test_scope(),
            "Priya  Patel",
            "brain:Person",
            0.8,
            NOW + 1,
        )
        .unwrap();
        // "priya  patel" normalises to "priya patel" → tier-1 hit.
        assert_eq!(res.entity_id, target_id);
        assert_eq!(res.tier, ResolutionTier::Exact);
        wtxn.commit().unwrap();

        // Now a true fuzzy match — a partial name share.
        let wtxn = d.write_txn().unwrap();
        let res = resolve_or_create(
            &wtxn,
            &mctx(&tkeys()),
            test_scope(),
            "Priya Patell",
            "brain:Person",
            0.8,
            NOW + 2,
        )
        .unwrap();
        assert_eq!(res.entity_id, target_id);
        // First fuzzy hit promotes via alias index. Re-resolve picks
        // tier-2 next time.
        assert_eq!(res.tier, ResolutionTier::Alias);
        wtxn.commit().unwrap();

        // Verify the alias was actually written.
        let rtxn = d.read_txn().unwrap();
        let got = entity_get(&rtxn, &tkeys(), target_id).unwrap().unwrap();
        assert!(
            got.aliases.iter().any(|a| a == "Priya Patell"),
            "tier-3 should add the surface form as an alias; got {:?}",
            got.aliases
        );
    }

    /// Index `n` ids under the trigrams of `name` (index rows only, no
    /// entity rows). Every id sorts after any minted UUIDv7 id.
    fn seed_trigram_rows(d: &MetadataDb, n: usize, name: &str) {
        use brain_metadata::entity::trigram::index_entity_trigrams;
        let tgs = trigrams::extract_trigrams(name);
        let wtxn = d.write_txn().unwrap();
        for i in 0..n as u64 {
            let mut bytes = [0xFF; 16];
            bytes[8..].copy_from_slice(&i.to_be_bytes());
            let id = EntityId::from(bytes);
            index_entity_trigrams(&wtxn, test_scope(), EntityType::PERSON_ID, id, &tgs).unwrap();
        }
        wtxn.commit().unwrap();
    }

    #[test]
    fn trigram_tier_index_reads_do_not_grow_with_the_space() {
        let query = "priya";
        let q = trigrams::extract_trigrams(query).len();
        let per_trigram = TrigramBounds::DEFAULT.postings_per_trigram();
        let mut reads = Vec::new();
        for n in [300, 3_000] {
            let dir = TempDir::new().unwrap();
            let d = db(&dir);
            seed_trigram_rows(&d, n, query);
            let wtxn = d.write_txn().unwrap();
            let found =
                trigram_candidates_wtxn(&wtxn, test_scope(), EntityType::PERSON_ID, query).unwrap();
            assert_eq!(
                found.stop_trigrams(),
                q,
                "n={n}: every trigram is past the cap"
            );
            assert!(found.candidates().is_empty());
            reads.push(found.postings_read());
            // The full gauntlet over the same space still resolves, minting.
            let res = resolve_or_create(
                &wtxn,
                &mctx(&tkeys()),
                test_scope(),
                "Priya",
                "brain:Person",
                0.8,
                NOW,
            )
            .unwrap();
            assert_eq!(res.tier, ResolutionTier::Created);
        }
        assert_eq!(
            reads[0], reads[1],
            "index reads must not grow with data held"
        );
        assert_eq!(reads[0], q * (per_trigram + 1));
    }

    #[test]
    fn capped_trigram_search_abstains_from_exactly_one_tiers() {
        // "Niraj Georgian" is the only live entity whose tokens contain
        // "niraj", but more index rows qualify than the candidate cap keeps,
        // so the set cannot prove it is the only one: mint, never merge.
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        let full_id = {
            let wtxn = d.write_txn().unwrap();
            let id = named_person(&wtxn, &mctx(&tkeys()), "Niraj Georgian");
            wtxn.commit().unwrap();
            id
        };
        seed_trigram_rows(&d, TrigramBounds::DEFAULT.candidates(), "niraj");
        let wtxn = d.write_txn().unwrap();
        let found =
            trigram_candidates_wtxn(&wtxn, test_scope(), EntityType::PERSON_ID, "niraj").unwrap();
        assert!(found.truncated());
        assert!(found.candidates().iter().any(|(id, _)| *id == full_id));
        let res = resolve_or_create(
            &wtxn,
            &mctx(&tkeys()),
            test_scope(),
            "Niraj",
            "brain:Person",
            0.8,
            NOW + 1,
        )
        .unwrap();
        assert_eq!(res.tier, ResolutionTier::Created);
        assert_ne!(res.entity_id, full_id);
    }

    #[test]
    fn tier_create_mints_new_entity_when_no_match() {
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        let wtxn = d.write_txn().unwrap();
        let res = resolve_or_create(
            &wtxn,
            &mctx(&tkeys()),
            test_scope(),
            "Brand New Name",
            "brain:Person",
            0.5,
            NOW,
        )
        .unwrap();
        assert_eq!(res.tier, ResolutionTier::Created);
        wtxn.commit().unwrap();
        let rtxn = d.read_txn().unwrap();
        let got = entity_get(&rtxn, &tkeys(), res.entity_id).unwrap().unwrap();
        assert_eq!(got.canonical_name.as_deref(), Some("Brand New Name"));
        assert_eq!(got.entity_type, EntityType::PERSON_ID);
        // A second resolve on the same surface form should hit tier 1
        // (deterministic re-resolve).
        let wtxn = d.write_txn().unwrap();
        let res2 = resolve_or_create(
            &wtxn,
            &mctx(&tkeys()),
            test_scope(),
            "Brand New Name",
            "brain:Person",
            0.5,
            NOW + 1,
        )
        .unwrap();
        assert_eq!(res2.entity_id, res.entity_id);
        assert_eq!(res2.tier, ResolutionTier::Exact);
        wtxn.commit().unwrap();
    }

    #[test]
    fn cross_type_exact_reuses_existing_entity_under_different_type() {
        // The pattern and LLM extractor tiers routinely assign DIFFERENT type
        // ids to the same referent: "The Atlas" (determiner-stripped to the
        // normalized key "atlas") under one type and "Atlas" under another.
        // Without cross-type reuse these fragment into two nodes and split the
        // entity's relations across them, silently breaking multi-hop traversal.
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        // First mention mints under Concept; determiner-strip → key "atlas".
        let wtxn = d.write_txn().unwrap();
        let first = resolve_or_create(
            &wtxn,
            &mctx(&tkeys()),
            test_scope(),
            "The Atlas",
            "brain:Concept",
            0.9,
            NOW,
        )
        .unwrap();
        assert_eq!(first.tier, ResolutionTier::Created);
        wtxn.commit().unwrap();
        // Second mention, DIFFERENT type hint, bare form → must reuse, not mint.
        let wtxn = d.write_txn().unwrap();
        let second = resolve_or_create(
            &wtxn,
            &mctx(&tkeys()),
            test_scope(),
            "Atlas",
            "brain:Person",
            0.9,
            NOW + 1,
        )
        .unwrap();
        assert_eq!(
            second.entity_id, first.entity_id,
            "cross-type exact name match must reuse the existing node, not fragment"
        );
        assert_eq!(second.tier, ResolutionTier::Exact);
        wtxn.commit().unwrap();
    }

    #[test]
    fn declarable_type_name_matches_the_dsl_identifier_rule() {
        // `identifier = ASCII_ALPHA ~ (ASCII_ALPHANUMERIC | "_")*`
        // A sentinel word as a FRAGMENT is fine — only the whole name is a
        // placeholder.
        // Any word a domain uses is a legitimate type name. This asks only
        // whether the SCHEMA LANGUAGE could write the name, never which
        // words mean something: `Object` names a real kind in astronomy and
        // `Type` one in typography. A denylist of English words would
        // refuse both, and would cover no other language at all.
        for ok in [
            "Person",
            "Cultivar",
            "Alloy_Spec",
            "Tier2",
            "A",
            "Object",
            "Type",
            "Entity",
            "Thing",
            "Typeface",
        ] {
            assert!(is_declarable_type_name(ok), "{ok} is declarable");
        }
        for bad in [
            "",          // an empty qname falls through `qname_to_type_name`
            "some-kind", // hyphen: legal in prose, not in the DSL
            "2Fast",     // must not start with a digit
            "my type",   // whitespace
            "Kind!",     // punctuation
            "_private",  // must start with a letter
        ] {
            assert!(!is_declarable_type_name(bad), "{bad:?} is not declarable");
        }
    }

    /// An extractor proposing a type the DSL could not declare must not
    /// mint a registry row for it.
    ///
    /// The shape that shipped: a qname of `"acme:"` (or an empty one) made
    /// `qname_to_type_name` return `""`, which was interned as a real type,
    /// and a Person landed under a nameless row no schema upload could ever
    /// name, drop or override.
    #[test]
    fn an_undeclarable_type_falls_back_instead_of_coining_a_row() {
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        for (case, qname) in [
            ("trailing colon", "acme:"),
            ("empty qname", ""),
            ("hyphenated", "acme:api-gateway"),
        ] {
            let wtxn = d.write_txn().unwrap();
            let r = resolve_or_create(&wtxn, &mctx(&tkeys()), test_scope(), case, qname, 0.9, NOW)
                .unwrap();
            // The entity survives — losing the mention would be the worse
            // trade, and the caller propagates with `?`.
            let got = brain_metadata::entity_get_inside_wtxn(&wtxn, &tkeys(), r.entity_id)
                .unwrap()
                .expect("the mention is still stored");
            let name = brain_metadata::entity_type_name_by_id(&wtxn, got.entity_type)
                .unwrap()
                .expect("its type has a name");
            assert_eq!(
                name, "Concept",
                "{case}: must fall back to the generic built-in"
            );
            assert!(
                is_declarable_type_name(&name),
                "{case}: whatever it landed on must be promotable"
            );
            wtxn.commit().unwrap();
        }
    }

    /// A well-formed coined type is still coined — the guard narrows junk,
    /// it does not disable auto-discovery.
    #[test]
    fn a_declarable_coined_type_is_still_interned() {
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        let wtxn = d.write_txn().unwrap();
        let r = resolve_or_create(
            &wtxn,
            &mctx(&tkeys()),
            test_scope(),
            "api-gateway",
            "acme:Service",
            0.9,
            NOW,
        )
        .unwrap();
        let got = brain_metadata::entity_get_inside_wtxn(&wtxn, &tkeys(), r.entity_id)
            .unwrap()
            .unwrap();
        let name = brain_metadata::entity_type_name_by_id(&wtxn, got.entity_type)
            .unwrap()
            .unwrap();
        assert_eq!(name, "Service", "a declarable type is coined as asked");
        wtxn.commit().unwrap();
    }

    #[test]
    fn cross_type_exact_declines_on_homograph_ambiguity() {
        // A normalized name shared by two DIFFERENT-typed entities is a genuine
        // homograph ("Apple" the company vs the fruit). Cross-type reuse must
        // NOT pick one arbitrarily — with >1 match it falls through to mint a
        // distinct entity.
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        // Mint "Apple" as an Organization (registers the Organization type).
        let wtxn = d.write_txn().unwrap();
        let org = resolve_or_create(
            &wtxn,
            &mctx(&tkeys()),
            test_scope(),
            "Apple",
            "brain:Organization",
            0.9,
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();
        // Seed a second "apple" under the (already-registered) Person type.
        let person_apple = brain_core::Entity::new_active(
            EntityId::new(),
            EntityType::PERSON_ID,
            "Apple".into(),
            normalize_name("Apple"),
            NOW,
        );
        let person_id = person_apple.id;
        let wtxn = d.write_txn().unwrap();
        brain_metadata::entity::ops::entity_put_named(
            &wtxn,
            &tkeys(),
            test_scope(),
            &person_apple,
            Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            brain_core::SessionId::DEFAULT,
            brain_core::MemoryId::from_raw(1),
            1,
        )
        .unwrap();
        wtxn.commit().unwrap();
        // Now resolve "Apple" under a THIRD type: two cross-type matches exist
        // → ambiguous → mint a fresh entity rather than conflate them.
        let wtxn = d.write_txn().unwrap();
        let res = resolve_or_create(
            &wtxn,
            &mctx(&tkeys()),
            test_scope(),
            "Apple",
            "brain:Event",
            0.9,
            NOW + 1,
        )
        .unwrap();
        assert!(
            res.entity_id != org.entity_id && res.entity_id != person_id,
            "ambiguous cross-type homograph must not be reused"
        );
        assert_eq!(res.tier, ResolutionTier::Created);
        wtxn.commit().unwrap();
    }

    #[test]
    fn empty_surface_form_is_rejected() {
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        let wtxn = d.write_txn().unwrap();
        let err = resolve_or_create(
            &wtxn,
            &mctx(&tkeys()),
            test_scope(),
            "   ",
            "brain:Person",
            0.5,
            NOW,
        )
        .expect_err("empty");
        assert!(matches!(err, ResolverError::EmptyNormalizedName));
    }

    #[test]
    fn unknown_entity_type_qname_is_interned_on_demand() {
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        let wtxn = d.write_txn().unwrap();
        let res = resolve_or_create(
            &wtxn,
            &mctx(&tkeys()),
            test_scope(),
            "Acme Corp",
            "brain:Organization",
            0.7,
            NOW,
        )
        .unwrap();
        assert_eq!(res.tier, ResolutionTier::Created);
        wtxn.commit().unwrap();
        // The new type lives in the registry now.
        let d = d;
        let wtxn = d.write_txn().unwrap();
        let def = entity_type_lookup(
            &wtxn,
            brain_metadata::TypeScope::base(brain_core::NamespaceId::SYSTEM.raw()),
            "Organization",
        )
        .unwrap();
        assert!(def.is_some());
        wtxn.commit().unwrap();
    }

    // ----- Tier 3 embedding -----------------------------------------------

    use brain_index::entity_hnsw::EntityHnswParams;
    use std::collections::HashMap;
    use std::sync::Mutex as StdMutex;

    /// Deterministic embedder driven by a `name → vector` table.
    /// Surface forms not in the table return a unit-axis vector that
    /// is far from every fixture (axis chosen via blake3 hash) so the
    /// "below threshold" branch is reproducible.
    struct ScriptedEmbedder {
        table: StdMutex<HashMap<String, [f32; VECTOR_DIM]>>,
    }

    impl ScriptedEmbedder {
        fn new() -> Self {
            Self {
                table: StdMutex::new(HashMap::new()),
            }
        }

        fn set(&self, key: &str, v: [f32; VECTOR_DIM]) {
            self.table.lock().unwrap().insert(key.to_string(), v);
        }
    }

    impl Dispatcher for ScriptedEmbedder {
        fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async move {
                if let Some(v) = self.table.lock().unwrap().get(text).copied() {
                    return Ok(v);
                }
                // Fallback: deterministic far vector keyed off the text
                // hash. Distinct keys land on distinct axes so they're
                // orthogonal (cosine = 0) to the fixture vectors.
                let h = blake3::hash(text.as_bytes());
                let axis = (u32::from_le_bytes([
                    h.as_bytes()[0],
                    h.as_bytes()[1],
                    h.as_bytes()[2],
                    h.as_bytes()[3],
                ]) as usize
                    % (VECTOR_DIM - 32))
                    + 32;
                let mut v = [0.0_f32; VECTOR_DIM];
                v[axis] = 1.0;
                Ok(v)
            })
        }

        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async move {
                let mut out = Vec::with_capacity(texts.len());
                for t in texts {
                    out.push(self.embed(t).await?);
                }
                Ok(out)
            })
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn fingerprint(&self) -> [u8; 16] {
            [0x77; 16]
        }
    }

    /// Build a sparse unit vector that is mostly along axis `peak` plus
    /// a small share at `co`. Lets tests stage two surface forms with
    /// a chosen cosine between them.
    fn shared_axis(peak: usize, co: usize, peak_w: f32, co_w: f32) -> [f32; VECTOR_DIM] {
        let mut v = [0.0_f32; VECTOR_DIM];
        v[peak] = peak_w;
        v[co] = co_w;
        // L2-normalise so cosine ≈ dot.
        let norm = (peak_w * peak_w + co_w * co_w).sqrt();
        if norm > 0.0 {
            v[peak] /= norm;
            v[co] /= norm;
        }
        v
    }

    fn fresh_hnsw() -> Arc<RwLock<EntityHnswIndex>> {
        Arc::new(RwLock::new(
            EntityHnswIndex::new(EntityHnswParams::default_v1()).unwrap(),
        ))
    }

    fn deps(embedder: Arc<ScriptedEmbedder>, hnsw: Arc<RwLock<EntityHnswIndex>>) -> EmbeddingDeps {
        EmbeddingDeps {
            hnsw,
            embedder: embedder as Arc<dyn Dispatcher>,
            embed_threshold: EMBED_RESOLVE_THRESHOLD,
        }
    }

    /// Resolve with the embedding tier wired and publish whatever tier-4
    /// staged, mirroring the production `commit()`-then-flush sequence
    /// (these tests commit on the next line and never roll back, so the
    /// flush is ordered with the commit either way).
    fn resolve_and_publish(
        wtxn: &WriteTransaction,
        scope: RowScope,
        surface_form: &str,
        entity_type_qname: &str,
        confidence: f32,
        now_unix_nanos: u64,
        embed_deps: Option<&EmbeddingDeps>,
    ) -> Result<Resolution, ResolverError> {
        let mut staged = StagedEntityVectors::new();
        let res = resolve_or_create_with_deps(
            wtxn,
            &mctx(&tkeys()),
            scope,
            surface_form,
            entity_type_qname,
            confidence,
            now_unix_nanos,
            embed_deps,
            &mut staged,
            &mut Disambiguation::Off,
        );
        if let Some(deps) = embed_deps {
            staged.flush_into_hnsw(deps);
        }
        res
    }

    /// Stage an entity in redb + the HNSW with a chosen embedding.
    fn seed_entity(
        d: &mut MetadataDb,
        hnsw: &Arc<RwLock<EntityHnswIndex>>,
        type_id: EntityTypeId,
        canonical: &str,
        vector: [f32; VECTOR_DIM],
    ) -> EntityId {
        let id = EntityId::new();
        let ent = brain_core::Entity::new_active(
            id,
            type_id,
            canonical.into(),
            normalize_name(canonical),
            NOW,
        );
        let wtxn = d.write_txn().unwrap();
        brain_metadata::entity::ops::entity_put_named(
            &wtxn,
            &tkeys(),
            test_scope(),
            &ent,
            Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            brain_core::SessionId::DEFAULT,
            brain_core::MemoryId::from_raw(1),
            1,
        )
        .unwrap();
        wtxn.commit().unwrap();
        hnsw.write().insert(id, &vector).unwrap();
        id
    }

    #[test]
    fn tier_embedding_resolves_near_paraphrase() {
        // "Stripe Inc." sits at a dominant peak; "Stripe Payments"
        // shares ~85 % of that peak with a sliver elsewhere — cosine
        // ≈ 0.85, well above the 0.78 default threshold.
        let stripe_inc_v = shared_axis(10, 11, 1.0, 0.0);
        let stripe_payments_v = shared_axis(10, 11, 0.95, 0.31);

        let embedder = Arc::new(ScriptedEmbedder::new());
        embedder.set("Stripe Payments", stripe_payments_v);

        let dir = TempDir::new().unwrap();
        let mut d = db(&dir);
        let hnsw = fresh_hnsw();
        let target_id = seed_entity(
            &mut d,
            &hnsw,
            brain_core::EntityType::PERSON_ID,
            "Stripe Inc.",
            stripe_inc_v,
        );

        let deps = deps(embedder, hnsw);
        let wtxn = d.write_txn().unwrap();
        let res = resolve_and_publish(
            &wtxn,
            test_scope(),
            "Stripe Payments",
            "brain:Person",
            0.9,
            NOW + 1,
            Some(&deps),
        )
        .unwrap();
        wtxn.commit().unwrap();

        assert_eq!(res.entity_id, target_id);
        assert_eq!(res.tier, ResolutionTier::Embedding);

        // Alias was added — next resolve hits tier-2 directly.
        let rtxn = d.read_txn().unwrap();
        let got = entity_get(&rtxn, &tkeys(), target_id).unwrap().unwrap();
        assert!(
            got.aliases.iter().any(|a| a == "Stripe Payments"),
            "tier-3 should add the surface form as an alias; got {:?}",
            got.aliases,
        );
    }

    #[test]
    fn tier_embedding_below_threshold_falls_through() {
        // Two unrelated vectors → cosine ≈ 0, well below 0.78. The
        // resolver must create a fresh entity instead of returning
        // the seed.
        let stripe_v = shared_axis(10, 11, 1.0, 0.0);
        let bitcoin_v = shared_axis(200, 201, 1.0, 0.0);

        let embedder = Arc::new(ScriptedEmbedder::new());
        embedder.set("Bitcoin", bitcoin_v);

        let dir = TempDir::new().unwrap();
        let mut d = db(&dir);
        let hnsw = fresh_hnsw();
        let seed_id = seed_entity(
            &mut d,
            &hnsw,
            brain_core::EntityType::PERSON_ID,
            "Stripe Inc.",
            stripe_v,
        );

        let deps = deps(embedder, hnsw.clone());
        let wtxn = d.write_txn().unwrap();
        let res = resolve_and_publish(
            &wtxn,
            test_scope(),
            "Bitcoin",
            "brain:Person",
            0.9,
            NOW + 1,
            Some(&deps),
        )
        .unwrap();
        wtxn.commit().unwrap();

        assert_eq!(res.tier, ResolutionTier::Created);
        assert_ne!(res.entity_id, seed_id);

        // Tier-4 also populates the HNSW so the next paraphrase of
        // "Bitcoin" can resolve via tier-3b.
        assert!(hnsw.read().contains(res.entity_id));
    }

    #[test]
    fn tier_embedding_respects_entity_type() {
        // A Person and an Organization share the SAME embedding peak, so
        // the HNSW returns both at the top. The embedding tier's type
        // filter must drop the Organization candidate before the
        // threshold check, resolving to the Person.
        //
        // The query is a paraphrase that surface-matches neither seeded
        // name (shares only the leading token, like "Stripe Payments" vs
        // "Stripe Inc." in `tier_embedding_resolves_near_paraphrase`), so
        // the exact / alias / partial-name tiers all miss and tier-3
        // (embedding) is the one under test. ("Wong" alone would be a
        // partial-name subset of both seeded names and resolve earlier.)
        let shared_v = shared_axis(42, 43, 1.0, 0.0);
        // Slightly off-axis for the Org so the HNSW orders the Person
        // higher when the query vector matches the Person exactly — but
        // this test is really about the type filter rejecting the
        // wrong-type top hit.
        let org_v = shared_axis(42, 43, 0.999, 0.045);

        let embedder = Arc::new(ScriptedEmbedder::new());
        embedder.set("Wong Group", shared_v);

        let dir = TempDir::new().unwrap();
        let mut d = db(&dir);
        let hnsw = fresh_hnsw();

        // Intern an Organization type so we can seed a cross-type entity.
        let org_type_id = {
            let wtxn = d.write_txn().unwrap();
            let id = entity_type_intern(
                &wtxn,
                brain_metadata::TypeScope::base(brain_core::NamespaceId::SYSTEM.raw()),
                "Organization",
                Vec::new(),
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
            id
        };

        let wong_person_id = seed_entity(
            &mut d,
            &hnsw,
            brain_core::EntityType::PERSON_ID,
            "Wong Industries",
            shared_v,
        );
        let _org_id = seed_entity(&mut d, &hnsw, org_type_id, "Wong Holdings", org_v);

        let deps = deps(embedder, hnsw);
        let wtxn = d.write_txn().unwrap();
        let res = resolve_and_publish(
            &wtxn,
            test_scope(),
            "Wong Group",
            "brain:Person",
            0.9,
            NOW + 1,
            Some(&deps),
        )
        .unwrap();
        wtxn.commit().unwrap();

        assert_eq!(res.entity_id, wong_person_id);
        assert_eq!(res.tier, ResolutionTier::Embedding);
    }

    #[test]
    fn tier_create_populates_entity_hnsw() {
        // When tier-4 fires with embed_deps, the resolver embeds the
        // canonical_name and inserts into the HNSW so the next
        // paraphrase resolve can hit tier-3b instead of minting again.
        let canonical_v = shared_axis(77, 78, 1.0, 0.0);
        let paraphrase_v = shared_axis(77, 78, 0.95, 0.31);

        let embedder = Arc::new(ScriptedEmbedder::new());
        embedder.set("Brand New Co", canonical_v);
        embedder.set("Brand New Company", paraphrase_v);

        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        let hnsw = fresh_hnsw();

        let deps = deps(embedder, hnsw.clone());
        let wtxn = d.write_txn().unwrap();
        let r1 = resolve_and_publish(
            &wtxn,
            test_scope(),
            "Brand New Co",
            "brain:Person",
            0.9,
            NOW,
            Some(&deps),
        )
        .unwrap();
        wtxn.commit().unwrap();
        assert_eq!(r1.tier, ResolutionTier::Created);
        assert!(hnsw.read().contains(r1.entity_id));

        // Second resolve with a paraphrase hits tier-3b.
        let wtxn = d.write_txn().unwrap();
        let r2 = resolve_and_publish(
            &wtxn,
            test_scope(),
            "Brand New Company",
            "brain:Person",
            0.9,
            NOW + 1,
            Some(&deps),
        )
        .unwrap();
        wtxn.commit().unwrap();
        assert_eq!(r2.entity_id, r1.entity_id);
        assert_eq!(r2.tier, ResolutionTier::Embedding);
    }

    #[test]
    fn tier_partial_match_enqueues_proposal() {
        // Cosine in the [0.7, 0.78) band: NOT auto-aliased; the
        // resolver creates a fresh entity AND enqueues a Pending
        // proposal flagging the close-but-not-confident candidate.
        let acme_v = shared_axis(50, 51, 1.0, 0.0);
        // Cosine with acme_v ≈ peak^2 = 0.75^2 + 0.661^2 * (0/0) … use a
        // sparse construction that gives a known cosine.
        // shared_axis L2-normalises (peak/sqrt(p^2+co^2), co/sqrt(...)),
        // so the cosine of two such vectors that share peak axis 50 and
        // differ in their co axis is the dot product = peak1*peak2 +
        // co1*co2 where each pair lies on the unit circle. With weights
        // (1.0, 0.0) and (0.75, 0.661) we get cosine ≈ 0.75.
        let acme_holdings_v = shared_axis(50, 51, 0.75, 0.661);

        let embedder = Arc::new(ScriptedEmbedder::new());
        embedder.set("Acme Holdings", acme_holdings_v);
        // Also stage the canonical name embedding for tier-4 self-insert.
        embedder.set("Acme Holdings", acme_holdings_v);

        let dir = TempDir::new().unwrap();
        let mut d = db(&dir);
        let hnsw = fresh_hnsw();
        let acme_id = seed_entity(
            &mut d,
            &hnsw,
            brain_core::EntityType::PERSON_ID,
            "Acme",
            acme_v,
        );

        let deps_holder = deps(embedder, hnsw.clone());
        let wtxn = d.write_txn().unwrap();
        let res = resolve_and_publish(
            &wtxn,
            test_scope(),
            "Acme Holdings",
            "brain:Person",
            0.9,
            NOW + 1,
            Some(&deps_holder),
        )
        .unwrap();
        wtxn.commit().unwrap();

        // Resolver MUST NOT have merged or aliased — fresh entity.
        assert_eq!(res.tier, ResolutionTier::Created);
        assert_ne!(res.entity_id, acme_id);

        // A Pending merge proposal points from the new entity to Acme.
        let rtxn = d.read_txn().unwrap();
        let pending = brain_metadata::entity::review::list_proposals_by_status(
            &rtxn,
            brain_metadata::tables::merge_review_queue::proposal_status::PENDING,
            16,
        )
        .unwrap();
        assert_eq!(pending.len(), 1, "exactly one Pending proposal");
        let proposal = &pending[0];
        assert_eq!(proposal.source_entity, res.entity_id.to_bytes());
        assert_eq!(proposal.candidate_entity, acme_id.to_bytes());
        assert!(
            proposal.confidence >= PARTIAL_MATCH_FLOOR
                && proposal.confidence < EMBED_RESOLVE_THRESHOLD,
            "confidence {} not in partial-match band",
            proposal.confidence,
        );
        assert_eq!(
            proposal.tier_that_proposed,
            brain_metadata::tables::merge_review_queue::proposal_tier::EMBEDDING,
        );
    }

    #[test]
    fn tier_embedding_skipped_when_deps_absent() {
        // Resolver compatibility: with `None` deps it never consults
        // the HNSW. Exercised by the existing `resolve_or_create`
        // entrypoint already, but pinned here as a regression guard
        // because the worker can momentarily run without deps wired
        // (test fixtures, substrate-only deployments).
        let dir = TempDir::new().unwrap();
        let d = db(&dir);
        let wtxn = d.write_txn().unwrap();
        let res = resolve_and_publish(&wtxn, test_scope(), "Solo", "brain:Person", 0.9, NOW, None)
            .unwrap();
        assert_eq!(res.tier, ResolutionTier::Created);
        wtxn.commit().unwrap();
    }

    // ----- Disambiguator helpers (pure-logic) -----------------------------

    #[test]
    fn parse_confirm_reply_accepts_canonical_forms() {
        assert_eq!(
            parse_confirm_reply("YES 0.92\n"),
            Some(SameEntityReply::Yes(0.92)),
        );
        assert_eq!(
            parse_confirm_reply("yes 0.5"),
            Some(SameEntityReply::Yes(0.5)),
        );
        assert_eq!(parse_confirm_reply("NO"), Some(SameEntityReply::No));
        assert_eq!(parse_confirm_reply("no\n"), Some(SameEntityReply::No));
        assert_eq!(
            parse_confirm_reply("UNCERTAIN"),
            Some(SameEntityReply::Uncertain),
        );
        assert_eq!(
            parse_confirm_reply("uncertain"),
            Some(SameEntityReply::Uncertain),
        );
    }

    #[test]
    fn parse_confirm_reply_rejects_out_of_range_confidence() {
        assert!(parse_confirm_reply("YES -0.1").is_none());
        assert!(parse_confirm_reply("YES 1.5").is_none());
    }

    #[test]
    fn parse_confirm_reply_rejects_garbage() {
        assert!(parse_confirm_reply("").is_none());
        assert!(parse_confirm_reply("MAYBE").is_none());
        assert!(parse_confirm_reply("YES").is_none());
        assert!(parse_confirm_reply("YES not-a-number").is_none());
    }

    #[test]
    fn build_confirm_user_prompt_renders_surface_form_and_aliases() {
        let view = LlmCandidateView {
            entity_id: EntityId::new(),
            canonical_name: "Priya Patel".into(),
            aliases: vec!["Priya".into()],
            entity_type_name: "Person".into(),
        };
        let out = build_confirm_user_prompt(&view, "Priya P.");
        assert!(out.contains("Surface form: Priya P."));
        assert!(out.contains("Canonical name: Priya Patel"));
        assert!(out.contains("Type: Person"));
        assert!(out.contains("Aliases: Priya"));
        assert!(out.contains("YES <confidence>"));
    }

    #[test]
    fn build_confirm_user_prompt_omits_alias_line_when_empty() {
        let view = LlmCandidateView {
            entity_id: EntityId::new(),
            canonical_name: "Solo".into(),
            aliases: vec![],
            entity_type_name: "Person".into(),
        };
        let out = build_confirm_user_prompt(&view, "solo");
        assert!(!out.contains("Aliases:"));
        assert!(out.contains("Canonical name: Solo"));
    }
}
