//! Stance classification and derived claims for the REASON executor.
//!
//! Two jobs, both read-only:
//!
//! 1. **Stance.** A `ByText` observation resolves its base set by ANN
//!    similarity, and similarity is not agreement: "the OAuth blocker is
//!    fixed" sits right next to "linear-sandbox is blocked by the OAuth
//!    login flow" in embedding space while saying the opposite. Every
//!    base hit counted as supporting evidence pins the aggregate
//!    confidence at `1.0` and lists the refutation as support.
//!    [`classify`] sorts each hit into supports / contradicts /
//!    undetermined / unrelated from (a) topical overlap with the
//!    observation and (b) the state polarity each text asserts (a
//!    blocked/failing state vs. a fixed/ready state). Recency then
//!    decides which side is stale: evidence older than the newest
//!    opposing evidence is damped by [`STALE_FACTOR`].
//!
//! 2. **Derived claims.** Echoing the observation back is not an
//!    inference. [`derive_claims`] draws claims outward from
//!    the typed graph instead: the statements the stance-bearing memories
//!    are evidence for, plus the current statements about those
//!    statements' subject entities. Each claim carries its own evidence,
//!    its own contradicting evidence (read-side Fact contradictions via
//!    `brain_metadata::statement::statements_contesting`, newer
//!    opposite-polarity memories, closed `valid_to` / superseded rows) and
//!    its own confidence.
//!
//! The polarity cue lexicons are English. Text in any other language
//! therefore reads as [`Polarity::Neutral`] — no state could be read,
//! not "no state asserted" — and an observation whose own state could
//! not be read supports nothing: every topical hit is
//! [`Stance::Undetermined`], which counts towards neither side of the
//! aggregate. Topicality is language-neutral: it windows unsegmented
//! scripts into code-point bigrams rather than assuming whitespace
//! delimits words.

use redb::ReadableTable;
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use brain_core::nodes::assertion::{Modality, Polarity as AssertionPolarity};
use brain_core::time::{CivilDateTime, TimePoint};
use brain_core::{MemoryId, Relation, Statement, StatementId, StatementObject, SubjectRef};
use brain_metadata::schema::predicate::predicate_get;
use brain_metadata::statement::{
    read_evidence_ids, statement_list, statements_contesting, StatementListFilter,
};
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::{EntityKeys, RowScope, SubjectDataKeys};
use brain_metadata::{MemoryPayloadError, TextReader};

use super::context::ExecutorContext;
use super::evidence;
use super::reasoning_read::{ReasoningContext, ReasoningRead};
use super::ExecError;
use crate::plan::common::SessionScope;
use crate::retrieval::filters::{read_said_at, source_time_interval};
use std::cell::RefCell;

/// Multiplier applied to evidence that is older than the newest evidence
/// asserting the opposite state (or whose statement has been closed /
/// superseded). Halving rather than dropping keeps the item visible in
/// the result so a caller can still see what the old record said.
pub const STALE_FACTOR: f32 = 0.5;

/// Multiplier for a derived claim whose only contradictions are OLDER
/// than its own evidence — the claim is the newer record, so it wins, but
/// the disagreement still costs it a little certainty.
pub const OLDER_CONTRADICTION_FACTOR: f32 = 0.8;

/// ANN cosine at or above which one shared salient token is enough to
/// call a hit topical (paraphrases share few surface tokens).
const HIGH_SIM_ONE_TOKEN: f32 = 0.80;
/// ANN cosine at or above which a hit is topical with no token overlap.
const HIGH_SIM_NO_TOKEN: f32 = 0.90;

/// Per-subject cap on the outward statement fan-out.
const OUTWARD_STATEMENTS_PER_SUBJECT: usize = 64;
/// Cap on distinct subject entities the outward fan-out visits.
const OUTWARD_MAX_SUBJECTS: usize = 16;

// ---------------------------------------------------------------------------
// Text analysis.
// ---------------------------------------------------------------------------

/// The state a text asserts about its topic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Polarity {
    /// No blocked/fixed state could be read. The cue lexicons are
    /// English, so this is every text in another language as well as
    /// every English text that asserts no such state; a caller may not
    /// conclude the text is state-free, only that no state was read.
    Neutral,
    /// A blocked / failing / not-ready state.
    Negative,
    /// A fixed / resolved / ready state.
    Resolved,
}

impl Polarity {
    fn opposes(self, other: Polarity) -> bool {
        matches!(
            (self, other),
            (Polarity::Negative, Polarity::Resolved) | (Polarity::Resolved, Polarity::Negative)
        )
    }
}

const RESOLUTION_WORDS: &[&str] = &[
    "fixed",
    "resolved",
    "unblocked",
    "solved",
    "restored",
    "ready",
    "completed",
    "finished",
    "shipped",
];

const NEGATIVE_WORDS: &[&str] = &[
    "blocked", "blocker", "blockers", "blocking", "broken", "failing", "fails", "failed", "stuck",
    "cannot", "can't", "cant", "unable",
];

/// Words that follow "still" to assert an unfinished / failing state.
const STILL_NEGATIVE: &[&str] = &[
    "building", "broken", "blocked", "failing", "pending", "waiting", "stuck",
];

const NEGATORS: &[&str] = &[
    "not", "never", "isn't", "wasn't", "hasn't", "aren't", "weren't", "haven't", "no",
];

/// Lowercased word tokens, apostrophes kept (so "can't" survives).
fn words(text: &str) -> Vec<String> {
    text.split(|c: char| !(c.is_alphanumeric() || c == '\''))
        .map(|w| w.trim_matches('\'').to_lowercase())
        .filter(|w| !w.is_empty())
        .collect()
}

/// State polarity of `text`, read from the English cue lexicons. When a
/// text carries both kinds of cue the LAST one wins: "the OAuth blocker
/// is fixed and it is now ready" is a resolution, "we fixed the reward;
/// still blocked by OAuth" is not. A negated cue flips ("not ready", "no
/// longer blocked"). Text the lexicons cannot read — any other language
/// — yields [`Polarity::Neutral`].
#[must_use]
pub fn text_polarity(text: &str) -> Polarity {
    let toks = words(text);
    let mut last = Polarity::Neutral;
    for (i, tok) in toks.iter().enumerate() {
        let prev = i.checked_sub(1).map(|j| toks[j].as_str());
        let negated = prev.is_some_and(|p| NEGATORS.contains(&p))
            || (prev == Some("longer") && i >= 2 && toks[i - 2] == "no")
            || (prev == Some("yet") && i >= 2 && NEGATORS.contains(&toks[i - 2].as_str()));
        if RESOLUTION_WORDS.contains(&tok.as_str()) {
            last = if negated {
                Polarity::Negative
            } else {
                Polarity::Resolved
            };
        } else if NEGATIVE_WORDS.contains(&tok.as_str()) {
            last = if negated {
                Polarity::Resolved
            } else {
                Polarity::Negative
            };
        } else if tok == "still"
            && toks
                .get(i + 1)
                .is_some_and(|n| STILL_NEGATIVE.contains(&n.as_str()))
        {
            last = Polarity::Negative;
        }
    }
    last
}

const STOPWORDS: &[&str] = &[
    "the", "and", "for", "with", "that", "this", "from", "into", "over", "was", "were", "are",
    "has", "have", "had", "its", "it's", "our", "you", "your", "they", "them", "their", "then",
    "than", "but", "not", "now", "still", "yet", "which", "what", "when", "where", "who", "will",
    "would", "should", "could", "can", "about", "also", "just", "very", "more", "much", "here",
    "there", "been", "being", "does", "did", "doing", "done", "get", "got", "one", "all", "any",
    "some", "only", "each", "per", "via", "out", "off", "again", "good", "news", "update",
    "status", "actually", "instead", "called", "named", "want", "need", "don't", "we're", "i'm",
    "longer", "never", "isn't", "wasn't", "hasn't", "aren't",
];

/// Code points of scripts written without word separators: Han,
/// Hiragana, Katakana, Thai, Lao, Khmer, Myanmar and Tibetan. A run of
/// these carries no whitespace or punctuation for a tokeniser to split
/// on, so words cannot be recovered from it by splitting.
fn is_unsegmented(c: char) -> bool {
    matches!(
        u32::from(c),
        0x0E00..=0x0EFF      // Thai, Lao
        | 0x0F00..=0x0FFF    // Tibetan
        | 0x1000..=0x109F    // Myanmar
        | 0x1780..=0x17FF    // Khmer
        | 0x3040..=0x30FF    // Hiragana, Katakana
        | 0x3400..=0x4DBF    // CJK Unified Extension A
        | 0x4E00..=0x9FFF    // CJK Unified
        | 0xF900..=0xFAFF    // CJK Compatibility
        | 0x2_0000..=0x2_EBEF // CJK Unified Extensions B onwards
    )
}

/// Topic tokens of one unsegmented run: every overlapping window of two
/// code points ("北京的" → `北京`, `京的`), or the single code point when
/// the run is one character long. Windows are taken over Unicode code
/// points, never bytes — the rule `brain_core::resolution::trigrams`
/// uses — and two is the floor because two characters is a whole word in
/// these scripts.
fn push_unsegmented(run: &[char], out: &mut HashSet<String>) {
    match run.len() {
        0 => {}
        1 => {
            out.insert(run[0].to_string());
        }
        _ => {
            for window in run.windows(2) {
                out.insert(window.iter().collect());
            }
        }
    }
}

/// Topic token of one whitespace-delimited word: lowercased, kept only
/// at three code points or longer and only when it is neither a stopword
/// nor a polarity cue word (the cue is the stance, not the topic).
fn push_word(word: &mut String, out: &mut HashSet<String>) {
    if word.is_empty() {
        return;
    }
    let w = std::mem::take(word).to_lowercase();
    if w.chars().count() >= 3
        && !STOPWORDS.contains(&w.as_str())
        && !RESOLUTION_WORDS.contains(&w.as_str())
        && !NEGATIVE_WORDS.contains(&w.as_str())
    {
        out.insert(w);
    }
}

/// Topic-bearing tokens, in any script. Every non-alphanumeric
/// character is a boundary (so `linear-sandbox-8001` contributes
/// `linear`, `sandbox`, `8001`), and so is the edge between a
/// whitespace-delimited script and an unsegmented one (so
/// `OAuthブロッカー` contributes `oauth` plus the katakana bigrams).
/// Whitespace-delimited words keep the stopword and cue-word filters;
/// unsegmented runs become code-point bigrams, which is what makes a
/// text with no spaces in it yield more than one token.
#[must_use]
pub fn salient_tokens(text: &str) -> HashSet<String> {
    let mut out: HashSet<String> = HashSet::new();
    let mut word = String::new();
    let mut run: Vec<char> = Vec::new();
    for c in text.chars() {
        if !c.is_alphanumeric() {
            push_word(&mut word, &mut out);
            push_unsegmented(&run, &mut out);
            run.clear();
        } else if is_unsegmented(c) {
            push_word(&mut word, &mut out);
            run.push(c);
        } else {
            push_unsegmented(&run, &mut out);
            run.clear();
            word.push(c);
        }
    }
    push_word(&mut word, &mut out);
    push_unsegmented(&run, &mut out);
    out
}

/// A pre-analysed observation (or claim) the candidates are compared to.
#[derive(Clone, Debug)]
pub struct Profile {
    pub polarity: Polarity,
    pub tokens: HashSet<String>,
}

impl Profile {
    #[must_use]
    pub fn of(text: &str) -> Self {
        Self {
            polarity: text_polarity(text),
            tokens: salient_tokens(text),
        }
    }

    fn overlap(&self, other: &HashSet<String>) -> usize {
        self.tokens.intersection(other).count()
    }

    /// Whether a candidate with `tokens` (and ANN cosine `sim`, `0.0`
    /// when unknown) is about the same topic.
    fn topical(&self, tokens: &HashSet<String>, sim: f32) -> bool {
        if self.tokens.is_empty() {
            return false;
        }
        let overlap = self.overlap(tokens);
        let need = self.tokens.len().min(2);
        overlap >= need || (overlap >= 1 && sim >= HIGH_SIM_ONE_TOKEN) || sim >= HIGH_SIM_NO_TOKEN
    }
}

/// How a candidate memory relates to the observation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stance {
    Supports,
    Contradicts,
    /// On topic, but one of the two texts asserts no state the other can
    /// agree or disagree with, so agreement is not established. Counts
    /// towards neither side of the aggregate: a caller may conclude only
    /// that the memory is about the same topic.
    Undetermined,
    /// Off topic.
    Unrelated,
}

/// Classify one candidate text against the observation profile. `sim` is
/// the candidate's ANN cosine to the observation (`0.0` when unknown).
///
/// Support requires both texts to assert the same state and refutation
/// requires them to assert opposing states, so a text whose state could
/// not be read — any text in a language the cue lexicons do not cover —
/// yields [`Stance::Undetermined`], never support.
#[must_use]
pub fn classify(observation: &Profile, candidate_text: &str, sim: f32) -> Stance {
    let cand = Profile::of(candidate_text);
    if !observation.topical(&cand.tokens, sim) {
        return Stance::Unrelated;
    }
    match (observation.polarity, cand.polarity) {
        (Polarity::Neutral, _) | (_, Polarity::Neutral) => Stance::Undetermined,
        (obs, c) if obs == c => Stance::Supports,
        _ => Stance::Contradicts,
    }
}

// ---------------------------------------------------------------------------
// Store helpers (all read through the caller's one read txn).
// ---------------------------------------------------------------------------

/// One memory's text, opened under its own subject's data key.
///
/// `Ok(None)` is a memory with no text, or with an empty one. A text that
/// exists and does not open is an error, so a memory whose subject key was
/// destroyed never reads as one with no text.
pub fn memory_text(
    texts: &TextReader<'_>,
    id: MemoryId,
) -> Result<Option<String>, MemoryPayloadError> {
    Ok(texts.get_string(id)?.filter(|s| !s.is_empty()))
}

pub fn default_graph_vote(qualifiers: Option<(AssertionPolarity, Modality)>) -> bool {
    let (polarity, modality) =
        qualifiers.unwrap_or((AssertionPolarity::Affirmed, Modality::Actual));
    Relation::is_default_traversable(polarity, modality)
}

#[derive(Clone, Copy, Debug)]
pub struct SourceChronology(Option<TimePoint>);

impl SourceChronology {
    fn open(
        row: &MemoryMetadata,
        keys: Option<&dyn SubjectDataKeys>,
    ) -> Result<Self, MemoryPayloadError> {
        Ok(Self(
            read_said_at(row, keys)?
                .and_then(source_time_interval)
                .and_then(|interval| interval.start().point()),
        ))
    }

    fn older_than(self, other: Self) -> bool {
        match (self.0, other.0) {
            (Some(TimePoint::Civil(left)), Some(TimePoint::Civil(right))) => left < right,
            (Some(TimePoint::Instant(left)), Some(TimePoint::Instant(right))) => left < right,
            _ => false,
        }
    }
}

#[derive(Default)]
struct LatestSourceTime {
    civil: Option<CivilDateTime>,
    instant: Option<i128>,
}

impl LatestSourceTime {
    fn from_times(times: impl IntoIterator<Item = SourceChronology>) -> Self {
        let mut latest = Self::default();
        for time in times {
            match time.0 {
                Some(TimePoint::Civil(at)) => latest.civil = latest.civil.max(Some(at)),
                Some(TimePoint::Instant(at)) => latest.instant = latest.instant.max(Some(at)),
                None => {}
            }
        }
        latest
    }

    fn compare(&self, time: SourceChronology) -> Option<Ordering> {
        match time.0? {
            TimePoint::Civil(at) => self.civil.map(|latest| at.cmp(&latest)),
            TimePoint::Instant(at) => self.instant.map(|latest| at.cmp(&latest)),
        }
    }
}

fn scoped_memory(
    rtxn: &redb::ReadTransaction,
    scope: RowScope,
    id: MemoryId,
) -> Option<MemoryMetadata> {
    let table = rtxn.open_table(MEMORIES_TABLE).ok()?;
    let guard = table.get(id.to_be_bytes()).ok()??;
    let row = guard.value();
    if row.namespace_id != scope.namespace_id || row.space_id_bytes != scope.space_id_bytes {
        return None;
    }
    Some(row)
}

pub fn memory_time(
    rtxn: &ReasoningRead<'_>,
    scope: RowScope,
    id: MemoryId,
) -> Option<SourceChronology> {
    let row = scoped_memory(rtxn, scope, id)?;
    SourceChronology::open(&row, rtxn.subject_keys()).ok()
}

enum Admission<'a> {
    RowScope,
    Sessions {
        ctx: &'a dyn ReasoningContext,
        sessions: &'a SessionScope,
    },
}

/// Evidence reads bound to one transaction and row scope.
pub struct StanceRows<'a> {
    rtxn: &'a redb::ReadTransaction,
    scope: RowScope,
    admission: Admission<'a>,
    failure: RefCell<Option<ExecError>>,
}

impl<'a> StanceRows<'a> {
    fn unscoped(rtxn: &'a redb::ReadTransaction, scope: RowScope) -> Self {
        Self {
            rtxn,
            scope,
            admission: Admission::RowScope,
            failure: RefCell::new(None),
        }
    }

    pub fn scoped(
        rtxn: &'a redb::ReadTransaction,
        scope: RowScope,
        ctx: &'a ExecutorContext,
        sessions: &'a SessionScope,
    ) -> Self {
        Self::reasoning(rtxn, scope, ctx, sessions)
    }

    pub fn reasoning(
        rtxn: &'a redb::ReadTransaction,
        scope: RowScope,
        ctx: &'a dyn ReasoningContext,
        sessions: &'a SessionScope,
    ) -> Self {
        Self {
            rtxn,
            scope,
            admission: Admission::Sessions { ctx, sessions },
            failure: RefCell::new(None),
        }
    }

    pub fn finish(&self) -> Result<(), ExecError> {
        match self.failure.take() {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    fn exact_context(&self) -> Option<&dyn ReasoningContext> {
        match self.admission {
            Admission::Sessions { ctx, .. } if ctx.exact() => Some(ctx),
            _ => None,
        }
    }

    fn sessions(&self) -> Option<&SessionScope> {
        match &self.admission {
            Admission::RowScope => None,
            Admission::Sessions { sessions, .. } => Some(*sessions),
        }
    }

    fn allows_memory(&self, id: MemoryId) -> bool {
        if self.failure.borrow().is_some() {
            return false;
        }
        match &self.admission {
            Admission::RowScope => true,
            Admission::Sessions { ctx, sessions } => match ctx.allows(self.rtxn, id, sessions) {
                Ok(allowed) => allowed,
                Err(error) => {
                    if ctx.exact() {
                        self.failure.replace(Some(error));
                    }
                    false
                }
            },
        }
    }

    fn memory_time(
        &self,
        id: MemoryId,
        keys: Option<&dyn SubjectDataKeys>,
    ) -> Result<Option<SourceChronology>, MemoryPayloadError> {
        if self.allows_memory(id) {
            return scoped_memory(self.rtxn, self.scope, id)
                .map(|row| SourceChronology::open(&row, keys))
                .transpose();
        }
        Ok(None)
    }

    fn allows_statement(&self, id: StatementId) -> bool {
        evidence::statement_allowed(self.rtxn, self.scope, id, self.sessions())
    }

    fn statements_for_memory(&self, memory: MemoryId) -> Vec<Statement> {
        let mut statements = Vec::new();
        if self.failure.borrow().is_some() {
            return statements;
        }
        if let Some(ctx) = self.exact_context() {
            if let Err(error) = evidence::visit_statements_checked(
                self.rtxn,
                self.scope,
                memory,
                self.sessions(),
                Some(ctx),
                |stmt| statements.push(stmt),
            ) {
                self.failure.replace(Some(error));
                statements.clear();
            }
        } else {
            evidence::visit_statements_for_memory(
                self.rtxn,
                self.scope,
                memory,
                self.sessions(),
                |stmt| statements.push(stmt),
            );
        }
        statements
    }

    fn evidence_memories(&self, stmt: &Statement) -> Vec<MemoryId> {
        read_evidence_ids(self.rtxn, self.scope, &stmt.evidence)
            .unwrap_or_default()
            .into_iter()
            .filter(|&id| {
                self.allows_memory(id) && scoped_memory(self.rtxn, self.scope, id).is_some()
            })
            .collect()
    }
}

/// The substrate no longer believes `stmt` as current truth: it was
/// superseded, or its validity window has closed.
fn statement_is_closed(stmt: &Statement, now: u64) -> bool {
    stmt.superseded_by.is_some() || stmt.valid_to_unix_nanos.is_some_and(|t| t > 0 && t <= now)
}

/// Memories evidencing a live Fact that disagrees with `stmt` on the same
/// `(subject, predicate)` — the read-side contradiction check
/// (`statements_contesting`). Empty for non-entity subjects.
fn conflicting_fact_memories(rows: &StanceRows<'_>, stmt: &Statement) -> Vec<MemoryId> {
    let SubjectRef::Entity(subject) = stmt.subject else {
        return Vec::new();
    };
    let Ok(rivals) = statements_contesting(rows.rtxn, rows.scope, subject, stmt.predicate) else {
        return Vec::new();
    };
    rivals
        .iter()
        .filter(|r| rows.allows_statement(r.id) && r.id != stmt.id && r.object != stmt.object)
        .flat_map(|r| rows.evidence_memories(r))
        .collect()
}

// ---------------------------------------------------------------------------
// Base-set stance pass.
// ---------------------------------------------------------------------------

/// One base hit after stance classification.
#[derive(Clone, Debug)]
pub struct StancedItem {
    pub memory_id: MemoryId,
    pub score: f32,
    pub stance: Stance,
    pub time: SourceChronology,
    pub polarity: Polarity,
    pub tokens: HashSet<String>,
}

/// The base set after stance classification: the two sides that count
/// towards the aggregate confidence, and the two populations that do not.
///
/// `undetermined` and `unrelated` are reported rather than merely dropped
/// because the aggregate cannot tell them apart: both leave the evidence
/// lists empty and the confidence at `0.0`, and the two say opposite
/// things about whether the space holds anything on the topic at all.
#[derive(Debug, Default)]
pub struct StancePass {
    /// Hits asserting the same state as the observation, scores damped.
    pub supporting: Vec<StancedItem>,
    /// Hits asserting the opposing state, scores damped, plus the
    /// statement-level rivals ANN never returned.
    pub contradicting: Vec<StancedItem>,
    /// Hits on the observation's topic whose agreement could not be
    /// established, because one of the two texts asserts no state the
    /// other can agree or disagree with. Evidence about the topic exists
    /// and a caller may conclude only that: never agreement, and never
    /// that the topic is unknown here.
    pub undetermined: Vec<MemoryId>,
    /// Hits that are not about the observation's topic. They bear on
    /// nothing the observation claims, so a base set that is entirely
    /// unrelated means the space holds no evidence on the topic either
    /// way.
    pub unrelated: Vec<MemoryId>,
}

/// Classify every base hit against `observation`, then apply recency and
/// statement-supersession damping.
///
/// Only the supporting and contradicting items count towards the
/// aggregate, with their scores already damped; the undetermined and
/// unrelated hits are reported by id so an empty aggregate can still be
/// explained. A hit whose text or memory row cannot be read is in no
/// population at all: nothing was read, so nothing was classified.
/// `now` is the wall clock used for `valid_to` checks.
pub fn stance_pass(
    rtxn: &redb::ReadTransaction,
    keys: Option<&dyn brain_metadata::SubjectDataKeys>,
    scope: RowScope,
    observation: &Profile,
    base: &[(MemoryId, f32)],
    now: u64,
) -> Result<StancePass, MemoryPayloadError> {
    stance_pass_with(
        &StanceRows::unscoped(rtxn, scope),
        keys,
        observation,
        base,
        now,
    )
}

pub fn stance_pass_with(
    rows: &StanceRows<'_>,
    keys: Option<&dyn brain_metadata::SubjectDataKeys>,
    observation: &Profile,
    base: &[(MemoryId, f32)],
    now: u64,
) -> Result<StancePass, MemoryPayloadError> {
    let texts = TextReader::open(rows.rtxn, keys, rows.scope)?;
    let mut items: Vec<StancedItem> = Vec::with_capacity(base.len());
    for &(id, sim) in base {
        if !rows.allows_memory(id) {
            continue;
        }
        let Some(text) = memory_text(&texts, id)? else {
            continue;
        };
        let Some(time) = rows.memory_time(id, keys)? else {
            continue;
        };
        let profile = Profile::of(&text);
        let stance = classify(observation, &text, sim);
        items.push(StancedItem {
            memory_id: id,
            score: sim.clamp(0.0, 1.0),
            stance,
            time,
            polarity: profile.polarity,
            tokens: profile.tokens,
        });
    }

    // Statement-level contradiction: a supporting memory whose statement
    // was superseded / closed, or whose Fact has a live rival with a
    // different object evidenced by a NEWER memory, is stale; the newer
    // rival memory is contradicting evidence even when ANN missed it.
    let mut extra_contra: Vec<StancedItem> = Vec::new();
    let known: HashSet<MemoryId> = items.iter().map(|i| i.memory_id).collect();
    for item in items.iter_mut().filter(|i| i.stance == Stance::Supports) {
        let mut stale = false;
        for stmt in rows.statements_for_memory(item.memory_id) {
            if statement_is_closed(&stmt, now) {
                stale = true;
            }
            for rival in conflicting_fact_memories(rows, &stmt) {
                let Some(t) = rows.memory_time(rival, keys)? else {
                    continue;
                };
                if !item.time.older_than(t) {
                    continue;
                }
                stale = true;
                if !known.contains(&rival) && !extra_contra.iter().any(|c| c.memory_id == rival) {
                    let tokens = memory_text(&texts, rival)?
                        .map(|t| salient_tokens(&t))
                        .unwrap_or_default();
                    extra_contra.push(StancedItem {
                        memory_id: rival,
                        score: item.score * stmt.confidence.clamp(0.0, 1.0),
                        stance: Stance::Contradicts,
                        time: t,
                        polarity: Polarity::Neutral,
                        tokens,
                    });
                }
            }
        }
        if stale {
            item.score *= STALE_FACTOR;
        }
    }

    let mut supporting: Vec<StancedItem> = Vec::new();
    let mut contradicting: Vec<StancedItem> = extra_contra;
    let mut undetermined: Vec<MemoryId> = Vec::new();
    let mut unrelated: Vec<MemoryId> = Vec::new();
    for item in items {
        match item.stance {
            Stance::Supports => supporting.push(item),
            Stance::Contradicts => contradicting.push(item),
            Stance::Undetermined => undetermined.push(item.memory_id),
            Stance::Unrelated => unrelated.push(item.memory_id),
        }
    }

    // Recency: whichever side is older than the newest opposing record is
    // the stale side. "Blocked" at t1 and "fixed" at t2 > t1 means the
    // block is history; the reverse order means the fix regressed.
    let newest_support = LatestSourceTime::from_times(supporting.iter().map(|item| item.time));
    let newest_contra = LatestSourceTime::from_times(contradicting.iter().map(|item| item.time));
    for item in &mut supporting {
        if newest_contra.compare(item.time) == Some(Ordering::Less) {
            item.score *= STALE_FACTOR;
        }
    }
    for item in &mut contradicting {
        if newest_support.compare(item.time) == Some(Ordering::Less) {
            item.score *= STALE_FACTOR;
        }
    }
    Ok(StancePass {
        supporting,
        contradicting,
        undetermined,
        unrelated,
    })
}

// ---------------------------------------------------------------------------
// Derived claims.
// ---------------------------------------------------------------------------

/// A claim drawn outward from the typed graph.
#[derive(Clone, Debug)]
pub struct DerivedClaim {
    pub claim: String,
    /// `(memory, weight)` — evidence memories of the claim's statement(s).
    pub supporting: Vec<(MemoryId, f32)>,
    /// `(memory, weight)` — memories asserting a rival object or the
    /// opposite state more recently.
    pub contradicting: Vec<(MemoryId, f32)>,
    pub confidence: f32,
    /// Salient-token overlap with the observation (ranking key).
    relevance: usize,
}

/// Human-readable predicate: `blocked_by` → `blocked by`.
fn predicate_words(rtxn: &redb::ReadTransaction, stmt: &Statement) -> Option<String> {
    let p = predicate_get(rtxn, stmt.predicate).ok().flatten()?;
    Some(p.name.replace(['_', '-'], " "))
}

fn render_claim(rows: &StanceRows<'_>, keys: &dyn EntityKeys, stmt: &Statement) -> Option<String> {
    // Memory / statement objects render as opaque ids — not a claim a
    // reader can use.
    if matches!(
        stmt.object,
        StatementObject::Memory(_) | StatementObject::Statement(_)
    ) {
        return None;
    }
    let subject = evidence::render_subject(rows.rtxn, keys, &stmt.subject, rows.sessions())?;
    let predicate = predicate_words(rows.rtxn, stmt)?;
    let object = evidence::render_object(rows.rtxn, keys, &stmt.object, rows.sessions())?;
    Some(format!("{subject} {predicate} {object}"))
}

/// Inputs for [`derive_claims`].
pub struct ClaimSources<'a> {
    /// The observation the claims are drawn around.
    pub observation: &'a Profile,
    /// Memories whose statements seed the claims (the stance-bearing
    /// evidence: supports + contradicts).
    pub seed_memories: &'a [MemoryId],
    /// Every stance-classified memory with its time and polarity — used
    /// to find newer opposite-state records for a derived claim.
    pub stanced: &'a [StancedItem],
    pub now: u64,
    pub max_claims: usize,
}

/// Draw up to `max_claims` claims outward from the statements of
/// `seed_memories` and the current statements about their subjects.
/// Claims that merely restate the observation are skipped; the rest are
/// ranked by topical relevance to the observation, then confidence.
#[must_use]
pub fn derive_claims(
    rtxn: &redb::ReadTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    src: &ClaimSources<'_>,
) -> Vec<DerivedClaim> {
    derive_claims_with(&StanceRows::unscoped(rtxn, scope), keys, src)
}

#[must_use]
pub fn derive_claims_with(
    rows: &StanceRows<'_>,
    keys: &dyn EntityKeys,
    src: &ClaimSources<'_>,
) -> Vec<DerivedClaim> {
    if src.max_claims == 0 || src.seed_memories.is_empty() {
        return Vec::new();
    }

    // 1. Seed statements + their subject entities.
    let mut statements: Vec<Statement> = Vec::new();
    let mut seen: HashSet<StatementId> = HashSet::new();
    let mut subjects: Vec<brain_core::EntityId> = Vec::new();
    for &m in src.seed_memories {
        for stmt in rows.statements_for_memory(m) {
            if let SubjectRef::Entity(e) = stmt.subject {
                if !subjects.contains(&e) {
                    subjects.push(e);
                }
            }
            if seen.insert(stmt.id) {
                statements.push(stmt);
            }
        }
    }
    // 2. Outward: the current statements about those subjects.
    for subject in subjects.into_iter().take(OUTWARD_MAX_SUBJECTS) {
        let filter = StatementListFilter {
            subject: Some(subject),
            current_only: true,
            limit: OUTWARD_STATEMENTS_PER_SUBJECT,
            ..StatementListFilter::default()
        };
        for stmt in statement_list(rows.rtxn, rows.scope, &filter).unwrap_or_default() {
            if !stmt.tombstoned && rows.allows_statement(stmt.id) && seen.insert(stmt.id) {
                statements.push(stmt);
            }
        }
    }

    // 3. Render, score, merge duplicates.
    let mut by_claim: HashMap<String, DerivedClaim> = HashMap::new();
    for stmt in &statements {
        let Some(claim) = render_claim(rows, keys, stmt) else {
            continue;
        };
        let claim_profile = Profile::of(&claim);
        // Restating the observation is not an inference.
        if !claim_profile.tokens.is_empty() && claim_profile.tokens == src.observation.tokens {
            continue;
        }
        let relevance = src.observation.overlap(&claim_profile.tokens);
        if relevance == 0 {
            continue;
        }
        let evidence = rows.evidence_memories(stmt);
        if evidence.is_empty() {
            continue;
        }
        let newest_evidence = LatestSourceTime::from_times(
            evidence
                .iter()
                .filter_map(|&id| rows.memory_time(id, Some(keys)).ok().flatten()),
        );

        let mut contradicting: Vec<(MemoryId, f32)> = Vec::new();
        let mut newer_contra = false;
        let mut older_contra = false;
        for rival in conflicting_fact_memories(rows, stmt) {
            if let Ok(Some(time)) = rows.memory_time(rival, Some(keys)) {
                let order = newest_evidence.compare(time);
                newer_contra |= order == Some(Ordering::Greater);
                older_contra |= matches!(order, Some(Ordering::Less | Ordering::Equal));
            }
            contradicting.push((rival, stmt.confidence));
        }
        // Opposite-state memories about the same topic.
        if claim_profile.polarity != Polarity::Neutral {
            for item in src.stanced {
                if evidence.contains(&item.memory_id)
                    || !claim_profile.polarity.opposes(item.polarity)
                    || !claim_profile.topical(&item.tokens, 0.0)
                {
                    continue;
                }
                let order = newest_evidence.compare(item.time);
                newer_contra |= order == Some(Ordering::Greater);
                older_contra |= matches!(order, Some(Ordering::Less | Ordering::Equal));
                contradicting.push((item.memory_id, item.score));
            }
        }

        let mut confidence = stmt.confidence.clamp(0.0, 1.0);
        if statement_is_closed(stmt, src.now) || newer_contra {
            confidence *= STALE_FACTOR;
        } else if older_contra {
            confidence *= OLDER_CONTRADICTION_FACTOR;
        }

        let entry = by_claim
            .entry(claim.to_lowercase())
            .or_insert_with(|| DerivedClaim {
                claim: claim.clone(),
                supporting: Vec::new(),
                contradicting: Vec::new(),
                confidence,
                relevance,
            });
        entry.confidence = entry.confidence.max(confidence);
        for m in evidence {
            if !entry.supporting.iter().any(|(id, _)| *id == m) {
                entry.supporting.push((m, stmt.confidence));
            }
        }
        for (m, w) in contradicting {
            if !entry.contradicting.iter().any(|(id, _)| *id == m)
                && !entry.supporting.iter().any(|(id, _)| *id == m)
            {
                entry.contradicting.push((m, w));
            }
        }
    }

    let mut claims: Vec<DerivedClaim> = by_claim.into_values().collect();
    claims.sort_by(|a, b| {
        b.relevance
            .cmp(&a.relevance)
            .then(
                b.confidence
                    .partial_cmp(&a.confidence)
                    .unwrap_or(std::cmp::Ordering::Equal),
            )
            .then_with(|| a.claim.cmp(&b.claim))
    });
    claims.truncate(src.max_claims);
    claims
}

#[cfg(test)]
mod tests {
    use brain_metadata::MetadataDb;

    use super::*;

    const OBS: &str = "linear-sandbox is blocked by the OAuth login flow";
    const SUPPORT: &str = "Status update: linear-sandbox is still building; it's blocked by the \
                           OAuth login flow, which the clone can't reproduce yet.";
    const REFUTE: &str = "Good news: the OAuth blocker is fixed and linear-sandbox is now ready.";
    const CONTEXT: &str = "Actually, switch linear-sandbox over to Playwright instead of \
                           Gymnasium; the browser-native actions matter more than we thought.";

    #[test]
    fn polarity_detects_blocked_and_resolved_states() {
        assert_eq!(text_polarity(OBS), Polarity::Negative);
        assert_eq!(text_polarity(SUPPORT), Polarity::Negative);
        // "blocker" appears, but the last cue ("ready") is a resolution.
        assert_eq!(text_polarity(REFUTE), Polarity::Resolved);
        assert_eq!(text_polarity(CONTEXT), Polarity::Neutral);
    }

    #[test]
    fn polarity_honours_negation_and_last_cue() {
        assert_eq!(text_polarity("the build is not ready"), Polarity::Negative);
        assert_eq!(text_polarity("it is no longer blocked"), Polarity::Resolved);
        assert_eq!(
            text_polarity("we fixed the reward bug; still blocked by OAuth"),
            Polarity::Negative
        );
    }

    #[test]
    fn salient_tokens_split_hyphenated_names_and_drop_cues() {
        let t = salient_tokens(OBS);
        for w in ["linear", "sandbox", "oauth", "login", "flow"] {
            assert!(t.contains(w), "{w} missing from {t:?}");
        }
        assert!(!t.contains("blocked"), "cue words are stance, not topic");
        assert!(!t.contains("the"));
    }

    #[test]
    fn classify_separates_support_refutation_and_context() {
        let obs = Profile::of(OBS);
        assert_eq!(classify(&obs, SUPPORT, 0.8), Stance::Supports);
        assert_eq!(classify(&obs, REFUTE, 0.8), Stance::Contradicts);
        // On topic (linear-sandbox) but silent on the blocked state:
        // undetermined, which the aggregate drops exactly as it drops an
        // off-topic hit.
        assert_eq!(classify(&obs, CONTEXT, 0.8), Stance::Undetermined);
        assert_eq!(
            classify(
                &obs,
                "The billing team holds a retro every second Friday.",
                0.3
            ),
            Stance::Unrelated
        );
    }

    #[test]
    fn neutral_observation_is_undetermined_not_support() {
        // The observation asserts no readable state, so no candidate can
        // agree with it: claiming support here is what pinned the
        // aggregate at its ANN similarity.
        let obs = Profile::of("linear-sandbox uses Playwright");
        assert_eq!(classify(&obs, CONTEXT, 0.7), Stance::Undetermined);
    }

    // -----------------------------------------------------------------
    // Non-English. The cue lexicons are English, so every text below has
    // `Polarity::Neutral` and the stance must stay non-committal.
    // -----------------------------------------------------------------

    /// "linear-sandbox is blocked by the OAuth login flow."
    const JA_OBS: &str = "linear-sandboxはOAuthログインフローでブロックされています。";
    /// "The OAuth blocker is fixed and linear-sandbox is now ready." —
    /// the direct refutation of `JA_OBS`.
    const JA_REFUTE: &str = "OAuthのブロッカーは修正され、linear-sandboxは準備完了です。";

    #[test]
    fn non_english_contradiction_is_not_reported_as_support() {
        let obs = Profile::of(JA_OBS);
        assert_eq!(text_polarity(JA_OBS), Polarity::Neutral);
        assert_eq!(text_polarity(JA_REFUTE), Polarity::Neutral);
        let stance = classify(&obs, JA_REFUTE, 0.85);
        assert_ne!(stance, Stance::Supports, "a refutation is not support");
        assert_eq!(stance, Stance::Undetermined);
    }

    #[test]
    fn unsegmented_text_is_topical_without_whitespace_or_equality() {
        // Two different Japanese sentences about the same topic: topical
        // on shared bigrams, with no whitespace and no shared ASCII.
        let obs = Profile::of("東京の天気は晴れです。");
        let cand = salient_tokens("東京の天気は雨です。");
        assert!(
            obs.tokens.len() > 1,
            "one token per sentence: {:?}",
            obs.tokens
        );
        assert!(
            obs.topical(&cand, 0.0),
            "topical below the high-similarity gates: {:?} vs {:?}",
            obs.tokens,
            cand
        );
        assert_eq!(
            classify(&obs, "東京の天気は雨です。", 0.0),
            Stance::Undetermined,
            "on topic, so not Unrelated"
        );
    }

    #[test]
    fn two_character_words_survive_the_length_floor() {
        // A Chinese word is two code points; the ≥ 3 floor applies to
        // whitespace-delimited words only.
        assert!(!salient_tokens("北京").is_empty());
        let obs = Profile::of("北京的天气很好");
        assert!(obs.topical(&salient_tokens("北京的天气不好"), 0.0));
    }

    #[test]
    fn mixed_script_run_yields_both_the_word_and_the_bigrams() {
        let t = salient_tokens("OAuthブロッカー");
        assert!(t.contains("oauth"), "latin run kept as a word: {t:?}");
        assert!(t.contains("ブロ"), "katakana run windowed: {t:?}");
        assert!(
            !t.contains("oauthブロッカー"),
            "the script edge is a token boundary: {t:?}"
        );
    }

    #[test]
    fn english_tokenisation_is_unchanged_by_the_script_split() {
        // Latin text takes the same path as before: every non-alphanumeric
        // character splits, the ≥ 3 floor and both filters still apply.
        let t = salient_tokens("linear-sandbox-8001: the OAuth login flow is blocked");
        let expect: HashSet<String> = ["linear", "sandbox", "8001", "oauth", "login", "flow"]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        assert_eq!(t, expect);
    }

    // -----------------------------------------------------------------
    // Base-set stance pass: the populations that count towards neither
    // side of the aggregate are reported, not merely dropped.
    // -----------------------------------------------------------------

    /// A metadata store holding one row and one text per entry, all in
    /// the returned scope.
    fn store_with(texts: &[(MemoryId, &str)]) -> (tempfile::TempDir, MetadataDb, RowScope) {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let metadata = MetadataDb::open(dir.path().join("metadata.redb")).expect("open");
        let space = brain_core::SpaceId::new();
        let keys = fixture_keys();
        let wtxn = metadata.write_txn().expect("wtxn");
        {
            for (i, (id, text)) in texts.iter().enumerate() {
                let row = brain_metadata::tables::memory::MemoryMetadata::new_active(
                    *id,
                    brain_core::NamespaceId::SYSTEM,
                    space,
                    brain_core::SessionId::from(0),
                    id.slot(),
                    id.version(),
                    // Named, so the text goes in SEALED: the stance pass must
                    // be exercised against the real payload class, not against
                    // the unattributed one a subjectless row stores.
                    Some(
                        brain_metadata::tables::memory::MemorySubject::new(
                            brain_metadata::tables::entity_mention::FIXTURE_SUBJECT,
                        )
                        .expect("the fixture subject is not the knowledge base"),
                    ),
                    brain_core::TrustTier::Observed,
                    brain_core::MemoryKind::Episodic,
                    [0u8; 16],
                    0.5,
                    0,
                    1_000 + i as u64,
                );
                {
                    let mut rows = wtxn.open_table(MEMORIES_TABLE).expect("memories");
                    rows.insert(id.to_be_bytes(), row).expect("insert row");
                }
                brain_metadata::tables::memory_payload::put_text_self_scoped(
                    &wtxn,
                    Some(&keys),
                    *id,
                    text.as_bytes(),
                )
                .expect("seal text");
            }
        }
        wtxn.commit().expect("commit");
        let scope = RowScope::new(brain_core::NamespaceId::SYSTEM, space);
        (dir, metadata, scope)
    }

    /// The in-process key source every fixture row in this module seals under.
    fn fixture_keys() -> brain_metadata::InMemoryEntityKeys {
        brain_metadata::tables::entity_mention::fixture_entity_keys()
    }

    /// The fail-open audit, stance path.
    ///
    /// `memory_text` was `rtxn.open_table(TEXTS_TABLE).ok()?` — a missing
    /// table, a missing row and a non-UTF-8 body all answered the same `None`.
    /// With the text sealed, that same `None` would have meant "this memory
    /// has no text" for every memory of an erased subject, and the stance pass
    /// would have put it in no population at all without saying so.
    #[test]
    fn a_memory_text_that_does_not_open_refuses_instead_of_reading_as_absent() {
        let a = MemoryId::pack(0, 1, 0);
        let (_dir, metadata, _scope) = store_with(&[(a, "the deploy is blocked")]);
        let rtxn = metadata.read_txn().expect("rtxn");

        let mut keys = fixture_keys();
        let reader =
            TextReader::open(&rtxn, Some(&keys), _scope).expect("open texts under a live key");
        assert_eq!(
            memory_text(&reader, a).expect("a live key reads"),
            Some("the deploy is blocked".to_string()),
        );

        keys.destroy_subject(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT);
        let reader = TextReader::open(&rtxn, Some(&keys), _scope).expect("open texts");
        assert_eq!(
            memory_text(&reader, a),
            Err(MemoryPayloadError::NoSubjectKey),
            "an unreadable text must refuse, never read back as a memory that has none"
        );
    }

    /// And the refusal travels: the whole stance pass fails rather than
    /// silently classifying the erased subject's memory into no population.
    #[test]
    fn the_stance_pass_refuses_when_a_hits_text_does_not_open() {
        let a = MemoryId::pack(0, 1, 0);
        let (_dir, metadata, scope) = store_with(&[(a, "the deploy is blocked")]);
        let rtxn = metadata.read_txn().expect("rtxn");
        let mut keys = fixture_keys();
        keys.destroy_subject(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT);

        let obs = Profile::of("the deploy is blocked");
        assert_eq!(
            stance_pass(&rtxn, Some(&keys), scope, &obs, &[(a, 0.9)], 2_000).err(),
            Some(MemoryPayloadError::NoSubjectKey),
        );
    }

    #[test]
    fn stance_pass_reports_the_undetermined_population_behind_a_zero_aggregate() {
        // Both hits are on the observation's topic, and neither text
        // asserts a state the observation can agree or disagree with, so
        // neither side of the aggregate gets anything. A caller reading
        // only the confidence sees the same `0.0` an empty space gives;
        // the undetermined list is what tells the two apart.
        let a = MemoryId::pack(0, 1, 0);
        let b = MemoryId::pack(0, 2, 0);
        let (_dir, metadata, scope) = store_with(&[(a, CONTEXT), (b, CONTEXT)]);
        let rtxn = metadata.read_txn().expect("rtxn");

        let obs = Profile::of("linear-sandbox uses Playwright");
        let pass = stance_pass(
            &rtxn,
            Some(&fixture_keys()),
            scope,
            &obs,
            &[(a, 0.9), (b, 0.8)],
            2_000,
        )
        .expect("stance pass");

        assert!(pass.supporting.is_empty(), "no state was agreed with");
        assert!(pass.contradicting.is_empty(), "no state was opposed");
        assert_eq!(
            pass.undetermined,
            vec![a, b],
            "both on-topic hits must be reported, in ANN-rank order"
        );
        assert!(
            pass.unrelated.is_empty(),
            "an on-topic hit is not off-topic: {:?}",
            pass.unrelated
        );
    }

    #[test]
    fn stance_pass_reports_off_topic_hits_apart_from_undetermined_ones() {
        // The observation's own state is readable, and the only hit is
        // about something else entirely. The aggregate is empty for the
        // opposite reason: nothing on this topic is stored, so there is
        // no undetermined stance to report.
        let a = MemoryId::pack(0, 3, 0);
        let (_dir, metadata, scope) =
            store_with(&[(a, "The billing team holds a retro every second Friday.")]);
        let rtxn = metadata.read_txn().expect("rtxn");

        let obs = Profile::of(OBS);
        let pass = stance_pass(
            &rtxn,
            Some(&fixture_keys()),
            scope,
            &obs,
            &[(a, 0.3)],
            2_000,
        )
        .expect("stance pass");

        assert!(pass.supporting.is_empty());
        assert!(pass.contradicting.is_empty());
        assert!(
            pass.undetermined.is_empty(),
            "an off-topic hit establishes nothing about the topic, so it \
             must not be reported as topical evidence: {:?}",
            pass.undetermined
        );
        assert_eq!(pass.unrelated, vec![a]);
    }
}
