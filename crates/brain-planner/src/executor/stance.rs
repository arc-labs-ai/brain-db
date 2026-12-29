//! Stance and derived claims use qualified evidence in the pinned read snapshot.

use redb::ReadableTable;
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use brain_core::nodes::{
    relation::RelationQualification, Assertion, AssertionKind, Modality, Polarity,
    PredicateResolution, Recurrence,
};
use brain_core::time::{CivilDateTime, TimePoint};
use brain_core::{MemoryId, Statement, StatementId, StatementObject, SubjectRef};
use brain_metadata::schema::predicate::predicate_get;
use brain_metadata::statement::{
    read_evidence_ids, statement_list, statements_contesting, StatementListFilter,
};
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::{EntityKeys, RowScope, SubjectDataKeys};
use brain_metadata::{MemoryPayloadError, SpaceAssertionTable, TextReader};

use super::claim_text::{authored_fact_text, CitedClaim};
use super::context::ExecutorContext;
use super::evidence;
use super::reasoning_read::{ReasoningContext, ReasoningRead};
use super::ExecError;
use crate::plan::common::SessionScope;
use crate::retrieval::filters::read_created_at;
use std::cell::RefCell;

use brain_core::similarity_calibration::{SimilarityCalibration, SimilarityPopulation};

/// Multiplier applied to evidence that is older than the newest evidence
/// asserting the opposite state (or whose statement has been closed /
/// superseded). Halving rather than dropping keeps the item visible in
/// the result so a caller can still see what the old record said.
pub const STALE_FACTOR: f32 = 0.5;

/// Multiplier for a derived claim whose only contradictions are OLDER
/// than its own evidence — the claim is the newer record, so it wins, but
/// the disagreement still costs it a little certainty.
pub const OLDER_CONTRADICTION_FACTOR: f32 = 0.8;

/// Per-subject cap on the outward statement fan-out.
const OUTWARD_STATEMENTS_PER_SUBJECT: usize = 64;
/// Cap on distinct subject entities the outward fan-out visits.
const OUTWARD_MAX_SUBJECTS: usize = 16;

// ---------------------------------------------------------------------------
// Text analysis.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
enum PredicateSense {
    Declared(brain_core::PredicateId),
    Open {
        base_form: Box<str>,
        definition: Box<str>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct AssertedStance {
    predicate: PredicateSense,
    kind: AssertionKind,
    polarity: Polarity,
    recurrence: Recurrence,
}

impl AssertedStance {
    fn from_assertion(assertion: &Assertion) -> Option<Self> {
        if assertion.nested() || assertion.modality() != Modality::Actual {
            return None;
        }
        let predicate = assertion.predicate()?;
        let predicate = match predicate.resolution() {
            PredicateResolution::Declared(id) => PredicateSense::Declared(id),
            PredicateResolution::Open => PredicateSense::Open {
                base_form: predicate.base_form().into(),
                definition: predicate.definition().into(),
            },
        };
        Some(Self {
            predicate,
            kind: assertion.kind(),
            polarity: assertion.polarity(),
            recurrence: assertion.recurrence(),
        })
    }

    fn comparable(&self, other: &Self) -> bool {
        self.predicate == other.predicate
            && self.kind == other.kind
            && self.recurrence == other.recurrence
    }
}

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

fn push_word(word: &mut String, out: &mut HashSet<String>) {
    if word.chars().count() >= 3 {
        out.insert(word.to_lowercase());
    }
    word.clear();
}

/// Topic tokens include bigrams for unsegmented text.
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
    asserted: Option<AssertedStance>,
    pub tokens: HashSet<String>,
}

impl Profile {
    #[must_use]
    pub fn of(text: &str) -> Self {
        Self {
            asserted: None,
            tokens: salient_tokens(text),
        }
    }

    /// The profile of memory `id` as an observation. In an exact space it is
    /// the stance of the memory's first admitted write-time assertion that
    /// asserts one; otherwise, and for a memory with no such assertion, it is
    /// the text's topic alone, which agrees or disagrees with nothing.
    pub fn of_memory(
        read: &ReasoningRead<'_>,
        scope: RowScope,
        id: MemoryId,
        text: &str,
    ) -> Result<Self, ExecError> {
        let ReasoningRead::Exact(txn, keys) = read else {
            return Ok(Self::of(text));
        };
        let Some(row) = scoped_memory(txn, scope, id) else {
            return Ok(Self::of(text));
        };
        let table = SpaceAssertionTable::for_generation(keys.identity(), scope.namespace(), *keys);
        let cited = row
            .derivation_text(Some(*keys), text)
            .map_err(super::reasoning_read::read_error)?;
        let Some((_, rows)) = table
            .read(txn, id, row.subject(), &cited)
            .map_err(super::reasoning_read::read_error)?
        else {
            return Ok(Self::of(text));
        };
        Ok(rows
            .assertions()
            .iter()
            .find(|assertion| AssertedStance::from_assertion(assertion).is_some())
            .map_or_else(|| Self::of(text), Self::of_assertion))
    }

    /// Creates an observation from an already authorized assertion.
    pub fn of_assertion(assertion: &Assertion) -> Self {
        Self {
            asserted: AssertedStance::from_assertion(assertion),
            tokens: salient_tokens(assertion.text()),
        }
    }

    fn overlap(&self, other: &HashSet<String>) -> usize {
        self.tokens.intersection(other).count()
    }

    /// Whether a candidate with `tokens` is about the same topic: it shares
    /// enough salient tokens, or its ANN cosine is `similar` (related by the
    /// space's calibration; never while that is cold).
    fn topical(&self, tokens: &HashSet<String>, similar: bool) -> bool {
        if self.tokens.is_empty() {
            return false;
        }
        let need = self.tokens.len().min(2);
        self.overlap(tokens) >= need || similar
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

fn classify(observation: &Profile, candidate: &Profile, similar: bool) -> Stance {
    if !observation.topical(&candidate.tokens, similar) {
        return Stance::Unrelated;
    }
    match (&observation.asserted, &candidate.asserted) {
        (Some(observed), Some(candidate)) if observed.comparable(candidate) => {
            if observed.polarity == candidate.polarity {
                Stance::Supports
            } else {
                Stance::Contradicts
            }
        }
        _ => Stance::Undetermined,
    }
}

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

pub fn default_graph_vote(qualification: Option<RelationQualification>) -> bool {
    qualification.is_none_or(RelationQualification::is_default_traversable)
}

#[derive(Clone, Copy, Debug)]
pub struct SourceChronology(Option<TimePoint>);

impl SourceChronology {
    fn open(
        txn: &redb::ReadTransaction,
        row: &MemoryMetadata,
        keys: Option<&dyn SubjectDataKeys>,
    ) -> Result<Self, MemoryPayloadError> {
        Ok(Self(
            read_created_at(txn, row, keys)?.map(|time| time.value()),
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
    SourceChronology::open(rtxn, &row, rtxn.subject_keys()).ok()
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
    /// Each embedding model's memory-text calibration once read.
    calibrations: RefCell<HashMap<[u8; 16], SimilarityCalibration>>,
}

impl<'a> StanceRows<'a> {
    fn unscoped(rtxn: &'a redb::ReadTransaction, scope: RowScope) -> Self {
        Self {
            rtxn,
            scope,
            admission: Admission::RowScope,
            failure: RefCell::new(None),
            calibrations: RefCell::new(HashMap::new()),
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
            calibrations: RefCell::new(HashMap::new()),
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
                .map(|row| SourceChronology::open(self.rtxn, &row, keys))
                .transpose();
        }
        Ok(None)
    }

    fn allows_statement(&self, id: StatementId) -> bool {
        evidence::statement_allowed(self.rtxn, self.scope, id, self.sessions())
    }

    fn assertion_table<'keys>(
        &self,
        read: &'keys ReasoningRead<'_>,
    ) -> Option<SpaceAssertionTable<'keys>> {
        let ReasoningRead::Exact(_, keys) = read else {
            return None;
        };
        Some(SpaceAssertionTable::for_generation(
            keys.identity(),
            self.scope.namespace(),
            *keys,
        ))
    }

    /// Whether `memory`'s ANN cosine `sim` is related by the calibration of
    /// its embedding model; never for a memory without a row or a cold
    /// calibration.
    fn similar(&self, memory: MemoryId, sim: f32) -> bool {
        let Some(row) = scoped_memory(self.rtxn, self.scope, memory) else {
            return false;
        };
        let model = row.embedding_model_fp;
        let mut calibrations = self.calibrations.borrow_mut();
        let calibration = match calibrations.entry(model) {
            std::collections::hash_map::Entry::Occupied(held) => held.into_mut(),
            std::collections::hash_map::Entry::Vacant(slot) => {
                match brain_metadata::read_calibration(
                    self.rtxn,
                    model,
                    SimilarityPopulation::MemoryText,
                ) {
                    Ok(calibration) => slot.insert(calibration),
                    Err(error) => {
                        if self.exact_context().is_some() {
                            self.failure
                                .replace(Some(super::reasoning_read::read_error(error)));
                        }
                        return false;
                    }
                }
            }
        };
        calibration.related(sim)
    }

    fn source_stance(
        &self,
        memory: MemoryId,
        text: &str,
        observation: &Profile,
        sim: f32,
    ) -> (Profile, Stance) {
        let sim = self.similar(memory, sim);
        let fallback = || {
            let profile = Profile::of(text);
            let stance = classify(observation, &profile, sim);
            (profile, stance)
        };
        let Some(ctx) = self.exact_context() else {
            return fallback();
        };
        let Some(source) = scoped_memory(self.rtxn, self.scope, memory) else {
            return fallback();
        };
        let result = (|| {
            let read = ctx.read()?;
            let Some(table) = self.assertion_table(&read) else {
                return Ok(None);
            };
            let cited = source
                .derivation_text(read.subject_keys(), text)
                .map_err(super::reasoning_read::read_error)?;
            table
                .read(self.rtxn, memory, source.subject(), &cited)
                .map_err(super::reasoning_read::read_error)
        })();
        let rows = match result {
            Ok(Some((_, rows))) => rows,
            Ok(None) => return fallback(),
            Err(error) => {
                self.failure.replace(Some(error));
                return fallback();
            }
        };
        let mut supporting = None;
        let mut contradicting = None;
        for assertion in rows.assertions() {
            if assertion.nested() {
                continue;
            }
            let profile = Profile::of_assertion(assertion);
            match classify(observation, &profile, sim) {
                Stance::Supports => {
                    supporting.get_or_insert(profile);
                }
                Stance::Contradicts => {
                    contradicting.get_or_insert(profile);
                }
                _ => {}
            }
        }
        match (supporting, contradicting) {
            (Some(profile), None) => (profile, Stance::Supports),
            (None, Some(profile)) => (profile, Stance::Contradicts),
            (Some(_), Some(_)) => (Profile::of(text), Stance::Undetermined),
            _ => fallback(),
        }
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
/// superseded, or its validity window has closed by `now`. An open end
/// (`None`) never closes; every stated end is an instant, the first
/// representable one included.
fn statement_is_closed(stmt: &Statement, now: u64) -> bool {
    stmt.superseded_by.is_some() || stmt.validity().has_ended_by(now)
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
    asserted: Option<AssertedStance>,
    pub tokens: HashSet<String>,
}

impl StancedItem {
    pub fn new(
        memory_id: MemoryId,
        score: f32,
        stance: Stance,
        time: SourceChronology,
        profile: Profile,
    ) -> Self {
        Self {
            memory_id,
            score,
            stance,
            time,
            asserted: profile.asserted,
            tokens: profile.tokens,
        }
    }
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
        let (profile, stance) = rows.source_stance(id, &text, observation, sim);
        items.push(StancedItem::new(
            id,
            sim.clamp(0.0, 1.0),
            stance,
            time,
            profile,
        ));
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
                        asserted: None,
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

fn render_claim(
    rows: &StanceRows<'_>,
    keys: &dyn EntityKeys,
    stmt: &Statement,
    evidence: &[MemoryId],
) -> Option<(String, Profile)> {
    if let Some(ctx) = rows.exact_context() {
        let result = (|| {
            let read = ctx.read()?;
            let Some(table) = rows.assertion_table(&read) else {
                return Ok(None);
            };
            let texts = TextReader::open(rows.rtxn, read.subject_keys(), rows.scope)
                .map_err(super::reasoning_read::read_error)?;
            for &memory in evidence {
                ctx.check()?;
                let Some(source) = scoped_memory(rows.rtxn, rows.scope, memory) else {
                    continue;
                };
                let Some(text) =
                    memory_text(&texts, memory).map_err(super::reasoning_read::read_error)?
                else {
                    continue;
                };
                let text = source
                    .owned_derivation_text(read.subject_keys(), text)
                    .map_err(super::reasoning_read::read_error)?;
                let Some((_, assertion, _)) = table
                    .read_for_statement(rows.rtxn, &source, stmt.id, &text)
                    .map_err(super::reasoning_read::read_error)?
                else {
                    continue;
                };
                let Some(claim) = CitedClaim::new(&assertion, memory, &text) else {
                    return Ok(None);
                };
                if AssertedStance::from_assertion(&assertion).is_none() {
                    return Ok(None);
                }
                return Ok(Some((
                    claim.text().to_owned(),
                    Profile::of_assertion(&assertion),
                )));
            }
            let claim = render_authored_claim(rows, keys, stmt);
            Ok(claim.map(|text| {
                let profile = Profile::of(&text);
                (text, profile)
            }))
        })();
        return match result {
            Ok(claim) => claim,
            Err(error) => {
                rows.failure.replace(Some(error));
                None
            }
        };
    }
    let claim = render_authored_claim(rows, keys, stmt)?;
    let profile = Profile::of(&claim);
    Some((claim, profile))
}

fn render_authored_claim(
    rows: &StanceRows<'_>,
    keys: &dyn EntityKeys,
    stmt: &Statement,
) -> Option<String> {
    if matches!(
        stmt.object,
        StatementObject::Memory(_) | StatementObject::Statement(_)
    ) {
        return None;
    }
    let subject = evidence::render_subject(rows.rtxn, keys, &stmt.subject, rows.sessions())?;
    let predicate = predicate_words(rows.rtxn, stmt)?;
    let object = evidence::render_object(rows.rtxn, keys, &stmt.object, rows.sessions())?;
    Some(authored_fact_text(
        &subject,
        &predicate,
        &object,
        stmt.polarity,
    ))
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
        let evidence = rows.evidence_memories(stmt);
        if evidence.is_empty() {
            continue;
        }
        let Some((claim, claim_profile)) = render_claim(rows, keys, stmt, &evidence) else {
            continue;
        };
        // Restating the observation is not an inference.
        if !claim_profile.tokens.is_empty() && claim_profile.tokens == src.observation.tokens {
            continue;
        }
        let relevance = src.observation.overlap(&claim_profile.tokens);
        if relevance == 0 {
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
        if let Some(asserted) = &claim_profile.asserted {
            for item in src.stanced {
                if evidence.contains(&item.memory_id)
                    || !item.asserted.as_ref().is_some_and(|other| {
                        asserted.comparable(other) && asserted.polarity != other.polarity
                    })
                    || !claim_profile.topical(&item.tokens, false)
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
    const CONTEXT: &str = "Actually, switch linear-sandbox over to Playwright instead of \
                           Gymnasium; the browser-native actions matter more than we thought.";

    fn fact_valid(from: Option<u64>, to: Option<u64>) -> Statement {
        Statement {
            valid_from_unix_nanos: from,
            valid_to_unix_nanos: to,
            ..Statement::new_root(
                StatementId::new(),
                brain_core::StatementKind::Fact,
                SubjectRef::Entity(brain_core::EntityId::new()),
                brain_core::PredicateId::from(1),
                StatementObject::Value(brain_core::StatementValue::Text("open".into())),
                brain_core::Polarity::Affirmed,
                brain_core::TrustTier::Asserted,
                brain_core::WriterChannel::first_party(1),
                0.9,
                brain_core::EvidenceRef::default(),
                brain_core::ExtractorId::from(0),
                1,
                1,
            )
        }
    }

    /// A stated end closes the statement from that instant on, the first
    /// representable instant included; an open end never closes it.
    #[test]
    fn a_statement_closes_at_every_stated_end_and_never_at_an_open_one() {
        for now in [0, 1, u64::MAX] {
            assert!(
                statement_is_closed(&fact_valid(None, Some(0)), now),
                "now {now}"
            );
            assert!(
                !statement_is_closed(&fact_valid(None, None), now),
                "now {now}"
            );
        }
        let window = fact_valid(Some(10), Some(20));
        assert!(!statement_is_closed(&window, 19));
        assert!(statement_is_closed(&window, 20));
    }

    #[test]
    fn classify_separates_qualified_stance_and_context() {
        let mut observation = Profile::of(OBS);
        observation.asserted = Some(AssertedStance {
            predicate: PredicateSense::Declared(brain_core::PredicateId::from(1)),
            kind: AssertionKind::State,
            polarity: Polarity::Positive,
            recurrence: Recurrence::Single,
        });
        assert_eq!(classify(&observation, &observation, true), Stance::Supports);

        let mut candidate = observation.clone();
        candidate.asserted = Some(AssertedStance {
            predicate: PredicateSense::Declared(brain_core::PredicateId::from(1)),
            kind: AssertionKind::State,
            polarity: Polarity::Negative,
            recurrence: Recurrence::Single,
        });
        assert_eq!(
            classify(&observation, &candidate, true),
            Stance::Contradicts
        );

        candidate.asserted = Some(AssertedStance {
            predicate: PredicateSense::Declared(brain_core::PredicateId::from(1)),
            kind: AssertionKind::State,
            polarity: Polarity::Negative,
            recurrence: Recurrence::Recurring,
        });
        assert_eq!(
            classify(&observation, &candidate, true),
            Stance::Undetermined
        );
        assert_eq!(
            classify(&observation, &Profile::of(CONTEXT), true),
            Stance::Undetermined
        );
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
            obs.topical(&cand, false),
            "topical below the high-similarity gates: {:?} vs {:?}",
            obs.tokens,
            cand
        );
        assert_eq!(
            classify(&obs, &Profile::of("東京の天気は雨です。"), false),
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
        assert!(obs.topical(&salient_tokens("北京的天气不好"), false));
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
    fn tokenisation_splits_words_at_punctuation() {
        let tokens = salient_tokens("linear-sandbox-8001: the OAuth login flow is blocked");
        let expected = [
            "linear", "sandbox", "8001", "the", "oauth", "login", "flow", "blocked",
        ];
        assert_eq!(
            tokens,
            expected
                .into_iter()
                .map(str::to_owned)
                .collect::<HashSet<_>>()
        );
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

    /// A hit sharing no salient token is topical only when its cosine lies
    /// above every sampled arbitrary pair of the space, and never while the
    /// space's calibration is cold, however high the cosine.
    #[test]
    fn a_similarity_alone_is_topical_only_above_the_calibrated_bar() {
        use brain_core::similarity_calibration::SAMPLE;
        let a = MemoryId::pack(0, 3, 0);
        let (_dir, metadata, scope) =
            store_with(&[(a, "The billing team holds a retro every second Friday.")]);
        let obs = Profile::of(OBS);
        let pass = |cosine: f32| {
            let rtxn = metadata.read_txn().expect("rtxn");
            stance_pass(
                &rtxn,
                Some(&fixture_keys()),
                scope,
                &obs,
                &[(a, cosine)],
                2_000,
            )
            .expect("stance pass")
        };
        assert_eq!(
            pass(1.0).unrelated,
            vec![a],
            "a cold calibration decides nothing"
        );

        let wtxn = metadata.write_txn().expect("wtxn");
        let samples: Vec<_> = (0..SAMPLE as u64)
            .map(|draw| brain_metadata::PairSample::new(0.4, draw))
            .collect();
        brain_metadata::observe_calibration(
            &wtxn,
            [0u8; 16],
            SimilarityPopulation::MemoryText,
            &samples,
        )
        .expect("calibrate");
        wtxn.commit().expect("commit");
        assert_eq!(pass(0.4).unrelated, vec![a]);
        assert_eq!(pass(0.41).undetermined, vec![a]);
    }
}
