//! Conflict resolution between two claims in one `(subject, predicate)` cell.
//!
//! Every pair of claims in a cell enters this ladder. The rungs run in a fixed
//! order and each one either decides or passes to the next:
//!
//! 0. **Polarity** — one object named by an actual claim and by a commitment
//!    (an intent, an arrangement, a duty or a permission) is two accounts:
//!    they coexist whatever their polarities. Otherwise the same object
//!    asserted and denied is a contest at once,
//!    scoped to that object and not to the cell, unless world time orders the
//!    two: on a volatile predicate, at one tier, with each claim dated at its
//!    own instant, the later claim holds the object from its start and the
//!    earlier one held it until then. A denial dated after the affirmation
//!    ends the value; an affirmation dated after the denial restores it. A
//!    pair with no order (one instant, an undated side, a stable predicate or
//!    two tiers) stays a contest. A denial of one object beside
//!    an affirmation of another, or beside another denial, coexists; only an
//!    affirmed object the hierarchy places under the denied one goes on to the
//!    later rungs.
//! 1. **Tier** — a higher trust tier wins outright, except against a claim
//!    written through the subject's own delegated channel that names a
//!    different value of a single-valued cell, which yields a contest rather
//!    than losing silently. Tier orders the values of a single-valued cell and
//!    two claims naming one object in any cell. One object named at two tiers
//!    is ordered by tier whichever channel wrote either claim: naming the same
//!    value is no dispute. In a multi-valued cell, claims naming different
//!    objects are different values and all stay current whatever their tiers,
//!    so a contest never reaches the cell's other values.
//! 2. **Refinement** — reached only when the tiers are equal, so a correction
//!    at a higher tier is never filed as evidence for the claim it corrects.
//!    The finer claim holds the cell and the coarser one is implied by it,
//!    whichever side of the pair each sits on.
//! 3. **World time** — a later `valid_from` wins when the predicate is volatile
//!    or when both claims came from one writer channel for one subject. A
//!    `valid_from` in the future is a plan and is not eligible, on either
//!    claim: a plan that retired the fact that is true today would leave the
//!    cell with no member in force.
//! 4. **Contest** — no claim in the cell is current.
//!
//! A verdict names a SIDE of the pair and never an arrival. Two entities
//! merging bring claims that are both already rows into one cell, so a
//! vocabulary of "incoming" and "current" would make whichever claim the
//! caller passed first decide world truth — and the record axis has no vote on
//! the world axis. [`resolve_set`] folds the pairwise verdicts over a whole
//! cell into one standing per claim, and it holds no rule of its own beyond
//! the precedence between outcomes.
//!
//! The ladder reads only what it is given. Confidence is not an input: it is
//! aggregated over evidence, so letting it arbitrate would hand the cell to
//! whichever party writes most often. Decay is not an input: it changes what is
//! reported, never what is current.

use crate::nodes::{
    kinds::Cardinality,
    statement::{StatementObject, SubjectRef},
};
use crate::truth::claim::{ClaimModality, Polarity, TrustTier, WriterChannel};

/// What the ladder is told about the predicate the cell belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PredicateFacts {
    pub cardinality: Cardinality,
    /// The predicate's value legitimately changes over time, so a later
    /// `valid_from` supersedes rather than contests.
    pub volatile: bool,
}

impl PredicateFacts {
    /// A single-valued predicate holds one object per subject, so two differing
    /// objects cannot both be current.
    #[must_use]
    pub const fn single_valued(&self) -> bool {
        matches!(
            self.cardinality,
            Cardinality::OneToOne | Cardinality::ManyToOne
        )
    }
}

/// One side of a resolution, as the ladder sees it.
#[derive(Debug, Clone, Copy)]
pub struct Claim<'a> {
    pub subject: &'a SubjectRef,
    pub object: &'a StatementObject,
    pub polarity: Polarity,
    /// Whether the claim states what holds or a commitment.
    pub modality: ClaimModality,
    pub tier: TrustTier,
    /// When the claim became true in the world. Open-ended if `None`.
    pub valid_from: Option<u64>,
    pub writer: WriterChannel,
}

/// The highest tier among a set of claims, which is what an operation moving a
/// claim's currency must itself hold (§6c).
///
/// Empty means no claim was loaded, which is not the same as no tier: a caller
/// that cannot enumerate a contest must fail closed rather than read this as
/// permission. Mirrors [`TrustTier::derived`], which takes the minimum for the
/// opposite reason — trust never rises through a derivation, and authority never
/// falls through a contest.
#[must_use]
pub fn highest_tier<'a, I: IntoIterator<Item = &'a Claim<'a>>>(claims: I) -> Option<TrustTier> {
    claims.into_iter().map(|c| c.tier).max()
}

/// How much of a cell a contest covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContestScope {
    /// The predicate's value is contested; no claim in the cell is current.
    Cell,
    /// One object is affirmed and denied. Other objects in the cell keep their
    /// currency, so a multi-valued predicate does not lose uninvolved values.
    Object,
}

/// Which rung decided, carried so a caller can report the reason without
/// re-deriving it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rung {
    Polarity = 0,
    Tier = 1,
    Refinement = 2,
    WorldTime = 3,
    Contest = 4,
}

/// Which claim of a pair a verdict names.
///
/// The ladder is handed two claims and names one of them. It never calls
/// either "incoming": an entity merge brings two claims that are both already
/// rows into one cell, so a verdict phrased against arrival would let the
/// caller's argument order decide which value the cell holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
}

impl Side {
    /// The other side. Swapping a pair swaps the side its verdict names and
    /// changes nothing else, which is what makes a run over a set of claims
    /// independent of the order they are given in.
    #[must_use]
    pub const fn flip(self) -> Self {
        match self {
            Self::Left => Self::Right,
            Self::Right => Self::Left,
        }
    }
}

/// What happens to the pair.
///
/// A verdict says which claim holds the cell. What becomes of the claim that
/// does not hold it depends on whether it is already a row, which only the
/// caller knows: a claim not yet written is evidence and never becomes a row,
/// while one already on record is superseded and kept by the record axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// One claim asserted twice: the same object with the same polarity at
    /// equal tiers. No value is displaced and the second assertion is
    /// evidence for the claim it re-asserts.
    OneClaim,
    /// The named claim holds the cell; the other does not.
    Holds(Side),
    /// The named claim is the finer of the two and holds the cell. The coarser
    /// one is implied by it rather than competing with it, so it is evidence
    /// and not a value. Reached only between equal tiers.
    Implies(Side),
    /// Both are current. A multi-valued cell holding distinct objects at any
    /// tiers, or a plan whose time has not arrived.
    Coexist,
    /// The named claim takes the cell over at its own `valid_from`, which has
    /// not come yet: both stay current, and the other claim holds only until
    /// that instant.
    Succeeds(Side),
    /// No claim is current over the contested scope.
    Contested(ContestScope),
}

/// The ladder's verdict, with the rung that produced it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Verdict {
    pub outcome: Outcome,
    pub rung: Rung,
}

impl Verdict {
    const fn at(rung: Rung, outcome: Outcome) -> Self {
        Self { outcome, rung }
    }
}

/// The declared refinement hierarchy over objects, depth-capped by its
/// implementation. Absence of a hierarchy degrades precision, never
/// correctness: with no edges nothing refines anything and the ladder passes to
/// world time.
pub trait Refinement {
    /// Whether `finer` sits under `coarser` in the hierarchy.
    fn refines(&self, finer: &StatementObject, coarser: &StatementObject) -> bool;
}

/// A hierarchy with no declared edges.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoHierarchy;

impl Refinement for NoHierarchy {
    fn refines(&self, _finer: &StatementObject, _coarser: &StatementObject) -> bool {
        false
    }
}

/// Resolve `left` against `right`, both in one `(subject, predicate)` cell.
///
/// The two arguments are positions, not roles. The verdict names a side, and
/// `resolve(a, b)` and `resolve(b, a)` report the same rung and the flipped
/// side — so a caller that holds an unordered set of claims gets one answer
/// however it enumerates them. A write path reads its own claim as `Left` and
/// the row it met as `Right`; a merge path has no such distinction to make.
///
/// `now` is the record-time instant the pair is being decided at, used only to
/// recognise a `valid_from` in the future. The ladder reads nothing else about
/// time and never consults a clock for ordering.
#[must_use]
pub fn resolve(
    left: &Claim<'_>,
    right: &Claim<'_>,
    predicate: &PredicateFacts,
    hierarchy: &impl Refinement,
    now: u64,
) -> Verdict {
    let same_object = left.object == right.object;

    // Rung 0 — modal accounts. A possible, expected, wanted, advised or
    // counterfactual claim is evidence of what was said, never of what holds:
    // it neither displaces nor is displaced by a claim of another value or of
    // another modality, and only the same modal account of one object folds.
    if (!left.modality.is_asserted() || !right.modality.is_asserted())
        && !(same_object && left.modality == right.modality)
    {
        return Verdict::at(Rung::Polarity, Outcome::Coexist);
    }

    // Rung 0 — modality. One object held as an act and as a commitment are
    // different accounts: an intent never affirms the act, a denial of the
    // act never denies the intent, and neither folds into or displaces the
    // other. Different values of one cell meet on the later rungs whatever
    // their modality, so a scheduled value takes the cell over at its start.
    if same_object && left.modality.is_actual() != right.modality.is_actual() {
        return Verdict::at(Rung::Polarity, Outcome::Coexist);
    }

    // Rung 0 — polarity. A denial of the same object contradicts it whatever
    // the cardinality, and is never a re-assertion, unless world time orders
    // the pair into one value's history.
    if same_object && left.polarity != right.polarity {
        return polarity_sequence(left, right, predicate, now).unwrap_or(Verdict::at(
            Rung::Polarity,
            Outcome::Contested(ContestScope::Object),
        ));
    }
    // A denial names a value the subject does not hold, so it can dispute only
    // an affirmation of that value or of a value the hierarchy places under it;
    // the latter pair goes on to the later rungs.
    // It never competes with an affirmation of another value, nor with another
    // denial, in a cell of any cardinality: a value affirmed beside another
    // value denied is one consistent account of the cell, and both claims stay
    // current.
    if !same_object && (left.polarity.is_denied() || right.polarity.is_denied()) {
        let (denied, other) = if left.polarity.is_denied() {
            (left, right)
        } else {
            (right, left)
        };
        let denies_what_other_affirms =
            !other.polarity.is_denied() && hierarchy.refines(other.object, denied.object);
        if !denies_what_other_affirms {
            return Verdict::at(Rung::Polarity, Outcome::Coexist);
        }
    }

    // Rung 1 — tier. Provenance decides, not content, among claims competing
    // for one value: the values of a single-valued cell, or one object named
    // twice. Distinct objects of a multi-valued cell do not compete, so no
    // tier displaces another value there.
    if left.tier != right.tier {
        if !same_object && !predicate.single_valued() {
            return Verdict::at(Rung::Tier, Outcome::Coexist);
        }
        let (holder, loser) = if left.tier > right.tier {
            (Side::Left, right)
        } else {
            (Side::Right, left)
        };
        // The subject's own channel is never defeated silently: a lower-tier
        // claim through it that names a different value of a single-valued
        // cell contests the cell. A pair naming one object disputes nothing —
        // the value the subject's channel states holds either way — so the
        // higher tier orders it in any cell.
        if !same_object
            && predicate.single_valued()
            && loser.writer.is_own_channel_for(loser.subject)
        {
            return Verdict::at(Rung::Tier, Outcome::Contested(ContestScope::Cell));
        }
        return Verdict::at(Rung::Tier, Outcome::Holds(holder));
    }

    // Rung 2 — refinement, at equal tiers only. The finer claim holds the cell
    // from either side of the pair: which of the two was written first decides
    // only what the caller then does with the coarser one, and the ladder is
    // not the party that knows that.
    if same_object {
        return Verdict::at(Rung::Refinement, Outcome::OneClaim);
    }
    if hierarchy.refines(left.object, right.object) {
        return Verdict::at(Rung::Refinement, Outcome::Implies(Side::Left));
    }
    if hierarchy.refines(right.object, left.object) {
        return Verdict::at(Rung::Refinement, Outcome::Implies(Side::Right));
    }

    // A multi-valued predicate holds distinct objects at once.
    if !predicate.single_valued() {
        return Verdict::at(Rung::Refinement, Outcome::Coexist);
    }

    // Rung 3 — world time.
    // Both claims are in one `(subject, predicate)` cell, so they are already
    // about one subject: "the same writer channel for the same subject" is
    // channel identity. One source correcting itself is an update, not a
    // dispute, whether it writes first-party or through a delegation — a
    // dispute needs two sources.
    //
    // Full writer identity includes the delegated subject. Two end users under
    // one credential can contest each other even though their evidence belongs
    // to one source group.
    let one_channel = left.writer.identity() == right.writer.identity();
    if predicate.volatile || one_channel {
        // A future `valid_from` is a plan, not a fact: it is stored and both
        // claims stay current, with read-time eligibility deciding which is in
        // force. A plan that superseded the present claim would retire a fact
        // that is true today — and the plan is ineligible wherever it sits in
        // the pair, so the rung reads both claims rather than one.
        let planned = |c: &Claim<'_>| c.valid_from.is_some_and(|f| f > now);
        if planned(left) || planned(right) {
            // A dated plan follows the claim it is later than: that claim
            // stays in force until the plan's start, and the plan from then.
            if let (Some(l), Some(r)) = (left.valid_from, right.valid_from) {
                if l != r {
                    return Verdict::at(
                        Rung::WorldTime,
                        Outcome::Succeeds(if l > r { Side::Left } else { Side::Right }),
                    );
                }
            }
            return Verdict::at(Rung::WorldTime, Outcome::Coexist);
        }
        // EQUAL `valid_from` carries no ordering and falls through to rung 4.
        // Breaking the tie by record order would let the record axis decide
        // world truth, which §7 and §6c exist to separate — and it would lose a
        // correction silently: no contest row, nothing for a resolve to act on,
        // and nothing in the count.
        if let (Some(l), Some(r)) = (left.valid_from, right.valid_from) {
            if l != r {
                return Verdict::at(
                    Rung::WorldTime,
                    Outcome::Holds(if l > r { Side::Left } else { Side::Right }),
                );
            }
        }
        // One dated claim against one open-ended claim carries no ordering:
        // the cell is contested. So does an equal-instant pair.
    }

    // Rung 4 — contest.
    Verdict::at(Rung::Contest, Outcome::Contested(ContestScope::Cell))
}

/// The order world time gives one object affirmed and denied, when it gives
/// one.
///
/// A volatile value starts and stops holding, so an affirmation and a denial of
/// it dated at distinct instants are its history and not a dispute: the later
/// claim holds the object from its own start, and the earlier one held it
/// until then. A later start in the future is a plan, which takes over at that
/// start while both stay current.
///
/// No order exists, and the pair contests, when the predicate is stable (its
/// value cannot stop holding, so a denial contradicts it), when either claim is
/// undated or both name one instant, or when the tiers differ: a denial is
/// never settled by provenance, and a lower-tier claim never ends a
/// higher-tier one by arriving later.
fn polarity_sequence(
    left: &Claim<'_>,
    right: &Claim<'_>,
    predicate: &PredicateFacts,
    now: u64,
) -> Option<Verdict> {
    if !predicate.volatile || left.tier != right.tier {
        return None;
    }
    let (Some(l), Some(r)) = (left.valid_from, right.valid_from) else {
        return None;
    };
    if l == r {
        return None;
    }
    let (later, start) = if l > r {
        (Side::Left, l)
    } else {
        (Side::Right, r)
    };
    let outcome = if start > now {
        Outcome::Succeeds(later)
    } else {
        Outcome::Holds(later)
    };
    Some(Verdict::at(Rung::WorldTime, outcome))
}

// ---------------------------------------------------------------------------
// A whole cell at once.
// ---------------------------------------------------------------------------

/// One member of a cell being resolved pairwise: a claim, with the contest the
/// record already holds it in.
#[derive(Debug, Clone, Copy)]
pub struct CellMember<'a> {
    pub claim: Claim<'a>,
    /// The scope of a contest already open over this claim on the record.
    ///
    /// A run fed only the cell's `CURRENT` claims cannot find an open
    /// contest, because a contest's own members are not current — so a cell
    /// whose contest was left behind reads as holding a value while the
    /// disagreement stands. An entity merge brings exactly that pair of states
    /// into one cell, which is why the prior contest is an input here rather
    /// than something the run could infer from the claims.
    pub contested: Option<ContestScope>,
}

impl<'a> CellMember<'a> {
    /// A claim the record holds in no contest.
    #[must_use]
    pub const fn uncontested(claim: Claim<'a>) -> Self {
        Self {
            claim,
            contested: None,
        }
    }
}

/// What a run over a whole cell assigns to one of its claims.
///
/// Every variant is a property of the claim and of the rest of the set, never
/// of the order the set was given in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Standing {
    /// No claim in the set holds the cell against it and no contest reaches
    /// it. The only standing a read may report a value from, and a caller must
    /// still check the validity window.
    Current,
    /// A claim that holds the cell defeated it. It is not current, and the
    /// record axis keeps it.
    Displaced,
    /// A finer claim that holds the cell implies it, so it is evidence for
    /// that claim rather than a competing value.
    Implied,
    /// A contest over `scope` reaches it; no claim in that scope is current.
    Contested(ContestScope),
}

/// The result of running the ladder over every pair in one cell.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SetVerdict {
    /// One standing per input claim, in the order the claims were given.
    pub standings: Vec<Standing>,
    /// The widest scope any contest reached, and `None` when no claim in the
    /// cell is contested.
    pub contest: Option<ContestScope>,
    /// The earliest rung that reached a contest, so a polarity contest is
    /// never reported as a bare rung-4 disagreement.
    pub contest_rung: Option<Rung>,
    /// Index pairs the ladder found to be one claim asserted twice.
    ///
    /// Both are reported `Current` here: the two name one object with one
    /// polarity at one tier, so the cell holds ONE value carried by two rows.
    /// They must not both stay current. The caller folds the later-recorded
    /// row into the earlier one and merges its evidence on
    /// `(source_group, memory_id)`; record order is the caller's input, never
    /// the ladder's.
    pub one_claim: Vec<(usize, usize)>,
}

/// The wider of two contest scopes: a cell-scoped contest subsumes an
/// object-scoped one.
const fn widen(prev: Option<ContestScope>, next: ContestScope) -> ContestScope {
    match (prev, next) {
        (Some(ContestScope::Cell), _) | (_, ContestScope::Cell) => ContestScope::Cell,
        _ => ContestScope::Object,
    }
}

/// The earliest rung that reached a contest, which is the one that explains
/// it.
const fn earliest(prev: Option<Rung>, next: Rung) -> Rung {
    match prev {
        Some(p) if (p as u8) <= (next as u8) => p,
        _ => next,
    }
}

/// The `(holder, loser)` index pair a side names within one pairing.
const fn ends(side: Side, left: usize, right: usize) -> (usize, usize) {
    match side {
        Side::Left => (left, right),
        Side::Right => (right, left),
    }
}

/// Run the ladder over every pair in `cell` and fold the verdicts into one
/// standing per claim.
///
/// This is the form an entity merge needs, where both claims of every pair are
/// already rows and neither of them is arriving. It adds no rung: the only
/// rule here beyond [`resolve`] is the precedence between outcomes, and that
/// precedence is forced by what each outcome asserts about currency.
///
/// 1. **A contest wins.** `Contested` says no claim over its scope is current,
///    which nothing else can be true alongside. Its members are the scope's
///    and not the pair's: a cell-scoped contest reaches every claim in the
///    cell, an object-scoped one every claim naming that object.
/// 2. **A contested claim settles nothing.** A defeat counts only from a claim
///    that survived the contest pass, because a claim that is itself no answer
///    cannot be the reason another claim stops being one.
/// 3. **Displaced beats implied.** A claim defeated outright is not merely
///    implied by a finer one.
/// 4. **Nothing left standing is a contest.** If every claim was defeated by
///    another claim in the same cell, the verdicts closed a loop and ordered
///    nothing — which is rung 4's own answer. Refinement and world time each
///    order their own pairs, and a mixture of the two can close such a loop.
///    Left alone the cell would hold no current claim and no contest row, and
///    an `EMPTY` answer may never name a contest as the state that emptied it.
///
/// A single claim is the degenerate case: no pair runs, and it stands as the
/// record already holds it.
///
/// **Caller: entity-merge re-resolution.** After a merge reroutes the merged
/// entity's claims into the survivor's cell, `brain-metadata`'s
/// `statement::cell_resettle` runs this over each cell where rerouted claims
/// meet claims already there, on the merge's own write
/// transaction. Its cell read carries the members of the cell's open contest
/// beside the current claims, because a contest's own members are not
/// current. It records every
/// currency transition and the contest row's prior state in the merge audit,
/// so the unmerge restores them within the grace window.
///
/// A `one_claim` pair comes back with both rows `Current`, and the caller folds
/// the later-recorded row into the earlier one: the later row is `Superseded`
/// by the earlier, and its evidence joins the earlier row's.
///
/// The merge disposes of a `Standing::Implied` claim as it does a `Displaced`
/// one: it becomes `Superseded` by the finer claim that holds the cell, and
/// the record keeps it. That matches the write path, where an incoming finer
/// claim that implies a stored row supersedes that row.
#[must_use]
pub fn resolve_set(
    cell: &[CellMember<'_>],
    predicate: &PredicateFacts,
    hierarchy: &impl Refinement,
    now: u64,
) -> SetVerdict {
    let n = cell.len();
    let mut contested = vec![false; n];
    let mut widest: Option<ContestScope> = None;
    let mut rung: Option<Rung> = None;
    let mut scoped_to_object: Vec<usize> = Vec::new();
    let mut defeats: Vec<(usize, usize, bool)> = Vec::new();
    let mut one_claim: Vec<(usize, usize)> = Vec::new();

    for (i, member) in cell.iter().enumerate() {
        if let Some(scope) = member.contested {
            contested[i] = true;
            widest = Some(widen(widest, scope));
            if scope == ContestScope::Object {
                scoped_to_object.push(i);
            }
        }
    }

    for i in 0..n {
        for j in (i + 1)..n {
            let verdict = resolve(&cell[i].claim, &cell[j].claim, predicate, hierarchy, now);
            match verdict.outcome {
                Outcome::Contested(scope) => {
                    widest = Some(widen(widest, scope));
                    rung = Some(earliest(rung, verdict.rung));
                    if scope == ContestScope::Object {
                        // Only rung 0 scopes a contest to an object and it
                        // fires only when the pair names one object, so
                        // closing over either index covers both.
                        scoped_to_object.push(i);
                    }
                }
                Outcome::Holds(side) => {
                    let (holder, loser) = ends(side, i, j);
                    defeats.push((holder, loser, false));
                }
                Outcome::Implies(side) => {
                    let (holder, loser) = ends(side, i, j);
                    defeats.push((holder, loser, true));
                }
                Outcome::OneClaim => one_claim.push((i, j)),
                Outcome::Coexist | Outcome::Succeeds(_) => {}
            }
        }
    }

    match widest {
        Some(ContestScope::Cell) => contested.iter_mut().for_each(|c| *c = true),
        Some(ContestScope::Object) => {
            for i in &scoped_to_object {
                for j in 0..n {
                    if cell[j].claim.object == cell[*i].claim.object {
                        contested[j] = true;
                    }
                }
            }
        }
        None => {}
    }

    let mut standings: Vec<Standing> = contested
        .iter()
        .map(|c| {
            if *c {
                Standing::Contested(widest.unwrap_or(ContestScope::Cell))
            } else {
                Standing::Current
            }
        })
        .collect();

    for (holder, loser, implied) in defeats {
        if contested[holder] || contested[loser] {
            continue;
        }
        if standings[loser] != Standing::Displaced {
            standings[loser] = if implied {
                Standing::Implied
            } else {
                Standing::Displaced
            };
        }
    }

    let any_defeated = standings
        .iter()
        .any(|s| matches!(s, Standing::Displaced | Standing::Implied));
    if any_defeated && !standings.contains(&Standing::Current) {
        widest = Some(ContestScope::Cell);
        rung = Some(earliest(rung, Rung::Contest));
        standings.fill(Standing::Contested(ContestScope::Cell));
    }

    // A denial is never folded into the claim it denies, and neither is a
    // claim that stopped being an answer for any other reason.
    one_claim
        .retain(|(i, j)| standings[*i] == Standing::Current && standings[*j] == Standing::Current);

    SetVerdict {
        standings,
        contest: widest,
        contest_rung: rung,
        one_claim,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ids::{EntityId, PredicateId};

    fn ent(n: u8) -> StatementObject {
        StatementObject::Entity(EntityId::from_bytes([n; 16]))
    }
    fn subj(n: u8) -> SubjectRef {
        SubjectRef::Entity(EntityId::from_bytes([n; 16]))
    }

    /// A hierarchy of explicit (finer, coarser) pairs.
    struct Edges(Vec<(StatementObject, StatementObject)>);
    impl Refinement for Edges {
        fn refines(&self, finer: &StatementObject, coarser: &StatementObject) -> bool {
            self.0.iter().any(|(f, c)| f == finer && c == coarser)
        }
    }

    const BACKEND: WriterChannel = WriterChannel::first_party(1);

    fn own(s: SubjectRef) -> WriterChannel {
        WriterChannel::delegated(9, 9, s)
    }

    fn single(volatile: bool) -> PredicateFacts {
        PredicateFacts {
            cardinality: Cardinality::OneToOne,
            volatile,
        }
    }
    fn multi() -> PredicateFacts {
        PredicateFacts {
            cardinality: Cardinality::OneToMany,
            volatile: false,
        }
    }
    fn multi_volatile() -> PredicateFacts {
        PredicateFacts {
            cardinality: Cardinality::OneToMany,
            volatile: true,
        }
    }

    struct B<'a> {
        subject: &'a SubjectRef,
        object: &'a StatementObject,
        polarity: Polarity,
        modality: ClaimModality,
        tier: TrustTier,
        valid_from: Option<u64>,
        writer: WriterChannel,
    }
    impl<'a> B<'a> {
        fn new(subject: &'a SubjectRef, object: &'a StatementObject, tier: TrustTier) -> Self {
            Self {
                subject,
                object,
                polarity: Polarity::Affirmed,
                modality: ClaimModality::Actual,
                tier,
                valid_from: None,
                writer: BACKEND,
            }
        }
        fn intended(mut self) -> Self {
            self.modality = ClaimModality::Intended;
            self
        }
        fn denied(mut self) -> Self {
            self.polarity = Polarity::Denied;
            self
        }
        fn from(mut self, t: u64) -> Self {
            self.valid_from = Some(t);
            self
        }
        fn by(mut self, w: WriterChannel) -> Self {
            self.writer = w;
            self
        }
        fn c(&self) -> Claim<'_> {
            Claim {
                subject: self.subject,
                object: self.object,
                polarity: self.polarity,
                modality: self.modality,
                tier: self.tier,
                valid_from: self.valid_from,
                writer: self.writer,
            }
        }
    }

    const NOW: u64 = 1_000;

    // ---- rung 0: polarity ----

    /// A denial of the same object contests it. It is never folded into the
    /// claim it denies, which would strengthen what it contradicts.
    #[test]
    fn a_denial_contests_the_object_it_names() {
        let (s, o) = (subj(1), ent(7));
        let cur = B::new(&s, &o, TrustTier::Observed);
        let inc = B::new(&s, &o, TrustTier::Observed).denied();
        let v = resolve(&inc.c(), &cur.c(), &single(false), &NoHierarchy, NOW);
        assert_eq!(v.rung, Rung::Polarity);
        assert_eq!(v.outcome, Outcome::Contested(ContestScope::Object));
    }

    /// A polarity contest covers the disputed object only, so the other current
    /// values of a multi-valued predicate are untouched.
    #[test]
    fn a_polarity_contest_does_not_void_the_whole_cell() {
        let (s, o) = (subj(1), ent(7));
        let cur = B::new(&s, &o, TrustTier::Observed);
        let inc = B::new(&s, &o, TrustTier::Observed).denied();
        let v = resolve(&inc.c(), &cur.c(), &multi(), &NoHierarchy, NOW);
        assert_eq!(v.outcome, Outcome::Contested(ContestScope::Object));
    }

    /// Polarity runs ahead of tier: a denial is not defeated outright by
    /// provenance, because the two claims are about the same object.
    #[test]
    fn polarity_decides_before_tier() {
        let (s, o) = (subj(1), ent(7));
        let cur = B::new(&s, &o, TrustTier::Curated);
        let inc = B::new(&s, &o, TrustTier::Observed).denied();
        assert_eq!(
            resolve(&inc.c(), &cur.c(), &single(false), &NoHierarchy, NOW).rung,
            Rung::Polarity
        );
    }

    /// "I'm trying to integrate the login module" beside "I never integrated
    /// the login module" at one instant: an intent and a denial of the act
    /// never contest, nor does the act displace or fold into the intent, in
    /// either order and at any tier.
    #[test]
    fn an_intent_and_an_actual_claim_of_one_object_coexist() {
        let (s, o) = (subj(1), ent(7));
        let intent = B::new(&s, &o, TrustTier::Observed).intended();
        let never = B::new(&s, &o, TrustTier::Observed).denied();
        let done = B::new(&s, &o, TrustTier::Curated);
        for actual in [&never, &done] {
            for (left, right) in [(intent.c(), actual.c()), (actual.c(), intent.c())] {
                let verdict = resolve(&left, &right, &single(true), &NoHierarchy, NOW);
                assert_eq!(verdict.outcome, Outcome::Coexist);
            }
        }
        let contested = resolve(&never.c(), &done.c(), &single(true), &NoHierarchy, NOW);
        assert_ne!(contested.outcome, Outcome::Coexist);
    }

    /// Clinical note "Consider switching to Clinic B" beside "she attends
    /// Clinic A", and two advised clinics: a modal claim never takes over,
    /// contests or ends a value of a single-valued cell, in either order and
    /// at any tier, and the same advice told twice folds.
    #[test]
    fn a_modal_claim_coexists_with_every_other_value_and_modality() {
        let (s, a, b) = (subj(1), ent(7), ent(8));
        let attends = B::new(&s, &a, TrustTier::Observed).from(100);
        let mut advised = B::new(&s, &b, TrustTier::Curated).from(200);
        advised.modality = ClaimModality::Recommended;
        let mut advised_same = B::new(&s, &a, TrustTier::Curated);
        advised_same.modality = ClaimModality::Possible;
        for modal in [&advised, &advised_same] {
            for (left, right) in [(modal.c(), attends.c()), (attends.c(), modal.c())] {
                let verdict = resolve(&left, &right, &single(true), &NoHierarchy, NOW);
                assert_eq!(verdict.outcome, Outcome::Coexist);
            }
        }
        let mut other_advice = B::new(&s, &a, TrustTier::Observed);
        other_advice.modality = ClaimModality::Recommended;
        let verdict = resolve(
            &other_advice.c(),
            &advised.c(),
            &single(true),
            &NoHierarchy,
            NOW,
        );
        assert_eq!(verdict.outcome, Outcome::Coexist);
        let mut again = B::new(&s, &b, TrustTier::Curated).from(200);
        again.modality = ClaimModality::Recommended;
        let verdict = resolve(&again.c(), &advised.c(), &single(true), &NoHierarchy, NOW);
        assert_ne!(verdict.outcome, Outcome::Coexist);
    }

    /// "She no longer lives in Berlin", dated after "she lives in Berlin" on a
    /// value that changes over time: the denial holds the object and the
    /// affirmation held it until the denial's start, from either side.
    #[test]
    fn a_later_denial_of_a_volatile_value_ends_the_earlier_affirmation() {
        let (s, o) = (subj(1), ent(7));
        let affirmed = B::new(&s, &o, TrustTier::Observed).from(100);
        let denied = B::new(&s, &o, TrustTier::Observed).denied().from(200);
        for p in [single(true), multi_volatile()] {
            let v = resolve(&denied.c(), &affirmed.c(), &p, &NoHierarchy, NOW);
            assert_eq!(v, Verdict::at(Rung::WorldTime, Outcome::Holds(Side::Left)));
            let v = resolve(&affirmed.c(), &denied.c(), &p, &NoHierarchy, NOW);
            assert_eq!(v, Verdict::at(Rung::WorldTime, Outcome::Holds(Side::Right)));
        }
    }

    /// A value denied and later affirmed again holds from the affirmation.
    #[test]
    fn a_later_affirmation_holds_over_an_earlier_denial() {
        let (s, o) = (subj(1), ent(7));
        let denied = B::new(&s, &o, TrustTier::Observed).denied().from(100);
        let affirmed = B::new(&s, &o, TrustTier::Observed).from(200);
        let v = resolve(&denied.c(), &affirmed.c(), &single(true), &NoHierarchy, NOW);
        assert_eq!(v, Verdict::at(Rung::WorldTime, Outcome::Holds(Side::Right)));
    }

    /// A denial dated in the future is a plan: both stay current and the
    /// affirmation holds until the denial's start.
    #[test]
    fn a_planned_denial_succeeds_the_affirmation_at_its_start() {
        let (s, o) = (subj(1), ent(7));
        let affirmed = B::new(&s, &o, TrustTier::Observed).from(100);
        let denied = B::new(&s, &o, TrustTier::Observed).denied().from(NOW + 500);
        let v = resolve(&denied.c(), &affirmed.c(), &single(true), &NoHierarchy, NOW);
        assert_eq!(
            v,
            Verdict::at(Rung::WorldTime, Outcome::Succeeds(Side::Left))
        );
    }

    /// An affirmation and a denial with nothing to order them contest the
    /// object: one instant, an undated side, a stable predicate or two tiers.
    #[test]
    fn an_affirmation_and_denial_without_a_world_time_order_contest() {
        let (s, o) = (subj(1), ent(7));
        let contest = Verdict::at(Rung::Polarity, Outcome::Contested(ContestScope::Object));
        let cases = [
            (
                B::new(&s, &o, TrustTier::Observed).from(200),
                B::new(&s, &o, TrustTier::Observed).denied().from(200),
                single(true),
            ),
            (
                B::new(&s, &o, TrustTier::Observed),
                B::new(&s, &o, TrustTier::Observed).denied().from(200),
                single(true),
            ),
            (
                B::new(&s, &o, TrustTier::Observed).from(100),
                B::new(&s, &o, TrustTier::Observed).denied(),
                single(true),
            ),
            (
                B::new(&s, &o, TrustTier::Observed).from(100),
                B::new(&s, &o, TrustTier::Observed).denied().from(200),
                single(false),
            ),
            (
                B::new(&s, &o, TrustTier::Observed).from(100),
                B::new(&s, &o, TrustTier::Observed).denied().from(200),
                multi(),
            ),
            (
                B::new(&s, &o, TrustTier::Curated).from(100),
                B::new(&s, &o, TrustTier::Observed).denied().from(200),
                single(true),
            ),
            (
                B::new(&s, &o, TrustTier::Observed).from(100),
                B::new(&s, &o, TrustTier::Curated).denied().from(200),
                single(true),
            ),
        ];
        for (affirmed, denied, p) in &cases {
            for (l, r) in [(affirmed, denied), (denied, affirmed)] {
                assert_eq!(
                    resolve(&l.c(), &r.c(), p, &NoHierarchy, NOW),
                    contest,
                    "{:?}/{:?} {p:?}",
                    l.valid_from,
                    r.valid_from
                );
            }
        }
    }

    /// Over a whole cell, a later denial leaves the earlier affirmation
    /// displaced and the denial current, with no contest.
    #[test]
    fn a_cell_with_a_later_denial_holds_no_contest() {
        let (s, o) = (subj(1), ent(7));
        let built = [
            B::new(&s, &o, TrustTier::Observed).from(100),
            B::new(&s, &o, TrustTier::Observed).denied().from(200),
        ];
        let v = resolve_set(&uncontested_cell(&built), &single(true), &NoHierarchy, NOW);
        assert_eq!(v.contest, None);
        assert_eq!(v.standings, vec![Standing::Displaced, Standing::Current]);
    }

    fn text(value: &str) -> StatementObject {
        StatementObject::Value(crate::nodes::statement::StatementValue::Text(value.into()))
    }

    /// One memory states the value a single-valued cell holds and the value it
    /// does not: a meeting time and the time it is not, an agreed amount and
    /// the amount it replaced, a chosen option and the one passed over. The
    /// denial is consistent with the affirmation, so both stay current and no
    /// contest opens, whichever tier, writer or side of the pair each sits on.
    #[test]
    fn a_denied_value_never_contests_the_value_affirmed_beside_it() {
        let s = subj(1);
        for (held, ruled_out) in [
            (text("T09:30"), text("T09:00")),
            (text("30 days"), text("60 days")),
            (ent(30), ent(31)),
        ] {
            for (held_tier, denied_tier) in [
                (TrustTier::Observed, TrustTier::Observed),
                (TrustTier::Reported, TrustTier::Curated),
                (TrustTier::Curated, TrustTier::Reported),
            ] {
                let affirmed = B::new(&s, &held, held_tier).from(500);
                let denied = B::new(&s, &ruled_out, denied_tier).from(500).denied();
                for predicate in [single(false), single(true), multi()] {
                    for (l, r) in [(&affirmed, &denied), (&denied, &affirmed)] {
                        let v = resolve(&l.c(), &r.c(), &predicate, &NoHierarchy, NOW);
                        assert_eq!(v.rung, Rung::Polarity, "{held:?} / {ruled_out:?}");
                        assert_eq!(v.outcome, Outcome::Coexist, "{held:?} / {ruled_out:?}");
                    }
                }
                let built = [affirmed, denied];
                let set = resolve_set(&uncontested_cell(&built), &single(false), &NoHierarchy, NOW);
                assert_eq!(set.standings, vec![Standing::Current; 2]);
                assert_eq!(set.contest, None);
            }
        }
    }

    /// Two denials of different values both hold: ruling out two values says
    /// nothing about which value the cell holds.
    #[test]
    fn two_denials_of_different_values_coexist() {
        let s = subj(1);
        let (a, b) = (text("gate 9"), text("gate 12"));
        let first = B::new(&s, &a, TrustTier::Observed).denied();
        let second = B::new(&s, &b, TrustTier::Observed).denied();
        let v = resolve(&first.c(), &second.c(), &single(false), &NoHierarchy, NOW);
        assert_eq!(v.outcome, Outcome::Coexist);
    }

    /// Denying a coarser value contradicts affirming a value under it, so that
    /// pair is not waved through by polarity; denying the finer value beside
    /// the coarser one is consistent and coexists.
    #[test]
    fn a_denial_reaches_an_affirmed_value_the_hierarchy_places_under_it() {
        let s = subj(1);
        let (narrow, wide) = (ent(10), ent(11));
        let h = Edges(vec![(narrow.clone(), wide.clone())]);
        let affirmed_narrow = B::new(&s, &narrow, TrustTier::Observed);
        let denied_wide = B::new(&s, &wide, TrustTier::Observed).denied();
        let v = resolve(
            &affirmed_narrow.c(),
            &denied_wide.c(),
            &single(false),
            &h,
            NOW,
        );
        assert_ne!(v.outcome, Outcome::Coexist);
        assert_ne!(v.rung, Rung::Polarity);

        let affirmed_wide = B::new(&s, &wide, TrustTier::Observed);
        let denied_narrow = B::new(&s, &narrow, TrustTier::Observed).denied();
        let v = resolve(
            &affirmed_wide.c(),
            &denied_narrow.c(),
            &single(false),
            &h,
            NOW,
        );
        assert_eq!(v.outcome, Outcome::Coexist);
    }

    // ---- rung 1: tier ----

    /// A correction at a higher tier wins outright rather than being filed as
    /// evidence for the narrower claim it corrects.
    #[test]
    fn a_higher_tier_correction_is_not_absorbed() {
        let s = subj(1);
        let (narrow, wide) = (ent(10), ent(11)); // narrow refines wide
        let h = Edges(vec![(narrow.clone(), wide.clone())]);
        let cur = B::new(&s, &narrow, TrustTier::Observed);
        let inc = B::new(&s, &wide, TrustTier::Asserted);
        let v = resolve(&inc.c(), &cur.c(), &single(false), &h, NOW);
        assert_eq!(v.rung, Rung::Tier, "tier must decide before refinement");
        assert_eq!(v.outcome, Outcome::Holds(Side::Left));
    }

    /// At equal tiers the same pair absorbs: the coarser claim is implied by the
    /// finer one already recorded.
    #[test]
    fn at_equal_tiers_the_coarser_claim_is_absorbed() {
        let s = subj(1);
        let (narrow, wide) = (ent(10), ent(11));
        let h = Edges(vec![(narrow.clone(), wide.clone())]);
        let cur = B::new(&s, &narrow, TrustTier::Observed);
        let inc = B::new(&s, &wide, TrustTier::Observed);
        let v = resolve(&inc.c(), &cur.c(), &single(false), &h, NOW);
        assert_eq!(v.rung, Rung::Refinement);
        assert_eq!(
            v.outcome,
            Outcome::Implies(Side::Right),
            "the finer claim is the right one here, and it holds the cell"
        );
    }

    /// A claim from the subject's own channel is never defeated silently: the
    /// party holding ground truth can always force a visible contest.
    #[test]
    fn the_subjects_own_channel_never_loses_silently() {
        let s = subj(1);
        let (backend_value, subject_value) = (ent(20), ent(21));
        let cur = B::new(&s, &backend_value, TrustTier::Asserted);
        let inc = B::new(&s, &subject_value, TrustTier::Observed).by(own(s));
        let v = resolve(&inc.c(), &cur.c(), &single(false), &NoHierarchy, NOW);
        assert_eq!(v.rung, Rung::Tier);
        assert_eq!(
            v.outcome,
            Outcome::Contested(ContestScope::Cell),
            "a backend assertion must not silently defeat the subject"
        );
    }

    /// The exception protects the subject's channel wherever it sits in the
    /// pair, not only on one side of it.
    #[test]
    fn the_exception_holds_when_the_subject_claim_is_the_current_one() {
        let s = subj(1);
        let (subject_value, backend_value) = (ent(21), ent(20));
        let cur = B::new(&s, &subject_value, TrustTier::Observed).by(own(s));
        let inc = B::new(&s, &backend_value, TrustTier::Asserted);
        let v = resolve(&inc.c(), &cur.c(), &single(false), &NoHierarchy, NOW);
        assert_eq!(v.outcome, Outcome::Contested(ContestScope::Cell));
    }

    /// Different objects of a multi-valued cell are different values: a
    /// higher tier displaces none of them, from either side of the pair, and
    /// the subject's own channel has nothing to contest. A whole cell of mixed
    /// tiers stays current.
    #[test]
    fn multi_valued_higher_tier_keeps_both() {
        let s = subj(1);
        let (a, b, c) = (ent(20), ent(21), ent(22));
        let high = B::new(&s, &a, TrustTier::Curated);
        let low = B::new(&s, &b, TrustTier::Reported);
        for (l, r) in [(&high, &low), (&low, &high)] {
            let v = resolve(&l.c(), &r.c(), &multi(), &NoHierarchy, NOW);
            assert_eq!(v.rung, Rung::Tier);
            assert_eq!(v.outcome, Outcome::Coexist);
        }

        let own_low = B::new(&s, &b, TrustTier::Observed).by(own(s));
        let v = resolve(&high.c(), &own_low.c(), &multi(), &NoHierarchy, NOW);
        assert_eq!(
            v.outcome,
            Outcome::Coexist,
            "no value was displaced, so the subject's channel contests nothing"
        );

        let mid = B::new(&s, &c, TrustTier::Asserted);
        let built = [high, low, mid];
        let set = resolve_set(&uncontested_cell(&built), &multi(), &NoHierarchy, NOW);
        assert_eq!(set.standings, vec![Standing::Current; 3]);
        assert_eq!(set.contest, None);
        assert!(set.one_claim.is_empty());
    }

    /// In a single-valued cell the higher tier holds the cell and the other
    /// value is displaced, from either side of the pair and in a whole-cell run.
    #[test]
    fn single_valued_higher_tier_supersedes() {
        let s = subj(1);
        let (a, b) = (ent(20), ent(21));
        let high = B::new(&s, &a, TrustTier::Curated);
        let low = B::new(&s, &b, TrustTier::Reported);
        let v = resolve(&high.c(), &low.c(), &single(false), &NoHierarchy, NOW);
        assert_eq!(v.rung, Rung::Tier);
        assert_eq!(v.outcome, Outcome::Holds(Side::Left));
        let v = resolve(&low.c(), &high.c(), &single(false), &NoHierarchy, NOW);
        assert_eq!(v.outcome, Outcome::Holds(Side::Right));

        let built = [low, high];
        let set = resolve_set(&uncontested_cell(&built), &single(false), &NoHierarchy, NOW);
        assert_eq!(set.standings, vec![Standing::Displaced, Standing::Current]);
        assert_eq!(set.contest, None);
    }

    /// One object named twice at different tiers is one value: the higher tier
    /// holds it in a multi-valued cell as in a single-valued one.
    #[test]
    fn one_object_at_two_tiers_is_ordered_by_tier_in_a_multi_valued_cell() {
        let (s, o) = (subj(1), ent(7));
        let high = B::new(&s, &o, TrustTier::Asserted);
        let low = B::new(&s, &o, TrustTier::Observed);
        let v = resolve(&low.c(), &high.c(), &multi(), &NoHierarchy, NOW);
        assert_eq!(v.rung, Rung::Tier);
        assert_eq!(v.outcome, Outcome::Holds(Side::Right));
    }

    /// In a multi-valued cell, the subject's own channel naming one object at a
    /// lower tier than another claim naming that object is ordered by tier, not
    /// contested: the value it states holds either way, and the cell's other
    /// objects stay current.
    #[test]
    fn multi_valued_same_object_own_channel_is_ordered_not_contested() {
        let s = subj(1);
        let (shared, other) = (ent(7), ent(8));
        let high = B::new(&s, &shared, TrustTier::Asserted);
        let own_low = B::new(&s, &shared, TrustTier::Observed).by(own(s));

        let v = resolve(&own_low.c(), &high.c(), &multi(), &NoHierarchy, NOW);
        assert_eq!(v.rung, Rung::Tier);
        assert_eq!(v.outcome, Outcome::Holds(Side::Right));
        let v = resolve(&high.c(), &own_low.c(), &multi(), &NoHierarchy, NOW);
        assert_eq!(v.outcome, Outcome::Holds(Side::Left));

        let untouched = B::new(&s, &other, TrustTier::Reported);
        let built = [own_low, high, untouched];
        let set = resolve_set(&uncontested_cell(&built), &multi(), &NoHierarchy, NOW);
        assert_eq!(set.contest, None, "no object of the cell is in dispute");
        assert_eq!(
            set.standings,
            vec![Standing::Displaced, Standing::Current, Standing::Current],
            "the higher tier holds the shared object and the other value stays current"
        );
        assert!(set.one_claim.is_empty());
    }

    /// In a single-valued cell, the subject's own channel naming the value a
    /// higher-tier claim also names disputes nothing: tier orders the pair from
    /// either side, and the cell holds that value uncontested.
    #[test]
    fn single_valued_same_object_own_channel_is_ordered_not_contested() {
        let (s, shared) = (subj(1), ent(7));
        let high = B::new(&s, &shared, TrustTier::Asserted);
        let own_low = B::new(&s, &shared, TrustTier::Observed).by(own(s));

        let v = resolve(&own_low.c(), &high.c(), &single(false), &NoHierarchy, NOW);
        assert_eq!(v.rung, Rung::Tier);
        assert_eq!(v.outcome, Outcome::Holds(Side::Right));
        let v = resolve(&high.c(), &own_low.c(), &single(false), &NoHierarchy, NOW);
        assert_eq!(v.rung, Rung::Tier);
        assert_eq!(v.outcome, Outcome::Holds(Side::Left));

        let built = [own_low, high];
        let set = resolve_set(&uncontested_cell(&built), &single(false), &NoHierarchy, NOW);
        assert_eq!(set.contest, None, "naming the same value is no dispute");
        assert_eq!(set.standings, vec![Standing::Displaced, Standing::Current]);
        assert!(set.one_claim.is_empty());
    }

    /// In a single-valued cell, the subject's own channel naming a different
    /// value than a higher-tier claim contests the whole cell from either side
    /// of the pair, and in a whole-cell run no value stays current.
    #[test]
    fn single_valued_different_object_own_channel_contests_the_cell() {
        let s = subj(1);
        let (backend_value, subject_value) = (ent(20), ent(21));
        let high = B::new(&s, &backend_value, TrustTier::Asserted);
        let own_low = B::new(&s, &subject_value, TrustTier::Observed).by(own(s));

        for (l, r) in [(&own_low, &high), (&high, &own_low)] {
            let v = resolve(&l.c(), &r.c(), &single(false), &NoHierarchy, NOW);
            assert_eq!(v.rung, Rung::Tier);
            assert_eq!(v.outcome, Outcome::Contested(ContestScope::Cell));
        }

        let built = [own_low, high];
        let set = resolve_set(&uncontested_cell(&built), &single(false), &NoHierarchy, NOW);
        assert!(
            set.contest.is_some(),
            "the subject's channel forces a contest"
        );
        assert!(!set.standings.contains(&Standing::Current));
    }

    /// A delegated channel for a different subject carries no exception.
    #[test]
    fn a_channel_for_another_subject_loses_normally() {
        let (s, other) = (subj(1), subj(2));
        let (a, b) = (ent(20), ent(21));
        let cur = B::new(&s, &a, TrustTier::Asserted);
        let inc = B::new(&s, &b, TrustTier::Observed).by(own(other));
        let v = resolve(&inc.c(), &cur.c(), &single(false), &NoHierarchy, NOW);
        assert_eq!(v.outcome, Outcome::Holds(Side::Right));
    }

    // ---- rung 2: refinement ----

    #[test]
    fn the_same_object_at_equal_tiers_is_a_re_assertion() {
        let (s, o) = (subj(1), ent(7));
        let cur = B::new(&s, &o, TrustTier::Observed);
        let inc = B::new(&s, &o, TrustTier::Observed);
        let v = resolve(&inc.c(), &cur.c(), &single(false), &NoHierarchy, NOW);
        assert_eq!(v.outcome, Outcome::OneClaim);
    }

    /// The finer claim holds the cell from either side of the pair.
    ///
    /// Replaces a pair of tests that asserted a SUPERSEDE when the finer claim
    /// was passed first and an ABSORB when it was passed second. Those are two
    /// dispositions of the coarser claim, not two verdicts: a claim that is not
    /// yet a row is folded as evidence and never written, while one already on
    /// record is superseded and kept. Which it is, is the caller's fact and not
    /// the ladder's — and a merge, where both are rows, is where reading it off
    /// argument order would have let the record axis pick the cell's value.
    #[test]
    fn the_finer_claim_holds_the_cell_from_either_side() {
        let s = subj(1);
        let (narrow, wide) = (ent(10), ent(11));
        let h = Edges(vec![(narrow.clone(), wide.clone())]);
        let fine = B::new(&s, &narrow, TrustTier::Observed);
        let coarse = B::new(&s, &wide, TrustTier::Observed);
        let p = single(false);

        let left = resolve(&fine.c(), &coarse.c(), &p, &h, NOW);
        assert_eq!(left.rung, Rung::Refinement);
        assert_eq!(left.outcome, Outcome::Implies(Side::Left));

        let right = resolve(&coarse.c(), &fine.c(), &p, &h, NOW);
        assert_eq!(right.rung, Rung::Refinement);
        assert_eq!(
            right.outcome,
            Outcome::Implies(Side::Right),
            "swapping the pair must flip the side and change nothing else"
        );
    }

    /// Two claims asserting the same instant carry no world-time ordering, so
    /// the pair must reach rung 4 and contest. Deciding it by arrival would make
    /// the record axis settle world truth and would discard a correction with no
    /// conflict row to act on. Asserts the RUNG, so a regression that contests
    /// for some other reason still fails.
    #[test]
    fn an_equal_valid_from_carries_no_ordering_and_contests_at_rung_four() {
        let s = subj(1);
        let (a, b) = (ent(10), ent(11));
        let at = NOW - 1_000;
        let cur = B::new(&s, &a, TrustTier::Asserted).from(at);
        let inc = B::new(&s, &b, TrustTier::Asserted).from(at);
        let v = resolve(&inc.c(), &cur.c(), &single(true), &NoHierarchy, NOW);
        assert_eq!(
            v.rung,
            Rung::Contest,
            "equality must not decide at world time"
        );
        assert_eq!(v.outcome, Outcome::Contested(ContestScope::Cell));
    }

    /// The control for the test above: one nanosecond of difference is a real
    /// ordering and must still decide at rung 3, so the fix did not disable the
    /// rung it was narrowing.
    #[test]
    fn one_nanosecond_of_difference_still_decides_at_world_time() {
        let s = subj(1);
        let (a, b) = (ent(10), ent(11));
        let at = NOW - 1_000;
        let cur = B::new(&s, &a, TrustTier::Asserted).from(at);
        let inc = B::new(&s, &b, TrustTier::Asserted).from(at + 1);
        let v = resolve(&inc.c(), &cur.c(), &single(true), &NoHierarchy, NOW);
        assert_eq!(v.rung, Rung::WorldTime);
        assert_eq!(v.outcome, Outcome::Holds(Side::Left));
    }

    /// With no declared hierarchy nothing refines anything, so precision
    /// degrades and correctness does not: the pair reaches a later rung.
    #[test]
    fn absence_of_a_hierarchy_contests_rather_than_guesses() {
        let s = subj(1);
        let (a, b) = (ent(10), ent(11));
        let cur = B::new(&s, &a, TrustTier::Observed);
        let inc = B::new(&s, &b, TrustTier::Observed);
        let v = resolve(&inc.c(), &cur.c(), &single(false), &NoHierarchy, NOW);
        assert_eq!(v.outcome, Outcome::Contested(ContestScope::Cell));
    }

    /// Distinct objects on a multi-valued predicate are both current.
    #[test]
    fn a_multi_valued_predicate_holds_distinct_objects() {
        let s = subj(1);
        let (a, b) = (ent(10), ent(11));
        let cur = B::new(&s, &a, TrustTier::Observed);
        let inc = B::new(&s, &b, TrustTier::Observed);
        let v = resolve(&inc.c(), &cur.c(), &multi(), &NoHierarchy, NOW);
        assert_eq!(v.outcome, Outcome::Coexist);
    }

    // ---- rung 3: world time ----

    #[test]
    fn a_volatile_predicate_takes_the_later_valid_from() {
        let s = subj(1);
        let (old, new) = (ent(10), ent(11));
        let cur = B::new(&s, &old, TrustTier::Observed).from(100);
        let inc = B::new(&s, &new, TrustTier::Observed).from(200);
        let v = resolve(&inc.c(), &cur.c(), &single(true), &NoHierarchy, NOW);
        assert_eq!(v.rung, Rung::WorldTime);
        assert_eq!(v.outcome, Outcome::Holds(Side::Left));
    }

    /// A backdated claim does not displace one that is true later.
    #[test]
    fn a_backdated_claim_does_not_displace_a_later_one() {
        let s = subj(1);
        let (later, earlier) = (ent(10), ent(11));
        let cur = B::new(&s, &later, TrustTier::Observed).from(200);
        let inc = B::new(&s, &earlier, TrustTier::Observed).from(100);
        let v = resolve(&inc.c(), &cur.c(), &single(true), &NoHierarchy, NOW);
        assert_eq!(v.outcome, Outcome::Holds(Side::Right));
    }

    /// A subject correcting itself through one channel is an update, not a
    /// dispute — even on a predicate nobody declared volatile. Every write in a
    /// hosted deployment is observed by construction, so without this the
    /// commonest write in the system would be terminal.
    #[test]
    fn one_channel_updating_one_subject_supersedes_without_volatile() {
        let s = subj(1);
        let (old, new) = (ent(10), ent(11));
        let w = own(s);
        let cur = B::new(&s, &old, TrustTier::Observed).from(100).by(w);
        let inc = B::new(&s, &new, TrustTier::Observed).from(200).by(w);
        let v = resolve(&inc.c(), &cur.c(), &single(false), &NoHierarchy, NOW);
        assert_eq!(v.rung, Rung::WorldTime);
        assert_eq!(v.outcome, Outcome::Holds(Side::Left));
    }

    /// A first-party writer correcting its own earlier claim is an update, not
    /// a dispute. Requiring a delegation here would make the commonest write in
    /// a hosted deployment terminal for every writer that does not pass
    /// `act_as`.
    #[test]
    fn a_first_party_writer_correcting_itself_supersedes() {
        let s = subj(1);
        let (old_v, new_v) = (ent(10), ent(11));
        let cur = B::new(&s, &old_v, TrustTier::Asserted).from(100);
        let inc = B::new(&s, &new_v, TrustTier::Asserted).from(200);
        let v = resolve(&inc.c(), &cur.c(), &single(false), &NoHierarchy, NOW);
        assert_eq!(v.rung, Rung::WorldTime);
        assert_eq!(v.outcome, Outcome::Holds(Side::Left));
    }

    /// Two different channels on a non-volatile predicate is a dispute.
    #[test]
    fn two_channels_on_a_non_volatile_predicate_contest() {
        let s = subj(1);
        let (a, b) = (ent(10), ent(11));
        let cur = B::new(&s, &a, TrustTier::Observed).from(100).by(own(s));
        let inc = B::new(&s, &b, TrustTier::Observed)
            .from(200)
            .by(WriterChannel::delegated(42, 42, s));
        let v = resolve(&inc.c(), &cur.c(), &single(false), &NoHierarchy, NOW);
        assert_eq!(v.outcome, Outcome::Contested(ContestScope::Cell));
    }

    /// End users under one credential can dispute each other while contributing
    /// only one source of corroboration.
    #[test]
    fn two_end_users_under_one_principal_contest() {
        let s = subj(1);
        let (old_v, new_v) = (ent(10), ent(11));
        let alice = WriterChannel::delegated(7, 70, subj(2));
        let bob = WriterChannel::delegated(7, 71, subj(3));
        assert_ne!(alice.identity(), bob.identity());
        assert_eq!(alice.source_group(), bob.source_group());

        let cur = B::new(&s, &old_v, TrustTier::Observed).from(100).by(alice);
        let inc = B::new(&s, &new_v, TrustTier::Observed).from(200).by(bob);
        let v = resolve(&inc.c(), &cur.c(), &single(false), &NoHierarchy, NOW);
        assert_eq!(v.rung, Rung::Contest);
        assert_eq!(v.outcome, Outcome::Contested(ContestScope::Cell));
    }

    /// Announcing a plan must not retire the fact that is true today: a
    /// `valid_from` in the future is stored and both claims stay current.
    #[test]
    fn a_future_valid_from_does_not_retire_the_present_claim() {
        let s = subj(1);
        let (here, planned) = (ent(10), ent(11));
        let cur = B::new(&s, &here, TrustTier::Observed).from(100);
        let inc = B::new(&s, &planned, TrustTier::Observed).from(NOW + 500);
        let v = resolve(&inc.c(), &cur.c(), &single(true), &NoHierarchy, NOW);
        assert_eq!(v.rung, Rung::WorldTime);
        assert_eq!(
            v.outcome,
            Outcome::Succeeds(Side::Left),
            "a plan neither supersedes nor contests the present claim; it follows it"
        );
    }

    /// A dated plan later than the present claim succeeds it at the plan's
    /// start, from either side of the pair.
    #[test]
    fn a_dated_plan_succeeds_the_present_claim_at_its_start() {
        let s = subj(1);
        let (here, planned) = (ent(10), ent(11));
        let cur = B::new(&s, &here, TrustTier::Observed).from(100);
        let inc = B::new(&s, &planned, TrustTier::Observed).from(NOW + 500);
        let v = resolve(&inc.c(), &cur.c(), &single(true), &NoHierarchy, NOW);
        assert_eq!(v.outcome, Outcome::Succeeds(Side::Left));
        let v = resolve(&cur.c(), &inc.c(), &single(true), &NoHierarchy, NOW);
        assert_eq!(v.outcome, Outcome::Succeeds(Side::Right));
    }

    /// An ordering that does not exist is not invented: one dated claim against
    /// one open-ended claim contests.
    #[test]
    fn a_missing_valid_from_contests_rather_than_assuming_order() {
        let s = subj(1);
        let (a, b) = (ent(10), ent(11));
        let cur = B::new(&s, &a, TrustTier::Observed).from(100);
        let inc = B::new(&s, &b, TrustTier::Observed);
        let v = resolve(&inc.c(), &cur.c(), &single(true), &NoHierarchy, NOW);
        assert_eq!(v.rung, Rung::Contest);
        assert_eq!(v.outcome, Outcome::Contested(ContestScope::Cell));
    }

    // ---- ordering properties ----

    /// Tier is strictly ordered, so the rung has a total order to decide on.
    #[test]
    fn tiers_are_ordered_from_reported_to_curated() {
        assert!(TrustTier::Reported < TrustTier::Observed);
        assert!(TrustTier::Observed < TrustTier::Asserted);
        assert!(TrustTier::Asserted < TrustTier::Curated);
    }

    /// Rung 3 is commutative in its verdict: swapping the pair swaps the
    /// winner and nothing else.
    #[test]
    fn world_time_is_order_independent() {
        let s = subj(1);
        let (a, b) = (ent(10), ent(11));
        let early = B::new(&s, &a, TrustTier::Observed).from(100);
        let late = B::new(&s, &b, TrustTier::Observed).from(200);
        let p = single(true);
        assert_eq!(
            resolve(&late.c(), &early.c(), &p, &NoHierarchy, NOW).outcome,
            Outcome::Holds(Side::Left)
        );
        assert_eq!(
            resolve(&early.c(), &late.c(), &p, &NoHierarchy, NOW).outcome,
            Outcome::Holds(Side::Right)
        );
    }

    /// Confidence is not an input, so it cannot be smuggled in: the ladder's
    /// signature has no place for it. This test documents the absence by
    /// construction — `Claim` carries no confidence field.
    #[test]
    fn the_ladder_reads_no_confidence() {
        let _ = PredicateId::from(1u32);
        // `Claim` is exhaustively constructed in `B::c`; adding a confidence
        // field there would fail to compile without a deliberate change here.
    }

    /// The ladder is a function of an UNORDERED pair: swapping the two reports
    /// the same rung and the flipped side, at every rung.
    ///
    /// This is what lets a run over a set of claims answer the same however the
    /// set is enumerated, and nothing asserted it before — which is why the
    /// merge path, where both claims of every pair are already rows, could not
    /// use the ladder at all.
    #[test]
    fn swapping_the_pair_flips_the_side_and_changes_nothing_else() {
        let s = subj(1);
        let (a, b, o) = (ent(10), ent(11), ent(7));
        let h = Edges(vec![(a.clone(), b.clone())]);

        let cases = vec![
            // rung 0 — one object affirmed and denied
            (
                B::new(&s, &o, TrustTier::Observed),
                B::new(&s, &o, TrustTier::Observed).denied(),
                single(false),
            ),
            // rung 0 passed to world time — a later denial of a volatile value
            (
                B::new(&s, &o, TrustTier::Observed).from(100),
                B::new(&s, &o, TrustTier::Observed).denied().from(200),
                single(true),
            ),
            // rung 1 — unequal tiers
            (
                B::new(&s, &a, TrustTier::Curated),
                B::new(&s, &b, TrustTier::Observed),
                single(false),
            ),
            // rung 1 — unequal tiers over distinct objects of a multi-valued cell
            (
                B::new(&s, &a, TrustTier::Curated),
                B::new(&s, &b, TrustTier::Observed),
                multi(),
            ),
            // rung 1's exception — the subject's own channel on the losing side
            (
                B::new(&s, &a, TrustTier::Asserted),
                B::new(&s, &b, TrustTier::Observed).by(own(s)),
                single(false),
            ),
            // rung 1 — the subject's own channel naming the same object lower
            (
                B::new(&s, &o, TrustTier::Asserted),
                B::new(&s, &o, TrustTier::Observed).by(own(s)),
                single(false),
            ),
            // rung 2 — one object asserted twice
            (
                B::new(&s, &o, TrustTier::Observed),
                B::new(&s, &o, TrustTier::Observed),
                single(false),
            ),
            // rung 2 — refinement
            (
                B::new(&s, &a, TrustTier::Observed),
                B::new(&s, &b, TrustTier::Observed),
                single(false),
            ),
            // rung 2 — a multi-valued cell
            (
                B::new(&s, &a, TrustTier::Observed),
                B::new(&s, &b, TrustTier::Observed),
                multi(),
            ),
            // rung 3 — a real world-time ordering
            (
                B::new(&s, &a, TrustTier::Observed).from(200),
                B::new(&s, &b, TrustTier::Observed).from(100),
                single(true),
            ),
            // rung 3 — a plan on one side
            (
                B::new(&s, &a, TrustTier::Observed).from(100),
                B::new(&s, &b, TrustTier::Observed).from(NOW + 500),
                single(true),
            ),
            // rung 4 — equal instants
            (
                B::new(&s, &a, TrustTier::Observed).from(100),
                B::new(&s, &b, TrustTier::Observed).from(100),
                single(true),
            ),
            // rung 4 — one dated claim against one open-ended one
            (
                B::new(&s, &a, TrustTier::Observed).from(100),
                B::new(&s, &b, TrustTier::Observed),
                single(true),
            ),
        ];

        for (i, (l, r, p)) in cases.iter().enumerate() {
            let fwd = resolve(&l.c(), &r.c(), p, &h, NOW);
            let rev = resolve(&r.c(), &l.c(), p, &h, NOW);
            assert_eq!(
                fwd.rung, rev.rung,
                "case {i}: the rung must not depend on argument order"
            );
            let mirrored = match fwd.outcome {
                Outcome::Holds(side) => Outcome::Holds(side.flip()),
                Outcome::Implies(side) => Outcome::Implies(side.flip()),
                symmetric => symmetric,
            };
            assert_eq!(
                rev.outcome, mirrored,
                "case {i}: swapping the pair must only flip the side"
            );
        }
    }

    /// A plan is ineligible wherever it sits in the pair.
    ///
    /// The rung read one side only, so a plan arriving against a present fact
    /// coexisted with it while a present fact arriving against a stored plan
    /// was retired by it — the one outcome rung 3 exists to forbid, reachable
    /// from the side nothing tested.
    #[test]
    fn a_plan_is_ineligible_on_either_side_of_the_pair() {
        let s = subj(1);
        let (here, planned) = (ent(10), ent(11));
        let present = B::new(&s, &here, TrustTier::Observed).from(100);
        let plan = B::new(&s, &planned, TrustTier::Observed).from(NOW + 500);
        let p = single(true);

        let v = resolve(&plan.c(), &present.c(), &p, &NoHierarchy, NOW);
        assert_eq!(v.rung, Rung::WorldTime);
        assert_eq!(v.outcome, Outcome::Succeeds(Side::Left));

        let v = resolve(&present.c(), &plan.c(), &p, &NoHierarchy, NOW);
        assert_eq!(v.rung, Rung::WorldTime);
        assert_eq!(
            v.outcome,
            Outcome::Succeeds(Side::Right),
            "a plan must not retire the fact that is true today, from either side"
        );
    }

    // ---- a whole cell at once ----

    /// Every permutation of `0..n`. The property is over orders, so the test
    /// takes all of them rather than a sample.
    fn permutations(n: usize) -> Vec<Vec<usize>> {
        if n == 0 {
            return vec![Vec::new()];
        }
        let mut out = Vec::new();
        for shorter in permutations(n - 1) {
            for slot in 0..=shorter.len() {
                let mut p = shorter.clone();
                p.insert(slot, n - 1);
                out.push(p);
            }
        }
        out
    }

    fn uncontested_cell<'a>(built: &'a [B<'a>]) -> Vec<CellMember<'a>> {
        built
            .iter()
            .map(|b| CellMember::uncontested(b.c()))
            .collect()
    }

    /// A run over a merged set answers the same however the set is enumerated.
    ///
    /// THE property. Two entities merging bring claims that are all already
    /// rows, so there is no arrival order to read; a rule that read one would
    /// put the record axis in charge of which value the cell holds, which is
    /// the separation the temporal model and the conflict ladder both exist to
    /// keep.
    #[test]
    fn a_merged_set_resolves_the_same_under_every_input_order() {
        let s = subj(1);
        let (a, b, c, d) = (ent(10), ent(11), ent(12), ent(13));
        let h = Edges(vec![(a.clone(), b.clone())]);
        let p = single(true);
        let built = [
            B::new(&s, &a, TrustTier::Observed).from(300),
            B::new(&s, &b, TrustTier::Observed).from(200),
            B::new(&s, &c, TrustTier::Curated).from(100),
            B::new(&s, &d, TrustTier::Observed).from(400),
        ];
        let cell = uncontested_cell(&built);
        let base = resolve_set(&cell, &p, &h, NOW);

        for perm in permutations(cell.len()) {
            let permuted: Vec<CellMember<'_>> = perm.iter().map(|i| cell[*i]).collect();
            let got = resolve_set(&permuted, &p, &h, NOW);
            assert_eq!(
                got.contest, base.contest,
                "order {perm:?} changed the contest scope"
            );
            assert_eq!(
                got.contest_rung, base.contest_rung,
                "order {perm:?} changed the rung"
            );
            assert!(
                got.one_claim.is_empty(),
                "order {perm:?} invented a re-assertion between distinct objects"
            );
            for (slot, original) in perm.iter().enumerate() {
                assert_eq!(
                    got.standings[slot], base.standings[*original],
                    "order {perm:?} changed the standing of claim {original}"
                );
            }
        }
    }

    /// Three claims that each disagree with the next are ONE cell-scoped
    /// contest naming all three.
    ///
    /// The rule: a contest's members are its SCOPE's and not its pair's. Three
    /// mutually contested claims are one disagreement over one cell, so
    /// nothing is picked out of them and nothing is split. Collapsing them to a
    /// winner would be a decision the ladder never reached; minting three
    /// pairwise contests would leave the cell still contested after one was
    /// resolved, with no handle naming what remained.
    #[test]
    fn three_mutually_contested_claims_are_one_cell_contest_naming_all_three() {
        let s = subj(1);
        let (a, b, c) = (ent(10), ent(11), ent(12));
        let at = NOW - 1_000;
        let built = [
            B::new(&s, &a, TrustTier::Observed).from(at),
            B::new(&s, &b, TrustTier::Observed).from(at),
            B::new(&s, &c, TrustTier::Observed).from(at),
        ];
        let v = resolve_set(&uncontested_cell(&built), &single(true), &NoHierarchy, NOW);

        assert_eq!(v.contest, Some(ContestScope::Cell));
        assert_eq!(v.contest_rung, Some(Rung::Contest));
        assert_eq!(
            v.standings,
            vec![
                Standing::Contested(ContestScope::Cell),
                Standing::Contested(ContestScope::Cell),
                Standing::Contested(ContestScope::Cell),
            ],
            "every member of a mutual contest is contested, and none of them wins"
        );
        assert!(v.one_claim.is_empty());
    }

    /// A polarity contest covers the object it names and no more, so a
    /// multi-valued cell keeps the values nobody disputed.
    #[test]
    fn an_object_contest_never_widens_past_the_object_it_names() {
        let s = subj(1);
        let (disputed, other) = (ent(7), ent(8));
        let built = [
            B::new(&s, &disputed, TrustTier::Observed),
            B::new(&s, &disputed, TrustTier::Observed).denied(),
            B::new(&s, &other, TrustTier::Observed),
        ];
        let v = resolve_set(&uncontested_cell(&built), &multi(), &NoHierarchy, NOW);

        assert_eq!(v.contest, Some(ContestScope::Object));
        assert_eq!(v.contest_rung, Some(Rung::Polarity));
        assert_eq!(v.standings[0], Standing::Contested(ContestScope::Object));
        assert_eq!(v.standings[1], Standing::Contested(ContestScope::Object));
        assert_eq!(
            v.standings[2],
            Standing::Current,
            "a cell must not lose an undisputed value because another one acquired a denial"
        );
    }

    /// A claim that only contested claims outrank stays current: a claim that
    /// is itself no answer cannot be the reason another claim stops being one.
    #[test]
    fn a_claim_outranked_only_by_contested_claims_stays_current() {
        let s = subj(1);
        let (disputed, other) = (ent(7), ent(8));
        let built = [
            B::new(&s, &disputed, TrustTier::Asserted),
            B::new(&s, &disputed, TrustTier::Asserted).denied(),
            B::new(&s, &other, TrustTier::Observed),
        ];
        let v = resolve_set(&uncontested_cell(&built), &multi(), &NoHierarchy, NOW);

        assert_eq!(v.contest, Some(ContestScope::Object));
        assert_eq!(
            v.standings[2],
            Standing::Current,
            "the only claims that outranked it are themselves no answer"
        );
    }

    /// Defeats that close a loop ordered nothing, so the cell contests rather
    /// than emptying.
    ///
    /// Refinement and world time each order their own pairs, and a mixture of
    /// the two can close a loop. Left alone the cell would hold no current
    /// claim and no contest row, which reads as `EMPTY` — and `EMPTY` may never
    /// name a contest as the state that emptied it, so the disagreement would
    /// become unreachable from a read.
    #[test]
    fn a_defeat_cycle_contests_rather_than_emptying_the_cell() {
        let s = subj(1);
        let (fine, coarse, third) = (ent(10), ent(11), ent(12));
        let h = Edges(vec![(fine.clone(), coarse.clone())]);
        let built = [
            // refinement gives `fine` the cell over `coarse` …
            B::new(&s, &fine, TrustTier::Observed).from(50),
            // … world time gives `coarse` the cell over `third` …
            B::new(&s, &coarse, TrustTier::Observed).from(200),
            // … and world time gives `third` the cell over `fine`.
            B::new(&s, &third, TrustTier::Observed).from(100),
        ];
        let v = resolve_set(&uncontested_cell(&built), &single(true), &h, NOW);

        assert_eq!(v.contest, Some(ContestScope::Cell));
        assert_eq!(v.contest_rung, Some(Rung::Contest));
        assert!(
            v.standings
                .iter()
                .all(|st| *st == Standing::Contested(ContestScope::Cell)),
            "a cell nothing is left standing in is contested, not three displacements"
        );
    }

    /// A contest the record already holds is an input to the run.
    ///
    /// Its members are not current, so a run fed only the cell's current claims
    /// could not see it — and a merged cell would then answer with a value
    /// while the disagreement stood. A claim at a higher tier joining the cell
    /// does not settle it either: leaving a contest is an operation and never
    /// an inference, so a tier outranks a claim and not an open contest.
    #[test]
    fn an_open_contest_the_record_holds_is_an_input_to_the_run() {
        let s = subj(1);
        let (a, b, joining) = (ent(10), ent(11), ent(12));
        let built = [
            B::new(&s, &a, TrustTier::Observed),
            B::new(&s, &b, TrustTier::Observed),
            B::new(&s, &joining, TrustTier::Curated),
        ];
        let cell = vec![
            CellMember {
                claim: built[0].c(),
                contested: Some(ContestScope::Cell),
            },
            CellMember {
                claim: built[1].c(),
                contested: Some(ContestScope::Cell),
            },
            CellMember::uncontested(built[2].c()),
        ];
        let v = resolve_set(&cell, &single(false), &NoHierarchy, NOW);

        assert_eq!(v.contest, Some(ContestScope::Cell));
        assert!(
            v.standings
                .iter()
                .all(|st| *st == Standing::Contested(ContestScope::Cell)),
            "an open cell-scoped contest reaches the claim that joins the cell"
        );
    }

    /// Two rows asserting one object with one polarity at one tier are
    /// reported as a `one_claim` pair for the caller to fold.
    ///
    /// The cell holds ONE value carried by two rows. Object, polarity and tier
    /// are all equal, so the ladder reports both `Current` and names the pair;
    /// the caller folds the later-recorded row into the earlier one.
    #[test]
    fn one_claim_asserted_twice_leaves_both_current_and_reports_the_pair() {
        let s = subj(1);
        let o = ent(7);
        let built = [
            B::new(&s, &o, TrustTier::Observed),
            B::new(&s, &o, TrustTier::Observed),
        ];
        let v = resolve_set(&uncontested_cell(&built), &single(false), &NoHierarchy, NOW);

        assert_eq!(v.contest, None);
        assert_eq!(v.standings, vec![Standing::Current, Standing::Current]);
        assert_eq!(v.one_claim, vec![(0, 1)]);
    }

    /// One claim is the degenerate set: no pair runs, and it stands as the
    /// record already holds it.
    #[test]
    fn a_single_claim_is_the_degenerate_set() {
        let s = subj(1);
        let o = ent(7);
        let one = B::new(&s, &o, TrustTier::Observed);
        let cell = [CellMember::uncontested(one.c())];
        let v = resolve_set(&cell, &single(false), &NoHierarchy, NOW);
        assert_eq!(v.standings, vec![Standing::Current]);
        assert_eq!(v.contest, None);
        assert_eq!(v.contest_rung, None);

        let empty: [CellMember<'_>; 0] = [];
        let v = resolve_set(&empty, &single(false), &NoHierarchy, NOW);
        assert!(v.standings.is_empty());
        assert_eq!(v.contest, None);
    }

    /// An EQUAL `valid_from` and an ABSENT one each carry no ordering in a
    /// pairwise run, exactly as in a pair.
    ///
    /// A wire write sending zero stores `None`, so this is the commonest write
    /// in the system and not an edge case. Breaking either tie by the order the
    /// set was enumerated would be the record axis deciding world truth, and it
    /// would discard a correction with no contest row to resolve.
    #[test]
    fn an_equal_and_an_absent_valid_from_both_still_contest_in_a_set() {
        let s = subj(1);
        let (a, b) = (ent(10), ent(11));
        let at = NOW - 1_000;

        let equal = [
            B::new(&s, &a, TrustTier::Asserted).from(at),
            B::new(&s, &b, TrustTier::Asserted).from(at),
        ];
        let v = resolve_set(&uncontested_cell(&equal), &single(true), &NoHierarchy, NOW);
        assert_eq!(
            v.contest,
            Some(ContestScope::Cell),
            "an equal instant orders nothing"
        );
        assert_eq!(v.contest_rung, Some(Rung::Contest));

        let absent = [
            B::new(&s, &a, TrustTier::Asserted),
            B::new(&s, &b, TrustTier::Asserted),
        ];
        let v = resolve_set(&uncontested_cell(&absent), &single(true), &NoHierarchy, NOW);
        assert_eq!(
            v.contest,
            Some(ContestScope::Cell),
            "an absent instant orders nothing"
        );
        assert_eq!(v.contest_rung, Some(Rung::Contest));
    }

    /// A contest is reported at the earliest rung any pair reached, so a
    /// polarity contest in a cell that also disagrees at rung 4 is not reported
    /// as a bare rung-4 disagreement — and a cell-scoped contest subsumes an
    /// object-scoped one.
    #[test]
    fn a_contest_is_reported_at_the_earliest_rung_that_reached_one() {
        let s = subj(1);
        let (o, other) = (ent(7), ent(8));
        let at = NOW - 1_000;
        let built = [
            B::new(&s, &o, TrustTier::Observed).from(at),
            B::new(&s, &o, TrustTier::Observed).denied().from(at),
            B::new(&s, &other, TrustTier::Observed).from(at),
        ];
        let v = resolve_set(&uncontested_cell(&built), &single(true), &NoHierarchy, NOW);

        assert_eq!(v.contest, Some(ContestScope::Cell));
        assert_eq!(v.contest_rung, Some(Rung::Polarity));
    }

    /// The repair, asserted as the mechanism: a single-valued cell a merge
    /// filled with two claims never leaves a pairwise run holding two current
    /// VALUES. Either one claim holds the cell, or the cell is contested — and
    /// the second is an outcome, not a failure. The one exception is a plan,
    /// which is a current row a read declines to report until its time comes.
    #[test]
    fn a_merged_single_valued_cell_never_holds_two_current_values() {
        let s = subj(1);
        let (a, b) = (ent(10), ent(11));
        let p = single(true);
        let tiers = [
            TrustTier::Reported,
            TrustTier::Observed,
            TrustTier::Asserted,
            TrustTier::Curated,
        ];
        let stamps = [None, Some(100_u64), Some(200_u64), Some(NOW + 500)];

        for lt in tiers {
            for rt in tiers {
                for ls in stamps {
                    for rs in stamps {
                        let mut left = B::new(&s, &a, lt);
                        left.valid_from = ls;
                        let mut right = B::new(&s, &b, rt);
                        right.valid_from = rs;
                        let cell = [
                            CellMember::uncontested(left.c()),
                            CellMember::uncontested(right.c()),
                        ];
                        let v = resolve_set(&cell, &p, &NoHierarchy, NOW);
                        let current = v
                            .standings
                            .iter()
                            .filter(|st| **st == Standing::Current)
                            .count();
                        if current == 2 {
                            assert!(
                                ls.is_some_and(|f| f > NOW) || rs.is_some_and(|f| f > NOW),
                                "two current claims on a single-valued cell with no plan: \
                                 tiers {lt:?}/{rt:?}, stamps {ls:?}/{rs:?}"
                            );
                        }
                        assert!(
                            current >= 1 || v.contest.is_some(),
                            "a cell with no current claim must carry a contest: \
                             tiers {lt:?}/{rt:?}, stamps {ls:?}/{rs:?}"
                        );
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod highest_tier_tests {
    use super::*;
    use crate::ids::EntityId;
    use crate::nodes::statement::{StatementObject, SubjectRef};

    fn claim<'a>(s: &'a SubjectRef, o: &'a StatementObject, tier: TrustTier) -> Claim<'a> {
        Claim {
            subject: s,
            object: o,
            polarity: Polarity::Affirmed,
            modality: ClaimModality::Actual,
            tier,
            valid_from: None,
            writer: WriterChannel::first_party(1),
        }
    }

    /// An operation that moves a claim's currency must hold the highest tier in
    /// the contest, so the gate binds to the strongest claim present.
    #[test]
    fn the_highest_tier_in_a_contest_is_the_maximum() {
        let s = SubjectRef::Entity(EntityId::from_bytes([1; 16]));
        let (a, b, c) = (
            StatementObject::Entity(EntityId::from_bytes([10; 16])),
            StatementObject::Entity(EntityId::from_bytes([11; 16])),
            StatementObject::Entity(EntityId::from_bytes([12; 16])),
        );
        let claims = [
            claim(&s, &a, TrustTier::Observed),
            claim(&s, &b, TrustTier::Curated),
            claim(&s, &c, TrustTier::Reported),
        ];
        assert_eq!(highest_tier(claims.iter()), Some(TrustTier::Curated));
    }

    /// No claim loaded is not the same as no tier required. A caller that cannot
    /// enumerate a contest must fail closed rather than read this as permission.
    #[test]
    fn an_empty_contest_yields_no_tier_rather_than_a_low_one() {
        let empty: [Claim<'_>; 0] = [];
        assert_eq!(highest_tier(empty.iter()), None);
    }
}
