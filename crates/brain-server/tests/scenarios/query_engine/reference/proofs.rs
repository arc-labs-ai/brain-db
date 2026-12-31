//! Brute-force proof oracle over fixture declarations and the admitted write log.

#[path = "proofs/pages.rs"]
mod pages;

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use super::{Binding, Fact, Id, Log, Pin, Publication, TimeAxis, TimeFilter, Times, Value, View};
pub use pages::{
    Caps, Delivery, Page, PageAdmission, Paging, Rank, RankPool, Reader, ResultCount, Sizes,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Finite(u64);

impl Finite {
    pub fn new(value: f64) -> Self {
        assert!(value.is_finite());
        Self(value.to_bits())
    }
}

impl PartialOrd for Finite {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Finite {
    fn cmp(&self, other: &Self) -> Ordering {
        f64::from_bits(self.0).total_cmp(&f64::from_bits(other.0))
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Image {
    pub scope: Id,
    pub id: Id,
    pub version: u64,
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Citation {
    pub fact: Image,
    pub source: Image,
    pub position: Id,
    pub attribution: BTreeMap<Id, Value>,
}

#[derive(Clone, Debug)]
pub enum Input {
    Exact(Value),
    Spelling(Vec<String>),
}

#[derive(Clone, Copy, Debug)]
pub struct Role {
    pub id: Id,
    pub variable: Id,
}

#[derive(Clone, Copy, Debug)]
pub struct Time {
    pub filter: TimeFilter,
    pub include_unknown: bool,
}

impl Time {
    fn matches(self, times: Times) -> bool {
        let known = match self.filter.axis {
            TimeAxis::Asserted => times.asserted.is_some(),
            TimeAxis::Said => times.said.is_some(),
            TimeAxis::Event => times.event.is_some(),
            TimeAxis::Valid => true,
        };
        if known {
            times.matches(self.filter)
        } else {
            self.include_unknown
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Sources {
    One,
    All,
}

#[derive(Clone, Debug)]
pub struct Occurrence {
    pub id: Id,
    pub predicate: Id,
    pub subject: Role,
    pub object: Role,
    pub time: Option<Time>,
    pub asserted_only: bool,
    pub sources: Sources,
}

#[derive(Clone, Copy, Debug)]
pub enum Multiplicity {
    Canonical,
    Corroborate(usize),
    All,
}

#[derive(Clone, Copy, Debug)]
pub enum RivalRule {
    None,
    Denial,
    Exclusive,
}

#[derive(Clone, Debug)]
pub struct Premise {
    pub occurrence: Id,
    pub subject_role: Id,
    pub target_role: Id,
    pub expected: Value,
    pub rivals: RivalRule,
}

#[derive(Clone, Debug)]
pub struct Arm {
    pub id: Id,
    pub order: Id,
    pub occurrences: Vec<Occurrence>,
    pub output: Id,
    pub unequal: Vec<(Id, Id)>,
    pub witnesses: Multiplicity,
    pub premise: Option<Premise>,
}

#[derive(Clone, Copy, Debug)]
pub enum Cardinality {
    Single,
    Set { include_null: bool },
    Count { include_null: bool },
    Exists,
}

#[derive(Clone, Debug)]
pub struct Request {
    pub bindings: BTreeMap<Id, Input>,
    pub arms: Vec<Arm>,
    pub cardinality: Cardinality,
    pub certify_absence: bool,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Stop {
    Unopened,
    Window,
    Work,
    Deadline,
    PendingPublication,
    History,
    Seek,
    Source,
    Cancelled,
    Expired,
    ChangedBinding,
}

#[derive(Clone, Copy, Debug)]
pub enum Visit {
    Exact,
    Unopened(Stop),
    Bounded { work: usize, stop: Stop },
}

#[derive(Clone, Debug, Default)]
pub struct Execution {
    pub branches: BTreeMap<Id, Visit>,
    pub finalization: Option<Stop>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Coverage {
    ExhaustedEmpty,
    Exhausted,
    Unopened(Stop),
    Incomplete(Stop),
}

impl Coverage {
    fn stop(&self) -> Option<Stop> {
        match *self {
            Self::ExhaustedEmpty | Self::Exhausted => None,
            Self::Incomplete(stop) | Self::Unopened(stop) => Some(stop),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Grounds {
    Answer,
    Rival,
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Witness {
    pub occurrence: Id,
    pub predicate: Id,
    pub roles: BTreeMap<Id, Value>,
    pub fact: Image,
    pub publication: Publication,
    pub source: Image,
    pub source_publication: Publication,
    pub citation: Id,
    pub times: Times,
    pub affirmative: bool,
    pub asserted: bool,
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct BundleKey {
    pub order: Id,
    pub member: Value,
    pub arm: Id,
    pub grounds: Grounds,
    pub coordinates: Vec<(Id, Image, Image, Id)>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Bundle {
    pub key: BundleKey,
    pub bindings: BTreeMap<Id, Value>,
    pub witnesses: Vec<Witness>,
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Obligation {
    pub arm: Id,
    pub member: Value,
    pub grounds: Grounds,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum PremiseGap {
    MissingBinding,
    NoWitness,
    Modality,
    Attribution,
    Coverage(Stop),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PremiseVerdict {
    Supported,
    Contradicted,
    Contested,
    Uncertain(PremiseGap),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TypedValue {
    Scalar(Value),
    Set(Vec<Value>),
    Count(usize),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Reason {
    Binding,
    InvalidDeclaration,
    AbsenceUncertified,
    Coverage(Stop),
    Corroboration,
    Premise(PremiseGap),
    PendingPage,
    ProofTooWide,
    MissingPage,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Decision {
    Complete(TypedValue),
    ScopedAbsence,
    Contradicted,
    AmbiguousInterpretation,
    AmbiguousValues,
    Contested,
    Insufficient(Reason),
    Discovery,
}

#[derive(Debug)]
pub struct Read {
    pub pin: Pin,
    pub coverage: BTreeMap<Id, Coverage>,
    pub premises: BTreeMap<Id, PremiseVerdict>,
    pub required: Vec<Bundle>,
    pub unmet: BTreeMap<Obligation, usize>,
    pub decision: Decision,
    pub pages: Vec<Page>,
}

#[derive(Default)]
struct Scan {
    remaining: Option<(usize, Stop)>,
    fault: Option<Stop>,
    bundles: Vec<Bundle>,
    gaps: BTreeSet<(Grounds, PremiseGap)>,
}

impl Scan {
    fn charge(&mut self) -> bool {
        match &mut self.remaining {
            Some((0, stop)) => {
                self.fault.get_or_insert(*stop);
                false
            }
            Some((left, _)) => {
                *left -= 1;
                true
            }
            None => true,
        }
    }
}

#[derive(Clone, Debug)]
struct Candidate {
    roles: BTreeMap<Id, Value>,
    witnesses: Vec<Witness>,
    grounds: Grounds,
    gap: Option<PremiseGap>,
    fault: Option<Stop>,
}

impl Request {
    fn checked(&self) -> bool {
        let mut branches = BTreeSet::new();
        self.arms.iter().all(|arm| {
            if !branches.insert(arm.id)
                || arm.occurrences.is_empty()
                || matches!(arm.witnesses, Multiplicity::Corroborate(0))
            {
                return false;
            }
            let mut variables: BTreeSet<_> = self.bindings.keys().copied().collect();
            let mut occurrences = BTreeSet::new();
            let mut premise_checked = arm.premise.is_none();
            for occurrence in &arm.occurrences {
                if !occurrences.insert(occurrence.id)
                    || occurrence.subject.id == occurrence.object.id
                    || occurrence
                        .time
                        .is_some_and(|time| time.filter.start >= time.filter.end)
                {
                    return false;
                }
                if let Some(premise) = arm
                    .premise
                    .as_ref()
                    .filter(|p| p.occurrence == occurrence.id)
                {
                    premise_checked = [occurrence.subject, occurrence.object].iter().any(|role| {
                        role.id == premise.subject_role && variables.contains(&role.variable)
                    }) && premise.subject_role != premise.target_role
                        && [occurrence.subject.id, occurrence.object.id]
                            .contains(&premise.target_role);
                }
                variables.extend([occurrence.subject.variable, occurrence.object.variable]);
            }
            premise_checked
                && variables.contains(&arm.output)
                && arm
                    .unequal
                    .iter()
                    .all(|(a, b)| variables.contains(a) && variables.contains(b))
        })
    }
}

fn canonical_value(view: &View<'_>, value: &Value) -> Option<Value> {
    match value {
        Value::Entity(entity) => view.canonical(*entity).map(Value::Entity),
        literal => Some(literal.clone()),
    }
}

fn bind(view: &View<'_>, inputs: &BTreeMap<Id, Input>) -> Result<BTreeMap<Id, Value>, Decision> {
    inputs
        .iter()
        .map(|(&variable, input)| {
            let value = match input {
                Input::Exact(value) => canonical_value(view, value),
                Input::Spelling(spellings) => {
                    let spellings: Vec<_> = spellings.iter().map(String::as_str).collect();
                    match view.bind(&spellings) {
                        Binding::Unique(id) => Some(Value::Entity(id)),
                        Binding::Missing => None,
                        Binding::Ambiguous(_) => return Err(Decision::AmbiguousInterpretation),
                    }
                }
            };
            value
                .map(|value| (variable, value))
                .ok_or(Decision::Insufficient(Reason::Binding))
        })
        .collect()
}

fn witness(
    view: &View<'_>,
    occurrence: &Occurrence,
    roles: &BTreeMap<Id, Value>,
    fact: &Fact,
    citation: &Citation,
    said: Option<i64>,
) -> Witness {
    Witness {
        occurrence: occurrence.id,
        predicate: fact.predicate,
        roles: roles.clone(),
        fact: citation.fact,
        publication: view.publications[&citation.fact.version],
        source: citation.source,
        source_publication: view.publications[&citation.source.version],
        citation: citation.position,
        times: Times { said, ..fact.times },
        affirmative: fact.affirmative,
        asserted: fact.asserted,
    }
}

fn classify(
    view: &View<'_>,
    premise: Option<&Premise>,
    roles: &BTreeMap<Id, Value>,
    fact: &Fact,
) -> Option<Grounds> {
    let Some(premise) = premise else {
        return fact.affirmative.then_some(Grounds::Answer);
    };
    let expected = canonical_value(view, &premise.expected)?;
    let same_tuple = roles.get(&premise.target_role) == Some(&expected);
    match (fact.affirmative, same_tuple, premise.rivals) {
        (true, true, _) => Some(Grounds::Answer),
        (false, true, RivalRule::Denial | RivalRule::Exclusive)
        | (true, false, RivalRule::Exclusive) => Some(Grounds::Rival),
        _ => None,
    }
}

fn source_choices(
    view: &View<'_>,
    scan: &mut Scan,
    occurrence: &Occurrence,
    premise: Option<&Premise>,
    roles: &BTreeMap<Id, Value>,
    fact: &Fact,
    image: Image,
) -> (Vec<Vec<Witness>>, Option<PremiseGap>, Option<Stop>) {
    let mut witnesses = Vec::new();
    let mut gap = None;
    let mut fault = None;
    for &citation in view.citations.get(&image).into_iter().flatten() {
        if !scan.charge() {
            break;
        }
        if view.revoked.contains(&citation.source.id) {
            continue;
        }
        let Some(&(said, _)) = view.evidence.get(&citation.source) else {
            fault = Some(Stop::Source);
            continue;
        };
        let times = Times { said, ..fact.times };
        if occurrence.time.is_some_and(|time| !time.matches(times)) {
            continue;
        }
        if let Some(premise) = premise {
            let attributed = [premise.subject_role, premise.target_role]
                .iter()
                .all(|role| {
                    citation
                        .attribution
                        .get(role)
                        .and_then(|value| canonical_value(view, value))
                        .as_ref()
                        == roles.get(role)
                });
            if !attributed {
                gap = Some(PremiseGap::Attribution);
                continue;
            }
        }
        witnesses.push(witness(view, occurrence, roles, fact, citation, said));
    }
    let choices = match occurrence.sources {
        Sources::All if !witnesses.is_empty() => vec![witnesses],
        Sources::All => Vec::new(),
        Sources::One => witnesses.into_iter().map(|witness| vec![witness]).collect(),
    };
    (choices, gap, fault)
}

fn candidates(
    view: &View<'_>,
    pin: Pin,
    scan: &mut Scan,
    occurrence: &Occurrence,
    premise: Option<&Premise>,
) -> Vec<Candidate> {
    let mut candidates = Vec::new();
    for &(version, fact) in view.facts.values() {
        if !scan.charge() {
            break;
        }
        if fact.predicate != occurrence.predicate || !fact.times.valid_at(pin.valid) {
            continue;
        }
        let Some(subject) = view.canonical(fact.subject) else {
            continue;
        };
        let Some(object) = canonical_value(view, &fact.object) else {
            continue;
        };
        let roles = BTreeMap::from([
            (occurrence.subject.id, Value::Entity(subject)),
            (occurrence.object.id, object),
        ]);
        let Some(grounds) = classify(view, premise, &roles, fact) else {
            continue;
        };
        if premise.is_some_and(|premise| !matches!(roles[&premise.subject_role], Value::Entity(_)))
        {
            candidates.push(Candidate {
                roles,
                witnesses: Vec::new(),
                grounds,
                gap: Some(PremiseGap::MissingBinding),
                fault: None,
            });
            continue;
        }
        if occurrence.asserted_only && !fact.asserted {
            if premise.is_some() {
                candidates.push(Candidate {
                    roles,
                    witnesses: Vec::new(),
                    grounds,
                    gap: Some(PremiseGap::Modality),
                    fault: None,
                });
            }
            continue;
        }
        let image = Image {
            scope: pin.scope,
            id: fact.id,
            version,
        };
        let (choices, gap, fault) =
            source_choices(view, scan, occurrence, premise, &roles, fact, image);
        candidates.extend(choices.into_iter().map(|witnesses| Candidate {
            roles: roles.clone(),
            witnesses,
            grounds,
            gap: None,
            fault: None,
        }));
        if gap.is_some() || fault.is_some() {
            candidates.push(Candidate {
                roles,
                witnesses: Vec::new(),
                grounds,
                gap,
                fault,
            });
        }
    }
    candidates
}

struct Derivation {
    bindings: BTreeMap<Id, Value>,
    witnesses: Vec<Witness>,
    grounds: Grounds,
    gap: Option<PremiseGap>,
    fault: Option<Stop>,
}

impl Derivation {
    fn extend(&self, occurrence: &Occurrence, candidate: &Candidate) -> Option<Self> {
        let mut bindings = self.bindings.clone();
        for role in [occurrence.subject, occurrence.object] {
            let value = &candidate.roles[&role.id];
            if bindings
                .get(&role.variable)
                .is_some_and(|bound| bound != value)
            {
                return None;
            }
            bindings.insert(role.variable, value.clone());
        }
        Some(Self {
            bindings,
            witnesses: [&self.witnesses[..], &candidate.witnesses[..]].concat(),
            grounds: self.grounds.max(candidate.grounds),
            gap: self.gap.max(candidate.gap),
            fault: self.fault.or(candidate.fault),
        })
    }
}

fn enumerate(
    view: &View<'_>,
    pin: Pin,
    arm: &Arm,
    bindings: &BTreeMap<Id, Value>,
    visit: Visit,
) -> (Coverage, Scan) {
    let mut scan = Scan::default();
    match visit {
        Visit::Exact => {}
        Visit::Unopened(stop) => return (Coverage::Unopened(stop), scan),
        Visit::Bounded { work, stop } => scan.remaining = Some((work, stop)),
    }
    let mut rows = vec![Derivation {
        bindings: bindings.clone(),
        witnesses: Vec::new(),
        grounds: Grounds::Answer,
        gap: None,
        fault: None,
    }];
    for occurrence in &arm.occurrences {
        let premise = arm
            .premise
            .as_ref()
            .filter(|premise| premise.occurrence == occurrence.id);
        let matches = candidates(view, pin, &mut scan, occurrence, premise);
        rows = rows
            .iter()
            .flat_map(|row| {
                matches
                    .iter()
                    .filter_map(|candidate| row.extend(occurrence, candidate))
            })
            .collect();
    }
    for row in rows {
        if arm
            .unequal
            .iter()
            .any(|(left, right)| row.bindings[left] == row.bindings[right])
        {
            continue;
        }
        if let Some(fault) = row.fault {
            scan.fault.get_or_insert(fault);
        }
        scan.gaps.extend(row.gap.map(|gap| (row.grounds, gap)));
        if row.fault.is_some() || row.gap.is_some() {
            continue;
        }
        let key = BundleKey {
            order: arm.order,
            member: row.bindings[&arm.output].clone(),
            arm: arm.id,
            grounds: row.grounds,
            coordinates: row
                .witnesses
                .iter()
                .map(|w| (w.occurrence, w.fact, w.source, w.citation))
                .collect(),
        };
        scan.bundles.push(Bundle {
            key,
            bindings: row.bindings,
            witnesses: row.witnesses,
        });
    }
    let coverage = match scan.fault {
        Some(stop) => Coverage::Incomplete(stop),
        None if scan.bundles.is_empty() => Coverage::ExhaustedEmpty,
        None => Coverage::Exhausted,
    };
    (coverage, scan)
}

fn premise_verdict(coverage: &Coverage, scan: &Scan) -> PremiseVerdict {
    let positive = scan
        .bundles
        .iter()
        .any(|bundle| bundle.key.grounds == Grounds::Answer);
    let rival = scan
        .bundles
        .iter()
        .any(|bundle| bundle.key.grounds == Grounds::Rival);
    if positive && rival {
        return PremiseVerdict::Contested;
    }
    if let Some(stop) = coverage.stop() {
        return PremiseVerdict::Uncertain(PremiseGap::Coverage(stop));
    }
    let unresolved_attribution = |grounds| scan.gaps.contains(&(grounds, PremiseGap::Attribution));
    if positive {
        return if unresolved_attribution(Grounds::Rival) {
            PremiseVerdict::Uncertain(PremiseGap::Attribution)
        } else {
            PremiseVerdict::Supported
        };
    }
    if rival {
        return if unresolved_attribution(Grounds::Answer) {
            PremiseVerdict::Uncertain(PremiseGap::Attribution)
        } else {
            PremiseVerdict::Contradicted
        };
    }
    let gap = scan
        .gaps
        .iter()
        .map(|&(_, gap)| gap)
        .max()
        .unwrap_or(PremiseGap::NoWitness);
    PremiseVerdict::Uncertain(gap)
}

fn select(arm: &Arm, cardinality: Cardinality, scan: Scan, read: &mut Read) {
    let mut groups = BTreeMap::<Obligation, Vec<Bundle>>::new();
    for bundle in scan.bundles {
        let included = match cardinality {
            Cardinality::Set { include_null } | Cardinality::Count { include_null } => {
                include_null || bundle.key.member != Value::Null
            }
            _ => true,
        };
        if included || bundle.key.grounds == Grounds::Rival {
            groups
                .entry(Obligation {
                    arm: arm.id,
                    member: bundle.key.member.clone(),
                    grounds: bundle.key.grounds,
                })
                .or_default()
                .push(bundle);
        }
    }
    for (obligation, mut bundles) in groups {
        bundles.sort_by(|a, b| a.key.cmp(&b.key));
        bundles.dedup_by(|a, b| a.key == b.key);
        let quota = match arm.witnesses {
            Multiplicity::Canonical => 1,
            Multiplicity::Corroborate(count) => count,
            Multiplicity::All => bundles.len(),
        };
        if quota > bundles.len() {
            read.unmet.insert(obligation, quota - bundles.len());
        }
        read.required.extend(bundles.into_iter().take(quota));
    }
}

fn resolve(request: &Request, read: &Read, finalization: Option<Stop>) -> Decision {
    let values: BTreeSet<_> = read
        .required
        .iter()
        .filter(|bundle| bundle.key.grounds == Grounds::Answer)
        .map(|bundle| bundle.key.member.clone())
        .collect();
    if let Some(stop) = finalization {
        return Decision::Insufficient(Reason::Coverage(stop));
    }
    if read
        .premises
        .values()
        .any(|verdict| *verdict == PremiseVerdict::Contested)
    {
        return Decision::Contested;
    }
    if matches!(request.cardinality, Cardinality::Single) && values.len() > 1 {
        return Decision::AmbiguousValues;
    }
    if let Some(stop) = read.coverage.values().find_map(Coverage::stop) {
        return Decision::Insufficient(Reason::Coverage(stop));
    }
    if !read.unmet.is_empty() {
        return Decision::Insufficient(Reason::Corroboration);
    }
    if let Some(gap) = read.premises.values().find_map(|verdict| match *verdict {
        PremiseVerdict::Uncertain(PremiseGap::NoWitness) if !values.is_empty() => None,
        PremiseVerdict::Uncertain(gap) => Some(gap),
        _ => None,
    }) {
        return Decision::Insufficient(Reason::Premise(gap));
    }
    if values.is_empty()
        && read
            .premises
            .values()
            .any(|verdict| *verdict == PremiseVerdict::Contradicted)
    {
        return Decision::Contradicted;
    }
    match request.cardinality {
        Cardinality::Single => values.into_iter().next().map_or_else(
            || {
                if request.certify_absence {
                    Decision::ScopedAbsence
                } else {
                    Decision::Insufficient(Reason::AbsenceUncertified)
                }
            },
            |value| Decision::Complete(TypedValue::Scalar(value)),
        ),
        Cardinality::Set { .. } => {
            Decision::Complete(TypedValue::Set(values.into_iter().collect()))
        }
        Cardinality::Count { .. } => Decision::Complete(TypedValue::Count(values.len())),
        Cardinality::Exists => {
            Decision::Complete(TypedValue::Scalar(Value::Boolean(!values.is_empty())))
        }
    }
}

impl Log {
    pub fn proof_read(
        &self,
        pin: Pin,
        request: &Request,
        execution: &Execution,
        rank: &RankPool,
        paging: &Paging,
    ) -> Read {
        let mut read = Read {
            pin,
            coverage: BTreeMap::new(),
            premises: BTreeMap::new(),
            required: Vec::new(),
            unmet: BTreeMap::new(),
            decision: Decision::Discovery,
            pages: Vec::new(),
        };
        let view = self.view(pin);
        let decision = if !request.checked() {
            Decision::Insufficient(Reason::InvalidDeclaration)
        } else if request.arms.is_empty() {
            Decision::Discovery
        } else if let Some(view) = &view {
            match bind(view, &request.bindings) {
                Ok(bindings) => {
                    for arm in &request.arms {
                        let visit = execution
                            .branches
                            .get(&arm.id)
                            .copied()
                            .unwrap_or(Visit::Exact);
                        let (coverage, scan) = enumerate(view, pin, arm, &bindings, visit);
                        if arm.premise.is_some() {
                            read.premises
                                .insert(arm.id, premise_verdict(&coverage, &scan));
                        }
                        read.coverage.insert(arm.id, coverage);
                        select(arm, request.cardinality, scan, &mut read);
                    }
                    read.required.sort_by(|a, b| a.key.cmp(&b.key));
                    resolve(request, &read, execution.finalization)
                }
                Err(decision) => {
                    for arm in &request.arms {
                        read.coverage
                            .insert(arm.id, Coverage::Unopened(Stop::Unopened));
                        if arm.premise.is_some() {
                            read.premises.insert(
                                arm.id,
                                PremiseVerdict::Uncertain(PremiseGap::MissingBinding),
                            );
                        }
                    }
                    decision
                }
            }
        } else {
            for arm in &request.arms {
                read.coverage
                    .insert(arm.id, Coverage::Unopened(Stop::History));
                if arm.premise.is_some() {
                    read.premises.insert(
                        arm.id,
                        PremiseVerdict::Uncertain(PremiseGap::Coverage(Stop::History)),
                    );
                }
            }
            Decision::Insufficient(Reason::Coverage(Stop::History))
        };
        pages::pack(&mut read, view.as_ref(), decision, rank, paging);
        read
    }
}
