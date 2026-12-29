use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Instant;

use brain_core::{
    MemoryId, NamespaceId, PredicateId, StatementId, StatementObject, StatementValue,
};
use brain_metadata::schema::predicate::predicate_lookup_by_qname;
use brain_metadata::statement::statement_get;
use brain_metadata::{DeclScope, RecordStamp, VersionRead, VersionRow};
use brain_planner::executor::{
    QueryDeadline, RecallReadPolicy, RequiredCoverage, ResidentRecallRead,
};
use brain_planner::plan::recall::{
    AnswerCardinality, AnswerDeclaration, AnswerRole, AnswerValueSource, PremiseModality,
    PremiseOperand, PremiseRequirement, RequiredIntent, RequiredProjection, SourceRequirement,
    WitnessMultiplicity,
};
use brain_planner::query::{
    BranchId, Comparison, EvidenceProjection, Expr, Field, IdentityType, JoinKey, JoinKind,
    Operand, Projection, QueryScope, ReadDomain, ReadSource, RelationOccurrence, RowOperator,
    RowPlan, RowShape, Scalar, ScalarType, TimeAxis, TimeForm, Var,
};
use brain_protocol::{
    EntityCreateRequest, EvidenceRefWire, RequestBody, ResponseBody, SchemaScope,
    SchemaUploadRequest, StatementCreateRequest, StatementKindWire, StatementObjectWire,
    StatementValueWire,
};
use serde_json::{json, Value as Json};

use super::generated::{
    cases, pin, proof_arm, proof_fact, proof_occurrence, proof_paging, proof_request, Case,
    ProofLog,
};
use super::reference::proofs::{
    self, Arm, Decision, Execution, Image, Input, Occurrence, Paging, Rank, RankPool,
};
use super::reference::{Id, Key, Value, Write};
use super::{entity, now, Composition, Fact, Kind, Lab, Memory, Role, Setup, ENTITY, EXACT, SPACE};
use crate::harness::lab::PausedLab;

#[derive(Clone)]
struct EdgeWrite {
    fact: super::reference::Fact,
    source: Id,
}

struct Workload {
    graph: Case,
    request: proofs::Request,
    writes: Vec<EdgeWrite>,
    noise: Vec<Id>,
    root: Id,
}

impl Workload {
    fn new(graph: Case, depth: Id, terminal: Value, fanout: Id, shared: bool) -> Self {
        // The first two arms have disjoint predicates. The last arm has a legal
        // range with no compatible join (or no edge for a one-hop request).
        let arms: Vec<_> = (0..3)
            .map(|arm| {
                proof_arm(
                    arm,
                    arm,
                    (0..depth)
                        .map(|hop| proof_occurrence((arm + 1) * depth, hop + 1, hop, hop + 1))
                        .collect(),
                )
            })
            .collect();
        let mut writes = Vec::new();
        let mut source = 0;
        let mut vertex = 1;
        let mut claim = 0;
        for arm in &arms {
            let multiplicity = if arm.id == 0 { fanout } else { 1 };
            for _ in 0..multiplicity {
                let mut subject = 0;
                for (hop, occurrence) in arm.occurrences.iter().enumerate() {
                    let last = hop + 1 == arm.occurrences.len();
                    if arm.id == 2 && last {
                        if depth == 1 {
                            break;
                        }
                        vertex += 1;
                        subject = vertex;
                    }
                    if !shared || hop == 0 || last {
                        source += 1;
                    }
                    claim += 1;
                    let object = if last {
                        terminal.clone()
                    } else {
                        vertex += 1;
                        Value::Entity(vertex)
                    };
                    writes.push(EdgeWrite {
                        fact: proof_fact(claim, occurrence, subject, object),
                        source,
                    });
                    subject = vertex;
                }
            }
        }
        let mut request = proof_request(arms);
        request
            .bindings
            .insert(0, Input::Spelling(vec![graph.name(0)]));
        Self {
            graph,
            request,
            writes,
            noise: (1..=fanout).map(|offset| source + offset).collect(),
            root: 0,
        }
    }

    fn entity_name(&self, id: Id) -> String {
        self.graph.name(id)
    }

    fn predicate(&self, id: Id) -> String {
        self.graph.predicate(id)
    }

    fn predicate_ids(&self) -> BTreeSet<Id> {
        self.request
            .arms
            .iter()
            .flat_map(|arm| {
                arm.occurrences
                    .iter()
                    .map(|occurrence| occurrence.predicate)
            })
            .collect()
    }
}

struct Fixture {
    workload: Workload,
    entities: BTreeMap<Id, Key>,
    claims: BTreeMap<Id, (Key, String)>,
    sources: BTreeMap<Id, MemoryId>,
    namespace: NamespaceId,
    cutoff: u64,
}

fn wire_value(value: &Value) -> StatementValueWire {
    match value {
        Value::Integer(value) => StatementValueWire::Integer(*value),
        Value::Boolean(value) => StatementValueWire::Bool(*value),
        Value::Text(value) => StatementValueWire::Text(value.clone()),
        Value::Bytes(value) => StatementValueWire::Blob(value.clone()),
        _ => panic!("fixture terminal is a writable literal"),
    }
}

impl Fixture {
    async fn write(lab: &mut Lab, workload: Workload, organization: u32, reverse: bool) -> Self {
        let mut extracted_entities = BTreeSet::new();
        let mut entities = BTreeSet::from([workload.root]);
        let mut by_source: BTreeMap<_, Vec<_>> = BTreeMap::new();
        for edge in &workload.writes {
            entities.insert(edge.fact.subject);
            if let Value::Entity(id) = edge.fact.object {
                entities.insert(id);
                extracted_entities.extend([edge.fact.subject, id]);
            }
            by_source.entry(edge.source).or_default().push(&edge.fact);
        }
        let mut source_rows: Vec<_> = by_source.into_iter().collect();
        source_rows.extend(workload.noise.iter().map(|&id| (id, Vec::new())));
        if reverse {
            source_rows.reverse();
        }
        let mut sources = BTreeMap::new();
        for (id, facts) in source_rows {
            let mut composition = Composition::new();
            let mut clauses = Vec::new();
            for fact in facts {
                let subject = workload.entity_name(fact.subject);
                composition = composition.name(&subject, Kind::Organization);
                match fact.object {
                    Value::Entity(target) => {
                        let object = workload.entity_name(target);
                        let predicate = workload.predicate(fact.predicate);
                        let clause = format!("{subject} {predicate} {object}");
                        composition = composition.name(&object, Kind::Organization).fact(
                            Fact::new(&clause, &predicate, &predicate)
                                .subject(Role::named(&subject, Kind::Organization))
                                .object(Role::named(&object, Kind::Organization)),
                        );
                        clauses.push(clause);
                    }
                    _ => clauses.push(subject),
                }
            }
            clauses.push(format!("{} source {id}", workload.graph.seed));
            let memory = Memory::new(clauses.join(". ")).said_on("1969-12-31");
            let source = lab.write(&memory, &composition).await.settled().memory;
            sources.insert(id, MemoryId::from_raw(source));
        }
        let stored_entities = lab.entities().await;
        let mut writer = lab
            .space_client(SPACE, brain_metadata::api_keys::bits::ENCODE)
            .await;
        let mut entity_receipts = BTreeMap::new();
        for id in entities {
            let name = workload.entity_name(id);
            let key = if extracted_entities.contains(&id) {
                let matching: Vec<_> = stored_entities
                    .iter()
                    .filter(|entity| crate::harness::reads::is_named(entity, &name))
                    .collect();
                assert_eq!(matching.len(), 1, "extracted entity {name}");
                matching[0].entity_id
            } else {
                let (_, response) = writer
                    .call(RequestBody::EntityCreate(EntityCreateRequest {
                        entity_type_id: organization,
                        canonical_name: name.clone(),
                        aliases: Vec::new(),
                        attributes_blob: Vec::new(),
                        session_id: 0,
                        act_as: None,
                    }))
                    .await;
                let ResponseBody::EntityCreate(created) = response else {
                    panic!("fixture entity {name}: {response:?}");
                };
                created.entity_id
            };
            entity_receipts.insert(id, key);
        }
        let entities = entity_receipts;
        let stored_claims = lab.statements().await;
        let mut claims = BTreeMap::new();
        for edge in &workload.writes {
            let subject = entities[&edge.fact.subject];
            let source = sources[&edge.source].to_be_bytes();
            let (claim, predicate) = if let Value::Entity(target) = edge.fact.object {
                let matches: Vec<_> = stored_claims.iter().filter(|claim| {
                    claim.subject == subject
                        && claim.object == StatementObjectWire::EntityRef(entities[&target])
                        && matches!(&claim.evidence, EvidenceRefWire::Inline(ids) if ids.contains(&source))
                }).collect();
                assert_eq!(matches.len(), 1, "generated edge {}", edge.fact.id);
                (matches[0].statement_id, matches[0].predicate.clone())
            } else {
                let predicate = format!(
                    "{}:{}",
                    SPACE.namespace,
                    workload.predicate(edge.fact.predicate)
                );
                let (_, response) = writer
                    .call(RequestBody::StatementCreate(StatementCreateRequest {
                        subject,
                        object: StatementObjectWire::Value(wire_value(&edge.fact.object)),
                        kind: StatementKindWire::Fact,
                        predicate: predicate.clone(),
                        confidence: 1.0,
                        evidence: EvidenceRefWire::Inline(vec![source]),
                        extractor_id: 0,
                        valid_from_unix_nanos: 1,
                        valid_to_unix_nanos: 0,
                        event_at_unix_nanos: 0,
                        schema_version: 1,
                        session_id: 0,
                        act_as: None,
                    }))
                    .await;
                let ResponseBody::StatementCreate(created) = response else {
                    panic!("generated terminal {}: {response:?}", edge.fact.id);
                };
                (created.statement_id, predicate)
            };
            claims.insert(edge.fact.id, (claim, predicate));
        }
        let namespace = sources.values().next().unwrap().namespace();
        Self {
            workload,
            entities,
            claims,
            sources,
            namespace,
            cutoff: now(),
        }
    }

    fn oracle(&self, paging: &Paging, execution: &Execution, rank: bool) -> proofs::Read {
        self.oracle_for(paging, execution, rank, None, None)
    }

    fn oracle_for(
        &self,
        paging: &Paging,
        execution: &Execution,
        rank: bool,
        anchor: Option<Id>,
        premise_object: Option<Id>,
    ) -> proofs::Read {
        let mut writes = ProofLog::default();
        for &id in self.entities.keys() {
            writes.committed(1, Write::Entity(id));
            writes.committed(
                1,
                Write::Alias {
                    entity: id,
                    spelling: self.workload.entity_name(id),
                },
            );
        }
        let sources: BTreeMap<_, _> = self
            .sources
            .keys()
            .map(|&id| {
                (
                    id,
                    writes.image(2, id, Some(SAID_AT), encoded_source_bytes()),
                )
            })
            .collect();
        // Canonical choice breaks ties on the storage identities returned by the writes.
        let mut ordered: Vec<_> = self.workload.writes.iter().collect();
        ordered.sort_by_key(|edge| self.claims[&edge.fact.id].0);
        let mut claims = BTreeMap::new();
        for (index, edge) in ordered.into_iter().enumerate() {
            let original = edge.fact.id;
            let mut fact = edge.fact.clone();
            fact.id = index as Id + 1;
            if !matches!(fact.object, Value::Entity(_)) {
                fact.times.valid_from = Some(1);
            }
            let occurrence = self
                .workload
                .request
                .arms
                .iter()
                .flat_map(|arm| &arm.occurrences)
                .find(|occurrence| occurrence.predicate == fact.predicate)
                .unwrap();
            let roles = [
                (occurrence.subject.id, Value::Entity(fact.subject)),
                (occurrence.object.id, fact.object.clone()),
            ];
            claims.insert(original, writes.assertion(2, fact));
            writes.cite(
                2,
                claims[&original],
                sources[&edge.source],
                occurrence.id,
                roles,
            );
        }
        let mut rank_pool = RankPool::default();
        if rank {
            rank_pool
                .hits
                .extend(self.workload.noise.iter().map(|id| Rank {
                    source: sources[id],
                    score: 1,
                    excerpt_bytes: None,
                }));
        }
        let mut selected = pin(2);
        selected.valid = 1;
        let mut request = self.workload.request.clone();
        if let Some(anchor) = anchor {
            request
                .bindings
                .insert(0, Input::Exact(Value::Entity(anchor)));
        }
        if let Some(object) = premise_object {
            let first = &request.arms[0].occurrences[0];
            request.arms[0].premise = Some(proofs::Premise {
                occurrence: first.id,
                subject_role: first.subject.id,
                target_role: first.object.id,
                expected: Value::Entity(object),
                rivals: proofs::RivalRule::None,
            });
        }
        writes
            .log
            .proof_read(selected, &request, execution, &rank_pool, paging)
    }

    fn claim_ids_by_order(&self) -> Vec<Key> {
        let mut ids: Vec<_> = self.claims.values().map(|(claim, _)| *claim).collect();
        ids.sort_unstable();
        ids
    }

    fn source_coordinate(&self, image: Image, read: &VersionRead<'_>) -> (Key, RecordStamp) {
        let source = self.sources[&image.id];
        (
            source.to_be_bytes(),
            recorded(read, VersionRow::Memory(source)),
        )
    }
}

// The harness timestamps a calendar day at noon UTC.
const SAID_AT: i64 = -43_200_000_000_000;

fn encoded_source_bytes() -> usize {
    std::mem::size_of::<Key>()
}

fn recorded(read: &VersionRead<'_>, row: VersionRow) -> RecordStamp {
    read.image(row)
        .unwrap()
        .expect("write receipt at the selected record")
        .header()
        .id()
        .recorded_from()
}

#[derive(Clone, Copy)]
struct Fields {
    occurrence: RelationOccurrence,
    claim: Var,
    subject: Var,
    object: Var,
    predicate: Var,
    label: Var,
    text: Var,
    event: Var,
}

impl Fields {
    fn new(occurrence: &Occurrence) -> Self {
        let [claim, subject, object, predicate, label, text, event] =
            std::array::from_fn(|offset| Var(occurrence.id * 7 + offset as u32));
        Self {
            occurrence: RelationOccurrence(occurrence.id),
            claim,
            subject,
            object,
            predicate,
            label,
            text,
            event,
        }
    }

    fn scan(self, scope: QueryScope) -> RowPlan {
        let shape = RowShape::new(vec![
            Field::required(self.claim, ScalarType::Identity(IdentityType::Claim)),
            Field::required(self.subject, ENTITY),
            Field::optional(self.object, ENTITY),
            Field::required(self.predicate, ScalarType::Unsigned),
            Field::required(self.label, ScalarType::Text),
            Field::optional(self.text, ScalarType::Text),
            Field::time(
                self.event,
                self.occurrence,
                TimeAxis::Event,
                TimeForm::Point,
            ),
        ])
        .unwrap();
        let source = ReadSource::new("claims", self.occurrence, shape, Vec::new()).unwrap();
        RowPlan::new(scope, RowOperator::Scan(source), Vec::new()).unwrap()
    }
}

fn equal(field: Var, literal: Scalar) -> Expr {
    Expr::Compare(
        Comparison::Equal,
        Operand::Field(field),
        Operand::Literal(literal),
    )
}

impl Fixture {
    fn intent(
        &self,
        resident: &ResidentRecallRead<'_>,
        scope: QueryScope,
        options: &ReadOptions,
    ) -> RequiredIntent {
        let txn = resident.scoped().transaction();
        let mut stored_predicates = BTreeMap::new();
        for edge in &self.workload.writes {
            let claim = self.claims[&edge.fact.id].0;
            let stored = statement_get(txn, StatementId::from_bytes(claim))
                .unwrap()
                .expect("published claim");
            let previous = stored_predicates.insert(edge.fact.predicate, stored.predicate);
            assert!(previous.is_none_or(|id| id == stored.predicate));
        }
        let predicates: BTreeMap<_, _> = self
            .workload
            .predicate_ids()
            .into_iter()
            .map(|id| {
                // Open-vocabulary extraction and direct typed writes can use different scopes.
                let predicate = stored_predicates.get(&id).copied().unwrap_or_else(|| {
                    predicate_lookup_by_qname(
                        txn,
                        DeclScope::space(SPACE.namespace, SPACE.id()),
                        &self.workload.predicate(id),
                    )
                    .unwrap()
                    .expect("declared predicate for an empty range")
                    .id
                });
                (id, predicate)
            })
            .collect();
        assert_eq!(
            predicates.values().collect::<BTreeSet<_>>().len(),
            predicates.len(),
            "fixture predicates have independent meanings"
        );
        let plans = self
            .workload
            .request
            .arms
            .iter()
            .map(|arm| self.arm(arm, scope, &predicates, options))
            .collect();
        RequiredIntent::checked(RequiredProjection::Path, AnswerCardinality::Single, plans).unwrap()
    }

    fn arm(
        &self,
        arm: &Arm,
        scope: QueryScope,
        predicates: &BTreeMap<Id, PredicateId>,
        options: &ReadOptions,
    ) -> (RowPlan, AnswerDeclaration) {
        let terminal = Fields::new(arm.occurrences.last().unwrap());
        let mut declaration = AnswerDeclaration::rows([], WitnessMultiplicity::Canonical);
        declaration.values.push(AnswerValueSource::ClaimObject {
            occurrence: terminal.occurrence,
            claim: terminal.claim,
        });
        let mut joined = None;
        for (index, occurrence) in arm.occurrences.iter().enumerate() {
            let fields = Fields::new(occurrence);
            let predicate = Scalar::Unsigned(u64::from(predicates[&occurrence.predicate].raw()));
            let mut tests = vec![equal(fields.predicate, predicate.clone())];
            if index == 0 {
                let subject = entity(self.entities[&options.anchor.unwrap_or(self.workload.root)]);
                tests.push(equal(fields.subject, subject.clone()));
                if let Some(premise) = options.premise.filter(|_| arm.id == 0) {
                    let mut operands = vec![PremiseOperand::new(fields.subject, subject)];
                    if let PremiseFixture::Object(id) = premise {
                        let object = entity(self.entities[&id]);
                        tests.push(equal(fields.object, object.clone()));
                        operands.push(PremiseOperand::new(fields.object, object));
                    }
                    declaration.premise = Some(PremiseRequirement::new(
                        fields.occurrence,
                        fields.subject,
                        PremiseOperand::new(fields.predicate, predicate),
                        premise.role(),
                        operands.into_boxed_slice(),
                        PremiseModality::Actual,
                        Box::new([]),
                    ));
                }
            }
            declaration.roles.extend([
                (fields.occurrence, AnswerRole::Subject, fields.subject),
                (fields.occurrence, AnswerRole::Object, fields.object),
                (fields.occurrence, AnswerRole::Predicate, fields.predicate),
            ]);
            declaration
                .sources
                .push((fields.occurrence, SourceRequirement::CitingSource));
            let scan = RowPlan::new(
                scope,
                RowOperator::Filter(Expr::And(tests.into_boxed_slice())),
                vec![fields.scan(scope)],
            )
            .unwrap();
            let plan = match joined {
                Some((left, output)) => RowPlan::new(
                    scope,
                    RowOperator::Join {
                        kind: JoinKind::Inner,
                        keys: Box::new([JoinKey {
                            left: output,
                            right: fields.subject,
                        }]),
                        residual: None,
                    },
                    vec![left, scan],
                )
                .unwrap(),
                None => scan,
            };
            joined = Some((plan, fields.object));
        }
        let output = RowPlan::new(
            scope,
            RowOperator::Project(Projection {
                values: Box::new([terminal.claim]),
                premise: Box::new([]),
                evidence: EvidenceProjection::All,
            }),
            vec![joined.unwrap().0],
        )
        .unwrap();
        (output, declaration)
    }
}

use brain_planner::executor::coverage_assembly::{
    CoverageError, CoverageInsufficiency, Envelope, ObligationState, OmissionCount, PageCost,
    RankedDelivery, RankedPool, RankedPopulation, SourceImage,
};
use brain_planner::executor::{
    PageAccessError, PageBinding, ResidentProofDisposition, ResidentProofPremise,
    ResidentProofRequest, ResidentProofResult, ResidentRankedContext,
};
use brain_planner::plan::recall::BoundRecall;
use brain_planner::query::{
    AnswerAtom, AnswerDelivery, AnswerDeliveryFailure, AnswerDisposition, AnswerInsufficiency,
    AnswerNegativeRule, AnswerOccurrence, AnswerProof, CompleteAnswer, IncompleteCause,
    IncompleteReason, InterpretationId, OperatorBudget, QueryStop, ReadStatus, ResolutionFault,
    SupportedAbstention, VersionedRow,
};

#[derive(Clone, Copy)]
enum RankedInput {
    None,
    Tied,
    Stopped,
}

#[derive(Clone, Copy)]
enum PremiseFixture {
    Subject,
    Object(Id),
}

impl PremiseFixture {
    fn role(self) -> AnswerRole {
        match self {
            Self::Subject => AnswerRole::Subject,
            Self::Object(_) => AnswerRole::Object,
        }
    }
}

struct ReadOptions {
    paging: Paging,
    coverage: RequiredCoverage,
    ranked: RankedInput,
    revoke_on_resume: bool,
    premise: Option<PremiseFixture>,
    anchor: Option<Id>,
    record: Option<u64>,
    work: usize,
}

impl ReadOptions {
    fn new(slots: usize, sources: usize) -> Self {
        Self {
            paging: proof_paging(slots, sources, EXACT.bytes),
            coverage: RequiredCoverage::Covered,
            ranked: RankedInput::None,
            revoke_on_resume: false,
            premise: None,
            anchor: None,
            record: None,
            work: EXACT.work,
        }
    }
}

#[derive(Debug, Eq, PartialEq)]
enum Terminal {
    Value(Json),
    Absence,
    Ambiguous,
    Pending,
    TooWide,
    ReadStop(&'static str),
    AccessRevoked,
    PremiseUncertain,
}

impl Terminal {
    fn fixture_status(&self) -> Json {
        match self {
            Self::Value(value) => json!({"kind": "complete", "value": value}),
            Self::Absence => json!({"kind": "supported_abstention", "reason": "scoped_absence"}),
            Self::Ambiguous => json!({"kind": "ambiguous", "reason": "incompatible_values"}),
            Self::Pending => json!({"kind": "pending"}),
            Self::TooWide => json!({"kind": "insufficient", "reason": "proof_too_wide"}),
            Self::ReadStop(reason) => json!({"kind": "insufficient", "reason": reason}),
            Self::AccessRevoked => json!({"kind": "insufficient", "reason": "access_revoked"}),
            Self::PremiseUncertain => {
                json!({"kind": "insufficient", "reason": "premise_uncertain"})
            }
        }
    }
}

fn terminal(disposition: ResidentProofDisposition<'_>) -> Terminal {
    use AnswerDisposition::{Ambiguous, Complete, Insufficient};
    match disposition {
        ResidentProofDisposition::Answer(Complete(value, _)) => Terminal::Value(answer_json(value)),
        ResidentProofDisposition::Answer(AnswerDisposition::SupportedAbstention(
            SupportedAbstention::ScopedAbsence(_),
        )) => Terminal::Absence,
        ResidentProofDisposition::Answer(Ambiguous(_)) => Terminal::Ambiguous,
        ResidentProofDisposition::Answer(Insufficient(AnswerInsufficiency::Delivery(
            AnswerDelivery::Pending,
        ))) => Terminal::Pending,
        ResidentProofDisposition::Answer(Insufficient(AnswerInsufficiency::Delivery(
            AnswerDelivery::Failed(AnswerDeliveryFailure::BundleTooWide),
        ))) => Terminal::TooWide,
        ResidentProofDisposition::Answer(Insufficient(AnswerInsufficiency::Execution(status)))
        | ResidentProofDisposition::Binding(status) => Terminal::ReadStop(read_stop(status)),
        ResidentProofDisposition::Answer(Insufficient(AnswerInsufficiency::Resolution(
            ResolutionFault::Stopped(stop),
        ))) => Terminal::ReadStop(stop_reason(stop)),
        ResidentProofDisposition::Delivery(CoverageError::Access(
            brain_planner::executor::PageIncomplete::AccessRevoked,
        )) => Terminal::AccessRevoked,
        ResidentProofDisposition::Delivery(CoverageError::RequiredRead { outcome, .. }) => {
            Terminal::ReadStop(read_stop(outcome.status()))
        }
        ResidentProofDisposition::Delivery(CoverageError::Stopped(stop)) => {
            Terminal::ReadStop(stop_reason(*stop))
        }
        ResidentProofDisposition::Delivery(CoverageError::Cancelled) => {
            Terminal::ReadStop("cancelled")
        }
        ResidentProofDisposition::Premise(_, ResidentProofPremise::Uncertain(_)) => {
            Terminal::PremiseUncertain
        }
        ResidentProofDisposition::Delivery(error) => {
            panic!("unexpected proof delivery fault: {error:?}")
        }
        ResidentProofDisposition::Answer(other) => {
            panic!("unexpected answer disposition: {other:?}")
        }
        ResidentProofDisposition::Premise(branch, verdict) => {
            panic!("unexpected premise in {branch:?}: {verdict:?}")
        }
    }
}

fn stop_reason(stop: QueryStop) -> &'static str {
    match stop {
        QueryStop::Rows => "row_budget",
        QueryStop::Work => "work_budget",
        QueryStop::Frontier => "frontier_budget",
        QueryStop::Deadline => "deadline",
        QueryStop::Cancelled => "cancelled",
    }
}

fn read_stop(status: &ReadStatus) -> &'static str {
    match status {
        ReadStatus::Incomplete(IncompleteCause::Unsettled) => "pending_publication",
        ReadStatus::Incomplete(IncompleteCause::PendingOverlay) => "pending_overlay",
        ReadStatus::Incomplete(IncompleteCause::UncoveredDomain) => "uncovered_domain",
        ReadStatus::Incomplete(IncompleteCause::Ledger(reasons))
            if reasons.contains(IncompleteReason::Stopped(QueryStop::Work)) =>
        {
            stop_reason(QueryStop::Work)
        }
        ReadStatus::HistoryUnavailable => "history_unavailable",
        ReadStatus::Faulted(_) => "required_read_fault",
        ReadStatus::Cancelled => "cancelled",
        _ => "required_read_incomplete",
    }
}

fn answer_json(value: CompleteAnswer<'_>) -> Json {
    match value {
        CompleteAnswer::Single(record) => {
            json!({"kind": "single", "records": [record_json(record)]})
        }
        CompleteAnswer::Exists(value) => json!({"kind": "exists", "value": value}),
        CompleteAnswer::Set(records) => {
            json!({"kind": "set", "records": records.iter().map(record_json).collect::<Vec<_>>()})
        }
        CompleteAnswer::Aggregate(records) => {
            json!({"kind": "aggregate", "records": records.iter().map(record_json).collect::<Vec<_>>()})
        }
    }
}

fn record_json(record: &[AnswerAtom]) -> Vec<Json> {
    record
        .iter()
        .map(|atom| match atom {
            AnswerAtom::Scalar(scalar) => scalar_json(scalar),
            AnswerAtom::Object(object) => object_json(object),
            AnswerAtom::Event(_) => panic!("claim reads do not project event grouping keys"),
        })
        .collect()
}

fn object_json(object: &StatementObject) -> Json {
    let identity =
        |kind: &str, id: Key| json!({"kind": "identity", "type": kind, "value": hex_bytes(&id)});
    match object {
        StatementObject::Entity(id) => identity("entity", id.to_bytes()),
        StatementObject::Memory(id) => identity("memory", id.to_be_bytes()),
        StatementObject::Statement(id) => identity("claim", id.to_bytes()),
        StatementObject::Value(value) => match value {
            StatementValue::Integer(value) => {
                json!({"kind": "integer", "value": value.to_string()})
            }
            StatementValue::Bool(value) => json!({"kind": "bool", "value": value}),
            StatementValue::Text(value) => json!({"kind": "text", "value": value}),
            StatementValue::Blob(value) => json!({"kind": "bytes", "value": hex_bytes(value)}),
            StatementValue::Float(value) => {
                json!({"kind": "float", "value": format!("{:016x}", value.to_bits())})
            }
            StatementValue::UnixNanos(value) => {
                json!({"kind": "time", "axis": "stated", "value": value.to_string()})
            }
            StatementValue::Time(_) => {
                panic!("this claim workload declares no stated-time terminals")
            }
        },
    }
}

fn scalar_json(value: &Scalar) -> Json {
    match value {
        Scalar::Null(kind) => json!({"kind": "null", "type": format!("{kind:?}")}),
        Scalar::Bool(value) => json!({"kind": "bool", "value": value}),
        Scalar::Integer(value) => json!({"kind": "integer", "value": value.to_string()}),
        Scalar::Unsigned(value) => json!({"kind": "unsigned", "value": value.to_string()}),
        Scalar::Float(value) => {
            json!({"kind": "float", "value": format!("{:016x}", value.get().to_bits())})
        }
        Scalar::Text(value) => json!({"kind": "text", "value": value}),
        Scalar::Bytes(value) => json!({"kind": "bytes", "value": hex_bytes(value)}),
        Scalar::Identity(kind, id) => {
            json!({"kind": "identity", "type": format!("{kind:?}").to_ascii_lowercase(), "value": hex_bytes(id)})
        }
        Scalar::Time(axis, value) => {
            json!({"kind": "time", "axis": format!("{axis:?}"), "value": axis_value(*axis, *value)})
        }
        Scalar::Interval(range) => {
            let axis = range.axis();
            let (start, end) = range.bounds();
            json!({"kind": "interval", "axis": format!("{axis:?}"), "value": [start.map(|value| axis_value(axis, value)), end.map(|value| axis_value(axis, value))]})
        }
        Scalar::MissingTime(axis, form) => {
            json!({"kind": "missing_time", "axis": format!("{axis:?}"), "form": format!("{form:?}")})
        }
    }
}

fn axis_value(axis: TimeAxis, value: u64) -> String {
    if axis == TimeAxis::SaidAt {
        (value ^ TimeAxis::said_at_key(0)).cast_signed().to_string()
    } else {
        value.to_string()
    }
}

fn hex_bytes(bytes: &[u8]) -> String {
    use std::fmt::Write as _;

    let mut result = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(result, "{byte:02x}").unwrap();
    }
    result
}

fn stamp_json(stamp: RecordStamp) -> Json {
    let (wal, ordinal) = stamp.wal_order();
    json!([stamp.recorded_at().to_string(), wal.to_string(), ordinal])
}

fn domain_json(domain: ReadDomain) -> Json {
    let scope = domain.scope().identity();
    json!({
        "namespace": hex_bytes(scope.namespace().as_bytes()),
        "space": scope.space().0.to_string(),
        "generation": scope.generation().to_string(),
        "record": domain.record().map(stamp_json),
        "valid": domain.valid_at().map(|value| value.to_string()),
    })
}

fn proof_json(key: usize, proof: &AnswerProof) -> Json {
    let occurrences: Vec<_> = proof
        .derivation()
        .occurrences()
        .iter()
        .map(|occurrence| {
            let roles: Vec<_> = occurrence.roles().iter()
            .map(|(role, value)| json!({"role": format!("{role:?}"), "value": scalar_json(value)}))
            .collect();
            let witnesses: Vec<_> = occurrence
                .witnesses()
                .iter()
                .map(|witness| {
                    let coordinate = witness.coordinate();
                    let claim = witness
                        .claim()
                        .expect("claim proof carries claim coordinates");
                    let source = coordinate
                        .source()
                        .expect("source required by checked answer");
                    json!({
                        "claim": hex_bytes(&coordinate.row().id),
                        "claim_record": stamp_json(coordinate.row().recorded_from),
                        "source": hex_bytes(&source.id),
                        "source_record": stamp_json(source.recorded_from),
                        "predicate": claim.predicate().raw(),
                        "polarity": format!("{:?}", claim.polarity()),
                        "modality": format!("{:?}", claim.modality()),
                        "valid": [claim.valid().from(), claim.valid().to()],
                        "event_at": claim.event_at().map(|at| at.to_string()),
                        "said_at": witness.said_at().map(|at| at.to_string()),
                        "span": coordinate.span().map(|span| [span.start(), span.end()]),
                    })
                })
                .collect();
            json!({"id": occurrence.id().0, "roles": roles, "witnesses": witnesses})
        })
        .collect();
    json!({"key": key, "branch": proof.branch().0, "record": record_json(proof.record()), "occurrences": occurrences})
}

fn oracle_answer(value: &Value) -> Json {
    let atom = match value {
        Value::Integer(n) => json!({"kind": "integer", "value": n.to_string()}),
        Value::Boolean(flag) => json!({"kind": "bool", "value": flag}),
        Value::Text(text) => json!({"kind": "text", "value": text}),
        Value::Bytes(bytes) => json!({"kind": "bytes", "value": hex_bytes(bytes)}),
        _ => panic!("oracle expects one stored literal"),
    };
    json!({"kind": "single", "records": [[atom]]})
}

fn assert_role(occurrence: &AnswerOccurrence, role: AnswerRole, expected: Scalar) {
    assert_eq!(
        occurrence
            .roles()
            .iter()
            .find(|(name, _)| *name == role)
            .map(|(_, value)| value),
        Some(&expected),
        "occurrence {} role {role:?}",
        occurrence.id().0
    );
}

impl Fixture {
    fn assert_proof(
        &self,
        proof: &AnswerProof,
        expected: &proofs::Bundle,
        read: &VersionRead<'_>,
        txn: &redb::ReadTransaction,
    ) {
        assert_eq!(proof.branch(), BranchId(expected.key.arm));
        assert_eq!(
            json!({"kind": "single", "records": [record_json(proof.record())]}),
            oracle_answer(&expected.key.member)
        );
        let occurrences = proof.derivation().occurrences();
        assert_eq!(occurrences.len(), expected.witnesses.len());
        let claims = self.claim_ids_by_order();
        for (occurrence, expected) in occurrences.iter().zip(&expected.witnesses) {
            assert_eq!(occurrence.id(), RelationOccurrence(expected.occurrence));
            let [witness] = occurrence.witnesses() else {
                panic!("each generated occurrence has its own citation");
            };
            let claim_id = claims[expected.fact.id as usize - 1];
            let row = VersionRow::Statement(StatementId::from_bytes(claim_id));
            let coordinate = witness.coordinate();
            assert_eq!(coordinate.row().scope, proof.domain().scope());
            assert_eq!(
                (coordinate.row().id, coordinate.row().recorded_from),
                (claim_id, recorded(read, row))
            );
            let source = coordinate.source().expect("checked source obligation");
            assert_eq!(source.scope, proof.domain().scope());
            assert_eq!(
                (source.id, source.recorded_from),
                self.source_coordinate(expected.source, read)
            );
            let claim = witness.claim().unwrap();
            assert_eq!(witness.said_at(), expected.times.said);
            assert_eq!(claim.event_at(), expected.times.event.map(|at| at as u64));
            assert_eq!(
                claim.valid().from(),
                expected.times.valid_from.map(|at| at as u64)
            );
            assert_eq!(
                claim.valid().to(),
                expected.times.valid_until.map(|at| at as u64)
            );
            assert_eq!(claim.polarity().is_denied(), !expected.affirmative);
            assert_eq!(claim.modality().is_asserted(), expected.asserted);
            let stored = statement_get(txn, StatementId::from_bytes(claim_id))
                .unwrap()
                .unwrap();
            assert_eq!(claim.predicate(), stored.predicate);
            assert_role(
                occurrence,
                AnswerRole::Predicate,
                Scalar::Unsigned(u64::from(stored.predicate.raw())),
            );
            let spec = &self.workload.request.arms[proof.branch().0 as usize].occurrences
                [expected.occurrence as usize - 1];
            let Value::Entity(subject) = expected.roles[&spec.subject.id] else {
                panic!("subject role is an entity")
            };
            assert_role(
                occurrence,
                AnswerRole::Subject,
                entity(self.entities[&subject]),
            );
            let object = match expected.roles[&spec.object.id] {
                Value::Entity(object) => entity(self.entities[&object]),
                _ => Scalar::Null(ENTITY),
            };
            assert_role(occurrence, AnswerRole::Object, object);
        }
    }
}

#[derive(Debug)]
struct Run {
    terminal: Terminal,
    pages: Vec<Json>,
    sizes: Vec<PageCost>,
    ranked: Vec<Id>,
    domain: Json,
    binding: String,
}

impl Fixture {
    fn run(&self, lab: &PausedLab, options: &ReadOptions, oracle: &proofs::Read) -> Run {
        lab.with_records(SPACE, self.namespace, |identity, row_scope, txn, keys| {
            let deadline = QueryDeadline::new(Instant::now() + EXACT.within, Arc::default());
            let policy = RecallReadPolicy::new(keys, &|_, _| true, &|_| true, &deadline, 1)
                .with_record_as_of(options.record);
            let read = ResidentRecallRead::open(txn, row_scope, policy).unwrap();
            let scope = QueryScope::from_authorized(identity);
            let domain = ReadDomain::scoped(scope, read.scoped());
            let domain_json = domain_json(domain);
            let versions = VersionRead::open(txn, row_scope, options.record).unwrap();
            let bound = BoundRecall::declared(self.intent(&read, scope, options), options.record);
            let binding =
                PageBinding::new(domain, [0; 32], None, u128::from(self.workload.graph.seed));
            let cap = PageCost::new(
                options.paging.caps.slots,
                options.paging.caps.sources,
                options.paging.caps.bytes,
            );
            let request = ResidentProofRequest::new(
                binding,
                OperatorBudget::new(
                    EXACT.rows as u64,
                    options.work as u64,
                    EXACT.bytes as u64,
                    EXACT.rows as u64,
                ),
                cap,
                options.coverage,
                InterpretationId::new(u128::from(self.workload.graph.seed)),
                AnswerNegativeRule::ScopedAbsence,
            );
            let discovery_calls = std::cell::Cell::new(0);
            let ranked: Option<ResidentRankedContext<'_, '_, Id>> = match options.ranked {
                RankedInput::None => None,
                RankedInput::Tied => Some(Box::new(|_, _, budget| {
                    discovery_calls.set(discovery_calls.get() + 1);
                    let mut pool =
                        RankedPool::new(RankedPopulation::Exhaustive, self.workload.noise.len());
                    for &id in &self.workload.noise {
                        let memory = self.sources[&id];
                        let image = VersionedRow {
                            scope,
                            kind: IdentityType::Memory,
                            id: memory.to_be_bytes(),
                            recorded_from: recorded(&versions, VersionRow::Memory(memory)),
                        };
                        let payload =
                            SourceImage::encode(image, encoded_source_bytes(), budget, || {
                                Box::new(image.id)
                            })
                            .unwrap();
                        let entry =
                            Envelope::new(options.paging.sizes.ranked_hit, 0, budget, || id)?;
                        assert!(pool.push(entry, Some(payload), budget)?);
                    }
                    Ok(pool)
                })),
                RankedInput::Stopped => Some(Box::new(|_, _, _| {
                    discovery_calls.set(discovery_calls.get() + 1);
                    Err(QueryStop::Work)
                })),
            };
            let result = read.execute_proof_recall(&bound, request, |_| Ok(binding), ranked);
            let ResidentProofResult::Bound(mut result) = result else {
                panic!("checked synthetic intent must bind");
            };
            let mut pages = Vec::new();
            let mut sizes = Vec::new();
            let mut optional = Vec::new();
            let mut emitted = 0;
            let binding_name = format!(
                "generated-{}-anchor-{}-{:032x}",
                self.workload.graph.seed,
                options.anchor.unwrap_or(self.workload.root),
                read.scoped().identity().opaque_value()
            );
            let final_disposition = loop {
                let status = terminal(result.disposition());
                let Some(page) = result.page() else {
                    pages.push(json!({"binding": binding_name, "domain": domain_json,
                        "ordinal": pages.len(), "pending_bundles": 0, "proofs": [],
                        "status": status.fixture_status()}));
                    assert_eq!(result.page_proofs().count(), 0);
                    if let Some(execution) = result.execution() {
                        assert!(execution.outstanding().is_some());
                    }
                    break status;
                };
                assert!(matches!(
                    page.execution().status(),
                    ReadStatus::ExhaustedExact(_)
                ));
                assert!(page.execution().outstanding().is_none());
                let expected = &oracle.pages[pages.len()];
                let required: Vec<_> = page.required().collect();
                assert_eq!(
                    required.len(),
                    expected.bundles.len(),
                    "seed {} page {} under {cap:?}: {status:?}, oracle {:?}",
                    self.workload.graph.seed,
                    pages.len(),
                    expected.delivery
                );
                let mut export = Vec::new();
                let mut published = result.page_proofs();
                for (bundle, expected_key) in required.into_iter().zip(&expected.bundles) {
                    let proof = published.next().expect("each delivered bundle has a proof");
                    let expected_bundle = oracle
                        .required
                        .iter()
                        .find(|proof| &proof.key == expected_key)
                        .unwrap();
                    self.assert_proof(proof, expected_bundle, &versions, txn);
                    assert_eq!(bundle.incidences(), proof.coordinates());
                    export.push(proof_json(emitted, proof));
                    emitted += 1;
                }
                assert_eq!(published.count(), 0, "only delivered proofs are visible");
                let expected_sources: BTreeSet<_> = expected
                    .sources
                    .iter()
                    .map(|&image| self.source_coordinate(image, &versions))
                    .collect();
                let actual_sources: BTreeSet<_> = page
                    .sources()
                    .map(|image| (image.version().id, image.version().recorded_from))
                    .collect();
                assert_eq!(actual_sources, expected_sources);
                let proofs::ResultCount::Exact(pending) = expected.pending_bundles else {
                    panic!("page is exact")
                };
                let proofs::ResultCount::Exact(incidences) = expected.pending_incidences else {
                    panic!("page is exact")
                };
                assert_eq!(page.pending().bundles(), pending);
                assert_eq!(page.pending().incidences(), incidences);
                for (&id, coverage) in &oracle.coverage {
                    let branch = BranchId(id);
                    match coverage {
                        proofs::Coverage::Exhausted => {
                            let all = oracle.required.iter().filter(|bundle| bundle.key.arm == id).count();
                            let pending = expected.owed.iter().filter(|(obligation, _)| obligation.arm == id)
                                .map(|(_, &(count, _))| count).sum::<usize>();
                            assert_eq!(page.branch(branch), Some(ObligationState::Witnessed {
                                emitted: all - pending,
                                pending,
                                unmet: 0,
                            }));
                        }
                        proofs::Coverage::ExhaustedEmpty => {
                            assert_eq!(page.branch(branch), Some(ObligationState::ExhaustedEmpty))
                        }
                        other => panic!("page unexpectedly published over {other:?}"),
                    }
                }
                let rank_ids: Vec<_> = page.ranked().copied().collect();
                assert_eq!(
                    rank_ids,
                    expected
                        .optional
                        .iter()
                        .map(|hit| hit.source.id)
                        .collect::<Vec<_>>()
                );
                optional.extend(rank_ids);
                sizes.push(page.used());
                pages.push(json!({"binding": binding_name, "domain": domain_json,
                    "ordinal": pages.len(), "pending_bundles": pending, "proofs": export,
                    "status": status.fixture_status()}));
                if !result.pending() {
                    if matches!(options.ranked, RankedInput::Stopped) {
                        assert!(matches!(
                            page.ranked_delivery(),
                            RankedDelivery::Unavailable(OmissionCount::Unknown)
                        ));
                    }
                    if let proofs::Delivery::TooWide { slots, sources, .. } = expected.delivery {
                        let Some(CoverageInsufficiency::ProofTooWide { needed }) = result.delivery_insufficiency() else {
                            panic!("an indivisible bundle requires an explicit delivery bound");
                        };
                        assert_eq!((needed.slots(), needed.sources()), (slots, sources));
                        assert!(needed.slots() > cap.slots() || needed.sources() > cap.sources() || needed.bytes() > cap.bytes());
                    }
                    if matches!(options.ranked, RankedInput::Tied) && status != Terminal::TooWide {
                        let proofs::ResultCount::Exact(count) = expected.optional_omissions else { panic!("ranked fixture is exhaustive") };
                        assert_eq!(page.ranked_delivery(), RankedDelivery::Delivered {
                            population: RankedPopulation::Exhaustive,
                            omitted: OmissionCount::Exact(count),
                        });
                    }
                    assert_eq!(result.premises().count(), usize::from(options.premise.is_some()));
                    for (branch, verdict) in result.premises() {
                        assert_eq!(branch, BranchId(0));
                        if status == Terminal::PremiseUncertain {
                            assert!(matches!(verdict, ResidentProofPremise::Uncertain(_)));
                        } else {
                            let ResidentProofPremise::Supported(witness) = verdict else {
                                panic!("the exact attributed tuple must support its premise: {verdict:?}");
                            };
                            assert_eq!(
                                witness.subject().to_bytes(),
                                self.entities[&self.workload.root]
                            );
                            let premise = options.premise.expect("a returned premise has a requirement");
                            assert_eq!(witness.role(), premise.role());
                            if let PremiseFixture::Object(id) = premise {
                                assert_eq!(witness.object_entity().map(|entity| entity.to_bytes()), Some(self.entities[&id]));
                            }
                        }
                    }
                    break status;
                }
                assert_eq!(status, Terminal::Pending);
                assert_eq!(
                    discovery_calls.get(),
                    0,
                    "mandatory continuation owns all remaining slots"
                );
                result = result.resume(binding, cap, |_| {
                    if options.revoke_on_resume {
                        Err(PageAccessError::Revoked)
                    } else {
                        Ok(binding)
                    }
                });
            };
            assert!(discovery_calls.get() <= 1);
            Run {
                terminal: final_disposition,
                pages,
                sizes,
                ranked: optional,
                domain: domain_json,
                binding: binding_name,
            }
        })
    }
}

fn emit_fixture(seed: u32, scenario: &str, run: &Run) {
    let Some(directory) = std::env::var_os("CARGO_READ_PATH_TYPED_FIXTURES") else {
        return;
    };
    let directory = std::path::PathBuf::from(directory);
    std::fs::create_dir_all(&directory).unwrap();
    let binding = format!("generated-{seed}");
    let fixture = json!({
        "schema": "typed-recall",
        "binding": run.binding,
        "domain": run.domain,
        "pages": run.pages,
        "passages": [],
    });
    let path = directory.join(format!("{binding}-{scenario}.json"));
    std::fs::write(path, serde_json::to_vec(&fixture).unwrap()).unwrap();
}

fn exact_value(value: &Value, oracle: &proofs::Read) -> Terminal {
    assert_eq!(
        oracle.decision,
        Decision::Complete(proofs::TypedValue::Scalar(value.clone()))
    );
    Terminal::Value(oracle_answer(value))
}

#[tokio::test]
async fn answer_proofs_and_pages_match_the_independent_oracle() {
    // Each entry changes a semantic axis: depth, typed value, fan-out or shared source.
    let variations = [
        (1, Value::Integer(i64::MAX), 1, false),
        (2, Value::Boolean(false), 2, false),
        (3, Value::Bytes(vec![0, 255]), 2, true),
        (2, Value::Text("𝛑".into()), 3, false),
        (1, Value::Text("9223372036854775807".into()), 1, false),
    ];
    let cases = cases();
    let mut lab = Lab::boot(
        Setup::default()
            .compose_attempts(1)
            .without_generated_links(),
    )
    .await;
    let organization = lab.declare_fixture_vocabulary().await.organization;
    let mut workloads = Vec::new();
    let mut schema = crate::support_harness::fixture_vocabulary(SPACE.namespace);
    for (index, (depth, value, fanout, shared)) in variations.into_iter().enumerate() {
        let mut graph = cases[index % cases.len()].clone();
        if shared {
            graph.alphabet.push('Λ');
        }
        graph.seed = graph
            .seed
            .wrapping_add(u32::try_from(index * cases.len()).unwrap());
        let workload = Workload::new(graph, depth, value.clone(), fanout, shared);
        for predicate in workload.predicate_ids() {
            let name = workload.predicate(predicate);
            writeln!(
                schema,
                "define predicate {name} {{ kind: Fact object: Any }}"
            )
            .unwrap();
        }
        workloads.push((workload, value, depth, shared));
    }
    let (_, response) = lab
        .space_client(SPACE, brain_metadata::api_keys::bits::SCHEMA_UPLOAD)
        .await
        .call(RequestBody::SchemaUpload(SchemaUploadRequest {
            schema_document: schema,
            dry_run: false,
            act_as: None,
            scope: SchemaScope::Space,
        }))
        .await;
    crate::support_harness::assert_vocabulary_declared(&response);

    let mut fixtures = Vec::new();
    for (index, (workload, value, depth, shared)) in workloads.into_iter().enumerate() {
        let fixture = Fixture::write(&mut lab, workload, organization, index % 2 != 0).await;
        fixtures.push((fixture, value, depth, shared));
    }
    let paused = lab.pause().await;
    for (fixture, value, depth, shared) in fixtures {
        let seed = fixture.workload.graph.seed;
        let sources = if shared { 2 } else { depth as usize };
        let exact = Execution::default();

        let single = ReadOptions::new(1, sources);
        let truth = fixture.oracle(&single.paging, &exact, false);
        assert_eq!(truth.pages.len(), 2);
        let delivered = fixture.run(&paused, &single, &truth);
        assert_eq!(delivered.terminal, exact_value(&value, &truth));
        emit_fixture(seed, "complete", &delivered);

        let mut full = ReadOptions::new(3, sources * 2 + 1);
        full.ranked = RankedInput::Tied;
        let truth = fixture.oracle(&full.paging, &exact, true);
        let unpaged = fixture.run(&paused, &full, &truth);
        assert_eq!(unpaged.terminal, exact_value(&value, &truth));
        assert_eq!(unpaged.ranked.len(), 1, "optional fills the last slot");
        let sequence = |run: &Run| {
            run.pages
                .iter()
                .flat_map(|page| page["proofs"].as_array().unwrap())
                .cloned()
                .collect::<Vec<_>>()
        };
        assert_eq!(sequence(&delivered), sequence(&unpaged));

        let mut cap = ReadOptions::new(1, sources);
        cap.paging.caps.bytes = delivered
            .sizes
            .iter()
            .map(|cost| cost.bytes())
            .max()
            .unwrap();
        let truth = fixture.oracle(&single.paging, &exact, false);
        assert_eq!(
            fixture.run(&paused, &cap, &truth).terminal,
            exact_value(&value, &truth)
        );

        let mut too_narrow = ReadOptions::new(1, sources - 1);
        let truth = fixture.oracle(&too_narrow.paging, &exact, false);
        assert_eq!(
            truth.decision,
            Decision::Insufficient(proofs::Reason::ProofTooWide)
        );
        assert_eq!(
            fixture.run(&paused, &too_narrow, &truth).terminal,
            Terminal::TooWide
        );
        if depth == 1 && matches!(value, Value::Integer(_)) {
            // Each branch has a single source. A byte cut can prevent the first whole bundle.
            too_narrow.paging.caps.sources = sources;
            too_narrow.paging.caps.bytes = delivered.sizes[0].bytes() - 1;
            let mut oracle_cap = single.paging.clone();
            let proofs::Delivery::TooWide { bytes, .. } = truth.pages[0].delivery else {
                panic!("the reference has a required bundle");
            };
            oracle_cap.caps.bytes = bytes - 1;
            let truth = fixture.oracle(&oracle_cap, &exact, false);
            assert_eq!(
                fixture.run(&paused, &too_narrow, &truth).terminal,
                Terminal::TooWide
            );

            let mut unattributed = ReadOptions::new(2, sources * 2);
            unattributed.premise = Some(PremiseFixture::Subject);
            let truth = fixture.oracle(&unattributed.paging, &exact, false);
            let missing_attribution = fixture.run(&paused, &unattributed, &truth);
            assert_eq!(missing_attribution.terminal, Terminal::PremiseUncertain);
        }

        if shared {
            let mut empty = ReadOptions::new(2, sources * 2);
            empty.anchor = fixture
                .entities
                .keys()
                .copied()
                .find(|&id| id != fixture.workload.root);
            let truth = fixture.oracle_for(&empty.paging, &exact, false, empty.anchor, None);
            assert_eq!(truth.decision, Decision::ScopedAbsence);
            let absent = fixture.run(&paused, &empty, &truth);
            assert_eq!(absent.terminal, Terminal::Absence);
            emit_fixture(seed, "scoped-absence", &absent);

            let mut revoke = ReadOptions::new(1, sources);
            revoke.revoke_on_resume = true;
            let truth = fixture.oracle(&revoke.paging, &exact, false);
            let revoked = fixture.run(&paused, &revoke, &truth);
            assert_eq!(revoked.terminal, Terminal::AccessRevoked);
            assert_eq!(revoked.sizes.len(), 1);

            let mut incomplete = ReadOptions::new(2, sources * 2);
            incomplete.coverage = RequiredCoverage::Unsettled;
            let stopped = Execution {
                branches: fixture
                    .workload
                    .request
                    .arms
                    .iter()
                    .map(|arm| {
                        (
                            arm.id,
                            proofs::Visit::Unopened(proofs::Stop::PendingPublication),
                        )
                    })
                    .collect(),
                finalization: None,
            };
            let truth = fixture.oracle(&incomplete.paging, &stopped, false);
            assert_eq!(
                truth.decision,
                Decision::Insufficient(proofs::Reason::Coverage(proofs::Stop::PendingPublication))
            );
            let run = fixture.run(&paused, &incomplete, &truth);
            assert_eq!(run.terminal, Terminal::ReadStop("pending_publication"));
            assert!(run.sizes.is_empty());
            emit_fixture(seed, "unsettled", &run);

            incomplete.coverage = RequiredCoverage::Covered;
            incomplete.work = 1;
            let truth = fixture.oracle(&incomplete.paging, &stopped, false);
            let work = fixture.run(&paused, &incomplete, &truth);
            assert_eq!(work.terminal, Terminal::ReadStop("work_budget"));
            assert!(work.sizes.is_empty());
        }

        if depth == 2 && matches!(value, Value::Boolean(_)) {
            let first = &fixture.workload.request.arms[0].occurrences[0];
            let target = fixture
                .workload
                .writes
                .iter()
                .find_map(|edge| match edge.fact.object {
                    Value::Entity(id) if edge.fact.predicate == first.predicate => Some(id),
                    _ => None,
                })
                .expect("a joined arm has a stored role target");
            let mut premise = ReadOptions::new(2, sources * 2);
            premise.premise = Some(PremiseFixture::Object(target));
            premise.ranked = RankedInput::Stopped;
            let truth = fixture.oracle_for(&premise.paging, &exact, false, None, Some(target));
            assert_eq!(
                truth.premises.get(&0),
                Some(&proofs::PremiseVerdict::Supported)
            );
            let supported = fixture.run(&paused, &premise, &truth);
            assert_eq!(supported.terminal, exact_value(&value, &truth));
            premise.record = Some(fixture.cutoff);
            let historical = fixture.run(&paused, &premise, &truth);
            assert_eq!(historical.terminal, Terminal::PremiseUncertain);
            emit_fixture(seed, "historical-premise", &historical);
        }
    }
}
