//! MEMORY_FEEDBACK on a created space: the caller's verdicts on memories a
//! recall returned, counted once per request in the space's exact generation.
//!
//! [`NativeFeedback::prepare`] authorizes a request for the effective caller,
//! refuses a malformed one as an invalid request and binds it to the caller's
//! space under a digest of its content. The space owner's write lane turns it
//! into a [`SpaceUsageBatch`] for its generation, answers with
//! [`check_feedback`] before the WAL record is appended and with
//! [`commit_feedback`] once it is. A repeat of a request id with the same
//! content answers what the first application recorded and counts nothing;
//! with other content it is a conflict.
//!
//! `wrong_claims` names the current claims the recorded `Wrong` memories are
//! evidence for, read from the generation when the answer is given, at most
//! [`MAX_WRONG_CLAIM_READS_PER_MEMORY`] index rows per memory and
//! [`MEMORY_FEEDBACK_MAX_WRONG_CLAIMS`] claims in all. A `Wrong` verdict
//! changes no claim; the caller supersedes or retracts the claims it names.

use brain_core::{MemoryId, RequestId, SpaceId};
use brain_metadata::space_usage::{
    check_space_usage, commit_space_usage, SpaceUsageAnswer, SpaceUsageBatch, SpaceUsageCorruption,
    SpaceUsageError, SpaceUsageOutcome, UsageFeedback, UsageTarget, UsageVerdict,
};
use brain_metadata::tables::scope::RowScope;
use brain_metadata::tables::statement::{OpenStatementRows, STATEMENTS_BY_EVIDENCE_TABLE};
use brain_protocol::envelope::request::{
    FeedbackVerdictWire, MemoryFeedbackItem, MemoryFeedbackRequest, RequestBody, WireUuid,
    MEMORY_FEEDBACK_MAX_WRONG_CLAIMS,
};
use brain_protocol::envelope::response::MemoryFeedbackResponse;
use brain_storage::wal::Lsn;
use redb::{ReadableTable, WriteTransaction};

use crate::dispatch::{authorize_native_request, RequestCaller};
use crate::error::OpError;

/// The most evidence index rows read for one `Wrong` memory.
pub const MAX_WRONG_CLAIM_READS_PER_MEMORY: usize = 32;

const DIGEST_CONTEXT: &str = "brain native memory feedback digest v1";

/// An authorized, well-formed MEMORY_FEEDBACK bound to the caller's space.
/// Its items name distinct, non-null memories of a user namespace, in
/// ascending memory order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeFeedback {
    space: SpaceId,
    request_id: RequestId,
    digest: [u8; 32],
    items: Vec<UsageFeedback>,
}

impl NativeFeedback {
    /// Authorize `request` for the effective caller and validate it. Refuses
    /// a null memory, a memory of the system namespace, and a `statement_id`
    /// or `recall_request_id` that is set to the nil id.
    pub fn prepare(
        caller: &RequestCaller,
        request: MemoryFeedbackRequest,
    ) -> Result<Self, OpError> {
        let body = RequestBody::MemoryFeedback(request);
        authorize_native_request(caller, &body)?;
        let RequestBody::MemoryFeedback(request) = body else {
            unreachable!("wrapped a MemoryFeedback body above")
        };
        if request.recall_request_id() == Some([0; 16]) {
            return Err(invalid("recall_request_id must be nonzero when set"));
        }
        let mut items: Vec<&MemoryFeedbackItem> = request.items().iter().collect();
        items.sort_unstable_by_key(|item| item.memory_id);
        let mut usage = Vec::with_capacity(items.len());
        for item in &items {
            let memory = MemoryId::from_raw(item.memory_id);
            if memory.is_null() {
                return Err(invalid("items names the null memory"));
            }
            if memory.namespace().is_system() {
                return Err(invalid(&format!(
                    "memory {:#x} belongs to the system namespace",
                    item.memory_id
                )));
            }
            if item.statement_id == Some([0; 16]) {
                return Err(invalid(&format!(
                    "statement_id for memory {:#x} must be nonzero when set",
                    item.memory_id
                )));
            }
            usage.push(UsageFeedback {
                memory,
                verdict: verdict_of(item.verdict),
            });
        }
        let space = caller.space_id;
        let request_id = caller.operation_key()?;
        Ok(Self {
            space,
            request_id: RequestId::from(request_id),
            digest: digest(space, request_id, &request, &items),
            items: usage,
        })
    }

    /// The space this feedback was authorized for.
    #[must_use]
    pub fn space(&self) -> SpaceId {
        self.space
    }

    /// The idempotency key the WAL record and the receipt carry.
    #[must_use]
    pub fn request_id(&self) -> RequestId {
        self.request_id
    }

    /// Binds the request id to the space, the recall and every item: the
    /// same content in any item order has the same digest.
    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }

    /// The verdicts, in ascending memory order.
    #[must_use]
    pub fn items(&self) -> &[UsageFeedback] {
        &self.items
    }

    /// The usage batch this feedback counts in `target`'s generation.
    /// Refuses a memory of a namespace other than `target`'s as an invalid
    /// request; a target in another space than the one authorized is an
    /// engine fault.
    pub fn usage_batch(&self, target: UsageTarget) -> Result<SpaceUsageBatch, OpError> {
        if target.identity.space() != self.space {
            return Err(OpError::PermanentFault(
                "MEMORY_FEEDBACK target is not the authorized space".into(),
            ));
        }
        SpaceUsageBatch::feedback(target, self.request_id, self.digest, &self.items)
            .map_err(|error| invalid(&error.to_string()))
    }
}

/// What committing `batch` in `txn` would answer, writing nothing. A request
/// id on record with other content is a conflict.
pub fn check_feedback(
    txn: &WriteTransaction,
    batch: &SpaceUsageBatch,
) -> Result<MemoryFeedbackResponse, OpError> {
    let answer = check_space_usage(txn, batch).map_err(check_error)?;
    let claims = wrong_claims(txn, batch, answer.unknown())?;
    response(&answer, claims)
}

/// How committing a feedback batch ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FeedbackCommit {
    /// The batch was counted at this commit.
    Applied(MemoryFeedbackResponse),
    /// The request was already on record with the same content; nothing was
    /// counted and the recorded answer is returned.
    ExactRepeat(MemoryFeedbackResponse),
}

impl FeedbackCommit {
    /// The answer, whether the batch was counted now or earlier.
    #[must_use]
    pub fn response(&self) -> &MemoryFeedbackResponse {
        match self {
            Self::Applied(response) | Self::ExactRepeat(response) => response,
        }
    }
}

/// Counts `batch` at `lsn`, writes its receipt and commits `txn`. The record
/// was checked before it was appended, so a conflicting repeat here is an
/// engine fault.
pub fn commit_feedback(
    txn: WriteTransaction,
    batch: &SpaceUsageBatch,
    lsn: Lsn,
) -> Result<FeedbackCommit, OpError> {
    let staged = check_space_usage(&txn, batch).map_err(commit_error)?;
    let claims = wrong_claims(&txn, batch, staged.unknown())?;
    Ok(
        match commit_space_usage(txn, batch, lsn).map_err(commit_error)? {
            SpaceUsageOutcome::Applied(answer) => {
                FeedbackCommit::Applied(response(&answer, claims)?)
            }
            SpaceUsageOutcome::ExactRepeat(answer) => {
                FeedbackCommit::ExactRepeat(response(&answer, claims)?)
            }
        },
    )
}

/// The wire answer for a usage answer and the claims its `Wrong` memories
/// evidence.
fn response(
    answer: &SpaceUsageAnswer,
    wrong_claims: Vec<WireUuid>,
) -> Result<MemoryFeedbackResponse, OpError> {
    MemoryFeedbackResponse::new(
        answer.recorded(),
        answer.unknown().iter().map(|memory| memory.raw()).collect(),
        wrong_claims,
        answer.recorded_at_unix_nanos(),
    )
    .map_err(|error| OpError::PermanentFault(format!("MEMORY_FEEDBACK answer: {error}")))
}

/// The usage verdict a wire verdict records.
fn verdict_of(verdict: FeedbackVerdictWire) -> UsageVerdict {
    match verdict {
        FeedbackVerdictWire::Used => UsageVerdict::Used,
        FeedbackVerdictWire::NotUsed => UsageVerdict::NotUsed,
        FeedbackVerdictWire::Wrong => UsageVerdict::Wrong,
    }
}

fn invalid(reason: &str) -> OpError {
    OpError::InvalidRequest(format!("MEMORY_FEEDBACK: {reason}"))
}

fn digest(
    space: SpaceId,
    request_id: [u8; 16],
    request: &MemoryFeedbackRequest,
    items: &[&MemoryFeedbackItem],
) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new_derive_key(DIGEST_CONTEXT);
    hasher.update(space.0.as_bytes());
    hasher.update(&request_id);
    hash_optional(&mut hasher, request.recall_request_id());
    for item in items {
        hasher.update(&item.memory_id.to_be_bytes());
        hasher.update(&[item.verdict as u8]);
        hash_optional(&mut hasher, item.statement_id);
    }
    *hasher.finalize().as_bytes()
}

fn hash_optional(hasher: &mut blake3::Hasher, id: Option<WireUuid>) {
    match id {
        Some(id) => {
            hasher.update(&[1]);
            hasher.update(&id);
        }
        None => {
            hasher.update(&[0]);
        }
    }
}

/// The current claims of `batch`'s scope that its recorded `Wrong` memories
/// cite as evidence, in ascending memory then claim order, each once.
fn wrong_claims(
    txn: &WriteTransaction,
    batch: &SpaceUsageBatch,
    unknown: &[MemoryId],
) -> Result<Vec<WireUuid>, OpError> {
    let target = batch.target();
    let scope = RowScope::from_bytes(target.namespace.raw(), target.identity.space().into());
    let mut claims: Vec<WireUuid> = Vec::new();
    let wrong = batch
        .entries()
        .iter()
        .filter(|entry| entry.wrong() > 0 && unknown.binary_search(&entry.memory()).is_err());
    let mut evidence = None;
    let mut statements = None;
    for entry in wrong {
        if claims.len() == MEMORY_FEEDBACK_MAX_WRONG_CLAIMS {
            break;
        }
        let evidence = match &mut evidence {
            Some(table) => table,
            None => evidence.insert(
                txn.open_table(STATEMENTS_BY_EVIDENCE_TABLE)
                    .map_err(storage)?,
            ),
        };
        let statements = match &mut statements {
            Some(table) => table,
            None => statements.insert(txn.open_statement_rows().map_err(storage)?),
        };
        let memory = entry.memory().to_be_bytes();
        let low = (scope.namespace_id, scope.space_id_bytes, memory, [0u8; 16]);
        let high = (
            scope.namespace_id,
            scope.space_id_bytes,
            memory,
            [0xFFu8; 16],
        );
        let rows = evidence.range(low..=high).map_err(storage)?;
        for row in rows.take(MAX_WRONG_CLAIM_READS_PER_MEMORY) {
            let (key, _) = row.map_err(storage)?;
            let (_, _, _, statement) = key.value();
            let Some(stored) = statements.get(&statement).map_err(storage)? else {
                continue;
            };
            let stored = stored.value();
            let in_scope = stored.namespace_id == scope.namespace_id
                && stored.space_id_bytes == scope.space_id_bytes;
            if in_scope && stored.is_current() && !claims.contains(&statement) {
                claims.push(statement);
                if claims.len() == MEMORY_FEEDBACK_MAX_WRONG_CLAIMS {
                    break;
                }
            }
        }
    }
    Ok(claims)
}

fn storage(error: impl std::fmt::Display) -> OpError {
    OpError::Internal(format!("MEMORY_FEEDBACK claim read: {error}"))
}

fn check_error(error: SpaceUsageError) -> OpError {
    match error {
        SpaceUsageError::Invalid(invalid_batch) => invalid(&invalid_batch.to_string()),
        SpaceUsageError::Corruption(SpaceUsageCorruption::ConflictingRepeat) => {
            OpError::Conflict("MEMORY_FEEDBACK request_id replay with different params".into())
        }
        other => commit_error(other),
    }
}

fn commit_error(error: SpaceUsageError) -> OpError {
    match error {
        SpaceUsageError::Invalid(_)
        | SpaceUsageError::MissingLsn
        | SpaceUsageError::Corruption(_) => {
            OpError::PermanentFault(format!("MEMORY_FEEDBACK commit: {error}"))
        }
        SpaceUsageError::Table(_) | SpaceUsageError::Storage(_) | SpaceUsageError::Commit(_) => {
            OpError::Internal(format!("MEMORY_FEEDBACK commit: {error}"))
        }
    }
}

#[cfg(test)]
mod tests {
    use brain_core::{
        EvidenceEntry, EvidenceRef, ExtractorId, NamespaceId, PredicateId, SessionId, SourceGroup,
        Statement, StatementId, StatementKind, StatementObject, StatementValue, SubjectRef,
        TombstoneReason,
    };
    use brain_metadata::api_keys::bits as perm_bits;
    use brain_metadata::space_usage::usage_of;
    use brain_metadata::MetadataDb;
    use brain_storage::{NamespaceUuid, SpaceIdentity};

    use super::*;

    const T0: u64 = 1_700_000_000_000_000_000;
    const NS: u32 = 7;

    fn space() -> SpaceId {
        SpaceId(uuid::Uuid::from_bytes([0x5A; 16]))
    }

    fn caller(permissions: u32) -> RequestCaller {
        RequestCaller::from_scope(space(), [0; 16], [7; 16], "acme".into(), permissions)
            .with_operation_key([1; 16])
    }

    fn memory(slot: u64) -> MemoryId {
        MemoryId::pack(NS, slot, 1)
    }

    fn item(memory: MemoryId, verdict: FeedbackVerdictWire) -> MemoryFeedbackItem {
        MemoryFeedbackItem {
            memory_id: memory.raw(),
            verdict,
            statement_id: None,
        }
    }

    fn request(items: Vec<MemoryFeedbackItem>) -> MemoryFeedbackRequest {
        MemoryFeedbackRequest::new(None, items, None).unwrap()
    }

    fn prepare(items: Vec<MemoryFeedbackItem>) -> Result<NativeFeedback, OpError> {
        NativeFeedback::prepare(&caller(perm_bits::ENCODE), request(items))
    }

    fn refused_as_invalid(result: Result<NativeFeedback, OpError>, needle: &str) {
        match result {
            Err(OpError::InvalidRequest(reason)) => {
                assert!(reason.contains(needle), "{reason:?} lacks {needle:?}");
            }
            other => panic!("expected an invalid request naming {needle:?}, got {other:?}"),
        }
    }

    struct Generation {
        _dir: tempfile::TempDir,
        db: MetadataDb,
        identity: SpaceIdentity,
        scope: RowScope,
    }

    impl Generation {
        fn open() -> Self {
            let dir = tempfile::tempdir().unwrap();
            let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
            let identity =
                SpaceIdentity::new(NamespaceUuid::allocate(), space(), uuid::Uuid::now_v7())
                    .unwrap();
            let wtxn = db.write_txn().unwrap();
            brain_metadata::space_usage::materialize_space_usage_tables(&wtxn).unwrap();
            wtxn.commit().unwrap();
            Self {
                _dir: dir,
                db,
                identity,
                scope: RowScope::new(NamespaceId::from(NS), space()),
            }
        }

        fn target(&self, at_unix_nanos: u64) -> UsageTarget {
            UsageTarget {
                identity: self.identity,
                namespace: NamespaceId::from(NS),
                at_unix_nanos,
            }
        }

        fn seed(&self, memories: &[MemoryId]) {
            let wtxn = self.db.write_txn().unwrap();
            for memory in memories {
                brain_metadata::test_support::write_memory(&wtxn, self.scope, *memory).unwrap();
            }
            wtxn.commit().unwrap();
        }

        fn claim(&self, evidence: MemoryId) -> StatementId {
            let id = StatementId::new();
            let entry = EvidenceEntry::from_parts(
                evidence,
                SourceGroup::from_group_id(1),
                0.9,
                T0,
                ExtractorId::from(0),
            );
            let statement = Statement::new_root(
                id,
                StatementKind::Fact,
                SubjectRef::Memory(evidence),
                PredicateId::from(3),
                StatementObject::Value(StatementValue::Text("wrong".into())),
                brain_core::Polarity::Affirmed,
                brain_core::TrustTier::Observed,
                brain_core::WriterChannel::first_party(1),
                0.9,
                EvidenceRef::inline_from_slice(&[entry]),
                ExtractorId::from(0),
                T0,
                1,
            );
            let wtxn = self.db.statement_write_txn().unwrap();
            brain_metadata::statement::write_statement_rows(
                &wtxn,
                self.scope,
                SessionId::DEFAULT,
                &statement,
            )
            .unwrap();
            wtxn.commit().unwrap();
            id
        }

        fn tombstone(&self, id: StatementId) {
            let wtxn = self.db.statement_write_txn().unwrap();
            brain_metadata::statement::statement_tombstone(
                &wtxn,
                id,
                TombstoneReason::Retract,
                T0 + 1,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        fn check(&self, batch: &SpaceUsageBatch) -> Result<MemoryFeedbackResponse, OpError> {
            let wtxn = self.db.write_txn().unwrap();
            let answer = check_feedback(&wtxn, batch);
            wtxn.abort().unwrap();
            answer
        }

        fn commit(&self, batch: &SpaceUsageBatch, lsn: u64) -> Result<FeedbackCommit, OpError> {
            commit_feedback(self.db.write_txn().unwrap(), batch, Lsn(lsn))
        }

        fn used(&self, memory: MemoryId) -> u32 {
            usage_of(&self.db.read_txn().unwrap(), self.scope, memory)
                .unwrap()
                .map_or(0, |row| row.used)
        }
    }

    #[test]
    fn native_feedback_refuses_malformed_items_as_invalid() {
        refused_as_invalid(
            prepare(vec![item(MemoryId::from_raw(0), FeedbackVerdictWire::Used)]),
            "null memory",
        );
        refused_as_invalid(
            prepare(vec![item(
                MemoryId::pack(0, 4, 1),
                FeedbackVerdictWire::Used,
            )]),
            "system namespace",
        );
        let mut nil_claim = item(memory(1), FeedbackVerdictWire::Wrong);
        nil_claim.statement_id = Some([0; 16]);
        refused_as_invalid(prepare(vec![nil_claim]), "statement_id");
        let nil_recall = MemoryFeedbackRequest::new(
            Some([0; 16]),
            vec![item(memory(1), FeedbackVerdictWire::Used)],
            None,
        )
        .unwrap();
        refused_as_invalid(
            NativeFeedback::prepare(&caller(perm_bits::ENCODE), nil_recall),
            "recall_request_id",
        );
    }

    #[test]
    fn native_feedback_requires_the_encode_bit() {
        let result = NativeFeedback::prepare(
            &caller(perm_bits::RECALL),
            request(vec![item(memory(1), FeedbackVerdictWire::Used)]),
        );
        assert!(
            matches!(result, Err(OpError::Unauthorized(_))),
            "{result:?}"
        );
    }

    #[test]
    fn native_feedback_holds_at_most_the_protocol_item_bound() {
        let items: Vec<_> = (1..=65)
            .map(|slot| item(memory(slot), FeedbackVerdictWire::Used))
            .collect();
        assert!(MemoryFeedbackRequest::new(None, items.clone(), None).is_err());
        let feedback = prepare(items[..64].to_vec()).unwrap();
        assert_eq!(feedback.items().len(), 64);
    }

    #[test]
    fn native_feedback_digest_binds_content_not_item_order() {
        let a = item(memory(1), FeedbackVerdictWire::Used);
        let b = item(memory(2), FeedbackVerdictWire::Wrong);
        let forward = prepare(vec![a.clone(), b.clone()]).unwrap();
        let reversed = prepare(vec![b.clone(), a.clone()]).unwrap();
        assert_eq!(forward.digest(), reversed.digest());
        assert_eq!(forward.items(), reversed.items());
        assert_eq!(forward.items()[0].memory, memory(1));

        let mut named = b.clone();
        named.statement_id = Some([9; 16]);
        let other_claim = prepare(vec![a.clone(), named]).unwrap();
        assert_ne!(forward.digest(), other_claim.digest());

        let other_verdict =
            prepare(vec![a, item(memory(2), FeedbackVerdictWire::NotUsed)]).unwrap();
        assert_ne!(forward.digest(), other_verdict.digest());
        assert_ne!(forward.digest(), [0; 32]);
    }

    #[test]
    fn native_feedback_maps_each_verdict() {
        assert_eq!(verdict_of(FeedbackVerdictWire::Used), UsageVerdict::Used);
        assert_eq!(
            verdict_of(FeedbackVerdictWire::NotUsed),
            UsageVerdict::NotUsed
        );
        assert_eq!(verdict_of(FeedbackVerdictWire::Wrong), UsageVerdict::Wrong);

        let generation = Generation::open();
        let feedback = prepare(vec![
            item(memory(1), FeedbackVerdictWire::Used),
            item(memory(2), FeedbackVerdictWire::NotUsed),
            item(memory(3), FeedbackVerdictWire::Wrong),
        ])
        .unwrap();
        let batch = feedback.usage_batch(generation.target(T0)).unwrap();
        let counts: Vec<_> = batch
            .entries()
            .iter()
            .map(|entry| {
                (
                    entry.memory(),
                    entry.used(),
                    entry.not_used(),
                    entry.wrong(),
                )
            })
            .collect();
        assert_eq!(
            counts,
            vec![
                (memory(1), 1, 0, 0),
                (memory(2), 0, 1, 0),
                (memory(3), 0, 0, 1)
            ]
        );
        assert_eq!(batch.request_id(), feedback.request_id());
        assert_eq!(batch.digest(), feedback.digest());
    }

    #[test]
    fn native_feedback_batch_refuses_foreign_memories_and_other_spaces() {
        let generation = Generation::open();
        let foreign = prepare(vec![item(
            MemoryId::pack(NS + 1, 1, 1),
            FeedbackVerdictWire::Used,
        )])
        .unwrap();
        assert!(matches!(
            foreign.usage_batch(generation.target(T0)),
            Err(OpError::InvalidRequest(_))
        ));

        let feedback = prepare(vec![item(memory(1), FeedbackVerdictWire::Used)]).unwrap();
        let mut target = generation.target(T0);
        target.identity = SpaceIdentity::new(
            NamespaceUuid::allocate(),
            SpaceId(uuid::Uuid::from_bytes([0x5B; 16])),
            uuid::Uuid::now_v7(),
        )
        .unwrap();
        assert!(matches!(
            feedback.usage_batch(target),
            Err(OpError::PermanentFault(_))
        ));
    }

    #[test]
    fn native_feedback_answers_unknown_ids_and_records_the_rest() {
        let generation = Generation::open();
        generation.seed(&[memory(1), memory(3)]);
        let feedback = prepare(vec![
            item(memory(3), FeedbackVerdictWire::Used),
            item(memory(2), FeedbackVerdictWire::Used),
            item(memory(1), FeedbackVerdictWire::NotUsed),
            item(memory(4), FeedbackVerdictWire::Wrong),
        ])
        .unwrap();
        let batch = feedback.usage_batch(generation.target(T0)).unwrap();
        let checked = generation.check(&batch).unwrap();
        assert_eq!(checked.recorded(), 2);
        assert_eq!(checked.unknown(), &[memory(2).raw(), memory(4).raw()]);
        assert!(checked.wrong_claims().is_empty());
        assert_eq!(checked.recorded_at_unix_nanos(), T0);
        assert_eq!(generation.used(memory(3)), 0, "check writes nothing");
    }

    #[test]
    fn native_feedback_exact_repeat_returns_the_stored_answer() {
        let generation = Generation::open();
        generation.seed(&[memory(1)]);
        let items = vec![
            item(memory(1), FeedbackVerdictWire::Used),
            item(memory(2), FeedbackVerdictWire::Used),
        ];
        let first = prepare(items.clone()).unwrap();
        let applied = generation
            .commit(&first.usage_batch(generation.target(T0)).unwrap(), 5)
            .unwrap();
        let FeedbackCommit::Applied(stored) = applied else {
            panic!("first commit must apply, got {applied:?}");
        };
        assert_eq!(stored.recorded(), 1);
        assert_eq!(stored.unknown(), &[memory(2).raw()]);

        let mut reordered = items;
        reordered.reverse();
        let repeat = prepare(reordered).unwrap();
        let later = repeat.usage_batch(generation.target(T0)).unwrap();
        assert_eq!(generation.check(&later).unwrap(), stored);
        let repeated = generation.commit(&later, 6).unwrap();
        assert_eq!(repeated, FeedbackCommit::ExactRepeat(stored.clone()));
        assert_eq!(repeated.response(), &stored);
        assert_eq!(generation.used(memory(1)), 1, "a repeat counts once");
    }

    #[test]
    fn native_feedback_conflicting_repeat_is_refused() {
        let generation = Generation::open();
        generation.seed(&[memory(1)]);
        let first = prepare(vec![item(memory(1), FeedbackVerdictWire::Used)]).unwrap();
        generation
            .commit(&first.usage_batch(generation.target(T0)).unwrap(), 5)
            .unwrap();
        let other = prepare(vec![item(memory(1), FeedbackVerdictWire::Wrong)]).unwrap();
        let batch = other.usage_batch(generation.target(T0)).unwrap();
        assert!(matches!(
            generation.check(&batch),
            Err(OpError::Conflict(_))
        ));
        assert!(matches!(
            generation.commit(&batch, 6),
            Err(OpError::PermanentFault(_))
        ));
        assert_eq!(generation.used(memory(1)), 1);
    }

    #[test]
    fn native_feedback_names_current_claims_of_wrong_memories() {
        let generation = Generation::open();
        generation.seed(&[memory(1), memory(2)]);
        let current = generation.claim(memory(1));
        let retracted = generation.claim(memory(1));
        generation.tombstone(retracted);
        let not_wrong = generation.claim(memory(2));
        let feedback = prepare(vec![
            item(memory(1), FeedbackVerdictWire::Wrong),
            item(memory(2), FeedbackVerdictWire::NotUsed),
        ])
        .unwrap();
        let batch = feedback.usage_batch(generation.target(T0)).unwrap();
        assert_eq!(
            generation.check(&batch).unwrap().wrong_claims(),
            &[current.to_bytes()]
        );
        let committed = generation.commit(&batch, 9).unwrap();
        assert_eq!(committed.response().wrong_claims(), &[current.to_bytes()]);
        assert!(!committed
            .response()
            .wrong_claims()
            .contains(&not_wrong.to_bytes()));
    }
}
