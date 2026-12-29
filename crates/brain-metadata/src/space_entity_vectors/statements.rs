use super::*;
use crate::space_statement_vectors::{
    acknowledge_visibility, finish_obligation, pending_visibility, record_stored,
    statement_embed_dequeue, statement_embed_token, statement_source,
    statement_vector_pointer_drop, statement_vector_revision, statement_vector_revision_bump,
    StatementVectorPointer, STATEMENT_POINTER_ROW_LEN, STATEMENT_VECTOR_PLACEMENTS,
    STATEMENT_VECTOR_POINTERS,
};
use crate::statement::StatementEligibility;
use crate::tables::statement::OpenStatementRows;
use brain_core::{bounds::MAX_STATEMENT_VECTORS_PER_RECORD, LeadingZeroLanes, StatementId};
use zeroize::Zeroizing;

pub const STATEMENT_BODY_TAG: u8 = 0x53;
pub const STATEMENT_VECTOR_FRAME_CLASS: &str = "statement_embedding";
const DIGEST_DOMAIN: &[u8] = b"brain:space-statement-vectors";
const ENTRY_PURPOSE: &str = "brain:space-statement-vector";
const SEALED_VECTOR_BYTES: usize = VECTOR_BYTES + 16;

#[derive(Clone)]
enum StatementVectorContent {
    Vector {
        sealed_under: Option<SubjectId>,
        model: [u8; 16],
        vector: Option<Box<[f32; VECTOR_DIM]>>,
    },
    Withdrawn,
}

#[derive(Clone)]
pub struct StatementVectorEntry {
    id: StatementId,
    token: u64,
    content: StatementVectorContent,
}

impl std::fmt::Debug for StatementVectorEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StatementVectorEntry")
            .field("id", &self.id)
            .field("token", &self.token)
            .field("model", &self.model())
            .field("sealed_under", &self.sealed_under())
            .finish_non_exhaustive()
    }
}

impl Drop for StatementVectorEntry {
    fn drop(&mut self) {
        if let StatementVectorContent::Vector {
            vector: Some(vector),
            ..
        } = &mut self.content
        {
            vector.zeroize();
        }
    }
}

fn validate_vector_parts(
    sealed_under: Option<SubjectId>,
    model: [u8; 16],
) -> Result<(), SpaceEntityVectorsInvalid> {
    if model == [0; 16] {
        return Err(SpaceEntityVectorsInvalid::NilModel);
    }
    if sealed_under.is_some_and(|subject| subject.to_bytes() == [0; 16]) {
        return Err(SpaceEntityVectorsInvalid::NilSubject);
    }
    Ok(())
}

impl StatementVectorEntry {
    pub fn new_vector(
        id: StatementId,
        token: u64,
        sealed_under: Option<SubjectId>,
        model: [u8; 16],
        vector: Box<[f32; VECTOR_DIM]>,
    ) -> Result<Self, SpaceEntityVectorsInvalid> {
        let entry = Self {
            id,
            token,
            content: StatementVectorContent::Vector {
                sealed_under,
                model,
                vector: Some(vector),
            },
        };
        validate_vector_parts(sealed_under, model)?;
        if entry
            .vector()
            .is_some_and(|vector| vector.iter().any(|v| !v.is_finite()))
        {
            return Err(SpaceEntityVectorsInvalid::NonFiniteVector);
        }
        Ok(entry)
    }

    pub fn withdrawn(id: StatementId, token: u64) -> Self {
        Self {
            id,
            token,
            content: StatementVectorContent::Withdrawn,
        }
    }

    pub fn id(&self) -> StatementId {
        self.id
    }

    pub fn token(&self) -> u64 {
        self.token
    }

    pub fn model(&self) -> Option<[u8; 16]> {
        match self.content {
            StatementVectorContent::Vector { model, .. } => Some(model),
            StatementVectorContent::Withdrawn => None,
        }
    }

    pub fn vector(&self) -> Option<&[f32; VECTOR_DIM]> {
        match &self.content {
            StatementVectorContent::Vector { vector, .. } => vector.as_deref(),
            StatementVectorContent::Withdrawn => None,
        }
    }

    pub fn sealed_under(&self) -> Option<SubjectId> {
        match self.content {
            StatementVectorContent::Vector { sealed_under, .. } => sealed_under,
            StatementVectorContent::Withdrawn => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SpaceStatementVectors {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    batch: [u8; 16],
    derived_at_unix_nanos: u64,
    entries: Vec<StatementVectorEntry>,
}

impl SpaceStatementVectors {
    pub fn new(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        batch: [u8; 16],
        derived_at_unix_nanos: u64,
        entries: Vec<StatementVectorEntry>,
    ) -> Result<Self, SpaceEntityVectorsError> {
        if namespace.is_system() {
            return Err(SpaceEntityVectorsInvalid::SystemNamespace.into());
        }
        if batch == [0; 16] {
            return Err(SpaceEntityVectorsInvalid::NilBatch.into());
        }
        if derived_at_unix_nanos == 0 {
            return Err(SpaceEntityVectorsInvalid::ZeroTime.into());
        }
        if entries.is_empty() {
            return Err(SpaceEntityVectorsInvalid::EmptyBatch.into());
        }
        validate_count(entries.len())?;
        let mut seen = HashSet::with_capacity(entries.len());
        for entry in &entries {
            if !seen.insert(entry.id()) {
                return Err(SpaceEntityVectorsInvalid::DuplicateStatement(entry.id()).into());
            }
        }
        Ok(Self {
            identity,
            namespace,
            batch,
            derived_at_unix_nanos,
            entries,
        })
    }

    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    pub fn namespace(&self) -> NamespaceId {
        self.namespace
    }

    pub fn batch(&self) -> [u8; 16] {
        self.batch
    }

    pub fn derived_at_unix_nanos(&self) -> u64 {
        self.derived_at_unix_nanos
    }

    pub fn entries(&self) -> &[StatementVectorEntry] {
        &self.entries
    }

    pub fn seal(
        &self,
        keys: &dyn SubjectDataKeys,
    ) -> Result<SealedSpaceStatementVectors, SpaceEntityVectorsError> {
        let per_entry = 16 + 8 + 1 + 17 + 16 + 4 + 12 + 4 + SEALED_VECTOR_BYTES;
        let mut body = Vec::with_capacity(2 + self.entries.len() * per_entry);
        body.extend_from_slice(&[STATEMENT_BODY_TAG, self.entries.len() as u8]);
        for entry in &self.entries {
            body.extend_from_slice(&entry.id().to_bytes());
            body.extend_from_slice(&entry.token().to_be_bytes());
            match &entry.content {
                StatementVectorContent::Withdrawn => body.push(ENTRY_UNNAMED),
                StatementVectorContent::Vector {
                    sealed_under,
                    model,
                    vector,
                } => {
                    let vector = vector
                        .as_deref()
                        .ok_or(SpaceEntityVectorsError::Unreadable)?;
                    body.push(ENTRY_VECTOR);
                    put_sealed_under(&mut body, *sealed_under);
                    body.extend_from_slice(model);
                    let aad = self.entry_aad(entry.id(), entry.token(), *sealed_under, *model);
                    let plain = Zeroizing::new(vector_bytes(vector));
                    let sealed = match sealed_under {
                        Some(subject) => keys.seal_subject_payload(*subject, &aad, &plain),
                        None => keys.seal_space_payload(&aad, &plain),
                    }
                    .map_err(SpaceEntityVectorsError::Seal)?;
                    if sealed.ciphertext.len() != SEALED_VECTOR_BYTES {
                        return Err(SpaceEntityVectorsInvalid::BodyEncoding.into());
                    }
                    body.extend_from_slice(&sealed.kek_id.to_be_bytes());
                    body.extend_from_slice(&sealed.nonce);
                    body.extend_from_slice(&(sealed.ciphertext.len() as u32).to_be_bytes());
                    body.extend_from_slice(&sealed.ciphertext);
                }
            }
        }
        Ok(SealedSpaceStatementVectors {
            record: self.clone(),
            body,
        })
    }

    fn entry_aad(
        &self,
        id: StatementId,
        token: u64,
        sealed_under: Option<SubjectId>,
        model: [u8; 16],
    ) -> RowAad {
        let mut row = format!(
            "space-statement-vector/{}/{}/{}/{token}/",
            self.identity.space().0,
            self.identity.generation(),
            self.namespace.raw(),
        );
        push_hex(&mut row, &self.batch);
        row.push('/');
        push_hex(&mut row, &id.to_bytes());
        row.push('/');
        match sealed_under {
            Some(subject) => push_hex(&mut row, &subject.to_bytes()),
            None => row.push_str(SPACE_KEYED),
        }
        row.push('/');
        push_hex(&mut row, &model);
        RowAad::new(self.identity.namespace().to_string(), row, ENTRY_PURPOSE)
    }
}

fn validate_count(len: usize) -> Result<(), SpaceEntityVectorsInvalid> {
    if len > MAX_STATEMENT_VECTORS_PER_RECORD {
        return Err(SpaceEntityVectorsInvalid::TooManyEntries { len });
    }
    Ok(())
}

#[derive(Debug)]
pub struct SealedSpaceStatementVectors {
    record: SpaceStatementVectors,
    body: Vec<u8>,
}

impl SealedSpaceStatementVectors {
    pub fn open(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        batch: [u8; 16],
        derived_at_unix_nanos: u64,
        body: &[u8],
        keys: &dyn SubjectDataKeys,
    ) -> Result<Self, SpaceEntityVectorsError> {
        let bad = || SpaceEntityVectorsError::from(SpaceEntityVectorsInvalid::BodyEncoding);
        let mut reader = Reader::new(body);
        if reader.u8().ok_or_else(bad)? != STATEMENT_BODY_TAG {
            return Err(bad());
        }
        let count = usize::from(reader.u8().ok_or_else(bad)?);
        validate_count(count)?;
        let context = SpaceStatementVectors {
            identity,
            namespace,
            batch,
            derived_at_unix_nanos,
            entries: Vec::new(),
        };
        let mut entries = Vec::with_capacity(count);
        for _ in 0..count {
            let id = StatementId::from_bytes(reader.array().ok_or_else(bad)?);
            let token = reader.u64().ok_or_else(bad)?;
            let entry = match reader.u8().ok_or_else(bad)? {
                ENTRY_UNNAMED => StatementVectorEntry::withdrawn(id, token),
                ENTRY_VECTOR => {
                    let sealed_under = match reader.u8().ok_or_else(bad)? {
                        SEALED_SUBJECT => {
                            Some(SubjectId::from_bytes(reader.array().ok_or_else(bad)?))
                        }
                        SEALED_SPACE => None,
                        _ => return Err(bad()),
                    };
                    let model = reader.array().ok_or_else(bad)?;
                    validate_vector_parts(sealed_under, model)?;
                    let kek_id = reader.u32().ok_or_else(bad)?;
                    let nonce = reader.array().ok_or_else(bad)?;
                    let len = reader.u32().ok_or_else(bad)? as usize;
                    if len != SEALED_VECTOR_BYTES {
                        return Err(bad());
                    }
                    let ciphertext = reader.take(len).ok_or_else(bad)?.to_vec();
                    let secret = SealedSecret {
                        kek_id,
                        nonce,
                        ciphertext,
                    };
                    let aad = context.entry_aad(id, token, sealed_under, model);
                    let opened = match sealed_under {
                        Some(subject) => keys.open_subject_payload(subject, &aad, &secret),
                        None => keys.open_space_payload(&aad, &secret),
                    };
                    match opened {
                        Ok(plain) => StatementVectorEntry::new_vector(
                            id,
                            token,
                            sealed_under,
                            model,
                            vector_from_bytes(&plain).ok_or_else(bad)?,
                        )?,
                        Err(MentionKeyError::NoSubjectKey | MentionKeyError::NoSpaceKey) => {
                            StatementVectorEntry {
                                id,
                                token,
                                content: StatementVectorContent::Vector {
                                    sealed_under,
                                    model,
                                    vector: None,
                                },
                            }
                        }
                        Err(_) => return Err(SpaceEntityVectorsError::Unreadable),
                    }
                }
                _ => return Err(bad()),
            };
            entries.push(entry);
        }
        if !reader.is_empty() {
            return Err(bad());
        }
        let record =
            SpaceStatementVectors::new(identity, namespace, batch, derived_at_unix_nanos, entries)?;
        Ok(Self {
            record,
            body: body.to_vec(),
        })
    }

    pub fn record(&self) -> &SpaceStatementVectors {
        &self.record
    }

    pub fn body(&self) -> &[u8] {
        &self.body
    }

    pub fn batch_id(
        identity: SpaceIdentity,
        derived_at: u64,
        entries: &[StatementVectorEntry],
    ) -> [u8; 16] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"space-statement-vectors-batch");
        hasher.update(&identity_bytes(identity));
        hasher.update(&derived_at.to_be_bytes());
        for entry in entries {
            hasher.update(&entry.id().to_bytes());
            hasher.update(&entry.token().to_be_bytes());
        }
        let mut id = [0; 16];
        id.copy_from_slice(&hasher.finalize().as_bytes()[..16]);
        id
    }

    fn digest(&self) -> [u8; 32] {
        let record = self.record();
        let mut hasher = blake3::Hasher::new();
        hasher.update(DIGEST_DOMAIN);
        hasher.update(&identity_bytes(record.identity()));
        hasher.update(&record.namespace().raw().to_be_bytes());
        hasher.update(&record.batch());
        hasher.update(&record.derived_at_unix_nanos().to_be_bytes());
        hasher.update(self.body());
        *hasher.finalize().as_bytes()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatementVectorSettlement {
    Stored,
    Withdrawn,
}

#[derive(Debug)]
pub struct SpaceStatementVectorsApplied {
    outcome: SpaceEntityVectorsOutcome,
    settlements: Vec<(StatementId, StatementVectorSettlement)>,
    before_revision: Option<u64>,
}

impl SpaceStatementVectorsApplied {
    pub fn publish_visible_in_txn(
        txn: &WriteTransaction,
        visible: impl IntoIterator<Item = (StatementId, u64)>,
    ) -> Result<(), SpaceEntityVectorsError> {
        for (id, token) in visible {
            acknowledge_visibility(txn, id, token)?;
        }
        Ok(())
    }

    pub fn outcome(&self) -> &SpaceEntityVectorsOutcome {
        &self.outcome
    }

    pub fn settlements(&self) -> &[(StatementId, StatementVectorSettlement)] {
        &self.settlements
    }

    pub fn before_revision(&self) -> Option<u64> {
        self.before_revision
    }
}

pub fn check_space_statement_vectors(
    txn: &WriteTransaction,
    record: &SealedSpaceStatementVectors,
    keys: &dyn EntityKeys,
) -> Result<SpaceStatementVectorsApplied, SpaceEntityVectorsError> {
    apply(txn, record, keys, None, CHECK_LSN)
}

pub fn commit_space_statement_vectors(
    txn: WriteTransaction,
    record: &SealedSpaceStatementVectors,
    keys: &dyn EntityKeys,
    frames: &SpacePaths,
    lsn: Lsn,
) -> Result<SpaceStatementVectorsApplied, SpaceEntityVectorsError> {
    let applied = apply(&txn, record, keys, Some(frames), lsn)?;
    advance_next_lsn(&txn, lsn)?;
    txn.commit()?;
    Ok(applied)
}

fn apply(
    txn: &WriteTransaction,
    sealed: &SealedSpaceStatementVectors,
    keys: &dyn EntityKeys,
    frames: Option<&SpacePaths>,
    lsn: Lsn,
) -> Result<SpaceStatementVectorsApplied, SpaceEntityVectorsError> {
    if lsn.raw() == 0 {
        return Err(SpaceEntityVectorsError::MissingLsn);
    }
    let record = sealed.record();
    let digest = sealed.digest();
    let previous = txn
        .open_table(RECEIPTS)?
        .get(record.batch())?
        .map(|row| {
            decode_receipt(
                row.value(),
                record.identity(),
                record.batch(),
                MAX_STATEMENT_VECTORS_PER_RECORD,
            )
        })
        .transpose()?;
    if let Some(receipt) = previous {
        if receipt.namespace != record.namespace() {
            return Err(SpaceEntityVectorsCorruption::WrongOwner.into());
        }
        if receipt.digest != digest {
            return Err(SpaceEntityVectorsCorruption::ConflictingRepeat.into());
        }
        return Ok(SpaceStatementVectorsApplied {
            outcome: SpaceEntityVectorsOutcome::ExactRepeat(receipt),
            settlements: Vec::new(),
            before_revision: None,
        });
    }

    let scope = RowScope::new(record.namespace(), record.identity().space());
    let mut settlements = Vec::with_capacity(record.entries().len());
    let mut storable = Vec::new();
    for entry in record.entries() {
        let settlement = settle_statement(txn, record.identity(), scope, entry, keys)?;
        if settlement == StatementVectorSettlement::Stored {
            storable.push(entry);
        }
        settlements.push((entry.id(), settlement));
    }
    if let Some(frames) = frames {
        store_vectors(txn, frames, scope, keys, &storable)?;
    }
    for entry in &storable {
        if frames.is_some() {
            record_stored(txn, entry.id(), entry.token())?;
        }
        statement_embed_dequeue(txn, entry.id())?;
    }
    let before_revision = if storable.is_empty() {
        None
    } else {
        Some(statement_vector_revision_bump(txn)?)
    };
    let receipt = SpaceEntityVectorsReceipt {
        identity: record.identity(),
        namespace: record.namespace(),
        batch: record.batch(),
        digest,
        lsn,
        entries: record.entries().len() as u16,
        stored: storable.len() as u16,
    };
    txn.open_table(RECEIPTS)?
        .insert(record.batch(), encode_receipt(receipt).as_slice())?;
    Ok(SpaceStatementVectorsApplied {
        outcome: SpaceEntityVectorsOutcome::Applied(receipt),
        settlements,
        before_revision,
    })
}

fn settle_statement(
    txn: &WriteTransaction,
    _identity: SpaceIdentity,
    scope: RowScope,
    entry: &StatementVectorEntry,
    _keys: &dyn EntityKeys,
) -> Result<StatementVectorSettlement, SpaceEntityVectorsError> {
    let queued_token = statement_embed_token(txn, entry.id())?;
    if queued_token != Some(entry.token()) {
        return Ok(StatementVectorSettlement::Withdrawn);
    }
    let live = {
        let row = txn
            .open_statement_rows()?
            .get(&entry.id().to_bytes())?
            .map(|g| g.value());
        let memories = txn.open_table(crate::tables::memory::MEMORIES_TABLE)?;
        match row
            .as_ref()
            .and_then(|row| StatementEligibility::for_embedding(row, scope))
        {
            Some((eligible, memory)) => statement_source(&memories, scope, memory)?
                .filter(|source| eligible.accepts_source(source, memory, scope))
                .map(|source| source.subject()),
            None => None,
        }
    };
    if live.is_none() {
        return withdraw(txn, entry);
    }
    if live.is_some_and(|subject| subject != entry.sealed_under())
        || entry.model().is_none_or(|model| model == [0; 16])
        || entry.vector().is_none()
    {
        return withdraw(txn, entry);
    }
    Ok(StatementVectorSettlement::Stored)
}

fn withdraw(
    txn: &WriteTransaction,
    entry: &StatementVectorEntry,
) -> Result<StatementVectorSettlement, SpaceEntityVectorsError> {
    statement_embed_dequeue(txn, entry.id())?;
    finish_obligation(txn, entry.id(), entry.token(), 0)?;
    Ok(StatementVectorSettlement::Withdrawn)
}

fn store_vectors(
    txn: &WriteTransaction,
    paths: &SpacePaths,
    scope: RowScope,
    keys: &dyn EntityKeys,
    entries: &[&StatementVectorEntry],
) -> Result<(), SpaceEntityVectorsError> {
    if entries.is_empty() {
        return Ok(());
    }
    let crypto = FrameCrypto::new(scope, keys);
    let mut appender =
        FrameAppender::open(paths.clone(), scope.space(), STATEMENT_VECTOR_FRAME_CLASS)?;
    let mut placements = Vec::with_capacity(entries.len());
    for entry in entries {
        let vector = entry.vector().ok_or(SpaceEntityVectorsError::Unreadable)?;
        let key = FrameKey {
            space: scope.space(),
            subject: entry.sealed_under(),
        };
        placements.extend(appender.push(&crypto, key, statement_row_id(entry.id()), *vector)?);
    }
    placements.extend(appender.flush(&crypto)?);
    let placed: BTreeMap<_, _> = placements.into_iter().map(|p| (p.row_id, p)).collect();
    for entry in entries {
        let placement = placed
            .get(&statement_row_id(entry.id()))
            .ok_or(SpaceEntityVectorsCorruption::FrameRow)?;
        let sealed_under = entry.sealed_under();
        let pointer = VectorPointer::new(
            placement.segment,
            placement.frame_offset,
            placement.row_index,
            if sealed_under.is_some() {
                SealedUnder::Subject
            } else {
                SealedUnder::Space
            },
        )?;
        let model = entry.model().ok_or(SpaceEntityVectorsInvalid::NilModel)?;
        let vector = entry.vector().ok_or(SpaceEntityVectorsError::Unreadable)?;
        let row = StatementVectorPointer::new(
            pointer,
            model,
            sealed_under,
            entry.token(),
            LeadingZeroLanes::of(vector),
        );
        statement_vector_pointer_drop(txn, scope, entry.id())?;
        txn.open_table(STATEMENT_VECTOR_POINTERS)?
            .insert(entry.id().to_bytes(), row.encode())?;
        place(txn, scope, entry.id(), pointer)?;
    }
    Ok(())
}

fn statement_row_id(id: StatementId) -> u128 {
    u128::from_be_bytes(id.to_bytes())
}

pub struct StatementVectorWarmRow {
    id: StatementId,
    pending_token: Option<u64>,
    model: [u8; 16],
    vector: Box<[f32; VECTOR_DIM]>,
}

impl StatementVectorWarmRow {
    pub fn id(&self) -> StatementId {
        self.id
    }

    pub fn pending_token(&self) -> Option<u64> {
        self.pending_token
    }

    pub fn model(&self) -> [u8; 16] {
        self.model
    }

    pub fn vector(&self) -> &[f32; VECTOR_DIM] {
        &self.vector
    }
}

impl Drop for StatementVectorWarmRow {
    fn drop(&mut self) {
        self.vector.zeroize();
    }
}

pub struct StatementVectorPage {
    rows: Vec<StatementVectorWarmRow>,
    next: Option<StatementId>,
    revision: u64,
}

impl StatementVectorPage {
    pub fn rows(&self) -> &[StatementVectorWarmRow] {
        &self.rows
    }

    pub fn next(&self) -> Option<StatementId> {
        self.next
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }
}

pub fn statement_vector_rows(
    txn: &ReadTransaction,
    frames: &SpacePaths,
    scope: RowScope,
    keys: &dyn SubjectDataKeys,
    after: Option<StatementId>,
    limit: usize,
) -> Result<StatementVectorPage, SpaceEntityVectorsError> {
    let revision = statement_vector_revision(txn)?;
    if limit == 0 {
        return Ok(StatementVectorPage {
            rows: Vec::new(),
            next: after,
            revision,
        });
    }
    let mut visited = Vec::with_capacity(limit.min(WARM_PAGE_CAPACITY));
    let mut next = None;
    {
        let pointers = txn.open_table(STATEMENT_VECTOR_POINTERS)?;
        let lower = after.map_or(std::ops::Bound::Unbounded, |a| {
            std::ops::Bound::Excluded(a.to_bytes())
        });
        let upper: std::ops::Bound<[u8; 16]> = std::ops::Bound::Unbounded;
        for entry in pointers.range((lower, upper))? {
            let (key, value) = entry?;
            if visited.len() == limit {
                next = visited.last().map(|(statement, _)| *statement);
                break;
            }
            let statement = StatementId::from_bytes(key.value());
            visited.push((statement, StatementVectorPointer::decode(&value.value())?));
        }
    }
    let mut wanted: Vec<(StatementId, StatementVectorPointer)> = Vec::with_capacity(visited.len());
    for (statement, pointer) in visited {
        let key_held = match pointer.sealed_under() {
            Some(subject) => keys.holds_subject(subject),
            None => keys.holds_space_payload_key(),
        };
        if key_held {
            wanted.push((statement, pointer));
        }
    }
    wanted
        .sort_by_key(|(statement, p)| (p.pointer().segment, p.pointer().frame_offset, *statement));

    let crypto = FrameCrypto::new(scope, keys);
    let mut rows = Vec::with_capacity(wanted.len());
    let mut segment: Option<(u64, VectorSegment)> = None;
    let mut index = 0;
    while index < wanted.len() {
        let place = wanted[index].1.pointer();
        let end = wanted[index..]
            .iter()
            .position(|(_, p)| {
                (p.pointer().segment, p.pointer().frame_offset)
                    != (place.segment, place.frame_offset)
            })
            .map_or(wanted.len(), |n| index + n);
        if segment
            .as_ref()
            .is_none_or(|(seq, _)| *seq != place.segment)
        {
            let opened = VectorSegment::open_read_only(frames, scope.space(), place.segment)
                .map_err(|error| match error {
                    SegmentError::Io(ref io) if io.kind() == std::io::ErrorKind::NotFound => {
                        SpaceEntityVectorsError::from(SpaceEntityVectorsCorruption::AbsentSegment {
                            segment: place.segment,
                        })
                    }
                    error => error.into(),
                })?;
            segment = Some((place.segment, opened));
        }
        let (_, handle) = segment.as_ref().expect("segment opened above");
        let key = FrameKey {
            space: scope.space(),
            subject: wanted[index].1.sealed_under(),
        };
        let body = match open_frame(
            handle,
            &crypto,
            key,
            place.frame_offset,
            STATEMENT_VECTOR_FRAME_CLASS,
        ) {
            Ok(body) => Some(body),
            Err(PipelineError::Open { ref source, .. })
                if matches!(
                    source.downcast_ref::<FrameCryptoError>(),
                    Some(FrameCryptoError::NoSubjectKey | FrameCryptoError::NoSpaceKey)
                ) =>
            {
                None
            }
            Err(error) => return Err(error.into()),
        };
        if let Some(mut body) = body {
            let first_row = rows.len();
            let decoded = brain_storage::frames::decode_body(&body);
            body.zeroize();
            let mut decoded = decoded?;
            for (statement, pointer) in &wanted[index..end] {
                let Some(&(row_id, vector)) =
                    decoded.get(usize::from(pointer.pointer().row_index()))
                else {
                    wipe(&mut decoded);
                    return Err(SpaceEntityVectorsCorruption::FrameRow.into());
                };
                if row_id != statement_row_id(*statement) {
                    wipe(&mut decoded);
                    return Err(SpaceEntityVectorsCorruption::FrameRow.into());
                }
                rows.push(StatementVectorWarmRow {
                    id: *statement,
                    pending_token: None,
                    model: pointer.model(),
                    vector: Box::new(vector),
                });
            }
            wipe(&mut decoded);
            for (row, (_, pointer)) in rows[first_row..].iter_mut().zip(&wanted[index..end]) {
                row.pending_token = pending_visibility(txn, row.id, pointer.token())?;
            }
        }
        index = end;
    }
    rows.sort_by_key(|row| row.id().to_bytes());
    Ok(StatementVectorPage {
        rows,
        next,
        revision,
    })
}

fn placement_key(scope: RowScope, statement: StatementId, pointer: VectorPointer) -> PlacementKey {
    (
        scope.namespace_id,
        scope.space_id_bytes,
        pointer.segment,
        pointer.frame_offset,
        statement.to_bytes(),
    )
}

fn place(
    txn: &WriteTransaction,
    scope: RowScope,
    statement: StatementId,
    pointer: VectorPointer,
) -> Result<(), SpaceEntityVectorsError> {
    if txn
        .open_table(STATEMENT_VECTOR_PLACEMENTS)?
        .insert(placement_key(scope, statement, pointer), ())?
        .is_some()
    {
        return Err(SpaceEntityVectorsCorruption::PlacementIndex.into());
    }
    Ok(())
}

fn unplace(
    txn: &WriteTransaction,
    scope: RowScope,
    statement: StatementId,
    pointer: VectorPointer,
) -> Result<(), SpaceEntityVectorsError> {
    if txn
        .open_table(STATEMENT_VECTOR_PLACEMENTS)?
        .remove(placement_key(scope, statement, pointer))?
        .is_none()
    {
        return Err(SpaceEntityVectorsCorruption::PlacementIndex.into());
    }
    Ok(())
}

/// One statement row a frame holds: the statement, its pointer, and the subject
/// whose key seals the frame (`None` for the space payload key).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StatementVectorPlacement {
    pub statement: StatementId,
    pub pointer: VectorPointer,
    pub sealed_under: Option<SubjectId>,
}

/// The rows within one frame interval, and the first placement beyond the
/// frame row capacity.
pub type StatementFrameRows = (Vec<StatementVectorPlacement>, Option<VectorPointer>);

/// Position-ordered lookups over one space's statement vector pointers in a
/// single snapshot.
pub struct StatementVectorPlacements<'txn> {
    placements: ReadOnlyTable<PlacementKey, ()>,
    pointers: ReadOnlyTable<[u8; 16], [u8; STATEMENT_POINTER_ROW_LEN]>,
    scope: RowScope,
    snapshot: PhantomData<&'txn ReadTransaction>,
}

/// Opens the statement vector placements of `scope` in `txn`'s snapshot.
pub fn statement_vector_placements(
    txn: &ReadTransaction,
    scope: RowScope,
) -> Result<StatementVectorPlacements<'_>, SpaceEntityVectorsError> {
    Ok(StatementVectorPlacements {
        placements: txn.open_table(STATEMENT_VECTOR_PLACEMENTS)?,
        pointers: txn.open_table(STATEMENT_VECTOR_POINTERS)?,
        scope,
        snapshot: PhantomData,
    })
}

impl StatementVectorPlacements<'_> {
    /// The lowest segment in `from..=through` an statement pointer names.
    pub fn first_segment(
        &self,
        from: u64,
        through: u64,
    ) -> Result<Option<u64>, SpaceEntityVectorsError> {
        if from > through {
            return Ok(None);
        }
        Ok(self.first_key(from, 0, through)?.map(|key| key.2))
    }

    /// The highest segment any statement pointer names.
    pub fn last_segment(&self) -> Result<Option<u64>, SpaceEntityVectorsError> {
        let (namespace, space) = (self.scope.namespace_id, self.scope.space_id_bytes);
        let start = (namespace, space, 0, 0, [0; 16]);
        let end = (namespace, space, u64::MAX, u64::MAX, [u8::MAX; 16]);
        Ok(self
            .placements
            .range(start..=end)?
            .next_back()
            .transpose()?
            .map(|(key, _)| key.value().2))
    }

    /// The first statement pointer at or after `offset` in `segment`.
    pub fn first_at_or_after(
        &self,
        segment: u64,
        offset: u64,
    ) -> Result<Option<VectorPointer>, SpaceEntityVectorsError> {
        match self.first_key(segment, offset, segment)? {
            Some(key) => Ok(Some(self.require(key)?.pointer)),
            None => Ok(None),
        }
    }

    /// The statement rows placed in `segment` at offsets `start..end`, at most
    /// the frame row bound of them, and the first placement past that bound.
    pub fn frame_rows(
        &self,
        segment: u64,
        start: u64,
        end: u64,
    ) -> Result<StatementFrameRows, SpaceEntityVectorsError> {
        let mut rows = Vec::new();
        if start >= end {
            return Ok((rows, None));
        }
        let (namespace, space) = (self.scope.namespace_id, self.scope.space_id_bytes);
        let range =
            (namespace, space, segment, start, [0; 16])..(namespace, space, segment, end, [0; 16]);
        for entry in self.placements.range(range)?.take(FRAME_MAX_ROWS + 1) {
            let placement = self.require(entry?.0.value())?;
            if rows.len() == FRAME_MAX_ROWS {
                return Ok((rows, Some(placement.pointer)));
            }
            rows.push(placement);
        }
        Ok((rows, None))
    }

    fn first_key(
        &self,
        segment: u64,
        offset: u64,
        through: u64,
    ) -> Result<Option<PlacementKey>, SpaceEntityVectorsError> {
        let (namespace, space) = (self.scope.namespace_id, self.scope.space_id_bytes);
        let start = (namespace, space, segment, offset, [0; 16]);
        let end = (namespace, space, through, u64::MAX, [u8::MAX; 16]);
        Ok(self
            .placements
            .range(start..=end)?
            .next()
            .transpose()?
            .map(|(key, _)| key.value()))
    }

    /// The pointer row an index entry names; an entry whose row is absent or
    /// names another position is corruption.
    fn require(
        &self,
        key: PlacementKey,
    ) -> Result<StatementVectorPlacement, SpaceEntityVectorsError> {
        let statement = StatementId::from_bytes(key.4);
        let row = self
            .pointers
            .get(key.4)?
            .map(|row| StatementVectorPointer::decode(&row.value()))
            .transpose()?
            .ok_or(SpaceEntityVectorsCorruption::PlacementIndex)?;
        if placement_key(self.scope, statement, row.pointer()) != key {
            return Err(SpaceEntityVectorsCorruption::PlacementIndex.into());
        }
        Ok(StatementVectorPlacement {
            statement,
            pointer: row.pointer(),
            sealed_under: row.sealed_under(),
        })
    }
}

pub fn statement_vector_pointer(
    txn: &ReadTransaction,
    id: StatementId,
) -> Result<Option<StatementVectorPointer>, SpaceEntityVectorsError> {
    txn.open_table(STATEMENT_VECTOR_POINTERS)?
        .get(id.to_bytes())?
        .map(|row| StatementVectorPointer::decode(&row.value()))
        .transpose()
}

pub fn statement_vector_pointer_relocate(
    txn: &WriteTransaction,
    scope: RowScope,
    id: StatementId,
    pointer: VectorPointer,
) -> Result<(), SpaceEntityVectorsError> {
    let mut pointers = txn.open_table(STATEMENT_VECTOR_POINTERS)?;
    let current = pointers
        .get(id.to_bytes())?
        .map(|row| StatementVectorPointer::decode(&row.value()))
        .transpose()?
        .ok_or(SpaceEntityVectorsCorruption::PlacementIndex)?;
    if pointer.sealed_under != current.pointer().sealed_under {
        return Err(SpaceEntityVectorsCorruption::PointerEncoding.into());
    }
    let row = StatementVectorPointer::new(
        pointer,
        current.model(),
        current.sealed_under(),
        current.token(),
        current.leading_zeros(),
    );
    pointers.insert(id.to_bytes(), row.encode())?;
    drop(pointers);
    unplace(txn, scope, id, current.pointer())?;
    place(txn, scope, id, pointer)
}
