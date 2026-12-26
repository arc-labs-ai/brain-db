use std::collections::HashMap;

use brain_core::nodes::statement::{Statement, StatementObject, SubjectRef};
use brain_core::nodes::CreatedAt;
use brain_core::similarity_calibration::{SimilarityCalibration, SimilarityPopulation};
use brain_core::{EdgeKind, EdgeKindRef, MemoryId, NodeRef};
use brain_metadata::statement::evidence::read_memory_statements_page;
use brain_metadata::tables::edge::{range_bounds, EdgeData, EdgeKey, EdgeOpError, EDGES_TABLE};
use brain_metadata::tables::memory::MEMORIES_TABLE;
use brain_metadata::{read_calibration, RowScope, MAX_SIMILAR_TO_DEGREE};
use redb::ReadableTable;

use super::{RecallResult, RecallTxnOverlay, ResidentSpaceRecordsError};

type EdgeTable = redb::ReadOnlyTable<&'static [u8], EdgeData>;

/// The most claims of one memory compared; a memory evidencing more is never
/// judged a restatement.
const RESTATEMENT_CLAIMS: usize = 64;

/// One page hit as restatement judges it: who said it and when.
pub struct Utterance {
    id: MemoryId,
    scope: RowScope,
    speaker: Option<String>,
    said_at: Option<CreatedAt>,
}

impl Utterance {
    pub fn new(
        id: MemoryId,
        scope: RowScope,
        speaker: Option<String>,
        said_at: Option<CreatedAt>,
    ) -> Self {
        Self {
            id,
            scope,
            speaker,
            said_at,
        }
    }
}

/// A memory restates a page hit when a stored `SimilarTo` link whose weight
/// (the text-vector cosine the link stage measured at write time) the
/// generation's calibration of the memory's embedding model judges related
/// joins them, one speaker said both at one
/// stated time, and both evidence the same non-empty set of claims. A pair
/// whose claims differ in any value or polarity, or that names a
/// claim only one of them evidences, is two pieces of evidence; so is a pair
/// said at different times or without a stated time, a pair either of which
/// evidences no claim yet, and a pair with no link yet. Restatement never
/// merges or hides a memory from storage: a recall page keeps the first hit of
/// a restatement group it selects and gives the slots of the others to the
/// next distinct hits.
pub struct Restatements {
    as_of: u64,
    edges: Option<EdgeTable>,
    /// Each memory's claims once read; `None` when they are not comparable.
    claims: HashMap<MemoryId, Option<Vec<Statement>>>,
    /// Each embedding model's memory-text calibration once read.
    calibrations: HashMap<[u8; 16], SimilarityCalibration>,
}

impl Restatements {
    /// Restatement over claims recorded by `as_of`.
    pub fn new(as_of: u64) -> Self {
        Self {
            as_of,
            edges: None,
            claims: HashMap::new(),
            calibrations: HashMap::new(),
        }
    }

    /// Whether `candidate` restates a hit of `page`. Reads the candidate's
    /// `SimilarTo` links once, and a memory's claims only when a link joins
    /// it to a page hit said by the same speaker at the same time.
    pub fn restates(
        &mut self,
        txn: &redb::ReadTransaction,
        overlay: Option<&RecallTxnOverlay>,
        candidate: &Utterance,
        page: &[Utterance],
    ) -> RecallResult<bool> {
        if candidate.said_at.is_none() || page.is_empty() {
            return Ok(false);
        }
        let peers = self.similar_peers(txn, overlay, candidate.id)?;
        for hit in page {
            if !peers.contains(&hit.id)
                || hit.speaker != candidate.speaker
                || hit.said_at != candidate.said_at
            {
                continue;
            }
            self.read_claims(txn, candidate)?;
            self.read_claims(txn, hit)?;
            if let (Some(Some(left)), Some(Some(right))) =
                (self.claims.get(&candidate.id), self.claims.get(&hit.id))
            {
                if same_claims((candidate.id, left), (hit.id, right)) {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// The memories `id` holds a `SimilarTo` link to whose weight the
    /// calibration of `id`'s embedding model judges related; none while it is
    /// cold or `id` has no row.
    fn similar_peers(
        &mut self,
        txn: &redb::ReadTransaction,
        overlay: Option<&RecallTxnOverlay>,
        id: MemoryId,
    ) -> RecallResult<Vec<MemoryId>> {
        let model = {
            let memories = txn
                .open_table(MEMORIES_TABLE)
                .map_err(ResidentSpaceRecordsError::from)?;
            let row = memories
                .get(id.to_be_bytes())
                .map_err(ResidentSpaceRecordsError::from)?;
            match row {
                Some(row) => row.value().embedding_model_fp,
                None => return Ok(Vec::new()),
            }
        };
        let calibration = match self.calibrations.entry(model) {
            std::collections::hash_map::Entry::Occupied(held) => held.into_mut(),
            std::collections::hash_map::Entry::Vacant(slot) => slot.insert(
                read_calibration(txn, model, SimilarityPopulation::MemoryText)
                    .map_err(ResidentSpaceRecordsError::from)?,
            ),
        };
        let edges = match &mut self.edges {
            Some(table) => table,
            slot => slot.insert(
                txn.open_table(EDGES_TABLE)
                    .map_err(ResidentSpaceRecordsError::from)?,
            ),
        };
        let anchor = NodeRef::Memory(id);
        let (lo, hi) = range_bounds(anchor, Some(EdgeKindRef::Builtin(EdgeKind::SimilarTo)));
        let range = edges
            .range(lo.as_slice()..=hi.as_slice())
            .map_err(ResidentSpaceRecordsError::from)?;
        let mut peers = Vec::new();
        for entry in range.take(MAX_SIMILAR_TO_DEGREE) {
            let (key, data) = entry.map_err(ResidentSpaceRecordsError::from)?;
            let key = EdgeKey::decode(key.value())
                .map_err(|error| ResidentSpaceRecordsError::from(EdgeOpError::from(error)))?;
            let NodeRef::Memory(peer) = key.to else {
                continue;
            };
            if key.from != anchor
                || !calibration.related(data.value().weight)
                || overlay
                    .is_some_and(|overlay| overlay.unlink_matches(id, EdgeKind::SimilarTo, peer))
            {
                continue;
            }
            peers.push(peer);
        }
        Ok(peers)
    }

    /// Reads and keeps the claims of `memory` once. They are not comparable
    /// when it evidences none or more than [`RESTATEMENT_CLAIMS`], or when a
    /// claim's subject is unresolved.
    fn read_claims(&mut self, txn: &redb::ReadTransaction, memory: &Utterance) -> RecallResult<()> {
        if self.claims.contains_key(&memory.id) {
            return Ok(());
        }
        let (statements, total) = read_memory_statements_page(
            txn,
            memory.scope,
            memory.id,
            self.as_of,
            RESTATEMENT_CLAIMS,
        )
        .map_err(|error| ResidentSpaceRecordsError::SearchIndex(error.to_string()))?;
        let comparable = total != 0
            && total <= RESTATEMENT_CLAIMS as u64
            && statements
                .iter()
                .all(|statement| !matches!(statement.subject, SubjectRef::Pending(_)));
        self.claims
            .insert(memory.id, comparable.then_some(statements));
        Ok(())
    }
}

/// Whether two memories' claims are the same set: every claim of each has a
/// claim of the other with its kind, cell, value, polarity and stated event
/// time. A memory naming itself is the same referent in each.
fn same_claims(left: (MemoryId, &[Statement]), right: (MemoryId, &[Statement])) -> bool {
    let covers = |(own, claims): (MemoryId, &[Statement]),
                  (other, peers): (MemoryId, &[Statement])| {
        claims.iter().all(|claim| {
            peers
                .iter()
                .any(|peer| same_claim((own, claim), (other, peer)))
        })
    };
    covers(left, right) && covers(right, left)
}

fn same_claim(left: (MemoryId, &Statement), right: (MemoryId, &Statement)) -> bool {
    let ((left_own, left), (right_own, right)) = (left, right);
    let subject = match (left.subject, right.subject) {
        (SubjectRef::Memory(a), SubjectRef::Memory(b)) => {
            (a == left_own) == (b == right_own) && (a == left_own || a == b)
        }
        (a, b) => a == b,
    };
    let object = match (&left.object, &right.object) {
        (StatementObject::Memory(a), StatementObject::Memory(b)) => {
            (*a == left_own) == (*b == right_own) && (*a == left_own || a == b)
        }
        (a, b) => a == b,
    };
    subject
        && object
        && left.kind == right.kind
        && left.predicate == right.predicate
        && left.polarity == right.polarity
        && left.event_at_unix_nanos == right.event_at_unix_nanos
        && left.event_time == right.event_time
}

#[cfg(test)]
mod tests {
    use brain_core::{
        EntityId, EvidenceEntry, EvidenceRef, ExtractorId, Polarity, PredicateId, SourceGroup,
        StatementId, StatementKind, StatementValue, TrustTier, WriterChannel,
    };

    use super::*;

    const NOW: u64 = 1_700_000_000_000_000_000;

    fn memory(n: u128) -> MemoryId {
        MemoryId::from_raw(n)
    }

    fn claim(memory: MemoryId, subject: SubjectRef, object: StatementObject) -> Statement {
        let evidence = EvidenceEntry::from_parts(
            memory,
            SourceGroup::from_group_id(1),
            0.9,
            NOW,
            ExtractorId::from(0),
        );
        Statement::new_root(
            StatementId::new(),
            StatementKind::Attribute,
            subject,
            PredicateId::from(42),
            object,
            Polarity::Affirmed,
            TrustTier::Asserted,
            WriterChannel::first_party(1),
            0.95,
            EvidenceRef::inline_from_slice(&[evidence]),
            ExtractorId::from(0),
            NOW,
            1,
        )
    }

    fn budget(memory: MemoryId, amount: &str) -> Statement {
        claim(
            memory,
            SubjectRef::Entity(EntityId::from_bytes([0x7A; 16])),
            StatementObject::Value(StatementValue::Text(amount.into())),
        )
    }

    #[test]
    fn two_memories_stating_one_value_hold_the_same_claims() {
        let (a, b) = (memory(1), memory(2));
        assert!(same_claims(
            (a, &[budget(a, "500 euros")]),
            (b, &[budget(b, "500 euros")])
        ));
    }

    #[test]
    fn another_value_of_the_same_cell_is_not_the_same_claim() {
        let (a, b) = (memory(1), memory(2));
        assert!(!same_claims(
            (a, &[budget(a, "500 euros")]),
            (b, &[budget(b, "600 euros")])
        ));
    }

    #[test]
    fn a_denial_of_the_same_value_is_not_the_same_claim() {
        let (a, b) = (memory(1), memory(2));
        let mut denied = budget(b, "500 euros");
        denied.polarity = Polarity::Denied;
        assert!(!same_claims((a, &[budget(a, "500 euros")]), (b, &[denied])));
    }

    #[test]
    fn a_claim_only_one_memory_states_keeps_them_apart() {
        let (a, b) = (memory(1), memory(2));
        let more = [budget(b, "500 euros"), budget(b, "40 flyers")];
        assert!(!same_claims((a, &[budget(a, "500 euros")]), (b, &more)));
        assert!(!same_claims((b, &more), (a, &[budget(a, "500 euros")])));
    }

    #[test]
    fn each_memory_naming_itself_names_the_same_referent() {
        let (a, b) = (memory(1), memory(2));
        let about = |own: MemoryId| {
            claim(
                own,
                SubjectRef::Memory(own),
                StatementObject::Value(StatementValue::Text("tomorrow".into())),
            )
        };
        assert!(same_claims((a, &[about(a)]), (b, &[about(b)])));
        let other = claim(
            b,
            SubjectRef::Memory(memory(3)),
            StatementObject::Value(StatementValue::Text("tomorrow".into())),
        );
        assert!(!same_claims((a, &[about(a)]), (b, &[other])));
    }
}
