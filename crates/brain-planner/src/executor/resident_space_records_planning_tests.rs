use brain_core::{EdgeOrigin, MemoryKind, TrustTier};
use brain_metadata::tables::lexical_postings::{
    restore_memory, soft_forget_memory, LEXICAL_POSTINGS_TABLE,
};
use brain_metadata::{
    ensure_lexical_key, remove_lexical_postings, InMemoryEntityKeys, SpacePlacements,
};
use brain_storage::recovery::MetadataSink;
use brain_storage::wal::payload::{LinkPayload, WalPayload};
use brain_storage::{NamespacePaths, NamespaceUuid};
use redb::{MultimapTableHandle, TableDefinition, WriteTransaction};
use tempfile::TempDir;

use super::*;
use crate::executor::resident_space_vectors::fixture::{axis, Generation, Memory};
use crate::recall_limits::LEXICAL_CANDIDATES;

const NAMESPACE: NamespaceId = NamespaceId(7);
const BUDGET_BYTES: usize = 4096;

struct Words;

impl LexicalAnalyzer for Words {
    fn fingerprint(&self) -> brain_metadata::AnalyzerFingerprint {
        brain_metadata::AnalyzerFingerprint::new([0x15; 32])
    }

    fn terms(&self, text: &str, out: &mut Vec<String>) {
        out.extend(text.split_whitespace().map(str::to_owned));
    }
}

struct Fixture {
    db: MetadataDb,
    identity: SpaceIdentity,
    keys: InMemoryEntityKeys,
    _dir: TempDir,
}

impl Fixture {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let identity = SpaceIdentity::new(
            NamespaceUuid::from_bytes([7; 16]),
            SpaceId::from([8; 16]),
            uuid::Uuid::from_bytes([9; 16]),
        )
        .unwrap();
        Self {
            db,
            identity,
            keys: InMemoryEntityKeys::new([0; 32]),
            _dir: dir,
        }
    }

    fn counts(&self) -> PlanningCounts {
        read_planning_counts(&self.db, self.identity, NAMESPACE).unwrap()
    }

    fn open_planning(&self) -> SpacePlanning {
        SpacePlanning::new(self.counts(), BUDGET_BYTES)
    }

    fn refresh(&self, planning: &SpacePlanning, credit: Option<(&Arc<TermSummary>, u64)>) {
        refresh_planning(&self.db, self.identity, NAMESPACE, planning, credit);
    }

    fn add_memories(&self, slots: &[SlotIndex]) {
        let lsn = self.counts().applied_lsn() + 1;
        let txn = self.db.write_txn().unwrap();
        {
            let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
            for &slot in slots {
                let id = memory(slot);
                let row = MemoryMetadata::new_active(
                    id,
                    NAMESPACE,
                    self.identity.space(),
                    SessionId(1),
                    slot,
                    1,
                    None,
                    TrustTier::Observed,
                    MemoryKind::Episodic,
                    [0; 16],
                    0.5,
                    0,
                    lsn,
                );
                memories.insert(id.to_be_bytes(), &row).unwrap();
            }
        }
        txn.open_table(NEXT_LSN_TABLE)
            .unwrap()
            .insert((), lsn + 1)
            .unwrap();
        txn.commit().unwrap();
    }

    fn file(
        &self,
        txn: &WriteTransaction,
        lexical: &LexicalIndexing<'_>,
        slot: SlotIndex,
        text: &str,
    ) {
        lexical
            .file(
                txn,
                NAMESPACE.raw(),
                self.identity.space(),
                memory(slot),
                text,
                None,
            )
            .unwrap();
    }

    fn commit_filing(&self, slot: SlotIndex, text: &str, summary: Option<&TermSummary>) -> u64 {
        let lexical = indexing(&Words, &self.keys, summary);
        let txn = self.db.write_txn().unwrap();
        self.file(&txn, &lexical, slot, text);
        txn.commit().unwrap();
        lexical.filed()
    }

    fn remove_postings(&self, slot: SlotIndex) {
        let txn = self.db.write_txn().unwrap();
        assert!(remove_lexical_postings(&txn, memory(slot)).unwrap() > 0);
        txn.commit().unwrap();
    }

    fn begin(
        &self,
        planning: &SpacePlanning,
    ) -> Result<Option<TermSummaryBuildJob>, ResidentSpaceRecordsError> {
        begin_term_summary_build_in(
            &self.db,
            self.identity,
            planning,
            &self.keys,
            NAMESPACE.raw(),
        )
    }

    fn install(
        &self,
        planning: &SpacePlanning,
        finished: FinishedTermSummary,
    ) -> TermSummaryInstall {
        install_term_summary_in(&self.db, self.identity, NAMESPACE, planning, finished).unwrap()
    }

    fn build(&self, planning: &SpacePlanning) {
        planning.stats("cue", &Words).unwrap();
        let job = self.begin(planning).unwrap().unwrap();
        assert_eq!(
            self.install(planning, finish(job)),
            TermSummaryInstall::Installed
        );
    }

    fn assert_current(&self, planning: &SpacePlanning) -> PlanningCounts {
        let counts = planning.counts();
        // Structural equality covers every published field, including all postings totals.
        assert_eq!(counts, self.counts());
        assert!(!counts.is_stale());
        counts
    }
}

fn memory(slot: SlotIndex) -> MemoryId {
    MemoryId::pack(NAMESPACE.raw(), slot, 1)
}

fn finish(mut job: TermSummaryBuildJob) -> FinishedTermSummary {
    while job.step(NonZeroUsize::MIN).unwrap() == BuildStep::More {}
    job.finish().unwrap()
}

fn resident_with_placement() -> (ResidentSpaceRecords, TempDir, SpacePlacement) {
    let (records, dir) = Generation::resident(&[Memory::new(1, axis(0))], "river");
    let identity = records.identity();
    let namespace = NamespacePaths::at(dir.path(), identity.namespace());
    let control = MetadataDb::open(namespace.metadata_db()).unwrap();
    let placement = SpacePlacements::new(control.db(), identity.namespace(), NonZeroU64::MIN)
        .unwrap()
        .lookup(identity.space())
        .unwrap()
        .unwrap();
    (records, dir, placement)
}

#[test]
fn dropping_a_writer_reads_nothing_from_the_store() {
    let (records, _dir, placement) = resident_with_placement();
    let writer = records.try_write(records.identity()).unwrap();
    let before_commit = planning_count_reads_on_this_thread();
    writer
        .resident()
        .commit_usage(placement, std::convert::identity, |txn| {
            txn.commit().map_err(MetadataDbError::from)?;
            Ok(())
        })
        .unwrap();
    let before_drop = planning_count_reads_on_this_thread();
    assert!(before_drop > before_commit);

    // This thread stands for the shard executor: dropping the writer reads no store on any thread.
    drop(writer);
    assert_eq!(planning_count_reads_on_this_thread(), before_drop);
}

#[test]
fn planning_counts_converge_after_a_commit_that_fails_after_writing() {
    let (records, _dir, placement) = resident_with_placement();
    let identity = records.identity();
    let before = records.try_read(identity).unwrap().planning_counts();
    let writer = records.try_write(identity).unwrap();
    let result = writer.resident().commit_usage(
        placement,
        |_| "writer refused",
        |txn| {
            txn.open_table(NEXT_LSN_TABLE)
                .unwrap()
                .insert((), before.applied_lsn() + 2)
                .unwrap();
            txn.commit().unwrap();
            Err::<(), _>("failed after commit")
        },
    );
    assert_eq!(result, Err("failed after commit"));
    drop(writer);

    let read = records.try_read(identity).unwrap();
    let fresh = read
        .with_phase_snapshot(std::convert::identity, |snapshot| {
            snapshot.planning_counts()
        })
        .unwrap();
    assert_eq!(fresh.applied_lsn(), before.applied_lsn() + 1);
    assert_ne!(fresh, before);
    assert_eq!(read.planning_counts(), fresh);
}

#[test]
fn planning_counts_follow_every_commit() {
    let fixture = Fixture::new();
    let planning = fixture.open_planning();
    assert_eq!(fixture.assert_current(&planning).rows(), 0);
    assert_eq!(planning.counts().lexical(), LexicalState::Absent);

    fixture.add_memories(&[1, 2, 3]);
    fixture.refresh(&planning, None);
    let counts = fixture.assert_current(&planning);
    assert_eq!(counts.rows(), 3);
    assert_eq!(counts.applied_lsn(), 1);

    assert_eq!(fixture.commit_filing(1, "river", None), 1);
    fixture.refresh(&planning, None);
    let counts = fixture.assert_current(&planning);
    assert_eq!(counts.lexical(), LexicalState::Ready);
    assert_eq!(counts.documents(), 1);
    assert_eq!(counts.totals().filed(), 1);
    fixture.build(&planning);
    fixture.assert_current(&planning);

    let summary = planning.serving().unwrap();
    let filed = fixture.commit_filing(2, "river bank", Some(&summary));
    assert_eq!(filed, 1);
    fixture.refresh(&planning, Some((&summary, filed)));
    let counts = fixture.assert_current(&planning);
    assert_eq!(counts.documents(), 2);
    assert_eq!(counts.totals().filed(), 2);
    assert_eq!(counts.totals().restored(), 0);
    assert_eq!(counts.totals().tokens(), 3);
    let stats = planning.stats("river river", &Words).unwrap();
    assert_eq!(stats.counts().unwrap().lexical_postings_estimate(), Some(2));
    let stats = planning.stats("", &Words).unwrap();
    assert_eq!(stats.lexical_postings(), Some(0));

    let link = WalPayload::Link(LinkPayload {
        source: NodeRef::Memory(memory(1)),
        target: NodeRef::Memory(memory(2)),
        edge_kind: EdgeKindRef::Builtin(EdgeKind::Caused),
        weight: 0.5,
        origin: EdgeOrigin::Explicit,
        space_id: fixture.identity.space(),
        namespace_id: NAMESPACE,
    });
    fixture.db.apply(2, 2, &link).unwrap();
    fixture.refresh(&planning, None);
    let counts = fixture.assert_current(&planning);
    assert_eq!(counts.edges(), 1);
    assert_eq!(counts.claims(), 0);
    assert_eq!(counts.applied_lsn(), 2);

    fixture.remove_postings(1);
    fixture.refresh(&planning, None);
    let committed = fixture.assert_current(&planning);
    assert_eq!(committed.documents(), 1);
    assert_eq!(committed.totals().tokens(), 2);
    assert_eq!(committed.totals().filed(), 2);

    let txn = fixture.db.write_txn().unwrap();
    let lexical = indexing(&Words, &fixture.keys, Some(&summary));
    fixture.file(&txn, &lexical, 3, "river");
    assert_eq!(lexical.filed(), 1);
    drop(txn);
    fixture.refresh(&planning, None);
    assert_eq!(fixture.assert_current(&planning), committed);
    assert_eq!(planning.state(), TermSummaryState::Ready);
    assert!(Arc::ptr_eq(&summary, &planning.serving().unwrap()));
}

#[test]
fn a_filing_that_bypasses_the_summary_discards_it() {
    let fixture = Fixture::new();
    fixture.add_memories(&[1, 2, 3]);
    fixture.commit_filing(1, "river", None);
    let planning = fixture.open_planning();
    fixture.build(&planning);
    assert_eq!(
        planning.stats("river", &Words).unwrap().lexical_postings(),
        Some(1)
    );

    fixture.commit_filing(2, "river", None);
    fixture.refresh(&planning, None);

    assert_eq!(planning.state(), TermSummaryState::Wanted);
    assert!(planning.serving().is_none());
    assert_eq!(
        planning.stats("river", &Words).unwrap().lexical_postings(),
        Some(planning.counts().rows().min(LEXICAL_CANDIDATES))
    );
}

#[test]
fn drift_past_the_built_documents_requests_a_rebuild() {
    let fixture = Fixture::new();
    fixture.add_memories(&[1, 2, 3, 4]);
    fixture.commit_filing(1, "river", None);
    fixture.commit_filing(2, "bank", None);
    let planning = fixture.open_planning();
    fixture.build(&planning);
    let summary = planning.serving().unwrap();
    assert_eq!(summary.basis().documents(), 2);
    assert!(!planning.wants_build());

    for (slot, removed) in [(3, 1), (4, 2)] {
        let filed = fixture.commit_filing(slot, "river bank", Some(&summary));
        fixture.refresh(&planning, Some((&summary, filed)));
        assert!(!planning.wants_build());
        fixture.remove_postings(removed);
        fixture.refresh(&planning, None);
    }

    assert_eq!(summary.drift(planning.counts().documents()), 2);
    assert!(planning.wants_build());
    assert_eq!(planning.state(), TermSummaryState::Ready);
    assert!(Arc::ptr_eq(&summary, &planning.serving().unwrap()));
    assert!(planning.pin().is_some());
    assert_eq!(planning.state(), TermSummaryState::Building);
    assert!(Arc::ptr_eq(&summary, &planning.serving().unwrap()));
}

#[test]
fn a_build_racing_commits_installs_with_slack_covering_them() {
    let fixture = Fixture::new();
    fixture.add_memories(&[1, 2]);
    fixture.commit_filing(1, "river", None);
    let planning = fixture.open_planning();
    planning.stats("river", &Words).unwrap();
    let job = fixture.begin(&planning).unwrap().unwrap();
    assert!(planning.serving().is_none());

    let filed_text = "river bank";
    fixture.commit_filing(2, filed_text, None);
    fixture.refresh(&planning, None);
    assert_eq!(
        fixture.install(&planning, finish(job)),
        TermSummaryInstall::Installed
    );

    let summary = planning.serving().unwrap();
    assert_eq!(summary.slack(), 1);
    let txn = fixture.db.read_txn().unwrap();
    let reader = PostingsReader::open(&txn).unwrap();
    for term in filed_text.split_whitespace() {
        let digest = summary.digest(term);
        let frequency = reader.document_frequency(&digest).unwrap();
        assert!(frequency > 0);
        assert!(summary.estimate(&digest) >= frequency);
    }
    fixture.refresh(&planning, None);
    assert_eq!(planning.state(), TermSummaryState::Ready);
}

#[test]
fn an_install_with_a_stale_ticket_is_refused() {
    let fixture = Fixture::new();
    let txn = fixture.db.write_txn().unwrap();
    ensure_lexical_key(
        &txn,
        Some(&fixture.keys),
        NAMESPACE.raw(),
        fixture.identity.space(),
    )
    .unwrap();
    txn.commit().unwrap();
    let planning = fixture.open_planning();
    planning.stats("cue", &Words).unwrap();
    let old = fixture.begin(&planning).unwrap().unwrap();
    planning.discard("erasure");
    let current = fixture.begin(&planning).unwrap().unwrap();
    assert_ne!(old.ticket(), current.ticket());

    assert_eq!(
        fixture.install(&planning, finish(old)),
        TermSummaryInstall::Stale
    );
    assert_eq!(planning.state(), TermSummaryState::Building);
    assert!(planning.serving().is_none());
    assert_eq!(
        fixture.install(&planning, finish(current)),
        TermSummaryInstall::Installed
    );
}

#[test]
fn opening_a_space_reads_no_postings() {
    let fixture = Fixture::new();
    fixture.add_memories(&[1, 2]);
    fixture.commit_filing(1, "river bank", None);
    let txn = fixture.db.write_txn().unwrap();
    assert!(txn.delete_multimap_table(LEXICAL_POSTINGS_TABLE).unwrap());
    txn.open_table(TableDefinition::<u64, u64>::new(
        LEXICAL_POSTINGS_TABLE.name(),
    ))
    .unwrap();
    txn.commit().unwrap();

    let planning = fixture.open_planning();
    let counts = planning.counts();
    assert_eq!(counts.rows(), 2);
    assert_eq!(counts.edges(), 0);
    assert_eq!(counts.claims(), 0);
    assert_eq!(counts.lexical(), LexicalState::Ready);
    assert_eq!(counts.applied_lsn(), 1);
    assert_eq!(counts.documents(), 1);
    assert_eq!(counts.totals().tokens(), 2);
    assert_eq!(counts.totals().filed(), 1);
    assert_eq!(counts.totals().restored(), 0);
    assert!(!counts.is_stale());
    assert_eq!(planning.state(), TermSummaryState::Absent);
    assert!(planning.serving().is_none());

    planning.stats("river", &Words).unwrap();
    assert!(matches!(
        fixture.begin(&planning),
        Err(ResidentSpaceRecordsError::TermSummary(
            TermSummaryError::Postings(LexicalPostingsError::Storage(_))
        ))
    ));
    assert_eq!(planning.state(), TermSummaryState::Wanted);
}

#[test]
fn the_term_summary_build_job_is_send() {
    fn assert_send<T: Send>() {}
    assert_send::<TermSummaryBuildJob>();
    assert_send::<FinishedTermSummary>();
}

#[test]
fn a_restore_discards_the_term_summary() {
    // The archive revision the forget records and the restore checks.
    const REVISION: u64 = 1;
    let fixture = Fixture::new();
    fixture.add_memories(&[1, 2]);
    fixture.commit_filing(1, "river", None);
    fixture.commit_filing(2, "river", None);
    let txn = fixture.db.write_txn().unwrap();
    soft_forget_memory(&txn, memory(1), REVISION).unwrap();
    txn.commit().unwrap();
    let planning = fixture.open_planning();
    fixture.build(&planning);
    assert_eq!(
        planning.stats("river", &Words).unwrap().lexical_postings(),
        Some(1)
    );

    let txn = fixture.db.write_txn().unwrap();
    restore_memory(&txn, memory(1), REVISION).unwrap();
    drop(txn);
    fixture.refresh(&planning, None);
    assert_eq!(planning.state(), TermSummaryState::Ready);

    let txn = fixture.db.write_txn().unwrap();
    restore_memory(&txn, memory(1), REVISION).unwrap();
    txn.commit().unwrap();
    fixture.refresh(&planning, None);

    assert_eq!(planning.state(), TermSummaryState::Wanted);
    assert!(planning.serving().is_none());
    assert_eq!(
        planning.stats("river", &Words).unwrap().lexical_postings(),
        Some(planning.counts().rows().min(LEXICAL_CANDIDATES))
    );
}
